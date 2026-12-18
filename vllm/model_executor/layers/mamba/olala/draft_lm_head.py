# SPDX-License-Identifier: Apache-2.0
"""Int8 (W8A16, per-row scales) copy of the lm_head for the draft model's logits only (OLALA_DRAFT_LMHEAD_INT8=1).

A DFlash drafter shares the target's lm_head: at one or two requests its logits (15 rows x 151k vocabulary) read the
whole 467 MB bf16 matrix every step (0.81 ms on an RTX A4500, as long as the target's own verify logits). The draft
tokens only steer what the target verifies (rejection sampling keeps the output distribution exact for any draft
distribution, as long as the drafts are sampled from the logits it is given), so the drafter can read an int8 copy
(+0.23 GB, half the bytes). The target's logits are unchanged.

Up to ``OLALA_DRAFT_LMHEAD_INT8_MAX_M`` rows (default 64): the skinny W8A16 kernel (weight rows on the MMA's M side,
every weight byte read once). RTX A4500, 151680 x 1536 (CUDA-graphed): 15 rows 816 -> 416 us, 30 rows 827 -> 430,
60 rows 847 -> 560, 64 rows 850 -> 535 (bf16 F.linear -> int8).
"""
import os

import torch

from vllm.triton_utils import tl, triton

_ENABLED = os.environ.get("OLALA_DRAFT_LMHEAD_INT8", "0") == "1"
_MAX_M = min(64, int(os.environ.get("OLALA_DRAFT_LMHEAD_INT8_MAX_M", "64")))


@triton.jit
def _skinny_q8_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """y = x @ (s * w).T for a few rows of x: int8 weight rows (exact in bf16) on the MMA's M side, fp32 accumulation,
    per-row scale at the end."""
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    w_ptrs = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + offs_k[:, None]
    n_ok = offs_n[:, None] < N
    m_ok = offs_m[None, :] < M
    acc = tl.zeros([BN, BM], dtype=tl.float32)
    for _ in range(0, K // BK):
        w = tl.load(w_ptrs, mask=n_ok, other=0).to(tl.bfloat16)
        x = tl.load(x_ptrs, mask=m_ok, other=0.0)
        acc = tl.dot(w, x, acc)
        w_ptrs += BK
        x_ptrs += BK
    acc = acc * tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)[:, None]
    y_ptrs = y_ptr + offs_m[None, :] * stride_ym + offs_n[:, None]
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=n_ok & m_ok)


def quantize_rows_int8(w: torch.Tensor, chunk: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8 of a (N, K) weight: (int8 [N, K], fp32 scales [N]); row chunks keep the fp32
    temporaries small."""
    N, K = w.shape
    q = torch.empty(N, K, dtype=torch.int8, device=w.device)
    s = torch.empty(N, dtype=torch.float32, device=w.device)
    for r in range(0, N, chunk):
        v = w[r:r + chunk].float()
        sc = v.abs().amax(-1).clamp_min(1e-12) / 127.0
        q[r:r + chunk] = (v / sc[:, None]).round().clamp(-127, 127).to(torch.int8)
        s[r:r + chunk] = sc
    return q, s


def skinny_linear_q8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, n_out: int | None = None,
                     cfg: tuple[int, int, int, int] | None = None) -> torch.Tensor:
    """x (M, K) bf16 @ dequant(q, s).T -> (M, n_out) in x's dtype (the first n_out weight rows)."""
    M, K = x.shape
    N = q.shape[0] if n_out is None else n_out
    # A4500 sweep (blade_draft_lmhead_bench.py): (64, 128, 3, 4) up to 32 rows, (128, 64, 4, 4) above
    bn, bk, stages, warps = cfg or ((64, 128, 3, 4) if M <= 32 else (128, 64, 4, 4))
    if K % bk:
        bk = 64
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    _skinny_q8_kernel[(triton.cdiv(N, bn),)](
        x, q, s, y, M, N, K, x.stride(0), q.stride(0), y.stride(0),
        BM=16 if M <= 16 else (32 if M <= 32 else 64), BN=bn, BK=bk, num_stages=stages, num_warps=warps,
    )
    return y


class Int8DraftHead:
    def __init__(self, weight: torch.Tensor, vocab: int):
        self.q, self.s = quantize_rows_int8(weight.detach())
        self.vocab = vocab
        self.max_m = _MAX_M

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        return skinny_linear_q8(hidden, self.q, self.s, self.vocab)


def attach_int8_lm_head(model) -> None:
    """Gives a DFlash draft model an int8 copy of its (shared) lm_head when OLALA_DRAFT_LMHEAD_INT8=1, sm_8x+, bf16,
    one tensor-parallel rank, a plain logits processor (no scale / soft cap / draft vocabulary mapping)."""
    if not _ENABLED:
        return
    lm_head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    w = getattr(lm_head, "weight", None)
    if w is None or lp is None or not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2 or w.stride(-1) != 1:
        return
    if torch.cuda.get_device_capability(w.device)[0] < 8 or w.shape[1] % 64:
        return
    from vllm.distributed import get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() != 1 or getattr(model, "draft_id_to_target_id", None) is not None:
        return
    if lp.scale != 1.0 or lp.soft_cap is not None or lp.logits_as_input:
        return
    model._olala_q8_lm_head = Int8DraftHead(w, min(lp.org_vocab_size, w.shape[0]))
