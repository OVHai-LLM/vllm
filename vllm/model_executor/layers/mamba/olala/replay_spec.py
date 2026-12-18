# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ReplaySSM speculative verification for the Olala Mamba-3 MIMO layers (Liou et al., "ReplaySSM: Cache SSM
Inputs, Not State", arXiv 2610.13778, Algorithm 2), adapted to the trapezoidal, rotary, rank-R update.

Why: the conventional verify (``OlalaMamba3Mixer._decode_spec``) writes one full fp32 state per verified
position (1 + num_spec state slots of 1.6 MB per layer and request, plus the writes themselves). Here every
request keeps ONE state page: a checkpoint ``S_c`` (the anchor) and a ring of the inputs of the tokens since, so
verifying ``q`` tokens reads ``S_c`` once and writes nothing but ring records; the draft tokens never enter the
state, and the checkpoint is rewritten only by a flush, from committed tokens only.

Per request (``spec_state_shapes``), after the decode pools (angle, anchor, kp, vp):
  angle   (H, NA)            fp32   rotary phase after the last committed token
  anchor  (H, D, S)          fp32, or Q16 (int16 offset-binary mantissas, as OLALA_SSM_Q16) with
  [asc]   (H, D, 2)          fp32   its scales, one per half row (Q16 only)
  kp, vp  (R, H, S) / (H, D) bf16   B' and x of the token just before the window (window index 0)
  xr      (H, LT, D)         bf16   ring: x of each token
  bsh     (LT, R, S)         bf16   ring: B of each token before bias and rotation, shared by the heads
  scr     (H, LT, 4)         fp32   ring: (A dt, gamma, beta, 0)
  cnt     (H, 4)             int32  (committed records h, pending records, ring origin, 0)
  angr    (H, LT, NA)        fp32   ring: rotary phase of each token (the kernel re-rotates B with it)
  [rd]    (H, D, S)          fp8    e4m3 read copy of the checkpoint (Q16 only), in mma fragment order
                                    (``rd_fragment_order``), with
  [rds]   (H, D)             fp32   one scale per row
with LT = max(L, T) + T ring entries (L = flush window, T = 1 + num_spec): a step's committed records and the
records it appends never overlap, so the heads can share ``bsh`` (written by one of them). Window index k >= 1
lives at ring entry ``(origin + k - 1) % LT``; entries 1..h are committed, the next ``pending`` were written by
the last verify. Q16 anchor (``OLALA_REPLAY_SPEC_ANCHOR=q16``, default): the steps without a flush read the fp8
copy (it never feeds the recurrence), flushes accumulate from the Q16 anchor in fp32, rewrite both copies and read
the new Q16 anchor; ``fp32`` keeps an fp32 anchor read every step.

One verify step (one CTA per request and head, csrc/mamba3_replay_verify.cu):
  1. commit: ``h += min(num_accepted_prev, pending)`` and the phase becomes the last committed token's. Rejected
     records simply stay beyond ``h`` and are overwritten (rollback = pointer move, no state traffic).
  2. flush, if ``h + q > L``: S_c <- e^{L_h} S_c + sum_{k<=h} w_k X_k (x) B'_k in fp32, the token ``h``
     becomes the token before the window, origin += h, h = 0.
  3. the q verify tokens: phases, B' / C' (bias + rotation, bf16), (A dt, gamma, beta) -> ring entries h+1..h+q.
  4. outputs without any intermediate state (output-only form): for token s at window index c = h + 1 + s,
         o_s = e^{L_c} S C'_s^T + sum_{k<=c} w_{k,c} X_k (B'_k C'_s^T),
         w_{k,c} = gamma_k e^{L_c - L_k} + beta_{k+1} e^{L_c - L_{k+1}}  (k < c),  w_{c,c} = gamma_c,  gamma_0 = 0,
     with X_k[p][r] = x_k[p] xproj[r][p] and L the cumulative A dt from the checkpoint; then the D skip, the
     z gate and the MIMO out-projection as in the decode step.
Same math and roundings as csrc/mamba3_replay_step.cu (fp32 operands of bf16 tensor-core products split in
hi + lo bf16 terms). The Triton reference of the fp32 / per-head-ring version is in git history (b04049d8a0).
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

from vllm.triton_utils import tl, triton


def replay_spec_anchor() -> str:
    """Checkpoint format of ReplaySSM verify: ``q16`` (Q16 anchor + fp8 read copy, default) or ``fp32``."""
    v = os.environ.get("OLALA_REPLAY_SPEC_ANCHOR", "q16").strip().lower()
    if v not in ("q16", "fp32"):
        raise ValueError(f"OLALA_REPLAY_SPEC_ANCHOR must be q16 or fp32, got {v!r}")
    return v


def spec_ring_len(buffer_len: int, spec_tokens: int) -> int:
    return max(buffer_len, spec_tokens) + spec_tokens


def spec_tokens_of_ring(ring_len: int, buffer_len: int) -> int:
    """Inverse of spec_ring_len."""
    return ring_len - buffer_len if ring_len - buffer_len < buffer_len else ring_len // 2


def spec_anchor_dtype() -> torch.dtype:
    return torch.int16 if replay_spec_anchor() == "q16" else torch.float32


def spec_state_shapes(nh: int, head_dim: int, d_state: int, mimo: int, num_angles: int, buffer_len: int,
                      spec_tokens: int) -> tuple[tuple[int, ...], ...]:
    """ReplaySSM-verify tensors following (angle, anchor, kp, vp) in the Mamba3 state tuple."""
    lt = spec_ring_len(buffer_len, spec_tokens)
    ring = ((nh, lt, head_dim), (lt, mimo, d_state), (nh, lt, 4), (nh, 4), (nh, lt, num_angles))
    if replay_spec_anchor() == "q16":
        return ((nh, head_dim, 2),) + ring + ((nh, head_dim, d_state), (nh, head_dim))
    return ring


def spec_state_dtypes() -> tuple[torch.dtype, ...]:
    ring = (torch.bfloat16, torch.bfloat16, torch.float32, torch.int32, torch.float32)
    if replay_spec_anchor() == "q16":
        return (torch.float32,) + ring + (torch.float8_e4m3fn, torch.float32)
    return ring


def rd_fragment_order(rd: torch.Tensor) -> torch.Tensor:
    """(..., D=64, S=128) row-major -> the kernel's order: for row tile rt (16 rows) and lane (g, qd), 64 B over the
    k-steps ks of 16 columns, each the four m16n8k16 A registers (rows g / g + 8, columns 2 qd / 8 + 2 qd), 2 B each."""
    lead = rd.shape[:-2]
    v = rd.reshape(*lead, 4, 2, 8, 8, 2, 4, 2)   # rt, jr, g | ks, jc, qd, b
    n = len(lead)
    v = v.permute(*range(n), n, n + 2, n + 5, n + 3, n + 4, n + 1, n + 6)   # rt, g, qd, ks, jc, jr, b
    return v.reshape(rd.shape)


def unpack_pools(pools: tuple[torch.Tensor, ...]) -> dict:
    """Name the state tensors of either layout (9 tensors: fp32 anchor; 12: Q16 anchor + fp8 copy)."""
    if len(pools) >= 12 and pools[1].dtype == torch.int16:
        names = ("angle", "anchor", "kp", "vp", "asc", "xr", "bsh", "scr", "cnt", "angr", "rd", "rds")
    else:
        names = ("angle", "anchor", "kp", "vp", "xr", "bsh", "scr", "cnt", "angr")
    return dict(zip(names, pools))


@triton.jit
def _spec_reset_kernel(cnt_ptr, s_cnt, slots_ptr, NC, BLK: tl.constexpr):
    i = tl.program_id(0)
    slot = tl.load(slots_ptr + i).to(tl.int64)
    if slot <= 0:
        return
    o = tl.arange(0, BLK)
    tl.store(cnt_ptr + slot * s_cnt + o, tl.zeros([BLK], dtype=tl.int32), mask=o < NC)


def replay_spec_reset(pools: tuple[torch.Tensor, ...], slots: torch.Tensor) -> None:
    """After a prefill: the anchor / kp / vp / angle hold the prompt's state; the ring is empty. With a Q16 anchor,
    the fp8 read copy is rebuilt from it (one scale per row, round to nearest, as the flush writes it)."""
    n = slots.numel()
    if n == 0:
        return
    p = unpack_pools(pools)
    cnt = p["cnt"]
    nc = cnt.shape[1] * cnt.shape[2]
    _spec_reset_kernel[(n,)](cnt, cnt.stride(0), slots, nc, BLK=triton.next_power_of_2(nc), num_warps=1)
    if "rd" in p:
        idx = slots.long().clamp_min(0)   # padding slots (<= 0) only rewrite the null block
        q = p["anchor"][idx].to(torch.int32) ^ -32768   # offset binary -> signed mantissa
        st = (q.view(*q.shape[:-1], 2, q.shape[-1] // 2).float() * p["asc"][idx][..., None]).flatten(-2)
        amax = st.abs().amax(-1)
        sc = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
        p["rd"][idx] = rd_fragment_order((st / sc[..., None]).clamp(-448.0, 448.0).to(p["rd"].dtype))
        p["rds"][idx] = sc


_F32: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _f32(w: torch.Tensor) -> torch.Tensor:
    """fp32 copy of a small constant parameter, cached by storage (stable address for CUDA graphs)."""
    if w.dtype == torch.float32:
        return w
    e = _F32.get(w.data_ptr())
    if e is None:
        e = _F32[w.data_ptr()] = (w, w.detach().float().contiguous())
    return e[1]


@lru_cache(maxsize=1)
def _load_cuda():
    from vllm.model_executor.layers.mamba.olala.jit import load_extension

    major, minor = torch.cuda.get_device_capability()
    sm = f"{major}{minor}"
    return load_extension(f"olala_mamba3_replay_verify_sm{sm}", "mamba3_replay_verify.cu",
                          ["-O3", "-std=c++20", f"-gencode=arch=compute_{sm},code=sm_{sm}"])


def replay_verify(pools, x, z, A, dt, trap, bn_cn, angle_proj, bias_q, bias_k, xproj, zproj, outproj, Dp,
                  slots, qsl, num_accepted, y, buffer_len: int, max_qlen: int) -> None:
    """ReplaySSM verify of the decode tokens (qsl-delimited per request, decodes first).

    pools: the Mamba3 state tuple (see the module docstring); x, z: (N, H, D) bf16; A, dt, trap: (N, H) fp32;
    bn_cn: (N, 2, R, S) normalized B / C before bias and rotation; angle_proj: (N, NA) row view;
    bias_q / bias_k: (R, H, S); xproj / zproj / outproj: (R, H, D); Dp: (H,);
    slots: (nd,) state slot per request; num_accepted: (nd,) last step's accepted tokens; y: (N, H, D)."""
    p = unpack_pools(pools)
    if slots.shape[0] == 0:
        return
    # the committed window holds up to max(L, T) records, T the configured verify length (not this batch's)
    t_cfg = spec_tokens_of_ring(p["xr"].shape[2], buffer_len)
    assert max_qlen <= t_cfg, (max_qlen, t_cfg)
    rd = p["rd"].view(torch.uint8) if "rd" in p else None
    _load_cuda().verify(p["angle"], p["anchor"], p.get("asc"), rd, p.get("rds"), p["kp"], p["vp"], p["xr"],
                        p["bsh"], p["scr"], p["cnt"], p["angr"], x, z, A, dt, trap, bn_cn, angle_proj,
                        bias_q, bias_k, xproj, zproj, outproj, _f32(Dp), slots, qsl, num_accepted, y,
                        buffer_len, t_cfg)
