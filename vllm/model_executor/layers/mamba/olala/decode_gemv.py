# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-token GEMV for Olala's decode projections.

cuBLAS's batch-1 kernels sit on a ~4.2 us floor whatever the matrix size,
so the many small projections of a decode step (latent MoE, in_proj_dyn,
TPA factors) run at well under 1 TB/s. This streaming kernel — each program
owns BN output rows and walks K in BK chunks — is 2.5-3 us on those shapes
and also ahead of cuBLAS on the large ones (measured under CUDA graphs on
GH200). For 2..64 rows the skinny kernel puts the weight tile on the MMA's M
side so every weight byte is still read once (cuBLAS picks 55-95 % of the
copy bandwidth there on an A4500, the skinny kernel 80-97 %).

On sm_8x, decode_gemv / linear_sm8x dispatch up to 128 rows (speculative verify
steps) through per-shape configs of the M-tiled / stream-K variants
(_SM8X_TABLE), and entry_gemm_sm8x merges the bf16x2 MoE router into the MoE
input GEMM. OLALA_SKINNY_SM8X=0 / OLALA_MOE_ENTRY8=0 restore the previous paths.
"""

import os
from functools import cache

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


_DISABLED = os.environ.get("OLALA_GEMV", "1") == "0"


@triton.jit
def _gemv_m1_kernel(
    x_ptr, w_ptr, y_ptr, N, K, stride_wn,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros([BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=n_mask[:, None], other=0.0,
        )
        x = tl.load(x_ptr + offs_k)
        acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _gemv_m1_full_kernel(
    x_ptr, w_ptr, y_ptr, N, K, stride_wn,
    BN: tl.constexpr, BK: tl.constexpr,
):
    """Whole (padded) K extent per program: every load is in flight at once
    instead of walking K in a dependent loop."""
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    n_mask = offs_n < N
    k_mask = offs_k < K
    w = tl.load(
        w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
        mask=n_mask[:, None] & k_mask[None, :], other=0.0,
    )
    x = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0)
    acc = tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


@cache
def is_blackwell() -> bool:
    return torch.cuda.get_device_capability()[0] >= 10


def _decode_gemv_blackwell(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """B300 (weights streamed from HBM, CUDA graphs): the full-K kernel is
    2.7 us on the latent MoE projections where the K loop takes 4-12 us, and
    3.8 / 5.1 us on mixer_proj (K = 3072 / 4608) vs 4.5 / 9.0 us. Wide outputs
    (N >= 4096: in_proj, the TPA projections) are faster on cuBLAS."""
    N, K = weight.shape
    bk = triton.next_power_of_2(K)
    if N >= 4096 or bk > 8192:
        return F.linear(x, weight)
    if bk <= 2048:
        bn, nw = 2, 8
    elif bk <= 4096:
        bn, nw = 1, 4
    else:
        bn, nw = 2, 2
    y = torch.empty(1, N, dtype=x.dtype, device=x.device)
    _gemv_m1_full_kernel[(triton.cdiv(N, bn),)](
        x, weight, y, N, K, weight.stride(0), BN=bn, BK=bk, num_warps=nw,
    )
    return y


@triton.jit
def _skinny_kernel(
    x_ptr, w_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """``y = x @ w.T`` for a few rows of x: the BN weight rows are the MMA's M side and the
    BM <= 64 rows of x its N side, so every weight byte is read once."""
    pid = tl.program_id(0)
    offs_n = pid * BN + tl.arange(0, BN)
    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + offs_k[:, None]
    n_ok = offs_n[:, None] < N
    m_ok = offs_m[None, :] < M
    acc = tl.zeros([BN, BM], dtype=tl.float32)
    for _ in range(0, K, BK):
        w = tl.load(w_ptrs, mask=n_ok, other=0.0)
        x = tl.load(x_ptrs, mask=m_ok, other=0.0)
        acc = tl.dot(w, x, acc)
        w_ptrs += BK
        x_ptrs += BK
    y_ptrs = y_ptr + offs_m[None, :] * stride_ym + offs_n[:, None]
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=n_ok & m_ok)


def skinny_linear(
    x: torch.Tensor, weight: torch.Tensor, cfg: tuple[int, int, int, int] | None = None
) -> torch.Tensor:
    """``x @ weight.T`` for M <= 64 rows (K % BK == 0); ``cfg`` = (BN, BK, stages, warps)."""
    M, K = x.shape
    N = weight.shape[0]
    bn, bk, stages, warps = cfg or _skinny_cfg(M, N, K)
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    _skinny_kernel[(triton.cdiv(N, bn),)](
        x, weight, y, M, N, K, x.stride(0), weight.stride(0), y.stride(0),
        BM=16 if M <= 16 else (32 if M <= 32 else 64), BN=bn, BK=bk,
        num_stages=stages, num_warps=warps,
    )
    return y


def _skinny_cfg(M: int, N: int, K: int) -> tuple[int, int, int, int]:
    # Sweep of the decode shapes on an RTX A4500 (graphed, weights from DRAM): 88-97 % of the
    # copy bandwidth up to 32 rows, 80-88 % at 64; split-K never won.
    if M > 32 and N > 1536 and K < 3072:
        return 64, 64, 3, 4
    return 32, 128, 4, (8 if M > 32 else 4)


# ---------------------------------------------------------------------------------------------
# sm_8x (Ampere / Ada) skinny GEMMs for 1..128 rows: speculative verify steps (1-8 requests x 16
# tokens) and plain decode. Same idea as _skinny_kernel (the weight streams from DRAM once, the few
# activation rows come from L2), plus: M tiles (BM <= 128; the M tiles of one weight block are
# adjacent programs, so the block is read from DRAM once and from L2 by the others), either operand
# on the MMA's M side, and a deterministic stream-K variant for the compute-bound wide projections at
# 80-128 rows (split-K, tried in the same sweep, never won on these shapes).
# ---------------------------------------------------------------------------------------------


@triton.jit
def _skinny_tile(
    x_ptr, w_ptr, offs_m, offs_n, m_ok, n_ok, k0, k_len, stride_xm, stride_wn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, X_ON_A: tl.constexpr,
):
    """fp32 ``w[offs_n, k0:k0+k_len] @ x[offs_m, k0:k0+k_len].T`` as [BN, BM] (or its transpose
    [BM, BN] with X_ON_A)."""
    offs_k = k0 + tl.arange(0, BK)
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
    if X_ON_A:
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for _ in range(0, k_len, BK):
            w = tl.load(w_ptrs, mask=n_ok[:, None], other=0.0)
            x = tl.load(x_ptrs, mask=m_ok[:, None], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
            w_ptrs += BK
            x_ptrs += BK
    else:
        x_ptrs = x_ptr + offs_m[None, :] * stride_xm + offs_k[:, None]
        acc = tl.zeros([BN, BM], dtype=tl.float32)
        for _ in range(0, k_len, BK):
            w = tl.load(w_ptrs, mask=n_ok[:, None], other=0.0)
            x = tl.load(x_ptrs, mask=m_ok[None, :], other=0.0)
            acc = tl.dot(w, x, acc)
            w_ptrs += BK
            x_ptrs += BK
    return acc


@triton.jit
def _store_tile(
    y_ptr, acc, offs_m, offs_n, m_ok, n_ok, stride_ym, X_ON_A: tl.constexpr,
):
    if X_ON_A:
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc.to(y_ptr.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :],
        )
    else:
        tl.store(
            y_ptr + offs_m[None, :] * stride_ym + offs_n[:, None],
            acc.to(y_ptr.dtype.element_ty), mask=n_ok[:, None] & m_ok[None, :],
        )


@triton.jit
def _tile_idx(BM: tl.constexpr, BN: tl.constexpr, X_ON_A: tl.constexpr):
    """Row-major offsets of an accumulator tile in a stream-K workspace slot."""
    if X_ON_A:
        return tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
    else:
        return tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]


@triton.jit(do_not_specialize=["M"])
def _skinny_mt_kernel(
    x_ptr, w_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, X_ON_A: tl.constexpr,
):
    """``y = x @ w.T``; program = (weight block, M tile), M tile fastest."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    n_ok = offs_n < N
    m_ok = offs_m < M
    acc = _skinny_tile(
        x_ptr, w_ptr, offs_m, offs_n, m_ok, n_ok, 0, K, stride_xm, stride_wn, BM, BN, BK, X_ON_A,
    )
    _store_tile(y_ptr, acc, offs_m, offs_n, m_ok, n_ok, stride_ym, X_ON_A)


@triton.jit(do_not_specialize=["M"])
def _skinny_sk_kernel(
    x_ptr, w_ptr, y_ptr, ws_ptr, cnt_ptr, M, N, K, stride_xm, stride_wn, stride_ym, G, MAXC,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, X_ON_A: tl.constexpr,
):
    """Stream-K ``y = x @ w.T``: the G programs split the (tile, BK step) iterations evenly, which
    removes the wave-quantization tail of the compute-bound sizes (7344 rows = 115 64-row blocks
    for 56 SMs). One tile segment at a time (the pipelined K loop stays innermost: a flat loop
    over all iterations with the epilogue inside measured 30-40 % slower). A tile cut between
    programs gets its fp32 partials summed in K order by its last-arriving program (atomic
    ticket; deterministic)."""
    g = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_tiles = tl.cdiv(N, BN) * num_m
    iters = K // BK
    work = num_tiles * iters
    it = g * work // G
    end = (g + 1) * work // G
    while it < end:
        t = it // iters
        ks = it - t * iters
        ke = tl.minimum(iters, ks + end - it)
        pid_m = t % num_m
        pid_n = t // num_m
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_m = pid_m * BM + tl.arange(0, BM)
        n_ok = offs_n < N
        m_ok = offs_m < M
        acc = _skinny_tile(
            x_ptr, w_ptr, offs_m, offs_n, m_ok, n_ok, ks * BK, (ke - ks) * BK, stride_xm,
            stride_wn, BM, BN, BK, X_ON_A,
        )
        if (ks == 0) & (ke == iters):
            _store_tile(y_ptr, acc, offs_m, offs_n, m_ok, n_ok, stride_ym, X_ON_A)
        else:
            g0 = ((t * iters + 1) * G - 1) // work
            g1 = ((t + 1) * iters * G - 1) // work
            ti = _tile_idx(BM, BN, X_ON_A)  # here, not hoisted: it would stay live in registers
            tl.store(ws_ptr + (t * MAXC + g - g0) * (BM * BN) + ti, acc, cache_modifier=".cg")
            tl.debug_barrier()
            ticket = tl.atomic_add(cnt_ptr + t, 1, sem="acq_rel", scope="gpu")
            if ticket == g1 - g0:
                tot = tl.load(ws_ptr + t * MAXC * (BM * BN) + ti, cache_modifier=".cg")
                for c in range(1, g1 - g0 + 1):
                    tot += tl.load(ws_ptr + (t * MAXC + c) * (BM * BN) + ti, cache_modifier=".cg")
                _store_tile(y_ptr, tot, offs_m, offs_n, m_ok, n_ok, stride_ym, X_ON_A)
                tl.atomic_xchg(cnt_ptr + t, 0, sem="relaxed", scope="gpu")
        it = t * iters + ke


@cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache
def _sk_max_contrib(num_tiles: int, iters: int, G: int) -> int:
    work = num_tiles * iters
    return max(
        ((t + 1) * iters * G - 1) // work - ((t * iters + 1) * G - 1) // work + 1
        for t in range(num_tiles)
    )


_TICKETS: dict[torch.device, torch.Tensor] = {}
_TICKETS_N = 4096


def _tickets(device: torch.device) -> torch.Tensor:
    """Stream-K tickets (int32, zero between launches: each tile's last program re-arms its own).
    Allocated once per device, before any CUDA graph capture uses them (first eager call)."""
    t = _TICKETS.get(device)
    if t is None:
        t = torch.zeros(_TICKETS_N, dtype=torch.int32, device=device)
        _TICKETS[device] = t
    return t


# (BN, BM, BK, SK, stages, warps, X_ON_A); SK = 1: one program per (weight block, M tile),
# SK = -p: stream-K over p programs per SM
SkinnyCfg = tuple[int, int, int, int, int, int, int]


def skinny_mt_linear(
    x: torch.Tensor, weight: torch.Tensor, cfg: SkinnyCfg, out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``x @ weight.T`` (bf16, unit inner strides, K % BK == 0) with an explicit SkinnyCfg."""
    M, K = x.shape
    N = weight.shape[0]
    bn, bm, bk, sk, stages, warps, xa = cfg
    y = out if out is not None else torch.empty(
        M, N, dtype=out_dtype or x.dtype, device=x.device
    )
    num_m = triton.cdiv(M, bm)
    n_tiles = triton.cdiv(N, bn) * num_m
    if sk < 0:
        # stream-K over G = -sk programs per SM
        G = -sk * _num_sms(x.device.index if x.device.index is not None else torch.cuda.current_device())
        iters = K // bk
        G = min(G, n_tiles * iters)
        maxc = _sk_max_contrib(n_tiles, iters, G)
        ws = torch.empty(n_tiles * maxc * bn * bm, dtype=torch.float32, device=x.device)
        cnt = _tickets(x.device)
        assert n_tiles <= cnt.numel()
        _skinny_sk_kernel[(G,)](
            x, weight, y, ws, cnt, M, N, K, x.stride(0), weight.stride(0), y.stride(0), G, maxc,
            BM=bm, BN=bn, BK=bk, X_ON_A=xa, num_stages=stages, num_warps=warps,
        )
        return y
    assert sk == 1
    _skinny_mt_kernel[(n_tiles,)](
        x, weight, y, M, N, K, x.stride(0), weight.stride(0), y.stride(0),
        BM=bm, BN=bn, BK=bk, X_ON_A=xa, num_stages=stages, num_warps=warps,
    )
    return y


@triton.jit(do_not_specialize=["M"])
def _entry8_kernel(
    x_ptr, w_ptr, r_ptr, y_ptr, lg_ptr, M, N_IN, E, K,
    stride_xm, stride_wn, stride_rn, stride_ym, stride_lm,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, RBN: tl.constexpr,
    TWO_PARTS: tl.constexpr, X_ON_A: tl.constexpr,
):
    """MoE entry for decode / verify batches: ``y = x @ w.T`` (bf16 out: [fc1_latent ; shared_up])
    and the router logits ``x @ hi.T + x @ lo.T`` (fp32 out; ``r = [hi ; lo]``, [2E, K] bf16, or
    ``[hi]`` alone without TWO_PARTS) in one launch. Router blocks (RBN experts, twice the K loop)
    come first, then the BN-row blocks of w; M tile fastest."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_ok = offs_m < M
    n_router = tl.cdiv(E, RBN)
    if pid_n < n_router:
        offs_e = pid_n * RBN + tl.arange(0, RBN)
        e_ok = offs_e < E
        # (names differ between the branches: their tiles may have different shapes)
        acc_hi = _skinny_tile(
            x_ptr, r_ptr, offs_m, offs_e, m_ok, e_ok, 0, K, stride_xm, stride_rn,
            BM, RBN, BK, X_ON_A,
        )
        if TWO_PARTS:
            acc_lo = _skinny_tile(
                x_ptr, r_ptr + E * stride_rn, offs_m, offs_e, m_ok, e_ok, 0, K, stride_xm,
                stride_rn, BM, RBN, BK, X_ON_A,
            )
            acc_hi = acc_hi + acc_lo
        _store_tile(lg_ptr, acc_hi, offs_m, offs_e, m_ok, e_ok, stride_lm, X_ON_A)
    else:
        offs_n = (pid_n - n_router) * BN + tl.arange(0, BN)
        n_ok = offs_n < N_IN
        acc_w = _skinny_tile(
            x_ptr, w_ptr, offs_m, offs_n, m_ok, n_ok, 0, K, stride_xm, stride_wn,
            BM, BN, BK, X_ON_A,
        )
        _store_tile(y_ptr, acc_w, offs_m, offs_n, m_ok, n_ok, stride_ym, X_ON_A)


# (BN, RBN, BM, BK, stages, warps, X_ON_A)
EntryCfg = tuple[int, int, int, int, int, int, int]


def entry_gemm_sm8x(
    x: torch.Tensor, w_in: torch.Tensor, router_w: torch.Tensor, num_experts: int,
    cfg: EntryCfg | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x @ w_in.T [bf16], router logits [fp32])`` with ``router_w`` = [hi ; lo] ([2E, K]) or hi
    ([E, K]): the logits are ``x @ hi.T + x @ lo.T``, each part an fp32-accumulated dot, as
    ``_olala_router_logits`` computes them."""
    M, K = x.shape
    N_IN = w_in.shape[0]
    E = num_experts
    two = router_w.shape[0] == 2 * E
    bn, rbn, bm, bk, stages, warps, xa = cfg or entry8_cfg(M)
    y = torch.empty(M, N_IN, dtype=x.dtype, device=x.device)
    lg = torch.empty(M, E, dtype=torch.float32, device=x.device)
    num_m = triton.cdiv(M, bm)
    grid = ((triton.cdiv(E, rbn) + triton.cdiv(N_IN, bn)) * num_m,)
    _entry8_kernel[grid](
        x, w_in, router_w, y, lg, M, N_IN, E, K,
        x.stride(0), w_in.stride(0), router_w.stride(0), y.stride(0), lg.stride(0),
        BM=bm, BN=bn, BK=bk, RBN=rbn, TWO_PARTS=two, X_ON_A=xa,
        num_stages=stages, num_warps=warps,
    )
    return y, lg


# RTX A4500 sweep of the Olala entry ([fc1_latent ; shared_up] 1920 x 1536 + bf16x2 router 2 x 256
# experts), us: 15.9 / 16.7 / 17.0 / 18.6 / 24.1 at 1 / 16 / 32 / 64 / 128 rows vs 17.9 / 26.7 / 27.1 /
# 25.6 / 38.0 for the cuBLAS router GEMM + add + input GEMM (floor 13.1). (max rows, config); None:
# not merged at that size.
_ENTRY8_TABLE: list[tuple[int, EntryCfg | None]] = [
    (16, (32, 16, 16, 256, 4, 4, 0)),
    (32, (128, 16, 32, 64, 4, 4, 0)),
    (48, (64, 16, 64, 128, 3, 4, 0)),
    (64, (64, 16, 64, 64, 5, 4, 1)),
    (96, (64, 16, 128, 64, 4, 8, 0)),
    (112, (64, 16, 128, 64, 4, 8, 1)),
    (128, (64, 16, 128, 64, 4, 4, 1)),
]


def entry8_cfg(M: int) -> EntryCfg | None:
    for mx, c in _ENTRY8_TABLE:
        if M <= mx:
            return c
    return None


def mm_f32_small(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``torch.mm(x, weight.T, out_dtype=float32)`` for the MoE entry GEMM at decode sizes.

    cuBLAS's fp32-output kernels at 1-8 rows sit at 6-10 us on B300 for the 2176x1536 entry
    weight; the full-K GEMV is 3.1 us at one row and the skinny kernel ~5 us at 2-8 rows (same
    values: fp32 accumulation, bit-identical to cuBLAS on random data). ``OLALA_ENTRY_GEMV=0``
    keeps cuBLAS."""
    M, K = x.shape
    N = weight.shape[0]
    if (
        _ENTRY_GEMV and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        and x.stride(1) == 1 and weight.stride(1) == 1 and M <= 8 and K <= 4096 and is_blackwell()
    ):
        y = torch.empty(M, N, dtype=torch.float32, device=x.device)
        if M == 1:
            _gemv_m1_full_kernel[(N,)](
                x, weight, y, N, K, weight.stride(0), BN=1, BK=triton.next_power_of_2(K), num_warps=4,
            )
        elif K % 256 == 0:
            _skinny_kernel[(triton.cdiv(N, 16),)](
                x, weight, y, M, N, K, x.stride(0), weight.stride(0), y.stride(0),
                BM=16, BN=16, BK=256, num_stages=4, num_warps=4,
            )
        else:
            return torch.mm(x, weight.T, out_dtype=torch.float32)
        return y
    return torch.mm(x, weight.T, out_dtype=torch.float32)


_ENTRY_GEMV = os.environ.get("OLALA_ENTRY_GEMV", "1") == "1"
SKINNY_MAX_M = 64
_SKINNY = os.environ.get("OLALA_SKINNY", "1") == "1"


@cache
def is_sm8x() -> bool:
    return torch.cuda.get_device_capability()[0] == 8


# sm_8x dispatch of the dense decode / verify GEMMs (decode_gemv, linear_sm8x) up to SKINNY8_MAX_M
# rows through the per-shape configs below. OLALA_SKINNY_SM8X=0 restores the previous dispatch
# (skinny kernel up to 64 rows with _skinny_cfg, cuBLAS above and for the medium MoE projections).
_SM8X = os.environ.get("OLALA_SKINNY_SM8X", "1") == "1"
SKINNY8_MAX_M = 128

# RTX A4500 sweep (blade_dense_bench.py: weights cycled over > 72 MB, CUDA graphs), per Olala shape
# (N, K): [(max rows, config | "old" | "cublas"), ...]. "old" keeps the previous dispatch (GEMV /
# _skinny_kernel: bit-identical decode where the new configs do not win).
_SM8X_TABLE: dict[tuple[int, int], list[tuple[int, "SkinnyCfg | str"]]] = {
    (7344, 1536): [  # Mamba in_proj + in_proj_dyn
        (8, "old"),
        (16, (64, 16, 64, 1, 3, 4, 0)),
        (32, (64, 32, 64, 1, 3, 4, 0)),
        (64, "old"),
        (128, (64, 128, 64, -1, 4, 8, 0)),
    ],
    (7300, 1536): [  # TPA concatenated input projections
        (4, "old"),
        (8, (32, 16, 64, 1, 3, 4, 0)),
        (16, (64, 16, 64, 1, 3, 4, 0)),
        (32, (64, 32, 64, 1, 3, 4, 0)),
        (64, "old"),
        (128, (64, 128, 64, -1, 4, 8, 0)),
    ],
    (4608, 1536): [  # TPA gate_proj
        (8, "old"),
        (16, (64, 16, 64, 1, 3, 4, 0)),
        (32, (128, 32, 64, 1, 3, 4, 0)),
        (64, "old"),
        (80, (64, 64, 64, 1, 3, 4, 0)),
        (96, (128, 32, 64, 1, 3, 4, 0)),
        (128, (128, 128, 64, 1, 3, 8, 0)),
    ],
    (1536, 3072): [  # Mamba mixer_proj
        (48, "old"),
        (64, (64, 32, 128, 1, 4, 4, 0)),
        (112, (64, 64, 64, 1, 5, 4, 0)),
        (128, (64, 64, 64, 1, 5, 8, 1)),
    ],
    (1536, 4608): [  # TPA mixer_proj
        (48, "old"),
        (64, (64, 32, 128, 1, 4, 4, 0)),
        (112, (64, 64, 64, 1, 5, 4, 0)),
        (128, "old"),
    ],
    (1920, 1536): [  # MoE [fc1_latent ; shared_up] (entry merge off)
        (4, "old"),
        (16, (64, 16, 128, 1, 4, 4, 0)),
        (32, (64, 32, 128, 1, 4, 4, 0)),
        (48, (64, 64, 64, 1, 5, 8, 1)),
        (64, (64, 64, 64, 1, 5, 4, 0)),
        (96, (128, 32, 64, 1, 4, 4, 0)),
        (112, (64, 64, 64, 1, 4, 4, 0)),
        (128, (128, 64, 64, 1, 4, 8, 0)),
    ],
    (1536, 1920): [  # MoE [fc2_latent | shared_down]
        (32, "old"),
        (48, (64, 32, 128, 1, 4, 4, 0)),
        (64, (64, 32, 64, 1, 5, 4, 0)),
        (128, (64, 64, 64, 1, 5, 4, 0)),
    ],
    (2560, 1536): [  # dense-MLP up (shared | extra)
        (4, "old"),
        (8, (64, 16, 128, 1, 4, 4, 0)),
        (32, "old"),
        (48, (64, 64, 64, 1, 4, 8, 1)),
        (64, (64, 64, 64, 1, 4, 4, 0)),
        (80, (64, 128, 64, 1, 4, 8, 0)),
        (128, "old"),
    ],
    (1536, 2560): [  # dense-MLP down
        (32, "old"),
        (64, (64, 32, 128, 1, 4, 4, 0)),
        (128, (64, 64, 64, 1, 5, 4, 0)),
    ],
}


def _sm8x_generic(M: int, N: int, K: int) -> "SkinnyCfg | str":
    """Shapes outside the table: the previous dispatch."""
    return "old"


def sm8x_cfg(M: int, N: int, K: int) -> "SkinnyCfg | str | None":
    """Config of the sm_8x skinny dispatch for an (M, N, K) GEMM, "old", "cublas", or None when
    the sm_8x dispatch is off / does not apply (callers keep their previous path)."""
    if not _SM8X or M > SKINNY8_MAX_M or M < 1:
        return None
    rows = _SM8X_TABLE.get((N, K))
    if rows is None:
        return _sm8x_generic(M, N, K)
    for mx, c in rows:
        if M <= mx:
            return c
    return "cublas"


def sm8x_skinny_wins(M: int, N: int, K: int) -> bool:
    """True where decode_gemv runs a tuned skinny config on this GPU (sm_8x)."""
    return is_sm8x() and isinstance(sm8x_cfg(M, N, K), tuple)


def _sm8x_dispatch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    M, K = x.shape
    N = weight.shape[0]
    c = sm8x_cfg(M, N, K)
    if c is None or c == "old":
        return None
    if c == "cublas":
        return F.linear(x, weight)
    if (
        x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        and x.stride(1) == 1 and weight.stride(1) == 1 and K % c[2] == 0
    ):
        return skinny_mt_linear(x, weight, c)
    return None


def linear_sm8x(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(x, weight)``; on sm_8x with the tuned dispatch on, decode_gemv (skinny kernels
    where they beat cuBLAS). Other GPUs: exactly F.linear."""
    if _SM8X and x.is_cuda and is_sm8x():
        return decode_gemv(x, weight)
    return F.linear(x, weight)


def decode_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for ``x: (M, K)``, ``weight: (N, K)``: the skinny kernel up to
    SKINNY_MAX_M rows (bf16), except single rows with K <= 1536 (triton GEMV, as fast there);
    F.linear otherwise. At one row the GEMV's 128-wide K blocks are slow for K = 1920 (w_out:
    53 % of the copy bandwidth vs 89 % on an A4500). Blackwell keeps its own dispatch: the full-K
    GEMV at one row, F.linear otherwise."""
    M = x.shape[0]
    if x.is_cuda and is_blackwell():
        if M != 1 or x.dtype != weight.dtype or _DISABLED:
            return F.linear(x, weight)
        return _decode_gemv_blackwell(x, weight)
    if x.is_cuda and _SM8X and not _DISABLED and is_sm8x():
        y = _sm8x_dispatch(x, weight)
        if y is not None:
            return y
    N, K = weight.shape
    if _DISABLED or not x.is_cuda or x.dtype != weight.dtype or K % 128 != 0 or M > SKINNY_MAX_M:
        return F.linear(x, weight)
    if (
        (M != 1 or K > 1536) and _SKINNY and x.dtype == torch.bfloat16
        and x.stride(-1) == 1 and weight.stride(-1) == 1
    ):
        return skinny_linear(x, weight)
    if M != 1:
        return F.linear(x, weight)
    y = torch.empty(1, N, dtype=x.dtype, device=x.device)
    # HBM-streaming configs measured on GH200 (36 distinct weights, graphed):
    # wide outputs like 8 rows/program; narrow outputs want more programs.
    if N >= 4096:
        bn, bk, nw = 8, 512, 4
    elif K % 1024 == 0 and K >= 3072:
        bn, bk, nw = 4, 1024, 8
    else:
        bn, bk, nw = 4, (512 if K % 512 == 0 else 128), 8
    _gemv_m1_kernel[(triton.cdiv(N, bn),)](
        x, weight, y, N, K, weight.stride(0), BN=bn, BK=bk, num_warps=nw,
    )
    return y


def _olala_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return decode_gemv(x, weight)


def _olala_linear_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)


# Opaque to torch.compile so the M == 1 dispatch is re-evaluated per cudagraph
# capture instead of being specialized by the first (large) compile.
direct_register_custom_op(
    op_name="olala_linear",
    op_func=_olala_linear,
    mutates_args=[],
    fake_impl=_olala_linear_fake,
)


def olala_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.olala_linear(x, weight)


def cat_rows_shared(params: list[torch.nn.Parameter], pad_to: int = 1) -> torch.Tensor:
    """Row-concatenate ``params`` and rebind each one to its slice of the result.

    The concatenated decode weight then costs no extra memory (a separate copy
    is ~0.8 GB over the 36 layers, a fifth of the KV budget on a 20 GB GPU).
    Row slices of a contiguous tensor keep the parameters' shapes and strides,
    and in-place weight reloads (``param.data.copy_``) land in the shared
    storage, so the concatenation never goes stale.

    With ``pad_to`` > 1 the buffer gets zero rows up to a multiple of ``pad_to`` (the returned
    tensor includes them): cuBLAS picks Hopper kernels only for aligned output widths.
    """
    with torch.no_grad():
        n_rows = sum(p.shape[0] for p in params)
        n_pad = -(-n_rows // pad_to) * pad_to
        ref = params[0].data
        w = torch.zeros(n_pad, *ref.shape[1:], dtype=ref.dtype, device=ref.device)
        torch.cat([p.data for p in params], 0, out=w[:n_rows])
        off = 0
        for p in params:
            n = p.shape[0]
            p.data = w[off : off + n]
            off += n
    return w


def cat_cols_shared(params: list[torch.nn.Parameter], pad_to: int = 1) -> torch.Tensor:
    """Column-concatenate ``params`` ([N, K_i] each) into one [N, sum K_i (padded)] weight and rebind each one to
    its column slice (a strided view: no extra memory, in-place reloads land in the shared storage). Zero
    columns pad the width to a multiple of ``pad_to``; see :func:`cat_rows_shared`."""
    with torch.no_grad():
        k = sum(p.shape[1] for p in params)
        k_pad = -(-k // pad_to) * pad_to
        ref = params[0].data
        w = torch.zeros(ref.shape[0], k_pad, dtype=ref.dtype, device=ref.device)
        off = 0
        for p in params:
            n = p.shape[1]
            w[:, off : off + n].copy_(p.data)
            p.data = w[:, off : off + n]
            off += n
    return w

