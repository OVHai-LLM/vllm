# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative verification on the TPA-factorized KV cache (``OLALA_TPA_FACTOR=1``).

A verify step carries ``T = 1 + num_spec`` query tokens per decode request (the last sampled token and the
drafts). Three pieces, all CUDA-graph safe (device metadata only, static grid for a given batch):

* ``factor_spec_rows``: the factor rows ``[B' | C | D]`` of every verify token, written at its cache slot.
  Token ``t`` takes its token-shift predecessor from the batch (token ``t - 1`` of the same request) or, for
  the first verify token, from the shift pool entry of the last accepted token (same arithmetic and roundings
  as ``tpa_prefill._tpa_rows_kernel`` and the one-token decode write). The shift pools hold one entry per
  verify position inside the request's single state page (``OlalaTokenShiftState.entries``): each position's
  raw K/V and rank coefficients go to entry ``t``, and next step's acceptance selects entry
  ``num_accepted - 1`` without any copy. Rows of rejected drafts stay in the cache beyond the accepted length
  and are overwritten by the next step's tokens.

* ``factor_spec_attention``: causal attention of the ``T`` queries over the request's context. One program
  per (request, kv head, split): the ``GQ * T`` query rows of the kv head (4 heads x T tokens) attend to K/V
  tiles reconstructed in shared memory from the factor rows, with the dense-reconstruction roundings of the
  prefill path (``k = sum_r C B'_t + D B'_{t-1}`` in fp32, rounded to bf16). Query token ``t`` sees keys up
  to position ``seq_len - T + t``. Splits are combined by ``_spec_combine_kernel``.

The one-token decode kernel (CUDA, factor products straight from the rows) stays the path without
speculation: at T = 1 its 48 rows per request fill the MMA tiles, while at T >= 2 reconstructing a kv head's
K/V tile once for its 4T rows costs ~4x fewer tensor-core FLOPs than the factor products.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

from vllm.triton_utils import tl, tldevice, triton


# --------------------------------------------------------------------------
# Factor rows + per-position shift pools
# --------------------------------------------------------------------------


@triton.jit
def _spec_rows_kernel(
    Ak_ptr, Av_ptr, Bk_ptr, Bv_ptr, ak_ptr, av_ptr, rs,
    pos_ptr, slots_ptr, qsl_ptr, sslot_ptr, nacc_ptr,
    kpool_ptr, vpool_ptr, akpool_ptr, avpool_ptr, k0, k1, v0, v1, a0, a1, b0, b1,
    kw_ptr, eps,
    kplane_ptr, vplane_ptr, bstride, block_size,
    H: tl.constexpr, HP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
):
    """(request, verify token t): K and V factor rows [B' | C | D] of the token at its cache slot. The token
    shift seed of the first token is the pool entry of the last accepted token; later tokens take their
    predecessor from the batch. Same arithmetic and roundings as tpa_prefill._tpa_rows_kernel."""
    req = tl.program_id(0)
    t0 = tl.load(qsl_ptr + req)
    t_end = tl.load(qsl_ptr + req + 1)
    t = t0 + tl.program_id(1)
    if t >= t_end:
        return
    inb = t > t0
    sl = tl.load(sslot_ptr + req).to(tl.int64)
    e0 = tl.maximum(tl.load(nacc_ptr + req) - 1, 0).to(tl.int64)
    seed = t == t0
    hh = tl.arange(0, HP)
    hm = hh < H
    d = tl.arange(0, D)
    rr = tl.arange(0, R)
    t64 = t.to(tl.int64)
    p64 = t64 - 1
    keep = tl.load(pos_ptr + t) != 0
    a_k = tl.where(keep, tl.sigmoid(tl.load(ak_ptr + t64 * rs + hh, mask=hm, other=0.0).to(tl.float32)), 0.0)
    a_v = tl.where(keep, tl.sigmoid(tl.load(av_ptr + t64 * rs + hh, mask=hm, other=0.0).to(tl.float32)), 0.0)
    k = tl.zeros([HP, D], dtype=tl.float32)
    kprev = tl.zeros([HP, D], dtype=tl.float32)
    for r in tl.static_range(R):
        a_r = tl.load(Ak_ptr + t64 * rs + hh * R + r, mask=hm, other=0.0).to(tl.float32)
        b_r = tl.load(Bk_ptr + t64 * rs + r * D + d).to(tl.float32)
        k += a_r[:, None] * b_r[None, :]
        ap_r = tl.load(Ak_ptr + p64 * rs + hh * R + r, mask=hm & inb, other=0.0).to(tl.float32)
        bp_r = tl.load(Bk_ptr + p64 * rs + r * D + d, mask=inb & (d < D), other=0.0).to(tl.float32)
        kprev += ap_r[:, None] * bp_r[None, :]
    k = k.to(tl.bfloat16).to(tl.float32) / R
    kprev = kprev.to(tl.bfloat16).to(tl.float32) / R
    kseed = tl.load(kpool_ptr + sl * k0 + e0 * k1 + hh[:, None] * D + d[None, :], mask=hm[:, None] & seed,
                    other=0.0).to(tl.bfloat16).to(tl.float32)
    kprev = tl.where(seed, kseed, kprev)
    a2 = a_k[:, None]
    ks = (a2 * kprev + (1.0 - a2) * k).to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(ks * ks, axis=1) / D + eps)  # [HP]
    slot = tl.load(slots_ptr + t).to(tl.int64)
    if slot < 0:
        return
    kw = (tl.load(kw_ptr + d).to(tl.float32) + 1.0).to(tl.bfloat16).to(tl.float32)
    kbase = kplane_ptr + (slot // block_size) * bstride + (slot % block_size) * (R * D + 2 * H * R)
    vbase = vplane_ptr + (slot // block_size) * bstride + (slot % block_size) * (R * D + 2 * H * R)
    rd = rr[:, None] * D + d[None, :]
    bk = tl.load(Bk_ptr + t64 * rs + rd).to(tl.float32)
    tl.store(kbase + rd, (bk * kw[None, :]).to(kplane_ptr.dtype.element_ty))
    tl.store(vbase + rd, tl.load(Bv_ptr + t64 * rs + rd).to(vplane_ptr.dtype.element_ty))
    hr = hh[:, None] * R + rr[None, :]
    m2 = hm[:, None]
    A = tl.load(Ak_ptr + t64 * rs + hr, mask=m2, other=0.0).to(tl.float32)
    Ap = tl.load(Ak_ptr + p64 * rs + hr, mask=m2 & inb, other=0.0).to(tl.float32)
    Ap = tl.where(seed, tl.load(akpool_ptr + sl * a0 + e0 * a1 + hr, mask=m2 & seed, other=0.0).to(tl.bfloat16)
                  .to(tl.float32), Ap)
    scale = ((1.0 - a_k) / R * inv)[:, None]
    dscale = (a_k / R * inv)[:, None]
    tl.store(kbase + R * D + hr, (A * scale).to(kplane_ptr.dtype.element_ty), mask=m2)
    tl.store(kbase + R * D + H * R + hr, (Ap * dscale).to(kplane_ptr.dtype.element_ty), mask=m2)
    V = tl.load(Av_ptr + t64 * rs + hr, mask=m2, other=0.0).to(tl.float32)
    Vp = tl.load(Av_ptr + p64 * rs + hr, mask=m2 & inb, other=0.0).to(tl.float32)
    Vp = tl.where(seed, tl.load(avpool_ptr + sl * b0 + e0 * b1 + hr, mask=m2 & seed, other=0.0).to(tl.bfloat16)
                  .to(tl.float32), Vp)
    tl.store(vbase + R * D + hr, (V * ((1.0 - a_v) / R)[:, None]).to(vplane_ptr.dtype.element_ty), mask=m2)
    tl.store(vbase + R * D + H * R + hr, (Vp * (a_v / R)[:, None]).to(vplane_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _spec_pools_kernel(
    Ak_ptr, Av_ptr, Bk_ptr, Bv_ptr, rs, qsl_ptr, sslot_ptr,
    kpool_ptr, vpool_ptr, akpool_ptr, avpool_ptr, k0, k1, v0, v1, a0, a1, b0, b1,
    H: tl.constexpr, HP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
):
    """(request, position t): shift pool entry (slot, t) <- raw k, v, A_k, A_v of verify token t."""
    req = tl.program_id(0)
    t = tl.program_id(1)
    q0 = tl.load(qsl_ptr + req)
    if t >= tl.load(qsl_ptr + req + 1) - q0:
        return
    sl = tl.load(sslot_ptr + req).to(tl.int64)
    if sl < 0:
        return
    l = (q0 + t).to(tl.int64)
    t64 = t.to(tl.int64)
    hh = tl.arange(0, HP)
    hm = hh < H
    d = tl.arange(0, D)
    k = tl.zeros([HP, D], dtype=tl.float32)
    v = tl.zeros([HP, D], dtype=tl.float32)
    for r in tl.static_range(R):
        ak = tl.load(Ak_ptr + l * rs + hh * R + r, mask=hm, other=0.0)
        av = tl.load(Av_ptr + l * rs + hh * R + r, mask=hm, other=0.0)
        k += ak.to(tl.float32)[:, None] * tl.load(Bk_ptr + l * rs + r * D + d).to(tl.float32)[None, :]
        v += av.to(tl.float32)[:, None] * tl.load(Bv_ptr + l * rs + r * D + d).to(tl.float32)[None, :]
        tl.store(akpool_ptr + sl * a0 + t64 * a1 + hh * R + r, ak.to(akpool_ptr.dtype.element_ty), mask=hm)
        tl.store(avpool_ptr + sl * b0 + t64 * b1 + hh * R + r, av.to(avpool_ptr.dtype.element_ty), mask=hm)
    k = k.to(tl.bfloat16).to(tl.float32) / R
    v = v.to(tl.bfloat16).to(tl.float32) / R
    tl.store(kpool_ptr + sl * k0 + t64 * k1 + hh[:, None] * D + d[None, :], k.to(kpool_ptr.dtype.element_ty),
             mask=hm[:, None])
    tl.store(vpool_ptr + sl * v0 + t64 * v1 + hh[:, None] * D + d[None, :], v.to(vpool_ptr.dtype.element_ty),
             mask=hm[:, None])


def factor_spec_rows(A_k, A_v, B_k, B_v, alpha_k, alpha_v, positions, slots, qsl, state_slots, num_accepted,
                     pools, k_norm_w, eps, kplane, vplane, H, R, D, max_qlen):
    """Factor rows of the verify tokens (``qsl``-delimited, decodes first) and the per-position pool entries.

    ``pools``: (k, v, A_k, A_v) shift pools shaped (slot, entry, ...) with one entry per verify position;
    ``state_slots``: (nd,) pool slot of each request; ``num_accepted``: (nd,) last step's accepted tokens (the
    seed is entry num_accepted - 1). ``slots``: cache slots of the tokens (-1 = padding)."""
    nd = state_slots.shape[0]
    if nd == 0:
        return
    rs = A_k.stride(0)
    for x in (A_v, B_k, B_v, alpha_k, alpha_v):
        assert x.stride(0) == rs and x.stride(-1) == 1
    k_pool, v_pool, ak_pool, av_pool = pools
    assert k_pool.dim() == 4 and k_pool.shape[1] >= max_qlen, "shift pools need one entry per verify position"
    for x in pools:
        assert x.stride(-1) == 1 and x.stride(-2) == x.shape[-1]
    assert kplane.stride(1) == R * D + 2 * H * R and kplane.stride(2) == 1 and vplane.stride(0) == kplane.stride(0)
    HP = triton.next_power_of_2(H)
    st = (k_pool.stride(0), k_pool.stride(1), v_pool.stride(0), v_pool.stride(1),
          ak_pool.stride(0), ak_pool.stride(1), av_pool.stride(0), av_pool.stride(1))
    _spec_rows_kernel[(nd, max_qlen)](
        A_k, A_v, B_k, B_v, alpha_k, alpha_v, rs, positions, slots, qsl, state_slots, num_accepted,
        k_pool, v_pool, ak_pool, av_pool, *st, k_norm_w, eps, kplane, vplane, kplane.stride(0), kplane.shape[1],
        H=H, HP=HP, R=R, D=D, num_warps=1,
    )
    # after the row kernel: its first token read the seed entry, which a position may now overwrite
    _spec_pools_kernel[(nd, max_qlen)](
        A_k, A_v, B_k, B_v, rs, qsl, state_slots, k_pool, v_pool, ak_pool, av_pool, *st,
        H=H, HP=HP, R=R, D=D, num_warps=4,
    )


# --------------------------------------------------------------------------
# Verify attention
# --------------------------------------------------------------------------


@triton.jit
def _recon_tile(plane_ptr, row, rowp, okp, okprev, g, d,
                R: tl.constexpr, D: tl.constexpr, OFF_C: tl.constexpr, OFF_D: tl.constexpr):
    """Dense K (or V) rows of kv head ``g`` for a tile of tokens: sum_r C B'_t + D B'_{t-1}, fp32 -> bf16
    (the order and roundings of tpa_factor._reconstruct_dense_kernel2)."""
    acc = tl.zeros([row.shape[0], D], dtype=tl.float32)
    for r in tl.static_range(R):
        b = tl.load(plane_ptr + row[:, None] + r * D + d[None, :], mask=okp[:, None], other=0.0).to(tl.float32)
        bp = tl.load(plane_ptr + rowp[:, None] + r * D + d[None, :], mask=okprev[:, None], other=0.0).to(tl.float32)
        c = tl.load(plane_ptr + row + OFF_C + g * R + r, mask=okp, other=0.0).to(tl.float32)
        dc = tl.load(plane_ptr + row + OFF_D + g * R + r, mask=okp, other=0.0).to(tl.float32)
        acc += c[:, None] * b + dc[:, None] * bp
    return acc.to(tl.bfloat16)


@triton.jit
def _spec_attn_kernel(
    q_ptr, s_q,                       # (N, HQ*D) bf16: normalized + scalable-softmax scaled queries
    kplane_ptr, vplane_ptr, bstride, BS,
    bt_ptr, s_bt, seql_ptr, qsl_ptr,
    out_ptr, s_out,                   # (N, HQ*D) bf16 (NSPLIT == 1)
    po_ptr, pm_ptr, pl_ptr,           # partials (nd, HKV, NSPLIT, M, D) / (nd, HKV, NSPLIT, M) fp32
    sm_scale, softcap,
    HKV: tl.constexpr, GQ: tl.constexpr, R: tl.constexpr, D: tl.constexpr, ROWP: tl.constexpr,
    OFF_C: tl.constexpr, OFF_D: tl.constexpr, M: tl.constexpr, BN: tl.constexpr, NSPLIT: tl.constexpr,
    HAS_CAP: tl.constexpr,
):
    req = tl.program_id(0)
    g = tl.program_id(1)
    s = tl.program_id(2)
    q0 = tl.load(qsl_ptr + req)
    qlen = tl.load(qsl_ptr + req + 1) - q0
    seqlen = tl.load(seql_ptr + req)
    rows = tl.arange(0, M)
    t = rows // GQ
    hq = g * GQ + rows % GQ
    rmask = t < qlen
    d = tl.arange(0, D)
    ctx0 = seqlen - qlen
    q = tl.load(q_ptr + (q0 + t).to(tl.int64)[:, None] * s_q + hq[:, None] * D + d[None, :],
                mask=rmask[:, None], other=0.0)
    chunk = tl.cdiv(tl.cdiv(seqlen, NSPLIT), BN) * BN
    k_lo = s * chunk
    k_hi = tl.minimum(seqlen, k_lo + chunk)
    if qlen <= 0:
        k_hi = k_lo
    m_i = tl.full([M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([M], dtype=tl.float32)
    acc = tl.zeros([M, D], dtype=tl.float32)
    nb = tl.arange(0, BN)
    btrow = bt_ptr + req.to(tl.int64) * s_bt
    for n0 in range(k_lo, k_hi, BN):
        kp = n0 + nb
        okp = kp < k_hi
        kpp = tl.maximum(kp - 1, 0)
        okprev = okp & (kp > 0)
        blk = tl.load(btrow + kp // BS, mask=okp, other=0).to(tl.int64)
        blkp = tl.load(btrow + kpp // BS, mask=okprev, other=0).to(tl.int64)
        row = blk * bstride + (kp % BS).to(tl.int64) * ROWP
        rowp = blkp * bstride + (kpp % BS).to(tl.int64) * ROWP
        k = _recon_tile(kplane_ptr, row, rowp, okp, okprev, g, d, R, D, OFF_C, OFF_D)
        sc = tl.dot(q, tl.trans(k)) * sm_scale
        if HAS_CAP:
            sc = softcap * tldevice.tanh(sc / softcap)
        allowed = okp[None, :] & (kp[None, :] <= ctx0 + t[:, None])
        sc = tl.where(allowed, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(sc - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = _recon_tile(vplane_ptr, row, rowp, okp, okprev, g, d, R, D, OFF_C, OFF_D)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    if NSPLIT == 1:
        o = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
        tl.store(out_ptr + (q0 + t).to(tl.int64)[:, None] * s_out + hq[:, None] * D + d[None, :],
                 o.to(out_ptr.dtype.element_ty), mask=rmask[:, None])
    else:
        base = ((req.to(tl.int64) * HKV + g) * NSPLIT + s) * M
        tl.store(po_ptr + (base + rows)[:, None] * D + d[None, :], acc)
        tl.store(pm_ptr + base + rows, m_i)
        tl.store(pl_ptr + base + rows, l_i)


@triton.jit
def _spec_combine_kernel(
    po_ptr, pm_ptr, pl_ptr, qsl_ptr, out_ptr, s_out,
    HKV: tl.constexpr, GQ: tl.constexpr, D: tl.constexpr, M: tl.constexpr, NSPLIT: tl.constexpr,
):
    req = tl.program_id(0)
    g = tl.program_id(1)
    m = tl.program_id(2)
    q0 = tl.load(qsl_ptr + req)
    t = m // GQ
    if t >= tl.load(qsl_ptr + req + 1) - q0:
        return
    sp = tl.arange(0, NSPLIT)
    d = tl.arange(0, D)
    base = (req.to(tl.int64) * HKV + g) * NSPLIT
    ms = tl.load(pm_ptr + (base + sp) * M + m)
    ls = tl.load(pl_ptr + (base + sp) * M + m)
    mx = tl.max(ms, axis=0)
    w = tl.where(ms == float("-inf"), 0.0, tl.exp(ms - mx))
    o = tl.sum(tl.load(po_ptr + ((base + sp) * M + m)[:, None] * D + d[None, :]) * w[:, None], axis=0)
    den = tl.sum(ls * w, axis=0)
    o = o / tl.where(den > 0.0, den, 1.0)
    tl.store(out_ptr + (q0 + t).to(tl.int64) * s_out + (g * GQ + m % GQ) * D + d, o.to(out_ptr.dtype.element_ty))


_BN = int(os.environ.get("OLALA_TPA_SPEC_BN", "16"))


# Verify lengths up to this use the factor-product kernel, longer ones the reconstruct-then-attend kernel (A4500,
# per layer: factor products cost ~4x dense attention FLOPs, invisible while memory-bound, dominant at T = 16:
# ctx 8k 1 req T4 209 vs 306 us, T16 775 vs 362 us)
_FP_MAX_T = int(os.environ.get("OLALA_TPA_SPEC_FP_MAX_T", "6"))


def _kernel_choice(max_qlen: int = 1) -> str:
    """OLALA_TPA_SPEC_KERNEL: auto (default: fp for T <= _FP_MAX_T, recon above), fp (factor products,
    csrc/tpa_factor_verify_fp_sm80.cu), recon (K / V tiles rebuilt per head group, csrc/tpa_factor_verify_sm80.cu)
    or triton (the reference above)."""
    k = os.environ.get("OLALA_TPA_SPEC_KERNEL", "auto")
    if k == "auto":
        return "fp" if max_qlen <= _FP_MAX_T else "recon"
    return k


@lru_cache(maxsize=1)
def _load_cuda():
    from vllm.model_executor.layers.mamba.olala.jit import load_extension

    major, minor = torch.cuda.get_device_capability()
    sm = f"{major}{minor}"
    return load_extension(f"olala_tpa_factor_verify_sm{sm}", "tpa_factor_verify_sm80.cu",
                          ["-O3", "-std=c++20", f"-gencode=arch=compute_{sm},code=sm_{sm}"])


@lru_cache(maxsize=1)
def _load_cuda_fp():
    from vllm.model_executor.layers.mamba.olala.jit import load_extension

    major, minor = torch.cuda.get_device_capability()
    sm = f"{major}{minor}"
    return load_extension(f"olala_tpa_factor_verify_fp_sm{sm}", "tpa_factor_verify_fp_sm80.cu",
                          ["-O3", "-std=c++20", f"-gencode=arch=compute_{sm},code=sm_{sm}"])


def _cuda_attention_fp(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out,
                       nsplit, hkv, gq, head_dim):
    ext = _load_cuda_fp()
    nd = qsl.shape[0] - 1
    if nsplit is None:
        # two 416-thread CTAs per SM: about two waves of CTAs; CTAs per split = requests x token groups
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        tt = 4 if max_qlen >= 4 else (2 if max_qlen >= 2 else 1)
        per_split = nd * ((max_qlen + tt - 1) // tt)
        want, nsplit = max(1, (2 * sms) // max(1, per_split)), 1
        while nsplit * 2 <= min(want, 32):
            nsplit *= 2
    rph = (gq * max_qlen + 15) // 16 * 16
    bt = block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)
    sl = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
    qs = qsl if qsl.dtype == torch.int32 else qsl.to(torch.int32)
    if nsplit > 1:
        po = torch.empty(nd, hkv, nsplit, rph, head_dim, dtype=torch.float32, device=q.device)
        pm = torch.empty(nd, hkv, nsplit, rph, dtype=torch.float32, device=q.device)
        pl = torch.empty_like(pm)
    else:
        po = pm = pl = torch.empty(0, dtype=torch.float32, device=q.device)
    ext.verify(q, kplane, vplane, bt, sl, qs, out, po, pm, pl, max_qlen, nsplit, rph, float(sm_scale), float(softcap),
               int(block_size))
    if nsplit > 1:
        _spec_combine_kernel[(nd, hkv, gq * max_qlen)](
            po, pm, pl, qs, out, out.stride(0), HKV=hkv, GQ=gq, D=head_dim, M=rph, NSPLIT=nsplit, num_warps=4,
        )
    return out


@lru_cache(maxsize=32)
def _heads_per_cta(max_qlen: int) -> int:
    return int(_load_cuda().heads_per_cta(max_qlen))


def _use_cuda(q, hkv, gq, rank, head_dim, max_qlen) -> bool:
    """A CUDA kernel (sm_80+, Olala 7A1B shapes) unless OLALA_TPA_SPEC_KERNEL=triton."""
    if _kernel_choice() == "triton":
        return False
    return (hkv == 12 and gq == 4 and rank == 4 and head_dim == 128 and 1 <= max_qlen <= 16
            and torch.cuda.get_device_capability(q.device) >= (8, 0))


def _cuda_attention(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out,
                    nsplit, hkv, gq, head_dim):
    ext = _load_cuda()
    nd = qsl.shape[0] - 1
    if nsplit is None:
        # about one wave of CTAs (one 384-thread CTA per SM): CTAs per split = requests x head groups
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        per_split = nd * (hkv // _heads_per_cta(max_qlen))
        want, nsplit = max(1, sms // max(1, per_split)), 1
        while nsplit * 2 <= min(want, 32):
            nsplit *= 2
    rph = (gq * max_qlen + 15) // 16 * 16
    bt = block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)
    sl = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
    qs = qsl if qsl.dtype == torch.int32 else qsl.to(torch.int32)
    if nsplit > 1:
        po = torch.empty(nd, hkv, nsplit, rph, head_dim, dtype=torch.float32, device=q.device)
        pm = torch.empty(nd, hkv, nsplit, rph, dtype=torch.float32, device=q.device)
        pl = torch.empty_like(pm)
    else:
        po = pm = pl = torch.empty(0, dtype=torch.float32, device=q.device)
    ext.verify(q, kplane, vplane, bt, sl, qs, out, po, pm, pl, max_qlen, nsplit, float(sm_scale), float(softcap),
               int(block_size))
    if nsplit > 1:
        _spec_combine_kernel[(nd, hkv, gq * max_qlen)](
            po, pm, pl, qs, out, out.stride(0), HKV=hkv, GQ=gq, D=head_dim, M=rph, NSPLIT=nsplit, num_warps=4,
        )
    return out


def spec_num_splits(num_reqs: int, num_sms: int | None = None) -> int:
    """Splits per (request, kv head): about two waves of programs (static per batch size: CUDA-graph safe)."""
    if num_sms is None:
        num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    want = max(1, (2 * num_sms) // max(1, num_reqs * 12))
    n = 1
    while n * 2 <= min(want, 32):
        n *= 2
    return n


def factor_spec_attention(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap,
                          block_size, out, nsplit=None, hkv=12, gq=4, rank=4, head_dim=128):
    """Causal verify attention over the factor cache. q: (N, HQ*D) bf16 (decode verify rows, qsl-delimited);
    out: (N, HQ*D) bf16, rows of each request's ``qlen`` tokens written (padding rows untouched)."""
    nd = qsl.shape[0] - 1
    if nd == 0:
        return out
    if _use_cuda(q, hkv, gq, rank, head_dim, max_qlen):
        fn = _cuda_attention if _kernel_choice(max_qlen) == "recon" else _cuda_attention_fp
        return fn(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out, nsplit,
                  hkv, gq, head_dim)
    rowp = rank * head_dim + 2 * hkv * rank
    off_c, off_d = rank * head_dim, rank * head_dim + hkv * rank
    M = max(16, triton.next_power_of_2(gq * max_qlen))
    if nsplit is None:
        nsplit = spec_num_splits(nd)
    bt = block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)
    sl = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
    qs = qsl if qsl.dtype == torch.int32 else qsl.to(torch.int32)
    assert kplane.stride(1) == rowp and kplane.stride(2) == 1 and vplane.stride(0) == kplane.stride(0)
    if nsplit > 1:
        po = torch.empty(nd, hkv, nsplit, M, head_dim, dtype=torch.float32, device=q.device)
        pm = torch.empty(nd, hkv, nsplit, M, dtype=torch.float32, device=q.device)
        pl = torch.empty_like(pm)
    else:
        po = pm = pl = out
    _spec_attn_kernel[(nd, hkv, nsplit)](
        q, q.stride(0), kplane, vplane, kplane.stride(0), block_size,
        bt, bt.stride(0), sl, qs, out, out.stride(0), po, pm, pl,
        float(sm_scale), float(softcap),
        HKV=hkv, GQ=gq, R=rank, D=head_dim, ROWP=rowp, OFF_C=off_c, OFF_D=off_d, M=M, BN=_BN, NSPLIT=nsplit,
        HAS_CAP=softcap > 0, num_warps=4, num_stages=1,
    )
    if nsplit > 1:
        _spec_combine_kernel[(nd, hkv, gq * max_qlen)](
            po, pm, pl, qs, out, out.stride(0), HKV=hkv, GQ=gq, D=head_dim, M=M, NSPLIT=nsplit, num_warps=4,
        )
    return out
