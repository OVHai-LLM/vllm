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
  and are overwritten by the next step's tokens. In the model, ``factor_spec_glue`` writes the rows, the pool
  entries and the processed queries in one launch (``_spec_glue_dec_kernel`` by default: the one-token decode
  writer's code shapes, so all three equal sequential decode writes bit for bit).

* ``factor_spec_attention``: causal attention of the ``T`` queries over the request's context. One program
  per (request, kv head, split): the ``GQ * T`` query rows of the kv head (4 heads x T tokens) attend to K/V
  tiles reconstructed in shared memory from the factor rows, with the dense-reconstruction roundings of the
  prefill path (``k = sum_r C B'_t + D B'_{t-1}`` in fp32, rounded to bf16). Query token ``t`` sees keys up
  to position ``seq_len - T + t``. Splits are combined by ``_spec_combine_kernel``, or by
  ``_spec_combine_diff_kernel`` which also applies the differential combine (``factor_spec_attention_diff``).

The one-token decode kernel (CUDA, factor products straight from the rows) stays the path without
speculation: at T = 1 its 48 rows per request fill the MMA tiles, while at T >= 2 reconstructing a kv head's
K/V tile once for its 4T rows costs ~4x fewer tensor-core FLOPs than the factor products.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

from vllm.model_executor.layers.mamba.olala.tpa_factor import _TPA_Q_FP32 as _TPA_Q_FP32_DEC
from vllm.model_executor.layers.mamba.olala.tpa_factor import plane_cast
from vllm.model_executor.layers.mamba.olala.tpa_prefill import _tpa_q_block, tpa_prefill_q
from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton

logger = init_logger(__name__)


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
    tl.store(kbase + rd, plane_cast(bk * kw[None, :], kplane_ptr))
    tl.store(vbase + rd, plane_cast(tl.load(Bv_ptr + t64 * rs + rd), vplane_ptr))
    hr = hh[:, None] * R + rr[None, :]
    m2 = hm[:, None]
    A = tl.load(Ak_ptr + t64 * rs + hr, mask=m2, other=0.0).to(tl.float32)
    Ap = tl.load(Ak_ptr + p64 * rs + hr, mask=m2 & inb, other=0.0).to(tl.float32)
    Ap = tl.where(seed, tl.load(akpool_ptr + sl * a0 + e0 * a1 + hr, mask=m2 & seed, other=0.0).to(tl.bfloat16)
                  .to(tl.float32), Ap)
    scale = ((1.0 - a_k) / R * inv)[:, None]
    dscale = (a_k / R * inv)[:, None]
    tl.store(kbase + R * D + hr, plane_cast(A * scale, kplane_ptr), mask=m2)
    tl.store(kbase + R * D + H * R + hr, plane_cast(Ap * dscale, kplane_ptr), mask=m2)
    V = tl.load(Av_ptr + t64 * rs + hr, mask=m2, other=0.0).to(tl.float32)
    Vp = tl.load(Av_ptr + p64 * rs + hr, mask=m2 & inb, other=0.0).to(tl.float32)
    Vp = tl.where(seed, tl.load(avpool_ptr + sl * b0 + e0 * b1 + hr, mask=m2 & seed, other=0.0).to(tl.bfloat16)
                  .to(tl.float32), Vp)
    tl.store(vbase + R * D + hr, plane_cast(V * ((1.0 - a_v) / R)[:, None], vplane_ptr), mask=m2)
    tl.store(vbase + R * D + H * R + hr, plane_cast(Vp * (a_v / R)[:, None], vplane_ptr), mask=m2)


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


@triton.jit
def _spec_pool_entry(
    Ak_ptr, Av_ptr, Bk_ptr, Bv_ptr, rs, l, ent, sl,
    kpool_ptr, vpool_ptr, akpool_ptr, avpool_ptr, k0, k1, v0, v1, a0, a1, b0, b1,
    H: tl.constexpr, HP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
):
    """Shift pool entry (sl, ent) <- raw k, v, A_k, A_v of token row ``l`` (int64): _spec_pools_kernel's body."""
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
        tl.store(akpool_ptr + sl * a0 + ent * a1 + hh * R + r, ak.to(akpool_ptr.dtype.element_ty), mask=hm)
        tl.store(avpool_ptr + sl * b0 + ent * b1 + hh * R + r, av.to(avpool_ptr.dtype.element_ty), mask=hm)
    k = k.to(tl.bfloat16).to(tl.float32) / R
    v = v.to(tl.bfloat16).to(tl.float32) / R
    tl.store(kpool_ptr + sl * k0 + ent * k1 + hh[:, None] * D + d[None, :], k.to(kpool_ptr.dtype.element_ty),
             mask=hm[:, None])
    tl.store(vpool_ptr + sl * v0 + ent * v1 + hh[:, None] * D + d[None, :], v.to(vpool_ptr.dtype.element_ty),
             mask=hm[:, None])


@triton.jit
def _spec_glue_kernel(
    Ak_ptr, Av_ptr, Bk_ptr, Bv_ptr, ak_ptr, av_ptr, rs,
    pos_ptr, slots_ptr, qsl_ptr, sslot_ptr, nacc_ptr,
    kpool_ptr, vpool_ptr, akpool_ptr, avpool_ptr, k0, k1, v0, v1, a0, a1, b0, b1,
    kw_ptr, eps,
    kplane_ptr, vplane_ptr, bstride, block_size,
    q_ptr, q_rs, qw_ptr, scaler_ptr, qo_ptr, q_eps, wsize,
    H: tl.constexpr, HP: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
    HQ: tl.constexpr, HB: tl.constexpr, HAS_WS: tl.constexpr,
):
    """_spec_rows_kernel + _spec_pools_kernel + tpa_prefill._tpa_q_kernel in one launch (same math, same
    roundings, same one-warp tiles). Program (request, verify token t, role): role 0 writes the token's factor
    rows, role 1 its shift pool entry, roles 2.. process its query heads (head block role - 2).

    Only the first token reads a pool entry (the seed, entry e0 = num_accepted - 1): its row program also
    writes the new entry e0 after a CTA barrier, and the pool program of token e0 leaves it alone. The row
    program issues all of its loads first (one memory round trip, then the arithmetic)."""
    req = tl.program_id(0)
    t0 = tl.load(qsl_ptr + req)
    t_end = tl.load(qsl_ptr + req + 1)
    sl = tl.load(sslot_ptr + req).to(tl.int64)
    e0 = tl.maximum(tl.load(nacc_ptr + req) - 1, 0).to(tl.int64)
    t = t0 + tl.program_id(1)
    if t >= t_end:
        return
    role = tl.program_id(2)
    t64 = t.to(tl.int64)
    tt = t - t0
    if role >= 2:
        _tpa_q_block(q_ptr, q_rs, pos_ptr, qw_ptr, scaler_ptr, qo_ptr, q_eps, wsize, 1.0, t64, role - 2,
                     HQ=HQ, HB=HB, D=D, HAS_WS=HAS_WS, HAS_OUT_SCALE=False)
        return
    if role == 1:
        if (sl >= 0) & (tt != e0):
            _spec_pool_entry(Ak_ptr, Av_ptr, Bk_ptr, Bv_ptr, rs, t64, tt.to(tl.int64), sl,
                             kpool_ptr, vpool_ptr, akpool_ptr, avpool_ptr, k0, k1, v0, v1, a0, a1, b0, b1,
                             H=H, HP=HP, R=R, D=D)
        return
    # ---- factor rows (_spec_rows_kernel): loads
    inb = t > t0
    seed = t == t0
    hh = tl.arange(0, HP)
    hm = hh < H
    d = tl.arange(0, D)
    rr = tl.arange(0, R)
    p64 = t64 - 1
    hr = hh[:, None] * R + rr[None, :]
    m2 = hm[:, None]
    rd = rr[:, None] * D + d[None, :]
    keep = tl.load(pos_ptr + t) != 0
    alk = tl.load(ak_ptr + t64 * rs + hh, mask=hm, other=0.0)
    alv = tl.load(av_ptr + t64 * rs + hh, mask=hm, other=0.0)
    kseed = tl.load(kpool_ptr + sl * k0 + e0 * k1 + hh[:, None] * D + d[None, :], mask=hm[:, None] & seed,
                    other=0.0)
    slot = tl.load(slots_ptr + t).to(tl.int64)
    Ap_b = tl.load(Ak_ptr + p64 * rs + hr, mask=m2 & inb, other=0.0)
    Ap_s = tl.load(akpool_ptr + sl * a0 + e0 * a1 + hr, mask=m2 & seed, other=0.0)
    Vp_b = tl.load(Av_ptr + p64 * rs + hr, mask=m2 & inb, other=0.0)
    Vp_s = tl.load(avpool_ptr + sl * b0 + e0 * b1 + hr, mask=m2 & seed, other=0.0)
    kw_raw = tl.load(kw_ptr + d)
    bk_raw = tl.load(Bk_ptr + t64 * rs + rd)
    bv_raw = tl.load(Bv_ptr + t64 * rs + rd)
    A_raw = tl.load(Ak_ptr + t64 * rs + hr, mask=m2, other=0.0)
    V_raw = tl.load(Av_ptr + t64 * rs + hr, mask=m2, other=0.0)
    # ---- arithmetic (as _spec_rows_kernel)
    a_k = tl.where(keep, tl.sigmoid(alk.to(tl.float32)), 0.0)
    a_v = tl.where(keep, tl.sigmoid(alv.to(tl.float32)), 0.0)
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
    kprev = tl.where(seed, kseed.to(tl.bfloat16).to(tl.float32), kprev)
    a2 = a_k[:, None]
    ks = (a2 * kprev + (1.0 - a2) * k).to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(ks * ks, axis=1) / D + eps)  # [HP]
    Ap = tl.where(seed, Ap_s.to(tl.bfloat16).to(tl.float32), Ap_b.to(tl.float32))
    Vp = tl.where(seed, Vp_s.to(tl.bfloat16).to(tl.float32), Vp_b.to(tl.float32))
    if slot >= 0:
        kw = (kw_raw.to(tl.float32) + 1.0).to(tl.bfloat16).to(tl.float32)
        kbase = kplane_ptr + (slot // block_size) * bstride + (slot % block_size) * (R * D + 2 * H * R)
        vbase = vplane_ptr + (slot // block_size) * bstride + (slot % block_size) * (R * D + 2 * H * R)
        tl.store(kbase + rd, plane_cast(bk_raw.to(tl.float32) * kw[None, :], kplane_ptr))
        tl.store(vbase + rd, plane_cast(bv_raw.to(tl.float32), vplane_ptr))
        A = A_raw.to(tl.float32)
        scale = ((1.0 - a_k) / R * inv)[:, None]
        dscale = (a_k / R * inv)[:, None]
        tl.store(kbase + R * D + hr, plane_cast(A * scale, kplane_ptr), mask=m2)
        tl.store(kbase + R * D + H * R + hr, plane_cast(Ap * dscale, kplane_ptr), mask=m2)
        V = V_raw.to(tl.float32)
        tl.store(vbase + R * D + hr, plane_cast(V * ((1.0 - a_v) / R)[:, None], vplane_ptr), mask=m2)
        tl.store(vbase + R * D + H * R + hr, plane_cast(Vp * (a_v / R)[:, None], vplane_ptr), mask=m2)
    # ---- the seed entry (first token only), once every seed read of this CTA is done
    if seed & (sl >= 0) & (e0 < t_end - t0):
        tl.debug_barrier()
        _spec_pool_entry(Ak_ptr, Av_ptr, Bk_ptr, Bv_ptr, rs, t0.to(tl.int64) + e0, e0, sl,
                         kpool_ptr, vpool_ptr, akpool_ptr, avpool_ptr, k0, k1, v0, v1, a0, a1, b0, b1,
                         H=H, HP=HP, R=R, D=D)


@triton.jit
def _dec_kv(ak_ptr, av_ptr, sa_n, bk_ptr, bv_ptr, sb_n, n, h, offs, R: tl.constexpr, D: tl.constexpr):
    """Raw k, v of token row n, kv head h exactly as tpa_factor._factor_decode_write_kernel rounds them (the
    values it stores in the shift pool); same unmasked loads, so the same layouts."""
    k = tl.zeros([D], dtype=tl.float32)
    v = tl.zeros([D], dtype=tl.float32)
    for r in range(R):
        ak_r = tl.load(ak_ptr + n * sa_n + h * R + r).to(tl.float32)
        av_r = tl.load(av_ptr + n * sa_n + h * R + r).to(tl.float32)
        k += ak_r * tl.load(bk_ptr + n * sb_n + r * D + offs).to(tl.float32)
        v += av_r * tl.load(bv_ptr + n * sb_n + r * D + offs).to(tl.float32)
    k = (k.to(tl.bfloat16).to(tl.float32) / R).to(tl.bfloat16).to(tl.float32)
    v = (v.to(tl.bfloat16).to(tl.float32) / R).to(tl.bfloat16).to(tl.float32)
    return k, v


@triton.jit
def _spec_glue_dec_kernel(
    q_ptr, sq_n,                        # q_all (N, Hq*D)
    ak_ptr, av_ptr, sa_n,               # A_k / A_v (N, Hkv*R)
    bk_ptr, bv_ptr, sb_n,               # B_k / B_v (N, R*D)
    alk_ptr, alv_ptr, sal_n,            # shift logits (N, Hkv)
    pos_ptr, cslots_ptr, qsl_ptr, sslot_ptr, nacc_ptr,
    kpool_ptr, vpool_ptr, akpool_ptr, avpool_ptr, k0, k1, v0, v1, a0, a1, b0, b1,
    qw_ptr, kw_ptr, k_eps, q_eps,
    scaler_ptr, wsize,
    kplane_ptr, vplane_ptr, BS, bstride,
    qo_ptr,                             # (N, Hq*D)
    HKV: tl.constexpr, GQ: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
    ROWP_: tl.constexpr, OFF_C_: tl.constexpr, OFF_D_: tl.constexpr,
):
    """Verify-token generalization of tpa_factor._factor_decode_write_kernel, one program per (request, verify
    token t, kv head h), same code shapes and roundings: the factor rows, pool entries and processed q of
    token t are those of the t-th sequential one-token decode write. The token-shift predecessor is the shift
    pool entry e0 = num_accepted - 1 for the first token, else token t - 1 of the batch (its raw k recomputed
    with the decode write's roundings, i.e. the value that write stores in the pool). Pool entry t <- token t;
    entry e0, the only one read, is written by the first token's program after a CTA barrier."""
    req = tl.program_id(0)
    tt = tl.program_id(1)
    h = tl.program_id(2)
    t0 = tl.load(qsl_ptr + req)
    qlen = tl.load(qsl_ptr + req + 1) - t0
    if tt >= qlen:
        return
    n = (t0 + tt).to(tl.int64)
    sl = tl.load(sslot_ptr + req).to(tl.int64)
    e0 = tl.maximum(tl.load(nacc_ptr + req) - 1, 0).to(tl.int64)
    seed = tt == 0
    offs = tl.arange(0, D)
    offr = tl.arange(0, R)
    srow = tl.maximum(sl, 0)
    np_ = tl.maximum(n - 1, 0)  # predecessor row in the batch (unused for the first token)

    # ---- rank-R K/V reconstruction of this token
    k, v = _dec_kv(ak_ptr, av_ptr, sa_n, bk_ptr, bv_ptr, sb_n, n, h, offs, R=R, D=D)

    # ---- token shift against the predecessor: pool entry e0 (first token) or token t - 1 of the batch
    kp_b, vp_b = _dec_kv(ak_ptr, av_ptr, sa_n, bk_ptr, bv_ptr, sb_n, np_, h, offs, R=R, D=D)
    kp_s = tl.load(kpool_ptr + srow * k0 + e0 * k1 + h * D + offs).to(tl.float32)
    kp = tl.where(seed, kp_s, kp_b)
    a_k = tl.sigmoid(tl.load(alk_ptr + n * sal_n + h).to(tl.float32))
    a_v = tl.sigmoid(tl.load(alv_ptr + n * sal_n + h).to(tl.float32))
    pos = tl.load(pos_ptr + n)
    a_k = tl.where(pos == 0, 0.0, a_k)
    a_v = tl.where(pos == 0, 0.0, a_v)
    ks = (a_k * kp + (1.0 - a_k) * k).to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(ks * ks, axis=0) / D + k_eps)
    akp_s = tl.load(akpool_ptr + srow * a0 + e0 * a1 + h * R + offr).to(tl.float32)
    avp_s = tl.load(avpool_ptr + srow * b0 + e0 * b1 + h * R + offr).to(tl.float32)
    akp_b = tl.load(ak_ptr + np_ * sa_n + h * R + offr)
    avp_b = tl.load(av_ptr + np_ * sa_n + h * R + offr)
    ak_prev = tl.where(seed, akp_s, akp_b.to(akpool_ptr.dtype.element_ty).to(tl.float32))
    av_prev = tl.where(seed, avp_s, avp_b.to(avpool_ptr.dtype.element_ty).to(tl.float32))
    ak_cur = tl.load(ak_ptr + n * sa_n + h * R + offr).to(tl.float32)
    av_cur = tl.load(av_ptr + n * sa_n + h * R + offr).to(tl.float32)
    ak_prev = tl.where(pos == 0, 0.0, ak_prev)
    av_prev = tl.where(pos == 0, 0.0, av_prev)

    # ---- pool entries: entry t <- this token (entry e0 by the first token's program, after its reads)
    if sl >= 0:
        if seed:
            tl.debug_barrier()
            if e0 < qlen:
                ne = t0.to(tl.int64) + e0
                ke, ve = _dec_kv(ak_ptr, av_ptr, sa_n, bk_ptr, bv_ptr, sb_n, ne, h, offs, R=R, D=D)
                tl.store(kpool_ptr + sl * k0 + e0 * k1 + h * D + offs, ke.to(kpool_ptr.dtype.element_ty))
                tl.store(vpool_ptr + sl * v0 + e0 * v1 + h * D + offs, ve.to(vpool_ptr.dtype.element_ty))
                tl.store(akpool_ptr + sl * a0 + e0 * a1 + h * R + offr,
                         tl.load(ak_ptr + ne * sa_n + h * R + offr).to(tl.float32).to(akpool_ptr.dtype.element_ty))
                tl.store(avpool_ptr + sl * b0 + e0 * b1 + h * R + offr,
                         tl.load(av_ptr + ne * sa_n + h * R + offr).to(tl.float32).to(avpool_ptr.dtype.element_ty))
        if (tt != e0) & ((tt > 0) | (e0 > 0)):
            ent = tt.to(tl.int64)
            tl.store(kpool_ptr + sl * k0 + ent * k1 + h * D + offs, k.to(kpool_ptr.dtype.element_ty))
            tl.store(vpool_ptr + sl * v0 + ent * v1 + h * D + offs, v.to(vpool_ptr.dtype.element_ty))
            tl.store(akpool_ptr + sl * a0 + ent * a1 + h * R + offr, ak_cur.to(akpool_ptr.dtype.element_ty))
            tl.store(avpool_ptr + sl * b0 + ent * b1 + h * R + offr, av_cur.to(avpool_ptr.dtype.element_ty))

    # ---- factor coefficients of this head
    cslot = tl.load(cslots_ptr + n)
    valid = cslot >= 0
    cs = tl.maximum(cslot, 0).to(tl.int64)
    crow = (cs // BS) * bstride + (cs % BS) * ROWP_
    ck = ak_cur * ((1.0 - a_k) * inv / R)
    dk = ak_prev * (a_k * inv / R)
    cv = av_cur * ((1.0 - a_v) / R)
    dv = av_prev * (a_v / R)
    m_r = valid & (offr >= 0)
    tl.store(kplane_ptr + crow + OFF_C_ + h * R + offr, plane_cast(ck, kplane_ptr), mask=m_r)
    tl.store(kplane_ptr + crow + OFF_D_ + h * R + offr, plane_cast(dk, kplane_ptr), mask=m_r)
    tl.store(vplane_ptr + crow + OFF_C_ + h * R + offr, plane_cast(cv, vplane_ptr), mask=m_r)
    tl.store(vplane_ptr + crow + OFF_D_ + h * R + offr, plane_cast(dv, vplane_ptr), mask=m_r)

    # ---- factor rows: heads 0..R-1 write Bk' row h (norm gain folded), heads R..2R-1 write Bv row h-R
    kw = (1.0 + tl.load(kw_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if h < R:
        b = tl.load(bk_ptr + n * sb_n + h * D + offs).to(tl.float32)
        tl.store(kplane_ptr + crow + h * D + offs, plane_cast(b * kw, kplane_ptr), mask=valid & (offs >= 0))
    elif h < 2 * R:
        hr = h - R
        b = tl.load(bv_ptr + n * sb_n + hr * D + offs)
        tl.store(vplane_ptr + crow + hr * D + offs, plane_cast(b, vplane_ptr), mask=valid & (offs >= 0))

    # ---- q heads of this kv group: norm + scalable-softmax scale (eager rounding points)
    qw = (1.0 + tl.load(qw_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    p1 = tl.maximum(pos.to(tl.float32) + 1.0, 1.0)
    if wsize > 0:
        p1 = tl.minimum(p1, wsize)
    if _TPA_Q_FP32_DEC:
        log_pos = tl.log(p1)
    else:
        log_pos = tl.log(p1).to(tl.bfloat16).to(tl.float32)
    for j in range(GQ):
        hq = h * GQ + j
        q = tl.load(q_ptr + n * sq_n + hq * D + offs).to(tl.float32)
        inv_q = 1.0 / tl.sqrt(tl.sum(q * q, axis=0) / D + q_eps)
        sc = tl.load(scaler_ptr + hq).to(tl.bfloat16).to(tl.float32)
        if _TPA_Q_FP32_DEC:
            qn = (q * inv_q * (1.0 + tl.load(qw_ptr + offs).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
            scale = sc * log_pos
        else:
            qn = (q * inv_q).to(tl.bfloat16).to(tl.float32)
            qn = (qn * qw).to(tl.bfloat16).to(tl.float32)
            scale = (sc * log_pos).to(tl.bfloat16).to(tl.float32)
        tl.store(qo_ptr + n * (HKV * GQ * D) + hq * D + offs, (qn * scale).to(tl.bfloat16))


def _glue_choice() -> str:
    """OLALA_TPA_SPEC_GLUE: decode (default: _spec_glue_dec_kernel, the arithmetic of the one-token decode
    writer, one launch: rows, pool entries and q equal to sequential decode writes bit for bit), fused
    (_spec_glue_kernel: the arithmetic of the prefill row writer as factor_spec_rows / tpa_prefill_q, which
    differs from the decode writer in rare last-bit roundings of the k-norm / q-norm, in one launch) or
    unfused (factor_spec_rows + tpa_prefill_q, the pre-fusion path)."""
    return os.environ.get("OLALA_TPA_SPEC_GLUE", "decode")


def factor_spec_glue(A_k, A_v, B_k, B_v, alpha_k, alpha_v, positions, slots, qsl, state_slots, num_accepted,
                     pools, k_norm_w, eps, kplane, vplane, H, R, D, max_qlen,
                     q_all, q_norm_w, scaler, q_eps, wsize, HQ, out=None):
    """factor_spec_rows + tpa_prefill_q for the verify tokens: factor rows, pool entries, and the processed
    queries (returned, (N, HQ*D), rows of the qsl-delimited tokens written). One launch unless
    OLALA_TPA_SPEC_GLUE=unfused."""
    nd = state_slots.shape[0]
    n = q_all.shape[0]
    if _glue_choice() == "unfused":
        factor_spec_rows(A_k, A_v, B_k, B_v, alpha_k, alpha_v, positions, slots, qsl, state_slots, num_accepted,
                         pools, k_norm_w, eps, kplane, vplane, H, R, D, max_qlen)
        return tpa_prefill_q(q_all, positions, q_norm_w, scaler, q_eps, wsize, HQ, D).reshape(n, -1)
    if out is None:
        out = torch.empty(n, HQ * D, device=q_all.device, dtype=q_all.dtype)
    if nd == 0 or n == 0:
        return out
    rs, HP, st = _rows_args(A_k, A_v, B_k, B_v, alpha_k, alpha_v, pools, kplane, vplane, H, R, D, max_qlen)
    assert q_all.stride(-1) == 1 and out.stride(-1) == 1 and out.stride(0) == HQ * D
    if _glue_choice() == "decode":
        _spec_glue_dec_kernel[(nd, max_qlen, H)](
            q_all, q_all.stride(0), A_k, A_v, rs, B_k, B_v, rs, alpha_k, alpha_v, rs,
            positions, slots, qsl, state_slots, num_accepted, *pools, *st,
            q_norm_w, k_norm_w, eps, q_eps, scaler, float(wsize), kplane, vplane, kplane.shape[1], kplane.stride(0),
            out, HKV=H, GQ=HQ // H, R=R, D=D, ROWP_=R * D + 2 * H * R, OFF_C_=R * D, OFF_D_=R * D + H * R,
            num_warps=2,
        )
        return out
    HB = 8
    _spec_glue_kernel[(nd, max_qlen, 2 + triton.cdiv(HQ, HB))](
        A_k, A_v, B_k, B_v, alpha_k, alpha_v, rs, positions, slots, qsl, state_slots, num_accepted,
        *pools, *st, k_norm_w, eps, kplane, vplane, kplane.stride(0), kplane.shape[1],
        q_all, q_all.stride(0), q_norm_w, scaler, out, q_eps, float(wsize),
        H=H, HP=HP, R=R, D=D, HQ=HQ, HB=HB, HAS_WS=wsize > 0, num_warps=1,
    )
    return out


def _rows_args(A_k, A_v, B_k, B_v, alpha_k, alpha_v, pools, kplane, vplane, H, R, D, max_qlen):
    rs = A_k.stride(0)
    for x in (A_v, B_k, B_v, alpha_k, alpha_v):
        assert x.stride(0) == rs and x.stride(-1) == 1
    k_pool, v_pool, ak_pool, av_pool = pools
    assert k_pool.dim() == 4 and k_pool.shape[1] >= max_qlen, "shift pools need one entry per verify position"
    for x in pools:
        assert x.stride(-1) == 1 and x.stride(-2) == x.shape[-1]
    assert kplane.stride(1) == R * D + 2 * H * R and kplane.stride(2) == 1 and vplane.stride(0) == kplane.stride(0)
    st = (k_pool.stride(0), k_pool.stride(1), v_pool.stride(0), v_pool.stride(1),
          ak_pool.stride(0), ak_pool.stride(1), av_pool.stride(0), av_pool.stride(1))
    return rs, triton.next_power_of_2(H), st


def factor_spec_rows(A_k, A_v, B_k, B_v, alpha_k, alpha_v, positions, slots, qsl, state_slots, num_accepted,
                     pools, k_norm_w, eps, kplane, vplane, H, R, D, max_qlen):
    """Factor rows of the verify tokens (``qsl``-delimited, decodes first) and the per-position pool entries.

    ``pools``: (k, v, A_k, A_v) shift pools shaped (slot, entry, ...) with one entry per verify position;
    ``state_slots``: (nd,) pool slot of each request; ``num_accepted``: (nd,) last step's accepted tokens (the
    seed is entry num_accepted - 1). ``slots``: cache slots of the tokens (-1 = padding)."""
    nd = state_slots.shape[0]
    if nd == 0:
        return
    rs, HP, st = _rows_args(A_k, A_v, B_k, B_v, alpha_k, alpha_v, pools, kplane, vplane, H, R, D, max_qlen)
    k_pool, v_pool, ak_pool, av_pool = pools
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
    return acc.to(plane_ptr.dtype.element_ty)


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
    # the attention products in the factor planes' dtype (bf16, or fp16 with an fp16 cache)
    q = tl.load(q_ptr + (q0 + t).to(tl.int64)[:, None] * s_q + hq[:, None] * D + d[None, :],
                mask=rmask[:, None], other=0.0).to(kplane_ptr.dtype.element_ty)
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
        acc = acc * alpha[:, None] + tl.dot(p.to(vplane_ptr.dtype.element_ty), v)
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
    # empty splits (m = -inf: no key, or a split the kernel left unused) are not read
    o = tl.sum(tl.load(po_ptr + ((base + sp) * M + m)[:, None] * D + d[None, :],
                       mask=(ms != float("-inf"))[:, None], other=0.0) * w[:, None], axis=0)
    den = tl.sum(ls * w, axis=0)
    o = o / tl.where(den > 0.0, den, 1.0)
    tl.store(out_ptr + (q0 + t).to(tl.int64) * s_out + (g * GQ + m % GQ) * D + d, o.to(out_ptr.dtype.element_ty))


@triton.jit
def _combine_row(po_ptr, pm_ptr, pl_ptr, base, m, M: tl.constexpr, NSPLIT: tl.constexpr, D: tl.constexpr):
    """_spec_combine_kernel's output row ``m`` of a (request, kv head) as the bf16 value it stores, in fp32."""
    sp = tl.arange(0, NSPLIT)
    d = tl.arange(0, D)
    ms = tl.load(pm_ptr + (base + sp) * M + m)
    ls = tl.load(pl_ptr + (base + sp) * M + m)
    mx = tl.max(ms, axis=0)
    w = tl.where(ms == float("-inf"), 0.0, tl.exp(ms - mx))
    # empty splits (m = -inf: no key, or a split the kernel left unused) are not read
    o = tl.sum(tl.load(po_ptr + ((base + sp) * M + m)[:, None] * D + d[None, :],
                       mask=(ms != float("-inf"))[:, None], other=0.0) * w[:, None], axis=0)
    den = tl.sum(ls * w, axis=0)
    o = o / tl.where(den > 0.0, den, 1.0)
    return o.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _spec_combine_diff_kernel(
    po_ptr, pm_ptr, pl_ptr, qsl_ptr, lam_ptr, s_lam, out_ptr, s_out,
    HKV: tl.constexpr, GQ: tl.constexpr, D: tl.constexpr, M: tl.constexpr, NSPLIT: tl.constexpr,
):
    """_spec_combine_kernel + diff_tpa_decode._tpa_diff_combine_kernel for the GQ query heads of (request,
    kv head g, verify token t): the split-combined head rows rounded to bf16 (the attention output), then
    out[signal j] = o_j - bf16(bf16(sigmoid(lambda_g)) * o_noise) with the noise head last in the group."""
    req = tl.program_id(0)
    g = tl.program_id(1)
    t = tl.program_id(2)
    q0 = tl.load(qsl_ptr + req)
    if t >= tl.load(qsl_ptr + req + 1) - q0:
        return
    base = (req.to(tl.int64) * HKV + g) * NSPLIT
    n = (q0 + t).to(tl.int64)
    d = tl.arange(0, D)
    noi = _combine_row(po_ptr, pm_ptr, pl_ptr, base, t * GQ + GQ - 1, M, NSPLIT, D)
    s = tl.sigmoid(tl.load(lam_ptr + n * s_lam + g).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tn = (s * noi).to(tl.bfloat16).to(tl.float32)
    for j in tl.static_range(GQ - 1):
        sig = _combine_row(po_ptr, pm_ptr, pl_ptr, base, t * GQ + j, M, NSPLIT, D)
        tl.store(out_ptr + n * s_out + (g * (GQ - 1) + j) * D + d, (sig - tn).to(out_ptr.dtype.element_ty))


def _combine(po, pm, pl, qs, out, nd, hkv, gq, head_dim, M, nsplit, max_qlen, diff) -> bool:
    """Split combine of the verify attention partials into ``out`` (attention rows), or with ``diff`` =
    (lam_all, diff_out) straight into the differential output (diff_out rows, attention rows not written;
    returns True). The fused kernel runs one program per (request, kv head, token) for the 4 heads of the
    group: up to 16 splits it is as fast as the per-head combine, beyond it is slower, so it falls back."""
    if diff is None or nsplit > 16:
        _spec_combine_kernel[(nd, hkv, gq * max_qlen)](
            po, pm, pl, qs, out, out.stride(0), HKV=hkv, GQ=gq, D=head_dim, M=M, NSPLIT=nsplit, num_warps=4,
        )
        return False
    lam, dout = diff
    assert lam.stride(-1) == 1 and dout.stride(-1) == 1
    _spec_combine_diff_kernel[(nd, hkv, max_qlen)](
        po, pm, pl, qs, lam, lam.stride(0), dout, dout.stride(0), HKV=hkv, GQ=gq, D=head_dim, M=M, NSPLIT=nsplit,
        num_warps=4,
    )
    return True


_BN = int(os.environ.get("OLALA_TPA_SPEC_BN", "16"))


# Verify lengths up to this use the factor-product kernel, longer ones the reconstruct-then-attend kernel (A4500,
# per layer: factor products cost ~4x dense attention FLOPs, invisible while memory-bound, dominant at T = 16:
# ctx 8k 1 req T4 209 vs 306 us, T16 775 vs 362 us)
_FP_MAX_T = int(os.environ.get("OLALA_TPA_SPEC_FP_MAX_T", "6"))


def _kernel_choice(max_qlen: int = 1) -> str:
    """OLALA_TPA_SPEC_KERNEL: auto (default: lc for T <= 8, recon above), fp (factor products,
    csrc/tpa_factor_verify_fp_sm80.cu, or on Hopper with OLALA_TPA_SPEC_SM90=1 csrc/tpa_factor_verify_sm90.cu),
    recon (K / V tiles rebuilt per head group, csrc/tpa_factor_verify_sm80.cu), lc (the long-context recon kernel
    of the same file, 4 heads per CTA and 8-key tiles, T <= 8) or triton (the reference above)."""
    k = os.environ.get("OLALA_TPA_SPEC_KERNEL", "auto")
    if k == "auto":
        # sm_8x: lc is faster than fp / recon at T <= 8 at every context measured (A4500: T = 4 x2, T = 8 x1.4 at
        # 2k - 128k); Hopper keeps the factor-product kernels (OLALA_TPA_SPEC_SM90) / recon
        if max_qlen <= 8 and torch.cuda.get_device_capability()[0] == 8:
            return "lc"
        return "fp" if max_qlen <= _FP_MAX_T else "recon"
    if k == "lc" and max_qlen > 8:
        return "recon"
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


@lru_cache(maxsize=8)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@lru_cache(maxsize=8)
def _sm80_plus(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) >= (8, 0)


def _dev_index(t: torch.Tensor) -> int:
    return t.device.index if t.device.index is not None else torch.cuda.current_device()


def _i32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.int32 else x.to(torch.int32)


def _partials(nd, hkv, nsplit, m, head_dim, dev):
    po = torch.empty(nd, hkv, nsplit, m, head_dim, dtype=torch.float32, device=dev)
    pm = torch.empty(nd, hkv, nsplit, m, dtype=torch.float32, device=dev)
    return po, pm, torch.empty_like(pm)


_SPLIT_WAVES = int(os.environ.get("OLALA_TPA_SPEC_WAVES", "1"))


def fp_num_splits(nd: int, max_qlen: int, num_sms: int) -> int:
    """Splits of the fp CUDA kernel: up to 2 * num_sms * OLALA_TPA_SPEC_WAVES CTAs (two 416-thread CTAs per SM;
    CTAs per split = requests x token groups), a power of two <= 32. Default 1: one wave of CTAs. A4500 sweep
    (blade_spec_nsplit_sweep.py): 4 is within ~0-25 % of the best split everywhere and up to 1.4x faster than 1
    at 4-16 requests, but changes the split combine's fp32 summation order (attention output roundings)."""
    tt = 4 if max_qlen >= 4 else (2 if max_qlen >= 2 else 1)
    per_split = nd * ((max_qlen + tt - 1) // tt)
    want, nsplit = max(1, (2 * num_sms * _SPLIT_WAVES) // max(1, per_split)), 1
    while nsplit * 2 <= min(want, 32):
        nsplit *= 2
    return nsplit


@lru_cache(maxsize=1)
def _load_cuda_sm90():
    """csrc/tpa_factor_verify_sm90.cu (wgmma + TMA generalization of the sm_90a decode kernel), None if its JIT
    build fails (the sm_80 kernel is used)."""
    from vllm.model_executor.layers.mamba.olala.jit import load_extension

    try:
        return load_extension("olala_tpa_factor_verify_sm90", "tpa_factor_verify_sm90.cu",
                              ["-O3", "-std=c++20", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"],
                              ["-lcuda"])
    except Exception as e:  # noqa: BLE001 - any build/load failure falls back
        logger.warning("Olala: sm_90a TPA verify kernel unavailable (%s); using the sm_80 kernel.", e)
        return None


@lru_cache(maxsize=4)
def _sm90_ctas_per_sm(tt: int) -> int:
    return max(1, int(_load_cuda_sm90().info(tt)[0]))


def _sm90_ext(q, block_size):
    """The sm_90a factor-product verify kernel, opt-in (OLALA_TPA_SPEC_SM90=1) until it is validated on Hopper;
    OLALA_TPA_SPEC_SM90_TT=1/2/4 forces its tokens per CTA."""
    if os.environ.get("OLALA_TPA_SPEC_SM90", "0") != "1" or block_size % 13:
        return None
    if torch.cuda.get_device_capability(q.device)[0] != 9:
        return None
    return _load_cuda_sm90()


def _cuda_attention_fp(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out,
                       nsplit, hkv, gq, head_dim, diff=None) -> bool:
    ext90 = _sm90_ext(q, block_size)
    force_tt = int(os.environ.get("OLALA_TPA_SPEC_SM90_TT", "0"))
    ext = ext90 if ext90 is not None else _load_cuda_fp()
    nd = qsl.shape[0] - 1
    if nsplit is None:
        if ext90 is not None:   # about its occupancy in CTAs per SM; CTAs per split = requests x token groups
            tt = int(ext90.tokens_per_cta(max_qlen, force_tt))
            per_split = nd * ((max_qlen + tt - 1) // tt)
            want, nsplit = max(1, (_sm90_ctas_per_sm(tt) * _num_sms(_dev_index(q))) // max(1, per_split)), 1
            while nsplit * 2 <= min(want, 32):
                nsplit *= 2
        else:
            nsplit = fp_num_splits(nd, max_qlen, _num_sms(_dev_index(q)))
    rph = (gq * max_qlen + 15) // 16 * 16
    qs = _i32(qsl)
    if nsplit > 1:
        po, pm, pl = _partials(nd, hkv, nsplit, rph, head_dim, q.device)
    else:
        po = pm = pl = torch.empty(0, dtype=torch.float32, device=q.device)
    args = (q, kplane, vplane, _i32(block_table), _i32(seq_lens), qs, out, po, pm, pl, max_qlen, nsplit, rph,
            float(sm_scale), float(softcap), int(block_size))
    if ext90 is not None:
        ext90.verify(*args, force_tt)
    else:
        ext.verify(*args)
    if nsplit > 1:
        return _combine(po, pm, pl, qs, out, nd, hkv, gq, head_dim, rph, nsplit, max_qlen, diff)
    return False


@lru_cache(maxsize=32)
def _heads_per_cta(max_qlen: int) -> int:
    return int(_load_cuda().heads_per_cta(max_qlen))


def _use_cuda(q, hkv, gq, rank, head_dim, max_qlen) -> bool:
    """A CUDA kernel (sm_80+, Olala 7A1B shapes) unless OLALA_TPA_SPEC_KERNEL=triton."""
    if _kernel_choice() == "triton":
        return False
    return (hkv == 12 and gq == 4 and rank == 4 and head_dim == 128 and 1 <= max_qlen <= 16
            and _sm80_plus(_dev_index(q)))


# 16-key tiles per split at least when the grid takes several waves (one CTA per SM): each split costs a CTA start
# and the write-back of its partials (~3 tiles) and their combine, so a short context uses fewer of the NSPLIT
# splits (per request, from its own length: mixed batches keep the splits of their long requests)
_MIN_SPLIT_TILES = int(os.environ.get("OLALA_TPA_SPEC_MIN_SPLIT_TILES", "32"))


def _split_grid(ctas_per_split: int, num_sms: int, nsplit: int | None) -> tuple[int, int]:
    """(launched splits, active-split cap) for the recon / lc kernels (one CTA per SM). Single-wave grids launch the
    next power of two (the combine's split axis) but activate only the splits that fill the SMs (e.g. 1 request on 56
    SMs: 18 of 32 splits x 3 head groups = 54 CTAs instead of 16 x 3 = 48); the extra ones only mark their partials
    empty. Otherwise the wave-quantized power of two."""
    if nsplit is not None:
        return nsplit, 0
    nsplit = _wave_splits(ctas_per_split, num_sms)
    fill = num_sms // max(ctas_per_split, 1)
    if ctas_per_split * nsplit <= num_sms and fill > nsplit:
        p2 = 1
        while p2 < fill and p2 < 32:
            p2 *= 2
        return p2, min(fill, p2)
    return nsplit, 0


def _wave_splits(ctas_per_split: int, num_sms: int, max_splits: int = 32) -> int:
    """Power-of-two split count minimizing the wave-quantized time ceil(C s / SMs) / s (one CTA per SM),
    the smaller count on near ties (less combine work)."""
    best, best_t = 1, float("inf")
    s = 1
    while s <= max_splits:
        t_s = -(-ctas_per_split * s // num_sms) / s
        if t_s < best_t * 0.97:
            best, best_t = s, t_s
        s *= 2
    return best


def _cuda_attention(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out,
                    nsplit, hkv, gq, head_dim, diff=None) -> bool:
    ext = _load_cuda()
    nd = qsl.shape[0] - 1
    # one CTA per SM; CTAs per split = requests x head groups
    nsplit, act_max = _split_grid(nd * (hkv // _heads_per_cta(max_qlen)), _num_sms(_dev_index(q)), nsplit)
    rph = (gq * max_qlen + 15) // 16 * 16
    qs = _i32(qsl)
    if nsplit > 1:
        po, pm, pl = _partials(nd, hkv, nsplit, rph, head_dim, q.device)
    else:
        po = pm = pl = torch.empty(0, dtype=torch.float32, device=q.device)
    multi_wave = nd * (hkv // _heads_per_cta(max_qlen)) * (act_max or nsplit) > _num_sms(_dev_index(q))
    ext.verify(q, kplane, vplane, _i32(block_table), _i32(seq_lens), qs, out, po, pm, pl, max_qlen, nsplit,
               float(sm_scale), float(softcap), int(block_size), _MIN_SPLIT_TILES if multi_wave else 0, act_max)
    if nsplit > 1:
        return _combine(po, pm, pl, qs, out, nd, hkv, gq, head_dim, rph, nsplit, max_qlen, diff)
    return False


def _cuda_attention_lc(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out,
                       nsplit, hkv, gq, head_dim, diff=None) -> bool:
    """The long-context recon kernel (T <= 8): 4 kv heads per CTA, 8-key tiles; partials / combine as the recon kernel."""
    ext = _load_cuda()
    nd = qsl.shape[0] - 1
    ctas_per_split = nd * (hkv // int(ext.lc_heads_per_cta()))
    nsms = _num_sms(_dev_index(q))
    nsplit, act_max = _split_grid(ctas_per_split, nsms, nsplit)
    rph = (gq * max_qlen + 15) // 16 * 16
    qs = _i32(qsl)
    if nsplit > 1:
        po, pm, pl = _partials(nd, hkv, nsplit, rph, head_dim, q.device)
    else:
        po = pm = pl = torch.empty(0, dtype=torch.float32, device=q.device)
    # 8-key tiles: twice the 16-key minimum of the recon kernel
    min_tiles = 2 * _MIN_SPLIT_TILES if ctas_per_split * (act_max or nsplit) > nsms else 0
    ext.verify_lc(q, kplane, vplane, _i32(block_table), _i32(seq_lens), qs, out, po, pm, pl, max_qlen, nsplit,
                  float(sm_scale), float(softcap), int(block_size), min_tiles, act_max)
    if nsplit > 1:
        return _combine(po, pm, pl, qs, out, nd, hkv, gq, head_dim, rph, nsplit, max_qlen, diff)
    return False


def spec_num_splits(num_reqs: int, num_sms: int | None = None) -> int:
    """Splits per (request, kv head): about two waves of programs (static per batch size: CUDA-graph safe)."""
    if num_sms is None:
        num_sms = _num_sms(torch.cuda.current_device())
    want = max(1, (2 * num_sms) // max(1, num_reqs * 12))
    n = 1
    while n * 2 <= min(want, 32):
        n *= 2
    return n


def _attention(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out, nsplit,
               hkv, gq, rank, head_dim, diff) -> bool:
    nd = qsl.shape[0] - 1
    if nd == 0:
        return False
    if _use_cuda(q, hkv, gq, rank, head_dim, max_qlen):
        kc = _kernel_choice(max_qlen)
        fn = {"recon": _cuda_attention, "lc": _cuda_attention_lc}.get(kc, _cuda_attention_fp)
        return fn(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out, nsplit,
                  hkv, gq, head_dim, diff)
    rowp = rank * head_dim + 2 * hkv * rank
    off_c, off_d = rank * head_dim, rank * head_dim + hkv * rank
    M = max(16, triton.next_power_of_2(gq * max_qlen))
    if nsplit is None:
        nsplit = spec_num_splits(nd)
    bt, sl, qs = _i32(block_table), _i32(seq_lens), _i32(qsl)
    assert kplane.stride(1) == rowp and kplane.stride(2) == 1 and vplane.stride(0) == kplane.stride(0)
    if nsplit > 1:
        po, pm, pl = _partials(nd, hkv, nsplit, M, head_dim, q.device)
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
        return _combine(po, pm, pl, qs, out, nd, hkv, gq, head_dim, M, nsplit, max_qlen, diff)
    return False


def factor_spec_attention(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap,
                          block_size, out, nsplit=None, hkv=12, gq=4, rank=4, head_dim=128):
    """Causal verify attention over the factor cache. q: (N, HQ*D) bf16 (decode verify rows, qsl-delimited);
    out: (N, HQ*D) bf16, rows of each request's ``qlen`` tokens written (padding rows untouched)."""
    _attention(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out, nsplit,
               hkv, gq, rank, head_dim, None)
    return out


def factor_spec_attention_diff(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap,
                               block_size, out, lam_all, diff_out, nsplit=None, hkv=12, gq=4, rank=4,
                               head_dim=128) -> bool:
    """factor_spec_attention followed by the differential combine (noise head last in each kv group, as
    diff_tpa_decode.tpa_diff_combine): when the attention is split, the split combine writes ``diff_out`` rows
    (N, hkv * (gq - 1) * D) directly and returns True (``out`` rows not written); otherwise ``out`` holds the
    attention rows and the caller still runs tpa_diff_combine (False). OLALA_TPA_SPEC_DIFF=0: always False."""
    diff = (lam_all, diff_out) if os.environ.get("OLALA_TPA_SPEC_DIFF", "1") != "0" else None
    return _attention(q, kplane, vplane, block_table, seq_lens, qsl, max_qlen, sm_scale, softcap, block_size, out,
                      nsplit, hkv, gq, rank, head_dim, diff)
