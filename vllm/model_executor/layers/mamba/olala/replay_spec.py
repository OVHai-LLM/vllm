# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ReplaySSM speculative verification for the Olala Mamba-3 MIMO layers (Liou et al., "ReplaySSM: Cache SSM
Inputs, Not State", arXiv 2610.13778, Algorithm 2), adapted to the trapezoidal, rotary, rank-R update.

Why: the conventional verify (``OlalaMamba3Mixer._decode_spec``) writes one full fp32 state per verified
position (1 + num_spec state slots of 1.6 MB per layer and request, plus the writes themselves). Here every
request keeps ONE state page: an fp32 checkpoint ``S_c`` (the anchor, never rounded) and a ring of the
inputs of the tokens since, so verifying ``q`` tokens reads ``S_c`` once and writes nothing but ring records;
the checkpoint is rewritten only by a flush.

Per request and head (``spec_state_shapes``):
  angle   (NA)              fp32   rotary phase after the last committed token
  anchor  (D, S)            fp32   checkpoint S_c
  kp, vp  (R, S) / (D)      bf16   B' and x of the token just before the window (window index 0)
  xr      (LT, D)           bf16   ring: x of each token
  br      (LT, R, S)        bf16   ring: B' = rot(B + bias_k) of each token (rotated at its own step)
  scr     (LT, 4)           fp32   ring: (A dt, gamma, beta, 0)
  cnt     (4)               int32  (committed records h, pending records, ring origin, 0)
  angr    (LT, NA)          fp32   ring: rotary phase of each token
with LT = L + T ring entries (L = flush window, T = 1 + num_spec). Window index k >= 1 lives at ring entry
``(origin + k - 1) % LT``; entries 1..h are committed, the next ``pending`` were written by the last verify.

One verify step (one program per request and head):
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
hi + lo bf16 terms). Triton, so one implementation serves sm_80 to sm_100.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import torch

from vllm.triton_utils import tl, tldevice, triton

_PI = math.pi
_TWO_PI = 2.0 * math.pi


def spec_ring_len(buffer_len: int, spec_tokens: int) -> int:
    return buffer_len + spec_tokens


def spec_state_shapes(nh: int, head_dim: int, d_state: int, mimo: int, num_angles: int, buffer_len: int,
                      spec_tokens: int) -> tuple[tuple[int, ...], ...]:
    """ReplaySSM-verify tensors following (angle, anchor, kp, vp) in the Mamba3 state tuple."""
    lt = spec_ring_len(buffer_len, spec_tokens)
    return ((nh, lt, head_dim), (nh, lt, mimo, d_state), (nh, lt, 4), (nh, 4), (nh, lt, num_angles))


def spec_state_dtypes() -> tuple[torch.dtype, ...]:
    return (torch.bfloat16, torch.bfloat16, torch.float32, torch.int32, torch.float32)


@triton.jit
def _spec_reset_kernel(cnt_ptr, s_cnt, slots_ptr, NC, BLK: tl.constexpr):
    i = tl.program_id(0)
    slot = tl.load(slots_ptr + i).to(tl.int64)
    if slot <= 0:
        return
    o = tl.arange(0, BLK)
    tl.store(cnt_ptr + slot * s_cnt + o, tl.zeros([BLK], dtype=tl.int32), mask=o < NC)


def replay_spec_reset(pools: tuple[torch.Tensor, ...], slots: torch.Tensor) -> None:
    """After a prefill: the anchor / kp / vp / angle hold the prompt's state; the ring is empty."""
    n = slots.numel()
    if n == 0:
        return
    cnt = pools[7]
    nc = cnt.shape[1] * cnt.shape[2]
    _spec_reset_kernel[(n,)](cnt, cnt.stride(0), slots, nc, BLK=triton.next_power_of_2(nc), num_warps=1)


@triton.jit
def _hilo(x):
    hi = x.to(tl.bfloat16)
    lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
    return hi, lo


@triton.jit
def _rotate(v, vp, th, n, NA: tl.constexpr, HALF: tl.constexpr):
    """rot over pairs (i, i + HALF) for i < NA, identity (bias only) elsewhere; v / vp: values and partners."""
    rot = (n % HALF) < NA
    c = tl.where(rot, tldevice.cos(th), 1.0)
    s = tl.where(rot, tldevice.sin(th), 0.0)
    return tl.where(n < HALF, v * c - vp * s, vp * s + v * c)


@triton.jit
def _replay_verify_kernel(
    ang_ptr, s_ang, anc_ptr, s_anc, kp_ptr, s_kp, vp_ptr, s_vp,
    xr_ptr, s_xr, br_ptr, s_br, scr_ptr, s_scr, cnt_ptr, s_cnt, angr_ptr, s_angr,
    x_ptr, z_ptr, A_ptr, dt_ptr, trap_ptr, bc_ptr, s_bc, angp_ptr, s_angp,
    bq_ptr, bk_ptr, xp_ptr, zp_ptr, op_ptr, Dp_ptr,
    slots_ptr, qsl_ptr, nacc_ptr, y_ptr,
    H, L, LT,
    D: tl.constexpr, S: tl.constexpr, R: tl.constexpr, NA: tl.constexpr,
    QP: tl.constexpr, NWP: tl.constexpr,
):
    PI: tl.constexpr = 3.141592653589793
    TWO_PI: tl.constexpr = 6.283185307179586
    HALF: tl.constexpr = S // 2
    b = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    q0 = tl.load(qsl_ptr + b)
    q = tl.load(qsl_ptr + b + 1) - q0
    if (slot <= 0) | (q <= 0):   # padding (PAD_SLOT_ID / the null block) or no token
        return
    dd = tl.arange(0, D)
    nn = tl.arange(0, S)
    h64 = h.to(tl.int64)
    cntp = cnt_ptr + slot * s_cnt + h64 * 4
    h0 = tl.load(cntp)
    pend = tl.load(cntp + 1)
    org = tl.load(cntp + 2)
    # ---- 1. commit last step's accepted records
    nacc = tl.load(nacc_ptr + b)
    acc = tl.minimum(tl.maximum(nacc, 0), pend)
    hc = h0 + acc
    ai = nn % HALF
    am = ai < NA
    angbase = ang_ptr + slot * s_ang + h64 * NA
    th_c = tl.load(angbase + ai, mask=am, other=0.0)
    if acc > 0:
        ph = (org + hc - 1 + LT) % LT
        th_c = tl.load(angr_ptr + slot * s_angr + (h64 * LT + ph) * NA + ai, mask=am, other=0.0)
        tl.store(angbase + ai, th_c, mask=am & (nn < HALF))
    xrb = xr_ptr + slot * s_xr + h64 * LT * D
    brb = br_ptr + slot * s_br + h64 * LT * R * S
    scb = scr_ptr + slot * s_scr + h64 * LT * 4
    kpb = kp_ptr + slot * s_kp
    vpb = vp_ptr + slot * s_vp + h64 * D
    ancb = anc_ptr + slot * s_anc + h64 * D * S
    MW: tl.constexpr = NWP * R
    mm = tl.arange(0, MW)
    km = mm // R
    rm = mm % R
    S_st = tl.load(ancb + dd[:, None] * S + nn[None, :])  # (D, S) fp32
    # ---- 2. flush the committed records when the window would overflow
    if (hc + q > L) & (hc > 0):
        kin = (km >= 1) & (km <= hc)
        phm = (org + km - 1 + LT) % LT
        ph1 = (org + km + LT) % LT
        in1 = km + 1 <= hc
        lam = tl.load(scb + phm * 4, mask=kin & (rm == 0), other=0.0)
        gam = tl.load(scb + phm * 4 + 1, mask=kin, other=0.0)
        lam1 = tl.load(scb + ph1 * 4, mask=in1, other=0.0)
        bet1 = tl.load(scb + ph1 * 4 + 2, mask=in1, other=0.0)
        Lk = tl.cumsum(lam, 0)
        Lh = tl.sum(lam, 0)
        w = gam * tl.exp(Lh - Lk) + bet1 * tl.exp(Lh - (Lk + lam1))
        w = tl.where(km <= hc, w, 0.0)
        xw = tl.where((km == 0)[:, None], tl.load(vpb + dd)[None, :].to(tl.float32),
                      tl.load(xrb + phm[:, None] * D + dd[None, :], mask=kin[:, None], other=0.0).to(tl.float32))
        xpj = tl.load(xp_ptr + (rm[:, None] * H + h64) * D + dd[None, :]).to(tl.float32)
        a_t = tl.trans(xw * w[:, None] * xpj)  # (D, MW)
        bw = tl.where((km == 0)[:, None], tl.load(kpb + (rm[:, None] * H + h64) * S + nn[None, :]),
                      tl.load(brb + (phm * R + rm)[:, None] * S + nn[None, :], mask=kin[:, None], other=0.0))
        a_hi, a_lo = _hilo(a_t)
        S_st = S_st * tl.exp(Lh) + tl.dot(a_hi, bw) + tl.dot(a_lo, bw)
        tl.store(ancb + dd[:, None] * S + nn[None, :], S_st)
        # the token h becomes the token before the window
        phh = (org + hc - 1 + LT) % LT
        rr = tl.arange(0, R)
        brow = tl.load(brb + (phh * R + rr)[:, None] * S + nn[None, :])
        xrow = tl.load(xrb + phh * D + dd)
        tl.debug_barrier()
        tl.store(kpb + (rr[:, None] * H + h64) * S + nn[None, :], brow)
        tl.store(vpb + dd, xrow)
        org = (org + hc) % LT
        hc = 0
    # ---- 3. the verify tokens: phases, B' / C', scalars -> ring entries hc+1 .. hc+q
    ss = tl.arange(0, QP)
    smask = ss < q
    rown = (q0 + ss).to(tl.int64)
    dt_s = tl.load(dt_ptr + rown * H + h64, mask=smask, other=0.0)
    A_s = tl.load(A_ptr + rown * H + h64, mask=smask, other=0.0)
    tr_s = tl.load(trap_ptr + rown * H + h64, mask=smask, other=0.0)
    lam_s = A_s * dt_s
    gam_s = tr_s * dt_s
    bet_s = (1.0 - tr_s) * dt_s * tl.exp(lam_s)
    TH = tl.zeros([QP, S], dtype=tl.float32)
    th = th_c
    for t in tl.static_range(QP):
        rt = (q0 + t).to(tl.int64)
        dt_t = tl.load(dt_ptr + rt * H + h64, mask=t < q, other=0.0)
        ap = tl.load(angp_ptr + rt * s_angp + ai, mask=am & (t < q), other=0.0).to(tl.float32)
        th = th + tldevice.tanh(ap) * dt_t * PI
        th = th - TWO_PI * tl.floor(th / TWO_PI)
        th = tl.where(am, th, 0.0)
        TH = tl.where((ss == t)[:, None], th[None, :], TH)
    MQ: tl.constexpr = QP * R
    jj = tl.arange(0, MQ)
    sj = jj // R
    rj = jj % R
    jmask = sj < q
    rowj = (q0 + sj).to(tl.int64)
    npar = (nn + HALF) % S
    thj = tl.reshape(tl.broadcast_to(TH[:, None, :], (QP, R, S)), (MQ, S))
    bkj = bk_ptr + (rj[:, None] * H + h64) * S
    bpre = tl.load(bc_ptr + rowj[:, None] * s_bc + rj[:, None] * S + nn[None, :], mask=jmask[:, None],
                   other=0.0).to(tl.float32) + tl.load(bkj + nn[None, :]).to(tl.float32)
    bpar = tl.load(bc_ptr + rowj[:, None] * s_bc + rj[:, None] * S + npar[None, :], mask=jmask[:, None],
                   other=0.0).to(tl.float32) + tl.load(bkj + npar[None, :]).to(tl.float32)
    Bq = _rotate(bpre, bpar, thj, nn[None, :], NA, HALF).to(tl.bfloat16)  # (MQ, S)
    bqj = bq_ptr + (rj[:, None] * H + h64) * S
    cpre = tl.load(bc_ptr + rowj[:, None] * s_bc + (R + rj[:, None]) * S + nn[None, :], mask=jmask[:, None],
                   other=0.0).to(tl.float32) + tl.load(bqj + nn[None, :]).to(tl.float32)
    cpar = tl.load(bc_ptr + rowj[:, None] * s_bc + (R + rj[:, None]) * S + npar[None, :], mask=jmask[:, None],
                   other=0.0).to(tl.float32) + tl.load(bqj + npar[None, :]).to(tl.float32)
    Cq = _rotate(cpre, cpar, thj, nn[None, :], NA, HALF).to(tl.bfloat16)  # (MQ, S)
    phj = (org + hc + sj) % LT
    tl.store(brb + (phj * R + rj)[:, None] * S + nn[None, :], Bq, mask=jmask[:, None])
    phs = (org + hc + ss) % LT
    xs = tl.load(x_ptr + (rown[:, None] * H + h64) * D + dd[None, :], mask=smask[:, None], other=0.0)
    tl.store(xrb + phs[:, None] * D + dd[None, :], xs, mask=smask[:, None])
    tl.store(scb + phs * 4, lam_s, mask=smask)
    tl.store(scb + phs * 4 + 1, gam_s, mask=smask)
    tl.store(scb + phs * 4 + 2, bet_s, mask=smask)
    tl.store(scb + phs * 4 + 3, tl.zeros([QP], dtype=tl.float32), mask=smask)
    tl.store(angr_ptr + slot * s_angr + (h64 * LT + phs[:, None]) * NA + nn[None, :], TH,
             mask=smask[:, None] & (nn[None, :] < NA))
    tl.store(cntp, hc)
    tl.store(cntp + 1, q)
    tl.store(cntp + 2, org)
    tl.debug_barrier()
    # ---- 4. outputs (window indices 0 .. hc + q)
    nw = hc + q
    kin = (km >= 1) & (km <= nw)
    phm = (org + km - 1 + LT) % LT
    ph1 = (org + km + LT) % LT
    in1 = km + 1 <= nw
    lam = tl.load(scb + phm * 4, mask=kin & (rm == 0), other=0.0)
    gam = tl.load(scb + phm * 4 + 1, mask=kin, other=0.0)
    lam1 = tl.load(scb + ph1 * 4, mask=in1, other=0.0)
    bet1 = tl.load(scb + ph1 * 4 + 2, mask=in1, other=0.0)
    Lk = tl.cumsum(lam, 0)
    L1 = Lk + lam1
    cj = hc + 1 + sj  # window index of each query column
    Lc = tl.sum(tl.where(km[:, None] <= cj[None, :], lam[:, None], 0.0), axis=0)  # (MQ,)
    Wm = tl.where(km[:, None] < cj[None, :],
                  gam[:, None] * tl.exp(Lc[None, :] - Lk[:, None]) + bet1[:, None] * tl.exp(Lc[None, :] - L1[:, None]),
                  tl.where(km[:, None] == cj[None, :], gam[:, None], 0.0))
    bw = tl.where((km == 0)[:, None], tl.load(kpb + (rm[:, None] * H + h64) * S + nn[None, :]),
                  tl.load(brb + (phm * R + rm)[:, None] * S + nn[None, :], mask=kin[:, None], other=0.0))
    G = tl.dot(bw, tl.trans(Cq))  # (MW, MQ) fp32
    Wf = Wm * G
    xw = tl.where((km == 0)[:, None], tl.load(vpb + dd)[None, :].to(tl.float32),
                  tl.load(xrb + phm[:, None] * D + dd[None, :], mask=kin[:, None], other=0.0).to(tl.float32))
    xpj = tl.load(xp_ptr + (rm[:, None] * H + h64) * D + dd[None, :]).to(tl.float32)
    xt = tl.trans(xw * xpj)  # (D, MW)
    x_hi, x_lo = _hilo(xt)
    w_hi, w_lo = _hilo(Wf)
    ywin = tl.dot(x_hi, w_hi) + tl.dot(x_hi, w_lo) + tl.dot(x_lo, w_hi)  # (D, MQ)
    s_hi, s_lo = _hilo(S_st)
    cqt = tl.trans(Cq)
    yst = tl.dot(s_hi, cqt) + tl.dot(s_lo, cqt)  # (D, MQ)
    o = tl.exp(Lc)[None, :] * yst + ywin  # (D, MQ): o[p, (s, r2)]
    # D skip, z gate, MIMO out-projection
    xq = tl.load(x_ptr + (rowj[None, :] * H + h64) * D + dd[:, None], mask=jmask[None, :], other=0.0).to(tl.float32)
    zq = tl.load(z_ptr + (rowj[None, :] * H + h64) * D + dd[:, None], mask=jmask[None, :], other=0.0).to(tl.float32)
    xpq = tl.load(xp_ptr + (rj[None, :] * H + h64) * D + dd[:, None]).to(tl.float32)
    zpq = tl.load(zp_ptr + (rj[None, :] * H + h64) * D + dd[:, None]).to(tl.float32)
    opq = tl.load(op_ptr + (rj[None, :] * H + h64) * D + dd[:, None]).to(tl.float32)
    Dh = tl.load(Dp_ptr + h).to(tl.float32)
    o = o + Dh * xq * xpq
    zv = zq * zpq
    o = o * (zv / (1.0 + tl.exp(-zv)))
    yv = tl.sum(tl.reshape(o * opq, (D, QP, R)), axis=2)  # (D, QP)
    tl.store(y_ptr + (rown[None, :] * H + h64) * D + dd[:, None], yv.to(y_ptr.dtype.element_ty),
             mask=smask[None, :])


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


def _use_cuda(anchor: torch.Tensor) -> bool:
    """csrc/mamba3_replay_verify.cu (tensor cores, sm_80+) unless OLALA_REPLAY_SPEC_KERNEL=triton."""
    if os.environ.get("OLALA_REPLAY_SPEC_KERNEL", "cuda") == "triton":
        return False
    return torch.cuda.get_device_capability(anchor.device) >= (8, 0)


def replay_verify(pools, x, z, A, dt, trap, bn_cn, angle_proj, bias_q, bias_k, xproj, zproj, outproj, Dp,
                  slots, qsl, num_accepted, y, buffer_len: int, max_qlen: int) -> None:
    """ReplaySSM verify of the decode tokens (qsl-delimited per request, decodes first).

    pools: (angle, anchor, kp, vp, xr, br, scr, cnt, angr); x, z: (N, H, D) bf16; A, dt, trap: (N, H) fp32;
    bn_cn: (N, 2, R, S) normalized B / C before bias and rotation; angle_proj: (N, NA) row view;
    bias_q / bias_k: (R, H, S); xproj / zproj / outproj: (R, H, D); Dp: (H,);
    slots: (nd,) state slot per request; num_accepted: (nd,) last step's accepted tokens; y: (N, H, D)."""
    angle, anchor, kp, vp, xr, br, scr, cnt, angr = pools[:9]
    nd = slots.shape[0]
    if nd == 0:
        return
    H, D, S = anchor.shape[1:]
    R = kp.shape[1]
    NA = angle.shape[2]
    LT = xr.shape[2]
    assert anchor.dtype == torch.float32, "ReplaySSM verify keeps an fp32 anchor"
    assert LT >= buffer_len + max_qlen, (LT, buffer_len, max_qlen)
    for t in (x, z, A, dt, trap):
        assert t.is_contiguous()
    assert bn_cn.stride(-1) == 1 and bn_cn.stride(-2) == S and bn_cn.stride(1) == R * S
    assert angle_proj.stride(-1) == 1
    # the committed window can hold max(L, T) records with T the configured verify length (the ring is L + T),
    # whatever this batch's longest request: size the window on T, the token tiles on this batch
    t_cfg = LT - buffer_len
    if _use_cuda(anchor):
        _load_cuda().verify(angle, anchor, kp, vp, xr, br, scr, cnt, angr, x, z, A, dt, trap, bn_cn, angle_proj,
                            bias_q, bias_k, xproj, zproj, outproj, _f32(Dp), slots, qsl, num_accepted, y,
                            buffer_len, t_cfg)
        return
    QP = max(4, triton.next_power_of_2(max_qlen))
    NWP = max(4, triton.next_power_of_2(1 + max(buffer_len, t_cfg)))
    _replay_verify_kernel[(nd, H)](
        angle, angle.stride(0), anchor, anchor.stride(0), kp, kp.stride(0), vp, vp.stride(0),
        xr, xr.stride(0), br, br.stride(0), scr, scr.stride(0), cnt, cnt.stride(0), angr, angr.stride(0),
        x, z, A, dt, trap, bn_cn, bn_cn.stride(0), angle_proj, angle_proj.stride(0),
        bias_q, bias_k, xproj, zproj, outproj, Dp,
        slots, qsl, num_accepted, y,
        H, buffer_len, LT,
        D=D, S=S, R=R, NA=NA, QP=QP, NWP=NWP, num_warps=8, num_stages=1,
    )
