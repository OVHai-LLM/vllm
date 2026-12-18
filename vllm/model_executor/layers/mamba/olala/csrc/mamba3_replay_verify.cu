// Olala Mamba-3 MIMO speculative verify with ReplaySSM (replay_spec.py has the math and the state layout; this is
// its tensor-core implementation for sm_80+, built JIT for the running arch by replay_spec._load_cuda).
//
// One CTA per (head, request), heads fastest so the heads of a request share its B / C / x rows in L2. 8 warps:
// warp w owns state rows [16 (w & 3), +16) and, in the column phases, half (w >> 2) of the columns.
//   1. commit last step's accepted records (counts + rotary phase), on the GPU
//   2. flush when h + q > L: S_c <- e^{L_h} S_c + sum_{k<=h} w_k X_k (x) B'_k (fp32 accumulators, operands split
//      hi + lo bf16), token h becomes the token before the window
//   3. the q verify tokens: phases, B' = rot(B + bias_k), C' = rot(C + bias_q) (bf16), (A dt, gamma, beta), ring append
//   4. G[(k, r), (s, r2)] = B'_k[r] . C'_s[r2] on tensor cores, stored with the window weight w(k, s) folded in
//   5. o[p, (s, r2)] = e^{L_c(s)} sum_n S[p][n] C'_s[r2][n] + sum_(k, r) x_k[p] xproj[r][p] (w G)[(k, r), (s, r2)],
//      then the D skip, the z gate and the MIMO out-projection, per (token, row)
// The anchor stays fp32 (written only by a flush); every product of an fp32 operand is split in two bf16 terms.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int D = 64, S = 128, R = 4, NA = 32, HALF = S / 2, THREADS = 256;
constexpr int LDB = S + 8;   // bf16 operand rows: conflict-free ldmatrix
constexpr float PI = 3.14159265358979323846f, TWO_PI = 6.283185307179586f;

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(s)), "l"(g)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n"); }
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }
// (u0, u1) ~= hi + lo, two bf16x2 terms (~16 mantissa bits)
__device__ __forceinline__ void split2(float u0, float u1, uint32_t& hi, uint32_t& lo) {
  hi = pack_bf16(u0, u1);
  lo = pack_bf16(u0 - __uint_as_float(hi << 16), u1 - __uint_as_float(hi & 0xffff0000u));
}

struct VArgs {
  float* angle; float* anchor; __nv_bfloat16* kp; __nv_bfloat16* vp; __nv_bfloat16* xr; __nv_bfloat16* br;
  float* scr; int* cnt; float* angr;
  long long ang_sst, anc_sst, kp_sst, vp_sst, xr_sst, br_sst, scr_sst, cnt_sst, angr_sst;
  int P, H, L, LT, TQ, NWM, MWP, MQP;
  const float* A; const float* dt; const float* trap; const __nv_bfloat16* bc; long long bc_stride;
  const __nv_bfloat16* x; const __nv_bfloat16* z; const __nv_bfloat16* angp; long long angp_stride;
  const float* bias_q; const float* bias_k; const float* xproj; const float* zproj; const float* outproj; const float* Dp;
  const int* slots; const int* qsl; const int* nacc; __nv_bfloat16* y;
};

struct VLayout {
  int bw, cq, g, x, z, lam, gam, bet, Lc, wf, wks, dec, th, cs, sn, angc, total, sg_ld;
  __host__ __device__ VLayout(int NWM, int MWP, int MQP, int TQ) {
    int o = 0;
    auto take = [&o](int bytes) { const int at = o; o += (bytes + 15) / 16 * 16; return at; };   // 16B-aligned sections
    sg_ld = MQP + 4;
    bw = take(MWP * LDB * 2);
    cq = take(MQP * LDB * 2);
    g = take(MWP * sg_ld * 4);
    x = take(NWM * D * 2);
    z = take(TQ * D * 2);
    lam = take((NWM + 2) * 4);
    gam = take((NWM + 2) * 4);
    bet = take((NWM + 2) * 4);
    Lc = take((NWM + 2) * 4);
    wf = take((NWM + 2) * 4);
    wks = take(NWM * TQ * 4);
    dec = take(TQ * 4);
    th = take(TQ * NA * 4);
    cs = take(TQ * NA * 4);
    sn = take(TQ * NA * 4);
    angc = take(NA * 4);
    total = (o + 127) / 128 * 128;
  }
};

__global__ void __launch_bounds__(THREADS, 1) replay_verify_kernel(const VArgs a) {
  extern __shared__ __align__(128) char smem[];
  const VLayout lo(a.NWM, a.MWP, a.MQP, a.TQ);
  __nv_bfloat16* sBw = reinterpret_cast<__nv_bfloat16*>(smem + lo.bw);
  __nv_bfloat16* sCq = reinterpret_cast<__nv_bfloat16*>(smem + lo.cq);
  float* sG = reinterpret_cast<float*>(smem + lo.g);
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(smem + lo.x);
  __nv_bfloat16* sZ = reinterpret_cast<__nv_bfloat16*>(smem + lo.z);
  float* sLam = reinterpret_cast<float*>(smem + lo.lam);
  float* sGam = reinterpret_cast<float*>(smem + lo.gam);
  float* sBet = reinterpret_cast<float*>(smem + lo.bet);
  float* sL = reinterpret_cast<float*>(smem + lo.Lc);
  float* sWf = reinterpret_cast<float*>(smem + lo.wf);
  float* sWks = reinterpret_cast<float*>(smem + lo.wks);
  float* sDec = reinterpret_cast<float*>(smem + lo.dec);
  float* sTh = reinterpret_cast<float*>(smem + lo.th);
  float* sCs = reinterpret_cast<float*>(smem + lo.cs);
  float* sSn = reinterpret_cast<float*>(smem + lo.sn);
  float* sAngC = reinterpret_cast<float*>(smem + lo.angc);
  __shared__ int sInfo[8];   // slot, q0, q, hc, org, flush, acc
  __shared__ float sDecayF;

  const int H = a.H, h = blockIdx.x, b = blockIdx.y, t = threadIdx.x, LT = a.LT, TQ = a.TQ;
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, qd = lane & 3, mi = lane >> 3, li = lane & 7;
  const int rt = warp & 3, ch = warp >> 2;
  const int p0 = rt * 16 + g, p1 = p0 + 8;
  const int SGLD = lo.sg_ld;

  if (t == 0) {
    const int slot = a.slots[b], q0 = a.qsl[b], q = a.qsl[b + 1] - q0;
    int hc = 0, org = 0, fl = 0, acc = 0;
    if (slot > 0 && slot < a.P && q > 0) {
      const int* cp = a.cnt + (size_t)slot * a.cnt_sst + h * 4;
      const int h0 = cp[0], pend = cp[1];
      org = cp[2];
      acc = min(max(a.nacc[b], 0), pend);
      hc = h0 + acc;
      fl = (hc + q > a.L) && hc > 0;
    }
    sInfo[0] = slot; sInfo[1] = q0; sInfo[2] = q; sInfo[3] = hc; sInfo[4] = org; sInfo[5] = fl; sInfo[6] = acc;
  }
  // zero the operand tiles (padding rows must be finite: they meet zero weights)
  {
    const int nz = (lo.g - lo.bw) / 16;   // sBw + sCq
    for (int i = t; i < nz; i += THREADS) reinterpret_cast<uint4*>(smem + lo.bw)[i] = make_uint4(0, 0, 0, 0);
    for (int i = t; i < a.NWM * D / 8; i += THREADS) reinterpret_cast<uint4*>(sX)[i] = make_uint4(0, 0, 0, 0);
    for (int i = t; i < a.NWM + 2; i += THREADS) { sLam[i] = 0.f; sGam[i] = 0.f; sBet[i] = 0.f; }
  }
  __syncthreads();
  const int slot = sInfo[0], q0 = sInfo[1], q = sInfo[2];
  if (slot <= 0 || slot >= a.P || q <= 0) return;
  int hc = sInfo[3], org = sInfo[4];
  const bool flush = sInfo[5] != 0;
  const int acc = sInfo[6];

  // ---- 1. committed rotary phase
  if (t < NA) {
    float th;
    if (acc > 0) {
      const int ph = (org + hc - 1 + LT) % LT;
      th = a.angr[(size_t)slot * a.angr_sst + ((size_t)h * LT + ph) * NA + t];
      a.angle[(size_t)slot * a.ang_sst + h * NA + t] = th;
    } else {
      th = a.angle[(size_t)slot * a.ang_sst + h * NA + t];
    }
    sAngC[t] = th;
  }
  const __nv_bfloat16* brh = a.br + (size_t)slot * a.br_sst + (size_t)h * LT * R * S;
  const __nv_bfloat16* xrh = a.xr + (size_t)slot * a.xr_sst + (size_t)h * LT * D;
  const float* scrh = a.scr + (size_t)slot * a.scr_sst + (size_t)h * LT * 4;
  // ---- committed window rows 0 .. hc: B' (k = 0: kp, else the ring), x, (A dt, gamma, beta)
  for (int i = t; i < (hc + 1) * R * (S / 8); i += THREADS) {
    const int row = i >> 4, c = (i & 15) * 8, k = row >> 2, r = row & 3;
    const __nv_bfloat16* src = k == 0 ? a.kp + (size_t)slot * a.kp_sst + ((size_t)r * H + h) * S + c
                                      : brh + ((size_t)((org + k - 1) % LT) * R + r) * S + c;
    cp16(sBw + row * LDB + c, src);
  }
  for (int i = t; i < (hc + 1) * (D / 8); i += THREADS) {
    const int k = i >> 3, c = (i & 7) * 8;
    const __nv_bfloat16* src = k == 0 ? a.vp + (size_t)slot * a.vp_sst + (size_t)h * D + c
                                      : xrh + (size_t)((org + k - 1) % LT) * D + c;
    cp16(sX + k * D + c, src);
  }
  cp_commit();
  for (int k = 1 + t; k <= hc; k += THREADS) {
    const float4 v = *reinterpret_cast<const float4*>(scrh + (size_t)((org + k - 1) % LT) * 4);
    sLam[k] = v.x; sGam[k] = v.y; sBet[k] = v.z;
  }
  // this thread's projection constants: rows p0, p1; r pair 2 (qd & 1) + {0, 1} (k slots of the A operands and
  // the output columns it holds); all r for nothing else
  float xq2[2][2], zq2[2][2], oq2[2][2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int p = e ? p1 : p0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = 2 * (qd & 1) + i;
      xq2[e][i] = __ldg(a.xproj + ((size_t)r * H + h) * D + p);
      zq2[e][i] = __ldg(a.zproj + ((size_t)r * H + h) * D + p);
      oq2[e][i] = __ldg(a.outproj + ((size_t)r * H + h) * D + p);
    }
  }
  const float Dh = a.Dp[h];
  float* anch = a.anchor + (size_t)slot * a.anc_sst + (size_t)h * D * S;
  cp_wait_all();
  __syncthreads();

  // ---- 2. flush the committed records
  if (flush) {
    if (t == 0) {
      float Lh = 0.f;
      sL[0] = 0.f;
      for (int k = 1; k <= hc; ++k) { Lh += sLam[k]; sL[k] = Lh; }
      for (int k = 0; k <= hc; ++k) {
        float w = sGam[k] * __expf(Lh - sL[k]);
        if (k + 1 <= hc) w += sBet[k + 1] * __expf(Lh - sL[k + 1]);
        sWf[k] = w;
      }
      sDecayF = __expf(Lh);
    }
    __syncthreads();
    const float decay = sDecayF;
    const int nrows = (hc + 1) * R, nks = (nrows + 15) / 16;
    float facc[8][4];
#pragma unroll
    for (int jt = 0; jt < 8; ++jt) {
      const int col = ch * 64 + jt * 8 + 2 * qd;
      const float2 v0 = __ldcg(reinterpret_cast<const float2*>(anch + (size_t)p0 * S + col));
      const float2 v1 = __ldcg(reinterpret_cast<const float2*>(anch + (size_t)p1 * S + col));
      facc[jt][0] = v0.x * decay; facc[jt][1] = v0.y * decay; facc[jt][2] = v1.x * decay; facc[jt][3] = v1.y * decay;
    }
    for (int ks = 0; ks < nks; ++ks) {
      uint32_t ahi[4], alo[4];
#pragma unroll
      for (int qq = 0; qq < 4; ++qq) {
        const int e = qq & 1, m = ks * 16 + 2 * qd + (qq >> 1) * 8, km = m >> 2, p = e ? p1 : p0;
        const float wx = m < nrows ? sWf[km] * bf2f(sX[km * D + p]) : 0.f;
        split2(wx * xq2[e][0], wx * xq2[e][1], ahi[qq], alo[qq]);
      }
#pragma unroll
      for (int jp = 0; jp < 4; ++jp) {
        uint32_t bfr[4];
        ldsm_x4_t(bfr, sBw + (ks * 16 + (mi & 1) * 8 + li) * LDB + ch * 64 + jp * 16 + (mi >> 1) * 8);
        mma_bf16(facc[2 * jp], ahi, bfr); mma_bf16(facc[2 * jp], alo, bfr);
        mma_bf16(facc[2 * jp + 1], ahi, bfr + 2); mma_bf16(facc[2 * jp + 1], alo, bfr + 2);
      }
    }
#pragma unroll
    for (int jt = 0; jt < 8; ++jt) {
      const int col = ch * 64 + jt * 8 + 2 * qd;
      *reinterpret_cast<float2*>(anch + (size_t)p0 * S + col) = make_float2(facc[jt][0], facc[jt][1]);
      *reinterpret_cast<float2*>(anch + (size_t)p1 * S + col) = make_float2(facc[jt][2], facc[jt][3]);
    }
    __syncthreads();   // every warp done with the committed rows
    // token hc becomes the token before the window: global pools and window row 0
    for (int i = t; i < R * (S / 8) + D / 8; i += THREADS) {
      if (i < R * (S / 8)) {
        const int r = i >> 4, c = (i & 15) * 8;
        const uint4 v = *reinterpret_cast<const uint4*>(sBw + (hc * R + r) * LDB + c);
        *reinterpret_cast<uint4*>(a.kp + (size_t)slot * a.kp_sst + ((size_t)r * H + h) * S + c) = v;
        *reinterpret_cast<uint4*>(sBw + r * LDB + c) = v;
      } else {
        const int c = (i - R * (S / 8)) * 8;
        const uint4 v = *reinterpret_cast<const uint4*>(sX + hc * D + c);
        *reinterpret_cast<uint4*>(a.vp + (size_t)slot * a.vp_sst + (size_t)h * D + c) = v;
        *reinterpret_cast<uint4*>(sX + c) = v;
      }
    }
    __syncthreads();
    // the old committed rows: back to zero (padding of the output window)
    for (int i = t; i < (a.MWP - R) * (S / 8); i += THREADS) {
      const int row = R + (i >> 4), c = (i & 15) * 8;
      *reinterpret_cast<uint4*>(sBw + row * LDB + c) = make_uint4(0, 0, 0, 0);
    }
    for (int i = t; i < (a.NWM - 1) * (D / 8); i += THREADS) reinterpret_cast<uint4*>(sX + D)[i] = make_uint4(0, 0, 0, 0);
    for (int i = t; i < a.NWM + 2; i += THREADS) { sLam[i] = 0.f; sGam[i] = 0.f; sBet[i] = 0.f; }
    org = (org + hc) % LT;
    hc = 0;
    __syncthreads();
  }

  // ---- 3. the verify tokens -> window entries hc + 1 .. hc + q
  const int base = hc + 1, nw = hc + q + 1;
  for (int i = t; i < q * (2 * R * (S / 8) + 2 * (D / 8)); i += THREADS) {
    const int s = i / (2 * R * (S / 8) + 2 * (D / 8)), j = i % (2 * R * (S / 8) + 2 * (D / 8));
    const size_t n = (size_t)(q0 + s);
    if (j < 2 * R * (S / 8)) {   // B (rows 0..3) and C (rows 4..7) of the token, before bias and rotation
      const int row = j >> 4, c = (j & 15) * 8;
      const __nv_bfloat16* src = a.bc + n * a.bc_stride + row * S + c;
      if (row < R) cp16(sBw + ((base + s) * R + row) * LDB + c, src);
      else cp16(sCq + (s * R + row - R) * LDB + c, src);
    } else if (j < 2 * R * (S / 8) + D / 8) {
      const int c = (j - 2 * R * (S / 8)) * 8;
      cp16(sX + (base + s) * D + c, a.x + (n * H + h) * D + c);
    } else {
      const int c = (j - 2 * R * (S / 8) - D / 8) * 8;
      cp16(sZ + s * D + c, a.z + (n * H + h) * D + c);
    }
  }
  cp_commit();
  if (t < q) {
    const size_t n = (size_t)(q0 + t);
    const float dts = a.dt[n * H + h], As = a.A[n * H + h], tr = a.trap[n * H + h];
    const float lam = As * dts;
    sLam[base + t] = lam; sGam[base + t] = tr * dts; sBet[base + t] = (1.f - tr) * dts * __expf(lam);
  }
  if (t >= 64 && t < 64 + NA) {   // phases, token by token (the decode step's order of operations)
    const int ai = t - 64;
    float th = sAngC[ai];
    for (int s = 0; s < q; ++s) {
      const size_t n = (size_t)(q0 + s);
      th = th + tanhf(bf2f(a.angp[n * a.angp_stride + ai])) * a.dt[n * H + h] * PI;
      th -= TWO_PI * floorf(th / TWO_PI);
      sTh[s * NA + ai] = th;
      float sv, cv; sincosf(th, &sv, &cv);
      sSn[s * NA + ai] = sv; sCs[s * NA + ai] = cv;
    }
  }
  cp_wait_all();
  __syncthreads();
  // bias + rotation in place, bf16-rounded: task (token, B|C, r, 8-column chunk of the low half)
  for (int i = t; i < q * 2 * R * (HALF / 8); i += THREADS) {
    const int s = i / (2 * R * (HALF / 8)), rem = i % (2 * R * (HALF / 8));
    const bool isC = rem >= R * (HALF / 8);
    const int ii = isC ? rem - R * (HALF / 8) : rem, r = ii >> 3, j0c = (ii & 7) * 8;
    __nv_bfloat16* row = isC ? sCq + (s * R + r) * LDB : sBw + ((base + s) * R + r) * LDB;
    const float* bias = (isC ? a.bias_q : a.bias_k) + ((size_t)r * H + h) * S + j0c;
    float bl[8], bh[8];
    *reinterpret_cast<float4*>(bl) = __ldg(reinterpret_cast<const float4*>(bias));
    *reinterpret_cast<float4*>(bl + 4) = __ldg(reinterpret_cast<const float4*>(bias + 4));
    *reinterpret_cast<float4*>(bh) = __ldg(reinterpret_cast<const float4*>(bias + HALF));
    *reinterpret_cast<float4*>(bh + 4) = __ldg(reinterpret_cast<const float4*>(bias + HALF + 4));
    const uint4 ul = *reinterpret_cast<const uint4*>(row + j0c), uh = *reinterpret_cast<const uint4*>(row + j0c + HALF);
    const __nv_bfloat16* el = reinterpret_cast<const __nv_bfloat16*>(&ul);
    const __nv_bfloat16* eh = reinterpret_cast<const __nv_bfloat16*>(&uh);
    float vl[8], vh[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { vl[k] = bf2f(el[k]) + bl[k]; vh[k] = bf2f(eh[k]) + bh[k]; }
    if (j0c < NA) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float c = sCs[s * NA + j0c + k], sn = sSn[s * NA + j0c + k];
        const float l2 = vl[k] * c - vh[k] * sn, h2 = vl[k] * sn + vh[k] * c; vl[k] = l2; vh[k] = h2;
      }
    }
    uint4 pl, ph;
    pl.x = pack_bf16(vl[0], vl[1]); pl.y = pack_bf16(vl[2], vl[3]); pl.z = pack_bf16(vl[4], vl[5]); pl.w = pack_bf16(vl[6], vl[7]);
    ph.x = pack_bf16(vh[0], vh[1]); ph.y = pack_bf16(vh[2], vh[3]); ph.z = pack_bf16(vh[4], vh[5]); ph.w = pack_bf16(vh[6], vh[7]);
    *reinterpret_cast<uint4*>(row + j0c) = pl;
    *reinterpret_cast<uint4*>(row + j0c + HALF) = ph;
  }
  if (t == 0) {   // cumulative log-decay over the window
    float Lc = 0.f;
    sL[0] = 0.f;
    for (int k = 1; k < nw; ++k) { Lc += sLam[k]; sL[k] = Lc; }
  }
  __syncthreads();
  // ring append (records of the verify tokens), window weights w(k, s) and decays
  {
    __nv_bfloat16* brw = a.br + (size_t)slot * a.br_sst + (size_t)h * LT * R * S;
    __nv_bfloat16* xrw = a.xr + (size_t)slot * a.xr_sst + (size_t)h * LT * D;
    float* scrw = a.scr + (size_t)slot * a.scr_sst + (size_t)h * LT * 4;
    float* angrw = a.angr + (size_t)slot * a.angr_sst + (size_t)h * LT * NA;
    const int per = R * (S / 8) + D / 8 + 1 + NA / 4;
    for (int i = t; i < q * per; i += THREADS) {
      const int s = i / per, j = i % per, ph = (org + hc + s) % LT;
      if (j < R * (S / 8)) {
        const int r = j >> 4, c = (j & 15) * 8;
        *reinterpret_cast<uint4*>(brw + ((size_t)ph * R + r) * S + c) = *reinterpret_cast<const uint4*>(sBw + ((base + s) * R + r) * LDB + c);
      } else if (j < R * (S / 8) + D / 8) {
        const int c = (j - R * (S / 8)) * 8;
        *reinterpret_cast<uint4*>(xrw + (size_t)ph * D + c) = *reinterpret_cast<const uint4*>(sX + (base + s) * D + c);
      } else if (j == R * (S / 8) + D / 8) {
        *reinterpret_cast<float4*>(scrw + (size_t)ph * 4) = make_float4(sLam[base + s], sGam[base + s], sBet[base + s], 0.f);
      } else {
        const int c = (j - R * (S / 8) - D / 8 - 1) * 4;
        *reinterpret_cast<float4*>(angrw + (size_t)ph * NA + c) = *reinterpret_cast<const float4*>(sTh + s * NA + c);
      }
    }
    for (int i = t; i < nw * TQ; i += THREADS) {
      const int k = i / TQ, s = i % TQ;
      float w = 0.f;
      if (s < q) {
        const int c = base + s;
        if (k < c) w = sGam[k] * __expf(sL[c] - sL[k]) + sBet[k + 1] * __expf(sL[c] - sL[k + 1]);
        else if (k == c) w = sGam[k];
      }
      sWks[k * TQ + s] = w;
    }
    for (int s = t; s < TQ; s += THREADS) sDec[s] = s < q ? __expf(sL[base + s]) : 0.f;
  }
  __syncthreads();

  // ---- 4. G = B'_window C'^T, weighted
  const int nrw = nw * R, mtiles = (nrw + 15) / 16, ntiles = (q * R + 7) / 8;
  for (int job = warp; job < mtiles * ntiles; job += THREADS / 32) {
    const int mt = job / ntiles, nt = job % ntiles;
    float gc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < S; kk += 16) {
      uint32_t af[4], bfr[2];
      ldsm_x4(af, sBw + (mt * 16 + (mi & 1) * 8 + li) * LDB + kk + (mi >> 1) * 8);
      ldsm_x2(bfr, sCq + (nt * 8 + (lane & 7)) * LDB + kk + ((lane >> 3) & 1) * 8);
      mma_bf16(gc, af, bfr);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int m = mt * 16 + g + 8 * e, k = m >> 2;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int j = nt * 8 + 2 * qd + i, s = j >> 2;
        const float w = (k < nw && s < q) ? sWks[k * TQ + s] : 0.f;
        sG[m * SGLD + j] = gc[2 * e + i] * w;
      }
    }
  }
  __syncthreads();

  // ---- 5. outputs: warp (rt, ch) takes n8 tiles [4 ch, 4 ch + 4) of the (token, r2) columns
  const int nt0 = ch * 4, ntn = max(0, min(4, ntiles - nt0));
  if (ntn > 0) {
    float yw[4][4], ys[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { yw[i][k] = 0.f; ys[i][k] = 0.f; }
    // window: A[p, (k, r)] = x_k[p] xproj[r][p], B = (w G)
    for (int ks = 0; ks < mtiles; ++ks) {
      uint32_t ahi[4], alo[4];
#pragma unroll
      for (int qq = 0; qq < 4; ++qq) {
        const int e = qq & 1, m = ks * 16 + 2 * qd + (qq >> 1) * 8, km = m >> 2, p = e ? p1 : p0;
        const float xv = m < nrw ? bf2f(sX[km * D + p]) : 0.f;
        split2(xv * xq2[e][0], xv * xq2[e][1], ahi[qq], alo[qq]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < ntn) {
          const int col = (nt0 + i) * 8 + g;
          uint32_t bhi[2], blo[2];
#pragma unroll
          for (int hb = 0; hb < 2; ++hb) {
            const int k0 = ks * 16 + 2 * qd + hb * 8;
            split2(sG[k0 * SGLD + col], sG[(k0 + 1) * SGLD + col], bhi[hb], blo[hb]);
          }
          mma_bf16(yw[i], alo, bhi); mma_bf16(yw[i], ahi, blo); mma_bf16(yw[i], ahi, bhi);
        }
      }
    }
    // checkpoint: A = S (fp32 anchor, hi + lo), B = C'^T
#pragma unroll 2
    for (int kk = 0; kk < S; kk += 16) {
      uint32_t ahi[4], alo[4];
      const float2 v0 = __ldcg(reinterpret_cast<const float2*>(anch + (size_t)p0 * S + kk + 2 * qd));
      const float2 v1 = __ldcg(reinterpret_cast<const float2*>(anch + (size_t)p1 * S + kk + 2 * qd));
      const float2 v2 = __ldcg(reinterpret_cast<const float2*>(anch + (size_t)p0 * S + kk + 8 + 2 * qd));
      const float2 v3 = __ldcg(reinterpret_cast<const float2*>(anch + (size_t)p1 * S + kk + 8 + 2 * qd));
      split2(v0.x, v0.y, ahi[0], alo[0]); split2(v1.x, v1.y, ahi[1], alo[1]);
      split2(v2.x, v2.y, ahi[2], alo[2]); split2(v3.x, v3.y, ahi[3], alo[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < ntn) {
          const __nv_bfloat16* crow = sCq + ((nt0 + i) * 8 + g) * LDB + kk + 2 * qd;
          uint32_t bfr[2];
          bfr[0] = *reinterpret_cast<const uint32_t*>(crow);
          bfr[1] = *reinterpret_cast<const uint32_t*>(crow + 8);
          mma_bf16(ys[i], alo, bfr); mma_bf16(ys[i], ahi, bfr);
        }
      }
    }
    // epilogue: column j = 8 nt + 2 qd + {0, 1} -> token s = 2 nt + (qd >> 1), r2 = 2 (qd & 1) + {0, 1}
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < ntn) {
        const int s = 2 * (nt0 + i) + (qd >> 1);
        const bool sv = s < q;
        const float dec = sv ? sDec[s] : 0.f;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int p = e ? p1 : p0;
          const float xt = sv ? bf2f(sX[(base + s) * D + p]) : 0.f, zt = sv ? bf2f(sZ[s * D + p]) : 0.f;
          float part = 0.f;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float o = dec * ys[i][2 * e + j] + yw[i][2 * e + j];
            o += Dh * xt * xq2[e][j];
            const float zv = zt * zq2[e][j];
            o *= __fdividef(zv, 1.f + __expf(-zv));
            part += o * oq2[e][j];
          }
          part += __shfl_xor_sync(0xffffffffu, part, 1);
          if (sv && (qd & 1) == 0) a.y[((size_t)(q0 + s) * H + h) * D + p] = __float2bfloat16(part);
        }
      }
    }
  }
  if (t == 0) {
    int* cp = a.cnt + (size_t)slot * a.cnt_sst + h * 4;
    cp[0] = hc; cp[1] = q; cp[2] = org;
  }
}
}  // namespace

int64_t replay_verify_smem(int64_t L, int64_t TQ) {
  const int NWM = 1 + (int)std::max(L, TQ), MWP = (NWM * R + 15) / 16 * 16, MQP = ((int)TQ * R + 15) / 16 * 16;
  return VLayout(NWM, MWP, MQP, (int)TQ).total;
}

void mamba3_replay_verify(torch::Tensor angle, torch::Tensor anchor, torch::Tensor kp, torch::Tensor vp, torch::Tensor xr,
                          torch::Tensor br, torch::Tensor scr, torch::Tensor cnt, torch::Tensor angr,
                          torch::Tensor x, torch::Tensor z, torch::Tensor A, torch::Tensor dt, torch::Tensor trap,
                          torch::Tensor bc, torch::Tensor angp, torch::Tensor bias_q, torch::Tensor bias_k,
                          torch::Tensor xproj, torch::Tensor zproj, torch::Tensor outproj, torch::Tensor Dp,
                          torch::Tensor slots, torch::Tensor qsl, torch::Tensor nacc, torch::Tensor y, int64_t L, int64_t TQ) {
  const int H = anchor.size(1), LT = xr.size(2), nd = slots.size(0);
  TORCH_CHECK(anchor.dtype() == torch::kFloat32 && anchor.size(2) == D && anchor.size(3) == S && kp.size(1) == R && angle.size(2) == NA,
              "Olala replay verify: fp32 anchor, D 64, S 128, R 4, 32 angles");
  TORCH_CHECK(TQ >= 1 && TQ <= 16 && L >= 2 && LT >= L + TQ, "Olala replay verify: 1 <= max q <= 16, ring >= L + q");
  TORCH_CHECK(br.size(2) == LT && br.size(3) == R && br.size(4) == S && scr.size(2) == LT && scr.size(3) == 4 && cnt.size(2) == 4
              && angr.size(2) == LT && angr.size(3) == NA);
  TORCH_CHECK(anchor.stride(3) == 1 && anchor.stride(2) == S && anchor.stride(1) == D * S && kp.stride(1) == H * S && kp.stride(2) == S
              && vp.stride(1) == D && xr.stride(1) == LT * D && xr.stride(2) == D && br.stride(1) == LT * R * S && br.stride(2) == R * S
              && br.stride(3) == S && scr.stride(1) == LT * 4 && cnt.stride(1) == 4 && angle.stride(1) == NA && angr.stride(1) == LT * NA
              && angr.stride(2) == NA, "Olala replay verify: pool inner dims must be contiguous");
  TORCH_CHECK((anchor.stride(0) * 4) % 16 == 0 && (kp.stride(0) * 2) % 16 == 0 && (vp.stride(0) * 2) % 16 == 0 && (xr.stride(0) * 2) % 16 == 0
              && (br.stride(0) * 2) % 16 == 0 && (scr.stride(0) * 4) % 16 == 0 && (angr.stride(0) * 4) % 16 == 0
              && (angle.stride(0) * 4) % 16 == 0, "pool slot strides must be 16B aligned");
  TORCH_CHECK(bc.stride(-1) == 1 && bc.stride(-2) == S && bc.stride(1) == R * S && (bc.stride(0) * 2) % 16 == 0
              && reinterpret_cast<uintptr_t>(bc.data_ptr()) % 16 == 0, "bn_cn: (N, 2, R, S) rows, 16B aligned");
  TORCH_CHECK(x.is_contiguous() && z.is_contiguous() && A.is_contiguous() && dt.is_contiguous() && trap.is_contiguous() && angp.stride(1) == 1);
  TORCH_CHECK(A.dtype() == torch::kFloat32 && dt.dtype() == torch::kFloat32 && trap.dtype() == torch::kFloat32 && Dp.dtype() == torch::kFloat32
              && bias_q.dtype() == torch::kFloat32 && xproj.dtype() == torch::kFloat32 && slots.dtype() == torch::kInt32
              && qsl.dtype() == torch::kInt32 && nacc.dtype() == torch::kInt32);
  if (nd == 0) return;
  VArgs a{};
  a.angle = angle.data_ptr<float>(); a.anchor = anchor.data_ptr<float>();
  a.kp = reinterpret_cast<__nv_bfloat16*>(kp.data_ptr()); a.vp = reinterpret_cast<__nv_bfloat16*>(vp.data_ptr());
  a.xr = reinterpret_cast<__nv_bfloat16*>(xr.data_ptr()); a.br = reinterpret_cast<__nv_bfloat16*>(br.data_ptr());
  a.scr = scr.data_ptr<float>(); a.cnt = cnt.data_ptr<int>(); a.angr = angr.data_ptr<float>();
  a.ang_sst = angle.stride(0); a.anc_sst = anchor.stride(0); a.kp_sst = kp.stride(0); a.vp_sst = vp.stride(0);
  a.xr_sst = xr.stride(0); a.br_sst = br.stride(0); a.scr_sst = scr.stride(0); a.cnt_sst = cnt.stride(0); a.angr_sst = angr.stride(0);
  a.P = anchor.size(0); a.H = H; a.L = (int)L; a.LT = LT; a.TQ = (int)TQ;
  a.NWM = 1 + (int)std::max(L, TQ); a.MWP = (a.NWM * R + 15) / 16 * 16; a.MQP = ((int)TQ * R + 15) / 16 * 16;
  a.A = A.data_ptr<float>(); a.dt = dt.data_ptr<float>(); a.trap = trap.data_ptr<float>();
  a.bc = reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()); a.bc_stride = bc.stride(0);
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); a.z = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr());
  a.angp = reinterpret_cast<const __nv_bfloat16*>(angp.data_ptr()); a.angp_stride = angp.stride(0);
  a.bias_q = bias_q.data_ptr<float>(); a.bias_k = bias_k.data_ptr<float>(); a.xproj = xproj.data_ptr<float>();
  a.zproj = zproj.data_ptr<float>(); a.outproj = outproj.data_ptr<float>(); a.Dp = Dp.data_ptr<float>();
  a.slots = slots.data_ptr<int>(); a.qsl = qsl.data_ptr<int>(); a.nacc = nacc.data_ptr<int>();
  a.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const int smem = VLayout(a.NWM, a.MWP, a.MQP, a.TQ).total;
  int dev = 0, maxs = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&maxs, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  TORCH_CHECK(smem <= maxs, "Olala replay verify: ", smem, " B of shared memory needed, ", maxs, " available (lower L)");
  auto stream = c10::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(replay_verify_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  replay_verify_kernel<<<dim3(H, nd), THREADS, smem, stream>>>(a);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("verify", &mamba3_replay_verify);
  m.def("smem", &replay_verify_smem);
}
