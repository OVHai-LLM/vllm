// Olala Mamba-3 MIMO speculative verify with ReplaySSM (replay_spec.py has the math and the state layout; this is
// its tensor-core implementation for sm_80+, built JIT for the running arch by replay_spec._load_cuda).
//
// One CTA per (head, request), heads fastest so the heads of a request share its rows in L2; 8 warps, 2 CTAs per SM
// (Q16 mode). Warp w owns state rows [16 (w & 3), +16) and, in the column phases, half (w >> 2) of the columns.
//   1. commit last step's accepted records (counts + rotary phase), on the GPU
//   2. the committed window: B (before bias / rotation, shared by the heads) and the head's phase of each record,
//      rotated here; the token before the window (k = 0) keeps its rotated B' in kp
//   3. flush when h + q > L: S_c <- e^{L_h} S_c + sum_{k<=h} w_k X_k (x) B'_k (fp32 accumulators, operands split
//      hi + lo bf16), token h becomes the token before the window
//   4. the q verify tokens: phase increments (all tokens at once), the phases token by token (one warp), their
//      sin / cos, B' = rot(B + bias_k), C' = rot(C + bias_q) (bf16), (A dt, gamma, beta), ring append (B shared:
//      written by the head-0 CTA; the ring holds max(L, T) + T records, so a step's reads and writes never overlap)
//   5. G[(k, r), (s, r2)] = B'_k[r] . C'_s[r2] on tensor cores, weighted by w(k, s), stored over the B' window
//   6. o[p, (s, r2)] = e^{L_c(s)} sum_n S[p][n] C'_s[r2][n] + sum_(k, r) x_k[p] xproj[r][p] (w G)[(k, r), (s, r2)],
//      then the D skip, the z gate and the MIMO out-projection, per (token, row)
// Checkpoint formats (MODE): 0 = fp32 anchor; 1 = Q16 anchor (int16 offset-binary mantissas, one fp32 scale per half
// row of 64, as OLALA_SSM_Q16) + an fp8 e4m3 read copy with one scale per row, stored in mma fragment order (lane
// (rt, l) reads its 64 B with four 16 B loads). MODE 1 computes the checkpoint term of step 6 from the fp8 copy on
// every step (it never feeds the recurrence: the flush accumulates from the Q16 anchor in fp32 and rewrites both
// copies; on a flush step each warp encodes its half of the new copy and swaps it with its partner through shared
// memory).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int D = 64, S = 128, R = 4, NA = 32, HALF = S / 2, THREADS = 256;
constexpr int LDB = S + 8;   // bf16 operand rows: conflict-free ldmatrix
constexpr float PI = 3.14159265358979323846f, TWO_PI = 6.283185307179586f, INV_TWO_PI = 0.15915494309189535f,
                FP8_MAX = 448.f;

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
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ void split2(float u0, float u1, uint32_t& hi, uint32_t& lo) {
  hi = pack_bf16(u0, u1);
  lo = pack_bf16(u0 - __uint_as_float(hi << 16), u1 - __uint_as_float(hi & 0xffff0000u));
}
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
  __half2 h = __floats2half2_rn(f.x, f.y); return *reinterpret_cast<uint32_t*>(&h);
}
// two e4m3 bytes (low byte = first value) -> f16x2 holding value / 256, exactly (subnormals included): the e4m3 bits
// placed under the f16 sign / exponent / mantissa fields; the caller folds the 2^8 into the row scale
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_div256(uint32_t v16) {
  const uint32_t e = (v16 & 0xffu) | ((v16 & 0xff00u) << 8);
  return ((e & 0x00800080u) << 8) | ((e & 0x007f007fu) << 7);
}
// float -> e4m3 byte, round to nearest even, saturating at +-448 (cvt.rn.satfinite.e4m3; in software before sm_89,
// where cuda_fp8.h's emulation is slow): normals round the fp32 mantissa to 3 bits; below 2^-6 the code is the
// value in units of 2^-9 (0..8, where 8 is the smallest normal's code)
__device__ __forceinline__ uint32_t f32_to_e4m3(float v) {
  const uint32_t sgn = (__float_as_uint(v) >> 24) & 0x80u;
  const float x = fminf(fabsf(v), FP8_MAX);
  uint32_t code;
  if (x < 0.015625f) {
    code = (uint32_t)rintf(x * 512.f);
  } else {
    const uint32_t b = __float_as_uint(x);
    const uint32_t r = b + 0x7ffffu + ((b >> 20) & 1u);   // round to nearest even at mantissa bit 20
    code = ((((r >> 23) & 0xffu) - 120u) << 3) | ((r >> 20) & 7u);   // exponent rebased 127 -> 7
    code = min(code, 0x7eu);
  }
  return sgn | code;
}
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
#else
  return (uint16_t)(f32_to_e4m3(lo) | (f32_to_e4m3(hi) << 8));
#endif
}
// Q16 offset-binary pair -> two floats (times the half-row scale)
__device__ __forceinline__ float2 q16x2(uint32_t u, float sc) {
  return make_float2((float)((int)(u & 0xffffu) - 32768) * sc, (float)((int)(u >> 16) - 32768) * sc);
}


#ifdef RV_TRACE
__device__ long long g_rv_trace[16384 * 32];
#define TR(i) do { if (threadIdx.x == 0) g_rv_trace[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 32 + (i)] = clock64(); } while (0)
#else
#define TR(i) do {} while (0)
#endif

struct VArgs {
  float* angle; void* anchor; float* asc; uint8_t* rd; float* rds;
  __nv_bfloat16* kp; __nv_bfloat16* vp; __nv_bfloat16* xr; __nv_bfloat16* bsh; float* scr; int* cnt; float* angr;
  long long ang_sst, anc_sst, asc_sst, rd_sst, rds_sst, kp_sst, vp_sst, xr_sst, bsh_sst, scr_sst, cnt_sst, angr_sst;
  int P, H, L, LT, TQ, NWM, MWP, MQP;
  const float* A; const float* dt; const float* trap; const __nv_bfloat16* bc; long long bc_stride;
  const __nv_bfloat16* x; const __nv_bfloat16* z; const __nv_bfloat16* angp; long long angp_stride;
  const float* bias_q; const float* bias_k; const float* xproj; const float* zproj; const float* outproj; const float* Dp;
  const int* slots; const int* qsl; const int* nacc; __nv_bfloat16* y;
};

constexpr int EXCH_BYTES = 8 * 32 * 64;   // flush: each warp's half of the Q16 codes (64 B per lane)
constexpr int MAXJ = 3;                    // G jobs (m16 x n16) per warp: (MWP / 16) * (MQP / 16) <= 8 * MAXJ

struct VLayout {
  int bw, cq, x, z, lam, gam, bet, Lc, wf, wks, dec, cs, sn, angc, total, gv;
  __host__ __device__ VLayout(int NWM, int MWP, int MQP, int TQ) {
    int o = 0;
    auto take = [&o](int bytes) { const int at = o; o += (bytes + 15) / 16 * 16; return at; };
    gv = MWP / 2 + ((12 - (MWP / 2) % 8) % 8);       // G^T row stride in words, = 4 mod 8: conflict-free b-fragments
    bw = take(MWP * LDB * 2);                          // B' window, then G^T hi (bf16, weighted, MQP x 2 gv)
    cq = take(MQP * LDB * 2 > EXCH_BYTES ? MQP * LDB * 2 : EXCH_BYTES);   // C'; flush: Q16 exchange; then G^T lo
    x = take(NWM * D * 2);
    z = take(TQ * D * 2);
    lam = take((NWM + 2) * 4);
    gam = take((NWM + 2) * 4);
    bet = take((NWM + 2) * 4);
    Lc = take((NWM + 2) * 4);
    wf = take((NWM + 2) * 4);
    wks = take(NWM * TQ * 4 > D * 2 * 4 ? NWM * TQ * 4 : D * 2 * 4);   // window weights; flush: |max| per (row, half)
    dec = take(TQ * 4);
    cs = take(NWM * NA * 4);    // cos of the phases (verify tokens: first the increments, then the phases)
    sn = take(NWM * NA * 4);
    angc = take(NA * 4);
    total = (o + 127) / 128 * 128;
  }
};

__device__ __forceinline__ void load_bias(float* bl, float* bh, const float* bias, int j0c) {
  *reinterpret_cast<float4*>(bl) = __ldg(reinterpret_cast<const float4*>(bias + j0c));
  *reinterpret_cast<float4*>(bl + 4) = __ldg(reinterpret_cast<const float4*>(bias + j0c + 4));
  *reinterpret_cast<float4*>(bh) = __ldg(reinterpret_cast<const float4*>(bias + j0c + HALF));
  *reinterpret_cast<float4*>(bh + 4) = __ldg(reinterpret_cast<const float4*>(bias + j0c + HALF + 4));
}

// rotation task: 8 + 8 bf16 of a row in smem (B or C, before bias; columns j0c.. and j0c + 64..), their bias, the
// phase entry: in place, bf16-rounded
__device__ __forceinline__ void rotate_chunk(__nv_bfloat16* row, const float* bl, const float* bh, const float* cs, const float* sn,
                                             int j0c) {
  const uint4 ul = *reinterpret_cast<const uint4*>(row + j0c), uh = *reinterpret_cast<const uint4*>(row + j0c + HALF);
  const __nv_bfloat16* el = reinterpret_cast<const __nv_bfloat16*>(&ul);
  const __nv_bfloat16* eh = reinterpret_cast<const __nv_bfloat16*>(&uh);
  float vl[8], vh[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) { vl[k] = bf2f(el[k]) + bl[k]; vh[k] = bf2f(eh[k]) + bh[k]; }
  if (j0c < NA) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float c = cs[j0c + k], s = sn[j0c + k];
      const float l2 = vl[k] * c - vh[k] * s, h2 = vl[k] * s + vh[k] * c; vl[k] = l2; vh[k] = h2;
    }
  }
  uint4 pl, ph;
  pl.x = pack_bf16(vl[0], vl[1]); pl.y = pack_bf16(vl[2], vl[3]); pl.z = pack_bf16(vl[4], vl[5]); pl.w = pack_bf16(vl[6], vl[7]);
  ph.x = pack_bf16(vh[0], vh[1]); ph.y = pack_bf16(vh[2], vh[3]); ph.z = pack_bf16(vh[4], vh[5]); ph.w = pack_bf16(vh[6], vh[7]);
  *reinterpret_cast<uint4*>(row + j0c) = pl;
  *reinterpret_cast<uint4*>(row + j0c + HALF) = ph;
}

// inclusive prefix sum over the lanes of a warp
__device__ __forceinline__ float warp_scan(float v, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float u = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += u;
  }
  return v;
}

template <int MODE>
__global__ void __launch_bounds__(THREADS, 2) replay_verify_kernel(const VArgs a) {
  extern __shared__ __align__(128) char smem[];
  const VLayout lo(a.NWM, a.MWP, a.MQP, a.TQ);
  __nv_bfloat16* sBw = reinterpret_cast<__nv_bfloat16*>(smem + lo.bw);
  __nv_bfloat16* sGh = reinterpret_cast<__nv_bfloat16*>(smem + lo.bw);
  __nv_bfloat16* sGl = reinterpret_cast<__nv_bfloat16*>(smem + lo.cq);
  __nv_bfloat16* sCq = reinterpret_cast<__nv_bfloat16*>(smem + lo.cq);
  uint4* sEx = reinterpret_cast<uint4*>(smem + lo.cq);
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(smem + lo.x);
  __nv_bfloat16* sZ = reinterpret_cast<__nv_bfloat16*>(smem + lo.z);
  float* sLam = reinterpret_cast<float*>(smem + lo.lam);
  float* sGam = reinterpret_cast<float*>(smem + lo.gam);
  float* sBet = reinterpret_cast<float*>(smem + lo.bet);
  float* sL = reinterpret_cast<float*>(smem + lo.Lc);
  float* sWf = reinterpret_cast<float*>(smem + lo.wf);
  float* sWks = reinterpret_cast<float*>(smem + lo.wks);
  float* sRmax = reinterpret_cast<float*>(smem + lo.wks);
  float* sDec = reinterpret_cast<float*>(smem + lo.dec);
  float* sCs = reinterpret_cast<float*>(smem + lo.cs);
  float* sSn = reinterpret_cast<float*>(smem + lo.sn);
  float* sAngC = reinterpret_cast<float*>(smem + lo.angc);
  __shared__ int sInfo[8];
  __shared__ float sDecayF;
#ifdef RV_TRACE
  if (threadIdx.x == 0) {
    unsigned long long gt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt));
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const size_t o = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 32;
    g_rv_trace[o + 31] = (long long)gt; g_rv_trace[o + 30] = smid;
    for (int i = 0; i < 30; ++i) g_rv_trace[o + i] = 0;
  }
#endif
  TR(0);

  const int H = a.H, h = blockIdx.x, b = blockIdx.y, t = threadIdx.x, LT = a.LT, TQ = a.TQ;
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, qd = lane & 3, mi = lane >> 3, li = lane & 7;
  const int rt = warp & 3, ch = warp >> 2;
  const int p0 = rt * 16 + g, p1 = p0 + 8;
  const int GV = lo.gv;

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
  if (t == 32) { sLam[0] = 0.f; sGam[0] = 0.f; sBet[0] = 0.f; }   // window entry 0: no gamma
  __syncthreads();
  TR(1);
  const int slot = sInfo[0], q0 = sInfo[1], q = sInfo[2];
  if (slot <= 0 || slot >= a.P || q <= 0) return;
  int hc = sInfo[3], org = sInfo[4];
  const bool flush = sInfo[5] != 0;
  const int acc = sInfo[6];
  float* anch32 = reinterpret_cast<float*>(a.anchor) + (size_t)slot * a.anc_sst + (size_t)h * D * S;
  const uint16_t* anch16 = reinterpret_cast<const uint16_t*>(a.anchor) + (size_t)slot * a.anc_sst + (size_t)h * D * S;
  const float* asch = MODE == 1 ? a.asc + (size_t)slot * a.asc_sst + (size_t)h * D * 2 : nullptr;
  uint8_t* rdh = MODE == 1 ? a.rd + (size_t)slot * a.rd_sst + (size_t)h * D * S : nullptr;

  // ---- checkpoint operands, fetched now. MODE 1: without a flush, the lane's 64 B of the fp8 read copy (fragment
  // order: all 128 columns of rows p0 / p1) in rq[0, 16); with one, this warp's half of the Q16 anchor rows (flush
  // accumulators), and after the flush the Q16 codes of rows p0 / p1, rq[16 hf + 8 e + jt] (column half hf, row
  // p0 / p1, column group jt) with their half-row scales hsc[hf][e]
  uint32_t rq[MODE == 1 ? 32 : 1];
  uint32_t aq[MODE == 1 ? 8 : 1][2];
  float2 af32[MODE == 0 ? 8 : 1][4];
  float hsc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
  float rsc0 = 0.f, rsc1 = 0.f, hs0 = 0.f, hs1 = 0.f;
  if constexpr (MODE == 1) {
    if (!flush) {
      const uint4* src = reinterpret_cast<const uint4*>(rdh) + (rt * 32 + lane) * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 v = __ldcg(src + i);
        rq[4 * i] = v.x; rq[4 * i + 1] = v.y; rq[4 * i + 2] = v.z; rq[4 * i + 3] = v.w;
      }
      const float* rdsh = a.rds + (size_t)slot * a.rds_sst + (size_t)h * D;
      rsc0 = __ldcg(rdsh + p0) * 256.f; rsc1 = __ldcg(rdsh + p1) * 256.f;
    } else {
#pragma unroll
      for (int jt = 0; jt < 8; ++jt) {
        const int col = ch * 64 + jt * 8 + 2 * qd;
        aq[jt][0] = __ldcg(reinterpret_cast<const unsigned int*>(anch16 + (size_t)p0 * S + col));
        aq[jt][1] = __ldcg(reinterpret_cast<const unsigned int*>(anch16 + (size_t)p1 * S + col));
      }
      hs0 = __ldcg(asch + p0 * 2 + ch); hs1 = __ldcg(asch + p1 * 2 + ch);
    }
  } else if (!flush) {
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c = ks * 16 + 2 * qd;
      af32[ks][0] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p0 * S + c));
      af32[ks][1] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p1 * S + c));
      af32[ks][2] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p0 * S + c + 8));
      af32[ks][3] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p1 * S + c + 8));
    }
  }

  // ---- inputs of the verify tokens that do not depend on the window: phase increments (2 per thread), (A dt,
  // gamma, beta) of token t < q, z rows (cp.async, waited with the window rows)
  float incv[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = t + u * THREADS, s = i / NA, ai = i % NA;
    incv[u] = 0.f;
    if (s < q) {
      const size_t n = (size_t)(q0 + s);
      incv[u] = tanhf(bf2f(a.angp[n * a.angp_stride + ai])) * a.dt[n * H + h];
    }
  }
  float lamv = 0.f, gamv = 0.f, betv = 0.f;
  if (t < q) {
    const size_t n = (size_t)(q0 + t);
    const float dts = a.dt[n * H + h], As = a.A[n * H + h], tr = a.trap[n * H + h];
    lamv = As * dts; gamv = tr * dts; betv = (1.f - tr) * dts * __expf(lamv);
  }
  for (int i = t; i < q * (D / 8); i += THREADS) {
    const int s = i >> 3, c = (i & 7) * 8;
    cp16(sZ + s * D + c, a.z + ((size_t)(q0 + s) * H + h) * D + c);
  }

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
  const __nv_bfloat16* bshs = a.bsh + (size_t)slot * a.bsh_sst;
  const __nv_bfloat16* xrh = a.xr + (size_t)slot * a.xr_sst + (size_t)h * LT * D;
  const float* scrh = a.scr + (size_t)slot * a.scr_sst + (size_t)h * LT * 4;
  const float* angrh = a.angr + (size_t)slot * a.angr_sst + (size_t)h * LT * NA;
  // ---- 2. committed window rows 0 .. hc: B (k = 0: the rotated kp; else the shared ring, before bias / rotation),
  // the head's phases, x, (A dt, gamma, beta); the rows past it are zeroed (flush operand padding)
  for (int i = t; i < (hc + 1) * R * (S / 8); i += THREADS) {
    const int row = i >> 4, c = (i & 15) * 8, k = row >> 2, r = row & 3;
    const __nv_bfloat16* src = k == 0 ? a.kp + (size_t)slot * a.kp_sst + ((size_t)r * H + h) * S + c
                                      : bshs + ((size_t)((org + k - 1) % LT) * R + r) * S + c;
    cp16(sBw + row * LDB + c, src);
  }
  for (int i = t; i < (hc + 1) * (D / 8); i += THREADS) {
    const int k = i >> 3, c = (i & 7) * 8;
    const __nv_bfloat16* src = k == 0 ? a.vp + (size_t)slot * a.vp_sst + (size_t)h * D + c
                                      : xrh + (size_t)((org + k - 1) % LT) * D + c;
    cp16(sX + k * D + c, src);
  }
  cp_commit();
  for (int i = t; i < (a.MWP - (hc + 1) * R) * (S / 8); i += THREADS) {
    const int row = (hc + 1) * R + (i >> 4), c = (i & 15) * 8;
    *reinterpret_cast<uint4*>(sBw + row * LDB + c) = make_uint4(0, 0, 0, 0);
  }
  for (int k = 1 + t; k <= hc; k += THREADS) {
    const float4 v = *reinterpret_cast<const float4*>(scrh + (size_t)((org + k - 1) % LT) * 4);
    sLam[k] = v.x; sGam[k] = v.y; sBet[k] = v.z;
  }
  for (int i = t; i < hc * NA; i += THREADS) {
    const int k = 1 + i / NA, ai = i % NA;
    float sv, cv; sincosf(__ldg(angrh + (size_t)((org + k - 1) % LT) * NA + ai), &sv, &cv);
    sSn[k * NA + ai] = sv; sCs[k * NA + ai] = cv;
  }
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
  // window-rotation tasks i = t + THREADS m all have the chunk (r, j0c) of t % 32: its bias is loaded once
  const int wr = (t & 31) >> 3, wj = (t & 7) * 8;
  float wbl[8], wbh[8];
  if (hc > 0) load_bias(wbl, wbh, a.bias_k + ((size_t)wr * H + h) * S, wj);
  cp_wait_all();
  __syncthreads();
  TR(2);
  TR(3);
  for (int i = t; i < hc * R * (HALF / 8); i += THREADS) {
    const int k = 1 + i / (R * (HALF / 8));
    rotate_chunk(sBw + (k * R + wr) * LDB, wbl, wbh, sCs + k * NA, sSn + k * NA, wj);
  }
  __syncthreads();
  TR(4);

  // ---- 3. flush the committed records
  if (flush) {
    if (warp == 0) {   // L_k = sum_{j<=k} A dt_j (k <= hc <= 31), the weights, the decay
      const float Lk = warp_scan(lane >= 1 && lane <= hc ? sLam[lane] : 0.f, lane);
      const float Lh = __shfl_sync(0xffffffffu, Lk, hc), Lk1 = __shfl_down_sync(0xffffffffu, Lk, 1);
      if (lane <= hc) {
        float w = sGam[lane] * __expf(Lh - Lk);
        if (lane + 1 <= hc) w += sBet[lane + 1] * __expf(Lh - Lk1);
        sWf[lane] = w;
      }
      if (lane == 0) sDecayF = __expf(Lh);
    }
    __syncthreads();
    TR(5);
    const float decay = sDecayF;
    const int nrows = (hc + 1) * R, nks = (nrows + 15) / 16;
    float facc[8][4];
#pragma unroll
    for (int jt = 0; jt < 8; ++jt) {
      float2 v0, v1;
      if constexpr (MODE == 0) {
        const int col = ch * 64 + jt * 8 + 2 * qd;
        v0 = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p0 * S + col));
        v1 = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p1 * S + col));
      } else {
        v0 = q16x2(aq[jt][0], hs0);
        v1 = q16x2(aq[jt][1], hs1);
      }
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
    if constexpr (MODE == 0) {
#pragma unroll
      for (int jt = 0; jt < 8; ++jt) {
        const int col = ch * 64 + jt * 8 + 2 * qd;
        *reinterpret_cast<float2*>(anch32 + (size_t)p0 * S + col) = make_float2(facc[jt][0], facc[jt][1]);
        *reinterpret_cast<float2*>(anch32 + (size_t)p1 * S + col) = make_float2(facc[jt][2], facc[jt][3]);
      }
    } else {
      // Q16 anchor: one scale per half row = this warp's columns of the row (4 lanes)
      float m0 = 0.f, m1 = 0.f;
#pragma unroll
      for (int jt = 0; jt < 8; ++jt) {
        m0 = fmaxf(m0, fmaxf(fabsf(facc[jt][0]), fabsf(facc[jt][1])));
        m1 = fmaxf(m1, fmaxf(fabsf(facc[jt][2]), fabsf(facc[jt][3])));
      }
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
      const float s0 = m0 > 0.f ? m0 / 32767.f : 1.f, s1 = m1 > 0.f ? m1 / 32767.f : 1.f;
      const float i0 = 1.f / s0, i1 = 1.f / s1;
      uint16_t* aw = reinterpret_cast<uint16_t*>(a.anchor) + (size_t)slot * a.anc_sst + (size_t)h * D * S;
      uint32_t qc[2][8];   // Q16 codes, rows p0 / p1, column groups jt (offset binary pairs)
#pragma unroll
      for (int jt = 0; jt < 8; ++jt) {
        const int q00 = (int)fminf(fmaxf(rintf(facc[jt][0] * i0), -32767.f), 32767.f) + 32768;
        const int q01 = (int)fminf(fmaxf(rintf(facc[jt][1] * i0), -32767.f), 32767.f) + 32768;
        const int q10 = (int)fminf(fmaxf(rintf(facc[jt][2] * i1), -32767.f), 32767.f) + 32768;
        const int q11 = (int)fminf(fmaxf(rintf(facc[jt][3] * i1), -32767.f), 32767.f) + 32768;
        qc[0][jt] = (uint32_t)q00 | ((uint32_t)q01 << 16);
        qc[1][jt] = (uint32_t)q10 | ((uint32_t)q11 << 16);
      }
      // the lane's 16 code words to the exchange buffer (the partner's half of the output operand, and the source of
      // the coalesced anchor write); the half-row scales follow from the maxima
      uint4* ex = sEx + ((rt * 2 + ch) * 32 + lane) * 4;
      ex[0] = make_uint4(qc[0][0], qc[0][1], qc[0][2], qc[0][3]); ex[1] = make_uint4(qc[0][4], qc[0][5], qc[0][6], qc[0][7]);
      ex[2] = make_uint4(qc[1][0], qc[1][1], qc[1][2], qc[1][3]); ex[3] = make_uint4(qc[1][4], qc[1][5], qc[1][6], qc[1][7]);
      float* ascw = a.asc + (size_t)slot * a.asc_sst + (size_t)h * D * 2;
      if (qd == 0) { ascw[p0 * 2 + ch] = s0; ascw[p1 * 2 + ch] = s1; sRmax[p0 * 2 + ch] = m0; sRmax[p1 * 2 + ch] = m1; }
      __syncthreads();
      TR(18);
      // Q16 anchor: 16 B row chunks (row p, columns 8 cc ..) gathered from the 4 lanes qd of the writing warp
      for (int i = t; i < D * (S / 8); i += THREADS) {
        const int pr = i >> 4, cc = i & 15;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(sEx)
                              + (((pr >> 4) * 2 + (cc >> 3)) * 32 + (pr & 7) * 4) * 16 + ((pr >> 3) & 1) * 8 + (cc & 7);
        *reinterpret_cast<uint4*>(aw + (size_t)pr * S + cc * 8) = make_uint4(src[0], src[16], src[32], src[48]);
      }
      // fp8 read copy (for the steps without a flush): one scale per row (both halves); this warp's fragments are
      // words 8 ch + jt of the lane's 64 B (p0 pair in the low half, p1 in the high half)
      const float mo0 = sRmax[p0 * 2 + (ch ^ 1)], mo1 = sRmax[p1 * 2 + (ch ^ 1)];
      const float r0 = fmaxf(m0, mo0), r1 = fmaxf(m1, mo1);
      const float rs0 = r0 > 0.f ? r0 / FP8_MAX : 1.f, rs1 = r1 > 0.f ? r1 / FP8_MAX : 1.f;
      const float ri0 = 1.f / rs0, ri1 = 1.f / rs1;
      uint32_t own[8];
#pragma unroll
      for (int jt = 0; jt < 8; ++jt)
        own[jt] = (uint32_t)f32x2_to_e4m3x2(facc[jt][0] * ri0, facc[jt][1] * ri0)
                | ((uint32_t)f32x2_to_e4m3x2(facc[jt][2] * ri1, facc[jt][3] * ri1) << 16);
      uint4* dst = reinterpret_cast<uint4*>(rdh) + (rt * 32 + lane) * 4 + ch * 2;
      dst[0] = make_uint4(own[0], own[1], own[2], own[3]); dst[1] = make_uint4(own[4], own[5], own[6], own[7]);
      if (ch == 0 && qd == 0) {
        float* rdsw = a.rds + (size_t)slot * a.rds_sst + (size_t)h * D;
        rdsw[p0] = rs0; rdsw[p1] = rs1;
      }
      // output operand of this step: the Q16 codes of both halves (as a read of the new anchor would see them)
      const uint4* pex = sEx + ((rt * 2 + (ch ^ 1)) * 32 + lane) * 4;
      const uint4 e0 = pex[0], e1 = pex[1], e2 = pex[2], e3 = pex[3];
      const uint32_t pw[16] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w, e2.x, e2.y, e2.z, e2.w, e3.x, e3.y, e3.z, e3.w};
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint32_t ow = qc[i >> 3][i & 7];
        rq[i] = ch == 0 ? ow : pw[i];
        rq[16 + i] = ch == 0 ? pw[i] : ow;
      }
      const float so0 = mo0 > 0.f ? mo0 / 32767.f : 1.f, so1 = mo1 > 0.f ? mo1 / 32767.f : 1.f;
      hsc[0][0] = ch == 0 ? s0 : so0; hsc[0][1] = ch == 0 ? s1 : so1;
      hsc[1][0] = ch == 0 ? so0 : s0; hsc[1][1] = ch == 0 ? so1 : s1;
    }
    __syncthreads();   // every warp done with the committed rows and the exchange buffer
    TR(6);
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
    for (int i = t; i < (a.MWP - (1 + q) * R) * (S / 8); i += THREADS) {   // past the new window: zero
      const int row = (1 + q) * R + (i >> 4), c = (i & 15) * 8;
      *reinterpret_cast<uint4*>(sBw + row * LDB + c) = make_uint4(0, 0, 0, 0);
    }
    org = (org + hc) % LT;
    hc = 0;
    TR(7);
  }

  // ---- 4. the verify tokens -> window entries hc + 1 .. hc + q
  const int base = hc + 1, nw = hc + q + 1, ntiles = (q * R + 7) / 8;
  for (int i = t; i < q * (2 * R * (S / 8) + D / 8); i += THREADS) {
    const int s = i / (2 * R * (S / 8) + D / 8), j = i % (2 * R * (S / 8) + D / 8);
    const size_t n = (size_t)(q0 + s);
    if (j < 2 * R * (S / 8)) {
      const int row = j >> 4, c = (j & 15) * 8;
      const __nv_bfloat16* src = a.bc + n * a.bc_stride + row * S + c;
      if (row < R) cp16(sBw + ((base + s) * R + row) * LDB + c, src);
      else cp16(sCq + (s * R + row - R) * LDB + c, src);
    } else {
      const int c = (j - 2 * R * (S / 8)) * 8;
      cp16(sX + (base + s) * D + c, a.x + (n * H + h) * D + c);
    }
  }
  cp_commit();
  for (int i = t; i < (ntiles * 8 - q * R) * (S / 8); i += THREADS) {   // C' rows of the last n8 tile past q R
    const int row = q * R + (i >> 4), c = (i & 15) * 8;
    *reinterpret_cast<uint4*>(sCq + row * LDB + c) = make_uint4(0, 0, 0, 0);
  }
  // verify-rotation tasks i = t + THREADS m all have the chunk t % 64 (B or C, r, j0c): its bias is loaded once
  const int vr = t & 63, visC = vr >= R * (HALF / 8), vii = visC ? vr - R * (HALF / 8) : vr, vrr = vii >> 3, vj = (vii & 7) * 8;
  float vbl[8], vbh[8];
  load_bias(vbl, vbh, (visC ? a.bias_q : a.bias_k) + ((size_t)vrr * H + h) * S, vj);
  if (t < q) { sLam[base + t] = lamv; sGam[base + t] = gamv; sBet[base + t] = betv; }
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = t + u * THREADS;
    if (i < q * NA) sCs[(base + i / NA) * NA + i % NA] = incv[u];
  }
  __syncthreads();
  TR(19);
  if (warp == 0) {   // phases, token by token (increments loaded first: the chain is ALU only)
    float inc[16];
#pragma unroll
    for (int s = 0; s < 16; ++s) inc[s] = s < q ? sCs[(base + s) * NA + lane] : 0.f;
    float th = sAngC[lane];
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (s < q) {
        th = th + inc[s] * PI;
        th -= TWO_PI * floorf(th * INV_TWO_PI);
        sCs[(base + s) * NA + lane] = th;
      }
    }
  }
  cp_wait_all();
  __syncthreads();
  TR(8);
  {
    float* angrw = a.angr + (size_t)slot * a.angr_sst + (size_t)h * LT * NA;
    for (int i = t; i < q * NA; i += THREADS) {
      const int s = i / NA, ai = i % NA, k = base + s;
      const float th = sCs[k * NA + ai];
      angrw[(size_t)((org + hc + s) % LT) * NA + ai] = th;
      float sv, cv; sincosf(th, &sv, &cv);
      sSn[k * NA + ai] = sv; sCs[k * NA + ai] = cv;
    }
    if (h == 0) {   // the shared ring: B of the verify tokens before bias / rotation (one copy for all heads)
      __nv_bfloat16* bsw = a.bsh + (size_t)slot * a.bsh_sst;
      for (int i = t; i < q * R * (S / 8); i += THREADS) {
        const int s = i / (R * (S / 8)), j = i % (R * (S / 8)), r = j >> 4, c = (j & 15) * 8;
        *reinterpret_cast<uint4*>(bsw + ((size_t)((org + hc + s) % LT) * R + r) * S + c) =
            *reinterpret_cast<const uint4*>(sBw + ((base + s) * R + r) * LDB + c);
      }
    }
  }
  __syncthreads();
  TR(20);
  for (int i = t; i < q * 2 * R * (HALF / 8); i += THREADS) {
    const int k = base + i / (2 * R * (HALF / 8));
    __nv_bfloat16* row = visC ? sCq + ((k - base) * R + vrr) * LDB : sBw + (k * R + vrr) * LDB;
    rotate_chunk(row, vbl, vbh, sCs + k * NA, sSn + k * NA, vj);
  }
  if (warp == 1) {   // cumulative A dt from the checkpoint, entries 1 .. nw - 1 (<= 32)
    const float Lk = warp_scan(lane + 1 < nw ? sLam[lane + 1] : 0.f, lane);
    if (lane + 1 < nw) sL[lane + 1] = Lk;
    if (lane == 0) sL[0] = 0.f;
  }
  __syncthreads();
  TR(9);
  {
    __nv_bfloat16* xrw = a.xr + (size_t)slot * a.xr_sst + (size_t)h * LT * D;
    float* scrw = a.scr + (size_t)slot * a.scr_sst + (size_t)h * LT * 4;
    const int per = D / 8 + 1;
    for (int i = t; i < q * per; i += THREADS) {
      const int s = i / per, j = i % per, ph = (org + hc + s) % LT;
      if (j < D / 8) {
        *reinterpret_cast<uint4*>(xrw + (size_t)ph * D + j * 8) = *reinterpret_cast<const uint4*>(sX + (base + s) * D + j * 8);
      } else {
        *reinterpret_cast<float4*>(scrw + (size_t)ph * 4) = make_float4(sLam[base + s], sGam[base + s], sBet[base + s], 0.f);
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
  TR(10);

  // ---- checkpoint term e^{...} S C'^T first (its operand registers are then free and C' is read for the last time
  // by G): warp (rt, ch) takes n8 tiles [4 ch, 4 ch + 4) of the (token, r2) columns
  const int nt0 = ch * 4, ntn = max(0, min(4, ntiles - nt0));
  float ys[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int k = 0; k < 4; ++k) ys[i][k] = 0.f;
  if (ntn > 0) {
    if (MODE == 1 && flush) {   // the new anchor's Q16 codes (fp32 operands split hi + lo, as a Q16 read)
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int hf = ks >> 2;
        uint32_t ahi[4], alo[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 v = q16x2(rq[MODE == 1 ? hf * 16 + (j & 1) * 8 + (ks & 3) * 2 + (j >> 1) : 0], hsc[hf][j & 1]);
          split2(v.x, v.y, ahi[j], alo[j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < ntn) {
            const __nv_bfloat16* crow = sCq + ((nt0 + i) * 8 + g) * LDB + ks * 16 + 2 * qd;
            uint32_t bfr[2];
            bfr[0] = *reinterpret_cast<const uint32_t*>(crow);
            bfr[1] = *reinterpret_cast<const uint32_t*>(crow + 8);
            mma_bf16(ys[i], alo, bfr); mma_bf16(ys[i], ahi, bfr);
          }
        }
      }
    } else if constexpr (MODE == 1) {   // fp8 read copy (f16 products, exact operands), row scale afterwards
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t af[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t w = rq[ks * 2 + (j >> 1)];
          af[j] = e4m3x2_to_f16x2_div256((j & 1) ? (w >> 16) : w);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < ntn) {
            const __nv_bfloat16* crow = sCq + ((nt0 + i) * 8 + g) * LDB + ks * 16 + 2 * qd;
            uint32_t bfr[2];
            bfr[0] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(crow));
            bfr[1] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(crow + 8));
            mma_f16(ys[i], af, bfr);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) { ys[i][0] *= rsc0; ys[i][1] *= rsc0; ys[i][2] *= rsc1; ys[i][3] *= rsc1; }
    } else {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int c = ks * 16 + 2 * qd;
        float2 v[4];
        if (!flush) {
#pragma unroll
          for (int k = 0; k < 4; ++k) v[k] = af32[MODE == 0 ? ks : 0][k];
        } else {
          v[0] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p0 * S + c));
          v[1] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p1 * S + c));
          v[2] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p0 * S + c + 8));
          v[3] = __ldcg(reinterpret_cast<const float2*>(anch32 + (size_t)p1 * S + c + 8));
        }
        uint32_t ahi[4], alo[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) split2(v[k].x, v[k].y, ahi[k], alo[k]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < ntn) {
            const __nv_bfloat16* crow = sCq + ((nt0 + i) * 8 + g) * LDB + c;
            uint32_t bfr[2];
            bfr[0] = *reinterpret_cast<const uint32_t*>(crow);
            bfr[1] = *reinterpret_cast<const uint32_t*>(crow + 8);
            mma_bf16(ys[i], alo, bfr); mma_bf16(ys[i], ahi, bfr);
          }
        }
      }
    }
  }
  TR(21);

  // ---- 5. G = B'_window C'^T, weighted, by m16 x n16 jobs (4 accumulator chains each), into registers; then stored
  // transposed and split hi + lo bf16 (the b-fragments of step 6) over the B' window (hi) and C' (lo)
  const int nrw = nw * R, mtiles = (nrw + 15) / 16, npairs = (ntiles + 1) / 2, njobs = mtiles * npairs;
  float gacc[MAXJ][2][4];
#pragma unroll
  for (int jj = 0; jj < MAXJ; ++jj) {
    const int job = warp + 8 * jj;
    if (job < njobs) {
      const int mt = job / npairs, np = job % npairs;
      float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f}, c2[4] = {0.f, 0.f, 0.f, 0.f}, c3[4] = {0.f, 0.f, 0.f, 0.f};
      const __nv_bfloat16* arow = sBw + (mt * 16 + (mi & 1) * 8 + li) * LDB + (mi >> 1) * 8;
      const __nv_bfloat16* brow = sCq + (np * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * LDB + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int kk = 0; kk < S; kk += 32) {
        uint32_t af[4], af2[4], bq[4], bq2[4];
        ldsm_x4(af, arow + kk);
        ldsm_x4(bq, brow + kk);
        ldsm_x4(af2, arow + kk + 16);
        ldsm_x4(bq2, brow + kk + 16);
        mma_bf16(c0, af, bq); mma_bf16(c2, af, bq + 2);
        mma_bf16(c1, af2, bq2); mma_bf16(c3, af2, bq2 + 2);
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int m = mt * 16 + g + 8 * e, k = m >> 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int ja = np * 16 + 2 * qd + i, jb = ja + 8;
          const float wa = (k < nw && (ja >> 2) < q) ? sWks[k * TQ + (ja >> 2)] : 0.f;
          const float wb = (k < nw && (jb >> 2) < q) ? sWks[k * TQ + (jb >> 2)] : 0.f;
          gacc[jj][0][2 * e + i] = (c0[2 * e + i] + c1[2 * e + i]) * wa;
          gacc[jj][1][2 * e + i] = (c2[2 * e + i] + c3[2 * e + i]) * wb;
        }
      }
    }
  }
  __syncthreads();   // every warp done reading B' and C'
#pragma unroll
  for (int jj = 0; jj < MAXJ; ++jj) {
    const int job = warp + 8 * jj;
    if (job < njobs) {
      const int mt = job / npairs, np = job % npairs;
#pragma unroll
      for (int tb = 0; tb < 2; ++tb) {
        if (2 * np + tb < ntiles) {
#pragma unroll
          for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const float v = gacc[jj][tb][2 * e + i];
              const __nv_bfloat16 hi = __float2bfloat16(v);
              const int o = (np * 16 + tb * 8 + 2 * qd + i) * 2 * GV + mt * 16 + g + 8 * e;
              sGh[o] = hi;
              sGl[o] = __float2bfloat16(v - __bfloat162float(hi));
            }
        }
      }
    }
  }
  __syncthreads();
  TR(11);

  // ---- 6. outputs
  if (ntn > 0) {
    float yw[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) yw[i][k] = 0.f;
    const uint32_t* gh = reinterpret_cast<const uint32_t*>(sGh);
    const uint32_t* gl = reinterpret_cast<const uint32_t*>(sGl);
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
          const int o = ((nt0 + i) * 8 + g) * GV + ks * 8 + qd;
          const uint32_t bhi[2] = {gh[o], gh[o + 4]}, blo[2] = {gl[o], gl[o + 4]};
          mma_bf16(yw[i], alo, bhi); mma_bf16(yw[i], ahi, blo); mma_bf16(yw[i], ahi, bhi);
        }
      }
    }
    TR(22);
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
  TR(12);
#ifdef RV_TRACE
  if (threadIdx.x == 0) {
    unsigned long long gt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt));
    g_rv_trace[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 32 + 29] = (long long)gt;
  }
#endif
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

void mamba3_replay_verify(torch::Tensor angle, torch::Tensor anchor, c10::optional<torch::Tensor> asc,
                          c10::optional<torch::Tensor> rd, c10::optional<torch::Tensor> rds,
                          torch::Tensor kp, torch::Tensor vp, torch::Tensor xr, torch::Tensor bsh, torch::Tensor scr,
                          torch::Tensor cnt, torch::Tensor angr,
                          torch::Tensor x, torch::Tensor z, torch::Tensor A, torch::Tensor dt, torch::Tensor trap,
                          torch::Tensor bc, torch::Tensor angp, torch::Tensor bias_q, torch::Tensor bias_k,
                          torch::Tensor xproj, torch::Tensor zproj, torch::Tensor outproj, torch::Tensor Dp,
                          torch::Tensor slots, torch::Tensor qsl, torch::Tensor nacc, torch::Tensor y, int64_t L, int64_t TQ) {
  const int H = anchor.size(1), LT = xr.size(2), nd = slots.size(0);
  const bool q16 = anchor.dtype() == torch::kInt16;
  TORCH_CHECK((anchor.dtype() == torch::kFloat32 || q16) && anchor.size(2) == D && anchor.size(3) == S && kp.size(1) == R && angle.size(2) == NA,
              "Olala replay verify: fp32 or Q16 anchor, D 64, S 128, R 4, 32 angles");
  TORCH_CHECK(!q16 || (asc.has_value() && rd.has_value() && rds.has_value()), "Q16 anchor needs its scales and the fp8 read copy");
  TORCH_CHECK(TQ >= 1 && TQ <= 16 && L >= 2 && L <= 31 && LT >= std::max(L, TQ) + TQ,
              "Olala replay verify: 1 <= max q <= 16, 2 <= L <= 31, ring >= max(L, q) + q");
  TORCH_CHECK(bsh.size(1) == LT && bsh.size(2) == R && bsh.size(3) == S && scr.size(2) == LT && scr.size(3) == 4 && cnt.size(2) == 4
              && angr.size(2) == LT && angr.size(3) == NA);
  TORCH_CHECK(anchor.stride(3) == 1 && anchor.stride(2) == S && anchor.stride(1) == D * S && kp.stride(1) == H * S && kp.stride(2) == S
              && vp.stride(1) == D && xr.stride(1) == LT * D && xr.stride(2) == D && bsh.stride(1) == R * S && bsh.stride(2) == S
              && scr.stride(1) == LT * 4 && cnt.stride(1) == 4 && angle.stride(1) == NA && angr.stride(1) == LT * NA
              && angr.stride(2) == NA, "Olala replay verify: pool inner dims must be contiguous");
  TORCH_CHECK((anchor.stride(0) * anchor.element_size()) % 16 == 0 && (kp.stride(0) * 2) % 16 == 0 && (vp.stride(0) * 2) % 16 == 0
              && (xr.stride(0) * 2) % 16 == 0 && (bsh.stride(0) * 2) % 16 == 0 && (scr.stride(0) * 4) % 16 == 0
              && (angr.stride(0) * 4) % 16 == 0 && (angle.stride(0) * 4) % 16 == 0, "pool slot strides must be 16B aligned");
  if (q16) TORCH_CHECK(asc->stride(1) == D * 2 && asc->stride(2) == 2 && rd->stride(1) == D * S && rd->stride(2) == S && rds->stride(1) == D
                       && (rd->stride(0) % 16) == 0 && reinterpret_cast<uintptr_t>(rd->data_ptr()) % 16 == 0);
  TORCH_CHECK(bc.stride(-1) == 1 && bc.stride(-2) == S && bc.stride(1) == R * S && (bc.stride(0) * 2) % 16 == 0
              && reinterpret_cast<uintptr_t>(bc.data_ptr()) % 16 == 0, "bn_cn: (N, 2, R, S) rows, 16B aligned");
  TORCH_CHECK(x.is_contiguous() && z.is_contiguous() && A.is_contiguous() && dt.is_contiguous() && trap.is_contiguous() && angp.stride(1) == 1);
  TORCH_CHECK(A.dtype() == torch::kFloat32 && dt.dtype() == torch::kFloat32 && trap.dtype() == torch::kFloat32 && Dp.dtype() == torch::kFloat32
              && bias_q.dtype() == torch::kFloat32 && xproj.dtype() == torch::kFloat32 && slots.dtype() == torch::kInt32
              && qsl.dtype() == torch::kInt32 && nacc.dtype() == torch::kInt32);
  if (nd == 0) return;
  VArgs a{};
  a.angle = angle.data_ptr<float>(); a.anchor = anchor.data_ptr();
  a.asc = q16 ? asc->data_ptr<float>() : nullptr; a.rd = q16 ? reinterpret_cast<uint8_t*>(rd->data_ptr()) : nullptr;
  a.rds = q16 ? rds->data_ptr<float>() : nullptr;
  a.kp = reinterpret_cast<__nv_bfloat16*>(kp.data_ptr()); a.vp = reinterpret_cast<__nv_bfloat16*>(vp.data_ptr());
  a.xr = reinterpret_cast<__nv_bfloat16*>(xr.data_ptr()); a.bsh = reinterpret_cast<__nv_bfloat16*>(bsh.data_ptr());
  a.scr = scr.data_ptr<float>(); a.cnt = cnt.data_ptr<int>(); a.angr = angr.data_ptr<float>();
  a.ang_sst = angle.stride(0); a.anc_sst = anchor.stride(0); a.asc_sst = q16 ? asc->stride(0) : 0; a.rd_sst = q16 ? rd->stride(0) : 0;
  a.rds_sst = q16 ? rds->stride(0) : 0; a.kp_sst = kp.stride(0); a.vp_sst = vp.stride(0);
  a.xr_sst = xr.stride(0); a.bsh_sst = bsh.stride(0); a.scr_sst = scr.stride(0); a.cnt_sst = cnt.stride(0); a.angr_sst = angr.stride(0);
  a.P = anchor.size(0); a.H = H; a.L = (int)L; a.LT = LT; a.TQ = (int)TQ;
  a.NWM = 1 + (int)std::max(L, TQ); a.MWP = (a.NWM * R + 15) / 16 * 16; a.MQP = ((int)TQ * R + 15) / 16 * 16;
  TORCH_CHECK((a.MWP / 16) * (a.MQP / 16) <= 8 * MAXJ, "Olala replay verify: window too long for the G tiles (lower L)");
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
  auto launch = [&](auto kernel) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    kernel<<<dim3(H, nd), THREADS, smem, stream>>>(a);
  };
  if (q16) launch(replay_verify_kernel<1>);
  else launch(replay_verify_kernel<0>);
}

// registers / local memory (spills) per thread and resident CTAs per SM of the two kernels, at the smem of (L, TQ)
std::vector<int64_t> replay_verify_attrs(int64_t L, int64_t TQ) {
  const int smem = (int)replay_verify_smem(L, TQ);
  std::vector<int64_t> out;
  auto one = [&](auto kernel) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kernel);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, THREADS, smem);
    out.insert(out.end(), {(int64_t)fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)nb, (int64_t)smem});
  };
  one(replay_verify_kernel<1>);
  one(replay_verify_kernel<0>);
  return out;
}

#ifdef RV_TRACE
torch::Tensor rv_trace(int64_t n) {
  auto out = torch::empty({n * 32}, torch::dtype(torch::kInt64));
  cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(out.data_ptr(), g_rv_trace, n * 32 * sizeof(long long));
  return out;
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("verify", &mamba3_replay_verify);
  m.def("smem", &replay_verify_smem);
  m.def("attrs", &replay_verify_attrs);
#ifdef RV_TRACE
  m.def("trace", &rv_trace);
#endif
}
