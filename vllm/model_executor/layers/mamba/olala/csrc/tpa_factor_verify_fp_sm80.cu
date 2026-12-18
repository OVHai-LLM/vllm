// Olala Differential-TPA speculative verify attention over the TPA-factorized paged KV cache, computed straight from
// the factor rows (sm_80+, mma.sync): the multi-token generalization of tpa_factor_decode_sm80.cu.
//
// A verify step has VT query tokens per request (the last sampled token + the drafts); token t attends to keys
// 0 .. seq_len - VT + t. One CTA per (token group of TT tokens, KV split, request), token groups fastest so the CTAs
// reading the same KV tiles run together (L2). 3 TT consumer warps = 48 query heads x TT tokens (warp w: token w / 3,
// heads 16 (w % 3) .. +16, so the causal limit is uniform in a warp) and one producer warp streaming 7-token tiles
// (+ the previous token's B rows, copied smem -> smem from the previous tile) with cp.async through 2 stages, ~40 KB
// of shared memory: two CTAs per SM on sm_86. The scores use the factor products of the decode kernel
// (qB = Q Bk^T, then the C / D coefficients per kv head), the values W Bv with W = p C + p_next D: K and V are never
// rebuilt. Same math as the decode kernel, so a verify row equals the decode of that token up to fp32 rounding.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int HQ = 48, HKV = 12, GQ = HQ / HKV, R = 4, D = 128;
constexpr int T = 7, NTOK = T + 1, NCOL = NTOK * R;     // 7-token tiles: 32 B columns (tokidx 0 = the halo)
constexpr int NT8 = NCOL / 8, KS = NCOL / 16;
constexpr int ROWP = 608, OFF_C = 512, NCOEF = 96;
constexpr int NBUF = 2;
constexpr int BAR_FULL = 1, BAR_EMPTY = BAR_FULL + NBUF;
constexpr int LDR = D + 8;
constexpr int CHUNKS_B = R * D * 2 / 16, CHUNKS_C = NCOEF * 2 / 16;

struct __align__(128) Smem {
  __nv_bfloat16 bk[NBUF][NCOL * LDR];
  __nv_bfloat16 bv[NBUF][NCOL * LDR];
  __nv_bfloat16 ck[NBUF][T * NCOEF];
  __nv_bfloat16 cv[NBUF][T * NCOEF];
};

__device__ __forceinline__ unsigned smem_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* s, const void* g, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s)), "l"(g), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
template <int NTH> __device__ __forceinline__ void bar_sync(int id) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "n"(NTH) : "memory"); }
template <int NTH> __device__ __forceinline__ void bar_arrive(int id) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "n"(NTH) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }

// Factor-cache element type: bf16 (F16 = false) or fp16 (F16 = true: fp16 factor operands, q converted once)
template <bool F16>
__device__ __forceinline__ void mma_t(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  if constexpr (F16) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    mma16816(d, a, b0, b1);
  }
}
template <bool F16>
__device__ __forceinline__ uint32_t pack_t(float lo, float hi) {
  if constexpr (F16) { const __half2 v = __floats2half2_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&v); }
  else return pack_bf16(lo, hi);
}
template <bool F16>
__device__ __forceinline__ float2 ld2f(const __nv_bfloat16* p) {   // two consecutive factor values as floats
  if constexpr (F16) return __half22float2(*reinterpret_cast<const __half2*>(p));
  else return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v) {   // q operand of the fp16 kernels (exact in range)
  const __half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
  return *reinterpret_cast<const uint32_t*>(&h);
}

struct Args {
  const __nv_bfloat16* kpl; const __nv_bfloat16* vpl; long long bstride; int BS;
  const __nv_bfloat16* q; long long q_rs;
  const int* bt; long long bt_rs; const int* seql; const int* qsl;
  __nv_bfloat16* out; long long out_rs;
  float* po; float* pm; float* pl;   // partials (NSPLIT > 1): ((req * HKV + g) * NSPLIT + s) * M + t * GQ + j
  float sm_scale, softcap;
  int NSPLIT, M;
};

__device__ __forceinline__ void load_tile(Smem& S, int buf, const __nv_bfloat16* __restrict__ kpl, const __nv_bfloat16* __restrict__ vpl,
                                          long long bstride, const int* __restrict__ btb, int BS, int stop, int t0, bool halo, int lane) {
  const int tl = t0 - 1 + lane;
  const bool vl = lane < NTOK && tl >= 0 && tl < stop;
  const long long growl = vl ? (long long)__ldg(btb + tl / BS) * bstride + (long long)(tl % BS) * ROWP : 0;
  const unsigned vmask = __ballot_sync(0xffffffffu, vl);
#pragma unroll
  for (int tok = 0; tok < NTOK; ++tok) {
    const long long grow = __shfl_sync(0xffffffffu, growl, tok);
    if (tok == 0 && !halo) continue;
    const bool valid = (vmask >> tok) & 1u;
#pragma unroll
    for (int j = 0; j < 2 * CHUNKS_B / 32; ++j) {
      const int c = lane + 32 * j, pl = c / CHUNKS_B, cc = c % CHUNKS_B, row = tok * R + cc / 16, col = (cc % 16) * 8;
      const __nv_bfloat16* src = (pl == 0 ? kpl : vpl) + grow + (cc / 16) * D + col;
      cp16((pl == 0 ? S.bk[buf] : S.bv[buf]) + row * LDR + col, src, valid);
    }
    if (tok >= 1 && lane < 2 * CHUNKS_C) {
      const int pl = lane / CHUNKS_C, k = lane % CHUNKS_C;
      const __nv_bfloat16* src = (pl == 0 ? kpl : vpl) + grow + OFF_C + k * 8;
      cp16((pl == 0 ? S.ck[buf] : S.cv[buf]) + (tok - 1) * NCOEF + k * 8, src, valid);
    }
  }
}

template <int TT, bool F16>
__global__ void __launch_bounds__(3 * TT * 32 + 32) tpa_verify_fp_kernel(const Args a) {
  constexpr int NCW = 3 * TT, CTH = NCW * 32, THREADS = CTH + 32;
  extern __shared__ __align__(128) char smem_raw[];
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  const float inv_cap = a.softcap > 0.f ? 1.f / a.softcap : 0.f;
  const int tg = blockIdx.x, sp = blockIdx.y, req = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, qd = lane & 3, rl = lane >> 2;
  const int q0 = a.qsl[req], qlen = a.qsl[req + 1] - q0, seqlen = a.seql[req];
  if (qlen <= 0 || tg * TT >= qlen) return;
  const int ctx0 = seqlen - qlen;
  const int chunk = ((seqlen + a.NSPLIT - 1) / a.NSPLIT + T - 1) / T * T;
  const int start = sp * chunk, stop = min(start + chunk, seqlen);
  const int* btb = a.bt + (size_t)req * a.bt_rs;
  const int ntiles = stop > start ? (stop - start + T - 1) / T : 0;
  // this warp: token tt of the group, heads 16 (warp % 3) .. +16
  const int tt = warp / 3, t = tg * TT + tt, hb = (warp % 3) * 16;
  const int row0 = hb + rl, row1 = row0 + 8;   // query heads
  const int g0 = row0 / GQ, g1 = row1 / GQ;
  const bool tv = warp < NCW && t < qlen;
  const int lim = ctx0 + t;                   // last key this token may see
  if (warp == NCW) {   // ---- producer
    for (int it = 0; it < ntiles; ++it) {
      const int buf = it % NBUF;
      if (it >= NBUF) bar_sync<THREADS>(BAR_EMPTY + buf);
      load_tile(S, buf, a.kpl, a.vpl, a.bstride, btb, a.BS, stop, start + it * T, it == 0, lane);
      cp_commit();
      if (it >= 1) { cp_wait<1>(); bar_arrive<THREADS>(BAR_FULL + (it - 1) % NBUF); }
    }
    if (ntiles > 0) { cp_wait<0>(); bar_arrive<THREADS>(BAR_FULL + (ntiles - 1) % NBUF); }
    return;
  }
  uint32_t qa[D / 16][4];
  {
    const __nv_bfloat16* qb = a.q + (size_t)(q0 + min(t, qlen - 1)) * a.q_rs;
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      const int col = ks * 16 + 2 * qd;
      qa[ks][0] = tv ? *reinterpret_cast<const uint32_t*>(qb + row0 * D + col) : 0u;
      qa[ks][1] = tv ? *reinterpret_cast<const uint32_t*>(qb + row1 * D + col) : 0u;
      qa[ks][2] = tv ? *reinterpret_cast<const uint32_t*>(qb + row0 * D + col + 8) : 0u;
      qa[ks][3] = tv ? *reinterpret_cast<const uint32_t*>(qb + row1 * D + col + 8) : 0u;
      if constexpr (F16) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qa[ks][i] = bf16x2_to_f16x2(qa[ks][i]);
      }
    }
  }
  float acc[D / 8 * 4];
#pragma unroll
  for (int i = 0; i < D / 8 * 4; ++i) acc[i] = 0.f;
  float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.f, l1 = 0.f;

  for (int it = 0; it < ntiles; ++it) {
    const int buf = it % NBUF, t0 = start + it * T;
    bar_sync<THREADS>(BAR_FULL + buf);
    const __nv_bfloat16* CfK = S.ck[buf] - NCOEF;
    const __nv_bfloat16* CfV = S.cv[buf] - NCOEF;
    // a warp whose token sees none of this tile skips the math (it still hands the buffers over)
    const bool live = tv && t0 <= lim;
    if (live) {
      float qB[NT8 * 4];
#pragma unroll
      for (int i = 0; i < NT8 * 4; ++i) qB[i] = 0.f;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
#pragma unroll
        for (int k2 = 0; k2 < D / 32; ++k2) {
          uint32_t bf[4];
          ldsm_x4(bf, S.bk[buf] + (nt * 8 + (lane & 7)) * LDR + k2 * 32 + (lane >> 3) * 8);
          mma_t<F16>(qB + nt * 4, qa[2 * k2], bf[0], bf[1]);
          mma_t<F16>(qB + nt * 4, qa[2 * k2 + 1], bf[2], bf[3]);
        }
      }
      float sc0[NT8], sc1[NT8], ad0[NT8], ad1[NT8];
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int k = 2 * nt + (qd >> 1), rp = 2 * (qd & 1);
        float ac0 = 0.f, ac1 = 0.f, d0 = 0.f, d1 = 0.f;
        if (k >= 1 && k <= T) {
          const __nv_bfloat16* Ck = CfK + k * NCOEF;
          float2 c0 = ld2f<F16>(Ck + g0 * R + rp);
          float2 c1 = ld2f<F16>(Ck + g1 * R + rp);
          ac0 = c0.x * qB[nt * 4 + 0] + c0.y * qB[nt * 4 + 1];
          ac1 = c1.x * qB[nt * 4 + 2] + c1.y * qB[nt * 4 + 3];
        }
        if (k <= T - 1) {
          const __nv_bfloat16* Dk = CfK + (k + 1) * NCOEF + 48;
          float2 e0 = ld2f<F16>(Dk + g0 * R + rp);
          float2 e1 = ld2f<F16>(Dk + g1 * R + rp);
          d0 = e0.x * qB[nt * 4 + 0] + e0.y * qB[nt * 4 + 1];
          d1 = e1.x * qB[nt * 4 + 2] + e1.y * qB[nt * 4 + 3];
        }
        ac0 += __shfl_xor_sync(0xffffffffu, ac0, 1); ac1 += __shfl_xor_sync(0xffffffffu, ac1, 1);
        d0 += __shfl_xor_sync(0xffffffffu, d0, 1); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
        sc0[nt] = ac0; sc1[nt] = ac1; ad0[nt] = d0; ad1[nt] = d1;
      }
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        float same0 = __shfl_xor_sync(0xffffffffu, ad0[nt], 2), same1 = __shfl_xor_sync(0xffffffffu, ad1[nt], 2);
        float prev0 = (nt > 0) ? __shfl_xor_sync(0xffffffffu, ad0[nt > 0 ? nt - 1 : 0], 2) : 0.f;
        float prev1 = (nt > 0) ? __shfl_xor_sync(0xffffffffu, ad1[nt > 0 ? nt - 1 : 0], 2) : 0.f;
        const bool odd = (qd >> 1) == 1;
        sc0[nt] += odd ? same0 : prev0; sc1[nt] += odd ? same1 : prev1;
      }
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int k = 2 * nt + (qd >> 1), tk = k - 1;
        const bool ok = (k >= 1) && (k <= T) && (t0 + tk < stop) && (t0 + tk <= lim);
        float s0 = sc0[nt] * a.sm_scale, s1 = sc1[nt] * a.sm_scale;
        if (a.softcap > 0.f) { s0 = a.softcap * tanhf(s0 * inv_cap); s1 = a.softcap * tanhf(s1 * inv_cap); }
        sc0[nt] = ok ? s0 : -CUDART_INF_F;
        sc1[nt] = ok ? s1 : -CUDART_INF_F;
      }
      float mx0 = m0, mx1 = m1;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) { mx0 = fmaxf(mx0, sc0[nt]); mx1 = fmaxf(mx1, sc1[nt]); }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float al0 = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mx0);
      const float al1 = (m1 == -CUDART_INF_F) ? 0.f : __expf(m1 - mx1);
      float ls0 = 0.f, ls1 = 0.f, pr0[NT8], pr1[NT8];
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        pr0[nt] = (sc0[nt] == -CUDART_INF_F) ? 0.f : __expf(sc0[nt] - mx0);
        pr1[nt] = (sc1[nt] == -CUDART_INF_F) ? 0.f : __expf(sc1[nt] - mx1);
        ls0 += pr0[nt]; ls1 += pr1[nt];
      }
      ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
      ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
      l0 = l0 * al0 + ls0; l1 = l1 * al1 + ls1; m0 = mx0; m1 = mx1;
#pragma unroll
      for (int nt = 0; nt < D / 8; ++nt) { acc[nt * 4 + 0] *= al0; acc[nt * 4 + 1] *= al0; acc[nt * 4 + 2] *= al1; acc[nt * 4 + 3] *= al1; }
      uint32_t aW[KS][4];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int rp = 2 * (qd & 1);
        float w[8];
        const bool hiP = (qd >> 1) == 1;
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const int tokidx = 4 * ks + (qd >> 1) + 2 * hi, ntA = 2 * ks + hi;
          const int ntB0 = ntA < NT8 ? ntA : NT8 - 1, ntB1 = ntA + 1 < NT8 ? ntA + 1 : NT8 - 1;
          const float sb0 = hiP ? pr0[ntB0] : pr0[ntB1], sb1 = hiP ? pr1[ntB0] : pr1[ntB1];
          const float pb0 = __shfl_xor_sync(0xffffffffu, sb0, 2), pb1 = __shfl_xor_sync(0xffffffffu, sb1, 2);
          const float pa0 = pr0[ntB0], pa1 = pr1[ntB0];
          float2 v0 = make_float2(0.f, 0.f), v1 = make_float2(0.f, 0.f);
          if (tokidx < NTOK) {
            if (tokidx >= 1) {
              const __nv_bfloat16* Cv = CfV + tokidx * NCOEF;
              float2 c0 = ld2f<F16>(Cv + g0 * R + rp);
              float2 c1 = ld2f<F16>(Cv + g1 * R + rp);
              v0.x += pa0 * c0.x; v0.y += pa0 * c0.y; v1.x += pa1 * c1.x; v1.y += pa1 * c1.y;
            }
            if (tokidx <= T - 1) {
              const __nv_bfloat16* Dv = CfV + (tokidx + 1) * NCOEF + 48;
              float2 d0 = ld2f<F16>(Dv + g0 * R + rp);
              float2 d1 = ld2f<F16>(Dv + g1 * R + rp);
              v0.x += pb0 * d0.x; v0.y += pb0 * d0.y; v1.x += pb1 * d1.x; v1.y += pb1 * d1.y;
            }
          }
          w[4 * hi + 0] = v0.x; w[4 * hi + 1] = v0.y; w[4 * hi + 2] = v1.x; w[4 * hi + 3] = v1.y;
        }
        aW[ks][0] = pack_t<F16>(w[0], w[1]); aW[ks][1] = pack_t<F16>(w[2], w[3]); aW[ks][2] = pack_t<F16>(w[4], w[5]); aW[ks][3] = pack_t<F16>(w[6], w[7]);
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < D / 16; ++n2) {
          uint32_t bf[4];
          const int mi = lane >> 3;
          ldsm_x4_t(bf, S.bv[buf] + (ks * 16 + (mi & 1) * 8 + (lane & 7)) * LDR + n2 * 16 + (mi >> 1) * 8);
          mma_t<F16>(acc + (2 * n2) * 4, aW[ks], bf[0], bf[1]);
          mma_t<F16>(acc + (2 * n2 + 1) * 4, aW[ks], bf[2], bf[3]);
        }
      }
    }
    // halo of the next tile = this tile's last token, copied by all the consumers (live or not) into rows 0..R-1 of
    // the next buffer (every consumer left tile it - 1, which used it, before BAR_FULL of tile it); published to the
    // others by BAR_FULL of tile it + 1
    if (it + 1 < ntiles) {
      const int nb = (it + 1) % NBUF;
      for (int i = tid; i < 2 * R * (D / 8); i += CTH) {
        const int pl = i / (R * (D / 8)), r = (i / (D / 8)) % R, c = i % (D / 8);
        const __nv_bfloat16* src = (pl == 0 ? S.bk[buf] : S.bv[buf]) + ((NTOK - 1) * R + r) * LDR + c * 8;
        __nv_bfloat16* dst = (pl == 0 ? S.bk[nb] : S.bv[nb]) + r * LDR + c * 8;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      }
    }
    if (it + NBUF < ntiles) bar_arrive<THREADS>(BAR_EMPTY + buf);
  }
  if (!tv) return;
  // ---- rows (token t, query head row0 / row1) -> kv head g, slot j = head % 4
  if (a.NSPLIT == 1) {
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    __nv_bfloat16* o0 = a.out + (size_t)(q0 + t) * a.out_rs + (size_t)row0 * D;
    __nv_bfloat16* o1 = a.out + (size_t)(q0 + t) * a.out_rs + (size_t)row1 * D;
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt) {
      *reinterpret_cast<uint32_t*>(o0 + nt * 8 + 2 * qd) = pack_bf16(acc[nt * 4 + 0] * i0, acc[nt * 4 + 1] * i0);
      *reinterpret_cast<uint32_t*>(o1 + nt * 8 + 2 * qd) = pack_bf16(acc[nt * 4 + 2] * i1, acc[nt * 4 + 3] * i1);
    }
  } else {
    const size_t b0 = (((size_t)req * HKV + g0) * a.NSPLIT + sp) * a.M + t * GQ + (row0 % GQ);
    const size_t b1 = (((size_t)req * HKV + g1) * a.NSPLIT + sp) * a.M + t * GQ + (row1 % GQ);
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt) {
      *reinterpret_cast<float2*>(a.po + b0 * D + nt * 8 + 2 * qd) = make_float2(acc[nt * 4 + 0], acc[nt * 4 + 1]);
      *reinterpret_cast<float2*>(a.po + b1 * D + nt * 8 + 2 * qd) = make_float2(acc[nt * 4 + 2], acc[nt * 4 + 3]);
    }
    if (qd == 0) { a.pm[b0] = m0; a.pl[b0] = l0; a.pm[b1] = m1; a.pl[b1] = l1; }
  }
}
}  // namespace

void tpa_factor_verify_fp(torch::Tensor q, torch::Tensor kplane, torch::Tensor vplane, torch::Tensor block_table,
                          torch::Tensor seq_lens, torch::Tensor qsl, torch::Tensor out, torch::Tensor po, torch::Tensor pm,
                          torch::Tensor pl, int64_t VT, int64_t nsplit, int64_t M, double sm_scale, double softcap,
                          int64_t block_size) {
  const int nd = qsl.size(0) - 1;
  TORCH_CHECK(VT >= 1 && VT <= 16, "Olala TPA verify: 1 <= T <= 16");
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.stride(1) == 1 && q.size(1) == HQ * D && out.stride(1) == 1);
  TORCH_CHECK(kplane.stride(1) == ROWP && kplane.stride(2) == 1 && vplane.stride(0) == kplane.stride(0));
  const bool f16 = kplane.dtype() == torch::kHalf;
  TORCH_CHECK((f16 || kplane.dtype() == torch::kBFloat16) && vplane.dtype() == kplane.dtype(), "factor planes: bf16 or fp16");
  TORCH_CHECK((kplane.stride(0) * 2) % 16 == 0 && (q.stride(0) * 2) % 16 == 0 && reinterpret_cast<uintptr_t>(kplane.data_ptr()) % 16 == 0
              && reinterpret_cast<uintptr_t>(vplane.data_ptr()) % 16 == 0, "16-byte aligned rows");
  TORCH_CHECK(block_table.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32 && qsl.dtype() == torch::kInt32);
  if (nd == 0) return;
  Args a{};
  a.kpl = reinterpret_cast<const __nv_bfloat16*>(kplane.data_ptr()); a.vpl = reinterpret_cast<const __nv_bfloat16*>(vplane.data_ptr());
  a.bstride = kplane.stride(0); a.BS = (int)block_size;
  a.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()); a.q_rs = q.stride(0);
  a.bt = block_table.data_ptr<int>(); a.bt_rs = block_table.stride(0); a.seql = seq_lens.data_ptr<int>(); a.qsl = qsl.data_ptr<int>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); a.out_rs = out.stride(0);
  a.po = po.data_ptr<float>(); a.pm = pm.data_ptr<float>(); a.pl = pl.data_ptr<float>();
  a.sm_scale = (float)sm_scale; a.softcap = (float)softcap; a.NSPLIT = (int)nsplit; a.M = (int)M;
  const int smem = (int)sizeof(Smem);
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto launch = [&](auto kernel, int TT) {
    static thread_local bool set[2][5] = {};
    if (!set[f16][TT]) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set[f16][TT] = true; }
    const int ntg = (int)((VT + TT - 1) / TT);
    kernel<<<dim3(ntg, (unsigned)nsplit, nd), 3 * TT * 32 + 32, smem, stream>>>(a);
  };
  if (VT >= 4) { if (f16) launch(tpa_verify_fp_kernel<4, true>, 4); else launch(tpa_verify_fp_kernel<4, false>, 4); }
  else if (VT >= 2) { if (f16) launch(tpa_verify_fp_kernel<2, true>, 2); else launch(tpa_verify_fp_kernel<2, false>, 2); }
  else { if (f16) launch(tpa_verify_fp_kernel<1, true>, 1); else launch(tpa_verify_fp_kernel<1, false>, 1); }
}

int64_t tpa_verify_fp_tokens_per_cta(int64_t VT) { return VT >= 4 ? 4 : VT >= 2 ? 2 : 1; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("verify", &tpa_factor_verify_fp);
  m.def("tokens_per_cta", &tpa_verify_fp_tokens_per_cta);
}
