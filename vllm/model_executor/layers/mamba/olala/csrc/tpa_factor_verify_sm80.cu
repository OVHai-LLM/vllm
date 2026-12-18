// Olala Differential-TPA speculative verify attention over the TPA-factorized paged KV cache (sm_80+, mma.sync),
// reconstruct-then-attend: the math and roundings of tpa_factor_spec._spec_attn_kernel (the Triton reference), up to the
// fp32 summation order before K / V are rounded to bf16. Query token t of a request with T verify tokens attends to keys
// 0 .. seq_len - T + t; K / V of kv head g are rebuilt from the factor rows (k = sum_r C B'_t + D B'_{t-1} in fp32,
// rounded to bf16) and fed to a FlashAttention-2 style loop (online softmax, softcap, causal mask).
//
// One CTA per (group of G kv heads, KV split, request), head groups fastest. A head's 4 T query rows (rows t * 4 + j)
// are padded to RPH = 16 ceil(4T / 16), one consumer warp per 16 rows, plus two producer warps streaming 8-token stages
// (the B' rows of the 8 tokens and of the previous one, their C / D coefficients) with cp.async into an NST-stage ring
// with mbarriers (a stage is released as soon as every warp has read it; the consumers never wait for each other there).
// The consumers attend 16-key K / V tiles (m16n8k16 for Q K^T and P V) from a double buffer while they rebuild the next
// tile into the other one, the rebuild tasks of its first stage interleaved with Q K^T and those of its second stage
// with P V (one basic block each: the FMA work fills the MMA / shuffle latencies); one consumer barrier per tile. A
// rebuild task is one (key, plane, 8 columns) for the G heads, so each B' value is converted once per CTA.
//
// A4500 (sm_86, 99 KB of shared memory per CTA): G = 2 kv heads per CTA at T = 16 (8 consumer warps), 3 stages.
// Factor planes in bf16 (fp32 rebuild, K / V rounded once to bf16) or fp16 (packed fp16 rebuild, fp16 K / V, q and P:
// no bf16 -> fp32 conversions, which are half-rate integer instructions on sm_86 / sm_89).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <algorithm>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
constexpr int HKV = 12, GQ = 4, HQ = HKV * GQ, R = 4, D = 128, ROWP = 608, OFF_C = 512, NCOEF = 96;
constexpr int SB = 8, NTOK = SB + 1;            // 8-token B' stages (+ the previous token)
constexpr int BN = 2 * SB, LDR = D + 8;         // 16-key K / V tiles (two stages)
constexpr int CB = R * D / 8, CC = NCOEF / 8;   // 16-byte chunks per token and plane: B' 64, C / D 12
constexpr int STAGE_B = 2 * NTOK * R * D * 2, STAGE = STAGE_B + 2 * SB * NCOEF * 2;
constexpr int KV_HEAD = 2 * BN * LDR * 2;       // one head's K and V tile
constexpr int BAR_CONS = 1;                     // named barrier of the consumer warps (0: __syncthreads)

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16z(void* s, const void* g, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s)), "l"(g), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  uint64_t st;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(st) : "r"(smem_u32(b)) : "memory");
}
// arrival when all of this thread's previous cp.async copies have landed
__device__ __forceinline__ void mbar_cp_arrive(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
  unsigned done = 0;
  while (!done) {
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(smem_u32(b)), "r"(parity) : "memory");
  }
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }
// Factor-cache element type: bf16 (F16 = false) or fp16 (F16 = true; K / V tiles, q and P in fp16, fp32 accumulators)
template <bool F16>
__device__ __forceinline__ void mma_t(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  if constexpr (F16) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    mma16816(c, a, b0, b1);
  }
}
template <bool F16>
__device__ __forceinline__ uint32_t pack_t(float lo, float hi) {
  if constexpr (F16) { const __half2 v = __floats2half2_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&v); }
  else return pack_bf16(lo, hi);
}
// bf16 pair -> fp16 pair (the q operand of the fp16 kernels; exact within the fp16 range)
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v) {
  const __half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
// tanh within ~2e-7 (absolute) in a few instructions (libdevice tanhf costs ~25 per score)
__device__ __forceinline__ float tanh_fast(float x) {
  const float e = __expf(2.f * fabsf(x));
  return copysignf(1.f - __fdividef(2.f, e + 1.f), x);
}

struct Args {
  const __nv_bfloat16* q; long long q_rs;            // (N, HQ * D) verify queries, normalized + scaled
  const __nv_bfloat16* kpl; const __nv_bfloat16* vpl; long long bstride; int BS;
  const int* bt; long long bt_rs; const int* seql; const int* qsl;
  __nv_bfloat16* out; long long out_rs;
  float* po; float* pm; float* pl;                   // split partials (NSPLIT > 1): ((req * HKV + g) * NSPLIT + s) * RPH + row
  float sm_scale, softcap;
  int RPH, NSPLIT, NST, NPW;                         // NPW producer warps (stage j -> producer j % NPW)
  int MIN_TILES;                                     // > 0: a request uses ceil(tiles / MIN_TILES) <= NSPLIT splits
  int ACT_MAX;                                       // > 0: at most this many active splits (NSPLIT is a power of two)
};

__host__ __device__ inline int smem_bytes(int G, int NST) { return NST * STAGE + 2 * G * KV_HEAD + 2 * NST * 8; }

// One rebuild task of the 16-key K / V tile: task i = (key i / 32, plane (i / 16) % 2, 8 columns), for the G heads in
// blocks of HB (a B' value is converted once per block); the key's B' rows and coefficients are in stage st.
template <int G, bool F16 = false>
__device__ __forceinline__ void rebuild_task(const char* __restrict__ smem, int st, int i, int n0, int hg, __nv_bfloat16* kv) {
  constexpr int HB = G % 3 == 0 ? 3 : (G % 2 == 0 ? 2 : 1);
  const int c = (i % (D / 8)) * 8, plane = (i / (D / 8)) % 2, k = i / (2 * (D / 8)), tok = k % SB;
  const char* sp = smem + st * STAGE;
  const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sp) + (size_t)plane * NTOK * R * D;
  const __nv_bfloat16* co = reinterpret_cast<const __nv_bfloat16*>(sp + STAGE_B) + (size_t)(plane * SB + tok) * NCOEF;
  const bool has_prev = n0 + k > 0;
  if constexpr (F16) {
    // packed fp16: k = sum_r C B'_t + D B'_{t-1}, two columns per instruction, no conversion; the tile stays fp16
    const __half* coh = reinterpret_cast<const __half*>(co);
#pragma unroll
    for (int h0 = 0; h0 < G; h0 += HB) {
      __half2 acc[HB][4];
#pragma unroll
      for (int h = 0; h < HB; ++h)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[h][e] = __float2half2_rn(0.f);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint4 ub = *reinterpret_cast<const uint4*>(sB + ((size_t)(tok + 1) * R + r) * D + c);
        const uint4 up = *reinterpret_cast<const uint4*>(sB + ((size_t)tok * R + r) * D + c);
        const __half2* bw = reinterpret_cast<const __half2*>(&ub);
        const __half2* pw = reinterpret_cast<const __half2*>(&up);
        __half2 cr[HB], dr[HB];
#pragma unroll
        for (int h = 0; h < HB; ++h) {
          const int hd = hg * G + h0 + h;
          cr[h] = __half2half2(coh[hd * R + r]);
          dr[h] = has_prev ? __half2half2(coh[HKV * R + hd * R + r]) : __float2half2_rn(0.f);
        }
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2)
#pragma unroll
          for (int h = 0; h < HB; ++h) acc[h][e2] = __hfma2(dr[h], pw[e2], __hfma2(cr[h], bw[e2], acc[h][e2]));
      }
#pragma unroll
      for (int h = 0; h < HB; ++h)
        *reinterpret_cast<uint4*>(kv + ((size_t)((h0 + h) * 2 + plane) * BN + k) * LDR + c) = *reinterpret_cast<const uint4*>(acc[h]);
    }
    return;
  }
#pragma unroll
  for (int h0 = 0; h0 < G; h0 += HB) {
    float acc[HB][8];
#pragma unroll
    for (int h = 0; h < HB; ++h)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[h][e] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint4 ub = *reinterpret_cast<const uint4*>(sB + ((size_t)(tok + 1) * R + r) * D + c);
      const uint4 up = *reinterpret_cast<const uint4*>(sB + ((size_t)tok * R + r) * D + c);
      const uint32_t bw[4] = {ub.x, ub.y, ub.z, ub.w}, pw[4] = {up.x, up.y, up.z, up.w};
      float cr[HB], dr[HB];
#pragma unroll
      for (int h = 0; h < HB; ++h) {
        const int hd = hg * G + h0 + h;
        cr[h] = __bfloat162float(co[hd * R + r]);
        dr[h] = has_prev ? __bfloat162float(co[HKV * R + hd * R + r]) : 0.f;
      }
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        const float b0 = bf_lo(bw[e2]), b1 = bf_hi(bw[e2]), p0 = bf_lo(pw[e2]), p1 = bf_hi(pw[e2]);
#pragma unroll
        for (int h = 0; h < HB; ++h) {   // bf16 x bf16 products are exact in fp32: only the summation order differs
          acc[h][2 * e2] = fmaf(dr[h], p0, fmaf(cr[h], b0, acc[h][2 * e2]));
          acc[h][2 * e2 + 1] = fmaf(dr[h], p1, fmaf(cr[h], b1, acc[h][2 * e2 + 1]));
        }
      }
    }
#pragma unroll
    for (int h = 0; h < HB; ++h) {
      uint4 pk;
      pk.x = pack_bf16(acc[h][0], acc[h][1]); pk.y = pack_bf16(acc[h][2], acc[h][3]);
      pk.z = pack_bf16(acc[h][4], acc[h][5]); pk.w = pack_bf16(acc[h][6], acc[h][7]);
      *reinterpret_cast<uint4*>(kv + ((size_t)((h0 + h) * 2 + plane) * BN + k) * LDR + c) = pk;
    }
  }
}

// Rebuild the whole tile from stages sa (keys 0..7) and sb (keys 8..15): a warp's 32 tasks share a key, the keys of sa
// come first and sa is released before sb is awaited; every warp arrives once per stage.
template <int G, bool F16>
__device__ __forceinline__ void rebuild(const char* __restrict__ smem, int sa, int sb, uint64_t* full, uint64_t* empty, unsigned par_a,
                                        unsigned par_b, int n0, int hg, __nv_bfloat16* kv, int t, int nct, int lane) {
  bool a_done = false;
  mbar_wait(full + sa, par_a);
  for (int i = t; i < 2 * BN * (D / 8); i += nct) {
    if (i / (2 * (D / 8)) >= SB && !a_done) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + sa);
      a_done = true;
      mbar_wait(full + sb, par_b);
    }
    rebuild_task<G, F16>(smem, i / (2 * (D / 8)) < SB ? sa : sb, i, n0, hg, kv);
  }
  __syncwarp();
  if (lane == 0) {
    if (!a_done) mbar_arrive(empty + sa);
    mbar_arrive(empty + sb);
  }
}

// At most 12 warps (consumers + producers), one CTA per SM: each SM sub-partition (16K registers) then holds <= 3 of the
// CTA's warps, i.e. 168 registers per thread (a 13th warp would put 4 on one sub-partition: 128); <= 8 warps (W <= 4
// consumers): 255.
// NT > 0: NT rebuild tasks per thread (consumer warps W = G * RPH / 16 in {2, 4, 8}), interleaved with the attention of
// the previous tile; NT = 0: generic split, half of the warps rebuilding first, half attending first.
template <int G, int NT, bool F16>
__global__ void __maxnreg__((NT == 4 || NT == 8) ? 255 : 168) tpa_verify_kernel(const Args a) {
  extern __shared__ __align__(128) char smem[];
  const int RPH = a.RPH, NST = a.NST, wph = RPH / 16, ncw = G * wph, nct = ncw * 32;
  const int hg = blockIdx.x, s = blockIdx.y, req = blockIdx.z, t = threadIdx.x;
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, qd = lane & 3;
  const int q0 = a.qsl[req], qlen = a.qsl[req + 1] - q0, seqlen = a.seql[req];
  if (qlen <= 0) return;
  const int ctx0 = seqlen - qlen;
  // splits of this request: all NSPLIT, or (multi-wave grids) at least MIN_TILES tiles each, so a short context does
  // not pay NSPLIT CTA starts / partial write-backs and their combine; its unused splits only mark their partials empty
  const int nsp = a.ACT_MAX > 0 ? min(a.NSPLIT, a.ACT_MAX) : a.NSPLIT;
  const int act = a.MIN_TILES > 0 ? max(1, min(nsp, ((seqlen + BN - 1) / BN + a.MIN_TILES - 1) / a.MIN_TILES)) : nsp;
  const int chunk = ((seqlen + act - 1) / act + BN - 1) / BN * BN;
  const int k_lo = s * chunk, k_hi = min(seqlen, k_lo + chunk);
  const int ntiles = k_hi > k_lo ? (k_hi - k_lo + BN - 1) / BN : 0;
  if (ntiles == 0 && a.NSPLIT > 1) {
    for (int i = t; i < G * RPH; i += blockDim.x) {
      const size_t base = (((size_t)req * HKV + hg * G + i / RPH) * a.NSPLIT + s) * RPH + i % RPH;
      a.pm[base] = -INFINITY; a.pl[base] = 0.f;
    }
    return;
  }
  const int* btr = a.bt + (size_t)req * a.bt_rs;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST * STAGE + 2 * G * KV_HEAD);
  uint64_t* empty = full + NST;
  __nv_bfloat16* kvbuf = reinterpret_cast<__nv_bfloat16*>(smem + NST * STAGE);
  if (t == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 32); mbar_init(empty + i, ncw); }
  }
  __syncthreads();

  if (warp >= ncw) {   // ---- producers: stage j = keys k_lo + 8 j .. + 7 and the previous token
    const int nstages = 2 * ntiles, pw = warp - ncw;
    // lane l: row of token n0 - 1 + l of stage j, resolved one stage ahead (the block-table read is off the critical path)
    auto row_of = [&](int j) -> long long {
      const int kp = k_lo + j * SB - 1 + lane;
      const bool vl = lane < NTOK && kp >= 0 && kp < k_hi;
      return vl ? (long long)__ldg(btr + kp / a.BS) * a.bstride + (long long)(kp % a.BS) * ROWP : -1;
    };
    long long row_next = pw < nstages ? row_of(pw) : -1;
    for (int j = pw; j < nstages; j += a.NPW) {
      const int st = j % NST;
      const long long rowl = row_next;
      if (j + a.NPW < nstages) row_next = row_of(j + a.NPW);
      if (j >= NST) mbar_wait(empty + st, ((j / NST) - 1) & 1);
      char* sb = smem + st * STAGE;
      const unsigned vmask = __ballot_sync(0xffffffffu, rowl >= 0);
#pragma unroll
      for (int tok = 0; tok < NTOK; ++tok) {
        const bool valid = (vmask >> tok) & 1u;
        const long long rs = __shfl_sync(0xffffffffu, rowl, tok), row = valid ? rs : 0;
#pragma unroll
        for (int jj = 0; jj < 2 * CB / 32; ++jj) {
          const int c = lane + 32 * jj, pl = c / CB, cc = c % CB;
          cp16z(reinterpret_cast<__nv_bfloat16*>(sb) + ((size_t)(pl * NTOK + tok) * R * D) + cc * 8, (pl ? a.vpl : a.kpl) + row + cc * 8, valid);
        }
        if (tok >= 1 && lane < 2 * CC) {
          const int pl = lane / CC, k = lane % CC;
          cp16z(reinterpret_cast<__nv_bfloat16*>(sb + STAGE_B) + (size_t)(pl * SB + tok - 1) * NCOEF + k * 8,
                (pl ? a.vpl : a.kpl) + row + OFF_C + k * 8, valid);
        }
      }
      mbar_cp_arrive(full + st);
    }
    return;
  }

  const int gi = warp / wph, rb = warp % wph, head = hg * G + gi;   // this consumer warp: kv head, 16-row block
  const int r0 = rb * 16 + g, r1 = r0 + 8;                          // rows t * 4 + j of the head
  const int tk0 = r0 >> 2, tk1 = r1 >> 2;
  const bool v0 = tk0 < qlen, v1 = tk1 < qlen;
  const int lim0 = v0 ? ctx0 + tk0 : -1, lim1 = v1 ? ctx0 + tk1 : -1;   // last key of each row
  uint32_t qa[8][4];
  {
    const __nv_bfloat16* q0p = a.q + (size_t)(q0 + min(tk0, qlen - 1)) * a.q_rs + (size_t)(head * GQ + (r0 & 3)) * D;
    const __nv_bfloat16* q1p = a.q + (size_t)(q0 + min(tk1, qlen - 1)) * a.q_rs + (size_t)(head * GQ + (r1 & 3)) * D;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c = ks * 16 + 2 * qd;
      qa[ks][0] = v0 ? *reinterpret_cast<const uint32_t*>(q0p + c) : 0u;
      qa[ks][1] = v1 ? *reinterpret_cast<const uint32_t*>(q1p + c) : 0u;
      qa[ks][2] = v0 ? *reinterpret_cast<const uint32_t*>(q0p + c + 8) : 0u;
      qa[ks][3] = v1 ? *reinterpret_cast<const uint32_t*>(q1p + c + 8) : 0u;
      if constexpr (F16) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qa[ks][i] = bf16x2_to_f16x2(qa[ks][i]);
      }
    }
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
  float m_i[2] = {-INFINITY, -INFINITY}, l_i[2] = {0.f, 0.f};
  const float cap = a.softcap, inv_cap = cap > 0.f ? 1.f / cap : 0.f;

  // rebuild tile j into buffer j % 2: wait for its two stages, release them once read
  auto rebuild_tile = [&](int j) {
    const int sa = (2 * j) % NST, sb = (2 * j + 1) % NST;
    rebuild<G, F16>(smem, sa, sb, full, empty, ((2 * j) / NST) & 1, ((2 * j + 1) / NST) & 1, k_lo + j * BN, hg,
               kvbuf + (size_t)(j & 1) * G * (KV_HEAD / 2), t, nct, lane);
  };
  // attend tile j; with REB (interleaved kernels), rebuild tile j + 1 meanwhile: the tasks of its first stage inside the
  // Q K^T section, those of its second stage inside the P V section, so the FMA work fills the MMA / shuffle latencies
  auto step = [&](int j, auto reb) {
    constexpr bool REB = decltype(reb)::value;
    const int n0 = k_lo + j * BN;
    const __nv_bfloat16* sK = kvbuf + (size_t)(j & 1) * G * (KV_HEAD / 2) + (size_t)(gi * 2) * BN * LDR;
    const __nv_bfloat16* sV = sK + (size_t)BN * LDR;
    const int jr = j + 1, ra = (2 * jr) % NST, rbs = (2 * jr + 1) % NST, nr0 = k_lo + jr * BN;
    __nv_bfloat16* kvd = kvbuf + (size_t)(jr & 1) * G * (KV_HEAD / 2);
    if constexpr (REB) mbar_wait(full + ra, ((2 * jr) / NST) & 1);
    // S = Q K^T, two accumulators per n8 tile (even / odd k16 steps) to halve the dependent MMA chain
    float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}, sc2[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t bk[4];
        ldsm_x4(bk, sK + (nt * 8 + (lane & 7)) * LDR + k2 * 32 + (lane >> 3) * 8);
        mma_t<F16>(sc[nt], qa[2 * k2], bk[0], bk[1]);
        mma_t<F16>(sc2[nt], qa[2 * k2 + 1], bk[2], bk[3]);
      }
      if constexpr (REB) {
        if (k2 < NT / 2) rebuild_task<G, F16>(smem, ra, t + k2 * nct, nr0, hg, kvd);
      }
    }
    if constexpr (REB) {
#pragma unroll
      for (int q = 4; q < NT / 2; ++q) rebuild_task<G, F16>(smem, ra, t + q * nct, nr0, hg, kvd);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + ra);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int k = 0; k < 4; ++k) sc[nt][k] += sc2[nt][k];
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int key = n0 + nt * 8 + 2 * qd + (k & 1), e = k >> 1;
        float v = sc[nt][k] * a.sm_scale;
        if (cap > 0.f) v = cap * tanh_fast(v * inv_cap);
        const bool ok = key < k_hi && key <= (e ? lim1 : lim0);
        v = ok ? v : -INFINITY;
        sc[nt][k] = v;
        mx[e] = fmaxf(mx[e], v);
      }
    }
    float scale[2], msafe[2], rs[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 1));
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 2));
      const float mn = fmaxf(m_i[e], mx[e]);
      msafe[e] = mn == -INFINITY ? 0.f : mn;
      scale[e] = __expf(m_i[e] - msafe[e]);
      m_i[e] = mn;
    }
    float p[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      p[nt][0] = __expf(sc[nt][0] - msafe[0]); p[nt][1] = __expf(sc[nt][1] - msafe[0]);
      p[nt][2] = __expf(sc[nt][2] - msafe[1]); p[nt][3] = __expf(sc[nt][3] - msafe[1]);
    }
    rs[0] = p[0][0] + p[0][1] + p[1][0] + p[1][1];
    rs[1] = p[0][2] + p[0][3] + p[1][2] + p[1][3];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      rs[e] += __shfl_xor_sync(0xffffffffu, rs[e], 1);
      rs[e] += __shfl_xor_sync(0xffffffffu, rs[e], 2);
      l_i[e] = l_i[e] * scale[e] + rs[e];
    }
    // the running max rarely moves after the first tiles: skip the rescale when no row of the warp needs it
    if (__any_sync(0xffffffffu, scale[0] != 1.f || scale[1] != 1.f)) {
#pragma unroll
      for (int i = 0; i < 16; ++i) { o[i][0] *= scale[0]; o[i][1] *= scale[0]; o[i][2] *= scale[1]; o[i][3] *= scale[1]; }
    }
    // A of m16n8k16 (rows g / g + 8, keys 2qd.. and 8 + 2qd..) straight from the score fragments
    const uint32_t pa[4] = {pack_t<F16>(p[0][0], p[0][1]), pack_t<F16>(p[0][2], p[0][3]), pack_t<F16>(p[1][0], p[1][1]), pack_t<F16>(p[1][2], p[1][3])};
    const int mi = lane >> 3;
    if constexpr (REB) mbar_wait(full + rbs, ((2 * jr + 1) / NST) & 1);
#pragma unroll
    for (int n2 = 0; n2 < D / 16; ++n2) {
      uint32_t bv[4];
      ldsm_x4_t(bv, sV + ((mi & 1) * 8 + (lane & 7)) * LDR + n2 * 16 + (mi >> 1) * 8);
      mma_t<F16>(o[2 * n2], pa, bv[0], bv[1]);
      mma_t<F16>(o[2 * n2 + 1], pa, bv[2], bv[3]);
      if constexpr (REB) {
        if (n2 < NT / 2) rebuild_task<G, F16>(smem, rbs, t + (NT / 2 + n2) * nct, nr0, hg, kvd);
      }
    }
    if constexpr (REB) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + rbs);
    }
  };

  using Reb = std::integral_constant<bool, true>;
  using NoReb = std::integral_constant<bool, false>;
  if (ntiles > 0) rebuild_tile(0);
  bar_sync(BAR_CONS, nct);
  const bool rebuild_first = warp & 1;
  for (int it = 0; it < ntiles; ++it) {
    const bool more = it + 1 < ntiles;
    if constexpr (NT > 0) {
      if (more) step(it, Reb{});
      else step(it, NoReb{});
    } else {
      if (rebuild_first && more) rebuild_tile(it + 1);
      step(it, NoReb{});
      if (!rebuild_first && more) rebuild_tile(it + 1);
    }
    bar_sync(BAR_CONS, nct);   // tile it + 1 complete, buffer it % 2 free
  }
  // write back: rows r0 (o[.][0..1]) and r1 (o[.][2..3]), columns 8 jt + 2 qd
  const size_t base = (((size_t)req * HKV + head) * a.NSPLIT + s) * RPH;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int r = e ? r1 : r0, tk = e ? tk1 : tk0;
    if (tk >= qlen) continue;
    if (a.NSPLIT == 1) {
      const float inv = l_i[e] > 0.f ? 1.f / l_i[e] : 0.f;
      __nv_bfloat16* op = a.out + (size_t)(q0 + tk) * a.out_rs + (size_t)(head * GQ + (r & 3)) * D;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt)
        *reinterpret_cast<uint32_t*>(op + jt * 8 + 2 * qd) = pack_bf16(o[jt][2 * e] * inv, o[jt][2 * e + 1] * inv);
    } else {
      float* pp = a.po + (base + r) * D;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) *reinterpret_cast<float2*>(pp + jt * 8 + 2 * qd) = make_float2(o[jt][2 * e], o[jt][2 * e + 1]);
      if (qd == 0) { a.pm[base + r] = m_i[e]; a.pl[base + r] = l_i[e]; }
    }
  }
}

// ---- Long-context / small-T variant (T <= 8): G8 = 4 kv heads per CTA, so a request's factor rows are streamed by 3
// CTAs instead of 6 (L2 traffic, the bound of the 2-head kernel once its compute is overlapped); 8-key tiles, one
// 8-token stage each (P V as m16n8k8), with only the CTA's heads' C / D in the stages, which leaves room for 3 stages
// next to the double-buffered K / V tiles. The rebuild of tile j + 1 (task = one key, plane and 8 columns for the 4
// heads: 256 per tile) is interleaved with the Q K^T of tile j. Per K / V element, the math and roundings of
// rebuild_task (fp32 sums rounded once for bf16 planes, packed fp16 for fp16 planes).
constexpr int G8 = 4, BN8 = SB, NCOEF8 = 2 * G8 * R;                     // C | D of the CTA's heads, per token and plane
constexpr int STAGE8_B = 2 * NTOK * R * D * 2, STAGE8 = STAGE8_B + 2 * SB * NCOEF8 * 2;
constexpr int KV8 = 2 * BN8 * LDR;                                         // one head's K and V 8-key tile (bf16 elements)
constexpr int LC_NSLOT = 2;   // K / V tile slots of the long-context kernel (double buffer)
__host__ __device__ inline int smem8_bytes(int NST) { return NST * STAGE8 + LC_NSLOT * G8 * KV8 * 2 + 2 * NST * 8; }

template <bool F16>
__device__ __forceinline__ void mma1688_t(float* c, const uint32_t* a, uint32_t b) {
  if constexpr (F16)
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
  else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
}

// 16-bit element v of a 16-value coefficient block held as two uint4 (compile-time v after unrolling)
__device__ __forceinline__ uint32_t coef16(const uint4* q, int v) {
  const uint4 c = q[v >> 3];
  const int w = (v & 7) >> 1;
  const uint32_t x = w == 0 ? c.x : w == 1 ? c.y : w == 2 ? c.z : c.w;
  return (v & 1) ? (x >> 16) : (x & 0xffffu);
}

// rebuild task i of an 8-key tile from stage st: key i / 32, plane (i / 16) % 2, columns 8 (i % 16) .., the 4 heads
template <bool F16>
__device__ __forceinline__ void rebuild8(const char* __restrict__ smem, int st, int i, int n0, __nv_bfloat16* kv) {
  const int c = (i % 16) * 8, plane = (i / 16) % 2, k = i / 32;
  const char* sp = smem + st * STAGE8;
  const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sp) + (size_t)plane * NTOK * R * D;
  const uint4* co = reinterpret_cast<const uint4*>(sp + STAGE8_B) + (size_t)(plane * SB + k) * (NCOEF8 * 2 / 16);
  const uint4 cq[2] = {co[0], co[1]}, dq[2] = {co[2], co[3]};   // C[h][r] and D[h][r], element h * R + r
  const bool has_prev = n0 + k > 0;
  if constexpr (F16) {
    __half2 acc[G8][4];
#pragma unroll
    for (int h = 0; h < G8; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[h][e] = __float2half2_rn(0.f);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint4 ub = *reinterpret_cast<const uint4*>(sB + ((size_t)(k + 1) * R + r) * D + c);
      const uint4 up = *reinterpret_cast<const uint4*>(sB + ((size_t)k * R + r) * D + c);
      const __half2* bw = reinterpret_cast<const __half2*>(&ub);
      const __half2* pw = reinterpret_cast<const __half2*>(&up);
      __half2 cr[G8], dr[G8];
#pragma unroll
      for (int h = 0; h < G8; ++h) {
        const uint32_t cb = coef16(cq, h * R + r), db = has_prev ? coef16(dq, h * R + r) : 0u;
        cr[h] = __halves2half2(__ushort_as_half((unsigned short)cb), __ushort_as_half((unsigned short)cb));
        dr[h] = __halves2half2(__ushort_as_half((unsigned short)db), __ushort_as_half((unsigned short)db));
      }
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2)
#pragma unroll
        for (int h = 0; h < G8; ++h) acc[h][e2] = __hfma2(dr[h], pw[e2], __hfma2(cr[h], bw[e2], acc[h][e2]));
    }
#pragma unroll
    for (int h = 0; h < G8; ++h)
      *reinterpret_cast<uint4*>(kv + ((size_t)(h * 2 + plane) * BN8 + k) * LDR + c) = *reinterpret_cast<const uint4*>(acc[h]);
  } else {
    float acc[G8][8];
#pragma unroll
    for (int h = 0; h < G8; ++h)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[h][e] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint4 ub = *reinterpret_cast<const uint4*>(sB + ((size_t)(k + 1) * R + r) * D + c);
      const uint4 up = *reinterpret_cast<const uint4*>(sB + ((size_t)k * R + r) * D + c);
      const uint32_t bw[4] = {ub.x, ub.y, ub.z, ub.w}, pw[4] = {up.x, up.y, up.z, up.w};
      float cr[G8], dr[G8];
#pragma unroll
      for (int h = 0; h < G8; ++h) {
        cr[h] = __uint_as_float(coef16(cq, h * R + r) << 16);
        dr[h] = has_prev ? __uint_as_float(coef16(dq, h * R + r) << 16) : 0.f;
      }
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        const float b0 = bf_lo(bw[e2]), b1 = bf_hi(bw[e2]), p0 = bf_lo(pw[e2]), p1 = bf_hi(pw[e2]);
#pragma unroll
        for (int h = 0; h < G8; ++h) {
          acc[h][2 * e2] = fmaf(dr[h], p0, fmaf(cr[h], b0, acc[h][2 * e2]));
          acc[h][2 * e2 + 1] = fmaf(dr[h], p1, fmaf(cr[h], b1, acc[h][2 * e2 + 1]));
        }
      }
    }
#pragma unroll
    for (int h = 0; h < G8; ++h) {
      uint4 pk;
      pk.x = pack_bf16(acc[h][0], acc[h][1]); pk.y = pack_bf16(acc[h][2], acc[h][3]);
      pk.z = pack_bf16(acc[h][4], acc[h][5]); pk.w = pack_bf16(acc[h][6], acc[h][7]);
      *reinterpret_cast<uint4*>(kv + ((size_t)(h * 2 + plane) * BN8 + k) * LDR + c) = pk;
    }
  }
}

#ifdef LC_TRACE
// per CTA (consumer warp w lane 0 at [16 w ..], producer warp 0 lane 0 at [16 * 8 ..]): [0] tiles, [1] stage wait,
// [2] Q K^T + rebuild, [3] softmax, [4] P V, [5] tile barrier, [6] total, [7] prologue, [8] epilogue;
// producer: [0] stages, [1] empty wait, [2] total; [15] smid
__device__ long long g_lc_trace[8192 * 16 * 10];
#endif
template <int WPH, bool F16>
__global__ void __maxnreg__(WPH == 1 ? 255 : 168) tpa_verify_lc_kernel(const Args a) {
  constexpr int G = G8, ncw = G * WPH, nct = ncw * 32, RPH = WPH * 16, NTT = 2 * BN8 * (D / 8) / nct;
  extern __shared__ __align__(128) char smem[];
  const int NST = a.NST;
  const int hg = blockIdx.x, s = blockIdx.y, req = blockIdx.z, t = threadIdx.x;
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, qd = lane & 3;
#ifdef LC_TRACE
  long long* trc = g_lc_trace + ((size_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 160 + min(warp, 9) * 16;
  long long tt[16] = {0};
  const long long t_start = clock64();
#define LCT(v) long long v = clock64()
#else
#define LCT(v) do {} while (0)
#endif
  const int q0 = a.qsl[req], qlen = a.qsl[req + 1] - q0, seqlen = a.seql[req];
  if (qlen <= 0) return;
  const int ctx0 = seqlen - qlen;
  const int nsp = a.ACT_MAX > 0 ? min(a.NSPLIT, a.ACT_MAX) : a.NSPLIT;
  const int act = a.MIN_TILES > 0 ? max(1, min(nsp, ((seqlen + BN8 - 1) / BN8 + a.MIN_TILES - 1) / a.MIN_TILES)) : nsp;
  const int chunk = ((seqlen + act - 1) / act + BN8 - 1) / BN8 * BN8;
  const int k_lo = s * chunk, k_hi = min(seqlen, k_lo + chunk);
  const int ntiles = k_hi > k_lo ? (k_hi - k_lo + BN8 - 1) / BN8 : 0;
  if (ntiles == 0 && a.NSPLIT > 1) {
    for (int i = t; i < G * RPH; i += blockDim.x) {
      const size_t base = (((size_t)req * HKV + hg * G + i / RPH) * a.NSPLIT + s) * RPH + i % RPH;
      a.pm[base] = -INFINITY; a.pl[base] = 0.f;
    }
    return;
  }
  const int* btr = a.bt + (size_t)req * a.bt_rs;
  __nv_bfloat16* kvbuf = reinterpret_cast<__nv_bfloat16*>(smem + NST * STAGE8);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST * STAGE8 + LC_NSLOT * G * KV8 * 2);
  uint64_t* empty = full + NST;
  if (t == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 32); mbar_init(empty + i, ncw); }
  }
  __syncthreads();

  if (warp >= ncw) {   // ---- producers: stage j = tile j: B' rows of keys k_lo + 8 j - 1 .. + 7, own C / D of the last 8
    const int pw = warp - ncw;
    auto row_of = [&](int j) -> long long {
      const int kp = k_lo + j * SB - 1 + lane;
      const bool vl = lane < NTOK && kp >= 0 && kp < k_hi;
      return vl ? (long long)__ldg(btr + kp / a.BS) * a.bstride + (long long)(kp % a.BS) * ROWP : -1;
    };
    long long row_next = pw < ntiles ? row_of(pw) : -1;
    for (int j = pw; j < ntiles; j += a.NPW) {
      const int st = j % NST;
      const long long rowl = row_next;
      if (j + a.NPW < ntiles) row_next = row_of(j + a.NPW);
#ifdef LC_TRACE
      const long long tw0 = clock64();
#endif
      if (j >= NST) mbar_wait(empty + st, ((j / NST) - 1) & 1);
#ifdef LC_TRACE
      tt[1] += clock64() - tw0; tt[0] += 1;
#endif
      char* sb = smem + st * STAGE8;
      const unsigned vmask = __ballot_sync(0xffffffffu, rowl >= 0);
#pragma unroll
      for (int tok = 0; tok < NTOK; ++tok) {
        const bool valid = (vmask >> tok) & 1u;
        const long long rs = __shfl_sync(0xffffffffu, rowl, tok), row = valid ? rs : 0;
#pragma unroll
        for (int jj = 0; jj < 2 * CB / 32; ++jj) {
          const int c = lane + 32 * jj, pl = c / CB, cc = c % CB;
          cp16z(reinterpret_cast<__nv_bfloat16*>(sb) + ((size_t)(pl * NTOK + tok) * R * D) + cc * 8, (pl ? a.vpl : a.kpl) + row + cc * 8, valid);
        }
        if (tok >= 1 && lane < 8) {   // plane lane / 4; chunks C 0-1, D 0-1 of heads hg * 4 ..
          const int pl = lane >> 2, ch = lane & 3;
          const int src = (ch < 2 ? OFF_C : OFF_C + HKV * R) + hg * G * R + (ch & 1) * 8;
          cp16z(reinterpret_cast<__nv_bfloat16*>(sb + STAGE8_B) + (size_t)(pl * SB + tok - 1) * NCOEF8 + ch * 8,
                (pl ? a.vpl : a.kpl) + row + src, valid);
        }
      }
      mbar_cp_arrive(full + st);
    }
#ifdef LC_TRACE
    if (lane == 0) { trc[0] = tt[0]; trc[1] = tt[1]; trc[2] = clock64() - t_start; }
#endif
    return;
  }

  const int gi = warp / WPH, rb = warp % WPH, head = hg * G + gi;
  const int r0 = rb * 16 + g, r1 = r0 + 8;
  const int tk0 = r0 >> 2, tk1 = r1 >> 2;
  const bool v0 = tk0 < qlen, v1 = tk1 < qlen;
  const int lim0 = v0 ? ctx0 + tk0 : -1, lim1 = v1 ? ctx0 + tk1 : -1;
  uint32_t qa[8][4];
  {
    const __nv_bfloat16* q0p = a.q + (size_t)(q0 + min(tk0, qlen - 1)) * a.q_rs + (size_t)(head * GQ + (r0 & 3)) * D;
    const __nv_bfloat16* q1p = a.q + (size_t)(q0 + min(tk1, qlen - 1)) * a.q_rs + (size_t)(head * GQ + (r1 & 3)) * D;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c = ks * 16 + 2 * qd;
      qa[ks][0] = v0 ? *reinterpret_cast<const uint32_t*>(q0p + c) : 0u;
      qa[ks][1] = v1 ? *reinterpret_cast<const uint32_t*>(q1p + c) : 0u;
      qa[ks][2] = v0 ? *reinterpret_cast<const uint32_t*>(q0p + c + 8) : 0u;
      qa[ks][3] = v1 ? *reinterpret_cast<const uint32_t*>(q1p + c + 8) : 0u;
      if constexpr (F16) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qa[ks][i] = bf16x2_to_f16x2(qa[ks][i]);
      }
    }
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
  float m_i[2] = {-INFINITY, -INFINITY}, l_i[2] = {0.f, 0.f};
  const float cap = a.softcap;
  const float c_z = cap > 0.f ? 2.f * 1.4426950408889634f * a.sm_scale / cap : 1.4426950408889634f * a.sm_scale;
  const float c_u = cap * 1.4426950408889634f;

  // Q K^T of tile j (K / V slot j % LC_NSLOT) into sc; with reb, the rebuild of tile j + 1 (stage (j + 1) % NST, slot
  // (j + 1) % LC_NSLOT) interleaved: its FMA work fills the MMA latencies
  auto qk = [&](int j, float (&sc)[4], auto reb) {
    constexpr bool REB = decltype(reb)::value;
    const __nv_bfloat16* sK = kvbuf + (size_t)(j % LC_NSLOT) * G * KV8 + (size_t)(gi * 2) * BN8 * LDR;
    const int jr = j + 1, sr = jr % NST, nr0 = k_lo + jr * BN8;
    __nv_bfloat16* kvd = kvbuf + (size_t)(jr % LC_NSLOT) * G * KV8;
    if constexpr (REB) mbar_wait(full + sr, (jr / NST) & 1);
    float sc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 4; ++k) sc[k] = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
      uint32_t bk[4];
      ldsm_x4(bk, sK + (lane & 7) * LDR + k2 * 32 + (lane >> 3) * 8);
      mma_t<F16>(sc, qa[2 * k2], bk[0], bk[1]);
      mma_t<F16>(sc2, qa[2 * k2 + 1], bk[2], bk[3]);
      if constexpr (REB) {
        if (k2 < NTT) rebuild8<F16>(smem, sr, t + k2 * nct, nr0, kvd);
      }
    }
    if constexpr (REB) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + sr);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) sc[k] += sc2[k];
  };
  // softmax and P V of tile j from its scores. Lazy running max: the row offset m_i only moves when a score exceeds it
  // by more than LAZY_TH (p <= e^8: well inside fp16 / fp32), detected with one warp vote; row sums stay per lane
  // (quad-reduced at the end). Same result as the exact running max up to roundings.
  auto attend = [&](int j, float (&sc)[4]) {
    const int n0 = k_lo + j * BN8;
    const __nv_bfloat16* sV = kvbuf + (size_t)(j % LC_NSLOT) * G * KV8 + (size_t)(gi * 2 + 1) * BN8 * LDR;
    // scores in log2 units: u = cap log2(e) tanh(s scale / cap) = c_u - 2 c_u / (1 + 2^(s c_z)) (no |x| / copysign:
    // the form holds for both signs), p = 2^(u - m)
    constexpr float LAZY_TH = 8.f * 1.4426950408889634f;
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int key = n0 + 2 * qd + (k & 1), e = k >> 1;
      float u;
      if (cap > 0.f) {
        const float r = rcp_approx(1.f + ex2(sc[k] * c_z));
        u = fmaf(-2.f * c_u, r, c_u);
      } else {
        u = sc[k] * c_z;
      }
      const bool ok = key < k_hi && key <= (e ? lim1 : lim0);
      u = ok ? u : -INFINITY;
      sc[k] = u;
      mx[e] = fmaxf(mx[e], u);
    }
    const bool up = sc[0] > m_i[0] + LAZY_TH || sc[1] > m_i[0] + LAZY_TH || sc[2] > m_i[1] + LAZY_TH || sc[3] > m_i[1] + LAZY_TH;
    if (__any_sync(0xffffffffu, up)) {
      float scale[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 1));
        mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 2));
        const float mn = fmaxf(m_i[e], mx[e]);
        scale[e] = mn == -INFINITY ? 1.f : ex2(m_i[e] - mn);
        m_i[e] = mn;
        l_i[e] *= scale[e];
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) { o[i][0] *= scale[0]; o[i][1] *= scale[0]; o[i][2] *= scale[1]; o[i][3] *= scale[1]; }
    }
    const float ms0 = m_i[0] == -INFINITY ? 0.f : m_i[0], ms1 = m_i[1] == -INFINITY ? 0.f : m_i[1];
    float p[4];
    p[0] = ex2(sc[0] - ms0); p[1] = ex2(sc[1] - ms0);
    p[2] = ex2(sc[2] - ms1); p[3] = ex2(sc[3] - ms1);
    l_i[0] += p[0] + p[1];
    l_i[1] += p[2] + p[3];
    // A of m16n8k8 (rows g / g + 8, keys 2 qd ..) straight from the score fragment
    const uint32_t pa[2] = {pack_t<F16>(p[0], p[1]), pack_t<F16>(p[2], p[3])};
#pragma unroll
    for (int n4 = 0; n4 < D / 32; ++n4) {
      uint32_t bv[4];   // four 8 x 8 (key x dim) blocks: dims 32 n4 + 8 i ..
      ldsm_x4_t(bv, sV + (lane & 7) * LDR + n4 * 32 + (lane >> 3) * 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) mma1688_t<F16>(o[4 * n4 + i], pa, bv[i]);
    }
  };

  using Reb = std::integral_constant<bool, true>;
  using NoReb = std::integral_constant<bool, false>;
  if (ntiles > 0) {   // tile 0 from stage 0
    mbar_wait(full, 0);
#pragma unroll
    for (int m = 0; m < NTT; ++m) rebuild8<F16>(smem, 0, t + m * nct, k_lo, kvbuf);
    __syncwarp();
    if (lane == 0) mbar_arrive(empty);
  }
  bar_sync(BAR_CONS, nct);
#ifdef LC_TRACE
  if (lane == 0) { tt[0] = ntiles; tt[7] = clock64() - t_start; }
#endif
  for (int it = 0; it < ntiles; ++it) {
    float sc[4];
    if (it + 1 < ntiles) qk(it, sc, Reb{});
    else qk(it, sc, NoReb{});
    attend(it, sc);
    LCT(b0);
    bar_sync(BAR_CONS, nct);
#ifdef LC_TRACE
    if (lane == 0) tt[5] += clock64() - b0;
#endif
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    l_i[e] += __shfl_xor_sync(0xffffffffu, l_i[e], 1);
    l_i[e] += __shfl_xor_sync(0xffffffffu, l_i[e], 2);
  }
#ifdef LC_TRACE
  const long long te0 = clock64();
#endif
  const size_t base = (((size_t)req * HKV + head) * a.NSPLIT + s) * RPH;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int r = e ? r1 : r0, tk = e ? tk1 : tk0;
    if (tk >= qlen) continue;
    if (a.NSPLIT == 1) {
      const float inv = l_i[e] > 0.f ? 1.f / l_i[e] : 0.f;
      __nv_bfloat16* op = a.out + (size_t)(q0 + tk) * a.out_rs + (size_t)(head * GQ + (r & 3)) * D;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt)
        *reinterpret_cast<uint32_t*>(op + jt * 8 + 2 * qd) = pack_bf16(o[jt][2 * e] * inv, o[jt][2 * e + 1] * inv);
    } else {
      float* pp = a.po + (base + r) * D;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) *reinterpret_cast<float2*>(pp + jt * 8 + 2 * qd) = make_float2(o[jt][2 * e], o[jt][2 * e + 1]);
      if (qd == 0) { a.pm[base + r] = m_i[e] == -INFINITY ? -INFINITY : m_i[e] * 0.6931471805599453f; a.pl[base + r] = l_i[e]; }
    }
  }
#ifdef LC_TRACE
  if (lane == 0) {
    tt[8] = clock64() - te0; tt[6] = clock64() - t_start;
    for (int i = 0; i < 9; ++i) trc[i] = tt[i];
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    trc[15] = smid;
  }
#endif
}
}  // namespace

static int max_smem() {
  int dev = 0, maxs = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&maxs, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  return maxs;
}

// (heads per CTA, stages): the most heads (<= 12 warps with the producers) whose double-buffered K / V tiles fit next to
// >= 3 stages, then as many stages (<= 6) as fit.
static std::pair<int, int> config(int64_t T) {
  const int RPH = (int)((4 * T + 15) / 16 * 16), maxs = max_smem();
  int G = 1;
  for (int g : {1, 2, 3, 4, 6})
    if (g * (RPH / 16) + 1 <= 12 && smem_bytes(g, 3) <= maxs) G = g;
  int NST = 3;
  while (NST < 6 && smem_bytes(G, NST + 1) <= maxs) ++NST;
  return {G, NST};
}

int64_t verify_heads_per_cta(int64_t T) { return config(T).first; }

// launch(kernel) for G heads and W consumer warps: the interleaved kernel (NT = 512 / 32 W tasks per thread) when W in
// {2, 4, 8}, else the generic one
template <bool F16, class F> static void with_kernel(int G, int W, F&& launch) {
  const int NT = (W == 2 || W == 4 || W == 8) ? 16 / W : 0;
  switch (G * 100 + NT) {
    case 108: launch(tpa_verify_kernel<1, 8, F16>); break;
    case 104: launch(tpa_verify_kernel<1, 4, F16>); break;
    case 208: launch(tpa_verify_kernel<2, 8, F16>); break;
    case 204: launch(tpa_verify_kernel<2, 4, F16>); break;
    case 202: launch(tpa_verify_kernel<2, 2, F16>); break;
    case 404: launch(tpa_verify_kernel<4, 4, F16>); break;
    case 402: launch(tpa_verify_kernel<4, 2, F16>); break;
    case 100: launch(tpa_verify_kernel<1, 0, F16>); break;
    case 200: launch(tpa_verify_kernel<2, 0, F16>); break;
    case 300: launch(tpa_verify_kernel<3, 0, F16>); break;
    case 400: launch(tpa_verify_kernel<4, 0, F16>); break;
    default: launch(tpa_verify_kernel<6, 0, F16>); break;
  }
}

void tpa_factor_verify(torch::Tensor q, torch::Tensor kplane, torch::Tensor vplane, torch::Tensor block_table,
                       torch::Tensor seq_lens, torch::Tensor qsl, torch::Tensor out, torch::Tensor po, torch::Tensor pm,
                       torch::Tensor pl, int64_t T, int64_t nsplit, double sm_scale, double softcap, int64_t block_size,
                       int64_t min_tiles, int64_t act_max) {
  const int nd = qsl.size(0) - 1;
  TORCH_CHECK(T >= 1 && T <= 16, "Olala TPA verify: 1 <= T <= 16");
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.stride(1) == 1 && q.size(1) == HQ * D && out.stride(1) == 1, "q / out: (N, 48 * 128) bf16 rows");
  TORCH_CHECK(kplane.stride(1) == ROWP && kplane.stride(2) == 1 && vplane.stride(0) == kplane.stride(0), "factor planes: (blocks, BS, 608)");
  const bool f16 = kplane.dtype() == torch::kHalf;
  TORCH_CHECK((f16 || kplane.dtype() == torch::kBFloat16) && vplane.dtype() == kplane.dtype(), "factor planes: bf16 or fp16");
  TORCH_CHECK((kplane.stride(0) * 2) % 16 == 0 && (q.stride(0) * 2) % 16 == 0, "16-byte aligned rows");
  TORCH_CHECK(block_table.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32 && qsl.dtype() == torch::kInt32);
  if (nd == 0) return;
  const auto [G, NST] = config(T);
  Args a{};
  a.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()); a.q_rs = q.stride(0);
  a.kpl = reinterpret_cast<const __nv_bfloat16*>(kplane.data_ptr()); a.vpl = reinterpret_cast<const __nv_bfloat16*>(vplane.data_ptr());
  a.bstride = kplane.stride(0); a.BS = (int)block_size;
  a.bt = block_table.data_ptr<int>(); a.bt_rs = block_table.stride(0); a.seql = seq_lens.data_ptr<int>(); a.qsl = qsl.data_ptr<int>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); a.out_rs = out.stride(0);
  a.po = po.data_ptr<float>(); a.pm = pm.data_ptr<float>(); a.pl = pl.data_ptr<float>();
  a.sm_scale = (float)sm_scale; a.softcap = (float)softcap;
  a.RPH = (int)((4 * T + 15) / 16 * 16); a.NSPLIT = (int)nsplit; a.NST = NST; a.MIN_TILES = (int)min_tiles;
  a.ACT_MAX = (int)act_max;
  const int W = G * (a.RPH / 16);
  // two producer warps (one cp.async stream does not keep up with the consumers) when the CTA stays within 12 warps
  a.NPW = W + 2 <= 12 ? 2 : 1;
  const int threads = (W + a.NPW) * 32, smem = smem_bytes(G, NST);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(HKV / G, (unsigned)nsplit, nd);
  auto launch = [&](auto kernel) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kernel<<<grid, threads, smem, stream>>>(a);
  };
  if (f16) with_kernel<true>(G, W, launch);
  else with_kernel<false>(G, W, launch);
}

// long-context / small-T kernel (T <= 8): 4 kv heads per CTA (grid HKV / 4 x splits x requests)
int64_t verify_lc_heads_per_cta() { return G8; }

void tpa_factor_verify_lc(torch::Tensor q, torch::Tensor kplane, torch::Tensor vplane, torch::Tensor block_table,
                          torch::Tensor seq_lens, torch::Tensor qsl, torch::Tensor out, torch::Tensor po, torch::Tensor pm,
                          torch::Tensor pl, int64_t T, int64_t nsplit, double sm_scale, double softcap, int64_t block_size,
                          int64_t min_tiles, int64_t act_max) {
  const int nd = qsl.size(0) - 1;
  TORCH_CHECK(T >= 1 && T <= 8, "Olala TPA verify (long-context kernel): 1 <= T <= 8");
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.stride(1) == 1 && q.size(1) == HQ * D && out.stride(1) == 1, "q / out: (N, 48 * 128) bf16 rows");
  TORCH_CHECK(kplane.stride(1) == ROWP && kplane.stride(2) == 1 && vplane.stride(0) == kplane.stride(0), "factor planes: (blocks, BS, 608)");
  const bool f16 = kplane.dtype() == torch::kHalf;
  TORCH_CHECK((f16 || kplane.dtype() == torch::kBFloat16) && vplane.dtype() == kplane.dtype(), "factor planes: bf16 or fp16");
  TORCH_CHECK((kplane.stride(0) * 2) % 16 == 0 && (q.stride(0) * 2) % 16 == 0, "16-byte aligned rows");
  TORCH_CHECK(block_table.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32 && qsl.dtype() == torch::kInt32);
  if (nd == 0) return;
  Args a{};
  a.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()); a.q_rs = q.stride(0);
  a.kpl = reinterpret_cast<const __nv_bfloat16*>(kplane.data_ptr()); a.vpl = reinterpret_cast<const __nv_bfloat16*>(vplane.data_ptr());
  a.bstride = kplane.stride(0); a.BS = (int)block_size;
  a.bt = block_table.data_ptr<int>(); a.bt_rs = block_table.stride(0); a.seql = seq_lens.data_ptr<int>(); a.qsl = qsl.data_ptr<int>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); a.out_rs = out.stride(0);
  a.po = po.data_ptr<float>(); a.pm = pm.data_ptr<float>(); a.pl = pl.data_ptr<float>();
  a.sm_scale = (float)sm_scale; a.softcap = (float)softcap;
  a.RPH = (int)((4 * T + 15) / 16 * 16); a.NSPLIT = (int)nsplit; a.MIN_TILES = (int)min_tiles; a.NPW = 2;
  a.ACT_MAX = (int)act_max;
  const int maxs = max_smem();
  int NST = 2;
  while (NST < 6 && smem8_bytes(NST + 1) <= maxs) ++NST;
  TORCH_CHECK(smem8_bytes(NST) <= maxs, "Olala TPA verify (long-context kernel): not enough shared memory");
  a.NST = NST;
  const int WPH = a.RPH / 16, threads = (G8 * WPH + a.NPW) * 32, smem = smem8_bytes(NST);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(HKV / G8, (unsigned)nsplit, nd);
  auto launch = [&](auto kernel) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kernel<<<grid, threads, smem, stream>>>(a);
  };
  if (WPH == 1) { if (f16) launch(tpa_verify_lc_kernel<1, true>); else launch(tpa_verify_lc_kernel<1, false>); }
  else { if (f16) launch(tpa_verify_lc_kernel<2, true>); else launch(tpa_verify_lc_kernel<2, false>); }
}

#ifdef LC_TRACE
torch::Tensor lc_trace(int64_t n) {
  auto out = torch::empty({n * 160}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(out.data_ptr(), g_lc_trace, n * 160 * sizeof(long long));
  return out;
}
#endif
// (regs, local bytes) of the long-context kernels <WPH = 1, 2> x <bf16, fp16> and of the T = 16 recon kernel (fp16)
std::vector<int64_t> verify_attrs() {
  std::vector<int64_t> out;
  auto one = [&](auto kernel) {
    cudaFuncAttributes fa{};
    cudaFuncGetAttributes(&fa, kernel);
    out.push_back(fa.numRegs); out.push_back((int64_t)fa.localSizeBytes);
  };
  one(tpa_verify_lc_kernel<1, false>); one(tpa_verify_lc_kernel<1, true>);
  one(tpa_verify_lc_kernel<2, false>); one(tpa_verify_lc_kernel<2, true>);
  one(tpa_verify_kernel<2, 2, true>);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attrs", &verify_attrs);
#ifdef LC_TRACE
  m.def("lc_trace", &lc_trace);
#endif
  m.def("verify", &tpa_factor_verify);
  m.def("heads_per_cta", &verify_heads_per_cta);
  m.def("verify_lc", &tpa_factor_verify_lc);
  m.def("lc_heads_per_cta", &verify_lc_heads_per_cta);
}
