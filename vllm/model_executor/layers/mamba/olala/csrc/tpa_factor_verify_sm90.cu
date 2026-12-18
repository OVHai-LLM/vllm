// Olala Differential-TPA speculative verify attention over the TPA-factorized paged KV cache (sm_90a, wgmma + TMA):
// the multi-token generalization of tpa_factor_decode.cu, with the launch contract and partial layout of
// tpa_factor_verify_fp_sm80.cu (built JIT by tpa_factor_spec.py).
//
// A verify step has VT query tokens per request (the last sampled token + the drafts); token t attends to keys
// 0 .. seq_len - VT + t. One CTA per (token group of TT tokens, KV split, request), token groups fastest so the CTAs
// reading the same KV tiles run together (L2). The decode kernel's producer warp (13-token TMA tiles + the previous
// token's B rows, 128B swizzle, mbarrier ring) feeds NWG consumer warpgroups whose 64-row wgmma tiles hold 48 query
// heads x TT tokens, packed: consumer warp w owns token w / 3, heads 16 (w % 3) .. +16 (TT = 4: three warpgroups, no
// padded rows; TT = 1 is the decode kernel's single warpgroup with 16 padded rows). The causal limit is per row (warp
// uniform), applied to the scores. Per warpgroup the math is the decode kernel's: qB = Q Bk^T (wgmma m64n56k16, Q in
// registers), the rank-4 C / D score assembly, online softmax, acc += W Bv with W = p C + p_next D (m64n64k16), so a
// verify row equals the decode of that token up to fp32 rounding (split / tile boundaries).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace {
constexpr int HQ = 48, HKV = 12, GQ = HQ / HKV, R = 4, D = 128;
constexpr int T = 13, NTOK = T + 1;                     // 13-token tiles + the previous token (tokidx 0 = t0-1)
constexpr int NT8 = 7, KS = 4;
constexpr int ROWP = 608, OFF_C = 512, NCOEF = 96;
constexpr int HALF_BYTES = 16 * R * 128;                // 16 token slots x 4 rows x 128B (rows 56..63 stay zero)
constexpr unsigned TILE_TX = 2u * (NTOK * 2 * 512 + T * NCOEF * 2);

template <int NBUF>
struct __align__(1024) Smem {
  char bk[NBUF][2][HALF_BYTES];   // [buf][k half] K-major SW128: row n = tok*4 + r holds k = half*64 .. +63
  char bv[NBUF][2][HALF_BYTES];   // [buf][n half] MN-major SW128: row k = tok*4 + r holds d = half*64 .. +63
  __nv_bfloat16 ck[NBUF][T * NCOEF + 96];   // tokens 1..13: [tok-1][Ck 48 | Dk 48]
  __nv_bfloat16 cv[NBUF][T * NCOEF + 96];
  unsigned long long full[NBUF];
  unsigned long long empty[NBUF];
};

__device__ __forceinline__ unsigned smem_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(void* mbar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive_expect_tx(void* mbar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(void* mbar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(mbar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(void* mbar, unsigned parity) {
  unsigned done = 0;
  while (!done) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(smem_u32(mbar)), "r"(parity) : "memory");
  }
}
// generic-proxy shared-memory writes (zero fills) made visible to the async proxy (TMA, wgmma operands)
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void tma4d(void* dst, const CUtensorMap* tmap, int c0, int c1, int c2, int c3, void* mbar) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(tmap)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(smem_u32(mbar)) : "memory");
}
__device__ __forceinline__ void tma3d(void* dst, const CUtensorMap* tmap, int c0, int c1, int c2, void* mbar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(tmap)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(mbar)) : "memory");
}
__device__ __forceinline__ void tma_bulk_g2s(void* dst, const void* src, unsigned bytes, void* mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(mbar)) : "memory");
}
// 32-bit global load; VOL: kept in place (not hoisted out of the tile loop by the compiler)
template <bool VOL> __device__ __forceinline__ uint32_t ldg_u32(const __nv_bfloat16* p) {
  if constexpr (VOL) {
    uint32_t v;
    asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
  } else {
    return *reinterpret_cast<const uint32_t*>(p);
  }
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

// ---- wgmma helpers (as in tpa_factor_decode.cu)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFFu) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFFu) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wgmma_n56(float* d, const uint32_t* a, uint64_t bdesc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %32, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %33, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(bdesc));
}
__device__ __forceinline__ void wgmma_n64(float* d, const uint32_t* a, uint64_t bdesc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %37, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(scale_d), "l"(bdesc));
}

struct TmaMaps { CUtensorMap k13, k1, v13, v1, ck13, cv13; };

struct Args {
  const __nv_bfloat16* kpl; const __nv_bfloat16* vpl; long long bstride; int BS;
  const __nv_bfloat16* q; long long q_rs;
  const int* bt; long long bt_rs; const int* seql; const int* qsl;
  __nv_bfloat16* out; long long out_rs;
  float* po; float* pm; float* pl;   // partials (NSPLIT > 1): ((req * HKV + g) * NSPLIT + s) * M + t * GQ + j
  float sm_scale, softcap;
  int NSPLIT, M;
};

// token t -> (slot in block, block id); the block table row is read through L1 (any split length)
__device__ __forceinline__ void locate(const int* __restrict__ btb, int t, int BS, int& slot, int& blk) { blk = __ldg(btb + t / BS); slot = t % BS; }

// The decode kernel's tile load: 13 tokens from t0 + the previous token. Wide tiles (inside the sequence) are 10 TMA
// copies; the first and last tiles go one lane per token, slots of tokens outside [0, seqlen) zero-filled.
template <int NBUF>
__device__ __forceinline__ void producer_issue(Smem<NBUF>& S, int buf, const TmaMaps& M, const __nv_bfloat16* __restrict__ kpl,
                                               const __nv_bfloat16* __restrict__ vpl, long long bstride, const int* __restrict__ btb,
                                               int BS, int seqlen, int t0, int lane) {
  const bool wide = (t0 >= 1) && (t0 + T <= seqlen);
  if (wide) {
    if (lane == 0) mbar_arrive_expect_tx(&S.full[buf], TILE_TX);
    __syncwarp();
    if (lane < 10) {
      int s0, b0, sp, bp; locate(btb, t0, BS, s0, b0); locate(btb, t0 - 1, BS, sp, bp);
      switch (lane) {
        case 0: tma4d(S.bk[buf][0] + 512, &M.k13, 0, 0, s0, b0, &S.full[buf]); break;
        case 1: tma4d(S.bk[buf][1] + 512, &M.k13, 64, 0, s0, b0, &S.full[buf]); break;
        case 2: tma4d(S.bv[buf][0] + 512, &M.v13, 0, 0, s0, b0, &S.full[buf]); break;
        case 3: tma4d(S.bv[buf][1] + 512, &M.v13, 64, 0, s0, b0, &S.full[buf]); break;
        case 4: tma3d(S.ck[buf], &M.ck13, 0, s0, b0, &S.full[buf]); break;
        case 5: tma3d(S.cv[buf], &M.cv13, 0, s0, b0, &S.full[buf]); break;
        case 6: tma4d(S.bk[buf][0], &M.k1, 0, 0, sp, bp, &S.full[buf]); break;
        case 7: tma4d(S.bk[buf][1], &M.k1, 64, 0, sp, bp, &S.full[buf]); break;
        case 8: tma4d(S.bv[buf][0], &M.v1, 0, 0, sp, bp, &S.full[buf]); break;
        case 9: tma4d(S.bv[buf][1], &M.v1, 64, 0, sp, bp, &S.full[buf]); break;
      }
    }
    return;
  }
  const int tok = lane, t = t0 - 1 + tok;
  const bool mine = lane < NTOK, valid = mine && (t >= 0) && (t < seqlen);
  const unsigned nvalid = __popc(__ballot_sync(0xffffffffu, valid));
  const unsigned nvalid_c = __popc(__ballot_sync(0xffffffffu, valid && tok >= 1));
  if (mine && !valid) {
    for (int h = 0; h < 2; ++h) for (int c = 0; c < 32; ++c) {
      *reinterpret_cast<uint4*>(S.bk[buf][h] + tok * 512 + c * 16) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(S.bv[buf][h] + tok * 512 + c * 16) = make_uint4(0, 0, 0, 0);
    }
    if (tok >= 1) {
      __nv_bfloat16* zk = S.ck[buf] + (tok - 1) * NCOEF; __nv_bfloat16* zv = S.cv[buf] + (tok - 1) * NCOEF;
      for (int c = 0; c < NCOEF / 8; ++c) { *reinterpret_cast<uint4*>(zk + c * 8) = make_uint4(0, 0, 0, 0); *reinterpret_cast<uint4*>(zv + c * 8) = make_uint4(0, 0, 0, 0); }
    }
    fence_proxy_async();
  }
  __syncwarp();
  if (lane == 0) mbar_arrive_expect_tx(&S.full[buf], nvalid * 2u * 2 * 512 + nvalid_c * 2u * NCOEF * 2);
  __syncwarp();
  if (mine && valid) {
    int s, bl; locate(btb, t, BS, s, bl);
    tma4d(S.bk[buf][0] + tok * 512, &M.k1, 0, 0, s, bl, &S.full[buf]);
    tma4d(S.bk[buf][1] + tok * 512, &M.k1, 64, 0, s, bl, &S.full[buf]);
    tma4d(S.bv[buf][0] + tok * 512, &M.v1, 0, 0, s, bl, &S.full[buf]);
    tma4d(S.bv[buf][1] + tok * 512, &M.v1, 64, 0, s, bl, &S.full[buf]);
    if (tok >= 1) {
      const size_t grow = (size_t)bl * bstride + (size_t)s * ROWP;
      tma_bulk_g2s(S.ck[buf] + (tok - 1) * NCOEF, kpl + grow + OFF_C, NCOEF * 2, &S.full[buf]);
      tma_bulk_g2s(S.cv[buf] + (tok - 1) * NCOEF, vpl + grow + OFF_C, NCOEF * 2, &S.full[buf]);
    }
  }
}

// The producer is a whole warpgroup (warp NCW works, the other three exit) that hands its registers to the consumer
// warpgroups with setmaxnreg (REGS each): the consumers need ~170-200 registers, more than an even split of the file.
template <int NWG, int TT, int NBUF, int MINB, int REGS, bool QRELOAD>
__global__ void __launch_bounds__(NWG * 128 + 128, MINB)
tpa_verify_sm90_kernel(const __grid_constant__ TmaMaps maps, const Args a) {
  constexpr int NCW = NWG * 4, NTH = NCW * 32 + 128;   // consumer warps; warp NCW = producer
  static_assert(3 * TT <= NCW, "48 heads x TT tokens must fit the warpgroups");
  extern __shared__ __align__(1024) char smem_raw[];
  Smem<NBUF>& S = *reinterpret_cast<Smem<NBUF>*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const float inv_cap = a.softcap > 0.f ? 1.f / a.softcap : 0.f;
  const int tg = blockIdx.x, sp = blockIdx.y, req = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, qd = lane & 3, rl = lane >> 2;
  const int q0 = a.qsl[req], qlen = a.qsl[req + 1] - q0, seqlen = a.seql[req];
  if (qlen <= 0 || tg * TT >= qlen) return;
  const int ctx0 = seqlen - qlen;
  // splits: multiples of the tile, so wide tiles never cross a block (block_size % 13 == 0) nor a split boundary;
  // the CTA stops after the last key its last live token sees
  const int chunk = ((seqlen + a.NSPLIT - 1) / a.NSPLIT + T - 1) / T * T;
  const int start = sp * chunk;
  const int stop = min(min(start + chunk, seqlen), ctx0 + min(tg * TT + TT, qlen));
  const int ntiles = stop > start ? (stop - start + T - 1) / T : 0;
  const int* btb = a.bt + (size_t)req * a.bt_rs;
  // this warp: token tt of the group, query heads hb .. hb + 15 (rows rl and rl + 8 of its 16-row wgmma slice)
  const int tt = warp / 3, t = tg * TT + tt, hb = (warp % 3) * 16;
  const int row0 = hb + rl, row1 = row0 + 8;
  const int g0 = row0 / GQ, g1 = row1 / GQ;
  const bool tv = warp < NCW && tt < TT && t < qlen;
  const int lim = tv ? ctx0 + t : -1;   // last key this row may see (padding rows: none)

  // rows 56..63 of every B tile stay zero (never written by TMA)
  for (int i = tid; i < NBUF * 2 * 2 * (1024 / 16); i += NTH) {
    const int buf = i / (2 * 2 * 64), rem = i % (2 * 2 * 64), pl = rem / 128, h = (rem / 64) % 2, c = rem % 64;
    char* base = pl == 0 ? S.bk[buf][h] : S.bv[buf][h];
    *reinterpret_cast<uint4*>(base + 7168 + c * 16) = make_uint4(0, 0, 0, 0);
  }
  fence_proxy_async();
  if (tid == 0) {
    for (int i = 0; i < NBUF; ++i) { mbar_init(&S.full[i], 1); mbar_init(&S.empty[i], NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (warp == NCW) {
      for (int it = 0; it < ntiles; ++it) {
        const int buf = it % NBUF;
        if (it >= NBUF) mbar_wait(&S.empty[buf], ((it / NBUF) + 1) & 1);
        producer_issue<NBUF>(S, buf, maps, a.kpl, a.vpl, a.bstride, btb, a.BS, seqlen, start + it * T, lane);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(REGS) : "memory");
  // Q fragments (wgmma A operand from registers: same per-warp layout as mma.sync), padding rows zero. With QRELOAD
  // (160-register warpgroups) they are re-read (L1) before each tile instead of living through the softmax.
  const __nv_bfloat16* qb = a.q + (size_t)(q0 + (tv ? t : 0)) * a.q_rs;
  uint32_t qa[D / 16][4];
  auto load_q = [&]() {
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      const int col = ks * 16 + 2 * qd;
      qa[ks][0] = tv ? ldg_u32<QRELOAD>(qb + row0 * D + col) : 0u;
      qa[ks][1] = tv ? ldg_u32<QRELOAD>(qb + row1 * D + col) : 0u;
      qa[ks][2] = tv ? ldg_u32<QRELOAD>(qb + row0 * D + col + 8) : 0u;
      qa[ks][3] = tv ? ldg_u32<QRELOAD>(qb + row1 * D + col + 8) : 0u;
    }
  };
  if (!QRELOAD) load_q();
  float acc[D / 8 * 4];
#pragma unroll
  for (int i = 0; i < D / 8 * 4; ++i) acc[i] = 0.f;
  float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.f, l1 = 0.f;

  for (int it = 0; it < ntiles; ++it) {
    const int buf = it % NBUF, t0 = start + it * T;
    if (QRELOAD) load_q();
    mbar_wait(&S.full[buf], (it / NBUF) & 1);
    const __nv_bfloat16* CfK = S.ck[buf] - NCOEF;   // token tok -> CfK + tok*NCOEF for tok >= 1
    const __nv_bfloat16* CfV = S.cv[buf] - NCOEF;

    // ---- qB = Q Bk^T (64 x 56) per warpgroup
    float qB[NT8 * 4];
#pragma unroll
    for (int i = 0; i < NT8 * 4; ++i) qB[i] = 0.f;
    wg_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t base = smem_u32(S.bk[buf][h]);
#pragma unroll
      for (int s = 0; s < 4; ++s) wgmma_n56(qB, qa[h * 4 + s], make_desc(base + s * 32, 16, 1024), (h | s) != 0);
    }
    wg_commit();
    wg_wait<0>();

    // ---- scores: this thread holds cols {2qd, 2qd+1} of each n8 tile: tokidx k = 2nt + (qd>>1), ranks 2(qd&1)+{0,1}
    float sc0[NT8], sc1[NT8], ad0[NT8], ad1[NT8];
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt) {
      const int k = 2 * nt + (qd >> 1), rp = 2 * (qd & 1);
      float ac0 = 0.f, ac1 = 0.f, d0 = 0.f, d1 = 0.f;
      if (k >= 1 && k <= T) {
        const __nv_bfloat16* Ck = CfK + k * NCOEF;
        float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ck + g0 * R + rp));
        float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Ck + g1 * R + rp));
        ac0 = c0.x * qB[nt * 4 + 0] + c0.y * qB[nt * 4 + 1];
        ac1 = c1.x * qB[nt * 4 + 2] + c1.y * qB[nt * 4 + 3];
      }
      if (k <= T - 1) {
        const __nv_bfloat16* Dk = CfK + (k + 1) * NCOEF + 48;
        float2 e0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Dk + g0 * R + rp));
        float2 e1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Dk + g1 * R + rp));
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
    // keys past the row's causal limit (also past the split, the sequence and the zero-filled slots) are masked
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt) {
      const int k = 2 * nt + (qd >> 1), tk = k - 1;
      const bool ok = (k >= 1) && (k <= T) && (t0 + tk <= lim);
      float s0 = sc0[nt] * a.sm_scale, s1 = sc1[nt] * a.sm_scale;
      if (a.softcap > 0.f) { s0 = a.softcap * tanhf(s0 * inv_cap); s1 = a.softcap * tanhf(s1 * inv_cap); }
      sc0[nt] = ok ? s0 : -CUDART_INF_F;
      sc1[nt] = ok ? s1 : -CUDART_INF_F;
    }
    // ---- online softmax per row (4 lanes share a row)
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

    // ---- W (A operand, 64 x 64): W[row][n] = p[row][tokidx-1] Cv[tokidx-1] + p[row][tokidx] Dv[tokidx], n = tokidx*4 + r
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
            float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Cv + g0 * R + rp));
            float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Cv + g1 * R + rp));
            v0.x += pa0 * c0.x; v0.y += pa0 * c0.y; v1.x += pa1 * c1.x; v1.y += pa1 * c1.y;
          }
          if (tokidx <= T - 1) {
            const __nv_bfloat16* Dv = CfV + (tokidx + 1) * NCOEF + 48;
            float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Dv + g0 * R + rp));
            float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Dv + g1 * R + rp));
            v0.x += pb0 * d0.x; v0.y += pb0 * d0.y; v1.x += pb1 * d1.x; v1.y += pb1 * d1.y;
          }
        }
        w[4 * hi + 0] = v0.x; w[4 * hi + 1] = v0.y; w[4 * hi + 2] = v1.x; w[4 * hi + 3] = v1.y;
      }
      aW[ks][0] = pack_bf16(w[0], w[1]); aW[ks][1] = pack_bf16(w[2], w[3]); aW[ks][2] = pack_bf16(w[4], w[5]); aW[ks][3] = pack_bf16(w[6], w[7]);
    }
    // ---- acc += W Bv: per k16 step (16 rows = 2048B of the MN-major tile), two n64 halves
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int h = 0; h < 2; ++h) wgmma_n64(acc + h * 32, aW[ks], make_desc(smem_u32(S.bv[buf][h]) + ks * 2048, 8192, 1024), 1);
    }
    wg_commit();
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.empty[buf]);
  }
  if (!tv) return;
  // ---- rows (token t, query head row0 / row1) -> kv head g, slot j = head % 4; acc[nt*4 + {0,1}] -> row0,
  // cols nt*8 + 2qd + {0,1}; {2,3} -> row1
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

// (NWG consumer warpgroups, NBUF stages, CTAs per SM, consumer registers) per tokens per CTA: TT = 1 is the decode
// kernel's shape (two CTAs per SM); TT = 2 / 4 take 2 / 3 warpgroups, one CTA per SM and a deeper ring. Register
// budget per CTA: 128 (producer warpgroup, 32 after setmaxnreg) + 128 NWG REGS <= 65536 / MINB.
template <int TT> struct Cfg;
template <> struct Cfg<1> { static constexpr int NWG = 1, NBUF = 2, MINB = 2, REGS = 216; static constexpr bool QRELOAD = false; };
template <> struct Cfg<2> { static constexpr int NWG = 2, NBUF = 4, MINB = 1, REGS = 232; static constexpr bool QRELOAD = false; };
template <> struct Cfg<4> { static constexpr int NWG = 3, NBUF = 4, MINB = 1, REGS = 160; static constexpr bool QRELOAD = true; };
}  // namespace

// ---------------------------------------------------------------- host
template <int TT> static auto kernel_of() { return tpa_verify_sm90_kernel<Cfg<TT>::NWG, TT, Cfg<TT>::NBUF, Cfg<TT>::MINB, Cfg<TT>::REGS, Cfg<TT>::QRELOAD>; }
template <int TT> static constexpr int smem_of() { return (int)sizeof(Smem<Cfg<TT>::NBUF>) + 1024; }
template <int TT> static constexpr int threads_of() { return Cfg<TT>::NWG * 128 + 128; }
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode_fn() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qres; void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qres);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<EncodeTiledFn>(p);
  }
  return fn;
}
static CUtensorMap make_factor_map(const void* base, int64_t bs, int64_t nb, int64_t bstride, int box_tok) {
  CUtensorMap m;
  cuuint64_t gdim[4] = {(cuuint64_t)D, (cuuint64_t)R, (cuuint64_t)bs, (cuuint64_t)nb};
  cuuint64_t gstride[3] = {(cuuint64_t)D * 2, (cuuint64_t)ROWP * 2, (cuuint64_t)bstride * 2};
  cuuint32_t box[4] = {64, (cuuint32_t)R, (cuuint32_t)box_tok, 1};
  cuuint32_t estr[4] = {1, 1, 1, 1};
  CUresult r = get_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(base), gdim, gstride, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(factor) failed: ", (int)r);
  return m;
}
static CUtensorMap make_coef_map(const void* base, int64_t bs, int64_t nb, int64_t bstride, int box_tok) {
  CUtensorMap m;
  cuuint64_t gdim[3] = {(cuuint64_t)NCOEF, (cuuint64_t)bs, (cuuint64_t)nb};
  cuuint64_t gstride[2] = {(cuuint64_t)ROWP * 2, (cuuint64_t)bstride * 2};
  cuuint32_t box[3] = {(cuuint32_t)NCOEF, (cuuint32_t)box_tok, 1};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), gdim, gstride, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(coef) failed: ", (int)r);
  return m;
}
// maps per (K plane, V plane, blocks, block size, block stride): a freed plane's address can come back with another shape
static const TmaMaps& tma_maps(const torch::Tensor& kplane, const torch::Tensor& vplane, int64_t bs) {
  static std::map<std::tuple<const void*, const void*, int64_t, int64_t, int64_t>, TmaMaps> cache;
  const void* kb = kplane.data_ptr(); const void* vb = vplane.data_ptr();
  const int64_t nb = kplane.size(0), bstr = kplane.stride(0);
  const auto key = std::make_tuple(kb, vb, nb, bs, bstr);
  auto it = cache.find(key);
  if (it == cache.end()) {
    TmaMaps M;
    M.k13 = make_factor_map(kb, bs, nb, bstr, T); M.k1 = make_factor_map(kb, bs, nb, bstr, 1);
    M.v13 = make_factor_map(vb, bs, nb, bstr, T); M.v1 = make_factor_map(vb, bs, nb, bstr, 1);
    M.ck13 = make_coef_map(static_cast<const __nv_bfloat16*>(kb) + OFF_C, bs, nb, bstr, T);
    M.cv13 = make_coef_map(static_cast<const __nv_bfloat16*>(vb) + OFF_C, bs, nb, bstr, T);
    it = cache.emplace(key, M).first;
  }
  return it->second;
}

template <int TT> static void set_smem_attr() {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(kernel_of<TT>(), cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<TT>());
    cudaFuncSetAttribute(kernel_of<TT>(), cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
  }
}

template <int TT> static void launch(dim3 grid, cudaStream_t stream, const TmaMaps& maps, const Args& a) {
  set_smem_attr<TT>();
  kernel_of<TT>()<<<grid, threads_of<TT>(), smem_of<TT>(), stream>>>(maps, a);
}

static int64_t pick_tt(int64_t VT, int64_t force) {
  if (force == 1 || force == 2 || force == 4) return force;
  return VT >= 3 ? 4 : VT;
}

void tpa_factor_verify_sm90(torch::Tensor q, torch::Tensor kplane, torch::Tensor vplane, torch::Tensor block_table,
                            torch::Tensor seq_lens, torch::Tensor qsl, torch::Tensor out, torch::Tensor po, torch::Tensor pm,
                            torch::Tensor pl, int64_t VT, int64_t nsplit, int64_t M, double sm_scale, double softcap,
                            int64_t block_size, int64_t force_tt) {
  const int nd = qsl.size(0) - 1;
  TORCH_CHECK(VT >= 1 && VT <= 16, "Olala TPA verify: 1 <= T <= 16");
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.stride(1) == 1 && q.size(1) == HQ * D && out.stride(1) == 1);
  TORCH_CHECK(kplane.dim() == 3 && kplane.size(2) == ROWP && kplane.stride(1) == ROWP && kplane.stride(2) == 1);
  TORCH_CHECK(vplane.stride(0) == kplane.stride(0) && vplane.stride(1) == ROWP && vplane.size(0) == kplane.size(0));
  TORCH_CHECK(kplane.size(1) == block_size && block_size % T == 0, "block size: a multiple of 13");
  TORCH_CHECK((kplane.stride(0) * 2) % 16 == 0 && reinterpret_cast<uintptr_t>(kplane.data_ptr()) % 16 == 0
              && reinterpret_cast<uintptr_t>(vplane.data_ptr()) % 16 == 0 && (q.stride(0) * 2) % 4 == 0, "aligned rows");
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
  const TmaMaps& maps = tma_maps(kplane, vplane, block_size);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int64_t TT = pick_tt(VT, force_tt);
  const dim3 grid((unsigned)((VT + TT - 1) / TT), (unsigned)nsplit, (unsigned)nd);
  if (TT == 4) launch<4>(grid, stream, maps, a);
  else if (TT == 2) launch<2>(grid, stream, maps, a);
  else launch<1>(grid, stream, maps, a);
}

int64_t tpa_verify_sm90_tokens_per_cta(int64_t VT, int64_t force_tt) { return pick_tt(VT, force_tt); }

// [CTAs per SM, registers, local (spill) bytes, dynamic shared memory] of the kernel for TT tokens per CTA
template <int TT> static std::vector<int64_t> info_of() {
  set_smem_attr<TT>();
  int nb = -1; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel_of<TT>(), threads_of<TT>(), smem_of<TT>());
  cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kernel_of<TT>());
  return {nb, fa.numRegs, (int64_t)fa.localSizeBytes, smem_of<TT>()};
}
std::vector<int64_t> tpa_verify_sm90_info(int64_t TT) { return TT == 4 ? info_of<4>() : TT == 2 ? info_of<2>() : info_of<1>(); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("verify", &tpa_factor_verify_sm90);
  m.def("tokens_per_cta", &tpa_verify_sm90_tokens_per_cta);
  m.def("info", &tpa_verify_sm90_info);
}
