// Short-query attention over a dense paged KV cache (FlashAttention layout, bf16) for speculative decoding on sm_80+:
// DFlash / EAGLE draft layers and verify blocks with a few query tokens per request (q_len * GQ <= 64 rows per kv head).
//
// FlashAttention-2 runs such batches without KV splits (its split-KV path is only for one-token decode): one CTA per
// (request, query head), e.g. 12 CTAs on 56 SMs for one request, each streaming the whole context, the K / V of a kv
// head read once per query head. Here one CTA per (kv head, KV split, request): the GQ query heads of the q_len tokens
// are packed into the rows of one tile (row r = token r / GQ, head r % GQ), K / V are read once per kv head, and the
// context is split over the SMs (per-request active splits, partials merged by tpa_factor_spec's combine kernel).
//
// A producer warp streams 32-key K / V stages with cp.async into an NST-stage ring (mbarriers; rows XOR-swizzled by
// 16-byte chunk, conflict-free ldmatrix); one consumer warp per 16 rows runs Q K^T and P V with m16n8k16 (bf16 in,
// fp32 accumulators) and an online softmax in base 2. Masks: keys < seq_len, and with causal the bottom-right causal
// mask (token t of a request with q_len tokens sees keys <= seq_len - q_len + t). 48 KB of shared memory at NST = 3:
// two CTAs per SM.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace {
constexpr int D = 128, CH = D / 8, BN = 32;
constexpr int STAGE = 2 * BN * D * 2;   // K and V tiles of 32 keys (bf16): 16 KB
constexpr float LN2 = 0.6931471805599453f;

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16z(void* s, const void* g, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s)), "l"(g), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  uint64_t st;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(st) : "r"(smem_u32(b)) : "memory");
}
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
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
// element offset of 16-byte chunk c of key row k in a 32 x 128 tile (chunks XOR-swizzled by k mod 8)
__device__ __forceinline__ int swz(int k, int c) { return k * D + ((c ^ (k & 7)) << 3); }

struct DArgs {
  const __nv_bfloat16* q; long long q_ts, q_hs;                       // (N, HQ, D)
  const __nv_bfloat16* kc; const __nv_bfloat16* vc;                   // (blocks, BS, HKV, D), any block / token stride
  long long k_bs, k_ts, k_hs, v_bs, v_ts, v_hs; int BS;
  const int* bt; long long bt_rs; const int* seql; const int* qsl;
  __nv_bfloat16* out; long long o_ts, o_hs;                           // (N, HQ, D)
  float* po; float* pm; float* pl;                                    // NSPLIT > 1: ((req * HKV + h) * NSPLIT + s) * RPH + row
  float scale_log2;
  int HKV, GQ, RPH, NSPLIT, NST, MIN_TILES, ACT_MAX, CAUSAL;
};

template <int NW>
__global__ void __launch_bounds__((NW + 1) * 32, 2) dense_verify_kernel(const DArgs a) {
  extern __shared__ __align__(128) char smem[];
  const int h = blockIdx.x, s = blockIdx.y, req = blockIdx.z, t = threadIdx.x;
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, qd = lane & 3;
  const int q0 = a.qsl[req], qlen = a.qsl[req + 1] - q0, seqlen = a.seql[req];
  if (qlen <= 0) return;
  const int nsp = a.ACT_MAX > 0 ? min(a.NSPLIT, a.ACT_MAX) : a.NSPLIT;
  const int act = a.MIN_TILES > 0 ? max(1, min(nsp, ((seqlen + BN - 1) / BN + a.MIN_TILES - 1) / a.MIN_TILES)) : nsp;
  const int chunk = ((seqlen + act - 1) / act + BN - 1) / BN * BN;
  const int k_lo = s * chunk, k_hi = min(seqlen, k_lo + chunk);
  const int ntiles = k_hi > k_lo ? (k_hi - k_lo + BN - 1) / BN : 0;
  const size_t base = (((size_t)req * a.HKV + h) * a.NSPLIT + s) * a.RPH;
  if (ntiles == 0) {
    if (a.NSPLIT > 1) {
      for (int i = t; i < a.RPH; i += blockDim.x) { a.pm[base + i] = -INFINITY; a.pl[base + i] = 0.f; }
    } else {   // no key (seq_len 0): zero rows
      for (int i = t; i < qlen * a.GQ * (D / 8); i += blockDim.x) {
        const int r = i / (D / 8), c = i % (D / 8);
        *reinterpret_cast<uint4*>(a.out + (size_t)(q0 + r / a.GQ) * a.o_ts + (size_t)(h * a.GQ + r % a.GQ) * a.o_hs + c * 8) = make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }
  const int* btr = a.bt + (size_t)req * a.bt_rs;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + a.NST * STAGE);
  uint64_t* empty = full + a.NST;
  if (t == 0) {
    for (int i = 0; i < a.NST; ++i) { mbar_init(full + i, 32); mbar_init(empty + i, NW); }
  }
  __syncthreads();

  if (warp == NW) {   // ---- producer: stage j = keys k_lo + 32 j .. + 31 (key k_lo + 32 j + lane resolved by this lane)
    for (int j = 0; j < ntiles; ++j) {
      const int st = j % a.NST;
      const int key = k_lo + j * BN + lane;
      const bool valid = key < k_hi;
      long long ko = 0, vo = 0;
      if (valid) {
        const long long blk = __ldg(btr + key / a.BS), off = key % a.BS;
        ko = blk * a.k_bs + off * a.k_ts + (long long)h * a.k_hs;
        vo = blk * a.v_bs + off * a.v_ts + (long long)h * a.v_hs;
      }
      const unsigned vmask = __ballot_sync(0xffffffffu, valid);
      if (j >= a.NST) mbar_wait(empty + st, ((j / a.NST) - 1) & 1);
      __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)st * STAGE);
      __nv_bfloat16* sV = sK + BN * D;
#pragma unroll
      for (int it = 0; it < BN / 2; ++it) {   // two keys per instruction, 16 lanes x 16 bytes each
        const int kk = 2 * it + (lane >> 4), c = lane & 15;
        const long long kr = __shfl_sync(0xffffffffu, ko, kk), vr = __shfl_sync(0xffffffffu, vo, kk);
        const bool v = (vmask >> kk) & 1u;
        cp16z(sK + swz(kk, c), a.kc + kr + c * 8, v);
        cp16z(sV + swz(kk, c), a.vc + vr + c * 8, v);
      }
      mbar_cp_arrive(full + st);
    }
    return;
  }

  // ---- consumers: rows r0 = 16 warp + g, r1 = r0 + 8 (token r / GQ, query head h GQ + r % GQ)
  const int r0 = warp * 16 + g, r1 = r0 + 8;
  const int tk0 = r0 / a.GQ, tk1 = r1 / a.GQ;
  const bool v0 = tk0 < qlen, v1 = tk1 < qlen;
  const int lim0 = a.CAUSAL ? seqlen - qlen + tk0 : 0x7fffffff, lim1 = a.CAUSAL ? seqlen - qlen + tk1 : 0x7fffffff;
  uint32_t qa[8][4];
  {
    const __nv_bfloat16* q0p = a.q + (size_t)(q0 + min(tk0, qlen - 1)) * a.q_ts + (size_t)(h * a.GQ + r0 % a.GQ) * a.q_hs;
    const __nv_bfloat16* q1p = a.q + (size_t)(q0 + min(tk1, qlen - 1)) * a.q_ts + (size_t)(h * a.GQ + r1 % a.GQ) * a.q_hs;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c = ks * 16 + 2 * qd;
      qa[ks][0] = v0 ? *reinterpret_cast<const uint32_t*>(q0p + c) : 0u;
      qa[ks][1] = v1 ? *reinterpret_cast<const uint32_t*>(q1p + c) : 0u;
      qa[ks][2] = v0 ? *reinterpret_cast<const uint32_t*>(q0p + c + 8) : 0u;
      qa[ks][3] = v1 ? *reinterpret_cast<const uint32_t*>(q1p + c + 8) : 0u;
    }
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
  float m_i[2] = {-INFINITY, -INFINITY}, l_i[2] = {0.f, 0.f};   // l_i: this lane's partial row sums (quad-reduced at the end)
  const float sl = a.scale_log2;

  for (int j = 0; j < ntiles; ++j) {
    const int st = j % a.NST, n0 = k_lo + j * BN;
    mbar_wait(full + st, (j / a.NST) & 1);
    const __nv_bfloat16* sK = reinterpret_cast<const __nv_bfloat16*>(smem + (size_t)st * STAGE);
    const __nv_bfloat16* sV = sK + BN * D;
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.f; sc[nt][1] = 0.f; sc[nt][2] = 0.f; sc[nt][3] = 0.f; }
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t bk[4];
        const int key = nt * 8 + (lane & 7);
        ldsm_x4(bk, sK + swz(key, k2 * 4 + (lane >> 3)));
        mma16816(sc[nt], qa[2 * k2], bk[0], bk[1]);
        mma16816(sc[nt], qa[2 * k2 + 1], bk[2], bk[3]);
      }
    }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int key = n0 + nt * 8 + 2 * qd + (k & 1), e = k >> 1;
        const bool ok = key < k_hi && key <= (e ? lim1 : lim0);
        const float v = ok ? sc[nt][k] * sl : -INFINITY;
        sc[nt][k] = v;
        mx[e] = fmaxf(mx[e], v);
      }
    float msafe[2], scale[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 1));
      mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 2));
      const float mn = fmaxf(m_i[e], mx[e]);
      msafe[e] = mn == -INFINITY ? 0.f : mn;
      scale[e] = ex2(m_i[e] - msafe[e]);
      m_i[e] = mn;
    }
    float rs[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int e = k >> 1;
        const float p = ex2(sc[nt][k] - msafe[e]);
        sc[nt][k] = p;
        rs[e] += p;
      }
    l_i[0] = l_i[0] * scale[0] + rs[0];
    l_i[1] = l_i[1] * scale[1] + rs[1];
    if (scale[0] != 1.f || scale[1] != 1.f) {
#pragma unroll
      for (int i = 0; i < 16; ++i) { o[i][0] *= scale[0]; o[i][1] *= scale[0]; o[i][2] *= scale[1]; o[i][3] *= scale[1]; }
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t pa[4] = {pack_bf16(sc[2 * kk][0], sc[2 * kk][1]), pack_bf16(sc[2 * kk][2], sc[2 * kk][3]),
                              pack_bf16(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack_bf16(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
      for (int n2 = 0; n2 < 8; ++n2) {
        uint32_t bv[4];
        const int key = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        ldsm_x4_t(bv, sV + swz(key, 2 * n2 + (lane >> 4)));
        mma16816(o[2 * n2], pa, bv[0], bv[1]);
        mma16816(o[2 * n2 + 1], pa, bv[2], bv[3]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + st);
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    l_i[e] += __shfl_xor_sync(0xffffffffu, l_i[e], 1);
    l_i[e] += __shfl_xor_sync(0xffffffffu, l_i[e], 2);
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int r = e ? r1 : r0, tk = e ? tk1 : tk0;
    if (tk >= qlen) continue;
    if (a.NSPLIT == 1) {
      const float inv = l_i[e] > 0.f ? 1.f / l_i[e] : 0.f;
      __nv_bfloat16* op = a.out + (size_t)(q0 + tk) * a.o_ts + (size_t)(h * a.GQ + r % a.GQ) * a.o_hs;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt)
        *reinterpret_cast<uint32_t*>(op + jt * 8 + 2 * qd) = pack_bf16(o[jt][2 * e] * inv, o[jt][2 * e + 1] * inv);
    } else {
      float* pp = a.po + (base + r) * D;
#pragma unroll
      for (int jt = 0; jt < 16; ++jt) *reinterpret_cast<float2*>(pp + jt * 8 + 2 * qd) = make_float2(o[jt][2 * e], o[jt][2 * e + 1]);
      // the combine kernel weights splits with exp(m - max): m back in natural-log units
      if (qd == 0) { a.pm[base + r] = m_i[e] == -INFINITY ? -INFINITY : m_i[e] * LN2; a.pl[base + r] = l_i[e]; }
    }
  }
}

inline int smem_bytes(int nst) { return nst * STAGE + 2 * nst * 8; }

template <typename F>
void with_kernel(int nw, F&& f) {
  switch (nw) {
    case 1: f(dense_verify_kernel<1>); break;
    case 2: f(dense_verify_kernel<2>); break;
    case 3: f(dense_verify_kernel<3>); break;
    default: f(dense_verify_kernel<4>); break;
  }
}
}  // namespace

void dense_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor bt, torch::Tensor seql, torch::Tensor qsl,
                  torch::Tensor out, torch::Tensor po, torch::Tensor pm, torch::Tensor pl, int64_t max_qlen, int64_t nsplit,
                  double scale, bool causal, int64_t min_tiles, int64_t act_max, int64_t nst) {
  const int nd = qsl.size(0) - 1, HQ = q.size(1), HKV = kc.size(2);
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && kc.dtype() == torch::kBFloat16 && vc.dtype() == torch::kBFloat16
              && out.dtype() == torch::kBFloat16, "dense verify attention: bf16 q / KV cache / output");
  TORCH_CHECK(q.size(2) == D && kc.size(3) == D && vc.size(3) == D && HQ % HKV == 0, "dense verify attention: head size 128, GQA");
  const int GQ = HQ / HKV, RPH = (int)((GQ * max_qlen + 15) / 16 * 16), NW = RPH / 16;
  TORCH_CHECK(max_qlen >= 1 && NW <= 4, "dense verify attention: q_len * GQ <= 64");
  TORCH_CHECK(q.stride(2) == 1 && kc.stride(3) == 1 && vc.stride(3) == 1 && out.stride(2) == 1);
  TORCH_CHECK((kc.stride(0) | kc.stride(1) | kc.stride(2) | vc.stride(0) | vc.stride(1) | vc.stride(2)) % 8 == 0
              && reinterpret_cast<uintptr_t>(kc.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(vc.data_ptr()) % 16 == 0,
              "dense verify attention: 16-byte aligned KV rows");
  TORCH_CHECK((q.stride(0) | q.stride(1)) % 2 == 0 && (out.stride(0) | out.stride(1)) % 8 == 0);
  TORCH_CHECK(nst >= 2 && nst <= 6 && nsplit >= 1 && nsplit <= 64);
  if (nd == 0) return;
  DArgs a{};
  a.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()); a.q_ts = q.stride(0); a.q_hs = q.stride(1);
  a.kc = reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr()); a.vc = reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr());
  a.k_bs = kc.stride(0); a.k_ts = kc.stride(1); a.k_hs = kc.stride(2);
  a.v_bs = vc.stride(0); a.v_ts = vc.stride(1); a.v_hs = vc.stride(2); a.BS = (int)kc.size(1);
  a.bt = bt.data_ptr<int>(); a.bt_rs = bt.stride(0); a.seql = seql.data_ptr<int>(); a.qsl = qsl.data_ptr<int>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); a.o_ts = out.stride(0); a.o_hs = out.stride(1);
  a.po = nsplit > 1 ? po.data_ptr<float>() : nullptr; a.pm = nsplit > 1 ? pm.data_ptr<float>() : nullptr;
  a.pl = nsplit > 1 ? pl.data_ptr<float>() : nullptr;
  a.scale_log2 = (float)(scale * 1.4426950408889634);
  a.HKV = HKV; a.GQ = GQ; a.RPH = RPH; a.NSPLIT = (int)nsplit; a.NST = (int)nst; a.MIN_TILES = (int)min_tiles;
  a.ACT_MAX = (int)act_max; a.CAUSAL = causal ? 1 : 0;
  const int smem = smem_bytes((int)nst);
  auto stream = c10::cuda::getCurrentCUDAStream();
  with_kernel(NW, [&](auto kernel) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    kernel<<<dim3(HKV, (unsigned)nsplit, nd), (NW + 1) * 32, smem, stream>>>(a);
  });
}

// resident CTAs per SM for nw consumer warps and nst stages (the split rule counts SM slots)
int64_t dense_verify_ctas_per_sm(int64_t nw, int64_t nst) {
  int nb = 0;
  const int smem = smem_bytes((int)nst);
  with_kernel((int)nw, [&](auto kernel) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, ((int)nw + 1) * 32, smem);
  });
  return nb;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("verify", &dense_verify);
  m.def("ctas_per_sm", &dense_verify_ctas_per_sm);
}
