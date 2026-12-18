// Olala Differential-TPA speculative verify attention over the TPA-factorized paged KV cache (sm_80+, mma.sync).
// Same math and roundings as tpa_factor_spec._spec_attn_kernel (the Triton reference): query token t of a request
// with T verify tokens attends to keys 0 .. seq_len - T + t; K / V of kv head g are rebuilt from the factor rows
// (k = sum_r C B'_t + D B'_{t-1} in fp32, rounded to bf16, the prefill reconstruction) and fed to a FlashAttention-2
// style loop (online softmax, softcap, causal mask).
//
// One CTA per (head group, KV split, request), head groups fastest. A head's 4 T query rows (4 query heads x T tokens,
// rows t * 4 + j) are padded to RPH = 16 ceil(4T / 16) rows, one consumer warp per 16 rows; a CTA takes G kv heads
// (12 consumer warps for T >= 5) plus one producer warp. The producer streams 8-token tiles (the B' rows of the 8
// tokens and of the previous one, the C / D coefficients of the 8) with cp.async through 3 shared-memory stages,
// resolving each token's row once; the consumers rebuild the K / V tiles of their G heads (double-buffered) and run
// the attention (m16n8k16 for Q K^T, m16n8k8 for P V). The B' rows shared by all heads are read 12 / G times.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int HKV = 12, GQ = 4, HQ = HKV * GQ, R = 4, D = 128, ROWP = 608, OFF_C = 512, NCOEF = 96;
constexpr int BN = 8, NTOK = BN + 1, NST = 3, LDR = D + 8;   // 8-token tiles (+ the previous token), 3 stages
constexpr int CB = R * D / 8, CC = NCOEF / 8;                 // 16-byte chunks per token and plane: B' 64, C / D 12
constexpr int BAR_FULL = 1, BAR_EMPTY = BAR_FULL + NST, BAR_CONS = BAR_EMPTY + NST;   // named barriers (0: __syncthreads)

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16z(void* s, const void* g, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s)), "l"(g), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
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
__device__ __forceinline__ void mma1688(float* c, uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }

struct Args {
  const __nv_bfloat16* q; long long q_rs;            // (N, HQ * D) verify queries, normalized + scaled
  const __nv_bfloat16* kpl; const __nv_bfloat16* vpl; long long bstride; int BS;
  const int* bt; long long bt_rs; const int* seql; const int* qsl;
  __nv_bfloat16* out; long long out_rs;
  float* po; float* pm; float* pl;                   // split partials (NSPLIT > 1)
  float sm_scale, softcap;
  int G, RPH, NSPLIT, NKV;
};

struct Layout {
  int stage, b, coef, kv, kvb, total;
  __host__ __device__ Layout(int G, int NKV) {
    b = 0;                                 // per stage: B' rows [plane][token 0..8][r][d] (unpadded: read as 16 B vectors)
    coef = 2 * NTOK * R * D * 2;           // then [plane][token 1..8][C 48 | D 48]
    stage = coef + 2 * BN * NCOEF * 2;
    kv = NST * stage;                      // K / V tiles: [buffer][head][K | V][8 tokens] x LDR
    kvb = G * 2 * BN * LDR * 2;
    total = (kv + NKV * kvb + 127) / 128 * 128;
  }
};

__global__ void __launch_bounds__(416, 1) tpa_verify_kernel(const Args a) {
  extern __shared__ __align__(128) char smem[];
  const Layout lo(a.G, a.NKV);
  const int G = a.G, RPH = a.RPH, wph = RPH / 16, ncw = G * wph, nct = ncw * 32, nall = nct + 32;
  const int hg = blockIdx.x, s = blockIdx.y, req = blockIdx.z, t = threadIdx.x;
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, qd = lane & 3;
  const int q0 = a.qsl[req], qlen = a.qsl[req + 1] - q0, seqlen = a.seql[req];
  if (qlen <= 0) return;
  const int ctx0 = seqlen - qlen;
  const int chunk = ((seqlen + a.NSPLIT - 1) / a.NSPLIT + BN - 1) / BN * BN;
  const int k_lo = s * chunk, k_hi = min(seqlen, k_lo + chunk);
  const int ntiles = k_hi > k_lo ? (k_hi - k_lo + BN - 1) / BN : 0;
  const int* btr = a.bt + (size_t)req * a.bt_rs;

  if (warp == ncw) {   // ---- producer: NST - 1 tiles in flight, each stage handed over through BAR_FULL
    for (int it = 0; it < ntiles; ++it) {
      const int st = it % NST, n0 = k_lo + it * BN;
      if (it >= NST) bar_sync(BAR_EMPTY + st, nall);   // the consumers rebuilt tile it - NST
      char* sb = smem + st * lo.stage;
      const int kpl_ = n0 - 1 + lane;
      const bool vl = lane < NTOK && kpl_ >= 0 && kpl_ < k_hi;
      const long long rowl = vl ? (long long)__ldg(btr + kpl_ / a.BS) * a.bstride + (long long)(kpl_ % a.BS) * ROWP : 0;
      const unsigned vmask = __ballot_sync(0xffffffffu, vl);
#pragma unroll
      for (int tok = 0; tok < NTOK; ++tok) {
        const long long row = __shfl_sync(0xffffffffu, rowl, tok);
        const bool valid = (vmask >> tok) & 1u;
#pragma unroll
        for (int j = 0; j < 2 * CB / 32; ++j) {   // B' rows of both planes: 128 chunks
          const int c = lane + 32 * j, pl = c / CB, cc = c % CB;
          cp16z(reinterpret_cast<__nv_bfloat16*>(sb + lo.b) + ((size_t)(pl * NTOK + tok) * R * D) + cc * 8,
                (pl ? a.vpl : a.kpl) + row + cc * 8, valid);
        }
        if (tok >= 1 && lane < 2 * CC) {   // C / D coefficients of tokens 1..8
          const int pl = lane / CC, k = lane % CC;
          cp16z(reinterpret_cast<__nv_bfloat16*>(sb + lo.coef) + (size_t)(pl * BN + tok - 1) * NCOEF + k * 8,
                (pl ? a.vpl : a.kpl) + row + OFF_C + k * 8, valid);
        }
      }
      cp_commit();
      if (it >= NST - 1) { cp_wait<NST - 1>(); bar_arrive(BAR_FULL + (it - (NST - 1)) % NST, nall); }
    }
    cp_wait<0>();
    for (int it = max(0, ntiles - (NST - 1)); it < ntiles; ++it) bar_arrive(BAR_FULL + it % NST, nall);
    return;
  }

  const int gi = warp / wph, rb = warp % wph, head = hg * G + gi;   // this consumer warp: kv head, 16-row block
  const int r0 = rb * 16 + g, r1 = r0 + 8;                          // rows t * 4 + j of the head
  const int tk0 = r0 >> 2, tk1 = r1 >> 2;
  const bool v0 = tk0 < qlen, v1 = tk1 < qlen;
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
    }
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
  float m_i[2] = {-INFINITY, -INFINITY}, l_i[2] = {0.f, 0.f};
  const float cap = a.softcap, inv_cap = cap > 0.f ? 1.f / cap : 0.f;

  for (int it = 0; it < ntiles; ++it) {
    const int st = it % NST, n0 = k_lo + it * BN;
    bar_sync(BAR_FULL + st, nall);
    if (a.NKV == 1 && it > 0) bar_sync(BAR_CONS, nct);   // one K / V buffer: every warp is done with tile it - 1
    const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(smem + st * lo.stage + lo.b);
    const __nv_bfloat16* sCo = reinterpret_cast<const __nv_bfloat16*>(smem + st * lo.stage + lo.coef);
    __nv_bfloat16* kvb = reinterpret_cast<__nv_bfloat16*>(smem + lo.kv + (it % a.NKV) * lo.kvb);
    // rebuild K / V of the CTA's heads: task (head, plane, token, 8-column chunk)
    for (int i = t; i < G * 2 * BN * (D / 8); i += nct) {
      const int c = (i % (D / 8)) * 8, tok = (i / (D / 8)) % BN, plane = (i / (D / 8 * BN)) % 2, hh = i / (D / 8 * BN * 2);
      const int hd = hg * G + hh;
      const __nv_bfloat16* co = sCo + (size_t)(plane * BN + tok) * NCOEF;
      const bool has_prev = n0 + tok > 0;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float cr = __bfloat162float(co[hd * R + r]), dr = has_prev ? __bfloat162float(co[HKV * R + hd * R + r]) : 0.f;
        const uint4 ub = *reinterpret_cast<const uint4*>(sB + ((size_t)(plane * NTOK + tok + 1) * R + r) * D + c);
        const uint4 up = *reinterpret_cast<const uint4*>(sB + ((size_t)(plane * NTOK + tok) * R + r) * D + c);
        const __nv_bfloat16* eb = reinterpret_cast<const __nv_bfloat16*>(&ub);
        const __nv_bfloat16* ep = reinterpret_cast<const __nv_bfloat16*>(&up);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += cr * __bfloat162float(eb[k]) + dr * __bfloat162float(ep[k]);
      }
      uint4 pk;
      pk.x = pack_bf16(acc[0], acc[1]); pk.y = pack_bf16(acc[2], acc[3]); pk.z = pack_bf16(acc[4], acc[5]); pk.w = pack_bf16(acc[6], acc[7]);
      *reinterpret_cast<uint4*>(kvb + ((size_t)(hh * 2 + plane) * BN + tok) * LDR + c) = pk;
    }
    bar_sync(BAR_CONS, nct);                                // K / V tiles complete
    if (it + NST < ntiles) bar_arrive(BAR_EMPTY + st, nall);  // the stage's B' rows are free for tile it + NST
    const __nv_bfloat16* sK = kvb + (size_t)(gi * 2) * BN * LDR;
    const __nv_bfloat16* sV = sK + (size_t)BN * LDR;
    // S = Q K^T over 8 keys: one n8 tile, two k16 steps per ldmatrix.x4
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
      uint32_t bk[4];
      ldsm_x4(bk, sK + (lane & 7) * LDR + k2 * 32 + (lane >> 3) * 8);
      mma16816(sc, qa[2 * k2], bk[0], bk[1]);
      mma16816(sc, qa[2 * k2 + 1], bk[2], bk[3]);
    }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int key = n0 + 2 * qd + (k & 1), e = k >> 1;
      float v = sc[k] * a.sm_scale;
      if (cap > 0.f) v = cap * tanhf(v * inv_cap);
      const bool ok = key < k_hi && key <= ctx0 + (e ? tk1 : tk0) && (e ? v1 : v0);
      v = ok ? v : -INFINITY;
      sc[k] = v;
      mx[e] = fmaxf(mx[e], v);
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
    const float p0v = __expf(sc[0] - msafe[0]), p1v = __expf(sc[1] - msafe[0]);
    const float p2v = __expf(sc[2] - msafe[1]), p3v = __expf(sc[3] - msafe[1]);
    rs[0] = p0v + p1v; rs[1] = p2v + p3v;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      rs[e] += __shfl_xor_sync(0xffffffffu, rs[e], 1);
      rs[e] += __shfl_xor_sync(0xffffffffu, rs[e], 2);
      l_i[e] = l_i[e] * scale[e] + rs[e];
    }
    const uint32_t pa0 = pack_bf16(p0v, p1v), pa1 = pack_bf16(p2v, p3v);   // A of m16n8k8: rows g / g + 8, keys 2qd..
#pragma unroll
    for (int jq = 0; jq < 4; ++jq) {
      uint32_t bv[4];
      ldsm_x4_t(bv, sV + (lane & 7) * LDR + jq * 32 + (lane >> 3) * 8);   // B of 4 n8 tiles (d), k = the 8 keys
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float* oo = o[jq * 4 + u];
        oo[0] *= scale[0]; oo[1] *= scale[0]; oo[2] *= scale[1]; oo[3] *= scale[1];
        mma1688(oo, pa0, pa1, bv[u]);
      }
    }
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
}  // namespace

static int max_smem() {
  int dev = 0, maxs = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&maxs, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  return maxs;
}

int64_t verify_heads_per_cta(int64_t T) {
  const int RPH = (int)((4 * T + 15) / 16 * 16), maxs = max_smem();
  int best = 1;
  for (int G : {1, 2, 3, 4, 6, 12})
    if (G * RPH <= 192 && Layout(G, 1).total <= maxs) best = G;
  return best;
}

void tpa_factor_verify(torch::Tensor q, torch::Tensor kplane, torch::Tensor vplane, torch::Tensor block_table,
                       torch::Tensor seq_lens, torch::Tensor qsl, torch::Tensor out, torch::Tensor po, torch::Tensor pm,
                       torch::Tensor pl, int64_t T, int64_t nsplit, double sm_scale, double softcap, int64_t block_size) {
  const int nd = qsl.size(0) - 1;
  TORCH_CHECK(T >= 1 && T <= 16, "Olala TPA verify: 1 <= T <= 16");
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.stride(1) == 1 && q.size(1) == HQ * D && out.stride(1) == 1, "q / out: (N, 48 * 128) bf16 rows");
  TORCH_CHECK(kplane.stride(1) == ROWP && kplane.stride(2) == 1 && vplane.stride(0) == kplane.stride(0), "factor planes: (blocks, BS, 608)");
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
  a.RPH = (int)((4 * T + 15) / 16 * 16); a.G = (int)verify_heads_per_cta(T); a.NSPLIT = (int)nsplit;
  a.NKV = Layout(a.G, 2).total <= max_smem() ? 2 : 1;
  const int threads = a.G * (a.RPH / 16) * 32 + 32, smem = Layout(a.G, a.NKV).total;
  auto stream = c10::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(tpa_verify_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  tpa_verify_kernel<<<dim3(HKV / a.G, (unsigned)nsplit, nd), threads, smem, stream>>>(a);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("verify", &tpa_factor_verify);
  m.def("heads_per_cta", &verify_heads_per_cta);
}
