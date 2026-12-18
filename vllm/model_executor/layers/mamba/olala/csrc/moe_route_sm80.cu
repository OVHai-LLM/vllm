// Fused MoE routing for small batches (M <= 16 tokens, 256 experts, top-k <= 8), one CTA: sigmoid scores plus the
// score-correction bias, top k by biased score (ties: lowest expert), weights = the unbiased scores of the k winners
// renormalized, then the per-expert entry lists in ascending entry order. Same results as
// latent_moe_medium._route_topk_kernel + _compact_kernel (two launches, the top k as 6 block-wide reductions per row
// over 256 lanes) up to the summation order of the renormalization: one warp per row (8 scores per lane, warp-shuffle
// argmax), the lists from shared memory (match_any ranks). A4500, CUDA-graphed: 1 / 8 / 16 tokens 6.6 / 6.9 / 6.9 ->
// 4.3 / 4.9 / 5.8 us; beyond 16 tokens one CTA is slower than the two Triton launches (32: 7.5 vs 10.1 us).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int E = 256, PER = E / 32, MAXM = 16, MAXK = 8;

__device__ __forceinline__ float div_full(float a, float b) {   // Triton's fp32 division
  float y; asm("div.full.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b)); return y;
}

template <int K>
__global__ void __launch_bounds__(512) route_compact_kernel(const float* __restrict__ logits, long long stride_l,
                                                            const float* __restrict__ bias, int M, int* __restrict__ ids,
                                                            float* __restrict__ tw, int* __restrict__ rows, int rcap,
                                                            int* __restrict__ cnt) {
  __shared__ int s_ids[MAXM * MAXK];
  __shared__ int s_cnt[E];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, nw = blockDim.x >> 5;
  for (int e = t; e < E; e += blockDim.x) s_cnt[e] = 0;
  float bl[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) bl[i] = __ldg(bias + lane + 32 * i);
  for (int m = warp; m < M; m += nw) {   // one warp per row: 8 scores per lane, warp-shuffle argmax
    float sc[PER], sb[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const float lg = __ldg(logits + (size_t)m * stride_l + lane + 32 * i);
      // padded CUDA-graph rows can hold NaN logits: score 0 keeps the k winners distinct (ranked by the bias)
      const float sv = lg != lg ? 0.f : div_full(1.f, 1.f + __expf(-lg));
      const float bv = sv + bl[i];
      sc[i] = sv;
      sb[i] = bv != bv ? -INFINITY : bv;
    }
    int kid = 0;
    float kw = 0.f, wsum = 0.f;
#pragma unroll
    for (int kk = 0; kk < K; ++kk) {
      float bv = -INFINITY;
      int bi = E;
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (sb[i] > bv || (sb[i] == bv && e < bi)) { bv = sb[i]; bi = e; }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      bi = min(bi, E - 1);
      float mine = 0.f;
#pragma unroll
      for (int i = 0; i < PER; ++i) {
        if (lane + 32 * i == bi) { mine = sc[i]; sb[i] = -INFINITY; }
      }
      const float w = __shfl_sync(0xffffffffu, mine, bi & 31);
      wsum += w;
      if (lane == kk) { kid = bi; kw = w; }
    }
    if (lane < K) {
      const int q = m * K + lane;
      ids[q] = kid;
      tw[q] = div_full(kw, fmaxf(wsum, 1e-20f));
      s_ids[q] = kid;
    }
  }
  __syncthreads();
  // per-expert lists in entry order: warp 0 walks the entries 32 at a time, ranking equal experts with match_any
  const int MK = M * K;
  if (warp == 0) {
    for (int q0 = 0; q0 < MK; q0 += 32) {
      const int q = q0 + lane;
      const bool v = q < MK;
      const int e = v ? s_ids[q] : -1 - lane;   // distinct dummies for the tail lanes
      const unsigned same = __match_any_sync(0xffffffffu, e);
      const int rank = __popc(same & ((1u << lane) - 1u));
      const int base = v ? s_cnt[e] : 0;
      __syncwarp();
      if (v) {
        rows[(size_t)e * rcap + base + rank] = q;
        if (rank == __popc(same) - 1) s_cnt[e] = base + rank + 1;   // the last lane of each expert group
      }
      __syncwarp();
    }
  }
  __syncthreads();
  for (int e = t; e < E; e += blockDim.x) cnt[e] = s_cnt[e];
}
}  // namespace

void moe_route_compact_small(torch::Tensor logits, torch::Tensor bias, int64_t top_k, torch::Tensor ids, torch::Tensor tw,
                             torch::Tensor rows, torch::Tensor cnt) {
  const int M = logits.size(0);
  TORCH_CHECK(logits.dtype() == torch::kFloat32 && logits.size(1) == E && logits.stride(1) == 1 && bias.dtype() == torch::kFloat32
              && bias.numel() == E, "moe route (small): fp32 [M, 256] logits, fp32 [256] bias");
  TORCH_CHECK(M <= MAXM && top_k >= 1 && top_k <= MAXK && rows.size(0) == E && rows.stride(1) == 1 && rows.size(1) >= M);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int threads = 32 * std::max(M, 8);
  auto go = [&](auto kernel) {
    kernel<<<1, threads, 0, stream>>>(logits.data_ptr<float>(), logits.stride(0), bias.data_ptr<float>(), M,
                                      ids.data_ptr<int>(), tw.data_ptr<float>(), rows.data_ptr<int>(), (int)rows.stride(0),
                                      cnt.data_ptr<int>());
  };
  switch (top_k) {
    case 1: go(route_compact_kernel<1>); break;
    case 2: go(route_compact_kernel<2>); break;
    case 4: go(route_compact_kernel<4>); break;
    case 6: go(route_compact_kernel<6>); break;
    case 8: go(route_compact_kernel<8>); break;
    default: TORCH_CHECK(false, "moe route (small): top_k in {1, 2, 4, 6, 8}");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("route_compact_small", &moe_route_compact_small); }
