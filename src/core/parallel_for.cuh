// Layer 0 (core): element-wise kernels from device lambdas.
//
//   parallel_for(dev, n, [=] __device__(i64 i) { y[i] = a * x[i]; });
//   auto s = reduce_sum<2>(dev, n, [=] __device__(i64 i, double* acc) { acc[0] += x[i]; acc[1] += y[i]; });
//
// Reductions are summed in double precision over a fixed block decomposition, so a result
// is reproducible bit for bit for a given n.
#pragma once
#include "core/gpu_api.hpp"

#include <algorithm>
#include <array>

#include "core/arena.hpp"
#include "core/device.hpp"
#include "core/error.hpp"
#include "core/types.hpp"

namespace ldft {
namespace detail {

template <class F>
__global__ LDFT_HIP_BOUNDS(256) void pf_kernel(i64 n, F f) {
  i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) f(i);
}

template <int K, class F>
__global__ LDFT_HIP_BOUNDS(128) void reduce_kernel(i64 n, F f, double* out) {
  extern __shared__ double sh[];
  double acc[K];
  for (int k = 0; k < K; ++k) acc[k] = 0.0;
  const i64 total = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += total) f(i, acc);
  const int bd = blockDim.x, t = threadIdx.x;
  for (int k = 0; k < K; ++k) sh[k * bd + t] = acc[k];
  __syncthreads();
  for (int s = bd / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int k = 0; k < K; ++k) sh[k * bd + t] += sh[k * bd + t + s];
    __syncthreads();
  }
  if (t == 0)
    for (int k = 0; k < K; ++k) out[blockIdx.x * K + k] = sh[k * bd];
}

template <class F>
__global__ LDFT_HIP_BOUNDS(128) void row_reduce_kernel(i64 ncols, F f, double* out) {
  extern __shared__ double sh[];
  const i64 row = blockIdx.x;
  const int bd = blockDim.x, t = threadIdx.x;
  double acc = 0.0;
  for (i64 c = t; c < ncols; c += bd) acc += f(row, c);
  sh[t] = acc;
  __syncthreads();
  for (int s = bd / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  if (t == 0) out[row] = sh[0];
}

template <int K, class F>
__global__ LDFT_HIP_BOUNDS(128) void row_reduce_k_kernel(i64 ncols, F f, double* out) {
  extern __shared__ double sh[];
  const i64 row = blockIdx.x;
  const int bd = blockDim.x, t = threadIdx.x;
  double acc[K];
  for (int k = 0; k < K; ++k) acc[k] = 0.0;
  for (i64 c = t; c < ncols; c += bd) f(row, c, acc);
  for (int k = 0; k < K; ++k) sh[k * bd + t] = acc[k];
  __syncthreads();
  for (int s = bd / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int k = 0; k < K; ++k) sh[k * bd + t] += sh[k * bd + t + s];
    __syncthreads();
  }
  if (t == 0)
    for (int k = 0; k < K; ++k) out[row * K + k] = sh[k * bd];
}

}  // namespace detail

// out[row * K + k] = sum over col of the k-th accumulator of f(row, col, acc), for row in [0, nrows).
template <int K, class F>
void reduce_rows_k(const Device& dev, i64 nrows, i64 ncols, F f, double* out) {
  if (nrows <= 0) return;
  LDFT_REQUIRE(nrows < (i64(1) << 31), "reduce_rows_k: too many rows");
  const int bs = 128;
  detail::row_reduce_k_kernel<K, F><<<static_cast<unsigned>(nrows), bs, K * bs * sizeof(double), dev.stream()>>>(
      ncols, f, out);
  LDFT_CUDA(gpuGetLastError());
}

// As reduce_rows_k, for few long rows (a sum over the density sphere per atom): one block per row leaves
// the device idle, so each row is cut into up to 64 pieces with a block each, and the pieces are added in
// a fixed order (reproducible). Uses arena scratch; does not synchronise.
template <int K, class F>
void reduce_rows_tiled_k(Device& dev, i64 nrows, i64 ncols, F f, double* out) {
  const i64 pieces = std::min<i64>(64, (ncols + 511) / 512);
  if (pieces <= 1 || nrows <= 0) {
    reduce_rows_k<K>(dev, nrows, ncols, f, out);
    return;
  }
  ArenaScope scope(dev.arena());
  const i64 width = (ncols + pieces - 1) / pieces;
  double* part = dev.arena().alloc<double>(nrows * pieces * K);
  reduce_rows_k<K>(dev, nrows * pieces, width, [=] __device__(i64 rp, i64 j, double* acc) {
    const i64 col = (rp % pieces) * width + j;
    if (col < ncols) f(rp / pieces, col, acc);
  }, part);
  reduce_rows_k<K>(dev, nrows, pieces, [=] __device__(i64 row, i64 piece, double* acc) {
    for (int k = 0; k < K; ++k) acc[k] += part[(row * pieces + piece) * K + k];
  }, out);
}

// out[row] = sum over col in [0, ncols) of f(row, col), for row in [0, nrows); out is a device array.
// Each row is summed by one block in a fixed order (reproducible). Does not synchronise.
template <class F>
void reduce_rows(const Device& dev, i64 nrows, i64 ncols, F f, double* out) {
  if (nrows <= 0) return;
  LDFT_REQUIRE(nrows < (i64(1) << 31), "reduce_rows: too many rows");
  const int bs = 128;
  detail::row_reduce_kernel<F><<<static_cast<unsigned>(nrows), bs, bs * sizeof(double), dev.stream()>>>(ncols, f, out);
  LDFT_CUDA(gpuGetLastError());
}

// Threads per block of parallel_for (pf_kernel's LDFT_HIP_BOUNDS must match): index i runs in block
// i / kParallelForBlock, so that 32 consecutive indices from a multiple of 32 share a warp (the pair
// kernels of the fused transforms rely on it; on AMD wave64 they share half a wavefront, core/gpu_api.hpp).
inline constexpr int kParallelForBlock = 256;

template <class F>
void parallel_for(const Device& dev, i64 n, F f) {
  if (n <= 0) return;
  const int bs = kParallelForBlock;
  const i64 nb = (n + bs - 1) / bs;
  LDFT_REQUIRE(nb < (i64(1) << 31), "parallel_for range too large");
  detail::pf_kernel<F><<<static_cast<unsigned>(nb), bs, 0, dev.stream()>>>(n, f);
  LDFT_CUDA(gpuGetLastError());
}

// dst[i] = src[i] converted between single and double precision (src and dst must not overlap).
template <class A, class B>
void convert_complex(const Device& dev, const Cplx<A>* src, Cplx<B>* dst, i64 n) {
  parallel_for(dev, n, [=] __device__(i64 i) {
    dst[i] = Cplx<B>{static_cast<B>(src[i].re), static_cast<B>(src[i].im)};
  });
}

// Sum of K accumulators over i in [0, n). Synchronises the stream.
template <int K, class F>
std::array<double, K> reduce_sum(const Device& dev, i64 n, F f) {
  static_assert(K >= 1 && K <= Device::kReduceMaxK, "too many reduction components");
  std::array<double, K> res{};
  if (n <= 0) return res;
  const int bs = 128;  // power of two for the tree reduction
  i64 nb = (n + bs - 1) / bs;
  if (nb > Device::kReduceBlocks) nb = Device::kReduceBlocks;
  double* out = dev.reduce_buf();
  detail::reduce_kernel<K, F><<<static_cast<unsigned>(nb), bs, K * bs * sizeof(double), dev.stream()>>>(n, f, out);
  LDFT_CUDA(gpuGetLastError());
  double host[Device::kReduceBlocks * Device::kReduceMaxK];
  dev.download(host, out, static_cast<std::size_t>(nb) * K * sizeof(double));
  for (int k = 0; k < K; ++k) {
    // pairwise-free but ordered: blocks are summed in index order with compensation
    double s = 0.0, c = 0.0;
    for (i64 b = 0; b < nb; ++b) {
      double y = host[b * K + k] - c;
      double t = s + y;
      c = (t - s) - y;
      s = t;
    }
    res[k] = s;
  }
  return res;
}

}  // namespace ldft
