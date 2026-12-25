// Layer 3: packed lower-triangle rows shared by the single and distributed DF operators.
#pragma once

#include <algorithm>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "operators/gto_df.hpp"

namespace ldft::gto {

inline void cast_d2f(Device& dev, i64 n, const double* src, float* dst) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] = static_cast<float>(src[i]); });
}

__host__ __device__ inline i64 pair_index(i64 m, i64 n, i64 ns) {
  if (m < n) {
    const i64 t = m;
    m = n;
    n = t;
  }
  return n * ns - n * (n - 1) / 2 + (m - n);
}

// The orbital transform stays within a shell pair and W only acts along
// the auxiliary axis. Thus rows omitted by screened_pairs remain exactly
// zero through fitting. Keep the surviving rows in lower-column order.
inline std::vector<int> fit_rows(const HostBasis& orb, const std::vector<std::pair<int, int>>& pairs,
                                 int ncart, int min_cols) {
  const int nsh = static_cast<int>(orb.shells.size()), ns = orb.nsph;
  if (pairs.empty() || pairs.size() == std::size_t(nsh) * (nsh + 1) / 2) return {};
  std::vector<int> start(nsh + 1);
  for (int a = 0; a < nsh; ++a) {
    const int l = orb.shells[a].l;
    start[a + 1] = start[a] + (ns == ncart ? (l + 1) * (l + 2) / 2 : 2 * l + 1);
  }
  std::size_t count = 0;
  for (auto [a, b] : pairs) {
    const int m = start[a + 1] - start[a], n = start[b + 1] - start[b];
    count += a == b ? m * (m + 1) / 2 : m * n;
  }
  // Skip nearly dense molecules. Even the smallest shard must recover
  // both the persistent inverse map and the temporary list from B.
  const std::size_t np = std::size_t(ns) * (ns + 1) / 2;
  if (count * 5 > np * 4 || (np - count) * min_cols * sizeof(double) < (np + count) * sizeof(int) + 512)
    return {};
  std::vector<std::vector<int>> partners(nsh);
  for (auto [a, b] : pairs) partners[b].push_back(a);
  std::vector<int> rows;
  rows.reserve(count);
  for (int b = 0; b < nsh; ++b) {
    std::sort(partners[b].begin(), partners[b].end());
    for (int j = start[b]; j < start[b + 1]; ++j)
      for (int a : partners[b])
        for (int i = std::max(j, start[a]); i < start[a + 1]; ++i) rows.push_back(i + ns * j);
  }
  return rows;
}

// The caller keeps a zero-initialized, one-based inverse map. The forward
// list is temporary and can be released after packing the raw panels.
inline const int* upload_fit_rows(Device& dev, int ns, const std::vector<int>& rows, int* index) {
  if (rows.empty()) return nullptr;
  int* active = dev.arena().alloc<int>(rows.size());
  dev.upload(active, rows.data(), rows.size() * sizeof(int));
  parallel_for(dev, rows.size(), [=] __device__(i64 i) {
    const int mn = active[i];
    index[pair_index(mn % ns, mn / ns, ns)] = i + 1;
  });
  return active;
}

__device__ inline int fit_row(const int* index, int pair) {
  return index ? index[pair] - 1 : pair;
}

// u[m + ns (p + pb n)] = B_p(m, n) from the packed lower triangle (column n: rows n .. ns-1 contiguous). One block
// per 32 x 32 tile (m0 >= n0) and p: the lower part is read and written column by column, the mirrored part
// written from the shared tile, so every global access runs along a contiguous index.
template <class T, class B = double, bool Scaled = false>
__global__ void unpack_tiles(const B* __restrict__ b, i64 np, int ns, int pb, int ntile, T* __restrict__ u,
                             const int* __restrict__ index, const double* __restrict__ scale = nullptr) {
  __shared__ B tile[32][33];
  const int tm = blockIdx.x % ntile, tn = blockIdx.x / ntile;
  if (tm < tn) return;
  const int p = blockIdx.y, m0 = 32 * tm, n0 = 32 * tn, tx = threadIdx.x;
  const B* bp = b + static_cast<i64>(p) * np;
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int n = n0 + j, m = m0 + tx;
    if (m < ns && n < ns && m >= n) {
      const int pair = pair_index(m, n, ns);
      const int row = fit_row(index, pair);
      B v = row < 0 ? B(0) : bp[row];
      if constexpr (Scaled) v *= scale[p];
      tile[j][tx] = v;
      u[m + static_cast<i64>(ns) * (p + static_cast<i64>(pb) * n)] = static_cast<T>(v);
    }
  }
  __syncthreads();
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int m = m0 + j, n = n0 + tx;
    if (m < ns && n < ns && m > n)
      u[n + static_cast<i64>(ns) * (p + static_cast<i64>(pb) * m)] = static_cast<T>(tile[tx][j]);
  }
}

template <class T, class B = double>
void unpack_launch(Device& dev, const B* b, i64 np, int ns, int pb, T* u, const int* index = nullptr,
                   const double* scale = nullptr) {
  const int nt = (ns + 31) / 32;
  if (scale)
    unpack_tiles<T, B, true><<<dim3(nt * nt, pb), dim3(32, 8), 0, dev.stream()>>>(b, np, ns, pb, nt, u, index, scale);
  else
    unpack_tiles<T, B><<<dim3(nt * nt, pb), dim3(32, 8), 0, dev.stream()>>>(b, np, ns, pb, nt, u, index);
  LDFT_CUDA(gpuGetLastError());
}

inline void pack_sym_d(Device& dev, const double* d, int ns, double* dp, const int* index) {
  const i64 n = ns;
  parallel_for(dev, n * n, [=] __device__(i64 i) {
    const i64 m = i % n, k = i / n;
    if (m < k) return;
    const int pair = pair_index(m, k, n);
    const int row = fit_row(index, pair);
    if (row >= 0) dp[row] = m == k ? d[i] : d[i] + d[k + m * n];
  });
}

inline void unpack_sym_j(Device& dev, const double* jp, int ns, double* j, const int* index = nullptr) {
  const i64 n = ns;
  parallel_for(dev, n * n, [=] __device__(i64 i) {
    const int pair = pair_index(i % n, i / n, n);
    const int row = fit_row(index, pair);
    j[i] = row < 0 ? 0.0 : jp[row];
  });
}

}  // namespace ldft::gto
