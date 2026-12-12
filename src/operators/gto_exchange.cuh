// Layer 3 (operators): dense DF exchange on one device or one fitted-column shard.
#pragma once

#include "core/parallel_for.cuh"
#include "core/phase_timer.hpp"
#include "numerics/blas.hpp"

namespace ldft::gto {

// Accumulate one block of (B X)(B Y)^T. For a large Gram matrix, cover the lower
// triangle with rectangular GEMMs and mirror on accumulation. A single GEMM is
// cheaper for small blocks; cross products always need the full rectangle.
inline void exchange_product32(Device& dev, int n, int cols, const float* x, const float* y, float* block,
                               double* k, PhaseTimer* timer = nullptr) {
  constexpr int panel = 320;
  const bool triangular = x == y && n > panel + 64 && cols >= 4096;
  for (int j = 0; j < n;) {
    const int rows = n - j;
    const int width = triangular && rows > panel + 64 ? panel : rows;
    gemm_batched(dev, 'N', 'T', rows, width, cols, 1.0f, x + j, n, 0, y + j, n, 0, 0.0f,
                 block + i64(j) * (n + 1), n, 0, 1);
    j += width;
  }
  if (timer) timer->mark("bxbx");
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) {
    const i64 src = triangular && i % n < i / n ? i % n * n + i / n : i;
    k[i] += static_cast<double>(block[src]);
  });
}

// With D = B delta and R = B reference, the change in the Gram matrix is
// D (R + D/2)^T + its transpose. Round the midpoint once, leaving R intact.
inline void exchange_midpoint32(Device& dev, i64 count, const double* ref, const float* delta, float* mid) {
  parallel_for(dev, count, [=] __device__(i64 i) { mid[i] = static_cast<float>(ref[i] + 0.5 * delta[i]); });
}

inline void add_exchange_transpose(Device& dev, int n, double* k) {
  parallel_for(dev, i64(n) * n, [=] __device__(i64 i) {
    const i64 r = i % n, c = i / n;
    if (r < c) return;
    const i64 j = c + r * n;
    const double v = k[i] + k[j];
    k[i] = v;
    k[j] = v;
  });
}

}  // namespace ldft::gto
