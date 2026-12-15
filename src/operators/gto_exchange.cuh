// Layer 3 (operators): dense DF exchange on one device or one fitted-column shard.
#pragma once

#include <algorithm>

#include "core/arena.hpp"
#include "core/parallel_for.cuh"
#include "core/phase_timer.hpp"
#include "numerics/blas.hpp"

namespace ldft::gto {

// Occupied-overlap part of the GIAO density: D1 = 2 Co L Co^T,
// L = -Co^T S1 Co. With Y_P = B_P Co already cached, K[D1] Co is
// 2 sum_P Y_P L (Y_P^T Co). Never form B_P (Co L) or an AO square.
// Co and the three L blocks are host inputs; return a device partial sum.
inline void occupied_field(Device& dev, int n, int occ, int naux, int block, const double* by,
                           const double* co, const double* rotation, double* out) {
  const i64 no = i64(n) * occ, oo = i64(occ) * occ;
  auto& ar = dev.arena();
  ArenaScope scope(ar);
  double* c = ar.alloc<double>(no);
  double* l = ar.alloc<double>(3 * oo);
  dev.upload(c, co, no * sizeof(double));
  dev.upload(l, rotation, 3 * oo * sizeof(double));
  double* gram = ar.alloc<double>(block * oo);
  double* rotated = ar.alloc<double>(block * oo);
  for (int p0 = 0; p0 < naux; p0 += block) {
    const int pb = std::min(block, naux - p0), cols = pb * occ;
    const double* y = by + p0 * no;
    // gram[p, i, j] = Y_P[:, i]^T Co[:, j] in column-major order.
    gemm_batched(dev, 'T', 'N', cols, occ, n, 1.0, y, n, 0, c, n, 0, 0.0, gram, cols, 0, 1);
    for (int a = 0; a < 3; ++a) {
      // For each j, rotate the pb x occ slab by L^T. Folding p into
      // the contracted dimension of the next GEMM sums all auxiliaries.
      gemm_batched(dev, 'N', 'T', pb, occ, occ, 1.0, gram, pb, cols, l + a * oo, occ, 0,
                   0.0, rotated, pb, cols, occ);
      gemm_batched(dev, 'N', 'N', n, occ, cols, 2.0, y, n, 0, rotated, cols, 0,
                   p0 ? 1.0 : 0.0, out + a * no, n, 0, 1);
    }
  }
}

// Accumulate one block of (B X)(B Y)^T. For a large Gram matrix, cover the lower
// triangle with rectangular GEMMs and mirror on accumulation. A single GEMM is
// cheaper for small blocks; cross products always need the full rectangle.
inline void exchange_product32(Device& dev, int n, int cols, const float* x, const float* y, float* block,
                               double* k, PhaseTimer* timer = nullptr, bool tf32 = false) {
  constexpr int panel = 320;
  const bool triangular = x == y && n > panel + 64 && cols >= 2048;
  for (int j = 0; j < n;) {
    const int rows = n - j;
    const int width = triangular && rows > panel + 64 ? panel : rows;
    gemm_product32(dev, 'T', rows, width, cols, x + j, n, y + j, n, block + i64(j) * (n + 1), n, tf32);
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
