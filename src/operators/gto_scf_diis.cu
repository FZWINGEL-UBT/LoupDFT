// Layer 3 (operators): P. Pulay, J. Comput. Chem. 3, 556-560 (1982).
#include "operators/gto_scf_diis.hpp"

#include <cmath>

#include "core/parallel_for.cuh"

namespace ldft::gto {
namespace {

// One block solves [G -1; -1^T 0] x = [0; -1]. Keep the augmented
// matrix in shared memory for short histories, in the arena otherwise.
constexpr i64 kSharedDoubles = 32768 / sizeof(double);

i64 solve_words(i64 count) {
  const i64 m = count + 1;
  return m * (m + 1) <= kSharedDoubles ? m : m * (m + 1);
}

__device__ inline i64 slot(i64 first, i64 j, i64 history) {
  const i64 s = first + j;
  return s < history ? s : s - history;
}

__global__ LDFT_HIP_BOUNDS(128) void solve_pulay(const double* gram, i64 history, i64 first, i64 count,
                                               double* work) {
  extern __shared__ double shared[];
  __shared__ i64 pivot;
  const i64 t = threadIdx.x, step = blockDim.x, m = count + 1;
  double* a = m * (m + 1) <= kSharedDoubles ? shared : work;
  double* rhs = a + m * m;
  for (i64 idx = t; idx < m * (m + 1); idx += step) {
    const i64 i = idx % m, j = idx / m;
    if (j == m) {
      rhs[i] = i == count ? -1.0 : 0.0;
    } else if (i == count || j == count) {
      a[idx] = i == j ? 0.0 : -1.0;
    } else {
      // Each pair lives in the physical column of its newer member.
      // Read both triangles in chronological order, also after eviction.
      const i64 row = slot(first, i < j ? i : j, history);
      const i64 col = slot(first, i < j ? j : i, history);
      a[idx] = gram[row + col * history];
    }
  }
  __syncthreads();

  // Partial pivoting, including the constraint row. As in dgesv, only
  // an exact zero pivot signals singularity; do not regularise the Gram.
  for (i64 k = 0; k < m; ++k) {
    if (t == 0) {
      const double* col = a + k * m;
      i64 p = k;
      for (i64 i = k + 1; i < m; ++i)
        if (fabs(col[i]) > fabs(col[p])) p = i;
      pivot = col[p] == 0.0 ? -1 : p;
    }
    __syncthreads();
    if (pivot < 0) {
      if (t == 0) work[count] = 0.0;
      return;
    }
    if (pivot != k) {
      for (i64 j = k + t; j <= m; j += step) {
        double* col = a + j * m;
        const double tmp = col[k];
        col[k] = col[pivot];
        col[pivot] = tmp;
      }
    }
    __syncthreads();
    for (i64 i = k + 1 + t; i < m; i += step) {
      const double factor = a[i + k * m] / a[k + k * m];
      for (i64 j = k + 1; j <= m; ++j) a[i + j * m] -= factor * a[k + j * m];
    }
    __syncthreads();
  }
  for (i64 k = m - 1; k >= 0; --k) {
    if (t == 0) rhs[k] /= a[k + k * m];
    __syncthreads();
    for (i64 i = t; i < k; i += step) rhs[i] -= a[i + k * m] * rhs[k];
    __syncthreads();
  }
  for (i64 i = t; i < count; i += step) work[i] = rhs[i];
  if (t == 0) work[count] = 1.0;  // success flag in place of the Lagrange multiplier
}

}  // namespace

std::size_t ScfDiis::bytes(int n, int history) {
  const i64 nn = i64(n) * n, h = history;
  if (h == 1) return nn * sizeof(double) + 255;
  return (2 * h * nn + h * h + solve_words(h)) * sizeof(double) + 4 * 255;
}

ScfDiis::ScfDiis(Device& dev, Arena& storage, int n, int history)
    : dev_(dev), nn_(i64(n) * n), history_(history) {
  focks_ = storage.alloc<double>(history * nn_);
  if (history == 1) return;  // only the damping reference is needed
  errors_ = storage.alloc<double>(history * nn_);
  gram_ = storage.alloc<double>(i64(history) * history);
  work_ = storage.alloc<double>(solve_words(history));
}

void ScfDiis::mix(double* f, const double* residual, bool restart, bool extrapolate, double damping) {
  const i64 nn = nn_, h = history_;
  double* focks = focks_;
  double* errors = errors_;
  const double* prev = count_ && damping > 0.0 ? focks + (next_ ? next_ - 1 : h - 1) * nn : nullptr;
  if (restart) count_ = next_ = 0;
  const int now = next_;
  if (++next_ == history_) next_ = 0;
  if (count_ < history_) ++count_;
  const int count = count_, first = count == history_ ? next_ : 0;
  const bool solve = extrapolate && count > 1;
  double* saved = focks + now * nn;
  double* err = errors ? errors + now * nn : nullptr;
  parallel_for(dev_, nn, [=] __device__(i64 i) {
    double v = f[i];
    if (prev) {
      // Two separately rounded products, as in NativeRKS. prev may be
      // saved itself on a restart or with a one-entry history.
      v = __dmul_rn(1.0 - damping, v) + __dmul_rn(damping, prev[i]);
      if (!solve) f[i] = v;
    }
    saved[i] = v;
    if (err) err[i] = residual[i];
  });
  if (!err) return;

  // Active physical slots are [0,count), even when the ring is full.
  reduce_rows_tiled_k<1>(dev_, count, nn, [=] __device__(i64 j, i64 i, double* acc) {
    acc[0] += err[i] * errors[j * nn + i];
  }, gram_ + now * h);
  if (!solve) return;

  double* x = work_;
  const i64 m = i64(count) + 1;
  const std::size_t smem = m * (m + 1) <= kSharedDoubles ? m * (m + 1) * sizeof(double) : 0;
  solve_pulay<<<1, 128, smem, dev_.stream()>>>(gram_, h, first, count, x);
  LDFT_CUDA(gpuGetLastError());
  parallel_for(dev_, nn, [=] __device__(i64 i) {
    if (!x[count]) {
      f[i] = saved[i];
      return;
    }
    double v = x[0] * focks[first * nn + i];
    for (int j = 1; j < count; ++j) v = fma(x[j], focks[slot(first, j, h) * nn + i], v);
    f[i] = v;
  });
}

}  // namespace ldft::gto
