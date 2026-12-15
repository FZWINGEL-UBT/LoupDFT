// Layer 1 (numerics): dense_solver.hpp on rocSOLVER (the HIP build, PLAN.md section 13).
//
// rocSOLVER takes a rocBLAS handle (Device::solver() in the HIP build) and takes its device work memory from
// that handle (rocBLAS's own pool, grown on demand), not from the arena; the tridiagonal off-diagonals E it
// asks for come from the arena. Hardware validation is pending (see PLAN.md 13.5).
#if defined(LDFT_HIP)
#include "numerics/dense_solver.hpp"

#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#include <vector>

#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"

namespace ldft::dense_solver {
namespace {

// POTRF and TRTRI report a failing leading minor or diagonal in 1..n. A malformed status
// is a backend error, not a rank deficiency the caller can repair by changing its subspace.
int failed_factors(Device& dev, const rocblas_int* info, int batch, int n) {
  std::vector<rocblas_int> h(batch);
  dev.download(h.data(), info, batch * sizeof(rocblas_int));
  int bad = 0;
  for (int b = 0; b < batch; ++b) {
    LDFT_REQUIRE(h[b] >= 0 && h[b] <= n,
                 "rocSOLVER: invalid factorisation info " << h[b] << " for matrix " << b << " of order " << n);
    bad += h[b] != 0;
  }
  return bad;
}

void require_all(Device& dev, const rocblas_int* info, int batch) {
  std::vector<rocblas_int> h(batch);
  dev.download(h.data(), info, batch * sizeof(rocblas_int));
  for (int b = 0; b < batch; ++b)
    LDFT_REQUIRE(h[b] == 0, "dense eigensolver failed for matrix " << b << " of the batch (info " << h[b] << ")");
}

}  // namespace

int potrf_batched(Device& dev, c64* a, int n, int batch) {
  ArenaScope scope(dev.arena());
  auto** ptrs = pointer_array(dev, reinterpret_cast<rocblas_double_complex*>(a), static_cast<i64>(n) * n, batch);
  rocblas_int* info = dev.arena().alloc<rocblas_int>(batch);
  LDFT_LIB("rocSOLVER", rocsolver_zpotrf_batched(dev.solver(), rocblas_fill_upper, n, ptrs, n, info, batch));
  return failed_factors(dev, info, batch, n);
}

int cholesky_inverse_each(Device& dev, c64* a, int n, int batch, bool real_valued, c64* inv) {
  const i64 nn = static_cast<i64>(n) * n;
  ArenaScope scope(dev.arena());
  double* r = real_valued ? dev.arena().alloc<double>(nn) : nullptr;
  rocblas_int* info = dev.arena().alloc<rocblas_int>(1);
  rocblas_handle h = dev.solver();
  int bad = 0;
  for (int b = 0; b < batch; ++b) {
    c64* ab = a + b * nn;
    c64* ib = inv + b * nn;
    if (real_valued) {
      parallel_for(dev, nn, [=] __device__(i64 i) { r[i] = ab[i].re; });
      LDFT_LIB("rocSOLVER", rocsolver_dpotrf(h, rocblas_fill_upper, n, r, n, info));
    } else {
      LDFT_LIB("rocSOLVER",
               rocsolver_zpotrf(h, rocblas_fill_upper, n, reinterpret_cast<rocblas_double_complex*>(ab), n, info));
    }
    if (failed_factors(dev, info, 1, n)) {
      ++bad;
      continue;
    }
    // the factor into its place, its upper triangle into the inverse's, inverted there
    if (real_valued) {
      parallel_for(dev, nn, [=] __device__(i64 i) { ab[i] = c64{r[i], 0.0}; });
      LDFT_LIB("rocSOLVER", rocsolver_dtrtri(h, rocblas_fill_upper, rocblas_diagonal_non_unit, n, r, n, info));
    } else {
      parallel_for(dev, nn, [=] __device__(i64 i) { ib[i] = i % n <= i / n ? ab[i] : c64{0.0, 0.0}; });
      LDFT_LIB("rocSOLVER", rocsolver_ztrtri(h, rocblas_fill_upper, rocblas_diagonal_non_unit, n,
                                             reinterpret_cast<rocblas_double_complex*>(ib), n, info));
    }
    if (failed_factors(dev, info, 1, n)) {
      ++bad;
      continue;
    }
    if (real_valued) parallel_for(dev, nn, [=] __device__(i64 i) { ib[i] = c64{i % n <= i / n ? r[i] : 0.0, 0.0}; });
  }
  dev.sync();  // r is scratch
  return bad;
}

void syev_real_chunk(Device& dev, c64* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  double* r = dev.arena().alloc<double>(static_cast<i64>(batch) * nn);
  double* e = dev.arena().alloc<double>(static_cast<i64>(batch) * n);
  rocblas_int* info = dev.arena().alloc<rocblas_int>(batch);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  LDFT_LIB("rocSOLVER", rocsolver_dsyevd_strided_batched(dev.solver(), rocblas_evect_original, rocblas_fill_upper, n,
                                                         r, n, nn, w, n, e, n, info, batch));
  require_all(dev, info, batch);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { a[i] = c64{r[i], 0.0}; });
  dev.sync();  // r and e are scratch
}

void syev_single_chunk(Device& dev, c32* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  float* r = dev.arena().alloc<float>(static_cast<i64>(batch) * nn);
  float* wf = dev.arena().alloc<float>(static_cast<i64>(batch) * n);
  float* e = dev.arena().alloc<float>(static_cast<i64>(batch) * n);
  rocblas_int* info = dev.arena().alloc<rocblas_int>(batch);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  LDFT_LIB("rocSOLVER", rocsolver_ssyevd_strided_batched(dev.solver(), rocblas_evect_original, rocblas_fill_upper, n,
                                                         r, n, nn, wf, n, e, n, info, batch));
  require_all(dev, info, batch);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { a[i] = c32{r[i], 0.0f}; });
  parallel_for(dev, static_cast<i64>(batch) * n, [=] __device__(i64 i) { w[i] = static_cast<double>(wf[i]); });
  dev.sync();  // r, wf and e are scratch
}

void heev_complex_chunk(Device& dev, c64* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  double* e = dev.arena().alloc<double>(static_cast<i64>(batch) * n);
  rocblas_int* info = dev.arena().alloc<rocblas_int>(batch);
  LDFT_LIB("rocSOLVER", rocsolver_zheevd_strided_batched(dev.solver(), rocblas_evect_original, rocblas_fill_upper, n,
                                                         reinterpret_cast<rocblas_double_complex*>(a), n, nn, w, n, e,
                                                         n, info, batch));
  require_all(dev, info, batch);
  dev.sync();  // e is scratch
}

void syev_real_one(Device& dev, c64* a, int n, double* w, int nlowest, int method) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  double* r = dev.arena().alloc<double>(nn);
  rocblas_int* info = dev.arena().alloc<rocblas_int>(1);
  parallel_for(dev, nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  const bool range = method == 2 && nlowest > 0 && nlowest < n;
  if (range) {
    // the nlowest lowest pairs (divide and conquer, as cuSOLVER's syevdx); the vectors land in z
    double* z = dev.arena().alloc<double>(static_cast<i64>(n) * nlowest);
    rocblas_int* nev = dev.arena().alloc<rocblas_int>(1);
    LDFT_LIB("rocSOLVER", rocsolver_dsyevdx(dev.solver(), rocblas_evect_original, rocblas_erange_index,
                                            rocblas_fill_upper, n, r, n, 0.0, 0.0, 1, nlowest, nev, w, z, n, info));
    rocblas_int found = 0;
    dev.download(&found, nev, sizeof(found));
    require_all(dev, info, 1);
    LDFT_REQUIRE(found == nlowest, "the eigensolver found " << found << " of " << nlowest << " pairs");
    const i64 kept = static_cast<i64>(nlowest) * n;
    parallel_for(dev, nn, [=] __device__(i64 i) { a[i] = c64{i < kept ? z[i] : 0.0, 0.0}; });
  } else {
    double* e = dev.arena().alloc<double>(n);
    LDFT_LIB("rocSOLVER", rocsolver_dsyevd(dev.solver(), rocblas_evect_original, rocblas_fill_upper, n, r, n, w, e,
                                           info));
    require_all(dev, info, 1);
    parallel_for(dev, nn, [=] __device__(i64 i) { a[i] = c64{r[i], 0.0}; });
  }
  dev.sync();  // r is scratch
}

// rocSOLVER needs no work array of the caller's beyond the off-diagonals E (n doubles).
int sygvd_lower_lwork(Device&, int n, double*, double*, double*) { return n > 0 ? n : 1; }

void sygvd_lower(Device& dev, int n, double* a, double* b, double* w, double* work, int lwork, int* info) {
  LDFT_REQUIRE(lwork >= n, "sygvd: work array too small");
  static_assert(sizeof(rocblas_int) == sizeof(int), "rocblas_int is a 32-bit int (no ILP64 build)");
  LDFT_LIB("rocSOLVER", rocsolver_dsygvd(dev.solver(), rocblas_eform_ax, rocblas_evect_original, rocblas_fill_lower,
                                         n, a, n, b, n, w, work, reinterpret_cast<rocblas_int*>(info)));
}

int potrf_real(Device& dev, double* a, int n) {
  ArenaScope scope(dev.arena());
  rocblas_int* info = dev.arena().alloc<rocblas_int>(1);
  LDFT_LIB("rocSOLVER", rocsolver_dpotrf(dev.solver(), rocblas_fill_upper, n, a, n, info));
  rocblas_int h = 0;
  dev.download(&h, info, sizeof(rocblas_int));
  return static_cast<int>(h);
}

void potrs_right_real(Device& dev, const double* u, int n, int m, double* b) {
  if (n <= 0 || m <= 0) return;
  const double one = 1.0;
  LDFT_LIB("rocBLAS", rocblas_dtrsm(dev.solver(), rocblas_side_right, rocblas_fill_upper, rocblas_operation_none,
                                    rocblas_diagonal_non_unit, m, n, &one, u, n, b, m));
  LDFT_LIB("rocBLAS", rocblas_dtrsm(dev.solver(), rocblas_side_right, rocblas_fill_upper, rocblas_operation_transpose,
                                    rocblas_diagonal_non_unit, m, n, &one, u, n, b, m));
}

int cholesky_upper_inv_real(Device& dev, double* a, int n) {
  if (n <= 0) return 0;
  ArenaScope scope(dev.arena());
  rocblas_int* info = dev.arena().alloc<rocblas_int>(1);
  LDFT_LIB("rocSOLVER", rocsolver_dpotrf(dev.solver(), rocblas_fill_upper, n, a, n, info));
  if (failed_factors(dev, info, 1, n)) return 1;
  LDFT_LIB("rocSOLVER", rocsolver_dtrtri(dev.solver(), rocblas_fill_upper, rocblas_diagonal_non_unit, n, a, n, info));
  if (failed_factors(dev, info, 1, n)) return 1;
  const i64 nn = static_cast<i64>(n) * n;
  parallel_for(dev, nn, [=] __device__(i64 i) {
    if (i % n > i / n) a[i] = 0.0;
  });
  return 0;
}

void trtri_real(Device& dev, double* a, int n) {
  ArenaScope scope(dev.arena());
  rocblas_int* info = dev.arena().alloc<rocblas_int>(1);
  LDFT_LIB("rocSOLVER", rocsolver_dtrtri(dev.solver(), rocblas_fill_upper, rocblas_diagonal_non_unit, n, a, n, info));
  rocblas_int status;
  dev.download(&status, info, sizeof(status));
  LDFT_REQUIRE(status == 0, "real trtri failed (info " << status << ")");
}

static void syevd_one(Device& dev, void* a, int n, double* w, bool real, rocblas_evect mode) {
  ArenaScope scope(dev.arena());
  double* e = dev.arena().alloc<double>(n > 0 ? n : 1);
  rocblas_int* info = dev.arena().alloc<rocblas_int>(1);
  if (real)
    LDFT_LIB("rocSOLVER", rocsolver_dsyevd(dev.solver(), mode, rocblas_fill_upper, n, static_cast<double*>(a), n,
                                          w, e, info));
  else
    LDFT_LIB("rocSOLVER", rocsolver_zheevd(dev.solver(), mode, rocblas_fill_upper, n,
                                          static_cast<rocblas_double_complex*>(a), n, w, e, info));
  require_all(dev, info, 1);
}

void syevd_real(Device& dev, double* a, int n, double* w) {
  syevd_one(dev, a, n, w, true, rocblas_evect_original);
}

std::size_t eigvals_bytes(Device&, void*, int n, double*, bool) {
  return (n > 0 ? n : 1) * sizeof(double) + 2 * 255 + sizeof(rocblas_int);
}

void eigvals(Device& dev, void* a, int n, double* w, bool real) {
  syevd_one(dev, a, n, w, real, rocblas_evect_none);
}

void polar_real(Device& dev, double* a, int n, double* rotation) {
  ArenaScope scope(dev.arena());
  double* vt = dev.arena().alloc<double>(static_cast<i64>(n) * n);
  rocblas_int* info = dev.arena().alloc<rocblas_int>(1);
  // Overwrite a with U. The n singular values and n-1 off-diagonals fit in rotation until the product.
  LDFT_LIB("rocSOLVER", rocsolver_dgesvd(dev.solver(), rocblas_svect_overwrite, rocblas_svect_all, n, n, a, n,
                                         rotation, nullptr, n, vt, n, rotation + n, rocblas_inplace, info));
  finish_polar(dev, a, vt, n, rotation, info);
}

}  // namespace ldft::dense_solver
#endif
