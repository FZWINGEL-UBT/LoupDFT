// Layer 1 (numerics): dense_solver.hpp on cuSOLVER (the CUDA build). The code is the one numerics/
// dense_batched.cu held before the ROCm port, moved unchanged (PLAN.md section 13).
#if !defined(LDFT_HIP)
#include "numerics/dense_solver.hpp"

#include <cusolverDn.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"

namespace ldft::dense_solver {

int potrf_batched(Device& dev, c64* a, int n, int batch) {
  ArenaScope scope(dev.arena());
  auto** ptrs = pointer_array(dev, reinterpret_cast<cuDoubleComplex*>(a), static_cast<i64>(n) * n, batch);
  int* info = dev.arena().alloc<int>(batch);
  LDFT_LIB("cuSOLVER", cusolverDnZpotrfBatched(dev.solver(), CUBLAS_FILL_MODE_UPPER, n, ptrs, n, info, batch));
  std::vector<int> h(batch);
  dev.download(h.data(), info, batch * sizeof(int));
  int bad = 0;
  for (int v : h) bad += (v != 0);
  return bad;
}

int cholesky_inverse_each(Device& dev, c64* a, int n, int batch, bool real_valued, c64* inv) {
  const i64 nn = static_cast<i64>(n) * n;
  ArenaScope scope(dev.arena());
  const cudaDataType type = real_valued ? CUDA_R_64F : CUDA_C_64F;
  double* r = real_valued ? dev.arena().alloc<double>(nn) : nullptr;
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t pdev = 0, phost = 0, tdev = 0, thost = 0;
  void* probe = real_valued ? static_cast<void*>(r) : static_cast<void*>(a);
  int status = cusolverDnXpotrf_bufferSize(dev.solver(), params, CUBLAS_FILL_MODE_UPPER, n, type, probe, n, type, &pdev,
                                           &phost);
  if (status == 0)
    status = cusolverDnXtrtri_bufferSize(dev.solver(), CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT, n, type, probe, n,
                                         &tdev, &thost);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " sizing the Cholesky factorisation");
  }
  const std::size_t wdev = std::max<std::size_t>({pdev, tdev, 256});
  void* bdev = dev.arena().alloc_bytes(wdev);
  std::vector<char> bhost(std::max<std::size_t>({phost, thost, 8}));
  int* info = dev.arena().alloc<int>(1);
  int bad = 0;
  for (int b = 0; b < batch && status == 0; ++b) {
    c64* ab = a + b * nn;
    c64* ib = inv + b * nn;
    void* mat = ab;
    if (real_valued) {
      parallel_for(dev, nn, [=] __device__(i64 i) { r[i] = ab[i].re; });
      mat = r;
    }
    status = cusolverDnXpotrf(dev.solver(), params, CUBLAS_FILL_MODE_UPPER, n, type, mat, n, type, bdev, wdev,
                              bhost.data(), bhost.size(), info);
    if (status != 0) break;
    int h = 0;
    dev.download(&h, info, sizeof(int));
    if (h != 0) {
      ++bad;
      continue;
    }
    // the factor into its place, its upper triangle into the inverse's, inverted there
    void* target = ib;
    if (real_valued) {
      parallel_for(dev, nn, [=] __device__(i64 i) { ab[i] = c64{r[i], 0.0}; });
      target = r;
    } else {
      parallel_for(dev, nn, [=] __device__(i64 i) { ib[i] = i % n <= i / n ? ab[i] : c64{0.0, 0.0}; });
    }
    status = cusolverDnXtrtri(dev.solver(), CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT, n, type, target, n, bdev, wdev,
                              bhost.data(), bhost.size(), info);
    if (status != 0) break;
    dev.download(&h, info, sizeof(int));
    if (h != 0) {
      ++bad;
      continue;
    }
    if (real_valued) parallel_for(dev, nn, [=] __device__(i64 i) { ib[i] = c64{i % n <= i / n ? r[i] : 0.0, 0.0}; });
  }
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in the Cholesky factorisation");
  dev.sync();  // r is scratch
  return bad;
}

void syev_real_chunk(Device& dev, c64* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  double* r = dev.arena().alloc<double>(static_cast<i64>(batch) * nn);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  const bool use_dc = batch == 1 || (n >= 256 && batch <= 6);
  int status = use_dc
                   ? cusolverDnXsyevd_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                                 n, CUDA_R_64F, r, n, CUDA_R_64F, w, CUDA_R_64F, &wdev, &whost)
                   : cusolverDnXsyevBatched_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR,
                                                       CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, r, n, CUDA_R_64F, w,
                                                       CUDA_R_64F, &wdev, &whost, batch);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " sizing real eigensolver");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  int* info = dev.arena().alloc<int>(batch);
  if (use_dc) {
    for (int b = 0; b < batch && status == 0; ++b)
      status = cusolverDnXsyevd(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F,
                                r + b * nn, n, CUDA_R_64F, w + static_cast<i64>(b) * n, CUDA_R_64F, bdev, wdev,
                                whost ? bhost.data() : nullptr, whost, info + b);
  } else {
    status = cusolverDnXsyevBatched(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n,
                                    CUDA_R_64F, r, n, CUDA_R_64F, w, CUDA_R_64F, bdev, wdev,
                                    whost ? bhost.data() : nullptr, whost, info, batch);
  }
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in real eigensolver");
  std::vector<int> h(batch);
  dev.download(h.data(), info, batch * sizeof(int));
  for (int b = 0; b < batch; ++b)
    LDFT_REQUIRE(h[b] == 0, "dense eigensolver failed for matrix " << b << " of the batch (info " << h[b] << ")");
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { a[i] = c64{r[i], 0.0}; });
  dev.sync();  // r is scratch
}


void syev_single_chunk(Device& dev, c32* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  float* r = dev.arena().alloc<float>(static_cast<i64>(batch) * nn);
  float* wf = dev.arena().alloc<float>(static_cast<i64>(batch) * n);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  const bool use_dc = batch == 1 || (n >= 256 && batch <= 6);
  int status = use_dc
                   ? cusolverDnXsyevd_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                                 n, CUDA_R_32F, r, n, CUDA_R_32F, wf, CUDA_R_32F, &wdev, &whost)
                   : cusolverDnXsyevBatched_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR,
                                                       CUBLAS_FILL_MODE_UPPER, n, CUDA_R_32F, r, n, CUDA_R_32F, wf,
                                                       CUDA_R_32F, &wdev, &whost, batch);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " sizing single real eigensolver");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  int* info = dev.arena().alloc<int>(batch);
  if (use_dc) {
    for (int b = 0; b < batch && status == 0; ++b)
      status = cusolverDnXsyevd(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_32F,
                                r + b * nn, n, CUDA_R_32F, wf + static_cast<i64>(b) * n, CUDA_R_32F, bdev, wdev,
                                whost ? bhost.data() : nullptr, whost, info + b);
  } else {
    status = cusolverDnXsyevBatched(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n,
                                    CUDA_R_32F, r, n, CUDA_R_32F, wf, CUDA_R_32F, bdev, wdev,
                                    whost ? bhost.data() : nullptr, whost, info, batch);
  }
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in single real eigensolver");
  std::vector<int> h(batch);
  dev.download(h.data(), info, batch * sizeof(int));
  for (int b = 0; b < batch; ++b)
    LDFT_REQUIRE(h[b] == 0, "dense eigensolver failed for matrix " << b << " of the batch (info " << h[b] << ")");
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { a[i] = c32{r[i], 0.0f}; });
  parallel_for(dev, static_cast<i64>(batch) * n, [=] __device__(i64 i) { w[i] = static_cast<double>(wf[i]); });
  dev.sync();  // r and wf are scratch
}

void syev_real_one(Device& dev, c64* a, int n, double* w, int nlowest, int method) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  double* r = dev.arena().alloc<double>(nn);
  parallel_for(dev, nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  int* info = dev.arena().alloc<int>(1);
  const bool range = method == 2 && nlowest > 0 && nlowest < n;
  double vl = 0.0, vu = 0.0;
  int64_t found = 0;
  int status;
  if (range)
    status = cusolverDnXsyevdx_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I,
                                          CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, r, n, &vl, &vu, 1, nlowest, &found,
                                          CUDA_R_64F, w, CUDA_R_64F, &wdev, &whost);
  else
    status = cusolverDnXsyevd_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n,
                                         CUDA_R_64F, r, n, CUDA_R_64F, w, CUDA_R_64F, &wdev, &whost);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " sizing the single-matrix eigensolver");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  if (range)
    status = cusolverDnXsyevdx(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I,
                               CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, r, n, &vl, &vu, 1, nlowest, &found, CUDA_R_64F, w,
                               CUDA_R_64F, bdev, wdev, whost ? bhost.data() : nullptr, whost, info);
  else
    status = cusolverDnXsyevd(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, r,
                              n, CUDA_R_64F, w, CUDA_R_64F, bdev, wdev, whost ? bhost.data() : nullptr, whost, info);
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in the single-matrix eigensolver");
  int h = 0;
  dev.download(&h, info, sizeof(int));
  LDFT_REQUIRE(h == 0, "the single-matrix eigensolver failed (info " << h << ")");
  LDFT_REQUIRE(!range || found == nlowest, "the eigensolver found " << found << " of " << nlowest << " pairs");
  const i64 kept = range ? static_cast<i64>(nlowest) * n : nn;
  parallel_for(dev, nn, [=] __device__(i64 i) { a[i] = c64{i < kept ? r[i] : 0.0, 0.0}; });
  dev.sync();  // r is scratch
}


void heev_complex_chunk(Device& dev, c64* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  // At orders 256-512 on A100, the batched Hermitian solver wins
  // with four or more matrices (e.g. five k-points per rank).
  const bool use_dc = batch == 1 || (n >= 256 && batch <= (n <= 512 ? 3 : 6));
  int status = use_dc
                   ? cusolverDnXsyevd_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                                 n, CUDA_C_64F, a, n, CUDA_R_64F, w, CUDA_C_64F, &wdev, &whost)
                   : cusolverDnXsyevBatched_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR,
                                                       CUBLAS_FILL_MODE_UPPER, n, CUDA_C_64F, a, n, CUDA_R_64F, w,
                                                       CUDA_C_64F, &wdev, &whost, batch);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " sizing complex eigensolver");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  int* info = dev.arena().alloc<int>(batch);
  if (use_dc) {
    for (int b = 0; b < batch && status == 0; ++b)
      status = cusolverDnXsyevd(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, CUDA_C_64F,
                                a + b * nn, n, CUDA_R_64F, w + static_cast<i64>(b) * n, CUDA_C_64F, bdev, wdev,
                                whost ? bhost.data() : nullptr, whost, info + b);
  } else {
    status = cusolverDnXsyevBatched(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n,
                                    CUDA_C_64F, a, n, CUDA_R_64F, w, CUDA_C_64F, bdev, wdev,
                                    whost ? bhost.data() : nullptr, whost, info, batch);
  }
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in complex eigensolver");
  std::vector<int> h(batch);
  dev.download(h.data(), info, batch * sizeof(int));
  for (int b = 0; b < batch; ++b)
    LDFT_REQUIRE(h[b] == 0, "dense eigensolver failed for matrix " << b << " of the batch (info " << h[b] << ")");
}

int sygvd_lower_lwork(Device& dev, int n, double* a, double* b, double* w) {
  int lwork = 0;
  LDFT_LIB("sygvd query", cusolverDnDsygvd_bufferSize(dev.solver(), CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                                      CUBLAS_FILL_MODE_LOWER, n, a, n, b, n, w, &lwork));
  return lwork;
}

void sygvd_lower(Device& dev, int n, double* a, double* b, double* w, double* work, int lwork, int* info) {
  LDFT_LIB("sygvd", cusolverDnDsygvd(dev.solver(), CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR,
                                     CUBLAS_FILL_MODE_LOWER, n, a, n, b, n, w, work, lwork, info));
}

int potrf_real(Device& dev, double* a, int n) {
  ArenaScope scope(dev.arena());
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  int status = cusolverDnXpotrf_bufferSize(dev.solver(), params, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, a, n,
                                           CUDA_R_64F, &wdev, &whost);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " sizing real potrf");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost > 0 ? whost : 8);
  int* info = dev.arena().alloc<int>(1);
  status = cusolverDnXpotrf(dev.solver(), params, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, a, n, CUDA_R_64F, bdev, wdev,
                            bhost.data(), whost, info);
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in real potrf");
  int h = 0;
  dev.download(&h, info, sizeof(int));
  return h;
}

void potrs_right_real(Device& dev, const double* u, int n, int m, double* b) {
  if (n <= 0 || m <= 0) return;
  const double one = 1.0;
  // Solve Y U = B  => Y = B U^-1, then Z U^T = Y => Z = B U^-1 U^-T = B (U^T U)^-1.
  LDFT_LIB("cuBLAS", cublasDtrsm(dev.blas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                 CUBLAS_DIAG_NON_UNIT, m, n, &one, u, n, b, m));
  LDFT_LIB("cuBLAS", cublasDtrsm(dev.blas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                 CUBLAS_DIAG_NON_UNIT, m, n, &one, u, n, b, m));
}

int cholesky_upper_inv_real(Device& dev, double* a, int n) {
  if (n <= 0) return 0;
  ArenaScope scope(dev.arena());
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t pdev = 0, phost = 0, tdev = 0, thost = 0;
  int status = cusolverDnXpotrf_bufferSize(dev.solver(), params, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, a, n,
                                           CUDA_R_64F, &pdev, &phost);
  if (status == 0)
    status = cusolverDnXtrtri_bufferSize(dev.solver(), CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT, n, CUDA_R_64F, a, n,
                                         &tdev, &thost);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " sizing real cholesky inverse");
  }
  const std::size_t wdev = std::max<std::size_t>({pdev, tdev, 256});
  void* bdev = dev.arena().alloc_bytes(wdev);
  std::vector<char> bhost(std::max<std::size_t>({phost, thost, 8}));
  int* info = dev.arena().alloc<int>(1);
  status = cusolverDnXpotrf(dev.solver(), params, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F, a, n, CUDA_R_64F, bdev, wdev,
                            bhost.data(), phost, info);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " in real cholesky inverse (potrf)");
  }
  int h = 0;
  dev.download(&h, info, sizeof(int));
  if (h != 0) {
    cusolverDnDestroyParams(params);
    return h;
  }
  status = cusolverDnXtrtri(dev.solver(), CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT, n, CUDA_R_64F, a, n, bdev, wdev,
                            bhost.data(), thost, info);
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in real cholesky inverse (trtri)");
  dev.download(&h, info, sizeof(int));
  if (h != 0) return h;
  const i64 nn = static_cast<i64>(n) * n;
  parallel_for(dev, nn, [=] __device__(i64 i) {
    if (i % n > i / n) a[i] = 0.0;
  });
  return 0;
}

void trtri_real(Device& dev, double* a, int n) {
  ArenaScope scope(dev.arena());
  std::size_t wdev = 0, whost = 0;
  LDFT_LIB("cuSOLVER", cusolverDnXtrtri_bufferSize(dev.solver(), CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT,
                                                   n, CUDA_R_64F, a, n, &wdev, &whost));
  void* work = dev.arena().alloc_bytes(std::max<std::size_t>(wdev, 256));
  std::vector<char> host(whost);
  int* info = dev.arena().alloc<int>(1);
  LDFT_LIB("cuSOLVER", cusolverDnXtrtri(dev.solver(), CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT, n,
                                        CUDA_R_64F, a, n, work, wdev, host.data(), whost, info));
  int status;
  dev.download(&status, info, sizeof(status));
  LDFT_REQUIRE(status == 0, "real trtri failed (info " << status << ")");
}

static std::size_t syevd_one(Device& dev, void* a, int n, double* w, cudaDataType type, cusolverEigMode_t mode,
                             bool query) {
  ArenaScope scope(dev.arena());
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  int status = cusolverDnXsyevd_bufferSize(dev.solver(), params, mode, CUBLAS_FILL_MODE_UPPER, n, type, a, n,
                                           CUDA_R_64F, w, type, &wdev, &whost);
  if (status != 0 || query) {
    cusolverDnDestroyParams(params);
    LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " sizing syevd");
    return (wdev ? wdev : 256) + 2 * 255 + sizeof(int);
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  int* info = dev.arena().alloc<int>(1);
  status = cusolverDnXsyevd(dev.solver(), params, mode, CUBLAS_FILL_MODE_UPPER, n, type, a, n, CUDA_R_64F, w,
                            type, bdev, wdev, whost ? bhost.data() : nullptr, whost, info);
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in syevd");
  int h = 0;
  dev.download(&h, info, sizeof(int));
  LDFT_REQUIRE(h == 0, "syevd failed (info " << h << ")");
  return 0;
}

void syevd_real(Device& dev, double* a, int n, double* w) {
  syevd_one(dev, a, n, w, CUDA_R_64F, CUSOLVER_EIG_MODE_VECTOR, false);
}

std::size_t eigvals_bytes(Device& dev, void* a, int n, double* w, bool real) {
  return syevd_one(dev, a, n, w, real ? CUDA_R_64F : CUDA_C_64F, CUSOLVER_EIG_MODE_NOVECTOR, true);
}

void eigvals(Device& dev, void* a, int n, double* w, bool real) {
  syevd_one(dev, a, n, w, real ? CUDA_R_64F : CUDA_C_64F, CUSOLVER_EIG_MODE_NOVECTOR, false);
}

void polar_real(Device& dev, double* a, int n, double* rotation) {
  ArenaScope scope(dev.arena());
  int lwork = 0;
  LDFT_LIB("cuSOLVER", cusolverDnDgesvd_bufferSize(dev.solver(), n, n, &lwork));
  double* work = dev.arena().alloc<double>(lwork);
  double* vt = dev.arena().alloc<double>(static_cast<i64>(n) * n);
  int* info = dev.arena().alloc<int>(1);
  // 'O' puts U in a. The first column of rotation can hold the unneeded singular values.
  LDFT_LIB("cuSOLVER", cusolverDnDgesvd(dev.solver(), 'O', 'A', n, n, a, n, rotation, a, n, vt, n, work, lwork,
                                       nullptr, info));
  finish_polar(dev, a, vt, n, rotation, info);
}

}  // namespace ldft::dense_solver
#endif
