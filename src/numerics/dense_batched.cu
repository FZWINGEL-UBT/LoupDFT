#include "numerics/dense_batched.hpp"

#include <cublas_v2.h>
#include <cusolverDn.h>

#include <algorithm>
#include <vector>

#include "core/error.hpp"
#include "core/parallel_for.cuh"

namespace ldft {
namespace {

// Device array of pointers base + b * stride.
template <class T>
T** pointer_array(Device& dev, T* base, i64 stride, int batch) {
  T** p = dev.arena().alloc<T*>(batch);
  parallel_for(dev, batch, [=] __device__(i64 b) { p[b] = base + b * stride; });
  return p;
}

}  // namespace

int potrf_batched(Device& dev, c64* a, int n, int batch) {
  if (batch == 0 || n == 0) return 0;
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

void trsm_right_upper_batched(Device& dev, const c64* r, int n, int ldr, i64 stride_r, c64* x, int m, int ldx,
                              i64 stride_x, int batch) {
  if (batch == 0 || n == 0 || m == 0) return;
  ArenaScope scope(dev.arena());
  auto** rp = pointer_array(dev, const_cast<cuDoubleComplex*>(reinterpret_cast<const cuDoubleComplex*>(r)), stride_r,
                            batch);
  auto** xp = pointer_array(dev, reinterpret_cast<cuDoubleComplex*>(x), stride_x, batch);
  const cuDoubleComplex one = {1.0, 0.0};
  LDFT_LIB("cuBLAS", cublasZtrsmBatched(dev.blas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                        CUBLAS_DIAG_NON_UNIT, m, n, &one, rp, ldr, xp, ldx, batch));
}

void trsm_right_upper_batched(Device& dev, const c64* r, int n, int ldr, i64 stride_r, c32* x, int m, int ldx,
                              i64 stride_x, int batch) {
  if (batch == 0 || n == 0 || m == 0) return;
  ArenaScope scope(dev.arena());
  // compact single-precision copies of the factors, [batch][n * n]
  c32* rs = dev.arena().alloc<c32>(static_cast<i64>(batch) * n * n);
  const i64 nn = static_cast<i64>(n) * n;
  parallel_for(dev, batch * nn, [=] __device__(i64 i) {
    const i64 b = i / nn, e = i % nn;
    const i64 col = e / n, row = e % n;
    const c64 v = r[b * stride_r + col * ldr + row];
    rs[i] = c32{static_cast<float>(v.re), static_cast<float>(v.im)};
  });
  auto** rp = pointer_array(dev, reinterpret_cast<cuComplex*>(rs), nn, batch);
  auto** xp = pointer_array(dev, reinterpret_cast<cuComplex*>(x), stride_x, batch);
  const cuComplex one = {1.0f, 0.0f};
  LDFT_LIB("cuBLAS", cublasCtrsmBatched(dev.blas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                        CUBLAS_DIAG_NON_UNIT, m, n, &one, rp, n, xp, ldx, batch));
}

namespace {

void syev_real_chunk(Device& dev, c64* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  double* r = dev.arena().alloc<double>(static_cast<i64>(batch) * nn);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  int status = cusolverDnXsyevBatched_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                                 n, CUDA_R_64F, r, n, CUDA_R_64F, w, CUDA_R_64F, &wdev, &whost, batch);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " in cusolverDnXsyevBatched_bufferSize (real)");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  int* info = dev.arena().alloc<int>(batch);
  status = cusolverDnXsyevBatched(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_64F,
                                  r, n, CUDA_R_64F, w, CUDA_R_64F, bdev, wdev, whost ? bhost.data() : nullptr, whost,
                                  info, batch);
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in cusolverDnXsyevBatched (real)");
  std::vector<int> h(batch);
  dev.download(h.data(), info, batch * sizeof(int));
  for (int b = 0; b < batch; ++b)
    LDFT_REQUIRE(h[b] == 0, "dense eigensolver failed for matrix " << b << " of the batch (info " << h[b] << ")");
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { a[i] = c64{r[i], 0.0}; });
  dev.sync();  // r is scratch
}

}  // namespace

void heev_complex_chunk(Device& dev, c64* a, int n, double* w, int batch);

namespace {

void syev_single_chunk(Device& dev, c32* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  const i64 nn = static_cast<i64>(n) * n;
  float* r = dev.arena().alloc<float>(static_cast<i64>(batch) * nn);
  float* wf = dev.arena().alloc<float>(static_cast<i64>(batch) * n);
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { r[i] = a[i].re; });
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  int status = cusolverDnXsyevBatched_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                                 n, CUDA_R_32F, r, n, CUDA_R_32F, wf, CUDA_R_32F, &wdev, &whost, batch);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " in cusolverDnXsyevBatched_bufferSize (single)");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  int* info = dev.arena().alloc<int>(batch);
  status = cusolverDnXsyevBatched(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, CUDA_R_32F,
                                  r, n, CUDA_R_32F, wf, CUDA_R_32F, bdev, wdev, whost ? bhost.data() : nullptr, whost,
                                  info, batch);
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in cusolverDnXsyevBatched (single)");
  std::vector<int> h(batch);
  dev.download(h.data(), info, batch * sizeof(int));
  for (int b = 0; b < batch; ++b)
    LDFT_REQUIRE(h[b] == 0, "dense eigensolver failed for matrix " << b << " of the batch (info " << h[b] << ")");
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 i) { a[i] = c32{r[i], 0.0f}; });
  parallel_for(dev, static_cast<i64>(batch) * n, [=] __device__(i64 i) { w[i] = static_cast<double>(wf[i]); });
  dev.sync();  // r and wf are scratch
}

}  // namespace

void syev_single_batched(Device& dev, c32* a, int n, double* w, int batch) {
  if (batch == 0 || n == 0) return;
  ScopedTimer timer(dev, "dense eigensolver (single)");
  const i64 nn = static_cast<i64>(n) * n;
  for (int b0 = 0; b0 < batch; b0 += kHeevChunk)
    syev_single_chunk(dev, a + b0 * nn, n, w + static_cast<i64>(b0) * n, std::min(kHeevChunk, batch - b0));
}

std::size_t heev_workspace_bound(int n, int batch) {
  const std::size_t per = (3u << 19) + static_cast<std::size_t>(700) * n * n;  // 1.5 MiB + 700 B per element
  return static_cast<std::size_t>(std::min(batch, kHeevChunk)) * per;
}

void heev_batched(Device& dev, c64* a, int n, double* w, int batch, bool real_valued) {
  if (batch == 0 || n == 0) return;
  ScopedTimer timer(dev, "dense eigensolver");
  const i64 nn = static_cast<i64>(n) * n;
  for (int b0 = 0; b0 < batch; b0 += kHeevChunk) {
    const int nb = std::min(kHeevChunk, batch - b0);
    if (real_valued) syev_real_chunk(dev, a + b0 * nn, n, w + static_cast<i64>(b0) * n, nb);
    else heev_complex_chunk(dev, a + b0 * nn, n, w + static_cast<i64>(b0) * n, nb);
  }
}

namespace {

// one real symmetric matrix (stored complex): method 1 all pairs, 2 the nlowest lowest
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

}  // namespace

void heev_lowest(Device& dev, c64* a, int n, double* w, int batch, bool real_valued, int nlowest, int method) {
  if (method == 0 || !real_valued) {
    heev_batched(dev, a, n, w, batch, real_valued);
    return;
  }
  if (batch == 0 || n == 0) return;
  ScopedTimer timer(dev, "dense eigensolver");
  const i64 nn = static_cast<i64>(n) * n;
  for (int b = 0; b < batch; ++b) syev_real_one(dev, a + b * nn, n, w + static_cast<i64>(b) * n, nlowest, method);
}

void heev_complex_chunk(Device& dev, c64* a, int n, double* w, int batch) {
  ArenaScope scope(dev.arena());
  cusolverDnParams_t params = nullptr;
  LDFT_LIB("cuSOLVER", cusolverDnCreateParams(&params));
  std::size_t wdev = 0, whost = 0;
  int status = cusolverDnXsyevBatched_bufferSize(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                                 n, CUDA_C_64F, a, n, CUDA_R_64F, w, CUDA_C_64F, &wdev, &whost, batch);
  if (status != 0) {
    cusolverDnDestroyParams(params);
    LDFT_FAIL("cuSOLVER status " << status << " in cusolverDnXsyevBatched_bufferSize");
  }
  void* bdev = dev.arena().alloc_bytes(wdev > 0 ? wdev : 256);
  std::vector<char> bhost(whost);
  int* info = dev.arena().alloc<int>(batch);
  status = cusolverDnXsyevBatched(dev.solver(), params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, CUDA_C_64F,
                                  a, n, CUDA_R_64F, w, CUDA_C_64F, bdev, wdev, whost ? bhost.data() : nullptr, whost,
                                  info, batch);
  cusolverDnDestroyParams(params);
  LDFT_REQUIRE(status == 0, "cuSOLVER status " << status << " in cusolverDnXsyevBatched");
  std::vector<int> h(batch);
  dev.download(h.data(), info, batch * sizeof(int));
  for (int b = 0; b < batch; ++b)
    LDFT_REQUIRE(h[b] == 0, "dense eigensolver failed for matrix " << b << " of the batch (info " << h[b] << ")");
}

}  // namespace ldft
