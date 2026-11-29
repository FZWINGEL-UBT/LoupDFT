#include "numerics/dense_batched.hpp"

#include <cublas_v2.h>
#include <cusolverDn.h>

#include <algorithm>
#include <complex>
#include <limits>
#include <vector>

#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/host_lapack.hpp"

namespace ldft {
namespace {

// Device array of pointers base + b * stride.
template <class T>
T** pointer_array(Device& dev, T* base, i64 stride, int batch) {
  T** p = dev.arena().alloc<T*>(batch);
  parallel_for(dev, batch, [=] __device__(i64 b) { p[b] = base + b * stride; });
  return p;
}

// Small eigenproblems on the host (host_lapack.hpp): the matrices come down, LAPACK solves them one after
// another, eigenvectors and eigenvalues go back. Columns from keep on are zeroed (heev_lowest's contract).
// false: no library, or the batch is too large; the caller takes its GPU path.
template <class R>
bool host_eig(Device& dev, Cplx<R>* a, int n, double* w, int batch, bool real_valued, int keep) {
  if (!host_lapack::use(n, batch)) return false;
  ScopedTimer timer(dev, "host LAPACK eigensolver");
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  std::vector<Cplx<R>> h(nn * batch);
  std::vector<double> ev(static_cast<std::size_t>(n) * batch);
  dev.download(h.data(), a, h.size() * sizeof(Cplx<R>));
  const std::size_t kept = static_cast<std::size_t>(keep) * n;
  if (real_valued) {
    std::vector<double> r(nn);
    for (int b = 0; b < batch; ++b) {
      Cplx<R>* m = h.data() + b * nn;
      for (std::size_t i = 0; i < nn; ++i) r[i] = m[i].re;
      const int info = host_lapack::syevd(n, r.data(), ev.data() + static_cast<std::size_t>(b) * n);
      LDFT_REQUIRE(info == 0, "host LAPACK dsyevd failed for matrix " << b << " (info " << info << ")");
      for (std::size_t i = 0; i < nn; ++i) m[i] = Cplx<R>{static_cast<R>(i < kept ? r[i] : 0.0), R(0)};
    }
  } else {
    std::vector<std::complex<double>> z(nn);
    for (int b = 0; b < batch; ++b) {
      Cplx<R>* m = h.data() + b * nn;
      for (std::size_t i = 0; i < nn; ++i) z[i] = {static_cast<double>(m[i].re), static_cast<double>(m[i].im)};
      const int info = host_lapack::heevd(n, z.data(), ev.data() + static_cast<std::size_t>(b) * n);
      LDFT_REQUIRE(info == 0, "host LAPACK zheevd failed for matrix " << b << " (info " << info << ")");
      for (std::size_t i = 0; i < nn; ++i)
        m[i] = i < kept ? Cplx<R>{static_cast<R>(z[i].real()), static_cast<R>(z[i].imag())} : Cplx<R>{R(0), R(0)};
    }
  }
  dev.upload(a, h.data(), h.size() * sizeof(Cplx<R>));
  dev.upload(w, ev.data(), ev.size() * sizeof(double));
  return true;
}

// Cholesky factors (and inverses when inv is set) on the host; returns the number of failed matrices, or -1
// when the host path does not apply.
int host_cholesky(Device& dev, c64* a, int n, int batch, bool real_valued, c64* inv) {
  if (!host_lapack::use(n, batch)) return -1;
  ScopedTimer timer(dev, "host LAPACK Cholesky");
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  std::vector<c64> h(nn * batch), hi(inv ? nn * batch : 0);
  dev.download(h.data(), a, h.size() * sizeof(c64));
  int bad = 0;
  std::vector<std::complex<double>> z(nn), zi(inv ? nn : 0);
  std::vector<double> r(real_valued ? nn : 0), ri(real_valued && inv ? nn : 0);
  for (int b = 0; b < batch; ++b) {
    c64* m = h.data() + b * nn;
    int info;
    if (real_valued && inv) {
      for (std::size_t i = 0; i < nn; ++i) r[i] = m[i].re;
      info = host_lapack::potrf_inverse(n, r.data(), ri.data());
      for (std::size_t i = 0; i < nn; ++i) {
        m[i] = c64{r[i], 0.0};
        hi[b * nn + i] = c64{ri[i], 0.0};
      }
    } else {
      for (std::size_t i = 0; i < nn; ++i) z[i] = {m[i].re, m[i].im};
      info = inv ? host_lapack::potrf_inverse(n, z.data(), zi.data()) : host_lapack::potrf(n, z.data());
      for (std::size_t i = 0; i < nn; ++i) {
        m[i] = c64{z[i].real(), z[i].imag()};
        if (inv) hi[b * nn + i] = c64{zi[i].real(), zi[i].imag()};
      }
    }
    bad += info != 0;
  }
  dev.upload(a, h.data(), h.size() * sizeof(c64));
  if (inv) dev.upload(inv, hi.data(), hi.size() * sizeof(c64));
  return bad;
}

}  // namespace

int potrf_batched(Device& dev, c64* a, int n, int batch) {
  if (batch == 0 || n == 0) return 0;
  if (const int bad = host_cholesky(dev, a, n, batch, false, nullptr); bad >= 0) return bad;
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

namespace {
bool g_cholesky_single = true;
}

void set_cholesky_single(bool on) { g_cholesky_single = on; }

int cholesky_inverse(Device& dev, c64* a, int n, int batch, bool real_valued, c64* inv) {
  if (batch == 0 || n == 0) return 0;
  if (const int bad = host_cholesky(dev, a, n, batch, real_valued, inv); bad >= 0) return bad;
  const i64 nn = static_cast<i64>(n) * n;
  if (!g_cholesky_single || n < 64 || (batch > 2 && n < 256)) {
    const int bad = potrf_batched(dev, a, n, batch);
    parallel_for(dev, batch * nn, [=] __device__(i64 i) {
      const i64 e = i % nn;
      inv[i] = c64{e / n == e % n ? 1.0 : 0.0, 0.0};
    });
    if (bad == 0) trsm_right_upper_batched(dev, a, n, n, nn, inv, n, n, nn, batch);
    return bad;
  }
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

int geqrf_r_batched(Device& dev, void* a, int m, int n, int lda, i64 stride, int batch, bool real_valued, c64* r) {
  if (batch == 0 || n == 0) return 0;
  LDFT_REQUIRE(m >= n && lda >= m, "geqrf_r_batched: needs m >= n rows (" << m << " x " << n << ")");
  // On the host (LAPACK, else a plain Householder loop): cuSOLVER's geqrf asked for a work area of 50M
  // elements whatever the matrix (768 MiB for a 120 x 40 complex one, legacy and 64-bit interfaces alike,
  // CUDA 13, 30 Nov 2026), and the sketches are small (3 n rows).
  ScopedTimer timer(dev, "host QR of the sketches");
  const std::size_t elem = real_valued ? sizeof(double) : sizeof(c64);
  const std::size_t one = static_cast<std::size_t>(lda) * n;
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  std::vector<c64> hr(nn * batch);
  std::vector<double> hd(real_valued ? one : 0);
  std::vector<std::complex<double>> hz(real_valued ? 0 : one);
  int bad = 0;
  for (int b = 0; b < batch; ++b) {
    const char* src = static_cast<const char*>(a) + static_cast<std::size_t>(b) * stride * elem;
    c64* rb = hr.data() + b * nn;
    if (real_valued) {
      dev.download(hd.data(), src, one * elem);
      bad += host_lapack::geqrf(m, n, hd.data(), lda) != 0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) rb[j * n + i] = c64{i <= j ? hd[static_cast<std::size_t>(j) * lda + i] : 0.0, 0.0};
    } else {
      dev.download(hz.data(), src, one * elem);
      bad += host_lapack::geqrf(m, n, hz.data(), lda) != 0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          const std::complex<double> v = i <= j ? hz[static_cast<std::size_t>(j) * lda + i] : 0.0;
          rb[j * n + i] = c64{v.real(), v.imag()};
        }
    }
  }
  dev.upload(r, hr.data(), hr.size() * sizeof(c64));
  return bad;
}

double diag_ratio(Device& dev, const c64* r, int n, int ldr, i64 stride, int batch) {
  if (batch == 0 || n == 0) return 1.0;
  ArenaScope scope(dev.arena());
  double* mm = dev.arena().alloc<double>(2 * static_cast<i64>(batch));
  parallel_for(dev, batch, [=] __device__(i64 b) {
    double hi = 0.0, lo = 1e308;
    for (int i = 0; i < n; ++i) {
      const c64 v = r[b * stride + static_cast<i64>(i) * ldr + i];
      const double a = sqrt(v.re * v.re + v.im * v.im);
      hi = fmax(hi, a);
      lo = fmin(lo, a);
    }
    mm[2 * b] = hi;
    mm[2 * b + 1] = lo;
  });
  std::vector<double> h(2 * static_cast<std::size_t>(batch));
  dev.download(h.data(), mm, h.size() * sizeof(double));
  double worst = 1.0;
  for (int b = 0; b < batch; ++b) {
    const double hi = h[2 * b], lo = h[2 * b + 1];
    if (!(lo > 0.0)) return std::numeric_limits<double>::infinity();
    worst = std::max(worst, hi / lo);
  }
  return worst;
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
  if (host_eig(dev, a, n, w, batch, true, n)) return;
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
  if (host_eig(dev, a, n, w, batch, real_valued, n)) return;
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
  if (host_eig(dev, a, n, w, batch, true, method == 2 && nlowest > 0 && nlowest < n ? nlowest : n)) return;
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
