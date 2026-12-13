#include "numerics/blas.hpp"
#include <vector>

#include "core/comm.hpp"
#include "core/gpu_api.hpp"

#include "core/error.hpp"
#include "core/parallel_for.cuh"

namespace ldft {
namespace {

gpublasOperation_t op_of(char c) {
  if (c == 'N') return GPUBLAS_OP_N;
  if (c == 'C') return GPUBLAS_OP_C;
  if (c == 'T') return GPUBLAS_OP_T;
  LDFT_FAIL("bad matrix operation '" << c << "'");
}

}  // namespace

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c64 alpha, const c64* a, int lda,
                  i64 stride_a, const c64* b, int ldb, i64 stride_b, c64 beta, c64* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  // The fixed-point emulation is chosen per product, not per batch (its fixed cost is paid by every
  // member), and only this call runs in that mode.
  const bool emulated = dev.begin_gemm(4.0 * m * n * k);
  LDFT_LIB("cuBLAS", gpublasZgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k,
                                               reinterpret_cast<const gpuDoubleComplex*>(&alpha),
                                               reinterpret_cast<const gpuDoubleComplex*>(a), lda, stride_a,
                                               reinterpret_cast<const gpuDoubleComplex*>(b), ldb, stride_b,
                                               reinterpret_cast<const gpuDoubleComplex*>(&beta),
                                               reinterpret_cast<gpuDoubleComplex*>(c), ldc, stride_c, batch));
  if (emulated) dev.end_gemm();
}

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c32 alpha, const c32* a, int lda,
                  i64 stride_a, const c32* b, int ldb, i64 stride_b, c32 beta, c32* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  LDFT_LIB("cuBLAS", gpublasCgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k,
                                               reinterpret_cast<const gpuFloatComplex*>(&alpha),
                                               reinterpret_cast<const gpuFloatComplex*>(a), lda, stride_a,
                                               reinterpret_cast<const gpuFloatComplex*>(b), ldb, stride_b,
                                               reinterpret_cast<const gpuFloatComplex*>(&beta),
                                               reinterpret_cast<gpuFloatComplex*>(c), ldc, stride_c, batch));
}

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a,
                  int lda, i64 stride_a, const double* b, int ldb, i64 stride_b, double beta, double* c, int ldc,
                  i64 stride_c, int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  const bool emulated = dev.begin_gemm(static_cast<double>(m) * n * k);
  LDFT_LIB("cuBLAS", gpublasDgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k, &alpha, a, lda,
                                               stride_a, b, ldb, stride_b, &beta, c, ldc, stride_c, batch));
  if (emulated) dev.end_gemm();
}

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, float alpha, const float* a, int lda,
                  i64 stride_a, const float* b, int ldb, i64 stride_b, float beta, float* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  LDFT_LIB("cuBLAS", gpublasSgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k, &alpha, a, lda,
                                               stride_a, b, ldb, stride_b, &beta, c, ldc, stride_c, batch));
}

void gemm_product32(const Device& dev, char op_b, int m, int n, int k, const float* a, int lda, const float* b,
                    int ldb, float* c, int ldc, bool tf32) {
#if !defined(LDFT_HIP)
  if (tf32 && dev.compute_capability() >= 80) {
    const float one = 1.0f, zero = 0.0f;
    LDFT_LIB("cuBLAS", cublasGemmEx(dev.blas(), CUBLAS_OP_N, op_of(op_b), m, n, k, &one, a, CUDA_R_32F, lda,
                                     b, CUDA_R_32F, ldb, &zero, c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32,
                                     CUBLAS_GEMM_DEFAULT));
    return;
  }
#endif
  gemm_batched(dev, 'N', op_b, m, n, k, 1.0f, a, lda, 0, b, ldb, 0, 0.0f, c, ldc, 0, 1);
}

template <class R>
void wave_gemm_impl(Device& dev, bool real, char op_a, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                    int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
                    i64 stride_c, int batch, int next_k) {
  // several GPUs on the same wavefunctions (Device::set_row_split):
  //  - Gram products A^H B ('C', 'N', k == npw_pad): this rank's plane-wave rows, summed over the group;
  //  - rotations A op(B) ('N', m == npw_pad): this rank's output columns [j0, j1) computed in place
  //    (contiguous in column-major layout, zero extra scratch or unpack) and allgathered.
  // Small products stay whole, where the collective would cost more than it saves (rotations also require
  // k >= 256 by default because the allgather scales with m * n while compute scales with m * n * k).
  auto enough_work = [&](int width) {
    return width > 0 && static_cast<double>(m) * n * width * batch >= dev.row_split_min();
  };
  if (Comm* rs = dev.row_split(); rs && m > 0 && n > 0 && batch > 0 && enough_work(k)) {
    const int g = rs->size(), r = rs->rank();
    if (op_a == 'C' && op_b == 'N' && k == dev.row_split_rows()) {
      ScopedTimer timer(dev, "wave_gemm: split gram");
      const int k0 = static_cast<int>(static_cast<long long>(k) * r / g);
      const int k1 = static_cast<int>(static_cast<long long>(k) * (r + 1) / g);
      const i64 st = static_cast<i64>(m) * n;
      ArenaScope scope(dev.arena());
      if (real) {
        LDFT_REQUIRE(alpha.im == 0 && beta.im == 0, "wave_gemm: real blocks take real factors");
        R* tr = dev.arena().alloc<R>(static_cast<i64>(batch) * st);
        gemm_batched(dev, 'T', 'N', m, n, 2 * (k1 - k0), R(1), reinterpret_cast<const R*>(a + k0), 2 * lda,
                     2 * stride_a, reinterpret_cast<const R*>(b + k0), 2 * ldb, 2 * stride_b, R(0), tr, m, st, batch);
        rs->allreduce_device(tr, static_cast<i64>(batch) * st);
        const R al = alpha.re, be = beta.re;
        parallel_for(dev, static_cast<i64>(batch) * st, [=] __device__(i64 i) {
          const i64 bt = i / st, e = i % st;
          Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
          out = Cplx<R>{al * tr[i] + (be != 0 ? be * out.re : R(0)), R(0)};
        });
        return;
      }
      Cplx<R>* t = dev.arena().alloc<Cplx<R>>(static_cast<i64>(batch) * st);
      const bool was = dev.pause_row_split(true);
      try {
        wave_gemm(dev, false, op_a, op_b, m, n, k1 - k0, alpha, a + k0, lda, stride_a, b + k0, ldb, stride_b,
                  Cplx<R>{R(0), R(0)}, t, m, st, batch);
      } catch (...) {
        dev.pause_row_split(was);
        throw;
      }
      dev.pause_row_split(was);
      rs->allreduce_device(reinterpret_cast<R*>(t), 2 * static_cast<i64>(batch) * st);
      const bool keep = beta.re != 0 || beta.im != 0;
      parallel_for(dev, static_cast<i64>(batch) * st, [=] __device__(i64 i) {
        const i64 bt = i / st, e = i % st;
        Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
        out = keep ? t[i] + beta * out : t[i];
      });
      return;
    }
    const int min_k = dev.row_split_min() > 0.0 ? 256 : 0;
    if (op_a == 'N' && m == dev.row_split_rows() && ldc == m && n >= g && k >= min_k &&
        (batch == 1 || stride_c >= static_cast<i64>(n) * ldc)) {
      // The next summand reads exactly these columns of C if it too splits. A narrower search
      // block can fall below either threshold; then every rank needs the whole intermediate.
      const bool partial = next_k >= min_k && enough_work(next_k);
      ScopedTimer timer(dev, partial ? "wave_gemm: split rotate partial" : "wave_gemm: split rotate");
      auto lo = [&](int q) { return static_cast<int>(static_cast<long long>(n) * q / g); };
      const int j0 = lo(r), j1 = lo(r + 1);
      const Cplx<R>* bs = op_b == 'N' ? b + static_cast<i64>(j0) * ldb : b + j0;
      const bool was = dev.pause_row_split(true);
      try {
        wave_gemm(dev, real, op_a, op_b, m, j1 - j0, k, alpha, a, lda, stride_a, bs, ldb, stride_b, beta,
                  c + static_cast<i64>(j0) * ldc, ldc, stride_c, batch);
      } catch (...) {
        dev.pause_row_split(was);
        throw;
      }
      dev.pause_row_split(was);
      if (partial) return;
      std::vector<Comm::Segment> seg;
      seg.reserve(static_cast<std::size_t>(batch) * g);
      for (int bt = 0; bt < batch; ++bt)
        for (int q = 0; q < g; ++q) {
          const int q0 = lo(q), qn = lo(q + 1) - q0;
          seg.push_back({static_cast<std::size_t>(bt * stride_c + static_cast<i64>(q0) * ldc) * sizeof(Cplx<R>),
                         static_cast<std::size_t>(qn) * ldc * sizeof(Cplx<R>), q});
        }
      rs->allgather_device(c, seg);
      return;
    }
  }
  if (!real) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  if (m == 0 || n == 0 || batch == 0) return;
  LDFT_REQUIRE(alpha.im == 0 && beta.im == 0, "wave_gemm: real blocks take real factors");
  LDFT_REQUIRE(op_b == 'N' && (op_a == 'C' || op_a == 'N'), "wave_gemm: shape not supported");
  ArenaScope scope(dev.arena());
  if (op_a == 'C') {
    // t = A^T B over 2 k reals; c = alpha t + beta c with zero imaginary parts
    const i64 st = static_cast<i64>(m) * n;
    R* t = dev.arena().alloc<R>(static_cast<i64>(batch) * st);
    gemm_batched(dev, 'T', 'N', m, n, 2 * k, R(1), reinterpret_cast<const R*>(a), 2 * lda, 2 * stride_a,
                 reinterpret_cast<const R*>(b), 2 * ldb, 2 * stride_b, R(0), t, m, st, batch);
    const R al = alpha.re, be = beta.re;
    parallel_for(dev, static_cast<i64>(batch) * st, [=] __device__(i64 i) {
      const i64 bt = i / st, e = i % st;
      Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
      out = Cplx<R>{al * t[i] + (be != 0 ? be * out.re : R(0)), R(0)};
    });
  } else {
    // the real parts of the small matrix, then C = alpha A B + beta C over real rows
    const i64 st = static_cast<i64>(k) * n;
    R* t = dev.arena().alloc<R>(static_cast<i64>(batch) * st);
    parallel_for(dev, static_cast<i64>(batch) * st, [=] __device__(i64 i) {
      const i64 bt = i / st, e = i % st;
      t[i] = b[bt * stride_b + (e / k) * ldb + e % k].re;
    });
    gemm_batched(dev, 'N', 'N', 2 * m, n, k, alpha.re, reinterpret_cast<const R*>(a), 2 * lda, 2 * stride_a, t, k,
                 st, beta.re, reinterpret_cast<R*>(c), 2 * ldc, 2 * stride_c, batch);
  }
}

template <class R>
void wave_gemm(Device& dev, bool real, char op_a, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
               int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
               i64 stride_c, int batch) {
  wave_gemm_impl(dev, real, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c,
                 batch, 0);
}

template <class R>
void wave_rotate_term(Device& dev, bool real, int npw, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                      const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int batch, int next_k) {
  wave_gemm_impl(dev, real, 'N', 'N', npw, n, k, alpha, a, npw, static_cast<i64>(npw) * k, b, ldb, stride_b,
                 beta, c, npw, static_cast<i64>(npw) * n, batch, next_k);
}

template void wave_rotate_term<double>(Device&, bool, int, int, int, c64, const c64*, const c64*, int, i64, c64,
                                       c64*, int, int);
template void wave_rotate_term<float>(Device&, bool, int, int, int, c32, const c32*, const c32*, int, i64, c32,
                                      c32*, int, int);
template void wave_gemm<double>(Device&, bool, char, char, int, int, int, c64, const c64*, int, i64, const c64*, int,
                                i64, c64, c64*, int, i64, int);
template void wave_gemm<float>(Device&, bool, char, char, int, int, int, c32, const c32*, int, i64, const c32*, int,
                               i64, c32, c32*, int, i64, int);

}  // namespace ldft
