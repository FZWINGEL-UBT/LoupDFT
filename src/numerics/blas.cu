#include "numerics/blas.hpp"
#include <type_traits>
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

#if !defined(LDFT_HIP)
// Only the tall products in the early wavefunction predictor. Leave
// small projected matrices and all double-precision products unchanged.
template <class T>
bool predict_product(const Device& dev, char op_a, char op_b, int m, int n, int k, T alpha, const T* a, int lda,
                     i64 stride_a, const T* b, int ldb, i64 stride_b, T beta, T* c, int ldc, i64 stride_c, int batch) {
  if (!dev.predictor() || m < 64 || n < 64 || k < 64 || (m < 2048 && k < 2048)) return false;
  const auto type = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_C_32F;
  LDFT_LIB("cuBLAS", cublasGemmStridedBatchedEx(dev.blas(), op_of(op_a), op_of(op_b), m, n, k, &alpha, a, type,
                                                 lda, stride_a, b, type, ldb, stride_b, &beta, c, type, ldc,
                                                 stride_c, batch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
  return true;
}
#endif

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
#if !defined(LDFT_HIP)
  if (predict_product(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch))
    return;
#endif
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
#if !defined(LDFT_HIP)
  if (predict_product(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch))
    return;
#endif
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

namespace {

// Rotation communication scales with m*n whereas work scales with m*n*k.
// Also used by the projection so that small problems keep their Gram split.
bool split_columns(Device& dev, Comm& group, int m, int n, int k, int batch) {
  return m == dev.row_split_rows() && n >= group.size() && k > 0 &&
         (dev.row_split_min() == 0 || (k >= 256 && static_cast<double>(m) * n * k * batch >= dev.row_split_min()));
}

struct Columns {
  int n, ranks, first, width;

  Columns(int n, const Comm* group) : n(n), ranks(group ? group->size() : 1) {
    const int rank = group ? group->rank() : 0;
    first = start(rank);
    width = start(rank + 1) - first;
  }
  int start(int q) const { return static_cast<int>(i64(n) * q / ranks); }

  std::vector<Comm::Segment> segments(int batch, std::size_t column_bytes, std::size_t batch_bytes) const {
    std::vector<Comm::Segment> seg;
    seg.reserve(static_cast<std::size_t>(batch) * ranks);
    for (int bt = 0; bt < batch; ++bt)
      for (int q = 0; q < ranks; ++q) {
        const int j = start(q);
        seg.push_back({bt * batch_bytes + j * column_bytes, (start(q + 1) - j) * column_bytes, q});
      }
    return seg;
  }
};

// Both images read the same coefficient panel. In the real half-sphere
// representation pack just the owned columns once, not once per image.
template <class R>
void rotate_columns(Device& dev, bool real, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                    int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
                    i64 stride_c, int batch, const Cplx<R>* ha, Cplx<R>* hc, Comm* split = nullptr, bool partial = false,
                    bool local_image = false) {
  const Columns cols(n, split);
  const int first = cols.first, width = cols.width;
  const Cplx<R>* panel = op_b == 'N' ? b + i64(first) * ldb : b + first;
  const i64 st = i64(k) * width;
  ArenaScope scope(dev.arena());
  R* t = nullptr;
  if (real) {
    LDFT_REQUIRE(op_b == 'N' && alpha.im == 0 && beta.im == 0, "wave_gemm: invalid real rotation");
    t = dev.arena().alloc<R>(batch * st);
    parallel_for(dev, batch * st, [=] __device__(i64 i) {
      const i64 bt = i / st, e = i % st;
      t[i] = panel[bt * stride_b + (e / k) * ldb + e % k].re;
    });
  }
  auto product = [&](const Cplx<R>* in, Cplx<R>* out) {
    out += i64(first) * ldc;
    if (real)
      gemm_batched(dev, 'N', 'N', 2 * m, width, k, alpha.re, reinterpret_cast<const R*>(in), 2 * lda, 2 * stride_a,
                   t, k, st, beta.re, reinterpret_cast<R*>(out), 2 * ldc, 2 * stride_c, batch);
    else
      gemm_batched(dev, 'N', op_b, m, width, k, alpha, in, lda, stride_a, panel, ldb, stride_b, beta, out, ldc,
                   stride_c, batch);
  };
  product(a, c);
  if (!split || partial) {
    if (ha) product(ha, hc);
    return;
  }
  const auto seg = cols.segments(batch, ldc * sizeof(Cplx<R>), stride_c * sizeof(Cplx<R>));
  if (ha) {
    ScopedTimer timer(dev, "wave_gemm: paired gather");
    split->allgather_device(c, seg, [&] { product(ha, hc); });
    if (!local_image) split->allgather_device(hc, seg);
  } else {
    split->allgather_device(c, seg);
  }
}

template <class R>
void wave_gemm_impl(Device& dev, bool real, char op_a, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                    int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
                    i64 stride_c, int batch, Comm* rs, int next_k, const Cplx<R>* ha = nullptr, Cplx<R>* hc = nullptr,
                    bool local_image = false) {
  // several GPUs on the same wavefunctions (Device::set_row_split):
  //  - Gram products A^H B ('C', 'N', k == npw_pad): this rank's plane-wave rows, summed over the group;
  //  - rotations A op(B) ('N', m == npw_pad): this rank's output columns [j0, j1) computed in place
  //    (contiguous in column-major layout, zero extra scratch or unpack) and allgathered.
  if (m == 0 || n == 0 || batch == 0) return;
  if (rs) {
    if (op_a == 'C' && op_b == 'N' && k == dev.row_split_rows() && k > 0 &&
        static_cast<double>(m) * n * k * batch >= dev.row_split_min()) {
      const int g = rs->size(), r = rs->rank();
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
      gemm_batched(dev, op_a, op_b, m, n, k1 - k0, alpha, a + k0, lda, stride_a, b + k0, ldb, stride_b,
                   Cplx<R>{R(0), R(0)}, t, m, st, batch);
      rs->allreduce_device(reinterpret_cast<R*>(t), 2 * static_cast<i64>(batch) * st);
      const bool keep = beta.re != 0 || beta.im != 0;
      parallel_for(dev, static_cast<i64>(batch) * st, [=] __device__(i64 i) {
        const i64 bt = i / st, e = i % st;
        Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
        out = keep ? t[i] + beta * out : t[i];
      });
      return;
    }
    if (op_a == 'N' && ldc == m && split_columns(dev, *rs, m, n, k, batch) &&
        (batch == 1 || stride_c >= static_cast<i64>(n) * ldc)) {
      // The next summand reads exactly these columns of C if it too splits. A narrower search
      // block can fall below either threshold; then every rank needs the whole intermediate.
      const bool partial = split_columns(dev, *rs, m, n, next_k, batch);
      ScopedTimer timer(dev, partial ? "wave_gemm: split rotate partial" : "wave_gemm: split rotate");
      return rotate_columns(dev, real, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                            stride_c, batch, ha, hc, rs, partial, local_image);
    }
  }
  if (op_a == 'N' && (real || ha))
    return rotate_columns(dev, real, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                          stride_c, batch, ha, hc);
  if (!real) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  LDFT_REQUIRE(alpha.im == 0 && beta.im == 0, "wave_gemm: real blocks take real factors");
  LDFT_REQUIRE(op_b == 'N' && op_a == 'C', "wave_gemm: shape not supported");
  ArenaScope scope(dev.arena());
  // t = A^T B over 2 k reals; c = alpha t + beta c with zero imaginary parts
  const i64 st = i64(m) * n;
  R* t = dev.arena().alloc<R>(batch * st);
  gemm_batched(dev, 'T', 'N', m, n, 2 * k, R(1), reinterpret_cast<const R*>(a), 2 * lda, 2 * stride_a,
               reinterpret_cast<const R*>(b), 2 * ldb, 2 * stride_b, R(0), t, m, st, batch);
  const R al = alpha.re, be = beta.re;
  parallel_for(dev, batch * st, [=] __device__(i64 i) {
    const i64 bt = i / st, e = i % st;
    Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
    out = Cplx<R>{al * t[i] + (be != 0 ? be * out.re : R(0)), R(0)};
  });
}

}  // namespace

// As for the independent magnetic fields, pack the projected panels
// together. Write GEMM results directly into one reduction buffer.
template <class R>
void wave_grams(Device& dev, bool real, int npw, int batch, const WaveGram<R>* jobs, int count) {
  using C = Cplx<R>;
  Comm* team = dev.row_split();
  auto serial = [&] {
    for (int j = 0; j < count; ++j) {
      const auto& p = jobs[j];
      wave_gemm(dev, real, 'C', 'N', p.m, p.n, npw, C{1, 0}, p.a, npw, i64(npw) * p.m,
                p.b, npw, i64(npw) * p.n, C{0, 0}, p.c, p.ldc, p.stride, batch);
    }
  };
  if (!team || count < 2 || npw != dev.row_split_rows()) return serial();
  const int components = real ? 1 : 2;
  i64 total = 0;
  for (int j = 0; j < count; ++j) {
    const i64 elements = i64(jobs[j].m) * jobs[j].n * batch;
    if (!elements || double(elements) * npw < dev.row_split_min()) return serial();
    total += elements * components;
  }
  auto& ar = dev.arena();
  if (team->any(ar.capacity() - ar.used() < total * sizeof(R) + 256)) return serial();
  ScopedTimer timer(dev, "wave_gemm: grouped Gram sum");
  ArenaScope scope(ar);
  R* scratch = ar.alloc<R>(total);
  const int rank = team->rank(), size = team->size();
  const int first = i64(npw) * rank / size, rows = i64(npw) * (rank + 1) / size - first;
  R* dst = scratch;
  for (int j = 0; j < count; ++j) {
    const auto& p = jobs[j];
    const i64 sa = i64(npw) * p.m, sb = i64(npw) * p.n, sc = i64(p.m) * p.n;
    if (real)
      gemm_batched(dev, 'T', 'N', p.m, p.n, 2 * rows, R(1), reinterpret_cast<const R*>(p.a + first), 2 * npw,
                   2 * sa, reinterpret_cast<const R*>(p.b + first), 2 * npw, 2 * sb, R(0), dst, p.m, sc, batch);
    else
      gemm_batched(dev, 'C', 'N', p.m, p.n, rows, C{1, 0}, p.a + first, npw, sa, p.b + first, npw, sb,
                   C{0, 0}, reinterpret_cast<C*>(dst), p.m, sc, batch);
    dst += sc * batch * components;
  }
  team->allreduce_device(scratch, total);
  const R* src = scratch;
  for (int j = 0; j < count; ++j) {
    const auto p = jobs[j];
    const i64 st = i64(p.m) * p.n;
    parallel_for(dev, batch * st, [=] __device__(i64 i) {
      const i64 e = i % st;
      p.c[(i / st) * p.stride + (e / p.m) * p.ldc + e % p.m] =
          real ? C{src[i], 0} : reinterpret_cast<const C*>(src)[i];
    });
    src += st * batch * components;
  }
}

template void wave_grams(Device&, bool, int, int, const WaveGram<float>*, int);
template void wave_grams(Device&, bool, int, int, const WaveGram<double>*, int);

template <class R>
void wave_project_twice(Device& dev, bool real, int npw, int nbx, int nbw, const Cplx<R>* x, const Cplx<R>* y,
                        Cplx<R>* w, int batch) {
  using C = Cplx<R>;
  Comm* rs = dev.row_split();
  Comm* split = rs && split_columns(dev, *rs, npw, nbw, nbx, batch) ? rs : nullptr;
  ScopedTimer timer(dev, split ? "project out: owned columns" :
                         (sizeof(R) == sizeof(double) ? "project out (GEMM)" : "project out (GEMM, single)"));
  // Each owned column uses all plane waves. Never row-split these products:
  // neighbouring ranks are projecting different columns (and sometimes different widths).
  const Columns cols(nbw, split);
  Comm* rows = split ? nullptr : rs;
  const i64 sx = i64(nbx) * npw, sw = i64(nbw) * npw, sc = i64(nbx) * cols.width;
  C* panel = w + i64(cols.first) * npw;
  ArenaScope scope(dev.arena());
  C* c = dev.arena().alloc<C>(batch * sc);
  for (int pass = 0; pass < 2; ++pass) {
    wave_gemm_impl(dev, real, 'C', 'N', nbx, cols.width, npw, C{1, 0}, y, npw, sx, panel, npw, sw,
                   C{0, 0}, c, nbx, sc, batch, rows, 0);
    wave_gemm_impl(dev, real, 'N', 'N', npw, cols.width, nbx, C{-1, 0}, x, npw, sx, c, nbx, sc,
                   C{1, 0}, panel, npw, sw, batch, rows, 0);
  }
  if (split) split->allgather_device(w, cols.segments(batch, npw * sizeof(C), sw * sizeof(C)));
}

template void wave_project_twice<double>(Device&, bool, int, int, int, const c64*, const c64*, c64*, int);
template void wave_project_twice<float>(Device&, bool, int, int, int, const c32*, const c32*, c32*, int);

template <class R>
void wave_gemm(Device& dev, bool real, char op_a, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
               int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
               i64 stride_c, int batch) {
  wave_gemm_impl(dev, real, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c,
                 batch, dev.row_split(), 0);
}

template <class R>
void wave_rotate_term(Device& dev, bool real, int npw, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                      const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int batch, int next_k) {
  wave_gemm_impl(dev, real, 'N', 'N', npw, n, k, alpha, a, npw, static_cast<i64>(npw) * k, b, ldb, stride_b,
                 beta, c, npw, static_cast<i64>(npw) * n, batch, dev.row_split(), next_k);
}

template <class R>
void wave_rotate_pair(Device& dev, bool real, int npw, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                      const Cplx<R>* ha, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c,
                      Cplx<R>* hc, int batch, int next_k, bool local_image) {
  wave_gemm_impl(dev, real, 'N', 'N', npw, n, k, alpha, a, npw, i64(npw) * k, b, ldb, stride_b, beta, c, npw,
                 i64(npw) * n, batch, dev.row_split(), next_k, ha, hc, local_image);
}

template <class R>
void wave_merge_step(Device& dev, int npw, int n, int batch, Cplx<R>* x, Cplx<R>* hx, const Cplx<R>* p,
                     const Cplx<R>* hp) {
  const i64 stride = i64(npw) * n;
  Comm* group = dev.row_split();
  if (!group || !split_columns(dev, *group, npw, n, n, batch)) {
    parallel_for(dev, batch * stride, [=] __device__(i64 i) {
      x[i] = x[i] + p[i];
      hx[i] = hx[i] + hp[i];
    });
    return;
  }
  ScopedTimer timer(dev, "Ritz: merge owned images");
  const Columns cols(n, group);
  const i64 first = i64(npw) * cols.first, count = i64(npw) * cols.width;
  parallel_for(dev, batch * count, [=] __device__(i64 i) {
    const i64 j = (i / count) * stride + first + i % count;
    hx[j] = hx[j] + hp[j];
  });
  group->allgather_device(hx, cols.segments(batch, npw * sizeof(Cplx<R>), stride * sizeof(Cplx<R>)), [&] {
    parallel_for(dev, batch * stride, [=] __device__(i64 i) { x[i] = x[i] + p[i]; });
  });
}

template void wave_merge_step<double>(Device&, int, int, int, c64*, c64*, const c64*, const c64*);
template void wave_merge_step<float>(Device&, int, int, int, c32*, c32*, const c32*, const c32*);
template void wave_rotate_pair<double>(Device&, bool, int, int, int, c64, const c64*, const c64*, const c64*, int,
                                       i64, c64, c64*, c64*, int, int, bool);
template void wave_rotate_pair<float>(Device&, bool, int, int, int, c32, const c32*, const c32*, const c32*, int,
                                      i64, c32, c32*, c32*, int, int, bool);
template void wave_rotate_term<double>(Device&, bool, int, int, int, c64, const c64*, const c64*, int, i64, c64,
                                       c64*, int, int);
template void wave_rotate_term<float>(Device&, bool, int, int, int, c32, const c32*, const c32*, int, i64, c32,
                                      c32*, int, int);
template void wave_gemm<double>(Device&, bool, char, char, int, int, int, c64, const c64*, int, i64, const c64*, int,
                                i64, c64, c64*, int, i64, int);
template void wave_gemm<float>(Device&, bool, char, char, int, int, int, c32, const c32*, int, i64, const c32*, int,
                               i64, c32, c32*, int, i64, int);

}  // namespace ldft
