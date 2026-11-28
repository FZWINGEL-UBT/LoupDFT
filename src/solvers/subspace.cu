#include "solvers/subspace.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"

namespace ldft {

template <class R>
c64* promoted(Device& dev, Cplx<R>* a, i64 n) {
  if constexpr (std::is_same_v<R, double>) {
    (void)dev;
    (void)n;
    return a;
  } else {
    c64* d = dev.arena().alloc<c64>(n);
    convert_complex(dev, a, d, n);
    return d;
  }
}

template <class R>
void demote(Device& dev, const c64* src, Cplx<R>* dst, i64 n) {
  if constexpr (std::is_same_v<R, double>) {
    (void)dev;
    (void)src;
    (void)dst;
    (void)n;
  } else {
    convert_complex(dev, src, dst, n);
  }
}

namespace {

// One Cholesky-QR pass; shift > 0 adds shift * trace(G) / n to the diagonal of each Gram matrix.
// Returns the number of channels whose factorisation failed (x is then left unchanged for all).
template <class R>
int cholqr_pass(Device& dev, Cplx<R>* x, int nks, int nb, int npw, double shift, bool real) {
  ArenaScope scope(dev.arena());
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  Cplx<R>* gr = dev.arena().alloc<Cplx<R>>(nks * sg);
  wave_gemm(dev, real, 'C', 'N', nb, nb, npw, Cplx<R>{1, 0}, x, npw, sx, x, npw, sx, Cplx<R>{0, 0}, gr, nb, sg, nks);
  c64* g = promoted(dev, gr, nks * sg);
  if (shift > 0.0) {
    parallel_for(dev, nks, [=] __device__(i64 ks) {
      c64* m = g + ks * sg;
      double tr = 0.0;
      for (int i = 0; i < nb; ++i) tr += m[i * nb + i].re;
      const double s = shift * tr / nb;
      for (int i = 0; i < nb; ++i) m[i * nb + i].re += s;
    });
  }
  const int bad = potrf_batched(dev, g, nb, nks);
  if (bad == 0) trsm_right_upper_batched(dev, g, nb, nb, sg, x, npw, npw, sx, nks);
  return bad;
}

}  // namespace

template <class R>
int orthonormalize(Device& dev, Cplx<R>* x, int nks, int nband, int npw, bool real) {
  ScopedTimer timer(dev, std::is_same_v<R, double> ? "orthonormalise" : "orthonormalise (single)");
  // the shift must dominate the rounding of the Gram matrix in the working precision
  const double shift = std::is_same_v<R, double> ? 1e-10 : 1e-5;
  int tier = 0;
  if (cholqr_pass(dev, x, nks, nband, npw, 0.0, real) != 0) {
    // shifted pass: G + s I is safely positive definite; two plain passes then restore orthonormality
    tier = 1;
    const int bad = cholqr_pass(dev, x, nks, nband, npw, shift, real);
    LDFT_REQUIRE(bad == 0, "orthonormalisation failed: " << bad << " channels have linearly dependent vectors");
  }
  const int bad2 = cholqr_pass(dev, x, nks, nband, npw, 0.0, real);
  LDFT_REQUIRE(bad2 == 0, "orthonormalisation failed in the second Cholesky pass (" << bad2 << " channels)");
  if (tier == 1) {
    const int bad3 = cholqr_pass(dev, x, nks, nband, npw, 0.0, real);
    LDFT_REQUIRE(bad3 == 0, "orthonormalisation failed in the third Cholesky pass (" << bad3 << " channels)");
  }
  return tier;
}

template <class R>
void orthonormalize_s(Device& dev, Cplx<R>* x, Cplx<R>* sx, int nks, int nband, int npw, bool real) {
  ScopedTimer timer(dev, std::is_same_v<R, double> ? "orthonormalise" : "orthonormalise (single)");
  const i64 st = static_cast<i64>(nband) * npw, sg = static_cast<i64>(nband) * nband;
  for (int pass = 0; pass < 2; ++pass) {
    ArenaScope scope(dev.arena());
    Cplx<R>* gr = dev.arena().alloc<Cplx<R>>(nks * sg);
    wave_gemm(dev, real, 'C', 'N', nband, nband, npw, Cplx<R>{1, 0}, x, npw, st, sx, npw, st, Cplx<R>{0, 0}, gr, nband,
              sg, nks);
    c64* g = promoted(dev, gr, nks * sg);
    const int bad = potrf_batched(dev, g, nband, nks);
    LDFT_REQUIRE(bad == 0, "S-orthonormalisation failed: x^H S x is not positive definite in " << bad << " channels");
    trsm_right_upper_batched(dev, g, nband, nband, sg, x, npw, npw, st, nks);
    trsm_right_upper_batched(dev, g, nband, nband, sg, sx, npw, npw, st, nks);
  }
}

template <class R>
void project_out(Device& dev, const Cplx<R>* x, int nbx, Cplx<R>* w, int nbw, int nks, int npw, bool real,
                 const Cplx<R>* sx_block) {
  ScopedTimer timer(dev, std::is_same_v<R, double> ? "project out (GEMM)" : "project out (GEMM, single)");
  ArenaScope scope(dev.arena());
  const i64 sx = static_cast<i64>(nbx) * npw, sw = static_cast<i64>(nbw) * npw, sc = static_cast<i64>(nbx) * nbw;
  Cplx<R>* c = dev.arena().alloc<Cplx<R>>(nks * sc);
  wave_gemm(dev, real, 'C', 'N', nbx, nbw, npw, Cplx<R>{1, 0}, sx_block ? sx_block : x, npw, sx, w, npw, sw,
            Cplx<R>{0, 0}, c, nbx, sc, nks);
  wave_gemm(dev, real, 'N', 'N', npw, nbw, nbx, Cplx<R>{-1, 0}, x, npw, sx, c, nbx, sc, Cplx<R>{1, 0}, w, npw, sw, nks);
  dev.sync();  // c is scratch
}

template <class R>
double orthonormality_error(Device& dev, const Cplx<R>* x, int nks, int nband, int npw, bool real) {
  ArenaScope scope(dev.arena());
  const i64 sx = static_cast<i64>(nband) * npw, sg = static_cast<i64>(nband) * nband;
  Cplx<R>* g = dev.arena().alloc<Cplx<R>>(nks * sg);
  wave_gemm(dev, real, 'C', 'N', nband, nband, npw, Cplx<R>{1, 0}, x, npw, sx, x, npw, sx, Cplx<R>{0, 0}, g, nband, sg, nks);
  const int nb = nband;
  std::vector<Cplx<R>> h(static_cast<std::size_t>(nks) * sg);
  dev.download(h.data(), g, h.size() * sizeof(Cplx<R>));
  double err = 0.0;
  for (int ks = 0; ks < nks; ++ks)
    for (int j = 0; j < nb; ++j)
      for (int i = 0; i < nb; ++i) {
        const Cplx<R> v = h[static_cast<std::size_t>(ks) * sg + static_cast<std::size_t>(j) * nb + i];
        err = std::max(err, std::hypot(static_cast<double>(v.re) - (i == j ? 1.0 : 0.0), static_cast<double>(v.im)));
      }
  return err;
}

template c64* promoted<double>(Device&, c64*, i64);
template c64* promoted<float>(Device&, c32*, i64);
template void demote<double>(Device&, const c64*, c64*, i64);
template void demote<float>(Device&, const c64*, c32*, i64);
template int orthonormalize<double>(Device&, c64*, int, int, int, bool);
template int orthonormalize<float>(Device&, c32*, int, int, int, bool);
template void project_out<double>(Device&, const c64*, int, c64*, int, int, int, bool, const c64*);
template void project_out<float>(Device&, const c32*, int, c32*, int, int, int, bool, const c32*);
template void orthonormalize_s<double>(Device&, c64*, c64*, int, int, int, bool);
template void orthonormalize_s<float>(Device&, c32*, c32*, int, int, int, bool);
template double orthonormality_error<double>(Device&, const c64*, int, int, int, bool);
template double orthonormality_error<float>(Device&, const c32*, int, int, int, bool);

}  // namespace ldft
