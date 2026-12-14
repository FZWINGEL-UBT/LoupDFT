#include "solvers/subspace.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

#include "core/comm.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/distributed_ritz.hpp"
#include "numerics/sketch.hpp"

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

template <class R>
void ritz_pairs(Device& dev, DistributedRitz& distributed, Cplx<R>* a, int n, double* w, int batch,
                bool real, int keep, bool fp32, int method) {
  const std::string label = dev.profiler().enabled ? "Ritz order " + std::to_string(n) : std::string{};
  ScopedTimer order(dev, label.c_str());
  const i64 nn = i64(n) * n;
  auto solve = [&](Cplx<R>* block, double* values, int count) {
    ArenaScope scope(dev.arena());
    if (!values) values = dev.arena().alloc<double>(i64(count) * n);
    if constexpr (std::is_same_v<R, float>) {
      if (real && n > 32 && fp32) {
        syev_single_batched(dev, block, n, values, count);
        return;
      }
    }
    c64* wide = promoted(dev, block, count * nn);
    heev_lowest(dev, wide, n, values, count, real, keep, method);
    demote(dev, wide, block, count * nn);
  };

  Comm* group = dev.row_split();
  if (!group || batch > group->size()) return solve(a, w, batch);
  if (batch == 1 && group->size() > 1 && n >= group->size() && distributed.enabled(n))
    return distributed.solve(dev, a, n, w, real, keep, std::is_same_v<R, float> && real && fp32 && n > 32);
  if (n < 256 && dev.row_split_min() != 0) return solve(a, w, batch);

  // A band team has one k-point, one or two spins. Whole problems,
  // not eigenvalue intervals: degenerate subspaces retain a common
  // basis and no two ranks repeat the tridiagonalization.
  ScopedTimer timer(dev, "Ritz: shared eigenpairs");
  const int rank = group->rank();
  if (rank < batch) solve(a + rank * nn, w ? w + i64(rank) * n : nullptr, 1);

  // One grouped exchange, including the values in their original double
  // precision. Even an odd number of floats is fine: copy the values as
  // bytes, never access a misaligned double through the packet pointer.
  ArenaScope scope(dev.arena());
  const i64 entries = i64(keep) * n;
  const i64 coeff = (real ? 1 : 2) * entries;
  const i64 stride = coeff + (w ? keep * (sizeof(double) / sizeof(R)) : 0);
  R* packets = dev.arena().alloc<R>(batch * stride);
  const std::size_t bytes = stride * sizeof(R);
  std::vector<Comm::Segment> segments;
  segments.reserve(batch);
  for (int b = 0; b < batch; ++b) segments.push_back({b * bytes, bytes, b});
  if (rank < batch) {
    R* dst = packets + rank * stride;
    const auto* src = a + rank * nn;
    if (real)
      parallel_for(dev, entries, [=] __device__(i64 i) { dst[i] = src[i].re; });
    else
      dev.copy(dst, src, coeff * sizeof(R));
    if (w) dev.copy(dst + coeff, w + i64(rank) * n, keep * sizeof(double));
  }
  group->allgather_device(packets, segments);
  for (int b = 0; b < batch; ++b) {
    if (rank == b) continue;
    const R* src = packets + b * stride;
    auto* dst = a + b * nn;
    if (real)
      parallel_for(dev, entries, [=] __device__(i64 i) { dst[i] = Cplx<R>{src[i], 0}; });
    else
      dev.copy(dst, src, coeff * sizeof(R));
    if (w) dev.copy(w + i64(b) * n, src + coeff, keep * sizeof(double));
  }
}

template void ritz_pairs(Device&, DistributedRitz&, c32*, int, double*, int, bool, int, bool, int);
template void ritz_pairs(Device&, DistributedRitz&, c64*, int, double*, int, bool, int, bool, int);

namespace {

// One Cholesky-QR pass; shift > 0 adds shift * trace(G) / n to the diagonal of each Gram matrix.
// Returns the number of channels whose factorisation failed (x is then left unchanged for all). With kappa
// set: the factors' condition estimate (diag_ratio), when the factorisation succeeded.
template <class R>
int cholqr_pass(Device& dev, Cplx<R>* x, int nks, int nb, int npw, double shift, bool real, double* kappa = nullptr) {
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
  if (bad == 0 && kappa) *kappa = diag_ratio(dev, g, nb, nb, sg, nks);
  if (bad == 0) trsm_right_upper_batched(dev, g, nb, nb, sg, x, npw, npw, sx, nks);
  return bad;
}

// Tier 1 of the ladder: MRCQR (blueprint, Track 4: mixed-precision randomised preconditioned Cholesky QR),
// here with the sketch in double precision. A QR factor R_s of the 3 nb row sketch (numerics/sketch.hpp)
// preconditions the set, X <- X R_s^-1 (condition number O(1) up to kappa(X) of about 1/u, O(u kappa) beyond),
// and one Cholesky-QR pass orthonormalises it. The solve and the pass combine columns row by row: rows that
// are zero (padded plane-wave slots) stay zero, so nearly dependent columns become orthonormal directions of
// the set's rounding instead of leaving the sphere; the caller checks the result. false: a diagonal entry of
// R_s is zero or the pass failed (x then spans what it spanned).
template <class R>
bool mrcqr(Device& dev, Cplx<R>* x, int nks, int nb, int npw, bool real) {
  ScopedTimer timer(dev, "orthonormalise: MRCQR");
  ArenaScope scope(dev.arena());
  const int c = std::min(3 * nb, npw);
  const int rows = real ? 2 * c : c;
  if (rows < nb) return false;
  const i64 sg = static_cast<i64>(nb) * nb, sy = static_cast<i64>(rows) * nb;
  void* y = dev.arena().alloc_bytes(static_cast<std::size_t>(nks) * nb * c * sizeof(c64));
  srtt_sketch(dev, x, npw, nb, nks, c, real, y);
  c64* r = dev.arena().alloc<c64>(nks * sg);
  if (geqrf_r_batched(dev, y, rows, nb, rows, sy, nks, real, r) != 0) return false;
  if (!std::isfinite(diag_ratio(dev, r, nb, nb, sg, nks))) return false;
  trsm_right_upper_batched(dev, r, nb, nb, sg, x, npw, npw, static_cast<i64>(nb) * npw, nks);
  return cholqr_pass(dev, x, nks, nb, npw, 0.0, real) == 0;
}

}  // namespace

template <class R>
int orthonormalize(Device& dev, Cplx<R>* x, int nks, int nband, int npw, bool real) {
  ScopedTimer timer(dev, std::is_same_v<R, double> ? "orthonormalise" : "orthonormalise (single)");
  constexpr bool dbl = std::is_same_v<R, double>;
  // Tier 0: Cholesky QR twice. Its bound holds orthogonality to O(u) for kappa(X) below about u^-1/2 (1e8
  // in double, 4e3 in single precision); beyond, the first factorisation may still succeed and leave the
  // set non-orthogonal (blueprint, silent failure 8). (Measured on the gate's sets with log-spaced singular
  // values, LAPACK's CholQR2 stayed at 3e-15 up to the factorisation's breakdown at kappa 3e8: there the
  // failure is loud.) The first factor's diagonal estimates kappa from below: above 1e6 (1e2 in single
  // precision) the set goes to tier 1.
  double kappa = 0.0;
  if (cholqr_pass(dev, x, nks, nband, npw, 0.0, real, &kappa) == 0 && kappa <= (dbl ? 1e6 : 1e2)) {
    const int bad2 = cholqr_pass(dev, x, nks, nband, npw, 0.0, real);
    LDFT_REQUIRE(bad2 == 0, "orthonormalisation failed in the second Cholesky pass (" << bad2 << " channels)");
    return 0;
  }
  // Tier 1: MRCQR, checked (a second plain pass where the first left more than the rounding)
  const double tol = dbl ? 1e-12 : 1e-5;
  if (mrcqr(dev, x, nks, nband, npw, real)) {
    double err = orthonormality_error(dev, x, nks, nband, npw, real);
    if (err > 0.1 * tol && cholqr_pass(dev, x, nks, nband, npw, 0.0, real) == 0)
      err = orthonormality_error(dev, x, nks, nband, npw, real);
    if (err <= tol) return 1;
  }
  // Tier 2: shifted Cholesky QR three times: G + s I is safely positive definite, two plain passes then
  // restore orthonormality (nearly dependent vectors). The shift dominates the Gram matrix's rounding.
  const double shift = dbl ? 1e-10 : 1e-5;
  const int bad = cholqr_pass(dev, x, nks, nband, npw, shift, real);
  LDFT_REQUIRE(bad == 0, "orthonormalisation failed: " << bad << " channels have linearly dependent vectors");
  for (int pass = 0; pass < 2; ++pass) {
    const int b = cholqr_pass(dev, x, nks, nband, npw, 0.0, real);
    LDFT_REQUIRE(b == 0, "orthonormalisation failed in a plain Cholesky pass after the shifted one (" << b
                                                                                                   << " channels)");
  }
  return 2;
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
double orthonormality_error(Device& dev, const Cplx<R>* x, int nks, int nband, int npw, bool real,
                            const Cplx<R>* sx_block) {
  ArenaScope scope(dev.arena());
  const i64 sx = static_cast<i64>(nband) * npw, sg = static_cast<i64>(nband) * nband;
  Cplx<R>* g = dev.arena().alloc<Cplx<R>>(nks * sg);
  wave_gemm(dev, real, 'C', 'N', nband, nband, npw, Cplx<R>{1, 0}, x, npw, sx, sx_block ? sx_block : x, npw, sx,
            Cplx<R>{0, 0}, g, nband, sg, nks);
  const int nb = nband;
  std::vector<Cplx<R>> h(static_cast<std::size_t>(nks) * sg);
  dev.download(h.data(), g, h.size() * sizeof(Cplx<R>));
  double err = 0.0;
  for (int ks = 0; ks < nks; ++ks)
    for (int j = 0; j < nb; ++j)
      for (int i = 0; i < nb; ++i) {
        const Cplx<R> v = h[static_cast<std::size_t>(ks) * sg + static_cast<std::size_t>(j) * nb + i];
        const double e = std::hypot(static_cast<double>(v.re) - (i == j ? 1.0 : 0.0), static_cast<double>(v.im));
        if (!std::isfinite(e)) return e;
        err = std::max(err, e);
      }
  return err;
}

template c64* promoted<double>(Device&, c64*, i64);
template c64* promoted<float>(Device&, c32*, i64);
template void demote<double>(Device&, const c64*, c64*, i64);
template void demote<float>(Device&, const c64*, c32*, i64);
template int orthonormalize<double>(Device&, c64*, int, int, int, bool);
template int orthonormalize<float>(Device&, c32*, int, int, int, bool);
template void orthonormalize_s<double>(Device&, c64*, c64*, int, int, int, bool);
template void orthonormalize_s<float>(Device&, c32*, c32*, int, int, int, bool);
template double orthonormality_error<double>(Device&, const c64*, int, int, int, bool, const c64*);
template double orthonormality_error<float>(Device&, const c32*, int, int, int, bool, const c32*);

}  // namespace ldft
