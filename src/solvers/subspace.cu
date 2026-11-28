#include "solvers/subspace.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"

namespace ldft {
namespace {

// One Cholesky-QR pass; shift > 0 adds shift * trace(G) / n to the diagonal of each Gram matrix.
// Returns the number of channels whose factorisation failed (x is then left unchanged for all).
int cholqr_pass(Device& dev, c64* x, int nks, int nb, int npw, double shift) {
  ArenaScope scope(dev.arena());
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  c64* g = dev.arena().alloc<c64>(nks * sg);
  gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, x, npw, sx, x, npw, sx, c64{0.0, 0.0}, g, nb, sg, nks);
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

int orthonormalize(Device& dev, c64* x, int nks, int nband, int npw) {
  ScopedTimer timer(dev, "orthonormalise");
  int tier = 0;
  if (cholqr_pass(dev, x, nks, nband, npw, 0.0) != 0) {
    // shifted pass: G + s I is safely positive definite; two plain passes then restore orthonormality
    tier = 1;
    const int bad = cholqr_pass(dev, x, nks, nband, npw, 1e-10);
    LDFT_REQUIRE(bad == 0, "orthonormalisation failed: " << bad << " channels have linearly dependent vectors");
  }
  const int bad2 = cholqr_pass(dev, x, nks, nband, npw, 0.0);
  LDFT_REQUIRE(bad2 == 0, "orthonormalisation failed in the second Cholesky pass (" << bad2 << " channels)");
  if (tier == 1) {
    const int bad3 = cholqr_pass(dev, x, nks, nband, npw, 0.0);
    LDFT_REQUIRE(bad3 == 0, "orthonormalisation failed in the third Cholesky pass (" << bad3 << " channels)");
  }
  return tier;
}

void project_out(Device& dev, const c64* x, int nbx, c64* w, int nbw, int nks, int npw) {
  ScopedTimer timer(dev, "project out (GEMM)");
  ArenaScope scope(dev.arena());
  const i64 sx = static_cast<i64>(nbx) * npw, sw = static_cast<i64>(nbw) * npw, sc = static_cast<i64>(nbx) * nbw;
  c64* c = dev.arena().alloc<c64>(nks * sc);
  gemm_batched(dev, 'C', 'N', nbx, nbw, npw, c64{1.0, 0.0}, x, npw, sx, w, npw, sw, c64{0.0, 0.0}, c, nbx, sc, nks);
  gemm_batched(dev, 'N', 'N', npw, nbw, nbx, c64{-1.0, 0.0}, x, npw, sx, c, nbx, sc, c64{1.0, 0.0}, w, npw, sw, nks);
  dev.sync();  // c is scratch
}

double orthonormality_error(Device& dev, const c64* x, int nks, int nband, int npw) {
  ArenaScope scope(dev.arena());
  const i64 sx = static_cast<i64>(nband) * npw, sg = static_cast<i64>(nband) * nband;
  c64* g = dev.arena().alloc<c64>(nks * sg);
  gemm_batched(dev, 'C', 'N', nband, nband, npw, c64{1.0, 0.0}, x, npw, sx, x, npw, sx, c64{0.0, 0.0}, g, nband, sg,
               nks);
  const int nb = nband;
  // maximum through a sum of large even powers would lose accuracy: download the (small) matrices instead
  std::vector<c64> h(static_cast<std::size_t>(nks) * sg);
  dev.download(h.data(), g, h.size() * sizeof(c64));
  double err = 0.0;
  for (int ks = 0; ks < nks; ++ks)
    for (int j = 0; j < nb; ++j)
      for (int i = 0; i < nb; ++i) {
        const c64 v = h[static_cast<std::size_t>(ks) * sg + static_cast<std::size_t>(j) * nb + i];
        err = std::max(err, std::hypot(v.re - (i == j ? 1.0 : 0.0), v.im));
      }
  return err;
}

}  // namespace ldft
