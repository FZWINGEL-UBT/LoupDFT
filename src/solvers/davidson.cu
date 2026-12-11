#include "solvers/davidson.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/lobpcg.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

Davidson::Davidson(Device& dev, Hamiltonian& ham, int nband)
    : dev_(dev), ham_(ham), nb_(nband), nks_(ham.nks()), npw_(ham.basis().npw_pad()) {
  LDFT_REQUIRE(nband > 0, "Davidson: nband must be positive");
  for (int ik = 0; ik < ham.basis().nk(); ++ik)
    LDFT_REQUIRE(2 * nband <= ham.basis().npw(ik),
                 "Davidson: " << nband << " bands need at least " << 2 * nband << " plane waves, k-point " << ik
                              << " has " << ham.basis().npw(ik));
  Arena& ar = dev.arena();
  const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
  x_ = ar.alloc_zero<c64>(n);
  hx_ = ar.alloc_zero<c64>(n);
  w_ = ar.alloc_zero<c64>(n);
  hw_ = ar.alloc_zero<c64>(n);
  t1_ = ar.alloc_zero<c64>(n);
  t2_ = ar.alloc_zero<c64>(n);
  d_eps_ = ar.alloc_zero<double>(static_cast<i64>(nks_) * nb_);
  eps_.assign(static_cast<std::size_t>(nks_) * nb_, 0.0);
}

void Davidson::randomize(unsigned seed) {
  random_start(dev_, ham_.basis(), nks_, nb_, seed, x_, -1, kslice_);
}

void Davidson::rayleigh_ritz_x() {
  const int nb = nb_, nks = nks_, npw = npw_;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  ArenaScope scope(dev_.arena());
  c64* hs = dev_.arena().alloc<c64>(nks * sg);
  wave_gemm(dev_, false, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, x_, npw, sx, hx_, npw, sx, c64{0.0, 0.0}, hs, nb, sg, nks);
  heev_batched(dev_, hs, nb, d_eps_, nks);
  wave_gemm(dev_, false, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, x_, npw, sx, hs, nb, sg, c64{0.0, 0.0}, t1_, npw, sx, nks);
  wave_gemm(dev_, false, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, hx_, npw, sx, hs, nb, sg, c64{0.0, 0.0}, t2_, npw, sx, nks);
  dev_.sync();  // hs is scratch
  std::swap(x_, t1_);
  std::swap(hx_, t2_);
}

DavidsonResult Davidson::solve(const DavidsonOptions& opt) {
  const int nb = nb_, nks = nks_, npw = npw_, nk = ham_.basis().nk();
  const int nconv = opt.nconv > 0 ? std::min(opt.nconv, nb) : nb;
  const i64 sx = static_cast<i64>(nb) * npw;
  const i64 nvec = static_cast<i64>(nks) * nb;
  const double* kin = ham_.basis().d_kin();
  DavidsonResult res;

  orthonormalize(dev_, x_, nks, nb, npw);
  ham_.apply(x_, hx_, nb);
  rayleigh_ritz_x();

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* d_norm = ar.alloc<double>(nvec);
  double* d_ekin = ar.alloc<double>(nvec);
  const int m = 2 * nb;
  const i64 sm = static_cast<i64>(m) * m;
  c64* hs = ar.alloc<c64>(nks * sm);
  double* d_w = ar.alloc<double>(static_cast<i64>(nks) * m);
  std::vector<double> norms(nvec);

  for (int it = 0;; ++it) {
    c64 *x = x_, *hx = hx_, *w = w_;
    double* eps = d_eps_;
    // residuals R = H x - eps x into w, and their norms
    parallel_for(dev_, nvec * npw, [=] __device__(i64 i) { w[i] = hx[i] - x[i] * eps[i / npw]; });
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) { return norm2(w[v * npw + g]); }, d_norm);
    dev_.download(norms.data(), d_norm, nvec * sizeof(double));
    double rmax = 0.0;
    if (opt.weights) {
      for (i64 v = 0; v < nvec; ++v) rmax = std::max(rmax, (*opt.weights)[v] * std::sqrt(norms[v]));
    } else {
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nconv; ++b) rmax = std::max(rmax, std::sqrt(norms[static_cast<std::size_t>(ks) * nb + b]));
    }
    if (opt.comm) rmax = opt.comm->allreduce(rmax, Comm::Op::Max);  // (several GPUs: the group's)
    res.max_residual = rmax;
    res.iterations = it;
    if (rmax <= opt.tol) {
      res.converged = true;
      break;
    }
    if (it >= opt.max_iter) break;

    // preconditioner of Teter, Payne and Allan, scaled by each band's kinetic energy; columns normalised
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) {
      const int ik = static_cast<int>((v / nb) % nk);
      const double t = kin[static_cast<i64>(ik) * npw + g];
      return t < 1e29 ? t * norm2(x[v * npw + g]) : 0.0;
    }, d_ekin);
    parallel_for(dev_, nvec * npw, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const int g = static_cast<int>(i % npw);
      const int ik = static_cast<int>((v / nb) % nk);
      const double ek = d_ekin[v] > 1e-12 ? d_ekin[v] : 1.0;
      const double xk = kin[static_cast<i64>(ik) * npw + g] / (1.5 * ek);
      const double p = 27.0 + xk * (18.0 + xk * (12.0 + 8.0 * xk));
      const double pre = xk < 1e20 ? p / (p + 16.0 * xk * xk * xk * xk) : 0.0;
      const double nrm = d_norm[v] > 0.0 ? 1.0 / sqrt(d_norm[v]) : 0.0;
      w[i] = w[i] * (pre * nrm);
    });

    // orthonormal block W orthogonal to X: project twice (the second pass removes what cancellation
    // left behind), then one CholeskyQR2, which mixes the columns of W only
    project_out(dev_, x_, nb, w_, nb, nks, npw);
    project_out(dev_, x_, nb, w_, nb, nks, npw);
    // Nearly dependent W (a block of 2 nb close to the basis size, or converged bands whose residuals are
    // rounding noise): the MRCQR / shifted tiers amplify what the projections left of X, and the
    // Rayleigh-Ritz below assumes [X, W] orthonormal; the vectors then drift (Si, 27 plane waves, 12-13
    // bands: orthonormality error 2e-4 to 1, 10 Dec 2026). Project and orthonormalise again until the
    // plain tier suffices.
    for (int pass = 0; orthonormalize(dev_, w_, nks, nb, npw) > 0 && pass < 3; ++pass) {
      project_out(dev_, x_, nb, w_, nb, nks, npw);
      project_out(dev_, x_, nb, w_, nb, nks, npw);
    }
    ham_.apply(w_, hw_, nb);

    // Rayleigh-Ritz in span[X, W]: upper triangle of the 2nb x 2nb matrix from three block products
    ScopedTimer rr_timer(dev_, "Rayleigh-Ritz (GEMM + eig)");
    dev_.zero(hs, static_cast<std::size_t>(nks) * sm * sizeof(c64));
    wave_gemm(dev_, false, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, x_, npw, sx, hx_, npw, sx, c64{0.0, 0.0}, hs, m, sm, nks);
    wave_gemm(dev_, false, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, x_, npw, sx, hw_, npw, sx, c64{0.0, 0.0},
              hs + static_cast<i64>(nb) * m, m, sm, nks);
    wave_gemm(dev_, false, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, w_, npw, sx, hw_, npw, sx, c64{0.0, 0.0},
              hs + static_cast<i64>(nb) * m + nb, m, sm, nks);
    heev_batched(dev_, hs, m, d_w, nks);
    // x_new = X Y_x + W Y_w, hx_new likewise (Y = lowest nb eigenvectors)
    wave_gemm(dev_, false, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, x_, npw, sx, hs, m, sm, c64{0.0, 0.0}, t1_, npw, sx, nks);
    wave_gemm(dev_, false, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, w_, npw, sx, hs + nb, m, sm, c64{1.0, 0.0}, t1_, npw, sx,
              nks);
    wave_gemm(dev_, false, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, hx_, npw, sx, hs, m, sm, c64{0.0, 0.0}, t2_, npw, sx, nks);
    wave_gemm(dev_, false, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, hw_, npw, sx, hs + nb, m, sm, c64{1.0, 0.0}, t2_, npw, sx,
              nks);
    parallel_for(dev_, nvec, [=] __device__(i64 v) { eps[v] = d_w[(v / nb) * m + v % nb]; });
    dev_.sync();
    std::swap(x_, t1_);
    std::swap(hx_, t2_);
  }
  dev_.download(eps_.data(), d_eps_, eps_.size() * sizeof(double));
  return res;
}

}  // namespace ldft
