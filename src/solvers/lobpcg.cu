#include "solvers/lobpcg.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

Lobpcg::Lobpcg(Device& dev, Hamiltonian& ham, int nband)
    : dev_(dev), ham_(ham), nb_(nband), nks_(ham.nks()), npw_(ham.basis().npw_pad()) {
  LDFT_REQUIRE(nband > 0, "LOBPCG: nband must be positive");
  for (int ik = 0; ik < ham.basis().nk(); ++ik)
    LDFT_REQUIRE(3 * nband <= ham.basis().npw(ik),
                 "LOBPCG: " << nband << " bands need at least " << 3 * nband << " plane waves, k-point " << ik
                            << " has " << ham.basis().npw(ik));
  Arena& ar = dev.arena();
  const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
  c64** bufs[10] = {&x_, &hx_, &w_, &hw_, &p_, &hp_, &t1_, &t2_, &t3_, &t4_};
  for (c64** b : bufs) *b = ar.alloc_zero<c64>(n);
  d_eps_ = ar.alloc_zero<double>(static_cast<i64>(nks_) * nb_);
  eps_.assign(static_cast<std::size_t>(nks_) * nb_, 0.0);
}

void Lobpcg::randomize(unsigned seed) {
  const PwBasis& basis = ham_.basis();
  const int nk = basis.nk();
  std::vector<c64> h(static_cast<std::size_t>(nks_) * nb_ * npw_, c64{0.0, 0.0});
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  for (int ks = 0; ks < nks_; ++ks) {
    const GSphere& s = basis.sphere(ks % nk);
    for (int b = 0; b < nb_; ++b)
      for (int g = 0; g < s.n(); ++g) {
        const double damp = 1.0 / (1.0 + 0.5 * s.q2[g]);
        h[(static_cast<std::size_t>(ks) * nb_ + b) * npw_ + g] = c64{dist(gen) * damp, dist(gen) * damp};
      }
  }
  dev_.upload(x_, h.data(), h.size() * sizeof(c64));
}

bool Lobpcg::orthonormalize_wp(bool with_p) {
  ScopedTimer timer(dev_, "orthonormalise");
  const int nb = nb_, nks = nks_, npw = npw_;
  const int m = with_p ? 2 * nb : nb;
  const i64 sx = static_cast<i64>(nb) * npw, sm = static_cast<i64>(m) * m;
  const c64 one{1.0, 0.0}, zero{0.0, 0.0}, minus{-1.0, 0.0};
  ArenaScope scope(dev_.arena());
  c64* g = dev_.arena().alloc<c64>(nks * sm);
  double* d_min = dev_.arena().alloc<double>(nks);
  std::vector<double> rmin(nks);
  if (with_p) {
    // unit columns for P (and the same scaling for H P): the Cholesky diagonal then measures the
    // conditioning of [W, P] and not the size of the last update
    const i64 nvec = static_cast<i64>(nks) * nb;
    double* d_n = dev_.arena().alloc<double>(nvec);
    c64 *p = p_, *hp = hp_;
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 gg) { return norm2(p[v * npw + gg]); }, d_n);
    parallel_for(dev_, nvec * npw, [=] __device__(i64 i) {
      const double n2 = d_n[i / npw];
      const double s = n2 > 0.0 ? 1.0 / sqrt(n2) : 0.0;
      p[i] = p[i] * s;
      hp[i] = hp[i] * s;
    });
  }
  for (int pass = 0; pass < 2; ++pass) {
    int bad = 1;
    for (int attempt = 0; attempt < (with_p ? 1 : 2) && bad; ++attempt) {
      dev_.zero(g, static_cast<std::size_t>(nks) * sm * sizeof(c64));
      gemm_batched(dev_, 'C', 'N', nb, nb, npw, one, w_, npw, sx, w_, npw, sx, zero, g, m, sm, nks);
      if (with_p) {
        gemm_batched(dev_, 'C', 'N', nb, nb, npw, one, w_, npw, sx, p_, npw, sx, zero, g + static_cast<i64>(nb) * m, m, sm,
                     nks);
        gemm_batched(dev_, 'C', 'N', nb, nb, npw, one, p_, npw, sx, p_, npw, sx, zero,
                     g + static_cast<i64>(nb) * m + nb, m, sm, nks);
      }
      if (attempt == 1) {
        // shifted factorisation of a nearly singular Gram matrix
        parallel_for(dev_, nks, [=] __device__(i64 ks) {
          c64* a = g + ks * sm;
          double tr = 0.0;
          for (int i = 0; i < m; ++i) tr += a[i * m + i].re;
          const double s = 1e-10 * tr / m;
          for (int i = 0; i < m; ++i) a[i * m + i].re += s;
        });
      }
      bad = potrf_batched(dev_, g, m, nks);
      if (bad && pass == 1) return false;  // cannot happen after a successful first pass; do not continue
    }
    if (bad) return false;  // rank deficient: nothing was changed in this pass (pass 0)
    if (with_p && pass == 0) {
      // smallest diagonal entry of R per channel: with unit columns, 1 / min^2 bounds the condition number
      // of the Gram matrix from below. An ill-conditioned [W, P] would amplify rounding in P and H P.
      parallel_for(dev_, nks, [=] __device__(i64 ks) {
        const c64* a = g + ks * sm;
        double mn = 1e300;
        for (int i = 0; i < m; ++i) mn = a[i * m + i].re < mn ? a[i * m + i].re : mn;
        d_min[ks] = mn;
      });
      dev_.download(rmin.data(), d_min, nks * sizeof(double));
      for (double v : rmin)
        if (!(v > 1e-4)) return false;
    }
    // [W P] R^-1 with R = [[R11, R12], [0, R22]]: W R11^-1, then (P - W' R12) R22^-1
    trsm_right_upper_batched(dev_, g, nb, m, sm, w_, npw, npw, sx, nks);
    trsm_right_upper_batched(dev_, g, nb, m, sm, hw_, npw, npw, sx, nks);
    if (with_p) {
      const c64* r12 = g + static_cast<i64>(nb) * m;
      const c64* r22 = g + static_cast<i64>(nb) * m + nb;
      gemm_batched(dev_, 'N', 'N', npw, nb, nb, minus, w_, npw, sx, r12, m, sm, one, p_, npw, sx, nks);
      gemm_batched(dev_, 'N', 'N', npw, nb, nb, minus, hw_, npw, sx, r12, m, sm, one, hp_, npw, sx, nks);
      trsm_right_upper_batched(dev_, r22, nb, m, sm, p_, npw, npw, sx, nks);
      trsm_right_upper_batched(dev_, r22, nb, m, sm, hp_, npw, npw, sx, nks);
    }
  }
  dev_.sync();
  return true;
}

EigenResult Lobpcg::solve(const EigenOptions& opt) {
  const int nb = nb_, nks = nks_, npw = npw_, nk = ham_.basis().nk();
  const int nconv = opt.nconv > 0 ? std::min(opt.nconv, nb) : nb;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  const i64 nvec = static_cast<i64>(nks) * nb;
  const double* kin = ham_.basis().d_kin();
  const c64 one{1.0, 0.0}, zero{0.0, 0.0}, minus{-1.0, 0.0};
  EigenResult res;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* d_norm = ar.alloc<double>(nvec);
  double* d_ekin = ar.alloc<double>(nvec);
  const int mmax = 3 * nb;
  c64* hs = ar.alloc<c64>(static_cast<i64>(nks) * mmax * mmax);
  c64* cc = ar.alloc<c64>(nks * sg);
  double* d_w = ar.alloc<double>(static_cast<i64>(nks) * mmax);
  std::vector<double> norms(nvec);

  // start: orthonormal X, H X, Rayleigh-Ritz within the block
  orthonormalize(dev_, x_, nks, nb, npw);
  ham_.apply(x_, hx_, nb);
  gemm_batched(dev_, 'C', 'N', nb, nb, npw, one, x_, npw, sx, hx_, npw, sx, zero, cc, nb, sg, nks);
  heev_batched(dev_, cc, nb, d_eps_, nks);
  gemm_batched(dev_, 'N', 'N', npw, nb, nb, one, x_, npw, sx, cc, nb, sg, zero, t1_, npw, sx, nks);
  gemm_batched(dev_, 'N', 'N', npw, nb, nb, one, hx_, npw, sx, cc, nb, sg, zero, t2_, npw, sx, nks);
  dev_.sync();
  std::swap(x_, t1_);
  std::swap(hx_, t2_);
  bool have_p = false;

  for (int it = 0;; ++it) {
    c64 *x = x_, *hx = hx_, *w = w_;
    double* eps = d_eps_;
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
    res.max_residual = rmax;
    res.iterations = it;
    if (rmax <= opt.tol) {
      res.converged = true;
      break;
    }
    if (it >= opt.max_iter) break;

    // W: preconditioned residuals (Teter, Payne, Allan), columns normalised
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
      const double pp = 27.0 + xk * (18.0 + xk * (12.0 + 8.0 * xk));
      const double pre = xk < 1e20 ? pp / (pp + 16.0 * xk * xk * xk * xk) : 0.0;
      const double nrm = d_norm[v] > 0.0 ? 1.0 / sqrt(d_norm[v]) : 0.0;
      w[i] = w[i] * (pre * nrm);
    });
    project_out(dev_, x_, nb, w_, nb, nks, npw);
    project_out(dev_, x_, nb, w_, nb, nks, npw);
    // unit columns again after the projection
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) { return norm2(w[v * npw + g]); }, d_norm);
    parallel_for(dev_, nvec * npw, [=] __device__(i64 i) {
      const double n2 = d_norm[i / npw];
      w[i] = w[i] * (n2 > 0.0 ? 1.0 / sqrt(n2) : 0.0);
    });
    ham_.apply(w_, hw_, nb);
    if (have_p) {
      // P <- P - X (X^H P), H P <- H P - H X (X^H P)
      ScopedTimer timer(dev_, "project out (GEMM)");
      gemm_batched(dev_, 'C', 'N', nb, nb, npw, one, x_, npw, sx, p_, npw, sx, zero, cc, nb, sg, nks);
      gemm_batched(dev_, 'N', 'N', npw, nb, nb, minus, x_, npw, sx, cc, nb, sg, one, p_, npw, sx, nks);
      gemm_batched(dev_, 'N', 'N', npw, nb, nb, minus, hx_, npw, sx, cc, nb, sg, one, hp_, npw, sx, nks);
    }
    if (have_p && !orthonormalize_wp(true)) have_p = false;
    if (!have_p) LDFT_REQUIRE(orthonormalize_wp(false), "LOBPCG: the residual block is rank deficient");

    // Rayleigh-Ritz in span[X, W, P]
    const int nblk = have_p ? 3 : 2;
    const int m = nblk * nb;
    const i64 sm = static_cast<i64>(m) * m;
    {
      ScopedTimer rr_timer(dev_, "Rayleigh-Ritz (GEMM + eig)");
      const c64* v[3] = {x_, w_, p_};
      const c64* hv[3] = {hx_, hw_, hp_};
      dev_.zero(hs, static_cast<std::size_t>(nks) * sm * sizeof(c64));
      for (int a = 0; a < nblk; ++a)
        for (int b = a; b < nblk; ++b)
          gemm_batched(dev_, 'C', 'N', nb, nb, npw, one, v[a], npw, sx, hv[b], npw, sx, zero,
                       hs + static_cast<i64>(b) * nb * m + a * nb, m, sm, nks);
      heev_batched(dev_, hs, m, d_w, nks);
      // new X and H X from all blocks; new P and H P from W and P only
      for (int a = 0; a < nblk; ++a) {
        const c64 beta = a == 0 ? zero : one;
        gemm_batched(dev_, 'N', 'N', npw, nb, nb, one, v[a], npw, sx, hs + a * nb, m, sm, beta, t1_, npw, sx, nks);
        gemm_batched(dev_, 'N', 'N', npw, nb, nb, one, hv[a], npw, sx, hs + a * nb, m, sm, beta, t2_, npw, sx, nks);
        if (a >= 1) {
          const c64 beta_p = a == 1 ? zero : one;
          gemm_batched(dev_, 'N', 'N', npw, nb, nb, one, v[a], npw, sx, hs + a * nb, m, sm, beta_p, t3_, npw, sx, nks);
          gemm_batched(dev_, 'N', 'N', npw, nb, nb, one, hv[a], npw, sx, hs + a * nb, m, sm, beta_p, t4_, npw, sx, nks);
        }
      }
      parallel_for(dev_, nvec, [=] __device__(i64 vv) { eps[vv] = d_w[(vv / nb) * m + vv % nb]; });
      dev_.sync();
    }
    std::swap(x_, t1_);
    std::swap(hx_, t2_);
    std::swap(p_, t3_);
    std::swap(hp_, t4_);
    have_p = true;
  }
  dev_.download(eps_.data(), d_eps_, eps_.size() * sizeof(double));
  return res;
}

}  // namespace ldft
