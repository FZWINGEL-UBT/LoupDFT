#include "solvers/chefsi.hpp"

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

Chefsi::Chefsi(Device& dev, Hamiltonian& ham, int nband, int degree, bool single_filter)
    : dev_(dev), ham_(ham), nb_(nband), nks_(ham.nks()), npw_(ham.basis().npw_pad()), degree_(degree) {
  LDFT_REQUIRE(nband > 0 && (degree == 0 || degree >= 2),
               "CheFSI: nband must be positive and the degree at least 2 (or 0: adaptive)");
  Arena& ar = dev.arena();
  const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
  x_ = ar.alloc_zero<c64>(n);
  y_ = ar.alloc_zero<c64>(n);
  z_ = ar.alloc_zero<c64>(n);
  hx_ = ar.alloc_zero<c64>(n);
  ov_ = ham.has_overlap();
  real_ = ham.basis().gamma_half();
  single_ = single_filter;
  if (ov_) {
    sx_ = ar.alloc_zero<c64>(n);
    ham.enable_s_inv(single_);
  }
  if (single_) {
    x32_ = ar.alloc_zero<c32>(n);
    y32_ = ar.alloc_zero<c32>(n);
    z32_ = ar.alloc_zero<c32>(n);
    r32_ = ar.alloc_zero<c32>(n);
    d_band_ = ar.alloc_zero<double>(static_cast<i64>(nks_) * nb_);
  }
  d_eps_ = ar.alloc_zero<double>(static_cast<i64>(nks_) * nb_);
  eps_.assign(static_cast<std::size_t>(nks_) * nb_, 0.0);
}

void Chefsi::randomize(unsigned seed) {
  random_start(dev_, ham_.basis(), nks_, nb_, seed, x_, -1, kslice_);
  have_ritz_ = false;
}

std::vector<ChefsiSpectrum> chefsi_spectrum(Device& dev, Hamiltonian& ham, const KSlice* slice, int steps, unsigned seed) {
  // Lanczos on one vector per channel; Gershgorin bounds of the tridiagonal matrix widened by last beta.
  const PwBasis& basis = ham.basis();
  const int nks = ham.nks(), npw = basis.npw_pad();
  const bool ov = ham.has_overlap();
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  const i64 n = static_cast<i64>(nks) * npw;
  c64* v = ar.alloc<c64>(n);
  c64* vp = ar.alloc_zero<c64>(n);
  c64* w = ar.alloc<c64>(n);
  double* d_s = ar.alloc<double>(nks);
  random_start(dev, basis, nks, 1, seed + 7919u, v, -1, slice);
  reduce_rows(dev, nks, npw, [=] __device__(i64 ks, i64 g) { return norm2(v[ks * npw + g]); }, d_s);
  parallel_for(dev, n, [=] __device__(i64 i) { v[i] = v[i] * (1.0 / sqrt(d_s[i / npw])); });
  // With an overlap: Lanczos of S^-1 H in the S inner product (sw holds S w for the norms)
  c64* sw = ov ? ar.alloc<c64>(n) : nullptr;
  auto s_norm2 = [&](c64* a, double* out) {  // out[ks] = a^H S a (or |a|^2)
    if (ov) {
      ham.apply_s(a, sw, 1);
      c64* s = sw;
      reduce_rows(dev, nks, npw, [=] __device__(i64 ks, i64 g) {
        const c64 p = a[ks * npw + g], q = s[ks * npw + g];
        return p.re * q.re + p.im * q.im;
      }, out);
    } else {
      reduce_rows(dev, nks, npw, [=] __device__(i64 ks, i64 g) { return norm2(a[ks * npw + g]); }, out);
    }
  };
  std::vector<double> alpha(static_cast<std::size_t>(nks) * steps), beta(static_cast<std::size_t>(nks) * (steps + 1), 0.0);
  std::vector<double> hs(nks);
  double* d_b = ar.alloc_zero<double>(nks);
  if (ov) {  // S-normalise the start
    s_norm2(v, d_s);
    parallel_for(dev, n, [=] __device__(i64 i) { v[i] = v[i] * (1.0 / sqrt(d_s[i / npw])); });
  }
  for (int j = 0; j < steps; ++j) {
    ham.apply(v, w, 1);
    // alpha = Re <v|w>  (= Re v^H S (S^-1 H v))
    reduce_rows(dev, nks, npw, [=] __device__(i64 ks, i64 g) {
      const c64 a = v[ks * npw + g], b = w[ks * npw + g];
      return a.re * b.re + a.im * b.im;
    }, d_s);
    dev.download(hs.data(), d_s, nks * sizeof(double));
    for (int ks = 0; ks < nks; ++ks) alpha[static_cast<std::size_t>(ks) * steps + j] = hs[ks];
    if (ov) ham.apply_s_inv(w, w, 1);
    // w <- w - alpha v - beta v_prev ; beta_next = |w| (S norm)
    parallel_for(dev, n, [=] __device__(i64 i) {
      const i64 ks = i / npw;
      w[i] = w[i] - v[i] * d_s[ks] - vp[i] * d_b[ks];
    });
    s_norm2(w, d_b);
    dev.download(hs.data(), d_b, nks * sizeof(double));
    for (int ks = 0; ks < nks; ++ks) {
      hs[ks] = std::sqrt(hs[ks]);
      beta[static_cast<std::size_t>(ks) * (steps + 1) + j + 1] = hs[ks];
    }
    dev.upload(d_b, hs.data(), nks * sizeof(double));
    // v_prev <- v, v <- w / beta
    parallel_for(dev, n, [=] __device__(i64 i) {
      const double b = d_b[i / npw];
      vp[i] = v[i];
      v[i] = b > 0.0 ? w[i] * (1.0 / b) : c64{0.0, 0.0};
    });
  }
  std::vector<ChefsiSpectrum> bound(nks);
  for (int ks = 0; ks < nks; ++ks) {
    double a = 1e300, b = -1e300;
    for (int j = 0; j < steps; ++j) {
      const double bl = beta[static_cast<std::size_t>(ks) * (steps + 1) + j];
      const double br = j + 1 < steps ? beta[static_cast<std::size_t>(ks) * (steps + 1) + j + 1] : 0.0;
      a = std::min(a, alpha[static_cast<std::size_t>(ks) * steps + j] - bl - br);
      b = std::max(b, alpha[static_cast<std::size_t>(ks) * steps + j] + bl + br);
    }
    const double last = beta[static_cast<std::size_t>(ks) * (steps + 1) + steps];
    bound[ks] = {a - last, b + last};
  }
  return bound;
}

void Chefsi::filter_single(int degree, const std::vector<double>& par, const double* d_par, double* d_coef) {
  const int nb = nb_, nks = nks_, npw = npw_;
  const i64 nvec = static_cast<i64>(nks) * nb, ntot = nvec * npw;
  // r = A x - eps x in double, rounded; d_0 = 0, d_1 = (sigma_1 / e) r
  {
    const c64 *x = x_, *hx = hx_;
    const double* eps = d_eps_;
    c32 *r = r32_, *d0 = x32_, *d1 = y32_;
    parallel_for(dev_, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw, ks = v / nb;
      const c64 res = hx[i] - x[i] * eps[v];
      const double f = d_par[3 * ks + 2] / d_par[3 * ks + 1];
      r[i] = c32{static_cast<float>(res.re), static_cast<float>(res.im)};
      d0[i] = c32{0.0f, 0.0f};
      d1[i] = c32{static_cast<float>(res.re * f), static_cast<float>(res.im * f)};
    });
  }
  // the scalars c_k = p_k(eps) per band, on the host
  std::vector<double> cprev(static_cast<std::size_t>(nvec), 1.0), ccur(static_cast<std::size_t>(nvec)), g(static_cast<std::size_t>(nvec));
  for (int ks = 0; ks < nks; ++ks)
    for (int b = 0; b < nb; ++b) {
      const std::size_t v = static_cast<std::size_t>(ks) * nb + b;
      ccur[v] = (eps_[v] - par[3 * ks]) * par[3 * ks + 2] / par[3 * ks + 1];
    }
  std::vector<double> sigma(nks), coef(static_cast<std::size_t>(nks) * 2);
  for (int ks = 0; ks < nks; ++ks) sigma[ks] = par[3 * ks + 2];
  double* d_g = d_band_;
  for (int k = 2; k <= degree; ++k) {
    for (int ks = 0; ks < nks; ++ks) {
      const double s2 = 1.0 / (2.0 / par[3 * ks + 2] - sigma[ks]);
      coef[2 * ks] = 2.0 * s2 / par[3 * ks + 1];
      coef[2 * ks + 1] = sigma[ks] * s2;
      sigma[ks] = s2;
      for (int b = 0; b < nb; ++b) {
        const std::size_t v = static_cast<std::size_t>(ks) * nb + b;
        g[v] = coef[2 * ks] * ccur[v];
        const double cn = coef[2 * ks] * (eps_[v] - par[3 * ks]) * ccur[v] - coef[2 * ks + 1] * cprev[v];
        cprev[v] = ccur[v];
        ccur[v] = cn;
      }
    }
    dev_.upload(d_coef, coef.data(), coef.size() * sizeof(double));
    dev_.upload(d_g, g.data(), g.size() * sizeof(double));
    ham_.apply(y32_, z32_, nb);
    if (ov_) ham_.apply_s_inv(z32_, z32_, nb);
    c32 *x = x32_, *y = y32_, *z = z32_;
    const c32* r = r32_;
    parallel_for(dev_, ntot, [=] __device__(i64 i) {
      const i64 v = i / npw, ks = v / nb;
      const float c = static_cast<float>(d_par[3 * ks]), a = static_cast<float>(d_coef[2 * ks]);
      const float b = static_cast<float>(d_coef[2 * ks + 1]), gv = static_cast<float>(d_g[v]);
      z[i] = (z[i] - y[i] * c) * a - x[i] * b + r[i] * gv;
    });
    c32* old = x32_;
    x32_ = y32_;
    y32_ = z32_;
    z32_ = old;
  }
  // the filtered block: c_m x + d_m
  dev_.upload(d_g, ccur.data(), ccur.size() * sizeof(double));
  {
    c64* x = x_;
    const c32* d = y32_;
    parallel_for(dev_, ntot, [=] __device__(i64 i) {
      const double cm = d_g[i / npw];
      x[i] = c64{x[i].re * cm + static_cast<double>(d[i].re), x[i].im * cm + static_cast<double>(d[i].im)};
    });
  }
}

EigenResult Chefsi::solve(const EigenOptions& opt) {
  const int nb = nb_, nks = nks_, npw = npw_;
  const int nconv = opt.nconv > 0 ? std::min(opt.nconv, nb) : nb;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  const i64 nvec = static_cast<i64>(nks) * nb;
  const i64 ntot = nvec * npw;
  EigenResult res;
  if (ov_) {
    const int neg = ham_.s_negative_directions();
    LDFT_REQUIRE(neg == 0, "CheFSI: the overlap operator S of these data sets is indefinite on this basis ("
                               << neg << " negative directions at a k-point), so S^-1 H has complex eigenvalues "
                                  "and cannot be filtered: use the lobpcg eigensolver");
  }
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  c64* hs = ar.alloc<c64>(nks * sg);
  double* d_norm = ar.alloc<double>(nvec);
  double* d_par = ar.alloc<double>(static_cast<i64>(nks) * 3);  // per channel: c, e, sigma1
  double* d_coef = ar.alloc<double>(static_cast<i64>(nks) * 2);
  std::vector<double> norms(nvec), par(static_cast<std::size_t>(nks) * 3);

  // Rayleigh-Ritz of the current block: orthonormalise, H x, rotate; returns the residual maximum
  auto rayleigh_ritz = [&]() {
    orthonormalize(dev_, x_, nks, nb, npw, real_);
    if (ov_) {
      ham_.apply_s(x_, sx_, nb);
      orthonormalize_s(dev_, x_, sx_, nks, nb, npw, real_);
    }
    ham_.apply(x_, hx_, nb);
    wave_gemm(dev_, real_, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, x_, npw, sx, hx_, npw, sx, c64{0.0, 0.0}, hs, nb, sg, nks);
    heev_batched(dev_, hs, nb, d_eps_, nks, real_);
    wave_gemm(dev_, real_, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, x_, npw, sx, hs, nb, sg, c64{0.0, 0.0}, y_, npw, sx, nks);
    wave_gemm(dev_, real_, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, hx_, npw, sx, hs, nb, sg, c64{0.0, 0.0}, z_, npw, sx, nks);
    dev_.sync();
    std::swap(x_, y_);
    std::swap(hx_, z_);
    if (ov_) {  // y_ (the old x) is free: rotate S x into it
      wave_gemm(dev_, real_, 'N', 'N', npw, nb, nb, c64{1.0, 0.0}, sx_, npw, sx, hs, nb, sg, c64{0.0, 0.0}, y_, npw, sx, nks);
      dev_.sync();
      std::swap(sx_, y_);
    }
    dev_.download(eps_.data(), d_eps_, eps_.size() * sizeof(double));
    c64 *x = ov_ ? sx_ : x_, *hx = hx_;
    double* eps = d_eps_;
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) {
      const c64 r = hx[v * npw + g] - x[v * npw + g] * eps[v];
      return norm2(r);
    }, d_norm);
    dev_.download(norms.data(), d_norm, nvec * sizeof(double));
    if (ov_) ham_.apply_s_inv(hx_, hx_, nb);  // the filter's first step needs S^-1 H x
    double rmax = 0.0;
    if (opt.weights) {
      for (i64 v = 0; v < nvec; ++v) rmax = std::max(rmax, (*opt.weights)[v] * std::sqrt(norms[v]));
    } else {
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nconv; ++b) rmax = std::max(rmax, std::sqrt(norms[static_cast<std::size_t>(ks) * nb + b]));
    }
    if (opt.comm) rmax = opt.comm->allreduce(rmax, Comm::Op::Max);  // (several GPUs: the group's)
    return rmax;
  };

  // the potential may have changed since the last call: refresh H x and the Ritz values
  res.max_residual = rayleigh_ritz();
  have_ritz_ = true;
  const auto spectrum = chefsi_spectrum(dev_, ham_, kslice_, 10, 12345u);

  for (int it = 0;; ++it) {
    res.iterations = it;
    if (res.max_residual <= opt.tol) {
      res.converged = true;
      break;
    }
    if (it >= opt.max_iter) break;

    // filter bounds per channel: damp [a, b], a = highest Ritz value of the block; a0 = lowest
    for (int ks = 0; ks < nks; ++ks) {
      const double a0 = eps_[static_cast<std::size_t>(ks) * nb];
      double a = eps_[static_cast<std::size_t>(ks) * nb + nb - 1];
      const double b = std::max(spectrum[ks].high, a + 1e-3);
      if (a <= a0) a = a0 + 1e-3 * (b - a0);
      const double e = 0.5 * (b - a), c = 0.5 * (b + a);
      par[3 * ks] = c;
      par[3 * ks + 1] = e;
      par[3 * ks + 2] = e / (a0 - c);  // sigma_1
    }
    dev_.upload(d_par, par.data(), par.size() * sizeof(double));
    int degree = degree_;
    if (degree == 0) {
      // the slowest band that still has to converge (norms: the last Rayleigh-Ritz step's residuals)
      int need = kMinDegree;
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nb; ++b) {
          const std::size_t v = static_cast<std::size_t>(ks) * nb + b;
          const double w = opt.weights ? (*opt.weights)[v] : (b < nconv ? 1.0 : 0.0);
          const double r = w * std::sqrt(norms[v]);
          if (!(r > opt.tol)) continue;
          const double t = std::fabs((eps_[v] - par[3 * ks]) / par[3 * ks + 1]);
          if (t <= 1.0 + 1e-9) {
            need = kMaxDegree;
            continue;
          }
          const double gain = std::log(t + std::sqrt(t * t - 1.0));
          need = std::max(need, static_cast<int>(std::ceil(std::log(r / opt.tol) / gain)));
        }
      degree = std::min(need, kMaxDegree);
      if (opt.comm) degree = static_cast<int>(opt.comm->allreduce(static_cast<i64>(degree), Comm::Op::Max));
    }
    last_degree_ = degree;
    if (single_) {
      filter_single(degree, par, d_par, d_coef);
      res.max_residual = rayleigh_ritz();
      continue;
    }

    // y = (H x - c x) sigma1 / e      (hx_ holds H x from the Rayleigh-Ritz step; S^-1 H x with S)
    {
      c64 *x = x_, *y = y_, *hx = hx_;
      parallel_for(dev_, ntot, [=] __device__(i64 i) {
        const i64 ks = (i / npw) / nb;
        const double c = d_par[3 * ks], e = d_par[3 * ks + 1], s1 = d_par[3 * ks + 2];
        y[i] = (hx[i] - x[i] * c) * (s1 / e);
      });
    }
    // three-term recurrence; sigma is advanced on the host (scalars per channel)
    std::vector<double> sigma(nks), sigma2(nks), coef(static_cast<std::size_t>(nks) * 2);
    for (int ks = 0; ks < nks; ++ks) sigma[ks] = par[3 * ks + 2];
    for (int k = 2; k <= degree; ++k) {
      for (int ks = 0; ks < nks; ++ks) {
        const double s1 = par[3 * ks + 2];
        sigma2[ks] = 1.0 / (2.0 / s1 - sigma[ks]);
        coef[2 * ks] = 2.0 * sigma2[ks] / par[3 * ks + 1];  // multiplies (H y - c y)
        coef[2 * ks + 1] = sigma[ks] * sigma2[ks];          // multiplies x
        sigma[ks] = sigma2[ks];
      }
      dev_.upload(d_coef, coef.data(), coef.size() * sizeof(double));
      ham_.apply(y_, z_, nb);
      if (ov_) ham_.apply_s_inv(z_, z_, nb);
      c64 *x = x_, *y = y_, *z = z_;
      // z <- coef0 (H y - c y) - coef1 x ; then x <- y, y <- z by pointer rotation
      parallel_for(dev_, ntot, [=] __device__(i64 i) {
        const i64 ks = (i / npw) / nb;
        z[i] = (z[i] - y[i] * d_par[3 * ks]) * d_coef[2 * ks] - x[i] * d_coef[2 * ks + 1];
      });
      c64* old_x = x_;
      x_ = y_;
      y_ = z_;
      z_ = old_x;
    }
    std::swap(x_, y_);  // the filtered block is the last y
    res.max_residual = rayleigh_ritz();
  }
  return res;
}

}  // namespace ldft
