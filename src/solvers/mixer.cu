#include "solvers/mixer.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/parallel_for.cuh"

namespace ldft {
namespace {

// Solve the regularized Anderson normal equations; an empty result signals a history restart.
std::vector<double> solve_history(std::vector<double> a, const std::vector<double>& b) {
  const int m = static_cast<int>(b.size());
  double dmax = 0.0, dmin = 1e300;
  for (int i = 0; i < m; ++i) {
    dmax = std::max(dmax, a[i * m + i]);
    dmin = std::min(dmin, a[i * m + i]);
  }
  for (int i = 0; i < m; ++i) a[i * m + i] += 1e-12 * dmax;  // Tikhonov
  if (!(dmax > 0.0 && dmin > 1e-14 * dmax)) return {};
  std::vector<double>& l = a;
  for (int j = 0; j < m; ++j) {
    double d = l[j * m + j];
    for (int k = 0; k < j; ++k) d -= l[j * m + k] * l[j * m + k];
    if (!(d > 1e-13 * dmax)) return {};
    l[j * m + j] = std::sqrt(d);
    for (int i = j + 1; i < m; ++i) {
      double v = l[i * m + j];
      for (int k = 0; k < j; ++k) v -= l[i * m + k] * l[j * m + k];
      l[i * m + j] = v / l[j * m + j];
    }
  }
  std::vector<double> gamma(m, 0.0);
  std::vector<double> y(m);
  for (int i = 0; i < m; ++i) {
    double v = b[i];
    for (int k = 0; k < i; ++k) v -= l[i * m + k] * y[k];
    y[i] = v / l[i * m + i];
  }
  for (int i = m - 1; i >= 0; --i) {
    double v = y[i];
    for (int k = i + 1; k < m; ++k) v -= l[k * m + i] * gamma[k];
    gamma[i] = v / l[i * m + i];
  }
  return gamma;
}

}  // namespace

Mixer::Mixer(Device& dev, const PwBasis& basis, int ncomp, const MixerOptions& opt)
    : dev_(dev), basis_(basis), ncomp_(ncomp), ng_(basis.ng()), opt_(opt), len_(static_cast<i64>(ncomp) * basis.ng()) {
  LDFT_REQUIRE(opt.history >= 1, "mixer history must be at least 1");
  LDFT_REQUIRE(opt.fcc_repeats >= 0, "mix_fcc_repeats must be nonnegative");
  Arena& ar = dev.arena();
  hist_x_ = ar.alloc_zero<c64>(opt.history * len_);
  hist_r_ = ar.alloc_zero<c64>(opt.history * len_);
  last_x_ = ar.alloc_zero<c64>(len_);
  last_r_ = ar.alloc_zero<c64>(len_);
  res_ = ar.alloc_zero<c64>(len_);
  if (ncomp == 1 && opt.fcc_repeats > 0) {
    const int repeats = opt.fcc_repeats;
    const auto& miller = basis.rho_sphere().miller;
    std::vector<unsigned char> mask(ng_);
    for (int g = 0; g < ng_; ++g) {
      const auto* hkl = miller.data() + 3 * static_cast<std::size_t>(g);
      // Conventional FCC reciprocal indices are either all even or all odd.
      const int h = hkl[0], k = hkl[1], l = hkl[2];
      mask[g] = h % repeats == 0 && k % repeats == 0 && l % repeats == 0 &&
                ((h / repeats) & 1) == ((k / repeats) & 1) && ((k / repeats) & 1) == ((l / repeats) & 1);
    }
    const auto members = std::count(mask.begin(), mask.end(), 1);
    if (members > 1 && members < ng_) {  // G=0 alone cannot supply a charge-conserving history.
      fcc_group_ = ar.alloc<unsigned char>(ng_);
      dev_.upload(fcc_group_, mask.data(), mask.size());
      dev_.sync();
    }
  }
}

double Mixer::dot(const c64* a, const c64* b, int group) const {
  const auto* fcc = group >= 0 ? fcc_group_ : nullptr;
  const double* g2v = basis_.d_rho_g2();
  const int ng = ng_;
  const double q1sq = opt_.metric_q1 * opt_.metric_q1;
  // weight of the G = 0 component: that of the shortest non-zero G (index 1 in the sorted sphere)
  const auto s = reduce_sum<1>(dev_, len_, [=] __device__(i64 i, double* acc) {
    const int g = static_cast<int>(i % ng);
    if (fcc && fcc[g] != group) return;
    const double g2 = g2v[g > 0 ? g : (ng > 1 ? 1 : 0)];
    const double w = g2 > 1e-14 ? (g2 + q1sq) / g2 : 1.0;
    acc[0] += w * (a[i].re * b[i].re + a[i].im * b[i].im);
  });
  return s[0];
}

int Mixer::ldos_solve(const c64* b, c64* y, double tol, int max_iter) {
  LDFT_REQUIRE(grid_ && ldos_r_, "LDOS preconditioner: no local density of states set");
  const int ng = ng_;
  const i64 n = grid_->nfft();
  const double* g2v = basis_.d_rho_g2();
  const double* dloc = ldos_r_;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* vr = ar.alloc<double>(n);
  c64* vg = ar.alloc<c64>(ng);
  c64* w = ar.alloc<c64>(ng);
  const int m = max_iter;
  c64* basis = ar.alloc<c64>(static_cast<i64>(m + 1) * ng);
  const auto dsum = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) { acc[0] += dloc[r]; });
  const double dtot = dsum[0];
  // Right preconditioner of the Krylov solve: the operator of a homogeneous metal with the cell's mean
  // density of states, whose inverse is the Kerker filter G^2 / (G^2 + 4 pi <D>). Without it the iteration
  // count grows with the cell's longest dimension (condition number 1 + 4 pi D / G_min^2).
  const double q2 = 4.0 * 3.14159265358979323846 * dtot / static_cast<double>(n);
  c64* z = ar.alloc<c64>(ng);
  auto precondition = [&](const c64* in, c64* out) {
    parallel_for(dev_, ng, [=] __device__(i64 g) {
      const double g2 = g2v[g];
      out[g] = g2 > 1e-14 ? in[g] * (g2 / (g2 + q2)) : in[g];
    });
  };
  auto rdot = [&](const c64* a, const c64* c) {
    const auto t = reduce_sum<1>(dev_, ng, [=] __device__(i64 g, double* acc) { acc[0] += a[g].re * c[g].re + a[g].im * c[g].im; });
    return t[0];
  };
  // out = (1 - chi0 v_c) in = in + D (v - <D v> / <D>), v = v_c in
  auto apply = [&](const c64* in, c64* out) {
    parallel_for(dev_, ng, [=] __device__(i64 g) {
      const double g2 = g2v[g];
      vg[g] = g2 > 1e-14 ? in[g] * (4.0 * 3.14159265358979323846 / g2) : c64{0.0, 0.0};
    });
    grid_->g_to_r(vg, vr);
    double mean = 0.0;
    if (dtot > 0.0) {
      const auto t = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) { acc[0] += dloc[r] * vr[r]; });
      mean = t[0] / dtot;
    }
    parallel_for(dev_, n, [=] __device__(i64 r) { vr[r] = dloc[r] * (vr[r] - mean); });
    grid_->r_to_g(vr, out);
    parallel_for(dev_, ng, [=] __device__(i64 g) { out[g] += in[g]; });
  };
  const double bnorm = std::sqrt(rdot(b, b));
  dev_.zero(y, static_cast<std::size_t>(ng) * sizeof(c64));
  if (!(bnorm > 0.0) || !(dtot > 0.0)) {
    // no metal anywhere (or nothing to solve): the operator is the identity
    dev_.copy(y, b, static_cast<std::size_t>(ng) * sizeof(c64));
    return 0;
  }
  // GMRES from y = 0 with modified Gram-Schmidt; the small least-squares problem on the host
  std::vector<double> h(static_cast<std::size_t>(m + 1) * m, 0.0), cs(m), sn(m), gvec(m + 1, 0.0);
  {
    c64* v0 = basis;
    const double inv = 1.0 / bnorm;
    parallel_for(dev_, ng, [=] __device__(i64 g) { v0[g] = b[g] * inv; });
  }
  gvec[0] = bnorm;
  int k = 0;
  for (; k < m; ++k) {
    c64* vk = basis + static_cast<i64>(k) * ng;
    precondition(vk, z);
    apply(z, w);
    for (int j = 0; j <= k; ++j) {
      const c64* vj = basis + static_cast<i64>(j) * ng;
      const double hjk = rdot(vj, w);
      h[j * m + k] = hjk;
      parallel_for(dev_, ng, [=] __device__(i64 g) { w[g] -= vj[g] * hjk; });
    }
    const double hn = std::sqrt(rdot(w, w));
    h[(k + 1) * m + k] = hn;
    if (hn > 0.0) {
      c64* vn = basis + static_cast<i64>(k + 1) * ng;
      const double inv = 1.0 / hn;
      parallel_for(dev_, ng, [=] __device__(i64 g) { vn[g] = w[g] * inv; });
    }
    // Givens rotations on column k
    for (int j = 0; j < k; ++j) {
      const double a = h[j * m + k], c = h[(j + 1) * m + k];
      h[j * m + k] = cs[j] * a + sn[j] * c;
      h[(j + 1) * m + k] = -sn[j] * a + cs[j] * c;
    }
    const double a = h[k * m + k], c = h[(k + 1) * m + k];
    const double rr = std::hypot(a, c);
    cs[k] = rr > 0.0 ? a / rr : 1.0;
    sn[k] = rr > 0.0 ? c / rr : 0.0;
    h[k * m + k] = rr;
    h[(k + 1) * m + k] = 0.0;
    gvec[k + 1] = -sn[k] * gvec[k];
    gvec[k] = cs[k] * gvec[k];
    if (std::fabs(gvec[k + 1]) <= tol * bnorm || hn == 0.0) {
      ++k;
      break;
    }
  }
  // back substitution, y = M^-1 sum_j c_j v_j
  std::vector<double> coef(k, 0.0);
  for (int i = k - 1; i >= 0; --i) {
    double t = gvec[i];
    for (int j = i + 1; j < k; ++j) t -= h[i * m + j] * coef[j];
    coef[i] = t / h[i * m + i];
  }
  for (int j = 0; j < k; ++j) {
    const c64* vj = basis + static_cast<i64>(j) * ng;
    const double cj = coef[j];
    parallel_for(dev_, ng, [=] __device__(i64 g) { w[g] = (j == 0 ? c64{0.0, 0.0} : w[g]) + vj[g] * cj; });
  }
  if (k > 0) precondition(w, y);
  dev_.sync();
  return k;
}

double Mixer::mix(const c64* x_in, const c64* x_out, c64* x_next, const std::vector<double>* aux_in,
                  const std::vector<double>* aux_out, std::vector<double>* aux_next) {
  const i64 len = len_;
  const int ng = ng_, hist = opt_.history;
  c64 *res = res_, *last_x = last_x_, *last_r = last_r_;
  parallel_for(dev_, len, [=] __device__(i64 i) { res[i] = x_out[i] - x_in[i]; });
  // auxiliary quantities: residual and inner product on the host
  const bool aux = aux_in != nullptr;
  LDFT_REQUIRE(!aux || (aux_out && aux_next && aux_in->size() == aux_out->size()), "mixer: auxiliary vectors do not fit");
  const std::size_t na = aux ? aux_in->size() : 0;
  const double vol = basis_.lattice().volume();
  const double aw = opt_.aux_weight / (vol * vol);
  auto adot = [&](const std::vector<double>& a, const std::vector<double>& b) {
    double t = 0.0;
    for (std::size_t i = 0; i < na; ++i) t += a[i] * b[i];
    return aw * t;
  };
  std::vector<double> ares(na);
  for (std::size_t i = 0; i < na; ++i) ares[i] = (*aux_out)[i] - (*aux_in)[i];
  if (aux && hist_ax_.empty()) {
    hist_ax_.assign(hist, std::vector<double>(na, 0.0));
    hist_ar_.assign(hist, std::vector<double>(na, 0.0));
  }
  const double rnorm = std::sqrt(std::max(0.0, dot(res, res) + (aux ? adot(ares, ares) : 0.0)));

  if (have_last_) {
    // store the newest differences
    c64* hx = hist_x_ + head_ * len;
    c64* hr = hist_r_ + head_ * len;
    parallel_for(dev_, len, [=] __device__(i64 i) {
      hx[i] = x_in[i] - last_x[i];
      hr[i] = res[i] - last_r[i];
    });
    for (std::size_t i = 0; i < na; ++i) {
      hist_ax_[head_][i] = (*aux_in)[i] - last_ax_[i];
      hist_ar_[head_][i] = ares[i] - last_ar_[i];
    }
    head_ = (head_ + 1) % hist;
    count_ = std::min(count_ + 1, hist);
  }
  parallel_for(dev_, len, [=] __device__(i64 i) {
    last_x[i] = x_in[i];
    last_r[i] = res[i];
  });
  have_last_ = true;
  if (aux) {
    last_ax_ = *aux_in;
    last_ar_ = ares;
  }

  // least squares for the Anderson coefficients gamma: min | R - sum_j gamma_j dR_j |
  const unsigned char* groups = !aux && !ldos_r_ ? fcc_group_ : nullptr;
  int m = count_;
  auto fit = [&](int group) {
    std::vector<double> a(static_cast<std::size_t>(m) * m), b(m);
    for (int i = 0; i < m; ++i) {
      b[i] = dot(hist_r_ + i * len, res, group) + (aux ? adot(hist_ar_[i], ares) : 0.0);
      for (int j = i; j < m; ++j)
        a[i * m + j] = a[j * m + i] =
            dot(hist_r_ + i * len, hist_r_ + j * len, group) + (aux ? adot(hist_ar_[i], hist_ar_[j]) : 0.0);
    }
    return solve_history(std::move(a), b);
  };
  std::vector<double> gamma, gamma_fcc;
  if (m > 0) {
    if (groups) {
      gamma = fit(0);
      gamma_fcc = fit(1);
      // Perfect translations or a sparse residual may leave one group's history singular.
      // In that case recover the usual joint fit, including the standard restart if necessary.
      if (gamma.empty() || gamma_fcc.empty()) groups = nullptr;
    }
    if (!groups) gamma = fit(-1);
    if (gamma.empty()) {
      count_ = 0;
      head_ = 0;
      m = 0;
    }
  }

  // x_bar = x - sum gamma dx, r_bar = R - sum gamma dR, next = x_bar + P r_bar
  c64* xbar = x_next;
  parallel_for(dev_, len, [=] __device__(i64 i) { xbar[i] = x_in[i]; });
  for (int j = 0; j < m; ++j) {
    const double gj = gamma[j], fj = groups ? gamma_fcc[j] : gj;
    const c64* hx = hist_x_ + j * len;
    const c64* hr = hist_r_ + j * len;
    parallel_for(dev_, len, [=] __device__(i64 i) {
      const double coefficient = groups && groups[i] ? fj : gj;
      xbar[i] -= hx[i] * coefficient;
      res[i] -= hr[i] * coefficient;
    });
  }
  const double* g2v = basis_.d_rho_g2();
  const double alpha = opt_.alpha, alpha_mag = opt_.alpha_mag;
  double q0sq = opt_.kerker_q0 * opt_.kerker_q0;
  last_ldos_it_ = 0;
  if (ldos_r_) {
    // the charge residual becomes the screened one; the plain step alpha follows below
    ArenaScope scope(dev_.arena());
    c64* y = dev_.arena().alloc<c64>(ng);
    last_ldos_it_ = ldos_solve(res, y);
    dev_.copy(res, y, static_cast<std::size_t>(ng) * sizeof(c64));
    dev_.sync();
    q0sq = 0.0;
  }
  parallel_for(dev_, len, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % ng);
    const int comp = static_cast<int>(i / ng);
    double p;
    if (comp == 0) {
      const double g2 = g2v[g];
      p = (q0sq > 0.0 && g2 > 1e-14) ? alpha * g2 / (g2 + q0sq) : alpha;
    } else {
      p = alpha_mag;
    }
    xbar[i] += res[i] * p;
  });
  if (aux) {
    std::vector<double> next = *aux_in;
    for (int j = 0; j < m; ++j)
      for (std::size_t i = 0; i < na; ++i) {
        next[i] -= gamma[j] * hist_ax_[j][i];
        ares[i] -= gamma[j] * hist_ar_[j][i];
      }
    for (std::size_t i = 0; i < na; ++i) next[i] += alpha * ares[i];
    *aux_next = std::move(next);
  }
  return rnorm;
}

}  // namespace ldft
