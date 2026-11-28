#include "solvers/mixer.hpp"

#include <algorithm>
#include <cmath>

#include "core/parallel_for.cuh"

namespace ldft {

Mixer::Mixer(Device& dev, const PwBasis& basis, int ncomp, const MixerOptions& opt)
    : dev_(dev), basis_(basis), ncomp_(ncomp), ng_(basis.ng()), opt_(opt), len_(static_cast<i64>(ncomp) * basis.ng()) {
  LDFT_REQUIRE(opt.history >= 1, "mixer history must be at least 1");
  Arena& ar = dev.arena();
  hist_x_ = ar.alloc_zero<c64>(opt.history * len_);
  hist_r_ = ar.alloc_zero<c64>(opt.history * len_);
  last_x_ = ar.alloc_zero<c64>(len_);
  last_r_ = ar.alloc_zero<c64>(len_);
  res_ = ar.alloc_zero<c64>(len_);
}

double Mixer::dot(const c64* a, const c64* b) const {
  const double* g2v = basis_.d_rho_g2();
  const int ng = ng_;
  const double q1sq = opt_.metric_q1 * opt_.metric_q1;
  // weight of the G = 0 component: that of the shortest non-zero G (index 1 in the sorted sphere)
  const auto s = reduce_sum<1>(dev_, len_, [=] __device__(i64 i, double* acc) {
    const int g = static_cast<int>(i % ng);
    const double g2 = g2v[g > 0 ? g : (ng > 1 ? 1 : 0)];
    const double w = g2 > 1e-14 ? (g2 + q1sq) / g2 : 1.0;
    acc[0] += w * (a[i].re * b[i].re + a[i].im * b[i].im);
  });
  return s[0];
}

double Mixer::mix(const c64* x_in, const c64* x_out, c64* x_next) {
  const i64 len = len_;
  const int ng = ng_, hist = opt_.history;
  c64 *res = res_, *last_x = last_x_, *last_r = last_r_;
  parallel_for(dev_, len, [=] __device__(i64 i) { res[i] = x_out[i] - x_in[i]; });
  const double rnorm = std::sqrt(std::max(0.0, dot(res, res)));

  if (have_last_) {
    // store the newest differences
    c64* hx = hist_x_ + head_ * len;
    c64* hr = hist_r_ + head_ * len;
    parallel_for(dev_, len, [=] __device__(i64 i) {
      hx[i] = x_in[i] - last_x[i];
      hr[i] = res[i] - last_r[i];
    });
    head_ = (head_ + 1) % hist;
    count_ = std::min(count_ + 1, hist);
  }
  parallel_for(dev_, len, [=] __device__(i64 i) {
    last_x[i] = x_in[i];
    last_r[i] = res[i];
  });
  have_last_ = true;

  // least squares for the Anderson coefficients gamma: min | R - sum_j gamma_j dR_j |
  std::vector<double> gamma;
  int m = count_;
  if (m > 0) {
    std::vector<double> a(static_cast<std::size_t>(m) * m), b(m);
    for (int i = 0; i < m; ++i) {
      b[i] = dot(hist_r_ + i * len, res);
      for (int j = i; j < m; ++j) a[i * m + j] = a[j * m + i] = dot(hist_r_ + i * len, hist_r_ + j * len);
    }
    double dmax = 0.0, dmin = 1e300;
    for (int i = 0; i < m; ++i) {
      dmax = std::max(dmax, a[i * m + i]);
      dmin = std::min(dmin, a[i * m + i]);
    }
    for (int i = 0; i < m; ++i) a[i * m + i] += 1e-12 * dmax;  // Tikhonov
    // Cholesky solve on the host; an indefinite or ill-conditioned matrix restarts the history
    bool ok = dmax > 0.0 && dmin > 1e-14 * dmax;
    std::vector<double> l(a);
    for (int j = 0; j < m && ok; ++j) {
      double d = l[j * m + j];
      for (int k = 0; k < j; ++k) d -= l[j * m + k] * l[j * m + k];
      if (d <= 1e-13 * dmax) {
        ok = false;
        break;
      }
      l[j * m + j] = std::sqrt(d);
      for (int i = j + 1; i < m; ++i) {
        double v = l[i * m + j];
        for (int k = 0; k < j; ++k) v -= l[i * m + k] * l[j * m + k];
        l[i * m + j] = v / l[j * m + j];
      }
    }
    if (ok) {
      gamma.assign(m, 0.0);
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
    } else {
      count_ = 0;
      head_ = 0;
      m = 0;
    }
  }

  // x_bar = x - sum gamma dx, r_bar = R - sum gamma dR, next = x_bar + P r_bar
  c64* xbar = x_next;
  parallel_for(dev_, len, [=] __device__(i64 i) { xbar[i] = x_in[i]; });
  for (int j = 0; j < m; ++j) {
    const double gj = gamma[j];
    const c64* hx = hist_x_ + j * len;
    const c64* hr = hist_r_ + j * len;
    parallel_for(dev_, len, [=] __device__(i64 i) {
      xbar[i] -= hx[i] * gj;
      res[i] -= hr[i] * gj;
    });
  }
  const double* g2v = basis_.d_rho_g2();
  const double alpha = opt_.alpha, alpha_mag = opt_.alpha_mag, q0sq = opt_.kerker_q0 * opt_.kerker_q0;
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
  return rnorm;
}

}  // namespace ldft
