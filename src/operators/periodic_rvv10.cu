#include "operators/periodic_rvv10.hpp"

#include <cmath>
#include <vector>

#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"

namespace ldft {
namespace {

// Sabatini, Gorni & de Gironcoli, PRB 87, 041108(R) (2013):
//   q0(r) = omega0(r) / kappa(r)
//   omega0^2 = C * (|grad n|^2 / n^2)^2 + (4*pi/3) * n
//   kappa    = b * (3*pi/2) * (n / (9*pi))^(1/6)
//   beta     = (1/32) * (3 / b^2)^(3/4)
//   theta(r) = n(r) / kappa(r)^(3/2)
//   Phi_rVV10(q_a, q_b, R) = -(3/2) / [(q_a R^2 + 1)(q_b R^2 + 1)(q_a R^2 + q_b R^2 + 2)]
//
// Exact analytical 3D Fourier transform:
//   Phi_{ab}(k) = 4 pi int_0^inf r^2 (sin(kr)/(kr)) Phi_rVV10(a, b, r) dr
// Let c = (a + b) / 2.
//   For a != b:
//     Phi_{ab}(k) = -(3 pi^2) / (2 (a - b)^2 k) * [2 a e^{-k/sqrt(a)} + 2 b e^{-k/sqrt(b)} - 4 c e^{-k/sqrt(c)}]
//     Phi_{ab}(0) = +(3 pi^2) / (2 (a - b)^2)   * [2 sqrt(a) + 2 sqrt(b) - 4 sqrt(c)]
//   For a == b:
//     Phi_{aa}(k) = -(3 pi^2) / (16 a^(3/2)) * (1 + k / sqrt(a)) * e^{-k/sqrt(a)}.
constexpr int kNq = 24;
constexpr double kQMin = 1.0e-4;
constexpr double kQMax = 10.0;

// Natural cubic spline basis weights: for each basis index alpha in [0, kNq),
// store 4 polynomial coefficients (a0, a1, a2, a3) on each interval s in [0, kNq - 1)
// in normalized log-space coordinate t = u - s in [0, 1], where
//   u = (kNq - 1) * log(q / kQMin) / log(kQMax / kQMin).
// Because u is uniform on [0, kNq - 1], the natural cubic spline solves a tiny
// constant tridiagonal system once on the host.
struct SplineTable {
  double q[kNq];
  double inv_sqrt_q[kNq];
  // coef[alpha][s][4]: value of basis function p_alpha(s + t) = c0 + c1*t + c2*t^2 + c3*t^3
  double coef[kNq][kNq - 1][4];
};

SplineTable make_spline_table() {
  SplineTable tab{};
  const double log_ratio = std::log(kQMax / kQMin);
  for (int i = 0; i < kNq; ++i) {
    tab.q[i] = kQMin * std::exp(log_ratio * static_cast<double>(i) / static_cast<double>(kNq - 1));
    tab.inv_sqrt_q[i] = 1.0 / std::sqrt(tab.q[i]);
  }
  // Natural cubic spline on uniform knots 0, 1, ..., N-1 with h = 1:
  // m_0 = m_{N-1} = 0; for i = 1..N-2: m_{i-1} + 4 m_i + m_{i+1} = 6 (y_{i+1} - 2 y_i + y_{i-1}).
  constexpr int n = kNq;
  for (int alpha = 0; alpha < n; ++alpha) {
    double y[n]{};
    y[alpha] = 1.0;
    double diag[n]{}, rhs[n]{}, m[n]{};
    for (int i = 1; i < n - 1; ++i) {
      diag[i] = 4.0;
      rhs[i] = 6.0 * (y[i + 1] - 2.0 * y[i] + y[i - 1]);
    }
    for (int i = 2; i < n - 1; ++i) {
      const double f = 1.0 / diag[i - 1];
      diag[i] -= f;
      rhs[i] -= f * rhs[i - 1];
    }
    for (int i = n - 2; i >= 1; --i) {
      m[i] = (rhs[i] - (i + 1 < n - 1 ? m[i + 1] : 0.0)) / diag[i];
    }
    for (int s = 0; s < n - 1; ++s) {
      tab.coef[alpha][s][0] = y[s];
      tab.coef[alpha][s][1] = (y[s + 1] - y[s]) - (2.0 * m[s] + m[s + 1]) / 6.0;
      tab.coef[alpha][s][2] = 0.5 * m[s];
      tab.coef[alpha][s][3] = (m[s + 1] - m[s]) / 6.0;
    }
  }
  return tab;
}

__device__ inline double rvv10_phi_k(double a, double b, double inv_sa, double inv_sb, double k) {
  constexpr double kThreePi2 = 3.0 * kPi * kPi;
  const double c = 0.5 * (a + b);
  const double diff = a - b;
  if (fabs(diff) <= 1.0e-5 * c) {
    const double inv_sc = rsqrt(c);
    const double x = k * inv_sc;
    return -(kThreePi2 / 16.0) * (inv_sc * inv_sc * inv_sc) * (1.0 + x) * exp(-x);
  }
  const double inv_sc = rsqrt(c);
  if (k <= 1.0e-8 * sqrt(c)) {
    // O(k^0) + O(k^2) smooth limit as k -> 0
    const double sa = 1.0 / inv_sa, sb = 1.0 / inv_sb, sc = 1.0 / inv_sc;
    const double t0 = 2.0 * sa + 2.0 * sb - 4.0 * sc;
    const double t2 = (2.0 * inv_sa + 2.0 * inv_sb - 4.0 * inv_sc) / 6.0;
    return (0.5 * kThreePi2 / (diff * diff)) * (t0 + k * k * t2);
  }
  const double num = 2.0 * a * exp(-k * inv_sa) + 2.0 * b * exp(-k * inv_sb) - 4.0 * c * exp(-k * inv_sc);
  return -(0.5 * kThreePi2 / (diff * diff * k)) * num;
}

// Smooth saturation (Roman-Perez & Soler, PRL 103, 096102, 2009) keeping q0 in [kQMin, kQMax].
__device__ inline double saturate_q0(double q0) {
  const double r = q0 / kQMax;
  double sum = 0.0;
  double p = r;
  for (int m = 1; m <= 12; ++m) {
    sum += p / static_cast<double>(m);
    p *= r;
  }
  double qs = (sum > 40.0) ? kQMax : kQMax * (-expm1(-sum));
  if (qs < kQMin) qs = kQMin;
  if (qs > kQMax) qs = kQMax;
  return qs;
}

}  // namespace

double periodic_rvv10_energy(Device& dev, RhoGrid& grid, const double* rho, int nspin,
                             double b, double c, const double* rho_core) {
  LDFT_REQUIRE(nspin == 1 || nspin == 2, "periodic rVV10: nspin must be 1 or 2");
  LDFT_REQUIRE(b > 0.0 && c > 0.0 && std::isfinite(b) && std::isfinite(c),
               "periodic rVV10: b and c must be finite and positive");
  const i64 n = grid.nfft();
  const int ng = grid.ng();
  const double vol = grid.basis().lattice().volume();
  const double dv = vol / static_cast<double>(n);

  Arena& ar = dev.arena();
  ArenaScope scope(ar);

  double* ntot = ar.alloc<double>(n);
  parallel_for(dev, n, [=] __device__(i64 r) {
    double val = (nspin == 1 ? rho[r] : rho[r] + rho[n + r]) + (rho_core ? rho_core[r] : 0.0);
    ntot[r] = val > 0.0 ? val : 0.0;
  });

  c64* rg = ar.alloc<c64>(ng);
  double* grad = ar.alloc<double>(3 * n);
  grid.r_to_g(ntot, rg);
  grid.grad_g_to_r(rg, grad);

  // Precompute local theta0(r) = n(r) / kappa(r)^(3/2) and log-mesh spline coordinate u(r),
  // plus integrate the local UEG offset beta * int n(r) d^3r.
  const double kappa_pref = b * 1.5 * kPi * std::pow(1.0 / (9.0 * kPi), 1.0 / 6.0);
  const double beta = (1.0 / 32.0) * std::pow(3.0 / (b * b), 0.75);
  const double inv_log_span = static_cast<double>(kNq - 1) / std::log(kQMax / kQMin);

  double* theta0 = ar.alloc<double>(n);
  double* ucoord = ar.alloc<double>(n);
  const auto local_sum = reduce_sum<1>(dev, n, [=] __device__(i64 r, double* acc) {
    const double nr = ntot[r];
    if (nr <= 1.0e-18) {
      theta0[r] = 0.0;
      ucoord[r] = 0.0;
      return;
    }
    const double gx = grad[r], gy = grad[n + r], gz = grad[2 * n + r];
    const double sigma = gx * gx + gy * gy + gz * gz;
    const double s_over_n2 = sigma / (nr * nr);
    const double w0 = sqrt(c * s_over_n2 * s_over_n2 + (4.0 * kPi / 3.0) * nr);
    const double kap = kappa_pref * pow(nr, 1.0 / 6.0);
    const double q0 = saturate_q0(w0 / kap);
    theta0[r] = nr / (kap * sqrt(kap));
    double u = log(q0 / kQMin) * inv_log_span;
    if (u < 0.0) u = 0.0;
    if (u > static_cast<double>(kNq - 1)) u = static_cast<double>(kNq - 1);
    ucoord[r] = u;
    acc[0] += nr;
  });
  const double e_local = beta * local_sum[0] * dv;

  static const SplineTable host_tab = make_spline_table();
  SplineTable* d_tab = ar.alloc<SplineTable>(1);
  dev.upload(d_tab, &host_tab, sizeof(SplineTable));

  // Build theta_alpha(G) [kNq][ng] one spline channel at a time using one reusable real buffer.
  double* theta_r = ar.alloc<double>(n);
  c64* theta_g = ar.alloc<c64>(static_cast<i64>(kNq) * ng);
  for (int alpha = 0; alpha < kNq; ++alpha) {
    parallel_for(dev, n, [=] __device__(i64 r) {
      const double th = theta0[r];
      if (th == 0.0) {
        theta_r[r] = 0.0;
        return;
      }
      const double u = ucoord[r];
      int s = static_cast<int>(floor(u));
      if (s >= kNq - 1) s = kNq - 2;
      if (s < 0) s = 0;
      const double t = u - static_cast<double>(s);
      const double* co = d_tab->coef[alpha][s];
      const double p = ((co[3] * t + co[2]) * t + co[1]) * t + co[0];
      theta_r[r] = th * p;
    });
    grid.r_to_g(theta_r, theta_g + static_cast<i64>(alpha) * ng);
  }

  // E_nl^{double} = (1/2) * vol * sum_G sum_{alpha,beta} conj(theta_alpha(G)) Phi_{ab}(|G|) theta_beta(G).
  const double* g2v = grid.basis().d_rho_g2();
  const auto nl_sum = reduce_sum<1>(dev, ng, [=] __device__(i64 g, double* acc) {
    const double k = sqrt(g2v[g] > 0.0 ? g2v[g] : 0.0);
    c64 th[kNq];
    for (int a = 0; a < kNq; ++a) th[a] = theta_g[static_cast<i64>(a) * ng + g];
    double s = 0.0;
    for (int a = 0; a < kNq; ++a) {
      const double qa = d_tab->q[a], isa = d_tab->inv_sqrt_q[a];
      s += norm2(th[a]) * rvv10_phi_k(qa, qa, isa, isa, k);
      for (int b_idx = a + 1; b_idx < kNq; ++b_idx) {
        const double qb = d_tab->q[b_idx], isb = d_tab->inv_sqrt_q[b_idx];
        const double re_dot = th[a].re * th[b_idx].re + th[a].im * th[b_idx].im;
        s += 2.0 * re_dot * rvv10_phi_k(qa, qb, isa, isb, k);
      }
    }
    acc[0] += s;
  });

  const double e_tot = e_local + 0.5 * vol * nl_sum[0];
  LDFT_REQUIRE(std::isfinite(e_tot), "periodic rVV10: nonfinite nonlocal correlation energy");
  return e_tot;
}

}  // namespace ldft
