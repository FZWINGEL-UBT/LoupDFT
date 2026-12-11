// Layer 1 (numerics): Rys rules by the discretised Stieltjes procedure (gto_rys.hpp).
#include "numerics/gto_rys.hpp"

#include <algorithm>
#include <cmath>

#include "core/error.hpp"

namespace ldft::gto {
namespace {

constexpr int kGl = 160;

// Gauss-Legendre nodes and weights on [-1, 1] by Newton's method on P_n.
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(n, 0.0);
  w.assign(n, 0.0);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(M_PI * (i + 0.75) / (n + 0.5)), dp = 0.0;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0, p1 = z;
      for (int k = 2; k <= n; ++k) {
        const double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      dp = n * (z * p1 - p0) / (z * z - 1.0);
      const double dz = p1 / dp;
      z -= dz;
      if (std::fabs(dz) < 1e-16) break;
    }
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2.0 / ((1.0 - z * z) * dp * dp);
  }
}

// Eigenvalues and first eigenvector components of the symmetric tridiagonal matrix (diagonal d[n],
// off-diagonal e[1..n-1]) by implicit QL (eigenvectors carried only in their first row).
void tridiag_first_row(int n, std::vector<double> d, std::vector<double> e, double* ev, double* v0sq) {
  std::vector<double> z(n, 0.0);
  z[0] = 1.0;
  e.push_back(0.0);
  for (int i = 0; i + 1 < n; ++i) e[i] = e[i + 1];
  e[n - 1] = 0.0;
  for (int l = 0; l < n; ++l) {
    for (int iter = 0;; ++iter) {
      int m = l;
      for (; m < n - 1; ++m) {
        const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
        if (std::fabs(e[m]) <= 1e-17 * dd) break;
      }
      if (m == l) break;
      LDFT_REQUIRE(iter < 200, "Rys: QL did not converge");
      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
      double s = 1.0, c = 1.0, p = 0.0;
      int i = m - 1;
      for (; i >= l; --i) {
        double f = s * e[i], b = c * e[i];
        r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0.0) {
          d[i + 1] -= p;
          e[m] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        f = z[i + 1];
        z[i + 1] = s * z[i] + c * f;
        z[i] = c * z[i] - s * f;
      }
      if (r == 0.0 && i >= l) continue;
      d[l] -= p;
      e[l] = g;
      e[m] = 0.0;
    }
  }
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return d[a] < d[b]; });
  for (int i = 0; i < n; ++i) {
    ev[i] = d[order[i]];
    v0sq[i] = z[order[i]] * z[order[i]];
  }
}

struct Legendre {
  std::vector<double> x, w;
  Legendre() { gauss_legendre(kGl, x, w); }
};
const Legendre& legendre() {
  static const Legendre l;
  return l;
}

void stieltjes(int n, double T, double* xr, double* wr) {
  const Legendre& gl = legendre();
  std::vector<double> x(kGl), w(kGl), p(kGl, 0.0), pm(kGl, 0.0), q(kGl);
  double mass = 0.0;
  for (int i = 0; i < kGl; ++i) {
    const double t = 0.5 * (gl.x[i] + 1.0);
    x[i] = t * t;
    w[i] = 0.5 * gl.w[i] * std::exp(-T * t * t);
    mass += w[i];
  }
  for (int i = 0; i < kGl; ++i) p[i] = 1.0 / std::sqrt(mass);
  std::vector<double> a(n), b(n, 0.0);
  for (int k = 0; k < n; ++k) {
    double s = 0.0;
    for (int i = 0; i < kGl; ++i) s += w[i] * x[i] * p[i] * p[i];
    a[k] = s;
    double nb = 0.0;
    for (int i = 0; i < kGl; ++i) {
      q[i] = (x[i] - a[k]) * p[i] - (k ? b[k] : 0.0) * pm[i];
      nb += w[i] * q[i] * q[i];
    }
    nb = std::sqrt(nb);
    if (k + 1 < n) b[k + 1] = nb;
    for (int i = 0; i < kGl; ++i) {
      pm[i] = p[i];
      p[i] = q[i] / nb;
    }
  }
  std::vector<double> v0(n);
  tridiag_first_row(n, a, b, xr, v0.data());
  for (int r = 0; r < n; ++r) wr[r] = mass * v0[r];
}

// Generalised Laguerre (alpha = -1/2) rule: nodes l_r and weights (W_r / 2).
void laguerre_half(int n, double* l, double* w) {
  std::vector<double> a(n), b(n, 0.0), v0(n);
  for (int k = 0; k < n; ++k) a[k] = 2.0 * k + 0.5;
  for (int k = 1; k < n; ++k) b[k] = std::sqrt(k * (k - 0.5));
  tridiag_first_row(n, a, b, l, v0.data());
  for (int r = 0; r < n; ++r) w[r] = 0.5 * std::sqrt(M_PI) * v0[r];
}

}  // namespace

void rys_rule(int n, double T, double* x, double* w) {
  LDFT_REQUIRE(n >= 1 && n <= kRysMaxRoots && T >= 0.0, "Rys: order " << n << ", T " << T);
  if (T < kRysTMax) {
    stieltjes(n, T, x, w);
    return;
  }
  laguerre_half(n, x, w);
  const double s = 1.0 / std::sqrt(T);
  for (int r = 0; r < n; ++r) {
    x[r] /= T;
    w[r] *= s;
  }
}

static std::vector<double> build_rys_table() {
  std::vector<double> tab(rys_table_size(), 0.0);
  constexpr int nd = kRysDegree + 1;
  double cosine[nd][nd];
  for (int k = 0; k < nd; ++k)
    for (int j = 0; j < nd; ++j) cosine[k][j] = std::cos(M_PI * k * (j + 0.5) / nd);
  std::vector<double> vals(static_cast<std::size_t>(nd) * 2 * kRysMaxRoots);
  for (int n = 1; n <= kRysMaxRoots; ++n) {
    double* blk = tab.data() + rys_offset(n);
    for (int iv = 0; iv < kRysIntervals; ++iv) {
      for (int j = 0; j < nd; ++j) {
        const double T = kRysWidth * (iv + 0.5 * (cosine[1][j] + 1.0));
        stieltjes(n, T, &vals[static_cast<std::size_t>(j) * 2 * n], &vals[static_cast<std::size_t>(j) * 2 * n + n]);
      }
      for (int v = 0; v < 2 * n; ++v) {
        double* c = blk + (static_cast<long>(iv) * 2 * n + v) * nd;
        for (int k = 0; k < nd; ++k) {
          double s = 0.0;
          for (int j = 0; j < nd; ++j) s += vals[static_cast<std::size_t>(j) * 2 * n + v] * cosine[k][j];
          c[k] = (k ? 2.0 : 1.0) * s / nd;
        }
      }
    }
    laguerre_half(n, blk + static_cast<long>(kRysIntervals) * 2 * n * nd,
                  blk + static_cast<long>(kRysIntervals) * 2 * n * nd + n);
  }
  return tab;
}

const std::vector<double>& rys_table() {
  // Thread-safe first use, shared across fits and ranks. Only coefficients, never device state.
  static const std::vector<double> table = build_rys_table();
  return table;
}

}  // namespace ldft::gto
