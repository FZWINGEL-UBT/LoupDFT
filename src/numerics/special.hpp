// Layer 1 (numerics): spherical Bessel functions and real spherical harmonics (host and device).
// Projectors go up to l = 3 (closed forms, with gradients); augmentation charges need the harmonics and
// Bessel functions of the products, up to l = 6.
#pragma once
#include <cmath>

#include "core/types.hpp"

namespace ldft {

inline constexpr int kLMax = 3;
inline constexpr int kLMaxAug = 6;

// Spherical Bessel function j_l(x), 0 <= l <= 6, x >= 0. Power series below l + 1, closed form above
// (upward recurrence for l > 3, stable there): both keep the relative error near machine precision.
LDFT_HD inline double sph_bessel(int l, double x) {
  if (x < l + 1.0) {
    // j_l(x) = x^l / (2l+1)!! * sum_k (-x^2/2)^k / (k! (2l+3)(2l+5)...(2l+2k+1))
    const double h = -0.5 * x * x;
    double term = 1.0, sum = 1.0;
    for (int k = 1; k <= 24; ++k) {
      term *= h / (k * (2.0 * l + 2.0 * k + 1.0));
      sum += term;
      if (std::fabs(term) < 1e-18 * std::fabs(sum)) break;
    }
    double pref = 1.0;
    for (int i = 1; i <= l; ++i) pref *= x / (2.0 * i + 1.0);
    return pref * sum;
  }
  const double s = std::sin(x), c = std::cos(x), xi = 1.0 / x;
  switch (l) {
    case 0: return s * xi;
    case 1: return (s * xi - c) * xi;
    case 2: return ((3.0 * xi * xi - 1.0) * s - 3.0 * xi * c) * xi;
    case 3: return ((15.0 * xi * xi - 6.0) * xi * s - (15.0 * xi * xi - 1.0) * c) * xi;
    default: break;
  }
  // j_{n+1} = (2n + 1) / x j_n - j_{n-1}, upwards from the closed forms of l = 2 and 3 (x >= l + 1 here)
  double jm = ((3.0 * xi * xi - 1.0) * s - 3.0 * xi * c) * xi;
  double jn = ((15.0 * xi * xi - 6.0) * xi * s - (15.0 * xi * xi - 1.0) * c) * xi;
  for (int n = 3; n < l; ++n) {
    const double jp = (2.0 * n + 1.0) * xi * jn - jm;
    jm = jn;
    jn = jp;
  }
  return jn;
}

// Number of (l, m) functions up to lmax and the index of (l, m), m = -l..l.
LDFT_HD inline int lm_count(int lmax) { return (lmax + 1) * (lmax + 1); }
LDFT_HD inline int lm_index(int l, int m) { return l * l + l + m; }

// Real solid harmonics R_lm(q) = |q|^l Y_lm(q/|q|) for l <= lmax <= 3: polynomials in (x, y, z),
// orthonormal on the unit sphere. out has lm_count(lmax) entries, ordered by lm_index.
LDFT_HD inline void solid_harmonics(int lmax, double x, double y, double z, double* out) {
  out[0] = 0.28209479177387814;
  if (lmax < 1) return;
  const double c1 = 0.4886025119029199;
  out[1] = c1 * y;
  out[2] = c1 * z;
  out[3] = c1 * x;
  if (lmax < 2) return;
  const double r2 = x * x + y * y + z * z;
  out[4] = 1.0925484305920792 * x * y;
  out[5] = 1.0925484305920792 * y * z;
  out[6] = 0.31539156525252005 * (3.0 * z * z - r2);
  out[7] = 1.0925484305920792 * x * z;
  out[8] = 0.5462742152960396 * (x * x - y * y);
  if (lmax < 3) return;
  out[9] = 0.5900435899266435 * y * (3.0 * x * x - y * y);
  out[10] = 2.890611442640554 * x * y * z;
  out[11] = 0.4570457994644658 * y * (5.0 * z * z - r2);
  out[12] = 0.3731763325901154 * z * (5.0 * z * z - 3.0 * r2);
  out[13] = 0.4570457994644658 * x * (5.0 * z * z - r2);
  out[14] = 1.445305721320277 * z * (x * x - y * y);
  out[15] = 0.5900435899266435 * x * (x * x - 3.0 * y * y);
}

// Real spherical harmonics Y_lm of the direction of (x, y, z) for l <= lmax <= 6, ordered by lm_index, in
// the convention of solid_harmonics (m > 0: cos(m phi), m < 0: sin(|m| phi), no Condon-Shortley sign).
// The zero vector is treated as the z direction. out has lm_count(lmax) entries.
LDFT_HD inline void real_ylm(int lmax, double x, double y, double z, double* out) {
  const double r = std::sqrt(x * x + y * y + z * z);
  double ct = 1.0, st = 0.0, cp = 1.0, sp = 0.0;
  if (r > 0.0) {
    const double rho = std::sqrt(x * x + y * y);
    ct = z / r;
    st = rho / r;
    if (rho > 0.0) {
      cp = x / rho;
      sp = y / rho;
    }
  }
  double cm = 1.0, sm = 0.0;  // cos(m phi), sin(m phi)
  double pmm = 1.0;           // P_m^m = (2m - 1)!! sin^m(theta)
  for (int m = 0; m <= lmax; ++m) {
    if (m > 0) {
      const double c2 = cm * cp - sm * sp, s2 = sm * cp + cm * sp;
      cm = c2;
      sm = s2;
      pmm *= (2.0 * m - 1.0) * st;
    }
    double p2 = 0.0, p1 = 0.0;
    for (int l = m; l <= lmax; ++l) {
      double plm;
      if (l == m) plm = pmm;
      else if (l == m + 1) plm = ct * (2.0 * m + 1.0) * pmm;
      else plm = ((2.0 * l - 1.0) * ct * p1 - (l + m - 1.0) * p2) / (l - m);
      p2 = p1;
      p1 = plm;
      double ratio = 1.0;  // (l - m)! / (l + m)!
      for (int i = l - m + 1; i <= l + m; ++i) ratio /= i;
      const double n = std::sqrt((2.0 * l + 1.0) / (4.0 * 3.14159265358979323846) * ratio);
      if (m == 0) {
        out[lm_index(l, 0)] = n * plm;
      } else {
        out[lm_index(l, m)] = 1.4142135623730951 * n * plm * cm;
        out[lm_index(l, -m)] = 1.4142135623730951 * n * plm * sm;
      }
    }
  }
}

// Gradients of the solid harmonics: grad[3 * lm + a] = d R_lm / d q_a.
LDFT_HD inline void solid_harmonics_grad(int lmax, double x, double y, double z, double* grad) {
  grad[0] = grad[1] = grad[2] = 0.0;
  if (lmax < 1) return;
  const double c1 = 0.4886025119029199;
  for (int i = 3; i < 12; ++i) grad[i] = 0.0;
  grad[3 * 1 + 1] = c1;
  grad[3 * 2 + 2] = c1;
  grad[3 * 3 + 0] = c1;
  if (lmax < 2) return;
  const double a = 1.0925484305920792, b = 0.31539156525252005, c = 0.5462742152960396;
  grad[3 * 4 + 0] = a * y; grad[3 * 4 + 1] = a * x; grad[3 * 4 + 2] = 0.0;
  grad[3 * 5 + 0] = 0.0; grad[3 * 5 + 1] = a * z; grad[3 * 5 + 2] = a * y;
  grad[3 * 6 + 0] = -2.0 * b * x; grad[3 * 6 + 1] = -2.0 * b * y; grad[3 * 6 + 2] = 4.0 * b * z;
  grad[3 * 7 + 0] = a * z; grad[3 * 7 + 1] = 0.0; grad[3 * 7 + 2] = a * x;
  grad[3 * 8 + 0] = 2.0 * c * x; grad[3 * 8 + 1] = -2.0 * c * y; grad[3 * 8 + 2] = 0.0;
  if (lmax < 3) return;
  const double r2 = x * x + y * y + z * z;
  const double f3 = 0.5900435899266435, f2 = 2.890611442640554, f1 = 0.4570457994644658, f0 = 0.3731763325901154,
               g2 = 1.445305721320277;
  // 9: f3 y (3x^2 - y^2)
  grad[27] = f3 * 6.0 * x * y; grad[28] = f3 * (3.0 * x * x - 3.0 * y * y); grad[29] = 0.0;
  // 10: f2 x y z
  grad[30] = f2 * y * z; grad[31] = f2 * x * z; grad[32] = f2 * x * y;
  // 11: f1 y (5 z^2 - r2) = f1 y (4 z^2 - x^2 - y^2)
  grad[33] = f1 * (-2.0 * x * y); grad[34] = f1 * (5.0 * z * z - r2 - 2.0 * y * y); grad[35] = f1 * 8.0 * y * z;
  // 12: f0 z (5 z^2 - 3 r2) = f0 z (2 z^2 - 3x^2 - 3y^2)
  grad[36] = f0 * (-6.0 * x * z); grad[37] = f0 * (-6.0 * y * z); grad[38] = f0 * (6.0 * z * z - 3.0 * (x * x + y * y));
  // 13: f1 x (5 z^2 - r2)
  grad[39] = f1 * (5.0 * z * z - r2 - 2.0 * x * x); grad[40] = f1 * (-2.0 * x * y); grad[41] = f1 * 8.0 * x * z;
  // 14: g2 z (x^2 - y^2)
  grad[42] = g2 * 2.0 * x * z; grad[43] = -g2 * 2.0 * y * z; grad[44] = g2 * (x * x - y * y);
  // 15: f3 x (x^2 - 3 y^2)
  grad[45] = f3 * (3.0 * x * x - 3.0 * y * y); grad[46] = -f3 * 6.0 * x * y; grad[47] = 0.0;
}

}  // namespace ldft
