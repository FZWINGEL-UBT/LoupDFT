// Layer 3 (operators): short-range exchange and complementary sr-dRPA correlation functionals for TenXC v3.
//
// References:
// - Short-range UEG exchange attenuation: P. M. W. Gill, R. D. Adamson & J. A. Pople, Mol. Phys. 88, 1005 (1996);
//   A. Savin, in Recent Developments and Applications of Modern Density Functional Theory (Elsevier, 1996);
//   J. Toulouse, F. Colonna & A. Savin, Phys. Rev. A 70, 062505 (2004).
// - Short-range ITYH-PBE exchange: H. Iikura, T. Tsuneda, T. Yanai & K. Hirao, J. Chem. Phys. 115, 3540 (2001).
// - UEG full & dRPA correlation: J. P. Perdew & Y. Wang, Phys. Rev. B 45, 13244 (1992) (Table I, p=3/4 for RPA).
// - Short-range complementary dRPA/PBE correlation: E. Goll, H.-J. Werner & H. Stoll, PCCP 7, 3917 (2005);
//   W. Zhu, J. Toulouse, A. Savin & J. G. Angyan, J. Chem. Phys. 132, 244108 (2010).
#pragma once
#include <cmath>

#include "core/gpu_api.hpp"
#include "operators/xc_r2scan_generated.hpp"

namespace ldft::gto {

// Short-range UEG exchange attenuation factor F(y) and dF/dy for y = k_F / mu (Gill-Adamson-Pople 1996).
// F(0) = 0, F(inf) = 1. Smoothly handles y -> 0 (12th-order Taylor) and y -> inf (asymptotic).
LDFT_HD inline void sr_x_ueg_atten(double y, double& f, double& df_dy) {
  if (y <= 0.0) {
    f = 0.0;
    df_dy = 0.0;
    return;
  }
  if (y < 0.5) {
    // 20th-order Taylor series of Gill-Adamson-Pople attenuation F(y) (exact to <1e-15 for y < 0.5)
    const double y2 = y * y;
    constexpr double c1 = 1.0 / 9.0;
    constexpr double c2 = -1.0 / 60.0;
    constexpr double c3 = 1.0 / 420.0;
    constexpr double c4 = -1.0 / 3240.0;
    constexpr double c5 = 1.0 / 27720.0;
    constexpr double c6 = -1.0 / 262080.0;
    constexpr double c7 = 1.0 / 2721600.0;
    constexpr double c8 = -1.0 / 30844800.0;
    constexpr double c9 = 1.0 / 379209600.0;
    constexpr double c10 = -4199.0 / 21118941043200.0;
    f = y2 * (c1 + y2 * (c2 + y2 * (c3 + y2 * (c4 + y2 * (c5 + y2 * (c6 + y2 * (c7 + y2 * (c8 + y2 * (c9 + y2 * c10)))))))));
    df_dy = y * (2.0 * c1 + y2 * (4.0 * c2 + y2 * (6.0 * c3 + y2 * (8.0 * c4 + y2 * (10.0 * c5 +
                 y2 * (12.0 * c6 + y2 * (14.0 * c7 + y2 * (16.0 * c8 + y2 * (18.0 * c9 + y2 * 20.0 * c10)))))))));
    return;
  }
  constexpr double k2SqrtPi = 3.5449077018110320546;  // 2 * sqrt(pi)
  if (y > 50.0) {
    const double iy = 1.0 / y;
    const double iy2 = iy * iy;
    const double iy4 = iy2 * iy2;
    f = 1.0 - (2.0 / 3.0) * k2SqrtPi * iy + 2.0 * iy2 - (2.0 / 3.0) * iy4;
    df_dy = (2.0 / 3.0) * k2SqrtPi * iy2 - 4.0 * iy2 * iy + (8.0 / 3.0) * iy4 * iy;
    return;
  }
  const double iy = 1.0 / y;
  const double y2 = y * y;
  const double iy2 = iy * iy;
  const double ex = exp(-y2);
  const double omx = 1.0 - ex;
  const double t3 = 2.0 - iy2;
  const double t6 = t3 * omx + 1.0;
  const double t7 = -iy * t6 + k2SqrtPi * erf(y);
  f = 1.0 - (2.0 / 3.0) * iy * t7;
  // Exact analytical derivative matching molecular_wb97m.hpp sr_normal
  df_dy = (4.0 / 3.0) * iy * (0.5 * iy * t7 + iy * (t3 * ex * y + omx * iy2 * iy) - 0.5 * iy2 * t6 - 2.0 * ex);
}

// Unpolarized short-range LDA exchange: e(rho; mu) per volume and d e / d rho.
LDFT_HD inline void xcg_sr_lda_x(double rho, double mu, double& e, double& d_rho) {
  constexpr double kCx = -0.73855876638202240588;   // -(3/4) * (3/pi)^(1/3)
  constexpr double kKfC = 3.0936677262801359310;    // (3 * pi^2)^(1/3)
  const double rho13 = cbrt(rho);
  const double ex_lda = kCx * rho * rho13;
  if (mu <= 0.0) {
    e = ex_lda;
    d_rho = (4.0 / 3.0) * kCx * rho13;
    return;
  }
  const double kF = kKfC * rho13;
  const double y = kF / mu;
  double f, df;
  sr_x_ueg_atten(y, f, df);
  e = ex_lda * f;
  // dy/drho = y / (3 rho)
  d_rho = (kCx * rho13 / 3.0) * (4.0 * f + y * df);
}

// Unpolarized short-range ITYH-PBE exchange (Iikura, Tsuneda, Yanai & Hirao, JCP 115, 3540 (2001)):
// e_x^sr(rho, sigma; mu) = e_x^PBE(rho, sigma) * F(k_F / (mu * sqrt(F_x^PBE(s)))).
// Matches LibXC GGA_X_ITYH_PBE to machine precision; exact UEG limit at s = 0; exact PBE at mu = 0.
LDFT_HD inline void xcg_sr_pbe_x_ityh(double rho, double sigma, double mu, double& e, double& d_rho, double& d_sigma) {
  constexpr double kCx = -0.73855876638202240588;     // -(3/4) * (3/pi)^(1/3)
  constexpr double kKfC = 3.0936677262801359310;      // (3 * pi^2)^(1/3)
  constexpr double kKappa = 0.804;
  constexpr double kMuPbe = 0.2195149727645171;
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double ex_lda = kCx * rho * rho13;
  const double denom_s2 = 4.0 * kF * kF * rho * rho;
  const double s2 = sigma / denom_s2;
  const double u_pbe = 1.0 + (kMuPbe / kKappa) * s2;
  const double Fx = 1.0 + kKappa - kKappa / u_pbe;
  const double dFx_ds2 = kMuPbe / (u_pbe * u_pbe);

  // ds2/drho = -(8/3) * s2 / rho,  ds2/dsigma = 1 / denom_s2
  const double ds2_drho = -(8.0 / 3.0) * s2 / rho;
  const double ds2_dsig = 1.0 / denom_s2;

  if (mu <= 0.0) {
    e = ex_lda * Fx;
    const double dFx_drho = dFx_ds2 * ds2_drho;
    const double dFx_dsig = dFx_ds2 * ds2_dsig;
    d_rho = (4.0 / 3.0) * kCx * rho13 * Fx + ex_lda * dFx_drho;
    d_sigma = ex_lda * dFx_dsig;
    return;
  }

  const double sqFx = sqrt(Fx);
  const double y = kF / (mu * sqFx);
  double f, df;
  sr_x_ueg_atten(y, f, df);

  e = ex_lda * Fx * f;
  // dy/drho = y * (1/(3 rho) - (1/(2 Fx)) * dFx_drho)
  // dy/dsig = -y * (1/(2 Fx)) * dFx_dsig
  const double dFx_drho = dFx_ds2 * ds2_drho;
  const double dFx_dsig = dFx_ds2 * ds2_dsig;
  const double dy_drho = y * (1.0 / (3.0 * rho) - 0.5 * dFx_drho / Fx);
  const double dy_dsig = -0.5 * y * dFx_dsig / Fx;

  d_rho = (4.0 / 3.0) * kCx * rho13 * Fx * f + ex_lda * (dFx_drho * f + Fx * df * dy_drho);
  d_sigma = ex_lda * (dFx_dsig * f + Fx * df * dy_dsig);
}

// Unpolarized Chai-Head-Gordon short-range PBE exchange (Chai & Head-Gordon, J. Chem. Phys. 128, 084106 (2008)):
// e_x^sr(rho, sigma; mu) = e_x^PBE(rho, sigma) * F_sr^UEG(k_F / mu).
// Exact UEG limit at s = 0, exact PBE at mu = 0, avoids ITYH's 1/sqrt(F_x) over-attenuation in bonding & tail regions.
LDFT_HD inline void xcg_sr_pbe_x_chg(double rho, double sigma, double mu, double& e, double& d_rho, double& d_sigma) {
  constexpr double kCx = -0.73855876638202240588;
  constexpr double kKfC = 3.0936677262801359310;
  constexpr double kKappa = 0.804;
  constexpr double kMuPbe = 0.2195149727645171;
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double ex_lda = kCx * rho * rho13;
  const double denom_s2 = 4.0 * kF * kF * rho * rho;
  const double s2 = sigma / denom_s2;
  const double u_pbe = 1.0 + (kMuPbe / kKappa) * s2;
  const double Fx = 1.0 + kKappa - kKappa / u_pbe;
  const double dFx_ds2 = kMuPbe / (u_pbe * u_pbe);
  const double dFx_drho = dFx_ds2 * (-(8.0 / 3.0) * s2 / rho);
  const double dFx_dsig = dFx_ds2 / denom_s2;

  if (mu <= 0.0) {
    e = ex_lda * Fx;
    d_rho = (4.0 / 3.0) * kCx * rho13 * Fx + ex_lda * dFx_drho;
    d_sigma = ex_lda * dFx_dsig;
    return;
  }
  const double y = kF / mu;
  double f, df;
  sr_x_ueg_atten(y, f, df);
  const double dy_drho = y / (3.0 * rho);
  e = ex_lda * Fx * f;
  d_rho = (4.0 / 3.0) * kCx * rho13 * Fx * f + ex_lda * (dFx_drho * f + Fx * df * dy_drho);
  d_sigma = ex_lda * dFx_dsig * f;
}

// Minimal forward-mode dual number for exact analytical (ds, dnu) derivatives of HJS wPBE.
struct Dual2 {
  double v, ds, dnu;
};
LDFT_HD inline Dual2 operator+(Dual2 a, Dual2 b) { return {a.v + b.v, a.ds + b.ds, a.dnu + b.dnu}; }
LDFT_HD inline Dual2 operator-(Dual2 a, Dual2 b) { return {a.v - b.v, a.ds - b.ds, a.dnu - b.dnu}; }
LDFT_HD inline Dual2 operator+(Dual2 a, double c) { return {a.v + c, a.ds, a.dnu}; }
LDFT_HD inline Dual2 operator-(Dual2 a, double c) { return {a.v - c, a.ds, a.dnu}; }
LDFT_HD inline Dual2 operator*(Dual2 a, double c) { return {a.v * c, a.ds * c, a.dnu * c}; }
LDFT_HD inline Dual2 operator*(double c, Dual2 a) { return {a.v * c, a.ds * c, a.dnu * c}; }
LDFT_HD inline Dual2 operator*(Dual2 a, Dual2 b) {
  return {a.v * b.v, a.ds * b.v + a.v * b.ds, a.dnu * b.v + a.v * b.dnu};
}
LDFT_HD inline Dual2 operator/(Dual2 a, Dual2 b) {
  const double ib = 1.0 / b.v, ib2 = ib * ib;
  return {a.v * ib, (a.ds * b.v - a.v * b.ds) * ib2, (a.dnu * b.v - a.v * b.dnu) * ib2};
}
LDFT_HD inline Dual2 d2_sqrt(Dual2 a) {
  const double r = sqrt(a.v);
  const double ir = (r > 0.0) ? (0.5 / r) : 0.0;
  return {r, a.ds * ir, a.dnu * ir};
}
LDFT_HD inline Dual2 d2_log(Dual2 a) {
  const double iv = 1.0 / a.v;
  return {log(a.v), a.ds * iv, a.dnu * iv};
}

// Unpolarized Henderson-Janesko-Scuseria (HJS) short-range PBE model exchange hole
// (T. M. Henderson, B. G. Janesko & G. E. Scuseria, J. Chem. Phys. 128, 194105 (2008), Eqs. (32)-(44), Tables I-II).
LDFT_HD inline Dual2 hjs_fx_dual(double s_val, double nu_val) {
  constexpr double kSqrtPi = 1.7724538509055160273;
  // Table I (HJS 2008)
  constexpr double kA = 0.757211;
  constexpr double kB = -0.106364;
  constexpr double kC = -0.118649;
  constexpr double kD = 0.609650;
  // Table II (HJS 2008, PBE)
  constexpr double a2 = 0.0159941, a3 = 0.0852995, a4 = -0.160368, a5 = 0.152645, a6 = -0.0971263, a7 = 0.0422061;
  constexpr double b1 = 5.33319, b2 = -12.4780, b3 = 11.0988, b4 = -5.11013, b5 = 1.71468, b6 = -0.610380,
                   b7 = 0.307555, b8 = -0.0770547, b9 = 0.0334840;


  const Dual2 s{s_val, 1.0, 0.0};
  const Dual2 nu{nu_val, 0.0, 1.0};
  const Dual2 s2 = s * s;

  // R(s) = H(s) / s^2 = (a2 + a3 s + ... + a7 s^5) / (1 + b1 s + ... + b9 s^9) > 0 strictly
  // For s > 50, evaluate in u = 1/s to avoid overflow.
  Dual2 R, zeta, sq_zeta;
  if (s_val <= 50.0) {
    const Dual2 num = ((((s * a7 + a6) * s + a5) * s + a4) * s + a3) * s + a2;
    const Dual2 den = ((((((((s * b9 + b8) * s + b7) * s + b6) * s + b5) * s + b4) * s + b3) * s + b2) * s + b1) * s + 1.0;
    R = num / den;
    zeta = s2 * s2 * R;
    sq_zeta = s2 * d2_sqrt(R);  // non-singular at s -> 0!
  } else {
    const Dual2 one{1.0, 0.0, 0.0};
    const Dual2 u = one / s;
    const Dual2 num = ((((u * a2 + a3) * u + a4) * u + a5) * u + a6) * u + a7;
    const Dual2 den = ((((((((u * 1.0 + b1) * u + b2) * u + b3) * u + b4) * u + b5) * u + b6) * u + b7) * u + b8) * u + b9;
    zeta = num / den;
    sq_zeta = d2_sqrt(zeta);
  }

  const Dual2 eta = zeta + kA;
  const Dual2 lam = zeta + kD;
  const Dual2 sq_eta = d2_sqrt(eta);
  const Dual2 sq_lam = d2_sqrt(lam);

  // Eq. (36): C * F_bar(s) = C - (1/27) * s^2 / (1 + s^2/4) - (1/2) * zeta
  const Dual2 CF = (Dual2{kC, 0.0, 0.0}) - (1.0 / 27.0) * (s2 / (s2 * 0.25 + 1.0)) - 0.5 * zeta;
  const Dual2 lam2 = lam * lam;
  const Dual2 lam3 = lam2 * lam;
  const Dual2 lam35 = lam3 * sq_lam;
  // Eq. (40): E * G_bar(s)
  const Dual2 EG = -0.4 * CF * lam - (4.0 / 15.0) * kB * lam2 - 1.2 * kA * lam3 -
                   0.8 * kSqrtPi * lam35 - 2.4 * lam35 * (sq_zeta - sq_eta);

  const Dual2 nu2 = nu * nu;
  const Dual2 sq_l = d2_sqrt(lam + nu2);
  const Dual2 sq_z = d2_sqrt(zeta + nu2);
  const Dual2 sq_e = d2_sqrt(eta + nu2);
  const Dual2 chi = nu / sq_l;
  // Cancellation-free 1 - chi = lam / (sq_l * (nu + sq_l))
  const Dual2 omc = lam / (sq_l * (nu + sq_l));
  const Dual2 omc2 = omc * omc;
  const Dual2 omc3 = omc2 * omc;

  Dual2 term_log_z{0.0, 0.0, 0.0};
  if (nu_val > 0.0 || zeta.v > 1e-28) {
    term_log_z = 2.0 * zeta * d2_log((nu + sq_z) / (nu + sq_l));
  }
  const Dual2 term_log_e = 2.0 * eta * d2_log((nu + sq_e) / (nu + sq_l));

  // Eq. (43): F_x^{HJS}(s, nu)
  const Dual2 Fx = Dual2{kA, 0.0, 0.0}
      - (4.0 / 9.0) * (Dual2{kB, 0.0, 0.0} / lam) * omc
      - (4.0 / 9.0) * (CF / lam2) * (0.5 * omc2 * (chi + 2.0))
      - (8.0 / 9.0) * (EG / lam3) * (0.125 * omc3 * (Dual2{8.0, 0.0, 0.0} + 9.0 * chi + 3.0 * chi * chi))
      - (2.0 * kA * nu) / (sq_z + sq_e)
      + term_log_z - term_log_e;

  return Fx;
}

LDFT_HD inline void xcg_sr_pbe_x_hjs(double rho, double sigma, double mu, double& e, double& d_rho, double& d_sigma) {
  constexpr double kCx = -0.73855876638202240588;
  constexpr double kKfC = 3.0936677262801359310;
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double ex_lda = kCx * rho * rho13;
  const double denom_s2 = 4.0 * kF * kF * rho * rho;
  const double s_raw = sqrt(sigma / denom_s2);
  const double s_val = (s_raw < 1e-7) ? 1e-7 : s_raw;
  const double nu_val = (mu > 0.0) ? (mu / kF) : 0.0;
  const Dual2 Fx = hjs_fx_dual(s_val, nu_val);
  e = ex_lda * Fx.v;
  // ds/drho = -(4/3) s / rho, dnu/drho = -nu / (3 rho), ds/dsigma = 1 / (2 s denom_s2)
  const double ds_drho = -(4.0 / 3.0) * s_raw / rho;
  const double dnu_drho = -nu_val / (3.0 * rho);
  const double dFx_drho = Fx.ds * ds_drho + Fx.dnu * dnu_drho;
  const double dFx_dsig = (Fx.ds / s_val) * (0.5 / denom_s2);
  d_rho = (4.0 / 3.0) * kCx * rho13 * Fx.v + ex_lda * dFx_drho;
  d_sigma = ex_lda * dFx_dsig;
}

// Helper: Perdew-Wang 1992 unpolarized correlation per electron eps_c(rs) and d eps_c / d rs.
// p = 1.0 for exact QMC-fitted PW92, p = 0.75 for exact dRPA-fitted PW92 (PRB 45, 13244 (1992), Table I).
LDFT_HD inline void pw92_g(double rs, double A, double a1, double b1, double b2, double b3, double b4, double p,
                           double& eps, double& deps_drs) {
  const double sq = sqrt(rs);
  const double rsp = (p == 1.0) ? rs : pow(rs, p);
  const double drsp_drs = (p == 1.0) ? 1.0 : p * rsp / rs;
  const double rsp1 = rs * rsp;
  const double drsp1_drs = rsp + rs * drsp_drs;
  const double Q0 = -2.0 * A * (1.0 + a1 * rs);
  const double dQ0_drs = -2.0 * A * a1;
  const double Q1 = 2.0 * A * (b1 * sq + b2 * rs + b3 * rs * sq + b4 * rsp1);
  const double dQ1_drs = 2.0 * A * (0.5 * b1 / sq + b2 + 1.5 * b3 * sq + b4 * drsp1_drs);
  const double invQ1 = 1.0 / Q1;
  const double Q2 = log1p(invQ1);
  eps = Q0 * Q2;
  // dQ2/drs = -(dQ1/drs) / (Q1 * (Q1 + 1))
  deps_drs = dQ0_drs * Q2 - Q0 * dQ1_drs / (Q1 * (Q1 + 1.0));
}

// Smooth pole-free C^inf UEG long-range dRPA correlation attenuation fraction g_lr(rs, mu) in (0, 1)
// and its derivative dg_lr / drs, fitted to exact Lindhard integral over rs in [0.01, 50], mu in [0.05, 10]
// (RMSE 2.7e-4 Ha/el; < 9e-5 Ha/el across molecular valence densities rs in [0.5, 4.0] at mu = 0.42).
LDFT_HD inline void ueg_lr_drpa_frac(double rs, double mu, double& g, double& dg_drs) {
  if (mu <= 0.0) {
    g = 0.0;
    dg_drs = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;  // (4 / (9 pi))^(1/3)
  static constexpr double kC[4][4] = {
      {6.5668003, -32.53637759, 94.08687558, -93.33952213},
      {-15.8538077, 127.26202136, -446.85243218, 472.26532141},
      {20.51695864, -203.46655753, 753.14464137, -805.78327716},
      {-12.16967857, 115.19047874, -424.19881184, 450.15035328},
  };
  const double sq = sqrt(rs);
  const double inv1sq = 1.0 / (1.0 + sq);
  const double u = sq * inv1sq;
  const double du_drs = 0.5 * inv1sq * inv1sq / sq;

  const double y = kAlpha * rs * mu;
  const double inv1y = 1.0 / (1.0 + y);
  const double v = y * inv1y;
  const double dv_drs = (kAlpha * mu) * inv1y * inv1y;

  const double up[4] = {1.0, u, u * u, u * u * u};
  const double vp[4] = {1.0, v, v * v, v * v * v};
  double P = 0.0, dP_du = 0.0, dP_dv = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const double c = kC[i][j];
      P += c * up[i] * vp[j];
      if (i > 0) dP_du += i * c * up[i - 1] * vp[j];
      if (j > 0) dP_dv += j * c * up[i] * vp[j - 1];
    }
  }
  const double L = 2.0 * log(y) + P;
  if (L > 60.0) {
    g = 1.0;
    dg_drs = 0.0;
    return;
  }
  if (L < -60.0) {
    g = 0.0;
    dg_drs = 0.0;
    return;
  }
  g = 1.0 / (1.0 + exp(-L));
  const double dL_drs = 2.0 / rs + dP_du * du_drs + dP_dv * dv_drs;
  dg_drs = g * (1.0 - g) * dL_drs;
}

// Unpolarized complementary short-range PBE correlation for range-separated dRPA / RPA+SOSEX:
//   beyond_drpa_scale = 1.0: fitted UEG complement eps_c^PW92 - eps_c,lr^dRPA (for TenXC-v3 RSH + lr-dRPA + lr-rSE;
//                            Zhu-Toulouse-Savin-Angyan, JCP 132, 244108 (2010))
//   beyond_drpa_scale = 0.0: pure sr-PBE correlation eps_c^PW92 * (1 - g_lr) + H_sr (for RSH + lr-dRPA + lr-SOSEX/AXK;
//                            Goll-Werner-Stoll, PCCP 7, 3917 (2005))
// Reduces to exact PBE correlation at mu = 0.
LDFT_HD inline void xcg_sr_pbe_c(double rho, double sigma, double mu, double beyond_drpa_scale,
                                 double& e, double& d_rho, double& d_sigma) {
  constexpr double kRsC = 0.62035049089940001667;     // (3 / (4 pi))^(1/3)
  constexpr double kKfC = 3.0936677262801359310;      // (3 pi^2)^(1/3)
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kGamma = 0.031090690869654895035;  // (1 - ln 2) / pi^2
  constexpr double kBeta0 = 0.06672455060314922;      // PBE beta
  constexpr double kCg = 0.25;                        // smooth tail damping of beyond-dRPA UEG term

  const double rho13 = cbrt(rho);
  const double rs = kRsC / rho13;
  const double drs_drho = -rs / (3.0 * rho);

  double ec_pw, dec_pw_drs;
  pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0, ec_pw, dec_pw_drs);

  double g = 0.0, dg_drs = 0.0;
  if (mu > 0.0) ueg_lr_drpa_frac(rs, mu, g, dg_drs);

  const double om_g = 1.0 - g;
  const double eps0 = ec_pw * om_g;
  const double deps0_drho = (dec_pw_drs * om_g - ec_pw * dg_drs) * drs_drho;

  // t^2 = sigma / (4 k_s^2 rho^2), k_s^2 = 4 k_F / pi => t^2 = pi sigma / (16 k_F rho^2)
  const double kF = kKfC * rho13;
  const double t2_fac = kPi / (16.0 * kF * rho * rho);
  const double t2 = sigma * t2_fac;
  const double dt2_drho = -(7.0 / 3.0) * t2 / rho;
  const double dt2_dsig = t2_fac;

  // Goll-Werner-Stoll short-range PBE gradient term H_sr
  double H = 0.0, dH_drho = 0.0, dH_dsig = 0.0;
  const double beta_sr = kBeta0 * om_g * om_g;
  const double dbeta_drho = -2.0 * kBeta0 * om_g * dg_drs * drs_drho;
  const double x_exp = -eps0 / kGamma;  // >= 0
  if (x_exp > 1e-14 && beta_sr > 1e-18) {
    // Handle large x_exp safely (when -eps0/gamma > 500, A -> 0, H -> 0)
    if (x_exp < 500.0) {
      const double em1 = expm1(x_exp);
      const double A = (beta_sr / kGamma) / em1;
      const double dA_dbeta = A / beta_sr;
      const double dA_deps0 = (A / kGamma) * (1.0 + em1) / em1;
      const double dA_drho = dA_dbeta * dbeta_drho + dA_deps0 * deps0_drho;

      const double q = A * t2;
      const double N = 1.0 + q;
      const double D = 1.0 + q + q * q;
      const double R = N / D;
      const double dR_dq = -q * (2.0 + q) / (D * D);
      const double bg = beta_sr / kGamma;
      const double X = bg * t2 * R;
      H = kGamma * log1p(X);
      const double dH_dX = kGamma / (1.0 + X);
      const double dX_dbeta = (t2 * R) / kGamma;
      const double dX_dA = bg * t2 * t2 * dR_dq;
      const double dX_dt2 = bg * (R + q * dR_dq);
      dH_drho = dH_dX * (dX_dbeta * dbeta_drho + dX_dA * dA_drho + dX_dt2 * dt2_drho);
      dH_dsig = dH_dX * (dX_dt2 * dt2_dsig);
    }
  }

  // Optional beyond-dRPA long-range UEG complement: g * (eps_PW92 - eps_dRPA) / (1 + c_g t^2)
  double eb = 0.0, deb_drho = 0.0, deb_dsig = 0.0;
  if (beyond_drpa_scale != 0.0 && g > 0.0) {
    double ec_rpa, dec_rpa_drs;
    pw92_g(rs, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, ec_rpa, dec_rpa_drs);
    const double diff = ec_pw - ec_rpa;
    const double ddiff_drs = dec_pw_drs - dec_rpa_drs;
    const double u_lr = beyond_drpa_scale * g * diff;
    const double du_lr_drho = beyond_drpa_scale * (dg_drs * diff + g * ddiff_drs) * drs_drho;
    const double damp = 1.0 / (1.0 + kCg * t2);
    const double ddamp_dt2 = -kCg * damp * damp;
    eb = u_lr * damp;
    deb_drho = du_lr_drho * damp + u_lr * ddamp_dt2 * dt2_drho;
    deb_dsig = u_lr * ddamp_dt2 * dt2_dsig;
  }

  const double eps = eps0 + H + eb;
  e = rho * eps;
  d_rho = eps + rho * (deps0_drho + dH_drho + deb_drho);
  d_sigma = rho * (dH_dsig + deb_dsig);
}

// Short-range LDA correlation (fitted UEG complement for sr-LDA + lr-dRPA).
LDFT_HD inline void xcg_sr_lda_c(double rho, double mu, double beyond_drpa_scale, double& e, double& d_rho) {
  double d_sig = 0.0;
  xcg_sr_pbe_c(rho, 0.0, mu, beyond_drpa_scale, e, d_rho, d_sig);
}

// Differentiate the regularized inputs of the generated r2SCAN kernels (Furness et al., JPCL 11, 8208,
// 2020). In the clipped region tau_W = sigma_eff/(8 rho) is not constant. Apply this chain rule
// before the sigma floor since tau_W itself uses sigma_eff.
// Guard with a relative tolerance (1e-9) so physical 1-orbital densities (where tau == tau_W
// identically by Cauchy-Schwarz, but FP64 roundoff can produce tau = tau_W * (1 - 1e-16)) remain on
// the physical right-derivative branch matching LibXC/PySCF instead of corrupting V_vv by ~160 mHa.
// For response stencils only, an indefinite density perturbation can cross tau_W even
// at infinitesimal step (one occupied orbital). Use the generated r2SCAN switches'
// C2 continuation to negative alpha, including their tau derivatives, on both sides.
LDFT_HD inline void r2scan_clipped_derivatives(double rho, double sigma, double sig_eff, double tau,
                                               double tau_w, double& dr, double& ds, double& dt,
                                               bool continue_alpha = false) {
  if (!continue_alpha && tau < tau_w * (1.0 - 1e-9)) {
    dr -= dt * tau_w / rho;
    ds += dt / (8.0 * rho);
    dt = 0.0;
  }
  if (sigma < sig_eff) {
    dr += ds * (8.0 / 3.0) * sig_eff / rho;
    ds = 0.0;
  }
}

// TenXC model: multiply r2SCAN exchange by the HJS PBE hole ratio F(s,mu/kF)/F(s,0).
// This recovers r2SCAN at zero range parameter; the finite-mu ratio is not an exact r2SCAN hole.
LDFT_HD inline void xcg_sr_r2scan_x(double rho, double sigma, double tau, double mu,
                                    double& e, double& d_rho, double& d_sigma, double& d_tau) {
  e = d_rho = d_sigma = d_tau = 0.0;
  if (rho <= 1e-20) return;
  constexpr double kKfC = 3.0936677262801359310;  // (3 pi^2)^(1/3)
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double denom_s2 = 4.0 * kF * kF * rho * rho;
  const double smin = 1e-40 * denom_s2;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * rho);
  const double tau_eff = (tau < tau_w) ? tau_w : tau;

  double ex = 0.0, dr = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_x(rho, sig_eff, tau_eff, ex, dr, ds, dt);
  r2scan_clipped_derivatives(rho, sigma, sig_eff, tau, tau_w, dr, ds, dt);
  if (mu <= 0.0) {
    e = ex;
    d_rho = dr;
    d_sigma = ds;
    d_tau = dt;
    return;
  }
  const double s_raw = sqrt(sig_eff / denom_s2);
  const double s_val = (s_raw < 1e-7) ? 1e-7 : s_raw;
  const double nu_val = mu / kF;
  const Dual2 fx_mu = hjs_fx_dual(s_val, nu_val);
  Dual2 fx_0 = hjs_fx_dual(s_val, 0.0);
  fx_0.dnu = 0.0;  // F(s,0) varies with s, but its second argument is fixed as density changes.
  Dual2 att = fx_mu / fx_0;
  if (s_raw < s_val) att.ds = 0.0;

  const double ds_drho = -(4.0 / 3.0) * s_raw / rho;
  const double dnu_drho = -nu_val / (3.0 * rho);
  const double dA_drho = att.ds * ds_drho + att.dnu * dnu_drho;
  const double dA_dsig = (att.ds / s_val) * (0.5 / denom_s2);

  e = ex * att.v;
  d_rho = dr * att.v + ex * dA_drho;
  d_sigma = ds * att.v + ex * dA_dsig;
  d_tau = dt * att.v;
}

// Short-range ITYH-r2SCAN exchange (Iikura, Tsuneda, Yanai & Hirao, J. Chem. Phys. 115, 3540 (2001)
// applied to r2SCAN: Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020)):
//   e_x^sr(rho, sigma, tau; mu) = e_x^r2SCAN * F_GAP(k_F / (mu * sqrt(F_x^r2SCAN))),
// where y = k_F / (mu * sqrt(e_x^r2SCAN / e_x^LDA)) = C_y * rho / (mu * sqrt(-e_x^r2SCAN)).
// Satisfies: (1) exact r2SCAN at mu=0, (2) exact UEG attenuation at s=0, alpha=1,
// (3) strictly positive GEA2 c2(nu) > 0 for all nu >= 0, (4) Lieb-Oxford bound F_x <= 1.174,
// and (5) eliminates the -2.67 kcal/mol 1-electron H-atom over-stabilization of the PBE-HJS ratio.
// Only the attenuation depends on the range. Keep the unattenuated
// derivatives in registers for both legs of a two-scale window.
struct ItyhExchange {
  double rho, rho13, ex, dr, ds, dt;

  LDFT_HD void screen(double mu, double& e, double& d_rho, double& d_sigma, double& d_tau) const;
};

LDFT_HD inline ItyhExchange ityh_exchange(double rho, double sigma, double tau, bool continue_alpha) {
  if (rho <= 1e-20) return {};
  constexpr double kKfC = 3.0936677262801359310;      // (3 pi^2)^(1/3)
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double denom_s2 = 4.0 * kF * kF * rho * rho;
  const double smin = 1e-40 * denom_s2;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * rho);
  const double tau_eff = (!continue_alpha && tau < tau_w) ? tau_w : tau;

  double ex = 0.0, dr = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_x(rho, sig_eff, tau_eff, ex, dr, ds, dt);
  r2scan_clipped_derivatives(rho, sigma, sig_eff, tau, tau_w, dr, ds, dt, continue_alpha);
  return {rho, rho13, ex, dr, ds, dt};
}

LDFT_HD inline void ItyhExchange::screen(double mu, double& e, double& d_rho, double& d_sigma, double& d_tau) const {
  constexpr double kAbsCx = 0.73855876638202240588;   // (3/4) * (3/pi)^(1/3)
  constexpr double kCy = 2.6586712358515984316;       // kKfC * sqrt(kAbsCx)
  if (mu <= 0.0 || ex >= 0.0) {
    e = ex;
    d_rho = dr;
    d_sigma = ds;
    d_tau = dt;
    return;
  }
  const double ex_floor = -1e-30 * kAbsCx * rho * rho13;
  const double neg_ex = (ex < ex_floor) ? (-ex) : (-ex_floor);
  const double y = (kCy * rho) / (mu * sqrt(neg_ex));
  double f = 0.0, df = 0.0;
  sr_x_ueg_atten(y, f, df);
  const double ydf = y * df;
  const double scale = f - 0.5 * ydf;

  e = ex * f;
  d_rho = dr * scale + (ex / rho) * ydf;
  d_sigma = ds * scale;
  d_tau = dt * scale;
}

LDFT_HD inline void xcg_sr_r2scan_x_ityh(double rho, double sigma, double tau, double mu,
                                         double& e, double& d_rho, double& d_sigma, double& d_tau,
                                         bool continue_alpha = false) {
  ityh_exchange(rho, sigma, tau, continue_alpha).screen(mu, e, d_rho, d_sigma, d_tau);
}

// Unpolarized complementary short-range meta-GGA r2SCAN correlation:
//   e_c^{sr-r2SCAN}(rho, sigma, tau; mu) = e_c^{r2SCAN}(rho, sigma, tau) * eta(rs, mu),
//   eta(rs, mu) = (1 - g_lr(rs, mu)) + beyond_drpa_scale * g_lr(rs, mu) * (1 - eps_c^dRPA(rs) / eps_c^PW92(rs)).
// eta uses a fitted UEG fraction, not an exact complement. An unpolarized two-electron
// single orbital can have nonzero correlation; TenXC omits this term for a single spin electron.
LDFT_HD inline void xcg_sr_r2scan_c(double rho, double sigma, double tau, double mu, double beyond_drpa_scale,
                                    double& e, double& d_rho, double& d_sigma, double& d_tau) {
  e = d_rho = d_sigma = d_tau = 0.0;
  if (rho <= 1e-20) return;
  constexpr double kRsC = 0.62035049089940001667;  // (3 / (4 pi))^(1/3)
  constexpr double kKfC = 3.0936677262801359310;   // (3 pi^2)^(1/3)
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double smin = 4.0e-40 * kF * kF * rho * rho;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * rho);
  const double tau_eff = (tau < tau_w) ? tau_w : tau;

  double ec = 0.0, dr = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_c_u(rho, sig_eff, tau_eff, ec, dr, ds, dt);
  r2scan_clipped_derivatives(rho, sigma, sig_eff, tau, tau_w, dr, ds, dt);
  if (mu <= 0.0) {
    e = ec;
    d_rho = dr;
    d_sigma = ds;
    d_tau = dt;
    return;
  }
  const double rs = kRsC / rho13;
  const double drs_drho = -rs / (3.0 * rho);
  double g = 0.0, dg_drs = 0.0;
  ueg_lr_drpa_frac(rs, mu, g, dg_drs);

  double eta = 1.0 - g;
  double deta_drs = -dg_drs;
  if (beyond_drpa_scale != 0.0 && g > 0.0) {
    double ec_pw, dec_pw, ec_rpa, dec_rpa;
    pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0, ec_pw, dec_pw);
    pw92_g(rs, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, ec_rpa, dec_rpa);
    if (fabs(ec_pw) > 1e-25) {
      const double ratio = 1.0 - ec_rpa / ec_pw;
      const double dratio_drs = -(dec_rpa * ec_pw - ec_rpa * dec_pw) / (ec_pw * ec_pw);
      eta += beyond_drpa_scale * g * ratio;
      deta_drs += beyond_drpa_scale * (dg_drs * ratio + g * dratio_drs);
    }
  }
  const double deta_drho = deta_drs * drs_drho;
  e = ec * eta;
  d_rho = dr * eta + ec * deta_drho;
  d_sigma = ds * eta;
  d_tau = dt * eta;
}

// Exact spin-polarized PW92 correlation per electron eps_c(rs, zeta) and derivatives (d_rs, d_z).
// Reference: J. P. Perdew & Y. Wang, Phys. Rev. B 45, 13244 (1992), Table I (p=1 for QMC PW92,
// p=3/4 for RPA eps_0/eps_1 and p=1 for RPA -alpha_c).
LDFT_HD inline void pw92_spin(double rs, double z, bool rpa, double& eps, double& deps_drs, double& deps_dz) {
  constexpr double kF0 = 1.7099209341613656176;   // 4 / (9 (2^(1/3) - 1))
  constexpr double kFden = 0.5198420997897463295; // 2^(4/3) - 2
  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  const double opz = 1.0 + zc;
  const double omz = 1.0 - zc;
  const double opz13 = cbrt(opz);
  const double omz13 = cbrt(omz);
  const double fz = (opz * opz13 + omz * omz13 - 2.0) / kFden;
  const double dfz = (4.0 / 3.0) * (opz13 - omz13) / kFden;

  double e0, de0, e1, de1, ma, dma;
  if (!rpa) {
    pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0, e0, de0);
    pw92_g(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, 1.0, e1, de1);
    pw92_g(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, 1.0, ma, dma);
  } else {
    pw92_g(rs, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, e0, de0);
    pw92_g(rs, 0.015545, 0.035374, 6.4869, 1.3083, 0.15180, 0.082349, 0.75, e1, de1);
    pw92_g(rs, 0.016887, 0.028829, 10.357, 3.6231, 0.47990, 0.12279, 1.0, ma, dma);
  }

  const double ac = -ma;
  const double dac = -dma;
  const double z2 = zc * zc;
  const double z3 = z2 * zc;
  const double z4 = z2 * z2;
  const double omz4 = 1.0 - z4;
  const double wa = (fz / kF0) * omz4;
  const double dwa = (dfz * omz4 - 4.0 * fz * z3) / kF0;
  const double wd = fz * z4;
  const double dwd = dfz * z4 + 4.0 * fz * z3;

  eps = e0 + ac * wa + (e1 - e0) * wd;
  deps_drs = de0 + dac * wa + (de1 - de0) * wd;
  deps_dz = ac * dwa + (e1 - e0) * dwd;
}

// Spin-polarized long-range dRPA UEG correlation fraction g_lr(rs, zeta, mu) and (dg_drs, dg_dz).
// Uses the exact ferromagnetic scaling identity of long-range dRPA in the UEG:
//   eps_c^{lr-dRPA}(rs, zeta=1, mu) = (1/2) eps_c^{lr-dRPA}(2^(-4/3) rs, zeta=0, 2 mu)
//   => g_lr(rs, zeta=1, mu) = g_lr(2^(-4/3) rs, zeta=0, 2 mu),
// smoothly interpolated with the PW92 spin function f(zeta) (zero additional empirical parameters;
// cuts zeta=1 UEG error by 140-296x vs unpolarized g_lr(rs, 0, mu)).
LDFT_HD inline void ueg_lr_drpa_frac_spin(double rs, double z, double mu, double& g, double& dg_drs, double& dg_dz) {
  if (mu <= 0.0) {
    g = dg_drs = dg_dz = 0.0;
    return;
  }
  constexpr double kFden = 0.5198420997897463295;  // 2^(4/3) - 2
  constexpr double k2m43 = 0.3968502629920498687;  // 2^(-4/3)
  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  double g0 = 0.0, dg0 = 0.0, g1 = 0.0, dg1_s = 0.0;
  ueg_lr_drpa_frac(rs, mu, g0, dg0);
  ueg_lr_drpa_frac(k2m43 * rs, 2.0 * mu, g1, dg1_s);
  const double dg1 = k2m43 * dg1_s;
  const double opz = 1.0 + zc;
  const double omz = 1.0 - zc;
  const double opz13 = cbrt(opz);
  const double omz13 = cbrt(omz);
  const double fz = (opz * opz13 + omz * omz13 - 2.0) / kFden;
  const double dfz = (4.0 / 3.0) * (opz13 - omz13) / kFden;
  g = g0 + (g1 - g0) * fz;
  dg_drs = dg0 + (dg1 - dg0) * fz;
  dg_dz = (g1 - g0) * dfz;
}

// Spin-polarized complementary short-range PBE correlation (reduces to exact spin-PBE at mu=0 and
// to xcg_sr_pbe_c at ra == rb; Goll-Werner-Stoll 2005 + Zhu-Toulouse-Savin-Angyan 2010).
// sigma = |grad(ra + rb)|^2 = sigma_aa + 2*sigma_ab + sigma_bb.
LDFT_HD inline void xcg_sr_pbe_c_uks(double ra, double rb, double sigma, double mu, double beyond_drpa_scale,
                                     double& e, double& d_ra, double& d_rb, double& d_sigma) {
  e = d_ra = d_rb = d_sigma = 0.0;
  const double rt = ra + rb;
  if (rt <= 1e-25) return;
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kKfC = 3.0936677262801359310;
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kGamma = 0.031090690869654895035;
  constexpr double kBeta0 = 0.06672455060314922;
  constexpr double kCg = 0.25;

  const double lo = 2.3e-16 * rt;
  const double ca = (ra < lo) ? lo : ra;
  const double cb = (rb < lo) ? lo : rb;
  const double n = ca + cb;
  const double z = (ca - cb) / n;
  const double n13 = cbrt(n);
  const double rs = kRsC / n13;
  const double drs_dn = -rs / (3.0 * n);

  double ec_pw = 0.0, dec_pw_drs = 0.0, dec_pw_dz = 0.0;
  pw92_spin(rs, z, false, ec_pw, dec_pw_drs, dec_pw_dz);

  double g = 0.0, dg_drs = 0.0, dg_dz = 0.0;
  if (mu > 0.0) ueg_lr_drpa_frac_spin(rs, z, mu, g, dg_drs, dg_dz);

  const double om_g = 1.0 - g;
  const double eps0 = ec_pw * om_g;
  const double deps0_dn = (dec_pw_drs * om_g - ec_pw * dg_drs) * drs_dn;
  const double deps0_dz = dec_pw_dz * om_g - ec_pw * dg_dz;

  const double opz = 1.0 + z;
  const double omz = 1.0 - z;
  const double opz13 = cbrt(opz);
  const double omz13 = cbrt(omz);
  const double phi = 0.5 * (opz13 * opz13 + omz13 * omz13);
  const double dphi_dz = (1.0 / 3.0) * (1.0 / opz13 - 1.0 / omz13);
  const double phi2 = phi * phi;
  const double phi3 = phi2 * phi;

  const double kF = kKfC * n13;
  const double t2_fac = kPi / (16.0 * phi2 * kF * n * n);
  const double t2 = (sigma > 0.0 ? sigma : 0.0) * t2_fac;
  const double dt2_dn = -(7.0 / 3.0) * t2 / n;
  const double dt2_dz = -2.0 * t2 * dphi_dz / phi;
  const double dt2_ds = t2_fac;

  double H = 0.0, dH_dn = 0.0, dH_dz = 0.0, dH_ds = 0.0;
  const double beta_sr = kBeta0 * om_g * om_g;
  const double dbeta_dn = -2.0 * kBeta0 * om_g * dg_drs * drs_dn;
  const double dbeta_dz = -2.0 * kBeta0 * om_g * dg_dz;
  const double gp3 = kGamma * phi3;
  const double dgp3_dz = 3.0 * kGamma * phi2 * dphi_dz;
  const double x_exp = -eps0 / gp3;
  if (x_exp > 1e-14 && x_exp < 500.0 && beta_sr > 1e-18) {
    const double em1 = expm1(x_exp);
    const double A = (beta_sr / kGamma) / em1;
    const double dA_dbeta = A / beta_sr;
    const double dA_dx = -A * (1.0 + em1) / em1;
    const double dx_dn = -deps0_dn / gp3;
    const double dx_dz = (-deps0_dz * gp3 + eps0 * dgp3_dz) / (gp3 * gp3);
    const double dA_dn = dA_dbeta * dbeta_dn + dA_dx * dx_dn;
    const double dA_dz = dA_dbeta * dbeta_dz + dA_dx * dx_dz;

    const double q = A * t2;
    const double D = 1.0 + q + q * q;
    const double R = (1.0 + q) / D;
    const double dR_dq = -q * (2.0 + q) / (D * D);
    const double bg = beta_sr / kGamma;
    const double X = bg * t2 * R;
    const double l1x = log1p(X);
    H = gp3 * l1x;
    const double dH_dX = gp3 / (1.0 + X);
    const double dX_dbeta = (t2 * R) / kGamma;
    const double dX_dA = bg * t2 * t2 * dR_dq;
    const double dX_dt2 = bg * (R + q * dR_dq);
    dH_dn = dH_dX * (dX_dbeta * dbeta_dn + dX_dA * dA_dn + dX_dt2 * dt2_dn);
    dH_dz = dgp3_dz * l1x + dH_dX * (dX_dbeta * dbeta_dz + dX_dA * dA_dz + dX_dt2 * dt2_dz);
    dH_ds = dH_dX * (dX_dt2 * dt2_ds);
  }

  double eb = 0.0, deb_dn = 0.0, deb_dz = 0.0, deb_ds = 0.0;
  if (beyond_drpa_scale != 0.0 && g > 0.0) {
    double ec_rpa = 0.0, dec_rpa_drs = 0.0, dec_rpa_dz = 0.0;
    pw92_spin(rs, z, true, ec_rpa, dec_rpa_drs, dec_rpa_dz);
    const double diff = ec_pw - ec_rpa;
    const double u_lr = beyond_drpa_scale * g * diff;
    const double du_dn = beyond_drpa_scale * (dg_drs * diff + g * (dec_pw_drs - dec_rpa_drs)) * drs_dn;
    const double du_dz = beyond_drpa_scale * (dg_dz * diff + g * (dec_pw_dz - dec_rpa_dz));
    const double damp = 1.0 / (1.0 + kCg * t2);
    const double ddamp_dt2 = -kCg * damp * damp;
    eb = u_lr * damp;
    deb_dn = du_dn * damp + u_lr * ddamp_dt2 * dt2_dn;
    deb_dz = du_dz * damp + u_lr * ddamp_dt2 * dt2_dz;
    deb_ds = u_lr * ddamp_dt2 * dt2_ds;
  }

  const double eps = eps0 + H + eb;
  const double deps_dn = deps0_dn + dH_dn + deb_dn;
  const double deps_dz = deps0_dz + dH_dz + deb_dz;
  const double deps_ds = dH_ds + deb_ds;

  e = n * eps;
  const double de_dn = eps + n * deps_dn;
  const double de_dz = n * deps_dz;
  d_ra = de_dn + (1.0 - z) * (de_dz / n);
  d_rb = de_dn - (1.0 + z) * (de_dz / n);
  d_sigma = n * deps_ds;
}

LDFT_HD inline void xcg_sr_lda_c_uks(double ra, double rb, double mu, double beyond_drpa_scale,
                                     double& e, double& d_ra, double& d_rb) {
  double d_sig = 0.0;
  xcg_sr_pbe_c_uks(ra, rb, 0.0, mu, beyond_drpa_scale, e, d_ra, d_rb, d_sig);
}

// Spin-polarized complementary short-range meta-GGA r2SCAN correlation:
//   e_c^{sr-r2SCAN}(ra, rb, sigma_tot, tau_tot; mu) = e_c^{r2SCAN}(ra, rb, sigma_tot, tau_tot) * eta(rs, zeta, mu).
// Preserves exact 1-electron self-correlation freedom (e_c = 0 identically for |zeta| = 1, tau = tau_W)
// and reduces to exact spin-polarized r2SCAN at mu = 0 and to xcg_sr_r2scan_c when ra == rb.
LDFT_HD inline void xcg_sr_r2scan_c_uks(double ra, double rb, double sigma, double tau, double mu,
                                        double beyond_drpa_scale, double& e, double& d_ra, double& d_rb,
                                        double& d_sigma, double& d_tau) {
  e = d_ra = d_rb = d_sigma = d_tau = 0.0;
  const double rt = ra + rb;
  if (rt <= 1e-20) return;
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kKfC = 3.0936677262801359310;
  const double lo = 2.3e-16 * rt;
  const double ca = (ra < lo) ? lo : ra;
  const double cb = (rb < lo) ? lo : rb;
  const double n = ca + cb;
  const double z = (ca - cb) / n;
  const double n13 = cbrt(n);
  const double kF = kKfC * n13;
  const double smin = 4.0e-40 * kF * kF * n * n;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * n);
  const double tau_eff = (tau < tau_w) ? tau_w : tau;

  double ec = 0.0, dn = 0.0, dz = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_c(n, z, sig_eff, tau_eff, ec, dn, dz, ds, dt);
  r2scan_clipped_derivatives(n, sigma, sig_eff, tau, tau_w, dn, ds, dt);
  const double da_c = dn + (1.0 - z) * (dz / n);
  const double db_c = dn - (1.0 + z) * (dz / n);
  if (mu <= 0.0) {
    e = ec;
    d_ra = da_c;
    d_rb = db_c;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / n13;
  const double drs_dn = -rs / (3.0 * n);
  double g = 0.0, dg_drs = 0.0, dg_dz = 0.0;
  ueg_lr_drpa_frac_spin(rs, z, mu, g, dg_drs, dg_dz);

  double eta = 1.0 - g;
  double deta_drs = -dg_drs;
  double deta_dz = -dg_dz;
  if (beyond_drpa_scale != 0.0 && g > 0.0) {
    double ec_pw = 0.0, dpw_drs = 0.0, dpw_dz = 0.0;
    double ec_rpa = 0.0, drpa_drs = 0.0, drpa_dz = 0.0;
    pw92_spin(rs, z, false, ec_pw, dpw_drs, dpw_dz);
    pw92_spin(rs, z, true, ec_rpa, drpa_drs, drpa_dz);
    if (fabs(ec_pw) > 1e-25) {
      const double ratio = 1.0 - ec_rpa / ec_pw;
      const double drat_drs = -(drpa_drs * ec_pw - ec_rpa * dpw_drs) / (ec_pw * ec_pw);
      const double drat_dz = -(drpa_dz * ec_pw - ec_rpa * dpw_dz) / (ec_pw * ec_pw);
      eta += beyond_drpa_scale * g * ratio;
      deta_drs += beyond_drpa_scale * (dg_drs * ratio + g * drat_drs);
      deta_dz += beyond_drpa_scale * (dg_dz * ratio + g * drat_dz);
    }
  }
  const double deta_dn = deta_drs * drs_dn;
  const double deta_da = deta_dn + (1.0 - z) * (deta_dz / n);
  const double deta_db = deta_dn - (1.0 + z) * (deta_dz / n);
  e = ec * eta;
  d_ra = da_c * eta + ec * deta_da;
  d_rb = db_c * eta + ec * deta_db;
  d_sigma = ds * eta;
  d_tau = dt * eta;
}

// TenXC v6 short-range correlation complement modes for xcg_sr_r2scan_c_v6[_uks].
// References:
// - Exact UEG LR-dRPA + LR-AC-SOSEX/AXK complement (Toulouse et al., JCP 135, 084119 (2011);
//   Jansen, Liu & Angyan, JCP 133, 174106 (2010); Bates & Furche, JCP 139, 171103 (2013)).
// - Gradient tail damping of beyond-dRPA UEG complement (Goll, Werner & Stoll, PCCP 7, 3917 (2005);
//   Zhu, Toulouse, Savin & Angyan, JCP 132, 244108 (2010)).
enum class SrCorrMode : int {
  kDrpa = 0,      // Legacy TenXC v3/v4: undamped eta = (1 - g) + g * (1 - ec_dRPA / ec_PW92)
  kPureSr = 1,    // Pure SR: eta = 1 - g >= 0 (beyond_drpa_scale = 0)
  kSosex = 2,     // Unified LR-AC-SOSEX: eta = (1 - g) + ((g - h_SOSEX) / (1 + c_g t^2)) * (1 - ec_dRPA / ec_PW92), smooth >= 0
  kAxk = 3,       // Unified LR-AXK:    eta = (1 - g) + ((g - h_AXK)   / (1 + c_g t^2)) * (1 - ec_dRPA / ec_PW92), smooth >= 0
  kDrpaDamp = 4,  // Tail-damped dRPA:  eta = (1 - g) + (g / (1 + c_g t^2)) * (1 - ec_dRPA / ec_PW92), smooth >= 0
};

// Universal dimensionless UEG long-range exchange-ring attenuation fraction
// h(y) = c_inf * y^4 / (y^4 + a2 * y^2 + a0) and dh/dy for y = mu / k_F = alpha * rs * mu.
// Fitted to exact UEG Lindhard AC-SOSEX (RMSE 0.277 mHa/el) and AXK (RMSE 0.288 mHa/el) across
// mu in [0.25, 0.70] and rs in [1, 10]. Exact O(y^4) small-y asymptote and overflow-free for all y >= 0.
LDFT_HD inline void ueg_lr_xring_frac_y(double y, bool is_axk, double& h, double& dh_dy) {
  if (y <= 0.0) {
    h = 0.0;
    dh_dy = 0.0;
    return;
  }
  const double c_inf = is_axk ? 0.5710 : 1.0;
  const double a2 = is_axk ? 0.9193 : 1.6037;
  const double a0 = is_axk ? 0.4414 : 0.3681;
  if (y > 100.0) {
    const double u = 1.0 / y;
    const double u2 = u * u;
    const double u4 = u2 * u2;
    const double den = 1.0 + a2 * u2 + a0 * u4;
    h = c_inf / den;
    dh_dy = (c_inf * 2.0 * u * u2 * (a2 + 2.0 * a0 * u2)) / (den * den);
    return;
  }
  const double y2 = y * y;
  const double y4 = y2 * y2;
  const double den = y4 + a2 * y2 + a0;
  h = (c_inf * y4) / den;
  dh_dy = (c_inf * 2.0 * y * y2 * (a2 * y2 + 2.0 * a0)) / (den * den);
}

// Spin-polarized UEG LR exchange-ring attenuation fraction h(rs, zeta, mu) and (dh_drs, dh_dz).
// Uses exact ferromagnetic momentum scaling k_{F,up} = 2^(1/3) k_F => y_1 = 2^(-1/3) y_0 with PW92 f(zeta).
LDFT_HD inline void ueg_lr_xring_frac_spin(double rs, double z, double mu, bool is_axk,
                                           double& h, double& dh_drs, double& dh_dz) {
  if (mu <= 0.0) {
    h = dh_drs = dh_dz = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;   // (4 / (9 pi))^(1/3)
  constexpr double k2m13 = 0.79370052598409973738; // 2^(-1/3)
  constexpr double kFden = 0.5198420997897463295;  // 2^(4/3) - 2
  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  const double dy0_drs = kAlpha * mu;
  const double y0 = dy0_drs * rs;
  const double dy1_drs = k2m13 * dy0_drs;
  const double y1 = k2m13 * y0;
  double h0 = 0.0, dh0_dy = 0.0, h1 = 0.0, dh1_dy = 0.0;
  ueg_lr_xring_frac_y(y0, is_axk, h0, dh0_dy);
  ueg_lr_xring_frac_y(y1, is_axk, h1, dh1_dy);
  const double dh0 = dh0_dy * dy0_drs;
  const double dh1 = dh1_dy * dy1_drs;
  const double opz = 1.0 + zc;
  const double omz = 1.0 - zc;
  const double opz13 = cbrt(opz);
  const double omz13 = cbrt(omz);
  const double fz = (opz * opz13 + omz * omz13 - 2.0) / kFden;
  const double dfz = (4.0 / 3.0) * (opz13 - omz13) / kFden;
  h = h0 + (h1 - h0) * fz;
  dh_drs = dh0 + (dh1 - dh0) * fz;
  dh_dz = (h1 - h0) * dfz;
}

// Smooth C^inf non-negative floor for eta: eta_pos(x, g) = 0.5 * (x + sqrt(x^2 + delta^2))
// with delta = c_delta * g * (1 - g) (c_delta = 0.01). Exact eta=1 at g=0 (mu=0), exact 0 at g=1 (mu->inf),
// <5e-6 distortion at valence densities (x >= 0.3), strictly > 0 for all 0 < g < 1.
LDFT_HD inline void smooth_pos_eta(double x, double g, double& eta, double& deta_dx, double& deta_dg) {
  constexpr double kCDelta = 0.01;
  const double delta = kCDelta * g * (1.0 - g);
  const double s = sqrt(x * x + delta * delta);
  if (s <= 1e-30) {
    eta = 0.0;
    deta_dx = (x >= 0.0) ? 1.0 : 0.0;
    deta_dg = 0.0;
    return;
  }
  eta = 0.5 * (x + s);
  deta_dx = 0.5 * (1.0 + x / s);
  deta_dg = (0.5 * delta / s) * (kCDelta * (1.0 - 2.0 * g));
}

// Unpolarized TenXC v6 short-range meta-GGA r2SCAN correlation supporting all SrCorrMode complements
// with exact analytical (d_rho, d_sigma, d_tau) derivatives.
LDFT_HD inline void xcg_sr_r2scan_c_v6(double rho, double sigma, double tau, double mu, SrCorrMode mode,
                                       double& e, double& d_rho, double& d_sigma, double& d_tau) {
  if (mode == SrCorrMode::kDrpa) {
    xcg_sr_r2scan_c(rho, sigma, tau, mu, 1.0, e, d_rho, d_sigma, d_tau);
    return;
  }
  if (mode == SrCorrMode::kPureSr) {
    xcg_sr_r2scan_c(rho, sigma, tau, mu, 0.0, e, d_rho, d_sigma, d_tau);
    return;
  }
  e = d_rho = d_sigma = d_tau = 0.0;
  if (rho <= 1e-20) return;
  constexpr double kRsC = 0.62035049089940001667;   // (3 / (4 pi))^(1/3)
  constexpr double kKfC = 3.0936677262801359310;    // (3 pi^2)^(1/3)
  constexpr double kAlpha = 0.52106176119784808;    // (4 / (9 pi))^(1/3)
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kCg = 0.25;                      // Goll-Werner-Stoll tail damping

  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double smin = 4.0e-40 * kF * kF * rho * rho;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * rho);
  const double tau_eff = (tau < tau_w) ? tau_w : tau;

  double ec = 0.0, dr = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_c_u(rho, sig_eff, tau_eff, ec, dr, ds, dt);
  r2scan_clipped_derivatives(rho, sigma, sig_eff, tau, tau_w, dr, ds, dt);
  if (mu <= 0.0) {
    e = ec;
    d_rho = dr;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / rho13;
  const double drs_drho = -rs / (3.0 * rho);
  double g = 0.0, dg_drs = 0.0;
  ueg_lr_drpa_frac(rs, mu, g, dg_drs);

  double h = 0.0, dh_drs = 0.0;
  if (mode == SrCorrMode::kSosex || mode == SrCorrMode::kAxk) {
    const double dy_drs = kAlpha * mu;
    double dh_dy = 0.0;
    ueg_lr_xring_frac_y(dy_drs * rs, mode == SrCorrMode::kAxk, h, dh_dy);
    dh_drs = dh_dy * dy_drs;
  }

  const double sig_pos = (sigma > 0.0) ? sigma : 0.0;
  const double t2_fac = kPi / (16.0 * kF * rho * rho);
  const double t2 = sig_pos * t2_fac;
  const double dt2_drho = -(7.0 / 3.0) * t2 / rho;
  const double dt2_dsig = (sigma > 0.0) ? t2_fac : 0.0;

  double eta_raw = 1.0 - g;
  double dx_drs = -dg_drs;
  double dx_dt2 = 0.0;
  if (g > 0.0) {
    double ec_pw = 0.0, dec_pw = 0.0, ec_rpa = 0.0, dec_rpa = 0.0;
    pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0, ec_pw, dec_pw);
    pw92_g(rs, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, ec_rpa, dec_rpa);
    if (fabs(ec_pw) > 1e-25) {
      const double ratio = 1.0 - ec_rpa / ec_pw;
      const double dratio_drs = -(dec_rpa * ec_pw - ec_rpa * dec_pw) / (ec_pw * ec_pw);
      const double gh = g - h;
      const double dgh_drs = dg_drs - dh_drs;
      const double damp = 1.0 / (1.0 + kCg * t2);
      const double ddamp_dt2 = -kCg * damp * damp;
      const double prod = gh * ratio;
      eta_raw += prod * damp;
      dx_drs += (dgh_drs * ratio + gh * dratio_drs) * damp;
      dx_dt2 = prod * ddamp_dt2;
    }
  }

  double eta = 0.0, deta_dx = 0.0, deta_dg = 0.0;
  smooth_pos_eta(eta_raw, g, eta, deta_dx, deta_dg);
  const double deta_drs = deta_dx * dx_drs + deta_dg * dg_drs;
  const double deta_dt2 = deta_dx * dx_dt2;
  const double deta_drho = deta_drs * drs_drho + deta_dt2 * dt2_drho;
  const double deta_dsig = deta_dt2 * dt2_dsig;

  e = ec * eta;
  d_rho = dr * eta + ec * deta_drho;
  d_sigma = ds * eta + ec * deta_dsig;
  d_tau = dt * eta;
}

// Spin-polarized TenXC v6 short-range meta-GGA r2SCAN correlation supporting all SrCorrMode complements.
// Preserves exact 1-electron self-correlation freedom (e_c = 0 identically for |zeta| = 1, tau = tau_W),
// reduces to exact spin-polarized r2SCAN at mu = 0, and matches xcg_sr_r2scan_c_v6 identically when ra == rb.
LDFT_HD inline void xcg_sr_r2scan_c_v6_uks(double ra, double rb, double sigma, double tau, double mu,
                                           SrCorrMode mode, double& e, double& d_ra, double& d_rb,
                                           double& d_sigma, double& d_tau) {
  if (mode == SrCorrMode::kDrpa) {
    xcg_sr_r2scan_c_uks(ra, rb, sigma, tau, mu, 1.0, e, d_ra, d_rb, d_sigma, d_tau);
    return;
  }
  if (mode == SrCorrMode::kPureSr) {
    xcg_sr_r2scan_c_uks(ra, rb, sigma, tau, mu, 0.0, e, d_ra, d_rb, d_sigma, d_tau);
    return;
  }
  e = d_ra = d_rb = d_sigma = d_tau = 0.0;
  const double rt = ra + rb;
  if (rt <= 1e-20) return;
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kKfC = 3.0936677262801359310;
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kCg = 0.25;

  const double lo = 2.3e-16 * rt;
  const double ca = (ra < lo) ? lo : ra;
  const double cb = (rb < lo) ? lo : rb;
  const double n = ca + cb;
  const double z = (ca - cb) / n;
  const double n13 = cbrt(n);
  const double kF = kKfC * n13;
  const double smin = 4.0e-40 * kF * kF * n * n;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * n);
  const double tau_eff = (tau < tau_w) ? tau_w : tau;

  double ec = 0.0, dn = 0.0, dz = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_c(n, z, sig_eff, tau_eff, ec, dn, dz, ds, dt);
  r2scan_clipped_derivatives(n, sigma, sig_eff, tau, tau_w, dn, ds, dt);
  const double da_c = dn + (1.0 - z) * (dz / n);
  const double db_c = dn - (1.0 + z) * (dz / n);
  if (mu <= 0.0) {
    e = ec;
    d_ra = da_c;
    d_rb = db_c;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / n13;
  const double drs_dn = -rs / (3.0 * n);
  double g = 0.0, dg_drs = 0.0, dg_dz = 0.0;
  ueg_lr_drpa_frac_spin(rs, z, mu, g, dg_drs, dg_dz);

  double h = 0.0, dh_drs = 0.0, dh_dz = 0.0;
  if (mode == SrCorrMode::kSosex || mode == SrCorrMode::kAxk) {
    ueg_lr_xring_frac_spin(rs, z, mu, mode == SrCorrMode::kAxk, h, dh_drs, dh_dz);
  }

  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  const double opz13 = cbrt(1.0 + zc);
  const double omz13 = cbrt(1.0 - zc);
  const double phi = 0.5 * (opz13 * opz13 + omz13 * omz13);
  const double dphi_dz = (1.0 / 3.0) * (1.0 / opz13 - 1.0 / omz13);
  const double sig_pos = (sigma > 0.0) ? sigma : 0.0;
  const double t2_fac = kPi / (16.0 * phi * phi * kF * n * n);
  const double t2 = sig_pos * t2_fac;
  const double dt2_dn = -(7.0 / 3.0) * t2 / n;
  const double dt2_dz = -2.0 * t2 * dphi_dz / phi;
  const double dt2_ds = (sigma > 0.0) ? t2_fac : 0.0;

  double eta_raw = 1.0 - g;
  double dx_drs = -dg_drs;
  double dx_dz = -dg_dz;
  double dx_dt2 = 0.0;
  if (g > 0.0) {
    double ec_pw = 0.0, dpw_drs = 0.0, dpw_dz = 0.0;
    double ec_rpa = 0.0, drpa_drs = 0.0, drpa_dz = 0.0;
    pw92_spin(rs, z, false, ec_pw, dpw_drs, dpw_dz);
    pw92_spin(rs, z, true, ec_rpa, drpa_drs, drpa_dz);
    if (fabs(ec_pw) > 1e-25) {
      const double ratio = 1.0 - ec_rpa / ec_pw;
      const double drat_drs = -(drpa_drs * ec_pw - ec_rpa * dpw_drs) / (ec_pw * ec_pw);
      const double drat_dz = -(drpa_dz * ec_pw - ec_rpa * dpw_dz) / (ec_pw * ec_pw);
      const double gh = g - h;
      const double dgh_drs = dg_drs - dh_drs;
      const double dgh_dz = dg_dz - dh_dz;
      const double damp = 1.0 / (1.0 + kCg * t2);
      const double ddamp_dt2 = -kCg * damp * damp;
      const double prod = gh * ratio;
      eta_raw += prod * damp;
      dx_drs += (dgh_drs * ratio + gh * drat_drs) * damp;
      dx_dz += (dgh_dz * ratio + gh * drat_dz) * damp;
      dx_dt2 = prod * ddamp_dt2;
    }
  }

  double eta = 0.0, deta_dx = 0.0, deta_dg = 0.0;
  smooth_pos_eta(eta_raw, g, eta, deta_dx, deta_dg);
  const double deta_drs = deta_dx * dx_drs + deta_dg * dg_drs;
  const double deta_dz_base = deta_dx * dx_dz + deta_dg * dg_dz;
  const double deta_dt2 = deta_dx * dx_dt2;
  const double deta_dn = deta_drs * drs_dn + deta_dt2 * dt2_dn;
  const double deta_dz = deta_dz_base + deta_dt2 * dt2_dz;
  const double deta_da = deta_dn + (1.0 - z) * (deta_dz / n);
  const double deta_db = deta_dn - (1.0 + z) * (deta_dz / n);
  const double deta_ds = deta_dt2 * dt2_ds;

  e = ec * eta;
  d_ra = da_c * eta + ec * deta_da;
  d_rb = db_c * eta + ec * deta_db;
  d_sigma = ds * eta + ec * deta_ds;
  d_tau = dt * eta;
}

}  // namespace ldft::gto
