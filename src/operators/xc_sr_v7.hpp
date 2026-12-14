// Layer 3 (operators): TenXC v7 short-range complementary correlation and LR-UEG Dyson kernel.
//
// Physics (Three-Range Cusp-Free TenXC v7, Rev 2.0):
//   E_xc^{v7} = E_x^{SR-ITYH-r2SCAN}(omega_x) + a_sr * (K_x - K_x^LR(omega_x)) + K_x^LR(omega_x)
//             + E_c^{SR-v7}(omega_lo, omega_hi, c_mr_os)
//             + c_mr_os * [E_c^{OS-MP2}(omega_hi; sigma^2=4) - E_c^{OS-MP2}(omega_lo; sigma^2=4)]
//             + E_c^{LR-Dyson}(omega_lo; F_xc = F_x^{PGG} + F_{xc}^{LR-UEG})
//
// References:
// - Perdew & Wang, Phys. Rev. B 45, 13244 (1992) (PW92 QMC UEG correlation).
// - Gill, Adamson & Pople, Mol. Phys. 88, 1005 (1996) (short-range UEG exchange attenuation).
// - Paziani, Moroni, Gori-Giorgi & Bachelet, Phys. Rev. B 73, 155111 (2006) (LR-UEG QMC correlation).
// - Olsen & Thygesen, Phys. Rev. B 86, 081103(R) (2012) (rALDA kernel floor).
// - Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021) (sigma^2-MP2).
// - Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel).
// - Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020) (r2SCAN meta-GGA).
#pragma once
#include <cmath>

#include "core/gpu_api.hpp"
#include "operators/xc_sr.hpp"

namespace ldft::gto {

// 2nd-order forward-mode jet {v, d1, d2} for exact analytical d^2/dn^2 of LR-UEG energy density.
struct Jet2 {
  double v, d1, d2;
};
LDFT_HD inline Jet2 j2_add(Jet2 a, Jet2 b) { return {a.v + b.v, a.d1 + b.d1, a.d2 + b.d2}; }
LDFT_HD inline Jet2 j2_sub(Jet2 a, Jet2 b) { return {a.v - b.v, a.d1 - b.d1, a.d2 - b.d2}; }
LDFT_HD inline Jet2 j2_mul(Jet2 a, Jet2 b) {
  return {a.v * b.v, a.d1 * b.v + a.v * b.d1, a.d2 * b.v + 2.0 * a.d1 * b.d1 + a.v * b.d2};
}
LDFT_HD inline Jet2 j2_scale(double c, Jet2 a) { return {c * a.v, c * a.d1, c * a.d2}; }
LDFT_HD inline Jet2 j2_addc(Jet2 a, double c) { return {a.v + c, a.d1, a.d2}; }
LDFT_HD inline Jet2 j2_div(Jet2 a, Jet2 b) {
  const double ib = 1.0 / b.v;
  const double q = a.v * ib;
  const double q1 = (a.d1 - q * b.d1) * ib;
  const double q2 = (a.d2 - 2.0 * q1 * b.d1 - q * b.d2) * ib;
  return {q, q1, q2};
}
LDFT_HD inline Jet2 j2_pow(Jet2 a, double p) {
  const double vp = pow(a.v, p);
  const double d1 = p * vp / a.v;
  const double d2 = d1 * (p - 1.0) / a.v;
  return {vp, d1 * a.d1, d2 * a.d1 * a.d1 + d1 * a.d2};
}
LDFT_HD inline Jet2 j2_log1p(Jet2 a) {
  const double inv = 1.0 / (1.0 + a.v);
  return {log1p(a.v), inv * a.d1, inv * a.d2 - inv * inv * a.d1 * a.d1};
}
LDFT_HD inline Jet2 j2_exp(Jet2 a) {
  const double ev = exp(a.v);
  return {ev, ev * a.d1, ev * (a.d2 + a.d1 * a.d1)};
}
LDFT_HD inline Jet2 j2_erf(Jet2 a) {
  constexpr double k2OverSqrtPi = 1.1283791670955125739;
  const double ev = erf(a.v);
  const double gp = k2OverSqrtPi * exp(-a.v * a.v);
  const double gpp = -2.0 * a.v * gp;
  return {ev, gp * a.d1, gpp * a.d1 * a.d1 + gp * a.d2};
}

// Exact analytical 2nd derivative d^2 (n * eps_xc^{LR-UEG}(n; mu)) / dn^2 <= 0 for Dyson LR-RPA + F_xc.
LDFT_HD inline double fxc_lr_ueg_eval(double rho_tot, double mu) {
  if (rho_tot <= 1e-12 || mu <= 0.0) return 0.0;
  constexpr double kCx = -0.73855876638202240588;    // -(3/4)*(3/pi)^(1/3)
  constexpr double kKfC = 3.0936677262801359310;     // (3 pi^2)^(1/3)
  constexpr double kRsC = 0.62035049089940001667;    // (3/(4 pi))^(1/3)
  constexpr double k2SqrtPi = 3.5449077018110320546; // 2 * sqrt(pi)

  const Jet2 r{rho_tot, 1.0, 0.0};
  const Jet2 r13 = j2_pow(r, 1.0 / 3.0);
  const Jet2 kf = j2_scale(kKfC, r13);
  const Jet2 rs = j2_div(Jet2{kRsC, 0.0, 0.0}, r13);

  // 1) Exact LR-LDA exchange: e_x^LR = e_x^LDA * (1 - F_GAP(kf / mu))
  const Jet2 ex_full = j2_scale(kCx, j2_mul(r, r13));
  const Jet2 yx = j2_scale(1.0 / mu, kf);
  Jet2 f_sr{0.0, 0.0, 0.0};
  if (yx.v < 0.5) {
    const Jet2 y2 = j2_mul(yx, yx);
    constexpr double c[8] = {1.0 / 9.0, -1.0 / 60.0, 1.0 / 420.0, -1.0 / 3240.0,
                             1.0 / 27720.0, -1.0 / 262080.0, 1.0 / 2721600.0, -1.0 / 30844800.0};
    Jet2 acc{c[7], 0.0, 0.0};
    for (int i = 6; i >= 0; --i) acc = j2_addc(j2_mul(acc, y2), c[i]);
    f_sr = j2_mul(y2, acc);
  } else if (yx.v > 50.0) {
    const Jet2 iy = j2_div(Jet2{1.0, 0.0, 0.0}, yx);
    const Jet2 iy2 = j2_mul(iy, iy);
    const Jet2 iy4 = j2_mul(iy2, iy2);
    f_sr = j2_addc(j2_add(j2_scale(-(2.0 / 3.0) * k2SqrtPi, iy), j2_sub(j2_scale(2.0, iy2), j2_scale(2.0 / 3.0, iy4))),
                   1.0);
  } else {
    const Jet2 iy = j2_div(Jet2{1.0, 0.0, 0.0}, yx);
    const Jet2 iy2 = j2_mul(iy, iy);
    const Jet2 y2 = j2_mul(yx, yx);
    const Jet2 omx = j2_sub(Jet2{1.0, 0.0, 0.0}, j2_exp(j2_scale(-1.0, y2)));
    const Jet2 t6 = j2_addc(j2_mul(j2_sub(Jet2{2.0, 0.0, 0.0}, iy2), omx), 1.0);
    const Jet2 t7 = j2_add(j2_scale(-1.0, j2_mul(iy, t6)), j2_scale(k2SqrtPi, j2_erf(yx)));
    f_sr = j2_sub(Jet2{1.0, 0.0, 0.0}, j2_scale(2.0 / 3.0, j2_mul(iy, t7)));
  }
  const Jet2 ex_lr = j2_mul(ex_full, j2_sub(Jet2{1.0, 0.0, 0.0}, f_sr));

  // 2) LR-UEG QMC correlation: r * eps_PW92(rs) * g_qmc(rs, mu)
  const Jet2 sq = j2_pow(rs, 0.5);
  const Jet2 rs32 = j2_mul(rs, sq);
  const Jet2 rs2 = j2_mul(rs, rs);
  constexpr double kA = 0.0310907, ka1 = 0.21370, kb1 = 7.5957, kb2 = 3.5876, kb3 = 1.6382, kb4 = 0.49294;
  const Jet2 q0 = j2_scale(-2.0 * kA, j2_addc(j2_scale(ka1, rs), 1.0));
  const Jet2 q1 = j2_scale(2.0 * kA, j2_add(j2_add(j2_scale(kb1, sq), j2_scale(kb2, rs)),
                                            j2_add(j2_scale(kb3, rs32), j2_scale(kb4, rs2))));
  const Jet2 ec_pw = j2_mul(q0, j2_log1p(j2_div(Jet2{1.0, 0.0, 0.0}, q1)));

  const Jet2 yc = j2_div(Jet2{mu, 0.0, 0.0}, kf);
  const Jet2 yc2 = j2_mul(yc, yc);
  const Jet2 yc3 = j2_mul(yc2, yc);
  const Jet2 bp = j2_scale(0.72, j2_pow(rs, 0.25));
  const Jet2 den = j2_addc(j2_add(j2_add(yc3, j2_mul(bp, yc2)), j2_scale(0.35, yc)), 0.12);
  const Jet2 g_qmc = j2_div(yc3, den);
  const Jet2 ec_lr = j2_mul(j2_mul(r, ec_pw), g_qmc);

  const double d2 = ex_lr.d2 + ec_lr.d2;
  return (d2 < 0.0) ? d2 : 0.0;
}

// Smooth C^2 Becke-Edgecombe iso-orbital indicator w_iso(beta) in [0, 1]:
//   beta = (tau_eff - tau_W) / (tau_eff + tau_UEG_s),  t = clip(2 * beta, 0, 1),  w = 1 - 3 t^2 + 2 t^3.
// Exact 1.0 for 1-orbital densities (tau == tau_W => beta == 0), exact 0.0 for UEG (beta == 1/2).
LDFT_HD inline double w_iso_beta_eval(double rho_s, double sigma_s, double tau_s) {
  if (rho_s <= 1e-14) return 1.0;
  constexpr double kTauUegS = 0.3 * 15.174351079609495;  // 0.3 * (6 pi^2)^(2/3) = 4.552305323882849
  const double tau_w = (sigma_s > 0.0) ? (sigma_s / (8.0 * rho_s)) : 0.0;
  const double tau_eff = (tau_s > tau_w) ? tau_s : tau_w;
  const double r13 = cbrt(rho_s);
  const double tau_ueg = kTauUegS * rho_s * r13 * r13;
  const double denom = tau_eff + tau_ueg;
  if (denom <= 1e-30) return 1.0;
  double beta = (tau_eff - tau_w) / denom;
  if (beta <= 0.0) return 1.0;
  if (beta >= 0.5) return 0.0;
  const double t = 2.0 * beta;
  return 1.0 - t * t * (3.0 - 2.0 * t);
}

// Smooth C^inf UEG long-range Dyson (rALDA + f_xc^{LR-UEG}) correlation fraction g_lr_dyson(rs, mu)
// and analytical derivative dg/drs (RMSE 0.1239 mHa/el across rs in [0.1, 40], mu in [0.15, 4.0]).
LDFT_HD inline void ueg_lr_dyson_frac(double rs, double mu, double& g, double& dg_drs) {
  if (mu <= 0.0) {
    g = 0.0;
    dg_drs = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;  // (4 / (9 pi))^(1/3)
  constexpr double kScaleC = -0.02763654;
  static constexpr double kC[4][4] = {
      {+6.57072355, -33.55016252, +116.95435498, -146.92269340},
      {-14.66366409, +128.01141777, -533.90379786, +732.08259302},
      {+19.45428047, -213.20537139, +931.50535261, -1308.21536153},
      {-12.08071260, +132.11551279, -566.40687994, +795.30778241},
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
  const double scale = 1.0 + kScaleC * u * vp[3];
  const double dscale_drs = kScaleC * (du_drs * vp[3] + 3.0 * u * vp[2] * dv_drs);
  const double L = 2.0 * log(y) + P;
  if (L > 60.0) {
    g = scale;
    dg_drs = dscale_drs;
    return;
  }
  if (L < -60.0) {
    g = 0.0;
    dg_drs = 0.0;
    return;
  }
  const double sig = 1.0 / (1.0 + exp(-L));
  const double dL_drs = 2.0 / rs + dP_du * du_drs + dP_dv * dv_drs;
  g = scale * sig;
  dg_drs = dscale_drs * sig + g * (1.0 - sig) * dL_drs;
}

// Spin-polarized UEG long-range Dyson fraction via exact ferromagnetic momentum scaling + PW92 f(zeta).
LDFT_HD inline void ueg_lr_dyson_frac_spin(double rs, double z, double mu, double& g, double& dg_drs, double& dg_dz) {
  if (mu <= 0.0) {
    g = dg_drs = dg_dz = 0.0;
    return;
  }
  constexpr double kFden = 0.5198420997897463295;  // 2^(4/3) - 2
  constexpr double k2m43 = 0.3968502629920498687;  // 2^(-4/3)
  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  double g0 = 0.0, dg0 = 0.0, g1 = 0.0, dg1_s = 0.0;
  ueg_lr_dyson_frac(rs, mu, g0, dg0);
  ueg_lr_dyson_frac(k2m43 * rs, 2.0 * mu, g1, dg1_s);
  const double dg1 = k2m43 * dg1_s;
  const double opz13 = cbrt(1.0 + zc);
  const double omz13 = cbrt(1.0 - zc);
  const double fz = ((1.0 + zc) * opz13 + (1.0 - zc) * omz13 - 2.0) / kFden;
  const double dfz = (4.0 / 3.0) * (opz13 - omz13) / kFden;
  g = g0 + (g1 - g0) * fz;
  dg_drs = dg0 + (dg1 - dg0) * fz;
  dg_dz = (g1 - g0) * dfz;
}

// Positive magnitude -eps_c^{OS-MP2}(rs, zeta=0; omega, sigma^2=4.0) (Ha/el) and analytical d/drs.
// Fitted with Gell-Mann-Brueckner logarithmic ansatz + 5x5 orthogonal Chebyshev correction (MR RMSE 0.46 mHa/el).
LDFT_HD inline void ueg_os_mp2_s2_mag(double rs, double omega, double& val, double& dval_drs) {
  if (omega <= 0.0) {
    val = 0.0;
    dval_drs = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;
  constexpr double kGamma = 0.031090690869654895035;
  constexpr double kC0 = 0.3626808506;
  constexpr double kC1 = 0.5829417318;
  static constexpr double kC[5][5] = {
      {-1.52401720, +6.96032532, -2.62085673, +0.52221449, +0.01840639},
      {+0.82623787, +9.40939089, -3.10892478, +0.55168520, +0.33762465},
      {-3.89198340, +9.71129968, -3.55384268, +0.65878423, +0.05129787},
      {-0.35233511, +3.28005134, -0.85308075, +0.06935434, +0.22751749},
      {-1.23783377, +1.76840181, -0.51435674, +0.03793073, +0.05377669},
  };
  const double sq = sqrt(rs);
  const double inv1sq = 1.0 / (1.0 + sq);
  const double u = sq * inv1sq;
  const double du_drs = 0.5 * inv1sq * inv1sq / sq;
  const double uc = 2.0 * u - 1.0;
  const double duc_drs = 2.0 * du_drs;

  const double w = omega / (1.0 + omega);
  const double wc = 2.0 * w - 1.0;

  double Tu[5], dTu[5], Tw[5];
  Tu[0] = 1.0;
  Tu[1] = uc;
  Tu[2] = 2.0 * uc * uc - 1.0;
  Tu[3] = (4.0 * uc * uc - 3.0) * uc;
  Tu[4] = 8.0 * uc * uc * uc * uc - 8.0 * uc * uc + 1.0;
  dTu[0] = 0.0;
  dTu[1] = 1.0;
  dTu[2] = 4.0 * uc;
  dTu[3] = 12.0 * uc * uc - 3.0;
  dTu[4] = (32.0 * uc * uc - 16.0) * uc;

  Tw[0] = 1.0;
  Tw[1] = wc;
  Tw[2] = 2.0 * wc * wc - 1.0;
  Tw[3] = (4.0 * wc * wc - 3.0) * wc;
  Tw[4] = 8.0 * wc * wc * wc * wc - 8.0 * wc * wc + 1.0;

  double P = 0.0, dP_duc = 0.0;
  for (int i = 0; i < 5; ++i) {
    double row = 0.0;
    for (int j = 0; j < 5; ++j) row += kC[i][j] * Tw[j];
    P += row * Tu[i];
    dP_duc += row * dTu[i];
  }
  const double P_clamped = fmin(fmax(P, -20.0), 20.0);
  const double eP = exp(P_clamped);
  const double dP_drs = (P == P_clamped) ? (dP_duc * duc_drs) : 0.0;

  const double y = kAlpha * rs * omega;
  const double z = (2.0 * omega) / (kAlpha * rs);
  const double y2 = y * y;
  const double z2 = z * z;
  const double den_y = 1.0 + kC1 * y2;
  const double A = (kC0 * z2) / den_y;
  const double dA_drs = A * (-2.0 / rs) * ((1.0 + 2.0 * kC1 * y2) / den_y);

  const double base = 0.5 * kGamma * log1p(A);
  const double dbase_drs = (0.5 * kGamma / (1.0 + A)) * dA_drs;
  val = base * eP;
  dval_drs = (dbase_drs + base * dP_drs) * eP;
}

// Smooth C^inf opposite-spin polarization scaling factor S_os(rs, z) in [0, 1], exact 1 at z=0, exact 0 at |z|=1,
// with bounded analytical derivatives (dS/drs, dS/dz).
LDFT_HD inline void ueg_os_spin_factor(double rs, double z, double& S, double& dS_drs, double& dS_dz) {
  const double sq = sqrt(rs);
  const double inv1sq = 1.0 / (1.0 + sq);
  const double u = sq * inv1sq;
  const double du_drs = 0.5 * inv1sq * inv1sq / sq;
  const double z2 = z * z;
  const double z4 = z2 * z2;
  const double num = fmax(0.0, 1.0 - z2);
  if (num <= 0.0) {
    S = 0.0;
    dS_drs = 0.0;
    dS_dz = 0.0;
    return;
  }
  // Fitted to exact Lindhard MR,OS spin ratio (RMSE 0.0127): c1(u) in [-0.5, 0.85], c2(u)
  const double c1_raw = -0.14904075 + 2.46159983 * u - 3.12281199 * u * u;
  const double c1 = fmin(fmax(c1_raw, -0.5), 0.85);
  const double dc1_du = (c1 == c1_raw) ? (2.46159983 - 2.0 * 3.12281199 * u) : 0.0;
  const double c2 = -0.79372791 + 1.10495039 * u;
  const double dc2_du = 1.10495039;
  const double den = 1.0 - c1 * z2 + c2 * z4;
  const double inv_den = 1.0 / den;
  S = num * inv_den;
  const double dden_du = -dc1_du * z2 + dc2_du * z4;
  const double dden_dz = -2.0 * c1 * z + 4.0 * c2 * z2 * z;
  dS_drs = (-S * inv_den * dden_du) * du_drs;
  dS_dz = (-2.0 * z * inv_den) - S * inv_den * dden_dz;
}

// Unpolarized TenXC v7 short-range meta-GGA r2SCAN correlation with exact analytical (d_rho, d_sigma, d_tau):
//   e_c^{sr-v7} = e_c^{r2SCAN}(rho, sigma, tau) * eta_v7(rs; omega_lo, omega_hi, c_mr_os),
//   eta_raw = 1 - g_lr_dyson(rs, omega_lo) - c_mr_os * (|e_c^{MR,OS}(rs; omega_lo, omega_hi)| / |e_c^{PW92}(rs)|).
LDFT_HD inline void xcg_sr_r2scan_c_v7(double rho, double sigma, double tau, double omega_lo, double omega_hi,
                                       double c_mr_os, double& e, double& d_rho, double& d_sigma, double& d_tau) {
  e = d_rho = d_sigma = d_tau = 0.0;
  if (rho <= 1e-20) return;
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kKfC = 3.0936677262801359310;
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double smin = 4.0e-40 * kF * kF * rho * rho;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * rho);
  const double tau_eff = (tau < tau_w) ? tau_w : tau;

  double ec = 0.0, dr = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_c_u(rho, sig_eff, tau_eff, ec, dr, ds, dt);
  r2scan_clipped_derivatives(rho, sigma, sig_eff, tau, tau_w, dr, ds, dt);
  if (omega_lo <= 0.0 && (c_mr_os == 0.0 || omega_hi <= omega_lo)) {
    e = ec;
    d_rho = dr;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / rho13;
  const double drs_drho = -rs / (3.0 * rho);
  double g_dys = 0.0, dg_drs = 0.0;
  if (omega_lo > 0.0) ueg_lr_dyson_frac(rs, omega_lo, g_dys, dg_drs);

  double eta_raw = 1.0 - g_dys;
  double dx_drs = -dg_drs;
  if (c_mr_os != 0.0 && omega_hi > omega_lo) {
    double e_hi = 0.0, de_hi = 0.0, e_lo = 0.0, de_lo = 0.0;
    ueg_os_mp2_s2_mag(rs, omega_hi, e_hi, de_hi);
    ueg_os_mp2_s2_mag(rs, omega_lo, e_lo, de_lo);
    const double mr = e_hi - e_lo;
    const double dmr = de_hi - de_lo;
    double ec_pw = 0.0, dec_pw = 0.0;
    pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0, ec_pw, dec_pw);
    const double neg_pw = -ec_pw;
    const double dneg_pw = -dec_pw;
    if (neg_pw > 1e-25) {
      const double g_mr = mr / neg_pw;
      const double dg_mr = (dmr * neg_pw - mr * dneg_pw) / (neg_pw * neg_pw);
      eta_raw -= c_mr_os * g_mr;
      dx_drs -= c_mr_os * dg_mr;
    }
  }

  double eta = 0.0, deta_dx = 0.0, deta_dg = 0.0;
  const double g_ref = fmin(fmax(g_dys, 0.0), 1.0);
  smooth_pos_eta(eta_raw, g_ref, eta, deta_dx, deta_dg);
  const double deta_drs = deta_dx * dx_drs + ((g_ref == g_dys) ? (deta_dg * dg_drs) : 0.0);
  const double deta_drho = deta_drs * drs_drho;

  e = ec * eta;
  d_rho = dr * eta + ec * deta_drho;
  d_sigma = ds * eta;
  d_tau = dt * eta;
}

// Spin-polarized TenXC v7 short-range meta-GGA r2SCAN correlation with exact analytical derivatives.
// Exact 1-electron self-correlation freedom (ec == 0 for |zeta|=1, tau == tau_W); matches RKS identically at ra == rb.
LDFT_HD inline void xcg_sr_r2scan_c_v7_uks(double ra, double rb, double sigma, double tau, double omega_lo,
                                           double omega_hi, double c_mr_os, double& e, double& d_ra, double& d_rb,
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
  if (omega_lo <= 0.0 && (c_mr_os == 0.0 || omega_hi <= omega_lo)) {
    e = ec;
    d_ra = da_c;
    d_rb = db_c;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / n13;
  const double drs_dn = -rs / (3.0 * n);
  double g_dys = 0.0, dg_drs = 0.0, dg_dz = 0.0;
  if (omega_lo > 0.0) ueg_lr_dyson_frac_spin(rs, z, omega_lo, g_dys, dg_drs, dg_dz);

  double eta_raw = 1.0 - g_dys;
  double dx_drs = -dg_drs;
  double dx_dz = -dg_dz;
  if (c_mr_os != 0.0 && omega_hi > omega_lo) {
    double e_hi = 0.0, de_hi = 0.0, e_lo = 0.0, de_lo = 0.0;
    ueg_os_mp2_s2_mag(rs, omega_hi, e_hi, de_hi);
    ueg_os_mp2_s2_mag(rs, omega_lo, e_lo, de_lo);
    const double mr0 = e_hi - e_lo;
    const double dmr0_drs = de_hi - de_lo;

    double S_os = 0.0, dS_drs = 0.0, dS_dz = 0.0;
    ueg_os_spin_factor(rs, z, S_os, dS_drs, dS_dz);
    const double mr_z = mr0 * S_os;
    const double dmr_drs = dmr0_drs * S_os + mr0 * dS_drs;
    const double dmr_dz = mr0 * dS_dz;

    double ec_pw = 0.0, dpw_drs = 0.0, dpw_dz = 0.0;
    pw92_spin(rs, z, false, ec_pw, dpw_drs, dpw_dz);
    const double neg_pw = -ec_pw;
    const double dneg_drs = -dpw_drs;
    const double dneg_dz = -dpw_dz;
    if (neg_pw > 1e-25) {
      const double g_mr = mr_z / neg_pw;
      const double dg_mr_drs = (dmr_drs * neg_pw - mr_z * dneg_drs) / (neg_pw * neg_pw);
      const double dg_mr_dz = (dmr_dz * neg_pw - mr_z * dneg_dz) / (neg_pw * neg_pw);
      eta_raw -= c_mr_os * g_mr;
      dx_drs -= c_mr_os * dg_mr_drs;
      dx_dz -= c_mr_os * dg_mr_dz;
    }
  }

  double eta = 0.0, deta_dx = 0.0, deta_dg = 0.0;
  const double g_ref = fmin(fmax(g_dys, 0.0), 1.0);
  smooth_pos_eta(eta_raw, g_ref, eta, deta_dx, deta_dg);
  const double dg_mask = (g_ref == g_dys) ? 1.0 : 0.0;
  const double deta_drs = deta_dx * dx_drs + dg_mask * deta_dg * dg_drs;
  const double deta_dz = deta_dx * dx_dz + dg_mask * deta_dg * dg_dz;
  const double deta_dn = deta_drs * drs_dn;
  const double deta_da = deta_dn + (1.0 - z) * (deta_dz / n);
  const double deta_db = deta_dn - (1.0 + z) * (deta_dz / n);

  e = ec * eta;
  d_ra = da_c * eta + ec * deta_da;
  d_rb = db_c * eta + ec * deta_db;
  d_sigma = ds * eta;
  d_tau = dt * eta;
}

}  // namespace ldft::gto
