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
// - Toulouse, Colonna & Savin, Phys. Rev. A 70, 062505 (2004) (long-range/short-range UEG separation).
// - Paziani, Moroni, Gori-Giorgi & Bachelet, Phys. Rev. B 73, 155111 (2006) (LR-UEG QMC correlation).
// - Henderson, Izmaylov, Scuseria & Savin, J. Chem. Phys. 128, 194105 (2008) (two-scale SR/MR/LR exchange).
// - Olsen & Thygesen, Phys. Rev. B 86, 081103(R) (2012) (rALDA kernel floor).
// - Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021) (sigma^2-MP2).
// - Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel).
// - Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020) (r2SCAN meta-GGA).
#pragma once
#include <cmath>

#include "core/gpu_api.hpp"
#include "operators/xc_sr.hpp"
#include "operators/xc_bulk.hpp"
#include "operators/xc_v9_coeff.hpp"

namespace ldft::gto {

// Locked sigma^2 value matched by the v7-diff short-range UEG complement (Shee et al., JPCL 12, 12084 (2021)).
// Python TenXCV7 validates sigma2 == kV7DiffSigma2 whenever mr_mode=="diff" has active mid-range coupling.
constexpr double kV7DiffSigma2 = 4.0;

// Mid-range correlation dispatch modes for TenXC v7/v7.2/v8 XC complement and post-SCF kernels.
// 0 preserves the legacy v7 signed omega_hi / sigma2 conventions; 3 selects v7.2 ring_diff;
// 4 selects v8 strictly-concave cross-spin Log-RPA OS-MR with universal screening parameter mr_beta > 0.
enum V72MrMode : int {
  kV72MrLegacy = 0,
  kV72MrRingDiff = 3,
  kV72MrLogRpa = 4,
  kV9MrLogRpa = 5,  // beta=0.85, fixed erf cutoffs 0.45 and 2.60; quartic increment per unit mr_eta
};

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
  constexpr double kTauUegS = 0.3 * 15.192666241151988;  // 0.3 * (6 pi^2)^(2/3) = 4.557799872345596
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

// Exact 3D UEG long-range correlation fraction g_LR(rs, zeta=0; mu) in [0, 1] and analytical dg/drs
// (px_ueg_params.json "g_lr_exact": RMSE 0.0246 mHa/el, max 0.081 mHa/el across rs in [0.5, 20], zeta in [0, 1]).
LDFT_HD inline void ueg_lr_exact_unpol(double rs, double mu, double& g, double& dg_drs) {
  if (mu <= 0.0) {
    g = 0.0;
    dg_drs = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;  // (4 / (9 pi))^(1/3)
  static constexpr double kC0[4][4] = {
      {+6.227907977955804, -31.402916429985066, +82.82369983986194, -118.44570357269906},
      {-12.520264994178525, +104.52356123312916, -278.5465755554676, +422.05271059432823},
      {+12.569642784129828, -155.8763342834244, +372.9016043110187, -531.6777655518558},
      {-6.0718126783395325, +89.38502102330922, -193.97832188001144, +238.17450273184426},
  };
  const double rs_safe = fmax(rs, 1e-12);
  const double sq = sqrt(rs_safe);
  const double inv1sq = 1.0 / (1.0 + sq);
  const double u = sq * inv1sq;
  const double du_drs = (rs > 1e-12) ? (0.5 * inv1sq * inv1sq / sq) : 0.0;

  const double y = kAlpha * rs_safe * mu;
  const double inv1y = 1.0 / (1.0 + y);
  const double v = y * inv1y;
  const double dv_drs = (rs > 1e-12) ? ((kAlpha * mu) * inv1y * inv1y) : 0.0;

  const double up[4] = {1.0, u, u * u, u * u * u};
  const double vp[4] = {1.0, v, v * v, v * v * v};
  double P = 0.0, dP_du = 0.0, dP_dv = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const double c = kC0[i][j];
      P += c * up[i] * vp[j];
      if (i > 0) dP_du += i * c * up[i - 1] * vp[j];
      if (j > 0) dP_dv += j * c * up[i] * vp[j - 1];
    }
  }
  const double y_log = fmax(y, 1e-30);
  const double L = 2.0 * log(y_log) + P;
  const double Lc = fmin(fmax(L, -60.0), 60.0);
  const double sig = 1.0 / (1.0 + exp(-Lc));
  g = sig;
  if (L <= -60.0 || L >= 60.0) {
    dg_drs = 0.0;
  } else {
    const double dL_drs = ((y > 1e-30 && rs > 1e-12) ? (2.0 / rs_safe) : 0.0) + dP_du * du_drs + dP_dv * dv_drs;
    dg_drs = sig * (1.0 - sig) * dL_drs;
  }
}

// Spin-polarized 3D UEG long-range correlation fraction g_LR(rs, zeta; mu) with exact mid-spin correction
// (matches px_ueg.py::g_lr_drpa(exact_fit=True) bit-for-bit, with exact analytical dg/drs and dg/dz).
LDFT_HD inline void ueg_lr_exact_spin(double rs, double z, double mu, double& g, double& dg_drs, double& dg_dz) {
  if (mu <= 0.0) {
    g = dg_drs = dg_dz = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;
  constexpr double kFden = 0.5198420997897463295;  // 2^(4/3) - 2
  constexpr double k2m43 = 0.3968502629920498687;  // 2^(-4/3)
  static constexpr double kCMid[4] = {
      -0.09957835911800873,
      +0.19801794990710544,
      +0.5119612829457673,
      -0.7339538758277955,
  };
  const double rs_safe = fmax(rs, 1e-12);
  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  double g0 = 0.0, dg0 = 0.0, g1 = 0.0, dg1_s = 0.0;
  ueg_lr_exact_unpol(rs_safe, mu, g0, dg0);
  ueg_lr_exact_unpol(k2m43 * rs_safe, 2.0 * mu, g1, dg1_s);
  const double dg1 = k2m43 * dg1_s;

  const double opz13 = cbrt(1.0 + zc);
  const double omz13 = cbrt(1.0 - zc);
  const double fz = ((1.0 + zc) * opz13 + (1.0 - zc) * omz13 - 2.0) / kFden;
  const double dfz = (4.0 / 3.0) * (opz13 - omz13) / kFden;

  const double g_lin = g0 + (g1 - g0) * fz;
  const double dg_lin_drs = dg0 + (dg1 - dg0) * fz;
  const double dg_lin_dz = (g1 - g0) * dfz;

  const double sq = sqrt(rs_safe);
  const double inv1sq = 1.0 / (1.0 + sq);
  const double u = sq * inv1sq;
  const double du_drs = (rs > 1e-12) ? (0.5 * inv1sq * inv1sq / sq) : 0.0;
  const double y = kAlpha * rs_safe * mu;
  const double inv1y = 1.0 / (1.0 + y);
  const double v = y * inv1y;
  const double dv_drs = (rs > 1e-12) ? ((kAlpha * mu) * inv1y * inv1y) : 0.0;

  const double M = kCMid[0] + kCMid[1] * u + kCMid[2] * v + kCMid[3] * u * v;
  const double dM_drs = (kCMid[1] + kCMid[3] * v) * du_drs + (kCMid[2] + kCMid[3] * u) * dv_drs;
  const double h = fz * (1.0 - fz);
  const double dh_dz = (1.0 - 2.0 * fz) * dfz;

  const double g_raw = g_lin + h * M;
  if (g_raw <= 0.0) {
    g = dg_drs = dg_dz = 0.0;
  } else if (g_raw >= 1.0) {
    g = 1.0;
    dg_drs = dg_dz = 0.0;
  } else {
    g = g_raw;
    dg_drs = dg_lin_drs + h * dM_drs;
    dg_dz = dg_lin_dz + dh_dz * M;
  }
}

// Exact 3D UEG cross-term-inclusive OS-MP2_diff correlation energy per electron (<= 0, Ha/el):
//   ec = OS-MP2(v_hi; sigma2) - OS-MP2(v_lo; sigma2), W(q) = v_hi(q)^2 - v_lo(q)^2,
//   w(D; sigma2) = (1 - exp(-sigma2 * D^2)) / D  (sigma2=4.0 Ha^-2: RMSE 0.055 mHa/el across rs in [0.1, 30]).
// Matches px_ueg.py::ec_mr_os_mp2_diff bit-for-bit, with exact analytical (dec_drs, dec_dz).
// Strictly positive complement eta_mr_os_mp2_diff > 0 across all rs in [0.1, 30], zeta in [-1, 1] at sigma2=4.0!
LDFT_HD inline void ueg_mr_os_mp2_diff(double rs, double z, double omega_lo, double omega_hi, double sigma2,
                                       double& ec, double& dec_drs, double& dec_dz) {
  ec = dec_drs = dec_dz = 0.0;
  if (omega_hi <= omega_lo || omega_lo <= 0.0) return;
  const double zc = fmin(fmax(z, -1.0), 1.0);
  const double z2 = zc * zc;
  const double omz2 = 1.0 - z2;
  if (omz2 <= 0.0) return;

  constexpr double kAlpha = 0.52106176119784808;
  static constexpr double kC0[5][4] = {
      {-3.427661574681666, -1.1664508153954014, +6.0889967831303515, -6.378317713028234},
      {+7.278410748447462, -49.08193368883327, +64.31765646759206, -18.161457054927734},
      {+43.989338360493434, +81.28090432294766, -325.56340692536196, +197.76502184113792},
      {-370.69684831043037, +870.9463196230719, -509.26524022289163, -1.8547256565954773},
      {+572.0236787247952, -1751.189722667354, +1747.1079532969734, -554.4535562745215},
  };
  static constexpr double kC1[4][2] = {
      {+0.3657803047349292, -0.0681291321224048},
      {+1.6947385870409803, -2.0374630335694506},
      {-4.950056345875822, +5.110112599835127},
      {+2.835471464733077, -2.928237792522021},
  };
  static constexpr double kC2[3] = {+0.5051438524311745, -1.4237985023081599, +1.1173541607525106};
  static constexpr double kC3[4][3] = {
      {+1.8203468301140104, -3.8482992466007024, -0.5629652099721271},
      {+11.70829354817338, -15.387604162308806, +21.978694937248626},
      {-21.335103015113102, -73.71290088536563, +87.99638401044864},
      {+230.82509119137222, -419.22495019153183, +174.79885695612555},
  };
  static constexpr double kC4[3][3] = {
      {+5.367445559882278, -18.05309206903235, +12.665559293024367},
      {+16.412080700785644, +43.52474931172436, -86.42171417935971},
      {-173.84572399662542, +354.8412476242567, -155.23358685192323},
  };
  static constexpr double kC5[3][2] = {
      {+0.025298652784281263, -0.5011388292497484},
      {+0.9137169631566963, -8.314980310311942},
      {+5.2129349009058785, +6.2082403018887256},
  };
  static constexpr double kC6[2][2] = {
      {+0.4351623583200637, -1.0498283642306032},
      {-1.0415190660617915, +1.7845676580862166},
  };
  static constexpr double kC7[3] = {-3.0363514840621284, -1.2057430356375824, -0.2799892642282879};

  const double rs_safe = fmax(rs, 1e-12);
  const double ol = fmax(omega_lo, 1e-6);
  const double oh = fmax(omega_hi, 1e-6);
  const double y_lo = kAlpha * rs_safe * ol;
  const double y_hi = kAlpha * rs_safe * oh;
  const double r = fmin(fmax(y_lo / fmax(y_hi, 1e-30), 1e-6), 1.0);
  const double omr2 = fmax(0.0, 1.0 - r * r);
  const double nlogr = fmax(0.0, -log(r));
  const double r_fac = omr2 * nlogr;
  if (r_fac <= 0.0) return;

  const double inv1_lo = 1.0 / (1.0 + y_lo);
  const double inv1_lo2 = 1.0 / (1.0 + y_lo * y_lo);
  const double inv1_hi = 1.0 / (1.0 + y_hi);
  const double u_lo = y_lo * inv1_lo;
  const double u_hi = y_hi * inv1_hi;
  const double dulo_drs = (rs > 1e-12) ? (kAlpha * ol * inv1_lo * inv1_lo) : 0.0;
  const double duhi_drs = (rs > 1e-12) ? (kAlpha * oh * inv1_hi * inv1_hi) : 0.0;

  const double b_den = inv1_lo * inv1_lo2;
  const double base = -omz2 * r_fac * b_den;
  const double dbase_drs =
      (rs > 1e-12) ? (base * (-kAlpha * ol) * (inv1_lo + 2.0 * y_lo * inv1_lo2)) : 0.0;
  const double dbase_dz = (2.0 * zc) * r_fac * b_den;

  const double s2 = fmax(sigma2, 0.0);
  const double inv_s = (s2 > 0.0) ? (1.0 / sqrt(s2)) : 0.0;
  const double a2rs2 = kAlpha * kAlpha * rs_safe * rs_safe;
  const bool ef_clamp = (a2rs2 < 1e-12);
  const double E_F = 0.5 / (ef_clamp ? 1e-12 : a2rs2);
  const double dEF_drs = (ef_clamp || rs <= 1e-12) ? 0.0 : (-2.0 * E_F / rs_safe);
  const double den_f = inv_s + E_F + 0.5 * ol * ol;
  const double t_f = (inv_s > 0.0) ? (inv_s / den_f) : 0.0;
  const double dtf_drs = (inv_s > 0.0) ? (-inv_s * dEF_drs / (den_f * den_f)) : 0.0;
  const double t_m = (inv_s > 0.0) ? (inv_s / (inv_s + 0.5 * oh * oh)) : 0.0;

  const double up[5] = {1.0, u_lo, u_lo * u_lo, u_lo * u_lo * u_lo, u_lo * u_lo * u_lo * u_lo};
  const double hp[4] = {1.0, u_hi, u_hi * u_hi, u_hi * u_hi * u_hi};

  double p0 = 0.0, dp0_u = 0.0, dp0_h = 0.0;
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 4; ++j) {
      const double c = kC0[i][j];
      p0 += c * up[i] * hp[j];
      if (i > 0) dp0_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp0_h += j * c * up[i] * hp[j - 1];
    }

  double p1 = 0.0, dp1_u = 0.0, dp1_h = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) {
      const double c = kC1[i][j];
      p1 += c * up[i] * hp[j];
      if (i > 0) dp1_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp1_h += j * c * up[i] * hp[j - 1];
    }

  const double p2 = kC2[0] + kC2[1] * u_lo + kC2[2] * up[2];
  const double dp2_u = kC2[1] + 2.0 * kC2[2] * u_lo;

  double p3 = 0.0, dp3_u = 0.0, dp3_h = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 3; ++j) {
      const double c = kC3[i][j];
      p3 += c * up[i] * hp[j];
      if (i > 0) dp3_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp3_h += j * c * up[i] * hp[j - 1];
    }

  double p4 = 0.0, dp4_u = 0.0, dp4_h = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const double c = kC4[i][j];
      p4 += c * up[i] * hp[j];
      if (i > 0) dp4_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp4_h += j * c * up[i] * hp[j - 1];
    }

  double p5 = 0.0, dp5_u = 0.0, dp5_h = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 2; ++j) {
      const double c = kC5[i][j];
      p5 += c * up[i] * hp[j];
      if (i > 0) dp5_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp5_h += j * c * up[i] * hp[j - 1];
    }

  double p6 = 0.0, dp6_u = 0.0, dp6_h = 0.0;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      const double c = kC6[i][j];
      p6 += c * up[i] * hp[j];
      if (i > 0) dp6_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp6_h += j * c * up[i] * hp[j - 1];
    }

  const double p7 = kC7[0] + kC7[1] * u_lo + kC7[2] * z2;

  const double tf2 = t_f * t_f;
  const double z4 = z2 * z2;
  const double P = p0 + z2 * p1 + z4 * p2 + t_f * p3 + tf2 * p4 + t_m * p5 + (z2 * t_f) * p6 + (t_f * t_m) * p7;
  const double Pc = fmin(fmax(P, -80.0), 40.0);
  const double eP = exp(Pc);
  ec = base * eP;

  if (P != Pc) {
    dec_drs = dbase_drs * eP;
    dec_dz = dbase_dz * eP;
  } else {
    const double dP_du = dp0_u + z2 * dp1_u + z4 * dp2_u + t_f * dp3_u + tf2 * dp4_u + t_m * dp5_u +
                         (z2 * t_f) * dp6_u + (t_f * t_m) * kC7[1];
    const double dP_dh = dp0_h + z2 * dp1_h + t_f * dp3_h + tf2 * dp4_h + t_m * dp5_h + (z2 * t_f) * dp6_h;
    const double dP_dtf = p3 + 2.0 * t_f * p4 + z2 * p6 + t_m * p7;
    const double dP_dz2 = p1 + 2.0 * z2 * p2 + t_f * p6 + (t_f * t_m) * kC7[2];

    const double dP_drs = dP_du * dulo_drs + dP_dh * duhi_drs + dP_dtf * dtf_drs;
    const double dP_dz = dP_dz2 * (2.0 * zc);
    dec_drs = (dbase_drs + base * dP_drs) * eP;
    dec_dz = (dbase_dz + base * dP_dz) * eP;
  }
}

// Exact 3D UEG MR-OS-Ring correlation energy per electron (<= 0, Ha/el):
//   E_c^{MR-OS-Ring} = E_c^{dRPA}(alpha * v_mr, Pi_up + Pi_dn) - E_c^{dRPA}(alpha * v_mr, Pi_up)
//                      - E_c^{dRPA}(alpha * v_mr, Pi_dn),  v_mr(r) = (erf(omega_hi r) - erf(omega_lo r)) / r.
// Identically 0.0 for |zeta| = 1.0, alpha <= 0.0, or omega_hi <= omega_lo (RMSE 0.036 mHa/el across rs in [0.1, 30]).
// Matches px_ueg.py::ec_mr_os_ring bit-for-bit, with exact analytical (dec_drs, dec_dz).
LDFT_HD inline void ueg_mr_os_ring(double rs, double z, double alpha, double omega_lo, double omega_hi,
                                   double& ec, double& dec_drs, double& dec_dz) {
  ec = dec_drs = dec_dz = 0.0;
  if (omega_hi <= omega_lo || omega_lo <= 0.0 || alpha <= 0.0) return;
  const double zc = fmin(fmax(z, -1.0), 1.0);
  const double z2 = zc * zc;
  const double omz2 = 1.0 - z2;
  if (omz2 <= 0.0) return;

  constexpr double kAlpha = 0.52106176119784808;
  static constexpr double kC0[5][4] = {
      {-6.114469620414106, +13.045697073440262, -29.913015211431034, +22.508791589086453},
      {+44.20571443631729, -188.27263672132133, +363.91986195873244, -264.90493047361343},
      {-425.9334638199367, +1611.174778011101, -2264.2284696516335, +1179.9744148892082},
      {+974.934731013297, -3935.4432786474918, +5356.208294319658, -2401.1400101502672},
      {-131.88441625089416, +1513.7551750310702, -3126.673271830054, +1679.5153943702514},
  };
  static constexpr double kC1[4][3] = {
      {-15.815831829282683, +35.11800912151569, -19.390642019321458},
      {+143.86529641488744, -455.0007027896044, +382.6536840217109},
      {+126.53375430247405, +74.51954193355591, -468.76805224369616},
      {-1241.3221470157023, +2814.9295757958953, -1362.8170872354365},
  };
  static constexpr double kC2[3][3] = {
      {+17.103568758462323, -20.842544306421118, -14.196362083232783},
      {-267.92238232423847, +591.3222710371483, -258.93297781615246},
      {+653.4483060729477, -1589.856399916456, +889.4401457608801},
  };
  static constexpr double kC3[4][2] = {
      {+0.4100376979833661, -0.2157708383798434},
      {+2.9713696409324326, -3.77916854843597},
      {-14.694426332537702, +17.20685099450268},
      {+9.515666462485353, -11.530179078362089},
  };
  static constexpr double kC4[2][2] = {
      {-0.05330115733875204, -0.11344843534792332},
      {+1.330866214964694, -1.2863461299142582},
  };
  static constexpr double kC5[3] = {+0.5403946707169422, -2.1027238800487846, +1.9261101408189203};

  const double rs_safe = fmax(rs, 1e-12);
  const double ol = fmax(omega_lo, 1e-6);
  const double oh = fmax(omega_hi, 1e-6);
  const double al = alpha;
  const double y_lo = kAlpha * rs_safe * ol;
  const double y_hi = kAlpha * rs_safe * oh;
  const double r = fmin(fmax(y_lo / fmax(y_hi, 1e-30), 1e-6), 1.0);
  const double omr2 = fmax(0.0, 1.0 - r * r);
  const double nlogr = fmax(0.0, -log(r));
  const double r_fac = omr2 * nlogr;
  if (r_fac <= 0.0) return;

  const double inv1_lo = 1.0 / (1.0 + y_lo);
  const double inv1_lo2 = 1.0 / (1.0 + y_lo * y_lo);
  const double inv1_hi = 1.0 / (1.0 + y_hi);
  const double u_lo = y_lo * inv1_lo;
  const double u_hi = y_hi * inv1_hi;
  const double dulo_drs = (rs > 1e-12) ? (kAlpha * ol * inv1_lo * inv1_lo) : 0.0;
  const double duhi_drs = (rs > 1e-12) ? (kAlpha * oh * inv1_hi * inv1_hi) : 0.0;

  const double ars = al * rs_safe;
  const double inv1_ts = 1.0 / (1.0 + ars);
  const double t_s = ars * inv1_ts;
  const double dts_drs = (rs > 1e-12) ? (al * inv1_ts * inv1_ts) : 0.0;

  const double b_den = inv1_lo * inv1_lo * inv1_lo2;
  const double base = -omz2 * (al * al) * r_fac * b_den;
  const double dbase_drs =
      (rs > 1e-12) ? (base * (-kAlpha * ol) * (2.0 * inv1_lo + 2.0 * y_lo * inv1_lo2)) : 0.0;
  const double dbase_dz = (2.0 * zc) * (al * al) * r_fac * b_den;

  const double up[5] = {1.0, u_lo, u_lo * u_lo, u_lo * u_lo * u_lo, u_lo * u_lo * u_lo * u_lo};
  const double hp[4] = {1.0, u_hi, u_hi * u_hi, u_hi * u_hi * u_hi};

  double p0 = 0.0, dp0_u = 0.0, dp0_h = 0.0;
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 4; ++j) {
      const double c = kC0[i][j];
      p0 += c * up[i] * hp[j];
      if (i > 0) dp0_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp0_h += j * c * up[i] * hp[j - 1];
    }

  double p1 = 0.0, dp1_u = 0.0, dp1_h = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 3; ++j) {
      const double c = kC1[i][j];
      p1 += c * up[i] * hp[j];
      if (i > 0) dp1_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp1_h += j * c * up[i] * hp[j - 1];
    }

  double p2 = 0.0, dp2_u = 0.0, dp2_h = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const double c = kC2[i][j];
      p2 += c * up[i] * hp[j];
      if (i > 0) dp2_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp2_h += j * c * up[i] * hp[j - 1];
    }

  double p3 = 0.0, dp3_u = 0.0, dp3_h = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) {
      const double c = kC3[i][j];
      p3 += c * up[i] * hp[j];
      if (i > 0) dp3_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp3_h += j * c * up[i] * hp[j - 1];
    }

  double p4 = 0.0, dp4_u = 0.0, dp4_h = 0.0;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      const double c = kC4[i][j];
      p4 += c * up[i] * hp[j];
      if (i > 0) dp4_u += i * c * up[i - 1] * hp[j];
      if (j > 0) dp4_h += j * c * up[i] * hp[j - 1];
    }

  const double p5 = kC5[0] + kC5[1] * u_lo + kC5[2] * up[2];
  const double dp5_u = kC5[1] + 2.0 * kC5[2] * u_lo;

  const double ts2 = t_s * t_s;
  const double z4 = z2 * z2;
  const double P = p0 + t_s * p1 + ts2 * p2 + z2 * p3 + (z2 * t_s) * p4 + z4 * p5;
  const double Pc = fmin(fmax(P, -80.0), 40.0);
  const double eP = exp(Pc);
  ec = base * eP;

  if (P != Pc) {
    dec_drs = dbase_drs * eP;
    dec_dz = dbase_dz * eP;
  } else {
    const double dP_du = dp0_u + t_s * dp1_u + ts2 * dp2_u + z2 * dp3_u + (z2 * t_s) * dp4_u + z4 * dp5_u;
    const double dP_dh = dp0_h + t_s * dp1_h + ts2 * dp2_h + z2 * dp3_h + (z2 * t_s) * dp4_h;
    const double dP_dts = p1 + 2.0 * t_s * p2 + z2 * p4;
    const double dP_dz2 = p3 + t_s * p4 + 2.0 * z2 * p5;

    const double dP_drs = dP_du * dulo_drs + dP_dh * duhi_drs + dP_dts * dts_drs;
    const double dP_dz = dP_dz2 * (2.0 * zc);
    dec_drs = (dbase_drs + base * dP_drs) * eP;
    dec_dz = (dbase_dz + base * dP_dz) * eP;
  }
}

// Unpolarized TenXC v7/v7.1 short-range meta-GGA r2SCAN correlation with exact analytical (d_rho, d_sigma, d_tau):
// Exact 3D UEG opposite-spin ring correlation energy per electron for a single range-separated interaction
// V(omega) = erf(omega * r) / r:
//   e_c^{OS-Ring}(rs, zeta; omega) = e_c^{dRPA}(V(omega), Pi_a + Pi_b) - e_c^{dRPA}(V(omega), Pi_a)
//                                  - e_c^{dRPA}(V(omega), Pi_b),
// fitted over rs in [0.1, 30], zeta in [0, 0.96], omega in [0.20, 6.00] + omega -> inf (exact spin-scaling
// Lindhard integration, 54 parameters, diff RMSE = 0.046 mHa/el, unseen RMSE = 0.072 mHa/el, 0 monotonicity
// violations, exact 0 with finite smooth derivative at |zeta| = 1 via PW92 f(zeta)).
// References: Perdew & Wang, Phys. Rev. B 45, 13244 (1992); Toulouse, Colonna & Savin, Phys. Rev. A 70, 062505 (2004).
LDFT_HD inline void ueg_os_ring_single(double rs, double z, double omega, double& ec, double& dec_drs, double& dec_dz) {
  ec = dec_drs = dec_dz = 0.0;
  if (omega <= 0.0) return;

  constexpr double kAlpha = 0.52106176119784808;   // (4 / (9 pi))^(1/3)
  constexpr double kFden = 0.5198420997897463295;  // 2^(4/3) - 2
  constexpr double kSlope = 2.313196673365698;
  constexpr double kQ0[3] = {0.024044480920709002, -0.054437493418597965, 0.030199327409764092};
  constexpr double kQ1[3] = {-0.03501892494223066, 0.08402260763564215, 0.04280805821821409};
  constexpr double kQ2[2] = {0.909871979486957, -1.089126127396502};
  constexpr double kC0[5][4] = {
      {6.723548030731104, -28.822425953310233, 80.79895495108804, -89.3064360241615},
      {-14.287370811931039, 101.07198569830943, -409.71650232158885, 526.1384742064118},
      {12.581633502721271, -133.41081557919114, 769.2773727666009, -1150.9907189898308},
      {-3.9966954414397295, 46.13547216475011, -576.6563302049627, 1070.2997273592423},
      {-1.8767317307037932, 19.77523961492472, 123.16349618000963, -352.0480911370131},
  };
  constexpr double kC1[4][4] = {
      {-0.4783028114789836, 0.2467939628510329, 17.339904728469044, -21.33608292238578},
      {7.100459737596408, -32.65791229773882, -4.0366524437183555, 71.29536083769422},
      {-17.335784436825257, 104.93678227311382, -123.26122754673115, -39.02577398433999},
      {14.047346646617749, -91.67560859742493, 143.20705171843414, -29.088989566769882},
  };
  constexpr double kC2[3][3] = {
      {0.2706701026776022, 1.404145022662352, -9.511003976446553},
      {-1.8954658795503199, 9.479962374536042, 0.5505747174248851},
      {2.2862753659634976, -11.758656968902967, 11.349700357253589},
  };

  const double rs_c = (rs > 1e-12) ? rs : 1e-12;
  const double drs_c = (rs > 1e-12) ? 1.0 : 0.0;
  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  const double dz_c = (fabs(z) < 1.0 - 1e-15) ? 1.0 : 0.0;
  const double opz = 1.0 + zc;
  const double omz = 1.0 - zc;
  const double opz13 = cbrt(opz);
  const double omz13 = cbrt(omz);
  const double fz = (opz * opz13 + omz * omz13 - 2.0) / kFden;
  const double dfz_dz = ((4.0 / 3.0) * (opz13 - omz13) / kFden) * dz_c;
  const double fz2 = fz * fz;
  const double omf = fmax(0.0, 1.0 - fz);

  // Unpolarized full-range opposite-spin dRPA anchor: e_c^RPA(rs, 0) - 0.5 * e_c^RPA(0.5*rs, 0).
  double e_full = 0.0, de_full = 0.0, e_half = 0.0, de_half = 0.0;
  pw92_g(rs_c, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, e_full, de_full);
  pw92_g(0.5 * rs_c, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, e_half, de_half);
  const double ec0 = e_full - 0.5 * e_half;
  const double dec0_drs = (de_full - 0.25 * de_half) * drs_c;

  const double sq = sqrt(rs_c);
  const double inv1s = 1.0 / (1.0 + sq);
  const double u = sq * inv1s;
  const double du_drs = (0.5 / sq) * inv1s * inv1s * drs_c;

  const double y = kAlpha * rs_c * omega;
  const double dy_drs = kAlpha * omega * drs_c;
  const double inv1y = 1.0 / (1.0 + y);
  const double v = y * inv1y;
  const double dv_drs = dy_drs * inv1y * inv1y;

  const double up[5] = {1.0, u, u * u, u * u * u, u * u * u * u};
  const double vp[4] = {1.0, v, v * v, v * v * v};

  const double q0v = kQ0[0] + kQ0[1] * u + kQ0[2] * up[2];
  const double q1v = kQ1[0] + kQ1[1] * u + kQ1[2] * up[2];
  const double q2v = kQ2[0] + kQ2[1] * u;
  const double dq0_du = kQ0[1] + 2.0 * kQ0[2] * u;
  const double dq1_du = kQ1[1] + 2.0 * kQ1[2] * u;
  const double dq2_du = kQ2[1];
  const double q_raw = q0v + fz * q1v + fz2 * q2v;
  const double qc = fmin(fmax(q_raw, -20.0), 20.0);
  const double in_q = (q_raw > -20.0 && q_raw < 20.0) ? 1.0 : 0.0;
  const double exp_q = exp(qc);
  const double dq_drs = in_q * (dq0_du + fz * dq1_du + fz2 * dq2_du) * du_drs;
  const double dq_dz = in_q * (q1v + 2.0 * fz * q2v) * dfz_dz;

  const double amp_base = ec0 * exp_q;
  const double amp = omf * amp_base;
  const double damp_drs = omf * (dec0_drs * exp_q + amp_base * dq_drs);
  const double damp_dz = -dfz_dz * amp_base + amp * dq_dz;

  double p0 = 0.0, dp0_du = 0.0, dp0_dv = 0.0;
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 4; ++j) {
      const double c = kC0[i][j];
      p0 += c * up[i] * vp[j];
      if (i > 0) dp0_du += c * static_cast<double>(i) * up[i - 1] * vp[j];
      if (j > 0) dp0_dv += c * static_cast<double>(j) * up[i] * vp[j - 1];
    }
  }
  double p1 = 0.0, dp1_du = 0.0, dp1_dv = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const double c = kC1[i][j];
      p1 += c * up[i] * vp[j];
      if (i > 0) dp1_du += c * static_cast<double>(i) * up[i - 1] * vp[j];
      if (j > 0) dp1_dv += c * static_cast<double>(j) * up[i] * vp[j - 1];
    }
  }
  double p2 = 0.0, dp2_du = 0.0, dp2_dv = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const double c = kC2[i][j];
      p2 += c * up[i] * vp[j];
      if (i > 0) dp2_du += c * static_cast<double>(i) * up[i - 1] * vp[j];
      if (j > 0) dp2_dv += c * static_cast<double>(j) * up[i] * vp[j - 1];
    }
  }

  const double y_safe = (y > 1e-30) ? y : 1e-30;
  const double d_lny_drs = (y > 1e-30) ? (dy_drs / y) : 0.0;
  const double L = kSlope * log(y_safe) + p0 + fz * p1 + fz2 * p2;
  const double dL_drs =
      kSlope * d_lny_drs + (dp0_du + fz * dp1_du + fz2 * dp2_du) * du_drs + (dp0_dv + fz * dp1_dv + fz2 * dp2_dv) * dv_drs;
  const double dL_dz = (p1 + 2.0 * fz * p2) * dfz_dz;

  double g = 0.0, dg_dL = 0.0;
  if (L >= 60.0) {
    g = 1.0;
  } else if (L > -60.0) {
    if (L >= 0.0) {
      g = 1.0 / (1.0 + exp(-L));
    } else {
      const double eL = exp(L);
      g = eL / (1.0 + eL);
    }
    dg_dL = g * (1.0 - g);
  }
  const double dg_drs = dg_dL * dL_drs;
  const double dg_dz = dg_dL * dL_dz;

  ec = amp * g;
  dec_drs = damp_drs * g + amp * dg_drs;
  dec_dz = damp_dz * g + amp * dg_dz;
}

// TenXC v7.2 Design B: UEG difference of resummed opposite-spin rings
//   e_c^{ring_diff}(rs, zeta; omega_lo, omega_hi) = e_c^{OS-Ring}(rs, zeta; omega_hi) - e_c^{OS-Ring}(rs, zeta; omega_lo).
// Strictly negative for omega_hi > omega_lo, |zeta| < 1; exact 0 at |zeta| = 1 or omega_hi <= omega_lo.
LDFT_HD inline void ueg_mr_os_ring_diff(double rs, double z, double omega_lo, double omega_hi, double& ec,
                                        double& dec_drs, double& dec_dz) {
  ec = dec_drs = dec_dz = 0.0;
  if (omega_hi <= omega_lo) return;
  double e_hi = 0.0, drs_hi = 0.0, dz_hi = 0.0;
  double e_lo = 0.0, drs_lo = 0.0, dz_lo = 0.0;
  ueg_os_ring_single(rs, z, omega_hi, e_hi, drs_hi, dz_hi);
  if (omega_lo > 0.0) ueg_os_ring_single(rs, z, omega_lo, e_lo, drs_lo, dz_lo);
  ec = e_hi - e_lo;
  dec_drs = drs_hi - drs_lo;
  dec_dz = dz_hi - dz_lo;
}

// TenXC v8: Strictly-concave cross-spin Log-RPA opposite-spin correlation per electron in the 3D UEG
// at single cutoff omega > 0 and universal screening parameter beta > 0:
//   g_log(sigma; beta) = (2 / beta^2) * [ln(1 + beta * sigma) - beta * sigma],
//   sigma(q, iw) = v_omega(q) * sqrt(Pi_a(q, iw) * Pi_b(q, iw)),
// using the exact beta-scaling theorem (verified to 3.47e-17 Ha/el against 3D Lindhard quadrature):
//   e_c^{Log-OS}(rs, zeta; omega, beta) == e_c^{Log-OS}(beta * rs, zeta; omega / beta, beta = 1).
// Wang-Perdew spin coordinate phi_WP(zeta) = 0.5*((1+zeta)^(2/3)+(1-zeta)^(2/3)) captures the minority k_F
// scaling as |zeta| -> 1 while (1 - f(zeta)) enforces exact 0 with finite smooth derivative at |zeta| = 1.
// Universal unseen beta-scaled RMSE across beta in [0.5, 1.5]: 0.03557 mHa/el, 0 monotonicity violations.
// References:
// - Perdew & Wang, Phys. Rev. B 45, 13244 (1992) (PW92 RPA anchor and spin-scaling factor).
// - Wang & Perdew, Phys. Rev. B 43, 8911 (1991) (spin-scaling function phi(zeta)).
// - Toulouse, Colonna & Savin, Phys. Rev. A 70, 062505 (2004) (range-separated UEG correlation).
template <bool Unpolarized = false>
LDFT_HD inline void ueg_os_log_single(double rs_c, double drs_c, double z, double om_s, double ec0, double dec0_drs,
                                      double& ec, double& dec_drs, double& dec_dz) {

  constexpr double kAlpha = 0.52106176119784808;   // (4/(9 pi))^(1/3)
  constexpr double kFden = 0.5198420997897463295;  // 2^(4/3) - 2
  constexpr double kPden = 0.2062994740159002096;  // 1 - 2^(-1/3)
  constexpr double kSloU[3] = {1.3331410431355937, 4.5470974729607754, -4.6613169389928064};
  constexpr double kSloSz = -0.02107955463910734;
  constexpr double kShiU[3] = {17.042281324480857, -19.406685430294928, 3.7641139402413781};
  constexpr double kShiSz = 0.39403679868343899;
  constexpr double kQ[4][5] = {
      {0.0060474193195955359, -0.16214016415220295, 0.24665862644619629, 0.098788416055966444, -0.21140858815677355},
      {0.28537592587460503, 9.4058853142715879, -36.582079627460416, 48.772787213685646, -21.85395444884438},
      {1.1303459712272304, -43.006072583980668, 165.8816608153719, -224.90123202342195, 102.4618498113484},
      {-0.21204910967687118, 38.800701033789181, -151.00655678377873, 203.94775460040154, -92.219797596786023}
  };
  constexpr double kL[4][5][5] = {
      {
        {4.9293838970891173, 26.070578113390617, -107.15050508438132, 131.77535134297614, -88.635880793393341},
        {-2.4747885331839274, -68.201110470186407, 431.73306167349898, -926.7467639739848, 662.18301891415331},
        {37.882547190598814, -201.91877653572129, -186.92420695690768, 1712.0471188432432, -1611.6144524015945},
        {-101.95554042376246, 736.4661974797782, -1280.2858015576946, -190.94046476498349, 1163.0869845056518},
        {64.635943163271421, -535.81588457669375, 1294.8521352427404, -926.6356744573734, -35.934162018308484}
      },
      {
        {0.6199241702348689, -5.6338224918448567, -4.2878880516371964, -62.93889492236567, 81.210222484860267},
        {-7.8225149913830574, 58.404401566877539, -9.4821993141987058, 75.753327002874499, -256.02169590075482},
        {25.800928600578462, -255.80923147948965, 626.82940309567903, -627.07781473137959, 594.12736840405694},
        {-19.538031111788349, 377.90455309582285, -1438.8093314442744, 1757.0379124042756, -1016.4421721281037},
        {-3.1653980742649166, -164.40267738553646, 838.0990299059099, -1213.0998076151877, 648.96392430477647}
      },
      {
        {-1.8334041396406213, 22.763233426208792, 47.919741245900482, 98.376442799379674, 0.0},
        {35.076832347313399, -158.49943750586033, -124.03970521560106, -118.09665649226238, 0.0},
        {-99.60712649258727, 376.44342943483161, -237.09091728548742, 101.18064737765633, 0.0},
        {79.793057965871157, -281.13519028428954, 414.04308196462989, -149.26143299866655, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0}
      },
      {
        {2.0956392861881179, -24.022357043329919, -21.808953515871067, -96.503297463577638, 0.0},
        {-30.969854258547397, 165.30360037107312, -46.861566995864848, 190.28970864315932, 0.0},
        {85.555725454013455, -343.36452780372747, 454.54647771360726, -237.933331194988, 0.0},
        {-67.406667991409421, 229.91431175895846, -471.69374663618237, 207.22695124086124, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0}
      }
  };

  const double zc = fmin(fmax(z, -1.0 + 1e-15), 1.0 - 1e-15);
  const double dz_c = (fabs(z) < 1.0 - 1e-15) ? 1.0 : 0.0;
  const double opz = 1.0 + zc;
  const double omz = 1.0 - zc;
  const double opz13 = cbrt(opz);
  const double omz13 = cbrt(omz);
  const double fz = (opz * opz13 + omz * omz13 - 2.0) / kFden;
  const double dfz_dz = ((4.0 / 3.0) * (opz13 - omz13) / kFden) * dz_c;
  const double omf = fmax(0.0, 1.0 - fz);

  const double phi_wp = 0.5 * (opz13 * opz13 + omz13 * omz13);
  const double dphi_dz = ((1.0 / 3.0) * (1.0 / opz13 - 1.0 / omz13)) * dz_c;
  const double sz_raw = (1.0 - phi_wp) / kPden;
  const double sz = fmin(fmax(sz_raw, 0.0), 1.0);
  const double dsz_dz = (sz_raw > 0.0 && sz_raw < 1.0) ? (-dphi_dz / kPden) : 0.0;
  const double sp[4] = {1.0, sz, sz * sz, sz * sz * sz};

  const double sq = sqrt(rs_c);
  const double inv1s = 1.0 / (1.0 + sq);
  const double u = sq * inv1s;
  const double du_drs = (0.5 / sq) * inv1s * inv1s * drs_c;

  const double y = kAlpha * rs_c * om_s;
  const double dy_drs = kAlpha * om_s * drs_c;
  const double inv1y = 1.0 / (1.0 + y);
  const double v = y * inv1y;
  const double dv_drs = dy_drs * inv1y * inv1y;

  const double up[5] = {1.0, u, u * u, u * u * u, u * u * u * u};
  const double vp[5] = {1.0, v, v * v, v * v * v, v * v * v * v};

  // At z=0 both sz and its first derivative vanish exactly. Only the
  // constant spin plane contributes, for either cutoff of the RKS fit.
  constexpr int planes = Unpolarized ? 1 : 4;
  double q_raw = 0.0, dq_du = 0.0, dq_ds = 0.0;
  for (int k = 0; k < planes; ++k) {
    double qk = 0.0, dqk_u = 0.0;
    for (int i = 0; i < 5; ++i) {
      const double c = kQ[k][i];
      qk += c * up[i];
      if (i > 0) dqk_u += c * static_cast<double>(i) * up[i - 1];
    }
    q_raw += sp[k] * qk;
    dq_du += sp[k] * dqk_u;
    if (k > 0) dq_ds += static_cast<double>(k) * sp[k - 1] * qk;
  }
  const double qc = fmin(fmax(q_raw, -20.0), 20.0);
  const double in_q = (q_raw > -20.0 && q_raw < 20.0) ? 1.0 : 0.0;
  const double exp_q = exp(qc);
  const double dq_drs = in_q * dq_du * du_drs;
  const double dq_dz = in_q * dq_ds * dsz_dz;

  const double amp_base = ec0 * exp_q;
  const double amp = omf * amp_base;
  const double damp_drs = omf * (dec0_drs * exp_q + amp_base * dq_drs);
  const double damp_dz = -dfz_dz * amp_base + amp * dq_dz;

  double p_val = 0.0, dp_du = 0.0, dp_dv = 0.0, dp_ds = 0.0;
  for (int k = 0; k < planes; ++k) {
    double pk = 0.0, dpk_u = 0.0, dpk_v = 0.0;
    for (int i = 0; i < 5; ++i) {
      for (int j = 0; j < 5; ++j) {
        const double c = kL[k][i][j];
        pk += c * up[i] * vp[j];
        if (i > 0) dpk_u += c * static_cast<double>(i) * up[i - 1] * vp[j];
        if (j > 0) dpk_v += c * static_cast<double>(j) * up[i] * vp[j - 1];
      }
    }
    p_val += sp[k] * pk;
    dp_du += sp[k] * dpk_u;
    dp_dv += sp[k] * dpk_v;
    if (k > 0) dp_ds += static_cast<double>(k) * sp[k - 1] * pk;
  }

  const double s_lo = kSloU[0] + kSloU[1] * u + kSloU[2] * up[2] + kSloSz * sz;
  const double s_hi = kShiU[0] + kShiU[1] * u + kShiU[2] * up[2] + kShiSz * sz;
  const double dslo_du = kSloU[1] + 2.0 * kSloU[2] * u;
  const double dshi_du = kShiU[1] + 2.0 * kShiU[2] * u;

  const double y_safe = (y > 1e-30) ? y : 1e-30;
  const double lny = log(y_safe);
  const double dlny_drs = (y > 1e-30) ? (dy_drs / y) : 0.0;
  const double slope = s_lo * (1.0 - v) + s_hi * v;
  const double dslope_drs = (dslo_du * (1.0 - v) + dshi_du * v) * du_drs + (s_hi - s_lo) * dv_drs;
  const double dslope_dz = (kSloSz * (1.0 - v) + kShiSz * v) * dsz_dz;

  const double L = slope * lny + p_val;
  const double dL_drs = dslope_drs * lny + slope * dlny_drs + dp_du * du_drs + dp_dv * dv_drs;
  const double dL_dz = dslope_dz * lny + dp_ds * dsz_dz;

  double g = 0.0, dg_dL = 0.0;
  if (L >= 60.0) {
    g = 1.0;
  } else if (L > -60.0) {
    if (L >= 0.0) {
      g = 1.0 / (1.0 + exp(-L));
    } else {
      const double eL = exp(L);
      g = eL / (1.0 + eL);
    }
    dg_dL = g * (1.0 - g);
  }
  ec = amp * g;
  dec_drs = damp_drs * g + amp * dg_dL * dL_drs;
  dec_dz = damp_dz * g + amp * dg_dL * dL_dz;
}

// TenXC v8: UEG difference of strictly-concave Log-RPA opposite-spin correlation:
//   e_c^{log_diff}(rs, zeta; omega_lo, omega_hi, beta) = e_c^{Log-OS}(omega_hi, beta) - e_c^{Log-OS}(omega_lo, beta).
// Strictly negative for omega_hi > omega_lo, |zeta| < 1, beta > 0; exact 0 at |zeta| = 1 or omega_hi <= omega_lo.
template <bool Unpolarized = false>
LDFT_HD inline void ueg_mr_os_log_diff(double rs, double z, double omega_lo, double omega_hi, double beta, double& ec,
                                       double& dec_drs, double& dec_dz) {
  ec = dec_drs = dec_dz = 0.0;
  if (omega_hi <= omega_lo || omega_hi <= 0.0 || beta <= 0.0 || fabs(z) >= 1.0) return;
  // Both cutoffs have the same z=0, omega->inf anchor:
  // 0.5 * e_c^RPA(0.5 * beta * rs, 0).
  const double rs_s = beta * rs;
  const double rs_c = (rs_s > 1e-12) ? rs_s : 1e-12;
  const double drs_c = (rs_s > 1e-12) ? beta : 0.0;
  double e_half = 0.0, de_half = 0.0;
  pw92_g(0.5 * rs_c, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, e_half, de_half);
  const double ec0 = 0.5 * e_half;
  const double dec0_drs = 0.25 * de_half * drs_c;
  double e_hi = 0.0, drs_hi = 0.0, dz_hi = 0.0;
  double e_lo = 0.0, drs_lo = 0.0, dz_lo = 0.0;
  ueg_os_log_single<Unpolarized>(rs_c, drs_c, z, omega_hi / beta, ec0, dec0_drs, e_hi, drs_hi, dz_hi);
  if (omega_lo > 0.0)
    ueg_os_log_single<Unpolarized>(rs_c, drs_c, z, omega_lo / beta, ec0, dec0_drs, e_lo, drs_lo, dz_lo);
  ec = e_hi - e_lo;
  dec_drs = drs_hi - drs_lo;
  dec_dz = dz_hi - dz_lo;
}

// Six cardinal quintic B-splines on a single unit interval. The derivative
// is the first difference of the quartic basis (C. de Boor, JAT 6, 50 (1972)).
LDFT_HD inline int v9_spline_basis(double x, int n, double* b, double* db) {
  const int cell = x < n ? static_cast<int>(x) : n - 1;
  const double t = x - cell;
  b[0] = 1.0;
  #pragma unroll
  for (int d = 1; d <= 5; ++d) {
    if (d == 5) {
      db[0] = -b[0];
      #pragma unroll
      for (int j = 1; j < 5; ++j) db[j] = b[j - 1] - b[j];
      db[5] = b[4];
    }
    b[d] = t * b[d - 1] / d;
    #pragma unroll
    for (int j = d - 1; j > 0; --j) {
      b[j] = ((d - j + t) * b[j - 1] + (j + 1 - t) * b[j]) / d;
    }
    b[0] *= (1.0 - t) / d;
  }
  return cell;
}

// Per electron, per unit mr_eta: int [s^2 x^4/(1+s*x)^3]_lo^hi, s=0.425,
// x=2*v*sqrt(Pi_a Pi_b) (v*Pi_total in RKS). See tools/v9_ueg.py for the
// Lindhard quadrature and normalization. Interpolate the *difference*, with
// the minority factor h=1-z^2 outside; h dw/dz = -z w/3 is nonsingular.
// The compact coordinates cover all densities; no clipped fit boundaries.
LDFT_HD inline void ueg_v9_increment(double rs, double z, double& e, double& drs, double& dz) {
  e = drs = dz = 0.0;
  if (fabs(z) >= 1.0) return;
  const double a = sqrt(0.5 * rs);
  const double r = a / (1.0 + a);
  double br[6], db_r[6];
  const int ir = v9_spline_basis(r * kV9Nr, kV9Nr, br, db_r);
  const double h = (1.0 - z) * (1.0 + z);
  if (z == 0.0) {
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      const double c = kV9Ueg[0][ir + j];
      e += c * br[j];
      drs += c * db_r[j];
    }
  } else {
    const double w = sqrt(cbrt(h));
    double bw[6], db_w[6];
    const int iw = v9_spline_basis(w * kV9Nw, kV9Nw, bw, db_w);
    double dw = 0.0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
      double f = 0.0, df = 0.0;
      #pragma unroll
      for (int j = 0; j < 6; ++j) {
        const double c = kV9Ueg[1 + iw + i][ir + j];
        f += c * br[j];
        df += c * db_r[j];
      }
      e += bw[i] * f;
      drs += bw[i] * df;
      dw += db_w[i] * f;
    }
    dz = -z * (2.0 * e + (w * kV9Nw / 3.0) * dw);
    e *= h;
  }
  drs *= h * kV9Nr * r * (1.0 - r) / (2.0 * rs);
}

// Retain v8's floor on its *base* complement. Applying it to the sum would
// silently discard some of the signed v9 subtraction and move a kink with eta.
// In the UEG, e_c^r2SCAN/n = eps_PW92, hence the change is -coupling * delta.
LDFT_HD inline void v9_rematch(double rs, double z, double coupling, double pw, double dpw_dr, double dpw_dz,
                               double& eta, double& deta_dr, double& deta_dz) {
  double delta, dr, dz;
  ueg_v9_increment(rs, z, delta, dr, dz);
  const double ratio = delta / pw;
  eta -= coupling * ratio;
  deta_dr -= (coupling / pw) * (dr - ratio * dpw_dr);
  deta_dz -= (coupling / pw) * (dz - ratio * dpw_dz);
}

// Unpolarized TenXC v7/v7.1/v7.2/v8 short-range meta-GGA r2SCAN correlation with exact analytical derivatives:
//   e_c^{SR-v7}(rho, sigma, tau; omega_lo, omega_hi, c_mr_os) = e_c^{r2SCAN}(rho, sigma, tau) * eta(rs; ...)
// Mode dispatch (mr_mode_xc):
//   - mr_mode_xc == kV72MrLegacy (0): zero-ABI-change sign convention on omega_hi:
//       * omega_hi > 0.0: v7-diff (eta = 1 - g_LR - c_mr_os * ec_mr_os_mp2_diff(omega_lo, omega_hi, kV7DiffSigma2) / ec_PW92)
//       * omega_hi < 0.0: MR-OS-Ring (oh = -omega_hi, alpha = c_mr_os; eta = 1 - g_LR - ec_mr_os_ring(alpha, ol, oh) / ec_PW92)
//       * omega_hi == 0.0: pure LR-only (eta = 1 - g_LR).
//   - mr_mode_xc == kV72MrRingDiff (3): v7.2 Design B ring_diff
//       (oh = |omega_hi|; eta = 1 - g_LR - c_mr_os * ec_mr_os_ring_diff(ol, oh) / ec_PW92).
//   - mr_mode_xc == kV72MrLogRpa (4): v8 strictly-concave Log-RPA OS-MR with screening mr_beta > 0
//       (oh = |omega_hi|; eta = 1 - g_LR - c_mr_os * ec_mr_os_log_diff(ol, oh, mr_beta) / ec_PW92).
//   - kV9MrLogRpa (5): v8 plus the rematched quartic term, at the locked v9 cutoffs.
LDFT_HD inline void xcg_sr_r2scan_c_v7(double rho, double sigma, double tau, double omega_lo, double omega_hi,
                                       double c_mr_os, double& e, double& d_rho, double& d_sigma, double& d_tau,
                                       int mr_mode_xc = kV72MrLegacy, double mr_beta = 1.0, double mr_eta = 0.0,
                                       bool continue_alpha = false, bool rematch_bulk = false) {
  e = d_rho = d_sigma = d_tau = 0.0;
  if (rho <= 1e-20) return;
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kKfC = 3.0936677262801359310;
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double smin = 4.0e-40 * kF * kF * rho * rho;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * rho);
  const double tau_eff = (!continue_alpha && tau < tau_w) ? tau_w : tau;

  double ec = 0.0, dr = 0.0, ds = 0.0, dt = 0.0;
  xcg_r2scan_c_u(rho, sig_eff, tau_eff, ec, dr, ds, dt);
  r2scan_clipped_derivatives(rho, sigma, sig_eff, tau, tau_w, dr, ds, dt, continue_alpha);
  const bool is_ring_diff = (mr_mode_xc == kV72MrRingDiff);
  const bool is_log_rpa = (mr_mode_xc == kV72MrLogRpa || mr_mode_xc == kV9MrLogRpa);
  const bool is_ring = (!is_ring_diff && !is_log_rpa) && (omega_hi < 0.0);
  const double oh_eff = (is_ring || is_ring_diff || is_log_rpa) ? fabs(omega_hi) : omega_hi;
  const bool has_mr = is_log_rpa ? (c_mr_os != 0.0 && oh_eff > omega_lo && mr_beta > 0.0)
                                 : (is_ring ? (c_mr_os > 0.0 && oh_eff > omega_lo) : (c_mr_os != 0.0 && oh_eff > omega_lo));
  if (omega_lo <= 0.0 && !has_mr) {
    e = ec;
    d_rho = dr;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / rho13;
  const double drs_drho = -rs / (3.0 * rho);
  double g_lr = 0.0, dg_drs = 0.0;
  if (omega_lo > 0.0) ueg_lr_exact_unpol(rs, omega_lo, g_lr, dg_drs);

  double eta_raw = 1.0 - g_lr;
  double deta_drs = -dg_drs;
  double delta = 0., ddelta = 0.;
  if (has_mr) {
    double ec_mr = 0.0, dmr_drs = 0.0, dmr_dz = 0.0;
    const double mr_scale = is_ring ? 1.0 : c_mr_os;
    if (is_log_rpa) {
      ueg_mr_os_log_diff<true>(rs, 0.0, omega_lo, oh_eff, mr_beta, ec_mr, dmr_drs, dmr_dz);
    } else if (is_ring_diff) {
      ueg_mr_os_ring_diff(rs, 0.0, omega_lo, oh_eff, ec_mr, dmr_drs, dmr_dz);
    } else if (is_ring) {
      ueg_mr_os_ring(rs, 0.0, c_mr_os, omega_lo, oh_eff, ec_mr, dmr_drs, dmr_dz);
    } else {
      ueg_mr_os_mp2_diff(rs, 0.0, omega_lo, oh_eff, kV7DiffSigma2, ec_mr, dmr_drs, dmr_dz);
    }
    double ec_pw = 0.0, dec_pw = 0.0;
    pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0, ec_pw, dec_pw);
    if (fabs(ec_pw) > 1e-25) {
      const double ratio = ec_mr / ec_pw;
      const double dratio_drs = (dmr_drs * ec_pw - ec_mr * dec_pw) / (ec_pw * ec_pw);
      eta_raw -= mr_scale * ratio;
      deta_drs -= mr_scale * dratio_drs;
      if (rematch_bulk) {
        // This is a signed counterterm to (LR+MR), not a standalone
        // correlation energy. Retaining its analytic continuation through
        // eta=0 removes the inherited non-gas potential jump. MR cancels
        // from the Pauli-gated residual at every positive density.
        double lr, dlr, unused;
        ueg_mr_os_log_diff<true>(rs, 0., 0., omega_lo, 2., lr, dlr, unused);
        delta = ec_pw * g_lr - 2. * lr;
        ddelta = dec_pw * g_lr + ec_pw * dg_drs - 2. * dlr;
      } else if (eta_raw <= 0.0) {
        eta_raw = deta_drs = 0.0;
      }
      if (mr_mode_xc == kV9MrLogRpa) {
        double dz = 0.0;
        v9_rematch(rs, 0.0, mr_eta * mr_scale, ec_pw, dec_pw, 0.0, eta_raw, deta_drs, dz);
      }
    }
  }

  const double eta = eta_raw;
  const double deta_drho = deta_drs * drs_drho;

  e = ec * eta;
  d_rho = dr * eta + ec * deta_drho;
  d_sigma = ds * eta;
  d_tau = dt * eta;
  if (rematch_bulk)
    bulk_lr_rematch(rho, sigma, tau, kF, rs, delta, ddelta, e, d_rho, d_sigma, d_tau);
}

// Spin-polarized TenXC v7/v7.1/v7.2/v8 short-range meta-GGA r2SCAN correlation with exact analytical derivatives.
// Same mode and complement conventions as the restricted kernel above.
// Exact 1-electron self-correlation freedom (ec == 0 for |zeta|=1, tau == tau_W); matches RKS identically at ra == rb.
LDFT_HD inline void xcg_sr_r2scan_c_v7_uks(double ra, double rb, double sigma, double tau, double omega_lo,
                                           double omega_hi, double c_mr_os, double& e, double& d_ra, double& d_rb,
                                           double& d_sigma, double& d_tau, int mr_mode_xc = kV72MrLegacy,
                                           double mr_beta = 1.0, double mr_eta = 0.0) {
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
  const bool is_ring_diff = (mr_mode_xc == kV72MrRingDiff);
  const bool is_log_rpa = (mr_mode_xc == kV72MrLogRpa || mr_mode_xc == kV9MrLogRpa);
  const bool is_ring = (!is_ring_diff && !is_log_rpa) && (omega_hi < 0.0);
  const double oh_eff = (is_ring || is_ring_diff || is_log_rpa) ? fabs(omega_hi) : omega_hi;
  const bool has_mr = is_log_rpa ? (c_mr_os != 0.0 && oh_eff > omega_lo && mr_beta > 0.0)
                                 : (is_ring ? (c_mr_os > 0.0 && oh_eff > omega_lo) : (c_mr_os != 0.0 && oh_eff > omega_lo));
  if (omega_lo <= 0.0 && !has_mr) {
    e = ec;
    d_ra = da_c;
    d_rb = db_c;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / n13;
  const double drs_dn = -rs / (3.0 * n);
  double g_lr = 0.0, dg_drs = 0.0, dg_dz = 0.0;
  if (omega_lo > 0.0) ueg_lr_exact_spin(rs, z, omega_lo, g_lr, dg_drs, dg_dz);

  double eta_raw = 1.0 - g_lr;
  double deta_drs = -dg_drs;
  double deta_dz = -dg_dz;
  if (has_mr) {
    double ec_mr = 0.0, dmr_drs = 0.0, dmr_dz = 0.0;
    const double mr_scale = is_ring ? 1.0 : c_mr_os;
    if (is_log_rpa) {
      ueg_mr_os_log_diff(rs, z, omega_lo, oh_eff, mr_beta, ec_mr, dmr_drs, dmr_dz);
    } else if (is_ring_diff) {
      ueg_mr_os_ring_diff(rs, z, omega_lo, oh_eff, ec_mr, dmr_drs, dmr_dz);
    } else if (is_ring) {
      ueg_mr_os_ring(rs, z, c_mr_os, omega_lo, oh_eff, ec_mr, dmr_drs, dmr_dz);
    } else {
      ueg_mr_os_mp2_diff(rs, z, omega_lo, oh_eff, kV7DiffSigma2, ec_mr, dmr_drs, dmr_dz);
    }
    double ec_pw = 0.0, dpw_drs = 0.0, dpw_dz = 0.0;
    pw92_spin(rs, z, false, ec_pw, dpw_drs, dpw_dz);
    if (fabs(ec_pw) > 1e-25) {
      const double ratio = ec_mr / ec_pw;
      const double inv_pw2 = 1.0 / (ec_pw * ec_pw);
      const double dratio_drs = (dmr_drs * ec_pw - ec_mr * dpw_drs) * inv_pw2;
      const double dratio_dz = (dmr_dz * ec_pw - ec_mr * dpw_dz) * inv_pw2;
      eta_raw -= mr_scale * ratio;
      deta_drs -= mr_scale * dratio_drs;
      deta_dz -= mr_scale * dratio_dz;
      if (eta_raw <= 0.0) eta_raw = deta_drs = deta_dz = 0.0;
      if (mr_mode_xc == kV9MrLogRpa && ra > 0.0 && rb > 0.0) {
        v9_rematch(rs, z, mr_eta * mr_scale, ec_pw, dpw_drs, dpw_dz, eta_raw, deta_drs, deta_dz);
      }
    }
  }

  const double eta = eta_raw;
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
