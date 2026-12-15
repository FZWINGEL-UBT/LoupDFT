// Layer 5 (derived): Native GPU Periodic Plane-Wave TenXC v7.1 ("Unified Loup-Parquet Fusion")
// Bloch-ISDF + G-Space Dielectric Screening, Static SEX W_0, LR-ph-Dyson (Full-PGG / PGG+UEG / Iso-PGG),
// and Optional Zero-sigma^2 Periodic MR-OS-Ring Engine.
//
// Physics:
//   1. Exact 3D UEG calibration fits (px_ueg.py / px_ueg_params.json):
//        - g_LR(rs, zeta; omega_lo)             (RMSE 0.025 mHa/el, analytic dg/drs, dg/dz)
//        - f_xc_lr_ueg(rs, zeta; omega_lo)      (RMSE 0.019 mHa/el, charge-channel LR-ph kernel)
//        - ec_mr_os_ring(rs, zeta; alpha, lo,hi)(RMSE 0.036 mHa/el, analytic dec/drs, dec/dz)
//        - eta_v7(rs, zeta) = (1 - g_LR) [- ec_mr_os_ring / ec_PW92] (strictly > 0)
//   2. Static Screened Exchange W_0 = W_LR(q; 0) built once from r2SCAN orbitals in Bloch-ISDF
//      with coupled (G=0, G!=0) metallic intraband + insulator Lebedev optical dielectric screening.
//   3. Pure LR-only LR-ph-Dyson (Full-PGG default at omega_lo=0.45, plus exact-FFT PGG+UEG(c_s=1.0),
//      Iso-PGG, and dRPA controls) with neutral-X(iw) rALDA floor max(x, 0) in BOTH nspin=1 AND nspin=2,
//      q=0 G=0 projection P_perp eliminating ISDF G=0 leakage on large slabs/spinels, and exact
//      13-direction Lebedev q -> 0 optical head & wings preserving 1-e zero & nspin=1==nspin=2 parity.
//   4. Optional Periodic MR-OS-Ring (mr_mode = 1):
//        E_c^{dRPA}(alpha * v_mr, Pi_a + Pi_b) - E_c^{dRPA}(alpha * v_mr, Pi_a) - E_c^{dRPA}(alpha * v_mr, Pi_b)
//      strictly O(N_k N_mu^3), zero sigma^2, exact 0 for 1-e, exact RKS == UKS.
//
// References:
//   - Hu, Lin & Yang, J. Chem. Theory Comput. 13, 5420 (2017) (Bloch-ISDF normal equations)
//   - Dong, Hu & Lin, J. Chem. Theory Comput. 14, 1311 (2018) (periodic weighted K-means CVT)
//   - Yeh & Morales, J. Chem. Theory Comput. 19, 6197 (2023) (Bloch-ISDF + 3D k-FFT convolution)
//   - Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel)
//   - Olsen & Thygesen, Phys. Rev. B 86, 081103(R) (2012); PRB 88, 115131 (2013) (rALDA)
//   - Gajdos et al., Phys. Rev. B 73, 045112 (2006); Harl & Kresse, PRB 81, 115126 (2010) (q->0 RPA)
//   - Perdew & Wang, Phys. Rev. B 45, 13244 (1992) (PW92 UEG correlation)
//   - Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020) (r2SCAN meta-GGA)
#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "core/gpu_api.hpp"
#include "core/mat3.hpp"
#include "core/types.hpp"
#include "crystal/symmetry.hpp"
#include "operators/xc_sr.hpp"

namespace ldft {
class System;
class PwBasis;
class WaveFft;

namespace v7_ueg {

// Exact 3D UEG long-range correlation fraction g_LR(rs, zeta=0; mu) in [0, 1] + dg/drs
// (px_ueg_params.json "g_lr_exact", RMSE 0.025 mHa/el).
LDFT_HD inline void g_lr_exact_unpol(double rs, double mu, double& g, double& dg_drs) {
  if (mu <= 0.0) {
    g = 0.0;
    dg_drs = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;
  static constexpr double kC0[4][4] = {
      {+6.227907977955804, -31.402916429985066, +82.82369983986194, -118.44570357269906},
      {-12.520264994178525, +104.52356123312916, -278.5465755554676, +422.05271059432823},
      {+12.569642784129828, -155.8763342834244, +372.9016043110187, -531.6777655518558},
      {-6.0718126783395325, +89.38502102330922, -193.97832188001144, +238.17450273184426},
  };
  const double rs_safe = fmax(rs, 1.0e-12);
  const double sq = sqrt(rs_safe);
  const double inv1sq = 1.0 / (1.0 + sq);
  const double u = sq * inv1sq;
  const double du_drs = (rs > 1.0e-12) ? (0.5 * inv1sq * inv1sq / sq) : 0.0;

  const double y = kAlpha * rs_safe * mu;
  const double inv1y = 1.0 / (1.0 + y);
  const double v = y * inv1y;
  const double dv_drs = (rs > 1.0e-12) ? ((kAlpha * mu) * inv1y * inv1y) : 0.0;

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
  const double y_log = fmax(y, 1.0e-30);
  const double L = 2.0 * log(y_log) + P;
  const double Lc = fmin(fmax(L, -60.0), 60.0);
  const double sig = 1.0 / (1.0 + exp(-Lc));
  g = sig;
  if (L <= -60.0 || L >= 60.0) {
    dg_drs = 0.0;
  } else {
    const double dL_drs = ((y > 1.0e-30 && rs > 1.0e-12) ? (2.0 / rs_safe) : 0.0) + dP_du * du_drs + dP_dv * dv_drs;
    dg_drs = sig * (1.0 - sig) * dL_drs;
  }
}

// Spin-polarized 3D UEG g_LR(rs, zeta; mu) + analytical dg/drs, dg/dz (matches px_ueg.g_lr_drpa(exact_fit=True)).
LDFT_HD inline void g_lr_exact_spin(double rs, double z, double mu, double& g, double& dg_drs, double& dg_dz) {
  if (mu <= 0.0) {
    g = dg_drs = dg_dz = 0.0;
    return;
  }
  constexpr double kAlpha = 0.52106176119784808;
  constexpr double kFden = 0.5198420997897463295;
  constexpr double k2m43 = 0.3968502629920498687;
  static constexpr double kCMid[4] = {
      -0.09957835911800873,
      +0.19801794990710544,
      +0.5119612829457673,
      -0.7339538758277955,
  };
  const double rs_safe = fmax(rs, 1.0e-12);
  const double zc = fmin(fmax(z, -1.0 + 1.0e-15), 1.0 - 1.0e-15);
  double g0 = 0.0, dg0 = 0.0, g1 = 0.0, dg1_s = 0.0;
  g_lr_exact_unpol(rs_safe, mu, g0, dg0);
  g_lr_exact_unpol(k2m43 * rs_safe, 2.0 * mu, g1, dg1_s);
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
  const double du_drs = (rs > 1.0e-12) ? (0.5 * inv1sq * inv1sq / sq) : 0.0;
  const double y = kAlpha * rs_safe * mu;
  const double inv1y = 1.0 / (1.0 + y);
  const double v = y * inv1y;
  const double dv_drs = (rs > 1.0e-12) ? ((kAlpha * mu) * inv1y * inv1y) : 0.0;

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

// Calibrated 3D UEG local charge-channel kernel f_xc_plus(rs, zeta; omega_lo) < 0 (Ha * Bohr^3)
// (px_ueg_params.json "f_xc_lr_ueg", v2_phi1_phi2_fz, RMSE 0.019 mHa/el).
LDFT_HD inline double f_xc_lr_ueg(double rs, double z, double omega_lo) {
  constexpr double kAlpha = 0.52106176119784808;
  constexpr double kPiVal = 3.14159265358979323846;
  constexpr double kFden = 0.5198420997897463295;
  constexpr double kS1Den = 0.37003947505256343479;  // 1 - 2^(-2/3)
  constexpr double kS2Den = 0.20629947401590020810;  // 1 - 2^(-1/3)
  static constexpr double kC0[4][4] = {
      {+0.3908760668904397, +33.95501268597723, +47.77219547209407, +19.409618526520585},
      {-11.677253042763375, -156.1727945550827, -226.5560632986242, +58.32838858137611},
      {+38.87151874666679, +265.22706575626853, +189.17976561428267, -123.15284222277432},
      {-36.67376759921674, -125.57515015844312, -16.254727872128317, +43.17223073516454},
  };
  static constexpr double kC1[3][3] = {
      {-5.484495777844487, +25.47022374594262, -6.173614259438999},
      {+10.753249265123099, -83.92167277009942, +46.33044338626023},
      {-7.947710615179151, +67.0120939322431, -47.39944166099874},
  };
  static constexpr double kC2[3][3] = {
      {+8.062709032275398, -42.63805705591163, +9.32421392065258},
      {-15.058250004086046, +135.38731572744382, -73.70551433663869},
      {+10.126659689685043, -105.14130026271748, +75.13978771290724},
  };
  static constexpr double kC3[2][2] = {
      {-1.4768868614321358, +6.062772391449654},
      {+0.3891117769079412, -5.191760141285565},
  };

  const double rs_a = fmax(rs, 1.0e-8);
  const double z_a = fmin(fmax(z, -1.0 + 1.0e-15), 1.0 - 1.0e-15);
  const double om_a = fmax(omega_lo, 1.0e-6);

  const double sq = sqrt(rs_a);
  const double u = sq / (1.0 + sq);
  const double y = kAlpha * rs_a * om_a;
  const double v = y / (1.0 + y);

  const double op = 1.0 + z_a;
  const double omz = 1.0 - z_a;
  const double op13 = cbrt(op);
  const double om13 = cbrt(omz);
  const double phi1 = 0.5 * (op13 + om13);
  const double phi2 = 0.5 * (op13 * op13 + om13 * om13);
  const double s1 = (1.0 - phi1) / kS1Den;
  const double s2 = (1.0 - phi2) / kS2Den;
  const double fz = (op * op13 + omz * om13 - 2.0) / kFden;

  const double kF = 1.0 / (kAlpha * rs_a);
  const double S = (1.0 / (om_a * om_a)) / (phi1 * phi1) + (kPiVal / (kF * kF)) / phi1;

  const double up[4] = {1.0, u, u * u, u * u * u};
  const double vp[4] = {1.0, v, v * v, v * v * v};
  double p0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) p0 += kC0[i][j] * up[i] * vp[j];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      p1 += kC1[i][j] * up[i] * vp[j];
      p2 += kC2[i][j] * up[i] * vp[j];
    }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) p3 += kC3[i][j] * up[i] * vp[j];

  const double expo = fmin(fmax(p0 + s1 * p1 + s2 * p2 + fz * p3, -40.0), 40.0);
  return -S * exp(expo);
}

// Exact 3D UEG MR-OS-Ring correlation energy per electron (<= 0, Ha/el) + analytical (dec_drs, dec_dz)
// (px_ueg_params.json "ec_mr_os_ring", RMSE 0.036 mHa/el across rs in [0.1, 30], zeta in [0, 1]).
LDFT_HD inline void ec_mr_os_ring(double rs, double z, double alpha, double omega_lo, double omega_hi,
                                  double& ec, double& dec_drs, double& dec_dz) {
  ec = dec_drs = dec_dz = 0.0;
  if (alpha <= 0.0 || omega_hi <= omega_lo || omega_lo <= 0.0) return;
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

  const double rs_safe = fmax(rs, 1.0e-12);
  const double ol = fmax(omega_lo, 1.0e-6);
  const double oh = fmax(omega_hi, 1.0e-6);
  const double y_lo = kAlpha * rs_safe * ol;
  const double y_hi = kAlpha * rs_safe * oh;
  const double r = fmin(fmax(y_lo / fmax(y_hi, 1.0e-30), 1.0e-6), 1.0);
  const double omr2 = fmax(0.0, 1.0 - r * r);
  const double nlogr = fmax(0.0, -log(r));
  const double r_fac = omr2 * nlogr;
  if (r_fac <= 0.0) return;

  const double inv1_lo = 1.0 / (1.0 + y_lo);
  const double inv1_lo2 = 1.0 / (1.0 + y_lo * y_lo);
  const double inv1_hi = 1.0 / (1.0 + y_hi);
  const double u_lo = y_lo * inv1_lo;
  const double u_hi = y_hi * inv1_hi;
  const double dulo_drs = (rs > 1.0e-12) ? (kAlpha * ol * inv1_lo * inv1_lo) : 0.0;
  const double duhi_drs = (rs > 1.0e-12) ? (kAlpha * oh * inv1_hi * inv1_hi) : 0.0;

  const double ars = alpha * rs_safe;
  const double inv1_ars = 1.0 / (1.0 + ars);
  const double t_s = ars * inv1_ars;
  const double dts_drs = (rs > 1.0e-12) ? (alpha * inv1_ars * inv1_ars) : 0.0;

  const double b_den = inv1_lo * inv1_lo * inv1_lo2;
  const double base = -omz2 * (alpha * alpha) * r_fac * b_den;
  const double dbase_drs =
      (rs > 1.0e-12) ? (base * (-kAlpha * ol) * (2.0 * inv1_lo + 2.0 * y_lo * inv1_lo2)) : 0.0;
  const double dbase_dz = (2.0 * zc) * (alpha * alpha) * r_fac * b_den;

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

// Unpolarized Periodic TenXC v7.1 SR-r2SCAN correlation (mr_mode == 0: pure LR-only eta = 1 - g_LR;
// mr_mode == 1: MR-OS-Ring eta = 1 - g_LR - ec_mr_os_ring / ec_PW92) with exact analytical derivatives.
LDFT_HD inline void sr_r2scan_c_v7_unpol(double rho, double sigma, double tau, double omega_lo,
                                         int mr_mode, double omega_hi, double alpha_mr,
                                         double& e, double& d_rho, double& d_sigma, double& d_tau) {
  e = d_rho = d_sigma = d_tau = 0.0;
  if (rho <= 1.0e-20) return;
  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kKfC = 3.0936677262801359310;
  const double rho13 = cbrt(rho);
  const double kF = kKfC * rho13;
  const double smin = 4.0e-40 * kF * kF * rho * rho;
  const double sig_eff = (sigma < smin) ? smin : sigma;
  const double tau_w = sig_eff / (8.0 * rho);
  const double tau_eff = (tau < tau_w) ? tau_w : tau;

  double ec = 0.0, dr = 0.0, ds = 0.0, dt = 0.0;
  ldft::xcg_r2scan_c_u(rho, sig_eff, tau_eff, ec, dr, ds, dt);
  gto::r2scan_clipped_derivatives(rho, sigma, sig_eff, tau, tau_w, dr, ds, dt);
  if (omega_lo <= 0.0 && mr_mode == 0) {
    e = ec;
    d_rho = dr;
    d_sigma = ds;
    d_tau = dt;
    return;
  }

  const double rs = kRsC / rho13;
  const double drs_drho = -rs / (3.0 * rho);
  double g_lr = 0.0, dg_drs = 0.0;
  if (omega_lo > 0.0) g_lr_exact_unpol(rs, omega_lo, g_lr, dg_drs);

  double eta_raw = 1.0 - g_lr;
  double deta_drs = -dg_drs;
  if (mr_mode == 1 && alpha_mr > 0.0 && omega_hi > omega_lo) {
    double ec_mrr = 0.0, dmrr_drs = 0.0, dmrr_dz = 0.0;
    ec_mr_os_ring(rs, 0.0, alpha_mr, omega_lo, omega_hi, ec_mrr, dmrr_drs, dmrr_dz);
    double ec_pw = 0.0, dec_pw = 0.0;
    gto::pw92_g(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, 1.0, ec_pw, dec_pw);
    if (fabs(ec_pw) > 1.0e-25) {
      const double ratio = ec_mrr / ec_pw;
      const double dratio_drs = (dmrr_drs * ec_pw - ec_mrr * dec_pw) / (ec_pw * ec_pw);
      eta_raw -= ratio;
      deta_drs -= dratio_drs;
    }
  }

  const double eta = (eta_raw > 0.0) ? eta_raw : 0.0;
  const double deta_drho = (eta_raw > 0.0) ? (deta_drs * drs_drho) : 0.0;

  e = ec * eta;
  d_rho = dr * eta + ec * deta_drho;
  d_sigma = ds * eta;
  d_tau = dt * eta;
}

// Spin-polarized Periodic TenXC v7.1 SR-r2SCAN correlation with exact analytical derivatives.
LDFT_HD inline void sr_r2scan_c_v7_uks(double ra, double rb, double sigma, double tau, double omega_lo,
                                       int mr_mode, double omega_hi, double alpha_mr,
                                       double& e, double& d_ra, double& d_rb, double& d_sigma, double& d_tau) {
  e = d_ra = d_rb = d_sigma = d_tau = 0.0;
  const double rt = ra + rb;
  if (rt <= 1.0e-20) return;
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
  ldft::xcg_r2scan_c(n, z, sig_eff, tau_eff, ec, dn, dz, ds, dt);
  gto::r2scan_clipped_derivatives(n, sigma, sig_eff, tau, tau_w, dn, ds, dt);
  const double da_c = dn + (1.0 - z) * (dz / n);
  const double db_c = dn - (1.0 + z) * (dz / n);
  if (omega_lo <= 0.0 && mr_mode == 0) {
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
  if (omega_lo > 0.0) g_lr_exact_spin(rs, z, omega_lo, g_lr, dg_drs, dg_dz);

  double eta_raw = 1.0 - g_lr;
  double deta_drs = -dg_drs;
  double deta_dz = -dg_dz;
  if (mr_mode == 1 && alpha_mr > 0.0 && omega_hi > omega_lo) {
    double ec_mrr = 0.0, dmrr_drs = 0.0, dmrr_dz = 0.0;
    ec_mr_os_ring(rs, z, alpha_mr, omega_lo, omega_hi, ec_mrr, dmrr_drs, dmrr_dz);
    double ec_pw = 0.0, dpw_drs = 0.0, dpw_dz = 0.0;
    gto::pw92_spin(rs, z, false, ec_pw, dpw_drs, dpw_dz);
    if (fabs(ec_pw) > 1.0e-25) {
      const double ratio = ec_mrr / ec_pw;
      const double inv_pw2 = 1.0 / (ec_pw * ec_pw);
      const double dratio_drs = (dmrr_drs * ec_pw - ec_mrr * dpw_drs) * inv_pw2;
      const double dratio_dz = (dmrr_dz * ec_pw - ec_mrr * dpw_dz) * inv_pw2;
      eta_raw -= ratio;
      deta_drs -= dratio_drs;
      deta_dz -= dratio_dz;
    }
  }

  const double eta = (eta_raw > 0.0) ? eta_raw : 0.0;
  const double deta_dn = (eta_raw > 0.0) ? (deta_drs * drs_dn) : 0.0;
  const double deta_dz_eff = (eta_raw > 0.0) ? deta_dz : 0.0;
  const double deta_da = deta_dn + (1.0 - z) * (deta_dz_eff / n);
  const double deta_db = deta_dn - (1.0 + z) * (deta_dz_eff / n);

  e = ec * eta;
  d_ra = da_c * eta + ec * deta_da;
  d_rb = db_c * eta + ec * deta_db;
  d_sigma = ds * eta;
  d_tau = dt * eta;
}

}  // namespace v7_ueg

// Compact host-side Bloch-ISDF basis built ONCE from converged parent orbitals on the fine FFT grid.
// Holds small O(N_k N_b N_mu) and O(N_mu N_g_lr) arrays so it survives across ArenaScopes cleanly.
struct PeriodicIsdfV7 {
  bool built = false;
  int nspin = 1;
  int nk = 1;
  int nb = 0;
  int nmu = 0;
  std::array<int, 3> dims{1, 1, 1};
  std::array<int, 3> mesh{1, 1, 1};
  double vol = 1.0;

  std::vector<int> idx_mu;            // [nmu] fine-grid linear indices
  std::vector<double> r_cart_mu;      // [nmu * 3] Cartesian coordinates (Bohr)
  std::vector<double> z0;             // [nmu] G = 0 Fourier component of real zeta_mu(r)
  std::vector<c64> phi_phase;         // [nk * nmu] exp(+i 2pi k_frac . r_frac_mu)
  std::vector<c64> u0_mu;             // [nspin * nk * nb * nmu] row-major [sp, k, b, mu]
  std::vector<c64> q_phase;           // [nk * nmu * nmu] col-major [q_idx][nu * nmu + mu] = exp(+i q.(r_mu - r_nu))

  // Compact half-spectrum Fourier table on the active G-union (covering LR + optional MR spheres):
  //   g_miller[3 * g + 0..2]: wrapped Miller indices in [-n/2, n/2)
  //   g_fft_idx[g]:           linear full-box index (for fast lookup)
  //   zeta_g[g + mu * ng_act]: col-major [ng_act x nmu] = (1/nfft) FFT[zeta_mu](G_g)
  int ng_act = 0;
  double pcut_cached = 0.0;
  std::vector<int> g_miller;          // [3 * ng_act]
  std::vector<int> g_fft_idx;         // [ng_act]
  std::vector<c64> zeta_g_act;        // [ng_act * nmu], col-major (ng_act fastest)
  // Fast lookup map from full-box linear index -> index in [0, ng_act), or -1
  std::vector<int> fft_to_act;        // [n1 * n2 * n3]

  // Optional prebuilt MR-OS-Ring Coulomb matrix V_mr_q[nk * nmu * nmu] streamed from extra
  // reciprocal shells (pcut_lr < |G| <= pcut_mr) so zeta_g_act stays compact at the LR cutoff.
  bool has_v_mr = false;
  double v_mr_omega_lo = 0.0;
  double v_mr_omega_hi = 0.0;
  std::vector<c64> V_mr_q;

  // k-mesh bookkeeping matching periodic_rpa_gspace / periodic_isdf_xring
  std::vector<std::array<int, 3>> kpos;  // [nk]
  std::vector<int> kslot;                // [nk] 3D code -> k_idx
  std::vector<int> neg_q;                // [nk] q_idx -> (-q)_idx

  // True when anchor points idx_mu are strictly closed under the crystal symmetry group
  // (star-symmetrized CVT), guaranteeing exact e_c(R q) == e_c(q) in Bloch-ISDF Full-PGG / MR-Ring.
  bool star_symmetrized = false;
  // True when anchor indices were explicitly pinned by the caller (smooth FP64 PES / FD trajectories).
  bool fixed_anchors = false;
};

// Runtime-verified crystal IBZ k-point and q-point symmetry orbits for periodic TenXC v7/v8.
// Supports both Level-1 (symmetry=False full-mesh callers, verified against real-space spin density,
// tau, and eigenvalues/occupations so AFM / charge-ordered / Jahn-Teller states never false-match)
// and Level-2 (native symmetry=True parent SCF callers with nk_ibz < nk_full and exact Bloch unfolding).
// Ref: Monkhorst & Pack, PRB 13, 5188 (1976); Gajdos et al., PRB 73, 045112 (2006).
struct PeriodicBzSymmetryV7 {
  bool active = false;
  bool level2 = false;
  std::array<int, 3> mesh = {1, 1, 1};
  int nk_full = 1;
  int nk_ibz = 1;

  // Verified grid+mesh+spin-density invariant operations (identity always at index 0)
  std::vector<SymOp> ops;
  std::vector<std::array<std::array<int, 3>, 3>> recip;  // R = W^-T
  std::vector<Mat3> rot_cart;                            // R_c = A^T W A^-T

  // Full-BZ k -> IBZ k mapping
  std::vector<int> k_full_to_ibz;   // [nk_full] -> ki in [0, nk_ibz)
  std::vector<int> k_full_op;       // [nk_full] -> op index in [0, ops.size())
  std::vector<int> k_full_tr;       // [nk_full] -> 0 (+R k_ibz) or 1 (-R k_ibz)
  std::vector<int> k_ibz_rep;       // [nk_ibz]  -> full-BZ index kf matching k_ibz[ki]
  std::vector<double> k_ibz_weight; // [nk_ibz]  -> orbit weight (sum = 1)

  // Full-BZ q -> IBZ q-orbit mapping
  std::vector<int> q_ibz_rep;       // [nq_ibz]  -> representative full-BZ q index
  std::vector<double> q_ibz_weight; // [nq_ibz]  -> orbit weight (sum = 1)
  std::vector<int> q_to_rep;        // [nk_full] -> iq in [0, nq_ibz)
  std::vector<int> q_op;            // [nk_full] -> op index mapping q_rep -> q
  std::vector<int> q_tr;            // [nk_full] -> 0 (+R q_rep) or 1 (-R q_rep)
};

// Build verified IBZ k- and q-point symmetry tables for periodic TenXC v7/v8.
// For Level-1 (is_level2 == false): full_basis == *s.basis, checks s.invariant_operations() against
// real-space spin density (rho_fine), tau_fine, eigenvalues, occupations, and dos_weight.
// For Level-2 (is_level2 == true): uses s.symmetry and maps s.basis (nk_ibz) onto full_basis (nk_full).
PeriodicBzSymmetryV7 build_v7_bz_symmetry(System& s, const PwBasis& full_basis,
                                          const std::array<int, 3>& mesh,
                                          const double* energies_full, const double* occ_full,
                                          const double* dos_weight_full,
                                          const double* d_rho_fine, const double* d_tau_fine,
                                          bool is_level2, bool post_sex_isdf = false);

// Compute exact GPU velocity matrices (kinetic + meta-GGA vtau + nonlocal i[V_nl, r]) ONLY on the
// IBZ k-points of *s.basis (zero full-BZ NonlocalProjectors VRAM!) and unfold to the full BZ via
// exact Cartesian rotation R_c and time-reversal (-conj) for Level-2 native symmetry=True callers.
std::vector<c64> build_v7_velocity_ibz_unfolded(System& s, const c64* psi_ibz,
                                                const double* vtau, bool vtau_on_wave_grid,
                                                const PeriodicBzSymmetryV7& bz_sym);

// Build PeriodicIsdfV7 from parent orbitals `psi_full` (full-sphere complex [nspin][nk][nb][npw_pad])
// on `full_wf` / `full_basis` (defaults to `*s.wfft` / `*s.basis`). `pcut_lr_cache` caps the persistent
// LR Fourier table `zeta_g_act`. When `bz_sym != nullptr && bz_sym->active && fixed_idx == nullptr`,
// selects star-symmetrized CVT anchors so ISDF respects crystal symmetry exactly.
PeriodicIsdfV7 build_periodic_isdf_v7(System& s, const c64* psi_full, const double* occ,
                                      const double* rho_fine, const std::array<int, 3>& mesh,
                                      int nmu_req, double pcut_lr_cache,
                                      bool build_mr_v = false,
                                      double omega_lo_mr = 0.45, double omega_hi_mr = 2.20,
                                      const std::vector<int>* fixed_idx = nullptr,
                                      const PwBasis* full_basis_override = nullptr,
                                      WaveFft* full_wfft_override = nullptr,
                                      const PeriodicBzSymmetryV7* bz_sym = nullptr);

// Residual-checked Bloch-ISDF rank diagnostic (Yeh & Morales, J. Chem. Theory Comput. 19, 6197 (2023),
// arXiv:2306.04880): compares V^{1/2} Pi_G^{ISDF}(q, i*w_probe) V^{1/2} against exact-FFT
// V^{1/2} Pi_G^{exact}(q, i*w_probe) V^{1/2} at up to 2 representative q-points (q = 0 and max-|q|)
// and returns the maximum relative Frobenius error.
double check_isdf_rank_residual_v7(System& s, const PeriodicIsdfV7& isdf,
                                   const c64* psi_full, const c64* d_u_rot,
                                   const double* energies, const double* occ,
                                   const double* dos_weight, const std::array<int, 3>& mesh,
                                   double omega_lo, double pcut_sigma, int ncore,
                                   const PwBasis* full_basis_override = nullptr,
                                   WaveFft* full_wfft_override = nullptr);

// Build exact Hermitian Bloch-ISDF Coulomb interaction V_q[nk][nmu x nmu] (col-major per q) on GPU:
//   kernel_type: 0 = "lr" (with q=0, G=0 Broqvist zero mode), 1 = "lr_no0" (G+q != 0 only),
//                2 = "mr" (v_LR(omega_hi) - v_LR(omega_lo), strictly PSD).
std::vector<c64> build_isdf_coulomb_q_v7(System& s, const PeriodicIsdfV7& isdf,
                                         int kernel_type, double omega_lo, double omega_hi = 2.2,
                                         const PwBasis* full_basis_override = nullptr);

// Apply O(N_k log N_k N_mu^2) GPU Bloch-ISDF exchange K[V_q] in parent band basis:
//   d_u: optional device unitary rotation [nspin * nk * nb * nb] col-major (nullptr => identity).
//   occ: host occupations [nspin * nk * nb] (0..2 for nspin=1, 0..1 for nspin=2).
//   ka_subset/ka_weights: optional IBZ k-point subset & weights (writes [nspin * n_ka * nb * nb] into d_k_mat).
//   Returns exact exchange energy E_x = 0.5 * sum w_k g_s Tr(P K) (Ha/cell).
double apply_isdf_exchange_v7(System& s, const PeriodicIsdfV7& isdf,
                              const std::vector<c64>& V_q, const c64* d_u,
                              const double* occ, c64* d_k_mat,
                              const PwBasis* full_basis_override = nullptr,
                              const std::vector<int>* ka_subset = nullptr,
                              const std::vector<double>* ka_weights = nullptr);

struct PeriodicDysonV7Options {
  double omega_lo = 0.45;          // LR range-separation parameter (Bohr^-1)
  int lr_mode = 1;                 // 0 = dRPA, 1 = Full-PGG (default), 2 = PGG+UEG, 3 = Iso-PGG
  int mr_mode = 0;                 // 0 = none (pure LR-only), 1 = MR-OS-Ring (zero sigma^2)
  double omega_hi = 2.20;          // upper range-separation for MR-OS-Ring (Bohr^-1)
  double alpha_mr = 1.0;           // interaction scale alpha in MR-OS-Ring
  double c_s = 1.0;                // gradient-tail damper 1/(1 + c_s s^2)^2 for PGG+UEG
  int ncore = 0;                   // lowest frozen bands per (spin, k)
  int nomega = 16;                 // Gauss-Legendre imaginary-frequency quadrature nodes
  int freq_tile = 4;               // dynamic frequency tile size (0 = all nomega at once; 4 cuts dynamic Pi VRAM 75%)
  double pcut_sigma = 7.5;         // LR G-sphere cutoff in units of omega_lo
  int use_isdf_pi = -1;            // -1 auto (ISDF for full_pgg, exact-FFT for pgg_ueg/iso_pgg/drpa), 0 FFT, 1 ISDF
  bool static_only = false;        // true: evaluate ONLY static W_0 / eps_inf (SEX-1shot build)
  bool build_w_isdf = false;       // true (with static_only): output W_isdf_q[nk * nmu * nmu]
  bool include_head_wings = true;  // exact q -> 0 optical head + wings (insulators)
  bool include_exx_velocity = false;
  double exx_velocity_scale = 0.0;
  bool vtau_on_wave_grid = false;  // true if vtau lives on wave grid (grid_w); false if on fine grid
  bool compute_qmetric = false;    // compute Marzari-Vanderbilt quantum metric for e_x_lr_quad
  const std::vector<c64>* precomputed_vel = nullptr;
  std::vector<c64>* save_vel = nullptr;
  const PwBasis* full_basis_override = nullptr;
  WaveFft* full_wfft_override = nullptr;
  const PeriodicBzSymmetryV7* bz_sym = nullptr;
};

struct PeriodicDysonV7Result {
  double e_c_drpa_body = 0.0;
  double e_c_drpa_hw = 0.0;
  double e_c_drpa_total = 0.0;
  double e_c_dyson_body = 0.0;
  double e_c_dyson_hw = 0.0;
  double e_c_dyson_total = 0.0;
  double e_c_mr_ring = 0.0;
  std::array<double, 3> eps_inf_rpa = {1.0, 1.0, 1.0};
  std::array<double, 3> eps_inf_px = {1.0, 1.0, 1.0};
  std::array<double, 3> omega_p_sq = {0.0, 0.0, 0.0};
  double qmetric[3][3] = {};
  double k_tf2 = 0.0;
  double w_lr_00_ratio = 1.0;
  bool is_metal = false;
  bool used_isdf_pi = false;
  int nq = 0;
  int ng_lr_max = 0;
  int nomega = 0;
  std::vector<c64> W_isdf_q;       // populated when build_w_isdf == true ([nk * nmu * nmu])
};

// Native GPU Periodic LR-ph-Dyson + Static SEX W_0 + Optional MR-OS-Ring engine.
//   psi_solver: device [nspin][nk][nb][npw_pad] in solver storage (gamma_half if s.gamma_real).
//   d_u_rot:    optional device rotation [nspin * nk * nb * nb] relative to parent (nullptr if unrotated
//               or if `isdf` is nullptr). Used to update phi_cur_mu = U^T u0_mu cleanly without re-FFT!
//   rho_fine, grad_fine, tau_fine: device valence fields on fine grid `*s.grid` ([nspin][nfft], [nspin][3][nfft], [nspin][nfft]).
//   vtau: device v_tau on fine grid (or wave grid if opt.vtau_on_wave_grid).
PeriodicDysonV7Result periodic_dyson_v7(System& s, const PeriodicIsdfV7* isdf,
                                        const c64* psi_solver, const c64* d_u_rot,
                                        const double* energies, const double* occ,
                                        const double* dos_weight,
                                        const double* rho_fine, const double* grad_fine,
                                        const double* tau_fine, const double* vtau,
                                        const std::array<int, 3>& mesh,
                                        const PeriodicDysonV7Options& opt);

}  // namespace ldft
