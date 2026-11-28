// Layer 3 (operators): one exchange-correlation evaluation at a point (host and device).
//
// Arguments are the spin densities, the gradient contractions sigma_ab = grad rho_a . grad rho_b and, for
// meta-GGAs, the kinetic energy densities tau_s = (1/2) sum_n f_n |grad psi_n,s|^2.
// The result is the energy density per volume and its first derivatives. Exchange follows the
// spin-scaling relation E_x[rho_up, rho_dn] = (E_x[2 rho_up] + E_x[2 rho_dn]) / 2.
//
// xc_point takes two spin densities; xc_point_unpolarised is the same evaluation for equal ones, from the
// total density, with exchange evaluated once and correlation at zero polarisation (about half the work).
#pragma once
#include <cmath>

#include "core/types.hpp"
#include "operators/xc_generated.hpp"

namespace ldft {

enum XcId : int {
  kXcLdaPz = 0,    // Slater exchange + Perdew-Zunger 1981
  kXcLdaPw = 1,    // Slater exchange + Perdew-Wang 1992 (Libxc pw_mod constants)
  kXcPbe = 2,      // PBE (Libxc constants)
  kXcLdaPwQe = 3,  // as kXcLdaPw with Quantum ESPRESSO's rounded f''(0)
  kXcPbeQe = 4,    // as kXcPbe with Quantum ESPRESSO's rounded f''(0)
  kXcR2scan = 5,   // r2SCAN meta-GGA (Libxc constants)
};

// The functional needs the kinetic energy density.
LDFT_HD inline bool xc_is_mgga(int id) { return id == kXcR2scan; }
// The functional needs density gradients (GGAs and meta-GGAs).
LDFT_HD inline bool xc_is_gga(int id) { return id == kXcPbe || id == kXcPbeQe || xc_is_mgga(id); }

struct XcPoint {
  double e;                 // energy density per volume
  double vra, vrb;          // d e / d rho_up, d rho_dn
  double vsaa, vsab, vsbb;  // d e / d sigma_upup, sigma_updn, sigma_dndn
  double vta, vtb;          // d e / d tau_up, tau_dn
};

// Densities below this total are treated as vacuum (zero energy and potential).
inline constexpr double kXcDensityThreshold = 1e-25;
// Meta-GGAs divide by higher powers of the density; their vacuum starts here.
inline constexpr double kXcMggaDensityThreshold = 1e-20;

// (3/10) (3 pi^2)^(2/3) rho^(5/3): the kinetic energy density of the uniform gas.
LDFT_HD inline double xc_tau_unif(double rho) {
  const double kf = std::cbrt(3.0 * 9.8696044010893586188 * rho);
  return 0.3 * kf * kf * rho;
}

// r2SCAN exchange, unpolarised form. The switching piece is chosen by alpha_bar.
LDFT_HD inline void xc_r2scan_x(double rho, double sigma, double tau, double& e, double& dr, double& ds, double& dt) {
  // exp(-a1 / p^(1/4)) and its derivative need p > 0: p is kept above 1e-40, where the factor is 1 exactly
  const double kf = std::cbrt(3.0 * 9.8696044010893586188 * rho);
  const double smin = 4.0e-40 * kf * kf * rho * rho;
  if (sigma < smin) sigma = smin;
  const double tw = sigma / (8.0 * rho);
  const double alpha = (tau - tw) / (0.3 * kf * kf * rho + 0.001 * tw);
  if (alpha < 0.0) xcg_mgga_x_r2scan_neg(rho, sigma, tau, e, dr, ds, dt);
  else if (alpha <= 2.5) xcg_mgga_x_r2scan_mid(rho, sigma, tau, e, dr, ds, dt);
  else xcg_mgga_x_r2scan_pos(rho, sigma, tau, e, dr, ds, dt);
}

// r2SCAN correlation; sigma and tau are those of the total density.
LDFT_HD inline void xc_r2scan_c(double ra, double rb, double sigma, double tau, double& e, double& da, double& db,
                                double& ds, double& dt) {
  const double rt = ra + rb, z = (ra - rb) / rt;
  const double up = 1.0 + z, dn = 1.0 - z;
  const double dsz = 0.5 * (up * std::cbrt(up * up) + dn * std::cbrt(dn * dn));
  const double tw = sigma / (8.0 * rt);
  const double alpha = (tau - tw) / (xc_tau_unif(rt) * dsz + 0.001 * tw);
  if (alpha < 0.0) xcg_mgga_c_r2scan_neg(ra, rb, sigma, tau, e, da, db, ds, dt);
  else if (alpha <= 2.5) xcg_mgga_c_r2scan_mid(ra, rb, sigma, tau, e, da, db, ds, dt);
  else xcg_mgga_c_r2scan_pos(ra, rb, sigma, tau, e, da, db, ds, dt);
}

LDFT_HD inline XcPoint xc_point(int id, double ra, double rb, double saa, double sab, double sbb, double ta = 0.0,
                                double tb = 0.0) {
  XcPoint p{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (ra < 0.0) ra = 0.0;
  if (rb < 0.0) rb = 0.0;
  const double rt = ra + rb;
  const bool gga = xc_is_gga(id), mgga = xc_is_mgga(id);
  const double vacuum = mgga ? kXcMggaDensityThreshold : kXcDensityThreshold;
  if (rt <= vacuum) return p;
  if (saa < 0.0) saa = 0.0;
  if (sbb < 0.0) sbb = 0.0;
  if (ta < 0.0) ta = 0.0;
  if (tb < 0.0) tb = 0.0;

  // ---- exchange ----
  if (ra > 0.5 * vacuum) {
    double e, dr, ds = 0.0, dt = 0.0;
    if (mgga) xc_r2scan_x(2.0 * ra, 4.0 * saa, 2.0 * ta, e, dr, ds, dt);
    else if (gga) xcg_gga_x_pbe(2.0 * ra, 4.0 * saa, e, dr, ds);
    else xcg_lda_x(2.0 * ra, e, dr);
    p.e += 0.5 * e;
    p.vra += dr;
    p.vsaa += 2.0 * ds;
    p.vta += dt;
  }
  if (rb > 0.5 * vacuum) {
    double e, dr, ds = 0.0, dt = 0.0;
    if (mgga) xc_r2scan_x(2.0 * rb, 4.0 * sbb, 2.0 * tb, e, dr, ds, dt);
    else if (gga) xcg_gga_x_pbe(2.0 * rb, 4.0 * sbb, e, dr, ds);
    else xcg_lda_x(2.0 * rb, e, dr);
    p.e += 0.5 * e;
    p.vrb += dr;
    p.vsbb += 2.0 * ds;
    p.vtb += dt;
  }

  // ---- correlation ---- (the polarisation is kept off |zeta| = 1, where d phi / d zeta diverges)
  const double lo = 2.3e-16 * rt;
  const double ca = ra < lo ? lo : ra, cb = rb < lo ? lo : rb;
  double e = 0.0, da = 0.0, db = 0.0, ds = 0.0, dt = 0.0;
  switch (id) {
    case kXcLdaPz: {
      const double rs = std::cbrt(3.0 / (4.0 * 3.14159265358979323846 * (ca + cb)));
      if (rs >= 1.0) xcg_lda_c_pz_hi(ca, cb, e, da, db);
      else xcg_lda_c_pz_lo(ca, cb, e, da, db);
      break;
    }
    case kXcLdaPw: xcg_lda_c_pw(ca, cb, e, da, db); break;
    case kXcLdaPwQe: xcg_lda_c_pwqe(ca, cb, e, da, db); break;
    case kXcPbe:
    case kXcPbeQe:
    case kXcR2scan: {
      double st = saa + 2.0 * sab + sbb;
      if (st < 0.0) st = 0.0;
      if (id == kXcPbe) xcg_gga_c_pbe(ca, cb, st, e, da, db, ds);
      else if (id == kXcPbeQe) xcg_gga_c_pbeqe(ca, cb, st, e, da, db, ds);
      else xc_r2scan_c(ca, cb, st, ta + tb, e, da, db, ds, dt);
      break;
    }
    default: break;
  }
  p.e += e;
  p.vra += da;
  p.vrb += db;
  p.vsaa += ds;
  p.vsab += 2.0 * ds;
  p.vsbb += ds;
  p.vta += dt;
  p.vtb += dt;
  return p;
}

// xc_point(id, rho/2, rho/2, sigma/4, sigma/4, sigma/4, tau/2, tau/2) from the total density, its
// sigma = |grad rho|^2 and its tau. The derivatives come back in xc_point's layout (with respect to the spin
// quantities, the two spins' equal).
LDFT_HD inline XcPoint xc_point_unpolarised(int id, double rho, double sigma, double tau = 0.0) {
  XcPoint p{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const bool gga = xc_is_gga(id), mgga = xc_is_mgga(id);
  if (rho <= (mgga ? kXcMggaDensityThreshold : kXcDensityThreshold)) return p;
  if (sigma < 0.0) sigma = 0.0;
  if (tau < 0.0) tau = 0.0;
  double ex, dx, sx = 0.0, tx = 0.0;
  if (mgga) xc_r2scan_x(rho, sigma, tau, ex, dx, sx, tx);
  else if (gga) xcg_gga_x_pbe(rho, sigma, ex, dx, sx);
  else xcg_lda_x(rho, ex, dx);
  double ec = 0.0, dc = 0.0, sc = 0.0, tc = 0.0;
  switch (id) {
    case kXcLdaPz: {
      const double rs = std::cbrt(3.0 / (4.0 * 3.14159265358979323846 * rho));
      if (rs >= 1.0) xcg_lda_c_pz_hi_u(rho, ec, dc);
      else xcg_lda_c_pz_lo_u(rho, ec, dc);
      break;
    }
    case kXcLdaPw: xcg_lda_c_pw_u(rho, ec, dc); break;
    case kXcLdaPwQe: xcg_lda_c_pwqe_u(rho, ec, dc); break;
    case kXcPbe: xcg_gga_c_pbe_u(rho, sigma, ec, dc, sc); break;
    case kXcPbeQe: xcg_gga_c_pbeqe_u(rho, sigma, ec, dc, sc); break;
    case kXcR2scan: {
      const double tw = sigma / (8.0 * rho);
      const double alpha = (tau - tw) / (xc_tau_unif(rho) + 0.001 * tw);
      if (alpha < 0.0) xcg_mgga_c_r2scan_neg_u(rho, sigma, tau, ec, dc, sc, tc);
      else if (alpha <= 2.5) xcg_mgga_c_r2scan_mid_u(rho, sigma, tau, ec, dc, sc, tc);
      else xcg_mgga_c_r2scan_pos_u(rho, sigma, tau, ec, dc, sc, tc);
      break;
    }
    default: break;
  }
  p.e = ex + ec;
  p.vra = p.vrb = dx + dc;
  p.vsaa = p.vsbb = 2.0 * sx + sc;
  p.vsab = 2.0 * sc;
  p.vta = p.vtb = tx + tc;
  return p;
}

}  // namespace ldft
