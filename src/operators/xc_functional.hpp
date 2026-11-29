// Layer 3 (operators): one exchange-correlation evaluation at a point (host and device).
//
// Arguments are the spin densities, the gradient contractions sigma_ab = grad rho_a . grad rho_b and, for
// meta-GGAs, the kinetic energy densities tau_s = (1/2) sum_n f_n |grad psi_n,s|^2.
// The result is the energy density per volume and its first derivatives. Exchange follows the
// spin-scaling relation E_x[rho_up, rho_dn] = (E_x[2 rho_up] + E_x[2 rho_dn]) / 2.
//
// xc_point takes two spin densities; xc_point_unpolarised is the same evaluation for equal ones, from the
// total density, with exchange evaluated once and correlation at zero polarisation (about half the work).
// Both are templates over the real type R: double everywhere, float for the PAW one-centre terms of the
// single-precision SCF steps (PawXcDevice), where the meta-GGA has no kernels (it gives zero).
#pragma once
#include <cmath>
#include <type_traits>

#include "core/types.hpp"
#include "operators/xc_generated.hpp"
#include "operators/xc_r2scan_generated.hpp"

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

template <class R>
struct XcPointT {
  R e;                 // energy density per volume
  R vra, vrb;          // d e / d rho_up, d rho_dn
  R vsaa, vsab, vsbb;  // d e / d sigma_upup, sigma_updn, sigma_dndn
  R vta, vtb;          // d e / d tau_up, tau_dn
};
using XcPoint = XcPointT<double>;

// Densities below this total are treated as vacuum (zero energy and potential).
inline constexpr double kXcDensityThreshold = 1e-25;
// Meta-GGAs divide by higher powers of the density; their vacuum starts here.
inline constexpr double kXcMggaDensityThreshold = 1e-20;

// (3/10) (3 pi^2)^(2/3) rho^(5/3): the kinetic energy density of the uniform gas.
LDFT_HD inline double xc_tau_unif(double rho) {
  const double kf = std::cbrt(3.0 * 9.8696044010893586188 * rho);
  return 0.3 * kf * kf * rho;
}

// r2SCAN exchange, unpolarised form (tools/xcgen/gen_r2scan.py: the energy and its derivatives through shared
// intermediate variables; the switching piece is chosen by alpha_bar inside).
LDFT_HD inline void xc_r2scan_x(double rho, double sigma, double tau, double& e, double& dr, double& ds, double& dt) {
  // exp(-a1 / p^(1/4)) and its derivative need p > 0: p is kept above 1e-40, where the factor is 1 exactly
  const double kf = std::cbrt(3.0 * 9.8696044010893586188 * rho);
  const double smin = 4.0e-40 * kf * kf * rho * rho;
  if (sigma < smin) sigma = smin;
  xcg_r2scan_x(rho, sigma, tau, e, dr, ds, dt);
}

// r2SCAN correlation; sigma and tau are those of the total density.
LDFT_HD inline void xc_r2scan_c(double ra, double rb, double sigma, double tau, double& e, double& da, double& db,
                                double& ds, double& dt) {
  // the kernel works with the total density and the polarisation: d/d rho_up = d/dn + (1 - z) / n d/dz,
  // d/d rho_dn = d/dn - (1 + z) / n d/dz
  const double rt = ra + rb, z = (ra - rb) / rt;
  double dn, dz;
  xcg_r2scan_c(rt, z, sigma, tau, e, dn, dz, ds, dt);
  da = dn + (1.0 - z) * (dz / rt);
  db = dn - (1.0 + z) * (dz / rt);
}

template <class R>
LDFT_HD inline XcPointT<R> xc_point(int id, R ra, R rb, R saa, R sab, R sbb, R ta = R(0), R tb = R(0)) {
  constexpr bool dbl = std::is_same_v<R, double>;
  XcPointT<R> p{R(0), R(0), R(0), R(0), R(0), R(0), R(0), R(0)};
  if (ra < R(0)) ra = R(0);
  if (rb < R(0)) rb = R(0);
  const R rt = ra + rb;
  const bool gga = xc_is_gga(id), mgga = xc_is_mgga(id);
  const R vacuum = mgga ? R(kXcMggaDensityThreshold) : R(kXcDensityThreshold);
  if (rt <= vacuum || (!dbl && mgga)) return p;
  if (saa < R(0)) saa = R(0);
  if (sbb < R(0)) sbb = R(0);
  if (ta < R(0)) ta = R(0);
  if (tb < R(0)) tb = R(0);

  // ---- exchange ----
  if (ra > R(0.5) * vacuum) {
    R e, dr, ds = R(0), dt = R(0);
    if constexpr (dbl) {
      if (mgga) xc_r2scan_x(2.0 * ra, 4.0 * saa, 2.0 * ta, e, dr, ds, dt);
      else if (gga) xcg_gga_x_pbe(R(2) * ra, R(4) * saa, e, dr, ds);
      else xcg_lda_x(R(2) * ra, e, dr);
    } else {
      if (gga) xcg_gga_x_pbe(R(2) * ra, R(4) * saa, e, dr, ds);
      else xcg_lda_x(R(2) * ra, e, dr);
    }
    p.e += R(0.5) * e;
    p.vra += dr;
    p.vsaa += R(2) * ds;
    p.vta += dt;
  }
  if (rb > R(0.5) * vacuum) {
    R e, dr, ds = R(0), dt = R(0);
    if constexpr (dbl) {
      if (mgga) xc_r2scan_x(2.0 * rb, 4.0 * sbb, 2.0 * tb, e, dr, ds, dt);
      else if (gga) xcg_gga_x_pbe(R(2) * rb, R(4) * sbb, e, dr, ds);
      else xcg_lda_x(R(2) * rb, e, dr);
    } else {
      if (gga) xcg_gga_x_pbe(R(2) * rb, R(4) * sbb, e, dr, ds);
      else xcg_lda_x(R(2) * rb, e, dr);
    }
    p.e += R(0.5) * e;
    p.vrb += dr;
    p.vsbb += R(2) * ds;
    p.vtb += dt;
  }

  // ---- correlation ---- (the polarisation is kept off |zeta| = 1, where d phi / d zeta diverges)
  const R lo = R(2.3e-16) * rt;
  const R ca = ra < lo ? lo : ra, cb = rb < lo ? lo : rb;
  R e = R(0), da = R(0), db = R(0), ds = R(0), dt = R(0);
  switch (id) {
    case kXcLdaPz: {
      const R rs = cbrt(R(3) / (R(4) * R(3.14159265358979323846) * (ca + cb)));
      if (rs >= R(1)) xcg_lda_c_pz_hi(ca, cb, e, da, db);
      else xcg_lda_c_pz_lo(ca, cb, e, da, db);
      break;
    }
    case kXcLdaPw: xcg_lda_c_pw(ca, cb, e, da, db); break;
    case kXcLdaPwQe: xcg_lda_c_pwqe(ca, cb, e, da, db); break;
    case kXcPbe:
    case kXcPbeQe:
    case kXcR2scan: {
      R st = saa + R(2) * sab + sbb;
      if (st < R(0)) st = R(0);
      if (id == kXcPbe) xcg_gga_c_pbe(ca, cb, st, e, da, db, ds);
      else if (id == kXcPbeQe) xcg_gga_c_pbeqe(ca, cb, st, e, da, db, ds);
      else if constexpr (dbl) xc_r2scan_c(ca, cb, st, ta + tb, e, da, db, ds, dt);
      break;
    }
    default: break;
  }
  p.e += e;
  p.vra += da;
  p.vrb += db;
  p.vsaa += ds;
  p.vsab += R(2) * ds;
  p.vsbb += ds;
  p.vta += dt;
  p.vtb += dt;
  return p;
}

// xc_point(id, rho/2, rho/2, sigma/4, sigma/4, sigma/4, tau/2, tau/2) from the total density, its
// sigma = |grad rho|^2 and its tau. The derivatives come back in xc_point's layout (with respect to the spin
// quantities, the two spins' equal).
template <class R>
LDFT_HD inline XcPointT<R> xc_point_unpolarised(int id, R rho, R sigma, R tau = R(0)) {
  constexpr bool dbl = std::is_same_v<R, double>;
  XcPointT<R> p{R(0), R(0), R(0), R(0), R(0), R(0), R(0), R(0)};
  const bool gga = xc_is_gga(id), mgga = xc_is_mgga(id);
  if (rho <= (mgga ? R(kXcMggaDensityThreshold) : R(kXcDensityThreshold)) || (!dbl && mgga)) return p;
  if (sigma < R(0)) sigma = R(0);
  if (tau < R(0)) tau = R(0);
  R ex, dx, sx = R(0), tx = R(0);
  if constexpr (dbl) {
    if (mgga) xc_r2scan_x(rho, sigma, tau, ex, dx, sx, tx);
    else if (gga) xcg_gga_x_pbe(rho, sigma, ex, dx, sx);
    else xcg_lda_x(rho, ex, dx);
  } else {
    if (gga) xcg_gga_x_pbe(rho, sigma, ex, dx, sx);
    else xcg_lda_x(rho, ex, dx);
  }
  R ec = R(0), dc = R(0), sc = R(0), tc = R(0);
  switch (id) {
    case kXcLdaPz: {
      const R rs = cbrt(R(3) / (R(4) * R(3.14159265358979323846) * rho));
      if (rs >= R(1)) xcg_lda_c_pz_hi_u(rho, ec, dc);
      else xcg_lda_c_pz_lo_u(rho, ec, dc);
      break;
    }
    case kXcLdaPw: xcg_lda_c_pw_u(rho, ec, dc); break;
    case kXcLdaPwQe: xcg_lda_c_pwqe_u(rho, ec, dc); break;
    case kXcPbe: xcg_gga_c_pbe_u(rho, sigma, ec, dc, sc); break;
    case kXcPbeQe: xcg_gga_c_pbeqe_u(rho, sigma, ec, dc, sc); break;
    case kXcR2scan: {
      if constexpr (dbl) xcg_r2scan_c_u(rho, sigma, tau, ec, dc, sc, tc);
      break;
    }
    default: break;
  }
  p.e = ex + ec;
  p.vra = p.vrb = dx + dc;
  p.vsaa = p.vsbb = R(2) * sx + sc;
  p.vsab = R(2) * sc;
  p.vta = p.vtb = tx + tc;
  return p;
}

}  // namespace ldft
