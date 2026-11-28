// Layer 3 (operators): one exchange-correlation evaluation at a point (host and device).
//
// Arguments are the spin densities and the gradient contractions sigma_ab = grad rho_a . grad rho_b.
// The result is the energy density per volume and its first derivatives. Exchange follows the
// spin-scaling relation E_x[rho_up, rho_dn] = (E_x[2 rho_up] + E_x[2 rho_dn]) / 2.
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
};

LDFT_HD inline bool xc_is_gga(int id) { return id == kXcPbe || id == kXcPbeQe; }

struct XcPoint {
  double e;                 // energy density per volume
  double vra, vrb;          // d e / d rho_up, d rho_dn
  double vsaa, vsab, vsbb;  // d e / d sigma_upup, sigma_updn, sigma_dndn
};

// Densities below this total are treated as vacuum (zero energy and potential).
inline constexpr double kXcDensityThreshold = 1e-25;

LDFT_HD inline XcPoint xc_point(int id, double ra, double rb, double saa, double sab, double sbb) {
  XcPoint p{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (ra < 0.0) ra = 0.0;
  if (rb < 0.0) rb = 0.0;
  const double rt = ra + rb;
  if (rt <= kXcDensityThreshold) return p;
  const bool gga = xc_is_gga(id);
  if (saa < 0.0) saa = 0.0;
  if (sbb < 0.0) sbb = 0.0;

  // ---- exchange ----
  if (ra > 0.5 * kXcDensityThreshold) {
    double e, dr, ds = 0.0;
    if (gga) xcg_gga_x_pbe(2.0 * ra, 4.0 * saa, e, dr, ds);
    else xcg_lda_x(2.0 * ra, e, dr);
    p.e += 0.5 * e;
    p.vra += dr;
    p.vsaa += 2.0 * ds;
  }
  if (rb > 0.5 * kXcDensityThreshold) {
    double e, dr, ds = 0.0;
    if (gga) xcg_gga_x_pbe(2.0 * rb, 4.0 * sbb, e, dr, ds);
    else xcg_lda_x(2.0 * rb, e, dr);
    p.e += 0.5 * e;
    p.vrb += dr;
    p.vsbb += 2.0 * ds;
  }

  // ---- correlation ---- (the polarisation is kept off |zeta| = 1, where d phi / d zeta diverges)
  const double lo = 2.3e-16 * rt;
  const double ca = ra < lo ? lo : ra, cb = rb < lo ? lo : rb;
  double e = 0.0, da = 0.0, db = 0.0, ds = 0.0;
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
    case kXcPbeQe: {
      double st = saa + 2.0 * sab + sbb;
      if (st < 0.0) st = 0.0;
      if (id == kXcPbe) xcg_gga_c_pbe(ca, cb, st, e, da, db, ds);
      else xcg_gga_c_pbeqe(ca, cb, st, e, da, db, ds);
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
  return p;
}

}  // namespace ldft
