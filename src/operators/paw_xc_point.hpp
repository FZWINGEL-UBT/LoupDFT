// Layer 3 (operators): the exchange-correlation functional at one point of a PAW one-centre grid, on the host
// and the device (PawOneCentre::xc_part, PawXcDevice), with Quantum ESPRESSO's conventions where densities
// are small or negative (PW/src/paw_onecenter.f90 with xc_lda, xc_lsda, gcxc, gcx_spin, gcc_spin):
//
// one spin:  the functional of |n|, the LDA energy with the sign of n, the gradient correction only above
//            n = 1e-6 and |grad n|^2 = 1e-10, nothing at |n| <= 1e-10;
// two spins: the LDA of |n| (n = n_up + n_dn, cores included) with zeta = m / |n| kept within [-1, 1], its
//            energy with the sign of n, nothing at |n| <= 1e-10; exchange gradient corrections per spin, none
//            for a spin at or below 1e-10 or with |grad| <= 1e-10; the correlation gradient correction of
//            (n, zeta, |grad n|), none at n <= 1e-6, |grad n| <= 1e-6 or |zeta| > 1, with zeta kept within
//            1 - 1e-6. The corrections are the full GGA kernels less their LDA parts.
//
// These differ from the plane-wave part's where a spin density is negative (pseudo densities with
// compensation charges) or small.
#pragma once
#include <cmath>

#include "operators/xc_functional.hpp"

namespace ldft {

// n[s]: the spin densities with their share of the core (n[0] alone for ns = 1). With gga, g[3 s + c]: their
// gradients (c: r, phi, theta). Returns the energy density; v[s] = d e / d n_s and, with gga,
// h[3 s + c] = r2 d e / d (grad n_s)_c, the theta part also times ist = 1 / sin theta.
LDFT_HD inline double paw_xc_point(int ns, bool gga, int xc, int xc_lda, const double* n, const double* g, double r2,
                                   double ist, double* v, double* h) {
  for (int s = 0; s < ns; ++s) {
    v[s] = 0.0;
    if (gga) h[3 * s] = h[3 * s + 1] = h[3 * s + 2] = 0.0;
  }
  if (ns == 1) {
    const double nn = n[0], an = std::fabs(nn);
    if (an <= 1e-10) return 0.0;
    double sigma = 0.0;
    if (gga) sigma = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if (!gga || an <= 1e-6 || sigma <= 1e-10) {
      const XcPoint p = xc_point_unpolarised(xc_lda, an, 0.0);
      v[0] = p.vra;
      return nn < 0.0 ? -p.e : p.e;
    }
    const XcPoint p = xc_point_unpolarised(xc, an, sigma);
    double e = p.e;
    if (nn < 0.0) e -= 2.0 * xc_point_unpolarised(xc_lda, an, 0.0).e;
    v[0] = p.vra;
    const double v2 = (p.vsaa + 0.5 * p.vsab) * r2;
    h[0] = v2 * g[0];
    h[1] = v2 * g[1];
    h[2] = v2 * g[2] * ist;
    return e;
  }
  const double na = n[0], nb = n[1];
  const double nt = na + nb, an = std::fabs(nt);
  if (an <= 1e-10) return 0.0;
  const double z = std::fmin(std::fmax((na - nb) / an, -1.0), 1.0);
  const XcPoint pl = xc_point(xc_lda, 0.5 * (1.0 + z) * an, 0.5 * (1.0 - z) * an, 0.0, 0.0, 0.0);
  double e = nt < 0.0 ? -pl.e : pl.e;
  double va = pl.vra, vb = pl.vrb;
  if (gga) {
    const double* ga = g;
    const double* gb = g + 3;
    double ha[3] = {0.0, 0.0, 0.0}, hb[3] = {0.0, 0.0, 0.0};  // d e / d grad n_s
    const double saa = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
    const double sbb = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
    if (nt > 1e-10) {
      // E_x[n_s] = E_x[2 n_s] / 2
      for (int s = 0; s < 2; ++s) {
        const double rs = s == 0 ? na : nb, ss = s == 0 ? saa : sbb;
        if (rs <= 1e-10 || std::sqrt(ss) <= 1e-10) continue;
        double ep, dp, sp, el, dl;
        xcg_gga_x_pbe(2.0 * rs, 4.0 * ss, ep, dp, sp);
        xcg_lda_x(2.0 * rs, el, dl);
        e += 0.5 * (ep - el);
        double* hs = s == 0 ? ha : hb;
        const double* gs = s == 0 ? ga : gb;
        (s == 0 ? va : vb) += dp - dl;
        for (int c = 0; c < 3; ++c) hs[c] += 4.0 * sp * gs[c];
      }
    }
    if (nt > 1e-6) {
      double zc = (na - nb) / nt;
      const double gt[3] = {ga[0] + gb[0], ga[1] + gb[1], ga[2] + gb[2]};
      const double st = gt[0] * gt[0] + gt[1] * gt[1] + gt[2] * gt[2];
      if (std::fabs(zc) <= 1.0 && std::sqrt(st) > 1e-6) {
        zc = std::fmin(std::fmax(zc, -(1.0 - 1e-6)), 1.0 - 1e-6);
        const double ca = 0.5 * (1.0 + zc) * nt, cb = 0.5 * (1.0 - zc) * nt;
        double ep, da, db, ds, el, la, lb;
        if (xc == kXcPbe) {
          xcg_gga_c_pbe(ca, cb, st, ep, da, db, ds);
          xcg_lda_c_pw(ca, cb, el, la, lb);
        } else {
          xcg_gga_c_pbeqe(ca, cb, st, ep, da, db, ds);
          xcg_lda_c_pwqe(ca, cb, el, la, lb);
        }
        e += ep - el;
        va += da - la;
        vb += db - lb;
        for (int c = 0; c < 3; ++c) {
          ha[c] += 2.0 * ds * gt[c];
          hb[c] += 2.0 * ds * gt[c];
        }
      }
    }
    for (int c = 0; c < 3; ++c) {
      const double f = (c == 2 ? ist : 1.0) * r2;
      h[c] = ha[c] * f;
      h[3 + c] = hb[c] * f;
    }
  }
  v[0] = va;
  v[1] = vb;
  return e;
}

}  // namespace ldft
