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
// h[3 s + c] = r2 d e / d (grad n_s)_c, the theta part also times ist = 1 / sin theta. R = double, or float
// for the single-precision SCF steps (PawXcDevice).
template <class R>
LDFT_HD inline R paw_xc_point(int ns, bool gga, int xc, int xc_lda, const R* n, const R* g, R r2, R ist, R* v, R* h) {
  for (int s = 0; s < ns; ++s) {
    v[s] = R(0);
    if (gga) h[3 * s] = h[3 * s + 1] = h[3 * s + 2] = R(0);
  }
  if (ns == 1) {
    const R nn = n[0], an = fabs(nn);
    if (an <= R(1e-10)) return R(0);
    R sigma = R(0);
    if (gga) sigma = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if (!gga || an <= R(1e-6) || sigma <= R(1e-10)) {
      const XcPointT<R> p = xc_point_unpolarised(xc_lda, an, R(0));
      v[0] = p.vra;
      return nn < R(0) ? -p.e : p.e;
    }
    const XcPointT<R> p = xc_point_unpolarised(xc, an, sigma);
    R e = p.e;
    if (nn < R(0)) e -= R(2) * xc_point_unpolarised(xc_lda, an, R(0)).e;
    v[0] = p.vra;
    const R v2 = (p.vsaa + R(0.5) * p.vsab) * r2;
    h[0] = v2 * g[0];
    h[1] = v2 * g[1];
    h[2] = v2 * g[2] * ist;
    return e;
  }
  const R na = n[0], nb = n[1];
  const R nt = na + nb, an = fabs(nt);
  if (an <= R(1e-10)) return R(0);
  const R z = fmin(fmax((na - nb) / an, R(-1)), R(1));
  const XcPointT<R> pl = xc_point(xc_lda, R(0.5) * (R(1) + z) * an, R(0.5) * (R(1) - z) * an, R(0), R(0), R(0));
  R e = nt < R(0) ? -pl.e : pl.e;
  R va = pl.vra, vb = pl.vrb;
  if (gga) {
    const R* ga = g;
    const R* gb = g + 3;
    R ha[3] = {R(0), R(0), R(0)}, hb[3] = {R(0), R(0), R(0)};  // d e / d grad n_s
    const R saa = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
    const R sbb = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
    if (nt > R(1e-10)) {
      // E_x[n_s] = E_x[2 n_s] / 2
      for (int s = 0; s < 2; ++s) {
        const R rs = s == 0 ? na : nb, ss = s == 0 ? saa : sbb;
        if (rs <= R(1e-10) || sqrt(ss) <= R(1e-10)) continue;
        R ep, dp, sp, el, dl;
        xcg_gga_x_pbe(R(2) * rs, R(4) * ss, ep, dp, sp);
        xcg_lda_x(R(2) * rs, el, dl);
        e += R(0.5) * (ep - el);
        R* hs = s == 0 ? ha : hb;
        const R* gs = s == 0 ? ga : gb;
        (s == 0 ? va : vb) += dp - dl;
        for (int c = 0; c < 3; ++c) hs[c] += R(4) * sp * gs[c];
      }
    }
    if (nt > R(1e-6)) {
      R zc = (na - nb) / nt;
      const R gt[3] = {ga[0] + gb[0], ga[1] + gb[1], ga[2] + gb[2]};
      const R st = gt[0] * gt[0] + gt[1] * gt[1] + gt[2] * gt[2];
      if (fabs(zc) <= R(1) && sqrt(st) > R(1e-6)) {
        zc = fmin(fmax(zc, -(R(1) - R(1e-6))), R(1) - R(1e-6));
        const R ca = R(0.5) * (R(1) + zc) * nt, cb = R(0.5) * (R(1) - zc) * nt;
        R ep, da, db, ds, el, la, lb;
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
          ha[c] += R(2) * ds * gt[c];
          hb[c] += R(2) * ds * gt[c];
        }
      }
    }
    for (int c = 0; c < 3; ++c) {
      const R f = (c == 2 ? ist : R(1)) * r2;
      h[c] = ha[c] * f;
      h[3 + c] = hb[c] * f;
    }
  }
  v[0] = va;
  v[1] = vb;
  return e;
}

// The meta-GGA (r2SCAN) at one point of a one-centre grid, on the host: n, g and h as paw_xc_point, t[s] the
// spin kinetic energy densities with their share of the core's (t[0]: the total for ns = 1); vt[s] = d e / d t_s.
// Nothing where the total density is at or below 1e-10 (the pseudo part's negative densities included).
inline double paw_mgga_point(int ns, int xc, const double* n, const double* g, const double* t, double r2, double ist,
                             double* v, double* h, double* vt) {
  for (int s = 0; s < ns; ++s) {
    v[s] = vt[s] = 0.0;
    h[3 * s] = h[3 * s + 1] = h[3 * s + 2] = 0.0;
  }
  if (ns == 1) {
    if (n[0] <= 1e-10) return 0.0;
    const double sigma = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    const XcPoint p = xc_point_unpolarised(xc, n[0], sigma, t[0], true);  // (alpha regularised, as on the grid)
    v[0] = p.vra;
    vt[0] = p.vta;
    const double v2 = (p.vsaa + 0.5 * p.vsab) * r2;
    h[0] = v2 * g[0];
    h[1] = v2 * g[1];
    h[2] = v2 * g[2] * ist;
    return p.e;
  }
  if (n[0] + n[1] <= 1e-10) return 0.0;
  const double* ga = g;
  const double* gb = g + 3;
  const double saa = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
  const double sab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
  const double sbb = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
  const XcPoint p = xc_point(xc, n[0], n[1], saa, sab, sbb, t[0], t[1], true);
  v[0] = p.vra;
  v[1] = p.vrb;
  vt[0] = p.vta;
  vt[1] = p.vtb;
  for (int c = 0; c < 3; ++c) {
    const double f = (c == 2 ? ist : 1.0) * r2;
    h[c] = (2.0 * p.vsaa * ga[c] + p.vsab * gb[c]) * f;
    h[3 + c] = (2.0 * p.vsbb * gb[c] + p.vsab * ga[c]) * f;
  }
  return p.e;
}

}  // namespace ldft
