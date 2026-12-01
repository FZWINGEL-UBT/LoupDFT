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

// The kernels' tau is floored smoothly at a small fraction of the uniform gas's, t0 = kXcTauFloor tau_unif(rho):
// tau_eff = tau above t0, t0 exp(tau / t0 - 1) below (continuous with its first derivative, positive). A
// physical tau is far above t0 (tau / tau_unif = alpha + 5 s^2 / 3); the floor acts where a Fourier series
// ripples below zero: a meta-GGA's core tau at a density cutoff that does not resolve it (the JTH PAW cores
// need 43 to 63 Ha for theirs), or a mixed tau. A hard clamp at zero there made the energy rough in the atoms'
// positions (LiF at 20 Ha: finite differences that never settled, forces 1.5e-4 Ha/Bohr off; 30 Nov 2026).
// c_unif: tau_unif = c_unif rho^(5/3) of the density the tau belongs to (a spin's or the total). Returns
// tau_eff and its derivatives with respect to tau and rho.
constexpr double kXcTauFloor = 1e-4;

template <class R>
LDFT_HD inline R xc_tau_floor(R rho, R tau, R c_unif, R& dtau, R& drho) {
  const R t0 = R(kXcTauFloor) * c_unif * (rho > R(0) ? pow(rho, R(5) / R(3)) : R(0));
  if (tau >= t0) {
    dtau = R(1);
    drho = R(0);
    return tau;
  }
  if (!(t0 > R(1e-300))) {
    dtau = R(0);
    drho = R(0);
    return R(0);
  }
  const R u = tau / t0;
  const R ex = exp(u - R(1));
  dtau = ex;
  drho = (R(5) / R(3)) * (t0 / rho) * ex * (R(1) - u);
  return t0 * ex;
}

// The von Weizsaecker bound: tau >= tau_W = |grad rho|^2 / (8 rho) holds for any set of orbitals, but not for a
// tau that misses part of the density: under ultrasoft and PAW data sets the grid's rho carries the augmentation
// (or compensation) charge and its tau does not, and a model core's tau need not bound its rho. There z =
// tau_W / tau exceeds 1 (alpha < 0), where r2SCAN's interpolation, a polynomial in alpha, runs off: r2SCAN on
// PAW Si2 stalled the direct minimisation at |G| = 2e-4 and its SCF lost the rank of its block (1 Dec 2026).
// VASP regularises z smoothly towards 2 (Sun, Marsman et al., PRB 84, 035117 (2011), Eq. 19: z_reg = z / (1 +
// (z / 2)^12)^(1/12)); that moves tau by 2e-5 of itself at z = 1 already (3.8e-4 of the r2SCAN energy density
// against Libxc at points that keep the bound), and a bound on z does not bound alpha = (tau - tau_W) /
// tau_unif where tau_W >> tau_unif (z <= 3 still blew up PAW Si2's SCF). Here alpha itself is regularised
// below -a0: alpha_reg = alpha for alpha >= -a0, -a0 + c tanh((alpha + a0) / c) below (a0 = kXcAlphaKnee, c =
// kXcAlphaFloor; equal with its first and second derivatives at the knee, never below -a0 - c), i.e. tau_reg =
// tau_W + tau_unif alpha_reg. It is on (xc_point's areg) for the grids of ultrasoft and PAW data sets and in
// the PAW spheres, where the same kernel makes the change cancel for a complete set of partial waves; off for
// norm-conserving cells, whose tails and unresolved core taus dip below tau_W too: there it changed LiF with
// r2SCAN at 14 Ha (a k-window SCF that no longer converged, a phonon symmetry check that failed) and stopped
// H2's v_tau from diverging, even from a knee at -0.5. tu: tau_unif of the density the tau belongs to. Returns
// tau_reg and its derivatives with respect to tau, tau_W and tau_unif.
// a0 = 0, c = 1 (1 Dec 2026): PAW Si2 with r2SCAN and no core tau converges its SCF in 68 steps (with c = 0.1 it
// wandered for 300; the direct minimisation converged either way). Without the cores' tau such a cell's energy
// depends on c (Si2: -50.654 Ha at 1, -49.790 at 0.1): much of it then lies where alpha < 0. With the cores'
// tau (the default) Si2 moved by 1e-6 Ha against no regularisation.
constexpr double kXcAlphaKnee = 0.0;
constexpr double kXcAlphaFloor = 1.0;

template <class R>
LDFT_HD inline R xc_tau_alpha_reg(R tau, R tw, R tu, R& dtau, R& dtw, R& dtu) {
  dtau = R(1);
  dtw = R(0);
  dtu = R(0);
  if (!(tw > R(0)) || !(tu > R(0))) return tau;
  const R a = (tau - tw) / tu, a0 = R(kXcAlphaKnee);
  if (a >= -a0) return tau;
  const R c = R(kXcAlphaFloor);
  const R th = tanh((a + a0) / c);
  const R s2 = R(1) - th * th;
  const R ar = -a0 + c * th;
  dtau = s2;
  dtw = R(1) - s2;
  dtu = ar - a * s2;
  return tw + tu * ar;
}

template <class R>
LDFT_HD inline XcPointT<R> xc_point(int id, R ra, R rb, R saa, R sab, R sbb, R ta = R(0), R tb = R(0),
                                    bool areg = false) {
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
  // (each spin's tau floored at its own uniform gas's: (3/10) (6 pi^2)^(2/3) rho_s^(5/3))
  R dta = R(1), dtb = R(1), dra = R(0), drb = R(0), dsa = R(0), dsb = R(0);
  if (mgga) {
    const R c6 = R(0.3) * pow(R(6) * R(3.14159265358979323846) * R(3.14159265358979323846), R(2) / R(3));
    ta = xc_tau_floor(ra, ta, c6, dta, dra);
    tb = xc_tau_floor(rb, tb, c6, dtb, drb);
    // each spin's alpha regularised (xc_tau_alpha_reg; areg): d tau / d (tau, rho, sigma_ss)
    auto vw = [&](R rs, R ss, R& t, R& dt, R& dr, R& ds) {
      if (!areg || !(rs > R(0))) return;
      const R tw = ss / (R(8) * rs), tu = c6 * pow(rs, R(5) / R(3));
      R kt, kw, ku;
      t = xc_tau_alpha_reg(t, tw, tu, kt, kw, ku);
      dt *= kt;
      dr = dr * kt - kw * tw / rs + ku * (R(5) / R(3)) * tu / rs;
      ds = kw / (R(8) * rs);
    };
    vw(ra, saa, ta, dta, dra, dsa);
    vw(rb, sbb, tb, dtb, drb, dsb);
  }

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
  if (mgga) {
    p.vra += p.vta * dra;
    p.vrb += p.vtb * drb;
    p.vsaa += p.vta * dsa;
    p.vsbb += p.vtb * dsb;
    p.vta *= dta;
    p.vtb *= dtb;
  }
  return p;
}

// xc_point(id, rho/2, rho/2, sigma/4, sigma/4, sigma/4, tau/2, tau/2) from the total density, its
// sigma = |grad rho|^2 and its tau. The derivatives come back in xc_point's layout (with respect to the spin
// quantities, the two spins' equal).
template <class R>
LDFT_HD inline XcPointT<R> xc_point_unpolarised(int id, R rho, R sigma, R tau = R(0), bool areg = false) {
  constexpr bool dbl = std::is_same_v<R, double>;
  XcPointT<R> p{R(0), R(0), R(0), R(0), R(0), R(0), R(0), R(0)};
  const bool gga = xc_is_gga(id), mgga = xc_is_mgga(id);
  if (rho <= (mgga ? R(kXcMggaDensityThreshold) : R(kXcDensityThreshold)) || (!dbl && mgga)) return p;
  if (sigma < R(0)) sigma = R(0);
  R dtt = R(1), dtr = R(0), dts = R(0);
  if (mgga) {
    const R c3 = R(0.3) * pow(R(3) * R(3.14159265358979323846) * R(3.14159265358979323846), R(2) / R(3));
    tau = xc_tau_floor(rho, tau, c3, dtt, dtr);
    if (areg) {  // (xc_point's per-spin regularisation: homogeneous of degree one, so the total's takes it)
      const R tw = sigma / (R(8) * rho), tu = c3 * pow(rho, R(5) / R(3));
      R kt, kw, ku;
      tau = xc_tau_alpha_reg(tau, tw, tu, kt, kw, ku);
      dtt *= kt;
      dtr = dtr * kt - kw * tw / rho + ku * (R(5) / R(3)) * tu / rho;
      dts = kw / (R(4) * rho);  // d tau / d sigma_aa with sigma_aa = sigma / 4, as xc_point has it per spin
    }
  }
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
  if (mgga) {
    p.vra = p.vrb = p.vra + p.vta * dtr;
    p.vsaa = p.vsbb = p.vsaa + p.vta * dts;
    p.vta = p.vtb = p.vta * dtt;
  }
  return p;
}

}  // namespace ldft
