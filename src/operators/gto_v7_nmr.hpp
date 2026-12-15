// Layer 3 (operators): Native GPU O(N^3)/O(N^4) analytic GIAO NMR & nuclear-gradient response
// engine for TenXC v7 (LR-ph-Dyson RPA + F_xc and 28-node contour-shifted sigma^2-Laplace MR,OS-MP2).
//
// References:
// - Analytic-Nlam=0 Dyson LR-RPA + F_xc and rALDA kernel floor:
//   M. Petersilka, U. J. Gossmann & E. K. U. Gross, Phys. Rev. Lett. 76, 1212 (1996);
//   T. Olsen & K. S. Thygesen, Phys. Rev. B 86, 081103(R) (2012).
// - Non-canonical symmetric-gauge GIAO-MP2 & RI-dRPA magnetic response:
//   J. Gauss, J. Chem. Phys. 99, 3629 (1993);
//   S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012);
//   A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014).
// - sigma^2-regularized opposite-spin MP2 and contour-shifted Laplace quadrature:
//   J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021);
//   D. Braess & W. Hackbusch, IMA J. Numer. Anal. 25, 685 (2005);
//   G. Beylkin & L. Monzon, Appl. Comput. Harmon. Anal. 19, 17 (2005).
// - Daleckii-Krein spectral Frechet derivatives for degenerate orbitals / auxiliary modes:
//   Yu. L. Daleckii & S. G. Krein, Usp. Mat. Nauk 11, 13 (1956).
#pragma once

#include "operators/gto_dyson_rpa.hpp"

namespace ldft::gto {

struct V7NmrOpts {
  double omega_lo = 0.45;
  double omega_hi = 2.60;
  double c_mr_os = 0.65;
  double sigma2 = 4.0;  // > 0: 28-node contour sigma^2-Laplace OS-MP2_diff weighted by c_mr_os;
                        // < 0: zero-sigma^2 MR-OS-Ring dRPA(alpha*V_mr, Pi) - 2*dRPA(0.5*alpha*V_mr, Pi), alpha=-sigma2
  int fxc_mode = kDysonIsoPgg;
  double pgg_rho_cut = 1e-6;
  int ralda_mode = 0;  // 0: K_+ = L_K L_K^T (N_lam=0 Daleckii-Krein matching loup_parquet_nmr.py);
                       // 1: exact unfloored neutral-X Gauss-Legendre lambda in [0,1] (zero raw-K floor)
  bool include_dyson = true;
  bool include_mros = true;
  bool need_mag = true;
  int ozaki_slices = 0;
  int mr_mode = kMrLegacy;  // kMrLegacy (0): legacy sigma2 convention; kMrRingDiff (3): v8 c*[R_OS(V_hi) - R_OS(V_lo)]
};

// Exact closed-shell RKS GPU TenXC v7 post-SCF response using ONLY the existing Coulomb-metric fit_j (omega == 0):
//   Part A: Exact 2-index GPU LR-ph-Dyson RPA (+ F_xc) Casida/ACFD response at omega_lo, optionally fused in the
//           same frequency loop with zero-sigma^2 MR-OS-Ring (when opts.include_mros && opts.sigma2 < 0.0).
//   Part B: Exact 2-index GPU 28-node contour-shifted sigma^2-Laplace-Casida OS-MP2(omega_hi) - OS-MP2(omega_lo)
//           weighted by opts.c_mr_os in ONE fused pass reusing A0/A1/X0/X1 for both V_hi and V_lo (opts.sigma2 > 0).
//
// Host buffer layouts (matching loupdft/tenxc_nmr.py):
//   co_full   : col-major (nao, nocc_full) — all occupied MOs for ground-state rho, w_iso, gamma
//   cv        : col-major (nao, nvirt)
//   eo_act    : length noc = nocc_full - ncore
//   ev        : length nvirt
//   b0_ia     : C-order (naux, noc, nvirt), optional (nullptr -> built on GPU from df_j.mo_ov_tensor)
//   b1_ia     : C-order (3, naux, noc, nvirt), required when opts.need_mag == true
//   f1_oo_act : C-order (3, noc, noc) antisymmetric, required when opts.need_mag == true
//   f1_vv     : C-order (3, nvirt, nvirt) antisymmetric, required when opts.need_mag == true
//   points    : C-order (npoints, 4) [x, y, z, w] Becke grid (needed when include_dyson && fxc_mode != kDysonDrpa)
//   omegas    : length nomega imaginary frequency nodes (> 0)
//   weights   : length nomega imaginary frequency weights
//
// Outputs (all non-null buffers are zeroed on entry):
//   p0_oo     : C-order (noc, noc) symmetric
//   p0_vv     : C-order (nvirt, nvirt) symmetric
//   gam0      : C-order (naux, noc, nvirt)
//   p1_oo     : C-order (3, noc, noc) antisymmetric (written when opts.need_mag && non-null)
//   p1_vv     : C-order (3, nvirt, nvirt) antisymmetric (written when opts.need_mag && non-null)
//   gam1      : C-order (3, naux, noc, nvirt) (written when opts.need_mag && non-null)
//   m_v_lo    : C-order (naux, naux) symmetric exact dE_tot/dV_lo (optional, nullptr to skip)
//   m_v_hi    : C-order (naux, naux) symmetric exact dE_tot/dV_hi (optional, nullptr to skip)
//   out_e     : optional length-4 array {ec_dyson, ec_mr_os, ec_os_hi, ec_os_lo} (ec_mr_os unweighted)
void v7_nmr_response_rks(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eo_act, const double* ev, const double* b0_ia,
                         const double* b1_ia, const double* f1_oo_act, const double* f1_vv, const double* points,
                         int npoints, const double* omegas, const double* weights, int nomega,
                         const V7NmrOpts& opts, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo,
                         double* p1_vv, double* gam1, double* m_v_lo, double* m_v_hi, double* out_e);

}  // namespace ldft::gto
