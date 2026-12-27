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
// - Smooth AO-LS-THC analytic nuclear gradients & Theorem-3 GIAO magnetic pullback:
//   R. M. Parrish, E. G. Hohenstein, T. J. Martinez & C. D. Sherrill, J. Chem. Phys. 137, 224106 (2012);
//   C. Song & T. J. Martinez, J. Chem. Phys. 147, 161723 (2017).
#pragma once

#include "operators/gto_dyson_rpa.hpp"
#include "operators/gto_thc.hpp"

namespace ldft::gto {

// Optional fused RI projection. C' has three column-major blocks. The
// Lagrangian blocks are row-major (nv,nocc) and (noc,ncore), as in GtoDf.
struct V10NmrProjection {
  const double* c1;
  const double* centres;
  double *l0_ai, *l1_ai, *l0_ic, *l1_ic;
};

struct V7NmrOpts {
  double omega_lo = 0.45;
  double omega_hi = 2.60;
  double c_mr_os = 0.65;
  double mr_eta = 0.0;  // v9 Log-RPA deformation; zero uses the unmodified v8 path.
  double sigma2 = 4.0;  // > 0: 28-node contour sigma^2-Laplace OS-MP2_diff weighted by c_mr_os;
                        // < 0: zero-sigma^2 MR-OS-Ring dRPA(alpha*V_mr, Pi) - 2*dRPA(0.5*alpha*V_mr, Pi), alpha=-sigma2
  int fxc_mode = kDysonIsoPgg;
  double pgg_rho_cut = 1e-6;
  int ralda_mode = 0;  // 0: K_+ = L_K L_K^T (legacy v7.1 N_lam=0 Daleckii-Krein control);
                       // 1: exact unfloored neutral-X Gauss-Legendre lambda in [0,1] (zero raw-K floor);
                       // 2: unified C^inf shifted-SiLU smooth-X spectral response matching dyson_f_scalar identically
  bool include_dyson = true;
  bool include_mros = true;
  bool need_mag = true;
  bool common_window = false;  // Opt in only on the restricted single-pack J handle.
  const V10NmrProjection* projection = nullptr;
  int ozaki_slices = 0;
  int mr_mode = kMrLegacy;  // kMrLegacy (0): legacy sigma2 convention;
                            // kMrRingDiff (3): v7.2 c*[R_OS(V_hi) - R_OS(V_lo)];
                            // kMrLogRpa (4): v8 Log-RPA OS-MR (sigma2 carries mr_beta > 0)
  double v_rank_thr = 0.0;  // optional exact V_lo/V_hi eigenvalue cutoff (0 = full rank)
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
//   m_k_aux   : C-order (naux, naux) symmetric exact dE_dyson/dK_aux (optional, nullptr to skip)
void v7_nmr_response_rks(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eo_act, const double* ev, const double* b0_ia,
                         const double* b1_ia, const double* f1_oo_act, const double* f1_vv, const double* points,
                         int npoints, const double* omegas, const double* weights, int nomega,
                         const V7NmrOpts& opts, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo,
                         double* p1_vv, double* gam1, double* m_v_lo, double* m_v_hi, double* out_e,
                         double* m_k_aux = nullptr, double* out_e_omega = nullptr, double* out_de_dw = nullptr);

// Strict O(N^3)-time, O(N^2)-VRAM AO-LS-THC analytic response engine for TenXC v7 (closed-shell RKS).
// Supports BOTH smooth C^inf analytic nuclear gradients (opts.need_mag == false, Song & Martinez, JCP 147, 161723 (2017))
// and Theorem-3 GIAO NMR pullback (opts.need_mag == true, requires thc_j.has_mag() == true) without materializing
// B_{P,ia}, B^{(1)}_{P,ia}, Gamma^{(0)}, or Gamma^{(1)}!
//
// Host buffer layouts:
//   co_full        : col-major (nao, nocc_full)
//   cv             : col-major (nao, nvirt)
//   eo_act         : length noc = nocc_full - ncore
//   ev             : length nvirt
//   c1_full        : 3 x col-major (nao, nao) magnetic C^(1) blocks [required when opts.need_mag]
//   f1_oo_act      : C-order (3, noc, noc) antisymmetric [required when opts.need_mag]
//   f1_vv          : C-order (3, nvirt, nvirt) antisymmetric [required when opts.need_mag]
//   points         : C-order (npoints, 4) Dyson PGG Becke grid [needed when include_dyson && fxc_mode != kDysonDrpa]
//   omegas,weights : length nomega imaginary frequency quadrature
//   thc_owner..ao_atom : optional THC grid nuclear-gradient metadata [required only if grad_thc_atoms != nullptr]
//
// Outputs (all non-null buffers are zeroed on entry):
//   p0_oo (noc x noc C-order sym), p0_vv (nv x nv C-order sym),
//   l0_ai (nv x nocc_full C-order), l0_ic (noc x ncore C-order),
//   x_oo_act (noc x noc C-order), y_ov (nocc_full x nv C-order), y_vv (nv x nv C-order),
//   p1_oo (3 x noc x noc C-order antisym), p1_vv (3 x nv x nv C-order antisym),
//   l1_ai (3 x nv x nocc_full C-order), l1_ic (3 x noc x ncore C-order),
//   m_v_lo, m_v_hi, m_k_aux, l_j_aux (naux x naux C-order sym),
//   grad_df_ao (nao x 3 C-order), grad_df_aux (naux_raw x 3 C-order),
//   grad_thc_atoms (natm x 3 C-order), out_e (length 4).
void thc_v7_response_rks(const GtoDf& df_j, const GtoThc& thc_j, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eo_act, const double* ev, const double* c1_full,
                         const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                         const double* omegas, const double* weights, int nomega, const V7NmrOpts& opts,
                         const int* thc_owner, const double* thc_vol, int natm, const double* atoms, const int* ao_atom,
                         double* p0_oo, double* p0_vv, double* l0_ai, double* l0_ic, double* x_oo_act, double* y_ov,
                         double* y_vv, double* p1_oo, double* p1_vv, double* l1_ai, double* l1_ic, double* m_v_lo,
                         double* m_v_hi, double* m_k_aux, double* l_j_aux, double* grad_df_ao, double* grad_df_aux,
                         double* grad_thc_atoms, double* out_e, double* out_e_omega = nullptr,
                         double* out_de_dw = nullptr);

}  // namespace ldft::gto
