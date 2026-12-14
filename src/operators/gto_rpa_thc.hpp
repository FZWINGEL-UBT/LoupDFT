// Layer 3 (operators): Unified O(N^4)/O(N^3) GPU molecular correlation engine using AO-level
// Least-Squares Tensor Hypercontraction (AO-LS-THC), contour-shifted sigma^2-Laplace decoupling,
// and O(N)-sparse short-range core Z_sr for TenXC v6 (energies, smooth gradients, and GIAO NMR).
//
// Scaling summary (all THC paths strictly O(N^2) VRAM, zero B_{P,ia} materialized):
//   1. df_sigma2_os_mp2[_uks]:   O(N_t N_aux^2 N_o N_v) = O(N^4) contour-shifted sigma^2-OS-MP2 on GtoDf.
//   2. thc_lr_rpa_xring[_uks]:   O(N_w N_mu^3) = O(N^3) LR-dRPA + O(R_tot N_o N_mu (N_v + N_mu)) = O(N^4)
//                                LR-AC-SOSEX / LR-AXK Piece 2 (zero tau-grid!) + O(N_tau N_o N_v N_mu^2) = O(N^4)
//                                1-occ-explicit LR-EX2 Piece 1 (exact <1e-12 Ha 1-e Theorem 2 cancellation).
//   3. thc_sr_cross_mp2[_uks]:   O(N_t N_mu^3) = O(N^3) OS-MP2 difference + strict O(N_t C_sr N_mu^3) = O(N^3)
//                                sparse-Z_sr `sr_cross` SS-MP2-X difference (holds in metals & 3d-TMs!).
//   4. thc_drpa_grad_dz[_uks]:   O(N^3) LR-dRPA + O(N^4) AC-SOSEX/AXK smooth C^inf gradient density builder
//                                (dZ_lr, P0_oo, P0_vv, dX_ao) for GtoThc::grad_pullback_lr + tenxc_grad.py.
//   5. thc_nmr_response[_uks]:   O(N^3) Theorem-3 AO-LS-THC GIAO magnetic response kernel using GtoThc::eval_mo_mag.
//
// References:
// - LS-THC: R. M. Parrish, E. G. Hohenstein, T. J. Martinez & C. D. Sherrill,
//   J. Chem. Phys. 137, 224106 (2012); J. Chem. Phys. 138, 194107 (2013).
// - THC-MP2 & analytic gradients: C. Song & T. J. Martinez,
//   J. Chem. Phys. 144, 174111 (2016); J. Chem. Phys. 147, 161723 (2017).
// - O(N^4) THC exchange-MP2 / SOSEX: J. Lee, L. Lin & M. Head-Gordon,
//   J. Chem. Theory Comput. 16, 243 (2020).
// - RI-dRPA: H. Eshuis, J. Yarkony & F. Furche, J. Chem. Phys. 132, 234114 (2010).
// - AC-SOSEX: G. Jansen, R.-F. Liu & J. G. Angyan, J. Chem. Phys. 133, 174106 (2010).
// - AXK: J. E. Bates & F. Furche, J. Chem. Phys. 139, 171103 (2013).
// - kappa-MP2: J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018).
// - sigma^2-MP2: J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon,
//   J. Phys. Chem. Lett. 12, 12084 (2021).
// - Contour-shifted exponential sums: D. Braess & W. Hackbusch, IMA J. Numer. Anal. 25, 685 (2005);
//   G. Beylkin & L. Monzon, Appl. Comput. Harmon. Anal. 19, 17 (2005).
// - Minimax (tau, i*omega) grids: M. Kaltak & G. Kresse, Phys. Rev. B 101, 205145 (2020);
//   M. Azizi et al. (GreenX), J. Open Source Softw. 8, 5570 (2023).
// - Analytic RI-dRPA gradients: A. M. Burow, J. E. Bates, F. Furche & H. Eshuis,
//   J. Chem. Theory Comput. 10, 180 (2014).
// - GIAO correlated NMR: J. Gauss, J. Chem. Phys. 99, 3629 (1993);
//   S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012).
#pragma once

#include "operators/gto_df.hpp"
#include "operators/gto_rpa.hpp"
#include "operators/gto_thc.hpp"

namespace ldft::gto {

// -----------------------------------------------------------------------------
// 1. Direct DF Contour-Shifted O(N^4) Regularized OS-MP2 (no THC needed)
// -----------------------------------------------------------------------------
// Evaluates E_OS = -sum_{i,j,a,b} w_reg(Delta_ia + Delta_jb) |(ia|jb)|^2 directly on GtoDf
// in O(N_t N_aux^2 N_o N_v) = O(N^4) using:
//   - reg.kind == 2 (sigma^2 p=1): 22 real + 6 complex conjugate contour nodes (sigma2_p1_nodes)
//   - reg.kind == 3 (sigma^2 p=2): 44 real + 12 complex conjugate contour nodes (sigma2_p2_nodes)
//   - reg.kind == 1 (kappa-MP2):   piecewise Gauss-Legendre on [0, kappa] - [kappa, 2*kappa]
//   - reg.kind == 0 (1/D):         minimax Laplace nodes (minimax_grid)
// Host pointers: co (nao x nocc col-major), cv (nao x nvirt col-major), eps_o (nocc), eps_v (nvirt).
double df_sigma2_os_mp2(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt,
                        const double* eps_o, const double* eps_v, RpaReg reg, bool use_f32 = true,
                        const RpaDistribution* dist = nullptr);

// Unrestricted spin-polarized O(N^4) contour-shifted regularized OS-MP2 on GtoDf.
// Returns exact 0.0 when nocca == 0 or noccb == 0 (e.g. 1-electron H / H2+).
double df_sigma2_os_mp2_uks(const GtoDf& df,
                            const double* co_a, int nocca, const double* cv_a, int nvirta,
                            const double* eps_oa, const double* eps_va,
                            const double* co_b, int noccb, const double* cv_b, int nvirtb,
                            const double* eps_ob, const double* eps_vb,
                            RpaReg reg, bool use_f32 = true,
                            const RpaDistribution* dist = nullptr);

// -----------------------------------------------------------------------------
// 2. Unified AO-LS-THC O(N^3) LR-dRPA + O(N^4) LR-AC-SOSEX / AXK (RKS & UKS)
// -----------------------------------------------------------------------------
// Strictly O(N^2) VRAM (zero B_{P,ia} materialized):
//   xring_mode: 0 = LR-dRPA only (+ free ec_os_mp2 for RKS),
//               1 = LR-dRPA + LR-AC-SOSEX (Theorem 2 exact 1-e cancellation < 1e-12 Ha),
//               2 = LR-dRPA + LR-AXK.
// Host pointers: co, cv (col-major), eps_o, eps_v, omegas, weights.
RpaResult thc_lr_rpa_xring(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt,
                           const double* eps_o, const double* eps_v, const double* omegas,
                           const double* weights, int nomega, double spin_factor = 2.0,
                           int xring_mode = 1, bool use_f32 = true,
                           const RpaDistribution* dist = nullptr);

// Unrestricted spin-polarized AO-LS-THC O(N^3) LR-dRPA + O(N^4) LR-AC-SOSEX / AXK.
// Either spin channel may have nocc == 0 (exact 1-electron H atom cancellation < 1e-12 Ha for xring_mode == 1).
RpaResult thc_lr_rpa_xring_uks(const GtoThc& thc,
                               const double* co_a, int nocca, const double* cv_a, int nvirta,
                               const double* eps_oa, const double* eps_va,
                               const double* co_b, int noccb, const double* cv_b, int nvirtb,
                               const double* eps_ob, const double* eps_vb,
                               const double* omegas, const double* weights, int nomega,
                               int xring_mode = 1, bool use_f32 = true,
                               const RpaDistribution* dist = nullptr);

// -----------------------------------------------------------------------------
// 3. Unified AO-LS-THC O(N^3) OS-MP2 + Strict O(N^3) Sparse-Z_sr `sr_cross` SS-MP2-X
// -----------------------------------------------------------------------------
// Returns direct difference matching TenXC v6 `sr_cross`:
//   res.ec_os_mp2 = E_OS(full) - E_OS(lr)
//   res.ec_ss_mp2 = E_SS(full) - E_SS(lr)
// Supports all RpaReg::kind in {0 (1/D), 1 (kappa), 2 (sigma^2 p=1), 3 (sigma^2 p=2)} with
// Fermi-level energy shift and O(N)-sparse Z_sr pair tiling (strict O(N_t C_sr N_mu^3) = O(N^3)).
RpaResult thc_sr_cross_mp2(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt,
                           const double* eps_o, const double* eps_v, RpaReg reg,
                           double spin_factor = 2.0, bool use_f32 = true,
                           const RpaDistribution* dist = nullptr);

// Unrestricted spin-polarized AO-LS-THC `sr_cross` OS + SS MP2 difference.
// Exact E_OS = 0 and E_SS = 0 on 1-electron systems (noccb == 0, nocca == 1).
RpaResult thc_sr_cross_mp2_uks(const GtoThc& thc,
                               const double* co_a, int nocca, const double* cv_a, int nvirta,
                               const double* eps_oa, const double* eps_va,
                               const double* co_b, int noccb, const double* cv_b, int nvirtb,
                               const double* eps_ob, const double* eps_vb,
                               RpaReg reg, bool use_f32 = true,
                               const RpaDistribution* dist = nullptr);

// -----------------------------------------------------------------------------
// 4. THC Smooth Gradient Density Builder & Theorem-3 GIAO NMR Magnetic Response
// -----------------------------------------------------------------------------
// Computes ground-state LR-dRPA (xring_mode == 0, O(N^3)) or LR-dRPA + AC-SOSEX / AXK
// (xring_mode == 1 / 2, O(N^4)) correlation energy and smooth derivatives:
//   - d_dz_lr: device nmu x nmu col-major symmetric dE_c / dZ_lr (overwritten; ready for
//              GtoThc::grad_pullback_lr(d_dz_lr, d_e_bar, d_x_bar); may be nullptr).
//   - p0_oo:   host nocc x nocc C-contiguous symmetric unrelaxed 1-RDM block (overwritten; may be nullptr).
//   - p0_vv:   host nvirt x nvirt C-contiguous symmetric unrelaxed 1-RDM block (overwritten; may be nullptr).
//   - d_dx_ao: optional device nao x nmu col-major explicit dE_c / dX_ao (overwritten; may be nullptr).
RpaResult thc_drpa_grad_dz(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt,
                           const double* eps_o, const double* eps_v, const double* omegas,
                           const double* weights, int nomega, double spin_factor = 2.0,
                           int xring_mode = 0, double* d_dz_lr = nullptr,
                           double* p0_oo = nullptr, double* p0_vv = nullptr,
                           double* d_dx_ao = nullptr);

// Unrestricted spin-polarized THC gradient density builder (O(N^3) dRPA, O(N^4) AC-SOSEX/AXK).
RpaResult thc_drpa_grad_dz_uks(const GtoThc& thc,
                               const double* co_a, int nocca, const double* cv_a, int nvirta,
                               const double* eps_oa, const double* eps_va,
                               const double* co_b, int noccb, const double* cv_b, int nvirtb,
                               const double* eps_ob, const double* eps_vb,
                               const double* omegas, const double* weights, int nomega,
                               int xring_mode = 0, double* d_dz_lr = nullptr,
                               double* p0_oo_a = nullptr, double* p0_vv_a = nullptr,
                               double* p0_oo_b = nullptr, double* p0_vv_b = nullptr,
                               double* d_dx_ao = nullptr);

// Theorem-3 O(N^3) AO-LS-THC exact Casida/ACFD LR-dRPA GIAO magnetic response kernel (RKS).
// Uses thc.eval_mo_mag (requires thc.has_mag() when need_mag == true) to factor the first-order
// GIAO 3-index tensor without 3-center GIAO integrals or O(N_aux N_o N_v) buffers:
//   B^(1),d_{P,ia} = sum_g Theta_{P,g} [ (X_mag_o^d - X1_o^d)_{ig} X_{v,ag}
//                                       + X_{o,ig} (-X_mag_v^d + X1_v^d)_{ag} ].
// Inputs (host):
//   co (nao x nocc col-major), cv (nao x nvirt col-major), eps_o (nocc), eps_v (nvirt),
//   c1_o (optional 3 x nao x nocc col-major blocks, nullptr if zero),
//   c1_v (optional 3 x nao x nvirt col-major blocks, nullptr if zero),
//   f1_oo (optional 3 x nocc x nocc C-order antisymmetric, nullptr if zero),
//   f1_vv (optional 3 x nvirt x nvirt C-order antisymmetric, nullptr if zero),
//   omegas, weights (nomega).
// Outputs (all overwritten; any may be nullptr if not requested):
//   p0_oo (host nocc x nocc C-order sym), p0_vv (host nvirt x nvirt C-order sym),
//   p1_oo (host 3 x nocc x nocc C-order antisym), p1_vv (host 3 x nvirt x nvirt C-order antisym),
//   d_dz0_lr (device nmu x nmu col-major sym), d_dz1_lr (device 3 x nmu x nmu col-major antisym),
//   d_dx0_ao (device nao x nmu col-major), d_dx1_ao (device 3 x nao x nmu col-major),
//   d_dx1_mag_ao (device 3 x nao x nmu col-major).
void thc_nmr_response(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt,
                      const double* eps_o, const double* eps_v,
                      const double* c1_o, const double* c1_v,
                      const double* f1_oo, const double* f1_vv,
                      const double* omegas, const double* weights, int nomega,
                      double spin_factor = 2.0, bool need_mag = true,
                      double* p0_oo = nullptr, double* p0_vv = nullptr,
                      double* p1_oo = nullptr, double* p1_vv = nullptr,
                      double* d_dz0_lr = nullptr, double* d_dz1_lr = nullptr,
                      double* d_dx0_ao = nullptr, double* d_dx1_ao = nullptr,
                      double* d_dx1_mag_ao = nullptr);

// Unrestricted spin-polarized Theorem-3 O(N^3) AO-LS-THC LR-dRPA GIAO magnetic response kernel.
void thc_nmr_response_uks(const GtoThc& thc,
                          const double* co_a, int nocca, const double* cv_a, int nvirta,
                          const double* eps_oa, const double* eps_va,
                          const double* c1_oa, const double* c1_va,
                          const double* f1_ooa, const double* f1_vva,
                          const double* co_b, int noccb, const double* cv_b, int nvirtb,
                          const double* eps_ob, const double* eps_vb,
                          const double* c1_ob, const double* c1_vb,
                          const double* f1_oob, const double* f1_vvb,
                          const double* omegas, const double* weights, int nomega,
                          bool need_mag = true,
                          double* p0_oo_a = nullptr, double* p0_vv_a = nullptr,
                          double* p0_oo_b = nullptr, double* p0_vv_b = nullptr,
                          double* p1_oo_a = nullptr, double* p1_vv_a = nullptr,
                          double* p1_oo_b = nullptr, double* p1_vv_b = nullptr,
                          double* d_dz0_lr = nullptr, double* d_dz1_lr = nullptr,
                          double* d_dx0_ao = nullptr, double* d_dx1_ao = nullptr,
                          double* d_dx1_mag_ao = nullptr);

}  // namespace ldft::gto
