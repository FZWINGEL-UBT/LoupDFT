// Layer 3 (operators): GPU analytic correlated GIAO-TenXC NMR response kernels
// (exact Casida/ACFD RI-dRPA, LR-AC-SOSEX / LR-AXK, and arbitrary-regularizer SCS-RI-MP2, RKS & UKS).
//
// References:
// - Non-canonical symmetric-gauge GIAO-MP2 magnetic response:
//   J. Gauss, J. Chem. Phys. 99, 3629 (1993).
// - RI/DF GIAO-MP2 response:
//   S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012).
// - Analytic RI-dRPA relaxed density and 3-index response (Sylvester / frequency integration):
//   A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014).
// - AC-SOSEX (exact all-order 1-electron self-correlation cancellation):
//   G. Jansen, R.-F. Liu & J. G. Angyan, J. Chem. Phys. 133, 174106 (2010).
// - AXK (Approximate Exchange Kernel):
//   J. E. Bates & F. Furche, J. Chem. Phys. 139, 171103 (2013).
// - GIAO double-hybrid DFT nuclear magnetic shielding:
//   G. L. Stoychev, A. A. Auer & F. Neese, J. Chem. Theory Comput. 14, 4756 (2018).
// - kappa-regularized and sigma^2-regularized MP2:
//   J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018);
//   J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021).
// - Custom 8-slice INT8 Ozaki-I FP64 GEMM emulation on consumer GPUs:
//   K. Ozaki, T. Ogita, S. Oishi & S. M. Rump, Numer. Algorithms 59, 95 (2012).
#pragma once

#include "core/device.hpp"
#include "operators/gto_rpa.hpp"

namespace ldft::gto {

// Regularizer kind for MP2 NMR response (matches RpaReg in gto_rpa.hpp):
//   0 = none:      w(D) = 1 / D
//   1 = kappa:     w(D) = (1 - exp(-kappa * D))^2 / D
//   2 = sigma2_p1: w(D) = (1 - exp(-sigma * D^2)) / D
//   3 = sigma2_p2: w(D) = (1 - exp(-sigma * D^2))^2 / D
enum NmrMp2RegMode : int {
  kNmrMp2RegNone = 0,
  kNmrMp2RegKappa = 1,
  kNmrMp2RegSigma2P1 = 2,
  kNmrMp2RegSigma2P2 = 3,
};

// Exchange-ring mode for dRPA NMR response:
//   0  = dRPA only
//   1  = dRPA + full LR-AC-SOSEX (bare unregularized EX2 Piece 1 + screened -Delta M_SOSEX Piece 2)
//   2  = dRPA + full LR-AXK      (bare unregularized EX2 Piece 1 + screened -Delta M_AXK Piece 2)
//   11 = dRPA + LR-AC-SOSEX Piece 2 only (when caller folds Piece 1 into unregularized LR-MP2)
//   12 = dRPA + LR-AXK Piece 2 only      (when caller folds Piece 1 into unregularized LR-MP2)
enum NmrXringMode : int {
  kNmrXringNone = 0,
  kNmrXringSosex = 1,
  kNmrXringAxk = 2,
  kNmrXringSosexPiece2 = 11,
  kNmrXringAxkPiece2 = 12,
};

// Legacy backward-compatible RKS RI-dRPA NMR response (complex_rpa_mode=0, xring_mode=0, need_mag=true).
void drpa_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                       const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                       const double* omegas, const double* weights, int nomega, double* p0_oo, double* p0_vv,
                       double* gam0, double* p1_oo, double* p1_vv, double* gam1);

// Extended RKS RI-dRPA / LR-AC-SOSEX / LR-AXK ground-state and first-order magnetic NMR response.
//
// complex_rpa_mode:
//   0 = legacy Hermitized polarizability Pi^Her = B^H chi_0^even B (TenXC.v4 compatibility)
//   1 = exact Casida/ACFD polarizability Pi^exact = 2 s Re[B^H (Delta - i w I)^-1 B] (TenXC.v6 default;
//       required for xring_mode != 0)
// xring_mode: 0 (dRPA), 1 (dRPA+AC-SOSEX), 2 (dRPA+AXK), 11 (dRPA+AC-SOSEX P2), 12 (dRPA+AXK P2).
// need_mag: when false, only ground-state (p0_oo, p0_vv, gam0) are computed and b1_ia/f1_*/p1_*/gam1 may be nullptr.
// max_tile_mb: optional memory cap in MiB for ib-tiling / xring tiling (<= 0: automatic; -1/-2 force tiling in tests).
// dist: optional multi-GPU frequency-node partition across GPUs (RpaDistribution; dist->gpus[0] == dev.id()).
void drpa_nmr_response_ex(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                          const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                          const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                          int xring_mode, bool need_mag, int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0,
                          double* p1_oo, double* p1_vv, double* gam1, const RpaDistribution* dist = nullptr);

// Legacy backward-compatible unregularized RKS SCS-RI-MP2 NMR response.
void mp2_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                      const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv, double c_os,
                      double c_ss, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv,
                      double* gam1, int max_tile_mb = 0);

// Unified 1-pass GPU SCS-RI-MP2 response supporting arbitrary regularizers (none, kappa, sigma2 p=1/p=2),
// exact universal orbital-rotation Ward identity + sparse intra-cluster Daleckii-Krein divided differences,
// 2D occupied tiling for 50-150 atom memory budgeting, multi-GPU snake-balanced tile sharding via optional
// RpaDistribution, and need_mag=false ground-state 1-RDM/hyperfine mode.
// Also handles UKS same-spin (aa/bb) via c_os = 0.0, c_ss = 0.5 * c_ss_uks.
void mp2_nmr_response_ex(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                         const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv, double c_os,
                         double c_ss, int reg_mode, double reg_param, bool need_mag, int max_tile_mb, double* p0_oo,
                         double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                         const RpaDistribution* dist = nullptr);

// Unrestricted spin-polarized GPU RI-dRPA / LR-AC-SOSEX / LR-AXK NMR & 1-RDM response
// (Pi_tot = Pi_alpha + Pi_beta, spin_factor = 1 per spin channel; noc_b == 0 allowed for 1-electron H / H2+).
void drpa_nmr_response_uks(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                           const double* eo_a, const double* ev_a, const double* f1_oo_a, const double* f1_vv_a,
                           int noc_b, int nv_b, const double* b0_b, const double* b1_b, const double* eo_b,
                           const double* ev_b, const double* f1_oo_b, const double* f1_vv_b, const double* omegas,
                           const double* weights, int nomega, int complex_rpa_mode, int xring_mode, bool need_mag,
                           int max_tile_mb, double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b,
                           double* p0_vv_b, double* gam0_b, double* p1_oo_a, double* p1_vv_a, double* gam1_a,
                           double* p1_oo_b, double* p1_vv_b, double* gam1_b, const RpaDistribution* dist = nullptr);

// Unrestricted spin-polarized GPU opposite-spin (alpha-beta) RI-MP2 NMR & 1-RDM response
// supporting arbitrary regularizers (none, kappa, sigma2 p=1/p=2), Ward identity + sparse intra-cluster
// Daleckii-Krein, 2D tiling, optional multi-GPU tile sharding (RpaDistribution), and need_mag=false.
void mp2_os_ab_nmr_response(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                            const double* eo_a, const double* ev_a, const double* f1_oo_a, const double* f1_vv_a,
                            int noc_b, int nv_b, const double* b0_b, const double* b1_b, const double* eo_b,
                            const double* ev_b, const double* f1_oo_b, const double* f1_vv_b, double c_os,
                            int reg_mode, double reg_param, bool need_mag, int max_tile_mb, double* p0_oo_a,
                            double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b, double* gam0_b,
                            double* p1_oo_a, double* p1_vv_a, double* gam1_a, double* p1_oo_b, double* p1_vv_b,
                            double* gam1_b, const RpaDistribution* dist = nullptr);

}  // namespace ldft::gto
