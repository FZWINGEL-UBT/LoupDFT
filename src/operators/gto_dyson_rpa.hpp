// Layer 3 (operators): TenXC v7 GPU O(N^3)/O(N^4) Analytic-Nlam=0 Dyson LR-RPA + F_xc
// and VarPro Laplace sigma^2-regularized MR,OS-MP2 correlation engine.
//
// References:
// - Analytic-Nlam=0 Dyson formula: E_c^{Dyson} = -(1/2pi) int dw Tr[M_0(iw) * (I - ln(I + X(iw)) X(iw)^{-1})],
//   where M_0 = Pi_0^{1/2} V_LR Pi_0^{1/2} and X = Pi_0^{1/2} (V_LR + F_xc) Pi_0^{1/2}.
// - Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel).
// - Olsen & Thygesen, Phys. Rev. B 86, 081103(R) (2012) (rALDA pole-free kernel floor).
// - Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021) (sigma^2-MP2).
// - Dunlap, Connolly & Sabin, J. Chem. Phys. 71, 3396 (1979) (Coulomb-metric RI projection).
#pragma once

#include "operators/gto_df.hpp"

namespace ldft::gto {

struct DysonV7Result {
  double ec_drpa = 0.0;    // Long-range dRPA correlation energy at omega_lo (Eh)
  double ec_dyson = 0.0;   // Analytic-Nlam=0 Dyson LR-RPA + F_xc correlation energy at omega_lo (Eh)
  double ec_mr_os = 0.0;   // Mid-range opposite-spin sigma^2-MP2: OS(omega_hi) - OS(omega_lo) (Eh)
  double ec_os_hi = 0.0;   // Opposite-spin sigma^2-MP2 at omega_hi (Eh)
  double ec_os_lo = 0.0;   // Opposite-spin sigma^2-MP2 at omega_lo (Eh)
  double x_min = 0.0;      // Minimum eigenvalue of X(iw) before rALDA floor / Stoner guard
  double t_grid = 0.0;     // Wall time (s) building auxiliary-projected F_xc kernel on GPU
  double t_bia = 0.0;      // Wall time (s) forming B^J_{P, ia} MO-pair tensor
  double t_dyson = 0.0;    // Wall time (s) in Dyson frequency loop
  double t_mros = 0.0;     // Wall time (s) in VarPro Laplace sigma^2-OS-MP2 loop
};

// Closed-shell RKS fused TenXC v7 post-SCF correlation using the existing Coulomb-metric fit_j (omega == 0):
//   - Computes exact RI-DF auxiliary-projected Dyson LR-RPA + F_xc at omega_lo (Rep D, zero collocation error)
//   - Computes exact O(N^4) VarPro Laplace sigma^2-regularized MR,OS-MP2 = OS(omega_hi) - OS(omega_lo)
//     reusing the SAME B^J_{P, ia} tensor and exact analytical 2-center V^{omega} matrices (zero fit_hi build!).
//
// co_full: host nao x nocc_full column-major (ALL occupied orbitals for exact ground-state rho, w_iso, gamma).
// ncore: frozen-core occupied count (0 <= ncore <= nocc_full); active occupied slice is co_full[:, ncore:].
// cv: host nao x nvirt column-major; eps_o_act: length (nocc_full - ncore); eps_v: length nvirt.
// points: host npoints x 4 [x, y, z, w] in Bohr (signed Becke weights supported!).
// omega_lo > 0: LR Dyson cutoff; omega_hi > omega_lo (or <= 0 to skip MR,OS); sigma2 > 0 (default 4.0).
// ozaki_slices: -1 = FP32 TC B^J / Pi0 / Laplace GEMMs (FP64 kernels/eig/reduction); 0 = FP64; 2..9 = Ozaki.
DysonV7Result ri_v7_corr(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eps_o_act, const double* eps_v, const double* points, int npoints,
                         double omega_lo, double omega_hi, double sigma2, const double* omegas, const double* weights,
                         int nomega, int ozaki_slices = -1);

// Unrestricted spin-polarized UKS fused TenXC v7 post-SCF correlation (either spin channel may have 0 occupieds,
// e.g. 1-electron H / H2+ has noccb_full == 0 and gives exact 0.0 for both ec_dyson and ec_mr_os).
DysonV7Result ri_v7_corr_uks(const GtoDf& df_j, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices = -1);

}  // namespace ldft::gto
