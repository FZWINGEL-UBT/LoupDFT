// Layer 3 (operators): GPU Sylvester RI-projected long-range dRPA, AC-SOSEX, and AXK correlation (TenXC v3).
//
// References:
// - RI-dRPA via Sylvester determinant: H. Eshuis, J. Yarkony & F. Furche, J. Chem. Phys. 132, 234114 (2010).
// - Range-separated RSH + lr-dRPA: J. Toulouse, I. C. Gerber, G. Jansen, A. Savin & J. G. Angyan,
//   Phys. Rev. Lett. 102, 096404 (2009); W. Zhu, J. Toulouse, A. Savin & J. G. Angyan, J. Chem. Phys. 132, 244108 (2010).
// - AC-SOSEX (exact 1-electron self-correlation cancellation to all orders): G. Jansen, R.-F. Liu & J. G. Angyan,
//   J. Chem. Phys. 133, 174106 (2010).
// - AXK (Approximate Exchange Kernel): J. E. Bates & F. Furche, J. Chem. Phys. 139, 171103 (2013).
#pragma once

#include "operators/gto_df.hpp"

namespace ldft::gto {

// Fixed TenXC.screened model, shared by response, pure SR repricing and UEG subtraction.
inline constexpr double kTenXcScreening = 0.75;

struct RpaResult {
  double ec_drpa = 0.0;    // Sylvester RI-dRPA correlation energy (Eh) (or OS-MP2 for mode 3/4)
  double ec_xring = 0.0;   // Exchange-ring correlation energy (AC-SOSEX or AXK; 0 when xring_mode == 0/3/4)
  double ec_os_mp2 = 0.0;  // Opposite-spin MP2 -(1/(8 pi)) int dw Tr[Pi(iw)^2] computed for free in mode 0
  double t_bia = 0.0;      // Wall time (s) forming MO-pair tensor B_{P,ia}
  double t_scale = 0.0;    // Wall time (s) scaling W_{P,ia}(i omega or tau)
  double t_gemm = 0.0;     // Wall time (s) forming Pi = W W^T via gemm_f64 / dgemm_ozaki
  double t_chol = 0.0;     // Wall time (s) for GPU Cholesky/eig + log-det / Frobenius norm
  double t_xring = 0.0;    // Wall time (s) for AC-SOSEX / AXK exchange-ring contraction
};

// Optional explicit node partition. The first device owns the fit and the only AO transform.
struct RpaDistribution {
  int size;
  const int* gpus;
  int* layout;       // [size,4]: actual device, first node, node count, bytes per B element
  double* compute;   // seconds per rank in the node loop
};

// Evaluates E_c^{RI-dRPA} = (1 / (2 pi)) sum_m w_m [ ln det(I + Pi(i omega_m)) - Tr Pi(i omega_m) ]
// on the GPU using df's packed three-centre tensor B (standard 1/r, long-range erf(omega r)/r, or erfc).
//
// xring_mode:
//   0 = dRPA only (fast Cholesky) + free ec_os_mp2 from Tr[Pi(iw)^2]
//   1 = dRPA + AC-SOSEX
//   2 = dRPA + AXK
//   3 = frequency-domain opposite-spin RI-MP2: -(1/(8 pi)) sum_m w_m ||Pi(iw_m)||_F^2
//   4 = Laplace-transform opposite-spin RI-MP2 (and finite-interval [0, 2*kappa] Lee-Head-Gordon
//       kappa-OS-MP2 with signed weights): -sum_m w_m ||X(tau_m)||_F^2, X_PQ(tau) = sum_{ia} B_{P,ia} e^{-tau d_ia} B_{Q,ia}
//       (Lee & Head-Gordon, JCTC 14, 5203 (2018); Jung et al., JCP 121, 9793 (2004)).
//   5 = TenXC.screened closed-shell LR dRPA with the original (unscaled) OS energy
//   6 = TenXC.screened closed-shell pure erfc OS correction (signed, already weighted)
//   7 = Exact canonical closed-shell RI-MP2 (Grimme, JCP 118, 9095 (2003); Lee & Head-Gordon,
//       JCTC 14, 5203 (2018)): returns opposite-spin MP2 in ec_drpa & ec_os_mp2 and same-spin
//       MP2 in ec_xring with zero quadrature error (omegas[0] = kappa >= 0 regularizer).
//   8 = Fused RI-dRPA + exact canonical kappa-OS/SS RI-MP2 reusing ONE B_{P,ia} MO transform:
//       omegas[0..nomega-2] / weights[0..nomega-2] are the RPA frequency grid and omegas[nomega-1] = kappa >= 0.
//       Returns LR-dRPA in ec_drpa, canonical OS-MP2 in ec_os_mp2, and canonical SS-MP2 in ec_xring.
// ozaki_slices: 0 = default gemm_f64 (8 slices on weak-FP64 CUDA); 2..9 = custom Ozaki-I slice count
//       (e.g. 5 slices = 35-bit ~3e-11 accuracy at 2.4x fewer INT8 GEMMs).
RpaResult ri_drpa(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                  const double* eps_v, const double* omegas, const double* weights, int nomega,
                  double spin_factor = 2.0, int xring_mode = 0, int ozaki_slices = 0, const RpaDistribution* dist = nullptr);

// Unrestricted spin-polarized GPU Sylvester RI-dRPA (mode 0), exact canonical UKS OS+SS RI-MP2 (mode 7),
// and fused UKS RI-dRPA + canonical kappa-OS/SS RI-MP2 reusing ONE alpha/beta B_{P,ia} transform (mode 8).
// Mode 0: Pi(iw) = Pi_alpha(iw) + Pi_beta(iw) with spin_factor=1.0 per spin channel.
// Mode 7: returns OS (alpha-beta) in ec_drpa & ec_os_mp2 and SS (alpha-alpha + beta-beta) in ec_xring
//         with optional Lee-Head-Gordon kappa regularizer in omegas[0] >= 0.
// Mode 8: omegas[0..nomega-2] / weights[0..nomega-2] are RPA nodes and omegas[nomega-1] = kappa >= 0;
//         returns UKS dRPA in ec_drpa, OS-MP2 in ec_os_mp2, and SS-MP2 in ec_xring.
// Either spin channel may have nocc == 0 (e.g. 1-electron H / H2+ has noccb == 0).
RpaResult ri_drpa_uks(const GtoDf& df, const double* co_a, int nocca, const double* cv_a, int nvirta,
                      const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                      int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                      const double* weights, int nomega, int xring_mode = 0, int ozaki_slices = 0);
}  // namespace ldft::gto
