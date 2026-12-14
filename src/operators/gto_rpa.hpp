// Layer 3 (operators): GPU Sylvester RI-projected long-range dRPA, AC-SOSEX, and AXK correlation (TenXC v3–v6).
//
// References:
// - RI-dRPA via Sylvester determinant: H. Eshuis, J. Yarkony & F. Furche, J. Chem. Phys. 132, 234114 (2010).
// - Range-separated RSH + lr-dRPA: J. Toulouse, I. C. Gerber, G. Jansen, A. Savin & J. G. Angyan,
//   Phys. Rev. Lett. 102, 096404 (2009); W. Zhu, J. Toulouse, A. Savin & J. G. Angyan, J. Chem. Phys. 132, 244108 (2010).
// - AC-SOSEX (exact 1-electron self-correlation cancellation to all orders): G. Jansen, R.-F. Liu & J. G. Angyan,
//   J. Chem. Phys. 133, 174106 (2010).
// - AXK (Approximate Exchange Kernel): J. E. Bates & F. Furche, J. Chem. Phys. 139, 171103 (2013).
// - Kappa-regularized MP2: J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018).
// - Sigma^2-regularized MP2: J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon,
//   J. Phys. Chem. Lett. 12, 12084 (2021).
#pragma once

#include "operators/gto_df.hpp"

namespace ldft::gto {

// Fixed TenXC.screened model, shared by response, pure SR repricing and UEG subtraction.
inline constexpr double kTenXcScreening = 0.75;

// Regularization kernel for canonical RI-MP2 (modes 7, 8, 9, 10):
//   kind == 0: unregularized 1 / D (legacy: if param == 0 in mode 7/8, falls back to omegas kappa sentinel)
//   kind == 1: Lee-Head-Gordon kappa-MP2, (1 - exp(-param * D))^2 / D
//   kind == 2: Shee et al. (JPCL 2021) sigma^2-MP2 (p=1), (1 - exp(-param * D^2)) / D
//   kind == 3: Squared sigma^2-MP2 (p=2), (1 - exp(-param * D^2))^2 / D
struct RpaReg {
  int kind = 0;
  double param = 0.0;
};

struct RpaResult {
  double ec_drpa = 0.0;    // Sylvester RI-dRPA correlation energy (Eh) (or OS-MP2 for mode 3/4/7)
  double ec_xring = 0.0;   // Exchange-ring energy (AC-SOSEX in mode 1/9, AXK in mode 2/10; legacy SS-MP2 in mode 7/8)
  double ec_os_mp2 = 0.0;  // Opposite-spin MP2 (free in mode 0; canonical regularized in modes 7, 8, 9, 10)
  double ec_ss_mp2 = 0.0;  // Same-spin canonical regularized MP2 (populated in modes 7, 8, 9, 10)
  double t_bia = 0.0;      // Wall time (s) forming MO-pair tensor B_{P,ia}
  double t_scale = 0.0;    // Wall time (s) scaling W_{P,ia}(i omega or tau)
  double t_gemm = 0.0;     // Wall time (s) forming Pi = W W^T and pair GEMMs
  double t_chol = 0.0;     // Wall time (s) for GPU Cholesky/eig + log-det / Frobenius norm
  double t_xring = 0.0;    // Wall time (s) for AC-SOSEX / AXK exchange-ring contraction
};

// Optional explicit node/pair partition. The first device owns the fit and the only AO transform.
struct RpaDistribution {
  int size;
  const int* gpus;
  int* layout;       // [size,4]: actual device, first node, node count, bytes per B element
  double* compute;   // seconds per rank in the distributed compute loop
};

// Evaluates E_c^{RI-dRPA} = (1 / (2 pi)) sum_m w_m [ ln det(I + Pi(i omega_m)) - Tr Pi(i omega_m) ]
// on the GPU using df's packed three-centre tensor B (standard 1/r, long-range erf(omega r)/r, or erfc).
//
// xring_mode:
//   0  = dRPA only (fast Cholesky) + free ec_os_mp2 from Tr[Pi(iw)^2]
//   1  = dRPA + fast low-rank AC-SOSEX (M = 1/2 I - Delta M; exact all-order 1-el cancellation)
//   2  = dRPA + fast low-rank AXK (Bates-Furche)
//   3  = frequency-domain opposite-spin RI-MP2: -(1/(8 pi)) sum_m w_m ||Pi(iw_m)||_F^2
//   4  = Laplace-transform opposite-spin RI-MP2 (and finite-interval [0, 2*kappa] kappa-OS-MP2)
//   5  = TenXC.screened closed-shell LR dRPA with the original (unscaled) OS energy
//   6  = TenXC.screened closed-shell pure erfc OS correction (signed, already weighted)
//   7  = Exact canonical closed-shell RI-MP2 with RpaReg (legacy kappa in omegas[0] if reg.kind == 0):
//        returns OS-MP2 in ec_drpa & ec_os_mp2 and SS-MP2 in ec_ss_mp2 & ec_xring.
//   8  = Fused RI-dRPA + exact canonical regularized RI-MP2 reusing ONE B_{P,ia} MO transform:
//        omegas[0..nomega-2] / weights[0..nomega-2] are RPA nodes and omegas[nomega-1] is legacy kappa if reg.kind == 0.
//        Returns LR-dRPA in ec_drpa, OS-MP2 in ec_os_mp2, and SS-MP2 in ec_ss_mp2 & ec_xring.
//   9  = Fused RI-dRPA + fast low-rank AC-SOSEX + exact canonical regularized OS/SS RI-MP2 reusing ONE B_{P,ia}
//        and ONE A_{ij} = B_i^T B_j pass! omegas[0..nomega-1] / weights[0..nomega-1] are the RPA frequency grid.
//        Returns LR-dRPA in ec_drpa, AC-SOSEX in ec_xring, regularized OS-MP2 in ec_os_mp2, SS-MP2 in ec_ss_mp2.
//   10 = Same as mode 9 with Bates-Furche AXK in ec_xring.
// ozaki_slices: -1 = FP32 B_ov/SGEMM (FP64 Cholesky/eig/reduction); 0 = default gemm_f64; 2..9 = custom Ozaki-I slices.
RpaResult ri_drpa(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                  const double* eps_v, const double* omegas, const double* weights, int nomega,
                  double spin_factor = 2.0, int xring_mode = 0, int ozaki_slices = 0,
                  const RpaDistribution* dist = nullptr, RpaReg reg = {});

// Unrestricted spin-polarized GPU Sylvester RI-dRPA (mode 0), fast low-rank AC-SOSEX/AXK (modes 1, 2),
// exact canonical UKS OS+SS RI-MP2 (mode 7), fused UKS dRPA + canonical MP2 (mode 8), and fused UKS
// dRPA + AC-SOSEX/AXK + canonical OS/SS MP2 (modes 9, 10) with optional RpaDistribution and RpaReg.
// Either spin channel may have nocc == 0 (e.g. 1-electron H / H2+ has noccb == 0).
RpaResult ri_drpa_uks(const GtoDf& df, const double* co_a, int nocca, const double* cv_a, int nvirta,
                      const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                      int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                      const double* weights, int nomega, int xring_mode = 0, int ozaki_slices = 0,
                      const RpaDistribution* dist = nullptr, RpaReg reg = {});
class GtoMgpu;

RpaResult ri_drpa(GtoMgpu& mgpu, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                  const double* eps_v, const double* omegas, const double* weights, int nomega,
                  double spin_factor = 2.0, int xring_mode = 0, int ozaki_slices = 0,
                  const RpaDistribution* dist = nullptr, RpaReg reg = {});
RpaResult ri_drpa_uks(GtoMgpu& mgpu, const double* co_a, int nocca, const double* cv_a, int nvirta,
                      const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                      int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                      const double* weights, int nomega, int xring_mode = 0, int ozaki_slices = 0,
                      const RpaDistribution* dist = nullptr, RpaReg reg = {});
}  // namespace ldft::gto
