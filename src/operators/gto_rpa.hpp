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

struct RpaResult {
  double ec_drpa = 0.0;   // Sylvester RI-dRPA correlation energy (Eh)
  double ec_xring = 0.0;  // Exchange-ring correlation energy (AC-SOSEX or AXK; 0 when xring_mode == 0)
  double t_bia = 0.0;     // Wall time (s) forming MO-pair tensor B_{P,ia}
  double t_scale = 0.0;   // Wall time (s) scaling W_{P,ia}(i omega)
  double t_gemm = 0.0;    // Wall time (s) forming Pi(i omega) = W W^T via gemm_f64 (Ozaki or DGEMM)
  double t_chol = 0.0;    // Wall time (s) for GPU Cholesky/eig + log-det
  double t_xring = 0.0;   // Wall time (s) for AC-SOSEX / AXK exchange-ring contraction
};

// Evaluates E_c^{RI-dRPA} = (1 / (2 pi)) sum_m w_m [ ln det(I + Pi(i omega_m)) - Tr Pi(i omega_m) ]
// on the GPU using df's packed three-centre tensor B (standard 1/r or long-range erf(omega r)/r).
//
// co: host nao x nocc (column-major), cv: host nao x nvirt (column-major);
// eps_o[nocc], eps_v[nvirt]: orbital energies (Eh);
// omegas[nomega], weights[nomega]: quadrature nodes and weights on [0, inf);
// spin_factor: 2.0 for closed-shell RKS, 1.0 for single-spin channel (e.g. 1-electron stretched H2+);
// xring_mode: 0 = dRPA only (fast Cholesky), 1 = dRPA + AC-SOSEX, 2 = dRPA + AXK.
RpaResult ri_drpa(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                  const double* eps_v, const double* omegas, const double* weights, int nomega,
                  double spin_factor = 2.0, int xring_mode = 0);

}  // namespace ldft::gto
