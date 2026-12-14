// Layer 3 (operators): GPU 0th-order ground-state correlated densities (P0_oo, P0_vv) and 3-index amplitudes
// (Gamma0) for analytic nuclear gradients of TenXC (RI-dRPA and arbitrary-regularizer SCS-RI-MP2, RKS & UKS).
//
// References:
// - Analytic RI-dRPA relaxed density and 3-index Gamma (Sylvester / frequency integration):
//   A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014).
// - RI-MP2 analytic gradients:
//   F. Weigend & M. Haeser, Theor. Chem. Acc. 97, 331 (1997).
// - Lee-Head-Gordon kappa-regularized MP2 (reg_mode = 1):
//   J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018).
// - Shee-Head-Gordon sigma^2-regularized MP2 (reg_mode = 2, 3):
//   J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021).
#pragma once

#include "core/device.hpp"

namespace ldft::gto {

// Regularizer convention matching RpaReg (gto_rpa.hpp):
//   reg_mode = 0: unregularized, w(D) = 1 / D
//   reg_mode = 1: kappa-MP2,     w(D) = (1 - exp(-kappa * D))^2 / D      (reg_param = kappa >= 0)
//   reg_mode = 2: sigma2 p=1,    w(D) = (1 - exp(-sigma * D^2)) / D      (reg_param = sigma >= 0)
//   reg_mode = 3: sigma2 p=2,    w(D) = (1 - exp(-sigma * D^2))^2 / D    (reg_param = sigma >= 0)

// Closed-shell RKS 0th-order RI-dRPA unrelaxed 1-RDM (P0_oo, P0_vv) and 3-index Gamma0 (dE/dB = 2 Gamma0).
// All pointers are host buffers in C-contiguous layout:
//   b0_ia : (naux, noc, nv), eo_act : (noc,), ev : (nv,), omegas/weights : (nomega,)
//   p0_oo : (noc, noc), p0_vv : (nv, nv), gam0 : (naux, noc, nv)
void drpa_grad_density(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                       const double* ev, const double* omegas, const double* weights, int nomega, double* p0_oo,
                       double* p0_vv, double* gam0);

// Unrestricted UKS 0th-order RI-dRPA unrelaxed 1-RDM and 3-index Gamma0 per spin channel.
void drpa_grad_density_uks(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                           const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                           const double* ev_b, const double* omegas, const double* weights, int nomega,
                           double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b,
                           double* gam0_b);

// Closed-shell RKS (and single-spin UKS SS when called with c_os=0, c_ss=0.5*c_ss_uks) 1-pass tiled
// arbitrary-regularizer RI-MP2 unrelaxed 1-RDM (P0_oo, P0_vv) and 3-index Gamma0 (dE/dB = 2 Gamma0).
// Uses exact orbital-rotation Ward identity for separated pairs + sparse degenerate-cluster divided
// differences, eliminating all O(N_o^2 N_v^3) GEMMs.
void mp2_grad_density(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                      const double* ev, double c_os, double c_ss, int reg_mode, double reg_param, double* p0_oo,
                      double* p0_vv, double* gam0, int max_tile_mb = 0);

// Unrestricted UKS opposite-spin (alpha-beta) 1-pass tiled arbitrary-regularizer RI-MP2 unrelaxed 1-RDM and Gamma0.
void mp2_os_ab_grad_density(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                            const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                            const double* ev_b, double c_os, int reg_mode, double reg_param, double* p0_oo_a,
                            double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b, double* gam0_b,
                            int max_tile_mb = 0);

}  // namespace ldft::gto
