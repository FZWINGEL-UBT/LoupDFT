// Layer 5 (derived): what the forces and the stress of one converged state have in common.
//
// Both need the density and the spin-averaged v_xc on the density sphere, and for each projector set the
// bands' adjoint
//
//   Y[ks][q][G] = sum_n w_k f_n psi_n(G) conj((D P)_n[q]),      P = B^H psi,
//
// from which the forces take the derivative of B with the atoms and the stress its derivative with the
// strain. A request for both computes each of them once (fifth external review, 28 Nov 2026: a quarter to
// a third of the joint call of 64 atoms).
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"
#include "operators/augmentation.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/nonlocal.hpp"
#include "operators/rho_grid.hpp"

namespace ldft {

// What the ultrasoft terms need beside the wavefunctions: the augmentation object, the effective potential
// of the output density [nspin][nfft] (the projectors' D must be screened by it), becsum, and the
// eigenvalues [nks][nband] on the device.
struct UltrasoftState {
  Augmentation* aug = nullptr;
  const double* veff = nullptr;
  const std::vector<double>* bec = nullptr;
  const double* d_eps = nullptr;
};

// Storage for the common terms of one state, and whether each is filled: the first of Forces::compute and
// Stress::compute fills, the second reads.
struct DerivativeShare {
  c64* rho_g = nullptr;  // [ng]
  c64* vxc_g = nullptr;  // [ng]
  c64* vtau_g = nullptr; // [ng]
  bool have_fields = false;
  c64* y[2] = {nullptr, nullptr};  // pseudopotential and Hubbard projectors: [nks][nproj][npw_pad]
  bool have_y[2] = {false, false};
  // Hubbard projectors dressed with the overlap: y[1] is y_phi and this y_beta of hubbard_overlap_adjoints
  // (filled with y[1])
  c64* y_hub_beta = nullptr;  // [nks][nproj of the pseudopotential][npw_pad]

  // Storage from the device's arena: the caller's ArenaScope must outlive every use.
  static DerivativeShare allocate(Device& dev, const RhoGrid& grid, const Hamiltonian& ham);
};

// rho_g: the total density on the density sphere; vxc_g: the spin-averaged v_xc there (zero without a core
// charge, which is the only term that needs it); vtau_g: the spin-averaged v_tau there, for the core's
// kinetic energy density of meta-GGAs (zero without it).
void density_sphere_fields(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential,
                           const double* rho, const double* tau, c64* rho_g, c64* vxc_g, c64* vtau_g);

// The bands' adjoint of one projector set into y[nks][nproj][npw_pad], on the wavefunctions' own basis
// (the half sphere for real wavefunctions). d_eps[nks][nband]: with an overlap operator, (D - eps_n q) P
// in place of D P (the forces of ultrasoft data sets). single: both products with the wavefunctions in
// single precision where the set has a single-precision table and no d_eps is given (relative error of
// the order of 1e-6; Forces::set_single_adjoints).
void projector_adjoint(Device& dev, const Hamiltonian& ham, const NonlocalProjectors& nl, const c64* psi,
                       const double* weight, int nband, int nspin, const double* d_eps, c64* y, bool single = false);

// DFT+U with an overlap operator: the Hubbard projectors are S phi (NonlocalProjectors::dress_with_overlap
// with the set B), and at fixed wavefunctions the projections p = <S phi|psi> = <phi|S psi> move as
//   dp = <d phi|S psi> + <phi|dS|psi>,   dS = sum_a sum_ij (|dB_ai> q^a_ij <B_aj| + |B_ai> q^a_ij <dB_aj|),
// with the atoms or the strain. With c_n = V_U p_n, the energy's derivative is
//   2 Re sum_n w f conj(dp_n) c_n = 2 Re sum_G [ d phi conj(y_phi) + d B conj(y_beta) ]
// over both tables, where
//   y_phi  = sum_n w f (S psi_n) conj(c_n)^T = sum_n w f psi_n conj(c_n)^T + B M,   M = q sum_n w f (B^H psi_n) conj(c_n)^T
//   y_beta = sum_n w f psi_n conj(e_n)^T + phi M^H,                                    e_n = q (B^H phi) c_n
// (M and the last term carry the derivative of B q B^H on either side). The forces and the stress contract
// y_phi with phi (not S phi) and y_beta with B, as projector_adjoint's y with its own table.
// y_phi[nks][nproj(hub)][npw_pad], y_beta[nks][nproj(B)][npw_pad].
void hubbard_overlap_adjoints(Device& dev, const Hamiltonian& ham, const NonlocalProjectors& hub, const c64* psi,
                              const double* weight, int nband, int nspin, c64* y_phi, c64* y_beta);

}  // namespace ldft
