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
  bool have_fields = false;
  c64* y[2] = {nullptr, nullptr};  // pseudopotential and Hubbard projectors: [nks][nproj][npw_pad]
  bool have_y[2] = {false, false};

  // Storage from the device's arena: the caller's ArenaScope must outlive every use.
  static DerivativeShare allocate(Device& dev, const RhoGrid& grid, const Hamiltonian& ham);
};

// rho_g: the total density on the density sphere; vxc_g: the spin-averaged v_xc there (zero without a core
// charge, which is the only term that needs it).
void density_sphere_fields(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential,
                           const double* rho, const double* tau, c64* rho_g, c64* vxc_g);

// The bands' adjoint of one projector set into y[nks][nproj][npw_pad], on the wavefunctions' own basis
// (the half sphere for real wavefunctions). d_eps[nks][nband]: with an overlap operator, (D - eps_n q) P
// in place of D P (the forces of ultrasoft data sets).
void projector_adjoint(Device& dev, const Hamiltonian& ham, const NonlocalProjectors& nl, const c64* psi,
                       const double* weight, int nband, int nspin, const double* d_eps, c64* y);

}  // namespace ldft
