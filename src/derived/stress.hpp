// Layer 5 (derived): the stress tensor of a converged ground state (norm-conserving),
//   sigma_ab = -(1 / Omega) dE / d eps_ab     (Ha/Bohr^3; a negative diagonal is compression),
// the derivative being taken at fixed plane-wave coefficients (constant set of plane waves).
//
//   kinetic    (1/Omega) sum_ks w f sum_G q_a q_b |c|^2,  q = k + G
//   Hartree    delta_ab E_H / Omega - 4 pi sum_G |rho(G)|^2 G_a G_b / G^4
//   local      delta_ab E_loc / Omega + (1/Omega) sum_G Re[conj(rho(G)) sum_s S_s(G) v_s'(|G|)] G_a G_b / |G|
//   XC         -(1/Omega) [ delta_ab int (e - v rho - 2 v_sigma sigma) - 2 int v_sigma d_a rho d_b rho ]
//   core       (1/Omega) sum_G Re[conj(v_xc(G)) sum_s S_s(G) 4 pi rho_c,s'(|G|)] G_a G_b / |G|
//   non-local  -(1/Omega) sum_ks w f 2 Re sum_i conj(dP_i^ab) (D P)_i,  dP^ab = (dB / d eps_ab)^H psi
//   Hubbard    (DFT+U) the non-local formula with the atomic shells as projectors and D = U (1/2 - n)
//   Ewald      (Ewald::compute)
#pragma once
#include "core/device.hpp"
#include "core/mat3.hpp"
#include "crystal/atom_list.hpp"
#include "derived/shared_terms.hpp"
#include "operators/dipole.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

struct StressTerms {
  Mat3 kinetic{}, hartree{}, local{}, xc{}, core{}, nonlocal{}, hubbard{}, augmentation{}, ewald{}, dipole{}, total{};
};

class Stress {
 public:
  Stress(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential, const Hamiltonian& ham,
         const AtomList& atoms, const SpeciesTables& tables, const DipoleCorrection* dipole = nullptr);

  // share: the terms in common with the forces of the same state, when both are computed.
  // us: ultrasoft data sets (the projector term then carries (D - eps q) with the screened D, and the
  // augmentation charges add their own term).
  StressTerms compute(const c64* psi, const double* weight, int nband, const double* rho, const double* tau = nullptr,
                      DerivativeShare* share = nullptr, const UltrasoftState* us = nullptr);

  // Several GPUs (PLAN.md section 15), on every rank but the first: only the terms that sum over this rank's
  // k-points (kinetic, non-local, Hubbard, a meta-GGA's tau under strain in the xc term); the others are
  // left zero, so that the group's sum of every term is the whole stress.
  void set_waves_only(bool on) { waves_only_ = on; }

 private:
  bool waves_only_ = false;
  Device& dev_;
  RhoGrid& grid_;
  const IonicFields& ions_;
  EffectivePotential& potential_;
  const Hamiltonian& ham_;
  const AtomList& atoms_;
  const SpeciesTables& tables_;
  const DipoleCorrection* dipole_ = nullptr;
};

}  // namespace ldft
