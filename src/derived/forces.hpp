// Layer 5 (derived): Hellmann-Feynman forces on the atoms for a converged ground state (norm-conserving).
//
//   F_a = F_a^Ewald + F_a^local + F_a^core + F_a^non-local,   F = -dE/dR  (Ha/Bohr)
//
//   local:      -Omega sum_G V_s(|G|) G Im[conj(rho(G)) exp(-i G.R_a)]
//   core (NLCC): -4 pi sum_G rho_c,s(|G|) G Im[conj(v_xc(G)) exp(-i G.R_a)]   (v_xc: spin average)
//   non-local:  -2 sum_ks w f sum_{i in a} Re[conj(dP_i) (D P)_i],  dP_i = sum_G conj(B_i) i (k+G) psi
//               evaluated as -2 sum_k sum_G (k+G) Im[B_i(G) conj(Y_i(G))] with Y_i = sum_n w f psi_n conj((D P)_ni):
//               one contraction of the wavefunctions with their weighted overlaps instead of three projections
//               of derivatives. The wavefunctions may be the real ones of a gamma_half basis (the sums over the
//               half sphere with its scaling are the full ones).
//   Hubbard (DFT+U): the non-local formula with the atomic shells as projectors and D = U (1/2 - n)
// Ultrasoft data sets (UltrasoftState): the non-local formula with D - eps_n q for band n (the wavefunctions
// are S-orthonormal and S moves with the atoms), D screened by the potential of the output density, and
// the force of the augmentation charges in that potential (Augmentation::add_forces).
// With a smearing these are derivatives of the free energy.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "core/mat3.hpp"
#include "crystal/atom_list.hpp"
#include "derived/shared_terms.hpp"
#include "operators/augmentation.hpp"
#include "operators/dipole.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

struct ForceTerms {
  std::vector<Vec3> ewald, local, core, nonlocal, hubbard, augmentation, dipole, total;
};

class Forces {
 public:
  Forces(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential, const Hamiltonian& ham,
         const AtomList& atoms, const SpeciesTables& tables, const DipoleCorrection* dipole = nullptr);

  // psi[nks][nband][npw_pad], weight[nks][nband] = w_k f, rho[nspin][nfft]: the converged state (device).
  // share: the terms in common with the stress of the same state, when both are computed.
  ForceTerms compute(const c64* psi, const double* weight, int nband, const double* rho, const double* tau = nullptr,
                     const UltrasoftState* us = nullptr, DerivativeShare* share = nullptr);
  // Streamed NC forces: common() once per rank (zero on waves-only ranks), then
  // add_channel() for each local (k,spin) on the current one-k basis. The channel
  // wavefunctions [nband][npw_pad] and weights [nband] = w_k f are on device.
  ForceTerms common(const double* rho, const double* tau = nullptr, DerivativeShare* share = nullptr);
  void add_channel(ForceTerms& out, const c64* psi, const double* weight, int nband, int spin, int band_tile);

  // The non-local term's products of the wavefunctions with the projectors in single precision (relative
  // error of the order of 1e-6, the norm-conserving pseudopotential set only): for states that are not
  // converged to that accuracy anyway, the accepted states of a mixed-precision XL-BOMD budget.
  void set_single_adjoints(bool on) { single_adjoints_ = on; }
  // Several GPUs (PLAN.md section 15), on every rank but the first: only the terms that sum over this rank's
  // k-points (non-local, Hubbard); the others, the same on every rank, are left zero, so that the group's
  // sum of every term is the whole force.
  void set_waves_only(bool on) { waves_only_ = on; }

 private:
  Device& dev_;
  RhoGrid& grid_;
  const IonicFields& ions_;
  EffectivePotential& potential_;
  const Hamiltonian& ham_;
  const AtomList& atoms_;
  const SpeciesTables& tables_;
  const DipoleCorrection* dipole_ = nullptr;
  bool single_adjoints_ = false;
  bool waves_only_ = false;
};

}  // namespace ldft
