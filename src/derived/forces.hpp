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
// Ultrasoft data sets (UltrasoftForce): the non-local formula with D - eps_n q for band n (the wavefunctions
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
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

struct ForceTerms {
  std::vector<Vec3> ewald, local, core, nonlocal, hubbard, augmentation, total;
};

// What the ultrasoft terms need beside the wavefunctions: the augmentation object, the effective potential
// of the output density [nspin][nfft] (the projectors' D must be screened by it), becsum, and the
// eigenvalues [nks][nband] on the device.
struct UltrasoftForce {
  Augmentation* aug = nullptr;
  const double* veff = nullptr;
  const std::vector<double>* bec = nullptr;
  const double* d_eps = nullptr;
};

class Forces {
 public:
  Forces(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential, const Hamiltonian& ham,
         const AtomList& atoms, const SpeciesTables& tables);

  // psi[nks][nband][npw_pad], weight[nks][nband] = w_k f, rho[nspin][nfft]: the converged state (device).
  // share: the terms in common with the stress of the same state, when both are computed.
  ForceTerms compute(const c64* psi, const double* weight, int nband, const double* rho, const double* tau = nullptr,
                     const UltrasoftForce* us = nullptr, DerivativeShare* share = nullptr);

 private:
  Device& dev_;
  RhoGrid& grid_;
  const IonicFields& ions_;
  EffectivePotential& potential_;
  const Hamiltonian& ham_;
  const AtomList& atoms_;
  const SpeciesTables& tables_;
};

}  // namespace ldft
