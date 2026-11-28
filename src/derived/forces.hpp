// Layer 5 (derived): Hellmann-Feynman forces on the atoms for a converged ground state (norm-conserving).
//
//   F_a = F_a^Ewald + F_a^local + F_a^core + F_a^non-local,   F = -dE/dR  (Ha/Bohr)
//
//   local:      -Omega sum_G V_s(|G|) G Im[conj(rho(G)) exp(-i G.R_a)]
//   core (NLCC): -4 pi sum_G rho_c,s(|G|) G Im[conj(v_xc(G)) exp(-i G.R_a)]   (v_xc: spin average)
//   non-local:  -2 sum_ks w f sum_{i in a} Re[conj(dP_i) (D P)_i],  dP_i = sum_G conj(B_i) i (k+G) psi
//   Hubbard (DFT+U): the non-local formula with the atomic shells as projectors and D = U (1/2 - n)
// With a smearing these are derivatives of the free energy.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "core/mat3.hpp"
#include "crystal/atom_list.hpp"
#include "operators/effective_potential.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

struct ForceTerms {
  std::vector<Vec3> ewald, local, core, nonlocal, hubbard, total;
};

class Forces {
 public:
  Forces(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential, const Hamiltonian& ham,
         const AtomList& atoms, const SpeciesTables& tables);

  // psi[nks][nband][npw_pad], weight[nks][nband] = w_k f, rho[nspin][nfft]: the converged state (device).
  ForceTerms compute(const c64* psi, const double* weight, int nband, const double* rho, const double* tau = nullptr);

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
