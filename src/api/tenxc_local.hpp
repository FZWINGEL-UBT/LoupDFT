// Layer 5: periodic TenXC's one-body, electrostatic and semilocal terms, in Hartree per cell.
#pragma once
#include "operators/hamiltonian.hpp"

namespace ldft {
class System;

struct TenXcLocal {
  double e_one, e_hartree, e_ewald;  // e_one includes T, V_ion and V_nl
  double e_x_sr_semilocal, e_c_sr_semilocal;  // unscaled
};

// A validated, closed-shell reference; the changing orbitals have the reference's band count and
// occupations. Device psi and hpsi are distinct [nk][nbands][npw_pad] in solver storage (including
// real Gamma). Overwrites hpsi on all bands, without Fock exchange. SR weights (x,c): orbital (1,.5),
// target (.5,.5). The parent SCF and its Hamiltonian remain bound to their own fields.
class TenXcLocalOperator {
 public:
  // Construct inside the caller's ArenaScope. The fields live on the wave grid (the smaller
  // grid for dual-grid runs), and stay bound after apply() for a fixed-field orbital solve.
  explicit TenXcLocalOperator(System& s);
  TenXcLocal apply(const c64* psi, int nbands, int nocc, bool target, c64* hpsi);
  Hamiltonian& ham() { return ham_; }

 private:
  System& s_;
  WaveFft& wf_;
  Hamiltonian ham_;
  double *veff_, *vtau_;
};

}  // namespace ldft
