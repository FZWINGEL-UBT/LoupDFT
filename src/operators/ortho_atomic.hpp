// Layer 3 (operators): orthogonalised atomic Hubbard projectors (Quantum ESPRESSO's "ortho-atomic").
//
// Phi[k] holds the atomic wavefunctions of every atom (each of the pseudopotentials' wavefunctions with a
// non-negative occupation: M columns per k-point), S is the overlap operator (1 without an overlap,
// 1 + B q B^H for ultrasoft and PAW data sets) and
//   O = Phi^H S Phi,   X = O^{-1/2} (Loewdin),   phi~ = Phi X        (so phi~^H S phi~ = 1).
// The Hubbard projectors are the columns of S phi~ = S Phi X that belong to the Hubbard shells:
//   T = S Phi X E        (E: the M x nh selection of those columns).
// T replaces the table of the Hubbard projector set, so the Hamiltonian, the occupations and the
// symmetrisation use it as they stand (Loewdin orthogonalisation commutes with the crystal's operations:
// the orthogonalised orbitals rotate like the atomic ones).
//
// Forces and stress follow the energy's dependence on T through Phi and B (reverse mode, no derivative of
// O per atom). With y = dE/d conj(T) (dE = 2 Re sum conj(y) dT: the projector set's adjoint), O = U diag(lam)
// U^H and dX = U [F o (U^H dO U)] U^H, F_ij = -1 / (sqrt(lam_i) sqrt(lam_j) (sqrt(lam_i) + sqrt(lam_j))):
//   W = (S Phi)^H y E^T,   Z = U [F o (U^H W U)] U^H,   L = y (E^T X) + Phi Z,
//   y_Phi = S L + S Phi Z^H,
//   y_B   = L (q B^H Phi)^H + Phi (q B^H L)^H,
// the adjoints of the two projector sets Phi and B: the forces and the stress are those of their tables.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/species.hpp"
#include "operators/nonlocal.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

class OrthoAtomic {
 public:
  // shell[s]: the atomic wavefunction of species s that carries the Hubbard correction (-1: none); it must
  // have a non-negative occupation. The Hubbard set's projectors are those shells, atom by atom.
  OrthoAtomic(Device& dev, const PwBasis& basis, const SpeciesTables& tables, const std::vector<Species>& species,
              const AtomList& atoms, const std::vector<int>& shell);

  // The overlap S from this projector set (with overlap matrices); null: S = 1. Call build() after it.
  void set_overlap(const NonlocalProjectors* beta);
  // Phi for the atoms' current positions (after the update of the overlap's set), O, X and the table
  // S Phi X E written into hub.
  void build(const AtomList& atoms, NonlocalProjectors& hub);

  int natwfc() const { return m_; }
  const NonlocalProjectors& atomic() const { return all_; }  // Phi
  const NonlocalProjectors* overlap_set() const { return beta_; }

  // y_t[nspin][nk][nh][npw_pad] (the adjoint of the Hubbard table) -> y_phi[nspin][nk][M][npw_pad] and, with
  // an overlap, y_beta[nspin][nk][nproj of B][npw_pad].
  void adjoints(const c64* y_t, int nspin, c64* y_phi, c64* y_beta) const;

 private:
  Device& dev_;
  const PwBasis& basis_;
  NonlocalProjectors all_;
  const NonlocalProjectors* beta_ = nullptr;
  int m_ = 0, nh_ = 0;
  std::vector<int> hub_col_;  // [nh]: the column of Phi of every Hubbard projector
  i32* d_hub_col_ = nullptr;
  c64* d_sphi_ = nullptr;     // [nk][M][npw_pad]: S Phi (with an overlap; Phi's table otherwise)
  c64* d_c1_ = nullptr;       // [nk][M][nb]: q B^H Phi (column-major nb x M), with an overlap
  c64* d_u_ = nullptr;        // [nk][M][M]: eigenvectors of O
  double* d_lam_ = nullptr;   // [nk][M]: its eigenvalues
  c64* d_xr_ = nullptr;       // [nk][M][nh]: E^T X (column-major nh x M)
};

}  // namespace ldft
