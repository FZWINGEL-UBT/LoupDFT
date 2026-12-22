// Layer 3 (operators): the Hubbard correction of DFT+U in Dudarev's rotationally invariant form.
//
// For every atom a with U_a on one of its atomic shells (2l + 1 functions phi^a_m, the pseudo-atom's
// wavefunctions as they stand in the pseudopotential file: Quantum ESPRESSO's "atomic" projectors):
//
//   n^{a,s}_mm' = sum_k w_k sum_n f_nks <psi_nks|phi^a_m'> <phi^a_m|psi_nks>     occupations per spin s
//   E_U         = sum_{a,s} (U_a / 2) Tr[ n^{a,s} (1 - n^{a,s}) ]
//   V_U         = sum_{a,s} sum_mm' U_a (delta_mm' / 2 - n^{a,s}_mm') |phi^a_m> <phi^a_m'|
//
// With ultrasoft and PAW data sets the projections are <S phi^a_m|psi> (Quantum ESPRESSO's "atomic"
// projectors with S; NonlocalProjectors::dress_with_overlap on projectors()), and V_U is built on S phi.
// With ortho = true the phi^a_m are Loewdin-orthogonalised over all atomic wavefunctions of all atoms
// first (Quantum ESPRESSO's "ortho-atomic": OrthoAtomic writes S phi~ into the projector set's table).
// For nspin = 1 each spin holds half of the summed occupations and E_U counts both. The projections are
// those of a non-local pseudopotential, so the shells are a projector set (NonlocalProjectors) whose
// coupling matrices are U (1/2 - n): the Hamiltonian, the forces and the stress use it like the
// pseudopotential's own.
//
// Occupation arrays are host vectors [nspin][natoms][nmax][nmax] (nmax: the largest 2l + 1), real and
// symmetric: with time-reversal symmetry the sum over the full Brillouin zone is real in the basis of real
// spherical harmonics, and the real part is what a zone reduced by k -> -k must give. With k-points
// reduced by the space group, the sum over the irreducible points is completed by the operations:
//   n^{a'} = (1/N) sum_s D(R_s) n^{a} D(R_s)^T,   a' = image of atom a under s,
// with D(R) the rotation matrix of the shell's real harmonics, Y_m(R^T x) = sum_m' D_m'm Y_m'(x).
#pragma once
#include <memory>
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/species.hpp"
#include "crystal/symmetry.hpp"
#include "operators/nonlocal.hpp"
#include "operators/ortho_atomic.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

class HubbardU {
 public:
  // shell[s]: index of the atomic wavefunction of species s that carries the correction, -1 for none;
  // u[s]: its U in Ha. with_single: also keep single-precision projectors. ortho: orthogonalised atomic
  // projectors. For a streamed one-k basis, projector_tile bounds the resident atomic shell table.
  HubbardU(Device& dev, const PwBasis& basis, const SpeciesTables& tables, const std::vector<Species>& species,
           const AtomList& atoms, const std::vector<int>& shell, const std::vector<double>& u, int nspin,
           bool with_single, bool ortho = false, int projector_tile = 0);
  ~HubbardU();

  NonlocalProjectors& projectors() { return proj_; }
  const NonlocalProjectors& projectors() const { return proj_; }
  // The overlap of ultrasoft and PAW data sets (the pseudopotential's projector set on the same basis): the
  // projectors become S phi (or S phi~).
  void set_overlap(const NonlocalProjectors* beta, const AtomList& atoms);
  // The projectors for the atoms' current positions (after the update of the overlap's set).
  void update(const AtomList& atoms);
  // The orthogonalisation (null for atomic projectors): forces and stress go through its adjoints.
  const OrthoAtomic* ortho() const { return ortho_.get(); }
  int nmax() const { return proj_.nmax(); }
  std::size_t size() const { return static_cast<std::size_t>(nspin_) * natoms_ * nmax() * nmax(); }

  // Occupations of the wavefunctions psi[nks][nband][npw_pad] with weights w_k f (device).
  template <class R>
  void occupations(const Cplx<R>* psi, const double* weight, int nband, std::vector<double>& ns) const;
  // Add a single (k,spin) from the current one-k basis to ns (initially size() zeros).
  // psi[nband][npw_pad] and weight[nband] = w_k f are on device. After the last channel,
  // sum over k-ranks before symmetrize(), just as for occupations() above.
  void add_channel(std::vector<double>& ns, const c64* psi, const double* weight, int nband, int spin,
                   int band_tile) const;
  // The pseudo-atom's shell occupation spread evenly over m; with a starting magnetisation of the species
  // the majority spin is filled first.
  std::vector<double> starting_occupations(const std::vector<double>& start_mag) const;

  // The operations to symmetrise occupations with (see above); without this call, none.
  void set_symmetry(const Symmetry& sym, const Lattice& lat);
  void symmetrize(std::vector<double>& ns) const;

  double energy(const std::vector<double>& ns) const;
  // Makes V_U of these occupations the projector set's coupling matrices.
  void set_potential(const std::vector<double>& ns);
  // sum_{a,s} Tr[ V_U[ns_pot] ns ]: the Hubbard part of the band energy (counted for both spins if nspin = 1).
  double potential_dot(const std::vector<double>& ns_pot, const std::vector<double>& ns) const;

 private:
  std::vector<double> potential(const std::vector<double>& ns) const;

  Device& dev_;
  const PwBasis& basis_;
  int nspin_, natoms_;
  std::vector<double> u_atom_, occ_atom_;  // U and pseudo-atom shell occupation per atom (0 without U)
  std::vector<int> species_of_atom_, l_atom_;
  // per operation: the atom map and, per atom, D(R) [nmax][nmax] of that atom's shell
  std::vector<std::vector<int>> sym_image_;
  std::vector<std::vector<double>> sym_d_;
  NonlocalProjectors proj_;
  std::unique_ptr<OrthoAtomic> ortho_;
};

}  // namespace ldft
