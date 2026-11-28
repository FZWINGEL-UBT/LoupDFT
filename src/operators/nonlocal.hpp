// Layer 3 (operators): the non-local projectors and their coupling matrices.
//
// A projector function is (atom a, beta b of its species, m): in reciprocal space
//   B_k[G, p] = 4 pi / sqrt(Omega) (-i)^l beta_b(|k+G|) Y_lm(k+G) exp(-i (k+G).r_a).
// The non-local operator is V_nl = sum_a sum_ij |B_ai> D^a_ij <B_aj|; with an overlap (PAW, ultrasoft)
// S = 1 + sum_a sum_ij |B_ai> Q^a_ij <B_aj|. Norm-conserving potentials are the case without Q, where
// D^a couples betas of equal (l, m) only.
//
// Layout: the table is [nk][nproj][npw_pad] (a column-major npw_pad x nproj matrix per k-point), so
// P = B^H psi and B (D P) are strided batched GEMMs against wavefunctions [nks][nband][npw_pad].
// Coupling matrices are dense per-atom blocks D[nspin_d][natoms][nmax][nmax].
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/species.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

class NonlocalProjectors {
 public:
  // with_single: also keep the table rounded to single precision (for single-precision wavefunctions)
  NonlocalProjectors(Device& dev, const PwBasis& basis, const SpeciesTables& tables,
                     const std::vector<Species>& species, const AtomList& atoms, bool with_single = false);

  // Rebuild the table for the atoms' current positions.
  void update(const AtomList& atoms);

  int nproj() const { return nproj_; }
  int nmax() const { return nmax_; }          // largest number of projectors on one atom
  bool has_overlap() const { return false; }  // norm-conserving: S = 1
  const c64* d_table() const { return d_table_; }  // [nk][nproj][npw_pad]
  // the table in precision R (the single-precision copy exists only if asked for at construction)
  template <class R>
  const Cplx<R>* table() const;
  i64 table_stride() const { return static_cast<i64>(nproj_) * npw_pad_; }

  // dp[w][p] = sum_j D^a_ij p[w][off_a + j] for nvec coefficient vectors of length nproj
  // (w runs over [nks][nband] flattened; spin of w = (w / nband) / nk selects the spin block of D).
  template <class R>
  void apply_d(const Cplx<R>* p, Cplx<R>* dp, i64 nvec, int nband) const;

  // Strain derivative of the table, d B / d eps_ab (symmetric strain), into out[nk][nproj][npw_pad]:
  //   -1/2 delta_ab B - 1/2 (q_b d/dq_a + q_a d/dq_b) of the radial-angular factor, times the phase.
  void strain_table(const AtomList& atoms, int a, int b, c64* out) const;

  const std::vector<int>& proj_atom() const { return proj_atom_; }
  const double* d_dmat() const { return d_dmat_; }

 private:
  Device& dev_;
  const PwBasis& basis_;
  const SpeciesTables& tables_;
  int nproj_ = 0, nmax_ = 0, npw_pad_ = 0, natoms_ = 0, nspin_d_ = 1;
  std::vector<int> proj_atom_;
  // device: per projector (atom, global beta, l, lm index, index within its atom), per atom offset
  i32* d_proj_atom_ = nullptr;
  i32* d_proj_beta_ = nullptr;
  i32* d_proj_l_ = nullptr;
  i32* d_proj_lm_ = nullptr;
  i32* d_proj_local_ = nullptr;
  i32* d_atom_off_ = nullptr;
  i32* d_atom_n_ = nullptr;
  double* d_dmat_ = nullptr;  // [nspin_d][natoms][nmax][nmax]
  c64* d_table_ = nullptr;
  c32* d_table32_ = nullptr;
};

template <>
inline const c64* NonlocalProjectors::table<double>() const {
  return d_table_;
}
template <>
inline const c32* NonlocalProjectors::table<float>() const {
  return d_table32_;
}

}  // namespace ldft
