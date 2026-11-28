// Layer 3 (operators): symmetrisation of a field on the density sphere (device).
//
//   f_sym(m') = (1/N) sum_S f(W_S^-T m') exp(2 pi i (W_S^-T m') . t_S)
//
// for Miller indices m' and the operations x' = W x + t of the crystal. Used for the density built from
// the irreducible k-points; no restriction on the translations (they need not be grid vectors).
//
// By orbits (the default; seventh external review, 28 Nov 2026). The operations form a group, so the sum
// needs each coefficient once: the images m_j = R m of a vector under the distinct rotations R = W^-T are
// its orbit, the symmetric field on it is one complex number A,
//
//   A = (1/n_orbit) sum_j f(m_j) exp(2 pi i phi_j),   f_sym(m_j) = exp(-2 pi i phi_j) A,   phi_j = m_j . t_R,
//
// and it vanishes on an orbit where a pure translation has a phase (m . tau not an integer) or where two
// rotations reach the same m_j with different phases (a stabiliser with a phase: a systematic
// extinction). The orbits, phases and extinct members are found on the host once; a step is then one pass
// over the sphere instead of one per operation (Si64 on a 2x2x2 mesh, 1536 operations: 135 -> 0.5 ms per
// call on an RTX A4000). The identity is proved for groups, so the constructor certifies that the
// operations are one (closed under composition, none twice) and that every image stays in the sphere;
// otherwise, or with orbits = false, the group sum is evaluated as written above: the source index of
// each term through one map from FFT-box positions to sphere indices, so that memory does not grow with
// the number of operations.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/symmetry.hpp"

namespace ldft {

class DensitySymmetrizer {
 public:
  DensitySymmetrizer(Device& dev, const PwBasis& basis, const Symmetry& sym, bool orbits = true);

  bool trivial() const { return nops_ <= 1; }
  int nops() const { return nops_; }
  // Orbits in use: their number (extinct ones not counted); -1 with the group sum.
  int norbits() const { return norbits_; }
  // x[ncomp][ng] on the device, symmetrised in place.
  void apply(c64* x, int ncomp);

 private:
  bool build_orbits(const PwBasis& basis, const Symmetry& sym, const std::vector<i32>& box,
                    const std::vector<i32>& rec, const std::vector<double>& t);

  Device& dev_;
  int nops_, ng_;
  int dims_[3];
  // the group sum
  i32* d_box_to_sphere_ = nullptr;  // [nfft]: sphere index of a box position, -1 outside the sphere
  i32* d_miller_ = nullptr;         // [ng][3]
  i32* d_recip_ = nullptr;          // [nops][9]: W^-T
  double* d_t_ = nullptr;           // [nops][3]
  // the orbits
  int norbits_ = -1, nzeros_ = 0;
  i32* d_offsets_ = nullptr;  // [norbits + 1]: an orbit's members are d_members_[offset .. next offset)
  i32* d_members_ = nullptr;  // sphere indices
  c64* d_factors_ = nullptr;  // exp(2 pi i phi_j) per member
  i32* d_zeros_ = nullptr;    // [nzeros]: sphere indices of the extinct coefficients
};

}  // namespace ldft
