// Layer 3 (operators): the non-local projectors applied in real space (the blueprint's "reciprocal /
// real-space projector dispatch"), for real wavefunctions at Gamma with norm-conserving data sets.
//
// The reciprocal projector B(G) = 4 pi / sqrt(Omega) (-i)^l beta_l(|G|) Y_lm(G) exp(-i G.R) of the
// plane-wave sphere |G| < q_max has on the grid the values
//
//   b(r) = (1/N) sum_G B(G) exp(i G.r) = (sqrt(Omega) / N) sum_T f_l(|r - R + T|) Y_lm(r - R + T),
//   f_l(d) = (2 / pi) int_0^q_max q^2 beta_l(q) j_l(q d) dq,
//
// (Poisson's sum over the lattice T: the band-limited radial function, periodically repeated), so that
// sum_r b(r) psi(r) = sum_G conj(B(G)) c(G) exactly for psi(r) = sum_G c(G) exp(i G.r) (the inverse
// transform of the wavefunction grid), and the forward transform of sum_p b_p(r) (D P)_p is B (D P)
// on the sphere. Truncated at a radius per species (the factor times the projectors' cutoff radius) the
// projections cost O(points in the spheres) per band instead of O(nproj npw). The band-limited f_l rings
// beyond the cutoff radius like j_l(q_max d) / d and its truncation error does not fall with the radius
// (water at 35 Ha: 4.6e-4 Ha/atom at 2.5 times the cutoff radius, 1.3e-4 at 6), so f_l is made by
// King-Smith's construction with a Gaussian mask (the .cu file): beta / mask filtered at q_max, times
// the mask. Measured in tests/test_nonlocal_rs.py: mask 2, 2.5 times the cutoff radius, 4e-6 Ha/atom and
// 7e-5 Ha/Bohr. The overlap, forces and stress keep the reciprocal projectors.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/species.hpp"
#include "operators/nonlocal.hpp"
#include "operators/wave_fft.hpp"

namespace ldft {

class RealSpaceProjectors {
 public:
  // basis: the wavefunctions' (gamma_half); nl: the reciprocal set whose order and coupling matrices
  // are used; radius_factor: the truncation radius over the projectors' cutoff radius, per species.
  RealSpaceProjectors(Device& dev, const PwBasis& basis, const std::vector<Species>& species, const AtomList& atoms,
                      const NonlocalProjectors& nl, double radius_factor, double mask = 2.0);
  // The spheres' points and the projectors' values on them for the atoms' current positions.
  void update(const AtomList& atoms);

  // p[(2 j + h) * nproj + q] = sum_r b_q(r) part_h(box_j(r)) for the bands packed two to a box (real part
  // h = 0, imaginary part h = 1; nb bands in nbox = (nb + 1) / 2 boxes)
  template <class R>
  void gather(const Cplx<R>* box, const BoxLayout& lay, int nbox, int nb, Cplx<R>* p) const;
  // box_j(r) = sum_q b_q(r) (dp[2 j] + i dp[2 j + 1])_q (box zeroed first)
  template <class R>
  void scatter(const Cplx<R>* dp, int nb, Cplx<R>* box, const BoxLayout& lay, int nbox) const;

  i64 npoints() const { return npts_; }  // points in all spheres
  i64 shape_key() const { return npts_ * 1000003 + maxpts_; }  // the launches' sizes (Hamiltonian graphs)
  double radius(int species) const { return radius_[species]; }

 private:
  Device& dev_;
  const PwBasis& basis_;
  const std::vector<Species>& species_;
  const NonlocalProjectors& nl_;
  int nproj_ = 0, natoms_ = 0;
  std::vector<double> radius_;                // per species
  std::vector<std::vector<double>> ftab_;     // per (species, beta): f_l on d = i h
  std::vector<int> ftab_of_;                  // first table of each species
  double h_ = 0.005;                          // Bohr
  i64 npts_ = 0, cap_pts_ = 0, cap_vals_ = 0;
  i32* d_pt_index_ = nullptr;  // [points]: grid index
  i32* d_pt_atom_ = nullptr;   // [points]
  i32* d_atom_pt_ = nullptr;   // [natoms + 1]: first point of each atom
  i64* d_atom_val_ = nullptr;  // [natoms]: first value of each atom ([local projector][its points])
  double* d_vals_ = nullptr;
  int maxpts_ = 0;
};

}  // namespace ldft
