// Layer 3 (operators): symmetrisation of a field on the density sphere (device).
//
//   f_sym(m') = (1/N) sum_S f(W_S^-T m') exp(2 pi i (W_S^-T m') . t_S)
//
// for Miller indices m' and the operations x' = W x + t of the crystal. Used for the density built from
// the irreducible k-points; no restriction on the translations (they need not be grid vectors).
// The source index of each term is found on the fly through one map from FFT-box positions to sphere
// indices, so the memory does not grow with the number of operations (supercells have thousands).
#pragma once
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "crystal/symmetry.hpp"

namespace ldft {

class DensitySymmetrizer {
 public:
  DensitySymmetrizer(Device& dev, const PwBasis& basis, const Symmetry& sym);

  bool trivial() const { return nops_ <= 1; }
  int nops() const { return nops_; }
  // x[ncomp][ng] on the device, symmetrised in place.
  void apply(c64* x, int ncomp);

 private:
  Device& dev_;
  int nops_, ng_;
  int dims_[3];
  i32* d_box_to_sphere_ = nullptr;  // [nfft]: sphere index of a box position, -1 outside the sphere
  i32* d_miller_ = nullptr;         // [ng][3]
  i32* d_recip_ = nullptr;          // [nops][9]: W^-T
  double* d_t_ = nullptr;           // [nops][3]
};

}  // namespace ldft
