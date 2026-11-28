// Layer 3 (operators): wavefunctions between their plane-wave spheres and the real-space grid, in batches.
//
// One work buffer box[batch][nfft] is shared by every user (Hamiltonian, density, kinetic-energy density).
// Wavefunctions are [nks][nband][npw_pad]; a batch is the `nb` wavefunctions starting at flat index w0.
#pragma once
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "numerics/fft3d.hpp"

namespace ldft {

class WaveFft {
 public:
  WaveFft(Device& dev, const PwBasis& basis, Fft3d& fft, int batch);

  int batch() const { return batch_; }
  i64 nfft() const { return n_; }
  c64* box() const { return box_; }
  const PwBasis& basis() const { return basis_; }

  // box[j][r] = sum_G x[w0 + j][G] exp(i G.r), j < nb  (unnormalised inverse transform)
  void to_real(const c64* x, i64 w0, int nb, int nband);
  // forward transform of box[0..nb) in place (unnormalised)
  void to_recip(int nb);

 private:
  Device& dev_;
  const PwBasis& basis_;
  Fft3d& fft_;
  int batch_;
  i64 n_;
  c64* box_;
};

}  // namespace ldft
