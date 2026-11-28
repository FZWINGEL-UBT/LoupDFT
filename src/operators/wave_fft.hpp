// Layer 3 (operators): wavefunctions between their plane-wave spheres and the real-space grid, in batches,
// in single or double precision (R = float or double).
//
// One work buffer of batch * nfft double-complex elements (at least two grids) is shared by every user
// (Hamiltonian, density) and by both precisions: box<R>() is the same memory seen as [batch][nfft] of
// Cplx<R>. Users that need a wavefunction and a second field of it side by side (psi and T psi of the
// meta-GGA operator) take the buffer as two halves: pair_batch<R>() grids each, the second half starting
// at pair_box<R>(). In single precision each half holds a full batch.
// Wavefunctions are [nks][nband][npw_pad]; a batch is the `nb` wavefunctions starting at flat index w0.
#pragma once
#include <algorithm>

#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "numerics/fft3d.hpp"

namespace ldft {

class WaveFft {
 public:
  WaveFft(Device& dev, const PwBasis& basis, Fft3d& fft, int batch);

  int batch() const { return batch_; }
  i64 nfft() const { return n_; }
  template <class R>
  Cplx<R>* box() const {
    return reinterpret_cast<Cplx<R>*>(box_);
  }
  const PwBasis& basis() const { return basis_; }
  Fft3d& fft() { return fft_; }
  template <class R>
  int pair_batch() const {
    return sizeof(R) == sizeof(float) ? batch_ : std::max(1, batch_ / 2);
  }
  template <class R>
  Cplx<R>* pair_box() const {
    return box<R>() + static_cast<i64>(pair_batch<R>()) * n_;
  }

  // box[j][r] = sum_G x[w0 + j][G] exp(i G.r), j < nb  (unnormalised inverse transform)
  template <class R>
  void to_real(const Cplx<R>* x, i64 w0, int nb, int nband);
  // box[j][r] = sum_G (k+G)_axis x[w0 + j][G] exp(i G.r): -i times the derivative of the wavefunction
  // along the Cartesian axis (times sqrt(Omega) exp(-i k.r))
  template <class R>
  void to_real_grad(const Cplx<R>* x, i64 w0, int nb, int nband, int axis);
  // forward transform of box<R>[0..nb) in place (unnormalised)
  template <class R>
  void to_recip(int nb);
  // box[j] as to_real, and pair_box[j][r] = sum_G (|k+G|^2 / 2) x[w0 + j][G] exp(i G.r), j < nb <= pair_batch
  template <class R>
  void to_real_pair(const Cplx<R>* x, i64 w0, int nb, int nband);
  // forward transforms of box<R>[0..nb) and pair_box<R>[0..nb)
  template <class R>
  void to_recip_pair(int nb);
  // out[r] += scale * (lap f)(r) for a real field f[nfft], the Laplacian taken on the density sphere
  // (-|G|^2 there, nothing outside). Uses the first grid of the buffer.
  void add_laplacian(const double* f, double* out, double scale);

 private:
  Device& dev_;
  const PwBasis& basis_;
  Fft3d& fft_;
  int batch_;
  i64 n_;
  c64* box_;
};

}  // namespace ldft
