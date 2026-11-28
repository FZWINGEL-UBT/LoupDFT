// Layer 3 (operators): the Kohn-Sham Hamiltonian applied to wavefunctions, all (k, spin) channels at once.
//
//   H psi = (|k+G|^2 / 2) psi + FFT[ V_eff,s(r) IFFT[psi] ] + B_k D B_k^H psi
//
// Wavefunctions are [nks][nband][npw_pad] with ks = spin * nk + k. The local part runs in chunks of
// `fft_batch` wavefunctions through batched 3D FFTs; the non-local part is two strided batched GEMMs per
// spin. Padded plane-wave slots of the result are zero.
#pragma once
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/nonlocal.hpp"
#include "operators/wave_fft.hpp"

namespace ldft {

class Hamiltonian {
 public:
  Hamiltonian(Device& dev, WaveFft& wfft, const NonlocalProjectors& nl, int nspin);

  int nspin() const { return nspin_; }
  int nks() const { return nspin_ * basis_.nk(); }
  bool has_overlap() const { return nl_.has_overlap(); }
  const PwBasis& basis() const { return basis_; }
  const NonlocalProjectors& nonlocal() const { return nl_; }

  // The local potential to apply: veff[nspin][nfft] on the device (the pointer is kept).
  void set_potential(const double* veff) { veff_ = veff; }

  // hx = H x for x[nks][nband][npw_pad].
  void apply(const c64* x, c64* hx, int nband);
  // Parts, for tests and energies: kinetic + local only, and non-local only (added into hx).
  void apply_local(const c64* x, c64* hx, int nband);
  void add_nonlocal(const c64* x, c64* hx, int nband);

  i64 napply() const { return napply_; }  // wavefunctions H was applied to so far

 private:
  Device& dev_;
  const PwBasis& basis_;
  WaveFft& wfft_;
  const NonlocalProjectors& nl_;
  int nspin_;
  const double* veff_ = nullptr;
  i64 napply_ = 0;
};

}  // namespace ldft
