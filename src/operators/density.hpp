// Layer 3 (operators): the electron density of a set of occupied wavefunctions.
//
//   rho_s(r) = (1 / Omega) sum_k w_k sum_n f_nks |IFFT[c_nks](r)|^2
//
// and, for meta-GGA functionals, the kinetic energy density
//
//   tau_s(r) = (1 / (2 Omega)) sum_k w_k sum_n f_nks sum_a |IFFT[(k+G)_a c_nks](r)|^2
//
// accumulated in double precision on the real-space grid, whatever the precision R of the wavefunctions.
// `weight` holds w_k f_nks for every (ks, band): with f in [0, 2] for nspin = 1 and in [0, 1] for nspin = 2.
#pragma once
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/wave_fft.hpp"

namespace ldft {

class DensityBuilder {
 public:
  DensityBuilder(Device& dev, WaveFft& wfft, int nspin);

  // x[nks][nband][npw_pad], weight[nks][nband] (device) -> rho[nspin][nfft] (device, overwritten)
  // and, if tau is not null, tau[nspin][nfft] (three more transforms per wavefunction).
  template <class R>
  void build(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau = nullptr);

 private:
  Device& dev_;
  const PwBasis& basis_;
  WaveFft& wfft_;
  int nspin_;
};

}  // namespace ldft
