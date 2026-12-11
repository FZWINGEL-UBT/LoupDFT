// Layer 3 (operators): the electron density of a set of occupied wavefunctions.
//
//   rho_s(r) = (1 / Omega) sum_k w_k sum_n f_nks |IFFT[c_nks](r)|^2
//
// and, for meta-GGA functionals, the kinetic energy density
//
//   tau_s(r) = (1 / (2 Omega)) sum_k w_k sum_n f_nks sum_a |IFFT[(k+G)_a c_nks](r)|^2
//
// accumulated in double precision on the real-space grid, whatever the precision R of the wavefunctions.
// Since |grad psi|^2 / 2 = Re[psi^* (T psi)] + (1/4) lap |psi|^2 with T = |k+G|^2 / 2 on the coefficients,
//
//   tau_s(r) = (1 / Omega) sum_k w_k sum_n f_nks Re[psi^* (T psi)](r) + (1/4) lap rho_s(r)
//
// needs psi and T psi on the grid (two transforms per wavefunction instead of four); the density of
// wavefunction products lies in the density sphere, where the Laplacian is taken, so this is the same
// tau to rounding. The sum of squares is positive term by term; the second form is positive only up to
// the rounding of the transforms (1e-16 of the largest values, as the gradient of the density is that the
// functional takes with it). It is the default; set_tau_form(false) selects the gradients.
// `weight` holds w_k f_nks for every (ks, band): with f in [0, 2] for nspin = 1 and in [0, 1] for nspin = 2.
// Real wavefunctions (gamma_half basis) go two to a transform, or one with its T psi when tau is asked for.
#pragma once
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/rho_grid.hpp"
#include <utility>

#include "core/comm.hpp"
#include "operators/wave_fft.hpp"

namespace ldft {

class DensityBuilder {
 public:
  DensityBuilder(Device& dev, WaveFft& wfft, int nspin);

  // x[nks][nband][npw_pad], weight[nks][nband] (device) -> rho[nspin][nfft] (device, overwritten)
  // and, if tau is not null, tau[nspin][nfft] (one more transform per wavefunction; three with gradients).
  // nused: bands from nused on have weight exactly zero in every channel and are left out (a real
  // wavefunction basis only: there a channel's bands are one run; -1: all bands). The fused path of complex
  // wavefunctions leaves out every wavefunction of weight exactly zero by itself.
  template <class R>
  void build(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau = nullptr, int nused = -1);
  void set_tau_form(bool paired) { tau_paired_ = paired; }
  // Complex wavefunctions on pruned grids (WaveFft::fused_k): the y-z transforms of the occupied slabs, then
  // the x transforms in registers adding w |psi|^2 into rho (fused_x_density), and with tau (the paired
  // form only) psi and T psi side by side (fused_x_density_pair), for the wavefunctions whose weight is not
  // exactly zero. No atomics: the same density bit for bit from run to run (called by build; public for its
  // device lambdas).
  template <class R>
  void build_fused_k(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau);
  // Real wavefunctions on pruned grids (WaveFft::fused): the boxes of to_real_gamma's y-z transforms, then
  // the x transforms in registers adding the weighted squares (fused_x_density_gamma), the same bit for bit
  // from run to run.
  template <class R>
  void build_fused_gamma(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau, int nused);
  // A grid of their own for the wavefunctions (see Hamiltonian::set_dual): build() then lets `on_small`
  // accumulate on the small grid, where the density and tau of the wavefunctions are exact, and carries
  // them to this builder's fine grid by their Fourier coefficients.
  // Several GPUs splitting the bands (Hamiltonian::set_band_split; one k-point): build() adds only this
  // rank's range of bands [nband q / G, nband (q + 1) / G) of each spin, a partial density the caller sums
  // over the group. Null: all bands.
  void set_band_split(Comm* c) { split_ = c; }
  // this rank's bands [first, second) of nband
  std::pair<int, int> band_range(int nband) const;
  void set_dual(RhoGrid& fine, RhoGrid& small, DensityBuilder& on_small) {
    fine_ = &fine;
    small_ = &small;
    sub_ = &on_small;
  }

 private:
  RhoGrid* fine_ = nullptr;
  RhoGrid* small_ = nullptr;
  DensityBuilder* sub_ = nullptr;
  Device& dev_;
  const PwBasis& basis_;
  WaveFft& wfft_;
  int nspin_;
  bool tau_paired_ = true;
  Comm* split_ = nullptr;
};

}  // namespace ldft
