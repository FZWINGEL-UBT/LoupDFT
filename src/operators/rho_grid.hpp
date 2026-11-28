// Layer 3 (operators): transforms between the density sphere and the real-space grid.
//
// A field on the sphere is f(G), |G|^2 / 2 <= 4 ecut, with f(r) = sum_G f(G) exp(i G.r).
// Real-space fields are real, [nfft] doubles; vector fields are [3][nfft].
#pragma once
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "numerics/fft3d.hpp"

namespace ldft {

class RhoGrid {
 public:
  RhoGrid(Device& dev, const PwBasis& basis, Fft3d& fft);  // fft: at least batch 3

  const PwBasis& basis() const { return basis_; }
  i64 nfft() const { return n_; }
  int ng() const { return ng_; }
  Fft3d& fft() { return fft_; }

  // out[nfields][nfft of this grid] = the fields v[nfields][nfft of from], carried over by their Fourier
  // coefficients on the smaller of the two density spheres (the other coefficients are dropped or zero).
  // The smaller sphere's plane waves must be the first ones of the larger sphere, in the same order.
  void spectral_transfer(RhoGrid& from, const double* v, double* out, int nfields);

  // f(r) from f(G) (the real part; the imaginary part vanishes for Hermitian f(G))
  void g_to_r(const c64* fg, double* fr);
  // f(G) = (1/N) sum_r f(r) exp(-i G.r), truncated to the sphere
  void r_to_g(const double* fr, c64* fg);
  // grad[a][r] = d f / d x_a
  void grad_g_to_r(const c64* fg, double* grad);
  // out(G) = sum_a i G_a h_a(G): the divergence of the real vector field h[3][nfft], on the sphere
  void div_r_to_g(const double* h, c64* out);

 private:
  Device& dev_;
  const PwBasis& basis_;
  Fft3d& fft_;
  i64 n_;
  int ng_;
  c64* box_;  // [3][nfft] work boxes
};

}  // namespace ldft
