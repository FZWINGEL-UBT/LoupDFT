// Layer 3 (operators): transforms between the density sphere and the real-space grid.
//
// A field on the sphere is f(G), |G|^2 / 2 <= 4 ecut, with f(r) = sum_G f(G) exp(i G.r).
// Real-space fields are real, [nfft] doubles; vector fields are [3][nfft].
//
// The fields are real, so their transforms are real-to-complex ones on half of the spectrum (m3 >= 0; the
// default, seventh external review, 28 Nov 2026: the chain density -> gradient -> divergence of a 54^3 grid
// 0.99 -> 0.60 ms on an RTX A4000). A sphere coefficient is read from the half box directly or as the
// conjugate of its partner at -G; coefficients given on the sphere are made Hermitian on the way in,
// (f(G) + conj f(-G)) / 2, which is what taking the real part after a complex transform did.
#pragma once
#include "core/device.hpp"
#include "crystal/pw_basis.hpp"
#include "numerics/fft3d.hpp"

namespace ldft {

class RhoGrid {
 public:
  // fft: at least batch 3. real_fft = false: complex transforms of the whole box (the reference).
  RhoGrid(Device& dev, const PwBasis& basis, Fft3d& fft, bool real_fft = true);
  bool real_fft() const { return half_; }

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
  c64* box_;  // [3][nfft] work boxes, or [3][nhalf] half spectra
  bool half_ = false;
  i64 nh_ = 0;               // n1 n2 (n3 / 2 + 1)
  i32* code_ = nullptr;      // [ng]: c > 0: the coefficient is box[c - 1]; c < 0: the conjugate of box[-c - 1]
  i32* partner_ = nullptr;   // [ng]: the sphere index of -G
};

}  // namespace ldft
