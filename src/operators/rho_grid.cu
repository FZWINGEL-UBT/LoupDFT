#include "operators/rho_grid.hpp"

#include "core/parallel_for.cuh"

namespace ldft {

RhoGrid::RhoGrid(Device& dev, const PwBasis& basis)
    : dev_(dev),
      basis_(basis),
      fft_(dev, basis.fft_dims()[0], basis.fft_dims()[1], basis.fft_dims()[2]),
      n_(basis.nfft()),
      ng_(basis.ng()) {
  box_ = dev.arena().alloc<c64>(3 * n_);
  fft_.prepare(1, false);
  fft_.prepare(3, false);
}

void RhoGrid::g_to_r(const c64* fg, double* fr) {
  c64* box = box_;
  const i32* idx = basis_.d_rho_index();
  dev_.zero(box, n_ * sizeof(c64));
  parallel_for(dev_, ng_, [=] __device__(i64 g) { box[idx[g]] = fg[g]; });
  fft_.inverse(box, 1);
  parallel_for(dev_, n_, [=] __device__(i64 r) { fr[r] = box[r].re; });
}

void RhoGrid::r_to_g(const double* fr, c64* fg) {
  c64* box = box_;
  const i32* idx = basis_.d_rho_index();
  const double inv_n = 1.0 / static_cast<double>(n_);
  parallel_for(dev_, n_, [=] __device__(i64 r) { box[r] = c64{fr[r], 0.0}; });
  fft_.forward(box, 1);
  parallel_for(dev_, ng_, [=] __device__(i64 g) { fg[g] = box[idx[g]] * inv_n; });
}

void RhoGrid::grad_g_to_r(const c64* fg, double* grad) {
  c64* box = box_;
  const i32* idx = basis_.d_rho_index();
  const double* gv = basis_.d_rho_g();
  const i64 n = n_;
  dev_.zero(box, 3 * n_ * sizeof(c64));
  parallel_for(dev_, ng_, [=] __device__(i64 g) {
    const c64 f = fg[g];
    for (int a = 0; a < 3; ++a) {
      const double ga = gv[3 * g + a];
      box[a * n + idx[g]] = c64{-ga * f.im, ga * f.re};  // i G_a f
    }
  });
  fft_.inverse(box, 3);
  parallel_for(dev_, 3 * n_, [=] __device__(i64 r) { grad[r] = box[r].re; });
}

void RhoGrid::div_r_to_g(const double* h, c64* out) {
  c64* box = box_;
  const i32* idx = basis_.d_rho_index();
  const double* gv = basis_.d_rho_g();
  const i64 n = n_;
  const double inv_n = 1.0 / static_cast<double>(n_);
  parallel_for(dev_, 3 * n_, [=] __device__(i64 r) { box[r] = c64{h[r], 0.0}; });
  fft_.forward(box, 3);
  parallel_for(dev_, ng_, [=] __device__(i64 g) {
    double re = 0.0, im = 0.0;
    for (int a = 0; a < 3; ++a) {
      const double ga = gv[3 * g + a];
      const c64 f = box[a * n + idx[g]];
      re -= ga * f.im;
      im += ga * f.re;
    }
    out[g] = c64{re * inv_n, im * inv_n};
  });
}

}  // namespace ldft
