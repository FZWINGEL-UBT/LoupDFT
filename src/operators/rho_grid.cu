#include "operators/rho_grid.hpp"

#include "core/parallel_for.cuh"

namespace ldft {

RhoGrid::RhoGrid(Device& dev, const PwBasis& basis, Fft3d& fft)
    : dev_(dev), basis_(basis), fft_(fft), n_(basis.nfft()), ng_(basis.ng()) {
  LDFT_REQUIRE(fft.max_batch() >= 3, "RhoGrid needs an FFT object planned for batches of 3");
  box_ = dev.arena().alloc<c64>(3 * n_);
}

void RhoGrid::spectral_transfer(RhoGrid& from, const double* v, double* out, int nfields) {
  c64* src = from.box_;
  c64* dst = box_;
  const i64 nf = from.n_, nt = n_;
  const int ng = ng_ < from.ng_ ? ng_ : from.ng_;
  const i32* src_idx = from.basis_.d_rho_index();
  const i32* dst_idx = basis_.d_rho_index();
  const double scale = 1.0 / static_cast<double>(nf);
  for (int s = 0; s < nfields; ++s) {
    const double* x = v + s * nf;
    double* y = out + s * nt;
    parallel_for(dev_, nf, [=] __device__(i64 r) { src[r] = c64{x[r], 0.0}; });
    from.fft_.forward(src, 1);
    dev_.zero(dst, nt * sizeof(c64));
    parallel_for(dev_, ng, [=] __device__(i64 g) { dst[dst_idx[g]] = src[src_idx[g]] * scale; });
    fft_.inverse(dst, 1);
    parallel_for(dev_, nt, [=] __device__(i64 r) { y[r] = dst[r].re; });
  }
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
