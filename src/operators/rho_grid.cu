#include "operators/rho_grid.hpp"

#include <cstdint>
#include <vector>

#include "core/parallel_for.cuh"

namespace ldft {

RhoGrid::RhoGrid(Device& dev, const PwBasis& basis, Fft3d& fft, bool real_fft)
    : dev_(dev), basis_(basis), fft_(fft), n_(basis.nfft()), ng_(basis.ng()), half_(real_fft) {
  LDFT_REQUIRE(fft.max_batch() >= 3, "RhoGrid needs an FFT object planned for batches of 3");
  if (!half_) {
    box_ = dev.arena().alloc<c64>(3 * n_);
    return;
  }
  const auto dims = basis.fft_dims();
  const int nx = dims[0], ny = dims[1], nz = dims[2], hz = nz / 2 + 1;
  nh_ = fft.half_size();
  const auto& idx = basis.rho_sphere().fft_index;
  std::vector<i32> where(static_cast<std::size_t>(n_), -1), code(ng_), partner(ng_);
  for (int g = 0; g < ng_; ++g) where[idx[g]] = g;
  for (int g = 0; g < ng_; ++g) {
    const int x = idx[g] / (ny * nz), y = (idx[g] / nz) % ny, z = idx[g] % nz;
    const int xn = x ? nx - x : 0, yn = y ? ny - y : 0, zn = z ? nz - z : 0;  // the box position of -G
    partner[g] = where[(static_cast<i64>(xn) * ny + yn) * nz + zn];
    LDFT_REQUIRE(partner[g] >= 0, "the density sphere holds a vector without its negative");
    code[g] = z < hz ? (x * ny + y) * hz + z + 1 : -((xn * ny + yn) * hz + zn + 1);
  }
  code_ = dev.arena().alloc<i32>(ng_);
  partner_ = dev.arena().alloc<i32>(ng_);
  dev.upload(code_, code.data(), ng_ * sizeof(i32));
  dev.upload(partner_, partner.data(), ng_ * sizeof(i32));
  box_ = dev.arena().alloc<c64>(3 * nh_);
}

namespace {

__device__ inline c64 half_value(const c64* box, i32 code) {
  if (code > 0) return box[code - 1];
  const c64 v = box[-code - 1];
  return c64{v.re, -v.im};
}

// The real transforms want their real array on a 16-byte boundary: the second spin's field of an odd grid
// is not (a copy then).
void real_forward(Device& dev, Fft3d& fft, i64 nr, const double* r, c64* g, int batch) {
  ArenaScope scope(dev.arena());
  if (reinterpret_cast<std::uintptr_t>(r) % 16) {
    double* aligned = dev.arena().alloc<double>(nr);
    dev.copy(aligned, r, nr * sizeof(double));
    fft.forward_real(aligned, g, batch);
    dev.sync();  // the copy is scratch
    return;
  }
  fft.forward_real(r, g, batch);
}

void real_inverse(Device& dev, Fft3d& fft, i64 nr, c64* g, double* r, int batch) {
  if (reinterpret_cast<std::uintptr_t>(r) % 16 == 0) {
    fft.inverse_real(g, r, batch);
    return;
  }
  ArenaScope scope(dev.arena());
  double* aligned = dev.arena().alloc<double>(nr);
  fft.inverse_real(g, aligned, batch);
  dev.copy(r, aligned, nr * sizeof(double));
  dev.sync();
}

}  // namespace

void RhoGrid::spectral_transfer(RhoGrid& from, const double* v, double* out, int nfields) {
  c64* src = from.box_;
  c64* dst = box_;
  const i64 nf = from.n_, nt = n_;
  const int ng = ng_ < from.ng_ ? ng_ : from.ng_;
  const i32* src_idx = from.basis_.d_rho_index();
  const i32* dst_idx = basis_.d_rho_index();
  const double scale = 1.0 / static_cast<double>(nf);
  if (half_ || from.half_) {
    LDFT_REQUIRE(half_ && from.half_, "spectral_transfer between grids of different transforms");
    const i32 *sc = from.code_, *dc = code_;
    for (int s = 0; s < nfields; ++s) {
      real_forward(dev_, from.fft_, nf, v + s * nf, src, 1);
      dev_.zero(dst, nh_ * sizeof(c64));
      parallel_for(dev_, ng, [=] __device__(i64 g) {
        if (dc[g] > 0) dst[dc[g] - 1] = half_value(src, sc[g]) * scale;
      });
      real_inverse(dev_, fft_, nt, dst, out + s * nt, 1);
    }
    return;
  }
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
  if (half_) {
    const i32 *code = code_, *neg = partner_;
    dev_.zero(box, nh_ * sizeof(c64));
    parallel_for(dev_, ng_, [=] __device__(i64 g) {
      if (code[g] <= 0) return;
      const c64 a = fg[g], b = fg[neg[g]];
      box[code[g] - 1] = c64{0.5 * (a.re + b.re), 0.5 * (a.im - b.im)};
    });
    real_inverse(dev_, fft_, n_, box, fr, 1);
    return;
  }
  dev_.zero(box, n_ * sizeof(c64));
  parallel_for(dev_, ng_, [=] __device__(i64 g) { box[idx[g]] = fg[g]; });
  fft_.inverse(box, 1);
  parallel_for(dev_, n_, [=] __device__(i64 r) { fr[r] = box[r].re; });
}

void RhoGrid::r_to_g(const double* fr, c64* fg) {
  c64* box = box_;
  const i32* idx = basis_.d_rho_index();
  const double inv_n = 1.0 / static_cast<double>(n_);
  if (half_) {
    const i32* code = code_;
    real_forward(dev_, fft_, n_, fr, box, 1);
    parallel_for(dev_, ng_, [=] __device__(i64 g) { fg[g] = half_value(box, code[g]) * inv_n; });
    return;
  }
  parallel_for(dev_, n_, [=] __device__(i64 r) { box[r] = c64{fr[r], 0.0}; });
  fft_.forward(box, 1);
  parallel_for(dev_, ng_, [=] __device__(i64 g) { fg[g] = box[idx[g]] * inv_n; });
}

void RhoGrid::grad_g_to_r(const c64* fg, double* grad) {
  c64* box = box_;
  const i32* idx = basis_.d_rho_index();
  const double* gv = basis_.d_rho_g();
  const i64 n = n_;
  if (half_) {
    const i32 *code = code_, *neg = partner_;
    const i64 nh = nh_;
    dev_.zero(box, 3 * nh * sizeof(c64));
    parallel_for(dev_, ng_, [=] __device__(i64 g) {
      if (code[g] <= 0) return;
      const c64 a = fg[g], b = fg[neg[g]];
      const double re = 0.5 * (a.re + b.re), im = 0.5 * (a.im - b.im);
      for (int c = 0; c < 3; ++c) {
        const double ga = gv[3 * g + c];
        box[c * nh + code[g] - 1] = c64{-ga * im, ga * re};  // i G_a f
      }
    });
    real_inverse(dev_, fft_, 3 * n, box, grad, 3);
    return;
  }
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
  if (half_) {
    const i32* code = code_;
    const i64 nh = nh_;
    real_forward(dev_, fft_, 3 * n, h, box, 3);
    parallel_for(dev_, ng_, [=] __device__(i64 g) {
      double re = 0.0, im = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double ga = gv[3 * g + c];
        const c64 f = half_value(box + c * nh, code[g]);
        re -= ga * f.im;
        im += ga * f.re;
      }
      out[g] = c64{re * inv_n, im * inv_n};
    });
    return;
  }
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
