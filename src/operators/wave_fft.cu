#include "operators/wave_fft.hpp"

#include <cstdlib>
#include <type_traits>

#include "core/parallel_for.cuh"
#include "operators/fused_x.hpp"

namespace ldft {

WaveFft::WaveFft(Device& dev, const PwBasis& basis, Fft3d& fft, int batch, c64* shared_box)
    : dev_(dev), basis_(basis), fft_(fft), batch_(batch), n_(basis.nfft()) {
  LDFT_REQUIRE(batch > 0 && fft.max_batch() >= batch, "FFT object planned for too small a batch");
  box_ = shared_box ? shared_box : dev.arena().alloc<c64>(static_cast<i64>(std::max(batch, 2)) * n_);
  if (basis.gamma_half()) {
    const GSphere& s = basis.sphere(0);
    gamma_mx_ = 0;
    for (int g = 0; g < s.n(); ++g) gamma_mx_ = std::max(gamma_mx_, std::abs(static_cast<int>(s.miller[3 * g])));
  } else {
    for (int ik = 0; ik < basis.nk(); ++ik) {
      const GSphere& s = basis.sphere(ik);
      for (int g = 0; g < s.n(); ++g) k_mx_ = std::max(k_mx_, std::abs(static_cast<int>(s.miller[3 * g])));
    }
  }
  fused_ok_ = fused_x_supported(fft_.n1());
  set_pruning(true);
}

template <class R>
void WaveFft::to_recip_gamma(int nbox, bool yz_only) {
  LDFT_REQUIRE(slab_ || !yz_only, "the y-z part alone needs pruned transforms");
  if constexpr (std::is_same_v<R, float>) {
    if (yz_only && fft_.n1() == 108 && fft_.n2() == 108 && fft_.n3() == 108 &&
        try_plane_fft108(dev_, box<R>(), nbox, gamma_mx_, false))
      return;
  }
  if (slab_) fft_.slab(box<R>(), nbox, gamma_mx_, false, yz_only);
  else fft_.forward(box<R>(), nbox);
}

template <class R>
void WaveFft::to_real_gamma(const Cplx<R>* x, i64 w0, int nb, int nband, bool with_kinetic, bool yz_only) {
  LDFT_REQUIRE(slab_ || !yz_only, "the y-z part alone needs pruned transforms");
  (void)nband;
  LDFT_REQUIRE(basis_.gamma_half(), "to_real_gamma needs a basis of real wavefunctions");
  const int nbox = with_kinetic ? nb : (nb + 1) / 2;
  LDFT_REQUIRE(nb > 0 && nbox <= batch_, "wavefunction batch out of range");
  const int npw = basis_.npw_pad();
  const i64 n = n_;
  const i32* fidx = basis_.d_fft_index();
  const i32* cidx = basis_.d_fft_index_conj();
  const double* kin = basis_.d_kin();
  Cplx<R>* bx = box<R>();
  const BoxLayout lay = layout(nbox);
  if (yz_only) {
    // only the occupied slabs are read: x = 0 .. mx and x = n1 - mx .. n1 - 1
    const std::size_t slab = static_cast<std::size_t>(nbox) * lay.yz * sizeof(Cplx<R>);
    dev_.zero(bx, (gamma_mx_ + 1) * slab);
    if (gamma_mx_ > 0) dev_.zero(bx + static_cast<i64>(fft_.n1() - gamma_mx_) * nbox * lay.yz, gamma_mx_ * slab);
  } else {
    dev_.zero(bx, static_cast<std::size_t>(nbox) * n * sizeof(Cplx<R>));
  }
  parallel_for(dev_, static_cast<i64>(nbox) * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const i64 p = i / npw;
    const i32 idx = fidx[g];
    if (idx < 0) return;
    // the two functions' coefficients c = s / sqrt(2) (s at G = 0)
    const R f = g == 0 ? R(1) : R(0.70710678118654752);
    Cplx<R> a, b;
    if (with_kinetic) {
      a = x[(w0 + p) * npw + g] * f;
      b = a * static_cast<R>(kin[g]);
    } else {
      a = x[(w0 + 2 * p) * npw + g] * f;
      b = 2 * p + 1 < nb ? x[(w0 + 2 * p + 1) * npw + g] * f : Cplx<R>{0, 0};
    }
    if (g == 0) {
      bx[lay.at(p, idx)] = Cplx<R>{a.re, b.re};
    } else {
      bx[lay.at(p, idx)] = Cplx<R>{a.re - b.im, a.im + b.re};        // a + i b at G
      bx[lay.at(p, cidx[g])] = Cplx<R>{a.re + b.im, b.re - a.im};    // conj(a) + i conj(b) at -G
    }
  });
  if constexpr (std::is_same_v<R, float>) {
    if (yz_only && fft_.n1() == 108 && fft_.n2() == 108 && fft_.n3() == 108 &&
        try_plane_fft108(dev_, bx, nbox, gamma_mx_, true))
      return;
  }
  if (slab_) fft_.slab(bx, nbox, gamma_mx_, true, yz_only);
  else fft_.inverse(bx, nbox);
}

template <class R>
void WaveFft::to_slabs(const Cplx<R>* x, i64 w0, int nb, int nband, bool pair) {
  LDFT_REQUIRE(kslab_, "to_slabs needs pruned grids of complex wavefunctions");
  const int nbox = pair ? 2 * nb : nb;
  // the buffer holds batch grids in double precision, twice as many in single
  LDFT_REQUIRE(nb > 0 && nbox * sizeof(Cplx<R>) <= static_cast<std::size_t>(std::max(batch_, 2)) * sizeof(c64),
               "wavefunction batch out of range");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i32* fidx = basis_.d_fft_index();
  const double* kin = basis_.d_kin();
  Cplx<R>* bx = box<R>();
  const BoxLayout lay{n_, static_cast<i64>(fft_.n2()) * fft_.n3(), nbox, true};
  // only the occupied slabs are read: x = 0 .. mx and x = n1 - mx .. n1 - 1
  const std::size_t slab = static_cast<std::size_t>(nbox) * lay.yz * sizeof(Cplx<R>);
  dev_.zero(bx, (k_mx_ + 1) * slab);
  if (k_mx_ > 0) dev_.zero(bx + static_cast<i64>(fft_.n1() - k_mx_) * nbox * lay.yz, k_mx_ * slab);
  parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const i64 j = i / npw, w = w0 + j;
    const int ik = static_cast<int>((w / nband) % nk);
    const i64 kg = static_cast<i64>(ik) * npw + g;
    const i32 idx = fidx[kg];
    if (idx < 0) return;
    const Cplx<R> c = x[w * npw + g];
    if (pair) {
      bx[lay.at(2 * j, idx)] = c;
      bx[lay.at(2 * j + 1, idx)] = c * static_cast<R>(kin[kg]);
    } else {
      bx[lay.at(j, idx)] = c;
    }
  });
  fft_.slab(bx, nbox, k_mx_, true, true);
}

template <class R>
void WaveFft::from_slabs(int nbox) {
  fft_.slab(box<R>(), nbox, k_mx_, false, true);
}

template <class R>
void WaveFft::to_real(const Cplx<R>* x, i64 w0, int nb, int nband) {
  LDFT_REQUIRE(nb > 0 && nb <= batch_, "wavefunction batch out of range");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = n_;
  const i32* fidx = basis_.d_fft_index();
  Cplx<R>* bx = box<R>();
  dev_.zero(bx, static_cast<std::size_t>(nb) * n * sizeof(Cplx<R>));
  parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const i64 j = i / npw, w = w0 + j;
    const int ik = static_cast<int>((w / nband) % nk);
    const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
    if (idx >= 0) bx[j * n + idx] = x[w * npw + g];
  });
  fft_.inverse(bx, nb);
}

template <class R>
void WaveFft::to_real_grad(const Cplx<R>* x, i64 w0, int nb, int nband, int axis) {
  LDFT_REQUIRE(nb > 0 && nb <= batch_, "wavefunction batch out of range");
  LDFT_REQUIRE(axis >= 0 && axis < 3, "axis out of range");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = n_;
  const i32* fidx = basis_.d_fft_index();
  const double* kpg = basis_.d_kpg();
  Cplx<R>* bx = box<R>();
  dev_.zero(bx, static_cast<std::size_t>(nb) * n * sizeof(Cplx<R>));
  parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const i64 j = i / npw, w = w0 + j;
    const int ik = static_cast<int>((w / nband) % nk);
    const i64 kg = static_cast<i64>(ik) * npw + g;
    const i32 idx = fidx[kg];
    if (idx >= 0) bx[j * n + idx] = x[w * npw + g] * static_cast<R>(kpg[3 * kg + axis]);
  });
  fft_.inverse(bx, nb);
}

template <class R>
void WaveFft::to_recip(int nb) {
  fft_.forward(box<R>(), nb);
}

template <class R>
void WaveFft::to_real_pair(const Cplx<R>* x, i64 w0, int nb, int nband) {
  LDFT_REQUIRE(nb > 0 && nb <= pair_batch<R>(), "wavefunction batch out of range");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = n_;
  const i32* fidx = basis_.d_fft_index();
  const double* kin = basis_.d_kin();
  Cplx<R>* a = box<R>();
  Cplx<R>* b = pair_box<R>();
  dev_.zero(a, static_cast<std::size_t>(nb) * n * sizeof(Cplx<R>));
  dev_.zero(b, static_cast<std::size_t>(nb) * n * sizeof(Cplx<R>));
  parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const i64 j = i / npw, w = w0 + j;
    const int ik = static_cast<int>((w / nband) % nk);
    const i64 kg = static_cast<i64>(ik) * npw + g;
    const i32 idx = fidx[kg];
    if (idx >= 0) {
      const Cplx<R> c = x[w * npw + g];
      a[j * n + idx] = c;
      b[j * n + idx] = c * static_cast<R>(kin[kg]);
    }
  });
  fft_.inverse(a, nb);
  fft_.inverse(b, nb);
}

template <class R>
void WaveFft::to_recip_pair(int nb) {
  fft_.forward(box<R>(), nb);
  fft_.forward(pair_box<R>(), nb);
}

void WaveFft::add_laplacian(const double* f, double* out, double scale) {
  const i64 n = n_;
  const int ng = basis_.ng();
  const i32* ridx = basis_.d_rho_index();
  const double* g2 = basis_.d_rho_g2();
  ArenaScope scope(dev_.arena());
  c64* sphere = dev_.arena().alloc<c64>(ng);
  c64* bx = box_;
  const double fac = -scale / static_cast<double>(n);
  parallel_for(dev_, n, [=] __device__(i64 i) { bx[i] = c64{f[i], 0.0}; });
  fft_.forward(bx, 1);
  parallel_for(dev_, ng, [=] __device__(i64 g) { sphere[g] = bx[ridx[g]] * (fac * g2[g]); });
  dev_.zero(bx, static_cast<std::size_t>(n) * sizeof(c64));
  parallel_for(dev_, ng, [=] __device__(i64 g) { bx[ridx[g]] = sphere[g]; });
  fft_.inverse(bx, 1);
  parallel_for(dev_, n, [=] __device__(i64 i) { out[i] += bx[i].re; });
  dev_.sync();  // sphere is scratch
}

template void WaveFft::to_real<double>(const c64*, i64, int, int);
template void WaveFft::to_real<float>(const c32*, i64, int, int);
template void WaveFft::to_real_grad<double>(const c64*, i64, int, int, int);
template void WaveFft::to_real_grad<float>(const c32*, i64, int, int, int);
template void WaveFft::to_recip<double>(int);
template void WaveFft::to_recip<float>(int);
template void WaveFft::to_real_pair<double>(const c64*, i64, int, int);
template void WaveFft::to_real_pair<float>(const c32*, i64, int, int);
template void WaveFft::to_recip_pair<double>(int);
template void WaveFft::to_recip_pair<float>(int);
template void WaveFft::to_slabs<double>(const c64*, i64, int, int, bool);
template void WaveFft::to_slabs<float>(const c32*, i64, int, int, bool);
template void WaveFft::from_slabs<double>(int);
template void WaveFft::from_slabs<float>(int);
template void WaveFft::to_recip_gamma<double>(int, bool);
template void WaveFft::to_recip_gamma<float>(int, bool);
template void WaveFft::to_real_gamma<double>(const c64*, i64, int, int, bool, bool);
template void WaveFft::to_real_gamma<float>(const c32*, i64, int, int, bool, bool);

}  // namespace ldft
