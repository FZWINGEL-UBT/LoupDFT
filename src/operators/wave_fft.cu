#include "operators/wave_fft.hpp"

#include "core/parallel_for.cuh"

namespace ldft {

WaveFft::WaveFft(Device& dev, const PwBasis& basis, Fft3d& fft, int batch)
    : dev_(dev), basis_(basis), fft_(fft), batch_(batch), n_(basis.nfft()) {
  LDFT_REQUIRE(batch > 0 && fft.max_batch() >= batch, "FFT object planned for too small a batch");
  box_ = dev.arena().alloc<c64>(static_cast<i64>(std::max(batch, 2)) * n_);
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

}  // namespace ldft
