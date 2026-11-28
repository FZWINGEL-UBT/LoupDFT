#include "operators/wave_fft.hpp"

#include "core/parallel_for.cuh"

namespace ldft {

WaveFft::WaveFft(Device& dev, const PwBasis& basis, Fft3d& fft, int batch)
    : dev_(dev), basis_(basis), fft_(fft), batch_(batch), n_(basis.nfft()) {
  LDFT_REQUIRE(batch > 0 && fft.max_batch() >= batch, "FFT object planned for too small a batch");
  box_ = dev.arena().alloc<c64>(static_cast<i64>(batch) * n_);
}

void WaveFft::to_real(const c64* x, i64 w0, int nb, int nband) {
  LDFT_REQUIRE(nb > 0 && nb <= batch_, "wavefunction batch out of range");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = n_;
  const i32* fidx = basis_.d_fft_index();
  c64* box = box_;
  dev_.zero(box, static_cast<std::size_t>(nb) * n * sizeof(c64));
  parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % npw);
    const i64 j = i / npw, w = w0 + j;
    const int ik = static_cast<int>((w / nband) % nk);
    const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
    if (idx >= 0) box[j * n + idx] = x[w * npw + g];
  });
  fft_.inverse(box, nb);
}

void WaveFft::to_recip(int nb) { fft_.forward(box_, nb); }

}  // namespace ldft
