#pragma once
#include <algorithm>

#include "core/parallel_for.cuh"
#include "operators/wave_fft.hpp"

namespace ldft {

// Full complex basis: u and its three Cartesian momentum components, [4][batch][nfft].
// Like WaveFft::to_real and to_real_grad, only the first nb grids of each field are live.
template <class R>
inline void nmr_current_boxes(Device& dev, WaveFft& wave, const c64* coeff, i64 w0, int nb, int nband, int batch,
                              Cplx<R>* boxes) {
  const PwBasis& basis = wave.basis();
  LDFT_REQUIRE(!basis.gamma_half() && nb > 0 && nb <= batch, "NMR: invalid complex wavefunction batch");
  const int nk = basis.nk(), npw = basis.npw_pad();
  const i32* fidx = basis.d_fft_index();
  const double* kpg = basis.d_kpg();
  const i64 n = wave.nfft(), stride = batch * n;
  coeff += w0 * npw;

  // A full tile is one contiguous run. On a tail, skip the gaps between fields both
  // when clearing the reciprocal grids and when transforming them in place.
  const int fields = nb == batch ? 4 : 1;
  const int count = fields * nb;
  for (int f = 0; f < 4; f += fields) dev.zero(boxes + f * stride, count * n * sizeof(Cplx<R>));
  parallel_for(dev, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
    const i64 j = i / npw, ik = ((w0 + j) / nband) % nk;
    const i64 kg = ik * npw + i % npw;
    const i32 idx = fidx[kg];
    if (idx < 0) return;
    const Cplx<R> c{R(coeff[i].re), R(coeff[i].im)};
    const i64 r = j * n + idx;
    boxes[r] = c;
    for (int a = 0; a < 3; ++a) boxes[(a + 1) * stride + r] = c * R(kpg[3 * kg + a]);
  });

  Fft3d& fft = wave.fft();
  for (int f = 0; f < 4; f += fields)
    for (int j = 0; j < count; j += fft.max_batch())
      fft.inverse(boxes + f * stride + j * n, std::min(count - j, fft.max_batch()));
}

// <u|J^p_a|X> = -(1/2) [conj(pu) x + conj(u) px]; Re[-i z] = Im z.
// Accumulate in double even when the four inverse transforms use floats.
template <class R>
inline void nmr_accumulate_current(Device& dev, const Cplx<R>* ubox, const Cplx<R>* xbox, i64 nfft, int batch,
                                   int nb, bool minus_i, double pref, double* jb) {
  const i64 bs = static_cast<i64>(batch) * nfft;
  parallel_for(dev, nfft, [=] __device__(i64 rr) {
    double acc[3] = {0.0, 0.0, 0.0};
    for (int t = 0; t < nb; ++t) {
      const i64 i = t * nfft + rr;
      const auto u = ubox[i], x = xbox[i];
      for (int a = 0; a < 3; ++a) {
        const auto pu = ubox[(a + 1) * bs + i], px = xbox[(a + 1) * bs + i];
        const double v = minus_i ? (double(pu.re) * x.im - double(pu.im) * x.re) +
                                       (double(u.re) * px.im - double(u.im) * px.re)
                                 : (double(pu.re) * x.re + double(pu.im) * x.im) +
                                       (double(u.re) * px.re + double(u.im) * px.im);
        acc[a] += -0.5 * v;
      }
    }
    for (int a = 0; a < 3; ++a) jb[a * nfft + rr] += pref * acc[a];
  });
}

}  // namespace ldft
