#include "operators/hamiltonian.hpp"

#include <algorithm>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft {

Hamiltonian::Hamiltonian(Device& dev, WaveFft& wfft, const NonlocalProjectors& nl, int nspin)
    : dev_(dev), basis_(wfft.basis()), wfft_(wfft), nl_(nl), nspin_(nspin) {}

void Hamiltonian::apply_local(const c64* x, c64* hx, int nband) {
  LDFT_REQUIRE(veff_ != nullptr, "Hamiltonian: no potential set");
  ScopedTimer timer(dev_, "H local (FFT)");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i64 total = static_cast<i64>(nks()) * nband;
  const i32* fidx = basis_.d_fft_index();
  const double* kin = basis_.d_kin();
  const double* veff = veff_;
  c64* box = wfft_.box();
  const double inv_n = 1.0 / static_cast<double>(n);
  const int batch = wfft_.batch();
  for (i64 w0 = 0; w0 < total; w0 += batch) {
    const int nb = static_cast<int>(std::min<i64>(batch, total - w0));
    wfft_.to_real(x, w0, nb, nband);
    parallel_for(dev_, static_cast<i64>(nb) * n, [=] __device__(i64 i) {
      const i64 r = i % n, w = w0 + i / n;
      const int spin = static_cast<int>((w / nband) / nk);
      box[i] = box[i] * (veff[spin * n + r] * inv_n);
    });
    wfft_.to_recip(nb);
    parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
      const int g = static_cast<int>(i % npw);
      const i64 j = i / npw, w = w0 + j;
      const int ik = static_cast<int>((w / nband) % nk);
      const i64 kg = static_cast<i64>(ik) * npw + g;
      const i32 idx = fidx[kg];
      hx[w * npw + g] = idx >= 0 ? box[j * n + idx] + x[w * npw + g] * kin[kg] : c64{0.0, 0.0};
    });
  }
}

void Hamiltonian::add_nonlocal(const c64* x, c64* hx, int nband) {
  const int nproj = nl_.nproj();
  if (nproj == 0) return;
  ScopedTimer timer(dev_, "H non-local (GEMM)");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 nvec = static_cast<i64>(nks()) * nband;
  ArenaScope scope(dev_.arena());
  c64* p = dev_.arena().alloc<c64>(nvec * nproj);
  c64* dp = dev_.arena().alloc<c64>(nvec * nproj);
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  for (int s = 0; s < nspin_; ++s)  // P = B^H X
    gemm_batched(dev_, 'C', 'N', nproj, nband, npw, c64{1.0, 0.0}, nl_.d_table(), npw, nl_.table_stride(),
                 x + s * nk * sx, npw, sx, c64{0.0, 0.0}, p + s * nk * sp, nproj, sp, nk);
  nl_.apply_d(p, dp, nvec, nband);
  for (int s = 0; s < nspin_; ++s)  // HX += B (D P)
    gemm_batched(dev_, 'N', 'N', npw, nband, nproj, c64{1.0, 0.0}, nl_.d_table(), npw, nl_.table_stride(),
                 dp + s * nk * sp, nproj, sp, c64{1.0, 0.0}, hx + s * nk * sx, npw, sx, nk);
}

void Hamiltonian::apply(const c64* x, c64* hx, int nband) {
  apply_local(x, hx, nband);
  add_nonlocal(x, hx, nband);
  napply_ += static_cast<i64>(nks()) * nband;
}

}  // namespace ldft
