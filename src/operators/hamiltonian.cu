#include "operators/hamiltonian.hpp"

#include <algorithm>
#include <type_traits>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft {

Hamiltonian::Hamiltonian(Device& dev, WaveFft& wfft, const NonlocalProjectors& nl, int nspin)
    : dev_(dev), basis_(wfft.basis()), wfft_(wfft), nl_(nl), nspin_(nspin) {}

template <class R>
void Hamiltonian::apply_local(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  LDFT_REQUIRE(veff_ != nullptr, "Hamiltonian: no potential set");
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "H local (FFT)" : "H local (FFT, single)");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i64 total = static_cast<i64>(nks()) * nband;
  const i32* fidx = basis_.d_fft_index();
  const double* kin = basis_.d_kin();
  const double* veff = veff_;
  Cplx<R>* box = wfft_.box<R>();
  const double inv_n = 1.0 / static_cast<double>(n);
  const int batch = wfft_.batch();
  for (i64 w0 = 0; w0 < total; w0 += batch) {
    const int nb = static_cast<int>(std::min<i64>(batch, total - w0));
    wfft_.to_real(x, w0, nb, nband);
    parallel_for(dev_, static_cast<i64>(nb) * n, [=] __device__(i64 i) {
      const i64 r = i % n, w = w0 + i / n;
      const int spin = static_cast<int>((w / nband) / nk);
      box[i] = box[i] * static_cast<R>(veff[spin * n + r] * inv_n);
    });
    wfft_.to_recip<R>(nb);
    parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
      const int g = static_cast<int>(i % npw);
      const i64 j = i / npw, w = w0 + j;
      const int ik = static_cast<int>((w / nband) % nk);
      const i64 kg = static_cast<i64>(ik) * npw + g;
      const i32 idx = fidx[kg];
      hx[w * npw + g] = idx >= 0 ? box[j * n + idx] + x[w * npw + g] * static_cast<R>(kin[kg]) : Cplx<R>{0, 0};
    });
  }
}

template <class R>
void Hamiltonian::add_nonlocal(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  const int nproj = nl_.nproj();
  if (nproj == 0) return;
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "H non-local (GEMM)" : "H non-local (GEMM, single)");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 nvec = static_cast<i64>(nks()) * nband;
  ArenaScope scope(dev_.arena());
  Cplx<R>* p = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  Cplx<R>* dp = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  const Cplx<R>* table = nl_.table<R>();
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  for (int s = 0; s < nspin_; ++s)  // P = B^H X
    gemm_batched(dev_, 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), x + s * nk * sx, npw,
                 sx, Cplx<R>{0, 0}, p + s * nk * sp, nproj, sp, nk);
  nl_.apply_d(p, dp, nvec, nband);
  for (int s = 0; s < nspin_; ++s)  // HX += B (D P)
    gemm_batched(dev_, 'N', 'N', npw, nband, nproj, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), dp + s * nk * sp,
                 nproj, sp, Cplx<R>{1, 0}, hx + s * nk * sx, npw, sx, nk);
  dev_.sync();  // p and dp are scratch
}

template <class R>
void Hamiltonian::apply(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  apply_local(x, hx, nband);
  add_nonlocal(x, hx, nband);
  napply_ += static_cast<i64>(nks()) * nband;
}

template void Hamiltonian::apply<double>(const c64*, c64*, int);
template void Hamiltonian::apply<float>(const c32*, c32*, int);
template void Hamiltonian::apply_local<double>(const c64*, c64*, int);
template void Hamiltonian::apply_local<float>(const c32*, c32*, int);
template void Hamiltonian::add_nonlocal<double>(const c64*, c64*, int);
template void Hamiltonian::add_nonlocal<float>(const c32*, c32*, int);

}  // namespace ldft
