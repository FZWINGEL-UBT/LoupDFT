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
  const double* vtau = vtau_;
  const double* kpg = basis_.d_kpg();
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
    if (!vtau) continue;
    // -(1/2) div (v_tau grad psi)
    for (int axis = 0; axis < 3; ++axis) {
      wfft_.to_real_grad(x, w0, nb, nband, axis);
      parallel_for(dev_, static_cast<i64>(nb) * n, [=] __device__(i64 i) {
        const i64 r = i % n, w = w0 + i / n;
        const int spin = static_cast<int>((w / nband) / nk);
        box[i] = box[i] * static_cast<R>(0.5 * vtau[spin * n + r] * inv_n);
      });
      wfft_.to_recip<R>(nb);
      parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const i64 j = i / npw, w = w0 + j;
        const int ik = static_cast<int>((w / nband) % nk);
        const i64 kg = static_cast<i64>(ik) * npw + g;
        const i32 idx = fidx[kg];
        if (idx >= 0) hx[w * npw + g] = hx[w * npw + g] + box[j * n + idx] * static_cast<R>(kpg[3 * kg + axis]);
      });
    }
  }
}

template <class R>
void Hamiltonian::apply_potential(const Cplx<R>* x, Cplx<R>* out, int nband, const double* v) {
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "potential change (FFT)" : "potential change (FFT, single)");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i64 total = static_cast<i64>(nks()) * nband;
  const i32* fidx = basis_.d_fft_index();
  Cplx<R>* box = wfft_.box<R>();
  const double inv_n = 1.0 / static_cast<double>(n);
  const int batch = wfft_.batch();
  for (i64 w0 = 0; w0 < total; w0 += batch) {
    const int nb = static_cast<int>(std::min<i64>(batch, total - w0));
    wfft_.to_real(x, w0, nb, nband);
    parallel_for(dev_, static_cast<i64>(nb) * n, [=] __device__(i64 i) {
      const i64 r = i % n, w = w0 + i / n;
      const int spin = static_cast<int>((w / nband) / nk);
      box[i] = box[i] * static_cast<R>(v[spin * n + r] * inv_n);
    });
    wfft_.to_recip<R>(nb);
    parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
      const int g = static_cast<int>(i % npw);
      const i64 j = i / npw, w = w0 + j;
      const int ik = static_cast<int>((w / nband) % nk);
      const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
      out[w * npw + g] = idx >= 0 ? box[j * n + idx] : Cplx<R>{0, 0};
    });
  }
}

void Hamiltonian::tau_strain(const c64* x, const double* weight, int nband, double* out6) const {
  for (int c = 0; c < 6; ++c) out6[c] = 0.0;
  if (!vtau_) return;
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i64 total = static_cast<i64>(nks()) * nband;
  const i32* fidx = basis_.d_fft_index();
  const double* vtau = vtau_;
  const double* kpg = basis_.d_kpg();
  c64* box = wfft_.box<double>();
  const double inv_n = 1.0 / static_cast<double>(n);
  const int batch = wfft_.batch();
  double t[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  for (i64 w0 = 0; w0 < total; w0 += batch) {
    const int nb = static_cast<int>(std::min<i64>(batch, total - w0));
    for (int axis = 0; axis < 3; ++axis) {
      wfft_.to_real_grad(x, w0, nb, nband, axis);
      parallel_for(dev_, static_cast<i64>(nb) * n, [=] __device__(i64 i) {
        const i64 r = i % n, w = w0 + i / n;
        const int spin = static_cast<int>((w / nband) / nk);
        box[i] = box[i] * (vtau[spin * n + r] * inv_n);
      });
      wfft_.to_recip<double>(nb);
      // sum_G (k+G)_b conj(c_G) FFT[v_tau IFFT[(k+G)_a c]](G)
      const auto s = reduce_sum<3>(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i, double* acc) {
        const int g = static_cast<int>(i % npw);
        const i64 j = i / npw, w = w0 + j;
        const int ik = static_cast<int>((w / nband) % nk);
        const i64 kg = static_cast<i64>(ik) * npw + g;
        const i32 idx = fidx[kg];
        if (idx < 0) return;
        const c64 u = box[j * n + idx], c = x[w * npw + g];
        const double re = weight[w] * (c.re * u.re + c.im * u.im);
        acc[0] += re * kpg[3 * kg];
        acc[1] += re * kpg[3 * kg + 1];
        acc[2] += re * kpg[3 * kg + 2];
      });
      for (int b = 0; b < 3; ++b) t[axis][b] += s[b];
    }
  }
  const int ia[6] = {0, 1, 2, 1, 0, 0}, ib[6] = {0, 1, 2, 2, 2, 1};
  for (int c = 0; c < 6; ++c) out6[c] = 0.5 * (t[ia[c]][ib[c]] + t[ib[c]][ia[c]]);
}

template <class R>
void Hamiltonian::add_nonlocal(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  add_projectors(nl_, x, hx, nband);
  if (hub_) add_projectors(*hub_, x, hx, nband);
}

template <class R>
void Hamiltonian::add_projectors(const NonlocalProjectors& nl_, const Cplx<R>* x, Cplx<R>* hx, int nband) {
  const int nproj = nl_.nproj();
  if (nproj == 0) return;
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "H non-local (GEMM)" : "H non-local (GEMM, single)");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 nvec = static_cast<i64>(nks()) * nband;
  ArenaScope scope(dev_.arena());
  Cplx<R>* p = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  Cplx<R>* dp = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  const Cplx<R>* table = nl_.table<R>();
  LDFT_REQUIRE(table != nullptr, "projectors were not built in this precision");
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
template void Hamiltonian::apply_potential<double>(const c64*, c64*, int, const double*);
template void Hamiltonian::apply_potential<float>(const c32*, c32*, int, const double*);
template void Hamiltonian::add_nonlocal<double>(const c64*, c64*, int);
template void Hamiltonian::add_nonlocal<float>(const c32*, c32*, int);
template void Hamiltonian::add_projectors<double>(const NonlocalProjectors&, const c64*, c64*, int);
template void Hamiltonian::add_projectors<float>(const NonlocalProjectors&, const c32*, c32*, int);

}  // namespace ldft
