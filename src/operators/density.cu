#include "operators/density.hpp"

#include <algorithm>
#include <vector>

#include "core/parallel_for.cuh"
#include "operators/fused_x.hpp"

namespace ldft {

DensityBuilder::DensityBuilder(Device& dev, WaveFft& wfft, int nspin)
    : dev_(dev), basis_(wfft.basis()), wfft_(wfft), nspin_(nspin) {}

std::pair<int, int> DensityBuilder::band_range(int nband) const {
  if (!split_ || nband < split_->size()) return {0, nband};
  LDFT_REQUIRE(basis_.nk() == 1, "band split: one k-point");
  const int g = split_->size(), r = split_->rank();
  return {static_cast<int>(static_cast<long long>(nband) * r / g),
          static_cast<int>(static_cast<long long>(nband) * (r + 1) / g)};
}

template <class R>
void DensityBuilder::build(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau, int nused) {
  if (sub_) {
    ArenaScope scope(dev_.arena());
    const i64 n = static_cast<i64>(nspin_) * small_->nfft();
    double* rho_s = dev_.arena().alloc<double>(n);
    double* tau_s = tau ? dev_.arena().alloc<double>(n) : nullptr;
    sub_->split_ = split_;
    sub_->build(x, weight, nband, rho_s, tau_s, nused);
    fine_->spectral_transfer(*small_, rho_s, rho, nspin_);
    if (tau) fine_->spectral_transfer(*small_, tau_s, tau, nspin_);
    return;
  }
  ScopedTimer timer(dev_, "density");
  const int nk = basis_.nk();
  const i64 n = basis_.nfft();
  Cplx<R>* box = wfft_.box<R>();
  const int batch = wfft_.batch();
  const double inv_vol = 1.0 / basis_.lattice().volume();
  dev_.zero(rho, static_cast<std::size_t>(nspin_) * n * sizeof(double));
  if (tau) dev_.zero(tau, static_cast<std::size_t>(nspin_) * n * sizeof(double));
  // chunks never straddle a spin boundary, so each chunk adds into one spin channel
  const i64 per_spin = static_cast<i64>(nk) * nband;
  // (band split: this rank's bands of the spin; one k-point)
  const auto [blo, bhi] = band_range(nband);
  const i64 khi = split_ && nband >= split_->size() ? bhi : per_spin;  // (complex paths: the end in a spin)
  if (basis_.gamma_half() && wfft_.template fused<R>()) {
    build_fused_gamma(x, weight, nband, rho, tau, nused);
    return;
  }
  if (basis_.gamma_half()) {
    const bool with_tau = tau != nullptr;
    const int per_chunk = with_tau ? batch : 2 * batch;
    for (int s = 0; s < nspin_; ++s) {
      double* rho_s = rho + s * n;
      double* tau_s = with_tau ? tau + s * n : nullptr;
      // (one k-point: the spin's bands are w0 = s nband ..., and the zero-weight tail is skipped)
      const i64 end = s * per_spin + std::min(nused >= 0 && nused < nband ? nused : nband, bhi);
      for (i64 w0 = s * per_spin + blo; w0 < end; w0 += per_chunk) {
        const int nb = static_cast<int>(std::min<i64>(per_chunk, end - w0));
        wfft_.to_real_gamma(x, w0, nb, nband, with_tau);
        const BoxLayout lay = wfft_.layout(with_tau ? nb : (nb + 1) / 2);
        if (with_tau) {
          // box = psi + i T psi
          parallel_for(dev_, n, [=] __device__(i64 r) {
            double acc = 0.0, acc_t = 0.0;
            for (int j = 0; j < nb; ++j) {
              const double re = box[lay.at(j, r)].re, im = box[lay.at(j, r)].im;
              acc += weight[w0 + j] * re * re;
              acc_t += weight[w0 + j] * re * im;
            }
            rho_s[r] += acc * inv_vol;
            tau_s[r] += acc_t * inv_vol;
          });
        } else {
          // box = psi_a + i psi_b
          const int nbox = (nb + 1) / 2;
          parallel_for(dev_, n, [=] __device__(i64 r) {
            double acc = 0.0;
            for (int p = 0; p < nbox; ++p) {
              const double re = box[lay.at(p, r)].re, im = box[lay.at(p, r)].im;
              acc += weight[w0 + 2 * p] * re * re;
              if (2 * p + 1 < nb) acc += weight[w0 + 2 * p + 1] * im * im;
            }
            rho_s[r] += acc * inv_vol;
          });
        }
      }
      if (with_tau) wfft_.add_laplacian(rho_s, tau_s, 0.25);
    }
    return;
  }
  if (wfft_.template fused_k<R>() && (!tau || tau_paired_)) {
    build_fused_k(x, weight, nband, rho, tau);
    return;
  }
  if (tau && tau_paired_) {
    Cplx<R>* tbox = wfft_.pair_box<R>();
    const int pbatch = wfft_.pair_batch<R>();
    for (int s = 0; s < nspin_; ++s) {
      double* rho_s = rho + s * n;
      double* tau_s = tau + s * n;
      for (i64 w0 = s * per_spin + blo; w0 < s * per_spin + khi; w0 += pbatch) {
        const int nb = static_cast<int>(std::min<i64>(pbatch, s * per_spin + khi - w0));
        wfft_.to_real_pair(x, w0, nb, nband);  // box = psi, tbox = T psi
        parallel_for(dev_, n, [=] __device__(i64 r) {
          double acc = 0.0, acc_t = 0.0;
          for (int j = 0; j < nb; ++j) {
            const double re = box[j * n + r].re, im = box[j * n + r].im;
            const double tre = tbox[j * n + r].re, tim = tbox[j * n + r].im;
            acc += weight[w0 + j] * (re * re + im * im);
            acc_t += weight[w0 + j] * (re * tre + im * tim);
          }
          rho_s[r] += acc * inv_vol;
          tau_s[r] += acc_t * inv_vol;
        });
      }
      wfft_.add_laplacian(rho_s, tau_s, 0.25);
    }
    return;
  }
  for (int s = 0; s < nspin_; ++s) {
    double* rho_s = rho + s * n;
    for (i64 w0 = s * per_spin + blo; w0 < s * per_spin + khi; w0 += batch) {
      const int nb = static_cast<int>(std::min<i64>(batch, s * per_spin + khi - w0));
      wfft_.to_real(x, w0, nb, nband);
      parallel_for(dev_, n, [=] __device__(i64 r) {
        double acc = 0.0;
        for (int j = 0; j < nb; ++j) {
          const double re = box[j * n + r].re, im = box[j * n + r].im;
          acc += weight[w0 + j] * (re * re + im * im);
        }
        rho_s[r] += acc * inv_vol;
      });
      if (!tau) continue;
      double* tau_s = tau + s * n;
      for (int axis = 0; axis < 3; ++axis) {
        wfft_.to_real_grad(x, w0, nb, nband, axis);
        parallel_for(dev_, n, [=] __device__(i64 r) {
          double acc = 0.0;
          for (int j = 0; j < nb; ++j) {
            const double re = box[j * n + r].re, im = box[j * n + r].im;
            acc += weight[w0 + j] * (re * re + im * im);
          }
          tau_s[r] += 0.5 * acc * inv_vol;
        });
      }
    }
  }
}

template <class R>
void DensityBuilder::build_fused_k(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau) {
  const int nk = basis_.nk();
  const i64 n = basis_.nfft();
  const int nx = wfft_.fft().n1(), mx = wfft_.slab_mx();
  const i64 yz = n / nx;
  const i64 per_spin = static_cast<i64>(nk) * nband, total = nspin_ * per_spin;
  const auto [blo, bhi] = band_range(nband);  // (band split: one k-point, so per_spin = nband)
  const i64 khi = split_ && nband >= split_->size() ? bhi : per_spin;
  const double inv_vol = 1.0 / basis_.lattice().volume();
  // the wavefunctions with a weight, spin by spin (the empty bands of an insulator, those of a smearing that
  // underflow, and the LDOS weights far from the Fermi level are exactly zero)
  std::vector<double> w(total);
  dev_.download(w.data(), weight, static_cast<std::size_t>(total) * sizeof(double));
  std::vector<i64> sel, start(nspin_ + 1, 0);
  for (int s = 0; s < nspin_; ++s) {
    start[s] = static_cast<i64>(sel.size());
    for (i64 i = s * per_spin; i < (s + 1) * per_spin; ++i)
      if (w[i] != 0.0 && i - s * per_spin >= blo && i - s * per_spin < khi) sel.push_back(i);
  }
  start[nspin_] = static_cast<i64>(sel.size());
  if (sel.empty()) return;
  ArenaScope scope(dev_.arena());
  i64* d_sel = dev_.arena().alloc<i64>(sel.size());
  dev_.upload(d_sel, sel.data(), sel.size() * sizeof(i64));
  // (wavefunctions per chunk: the buffer holds twice as many grids in single precision, and with tau
  // each wavefunction takes two, psi and T psi)
  const bool with_tau = tau != nullptr;
  const int batch = with_tau ? wfft_.template pair_batch<R>()
                             : static_cast<int>(sizeof(R) == sizeof(float) ? 2 * wfft_.batch() : wfft_.batch());
  i64 most = 0;
  for (int s = 0; s < nspin_; ++s) most = std::max(most, start[s + 1] - start[s]);
  // partial densities: enough (y, z) lines for the device (about 64 Ki threads), at most 8 (7 grids of
  // scratch per field), never more than a chunk has wavefunctions
  const int ngroup = static_cast<int>(std::max<i64>(1, std::min<i64>({8, std::min<i64>(batch, most), (65536 + yz - 1) / yz})));
  const std::size_t npart = static_cast<std::size_t>(ngroup - 1) * n;
  double* part = ngroup > 1 ? dev_.arena().alloc<double>((with_tau ? 2 : 1) * npart) : nullptr;
  double* tpart = part && with_tau ? part + npart : nullptr;
  double* d_w = dev_.arena().alloc<double>(batch);
  const Cplx<R>* box = wfft_.template box<R>();
  const bool coop = wfft_.template coop<R>();
  for (int s = 0; s < nspin_; ++s) {
    if (start[s + 1] == start[s]) continue;
    double* rho_s = rho + s * n;
    double* tau_s = with_tau ? tau + s * n : nullptr;
    if (part) dev_.zero(part, (with_tau ? 2 : 1) * npart * sizeof(double));
    for (i64 c0 = start[s]; c0 < start[s + 1]; c0 += batch) {
      const int nb = static_cast<int>(std::min<i64>(batch, start[s + 1] - c0));
      wfft_.to_slabs(x, c0, nb, nband, with_tau, d_sel);
      parallel_for(dev_, nb, [=] __device__(i64 j) { d_w[j] = weight[d_sel[c0 + j]] * inv_vol; });
      if (with_tau) fused_x_density_pair(dev_, nx, box, nb, yz, mx, rho_s, part, tau_s, tpart, ngroup, d_w);
      else fused_x_density(dev_, nx, box, nb, yz, mx, rho_s, part, ngroup, d_w, coop);
    }
    if (part) {
      // the partials in a fixed order
      parallel_for(dev_, n, [=] __device__(i64 r) {
        double acc = rho_s[r];
        for (int g = 1; g < ngroup; ++g) acc += part[(g - 1) * n + r];
        rho_s[r] = acc;
        if (!tpart) return;
        double acc_t = tau_s[r];
        for (int g = 1; g < ngroup; ++g) acc_t += tpart[(g - 1) * n + r];
        tau_s[r] = acc_t;
      });
    }
    if (with_tau) wfft_.add_laplacian(rho_s, tau_s, 0.25);
  }
}

template <class R>
void DensityBuilder::build_fused_gamma(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau,
                                       int nused) {
  const i64 n = basis_.nfft();
  const int nx = wfft_.fft().n1(), mx = wfft_.gamma_mx();
  const i64 yz = n / nx;
  const double inv_vol = 1.0 / basis_.lattice().volume();
  const bool with_tau = tau != nullptr;
  // two wavefunctions to a box, or one with its T psi
  const int per_chunk = with_tau ? wfft_.batch() : 2 * wfft_.batch();
  const auto [blo, bhi] = band_range(nband);  // (band split)
  const int used = std::min(nused >= 0 && nused < nband ? nused : nband, bhi);
  if (used <= blo) return;
  const int most = std::min(per_chunk, used);
  const int maxbox = with_tau ? most : (most + 1) / 2;
  // partial densities as for complex wavefunctions: about 64 Ki (y, z) lines, at most 8, at most a chunk's boxes
  const int ngroup = static_cast<int>(std::max<i64>(1, std::min<i64>({8, maxbox, (65536 + yz - 1) / yz})));
  const std::size_t npart = static_cast<std::size_t>(ngroup - 1) * n;
  ArenaScope scope(dev_.arena());
  double* part = ngroup > 1 ? dev_.arena().alloc<double>((with_tau ? 2 : 1) * npart) : nullptr;
  double* tpart = part && with_tau ? part + npart : nullptr;
  double* d_w = dev_.arena().alloc<double>(2 * static_cast<std::size_t>(maxbox));
  const Cplx<R>* box = wfft_.template box<R>();
  const bool coop = wfft_.template coop<R>();
  for (int s = 0; s < nspin_; ++s) {
    double* rho_s = rho + s * n;
    double* tau_s = with_tau ? tau + s * n : nullptr;
    if (part) dev_.zero(part, (with_tau ? 2 : 1) * npart * sizeof(double));
    // (one k-point: the spin's bands are w0 = s nband ..., and the zero-weight tail is skipped)
    const i64 end = static_cast<i64>(s) * nband + used;
    for (i64 w0 = static_cast<i64>(s) * nband + blo; w0 < end; w0 += per_chunk) {
      const int nb = static_cast<int>(std::min<i64>(per_chunk, end - w0));
      const int nbox = with_tau ? nb : (nb + 1) / 2;
      wfft_.to_real_gamma(x, w0, nb, nband, with_tau, true);
      parallel_for(dev_, nbox, [=] __device__(i64 j) {
        if (with_tau) {
          d_w[2 * j] = weight[w0 + j] * inv_vol;
          d_w[2 * j + 1] = 0.0;
        } else {
          d_w[2 * j] = weight[w0 + 2 * j] * inv_vol;
          d_w[2 * j + 1] = 2 * j + 1 < nb ? weight[w0 + 2 * j + 1] * inv_vol : 0.0;
        }
      });
      fused_x_density_gamma(dev_, nx, box, nbox, yz, mx, rho_s, part, tau_s, tpart, ngroup, d_w, coop);
    }
    if (part) {
      // the partials in a fixed order
      parallel_for(dev_, n, [=] __device__(i64 r) {
        double acc = rho_s[r];
        for (int g = 1; g < ngroup; ++g) acc += part[(g - 1) * n + r];
        rho_s[r] = acc;
        if (!tpart) return;
        double acc_t = tau_s[r];
        for (int g = 1; g < ngroup; ++g) acc_t += tpart[(g - 1) * n + r];
        tau_s[r] = acc_t;
      });
    }
    if (with_tau) wfft_.add_laplacian(rho_s, tau_s, 0.25);
  }
}

template void DensityBuilder::build_fused_gamma<double>(const c64*, const double*, int, double*, double*, int);
template void DensityBuilder::build_fused_gamma<float>(const c32*, const double*, int, double*, double*, int);
template void DensityBuilder::build_fused_k<double>(const c64*, const double*, int, double*, double*);
template void DensityBuilder::build_fused_k<float>(const c32*, const double*, int, double*, double*);
template void DensityBuilder::build<double>(const c64*, const double*, int, double*, double*, int);
template void DensityBuilder::build<float>(const c32*, const double*, int, double*, double*, int);

}  // namespace ldft
