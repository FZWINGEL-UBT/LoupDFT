#include "operators/density.hpp"

#include <algorithm>

#include "core/parallel_for.cuh"

namespace ldft {

DensityBuilder::DensityBuilder(Device& dev, WaveFft& wfft, int nspin)
    : dev_(dev), basis_(wfft.basis()), wfft_(wfft), nspin_(nspin) {}

template <class R>
void DensityBuilder::build(const Cplx<R>* x, const double* weight, int nband, double* rho, double* tau, int nused) {
  if (sub_) {
    ArenaScope scope(dev_.arena());
    const i64 n = static_cast<i64>(nspin_) * small_->nfft();
    double* rho_s = dev_.arena().alloc<double>(n);
    double* tau_s = tau ? dev_.arena().alloc<double>(n) : nullptr;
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
  if (basis_.gamma_half()) {
    const bool with_tau = tau != nullptr;
    const int per_chunk = with_tau ? batch : 2 * batch;
    for (int s = 0; s < nspin_; ++s) {
      double* rho_s = rho + s * n;
      double* tau_s = with_tau ? tau + s * n : nullptr;
      // (one k-point: the spin's bands are w0 = s nband ..., and the zero-weight tail is skipped)
      const i64 end = s * per_spin + (nused >= 0 && nused < nband ? nused : nband);
      for (i64 w0 = s * per_spin; w0 < end; w0 += per_chunk) {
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
  if (tau && tau_paired_) {
    Cplx<R>* tbox = wfft_.pair_box<R>();
    const int pbatch = wfft_.pair_batch<R>();
    for (int s = 0; s < nspin_; ++s) {
      double* rho_s = rho + s * n;
      double* tau_s = tau + s * n;
      for (i64 w0 = s * per_spin; w0 < (s + 1) * per_spin; w0 += pbatch) {
        const int nb = static_cast<int>(std::min<i64>(pbatch, (s + 1) * per_spin - w0));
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
    for (i64 w0 = s * per_spin; w0 < (s + 1) * per_spin; w0 += batch) {
      const int nb = static_cast<int>(std::min<i64>(batch, (s + 1) * per_spin - w0));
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

template void DensityBuilder::build<double>(const c64*, const double*, int, double*, double*, int);
template void DensityBuilder::build<float>(const c32*, const double*, int, double*, double*, int);

}  // namespace ldft
