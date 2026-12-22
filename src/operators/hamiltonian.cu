#include "operators/hamiltonian.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
#include <type_traits>

#include "core/gpu_api.hpp"

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "operators/fused_x.hpp"
#include "operators/nonlocal_rs.hpp"

namespace ldft {

Hamiltonian::Hamiltonian(Device& dev, WaveFft& wfft, const NonlocalProjectors& nl, int nspin)
    : dev_(dev), basis_(wfft.basis()), wfft_(wfft), nl_(nl), nspin_(nspin) {
  prepared_ = dev.arena().alloc_zero<double>(static_cast<i64>(nspin) * basis_.nfft());
  means_ = dev.arena().alloc_zero<double>(2 * nspin);
}

void Hamiltonian::set_potential(const double* veff, const double* vtau) {
  if (sub_) {
    if (veff) {
      small_->spectral_transfer(*fine_, veff, v_small_, nspin_);
      if (vtau) small_->spectral_transfer(*fine_, vtau, t_small_, nspin_);
      sub_->set_potential(v_small_, vtau ? t_small_ : nullptr);
    } else {
      sub_->set_potential(nullptr, nullptr);
    }
  }
  veff_ = veff;
  vtau_ = vtau;
  const i64 n = basis_.nfft();
  if (veff) {
    const double inv_n = 1.0 / static_cast<double>(n);
    reduce_rows_k<2>(dev_, nspin_, n, [=] __device__(i64 s, i64 r, double* acc) {
      acc[0] += veff[s * n + r] * inv_n;
      if (vtau) acc[1] += vtau[s * n + r] * inv_n;
    }, means_);
  }
  if (!veff || !vtau || !tau_paired_) return;
  ScopedTimer timer(dev_, "v_tau Laplacian (FFT)");
  dev_.copy(prepared_, veff, static_cast<std::size_t>(nspin_) * n * sizeof(double));
  for (int s = 0; s < nspin_; ++s) wfft_.add_laplacian(vtau + s * n, prepared_ + s * n, 0.25);
}

template <class R>
void Hamiltonian::apply_gamma(const Cplx<R>* x, Cplx<R>* out, int nband, const double* afield, const double* vtau,
                              bool kinetic) {
  const int npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i32* fidx = basis_.d_fft_index();
  const i32* cidx = basis_.d_fft_index_conj();
  const double* kin = basis_.d_kin();
  Cplx<R>* box = wfft_.box<R>();
  const double inv_n = 1.0 / static_cast<double>(n);
  const bool tau = vtau != nullptr;
  // two wavefunctions to a box, or one with its T psi
  const int per_chunk = tau ? wfft_.batch() : 2 * wfft_.batch();
  // fused: the transforms along x and the product in one kernel, with the field prepared in the
  // wavefunctions' precision as (a / N, v_tau / (2 N))
  const bool fused = wfft_.template fused<R>();
  const int nx = wfft_.fft().n1();
  const i64 yz = n / nx;
  ArenaScope scope(dev_.arena());
  Cplx<R>* field = fused ? dev_.arena().alloc<Cplx<R>>(n) : nullptr;
  for (int s = 0; s < nspin_; ++s) {
    const double* a_s = afield + s * n;
    const double* t_s = tau ? vtau + s * n : nullptr;
    if (fused)
      parallel_for(dev_, n, [=] __device__(i64 r) {
        field[r] = Cplx<R>{static_cast<R>(a_s[r] * inv_n), tau ? static_cast<R>(0.5 * t_s[r] * inv_n) : R(0)};
      });
    const i64 end = static_cast<i64>(s + 1) * nband;
    for (i64 w0 = static_cast<i64>(s) * nband; w0 < end; w0 += per_chunk) {
      const int nb = static_cast<int>(std::min<i64>(per_chunk, end - w0));
      const int nbox = tau ? nb : (nb + 1) / 2;
      wfft_.to_real_gamma(x, w0, nb, nband, tau, fused);
      const BoxLayout lay = wfft_.layout(nbox);
      if (fused) {
        fused_x_local(dev_, nx, box, nbox, yz, wfft_.gamma_mx(), field, n, 0, i64(1) << 62, tau,
                      wfft_.template coop<R>());
      } else if (tau) {
        // box = psi + i T psi  ->  (a psi + (vtau / 2) T psi) + i (vtau / 2) psi
        parallel_for(dev_, static_cast<i64>(nbox) * n, [=] __device__(i64 i) {
          const i64 r = i % n, e = lay.at(i / n, r);
          const R psi = box[e].re, tpsi = box[e].im;
          const R v = static_cast<R>(a_s[r] * inv_n), t = static_cast<R>(0.5 * t_s[r] * inv_n);
          box[e] = Cplx<R>{psi * v + tpsi * t, psi * t};
        });
      } else {
        parallel_for(dev_, static_cast<i64>(nbox) * n, [=] __device__(i64 i) {
          const i64 r = i % n, e = lay.at(i / n, r);
          box[e] = box[e] * static_cast<R>(a_s[r] * inv_n);
        });
      }
      wfft_.template to_recip_gamma<R>(nbox, fused);
      parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const i64 j = i / npw, w = w0 + j;
        const i32 idx = fidx[g];
        Cplx<R> val{0, 0};
        if (idx >= 0) {
          const R t = static_cast<R>(kin[g]);
          if (tau) {
            const i64 e = lay.at(j, idx), ec = lay.at(j, cidx[g]);
            val = gamma_gather(box, e, ec, false, g == 0) + gamma_gather(box, e, ec, true, g == 0) * t;
          } else {
            const i64 e = lay.at(j / 2, idx), ec = lay.at(j / 2, cidx[g]);
            val = gamma_gather(box, e, ec, (j & 1) != 0, g == 0);
          }
          if (kinetic) val = val + x[w * npw + g] * t;
        }
        out[w * npw + g] = val;
      });
    }
  }
}

template <class R>
void Hamiltonian::apply_fused_k(const Cplx<R>* x, Cplx<R>* out, int nband, const double* afield, const double* vtau,
                                bool kinetic) {
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i64 total = static_cast<i64>(nks()) * nband;
  const i32* fidx = basis_.d_fft_index();
  const double* kin = basis_.d_kin();
  Cplx<R>* box = wfft_.template box<R>();
  const double inv_n = 1.0 / static_cast<double>(n);
  const bool pair = vtau != nullptr;
  const int nx = wfft_.fft().n1(), mx = wfft_.slab_mx();
  const i64 yz = n / nx;
  const i64 per_spin = static_cast<i64>(nk) * nband;
  // the fields in the wavefunctions' precision, (a / N, v_tau / (2 N)) per spin
  ArenaScope scope(dev_.arena());
  const i64 nv = static_cast<i64>(nspin_) * n;
  Cplx<R>* field = dev_.arena().alloc<Cplx<R>>(nv);
  parallel_for(dev_, nv, [=] __device__(i64 i) {
    field[i] = Cplx<R>{static_cast<R>(afield[i] * inv_n), pair ? static_cast<R>(0.5 * vtau[i] * inv_n) : R(0)};
  });
  const int batch = pair ? wfft_.template pair_batch<R>() : wfft_.batch();
  for (i64 w0 = 0; w0 < total; w0 += batch) {
    const int nb = static_cast<int>(std::min<i64>(batch, total - w0));
    const int nbox = pair ? 2 * nb : nb;
    wfft_.to_slabs(x, w0, nb, nband, pair);
    if (pair) fused_x_pair(dev_, nx, box, nb, yz, mx, field, n, w0, per_spin);
    else fused_x_local(dev_, nx, box, nbox, yz, mx, field, n, w0, per_spin, false, wfft_.template coop<R>());
    wfft_.template from_slabs<R>(nbox);
    const BoxLayout lay{n, yz, nbox, true};
    parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
      const int g = static_cast<int>(i % npw);
      const i64 j = i / npw, w = w0 + j;
      const int ik = static_cast<int>((w / nband) % nk);
      const i64 kg = static_cast<i64>(ik) * npw + g;
      const i32 idx = fidx[kg];
      Cplx<R> val{0, 0};
      if (idx >= 0) {
        const R t = static_cast<R>(kin[kg]);
        // pair: (a psi + t T psi)(G) + T(G) (t psi)(G)
        val = pair ? box[lay.at(2 * j, idx)] + box[lay.at(2 * j + 1, idx)] * t : box[lay.at(j, idx)];
        if (kinetic) val = val + x[w * npw + g] * t;
      }
      out[w * npw + g] = val;
    });
  }
}

template <class R>
void Hamiltonian::apply_paired(const Cplx<R>* x, Cplx<R>* out, int nband, const double* afield, const double* vtau,
                               bool kinetic) {
  if (wfft_.template fused_k<R>()) {
    apply_fused_k(x, out, nband, afield, vtau, kinetic);
    return;
  }
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i64 total = static_cast<i64>(nks()) * nband;
  const i32* fidx = basis_.d_fft_index();
  const double* kin = basis_.d_kin();
  Cplx<R>* a = wfft_.box<R>();
  Cplx<R>* b = wfft_.pair_box<R>();
  const double inv_n = 1.0 / static_cast<double>(n);
  const int batch = wfft_.pair_batch<R>();
  for (i64 w0 = 0; w0 < total; w0 += batch) {
    const int nb = static_cast<int>(std::min<i64>(batch, total - w0));
    wfft_.to_real_pair(x, w0, nb, nband);  // a = psi, b = T psi
    parallel_for(dev_, static_cast<i64>(nb) * n, [=] __device__(i64 i) {
      const i64 w = w0 + i / n;
      const i64 r = static_cast<i64>((w / nband) / nk) * n + i % n;
      const Cplx<R> psi = a[i];
      const R v = static_cast<R>(afield[r] * inv_n), t = static_cast<R>(0.5 * vtau[r] * inv_n);
      a[i] = psi * v + b[i] * t;
      b[i] = psi * t;
    });
    wfft_.to_recip_pair<R>(nb);
    parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
      const int g = static_cast<int>(i % npw);
      const i64 j = i / npw, w = w0 + j;
      const int ik = static_cast<int>((w / nband) % nk);
      const i64 kg = static_cast<i64>(ik) * npw + g;
      const i32 idx = fidx[kg];
      Cplx<R> val{0, 0};
      if (idx >= 0) {
        const R t = static_cast<R>(kin[kg]);
        val = a[j * n + idx] + b[j * n + idx] * t;
        if (kinetic) val = val + x[w * npw + g] * t;
      }
      out[w * npw + g] = val;
    });
  }
}

template <class R>
void Hamiltonian::apply_local(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  LDFT_REQUIRE(veff_ != nullptr, "Hamiltonian: no potential set");
  if (sub_) {
    sub_->apply_local(x, hx, nband);
    return;
  }
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "H local (FFT)" : "H local (FFT, single)");
  if (basis_.gamma_half()) {
    LDFT_REQUIRE(!vtau_ || tau_paired_, "real wavefunctions take the meta-GGA term in its paired form");
    apply_gamma(x, hx, nband, local_field(), vtau_, true);
    return;
  }
  if (vtau_ && tau_paired_) {
    apply_paired(x, hx, nband, prepared_, vtau_, true);
    return;
  }
  if (!vtau_ && wfft_.template fused_k<R>()) {
    apply_fused_k(x, hx, nband, veff_, nullptr, true);
    return;
  }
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
void Hamiltonian::apply_potential(const Cplx<R>* x, Cplx<R>* out, int nband, const double* v, const double* dvtau) {
  if (split_bands(x, out, nband,
                  [&](const Cplx<R>* xs, Cplx<R>* os, int m) { apply_potential(xs, os, m, v, dvtau); }))
    return;
  if (sub_) {
    ArenaScope scope(dev_.arena());
    const i64 n = static_cast<i64>(nspin_) * small_->nfft();
    double* v_s = dev_.arena().alloc<double>(n);
    double* t_s = dvtau ? dev_.arena().alloc<double>(n) : nullptr;
    small_->spectral_transfer(*fine_, v, v_s, nspin_);
    if (dvtau) small_->spectral_transfer(*fine_, dvtau, t_s, nspin_);
    sub_->apply_potential(x, out, nband, v_s, t_s);
    return;
  }
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "potential change (FFT)" : "potential change (FFT, single)");
  if (basis_.gamma_half()) {
    apply_gamma(x, out, nband, v, dvtau, false);
    return;
  }
  if (dvtau) {
    LDFT_REQUIRE(tau_paired_, "a change of v_tau is applied in the paired form only");
    apply_paired(x, out, nband, v, dvtau, false);
    return;
  }
  if (wfft_.template fused_k<R>()) {
    apply_fused_k(x, out, nband, v, nullptr, false);
    return;
  }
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
  if (!tau_paired_) {
    tau_strain_gradient(x, weight, nband, out6);
    return;
  }
  ScopedTimer timer(dev_, "tau stress (FFT)");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 n = basis_.nfft();
  const i32* fidx = basis_.d_fft_index();
  const double* vtau = vtau_;
  const double* kpg = basis_.d_kpg();
  c64* box = wfft_.box<double>();
  const double inv_n = 1.0 / static_cast<double>(n);
  const int batch = wfft_.batch();
  ArenaScope scope(dev_.arena());
  double* rho_w = dev_.arena().alloc_zero<double>(static_cast<i64>(nspin_) * n);
  const i64 per_spin = static_cast<i64>(nk) * nband;
  for (int s = 0; s < nspin_; ++s) {
    double* rho_s = rho_w + s * n;
    const double* vtau_s = vtau + s * n;
    if (basis_.gamma_half()) {
      // real wavefunctions, two to a transform: box = psi_a + i psi_b
      const i32* cidx = basis_.d_fft_index_conj();
      for (i64 w0 = s * per_spin; w0 < (s + 1) * per_spin; w0 += 2 * batch) {
        const int nb = static_cast<int>(std::min<i64>(2 * batch, (s + 1) * per_spin - w0));
        const int nbox = (nb + 1) / 2;
        wfft_.to_real_gamma(x, w0, nb, nband, false);
        const BoxLayout lay = wfft_.layout(nbox);
        parallel_for(dev_, n, [=] __device__(i64 r) {
          double acc = 0.0;
          for (int pb = 0; pb < nbox; ++pb) {
            const c64 v = box[lay.at(pb, r)];
            acc += weight[w0 + 2 * pb] * v.re * v.re;
            if (2 * pb + 1 < nb) acc += weight[w0 + 2 * pb + 1] * v.im * v.im;
          }
          rho_s[r] += acc;
        });
        parallel_for(dev_, static_cast<i64>(nbox) * n, [=] __device__(i64 i) {
          const i64 r = i % n, e = lay.at(i / n, r);
          box[e] = box[e] * (vtau_s[r] * inv_n);
        });
        wfft_.to_recip_gamma<double>(nbox);
        // sum over the half sphere of q_a q_b Re[conj(s) (v_tau psi)_s]: the full-sphere sum
        const auto t = reduce_sum<6>(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i, double* acc) {
          const int g = static_cast<int>(i % npw);
          const i64 j = i / npw, w = w0 + j;
          const i32 idx = fidx[g];
          if (idx < 0) return;
          const c64 u = gamma_gather(box, lay.at(j / 2, idx), lay.at(j / 2, cidx[g]), (j & 1) != 0, g == 0);
          const c64 c = x[w * npw + g];
          const double re = weight[w] * (c.re * u.re + c.im * u.im);
          const double qx = kpg[3 * g], qy = kpg[3 * g + 1], qz = kpg[3 * g + 2];
          acc[0] += re * qx * qx;
          acc[1] += re * qy * qy;
          acc[2] += re * qz * qz;
          acc[3] += re * qy * qz;
          acc[4] += re * qx * qz;
          acc[5] += re * qx * qy;
        });
        for (int c = 0; c < 6; ++c) out6[c] += t[c];
      }
    } else {
      // chunks stay within one spin channel
      for (i64 w0 = s * per_spin; w0 < (s + 1) * per_spin; w0 += batch) {
        const int nb = static_cast<int>(std::min<i64>(batch, (s + 1) * per_spin - w0));
        wfft_.to_real(x, w0, nb, nband);
        parallel_for(dev_, n, [=] __device__(i64 r) {
          double acc = 0.0;
          for (int j = 0; j < nb; ++j) {
            const double re = box[j * n + r].re, im = box[j * n + r].im;
            acc += weight[w0 + j] * (re * re + im * im);
          }
          rho_s[r] += acc;
        });
        parallel_for(dev_, static_cast<i64>(nb) * n, [=] __device__(i64 i) { box[i] = box[i] * (vtau_s[i % n] * inv_n); });
        wfft_.to_recip<double>(nb);
        // sum_G q_a q_b Re[conj(c_G) (v_tau psi)(G)]
        const auto t = reduce_sum<6>(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i, double* acc) {
          const int g = static_cast<int>(i % npw);
          const i64 j = i / npw, w = w0 + j;
          const int ik = static_cast<int>((w / nband) % nk);
          const i64 kg = static_cast<i64>(ik) * npw + g;
          const i32 idx = fidx[kg];
          if (idx < 0) return;
          const c64 u = box[j * n + idx], c = x[w * npw + g];
          const double re = weight[w] * (c.re * u.re + c.im * u.im);
          const double qx = kpg[3 * kg], qy = kpg[3 * kg + 1], qz = kpg[3 * kg + 2];
          acc[0] += re * qx * qx;
          acc[1] += re * qy * qy;
          acc[2] += re * qz * qz;
          acc[3] += re * qy * qz;
          acc[4] += re * qx * qz;
          acc[5] += re * qx * qy;
        });
        for (int c = 0; c < 6; ++c) out6[c] += t[c];
      }
    }
    // (1/2) int rho_w d_a d_b v_tau = -(1/2) sum_G G_a G_b Re[v_tau(G) conj(rho_w(G))]; the density of
    // wavefunction products lies in the density sphere, so the sum over it is complete
    c64* box2 = box + n;
    parallel_for(dev_, n, [=] __device__(i64 r) {
      box[r] = c64{rho_s[r], 0.0};
      box2[r] = c64{vtau_s[r], 0.0};
    });
    wfft_.fft().forward(box, 1);
    wfft_.fft().forward(box2, 1);
    const i32* ridx = basis_.d_rho_index();
    const double* gv = basis_.d_rho_g();
    const double scale = -0.5 * inv_n * inv_n;
    const auto d = reduce_sum<6>(dev_, basis_.ng(), [=] __device__(i64 g, double* acc) {
      const c64 r = box[ridx[g]], v = box2[ridx[g]];
      const double re = scale * (v.re * r.re + v.im * r.im);
      const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
      acc[0] += re * gx * gx;
      acc[1] += re * gy * gy;
      acc[2] += re * gz * gz;
      acc[3] += re * gy * gz;
      acc[4] += re * gx * gz;
      acc[5] += re * gx * gy;
    });
    for (int c = 0; c < 6; ++c) out6[c] += d[c];
  }
}

void Hamiltonian::tau_strain_gradient(const c64* x, const double* weight, int nband, double* out6) const {
  for (int c = 0; c < 6; ++c) out6[c] = 0.0;
  if (!vtau_) return;
  ScopedTimer timer(dev_, "tau stress (FFT)");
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
  if (rs_)
    add_projectors_rs(x, hx, nband);
  else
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
  if (nl_.tiled() || this->nl_.tiled() || active_spin_ != 0) {
    LDFT_REQUIRE((nks() == 1 && std::is_same_v<R, double>), "streamed H requires one complex double channel");
    if constexpr (std::is_same_v<R, double>) {
      const i64 size = static_cast<i64>(nband) * nl_.tile_capacity();
      c64* p = dev_.arena().alloc<c64>(size);
      c64* dp = dev_.arena().alloc<c64>(size);
      for (const auto& tile : nl_.tiles()) {
        const c64* b = nl_.project_tile(tile, x, p, dp, nband, active_spin_);
        const int n = tile.count;
        gemm_batched(dev_, 'N', 'N', npw, nband, n, c64{1, 0}, b, npw, static_cast<i64>(npw) * n,
                     dp, n, static_cast<i64>(n) * nband, c64{1, 0}, hx, npw, static_cast<i64>(npw) * nband, 1);
      }
    }
    return;  // all scratch and tile uses are ordered on the owning stream
  }
  Cplx<R>* p = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  Cplx<R>* dp = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  const Cplx<R>* table = nl_.table<R>();
  LDFT_REQUIRE(table != nullptr, "projectors were not built in this precision");
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  const bool real = basis_.gamma_half();
  if (nl_.channels() > 1) {  // packed frames: channel c's table for channel c, one product over all (k, c)
    LDFT_REQUIRE(nl_.channels() == nspin_, "projector channels: one per channel of the Hamiltonian");
    const int nks_all = nks();
    wave_gemm(dev_, real, 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), x, npw, sx,
              Cplx<R>{0, 0}, p, nproj, sp, nks_all);
    nl_.apply_d(p, dp, nvec, nband);
    wave_gemm(dev_, real, 'N', 'N', npw, nband, nproj, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), dp, nproj, sp,
              Cplx<R>{1, 0}, hx, npw, sx, nks_all);
    dev_.sync();  // p and dp are scratch
    return;
  }
  for (int s = 0; s < nspin_; ++s)  // P = B^H X
    wave_gemm(dev_, real, 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), x + s * nk * sx,
              npw, sx, Cplx<R>{0, 0}, p + s * nk * sp, nproj, sp, nk);
  nl_.apply_d(p, dp, nvec, nband);
  for (int s = 0; s < nspin_; ++s)  // HX += B (D P)
    wave_gemm(dev_, real, 'N', 'N', npw, nband, nproj, Cplx<R>{1, 0}, table, npw, nl_.table_stride(), dp + s * nk * sp,
              nproj, sp, Cplx<R>{1, 0}, hx + s * nk * sx, npw, sx, nk);
  dev_.sync();  // p and dp are scratch
}

template <class R>
void Hamiltonian::add_projectors_rs(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  const int nproj = nl_.nproj();
  if (nproj == 0) return;
  LDFT_REQUIRE(basis_.gamma_half(), "real-space projectors: real wavefunctions at Gamma");
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "H non-local (real space)" : "H non-local (real space, single)");
  const int npw = basis_.npw_pad();
  const i64 nvec = static_cast<i64>(nks()) * nband;
  const i32* fidx = basis_.d_fft_index();
  const i32* cidx = basis_.d_fft_index_conj();
  Cplx<R>* box = wfft_.box<R>();
  const int per_chunk = 2 * wfft_.batch();
  ArenaScope scope(dev_.arena());
  Cplx<R>* p = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  Cplx<R>* dp = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  for (int sp = 0; sp < nspin_; ++sp)  // P = B^H X, two bands to a box
    for (i64 w0 = static_cast<i64>(sp) * nband; w0 < static_cast<i64>(sp + 1) * nband; w0 += per_chunk) {
      const int nb = static_cast<int>(std::min<i64>(per_chunk, static_cast<i64>(sp + 1) * nband - w0));
      const int nbox = (nb + 1) / 2;
      wfft_.to_real_gamma(x, w0, nb, nband, false, false);
      rs_->gather(box, wfft_.layout(nbox), nbox, nb, p + w0 * nproj);
    }
  nl_.apply_d(p, dp, nvec, nband);
  for (int sp = 0; sp < nspin_; ++sp)  // HX += B (D P)
    for (i64 w0 = static_cast<i64>(sp) * nband; w0 < static_cast<i64>(sp + 1) * nband; w0 += per_chunk) {
      const int nb = static_cast<int>(std::min<i64>(per_chunk, static_cast<i64>(sp + 1) * nband - w0));
      const int nbox = (nb + 1) / 2;
      const BoxLayout lay = wfft_.layout(nbox);
      rs_->scatter(dp + w0 * nproj, nb, box, lay, nbox);
      wfft_.template to_recip_gamma<R>(nbox, false);
      parallel_for(dev_, static_cast<i64>(nb) * npw, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const i64 j = i / npw, w = w0 + j;
        const i32 idx = fidx[g];
        if (idx < 0) return;
        const i64 e = lay.at(j / 2, idx), ec = lay.at(j / 2, cidx[g]);
        hx[w * npw + g] = hx[w * npw + g] + gamma_gather(box, e, ec, (j & 1) != 0, g == 0);
      });
    }
}

template void Hamiltonian::add_projectors_rs<double>(const c64*, c64*, int);
template void Hamiltonian::add_projectors_rs<float>(const c32*, c32*, int);

double Hamiltonian::kinetic_nonlocal_energy(const c64* x, const double* weight, int nband) {
  ScopedTimer timer(dev_, "energy: kinetic and non-local terms of the wavefunctions");
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 nvec = static_cast<i64>(nks()) * nband;
  const double* kin = basis_.d_kin();
  ArenaScope scope(dev_.arena());
  double* t = dev_.arena().alloc<double>(nvec);
  reduce_rows_k<1>(dev_, nvec, npw, [=] __device__(i64 v, i64 g, double* acc) {
    const double k2 = kin[((v / nband) % nk) * npw + g];
    const c64 a = x[v * npw + g];
    if (k2 < 1e29) acc[0] += k2 * (a.re * a.re + a.im * a.im);  // (padding: no kinetic energy)
  }, t);
  const int nproj = nl_.nproj();
  double* e = nullptr;
  if (nproj > 0) {
    c64* p = dev_.arena().alloc<c64>(nvec * nproj);
    c64* dp = dev_.arena().alloc<c64>(nvec * nproj);
    const c64* table = nl_.table<double>();
    LDFT_REQUIRE(table != nullptr, "projectors were not built in double precision");
    const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
    const bool real = basis_.gamma_half();
    for (int s = 0; s < nspin_; ++s)  // P = B^H X
      wave_gemm(dev_, real, 'C', 'N', nproj, nband, npw, c64{1, 0}, table, npw, nl_.table_stride(), x + s * nk * sx, npw,
                sx, c64{0, 0}, p + s * nk * sp, nproj, sp, nk);
    nl_.apply_d(p, dp, nvec, nband);
    e = dev_.arena().alloc<double>(nvec);
    reduce_rows_k<1>(dev_, nvec, nproj, [=] __device__(i64 v, i64 a, double* acc) {
      const c64 u = p[v * nproj + a], d = dp[v * nproj + a];
      acc[0] += u.re * d.re + u.im * d.im;
    }, e);
  }
  const double* ev = e;
  const auto s = reduce_sum<1>(dev_, nvec, [=] __device__(i64 v, double* acc) {
    acc[0] += weight[v] * (t[v] + (ev ? ev[v] : 0.0));
  });
  return s[0];
}

template <class R>
void Hamiltonian::apply_s(const Cplx<R>* x, Cplx<R>* sx, int nband) {
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 nvec = static_cast<i64>(nks()) * nband;
  dev_.copy(sx, x, static_cast<std::size_t>(nvec) * npw * sizeof(Cplx<R>));
  const int nproj = nl_.nproj();
  if (!nl_.has_overlap() || nproj == 0) return;
  ScopedTimer timer(dev_, std::is_same_v<R, double> ? "S (GEMM)" : "S (GEMM, single)");
  ArenaScope scope(dev_.arena());
  Cplx<R>* p = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  Cplx<R>* qp = dev_.arena().alloc<Cplx<R>>(nvec * nproj);
  const Cplx<R>* table = nl_.table<R>();
  LDFT_REQUIRE(table != nullptr, "projectors were not built in this precision");
  const i64 sx_ = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  const bool real = basis_.gamma_half();
  for (int s = 0; s < nspin_; ++s)
    wave_gemm(dev_, real, 'C', 'N', nproj, nband, npw, Cplx<R>{1, 0}, table, npw, nl_.table_stride(),
              x + s * nk * sx_, npw, sx_, Cplx<R>{0, 0}, p + s * nk * sp, nproj, sp, nk);
  nl_.apply_q(p, qp, nvec, nband);
  for (int s = 0; s < nspin_; ++s)
    wave_gemm(dev_, real, 'N', 'N', npw, nband, nproj, Cplx<R>{1, 0}, table, npw, nl_.table_stride(),
              qp + s * nk * sp, nproj, sp, Cplx<R>{1, 0}, sx + s * nk * sx_, npw, sx_, nk);
  dev_.sync();  // p and qp are scratch
}

namespace {
// Cyclic Jacobi for a small real symmetric matrix a[n][n] (row-major): eigenvalues w, eigenvectors as the
// columns of v (row-major v[i][col]).
void jacobi_eigen(std::vector<double> a, int n, std::vector<double>& w, std::vector<double>& v) {
  v.assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i) * n + i] = 1.0;
  auto A = [&](int i, int j) -> double& { return a[static_cast<std::size_t>(i) * n + j]; };
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0, tot = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        tot += A(i, j) * A(i, j);
        if (i != j) off += A(i, j) * A(i, j);
      }
    if (off <= 1e-30 * tot || off == 0.0) break;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        if (A(p, q) == 0.0) continue;
        const double theta = (A(q, q) - A(p, p)) / (2.0 * A(p, q));
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < n; ++k) {  // columns p, q
          const double akp = A(k, p), akq = A(k, q);
          A(k, p) = c * akp - s * akq;
          A(k, q) = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {  // rows p, q
          const double apk = A(p, k), aqk = A(q, k);
          A(p, k) = c * apk - s * aqk;
          A(q, k) = s * apk + c * aqk;
        }
        for (int k = 0; k < n; ++k) {
          double& vkp = v[static_cast<std::size_t>(k) * n + p];
          double& vkq = v[static_cast<std::size_t>(k) * n + q];
          const double a0 = vkp, a1 = vkq;
          vkp = c * a0 - s * a1;
          vkq = s * a0 + c * a1;
        }
      }
  }
  w.resize(n);
  for (int i = 0; i < n; ++i) w[i] = A(i, i);
}
}  // namespace

void Hamiltonian::enable_s_inv(bool with_single) {
  const int nproj = nl_.nproj();
  if (!nl_.has_overlap() || nproj == 0) return;
  const i64 n = static_cast<i64>(basis_.nk()) * nproj * nproj;
  if (!sinv_k_) sinv_k_ = dev_.arena().alloc<c64>(n);
  if (with_single && !sinv_k32_) {
    LDFT_REQUIRE(nl_.table<float>() != nullptr, "S^-1 in single precision: the projectors have no single-precision table");
    sinv_k32_ = dev_.arena().alloc<c32>(n);
  }
  sinv_version_ = 0;
}

void Hamiltonian::build_s_inv() {
  ScopedTimer timer(dev_, "S^-1 (Woodbury setup)");
  const int nk = basis_.nk(), npw = basis_.npw_pad(), nproj = nl_.nproj(), nmax = nl_.nmax();
  const std::vector<double>& q = nl_.qmat();
  const std::vector<int>& off = nl_.atom_offset();
  const std::vector<int>& cnt = nl_.atom_count();
  // U [nproj x r] (column-major) and L^-1 [r], block-diagonal over atoms
  std::vector<std::vector<double>> cols;  // each a column of length nproj
  std::vector<double> linv;
  for (int a = 0; a < nl_.natoms(); ++a) {
    const int n = cnt[a];
    if (n == 0) continue;
    std::vector<double> blk(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        blk[static_cast<std::size_t>(i) * n + j] =
            0.5 * (q[(static_cast<std::size_t>(a) * nmax + i) * nmax + j] + q[(static_cast<std::size_t>(a) * nmax + j) * nmax + i]);
    std::vector<double> w, v;
    jacobi_eigen(blk, n, w, v);
    double wmax = 0.0;
    for (double x : w) wmax = std::max(wmax, std::fabs(x));
    for (int c = 0; c < n; ++c) {
      if (!(std::fabs(w[c]) > 1e-12 * wmax)) continue;
      std::vector<double> col(nproj, 0.0);
      for (int i = 0; i < n; ++i) col[off[a] + i] = v[static_cast<std::size_t>(i) * n + c];
      cols.push_back(std::move(col));
      linv.push_back(1.0 / w[c]);
    }
  }
  const int r = static_cast<int>(cols.size());
  const i64 kk = static_cast<i64>(nproj) * nproj;
  if (r == 0) {
    dev_.zero(sinv_k_, static_cast<std::size_t>(nk) * kk * sizeof(c64));
    if (sinv_k32_) dev_.zero(sinv_k32_, static_cast<std::size_t>(nk) * kk * sizeof(c32));
    sinv_negative_ = 0;
    sinv_version_ = nl_.version();
    return;
  }
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  const i64 nu = static_cast<i64>(nproj) * r, nm = static_cast<i64>(r) * r;
  c64* u = ar.alloc<c64>(nu);
  c64* p = ar.alloc<c64>(nk * kk);
  c64* t = ar.alloc<c64>(nk * nu);
  c64* wd = ar.alloc<c64>(nk * nu);
  c64* m = ar.alloc<c64>(nk * nm);
  double* mu = ar.alloc<double>(static_cast<i64>(nk) * r);
  double* d_linv = ar.alloc<double>(r);
  {
    std::vector<c64> hu(static_cast<std::size_t>(nu));
    for (int c = 0; c < r; ++c)
      for (int i = 0; i < nproj; ++i) hu[static_cast<std::size_t>(c) * nproj + i] = c64{cols[c][i], 0.0};
    dev_.upload(u, hu.data(), hu.size() * sizeof(c64));
    dev_.upload(d_linv, linv.data(), linv.size() * sizeof(double));
  }
  const c64* table = nl_.table<double>();
  const bool real = basis_.gamma_half();
  const c64 one{1.0, 0.0}, zero{0.0, 0.0};
  // P = B^H B, T = P U, M = U^H T + L^-1
  wave_gemm(dev_, real, 'C', 'N', nproj, nproj, npw, one, table, npw, nl_.table_stride(), table, npw,
            nl_.table_stride(), zero, p, nproj, kk, nk);
  gemm_batched(dev_, 'N', 'N', nproj, r, nproj, one, p, nproj, kk, u, nproj, 0, zero, t, nproj, nu, nk);
  gemm_batched(dev_, 'C', 'N', r, r, nproj, one, u, nproj, 0, t, nproj, nu, zero, m, r, nm, nk);
  parallel_for(dev_, static_cast<i64>(nk) * r, [=] __device__(i64 i) {
    const i64 k = i / r, c = i % r;
    c64& d = m[k * nm + c * r + c];
    d = c64{d.re + d_linv[c], 0.0};
  });
  heev_batched(dev_, m, r, mu, nk, real);
  {
    std::vector<double> hmu(static_cast<std::size_t>(nk) * r);
    dev_.download(hmu.data(), mu, hmu.size() * sizeof(double));
    double big = 0.0, small = 1e300;
    for (double x : hmu) {
      big = std::max(big, std::fabs(x));
      small = std::min(small, std::fabs(x));
    }
    LDFT_REQUIRE(small > 1e-14 * big, "S^-1 (Woodbury): L^-1 + U^T B^H B U is singular (S is singular)");
    // Inertia: with C = B U, the matrix [[1, C], [C^H, -L^-1]] has the Schur complements -M and S, so the
    // number of negative eigenvalues of S is pos(M) - pos(L).
    int pos_l = 0;
    for (double x : linv) pos_l += x > 0.0 ? 1 : 0;
    sinv_negative_ = 0;
    for (int k = 0; k < nk; ++k) {
      int pos_m = 0;
      for (int c = 0; c < r; ++c) pos_m += hmu[static_cast<std::size_t>(k) * r + c] > 0.0 ? 1 : 0;
      sinv_negative_ = std::max(sinv_negative_, pos_m - pos_l);
    }
  }
  // W = U V (into t), Wd = W diag(1/mu), K = Wd W^H
  gemm_batched(dev_, 'N', 'N', nproj, r, r, one, u, nproj, 0, m, r, nm, zero, t, nproj, nu, nk);
  parallel_for(dev_, static_cast<i64>(nk) * nu, [=] __device__(i64 i) {
    const i64 k = i / nu, c = (i % nu) / nproj;
    wd[i] = t[i] * (1.0 / mu[k * r + c]);
  });
  gemm_batched(dev_, 'N', 'C', nproj, nproj, r, one, wd, nproj, nu, t, nproj, nu, zero, sinv_k_, nproj, kk, nk);
  if (sinv_k32_) convert_complex(dev_, sinv_k_, sinv_k32_, nk * kk);
  dev_.sync();
  sinv_version_ = nl_.version();
}

int Hamiltonian::s_negative_directions() {
  if (!nl_.has_overlap() || nl_.nproj() == 0) return 0;
  LDFT_REQUIRE(sinv_k_ != nullptr, "s_negative_directions: enable_s_inv was not called");
  if (sinv_version_ != nl_.version()) build_s_inv();
  return sinv_negative_;
}

template <class R>
void Hamiltonian::apply_s_inv(const Cplx<R>* x, Cplx<R>* y, int nband) {
  const int nk = basis_.nk(), npw = basis_.npw_pad();
  const i64 nvec = static_cast<i64>(nks()) * nband;
  const int nproj = nl_.nproj();
  if (!nl_.has_overlap() || nproj == 0) {
    if (y != x) dev_.copy(y, x, static_cast<std::size_t>(nvec) * npw * sizeof(Cplx<R>));
    return;
  }
  using C = Cplx<R>;
  const bool dbl = std::is_same_v<R, double>;
  LDFT_REQUIRE(sinv_k_ != nullptr && (dbl || sinv_k32_ != nullptr), "apply_s_inv: enable_s_inv was not called");
  if (sinv_version_ != nl_.version()) build_s_inv();
  ScopedTimer timer(dev_, dbl ? "S^-1 (GEMM)" : "S^-1 (GEMM, single)");
  ArenaScope scope(dev_.arena());
  C* p = dev_.arena().alloc<C>(nvec * nproj);
  C* kp = dev_.arena().alloc<C>(nvec * nproj);
  const C* table = nl_.table<R>();
  const C* kmat = dbl ? reinterpret_cast<const C*>(sinv_k_) : reinterpret_cast<const C*>(sinv_k32_);
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj, kk = static_cast<i64>(nproj) * nproj;
  const bool real = basis_.gamma_half();
  for (int s = 0; s < nspin_; ++s)
    wave_gemm(dev_, real, 'C', 'N', nproj, nband, npw, C{1, 0}, table, npw, nl_.table_stride(), x + s * nk * sx, npw,
              sx, C{0, 0}, p + s * nk * sp, nproj, sp, nk);
  if (y != x) dev_.copy(y, x, static_cast<std::size_t>(nvec) * npw * sizeof(C));
  for (int s = 0; s < nspin_; ++s)
    gemm_batched(dev_, 'N', 'N', nproj, nband, nproj, C{1, 0}, kmat, nproj, kk, p + s * nk * sp, nproj, sp,
                 C{0, 0}, kp + s * nk * sp, nproj, sp, nk);
  for (int s = 0; s < nspin_; ++s)
    wave_gemm(dev_, real, 'N', 'N', npw, nband, nproj, C{-1, 0}, table, npw, nl_.table_stride(), kp + s * nk * sp,
              nproj, sp, C{1, 0}, y + s * nk * sx, npw, sx, nk);
  dev_.sync();  // p and kp are scratch
}

// The graphs of apply(), by their arguments (set_graphs).
struct Hamiltonian::GraphCache {
  using Key = std::array<std::uintptr_t, 23>;
  struct Entry {
    gpuGraphExec_t exec = nullptr;
  };
  static constexpr std::size_t kMaxKeys = 512;  // keys seen once, kept to recognise a repeat
  static constexpr int kMaxGraphs = 64;         // graphs held (LOBPCG's blocks: a handful of shapes)
  std::map<Key, Entry> map;
  int captured = 0;
  bool off = false;
};

void Hamiltonian::GraphCacheFree::operator()(GraphCache* c) const {
  if (!c) return;
  for (auto& kv : c->map)
    if (kv.second.exec) gpuGraphExecDestroy(kv.second.exec);
  delete c;
}

void Hamiltonian::set_graphs(bool on) {
  if (on && !graphs_) graphs_.reset(new GraphCache);
  if (!on) graphs_.reset();
}

int Hamiltonian::graphs_captured() const { return graphs_ ? graphs_->captured : 0; }

template <class R>
bool Hamiltonian::apply_graph(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  GraphCache& c = *graphs_;
  if (c.off || dev_.capturing() || dev_.profiler().enabled || dev_.arena().checked()) return false;
  if (nl_.tiled() || (hub_ && hub_->tiled()) || active_spin_ != 0) return false;
  const auto u = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p); };
  const double work = dev_.gemm_emulation_work();
  std::uintptr_t work_bits = 0;
  std::memcpy(&work_bits, &work, sizeof(work));
  const GraphCache::Key key{u(x), u(hx), static_cast<std::uintptr_t>(nband), sizeof(R), dev_.arena().used(),
                            u(veff_), u(vtau_), u(local_field()), static_cast<std::uintptr_t>(tau_paired_), u(hub_),
                            u(nl_.d_dmat()), u(hub_ ? hub_->d_dmat() : nullptr), u(nl_.template table<R>()),
                            u(hub_ ? hub_->template table<R>() : nullptr), u(sub_ ? sub_->veff_ : nullptr),
                            u(sub_ ? sub_->vtau_ : nullptr), static_cast<std::uintptr_t>(dev_.gemm_emulation_mode()),
                            static_cast<std::uintptr_t>(dev_.gemm_emulation_bits()), work_bits,
                            static_cast<std::uintptr_t>(basis_.npw_pad()), static_cast<std::uintptr_t>(nks()), u(rs_),
                            static_cast<std::uintptr_t>(rs_ ? rs_->shape_key() : 0)};
  auto it = c.map.find(key);
  if (it == c.map.end()) {  // first sight: run as usual (plans and handles get made on first use)
    if (c.map.size() >= GraphCache::kMaxKeys) {
      for (auto j = c.map.begin(); j != c.map.end();) j = j->second.exec ? std::next(j) : c.map.erase(j);
    }
    if (c.map.size() < GraphCache::kMaxKeys) c.map.emplace(key, GraphCache::Entry{});
    return false;
  }
  GraphCache::Entry& e = it->second;
  if (!e.exec) {
    if (c.captured >= GraphCache::kMaxGraphs) return false;
    gpuStream_t st = dev_.stream();
    if (gpuStreamBeginCapture(st, gpuStreamCaptureModeThreadLocal) != gpuSuccess) {
      (void)gpuGetLastError();
      c.off = true;
      return false;
    }
    dev_.set_capturing(true);
    bool ok = true;
    try {
      apply_local(x, hx, nband);
      add_nonlocal(x, hx, nband);
    } catch (...) {
      ok = false;
    }
    dev_.set_capturing(false);
    gpuGraph_t g = nullptr;
    const gpuError_t end = gpuStreamEndCapture(st, &g);
    gpuGraphExec_t ex = nullptr;
    ok = ok && end == gpuSuccess && g != nullptr && gpuGraphInstantiate(&ex, g, 0) == gpuSuccess;
    if (g) gpuGraphDestroy(g);
    if (!ok) {  // (something in the product cannot be recorded: run it as usual from now on)
      if (ex) gpuGraphExecDestroy(ex);
      (void)gpuGetLastError();
      c.off = true;
      return false;
    }
    e.exec = ex;
    ++c.captured;
  }
  LDFT_CUDA(gpuGraphLaunch(e.exec, dev_.stream()));
  ++graph_replays_;
  return true;
}

template <class R, class F>
bool Hamiltonian::split_bands(const Cplx<R>* x, Cplx<R>* out, int nband, F&& f) {
  if (!split_ || in_split_ || nband < split_->size()) return false;
  const int g = split_->size(), r = split_->rank(), ks_n = nks();
  const i64 npw = basis_.npw_pad();
  auto lo = [&](int q) { return static_cast<int>(static_cast<long long>(nband) * q / g); };
  const int b0 = lo(r), m = lo(r + 1) - b0;
  in_split_ = true;
  const bool rows_paused = dev_.pause_row_split(true);  // (the ranks' products differ from here on)
  try {
    if (ks_n == 1) {
      f(x + b0 * npw, out + b0 * npw, m);
    } else {
      ArenaScope scope(dev_.arena());
      const std::size_t blk = static_cast<std::size_t>(m) * npw * sizeof(Cplx<R>);
      Cplx<R>* xs = dev_.arena().alloc<Cplx<R>>(static_cast<i64>(ks_n) * m * npw);
      Cplx<R>* os = dev_.arena().alloc<Cplx<R>>(static_cast<i64>(ks_n) * m * npw);
      for (int ks = 0; ks < ks_n; ++ks)
        dev_.copy(xs + static_cast<i64>(ks) * m * npw, x + (static_cast<i64>(ks) * nband + b0) * npw, blk);
      f(xs, os, m);
      for (int ks = 0; ks < ks_n; ++ks)
        dev_.copy(out + (static_cast<i64>(ks) * nband + b0) * npw, os + static_cast<i64>(ks) * m * npw, blk);
    }
  } catch (...) {
    in_split_ = false;
    dev_.pause_row_split(rows_paused);
    throw;
  }
  in_split_ = false;
  dev_.pause_row_split(rows_paused);
  std::vector<Comm::Segment> seg;
  for (int ks = 0; ks < ks_n; ++ks)
    for (int q = 0; q < g; ++q)
      seg.push_back({(static_cast<std::size_t>(ks) * nband + lo(q)) * npw * sizeof(Cplx<R>),
                     static_cast<std::size_t>(lo(q + 1) - lo(q)) * npw * sizeof(Cplx<R>), q});
  split_->allgather_device(out, seg);
  return true;
}

template <class R>
void Hamiltonian::apply(const Cplx<R>* x, Cplx<R>* hx, int nband) {
  if (split_bands(x, hx, nband, [&](const Cplx<R>* xs, Cplx<R>* os, int m) { apply(xs, os, m); })) return;
  if (!(graphs_ && apply_graph(x, hx, nband))) {
    apply_local(x, hx, nband);
    add_nonlocal(x, hx, nband);
  }
  napply_ += static_cast<i64>(nks()) * nband;
}

template void Hamiltonian::apply_s<double>(const c64*, c64*, int);
template void Hamiltonian::apply_s_inv<double>(const c64*, c64*, int);
template void Hamiltonian::apply_s_inv<float>(const c32*, c32*, int);
template void Hamiltonian::apply_s<float>(const c32*, c32*, int);
template void Hamiltonian::apply<double>(const c64*, c64*, int);
template void Hamiltonian::apply<float>(const c32*, c32*, int);
template void Hamiltonian::apply_local<double>(const c64*, c64*, int);
template void Hamiltonian::apply_local<float>(const c32*, c32*, int);
template void Hamiltonian::apply_potential<double>(const c64*, c64*, int, const double*, const double*);
template void Hamiltonian::apply_potential<float>(const c32*, c32*, int, const double*, const double*);
template void Hamiltonian::add_nonlocal<double>(const c64*, c64*, int);
template void Hamiltonian::add_nonlocal<float>(const c32*, c32*, int);
template void Hamiltonian::add_projectors<double>(const NonlocalProjectors&, const c64*, c64*, int);
template void Hamiltonian::add_projectors<float>(const NonlocalProjectors&, const c32*, c32*, int);

}  // namespace ldft
