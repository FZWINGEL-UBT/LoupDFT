#include "derived/periodic_rpa_gspace.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "api/system.hpp"
#include "api/system_exx.hpp"
#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
namespace {

using Index = std::array<int, 3>;

int shifted_idx(const Index& k, const Index& q, int sign, const Index& mesh) {
  int code = 0;
  for (int a = 0; a < 3; ++a) code = code * mesh[a] + (k[a] + sign * q[a] + mesh[a]) % mesh[a];
  return code;
}

// Gauss-Legendre quadrature on (-1, 1), mapped to omega in (0, inf):
//   omega_j = omega0 * (1 + t_j) / (1 - t_j),  W_j = (w_j / (2*pi)) * 2 * omega0 / (1 - t_j)^2.
void make_freq_quadrature(int n, double omega0, std::vector<double>& omegas, std::vector<double>& weights) {
  LDFT_REQUIRE(n >= 4 && n <= 128, "periodic G-space RPA: nomega must be in [4, 128]");
  omegas.resize(n);
  weights.resize(n);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
    double pp = 0.0;
    for (int it = 0; it < 60; ++it) {
      double p1 = 1.0, p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1.0);
      const double dz = p1 / pp;
      z -= dz;
      if (std::abs(dz) <= 1.0e-15) break;
    }
    const double w = 2.0 / ((1.0 - z * z) * pp * pp);
    const double t_lo = -z, t_hi = z;
    omegas[i] = omega0 * (1.0 + t_lo) / (1.0 - t_lo);
    weights[i] = (w / kTwoPi) * 2.0 * omega0 / ((1.0 - t_lo) * (1.0 - t_lo));
    const int j = n - 1 - i;
    omegas[j] = omega0 * (1.0 + t_hi) / (1.0 - t_hi);
    weights[j] = (w / kTwoPi) * 2.0 * omega0 / ((1.0 - t_hi) * (1.0 - t_hi));
  }
}

// 13 inversion-unique directions of the 26-point octahedral Lebedev rule (exact up to L = 7).
struct LebedevDir {
  double x, y, z, w;
};

const std::array<LebedevDir, 13> kLebedev26 = {{
    {1.0, 0.0, 0.0, 2.0 / 21.0},
    {0.0, 1.0, 0.0, 2.0 / 21.0},
    {0.0, 0.0, 1.0, 2.0 / 21.0},
    {0.70710678118654752, 0.70710678118654752, 0.0, 8.0 / 105.0},
    {0.70710678118654752, -0.70710678118654752, 0.0, 8.0 / 105.0},
    {0.70710678118654752, 0.0, 0.70710678118654752, 8.0 / 105.0},
    {0.70710678118654752, 0.0, -0.70710678118654752, 8.0 / 105.0},
    {0.0, 0.70710678118654752, 0.70710678118654752, 8.0 / 105.0},
    {0.0, 0.70710678118654752, -0.70710678118654752, 8.0 / 105.0},
    {0.57735026918962576, 0.57735026918962576, 0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, 0.57735026918962576, -0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, -0.57735026918962576, 0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, -0.57735026918962576, -0.57735026918962576, 9.0 / 140.0},
}};

inline double log1p_minus_x(double x) {
  if (x <= 0.0) return 0.0;
  if (x < 1.0e-4) return -x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
  return std::log1p(x) - x;
}

struct LrSphere {
  std::vector<int> miller;  // [3 * ng]
  std::vector<double> gain; // [ng]: sqrt(v_LR(G+q) / (vol * nk)) / nf
  std::vector<double> pcart; // [3 * ng]: Cartesian G+q
  std::vector<double> p2;   // [ng]
  int ng() const { return static_cast<int>(gain.size()); }
};

LrSphere build_lr_sphere(const Lattice& lat, const Vec3& q, double omega, double pcut, int nk, i64 nf) {
  LrSphere sp;
  const Mat3 a = lat.a(), b = lat.b();
  int lim[3];
  for (int d = 0; d < 3; ++d) {
    const Vec3 row{{a.m[d][0], a.m[d][1], a.m[d][2]}};
    lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi)) + 1;
  }
  const double pcut2 = pcut * pcut;
  const double scale = std::sqrt(kFourPi / lat.volume() / nk) / static_cast<double>(nf);
  const double inv_8w2 = omega > 0.0 ? 0.125 / (omega * omega) : 0.0;
  for (int m0 = -lim[0]; m0 <= lim[0]; ++m0)
    for (int m1 = -lim[1]; m1 <= lim[1]; ++m1)
      for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
        const Vec3 p = vecmat({{m0 + q[0], m1 + q[1], m2 + q[2]}}, b);
        const double p2 = dot(p, p);
        if (p2 < 1.0e-14 || p2 > pcut2) continue;
        sp.miller.push_back(m0);
        sp.miller.push_back(m1);
        sp.miller.push_back(m2);
        sp.pcart.push_back(p[0]);
        sp.pcart.push_back(p[1]);
        sp.pcart.push_back(p[2]);
        sp.p2.push_back(p2);
        const double att = omega > 0.0 ? std::exp(-inv_8w2 * p2) : 0.0;
        sp.gain.push_back(scale / std::sqrt(p2) * att);
      }
  return sp;
}

// Compute exact GKS velocity matrix elements V[s][k][alpha][nb][nb] (host, column-major nb x nb):
//   V_{n,m}(k, alpha) = <u_{n,k,s} | dH_GKS / dk_alpha | u_{m,k,s}>
// Includes:
//   1) Kinetic + meta-GGA v_tau: 1/2 { (1 + v_tau(r)), (k_alpha + G_alpha) }
//   2) Nonlocal pseudopotential: (dB/dp_alpha) D B^H + B D (dB/dp_alpha)^H
//   3) Optional LR exact exchange commutator: i[K_LR, r_alpha] via d/dp_alpha v_LR(G + k - k')
std::vector<c64> compute_velocity_matrices(System& s, const c64* psi_solver, const double* occ,
                                           const double* vtau, bool vtau_on_wave_grid, double omega,
                                           double pcut, bool include_exx_velocity) {
  Device& dev = *s.dev;
  Arena& ar = dev.arena();
  ArenaScope scope(ar);

  const int nspin = s.params.nspin;
  const int nk = s.basis->nk();
  const int nks = nspin * nk;
  const int nb = s.nbands;
  const double g_s = 2.0 / static_cast<double>(nspin);

  // Full-sphere complex wavefunctions and nonlocal projectors for velocity operator.
  // Caller MUST invoke s.ensure_full() before entering any ArenaScope so persistent tables aren't freed on pop!
  LDFT_REQUIRE(!s.gamma_real || (s.wfft && s.nonlocal),
               "periodic G-space RPA: s.ensure_full() must be called outside ArenaScope");
  const PwBasis& full = *s.basis;
  WaveFft& wf_full = *s.wfft;
  NonlocalProjectors& nl = *s.nonlocal;
  nl.update(*s.atoms);

  const c64* psi = s.gamma_real ? s.expand_gamma(psi_solver, nb) : psi_solver;
  const int npw = full.npw_pad();
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 sb = static_cast<i64>(nb) * nb;

  // V_dev layout: [3][nks][nb][nb], column-major nb x nb per (alpha, ks)
  c64* v_dev = ar.alloc_zero<c64>(3LL * nks * sb);

  // --- Piece 1: Kinetic + meta-GGA v_tau ---
  // Prepare v_tau on full wave grid (spectral transfer if dual grid was active).
  const double* vtau_full = nullptr;
  if (vtau) {
    if (vtau_on_wave_grid && s.grid_w) {
      double* vt = ar.alloc<double>(static_cast<i64>(nspin) * s.grid->nfft());
      s.grid->spectral_transfer(*s.grid_w, vtau, vt, nspin);
      vtau_full = vt;
    } else {
      vtau_full = vtau;
    }
  }
  {
    ArenaScope kscope(ar);
    c64* work = ar.alloc<c64>(static_cast<i64>(nks) * sw);
    const double* kpg = full.d_kpg();
    const i32* fidx = full.d_fft_index();
    const i64 nf = wf_full.nfft();
    const double inv_nf = 1.0 / static_cast<double>(nf);

    // Precompute w_m(G) = FFT[0.5 * vtau(r) * IFFT[psi_m](r)] if vtau is present.
    c64* vtau_psi = nullptr;
    if (vtau_full) {
      vtau_psi = ar.alloc<c64>(static_cast<i64>(nks) * sw);
      const int batch = wf_full.batch();
      const i64 total_w = static_cast<i64>(nks) * nb;
      c64* box = wf_full.buffer();
      for (i64 w0 = 0; w0 < total_w; w0 += batch) {
        const int cnt = static_cast<int>(std::min<i64>(batch, total_w - w0));
        wf_full.to_real<double>(psi, w0, cnt, nb);
        parallel_for(dev, static_cast<i64>(cnt) * nf, [=] __device__(i64 i) {
          const i64 w = w0 + i / nf;
          const int spin = static_cast<int>((w / nb) / nk);
          const i64 r = i % nf;
          box[i] = box[i] * (0.5 * vtau_full[spin * nf + r] * inv_nf);
        });
        wf_full.to_recip<double>(cnt);
        parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw);
          const i64 j = i / npw, w = w0 + j;
          const int ik = static_cast<int>((w / nb) % nk);
          const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
          vtau_psi[w * npw + g] = idx >= 0 ? box[j * nf + idx] : c64{0.0, 0.0};
        });
      }
    }

    for (int alpha = 0; alpha < 3; ++alpha) {
      // work = (k_alpha + G_alpha) * psi
      parallel_for(dev, static_cast<i64>(nks) * sw, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const i64 w = i / npw;
        const int ik = static_cast<int>((w / nb) % nk);
        const i64 kg = static_cast<i64>(ik) * npw + g;
        const double pa = fidx[kg] >= 0 ? kpg[3 * kg + alpha] : 0.0;
        work[i] = psi[i] * pa;
      });
      if (vtau_full) {
        // Add 0.5 * FFT[vtau * IFFT[(k_a + G_a) psi]] + (k_a + G_a) * vtau_psi
        const int batch = wf_full.batch();
        const i64 total_w = static_cast<i64>(nks) * nb;
        c64* box = wf_full.buffer();
        for (i64 w0 = 0; w0 < total_w; w0 += batch) {
          const int cnt = static_cast<int>(std::min<i64>(batch, total_w - w0));
          wf_full.to_real<double>(work, w0, cnt, nb);
          parallel_for(dev, static_cast<i64>(cnt) * nf, [=] __device__(i64 i) {
            const i64 w = w0 + i / nf;
            const int spin = static_cast<int>((w / nb) / nk);
            const i64 r = i % nf;
            box[i] = box[i] * (0.5 * vtau_full[spin * nf + r] * inv_nf);
          });
          wf_full.to_recip<double>(cnt);
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
            const int g = static_cast<int>(i % npw);
            const i64 j = i / npw, w = w0 + j;
            const int ik = static_cast<int>((w / nb) % nk);
            const i64 kg = static_cast<i64>(ik) * npw + g;
            const i32 idx = fidx[kg];
            if (idx >= 0) {
              const double pa = kpg[3 * kg + alpha];
              work[w * npw + g] = work[w * npw + g] + box[j * nf + idx] + vtau_psi[w * npw + g] * pa;
            }
          });
        }
      }
      gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, psi, npw, sw,
                   work, npw, sw, c64{1.0, 0.0}, v_dev + static_cast<i64>(alpha) * nks * sb, nb, sb, nks);
    }
  }

  // --- Piece 2: Nonlocal pseudopotential commutator i[V_nl, r] = dV_nl/dk ---
  const int nproj = nl.nproj();
  if (nproj > 0) {
    ArenaScope nscope(ar);
    const i64 tstride = nl.table_stride();
    const i64 pstride = static_cast<i64>(nproj) * nb;
    c64* dB = ar.alloc<c64>(3LL * nk * tstride);
    nl.gradient_table(*s.atoms, dB);
    c64* P = ar.alloc<c64>(static_cast<i64>(nks) * pstride);
    c64* DP = ar.alloc<c64>(static_cast<i64>(nks) * pstride);
    c64* dP = ar.alloc<c64>(static_cast<i64>(nks) * pstride);
    c64* DdP = ar.alloc<c64>(static_cast<i64>(nks) * pstride);

    for (int spin = 0; spin < nspin; ++spin) {
      gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                   nl.d_table(), npw, tstride,
                   psi + static_cast<i64>(spin) * nk * sw, npw, sw,
                   c64{0.0, 0.0}, P + static_cast<i64>(spin) * nk * pstride, nproj, pstride, nk);
    }
    nl.apply_d(P, DP, static_cast<i64>(nks) * nb, nb);

    for (int alpha = 0; alpha < 3; ++alpha) {
      const c64* dBa = dB + static_cast<i64>(alpha) * nk * tstride;
      for (int spin = 0; spin < nspin; ++spin) {
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                     dBa, npw, tstride,
                     psi + static_cast<i64>(spin) * nk * sw, npw, sw,
                     c64{0.0, 0.0}, dP + static_cast<i64>(spin) * nk * pstride, nproj, pstride, nk);
      }
      nl.apply_d(dP, DdP, static_cast<i64>(nks) * nb, nb);
      c64* va = v_dev + static_cast<i64>(alpha) * nks * sb;
      gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, dP, nproj, pstride,
                   DP, nproj, pstride, c64{1.0, 0.0}, va, nb, sb, nks);
      gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, P, nproj, pstride,
                   DdP, nproj, pstride, c64{1.0, 0.0}, va, nb, sb, nks);
    }
  }

  // --- Piece 3: LR exact exchange commutator i[K_LR, r] = dK_LR/dk ---
  // <u_{n,k}| dK_LR/dk_alpha | u_{m,k}> =
  //   +(1/(vol * nk * nf^2)) sum_{k', j} f_{j,k'} sum_{G: p!=0} F_{jn}^*(G) F_{jm}(G) *
  //     p_alpha * (4pi/p^2) * exp(-p^2/(4*omega^2)) * (2/p^2 + 1/(2*omega^2))
  if (include_exx_velocity && omega > 0.0) {
    ArenaScope escope(ar);
    WaveFft& wf = wf_full;
    const i64 nf = wf.nfft();
    const auto dims = full.fft_dims();
    const int d0 = dims[0], d1 = dims[1], d2 = dims[2];
    const double vol = full.lattice().volume();
    const double pref = 1.0 / (vol * nk * static_cast<double>(nf) * static_cast<double>(nf));
    const double inv_4w2 = 0.25 / (omega * omega);
    const double inv_2w2 = 0.5 / (omega * omega);

    std::vector<ExchangeBounds> bounds(nk);
    for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

    c64* orb_k = ar.alloc<c64>(static_cast<i64>(nb) * nf);
    c64* orb_kp = ar.alloc<c64>(nf);  // one occupied j at k'

    for (int spin = 0; spin < nspin; ++spin) {
      const c64* psi_s = psi + static_cast<i64>(spin) * nk * sw;
      for (int k = 0; k < nk; ++k) {
        exchange_orbitals<c64>(dev, wf, psi_s, nb, k, 0, nb, orb_k);
        for (int kp = 0; kp < nk; ++kp) {
          // Check which j at (spin, kp) are occupied
          std::vector<int> occ_j;
          for (int j = 0; j < nb; ++j) {
            const double fj = occ[(spin * nk + kp) * nb + j] / g_s;
            if (fj > 1.0e-12) occ_j.push_back(j);
          }
          if (occ_j.empty()) continue;

          Vec3 qdiff;
          for (int d = 0; d < 3; ++d) qdiff[d] = full.kfrac()[k][d] - full.kfrac()[kp][d];
          const LrSphere sp = build_lr_sphere(full.lattice(), qdiff, omega, pcut, nk, nf);
          const int ng = sp.ng();
          if (ng == 0) continue;

          // Filter G vectors inside pair-product support of (kp -> k) and precompute FFT indices & 3 weights
          std::vector<i64> h_fft_idx;
          std::vector<double> h_w[3];
          h_fft_idx.reserve(ng);
          for (int a = 0; a < 3; ++a) h_w[a].reserve(ng);
          for (int g = 0; g < ng; ++g) {
            bool inside = true;
            int m[3];
            for (int d = 0; d < 3; ++d) {
              m[d] = sp.miller[3 * g + d];
              const int lo = bounds[k].lo[d] - bounds[kp].hi[d];
              const int hi = bounds[k].hi[d] - bounds[kp].lo[d];
              if (m[d] < lo || m[d] > hi) inside = false;
            }
            if (!inside) continue;
            const int r0 = (m[0] % d0 + d0) % d0;
            const int r1 = (m[1] % d1 + d1) % d1;
            const int r2 = (m[2] % d2 + d2) % d2;
            h_fft_idx.push_back((static_cast<i64>(r0) * d1 + r1) * d2 + r2);
            const double p2 = sp.p2[g];
            const double base = pref * (kFourPi / p2) * std::exp(-inv_4w2 * p2) * (2.0 / p2 + inv_2w2);
            for (int a = 0; a < 3; ++a) h_w[a].push_back(base * sp.pcart[3 * g + a]);
          }
          const int ng_act = static_cast<int>(h_fft_idx.size());
          if (ng_act == 0) continue;

          ArenaScope pscope(ar);
          i64* d_idx = ar.alloc<i64>(ng_act);
          double* d_w = ar.alloc<double>(3LL * ng_act);
          dev.upload(d_idx, h_fft_idx.data(), ng_act * sizeof(i64));
          for (int a = 0; a < 3; ++a) dev.upload(d_w + static_cast<i64>(a) * ng_act, h_w[a].data(), ng_act * sizeof(double));
          c64* R = ar.alloc<c64>(static_cast<i64>(ng_act) * nb);
          c64* WR = ar.alloc<c64>(static_cast<i64>(ng_act) * nb);
          const int ks = spin * nk + k;

          for (int j : occ_j) {
            const double fj = occ[(spin * nk + kp) * nb + j] / g_s;
            exchange_orbitals<c64>(dev, wf, psi_s, nb, kp, j, 1, orb_kp);
            for (int m0 = 0; m0 < nb; m0 += wf.batch()) {
              const int cnt = std::min(wf.batch(), nb - m0);
              exchange_products<c64>(dev, wf, orb_kp, orb_k + static_cast<i64>(m0) * nf, cnt, false);
              const c64* box = wf.buffer();
              parallel_for(dev, static_cast<i64>(cnt) * ng_act, [=] __device__(i64 t) {
                const i64 g = t % ng_act;
                const i64 b_idx = t / ng_act;
                R[static_cast<i64>(m0 + b_idx) * ng_act + g] = box[b_idx * nf + d_idx[g]];
              });
            }
            for (int a = 0; a < 3; ++a) {
              const double* wa = d_w + static_cast<i64>(a) * ng_act;
              parallel_for(dev, static_cast<i64>(nb) * ng_act, [=] __device__(i64 t) {
                WR[t] = R[t] * (fj * wa[t % ng_act]);
              });
              gemm_batched(dev, 'C', 'N', nb, nb, ng_act, c64{1.0, 0.0}, R, ng_act, 0,
                           WR, ng_act, 0, c64{1.0, 0.0},
                           v_dev + (static_cast<i64>(a) * nks + ks) * sb, nb, sb, 1);
            }
          }
        }
      }
    }
  }

  std::vector<c64> v_host(3LL * nks * sb);
  dev.download(v_host.data(), v_dev, v_host.size() * sizeof(c64));
  return v_host;
}

struct TransDesc {
  int spin;
  int k;
  int target;     // k + sign * q
  int sign;       // +1 or -1
  int n;          // initial band (higher occ)
  int m;          // final band (lower occ)
  double df;      // g_s * (f_n - f_m) > 0 (doubled at gamma_real)
  double delta;   // eps_m - eps_n > 0
  c64 head[3];    // sqrt(4pi / (vol * nk)) * d_alpha(n, m), q == 0 only
};

}  // namespace

PeriodicRpaResult periodic_rpa_gspace(System& s, const c64* psi, const double* energies,
                                      const double* occ, const double* dos_weight,
                                      const double* vtau, const std::array<int, 3>& mesh,
                                      const PeriodicRpaOptions& opt) {
  LDFT_REQUIRE(opt.omega > 0.0 && std::isfinite(opt.omega), "periodic G-space RPA: omega must be positive");
  LDFT_REQUIRE(opt.pcut_sigma >= 4.0 && opt.pcut_sigma <= 16.0, "periodic G-space RPA: invalid pcut_sigma");
  Device& dev = *s.dev;
  WaveFft& wf = exchange_waves(s);
  const PwBasis& full = *s.basis;
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nb = s.nbands;
  const bool real_gamma = wf.basis().gamma_half();
  const double g_s = 2.0 / static_cast<double>(nspin);
  const double vol = full.lattice().volume();
  const i64 nf = wf.nfft();
  const auto dims = wf.basis().fft_dims();
  const int d0 = dims[0], d1 = dims[1], d2 = dims[2];

  // Validate k-mesh mapping
  const auto& points = full.kfrac();
  std::vector<Index> pos(nk);
  std::vector<int> slot(nk);
  for (int k = 0; k < nk; ++k) {
    for (int a = 0; a < 3; ++a) {
      const auto step = std::llround((points[k][a] - points[0][a]) * mesh[a]);
      pos[k][a] = static_cast<int>((step % mesh[a] + mesh[a]) % mesh[a]);
    }
    slot[shifted_idx({}, pos[k], 1, mesh)] = k;
  }

  std::vector<ExchangeBounds> bounds(nk);
  for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

  std::vector<double> omegas, w_omegas;
  make_freq_quadrature(opt.nomega, 0.5, omegas, w_omegas);

  // Precompute velocity matrices for q -> 0 head & wings and intraband metallic Drude term.
  if (opt.include_head_wings && s.gamma_real) s.ensure_full();
  const double pcut = opt.pcut_sigma * opt.omega;
  std::vector<c64> vel;
  double omega_p2[3][3] = {{0.0}};
  if (opt.include_head_wings) {
    vel = compute_velocity_matrices(s, psi, occ, vtau, opt.vtau_on_wave_grid, opt.omega, pcut, opt.include_exx_velocity);
    if (dos_weight) {
      const double dpref = kFourPi / (vol * nk);
      const i64 sb = static_cast<i64>(nb) * nb;
      const int nks = nspin * nk;
      for (int spin = 0; spin < nspin; ++spin) {
        for (int k = 0; k < nk; ++k) {
          const int ks = spin * nk + k;
          for (int n = opt.ncore; n < nb; ++n) {
            const double dw = dos_weight[ks * nb + n];
            if (dw <= 1.0e-15) continue;
            double vn[3];
            for (int a = 0; a < 3; ++a) {
              vn[a] = vel[(static_cast<i64>(a) * nks + ks) * sb + static_cast<i64>(n) * nb + n].re;
            }
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) omega_p2[a][b] += dpref * dw * vn[a] * vn[b];
          }
        }
      }
    }
  }

  PeriodicRpaResult res{};
  res.nq = nk;
  res.nomega = opt.nomega;
  for (int a = 0; a < 3; ++a) res.omega_p_sq[a] = omega_p2[a][a];

  // Cache real-space orbitals across all q if arena allows; otherwise transform per (spin, k) on demand.
  Arena& ar = dev.arena();
  ArenaScope top_scope(ar);
  const std::size_t orb_elem_bytes = real_gamma ? sizeof(double) : sizeof(c64);
  const i64 active_bands = nb - opt.ncore;
  const i64 total_orb = static_cast<i64>(nspin) * nk * active_bands;
  const std::size_t all_orb_bytes = static_cast<std::size_t>(total_orb) * nf * orb_elem_bytes;
  const bool cache_all_orbs = all_orb_bytes < (ar.capacity() - ar.used()) / 4;
  void* orb_cache = cache_all_orbs ? ar.alloc_bytes(all_orb_bytes) : nullptr;
  const i64 sw_solver = static_cast<i64>(nb) * wf.basis().npw_pad();
  if (cache_all_orbs) {
    for (int spin = 0; spin < nspin; ++spin) {
      const c64* psi_s = psi + static_cast<i64>(spin) * nk * sw_solver;
      for (int k = 0; k < nk; ++k) {
        const i64 off = (static_cast<i64>(spin) * nk + k) * active_bands * nf;
        if (real_gamma) {
          exchange_orbitals<double>(dev, wf, psi_s, nb, k, opt.ncore, active_bands,
                                    static_cast<double*>(orb_cache) + off);
        } else {
          exchange_orbitals<c64>(dev, wf, psi_s, nb, k, opt.ncore, active_bands,
                                 static_cast<c64*>(orb_cache) + off);
        }
      }
    }
  }

  std::vector<int> kplus(nk), kminus(nk);
  const double head_scale = std::sqrt(kFourPi / (vol * nk));

  for (const auto& step : pos) {
    const int fwd = shifted_idx({}, step, 1, mesh);
    const int bwd = shifted_idx({}, step, -1, mesh);
    if (fwd > bwd) continue;
    const double q_weight = (fwd == bwd ? 1.0 : 2.0) / static_cast<double>(nk);
    const bool is_gamma_q = (step[0] == 0 && step[1] == 0 && step[2] == 0);
    Vec3 q;
    for (int a = 0; a < 3; ++a)
      q[a] = static_cast<double>(step[a] > mesh[a] / 2 ? step[a] - mesh[a] : step[a]) / mesh[a];

    for (int k = 0; k < nk; ++k) {
      kplus[k] = slot[shifted_idx(pos[k], step, 1, mesh)];
      kminus[k] = slot[shifted_idx(pos[k], step, -1, mesh)];
    }

    const LrSphere sp = build_lr_sphere(full.lattice(), q, opt.omega, pcut, nk, nf);
    const int ng_body = sp.ng();
    res.ng_lr_max = std::max(res.ng_lr_max, ng_body);
    const bool do_hw = is_gamma_q && opt.include_head_wings;
    const int head_rows = do_hw ? 3 : 0;
    const int nrows = head_rows + ng_body;
    if (nrows == 0) continue;

    // Collect all active transitions (n -> m) with f_n > f_m + 1e-12 and delta > 1e-10
    std::vector<TransDesc> trans;
    const int nks = nspin * nk;
    const i64 sb = static_cast<i64>(nb) * nb;
    for (int spin = 0; spin < nspin; ++spin) {
      for (int k = 0; k < nk; ++k) {
        const int ks = spin * nk + k;
        for (int sgn : {1, -1}) {
          if (sgn < 0 && real_gamma) break;
          const int kp = (sgn > 0 ? kplus : kminus)[k];
          const int ksp = spin * nk + kp;
          for (int n = opt.ncore; n < nb; ++n) {
            const double fn = std::clamp(occ[ks * nb + n] / g_s, 0.0, 1.0);
            if (fn <= 1.0e-12) continue;
            const double en = energies[ks * nb + n];
            for (int m = opt.ncore; m < nb; ++m) {
              const double fm = std::clamp(occ[ksp * nb + m] / g_s, 0.0, 1.0);
              const double df = fn - fm;
              if (df <= 1.0e-12) continue;
              const double delta = energies[ksp * nb + m] - en;
              if (delta <= 1.0e-10) continue;
              TransDesc td{};
              td.spin = spin;
              td.k = k;
              td.target = kp;
              td.sign = sgn;
              td.n = n;
              td.m = m;
              td.df = (real_gamma ? 2.0 : 1.0) * g_s * df;
              td.delta = delta;
              if (do_hw) {
                for (int a = 0; a < 3; ++a) {
                  const c64 vnm = vel[(static_cast<i64>(a) * nks + ks) * sb + static_cast<i64>(m) * nb + n];
                  const c64 dval = sgn > 0 ? vnm : c64{-vnm.re, vnm.im};  // -conj(vnm) on backward branch
                  td.head[a] = dval * (head_scale / delta);
                }
              }
              trans.push_back(td);
            }
          }
        }
      }
    }
    if (trans.empty() && !(do_hw && dos_weight)) continue;

    // Precompute folds and support bounds per (k, sign)
    struct ChanInfo {
      int fold[3], lo[3], hi[3];
    };
    std::vector<ChanInfo> ch_plus(nk), ch_minus(nk);
    for (int k = 0; k < nk; ++k) {
      for (int sgn : {1, -1}) {
        const int kp = (sgn > 0 ? kplus : kminus)[k];
        ChanInfo& ci = (sgn > 0 ? ch_plus : ch_minus)[k];
        for (int d = 0; d < 3; ++d) {
          const double delta = full.kfrac()[kp][d] - full.kfrac()[k][d] - sgn * q[d];
          ci.fold[d] = static_cast<int>(std::llround(delta));
          ci.lo[d] = bounds[kp].lo[d] - bounds[k].hi[d];
          ci.hi[d] = bounds[kp].hi[d] - bounds[k].lo[d];
        }
      }
    }

    ArenaScope qscope(ar);
    const bool compute_static = do_hw && (!dos_weight || (omega_p2[0][0] + omega_p2[1][1] + omega_p2[2][2]) < 1.0e-12);
    const int nfreq_total = opt.nomega + (compute_static ? 1 : 0);

    // Upload LR body Miller indices and gains
    i32* d_miller = ng_body > 0 ? ar.alloc<i32>(3LL * ng_body) : nullptr;
    double* d_gain = ng_body > 0 ? ar.alloc<double>(ng_body) : nullptr;
    if (ng_body > 0) {
      dev.upload(d_miller, sp.miller.data(), 3LL * ng_body * sizeof(int));
      dev.upload(d_gain, sp.gain.data(), ng_body * sizeof(double));
    }

    // Allocate fixed per-q working buffers first so we know exact arena headroom for Q_chunk
    const int tile_max = std::min<int>(512, std::max<int>(32, static_cast<int>(trans.size())));
    c64* M_tile = ar.alloc<c64>(static_cast<i64>(nrows) * tile_max);
    c64* MW_tile = ar.alloc<c64>(static_cast<i64>(nrows) * tile_max);
    c64* d_head_tile = do_hw ? ar.alloc<c64>(3LL * tile_max) : nullptr;

    // Fallback single-k orbital scratch when all orbitals weren't cached
    void* scratch_occ = cache_all_orbs ? nullptr : ar.alloc_bytes(static_cast<std::size_t>(nf) * orb_elem_bytes);
    void* scratch_vir = cache_all_orbs ? nullptr : ar.alloc_bytes(static_cast<std::size_t>(wf.batch()) * nf * orb_elem_bytes);

    double* d_evals = ng_body > 0 ? ar.alloc<double>(ng_body) : nullptr;
    std::vector<double> h_evals(ng_body);
    c64* B_work = ng_body > 0 ? ar.alloc<c64>(static_cast<i64>(ng_body) * ng_body) : nullptr;
    c64* IB_work = (do_hw && ng_body > 0) ? ar.alloc<c64>(static_cast<i64>(ng_body) * ng_body) : nullptr;
    c64* W_work = (do_hw && ng_body > 0) ? ar.alloc<c64>(3LL * ng_body) : nullptr;
    c64* L_work = do_hw ? ar.alloc<c64>(9) : nullptr;

    // Choose frequency chunk size dynamically: 1 pass for normal crystals, multi-pass for large vacuum boxes/supercells
    const i64 mat_elems = static_cast<i64>(nrows) * nrows;
    const std::size_t one_q_bytes =
        static_cast<std::size_t>(mat_elems) * sizeof(c64) + static_cast<std::size_t>(tile_max) * sizeof(double) + 1024;
    const std::size_t avail = ar.capacity() - ar.used();
    const std::size_t q_budget = avail * 3 / 4;
    const int f_chunk =
        std::min(nfreq_total, static_cast<int>(q_budget / std::max<std::size_t>(1, one_q_bytes)));
    LDFT_REQUIRE(f_chunk >= 1,
                 "periodic G-space RPA: single Q matrix (" << (one_q_bytes >> 20)
                 << " MiB) exceeds arena headroom (" << (q_budget >> 20) << " MiB); increase arena_mb");

    std::vector<double> h_alpha(static_cast<std::size_t>(f_chunk) * tile_max);
    std::vector<c64> h_head(do_hw ? 3 * tile_max : 0);

    const int ntrans = static_cast<int>(trans.size());
    for (int freq0 = 0; freq0 < nfreq_total; freq0 += f_chunk) {
      const int freq_len = std::min(f_chunk, nfreq_total - freq0);
      ArenaScope fscope(ar);
      c64* Q_chunk = ar.alloc_zero<c64>(static_cast<i64>(freq_len) * mat_elems);
      double* d_alpha = ar.alloc<double>(static_cast<i64>(freq_len) * tile_max);

      int t_cursor = 0;
      while (t_cursor < ntrans) {
        const int t_start = t_cursor;
        const int t_end = std::min(ntrans, t_start + tile_max);
        const int tile_len = t_end - t_start;

        // Fill head rows and frequency weights for this tile on host
        for (int i = 0; i < tile_len; ++i) {
          const TransDesc& td = trans[t_start + i];
          if (do_hw) {
            for (int a = 0; a < 3; ++a) h_head[3 * i + a] = td.head[a];
          }
          for (int iw_loc = 0; iw_loc < freq_len; ++iw_loc) {
            const int iw = freq0 + iw_loc;
            if (iw < opt.nomega) {
              const double w = omegas[iw];
              h_alpha[static_cast<std::size_t>(iw_loc) * tile_len + i] =
                  td.df * td.delta / (td.delta * td.delta + w * w);
            } else {
              h_alpha[static_cast<std::size_t>(iw_loc) * tile_len + i] = td.df / td.delta;
            }
          }
        }
        dev.upload(d_alpha, h_alpha.data(), static_cast<std::size_t>(freq_len) * tile_len * sizeof(double));
        if (do_hw) {
          dev.upload(d_head_tile, h_head.data(), 3LL * tile_len * sizeof(c64));
          parallel_for(dev, 3LL * tile_len, [=] __device__(i64 p) {
            const i64 a = p % 3, col = p / 3;
            M_tile[col * nrows + a] = d_head_tile[p];
          });
        }

        // Fill body rows of M_tile in contiguous runs sharing (spin, k, target, sign, n)
        if (ng_body > 0) {
          int i = 0;
          while (i < tile_len) {
            const TransDesc& td0 = trans[t_start + i];
            int run = 1;
            while (i + run < tile_len && run < wf.batch()) {
              const TransDesc& td1 = trans[t_start + i + run];
              if (td1.spin != td0.spin || td1.k != td0.k || td1.target != td0.target ||
                  td1.sign != td0.sign || td1.n != td0.n || td1.m != td0.m + run)
                break;
              ++run;
            }
            const ChanInfo& ci = (td0.sign > 0 ? ch_plus : ch_minus)[td0.k];
            const int f0 = ci.fold[0], f1 = ci.fold[1], f2 = ci.fold[2];
            const int lo0 = ci.lo[0], lo1 = ci.lo[1], lo2 = ci.lo[2];
            const int hi0 = ci.hi[0], hi1 = ci.hi[1], hi2 = ci.hi[2];
            const int sgn = td0.sign;
            const c64* psi_s = psi + static_cast<i64>(td0.spin) * nk * sw_solver;

            if (real_gamma) {
              const double* u_left = nullptr;
              const double* u_right = nullptr;
              if (cache_all_orbs) {
                const auto* base = static_cast<const double*>(orb_cache);
                u_left = base + ((static_cast<i64>(td0.spin) * nk + td0.k) * active_bands + (td0.n - opt.ncore)) * nf;
                u_right = base + ((static_cast<i64>(td0.spin) * nk + td0.target) * active_bands + (td0.m - opt.ncore)) * nf;
              } else {
                exchange_orbitals<double>(dev, wf, psi_s, nb, td0.k, td0.n, 1, static_cast<double*>(scratch_occ));
                exchange_orbitals<double>(dev, wf, psi_s, nb, td0.target, td0.m, run, static_cast<double*>(scratch_vir));
                u_left = static_cast<const double*>(scratch_occ);
                u_right = static_cast<const double*>(scratch_vir);
              }
              exchange_products<double>(dev, wf, u_left, u_right, run, false);
              const c64* box = wf.buffer();
              parallel_for(dev, static_cast<i64>(run) * ng_body, [=] __device__(i64 t) {
                const i64 g = t % ng_body;
                const int b_idx = static_cast<int>(t / ng_body);
                const int m0 = d_miller[3 * g], m1 = d_miller[3 * g + 1], m2 = d_miller[3 * g + 2];
                const bool inside = (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2);
                c64 val{0.0, 0.0};
                if (inside) {
                  const int r0 = m0 < 0 ? m0 + d0 : m0;
                  const int r1 = m1 < 0 ? m1 + d1 : m1;
                  const int r2 = m2 < 0 ? m2 + d2 : m2;
                  const int o0 = m0 > 0 ? d0 - m0 : -m0;
                  const int o1 = m1 > 0 ? d1 - m1 : -m1;
                  const int o2 = m2 > 0 ? d2 - m2 : -m2;
                  const i64 idx = (static_cast<i64>(r0) * d1 + r1) * d2 + r2;
                  const i64 opp = (static_cast<i64>(o0) * d1 + o1) * d2 + o2;
                  const c64* bx = box + (b_idx / 2) * nf;
                  const c64 a = bx[idx], b = bx[opp];
                  val = (b_idx & 1) ? c64{(a.im + b.im) * 0.5, (b.re - a.re) * 0.5}
                                    : c64{(a.re + b.re) * 0.5, (a.im - b.im) * 0.5};
                  val = val * d_gain[g];
                }
                M_tile[static_cast<i64>(i + b_idx) * nrows + head_rows + g] = val;
              });
            } else {
              const c64* u_left = nullptr;
              const c64* u_right = nullptr;
              if (cache_all_orbs) {
                const auto* base = static_cast<const c64*>(orb_cache);
                u_left = base + ((static_cast<i64>(td0.spin) * nk + td0.k) * active_bands + (td0.n - opt.ncore)) * nf;
                u_right = base + ((static_cast<i64>(td0.spin) * nk + td0.target) * active_bands + (td0.m - opt.ncore)) * nf;
              } else {
                exchange_orbitals<c64>(dev, wf, psi_s, nb, td0.k, td0.n, 1, static_cast<c64*>(scratch_occ));
                exchange_orbitals<c64>(dev, wf, psi_s, nb, td0.target, td0.m, run, static_cast<c64*>(scratch_vir));
                u_left = static_cast<const c64*>(scratch_occ);
                u_right = static_cast<const c64*>(scratch_vir);
              }
              exchange_products<c64>(dev, wf, u_left, u_right, run, false);
              const c64* box = wf.buffer();
              parallel_for(dev, static_cast<i64>(run) * ng_body, [=] __device__(i64 t) {
                const i64 g = t % ng_body;
                const int b_idx = static_cast<int>(t / ng_body);
                const int m0 = sgn * d_miller[3 * g] - f0;
                const int m1 = sgn * d_miller[3 * g + 1] - f1;
                const int m2 = sgn * d_miller[3 * g + 2] - f2;
                const bool inside = (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2);
                c64 val{0.0, 0.0};
                if (inside) {
                  const int r0 = (m0 % d0 + d0) % d0;
                  const int r1 = (m1 % d1 + d1) % d1;
                  const int r2 = (m2 % d2 + d2) % d2;
                  const i64 idx = (static_cast<i64>(r0) * d1 + r1) * d2 + r2;
                  val = box[b_idx * nf + idx] * d_gain[g];
                  if (sgn < 0) val = conj(val);
                }
                M_tile[static_cast<i64>(i + b_idx) * nrows + head_rows + g] = val;
              });
            }
            i += run;
          }
        }

        // Accumulate Q[iw] += M_tile * diag(alpha_iw) * M_tile^H for this frequency chunk
        for (int iw_loc = 0; iw_loc < freq_len; ++iw_loc) {
          const double* al = d_alpha + static_cast<i64>(iw_loc) * tile_len;
          parallel_for(dev, static_cast<i64>(nrows) * tile_len, [=] __device__(i64 p) {
            MW_tile[p] = M_tile[p] * al[p / nrows];
          });
          gemm_batched(dev, 'N', 'C', nrows, nrows, tile_len, c64{1.0, 0.0},
                       MW_tile, nrows, 0, M_tile, nrows, 0,
                       c64{1.0, 0.0}, Q_chunk + static_cast<i64>(iw_loc) * mat_elems, nrows, 0, 1);
        }
        t_cursor = t_end;
      }

      // Evaluate Tr[log(I + Q) - Q] per frequency in this chunk
      for (int iw_loc = 0; iw_loc < freq_len; ++iw_loc) {
        const int iw = freq0 + iw_loc;
        const c64* Q_iw = Q_chunk + static_cast<i64>(iw_loc) * mat_elems;
        const bool is_static = (iw == opt.nomega);

        // Extract body B[ng_body][ng_body]
        double body_tr = 0.0;
        if (ng_body > 0) {
          if (do_hw) {
            parallel_for(dev, static_cast<i64>(ng_body) * ng_body, [=] __device__(i64 p) {
              const i64 r = p % ng_body, c = p / ng_body;
              const c64 v = Q_iw[(c + 3) * nrows + (r + 3)];
              B_work[p] = v;
              IB_work[p] = (r == c) ? c64{1.0 + v.re, 0.0} : v;
            });
          } else {
            dev.copy(B_work, Q_iw, static_cast<std::size_t>(ng_body) * ng_body * sizeof(c64));
          }
          if (!is_static) {
            dense_solver::eigvals(dev, B_work, ng_body, d_evals, false);
            dev.download(h_evals.data(), d_evals, ng_body * sizeof(double));
            for (double lam : h_evals) body_tr += log1p_minus_x(lam);
            res.drpa_body += q_weight * w_omegas[iw] * body_tr;
          }
        }

        if (do_hw) {
          // Download 3x3 head H from top-left of Q_iw
          c64 h_head3[9]{};
          for (int c = 0; c < 3; ++c) {
            dev.download(h_head3 + 3 * c, Q_iw + c * nrows, 3 * sizeof(c64));
          }
          double H[3][3], A[3][3];
          for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) H[r][c] = A[r][c] = 0.5 * (h_head3[c * 3 + r].re + h_head3[r * 3 + c].re);

          if (ng_body > 0) {
            // Local-field wing correction: L = W (I + B)^{-1} W^H, W is 3 x ng_body
            parallel_for(dev, 3LL * ng_body, [=] __device__(i64 p) {
              const i64 a = p % 3, g = p / 3;
              W_work[p] = Q_iw[(g + 3) * nrows + a];
            });
            LDFT_REQUIRE(dense_solver::potrf_batched(dev, IB_work, ng_body, 1) == 0,
                         "periodic G-space RPA: Cholesky failed for I + B at q = 0");
            trsm_right_upper_batched(dev, IB_work, ng_body, ng_body, 0, W_work, 3, 3, 0, 1);
            gemm_batched(dev, 'N', 'C', 3, 3, ng_body, c64{1.0, 0.0}, W_work, 3, 0,
                         W_work, 3, 0, c64{0.0, 0.0}, L_work, 3, 0, 1);
            c64 h_L[9]{};
            dev.download(h_L, L_work, 9 * sizeof(c64));
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < 3; ++c) A[r][c] -= 0.5 * (h_L[c * 3 + r].re + h_L[r * 3 + c].re);
          }

          if (is_static) {
            for (int a = 0; a < 3; ++a) res.eps_inf[a] = 1.0 + A[a][a];
          } else {
            // Harl & Kresse, PRB 81, 115126 (2010), Sec. II.C: at q -> 0 include the exact
            // interband dielectric head & local-field wings (A, H); do NOT inject the unregularized
            // q=0 intraband Drude pole Omega_p^2/w^2 into [log(1+x)-x], whose linear -Omega_p^2/w^2
            // counterterm diverges as -1/w_min at w -> 0 (in 3D metals the true finite-q Lindhard
            // intraband sub-cell integral vanishes as O(q_BZ^3 ln q_BZ)). Exact Drude omega_p_sq
            // is still computed and returned in res.omega_p_sq for metallic diagnostics.
            double hw_avg = 0.0;
            for (const auto& dir : kLebedev26) {
              const double qv[3] = {dir.x, dir.y, dir.z};
              double qAq = 0.0, qHq = 0.0;
              for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                  const double p = qv[r] * qv[c];
                  qAq += p * A[r][c];
                  qHq += p * H[r][c];
                }
              const double xA = std::max(0.0, qAq);
              const double xH = std::max(0.0, qHq);
              // log1p(xA) - xH = (log1p(xA) - xA) + (xA - xH) avoids cancellation when xA, xH << 1
              hw_avg += dir.w * (log1p_minus_x(xA) + (xA - xH));
            }
            res.drpa_head_wings += q_weight * w_omegas[iw] * hw_avg;
          }
        }
      }
    }
  }

  res.drpa_total = res.drpa_body + res.drpa_head_wings;
  LDFT_REQUIRE(std::isfinite(res.drpa_body) && std::isfinite(res.drpa_head_wings),
               "periodic G-space RPA: nonfinite correlation energy");
  return res;
}

}  // namespace ldft
