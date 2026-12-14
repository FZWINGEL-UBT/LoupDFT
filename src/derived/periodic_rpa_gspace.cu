#include "derived/periodic_rpa_gspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "api/system.hpp"
#include "api/system_exx.hpp"
#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "crystal/symmetry.hpp"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/ozaki.hpp"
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
        const double att = omega > 0.0 ? std::exp(-inv_8w2 * p2) : 1.0;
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
                                           const double* dos_weight, const double* vtau,
                                           bool vtau_on_wave_grid, double omega,
                                           double pcut, bool include_exx_velocity, double exx_velocity_scale) {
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
  //   +(1/(vol * nk)) sum_{k', j} f_{j,k'} sum_{G: p!=0} F_{jn}^*(G) F_{jm}(G) *
  //     p_alpha * (4pi/p^2) * exp(-p^2/(4*omega^2)) * (2/p^2 + 1/(2*omega^2))
  // where F_{jm}(G) = sum_{G1} c_{j,k'}^*(G1) c_{m,k}(G1 + G) via Parseval's identity (zero 3D FFTs!).
  if (include_exx_velocity && omega > 0.0 && std::abs(exx_velocity_scale) > 1.0e-14) {
    const char* gv_env = std::getenv("LOUPDFT_TENXC_GSPACE_VEL");
    const bool use_gspace_vel = !(gv_env && gv_env[0] == '0' && gv_env[1] == '\0');
    const double vol = full.lattice().volume();
    const double inv_4w2 = 0.25 / (omega * omega);
    const double inv_2w2 = 0.5 / (omega * omega);
    const double pcut_vel = std::min(pcut, 6.5 * omega);

    std::vector<ExchangeBounds> bounds(nk);
    for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

    if (use_gspace_vel) {
      ArenaScope escope(ar);
      const double pref_g = exx_velocity_scale / (vol * nk);

      // Flattened 3D LUTs and k-point Miller tables uploaded ONCE to GPU (zero host LUT loops / per-pair H2D stalls!)
      std::vector<i32> h_k_miller(static_cast<std::size_t>(nk) * npw * 3, 0);
      std::vector<i32> h_lut_meta(static_cast<std::size_t>(nk) * 8, 0);
      std::vector<i64> h_lut_off(nk, 0);
      std::vector<i32> h_lut_flat;
      for (int k = 0; k < nk; ++k) {
        const auto& spk = full.sphere(k);
        const int lo0 = bounds[k].lo[0], lo1 = bounds[k].lo[1], lo2 = bounds[k].lo[2];
        const int hi0 = bounds[k].hi[0], hi1 = bounds[k].hi[1], hi2 = bounds[k].hi[2];
        const int s0 = hi0 - lo0 + 1, s1 = hi1 - lo1 + 1, s2 = hi2 - lo2 + 1;
        const i64 off = static_cast<i64>(h_lut_flat.size());
        h_lut_off[k] = off;
        h_lut_meta[8 * k + 0] = lo0; h_lut_meta[8 * k + 1] = lo1; h_lut_meta[8 * k + 2] = lo2;
        h_lut_meta[8 * k + 3] = hi0; h_lut_meta[8 * k + 4] = hi1; h_lut_meta[8 * k + 5] = hi2;
        h_lut_meta[8 * k + 6] = s1;  h_lut_meta[8 * k + 7] = s2;
        h_lut_flat.resize(static_cast<std::size_t>(off) + static_cast<std::size_t>(s0) * s1 * s2, -1);
        for (int p = 0; p < spk.n(); ++p) {
          const int m0 = spk.miller[3 * p + 0], m1 = spk.miller[3 * p + 1], m2 = spk.miller[3 * p + 2];
          h_k_miller[(static_cast<std::size_t>(k) * npw + p) * 3 + 0] = m0;
          h_k_miller[(static_cast<std::size_t>(k) * npw + p) * 3 + 1] = m1;
          h_k_miller[(static_cast<std::size_t>(k) * npw + p) * 3 + 2] = m2;
          h_lut_flat[static_cast<std::size_t>(off) + (static_cast<std::size_t>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)] = p;
        }
      }

      std::vector<std::vector<i32>> occ_cols(nks);
      std::vector<std::vector<double>> occ_sf(nks);
      std::vector<int> n_row_ks(nks, 0);
      int max_nocc = 0;
      for (int spin = 0; spin < nspin; ++spin) {
        for (int k = 0; k < nk; ++k) {
          const int ks = spin * nk + k;
          for (int b = 0; b < nb; ++b) {
            const double f = occ[ks * nb + b] / g_s;
            if (f > 1.0e-12) {
              occ_cols[ks].push_back(b);
              occ_sf[ks].push_back(std::sqrt(f));
              n_row_ks[ks] = b + 1;
            } else if (dos_weight && dos_weight[ks * nb + b] > 1.0e-15) {
              n_row_ks[ks] = b + 1;
            }
          }
          max_nocc = std::max(max_nocc, static_cast<int>(occ_cols[ks].size()));
        }
      }

      if (max_nocc > 0) {
        i32* d_k_miller = ar.alloc<i32>(static_cast<i64>(h_k_miller.size()));
        i32* d_lut_flat = ar.alloc<i32>(static_cast<i64>(h_lut_flat.size()));
        dev.upload(d_k_miller, h_k_miller.data(), h_k_miller.size() * sizeof(i32));
        dev.upload(d_lut_flat, h_lut_flat.data(), h_lut_flat.size() * sizeof(i32));

        const std::size_t one_g_bytes = static_cast<std::size_t>(nb) * npw * sizeof(c64);
        const std::size_t s_budget = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(one_g_bytes, (ar.capacity() - ar.used()) / 6));
        const int max_cg = std::max(1, std::min(64, static_cast<int>(s_budget / std::max<std::size_t>(1, one_g_bytes))));
        const bool allow_ozaki = ozaki_enabled(dev) && (max_nocc >= 16);
        const i64 o_spin_stride = static_cast<i64>(allow_ozaki ? 2 : 1) * npw * max_nocc;
        c64* d_O_kp = ar.alloc<c64>(static_cast<i64>(nspin) * o_spin_stride);
        double* d_f_both = allow_ozaki ? ar.alloc<double>(2LL * max_cg * max_nocc * nb) : nullptr;
        i32* d_occ_cols = ar.alloc<i32>(max_nocc);
        double* d_occ_sf = ar.alloc<double>(max_nocc);
        c64* d_S = ar.alloc<c64>(static_cast<i64>(max_cg) * nb * npw);
        c64* d_F = ar.alloc<c64>(static_cast<i64>(max_cg) * max_nocc * nb);
        c64* d_A = ar.alloc<c64>(static_cast<i64>(max_cg) * max_nocc * nb);
        c64* d_B = ar.alloc<c64>(3LL * max_cg * max_nocc * nb);

        for (int kp = 0; kp < nk; ++kp) {
          bool any_occ_kp = false;
          for (int spin = 0; spin < nspin; ++spin) {
            if (!occ_cols[spin * nk + kp].empty()) any_occ_kp = true;
          }
          if (!any_occ_kp) continue;

          const auto& sp_kp = full.sphere(kp);
          const int npw_kp = sp_kp.n();
          const i32* mkp_ptr = d_k_miller + static_cast<i64>(kp) * npw * 3;

          // Pack weighted occupied columns [O_kp, i*O_kp] ONCE per kp for single-call stacked Ozaki
          for (int spin = 0; spin < nspin; ++spin) {
            const int ksp = spin * nk + kp;
            const int no = static_cast<int>(occ_cols[ksp].size());
            if (no == 0) continue;
            dev.upload(d_occ_cols, occ_cols[ksp].data(), static_cast<std::size_t>(no) * sizeof(i32));
            dev.upload(d_occ_sf, occ_sf[ksp].data(), static_cast<std::size_t>(no) * sizeof(double));
            const c64* psi_kp = psi + static_cast<i64>(ksp) * sw;
            c64* dst_o = d_O_kp + static_cast<i64>(spin) * o_spin_stride;
            const i64 n_o_elem = static_cast<i64>(no) * npw_kp;
            parallel_for(dev, n_o_elem, [=] __device__(i64 t) {
              const i64 c = t / npw_kp;
              const i64 p = t - c * npw_kp;
              const i32 jb = d_occ_cols[c];
              const c64 v = psi_kp[static_cast<i64>(jb) * npw + p] * d_occ_sf[c];
              dst_o[t] = v;
              if (allow_ozaki) dst_o[n_o_elem + t] = c64{-v.im, v.re};
            });
          }

          for (int k = 0; k < nk; ++k) {
            bool any_pair = false;
            for (int spin = 0; spin < nspin; ++spin) {
              if (!occ_cols[spin * nk + kp].empty() && n_row_ks[spin * nk + k] > 0) any_pair = true;
            }
            if (!any_pair) continue;

            Vec3 qdiff;
            for (int d = 0; d < 3; ++d) qdiff[d] = full.kfrac()[k][d] - full.kfrac()[kp][d];
            const LrSphere sp = build_lr_sphere(full.lattice(), qdiff, omega, pcut_vel, nk, 1);
            const int ng = sp.ng();
            if (ng == 0) continue;

            std::vector<i32> h_mg;
            std::vector<double> h_w[3];
            h_mg.reserve(3 * ng);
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
              h_mg.push_back(m[0]);
              h_mg.push_back(m[1]);
              h_mg.push_back(m[2]);
              const double p2 = sp.p2[g];
              const double base = pref_g * (kFourPi / p2) * std::exp(-inv_4w2 * p2) * (2.0 / p2 + inv_2w2);
              for (int a = 0; a < 3; ++a) h_w[a].push_back(base * sp.pcart[3 * g + a]);
            }
            const int ng_act = static_cast<int>(h_w[0].size());
            if (ng_act == 0) continue;

            ArenaScope pscope(ar);
            i32* d_mg = ar.alloc<i32>(3LL * ng_act);
            double* d_w = ar.alloc<double>(3LL * ng_act);
            dev.upload(d_mg, h_mg.data(), h_mg.size() * sizeof(i32));
            for (int a = 0; a < 3; ++a)
              dev.upload(d_w + static_cast<i64>(a) * ng_act, h_w[a].data(), static_cast<std::size_t>(ng_act) * sizeof(double));

            const i32* lut_k = d_lut_flat + h_lut_off[k];
            const int lo0 = h_lut_meta[8 * k + 0], lo1 = h_lut_meta[8 * k + 1], lo2 = h_lut_meta[8 * k + 2];
            const int hi0 = h_lut_meta[8 * k + 3], hi1 = h_lut_meta[8 * k + 4], hi2 = h_lut_meta[8 * k + 5];
            const int s1 = h_lut_meta[8 * k + 6], s2 = h_lut_meta[8 * k + 7];
            const i64 n_per_g = static_cast<i64>(nb) * npw_kp;
            for (int g0 = 0; g0 < ng_act; g0 += max_cg) {
              const int cg = std::min(max_cg, ng_act - g0);
              const i32* mg_ptr = d_mg + static_cast<i64>(g0) * 3;

              for (int spin = 0; spin < nspin; ++spin) {
                const int ksp = spin * nk + kp;
                const int ks = spin * nk + k;
                const int no = static_cast<int>(occ_cols[ksp].size());
                const int n_row_k = n_row_ks[ks];
                if (no == 0 || n_row_k == 0) continue;

                const c64* psi_k = psi + static_cast<i64>(ks) * sw;
                const c64* o_kp = d_O_kp + static_cast<i64>(spin) * o_spin_stride;
                parallel_for(dev, static_cast<i64>(cg) * n_per_g, [=] __device__(i64 t) {
                  const i64 gg = t / n_per_g;
                  const i64 rem = t - gg * n_per_g;
                  const i64 col = rem / npw_kp;
                  const i64 pa = rem - col * npw_kp;
                  const int m0 = mkp_ptr[3 * pa + 0] + mg_ptr[3 * gg + 0];
                  const int m1 = mkp_ptr[3 * pa + 1] + mg_ptr[3 * gg + 1];
                  const int m2 = mkp_ptr[3 * pa + 2] + mg_ptr[3 * gg + 2];
                  i32 pk = -1;
                  if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                    pk = lut_k[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
                  }
                  d_S[t] = (pk >= 0) ? psi_k[col * npw + pk] : c64{0.0, 0.0};
                });

                const int n_cols = cg * nb;
                const bool use_oz = allow_ozaki && (no >= 16) && (npw_kp >= 8) &&
                                    (static_cast<double>(2 * no) * n_cols * (2.0 * npw_kp) >= 67108864.0);
                if (use_oz) {
                  gemm_f64(dev, 'T', 'N', 2 * no, n_cols, 2 * npw_kp, 1.0,
                           reinterpret_cast<const double*>(o_kp), 2 * npw_kp,
                           reinterpret_cast<const double*>(d_S), 2 * npw_kp,
                           0.0, d_f_both, 2 * no);
                  const i64 no_loc = no;
                  parallel_for(dev, static_cast<i64>(n_cols) * no_loc, [=] __device__(i64 t) {
                    const i64 col = t / no_loc;
                    const i64 row = t - col * no_loc;
                    const i64 base = col * (2 * no_loc) + row;
                    d_F[t] = c64{d_f_both[base], d_f_both[base + no_loc]};
                  });
                } else {
                  gemm_batched(dev, 'C', 'N', no, nb, npw_kp, c64{1.0, 0.0},
                               o_kp, npw_kp, 0,
                               d_S, npw_kp, n_per_g,
                               c64{0.0, 0.0}, d_F, no, static_cast<i64>(no) * nb, cg);
                }

                const i64 K = static_cast<i64>(cg) * no;
                const i64 Kn = K * nb;
                parallel_for(dev, Kn, [=] __device__(i64 t) {
                  const i64 m = t / K;
                  const i64 r = t - m * K;
                  const i64 gg = r / no;
                  const i64 c = r - gg * no;
                  const c64 val = d_F[gg * (static_cast<i64>(no) * nb) + m * no + c];
                  d_A[t] = val;
                  d_B[0 * Kn + t] = val * d_w[0 * ng_act + g0 + gg];
                  d_B[1 * Kn + t] = val * d_w[1 * ng_act + g0 + gg];
                  d_B[2 * Kn + t] = val * d_w[2 * ng_act + g0 + gg];
                });

                gemm_batched(dev, 'C', 'N', n_row_k, nb, static_cast<int>(K), c64{1.0, 0.0},
                             d_A, static_cast<int>(K), 0,
                             d_B, static_cast<int>(K), Kn,
                             c64{1.0, 0.0}, v_dev + static_cast<i64>(ks) * sb, nb, static_cast<i64>(nks) * sb, 3);
              }
            }
          }
        }
      }
    } else {
      ArenaScope escope(ar);
      WaveFft& wf = wf_full;
      const i64 nf = wf.nfft();
      const auto dims = full.fft_dims();
      const int d0 = dims[0], d1 = dims[1], d2 = dims[2];
      const double pref = exx_velocity_scale / (vol * nk * static_cast<double>(nf) * static_cast<double>(nf));

      c64* orb_k = ar.alloc<c64>(static_cast<i64>(nb) * nf);
      c64* orb_kp = ar.alloc<c64>(nf);  // fallback single occupied j at k'

    for (int spin = 0; spin < nspin; ++spin) {
      const c64* psi_s = psi + static_cast<i64>(spin) * nk * sw;
      // Pre-cache all occupied real-space orbitals across k' once per spin (avoids nk x redundant FFTs!)
      int nocc_max_sp = 0;
      std::vector<std::vector<int>> occ_by_k(nk);
      for (int kp = 0; kp < nk; ++kp) {
        for (int j = 0; j < nb; ++j) {
          if (occ[(spin * nk + kp) * nb + j] / g_s > 1.0e-12) {
            occ_by_k[kp].push_back(j);
            nocc_max_sp = std::max(nocc_max_sp, j + 1);
          }
        }
      }
      if (nocc_max_sp == 0) continue;
      ArenaScope spscope(ar);
      const std::size_t occ_bytes = static_cast<std::size_t>(nk) * nocc_max_sp * nf * sizeof(c64);
      const bool cache_occ = occ_bytes < (ar.capacity() - ar.used()) / 3;
      c64* occ_cache = cache_occ ? ar.alloc<c64>(static_cast<i64>(nk) * nocc_max_sp * nf) : nullptr;
      if (cache_occ) {
        for (int kp = 0; kp < nk; ++kp) {
          exchange_orbitals<c64>(dev, wf, psi_s, nb, kp, 0, nocc_max_sp,
                                 occ_cache + static_cast<i64>(kp) * nocc_max_sp * nf);
        }
      }
      for (int k = 0; k < nk; ++k) {
        exchange_orbitals<c64>(dev, wf, psi_s, nb, k, 0, nb, orb_k);
        for (int kp = 0; kp < nk; ++kp) {
          const auto& occ_j = occ_by_k[kp];
          if (occ_j.empty()) continue;

          Vec3 qdiff;
          for (int d = 0; d < 3; ++d) qdiff[d] = full.kfrac()[k][d] - full.kfrac()[kp][d];
          const LrSphere sp = build_lr_sphere(full.lattice(), qdiff, omega, pcut_vel, nk, nf);
          const int ng = sp.ng();
          if (ng == 0) continue;

          // Filter G vectors inside pair-product support of (kp -> k) and precompute FFT indices & 3 weights
          std::vector<i64> h_fft_idx;
          std::vector<i32> h_r0;
          std::vector<i64> h_yz;
          std::vector<double> h_w[3];
          h_fft_idx.reserve(ng);
          h_r0.reserve(ng);
          h_yz.reserve(ng);
          for (int a = 0; a < 3; ++a) h_w[a].reserve(ng);
          int mx_vel = 0;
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
            mx_vel = std::max(mx_vel, std::min(r0, d0 - r0));
            h_fft_idx.push_back((static_cast<i64>(r0) * d1 + r1) * d2 + r2);
            h_r0.push_back(r0);
            h_yz.push_back(static_cast<i64>(r1) * d2 + r2);
            const double p2 = sp.p2[g];
            const double base = pref * (kFourPi / p2) * std::exp(-inv_4w2 * p2) * (2.0 / p2 + inv_2w2);
            for (int a = 0; a < 3; ++a) h_w[a].push_back(base * sp.pcart[3 * g + a]);
          }
          const int ng_act = static_cast<int>(h_fft_idx.size());
          if (ng_act == 0) continue;

          ArenaScope pscope(ar);
          const bool use_slab_vel = (2 * mx_vel + 1 < d0);
          i64* d_idx = use_slab_vel ? nullptr : ar.alloc<i64>(ng_act);
          i32* d_r0 = use_slab_vel ? ar.alloc<i32>(ng_act) : nullptr;
          i64* d_yz = use_slab_vel ? ar.alloc<i64>(ng_act) : nullptr;
          double* d_w = ar.alloc<double>(3LL * ng_act);
          if (use_slab_vel) {
            dev.upload(d_r0, h_r0.data(), ng_act * sizeof(i32));
            dev.upload(d_yz, h_yz.data(), ng_act * sizeof(i64));
          } else {
            dev.upload(d_idx, h_fft_idx.data(), ng_act * sizeof(i64));
          }
          for (int a = 0; a < 3; ++a) dev.upload(d_w + static_cast<i64>(a) * ng_act, h_w[a].data(), ng_act * sizeof(double));
          c64* R = ar.alloc<c64>(static_cast<i64>(ng_act) * nb);
          c64* WR3 = ar.alloc<c64>(3LL * ng_act * nb);
          const int ks = spin * nk + k;
          int n_row_k = 0;
          for (int b = 0; b < nb; ++b) {
            if (occ[ks * nb + b] / g_s > 1.0e-12 || (dos_weight && dos_weight[ks * nb + b] > 1.0e-15))
              n_row_k = b + 1;
          }
          if (n_row_k == 0) continue;
          const i64 mat_stride = static_cast<i64>(ng_act) * nb;
          const i64 nyz = static_cast<i64>(d1) * d2;
          const int batch_vel = wf.batch();

          for (int j : occ_j) {
            const double fj = occ[(spin * nk + kp) * nb + j] / g_s;
            const c64* u_j = cache_occ ? (occ_cache + (static_cast<i64>(kp) * nocc_max_sp + j) * nf) : orb_kp;
            if (!cache_occ) exchange_orbitals<c64>(dev, wf, psi_s, nb, kp, j, 1, orb_kp);
            for (int m0 = 0; m0 < nb; m0 += batch_vel) {
              const int cnt = std::min(batch_vel, nb - m0);
              if (use_slab_vel) {
                c64* box = wf.buffer();
                const c64* ok_m = orb_k + static_cast<i64>(m0) * nf;
                parallel_for(dev, static_cast<i64>(cnt) * nf, [=] __device__(i64 t) {
                  const i64 b_idx = t / nf;
                  const i64 r = t - b_idx * nf;
                  const i64 x = r / nyz;
                  const i64 yz = r - x * nyz;
                  box[(x * cnt + b_idx) * nyz + yz] = conj_mul(u_j[r], ok_m[t]);
                });
                wf.fft().slab<double>(box, cnt, mx_vel, false);
                parallel_for(dev, static_cast<i64>(cnt) * ng_act, [=] __device__(i64 t) {
                  const i64 g = t % ng_act;
                  const i64 b_idx = t / ng_act;
                  R[static_cast<i64>(m0 + b_idx) * ng_act + g] =
                      box[(static_cast<i64>(d_r0[g]) * cnt + b_idx) * nyz + d_yz[g]];
                });
              } else {
                exchange_products<c64>(dev, wf, u_j, orb_k + static_cast<i64>(m0) * nf, cnt, false);
                const c64* box = wf.buffer();
                parallel_for(dev, static_cast<i64>(cnt) * ng_act, [=] __device__(i64 t) {
                  const i64 g = t % ng_act;
                  const i64 b_idx = t / ng_act;
                  R[static_cast<i64>(m0 + b_idx) * ng_act + g] = box[b_idx * nf + d_idx[g]];
                });
              }
            }
            parallel_for(dev, 3LL * mat_stride, [=] __device__(i64 idx) {
              const i64 a = idx / mat_stride;
              const i64 p = idx - a * mat_stride;
              const i64 g = p % ng_act;
              WR3[idx] = R[p] * (fj * d_w[a * ng_act + g]);
            });
            gemm_batched(dev, 'C', 'N', n_row_k, nb, ng_act, c64{1.0, 0.0}, R, ng_act, 0,
                         WR3, ng_act, mat_stride, c64{1.0, 0.0},
                         v_dev + static_cast<i64>(ks) * sb, nb, static_cast<i64>(nks) * sb, 3);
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

struct GBlockSpan {
  int start = 0, end = 0;
  int n_min = 0, n_max = 0, m_min = 0, m_max = 0;
};

// Partition transition spans into arena-bounded Parseval blocks so d_B stays <= 25% of remaining arena
// (eliminates 16.7-33.4 GB OOM on large supercells like Si216). Splitting along m first keeps full b_nn
// for Tensor-Core/Ozaki saturation and preserves 1x exact minimum d_S gathers and GEMM FLOPs.
void build_bounded_gblocks(const std::vector<TransDesc>& src, i64 max_nn_nm_cap,
                           std::vector<TransDesc>& ordered_out, const std::vector<TransDesc>*& active_ptr,
                           std::vector<GBlockSpan>& gblocks, int& max_blk_nn_nm, int& max_blk_nm) {
  gblocks.clear();
  ordered_out.clear();
  max_blk_nn_nm = 1;
  max_blk_nm = 1;
  const int nt_all = static_cast<int>(src.size());
  if (nt_all == 0) {
    active_ptr = &src;
    return;
  }

  bool needs_split = false;
  {
    int p = 0;
    while (p < nt_all) {
      const TransDesc& td0 = src[p];
      int n_min = td0.n, n_max = td0.n, m_min = td0.m, m_max = td0.m;
      int qidx = p + 1;
      while (qidx < nt_all) {
        const TransDesc& td1 = src[qidx];
        if (td1.spin != td0.spin || td1.k != td0.k || td1.target != td0.target || td1.sign != td0.sign) break;
        n_min = std::min(n_min, td1.n);
        n_max = std::max(n_max, td1.n);
        m_min = std::min(m_min, td1.m);
        m_max = std::max(m_max, td1.m);
        ++qidx;
      }
      const i64 nn = static_cast<i64>(n_max - n_min + 1);
      const i64 nm = static_cast<i64>(m_max - m_min + 1);
      if (nn * nm > max_nn_nm_cap) {
        needs_split = true;
        break;
      }
      p = qidx;
    }
  }

  if (!needs_split) {
    active_ptr = &src;
    int p = 0;
    while (p < nt_all) {
      const TransDesc& td0 = src[p];
      GBlockSpan gb{p, p + 1, td0.n, td0.n, td0.m, td0.m};
      int qidx = p + 1;
      while (qidx < nt_all) {
        const TransDesc& td1 = src[qidx];
        if (td1.spin != td0.spin || td1.k != td0.k || td1.target != td0.target || td1.sign != td0.sign) break;
        gb.n_min = std::min(gb.n_min, td1.n);
        gb.n_max = std::max(gb.n_max, td1.n);
        gb.m_min = std::min(gb.m_min, td1.m);
        gb.m_max = std::max(gb.m_max, td1.m);
        ++qidx;
      }
      gb.end = qidx;
      const int nn = gb.n_max - gb.n_min + 1;
      const int nm = gb.m_max - gb.m_min + 1;
      max_blk_nn_nm = std::max(max_blk_nn_nm, nn * nm);
      max_blk_nm = std::max(max_blk_nm, nm);
      gblocks.push_back(gb);
      p = qidx;
    }
    return;
  }

  ordered_out.reserve(src.size());
  active_ptr = &ordered_out;
  int p = 0;
  while (p < nt_all) {
    const TransDesc& td0 = src[p];
    int n_min = td0.n, n_max = td0.n, m_min = td0.m, m_max = td0.m;
    int qidx = p + 1;
    while (qidx < nt_all) {
      const TransDesc& td1 = src[qidx];
      if (td1.spin != td0.spin || td1.k != td0.k || td1.target != td0.target || td1.sign != td0.sign) break;
      n_min = std::min(n_min, td1.n);
      n_max = std::max(n_max, td1.n);
      m_min = std::min(m_min, td1.m);
      m_max = std::max(m_max, td1.m);
      ++qidx;
    }
    const int nn = n_max - n_min + 1;
    const int nm = m_max - m_min + 1;
    if (static_cast<i64>(nn) * nm <= max_nn_nm_cap) {
      const int st = static_cast<int>(ordered_out.size());
      ordered_out.insert(ordered_out.end(), src.begin() + p, src.begin() + qidx);
      const int en = static_cast<int>(ordered_out.size());
      gblocks.push_back({st, en, n_min, n_max, m_min, m_max});
      max_blk_nn_nm = std::max(max_blk_nn_nm, nn * nm);
      max_blk_nm = std::max(max_blk_nm, nm);
    } else {
      const int n_step = (static_cast<i64>(nn) <= max_nn_nm_cap)
                             ? nn
                             : static_cast<int>(std::max<i64>(1, max_nn_nm_cap));
      const int m_step = static_cast<int>(std::max<i64>(1, max_nn_nm_cap / std::max(1, n_step)));
      const int n_nb = (nn + n_step - 1) / n_step;
      const int n_mb = (nm + m_step - 1) / m_step;
      std::vector<std::vector<int>> buckets(static_cast<std::size_t>(n_mb) * n_nb);
      for (int idx = p; idx < qidx; ++idx) {
        const int mb = (src[idx].m - m_min) / m_step;
        const int nb_i = (src[idx].n - n_min) / n_step;
        buckets[static_cast<std::size_t>(mb) * n_nb + nb_i].push_back(idx);
      }
      for (const auto& bkt : buckets) {
        if (bkt.empty()) continue;
        const int st = static_cast<int>(ordered_out.size());
        GBlockSpan gb{st, st, src[bkt[0]].n, src[bkt[0]].n, src[bkt[0]].m, src[bkt[0]].m};
        for (int idx : bkt) {
          const TransDesc& td = src[idx];
          gb.n_min = std::min(gb.n_min, td.n);
          gb.n_max = std::max(gb.n_max, td.n);
          gb.m_min = std::min(gb.m_min, td.m);
          gb.m_max = std::max(gb.m_max, td.m);
          ordered_out.push_back(td);
        }
        gb.end = static_cast<int>(ordered_out.size());
        const int bnn = gb.n_max - gb.n_min + 1;
        const int bnm = gb.m_max - gb.m_min + 1;
        max_blk_nn_nm = std::max(max_blk_nn_nm, bnn * bnm);
        max_blk_nm = std::max(max_blk_nm, bnm);
        gblocks.push_back(gb);
      }
    }
    p = qidx;
  }
}

template <class R>
__device__ inline void fetch_half_cm(const R* cm, const i32* d_half_lut,
                                     int lo0, int lo1, int lo2, int hi0, int hi1, int hi2, int s1, int s2,
                                     int m0, int m1, int m2, R inv_s2, R& out_r, R& out_i) {
  out_r = static_cast<R>(0);
  out_i = static_cast<R>(0);
  if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
    const i32 code = d_half_lut[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
    if (code == 1) {
      out_r = cm[0];
    } else if (code > 1) {
      const i64 idx = static_cast<i64>(code - 1);
      out_r = inv_s2 * cm[2 * idx + 0];
      out_i = inv_s2 * cm[2 * idx + 1];
    } else if (code < -1) {
      const i64 idx = static_cast<i64>(-code - 1);
      out_r = inv_s2 * cm[2 * idx + 0];
      out_i = -inv_s2 * cm[2 * idx + 1];
    }
  }
}

// Real-Gamma half-sphere Parseval gather: builds [S_re, S_im] in real half-sphere storage so ONE real
// GEMM computes sqrt(2) * {Re, Im} M_{nm}(G_h) directly from gamma_half wavefunctions (zero expand_gamma,
// 8x fewer FLOPs than complex full-sphere Parseval).
template <class R>
void rpa_real_gamma_gather_S(Device& dev, const R* pkp_r, int npw_h_pad, int nh_wfc,
                             const i32* d_h_miller, const i32* d_half_lut,
                             int lo0, int lo1, int lo2, int hi0, int hi1, int hi2, int s1, int s2,
                             const i32* mg_ptr, int cg, int b_nm, R* d_S_r) {
  const i64 n_per_g = static_cast<i64>(b_nm) * nh_wfc;
  const i64 stride_h = static_cast<i64>(2) * npw_h_pad;
  const i64 col_len = static_cast<i64>(2) * nh_wfc;
  const R inv_s2 = static_cast<R>(0.70710678118654752440);
  const R sqrt2 = static_cast<R>(1.41421356237309504880);
  parallel_for(dev, static_cast<i64>(cg) * n_per_g, [=] __device__(i64 t) {
    const i64 gg = t / n_per_g;
    const i64 rem = t - gg * n_per_g;
    const i64 col = rem / nh_wfc;
    const i64 q = rem - col * nh_wfc;
    const int g0m = d_h_miller[3 * q + 0];
    const int g1m = d_h_miller[3 * q + 1];
    const int g2m = d_h_miller[3 * q + 2];
    const int mg0 = mg_ptr[3 * gg + 0];
    const int mg1 = mg_ptr[3 * gg + 1];
    const int mg2 = mg_ptr[3 * gg + 2];
    const R* cm = pkp_r + col * stride_h;

    R pr, pi;
    fetch_half_cm(cm, d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                  g0m + mg0, g1m + mg1, g2m + mg2, inv_s2, pr, pi);
    const i64 base = (gg * static_cast<i64>(b_nm) + col) * (2 * col_len);
    R* dst_re = d_S_r + base;
    R* dst_im = d_S_r + base + col_len;
    if (q == 0) {
      dst_re[0] = sqrt2 * pr;
      dst_re[1] = static_cast<R>(0);
      dst_im[0] = sqrt2 * pi;
      dst_im[1] = static_cast<R>(0);
    } else {
      R rr, ri;
      fetch_half_cm(cm, d_half_lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                    g0m - mg0, g1m - mg1, g2m - mg2, inv_s2, rr, ri);
      dst_re[2 * q + 0] = pr + rr;
      dst_re[2 * q + 1] = pi + ri;
      dst_im[2 * q + 0] = pi - ri;
      dst_im[2 * q + 1] = rr - pr;
    }
  });
}

// Compute Tr[ln(I + B) - B] = 2 * sum_g log1p(U_gg - 1) - Tr(B) from real upper Cholesky factor U.
__global__ LDFT_HIP_BOUNDS(256) void
rpa_real_chol_trace_kernel(const double* U, const float* Q_r32, int ng, int nrows, int off, double* out_tr) {
  __shared__ double sbuf[256];
  const int tid = static_cast<int>(threadIdx.x);
  double acc = 0.0;
  for (int g = tid; g < ng; g += 256) {
    const double u = U[static_cast<i64>(g) * ng + g];
    const double qdiag = static_cast<double>(Q_r32[static_cast<i64>(g + off) * nrows + (g + off)]);
    acc += 2.0 * log1p(u - 1.0) - qdiag;
  }
  sbuf[tid] = acc;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) sbuf[tid] += sbuf[tid + stride];
    __syncthreads();
  }
  if (tid == 0) *out_tr = sbuf[0];
}

// Solve X * U = W (3 x ng real) by coalesced forward substitution and compute symmetric 3x3 L = X * X^T.
__global__ LDFT_HIP_BOUNDS(256) void
rpa_real_wing_solve_kernel(const double* U, const double* W, int ng, double* X, double* L_out) {
  __shared__ double sbuf[6][256];
  const int tid = static_cast<int>(threadIdx.x);
  for (int j = 0; j < ng; ++j) {
    const double* Ucol = U + static_cast<i64>(j) * ng;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int i = tid; i < j; i += 256) {
      const double u_ij = Ucol[i];
      s0 += X[3 * i + 0] * u_ij;
      s1 += X[3 * i + 1] * u_ij;
      s2 += X[3 * i + 2] * u_ij;
    }
    sbuf[0][tid] = s0;
    sbuf[1][tid] = s1;
    sbuf[2][tid] = s2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        sbuf[0][tid] += sbuf[0][tid + stride];
        sbuf[1][tid] += sbuf[1][tid + stride];
        sbuf[2][tid] += sbuf[2][tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      const double inv_ujj = 1.0 / Ucol[j];
      X[3 * j + 0] = (W[3 * j + 0] - sbuf[0][0]) * inv_ujj;
      X[3 * j + 1] = (W[3 * j + 1] - sbuf[1][0]) * inv_ujj;
      X[3 * j + 2] = (W[3 * j + 2] - sbuf[2][0]) * inv_ujj;
    }
    __syncthreads();
  }
  double l00 = 0.0, l01 = 0.0, l02 = 0.0, l11 = 0.0, l12 = 0.0, l22 = 0.0;
  for (int j = tid; j < ng; j += 256) {
    const double x0 = X[3 * j + 0];
    const double x1 = X[3 * j + 1];
    const double x2 = X[3 * j + 2];
    l00 += x0 * x0;
    l01 += x0 * x1;
    l02 += x0 * x2;
    l11 += x1 * x1;
    l12 += x1 * x2;
    l22 += x2 * x2;
  }
  sbuf[0][tid] = l00;
  sbuf[1][tid] = l01;
  sbuf[2][tid] = l02;
  sbuf[3][tid] = l11;
  sbuf[4][tid] = l12;
  sbuf[5][tid] = l22;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < 6; ++k) sbuf[k][tid] += sbuf[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    L_out[0] = sbuf[0][0];
    L_out[1] = sbuf[1][0];
    L_out[2] = sbuf[2][0];
    L_out[3] = sbuf[1][0];
    L_out[4] = sbuf[3][0];
    L_out[5] = sbuf[4][0];
    L_out[6] = sbuf[2][0];
    L_out[7] = sbuf[4][0];
    L_out[8] = sbuf[5][0];
  }
}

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
  if (!opt.static_only) make_freq_quadrature(opt.nomega, 0.5, omegas, w_omegas);

  // Precompute velocity matrices for q -> 0 head & wings and intraband metallic Drude term.
  // Gajdos et al., PRB 73, 045112 (2006), Eq. 20; Harl & Kresse, PRB 81, 115126 (2010), Sec. II.C:
  // pairs within kDegTol (1 mHa = 27 meV) belong to the gauge-invariant degenerate intraband manifold
  // (contributed to omega_p^2, excluded from singular 1/delta interband optical head v_nm / delta).
  constexpr double kDegTol = 1.0e-3;
  if (opt.include_head_wings && s.gamma_real) s.ensure_full();
  const double pcut = opt.pcut_sigma * opt.omega;
  std::vector<c64> vel;
  double omega_p2[3][3] = {{0.0}};
  if (opt.include_head_wings) {
    if (opt.precomputed_vel && !opt.precomputed_vel->empty()) {
      vel = *opt.precomputed_vel;
    } else {
      vel = compute_velocity_matrices(s, psi, occ, dos_weight, vtau, opt.vtau_on_wave_grid, opt.omega, pcut,
                                      opt.include_exx_velocity, opt.exx_velocity_scale);
      if (opt.save_vel) *opt.save_vel = vel;
    }
    if (dos_weight) {
      const double dpref = kFourPi / (vol * nk);
      const i64 sb = static_cast<i64>(nb) * nb;
      const int nks = nspin * nk;
      for (int spin = 0; spin < nspin; ++spin) {
        for (int k = 0; k < nk; ++k) {
          const int ks = spin * nk + k;
          for (int n = opt.ncore; n < nb; ++n) {
            const double dwn = dos_weight[ks * nb + n];
            const double en = energies[ks * nb + n];
            for (int m = opt.ncore; m < nb; ++m) {
              const double dwm = dos_weight[ks * nb + m];
              const double dw = 0.5 * (dwn + dwm);
              if (dw <= 1.0e-15) continue;
              if (m != n && std::abs(energies[ks * nb + m] - en) >= kDegTol) continue;
              c64 v[3];
              for (int a = 0; a < 3; ++a)
                v[a] = vel[(static_cast<i64>(a) * nks + ks) * sb + static_cast<i64>(m) * nb + n];
              for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) omega_p2[a][b] += dpref * dw * (v[a].re * v[b].re + v[a].im * v[b].im);
            }
          }
        }
      }
    }
  }

  PeriodicRpaResult res{};
  res.nq = nk;
  res.nomega = opt.nomega;
  for (int a = 0; a < 3; ++a) res.omega_p_sq[a] = omega_p2[a][a];

  // Exact complete-basis (occupied-only, zero virtual-band truncation!) gauge-invariant Marzari-Vanderbilt / Resta
  // quantum metric tensor Omega_{ab} per unit cell (Marzari & Vanderbilt, PRB 56, 12847 (1997); Resta, PRL 80, 1800
  // (1998); Silvestrelli, PRB 59, 9703 (1999)), using the 6 shortest Born-von Karman supercell reciprocal steps
  // M_{ij}^{(k,b)} = <u_{i,k} | e^{-i G_fold . r} | u_{j,k+b}>:
  //   - Integer insulators: exact Resta cumulant -ln|det M|^2 (exact to all orders in b, including Gamma-only boxes).
  //   - Smeared / metallic systems: exact gauge-invariant 1-RDM projector spread (1/2) Tr[(P_k - P_{k+b})^2]
  //     = (1/2) sum_i (f_{i,k}^2 + f_{i,k+b}^2) - sum_{i,j} f_{i,k} f_{j,k+b} |M_{ij}|^2, continuous across
  //     metal-insulator transitions (eliminates spurious O(1/V_super) jumps between insulating and metallic phases!).
  const double wp2_tr_init = omega_p2[0][0] + omega_p2[1][1] + omega_p2[2][2];
  const bool is_metal = (dos_weight != nullptr) && (wp2_tr_init >= 1.0e-4);
  if (opt.include_head_wings && !opt.static_only) {
    bool integer_insulator = !is_metal;
    std::array<int, 2> nocc_sp{0, 0};
    std::array<int, 2> nact_sp{0, 0};
    for (int spin = 0; spin < nspin; ++spin) {
      int no_ref = -1;
      int nact = 0;
      for (int k = 0; k < nk; ++k) {
        const int ks = spin * nk + k;
        int cnt = 0;
        for (int b = 0; b < nb; ++b) {
          const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
          if (f > 1.0e-8) nact = std::max(nact, b + 1);
          if (std::abs(f - std::round(f)) > 1.0e-3) integer_insulator = false;
          if (f > 0.5) {
            if (b != cnt) integer_insulator = false;  // requires occupied bands packed first
            ++cnt;
          }
        }
        if (no_ref < 0) no_ref = cnt;
        else if (cnt != no_ref) integer_insulator = false;
      }
      nocc_sp[spin] = std::max(0, no_ref);
      nact_sp[spin] = nact;
    }
    const std::array<int, 2> nqm_sp = integer_insulator ? nocc_sp : nact_sp;
    if (nqm_sp[0] > 0 || (nspin == 2 && nqm_sp[1] > 0)) {
      Arena& ar_qm = dev.arena();
      ArenaScope qm_scope(ar_qm);
      const c64* psi_full = s.gamma_real ? s.expand_gamma(psi, nb) : psi;
      const int npw = full.npw_pad();
      const i64 sw_f = static_cast<i64>(nb) * npw;

      // Precompute flat Miller-to-g lookup box per k-point (zero aliasing, O(npw) total).
      std::vector<ExchangeBounds> kbounds(nk);
      std::vector<std::array<int, 3>> kspan(nk);
      std::vector<std::vector<int>> kbox(nk);
      for (int k = 0; k < nk; ++k) {
        const GSphere& spk = full.sphere(k);
        kbounds[k] = exchange_support(spk);
        for (int c = 0; c < 3; ++c) kspan[k][c] = kbounds[k].hi[c] - kbounds[k].lo[c] + 1;
        kbox[k].assign(static_cast<std::size_t>(kspan[k][0]) * kspan[k][1] * kspan[k][2], -1);
        for (int g = 0; g < spk.n(); ++g) {
          const int i0 = spk.miller[3 * g] - kbounds[k].lo[0];
          const int i1 = spk.miller[3 * g + 1] - kbounds[k].lo[1];
          const int i2 = spk.miller[3 * g + 2] - kbounds[k].lo[2];
          kbox[k][(static_cast<std::size_t>(i0) * kspan[k][1] + i1) * kspan[k][2] + i2] = g;
        }
      }

      // 6 shortest Born-von Karman supercell reciprocal step vectors
      const Mat3& Bmat = full.lattice().b();
      Vec3 qvec[3];
      for (int i = 0; i < 3; ++i)
        qvec[i] = {{Bmat.m[i][0] / mesh[i], Bmat.m[i][1] / mesh[i], Bmat.m[i][2] / mesh[i]}};
      const int sgn_pair[3] = {
          dot(qvec[0], qvec[1]) > 0.0 ? -1 : 1,
          dot(qvec[0], qvec[2]) > 0.0 ? -1 : 1,
          dot(qvec[1], qvec[2]) > 0.0 ? -1 : 1,
      };
      const Index steps[6] = {
          {1, 0, 0},
          {0, 1, 0},
          {0, 0, 1},
          {1, sgn_pair[0], 0},
          {1, 0, sgn_pair[1]},
          {0, 1, sgn_pair[2]},
      };

      const int no_max = std::max(nqm_sp[0], nqm_sp[1]);
      i32* d_map = ar_qm.alloc<i32>(static_cast<i64>(nk) * npw);
      i32* d_kp = ar_qm.alloc<i32>(nk);
      c64* shifted = ar_qm.alloc<c64>(static_cast<i64>(nk) * no_max * npw);
      c64* M_ov = ar_qm.alloc<c64>(static_cast<i64>(nk) * no_max * no_max);
      c64* G_ov = integer_insulator ? ar_qm.alloc<c64>(static_cast<i64>(nk) * no_max * no_max) : nullptr;
      double* d_lam = integer_insulator ? ar_qm.alloc<double>(static_cast<i64>(nk) * no_max) : nullptr;
      std::vector<i32> h_map(static_cast<std::size_t>(nk) * npw);
      std::vector<i32> h_kp(nk);
      std::vector<double> h_lam(integer_insulator ? static_cast<std::size_t>(nk) * no_max : 0);
      std::vector<c64> h_M(integer_insulator ? 0 : static_cast<std::size_t>(nk) * no_max * no_max);

      double y_step[6] = {};
      for (int d = 0; d < 6; ++d) {
        std::fill(h_map.begin(), h_map.end(), -1);
        for (int k = 0; k < nk; ++k) {
          Index pkp{};
          for (int c = 0; c < 3; ++c) pkp[c] = ((pos[k][c] + steps[d][c]) % mesh[c] + mesh[c]) % mesh[c];
          const int kp = slot[(pkp[0] * mesh[1] + pkp[1]) * mesh[2] + pkp[2]];
          h_kp[k] = kp;
          int fold[3];
          for (int c = 0; c < 3; ++c) {
            fold[c] = static_cast<int>(std::llround(
                full.kfrac()[k][c] + static_cast<double>(steps[d][c]) / mesh[c] - full.kfrac()[kp][c]));
          }
          const GSphere& spk = full.sphere(k);
          const auto& kb = kbounds[kp];
          const auto& ks = kspan[kp];
          const auto& bx = kbox[kp];
          for (int g = 0; g < spk.n(); ++g) {
            const int m0 = spk.miller[3 * g] + fold[0];
            const int m1 = spk.miller[3 * g + 1] + fold[1];
            const int m2 = spk.miller[3 * g + 2] + fold[2];
            if (m0 >= kb.lo[0] && m0 <= kb.hi[0] && m1 >= kb.lo[1] && m1 <= kb.hi[1] &&
                m2 >= kb.lo[2] && m2 <= kb.hi[2]) {
              h_map[static_cast<std::size_t>(k) * npw + g] =
                  bx[(static_cast<std::size_t>(m0 - kb.lo[0]) * ks[1] + (m1 - kb.lo[1])) * ks[2] + (m2 - kb.lo[2])];
            }
          }
        }
        dev.upload(d_map, h_map.data(), h_map.size() * sizeof(i32));
        dev.upload(d_kp, h_kp.data(), h_kp.size() * sizeof(i32));

        for (int spin = 0; spin < nspin; ++spin) {
          const int no = nqm_sp[spin];
          if (no <= 0) continue;
          const c64* psi_sp = psi_full + static_cast<i64>(spin) * nk * sw_f;
          const i64 sg = static_cast<i64>(no) * no;
          parallel_for(dev, static_cast<i64>(nk) * no * npw, [=] __device__(i64 t) {
            const i64 g = t % npw;
            const i64 kb = t / npw;
            const int j = static_cast<int>(kb % no);
            const int k = static_cast<int>(kb / no);
            const int g_kp = d_map[static_cast<i64>(k) * npw + g];
            const int kp = d_kp[k];
            shifted[t] = (g_kp >= 0) ? psi_sp[(static_cast<i64>(kp) * nb + j) * npw + g_kp] : c64{0.0, 0.0};
          });
          gemm_batched(dev, 'C', 'N', no, no, npw, c64{1.0, 0.0}, psi_sp, npw, sw_f,
                       shifted, npw, static_cast<i64>(no) * npw, c64{0.0, 0.0}, M_ov, no, sg, nk);
          if (integer_insulator) {
            gemm_batched(dev, 'C', 'N', no, no, no, c64{1.0, 0.0}, M_ov, no, sg,
                         M_ov, no, sg, c64{0.0, 0.0}, G_ov, no, sg, nk);
            if (no == 1) {
              parallel_for(dev, nk, [=] __device__(i64 k) { d_lam[k] = G_ov[k].re; });
            } else {
              parallel_for(dev, static_cast<i64>(nk) * sg, [=] __device__(i64 i) {
                const i64 k = i / sg, loc = i - k * sg;
                const i64 r = loc % no, c = loc / no;
                if (r <= c) {
                  const i64 j = k * sg + r * no + c;
                  const c64 a = (G_ov[i] + conj(G_ov[j])) * 0.5;
                  G_ov[i] = (r == c) ? c64{a.re, 0.0} : a;
                  G_ov[j] = (r == c) ? c64{a.re, 0.0} : conj(a);
                }
              });
              heev_batched(dev, G_ov, no, d_lam, nk, false);
            }
            dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(nk) * no * sizeof(double));
            for (int i = 0; i < nk * no; ++i) {
              const double lam = std::clamp(h_lam[i], 1.0e-8, 1.0);
              y_step[d] += (g_s / static_cast<double>(nk)) * (-std::log(lam));
            }
          } else {
            dev.download(h_M.data(), M_ov, static_cast<std::size_t>(nk) * sg * sizeof(c64));
            double sum_d = 0.0;
            for (int k = 0; k < nk; ++k) {
              const int kp = h_kp[k];
              const double* fk = occ + static_cast<std::size_t>(spin * nk + k) * nb;
              const double* fkp = occ + static_cast<std::size_t>(spin * nk + kp) * nb;
              const c64* Mk = h_M.data() + static_cast<std::size_t>(k) * sg;
              double f2 = 0.0;
              for (int i = 0; i < no; ++i) {
                const double fi = std::clamp(fk[i] / g_s, 0.0, 1.0);
                const double fip = std::clamp(fkp[i] / g_s, 0.0, 1.0);
                f2 += 0.5 * (fi * fi + fip * fip);
              }
              double ov2 = 0.0;
              for (int j = 0; j < no; ++j) {
                const double fj = std::clamp(fkp[j] / g_s, 0.0, 1.0);
                if (fj <= 1.0e-12) continue;
                for (int i = 0; i < no; ++i) {
                  const double fi = std::clamp(fk[i] / g_s, 0.0, 1.0);
                  if (fi <= 1.0e-12) continue;
                  const c64 m = Mk[static_cast<std::size_t>(j) * no + i];
                  ov2 += fi * fj * (m.re * m.re + m.im * m.im);
                }
              }
              sum_d += std::max(0.0, f2 - ov2);
            }
            y_step[d] += (g_s / static_cast<double>(nk)) * sum_d;
          }
        }
      }

      // Reconstruct exact symmetric 3x3 supercell-lattice metric Ot_{ij} = q_i^T Omega q_j
      // and map to Cartesian: Omega_{ab} = (1 / (2*pi)^2) sum_{i,j} A_sup[i][a] Ot[i][j] A_sup[j][b].
      double Ot[3][3] = {};
      Ot[0][0] = y_step[0];
      Ot[1][1] = y_step[1];
      Ot[2][2] = y_step[2];
      Ot[0][1] = Ot[1][0] = 0.5 * sgn_pair[0] * (y_step[3] - y_step[0] - y_step[1]);
      Ot[0][2] = Ot[2][0] = 0.5 * sgn_pair[1] * (y_step[4] - y_step[0] - y_step[2]);
      Ot[1][2] = Ot[2][1] = 0.5 * sgn_pair[2] * (y_step[5] - y_step[1] - y_step[2]);
      const Mat3& Amat = full.lattice().a();
      const double inv_4pi2 = 1.0 / (kTwoPi * kTwoPi);
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          double acc = 0.0;
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) acc += (mesh[i] * Amat.m[i][a]) * Ot[i][j] * (mesh[j] * Amat.m[j][b]);
          res.qmetric[a][b] = inv_4pi2 * acc;
        }
    }
  }

  // Cache real-space orbitals across all q if arena allows; otherwise transform per (spin, k) on demand.
  // When G-space Parseval RPA body is enabled (default), skip real-space orbital FFT caching completely
  // and build M_tile directly via plane-wave gather + batched GEMMs (zero 3D FFTs!).
  Arena& ar = dev.arena();
  ArenaScope top_scope(ar);
  const TcMode tc_mode = default_corr_tc_mode(dev);
  const char* gr_env = std::getenv("LOUPDFT_TENXC_GSPACE_RPA");
  const bool use_gspace_rpa = (!real_gamma || s.basis_g != nullptr || s.d_gamma_pos != nullptr) &&
                              !(gr_env && gr_env[0] == '0' && gr_env[1] == '\0');
  const int npw_full = full.npw_pad();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;

  // Check eligibility for exact real-Gamma half-sphere real-GEMM path:
  //   At real Gamma (nk == 1, s.gamma_real), u_n(r) are real => M(-G) = conj(M(G)) and
  //   v_{nm} = <u_n|v|u_m> is purely imaginary (H = i * tilde_H). Applying the exact unitary
  //   tilde_U = diag(-i I_3, U_body) maps head (tilde_H = Im(H)) and body (sqrt(2)*Re, sqrt(2)*Im)
  //   to pure real matrices -> 8x fewer Parseval FLOPs, 4x fewer Q GEMM FLOPs, 2x less VRAM,
  //   and zero expand_gamma allocation!
  bool use_real_gamma_rpa = real_gamma && (nk == 1) && (s.basis_g != nullptr);
  if (use_real_gamma_rpa && opt.include_head_wings && !vel.empty()) {
    const i64 sb = static_cast<i64>(nb) * nb;
    double max_re = 0.0, max_im = 0.0;
    for (int spin = 0; spin < nspin; ++spin) {
      for (int n = opt.ncore; n < nb; ++n) {
        for (int m = opt.ncore; m < nb; ++m) {
          if (std::abs(energies[spin * nb + m] - energies[spin * nb + n]) < kDegTol) continue;
          for (int a = 0; a < 3; ++a) {
            const c64 v = vel[(static_cast<i64>(a) * nspin + spin) * sb + static_cast<i64>(m) * nb + n];
            max_re = std::max(max_re, std::abs(v.re));
            max_im = std::max(max_im, std::abs(v.im));
          }
        }
      }
    }
    if (max_re > 1.0e-7 * (1.0 + max_im)) use_real_gamma_rpa = false;
  }

  // Real-Gamma half-sphere wavefunction LUT & FP32 cast (zero expand_gamma!)
  const double* psi_h_f64 = nullptr;
  float* psi_h_f32 = nullptr;
  int nh_wfc = 0, npw_h_pad = 0;
  int h_lo0 = 0, h_lo1 = 0, h_lo2 = 0, h_hi0 = 0, h_hi1 = 0, h_hi2 = 0, h_s1 = 1, h_s2 = 1;
  i32* d_h_miller = nullptr;
  i32* d_half_lut = nullptr;
  if (use_gspace_rpa && use_real_gamma_rpa) {
    const PwBasis& gbasis = *s.basis_g;
    const GSphere& hs = gbasis.sphere(0);
    nh_wfc = hs.n();
    npw_h_pad = gbasis.npw_pad();
    psi_h_f64 = reinterpret_cast<const double*>(psi);
    if (!opt.static_only) {
      const i64 total_reals = static_cast<i64>(nspin) * nb * 2 * npw_h_pad;
      psi_h_f32 = ar.alloc<float>(total_reals);
      parallel_for(dev, total_reals, [=] __device__(i64 i) { psi_h_f32[i] = static_cast<float>(psi_h_f64[i]); });
    }
    int hmax[3] = {0, 0, 0};
    for (int q = 0; q < nh_wfc; ++q) {
      for (int c = 0; c < 3; ++c) hmax[c] = std::max(hmax[c], std::abs(hs.miller[3 * q + c]));
    }
    h_lo0 = -hmax[0]; h_hi0 = hmax[0];
    h_lo1 = -hmax[1]; h_hi1 = hmax[1];
    h_lo2 = -hmax[2]; h_hi2 = hmax[2];
    const int s0 = h_hi0 - h_lo0 + 1;
    h_s1 = h_hi1 - h_lo1 + 1;
    h_s2 = h_hi2 - h_lo2 + 1;
    std::vector<i32> h_lut(static_cast<std::size_t>(s0) * h_s1 * h_s2, 0);
    auto put_lut = [&](int m0, int m1, int m2, i32 code) {
      h_lut[(static_cast<std::size_t>(m0 - h_lo0) * h_s1 + (m1 - h_lo1)) * h_s2 + (m2 - h_lo2)] = code;
    };
    put_lut(0, 0, 0, 1);
    for (int q = 1; q < nh_wfc; ++q) {
      const int m0 = hs.miller[3 * q + 0], m1 = hs.miller[3 * q + 1], m2 = hs.miller[3 * q + 2];
      put_lut(m0, m1, m2, static_cast<i32>(q + 1));
      put_lut(-m0, -m1, -m2, -static_cast<i32>(q + 1));
    }
    d_h_miller = ar.alloc<i32>(static_cast<i64>(nh_wfc) * 3);
    d_half_lut = ar.alloc<i32>(static_cast<i64>(h_lut.size()));
    dev.upload(d_h_miller, hs.miller.data(), static_cast<std::size_t>(nh_wfc) * 3 * sizeof(i32));
    dev.upload(d_half_lut, h_lut.data(), h_lut.size() * sizeof(i32));
  }

  // Host k-point Miller LUT (shared by complex G-space Parseval AND crystal IBZ subspace-density guard)
  const char* rpa_ibz_env = std::getenv("LOUPDFT_TENXC_RPA_IBZ");
  const bool allow_rpa_ibz = opt.use_ibz && (nk > 1) && !opt.static_only &&
                             !(rpa_ibz_env && rpa_ibz_env[0] == '0' && rpa_ibz_env[1] == '\0');
  const bool need_full_lut = (use_gspace_rpa && !use_real_gamma_rpa) || allow_rpa_ibz;

  const c64* psi_gfull = nullptr;
  c32* psi_gf32 = nullptr;
  std::vector<i32> h_rpa_lut_meta;
  std::vector<i64> h_rpa_lut_off;
  std::vector<i32> h_rpa_lut_flat;
  std::vector<i32> h_p0_k(nk, -1);
  i32* d_rpa_k_miller = nullptr;
  i32* d_rpa_lut_flat = nullptr;
  if (need_full_lut) {
    std::vector<i32> h_k_miller(static_cast<std::size_t>(nk) * npw_full * 3, 0);
    h_rpa_lut_meta.assign(static_cast<std::size_t>(nk) * 8, 0);
    h_rpa_lut_off.assign(nk, 0);
    for (int k = 0; k < nk; ++k) {
      const auto& spk = full.sphere(k);
      const int lo0 = bounds[k].lo[0], lo1 = bounds[k].lo[1], lo2 = bounds[k].lo[2];
      const int hi0 = bounds[k].hi[0], hi1 = bounds[k].hi[1], hi2 = bounds[k].hi[2];
      const int s0 = hi0 - lo0 + 1, s1 = hi1 - lo1 + 1, s2 = hi2 - lo2 + 1;
      const i64 off = static_cast<i64>(h_rpa_lut_flat.size());
      h_rpa_lut_off[k] = off;
      h_rpa_lut_meta[8 * k + 0] = lo0; h_rpa_lut_meta[8 * k + 1] = lo1; h_rpa_lut_meta[8 * k + 2] = lo2;
      h_rpa_lut_meta[8 * k + 3] = hi0; h_rpa_lut_meta[8 * k + 4] = hi1; h_rpa_lut_meta[8 * k + 5] = hi2;
      h_rpa_lut_meta[8 * k + 6] = s1;  h_rpa_lut_meta[8 * k + 7] = s2;
      h_rpa_lut_flat.resize(static_cast<std::size_t>(off) + static_cast<std::size_t>(s0) * s1 * s2, -1);
      for (int p = 0; p < spk.n(); ++p) {
        const int m0 = spk.miller[3 * p + 0], m1 = spk.miller[3 * p + 1], m2 = spk.miller[3 * p + 2];
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 0] = m0;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 1] = m1;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 2] = m2;
        if (m0 == 0 && m1 == 0 && m2 == 0) h_p0_k[k] = p;
        h_rpa_lut_flat[static_cast<std::size_t>(off) + (static_cast<std::size_t>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)] = p;
      }
    }
    if (use_gspace_rpa && !use_real_gamma_rpa) {
      psi_gfull = real_gamma ? s.expand_gamma(psi, nb) : psi;
      const i64 total_pw = static_cast<i64>(nspin) * nk * sw_full;
      psi_gf32 = ar.alloc<c32>(total_pw);
      parallel_for(dev, total_pw, [=] __device__(i64 i) {
        psi_gf32[i] = c32{static_cast<float>(psi_gfull[i].re), static_cast<float>(psi_gfull[i].im)};
      });
      d_rpa_k_miller = ar.alloc<i32>(static_cast<i64>(h_k_miller.size()));
      d_rpa_lut_flat = ar.alloc<i32>(static_cast<i64>(h_rpa_lut_flat.size()));
      dev.upload(d_rpa_k_miller, h_k_miller.data(), h_k_miller.size() * sizeof(i32));
      dev.upload(d_rpa_lut_flat, h_rpa_lut_flat.data(), h_rpa_lut_flat.size() * sizeof(i32));
    }
  }

  // Eigenvalue + gauge-invariant G-space subspace-density guarded crystal IBZ q-folding:
  //   Verifies k-mesh closure, q-mesh closure, eigenvalue/occupation/DOS invariance, AND
  //   unitary-invariant G-space projector invariance P_B(G, G) and P_occ(0, G) (with exact
  //   space-group translation phase e^{-i 2pi G' . t}) so sliced degenerate multiplets at nb-1
  //   or broken AFM spin symmetries safely drop non-invariant ops while closed-shell crystals
  //   achieve full point-group IBZ speedup (Harl & Kresse, PRB 81, 115126 (2010), Sec. II.A).
  std::vector<std::array<std::array<int, 3>, 3>> valid_ops;
  valid_ops.push_back({{{{1, 0, 0}}, {{0, 1, 0}}, {{0, 0, 1}}}});
  if (allow_rpa_ibz) {
    const int nks = nspin * nk;
    const i64 total_ks_pw = static_cast<i64>(nks) * npw_full;
    std::vector<double> h_d_all(static_cast<std::size_t>(total_ks_pw), 0.0);
    std::vector<double> h_d_occ(static_cast<std::size_t>(total_ks_pw), 0.0);
    std::vector<c64> h_p_anc(static_cast<std::size_t>(total_ks_pw), c64{0.0, 0.0});
    {
      ArenaScope ibz_sc(ar);
      std::vector<double> h_occ_norm(static_cast<std::size_t>(nks) * nb, 0.0);
      for (int i = 0; i < nks * nb; ++i) h_occ_norm[i] = std::clamp(occ[i] / g_s, 0.0, 1.0);
      double* d_occ_norm = ar.alloc<double>(static_cast<i64>(nks) * nb);
      i32* d_p0_k = ar.alloc<i32>(nk);
      double* d_all_gpu = ar.alloc<double>(total_ks_pw);
      double* d_occ_gpu = ar.alloc<double>(total_ks_pw);
      c64* d_anc_gpu = ar.alloc<c64>(total_ks_pw);
      dev.upload(d_occ_norm, h_occ_norm.data(), h_occ_norm.size() * sizeof(double));
      dev.upload(d_p0_k, h_p0_k.data(), static_cast<std::size_t>(nk) * sizeof(i32));
      const int ncore_loc = opt.ncore;
      parallel_for(dev, total_ks_pw, [=] __device__(i64 idx) {
        const i64 p = idx % npw_full;
        const i64 ks = idx / npw_full;
        const int k = static_cast<int>(ks % nk);
        const i32 p0 = d_p0_k[k];
        const c64* psi_ks = psi + ks * sw_full;
        const double* occ_ks = d_occ_norm + ks * nb;
        double sa = 0.0, so = 0.0;
        c64 sanc{0.0, 0.0};
        for (int n = ncore_loc; n < nb; ++n) {
          const c64 c = psi_ks[static_cast<i64>(n) * npw_full + p];
          const double n2 = c.re * c.re + c.im * c.im;
          const double f = occ_ks[n];
          sa += n2;
          so += f * n2;
          if (p0 >= 0 && f > 1.0e-12) {
            const c64 c0 = psi_ks[static_cast<i64>(n) * npw_full + p0];
            const c64 prod = conj_mul(c0, c);
            sanc.re += f * prod.re;
            sanc.im += f * prod.im;
          }
        }
        d_all_gpu[idx] = sa;
        d_occ_gpu[idx] = so;
        d_anc_gpu[idx] = sanc;
      });
      dev.download(h_d_all.data(), d_all_gpu, h_d_all.size() * sizeof(double));
      dev.download(h_d_occ.data(), d_occ_gpu, h_d_occ.size() * sizeof(double));
      dev.download(h_p_anc.data(), d_anc_gpu, h_p_anc.size() * sizeof(c64));
    }

    const Symmetry sym = s.invariant_operations();
    for (int op = 0; op < sym.nops(); ++op) {
      const auto R = sym.recip(op);
      if (R[0][0] == 1 && R[0][1] == 0 && R[0][2] == 0 &&
          R[1][0] == 0 && R[1][1] == 1 && R[1][2] == 0 &&
          R[2][0] == 0 && R[2][1] == 0 && R[2][2] == 1)
        continue;
      const double* tr = sym.op(op).t;
      bool op_ok = true;
      // Verify q-grid closure under R
      for (int qi = 0; qi < nk && op_ok; ++qi) {
        for (int a = 0; a < 3; ++a) {
          double val = 0.0;
          for (int b = 0; b < 3; ++b)
            val += static_cast<double>(R[a][b]) * (static_cast<double>(pos[qi][b]) / mesh[b]);
          const double scaled = val * mesh[a];
          if (std::abs(scaled - std::round(scaled)) > 1.0e-5) {
            op_ok = false;
            break;
          }
        }
      }
      // Verify k-mesh closure, eigenvalue/occ/dos invariance, and G-space subspace invariance
      for (int k = 0; k < nk && op_ok; ++k) {
        Vec3 rk{{0.0, 0.0, 0.0}};
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) rk[a] += static_cast<double>(R[a][b]) * points[k][b];
        int found = -1;
        int g_wrap[3] = {0, 0, 0};
        for (int j = 0; j < nk; ++j) {
          bool match = true;
          int gw[3] = {0, 0, 0};
          for (int a = 0; a < 3; ++a) {
            const double diff = rk[a] - points[j][a];
            const double rd = std::round(diff);
            if (std::abs(diff - rd) > 1.0e-6) {
              match = false;
              break;
            }
            gw[a] = static_cast<int>(std::llround(rd));
          }
          if (match) {
            found = j;
            g_wrap[0] = gw[0]; g_wrap[1] = gw[1]; g_wrap[2] = gw[2];
            break;
          }
        }
        if (found < 0) {
          op_ok = false;
          break;
        }
        for (int sp = 0; sp < nspin && op_ok; ++sp) {
          const int ks1 = sp * nk + k;
          const int ks2 = sp * nk + found;
          for (int n = opt.ncore; n < nb; ++n) {
            if (std::abs(energies[ks1 * nb + n] - energies[ks2 * nb + n]) > 1.0e-5 ||
                std::abs(occ[ks1 * nb + n] - occ[ks2 * nb + n]) > 1.0e-5) {
              op_ok = false;
              break;
            }
            if (dos_weight && std::abs(dos_weight[ks1 * nb + n] - dos_weight[ks2 * nb + n]) > 1.0e-5) {
              op_ok = false;
              break;
            }
          }
        }
        if (!op_ok) break;

        const auto& spk = full.sphere(k);
        const int n_chk = std::min(spk.n(), 64);
        const int lo0 = h_rpa_lut_meta[8 * found + 0], lo1 = h_rpa_lut_meta[8 * found + 1], lo2 = h_rpa_lut_meta[8 * found + 2];
        const int hi0 = h_rpa_lut_meta[8 * found + 3], hi1 = h_rpa_lut_meta[8 * found + 4], hi2 = h_rpa_lut_meta[8 * found + 5];
        const int s1 = h_rpa_lut_meta[8 * found + 6], s2 = h_rpa_lut_meta[8 * found + 7];
        const i64 off_f = h_rpa_lut_off[found];
        const bool zero_wrap = (g_wrap[0] == 0 && g_wrap[1] == 0 && g_wrap[2] == 0);
        const bool chk_anc = zero_wrap && (h_p0_k[k] >= 0) && (h_p0_k[found] >= 0);

        for (int p = 0; p < n_chk && op_ok; ++p) {
          const int m0 = spk.miller[3 * p + 0], m1 = spk.miller[3 * p + 1], m2 = spk.miller[3 * p + 2];
          const int gp0 = R[0][0] * m0 + R[0][1] * m1 + R[0][2] * m2 + g_wrap[0];
          const int gp1 = R[1][0] * m0 + R[1][1] * m1 + R[1][2] * m2 + g_wrap[1];
          const int gp2 = R[2][0] * m0 + R[2][1] * m1 + R[2][2] * m2 + g_wrap[2];
          if (gp0 < lo0 || gp0 > hi0 || gp1 < lo1 || gp1 > hi1 || gp2 < lo2 || gp2 > hi2) {
            op_ok = false;
            break;
          }
          const i32 p_img = h_rpa_lut_flat[static_cast<std::size_t>(off_f) +
                                           (static_cast<std::size_t>(gp0 - lo0) * s1 + (gp1 - lo1)) * s2 + (gp2 - lo2)];
          if (p_img < 0) {
            op_ok = false;
            break;
          }
          const double theta = chk_anc ? (-kTwoPi * (gp0 * tr[0] + gp1 * tr[1] + gp2 * tr[2])) : 0.0;
          const double cth = chk_anc ? std::cos(theta) : 1.0;
          const double sth = chk_anc ? std::sin(theta) : 0.0;
          for (int sp = 0; sp < nspin; ++sp) {
            const std::size_t i1 = static_cast<std::size_t>(sp * nk + k) * npw_full + p;
            const std::size_t i2 = static_cast<std::size_t>(sp * nk + found) * npw_full + p_img;
            if (std::abs(h_d_all[i1] - h_d_all[i2]) > 1.0e-4 * (1.0 + h_d_all[i1]) ||
                std::abs(h_d_occ[i1] - h_d_occ[i2]) > 1.0e-4 * (1.0 + h_d_occ[i1])) {
              op_ok = false;
              break;
            }
            if (chk_anc) {
              const c64 a1 = h_p_anc[i1], a2 = h_p_anc[i2];
              const double exp_re = cth * a1.re - sth * a1.im;
              const double exp_im = cth * a1.im + sth * a1.re;
              const double sc = 1.0 + h_d_occ[static_cast<std::size_t>(sp * nk + k) * npw_full + h_p0_k[k]] + h_d_occ[i1];
              if (std::hypot(a2.re - exp_re, a2.im - exp_im) > 1.0e-4 * sc) {
                op_ok = false;
                break;
              }
            }
          }
        }
      }
      if (op_ok) valid_ops.push_back(R);
    }
  }
  res.used_ibz = (valid_ops.size() > 1);

  // Build exact q-point equivalence classes under valid_ops x {+1, -1} via BFS (q = 0 is always weight 1/nk).
  struct QOrbit {
    Index step;
    double weight;
  };
  std::vector<QOrbit> q_orbits;
  {
    std::vector<bool> visited(nk, false);
    for (int qi = 0; qi < nk; ++qi) {
      const Index st0 = pos[qi];
      const int id0 = shifted_idx({}, st0, 1, mesh);
      if (visited[id0]) continue;
      visited[id0] = true;
      std::vector<Index> queue;
      queue.push_back(st0);
      for (std::size_t head = 0; head < queue.size(); ++head) {
        const Index cur = queue[head];
        for (const auto& R : valid_ops) {
          for (int sgn : {1, -1}) {
            Index nxt{};
            bool on_grid = true;
            for (int a = 0; a < 3; ++a) {
              double val = 0.0;
              for (int b = 0; b < 3; ++b)
                val += static_cast<double>(sgn * R[a][b]) * (static_cast<double>(cur[b]) / mesh[b]);
              const double scaled = val * mesh[a];
              const long long iv = std::llround(scaled);
              if (std::abs(scaled - static_cast<double>(iv)) > 1.0e-5) {
                on_grid = false;
                break;
              }
              nxt[a] = static_cast<int>((iv % mesh[a] + mesh[a]) % mesh[a]);
            }
            if (!on_grid) continue;
            const int idn = shifted_idx({}, nxt, 1, mesh);
            if (!visited[idn]) {
              visited[idn] = true;
              queue.push_back(nxt);
            }
          }
        }
      }
      q_orbits.push_back({st0, static_cast<double>(queue.size()) / static_cast<double>(nk)});
    }
  }
  res.nq = opt.static_only ? 1 : static_cast<int>(q_orbits.size());

  const std::size_t orb_elem_bytes = real_gamma ? sizeof(double) : sizeof(c64);
  const i64 active_bands = nb - opt.ncore;
  const i64 total_orb = static_cast<i64>(nspin) * nk * active_bands;
  const std::size_t all_orb_bytes = static_cast<std::size_t>(total_orb) * nf * orb_elem_bytes;
  const bool cache_all_orbs = (!use_gspace_rpa) && (all_orb_bytes < (ar.capacity() - ar.used()) / 4);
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

  for (const auto& qorb : q_orbits) {
    const Index step = qorb.step;
    const double q_weight = qorb.weight;
    const bool is_gamma_q = (step[0] == 0 && step[1] == 0 && step[2] == 0);
    if (opt.static_only && !is_gamma_q) continue;
    // When 2*q = 0 (mod G) (always at q=Gamma and all 8 q-points of 2x2x2!), k+q == k-q so the sgn=+1 and sgn=-1
    // branches share the EXACT same pair product FFT! Compute it once and emit both columns (exact 2x FFT savings!).
    const bool self_inv_q = (!real_gamma) && ((2 * step[0]) % mesh[0] == 0) &&
                            ((2 * step[1]) % mesh[1] == 0) && ((2 * step[2]) % mesh[2] == 0);
    Vec3 q;
    for (int a = 0; a < 3; ++a)
      q[a] = static_cast<double>(step[a] > mesh[a] / 2 ? step[a] - mesh[a] : step[a]) / mesh[a];

    for (int k = 0; k < nk; ++k) {
      kplus[k] = slot[shifted_idx(pos[k], step, 1, mesh)];
      kminus[k] = slot[shifted_idx(pos[k], step, -1, mesh)];
    }

    const double sp_omega = opt.static_only ? 0.0 : opt.omega;
    const double sp_pcut = opt.static_only ? std::clamp(pcut, 2.5, 3.2) : pcut;
    const LrSphere sp = build_lr_sphere(full.lattice(), q, sp_omega, sp_pcut, nk, nf);
    const int ng_body = sp.ng();
    res.ng_lr_max = std::max(res.ng_lr_max, ng_body);
    // Harl & Kresse, PRB 81, 115126 (2010), Sec. II.C ("Metals"): omit the q -> 0 optical head/wings
    // contribution for metals (omega_p^2 >= 1e-4) where metallic Thomas-Fermi screening suppresses the
    // q -> 0 sub-cell integral and unscreened interband 1/delta^2 terms produce spurious coarse-mesh spikes.
    const bool do_hw = is_gamma_q && opt.include_head_wings && !is_metal;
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
          if (sgn < 0 && (real_gamma || self_inv_q)) break;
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
              if (do_hw && delta >= kDegTol) {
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

    // Precompute folds, support bounds, and tightest x-slab half-width mx per (k, sign)
    struct ChanInfo {
      int fold[3], lo[3], hi[3], mx;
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
        int mx = 0;
        for (int g = 0; g < ng_body; ++g) {
          const int m0 = sgn * sp.miller[3 * g] - ci.fold[0];
          if (m0 >= ci.lo[0] && m0 <= ci.hi[0]) {
            const int r0 = (m0 % d0 + d0) % d0;
            mx = std::max(mx, std::min(r0, d0 - r0));
          }
        }
        ci.mx = mx;
      }
    }

    ArenaScope qscope(ar);
    const double wp2_tr = omega_p2[0][0] + omega_p2[1][1] + omega_p2[2][2];
    const bool compute_static = do_hw && (!dos_weight || wp2_tr < 1.0e-4);
    const int nomega_eff = opt.static_only ? 0 : opt.nomega;
    const int nfreq_total = nomega_eff + (compute_static ? 1 : 0);
    if (nfreq_total == 0) continue;

    const bool use_real_gamma_q = use_real_gamma_rpa && (ng_body % 2 == 0);
    const int col_mult = self_inv_q ? 2 : 1;
    const int tile_trans_max = std::min<int>(512 / col_mult, std::max<int>(16, static_cast<int>(trans.size())));
    const int tile_max = tile_trans_max * col_mult;

    // Fallback single-k orbital scratch when all orbitals weren't cached
    void* scratch_occ = (cache_all_orbs || use_gspace_rpa) ? nullptr : ar.alloc_bytes(static_cast<std::size_t>(nf) * orb_elem_bytes);
    void* scratch_vir = (cache_all_orbs || use_gspace_rpa) ? nullptr : ar.alloc_bytes(static_cast<std::size_t>(wf.batch()) * nf * orb_elem_bytes);

    double* d_evals = ng_body > 0 ? ar.alloc<double>(ng_body) : nullptr;
    std::vector<double> h_evals(ng_body);
    const i64 mat_elems = static_cast<i64>(nrows) * nrows;
    const i64 body_elems = static_cast<i64>(ng_body) * ng_body;
    const int ntrans = static_cast<int>(trans.size());
    const i64 nyz = static_cast<i64>(d1) * d2;

    if (use_real_gamma_q) {
      // =========================================================================
      // Exact Real-Gamma Half-Sphere Real-GEMM Path (tilde_U = diag(-i I_3, U_body))
      // =========================================================================
      const int ng_half = ng_body / 2;
      std::vector<i32> h_lr_h_miller;
      std::vector<double> h_lr_h_gain;
      h_lr_h_miller.reserve(static_cast<std::size_t>(ng_half) * 3);
      h_lr_h_gain.reserve(static_cast<std::size_t>(ng_half));
      for (int g = 0; g < ng_body; ++g) {
        const i32 m0 = sp.miller[3 * g + 0], m1 = sp.miller[3 * g + 1], m2 = sp.miller[3 * g + 2];
        const i32 lead = (m0 != 0) ? m0 : ((m1 != 0) ? m1 : m2);
        if (lead > 0) {
          h_lr_h_miller.push_back(m0);
          h_lr_h_miller.push_back(m1);
          h_lr_h_miller.push_back(m2);
          h_lr_h_gain.push_back(sp.gain[g]);
        }
      }
      LDFT_REQUIRE(static_cast<int>(h_lr_h_gain.size()) == ng_half,
                   "periodic G-space RPA: real-Gamma LR sphere inversion parity mismatch");

      i32* d_lr_h_miller = ng_half > 0 ? ar.alloc<i32>(3LL * ng_half) : nullptr;
      double* d_lr_h_gain = ng_half > 0 ? ar.alloc<double>(ng_half) : nullptr;
      if (ng_half > 0) {
        dev.upload(d_lr_h_miller, h_lr_h_miller.data(), h_lr_h_miller.size() * sizeof(i32));
        dev.upload(d_lr_h_gain, h_lr_h_gain.data(), h_lr_h_gain.size() * sizeof(double));
      }

      double* M_tile_r64 = ar.alloc<double>(static_cast<i64>(nrows) * tile_max);
      double* MW_tile_r64 = ar.alloc<double>(static_cast<i64>(nrows) * tile_max);
      float* M_tile_r32 = ar.alloc<float>(static_cast<i64>(nrows) * tile_max);
      double* d_head_r64 = do_hw ? ar.alloc<double>(3LL * tile_max) : nullptr;
      double* IB_r64 = ng_body > 0 ? ar.alloc<double>(body_elems) : nullptr;
      double* W_r64 = (do_hw && ng_body > 0) ? ar.alloc<double>(3LL * ng_body) : nullptr;
      double* X_r64 = (do_hw && ng_body > 0) ? ar.alloc<double>(3LL * ng_body) : nullptr;
      double* L_r64 = do_hw ? ar.alloc<double>(9) : nullptr;
      double* d_body_tr_r64 = ar.alloc<double>(1);

      const std::size_t one_q_bytes =
          static_cast<std::size_t>(mat_elems) * sizeof(float) +
          static_cast<std::size_t>(nrows) * tile_max * sizeof(float) +
          (do_hw ? static_cast<std::size_t>(3 * nrows + 3 * tile_max) * sizeof(double) : 0ULL) +
          static_cast<std::size_t>(tile_max) * sizeof(double) + 2048;
      const std::size_t static_reserve = compute_static ? (static_cast<std::size_t>(mat_elems) * sizeof(double) + 1024) : 0;
      const std::size_t avail = ar.capacity() - ar.used();
      const std::size_t q_budget = (avail > static_reserve ? (avail - static_reserve) : 0) * 3 / 4;
      const int f_chunk =
          std::min(nfreq_total, std::max(1, static_cast<int>(q_budget / std::max<std::size_t>(1, one_q_bytes))));
      LDFT_REQUIRE(avail >= static_reserve + one_q_bytes,
                   "periodic G-space RPA (real-Gamma): single Q matrix (" << ((static_reserve + one_q_bytes) >> 20)
                   << " MiB) exceeds arena headroom (" << (avail >> 20) << " MiB); increase arena_mb");

      std::vector<double> h_alpha(static_cast<std::size_t>(f_chunk) * tile_max);
      std::vector<double> h_head_r(do_hw ? 3 * tile_max : 0);

      for (int freq0 = 0; freq0 < nfreq_total; freq0 += f_chunk) {
        const int freq_len = std::min(f_chunk, nfreq_total - freq0);
        const int n_dyn = std::min(freq_len, std::max(0, nomega_eff - freq0));
        const bool has_static = (freq0 + freq_len > nomega_eff);
        ArenaScope fscope(ar);
        float* Q_dyn_r32 = n_dyn > 0 ? ar.alloc_zero<float>(static_cast<i64>(n_dyn) * mat_elems) : nullptr;
        double* Q_hw_r64 = (n_dyn > 0 && do_hw) ? ar.alloc_zero<double>(static_cast<i64>(n_dyn) * 3 * nrows) : nullptr;
        double* Q_stat_r64 = has_static ? ar.alloc_zero<double>(mat_elems) : nullptr;

        {
          // Pop Parseval d_B / d_S / S_chunk scratch immediately after tile loop (before Cholesky/eigvals!)
          ArenaScope bscope(ar);
          float* S_chunk_r32 = n_dyn > 0 ? ar.alloc<float>(static_cast<i64>(n_dyn) * nrows * tile_max) : nullptr;
          double* S_head_r64 = (n_dyn > 0 && do_hw) ? ar.alloc<double>(static_cast<i64>(n_dyn) * 3 * tile_max) : nullptr;
          double* d_alpha = ar.alloc<double>(static_cast<i64>(freq_len) * tile_max);

          const bool use_gspace_freq = use_gspace_rpa && (ng_half > 0);
          // Dynamic-only chunks use real float SGEMM; static chunk uses real double Ozaki-I gemm_f64
          // (8x fewer FLOPs from half-sphere + INT8 Tensor Cores, exact < 1e-13 eps_inf parity).
          const bool use_f32_b = !has_static;
          const std::size_t b_unit_sz = 2ULL * (use_f32_b ? sizeof(float) : sizeof(double));
          const std::size_t b_avail = ar.capacity() - ar.used();
          const std::size_t min_one_blk = std::max<std::size_t>(1, static_cast<std::size_t>(std::max(1, ng_half)) * b_unit_sz);
          const std::size_t b_cap = std::max<std::size_t>(min_one_blk, b_avail / 4);
          const i64 max_nn_nm_cap = std::max<i64>(1, static_cast<i64>(b_cap / min_one_blk));

          std::vector<TransDesc> trans_ordered;
          const std::vector<TransDesc>* active_trans = &trans;
          std::vector<GBlockSpan> gblocks;
          int max_blk_nn_nm = 1, max_blk_nm = 1;
          if (use_gspace_freq) {
            build_bounded_gblocks(trans, max_nn_nm_cap, trans_ordered, active_trans, gblocks, max_blk_nn_nm, max_blk_nm);
          }

          const std::size_t s_one_g = 4ULL * static_cast<std::size_t>(max_blk_nm) * nh_wfc * (use_f32_b ? sizeof(float) : sizeof(double));
          const std::size_t b_bytes = static_cast<std::size_t>(ng_half) * max_blk_nn_nm * b_unit_sz;
          const std::size_t s_cap = use_gspace_freq && (b_avail > b_bytes)
              ? std::min<std::size_t>(32ULL << 20, std::max<std::size_t>(s_one_g, (b_avail - b_bytes) / 4))
              : s_one_g;
          const int g_chunk = use_gspace_freq
              ? std::min(ng_half, std::max(1, std::min(32, static_cast<int>(s_cap / std::max<std::size_t>(1, s_one_g)))))
              : 1;
          float* d_B_r32 = (use_gspace_freq && use_f32_b) ? ar.alloc<float>(static_cast<i64>(ng_half) * 2 * max_blk_nn_nm) : nullptr;
          double* d_B_r64 = (use_gspace_freq && !use_f32_b) ? ar.alloc<double>(static_cast<i64>(ng_half) * 2 * max_blk_nn_nm) : nullptr;
          float* d_S_r32 = (use_gspace_freq && use_f32_b) ? ar.alloc<float>(static_cast<i64>(g_chunk) * max_blk_nm * 4 * nh_wfc) : nullptr;
          double* d_S_r64 = (use_gspace_freq && !use_f32_b) ? ar.alloc<double>(static_cast<i64>(g_chunk) * max_blk_nm * 4 * nh_wfc) : nullptr;
          i32* d_nm_tile = use_gspace_freq ? ar.alloc<i32>(2LL * tile_trans_max) : nullptr;
          std::vector<i32> h_nm_tile(use_gspace_freq ? static_cast<std::size_t>(2 * tile_trans_max) : 0);
          const i64 sw_h = static_cast<i64>(nb) * 2 * npw_h_pad;
          int cur_gblk = 0;
          int cached_gblk = -1;

          int t_cursor = 0;
          while (t_cursor < ntrans) {
            const int t_start = t_cursor;
            const int t_end = std::min(ntrans, t_start + tile_trans_max);
            const int tile_len = t_end - t_start;

            for (int i = 0; i < tile_len; ++i) {
              const TransDesc& td = (*active_trans)[t_start + i];
              if (do_hw) {
                for (int a = 0; a < 3; ++a) h_head_r[3 * i + a] = td.head[a].im;
              }
              for (int iw_loc = 0; iw_loc < freq_len; ++iw_loc) {
                const int iw = freq0 + iw_loc;
                h_alpha[static_cast<std::size_t>(iw_loc) * tile_len + i] =
                    (iw < nomega_eff)
                        ? (td.df * td.delta / (td.delta * td.delta + omegas[iw] * omegas[iw]))
                        : (td.df / td.delta);
              }
            }
            dev.upload(d_alpha, h_alpha.data(), static_cast<std::size_t>(freq_len) * tile_len * sizeof(double));
            if (do_hw) {
              dev.upload(d_head_r64, h_head_r.data(), 3LL * tile_len * sizeof(double));
              parallel_for(dev, 3LL * tile_len, [=] __device__(i64 p) {
                const i64 a = p % 3, col = p / 3;
                M_tile_r64[col * nrows + a] = d_head_r64[p];
              });
            }

            if (ng_half > 0 && use_gspace_freq) {
              int i = 0;
              while (i < tile_len) {
                const int g_idx = t_start + i;
                while (cur_gblk < static_cast<int>(gblocks.size()) && gblocks[cur_gblk].end <= g_idx) ++cur_gblk;
                const GBlockSpan& gb = gblocks[cur_gblk];
                const int blk = std::min(tile_len - i, gb.end - g_idx);
                const TransDesc& td0 = (*active_trans)[g_idx];
                const int b_nmin = gb.n_min, b_mmin = gb.m_min;
                const int b_nn = gb.n_max - gb.n_min + 1;
                const int b_nm = gb.m_max - gb.m_min + 1;

                if (cached_gblk != cur_gblk) {
                  cached_gblk = cur_gblk;
                  const i64 sp_off = static_cast<i64>(td0.spin) * sw_h;
                  for (int g0 = 0; g0 < ng_half; g0 += g_chunk) {
                    const int cg = std::min(g_chunk, ng_half - g0);
                    const i32* mg_ptr = d_lr_h_miller + static_cast<i64>(g0) * 3;
                    const int n_cols = cg * 2 * b_nm;
                    const int k_dim = 2 * nh_wfc;
                    if (use_f32_b) {
                      const float* pk_r = psi_h_f32 + sp_off + static_cast<i64>(b_nmin) * (2 * npw_h_pad);
                      const float* pkp_r = psi_h_f32 + sp_off + static_cast<i64>(b_mmin) * (2 * npw_h_pad);
                      rpa_real_gamma_gather_S<float>(dev, pkp_r, npw_h_pad, nh_wfc, d_h_miller, d_half_lut,
                                                     h_lo0, h_lo1, h_lo2, h_hi0, h_hi1, h_hi2, h_s1, h_s2,
                                                     mg_ptr, cg, b_nm, d_S_r32);
                      gemm_batched_tc(dev, tc_mode, 'T', 'N', b_nn, n_cols, k_dim, 1.0f,
                                      pk_r, 2 * npw_h_pad, 0,
                                      d_S_r32, k_dim, 0,
                                      0.0f, d_B_r32 + static_cast<i64>(g0) * 2 * b_nn * b_nm, b_nn, 0, 1);
                    } else {
                      const double* pk_r = psi_h_f64 + sp_off + static_cast<i64>(b_nmin) * (2 * npw_h_pad);
                      const double* pkp_r = psi_h_f64 + sp_off + static_cast<i64>(b_mmin) * (2 * npw_h_pad);
                      rpa_real_gamma_gather_S<double>(dev, pkp_r, npw_h_pad, nh_wfc, d_h_miller, d_half_lut,
                                                      h_lo0, h_lo1, h_lo2, h_hi0, h_hi1, h_hi2, h_s1, h_s2,
                                                      mg_ptr, cg, b_nm, d_S_r64);
                      gemm_f64(dev, 'T', 'N', b_nn, n_cols, k_dim, 1.0,
                               pk_r, 2 * npw_h_pad,
                               d_S_r64, k_dim,
                               0.0, d_B_r64 + static_cast<i64>(g0) * 2 * b_nn * b_nm, b_nn);
                    }
                  }
                }

                for (int loc = 0; loc < blk; ++loc) {
                  const TransDesc& td = (*active_trans)[g_idx + loc];
                  h_nm_tile[2 * loc + 0] = td.n - b_nmin;
                  h_nm_tile[2 * loc + 1] = td.m - b_mmin;
                }
                dev.upload(d_nm_tile, h_nm_tile.data(), static_cast<std::size_t>(2 * blk) * sizeof(i32));
                const double nf_d = static_cast<double>(nf);
                parallel_for(dev, static_cast<i64>(blk) * ng_half, [=] __device__(i64 t) {
                  const i64 h = t % ng_half;
                  const int loc = static_cast<int>(t / ng_half);
                  const i32 na = d_nm_tile[2 * loc + 0];
                  const i32 mb = d_nm_tile[2 * loc + 1];
                  const i64 base = (h * static_cast<i64>(b_nm) + mb) * (2LL * b_nn) + na;
                  const double gscale = d_lr_h_gain[h] * nf_d;
                  const double vre = use_f32_b ? static_cast<double>(d_B_r32[base]) : d_B_r64[base];
                  const double vim = use_f32_b ? static_cast<double>(d_B_r32[base + b_nn]) : d_B_r64[base + b_nn];
                  const i64 col = static_cast<i64>(i + loc);
                  M_tile_r64[col * nrows + head_rows + 2 * h + 0] = vre * gscale;
                  M_tile_r64[col * nrows + head_rows + 2 * h + 1] = vim * gscale;
                });
                i += blk;
              }
            } else if (ng_half > 0) {
              // Real-Gamma FFT fallback (LOUPDFT_TENXC_GSPACE_RPA=0) mapped into the exact same real basis
              int i = 0;
              while (i < tile_len) {
                const TransDesc& td0 = trans[t_start + i];
                const ChanInfo& ci = ch_plus[0];
                const int max_run = wf.batch();
                int run = 1;
                while (i + run < tile_len && run < max_run) {
                  const TransDesc& td1 = trans[t_start + i + run];
                  if (td1.spin != td0.spin || td1.n != td0.n || td1.m != td0.m + run) break;
                  ++run;
                }
                const int lo0 = ci.lo[0], lo1 = ci.lo[1], lo2 = ci.lo[2];
                const int hi0 = ci.hi[0], hi1 = ci.hi[1], hi2 = ci.hi[2];
                const c64* psi_s = psi + static_cast<i64>(td0.spin) * sw_solver;
                const double* u_left = nullptr;
                const double* u_right = nullptr;
                if (cache_all_orbs) {
                  const auto* base = static_cast<const double*>(orb_cache);
                  u_left = base + (static_cast<i64>(td0.spin) * active_bands + (td0.n - opt.ncore)) * nf;
                  u_right = base + (static_cast<i64>(td0.spin) * active_bands + (td0.m - opt.ncore)) * nf;
                } else {
                  exchange_orbitals<double>(dev, wf, psi_s, nb, 0, td0.n, 1, static_cast<double*>(scratch_occ));
                  exchange_orbitals<double>(dev, wf, psi_s, nb, 0, td0.m, run, static_cast<double*>(scratch_vir));
                  u_left = static_cast<const double*>(scratch_occ);
                  u_right = static_cast<const double*>(scratch_vir);
                }
                exchange_products<double>(dev, wf, u_left, u_right, run, false);
                const c64* box = wf.buffer();
                const double s2 = 1.41421356237309504880;
                parallel_for(dev, static_cast<i64>(run) * ng_half, [=] __device__(i64 t) {
                  const i64 h = t % ng_half;
                  const int b_idx = static_cast<int>(t / ng_half);
                  const int m0 = d_lr_h_miller[3 * h], m1 = d_lr_h_miller[3 * h + 1], m2 = d_lr_h_miller[3 * h + 2];
                  c64 val{0.0, 0.0};
                  if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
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
                    val = val * (s2 * d_lr_h_gain[h]);
                  }
                  const i64 col = static_cast<i64>(i + b_idx);
                  M_tile_r64[col * nrows + head_rows + 2 * h + 0] = val.re;
                  M_tile_r64[col * nrows + head_rows + 2 * h + 1] = val.im;
                });
                i += run;
              }
            }

            if (n_dyn > 0) {
              const i64 tile_elems = static_cast<i64>(nrows) * tile_len;
              parallel_for(dev, tile_elems, [=] __device__(i64 p) {
                M_tile_r32[p] = static_cast<float>(M_tile_r64[p]);
              });
              parallel_for(dev, static_cast<i64>(n_dyn) * tile_elems, [=] __device__(i64 idx) {
                const i64 iw_loc = idx / tile_elems;
                const i64 p = idx - iw_loc * tile_elems;
                const float s_val = sqrtf(static_cast<float>(d_alpha[iw_loc * tile_len + p / nrows]));
                S_chunk_r32[idx] = M_tile_r32[p] * s_val;
              });
              gemm_batched_tc(dev, tc_mode, 'N', 'T', nrows, nrows, tile_len, 1.0f,
                              S_chunk_r32, nrows, tile_elems, S_chunk_r32, nrows, tile_elems,
                              1.0f, Q_dyn_r32, nrows, mat_elems, n_dyn);
              if (do_hw) {
                const i64 head_elems = 3LL * tile_len;
                parallel_for(dev, static_cast<i64>(n_dyn) * head_elems, [=] __device__(i64 idx) {
                  const i64 iw_loc = idx / head_elems;
                  const i64 rem = idx - iw_loc * head_elems;
                  const i64 a = rem % 3;
                  const i64 col = rem / 3;
                  S_head_r64[idx] = M_tile_r64[col * nrows + a] * d_alpha[iw_loc * tile_len + col];
                });
                gemm_batched(dev, 'N', 'T', 3, nrows, tile_len, 1.0,
                             S_head_r64, 3, head_elems, M_tile_r64, nrows, 0,
                             1.0, Q_hw_r64, 3, 3LL * nrows, n_dyn);
              }
            }
            if (has_static) {
              const double* al = d_alpha + static_cast<i64>(n_dyn) * tile_len;
              parallel_for(dev, static_cast<i64>(nrows) * tile_len, [=] __device__(i64 p) {
                MW_tile_r64[p] = M_tile_r64[p] * al[p / nrows];
              });
              // Ozaki-I INT8 Tensor-Core FP64 symmetric outer product (falls back to DGEMM on small/ROCm)
              gemm_f64(dev, 'N', 'T', nrows, nrows, tile_len, 1.0,
                       MW_tile_r64, nrows, M_tile_r64, nrows, 1.0, Q_stat_r64, nrows);
            }
            t_cursor = t_end;
          }
        }  // end bscope

        // Real symmetric Cholesky + fused real local-field wing solve (4x fewer FLOPs, 1x IB_r64 VRAM!)
        for (int iw_loc = 0; iw_loc < freq_len; ++iw_loc) {
          const int iw = freq0 + iw_loc;
          const bool is_static = (iw == nomega_eff);
          const float* Q_r32 = !is_static ? (Q_dyn_r32 + static_cast<i64>(iw_loc) * mat_elems) : nullptr;
          bool chol_ok = false;

          if (!is_static && ng_body > 0) {
            const int off = head_rows;
            parallel_for(dev, body_elems, [=] __device__(i64 p) {
              const i64 r = p % ng_body, c = p / ng_body;
              const double v = 0.5 * (static_cast<double>(Q_r32[(c + off) * nrows + (r + off)]) +
                                      static_cast<double>(Q_r32[(r + off) * nrows + (c + off)]));
              IB_r64[p] = (r == c) ? (1.0 + v) : v;
            });
            if (dense_solver::potrf_real(dev, IB_r64, ng_body) == 0) {
              chol_ok = true;
              rpa_real_chol_trace_kernel<<<1, 256, 0, dev.stream()>>>(IB_r64, Q_r32, ng_body, nrows, off, d_body_tr_r64);
              LDFT_CUDA(gpuGetLastError());
              double body_tr = 0.0;
              dev.download(&body_tr, d_body_tr_r64, sizeof(double));
              res.drpa_body += q_weight * w_omegas[iw] * body_tr;
            } else {
              parallel_for(dev, body_elems, [=] __device__(i64 p) {
                const i64 r = p % ng_body, c = p / ng_body;
                IB_r64[p] = 0.5 * (static_cast<double>(Q_r32[(c + off) * nrows + (r + off)]) +
                                   static_cast<double>(Q_r32[(r + off) * nrows + (c + off)]));
              });
              dense_solver::eigvals(dev, IB_r64, ng_body, d_evals, true);
              dev.download(h_evals.data(), d_evals, ng_body * sizeof(double));
              double body_tr = 0.0;
              for (double lam : h_evals) body_tr += log1p_minus_x(lam);
              res.drpa_body += q_weight * w_omegas[iw] * body_tr;
            }
          }

          if (do_hw) {
            double H[3][3], A[3][3];
            const double* hw_ptr = is_static ? nullptr : (Q_hw_r64 + static_cast<i64>(iw_loc) * 3 * nrows);
            double h_head3[9]{};
            if (is_static) {
              for (int c = 0; c < 3; ++c) dev.download(h_head3 + 3 * c, Q_stat_r64 + c * nrows, 3 * sizeof(double));
            } else {
              dev.download(h_head3, hw_ptr, 9 * sizeof(double));
            }
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < 3; ++c) H[r][c] = A[r][c] = 0.5 * (h_head3[c * 3 + r] + h_head3[r * 3 + c]);

            if (ng_body > 0) {
              const double* W_ptr = nullptr;
              if (is_static) {
                parallel_for(dev, body_elems, [=] __device__(i64 p) {
                  const i64 r = p % ng_body, c = p / ng_body;
                  const double v = 0.5 * (Q_stat_r64[(c + 3) * nrows + (r + 3)] +
                                          Q_stat_r64[(r + 3) * nrows + (c + 3)]);
                  IB_r64[p] = (r == c) ? (1.0 + v) : v;
                });
                parallel_for(dev, 3LL * ng_body, [=] __device__(i64 p) {
                  const i64 a = p % 3, g = p / 3;
                  W_r64[p] = Q_stat_r64[(g + 3) * nrows + a];
                });
                LDFT_REQUIRE(dense_solver::potrf_real(dev, IB_r64, ng_body) == 0,
                             "periodic G-space RPA (real-Gamma): Cholesky failed for I + B at q = 0");
                W_ptr = W_r64;
              } else {
                if (!chol_ok) {
                  parallel_for(dev, body_elems, [=] __device__(i64 p) {
                    const i64 r = p % ng_body, c = p / ng_body;
                    const double v = 0.5 * (static_cast<double>(Q_r32[(c + 3) * nrows + (r + 3)]) +
                                            static_cast<double>(Q_r32[(r + 3) * nrows + (c + 3)]));
                    IB_r64[p] = (r == c) ? (1.0 + v) : v;
                  });
                  LDFT_REQUIRE(dense_solver::potrf_real(dev, IB_r64, ng_body) == 0,
                               "periodic G-space RPA (real-Gamma): Cholesky failed for I + B at q = 0");
                }
                W_ptr = hw_ptr + 9;
              }
              rpa_real_wing_solve_kernel<<<1, 256, 0, dev.stream()>>>(IB_r64, W_ptr, ng_body, X_r64, L_r64);
              LDFT_CUDA(gpuGetLastError());
              double h_L[9]{};
              dev.download(h_L, L_r64, 9 * sizeof(double));
              for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) A[r][c] -= 0.5 * (h_L[c * 3 + r] + h_L[r * 3 + c]);
            }

            if (is_static) {
              for (int a = 0; a < 3; ++a) res.eps_inf[a] = 1.0 + A[a][a];
            } else {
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
                hw_avg += dir.w * (log1p_minus_x(xA) + (xA - xH));
              }
              res.drpa_head_wings += q_weight * w_omegas[iw] * hw_avg;
            }
          }
        }
      }
      continue;
    }

    // =========================================================================
    // General Complex Path (nk > 1 or complex Gamma)
    // =========================================================================
    // Upload LR body Miller indices and gains
    i32* d_miller = ng_body > 0 ? ar.alloc<i32>(3LL * ng_body) : nullptr;
    double* d_gain = ng_body > 0 ? ar.alloc<double>(ng_body) : nullptr;
    if (ng_body > 0) {
      dev.upload(d_miller, sp.miller.data(), 3LL * ng_body * sizeof(int));
      dev.upload(d_gain, sp.gain.data(), ng_body * sizeof(double));
    }

    // Allocate fixed per-q working buffers first so we know exact arena headroom for Q_chunk
    c64* M_tile = ar.alloc<c64>(static_cast<i64>(nrows) * tile_max);
    c64* MW_tile = ar.alloc<c64>(static_cast<i64>(nrows) * tile_max);
    c64* d_head_tile = do_hw ? ar.alloc<c64>(3LL * tile_max) : nullptr;

    c64* B_work = ng_body > 0 ? ar.alloc<c64>(static_cast<i64>(ng_body) * ng_body) : nullptr;
    c64* IB_work = (do_hw && ng_body > 0) ? ar.alloc<c64>(static_cast<i64>(ng_body) * ng_body) : nullptr;
    c64* W_work = (do_hw && ng_body > 0) ? ar.alloc<c64>(3LL * ng_body) : nullptr;
    c64* L_work = do_hw ? ar.alloc<c64>(9) : nullptr;

    // Choose frequency chunk size dynamically: 1 pass for normal crystals, multi-pass for large vacuum boxes/supercells
    const std::size_t one_q_bytes =
        static_cast<std::size_t>(mat_elems) * sizeof(c32) +
        static_cast<std::size_t>(body_elems) * sizeof(c64) +
        static_cast<std::size_t>(nrows) * tile_max * sizeof(c32) +
        static_cast<std::size_t>(tile_max) * sizeof(double) + 2048;
    const std::size_t static_reserve = compute_static ? (static_cast<std::size_t>(mat_elems) * sizeof(c64) + 1024) : 0;
    const std::size_t avail = ar.capacity() - ar.used();
    const std::size_t q_budget = (avail > static_reserve ? (avail - static_reserve) : 0) * 3 / 4;
    const int f_chunk =
        std::min(nfreq_total, std::max(1, static_cast<int>(q_budget / std::max<std::size_t>(1, one_q_bytes))));
    LDFT_REQUIRE(avail >= static_reserve + one_q_bytes,
                 "periodic G-space RPA: single Q matrix (" << ((static_reserve + one_q_bytes) >> 20)
                 << " MiB) exceeds arena headroom (" << (avail >> 20) << " MiB); increase arena_mb");

    std::vector<double> h_alpha(static_cast<std::size_t>(f_chunk) * tile_max);
    std::vector<c64> h_head(do_hw ? 3 * tile_max : 0);
    c32* M_tile_f32 = ar.alloc<c32>(static_cast<i64>(nrows) * tile_max);

    for (int freq0 = 0; freq0 < nfreq_total; freq0 += f_chunk) {
      const int freq_len = std::min(f_chunk, nfreq_total - freq0);
      const int n_dyn = std::min(freq_len, std::max(0, nomega_eff - freq0));
      const bool has_static = (freq0 + freq_len > nomega_eff);
      ArenaScope fscope(ar);
      c32* Q_dyn_f32 = n_dyn > 0 ? ar.alloc_zero<c32>(static_cast<i64>(n_dyn) * mat_elems) : nullptr;
      c64* Q_hw_f64 = (n_dyn > 0 && do_hw) ? ar.alloc_zero<c64>(static_cast<i64>(n_dyn) * 3 * nrows) : nullptr;
      c64* Q_stat = has_static ? ar.alloc_zero<c64>(mat_elems) : nullptr;

      {
        // Pop Parseval d_B / d_S / S_chunk scratch immediately after tile loop (before IB_batch Cholesky!)
        ArenaScope bscope(ar);
        c32* S_chunk_f32 = n_dyn > 0 ? ar.alloc<c32>(static_cast<i64>(n_dyn) * nrows * tile_max) : nullptr;
        c64* S_head_f64 = (n_dyn > 0 && do_hw) ? ar.alloc<c64>(static_cast<i64>(n_dyn) * 3 * tile_max) : nullptr;
        double* d_alpha = ar.alloc<double>(static_cast<i64>(freq_len) * tile_max);

        // G-space Parseval RPA M_tile scratch: c32 for dynamic-only chunks, stacked Ozaki-I FP64 for static eps_inf
        // (eliminates native FP64 ZGEMM cliff while keeping exact < 1e-13 eps_inf / head_wings parity).
        // Arena-bounded gblock partitioning guarantees d_B <= 25% of remaining arena (zero Si216 OOM).
        const bool use_f32_b = !has_static;
        const int max_ng_u = self_inv_q ? (2 * ng_body) : ng_body;
        const std::size_t b_elem_sz = use_f32_b ? sizeof(c32) : sizeof(c64);
        const bool use_gspace_freq = use_gspace_rpa && (ng_body > 0);
        const std::size_t b_avail = ar.capacity() - ar.used();
        const std::size_t min_one_blk = std::max<std::size_t>(1, static_cast<std::size_t>(std::max(1, max_ng_u)) * b_elem_sz);
        const std::size_t b_cap = std::max<std::size_t>(min_one_blk, b_avail / 4);
        const i64 max_nn_nm_cap = std::max<i64>(1, static_cast<i64>(b_cap / min_one_blk));

        std::vector<TransDesc> trans_ordered;
        const std::vector<TransDesc>* active_trans = &trans;
        std::vector<GBlockSpan> gblocks;
        int max_blk_nn_nm = 1, max_blk_nm = 1;
        if (use_gspace_freq) {
          build_bounded_gblocks(trans, max_nn_nm_cap, trans_ordered, active_trans, gblocks, max_blk_nn_nm, max_blk_nm);
        }

        const std::size_t s_one_g = static_cast<std::size_t>(max_blk_nm) * npw_full * b_elem_sz;
        const std::size_t b_bytes = static_cast<std::size_t>(max_ng_u) * max_blk_nn_nm * b_elem_sz;
        const std::size_t s_cap = use_gspace_freq && (b_avail > b_bytes)
            ? std::min<std::size_t>(32ULL << 20, std::max<std::size_t>(s_one_g, (b_avail - b_bytes) / 4))
            : s_one_g;
        const int g_chunk = use_gspace_freq
            ? std::min(max_ng_u, std::max(1, std::min(32, static_cast<int>(s_cap / std::max<std::size_t>(1, s_one_g)))))
            : 1;
        c32* d_B_f32 = (use_gspace_freq && use_f32_b) ? ar.alloc<c32>(static_cast<i64>(max_ng_u) * max_blk_nn_nm) : nullptr;
        c64* d_B_f64 = (use_gspace_freq && !use_f32_b) ? ar.alloc<c64>(static_cast<i64>(max_ng_u) * max_blk_nn_nm) : nullptr;
        c32* d_S_f32 = (use_gspace_freq && use_f32_b) ? ar.alloc<c32>(static_cast<i64>(g_chunk) * max_blk_nm * npw_full) : nullptr;
        c64* d_S_f64 = (use_gspace_freq && !use_f32_b) ? ar.alloc<c64>(static_cast<i64>(g_chunk) * max_blk_nm * npw_full) : nullptr;
        i32* d_uniq_mg = use_gspace_freq ? ar.alloc<i32>(3LL * max_ng_u) : nullptr;
        i32* d_u_fwd = use_gspace_freq ? ar.alloc<i32>(ng_body) : nullptr;
        i32* d_u_bwd = (use_gspace_freq && self_inv_q) ? ar.alloc<i32>(ng_body) : nullptr;
        i32* d_nm_tile = use_gspace_freq ? ar.alloc<i32>(2LL * tile_trans_max) : nullptr;
        std::vector<i32> h_nm_tile(use_gspace_freq ? static_cast<std::size_t>(2 * tile_trans_max) : 0);
        const bool allow_ozaki_rpa = ozaki_enabled(dev);
        int cur_gblk = 0;
        int cached_gblk = -1;

        int t_cursor = 0;
        while (t_cursor < ntrans) {
          const int t_start = t_cursor;
          const int t_end = std::min(ntrans, t_start + tile_trans_max);
          const int tile_trans = t_end - t_start;
          const int tile_len = tile_trans * col_mult;

          // Fill head rows and frequency weights for this tile on host
          for (int i = 0; i < tile_trans; ++i) {
            const TransDesc& td = (*active_trans)[t_start + i];
            if (do_hw) {
              for (int a = 0; a < 3; ++a) {
                if (self_inv_q) {
                  h_head[3 * (2 * i) + a] = td.head[a];
                  h_head[3 * (2 * i + 1) + a] = c64{-td.head[a].re, td.head[a].im};
                } else {
                  h_head[3 * i + a] = td.head[a];
                }
              }
            }
            for (int iw_loc = 0; iw_loc < freq_len; ++iw_loc) {
              const int iw = freq0 + iw_loc;
              const double aval = (iw < nomega_eff)
                                      ? (td.df * td.delta / (td.delta * td.delta + omegas[iw] * omegas[iw]))
                                      : (td.df / td.delta);
              if (self_inv_q) {
                h_alpha[static_cast<std::size_t>(iw_loc) * tile_len + 2 * i] = aval;
                h_alpha[static_cast<std::size_t>(iw_loc) * tile_len + 2 * i + 1] = aval;
              } else {
                h_alpha[static_cast<std::size_t>(iw_loc) * tile_len + i] = aval;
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

          // Fill body rows of M_tile
          if (ng_body > 0 && use_gspace_freq) {
            // Exact G-space Parseval batched GEMMs (c32 for dynamic frequencies, stacked Ozaki-I FP64 for static eps_inf)
            int i = 0;
            while (i < tile_trans) {
              const int g_idx = t_start + i;
              while (cur_gblk < static_cast<int>(gblocks.size()) && gblocks[cur_gblk].end <= g_idx) ++cur_gblk;
              const GBlockSpan& gb = gblocks[cur_gblk];
              const int blk = std::min(tile_trans - i, gb.end - g_idx);
              const TransDesc& td0 = (*active_trans)[g_idx];
              const int sgn = td0.sign;
              const int b_nmin = gb.n_min, b_mmin = gb.m_min;
              const int b_nn = gb.n_max - gb.n_min + 1;
              const int b_nm = gb.m_max - gb.m_min + 1;

              if (cached_gblk != cur_gblk) {
                cached_gblk = cur_gblk;
                const ChanInfo& ci = (sgn > 0 ? ch_plus : ch_minus)[td0.k];
                const ChanInfo& ci_m = ch_minus[td0.k];
                std::vector<int> uniq_mg;
                uniq_mg.reserve(3 * max_ng_u);
                std::vector<i32> h_uf(ng_body, -1);
                std::vector<i32> h_ub(self_inv_q ? ng_body : 0, -1);
                auto add_shift = [&](int m0, int m1, int m2, const ChanInfo& c) -> i32 {
                  if (m0 < c.lo[0] || m0 > c.hi[0] || m1 < c.lo[1] || m1 > c.hi[1] || m2 < c.lo[2] || m2 > c.hi[2])
                    return -1;
                  const int nu = static_cast<int>(uniq_mg.size() / 3);
                  for (int u = 0; u < nu; ++u) {
                    if (uniq_mg[3 * u] == m0 && uniq_mg[3 * u + 1] == m1 && uniq_mg[3 * u + 2] == m2) return u;
                  }
                  uniq_mg.push_back(m0);
                  uniq_mg.push_back(m1);
                  uniq_mg.push_back(m2);
                  return nu;
                };
                for (int g = 0; g < ng_body; ++g) {
                  const int mg0 = sp.miller[3 * g], mg1 = sp.miller[3 * g + 1], mg2 = sp.miller[3 * g + 2];
                  h_uf[g] = add_shift(sgn * mg0 - ci.fold[0], sgn * mg1 - ci.fold[1], sgn * mg2 - ci.fold[2], ci);
                  if (self_inv_q) {
                    h_ub[g] = add_shift(-mg0 - ci_m.fold[0], -mg1 - ci_m.fold[1], -mg2 - ci_m.fold[2], ci_m);
                  }
                }
                dev.upload(d_u_fwd, h_uf.data(), static_cast<std::size_t>(ng_body) * sizeof(i32));
                if (self_inv_q) dev.upload(d_u_bwd, h_ub.data(), static_cast<std::size_t>(ng_body) * sizeof(i32));

                const int ng_u = static_cast<int>(uniq_mg.size() / 3);
                if (ng_u > 0) {
                  dev.upload(d_uniq_mg, uniq_mg.data(), static_cast<std::size_t>(3 * ng_u) * sizeof(i32));
                  const int npw_k = full.sphere(td0.k).n();
                  const i32* mk_ptr = d_rpa_k_miller + static_cast<i64>(td0.k) * npw_full * 3;
                  const i32* lut_kp = d_rpa_lut_flat + h_rpa_lut_off[td0.target];
                  const int lo0 = h_rpa_lut_meta[8 * td0.target + 0], lo1 = h_rpa_lut_meta[8 * td0.target + 1], lo2 = h_rpa_lut_meta[8 * td0.target + 2];
                  const int hi0 = h_rpa_lut_meta[8 * td0.target + 3], hi1 = h_rpa_lut_meta[8 * td0.target + 4], hi2 = h_rpa_lut_meta[8 * td0.target + 5];
                  const int s1 = h_rpa_lut_meta[8 * td0.target + 6], s2 = h_rpa_lut_meta[8 * td0.target + 7];
                  const i64 n_per_g = static_cast<i64>(b_nm) * npw_k;
                  const i64 ks_k = static_cast<i64>(td0.spin) * nk + td0.k;
                  const i64 ks_kp = static_cast<i64>(td0.spin) * nk + td0.target;

                  // Single-call stacked Ozaki-I FP64 ([pk, i*pk]^T d_S) when !use_f32_b (Ozaki et al., BIT 52, 131 (2012))
                  ArenaScope oz_blk_sc(ar);
                  const std::size_t oz_pk_bytes = 2ULL * static_cast<std::size_t>(b_nn) * npw_k * sizeof(c64);
                  const std::size_t oz_out_bytes = 2ULL * static_cast<std::size_t>(g_chunk) * b_nn * b_nm * sizeof(double);
                  const bool can_oz_blk = (!use_f32_b) && allow_ozaki_rpa && (b_nn >= 8) && (npw_k >= 8) &&
                                          (oz_pk_bytes + oz_out_bytes <= (ar.capacity() - ar.used()) / 4);
                  c64* d_pk_oz = nullptr;
                  double* d_b_oz = nullptr;
                  if (can_oz_blk) {
                    const c64* pk_f64 = psi_gfull + ks_k * sw_full + static_cast<i64>(b_nmin) * npw_full;
                    const i64 n_pk = static_cast<i64>(b_nn) * npw_k;
                    d_pk_oz = ar.alloc<c64>(2 * n_pk);
                    d_b_oz = ar.alloc<double>(2LL * g_chunk * b_nn * b_nm);
                    parallel_for(dev, n_pk, [=] __device__(i64 t) {
                      const i64 c = t / npw_k;
                      const i64 p = t - c * npw_k;
                      const c64 v = pk_f64[c * npw_full + p];
                      d_pk_oz[t] = v;
                      d_pk_oz[n_pk + t] = c64{-v.im, v.re};
                    });
                  }

                  for (int g0 = 0; g0 < ng_u; g0 += g_chunk) {
                    const int cg = std::min(g_chunk, ng_u - g0);
                    const i32* mg_ptr = d_uniq_mg + static_cast<i64>(g0) * 3;

                    if (use_f32_b) {
                      const c32* pk_f32 = psi_gf32 + ks_k * sw_full + static_cast<i64>(b_nmin) * npw_full;
                      const c32* pkp_f32 = psi_gf32 + ks_kp * sw_full + static_cast<i64>(b_mmin) * npw_full;
                      parallel_for(dev, static_cast<i64>(cg) * n_per_g, [=] __device__(i64 t) {
                        const i64 gg = t / n_per_g;
                        const i64 rem = t - gg * n_per_g;
                        const i64 col = rem / npw_k;
                        const i64 pa = rem - col * npw_k;
                        const int m0 = mk_ptr[3 * pa + 0] + mg_ptr[3 * gg + 0];
                        const int m1 = mk_ptr[3 * pa + 1] + mg_ptr[3 * gg + 1];
                        const int m2 = mk_ptr[3 * pa + 2] + mg_ptr[3 * gg + 2];
                        i32 pb = -1;
                        if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                          pb = lut_kp[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
                        }
                        d_S_f32[t] = (pb >= 0) ? pkp_f32[col * npw_full + pb] : c32{0.0f, 0.0f};
                      });
                      gemm_batched_c32_tc(dev, tc_mode, 'C', 'N', b_nn, b_nm, npw_k, c32{1.0f, 0.0f},
                                          pk_f32, npw_full, 0,
                                          d_S_f32, npw_k, n_per_g,
                                          c32{0.0f, 0.0f}, d_B_f32 + static_cast<i64>(g0) * b_nn * b_nm,
                                          b_nn, static_cast<i64>(b_nn) * b_nm, cg);
                    } else {
                      const c64* pk_f64 = psi_gfull + ks_k * sw_full + static_cast<i64>(b_nmin) * npw_full;
                      const c64* pkp_f64 = psi_gfull + ks_kp * sw_full + static_cast<i64>(b_mmin) * npw_full;
                      parallel_for(dev, static_cast<i64>(cg) * n_per_g, [=] __device__(i64 t) {
                        const i64 gg = t / n_per_g;
                        const i64 rem = t - gg * n_per_g;
                        const i64 col = rem / npw_k;
                        const i64 pa = rem - col * npw_k;
                        const int m0 = mk_ptr[3 * pa + 0] + mg_ptr[3 * gg + 0];
                        const int m1 = mk_ptr[3 * pa + 1] + mg_ptr[3 * gg + 1];
                        const int m2 = mk_ptr[3 * pa + 2] + mg_ptr[3 * gg + 2];
                        i32 pb = -1;
                        if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                          pb = lut_kp[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
                        }
                        d_S_f64[t] = (pb >= 0) ? pkp_f64[col * npw_full + pb] : c64{0.0, 0.0};
                      });
                      const int n_cols = cg * b_nm;
                      const bool use_oz_step = can_oz_blk && (n_cols >= 16) &&
                                               (static_cast<double>(2 * b_nn) * n_cols * (2.0 * npw_k) >= 16777216.0);
                      c64* dst_b = d_B_f64 + static_cast<i64>(g0) * b_nn * b_nm;
                      if (use_oz_step) {
                        gemm_f64(dev, 'T', 'N', 2 * b_nn, n_cols, 2 * npw_k, 1.0,
                                 reinterpret_cast<const double*>(d_pk_oz), 2 * npw_k,
                                 reinterpret_cast<const double*>(d_S_f64), 2 * npw_k,
                                 0.0, d_b_oz, 2 * b_nn);
                        const i64 nn_loc = b_nn;
                        parallel_for(dev, static_cast<i64>(n_cols) * nn_loc, [=] __device__(i64 t) {
                          const i64 col = t / nn_loc;
                          const i64 row = t - col * nn_loc;
                          const i64 base = col * (2 * nn_loc) + row;
                          dst_b[t] = c64{d_b_oz[base], d_b_oz[base + nn_loc]};
                        });
                      } else {
                        gemm_batched(dev, 'C', 'N', b_nn, b_nm, npw_k, c64{1.0, 0.0},
                                     pk_f64, npw_full, 0,
                                     d_S_f64, npw_k, n_per_g,
                                     c64{0.0, 0.0}, dst_b,
                                     b_nn, static_cast<i64>(b_nn) * b_nm, cg);
                      }
                    }
                  }
                }
              }

              for (int loc = 0; loc < blk; ++loc) {
                const TransDesc& td = (*active_trans)[g_idx + loc];
                h_nm_tile[2 * loc + 0] = td.n - b_nmin;
                h_nm_tile[2 * loc + 1] = td.m - b_mmin;
              }
              dev.upload(d_nm_tile, h_nm_tile.data(), static_cast<std::size_t>(2 * blk) * sizeof(i32));
              const double nf_d = static_cast<double>(nf);
              const i64 b_stride = static_cast<i64>(b_nn) * b_nm;
              parallel_for(dev, static_cast<i64>(blk) * ng_body, [=] __device__(i64 t) {
                const i64 g = t % ng_body;
                const int loc = static_cast<int>(t / ng_body);
                const i32 na = d_nm_tile[2 * loc + 0];
                const i32 mb = d_nm_tile[2 * loc + 1];
                const double gscale = d_gain[g] * nf_d;
                {
                  const i32 uf = d_u_fwd[g];
                  c64 val{0.0, 0.0};
                  if (uf >= 0) {
                    const i64 bidx = static_cast<i64>(uf) * b_stride + static_cast<i64>(mb) * b_nn + na;
                    if (use_f32_b) {
                      const c32 v = d_B_f32[bidx];
                      val = c64{static_cast<double>(v.re) * gscale, static_cast<double>(v.im) * gscale};
                    } else {
                      val = d_B_f64[bidx] * gscale;
                    }
                    if (sgn < 0) val = conj(val);
                  }
                  const i64 col = self_inv_q ? (2LL * (i + loc)) : static_cast<i64>(i + loc);
                  M_tile[col * nrows + head_rows + g] = val;
                }
                if (self_inv_q) {
                  const i32 ub = d_u_bwd[g];
                  c64 val{0.0, 0.0};
                  if (ub >= 0) {
                    const i64 bidx = static_cast<i64>(ub) * b_stride + static_cast<i64>(mb) * b_nn + na;
                    if (use_f32_b) {
                      const c32 v = d_B_f32[bidx];
                      val = c64{static_cast<double>(v.re) * gscale, -static_cast<double>(v.im) * gscale};
                    } else {
                      val = conj(d_B_f64[bidx]) * gscale;
                    }
                  }
                  M_tile[static_cast<i64>(2 * (i + loc) + 1) * nrows + head_rows + g] = val;
                }
              });
              i += blk;
            }
          } else if (ng_body > 0) {
            int i = 0;
            while (i < tile_trans) {
              const TransDesc& td0 = trans[t_start + i];
              const ChanInfo& ci = (td0.sign > 0 ? ch_plus : ch_minus)[td0.k];
              const ChanInfo& ci_m = ch_minus[td0.k];
              const int mx_run = self_inv_q ? std::max(ci.mx, ci_m.mx) : ci.mx;
              const bool use_slab = (!real_gamma) && (2 * mx_run + 1 < d0);
              const bool use_f32_slab = use_slab && !has_static;
              const int max_run = (use_f32_slab && cache_all_orbs) ? (2 * wf.batch()) : wf.batch();
              int run = 1;
              while (i + run < tile_trans && run < max_run) {
                const TransDesc& td1 = trans[t_start + i + run];
                if (td1.spin != td0.spin || td1.k != td0.k || td1.target != td0.target ||
                    td1.sign != td0.sign || td1.n != td0.n || td1.m != td0.m + run)
                  break;
                ++run;
              }
              const int f0 = ci.fold[0], f1 = ci.fold[1], f2 = ci.fold[2];
              const int lo0 = ci.lo[0], lo1 = ci.lo[1], lo2 = ci.lo[2];
              const int hi0 = ci.hi[0], hi1 = ci.hi[1], hi2 = ci.hi[2];
              const int f0m = ci_m.fold[0], f1m = ci_m.fold[1], f2m = ci_m.fold[2];
              const int lo0m = ci_m.lo[0], lo1m = ci_m.lo[1], lo2m = ci_m.lo[2];
              const int hi0m = ci_m.hi[0], hi1m = ci_m.hi[1], hi2m = ci_m.hi[2];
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
                if (use_f32_slab) {
                  // Pruned x-slab FP32 FFT for dynamic q-points: computes ONLY the 2*mx+1 active LR slabs!
                  c32* box_f32 = reinterpret_cast<c32*>(wf.buffer());
                  parallel_for(dev, static_cast<i64>(run) * nf, [=] __device__(i64 t) {
                    const i64 b_idx = t / nf;
                    const i64 r = t - b_idx * nf;
                    const i64 x = r / nyz;
                    const i64 yz = r - x * nyz;
                    const c64 p = conj_mul(u_left[r], u_right[t]);
                    box_f32[(x * run + b_idx) * nyz + yz] = c32{static_cast<float>(p.re), static_cast<float>(p.im)};
                  });
                  wf.fft().slab<float>(box_f32, run, mx_run, false);
                  parallel_for(dev, static_cast<i64>(run) * ng_body, [=] __device__(i64 t) {
                    const i64 g = t % ng_body;
                    const int b_idx = static_cast<int>(t / ng_body);
                    const int mg0 = d_miller[3 * g], mg1 = d_miller[3 * g + 1], mg2 = d_miller[3 * g + 2];
                    const double gain_g = d_gain[g];
                    {
                      const int m0 = sgn * mg0 - f0, m1 = sgn * mg1 - f1, m2 = sgn * mg2 - f2;
                      c64 val{0.0, 0.0};
                      if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                        const int r0 = (m0 % d0 + d0) % d0;
                        const int r1 = (m1 % d1 + d1) % d1;
                        const int r2 = (m2 % d2 + d2) % d2;
                        const c32 v = box_f32[(static_cast<i64>(r0) * run + b_idx) * nyz + static_cast<i64>(r1) * d2 + r2];
                        val = c64{static_cast<double>(v.re) * gain_g, static_cast<double>(v.im) * gain_g};
                        if (sgn < 0) val = conj(val);
                      }
                      const i64 col = self_inv_q ? (2LL * (i + b_idx)) : static_cast<i64>(i + b_idx);
                      M_tile[col * nrows + head_rows + g] = val;
                    }
                    if (self_inv_q) {
                      const int m0 = -mg0 - f0m, m1 = -mg1 - f1m, m2 = -mg2 - f2m;
                      c64 val{0.0, 0.0};
                      if (m0 >= lo0m && m0 <= hi0m && m1 >= lo1m && m1 <= hi1m && m2 >= lo2m && m2 <= hi2m) {
                        const int r0 = (m0 % d0 + d0) % d0;
                        const int r1 = (m1 % d1 + d1) % d1;
                        const int r2 = (m2 % d2 + d2) % d2;
                        const c32 v = box_f32[(static_cast<i64>(r0) * run + b_idx) * nyz + static_cast<i64>(r1) * d2 + r2];
                        val = c64{static_cast<double>(v.re) * gain_g, -static_cast<double>(v.im) * gain_g};
                      }
                      M_tile[static_cast<i64>(2 * (i + b_idx) + 1) * nrows + head_rows + g] = val;
                    }
                  });
                } else if (use_slab) {
                  // Pruned x-slab exact FP64 FFT for q=Gamma static dielectric matrix
                  c64* box = wf.buffer();
                  parallel_for(dev, static_cast<i64>(run) * nf, [=] __device__(i64 t) {
                    const i64 b_idx = t / nf;
                    const i64 r = t - b_idx * nf;
                    const i64 x = r / nyz;
                    const i64 yz = r - x * nyz;
                    box[(x * run + b_idx) * nyz + yz] = conj_mul(u_left[r], u_right[t]);
                  });
                  wf.fft().slab<double>(box, run, mx_run, false);
                  parallel_for(dev, static_cast<i64>(run) * ng_body, [=] __device__(i64 t) {
                    const i64 g = t % ng_body;
                    const int b_idx = static_cast<int>(t / ng_body);
                    const int mg0 = d_miller[3 * g], mg1 = d_miller[3 * g + 1], mg2 = d_miller[3 * g + 2];
                    const double gain_g = d_gain[g];
                    {
                      const int m0 = sgn * mg0 - f0, m1 = sgn * mg1 - f1, m2 = sgn * mg2 - f2;
                      c64 val{0.0, 0.0};
                      if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                        const int r0 = (m0 % d0 + d0) % d0;
                        const int r1 = (m1 % d1 + d1) % d1;
                        const int r2 = (m2 % d2 + d2) % d2;
                        val = box[(static_cast<i64>(r0) * run + b_idx) * nyz + static_cast<i64>(r1) * d2 + r2] * gain_g;
                        if (sgn < 0) val = conj(val);
                      }
                      const i64 col = self_inv_q ? (2LL * (i + b_idx)) : static_cast<i64>(i + b_idx);
                      M_tile[col * nrows + head_rows + g] = val;
                    }
                    if (self_inv_q) {
                      const int m0 = -mg0 - f0m, m1 = -mg1 - f1m, m2 = -mg2 - f2m;
                      c64 val{0.0, 0.0};
                      if (m0 >= lo0m && m0 <= hi0m && m1 >= lo1m && m1 <= hi1m && m2 >= lo2m && m2 <= hi2m) {
                        const int r0 = (m0 % d0 + d0) % d0;
                        const int r1 = (m1 % d1 + d1) % d1;
                        const int r2 = (m2 % d2 + d2) % d2;
                        val = conj(box[(static_cast<i64>(r0) * run + b_idx) * nyz + static_cast<i64>(r1) * d2 + r2]) * gain_g;
                      }
                      M_tile[static_cast<i64>(2 * (i + b_idx) + 1) * nrows + head_rows + g] = val;
                    }
                  });
                } else {
                  exchange_products<c64>(dev, wf, u_left, u_right, run, false);
                  const c64* box = wf.buffer();
                  parallel_for(dev, static_cast<i64>(run) * ng_body, [=] __device__(i64 t) {
                    const i64 g = t % ng_body;
                    const int b_idx = static_cast<int>(t / ng_body);
                    const int mg0 = d_miller[3 * g], mg1 = d_miller[3 * g + 1], mg2 = d_miller[3 * g + 2];
                    const double gain_g = d_gain[g];
                    {
                      const int m0 = sgn * mg0 - f0, m1 = sgn * mg1 - f1, m2 = sgn * mg2 - f2;
                      c64 val{0.0, 0.0};
                      if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                        const int r0 = (m0 % d0 + d0) % d0;
                        const int r1 = (m1 % d1 + d1) % d1;
                        const int r2 = (m2 % d2 + d2) % d2;
                        val = box[b_idx * nf + (static_cast<i64>(r0) * d1 + r1) * d2 + r2] * gain_g;
                        if (sgn < 0) val = conj(val);
                      }
                      const i64 col = self_inv_q ? (2LL * (i + b_idx)) : static_cast<i64>(i + b_idx);
                      M_tile[col * nrows + head_rows + g] = val;
                    }
                    if (self_inv_q) {
                      const int m0 = -mg0 - f0m, m1 = -mg1 - f1m, m2 = -mg2 - f2m;
                      c64 val{0.0, 0.0};
                      if (m0 >= lo0m && m0 <= hi0m && m1 >= lo1m && m1 <= hi1m && m2 >= lo2m && m2 <= hi2m) {
                        const int r0 = (m0 % d0 + d0) % d0;
                        const int r1 = (m1 % d1 + d1) % d1;
                        const int r2 = (m2 % d2 + d2) % d2;
                        val = conj(box[b_idx * nf + (static_cast<i64>(r0) * d1 + r1) * d2 + r2]) * gain_g;
                      }
                      M_tile[static_cast<i64>(2 * (i + b_idx) + 1) * nrows + head_rows + g] = val;
                    }
                  });
                }
              }
              i += run;
            }
          }

          // Accumulate dynamic frequencies via ONE batched FP32 Hermitian S*S^H CGEMM
          // (balanced sqrt(alpha) scaling guarantees PSD and 32x peak TFLOPS over FP64 ZGEMM).
          if (n_dyn > 0) {
            const i64 tile_elems = static_cast<i64>(nrows) * tile_len;
            parallel_for(dev, tile_elems, [=] __device__(i64 p) {
              M_tile_f32[p] = c32{static_cast<float>(M_tile[p].re), static_cast<float>(M_tile[p].im)};
            });
            parallel_for(dev, static_cast<i64>(n_dyn) * tile_elems, [=] __device__(i64 idx) {
              const i64 iw_loc = idx / tile_elems;
              const i64 p = idx - iw_loc * tile_elems;
              const float s_val = sqrtf(static_cast<float>(d_alpha[iw_loc * tile_len + p / nrows]));
              const c32 m = M_tile_f32[p];
              S_chunk_f32[idx] = c32{m.re * s_val, m.im * s_val};
            });
            gemm_batched_c32_tc(dev, tc_mode, 'N', 'C', nrows, nrows, tile_len, c32{1.0f, 0.0f},
                                S_chunk_f32, nrows, tile_elems, S_chunk_f32, nrows, tile_elems,
                                c32{1.0f, 0.0f}, Q_dyn_f32, nrows, mat_elems, n_dyn);
            // Keep the tiny 3 x nrows q -> 0 head & wings rows in exact FP64 (< 0.05 ms, < 1e-12 Ha parity)
            if (do_hw) {
              const i64 head_elems = 3LL * tile_len;
              parallel_for(dev, static_cast<i64>(n_dyn) * head_elems, [=] __device__(i64 idx) {
                const i64 iw_loc = idx / head_elems;
                const i64 rem = idx - iw_loc * head_elems;
                const i64 a = rem % 3;
                const i64 col = rem / 3;
                S_head_f64[idx] = M_tile[col * nrows + a] * d_alpha[iw_loc * tile_len + col];
              });
              gemm_batched(dev, 'N', 'C', 3, nrows, tile_len, c64{1.0, 0.0},
                           S_head_f64, 3, head_elems, M_tile, nrows, 0,
                           c64{1.0, 0.0}, Q_hw_f64, 3, 3LL * nrows, n_dyn);
            }
          }
          // Keep static dielectric matrix (omega = 0) in exact FP64 for eps_inf and DDH alpha
          // (uses stacked Ozaki-I INT8 Tensor Cores when large enough and arena allows).
          if (has_static) {
            const double* al = d_alpha + static_cast<i64>(n_dyn) * tile_len;
            parallel_for(dev, static_cast<i64>(nrows) * tile_len, [=] __device__(i64 p) {
              MW_tile[p] = M_tile[p] * al[p / nrows];
            });
            const std::size_t q_oz_bytes =
                (6ULL * static_cast<std::size_t>(tile_len) * nrows + 2ULL * static_cast<std::size_t>(mat_elems)) * sizeof(double);
            const bool use_oz_stat = allow_ozaki_rpa && (nrows >= 16) && (tile_len >= 8) &&
                                     (4.0 * static_cast<double>(mat_elems) * tile_len >= 16777216.0) &&
                                     (q_oz_bytes <= (ar.capacity() - ar.used()) / 4);
            if (use_oz_stat) {
              ArenaScope qoz_sc(ar);
              const i64 k2 = 2LL * tile_len;
              double* X_oz = ar.alloc<double>(k2 * nrows);
              double* Y_oz = ar.alloc<double>(k2 * 2 * nrows);
              double* C_oz = ar.alloc<double>(2 * mat_elems);
              parallel_for(dev, static_cast<i64>(nrows) * tile_len, [=] __device__(i64 p) {
                const i64 r = p % nrows;
                const i64 t = p / nrows;
                const c64 mw = MW_tile[p];
                const c64 m = M_tile[p];
                X_oz[r * k2 + 2 * t + 0] = mw.re;
                X_oz[r * k2 + 2 * t + 1] = mw.im;
                Y_oz[r * k2 + 2 * t + 0] = m.re;
                Y_oz[r * k2 + 2 * t + 1] = m.im;
                Y_oz[(r + nrows) * k2 + 2 * t + 0] = -m.im;
                Y_oz[(r + nrows) * k2 + 2 * t + 1] = m.re;
              });
              gemm_f64(dev, 'T', 'N', nrows, 2 * nrows, static_cast<int>(k2), 1.0,
                       X_oz, static_cast<int>(k2), Y_oz, static_cast<int>(k2), 0.0, C_oz, nrows);
              parallel_for(dev, mat_elems, [=] __device__(i64 p) {
                Q_stat[p] = Q_stat[p] + c64{C_oz[p], C_oz[mat_elems + p]};
              });
            } else {
              gemm_batched(dev, 'N', 'C', nrows, nrows, tile_len, c64{1.0, 0.0},
                           MW_tile, nrows, 0, M_tile, nrows, 0,
                           c64{1.0, 0.0}, Q_stat, nrows, 0, 1);
            }
          }
          t_cursor = t_end;
        }
      }  // end bscope: d_B, d_S, S_chunk_f32, S_head_f64 freed before IB_batch Cholesky!

      // Batched FP64 Cholesky for all dynamic frequencies: Tr[ln(I+B) - B] = 2 sum ln(U_gg) - Tr(B),
      // replacing O(n_dyn) sequential Hermitian eigendecompositions with ONE batched potrf call
      // and reusing the Cholesky factor directly for q -> 0 local-field wings!
      c64* IB_batch = (n_dyn > 0 && ng_body > 0) ? ar.alloc<c64>(static_cast<i64>(n_dyn) * body_elems) : nullptr;
      bool batch_chol_ok = false;
      if (n_dyn > 0 && ng_body > 0) {
        const int off = head_rows;
        parallel_for(dev, static_cast<i64>(n_dyn) * body_elems, [=] __device__(i64 idx) {
          const i64 iw_loc = idx / body_elems;
          const i64 p = idx - iw_loc * body_elems;
          const i64 r = p % ng_body, c = p / ng_body;
          const c32* Qf = Q_dyn_f32 + iw_loc * mat_elems;
          const c32 v1 = Qf[(c + off) * nrows + (r + off)];
          const c32 v2 = Qf[(r + off) * nrows + (c + off)];
          const double re = 0.5 * (static_cast<double>(v1.re) + static_cast<double>(v2.re));
          const double im = 0.5 * (static_cast<double>(v1.im) - static_cast<double>(v2.im));
          IB_batch[idx] = (r == c) ? c64{1.0 + re, 0.0} : c64{re, im};
        });
        double* d_tr = ar.alloc<double>(n_dyn);
        parallel_for(dev, n_dyn, [=] __device__(i64 iw_loc) {
          const c32* Qf = Q_dyn_f32 + iw_loc * mat_elems;
          double tr = 0.0;
          for (int g = 0; g < ng_body; ++g) tr += static_cast<double>(Qf[(g + off) * nrows + (g + off)].re);
          d_tr[iw_loc] = tr;
        });
        const int bad = dense_solver::potrf_batched(dev, IB_batch, ng_body, n_dyn);
        if (bad == 0) {
          batch_chol_ok = true;
          double* d_body_tr = ar.alloc<double>(n_dyn);
          parallel_for(dev, n_dyn, [=] __device__(i64 iw_loc) {
            const c64* U = IB_batch + iw_loc * body_elems;
            double ld = 0.0;
            for (int g = 0; g < ng_body; ++g) {
              const double u = U[static_cast<i64>(g) * ng_body + g].re;
              ld += 2.0 * log1p(u - 1.0);
            }
            d_body_tr[iw_loc] = ld - d_tr[iw_loc];
          });
          std::vector<double> h_body_tr(n_dyn);
          dev.download(h_body_tr.data(), d_body_tr, static_cast<std::size_t>(n_dyn) * sizeof(double));
          for (int iw_loc = 0; iw_loc < n_dyn; ++iw_loc) {
            res.drpa_body += q_weight * w_omegas[freq0 + iw_loc] * h_body_tr[iw_loc];
          }
        }
      }

      // Evaluate head/wings (and eigvals fallback only if batched Cholesky ever failed)
      for (int iw_loc = 0; iw_loc < freq_len; ++iw_loc) {
        const int iw = freq0 + iw_loc;
        const bool is_static = (iw == nomega_eff);
        const c32* Q_f32 = !is_static ? (Q_dyn_f32 + static_cast<i64>(iw_loc) * mat_elems) : nullptr;
        const c64* Q_f64 = is_static ? Q_stat : nullptr;

        if (!is_static && ng_body > 0 && !batch_chol_ok) {
          const int off = head_rows;
          parallel_for(dev, body_elems, [=] __device__(i64 p) {
            const i64 r = p % ng_body, c = p / ng_body;
            const c32 v = Q_f32[(c + off) * nrows + (r + off)];
            const c64 vc{static_cast<double>(v.re), static_cast<double>(v.im)};
            B_work[p] = vc;
            if (do_hw) IB_work[p] = (r == c) ? c64{1.0 + vc.re, 0.0} : vc;
          });
          dense_solver::eigvals(dev, B_work, ng_body, d_evals, false);
          dev.download(h_evals.data(), d_evals, ng_body * sizeof(double));
          double body_tr = 0.0;
          for (double lam : h_evals) body_tr += log1p_minus_x(lam);
          res.drpa_body += q_weight * w_omegas[iw] * body_tr;
        }

        if (do_hw) {
          double H[3][3], A[3][3];
          const c64* hw_ptr = is_static ? nullptr : (Q_hw_f64 + static_cast<i64>(iw_loc) * 3 * nrows);
          if (is_static) {
            c64 h_head3[9]{};
            for (int c = 0; c < 3; ++c) dev.download(h_head3 + 3 * c, Q_f64 + c * nrows, 3 * sizeof(c64));
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < 3; ++c) H[r][c] = A[r][c] = 0.5 * (h_head3[c * 3 + r].re + h_head3[r * 3 + c].re);
          } else {
            c64 h_head3[9]{};
            dev.download(h_head3, hw_ptr, 9 * sizeof(c64));
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < 3; ++c) H[r][c] = A[r][c] = 0.5 * (h_head3[c * 3 + r].re + h_head3[r * 3 + c].re);
          }

          if (ng_body > 0) {
            // Local-field wing correction: L = W (I + B)^{-1} W^H, W is 3 x ng_body
            c64* U_fac = nullptr;
            if (!is_static && batch_chol_ok) {
              U_fac = IB_batch + static_cast<i64>(iw_loc) * body_elems;
              dev.copy(W_work, hw_ptr + 9, static_cast<std::size_t>(3LL * ng_body) * sizeof(c64));
            } else {
              if (is_static) {
                parallel_for(dev, body_elems, [=] __device__(i64 p) {
                  const i64 r = p % ng_body, c = p / ng_body;
                  const c64 v = Q_f64[(c + 3) * nrows + (r + 3)];
                  IB_work[p] = (r == c) ? c64{1.0 + v.re, 0.0} : v;
                });
                parallel_for(dev, 3LL * ng_body, [=] __device__(i64 p) {
                  const i64 a = p % 3, g = p / 3;
                  W_work[p] = Q_f64[(g + 3) * nrows + a];
                });
              } else {
                dev.copy(W_work, hw_ptr + 9, static_cast<std::size_t>(3LL * ng_body) * sizeof(c64));
              }
              LDFT_REQUIRE(dense_solver::potrf_batched(dev, IB_work, ng_body, 1) == 0,
                           "periodic G-space RPA: Cholesky failed for I + B at q = 0");
              U_fac = IB_work;
            }
            trsm_right_upper_batched(dev, U_fac, ng_body, ng_body, 0, W_work, 3, 3, 0, 1);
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
