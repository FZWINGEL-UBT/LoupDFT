// Layer 5 (derived): Native GPU Periodic Plane-Wave TenXC v7.1 engine — Bloch-ISDF,
// static screened exchange W_0 (SEX-1shot), LR-ph-Dyson (Full-PGG / exact-FFT PGG+UEG / Iso-PGG / dRPA)
// with neutral-X(iw) rALDA floor max(x, 0) in BOTH nspin=1 and nspin=2, and optional zero-sigma^2
// Periodic MR-OS-Ring.
#include "derived/periodic_dyson_v7.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#include "api/system.hpp"
#include "core/arena.hpp"
#include "core/constants.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "derived/periodic_rpa_gspace.hpp"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/isdf_solver.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
namespace {

using Index = std::array<int, 3>;

constexpr double kDegTol = 1.0e-3;

struct LebedevDir {
  double x, y, z, w;
};

// 13 inversion-unique directions of the 26-point octahedral Lebedev rule (exact up to L = 7).
constexpr std::array<LebedevDir, 13> kLebedev26 = {{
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

inline int shifted_code(const Index& k, const Index& q, int sgn, const Index& mesh) {
  int code = 0;
  for (int d = 0; d < 3; ++d) code = code * mesh[d] + ((k[d] + sgn * q[d]) % mesh[d] + mesh[d]) % mesh[d];
  return code;
}

inline int wrap_mod(int v, int n) {
  int r = v % n;
  return r < 0 ? r + n : r;
}

inline double log1p_minus_x_pos(double x) {
  if (x <= 0.0) return 0.0;
  if (x < 1.0e-4) return -x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
  return std::log1p(x) - x;
}

// Analytic coupling-constant integral f(x) = 1 - ln(1 + x) / x for x > -1 (smooth through x = 0).
LDFT_HD inline double dyson_f_signed(double x) {
  if (x <= -0.999999) x = -0.999999;
  if (fabs(x) < 1.0e-4) return x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
  return 1.0 - log1p(x) / x;
}

// Analytic coupling-constant integral f(x) = 1 - ln(1 + x) / x for rALDA-floored x = max(x_raw, 0) >= 0.
LDFT_HD inline double dyson_f_pos(double x) {
  if (x <= 0.0) return 0.0;
  return dyson_f_signed(x);
}

void make_freq_quadrature(int n, double omega0, std::vector<double>& omegas, std::vector<double>& weights) {
  LDFT_REQUIRE(n >= 4 && n <= 128, "periodic TenXC v7: nomega must be in [4, 128]");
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

void build_kmesh_tables(const PwBasis& basis, const Index& mesh,
                        std::vector<Index>& kpos, std::vector<int>& kslot, std::vector<int>& neg_q) {
  const int nk = basis.nk();
  kpos.assign(nk, Index{0, 0, 0});
  kslot.assign(nk, 0);
  neg_q.assign(nk, 0);
  const auto& kf = basis.kfrac();
  for (int k = 0; k < nk; ++k) {
    for (int d = 0; d < 3; ++d) {
      const int step = static_cast<int>(std::llround((kf[k][d] - kf[0][d]) * mesh[d]));
      kpos[k][d] = wrap_mod(step, mesh[d]);
    }
    const int code = (kpos[k][0] * mesh[1] + kpos[k][1]) * mesh[2] + kpos[k][2];
    kslot[code] = k;
  }
  for (int q = 0; q < nk; ++q) {
    const int c0 = wrap_mod(-kpos[q][0], mesh[0]);
    const int c1 = wrap_mod(-kpos[q][1], mesh[1]);
    const int c2 = wrap_mod(-kpos[q][2], mesh[2]);
    neg_q[q] = kslot[(c0 * mesh[1] + c1) * mesh[2] + c2];
  }
}

void symmetrize_herm_batched(Device& dev, c64* d_a, int n, int batch) {
  if (n <= 0 || batch <= 0) return;
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 idx) {
    const i64 b = idx / nn;
    const i64 loc = idx - b * nn;
    const i64 r = loc % n64;
    const i64 c = loc / n64;
    if (r < c) {
      const i64 j = b * nn + c + r * n64;
      const c64 v = (d_a[idx] + conj(d_a[j])) * 0.5;
      d_a[idx] = v;
      d_a[j] = conj(v);
    } else if (r == c) {
      d_a[idx] = c64{d_a[idx].re, 0.0};
    }
  });
}

void symmetrize_herm_one(Device& dev, c64* d_a, int n) { symmetrize_herm_batched(dev, d_a, n, 1); }

// Batched Hermitian PSD matrix square root out[b] = A[b]^{1/2} across all `batch` frequency matrices at once.
void psd_sqrt_herm_batched(Device& dev, int n, int batch, const c64* d_a, c64* d_out, double tol = 1.0e-13) {
  if (n <= 0 || batch <= 0) return;
  Arena& ar = dev.arena();
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  // Chunk if needed to stay comfortably within remaining arena headroom
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
  const std::size_t per_b = static_cast<std::size_t>(2 * nn) * sizeof(c64) +
                            static_cast<std::size_t>(n) * sizeof(double) + heev_workspace_bound(n, 1);
  const int chunk = std::max(1, std::min(batch, static_cast<int>(std::max<std::size_t>(1, (avail / 2) / std::max<std::size_t>(1, per_b)))));

  for (int b0 = 0; b0 < batch; b0 += chunk) {
    const int cb = std::min(chunk, batch - b0);
    ArenaScope sc(ar);
    c64* d_u = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_us = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    double* d_w = ar.alloc<double>(static_cast<i64>(cb) * n);
    dev.copy(d_u, d_a + static_cast<i64>(b0) * nn, static_cast<std::size_t>(cb) * nn * sizeof(c64));
    symmetrize_herm_batched(dev, d_u, n, cb);
    heev_batched(dev, d_u, n, d_w, cb, false);
    parallel_for(dev, static_cast<i64>(cb) * nn, [=] __device__(i64 idx) {
      const i64 b = idx / nn;
      const i64 loc = idx - b * nn;
      const i64 col = loc / n64;
      const double lmax = d_w[b * n64 + (n64 - 1)];
      const double cut = tol * (lmax > 1.0 ? lmax : 1.0);
      const double ev = d_w[b * n64 + col];
      const double s = (ev > cut) ? sqrt(sqrt(ev)) : 0.0;
      d_us[idx] = d_u[idx] * s;
    });
    c64* dst = d_out + static_cast<i64>(b0) * nn;
    gemm_batched(dev, 'N', 'C', n, n, n, c64{1.0, 0.0}, d_us, n, nn, d_us, n, nn, c64{0.0, 0.0}, dst, n, nn, cb);
    symmetrize_herm_batched(dev, dst, n, cb);
  }
}

void psd_sqrt_herm(Device& dev, int n, const c64* d_a, c64* d_out, double tol = 1.0e-13) {
  psd_sqrt_herm_batched(dev, n, 1, d_a, d_out, tol);
}

// Compute Hermitian PSD floor out = A_+ (eigenvalues clamped to >= 0; leaves d_a untouched).
void psd_floor_herm(Device& dev, int n, const c64* d_a, c64* d_out) {
  if (n <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 nn = static_cast<i64>(n) * n;
  c64* d_u = ar.alloc<c64>(nn);
  c64* d_us = ar.alloc<c64>(nn);
  double* d_w = ar.alloc<double>(n);
  dev.copy(d_u, d_a, static_cast<std::size_t>(nn) * sizeof(c64));
  symmetrize_herm_one(dev, d_u, n);
  heev_batched(dev, d_u, n, d_w, 1, false);
  const i64 n64 = n;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 col = idx / n64;
    const double ev = d_w[col];
    const double s = (ev > 0.0) ? sqrt(ev) : 0.0;
    d_us[idx] = d_u[idx] * s;
  });
  gemm_batched(dev, 'N', 'C', n, n, n, c64{1.0, 0.0}, d_us, n, 0, d_us, n, 0, c64{0.0, 0.0}, d_out, n, 0, 1);
  symmetrize_herm_one(dev, d_out, n);
}

// Compute out = V^{1/2} * M^{-1} * V^{1/2} where M is Hermitian PD (e.g. I + K^{1/2} Pi K^{1/2}).
void screened_w_from_pd(Device& dev, int n, const c64* d_m_pd, const c64* d_v_sqrt, c64* d_w_out) {
  if (n <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 nn = static_cast<i64>(n) * n;
  c64* d_m = ar.alloc<c64>(nn);
  dev.copy(d_m, d_m_pd, static_cast<std::size_t>(nn) * sizeof(c64));
  symmetrize_herm_one(dev, d_m, n);
  if (potrf_batched(dev, d_m, n, 1) == 0) {
    // M = R^H R (R upper triangular) => V^{1/2} M^{-1} V^{1/2} = (V^{1/2} R^{-1}) (V^{1/2} R^{-1})^H!
    c64* d_x = ar.alloc<c64>(nn);
    dev.copy(d_x, d_v_sqrt, static_cast<std::size_t>(nn) * sizeof(c64));
    trsm_right_upper_batched(dev, d_m, n, n, 0, d_x, n, n, 0, 1);
    gemm_batched(dev, 'N', 'C', n, n, n, c64{1.0, 0.0}, d_x, n, 0, d_x, n, 0, c64{0.0, 0.0}, d_w_out, n, 0, 1);
    symmetrize_herm_one(dev, d_w_out, n);
    return;
  }
  // Spectral fallback (exact if M is near-singular)
  dev.copy(d_m, d_m_pd, static_cast<std::size_t>(nn) * sizeof(c64));
  symmetrize_herm_one(dev, d_m, n);
  double* d_w = ar.alloc<double>(n);
  heev_batched(dev, d_m, n, d_w, 1, false);
  c64* d_x = ar.alloc<c64>(nn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_v_sqrt, n, 0, d_m, n, 0, c64{0.0, 0.0}, d_x, n, 0, 1);
  const i64 n64 = n;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 col = idx / n64;
    const double ev = fmax(d_w[col], 1.0e-12);
    d_x[idx] = d_x[idx] * rsqrt(ev);
  });
  gemm_batched(dev, 'N', 'C', n, n, n, c64{1.0, 0.0}, d_x, n, 0, d_x, n, 0, c64{0.0, 0.0}, d_w_out, n, 0, 1);
  symmetrize_herm_one(dev, d_w_out, n);
}

// Compute L_3x3 = Re(W * M^{-1} * W^H) where W is 3 x n (col-major, lda=3) and M is n x n Hermitian PD.
void wing_schur_3x3(Device& dev, int n, const c64* d_m_pd, const c64* d_w3, double out_3x3[3][3]) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) out_3x3[a][b] = 0.0;
  if (n <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 nn = static_cast<i64>(n) * n;
  c64* d_m = ar.alloc<c64>(nn);
  c64* d_x = ar.alloc<c64>(3LL * n);
  c64* d_l = ar.alloc<c64>(9);
  dev.copy(d_m, d_m_pd, static_cast<std::size_t>(nn) * sizeof(c64));
  symmetrize_herm_one(dev, d_m, n);
  if (potrf_batched(dev, d_m, n, 1) == 0) {
    dev.copy(d_x, d_w3, static_cast<std::size_t>(3 * n) * sizeof(c64));
    trsm_right_upper_batched(dev, d_m, n, n, 0, d_x, 3, 3, 0, 1);
    gemm_batched(dev, 'N', 'C', 3, 3, n, c64{1.0, 0.0}, d_x, 3, 0, d_x, 3, 0, c64{0.0, 0.0}, d_l, 3, 0, 1);
  } else {
    dev.copy(d_m, d_m_pd, static_cast<std::size_t>(nn) * sizeof(c64));
    symmetrize_herm_one(dev, d_m, n);
    double* d_ev = ar.alloc<double>(n);
    heev_batched(dev, d_m, n, d_ev, 1, false);
    gemm_batched(dev, 'N', 'N', 3, n, n, c64{1.0, 0.0}, d_w3, 3, 0, d_m, n, 0, c64{0.0, 0.0}, d_x, 3, 0, 1);
    parallel_for(dev, 3LL * n, [=] __device__(i64 idx) {
      const i64 col = idx / 3;
      const double ev = fmax(d_ev[col], 1.0e-12);
      d_x[idx] = d_x[idx] * rsqrt(ev);
    });
    gemm_batched(dev, 'N', 'C', 3, 3, n, c64{1.0, 0.0}, d_x, 3, 0, d_x, 3, 0, c64{0.0, 0.0}, d_l, 3, 0, 1);
  }
  c64 h_l[9];
  dev.download(h_l, d_l, 9 * sizeof(c64));
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) out_3x3[a][b] = 0.5 * (h_l[a + 3 * b].re + h_l[b + 3 * a].re);
}

// Project Hermitian n x n matrix d_pi orthogonal to unit real vector d_uhat:
//   Pi <- (I - u u^T) Pi (I - u u^T), eliminating G=0 ISDF leakage at q = 0!
void project_out_real_unit(Device& dev, int n, c64* d_pi, const c64* d_uhat) {
  if (n <= 0 || !d_uhat) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  c64* d_v = ar.alloc<c64>(n);
  gemm_batched(dev, 'N', 'N', n, 1, n, c64{1.0, 0.0}, d_pi, n, 0, d_uhat, n, 0, c64{0.0, 0.0}, d_v, n, 0, 1);
  const auto s_acc = reduce_sum<1>(dev, n, [=] __device__(i64 i, double* acc) {
    acc[0] += d_uhat[i].re * d_v[i].re + d_uhat[i].im * d_v[i].im;
  });
  const double s = s_acc[0];
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 r = idx % n64;
    const i64 c = idx / n64;
    const c64 ur = d_uhat[r];
    const c64 uc = conj(d_uhat[c]);
    const c64 vr = d_v[r];
    const c64 vc = conj(d_v[c]);
    d_pi[idx] = d_pi[idx] - vr * uc - ur * vc + (ur * uc) * s;
  });
  symmetrize_herm_one(dev, d_pi, n);
}

// Batched evaluation of neutral-X(iw) LR-ph-Dyson body correlation across ALL n_dyn frequencies at once:
//   sum_{iw} (-w_fac[iw]) * sum_r f_pos(max(x_r(iw), 0)) * (Q^H A Q)_{rr}
// Enforces neutral-X rALDA floor max(x, 0) directly on GPU in BOTH nspin=1 AND nspin=2!
double eval_dyson_body_batched_rks(Device& dev, int n, int n_dyn, const c64* d_pi_batch,
                                   const c64* d_v_mat, const c64* d_k1_mat,
                                   const std::vector<double>& w_fac) {
  if (n <= 0 || n_dyn <= 0) return 0.0;
  Arena& ar = dev.arena();
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
  const std::size_t per_b = static_cast<std::size_t>(4 * nn) * sizeof(c64) +
                            static_cast<std::size_t>(n + 1) * sizeof(double) + heev_workspace_bound(n, 1);
  const int chunk = std::max(1, std::min(n_dyn, static_cast<int>(std::max<std::size_t>(1, (avail / 2) / std::max<std::size_t>(1, per_b)))));

  double total = 0.0;
  for (int b0 = 0; b0 < n_dyn; b0 += chunk) {
    const int cb = std::min(chunk, n_dyn - b0);
    ArenaScope sc(ar);
    c64* d_psq = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_tmp = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_a = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_x = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    double* d_ev = ar.alloc<double>(static_cast<i64>(cb) * n);
    double* d_wf = ar.alloc<double>(cb);
    dev.upload(d_wf, w_fac.data() + b0, static_cast<std::size_t>(cb) * sizeof(double));

    psd_sqrt_herm_batched(dev, n, cb, d_pi_batch + static_cast<i64>(b0) * nn, d_psq);
    // A[b] = psq[b] * V * psq[b]
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_psq, n, nn, d_v_mat, n, 0, c64{0.0, 0.0}, d_tmp, n, nn, cb);
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_psq, n, nn, c64{0.0, 0.0}, d_a, n, nn, cb);
    symmetrize_herm_batched(dev, d_a, n, cb);

    // X[b] = psq[b] * K_1 * psq[b]
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_psq, n, nn, d_k1_mat, n, 0, c64{0.0, 0.0}, d_tmp, n, nn, cb);
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_psq, n, nn, c64{0.0, 0.0}, d_x, n, nn, cb);
    symmetrize_herm_batched(dev, d_x, n, cb);

    heev_batched(dev, d_x, n, d_ev, cb, false);
    // AQ[b] = A[b] * Q[b] (Q[b] is in d_x)
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_a, n, nn, d_x, n, nn, c64{0.0, 0.0}, d_tmp, n, nn, cb);

    const auto acc = reduce_sum<1>(dev, static_cast<i64>(cb) * nn, [=] __device__(i64 idx, double* out) {
      const i64 b = idx / nn;
      const i64 col = (idx - b * nn) / n64;
      const double fx = dyson_f_pos(fmax(d_ev[b * n64 + col], 0.0));
      if (fx > 0.0) {
        const c64 q = d_x[idx];
        const c64 aq = d_tmp[idx];
        out[0] += d_wf[b] * fx * (q.re * aq.re + q.im * aq.im);
      }
    });
    total -= acc[0];
  }
  return total;
}

double eval_dyson_body_batched_uks(Device& dev, int n, int n_dyn, const c64* d_pi_u_batch,
                                   const c64* d_pi_d_batch, const c64* d_v_sq,
                                   const c64* d_kuu, const c64* d_kud, const c64* d_kdd,
                                   const std::vector<double>& w_fac) {
  if (n <= 0 || n_dyn <= 0) return 0.0;
  Arena& ar = dev.arena();
  const int n2 = 2 * n;
  const i64 n64 = n;
  const i64 n2_64 = n2;
  const i64 nn = n64 * n64;
  const i64 n2n2 = n2_64 * n2_64;
  const i64 n2n = n2_64 * n64;
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
  const std::size_t per_b = static_cast<std::size_t>(4 * nn + n2n2 + 2 * n2n) * sizeof(c64) +
                            static_cast<std::size_t>(n2 + 1) * sizeof(double) + heev_workspace_bound(n2, 1);
  const int chunk = std::max(1, std::min(n_dyn, static_cast<int>(std::max<std::size_t>(1, (avail / 2) / std::max<std::size_t>(1, per_b)))));

  double total = 0.0;
  for (int b0 = 0; b0 < n_dyn; b0 += chunk) {
    const int cb = std::min(chunk, n_dyn - b0);
    ArenaScope sc(ar);
    c64* d_squ = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_sqd = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_tmp = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_blk = ar.alloc<c64>(static_cast<i64>(cb) * nn);
    c64* d_x2 = ar.alloc_zero<c64>(static_cast<i64>(cb) * n2n2);
    double* d_ev = ar.alloc<double>(static_cast<i64>(cb) * n2);
    double* d_wf = ar.alloc<double>(cb);
    dev.upload(d_wf, w_fac.data() + b0, static_cast<std::size_t>(cb) * sizeof(double));

    psd_sqrt_herm_batched(dev, n, cb, d_pi_u_batch + static_cast<i64>(b0) * nn, d_squ);
    psd_sqrt_herm_batched(dev, n, cb, d_pi_d_batch + static_cast<i64>(b0) * nn, d_sqd);

    // Block (0, 0): squ * K_uu * squ
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_squ, n, nn, d_kuu, n, 0, c64{0.0, 0.0}, d_tmp, n, nn, cb);
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_squ, n, nn, c64{0.0, 0.0}, d_blk, n, nn, cb);
    parallel_for(dev, static_cast<i64>(cb) * nn, [=] __device__(i64 idx) {
      const i64 b = idx / nn, loc = idx - b * nn;
      const i64 r = loc % n64, c = loc / n64;
      d_x2[b * n2n2 + r + c * n2_64] = d_blk[idx];
    });
    // Block (1, 1): sqd * K_dd * sqd
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_sqd, n, nn, d_kdd, n, 0, c64{0.0, 0.0}, d_tmp, n, nn, cb);
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_sqd, n, nn, c64{0.0, 0.0}, d_blk, n, nn, cb);
    parallel_for(dev, static_cast<i64>(cb) * nn, [=] __device__(i64 idx) {
      const i64 b = idx / nn, loc = idx - b * nn;
      const i64 r = loc % n64, c = loc / n64;
      d_x2[b * n2n2 + (r + n64) + (c + n64) * n2_64] = d_blk[idx];
    });
    // Block (0, 1): squ * K_ud * sqd, Block (1, 0): conjugate transpose
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_squ, n, nn, d_kud, n, 0, c64{0.0, 0.0}, d_tmp, n, nn, cb);
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_sqd, n, nn, c64{0.0, 0.0}, d_blk, n, nn, cb);
    parallel_for(dev, static_cast<i64>(cb) * nn, [=] __device__(i64 idx) {
      const i64 b = idx / nn, loc = idx - b * nn;
      const i64 r = loc % n64, c = loc / n64;
      const c64 v = d_blk[idx];
      d_x2[b * n2n2 + r + (c + n64) * n2_64] = v;
      d_x2[b * n2n2 + (c + n64) + r * n2_64] = conj(v);
    });
    symmetrize_herm_batched(dev, d_x2, n2, cb);

    heev_batched(dev, d_x2, n2, d_ev, cb, false);

    // L_v[b] = [squ[b] * V_sq; sqd[b] * V_sq] (2n x n), QL[b] = Q[b]^H * L_v[b] (2n x n)
    c64* d_lv = ar.alloc<c64>(static_cast<i64>(cb) * n2n);
    c64* d_ql = ar.alloc<c64>(static_cast<i64>(cb) * n2n);
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_squ, n, nn, d_v_sq, n, 0, c64{0.0, 0.0}, d_blk, n, nn, cb);
    parallel_for(dev, static_cast<i64>(cb) * nn, [=] __device__(i64 idx) {
      const i64 b = idx / nn, loc = idx - b * nn;
      const i64 r = loc % n64, c = loc / n64;
      d_lv[b * n2n + r + c * n2_64] = d_blk[idx];
    });
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_sqd, n, nn, d_v_sq, n, 0, c64{0.0, 0.0}, d_blk, n, nn, cb);
    parallel_for(dev, static_cast<i64>(cb) * nn, [=] __device__(i64 idx) {
      const i64 b = idx / nn, loc = idx - b * nn;
      const i64 r = loc % n64, c = loc / n64;
      d_lv[b * n2n + (r + n64) + c * n2_64] = d_blk[idx];
    });
    gemm_batched(dev, 'C', 'N', n2, n, n2, c64{1.0, 0.0}, d_x2, n2, n2n2, d_lv, n2, n2n, c64{0.0, 0.0}, d_ql, n2, n2n, cb);

    // Neutral-X(iw) rALDA floor max(x, xfloor) enforced directly on GPU in nspin=2
    // (default xfloor = 0.0; optional LOUPDFT_V7_UKS_XFLOOR in (-0.99, 0] probes spin-fluctuation modes).
    double uks_xfloor = 0.0;
    if (const char* env_xf = std::getenv("LOUPDFT_V7_UKS_XFLOOR")) {
      uks_xfloor = std::clamp(std::atof(env_xf), -0.99, 0.0);
    }
    const auto acc = reduce_sum<1>(dev, static_cast<i64>(cb) * n2n, [=] __device__(i64 idx, double* out) {
      const i64 b = idx / n2n;
      const i64 r = (idx - b * n2n) % n2_64;
      const double x_clamped = fmax(d_ev[b * n2_64 + r], uks_xfloor);
      const double fx = (uks_xfloor < 0.0) ? dyson_f_signed(x_clamped) : dyson_f_pos(x_clamped);
      if (fx != 0.0) out[0] += d_wf[b] * fx * norm2(d_ql[idx]);
    });
    total -= acc[0];
  }
  return total;
}

// Compute sum_i log1p_minus_x_pos(scale * eig_i(V_sq * Pi * V_sq)) (single-matrix eigvals fallback).
double eval_drpa_eig_sum(Device& dev, int n, const c64* d_v_sq, const c64* d_pi, double scale,
                         std::vector<double>* out_eigs = nullptr) {
  if (n <= 0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 nn = static_cast<i64>(n) * n;
  c64* d_tmp = ar.alloc<c64>(nn);
  c64* d_b = ar.alloc<c64>(nn);
  double* d_ev = ar.alloc<double>(n);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_v_sq, n, 0, d_pi, n, 0, c64{0.0, 0.0}, d_tmp, n, 0, 1);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, 0, d_v_sq, n, 0, c64{0.0, 0.0}, d_b, n, 0, 1);
  symmetrize_herm_one(dev, d_b, n);
  dense_solver::eigvals(dev, d_b, n, d_ev, false);
  std::vector<double> h_ev(n);
  dev.download(h_ev.data(), d_ev, static_cast<std::size_t>(n) * sizeof(double));
  if (out_eigs) *out_eigs = h_ev;
  double s = 0.0;
  for (double ev : h_ev) s += log1p_minus_x_pos(scale * ev);
  return s;
}

// Fast batched Cholesky evaluation of sum_b w_fac[b] * [log det(I + scale * V_sq * Pi[b] * V_sq) - scale * Tr(...)].
// Falls back to exact eigvals automatically if any matrix fails Cholesky!
double eval_drpa_batched_sum(Device& dev, int n, int n_dyn, const c64* d_v_sq, const c64* d_pi_batch,
                             double scale, const std::vector<double>& w_fac) {
  if (n <= 0 || n_dyn <= 0 || scale <= 0.0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  c64* d_tmp = ar.alloc<c64>(static_cast<i64>(n_dyn) * nn);
  c64* d_ib = ar.alloc<c64>(static_cast<i64>(n_dyn) * nn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_v_sq, n, 0, d_pi_batch, n, nn, c64{0.0, 0.0}, d_tmp, n, nn, n_dyn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{scale, 0.0}, d_tmp, n, nn, d_v_sq, n, 0, c64{0.0, 0.0}, d_ib, n, nn, n_dyn);
  symmetrize_herm_batched(dev, d_ib, n, n_dyn);

  double* d_wf = ar.alloc<double>(n_dyn);
  dev.upload(d_wf, w_fac.data(), static_cast<std::size_t>(n_dyn) * sizeof(double));
  const auto tr_acc = reduce_sum<1>(dev, static_cast<i64>(n_dyn) * n64, [=] __device__(i64 idx, double* out) {
    const i64 b = idx / n64;
    const i64 i = idx - b * n64;
    const i64 p = b * nn + i + i * n64;
    out[0] += d_wf[b] * d_ib[p].re;
    d_ib[p].re += 1.0;
  });
  if (potrf_batched(dev, d_ib, n, n_dyn) == 0) {
    const auto ld_acc = reduce_sum<1>(dev, static_cast<i64>(n_dyn) * n64, [=] __device__(i64 idx, double* out) {
      const i64 b = idx / n64;
      const i64 i = idx - b * n64;
      const double diag = d_ib[b * nn + i + i * n64].re;
      if (diag > 0.0) out[0] += d_wf[b] * (2.0 * log(diag));
    });
    return ld_acc[0] - tr_acc[0];
  }
  double total = 0.0;
  for (int iw = 0; iw < n_dyn; ++iw) {
    total += w_fac[iw] * eval_drpa_eig_sum(dev, n, d_v_sq, d_pi_batch + static_cast<i64>(iw) * nn, scale);
  }
  return total;
}

// Fast batched Cholesky evaluation of Periodic MR-OS-Ring across all n_dyn frequencies!
// Linear trace cancels identically: E_c^{MR-OS-Ring} = sum w * [log det(I + a B_tot) - log det(I + a B_u) - log det(I + a B_d)].
double eval_mr_ring_batched(Device& dev, int n, int n_dyn, int nspin, const c64* d_vmr_sq,
                            const c64* d_pi_u_batch, const c64* d_pi_d_batch, double alpha_mr,
                            const std::vector<double>& w_fac) {
  if (n <= 0 || n_dyn <= 0 || alpha_mr <= 0.0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  double* d_wf = ar.alloc<double>(n_dyn);
  dev.upload(d_wf, w_fac.data(), static_cast<std::size_t>(n_dyn) * sizeof(double));
  c64* d_tmp = ar.alloc<c64>(static_cast<i64>(n_dyn) * nn);
  c64* d_b1 = ar.alloc<c64>(static_cast<i64>(n_dyn) * nn);
  c64* d_ib = ar.alloc<c64>(static_cast<i64>(n_dyn) * nn);

  auto logdet_scaled = [&](const c64* d_b_base, double sc_val, bool& ok) -> double {
    parallel_for(dev, static_cast<i64>(n_dyn) * nn, [=] __device__(i64 idx) {
      const i64 loc = idx % nn;
      const i64 r = loc % n64, c = loc / n64;
      c64 v = d_b_base[idx] * sc_val;
      if (r == c) v.re += 1.0;
      d_ib[idx] = v;
    });
    if (potrf_batched(dev, d_ib, n, n_dyn) != 0) {
      ok = false;
      return 0.0;
    }
    const auto ld = reduce_sum<1>(dev, static_cast<i64>(n_dyn) * n64, [=] __device__(i64 idx, double* out) {
      const i64 b = idx / n64;
      const i64 i = idx - b * n64;
      const double diag = d_ib[b * nn + i + i * n64].re;
      if (diag > 0.0) out[0] += d_wf[b] * (2.0 * log(diag));
    });
    return ld[0];
  };

  if (nspin == 1) {
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_vmr_sq, n, 0, d_pi_u_batch, n, nn, c64{0.0, 0.0}, d_tmp, n, nn, n_dyn);
    gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_vmr_sq, n, 0, c64{0.0, 0.0}, d_b1, n, nn, n_dyn);
    symmetrize_herm_batched(dev, d_b1, n, n_dyn);
    bool ok = true;
    const double ld_tot = logdet_scaled(d_b1, alpha_mr, ok);
    const double ld_half = ok ? logdet_scaled(d_b1, 0.5 * alpha_mr, ok) : 0.0;
    if (ok) return ld_tot - 2.0 * ld_half;
    double total = 0.0;
    for (int iw = 0; iw < n_dyn; ++iw) {
      std::vector<double> ev_t;
      const double s_tot = eval_drpa_eig_sum(dev, n, d_vmr_sq, d_pi_u_batch + static_cast<i64>(iw) * nn, alpha_mr, &ev_t);
      double s_half = 0.0;
      for (double ev : ev_t) s_half += log1p_minus_x_pos(0.5 * alpha_mr * ev);
      total += w_fac[iw] * (s_tot - 2.0 * s_half);
    }
    return total;
  }

  c64* d_b2 = ar.alloc<c64>(static_cast<i64>(n_dyn) * nn);
  c64* d_bt = ar.alloc<c64>(static_cast<i64>(n_dyn) * nn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_vmr_sq, n, 0, d_pi_u_batch, n, nn, c64{0.0, 0.0}, d_tmp, n, nn, n_dyn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_vmr_sq, n, 0, c64{0.0, 0.0}, d_b1, n, nn, n_dyn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_vmr_sq, n, 0, d_pi_d_batch, n, nn, c64{0.0, 0.0}, d_tmp, n, nn, n_dyn);
  gemm_batched(dev, 'N', 'N', n, n, n, c64{1.0, 0.0}, d_tmp, n, nn, d_vmr_sq, n, 0, c64{0.0, 0.0}, d_b2, n, nn, n_dyn);
  symmetrize_herm_batched(dev, d_b1, n, n_dyn);
  symmetrize_herm_batched(dev, d_b2, n, n_dyn);
  parallel_for(dev, static_cast<i64>(n_dyn) * nn, [=] __device__(i64 i) { d_bt[i] = d_b1[i] + d_b2[i]; });
  bool ok = true;
  const double ld_t = logdet_scaled(d_bt, alpha_mr, ok);
  const double ld_u = ok ? logdet_scaled(d_b1, alpha_mr, ok) : 0.0;
  const double ld_d = ok ? logdet_scaled(d_b2, alpha_mr, ok) : 0.0;
  if (ok) return ld_t - ld_u - ld_d;

  double total = 0.0;
  c64* d_pi_tot_one = ar.alloc<c64>(nn);
  for (int iw = 0; iw < n_dyn; ++iw) {
    const c64* pu = d_pi_u_batch + static_cast<i64>(iw) * nn;
    const c64* pd = d_pi_d_batch + static_cast<i64>(iw) * nn;
    parallel_for(dev, nn, [=] __device__(i64 i) { d_pi_tot_one[i] = pu[i] + pd[i]; });
    const double s_tot = eval_drpa_eig_sum(dev, n, d_vmr_sq, d_pi_tot_one, alpha_mr);
    const double s_u = eval_drpa_eig_sum(dev, n, d_vmr_sq, pu, alpha_mr);
    const double s_d = eval_drpa_eig_sum(dev, n, d_vmr_sq, pd, alpha_mr);
    total += w_fac[iw] * (s_tot - s_u - s_d);
  }
  return total;
}

// Clean HIP-portable block max reduction (zero warp intrinsics).
__global__ LDFT_HIP_BOUNDS(256) void max_pos_kernel(i64 n, const double* __restrict__ x,
                                                    double* __restrict__ blk_max) {
  __shared__ double sh[256];
  double best = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * 256;
  for (i64 i = static_cast<i64>(blockIdx.x) * 256 + threadIdx.x; i < n; i += stride) {
    const double v = x[i];
    if (v > best) best = v;
  }
  sh[threadIdx.x] = best;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s && sh[threadIdx.x + s] > sh[threadIdx.x]) sh[threadIdx.x] = sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) blk_max[blockIdx.x] = sh[0];
}

double gpu_max_pos(Device& dev, i64 n, const double* d_x) {
  if (n <= 0) return 0.0;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int nblk = static_cast<int>(std::min<i64>(256, (n + 255) / 256));
  double* d_bm = ar.alloc<double>(nblk);
  max_pos_kernel<<<nblk, 256, 0, dev.stream()>>>(n, d_x, d_bm);
  LDFT_CUDA(gpuGetLastError());
  std::vector<double> h_bm(nblk);
  dev.download(h_bm.data(), d_bm, static_cast<std::size_t>(nblk) * sizeof(double));
  double best = 0.0;
  for (double v : h_bm) best = std::max(best, v);
  return best;
}

void compute_iso_and_ueg_fields(Device& dev, int nspin, i64 nfft,
                                const double* d_rho, const double* d_grad, const double* d_tau,
                                double omega_lo, double c_s,
                                double* d_w_pgg, double* d_f_ueg,
                                double w_pgg_mean[2]) {
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  double* d_z_raw = ar.alloc<double>(static_cast<i64>(nspin) * nfft);
  w_pgg_mean[0] = w_pgg_mean[1] = 0.0;

  for (int sp = 0; sp < nspin; ++sp) {
    const double* rho_s = d_rho + sp * nfft;
    const double* grad_s = d_grad + sp * 3 * nfft;
    const double* tau_s = d_tau + sp * nfft;
    double* z2_s = d_z_raw + sp * nfft;
    double* wp_s = d_w_pgg + sp * nfft;

    const auto sums = reduce_sum<2>(dev, nfft, [=] __device__(i64 i, double* acc) {
      const double rv = fmax(rho_s[i], 0.0);
      const double gx = grad_s[i], gy = grad_s[nfft + i], gz = grad_s[2 * nfft + i];
      const double sig = gx * gx + gy * gy + gz * gz;
      const double tau_w = (rv > 1.0e-25) ? (sig / (8.0 * rv)) : 0.0;
      const double tau_eff = fmax(tau_s[i], tau_w);
      const double z = (tau_eff > 1.0e-25) ? fmin(fmax(tau_w / tau_eff, 0.0), 1.0) : 1.0;
      const double z2 = z * z;
      z2_s[i] = z2;
      acc[0] += rv;
      acc[1] += rv * z2;
    });
    const double r_sum = sums[0];
    if (r_sum > 1.0e-12) {
      const double z2_avg = sums[1] / r_sum;
      const double r_max = gpu_max_pos(dev, nfft, rho_s);
      const double eps_r = 1.0e-8 * r_max + 1.0e-30;
      const auto wsum = reduce_sum<1>(dev, nfft, [=] __device__(i64 i, double* acc) {
        const double rv = fmax(rho_s[i], 0.0);
        const double s_rho = rv / (rv + eps_r);
        const double w = s_rho * z2_s[i] + (1.0 - s_rho) * z2_avg;
        wp_s[i] = w;
        acc[0] += w;
      });
      w_pgg_mean[sp] = wsum[0] / static_cast<double>(nfft);
    } else {
      parallel_for(dev, nfft, [=] __device__(i64 i) { wp_s[i] = 1.0; });
      w_pgg_mean[sp] = 1.0;
    }
  }

  constexpr double kRsC = 0.62035049089940001667;
  constexpr double kSDenom = 4.0 * 9.5707798374837794;  // 4 * (3 pi^2)^(2/3)
  parallel_for(dev, nfft, [=] __device__(i64 i) {
    double ra = 0.0, rb = 0.0, rtot = 0.0, sig_t = 0.0, z_tot2 = 0.0;
    if (nspin == 1) {
      rtot = fmax(d_rho[i], 0.0);
      ra = 0.5 * rtot;
      rb = 0.5 * rtot;
      const double gx = d_grad[i], gy = d_grad[nfft + i], gz = d_grad[2 * nfft + i];
      sig_t = gx * gx + gy * gy + gz * gz;
      z_tot2 = d_z_raw[i];
    } else {
      ra = fmax(d_rho[i], 0.0);
      rb = fmax(d_rho[nfft + i], 0.0);
      rtot = ra + rb;
      const double gx = d_grad[i] + d_grad[3 * nfft + i];
      const double gy = d_grad[nfft + i] + d_grad[4 * nfft + i];
      const double gz = d_grad[2 * nfft + i] + d_grad[5 * nfft + i];
      sig_t = gx * gx + gy * gy + gz * gz;
      const double tau_wt = (rtot > 1.0e-25) ? (sig_t / (8.0 * rtot)) : 0.0;
      const double tau_t = fmax(d_tau[i] + d_tau[nfft + i], tau_wt);
      const double zt = (tau_t > 1.0e-25) ? fmin(fmax(tau_wt / tau_t, 0.0), 1.0) : 1.0;
      z_tot2 = zt * zt;
    }
    if (rtot <= 1.0e-14) {
      d_f_ueg[i] = 0.0;
      return;
    }
    const double r13 = cbrt(rtot);
    const double rs = fmin(fmax(kRsC / r13, 0.05), 50.0);
    const double zeta = fmin(fmax((ra - rb) / rtot, -1.0), 1.0);
    const double f_plus = v7_ueg::f_xc_lr_ueg(rs, zeta, omega_lo);
    const double r83 = rtot * rtot * r13 * r13;
    const double s2 = (rtot > 1.0e-16) ? fmin(sig_t / (kSDenom * r83), 1.0e6) : 1.0e6;
    const double gd_base = 1.0 + c_s * s2;
    const double grad_damp = 1.0 / (gd_base * gd_base);
    const double vf = rtot / (rtot + 1.0e-5);
    d_f_ueg[i] = (1.0 - z_tot2) * grad_damp * (vf * vf) * f_plus;
  });
}

// Build exact Hermitian Toeplitz matrix F_{g, g'} = (1/nfft) sum_r field(r) e^{-i(G_g - G_{g'}).r}
// via ONE GPU real-to-complex 3D FFT (Fft3d::forward_real) + 1 gather kernel!
void build_field_toeplitz_gpu(Device& dev, Fft3d& fft, const double* d_field_r,
                              const i32* d_miller, int ng, c64* d_mat) {
  if (ng <= 0) return;
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int n1 = fft.n1(), n2 = fft.n2(), n3 = fft.n3();
  const int n3h = n3 / 2 + 1;
  const i64 nfft = fft.size();
  const i64 nhalf = fft.half_size();
  const double inv_nf = 1.0 / static_cast<double>(nfft);

  double* d_in = ar.alloc<double>(nfft);
  dev.copy(d_in, d_field_r, static_cast<std::size_t>(nfft) * sizeof(double));
  c64* d_fg = ar.alloc<c64>(nhalf);
  fft.forward_real(d_in, d_fg, 1);

  const i64 ng64 = ng;
  parallel_for(dev, ng64 * ng64, [=] __device__(i64 idx) {
    const i64 g1 = idx % ng64;
    const i64 g2 = idx / ng64;
    const int d0 = d_miller[3 * g1 + 0] - d_miller[3 * g2 + 0];
    const int d1 = d_miller[3 * g1 + 1] - d_miller[3 * g2 + 1];
    const int d2 = d_miller[3 * g1 + 2] - d_miller[3 * g2 + 2];
    int i0 = d0 % n1;
    if (i0 < 0) i0 += n1;
    int i1 = d1 % n2;
    if (i1 < 0) i1 += n2;
    int i2 = d2 % n3;
    if (i2 < 0) i2 += n3;
    c64 val;
    if (i2 <= n3 / 2) {
      val = d_fg[(static_cast<i64>(i0) * n2 + i1) * n3h + i2];
    } else {
      const int j0 = (i0 == 0) ? 0 : (n1 - i0);
      const int j1 = (i1 == 0) ? 0 : (n2 - i1);
      const int j2 = n3 - i2;
      val = conj(d_fg[(static_cast<i64>(j0) * n2 + j1) * n3h + j2]);
    }
    d_mat[idx] = val * inv_nf;
  });
  symmetrize_herm_one(dev, d_mat, ng);
}

struct LrSphereV7 {
  std::vector<i32> miller;   // [3 * ng]
  std::vector<double> p2;    // [ng]
  std::vector<double> v_lr;  // [ng]
  int ng() const { return static_cast<int>(p2.size()); }
};

LrSphereV7 build_lr_sphere_v7(const Lattice& lat, const Lattice& sphere_lat,
                              const Vec3& q_frac, double omega, double pcut) {
  LrSphereV7 sp;
  const Mat3 A_s = sphere_lat.a(), B_s = sphere_lat.b(), B = lat.b();
  int lim[3];
  for (int d = 0; d < 3; ++d) {
    const Vec3 row{{A_s.m[d][0], A_s.m[d][1], A_s.m[d][2]}};
    lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi)) + 1;
  }
  const double pcut2 = pcut * pcut;
  const double inv_4w2 = (omega > 0.0) ? (0.25 / (omega * omega)) : 0.0;
  for (int m0 = -lim[0]; m0 <= lim[0]; ++m0)
    for (int m1 = -lim[1]; m1 <= lim[1]; ++m1)
      for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
        const Vec3 mq{{m0 + q_frac[0], m1 + q_frac[1], m2 + q_frac[2]}};
        const Vec3 p_s = vecmat(mq, B_s);
        const double p2_s = dot(p_s, p_s);
        if (p2_s < 1.0e-14 || p2_s > pcut2) continue;
        const Vec3 p = vecmat(mq, B);
        const double p2 = dot(p, p);
        if (p2 < 1.0e-14) continue;
        sp.miller.push_back(m0);
        sp.miller.push_back(m1);
        sp.miller.push_back(m2);
        sp.p2.push_back(p2);
        sp.v_lr.push_back((kFourPi / p2) * std::exp(-inv_4w2 * p2));
      }
  return sp;
}

// Compute exact Marzari-Vanderbilt / Resta quantum metric tensor Omega_{ab} for LR-EXX quadrupole
// (matching periodic_rpa_gspace.cu:1103-1305 bit-for-bit!).
void compute_quantum_metric_v7(System& s, const PwBasis& full, const c64* psi_full, const double* occ,
                               const Index& mesh, const std::vector<Index>& pos,
                               const std::vector<int>& slot, bool is_metal,
                               double qmetric[3][3]) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) qmetric[a][b] = 0.0;

  Device& dev = *s.dev;
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nb = s.nbands;
  const double g_s = 2.0 / static_cast<double>(nspin);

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
          if (b != cnt) integer_insulator = false;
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
  if (nqm_sp[0] == 0 && (nspin < 2 || nqm_sp[1] == 0)) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int npw = full.npw_pad();
  const i64 sw_f = static_cast<i64>(nb) * npw;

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

  const Lattice sphere_lat_qm = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
  const Mat3& Bmat = sphere_lat_qm.b();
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
  i32* d_map = ar.alloc<i32>(static_cast<i64>(nk) * npw);
  i32* d_kp = ar.alloc<i32>(nk);
  c64* shifted = ar.alloc<c64>(static_cast<i64>(nk) * no_max * npw);
  c64* M_ov = ar.alloc<c64>(static_cast<i64>(nk) * no_max * no_max);
  c64* G_ov = integer_insulator ? ar.alloc<c64>(static_cast<i64>(nk) * no_max * no_max) : nullptr;
  double* d_lam = integer_insulator ? ar.alloc<double>(static_cast<i64>(nk) * no_max) : nullptr;
  std::vector<i32> h_map(static_cast<std::size_t>(nk) * npw);
  std::vector<i32> h_kp(nk);
  std::vector<double> h_lam(integer_insulator ? static_cast<std::size_t>(nk) * no_max : 0);
  std::vector<c64> h_M(integer_insulator ? 0 : static_cast<std::size_t>(nk) * no_max * no_max);

  double y_step[6] = {};
  for (int d = 0; d < 6; ++d) {
    std::fill(h_map.begin(), h_map.end(), -1);
    for (int k = 0; k < nk; ++k) {
      Index pkp{};
      for (int c = 0; c < 3; ++c) pkp[c] = wrap_mod(pos[k][c] + steps[d][c], mesh[c]);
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
      const i64 s_sh = static_cast<i64>(no) * npw;
      const i64 sg = static_cast<i64>(no) * no;
      parallel_for(dev, static_cast<i64>(nk) * s_sh, [=] __device__(i64 i) {
        const i64 k = i / s_sh;
        const i64 rem = i - k * s_sh;
        const i64 b = rem / npw;
        const i64 g = rem - b * npw;
        const i32 gp = d_map[k * npw + g];
        shifted[i] = (gp >= 0) ? psi_sp[static_cast<i64>(d_kp[k]) * sw_f + b * npw + gp] : c64{0.0, 0.0};
      });
      gemm_batched(dev, 'C', 'N', no, no, npw, c64{1.0, 0.0},
                   psi_sp, npw, sw_f, shifted, npw, s_sh, c64{0.0, 0.0}, M_ov, no, sg, nk);
      if (integer_insulator) {
        gemm_batched(dev, 'C', 'N', no, no, no, c64{1.0, 0.0},
                     M_ov, no, sg, M_ov, no, sg, c64{0.0, 0.0}, G_ov, no, sg, nk);
        heev_batched(dev, G_ov, no, d_lam, nk, false);
        dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(nk) * no * sizeof(double));
        double sum_d = 0.0;
        for (int k = 0; k < nk; ++k) {
          for (int i = 0; i < no; ++i) {
            const double lam = std::clamp(h_lam[static_cast<std::size_t>(k) * no + i], 1.0e-14, 1.0);
            sum_d += -std::log(lam);
          }
        }
        y_step[d] += (g_s / static_cast<double>(nk)) * sum_d;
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
      qmetric[a][b] = inv_4pi2 * acc;
    }
}

// Build exact periodic Full-PGG Bloch-ISDF exchange kernel F_pgg[sp][q_idx][nmu x nmu] on GPU
// using 3D k-FFT (isdf_kmesh_fft3d) matching loup_parquet_pw.py::_build_full_pgg_isdf_q!
void build_full_pgg_isdf_q_gpu(Device& dev, const PeriodicIsdfV7& isdf,
                               const c64* d_phi_cur_mu, const double* occ,
                               const std::vector<c64>& V_lr_q,
                               std::vector<std::vector<c64>>& F_pgg_out,
                               double gx_means[2]) {
  const int nspin = isdf.nspin;
  const int nk = isdf.nk;
  const int nb = isdf.nb;
  const int nmu = isdf.nmu;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const i64 mm = static_cast<i64>(nmu) * nmu;

  F_pgg_out.assign(nspin, std::vector<c64>(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0}));
  gx_means[0] = gx_means[1] = 0.0;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Pack V_lr_q into 3D k-mesh [mm][nk] (nk fastest) and transform to R-space: V_lr_R = (1/nk) ifft(V_lr_q)
  c64* d_v_mesh = ar.alloc<c64>(mm * nk);
  {
    std::vector<c64> h_v_mesh(static_cast<std::size_t>(mm) * nk);
    for (int qi = 0; qi < nk; ++qi) {
      const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
      const c64* src = V_lr_q.data() + static_cast<std::size_t>(qi) * mm;
      for (i64 p = 0; p < mm; ++p) h_v_mesh[static_cast<std::size_t>(p) * nk + code] = src[p];
    }
    dev.upload(d_v_mesh, h_v_mesh.data(), h_v_mesh.size() * sizeof(c64));
  }
  if (nk > 1) {
    isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_v_mesh);
    const double inv_nk = 1.0 / static_cast<double>(nk);
    parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_v_mesh[i] = d_v_mesh[i] * inv_nk; });
  }

  c64* d_g_mesh = ar.alloc<c64>(mm * nk);
  c64* d_gk = ar.alloc<c64>(mm);
  c64* d_phi_sc = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
  double* d_sf = ar.alloc<double>(nb);
  double* d_rho_mu = ar.alloc<double>(nmu);

  for (int sp = 0; sp < nspin; ++sp) {
    bool has_occ = false;
    dev.zero(d_g_mesh, static_cast<std::size_t>(mm * nk) * sizeof(c64));
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      std::vector<double> h_sf(nb, 0.0);
      bool k_occ = false;
      for (int b = 0; b < nb; ++b) {
        const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
        if (f > 1.0e-12) {
          h_sf[b] = std::sqrt(f);
          k_occ = true;
          has_occ = true;
        }
      }
      if (!k_occ) continue;
      dev.upload(d_sf, h_sf.data(), static_cast<std::size_t>(nb) * sizeof(double));
      const c64* phi_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
      const i64 nmu64 = nmu;
      parallel_for(dev, nmu64 * nb, [=] __device__(i64 idx) {
        const i64 b = idx / nmu64;
        d_phi_sc[idx] = phi_k[idx] * d_sf[b];
      });
      gemm_batched(dev, 'N', 'C', nmu, nmu, nb, c64{1.0, 0.0},
                   d_phi_sc, nmu, 0, d_phi_sc, nmu, 0, c64{0.0, 0.0}, d_gk, nmu, 0, 1);
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_g_mesh[p * nk + code] = d_gk[p]; });
    }

    if (!has_occ) {
      // Empty spin channel (e.g. spin-down of 1-e H atom): exact 1-e limit g_x = 1 -> F_pgg = -V_lr_q
      for (std::size_t i = 0; i < V_lr_q.size(); ++i) F_pgg_out[sp][i] = c64{-V_lr_q[i].re, -V_lr_q[i].im};
      gx_means[sp] = 1.0;
      continue;
    }

    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_g_mesh);
      const double inv_nk = 1.0 / static_cast<double>(nk);
      parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_g_mesh[i] = d_g_mesh[i] * inv_nk; });
    }

    // Extract rho_mu[mu] = max(0, Re(gamma_R(R=0, mu, mu)))
    const i64 nmu64 = nmu;
    parallel_for(dev, nmu64, [=] __device__(i64 mu) {
      const double rv = d_g_mesh[(mu + mu * nmu64) * nk + 0].re;
      d_rho_mu[mu] = (rv > 0.0) ? rv : 0.0;
    });
    const double r_max = gpu_max_pos(dev, nmu, d_rho_mu);
    const double den_cut = 1.0e-26 * std::max(r_max * r_max, 1.0e-16);

    // Compute density-weighted mean gx_bar at R = 0 AND form F_R = -g_x * V_lr_R in place inside d_g_mesh!
    const auto gbar_acc = reduce_sum<2>(dev, mm, [=] __device__(i64 p, double* acc) {
      const i64 mu = p % nmu64;
      const i64 nu = p / nmu64;
      const double w = d_rho_mu[mu] * d_rho_mu[nu];
      if (w > den_cut) {
        const double g0 = fmin(1.0, norm2(d_g_mesh[p * nk + 0]) / w);
        acc[0] += w;
        acc[1] += w * g0;
      }
    });
    gx_means[sp] = (gbar_acc[0] > 1.0e-24) ? std::clamp(gbar_acc[1] / gbar_acc[0], 0.0, 1.0) : 0.0;

    parallel_for(dev, mm * nk, [=] __device__(i64 t) {
      const i64 p = t / nk;
      const i64 mu = p % nmu64;
      const i64 nu = p / nmu64;
      const double denom = d_rho_mu[mu] * d_rho_mu[nu];
      double gx = 0.0;
      if (denom > den_cut) {
        gx = fmin(1.0, norm2(d_g_mesh[t]) / denom);
      }
      d_g_mesh[t] = d_v_mesh[t] * (-gx);
    });

    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_g_mesh);
    }

    std::vector<c64> h_f_mesh(static_cast<std::size_t>(mm) * nk);
    dev.download(h_f_mesh.data(), d_g_mesh, h_f_mesh.size() * sizeof(c64));
    for (int qi = 0; qi < nk; ++qi) {
      const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
      c64* dst = F_pgg_out[sp].data() + static_cast<std::size_t>(qi) * mm;
      for (int c = 0; c < nmu; ++c) {
        for (int r = 0; r <= c; ++r) {
          const c64 v1 = h_f_mesh[static_cast<std::size_t>(r + c * nmu) * nk + code];
          const c64 v2 = h_f_mesh[static_cast<std::size_t>(c + r * nmu) * nk + code];
          if (r == c) {
            dst[r + c * nmu] = c64{0.5 * (v1.re + v2.re), 0.0};
          } else {
            const c64 avg{0.5 * (v1.re + v2.re), 0.5 * (v1.im - v2.im)};
            dst[r + c * nmu] = avg;
            dst[c + r * nmu] = conj(avg);
          }
        }
      }
    }
  }
}

}  // namespace

// =============================================================================
// 0. Runtime-Verified Crystal IBZ Symmetry & IBZ Velocity Unfolding (4B)
// =============================================================================

namespace {

struct GridSymOp {
  int m[3][3];
  int t[3];
};

bool make_grid_symop(const SymOp& op, const std::array<int, 3>& dims, GridSymOp& out) {
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      if ((op.w[a][b] * dims[a]) % dims[b] != 0) return false;
      out.m[a][b] = (op.w[a][b] * dims[a]) / dims[b];
    }
    const double ts = op.t[a] * static_cast<double>(dims[a]);
    const long long ti = std::llround(ts);
    if (std::abs(ts - static_cast<double>(ti)) > 1.0e-5) return false;
    out.t[a] = wrap_mod(static_cast<int>(ti), dims[a]);
  }
  return true;
}

inline int apply_grid_symop(const GridSymOp& g, const std::array<int, 3>& dims, int i0, int i1, int i2) {
  const int j0 = wrap_mod(g.m[0][0] * i0 + g.m[0][1] * i1 + g.m[0][2] * i2 + g.t[0], dims[0]);
  const int j1 = wrap_mod(g.m[1][0] * i0 + g.m[1][1] * i1 + g.m[1][2] * i2 + g.t[1], dims[1]);
  const int j2 = wrap_mod(g.m[2][0] * i0 + g.m[2][1] * i1 + g.m[2][2] * i2 + g.t[2], dims[2]);
  return (j0 * dims[1] + j1) * dims[2] + j2;
}

inline bool kfrac_equal_mod1(const Vec3& a, const Vec3& b, double tol = 1.0e-6) {
  for (int d = 0; d < 3; ++d) {
    const double diff = a[d] - b[d];
    if (std::abs(diff - std::round(diff)) > tol) return false;
  }
  return true;
}

inline Vec3 apply_recip_k(const std::array<std::array<int, 3>, 3>& R, const Vec3& k, int sgn) {
  Vec3 out{{0.0, 0.0, 0.0}};
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) out[a] += static_cast<double>(sgn * R[a][b]) * k[b];
  return out;
}

// Star-symmetrized CVT anchor point selection on the FFT grid: selects whole crystal orbits under
// `bz_sym.ops` so the anchor set `{r_mu}` is strictly equivariant (r_{pi_s(mu)} = s(r_mu) mod Z^3).
// Returns selected orbit representatives (grid indices) and fills `idx_mu` (sorted) + `rep_of_mu` / `orbit_sz_of_rep`.
bool select_star_isdf_points(const Lattice& lat, const std::array<int, 3>& dims,
                             const std::vector<double>& h_weight,
                             const PeriodicBzSymmetryV7& bz_sym, int nmu_req,
                             std::vector<int>& out_idx_mu,
                             std::vector<int>& out_rep_grid,
                             std::vector<int>& out_rep_orbit_sz,
                             std::vector<GridSymOp>& out_grid_ops) {
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
  const int nfft = n1 * n2 * n3;
  const int nops = static_cast<int>(bz_sym.ops.size());
  if (nops <= 1 || nmu_req <= 0 || nfft <= 0) return false;

  out_grid_ops.resize(nops);
  for (int o = 0; o < nops; ++o) {
    if (!make_grid_symop(bz_sym.ops[o], dims, out_grid_ops[o])) return false;
  }

  // Partition [0, nfft) into disjoint crystal orbits
  std::vector<int> orb_id(nfft, -1);
  std::vector<int> orb_rep;
  std::vector<int> orb_off;
  std::vector<int> orb_mem;
  std::vector<double> orb_w;
  orb_rep.reserve(static_cast<std::size_t>(nfft / std::max(1, nops) + 64));
  orb_off.reserve(static_cast<std::size_t>(nfft / std::max(1, nops) + 65));
  orb_mem.reserve(nfft);
  orb_w.reserve(static_cast<std::size_t>(nfft / std::max(1, nops) + 64));
  orb_off.push_back(0);

  std::vector<int> tmp_mem;
  tmp_mem.reserve(nops);
  for (int r = 0; r < nfft; ++r) {
    if (orb_id[r] >= 0) continue;
    const int i2 = r % n3;
    const int t = r / n3;
    const int i1 = t % n2;
    const int i0 = t / n2;
    const int oid = static_cast<int>(orb_rep.size());
    tmp_mem.clear();
    double wsum = 0.0;
    for (int o = 0; o < nops; ++o) {
      const int r2 = apply_grid_symop(out_grid_ops[o], dims, i0, i1, i2);
      if (orb_id[r2] < 0) {
        orb_id[r2] = oid;
        tmp_mem.push_back(r2);
        wsum += h_weight[r2];
      }
    }
    orb_rep.push_back(r);
    orb_mem.insert(orb_mem.end(), tmp_mem.begin(), tmp_mem.end());
    orb_off.push_back(static_cast<int>(orb_mem.size()));
    orb_w.push_back(wsum);
  }
  const int norb = static_cast<int>(orb_rep.size());
  if (norb == 0) return false;

  const Mat3 A = lat.a();
  auto grid_to_frac = [&](int r, double f[3]) {
    const int i2 = r % n3;
    const int t = r / n3;
    const int i1 = t % n2;
    const int i0 = t / n2;
    f[0] = static_cast<double>(i0) / static_cast<double>(n1);
    f[1] = static_cast<double>(i1) / static_cast<double>(n2);
    f[2] = static_cast<double>(i2) / static_cast<double>(n3);
  };
  auto pbc_dist2 = [&](const double fa[3], const double fb[3]) -> double {
    double df[3];
    for (int d = 0; d < 3; ++d) {
      double x = fa[d] - fb[d];
      x -= std::round(x);
      df[d] = x;
    }
    const double cx = df[0] * A.m[0][0] + df[1] * A.m[1][0] + df[2] * A.m[2][0];
    const double cy = df[0] * A.m[0][1] + df[1] * A.m[1][1] + df[2] * A.m[2][1];
    const double cz = df[0] * A.m[0][2] + df[1] * A.m[1][2] + df[2] * A.m[2][2];
    return cx * cx + cy * cy + cz * cz;
  };

  // Precompute fractional coordinates of orbit representatives
  std::vector<double> rep_frac(static_cast<std::size_t>(norb) * 3);
  for (int o = 0; o < norb; ++o) grid_to_frac(orb_rep[o], &rep_frac[3 * o]);

  const int nmu_cap = std::min(nfft, std::max(nmu_req + nops, std::min(840, nmu_req + 64)));
  std::vector<int> sel_orbs;
  std::vector<char> chosen(norb, 0);
  std::vector<double> min_d2(norb, std::numeric_limits<double>::infinity());
  int total_pts = 0;

  auto add_orbit = [&](int oid) {
    chosen[oid] = 1;
    sel_orbs.push_back(oid);
    const int b0 = orb_off[oid], b1 = orb_off[oid + 1];
    total_pts += (b1 - b0);
    // Update exact quotient-orbifold minimum squared distance from every orbit rep to the newly added star
    std::vector<double> star_f(static_cast<std::size_t>(b1 - b0) * 3);
    for (int j = b0; j < b1; ++j) grid_to_frac(orb_mem[j], &star_f[static_cast<std::size_t>(j - b0) * 3]);
    const int ssz = b1 - b0;
    for (int o = 0; o < norb; ++o) {
      if (chosen[o]) {
        min_d2[o] = 0.0;
        continue;
      }
      const double* fo = &rep_frac[3 * o];
      double best = min_d2[o];
      for (int j = 0; j < ssz; ++j) {
        const double d2 = pbc_dist2(fo, &star_f[3 * j]);
        if (d2 < best) best = d2;
      }
      min_d2[o] = best;
    }
  };

  // Seed 0: highest single-point density orbit that fits inside nmu_cap
  int first_oid = -1;
  double best_w = -1.0;
  for (int o = 0; o < norb; ++o) {
    const int sz = orb_off[o + 1] - orb_off[o];
    const double wpt = orb_w[o] / static_cast<double>(sz);
    if (sz <= nmu_cap && wpt > best_w) {
      best_w = wpt;
      first_oid = o;
    }
  }
  if (first_oid < 0) return false;
  add_orbit(first_oid);

  // Greedy weighted farthest-star seeding in quotient orbifold until total_pts >= nmu_req
  while (total_pts < nmu_req) {
    int best_o = -1;
    double best_score = -1.0;
    for (int o = 0; o < norb; ++o) {
      if (chosen[o]) continue;
      const int sz = orb_off[o + 1] - orb_off[o];
      if (total_pts + sz > nmu_cap) continue;
      const double score = (orb_w[o] / static_cast<double>(sz)) * min_d2[o];
      if (score > best_score) {
        best_score = score;
        best_o = o;
      }
    }
    if (best_o < 0) break;
    add_orbit(best_o);
  }
  if (sel_orbs.empty() || total_pts <= 0) return false;

  // Equivariant Lloyd / CVT refinement (15 iterations in the quotient orbifold, O(norb * nmu) ~ ms)
  // Moves each orbit representative to the weighted periodic Voronoi centroid of its fundamental-domain cell!
  {
    std::vector<std::array<std::array<int, 3>, 3>> inv_w(nops);
    std::vector<std::array<double, 3>> inv_t(nops);
    bool inv_ok = true;
    for (int o = 0; o < nops; ++o) {
      const auto& w = bz_sym.ops[o].w;
      const int det = w[0][0] * (w[1][1] * w[2][2] - w[1][2] * w[2][1]) -
                      w[0][1] * (w[1][0] * w[2][2] - w[1][2] * w[2][0]) +
                      w[0][2] * (w[1][0] * w[2][1] - w[1][1] * w[2][0]);
      if (det != 1 && det != -1) {
        inv_ok = false;
        break;
      }
      int wi[3][3];
      wi[0][0] = det * (w[1][1] * w[2][2] - w[1][2] * w[2][1]);
      wi[0][1] = det * (w[0][2] * w[2][1] - w[0][1] * w[2][2]);
      wi[0][2] = det * (w[0][1] * w[1][2] - w[0][2] * w[1][1]);
      wi[1][0] = det * (w[1][2] * w[2][0] - w[1][0] * w[2][2]);
      wi[1][1] = det * (w[0][0] * w[2][2] - w[0][2] * w[2][0]);
      wi[1][2] = det * (w[0][2] * w[1][0] - w[0][0] * w[1][2]);
      wi[2][0] = det * (w[1][0] * w[2][1] - w[1][1] * w[2][0]);
      wi[2][1] = det * (w[0][1] * w[2][0] - w[0][0] * w[2][1]);
      wi[2][2] = det * (w[0][0] * w[1][1] - w[0][1] * w[1][0]);
      for (int a = 0; a < 3; ++a) {
        inv_t[o][a] = 0.0;
        for (int b = 0; b < 3; ++b) {
          inv_w[o][a][b] = wi[a][b];
          inv_t[o][a] -= static_cast<double>(wi[a][b]) * bz_sym.ops[o].t[b];
        }
      }
    }
    if (inv_ok) {
      const int K = static_cast<int>(sel_orbs.size());
      std::vector<std::array<double, 3>> cx(K);
      for (int m = 0; m < K; ++m) {
        cx[m][0] = rep_frac[3 * sel_orbs[m] + 0];
        cx[m][1] = rep_frac[3 * sel_orbs[m] + 1];
        cx[m][2] = rep_frac[3 * sel_orbs[m] + 2];
      }
      struct ImgPt {
        double f[3];
        int star;
        int op;
      };
      std::vector<ImgPt> imgs;
      imgs.reserve(static_cast<std::size_t>(K) * nops);
      std::vector<double> sum_dx(K), sum_dy(K), sum_dz(K), sum_w(K);

      for (int iter = 0; iter < 15; ++iter) {
        imgs.clear();
        for (int m = 0; m < K; ++m) {
          const std::size_t base = imgs.size();
          for (int o = 0; o < nops; ++o) {
            const auto& w = bz_sym.ops[o].w;
            const auto& tv = bz_sym.ops[o].t;
            double pf[3];
            for (int a = 0; a < 3; ++a) {
              double v = w[a][0] * cx[m][0] + w[a][1] * cx[m][1] + w[a][2] * cx[m][2] + tv[a];
              v -= std::floor(v);
              pf[a] = v;
            }
            bool dup = false;
            for (std::size_t j = base; j < imgs.size(); ++j) {
              if (pbc_dist2(pf, imgs[j].f) < 1.0e-10) {
                dup = true;
                break;
              }
            }
            if (!dup) imgs.push_back({{pf[0], pf[1], pf[2]}, m, o});
          }
        }
        std::fill(sum_dx.begin(), sum_dx.end(), 0.0);
        std::fill(sum_dy.begin(), sum_dy.end(), 0.0);
        std::fill(sum_dz.begin(), sum_dz.end(), 0.0);
        std::fill(sum_w.begin(), sum_w.end(), 0.0);
        const int nimg = static_cast<int>(imgs.size());
        for (int oid = 0; oid < norb; ++oid) {
          const double w_o = orb_w[oid];
          if (w_o <= 0.0) continue;
          const double* fo = &rep_frac[3 * oid];
          double best_d2 = std::numeric_limits<double>::infinity();
          int best_j = 0;
          for (int j = 0; j < nimg; ++j) {
            const double d2 = pbc_dist2(fo, imgs[j].f);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_j = j;
            }
          }
          const int m = imgs[best_j].star;
          const int op = imgs[best_j].op;
          double rpull[3];
          for (int a = 0; a < 3; ++a) {
            rpull[a] = inv_w[op][a][0] * fo[0] + inv_w[op][a][1] * fo[1] + inv_w[op][a][2] * fo[2] + inv_t[op][a];
          }
          double df0 = rpull[0] - cx[m][0]; df0 -= std::round(df0);
          double df1 = rpull[1] - cx[m][1]; df1 -= std::round(df1);
          double df2 = rpull[2] - cx[m][2]; df2 -= std::round(df2);
          sum_dx[m] += w_o * df0;
          sum_dy[m] += w_o * df1;
          sum_dz[m] += w_o * df2;
          sum_w[m] += w_o;
        }
        double max_move = 0.0;
        for (int m = 0; m < K; ++m) {
          if (sum_w[m] <= 0.0) continue;
          const double inv_w_m = 1.0 / sum_w[m];
          const double d0 = sum_dx[m] * inv_w_m;
          const double d1 = sum_dy[m] * inv_w_m;
          const double d2 = sum_dz[m] * inv_w_m;
          max_move = std::max(max_move, std::abs(d0) + std::abs(d1) + std::abs(d2));
          cx[m][0] = cx[m][0] + d0 - std::floor(cx[m][0] + d0);
          cx[m][1] = cx[m][1] + d1 - std::floor(cx[m][1] + d1);
          cx[m][2] = cx[m][2] + d2 - std::floor(cx[m][2] + d2);
        }
        if (max_move < 1.0e-5) break;
      }

      // Snap refined continuous centers back to unique FFT grid orbits (respecting nmu_cap)
      std::vector<int> snapped;
      std::vector<char> used_orb(norb, 0);
      int snap_pts = 0;
      for (int m = 0; m < K; ++m) {
        const int i0 = wrap_mod(static_cast<int>(std::llround(cx[m][0] * n1)), n1);
        const int i1 = wrap_mod(static_cast<int>(std::llround(cx[m][1] * n2)), n2);
        const int i2 = wrap_mod(static_cast<int>(std::llround(cx[m][2] * n3)), n3);
        const int g0 = (i0 * n2 + i1) * n3 + i2;
        int oid = orb_id[g0];
        if (used_orb[oid] || snap_pts + (orb_off[oid + 1] - orb_off[oid]) > nmu_cap) {
          // Find nearest unused orbit that fits in nmu_cap
          int best_o = -1;
          double best_d2 = std::numeric_limits<double>::infinity();
          for (int o = 0; o < norb; ++o) {
            if (used_orb[o]) continue;
            const int sz = orb_off[o + 1] - orb_off[o];
            if (snap_pts + sz > nmu_cap) continue;
            const double d2 = pbc_dist2(cx[m].data(), &rep_frac[3 * o]);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_o = o;
            }
          }
          oid = best_o;
        }
        if (oid >= 0) {
          used_orb[oid] = 1;
          snapped.push_back(oid);
          snap_pts += (orb_off[oid + 1] - orb_off[oid]);
        }
      }
      if (!snapped.empty() && snap_pts > 0) {
        sel_orbs.clear();
        std::fill(chosen.begin(), chosen.end(), 0);
        std::fill(min_d2.begin(), min_d2.end(), std::numeric_limits<double>::infinity());
        total_pts = 0;
        for (int oid : snapped) add_orbit(oid);
        // If Lloyd merged two centers onto smaller special orbits, top up to nmu_req
        while (total_pts < nmu_req) {
          int best_o = -1;
          double best_score = -1.0;
          for (int o = 0; o < norb; ++o) {
            if (chosen[o]) continue;
            const int sz = orb_off[o + 1] - orb_off[o];
            if (total_pts + sz > nmu_cap) continue;
            const double score = (orb_w[o] / static_cast<double>(sz)) * min_d2[o];
            if (score > best_score) {
              best_score = score;
              best_o = o;
            }
          }
          if (best_o < 0) break;
          add_orbit(best_o);
        }
      }
    }
  }

  // Expand selected orbits into sorted unique anchor list + representative list
  out_idx_mu.clear();
  out_idx_mu.reserve(total_pts);
  out_rep_grid.clear();
  out_rep_orbit_sz.clear();
  out_rep_grid.reserve(sel_orbs.size());
  out_rep_orbit_sz.reserve(sel_orbs.size());
  for (int oid : sel_orbs) {
    out_rep_grid.push_back(orb_rep[oid]);
    out_rep_orbit_sz.push_back(orb_off[oid + 1] - orb_off[oid]);
    for (int j = orb_off[oid]; j < orb_off[oid + 1]; ++j) out_idx_mu.push_back(orb_mem[j]);
  }
  std::sort(out_idx_mu.begin(), out_idx_mu.end());
  return true;
}

}  // namespace

PeriodicBzSymmetryV7 build_v7_bz_symmetry(System& s, const PwBasis& full_basis,
                                          const std::array<int, 3>& mesh,
                                          const double* energies_full, const double* occ_full,
                                          const double* dos_weight_full,
                                          const double* d_rho_fine, const double* d_tau_fine,
                                          bool is_level2, bool post_sex_isdf) {
  PeriodicBzSymmetryV7 out{};
  out.level2 = is_level2;
  out.mesh = mesh;
  const int nk_full = full_basis.nk();
  out.nk_full = nk_full;

  const SymOp id_op{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {0.0, 0.0, 0.0}};
  const std::array<std::array<int, 3>, 3> id_r{{{{1, 0, 0}}, {{0, 1, 0}}, {{0, 0, 1}}}};
  Mat3 id_cart{};
  id_cart.m[0][0] = id_cart.m[1][1] = id_cart.m[2][2] = 1.0;

  bool allow_ibz = (nk_full > 1);
  if (const char* env_ibz = std::getenv("LOUPDFT_V7_IBZ")) {
    if (std::atoi(env_ibz) == 0) allow_ibz = false;
  }

  // Always start with identity at index 0
  out.ops.push_back(id_op);
  out.recip.push_back(id_r);
  out.rot_cart.push_back(id_cart);

  const int nspin = s.params.nspin;
  const int nb = s.nbands;
  const auto dims = full_basis.fft_dims();
  const i64 nfft = full_basis.nfft();
  const auto& kf_full = full_basis.kfrac();

  std::vector<Index> kpos;
  std::vector<int> kslot, neg_q;
  build_kmesh_tables(full_basis, mesh, kpos, kslot, neg_q);

  // Check whether time reversal k -> -k is valid for the full-BZ state (always true for Level-2
  // because monkhorst_pack used time_reversal=true; verified on eigenvalues/occ for Level-1).
  const double etol_occ = post_sex_isdf ? 2.0e-4 : 1.0e-5;
  const double etol_virt = 1.0e-3;
  const double occtol = post_sex_isdf ? 1.0e-4 : 1.0e-5;
  const double g_s_sym = 2.0 / static_cast<double>(nspin);

  bool tr_ok = is_level2;
  if (!is_level2 && energies_full && occ_full) {
    tr_ok = true;
    for (int k = 0; k < nk_full && tr_ok; ++k) {
      const Vec3 mk{{-kf_full[k][0], -kf_full[k][1], -kf_full[k][2]}};
      int found = -1;
      for (int j = 0; j < nk_full; ++j) {
        if (kfrac_equal_mod1(mk, kf_full[j])) {
          found = j;
          break;
        }
      }
      if (found < 0) {
        tr_ok = false;
        break;
      }
      for (int sp = 0; sp < nspin && tr_ok; ++sp) {
        const int ks1 = sp * nk_full + k;
        const int ks2 = sp * nk_full + found;
        for (int b = 0; b < nb; ++b) {
          const double fmax_b = std::max(occ_full[ks1 * nb + b], occ_full[ks2 * nb + b]) / g_s_sym;
          const double etol_b = (fmax_b > 1.0e-4) ? etol_occ : etol_virt;
          if (std::abs(energies_full[ks1 * nb + b] - energies_full[ks2 * nb + b]) > etol_b ||
              std::abs(occ_full[ks1 * nb + b] - occ_full[ks2 * nb + b]) > occtol) {
            tr_ok = false;
            break;
          }
        }
      }
    }
  }

  if (is_level2 || allow_ibz) {
    const Symmetry cand = is_level2 ? s.symmetry : s.invariant_operations();
    std::vector<double> h_rho, h_tau;
    double rho_scale = 1.0, tau_scale = 1.0;
    double dos_scale = 1.0;
    if (!is_level2 && cand.nops() > 1 && d_rho_fine) {
      h_rho.resize(static_cast<std::size_t>(nspin) * nfft);
      s.dev->download(h_rho.data(), d_rho_fine, h_rho.size() * sizeof(double));
      for (double v : h_rho) rho_scale = std::max(rho_scale, std::abs(v));
      if (d_tau_fine) {
        h_tau.resize(static_cast<std::size_t>(nspin) * nfft);
        s.dev->download(h_tau.data(), d_tau_fine, h_tau.size() * sizeof(double));
        for (double v : h_tau) tau_scale = std::max(tau_scale, std::abs(v));
      }
    }
    if (dos_weight_full) {
      const std::size_t ntot = static_cast<std::size_t>(nspin) * nk_full * nb;
      for (std::size_t i = 0; i < ntot; ++i) dos_scale = std::max(dos_scale, std::abs(dos_weight_full[i]));
    }

    for (int op = 0; op < cand.nops(); ++op) {
      const SymOp& sop = cand.op(op);
      const auto R = cand.recip(op);
      const bool is_id = (R[0][0] == 1 && R[0][1] == 0 && R[0][2] == 0 &&
                          R[1][0] == 0 && R[1][1] == 1 && R[1][2] == 0 &&
                          R[2][0] == 0 && R[2][1] == 0 && R[2][2] == 1 &&
                          std::abs(sop.t[0]) + std::abs(sop.t[1]) + std::abs(sop.t[2]) < 1.0e-7);
      if (is_id) continue;

      GridSymOp gop{};
      if (!make_grid_symop(sop, dims, gop)) continue;

      bool ok = true;
      if (!is_level2) {
        // 1. Check k-mesh closure + eigenvalue/occupation/DOS invariance
        for (int k = 0; k < nk_full && ok; ++k) {
          const Vec3 rk = apply_recip_k(R, kf_full[k], +1);
          int found = -1;
          for (int j = 0; j < nk_full; ++j) {
            if (kfrac_equal_mod1(rk, kf_full[j])) {
              found = j;
              break;
            }
          }
          if (found < 0) {
            ok = false;
            break;
          }
          if (energies_full && occ_full) {
            for (int sp = 0; sp < nspin && ok; ++sp) {
              const int ks1 = sp * nk_full + k;
              const int ks2 = sp * nk_full + found;
              for (int b = 0; b < nb; ++b) {
                const double de = std::abs(energies_full[ks1 * nb + b] - energies_full[ks2 * nb + b]);
                const double df = std::abs(occ_full[ks1 * nb + b] - occ_full[ks2 * nb + b]);
                const double fmax_b = std::max(occ_full[ks1 * nb + b], occ_full[ks2 * nb + b]) / g_s_sym;
                // Strict tolerance on occupied/partially-occupied bands; looser 1e-3 Ha on unpolished empty bands
                // (full 3D real-space rho + tau check below independently enforces spin/charge/JT symmetry).
                const double etol_b = (fmax_b > 1.0e-4) ? etol_occ : etol_virt;
                if (de > etol_b || df > occtol) {
                  ok = false;
                  break;
                }
                if (dos_weight_full) {
                  const double dd = std::abs(dos_weight_full[ks1 * nb + b] - dos_weight_full[ks2 * nb + b]);
                  if (dd > 1.0e-4 * dos_scale) {
                    ok = false;
                    break;
                  }
                }
              }
            }
          }
        }
        // 2. Check exact real-space spin-density & kinetic-energy-density invariance (catches AFM / JT / CO!)
        if (ok && !h_rho.empty()) {
          const double rtol = (post_sex_isdf ? 1.0e-4 : 1.0e-5) * rho_scale;
          const double ttol = (post_sex_isdf ? 5.0e-4 : 1.0e-4) * tau_scale;
          const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
          for (int i0 = 0; i0 < n1 && ok; ++i0) {
            for (int i1 = 0; i1 < n2 && ok; ++i1) {
              for (int i2 = 0; i2 < n3; ++i2) {
                const int r1 = (i0 * n2 + i1) * n3 + i2;
                const int r2 = apply_grid_symop(gop, dims, i0, i1, i2);
                for (int sp = 0; sp < nspin; ++sp) {
                  const std::size_t off = static_cast<std::size_t>(sp) * nfft;
                  const double dr = std::abs(h_rho[off + r2] - h_rho[off + r1]);
                  if (dr > rtol) {
                    ok = false;
                    break;
                  }
                  if (!h_tau.empty()) {
                    const double dt = std::abs(h_tau[off + r2] - h_tau[off + r1]);
                    if (dt > ttol) {
                      ok = false;
                      break;
                    }
                  }
                }
                if (!ok) break;
              }
            }
          }
        }
      }

      if (ok) {
        out.ops.push_back(sop);
        out.recip.push_back(R);
        out.rot_cart.push_back(cand.rotation(full_basis.lattice(), op));
      }
    }
  }

  // Build k-point full -> IBZ mapping
  out.k_full_to_ibz.assign(nk_full, -1);
  out.k_full_op.assign(nk_full, 0);
  out.k_full_tr.assign(nk_full, 0);
  const int nops = static_cast<int>(out.ops.size());
  if (is_level2) {
    const auto& kf_ibz = s.basis->kfrac();
    const auto& kw_ibz = s.basis->kweight();
    out.nk_ibz = static_cast<int>(kf_ibz.size());
    out.k_ibz_rep.assign(out.nk_ibz, -1);
    out.k_ibz_weight = kw_ibz;
    for (int ki = 0; ki < out.nk_ibz; ++ki) {
      for (int kf = 0; kf < nk_full; ++kf) {
        if (kfrac_equal_mod1(kf_ibz[ki], kf_full[kf])) {
          out.k_ibz_rep[ki] = kf;
          out.k_full_to_ibz[kf] = ki;
          out.k_full_op[kf] = 0;
          out.k_full_tr[kf] = 0;
          break;
        }
      }
      LDFT_REQUIRE(out.k_ibz_rep[ki] >= 0, "TenXC v7 IBZ: IBZ k-point missing from full Monkhorst-Pack mesh");
    }
    for (int kf = 0; kf < nk_full; ++kf) {
      if (out.k_full_to_ibz[kf] >= 0) continue;
      bool matched = false;
      for (int ki = 0; ki < out.nk_ibz && !matched; ++ki) {
        for (int op = 0; op < nops && !matched; ++op) {
          for (int tr = 0; tr < 2 && !matched; ++tr) {
            const Vec3 rk = apply_recip_k(out.recip[op], kf_ibz[ki], tr ? -1 : +1);
            if (kfrac_equal_mod1(rk, kf_full[kf])) {
              out.k_full_to_ibz[kf] = ki;
              out.k_full_op[kf] = op;
              out.k_full_tr[kf] = tr;
              matched = true;
            }
          }
        }
      }
      LDFT_REQUIRE(matched, "TenXC v7 IBZ: failed to unfold full-BZ k-point " << kf << " from s.symmetry");
    }
  } else {
    for (int kf = 0; kf < nk_full; ++kf) {
      if (out.k_full_to_ibz[kf] >= 0) continue;
      const int ki = static_cast<int>(out.k_ibz_rep.size());
      out.k_ibz_rep.push_back(kf);
      out.k_full_to_ibz[kf] = ki;
      out.k_full_op[kf] = 0;
      out.k_full_tr[kf] = 0;
      int osz = 1;
      for (int op = 0; op < nops; ++op) {
        for (int tr = 0; tr < (tr_ok ? 2 : 1); ++tr) {
          const Vec3 rk = apply_recip_k(out.recip[op], kf_full[kf], tr ? -1 : +1);
          for (int j = 0; j < nk_full; ++j) {
            if (out.k_full_to_ibz[j] < 0 && kfrac_equal_mod1(rk, kf_full[j])) {
              out.k_full_to_ibz[j] = ki;
              out.k_full_op[j] = op;
              out.k_full_tr[j] = tr;
              ++osz;
              break;
            }
          }
        }
      }
      out.k_ibz_weight.push_back(static_cast<double>(osz) / static_cast<double>(nk_full));
    }
    out.nk_ibz = static_cast<int>(out.k_ibz_rep.size());
  }

  // Build q-point orbits
  out.q_to_rep.assign(nk_full, -1);
  out.q_op.assign(nk_full, 0);
  out.q_tr.assign(nk_full, 0);
  const int nops_q = allow_ibz ? nops : 1;
  for (int qi = 0; qi < nk_full; ++qi) {
    if (out.q_to_rep[qi] >= 0) continue;
    const int iq = static_cast<int>(out.q_ibz_rep.size());
    out.q_ibz_rep.push_back(qi);
    out.q_to_rep[qi] = iq;
    out.q_op[qi] = 0;
    out.q_tr[qi] = 0;
    int osz = 1;
    Vec3 qf{};
    for (int d = 0; d < 3; ++d) {
      const int qp = kpos[qi][d];
      qf[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
    }
    for (int op = 0; op < nops_q; ++op) {
      for (int tr = 0; tr < 2; ++tr) {
        const Vec3 qr = apply_recip_k(out.recip[op], qf, tr ? -1 : +1);
        Index q_idx{};
        bool on_grid = true;
        for (int d = 0; d < 3; ++d) {
          const double sc = qr[d] * static_cast<double>(mesh[d]);
          const long long iv = std::llround(sc);
          if (std::abs(sc - static_cast<double>(iv)) > 1.0e-5) {
            on_grid = false;
            break;
          }
          q_idx[d] = wrap_mod(static_cast<int>(iv), mesh[d]);
        }
        if (!on_grid) continue;
        const int qj = kslot[shifted_code({}, q_idx, +1, mesh)];
        if (out.q_to_rep[qj] < 0) {
          out.q_to_rep[qj] = iq;
          out.q_op[qj] = op;
          out.q_tr[qj] = tr;
          ++osz;
        }
      }
    }
    out.q_ibz_weight.push_back(static_cast<double>(osz) / static_cast<double>(nk_full));
  }

  out.active = allow_ibz && ((out.ops.size() > 1) || (out.nk_ibz < nk_full) ||
                             (out.q_ibz_rep.size() < static_cast<std::size_t>(nk_full)));
  return out;
}

std::vector<c64> build_v7_velocity_ibz_unfolded(System& s, const c64* psi_ibz,
                                                const double* vtau, bool vtau_on_wave_grid,
                                                const PeriodicBzSymmetryV7& bz_sym) {
  Device& dev = *s.dev;
  const PwBasis& ibz = *s.basis;
  WaveFft& wf_ibz = *s.wfft;
  const NonlocalProjectors& nl = *s.nonlocal;
  const int nspin = s.params.nspin;
  const int nk_ibz = ibz.nk();
  const int nk_full = bz_sym.nk_full;
  const int nks_ibz = nspin * nk_ibz;
  const int nks_full = nspin * nk_full;
  const int nb = s.nbands;
  const int npw = ibz.npw_pad();
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 sb = static_cast<i64>(nb) * nb;
  const i64 nf = wf_ibz.nfft();

  Arena& ar = dev.arena();
  ArenaScope scope(ar);

  // Compute Pieces 1+2 (kinetic + meta-GGA vtau + nonlocal i[V_nl, r]) ONLY on nk_ibz!
  c64* v_dev = ar.alloc_zero<c64>(3LL * nks_ibz * sb);
  const double* vtau_full = vtau;
  if (vtau != nullptr && vtau_on_wave_grid && s.grid_w) {
    double* vt_f = ar.alloc<double>(static_cast<i64>(nspin) * nf);
    s.grid->spectral_transfer(*s.grid_w, vtau, vt_f, nspin);
    vtau_full = vt_f;
  }

  {
    ArenaScope kscope(ar);
    c64* work = ar.alloc<c64>(static_cast<i64>(nks_ibz) * sw);
    const double* kpg = ibz.d_kpg();
    const i32* fidx = ibz.d_fft_index();
    const double inv_nf = 1.0 / static_cast<double>(nf);

    c64* vtau_psi = nullptr;
    if (vtau_full) {
      vtau_psi = ar.alloc<c64>(static_cast<i64>(nks_ibz) * sw);
      const int batch = wf_ibz.batch();
      const i64 total_w = static_cast<i64>(nks_ibz) * nb;
      c64* box = wf_ibz.buffer();
      for (i64 w0 = 0; w0 < total_w; w0 += batch) {
        const int cnt = static_cast<int>(std::min<i64>(batch, total_w - w0));
        wf_ibz.to_real<double>(psi_ibz, w0, cnt, nb);
        parallel_for(dev, static_cast<i64>(cnt) * nf, [=] __device__(i64 i) {
          const i64 w = w0 + i / nf;
          const int spin = static_cast<int>((w / nb) / nk_ibz);
          const i64 r = i % nf;
          box[i] = box[i] * (0.5 * vtau_full[spin * nf + r] * inv_nf);
        });
        wf_ibz.to_recip<double>(cnt);
        parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw);
          const i64 j = i / npw, w = w0 + j;
          const int ik = static_cast<int>((w / nb) % nk_ibz);
          const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
          vtau_psi[w * npw + g] = idx >= 0 ? box[j * nf + idx] : c64{0.0, 0.0};
        });
      }
    }

    for (int alpha = 0; alpha < 3; ++alpha) {
      parallel_for(dev, static_cast<i64>(nks_ibz) * sw, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const i64 w = i / npw;
        const int ik = static_cast<int>((w / nb) % nk_ibz);
        const i64 kg = static_cast<i64>(ik) * npw + g;
        const double pa = fidx[kg] >= 0 ? kpg[3 * kg + alpha] : 0.0;
        work[i] = psi_ibz[i] * pa;
      });
      if (vtau_full) {
        const int batch = wf_ibz.batch();
        const i64 total_w = static_cast<i64>(nks_ibz) * nb;
        c64* box = wf_ibz.buffer();
        for (i64 w0 = 0; w0 < total_w; w0 += batch) {
          const int cnt = static_cast<int>(std::min<i64>(batch, total_w - w0));
          wf_ibz.to_real<double>(work, w0, cnt, nb);
          parallel_for(dev, static_cast<i64>(cnt) * nf, [=] __device__(i64 i) {
            const i64 w = w0 + i / nf;
            const int spin = static_cast<int>((w / nb) / nk_ibz);
            const i64 r = i % nf;
            box[i] = box[i] * (0.5 * vtau_full[spin * nf + r] * inv_nf);
          });
          wf_ibz.to_recip<double>(cnt);
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
            const int g = static_cast<int>(i % npw);
            const i64 j = i / npw, w = w0 + j;
            const int ik = static_cast<int>((w / nb) % nk_ibz);
            const i64 kg = static_cast<i64>(ik) * npw + g;
            const i32 idx = fidx[kg];
            if (idx >= 0) {
              const double pa = kpg[3 * kg + alpha];
              work[w * npw + g] = work[w * npw + g] + box[j * nf + idx] + vtau_psi[w * npw + g] * pa;
            }
          });
        }
      }
      gemm_batched(dev, 'C', 'N', nb, nb, npw, c64{1.0, 0.0}, psi_ibz, npw, sw,
                   work, npw, sw, c64{1.0, 0.0}, v_dev + static_cast<i64>(alpha) * nks_ibz * sb, nb, sb, nks_ibz);
    }
  }

  const int nproj = nl.nproj();
  if (nproj > 0) {
    ArenaScope nscope(ar);
    const i64 tstride = nl.table_stride();
    const i64 pstride = static_cast<i64>(nproj) * nb;
    c64* dB = ar.alloc<c64>(3LL * nk_ibz * tstride);
    nl.gradient_table(*s.atoms, dB);
    c64* P = ar.alloc<c64>(static_cast<i64>(nks_ibz) * pstride);
    c64* DP = ar.alloc<c64>(static_cast<i64>(nks_ibz) * pstride);
    c64* dP = ar.alloc<c64>(static_cast<i64>(nks_ibz) * pstride);
    c64* DdP = ar.alloc<c64>(static_cast<i64>(nks_ibz) * pstride);

    for (int spin = 0; spin < nspin; ++spin) {
      gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                   nl.d_table(), npw, tstride,
                   psi_ibz + static_cast<i64>(spin) * nk_ibz * sw, npw, sw,
                   c64{0.0, 0.0}, P + static_cast<i64>(spin) * nk_ibz * pstride, nproj, pstride, nk_ibz);
    }
    nl.apply_d(P, DP, static_cast<i64>(nks_ibz) * nb, nb);

    for (int alpha = 0; alpha < 3; ++alpha) {
      const c64* dBa = dB + static_cast<i64>(alpha) * nk_ibz * tstride;
      for (int spin = 0; spin < nspin; ++spin) {
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                     dBa, npw, tstride,
                     psi_ibz + static_cast<i64>(spin) * nk_ibz * sw, npw, sw,
                     c64{0.0, 0.0}, dP + static_cast<i64>(spin) * nk_ibz * pstride, nproj, pstride, nk_ibz);
      }
      nl.apply_d(dP, DdP, static_cast<i64>(nks_ibz) * nb, nb);
      c64* va = v_dev + static_cast<i64>(alpha) * nks_ibz * sb;
      gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, dP, nproj, pstride,
                   DP, nproj, pstride, c64{1.0, 0.0}, va, nb, sb, nks_ibz);
      gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, P, nproj, pstride,
                   DdP, nproj, pstride, c64{1.0, 0.0}, va, nb, sb, nks_ibz);
    }
  }

  std::vector<c64> vel_ibz(static_cast<std::size_t>(3) * nks_ibz * sb);
  dev.download(vel_ibz.data(), v_dev, vel_ibz.size() * sizeof(c64));

  // Unfold vel_ibz -> vel_full via exact Cartesian rotation R_c and time-reversal (-conj)
  std::vector<c64> vel_full(static_cast<std::size_t>(3) * nks_full * sb, c64{0.0, 0.0});
  for (int sp = 0; sp < nspin; ++sp) {
    for (int kf = 0; kf < nk_full; ++kf) {
      const int ki = bz_sym.k_full_to_ibz[kf];
      const int op = bz_sym.k_full_op[kf];
      const int tr = bz_sym.k_full_tr[kf];
      const Mat3& Rc = bz_sym.rot_cart[op];
      const int ks_f = sp * nk_full + kf;
      const int ks_i = sp * nk_ibz + ki;
      for (i64 p = 0; p < sb; ++p) {
        c64 vi[3];
        for (int b = 0; b < 3; ++b) {
          c64 v = vel_ibz[(static_cast<i64>(b) * nks_ibz + ks_i) * sb + p];
          if (tr) v = c64{-v.re, v.im};  // -conj(v)
          vi[b] = v;
        }
        for (int a = 0; a < 3; ++a) {
          c64 acc{0.0, 0.0};
          for (int b = 0; b < 3; ++b) {
            const double r = Rc.m[a][b];
            acc.re += r * vi[b].re;
            acc.im += r * vi[b].im;
          }
          vel_full[(static_cast<i64>(a) * nks_full + ks_f) * sb + p] = acc;
        }
      }
    }
  }
  return vel_full;
}

// =============================================================================
// 1. Bloch-ISDF Builder on GPU
// =============================================================================

PeriodicIsdfV7 build_periodic_isdf_v7(System& s, const c64* psi_full, const double* occ,
                                      const double* rho_fine, const std::array<int, 3>& mesh,
                                      int nmu_req, double pcut_lr_cache,
                                      bool build_mr_v, double omega_lo_mr, double omega_hi_mr,
                                      const std::vector<int>* fixed_idx,
                                      const PwBasis* full_basis_override,
                                      WaveFft* full_wfft_override,
                                      const PeriodicBzSymmetryV7* bz_sym) {
  Device& dev = *s.dev;
  ScopedTimer timer_isdf(dev, "v7: isdf_build");
  const PwBasis& full = full_basis_override ? *full_basis_override : *s.basis;
  WaveFft& wf = full_wfft_override ? *full_wfft_override : *s.wfft;
  LDFT_REQUIRE(s.grid != nullptr, "build_periodic_isdf_v7: call s.ensure_full() before ArenaScope");
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nb = s.nbands;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const auto dims = full.fft_dims();
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
  const i64 nfft = static_cast<i64>(n1) * n2 * n3;
  const double vol = full.lattice().volume();

  const bool use_fixed = (fixed_idx != nullptr && !fixed_idx->empty());
  int nmu = use_fixed ? static_cast<int>(fixed_idx->size())
                      : (nmu_req > 0 ? nmu_req : std::max(140, std::min(6 * nb, 560)));
  nmu = std::max(1, static_cast<int>(std::min<i64>(nfft, nmu)));

  PeriodicIsdfV7 out{};
  out.built = true;
  out.nspin = nspin;
  out.nk = nk;
  out.nb = nb;
  out.nmu = nmu;
  out.dims = dims;
  out.mesh = mesh;
  out.vol = vol;
  out.fixed_anchors = use_fixed;
  build_kmesh_tables(full, mesh, out.kpos, out.kslot, out.neg_q);

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  const int npw_full = full.npw_pad();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;

  // Step 1: Deterministic GPU weighted K-means/CVT interpolation point selection
  // (or star-symmetrized CVT when crystal IBZ symmetry is active, or fixed_idx for smooth derivatives)
  const Mat3 A = full.lattice().a();
  bool allow_star = false;
  if (const char* env_st = std::getenv("LOUPDFT_V7_STAR_ISDF")) {
    if (std::atoi(env_st) != 0) {
      allow_star = (!use_fixed) && (bz_sym != nullptr) && bz_sym->active && (bz_sym->ops.size() > 1);
    }
  }

  std::vector<int> star_rep_grid, star_rep_osz;
  std::vector<GridSymOp> star_gops;
  if (use_fixed) {
    LDFT_REQUIRE(static_cast<i64>(fixed_idx->size()) <= nfft, "build_periodic_isdf_v7: fixed_idx exceeds FFT grid size");
    out.idx_mu.assign(fixed_idx->begin(), fixed_idx->begin() + nmu);
    for (int idx : out.idx_mu) {
      LDFT_REQUIRE(idx >= 0 && idx < nfft, "build_periodic_isdf_v7: fixed_idx out of FFT grid range");
    }
    std::sort(out.idx_mu.begin(), out.idx_mu.end());
    for (std::size_t i = 1; i < out.idx_mu.size(); ++i) {
      LDFT_REQUIRE(out.idx_mu[i] != out.idx_mu[i - 1], "build_periodic_isdf_v7: fixed_idx must contain unique grid indices");
    }
  } else {
    ArenaScope ksc(ar);
    const int b_blk_s1 = std::min(nb, std::max(1, static_cast<int>((64ULL << 20) / std::max<std::size_t>(1, 16ULL * nfft))));
    c64* d_uk_s1 = ar.alloc<c64>(static_cast<i64>(b_blk_s1) * nfft);
    double* d_weight = ar.alloc<double>(nfft);
    double* d_virw = ar.alloc_zero<double>(nfft);
    const double inv_nb_vol = 1.0 / (static_cast<double>(nspin) * static_cast<double>(nb) * vol);
    for (int sp = 0; sp < nspin; ++sp) {
      const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
      for (int b0 = 0; b0 < nb; b0 += b_blk_s1) {
        const int bc = std::min(b_blk_s1, nb - b0);
        exchange_orbitals<c64>(dev, wf, psi_sp, nb, 0, b0, bc, d_uk_s1);
        parallel_for(dev, nfft, [=] __device__(i64 r) {
          double acc = 0.0;
          for (int b = 0; b < bc; ++b) acc += norm2(d_uk_s1[r + static_cast<i64>(b) * nfft]);
          d_virw[r] += acc * inv_nb_vol;
        });
      }
    }
    parallel_for(dev, nfft, [=] __device__(i64 r) {
      const double rt = (nspin == 1) ? fmax(rho_fine[r], 0.0) : fmax(rho_fine[r] + rho_fine[nfft + r], 0.0);
      const double vw = fmax(d_virw[r], 0.0);
      d_weight[r] = pow(rt, 0.75) + 0.02 * pow(vw, 0.75);
    });

    if (allow_star) {
      std::vector<double> h_weight(nfft);
      dev.download(h_weight.data(), d_weight, h_weight.size() * sizeof(double));
      if (select_star_isdf_points(full.lattice(), dims, h_weight, *bz_sym, nmu,
                                  out.idx_mu, star_rep_grid, star_rep_osz, star_gops)) {
        nmu = static_cast<int>(out.idx_mu.size());
        out.nmu = nmu;
        out.star_symmetrized = true;
      }
    }
    if (!out.star_symmetrized) {
      int* d_idx_tmp = ar.alloc<int>(nmu);
      const double h_lat[9] = {
          A.m[0][0], A.m[0][1], A.m[0][2],
          A.m[1][0], A.m[1][1], A.m[1][2],
          A.m[2][0], A.m[2][1], A.m[2][2],
      };
      isdf_select_points_kmeans(dev, n1, n2, n3, h_lat, d_weight, nmu, /*max_iters=*/20, d_idx_tmp);
      out.idx_mu.resize(nmu);
      dev.download(out.idx_mu.data(), d_idx_tmp, static_cast<std::size_t>(nmu) * sizeof(int));
      std::sort(out.idx_mu.begin(), out.idx_mu.end());
    }
  }
  int* d_idx_mu = ar.alloc<int>(nmu);
  dev.upload(d_idx_mu, out.idx_mu.data(), static_cast<std::size_t>(nmu) * sizeof(int));

  // Precompute r_cart_mu, phi_phase[k, mu], and q_phase[q_idx, nu * nmu + mu]
  out.r_cart_mu.resize(static_cast<std::size_t>(nmu) * 3);
  std::vector<Vec3> r_frac_mu(nmu);
  for (int mu = 0; mu < nmu; ++mu) {
    const int idx = out.idx_mu[mu];
    const int i2 = idx % n3;
    const int tmp = idx / n3;
    const int i1 = tmp % n2;
    const int i0 = tmp / n2;
    r_frac_mu[mu] = {{static_cast<double>(i0) / n1, static_cast<double>(i1) / n2, static_cast<double>(i2) / n3}};
    const Vec3 rc = vecmat(r_frac_mu[mu], A);
    out.r_cart_mu[3 * mu + 0] = rc[0];
    out.r_cart_mu[3 * mu + 1] = rc[1];
    out.r_cart_mu[3 * mu + 2] = rc[2];
  }
  out.phi_phase.resize(static_cast<std::size_t>(nk) * nmu);
  const auto& kfrac = full.kfrac();
  for (int k = 0; k < nk; ++k) {
    for (int mu = 0; mu < nmu; ++mu) {
      const double ang = kTwoPi * (kfrac[k][0] * r_frac_mu[mu][0] + kfrac[k][1] * r_frac_mu[mu][1] +
                                   kfrac[k][2] * r_frac_mu[mu][2]);
      out.phi_phase[static_cast<std::size_t>(k) * nmu + mu] = c64{std::cos(ang), std::sin(ang)};
    }
  }
  const Mat3 B = full.lattice().b();
  const i64 mm = static_cast<i64>(nmu) * nmu;
  out.q_phase.resize(static_cast<std::size_t>(nk) * mm);
  for (int qi = 0; qi < nk; ++qi) {
    Vec3 qf{};
    for (int d = 0; d < 3; ++d) {
      const int qp = out.kpos[qi][d];
      qf[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
    }
    const Vec3 qc = vecmat(qf, B);
    c64* dst = out.q_phase.data() + static_cast<std::size_t>(qi) * mm;
    for (int nu = 0; nu < nmu; ++nu) {
      const double xnu = out.r_cart_mu[3 * nu + 0];
      const double ynu = out.r_cart_mu[3 * nu + 1];
      const double znu = out.r_cart_mu[3 * nu + 2];
      for (int mu = 0; mu < nmu; ++mu) {
        const double ang = qc[0] * (out.r_cart_mu[3 * mu + 0] - xnu) +
                           qc[1] * (out.r_cart_mu[3 * mu + 1] - ynu) +
                           qc[2] * (out.r_cart_mu[3 * mu + 2] - znu);
        dst[mu + static_cast<i64>(nu) * nmu] = c64{std::cos(ang), std::sin(ang)};
      }
    }
  }

  // Use SIMT IEEE-754 c32 GEMMs for large well-conditioned ISDF Z = Re(P1^* P2) and MR Coulomb contractions
  // when LOUPDFT_V7_F32 != 0 (keeping C, syevd_real, C_inv, and zeta_g_act strictly FP64). Guard Z with
  // pair_rank > 8 * nmu so small/rank-deficient cells (e.g. Gamma-only nb=11, nmu=128) stay pure FP64 with
  // zero nullspace noise amplification through reg = 1e-9 * lam_max; LOUPDFT_V7_F32=0 forces pure FP64 everywhere.
  bool allow_f32_env = (fixed_idx == nullptr);
  if (const char* env_f32 = std::getenv("LOUPDFT_V7_F32")) {
    if (std::atoi(env_f32) == 0) allow_f32_env = false;
  }
  const i64 pair_rank_est = static_cast<i64>(nspin) * nk * nb * (nb + 1) / 2;
  const bool use_isdf_z_f32 = allow_f32_env && (pair_rank_est > 8LL * nmu);
  const bool use_isdf_mr_f32 = allow_f32_env;

  // Step 2: Gather u0_mu[sp, k, b, mu] and build strictly REAL symmetric PSD Z(r, mu) = Re(P1^* * P2)
  // Stream in band-tiled and mu-slabbed blocks with bounded VRAM (never caching all nks * nb * nfft orbitals!).
  const int nks = nspin * nk;
  out.u0_mu.resize(static_cast<std::size_t>(nks) * nb * nmu);
  c64* d_u0_mu = ar.alloc<c64>(static_cast<i64>(nks) * nb * nmu);
  double* d_wocc = ar.alloc<double>(nb);
  double* d_Z = ar.alloc<double>(nfft * nmu);

  // Check if star-symmetrized orbit-representative fast path is usable (4x-48x fewer GEMMs & 1 single k-pass!)
  bool use_star_z = false;
  std::vector<int> star_rep_mu;
  std::vector<GridSymOp> star_inv_gops;
  std::vector<i32> h_mu_rep_c, h_mu_op_off, h_mu_op_list;
  if (out.star_symmetrized && !star_rep_grid.empty() && !star_gops.empty()) {
    const int nops_s = static_cast<int>(star_gops.size());
    star_inv_gops.resize(nops_s);
    bool inv_ok = true;
    for (int o = 0; o < nops_s; ++o) {
      const auto& w = bz_sym->ops[o].w;
      const int det = w[0][0] * (w[1][1] * w[2][2] - w[1][2] * w[2][1]) -
                      w[0][1] * (w[1][0] * w[2][2] - w[1][2] * w[2][0]) +
                      w[0][2] * (w[1][0] * w[2][1] - w[1][1] * w[2][0]);
      if (det != 1 && det != -1) {
        inv_ok = false;
        break;
      }
      int wi[3][3];
      wi[0][0] = det * (w[1][1] * w[2][2] - w[1][2] * w[2][1]);
      wi[0][1] = det * (w[0][2] * w[2][1] - w[0][1] * w[2][2]);
      wi[0][2] = det * (w[0][1] * w[1][2] - w[0][2] * w[1][1]);
      wi[1][0] = det * (w[1][2] * w[2][0] - w[1][0] * w[2][2]);
      wi[1][1] = det * (w[0][0] * w[2][2] - w[0][2] * w[2][0]);
      wi[1][2] = det * (w[0][2] * w[1][0] - w[0][0] * w[1][2]);
      wi[2][0] = det * (w[1][0] * w[2][1] - w[1][1] * w[2][0]);
      wi[2][1] = det * (w[0][1] * w[2][0] - w[0][0] * w[2][1]);
      wi[2][2] = det * (w[0][0] * w[1][1] - w[0][1] * w[1][0]);
      SymOp iop{};
      for (int a = 0; a < 3; ++a) {
        iop.t[a] = 0.0;
        for (int b = 0; b < 3; ++b) {
          iop.w[a][b] = wi[a][b];
          iop.t[a] -= static_cast<double>(wi[a][b]) * bz_sym->ops[o].t[b];
        }
      }
      if (!make_grid_symop(iop, dims, star_inv_gops[o])) {
        inv_ok = false;
        break;
      }
    }
    if (inv_ok) {
      std::unordered_map<int, int> grid_to_mu;
      grid_to_mu.reserve(static_cast<std::size_t>(nmu) * 2);
      for (int mu = 0; mu < nmu; ++mu) grid_to_mu[out.idx_mu[mu]] = mu;
      const int nrep = static_cast<int>(star_rep_grid.size());
      star_rep_mu.resize(nrep);
      h_mu_rep_c.assign(nmu, -1);
      std::vector<std::vector<int>> mu_ops(nmu);
      for (int c = 0; c < nrep && inv_ok; ++c) {
        const int rg = star_rep_grid[c];
        auto it_r = grid_to_mu.find(rg);
        if (it_r == grid_to_mu.end()) {
          inv_ok = false;
          break;
        }
        star_rep_mu[c] = it_r->second;
        const int i2 = rg % n3, t = rg / n3, i1 = t % n2, i0 = t / n2;
        for (int o = 0; o < nops_s; ++o) {
          const int r2 = apply_grid_symop(star_gops[o], dims, i0, i1, i2);
          auto it2 = grid_to_mu.find(r2);
          if (it2 == grid_to_mu.end()) {
            inv_ok = false;
            break;
          }
          const int mu2 = it2->second;
          h_mu_rep_c[mu2] = c;
          mu_ops[mu2].push_back(o);
        }
      }
      if (inv_ok) {
        h_mu_op_off.assign(nmu + 1, 0);
        for (int mu = 0; mu < nmu; ++mu) {
          if (h_mu_rep_c[mu] < 0 || mu_ops[mu].empty()) {
            inv_ok = false;
            break;
          }
          for (int o : mu_ops[mu]) h_mu_op_list.push_back(o);
          h_mu_op_off[mu + 1] = static_cast<i32>(h_mu_op_list.size());
        }
        use_star_z = inv_ok;
      }
    }
  }

  if (use_star_z) {
    // Compute Z_raw(r, c) ONLY for the K orbit representatives, then gather-average onto all nmu star anchors!
    const int nrep = static_cast<int>(star_rep_mu.size());
    const int nops_s = static_cast<int>(star_inv_gops.size());
    ArenaScope zsc(ar);
    c64* d_uk = ar.alloc<c64>(static_cast<i64>(nb) * nfft);
    double* d_Z_rep = ar.alloc<double>(nfft * nrep);
    i32* d_rep_mu = ar.alloc<i32>(nrep);
    dev.upload(d_rep_mu, star_rep_mu.data(), star_rep_mu.size() * sizeof(i32));

    const std::size_t rem_b = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
    const std::size_t slab_budget = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(32ULL << 20, rem_b / 2));
    const int s_rep = std::min(nrep, std::max(1, static_cast<int>(slab_budget / std::max<std::size_t>(1, 32ULL * nfft))));

    c64* d_P1 = ar.alloc<c64>(nfft * s_rep);
    c64* d_P2 = ar.alloc<c64>(nfft * s_rep);
    c64* d_sub = ar.alloc<c64>(static_cast<i64>(s_rep) * nb);
    c64* d_sub_w = ar.alloc<c64>(static_cast<i64>(s_rep) * nb);

    const double z_scale = 1.0 / static_cast<double>(nspin);
    for (int c0 = 0; c0 < nrep; c0 += s_rep) {
      const int sc_cnt = std::min(s_rep, nrep - c0);
      double* d_Z_dst = d_Z_rep + static_cast<i64>(c0) * nfft;
      dev.zero(d_Z_dst, static_cast<std::size_t>(nfft) * sc_cnt * sizeof(double));

      for (int sp = 0; sp < nspin; ++sp) {
        const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, 0, nb, d_uk);
          c64* mu_src = d_u0_mu + static_cast<i64>(ks) * nb * nmu;
          const i64 nmu64 = nmu;
          if (c0 == 0) {
            parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
              const i64 mu = t % nmu64;
              const i64 b = t / nmu64;
              mu_src[t] = d_uk[static_cast<i64>(d_idx_mu[mu]) + b * nfft];
            });
          }

          std::vector<double> h_w(nb);
          for (int b = 0; b < nb; ++b) {
            const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
            h_w[b] = (f > 1.0e-6) ? 1.0 : 0.10;
          }
          dev.upload(d_wocc, h_w.data(), static_cast<std::size_t>(nb) * sizeof(double));
          const i64 sc64 = sc_cnt;
          parallel_for(dev, sc64 * nb, [=] __device__(i64 t) {
            const i64 m = t % sc64;
            const i64 b = t / sc64;
            const i64 mu_r = d_rep_mu[c0 + m];
            const c64 v = mu_src[mu_r + b * nmu64];
            d_sub[t] = v;
            d_sub_w[t] = v * d_wocc[b];
          });
          // Per-(sp, k) density matrices P1_k, P2_k so the BZ-folding phase e^{i G_0.(r-r')}
          // cancels identically in Re(P1_k^* * P2_k), ensuring exact crystal equivariance
          // Z(s(r), s(r')) = Z(r, r') and a strictly PSD Gram matrix C = Z[idx_mu, :].
          gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sc_cnt, nb, c64{1.0, 0.0},
                       d_uk, static_cast<int>(nfft), 0, d_sub_w, sc_cnt, 0, c64{0.0, 0.0}, d_P1, static_cast<int>(nfft), 0, 1);
          gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sc_cnt, nb, c64{1.0, 0.0},
                       d_uk, static_cast<int>(nfft), 0, d_sub, sc_cnt, 0, c64{0.0, 0.0}, d_P2, static_cast<int>(nfft), 0, 1);
          parallel_for(dev, nfft * sc_cnt, [=] __device__(i64 t) {
            const c64 p1 = d_P1[t], p2 = d_P2[t];
            d_Z_dst[t] += z_scale * (p1.re * p2.re + p1.im * p2.im);
          });
        }
      }
    }

    // Exact race-free GPU gather: Z_sym[r, mu] = mean_{o: s_o(rep)=mu} Z_rep[s_o^-1(r), rep_c(mu)]
    std::vector<i32> h_inv_ops(static_cast<std::size_t>(nops_s) * 12);
    for (int o = 0; o < nops_s; ++o) {
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) h_inv_ops[12 * o + 3 * a + b] = star_inv_gops[o].m[a][b];
        h_inv_ops[12 * o + 9 + a] = star_inv_gops[o].t[a];
      }
    }
    i32* d_inv_ops = ar.alloc<i32>(static_cast<i64>(h_inv_ops.size()));
    i32* d_mu_rep_c = ar.alloc<i32>(nmu);
    i32* d_mu_op_off = ar.alloc<i32>(nmu + 1);
    i32* d_mu_op_list = ar.alloc<i32>(static_cast<i64>(h_mu_op_list.size()));
    dev.upload(d_inv_ops, h_inv_ops.data(), h_inv_ops.size() * sizeof(i32));
    dev.upload(d_mu_rep_c, h_mu_rep_c.data(), h_mu_rep_c.size() * sizeof(i32));
    dev.upload(d_mu_op_off, h_mu_op_off.data(), h_mu_op_off.size() * sizeof(i32));
    dev.upload(d_mu_op_list, h_mu_op_list.data(), h_mu_op_list.size() * sizeof(i32));

    parallel_for(dev, nfft * nmu, [=] __device__(i64 t) {
      const i64 mu = t / nfft;
      const i64 r = t - mu * nfft;
      const int i2 = static_cast<int>(r % n3);
      const int tmp = static_cast<int>(r / n3);
      const int i1 = tmp % n2;
      const int i0 = tmp / n2;
      const i64 c = d_mu_rep_c[mu];
      const int o0 = d_mu_op_off[mu], o1 = d_mu_op_off[mu + 1];
      double acc = 0.0;
      for (int k = o0; k < o1; ++k) {
        const i32* op = d_inv_ops + 12 * d_mu_op_list[k];
        int j0 = (op[0] * i0 + op[1] * i1 + op[2] * i2 + op[9]) % n1;
        if (j0 < 0) j0 += n1;
        int j1 = (op[3] * i0 + op[4] * i1 + op[5] * i2 + op[10]) % n2;
        if (j1 < 0) j1 += n2;
        int j2 = (op[6] * i0 + op[7] * i1 + op[8] * i2 + op[11]) % n3;
        if (j2 < 0) j2 += n3;
        const i64 r_src = (static_cast<i64>(j0) * n2 + j1) * n3 + j2;
        acc += d_Z_rep[c * nfft + r_src];
      }
      d_Z[t] = acc / static_cast<double>(o1 - o0);
    });
  } else if (use_isdf_z_f32) {
    // SIMT IEEE-754 c32 accumulation of P1, P2 (64x throughput on sm_86, 2x smaller slabs, band-tiled d_uk <= 64 MiB),
    // immediately promoted to FP64 d_Z before forming C and C_inv in strict FP64 (< 0.01 uHa/at vs FP64).
    ArenaScope zsc(ar);
    const int b_blk = std::min(nb, std::max(1, static_cast<int>((64ULL << 20) / std::max<std::size_t>(1, 16ULL * nfft))));
    c64* d_uk_blk = ar.alloc<c64>(nfft * b_blk);
    c32* d_uk_32 = ar.alloc<c32>(nfft * b_blk);

    const std::size_t rem_b = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
    const std::size_t slab_budget = std::min<std::size_t>(256ULL << 20, std::max<std::size_t>(32ULL << 20, rem_b / 2));
    const int s_mu = std::min(nmu, std::max(1, static_cast<int>(slab_budget / std::max<std::size_t>(1, 16ULL * nfft))));

    c32* d_P1_32 = ar.alloc<c32>(nfft * s_mu);
    c32* d_P2_32 = ar.alloc<c32>(nfft * s_mu);
    c32* d_sub_32 = ar.alloc<c32>(static_cast<i64>(s_mu) * b_blk);
    c32* d_sub_w_32 = ar.alloc<c32>(static_cast<i64>(s_mu) * b_blk);

    const c32 sp_scale32{static_cast<float>(1.0 / static_cast<double>(nspin)), 0.0f};
    std::vector<double> h_w(nb);
    for (int mu0 = 0; mu0 < nmu; mu0 += s_mu) {
      const int sm = std::min(s_mu, nmu - mu0);
      const i64 sm64 = sm;
      double* d_Z_dst = d_Z + static_cast<i64>(mu0) * nfft;
      dev.zero(d_P1_32, static_cast<std::size_t>(nfft) * sm * sizeof(c32));
      dev.zero(d_P2_32, static_cast<std::size_t>(nfft) * sm * sizeof(c32));

      for (int sp = 0; sp < nspin; ++sp) {
        const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          c64* mu_src = d_u0_mu + static_cast<i64>(ks) * nb * nmu;
          const i64 nmu64 = nmu;

          for (int b = 0; b < nb; ++b) {
            const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
            h_w[b] = (f > 1.0e-6) ? 1.0 : 0.10;
          }
          dev.upload(d_wocc, h_w.data(), static_cast<std::size_t>(nb) * sizeof(double));

          for (int b0 = 0; b0 < nb; b0 += b_blk) {
            const int bc = std::min(b_blk, nb - b0);
            exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, b0, bc, d_uk_blk);
            if (mu0 == 0) {
              parallel_for(dev, nmu64 * bc, [=] __device__(i64 t) {
                const i64 mu = t % nmu64;
                const i64 bl = t / nmu64;
                mu_src[mu + (b0 + bl) * nmu64] = d_uk_blk[static_cast<i64>(d_idx_mu[mu]) + bl * nfft];
              });
            }
            parallel_for(dev, nfft * bc, [=] __device__(i64 t) {
              const c64 v = d_uk_blk[t];
              d_uk_32[t] = c32{static_cast<float>(v.re), static_cast<float>(v.im)};
            });
            parallel_for(dev, sm64 * bc, [=] __device__(i64 t) {
              const i64 m = t % sm64;
              const i64 bl = t / sm64;
              const i64 b = b0 + bl;
              const c64 v = mu_src[(mu0 + m) + b * nmu64];
              const float wb = static_cast<float>(d_wocc[b]);
              const c32 v32{static_cast<float>(v.re), static_cast<float>(v.im)};
              d_sub_32[t] = v32;
              d_sub_w_32[t] = c32{v32.re * wb, v32.im * wb};
            });
            gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, bc, sp_scale32,
                         d_uk_32, static_cast<int>(nfft), 0, d_sub_w_32, sm, 0,
                         c32{1.0f, 0.0f}, d_P1_32, static_cast<int>(nfft), 0, 1);
            gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, bc, sp_scale32,
                         d_uk_32, static_cast<int>(nfft), 0, d_sub_32, sm, 0,
                         c32{1.0f, 0.0f}, d_P2_32, static_cast<int>(nfft), 0, 1);
          }
        }
      }

      parallel_for(dev, nfft * sm, [=] __device__(i64 t) {
        const c32 p1 = d_P1_32[t], p2 = d_P2_32[t];
        d_Z_dst[t] = static_cast<double>(p1.re) * static_cast<double>(p2.re) +
                     static_cast<double>(p1.im) * static_cast<double>(p2.im);
      });
    }
  } else {
    // Pure FP64 band-tiled path (used when LOUPDFT_V7_F32=0 or on small / rank-deficient cells).
    ArenaScope zsc(ar);
    const int b_blk = std::min(nb, std::max(1, static_cast<int>((64ULL << 20) / std::max<std::size_t>(1, 16ULL * nfft))));
    c64* d_uk_blk = ar.alloc<c64>(nfft * b_blk);

    const std::size_t rem_b = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
    const std::size_t slab_budget = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(32ULL << 20, rem_b / 2));
    const int s_mu = std::min(nmu, std::max(1, static_cast<int>(slab_budget / std::max<std::size_t>(1, 32ULL * nfft))));

    c64* d_P1 = ar.alloc<c64>(nfft * s_mu);
    c64* d_P2 = ar.alloc<c64>(nfft * s_mu);
    c64* d_sub = ar.alloc<c64>(static_cast<i64>(s_mu) * b_blk);
    c64* d_sub_w = ar.alloc<c64>(static_cast<i64>(s_mu) * b_blk);

    const c64 sp_scale{1.0 / static_cast<double>(nspin), 0.0};
    std::vector<double> h_w(nb);
    for (int mu0 = 0; mu0 < nmu; mu0 += s_mu) {
      const int sm = std::min(s_mu, nmu - mu0);
      const i64 sm64 = sm;
      double* d_Z_dst = d_Z + static_cast<i64>(mu0) * nfft;
      dev.zero(d_P1, static_cast<std::size_t>(nfft) * sm * sizeof(c64));
      dev.zero(d_P2, static_cast<std::size_t>(nfft) * sm * sizeof(c64));

      for (int sp = 0; sp < nspin; ++sp) {
        const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          c64* mu_src = d_u0_mu + static_cast<i64>(ks) * nb * nmu;
          const i64 nmu64 = nmu;

          for (int b = 0; b < nb; ++b) {
            const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
            h_w[b] = (f > 1.0e-6) ? 1.0 : 0.10;
          }
          dev.upload(d_wocc, h_w.data(), static_cast<std::size_t>(nb) * sizeof(double));

          for (int b0 = 0; b0 < nb; b0 += b_blk) {
            const int bc = std::min(b_blk, nb - b0);
            exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, b0, bc, d_uk_blk);
            if (mu0 == 0) {
              parallel_for(dev, nmu64 * bc, [=] __device__(i64 t) {
                const i64 mu = t % nmu64;
                const i64 bl = t / nmu64;
                mu_src[mu + (b0 + bl) * nmu64] = d_uk_blk[static_cast<i64>(d_idx_mu[mu]) + bl * nfft];
              });
            }
            parallel_for(dev, sm64 * bc, [=] __device__(i64 t) {
              const i64 m = t % sm64;
              const i64 bl = t / sm64;
              const i64 b = b0 + bl;
              const c64 v = mu_src[(mu0 + m) + b * nmu64];
              d_sub[t] = v;
              d_sub_w[t] = v * d_wocc[b];
            });
            gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, bc, sp_scale,
                         d_uk_blk, static_cast<int>(nfft), 0, d_sub_w, sm, 0,
                         c64{1.0, 0.0}, d_P1, static_cast<int>(nfft), 0, 1);
            gemm_batched(dev, 'N', 'C', static_cast<int>(nfft), sm, bc, sp_scale,
                         d_uk_blk, static_cast<int>(nfft), 0, d_sub, sm, 0,
                         c64{1.0, 0.0}, d_P2, static_cast<int>(nfft), 0, 1);
          }
        }
      }

      parallel_for(dev, nfft * sm, [=] __device__(i64 t) {
        const c64 p1 = d_P1[t], p2 = d_P2[t];
        d_Z_dst[t] = p1.re * p2.re + p1.im * p2.im;
      });
    }
  }
  dev.download(out.u0_mu.data(), d_u0_mu, out.u0_mu.size() * sizeof(c64));

  // Step 3: Form C = Z[idx_mu, :] (nmu x nmu real symmetric PSD) and regularized C_inv
  double* d_C = ar.alloc<double>(mm);
  double* d_C_inv = ar.alloc<double>(mm);
  {
    ArenaScope csc(ar);
    const i64 nmu64 = nmu;
    parallel_for(dev, mm, [=] __device__(i64 t) {
      const i64 r = t % nmu64;
      const i64 c = t / nmu64;
      const double v1 = d_Z[static_cast<i64>(d_idx_mu[r]) + c * nfft];
      const double v2 = d_Z[static_cast<i64>(d_idx_mu[c]) + r * nfft];
      d_C[t] = 0.5 * (v1 + v2);
    });
    double* d_ev = ar.alloc<double>(nmu);
    dense_solver::syevd_real(dev, d_C, nmu, d_ev);
    double lam_max = 1.0;
    dev.download(&lam_max, d_ev + (nmu - 1), sizeof(double));
    const double reg = 1.0e-9 * std::max(lam_max, 1.0e-12);
    double* d_vs = ar.alloc<double>(mm);
    parallel_for(dev, mm, [=] __device__(i64 t) {
      const i64 col = t / nmu64;
      const double ev = d_ev[col];
      const double inv_s = rsqrt(ev > reg ? ev : reg);
      d_vs[t] = d_C[t] * inv_s;
    });
    gemm_batched(dev, 'N', 'T', nmu, nmu, nmu, 1.0, d_vs, nmu, 0, d_vs, nmu, 0, 0.0, d_C_inv, nmu, 0, 1);
  }

  // Step 4: Separate compact LR Fourier table (|G| <= pcut_lr_cache, plus G=0) from optional extra MR shells!
  // Keeps persistent host/device zeta_g_act ~10x-60x smaller when MR-OS-Ring is active.
  out.pcut_cached = pcut_lr_cache;
  out.fft_to_act.assign(static_cast<std::size_t>(nfft), -1);
  const double pcut_lr2 = (pcut_lr_cache > 0.0) ? (pcut_lr_cache * pcut_lr_cache) : 1.0e30;
  const bool do_mr_stream = build_mr_v && (omega_hi_mr > omega_lo_mr + 1.0e-6);
  const Lattice sphere_lat_isdf = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
  const Mat3 B_s_isdf = sphere_lat_isdf.b();
  double q_bz_max = 0.0;
  for (int d = 0; d < 3; ++d) {
    const Vec3 brow{{B_s_isdf.m[d][0], B_s_isdf.m[d][1], B_s_isdf.m[d][2]}};
    q_bz_max += 0.5 * norm(brow);
  }
  const double pcut_mr = do_mr_stream ? std::max(pcut_lr_cache, 7.5 * omega_hi_mr + q_bz_max + 0.25) : 0.0;
  const double pcut_mr2 = pcut_mr * pcut_mr;
  std::vector<i32> mr_extra_miller;

  for (int i0 = 0; i0 < n1; ++i0) {
    const int m0 = (i0 <= n1 / 2) ? i0 : (i0 - n1);
    for (int i1 = 0; i1 < n2; ++i1) {
      const int m1 = (i1 <= n2 / 2) ? i1 : (i1 - n2);
      for (int i2 = 0; i2 < n3; ++i2) {
        const int m2 = (i2 <= n3 / 2) ? i2 : (i2 - n3);
        const Vec3 gv = vecmat({{static_cast<double>(m0), static_cast<double>(m1), static_cast<double>(m2)}}, B_s_isdf);
        const double g2 = dot(gv, gv);
        if (g2 <= pcut_lr2 || (m0 == 0 && m1 == 0 && m2 == 0)) {
          const int gidx = static_cast<int>(out.g_fft_idx.size());
          const int lidx = (i0 * n2 + i1) * n3 + i2;
          out.fft_to_act[lidx] = gidx;
          out.g_fft_idx.push_back(lidx);
          out.g_miller.push_back(m0);
          out.g_miller.push_back(m1);
          out.g_miller.push_back(m2);
        } else if (do_mr_stream && g2 <= pcut_mr2) {
          mr_extra_miller.push_back(m0);
          mr_extra_miller.push_back(m1);
          mr_extra_miller.push_back(m2);
        }
      }
    }
  }
  out.ng_act = static_cast<int>(out.g_fft_idx.size());
  out.z0.assign(nmu, 0.0);
  out.zeta_g_act.assign(static_cast<std::size_t>(out.ng_act) * nmu, c64{0.0, 0.0});

  // Step 5: Stream zeta = Z * C_inv in FFT-batch strips, run forward_real, and extract compact LR zeta_g_act.
  // If MR is active and extra MR shells fit in <= 64 MiB on GPU, gather them in the SAME FFT pass (zero extra FFTs!);
  // otherwise stream extra MR shells in <= 64 MiB GPU G-chunks directly into out.V_mr_q.
  const int n3h = n3 / 2 + 1;
  const i64 nhalf = wf.fft().half_size();
  // cuFFT D2Z requires 16-byte alignment per batch element; odd nfft has odd double stride so use batch=1.
  const int b_fft = (nfft % 2 == 0) ? std::min(nmu, std::min(16, std::max(1, wf.fft().max_batch()))) : 1;
  double* d_zeta_strip = ar.alloc<double>(nfft * b_fft);
  c64* d_zg_half = ar.alloc<c64>(nhalf * b_fft);
  c64* d_zg_out = ar.alloc<c64>(static_cast<i64>(out.ng_act) * b_fft);
  i32* d_g_miller = ar.alloc<i32>(3LL * out.ng_act);
  dev.upload(d_g_miller, out.g_miller.data(), out.g_miller.size() * sizeof(i32));

  const int ng_mr_extra = static_cast<int>(mr_extra_miller.size() / 3);
  const std::size_t rem_mr = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (64ULL << 20);
  const std::size_t mr_chunk_cap = std::min<std::size_t>(256ULL << 20, std::max<std::size_t>(64ULL << 20, rem_mr / 2));
  const std::size_t mr_elem_sz = use_isdf_mr_f32 ? sizeof(c32) : sizeof(c64);
  const int mr_chunk_g = std::max(1, static_cast<int>(mr_chunk_cap / std::max<std::size_t>(1, static_cast<std::size_t>(nmu) * mr_elem_sz)));
  const bool fuse_mr_extra = do_mr_stream && (ng_mr_extra > 0) && (ng_mr_extra <= mr_chunk_g);
  c64* d_zg_mr_fused = (fuse_mr_extra && !use_isdf_mr_f32) ? ar.alloc<c64>(static_cast<i64>(ng_mr_extra) * nmu) : nullptr;
  c32* d_zg_mr_fused32 = (fuse_mr_extra && use_isdf_mr_f32) ? ar.alloc<c32>(static_cast<i64>(ng_mr_extra) * nmu) : nullptr;
  i32* d_mr_fused_mil = fuse_mr_extra ? ar.alloc<i32>(3LL * ng_mr_extra) : nullptr;
  if (fuse_mr_extra) dev.upload(d_mr_fused_mil, mr_extra_miller.data(), mr_extra_miller.size() * sizeof(i32));

  const double inv_nf = 1.0 / static_cast<double>(nfft);
  const i64 ng_act64 = out.ng_act;
  const int g0_act = out.fft_to_act[0];
  std::vector<c64> h_strip(static_cast<std::size_t>(out.ng_act) * b_fft);

  auto extract_g_subset = [&](const i32* d_mil_sub, int ng_sub, int cnt, c64* d_dst, i64 dst_col_stride) {
    const i64 ng_s64 = ng_sub;
    parallel_for(dev, ng_s64 * cnt, [=] __device__(i64 t) {
      const i64 g = t % ng_s64;
      const i64 m = t / ng_s64;
      int i0 = d_mil_sub[3 * g + 0];
      if (i0 < 0) i0 += n1;
      int i1 = d_mil_sub[3 * g + 1];
      if (i1 < 0) i1 += n2;
      int i2 = d_mil_sub[3 * g + 2];
      if (i2 < 0) i2 += n3;
      const c64* box = d_zg_half + m * nhalf;
      c64 val;
      if (i2 <= n3 / 2) {
        val = box[(static_cast<i64>(i0) * n2 + i1) * n3h + i2];
      } else {
        const int j0 = (i0 == 0) ? 0 : (n1 - i0);
        const int j1 = (i1 == 0) ? 0 : (n2 - i1);
        const int j2 = n3 - i2;
        val = conj(box[(static_cast<i64>(j0) * n2 + j1) * n3h + j2]);
      }
      d_dst[g + m * dst_col_stride] = val * inv_nf;
    });
  };
  auto extract_g_subset32 = [&](const i32* d_mil_sub, int ng_sub, int cnt, c32* d_dst, i64 dst_col_stride) {
    const i64 ng_s64 = ng_sub;
    parallel_for(dev, ng_s64 * cnt, [=] __device__(i64 t) {
      const i64 g = t % ng_s64;
      const i64 m = t / ng_s64;
      int i0 = d_mil_sub[3 * g + 0];
      if (i0 < 0) i0 += n1;
      int i1 = d_mil_sub[3 * g + 1];
      if (i1 < 0) i1 += n2;
      int i2 = d_mil_sub[3 * g + 2];
      if (i2 < 0) i2 += n3;
      const c64* box = d_zg_half + m * nhalf;
      c64 val;
      if (i2 <= n3 / 2) {
        val = box[(static_cast<i64>(i0) * n2 + i1) * n3h + i2];
      } else {
        const int j0 = (i0 == 0) ? 0 : (n1 - i0);
        const int j1 = (i1 == 0) ? 0 : (n2 - i1);
        const int j2 = n3 - i2;
        val = conj(box[(static_cast<i64>(j0) * n2 + j1) * n3h + j2]);
      }
      val = val * inv_nf;
      d_dst[g + m * dst_col_stride] = c32{static_cast<float>(val.re), static_cast<float>(val.im)};
    });
  };

  for (int mu0 = 0; mu0 < nmu; mu0 += b_fft) {
    const int cnt = std::min(b_fft, nmu - mu0);
    gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), cnt, nmu, 1.0,
                 d_Z, static_cast<int>(nfft), 0, d_C_inv + static_cast<i64>(mu0) * nmu, nmu, 0,
                 0.0, d_zeta_strip, static_cast<int>(nfft), 0, 1);
    wf.fft().forward_real(d_zeta_strip, d_zg_half, cnt);
    extract_g_subset(d_g_miller, out.ng_act, cnt, d_zg_out, ng_act64);
    if (fuse_mr_extra) {
      if (use_isdf_mr_f32) {
        extract_g_subset32(d_mr_fused_mil, ng_mr_extra, cnt, d_zg_mr_fused32 + static_cast<i64>(mu0) * ng_mr_extra, ng_mr_extra);
      } else {
        extract_g_subset(d_mr_fused_mil, ng_mr_extra, cnt, d_zg_mr_fused + static_cast<i64>(mu0) * ng_mr_extra, ng_mr_extra);
      }
    }
    dev.download(h_strip.data(), d_zg_out, static_cast<std::size_t>(out.ng_act) * cnt * sizeof(c64));
    for (int m = 0; m < cnt; ++m) {
      std::memcpy(out.zeta_g_act.data() + static_cast<std::size_t>(mu0 + m) * out.ng_act,
                  h_strip.data() + static_cast<std::size_t>(m) * out.ng_act,
                  static_cast<std::size_t>(out.ng_act) * sizeof(c64));
      if (g0_act >= 0) out.z0[mu0 + m] = h_strip[static_cast<std::size_t>(m) * out.ng_act + g0_act].re;
    }
  }

  // Step 5b: Build V_mr_q[nk * nmu * nmu] by accumulating compact LR table + streamed MR extra shells!
  if (do_mr_stream) {
    out.has_v_mr = true;
    out.v_mr_omega_lo = omega_lo_mr;
    out.v_mr_omega_hi = omega_hi_mr;
    out.V_mr_q.assign(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0});

    const double inv_4lo2 = 0.25 / (omega_lo_mr * omega_lo_mr);
    const double inv_4hi2 = 0.25 / (omega_hi_mr * omega_hi_mr);
    const double v_mr_0 = kPi * (1.0 / (omega_lo_mr * omega_lo_mr) - 1.0 / (omega_hi_mr * omega_hi_mr));
    const double vcut = 1.0e-14;

    const bool mr_ibz_l2 = (bz_sym != nullptr && bz_sym->active && bz_sym->level2 &&
                            !s.have_basis_cell && bz_sym->q_ibz_rep.size() < static_cast<std::size_t>(nk));
    std::vector<int> uniq_q;
    std::vector<Vec3> uniq_qf;
    if (mr_ibz_l2) {
      for (int qi : bz_sym->q_ibz_rep) {
        uniq_q.push_back(qi);
        Vec3 qf{};
        for (int d = 0; d < 3; ++d) {
          const int qp = out.kpos[qi][d];
          qf[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
        }
        uniq_qf.push_back(qf);
      }
    } else {
      for (int qi = 0; qi < nk; ++qi) {
        if (qi > out.neg_q[qi]) continue;
        uniq_q.push_back(qi);
        Vec3 qf{};
        for (int d = 0; d < 3; ++d) {
          const int qp = out.kpos[qi][d];
          qf[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
        }
        uniq_qf.push_back(qf);
      }
    }

    ArenaScope mrsc(ar);
    c64* d_m = ar.alloc<c64>(mm);
    c32* d_m32 = use_isdf_mr_f32 ? ar.alloc<c32>(mm) : nullptr;
    c64* d_qph = ar.alloc<c64>(mm);
    std::vector<c64> h_m(static_cast<std::size_t>(mm));
    std::vector<c32> h_m32(use_isdf_mr_f32 ? static_cast<std::size_t>(mm) : 0);
    std::vector<i32> h_sel;
    std::vector<double> h_sv;

    auto accum_shell_chunk64 = [&](const c64* d_zg_blk, const i32* mil_ptr, int ng_blk) {
      if (ng_blk <= 0) return;
      h_sel.reserve(ng_blk);
      h_sv.reserve(ng_blk);
      const i64 ng_blk64 = ng_blk;
      for (std::size_t ui = 0; ui < uniq_q.size(); ++ui) {
        const int qi = uniq_q[ui];
        const Vec3& qf = uniq_qf[ui];
        h_sel.clear();
        h_sv.clear();
        for (int g = 0; g < ng_blk; ++g) {
          const Vec3 p = vecmat({{mil_ptr[3 * g + 0] + qf[0], mil_ptr[3 * g + 1] + qf[1], mil_ptr[3 * g + 2] + qf[2]}}, B);
          const double p2 = dot(p, p);
          const double v = (p2 > 1.0e-14)
              ? (kFourPi / p2) * std::exp(-inv_4hi2 * p2) * (-std::expm1(-(inv_4lo2 - inv_4hi2) * p2))
              : v_mr_0;
          if (v > vcut) {
            h_sel.push_back(g);
            h_sv.push_back(std::sqrt(v / vol));
          }
        }
        const int nsel = static_cast<int>(h_sel.size());
        if (nsel == 0) continue;
        ArenaScope qsc(ar);
        i32* d_sel = ar.alloc<i32>(nsel);
        double* d_sv = ar.alloc<double>(nsel);
        dev.upload(d_sel, h_sel.data(), h_sel.size() * sizeof(i32));
        dev.upload(d_sv, h_sv.data(), h_sv.size() * sizeof(double));
        const i64 nsel64 = nsel;
        if (use_isdf_mr_f32) {
          c32* d_a32 = ar.alloc<c32>(static_cast<i64>(nsel) * nmu);
          parallel_for(dev, nsel64 * nmu, [=] __device__(i64 t) {
            const i64 a = t % nsel64;
            const i64 mu = t / nsel64;
            const c64 v = d_zg_blk[d_sel[a] + mu * ng_blk64] * d_sv[a];
            d_a32[t] = c32{static_cast<float>(v.re), static_cast<float>(v.im)};
          });
          gemm_batched(dev, 'C', 'N', nmu, nmu, nsel, c32{1.0f, 0.0f},
                       d_a32, nsel, 0, d_a32, nsel, 0, c32{0.0f, 0.0f}, d_m32, nmu, 0, 1);
          dev.download(h_m32.data(), d_m32, static_cast<std::size_t>(mm) * sizeof(c32));
          c64* dst = out.V_mr_q.data() + static_cast<std::size_t>(qi) * mm;
          for (i64 p = 0; p < mm; ++p) {
            dst[p].re += static_cast<double>(h_m32[p].re);
            dst[p].im += static_cast<double>(h_m32[p].im);
          }
        } else {
          c64* d_a = ar.alloc<c64>(static_cast<i64>(nsel) * nmu);
          parallel_for(dev, nsel64 * nmu, [=] __device__(i64 t) {
            const i64 a = t % nsel64;
            const i64 mu = t / nsel64;
            d_a[t] = d_zg_blk[d_sel[a] + mu * ng_blk64] * d_sv[a];
          });
          gemm_batched(dev, 'C', 'N', nmu, nmu, nsel, c64{1.0, 0.0},
                       d_a, nsel, 0, d_a, nsel, 0, c64{0.0, 0.0}, d_m, nmu, 0, 1);
          dev.download(h_m.data(), d_m, static_cast<std::size_t>(mm) * sizeof(c64));
          c64* dst = out.V_mr_q.data() + static_cast<std::size_t>(qi) * mm;
          for (i64 p = 0; p < mm; ++p) dst[p] += h_m[p];
        }
      }
    };
    auto accum_shell_chunk32 = [&](const c32* d_zg_blk32, const i32* mil_ptr, int ng_blk) {
      if (ng_blk <= 0) return;
      h_sel.reserve(ng_blk);
      h_sv.reserve(ng_blk);
      const i64 ng_blk64 = ng_blk;
      for (std::size_t ui = 0; ui < uniq_q.size(); ++ui) {
        const int qi = uniq_q[ui];
        const Vec3& qf = uniq_qf[ui];
        h_sel.clear();
        h_sv.clear();
        for (int g = 0; g < ng_blk; ++g) {
          const Vec3 p = vecmat({{mil_ptr[3 * g + 0] + qf[0], mil_ptr[3 * g + 1] + qf[1], mil_ptr[3 * g + 2] + qf[2]}}, B);
          const double p2 = dot(p, p);
          const double v = (p2 > 1.0e-14)
              ? (kFourPi / p2) * std::exp(-inv_4hi2 * p2) * (-std::expm1(-(inv_4lo2 - inv_4hi2) * p2))
              : v_mr_0;
          if (v > vcut) {
            h_sel.push_back(g);
            h_sv.push_back(std::sqrt(v / vol));
          }
        }
        const int nsel = static_cast<int>(h_sel.size());
        if (nsel == 0) continue;
        ArenaScope qsc(ar);
        i32* d_sel = ar.alloc<i32>(nsel);
        double* d_sv = ar.alloc<double>(nsel);
        c32* d_a32 = ar.alloc<c32>(static_cast<i64>(nsel) * nmu);
        dev.upload(d_sel, h_sel.data(), h_sel.size() * sizeof(i32));
        dev.upload(d_sv, h_sv.data(), h_sv.size() * sizeof(double));
        const i64 nsel64 = nsel;
        parallel_for(dev, nsel64 * nmu, [=] __device__(i64 t) {
          const i64 a = t % nsel64;
          const i64 mu = t / nsel64;
          const float svf = static_cast<float>(d_sv[a]);
          const c32 z = d_zg_blk32[d_sel[a] + mu * ng_blk64];
          d_a32[t] = c32{z.re * svf, z.im * svf};
        });
        gemm_batched(dev, 'C', 'N', nmu, nmu, nsel, c32{1.0f, 0.0f},
                     d_a32, nsel, 0, d_a32, nsel, 0, c32{0.0f, 0.0f}, d_m32, nmu, 0, 1);
        dev.download(h_m32.data(), d_m32, static_cast<std::size_t>(mm) * sizeof(c32));
        c64* dst = out.V_mr_q.data() + static_cast<std::size_t>(qi) * mm;
        for (i64 p = 0; p < mm; ++p) {
          dst[p].re += static_cast<double>(h_m32[p].re);
          dst[p].im += static_cast<double>(h_m32[p].im);
        }
      }
    };

    // 1. Accumulate compact LR G-set
    {
      ArenaScope lrsc(ar);
      c64* d_zg_lr = ar.alloc<c64>(static_cast<i64>(out.ng_act) * nmu);
      dev.upload(d_zg_lr, out.zeta_g_act.data(), out.zeta_g_act.size() * sizeof(c64));
      accum_shell_chunk64(d_zg_lr, out.g_miller.data(), out.ng_act);
    }

    // 2. Accumulate extra MR shells (either fused above or streamed in <= 256 MiB chunks)
    if (fuse_mr_extra) {
      if (use_isdf_mr_f32) {
        accum_shell_chunk32(d_zg_mr_fused32, mr_extra_miller.data(), ng_mr_extra);
      } else {
        accum_shell_chunk64(d_zg_mr_fused, mr_extra_miller.data(), ng_mr_extra);
      }
    } else if (ng_mr_extra > 0) {
      ArenaScope chsc(ar);
      c64* d_zg_chk = use_isdf_mr_f32 ? nullptr : ar.alloc<c64>(static_cast<i64>(mr_chunk_g) * nmu);
      c32* d_zg_chk32 = use_isdf_mr_f32 ? ar.alloc<c32>(static_cast<i64>(mr_chunk_g) * nmu) : nullptr;
      i32* d_mil_chk = ar.alloc<i32>(3LL * mr_chunk_g);
      for (int g0 = 0; g0 < ng_mr_extra; g0 += mr_chunk_g) {
        const int gc = std::min(mr_chunk_g, ng_mr_extra - g0);
        dev.upload(d_mil_chk, mr_extra_miller.data() + 3LL * g0, static_cast<std::size_t>(3 * gc) * sizeof(i32));
        for (int mu0 = 0; mu0 < nmu; mu0 += b_fft) {
          const int cnt = std::min(b_fft, nmu - mu0);
          gemm_batched(dev, 'N', 'N', static_cast<int>(nfft), cnt, nmu, 1.0,
                       d_Z, static_cast<int>(nfft), 0, d_C_inv + static_cast<i64>(mu0) * nmu, nmu, 0,
                       0.0, d_zeta_strip, static_cast<int>(nfft), 0, 1);
          wf.fft().forward_real(d_zeta_strip, d_zg_half, cnt);
          if (use_isdf_mr_f32) {
            extract_g_subset32(d_mil_chk, gc, cnt, d_zg_chk32 + static_cast<i64>(mu0) * gc, gc);
          } else {
            extract_g_subset(d_mil_chk, gc, cnt, d_zg_chk + static_cast<i64>(mu0) * gc, gc);
          }
        }
        if (use_isdf_mr_f32) {
          accum_shell_chunk32(d_zg_chk32, mr_extra_miller.data() + 3LL * g0, gc);
        } else {
          accum_shell_chunk64(d_zg_chk, mr_extra_miller.data() + 3LL * g0, gc);
        }
      }
    }

    // 3. Apply q_phase once per unique q, symmetrize Hermitian, and mirror neg_q
    for (int qi : uniq_q) {
      c64* dst = out.V_mr_q.data() + static_cast<std::size_t>(qi) * mm;
      dev.upload(d_m, dst, static_cast<std::size_t>(mm) * sizeof(c64));
      dev.upload(d_qph, out.q_phase.data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
      parallel_for(dev, mm, [=] __device__(i64 i) { d_m[i] = d_m[i] * d_qph[i]; });
      symmetrize_herm_one(dev, d_m, nmu);
      dev.download(dst, d_m, static_cast<std::size_t>(mm) * sizeof(c64));
      const int qinv = out.neg_q[qi];
      if (qinv != qi) {
        c64* dst_inv = out.V_mr_q.data() + static_cast<std::size_t>(qinv) * mm;
        for (i64 p = 0; p < mm; ++p) dst_inv[p] = conj(dst[p]);
      }
    }
  }

  return out;
}

// =============================================================================
// 2. Bloch-ISDF Coulomb Matrix Builder V_q[nk][nmu x nmu] on GPU
// =============================================================================

std::vector<c64> build_isdf_coulomb_q_v7(System& s, const PeriodicIsdfV7& isdf,
                                         int kernel_type, double omega_lo, double omega_hi,
                                         const PwBasis* full_basis_override) {
  if (kernel_type == 2 && isdf.has_v_mr &&
      std::abs(isdf.v_mr_omega_lo - omega_lo) <= 1.0e-12 &&
      std::abs(isdf.v_mr_omega_hi - omega_hi) <= 1.0e-12) {
    return isdf.V_mr_q;
  }
  Device& dev = *s.dev;
  const PwBasis& full = full_basis_override ? *full_basis_override : *s.basis;
  const Mat3 B = full.lattice().b();
  const int nk = isdf.nk;
  const int nmu = isdf.nmu;
  const int ng_act = isdf.ng_act;
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const double vol = isdf.vol;

  const double chi_lr = (kernel_type == 0) ? exchange_zero_mode_lr(full.lattice(), isdf.mesh, omega_lo) : 0.0;
  std::vector<c64> V_q(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0});
  if (ng_act == 0 || nmu == 0) return V_q;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Upload zeta_g_act [ng_act x nmu] once
  c64* d_zg = ar.alloc<c64>(static_cast<i64>(ng_act) * nmu);
  dev.upload(d_zg, isdf.zeta_g_act.data(), isdf.zeta_g_act.size() * sizeof(c64));
  c64* d_m = ar.alloc<c64>(mm);
  c64* d_qph = ar.alloc<c64>(mm);

  const double inv_4lo2 = (omega_lo > 0.0) ? (0.25 / (omega_lo * omega_lo)) : 0.0;
  const double inv_4hi2 = (omega_hi > 0.0) ? (0.25 / (omega_hi * omega_hi)) : 0.0;
  const double v_mr_0 = (kernel_type == 2 && omega_hi > omega_lo)
      ? (kPi * (1.0 / (omega_lo * omega_lo) - 1.0 / (omega_hi * omega_hi))) : 0.0;

  std::vector<i32> h_sel;
  std::vector<double> h_sv;
  h_sel.reserve(ng_act);
  h_sv.reserve(ng_act);

  for (int qi = 0; qi < nk; ++qi) {
    if (qi > isdf.neg_q[qi]) continue;
    const bool is_q0 = (isdf.kpos[qi][0] == 0 && isdf.kpos[qi][1] == 0 && isdf.kpos[qi][2] == 0);
    Vec3 qf{};
    for (int d = 0; d < 3; ++d) {
      const int qp = isdf.kpos[qi][d];
      qf[d] = static_cast<double>(qp > isdf.mesh[d] / 2 ? qp - isdf.mesh[d] : qp) / static_cast<double>(isdf.mesh[d]);
    }

    h_sel.clear();
    h_sv.clear();
    double vmax = 0.0;
    std::vector<double> vq(ng_act, 0.0);
    for (int g = 0; g < ng_act; ++g) {
      const int m0 = isdf.g_miller[3 * g + 0];
      const int m1 = isdf.g_miller[3 * g + 1];
      const int m2 = isdf.g_miller[3 * g + 2];
      const Vec3 p = vecmat({{m0 + qf[0], m1 + qf[1], m2 + qf[2]}}, B);
      const double p2 = dot(p, p);
      double v = 0.0;
      if (kernel_type == 0) {
        if (p2 > 1.0e-14) v = (kFourPi / p2) * std::exp(-inv_4lo2 * p2);
        else if (is_q0) v = vol * nk * chi_lr;
      } else if (kernel_type == 1) {
        if (p2 > 1.0e-14) v = (kFourPi / p2) * std::exp(-inv_4lo2 * p2);
      } else if (kernel_type == 2) {
        if (omega_hi > omega_lo) {
          if (p2 > 1.0e-14) v = (kFourPi / p2) * std::exp(-inv_4hi2 * p2) * (-std::expm1(-(inv_4lo2 - inv_4hi2) * p2));
          else v = v_mr_0;
        }
      }
      vq[g] = v;
      if (std::abs(v) > vmax) vmax = std::abs(v);
    }
    const double vcut = 1.0e-13 * std::max(1.0, vmax);
    for (int g = 0; g < ng_act; ++g) {
      if (vq[g] > vcut) {
        h_sel.push_back(g);
        h_sv.push_back(std::sqrt(vq[g] / vol));
      }
    }
    const int nsel = static_cast<int>(h_sel.size());
    if (nsel == 0) continue;

    ArenaScope qsc(ar);
    i32* d_sel = ar.alloc<i32>(nsel);
    double* d_sv = ar.alloc<double>(nsel);
    c64* d_a = ar.alloc<c64>(static_cast<i64>(nsel) * nmu);
    dev.upload(d_sel, h_sel.data(), h_sel.size() * sizeof(i32));
    dev.upload(d_sv, h_sv.data(), h_sv.size() * sizeof(double));
    const i64 nsel64 = nsel;
    const i64 ng_act64 = ng_act;
    parallel_for(dev, nsel64 * nmu, [=] __device__(i64 t) {
      const i64 a = t % nsel64;
      const i64 mu = t / nsel64;
      d_a[t] = d_zg[d_sel[a] + mu * ng_act64] * d_sv[a];
    });
    gemm_batched(dev, 'C', 'N', nmu, nmu, nsel, c64{1.0, 0.0},
                 d_a, nsel, 0, d_a, nsel, 0, c64{0.0, 0.0}, d_m, nmu, 0, 1);

    dev.upload(d_qph, isdf.q_phase.data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
    parallel_for(dev, mm, [=] __device__(i64 i) { d_m[i] = d_m[i] * d_qph[i]; });
    symmetrize_herm_one(dev, d_m, nmu);

    c64* dst = V_q.data() + static_cast<std::size_t>(qi) * mm;
    dev.download(dst, d_m, static_cast<std::size_t>(mm) * sizeof(c64));
    const int qinv = isdf.neg_q[qi];
    if (qinv != qi) {
      c64* dst_inv = V_q.data() + static_cast<std::size_t>(qinv) * mm;
      for (i64 p = 0; p < mm; ++p) dst_inv[p] = conj(dst[p]);
    }
  }
  return V_q;
}

// =============================================================================
// 3. O(N_k log N_k N_mu^2) GPU Bloch-ISDF Exchange Action K[V_q]
// =============================================================================

double apply_isdf_exchange_v7(System& s, const PeriodicIsdfV7& isdf,
                              const std::vector<c64>& V_q, const c64* d_u,
                              const double* occ, c64* d_k_mat,
                              const PwBasis* full_basis_override,
                              const std::vector<int>* ka_subset,
                              const std::vector<double>* ka_weights) {
  Device& dev = *s.dev;
  const PwBasis& full = full_basis_override ? *full_basis_override : *s.basis;
  const int nspin = isdf.nspin;
  const int nk = isdf.nk;
  const int nb = isdf.nb;
  const int nmu = isdf.nmu;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const i64 sb = static_cast<i64>(nb) * nb;
  const auto& kw = full.kweight();
  const int n_ka = ka_subset ? static_cast<int>(ka_subset->size()) : nk;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  // Pack V_q into 3D k-mesh [mm][nk] (nk fastest) and forward FFT over k-mesh
  c64* d_v_mesh = ar.alloc<c64>(mm * nk);
  {
    std::vector<c64> h_vm(static_cast<std::size_t>(mm) * nk);
    for (int qi = 0; qi < nk; ++qi) {
      const int code = (isdf.kpos[qi][0] * isdf.mesh[1] + isdf.kpos[qi][1]) * isdf.mesh[2] + isdf.kpos[qi][2];
      const c64* src = V_q.data() + static_cast<std::size_t>(qi) * mm;
      for (i64 p = 0; p < mm; ++p) h_vm[static_cast<std::size_t>(p) * nk + code] = src[p];
    }
    dev.upload(d_v_mesh, h_vm.data(), h_vm.size() * sizeof(c64));
  }
  if (nk > 1) {
    isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_v_mesh);
  }

  c64* d_u0_mu = ar.alloc<c64>(static_cast<i64>(nspin * nk) * nb * nmu);
  c64* d_ph = ar.alloc<c64>(static_cast<i64>(nk) * nmu);
  dev.upload(d_u0_mu, isdf.u0_mu.data(), isdf.u0_mu.size() * sizeof(c64));
  dev.upload(d_ph, isdf.phi_phase.data(), isdf.phi_phase.size() * sizeof(c64));

  c64* d_g_mesh = ar.alloc<c64>(mm * nk);
  c64* d_phi0_k = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
  c64* d_phic_k = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
  c64* d_tmp_mb = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
  c64* d_mat_m = ar.alloc<c64>(mm);
  double* d_sf = ar.alloc<double>(nb);

  double e_x = 0.0;
  const i64 nmu64 = nmu;
  const double conv_scale = (nk > 1) ? (-1.0 / (static_cast<double>(nk) * static_cast<double>(nk))) : -1.0;

  for (int sp = 0; sp < nspin; ++sp) {
    dev.zero(d_g_mesh, static_cast<std::size_t>(mm * nk) * sizeof(c64));
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      std::vector<double> h_sf(nb, 0.0);
      bool any_occ = false;
      for (int b = 0; b < nb; ++b) {
        const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
        if (f > 1.0e-12) {
          h_sf[b] = std::sqrt(f);
          any_occ = true;
        }
      }
      if (!any_occ) continue;
      const c64* u0_k = d_u0_mu + static_cast<i64>(ks) * nmu * nb;
      const c64* ph_k = d_ph + static_cast<i64>(k) * nmu;
      parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
        const i64 mu = t % nmu64;
        d_phi0_k[t] = u0_k[t] * ph_k[mu];
      });
      if (d_u != nullptr) {
        gemm_batched(dev, 'N', 'N', nmu, nb, nb, c64{1.0, 0.0},
                     d_phi0_k, nmu, 0, d_u + static_cast<i64>(ks) * sb, nb, 0, c64{0.0, 0.0}, d_phic_k, nmu, 0, 1);
      } else {
        dev.copy(d_phic_k, d_phi0_k, static_cast<std::size_t>(nmu) * nb * sizeof(c64));
      }
      dev.upload(d_sf, h_sf.data(), static_cast<std::size_t>(nb) * sizeof(double));
      parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
        const i64 b = t / nmu64;
        d_phic_k[t] = d_phic_k[t] * d_sf[b];
      });
      gemm_batched(dev, 'N', 'C', nmu, nmu, nb, c64{1.0, 0.0},
                   d_phic_k, nmu, 0, d_phic_k, nmu, 0, c64{0.0, 0.0}, d_mat_m, nmu, 0, 1);
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_g_mesh[p * nk + code] = d_mat_m[p]; });
    }

    if (nk > 1) {
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/false, d_g_mesh);
      parallel_for(dev, mm * nk, [=] __device__(i64 i) { d_g_mesh[i] = d_v_mesh[i] * d_g_mesh[i]; });
      isdf_kmesh_fft3d(dev, isdf.mesh[0], isdf.mesh[1], isdf.mesh[2], static_cast<int>(mm), /*inverse=*/true, d_g_mesh);
    } else {
      parallel_for(dev, mm, [=] __device__(i64 i) { d_g_mesh[i] = d_v_mesh[i] * d_g_mesh[i]; });
    }

    // Project M_k into parent Phi0_k basis: K_k = Phi0_k^H * M_k * Phi0_k
    c64* d_ku = ar.alloc<c64>(sb);
    for (int ia = 0; ia < n_ka; ++ia) {
      const int k = ka_subset ? (*ka_subset)[ia] : ia;
      const double wk = ka_weights ? (*ka_weights)[ia] : kw[k];
      const int ks = sp * nk + k;
      const int ks_out = sp * n_ka + ia;
      const int code = (isdf.kpos[k][0] * isdf.mesh[1] + isdf.kpos[k][1]) * isdf.mesh[2] + isdf.kpos[k][2];
      parallel_for(dev, mm, [=] __device__(i64 p) { d_mat_m[p] = d_g_mesh[p * nk + code] * conv_scale; });
      const c64* u0_k = d_u0_mu + static_cast<i64>(ks) * nmu * nb;
      const c64* ph_k = d_ph + static_cast<i64>(k) * nmu;
      parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
        const i64 mu = t % nmu64;
        d_phi0_k[t] = u0_k[t] * ph_k[mu];
      });
      c64* d_kk = d_k_mat + static_cast<i64>(ks_out) * sb;
      gemm_batched(dev, 'N', 'N', nmu, nb, nmu, c64{1.0, 0.0},
                   d_mat_m, nmu, 0, d_phi0_k, nmu, 0, c64{0.0, 0.0}, d_tmp_mb, nmu, 0, 1);
      gemm_batched(dev, 'C', 'N', nb, nb, nmu, c64{1.0, 0.0},
                   d_phi0_k, nmu, 0, d_tmp_mb, nmu, 0, c64{0.0, 0.0}, d_kk, nb, 0, 1);
      symmetrize_herm_one(dev, d_kk, nb);

      // E_x += 0.5 * w_k * g_s * sum_j f_j * Re((U^H K U)_{jj})
      std::vector<double> h_f(nb);
      for (int b = 0; b < nb; ++b) h_f[b] = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
      dev.upload(d_sf, h_f.data(), static_cast<std::size_t>(nb) * sizeof(double));
      if (d_u != nullptr) {
        const c64* uk = d_u + static_cast<i64>(ks) * sb;
        gemm_batched(dev, 'N', 'N', nb, nb, nb, c64{1.0, 0.0}, d_kk, nb, 0, uk, nb, 0, c64{0.0, 0.0}, d_ku, nb, 0, 1);
        const i64 nb64 = nb;
        const auto tr = reduce_sum<1>(dev, sb, [=] __device__(i64 t, double* acc) {
          const i64 j = t / nb64;
          acc[0] += d_sf[j] * (uk[t].re * d_ku[t].re + uk[t].im * d_ku[t].im);
        });
        e_x += 0.5 * wk * g_s * tr[0];
      } else {
        const i64 nb64 = nb;
        const auto tr = reduce_sum<1>(dev, nb64, [=] __device__(i64 j, double* acc) {
          acc[0] += d_sf[j] * d_kk[j + j * nb64].re;
        });
        e_x += 0.5 * wk * g_s * tr[0];
      }
    }
  }
  return e_x;
}

// =============================================================================
// 3b. Residual-Checked Bloch-ISDF Rank Diagnostic (Yeh & Morales, JCTC 19, 6197 (2023), arXiv:2306.04880)
// =============================================================================
// Evaluates ||V^{1/2} (Pi_G^{ISDF}(q, i*w_probe) - Pi_G^{exact}(q, i*w_probe)) V^{1/2}||_F
//         / max(||V^{1/2} Pi_G^{exact}(q, i*w_probe) V^{1/2}||_F, 1e-12)
// at up to two representative q-points (q = 0 and the maximum-|q| unique zone-boundary point).
double check_isdf_rank_residual_v7(System& s, const PeriodicIsdfV7& isdf,
                                   const c64* psi_full, const c64* d_u_rot,
                                   const double* energies, const double* occ,
                                   const double* dos_weight, const std::array<int, 3>& mesh,
                                   double omega_lo, double pcut_sigma, int ncore,
                                   const PwBasis* full_basis_override,
                                   WaveFft* full_wfft_override) {
  (void)dos_weight;
  if (!isdf.built || isdf.nmu <= 0) return 0.0;
  Device& dev = *s.dev;
  ScopedTimer timer_chk(dev, "v7: isdf_rank_check");
  const PwBasis& full = full_basis_override ? *full_basis_override : *s.basis;
  WaveFft& wf = full_wfft_override ? *full_wfft_override : *s.wfft;
  const int nspin = isdf.nspin;
  const int nk = isdf.nk;
  const int nks = nspin * nk;
  const int nb = isdf.nb;
  const int nmu = isdf.nmu;
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const auto dims = full.fft_dims();
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
  const i64 nfft = static_cast<i64>(n1) * n2 * n3;
  const double vol = isdf.vol;
  const double inv_vol_nk = 1.0 / (vol * static_cast<double>(nk));
  const int npw_full = full.npw_pad();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;
  const Mat3 B = full.lattice().b();
  const auto& kfrac = full.kfrac();

  double pcut = pcut_sigma * omega_lo;
  const double est_ng = (kFourPi / 3.0) * (pcut * pcut * pcut) * vol / (kTwoPi * kTwoPi * kTwoPi);
  if (est_ng > 900.0) pcut = std::min(pcut, 6.2 * omega_lo);

  // Choose probe q-points: q = 0 and max-|q| inversion-unique point
  int qi_zero = -1, qi_max = -1;
  double max_q2 = -1.0;
  for (int qi = 0; qi < nk; ++qi) {
    if (qi > isdf.neg_q[qi]) continue;
    if (isdf.kpos[qi][0] == 0 && isdf.kpos[qi][1] == 0 && isdf.kpos[qi][2] == 0) {
      qi_zero = qi;
    } else {
      Vec3 qf{};
      for (int d = 0; d < 3; ++d) {
        const int qp = isdf.kpos[qi][d];
        qf[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
      }
      const Vec3 qc = vecmat(qf, B);
      const double q2 = dot(qc, qc);
      if (q2 > max_q2) {
        max_q2 = q2;
        qi_max = qi;
      }
    }
  }
  std::vector<int> probe_qs;
  if (qi_zero >= 0) probe_qs.push_back(qi_zero);
  if (qi_max >= 0) probe_qs.push_back(qi_max);
  if (probe_qs.empty()) return 0.0;

  Arena& ar = dev.arena();
  ArenaScope top_sc(ar);

  // Build current Bloch orbitals at r_mu
  c64* d_phi_cur_mu = ar.alloc<c64>(static_cast<i64>(nks) * nmu * nb);
  {
    ArenaScope psc(ar);
    c64* d_u0_mu = ar.alloc<c64>(static_cast<i64>(nks) * nmu * nb);
    c64* d_ph = ar.alloc<c64>(static_cast<i64>(nk) * nmu);
    dev.upload(d_u0_mu, isdf.u0_mu.data(), isdf.u0_mu.size() * sizeof(c64));
    dev.upload(d_ph, isdf.phi_phase.data(), isdf.phi_phase.size() * sizeof(c64));
    const i64 nmu64 = nmu;
    const i64 sb = static_cast<i64>(nb) * nb;
    c64* tmp_k = d_u_rot ? ar.alloc<c64>(static_cast<i64>(nmu) * nb) : nullptr;
    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        const c64* u0_k = d_u0_mu + static_cast<i64>(ks) * nmu * nb;
        const c64* ph_k = d_ph + static_cast<i64>(k) * nmu;
        c64* dst_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
        if (d_u_rot) {
          gemm_batched(dev, 'N', 'N', nmu, nb, nb, c64{1.0, 0.0},
                       u0_k, nmu, 0, d_u_rot + static_cast<i64>(ks) * sb, nb, 0, c64{0.0, 0.0}, tmp_k, nmu, 0, 1);
          parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
            dst_k[t] = tmp_k[t] * ph_k[t % nmu64];
          });
        } else {
          parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
            dst_k[t] = u0_k[t] * ph_k[t % nmu64];
          });
        }
      }
    }
  }

  c64* d_u_left = ar.alloc<c64>(static_cast<i64>(nb) * nfft);
  c64* d_u_right = ar.alloc<c64>(static_cast<i64>(nb) * nfft);
  constexpr double w_probe = 0.5;  // midpoint of Gauss-Legendre frequency quadrature (Ha)
  const double w2_probe = w_probe * w_probe;
  double max_rel_err = 0.0;

  for (int qi : probe_qs) {
    Vec3 q_frac{};
    for (int d = 0; d < 3; ++d) {
      const int qp = isdf.kpos[qi][d];
      q_frac[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
    }
    const Vec3 q_cart = vecmat(q_frac, B);
    const Lattice sphere_lat_rc = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
    const LrSphereV7 sp_g = build_lr_sphere_v7(full.lattice(), sphere_lat_rc, q_frac, omega_lo, pcut);
    const int ng = sp_g.ng();
    if (ng == 0) continue;

    ArenaScope qsc(ar);
    const i64 ngg = static_cast<i64>(ng) * ng;
    c64* d_Pi_ex = ar.alloc_zero<c64>(ngg);
    c64* d_Pi_mu = ar.alloc_zero<c64>(mm);

    // Sample a bounded deterministic subset of k-points so the exact-FFT residual check stays < 0.2 s
    // even for large supercells (e.g. LiMn2O4) while faithfully probing the pair-product subspace.
    const int est_nt = std::max(1, (nb / 2) * std::max(1, nb - nb / 2));
    const int max_k_probe = std::min(nk, std::max(1, std::min(4, 2000 / std::max(1, nspin * est_nt))));
    std::vector<int> probe_ks;
    for (int ik = 0; ik < max_k_probe; ++ik) {
      probe_ks.push_back((ik * nk) / max_k_probe);
    }

    for (int sp = 0; sp < nspin; ++sp) {
      const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
      for (int k : probe_ks) {
        const int kp = isdf.kslot[shifted_code(isdf.kpos[k], isdf.kpos[qi], +1, mesh)];
        const int ks = sp * nk + k;
        const int ksp = sp * nk + kp;
        std::vector<int> ns, ms;
        std::vector<double> wd;
        for (int n = ncore; n < nb; ++n) {
          const double fn = std::clamp(occ[ks * nb + n] / g_s, 0.0, 1.0);
          const double en = energies[ks * nb + n];
          for (int m = ncore; m < nb; ++m) {
            const double fm = std::clamp(occ[ksp * nb + m] / g_s, 0.0, 1.0);
            const double df = fn - fm;
            const double de = energies[ksp * nb + m] - en;
            const double num = g_s * df * de;
            if (num > 1.0e-14 && std::abs(de) > 1.0e-9) {
              ns.push_back(n);
              ms.push_back(m);
              wd.push_back(num * inv_vol_nk / (de * de + w2_probe));
            }
          }
        }
        const int nt = static_cast<int>(ns.size());
        if (nt == 0) continue;

        ArenaScope ksc(ar);
        double* d_wd = ar.alloc<double>(nt);
        dev.upload(d_wd, wd.data(), wd.size() * sizeof(double));
        i32* d_ns = ar.alloc<i32>(nt);
        i32* d_ms = ar.alloc<i32>(nt);
        dev.upload(d_ns, ns.data(), ns.size() * sizeof(i32));
        dev.upload(d_ms, ms.data(), ms.size() * sizeof(i32));

        // ISDF Pi_mu
        c64* d_M_mu = ar.alloc<c64>(static_cast<i64>(nmu) * nt);
        c64* d_M_sc = ar.alloc<c64>(static_cast<i64>(std::max(ng, nmu)) * nt);
        const c64* phi_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
        const c64* phi_kp = d_phi_cur_mu + static_cast<i64>(ksp) * nmu * nb;
        const i64 nmu64 = nmu;
        parallel_for(dev, nmu64 * nt, [=] __device__(i64 idx) {
          const i64 mu = idx % nmu64;
          const i64 t = idx / nmu64;
          const c64 v = conj_mul(phi_k[mu + static_cast<i64>(d_ns[t]) * nmu64],
                                 phi_kp[mu + static_cast<i64>(d_ms[t]) * nmu64]);
          d_M_mu[idx] = v;
          d_M_sc[idx] = v * d_wd[t];
        });
        gemm_batched(dev, 'N', 'C', nmu, nmu, nt, c64{1.0, 0.0},
                     d_M_sc, nmu, 0, d_M_mu, nmu, 0, c64{1.0, 0.0}, d_Pi_mu, nmu, 0, 1);

        // Exact-FFT Pi_ex
        int fold[3];
        for (int d = 0; d < 3; ++d)
          fold[d] = static_cast<int>(std::llround(kfrac[kp][d] - kfrac[k][d] - q_frac[d]));
        std::vector<i32> h_sidx(ng);
        for (int g = 0; g < ng; ++g) {
          const int i0 = wrap_mod(sp_g.miller[3 * g + 0] - fold[0], n1);
          const int i1 = wrap_mod(sp_g.miller[3 * g + 1] - fold[1], n2);
          const int i2 = wrap_mod(sp_g.miller[3 * g + 2] - fold[2], n3);
          h_sidx[g] = (i0 * n2 + i1) * n3 + i2;
        }
        i32* d_sidx = ar.alloc<i32>(ng);
        dev.upload(d_sidx, h_sidx.data(), h_sidx.size() * sizeof(i32));
        c64* d_M_g = ar.alloc<c64>(static_cast<i64>(ng) * nt);
        exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, 0, nb, d_u_left);
        const c64* u_right = (kp == k) ? d_u_left : d_u_right;
        if (kp != k) exchange_orbitals<c64>(dev, wf, psi_sp, nb, kp, 0, nb, d_u_right);
        const int bmax = std::max(1, wf.batch());
        c64* box = wf.buffer();
        const double inv_nf = 1.0 / static_cast<double>(nfft);
        const i64 ng64 = ng;
        for (int t0 = 0; t0 < nt; t0 += bmax) {
          const int cnt = std::min(bmax, nt - t0);
          parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 idx) {
            const i64 j = idx / nfft;
            const i64 r = idx - j * nfft;
            box[idx] = conj_mul(d_u_left[r + static_cast<i64>(d_ns[t0 + j]) * nfft],
                                u_right[r + static_cast<i64>(d_ms[t0 + j]) * nfft]);
          });
          wf.fft().forward(box, cnt);
          c64* dst_c = d_M_g + static_cast<i64>(t0) * ng;
          parallel_for(dev, ng64 * cnt, [=] __device__(i64 idx) {
            const i64 g = idx % ng64;
            const i64 j = idx / ng64;
            dst_c[idx] = box[j * nfft + d_sidx[g]] * inv_nf;
          });
        }
        parallel_for(dev, ng64 * nt, [=] __device__(i64 idx) {
          d_M_sc[idx] = d_M_g[idx] * d_wd[idx / ng64];
        });
        gemm_batched(dev, 'N', 'C', ng, ng, nt, c64{1.0, 0.0},
                     d_M_sc, ng, 0, d_M_g, ng, 0, c64{1.0, 0.0}, d_Pi_ex, ng, 0, 1);
      }
    }

    // Project d_Pi_mu -> G-space using Z_q and compare V^{1/2} Pi V^{1/2} Frobenius norm
    std::vector<c64> h_zq(static_cast<std::size_t>(ng) * nmu, c64{0.0, 0.0});
    std::vector<int> g_to_act(ng, -1);
    for (int g = 0; g < ng; ++g) {
      const int i0 = wrap_mod(sp_g.miller[3 * g + 0], n1);
      const int i1 = wrap_mod(sp_g.miller[3 * g + 1], n2);
      const int i2 = wrap_mod(sp_g.miller[3 * g + 2], n3);
      g_to_act[g] = isdf.fft_to_act[(i0 * n2 + i1) * n3 + i2];
    }
    for (int mu = 0; mu < nmu; ++mu) {
      const double ang = -(q_cart[0] * isdf.r_cart_mu[3 * mu + 0] +
                           q_cart[1] * isdf.r_cart_mu[3 * mu + 1] +
                           q_cart[2] * isdf.r_cart_mu[3 * mu + 2]);
      const c64 ph{std::cos(ang), std::sin(ang)};
      const c64* zsrc = isdf.zeta_g_act.data() + static_cast<std::size_t>(mu) * isdf.ng_act;
      c64* zdst = h_zq.data() + static_cast<std::size_t>(mu) * ng;
      for (int g = 0; g < ng; ++g) {
        const int ag = g_to_act[g];
        if (ag >= 0) zdst[g] = zsrc[ag] * ph;
      }
    }
    c64* d_Zq = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
    dev.upload(d_Zq, h_zq.data(), h_zq.size() * sizeof(c64));
    c64* d_tmp = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
    c64* d_Pi_is = ar.alloc<c64>(ngg);
    gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0, 0.0}, d_Zq, ng, 0, d_Pi_mu, nmu, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
    gemm_batched(dev, 'N', 'C', ng, ng, nmu, c64{1.0, 0.0}, d_tmp, ng, 0, d_Zq, ng, 0, c64{0.0, 0.0}, d_Pi_is, ng, 0, 1);

    double* d_sv = ar.alloc<double>(ng);
    std::vector<double> h_sv(ng);
    for (int g = 0; g < ng; ++g) h_sv[g] = std::sqrt(sp_g.v_lr[g]);
    dev.upload(d_sv, h_sv.data(), h_sv.size() * sizeof(double));
    const i64 ng64 = ng;
    const auto norms = reduce_sum<2>(dev, ngg, [=] __device__(i64 idx, double* acc) {
      const i64 r = idx % ng64;
      const i64 c = idx / ng64;
      const double w = d_sv[r] * d_sv[c];
      const c64 ex = d_Pi_ex[idx] * w;
      const c64 diff = (d_Pi_is[idx] - d_Pi_ex[idx]) * w;
      acc[0] += norm2(ex);
      acc[1] += norm2(diff);
    });
    const double rel = std::sqrt(norms[1]) / std::max(std::sqrt(norms[0]), 1.0e-12);
    max_rel_err = std::max(max_rel_err, rel);
  }
  (void)dos_weight;
  return max_rel_err;
}

// =============================================================================
// 4. Unified Periodic LR-ph-Dyson + Static SEX W_0 + Optional MR-OS-Ring Engine
// =============================================================================

PeriodicDysonV7Result periodic_dyson_v7(System& s, const PeriodicIsdfV7* isdf,
                                        const c64* psi_solver, const c64* d_u_rot,
                                        const double* energies, const double* occ,
                                        const double* dos_weight,
                                        const double* rho_fine, const double* grad_fine,
                                        const double* tau_fine, const double* vtau,
                                        const std::array<int, 3>& mesh,
                                        const PeriodicDysonV7Options& opt) {
  Device& dev = *s.dev;
  const PwBasis& full = opt.full_basis_override ? *opt.full_basis_override : *s.basis;
  WaveFft& wf = opt.full_wfft_override ? *opt.full_wfft_override : *s.wfft;
  LDFT_REQUIRE(s.grid != nullptr, "periodic_dyson_v7: call s.ensure_full() before ArenaScope");
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nks = nspin * nk;
  const int nb = s.nbands;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const auto dims = full.fft_dims();
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
  const i64 nfft = static_cast<i64>(n1) * n2 * n3;
  const double vol = full.lattice().volume();
  const double inv_vol_nk = 1.0 / (vol * static_cast<double>(nk));

  PeriodicDysonV7Result res{};
  const int n_dyn = opt.static_only ? 0 : opt.nomega;
  res.nomega = n_dyn;

  std::vector<double> omegas, w_omegas;
  if (n_dyn > 0) make_freq_quadrature(n_dyn, 0.5, omegas, w_omegas);

  // k-mesh bookkeeping
  std::vector<Index> kpos;
  std::vector<int> kslot, neg_q;
  build_kmesh_tables(full, mesh, kpos, kslot, neg_q);

  // Thomas-Fermi screening k_TF^2 = (4pi / vol) * N(E_F)
  double k_tf2 = 0.0;
  double max_dos = 0.0;
  if (dos_weight != nullptr) {
    const auto& kw = full.kweight();
    for (int sp = 0; sp < nspin; ++sp)
      for (int k = 0; k < nk; ++k)
        for (int b = 0; b < nb; ++b) {
          const double d = dos_weight[(sp * nk + k) * nb + b];
          if (d > max_dos) max_dos = d;
          k_tf2 += kw[k] * d;
        }
    k_tf2 *= (kFourPi / vol);
  }
  res.k_tf2 = k_tf2;

  // Obtain exact GPU velocity matrices (kinetic + v_tau + nonlocal i[V_nl, r] + optional i[K_LR, r])
  // and Drude omega_p^2 via fast periodic_rpa_gspace static probe (reuses proven GPU velocity engine!).
  std::vector<c64> vel_storage;
  const std::vector<c64>* vel_ptr = opt.precomputed_vel;
  double omega_p2_mat[3][3] = {};
  bool is_metal = false;
  if (k_tf2 > 0.5 && vel_ptr == nullptr && !opt.include_head_wings) {
    is_metal = true;
    res.omega_p_sq[0] = res.omega_p_sq[1] = res.omega_p_sq[2] = k_tf2 / 3.0;
  } else if (opt.include_head_wings || max_dos > 1.0e-14) {
    if (vel_ptr == nullptr) {
      PeriodicRpaOptions popt{};
      popt.omega = opt.omega_lo;
      popt.ncore = opt.ncore;
      popt.nomega = 4;
      popt.pcut_sigma = opt.pcut_sigma;
      popt.include_head_wings = true;
      popt.include_exx_velocity = opt.include_exx_velocity;
      popt.exx_velocity_scale = opt.exx_velocity_scale;
      popt.vtau_on_wave_grid = opt.vtau_on_wave_grid;
      popt.static_only = true;
      popt.save_vel = &vel_storage;
      const auto pr = periodic_rpa_gspace(s, psi_solver, energies, occ, dos_weight, vtau, mesh, popt);
      for (int a = 0; a < 3; ++a) res.omega_p_sq[a] = pr.omega_p_sq[a];
      if (opt.save_vel) *opt.save_vel = vel_storage;
      vel_ptr = &vel_storage;
      const double wp2_tr = pr.omega_p_sq[0] + pr.omega_p_sq[1] + pr.omega_p_sq[2];
      is_metal = (wp2_tr >= 1.0e-4) || (k_tf2 > 0.5);
    } else {
      if (max_dos > 1.0e-14) {
        const i64 sb = static_cast<i64>(nb) * nb;
        const double dpref = kFourPi / (vol * static_cast<double>(nk));
        for (int sp = 0; sp < nspin; ++sp) {
          for (int k = 0; k < nk; ++k) {
            const int ks = sp * nk + k;
            for (int n = opt.ncore; n < nb; ++n) {
              const double dn = dos_weight[ks * nb + n];
              if (dn <= 1.0e-14) continue;
              const double en = energies[ks * nb + n];
              for (int m = opt.ncore; m < nb; ++m) {
                const double dm = dos_weight[ks * nb + m];
                if (dm <= 1.0e-14) continue;
                if (m != n && std::abs(energies[ks * nb + m] - en) >= kDegTol) continue;
                const double dw = 0.5 * (dn + dm);
                c64 v[3];
                for (int a = 0; a < 3; ++a)
                  v[a] = (*vel_ptr)[(static_cast<i64>(a) * nks + ks) * sb + static_cast<i64>(m) * nb + n];
                for (int a = 0; a < 3; ++a)
                  for (int c = 0; c < 3; ++c) omega_p2_mat[a][c] += dpref * dw * (v[a].re * v[c].re + v[a].im * v[c].im);
              }
            }
          }
        }
        for (int a = 0; a < 3; ++a) res.omega_p_sq[a] = omega_p2_mat[a][a];
      }
      const double wp2_tr = res.omega_p_sq[0] + res.omega_p_sq[1] + res.omega_p_sq[2];
      is_metal = (wp2_tr >= 1.0e-4) || (k_tf2 > 0.5);
    }
  }
  res.is_metal = is_metal;

  Arena& ar = dev.arena();
  ArenaScope top_sc(ar);

  const c64* psi_full = (!opt.full_basis_override && s.gamma_real) ? s.expand_gamma(psi_solver, nb) : psi_solver;
  const int npw_full = full.npw_pad();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;

  // Optional Marzari-Vanderbilt / Resta quantum metric for LR-EXX quadrupole
  if (opt.compute_qmetric && opt.include_head_wings) {
    compute_quantum_metric_v7(s, full, psi_full, occ, mesh, kpos, kslot, is_metal, res.qmetric);
  }

  // Decide Pi_0 path:
  //   - static_only && build_w_isdf: Bloch-ISDF fast path unless explicitly forced to 0
  //   - dynamic: auto -> ISDF for Full-PGG, exact-FFT for PGG+UEG / Iso-PGG / dRPA!
  const bool want_full_pgg = (!opt.static_only) && (opt.lr_mode == 1);
  const bool want_mr_ring = (!opt.static_only) && (opt.mr_mode == 1) && (opt.alpha_mr > 0.0) &&
                            (opt.omega_hi > opt.omega_lo + 1.0e-6);
  const bool need_isdf = (opt.build_w_isdf || want_full_pgg || want_mr_ring || opt.use_isdf_pi == 1);
  LDFT_REQUIRE(!need_isdf || (isdf != nullptr && isdf->built),
               "periodic_dyson_v7: PeriodicIsdfV7 must be built for SEX / Full-PGG / MR-OS-Ring");

  bool fast_pi = false;
  if (opt.use_isdf_pi == 1) {
    fast_pi = (isdf != nullptr && isdf->built);
  } else if (opt.use_isdf_pi == 0) {
    fast_pi = false;
  } else {
    // Auto: ISDF for static SEX W_0 and dynamic Full-PGG; exact-FFT for PGG+UEG, Iso-PGG, dRPA!
    fast_pi = (isdf != nullptr && isdf->built) && (opt.static_only || opt.lr_mode == 1);
  }
  res.used_isdf_pi = fast_pi;

  // Real-space Iso-PGG weight w_pgg[nspin, nfft] and UEG kernel f_ueg[nfft]
  double* d_w_pgg = ar.alloc<double>(static_cast<i64>(nspin) * nfft);
  double* d_f_ueg = ar.alloc<double>(nfft);
  double w_pgg_mean[2] = {0.0, 0.0};
  compute_iso_and_ueg_fields(dev, nspin, nfft, rho_fine, grad_fine, tau_fine,
                             opt.omega_lo, opt.c_s, d_w_pgg, d_f_ueg, w_pgg_mean);

  // Prepare current Bloch orbitals at r_mu: d_phi_cur_mu[nks][nmu x nb] if ISDF is active
  const int nmu = (isdf != nullptr && isdf->built) ? isdf->nmu : 0;
  const i64 mm = static_cast<i64>(nmu) * nmu;
  c64* d_phi_cur_mu = nullptr;
  c64* d_uhat_z0 = nullptr;  // unit real vector z0 / ||z0|| for q=0 G=0 projection P_perp
  if (need_isdf && nmu > 0) {
    d_phi_cur_mu = ar.alloc<c64>(static_cast<i64>(nks) * nmu * nb);
    c64* d_u0_mu = ar.alloc<c64>(static_cast<i64>(nks) * nmu * nb);
    c64* d_ph = ar.alloc<c64>(static_cast<i64>(nk) * nmu);
    dev.upload(d_u0_mu, isdf->u0_mu.data(), isdf->u0_mu.size() * sizeof(c64));
    dev.upload(d_ph, isdf->phi_phase.data(), isdf->phi_phase.size() * sizeof(c64));
    const i64 nmu64 = nmu;
    const i64 sb = static_cast<i64>(nb) * nb;
    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        const c64* u0_k = d_u0_mu + static_cast<i64>(ks) * nmu * nb;
        const c64* ph_k = d_ph + static_cast<i64>(k) * nmu;
        c64* dst_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
        if (d_u_rot != nullptr) {
          c64* tmp_k = ar.alloc<c64>(static_cast<i64>(nmu) * nb);
          gemm_batched(dev, 'N', 'N', nmu, nb, nb, c64{1.0, 0.0},
                       u0_k, nmu, 0, d_u_rot + static_cast<i64>(ks) * sb, nb, 0, c64{0.0, 0.0}, tmp_k, nmu, 0, 1);
          parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
            const i64 mu = t % nmu64;
            dst_k[t] = tmp_k[t] * ph_k[mu];
          });
        } else {
          parallel_for(dev, nmu64 * nb, [=] __device__(i64 t) {
            const i64 mu = t % nmu64;
            dst_k[t] = u0_k[t] * ph_k[mu];
          });
        }
      }
    }
    double znorm2 = 0.0;
    for (double v : isdf->z0) znorm2 += v * v;
    if (znorm2 > 1.0e-24) {
      const double inv_n = 1.0 / std::sqrt(znorm2);
      std::vector<c64> h_uh(nmu);
      for (int mu = 0; mu < nmu; ++mu) h_uh[mu] = c64{isdf->z0[mu] * inv_n, 0.0};
      d_uhat_z0 = ar.alloc<c64>(nmu);
      dev.upload(d_uhat_z0, h_uh.data(), h_uh.size() * sizeof(c64));
    }
  }

  // Precompute Bloch-ISDF V_lr_q, Full-PGG kernel F_pgg_q, and MR-OS-Ring V_mr_q when dynamic & needed!
  std::vector<c64> V_lr_isdf_q;
  std::vector<std::vector<c64>> F_full_pgg_q;
  double gx_means[2] = {0.0, 0.0};
  std::vector<c64> V_mr_isdf_q;
  if (want_full_pgg) {
    ScopedTimer t_fpgg(dev, "v7: full_pgg_kernel");
    V_lr_isdf_q = build_isdf_coulomb_q_v7(s, *isdf, /*kernel_type=*/0, opt.omega_lo, 2.2, opt.full_basis_override);
    build_full_pgg_isdf_q_gpu(dev, *isdf, d_phi_cur_mu, occ, V_lr_isdf_q, F_full_pgg_q, gx_means);
  }
  if (want_mr_ring) {
    V_mr_isdf_q = build_isdf_coulomb_q_v7(s, *isdf, /*kernel_type=*/2, opt.omega_lo, opt.omega_hi, opt.full_basis_override);
  }

  // Exact LR-EXX zero mode for q=0, G=0 in SEX W_0
  const double chi_lr_0 = exchange_zero_mode_lr(full.lattice(), mesh, opt.omega_lo);
  const double v_lr_00_eff = vol * static_cast<double>(nk) * chi_lr_0;

  if (opt.build_w_isdf) {
    res.W_isdf_q.assign(static_cast<std::size_t>(nk) * mm, c64{0.0, 0.0});
  }

  // Adaptive pcut matching loup_parquet_pw.py:1264-1267 so ng stays fast on huge vacuum cells
  // Use basis_cell when present so discrete G-sphere membership is strictly smooth under strain!
  const Lattice sphere_lat = s.have_basis_cell ? Lattice(s.basis_cell) : full.lattice();
  double pcut = opt.pcut_sigma * opt.omega_lo;
  const double est_ng = (kFourPi / 3.0) * (pcut * pcut * pcut) * sphere_lat.volume() / (kTwoPi * kTwoPi * kTwoPi);
  if (est_ng > 900.0) pcut = std::min(pcut, 6.2 * opt.omega_lo);

  // Dynamic frequency tile size:
  //   - When G-space dynamic Pi is allocated (!use_det_lemma), default to freq_tile=4 (75% VRAM reduction!).
  //   - When Sylvester determinant lemma is active (d_Pi_dyn == nullptr, only compact nmu x nmu d_Pi_dyn_mu),
  //     adaptively size up to a 64 MiB cap (so e.g. all 16 frequencies fit in 6-50 MiB, avoiding 4x redundant
  //     d_M_mu rebuilds AND enabling 16-way GPU batched eigensolves instead of sequential host LAPACK!).
  //   - Explicit LOUPDFT_V7_FREQ_TILE always overrides strictly.
  bool explicit_ft = false;
  int freq_tile = (n_dyn > 0) ? ((opt.freq_tile > 0) ? std::min(n_dyn, opt.freq_tile) : n_dyn) : 0;
  if (const char* env_ft = std::getenv("LOUPDFT_V7_FREQ_TILE")) {
    const int ft_val = std::atoi(env_ft);
    if (ft_val > 0 && n_dyn > 0) {
      freq_tile = std::min(n_dyn, ft_val);
      explicit_ft = true;
    }
  }
  bool allow_det_lemma = true;
  if (const char* env_dl = std::getenv("LOUPDFT_V7_DET_LEMMA")) {
    if (env_dl[0] == '0' && env_dl[1] == '\0') allow_det_lemma = false;
  }
  const bool use_det_lemma = allow_det_lemma && fast_pi && (opt.lr_mode == 0 || opt.lr_mode == 1) && (nmu > 0);
  bool use_pi_f32 = !(isdf != nullptr && isdf->fixed_anchors);
  if (const char* env_f32 = std::getenv("LOUPDFT_V7_F32")) {
    if (std::atoi(env_f32) == 0) use_pi_f32 = false;
  }
  if (use_det_lemma && !explicit_ft && n_dyn > 0 && mm > 0) {
    const std::size_t per_freq_bytes = static_cast<std::size_t>(nspin) * static_cast<std::size_t>(mm) * sizeof(c64);
    const int fit_64m = static_cast<int>((64ULL << 20) / std::max<std::size_t>(1, per_freq_bytes));
    freq_tile = std::min(n_dyn, std::max(freq_tile, fit_64m));
  }

  // Cache real-space orbitals on GPU for exact-FFT path only if compact (<= 256 MiB and <= avail/3)
  c64* d_u_exact = nullptr;
  bool cache_u_exact = false;
  if (!fast_pi) {
    const std::size_t need_u = static_cast<std::size_t>(nks) * nb * nfft * sizeof(c64);
    const std::size_t avail_u = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
    if (need_u <= std::min<std::size_t>(256ULL << 20, avail_u / 3)) {
      d_u_exact = ar.alloc<c64>(static_cast<i64>(nks) * nb * nfft);
      for (int sp = 0; sp < nspin; ++sp) {
        const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
        for (int k = 0; k < nk; ++k) {
          exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, 0, nb,
                                 d_u_exact + static_cast<i64>(sp * nk + k) * nb * nfft);
        }
      }
      cache_u_exact = true;
    }
  }

  const double head_scale = std::sqrt(kFourPi / (vol * static_cast<double>(nk)));
  const double sqrt_inv_vol_nk = std::sqrt(inv_vol_nk);
  const double hw_ratio = (inv_vol_nk > 0.0) ? (sqrt_inv_vol_nk / inv_vol_nk) : 0.0;
  const Mat3 B = full.lattice().b();
  const auto& kfrac = full.kfrac();
  const i64 sb = static_cast<i64>(nb) * nb;

  struct KTrans {
    int kp = 0;
    std::vector<int> ns, ms;
    std::vector<double> ws_raw, df_vec, de_vec;
    std::vector<c64> h_head;  // [3 * nt] if do_hw
  };

  // Main loop over crystal IBZ q-orbits (when verified & safe) or inversion-unique q-points (q_idx <= neg_q[q_idx]).
  // Exact-FFT paths are bit-exact (< 0.02 uHa/at); Bloch-ISDF uses exact G-space W_body(q) -> W_body(q') unfolding
  // and high-rank (<= 0.5% residual) K-means/CVT auxiliary basis so q-orbit weights match full-BZ to sub-0.1 mHa/at.
  const bool use_ibz_q = (opt.bz_sym != nullptr) && opt.bz_sym->active &&
                         (!s.have_basis_cell) &&
                         (opt.bz_sym->q_ibz_rep.size() < static_cast<std::size_t>(nk));

  std::vector<int> q_eval_list;
  std::vector<double> q_eval_weight;
  std::vector<int> q_eval_orbit_id;
  if (use_ibz_q) {
    const int nq_ibz = static_cast<int>(opt.bz_sym->q_ibz_rep.size());
    q_eval_list = opt.bz_sym->q_ibz_rep;
    q_eval_weight = opt.bz_sym->q_ibz_weight;
    q_eval_orbit_id.resize(nq_ibz);
    for (int iq = 0; iq < nq_ibz; ++iq) q_eval_orbit_id[iq] = iq;
  } else {
    for (int qi = 0; qi < nk; ++qi) {
      const int qinv = neg_q[qi];
      if (qi > qinv) continue;
      q_eval_list.push_back(qi);
      q_eval_weight.push_back(((qi == qinv) ? 1.0 : 2.0) / static_cast<double>(nk));
      q_eval_orbit_id.push_back(-1);
    }
  }

  int nq_eval = 0;
  for (std::size_t q_slot = 0; q_slot < q_eval_list.size(); ++q_slot) {
    const int qi = q_eval_list[q_slot];
    const int qinv = neg_q[qi];
    const int iq_orb = q_eval_orbit_id[q_slot];
    ++nq_eval;
    const bool is_q0 = (kpos[qi][0] == 0 && kpos[qi][1] == 0 && kpos[qi][2] == 0);
    const double q_weight = q_eval_weight[q_slot];

    Vec3 q_frac{};
    for (int d = 0; d < 3; ++d) {
      const int qp = kpos[qi][d];
      q_frac[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
    }
    const Vec3 q_cart = vecmat(q_frac, B);

    const LrSphereV7 sp_g = build_lr_sphere_v7(full.lattice(), sphere_lat, q_frac, opt.omega_lo, pcut);
    const int ng = sp_g.ng();
    res.ng_lr_max = std::max(res.ng_lr_max, ng);
    if (ng == 0 && !is_q0) continue;

    const bool do_hw = is_q0 && opt.include_head_wings && (!is_metal) && (vel_ptr != nullptr);
    const bool need_static = opt.build_w_isdf || do_hw;
    const bool need_g_mat_dyn = (n_dyn > 0) && (!use_det_lemma);
    const bool need_g_matrices = need_static || need_g_mat_dyn;
    const bool need_toeplitz = (ng > 0) && (need_static || (n_dyn > 0 && (opt.lr_mode == 2 || opt.lr_mode == 3)));
    const bool need_pi_dyn_mu = (n_dyn > 0) && (fast_pi || want_full_pgg || want_mr_ring) && (nmu > 0);
    const i64 ngg = static_cast<i64>(ng) * ng;

    ArenaScope q_sc(ar);

    // Build Z_q_col[ng x nmu] (col-major: Z_q_col[g + mu * ng] = zg[mu, G_g] * exp(-i q . r_mu))
    c64* d_Zq_col = nullptr;
    if (isdf != nullptr && isdf->built && ng > 0) {
      std::vector<c64> h_zq(static_cast<std::size_t>(ng) * nmu, c64{0.0, 0.0});
      std::vector<int> g_to_act(ng, -1);
      for (int g = 0; g < ng; ++g) {
        const int i0 = wrap_mod(sp_g.miller[3 * g + 0], n1);
        const int i1 = wrap_mod(sp_g.miller[3 * g + 1], n2);
        const int i2 = wrap_mod(sp_g.miller[3 * g + 2], n3);
        g_to_act[g] = isdf->fft_to_act[(i0 * n2 + i1) * n3 + i2];
      }
      for (int mu = 0; mu < nmu; ++mu) {
        const double ang = -(q_cart[0] * isdf->r_cart_mu[3 * mu + 0] +
                             q_cart[1] * isdf->r_cart_mu[3 * mu + 1] +
                             q_cart[2] * isdf->r_cart_mu[3 * mu + 2]);
        const c64 ph{std::cos(ang), std::sin(ang)};
        const c64* zsrc = isdf->zeta_g_act.data() + static_cast<std::size_t>(mu) * isdf->ng_act;
        c64* zdst = h_zq.data() + static_cast<std::size_t>(mu) * ng;
        for (int g = 0; g < ng; ++g) {
          const int ag = g_to_act[g];
          if (ag >= 0) zdst[g] = zsrc[ag] * ph;
        }
      }
      d_Zq_col = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
      dev.upload(d_Zq_col, h_zq.data(), h_zq.size() * sizeof(c64));
    }

    // Precompute transition lists, optical head tensors H_stat / H_dyn, and q=0 pi_stat_00 ONCE per q
    std::vector<KTrans> ktrans(nks);
    std::array<std::array<std::array<double, 3>, 3>, 2> H_stat{};
    std::vector<std::array<std::array<double, 3>, 3>> H_dyn(static_cast<std::size_t>(nspin) * n_dyn);
    for (auto& m : H_dyn)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) m[a][b] = 0.0;
    double pi_stat_00[2] = {0.0, 0.0};
    std::size_t total_nt_q = 0;

    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int kp = kslot[shifted_code(kpos[k], kpos[qi], +1, mesh)];
        const int ks = sp * nk + k;
        const int ksp = sp * nk + kp;
        KTrans& kt = ktrans[ks];
        kt.kp = kp;
        kt.ns.reserve(static_cast<std::size_t>(nb) * nb / 2);
        kt.ms.reserve(static_cast<std::size_t>(nb) * nb / 2);
        kt.ws_raw.reserve(static_cast<std::size_t>(nb) * nb / 2);
        kt.df_vec.reserve(static_cast<std::size_t>(nb) * nb / 2);
        kt.de_vec.reserve(static_cast<std::size_t>(nb) * nb / 2);

        for (int n = opt.ncore; n < nb; ++n) {
          const double fn = std::clamp(occ[ks * nb + n] / g_s, 0.0, 1.0);
          const double en = energies[ks * nb + n];
          const double dn = dos_weight ? dos_weight[ks * nb + n] : 0.0;
          for (int m = opt.ncore; m < nb; ++m) {
            const double fm = std::clamp(occ[ksp * nb + m] / g_s, 0.0, 1.0);
            const double em = energies[ksp * nb + m];
            const double dm = dos_weight ? dos_weight[ksp * nb + m] : 0.0;
            const double df = fn - fm;
            const double de = em - en;
            double wst = 0.0;
            if (std::abs(df) > 1.0e-12 && std::abs(de) > 1.0e-7) {
              wst = std::max(0.0, g_s * df / de);
            } else if (max_dos > 1.0e-14 && std::abs(de) <= 1.0e-7) {
              wst = 0.5 * (dn + dm);
            }
            const bool dyn_act = (n_dyn > 0) && (std::abs(df) > 1.0e-12) && (std::abs(de) > 1.0e-9);
            if (wst > 1.0e-14 || dyn_act) {
              kt.ns.push_back(n);
              kt.ms.push_back(m);
              kt.ws_raw.push_back(wst);
              kt.df_vec.push_back(df);
              kt.de_vec.push_back(de);
            }
          }
        }
        const int nt = static_cast<int>(kt.ns.size());
        total_nt_q += static_cast<std::size_t>(nt);
        if (nt == 0) continue;

        if (do_hw) {
          kt.h_head.assign(static_cast<std::size_t>(3) * nt, c64{0.0, 0.0});
          for (int t = 0; t < nt; ++t) {
            if (std::abs(kt.de_vec[t]) >= kDegTol) {
              const double fac = head_scale / kt.de_vec[t];
              for (int a = 0; a < 3; ++a) {
                const c64 vnm = (*vel_ptr)[(static_cast<i64>(a) * nks + ks) * sb + static_cast<i64>(kt.ms[t]) * nb + kt.ns[t]];
                kt.h_head[static_cast<std::size_t>(t) * 3 + a] = vnm * fac;
              }
            }
          }
          for (int t = 0; t < nt; ++t) {
            const double ws = kt.ws_raw[t];
            if (ws > 0.0) {
              for (int a = 0; a < 3; ++a) {
                const c64 ha = kt.h_head[static_cast<std::size_t>(t) * 3 + a];
                for (int b = 0; b < 3; ++b) {
                  const c64 hb = kt.h_head[static_cast<std::size_t>(t) * 3 + b];
                  H_stat[sp][a][b] += ws * (ha.re * hb.re + ha.im * hb.im);
                }
              }
            }
            if (n_dyn > 0) {
              const double num = g_s * kt.df_vec[t] * kt.de_vec[t];
              const double de2 = kt.de_vec[t] * kt.de_vec[t];
              if (num > 0.0) {
                for (int iw = 0; iw < n_dyn; ++iw) {
                  const double wd = num / (de2 + omegas[iw] * omegas[iw]);
                  auto& Hm = H_dyn[static_cast<std::size_t>(sp) * n_dyn + iw];
                  for (int a = 0; a < 3; ++a) {
                    const c64 ha = kt.h_head[static_cast<std::size_t>(t) * 3 + a];
                    for (int b = 0; b < 3; ++b) {
                      const c64 hb = kt.h_head[static_cast<std::size_t>(t) * 3 + b];
                      Hm[a][b] += wd * (ha.re * hb.re + ha.im * hb.im);
                    }
                  }
                }
              }
            }
          }
        }
        if (is_q0) {
          for (int t = 0; t < nt; ++t) {
            if (kt.ms[t] == kt.ns[t]) pi_stat_00[sp] += kt.ws_raw[t] * inv_vol_nk;
          }
        }
      }
    }

    // Temporary scratch for exact-FFT path if orbitals not cached + host cache for M_g so FFTs NEVER repeat across frequency tiles!
    c64* d_u_left_tmp = (!fast_pi && !cache_u_exact) ? ar.alloc<c64>(static_cast<i64>(nb) * nfft) : nullptr;
    c64* d_u_right_tmp = (!fast_pi && !cache_u_exact) ? ar.alloc<c64>(static_cast<i64>(nb) * nfft) : nullptr;
    const bool allow_mg_host_cache = (!fast_pi) && (ng > 0) &&
        ((n_dyn > freq_tile) || (need_static && n_dyn > 0)) &&
        (total_nt_q * static_cast<std::size_t>(ng) * sizeof(c64) <= (2ULL << 30));
    std::vector<std::vector<c64>> h_M_g_cache(allow_mg_host_cache ? nks : 0);

    auto build_m_g_for_k = [&](int sp, int k, const KTrans& kt, c64* d_M_g) {
      const int ks = sp * nk + k;
      const int kp = kt.kp;
      const int nt = static_cast<int>(kt.ns.size());
      if (allow_mg_host_cache && !h_M_g_cache[ks].empty()) {
        dev.upload(d_M_g, h_M_g_cache[ks].data(), h_M_g_cache[ks].size() * sizeof(c64));
        return;
      }
      ArenaScope fsc(ar);
      int fold[3];
      for (int d = 0; d < 3; ++d)
        fold[d] = static_cast<int>(std::llround(kfrac[kp][d] - kfrac[k][d] - q_frac[d]));
      std::vector<i32> h_sidx(ng);
      for (int g = 0; g < ng; ++g) {
        const int i0 = wrap_mod(sp_g.miller[3 * g + 0] - fold[0], n1);
        const int i1 = wrap_mod(sp_g.miller[3 * g + 1] - fold[1], n2);
        const int i2 = wrap_mod(sp_g.miller[3 * g + 2] - fold[2], n3);
        h_sidx[g] = (i0 * n2 + i1) * n3 + i2;
      }
      i32* d_sidx = ar.alloc<i32>(ng);
      dev.upload(d_sidx, h_sidx.data(), h_sidx.size() * sizeof(i32));
      const c64* psi_sp = psi_full + static_cast<i64>(sp) * nk * sw_full;
      const int ksp = sp * nk + kp;
      const c64* u_left = cache_u_exact ? (d_u_exact + static_cast<i64>(ks) * nb * nfft) : d_u_left_tmp;
      const c64* u_right = cache_u_exact ? (d_u_exact + static_cast<i64>(ksp) * nb * nfft) : d_u_right_tmp;
      if (!cache_u_exact) {
        exchange_orbitals<c64>(dev, wf, psi_sp, nb, k, 0, nb, d_u_left_tmp);
        if (kp == k) {
          u_right = d_u_left_tmp;
        } else {
          exchange_orbitals<c64>(dev, wf, psi_sp, nb, kp, 0, nb, d_u_right_tmp);
        }
      }
      const int bmax = std::max(1, wf.batch());
      c64* box = wf.buffer();
      const double inv_nf = 1.0 / static_cast<double>(nfft);
      const i64 ng64 = ng;
      i32* d_nc = ar.alloc<i32>(bmax);
      i32* d_mc = ar.alloc<i32>(bmax);
      for (int t0 = 0; t0 < nt; t0 += bmax) {
        const int cnt = std::min(bmax, nt - t0);
        dev.upload(d_nc, kt.ns.data() + t0, static_cast<std::size_t>(cnt) * sizeof(i32));
        dev.upload(d_mc, kt.ms.data() + t0, static_cast<std::size_t>(cnt) * sizeof(i32));
        parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 idx) {
          const i64 j = idx / nfft;
          const i64 r = idx - j * nfft;
          box[idx] = conj_mul(u_left[r + static_cast<i64>(d_nc[j]) * nfft],
                              u_right[r + static_cast<i64>(d_mc[j]) * nfft]);
        });
        wf.fft().forward(box, cnt);
        c64* dst_c = d_M_g + static_cast<i64>(t0) * ng;
        parallel_for(dev, ng64 * cnt, [=] __device__(i64 idx) {
          const i64 g = idx % ng64;
          const i64 j = idx / ng64;
          dst_c[idx] = box[j * nfft + d_sidx[g]] * inv_nf;
        });
      }
      if (allow_mg_host_cache) {
        h_M_g_cache[ks].resize(static_cast<std::size_t>(ng) * nt);
        dev.download(h_M_g_cache[ks].data(), d_M_g, h_M_g_cache[ks].size() * sizeof(c64));
      }
    };

    // Pre-upload ALL transition indices (ns, ms, ks, ksp), static weights, and q=0 optical heads ONCE per q
    // (enables fused multi-k panel polarizability GEMMs with ZERO per-k syncs!).
    std::vector<std::size_t> kt_off(static_cast<std::size_t>(nks) + 1, 0);
    for (int ks = 0; ks < nks; ++ks) kt_off[ks + 1] = kt_off[ks] + ktrans[ks].ns.size();
    i32* d_all_ns = nullptr;
    i32* d_all_ms = nullptr;
    i32* d_all_ks = nullptr;
    i32* d_all_ksp = nullptr;
    double* d_all_ws = nullptr;
    c64* d_all_head = nullptr;
    if (total_nt_q > 0) {
      std::vector<i32> h_idx_all(4 * total_nt_q);
      std::vector<double> h_ws_all(need_static ? total_nt_q : 0);
      std::vector<c64> h_head_all((do_hw && ng > 0) ? (3 * total_nt_q) : 0);
      for (int ks = 0; ks < nks; ++ks) {
        const auto& kt = ktrans[ks];
        const std::size_t off = kt_off[ks];
        const std::size_t nt = kt.ns.size();
        if (nt == 0) continue;
        const int sp_k = ks / nk;
        const int ksp_k = sp_k * nk + kt.kp;
        std::memcpy(h_idx_all.data() + off, kt.ns.data(), nt * sizeof(i32));
        std::memcpy(h_idx_all.data() + total_nt_q + off, kt.ms.data(), nt * sizeof(i32));
        std::fill_n(h_idx_all.data() + 2 * total_nt_q + off, nt, static_cast<i32>(ks));
        std::fill_n(h_idx_all.data() + 3 * total_nt_q + off, nt, static_cast<i32>(ksp_k));
        if (need_static) {
          for (std::size_t t = 0; t < nt; ++t) h_ws_all[off + t] = kt.ws_raw[t] * inv_vol_nk;
        }
        if (do_hw && ng > 0) {
          std::memcpy(h_head_all.data() + 3 * off, kt.h_head.data(), 3 * nt * sizeof(c64));
        }
      }
      i32* d_idx_all = ar.alloc<i32>(static_cast<i64>(4 * total_nt_q));
      dev.upload(d_idx_all, h_idx_all.data(), h_idx_all.size() * sizeof(i32));
      d_all_ns = d_idx_all;
      d_all_ms = d_idx_all + static_cast<i64>(total_nt_q);
      d_all_ks = d_idx_all + static_cast<i64>(2 * total_nt_q);
      d_all_ksp = d_idx_all + static_cast<i64>(3 * total_nt_q);
      if (need_static) {
        d_all_ws = ar.alloc<double>(static_cast<i64>(total_nt_q));
        dev.upload(d_all_ws, h_ws_all.data(), h_ws_all.size() * sizeof(double));
      }
      if (do_hw && ng > 0) {
        d_all_head = ar.alloc<c64>(static_cast<i64>(3 * total_nt_q));
        dev.upload(d_all_head, h_head_all.data(), h_head_all.size() * sizeof(c64));
      }
    }

    auto build_m_mu_for_k = [&](int sp, int k, const KTrans& kt, c64* d_M_mu) {
      const int ks = sp * nk + k;
      const int ksp = sp * nk + kt.kp;
      const int nt = static_cast<int>(kt.ns.size());
      const i32* d_ns = d_all_ns + static_cast<i64>(kt_off[ks]);
      const i32* d_ms = d_all_ms + static_cast<i64>(kt_off[ks]);
      const c64* phi_k = d_phi_cur_mu + static_cast<i64>(ks) * nmu * nb;
      const c64* phi_kp = d_phi_cur_mu + static_cast<i64>(ksp) * nmu * nb;
      const i64 nmu64 = nmu;
      parallel_for(dev, nmu64 * nt, [=] __device__(i64 idx) {
        const i64 mu = idx % nmu64;
        const i64 t = idx / nmu64;
        d_M_mu[idx] = conj_mul(phi_k[mu + static_cast<i64>(d_ns[t]) * nmu64],
                               phi_kp[mu + static_cast<i64>(d_ms[t]) * nmu64]);
      });
    };

    // Fused multi-k panel Bloch-ISDF polarizability accumulator across ALL transitions [off0, off0 + nt_sp) of spin sp!
    // Uses SIMT IEEE-754 c32 CGEMM accumulated into FP64 d_Pi_dst when use_pi_f32 (or pure FP64 when !use_pi_f32),
    // reducing nk=64 tiny GEMMs per q-point to 1-2 large high-occupancy batched GEMMs!
    auto accum_isdf_panel_sp = [&](int sp, int cb, const double* d_wd_sp,
                                   c64* d_Pi_sp, c64* d_W_sp) {
      const std::size_t off0 = kt_off[sp * nk];
      const std::size_t nt_sp = kt_off[(sp + 1) * nk] - off0;
      if (nt_sp == 0 || nmu <= 0 || !d_Pi_sp) return;
      const i64 nmu64 = nmu;
      const i64 nt_sp64 = static_cast<i64>(nt_sp);
      const std::size_t avail_p = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : (32ULL << 20);
      const std::size_t elem_sz = use_pi_f32 ? sizeof(c32) : sizeof(c64);
      const std::size_t per_t_bytes = static_cast<std::size_t>(cb + 1) * static_cast<std::size_t>(nmu) * elem_sz;
      const std::size_t budget = std::min<std::size_t>(64ULL << 20, avail_p / 3);
      const std::size_t max_tp = std::max<std::size_t>(1, std::min(nt_sp, budget / std::max<std::size_t>(1, per_t_bytes)));

      ArenaScope psc(ar);
      c32* d_pi_tmp32 = use_pi_f32 ? ar.alloc<c32>(static_cast<i64>(cb) * mm) : nullptr;
      for (std::size_t t0 = 0; t0 < nt_sp; t0 += max_tp) {
        const std::size_t nt_p = std::min(max_tp, nt_sp - t0);
        const i64 nt_p64 = static_cast<i64>(nt_p);
        const i64 dn = nmu64 * nt_p64;
        const i64 g_off = static_cast<i64>(off0 + t0);
        ArenaScope sub_sc(ar);
        if (use_pi_f32) {
          c32* d_M32 = ar.alloc<c32>(dn);
          c32* d_Msc32 = ar.alloc<c32>(static_cast<i64>(cb) * dn);
          parallel_for(dev, dn, [=] __device__(i64 idx) {
            const i64 mu = idx % nmu64;
            const i64 tl = idx / nmu64;
            const i64 gt = g_off + tl;
            const i64 ks_t = d_all_ks[gt];
            const i64 ksp_t = d_all_ksp[gt];
            const c64 v = conj_mul(d_phi_cur_mu[(ks_t * nb + d_all_ns[gt]) * nmu64 + mu],
                                   d_phi_cur_mu[(ksp_t * nb + d_all_ms[gt]) * nmu64 + mu]);
            d_M32[idx] = c32{static_cast<float>(v.re), static_cast<float>(v.im)};
          });
          parallel_for(dev, static_cast<i64>(cb) * dn, [=] __device__(i64 idx) {
            const i64 b = idx / dn;
            const i64 loc = idx - b * dn;
            const i64 tl = loc / nmu64;
            const float w = static_cast<float>(d_wd_sp[b * nt_sp64 + static_cast<i64>(t0) + tl]);
            d_Msc32[idx] = d_M32[loc] * w;
          });
          gemm_batched(dev, 'N', 'C', nmu, nmu, static_cast<int>(nt_p), c32{1.0f, 0.0f},
                       d_Msc32, nmu, dn, d_M32, nmu, 0, c32{0.0f, 0.0f}, d_pi_tmp32, nmu, mm, cb);
          parallel_for(dev, static_cast<i64>(cb) * mm, [=] __device__(i64 i) {
            d_Pi_sp[i].re += static_cast<double>(d_pi_tmp32[i].re);
            d_Pi_sp[i].im += static_cast<double>(d_pi_tmp32[i].im);
          });
          if (d_W_sp && d_all_head) {
            c64* d_M64 = ar.alloc<c64>(dn);
            parallel_for(dev, dn, [=] __device__(i64 i) {
              d_M64[i] = c64{static_cast<double>(d_M32[i].re), static_cast<double>(d_M32[i].im)};
            });
            c64* d_h_sc = ar.alloc<c64>(static_cast<i64>(cb) * 3LL * nt_p64);
            const i64 hn = 3LL * nt_p64;
            const c64* d_hd = d_all_head + 3LL * g_off;
            parallel_for(dev, static_cast<i64>(cb) * hn, [=] __device__(i64 idx) {
              const i64 b = idx / hn;
              const i64 loc = idx - b * hn;
              const i64 tl = loc / 3;
              d_h_sc[idx] = d_hd[loc] * (d_wd_sp[b * nt_sp64 + static_cast<i64>(t0) + tl] * hw_ratio);
            });
            gemm_batched(dev, 'N', 'C', 3, nmu, static_cast<int>(nt_p), c64{1.0, 0.0},
                         d_h_sc, 3, hn, d_M64, nmu, 0, c64{1.0, 0.0}, d_W_sp, 3, 3LL * nmu, cb);
          }
        } else {
          c64* d_M64 = ar.alloc<c64>(dn);
          c64* d_Msc64 = ar.alloc<c64>(static_cast<i64>(cb) * dn);
          parallel_for(dev, dn, [=] __device__(i64 idx) {
            const i64 mu = idx % nmu64;
            const i64 tl = idx / nmu64;
            const i64 gt = g_off + tl;
            const i64 ks_t = d_all_ks[gt];
            const i64 ksp_t = d_all_ksp[gt];
            d_M64[idx] = conj_mul(d_phi_cur_mu[(ks_t * nb + d_all_ns[gt]) * nmu64 + mu],
                                  d_phi_cur_mu[(ksp_t * nb + d_all_ms[gt]) * nmu64 + mu]);
          });
          parallel_for(dev, static_cast<i64>(cb) * dn, [=] __device__(i64 idx) {
            const i64 b = idx / dn;
            const i64 loc = idx - b * dn;
            const i64 tl = loc / nmu64;
            d_Msc64[idx] = d_M64[loc] * d_wd_sp[b * nt_sp64 + static_cast<i64>(t0) + tl];
          });
          gemm_batched(dev, 'N', 'C', nmu, nmu, static_cast<int>(nt_p), c64{1.0, 0.0},
                       d_Msc64, nmu, dn, d_M64, nmu, 0, c64{1.0, 0.0}, d_Pi_sp, nmu, mm, cb);
          if (d_W_sp && d_all_head) {
            c64* d_h_sc = ar.alloc<c64>(static_cast<i64>(cb) * 3LL * nt_p64);
            const i64 hn = 3LL * nt_p64;
            const c64* d_hd = d_all_head + 3LL * g_off;
            parallel_for(dev, static_cast<i64>(cb) * hn, [=] __device__(i64 idx) {
              const i64 b = idx / hn;
              const i64 loc = idx - b * hn;
              const i64 tl = loc / 3;
              d_h_sc[idx] = d_hd[loc] * (d_wd_sp[b * nt_sp64 + static_cast<i64>(t0) + tl] * hw_ratio);
            });
            gemm_batched(dev, 'N', 'C', 3, nmu, static_cast<int>(nt_p), c64{1.0, 0.0},
                         d_h_sc, 3, hn, d_M64, nmu, 0, c64{1.0, 0.0}, d_W_sp, 3, 3LL * nmu, cb);
          }
        }
      }
    };

    // Helper: accumulate M * diag(w[0..cb-1]) * M^H across a tile of cb frequencies in ONE batched GEMM when it fits!
    auto accum_tile_dev = [&](const c64* d_M, int dim, int nt, int cb, const double* d_w_tile,
                              c64* d_Pi_tile, const c64* d_head, c64* d_W_tile) {
      const i64 d64 = dim;
      const i64 dd = d64 * d64;
      const i64 dn = d64 * nt;
      const std::size_t batch_bytes = static_cast<std::size_t>(cb) * dn * sizeof(c64);
      const std::size_t avail_t = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
      ArenaScope asc(ar);
      if (d_Pi_tile) {
        if (cb > 1 && batch_bytes <= std::min<std::size_t>(64ULL << 20, avail_t / 3)) {
          c64* d_M_sc_b = ar.alloc<c64>(static_cast<i64>(cb) * dn);
          parallel_for(dev, static_cast<i64>(cb) * dn, [=] __device__(i64 idx) {
            const i64 b = idx / dn;
            const i64 loc = idx - b * dn;
            const i64 t = loc / d64;
            d_M_sc_b[idx] = d_M[loc] * d_w_tile[b * nt + t];
          });
          gemm_batched(dev, 'N', 'C', dim, dim, nt, c64{1.0, 0.0},
                       d_M_sc_b, dim, dn, d_M, dim, 0, c64{1.0, 0.0}, d_Pi_tile, dim, dd, cb);
        } else {
          c64* d_M_sc = ar.alloc<c64>(dn);
          for (int b = 0; b < cb; ++b) {
            const double* dw = d_w_tile + static_cast<i64>(b) * nt;
            parallel_for(dev, dn, [=] __device__(i64 idx) { d_M_sc[idx] = d_M[idx] * dw[idx / d64]; });
            gemm_batched(dev, 'N', 'C', dim, dim, nt, c64{1.0, 0.0},
                         d_M_sc, dim, 0, d_M, dim, 0, c64{1.0, 0.0}, d_Pi_tile + static_cast<i64>(b) * dd, dim, 0, 1);
          }
        }
      }
      if (d_W_tile && d_head) {
        c64* d_h_sc = ar.alloc<c64>(static_cast<i64>(cb) * 3LL * nt);
        const i64 hn = 3LL * nt;
        parallel_for(dev, static_cast<i64>(cb) * hn, [=] __device__(i64 idx) {
          const i64 b = idx / hn;
          const i64 loc = idx - b * hn;
          const i64 t = loc / 3;
          d_h_sc[idx] = d_head[loc] * (d_w_tile[b * nt + t] * hw_ratio);
        });
        gemm_batched(dev, 'N', 'C', 3, dim, nt, c64{1.0, 0.0},
                     d_h_sc, 3, hn, d_M, dim, 0, c64{1.0, 0.0}, d_W_tile, 3, 3LL * dim, cb);
      }
    };

    // Build G-space static/kernel matrices ONLY when needed (skipped for non-q0 dynamic determinant-lemma!)
    c64* d_V_mat = nullptr;
    c64* d_V_sqrt = nullptr;
    c64* d_F_ueg_mat = nullptr;
    c64* d_F_pgg_mat[2] = {nullptr, nullptr};
    c64* d_K_ch_body = nullptr;
    c64* d_K_ch_sq = nullptr;
    double* d_vlr_vec = nullptr;
    if (ng > 0 && (need_g_matrices || need_toeplitz || use_det_lemma)) {
      d_vlr_vec = ar.alloc<double>(ng);
      dev.upload(d_vlr_vec, sp_g.v_lr.data(), static_cast<std::size_t>(ng) * sizeof(double));
    }
    if (ng > 0 && (need_g_matrices || need_toeplitz)) {
      d_V_mat = ar.alloc_zero<c64>(ngg);
      d_V_sqrt = ar.alloc_zero<c64>(ngg);
      const i64 ng64 = ng;
      parallel_for(dev, ng64, [=] __device__(i64 g) {
        const double v = d_vlr_vec[g];
        d_V_mat[g + g * ng64] = c64{v, 0.0};
        d_V_sqrt[g + g * ng64] = c64{sqrt(v), 0.0};
      });
      if (need_toeplitz) {
        d_F_ueg_mat = ar.alloc<c64>(ngg);
        for (int sp = 0; sp < nspin; ++sp) d_F_pgg_mat[sp] = ar.alloc<c64>(ngg);
        ArenaScope tsc(ar);
        i32* d_mil = ar.alloc<i32>(3LL * ng);
        dev.upload(d_mil, sp_g.miller.data(), sp_g.miller.size() * sizeof(i32));
        build_field_toeplitz_gpu(dev, wf.fft(), d_f_ueg, d_mil, ng, d_F_ueg_mat);
        c64* d_W_iso = ar.alloc<c64>(ngg);
        c64* d_W_sc = ar.alloc<c64>(ngg);
        for (int sp = 0; sp < nspin; ++sp) {
          build_field_toeplitz_gpu(dev, wf.fft(), d_w_pgg + sp * nfft, d_mil, ng, d_W_iso);
          parallel_for(dev, ngg, [=] __device__(i64 idx) {
            const i64 col = idx / ng64;
            d_W_sc[idx] = d_W_iso[idx] * (-d_vlr_vec[col]);
          });
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0},
                       d_W_sc, ng, 0, d_W_iso, ng, 0, c64{0.0, 0.0}, d_F_pgg_mat[sp], ng, 0, 1);
          symmetrize_herm_one(dev, d_F_pgg_mat[sp], ng);
        }
      }
    }

    // ---- Static phase (Section A eps_inf + Section B SEX W_0) inside its own ArenaScope so static buffers
    //      are freed BEFORE dynamic tiles allocate! ----
    if (need_static) {
      ScopedTimer t_stat(dev, opt.build_w_isdf ? "v7: static_w" : "v7: static_eps");
      ArenaScope stat_sc(ar);
      c64* d_Pi_stat = (ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * ngg) : nullptr;
      c64* d_Pi_stat_mu = (fast_pi && nmu > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * mm) : nullptr;
      c64* d_pi_stat_0g = (is_q0 && ng > 0 && opt.build_w_isdf) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * ng) : nullptr;
      c64* d_pi_stat_0g_mu = (is_q0 && fast_pi && nmu > 0 && opt.build_w_isdf) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * nmu) : nullptr;
      c64* d_W_stat = (do_hw && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * 3 * ng) : nullptr;
      c64* d_W_stat_mu = (do_hw && fast_pi && nmu > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * 3 * nmu) : nullptr;

      if (fast_pi && nmu > 0 && !d_pi_stat_0g_mu) {
        for (int sp = 0; sp < nspin; ++sp) {
          accum_isdf_panel_sp(sp, 1, d_all_ws + static_cast<i64>(kt_off[sp * nk]),
                              d_Pi_stat_mu ? (d_Pi_stat_mu + static_cast<i64>(sp) * mm) : nullptr,
                              d_W_stat_mu ? (d_W_stat_mu + static_cast<i64>(sp) * 3 * nmu) : nullptr);
        }
      } else {
      for (int sp = 0; sp < nspin; ++sp) {
        for (int k = 0; k < nk; ++k) {
          const int ks = sp * nk + k;
          const KTrans& kt = ktrans[ks];
          const int nt = static_cast<int>(kt.ns.size());
          if (nt == 0) continue;
          ArenaScope ksc(ar);
          const double* d_ws = d_all_ws + static_cast<i64>(kt_off[ks]);
          const c64* d_head = d_all_head ? (d_all_head + static_cast<i64>(3 * kt_off[ks])) : nullptr;
          if (fast_pi && nmu > 0) {
            c64* d_M_mu = ar.alloc<c64>(static_cast<i64>(nmu) * nt);
            build_m_mu_for_k(sp, k, kt, d_M_mu);
            accum_tile_dev(d_M_mu, nmu, nt, 1, d_ws,
                           d_Pi_stat_mu ? (d_Pi_stat_mu + static_cast<i64>(sp) * mm) : nullptr,
                           d_head, d_W_stat_mu ? (d_W_stat_mu + static_cast<i64>(sp) * 3 * nmu) : nullptr);
            if (d_pi_stat_0g_mu) {
              c64* d_m0 = ar.alloc<c64>(nt);
              const i32* d_ns_k = d_all_ns + static_cast<i64>(kt_off[ks]);
              const i32* d_ms_k = d_all_ms + static_cast<i64>(kt_off[ks]);
              parallel_for(dev, nt, [=] __device__(i64 t) {
                d_m0[t] = (d_ms_k[t] == d_ns_k[t]) ? c64{d_ws[t], 0.0} : c64{0.0, 0.0};
              });
              gemm_batched(dev, 'N', 'C', 1, nmu, nt, c64{1.0, 0.0},
                           d_m0, 1, 0, d_M_mu, nmu, 0, c64{1.0, 0.0},
                           d_pi_stat_0g_mu + static_cast<i64>(sp) * nmu, 1, 0, 1);
            }
          } else if (!fast_pi && ng > 0) {
            c64* d_M_g = ar.alloc<c64>(static_cast<i64>(ng) * nt);
            build_m_g_for_k(sp, k, kt, d_M_g);
            accum_tile_dev(d_M_g, ng, nt, 1, d_ws,
                           d_Pi_stat ? (d_Pi_stat + static_cast<i64>(sp) * ngg) : nullptr,
                           d_head, d_W_stat ? (d_W_stat + static_cast<i64>(sp) * 3 * ng) : nullptr);
            if (d_pi_stat_0g) {
              c64* d_m0 = ar.alloc<c64>(nt);
              const i32* d_ns_k = d_all_ns + static_cast<i64>(kt_off[ks]);
              const i32* d_ms_k = d_all_ms + static_cast<i64>(kt_off[ks]);
              parallel_for(dev, nt, [=] __device__(i64 t) {
                d_m0[t] = (d_ms_k[t] == d_ns_k[t]) ? c64{d_ws[t], 0.0} : c64{0.0, 0.0};
              });
              gemm_batched(dev, 'N', 'C', 1, ng, nt, c64{1.0, 0.0},
                           d_m0, 1, 0, d_M_g, ng, 0, c64{1.0, 0.0},
                           d_pi_stat_0g + static_cast<i64>(sp) * ng, 1, 0, 1);
            }
          }
        }
      }
      }

      if (fast_pi && ng > 0 && d_Zq_col) {
        ArenaScope psc(ar);
        c64* d_tmp_gm = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
        for (int sp = 0; sp < nspin; ++sp) {
          if (d_Pi_stat && d_Pi_stat_mu) {
            gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0, 0.0},
                         d_Zq_col, ng, 0, d_Pi_stat_mu + static_cast<i64>(sp) * mm, nmu, 0,
                         c64{0.0, 0.0}, d_tmp_gm, ng, 0, 1);
            gemm_batched(dev, 'N', 'C', ng, ng, nmu, c64{1.0, 0.0},
                         d_tmp_gm, ng, 0, d_Zq_col, ng, 0, c64{0.0, 0.0},
                         d_Pi_stat + static_cast<i64>(sp) * ngg, ng, 0, 1);
          }
          if (d_pi_stat_0g && d_pi_stat_0g_mu) {
            gemm_batched(dev, 'N', 'C', 1, ng, nmu, c64{1.0, 0.0},
                         d_pi_stat_0g_mu + static_cast<i64>(sp) * nmu, 1, 0, d_Zq_col, ng, 0,
                         c64{0.0, 0.0}, d_pi_stat_0g + static_cast<i64>(sp) * ng, 1, 0, 1);
          }
          if (d_W_stat && d_W_stat_mu) {
            gemm_batched(dev, 'N', 'C', 3, ng, nmu, c64{1.0, 0.0},
                         d_W_stat_mu + static_cast<i64>(sp) * 3 * nmu, 3, 0, d_Zq_col, ng, 0,
                         c64{0.0, 0.0}, d_W_stat + static_cast<i64>(sp) * 3 * ng, 3, 0, 1);
          }
        }
      }
      for (int sp = 0; sp < nspin; ++sp) {
        if (d_Pi_stat) symmetrize_herm_one(dev, d_Pi_stat + static_cast<i64>(sp) * ngg, ng);
      }

      // Build charge-channel PSD static kernel K_ch_body for eps_inf_px, SEX W_0, and dynamic G-space wings
      double wu_f_stat = 0.5, wd_f_stat = 0.5;
      if (ng > 0 && need_toeplitz) {
        // Allocate K_ch_sq in q_sc if needed later for dynamic G-space wings (lr_mode >= 2 && do_hw), else in stat_sc!
        const bool keep_kch_dyn = do_hw && (n_dyn > 0) && (opt.lr_mode == 2 || opt.lr_mode == 3);
        (void)keep_kch_dyn;
        d_K_ch_body = ar.alloc<c64>(ngg);
        d_K_ch_sq = ar.alloc<c64>(ngg);
        c64* d_K_raw = ar.alloc<c64>(ngg);
        const bool include_ueg_ch = opt.build_w_isdf || (opt.lr_mode != 3);
        if (nspin == 1) {
          const c64* fp0 = d_F_pgg_mat[0];
          const c64* fueg = d_F_ueg_mat;
          parallel_for(dev, ngg, [=] __device__(i64 i) {
            d_K_raw[i] = d_V_mat[i] + fp0[i] * 0.5 + (include_ueg_ch ? fueg[i] : c64{0.0, 0.0});
          });
        } else {
          const i64 ng64 = ng;
          const c64* p0 = d_Pi_stat;
          const c64* p1 = d_Pi_stat + ngg;
          const auto tr0 = reduce_sum<1>(dev, ng64, [=] __device__(i64 g, double* acc) { acc[0] += p0[g + g * ng64].re; });
          const auto tr1 = reduce_sum<1>(dev, ng64, [=] __device__(i64 g, double* acc) { acc[0] += p1[g + g * ng64].re; });
          const double tru = std::max(0.0, tr0[0]) + (is_q0 ? pi_stat_00[0] : 0.0) +
                             (do_hw ? (H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2]) : 0.0);
          const double trd = std::max(0.0, tr1[0]) + (is_q0 ? pi_stat_00[1] : 0.0) +
                             (do_hw ? (H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2]) : 0.0);
          const double trt = tru + trd;
          if (trt > 1.0e-25) {
            wu_f_stat = (tru * tru) / (trt * trt);
            wd_f_stat = (trd * trd) / (trt * trt);
          } else {
            wu_f_stat = wd_f_stat = 0.0;
          }
          const double wuf = wu_f_stat, wdf = wd_f_stat;
          const c64* fp0 = d_F_pgg_mat[0];
          const c64* fp1 = d_F_pgg_mat[1];
          const c64* fueg = d_F_ueg_mat;
          parallel_for(dev, ngg, [=] __device__(i64 i) {
            d_K_raw[i] = d_V_mat[i] + (include_ueg_ch ? fueg[i] : c64{0.0, 0.0}) + fp0[i] * wuf + fp1[i] * wdf;
          });
        }
        psd_floor_herm(dev, ng, d_K_raw, d_K_ch_body);
        psd_sqrt_herm(dev, ng, d_K_ch_body, d_K_ch_sq);
      }

      // ---- A. Static dielectric constant eps_inf (at q = 0 for insulators) ----
      if (do_hw) {
        double H_tot_s[3][3] = {};
        for (int sp = 0; sp < nspin; ++sp)
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) H_tot_s[a][b] += H_stat[sp][a][b];
        for (int a = 0; a < 3; ++a)
          for (int b = a + 1; b < 3; ++b) H_tot_s[a][b] = H_tot_s[b][a] = 0.5 * (H_tot_s[a][b] + H_tot_s[b][a]);

        double head_k_fac = 1.0;
        if (nspin == 1) {
          head_k_fac = std::max(0.0, 1.0 - 0.5 * w_pgg_mean[0] * w_pgg_mean[0]);
        } else {
          const double hu = std::max(0.0, H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2]);
          const double hd = std::max(0.0, H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2]);
          const double ht = hu + hd;
          if (ht > 1.0e-25) {
            const double puu = (hu * hu) / (ht * ht);
            const double pdd = (hd * hd) / (ht * ht);
            head_k_fac = std::max(0.0, 1.0 - puu * w_pgg_mean[0] * w_pgg_mean[0] - pdd * w_pgg_mean[1] * w_pgg_mean[1]);
          }
        }

        double A_rpa_s[3][3], A_px_s[3][3];
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) {
            A_rpa_s[a][b] = H_tot_s[a][b];
            A_px_s[a][b] = head_k_fac * H_tot_s[a][b];
          }

        if (ng > 0 && d_Pi_stat && d_W_stat) {
          ArenaScope hsc(ar);
          c64* d_Pi_tot_s = ar.alloc<c64>(ngg);
          c64* d_W_tot_s = ar.alloc<c64>(3LL * ng);
          if (nspin == 1) {
            dev.copy(d_Pi_tot_s, d_Pi_stat, static_cast<std::size_t>(ngg) * sizeof(c64));
            dev.copy(d_W_tot_s, d_W_stat, static_cast<std::size_t>(3 * ng) * sizeof(c64));
          } else {
            parallel_for(dev, ngg, [=] __device__(i64 i) { d_Pi_tot_s[i] = d_Pi_stat[i] + d_Pi_stat[ngg + i]; });
            parallel_for(dev, 3LL * ng, [=] __device__(i64 i) { d_W_tot_s[i] = d_W_stat[i] + d_W_stat[3LL * ng + i]; });
          }
          c64* d_tmp = ar.alloc<c64>(ngg);
          c64* d_IB = ar.alloc<c64>(ngg);
          c64* d_WV = ar.alloc<c64>(3LL * ng);
          const i64 ng64 = ng;
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_V_sqrt, ng, 0, d_Pi_tot_s, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
          gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_V_sqrt, ng, 0, c64{0.0, 0.0}, d_IB, ng, 0, 1);
          parallel_for(dev, ng64, [=] __device__(i64 g) { d_IB[g + g * ng64].re += 1.0; });
          gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{1.0, 0.0}, d_W_tot_s, 3, 0, d_V_sqrt, ng, 0, c64{0.0, 0.0}, d_WV, 3, 0, 1);
          double L_rpa[3][3];
          wing_schur_3x3(dev, ng, d_IB, d_WV, L_rpa);
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) A_rpa_s[a][b] -= L_rpa[a][b];

          if (d_K_ch_sq) {
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K_ch_sq, ng, 0, d_Pi_tot_s, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_K_ch_sq, ng, 0, c64{0.0, 0.0}, d_IB, ng, 0, 1);
            parallel_for(dev, ng64, [=] __device__(i64 g) { d_IB[g + g * ng64].re += 1.0; });
            const double shf = std::sqrt(head_k_fac);
            gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{shf, 0.0}, d_W_tot_s, 3, 0, d_K_ch_sq, ng, 0, c64{0.0, 0.0}, d_WV, 3, 0, 1);
            double L_px[3][3];
            wing_schur_3x3(dev, ng, d_IB, d_WV, L_px);
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) A_px_s[a][b] -= L_px[a][b];
          }
        }
        for (int a = 0; a < 3; ++a) {
          res.eps_inf_rpa[a] = 1.0 + std::max(0.0, A_rpa_s[a][a]);
          res.eps_inf_px[a] = 1.0 + std::max(0.0, A_px_s[a][a]);
        }
      }

      // ---- B. Static Screened Interaction W_LR(q; 0) for SEX-1shot / SEX-SCF ----
      if (opt.build_w_isdf && isdf != nullptr && isdf->built) {
        ArenaScope wsc(ar);
        c64* d_W_isdf_q = ar.alloc<c64>(mm);
        if (!is_q0) {
          if (ng > 0 && d_Pi_stat && d_K_ch_sq && d_Zq_col) {
            c64* d_Pi_tot_s = ar.alloc<c64>(ngg);
            if (nspin == 1) {
              dev.copy(d_Pi_tot_s, d_Pi_stat, static_cast<std::size_t>(ngg) * sizeof(c64));
            } else {
              parallel_for(dev, ngg, [=] __device__(i64 i) { d_Pi_tot_s[i] = d_Pi_stat[i] + d_Pi_stat[ngg + i]; });
            }
            c64* d_tmp = ar.alloc<c64>(ngg);
            c64* d_Mscr = ar.alloc<c64>(ngg);
            c64* d_Wbody = ar.alloc<c64>(ngg);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K_ch_sq, ng, 0, d_Pi_tot_s, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
            gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_K_ch_sq, ng, 0, c64{0.0, 0.0}, d_Mscr, ng, 0, 1);
            const i64 ng64 = ng;
            parallel_for(dev, ng64, [=] __device__(i64 g) { d_Mscr[g + g * ng64].re += 1.0; });
            screened_w_from_pd(dev, ng, d_Mscr, d_V_sqrt, d_Wbody);
            c64* d_wz = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
            gemm_batched(dev, 'N', 'N', ng, nmu, ng, c64{1.0, 0.0}, d_Wbody, ng, 0, d_Zq_col, ng, 0, c64{0.0, 0.0}, d_wz, ng, 0, 1);
            gemm_batched(dev, 'C', 'N', nmu, nmu, ng, c64{1.0 / vol, 0.0}, d_Zq_col, ng, 0, d_wz, ng, 0, c64{0.0, 0.0}, d_W_isdf_q, nmu, 0, 1);
            symmetrize_herm_one(dev, d_W_isdf_q, nmu);
            c64* dst = res.W_isdf_q.data() + static_cast<std::size_t>(qi) * mm;
            dev.download(dst, d_W_isdf_q, static_cast<std::size_t>(mm) * sizeof(c64));

            if (use_ibz_q && iq_orb >= 0) {
              // Exact G-space crystal-orbit unfolding W_body(q) -> W_body(q') -> W_isdf(q') (< 1e-13 parity, handles G_q != 0!)
              auto pack_m = [](int a, int b, int c) -> i64 {
                return (static_cast<i64>(a + 2048) << 24) | (static_cast<i64>(b + 2048) << 12) | static_cast<i64>(c + 2048);
              };
              std::unordered_map<i64, int> miller_to_g;
              miller_to_g.reserve(static_cast<std::size_t>(ng) * 2);
              for (int g = 0; g < ng; ++g) {
                miller_to_g[pack_m(sp_g.miller[3 * g + 0], sp_g.miller[3 * g + 1], sp_g.miller[3 * g + 2])] = g;
              }
              c64* d_Wbody_j = ar.alloc<c64>(ngg);
              c64* d_Zqj_col = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
              i32* d_gmap = ar.alloc<i32>(ng);
              c64* d_phj = ar.alloc<c64>(ng);
              std::vector<i32> h_gmap(ng);
              std::vector<c64> h_phj(ng);
              std::vector<c64> h_zqj(static_cast<std::size_t>(ng) * nmu);
              std::vector<int> g_to_act_j(ng);

              for (int qj = 0; qj < nk; ++qj) {
                if (qj == qi || opt.bz_sym->q_to_rep[qj] != iq_orb) continue;
                const int op = opt.bz_sym->q_op[qj];
                const int tr = opt.bz_sym->q_tr[qj];
                if (op == 0 && tr == 1 && qj == qinv) {
                  c64* dst_inv = res.W_isdf_q.data() + static_cast<std::size_t>(qj) * mm;
                  for (i64 p = 0; p < mm; ++p) dst_inv[p] = conj(dst[p]);
                  continue;
                }
                Vec3 qj_frac{};
                for (int d = 0; d < 3; ++d) {
                  const int qp = kpos[qj][d];
                  qj_frac[d] = static_cast<double>(qp > mesh[d] / 2 ? qp - mesh[d] : qp) / static_cast<double>(mesh[d]);
                }
                const Vec3 rq = apply_recip_k(opt.bz_sym->recip[op], q_frac, tr ? -1 : +1);
                int gq[3];
                for (int d = 0; d < 3; ++d) gq[d] = static_cast<int>(std::llround(rq[d] - qj_frac[d]));
                const LrSphereV7 sp_j = build_lr_sphere_v7(full.lattice(), sphere_lat, qj_frac, opt.omega_lo, pcut);
                LDFT_REQUIRE(sp_j.ng() == ng, "TenXC v7 IBZ: rotated LR G-sphere size mismatch");
                const auto& wmat = opt.bz_sym->ops[op].w;
                const auto& tvec = opt.bz_sym->ops[op].t;
                const int sgn = tr ? -1 : +1;
                for (int gj = 0; gj < ng; ++gj) {
                  const int gp0 = sp_j.miller[3 * gj + 0];
                  const int gp1 = sp_j.miller[3 * gj + 1];
                  const int gp2 = sp_j.miller[3 * gj + 2];
                  const int d0 = gp0 - gq[0], d1 = gp1 - gq[1], d2 = gp2 - gq[2];
                  // G_src = sgn * W^T * (G' - G_q)
                  const int gs0 = sgn * (wmat[0][0] * d0 + wmat[1][0] * d1 + wmat[2][0] * d2);
                  const int gs1 = sgn * (wmat[0][1] * d0 + wmat[1][1] * d1 + wmat[2][1] * d2);
                  const int gs2 = sgn * (wmat[0][2] * d0 + wmat[1][2] * d1 + wmat[2][2] * d2);
                  auto it_m = miller_to_g.find(pack_m(gs0, gs1, gs2));
                  LDFT_REQUIRE(it_m != miller_to_g.end(), "TenXC v7 IBZ: rotated G-vector missing in representative sphere");
                  h_gmap[gj] = it_m->second;
                  const double ang = -kTwoPi * (gp0 * tvec[0] + gp1 * tvec[1] + gp2 * tvec[2]);
                  h_phj[gj] = c64{std::cos(ang), std::sin(ang)};
                }
                dev.upload(d_gmap, h_gmap.data(), h_gmap.size() * sizeof(i32));
                dev.upload(d_phj, h_phj.data(), h_phj.size() * sizeof(c64));
                parallel_for(dev, ngg, [=] __device__(i64 idx) {
                  const i64 r = idx % ng64;
                  const i64 c = idx / ng64;
                  const c64 wv = d_Wbody[static_cast<i64>(d_gmap[r]) + static_cast<i64>(d_gmap[c]) * ng64];
                  const c64 wc = tr ? conj(wv) : wv;
                  d_Wbody_j[idx] = d_phj[r] * wc * conj(d_phj[c]);
                });

                const Vec3 qj_cart = vecmat(qj_frac, B);
                for (int g = 0; g < ng; ++g) {
                  const int i0 = wrap_mod(sp_j.miller[3 * g + 0], n1);
                  const int i1 = wrap_mod(sp_j.miller[3 * g + 1], n2);
                  const int i2 = wrap_mod(sp_j.miller[3 * g + 2], n3);
                  g_to_act_j[g] = isdf->fft_to_act[(i0 * n2 + i1) * n3 + i2];
                }
                std::fill(h_zqj.begin(), h_zqj.end(), c64{0.0, 0.0});
                for (int mu = 0; mu < nmu; ++mu) {
                  const double ang = -(qj_cart[0] * isdf->r_cart_mu[3 * mu + 0] +
                                       qj_cart[1] * isdf->r_cart_mu[3 * mu + 1] +
                                       qj_cart[2] * isdf->r_cart_mu[3 * mu + 2]);
                  const c64 ph{std::cos(ang), std::sin(ang)};
                  const c64* zsrc = isdf->zeta_g_act.data() + static_cast<std::size_t>(mu) * isdf->ng_act;
                  c64* zdst = h_zqj.data() + static_cast<std::size_t>(mu) * ng;
                  for (int g = 0; g < ng; ++g) {
                    const int ag = g_to_act_j[g];
                    if (ag >= 0) zdst[g] = zsrc[ag] * ph;
                  }
                }
                dev.upload(d_Zqj_col, h_zqj.data(), h_zqj.size() * sizeof(c64));
                gemm_batched(dev, 'N', 'N', ng, nmu, ng, c64{1.0, 0.0}, d_Wbody_j, ng, 0, d_Zqj_col, ng, 0, c64{0.0, 0.0}, d_wz, ng, 0, 1);
                gemm_batched(dev, 'C', 'N', nmu, nmu, ng, c64{1.0 / vol, 0.0}, d_Zqj_col, ng, 0, d_wz, ng, 0, c64{0.0, 0.0}, d_W_isdf_q, nmu, 0, 1);
                symmetrize_herm_one(dev, d_W_isdf_q, nmu);
                dev.download(res.W_isdf_q.data() + static_cast<std::size_t>(qj) * mm, d_W_isdf_q, static_cast<std::size_t>(mm) * sizeof(c64));
              }
            } else if (qinv != qi) {
              c64* dst_inv = res.W_isdf_q.data() + static_cast<std::size_t>(qinv) * mm;
              for (i64 p = 0; p < mm; ++p) dst_inv[p] = conj(dst[p]);
            }
          }
        } else {
          // q == 0: Coupled (1 + ng) x (1 + ng) static screened interaction W_0(q=0; 0)
          const int nt0 = 1 + ng;
          const i64 nt02 = static_cast<i64>(nt0) * nt0;
          const i64 nt0_64 = nt0;
          const i64 ng64 = ng;
          c64* d_V0_sq = ar.alloc_zero<c64>(nt02);
          c64* d_Pi0 = ar.alloc_zero<c64>(nt02);
          c64* d_K0 = ar.alloc_zero<c64>(nt02);
          c64* d_K0_sq = ar.alloc<c64>(nt02);

          const double v00_pos = std::max(v_lr_00_eff, 1.0e-12);
          double pi00_tot = pi_stat_00[0] + (nspin == 2 ? pi_stat_00[1] : 0.0);
          if (do_hw && v_lr_00_eff > 1.0e-12) {
            double inv_eps_avg = 0.0;
            for (const auto& dir : kLebedev26) {
              const double qeq = dir.x * dir.x * res.eps_inf_px[0] + dir.y * dir.y * res.eps_inf_px[1] +
                                 dir.z * dir.z * res.eps_inf_px[2];
              inv_eps_avg += dir.w / std::max(1.0, qeq);
            }
            const double eps_eff = 1.0 / std::max(inv_eps_avg, 1.0e-6);
            pi00_tot += std::max(0.0, eps_eff - 1.0) / v_lr_00_eff;
          }
          double k00_fac = 1.0;
          if (nspin == 1) {
            k00_fac = std::max(0.0, 1.0 - 0.5 * w_pgg_mean[0] * w_pgg_mean[0]);
          } else {
            k00_fac = std::max(0.0, 1.0 - wu_f_stat * w_pgg_mean[0] * w_pgg_mean[0] -
                                    wd_f_stat * w_pgg_mean[1] * w_pgg_mean[1]);
          }
          const double k00_val = k00_fac * std::max(v_lr_00_eff, 0.0);
          const double sv00 = std::sqrt(v00_pos);
          parallel_for(dev, 1, [=] __device__(i64) {
            d_V0_sq[0] = c64{sv00, 0.0};
            d_Pi0[0] = c64{pi00_tot, 0.0};
            d_K0[0] = c64{k00_val, 0.0};
          });
          if (ng > 0) {
            parallel_for(dev, ng64, [=] __device__(i64 g) {
              d_V0_sq[(g + 1) + (g + 1) * nt0_64] = d_V_sqrt[g + g * ng64];
              if (d_pi_stat_0g) {
                const c64 p0g = (nspin == 1) ? d_pi_stat_0g[g] : (d_pi_stat_0g[g] + d_pi_stat_0g[ng64 + g]);
                d_Pi0[0 + (g + 1) * nt0_64] = p0g;
                d_Pi0[(g + 1) + 0 * nt0_64] = conj(p0g);
              }
            });
            parallel_for(dev, ngg, [=] __device__(i64 idx) {
              const i64 r = idx % ng64, c = idx / ng64;
              if (d_Pi_stat) {
                d_Pi0[(r + 1) + (c + 1) * nt0_64] = (nspin == 1) ? d_Pi_stat[idx] : (d_Pi_stat[idx] + d_Pi_stat[ngg + idx]);
              }
              if (d_K_ch_body) d_K0[(r + 1) + (c + 1) * nt0_64] = d_K_ch_body[idx];
            });
          }
          psd_sqrt_herm(dev, nt0, d_K0, d_K0_sq);
          c64* d_tmp0 = ar.alloc<c64>(nt02);
          c64* d_M0 = ar.alloc<c64>(nt02);
          c64* d_W0 = ar.alloc<c64>(nt02);
          gemm_batched(dev, 'N', 'N', nt0, nt0, nt0, c64{1.0, 0.0}, d_K0_sq, nt0, 0, d_Pi0, nt0, 0, c64{0.0, 0.0}, d_tmp0, nt0, 0, 1);
          gemm_batched(dev, 'N', 'N', nt0, nt0, nt0, c64{1.0, 0.0}, d_tmp0, nt0, 0, d_K0_sq, nt0, 0, c64{0.0, 0.0}, d_M0, nt0, 0, 1);
          parallel_for(dev, nt0_64, [=] __device__(i64 g) { d_M0[g + g * nt0_64].re += 1.0; });
          screened_w_from_pd(dev, nt0, d_M0, d_V0_sq, d_W0);
          c64 w00_h{0.0, 0.0};
          dev.download(&w00_h, d_W0, sizeof(c64));
          if (v_lr_00_eff > 1.0e-12) res.w_lr_00_ratio = w00_h.re / v_lr_00_eff;

          c64* d_z0_all = ar.alloc<c64>(static_cast<i64>(nt0) * nmu);
          double* d_z0_r = ar.alloc<double>(nmu);
          dev.upload(d_z0_r, isdf->z0.data(), static_cast<std::size_t>(nmu) * sizeof(double));
          const i64 nmu64 = nmu;
          parallel_for(dev, nt0_64 * nmu64, [=] __device__(i64 idx) {
            const i64 r = idx % nt0_64;
            const i64 mu = idx / nt0_64;
            d_z0_all[idx] = (r == 0) ? c64{d_z0_r[mu], 0.0} : d_Zq_col[(r - 1) + mu * ng64];
          });
          c64* d_wz0 = ar.alloc<c64>(static_cast<i64>(nt0) * nmu);
          gemm_batched(dev, 'N', 'N', nt0, nmu, nt0, c64{1.0, 0.0}, d_W0, nt0, 0, d_z0_all, nt0, 0, c64{0.0, 0.0}, d_wz0, nt0, 0, 1);
          gemm_batched(dev, 'C', 'N', nmu, nmu, nt0, c64{1.0 / vol, 0.0}, d_z0_all, nt0, 0, d_wz0, nt0, 0, c64{0.0, 0.0}, d_W_isdf_q, nmu, 0, 1);
          symmetrize_herm_one(dev, d_W_isdf_q, nmu);
          dev.download(res.W_isdf_q.data() + static_cast<std::size_t>(qi) * mm, d_W_isdf_q, static_cast<std::size_t>(mm) * sizeof(c64));
        }
      }

      // If dynamic G-space wings need d_K_ch_sq (lr_mode in {2, 3} && do_hw && n_dyn > 0), keep a host copy
      // or recompute below (only 1 q-point q=0!). Reset pointer since stat_sc is about to pop.
      d_K_ch_body = nullptr;
      d_K_ch_sq = nullptr;
    }

    // ---- C. Dynamic LR-dRPA, LR-ph-Dyson, and Optional MR-OS-Ring (TILED OVER FREQUENCIES!) ----
    if (n_dyn > 0) {
      ArenaScope dsc(ar);

      // Sylvester determinant-lemma Gram matrix G_V = (V^{1/2} Z_q)^H (V^{1/2} Z_q) and G_V^{1/2} (nmu x nmu)
      // Eliminates ALL n_G x n_G dynamic polarizability allocations & projections when fast_pi && lr_mode in {0, 1}!
      c64* d_Gv_sq = nullptr;
      if (use_det_lemma && ng > 0 && d_Zq_col && d_vlr_vec) {
        d_Gv_sq = ar.alloc<c64>(mm);
        ArenaScope gsc(ar);
        c64* d_Vz = ar.alloc<c64>(static_cast<i64>(ng) * nmu);
        c64* d_Gv = ar.alloc<c64>(mm);
        const i64 ng64 = ng;
        parallel_for(dev, ng64 * nmu, [=] __device__(i64 idx) {
          d_Vz[idx] = d_Zq_col[idx] * sqrt(d_vlr_vec[idx % ng64]);
        });
        gemm_batched(dev, 'C', 'N', nmu, nmu, ng, c64{1.0, 0.0}, d_Vz, ng, 0, d_Vz, ng, 0, c64{0.0, 0.0}, d_Gv, nmu, 0, 1);
        symmetrize_herm_one(dev, d_Gv, nmu);
        psd_sqrt_herm(dev, nmu, d_Gv, d_Gv_sq, /*tol=*/1.0e-15);
      }

      // Prepare G-space kernel blocks for PGG+UEG (lr_mode==2) or Iso-PGG (lr_mode==3)
      c64* d_K1_g = nullptr;
      c64* d_Kuu_g = nullptr;
      c64* d_Kud_g = nullptr;
      c64* d_Kdd_g = nullptr;
      c64* d_K_ch_sq_dyn = nullptr;
      if (ng > 0 && (opt.lr_mode == 2 || opt.lr_mode == 3)) {
        const bool with_ueg = (opt.lr_mode == 2);
        if (nspin == 1) {
          d_K1_g = ar.alloc<c64>(ngg);
          const c64* fp0 = d_F_pgg_mat[0];
          const c64* fueg = d_F_ueg_mat;
          parallel_for(dev, ngg, [=] __device__(i64 i) {
            d_K1_g[i] = d_V_mat[i] + fp0[i] * 0.5 + (with_ueg ? fueg[i] : c64{0.0, 0.0});
          });
          if (do_hw) {
            d_K_ch_sq_dyn = ar.alloc<c64>(ngg);
            ArenaScope ksc(ar);
            c64* d_kb = ar.alloc<c64>(ngg);
            psd_floor_herm(dev, ng, d_K1_g, d_kb);
            psd_sqrt_herm(dev, ng, d_kb, d_K_ch_sq_dyn);
          }
        } else {
          d_Kuu_g = ar.alloc<c64>(ngg);
          d_Kud_g = ar.alloc<c64>(ngg);
          d_Kdd_g = ar.alloc<c64>(ngg);
          const c64* fp0 = d_F_pgg_mat[0];
          const c64* fp1 = d_F_pgg_mat[1];
          const c64* fueg = d_F_ueg_mat;
          parallel_for(dev, ngg, [=] __device__(i64 i) {
            const c64 base = d_V_mat[i] + (with_ueg ? fueg[i] : c64{0.0, 0.0});
            d_Kud_g[i] = base;
            d_Kuu_g[i] = base + fp0[i];
            d_Kdd_g[i] = base + fp1[i];
          });
          if (do_hw) {
            // Rebuild charge-channel K_ch_sq for q=0 wings in UKS PGG+UEG / Iso-PGG
            const double hu = std::max(0.0, H_stat[0][0][0] + H_stat[0][1][1] + H_stat[0][2][2]);
            const double hd = std::max(0.0, H_stat[1][0][0] + H_stat[1][1][1] + H_stat[1][2][2]);
            const double ht = hu + hd;
            const double wuf = (ht > 1.0e-25) ? ((hu * hu) / (ht * ht)) : 0.0;
            const double wdf = (ht > 1.0e-25) ? ((hd * hd) / (ht * ht)) : 0.0;
            d_K_ch_sq_dyn = ar.alloc<c64>(ngg);
            ArenaScope ksc(ar);
            c64* d_kr = ar.alloc<c64>(ngg);
            c64* d_kb = ar.alloc<c64>(ngg);
            parallel_for(dev, ngg, [=] __device__(i64 i) {
              d_kr[i] = d_V_mat[i] + (with_ueg ? fueg[i] : c64{0.0, 0.0}) + fp0[i] * wuf + fp1[i] * wdf;
            });
            psd_floor_herm(dev, ng, d_kr, d_kb);
            psd_sqrt_herm(dev, ng, d_kb, d_K_ch_sq_dyn);
          }
        }
      }

      // Prepare Bloch-ISDF matrices for Full-PGG (lr_mode==1) and MR-OS-Ring (mr_mode==1)
      c64* d_Vlr_m = nullptr;
      c64* d_Vlr_sq_m = nullptr;
      c64* d_K1_fp = nullptr;
      c64* d_Kuu_fp = nullptr;
      c64* d_Kdd_fp = nullptr;
      if (want_full_pgg && nmu > 0) {
        d_Vlr_m = ar.alloc<c64>(mm);
        dev.upload(d_Vlr_m, V_lr_isdf_q.data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
        if (nspin == 1) {
          d_K1_fp = ar.alloc<c64>(mm);
          ArenaScope fpsc(ar);
          c64* d_fp0 = ar.alloc<c64>(mm);
          dev.upload(d_fp0, F_full_pgg_q[0].data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
          parallel_for(dev, mm, [=] __device__(i64 i) { d_K1_fp[i] = d_Vlr_m[i] + d_fp0[i] * 0.5; });
        } else {
          d_Vlr_sq_m = ar.alloc<c64>(mm);
          psd_sqrt_herm(dev, nmu, d_Vlr_m, d_Vlr_sq_m);
          d_Kuu_fp = ar.alloc<c64>(mm);
          d_Kdd_fp = ar.alloc<c64>(mm);
          ArenaScope fpsc(ar);
          c64* d_fp0 = ar.alloc<c64>(mm);
          c64* d_fp1 = ar.alloc<c64>(mm);
          dev.upload(d_fp0, F_full_pgg_q[0].data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
          dev.upload(d_fp1, F_full_pgg_q[1].data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
          parallel_for(dev, mm, [=] __device__(i64 i) {
            d_Kuu_fp[i] = d_Vlr_m[i] + d_fp0[i];
            d_Kdd_fp[i] = d_Vlr_m[i] + d_fp1[i];
          });
        }
      }
      c64* d_Vmr_sq = nullptr;
      if (want_mr_ring && nmu > 0) {
        d_Vmr_sq = ar.alloc<c64>(mm);
        ArenaScope mrsc(ar);
        c64* d_Vmr = ar.alloc<c64>(mm);
        dev.upload(d_Vmr, V_mr_isdf_q.data() + static_cast<std::size_t>(qi) * mm, static_cast<std::size_t>(mm) * sizeof(c64));
        psd_sqrt_herm(dev, nmu, d_Vmr, d_Vmr_sq);
      }

      // Dynamic frequency tile loop: only `cb <= freq_tile` (4) frequencies resident on GPU at once!
      for (int iw0 = 0; iw0 < n_dyn; iw0 += freq_tile) {
        const int cb = std::min(freq_tile, n_dyn - iw0);
        ArenaScope tile_sc(ar);

        c64* d_Pi_dyn = (need_g_mat_dyn && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * cb * ngg) : nullptr;
        c64* d_Pi_dyn_mu = need_pi_dyn_mu ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * cb * mm) : nullptr;
        c64* d_W_dyn = (do_hw && need_g_mat_dyn && ng > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * cb * 3 * ng) : nullptr;
        c64* d_W_dyn_mu = (do_hw && fast_pi && nmu > 0) ? ar.alloc_zero<c64>(static_cast<i64>(nspin) * cb * 3 * nmu) : nullptr;

        {
          ScopedTimer t_pi(dev, "v7: dyson_pi");
          if (fast_pi && d_Pi_dyn_mu) {
            // Fused multi-k panel layout [cb][nt_sp] per spin: ONE upload per tile + 1-2 batched GEMMs per spin!
            if (total_nt_q > 0) {
              std::vector<double> h_wd_all(static_cast<std::size_t>(cb) * total_nt_q);
              for (int sp = 0; sp < nspin; ++sp) {
                const std::size_t sp_off0 = kt_off[sp * nk];
                const std::size_t nt_sp = kt_off[(sp + 1) * nk] - sp_off0;
                if (nt_sp == 0) continue;
                const std::size_t sp_base = static_cast<std::size_t>(cb) * sp_off0;
                for (int k = 0; k < nk; ++k) {
                  const int ks = sp * nk + k;
                  const KTrans& kt = ktrans[ks];
                  const std::size_t nt = kt.ns.size();
                  if (nt == 0) continue;
                  const std::size_t k_loc = kt_off[ks] - sp_off0;
                  for (int b = 0; b < cb; ++b) {
                    const double w2 = omegas[iw0 + b] * omegas[iw0 + b];
                    double* dst = h_wd_all.data() + sp_base + static_cast<std::size_t>(b) * nt_sp + k_loc;
                    for (std::size_t t = 0; t < nt; ++t) {
                      const double num = g_s * kt.df_vec[t] * kt.de_vec[t];
                      dst[t] = (num > 0.0) ? (num * inv_vol_nk / (kt.de_vec[t] * kt.de_vec[t] + w2)) : 0.0;
                    }
                  }
                }
              }
              double* d_wd_tile_all = ar.alloc<double>(static_cast<i64>(cb) * static_cast<i64>(total_nt_q));
              dev.upload(d_wd_tile_all, h_wd_all.data(), h_wd_all.size() * sizeof(double));
              for (int sp = 0; sp < nspin; ++sp) {
                accum_isdf_panel_sp(sp, cb, d_wd_tile_all + static_cast<i64>(cb) * static_cast<i64>(kt_off[sp * nk]),
                                    d_Pi_dyn_mu + static_cast<i64>(sp) * cb * mm,
                                    d_W_dyn_mu ? (d_W_dyn_mu + static_cast<i64>(sp) * cb * 3 * nmu) : nullptr);
              }
            }
          } else {
            double* d_wd_tile_all = nullptr;
            if (total_nt_q > 0) {
              std::vector<double> h_wd_all(static_cast<std::size_t>(cb) * total_nt_q);
              for (int ks = 0; ks < nks; ++ks) {
                const KTrans& kt = ktrans[ks];
                const std::size_t nt = kt.ns.size();
                if (nt == 0) continue;
                const std::size_t base = static_cast<std::size_t>(cb) * kt_off[ks];
                for (int b = 0; b < cb; ++b) {
                  const double w2 = omegas[iw0 + b] * omegas[iw0 + b];
                  double* dst = h_wd_all.data() + base + static_cast<std::size_t>(b) * nt;
                  for (std::size_t t = 0; t < nt; ++t) {
                    const double num = g_s * kt.df_vec[t] * kt.de_vec[t];
                    dst[t] = (num > 0.0) ? (num * inv_vol_nk / (kt.de_vec[t] * kt.de_vec[t] + w2)) : 0.0;
                  }
                }
              }
              d_wd_tile_all = ar.alloc<double>(static_cast<i64>(cb) * static_cast<i64>(total_nt_q));
              dev.upload(d_wd_tile_all, h_wd_all.data(), h_wd_all.size() * sizeof(double));
            }
            for (int sp = 0; sp < nspin; ++sp) {
              for (int k = 0; k < nk; ++k) {
                const int ks = sp * nk + k;
                const KTrans& kt = ktrans[ks];
                const int nt = static_cast<int>(kt.ns.size());
                if (nt == 0) continue;
                ArenaScope ksc(ar);

                const double* d_wd = d_wd_tile_all + static_cast<i64>(cb) * static_cast<i64>(kt_off[ks]);
                const c64* d_head = d_all_head ? (d_all_head + static_cast<i64>(3 * kt_off[ks])) : nullptr;

                if (d_Pi_dyn && ng > 0) {
                  c64* d_M_g = ar.alloc<c64>(static_cast<i64>(ng) * nt);
                  build_m_g_for_k(sp, k, kt, d_M_g);
                  accum_tile_dev(d_M_g, ng, nt, cb, d_wd,
                                 d_Pi_dyn + static_cast<i64>(sp) * cb * ngg,
                                 d_head, d_W_dyn ? (d_W_dyn + static_cast<i64>(sp) * cb * 3 * ng) : nullptr);
                }
                if (d_Pi_dyn_mu && nmu > 0) {
                  c64* d_M_mu = ar.alloc<c64>(static_cast<i64>(nmu) * nt);
                  build_m_mu_for_k(sp, k, kt, d_M_mu);
                  accum_tile_dev(d_M_mu, nmu, nt, cb, d_wd,
                                 d_Pi_dyn_mu + static_cast<i64>(sp) * cb * mm,
                                 nullptr, nullptr);
                }
              }
            }
          }

          // Project Bloch-ISDF Pi_mu -> LR G-sphere ONLY when NOT using determinant lemma!
          if (fast_pi && !use_det_lemma && ng > 0 && d_Zq_col && d_Pi_dyn && d_Pi_dyn_mu) {
            ArenaScope psc(ar);
            const i64 gm = static_cast<i64>(ng) * nmu;
            c64* d_tmp_gm = ar.alloc<c64>(static_cast<i64>(cb) * gm);
            for (int sp = 0; sp < nspin; ++sp) {
              gemm_batched(dev, 'N', 'N', ng, nmu, nmu, c64{1.0, 0.0},
                           d_Zq_col, ng, 0, d_Pi_dyn_mu + static_cast<i64>(sp) * cb * mm, nmu, mm,
                           c64{0.0, 0.0}, d_tmp_gm, ng, gm, cb);
              gemm_batched(dev, 'N', 'C', ng, ng, nmu, c64{1.0, 0.0},
                           d_tmp_gm, ng, gm, d_Zq_col, ng, 0, c64{0.0, 0.0},
                           d_Pi_dyn + static_cast<i64>(sp) * cb * ngg, ng, ngg, cb);
              if (d_W_dyn && d_W_dyn_mu) {
                gemm_batched(dev, 'N', 'C', 3, ng, nmu, c64{1.0, 0.0},
                             d_W_dyn_mu + static_cast<i64>(sp) * cb * 3 * nmu, 3, 3LL * nmu,
                             d_Zq_col, ng, 0, c64{0.0, 0.0},
                             d_W_dyn + static_cast<i64>(sp) * cb * 3 * ng, 3, 3LL * ng, cb);
              }
            }
          }

          for (int sp = 0; sp < nspin; ++sp) {
            if (d_Pi_dyn) symmetrize_herm_batched(dev, d_Pi_dyn + static_cast<i64>(sp) * cb * ngg, ng, cb);
            if (d_Pi_dyn_mu) symmetrize_herm_batched(dev, d_Pi_dyn_mu + static_cast<i64>(sp) * cb * mm, nmu, cb);
          }
        }

        std::vector<double> w_fac_tile(cb);
        for (int b = 0; b < cb; ++b) w_fac_tile[b] = q_weight * w_omegas[iw0 + b];

        // 1. LR-dRPA body (via exact Sylvester determinant lemma in nmu-space when use_det_lemma,
        //    evaluated BEFORE q=0 z0 projection to preserve machine-precision parity with G-space!)
        //    + G-space PGG+UEG / Iso-PGG Dyson body when lr_mode in {2, 3}.
        c64* d_Pi_tot_tile = nullptr;
        c64* d_Pi_mu_tot_tile = nullptr;
        {
          ScopedTimer t_ev(dev, "v7: dyson_eval");
          if (use_det_lemma) {
            if (ng > 0 && d_Gv_sq && d_Pi_dyn_mu) {
              if (nspin == 1) {
                d_Pi_mu_tot_tile = d_Pi_dyn_mu;
              } else {
                const i64 sp_off = static_cast<i64>(cb) * mm;
                d_Pi_mu_tot_tile = ar.alloc<c64>(sp_off);
                parallel_for(dev, sp_off, [=] __device__(i64 i) {
                  d_Pi_mu_tot_tile[i] = d_Pi_dyn_mu[i] + d_Pi_dyn_mu[sp_off + i];
                });
              }
              const double e_drpa_tile = eval_drpa_batched_sum(dev, nmu, cb, d_Gv_sq, d_Pi_mu_tot_tile, 1.0, w_fac_tile);
              res.e_c_drpa_body += e_drpa_tile;
              if (opt.lr_mode == 0) res.e_c_dyson_body += e_drpa_tile;
            }
          } else if (ng > 0 && d_Pi_dyn) {
            if (nspin == 1) {
              d_Pi_tot_tile = d_Pi_dyn;
            } else {
              const i64 sp_off = static_cast<i64>(cb) * ngg;
              d_Pi_tot_tile = ar.alloc<c64>(sp_off);
              parallel_for(dev, sp_off, [=] __device__(i64 i) { d_Pi_tot_tile[i] = d_Pi_dyn[i] + d_Pi_dyn[sp_off + i]; });
            }
            const double e_drpa_tile = eval_drpa_batched_sum(dev, ng, cb, d_V_sqrt, d_Pi_tot_tile, 1.0, w_fac_tile);
            res.e_c_drpa_body += e_drpa_tile;
            if (opt.lr_mode == 0) {
              res.e_c_dyson_body += e_drpa_tile;
            } else if (opt.lr_mode == 2 || opt.lr_mode == 3) {
              if (nspin == 1) {
                res.e_c_dyson_body += eval_dyson_body_batched_rks(dev, ng, cb, d_Pi_tot_tile, d_V_mat, d_K1_g, w_fac_tile);
              } else {
                res.e_c_dyson_body += eval_dyson_body_batched_uks(dev, ng, cb, d_Pi_dyn,
                                                                  d_Pi_dyn + static_cast<i64>(cb) * ngg,
                                                                  d_V_sqrt, d_Kuu_g, d_Kud_g, d_Kdd_g, w_fac_tile);
              }
            }
          }
        }

        // 2. Exact 13-direction Lebedev q -> 0 optical head & local-field wings (evaluated BEFORE q=0 z0 projection!)
        if (do_hw) {
          ScopedTimer t_hw(dev, "v7: dyson_hw");
          for (int b = 0; b < cb; ++b) {
            const int iw = iw0 + b;
            const double w_fac = w_fac_tile[b];
            double H_tot_w[3][3] = {};
            for (int sp = 0; sp < nspin; ++sp) {
              const auto& Hm = H_dyn[static_cast<std::size_t>(sp) * n_dyn + iw];
              for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c) H_tot_w[a][c] += Hm[a][c];
            }
            for (int a = 0; a < 3; ++a)
              for (int c = a + 1; c < 3; ++c) H_tot_w[a][c] = H_tot_w[c][a] = 0.5 * (H_tot_w[a][c] + H_tot_w[c][a]);

            double A_rpa_w[3][3];
            for (int a = 0; a < 3; ++a)
              for (int c = 0; c < 3; ++c) A_rpa_w[a][c] = H_tot_w[a][c];

            if (use_det_lemma) {
              // Exact push-through Schur complement in nmu-space:
              //   W_G V^{1/2} (I_G + V^{1/2} Z Pi_mu Z^H V^{1/2})^{-1} V^{1/2} W_G^H
              // = W_mu G_V^{1/2} (I_mu + G_V^{1/2} Pi_mu G_V^{1/2})^{-1} G_V^{1/2} W_mu^H!
              if (ng > 0 && d_W_dyn_mu && d_Pi_mu_tot_tile && d_Gv_sq) {
                ArenaScope hw_sc(ar);
                c64* d_Wm_tot = ar.alloc<c64>(3LL * nmu);
                const c64* w0 = d_W_dyn_mu + static_cast<i64>(b) * 3 * nmu;
                if (nspin == 1) {
                  dev.copy(d_Wm_tot, w0, static_cast<std::size_t>(3 * nmu) * sizeof(c64));
                } else {
                  const c64* w1 = d_W_dyn_mu + (static_cast<i64>(cb) + b) * 3 * nmu;
                  parallel_for(dev, 3LL * nmu, [=] __device__(i64 i) { d_Wm_tot[i] = w0[i] + w1[i]; });
                }
                const c64* d_pm_w = d_Pi_mu_tot_tile + static_cast<i64>(b) * mm;
                c64* d_tmp = ar.alloc<c64>(mm);
                c64* d_IB = ar.alloc<c64>(mm);
                c64* d_WG = ar.alloc<c64>(3LL * nmu);
                const i64 nmu64 = nmu;
                gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_Gv_sq, nmu, 0, d_pm_w, nmu, 0, c64{0.0, 0.0}, d_tmp, nmu, 0, 1);
                gemm_batched(dev, 'N', 'N', nmu, nmu, nmu, c64{1.0, 0.0}, d_tmp, nmu, 0, d_Gv_sq, nmu, 0, c64{0.0, 0.0}, d_IB, nmu, 0, 1);
                parallel_for(dev, nmu64, [=] __device__(i64 m) { d_IB[m + m * nmu64].re += 1.0; });
                gemm_batched(dev, 'N', 'N', 3, nmu, nmu, c64{1.0, 0.0}, d_Wm_tot, 3, 0, d_Gv_sq, nmu, 0, c64{0.0, 0.0}, d_WG, 3, 0, 1);
                double L_rpa_w[3][3];
                wing_schur_3x3(dev, nmu, d_IB, d_WG, L_rpa_w);
                for (int a = 0; a < 3; ++a)
                  for (int c = 0; c < 3; ++c) A_rpa_w[a][c] -= L_rpa_w[a][c];
              }
            } else if (ng > 0 && d_W_dyn && d_Pi_tot_tile) {
              ArenaScope hw_sc(ar);
              const c64* d_Pi_tot_w = d_Pi_tot_tile + static_cast<i64>(b) * ngg;
              c64* d_W_tot_w = ar.alloc<c64>(3LL * ng);
              const c64* w0 = d_W_dyn + static_cast<i64>(b) * 3 * ng;
              if (nspin == 1) {
                dev.copy(d_W_tot_w, w0, static_cast<std::size_t>(3 * ng) * sizeof(c64));
              } else {
                const c64* w1 = d_W_dyn + (static_cast<i64>(cb) + b) * 3 * ng;
                parallel_for(dev, 3LL * ng, [=] __device__(i64 i) { d_W_tot_w[i] = w0[i] + w1[i]; });
              }
              c64* d_tmp = ar.alloc<c64>(ngg);
              c64* d_IB = ar.alloc<c64>(ngg);
              c64* d_WV = ar.alloc<c64>(3LL * ng);
              const i64 ng64 = ng;
              gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_V_sqrt, ng, 0, d_Pi_tot_w, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
              gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_V_sqrt, ng, 0, c64{0.0, 0.0}, d_IB, ng, 0, 1);
              parallel_for(dev, ng64, [=] __device__(i64 g) { d_IB[g + g * ng64].re += 1.0; });
              gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{1.0, 0.0}, d_W_tot_w, 3, 0, d_V_sqrt, ng, 0, c64{0.0, 0.0}, d_WV, 3, 0, 1);
              double L_rpa_w[3][3];
              wing_schur_3x3(dev, ng, d_IB, d_WV, L_rpa_w);
              for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c) A_rpa_w[a][c] -= L_rpa_w[a][c];
            }

            double A_dys_w[3][3];
            if (opt.lr_mode == 0) {
              for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c) A_dys_w[a][c] = A_rpa_w[a][c];
            } else if (opt.lr_mode == 1) {
              double fp_hfac = 1.0;
              if (nspin == 1) {
                fp_hfac = std::max(0.0, 1.0 - 0.5 * gx_means[0]);
              } else {
                const auto& Hu = H_dyn[iw];
                const auto& Hd = H_dyn[static_cast<std::size_t>(n_dyn) + iw];
                const double tru = std::max(0.0, Hu[0][0] + Hu[1][1] + Hu[2][2]);
                const double trd = std::max(0.0, Hd[0][0] + Hd[1][1] + Hd[2][2]);
                const double trt = tru + trd;
                if (trt > 1.0e-25) {
                  const double puu = (tru * tru) / (trt * trt);
                  const double pdd = (trd * trd) / (trt * trt);
                  fp_hfac = std::max(0.0, 1.0 - puu * gx_means[0] - pdd * gx_means[1]);
                }
              }
              for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c) A_dys_w[a][c] = fp_hfac * A_rpa_w[a][c];
            } else {
              double h_fac = 1.0;
              if (nspin == 1) {
                h_fac = std::max(0.0, 1.0 - 0.5 * w_pgg_mean[0] * w_pgg_mean[0]);
              } else {
                const auto& Hu = H_dyn[iw];
                const auto& Hd = H_dyn[static_cast<std::size_t>(n_dyn) + iw];
                const double tru = std::max(0.0, Hu[0][0] + Hu[1][1] + Hu[2][2]);
                const double trd = std::max(0.0, Hd[0][0] + Hd[1][1] + Hd[2][2]);
                const double trt = tru + trd;
                if (trt > 1.0e-25) {
                  const double puu = (tru * tru) / (trt * trt);
                  const double pdd = (trd * trd) / (trt * trt);
                  h_fac = std::max(0.0, 1.0 - puu * w_pgg_mean[0] * w_pgg_mean[0] - pdd * w_pgg_mean[1] * w_pgg_mean[1]);
                }
              }
              for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c) A_dys_w[a][c] = h_fac * H_tot_w[a][c];
              if (ng > 0 && d_W_dyn && d_Pi_tot_tile && d_K_ch_sq_dyn) {
                ArenaScope hw_sc(ar);
                const c64* d_Pi_tot_w = d_Pi_tot_tile + static_cast<i64>(b) * ngg;
                c64* d_W_tot_w = ar.alloc<c64>(3LL * ng);
                const c64* w0 = d_W_dyn + static_cast<i64>(b) * 3 * ng;
                if (nspin == 1) {
                  dev.copy(d_W_tot_w, w0, static_cast<std::size_t>(3 * ng) * sizeof(c64));
                } else {
                  const c64* w1 = d_W_dyn + (static_cast<i64>(cb) + b) * 3 * ng;
                  parallel_for(dev, 3LL * ng, [=] __device__(i64 i) { d_W_tot_w[i] = w0[i] + w1[i]; });
                }
                c64* d_tmp = ar.alloc<c64>(ngg);
                c64* d_IB = ar.alloc<c64>(ngg);
                c64* d_WK = ar.alloc<c64>(3LL * ng);
                const i64 ng64 = ng;
                gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_K_ch_sq_dyn, ng, 0, d_Pi_tot_w, ng, 0, c64{0.0, 0.0}, d_tmp, ng, 0, 1);
                gemm_batched(dev, 'N', 'N', ng, ng, ng, c64{1.0, 0.0}, d_tmp, ng, 0, d_K_ch_sq_dyn, ng, 0, c64{0.0, 0.0}, d_IB, ng, 0, 1);
                parallel_for(dev, ng64, [=] __device__(i64 g) { d_IB[g + g * ng64].re += 1.0; });
                const double shf = std::sqrt(h_fac);
                gemm_batched(dev, 'N', 'N', 3, ng, ng, c64{shf, 0.0}, d_W_tot_w, 3, 0, d_K_ch_sq_dyn, ng, 0, c64{0.0, 0.0}, d_WK, 3, 0, 1);
                double L_px_w[3][3];
                wing_schur_3x3(dev, ng, d_IB, d_WK, L_px_w);
                for (int a = 0; a < 3; ++a)
                  for (int c = 0; c < 3; ++c) A_dys_w[a][c] -= L_px_w[a][c];
              }
            }

            double hw_rpa = 0.0, hw_dys = 0.0;
            for (const auto& dir : kLebedev26) {
              const double qv[3] = {dir.x, dir.y, dir.z};
              auto quad_form = [&](const double M[3][3]) -> double {
                double s_val = 0.0;
                for (int a = 0; a < 3; ++a)
                  for (int c = 0; c < 3; ++c) s_val += qv[a] * M[a][c] * qv[c];
                return std::max(0.0, s_val);
              };
              const double xH = quad_form(H_tot_w);
              const double xA_rpa = quad_form(A_rpa_w);
              const double xA_dys = quad_form(A_dys_w);
              hw_rpa += dir.w * (log1p_minus_x_pos(xA_rpa) + (xA_rpa - xH));
              const double alpha_hw = (xA_rpa > 1.0e-12) ? std::min(1.0, xA_dys / xA_rpa) : 0.0;
              hw_dys += dir.w * (-(xA_rpa * dyson_f_pos(xA_dys) + alpha_hw * std::max(0.0, xH - xA_rpa)));
            }
            res.e_c_drpa_hw += w_fac * hw_rpa;
            res.e_c_dyson_hw += w_fac * (opt.lr_mode == 0 ? hw_rpa : hw_dys);
          }
        }

        // 3. Batched Bloch-ISDF Full-PGG Dyson body & Optional Periodic MR-OS-Ring (in-place vol scaling, zero copy!)
        if ((want_full_pgg || want_mr_ring) && d_Pi_dyn_mu && nmu > 0) {
          ScopedTimer t_mu(dev, "v7: dyson_isdf_eval");
          const i64 sp_off = static_cast<i64>(cb) * mm;
          if (is_q0 && d_uhat_z0) {
            for (int sp = 0; sp < nspin; ++sp) {
              for (int b = 0; b < cb; ++b) {
                // CRITICAL: at q=0, project out z0 = zeta_mu(G=0) to eliminate ISDF G=0 leakage on slabs/spinels!
                project_out_real_unit(dev, nmu, d_Pi_dyn_mu + (static_cast<i64>(sp) * cb + b) * mm, d_uhat_z0);
              }
            }
          }
          parallel_for(dev, static_cast<i64>(nspin) * sp_off, [=] __device__(i64 i) {
            d_Pi_dyn_mu[i] = d_Pi_dyn_mu[i] * vol;
          });
          const c64* d_pm_u = d_Pi_dyn_mu;
          const c64* d_pm_d = (nspin == 2) ? (d_Pi_dyn_mu + sp_off) : nullptr;

          if (want_full_pgg) {
            if (nspin == 1) {
              res.e_c_dyson_body += eval_dyson_body_batched_rks(dev, nmu, cb, d_pm_u, d_Vlr_m, d_K1_fp, w_fac_tile);
            } else {
              res.e_c_dyson_body += eval_dyson_body_batched_uks(dev, nmu, cb, d_pm_u, d_pm_d, d_Vlr_sq_m,
                                                                d_Kuu_fp, d_Vlr_m, d_Kdd_fp, w_fac_tile);
            }
          }
          if (want_mr_ring) {
            res.e_c_mr_ring += eval_mr_ring_batched(dev, nmu, cb, nspin, d_Vmr_sq, d_pm_u, d_pm_d,
                                                    opt.alpha_mr, w_fac_tile);
          }
        }
      }
    }
  }

  res.nq = nq_eval;
  res.e_c_drpa_total = res.e_c_drpa_body + res.e_c_drpa_hw;
  res.e_c_dyson_total = res.e_c_dyson_body + res.e_c_dyson_hw;
  return res;
}

}  // namespace ldft
