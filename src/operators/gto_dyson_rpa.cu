// Layer 3 (operators): TenXC v7 GPU O(N^3)/O(N^4) Analytic-Nlam=0 Dyson LR-RPA + F_xc
// and VarPro Laplace sigma^2-regularized MR,OS-MP2 engine (gto_dyson_rpa.hpp).
#include "operators/gto_dyson_rpa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/host_lapack.hpp"
#include "numerics/ozaki.hpp"
#include "operators/gto_grid.hpp"
#include "operators/xc_sr_v7.hpp"

namespace ldft::gto {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kTwoOverSqrtPi = 1.1283791670955125739;

using Clock = std::chrono::steady_clock;
double elapsed_s(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// Verified VarPro Laplace quadrature for K_{sigma^2=4}(D) = (1 - exp(-4 D^2)) / D on D in [0, 200] Ha:
//   max_abs = 5.59e-7, max_rel(D > 0.02) = 2.18e-5, ||w||_1 = 12.21.
// Scales homogeneously to arbitrary sigma^2 > 0 via s = sqrt(sigma^2 / 4.0):
//   t -> s * t, w -> s * w, (a, b) -> (s * a, s * b), (u, v) -> (s * u, s * v).
constexpr int kVarProReal = 10;
constexpr int kVarProCplx = 4;
constexpr double kVpRealT[kVarProReal] = {
    0.0022852643, 0.0109884182, 0.0254376563, 0.0538330834, 0.1080927320,
    0.2067877605, 0.3844162229, 0.7067587690, 1.3279100789, 3.5022027492,
};
constexpr double kVpRealW[kVarProReal] = {
    0.0057515586, 0.0111409112, 0.0194668377, 0.0391307210, 0.0723589394,
    0.1305678422, 0.2350275707, 0.4316364881, 0.8969125237, 1.2367226267,
};
constexpr double kVpCplxA[kVarProCplx] = {2.2912560391, 4.9598476535, 5.5063867114, 5.6130511159};
constexpr double kVpCplxB[kVarProCplx] = {0.6804273445, 2.2229790693, 5.3067407497, 8.6438146392};
constexpr double kVpCplxU[kVarProCplx] = {0.5358734245, -4.5037962896, 0.9059886413, -0.0167817870};
constexpr double kVpCplxV[kVarProCplx] = {0.5719613337, -2.0856649552, -0.4618806359, 0.0506399066};

void dgemm_dispatch(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                    const double* b, int ldb, double beta, double* c, int ldc, int ozaki_slices) {
  if (ozaki_slices >= 2 && ozaki_slices <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<i64>(m) * n * k >= (1LL << 24)) {
    if (dgemm_ozaki(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, ozaki_slices)) return;
  }
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void sgemm_tc_dispatch(Device& dev, char ta, char tb, int m, int n, int k, float alpha, const float* a, int lda,
                       const float* b, int ldb, float beta, float* c, int ldc) {
  gemm_batched_tc(dev, default_corr_tc_mode(dev), ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

// Compute spherical shell offsets on host for a HostBasis (matches GtoGrid convention).
std::vector<int> shell_sph_offsets(const HostBasis& hb, bool& cartesian) {
  const int nsh = static_cast<int>(hb.shells.size());
  int nc_sum = 0, nsp_sum = 0;
  for (int s = 0; s < nsh; ++s) {
    const int l = hb.shells[s].l;
    nc_sum += (l + 1) * (l + 2) / 2;
    nsp_sum += 2 * l + 1;
  }
  cartesian = (hb.nsph == nc_sum && hb.nsph != nsp_sum);
  std::vector<int> off(nsh);
  int pos = 0;
  for (int s = 0; s < nsh; ++s) {
    off[s] = pos;
    const int l = hb.shells[s].l;
    pos += cartesian ? ((l + 1) * (l + 2) / 2) : (2 * l + 1);
  }
  return off;
}

// Evaluate spherical basis values (deriv=0) at ng points (pts: ng x 4) into col-major out (ng x nsph).
void eval_basis_val(Device& dev, const GtoDf::DevBasis& b, const int* d_sph_off, bool cartesian, const double* pts,
                    int ng, double* out) {
  const Shell* sh = b.shells;
  const double* ex = b.exps;
  const double* cf = b.coefs;
  const double* c2s = b.c2s;
  const int nc_all = b.ncart;
  const int nsh = b.nshell;
  parallel_for(dev, static_cast<i64>(ng) * nsh, [=] __device__(i64 idx) {
    const int g = static_cast<int>(idx % ng);
    const int s = static_cast<int>(idx / ng);
    const Shell S = sh[s];
    const double dx = pts[4LL * g] - S.center[0];
    const double dy = pts[4LL * g + 1] - S.center[1];
    const double dz = pts[4LL * g + 2] - S.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double R = 0.0;
    for (int p = 0; p < S.nprim; ++p) {
      const double ar2 = ex[S.prim + p] * r2;
      if (ar2 > 60.0) continue;
      R += cf[S.prim + p] * exp(-ar2);
    }
    R *= S.fac;
    const int l = S.l;
    const int nc = (l + 1) * (l + 2) / 2;
    const int nsp = cartesian ? nc : (2 * l + 1);
    const int s0 = d_sph_off[s];
    if (R == 0.0) {
      for (int j = 0; j < nsp; ++j) out[static_cast<i64>(s0 + j) * ng + g] = 0.0;
      return;
    }
    constexpr int width = 7;
    for (int j0 = 0; j0 < nsp; j0 += width) {
      double v[width] = {};
      int m = 0;
      for (int ii = l; ii >= 0; --ii)
        for (int jj = l - ii; jj >= 0; --jj, ++m) {
          const int kk = l - ii - jj;
          double px = 1.0, py = 1.0, pz = 1.0;
          for (int q = 0; q < ii; ++q) px *= dx;
          for (int q = 0; q < jj; ++q) py *= dy;
          for (int q = 0; q < kk; ++q) pz *= dz;
          const double v0 = px * py * pz * R;
          const double* row = c2s + static_cast<i64>(s0 + j0) * nc_all + S.cart + m;
#pragma unroll
          for (int j = 0; j < width; ++j) {
            if (j0 + j >= nsp) continue;
            v[j] += row[static_cast<i64>(j) * nc_all] * v0;
          }
        }
#pragma unroll
      for (int j = 0; j < width; ++j) {
        if (j0 + j >= nsp) continue;
        out[static_cast<i64>(s0 + j0 + j) * ng + g] = v[j];
      }
    }
  });
}

// Evaluate spherical basis values + gradients (deriv=1) at ng points into col-major out ((4*ng) x nsph).
void eval_basis_val_grad(Device& dev, const GtoDf::DevBasis& b, const int* d_sph_off, bool cartesian, const double* pts,
                         int ng, double* out) {
  const Shell* sh = b.shells;
  const double* ex = b.exps;
  const double* cf = b.coefs;
  const double* c2s = b.c2s;
  const int nc_all = b.ncart;
  const int nsh = b.nshell;
  const i64 ld = 4LL * ng;
  parallel_for(dev, static_cast<i64>(ng) * nsh, [=] __device__(i64 idx) {
    const int g = static_cast<int>(idx % ng);
    const int s = static_cast<int>(idx / ng);
    const Shell S = sh[s];
    const double dx = pts[4LL * g] - S.center[0];
    const double dy = pts[4LL * g + 1] - S.center[1];
    const double dz = pts[4LL * g + 2] - S.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double R = 0.0, D = 0.0;
    for (int p = 0; p < S.nprim; ++p) {
      const double a = ex[S.prim + p], ar2 = a * r2;
      if (ar2 > 60.0) continue;
      const double t = cf[S.prim + p] * exp(-ar2);
      R += t;
      D -= 2.0 * a * t;
    }
    R *= S.fac;
    D *= S.fac;
    const int l = S.l;
    const int nc = (l + 1) * (l + 2) / 2;
    const int nsp = cartesian ? nc : (2 * l + 1);
    const int s0 = d_sph_off[s];
    constexpr int width = 7;
    for (int j0 = 0; j0 < nsp; j0 += width) {
      double v[width][4] = {};
      int m = 0;
      for (int ii = l; ii >= 0; --ii)
        for (int jj = l - ii; jj >= 0; --jj, ++m) {
          const int kk = l - ii - jj;
          double px = 1.0, py = 1.0, pz = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
          for (int q = 0; q < ii; ++q) {
            qx = qx * dx + px;
            px *= dx;
          }
          for (int q = 0; q < jj; ++q) {
            qy = qy * dy + py;
            py *= dy;
          }
          for (int q = 0; q < kk; ++q) {
            qz = qz * dz + pz;
            pz *= dz;
          }
          const double mono = px * py * pz;
          const double v0 = mono * R;
          const double v1 = (qx * py * pz) * R + mono * D * dx;
          const double v2 = (px * qy * pz) * R + mono * D * dy;
          const double v3 = (px * py * qz) * R + mono * D * dz;
          const double* row = c2s + static_cast<i64>(s0 + j0) * nc_all + S.cart + m;
#pragma unroll
          for (int j = 0; j < width; ++j) {
            if (j0 + j >= nsp) continue;
            const double t = row[static_cast<i64>(j) * nc_all];
            v[j][0] += t * v0;
            v[j][1] += t * v1;
            v[j][2] += t * v2;
            v[j][3] += t * v3;
          }
        }
#pragma unroll
      for (int j = 0; j < width; ++j) {
        if (j0 + j >= nsp) continue;
        double* o = out + static_cast<i64>(s0 + j0 + j) * ld + g;
        o[0] = v[j][0];
        o[ng] = v[j][1];
        o[2LL * ng] = v[j][2];
        o[3LL * ng] = v[j][3];
      }
    }
  });
}

// Evaluate phi_o (npoints x nocc_full, col-major), rho_s (npoints), and w_iso (npoints) for one spin channel.
void build_spin_grid(Device& dev, const GtoDf::DevBasis& orb, const int* d_orb_sph, bool orb_cart,
                     const double* d_pts, int npoints, const double* d_co_full, int nocc_full,
                     double* d_phi_o, double* d_rho_s, double* d_w_iso) {
  if (nocc_full <= 0) {
    dev.zero(d_rho_s, static_cast<std::size_t>(npoints) * sizeof(double));
    parallel_for(dev, npoints, [=] __device__(i64 g) { d_w_iso[g] = 1.0; });
    return;
  }
  const int nao = orb.nsph;
  const int blk = std::min(npoints, 2048);
  ArenaScope sc(dev.arena());
  double* ao_blk = dev.arena().alloc<double>(4LL * blk * nao);
  double* mo_blk = dev.arena().alloc<double>(4LL * blk * nocc_full);
  for (int g0 = 0; g0 < npoints; g0 += blk) {
    const int nb = std::min(blk, npoints - g0);
    eval_basis_val_grad(dev, orb, d_orb_sph, orb_cart, d_pts + 4LL * g0, nb, ao_blk);
    gemm_f64(dev, 'N', 'N', 4 * nb, nocc_full, nao, 1.0, ao_blk, 4 * nb, d_co_full, nao, 0.0, mo_blk, 4 * nb);
    parallel_for(dev, nb, [=] __device__(i64 loc) {
      const i64 g = g0 + loc;
      double rho = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, tau = 0.0;
      const i64 ld = 4LL * nb;
      for (int i = 0; i < nocc_full; ++i) {
        const double* col = mo_blk + static_cast<i64>(i) * ld + loc;
        const double p0 = col[0], px = col[nb], py = col[2LL * nb], pz = col[3LL * nb];
        d_phi_o[g + static_cast<i64>(i) * npoints] = p0;
        rho += p0 * p0;
        gx += 2.0 * p0 * px;
        gy += 2.0 * p0 * py;
        gz += 2.0 * p0 * pz;
        tau += 0.5 * (px * px + py * py + pz * pz);
      }
      const double sig = gx * gx + gy * gy + gz * gz;
      d_rho_s[g] = rho;
      d_w_iso[g] = w_iso_beta_eval(rho, sig, tau);
    });
  }
}

// Compute V_aux(omega) = W @ V_2c(omega) @ W^T (naux_eff x naux_eff, symmetric, col-major on device).
// If omega >= 1e5, sets V_aux = I (exact full-range 1/r Coulomb in orthonormal J-metric basis!).
void build_v_aux(Device& dev, const GtoDf& df_j, double omega, double* d_v_aux) {
  const int nr = df_j.naux_raw();
  const int ne = df_j.naux();
  if (omega >= 1e5) {
    parallel_for(dev, static_cast<i64>(ne) * ne, [=] __device__(i64 idx) {
      d_v_aux[idx] = ((idx % ne) == (idx / ne)) ? 1.0 : 0.0;
    });
    return;
  }
  const double* d_wt = df_j.fitting_w();
  LDFT_REQUIRE(d_wt != nullptr, "gto_dyson_rpa: df_j must be built before calling ri_v7_corr");

  std::vector<double> h_v2c(static_cast<std::size_t>(nr) * nr, 0.0);
  auxiliary_metric(dev, df_j.orbital_basis(), df_j.auxiliary_basis(), df_j.rys(), omega, h_v2c.data(), nullptr, 0.0);

  ArenaScope sc(dev.arena());
  double* d_v2c = dev.arena().alloc<double>(static_cast<i64>(nr) * nr);
  double* d_tmp = dev.arena().alloc<double>(static_cast<i64>(nr) * ne);
  dev.upload(d_v2c, h_v2c.data(), static_cast<std::size_t>(nr) * nr * sizeof(double));
  gemm_f64(dev, 'N', 'N', nr, ne, nr, 1.0, d_v2c, nr, d_wt, nr, 0.0, d_tmp, nr);
  gemm_f64(dev, 'T', 'N', ne, ne, nr, 1.0, d_wt, nr, d_tmp, nr, 0.0, d_v_aux, ne);
  parallel_for(dev, static_cast<i64>(ne) * ne, [=] __device__(i64 idx) {
    const int p = static_cast<int>(idx % ne);
    const int q = static_cast<int>(idx / ne);
    if (p < q) {
      const double avg = 0.5 * (d_v_aux[p + static_cast<i64>(q) * ne] + d_v_aux[q + static_cast<i64>(p) * ne]);
      d_v_aux[p + static_cast<i64>(q) * ne] = avg;
      d_v_aux[q + static_cast<i64>(p) * ne] = avg;
    }
  });
}

// Transform raw symmetric matrix A_raw (nr x nr) to orthonormal aux basis: A_aux = w_^T @ A_raw @ w_ (ne x ne).
void transform_raw_to_aux(Device& dev, const double* d_wt, int nr, int ne, const double* d_raw, double* d_aux) {
  ArenaScope sc(dev.arena());
  double* d_tmp = dev.arena().alloc<double>(static_cast<i64>(nr) * ne);
  gemm_f64(dev, 'N', 'N', nr, ne, nr, 1.0, d_raw, nr, d_wt, nr, 0.0, d_tmp, nr);
  gemm_f64(dev, 'T', 'N', ne, ne, nr, 1.0, d_wt, nr, d_tmp, nr, 0.0, d_aux, ne);
}

// Build symmetric nonlocal PGG auxiliary matrix on GPU for one spin channel:
//   algebraic_sub == true:  A_raw = sum_{g,h} w_g w_h chi(g) [scale * (1 - ww_W(g,h)) * v_LR(g,h)] chi(h)^T
//   algebraic_sub == false: A_raw = sum_{g,h} w_g w_h chi(g) [-scale * ww_W(g,h) * v_LR(g,h)] chi(h)^T
// Simultaneously accumulates local diagonal F_loc_raw (if d_floc_raw != nullptr and d_diag_loc != nullptr).
// Uses active-point compaction (skipping far-vacuum and zero-w_iso points in the O(N_grid^2) PGG loop),
// FP32-only cached w*chi (5x less VRAM than FP64), and blk=1024 TC GEMMs for 20x-50x speedup on large molecules.
void build_pgg_and_loc_raw(Device& dev, const GtoDf::DevBasis& aux, const int* d_aux_sph, bool aux_cart,
                           const double* d_pts, int npoints, const double* d_phi_o, int nocc_full,
                           const double* d_rho_s, const double* d_w_iso, const double* d_diag_loc, double omega_lo,
                           double scale, bool algebraic_sub, double* d_pgg_raw, double* d_floc_raw,
                           int ozaki_slices) {
  const int nr = aux.nsph;
  dev.zero(d_pgg_raw, static_cast<std::size_t>(nr) * nr * sizeof(double));
  if (d_floc_raw) dev.zero(d_floc_raw, static_cast<std::size_t>(nr) * nr * sizeof(double));

  const bool use_f32_grid = (ozaki_slices == -1);
  ArenaScope sc_top(dev.arena());

  // 1. Accumulate local F_loc_raw in one linear O(npoints * nr^2) pass (fast blk=2048).
  if (d_floc_raw && d_diag_loc) {
    ArenaScope sc_loc(dev.arena());
    const int blk_l = std::min(npoints, 2048);
    double* d_chi = dev.arena().alloc<double>(static_cast<i64>(blk_l) * nr);
    double* d_wchi = dev.arena().alloc<double>(static_cast<i64>(blk_l) * nr);
    float* d_chi_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk_l) * nr) : nullptr;
    float* d_wchi_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk_l) * nr) : nullptr;
    float* d_acc_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(nr) * nr) : nullptr;
    for (int g0 = 0; g0 < npoints; g0 += blk_l) {
      const int nb = std::min(blk_l, npoints - g0);
      eval_basis_val(dev, aux, d_aux_sph, aux_cart, d_pts + 4LL * g0, nb, d_chi);
      if (use_f32_grid) {
        parallel_for(dev, static_cast<i64>(nb) * nr, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          const double c = d_chi[idx];
          d_chi_f[idx] = static_cast<float>(c);
          d_wchi_f[idx] = static_cast<float>(d_pts[4LL * (g0 + g) + 3] * d_diag_loc[g0 + g] * c);
        });
        sgemm_tc_dispatch(dev, 'T', 'N', nr, nr, nb, 1.0f, d_chi_f, nb, d_wchi_f, nb, 0.0f, d_acc_f, nr);
        parallel_for(dev, static_cast<i64>(nr) * nr, [=] __device__(i64 idx) {
          d_floc_raw[idx] += static_cast<double>(d_acc_f[idx]);
        });
      } else {
        parallel_for(dev, static_cast<i64>(nb) * nr, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          d_wchi[idx] = d_pts[4LL * (g0 + g) + 3] * d_diag_loc[g0 + g] * d_chi[idx];
        });
        dgemm_dispatch(dev, 'T', 'N', nr, nr, nb, 1.0, d_chi, nb, d_wchi, nb, 1.0, d_floc_raw, nr, ozaki_slices);
      }
    }
  }

  // 2. Compact active PGG points:
  //    - For algebraic_sub == false (nocc >= 2): only points with rho > 1e-13 AND w_iso > 1e-5 contribute
  //      (since ww_W <= w_iso(i)*w_iso(j) <= 1e-10 otherwise). Typically drops 70-85% of points (10x-40x speedup!).
  //    - For algebraic_sub == true (nocc <= 1): keep all points (small 1e/2e systems).
  std::vector<int> h_act;
  int n_act = npoints;
  const double* pts_p = d_pts;
  const double* phi_p = d_phi_o;
  const double* rho_p = d_rho_s;
  const double* wiso_p = d_w_iso;
  if (!algebraic_sub) {
    std::vector<double> h_rho(npoints), h_wiso(npoints);
    dev.download(h_rho.data(), d_rho_s, static_cast<std::size_t>(npoints) * sizeof(double));
    dev.download(h_wiso.data(), d_w_iso, static_cast<std::size_t>(npoints) * sizeof(double));
    h_act.reserve(npoints);
    for (int g = 0; g < npoints; ++g) {
      if (h_rho[g] > 1e-13 && h_wiso[g] > 1e-5) h_act.push_back(g);
    }
    n_act = static_cast<int>(h_act.size());
    if (n_act == 0) return;
  }

  ArenaScope sc(dev.arena());
  if (!algebraic_sub && n_act < npoints) {
    int* d_act = dev.arena().alloc<int>(n_act);
    dev.upload(d_act, h_act.data(), static_cast<std::size_t>(n_act) * sizeof(int));
    double* d_pts_a = dev.arena().alloc<double>(4LL * n_act);
    double* d_rho_a = dev.arena().alloc<double>(n_act);
    double* d_wiso_a = dev.arena().alloc<double>(n_act);
    double* d_phi_a = (nocc_full > 0) ? dev.arena().alloc<double>(static_cast<i64>(n_act) * nocc_full) : nullptr;
    parallel_for(dev, n_act, [=] __device__(i64 i) {
      const int g = d_act[i];
      d_pts_a[4LL * i] = d_pts[4LL * g];
      d_pts_a[4LL * i + 1] = d_pts[4LL * g + 1];
      d_pts_a[4LL * i + 2] = d_pts[4LL * g + 2];
      d_pts_a[4LL * i + 3] = d_pts[4LL * g + 3];
      d_rho_a[i] = d_rho_s[g];
      d_wiso_a[i] = d_w_iso[g];
    });
    if (nocc_full > 0) {
      parallel_for(dev, static_cast<i64>(n_act) * nocc_full, [=] __device__(i64 idx) {
        const int i = static_cast<int>(idx % n_act);
        const int m = static_cast<int>(idx / n_act);
        d_phi_a[idx] = d_phi_o[d_act[i] + static_cast<i64>(m) * npoints];
      });
    }
    pts_p = d_pts_a;
    rho_p = d_rho_a;
    wiso_p = d_wiso_a;
    phi_p = d_phi_a;
  }

  // 3. Tiled O(n_act^2) PGG kernel + weighted-aux projection.
  const int blk = use_f32_grid ? 1024 : 512;
  const int ntiles = (n_act + blk - 1) / blk;

  // Cache ONLY weighted chi in FP32 (when use_f32_grid) or FP64 (when exact): 5x less VRAM than before!
  const std::size_t elem_b = use_f32_grid ? sizeof(float) : sizeof(double);
  const std::size_t wchi_bytes = static_cast<std::size_t>(n_act) * nr * elem_b;
  const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
  const bool cache_chi = (wchi_bytes * 2 < free_b) && (n_act <= 65536);

  float* d_wchi_all_f = (cache_chi && use_f32_grid) ? dev.arena().alloc<float>(static_cast<i64>(n_act) * nr) : nullptr;
  double* d_wchi_all_d = (cache_chi && !use_f32_grid) ? dev.arena().alloc<double>(static_cast<i64>(n_act) * nr) : nullptr;
  double* d_chi_tmp = dev.arena().alloc<double>(static_cast<i64>(blk) * nr);
  double* d_wchi_i_d = (!cache_chi && !use_f32_grid) ? dev.arena().alloc<double>(static_cast<i64>(blk) * nr) : nullptr;
  double* d_wchi_j_d = (!cache_chi && !use_f32_grid) ? dev.arena().alloc<double>(static_cast<i64>(blk) * nr) : nullptr;
  float* d_wchi_i_f = (!cache_chi && use_f32_grid) ? dev.arena().alloc<float>(static_cast<i64>(blk) * nr) : nullptr;
  float* d_wchi_j_f = (!cache_chi && use_f32_grid) ? dev.arena().alloc<float>(static_cast<i64>(blk) * nr) : nullptr;

  float* d_phi_f = (use_f32_grid && nocc_full > 0) ? dev.arena().alloc<float>(static_cast<i64>(n_act) * nocc_full) : nullptr;
  if (d_phi_f) {
    parallel_for(dev, static_cast<i64>(n_act) * nocc_full, [=] __device__(i64 idx) {
      d_phi_f[idx] = static_cast<float>(phi_p[idx]);
    });
  }

  float* d_gam_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk) * blk) : nullptr;
  double* d_gam_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(blk) * blk) : nullptr;
  float* d_ker_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk) * blk) : nullptr;
  double* d_ker_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(blk) * blk) : nullptr;
  float* d_tmp_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk) * nr) : nullptr;
  double* d_tmp_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(blk) * nr) : nullptr;
  float* d_acc_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(nr) * nr) : nullptr;
  int* d_any_active = dev.arena().alloc<int>(1);

  if (cache_chi) {
    for (int t = 0; t < ntiles; ++t) {
      const int g0 = t * blk;
      const int ni = std::min(blk, n_act - g0);
      eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * g0, ni, d_chi_tmp);
      if (use_f32_grid) {
        float* dst = d_wchi_all_f + static_cast<i64>(g0) * nr;
        parallel_for(dev, static_cast<i64>(ni) * nr, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % ni);
          dst[idx] = static_cast<float>(pts_p[4LL * (g0 + g) + 3] * d_chi_tmp[idx]);
        });
      } else {
        double* dst = d_wchi_all_d + static_cast<i64>(g0) * nr;
        parallel_for(dev, static_cast<i64>(ni) * nr, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % ni);
          dst[idx] = pts_p[4LL * (g0 + g) + 3] * d_chi_tmp[idx];
        });
      }
    }
  }

  for (int ti = 0; ti < ntiles; ++ti) {
    const int i0 = ti * blk;
    const int ni = std::min(blk, n_act - i0);
    if (!cache_chi) {
      eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * i0, ni, d_chi_tmp);
      if (use_f32_grid) {
        parallel_for(dev, static_cast<i64>(ni) * nr, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % ni);
          d_wchi_i_f[idx] = static_cast<float>(pts_p[4LL * (i0 + g) + 3] * d_chi_tmp[idx]);
        });
      } else {
        parallel_for(dev, static_cast<i64>(ni) * nr, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % ni);
          d_wchi_i_d[idx] = pts_p[4LL * (i0 + g) + 3] * d_chi_tmp[idx];
        });
      }
    }

    for (int tj = ti; tj < ntiles; ++tj) {
      const int j0 = tj * blk;
      const int nj = std::min(blk, n_act - j0);

      if (nocc_full > 0) {
        if (use_f32_grid) {
          sgemm_tc_dispatch(dev, 'N', 'T', ni, nj, nocc_full, 1.0f, d_phi_f + i0, n_act, d_phi_f + j0, n_act, 0.0f,
                            d_gam_f, ni);
        } else {
          gemm_f64(dev, 'N', 'T', ni, nj, nocc_full, 1.0, phi_p + i0, n_act, phi_p + j0, n_act, 0.0, d_gam_d, ni);
        }
      } else {
        if (use_f32_grid)
          dev.zero(d_gam_f, static_cast<std::size_t>(ni) * nj * sizeof(float));
        else
          dev.zero(d_gam_d, static_cast<std::size_t>(ni) * nj * sizeof(double));
      }

      if (!algebraic_sub) dev.zero(d_any_active, sizeof(int));

      const double tile_sym = (ti == tj) ? 0.5 : 1.0;
      const double eff_scale = scale * tile_sym;
      parallel_for(dev, static_cast<i64>(ni) * nj, [=] __device__(i64 idx) {
        const int li = static_cast<int>(idx % ni);
        const int lj = static_cast<int>(idx / ni);
        const int gi = i0 + li;
        const int gj = j0 + lj;
        const double ri = rho_p[gi];
        const double rj = rho_p[gj];
        double W = 0.0;
        if (ri > 1e-16 && rj > 1e-16) {
          const double gval = use_f32_grid ? static_cast<double>(d_gam_f[idx]) : d_gam_d[idx];
          const double ratio = (gval * gval) / (ri * rj);
          W = (ratio < 1.0) ? ((ratio > 0.0) ? ratio : 0.0) : 1.0;
        }
        const double ww_W = wiso_p[gi] * wiso_p[gj] * W;
        double coef = 0.0;
        if (algebraic_sub) {
          coef = eff_scale * (1.0 - ww_W);
        } else {
          if (ww_W > 1e-9) *d_any_active = 1;
          coef = -eff_scale * ww_W;
        }
        const double dx = pts_p[4LL * gi] - pts_p[4LL * gj];
        const double dy = pts_p[4LL * gi + 1] - pts_p[4LL * gj + 1];
        const double dz = pts_p[4LL * gi + 2] - pts_p[4LL * gj + 2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        double v_lr = 0.0;
        if (r < 1e-7) {
          const double or_ = omega_lo * r;
          v_lr = kTwoOverSqrtPi * omega_lo * (1.0 - (or_ * or_) / 3.0);
        } else {
          v_lr = erf(omega_lo * r) / r;
        }
        if (use_f32_grid)
          d_ker_f[idx] = static_cast<float>(coef * v_lr);
        else
          d_ker_d[idx] = coef * v_lr;
      });

      if (!algebraic_sub) {
        int active = 0;
        dev.download(&active, d_any_active, sizeof(int));
        if (!active) continue;
      }

      if (use_f32_grid) {
        const float* wci_use = cache_chi ? (d_wchi_all_f + static_cast<i64>(i0) * nr) : d_wchi_i_f;
        const float* wcj_use = nullptr;
        if (cache_chi) {
          wcj_use = d_wchi_all_f + static_cast<i64>(j0) * nr;
        } else if (tj == ti) {
          wcj_use = d_wchi_i_f;
        } else {
          eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * j0, nj, d_chi_tmp);
          parallel_for(dev, static_cast<i64>(nj) * nr, [=] __device__(i64 idx) {
            const int g = static_cast<int>(idx % nj);
            d_wchi_j_f[idx] = static_cast<float>(pts_p[4LL * (j0 + g) + 3] * d_chi_tmp[idx]);
          });
          wcj_use = d_wchi_j_f;
        }
        sgemm_tc_dispatch(dev, 'N', 'N', ni, nr, nj, 1.0f, d_ker_f, ni, wcj_use, nj, 0.0f, d_tmp_f, ni);
        sgemm_tc_dispatch(dev, 'T', 'N', nr, nr, ni, 1.0f, wci_use, ni, d_tmp_f, ni, 0.0f, d_acc_f, nr);
        parallel_for(dev, static_cast<i64>(nr) * nr, [=] __device__(i64 idx) {
          d_pgg_raw[idx] += static_cast<double>(d_acc_f[idx]);
        });
      } else {
        const double* wci_use = cache_chi ? (d_wchi_all_d + static_cast<i64>(i0) * nr) : d_wchi_i_d;
        const double* wcj_use = nullptr;
        if (cache_chi) {
          wcj_use = d_wchi_all_d + static_cast<i64>(j0) * nr;
        } else if (tj == ti) {
          wcj_use = d_wchi_i_d;
        } else {
          eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * j0, nj, d_chi_tmp);
          parallel_for(dev, static_cast<i64>(nj) * nr, [=] __device__(i64 idx) {
            const int g = static_cast<int>(idx % nj);
            d_wchi_j_d[idx] = pts_p[4LL * (j0 + g) + 3] * d_chi_tmp[idx];
          });
          wcj_use = d_wchi_j_d;
        }
        dgemm_dispatch(dev, 'N', 'N', ni, nr, nj, 1.0, d_ker_d, ni, wcj_use, nj, 0.0, d_tmp_d, ni, ozaki_slices);
        dgemm_dispatch(dev, 'T', 'N', nr, nr, ni, 1.0, wci_use, ni, d_tmp_d, ni, 1.0, d_pgg_raw, nr, ozaki_slices);
      }
    }
  }

  // Symmetrize pgg_raw <- pgg_raw + pgg_raw^T (diagonal tiles had factor 0.5, off-diagonal had 1.0).
  parallel_for(dev, static_cast<i64>(nr) * nr, [=] __device__(i64 idx) {
    const int p = static_cast<int>(idx % nr);
    const int q = static_cast<int>(idx / nr);
    if (p < q) {
      const double s = d_pgg_raw[p + static_cast<i64>(q) * nr] + d_pgg_raw[q + static_cast<i64>(p) * nr];
      d_pgg_raw[p + static_cast<i64>(q) * nr] = s;
      d_pgg_raw[q + static_cast<i64>(p) * nr] = s;
    } else if (p == q) {
      d_pgg_raw[p + static_cast<i64>(p) * nr] *= 2.0;
    }
  });
}

// Accumulate local-only symmetric auxiliary matrix F_loc_raw (nr x nr) = sum_g w_g diag_loc(g) chi(g) chi(g)^T.
void build_loc_only_raw(Device& dev, const GtoDf::DevBasis& aux, const int* d_aux_sph, bool aux_cart,
                        const double* d_pts, int npoints, const double* d_diag_loc, double* d_floc_raw,
                        int ozaki_slices) {
  const int nr = aux.nsph;
  dev.zero(d_floc_raw, static_cast<std::size_t>(nr) * nr * sizeof(double));
  const int blk = std::min(npoints, 2048);
  ArenaScope sc(dev.arena());
  double* d_chi = dev.arena().alloc<double>(static_cast<i64>(blk) * nr);
  double* d_wchi = dev.arena().alloc<double>(static_cast<i64>(blk) * nr);
  for (int g0 = 0; g0 < npoints; g0 += blk) {
    const int nb = std::min(blk, npoints - g0);
    eval_basis_val(dev, aux, d_aux_sph, aux_cart, d_pts + 4LL * g0, nb, d_chi);
    parallel_for(dev, static_cast<i64>(nb) * nr, [=] __device__(i64 idx) {
      const int g = static_cast<int>(idx % nb);
      d_wchi[idx] = d_pts[4LL * (g0 + g) + 3] * d_diag_loc[g0 + g] * d_chi[idx];
    });
    dgemm_dispatch(dev, 'T', 'N', nr, nr, nb, 1.0, d_chi, nb, d_wchi, nb, 1.0, d_floc_raw, nr, ozaki_slices);
  }
}

// Compute Pi0(iw) (ne x ne, FP64 col-major) = B @ diag(spin_fac * 2 * d / (d^2 + w^2)) @ B^T.
void form_pi0_omega(Device& dev, const double* d_b64, const float* d_b32, const double* d_eo, const double* d_ev,
                    int ne, int nocc, int nvirt, double omega, double spin_fac, double* d_pi0, int ozaki_slices) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const double w2 = omega * omega;
  ArenaScope sc(dev.arena());
  if (d_b32) {
    float* d_w32 = dev.arena().alloc<float>(static_cast<i64>(ne) * nov);
    float* d_p32 = dev.arena().alloc<float>(static_cast<i64>(ne) * ne);
    parallel_for(dev, static_cast<i64>(ne) * nov, [=] __device__(i64 idx) {
      const i64 col = idx / ne;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      const float fac = (d > 1e-14) ? static_cast<float>(sqrt(spin_fac * 2.0 * d / (d * d + w2))) : 0.0f;
      d_w32[idx] = d_b32[idx] * fac;
    });
    sgemm_tc_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0f, d_w32, ne, d_w32, ne, 0.0f, d_p32, ne);
    parallel_for(dev, static_cast<i64>(ne) * ne, [=] __device__(i64 idx) { d_pi0[idx] = static_cast<double>(d_p32[idx]); });
  } else {
    double* d_w64 = dev.arena().alloc<double>(static_cast<i64>(ne) * nov);
    parallel_for(dev, static_cast<i64>(ne) * nov, [=] __device__(i64 idx) {
      const i64 col = idx / ne;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      const double fac = (d > 1e-14) ? sqrt(spin_fac * 2.0 * d / (d * d + w2)) : 0.0;
      d_w64[idx] = d_b64[idx] * fac;
    });
    dgemm_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0, d_w64, ne, d_w64, ne, 0.0, d_pi0, ne,
                   ozaki_slices);
  }
}

// Compute symmetric square root P_half = U diag(sqrt(max(lam, 0))) U^T of batch of n x n symmetric matrices on device.
void batch_sym_sqrt(Device& dev, int n, int batch, double* d_mats, double* d_out) {
  const i64 nn = static_cast<i64>(n) * n;
  const bool use_host = host_lapack::available() && n <= 2048;
  ArenaScope sc(dev.arena());
  double* d_evals = dev.arena().alloc<double>(static_cast<i64>(batch) * n);
  double* d_tmp = dev.arena().alloc<double>(nn);
  if (use_host) {
    std::vector<double> h_a(static_cast<std::size_t>(batch) * nn);
    std::vector<double> h_w(static_cast<std::size_t>(batch) * n);
    dev.download(h_a.data(), d_mats, h_a.size() * sizeof(double));
    const int info = host_lapack::syevd_batch(n, batch, h_a.data(), nn, h_w.data(), n);
    LDFT_REQUIRE(info == 0, "gto_dyson_rpa: host_lapack::syevd_batch failed with info " << info);
    dev.upload(d_mats, h_a.data(), h_a.size() * sizeof(double));
    dev.upload(d_evals, h_w.data(), h_w.size() * sizeof(double));
  } else {
    for (int b = 0; b < batch; ++b) {
      dense_solver::syevd_real(dev, d_mats + b * nn, n, d_evals + static_cast<i64>(b) * n);
    }
  }
  for (int b = 0; b < batch; ++b) {
    const double* U = d_mats + b * nn;
    const double* w = d_evals + static_cast<i64>(b) * n;
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const int col = static_cast<int>(idx / n);
      const double lam = w[col];
      d_tmp[idx] = U[idx] * ((lam > 0.0) ? sqrt(lam) : 0.0);
    });
    gemm_f64(dev, 'N', 'T', n, n, n, 1.0, d_tmp, n, U, n, 0.0, d_out + b * nn, n);
  }
}

// Compute eigenpairs of batch of symmetric n x n matrices (overwrites d_mats with eigenvectors, writes d_evals).
void batch_sym_eigh(Device& dev, int n, int batch, double* d_mats, double* d_evals) {
  const i64 nn = static_cast<i64>(n) * n;
  if (host_lapack::available() && n <= 2048) {
    std::vector<double> h_a(static_cast<std::size_t>(batch) * nn);
    std::vector<double> h_w(static_cast<std::size_t>(batch) * n);
    dev.download(h_a.data(), d_mats, h_a.size() * sizeof(double));
    const int info = host_lapack::syevd_batch(n, batch, h_a.data(), nn, h_w.data(), n);
    LDFT_REQUIRE(info == 0, "gto_dyson_rpa: host_lapack::syevd_batch failed with info " << info);
    dev.upload(d_mats, h_a.data(), h_a.size() * sizeof(double));
    dev.upload(d_evals, h_w.data(), h_w.size() * sizeof(double));
  } else {
    for (int b = 0; b < batch; ++b) {
      dense_solver::syevd_real(dev, d_mats + b * nn, n, d_evals + static_cast<i64>(b) * n);
    }
  }
}

__global__ void LDFT_HIP_BOUNDS(256) trace_avbv_kernel(int n, const double* a, const double* b, double* out) {
  __shared__ double sm[256];
  const i64 nn = static_cast<i64>(n) * n;
  const i64 stride = static_cast<i64>(blockDim.x) * gridDim.x;
  double acc = 0.0;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < nn; idx += stride) {
    const int p = static_cast<int>(idx % n);
    const int q = static_cast<int>(idx / n);
    acc += a[p + static_cast<i64>(q) * n] * b[q + static_cast<i64>(p) * n];
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sm[0]);
}

// Compute Tr[(A V) (B V)] for symmetric n x n matrices A, B, V on GPU.
double trace_avbv(Device& dev, int n, const double* d_a, const double* d_b, const double* d_v,
                  double* d_av, double* d_bv, double* d_acc_scalar) {
  const i64 nn = static_cast<i64>(n) * n;
  gemm_f64(dev, 'N', 'N', n, n, n, 1.0, d_a, n, d_v, n, 0.0, d_av, n);
  const double* rhs = d_av;
  if (d_b != d_a) {
    gemm_f64(dev, 'N', 'N', n, n, n, 1.0, d_b, n, d_v, n, 0.0, d_bv, n);
    rhs = d_bv;
  }
  dev.zero(d_acc_scalar, sizeof(double));
  const int blocks = static_cast<int>(std::min<i64>((nn + 255) / 256, 512));
  trace_avbv_kernel<<<blocks, 256, 0, dev.stream()>>>(n, d_av, rhs, d_acc_scalar);
  LDFT_CUDA(gpuGetLastError());
  double out = 0.0;
  dev.download(&out, d_acc_scalar, sizeof(double));
  return out;
}

// Compute Laplace P_sigma(node) for real or cos/sin VarPro node from B^J (ne x nov).
void form_laplace_real(Device& dev, const double* d_b64, const float* d_b32, const double* d_eo, const double* d_ev,
                       int ne, int nocc, int nvirt, double tau, double* d_p, int ozaki_slices) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  ArenaScope sc(dev.arena());
  if (d_b32) {
    float* d_w32 = dev.arena().alloc<float>(static_cast<i64>(ne) * nov);
    float* d_p32 = dev.arena().alloc<float>(static_cast<i64>(ne) * ne);
    parallel_for(dev, static_cast<i64>(ne) * nov, [=] __device__(i64 idx) {
      const i64 col = idx / ne;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      const float fac = (d > 1e-14) ? static_cast<float>(exp(-0.5 * tau * d)) : 0.0f;
      d_w32[idx] = d_b32[idx] * fac;
    });
    sgemm_tc_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0f, d_w32, ne, d_w32, ne, 0.0f, d_p32, ne);
    parallel_for(dev, static_cast<i64>(ne) * ne, [=] __device__(i64 idx) { d_p[idx] = static_cast<double>(d_p32[idx]); });
  } else {
    double* d_w64 = dev.arena().alloc<double>(static_cast<i64>(ne) * nov);
    parallel_for(dev, static_cast<i64>(ne) * nov, [=] __device__(i64 idx) {
      const i64 col = idx / ne;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      const double fac = (d > 1e-14) ? exp(-0.5 * tau * d) : 0.0;
      d_w64[idx] = d_b64[idx] * fac;
    });
    dgemm_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0, d_w64, ne, d_w64, ne, 0.0, d_p, ne,
                   ozaki_slices);
  }
}

void form_laplace_cossin(Device& dev, const double* d_b64, const float* d_b32, const double* d_eo, const double* d_ev,
                         int ne, int nocc, int nvirt, double a_exp, double b_freq, double* d_c, double* d_s,
                         int ozaki_slices) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  ArenaScope sc(dev.arena());
  if (d_b32) {
    float* d_wc = dev.arena().alloc<float>(static_cast<i64>(ne) * nov);
    float* d_ws = dev.arena().alloc<float>(static_cast<i64>(ne) * nov);
    float* d_p32 = dev.arena().alloc<float>(static_cast<i64>(ne) * ne);
    parallel_for(dev, static_cast<i64>(ne) * nov, [=] __device__(i64 idx) {
      const i64 col = idx / ne;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      if (d > 1e-14) {
        const double e = exp(-a_exp * d);
        const float bval = d_b32[idx];
        d_wc[idx] = bval * static_cast<float>(e * cos(b_freq * d));
        d_ws[idx] = bval * static_cast<float>(e * sin(b_freq * d));
      } else {
        d_wc[idx] = 0.0f;
        d_ws[idx] = 0.0f;
      }
    });
    sgemm_tc_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0f, d_wc, ne, d_b32, ne, 0.0f, d_p32, ne);
    parallel_for(dev, static_cast<i64>(ne) * ne, [=] __device__(i64 idx) { d_c[idx] = static_cast<double>(d_p32[idx]); });
    sgemm_tc_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0f, d_ws, ne, d_b32, ne, 0.0f, d_p32, ne);
    parallel_for(dev, static_cast<i64>(ne) * ne, [=] __device__(i64 idx) { d_s[idx] = static_cast<double>(d_p32[idx]); });
  } else {
    double* d_wc = dev.arena().alloc<double>(static_cast<i64>(ne) * nov);
    double* d_ws = dev.arena().alloc<double>(static_cast<i64>(ne) * nov);
    parallel_for(dev, static_cast<i64>(ne) * nov, [=] __device__(i64 idx) {
      const i64 col = idx / ne;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      if (d > 1e-14) {
        const double e = exp(-a_exp * d);
        const double bval = d_b64[idx];
        d_wc[idx] = bval * (e * cos(b_freq * d));
        d_ws[idx] = bval * (e * sin(b_freq * d));
      } else {
        d_wc[idx] = 0.0;
        d_ws[idx] = 0.0;
      }
    });
    dgemm_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0, d_wc, ne, d_b64, ne, 0.0, d_c, ne, ozaki_slices);
    dgemm_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nov), 1.0, d_ws, ne, d_b64, ne, 0.0, d_s, ne, ozaki_slices);
  }
}

// Compute MR,OS-MP2 = OS(omega_hi; sigma2) - OS(omega_lo; sigma2) reusing B^J on GPU.
// For RKS pass d_ba == d_bb (set is_rks = true to avoid duplicate GEMMs).
void compute_mros_varpro(Device& dev, int ne, bool is_rks,
                         const double* d_ba64, const float* d_ba32, const double* d_eoa, const double* d_eva, int na,
                         int nva, const double* d_bb64, const float* d_bb32, const double* d_eob, const double* d_evb,
                         int nb, int nvb, const double* d_v_lo, const double* d_v_hi, double sigma2, int ozaki_slices,
                         double& ec_os_lo, double& ec_os_hi) {
  ec_os_lo = 0.0;
  ec_os_hi = 0.0;
  if (na <= 0 || nva <= 0 || nb <= 0 || nvb <= 0 || sigma2 <= 0.0) return;
  const double s = sqrt(sigma2 / 4.0);
  const i64 nn = static_cast<i64>(ne) * ne;
  ArenaScope sc(dev.arena());
  double* d_pa = dev.arena().alloc<double>(nn);
  double* d_pb = is_rks ? d_pa : dev.arena().alloc<double>(nn);
  double* d_sa = dev.arena().alloc<double>(nn);
  double* d_sb = is_rks ? d_sa : dev.arena().alloc<double>(nn);
  double* d_av = dev.arena().alloc<double>(nn);
  double* d_bv = dev.arena().alloc<double>(nn);
  double* d_acc = dev.arena().alloc<double>(1);

  for (int m = 0; m < kVarProReal; ++m) {
    const double tau = s * kVpRealT[m];
    const double w = s * kVpRealW[m];
    form_laplace_real(dev, d_ba64, d_ba32, d_eoa, d_eva, ne, na, nva, tau, d_pa, ozaki_slices);
    if (!is_rks) form_laplace_real(dev, d_bb64, d_bb32, d_eob, d_evb, ne, nb, nvb, tau, d_pb, ozaki_slices);
    ec_os_lo -= w * trace_avbv(dev, ne, d_pa, d_pb, d_v_lo, d_av, d_bv, d_acc);
    if (d_v_hi) ec_os_hi -= w * trace_avbv(dev, ne, d_pa, d_pb, d_v_hi, d_av, d_bv, d_acc);
  }
  for (int k = 0; k < kVarProCplx; ++k) {
    const double a = s * kVpCplxA[k];
    const double b = s * kVpCplxB[k];
    const double u = s * kVpCplxU[k];
    const double v = s * kVpCplxV[k];
    form_laplace_cossin(dev, d_ba64, d_ba32, d_eoa, d_eva, ne, na, nva, a, b, d_pa, d_sa, ozaki_slices);
    if (!is_rks) form_laplace_cossin(dev, d_bb64, d_bb32, d_eob, d_evb, ne, nb, nvb, a, b, d_pb, d_sb, ozaki_slices);

    auto eval_v = [&](const double* d_v) {
      const double tr_cc = trace_avbv(dev, ne, d_pa, d_pb, d_v, d_av, d_bv, d_acc);
      const double tr_ss = trace_avbv(dev, ne, d_sa, d_sb, d_v, d_av, d_bv, d_acc);
      const double tr_cs = trace_avbv(dev, ne, d_pa, d_sb, d_v, d_av, d_bv, d_acc);
      const double tr_sc = is_rks ? tr_cs : trace_avbv(dev, ne, d_sa, d_pb, d_v, d_av, d_bv, d_acc);
      return u * (tr_cc - tr_ss) + v * (tr_cs + tr_sc);
    };
    ec_os_lo -= eval_v(d_v_lo);
    if (d_v_hi) ec_os_hi -= eval_v(d_v_hi);
  }
}

LDFT_HD inline double dyson_f_scalar(double x, bool ralda_floor) {
  double p = x;
  if (ralda_floor) {
    // C^1-smooth Olsen-Thygesen rALDA floor with exact p(x<=0) == 0 (preserves 1e < 1e-16 Ha, 2e < 1e-12 Ha,
    // exact RKS == UKS identity, and zero derivative kink at x = 0 for analytic gradients).
    constexpr double kEps2 = 1e-18;
    p = (x > 0.0) ? ((x * x) / sqrt(x * x + kEps2)) : 0.0;
  } else if (x < 0.0) {
    p = -0.85 * tanh(-x / 0.85);
  }
  if (fabs(p) < 1e-5) return 0.5 * p - (1.0 / 3.0) * p * p + 0.25 * p * p * p;
  return 1.0 - log1p(p) / p;
}

__global__ void LDFT_HIP_BOUNDS(256) dyson_trace_kernel(int n, const double* u, const double* m0_u, const double* x,
                                                        bool ralda_floor, double* out) {
  __shared__ double sm[256];
  const i64 nn = static_cast<i64>(n) * n;
  const i64 stride = static_cast<i64>(blockDim.x) * gridDim.x;
  double acc = 0.0;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < nn; idx += stride) {
    const int k = static_cast<int>(idx / n);
    acc += dyson_f_scalar(x[k], ralda_floor) * u[idx] * m0_u[idx];
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sm[0]);
}

// Compute Tr[M0 * U diag(f(x)) U^T] for one n x n pair (M0, U, x) on device.
void dyson_trace_one(Device& dev, int n, const double* d_m0, const double* d_u, const double* d_x,
                     bool ralda_floor, double* d_tmp, double* d_acc, double& trace_out) {
  const i64 nn = static_cast<i64>(n) * n;
  gemm_f64(dev, 'N', 'N', n, n, n, 1.0, d_m0, n, d_u, n, 0.0, d_tmp, n);
  dev.zero(d_acc, sizeof(double));
  const int blocks = static_cast<int>(std::min<i64>((nn + 255) / 256, 512));
  dyson_trace_kernel<<<blocks, 256, 0, dev.stream()>>>(n, d_u, d_tmp, d_x, ralda_floor, d_acc);
  LDFT_CUDA(gpuGetLastError());
  dev.download(&trace_out, d_acc, sizeof(double));
}

}  // namespace

DysonV7Result ri_v7_corr(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eps_o_act, const double* eps_v, const double* points, int npoints,
                         double omega_lo, double omega_hi, double sigma2, const double* omegas, const double* weights,
                         int nomega, int ozaki_slices) {
  DysonV7Result res;
  const int nocc_act = nocc_full - ncore;
  if (nocc_act <= 0 || nvirt <= 0 || npoints <= 0 || nomega <= 0) return res;
  LDFT_REQUIRE(ncore >= 0 && ncore <= nocc_full, "gto_dyson_rpa: invalid ncore " << ncore);
  LDFT_REQUIRE(omega_lo > 0.0, "gto_dyson_rpa: omega_lo must be > 0");

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int nao = df_j.nao();
  const int nr = df_j.naux_raw();
  const int ne = df_j.naux();
  const i64 ne2 = static_cast<i64>(ne) * ne;
  const i64 nov = static_cast<i64>(nocc_act) * nvirt;
  const bool use_f32 = (ozaki_slices == -1);
  const bool do_mros = (omega_hi > omega_lo && sigma2 > 0.0);

  ArenaScope sc(dev.arena());

  // 1. Spatially sort points into compact 512-point tiles & upload.
  const auto t0_grid = Clock::now();
  std::vector<int> order(npoints);
  (void)grid_chunks(npoints, 1, 512, points, order.data());
  std::vector<double> sorted_pts(static_cast<std::size_t>(npoints) * 4);
  for (int g = 0; g < npoints; ++g) {
    const int src = order[g];
    sorted_pts[4LL * g + 0] = points[4LL * src + 0];
    sorted_pts[4LL * g + 1] = points[4LL * src + 1];
    sorted_pts[4LL * g + 2] = points[4LL * src + 2];
    sorted_pts[4LL * g + 3] = points[4LL * src + 3];
  }
  double* d_pts = dev.arena().alloc<double>(4LL * npoints);
  dev.upload(d_pts, sorted_pts.data(), sorted_pts.size() * sizeof(double));

  bool orb_cart = false, aux_cart = false;
  const std::vector<int> h_orb_sph = shell_sph_offsets(df_j.orbital_host(), orb_cart);
  const std::vector<int> h_aux_sph = shell_sph_offsets(df_j.auxiliary_host(), aux_cart);
  int* d_orb_sph = dev.arena().alloc<int>(static_cast<i64>(h_orb_sph.size()));
  int* d_aux_sph = dev.arena().alloc<int>(static_cast<i64>(h_aux_sph.size()));
  dev.upload(d_orb_sph, h_orb_sph.data(), h_orb_sph.size() * sizeof(int));
  dev.upload(d_aux_sph, h_aux_sph.data(), h_aux_sph.size() * sizeof(int));

  double* d_co_full = dev.arena().alloc<double>(static_cast<i64>(nao) * nocc_full);
  double* d_cv = dev.arena().alloc<double>(static_cast<i64>(nao) * nvirt);
  double* d_eo = dev.arena().alloc<double>(nocc_act);
  double* d_ev = dev.arena().alloc<double>(nvirt);
  dev.upload(d_co_full, co_full, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  dev.upload(d_cv, cv, static_cast<std::size_t>(nao) * nvirt * sizeof(double));
  dev.upload(d_eo, eps_o_act, static_cast<std::size_t>(nocc_act) * sizeof(double));
  dev.upload(d_ev, eps_v, static_cast<std::size_t>(nvirt) * sizeof(double));

  // Build exact analytical 2-center V_lr_aux(omega_lo) and optional V_hi_aux(omega_hi).
  double* d_v_lo = dev.arena().alloc<double>(ne2);
  build_v_aux(dev, df_j, omega_lo, d_v_lo);
  double* d_v_hi = nullptr;
  if (do_mros) {
    d_v_hi = dev.arena().alloc<double>(ne2);
    build_v_aux(dev, df_j, omega_hi, d_v_hi);
  }

  // Evaluate ground-state phi_o, rho_s, w_iso, diag_loc on GPU, then build R_raw + F_loc_raw.
  double* d_k_aux = dev.arena().alloc<double>(ne2);
  {
    ArenaScope sc_grid(dev.arena());
    double* d_phi_o = dev.arena().alloc<double>(static_cast<i64>(npoints) * nocc_full);
    double* d_rho_s = dev.arena().alloc<double>(npoints);
    double* d_w_iso = dev.arena().alloc<double>(npoints);
    double* d_diag_loc = dev.arena().alloc<double>(npoints);
    build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts, npoints, d_co_full, nocc_full, d_phi_o,
                    d_rho_s, d_w_iso);
    parallel_for(dev, npoints, [=] __device__(i64 g) {
      const double w = d_w_iso[g];
      d_diag_loc[g] = (1.0 - w * w) * fxc_lr_ueg_eval(2.0 * d_rho_s[g], omega_lo);
    });

    const bool algebraic_sub = (npoints <= 16384 || nocc_full <= 2);
    double* d_pgg_raw = dev.arena().alloc<double>(static_cast<i64>(nr) * nr);
    double* d_floc_raw = dev.arena().alloc<double>(static_cast<i64>(nr) * nr);
    build_pgg_and_loc_raw(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts, npoints, d_phi_o, nocc_full,
                          d_rho_s, d_w_iso, d_diag_loc, omega_lo, 0.5, algebraic_sub, d_pgg_raw, d_floc_raw,
                          ozaki_slices);
    parallel_for(dev, static_cast<i64>(nr) * nr, [=] __device__(i64 idx) { d_pgg_raw[idx] += d_floc_raw[idx]; });
    transform_raw_to_aux(dev, df_j.fitting_w(), nr, ne, d_pgg_raw, d_k_aux);
    const double v_coef = algebraic_sub ? 0.5 : 1.0;
    parallel_for(dev, ne2, [=] __device__(i64 idx) { d_k_aux[idx] += v_coef * d_v_lo[idx]; });
    parallel_for(dev, ne2, [=] __device__(i64 idx) {
      const int p = static_cast<int>(idx % ne);
      const int q = static_cast<int>(idx / ne);
      if (p < q) {
        const double avg = 0.5 * (d_k_aux[p + static_cast<i64>(q) * ne] + d_k_aux[q + static_cast<i64>(p) * ne]);
        d_k_aux[p + static_cast<i64>(q) * ne] = avg;
        d_k_aux[q + static_cast<i64>(p) * ne] = avg;
      }
    });
  }
  dev.sync();
  res.t_grid = elapsed_s(t0_grid);

  // 2. Build B^J_{P, ia} ONCE on device.
  const auto t0_bia = Clock::now();
  const double* d_co_act = d_co_full + static_cast<i64>(ncore) * nao;
  double* d_b64 = use_f32 ? nullptr : dev.arena().alloc<double>(static_cast<i64>(ne) * nov);
  float* d_b32 = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(ne) * nov) : nullptr;
  if (use_f32) {
    df_j.mo_ov_tensor_f32(d_co_act, nocc_act, d_cv, nvirt, d_b32);
  } else {
    df_j.mo_ov_tensor(d_co_act, nocc_act, d_cv, nvirt, d_b64);
  }
  dev.sync();
  res.t_bia = elapsed_s(t0_bia);

  // 3. Dyson LR-RPA + F_xc frequency loop (batched in chunks that fit VRAM + OpenMP syevd_batch).
  const auto t0_dys = Clock::now();
  {
    ArenaScope sc_dys(dev.arena());
    const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
    const std::size_t per_w = static_cast<std::size_t>(ne2) * 3 * sizeof(double);
    const int bmax = std::max(1, std::min(nomega, static_cast<int>((free_b / 2) / std::max<std::size_t>(per_w, 1))));
    double* d_pi0 = dev.arena().alloc<double>(static_cast<i64>(bmax) * ne2);
    double* d_phalf = dev.arena().alloc<double>(static_cast<i64>(bmax) * ne2);
    double* d_xbatch = dev.arena().alloc<double>(static_cast<i64>(bmax) * ne2);
    double* d_m0 = dev.arena().alloc<double>(ne2);
    double* d_tmp = dev.arena().alloc<double>(ne2);
    double* d_evals = dev.arena().alloc<double>(static_cast<i64>(bmax) * ne);
    double* d_mev = dev.arena().alloc<double>(ne);
    double* d_acc = dev.arena().alloc<double>(1);
    std::vector<double> h_ev(static_cast<std::size_t>(bmax) * ne);
    std::vector<double> h_mev(ne);
    double x_min_seen = 1e30;

    for (int m0 = 0; m0 < nomega; m0 += bmax) {
      const int bm = std::min(bmax, nomega - m0);
      for (int b = 0; b < bm; ++b) {
        form_pi0_omega(dev, d_b64, d_b32, d_eo, d_ev, ne, nocc_act, nvirt, omegas[m0 + b], 2.0, d_pi0 + b * ne2,
                       ozaki_slices);
      }
      batch_sym_sqrt(dev, ne, bm, d_pi0, d_phalf);
      for (int b = 0; b < bm; ++b) {
        const double* ph = d_phalf + b * ne2;
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, ph, ne, d_k_aux, ne, 0.0, d_tmp, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp, ne, ph, ne, 0.0, d_xbatch + b * ne2, ne);
      }
      batch_sym_eigh(dev, ne, bm, d_xbatch, d_evals);
      dev.download(h_ev.data(), d_evals, static_cast<std::size_t>(bm) * ne * sizeof(double));
      for (int b = 0; b < bm; ++b) {
        x_min_seen = std::min(x_min_seen, h_ev[static_cast<std::size_t>(b) * ne]);
        const double* ph = d_phalf + b * ne2;
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, ph, ne, d_v_lo, ne, 0.0, d_tmp, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp, ne, ph, ne, 0.0, d_m0, ne);
        double tr = 0.0;
        dyson_trace_one(dev, ne, d_m0, d_xbatch + b * ne2, d_evals + static_cast<i64>(b) * ne, true, d_tmp, d_acc, tr);
        res.ec_dyson -= (weights[m0 + b] / kTwoPi) * tr;

        // Free LR-dRPA sanity check from M0 eigenvalues (d_m0 overwritten by eigvals!)
        if (host_lapack::available() && ne <= 2048) {
          std::vector<double> h_m0(static_cast<std::size_t>(ne2));
          dev.download(h_m0.data(), d_m0, h_m0.size() * sizeof(double));
          host_lapack::syevd(ne, h_m0.data(), h_mev.data());
        } else {
          dense_solver::eigvals(dev, d_m0, ne, d_mev, true);
          dev.download(h_mev.data(), d_mev, static_cast<std::size_t>(ne) * sizeof(double));
        }
        double drpa_w = 0.0;
        for (double ev_m : h_mev) {
          if (ev_m > 0.0) drpa_w += log1p(ev_m) - ev_m;
        }
        res.ec_drpa += (weights[m0 + b] / kTwoPi) * drpa_w;
      }
    }
    res.x_min = (x_min_seen < 1e29) ? x_min_seen : 0.0;
  }
  dev.sync();
  res.t_dyson = elapsed_s(t0_dys);

  // 4. Fused O(N^4) VarPro Laplace sigma^2-MR,OS-MP2 reusing B^J!
  if (do_mros) {
    const auto t0_mr = Clock::now();
    compute_mros_varpro(dev, ne, true, d_b64, d_b32, d_eo, d_ev, nocc_act, nvirt, d_b64, d_b32, d_eo, d_ev, nocc_act,
                        nvirt, d_v_lo, d_v_hi, sigma2, ozaki_slices, res.ec_os_lo, res.ec_os_hi);
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    dev.sync();
    res.t_mros = elapsed_s(t0_mr);
  }
  return res;
}

DysonV7Result ri_v7_corr_uks(const GtoDf& df_j, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices) {
  DysonV7Result res;
  const int na_act = nocca_full - ncore_a;
  const int nb_act = noccb_full - ncore_b;
  if ((na_act <= 0 && nb_act <= 0) || npoints <= 0 || nomega <= 0) return res;
  LDFT_REQUIRE(ncore_a >= 0 && ncore_a <= nocca_full && ncore_b >= 0 && ncore_b <= noccb_full,
               "gto_dyson_rpa_uks: invalid ncore");
  LDFT_REQUIRE(omega_lo > 0.0, "gto_dyson_rpa_uks: omega_lo must be > 0");

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int nao = df_j.nao();
  const int nr = df_j.naux_raw();
  const int ne = df_j.naux();
  const i64 ne2 = static_cast<i64>(ne) * ne;
  const bool use_f32 = (ozaki_slices == -1);
  const bool has_a = (na_act > 0 && nvirta > 0);
  const bool has_b = (nb_act > 0 && nvirtb > 0);
  const bool do_mros = (has_a && has_b && omega_hi > omega_lo && sigma2 > 0.0);

  ArenaScope sc(dev.arena());

  // 1. Spatially sort points & upload.
  const auto t0_grid = Clock::now();
  std::vector<int> order(npoints);
  (void)grid_chunks(npoints, 1, 512, points, order.data());
  std::vector<double> sorted_pts(static_cast<std::size_t>(npoints) * 4);
  for (int g = 0; g < npoints; ++g) {
    const int src = order[g];
    for (int k = 0; k < 4; ++k) sorted_pts[4LL * g + k] = points[4LL * src + k];
  }
  double* d_pts = dev.arena().alloc<double>(4LL * npoints);
  dev.upload(d_pts, sorted_pts.data(), sorted_pts.size() * sizeof(double));

  bool orb_cart = false, aux_cart = false;
  const std::vector<int> h_orb_sph = shell_sph_offsets(df_j.orbital_host(), orb_cart);
  const std::vector<int> h_aux_sph = shell_sph_offsets(df_j.auxiliary_host(), aux_cart);
  int* d_orb_sph = dev.arena().alloc<int>(static_cast<i64>(h_orb_sph.size()));
  int* d_aux_sph = dev.arena().alloc<int>(static_cast<i64>(h_aux_sph.size()));
  dev.upload(d_orb_sph, h_orb_sph.data(), h_orb_sph.size() * sizeof(int));
  dev.upload(d_aux_sph, h_aux_sph.data(), h_aux_sph.size() * sizeof(int));

  double* d_coa = nocca_full > 0 ? dev.arena().alloc<double>(static_cast<i64>(nao) * nocca_full) : nullptr;
  double* d_cva = has_a ? dev.arena().alloc<double>(static_cast<i64>(nao) * nvirta) : nullptr;
  double* d_eoa = has_a ? dev.arena().alloc<double>(na_act) : nullptr;
  double* d_eva = has_a ? dev.arena().alloc<double>(nvirta) : nullptr;
  if (d_coa) dev.upload(d_coa, co_a_full, static_cast<std::size_t>(nao) * nocca_full * sizeof(double));
  if (has_a) {
    dev.upload(d_cva, cv_a, static_cast<std::size_t>(nao) * nvirta * sizeof(double));
    dev.upload(d_eoa, eps_oa_act, static_cast<std::size_t>(na_act) * sizeof(double));
    dev.upload(d_eva, eps_va, static_cast<std::size_t>(nvirta) * sizeof(double));
  }

  double* d_cob = noccb_full > 0 ? dev.arena().alloc<double>(static_cast<i64>(nao) * noccb_full) : nullptr;
  double* d_cvb = has_b ? dev.arena().alloc<double>(static_cast<i64>(nao) * nvirtb) : nullptr;
  double* d_eob = has_b ? dev.arena().alloc<double>(nb_act) : nullptr;
  double* d_evb = has_b ? dev.arena().alloc<double>(nvirtb) : nullptr;
  if (d_cob) dev.upload(d_cob, co_b_full, static_cast<std::size_t>(nao) * noccb_full * sizeof(double));
  if (has_b) {
    dev.upload(d_cvb, cv_b, static_cast<std::size_t>(nao) * nvirtb * sizeof(double));
    dev.upload(d_eob, eps_ob_act, static_cast<std::size_t>(nb_act) * sizeof(double));
    dev.upload(d_evb, eps_vb, static_cast<std::size_t>(nvirtb) * sizeof(double));
  }

  double* d_v_lo = dev.arena().alloc<double>(ne2);
  build_v_aux(dev, df_j, omega_lo, d_v_lo);
  double* d_v_hi = nullptr;
  if (do_mros) {
    d_v_hi = dev.arena().alloc<double>(ne2);
    build_v_aux(dev, df_j, omega_hi, d_v_hi);
  }

  double* d_kaa = has_a ? dev.arena().alloc<double>(ne2) : nullptr;
  double* d_kbb = has_b ? dev.arena().alloc<double>(ne2) : nullptr;
  double* d_kab = (has_a && has_b) ? dev.arena().alloc<double>(ne2) : nullptr;
  {
    ArenaScope sc_grid(dev.arena());
    double* d_phia = nocca_full > 0 ? dev.arena().alloc<double>(static_cast<i64>(npoints) * nocca_full) : nullptr;
    double* d_phib = noccb_full > 0 ? dev.arena().alloc<double>(static_cast<i64>(npoints) * noccb_full) : nullptr;
    double* d_ra = dev.arena().alloc<double>(npoints);
    double* d_rb = dev.arena().alloc<double>(npoints);
    double* d_wa = dev.arena().alloc<double>(npoints);
    double* d_wb = dev.arena().alloc<double>(npoints);
    double* d_diag = dev.arena().alloc<double>(npoints);
    build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts, npoints, d_coa, nocca_full, d_phia, d_ra,
                    d_wa);
    build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts, npoints, d_cob, noccb_full, d_phib, d_rb,
                    d_wb);

    double* d_pgg_raw = dev.arena().alloc<double>(static_cast<i64>(nr) * nr);
    double* d_floc_raw = dev.arena().alloc<double>(static_cast<i64>(nr) * nr);

    if (has_a) {
      const bool alg_a = (npoints <= 16384 || nocca_full <= 1);
      parallel_for(dev, npoints, [=] __device__(i64 g) {
        const double w = d_wa[g];
        d_diag[g] = (1.0 - w * w) * fxc_lr_ueg_eval(d_ra[g] + d_rb[g], omega_lo);
      });
      build_pgg_and_loc_raw(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts, npoints, d_phia, nocca_full, d_ra,
                            d_wa, d_diag, omega_lo, 1.0, alg_a, d_pgg_raw, d_floc_raw, ozaki_slices);
      parallel_for(dev, static_cast<i64>(nr) * nr, [=] __device__(i64 idx) { d_pgg_raw[idx] += d_floc_raw[idx]; });
      transform_raw_to_aux(dev, df_j.fitting_w(), nr, ne, d_pgg_raw, d_kaa);
      if (!alg_a) parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kaa[idx] += d_v_lo[idx]; });
    }
    if (has_b) {
      const bool alg_b = (npoints <= 16384 || noccb_full <= 1);
      parallel_for(dev, npoints, [=] __device__(i64 g) {
        const double w = d_wb[g];
        d_diag[g] = (1.0 - w * w) * fxc_lr_ueg_eval(d_ra[g] + d_rb[g], omega_lo);
      });
      build_pgg_and_loc_raw(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts, npoints, d_phib, noccb_full, d_rb,
                            d_wb, d_diag, omega_lo, 1.0, alg_b, d_pgg_raw, d_floc_raw, ozaki_slices);
      parallel_for(dev, static_cast<i64>(nr) * nr, [=] __device__(i64 idx) { d_pgg_raw[idx] += d_floc_raw[idx]; });
      transform_raw_to_aux(dev, df_j.fitting_w(), nr, ne, d_pgg_raw, d_kbb);
      if (!alg_b) parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kbb[idx] += d_v_lo[idx]; });
    }
    if (has_a && has_b) {
      parallel_for(dev, npoints, [=] __device__(i64 g) {
        d_diag[g] = (1.0 - d_wa[g] * d_wb[g]) * fxc_lr_ueg_eval(d_ra[g] + d_rb[g], omega_lo);
      });
      build_loc_only_raw(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts, npoints, d_diag, d_floc_raw,
                         ozaki_slices);
      transform_raw_to_aux(dev, df_j.fitting_w(), nr, ne, d_floc_raw, d_kab);
      parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kab[idx] += d_v_lo[idx]; });
    }
  }
  dev.sync();
  res.t_grid = elapsed_s(t0_grid);

  // 2. Build B^J for active alpha and/or beta channels.
  const auto t0_bia = Clock::now();
  const i64 nova = has_a ? (static_cast<i64>(na_act) * nvirta) : 0;
  const i64 novb = has_b ? (static_cast<i64>(nb_act) * nvirtb) : 0;
  double* d_ba64 = (has_a && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(ne) * nova) : nullptr;
  float* d_ba32 = (has_a && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(ne) * nova) : nullptr;
  double* d_bb64 = (has_b && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(ne) * novb) : nullptr;
  float* d_bb32 = (has_b && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(ne) * novb) : nullptr;
  if (has_a) {
    const double* coa_act = d_coa + static_cast<i64>(ncore_a) * nao;
    if (use_f32) df_j.mo_ov_tensor_f32(coa_act, na_act, d_cva, nvirta, d_ba32);
    else df_j.mo_ov_tensor(coa_act, na_act, d_cva, nvirta, d_ba64);
  }
  if (has_b) {
    const double* cob_act = d_cob + static_cast<i64>(ncore_b) * nao;
    if (use_f32) df_j.mo_ov_tensor_f32(cob_act, nb_act, d_cvb, nvirtb, d_bb32);
    else df_j.mo_ov_tensor(cob_act, nb_act, d_cvb, nvirtb, d_bb64);
  }
  dev.sync();
  res.t_bia = elapsed_s(t0_bia);

  // 3. Spin-resolved Dyson frequency loop (size ne if 1 active spin, 2*ne if both active spins!).
  const auto t0_dys = Clock::now();
  {
    ArenaScope sc_dys(dev.arena());
    const int ntot = (has_a && has_b) ? (2 * ne) : ne;
    const i64 nt2 = static_cast<i64>(ntot) * ntot;
    double* d_pia = has_a ? dev.arena().alloc<double>(ne2) : nullptr;
    double* d_pib = has_b ? dev.arena().alloc<double>(ne2) : nullptr;
    double* d_pha = has_a ? dev.arena().alloc<double>(ne2) : nullptr;
    double* d_phb = has_b ? dev.arena().alloc<double>(ne2) : nullptr;
    double* d_x = dev.arena().alloc<double>(nt2);
    double* d_m0 = dev.arena().alloc<double>(nt2);
    double* d_tmp_e = dev.arena().alloc<double>(ne2);
    double* d_blk = dev.arena().alloc<double>(ne2);
    double* d_tmp_t = dev.arena().alloc<double>(nt2);
    double* d_ev_x = dev.arena().alloc<double>(ntot);
    double* d_ev_m = dev.arena().alloc<double>(ntot);
    double* d_acc = dev.arena().alloc<double>(1);
    std::vector<double> h_evx(ntot), h_evm(ntot);
    double x_min_seen = 1e30;

    auto place_block = [&](double* dst, int r0, int c0, const double* src, bool transpose) {
      parallel_for(dev, ne2, [=] __device__(i64 idx) {
        const int r = static_cast<int>(idx % ne);
        const int c = static_cast<int>(idx / ne);
        const double val = transpose ? src[c + static_cast<i64>(r) * ne] : src[idx];
        dst[(r0 + r) + static_cast<i64>(c0 + c) * ntot] = val;
      });
    };

    for (int m = 0; m < nomega; ++m) {
      if (has_a) {
        form_pi0_omega(dev, d_ba64, d_ba32, d_eoa, d_eva, ne, na_act, nvirta, omegas[m], 1.0, d_pia, ozaki_slices);
        batch_sym_sqrt(dev, ne, 1, d_pia, d_pha);
      }
      if (has_b) {
        form_pi0_omega(dev, d_bb64, d_bb32, d_eob, d_evb, ne, nb_act, nvirtb, omegas[m], 1.0, d_pib, ozaki_slices);
        batch_sym_sqrt(dev, ne, 1, d_pib, d_phb);
      }

      if (has_a && has_b) {
        // Assemble 2*ne x 2*ne X and M0 blocks
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_pha, ne, d_kaa, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, d_pha, ne, 0.0, d_blk, ne);
        place_block(d_x, 0, 0, d_blk, false);

        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_phb, ne, d_kbb, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, d_phb, ne, 0.0, d_blk, ne);
        place_block(d_x, ne, ne, d_blk, false);

        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_pha, ne, d_kab, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, d_phb, ne, 0.0, d_blk, ne);
        place_block(d_x, 0, ne, d_blk, false);
        place_block(d_x, ne, 0, d_blk, true);

        // M0 blocks
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_pha, ne, d_v_lo, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, d_pha, ne, 0.0, d_blk, ne);
        place_block(d_m0, 0, 0, d_blk, false);

        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_phb, ne, d_v_lo, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, d_phb, ne, 0.0, d_blk, ne);
        place_block(d_m0, ne, ne, d_blk, false);

        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_pha, ne, d_v_lo, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, d_phb, ne, 0.0, d_blk, ne);
        place_block(d_m0, 0, ne, d_blk, false);
        place_block(d_m0, ne, 0, d_blk, true);
      } else {
        const double* ph = has_a ? d_pha : d_phb;
        const double* kk = has_a ? d_kaa : d_kbb;
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, ph, ne, kk, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, ph, ne, 0.0, d_x, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, ph, ne, d_v_lo, ne, 0.0, d_tmp_e, ne);
        gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_tmp_e, ne, ph, ne, 0.0, d_m0, ne);
      }

      // Symmetrize d_x before eigh
      parallel_for(dev, nt2, [=] __device__(i64 idx) {
        const int p = static_cast<int>(idx % ntot);
        const int q = static_cast<int>(idx / ntot);
        if (p < q) {
          const double avg = 0.5 * (d_x[p + static_cast<i64>(q) * ntot] + d_x[q + static_cast<i64>(p) * ntot]);
          d_x[p + static_cast<i64>(q) * ntot] = avg;
          d_x[q + static_cast<i64>(p) * ntot] = avg;
        }
      });

      batch_sym_eigh(dev, ntot, 1, d_x, d_ev_x);
      dev.download(h_evx.data(), d_ev_x, static_cast<std::size_t>(ntot) * sizeof(double));
      x_min_seen = std::min(x_min_seen, h_evx[0]);

      double tr = 0.0;
      dyson_trace_one(dev, ntot, d_m0, d_x, d_ev_x, true, d_tmp_t, d_acc, tr);
      res.ec_dyson -= (weights[m] / kTwoPi) * tr;

      if (host_lapack::available() && ntot <= 2048) {
        std::vector<double> h_m0(static_cast<std::size_t>(nt2));
        dev.download(h_m0.data(), d_m0, h_m0.size() * sizeof(double));
        host_lapack::syevd(ntot, h_m0.data(), h_evm.data());
      } else {
        dense_solver::eigvals(dev, d_m0, ntot, d_ev_m, true);
        dev.download(h_evm.data(), d_ev_m, static_cast<std::size_t>(ntot) * sizeof(double));
      }
      double drpa_w = 0.0;
      for (double ev_m : h_evm) {
        if (ev_m > 0.0) drpa_w += log1p(ev_m) - ev_m;
      }
      res.ec_drpa += (weights[m] / kTwoPi) * drpa_w;
    }
    res.x_min = (x_min_seen < 1e29) ? x_min_seen : 0.0;
  }
  dev.sync();
  res.t_dyson = elapsed_s(t0_dys);

  // 4. Fused UKS VarPro Laplace sigma^2-MR,OS-MP2 (identically 0 if either spin has 0 electrons!).
  if (do_mros) {
    const auto t0_mr = Clock::now();
    compute_mros_varpro(dev, ne, false, d_ba64, d_ba32, d_eoa, d_eva, na_act, nvirta, d_bb64, d_bb32, d_eob, d_evb,
                        nb_act, nvirtb, d_v_lo, d_v_hi, sigma2, ozaki_slices, res.ec_os_lo, res.ec_os_hi);
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    dev.sync();
    res.t_mros = elapsed_s(t0_mr);
  }
  return res;
}

}  // namespace ldft::gto
