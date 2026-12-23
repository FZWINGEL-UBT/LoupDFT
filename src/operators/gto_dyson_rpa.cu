// Layer 3 (operators): TenXC v7 GPU O(N^3)/O(N^4) Analytic-Nlam=0 Dyson LR-RPA + F_xc
// and VarPro Laplace sigma^2-regularized MR,OS-MP2 correlation engine (gto_dyson_rpa.hpp).
//
// References:
// - Analytic-Nlam=0 Dyson formula: E_c^{Dyson} = -(1/2pi) int dw Tr[M_0(iw) * (I - ln(I + X(iw)) X(iw)^{-1})].
// - Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel).
// - Olsen & Thygesen, Phys. Rev. B 86, 081103(R) (2012) (rALDA pole-free kernel floor).
// - Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021) (sigma^2-MP2).
// - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012) (LS-THC).
// - Kaltak & Kresse, Phys. Rev. B 101, 205145 (2020) (minimax space-time quadrature).
// - Dunlap, Connolly & Sabin, J. Chem. Phys. 71, 3396 (1979) (Coulomb-metric RI projection).
#include "operators/gto_dyson_rpa.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/host_lapack.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/quadrature_tables.hpp"
#include "operators/gto_arena_guard.hpp"
#include "operators/gto_grid.hpp"
#include "operators/xc_sr_v7.hpp"

namespace ldft::gto {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kTwoOverSqrtPi = 1.1283791670955125739;
constexpr int kRedBlocks = 256;
constexpr int kRedThreads = 256;
constexpr std::size_t kNovScratchCapBytes = 64ULL << 20;  // <= 64 MiB nov scratch cap

using Clock = std::chrono::steady_clock;
double elapsed_s(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::size_t host_mem_avail_bytes() {
  std::ifstream f("/proc/meminfo");
  std::string key;
  std::size_t kb = 0;
  std::string unit;
  while (f >> key >> kb >> unit) {
    if (key == "MemAvailable:") return kb * 1024ULL;
  }
  return 16ULL << 30;
}

// -1 = auto, 0 = force in-core RI, 1 = force tiled/panelled RI
int ri_tiled_env_override() {
  const char* e = std::getenv("LOUPDFT_V7_RI_TILED");
  if (!e || !*e) return -1;
  if (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 || std::strcmp(e, "on") == 0) return 1;
  if (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 || std::strcmp(e, "off") == 0) return 0;
  return -1;
}

int thc_force_batch_max() {
  const char* e = std::getenv("LOUPDFT_THC_FORCE_BATCH_MAX");
  if (!e || !*e) return 0;
  const int v = std::atoi(e);
  return (v > 0) ? v : 0;
}

struct PggStats {
  int method = 0;      // 0=none/algebraic, 1=Tile-LR Path A, 2=Cached Path B, 3=Slab Path B
  int n_act = 0;
  int r_used = 0;
  int r_cap = 0;
  double t_eval = 0.0;
};

struct DysonSubTimers {
  double t_pi0_factor = 0.0;
  double t_x_build = 0.0;
  double t_syevd = 0.0;
  double t_trace = 0.0;
  double t_drpa = 0.0;
};

// ============================================================================
// BLAS / Tensor-Core / Ozaki-I dispatchers & device matrix helpers
// ============================================================================

void dgemm_dispatch(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                    const double* b, int ldb, double beta, double* c, int ldc, int ozaki_slices) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (ozaki_slices >= 2 && ozaki_slices <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<i64>(m) * n * k >= (1LL << 24)) {
    if (dgemm_ozaki(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, ozaki_slices)) return;
  }
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void sgemm_tc_dispatch(Device& dev, char ta, char tb, int m, int n, int k, float alpha, const float* a, int lda,
                       const float* b, int ldb, float beta, float* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  gemm_batched_tc(dev, default_corr_tc_mode(dev), ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

template <class T>
void gemm_t(Device& dev, char ta, char tb, int m, int n, int k, T alpha, const T* a, int lda, const T* b, int ldb,
            T beta, T* c, int ldc, int ozaki_slices) {
  if constexpr (std::is_same_v<T, float>) {
    sgemm_tc_dispatch(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  } else {
    dgemm_dispatch(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, ozaki_slices);
  }
}

void symmetrize_inplace(Device& dev, int n, double* mat) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    if (p < q) {
      const i64 i1 = p + q * n64;
      const i64 i2 = q + p * n64;
      const double avg = 0.5 * (mat[i1] + mat[i2]);
      mat[i1] = avg;
      mat[i2] = avg;
    }
  });
}

void symmetrize_batch_inplace(Device& dev, int n, int batch, double* mats) {
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 gid) {
    const i64 b = gid / nn;
    const i64 idx = gid - b * nn;
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    if (p < q) {
      double* m = mats + b * nn;
      const i64 i1 = p + q * n64;
      const i64 i2 = q + p * n64;
      const double avg = 0.5 * (m[i1] + m[i2]);
      m[i1] = avg;
      m[i2] = avg;
    }
  });
}

double sum_device_acc(Device& dev, const double* d_acc, int nblocks = kRedBlocks) {
  std::array<double, kRedBlocks> h_acc{};
  dev.download(h_acc.data(), d_acc, static_cast<std::size_t>(nblocks) * sizeof(double));
  double total = 0.0;
  for (int b = 0; b < nblocks; ++b) total += h_acc[b];
  return total;
}

// ============================================================================
// Basis evaluation & ground-state spin-density grid builders
// ============================================================================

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
// If scale_by_w is true, fuses multiplication by quadrature weight pts[4*g + 3] directly into the radial factor.
void eval_basis_val(Device& dev, const GtoDf::DevBasis& b, const int* d_sph_off, bool cartesian, const double* pts,
                    int ng, double* out, bool scale_by_w = false) {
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
    R *= scale_by_w ? (S.fac * pts[4LL * g + 3]) : S.fac;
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
    if (R == 0.0 && D == 0.0) {
      for (int j = 0; j < nsp; ++j) {
        double* o = out + static_cast<i64>(s0 + j) * ld + g;
        o[0] = 0.0;
        o[ng] = 0.0;
        o[2LL * ng] = 0.0;
        o[3LL * ng] = 0.0;
      }
      return;
    }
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

// Evaluate phi_o (npoints x nocc_full, col-major on GPU OR row-major FP32 in host RAM when h_phi_row_f != nullptr),
// rho_s (npoints), w_iso (npoints), and optional sigma_s (npoints) for one spin channel.
void build_spin_grid(Device& dev, const GtoDf::DevBasis& orb, const int* d_orb_sph, bool orb_cart,
                     const double* d_pts, int npoints, const double* d_co_full, int nocc_full,
                     double* d_phi_o, double* d_rho_s, double* d_w_iso, double* d_sig_s = nullptr,
                     int ozaki_slices = 0, float* h_phi_row_f = nullptr) {
  if (nocc_full <= 0) {
    dev.zero(d_rho_s, static_cast<std::size_t>(npoints) * sizeof(double));
    if (d_sig_s) dev.zero(d_sig_s, static_cast<std::size_t>(npoints) * sizeof(double));
    parallel_for(dev, npoints, [=] __device__(i64 g) { d_w_iso[g] = 1.0; });
    return;
  }
  const int nao = orb.nsph;
  const int blk = std::min(npoints, 2048);
  const int grid_oz = (ozaki_slices == -1) ? 6 : ozaki_slices;
  ArenaScope sc(dev.arena());
  double* ao_blk = dev.arena().alloc<double>(4LL * blk * nao);
  double* mo_blk = dev.arena().alloc<double>(4LL * blk * nocc_full);
  float* phi_row_blk = h_phi_row_f ? dev.arena().alloc<float>(static_cast<i64>(blk) * nocc_full) : nullptr;
  for (int g0 = 0; g0 < npoints; g0 += blk) {
    const int nb = std::min(blk, npoints - g0);
    eval_basis_val_grad(dev, orb, d_orb_sph, orb_cart, d_pts + 4LL * g0, nb, ao_blk);
    dgemm_dispatch(dev, 'N', 'N', 4 * nb, nocc_full, nao, 1.0, ao_blk, 4 * nb, d_co_full, nao, 0.0, mo_blk, 4 * nb,
                   grid_oz);
    parallel_for(dev, nb, [=] __device__(i64 loc) {
      const i64 g = g0 + loc;
      double rho = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, tau = 0.0;
      const i64 ld = 4LL * nb;
      for (int i = 0; i < nocc_full; ++i) {
        const double* col = mo_blk + static_cast<i64>(i) * ld + loc;
        const double p0 = col[0], px = col[nb], py = col[2LL * nb], pz = col[3LL * nb];
        if (d_phi_o) d_phi_o[g + static_cast<i64>(i) * npoints] = p0;
        if (phi_row_blk) phi_row_blk[loc * nocc_full + i] = static_cast<float>(p0);
        rho += p0 * p0;
        gx += 2.0 * p0 * px;
        gy += 2.0 * p0 * py;
        gz += 2.0 * p0 * pz;
        tau += 0.5 * (px * px + py * py + pz * pz);
      }
      const double sig = gx * gx + gy * gy + gz * gz;
      d_rho_s[g] = rho;
      if (d_sig_s) d_sig_s[g] = sig;
      d_w_iso[g] = w_iso_beta_eval(rho, sig, tau);
    });
    if (h_phi_row_f) {
      dev.download(h_phi_row_f + static_cast<std::size_t>(g0) * nocc_full, phi_row_blk,
                   static_cast<std::size_t>(nb) * static_cast<std::size_t>(nocc_full) * sizeof(float));
    }
  }
}

// Compute V_aux(omega) = W^T V_2c(omega) W (naux_eff x naux_eff, symmetric, col-major on device).
// If omega >= 1e5, sets V_aux = I (exact full-range 1/r Coulomb in orthonormal J-metric basis!).
void build_v_aux(Device& dev, const GtoDf& df_j, double omega, double* d_v_aux, int ozaki_slices = 0) {
  const int nr = df_j.naux_raw();
  const int ne = df_j.naux();
  if (omega >= 1e5) {
    parallel_for(dev, static_cast<i64>(ne) * ne, [=] __device__(i64 idx) {
      d_v_aux[idx] = ((idx % ne) == (idx / ne)) ? 1.0 : 0.0;
    });
    return;
  }
  const double* d_wt = df_j.fitting_w();
  LDFT_REQUIRE(d_wt != nullptr, "gto_dyson_rpa: df_j must be built before calling v7 correlation");

  std::vector<double> h_v2c(static_cast<std::size_t>(nr) * nr, 0.0);
  auxiliary_metric(dev, df_j.orbital_basis(), df_j.auxiliary_basis(), df_j.rys(), omega, h_v2c.data(), nullptr, 0.0);

  ArenaScope sc(dev.arena());
  double* d_v2c = dev.arena().alloc<double>(static_cast<i64>(nr) * nr);
  double* d_tmp = dev.arena().alloc<double>(static_cast<i64>(nr) * ne);
  dev.upload(d_v2c, h_v2c.data(), static_cast<std::size_t>(nr) * nr * sizeof(double));
  const int v_oz = (ozaki_slices == -1) ? 7 : ozaki_slices;
  dgemm_dispatch(dev, 'N', 'N', nr, ne, nr, 1.0, d_v2c, nr, d_wt, nr, 0.0, d_tmp, nr, v_oz);
  dgemm_dispatch(dev, 'T', 'N', ne, ne, nr, 1.0, d_wt, nr, d_tmp, nr, 0.0, d_v_aux, ne, v_oz);
  symmetrize_inplace(dev, ne, d_v_aux);
}

// ============================================================================
// Optimization 1: Hoisted-W + Orthonormal-Projected + Zero-Sync Screened PGG
// ============================================================================

// Compute row-wise Euclidean norms out[g] = sqrt(sum_p A[g + p * n]^2) for col-major A (n x m).
template <class T>
void compute_row_norms(Device& dev, int n, int m, const T* d_a, double* d_norm) {
  parallel_for(dev, n, [=] __device__(i64 g) {
    double s = 0.0;
    for (int p = 0; p < m; ++p) {
      const double v = static_cast<double>(d_a[g + static_cast<i64>(p) * n]);
      s += v * v;
    }
    d_norm[g] = sqrt(s);
  });
}

// Compact col-major matrix d_a in-place from (n0 x m) -> (n1 x m) using sorted row map d_keep[0..n1-1]
// with <= 32 MiB temporary scratch (safe because n1 <= n0 => output chunk [p0*n1, (p0+c)*n1) never
// overlaps unread source columns >= p0 + c which begin at (p0+c)*n0 >= (p0+c)*n1).
template <class T>
void compact_rows_inplace(Device& dev, int n0, int n1, int m, const int* d_keep, T* d_a) {
  if (n1 >= n0 || n1 <= 0 || m <= 0) return;
  ArenaScope sc(dev.arena());
  const int col_blk = std::clamp<int>(
      static_cast<int>((32ULL << 20) / std::max<std::size_t>(static_cast<std::size_t>(n1) * sizeof(T), 1ULL)), 1, m);
  T* d_buf = dev.arena().alloc<T>(static_cast<i64>(n1) * col_blk);
  for (int p0 = 0; p0 < m; p0 += col_blk) {
    const int pc = std::min(col_blk, m - p0);
    parallel_for(dev, static_cast<i64>(n1) * pc, [=] __device__(i64 idx) {
      const int i = static_cast<int>(idx % n1);
      const int p = static_cast<int>(idx / n1);
      d_buf[idx] = d_a[d_keep[i] + static_cast<i64>(p0 + p) * n0];
    });
    dev.copy(d_a + static_cast<i64>(p0) * n1, d_buf,
             static_cast<std::size_t>(n1) * static_cast<std::size_t>(pc) * sizeof(T));
  }
}

// Per-tile GPU partial pivoted Cholesky + exact Nystrom triangular inverse L_I^{-1} on symmetric PSD Gram matrices
// G_b = A_b A_b^T (ni x ni <= 512 x 512, col-major ld=512).
// Produces L_b (ni x r) and W_b = L_{I,b}^{-1} (r x r lower-triangular, col-major ld=r_max_cap) + pivot indices I:
//   Q_{R,b} = W_b @ A_b[I, :] satisfies Q_{R,b} Q_{R,b}^T = I_r and ||A_b - L_b Q_{R,b}||_F <= tol * ||A_b||_F
// with ZERO MGS/QR, ZERO eigendecompositions, and ZERO PCIe transfers of G_b (100% HIP-portable, no warp intrinsics).
__global__ LDFT_HIP_BOUNDS(256) void tile_piv_chol_nystrom_kernel(
    const double* __restrict__ d_g_batch, int ld_g, const int* __restrict__ d_ni_batch, int r_max_cap, double tol2,
    double* __restrict__ d_l_batch, double* __restrict__ d_w_batch, int* __restrict__ d_piv_batch,
    int* __restrict__ d_rk_batch) {
  constexpr int kMaxN = 512;
  __shared__ double s_diag[kMaxN];
  __shared__ double s_lpiv[kMaxN];
  __shared__ double s_val[256];
  __shared__ double s_sum[256];
  __shared__ int s_idx[256];
  __shared__ int s_piv[kMaxN];
  __shared__ double s_tr0;
  __shared__ double s_d0;

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int ni = d_ni_batch[b];
  if (ni <= 0) {
    if (tid == 0) d_rk_batch[b] = 0;
    return;
  }

  const double* G = d_g_batch + static_cast<i64>(b) * ld_g * ld_g;
  double* L = d_l_batch + static_cast<i64>(b) * ld_g * r_max_cap;
  double* W = d_w_batch + static_cast<i64>(b) * r_max_cap * r_max_cap;
  int* piv_out = d_piv_batch + static_cast<i64>(b) * r_max_cap;

  const double d_lo = (tid < ni) ? G[tid + static_cast<i64>(tid) * ld_g] : 0.0;
  const double d_hi = (tid + 256 < ni) ? G[(tid + 256) + static_cast<i64>(tid + 256) * ld_g] : 0.0;
  s_diag[tid] = (d_lo > 0.0) ? d_lo : 0.0;
  s_diag[tid + 256] = (d_hi > 0.0) ? d_hi : 0.0;
  __syncthreads();

  // Fused initial trace & max diagonal in one tree reduction.
  s_sum[tid] = s_diag[tid] + s_diag[tid + 256];
  s_val[tid] = (s_diag[tid] >= s_diag[tid + 256]) ? s_diag[tid] : s_diag[tid + 256];
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      s_sum[tid] += s_sum[tid + s];
      if (s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    s_tr0 = s_sum[0];
    s_d0 = s_val[0];
  }
  __syncthreads();

  if (s_tr0 <= 0.0 || s_d0 <= 0.0) {
    if (tid == 0) d_rk_batch[b] = 0;
    return;
  }

  const double tr_cut = tol2 * s_tr0;
  const double d_cut = tol2 * s_d0 * 0.1;
  const int r_lim = (ni < r_max_cap) ? ni : r_max_cap;
  int r = 0;

  while (r < r_lim) {
    // Fused remaining trace + pivot (max remaining diagonal) in ONE 8-sync tree reduction.
    const double a0 = s_diag[tid];
    const double a1 = s_diag[tid + 256];
    s_sum[tid] = a0 + a1;
    if (a0 >= a1) {
      s_val[tid] = a0;
      s_idx[tid] = tid;
    } else {
      s_val[tid] = a1;
      s_idx[tid] = tid + 256;
    }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        s_sum[tid] += s_sum[tid + s];
        if (s_val[tid + s] > s_val[tid]) {
          s_val[tid] = s_val[tid + s];
          s_idx[tid] = s_idx[tid + s];
        }
      }
      __syncthreads();
    }
    const double tr_rem = s_sum[0];
    const double dmax = s_val[0];
    const int piv = s_idx[0];
    __syncthreads();

    if (tr_rem <= tr_cut || dmax <= d_cut || dmax <= 0.0) break;

    if (tid == 0) {
      s_piv[r] = piv;
      piv_out[r] = piv;
    }
    for (int j = tid; j < r; j += 256) {
      s_lpiv[j] = L[piv + static_cast<i64>(j) * ld_g];
    }
    __syncthreads();

    const double inv_s = rsqrt(dmax);
    if (tid < ni) {
      double v = G[tid + static_cast<i64>(piv) * ld_g];
      for (int j = 0; j < r; ++j) v -= L[tid + static_cast<i64>(j) * ld_g] * s_lpiv[j];
      v *= inv_s;
      L[tid + static_cast<i64>(r) * ld_g] = v;
      const double nd = s_diag[tid] - v * v;
      s_diag[tid] = (nd > 0.0) ? nd : 0.0;
    }
    if (tid + 256 < ni) {
      const int i2 = tid + 256;
      double v = G[i2 + static_cast<i64>(piv) * ld_g];
      for (int j = 0; j < r; ++j) v -= L[i2 + static_cast<i64>(j) * ld_g] * s_lpiv[j];
      v *= inv_s;
      L[i2 + static_cast<i64>(r) * ld_g] = v;
      const double nd = s_diag[i2] - v * v;
      s_diag[i2] = (nd > 0.0) ? nd : 0.0;
    }
    __syncthreads();
    if (tid == 0) s_diag[piv] = 0.0;
    __syncthreads();
    ++r;
  }

  // Exact lower-triangular inverse W = L_I^{-1} (r x r, col-major ld=r_max_cap), row-by-row parallel across columns j.
  int r_eff = r;
  for (int a = 0; a < r; ++a) {
    const int pa = s_piv[a];
    for (int k = tid; k <= a; k += 256) {
      s_lpiv[k] = L[pa + static_cast<i64>(k) * ld_g];
    }
    __syncthreads();
    const double diag_a = s_lpiv[a];
    if (!(diag_a > 0.0)) {
      r_eff = a;
      break;
    }
    const double inv_diag = 1.0 / diag_a;
    if (tid == 0) W[a + static_cast<i64>(a) * r_max_cap] = inv_diag;
    for (int j = tid; j < a; j += 256) {
      double acc = 0.0;
      for (int k = j; k < a; ++k) {
        acc += s_lpiv[k] * W[k + static_cast<i64>(j) * r_max_cap];
      }
      W[a + static_cast<i64>(j) * r_max_cap] = -acc * inv_diag;
    }
    for (int j = a + 1 + tid; j < r; j += 256) {
      W[a + static_cast<i64>(j) * r_max_cap] = 0.0;
    }
    __syncthreads();
  }
  if (tid == 0) d_rk_batch[b] = r_eff;
}

// Host-cached Chebyshev polynomial lookup tables for f(u) = erf(sqrt(u)) / sqrt(u):
//   - FP32: M=256 intervals on u in [0, 18.0], degree 3 (4 KB, max rel err 1.14e-7 < 1 FP32 ULP, 3 FMAs, 0 sqrt/erf/div)
//   - FP64: M=512 intervals on u in [0, 36.0], degree 6 (28 KB, max rel err 2.7e-15, 6 FMAs, 0 sqrt/erf/div)
struct ErfDivRLut {
  static constexpr int kM32 = 256;
  static constexpr double kU32 = 18.0;
  static constexpr int kM64 = 512;
  static constexpr double kU64 = 36.0;
  std::vector<float> c32;   // 4 * kM32 (c0, c1, c2, c3 in t = 2*(uf-idx)-1)
  std::vector<double> c64;  // 7 * kM64 (c0..c6 in t = 2*(uf-idx)-1)

  static double f_exact(double u) {
    if (u < 1e-12) return kTwoOverSqrtPi * (1.0 - u / 3.0 + (u * u) / 10.0 - (u * u * u) / 42.0);
    const double s = std::sqrt(u);
    return std::erf(s) / s;
  }

  ErfDivRLut() : c32(4 * kM32), c64(7 * kM64) {
    const double h32 = kU32 / static_cast<double>(kM32);
    for (int i = 0; i < kM32; ++i) {
      const double u0 = i * h32;
      double a[4] = {};
      for (int m = 0; m < 4; ++m) {
        const double ang = (2 * m + 1) * kPi / 8.0;
        const double t = std::cos(ang);
        const double y = f_exact(u0 + 0.5 * (t + 1.0) * h32);
        for (int k = 0; k < 4; ++k) a[k] += y * std::cos(k * ang);
      }
      a[0] *= 0.25;
      for (int k = 1; k < 4; ++k) a[k] *= 0.5;
      c32[4 * i + 0] = static_cast<float>(a[0] - a[2]);
      c32[4 * i + 1] = static_cast<float>(a[1] - 3.0 * a[3]);
      c32[4 * i + 2] = static_cast<float>(2.0 * a[2]);
      c32[4 * i + 3] = static_cast<float>(4.0 * a[3]);
    }
    const double h64 = kU64 / static_cast<double>(kM64);
    for (int i = 0; i < kM64; ++i) {
      const double u0 = i * h64;
      double a[7] = {};
      for (int m = 0; m < 7; ++m) {
        const double ang = (2 * m + 1) * kPi / 14.0;
        const double t = std::cos(ang);
        const double y = f_exact(u0 + 0.5 * (t + 1.0) * h64);
        for (int k = 0; k < 7; ++k) a[k] += y * std::cos(k * ang);
      }
      a[0] /= 7.0;
      for (int k = 1; k < 7; ++k) a[k] *= (2.0 / 7.0);
      c64[7 * i + 0] = a[0] - a[2] + a[4] - a[6];
      c64[7 * i + 1] = a[1] - 3.0 * a[3] + 5.0 * a[5];
      c64[7 * i + 2] = 2.0 * a[2] - 8.0 * a[4] + 18.0 * a[6];
      c64[7 * i + 3] = 4.0 * a[3] - 20.0 * a[5];
      c64[7 * i + 4] = 8.0 * a[4] - 48.0 * a[6];
      c64[7 * i + 5] = 16.0 * a[5];
      c64[7 * i + 6] = 32.0 * a[6];
    }
  }

  static const ErfDivRLut& instance() {
    static const ErfDivRLut lut;
    return lut;
  }
};

__device__ inline double pgg_radial_lut(double u, double omega, const double* lut) {
  const double uf = u * (ErfDivRLut::kM64 / ErfDivRLut::kU64);
  const int bi = min(static_cast<int>(uf), ErfDivRLut::kM64 - 1);
  const double t = 2.0 * (uf - bi) - 1.0;
  const double* c = lut + bi * 7;
  return omega * ((((((c[6] * t + c[5]) * t + c[4]) * t + c[3]) * t + c[2]) * t + c[1]) * t + c[0]);
}

struct PggStrip {
  int i0, ni, j0, nj, n, no;
  double omega, scale;
  const double *x, *y, *z, *w, *p, *lut;

  __device__ double kernel(int gi, int gj, double gamma) const {
    const double g2 = gamma * gamma, cap = w[gi] * w[gj];
    const double ww = g2 < cap ? g2 : cap;
    if (ww <= 1e-15) return 0.0;
    const double dx = x[gi] - x[gj], dy = y[gi] - y[gj], dz = z[gi] - z[gj];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double u = omega * omega * r2;
    const double v = u >= ErfDivRLut::kU64 ? rsqrt(r2) : pgg_radial_lut(u, omega, lut);
    const double sym = gj < i0 + ni ? 0.5 : 1.0;
    return (-scale * sym * ww) * v;
  }

  __device__ double eval(int i, int j) const {
    if (j >= nj) return 0.0;
    const int gi = i0 + i, gj = j0 + j;
    double gamma = 0.0;
    for (int m = 0; m < no; ++m) {
      const double* col = p + static_cast<i64>(m) * n;
      gamma += col[gi] * col[gj];
    }
    return kernel(gi, gj, gamma);
  }
};

constexpr int kPggStrip = 2048;
// Largest validated widths, not register limits. The forward dot streams
// occupations; stay below 48, where gamma itself can use an Ozaki product.
constexpr int kPggValidatedOcc = 41;
static_assert(kPggValidatedOcc < 48);

// One CTA generates one full row. Keep its values live across the maximum reduction:
// no gamma/weighted-kernel round trip and no second evaluation for the Ozaki digits.
__global__ LDFT_HIP_BOUNDS(256) void pgg_pack_strip(PggStrip a, int base, int kp, int slices, int8_t* out, int* e) {
  constexpr int count = kPggStrip / 256;
  __shared__ double maxima[8];
  const int row = blockIdx.x, t = threadIdx.x;
  double vals[count], top = 0.0;
#pragma unroll
  for (int k = 0; k < count; ++k) {
    vals[k] = a.eval(row + base, t + k * 256);
    top = fmax(top, fabs(vals[k]));
  }
  for (int s = 16; s; s /= 2) top = fmax(top, shfl_xor32(top, s));
  if (t % 32 == 0) maxima[t / 32] = top;
  __syncthreads();
  double mx = maxima[t % 8];
  for (int s = 4; s; s /= 2) mx = fmax(mx, shfl_xor32(mx, s));
  int exponent = 0;
  if (mx > 0.0) frexp(mx, &exponent);
  if (!t) e[row] = exponent;
#pragma unroll
  for (int k = 0; k < count; ++k) {
    const int col = t + k * 256;
    if (col >= kp) break;
    // At most 9 * 7 bits and strictly below 2^(7*slices). Truncating once
    // and extracting base-128 digits is identical to successive truncations.
    const auto bits = static_cast<uint64_t>(ldexp(fabs(vals[k]), 7 * slices - exponent));
    int8_t* dst = out + static_cast<i64>(row) * kp * slices + col;
    for (int q = 0; q < slices; ++q) {
      const int digit = (bits >> (7 * (slices - 1 - q))) & 127;
      dst[q * kp] = vals[k] < 0.0 ? -digit : digit;
    }
  }
}

void pgg_generate_strip(Device& dev, const void* ctx, int row, int rows, int kp, int slices, int8_t* out, int* e) {
  const auto& a = *static_cast<const PggStrip*>(ctx);
  pgg_pack_strip<<<rows, 256, 0, dev.stream()>>>(a, row, kp, slices, out, e);
  LDFT_CUDA(gpuGetLastError());
}

// Build symmetric nonlocal PGG auxiliary matrix directly in the projected basis d_proj (nr x n_sub):
//   A_sub = d_proj^T @ A_raw @ d_proj,  where A = (w * chi) @ d_proj (n_act x n_sub, col-major).
// Stacked optimizations:
//   1) Streaming Frobenius-weight point compaction a_norm(g) * w_iso(g) > pw_cut BEFORE caching.
//   2) Per-tile GPU pivoted-Cholesky low-rank compression A(t) = U_t R_t (r_t ~ 120-150 independent of N!,
//      exact Frobenius bound ||A(t) - U_t R_t||_F <= tol * ||A(t)||_F) on 512-pt grid_chunks leaves when
//      n_sub > 320 & n_act >= 4096 (5x-20x fewer row GEMM FLOPs & 3x-4x lower VRAM, zero full A allocation!).
//   3) Rigorous zero-sync tile-pair screening via norm-weighted tile-Gram identity
//      ||A(ti)^T K(ti,tj) A(tj)||_F <= scale * v_max(ti,tj) * Tr(S_hat_{ti} S_hat_{tj}).
//   4) Pre-normalized phi_tilde(g) = phi(g) * sqrt(w_iso(g) / rho(g)), strip-batched tj up to 4096 cols,
//      SoA FP32/FP64 d_ker kernels with early-out + far-field rsqrt shortcut, and hoisted O(ntiles) outer GEMMs.
//   5) Slab-cached (si, sj) fallback when neither Tile-LR nor full A fits in free arena.
// Exact sparse-column activity detector for spatially localized grid tile batches:
// 1 block of 256 threads per auxiliary column p checks max_{g < nb} |chi(g, p)| > tol.
__global__ LDFT_HIP_BOUNDS(256) void chi_col_active_kernel(int nb, int nr, const double* __restrict__ chi, double tol,
                                                           unsigned char* __restrict__ active) {
  const int p = static_cast<int>(blockIdx.x);
  if (p >= nr) return;
  const double* col = chi + static_cast<i64>(p) * nb;
  int found = 0;
  for (int g = static_cast<int>(threadIdx.x); g < nb; g += static_cast<int>(blockDim.x)) {
    if (fabs(col[g]) > tol) {
      found = 1;
      break;
    }
  }
  __shared__ int sm[256];
  sm[threadIdx.x] = found;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] |= sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) active[p] = static_cast<unsigned char>(sm[0] ? 1 : 0);
}

void build_pgg_and_loc_aux(Device& dev, const GtoDf::DevBasis& aux, const int* d_aux_sph, bool aux_cart,
                           const double* d_proj, int n_sub, const double* h_pts, const double* d_pts, int npoints,
                           const double* d_phi_o, int nocc_full, const double* d_rho_s, const double* d_w_iso,
                           const double* d_diag_loc, double omega_lo, double scale, bool algebraic_sub,
                           double* d_pgg_sub, double* d_floc_sub, int ozaki_slices, PggStats* pgg_stats = nullptr,
                           const float* h_phi_row_f = nullptr) {
  const auto t0_pgg = Clock::now();
  const int nr = aux.nsph;
  const i64 nsub2 = static_cast<i64>(n_sub) * n_sub;
  dev.zero(d_pgg_sub, static_cast<std::size_t>(nsub2) * sizeof(double));
  if (d_floc_sub) dev.zero(d_floc_sub, static_cast<std::size_t>(nsub2) * sizeof(double));

  const bool use_f32_grid = (ozaki_slices == -1);
  ArenaScope sc_top(dev.arena());

  // 1. Accumulate local F_loc_sub directly in the projected n_sub basis (one linear O(npoints) pass).
  if (d_floc_sub && d_diag_loc) {
    ArenaScope sc_loc(dev.arena());
    const int blk_l = std::min(npoints, 4096);
    double* d_chi = dev.arena().alloc<double>(static_cast<i64>(blk_l) * nr);
    double* d_a_d = dev.arena().alloc<double>(static_cast<i64>(blk_l) * n_sub);
    double* d_wa_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(blk_l) * n_sub) : nullptr;
    float* d_a_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk_l) * n_sub) : nullptr;
    float* d_wa_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk_l) * n_sub) : nullptr;
    float* d_acc_f = use_f32_grid ? dev.arena().alloc<float>(nsub2) : nullptr;
    const int proj_oz = use_f32_grid ? 5 : ozaki_slices;  // 5 slices (~3e-11) -> ~8e-9 on A (1000x below FP32)
    for (int g0 = 0; g0 < npoints; g0 += blk_l) {
      const int nb = std::min(blk_l, npoints - g0);
      eval_basis_val(dev, aux, d_aux_sph, aux_cart, d_pts + 4LL * g0, nb, d_chi);
      dgemm_dispatch(dev, 'N', 'N', nb, n_sub, nr, 1.0, d_chi, nb, d_proj, nr, 0.0, d_a_d, nb, proj_oz);
      if (use_f32_grid) {
        parallel_for(dev, static_cast<i64>(nb) * n_sub, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          const double a = d_a_d[idx];
          d_a_f[idx] = static_cast<float>(a);
          d_wa_f[idx] = static_cast<float>(d_pts[4LL * (g0 + g) + 3] * d_diag_loc[g0 + g] * a);
        });
        sgemm_tc_dispatch(dev, 'T', 'N', n_sub, n_sub, nb, 1.0f, d_a_f, nb, d_wa_f, nb, 0.0f, d_acc_f, n_sub);
        parallel_for(dev, nsub2, [=] __device__(i64 idx) { d_floc_sub[idx] += static_cast<double>(d_acc_f[idx]); });
      } else {
        parallel_for(dev, static_cast<i64>(nb) * n_sub, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          d_wa_d[idx] = d_pts[4LL * (g0 + g) + 3] * d_diag_loc[g0 + g] * d_a_d[idx];
        });
        dgemm_dispatch(dev, 'T', 'N', n_sub, n_sub, nb, 1.0, d_a_d, nb, d_wa_d, nb, 1.0, d_floc_sub, n_sub,
                       ozaki_slices);
      }
    }
  }

  // 2. Initial active point compaction (drop vacuum & zero-w_iso points for !algebraic_sub).
  std::vector<int> h_act;
  std::vector<double> h_wiso_act;
  int n_act = npoints;
  const double* pts_p = d_pts;
  const double* rho_p = d_rho_s;
  const double* wiso_p = d_w_iso;
  if (!algebraic_sub) {
    std::vector<double> h_rho(npoints), h_wiso(npoints);
    dev.download(h_rho.data(), d_rho_s, static_cast<std::size_t>(npoints) * sizeof(double));
    dev.download(h_wiso.data(), d_w_iso, static_cast<std::size_t>(npoints) * sizeof(double));
    h_act.reserve(npoints);
    h_wiso_act.reserve(npoints);
    const double wiso_cut = use_f32_grid ? 1e-6 : 1e-12;
    for (int g = 0; g < npoints; ++g) {
      if (h_rho[g] > 1e-13 && h_wiso[g] > wiso_cut) {
        h_act.push_back(g);
        h_wiso_act.push_back(h_wiso[g]);
      }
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
    parallel_for(dev, n_act, [=] __device__(i64 i) {
      const int g = d_act[i];
      d_pts_a[4LL * i] = d_pts[4LL * g];
      d_pts_a[4LL * i + 1] = d_pts[4LL * g + 1];
      d_pts_a[4LL * i + 2] = d_pts[4LL * g + 2];
      d_pts_a[4LL * i + 3] = d_pts[4LL * g + 3];
      d_rho_a[i] = d_rho_s[g];
      d_wiso_a[i] = d_w_iso[g];
    });
    pts_p = d_pts_a;
    rho_p = d_rho_a;
    wiso_p = d_wiso_a;
  }

  // 3. Frobenius-weight point compaction + per-tile low-rank compression (or direct/slab-cached A).
  const std::size_t elem_b = use_f32_grid ? sizeof(float) : sizeof(double);
  const int proj_oz = use_f32_grid ? 5 : ozaki_slices;  // 5 slices (~3e-11) -> ~8e-9 on A (1000x below FP32)
  const double pw_cut = use_f32_grid ? 1e-8 : 1e-14;
  constexpr std::size_t kCacheHeadroomBytes = 128ULL << 20;

  double* d_anorm = dev.arena().alloc<double>(n_act);
  float* d_a_all_f = nullptr;
  double* d_a_all_d = nullptr;
  bool cache_a = false;

  auto build_a_range = [&](int g_start, int n_rows, float* dst_f, double* dst_d) {
    ArenaScope sc_bld(dev.arena());
    const std::size_t free_bld = dev.arena().capacity() - dev.arena().used();
    const std::size_t row_bytes = static_cast<std::size_t>(nr + n_sub) * sizeof(double);
    const int max_blk_mem = std::max(1, static_cast<int>((free_bld / 4) / std::max<std::size_t>(row_bytes, 1ULL)));
    const int blk_bld = std::min({n_rows, 4096, max_blk_mem});
    double* d_chi_tmp = dev.arena().alloc<double>(static_cast<i64>(blk_bld) * nr);
    double* d_a_tmp_d = dev.arena().alloc<double>(static_cast<i64>(blk_bld) * n_sub);
    for (int off = 0; off < n_rows; off += blk_bld) {
      const int nb = std::min(blk_bld, n_rows - off);
      const int g0 = g_start + off;
      eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * g0, nb, d_chi_tmp, /*scale_by_w=*/true);
      dgemm_dispatch(dev, 'N', 'N', nb, n_sub, nr, 1.0, d_chi_tmp, nb, d_proj, nr, 0.0, d_a_tmp_d, nb, proj_oz);
      if (dst_f) {
        parallel_for(dev, static_cast<i64>(nb) * n_sub, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          const int p = static_cast<int>(idx / nb);
          dst_f[(off + g) + static_cast<i64>(p) * n_rows] = static_cast<float>(d_a_tmp_d[idx]);
        });
      } else {
        parallel_for(dev, static_cast<i64>(nb) * n_sub, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          const int p = static_cast<int>(idx / nb);
          dst_d[(off + g) + static_cast<i64>(p) * n_rows] = d_a_tmp_d[idx];
        });
      }
    }
  };

  auto stream_row_norms = [&]() {
    ArenaScope sc_norm(dev.arena());
    const std::size_t free_n = dev.arena().capacity() - dev.arena().used();
    const std::size_t proj_f_bytes = use_f32_grid ? (static_cast<std::size_t>(nr) * n_sub * sizeof(float)) : 0;
    const bool f32_norm = use_f32_grid && (proj_f_bytes * 2 < free_n);
    const std::size_t row_bytes = static_cast<std::size_t>(nr + n_sub) * sizeof(double) +
                                  (f32_norm ? static_cast<std::size_t>(nr + n_sub) * sizeof(float) : 0);
    const std::size_t rem_n = (free_n > proj_f_bytes) ? (free_n - proj_f_bytes) : (free_n / 2);
    const int max_blk_mem = std::max(1, static_cast<int>((rem_n / 4) / std::max<std::size_t>(row_bytes, 1ULL)));
    const int blk_n = std::min({n_act, 4096, max_blk_mem});
    double* d_chi_tmp = dev.arena().alloc<double>(static_cast<i64>(blk_n) * nr);
    if (f32_norm) {
      float* d_proj_f = dev.arena().alloc<float>(static_cast<i64>(nr) * n_sub);
      parallel_for(dev, static_cast<i64>(nr) * n_sub, [=] __device__(i64 q) { d_proj_f[q] = static_cast<float>(d_proj[q]); });
      float* d_chi_f = dev.arena().alloc<float>(static_cast<i64>(blk_n) * nr);
      float* d_a_f = dev.arena().alloc<float>(static_cast<i64>(blk_n) * n_sub);
      for (int g0 = 0; g0 < n_act; g0 += blk_n) {
        const int nb = std::min(blk_n, n_act - g0);
        eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * g0, nb, d_chi_tmp, /*scale_by_w=*/true);
        parallel_for(dev, static_cast<i64>(nb) * nr, [=] __device__(i64 idx) {
          d_chi_f[idx] = static_cast<float>(d_chi_tmp[idx]);
        });
        gemm_batched(dev, 'N', 'N', nb, n_sub, nr, 1.0f, d_chi_f, nb, 0, d_proj_f, nr, 0, 0.0f, d_a_f, nb, 0, 1);
        compute_row_norms<float>(dev, nb, n_sub, d_a_f, d_anorm + g0);
        // Conservative 1.05x factor covers FP32 projection rounding (~2.5% worst-case from cond(W)).
        parallel_for(dev, nb, [=] __device__(i64 g) { d_anorm[g0 + g] *= 1.05; });
      }
    } else {
      double* d_a_tmp_d = dev.arena().alloc<double>(static_cast<i64>(blk_n) * n_sub);
      for (int g0 = 0; g0 < n_act; g0 += blk_n) {
        const int nb = std::min(blk_n, n_act - g0);
        eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * g0, nb, d_chi_tmp, /*scale_by_w=*/true);
        dgemm_dispatch(dev, 'N', 'N', nb, n_sub, nr, 1.0, d_chi_tmp, nb, d_proj, nr, 0.0, d_a_tmp_d, nb, proj_oz);
        compute_row_norms<double>(dev, nb, n_sub, d_a_tmp_d, d_anorm + g0);
      }
    }
  };

  auto compact_active_points = [&](bool compact_a_buf) -> bool {
    if (algebraic_sub || n_act <= 1024) return true;
    std::vector<double> h_an(n_act);
    dev.download(h_an.data(), d_anorm, static_cast<std::size_t>(n_act) * sizeof(double));
    std::vector<int> keep_sub;
    keep_sub.reserve(n_act);
    for (int i = 0; i < n_act; ++i) {
      if (h_an[i] * h_wiso_act[i] > pw_cut) keep_sub.push_back(i);
    }
    const int n_new = static_cast<int>(keep_sub.size());
    if (n_new == 0) return false;
    if (n_new < static_cast<int>(0.96 * n_act)) {
      double* d_pts_2 = dev.arena().alloc<double>(4LL * n_new);
      double* d_rho_2 = dev.arena().alloc<double>(n_new);
      double* d_wiso_2 = dev.arena().alloc<double>(n_new);
      double* d_an_2 = dev.arena().alloc<double>(n_new);
      {
        ArenaScope sc_keep(dev.arena());
        int* d_keep = dev.arena().alloc<int>(n_new);
        dev.upload(d_keep, keep_sub.data(), static_cast<std::size_t>(n_new) * sizeof(int));
        if (compact_a_buf) {
          if (use_f32_grid)
            compact_rows_inplace<float>(dev, n_act, n_new, n_sub, d_keep, d_a_all_f);
          else
            compact_rows_inplace<double>(dev, n_act, n_new, n_sub, d_keep, d_a_all_d);
        }
        parallel_for(dev, n_new, [=] __device__(i64 i) {
          const int s = d_keep[i];
          d_pts_2[4LL * i] = pts_p[4LL * s];
          d_pts_2[4LL * i + 1] = pts_p[4LL * s + 1];
          d_pts_2[4LL * i + 2] = pts_p[4LL * s + 2];
          d_pts_2[4LL * i + 3] = pts_p[4LL * s + 3];
          d_rho_2[i] = rho_p[s];
          d_wiso_2[i] = wiso_p[s];
          d_an_2[i] = d_anorm[s];
        });
        dev.sync();
      }
      std::vector<int> h_act_new(n_new);
      for (int i = 0; i < n_new; ++i) h_act_new[i] = h_act[keep_sub[i]];
      h_act = std::move(h_act_new);
      pts_p = d_pts_2;
      rho_p = d_rho_2;
      wiso_p = d_wiso_2;
      d_anorm = d_an_2;
      n_act = n_new;
    }
    return true;
  };

  // Optimal path selection:
  //   1) FP32 large/medium bases (n_sub > 768, e.g. c16h34/c36h74/c48h98) or FP64 very large bases (n_sub > 1536):
  //      Leaf-aligned Nystrom Tile-LR (3x-4x less VRAM & faster contraction).
  //   2) Smaller bases fitting before compaction: single-pass build A -> in-place compact -> cached Path B.
  //   3) Tight arenas: stream Frobenius norms & compact FIRST -> cached Path B if compacted A fits, else Tile-LR,
  //      else slab-cached (si, sj) Path B!
  const std::size_t a_bytes_pre = static_cast<std::size_t>(n_act) * n_sub * elem_b;
  const std::size_t free_pre = dev.arena().capacity() - dev.arena().used();
  const int lr_nsub_thr = use_f32_grid ? 768 : 1536;
  bool want_tile_lr = (!algebraic_sub && n_act >= 4096 && n_sub > lr_nsub_thr);
  int lr_tile_sz = 0;

  if (!want_tile_lr && a_bytes_pre + kCacheHeadroomBytes < free_pre) {
    cache_a = true;
    d_a_all_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(n_act) * n_sub) : nullptr;
    d_a_all_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(n_act) * n_sub) : nullptr;
    build_a_range(0, n_act, d_a_all_f, d_a_all_d);
    if (use_f32_grid)
      compute_row_norms<float>(dev, n_act, n_sub, d_a_all_f, d_anorm);
    else
      compute_row_norms<double>(dev, n_act, n_sub, d_a_all_d, d_anorm);
    if (!compact_active_points(/*compact_a_buf=*/true)) return;
  } else {
    stream_row_norms();
    if (!compact_active_points(/*compact_a_buf=*/false)) return;
    if (!want_tile_lr) {
      const std::size_t a_bytes_post = static_cast<std::size_t>(n_act) * n_sub * elem_b;
      const std::size_t free_post = dev.arena().capacity() - dev.arena().used();
      if (a_bytes_post + kCacheHeadroomBytes < free_post) {
        cache_a = true;
        d_a_all_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(n_act) * n_sub) : nullptr;
        d_a_all_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(n_act) * n_sub) : nullptr;
        build_a_range(0, n_act, d_a_all_f, d_a_all_d);
      } else if (!algebraic_sub && n_act >= 4096 && n_sub > 320) {
        want_tile_lr = true;
      }
    }
    // Re-bisect compacted active points into exact <=512-pt grid_chunks leaves and pad each leaf by <=1 zero-weight
    // dummy slot to uniform tile_sz: zero leaf straddling AND 100% uniform batched Step 1 GEMM!
    if (want_tile_lr && n_act >= 4096) {
      std::vector<double> h_pts_act(static_cast<std::size_t>(n_act) * 4);
      for (int i = 0; i < n_act; ++i) {
        const int g = h_act[i];
        h_pts_act[4LL * i + 0] = h_pts[4LL * g + 0];
        h_pts_act[4LL * i + 1] = h_pts[4LL * g + 1];
        h_pts_act[4LL * i + 2] = h_pts[4LL * g + 2];
        h_pts_act[4LL * i + 3] = h_pts[4LL * g + 3];
      }
      std::vector<int> ord2(n_act);
      const auto leaves = grid_chunks(n_act, 1, 512, h_pts_act.data(), ord2.data());
      const int nleaves = static_cast<int>(leaves.size());
      int max_leaf = 0;
      for (const auto& rg : leaves) max_leaf = std::max(max_leaf, rg.second - rg.first);
      lr_tile_sz = max_leaf;
      const int n_pad = nleaves * lr_tile_sz;
      std::vector<int> h_pad_src(n_pad, -1);
      std::vector<int> h_pad_ref(n_pad, 0);
      std::vector<int> h_act_s(n_pad, 0);
      for (int t = 0; t < nleaves; ++t) {
        const int b0 = leaves[t].first;
        const int ni = leaves[t].second - b0;
        const int ref_s = ord2[b0];
        for (int loc = 0; loc < lr_tile_sz; ++loc) {
          const int dst = t * lr_tile_sz + loc;
          if (loc < ni) {
            const int s = ord2[b0 + loc];
            h_pad_src[dst] = s;
            h_pad_ref[dst] = s;
            h_act_s[dst] = h_act[s];
          } else {
            // Dummy pad slot: keeps in-leaf coordinates (preserving bounding sphere) with 0 weight/rho/wiso/phi!
            h_pad_src[dst] = -1;
            h_pad_ref[dst] = ref_s;
            h_act_s[dst] = h_act[ref_s];
          }
        }
      }
      double* d_pts_s = dev.arena().alloc<double>(4LL * n_pad);
      double* d_rho_s2 = dev.arena().alloc<double>(n_pad);
      double* d_wiso_s = dev.arena().alloc<double>(n_pad);
      double* d_an_s = dev.arena().alloc<double>(n_pad);
      {
        ArenaScope sc_ord(dev.arena());
        int* d_psrc = dev.arena().alloc<int>(n_pad);
        int* d_pref = dev.arena().alloc<int>(n_pad);
        dev.upload(d_psrc, h_pad_src.data(), static_cast<std::size_t>(n_pad) * sizeof(int));
        dev.upload(d_pref, h_pad_ref.data(), static_cast<std::size_t>(n_pad) * sizeof(int));
        parallel_for(dev, n_pad, [=] __device__(i64 i) {
          const int s = d_psrc[i];
          const int r = d_pref[i];
          d_pts_s[4LL * i + 0] = pts_p[4LL * r + 0];
          d_pts_s[4LL * i + 1] = pts_p[4LL * r + 1];
          d_pts_s[4LL * i + 2] = pts_p[4LL * r + 2];
          if (s >= 0) {
            d_pts_s[4LL * i + 3] = pts_p[4LL * s + 3];
            d_rho_s2[i] = rho_p[s];
            d_wiso_s[i] = wiso_p[s];
            d_an_s[i] = d_anorm[s];
          } else {
            d_pts_s[4LL * i + 3] = 0.0;
            d_rho_s2[i] = 0.0;
            d_wiso_s[i] = 0.0;
            d_an_s[i] = 0.0;
          }
        });
        dev.sync();
      }
      h_act = std::move(h_act_s);
      pts_p = d_pts_s;
      rho_p = d_rho_s2;
      wiso_p = d_wiso_s;
      d_anorm = d_an_s;
      n_act = n_pad;
    }
  }

  // 4. Pack float4 (x, y, z, w_iso) / FP64 SoA coordinates + pre-normalized orbitals phi_tilde = phi * sqrt(w_iso / rho)!
  float4* d_xyzw_f = use_f32_grid ? dev.arena().alloc<float4>(n_act) : nullptr;
  double* d_px_d = !use_f32_grid ? dev.arena().alloc<double>(n_act) : nullptr;
  double* d_py_d = !use_f32_grid ? dev.arena().alloc<double>(n_act) : nullptr;
  double* d_pz_d = !use_f32_grid ? dev.arena().alloc<double>(n_act) : nullptr;
  if (use_f32_grid) {
    parallel_for(dev, n_act, [=] __device__(i64 g) {
      d_xyzw_f[g] = make_float4(static_cast<float>(pts_p[4LL * g]), static_cast<float>(pts_p[4LL * g + 1]),
                                static_cast<float>(pts_p[4LL * g + 2]), static_cast<float>(wiso_p[g]));
    });
  } else {
    parallel_for(dev, n_act, [=] __device__(i64 g) {
      d_px_d[g] = pts_p[4LL * g];
      d_py_d[g] = pts_p[4LL * g + 1];
      d_pz_d[g] = pts_p[4LL * g + 2];
    });
  }

  float* d_phi_f = (use_f32_grid && nocc_full > 0) ? dev.arena().alloc<float>(static_cast<i64>(n_act) * nocc_full) : nullptr;
  double* d_phi_d = (!use_f32_grid && nocc_full > 0) ? dev.arena().alloc<double>(static_cast<i64>(n_act) * nocc_full) : nullptr;
  if (nocc_full > 0) {
    if (use_f32_grid && h_phi_row_f != nullptr) {
      // Host-staged FP32 phi_o eliminates 0.8-1.9 GiB GPU d_phi_o residency during PGG build!
      std::vector<float> h_phi_col(static_cast<std::size_t>(n_act) * static_cast<std::size_t>(nocc_full));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (int m = 0; m < nocc_full; ++m) {
        float* dst = h_phi_col.data() + static_cast<std::size_t>(m) * n_act;
        for (int g = 0; g < n_act; ++g) {
          const int g_orig = h_act.empty() ? g : h_act[g];
          dst[g] = h_phi_row_f[static_cast<std::size_t>(g_orig) * nocc_full + m];
        }
      }
      dev.upload(d_phi_f, h_phi_col.data(), h_phi_col.size() * sizeof(float));
      parallel_for(dev, static_cast<i64>(n_act) * nocc_full, [=] __device__(i64 idx) {
        const int g = static_cast<int>(idx % n_act);
        const double r = rho_p[g];
        const double w = wiso_p[g];
        const float fac = (r > 1e-16 && w > 0.0) ? static_cast<float>(sqrt(w / r)) : 0.0f;
        d_phi_f[idx] *= fac;
      });
    } else {
      ArenaScope sc_phi_idx(dev.arena());
      int* d_act_orig = nullptr;
      if (!h_act.empty()) {
        d_act_orig = dev.arena().alloc<int>(n_act);
        dev.upload(d_act_orig, h_act.data(), static_cast<std::size_t>(n_act) * sizeof(int));
      }
      parallel_for(dev, static_cast<i64>(n_act) * nocc_full, [=] __device__(i64 idx) {
        const int g = static_cast<int>(idx % n_act);
        const int m = static_cast<int>(idx / n_act);
        const double r = rho_p[g];
        const double w = wiso_p[g];
        const int g_orig = d_act_orig ? d_act_orig[g] : g;
        const double val = (r > 1e-16 && w > 0.0) ? (d_phi_o[g_orig + static_cast<i64>(m) * npoints] * sqrt(w / r)) : 0.0;
        if (use_f32_grid) d_phi_f[idx] = static_cast<float>(val);
        else d_phi_d[idx] = val;
      });
      if (d_act_orig) dev.sync();
    }
  }

  // Exact zero-sync tile-pair screening helper for arbitrary tile size `t_blk`.
  // Supports chunked tile-Gram blocks so screening NEVER silently disables at large N (C48/C60/C72+).
  auto build_skip_table = [&](int t_blk) -> std::vector<char> {
    const int nt = (n_act + t_blk - 1) / t_blk;
    std::vector<char> skip(static_cast<std::size_t>(nt) * nt, 0);
    if (algebraic_sub || nocc_full <= 0 || nt <= 2) return skip;
    std::vector<double> tcx(nt), tcy(nt), tcz(nt), trad(nt);
    for (int t = 0; t < nt; ++t) {
      const int i0 = t * t_blk;
      const int ni = std::min(t_blk, n_act - i0);
      double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
      for (int k = 0; k < ni; ++k) {
        const int g = h_act.empty() ? (i0 + k) : h_act[i0 + k];
        const double* p = h_pts + 4LL * g;
        for (int ax = 0; ax < 3; ++ax) {
          lo[ax] = std::min(lo[ax], p[ax]);
          hi[ax] = std::max(hi[ax], p[ax]);
        }
      }
      const double cx = 0.5 * (lo[0] + hi[0]);
      const double cy = 0.5 * (lo[1] + hi[1]);
      const double cz = 0.5 * (lo[2] + hi[2]);
      double r2_max = 0.0;
      for (int k = 0; k < ni; ++k) {
        const int g = h_act.empty() ? (i0 + k) : h_act[i0 + k];
        const double* p = h_pts + 4LL * g;
        const double dx = p[0] - cx, dy = p[1] - cy, dz = p[2] - cz;
        r2_max = std::max(r2_max, dx * dx + dy * dy + dz * dz);
      }
      tcx[t] = cx;
      tcy[t] = cy;
      tcz[t] = cz;
      trad[t] = std::sqrt(r2_max);
    }

    const i64 nocc2 = static_cast<i64>(nocc_full) * nocc_full;
    const std::size_t one_tile_bytes = static_cast<std::size_t>(nocc2) * elem_b;
    const std::size_t gram_bytes = static_cast<std::size_t>(nt) * one_tile_bytes;
    const std::size_t free_now = dev.arena().capacity() - dev.arena().used();
    const std::size_t cap_bytes = std::min<std::size_t>(free_now / 2, 512ULL << 20);
    if (one_tile_bytes * 2 + (16ULL << 20) <= cap_bytes) {
      ArenaScope sc_scr(dev.arena());
      std::vector<double> h_tgram(static_cast<std::size_t>(nt) * nt, 0.0);
      auto build_s_range_f32 = [&](int t_start, int n_t, float* d_u_tile, float* d_s_out) {
        for (int k = 0; k < n_t; ++k) {
          const int t = t_start + k;
          const int i0 = t * t_blk;
          const int ni = std::min(t_blk, n_act - i0);
          parallel_for(dev, static_cast<i64>(ni) * nocc_full, [=] __device__(i64 idx) {
            const int li = static_cast<int>(idx % ni);
            const int m = static_cast<int>(idx / ni);
            const int g = i0 + li;
            const double an = d_anorm[g];
            d_u_tile[idx] = (an > 0.0) ? (d_phi_f[g + static_cast<i64>(m) * n_act] * static_cast<float>(sqrt(an))) : 0.0f;
          });
          gemm_batched(dev, 'T', 'N', nocc_full, nocc_full, ni, 1.0f, d_u_tile, ni, 0, d_u_tile, ni, 0, 0.0f,
                       d_s_out + static_cast<i64>(k) * nocc2, nocc_full, 0, 1);
        }
      };
      auto build_s_range_f64 = [&](int t_start, int n_t, double* d_u_tile, double* d_s_out) {
        for (int k = 0; k < n_t; ++k) {
          const int t = t_start + k;
          const int i0 = t * t_blk;
          const int ni = std::min(t_blk, n_act - i0);
          parallel_for(dev, static_cast<i64>(ni) * nocc_full, [=] __device__(i64 idx) {
            const int li = static_cast<int>(idx % ni);
            const int m = static_cast<int>(idx / ni);
            const int g = i0 + li;
            const double an = d_anorm[g];
            d_u_tile[idx] = (an > 0.0) ? (d_phi_d[g + static_cast<i64>(m) * n_act] * sqrt(an)) : 0.0;
          });
          gemm_f64(dev, 'T', 'N', nocc_full, nocc_full, ni, 1.0, d_u_tile, ni, d_u_tile, ni, 0.0,
                   d_s_out + static_cast<i64>(k) * nocc2, nocc_full);
        }
      };

      const bool single_shot = (gram_bytes + static_cast<std::size_t>(nt) * nt * elem_b + (16ULL << 20) <= cap_bytes);
      if (single_shot) {
        if (use_f32_grid) {
          float* d_u_tile = dev.arena().alloc<float>(static_cast<i64>(t_blk) * nocc_full);
          float* d_s_all = dev.arena().alloc<float>(static_cast<i64>(nt) * nocc2);
          float* d_tgram = dev.arena().alloc<float>(static_cast<i64>(nt) * nt);
          build_s_range_f32(0, nt, d_u_tile, d_s_all);
          gemm_batched(dev, 'T', 'N', nt, nt, static_cast<int>(nocc2), 1.01f, d_s_all, static_cast<int>(nocc2), 0,
                       d_s_all, static_cast<int>(nocc2), 0, 0.0f, d_tgram, nt, 0, 1);
          std::vector<float> h_tg_f(static_cast<std::size_t>(nt) * nt);
          dev.download(h_tg_f.data(), d_tgram, h_tg_f.size() * sizeof(float));
          for (std::size_t q = 0; q < h_tg_f.size(); ++q) h_tgram[q] = static_cast<double>(h_tg_f[q]);
        } else {
          double* d_u_tile = dev.arena().alloc<double>(static_cast<i64>(t_blk) * nocc_full);
          double* d_s_all = dev.arena().alloc<double>(static_cast<i64>(nt) * nocc2);
          double* d_tgram = dev.arena().alloc<double>(static_cast<i64>(nt) * nt);
          build_s_range_f64(0, nt, d_u_tile, d_s_all);
          dgemm_dispatch(dev, 'T', 'N', nt, nt, static_cast<int>(nocc2), 1.0, d_s_all, static_cast<int>(nocc2), d_s_all,
                         static_cast<int>(nocc2), 0.0, d_tgram, nt, proj_oz);
          dev.download(h_tgram.data(), d_tgram, h_tgram.size() * sizeof(double));
        }
      } else {
        // Chunked tile-Gram computation: bounds VRAM to <= cap_bytes while keeping 100% identical screening!
        const int nt_blk = std::clamp<int>(
            static_cast<int>(((cap_bytes - (16ULL << 20)) / 2) / std::max<std::size_t>(one_tile_bytes, 1ULL)), 1, nt);
        if (use_f32_grid) {
          float* d_u_tile = dev.arena().alloc<float>(static_cast<i64>(t_blk) * nocc_full);
          float* d_si = dev.arena().alloc<float>(static_cast<i64>(nt_blk) * nocc2);
          float* d_sj = dev.arena().alloc<float>(static_cast<i64>(nt_blk) * nocc2);
          float* d_tg = dev.arena().alloc<float>(static_cast<i64>(nt_blk) * nt_blk);
          std::vector<float> h_tg_blk(static_cast<std::size_t>(nt_blk) * nt_blk);
          for (int ti0 = 0; ti0 < nt; ti0 += nt_blk) {
            const int nti = std::min(nt_blk, nt - ti0);
            build_s_range_f32(ti0, nti, d_u_tile, d_si);
            for (int tj0 = ti0; tj0 < nt; tj0 += nt_blk) {
              const int ntj = std::min(nt_blk, nt - tj0);
              const float* sj_ptr = d_si;
              if (tj0 != ti0) {
                build_s_range_f32(tj0, ntj, d_u_tile, d_sj);
                sj_ptr = d_sj;
              }
              gemm_batched(dev, 'T', 'N', nti, ntj, static_cast<int>(nocc2), 1.01f, d_si, static_cast<int>(nocc2), 0,
                           sj_ptr, static_cast<int>(nocc2), 0, 0.0f, d_tg, nti, 0, 1);
              dev.download(h_tg_blk.data(), d_tg, static_cast<std::size_t>(nti) * ntj * sizeof(float));
              for (int cj = 0; cj < ntj; ++cj) {
                for (int ri = 0; ri < nti; ++ri) {
                  const double v = static_cast<double>(h_tg_blk[ri + static_cast<std::size_t>(cj) * nti]);
                  h_tgram[(ti0 + ri) + static_cast<std::size_t>(tj0 + cj) * nt] = v;
                  h_tgram[(tj0 + cj) + static_cast<std::size_t>(ti0 + ri) * nt] = v;
                }
              }
            }
          }
        } else {
          double* d_u_tile = dev.arena().alloc<double>(static_cast<i64>(t_blk) * nocc_full);
          double* d_si = dev.arena().alloc<double>(static_cast<i64>(nt_blk) * nocc2);
          double* d_sj = dev.arena().alloc<double>(static_cast<i64>(nt_blk) * nocc2);
          double* d_tg = dev.arena().alloc<double>(static_cast<i64>(nt_blk) * nt_blk);
          std::vector<double> h_tg_blk(static_cast<std::size_t>(nt_blk) * nt_blk);
          for (int ti0 = 0; ti0 < nt; ti0 += nt_blk) {
            const int nti = std::min(nt_blk, nt - ti0);
            build_s_range_f64(ti0, nti, d_u_tile, d_si);
            for (int tj0 = ti0; tj0 < nt; tj0 += nt_blk) {
              const int ntj = std::min(nt_blk, nt - tj0);
              const double* sj_ptr = d_si;
              if (tj0 != ti0) {
                build_s_range_f64(tj0, ntj, d_u_tile, d_sj);
                sj_ptr = d_sj;
              }
              dgemm_dispatch(dev, 'T', 'N', nti, ntj, static_cast<int>(nocc2), 1.0, d_si, static_cast<int>(nocc2),
                             sj_ptr, static_cast<int>(nocc2), 0.0, d_tg, nti, proj_oz);
              dev.download(h_tg_blk.data(), d_tg, static_cast<std::size_t>(nti) * ntj * sizeof(double));
              for (int cj = 0; cj < ntj; ++cj) {
                for (int ri = 0; ri < nti; ++ri) {
                  const double v = h_tg_blk[ri + static_cast<std::size_t>(cj) * nti];
                  h_tgram[(ti0 + ri) + static_cast<std::size_t>(tj0 + cj) * nt] = v;
                  h_tgram[(tj0 + cj) + static_cast<std::size_t>(ti0 + ri) * nt] = v;
                }
              }
            }
          }
        }
      }

      const double bound_cut = use_f32_grid ? 5e-6 : 1e-14;
      for (int ti = 0; ti < nt; ++ti) {
        for (int tj = ti + 1; tj < nt; ++tj) {
          const double tr_s = h_tgram[ti + static_cast<std::size_t>(tj) * nt];
          const double dx = tcx[ti] - tcx[tj];
          const double dy = tcy[ti] - tcy[tj];
          const double dz = tcz[ti] - tcz[tj];
          const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
          const double r_min = std::max(0.0, dist - trad[ti] - trad[tj]);
          const double v_max = (r_min < 1e-7) ? (kTwoOverSqrtPi * omega_lo) : (std::erf(omega_lo * r_min) / r_min);
          if ((scale * tr_s * v_max) <= bound_cut) {
            skip[static_cast<std::size_t>(ti) * nt + tj] = 1;
          }
        }
      }
    }
    return skip;
  };

  const ErfDivRLut& erf_lut = ErfDivRLut::instance();
  float* d_lut_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(erf_lut.c32.size())) : nullptr;
  double* d_lut_d = (!use_f32_grid || algebraic_sub)
                        ? dev.arena().alloc<double>(static_cast<i64>(erf_lut.c64.size()))
                        : nullptr;
  if (d_lut_f) dev.upload(d_lut_f, erf_lut.c32.data(), erf_lut.c32.size() * sizeof(float));
  if (d_lut_d) dev.upload(d_lut_d, erf_lut.c64.data(), erf_lut.c64.size() * sizeof(double));

  const float omega_f = static_cast<float>(omega_lo);
  const float omega2_f = omega_f * omega_f;
  const float lut_scale_f = static_cast<float>(ErfDivRLut::kM32 / ErfDivRLut::kU32);
  const float u_far_f = static_cast<float>(ErfDivRLut::kU32);
  const float scale_f = static_cast<float>(scale);
  auto pgg_strip = [&](int i0, int ni, int j0, int nj) {
    return PggStrip{i0, ni, j0, nj, n_act, nocc_full, omega_lo, scale, d_px_d, d_py_d, d_pz_d, wiso_p, d_phi_d, d_lut_d};
  };

  // Shared helper: compute d_ker (ni x nj_strip) in-place into d_gam_f / d_gam_d.
  auto eval_ker_strip = [&](int i0, int ni, int j0, int nj_strip, float* d_gam_f, double* d_gam_d) {
    if (nocc_full > 0) {
      if (use_f32_grid) {
        gemm_batched(dev, 'N', 'T', ni, nj_strip, nocc_full, 1.0f, d_phi_f + i0, n_act, 0, d_phi_f + j0, n_act, 0, 0.0f,
                     d_gam_f, ni, 0, 1);
      } else if (nocc_full >= 48) {
        dgemm_dispatch(dev, 'N', 'T', ni, nj_strip, nocc_full, 1.0, d_phi_d + i0, n_act, d_phi_d + j0, n_act, 0.0,
                       d_gam_d, ni, ozaki_slices);
      } else {
        gemm_batched(dev, 'N', 'T', ni, nj_strip, nocc_full, 1.0, d_phi_d + i0, n_act, 0, d_phi_d + j0, n_act, 0, 0.0,
                     d_gam_d, ni, 0, 1);
      }
    } else {
      if (use_f32_grid)
        dev.zero(d_gam_f, static_cast<std::size_t>(ni) * nj_strip * sizeof(float));
      else
        dev.zero(d_gam_d, static_cast<std::size_t>(ni) * nj_strip * sizeof(double));
    }

    const i64 n_elem = static_cast<i64>(ni) * nj_strip;
    const int i_end = i0 + ni;
    if (use_f32_grid && !algebraic_sub) {
      const float4* lut4 = reinterpret_cast<const float4*>(d_lut_f);
      parallel_for(dev, n_elem, [=] __device__(i64 idx) {
        const int li = static_cast<int>(idx % ni);
        const int lj = static_cast<int>(idx / ni);
        const int gi = i0 + li;
        const int gj = j0 + lj;
        const float gval = d_gam_f[idx];
        const float4 pi = d_xyzw_f[gi];
        const float4 pj = d_xyzw_f[gj];
        const float ww_max = pi.w * pj.w;
        const float g2 = gval * gval;
        const float ww_W = (g2 < ww_max) ? g2 : ww_max;
        if (ww_W <= 1e-10f) {
          d_gam_f[idx] = 0.0f;
          return;
        }
        const float dx = pi.x - pj.x;
        const float dy = pi.y - pj.y;
        const float dz = pi.z - pj.z;
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float u = omega2_f * r2;
        float v_lr;
        if (u >= u_far_f) {
          v_lr = rsqrtf(r2);
        } else {
          const float uf = u * lut_scale_f;
          const int bi = min(static_cast<int>(uf), ErfDivRLut::kM32 - 1);
          const float t = 2.0f * (uf - static_cast<float>(bi)) - 1.0f;
          const float4 c = lut4[bi];
          v_lr = omega_f * (((c.w * t + c.z) * t + c.y) * t + c.x);
        }
        const float sym = (gj < i_end) ? 0.5f : 1.0f;
        d_gam_f[idx] = (-scale_f * sym * ww_W) * v_lr;
      });
    } else if (!use_f32_grid && !algebraic_sub) {
      const auto a = pgg_strip(i0, ni, j0, nj_strip);
      parallel_for(dev, n_elem, [=] __device__(i64 idx) {
        d_gam_d[idx] = a.kernel(i0 + idx % ni, j0 + idx / ni, d_gam_d[idx]);
      });
    } else {
      // Exact algebraic_sub path (1-orbital systems nocc_full == 1).
      parallel_for(dev, n_elem, [=] __device__(i64 idx) {
        const int li = static_cast<int>(idx % ni);
        const int lj = static_cast<int>(idx / ni);
        const int gi = i0 + li;
        const int gj = j0 + lj;
        const double gval = use_f32_grid ? static_cast<double>(d_gam_f[idx]) : d_gam_d[idx];
        const double ww_max = wiso_p[gi] * wiso_p[gj];
        const double g2 = gval * gval;
        const double ww_W = (g2 < ww_max) ? g2 : ww_max;
        const double sym = (gj < i_end) ? 0.5 : 1.0;
        const double coef = scale * sym * (1.0 - ww_W);
        const double dx = pts_p[4LL * gi] - pts_p[4LL * gj];
        const double dy = pts_p[4LL * gi + 1] - pts_p[4LL * gj + 1];
        const double dz = pts_p[4LL * gi + 2] - pts_p[4LL * gj + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double u = omega_lo * omega_lo * r2;
        const double v_lr = u >= ErfDivRLut::kU64 ? rsqrt(r2) : pgg_radial_lut(u, omega_lo, d_lut_d);
        if (use_f32_grid) d_gam_f[idx] = static_cast<float>(coef * v_lr);
        else d_gam_d[idx] = coef * v_lr;
      });
    }
  };

  // 5. Fast Path A: Leaf-aligned per-tile GPU Nystrom pivoted-Cholesky low-rank PGG engine (r_t ~ 85-230!).
  bool pgg_done = false;
  if (want_tile_lr && lr_tile_sz > 0 && n_act >= 4096) {
    ArenaScope sc_lr(dev.arena());
    const int kLrBlk = lr_tile_sz;  // exact uniform leaf size <= 512 (zero leaf straddling, zero partial tile!)
    const int ntiles_lr = n_act / kLrBlk;
    const int r_max_cap = std::min(kLrBlk, n_sub);
    // Build tile-pair skip table BEFORE allocating d_u_all/d_r_all so screening always has full arena room!
    const std::vector<char> skip_lr = build_skip_table(kLrBlk);
    const std::size_t free_lr = dev.arena().capacity() - dev.arena().used();
    // Reserve exact build + Ozaki + strip-eval workspace so d_u_all/d_r_all never starve Path A (fixes ISOL24 i1e OOM).
    const std::size_t bld_1tile_ws =
        2ULL * static_cast<std::size_t>(n_sub) * r_max_cap * sizeof(double) +
        (static_cast<std::size_t>(kLrBlk) * (nr + n_sub + kLrBlk + r_max_cap) +
         static_cast<std::size_t>(r_max_cap) * r_max_cap) *
            sizeof(double) +
        static_cast<std::size_t>(kLrBlk) * (static_cast<std::size_t>(nr) + n_sub) * 16ULL +
        static_cast<std::size_t>(nr) * n_sub * 10ULL +
        (96ULL << 20);
    const std::size_t eval_1strip_ws =
        (static_cast<std::size_t>(kLrBlk) * kLrBlk * 5ULL +
         static_cast<std::size_t>(r_max_cap) * (kLrBlk + n_sub) +
         static_cast<std::size_t>(n_sub) * n_sub) *
            elem_b +
        (64ULL << 20);
    const std::size_t ws_reserve = std::max<std::size_t>({384ULL << 20, bld_1tile_ws, eval_1strip_ws});
    const std::size_t bytes_per_r = static_cast<std::size_t>(kLrBlk + n_sub) * elem_b;
    // Cap r_cap tightly (~224/tile FP32, ~320/tile FP64 vs greedy 512/tile; actual alkanes ~155/tile)
    // so Path A never spikes arena_hw_grid needlessly.
    const i64 r_target_max = static_cast<i64>(ntiles_lr) * std::min(r_max_cap, use_f32_grid ? 224 : 320);
    const i64 r_cap = (free_lr > ws_reserve)
                          ? std::min<i64>(r_target_max,
                                          static_cast<i64>((free_lr - ws_reserve) / std::max<std::size_t>(bytes_per_r, 1ULL)))
                          : 0;

    if (r_cap >= static_cast<i64>(ntiles_lr) * 64) {
      float* d_u_all_f = use_f32_grid ? dev.arena().alloc<float>(r_cap * kLrBlk) : nullptr;
      float* d_r_all_f = use_f32_grid ? dev.arena().alloc<float>(r_cap * n_sub) : nullptr;
      double* d_u_all_d = !use_f32_grid ? dev.arena().alloc<double>(r_cap * kLrBlk) : nullptr;
      double* d_r_all_d = !use_f32_grid ? dev.arena().alloc<double>(r_cap * n_sub) : nullptr;

      std::vector<int> h_rk(ntiles_lr, 0);
      std::vector<i64> h_u_off(ntiles_lr, 0);
      std::vector<i64> h_r_off(ntiles_lr, 0);
      i64 u_off = 0, r_off = 0;
      int max_ri = 0;
      bool lr_ok = true;

      {
        ArenaScope sc_lr_bld(dev.arena());
        const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
        const std::size_t fixed_ws =
            2ULL * static_cast<std::size_t>(n_sub) * r_max_cap * sizeof(double) +
            static_cast<std::size_t>(nr) * n_sub * 10ULL + (48ULL << 20);
        const std::size_t per_tile_ws =
            (static_cast<std::size_t>(kLrBlk) * (nr + n_sub + kLrBlk + r_max_cap) +
             static_cast<std::size_t>(r_max_cap) * r_max_cap) *
                sizeof(double) +
            static_cast<std::size_t>(kLrBlk) * (static_cast<std::size_t>(nr) + n_sub) * 10ULL;
        const std::size_t avail_bt = (free_b > fixed_ws) ? ((free_b - fixed_ws) * 2 / 3) : per_tile_ws;
        // Keep tile batches spatially tight (<=8 leaves = 4096 pts on large bases) so raw auxiliary
        // basis columns chi(g, p) stay ~80% zero per batch for exact sparse-column GEMM compression!
        const int bt_cap = (nr >= 1536) ? 8 : 32;
        const int bt = std::max(1, std::min(bt_cap, static_cast<int>(avail_bt / std::max<std::size_t>(per_tile_ws, 1ULL))));
        const int nb_max = bt * kLrBlk;
        double* d_chi_blk = dev.arena().alloc<double>(static_cast<i64>(nb_max) * nr);
        double* d_a_blk = dev.arena().alloc<double>(static_cast<i64>(nb_max) * n_sub);
        double* d_g_blk = dev.arena().alloc<double>(static_cast<i64>(bt) * kLrBlk * kLrBlk);
        double* d_l_blk = dev.arena().alloc<double>(static_cast<i64>(bt) * kLrBlk * r_max_cap);
        double* d_w_blk = dev.arena().alloc<double>(static_cast<i64>(bt) * r_max_cap * r_max_cap);
        double* d_apiv_t = dev.arena().alloc<double>(static_cast<i64>(n_sub) * r_max_cap);
        double* d_rt_tmp = dev.arena().alloc<double>(static_cast<i64>(n_sub) * r_max_cap);
        int* d_ni_blk = dev.arena().alloc<int>(bt);
        int* d_piv_blk = dev.arena().alloc<int>(static_cast<i64>(bt) * r_max_cap);
        int* d_rk_blk = dev.arena().alloc<int>(bt);
        unsigned char* d_col_act = dev.arena().alloc<unsigned char>(nr);
        int* d_act_idx = dev.arena().alloc<int>(nr);
        std::vector<unsigned char> h_col_act(nr, 0);
        std::vector<int> h_act_idx;
        h_act_idx.reserve(nr);
        std::vector<int> h_ni_blk(bt, kLrBlk), h_rk_blk(bt);
        dev.upload(d_ni_blk, h_ni_blk.data(), static_cast<std::size_t>(bt) * sizeof(int));
        const double tol2 = use_f32_grid ? 4.0e-10 : 1.0e-13;  // tol = 2e-5 (f32) / 3.16e-7 (f64)
        const int a_oz = use_f32_grid ? 5 : ozaki_slices;      // 5 slices (~3e-11) -> ~8e-9 on A (1000x below tol)
        const int g_oz = use_f32_grid ? 5 : ozaki_slices;      // 5 slices (~3e-11) keeps G_t >10x cleaner than tol2

        for (int t0 = 0; t0 < ntiles_lr && lr_ok; t0 += bt) {
          const int bcur = std::min(bt, ntiles_lr - t0);
          const int g_start = t0 * kLrBlk;
          const int nb = bcur * kLrBlk;
          eval_basis_val(dev, aux, d_aux_sph, aux_cart, pts_p + 4LL * g_start, nb, d_chi_blk, /*scale_by_w=*/true);
          bool chi_comp_done = false;
          if (nr >= 1024) {
            chi_col_active_kernel<<<static_cast<unsigned>(nr), 256, 0, dev.stream()>>>(nb, nr, d_chi_blk, 1e-12,
                                                                                       d_col_act);
            LDFT_CUDA(gpuGetLastError());
            dev.download(h_col_act.data(), d_col_act, static_cast<std::size_t>(nr));
            h_act_idx.clear();
            for (int p = 0; p < nr; ++p) {
              if (h_col_act[p]) h_act_idx.push_back(p);
            }
            const int nr_act = static_cast<int>(h_act_idx.size());
            if (nr_act == 0) {
              dev.zero(d_a_blk, static_cast<std::size_t>(nb) * n_sub * sizeof(double));
              chi_comp_done = true;
            } else if (nr_act < (nr * 75) / 100) {
              const std::size_t comp_bytes =
                  (static_cast<std::size_t>(nb) * nr_act + static_cast<std::size_t>(nr_act) * n_sub) * sizeof(double) +
                  static_cast<std::size_t>(nb + n_sub) * nr_act * 10ULL + (32ULL << 20);
              if (comp_bytes <= dev.arena().capacity() - dev.arena().used()) {
                ArenaScope sc_cc(dev.arena());
                dev.upload(d_act_idx, h_act_idx.data(), static_cast<std::size_t>(nr_act) * sizeof(int));
                double* d_chi_act = dev.arena().alloc<double>(static_cast<i64>(nb) * nr_act);
                double* d_proj_act = dev.arena().alloc<double>(static_cast<i64>(nr_act) * n_sub);
                parallel_for(dev, static_cast<i64>(nb) * nr_act, [=] __device__(i64 idx) {
                  const int g = static_cast<int>(idx % nb);
                  const int c = static_cast<int>(idx / nb);
                  d_chi_act[idx] = d_chi_blk[g + static_cast<i64>(d_act_idx[c]) * nb];
                });
                parallel_for(dev, static_cast<i64>(nr_act) * n_sub, [=] __device__(i64 idx) {
                  const int c = static_cast<int>(idx % nr_act);
                  const int q = static_cast<int>(idx / nr_act);
                  d_proj_act[idx] = d_proj[d_act_idx[c] + static_cast<i64>(q) * nr];
                });
                dgemm_dispatch(dev, 'N', 'N', nb, n_sub, nr_act, 1.0, d_chi_act, nb, d_proj_act, nr_act, 0.0, d_a_blk,
                               nb, a_oz);
                chi_comp_done = true;
              }
            }
          }
          if (!chi_comp_done) {
            dgemm_dispatch(dev, 'N', 'N', nb, n_sub, nr, 1.0, d_chi_blk, nb, d_proj, nr, 0.0, d_a_blk, nb, a_oz);
          }

          for (int k = 0; k < bcur; ++k) {
            const double* ak = d_a_blk + static_cast<i64>(k) * kLrBlk;
            dgemm_dispatch(dev, 'N', 'T', kLrBlk, kLrBlk, n_sub, 1.0, ak, nb, ak, nb, 0.0,
                           d_g_blk + static_cast<i64>(k) * kLrBlk * kLrBlk, kLrBlk, g_oz);
          }
          tile_piv_chol_nystrom_kernel<<<static_cast<unsigned>(bcur), 256, 0, dev.stream()>>>(
              d_g_blk, kLrBlk, d_ni_blk, r_max_cap, tol2, d_l_blk, d_w_blk, d_piv_blk, d_rk_blk);
          LDFT_CUDA(gpuGetLastError());
          dev.download(h_rk_blk.data(), d_rk_blk, static_cast<std::size_t>(bcur) * sizeof(int));

          for (int k = 0; k < bcur; ++k) {
            const int t = t0 + k;
            const int rk = h_rk_blk[k];
            if (r_off + rk > r_cap) {
              lr_ok = false;
              break;
            }
            h_rk[t] = rk;
            h_u_off[t] = u_off;
            h_r_off[t] = r_off;
            if (rk > max_ri) max_ri = rk;
            if (rk > 0) {
              const double* lk_src = d_l_blk + static_cast<i64>(k) * kLrBlk * r_max_cap;
              const double* wk_src = d_w_blk + static_cast<i64>(k) * r_max_cap * r_max_cap;
              const int* piv_k = d_piv_blk + static_cast<i64>(k) * r_max_cap;
              const double* ak = d_a_blk + static_cast<i64>(k) * kLrBlk;
              // Pack L_t (kLrBlk x rk) into d_u_all.
              if (use_f32_grid) {
                float* u_dst = d_u_all_f + u_off;
                parallel_for(dev, static_cast<i64>(kLrBlk) * rk, [=] __device__(i64 idx) {
                  u_dst[idx] = static_cast<float>(lk_src[idx]);
                });
              } else {
                dev.copy(d_u_all_d + u_off, lk_src,
                         static_cast<std::size_t>(kLrBlk) * static_cast<std::size_t>(rk) * sizeof(double));
              }
              // Gather A_t[I, :]^T (n_sub x rk) and compute Q_{R,t}^T = A_t[I, :]^T @ W_t^T (5-slice Ozaki for f32 grid).
              parallel_for(dev, static_cast<i64>(n_sub) * rk, [=] __device__(i64 idx) {
                const int p = static_cast<int>(idx % n_sub);
                const int c = static_cast<int>(idx / n_sub);
                d_apiv_t[idx] = ak[piv_k[c] + static_cast<i64>(p) * nb];
              });
              dgemm_dispatch(dev, 'N', 'T', n_sub, rk, rk, 1.0, d_apiv_t, n_sub, wk_src, r_max_cap, 0.0, d_rt_tmp, n_sub,
                             a_oz);
              if (use_f32_grid) {
                float* r_dst = d_r_all_f + r_off * n_sub;
                parallel_for(dev, static_cast<i64>(n_sub) * rk, [=] __device__(i64 idx) {
                  r_dst[idx] = static_cast<float>(d_rt_tmp[idx]);
                });
              } else {
                dev.copy(d_r_all_d + r_off * n_sub, d_rt_tmp,
                         static_cast<std::size_t>(n_sub) * static_cast<std::size_t>(rk) * sizeof(double));
              }
              u_off += static_cast<i64>(kLrBlk) * rk;
              r_off += rk;
            }
          }
        }
      }

      if (lr_ok && max_ri > 0) {
        int max_strip_tiles = std::max(1, std::min(32, (use_f32_grid ? 8192 : 4096) / kLrBlk));
        const std::size_t free_eval = dev.arena().capacity() - dev.arena().used();
        const std::size_t meta_bytes = static_cast<std::size_t>(ntiles_lr) * (sizeof(int) + 2ULL * sizeof(i64)) + 4096ULL;
        const std::size_t fixed_eval_b =
            meta_bytes + (static_cast<std::size_t>(max_ri) * n_sub + (use_f32_grid ? static_cast<std::size_t>(nsub2) : 0ULL)) * elem_b +
            (use_f32_grid ? (16ULL << 20) : (64ULL << 20));
        auto strip_eval_bytes = [&](int st, int mrs) -> std::size_t {
          const std::size_t pad_e = static_cast<std::size_t>(st) * kLrBlk * max_ri;
          const std::size_t gam_e = static_cast<std::size_t>(kLrBlk) * st * kLrBlk;
          const std::size_t tm_e = static_cast<std::size_t>(kLrBlk + max_ri) * mrs;
          return fixed_eval_b + (gam_e + 2ULL * pad_e + tm_e) * elem_b;
        };
        int max_r_strip = 1;
        while (max_strip_tiles >= 1) {
          max_r_strip = 0;
          for (int t = 0; t < ntiles_lr; ++t) {
            int rs = 0;
            for (int k = 0; k < max_strip_tiles && (t + k) < ntiles_lr; ++k) rs += h_rk[t + k];
            if (rs > max_r_strip) max_r_strip = rs;
          }
          max_r_strip = std::max(max_r_strip, 1);
          if (strip_eval_bytes(max_strip_tiles, max_r_strip) <= free_eval) break;
          max_strip_tiles /= 2;
        }
        if (max_strip_tiles < 1) {
          lr_ok = false;
        }
        if (lr_ok) {
        const int max_strip = max_strip_tiles * kLrBlk;

        int* d_rk_meta = dev.arena().alloc<int>(ntiles_lr);
        i64* d_uoff_meta = dev.arena().alloc<i64>(ntiles_lr);
        i64* d_roff_meta = dev.arena().alloc<i64>(ntiles_lr);
        dev.upload(d_rk_meta, h_rk.data(), static_cast<std::size_t>(ntiles_lr) * sizeof(int));
        dev.upload(d_uoff_meta, h_u_off.data(), static_cast<std::size_t>(ntiles_lr) * sizeof(i64));
        dev.upload(d_roff_meta, h_r_off.data(), static_cast<std::size_t>(ntiles_lr) * sizeof(i64));

        const i64 pad_strip_elems = static_cast<i64>(max_strip_tiles) * kLrBlk * max_ri;
        float* d_gam_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(kLrBlk) * max_strip) : nullptr;
        double* d_gam_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(kLrBlk) * max_strip) : nullptr;
        float* d_l_strip_f = use_f32_grid ? dev.arena().alloc<float>(pad_strip_elems) : nullptr;
        double* d_l_strip_d = !use_f32_grid ? dev.arena().alloc<double>(pad_strip_elems) : nullptr;
        float* d_t_pad_f = use_f32_grid ? dev.arena().alloc<float>(pad_strip_elems) : nullptr;
        double* d_t_pad_d = !use_f32_grid ? dev.arena().alloc<double>(pad_strip_elems) : nullptr;
        float* d_t_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(kLrBlk) * max_r_strip) : nullptr;
        double* d_t_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(kLrBlk) * max_r_strip) : nullptr;
        float* d_m_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(max_ri) * max_r_strip) : nullptr;
        double* d_m_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(max_ri) * max_r_strip) : nullptr;
        float* d_h_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(max_ri) * n_sub) : nullptr;
        double* d_h_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(max_ri) * n_sub) : nullptr;
        float* d_acc_f = use_f32_grid ? dev.arena().alloc<float>(nsub2) : nullptr;

        for (int ti = 0; ti < ntiles_lr; ++ti) {
          const int ri = h_rk[ti];
          if (ri <= 0) continue;
          const int i0 = ti * kLrBlk;
          bool row_has_work = false;
          int tj = ti;
          while (tj < ntiles_lr) {
            if (skip_lr[static_cast<std::size_t>(ti) * ntiles_lr + tj] || h_rk[tj] <= 0) {
              ++tj;
              continue;
            }
            const int tj_start = tj;
            const int j0 = tj_start * kLrBlk;
            int r_strip = h_rk[tj];
            ++tj;
            while (tj < ntiles_lr && (tj - tj_start) < max_strip_tiles) {
              if (skip_lr[static_cast<std::size_t>(ti) * ntiles_lr + tj] || h_rk[tj] <= 0) break;
              if (r_strip + h_rk[tj] > max_r_strip) break;
              r_strip += h_rk[tj];
              ++tj;
            }
            const int tj_end = tj;
            const int n_st = tj_end - tj_start;
            const int nj_strip = n_st * kLrBlk;
            const i64 r0_strip = h_r_off[tj_start];

            eval_ker_strip(i0, kLrBlk, j0, nj_strip, d_gam_f, d_gam_d);

            int r_st_max = 0;
            for (int s = 0; s < n_st; ++s) {
              if (h_rk[tj_start + s] > r_st_max) r_st_max = h_rk[tj_start + s];
            }
            const i64 stride_l = static_cast<i64>(kLrBlk) * r_st_max;
            const i64 stride_k = static_cast<i64>(kLrBlk) * kLrBlk;

            if (use_f32_grid) {
              // Step 1: ONE strided-batched GEMM across all n_st uniform leaves in the strip!
              parallel_for(dev, static_cast<i64>(n_st) * stride_l, [=] __device__(i64 gid) {
                const int s = static_cast<int>(gid / stride_l);
                const i64 loc = gid - static_cast<i64>(s) * stride_l;
                const int c = static_cast<int>(loc / kLrBlk);
                const int t = tj_start + s;
                d_l_strip_f[gid] = (c < d_rk_meta[t]) ? d_u_all_f[d_uoff_meta[t] + loc] : 0.0f;
              });
              gemm_batched(dev, 'N', 'N', kLrBlk, r_st_max, kLrBlk, 1.0f, d_gam_f, kLrBlk, stride_k,
                           d_l_strip_f, kLrBlk, stride_l, 0.0f, d_t_pad_f, kLrBlk, stride_l, n_st);
              parallel_for(dev, static_cast<i64>(n_st) * stride_l, [=] __device__(i64 gid) {
                const int s = static_cast<int>(gid / stride_l);
                const i64 loc = gid - static_cast<i64>(s) * stride_l;
                const int c = static_cast<int>(loc / kLrBlk);
                const int t = tj_start + s;
                if (c < d_rk_meta[t]) {
                  d_t_f[(d_roff_meta[t] - r0_strip) * kLrBlk + loc] = d_t_pad_f[gid];
                }
              });
              // Step 2: M_strip (ri x r_strip) = L_i^T @ T_strip.
              const float* ui = d_u_all_f + h_u_off[ti];
              gemm_batched(dev, 'T', 'N', ri, r_strip, kLrBlk, 1.0f, ui, kLrBlk, 0, d_t_f, kLrBlk, 0, 0.0f,
                           d_m_f, ri, 0, 1);
              // Step 3: H_i (ri x n_sub) += M_strip @ (Q_{R,strip}^T)^T.
              const float* rstrip_t = d_r_all_f + r0_strip * n_sub;
              const float beta_f = row_has_work ? 1.0f : 0.0f;
              gemm_batched(dev, 'N', 'T', ri, n_sub, r_strip, 1.0f, d_m_f, ri, 0, rstrip_t, n_sub,
                           0, beta_f, d_h_f, ri, 0, 1);
            } else {
              if (ozaki_slices >= 2 && ozaki_slices <= 9 && ozaki_enabled(dev)) {
                for (int s = 0; s < n_st; ++s) {
                  const int t = tj_start + s;
                  dgemm_dispatch(dev, 'N', 'N', kLrBlk, h_rk[t], kLrBlk, 1.0, d_gam_d + s * stride_k, kLrBlk,
                                 d_u_all_d + h_u_off[t], kLrBlk, 0.0, d_t_d + (h_r_off[t] - r0_strip) * kLrBlk, kLrBlk,
                                 ozaki_slices);
                }
              } else {
                parallel_for(dev, static_cast<i64>(n_st) * stride_l, [=] __device__(i64 gid) {
                  const int s = static_cast<int>(gid / stride_l);
                  const i64 loc = gid - static_cast<i64>(s) * stride_l;
                  const int c = static_cast<int>(loc / kLrBlk);
                  const int t = tj_start + s;
                  d_l_strip_d[gid] = (c < d_rk_meta[t]) ? d_u_all_d[d_uoff_meta[t] + loc] : 0.0;
                });
                gemm_batched(dev, 'N', 'N', kLrBlk, r_st_max, kLrBlk, 1.0, d_gam_d, kLrBlk, stride_k, d_l_strip_d,
                             kLrBlk, stride_l, 0.0, d_t_pad_d, kLrBlk, stride_l, n_st);
                parallel_for(dev, static_cast<i64>(n_st) * stride_l, [=] __device__(i64 gid) {
                  const int s = static_cast<int>(gid / stride_l);
                  const i64 loc = gid - static_cast<i64>(s) * stride_l;
                  const int c = static_cast<int>(loc / kLrBlk);
                  const int t = tj_start + s;
                  if (c < d_rk_meta[t]) {
                    d_t_d[(d_roff_meta[t] - r0_strip) * kLrBlk + loc] = d_t_pad_d[gid];
                  }
                });
              }
              const double* ui = d_u_all_d + h_u_off[ti];
              dgemm_dispatch(dev, 'T', 'N', ri, r_strip, kLrBlk, 1.0, ui, kLrBlk, d_t_d, kLrBlk, 0.0, d_m_d, ri,
                             ozaki_slices);
              const double* rstrip_t = d_r_all_d + r0_strip * n_sub;
              const double beta_d = row_has_work ? 1.0 : 0.0;
              dgemm_dispatch(dev, 'N', 'T', ri, n_sub, r_strip, 1.0, d_m_d, ri, rstrip_t, n_sub, beta_d, d_h_d, ri,
                             ozaki_slices);
            }
            row_has_work = true;
          }

          if (row_has_work) {
            if (use_f32_grid) {
              const float* ri_t = d_r_all_f + h_r_off[ti] * n_sub;
              gemm_batched(dev, 'N', 'N', n_sub, n_sub, ri, 1.0f, ri_t, n_sub, 0, d_h_f, ri, 0,
                           0.0f, d_acc_f, n_sub, 0, 1);
              parallel_for(dev, nsub2, [=] __device__(i64 idx) { d_pgg_sub[idx] += static_cast<double>(d_acc_f[idx]); });
            } else {
              const double* ri_t = d_r_all_d + h_r_off[ti] * n_sub;
              dgemm_dispatch(dev, 'N', 'N', n_sub, n_sub, ri, 1.0, ri_t, n_sub, d_h_d, ri, 1.0, d_pgg_sub, n_sub,
                             ozaki_slices);
            }
          }
        }
        pgg_done = true;
        if (pgg_stats) {
          pgg_stats->method = 1;
          pgg_stats->n_act = std::max(pgg_stats->n_act, n_act);
          pgg_stats->r_used = std::max(pgg_stats->r_used, static_cast<int>(r_off));
          pgg_stats->r_cap = std::max(pgg_stats->r_cap, static_cast<int>(r_cap));
        }
        }
      }
    }
  }

  // 6. Fast Path B (small/medium bases n_sub <= 1536, algebraic_sub, or ultra-low-VRAM slab fallback):
  //    Unified strip-batched hoisted O(n_act^2) PGG tile-slab kernel (ZERO GPU->CPU syncs!).
  if (!pgg_done) {
    const int blk = use_f32_grid ? 512 : 1024;
    const int ntiles = (n_act + blk - 1) / blk;
    if (!cache_a) {
      const std::size_t a_bytes_post = static_cast<std::size_t>(n_act) * n_sub * elem_b;
      const std::size_t free_post = dev.arena().capacity() - dev.arena().used();
      if (a_bytes_post + kCacheHeadroomBytes < free_post) {
        cache_a = true;
        d_a_all_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(n_act) * n_sub) : nullptr;
        d_a_all_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(n_act) * n_sub) : nullptr;
        build_a_range(0, n_act, d_a_all_f, d_a_all_d);
      }
    }
    const std::vector<char> skip_pair = build_skip_table(blk);
    const int max_strip = use_f32_grid ? 4096 : kPggStrip;
    const bool small_fp64 = !use_f32_grid && !algebraic_sub && nocc_full > 1 && nocc_full <= kPggValidatedOcc;
    float* d_gam_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk) * max_strip) : nullptr;
    double* d_gam_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(blk) * max_strip) : nullptr;
    float* d_row_acc_f = use_f32_grid ? dev.arena().alloc<float>(static_cast<i64>(blk) * n_sub) : nullptr;
    double* d_row_acc_d = !use_f32_grid ? dev.arena().alloc<double>(static_cast<i64>(blk) * n_sub) : nullptr;
    float* d_acc_f = use_f32_grid ? dev.arena().alloc<float>(nsub2) : nullptr;

    auto run_slab_pair = [&](int si0, int si1, int gi_base, int n_si, const float* a_si_f, const double* a_si_d,
                             int sj0, int sj1, int gj_base, int n_sj, const float* a_sj_f, const double* a_sj_d) {
      for (int ti = si0; ti < si1; ++ti) {
        const int i0 = ti * blk;
        const int ni = std::min(blk, n_act - i0);
        bool row_has_work = false;
        int tj = std::max(ti, sj0);
        while (tj < sj1) {
          if (!algebraic_sub && skip_pair[static_cast<std::size_t>(ti) * ntiles + tj]) {
            ++tj;
            continue;
          }
          const int tj_start = tj;
          const int j0 = tj_start * blk;
          int nj_strip = std::min(blk, n_act - j0);
          ++tj;
          while (tj < sj1) {
            if (!algebraic_sub && skip_pair[static_cast<std::size_t>(ti) * ntiles + tj]) break;
            const int nj_next = std::min(blk, n_act - tj * blk);
            if (nj_strip + nj_next > max_strip) break;
            nj_strip += nj_next;
            ++tj;
          }

          if (small_fp64) {
            const auto a = pgg_strip(i0, ni, j0, nj_strip);
            if (ozaki_generated_left(dev, ni, n_sub, nj_strip, pgg_generate_strip, &a, a_sj_d + (j0 - gj_base),
                                     n_sj, row_has_work ? 1.0 : 0.0, d_row_acc_d, ni, ozaki_slices)) {
              row_has_work = true;
              continue;
            }
            parallel_for(dev, static_cast<i64>(ni) * nj_strip, [=] __device__(i64 idx) {
              d_gam_d[idx] = a.eval(static_cast<int>(idx) % ni, static_cast<int>(idx) / ni);
            });
          } else {
            eval_ker_strip(i0, ni, j0, nj_strip, d_gam_f, d_gam_d);
          }

          if (use_f32_grid) {
            const float beta_f = row_has_work ? 1.0f : 0.0f;
            gemm_batched(dev, 'N', 'N', ni, n_sub, nj_strip, 1.0f, d_gam_f, ni, 0, a_sj_f + (j0 - gj_base), n_sj, 0,
                         beta_f, d_row_acc_f, ni, 0, 1);
          } else {
            const double beta_d = row_has_work ? 1.0 : 0.0;
            dgemm_dispatch(dev, 'N', 'N', ni, n_sub, nj_strip, 1.0, d_gam_d, ni, a_sj_d + (j0 - gj_base), n_sj, beta_d,
                           d_row_acc_d, ni, ozaki_slices);
          }
          row_has_work = true;
        }

        if (row_has_work) {
          if (use_f32_grid) {
            gemm_batched(dev, 'T', 'N', n_sub, n_sub, ni, 1.0f, a_si_f + (i0 - gi_base), n_si, 0, d_row_acc_f, ni, 0,
                         0.0f, d_acc_f, n_sub, 0, 1);
            parallel_for(dev, nsub2, [=] __device__(i64 idx) { d_pgg_sub[idx] += static_cast<double>(d_acc_f[idx]); });
          } else {
            dgemm_dispatch(dev, 'T', 'N', n_sub, n_sub, ni, 1.0, a_si_d + (i0 - gi_base), n_si, d_row_acc_d, ni, 1.0,
                           d_pgg_sub, n_sub, ozaki_slices);
          }
        }
      }
    };

    if (cache_a) {
      run_slab_pair(0, ntiles, 0, n_act, d_a_all_f, d_a_all_d, 0, ntiles, 0, n_act, d_a_all_f, d_a_all_d);
    } else {
      const std::size_t rem_b = dev.arena().capacity() - dev.arena().used();
      const std::size_t tile_bytes = static_cast<std::size_t>(blk) * n_sub * elem_b;
      const std::size_t bld_reserve = std::min<std::size_t>(rem_b / 3, 192ULL << 20);
      const std::size_t slab_budget = (rem_b > bld_reserve) ? ((rem_b - bld_reserve) / 2) : tile_bytes;
      const int slab_tiles = std::max(1, std::min(ntiles, static_cast<int>(slab_budget / std::max<std::size_t>(tile_bytes, 1ULL))));
      const i64 max_slab_rows = std::min<i64>(static_cast<i64>(slab_tiles) * blk, n_act);
      float* d_a_si_f = use_f32_grid ? dev.arena().alloc<float>(max_slab_rows * n_sub) : nullptr;
      float* d_a_sj_f = use_f32_grid ? dev.arena().alloc<float>(max_slab_rows * n_sub) : nullptr;
      double* d_a_si_d = !use_f32_grid ? dev.arena().alloc<double>(max_slab_rows * n_sub) : nullptr;
      double* d_a_sj_d = !use_f32_grid ? dev.arena().alloc<double>(max_slab_rows * n_sub) : nullptr;

      for (int si0 = 0; si0 < ntiles; si0 += slab_tiles) {
        const int si1 = std::min(ntiles, si0 + slab_tiles);
        bool si_active = false;
        for (int ti = si0; ti < si1 && !si_active; ++ti) {
          for (int tj = ti; tj < ntiles; ++tj) {
            if (algebraic_sub || !skip_pair[static_cast<std::size_t>(ti) * ntiles + tj]) {
              si_active = true;
              break;
            }
          }
        }
        if (!si_active) continue;

        const int gi_base = si0 * blk;
        const int n_si = std::min(si1 * blk, n_act) - gi_base;
        build_a_range(gi_base, n_si, d_a_si_f, d_a_si_d);

        for (int sj0 = si0; sj0 < ntiles; sj0 += slab_tiles) {
          const int sj1 = std::min(ntiles, sj0 + slab_tiles);
          bool pair_active = false;
          for (int ti = si0; ti < si1 && !pair_active; ++ti) {
            for (int tj = std::max(ti, sj0); tj < sj1; ++tj) {
              if (algebraic_sub || !skip_pair[static_cast<std::size_t>(ti) * ntiles + tj]) {
                pair_active = true;
                break;
              }
            }
          }
          if (!pair_active) continue;

          const int gj_base = sj0 * blk;
          const int n_sj = std::min(sj1 * blk, n_act) - gj_base;
          const bool same_slab = (sj0 == si0);
          if (!same_slab) build_a_range(gj_base, n_sj, d_a_sj_f, d_a_sj_d);
          run_slab_pair(si0, si1, gi_base, n_si, d_a_si_f, d_a_si_d, sj0, sj1, gj_base, n_sj,
                        same_slab ? d_a_si_f : d_a_sj_f, same_slab ? d_a_si_d : d_a_sj_d);
        }
      }
    }
    if (pgg_stats) {
      pgg_stats->method = cache_a ? 2 : 3;
      pgg_stats->n_act = std::max(pgg_stats->n_act, n_act);
    }
  }

  // Symmetrize d_pgg_sub <- d_pgg_sub + d_pgg_sub^T (diagonal tiles had factor 0.5, off-diagonal had 1.0).
  parallel_for(dev, nsub2, [=] __device__(i64 idx) {
    const int p = static_cast<int>(idx % n_sub);
    const int q = static_cast<int>(idx / n_sub);
    if (p < q) {
      const double s = d_pgg_sub[p + static_cast<i64>(q) * n_sub] + d_pgg_sub[q + static_cast<i64>(p) * n_sub];
      d_pgg_sub[p + static_cast<i64>(q) * n_sub] = s;
      d_pgg_sub[q + static_cast<i64>(p) * n_sub] = s;
    } else if (p == q) {
      d_pgg_sub[p + static_cast<i64>(p) * n_sub] *= 2.0;
    }
  });
  if (pgg_stats) {
    dev.sync();
    pgg_stats->t_eval += elapsed_s(t0_pgg);
  }
}

// Accumulate local-only symmetric projected matrix F_loc_sub (n_sub x n_sub).
void build_loc_only_aux(Device& dev, const GtoDf::DevBasis& aux, const int* d_aux_sph, bool aux_cart,
                        const double* d_proj, int n_sub, const double* d_pts, int npoints, const double* d_diag_loc,
                        double* d_floc_sub, int ozaki_slices) {
  const int nr = aux.nsph;
  const i64 nsub2 = static_cast<i64>(n_sub) * n_sub;
  dev.zero(d_floc_sub, static_cast<std::size_t>(nsub2) * sizeof(double));
  const int blk = std::min(npoints, 2048);
  ArenaScope sc(dev.arena());
  double* d_chi = dev.arena().alloc<double>(static_cast<i64>(blk) * nr);
  double* d_a = dev.arena().alloc<double>(static_cast<i64>(blk) * n_sub);
  double* d_wa = dev.arena().alloc<double>(static_cast<i64>(blk) * n_sub);
  for (int g0 = 0; g0 < npoints; g0 += blk) {
    const int nb = std::min(blk, npoints - g0);
    eval_basis_val(dev, aux, d_aux_sph, aux_cart, d_pts + 4LL * g0, nb, d_chi);
    gemm_f64(dev, 'N', 'N', nb, n_sub, nr, 1.0, d_chi, nb, d_proj, nr, 0.0, d_a, nb);
    parallel_for(dev, static_cast<i64>(nb) * n_sub, [=] __device__(i64 idx) {
      const int g = static_cast<int>(idx % nb);
      d_wa[idx] = d_pts[4LL * (g0 + g) + 3] * d_diag_loc[g0 + g] * d_a[idx];
    });
    dgemm_dispatch(dev, 'T', 'N', n_sub, n_sub, nb, 1.0, d_a, nb, d_wa, nb, 1.0, d_floc_sub, n_sub, ozaki_slices);
  }
}

// Reusable UKS Dyson kernel builder shared between ri_v7_corr_uks and thc_v7_corr_uks.
void build_v7_dyson_kernels_uks(const GtoDf& df_j, const double* d_coa, int nocca_full, bool has_a,
                                const double* d_cob, int noccb_full, bool has_b, const double* points, int npoints,
                                double omega_lo, int fxc_mode, double pgg_rho_cut, int ozaki_slices,
                                const double* d_v_lo, double* d_kaa, double* d_kbb, double* d_kab,
                                PggStats* pgg_stats = nullptr) {
  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int ne = df_j.naux();
  const i64 ne2 = static_cast<i64>(ne) * ne;

  const bool pure_pgg = (fxc_mode == kDysonIsoPgg || fxc_mode == kDysonFullPgg);
  const bool need_loc = (fxc_mode == kDysonIsoPggUeg || fxc_mode == kDysonIsoPggUegCs1);
  const bool need_sig = (fxc_mode == kDysonIsoPggUegCs1);
  const bool grid_a = has_a && (fxc_mode != kDysonDrpa) && !(pure_pgg && nocca_full == 1);
  const bool grid_b = has_b && (fxc_mode != kDysonDrpa) && !(pure_pgg && noccb_full == 1);

  if (fxc_mode == kDysonDrpa) {
    if (has_a) parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kaa[idx] = d_v_lo[idx]; });
    if (has_b) parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kbb[idx] = d_v_lo[idx]; });
    if (has_a && has_b) parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kab[idx] = d_v_lo[idx]; });
    return;
  }

  if (has_a && pure_pgg && nocca_full == 1) dev.zero(d_kaa, static_cast<std::size_t>(ne2) * sizeof(double));
  if (has_b && pure_pgg && noccb_full == 1) dev.zero(d_kbb, static_cast<std::size_t>(ne2) * sizeof(double));
  if (has_a && has_b && !need_loc) {
    parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kab[idx] = d_v_lo[idx]; });
  }
  if (!(grid_a || grid_b || (has_a && has_b && need_loc))) return;

  ArenaScope sc_grid(dev.arena());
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

  const bool stage_phi_host = (ozaki_slices == -1);
  std::vector<float> h_phia_f, h_phib_f;
  double* d_phia = nullptr;
  double* d_phib = nullptr;
  if (stage_phi_host) {
    if (nocca_full > 0) h_phia_f.resize(static_cast<std::size_t>(npoints) * nocca_full);
    if (noccb_full > 0) h_phib_f.resize(static_cast<std::size_t>(npoints) * noccb_full);
  } else {
    d_phia = nocca_full > 0 ? dev.arena().alloc<double>(static_cast<i64>(npoints) * nocca_full) : nullptr;
    d_phib = noccb_full > 0 ? dev.arena().alloc<double>(static_cast<i64>(npoints) * noccb_full) : nullptr;
  }
  double* d_ra = dev.arena().alloc<double>(npoints);
  double* d_rb = dev.arena().alloc<double>(npoints);
  double* d_wa = dev.arena().alloc<double>(npoints);
  double* d_wb = dev.arena().alloc<double>(npoints);
  double* d_siga = need_sig ? dev.arena().alloc<double>(npoints) : nullptr;
  double* d_sigb = need_sig ? dev.arena().alloc<double>(npoints) : nullptr;
  double* d_diag = need_loc ? dev.arena().alloc<double>(npoints) : nullptr;
  build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts, npoints, d_coa, nocca_full, d_phia, d_ra,
                  d_wa, d_siga, ozaki_slices, h_phia_f.empty() ? nullptr : h_phia_f.data());
  build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts, npoints, d_cob, noccb_full, d_phib, d_rb,
                  d_wb, d_sigb, ozaki_slices, h_phib_f.empty() ? nullptr : h_phib_f.data());

  if (fxc_mode == kDysonFullPgg) {
    parallel_for(dev, npoints, [=] __device__(i64 g) {
      d_wa[g] = 1.0;
      d_wb[g] = 1.0;
    });
  }

  double* d_floc_aux = need_loc ? dev.arena().alloc<double>(ne2) : nullptr;

  auto eval_loc_diag = [&](const double* d_w1, const double* d_w2) {
    const bool damp_cs1 = (fxc_mode == kDysonIsoPggUegCs1);
    parallel_for(dev, npoints, [=] __device__(i64 g) {
      const double rt = d_ra[g] + d_rb[g];
      double fval = fxc_lr_ueg_eval(rt, omega_lo);
      if (damp_cs1 && rt > 1e-14) {
        constexpr double kKfC = 3.0936677262801359310;
        const double kf = kKfC * cbrt(rt);
        const double st = 2.0 * (d_siga[g] + d_sigb[g]);
        const double s2 = st / fmax(4.0 * kf * kf * rt * rt, 1e-300);
        const double inv = 1.0 / (1.0 + s2);
        fval *= inv * inv;
      }
      d_diag[g] = (1.0 - d_w1[g] * d_w2[g]) * fval;
    });
  };

  if (has_a && has_b && need_loc) {
    eval_loc_diag(d_wa, d_wb);
    build_loc_only_aux(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, df_j.fitting_w(), ne, d_pts, npoints, d_diag,
                       d_kab, ozaki_slices);
    parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kab[idx] += d_v_lo[idx]; });
    symmetrize_inplace(dev, ne, d_kab);
  }
  if (grid_a) {
    const bool alg_a = (nocca_full == 1);
    if (need_loc) eval_loc_diag(d_wa, d_wa);
    if (!alg_a && pgg_rho_cut > 0.0) {
      const double rc2 = pgg_rho_cut * pgg_rho_cut;
      parallel_for(dev, npoints, [=] __device__(i64 g) {
        const double r = d_ra[g];
        const double r2 = r * r;
        d_wa[g] *= (r2 > 0.0) ? (r2 / (r2 + rc2)) : 0.0;
      });
    }
    build_pgg_and_loc_aux(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, df_j.fitting_w(), ne, sorted_pts.data(),
                          d_pts, npoints, d_phia, nocca_full, d_ra, d_wa, d_diag, omega_lo, 1.0, alg_a, d_kaa,
                          d_floc_aux, ozaki_slices, pgg_stats, h_phia_f.empty() ? nullptr : h_phia_f.data());
    if (d_floc_aux) {
      parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kaa[idx] += d_floc_aux[idx]; });
    }
    if (!alg_a) parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kaa[idx] += d_v_lo[idx]; });
    symmetrize_inplace(dev, ne, d_kaa);
  }
  if (grid_b) {
    const bool alg_b = (noccb_full == 1);
    if (need_loc) eval_loc_diag(d_wb, d_wb);
    if (!alg_b && pgg_rho_cut > 0.0) {
      const double rc2 = pgg_rho_cut * pgg_rho_cut;
      parallel_for(dev, npoints, [=] __device__(i64 g) {
        const double r = d_rb[g];
        const double r2 = r * r;
        d_wb[g] *= (r2 > 0.0) ? (r2 / (r2 + rc2)) : 0.0;
      });
    }
    build_pgg_and_loc_aux(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, df_j.fitting_w(), ne, sorted_pts.data(),
                          d_pts, npoints, d_phib, noccb_full, d_rb, d_wb, d_diag, omega_lo, 1.0, alg_b, d_kbb,
                          d_floc_aux, ozaki_slices, pgg_stats, h_phib_f.empty() ? nullptr : h_phib_f.data());
    if (d_floc_aux) {
      parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kbb[idx] += d_floc_aux[idx]; });
    }
    if (!alg_b) parallel_for(dev, ne2, [=] __device__(i64 idx) { d_kbb[idx] += d_v_lo[idx]; });
    symmetrize_inplace(dev, ne, d_kbb);
  }
}

// ============================================================================
// Optimization 2: Cholesky Similarity + Joint Subspace + Batched Dyson
// ============================================================================

// Thread-local reusable host buffer for batched GPU<->CPU LAPACK transfers:
// avoids repeated glibc mmap()/page-fault/zero-fill/munmap() overhead (~25 ms per 48 MiB call!)
// while capping retained host memory at 256 MiB.
class ReusableHostDoubles {
 public:
  double* acquire(std::size_t count) {
    if (count == 0) return nullptr;
    if (count <= cap_) return buf_.get();
    if (count <= kMaxRetain) {
      buf_.reset(new double[count]);
      cap_ = count;
      return buf_.get();
    }
    temp_.reset(new double[count]);
    return temp_.get();
  }
  void release_temp() noexcept { temp_.reset(); }

 private:
  static constexpr std::size_t kMaxRetain = (256ULL << 20) / sizeof(double);
  std::unique_ptr<double[]> buf_;
  std::size_t cap_ = 0;
  std::unique_ptr<double[]> temp_;
};

ReusableHostDoubles& lapack_host_scratch() {
  thread_local ReusableHostDoubles buf;
  return buf;
}

// Compute eigenpairs of batch of symmetric n x n matrices (overwrites d_mats with eigenvectors, writes d_evals).
// Optionally fills h_evals_out (host, size batch * n) without a redundant download when host LAPACK ran.
void batch_sym_eigh(Device& dev, int n, int batch, double* d_mats, double* d_evals,
                    std::vector<double>* h_evals_out = nullptr) {
  const i64 nn = static_cast<i64>(n) * n;
  // On 1:64 weak-FP64 consumer GPUs (ozaki_enabled), OpenMP CPU dsyevd beats sequential GPU cusolverDnDsyevd
  // by 4x-6x up through n <= 6144 (leeloo measured: n=3676 16-thr 0.98 s, n=4588 1.87 s).
  const int cpu_max_n = ozaki_enabled(dev) ? 6144 : 2048;
  const std::size_t per_mat_host = static_cast<std::size_t>(nn) * sizeof(double) * 3ULL;
  const std::size_t host_budget = (n <= 2048) ? ~std::size_t(0) : ((host_mem_avail_bytes() * 5) / 10);
  if (host_lapack::available() && n <= cpu_max_n && per_mat_host <= host_budget) {
    const int b_chunk =
        (n <= 2048) ? batch
                    : std::max(1, std::min(batch, static_cast<int>(host_budget / std::max<std::size_t>(per_mat_host, 1ULL))));
    auto& scratch = lapack_host_scratch();
    std::vector<double> h_w_all(static_cast<std::size_t>(batch) * n);
    for (int b0 = 0; b0 < batch; b0 += b_chunk) {
      const int bc = std::min(b_chunk, batch - b0);
      const std::size_t cnt = static_cast<std::size_t>(bc) * nn;
      double* h_a = scratch.acquire(cnt);
      double* h_w = h_w_all.data() + static_cast<std::size_t>(b0) * n;
      dev.download(h_a, d_mats + static_cast<i64>(b0) * nn, cnt * sizeof(double));
      const int info = host_lapack::syevd_batch(n, bc, h_a, nn, h_w, n);
      LDFT_REQUIRE(info == 0, "gto_dyson_rpa: host_lapack::syevd_batch failed with info " << info);
      dev.upload(d_mats + static_cast<i64>(b0) * nn, h_a, cnt * sizeof(double));
      scratch.release_temp();
    }
    dev.upload(d_evals, h_w_all.data(), h_w_all.size() * sizeof(double));
    if (h_evals_out) *h_evals_out = std::move(h_w_all);
  } else {
    for (int b = 0; b < batch; ++b) {
      dense_solver::syevd_real(dev, d_mats + b * nn, n, d_evals + static_cast<i64>(b) * n);
    }
    if (h_evals_out) {
      h_evals_out->resize(static_cast<std::size_t>(batch) * n);
      dev.download(h_evals_out->data(), d_evals, h_evals_out->size() * sizeof(double));
    }
  }
}

// Mirror batch_sym_eigh_f32 eligibility so callers can budget GPU FP64 fallback workspace accurately on
// datacenter/ROCm GPUs (!ozaki_enabled -> cpu_max_n=2048) or when LOUPDFT_V7_F32_EIGH=0.
bool will_use_f32_eigh(Device& dev, int n) {
  if (const char* e = std::getenv("LOUPDFT_V7_F32_EIGH"); e && e[0] == '0') return false;
  const int cpu_max_n = ozaki_enabled(dev) ? 6144 : 2048;
  const std::size_t per_mat_host = static_cast<std::size_t>(n) * static_cast<std::size_t>(n) * sizeof(float) * 3ULL;
  const std::size_t host_budget = (n <= 2048) ? ~std::size_t(0) : ((host_mem_avail_bytes() * 5) / 10);
  return host_lapack::available() && n <= cpu_max_n && per_mat_host <= host_budget;
}

// Fast FP32 symmetric batched eigensolver on host OpenBLAS (`ssyevd_batch`) for FP32-assembled matrices:
// halves PCIe traffic, host scratch RSS, and SIMD latency (~1.6x faster on Xeon). Returns false to fall back to FP64.
bool batch_sym_eigh_f32(Device& dev, int n, int batch, float* d_mats, float* d_evals,
                        std::vector<float>* h_evals_out = nullptr) {
  if (const char* e = std::getenv("LOUPDFT_V7_F32_EIGH"); e && e[0] == '0') return false;
  const i64 nn = static_cast<i64>(n) * n;
  const int cpu_max_n = ozaki_enabled(dev) ? 6144 : 2048;
  const std::size_t per_mat_host = static_cast<std::size_t>(nn) * sizeof(float) * 3ULL;
  const std::size_t host_budget = (n <= 2048) ? ~std::size_t(0) : ((host_mem_avail_bytes() * 5) / 10);
  if (!host_lapack::available() || n > cpu_max_n || per_mat_host > host_budget) return false;
  const int b_chunk =
      (n <= 2048) ? batch
                  : std::max(1, std::min(batch, static_cast<int>(host_budget / std::max<std::size_t>(per_mat_host, 1ULL))));
  auto& scratch = lapack_host_scratch();
  std::vector<float> h_w_all(static_cast<std::size_t>(batch) * n);
  for (int b0 = 0; b0 < batch; b0 += b_chunk) {
    const int bc = std::min(b_chunk, batch - b0);
    const std::size_t cnt = static_cast<std::size_t>(bc) * nn;
    float* h_a = reinterpret_cast<float*>(scratch.acquire((cnt + 1) / 2));
    float* h_w = h_w_all.data() + static_cast<std::size_t>(b0) * n;
    dev.download(h_a, d_mats + static_cast<i64>(b0) * nn, cnt * sizeof(float));
    const int info = host_lapack::ssyevd_batch(n, bc, h_a, nn, h_w, n);
    if (info < 0) {
      scratch.release_temp();
      return false;
    }
    LDFT_REQUIRE(info == 0, "gto_dyson_rpa: host_lapack::ssyevd_batch failed with info " << info);
    dev.upload(d_mats + static_cast<i64>(b0) * nn, h_a, cnt * sizeof(float));
    scratch.release_temp();
  }
  dev.upload(d_evals, h_w_all.data(), h_w_all.size() * sizeof(float));
  if (h_evals_out) *h_evals_out = std::move(h_w_all);
  return true;
}

// Compute symmetric square root P_half = U diag(sqrt(max(lam, 0))) U^T of batch of n x n symmetric matrices.
// Overwrites d_mats.
void batch_sym_sqrt(Device& dev, int n, int batch, double* d_mats, double* d_out) {
  if (batch <= 0) return;
  const i64 nn = static_cast<i64>(n) * n;
  ArenaScope sc(dev.arena());
  double* d_evals = dev.arena().alloc<double>(static_cast<i64>(batch) * n);
  double* d_tmp = dev.arena().alloc<double>(nn);
  batch_sym_eigh(dev, n, batch, d_mats, d_evals);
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

// In-place cache-blocked lower-triangular Cholesky A = L L^T on column-major n x n matrix a.
// Reads lower triangle (r >= c), overwrites lower triangle with L (caller zeroes upper triangle if needed).
// Returns 0 on success, >0 (1-based column index) on failure.
int host_potrf_lower(int n, double* a) {
  constexpr int kNb = 32;
  for (int j0 = 0; j0 < n; j0 += kNb) {
    const int jb = std::min(kNb, n - j0);
    for (int j = j0; j < j0 + jb; ++j) {
      double* col_j = a + static_cast<std::size_t>(j) * n;
      for (int k = j0; k < j; ++k) {
        const double* col_k = a + static_cast<std::size_t>(k) * n;
        const double l_jk = col_k[j];
        for (int i = j; i < n; ++i) col_j[i] -= col_k[i] * l_jk;
      }
      const double diag = col_j[j];
      if (!(diag > 0.0) || !std::isfinite(diag)) return j + 1;
      const double l_jj = std::sqrt(diag);
      col_j[j] = l_jj;
      const double inv_l = 1.0 / l_jj;
      for (int i = j + 1; i < n; ++i) col_j[i] *= inv_l;
    }
    const int r0 = j0 + jb;
    if (r0 < n) {
      int j = r0;
      for (; j + 3 < n; j += 4) {
        double* __restrict__ cj0 = a + static_cast<std::size_t>(j) * n;
        double* __restrict__ cj1 = a + static_cast<std::size_t>(j + 1) * n;
        double* __restrict__ cj2 = a + static_cast<std::size_t>(j + 2) * n;
        double* __restrict__ cj3 = a + static_cast<std::size_t>(j + 3) * n;
        int k = j0;
        for (; k + 3 < r0; k += 4) {
          const double* __restrict__ ck0 = a + static_cast<std::size_t>(k) * n;
          const double* __restrict__ ck1 = a + static_cast<std::size_t>(k + 1) * n;
          const double* __restrict__ ck2 = a + static_cast<std::size_t>(k + 2) * n;
          const double* __restrict__ ck3 = a + static_cast<std::size_t>(k + 3) * n;
          // Small 4x4 upper-left corner of the 4 columns.
          for (int c = 0; c < 4; ++c) {
            double* __restrict__ cjc = a + static_cast<std::size_t>(j + c) * n;
            const double w0 = ck0[j + c], w1 = ck1[j + c], w2 = ck2[j + c], w3 = ck3[j + c];
            for (int i = j + c; i < j + 4; ++i) {
              cjc[i] -= ck0[i] * w0 + ck1[i] * w1 + ck2[i] * w2 + ck3[i] * w3;
            }
          }
          // Shared rows i >= j + 4: load ck0..ck3 once and update all 4 columns (4x lower memory traffic!).
          const double a00 = ck0[j], a10 = ck1[j], a20 = ck2[j], a30 = ck3[j];
          const double a01 = ck0[j + 1], a11 = ck1[j + 1], a21 = ck2[j + 1], a31 = ck3[j + 1];
          const double a02 = ck0[j + 2], a12 = ck1[j + 2], a22 = ck2[j + 2], a32 = ck3[j + 2];
          const double a03 = ck0[j + 3], a13 = ck1[j + 3], a23 = ck2[j + 3], a33 = ck3[j + 3];
          for (int i = j + 4; i < n; ++i) {
            const double l0 = ck0[i], l1 = ck1[i], l2 = ck2[i], l3 = ck3[i];
            cj0[i] -= l0 * a00 + l1 * a10 + l2 * a20 + l3 * a30;
            cj1[i] -= l0 * a01 + l1 * a11 + l2 * a21 + l3 * a31;
            cj2[i] -= l0 * a02 + l1 * a12 + l2 * a22 + l3 * a32;
            cj3[i] -= l0 * a03 + l1 * a13 + l2 * a23 + l3 * a33;
          }
        }
        for (; k < r0; ++k) {
          const double* __restrict__ ck = a + static_cast<std::size_t>(k) * n;
          for (int c = 0; c < 4; ++c) {
            double* __restrict__ cjc = a + static_cast<std::size_t>(j + c) * n;
            const double vk = ck[j + c];
            for (int i = j + c; i < n; ++i) cjc[i] -= ck[i] * vk;
          }
        }
      }
      for (; j < n; ++j) {
        double* __restrict__ col_j = a + static_cast<std::size_t>(j) * n;
        for (int k = j0; k < r0; ++k) {
          const double* __restrict__ ck = a + static_cast<std::size_t>(k) * n;
          const double vk = ck[j];
          for (int i = j; i < n; ++i) col_j[i] -= ck[i] * vk;
        }
      }
    }
  }
  return 0;
}

// Lazy runtime binder for LAPACK dpotrf & spotrf (reuses host_lapack's loaded OpenBLAS/MKL handle via RTLD_NOLOAD)
// so OpenMP batched Cholesky gets full BLAS-3 AVX2/AVX-512 throughput (~10x-20x faster than scalar C++ loops),
// with automatic portable fallback to host_potrf_lower when no host LAPACK library is present.
struct HostPotrf {
  using lp_t = void (*)(const char*, const int32_t*, double*, const int32_t*, int32_t*, std::size_t);
  using ilp_t = void (*)(const char*, const int64_t*, double*, const int64_t*, int64_t*, std::size_t);
  using slp_t = void (*)(const char*, const int32_t*, float*, const int32_t*, int32_t*, std::size_t);
  using silp_t = void (*)(const char*, const int64_t*, float*, const int64_t*, int64_t*, std::size_t);

  std::mutex mu;
  std::string bound_path;
  lp_t lp = nullptr;
  ilp_t ilp = nullptr;
  slp_t slp = nullptr;
  silp_t silp = nullptr;
  int (*threads_local)(int) = nullptr;
  void (*threads_set)(int) = nullptr;
  int (*threads_get)() = nullptr;

  static HostPotrf& instance() {
    static HostPotrf inst;
    return inst;
  }

  void ensure_bound() {
    const std::string p = host_lapack::library();
    if (p.empty()) return;
    std::lock_guard<std::mutex> g(mu);
    if (p == bound_path && (lp || ilp || slp || silp)) return;
    bound_path = p;
    lp = nullptr;
    ilp = nullptr;
    slp = nullptr;
    silp = nullptr;
    threads_local = nullptr;
    threads_set = nullptr;
    threads_get = nullptr;
    void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_NOLOAD | RTLD_LOCAL);
    if (!h) h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return;
    for (const char* nm : {"dpotrf_", "scipy_dpotrf_"}) {
      if (void* sym = dlsym(h, nm)) {
        lp = reinterpret_cast<lp_t>(sym);
        break;
      }
    }
    if (!lp) {
      for (const char* nm : {"scipy_dpotrf_64_", "dpotrf_64_", "dpotrf_64"}) {
        if (void* sym = dlsym(h, nm)) {
          ilp = reinterpret_cast<ilp_t>(sym);
          break;
        }
      }
    }
    for (const char* nm : {"spotrf_", "scipy_spotrf_"}) {
      if (void* sym = dlsym(h, nm)) {
        slp = reinterpret_cast<slp_t>(sym);
        break;
      }
    }
    if (!slp) {
      for (const char* nm : {"scipy_spotrf_64_", "spotrf_64_", "spotrf_64"}) {
        if (void* sym = dlsym(h, nm)) {
          silp = reinterpret_cast<silp_t>(sym);
          break;
        }
      }
    }
    if (!lp && !ilp && !slp && !silp) return;
    threads_local = reinterpret_cast<int (*)(int)>(dlsym(h, "openblas_set_num_threads_local"));
    if (!threads_local) threads_local = reinterpret_cast<int (*)(int)>(dlsym(h, "MKL_Set_Num_Threads_Local"));
    if (!threads_local) {
      for (const char* pre : {"openblas", "scipy_openblas"}) {
        for (const char* post : {"", "64_"}) {
          void* set = dlsym(h, (std::string(pre) + "_set_num_threads" + post).c_str());
          void* get = dlsym(h, (std::string(pre) + "_get_num_threads" + post).c_str());
          if (set && get && !threads_set) {
            threads_set = reinterpret_cast<void (*)(int)>(set);
            threads_get = reinterpret_cast<int (*)()>(get);
          }
        }
      }
    }
  }

  int potrf_lower_1thread(int n, double* a) const {
    if (!lp && !ilp) return host_potrf_lower(n, a);
    int prev = -1;
    if (threads_local) prev = threads_local(1);
    int rc = 0;
    if (lp) {
      const int32_t nn = n;
      int32_t info = 0;
      lp("L", &nn, a, &nn, &info, 1);
      rc = static_cast<int>(info);
    } else {
      const int64_t nn = n;
      int64_t info = 0;
      ilp("L", &nn, a, &nn, &info, 1);
      rc = static_cast<int>(info);
    }
    if (prev >= 1 && threads_local) threads_local(prev);
    return rc;
  }

  int spotrf_lower_1thread(int n, float* a) const {
    if (!slp && !silp) {
      const std::size_t nn = static_cast<std::size_t>(n) * n;
      std::vector<double> tmp(nn);
      for (std::size_t i = 0; i < nn; ++i) tmp[i] = static_cast<double>(a[i]);
      const int rc = potrf_lower_1thread(n, tmp.data());
      if (rc == 0) {
        for (std::size_t i = 0; i < nn; ++i) a[i] = static_cast<float>(tmp[i]);
      }
      return rc;
    }
    int prev = -1;
    if (threads_local) prev = threads_local(1);
    int rc = 0;
    if (slp) {
      const int32_t nn = n;
      int32_t info = 0;
      slp("L", &nn, a, &nn, &info, 1);
      rc = static_cast<int>(info);
    } else {
      const int64_t nn = n;
      int64_t info = 0;
      silp("L", &nn, a, &nn, &info, 1);
      rc = static_cast<int>(info);
    }
    if (prev >= 1 && threads_local) threads_local(prev);
    return rc;
  }
};

struct HostPotrfBatchGuard {
  HostPotrf& hp;
  std::unique_lock<std::mutex> lk;
  int prev_global = -1;

  explicit HostPotrfBatchGuard(HostPotrf& h) : hp(h) {
    hp.ensure_bound();
    if (!hp.threads_local && hp.threads_set) {
      static std::mutex g_mu;
      lk = std::unique_lock<std::mutex>(g_mu);
      prev_global = hp.threads_get();
      if (prev_global != 1) hp.threads_set(1);
    }
  }
  ~HostPotrfBatchGuard() {
    if (!hp.threads_local && hp.threads_set && prev_global >= 1 && prev_global != 1) {
      hp.threads_set(prev_global);
    }
  }
};

// Factor batch of symmetric PSD matrices Pi0[b] = L[b] @ L[b]^T via Cholesky, falling back cleanly
// to batched OpenMP syevd ONLY for rank-deficient/failed slices.
// Because L_chol = Pi0^{1/2} Q (lower triangular with strict upper triangle zeroed) and L_sym = Pi0^{1/2} BOTH
// satisfy L L^T = Pi0, L^T K L is orthogonally similar to Pi0^{1/2} K Pi0^{1/2} in all cases, AND L_all = [L_0..L_{bm-1}]
// (n x bm*n col-major) allows ONE stacked K @ L_all and ONE stacked L_v^T @ L_all GEMM across all bm frequencies!
void batch_pi0_factor(Device& dev, int n, int bm, double* d_pi0, double* d_l, bool allow_chol, bool use_f32) {
  if (bm <= 0) return;
  const i64 nn = static_cast<i64>(n) * n;
  if (!allow_chol) {
    batch_sym_sqrt(dev, n, bm, d_pi0, d_l);
    return;
  }

  const double jit_rel = use_f32 ? 1e-10 : 1e-15;

  // On weak-FP64 GPUs (ozaki_enabled), OpenMP CPU BLAS-3 dpotrf beats bm sequential GPU potrf_real by 10x-20x!
  const std::size_t host_cnt = static_cast<std::size_t>(bm) * nn;
  if (ozaki_enabled(dev) && n <= 6144 &&
      (n <= 4096 || host_cnt * sizeof(double) <= (host_mem_avail_bytes() * 5) / 10)) {
    const std::size_t cnt = host_cnt;
    auto& scratch = lapack_host_scratch();
    double* h_l = scratch.acquire(cnt);
    dev.download(h_l, d_pi0, cnt * sizeof(double));
    std::vector<char> failed_mask(bm, 0);

    HostPotrf& hp = HostPotrf::instance();
    HostPotrfBatchGuard guard(hp);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) if (bm > 1 && n >= 64)
#endif
    for (int b = 0; b < bm; ++b) {
      double* mat = h_l + static_cast<std::size_t>(b) * nn;
      double tr = 0.0;
      for (int p = 0; p < n; ++p) tr += mat[p + static_cast<std::size_t>(p) * n];
      if (!(tr > 0.0)) {
        failed_mask[b] = 1;
        continue;
      }
      const double jit = jit_rel * (tr / static_cast<double>(n));
      for (int c = 0; c < n; ++c) {
        mat[c + static_cast<std::size_t>(c) * n] += jit;
        for (int r = c + 1; r < n; ++r) {
          const double avg = 0.5 * (mat[r + static_cast<std::size_t>(c) * n] + mat[c + static_cast<std::size_t>(r) * n]);
          mat[r + static_cast<std::size_t>(c) * n] = avg;
        }
      }
      if (hp.potrf_lower_1thread(n, mat) == 0) {
        for (int c = 1; c < n; ++c) {
          std::memset(mat + static_cast<std::size_t>(c) * n, 0, static_cast<std::size_t>(c) * sizeof(double));
        }
      } else {
        failed_mask[b] = 1;
      }
    }

    std::vector<int> failed;
    for (int b = 0; b < bm; ++b) {
      if (failed_mask[b]) failed.push_back(b);
    }
    dev.upload(d_l, h_l, cnt * sizeof(double));
    scratch.release_temp();
    if (!failed.empty()) {
      ArenaScope sc(dev.arena());
      const int nfb = static_cast<int>(failed.size());
      double* d_fb_in = dev.arena().alloc<double>(static_cast<i64>(nfb) * nn);
      double* d_fb_out = dev.arena().alloc<double>(static_cast<i64>(nfb) * nn);
      for (int k = 0; k < nfb; ++k) {
        dev.copy(d_fb_in + k * nn, d_pi0 + failed[k] * nn, static_cast<std::size_t>(nn) * sizeof(double));
      }
      batch_sym_sqrt(dev, n, nfb, d_fb_in, d_fb_out);
      for (int k = 0; k < nfb; ++k) {
        dev.copy(d_l + failed[k] * nn, d_fb_out + k * nn, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }
    return;
  }

  // Native GPU Cholesky path (datacenter FP64 GPUs or n > 1536): factor R^T R = Pi0, then store L = R^T!
  ArenaScope sc(dev.arena());
  double* d_r = dev.arena().alloc<double>(static_cast<i64>(bm) * nn);
  double* d_tr = dev.arena().alloc<double>(bm);
  reduce_rows(
      dev, bm, n, [=] __device__(i64 b, i64 p) { return d_pi0[b * nn + p + p * n]; }, d_tr);
  std::vector<double> h_tr(bm);
  dev.download(h_tr.data(), d_tr, static_cast<std::size_t>(bm) * sizeof(double));

  double* d_jit = dev.arena().alloc<double>(bm);
  std::vector<double> h_jit(bm);
  for (int b = 0; b < bm; ++b) {
    h_jit[b] = (h_tr[b] > 0.0) ? (jit_rel * (h_tr[b] / static_cast<double>(n))) : 0.0;
  }
  dev.upload(d_jit, h_jit.data(), static_cast<std::size_t>(bm) * sizeof(double));

  parallel_for(dev, static_cast<i64>(bm) * nn, [=] __device__(i64 gid) {
    const i64 b = gid / nn;
    const i64 idx = gid - b * nn;
    const int p = static_cast<int>(idx % n);
    const int q = static_cast<int>(idx / n);
    const double* src = d_pi0 + b * nn;
    double val = 0.5 * (src[p + static_cast<i64>(q) * n] + src[q + static_cast<i64>(p) * n]);
    if (p == q) val += d_jit[b];
    d_r[gid] = val;
  });

  std::vector<int> failed, ok_idx;
  ok_idx.reserve(bm);
  for (int b = 0; b < bm; ++b) {
    if (!(h_tr[b] > 0.0)) {
      failed.push_back(b);
      continue;
    }
    if (dense_solver::potrf_real(dev, d_r + b * nn, n) == 0) ok_idx.push_back(b);
    else failed.push_back(b);
  }

  if (!ok_idx.empty()) {
    int* d_ok = dev.arena().alloc<int>(static_cast<i64>(ok_idx.size()));
    dev.upload(d_ok, ok_idx.data(), ok_idx.size() * sizeof(int));
    const int nok = static_cast<int>(ok_idx.size());
    parallel_for(dev, static_cast<i64>(nok) * nn, [=] __device__(i64 gid) {
      const i64 k = gid / nn;
      const i64 idx = gid - k * nn;
      const int r = static_cast<int>(idx % n);
      const int c = static_cast<int>(idx / n);
      const i64 base = static_cast<i64>(d_ok[k]) * nn;
      // L(r, c) = R(c, r) for r >= c, else 0.
      d_l[base + idx] = (r >= c) ? d_r[base + c + static_cast<i64>(r) * n] : 0.0;
    });
  }
  if (!failed.empty()) {
    const int nfb = static_cast<int>(failed.size());
    double* d_fb_in = dev.arena().alloc<double>(static_cast<i64>(nfb) * nn);
    double* d_fb_out = dev.arena().alloc<double>(static_cast<i64>(nfb) * nn);
    for (int k = 0; k < nfb; ++k) {
      dev.copy(d_fb_in + k * nn, d_pi0 + failed[k] * nn, static_cast<std::size_t>(nn) * sizeof(double));
    }
    batch_sym_sqrt(dev, n, nfb, d_fb_in, d_fb_out);
    for (int k = 0; k < nfb; ++k) {
      dev.copy(d_l + failed[k] * nn, d_fb_out + k * nn, static_cast<std::size_t>(nn) * sizeof(double));
    }
  }
}

// Fast direct-FP32 OpenMP CPU BLAS-3 spotrf batch factorization: Pi0[b] = L[b] @ L[b]^T.
// Supports in-place (d_l_f == d_pi0_f): failed slices are NOT overwritten when out_failed != nullptr,
// or are automatically promoted and resolved via batch_sym_sqrt when out_failed == nullptr.
void batch_pi0_factor_f32(Device& dev, int n, int bm, float* d_pi0_f, float* d_l_f, bool allow_chol,
                          std::vector<char>* out_failed = nullptr) {
  if (bm <= 0 || n <= 0) return;
  const i64 nn = static_cast<i64>(n) * n;
  if (out_failed) out_failed->assign(bm, 0);

  const std::size_t host_cnt = static_cast<std::size_t>(bm) * nn;
  if (allow_chol && ozaki_enabled(dev) && n <= 6144 &&
      (n <= 4096 || host_cnt * sizeof(float) <= (host_mem_avail_bytes() * 5) / 10)) {
    auto& scratch = lapack_host_scratch();
    float* h_l = reinterpret_cast<float*>(scratch.acquire((host_cnt + 1) / 2));
    dev.download(h_l, d_pi0_f, host_cnt * sizeof(float));
    std::vector<char> failed_mask(bm, 0);

    HostPotrf& hp = HostPotrf::instance();
    HostPotrfBatchGuard guard(hp);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) if (bm > 1 && n >= 64)
#endif
    for (int b = 0; b < bm; ++b) {
      float* mat = h_l + static_cast<std::size_t>(b) * nn;
      double tr = 0.0;
      for (int p = 0; p < n; ++p) tr += static_cast<double>(mat[p + static_cast<std::size_t>(p) * n]);
      if (!(tr > 0.0)) {
        failed_mask[b] = 1;
        continue;
      }
      const float jit = static_cast<float>(1e-9 * (tr / static_cast<double>(n)));
      for (int c = 0; c < n; ++c) {
        mat[c + static_cast<std::size_t>(c) * n] += jit;
        for (int r = c + 1; r < n; ++r) {
          const float avg = 0.5f * (mat[r + static_cast<std::size_t>(c) * n] + mat[c + static_cast<std::size_t>(r) * n]);
          mat[r + static_cast<std::size_t>(c) * n] = avg;
        }
      }
      if (hp.spotrf_lower_1thread(n, mat) == 0) {
        for (int c = 1; c < n; ++c) {
          std::memset(mat + static_cast<std::size_t>(c) * n, 0, static_cast<std::size_t>(c) * sizeof(float));
        }
      } else {
        failed_mask[b] = 1;
      }
    }

    std::vector<int> failed;
    for (int b = 0; b < bm; ++b) {
      if (failed_mask[b]) failed.push_back(b);
    }
    if (failed.empty()) {
      dev.upload(d_l_f, h_l, host_cnt * sizeof(float));
      scratch.release_temp();
      return;
    }
    // Preserve failed slices before overwriting d_l_f (safe even when d_l_f == d_pi0_f).
    if (out_failed) {
      for (int b = 0; b < bm; ++b) {
        if (!failed_mask[b]) {
          dev.upload(d_l_f + static_cast<i64>(b) * nn, h_l + static_cast<std::size_t>(b) * nn,
                     static_cast<std::size_t>(nn) * sizeof(float));
        }
      }
      scratch.release_temp();
      *out_failed = std::move(failed_mask);
      return;
    }
    ArenaScope sc(dev.arena());
    const int nfb = static_cast<int>(failed.size());
    double* d_fb_in = dev.arena().alloc<double>(static_cast<i64>(nfb) * nn);
    double* d_fb_out = dev.arena().alloc<double>(static_cast<i64>(nfb) * nn);
    for (int k = 0; k < nfb; ++k) {
      const float* src = d_pi0_f + static_cast<i64>(failed[k]) * nn;
      double* dst = d_fb_in + static_cast<i64>(k) * nn;
      parallel_for(dev, nn, [=] __device__(i64 q) { dst[q] = static_cast<double>(src[q]); });
    }
    for (int b = 0; b < bm; ++b) {
      if (!failed_mask[b]) {
        dev.upload(d_l_f + static_cast<i64>(b) * nn, h_l + static_cast<std::size_t>(b) * nn,
                   static_cast<std::size_t>(nn) * sizeof(float));
      }
    }
    scratch.release_temp();
    batch_sym_sqrt(dev, n, nfb, d_fb_in, d_fb_out);
    for (int k = 0; k < nfb; ++k) {
      const double* src = d_fb_out + static_cast<i64>(k) * nn;
      float* dst = d_l_f + static_cast<i64>(failed[k]) * nn;
      parallel_for(dev, nn, [=] __device__(i64 q) { dst[q] = static_cast<float>(src[q]); });
    }
    return;
  }

  // Datacenter GPU / ROCm / !allow_chol fallback: promote to FP64 and delegate.
  if (out_failed && !allow_chol) {
    out_failed->assign(bm, 1);
    return;
  }
  ArenaScope sc(dev.arena());
  double* d_pi64 = dev.arena().alloc<double>(static_cast<i64>(bm) * nn);
  double* d_l64 = dev.arena().alloc<double>(static_cast<i64>(bm) * nn);
  parallel_for(dev, static_cast<i64>(bm) * nn, [=] __device__(i64 q) { d_pi64[q] = static_cast<double>(d_pi0_f[q]); });
  if (out_failed) {
    // Try GPU Cholesky per slice, marking failed slices cleanly without overwriting them in d_l_f.
    std::vector<double> h_tr(bm, 0.0);
    double* d_tr = dev.arena().alloc<double>(bm);
    reduce_rows(dev, bm, n, [=] __device__(i64 b, i64 p) { return d_pi64[b * nn + p + p * n]; }, d_tr);
    dev.download(h_tr.data(), d_tr, static_cast<std::size_t>(bm) * sizeof(double));
    for (int b = 0; b < bm; ++b) {
      if (!(h_tr[b] > 0.0)) {
        (*out_failed)[b] = 1;
        continue;
      }
      const double jit = 1e-9 * (h_tr[b] / static_cast<double>(n));
      double* rb = d_pi64 + static_cast<i64>(b) * nn;
      parallel_for(dev, nn, [=] __device__(i64 q) {
        const int r = static_cast<int>(q % n), c = static_cast<int>(q / n);
        if (r == c) rb[q] += jit;
        else if (r < c) rb[q] = 0.5 * (rb[q] + rb[c + static_cast<i64>(r) * n]);
      });
      if (dense_solver::potrf_real(dev, rb, n) == 0) {
        float* dst = d_l_f + static_cast<i64>(b) * nn;
        parallel_for(dev, nn, [=] __device__(i64 q) {
          const int r = static_cast<int>(q % n), c = static_cast<int>(q / n);
          dst[q] = (r >= c) ? static_cast<float>(rb[c + static_cast<i64>(r) * n]) : 0.0f;
        });
      } else {
        (*out_failed)[b] = 1;
      }
    }
    return;
  }
  batch_pi0_factor(dev, n, bm, d_pi64, d_l64, allow_chol, true);
  parallel_for(dev, static_cast<i64>(bm) * nn, [=] __device__(i64 q) { d_l_f[q] = static_cast<float>(d_l64[q]); });
}

void mirror_lower_to_upper_f32(Device& dev, int n, float* d_mat) {
  const i64 nn = static_cast<i64>(n) * n;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const int r = static_cast<int>(idx % n);
    const int c = static_cast<int>(idx / n);
    if (r < c) d_mat[idx] = d_mat[c + static_cast<i64>(r) * n];
  });
}

void mirror_lower_to_upper_batch_f32(Device& dev, int n, int batch, float* d_mats) {
  const i64 nn = static_cast<i64>(n) * n;
  parallel_for(dev, static_cast<i64>(batch) * nn, [=] __device__(i64 gid) {
    const i64 b = gid / nn;
    const i64 idx = gid - b * nn;
    const int r = static_cast<int>(idx % n);
    const int c = static_cast<int>(idx / n);
    if (r < c) d_mats[gid] = d_mats[b * nn + c + static_cast<i64>(r) * n];
  });
}

bool want_drpa_diag(int ne, bool need_for_ring_diff) {
  if (need_for_ring_diff) return true;
  if (const char* e = std::getenv("LOUPDFT_V7_DRPA_DIAG"); e && *e) return std::atoi(e) != 0;
  return ne < 1536;
}

// Compute sum_b (weights[b] / 2pi) * (ln det(I + M0[b]) - Tr[M0[b]]) via Cholesky (OpenMP host on weak-FP64
// consumer GPUs for n <= 1536 -> zero upload + 8x faster; GPU potrf_real on datacenter GPUs or large n).
// Overwrites d_m0_batch in-place.
double eval_drpa_cholesky_batch(Device& dev, int n, int bm, double* d_m0_batch, const double* weights_b) {
  if (bm <= 0 || n <= 0) return 0.0;
  const i64 nn = static_cast<i64>(n) * n;

  const std::size_t host_cnt = static_cast<std::size_t>(bm) * nn;
  if (ozaki_enabled(dev) && n <= 6144 &&
      (n <= 4096 || host_cnt * sizeof(double) <= (host_mem_avail_bytes() * 5) / 10)) {
    const std::size_t cnt = host_cnt;
    auto& scratch = lapack_host_scratch();
    double* h_m = scratch.acquire(cnt);
    dev.download(h_m, d_m0_batch, cnt * sizeof(double));
    std::vector<double> h_term(bm, 0.0);
    std::vector<char> need_fb(bm, 0);

    HostPotrf& hp = HostPotrf::instance();
    HostPotrfBatchGuard guard(hp);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) if (bm > 1 && n >= 64)
#endif
    for (int b = 0; b < bm; ++b) {
      double* mat = h_m + static_cast<std::size_t>(b) * nn;
      double tr = 0.0;
      for (int c = 0; c < n; ++c) {
        tr += mat[c + static_cast<std::size_t>(c) * n];
        mat[c + static_cast<std::size_t>(c) * n] += 1.0;
        for (int r = c + 1; r < n; ++r) {
          mat[r + static_cast<std::size_t>(c) * n] =
              0.5 * (mat[r + static_cast<std::size_t>(c) * n] + mat[c + static_cast<std::size_t>(r) * n]);
        }
      }
      if (hp.potrf_lower_1thread(n, mat) == 0) {
        double ld = 0.0;
        for (int p = 0; p < n; ++p) {
          const double d = mat[p + static_cast<std::size_t>(p) * n];
          if (d > 0.0) ld += 2.0 * std::log(d);
        }
        h_term[b] = ld - tr;
      } else {
        need_fb[b] = 1;
      }
    }
    scratch.release_temp();

    double ec_drpa = 0.0;
    for (int b = 0; b < bm; ++b) {
      if (!need_fb[b]) {
        ec_drpa += (weights_b[b] / kTwoPi) * h_term[b];
      } else {
        ArenaScope sc(dev.arena());
        double* d_ev = dev.arena().alloc<double>(n);
        dense_solver::eigvals(dev, d_m0_batch + b * nn, n, d_ev, true);
        std::vector<double> h_ev(n);
        dev.download(h_ev.data(), d_ev, static_cast<std::size_t>(n) * sizeof(double));
        double drpa_w = 0.0;
        for (double ev_m : h_ev) {
          if (ev_m > 0.0) drpa_w += std::log1p(ev_m) - ev_m;
        }
        ec_drpa += (weights_b[b] / kTwoPi) * drpa_w;
      }
    }
    return ec_drpa;
  }

  ArenaScope sc(dev.arena());
  double* d_tr = dev.arena().alloc<double>(bm);
  reduce_rows(
      dev, bm, n, [=] __device__(i64 b, i64 p) { return d_m0_batch[b * nn + p + p * n]; }, d_tr);
  std::vector<double> h_tr(bm);
  dev.download(h_tr.data(), d_tr, static_cast<std::size_t>(bm) * sizeof(double));

  parallel_for(dev, static_cast<i64>(bm) * nn, [=] __device__(i64 gid) {
    const i64 b = gid / nn;
    const i64 idx = gid - b * nn;
    const int p = static_cast<int>(idx % n);
    const int q = static_cast<int>(idx / n);
    if (p < q) {
      double* m = d_m0_batch + b * nn;
      const double avg = 0.5 * (m[p + static_cast<i64>(q) * n] + m[q + static_cast<i64>(p) * n]);
      m[p + static_cast<i64>(q) * n] = avg;
      m[q + static_cast<i64>(p) * n] = avg;
    } else if (p == q) {
      d_m0_batch[gid] += 1.0;
    }
  });

  std::vector<int> chol_ok(bm, 0);
  for (int b = 0; b < bm; ++b) {
    chol_ok[b] = (dense_solver::potrf_real(dev, d_m0_batch + b * nn, n) == 0) ? 1 : 0;
  }

  double* d_logdet = dev.arena().alloc<double>(bm);
  reduce_rows(
      dev, bm, n,
      [=] __device__(i64 b, i64 p) {
        const double d = d_m0_batch[b * nn + p + p * n];
        return (d > 0.0) ? (2.0 * log(d)) : 0.0;
      },
      d_logdet);
  std::vector<double> h_logdet(bm);
  dev.download(h_logdet.data(), d_logdet, static_cast<std::size_t>(bm) * sizeof(double));

  double ec_drpa = 0.0;
  for (int b = 0; b < bm; ++b) {
    if (chol_ok[b]) {
      ec_drpa += (weights_b[b] / kTwoPi) * (h_logdet[b] - h_tr[b]);
    } else {
      double* m = d_m0_batch + b * nn;
      parallel_for(dev, n, [=] __device__(i64 p) { m[p + p * n] -= 1.0; });
      double* d_ev = dev.arena().alloc<double>(n);
      dense_solver::eigvals(dev, m, n, d_ev, true);
      std::vector<double> h_ev(n);
      dev.download(h_ev.data(), d_ev, static_cast<std::size_t>(n) * sizeof(double));
      double drpa_w = 0.0;
      for (double ev_m : h_ev) {
        if (ev_m > 0.0) drpa_w += std::log1p(ev_m) - ev_m;
      }
      ec_drpa += (weights_b[b] / kTwoPi) * drpa_w;
    }
  }
  return ec_drpa;
}

LDFT_HD inline double dyson_f_scalar(double x, bool ralda_floor) {
  double p = x;
  if (ralda_floor) {
    // Unified C^inf shifted-SiLU Olsen-Thygesen rALDA positive-part smoother (Olsen & Thygesen, PRB 86, 081103(R)
    // (2012); Daleckii & Krein, Usp. Mat. Nauk 11, 13 (1956)):
    //   p(x) = x / (1 + exp(-(x + kDysonSmoothShift) / kDysonSmoothEps))
    // Matches ralda_mode == 2 analytic NMR/gradient response to full FP64 precision while preserving exact 1e (0 Ha),
    // exact 2e (x >= 0 -> exp(-42) < eps_mach -> p(x) == x), and pole-free negative-mode flooring (p(x <= -2*shift) == 0).
    const double t = (x + kDysonSmoothShift) / kDysonSmoothEps;
    if (t > 42.0) {
      p = x;
    } else if (t < -42.0) {
      p = 0.0;
    } else if (t >= 0.0) {
      p = x / (1.0 + exp(-t));
    } else {
      const double et = exp(t);
      p = x * (et / (1.0 + et));
    }
  } else if (x < 0.0) {
    p = -0.85 * tanh(-x / 0.85);
  }
  if (fabs(p) < 1e-5) return 0.5 * p - (1.0 / 3.0) * p * p + 0.25 * p * p * p - 0.2 * p * p * p * p;
  return 1.0 - log1p(p) / p;
}

// Low-rank spectral factor V_lo = L_v @ L_v^T (ne x r_v, col-major, computed ONCE outside frequency loop!).
// Eliminates M_0 (n x n / 2n x 2n) formation AND M_0 @ W GEMMs completely:
//   - RKS Dyson trace: A_b = L_v^T L_b (r_v x n), Z_b = A_b W_b => Tr[M_0 f(X)] = sum_{p,k} f(x_k) Z_{pk}^2!
//   - UKS Dyson trace: A_tot = [A_a, A_b] (r_v x 2n), Z_b = A_tot W_b => 4x fewer FLOPs & ZERO 2n x 2n M_0!
//   - dRPA (RKS & UKS): G_b = A_b A_b^T (or A_a A_a^T + A_b A_b^T) is r_v x r_v (8x faster UKS Cholesky!).
//   - Pure kDysonDrpa: computes G_b = L_v^T Pi0[b] L_v directly with ZERO batch_pi0_factor and ZERO syevd!
struct VloFactor {
  int ne = 0;
  int r_v = 0;
  double* d_lv = nullptr;  // ne x r_v col-major (FP64, allocated in caller's arena)
  float* d_lv_f = nullptr; // ne x r_v col-major (FP32, allocated when use_f32)

  void build(Device& dev, int n_aux, const double* d_v_lo, bool is_drpa, bool use_f32, bool need_f64 = true) {
    ne = n_aux;
    const i64 ne2 = static_cast<i64>(ne) * ne;
    // Fast FP32 ssyevd path when caller only consumes d_lv_f (3x faster & 2x less VRAM in direct-FP32 Dyson!).
    if (use_f32 && !need_f64 && !is_drpa) {
      std::vector<float> h_lv_f;
      int keep = ne;
      bool f32_ok = false;
      {
        ArenaScope sc(dev.arena());
        float* d_eig_f = dev.arena().alloc<float>(ne2);
        float* d_ev_f = dev.arena().alloc<float>(ne);
        parallel_for(dev, ne2, [=] __device__(i64 q) { d_eig_f[q] = static_cast<float>(d_v_lo[q]); });
        std::vector<float> h_ev_f;
        f32_ok = batch_sym_eigh_f32(dev, ne, 1, d_eig_f, d_ev_f, &h_ev_f);
        if (f32_ok) {
          const float ev_max = (ne > 0) ? h_ev_f[ne - 1] : 0.0f;
          int first = 0;
          if (ev_max > 0.0f) {
            const float thr = 1.0e-7f * ev_max;
            while (first < ne && h_ev_f[first] <= thr) ++first;
          }
          keep = std::max(1, ne - first);
          float* d_tmp_f = dev.arena().alloc<float>(static_cast<i64>(ne) * keep);
          const float* u_base = d_eig_f + static_cast<i64>(first) * ne;
          const float* ev_base = d_ev_f + first;
          parallel_for(dev, static_cast<i64>(n_aux) * keep, [=] __device__(i64 idx) {
            const int col = static_cast<int>(idx / n_aux);
            const float lam = ev_base[col];
            d_tmp_f[idx] = u_base[idx] * ((lam > 0.0f) ? sqrtf(lam) : 0.0f);
          });
          h_lv_f.resize(static_cast<std::size_t>(ne) * keep);
          dev.download(h_lv_f.data(), d_tmp_f, h_lv_f.size() * sizeof(float));
        }
      }
      if (f32_ok) {
        r_v = keep;
        d_lv = nullptr;
        d_lv_f = dev.arena().alloc<float>(static_cast<i64>(ne) * r_v);
        dev.upload(d_lv_f, h_lv_f.data(), h_lv_f.size() * sizeof(float));
        return;
      }
    }
    std::vector<double> h_lv;
    int keep = ne;
    {
      ArenaScope sc(dev.arena());
      double* d_eig = dev.arena().alloc<double>(ne2);
      double* d_ev = dev.arena().alloc<double>(ne);
      dev.copy(d_eig, d_v_lo, static_cast<std::size_t>(ne2) * sizeof(double));
      std::vector<double> h_ev;
      batch_sym_eigh(dev, ne, 1, d_eig, d_ev, &h_ev);
      const double ev_max = (ne > 0) ? h_ev[ne - 1] : 0.0;
      int first = 0;
      if (ev_max > 0.0) {
        const double thr = (is_drpa ? (use_f32 ? 1e-10 : 1e-12) : (use_f32 ? 1e-12 : 1e-14)) * ev_max;
        while (first < ne && h_ev[first] <= thr) ++first;
      }
      keep = std::max(1, ne - first);
      double* d_tmp = dev.arena().alloc<double>(static_cast<i64>(ne) * keep);
      const double* u_base = d_eig + static_cast<i64>(first) * ne;
      const double* ev_base = d_ev + first;
      parallel_for(dev, static_cast<i64>(n_aux) * keep, [=] __device__(i64 idx) {
        const int col = static_cast<int>(idx / n_aux);
        const double lam = ev_base[col];
        d_tmp[idx] = u_base[idx] * ((lam > 0.0) ? sqrt(lam) : 0.0);
      });
      h_lv.resize(static_cast<std::size_t>(ne) * keep);
      dev.download(h_lv.data(), d_tmp, h_lv.size() * sizeof(double));
    }
    r_v = keep;
    d_lv = dev.arena().alloc<double>(static_cast<i64>(ne) * r_v);
    dev.upload(d_lv, h_lv.data(), h_lv.size() * sizeof(double));
    if (use_f32) {
      d_lv_f = dev.arena().alloc<float>(static_cast<i64>(ne) * r_v);
      double* lv_d = d_lv;
      float* lv_f = d_lv_f;
      parallel_for(dev, static_cast<i64>(ne) * r_v, [=] __device__(i64 idx) { lv_f[idx] = static_cast<float>(lv_d[idx]); });
    }
  }
};

// Exact algebraic low-rank eigendecomposition K = U_K diag(lam_K) U_K^T (keeping ALL |lam_k| > thr * ||K||,
// both positive and negative!) for lossless subspace Dyson reduction without assuming span(V_LR) subset span(K):
//   Pi_tilde = U_K^T Pi_0 U_K = L_tilde L_tilde^T (r_K x r_K)
//   V = L^T U_K L_tilde^{-T} (partial isometry V^T V = I_{r_K}) => X = V (L_tilde^T diag(lam_K) L_tilde) V^T
//   Tr[M_0 f(X)] = Tr[A_red^T A_red f(X_tilde)],  A_red = (L_v^T Pi_0 U_K) L_tilde^{-T}  (f(0) = 0 exact!).
struct KSubspace {
  int ne = 0;
  int r_k = 0;
  bool active = false;
  double* d_uk = nullptr;    // ne x r_k col-major (FP64)
  double* d_lam = nullptr;   // r_k (FP64)
  float* d_uk_f = nullptr;   // ne x r_k col-major (FP32)
  float* d_lam_f = nullptr;  // r_k (FP32)

  void build(Device& dev, int n_aux, const double* d_k_aux, bool use_f32) {
    ne = n_aux;
    r_k = n_aux;
    active = false;
    double thr = use_f32 ? 1.0e-3 : 1.0e-4;
    if (const char* e = std::getenv("LOUPDFT_V7_UK_THR"); e && *e) thr = std::atof(e);
    if (!(thr > 0.0) || ne < 128 || !d_k_aux) return;

    const i64 ne2 = static_cast<i64>(ne) * ne;
    // Fast FP32 ssyevd path when use_f32 == true (3x faster than FP64 dsyevd with identical <0.02 uHa/at parity!).
    if (use_f32) {
      std::vector<int> keep_idx;
      std::vector<float> h_uk_f, h_lam_f;
      bool f32_ok = false;
      {
        ArenaScope sc(dev.arena());
        float* d_eig_f = dev.arena().alloc<float>(ne2);
        float* d_ev_f = dev.arena().alloc<float>(ne);
        parallel_for(dev, ne2, [=] __device__(i64 q) { d_eig_f[q] = static_cast<float>(d_k_aux[q]); });
        std::vector<float> h_ev_f;
        f32_ok = batch_sym_eigh_f32(dev, ne, 1, d_eig_f, d_ev_f, &h_ev_f);
        if (f32_ok) {
          float kmax = 0.0f;
          for (float v : h_ev_f) kmax = std::max(kmax, std::abs(v));
          if (!(kmax > 0.0f)) return;
          const float cut = static_cast<float>(thr) * kmax;
          keep_idx.reserve(ne);
          for (int k = 0; k < ne; ++k) {
            if (std::abs(h_ev_f[k]) > cut) keep_idx.push_back(k);
          }
          const int rk = static_cast<int>(keep_idx.size());
          if (rk <= 0 || rk >= (ne * 85) / 100) return;
          h_lam_f.resize(rk);
          for (int c = 0; c < rk; ++c) h_lam_f[c] = h_ev_f[keep_idx[c]];
          int* d_keep = dev.arena().alloc<int>(rk);
          dev.upload(d_keep, keep_idx.data(), static_cast<std::size_t>(rk) * sizeof(int));
          float* d_uk_tmp = dev.arena().alloc<float>(static_cast<i64>(ne) * rk);
          const int ne_loc = ne;
          parallel_for(dev, static_cast<i64>(ne_loc) * rk, [d_uk_tmp, d_eig_f, d_keep, ne_loc] __device__(i64 idx) {
            const int r = static_cast<int>(idx % ne_loc);
            const int c = static_cast<int>(idx / ne_loc);
            d_uk_tmp[idx] = d_eig_f[r + static_cast<i64>(d_keep[c]) * ne_loc];
          });
          h_uk_f.resize(static_cast<std::size_t>(ne) * rk);
          dev.download(h_uk_f.data(), d_uk_tmp, h_uk_f.size() * sizeof(float));
        }
      }
      if (f32_ok) {
        r_k = static_cast<int>(keep_idx.size());
        active = true;
        d_uk_f = dev.arena().alloc<float>(static_cast<i64>(ne) * r_k);
        d_lam_f = dev.arena().alloc<float>(r_k);
        dev.upload(d_uk_f, h_uk_f.data(), h_uk_f.size() * sizeof(float));
        dev.upload(d_lam_f, h_lam_f.data(), h_lam_f.size() * sizeof(float));
        return;
      }
    }
    std::vector<int> keep_idx;
    std::vector<double> h_uk;
    std::vector<double> h_lam;
    {
      ArenaScope sc(dev.arena());
      double* d_eig = dev.arena().alloc<double>(ne2);
      double* d_ev = dev.arena().alloc<double>(ne);
      dev.copy(d_eig, d_k_aux, static_cast<std::size_t>(ne2) * sizeof(double));
      std::vector<double> h_ev;
      batch_sym_eigh(dev, ne, 1, d_eig, d_ev, &h_ev);
      double kmax = 0.0;
      for (double v : h_ev) kmax = std::max(kmax, std::abs(v));
      if (!(kmax > 0.0)) return;
      const double cut = thr * kmax;
      keep_idx.reserve(ne);
      for (int k = 0; k < ne; ++k) {
        if (std::abs(h_ev[k]) > cut) keep_idx.push_back(k);
      }
      const int rk = static_cast<int>(keep_idx.size());
      if (rk <= 0 || rk >= (ne * 85) / 100) return;

      h_lam.resize(rk);
      for (int c = 0; c < rk; ++c) h_lam[c] = h_ev[keep_idx[c]];
      int* d_keep = dev.arena().alloc<int>(rk);
      dev.upload(d_keep, keep_idx.data(), static_cast<std::size_t>(rk) * sizeof(int));
      double* d_uk_tmp = dev.arena().alloc<double>(static_cast<i64>(ne) * rk);
      const int ne_loc = ne;
      parallel_for(dev, static_cast<i64>(ne_loc) * rk, [d_uk_tmp, d_eig, d_keep, ne_loc] __device__(i64 idx) {
        const int r = static_cast<int>(idx % ne_loc);
        const int c = static_cast<int>(idx / ne_loc);
        d_uk_tmp[idx] = d_eig[r + static_cast<i64>(d_keep[c]) * ne_loc];
      });
      h_uk.resize(static_cast<std::size_t>(ne) * rk);
      dev.download(h_uk.data(), d_uk_tmp, h_uk.size() * sizeof(double));
    }
    r_k = static_cast<int>(keep_idx.size());
    active = true;
    if (use_f32) {
      std::vector<float> h_uk_f(h_uk.size()), h_lam_f(h_lam.size());
      for (std::size_t i = 0; i < h_uk.size(); ++i) h_uk_f[i] = static_cast<float>(h_uk[i]);
      for (std::size_t i = 0; i < h_lam.size(); ++i) h_lam_f[i] = static_cast<float>(h_lam[i]);
      d_uk_f = dev.arena().alloc<float>(static_cast<i64>(ne) * r_k);
      d_lam_f = dev.arena().alloc<float>(r_k);
      dev.upload(d_uk_f, h_uk_f.data(), h_uk_f.size() * sizeof(float));
      dev.upload(d_lam_f, h_lam_f.data(), h_lam_f.size() * sizeof(float));
    } else {
      d_uk = dev.arena().alloc<double>(static_cast<i64>(ne) * r_k);
      d_lam = dev.arena().alloc<double>(r_k);
      dev.upload(d_uk, h_uk.data(), h_uk.size() * sizeof(double));
      dev.upload(d_lam, h_lam.data(), h_lam.size() * sizeof(double));
    }
  }
};

// Batched FP64 GEMM dispatcher that routes to INT8 Ozaki on weak-FP64 consumer GPUs when large enough,
// and native gemm_batched on datacenter GPUs (A100/H100) or small matrices.
void dgemm_batched_fast(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                        i64 stride_a, const double* b, int ldb, i64 stride_b, double beta, double* c, int ldc,
                        i64 stride_c, int batch, int ozaki_slices) {
  if (batch <= 0 || m <= 0 || n <= 0 || k <= 0) return;
  if (ozaki_slices >= 2 && ozaki_slices <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<i64>(m) * n * k >= (1LL << 24)) {
    for (int i = 0; i < batch; ++i) {
      dgemm_dispatch(dev, op_a, op_b, m, n, k, alpha, a + i * stride_a, lda, b + i * stride_b, ldb, beta,
                     c + i * stride_c, ldc, ozaki_slices);
    }
  } else {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
  }
}

// Direct-FP32 RKS Dyson batch evaluator operating on float* d_pi0_batch_f (bm x n x n col-major).
// Uses exact algebraic U_K_exact subspace reduction when ksub && ksub->active, direct FP32 spotrf + ssyevd
// across all bm frequencies in parallel, and lazy dRPA (computed only when compute_drpa == true).
void eval_dyson_batch_rks_f32(Device& dev, int n, int bm, float* d_pi0_batch_f, const VloFactor& vfac,
                              const double* d_k_aux, const KSubspace* ksub, const double* weights_b, bool is_drpa,
                              bool allow_chol, bool compute_drpa, double& ec_drpa, double& ec_dyson,
                              double& x_min_seen, DysonSubTimers* timers = nullptr) {
  if (bm <= 0 || n <= 0) return;
  const int rv = vfac.r_v;
  const i64 n2 = static_cast<i64>(n) * n;
  const i64 rv2 = static_cast<i64>(rv) * rv;
  const i64 rvn = static_cast<i64>(rv) * n;
  ArenaScope sc(dev.arena());

  if (is_drpa) {
    const auto t0_tr = Clock::now();
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2);
    {
      ArenaScope sc_t(dev.arena());
      float* d_t_f = dev.arena().alloc<float>(rvn);
      float* d_g_f = dev.arena().alloc<float>(rv2);
      for (int b = 0; b < bm; ++b) {
        gemm_batched(dev, 'T', 'N', rv, n, n, 1.0f, vfac.d_lv_f, n, 0, d_pi0_batch_f + b * n2, n, 0, 0.0f, d_t_f, rv,
                     0, 1);
        gemm_batched(dev, 'N', 'N', rv, rv, n, 1.0f, d_t_f, rv, 0, vfac.d_lv_f, n, 0, 0.0f, d_g_f, rv, 0, 1);
        double* gb = d_g + b * rv2;
        parallel_for(dev, rv2, [=] __device__(i64 q) { gb[q] = static_cast<double>(d_g_f[q]); });
      }
    }
    if (timers) {
      dev.sync();
      timers->t_trace += elapsed_s(t0_tr);
    }
    const auto t0_dr = Clock::now();
    const double d_ec = eval_drpa_cholesky_batch(dev, rv, bm, d_g, weights_b);
    if (timers) timers->t_drpa += elapsed_s(t0_dr);
    ec_drpa += d_ec;
    ec_dyson += d_ec;
    x_min_seen = std::min(x_min_seen, 0.0);
    return;
  }

  // Optional bare dRPA diagnostic before d_pi0_batch_f is overwritten (skipped for large ne unless needed/requested).
  if (compute_drpa) {
    const auto t0_dr = Clock::now();
    ArenaScope sc_dr(dev.arena());
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2);
    float* d_t_f = dev.arena().alloc<float>(rvn);
    float* d_g_f = dev.arena().alloc<float>(rv2);
    for (int b = 0; b < bm; ++b) {
      gemm_batched(dev, 'T', 'N', rv, n, n, 1.0f, vfac.d_lv_f, n, 0, d_pi0_batch_f + b * n2, n, 0, 0.0f, d_t_f, rv, 0,
                   1);
      gemm_batched(dev, 'N', 'N', rv, rv, n, 1.0f, d_t_f, rv, 0, vfac.d_lv_f, n, 0, 0.0f, d_g_f, rv, 0, 1);
      double* gb = d_g + b * rv2;
      parallel_for(dev, rv2, [=] __device__(i64 q) { gb[q] = static_cast<double>(d_g_f[q]); });
    }
    ec_drpa += eval_drpa_cholesky_batch(dev, rv, bm, d_g, weights_b);
    if (timers) timers->t_drpa += elapsed_s(t0_dr);
  }

  if (ksub && ksub->active) {
    const int rk = ksub->r_k;
    const i64 rk2 = static_cast<i64>(rk) * rk;
    const i64 rkrv = static_cast<i64>(rk) * rv;
    const i64 rkn = static_cast<i64>(rk) * n;

    // Auto-chunk bm if free arena cannot hold all bm reduced matrices simultaneously.
    // Account for FP64 promotion + GPU syevd_real workspace whenever host FP32 ssyevd is unavailable/capped
    // (e.g. A100/H100/ROCm with rk > 2048 or LOUPDFT_V7_F32_EIGH=0).
    const bool expect_f32_eigh = will_use_f32_eigh(dev, rk);
    const std::size_t free_ev = dev.arena().capacity() - dev.arena().used();
    const std::size_t fb64_per_b =
        expect_f32_eigh ? 0ULL : (static_cast<std::size_t>(rk2) + static_cast<std::size_t>(rk)) * sizeof(double);
    const std::size_t fb64_fixed = expect_f32_eigh ? 0ULL : (3ULL * static_cast<std::size_t>(rk2) * sizeof(double));
    const std::size_t per_b_bytes =
        (2ULL * static_cast<std::size_t>(rk2) + static_cast<std::size_t>(rkrv)) * sizeof(float) + fb64_per_b;
    const std::size_t fixed_ev =
        (static_cast<std::size_t>(rkn) + static_cast<std::size_t>(rk2) + static_cast<std::size_t>(rkrv)) *
            sizeof(float) +
        fb64_fixed + (32ULL << 20);
    const int b_ev = (free_ev > fixed_ev)
                         ? std::clamp<int>(static_cast<int>((free_ev - fixed_ev) / std::max<std::size_t>(per_b_bytes, 1ULL)), 1, bm)
                         : 1;

    for (int b0 = 0; b0 < bm; b0 += b_ev) {
      const int bc = std::min(b_ev, bm - b0);
      ArenaScope sc_ev(dev.arena());

      // Step 1: Project Pi_tilde[b] = U_K^T Pi0[b] U_K (rk x rk) and B_red[b] = (U_K^T Pi0[b]) L_v (rk x rv).
      const auto t0_fac = Clock::now();
      float* d_pit_f = dev.arena().alloc<float>(static_cast<i64>(bc) * rk2);
      float* d_bred_f = dev.arena().alloc<float>(static_cast<i64>(bc) * rkrv);
      {
        ArenaScope sc_proj(dev.arena());
        float* d_put = dev.arena().alloc<float>(rkn);
        for (int b = 0; b < bc; ++b) {
          const float* pi_b = d_pi0_batch_f + static_cast<i64>(b0 + b) * n2;
          gemm_batched(dev, 'T', 'N', rk, n, n, 1.0f, ksub->d_uk_f, n, 0, pi_b, n, 0, 0.0f, d_put, rk, 0, 1);
          gemm_batched(dev, 'N', 'N', rk, rk, n, 1.0f, d_put, rk, 0, ksub->d_uk_f, n, 0, 0.0f, d_pit_f + b * rk2, rk, 0,
                       1);
          gemm_batched(dev, 'N', 'N', rk, rv, n, 1.0f, d_put, rk, 0, vfac.d_lv_f, n, 0, 0.0f, d_bred_f + b * rkrv, rk,
                       0, 1);
        }
      }

      // Step 2: Factor Pi_tilde[b] = L_tilde[b] L_tilde[b]^T in-place via OpenMP FP32 spotrf.
      std::vector<char> failed_mask(bc, 0);
      batch_pi0_factor_f32(dev, rk, bc, d_pit_f, d_pit_f, allow_chol, &failed_mask);
      if (timers) {
        dev.sync();
        timers->t_pi0_factor += elapsed_s(t0_fac);
      }

      // Step 3: Solve Y[b] = L_tilde[b]^{-1} B_red[b] (ok slices) or exact eig pseudoinverse (failed slices),
      //         and assemble X_tilde[b] = L_tilde[b]^T diag(lam_K) L_tilde[b].
      const auto t0_xb = Clock::now();
      float* d_x_f = dev.arena().alloc<float>(static_cast<i64>(bc) * rk2);
      {
        ArenaScope sc_x(dev.arena());
        float* d_tmp_f = dev.arena().alloc<float>(rk2);
        const float* lam_f = ksub->d_lam_f;
        for (int b = 0; b < bc; ++b) {
          float* lb = d_pit_f + b * rk2;
          float* yb = d_bred_f + b * rkrv;
          if (!failed_mask[b]) {
            trsm_f32(dev, 'L', 'L', 'N', 'N', rk, rv, 1.0f, lb, rk, yb, rk);
          } else {
            // Rank-deficient slice fallback: exact FP64 eigendecomposition of Pi_tilde[b] with pseudoinverse.
            ArenaScope sc_fb(dev.arena());
            double* d_p64 = dev.arena().alloc<double>(rk2);
            double* d_ev64 = dev.arena().alloc<double>(rk);
            parallel_for(dev, rk2, [=] __device__(i64 q) {
              const int r = static_cast<int>(q % rk), c = static_cast<int>(q / rk);
              d_p64[q] = 0.5 * (static_cast<double>(lb[q]) + static_cast<double>(lb[c + static_cast<i64>(r) * rk]));
            });
            std::vector<double> h_ev;
            batch_sym_eigh(dev, rk, 1, d_p64, d_ev64, &h_ev);
            const double ep_max = (rk > 0) ? h_ev[rk - 1] : 0.0;
            const double ep_cut = 1e-12 * std::max(ep_max, 1e-30);
            float* d_linv_f = dev.arena().alloc<float>(rk2);
            float* d_ynew_f = dev.arena().alloc<float>(rkrv);
            parallel_for(dev, rk2, [=] __device__(i64 q) {
              const int col = static_cast<int>(q / rk);
              const double ep = d_ev64[col];
              const double u = d_p64[q];
              if (ep > ep_cut) {
                const double s = sqrt(ep);
                lb[q] = static_cast<float>(u * s);
                d_linv_f[q] = static_cast<float>(u / s);
              } else {
                lb[q] = 0.0f;
                d_linv_f[q] = 0.0f;
              }
            });
            gemm_batched(dev, 'T', 'N', rk, rv, rk, 1.0f, d_linv_f, rk, 0, yb, rk, 0, 0.0f, d_ynew_f, rk, 0, 1);
            dev.copy(yb, d_ynew_f, static_cast<std::size_t>(rkrv) * sizeof(float));
          }
          // T = diag(lam_K) @ L_tilde (col-major: row p scaled by lam_K[p])
          parallel_for(dev, rk2, [=] __device__(i64 q) {
            const int r = static_cast<int>(q % rk);
            d_tmp_f[q] = lam_f[r] * lb[q];
          });
          float* xb = d_x_f + b * rk2;
          gemm_batched(dev, 'T', 'N', rk, rk, rk, 1.0f, lb, rk, 0, d_tmp_f, rk, 0, 0.0f, xb, rk, 0, 1);
          parallel_for(dev, rk2, [=] __device__(i64 q) {
            const int r = static_cast<int>(q % rk), c = static_cast<int>(q / rk);
            if (r < c) {
              const float v = 0.5f * (xb[q] + xb[c + static_cast<i64>(r) * rk]);
              xb[q] = v;
              xb[c + static_cast<i64>(r) * rk] = v;
            }
          });
        }
      }
      if (timers) {
        dev.sync();
        timers->t_x_build += elapsed_s(t0_xb);
      }

      // Step 4: Parallel OpenMP FP32 ssyevd on all bc reduced rk x rk matrices.
      const auto t0_eig = Clock::now();
      float* d_evals_f = dev.arena().alloc<float>(static_cast<i64>(bc) * rk);
      double* d_evals_d = nullptr;
      std::vector<float> h_ev_f;
      const bool f32_ok = batch_sym_eigh_f32(dev, rk, bc, d_x_f, d_evals_f, &h_ev_f);
      if (f32_ok) {
        if (timers) timers->t_syevd += elapsed_s(t0_eig);
        for (int b = 0; b < bc; ++b) {
          x_min_seen = std::min(x_min_seen, static_cast<double>(h_ev_f[static_cast<std::size_t>(b) * rk]));
        }
      } else {
        d_evals_d = dev.arena().alloc<double>(static_cast<i64>(bc) * rk);
        ArenaScope sc_prom(dev.arena());
        double* d_x64 = dev.arena().alloc<double>(static_cast<i64>(bc) * rk2);
        parallel_for(dev, static_cast<i64>(bc) * rk2, [=] __device__(i64 q) { d_x64[q] = static_cast<double>(d_x_f[q]); });
        std::vector<double> h_ev;
        batch_sym_eigh(dev, rk, bc, d_x64, d_evals_d, &h_ev);
        if (timers) timers->t_syevd += elapsed_s(t0_eig);
        for (int b = 0; b < bc; ++b) {
          x_min_seen = std::min(x_min_seen, h_ev[static_cast<std::size_t>(b) * rk]);
        }
        parallel_for(dev, static_cast<i64>(bc) * rk2, [=] __device__(i64 q) { d_x_f[q] = static_cast<float>(d_x64[q]); });
      }

      // Step 5: Exact Dyson trace via Z_T[b] = W_tilde[b]^T @ Y[b] (rk x rv) -> sum_{k,p} f(x_k) Z_T[k,p]^2.
      const auto t0_tr = Clock::now();
      double* d_tr = dev.arena().alloc<double>(bc);
      {
        ArenaScope sc_tr(dev.arena());
        float* d_zt_f = dev.arena().alloc<float>(rkrv);
        for (int b = 0; b < bc; ++b) {
          gemm_batched(dev, 'T', 'N', rk, rv, rk, 1.0f, d_x_f + b * rk2, rk, 0, d_bred_f + b * rkrv, rk, 0, 0.0f,
                       d_zt_f, rk, 0, 1);
          if (f32_ok) {
            const float* ev_b = d_evals_f + static_cast<i64>(b) * rk;
            reduce_rows_tiled_k<1>(
                dev, 1, rkrv,
                [=] __device__(i64, i64 idx, double* acc) {
                  const int k = static_cast<int>(idx % rk);
                  const double zv = static_cast<double>(d_zt_f[idx]);
                  acc[0] += dyson_f_scalar(static_cast<double>(ev_b[k]), true) * (zv * zv);
                },
                d_tr + b);
          } else {
            const double* ev_b = d_evals_d + static_cast<i64>(b) * rk;
            reduce_rows_tiled_k<1>(
                dev, 1, rkrv,
                [=] __device__(i64, i64 idx, double* acc) {
                  const int k = static_cast<int>(idx % rk);
                  const double zv = static_cast<double>(d_zt_f[idx]);
                  acc[0] += dyson_f_scalar(ev_b[k], true) * (zv * zv);
                },
                d_tr + b);
          }
        }
      }
      std::vector<double> h_tr(bc);
      dev.download(h_tr.data(), d_tr, static_cast<std::size_t>(bc) * sizeof(double));
      for (int b = 0; b < bc; ++b) ec_dyson -= (weights_b[b0 + b] / kTwoPi) * h_tr[b];
      if (timers) timers->t_trace += elapsed_s(t0_tr);
    }
    return;
  }

  // Full-rank direct-FP32 path (when r_K >= 0.85 * n or n < 128): direct FP32 spotrf + ssyevd!
  const bool expect_f32_eigh_full = will_use_f32_eigh(dev, n);
  const std::size_t free_ev = dev.arena().capacity() - dev.arena().used();
  const std::size_t fb64_per_b_full =
      expect_f32_eigh_full ? 0ULL : (static_cast<std::size_t>(n2) + static_cast<std::size_t>(n)) * sizeof(double);
  const std::size_t fb64_fixed_full = expect_f32_eigh_full ? 0ULL : (3ULL * static_cast<std::size_t>(n2) * sizeof(double));
  const std::size_t per_b_bytes = (2ULL * static_cast<std::size_t>(n2)) * sizeof(float) + fb64_per_b_full;
  const std::size_t fixed_ev =
      (2ULL * static_cast<std::size_t>(n2) + static_cast<std::size_t>(rvn)) * sizeof(float) + fb64_fixed_full +
      (32ULL << 20);
  const int b_ev = (free_ev > fixed_ev)
                       ? std::clamp<int>(static_cast<int>((free_ev - fixed_ev) / std::max<std::size_t>(per_b_bytes, 1ULL)), 1, bm)
                       : 1;
  float* d_k_f = dev.arena().alloc<float>(n2);
  parallel_for(dev, n2, [=] __device__(i64 q) { d_k_f[q] = static_cast<float>(d_k_aux[q]); });

  for (int b0 = 0; b0 < bm; b0 += b_ev) {
    const int bc = std::min(b_ev, bm - b0);
    ArenaScope sc_ev(dev.arena());
    float* d_l_f = d_pi0_batch_f + static_cast<i64>(b0) * n2;
    {
      const auto t0_fac = Clock::now();
      batch_pi0_factor_f32(dev, n, bc, d_l_f, d_l_f, allow_chol);
      if (timers) {
        dev.sync();
        timers->t_pi0_factor += elapsed_s(t0_fac);
      }
    }

    const auto t0_xb = Clock::now();
    float* d_x_f = dev.arena().alloc<float>(static_cast<i64>(bc) * n2);
    {
      ArenaScope sc_x(dev.arena());
      float* d_t_f = dev.arena().alloc<float>(n2);
      for (int b = 0; b < bc; ++b) {
        const float* lb = d_l_f + b * n2;
        float* xb = d_x_f + b * n2;
        gemm_batched(dev, 'N', 'N', n, n, n, 1.0f, d_k_f, n, 0, lb, n, 0, 0.0f, d_t_f, n, 0, 1);
        gemm_batched(dev, 'T', 'N', n, n, n, 1.0f, lb, n, 0, d_t_f, n, 0, 0.0f, xb, n, 0, 1);
        parallel_for(dev, n2, [=] __device__(i64 q) {
          const int r = static_cast<int>(q % n), c = static_cast<int>(q / n);
          if (r < c) {
            const float v = 0.5f * (xb[q] + xb[c + static_cast<i64>(r) * n]);
            xb[q] = v;
            xb[c + static_cast<i64>(r) * n] = v;
          }
        });
      }
    }
    if (timers) {
      dev.sync();
      timers->t_x_build += elapsed_s(t0_xb);
    }

    const auto t0_eig = Clock::now();
    float* d_evals_f = dev.arena().alloc<float>(static_cast<i64>(bc) * n);
    double* d_evals_d = nullptr;
    std::vector<float> h_ev_f;
    const bool f32_ok = batch_sym_eigh_f32(dev, n, bc, d_x_f, d_evals_f, &h_ev_f);
    if (f32_ok) {
      if (timers) timers->t_syevd += elapsed_s(t0_eig);
      for (int b = 0; b < bc; ++b) {
        x_min_seen = std::min(x_min_seen, static_cast<double>(h_ev_f[static_cast<std::size_t>(b) * n]));
      }
    } else {
      // Allocate d_evals_d OUTSIDE sc_prom so eigenvalues stay live through Step 5 while d_x64 is popped!
      d_evals_d = dev.arena().alloc<double>(static_cast<i64>(bc) * n);
      ArenaScope sc_prom(dev.arena());
      double* d_x64 = dev.arena().alloc<double>(static_cast<i64>(bc) * n2);
      parallel_for(dev, static_cast<i64>(bc) * n2, [=] __device__(i64 q) { d_x64[q] = static_cast<double>(d_x_f[q]); });
      std::vector<double> h_ev;
      batch_sym_eigh(dev, n, bc, d_x64, d_evals_d, &h_ev);
      if (timers) timers->t_syevd += elapsed_s(t0_eig);
      for (int b = 0; b < bc; ++b) {
        x_min_seen = std::min(x_min_seen, h_ev[static_cast<std::size_t>(b) * n]);
      }
      parallel_for(dev, static_cast<i64>(bc) * n2, [=] __device__(i64 q) { d_x_f[q] = static_cast<float>(d_x64[q]); });
    }

    const auto t0_tr = Clock::now();
    double* d_tr = dev.arena().alloc<double>(bc);
    {
      ArenaScope sc_tr(dev.arena());
      float* d_a_f = dev.arena().alloc<float>(rvn);
      float* d_z_f = dev.arena().alloc<float>(rvn);
      for (int b = 0; b < bc; ++b) {
        gemm_batched(dev, 'T', 'N', rv, n, n, 1.0f, vfac.d_lv_f, n, 0, d_l_f + b * n2, n, 0, 0.0f, d_a_f, rv, 0, 1);
        gemm_batched(dev, 'N', 'N', rv, n, n, 1.0f, d_a_f, rv, 0, d_x_f + b * n2, n, 0, 0.0f, d_z_f, rv, 0, 1);
        if (f32_ok) {
          const float* ev_b = d_evals_f + static_cast<i64>(b) * n;
          reduce_rows_tiled_k<1>(
              dev, 1, rvn,
              [=] __device__(i64, i64 idx, double* acc) {
                const int k = static_cast<int>(idx / rv);
                const double zv = static_cast<double>(d_z_f[idx]);
                acc[0] += dyson_f_scalar(static_cast<double>(ev_b[k]), true) * (zv * zv);
              },
              d_tr + b);
        } else {
          const double* ev_b = d_evals_d + static_cast<i64>(b) * n;
          reduce_rows_tiled_k<1>(
              dev, 1, rvn,
              [=] __device__(i64, i64 idx, double* acc) {
                const int k = static_cast<int>(idx / rv);
                const double zv = static_cast<double>(d_z_f[idx]);
                acc[0] += dyson_f_scalar(ev_b[k], true) * (zv * zv);
              },
              d_tr + b);
        }
      }
    }
    std::vector<double> h_tr(bc);
    dev.download(h_tr.data(), d_tr, static_cast<std::size_t>(bc) * sizeof(double));
    for (int b = 0; b < bc; ++b) ec_dyson -= (weights_b[b0 + b] / kTwoPi) * h_tr[b];
    if (timers) timers->t_trace += elapsed_s(t0_tr);
  }
}

// Evaluate one frequency batch [0..bm) for closed-shell RKS (or 1-active-spin UKS) Dyson + dRPA.
// d_pi0_batch (bm x n x n) is overwritten.
void eval_dyson_batch_rks(Device& dev, int n, int bm, double* d_pi0_batch, const VloFactor& vfac,
                          const double* d_k_aux, const double* weights_b, bool is_drpa, bool allow_chol, bool use_f32,
                          int ozaki_slices, double& ec_drpa, double& ec_dyson, double& x_min_seen,
                          DysonSubTimers* timers = nullptr) {
  if (bm <= 0 || n <= 0) return;
  const int rv = vfac.r_v;
  const i64 n2 = static_cast<i64>(n) * n;
  const i64 rv2 = static_cast<i64>(rv) * rv;
  const i64 rvn = static_cast<i64>(rv) * n;
  ArenaScope sc(dev.arena());

  if (is_drpa) {
    // Pure LR-dRPA: exact Sylvester identity ln det(I + Pi0^{1/2} V Pi0^{1/2}) = ln det(I_{rv} + L_v^T Pi0 L_v)!
    // ZERO batch_pi0_factor, ZERO syevd! ONE stacked L_v^T @ Pi0_all GEMM + rv x rv Cholesky!
    const auto t0_tr = Clock::now();
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2);
    if (use_f32) {
      float* d_pi_f = dev.arena().alloc<float>(static_cast<i64>(bm) * n2);
      float* d_t_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rvn);
      float* d_g_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rv2);
      parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 q) { d_pi_f[q] = static_cast<float>(d_pi0_batch[q]); });
      gemm_batched(dev, 'T', 'N', rv, bm * n, n, 1.0f, vfac.d_lv_f, n, 0, d_pi_f, n, 0, 0.0f, d_t_f, rv, 0, 1);
      gemm_batched(dev, 'N', 'N', rv, rv, n, 1.0f, d_t_f, rv, rvn, vfac.d_lv_f, n, 0, 0.0f, d_g_f, rv, rv2, bm);
      parallel_for(dev, static_cast<i64>(bm) * rv2, [=] __device__(i64 q) { d_g[q] = static_cast<double>(d_g_f[q]); });
    } else {
      double* d_t = dev.arena().alloc<double>(static_cast<i64>(bm) * rvn);
      dgemm_dispatch(dev, 'T', 'N', rv, bm * n, n, 1.0, vfac.d_lv, n, d_pi0_batch, n, 0.0, d_t, rv, ozaki_slices);
      dgemm_batched_fast(dev, 'N', 'N', rv, rv, n, 1.0, d_t, rv, rvn, vfac.d_lv, n, 0, 0.0, d_g, rv, rv2, bm,
                         ozaki_slices);
    }
    if (timers) {
      dev.sync();
      timers->t_trace += elapsed_s(t0_tr);
    }
    const auto t0_dr = Clock::now();
    const double d_ec = eval_drpa_cholesky_batch(dev, rv, bm, d_g, weights_b);
    if (timers) timers->t_drpa += elapsed_s(t0_dr);
    ec_drpa += d_ec;
    ec_dyson += d_ec;
    x_min_seen = std::min(x_min_seen, 0.0);
    return;
  }

  // Reuse d_pi0_batch as d_xbatch (no longer needed after batch_pi0_factor!).
  // In FP32, allocate d_l_f outside a temporary scope and release FP64 d_l_tmp immediately after casting
  // so X assembly and trace/Sylvester evaluation save bm * n^2 * 8 bytes of peak arena memory.
  float* d_l_f = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(bm) * n2) : nullptr;
  double* d_l = use_f32 ? nullptr : dev.arena().alloc<double>(static_cast<i64>(bm) * n2);
  {
    const auto t0_fac = Clock::now();
    ArenaScope sc_fac(dev.arena());
    double* d_l_tmp = use_f32 ? dev.arena().alloc<double>(static_cast<i64>(bm) * n2) : d_l;
    batch_pi0_factor(dev, n, bm, d_pi0_batch, d_l_tmp, allow_chol, use_f32);
    if (use_f32) {
      parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 q) { d_l_f[q] = static_cast<float>(d_l_tmp[q]); });
    }
    if (timers) {
      dev.sync();
      timers->t_pi0_factor += elapsed_s(t0_fac);
    }
  }

  const auto t0_xb = Clock::now();
  double* d_xbatch = d_pi0_batch;
  double* d_evals = dev.arena().alloc<double>(static_cast<i64>(bm) * n);
  double* d_tr = dev.arena().alloc<double>(bm);

  // Assemble X[b] = L[b]^T @ K @ L[b] (stacked T_all = K @ L_all in ONE GEMM!).
  bool f32_eigh_used = false;
  float* d_xf_alias = use_f32 ? reinterpret_cast<float*>(d_pi0_batch) : nullptr;
  float* d_evals_f = nullptr;
  if (use_f32) {
    {
      ArenaScope sc_x(dev.arena());
      float* d_k_f = dev.arena().alloc<float>(n2);
      float* d_t_f = dev.arena().alloc<float>(static_cast<i64>(bm) * n2);
      float* d_x_f = dev.arena().alloc<float>(static_cast<i64>(bm) * n2);
      parallel_for(dev, n2, [=] __device__(i64 q) { d_k_f[q] = static_cast<float>(d_k_aux[q]); });
      // Native FP32 SIMT SGEMM (~24 TFLOP/s, 24-bit mantissa, ~0.6 ms total for 20 x 546^3!).
      gemm_batched(dev, 'N', 'N', n, bm * n, n, 1.0f, d_k_f, n, 0, d_l_f, n, 0, 0.0f, d_t_f, n, 0, 1);
      gemm_batched(dev, 'T', 'N', n, n, n, 1.0f, d_l_f, n, n2, d_t_f, n, n2, 0.0f, d_x_f, n, n2, bm);
      // Symmetrize into aliased d_pi0_batch (first half holds bm*n*n floats) for direct FP32 ssyevd.
      parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 gid) {
        const i64 b = gid / n2;
        const i64 idx = gid - b * n2;
        const int p = static_cast<int>(idx % n);
        const int q = static_cast<int>(idx / n);
        const float* xb = d_x_f + b * n2;
        d_xf_alias[gid] = 0.5f * (xb[idx] + xb[q + static_cast<i64>(p) * n]);
      });
    }
    if (timers) {
      dev.sync();
      timers->t_x_build += elapsed_s(t0_xb);
    }
    const auto t0_eig = Clock::now();
    d_evals_f = dev.arena().alloc<float>(static_cast<i64>(bm) * n);
    std::vector<float> h_ev_f;
    f32_eigh_used = batch_sym_eigh_f32(dev, n, bm, d_xf_alias, d_evals_f, &h_ev_f);
    if (f32_eigh_used) {
      if (timers) timers->t_syevd += elapsed_s(t0_eig);
      for (int b = 0; b < bm; ++b) {
        x_min_seen = std::min(x_min_seen, static_cast<double>(h_ev_f[static_cast<std::size_t>(b) * n]));
      }
    } else {
      // Fallback: promote aliased FP32 X to FP64 d_xbatch in reverse order (safe in-place since d_xbatch == d_xf_alias).
      {
        ArenaScope sc_prom(dev.arena());
        float* d_copy = dev.arena().alloc<float>(static_cast<i64>(bm) * n2);
        dev.copy(d_copy, d_xf_alias, static_cast<std::size_t>(bm) * static_cast<std::size_t>(n2) * sizeof(float));
        parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 gid) {
          d_xbatch[gid] = static_cast<double>(d_copy[gid]);
        });
      }
      std::vector<double> h_ev;
      batch_sym_eigh(dev, n, bm, d_xbatch, d_evals, &h_ev);
      if (timers) timers->t_syevd += elapsed_s(t0_eig);
      for (int b = 0; b < bm; ++b) {
        x_min_seen = std::min(x_min_seen, h_ev[static_cast<std::size_t>(b) * n]);
      }
    }
  } else {
    {
      ArenaScope sc_x(dev.arena());
      double* d_t = dev.arena().alloc<double>(static_cast<i64>(bm) * n2);
      dgemm_dispatch(dev, 'N', 'N', n, bm * n, n, 1.0, d_k_aux, n, d_l, n, 0.0, d_t, n, ozaki_slices);
      dgemm_batched_fast(dev, 'T', 'N', n, n, n, 1.0, d_l, n, n2, d_t, n, n2, 0.0, d_xbatch, n, n2, bm, ozaki_slices);
      symmetrize_batch_inplace(dev, n, bm, d_xbatch);
    }
    if (timers) {
      dev.sync();
      timers->t_x_build += elapsed_s(t0_xb);
    }
    const auto t0_eig = Clock::now();
    std::vector<double> h_ev;
    batch_sym_eigh(dev, n, bm, d_xbatch, d_evals, &h_ev);
    if (timers) timers->t_syevd += elapsed_s(t0_eig);
    for (int b = 0; b < bm; ++b) {
      x_min_seen = std::min(x_min_seen, h_ev[static_cast<std::size_t>(b) * n]);
    }
  }

  // Factored M_0 = A^T A with A_all = L_v^T @ L_all (rv x bm*n):
  //   Z[b] = A[b] @ W[b] (rv x n) => Tr[M_0[b] f(X[b])] = sum_{p,k} f(x_{b,k}) * Z[b,p,k]^2 (ZERO M_0 matrix!)
  //   G[b] = A[b] @ A[b]^T (rv x rv) => exact Sylvester dRPA on smaller rv x rv!
  const auto t0_tr = Clock::now();
  double* d_g = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2);
  if (use_f32) {
    ArenaScope sc_tr(dev.arena());
    float* d_a_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rvn);
    float* d_w_f = f32_eigh_used ? d_xf_alias : dev.arena().alloc<float>(static_cast<i64>(bm) * n2);
    float* d_z_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rvn);
    float* d_g_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rv2);
    if (!f32_eigh_used) {
      parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 q) { d_w_f[q] = static_cast<float>(d_xbatch[q]); });
    }
    gemm_batched(dev, 'T', 'N', rv, bm * n, n, 1.0f, vfac.d_lv_f, n, 0, d_l_f, n, 0, 0.0f, d_a_f, rv, 0, 1);
    gemm_batched(dev, 'N', 'N', rv, n, n, 1.0f, d_a_f, rv, rvn, d_w_f, n, n2, 0.0f, d_z_f, rv, rvn, bm);
    if (f32_eigh_used) {
      reduce_rows_tiled_k<1>(
          dev, bm, rvn,
          [=] __device__(i64 b, i64 idx, double* acc) {
            const int k = static_cast<int>(idx / rv);
            const double zv = static_cast<double>(d_z_f[b * rvn + idx]);
            acc[0] += dyson_f_scalar(static_cast<double>(d_evals_f[b * n + k]), true) * (zv * zv);
          },
          d_tr);
    } else {
      reduce_rows_tiled_k<1>(
          dev, bm, rvn,
          [=] __device__(i64 b, i64 idx, double* acc) {
            const int k = static_cast<int>(idx / rv);
            const double zv = static_cast<double>(d_z_f[b * rvn + idx]);
            acc[0] += dyson_f_scalar(d_evals[b * n + k], true) * (zv * zv);
          },
          d_tr);
    }
    gemm_batched(dev, 'N', 'T', rv, rv, n, 1.0f, d_a_f, rv, rvn, d_a_f, rv, rvn, 0.0f, d_g_f, rv, rv2, bm);
    parallel_for(dev, static_cast<i64>(bm) * rv2, [=] __device__(i64 q) { d_g[q] = static_cast<double>(d_g_f[q]); });
  } else {
    ArenaScope sc_tr(dev.arena());
    double* d_a = dev.arena().alloc<double>(static_cast<i64>(bm) * rvn);
    double* d_z = dev.arena().alloc<double>(static_cast<i64>(bm) * rvn);
    dgemm_dispatch(dev, 'T', 'N', rv, bm * n, n, 1.0, vfac.d_lv, n, d_l, n, 0.0, d_a, rv, ozaki_slices);
    dgemm_batched_fast(dev, 'N', 'N', rv, n, n, 1.0, d_a, rv, rvn, d_xbatch, n, n2, 0.0, d_z, rv, rvn, bm,
                       ozaki_slices);
    reduce_rows_tiled_k<1>(
        dev, bm, rvn,
        [=] __device__(i64 b, i64 idx, double* acc) {
          const int k = static_cast<int>(idx / rv);
          const double zv = d_z[b * rvn + idx];
          acc[0] += dyson_f_scalar(d_evals[b * n + k], true) * (zv * zv);
        },
        d_tr);
    dgemm_batched_fast(dev, 'N', 'T', rv, rv, n, 1.0, d_a, rv, rvn, d_a, rv, rvn, 0.0, d_g, rv, rv2, bm, ozaki_slices);
  }

  std::vector<double> h_tr(bm);
  dev.download(h_tr.data(), d_tr, static_cast<std::size_t>(bm) * sizeof(double));
  for (int b = 0; b < bm; ++b) {
    ec_dyson -= (weights_b[b] / kTwoPi) * h_tr[b];
  }
  if (timers) timers->t_trace += elapsed_s(t0_tr);

  const auto t0_dr = Clock::now();
  ec_drpa += eval_drpa_cholesky_batch(dev, rv, bm, d_g, weights_b);
  if (timers) timers->t_drpa += elapsed_s(t0_dr);
}

// Evaluate one frequency batch [0..bm) for spin-polarized UKS (both alpha and beta active).
// Uses low-rank M_0 = A_tot^T A_tot where A_tot = [L_v^T L_a, L_v^T L_b] (rv x 2n):
//   - ZERO 2n x 2n d_m0 or d_tmp_t allocations (2.5x lower UKS VRAM!)
//   - 4x fewer FLOPs on trace contraction Z = A_tot @ W (rv x 2n vs 2n x 2n x 2n)
//   - 8x faster dRPA Cholesky on rv x rv G = A_a A_a^T + A_b A_b^T instead of 2n x 2n!
void eval_dyson_batch_uks_both(Device& dev, int n, int bm, double* d_pia_batch, double* d_pib_batch,
                               const VloFactor& vfac, const double* d_kaa, const double* d_kbb, const double* d_kab,
                               const double* weights_b, bool is_drpa, bool allow_chol_a, bool allow_chol_b,
                               bool use_f32, int ozaki_slices, double& ec_drpa, double& ec_dyson, double& x_min_seen,
                               DysonSubTimers* timers = nullptr) {
  if (bm <= 0 || n <= 0) return;
  const i64 n2 = static_cast<i64>(n) * n;
  if (is_drpa) {
    // Exact Sylvester identity for pure dRPA: Pi_tot = Pi_a + Pi_b collapses 2n x 2n -> rv x rv!
    parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 idx) { d_pia_batch[idx] += d_pib_batch[idx]; });
    eval_dyson_batch_rks(dev, n, bm, d_pia_batch, vfac, nullptr, weights_b, true, allow_chol_a || allow_chol_b, use_f32,
                         ozaki_slices, ec_drpa, ec_dyson, x_min_seen, timers);
    return;
  }

  const int rv = vfac.r_v;
  const int ntot = 2 * n;
  const i64 nt2 = static_cast<i64>(ntot) * ntot;
  const i64 rv2 = static_cast<i64>(rv) * rv;
  const i64 rvn = static_cast<i64>(rv) * n;
  const i64 rv2n = static_cast<i64>(rv) * ntot;
  ArenaScope sc(dev.arena());

  // In FP32, release FP64 d_la_tmp / d_lb_tmp right after casting to d_la_f / d_lb_f.
  float* d_la_f = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(bm) * n2) : nullptr;
  float* d_lb_f = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(bm) * n2) : nullptr;
  double* d_la = use_f32 ? nullptr : dev.arena().alloc<double>(static_cast<i64>(bm) * n2);
  double* d_lb = use_f32 ? nullptr : dev.arena().alloc<double>(static_cast<i64>(bm) * n2);
  {
    const auto t0_fac = Clock::now();
    ArenaScope sc_fac(dev.arena());
    double* d_la_tmp = use_f32 ? dev.arena().alloc<double>(static_cast<i64>(bm) * n2) : d_la;
    double* d_lb_tmp = use_f32 ? dev.arena().alloc<double>(static_cast<i64>(bm) * n2) : d_lb;
    batch_pi0_factor(dev, n, bm, d_pia_batch, d_la_tmp, allow_chol_a, use_f32);
    batch_pi0_factor(dev, n, bm, d_pib_batch, d_lb_tmp, allow_chol_b, use_f32);
    if (use_f32) {
      parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 q) {
        d_la_f[q] = static_cast<float>(d_la_tmp[q]);
        d_lb_f[q] = static_cast<float>(d_lb_tmp[q]);
      });
    }
    if (timers) {
      dev.sync();
      timers->t_pi0_factor += elapsed_s(t0_fac);
    }
  }
  double* d_x = dev.arena().alloc<double>(static_cast<i64>(bm) * nt2);
  double* d_evals = dev.arena().alloc<double>(static_cast<i64>(bm) * ntot);
  double* d_tr = dev.arena().alloc<double>(bm);

  const auto t0_xb = Clock::now();
  auto place_batch_block_d = [&](double* dst, int r0, int c0, const double* src, bool transpose) {
    parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 gid) {
      const i64 b = gid / n2;
      const i64 idx = gid - b * n2;
      const int r = static_cast<int>(idx % n);
      const int c = static_cast<int>(idx / n);
      const double* sb = src + b * n2;
      const double val = transpose ? sb[c + static_cast<i64>(r) * n] : sb[idx];
      dst[b * nt2 + (r0 + r) + static_cast<i64>(c0 + c) * ntot] = val;
    });
  };
  auto place_batch_block_f = [&](double* dst, int r0, int c0, const float* src, bool transpose) {
    parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 gid) {
      const i64 b = gid / n2;
      const i64 idx = gid - b * n2;
      const int r = static_cast<int>(idx % n);
      const int c = static_cast<int>(idx / n);
      const float* sb = src + b * n2;
      const double val = static_cast<double>(transpose ? sb[c + static_cast<i64>(r) * n] : sb[idx]);
      dst[b * nt2 + (r0 + r) + static_cast<i64>(c0 + c) * ntot] = val;
    });
  };

  // Assemble 2n x 2n X = [[La^T Kaa La, La^T Kab Lb], [Lb^T Kab La, Lb^T Kbb Lb]].
  if (use_f32) {
    ArenaScope sc_x(dev.arena());
    float* d_k_f = dev.arena().alloc<float>(n2);
    float* d_tmp_f = dev.arena().alloc<float>(static_cast<i64>(bm) * n2);
    float* d_blk_f = dev.arena().alloc<float>(static_cast<i64>(bm) * n2);

    parallel_for(dev, n2, [=] __device__(i64 q) { d_k_f[q] = static_cast<float>(d_kaa[q]); });
    gemm_batched(dev, 'N', 'N', n, bm * n, n, 1.0f, d_k_f, n, 0, d_la_f, n, 0, 0.0f, d_tmp_f, n, 0, 1);
    gemm_batched(dev, 'T', 'N', n, n, n, 1.0f, d_la_f, n, n2, d_tmp_f, n, n2, 0.0f, d_blk_f, n, n2, bm);
    place_batch_block_f(d_x, 0, 0, d_blk_f, false);

    parallel_for(dev, n2, [=] __device__(i64 q) { d_k_f[q] = static_cast<float>(d_kbb[q]); });
    gemm_batched(dev, 'N', 'N', n, bm * n, n, 1.0f, d_k_f, n, 0, d_lb_f, n, 0, 0.0f, d_tmp_f, n, 0, 1);
    gemm_batched(dev, 'T', 'N', n, n, n, 1.0f, d_lb_f, n, n2, d_tmp_f, n, n2, 0.0f, d_blk_f, n, n2, bm);
    place_batch_block_f(d_x, n, n, d_blk_f, false);

    parallel_for(dev, n2, [=] __device__(i64 q) { d_k_f[q] = static_cast<float>(d_kab[q]); });
    gemm_batched(dev, 'N', 'N', n, bm * n, n, 1.0f, d_k_f, n, 0, d_lb_f, n, 0, 0.0f, d_tmp_f, n, 0, 1);
    gemm_batched(dev, 'T', 'N', n, n, n, 1.0f, d_la_f, n, n2, d_tmp_f, n, n2, 0.0f, d_blk_f, n, n2, bm);
    place_batch_block_f(d_x, 0, n, d_blk_f, false);
    place_batch_block_f(d_x, n, 0, d_blk_f, true);
  } else {
    ArenaScope sc_x(dev.arena());
    double* d_tmp_n = dev.arena().alloc<double>(static_cast<i64>(bm) * n2);
    double* d_blk = dev.arena().alloc<double>(static_cast<i64>(bm) * n2);

    dgemm_dispatch(dev, 'N', 'N', n, bm * n, n, 1.0, d_kaa, n, d_la, n, 0.0, d_tmp_n, n, ozaki_slices);
    dgemm_batched_fast(dev, 'T', 'N', n, n, n, 1.0, d_la, n, n2, d_tmp_n, n, n2, 0.0, d_blk, n, n2, bm, ozaki_slices);
    place_batch_block_d(d_x, 0, 0, d_blk, false);

    dgemm_dispatch(dev, 'N', 'N', n, bm * n, n, 1.0, d_kbb, n, d_lb, n, 0.0, d_tmp_n, n, ozaki_slices);
    dgemm_batched_fast(dev, 'T', 'N', n, n, n, 1.0, d_lb, n, n2, d_tmp_n, n, n2, 0.0, d_blk, n, n2, bm, ozaki_slices);
    place_batch_block_d(d_x, n, n, d_blk, false);

    dgemm_dispatch(dev, 'N', 'N', n, bm * n, n, 1.0, d_kab, n, d_lb, n, 0.0, d_tmp_n, n, ozaki_slices);
    dgemm_batched_fast(dev, 'T', 'N', n, n, n, 1.0, d_la, n, n2, d_tmp_n, n, n2, 0.0, d_blk, n, n2, bm, ozaki_slices);
    place_batch_block_d(d_x, 0, n, d_blk, false);
    place_batch_block_d(d_x, n, 0, d_blk, true);
  }
  symmetrize_batch_inplace(dev, ntot, bm, d_x);
  if (timers) {
    dev.sync();
    timers->t_x_build += elapsed_s(t0_xb);
  }

  const auto t0_eig = Clock::now();
  std::vector<double> h_ev;
  batch_sym_eigh(dev, ntot, bm, d_x, d_evals, &h_ev);
  if (timers) timers->t_syevd += elapsed_s(t0_eig);
  for (int b = 0; b < bm; ++b) {
    x_min_seen = std::min(x_min_seen, h_ev[static_cast<std::size_t>(b) * ntot]);
  }

  // Factored UKS M_0 = A_tot^T A_tot with A_tot[b] = [A_a[b], A_b[b]] (rv x 2n) and G[b] = A_tot[b] A_tot[b]^T (rv x rv)!
  const auto t0_tr = Clock::now();
  double* d_g = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2);
  if (use_f32) {
    ArenaScope sc_tr(dev.arena());
    float* d_aa_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rvn);
    float* d_ab_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rvn);
    float* d_atot_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rv2n);
    float* d_w_f = dev.arena().alloc<float>(static_cast<i64>(bm) * nt2);
    float* d_z_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rv2n);
    float* d_g_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rv2);
    gemm_batched(dev, 'T', 'N', rv, bm * n, n, 1.0f, vfac.d_lv_f, n, 0, d_la_f, n, 0, 0.0f, d_aa_f, rv, 0, 1);
    gemm_batched(dev, 'T', 'N', rv, bm * n, n, 1.0f, vfac.d_lv_f, n, 0, d_lb_f, n, 0, 0.0f, d_ab_f, rv, 0, 1);
    parallel_for(dev, static_cast<i64>(bm) * rvn, [=] __device__(i64 gid) {
      const i64 b = gid / rvn;
      const i64 idx = gid - b * rvn;
      d_atot_f[b * rv2n + idx] = d_aa_f[gid];
      d_atot_f[b * rv2n + rvn + idx] = d_ab_f[gid];
    });
    parallel_for(dev, static_cast<i64>(bm) * nt2, [=] __device__(i64 q) { d_w_f[q] = static_cast<float>(d_x[q]); });
    gemm_batched(dev, 'N', 'N', rv, ntot, ntot, 1.0f, d_atot_f, rv, rv2n, d_w_f, ntot, nt2, 0.0f, d_z_f, rv, rv2n, bm);
    reduce_rows_tiled_k<1>(
        dev, bm, rv2n,
        [=] __device__(i64 b, i64 idx, double* acc) {
          const int k = static_cast<int>(idx / rv);
          const double zv = static_cast<double>(d_z_f[b * rv2n + idx]);
          acc[0] += dyson_f_scalar(d_evals[b * ntot + k], true) * (zv * zv);
        },
        d_tr);
    gemm_batched(dev, 'N', 'T', rv, rv, ntot, 1.0f, d_atot_f, rv, rv2n, d_atot_f, rv, rv2n, 0.0f, d_g_f, rv, rv2, bm);
    parallel_for(dev, static_cast<i64>(bm) * rv2, [=] __device__(i64 q) { d_g[q] = static_cast<double>(d_g_f[q]); });
  } else {
    ArenaScope sc_tr(dev.arena());
    double* d_aa = dev.arena().alloc<double>(static_cast<i64>(bm) * rvn);
    double* d_ab = dev.arena().alloc<double>(static_cast<i64>(bm) * rvn);
    double* d_atot = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2n);
    double* d_z = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2n);
    dgemm_dispatch(dev, 'T', 'N', rv, bm * n, n, 1.0, vfac.d_lv, n, d_la, n, 0.0, d_aa, rv, ozaki_slices);
    dgemm_dispatch(dev, 'T', 'N', rv, bm * n, n, 1.0, vfac.d_lv, n, d_lb, n, 0.0, d_ab, rv, ozaki_slices);
    parallel_for(dev, static_cast<i64>(bm) * rvn, [=] __device__(i64 gid) {
      const i64 b = gid / rvn;
      const i64 idx = gid - b * rvn;
      d_atot[b * rv2n + idx] = d_aa[gid];
      d_atot[b * rv2n + rvn + idx] = d_ab[gid];
    });
    dgemm_batched_fast(dev, 'N', 'N', rv, ntot, ntot, 1.0, d_atot, rv, rv2n, d_x, ntot, nt2, 0.0, d_z, rv, rv2n, bm,
                       ozaki_slices);
    reduce_rows_tiled_k<1>(
        dev, bm, rv2n,
        [=] __device__(i64 b, i64 idx, double* acc) {
          const int k = static_cast<int>(idx / rv);
          const double zv = d_z[b * rv2n + idx];
          acc[0] += dyson_f_scalar(d_evals[b * ntot + k], true) * (zv * zv);
        },
        d_tr);
    dgemm_batched_fast(dev, 'N', 'T', rv, rv, ntot, 1.0, d_atot, rv, rv2n, d_atot, rv, rv2n, 0.0, d_g, rv, rv2, bm,
                       ozaki_slices);
  }

  std::vector<double> h_tr(bm);
  dev.download(h_tr.data(), d_tr, static_cast<std::size_t>(bm) * sizeof(double));
  for (int b = 0; b < bm; ++b) {
    ec_dyson -= (weights_b[b] / kTwoPi) * h_tr[b];
  }
  if (timers) timers->t_trace += elapsed_s(t0_tr);

  const auto t0_dr = Clock::now();
  ec_drpa += eval_drpa_cholesky_batch(dev, rv, bm, d_g, weights_b);
  if (timers) timers->t_drpa += elapsed_s(t0_dr);
}

// Non-destructive projection M[b] = L_mr^T @ Pi0[b] @ L_mr (bm x r_mr x r_mr, FP64 col-major) for MR-OS-Ring.
void project_pi0_to_mr_batch(Device& dev, int n, int bm, const double* d_pi0_batch, const VloFactor& vfac_mr,
                             bool use_f32, int ozaki_slices, double* d_m_out) {
  const int rmr = vfac_mr.r_v;
  if (bm <= 0 || n <= 0 || rmr <= 0) return;
  const i64 n2 = static_cast<i64>(n) * n;
  const i64 rmr2 = static_cast<i64>(rmr) * rmr;
  const i64 rmrn = static_cast<i64>(rmr) * n;
  ArenaScope sc(dev.arena());
  if (use_f32) {
    float* d_pi_f = dev.arena().alloc<float>(static_cast<i64>(bm) * n2);
    float* d_t_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rmrn);
    float* d_m_f = dev.arena().alloc<float>(static_cast<i64>(bm) * rmr2);
    parallel_for(dev, static_cast<i64>(bm) * n2, [=] __device__(i64 q) { d_pi_f[q] = static_cast<float>(d_pi0_batch[q]); });
    gemm_batched(dev, 'T', 'N', rmr, bm * n, n, 1.0f, vfac_mr.d_lv_f, n, 0, d_pi_f, n, 0, 0.0f, d_t_f, rmr, 0, 1);
    gemm_batched(dev, 'N', 'N', rmr, rmr, n, 1.0f, d_t_f, rmr, rmrn, vfac_mr.d_lv_f, n, 0, 0.0f, d_m_f, rmr, rmr2, bm);
    parallel_for(dev, static_cast<i64>(bm) * rmr2, [=] __device__(i64 q) { d_m_out[q] = static_cast<double>(d_m_f[q]); });
  } else {
    double* d_t = dev.arena().alloc<double>(static_cast<i64>(bm) * rmrn);
    dgemm_dispatch(dev, 'T', 'N', rmr, bm * n, n, 1.0, vfac_mr.d_lv, n, d_pi0_batch, n, 0.0, d_t, rmr, ozaki_slices);
    dgemm_batched_fast(dev, 'N', 'N', rmr, rmr, n, 1.0, d_t, rmr, rmrn, vfac_mr.d_lv, n, 0, 0.0, d_m_out, rmr, rmr2,
                       bm, ozaki_slices);
  }
}

// Evaluate one frequency batch [0..bm) of zero-sigma^2 MR-OS-Ring for closed-shell RKS:
//   E_c^{MR-OS-Ring} = E_c^{dRPA}(alpha * V_mr, Pi_tot) - 2 * E_c^{dRPA}(0.5 * alpha * V_mr, Pi_tot)
// where vfac_mr already encodes L_mr L_mr^T = alpha * (V(omega_hi) - V(omega_lo)). Non-destructive on d_pi0_batch!
void eval_mros_ring_batch_rks(Device& dev, int n, int bm, const double* d_pi0_batch, const VloFactor& vfac_mr,
                              const double* weights_b, bool use_f32, int ozaki_slices, double& ec_os_hi,
                              double& ec_os_lo) {
  const int rmr = vfac_mr.r_v;
  if (bm <= 0 || n <= 0 || rmr <= 0) return;
  const i64 rmr2 = static_cast<i64>(rmr) * rmr;
  ArenaScope sc(dev.arena());
  double* d_mtot = dev.arena().alloc<double>(static_cast<i64>(bm) * rmr2);
  double* d_mhalf = dev.arena().alloc<double>(static_cast<i64>(bm) * rmr2);
  project_pi0_to_mr_batch(dev, n, bm, d_pi0_batch, vfac_mr, use_f32, ozaki_slices, d_mtot);
  parallel_for(dev, static_cast<i64>(bm) * rmr2, [=] __device__(i64 q) { d_mhalf[q] = 0.5 * d_mtot[q]; });
  ec_os_hi += eval_drpa_cholesky_batch(dev, rmr, bm, d_mtot, weights_b);
  ec_os_lo += 2.0 * eval_drpa_cholesky_batch(dev, rmr, bm, d_mhalf, weights_b);
}

// Evaluate one frequency batch [0..bm) of zero-sigma^2 MR-OS-Ring for spin-polarized UKS (both spins active):
//   E_c^{MR-OS-Ring} = E_c^{dRPA}(alpha * V_mr, Pi_a + Pi_b) - E_c^{dRPA}(alpha * V_mr, Pi_a)
//                    - E_c^{dRPA}(alpha * V_mr, Pi_b).
// Exact 0.0 for 1-electron / fully spin-polarized systems; matches RKS bit-for-bit when Pi_a == Pi_b!
void eval_mros_ring_batch_uks(Device& dev, int n, int bm, const double* d_pia_batch, const double* d_pib_batch,
                              const VloFactor& vfac_mr, const double* weights_b, bool use_f32, int ozaki_slices,
                              double& ec_os_hi, double& ec_os_lo) {
  const int rmr = vfac_mr.r_v;
  if (bm <= 0 || n <= 0 || rmr <= 0) return;
  const i64 rmr2 = static_cast<i64>(rmr) * rmr;
  ArenaScope sc(dev.arena());
  double* d_ma = dev.arena().alloc<double>(static_cast<i64>(bm) * rmr2);
  double* d_mb = dev.arena().alloc<double>(static_cast<i64>(bm) * rmr2);
  double* d_mtot = dev.arena().alloc<double>(static_cast<i64>(bm) * rmr2);
  project_pi0_to_mr_batch(dev, n, bm, d_pia_batch, vfac_mr, use_f32, ozaki_slices, d_ma);
  project_pi0_to_mr_batch(dev, n, bm, d_pib_batch, vfac_mr, use_f32, ozaki_slices, d_mb);
  parallel_for(dev, static_cast<i64>(bm) * rmr2, [=] __device__(i64 q) { d_mtot[q] = d_ma[q] + d_mb[q]; });
  ec_os_hi += eval_drpa_cholesky_batch(dev, rmr, bm, d_mtot, weights_b);
  ec_os_lo += eval_drpa_cholesky_batch(dev, rmr, bm, d_ma, weights_b);
  ec_os_lo += eval_drpa_cholesky_batch(dev, rmr, bm, d_mb, weights_b);
}

// Evaluate one frequency batch [0..bm) of TenXC v7.2 Design B ring_diff for closed-shell RKS:
//   E_c^{MR,v7.2} = c * [R_OS(V_hi) - R_OS(V_lo)],
//   R_OS(V) = E_c^{dRPA}(V, Pi_tot) - 2 * E_c^{dRPA}(0.5 * V, Pi_tot).
// Reuses d_pi0_batch (non-destructively), vfac_lo (already built for Dyson), and the LR total-spin
// dRPA term E_c^{dRPA}(V_lo, Pi_tot) already accumulated into res.ec_drpa by eval_dyson_batch_rks
// (only 3 extra FP64 Cholesky log-determinants per frequency: M_hi, 0.5*M_hi, and compact r_lo x r_lo 0.5*M_lo).
void eval_mros_ring_diff_batch_rks(Device& dev, int n, int bm, const double* d_pi0_batch, const VloFactor& vfac_hi,
                                   const VloFactor& vfac_lo, const double* weights_b, bool use_f32, int ozaki_slices,
                                   double& ec_os_hi, double& ec_ss_lo) {
  if (bm <= 0 || n <= 0) return;
  const int rhi = vfac_hi.r_v;
  if (rhi > 0) {
    const i64 rhi2 = static_cast<i64>(rhi) * rhi;
    ArenaScope sc_hi(dev.arena());
    double* d_mhi = dev.arena().alloc<double>(static_cast<i64>(bm) * rhi2);
    double* d_mhi_half = dev.arena().alloc<double>(static_cast<i64>(bm) * rhi2);
    project_pi0_to_mr_batch(dev, n, bm, d_pi0_batch, vfac_hi, use_f32, ozaki_slices, d_mhi);
    parallel_for(dev, static_cast<i64>(bm) * rhi2, [=] __device__(i64 q) { d_mhi_half[q] = 0.5 * d_mhi[q]; });
    const double e_tot_hi = eval_drpa_cholesky_batch(dev, rhi, bm, d_mhi, weights_b);
    const double e_ss_hi = 2.0 * eval_drpa_cholesky_batch(dev, rhi, bm, d_mhi_half, weights_b);
    ec_os_hi += (e_tot_hi - e_ss_hi);
  }
  const int rlo = vfac_lo.r_v;
  if (rlo > 0) {
    const i64 rlo2 = static_cast<i64>(rlo) * rlo;
    ArenaScope sc_lo(dev.arena());
    double* d_mlo_half = dev.arena().alloc<double>(static_cast<i64>(bm) * rlo2);
    project_pi0_to_mr_batch(dev, n, bm, d_pi0_batch, vfac_lo, use_f32, ozaki_slices, d_mlo_half);
    parallel_for(dev, static_cast<i64>(bm) * rlo2, [=] __device__(i64 q) { d_mlo_half[q] *= 0.5; });
    ec_ss_lo += 2.0 * eval_drpa_cholesky_batch(dev, rlo, bm, d_mlo_half, weights_b);
  }
}

// Evaluate one frequency batch [0..bm) of TenXC v7.2 Design B ring_diff for spin-polarized UKS (both spins active):
//   R_OS(V) = E_c^{dRPA}(V, Pi_a + Pi_b) - E_c^{dRPA}(V, Pi_a) - E_c^{dRPA}(V, Pi_b).
// Reuses d_pia_batch, d_pib_batch, vfac_lo, and res.ec_drpa = E_c^{dRPA}(V_lo, Pi_a + Pi_b) from Dyson
// (5 extra FP64 Cholesky log-determinants per frequency; exact 0.0 for 1-e / fully spin-polarized systems;
// matches RKS identically when Pi_a == Pi_b).
void eval_mros_ring_diff_batch_uks(Device& dev, int n, int bm, const double* d_pia_batch, const double* d_pib_batch,
                                   const VloFactor& vfac_hi, const VloFactor& vfac_lo, const double* weights_b,
                                   bool use_f32, int ozaki_slices, double& ec_os_hi, double& ec_ss_lo) {
  if (bm <= 0 || n <= 0) return;
  const int rhi = vfac_hi.r_v;
  if (rhi > 0) {
    const i64 rhi2 = static_cast<i64>(rhi) * rhi;
    ArenaScope sc_hi(dev.arena());
    double* d_ma = dev.arena().alloc<double>(static_cast<i64>(bm) * rhi2);
    double* d_mb = dev.arena().alloc<double>(static_cast<i64>(bm) * rhi2);
    double* d_mtot = dev.arena().alloc<double>(static_cast<i64>(bm) * rhi2);
    project_pi0_to_mr_batch(dev, n, bm, d_pia_batch, vfac_hi, use_f32, ozaki_slices, d_ma);
    project_pi0_to_mr_batch(dev, n, bm, d_pib_batch, vfac_hi, use_f32, ozaki_slices, d_mb);
    parallel_for(dev, static_cast<i64>(bm) * rhi2, [=] __device__(i64 q) { d_mtot[q] = d_ma[q] + d_mb[q]; });
    const double e_tot_hi = eval_drpa_cholesky_batch(dev, rhi, bm, d_mtot, weights_b);
    const double e_a_hi = eval_drpa_cholesky_batch(dev, rhi, bm, d_ma, weights_b);
    const double e_b_hi = eval_drpa_cholesky_batch(dev, rhi, bm, d_mb, weights_b);
    ec_os_hi += (e_tot_hi - e_a_hi - e_b_hi);
  }
  const int rlo = vfac_lo.r_v;
  if (rlo > 0) {
    const i64 rlo2 = static_cast<i64>(rlo) * rlo;
    ArenaScope sc_lo(dev.arena());
    double* d_ma = dev.arena().alloc<double>(static_cast<i64>(bm) * rlo2);
    double* d_mb = dev.arena().alloc<double>(static_cast<i64>(bm) * rlo2);
    project_pi0_to_mr_batch(dev, n, bm, d_pia_batch, vfac_lo, use_f32, ozaki_slices, d_ma);
    project_pi0_to_mr_batch(dev, n, bm, d_pib_batch, vfac_lo, use_f32, ozaki_slices, d_mb);
    ec_ss_lo += eval_drpa_cholesky_batch(dev, rlo, bm, d_ma, weights_b);
    ec_ss_lo += eval_drpa_cholesky_batch(dev, rlo, bm, d_mb, weights_b);
  }
}

// ============================================================================
// TenXC v8: Strictly-Concave Cross-Spin Log-RPA OS-MR & Virtual-Hole LR-AC-SOSEX
// ============================================================================

void require_mr_screening(double mr_eta, int mr_mode, double omega_lo, double omega_hi, double sigma2, int nomega) {
  LDFT_REQUIRE(mr_eta == 0.0 || (std::abs(mr_eta) < 9.0 / 32.0 && mr_mode == kMrLogRpa &&
                                 omega_hi > omega_lo && std::isfinite(sigma2) && sigma2 > 0.0 && nomega > 0),
               "mr_eta requires |eta| < 9/32, active Log-RPA and finite positive beta");
}

// Projected matrix already includes s = beta/2.  For v9 use one eigensolve
// for both the log and rational trace, also in the tiled and FP32 paths.
double eval_mr_log_batch(Device& dev, int r, int bm, double* d_m, const double* weights, double eta) {
  if (eta == 0.0) return eval_drpa_cholesky_batch(dev, r, bm, d_m, weights);
  ArenaScope sc(dev.arena());
  double* d_ev = dev.arena().alloc<double>(static_cast<i64>(bm) * r);
  std::vector<double> h_ev;
  symmetrize_batch_inplace(dev, r, bm, d_m);
  batch_sym_eigh(dev, r, bm, d_m, d_ev, &h_ev);
  double energy = 0.0;
  for (int b = 0; b < bm; ++b) {
    double trace = 0.0;
    for (int k = 0; k < r; ++k) trace += mr_log_integrand(h_ev[static_cast<i64>(b) * r + k], eta);
    energy += weights[b] * trace / kTwoPi;
  }
  return energy;
}

// Evaluate one frequency batch [0..bm) of TenXC v8 strictly-concave cross-spin Log-RPA OS-MR for RKS:
//   E_c^{Log-OS}(V; beta) = (1 / (2*pi)) int dw sum_k (2 / beta^2) * [ln(1 + beta * sigma_k) - beta * sigma_k]
//                         = (2 / beta^2) * E_c^{dRPA}((0.5 * beta) * V, Pi_tot),
// since for closed-shell RKS sigma_k = 0.5 * eig(V^{1/2} Pi_tot V^{1/2}).
// Pure 2-Cholesky per frequency (0 syevds; faster than ring_diff's 3 Choleskys; eliminates 28-node Laplace!).
// References:
// - Furche, J. Chem. Phys. 129, 114105 (2008) (imaginary-frequency RPA Cholesky log-det).
// - Toulouse, Colonna & Savin, Phys. Rev. A 70, 062505 (2004) (range-separated correlation).
void eval_mros_log_rpa_batch_rks(Device& dev, int n, int bm, const double* d_pi0_batch, const VloFactor& vfac_hi,
                                 const VloFactor& vfac_lo, double mr_beta, double mr_eta, const double* weights_b, bool use_f32,
                                 int ozaki_slices, double& ec_os_hi, double& ec_os_lo) {
  if (bm <= 0 || n <= 0 || mr_beta <= 0.0) return;
  const double s = 0.5 * mr_beta;
  const double pref = 2.0 / (mr_beta * mr_beta);
  const int rhi = vfac_hi.r_v;
  if (rhi > 0) {
    const i64 rhi2 = static_cast<i64>(rhi) * rhi;
    ArenaScope sc_hi(dev.arena());
    double* d_mhi = dev.arena().alloc<double>(static_cast<i64>(bm) * rhi2);
    project_pi0_to_mr_batch(dev, n, bm, d_pi0_batch, vfac_hi, use_f32, ozaki_slices, d_mhi);
    parallel_for(dev, static_cast<i64>(bm) * rhi2, [=] __device__(i64 q) { d_mhi[q] *= s; });
    ec_os_hi += pref * eval_mr_log_batch(dev, rhi, bm, d_mhi, weights_b, mr_eta);
  }
  const int rlo = vfac_lo.r_v;
  if (rlo > 0) {
    const i64 rlo2 = static_cast<i64>(rlo) * rlo;
    ArenaScope sc_lo(dev.arena());
    double* d_mlo = dev.arena().alloc<double>(static_cast<i64>(bm) * rlo2);
    project_pi0_to_mr_batch(dev, n, bm, d_pi0_batch, vfac_lo, use_f32, ozaki_slices, d_mlo);
    parallel_for(dev, static_cast<i64>(bm) * rlo2, [=] __device__(i64 q) { d_mlo[q] *= s; });
    ec_os_lo += pref * eval_mr_log_batch(dev, rlo, bm, d_mlo, weights_b, mr_eta);
  }
}

void eval_mros_log_rpa_batch_rks_f32(Device& dev, int n, int bm, const float* d_pi0_f, const VloFactor& vfac_hi,
                                     const VloFactor& vfac_lo, double mr_beta, double mr_eta, const double* weights_b,
                                     double& ec_os_hi, double& ec_os_lo) {
  if (bm <= 0 || n <= 0 || mr_beta <= 0.0) return;
  const double s = 0.5 * mr_beta;
  const float s_f = static_cast<float>(s);
  const double pref = 2.0 / (mr_beta * mr_beta);
  const i64 n2 = static_cast<i64>(n) * n;
  const bool gpu_chol = !ozaki_enabled(dev) || n > 6144;
  auto run_one = [&](const VloFactor& vf, double& ec_acc) {
    const int r = vf.r_v;
    if (r <= 0 || !vf.d_lv_f) return;
    const i64 r2 = static_cast<i64>(r) * r;
    const i64 rn = static_cast<i64>(r) * n;
    const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
    const std::size_t per_b = static_cast<std::size_t>(rn) * sizeof(float) +
                              static_cast<std::size_t>(r2) * sizeof(float) +
                              static_cast<std::size_t>(r2) * (gpu_chol ? 3ULL : 1ULL) * sizeof(double) + (4ULL << 20);
    const int bc_max =
        std::max(1, std::min(bm, static_cast<int>((free_b * 80 / 100) / std::max<std::size_t>(per_b, 1ULL))));
    for (int b0 = 0; b0 < bm; b0 += bc_max) {
      const int bc = std::min(bc_max, bm - b0);
      ArenaScope sc_c(dev.arena());
      float* d_t_f = dev.arena().alloc<float>(static_cast<i64>(bc) * rn);
      float* d_m_f = dev.arena().alloc<float>(static_cast<i64>(bc) * r2);
      double* d_m_d = dev.arena().alloc<double>(static_cast<i64>(bc) * r2);
      gemm_batched(dev, 'T', 'N', r, bc * n, n, 1.0f, vf.d_lv_f, n, 0, d_pi0_f + static_cast<i64>(b0) * n2, n, 0,
                   0.0f, d_t_f, r, 0, 1);
      gemm_batched(dev, 'N', 'N', r, r, n, s_f, d_t_f, r, rn, vf.d_lv_f, n, 0, 0.0f, d_m_f, r, r2, bc);
      parallel_for(dev, static_cast<i64>(bc) * r2, [=] __device__(i64 q) { d_m_d[q] = static_cast<double>(d_m_f[q]); });
      ec_acc += pref * eval_mr_log_batch(dev, r, bc, d_m_d, weights_b + b0, mr_eta);
    }
  };
  run_one(vfac_hi, ec_os_hi);
  run_one(vfac_lo, ec_os_lo);
}

// Evaluate a single range-separated interaction factor V = L L^T of TenXC v8 cross-spin Log-RPA OS-MR for UKS:
//   sigma_k = sqrt(eig(M_a^{1/2} M_b M_a^{1/2})) = sqrt(eig(W_a^T M_b W_a)),  W_a = U_a * diag(sqrt(max(lam_a, 0))).
// Rank-deficiency safe, ROCm-HIP portable (uses batch_sym_eigh), exact 0 for 1e / fully polarized systems,
// and matches eval_mros_log_rpa_batch_rks to machine precision when Pi_a == Pi_b.
double eval_log_rpa_single_uks(Device& dev, int n, int bm, const double* d_pia_batch, const double* d_pib_batch,
                               const VloFactor& vfac, double mr_beta, double mr_eta, const double* weights_b, bool use_f32,
                               int ozaki_slices) {
  const int r = vfac.r_v;
  if (bm <= 0 || n <= 0 || r <= 0 || mr_beta <= 0.0) return 0.0;
  const i64 r2 = static_cast<i64>(r) * r;
  ArenaScope sc(dev.arena());
  double* d_ma = dev.arena().alloc<double>(static_cast<i64>(bm) * r2);
  double* d_mb = dev.arena().alloc<double>(static_cast<i64>(bm) * r2);
  double* d_tmp = dev.arena().alloc<double>(static_cast<i64>(bm) * r2);
  double* d_g = dev.arena().alloc<double>(static_cast<i64>(bm) * r2);
  double* d_ev = dev.arena().alloc<double>(static_cast<i64>(bm) * r);
  project_pi0_to_mr_batch(dev, n, bm, d_pia_batch, vfac, use_f32, ozaki_slices, d_ma);
  project_pi0_to_mr_batch(dev, n, bm, d_pib_batch, vfac, use_f32, ozaki_slices, d_mb);
  for (int b = 0; b < bm; ++b) {
    symmetrize_inplace(dev, r, d_ma + b * r2);
    symmetrize_inplace(dev, r, d_mb + b * r2);
  }
  batch_sym_eigh(dev, r, bm, d_ma, d_ev);
  // Scale columns of U_a by sqrt(max(lam_a, 0)) in-place -> W_a.
  parallel_for(dev, static_cast<i64>(bm) * r2, [=] __device__(i64 q) {
    const int b = static_cast<int>(q / r2);
    const i64 loc = q - static_cast<i64>(b) * r2;
    const int col = static_cast<int>(loc / r);
    const double lam = d_ev[static_cast<i64>(b) * r + col];
    d_ma[q] *= (lam > 0.0) ? sqrt(lam) : 0.0;
  });
  dgemm_batched_fast(dev, 'T', 'N', r, r, r, 1.0, d_ma, r, r2, d_mb, r, r2, 0.0, d_tmp, r, r2, bm, ozaki_slices);
  dgemm_batched_fast(dev, 'N', 'N', r, r, r, 1.0, d_tmp, r, r2, d_ma, r, r2, 0.0, d_g, r, r2, bm, ozaki_slices);
  for (int b = 0; b < bm; ++b) symmetrize_inplace(dev, r, d_g + b * r2);
  std::vector<double> h_eg;
  batch_sym_eigh(dev, r, bm, d_g, d_ev, &h_eg);

  const double pref = 2.0 / (mr_beta * mr_beta);
  double acc = 0.0;
  for (int b = 0; b < bm; ++b) {
    double sb = 0.0;
    const double* eb = h_eg.data() + static_cast<std::size_t>(b) * r;
    for (int k = 0; k < r; ++k) {
      if (eb[k] <= 0.0) continue;
      const double sig = std::sqrt(eb[k]);
      const double x = mr_beta * sig;
      if (mr_eta != 0.0) {
        sb += pref * mr_log_integrand(x, mr_eta);
      } else if (x < 1.0e-4) {
        sb -= (sig * sig) * (1.0 - x * ((2.0 / 3.0) - x * (0.5 - x * (0.4 - (1.0 / 3.0) * x))));
      } else {
        sb += pref * (std::log1p(x) - x);
      }
    }
    acc += (weights_b[b] / kTwoPi) * sb;
  }
  return acc;
}

void eval_mros_log_rpa_batch_uks(Device& dev, int n, int bm, const double* d_pia_batch, const double* d_pib_batch,
                                 const VloFactor& vfac_hi, const VloFactor& vfac_lo, double mr_beta, double mr_eta,
                                 const double* weights_b, bool use_f32, int ozaki_slices, double& ec_os_hi,
                                 double& ec_os_lo) {
  if (bm <= 0 || n <= 0 || mr_beta <= 0.0) return;
  ec_os_hi += eval_log_rpa_single_uks(dev, n, bm, d_pia_batch, d_pib_batch, vfac_hi, mr_beta, mr_eta, weights_b, use_f32,
                                      ozaki_slices);
  ec_os_lo += eval_log_rpa_single_uks(dev, n, bm, d_pia_batch, d_pib_batch, vfac_lo, mr_beta, mr_eta, weights_b, use_f32,
                                      ozaki_slices);
}

// TenXC v8 Experiment 1A-i: Strictly O(N^3) symmetric virtual-hole unpaired-spin LR-AC-SOSEX.
// Projects the opposite-spin occupied density into the virtual space of spin s:
//   X_s = C_{v,s}^T S C_{o,-s},  P_s = X_s X_s^T = sum_k lam_k u_k u_k^T = sum_k u_tilde_k u_tilde_k^T,
// where u_tilde_k = X_s v_k = sqrt(lam_k) u_k (G_s = X_s^T X_s = V diag(lam) V^T, no 1/sqrt(lam) division).
// Evaluates the exact unitarily-invariant, C^inf-differentiable exchange-ring projector contraction:
//   E_c^{SOSEX,vh} = sum_{s in {a,b}} int_0^inf (dw / 2pi) sum_{k,l} Tr[ A_{kl}(iw) B_{kl} ]
//                  = sum_{s in {a,b}} int_0^inf (dw / 2pi) sum_{k,l,i,j} (A_{kl})_{ij} (B_{kl})_{ji},
// where A_{kl} = (T_tilde_k^{LV})^T H_dRPA T_tilde_l^{LV} and B_{kl} = Q_tilde_k^T K_{ss}^{res} Q_tilde_l,
// using the EXACT Iso-PGG residual interaction K_{ss}^{res} = V_lo + F_{x,ss}^{Iso-PGG} (resident GPU d_kaa/d_kbb):
// - Recovers exact AC-SOSEX exchange-ring sum_{ijab}(t_{ia}^T H t_{jb})(q_{ib}^T K q_{ja}) for P_s = I_virt;
// - Exact 0.0 on RKS, closed-shell UKS, 1-electron (H, H2+), and 1-beta-electron (He2+);
// - Exact O(n_modes) rotational invariance and C^inf pole-free derivatives in degenerate S >= 1 subspaces;
// - Exponentially exact (~exp(-a R)) 100 A size-consistency across all 5 dimer classes (incl. ferromagnetic OH^up...OH^up).
// References:
// - Gruneis, Marsman, Harl, Schimka & Kresse, J. Chem. Phys. 131, 154115 (2009) (AC-SOSEX).
// - Amos & Hall, Proc. R. Soc. London A 263, 483 (1961) (corresponding unpaired orbitals).
// - Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel).
struct UnpairedVhSpin {
  int n_modes = 0;
  int no_act = 0;
  int nv = 0;
  std::vector<double> h_u_vh;        // nv x n_modes col-major: u_tilde_k = X_s v_k = sqrt(lam_k) u_k
  double* d_u_vh = nullptr;          // device nv x n_modes col-major (allocated in caller arena)
  std::vector<double> h_kres_T;      // host (n_modes*no_act)^2 col-major: entry (k*no+i, l*no+j) = (B_{kl})_{ji}
};

// Extract scaled unpaired virtual-hole modes u_tilde_k = X_s v_k = sqrt(lam_k) u_k (nv x n_modes) via GPU Gram eigh.
void extract_unpaired_vh_spin(Device& dev, int nao, int no_act, int nv, int no_opp_full, const double* d_s_ao,
                              const double* d_cv, const double* d_co_opp_full, UnpairedVhSpin& out) {
  out = UnpairedVhSpin{};
  out.no_act = no_act;
  out.nv = nv;
  if (!d_s_ao || no_act <= 0 || nv <= 0 || no_opp_full <= 0) return;
  ArenaScope sc(dev.arena());
  double* d_sc = dev.arena().alloc<double>(static_cast<i64>(nao) * no_opp_full);
  double* d_x = dev.arena().alloc<double>(static_cast<i64>(nv) * no_opp_full);
  double* d_g = dev.arena().alloc<double>(static_cast<i64>(no_opp_full) * no_opp_full);
  double* d_lam = dev.arena().alloc<double>(no_opp_full);
  gemm_f64(dev, 'N', 'N', nao, no_opp_full, nao, 1.0, d_s_ao, nao, d_co_opp_full, nao, 0.0, d_sc, nao);
  gemm_f64(dev, 'T', 'N', nv, no_opp_full, nao, 1.0, d_cv, nao, d_sc, nao, 0.0, d_x, nv);
  gemm_f64(dev, 'T', 'N', no_opp_full, no_opp_full, nv, 1.0, d_x, nv, d_x, nv, 0.0, d_g, no_opp_full);
  symmetrize_inplace(dev, no_opp_full, d_g);
  dense_solver::syevd_real(dev, d_g, no_opp_full, d_lam);

  std::vector<double> h_lam(no_opp_full);
  dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(no_opp_full) * sizeof(double));
  std::vector<int> keep;
  for (int k = 0; k < no_opp_full; ++k) {
    // Dropped modes have lam <= 1e-8 -> energy <= O(1e-16), gradient <= O(1e-9); closed-shell UKS has lam ~ 1e-30 -> 0 modes.
    if (h_lam[k] > 1.0e-8) keep.push_back(k);
  }
  if (keep.empty()) return;

  const int nm = static_cast<int>(keep.size());
  std::vector<double> h_g(static_cast<std::size_t>(no_opp_full) * no_opp_full);
  dev.download(h_g.data(), d_g, h_g.size() * sizeof(double));
  std::vector<double> h_v_sel(static_cast<std::size_t>(no_opp_full) * nm);
  for (int m = 0; m < nm; ++m) {
    const int k = keep[m];
    for (int r = 0; r < no_opp_full; ++r) {
      h_v_sel[static_cast<std::size_t>(m) * no_opp_full + r] = h_g[static_cast<std::size_t>(k) * no_opp_full + r];
    }
  }
  double* d_vsel = dev.arena().alloc<double>(static_cast<i64>(no_opp_full) * nm);
  double* d_u_tmp = dev.arena().alloc<double>(static_cast<i64>(nv) * nm);
  dev.upload(d_vsel, h_v_sel.data(), h_v_sel.size() * sizeof(double));
  gemm_f64(dev, 'N', 'N', nv, nm, no_opp_full, 1.0, d_x, nv, d_vsel, no_opp_full, 0.0, d_u_tmp, nv);
  out.n_modes = nm;
  out.h_u_vh.resize(static_cast<std::size_t>(nv) * nm);
  dev.download(out.h_u_vh.data(), d_u_tmp, out.h_u_vh.size() * sizeof(double));
}

// Assemble block-transposed exchange kernel h_kres_T[(l*no+j)*M + (k*no+i)] = (Q_tilde_k^T K_{ss}^{res} Q_tilde_l)_{ji}
// from device d_q_all (ne x M) using O(1024^2) tiled GPU GEMMs (zero OOM risk).
void assemble_vh_kres_transposed(Device& dev, int ne, int no, int nm, const double* d_q_all, const double* d_kss,
                                 std::vector<double>& h_kres_T) {
  const std::size_t m_tot = static_cast<std::size_t>(nm) * static_cast<std::size_t>(no);
  const std::size_t kres_bytes = m_tot * m_tot * sizeof(double);
  const std::size_t host_avail = host_mem_avail_bytes();
  LDFT_REQUIRE(host_avail == 0 || kres_bytes <= (host_avail * 50) / 100,
               "gto_dyson_rpa: 1A-i h_kres_T exceeds 50% of available host RAM");
  h_kres_T.assign(m_tot * m_tot, 0.0);
  ArenaScope sc(dev.arena());
  double* d_kq_all = dev.arena().alloc<double>(static_cast<i64>(ne) * static_cast<i64>(m_tot));
  gemm_f64(dev, 'N', 'N', ne, static_cast<int>(m_tot), ne, 1.0, d_kss, ne, d_q_all, ne, 0.0, d_kq_all, ne);

  const int bk = std::max(1, std::min(nm, 1024 / std::max(no, 1)));
  const int mblk_max = bk * no;
  double* d_kblk = dev.arena().alloc<double>(static_cast<i64>(mblk_max) * mblk_max);
  std::vector<double> h_kblk(static_cast<std::size_t>(mblk_max) * mblk_max);

  for (int k0 = 0; k0 < nm; k0 += bk) {
    const int nk = std::min(bk, nm - k0);
    const int mk = nk * no;
    const double* d_qk = d_q_all + static_cast<i64>(k0) * no * ne;
    for (int l0 = k0; l0 < nm; l0 += bk) {
      const int nl = std::min(bk, nm - l0);
      const int ml = nl * no;
      const double* d_kql = d_kq_all + static_cast<i64>(l0) * no * ne;
      gemm_f64(dev, 'T', 'N', mk, ml, ne, 1.0, d_qk, ne, d_kql, ne, 0.0, d_kblk, mk);
      dev.download(h_kblk.data(), d_kblk, static_cast<std::size_t>(mk) * ml * sizeof(double));
      for (int dl = 0; dl < nl; ++dl) {
        const int l = l0 + dl;
        for (int dk = 0; dk < nk; ++dk) {
          const int k = k0 + dk;
          for (int j = 0; j < no; ++j) {
            for (int i = 0; i < no; ++i) {
              // (B_{kl})_{ji} sits at row=(dk*no+j), col=(dl*no+i) of h_kblk (col-major mk x ml).
              const double b_kl_ji = h_kblk[static_cast<std::size_t>(dl * no + i) * mk + static_cast<std::size_t>(dk * no + j)];
              h_kres_T[static_cast<std::size_t>(l * no + j) * m_tot + static_cast<std::size_t>(k * no + i)] = b_kl_ji;
              if (l0 > k0) {
                // Symmetric partner (B_{lk})_{ji} = (B_{kl})_{ij} sits at row=(dk*no+i), col=(dl*no+j).
                const double b_kl_ij = h_kblk[static_cast<std::size_t>(dl * no + j) * mk + static_cast<std::size_t>(dk * no + i)];
                h_kres_T[static_cast<std::size_t>(k * no + j) * m_tot + static_cast<std::size_t>(l * no + i)] = b_kl_ij;
              }
            }
          }
        }
      }
    }
  }
}

// Precompute block-transposed (B_{kl})_{ji} = (Q_tilde_k^T K_{ss}^{res} Q_tilde_l)_{ji} for RI (in-core and tiled).
void precompute_vh_kres_ri(Device& dev, const GtoDf& df_j, const double* d_co_act, const double* d_cv,
                           const double* d_kss, UnpairedVhSpin& vh) {
  if (vh.n_modes <= 0) return;
  const int nao = df_j.nao();
  const int ne = df_j.naux();
  const int no = vh.no_act;
  const int nv = vh.nv;
  const int nm = vh.n_modes;
  vh.d_u_vh = dev.arena().alloc<double>(static_cast<i64>(nv) * nm);
  dev.upload(vh.d_u_vh, vh.h_u_vh.data(), vh.h_u_vh.size() * sizeof(double));

  ArenaScope sc(dev.arena());
  double* d_psi = dev.arena().alloc<double>(static_cast<i64>(nao) * nm);
  double* d_q_all = dev.arena().alloc<double>(static_cast<i64>(ne) * no * nm);
  gemm_f64(dev, 'N', 'N', nao, nm, nv, 1.0, d_cv, nao, vh.d_u_vh, nv, 0.0, d_psi, nao);
  // Single unpack pass: symmetric 3c integrals give (P | psi_k i) directly in (ne, no, nm) col=k*no+i layout.
  df_j.mo_ov_tensor(d_psi, nm, d_co_act, no, d_q_all);
  assemble_vh_kres_transposed(dev, ne, no, nm, d_q_all, d_kss, vh.h_kres_T);
}

// Precompute block-transposed (B_{kl})_{ji} = (Q_tilde_k^T K_{ss}^{res} Q_tilde_l)_{ji} for strict O(N^3) THC.
void precompute_vh_kres_thc(Device& dev, int ne, int nmu, const double* d_theta64, const double* d_xo64,
                            const float* d_xo32, const double* d_xv64, const float* d_xv32, const double* d_kss,
                            UnpairedVhSpin& vh) {
  if (vh.n_modes <= 0) return;
  const int no = vh.no_act;
  const int nv = vh.nv;
  const int nm = vh.n_modes;
  vh.d_u_vh = dev.arena().alloc<double>(static_cast<i64>(nv) * nm);
  dev.upload(vh.d_u_vh, vh.h_u_vh.data(), vh.h_u_vh.size() * sizeof(double));

  ArenaScope sc(dev.arena());
  const double* xo_p = d_xo64;
  const double* xv_p = d_xv64;
  if (!xo_p) {
    double* tmp = dev.arena().alloc<double>(static_cast<i64>(no) * nmu);
    parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 q) { tmp[q] = static_cast<double>(d_xo32[q]); });
    xo_p = tmp;
  }
  if (!xv_p) {
    double* tmp = dev.arena().alloc<double>(static_cast<i64>(nv) * nmu);
    parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 q) { tmp[q] = static_cast<double>(d_xv32[q]); });
    xv_p = tmp;
  }
  double* d_xu = dev.arena().alloc<double>(static_cast<i64>(nmu) * nm);
  double* d_yq = dev.arena().alloc<double>(static_cast<i64>(no) * nmu);
  double* d_q_all = dev.arena().alloc<double>(static_cast<i64>(ne) * no * nm);
  gemm_f64(dev, 'T', 'N', nmu, nm, nv, 1.0, xv_p, nv, vh.d_u_vh, nv, 0.0, d_xu, nmu);
  for (int k = 0; k < nm; ++k) {
    const double* xuk = d_xu + static_cast<i64>(k) * nmu;
    parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 q) {
      const int mu = static_cast<int>(q / no);
      d_yq[q] = xo_p[q] * xuk[mu];
    });
    gemm_f64(dev, 'N', 'T', ne, no, nmu, 1.0, d_theta64, ne, d_yq, no, 0.0, d_q_all + static_cast<i64>(k) * ne * no, ne);
  }
  assemble_vh_kres_transposed(dev, ne, no, nm, d_q_all, d_kss, vh.h_kres_T);
}

// Form U_h[b] = U_b * diag(sqrt(h(mu_b))) (bm x rv x rv) where M_tot[b] = L_v^T (Pi_a[b] + Pi_b[b]) L_v,
// h(mu) = (1 - ln(1 + mu)/mu) / mu > 0.
void build_sosex_uh_batch(Device& dev, int ne, int bm, const double* d_pia, const double* d_pib,
                          const VloFactor& vfac, bool use_f32, int ozaki_slices, double* d_uh_out) {
  const int rv = vfac.r_v;
  if (bm <= 0 || rv <= 0) return;
  const i64 ne2 = static_cast<i64>(ne) * ne;
  const i64 rv2 = static_cast<i64>(rv) * rv;
  ArenaScope sc(dev.arena());
  double* d_pitot = dev.arena().alloc<double>(static_cast<i64>(bm) * ne2);
  parallel_for(dev, static_cast<i64>(bm) * ne2, [=] __device__(i64 q) { d_pitot[q] = d_pia[q] + d_pib[q]; });
  project_pi0_to_mr_batch(dev, ne, bm, d_pitot, vfac, use_f32, ozaki_slices, d_uh_out);
  for (int b = 0; b < bm; ++b) symmetrize_inplace(dev, rv, d_uh_out + b * rv2);
  double* d_ev = dev.arena().alloc<double>(static_cast<i64>(bm) * rv);
  batch_sym_eigh(dev, rv, bm, d_uh_out, d_ev);
  parallel_for(dev, static_cast<i64>(bm) * rv2, [=] __device__(i64 q) {
    const int b = static_cast<int>(q / rv2);
    const i64 loc = q - static_cast<i64>(b) * rv2;
    const int col = static_cast<int>(loc / rv);
    const double mu = fmax(d_ev[static_cast<i64>(b) * rv + col], 0.0);
    const double hmu = (mu > 1.0e-6) ? ((1.0 - log1p(mu) / mu) / mu)
                                     : (0.5 - mu * ((1.0 / 3.0) - mu * (0.25 - 0.2 * mu)));
    d_uh_out[q] *= sqrt(fmax(hmu, 0.0));
  });
}

// Contract precomputed T_tilde^{LV}(w_b) (rv x (nm*no)) with U_h[b] (rv x rv) and block-transposed h_kres_T
// to accumulate the exact unitarily-invariant exchange-ring sum_{k,l,i,j} (A_{kl})_{ij} (B_{kl})_{ji}.
void accum_sosex_from_tklv_all(Device& dev, int rv, int no, int nm, double weight_fac, const double* d_uh_b,
                               const double* d_tklv_all, const double* h_kres_T, double& ec_sosex) {
  if (nm <= 0 || no <= 0 || rv <= 0) return;
  const int m_tot = nm * no;
  const int bk = std::max(1, std::min(nm, 1024 / std::max(no, 1)));
  const int mblk_max = bk * no;
  ArenaScope sc(dev.arena());
  double* d_z_all = dev.arena().alloc<double>(static_cast<i64>(rv) * m_tot);
  double* d_dblk = dev.arena().alloc<double>(static_cast<i64>(mblk_max) * mblk_max);
  std::vector<double> h_dblk(static_cast<std::size_t>(mblk_max) * mblk_max);
  gemm_f64(dev, 'T', 'N', rv, m_tot, rv, 1.0, d_uh_b, rv, d_tklv_all, rv, 0.0, d_z_all, rv);

  double dot = 0.0;
  for (int k0 = 0; k0 < nm; k0 += bk) {
    const int nk = std::min(bk, nm - k0);
    const int mk = nk * no;
    const double* d_zk = d_z_all + static_cast<i64>(k0) * no * rv;
    for (int l0 = k0; l0 < nm; l0 += bk) {
      const int nl = std::min(bk, nm - l0);
      const int ml = nl * no;
      const double* d_zl = d_z_all + static_cast<i64>(l0) * no * rv;
      gemm_f64(dev, 'T', 'N', mk, ml, rv, 1.0, d_zk, rv, d_zl, rv, 0.0, d_dblk, mk);
      dev.download(h_dblk.data(), d_dblk, static_cast<std::size_t>(mk) * ml * sizeof(double));
      const double mult = (k0 == l0) ? 1.0 : 2.0;
      double blk_sum = 0.0;
      for (int c = 0; c < ml; ++c) {
        const double* hk_col = h_kres_T + static_cast<std::size_t>(l0 * no + c) * m_tot + static_cast<std::size_t>(k0 * no);
        const double* hd_col = h_dblk.data() + static_cast<std::size_t>(c) * mk;
        for (int r = 0; r < mk; ++r) blk_sum += hd_col[r] * hk_col[r];
      }
      dot += mult * blk_sum;
    }
  }
  ec_sosex += weight_fac * dot;
}

// Form T_k^{LV}(w_b) for a single occupied panel [0..ni) from RI B_ov (ne x (ni*nv)) and write into d_tk_lv_out (rv x no_full) at col i0.
void project_ri_panel_to_tklv(Device& dev, int ne, int rv, int ni, int nv, const double* d_lv,
                              const double* d_bp64, const float* d_bp32, const double* d_eo_panel, const double* d_ev,
                              const double* d_uk, double omega, double* d_tk_lv_panel) {
  const double w2 = omega * omega;
  ArenaScope sc(dev.arena());
  double* d_tk = dev.arena().alloc<double>(static_cast<i64>(ne) * ni);
  if (d_bp32) {
    float* d_v32 = dev.arena().alloc<float>(static_cast<i64>(nv) * ni);
    float* d_tk32 = dev.arena().alloc<float>(static_cast<i64>(ne) * ni);
    parallel_for(dev, static_cast<i64>(nv) * ni, [=] __device__(i64 q) {
      const int i = static_cast<int>(q / nv);
      const int a = static_cast<int>(q - static_cast<i64>(i) * nv);
      const double de = d_ev[a] - d_eo_panel[i];
      const double f = 2.0 * de / (de * de + w2);
      d_v32[q] = static_cast<float>(f * d_uk[a]);
    });
    gemm_batched(dev, 'N', 'N', ne, 1, nv, 1.0f, d_bp32, ne, static_cast<i64>(ne) * nv, d_v32, nv, nv, 0.0f,
                 d_tk32, ne, ne, ni);
    parallel_for(dev, static_cast<i64>(ne) * ni, [=] __device__(i64 q) { d_tk[q] = static_cast<double>(d_tk32[q]); });
  } else {
    double* d_v64 = dev.arena().alloc<double>(static_cast<i64>(nv) * ni);
    parallel_for(dev, static_cast<i64>(nv) * ni, [=] __device__(i64 q) {
      const int i = static_cast<int>(q / nv);
      const int a = static_cast<int>(q - static_cast<i64>(i) * nv);
      const double de = d_ev[a] - d_eo_panel[i];
      const double f = 2.0 * de / (de * de + w2);
      d_v64[q] = f * d_uk[a];
    });
    gemm_batched(dev, 'N', 'N', ne, 1, nv, 1.0, d_bp64, ne, static_cast<i64>(ne) * nv, d_v64, nv, nv, 0.0,
                 d_tk, ne, ne, ni);
  }
  gemm_f64(dev, 'T', 'N', rv, ni, ne, 1.0, d_lv, ne, d_tk, ne, 0.0, d_tk_lv_panel, rv);
}

// Form T_k^{LV}(w_b) (rv x no) directly in O(N^3) THC using pre-projected d_lv_theta (rv x nmu) = L_v^T Theta_j.
void project_thc_to_tklv(Device& dev, int rv, int nmu, int no, int nv, const double* d_lv_theta,
                         const double* d_xo64, const float* d_xo32, const double* d_xv64, const float* d_xv32,
                         const double* d_eo, const double* d_ev, const double* d_uk, double omega,
                         double* d_tk_lv_out) {
  const double w2 = omega * omega;
  ArenaScope sc(dev.arena());
  const double* xo_p = d_xo64;
  const double* xv_p = d_xv64;
  if (!xo_p) {
    double* tmp = dev.arena().alloc<double>(static_cast<i64>(no) * nmu);
    parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 q) { tmp[q] = static_cast<double>(d_xo32[q]); });
    xo_p = tmp;
  }
  if (!xv_p) {
    double* tmp = dev.arena().alloc<double>(static_cast<i64>(nv) * nmu);
    parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 q) { tmp[q] = static_cast<double>(d_xv32[q]); });
    xv_p = tmp;
  }
  double* d_fu = dev.arena().alloc<double>(static_cast<i64>(no) * nv);
  double* d_y = dev.arena().alloc<double>(static_cast<i64>(no) * nmu);
  parallel_for(dev, static_cast<i64>(no) * nv, [=] __device__(i64 q) {
    const int a = static_cast<int>(q / no);
    const int i = static_cast<int>(q - static_cast<i64>(a) * no);
    const double de = d_ev[a] - d_eo[i];
    const double f = 2.0 * de / (de * de + w2);
    d_fu[q] = f * d_uk[a];
  });
  gemm_f64(dev, 'N', 'N', no, nmu, nv, 1.0, d_fu, no, xv_p, nv, 0.0, d_y, no);
  parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 q) { d_y[q] *= xo_p[q]; });
  gemm_f64(dev, 'N', 'T', rv, no, nmu, 1.0, d_lv_theta, rv, d_y, no, 0.0, d_tk_lv_out, rv);
}

// ============================================================================
// Optimization 3: Chunked nov Scratch (<= 64 MiB) & Diagonalized V_hi MR,OS-MP2
// ============================================================================

// Compute Pi0(iw) (ne x ne, FP64 col-major) = B @ diag(spin_fac * 2 * d / (d^2 + w^2)) @ B^T
// tiling over nov in <= 64 MiB chunks with precomputed 1D scaling factors (zero ne x nov scratch!).
// When accumulate == true, adds into existing d_pi0 without zeroing (for tiled/panelled RI).
// Triangular-tiled symmetric outer product C_lower = A * B^T + beta * C_lower (assuming A * B^T is symmetric):
// achieves 2x fewer FLOPs than full GEMM while staying on native 24-bit FP32 SIMT SGEMM (preserving exact PSD
// Cholesky stability and <= 0.05 uHa/at parity across Ada, A100/H100, and AMD ROCm GPUs without 15-bit SplitBf16).
void sym_gemm_lower_f32(Device& dev, int n, int k, const float* a, const float* b, float beta, float* c) {
  constexpr int kPanel = 512;
  if (n <= kPanel + 64) {
    gemm_batched(dev, 'N', 'T', n, n, k, 1.0f, a, n, 0, b, n, 0, beta, c, n, 0, 1);
    return;
  }
  for (int j = 0; j < n;) {
    const int rows = n - j;
    const int width = (rows > kPanel + 64) ? kPanel : rows;
    gemm_batched(dev, 'N', 'T', rows, width, k, 1.0f, a + j, n, 0, b + j, n, 0, beta,
                 c + static_cast<i64>(j) * (n + 1), n, 0, 1);
    j += width;
  }
}

void form_pi0_omega(Device& dev, const double* d_b64, const float* d_b32, const double* d_eo, const double* d_ev,
                    int ne, int nocc, int nvirt, double omega, double spin_fac, double* d_pi0, int ozaki_slices,
                    bool accumulate = false) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 ne2 = static_cast<i64>(ne) * ne;
  if (nov <= 0 || ne <= 0) {
    if (!accumulate) dev.zero(d_pi0, static_cast<std::size_t>(ne2) * sizeof(double));
    return;
  }
  const double w2 = omega * omega;
  ArenaScope sc(dev.arena());
  const std::size_t elem_b = d_b32 ? sizeof(float) : sizeof(double);
  const std::size_t free_av = dev.arena().capacity() - dev.arena().used();
  const std::size_t cap_b = std::min<std::size_t>(kNovScratchCapBytes, (free_av > (32ULL << 20)) ? ((free_av * 65) / 100) : (free_av / 2));
  const i64 chunk_ov = std::clamp<i64>(
      static_cast<i64>(cap_b / std::max<std::size_t>(static_cast<std::size_t>(ne) * elem_b, 1ULL)), 1, nov);

  if (d_b32) {
    float* d_fac = dev.arena().alloc<float>(chunk_ov);
    float* d_w32 = dev.arena().alloc<float>(static_cast<i64>(ne) * chunk_ov);
    float* d_p32 = dev.arena().alloc<float>(ne2);
    if (!accumulate) dev.zero(d_pi0, static_cast<std::size_t>(ne2) * sizeof(double));
    for (i64 c0 = 0; c0 < nov; c0 += chunk_ov) {
      const i64 nc = std::min(chunk_ov, nov - c0);
      parallel_for(dev, nc, [=] __device__(i64 loc) {
        const i64 col = c0 + loc;
        const int i = static_cast<int>(col / nvirt);
        const int a = static_cast<int>(col % nvirt);
        const double d = d_ev[a] - d_eo[i];
        d_fac[loc] = (d > 1e-14) ? static_cast<float>(sqrt(spin_fac * 2.0 * d / (d * d + w2))) : 0.0f;
      });
      const float* b_sub = d_b32 + c0 * ne;
      parallel_for(dev, static_cast<i64>(ne) * nc, [=] __device__(i64 idx) {
        const i64 loc = idx / ne;
        d_w32[idx] = b_sub[idx] * d_fac[loc];
      });
      sym_gemm_lower_f32(dev, ne, static_cast<int>(nc), d_w32, d_w32, 0.0f, d_p32);
      parallel_for(dev, ne2, [=] __device__(i64 idx) {
        const int r = static_cast<int>(idx % ne), c = static_cast<int>(idx / ne);
        const i64 src_idx = (r >= c) ? idx : (static_cast<i64>(c) + static_cast<i64>(r) * ne);
        d_pi0[idx] += static_cast<double>(d_p32[src_idx]);
      });
    }
  } else {
    double* d_fac = dev.arena().alloc<double>(chunk_ov);
    double* d_w64 = dev.arena().alloc<double>(static_cast<i64>(ne) * chunk_ov);
    for (i64 c0 = 0; c0 < nov; c0 += chunk_ov) {
      const i64 nc = std::min(chunk_ov, nov - c0);
      parallel_for(dev, nc, [=] __device__(i64 loc) {
        const i64 col = c0 + loc;
        const int i = static_cast<int>(col / nvirt);
        const int a = static_cast<int>(col % nvirt);
        const double d = d_ev[a] - d_eo[i];
        d_fac[loc] = (d > 1e-14) ? sqrt(spin_fac * 2.0 * d / (d * d + w2)) : 0.0;
      });
      const double* b_sub = d_b64 + c0 * ne;
      parallel_for(dev, static_cast<i64>(ne) * nc, [=] __device__(i64 idx) {
        const i64 loc = idx / ne;
        d_w64[idx] = b_sub[idx] * d_fac[loc];
      });
      const double beta = (!accumulate && c0 == 0) ? 0.0 : 1.0;
      dgemm_dispatch(dev, 'N', 'T', ne, ne, static_cast<int>(nc), 1.0, d_w64, ne, d_w64, ne, beta, d_pi0, ne,
                     ozaki_slices);
    }
  }
}

// Direct-FP32 Pi0(iw) builder using triangular-tiled sgemm_tc_dispatch (2x fewer FLOPs at full GEMM throughput!).
void form_pi0_omega_f32(Device& dev, const float* d_b32, const double* d_eo, const double* d_ev, int ne, int nocc,
                        int nvirt, double omega, double spin_fac, float* d_pi0_f, bool accumulate = false,
                        bool mirror_upper = true) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 ne2 = static_cast<i64>(ne) * ne;
  if (nov <= 0 || ne <= 0) {
    if (!accumulate) dev.zero(d_pi0_f, static_cast<std::size_t>(ne2) * sizeof(float));
    return;
  }
  const double w2 = omega * omega;
  ArenaScope sc(dev.arena());
  const std::size_t free_av = dev.arena().capacity() - dev.arena().used();
  const std::size_t cap_b = std::min<std::size_t>(kNovScratchCapBytes, (free_av * 70) / 100);
  const i64 chunk_ov = std::clamp<i64>(
      static_cast<i64>(cap_b / std::max<std::size_t>(static_cast<std::size_t>(ne) * sizeof(float), 1ULL)), 1, nov);
  float* d_fac = dev.arena().alloc<float>(chunk_ov);
  float* d_w32 = dev.arena().alloc<float>(static_cast<i64>(ne) * chunk_ov);
  for (i64 c0 = 0; c0 < nov; c0 += chunk_ov) {
    const i64 nc = std::min(chunk_ov, nov - c0);
    parallel_for(dev, nc, [=] __device__(i64 loc) {
      const i64 col = c0 + loc;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      d_fac[loc] = (d > 1e-14) ? static_cast<float>(sqrt(spin_fac * 2.0 * d / (d * d + w2))) : 0.0f;
    });
    const float* b_sub = d_b32 + c0 * ne;
    parallel_for(dev, static_cast<i64>(ne) * nc, [=] __device__(i64 idx) {
      const i64 loc = idx / ne;
      d_w32[idx] = b_sub[idx] * d_fac[loc];
    });
    const float beta = (!accumulate && c0 == 0) ? 0.0f : 1.0f;
    sym_gemm_lower_f32(dev, ne, static_cast<int>(nc), d_w32, d_w32, beta, d_pi0_f);
  }
  if (mirror_upper) mirror_lower_to_upper_f32(dev, ne, d_pi0_f);
}

// Compute real Laplace P(tau) = B @ diag(exp(-tau * d)) @ B^T in bounded nov chunks (native T output).
template <class T>
void form_laplace_real_t(Device& dev, const T* d_b, const double* d_eo, const double* d_ev, int ne, int nocc, int nvirt,
                         double tau, T* d_p, int ozaki_slices, bool accumulate = false, bool mirror_upper = true) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 ne2 = static_cast<i64>(ne) * ne;
  if (nov <= 0 || ne <= 0) {
    if (!accumulate) dev.zero(d_p, static_cast<std::size_t>(ne2) * sizeof(T));
    return;
  }
  ArenaScope sc(dev.arena());
  const std::size_t free_av = dev.arena().capacity() - dev.arena().used();
  const std::size_t cap_b = std::min<std::size_t>(kNovScratchCapBytes, (free_av * 70) / 100);
  const i64 chunk_ov = std::clamp<i64>(
      static_cast<i64>(cap_b / std::max<std::size_t>(static_cast<std::size_t>(ne) * sizeof(T), 1ULL)), 1, nov);
  T* d_fac = dev.arena().alloc<T>(chunk_ov);
  T* d_w = dev.arena().alloc<T>(static_cast<i64>(ne) * chunk_ov);
  for (i64 c0 = 0; c0 < nov; c0 += chunk_ov) {
    const i64 nc = std::min(chunk_ov, nov - c0);
    parallel_for(dev, nc, [=] __device__(i64 loc) {
      const i64 col = c0 + loc;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      d_fac[loc] = (d > 1e-14) ? static_cast<T>(exp(-0.5 * tau * d)) : static_cast<T>(0);
    });
    const T* b_sub = d_b + c0 * ne;
    parallel_for(dev, static_cast<i64>(ne) * nc, [=] __device__(i64 idx) {
      const i64 loc = idx / ne;
      d_w[idx] = b_sub[idx] * d_fac[loc];
    });
    const T beta = (!accumulate && c0 == 0) ? static_cast<T>(0) : static_cast<T>(1);
    if constexpr (std::is_same_v<T, float>) {
      sym_gemm_lower_f32(dev, ne, static_cast<int>(nc), d_w, d_w, beta, d_p);
    } else {
      gemm_t<T>(dev, 'N', 'T', ne, ne, static_cast<int>(nc), static_cast<T>(1), d_w, ne, d_w, ne, beta, d_p, ne,
                ozaki_slices);
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (mirror_upper) mirror_lower_to_upper_f32(dev, ne, d_p);
  }
}

// Compute cos/sin Laplace P_c, P_s in bounded nov chunks (two buffers, native T output).
// Both P_c = B diag(e cos(bd)) B^T and P_s = B diag(e sin(bd)) B^T are symmetric -> 2x fewer FLOPs via sym_gemm_lower_f32!
template <class T>
void form_laplace_cossin_t(Device& dev, const T* d_b, const double* d_eo, const double* d_ev, int ne, int nocc,
                           int nvirt, double a_exp, double b_freq, T* d_c, T* d_s, int ozaki_slices,
                           bool accumulate = false, bool mirror_upper = true) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 ne2 = static_cast<i64>(ne) * ne;
  if (nov <= 0 || ne <= 0) {
    if (!accumulate) {
      dev.zero(d_c, static_cast<std::size_t>(ne2) * sizeof(T));
      dev.zero(d_s, static_cast<std::size_t>(ne2) * sizeof(T));
    }
    return;
  }
  ArenaScope sc(dev.arena());
  const std::size_t free_av = dev.arena().capacity() - dev.arena().used();
  const std::size_t cap_b = std::min<std::size_t>(kNovScratchCapBytes / 2, (free_av * 35) / 100);
  const i64 chunk_ov = std::clamp<i64>(
      static_cast<i64>(cap_b / std::max<std::size_t>(static_cast<std::size_t>(ne) * sizeof(T), 1ULL)), 1, nov);
  T* d_fc = dev.arena().alloc<T>(chunk_ov);
  T* d_fs = dev.arena().alloc<T>(chunk_ov);
  T* d_wc = dev.arena().alloc<T>(static_cast<i64>(ne) * chunk_ov);
  T* d_ws = dev.arena().alloc<T>(static_cast<i64>(ne) * chunk_ov);
  for (i64 c0 = 0; c0 < nov; c0 += chunk_ov) {
    const i64 nc = std::min(chunk_ov, nov - c0);
    parallel_for(dev, nc, [=] __device__(i64 loc) {
      const i64 col = c0 + loc;
      const int i = static_cast<int>(col / nvirt);
      const int a = static_cast<int>(col % nvirt);
      const double d = d_ev[a] - d_eo[i];
      if (d > 1e-14) {
        const double e = exp(-a_exp * d);
        d_fc[loc] = static_cast<T>(e * cos(b_freq * d));
        d_fs[loc] = static_cast<T>(e * sin(b_freq * d));
      } else {
        d_fc[loc] = static_cast<T>(0);
        d_fs[loc] = static_cast<T>(0);
      }
    });
    const T* b_sub = d_b + c0 * ne;
    parallel_for(dev, static_cast<i64>(ne) * nc, [=] __device__(i64 idx) {
      const i64 loc = idx / ne;
      const T bval = b_sub[idx];
      d_wc[idx] = bval * d_fc[loc];
      d_ws[idx] = bval * d_fs[loc];
    });
    const T beta = (!accumulate && c0 == 0) ? static_cast<T>(0) : static_cast<T>(1);
    if constexpr (std::is_same_v<T, float>) {
      sym_gemm_lower_f32(dev, ne, static_cast<int>(nc), d_wc, b_sub, beta, d_c);
      sym_gemm_lower_f32(dev, ne, static_cast<int>(nc), d_ws, b_sub, beta, d_s);
    } else {
      gemm_t<T>(dev, 'N', 'T', ne, ne, static_cast<int>(nc), static_cast<T>(1), d_wc, ne, b_sub, ne, beta, d_c, ne,
                ozaki_slices);
      gemm_t<T>(dev, 'N', 'T', ne, ne, static_cast<int>(nc), static_cast<T>(1), d_ws, ne, b_sub, ne, beta, d_s, ne,
                ozaki_slices);
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (mirror_upper) {
      mirror_lower_to_upper_f32(dev, ne, d_c);
      mirror_lower_to_upper_f32(dev, ne, d_s);
    }
  }
}

// Atomic-free 256-block GPU accumulators (100% HIP-portable, zero per-node host syncs, always FP64 accumulation!).
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void accum_tr_ab_real_kernel(int n, const T* __restrict__ a, const T* __restrict__ b,
                                                             double coef, double* __restrict__ d_acc) {
  __shared__ double sm[256];
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  const i64 tid = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  double acc = 0.0;
  for (i64 idx = tid; idx < nn; idx += stride) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    acc += static_cast<double>(a[idx]) * static_cast<double>(b[q + p * n64]);
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += coef * sm[0];
}

// Accumulates coef_re * (Tr[A_c B_c] - Tr[A_s B_s]) + coef_im * (Tr[A_c B_s] + Tr[A_s B_c]).
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void accum_tr_cossin_kernel(int n, const T* __restrict__ ac, const T* __restrict__ as_,
                                                            const T* __restrict__ bc, const T* __restrict__ bs,
                                                            double coef_re, double coef_im,
                                                            double* __restrict__ d_acc) {
  __shared__ double sm[256];
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  const i64 tid = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  double acc = 0.0;
  for (i64 idx = tid; idx < nn; idx += stride) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    const i64 qp = q + p * n64;
    const double acv = static_cast<double>(ac[idx]), asv = static_cast<double>(as_[idx]);
    const double bcv = static_cast<double>(bc[qp]), bsv = static_cast<double>(bs[qp]);
    acc += coef_re * (acv * bcv - asv * bsv) + coef_im * (acv * bsv + asv * bcv);
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += sm[0];
}

// Diagonalized V_hi real accumulator: coef * sum_{p,q} lam[p] * lam[q] * Pa[p,q] * Pb[q,p] (ZERO GEMMs!).
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void accum_diag_v_real_kernel(int n, const T* __restrict__ pa, const T* __restrict__ pb,
                                                              const double* __restrict__ lam, double coef,
                                                              double* __restrict__ d_acc) {
  __shared__ double sm[256];
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  const i64 tid = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  double acc = 0.0;
  for (i64 idx = tid; idx < nn; idx += stride) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    acc += (lam[p] * lam[q]) * static_cast<double>(pa[idx]) * static_cast<double>(pb[q + p * n64]);
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += coef * sm[0];
}

// Diagonalized V_hi cos/sin accumulator: ZERO GEMMs!
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void accum_diag_v_cossin_kernel(int n, const T* __restrict__ pac,
                                                                const T* __restrict__ pas, const T* __restrict__ pbc,
                                                                const T* __restrict__ pbs,
                                                                const double* __restrict__ lam, double coef_re,
                                                                double coef_im, double* __restrict__ d_acc) {
  __shared__ double sm[256];
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  const i64 tid = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  double acc = 0.0;
  for (i64 idx = tid; idx < nn; idx += stride) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    const i64 qp = q + p * n64;
    const double lp_lq = lam[p] * lam[q];
    const double acv = static_cast<double>(pac[idx]), asv = static_cast<double>(pas[idx]);
    const double bcv = static_cast<double>(pbc[qp]), bsv = static_cast<double>(pbs[qp]);
    acc += lp_lq * (coef_re * (acv * bcv - asv * bsv) + coef_im * (acv * bsv + asv * bcv));
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += sm[0];
}

// Transform B (ne x nov) in-place by orthogonal matrix U_hi^T (ne x ne) in <= 64 MiB nov chunks.
void rotate_b_inplace_chunked(Device& dev, int ne, i64 nov, const double* d_u_f64, double* d_b64, float* d_b32,
                              int ozaki_slices) {
  if (nov <= 0 || ne <= 0) return;
  ArenaScope sc(dev.arena());
  const std::size_t elem_b = d_b32 ? sizeof(float) : sizeof(double);
  const i64 chunk_ov = std::clamp<i64>(
      static_cast<i64>(kNovScratchCapBytes / std::max<std::size_t>(static_cast<std::size_t>(ne) * elem_b, 1ULL)), 1,
      nov);
  if (d_b32) {
    const i64 ne2 = static_cast<i64>(ne) * ne;
    float* d_u_f32 = dev.arena().alloc<float>(ne2);
    parallel_for(dev, ne2, [=] __device__(i64 idx) { d_u_f32[idx] = static_cast<float>(d_u_f64[idx]); });
    float* d_tmp = dev.arena().alloc<float>(static_cast<i64>(ne) * chunk_ov);
    for (i64 c0 = 0; c0 < nov; c0 += chunk_ov) {
      const i64 nc = std::min(chunk_ov, nov - c0);
      float* b_sub = d_b32 + c0 * ne;
      gemm_batched(dev, 'T', 'N', ne, static_cast<int>(nc), ne, 1.0f, d_u_f32, ne, 0, b_sub, ne, 0, 0.0f, d_tmp, ne, 0,
                   1);
      dev.copy(b_sub, d_tmp, static_cast<std::size_t>(ne) * static_cast<std::size_t>(nc) * sizeof(float));
    }
  } else {
    double* d_tmp = dev.arena().alloc<double>(static_cast<i64>(ne) * chunk_ov);
    for (i64 c0 = 0; c0 < nov; c0 += chunk_ov) {
      const i64 nc = std::min(chunk_ov, nov - c0);
      double* b_sub = d_b64 + c0 * ne;
      dgemm_dispatch(dev, 'T', 'N', ne, static_cast<int>(nc), ne, 1.0, d_u_f64, ne, b_sub, ne, 0.0, d_tmp, ne,
                     ozaki_slices);
      dev.copy(b_sub, d_tmp, static_cast<std::size_t>(ne) * static_cast<std::size_t>(nc) * sizeof(double));
    }
  }
}

template <class T>
void compute_mros_varpro_impl(Device& dev, int ne, bool is_rks, T* d_ba, const double* d_eoa, const double* d_eva,
                              int na, int nva, T* d_bb, const double* d_eob, const double* d_evb, int nb, int nvb,
                              const double* d_v_lo_use, const double* d_lam_hi, const double* d_v_hi_direct,
                              bool has_vhi, double sigma2, int ozaki_slices, double& ec_os_lo, double& ec_os_hi) {
  const Sigma2LaplaceRule rule = sigma2_p1_nodes(sigma2);
  const i64 nn = static_cast<i64>(ne) * ne;
  ArenaScope sc(dev.arena());

  const T* d_vlo_t = nullptr;
  const T* d_vhi_t = nullptr;
  if constexpr (std::is_same_v<T, float>) {
    float* vf = dev.arena().alloc<float>(nn);
    parallel_for(dev, nn, [=] __device__(i64 q) { vf[q] = static_cast<float>(d_v_lo_use[q]); });
    d_vlo_t = vf;
    if (has_vhi && d_v_hi_direct) {
      float* vhf = dev.arena().alloc<float>(nn);
      parallel_for(dev, nn, [=] __device__(i64 q) { vhf[q] = static_cast<float>(d_v_hi_direct[q]); });
      d_vhi_t = vhf;
    }
  } else {
    d_vlo_t = d_v_lo_use;
    d_vhi_t = (has_vhi && d_v_hi_direct) ? d_v_hi_direct : nullptr;
  }

  T* d_pa = dev.arena().alloc<T>(nn);
  T* d_pb = is_rks ? d_pa : dev.arena().alloc<T>(nn);
  T* d_sa = dev.arena().alloc<T>(nn);
  T* d_sb = is_rks ? d_sa : dev.arena().alloc<T>(nn);
  T* d_pav = dev.arena().alloc<T>(nn);
  T* d_pbv = is_rks ? d_pav : dev.arena().alloc<T>(nn);
  T* d_sav = dev.arena().alloc<T>(nn);
  T* d_sbv = is_rks ? d_sav : dev.arena().alloc<T>(nn);
  double* d_acc_lo = dev.arena().alloc_zero<double>(kRedBlocks);
  double* d_acc_hi = has_vhi ? dev.arena().alloc_zero<double>(kRedBlocks) : nullptr;

  auto mul_v = [&](const T* p_in, const T* v_mat, T* pv_out) {
    if constexpr (std::is_same_v<T, float>) {
      // Native FP32 SIMT SGEMM (24-bit precision, ~0.02 ms per 546^3 GEMM, ~4 ms per 3676^3 GEMM!).
      gemm_batched(dev, 'N', 'N', ne, ne, ne, 1.0f, p_in, ne, 0, v_mat, ne, 0, 0.0f, pv_out, ne, 0, 1);
    } else {
      dgemm_dispatch(dev, 'N', 'N', ne, ne, ne, 1.0, p_in, ne, v_mat, ne, 0.0, pv_out, ne, ozaki_slices);
    }
  };

  for (const auto& r : rule.real_nodes) {
    form_laplace_real_t<T>(dev, d_ba, d_eoa, d_eva, ne, na, nva, r.t, d_pa, ozaki_slices);
    if (!is_rks) form_laplace_real_t<T>(dev, d_bb, d_eob, d_evb, ne, nb, nvb, r.t, d_pb, ozaki_slices);
    if (has_vhi) {
      if (d_vhi_t) {
        mul_v(d_pa, d_vhi_t, d_pav);
        if (!is_rks) mul_v(d_pb, d_vhi_t, d_pbv);
        accum_tr_ab_real_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(ne, d_pav, d_pbv, -r.w, d_acc_hi);
      } else {
        accum_diag_v_real_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(ne, d_pa, d_pb, d_lam_hi, -r.w, d_acc_hi);
      }
      LDFT_CUDA(gpuGetLastError());
    }
    mul_v(d_pa, d_vlo_t, d_pav);
    if (!is_rks) mul_v(d_pb, d_vlo_t, d_pbv);
    accum_tr_ab_real_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(ne, d_pav, d_pbv, -r.w, d_acc_lo);
    LDFT_CUDA(gpuGetLastError());
  }

  for (const auto& c : rule.complex_pairs) {
    form_laplace_cossin_t<T>(dev, d_ba, d_eoa, d_eva, ne, na, nva, c.re_z, c.im_z, d_pa, d_sa, ozaki_slices);
    if (!is_rks) {
      form_laplace_cossin_t<T>(dev, d_bb, d_eob, d_evb, ne, nb, nvb, c.re_z, c.im_z, d_pb, d_sb, ozaki_slices);
    }
    if (has_vhi) {
      if (d_vhi_t) {
        mul_v(d_pa, d_vhi_t, d_pav);
        mul_v(d_sa, d_vhi_t, d_sav);
        if (!is_rks) {
          mul_v(d_pb, d_vhi_t, d_pbv);
          mul_v(d_sb, d_vhi_t, d_sbv);
        }
        accum_tr_cossin_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
            ne, d_pav, d_sav, d_pbv, d_sbv, -c.re_c, -c.im_c, d_acc_hi);
      } else {
        accum_diag_v_cossin_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
            ne, d_pa, d_sa, d_pb, d_sb, d_lam_hi, -c.re_c, -c.im_c, d_acc_hi);
      }
      LDFT_CUDA(gpuGetLastError());
    }
    mul_v(d_pa, d_vlo_t, d_pav);
    mul_v(d_sa, d_vlo_t, d_sav);
    if (!is_rks) {
      mul_v(d_pb, d_vlo_t, d_pbv);
      mul_v(d_sb, d_vlo_t, d_sbv);
    }
    accum_tr_cossin_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
        ne, d_pav, d_sav, d_pbv, d_sbv, -c.re_c, -c.im_c, d_acc_lo);
    LDFT_CUDA(gpuGetLastError());
  }

  ec_os_lo = sum_device_acc(dev, d_acc_lo, kRedBlocks);
  if (has_vhi) ec_os_hi = sum_device_acc(dev, d_acc_hi, kRedBlocks);
}

// Compute MR,OS-MP2 = OS(omega_hi; sigma2) - OS(omega_lo; sigma2) reusing B^J on GPU
// via exact 28-node contour-shifted sigma^2-Laplace quadrature (< 5e-11 accuracy, O(1) weights).
// In FP32, direct P @ V_hi SGEMMs beat diagonalizing V_hi + rotating B by 5x-10x with zero eigensolve error.
// In FP64, diagonalizes V_hi once and transforms B in-place (chunked <= 64 MiB).
void compute_mros_varpro(Device& dev, int ne, bool is_rks, double* d_ba64, float* d_ba32, const double* d_eoa,
                         const double* d_eva, int na, int nva, double* d_bb64, float* d_bb32, const double* d_eob,
                         const double* d_evb, int nb, int nvb, const double* d_v_lo, const double* d_v_hi,
                         double sigma2, int ozaki_slices, double& ec_os_lo, double& ec_os_hi) {
  ec_os_lo = 0.0;
  ec_os_hi = 0.0;
  if (na <= 0 || nva <= 0 || nb <= 0 || nvb <= 0 || sigma2 <= 0.0) return;
  const i64 nn = static_cast<i64>(ne) * ne;
  ArenaScope sc(dev.arena());

  if (d_ba32) {
    compute_mros_varpro_impl<float>(dev, ne, is_rks, d_ba32, d_eoa, d_eva, na, nva, d_bb32, d_eob, d_evb, nb, nvb,
                                    d_v_lo, nullptr, d_v_hi, d_v_hi != nullptr, sigma2, ozaki_slices, ec_os_lo,
                                    ec_os_hi);
    return;
  }

  // FP64: diagonalize V_hi = U_hi diag(lam_hi) U_hi^T once and rotate B in-place (<= 64 MiB chunked).
  double* d_lam_hi = d_v_hi ? dev.arena().alloc<double>(ne) : nullptr;
  const double* d_v_lo_use = d_v_lo;
  double* d_v_lo_rot = nullptr;
  if (d_v_hi) {
    d_v_lo_rot = dev.arena().alloc<double>(nn);
    ArenaScope sc_eig(dev.arena());
    double* d_u_hi = dev.arena().alloc<double>(nn);
    double* d_tmp = dev.arena().alloc<double>(nn);
    dev.copy(d_u_hi, d_v_hi, static_cast<std::size_t>(nn) * sizeof(double));
    batch_sym_eigh(dev, ne, 1, d_u_hi, d_lam_hi);
    rotate_b_inplace_chunked(dev, ne, static_cast<i64>(na) * nva, d_u_hi, d_ba64, nullptr, ozaki_slices);
    if (!is_rks) {
      rotate_b_inplace_chunked(dev, ne, static_cast<i64>(nb) * nvb, d_u_hi, d_bb64, nullptr, ozaki_slices);
    }
    gemm_f64(dev, 'N', 'N', ne, ne, ne, 1.0, d_v_lo, ne, d_u_hi, ne, 0.0, d_tmp, ne);
    gemm_f64(dev, 'T', 'N', ne, ne, ne, 1.0, d_u_hi, ne, d_tmp, ne, 0.0, d_v_lo_rot, ne);
    symmetrize_inplace(dev, ne, d_v_lo_rot);
    d_v_lo_use = d_v_lo_rot;
  }

  compute_mros_varpro_impl<double>(dev, ne, is_rks, d_ba64, d_eoa, d_eva, na, nva, d_bb64, d_eob, d_evb, nb, nvb,
                                   d_v_lo_use, d_lam_hi, nullptr, d_v_hi != nullptr, sigma2, ozaki_slices, ec_os_lo,
                                   ec_os_hi);
}

// Tiled/panelled RI VarPro Laplace sigma^2-MR,OS-MP2: never allocates the full O(N^3) B_{P,ia} tensor!
// Panels occupied orbitals into bounded d_b_panel slices and updates all affordable Laplace accumulators
// per panel (all 28 nodes in a single pass when 28 * ne^2 * sizeof(T) fits, else batched).
template <class T>
void compute_mros_varpro_tiled(const GtoDf& df_j, int ne, bool is_rks, const double* d_coa_act, const double* d_cva,
                               const double* d_eoa, const double* d_eva, int na, int nva, const double* d_cob_act,
                               const double* d_cvb, const double* d_eob, const double* d_evb, int nb, int nvb,
                               const double* d_v_lo, const double* d_v_hi, double sigma2, int ozaki_slices,
                               double& ec_os_lo, double& ec_os_hi, int& ri_panels_max, int& ri_passes_tot,
                               const T* h_bia_a = nullptr, const T* h_bia_b = nullptr) {
  ec_os_lo = 0.0;
  ec_os_hi = 0.0;
  if (na <= 0 || nva <= 0 || nb <= 0 || nvb <= 0 || sigma2 <= 0.0) return;

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int nao = df_j.nao();
  const Sigma2LaplaceRule rule = sigma2_p1_nodes(sigma2);
  const int n_real = static_cast<int>(rule.real_nodes.size());
  const int n_cplx = static_cast<int>(rule.complex_pairs.size());
  const i64 nn = static_cast<i64>(ne) * ne;
  const bool has_vhi = (d_v_hi != nullptr);
  ArenaScope sc(dev.arena());

  const T* d_vlo_t = nullptr;
  const T* d_vhi_t = nullptr;
  if constexpr (std::is_same_v<T, float>) {
    float* vf = dev.arena().alloc<float>(nn);
    parallel_for(dev, nn, [=] __device__(i64 q) { vf[q] = static_cast<float>(d_v_lo[q]); });
    d_vlo_t = vf;
    if (has_vhi) {
      float* vhf = dev.arena().alloc<float>(nn);
      parallel_for(dev, nn, [=] __device__(i64 q) { vhf[q] = static_cast<float>(d_v_hi[q]); });
      d_vhi_t = vhf;
    }
  } else {
    d_vlo_t = d_v_lo;
    d_vhi_t = has_vhi ? d_v_hi : nullptr;
  }

  double* d_acc_lo = dev.arena().alloc_zero<double>(kRedBlocks);
  double* d_acc_hi = has_vhi ? dev.arena().alloc_zero<double>(kRedBlocks) : nullptr;

  auto mul_v = [&](const T* p_in, const T* v_mat, T* pv_out) {
    if constexpr (std::is_same_v<T, float>) {
      gemm_batched(dev, 'N', 'N', ne, ne, ne, 1.0f, p_in, ne, 0, v_mat, ne, 0, 0.0f, pv_out, ne, 0, 1);
    } else {
      dgemm_dispatch(dev, 'N', 'N', ne, ne, ne, 1.0, p_in, ne, v_mat, ne, 0.0, pv_out, ne, ozaki_slices);
    }
  };

  auto run_batch = [&](int r0, int nr_cur, int c0, int nc_cur) {
    if (nr_cur <= 0 && nc_cur <= 0) return;
    ArenaScope sc_b(dev.arena());
    T* d_pa_r = (nr_cur > 0) ? dev.arena().alloc<T>(static_cast<i64>(nr_cur) * nn) : nullptr;
    T* d_pb_r = (nr_cur > 0) ? (is_rks ? d_pa_r : dev.arena().alloc<T>(static_cast<i64>(nr_cur) * nn)) : nullptr;
    T* d_pa_c = (nc_cur > 0) ? dev.arena().alloc<T>(static_cast<i64>(nc_cur) * nn) : nullptr;
    T* d_pa_s = (nc_cur > 0) ? dev.arena().alloc<T>(static_cast<i64>(nc_cur) * nn) : nullptr;
    T* d_pb_c = (nc_cur > 0) ? (is_rks ? d_pa_c : dev.arena().alloc<T>(static_cast<i64>(nc_cur) * nn)) : nullptr;
    T* d_pb_s = (nc_cur > 0) ? (is_rks ? d_pa_s : dev.arena().alloc<T>(static_cast<i64>(nc_cur) * nn)) : nullptr;

    auto accum_spin = [&](const double* d_co_act, const double* d_cv, const double* d_eo, const double* d_ev, int no,
                          int nv, T* p_r, T* p_c, T* p_s, const T* h_bia) {
      ArenaScope sc_p(dev.arena());
      const std::size_t free_p = dev.arena().capacity() - dev.arena().used();
      const std::size_t one_occ = static_cast<std::size_t>(ne) * static_cast<std::size_t>(nv) * sizeof(T);
      const std::size_t headroom = std::min<std::size_t>(free_p / 2, 256ULL << 20);
      const std::size_t cap = (df_j.b_device_cols() < ne) ? (768ULL << 20) : (384ULL << 20);
      const std::size_t budget = (free_p > headroom) ? std::min(cap, (free_p - headroom) / 2) : one_occ;
      const int io_blk = std::clamp<int>(static_cast<int>(budget / std::max<std::size_t>(one_occ, 1ULL)), 1, no);
      T* d_b_panel = dev.arena().alloc<T>(static_cast<i64>(ne) * io_blk * nv);
      ri_passes_tot += 1;
      ri_panels_max = std::max(ri_panels_max, (no + io_blk - 1) / io_blk);

      for (int i0 = 0; i0 < no; i0 += io_blk) {
        const int ni = std::min(io_blk, no - i0);
        if (h_bia) {
          dev.upload(d_b_panel, h_bia + static_cast<i64>(i0) * ne * nv,
                     static_cast<std::size_t>(ne) * ni * nv * sizeof(T));
        } else if constexpr (std::is_same_v<T, float>) {
          df_j.mo_ov_tensor_f32(d_co_act + static_cast<i64>(i0) * nao, ni, d_cv, nv, d_b_panel);
        } else {
          df_j.mo_ov_tensor(d_co_act + static_cast<i64>(i0) * nao, ni, d_cv, nv, d_b_panel);
        }
        const bool acc = (i0 > 0);
        for (int k = 0; k < nr_cur; ++k) {
          form_laplace_real_t<T>(dev, d_b_panel, d_eo + i0, d_ev, ne, ni, nv, rule.real_nodes[r0 + k].t, p_r + k * nn,
                                 ozaki_slices, acc, /*mirror_upper=*/false);
        }
        for (int k = 0; k < nc_cur; ++k) {
          const auto& cp = rule.complex_pairs[c0 + k];
          form_laplace_cossin_t<T>(dev, d_b_panel, d_eo + i0, d_ev, ne, ni, nv, cp.re_z, cp.im_z, p_c + k * nn,
                                   p_s + k * nn, ozaki_slices, acc, /*mirror_upper=*/false);
        }
      }
      if constexpr (std::is_same_v<T, float>) {
        if (nr_cur > 0) mirror_lower_to_upper_batch_f32(dev, ne, nr_cur, p_r);
        if (nc_cur > 0) {
          mirror_lower_to_upper_batch_f32(dev, ne, nc_cur, p_c);
          mirror_lower_to_upper_batch_f32(dev, ne, nc_cur, p_s);
        }
      }
    };

    accum_spin(d_coa_act, d_cva, d_eoa, d_eva, na, nva, d_pa_r, d_pa_c, d_pa_s, h_bia_a);
    if (!is_rks) accum_spin(d_cob_act, d_cvb, d_eob, d_evb, nb, nvb, d_pb_r, d_pb_c, d_pb_s, h_bia_b);

    // Panel buffer is now freed; contract all accumulated Laplace matrices in sc_eval.
    ArenaScope sc_eval(dev.arena());
    T* d_pav = dev.arena().alloc<T>(nn);
    T* d_pbv = is_rks ? d_pav : dev.arena().alloc<T>(nn);
    T* d_sav = (nc_cur > 0) ? dev.arena().alloc<T>(nn) : nullptr;
    T* d_sbv = (nc_cur > 0) ? (is_rks ? d_sav : dev.arena().alloc<T>(nn)) : nullptr;

    for (int k = 0; k < nr_cur; ++k) {
      const auto& rn = rule.real_nodes[r0 + k];
      const T* pa = d_pa_r + k * nn;
      const T* pb = d_pb_r + k * nn;
      if (has_vhi) {
        mul_v(pa, d_vhi_t, d_pav);
        if (!is_rks) mul_v(pb, d_vhi_t, d_pbv);
        accum_tr_ab_real_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(ne, d_pav, d_pbv, -rn.w, d_acc_hi);
        LDFT_CUDA(gpuGetLastError());
      }
      mul_v(pa, d_vlo_t, d_pav);
      if (!is_rks) mul_v(pb, d_vlo_t, d_pbv);
      accum_tr_ab_real_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(ne, d_pav, d_pbv, -rn.w, d_acc_lo);
      LDFT_CUDA(gpuGetLastError());
    }
    for (int k = 0; k < nc_cur; ++k) {
      const auto& cp = rule.complex_pairs[c0 + k];
      const T* pac = d_pa_c + k * nn;
      const T* pas = d_pa_s + k * nn;
      const T* pbc = d_pb_c + k * nn;
      const T* pbs = d_pb_s + k * nn;
      if (has_vhi) {
        mul_v(pac, d_vhi_t, d_pav);
        mul_v(pas, d_vhi_t, d_sav);
        if (!is_rks) {
          mul_v(pbc, d_vhi_t, d_pbv);
          mul_v(pbs, d_vhi_t, d_sbv);
        }
        accum_tr_cossin_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
            ne, d_pav, d_sav, d_pbv, d_sbv, -cp.re_c, -cp.im_c, d_acc_hi);
        LDFT_CUDA(gpuGetLastError());
      }
      mul_v(pac, d_vlo_t, d_pav);
      mul_v(pas, d_vlo_t, d_sav);
      if (!is_rks) {
        mul_v(pbc, d_vlo_t, d_pbv);
        mul_v(pbs, d_vlo_t, d_sbv);
      }
      accum_tr_cossin_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
          ne, d_pav, d_sav, d_pbv, d_sbv, -cp.re_c, -cp.im_c, d_acc_lo);
      LDFT_CUDA(gpuGetLastError());
    }
  };

  const std::size_t free_m = dev.arena().capacity() - dev.arena().used();
  const std::size_t mat_bytes = static_cast<std::size_t>(nn) * sizeof(T);
  const int spin_mult = is_rks ? 1 : 2;
  const std::size_t one_occ_max =
      static_cast<std::size_t>(ne) * static_cast<std::size_t>(std::max(nva, nvb)) * sizeof(T);
  const std::size_t ws_m =
      std::max<std::size_t>(one_occ_max + (256ULL << 20), static_cast<std::size_t>(2 * spin_mult) * mat_bytes);
  const int min_mats = (n_cplx > 0) ? (2 * spin_mult) : spin_mult;
  const int avail_mats =
      (free_m > ws_m) ? std::max(min_mats, static_cast<int>((free_m - ws_m) / std::max<std::size_t>(mat_bytes, 1ULL)))
                      : min_mats;
  const int total_mats = (n_real + 2 * n_cplx) * spin_mult;

  if (avail_mats >= total_mats) {
    run_batch(0, n_real, 0, n_cplx);
  } else {
    const int b_real = std::clamp(avail_mats / spin_mult, 1, std::max(1, n_real));
    for (int r0 = 0; r0 < n_real; r0 += b_real) {
      run_batch(r0, std::min(b_real, n_real - r0), 0, 0);
    }
    const int b_cplx = std::clamp(avail_mats / (2 * spin_mult), 1, std::max(1, n_cplx));
    for (int c0 = 0; c0 < n_cplx; c0 += b_cplx) {
      run_batch(0, 0, c0, std::min(b_cplx, n_cplx - c0));
    }
  }

  ec_os_lo = sum_device_acc(dev, d_acc_lo, kRedBlocks);
  if (has_vhi) ec_os_hi = sum_device_acc(dev, d_acc_hi, kRedBlocks);
}

// ============================================================================
// Optimization 4: Strict O(N^3), O(N^2)-VRAM AO-LS-THC TenXC v7 Helpers
// ============================================================================

struct GapInfo {
  double eo_min = 0.0, eo_max = 0.0;
  double ev_min = 0.0, ev_max = 0.0;
  double mu_f = 0.0;
  double dmin = 1.0e-5, dmax = 1.0;
};

GapInfo analyze_gaps(const double* eps_o, int nocc, const double* eps_v, int nvirt) {
  GapInfo g;
  if (nocc <= 0 || nvirt <= 0) return g;
  g.eo_min = g.eo_max = eps_o[0];
  for (int i = 1; i < nocc; ++i) {
    g.eo_min = std::min(g.eo_min, eps_o[i]);
    g.eo_max = std::max(g.eo_max, eps_o[i]);
  }
  g.ev_min = g.ev_max = eps_v[0];
  for (int a = 1; a < nvirt; ++a) {
    g.ev_min = std::min(g.ev_min, eps_v[a]);
    g.ev_max = std::max(g.ev_max, eps_v[a]);
  }
  g.mu_f = 0.5 * (g.eo_max + g.ev_min);
  g.dmin = std::max(g.ev_min - g.eo_max, 1.0e-5);
  g.dmax = std::max(g.ev_max - g.eo_min, g.dmin * 1.0001);
  return g;
}

// Tiny dense host Householder QR for minimax cosine transform fitting (matches gto_rpa_thc.cu).
struct HostQrFactor {
  int m_data = 0, n_cols = 0, rows = 0;
  std::vector<double> r_mat, v_store, betas;
  std::vector<int> v_off;

  void factor(int m, int n, const std::vector<double>& e_mat, double ridge_sqrt) {
    m_data = m;
    n_cols = n;
    rows = (ridge_sqrt > 0.0) ? (m + n) : m;
    r_mat.assign(static_cast<std::size_t>(rows) * n, 0.0);
    for (int p = 0; p < m; ++p) {
      std::memcpy(r_mat.data() + static_cast<std::size_t>(p) * n, e_mat.data() + static_cast<std::size_t>(p) * n,
                  static_cast<std::size_t>(n) * sizeof(double));
    }
    if (ridge_sqrt > 0.0) {
      for (int k = 0; k < n; ++k) r_mat[static_cast<std::size_t>(m + k) * n + k] = ridge_sqrt;
    }
    v_store.clear();
    v_off.assign(n, 0);
    betas.assign(n, 0.0);
    for (int j = 0; j < n; ++j) {
      const int len = rows - j;
      v_off[j] = static_cast<int>(v_store.size());
      v_store.resize(v_store.size() + static_cast<std::size_t>(len), 0.0);
      double norm2 = 0.0;
      for (int i = j; i < rows; ++i) {
        const double val = r_mat[static_cast<std::size_t>(i) * n + j];
        norm2 += val * val;
      }
      const double norm = std::sqrt(norm2);
      if (!(norm > 0.0)) continue;
      const double a_jj = r_mat[static_cast<std::size_t>(j) * n + j];
      const double sign = (a_jj >= 0.0) ? 1.0 : -1.0;
      const double inv_u0 = 1.0 / (a_jj + sign * norm);
      double* vj = v_store.data() + v_off[j];
      vj[0] = 1.0;
      double vnorm2 = 1.0;
      for (int i = j + 1; i < rows; ++i) {
        const double vi = r_mat[static_cast<std::size_t>(i) * n + j] * inv_u0;
        vj[i - j] = vi;
        vnorm2 += vi * vi;
      }
      const double beta = 2.0 / vnorm2;
      betas[j] = beta;
      for (int col = j; col < n; ++col) {
        double dot = 0.0;
        for (int i = j; i < rows; ++i) dot += vj[i - j] * r_mat[static_cast<std::size_t>(i) * n + col];
        const double s = beta * dot;
        for (int i = j; i < rows; ++i) r_mat[static_cast<std::size_t>(i) * n + col] -= s * vj[i - j];
      }
    }
  }

  bool solve(const std::vector<double>& b_in, std::vector<double>& x_out) const {
    if (n_cols <= 0 || rows < n_cols || m_data < 0 || rows < m_data) return false;
    std::vector<double> rhs(static_cast<std::size_t>(rows), 0.0);
    std::memcpy(rhs.data(), b_in.data(), static_cast<std::size_t>(m_data) * sizeof(double));
    for (int j = 0; j < n_cols; ++j) {
      const double beta = betas[j];
      if (beta == 0.0) continue;
      const double* vj = v_store.data() + v_off[j];
      double dot = 0.0;
      for (int i = j; i < rows; ++i) dot += vj[i - j] * rhs[i];
      const double s = beta * dot;
      for (int i = j; i < rows; ++i) rhs[i] -= s * vj[i - j];
    }
    x_out.assign(static_cast<std::size_t>(n_cols), 0.0);
    for (int i = n_cols - 1; i >= 0; --i) {
      double s = rhs[i];
      const double* row = r_mat.data() + static_cast<std::size_t>(i) * n_cols;
      for (int k = i + 1; k < n_cols; ++k) s -= row[k] * x_out[k];
      if (!(std::fabs(row[i]) > 1.0e-30) || !std::isfinite(s)) return false;
      x_out[i] = s / row[i];
    }
    return true;
  }
};

struct ThcCosGrid {
  int ntau = 0;
  std::vector<double> tau;        // [ntau]
  std::vector<double> gamma_cos;  // [nomega * ntau] row-major: sum_k gamma[m, k] exp(-tau[k] D) ~ 2D/(D^2 + w_m^2)
};

ThcCosGrid build_thc_cos_grid(double dmin, double dmax, const double* omegas, int nomega, bool high_prec) {
  const double d0 = std::max(dmin, 1.0e-5);
  const double d1 = std::max(dmax, d0 * 1.0001);
  ThcCosGrid st;
  if (high_prec) {
    constexpr int kN = 56;
    constexpr int kM = 256;
    const double r_span = std::max(d1 / d0, 1.0001);
    const double x_lo = 0.95;
    const double x_hi = r_span * 1.05;
    const double tmin = 0.005 / x_hi;
    const double tmax = 25.0 / x_lo;
    const double ratio = tmax / tmin;
    const double inv_d0 = 1.0 / d0;
    st.ntau = kN;
    st.tau.resize(kN);
    std::vector<double> tau_u(kN);
    for (int k = 0; k < kN; ++k) {
      tau_u[k] = tmin * std::pow(ratio, static_cast<double>(k) / (kN - 1));
      st.tau[k] = tau_u[k] * inv_d0;
    }
    st.gamma_cos.assign(static_cast<std::size_t>(nomega) * kN, 0.0);
    const double a_log = std::log(x_lo), b_log = std::log(x_hi);
    std::vector<double> xgrid(kM), E(static_cast<std::size_t>(kM) * kN);
    for (int p = 0; p < kM; ++p) {
      const double s = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(p) / (kM - 1)));
      xgrid[p] = std::exp(a_log + (b_log - a_log) * s);
      double* ep = E.data() + static_cast<std::size_t>(p) * kN;
      for (int k = 0; k < kN; ++k) ep[k] = std::exp(-tau_u[k] * xgrid[p]);
    }
    HostQrFactor qr;
    qr.factor(kM, kN, E, 1.0e-13);
    std::vector<double> target(kM), sol(kN);
    for (int m = 0; m < nomega; ++m) {
      const double wu = omegas[m] * inv_d0;
      const double wu2 = wu * wu;
      for (int p = 0; p < kM; ++p) target[p] = (2.0 * xgrid[p]) / (xgrid[p] * xgrid[p] + wu2);
      if (qr.solve(target, sol)) {
        double* dst = st.gamma_cos.data() + static_cast<std::size_t>(m) * kN;
        for (int k = 0; k < kN; ++k) dst[k] = sol[k] * inv_d0;
      }
    }
    return st;
  }

  const int ntau = std::max(16, minimax_recommended_n(d0, d1, 1.0e-7));
  const MinimaxGrid mg = minimax_grid(ntau, d0, d1);
  st.ntau = ntau;
  st.tau = mg.tau;
  st.gamma_cos.assign(static_cast<std::size_t>(nomega) * ntau, 0.0);

  bool exact_minimax_omega = (nomega == mg.n);
  if (exact_minimax_omega) {
    for (int m = 0; m < nomega; ++m) {
      const double sc = std::max(1.0, std::fabs(mg.omega[m]));
      if (std::fabs(omegas[m] - mg.omega[m]) > 1.0e-11 * sc) {
        exact_minimax_omega = false;
        break;
      }
    }
  }
  if (exact_minimax_omega) {
    st.gamma_cos = mg.cos_transform;
    return st;
  }

  constexpr int kM = 200;
  const double r_span = std::max(d1 / d0, 1.0001);
  const double log_r = std::log(r_span);
  std::vector<double> xgrid(kM), tau_u(ntau), E(static_cast<std::size_t>(kM) * ntau);
  for (int k = 0; k < ntau; ++k) tau_u[k] = mg.tau[k] * d0;
  for (int p = 0; p < kM; ++p) {
    const double s = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(p) / (kM - 1)));
    xgrid[p] = std::exp(log_r * s);
    for (int k = 0; k < ntau; ++k) E[static_cast<std::size_t>(p) * ntau + k] = std::exp(-tau_u[k] * xgrid[p]);
  }
  constexpr int kNumRidges = 6;
  constexpr double kRidges[kNumRidges] = {1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2};
  std::array<HostQrFactor, kNumRidges> qrs;
  for (int r = 0; r < kNumRidges; ++r) qrs[r].factor(kM, ntau, E, kRidges[r]);

  const double inv_d0 = 1.0 / d0;
  std::vector<double> target(kM), sol(ntau);
  for (int m = 0; m < nomega; ++m) {
    const double wu = omegas[m] * inv_d0;
    const double wu2 = wu * wu;
    for (int p = 0; p < kM; ++p) target[p] = (2.0 * xgrid[p]) / (xgrid[p] * xgrid[p] + wu2);
    bool ok = false;
    for (int r = 0; r < kNumRidges; ++r) {
      if (!qrs[r].solve(target, sol)) continue;
      double max_c = 0.0;
      for (double v : sol) max_c = std::max(max_c, std::fabs(v));
      if (max_c <= 250.0) {
        ok = true;
        break;
      }
    }
    if (!ok) (void)qrs[kNumRidges - 1].solve(target, sol);
    double* dst = st.gamma_cos.data() + static_cast<std::size_t>(m) * ntau;
    for (int k = 0; k < ntau; ++k) dst[k] = sol[k] * inv_d0;
  }
  return st;
}

template <class T>
void build_thc_green_real(Device& dev, const T* d_x_mo, const double* d_eps, int ncol, int nmu, double mu_f,
                          double beta, T* d_tmp, T* d_g, int ozaki_slices) {
  if (ncol <= 0) {
    dev.zero(d_g, static_cast<std::size_t>(nmu) * nmu * sizeof(T));
    return;
  }
  const i64 tot = static_cast<i64>(ncol) * nmu;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int c = static_cast<int>(idx % ncol);
    const double arg = 0.5 * beta * (d_eps[c] - mu_f);
    const double e = (arg < 50.0) ? exp(arg) : exp(50.0);
    d_tmp[idx] = static_cast<T>(static_cast<double>(d_x_mo[idx]) * e);
  });
  gemm_t<T>(dev, 'T', 'N', nmu, nmu, ncol, static_cast<T>(1), d_tmp, ncol, d_tmp, ncol, static_cast<T>(0), d_g, nmu,
            ozaki_slices);
}

template <class T>
void build_thc_green_cplx(Device& dev, const T* d_x_mo, const double* d_eps, int ncol, int nmu, double mu_f,
                          double sign, double re_z, double im_z, T* d_tmp_a, T* d_tmp_b, T* d_g_re, T* d_g_im,
                          int ozaki_slices) {
  if (ncol <= 0) {
    dev.zero(d_g_re, static_cast<std::size_t>(nmu) * nmu * sizeof(T));
    dev.zero(d_g_im, static_cast<std::size_t>(nmu) * nmu * sizeof(T));
    return;
  }
  const i64 tot = static_cast<i64>(ncol) * nmu;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int c = static_cast<int>(idx % ncol);
    const double de = d_eps[c] - mu_f;
    const double arg = 0.5 * sign * re_z * de;
    const double e = (arg < 50.0) ? exp(arg) : exp(50.0);
    const double phi = sign * im_z * de;
    const double av = static_cast<double>(d_x_mo[idx]) * e;
    d_tmp_a[idx] = static_cast<T>(av);
    d_tmp_b[idx] = static_cast<T>(av * cos(phi));
  });
  gemm_t<T>(dev, 'T', 'N', nmu, nmu, ncol, static_cast<T>(1), d_tmp_a, ncol, d_tmp_b, ncol, static_cast<T>(0), d_g_re,
            nmu, ozaki_slices);
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int c = static_cast<int>(idx % ncol);
    const double phi = sign * im_z * (d_eps[c] - mu_f);
    d_tmp_b[idx] = static_cast<T>(static_cast<double>(d_tmp_a[idx]) * sin(phi));
  });
  gemm_t<T>(dev, 'T', 'N', nmu, nmu, ncol, static_cast<T>(1), d_tmp_a, ncol, d_tmp_b, ncol, static_cast<T>(0), d_g_im,
            nmu, ozaki_slices);
}

// Exact direct frequency-domain (-chi^0)(i*omega) in FP64 for tiny nocc_tot <= 4 (preserves exact 1e/2e theorems).
void accum_thc_chi0_direct(Device& dev, const double* d_xo, const double* d_xv, const double* d_eo, const double* d_ev,
                           int nocc, int nvirt, int nmu, double omega, double spin_factor, double* d_work_vn,
                           double* d_chi0) {
  if (nocc <= 0 || nvirt <= 0) return;
  const double w2 = omega * omega;
  const i64 tot = static_cast<i64>(nvirt) * nmu;
  for (int i = 0; i < nocc; ++i) {
    parallel_for(dev, tot, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx % nvirt);
      const int g = static_cast<int>(idx / nvirt);
      const double d = d_ev[a] - d_eo[i];
      const double f = (d > 1.0e-14) ? sqrt((2.0 * d) / (d * d + w2)) : 0.0;
      d_work_vn[idx] = f * d_xo[i + static_cast<i64>(nocc) * g] * d_xv[idx];
    });
    gemm_f64(dev, 'T', 'N', nmu, nmu, nvirt, spin_factor, d_work_vn, nvirt, d_work_vn, nvirt, 1.0, d_chi0, nmu);
  }
}

// Accumulate Re[(coef_re + i coef_im) * Tr((a_re + i a_im)(b_re + i b_im))] for THC complex contour nodes.
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void thc_accum_tr_ab_cplx_kernel(
    int n, const T* __restrict__ a_re, const T* __restrict__ a_im, const T* __restrict__ b_re,
    const T* __restrict__ b_im, double coef_re, double coef_im, double* __restrict__ d_acc) {
  __shared__ double sm[256];
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  const i64 tid = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  double acc = 0.0;
  for (i64 idx = tid; idx < nn; idx += stride) {
    const i64 g = idx % n64;
    const i64 h = idx / n64;
    const i64 hg = h + n64 * g;
    const double ar = static_cast<double>(a_re[idx]);
    const double ai = static_cast<double>(a_im[idx]);
    const double br = static_cast<double>(b_re[hg]);
    const double bi = static_cast<double>(b_im[hg]);
    const double t_re = ar * br - ai * bi;
    const double t_im = ar * bi + ai * br;
    acc += coef_re * t_re - coef_im * t_im;
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += sm[0];
}

// Form THC core representation for a symmetric PSD auxiliary interaction V (ne x ne):
//   - If rank r < 0.618 * nmu (always true on standard THC grids): stores Q = diag(sqrt(lam)) U^T Theta_j (r x nmu),
//     giving faster O(r nmu^2 + r^2 nmu) contraction M = Q P Q^T (r x r) and smaller O(r nmu) VRAM.
//   - Otherwise: stores Z = Theta_j^T V Theta_j (nmu x nmu) directly and contracts A = Z P (nmu x nmu).
template <class T>
struct ThcVCore {
  bool factored = false;
  int r = 0;          // rank if factored, else nmu
  T* d_mat = nullptr; // r x nmu (if factored) or nmu x nmu (if !factored)

  void build(Device& dev, int ne, int nmu, const double* d_v, const double* d_theta64, int ozaki_slices) {
    const i64 ne2 = static_cast<i64>(ne) * ne;
    const i64 nmu2 = static_cast<i64>(nmu) * nmu;
    std::vector<T> h_q;
    int keep = ne;
    bool use_factored = false;
    {
      ArenaScope sc_e(dev.arena());
      double* d_v_eig = dev.arena().alloc<double>(ne2);
      double* d_ev = dev.arena().alloc<double>(ne);
      dev.copy(d_v_eig, d_v, static_cast<std::size_t>(ne2) * sizeof(double));
      std::vector<double> h_ev;
      batch_sym_eigh(dev, ne, 1, d_v_eig, d_ev, &h_ev);
      const double ev_max = h_ev[ne - 1];
      int first = 0;
      if (ev_max > 0.0) {
        const double thr = 1.0e-12 * ev_max;
        while (first < ne && h_ev[first] <= thr) ++first;
        keep = std::max(1, ne - first);
      }
      if (static_cast<double>(keep) < 0.618 * static_cast<double>(nmu)) {
        // Compute Q_64 = diag(sqrt(lam)) @ U_keep^T @ Theta_j (keep x nmu) in FP64, then cast to T.
        double* d_su = dev.arena().alloc<double>(static_cast<i64>(ne) * keep);
        const double* u_base = d_v_eig + static_cast<i64>(first) * ne;
        const double* ev_base = d_ev + first;
        parallel_for(dev, static_cast<i64>(ne) * keep, [=] __device__(i64 idx) {
          const int col = static_cast<int>(idx / ne);
          const double lam = ev_base[col];
          d_su[idx] = u_base[idx] * ((lam > 0.0) ? sqrt(lam) : 0.0);
        });
        double* d_q64 = dev.arena().alloc<double>(static_cast<i64>(keep) * nmu);
        dgemm_dispatch(dev, 'T', 'N', keep, nmu, ne, 1.0, d_su, ne, d_theta64, ne, 0.0, d_q64, keep, ozaki_slices);
        h_q.resize(static_cast<std::size_t>(keep) * nmu);
        if constexpr (std::is_same_v<T, double>) {
          dev.download(h_q.data(), d_q64, h_q.size() * sizeof(double));
        } else {
          float* d_q32 = dev.arena().alloc<float>(static_cast<i64>(keep) * nmu);
          parallel_for(dev, static_cast<i64>(keep) * nmu, [=] __device__(i64 idx) {
            d_q32[idx] = static_cast<float>(d_q64[idx]);
          });
          dev.download(h_q.data(), d_q32, h_q.size() * sizeof(float));
        }
        use_factored = true;
      }
    }

    if (use_factored) {
      factored = true;
      r = keep;
      d_mat = dev.arena().alloc<T>(static_cast<i64>(r) * nmu);
      dev.upload(d_mat, h_q.data(), h_q.size() * sizeof(T));
      return;
    }

    // Fallback: dense Z = Theta_j^T V Theta_j (nmu x nmu).
    factored = false;
    r = nmu;
    d_mat = dev.arena().alloc<T>(nmu2);
    ArenaScope sc_z(dev.arena());
    double* d_tmp = dev.arena().alloc<double>(static_cast<i64>(ne) * nmu);
    double* d_z64 = std::is_same_v<T, double> ? reinterpret_cast<double*>(d_mat) : dev.arena().alloc<double>(nmu2);
    dgemm_dispatch(dev, 'N', 'N', ne, nmu, ne, 1.0, d_v, ne, d_theta64, ne, 0.0, d_tmp, ne, ozaki_slices);
    dgemm_dispatch(dev, 'T', 'N', nmu, nmu, ne, 1.0, d_theta64, ne, d_tmp, ne, 0.0, d_z64, nmu, ozaki_slices);
    symmetrize_inplace(dev, nmu, d_z64);
    if constexpr (std::is_same_v<T, float>) {
      float* mat_out = d_mat;
      parallel_for(dev, nmu2, [=] __device__(i64 idx) { mat_out[idx] = static_cast<float>(d_z64[idx]); });
    }
  }
};

// Strict O(N_t N_mu^2 (N_o + N_v + N_mu)) = O(N^3), O(N^2)-VRAM THC VarPro MR,OS-MP2 = OS(v_hi) - OS(v_lo).
template <class T>
void compute_mros_thc_varpro(Device& dev, int ne, int nmu, bool is_rks, const T* d_xoa, const T* d_xva,
                             const double* d_eoa, const double* d_eva, int na, int nva, double mu_a, const T* d_xob,
                             const T* d_xvb, const double* d_eob, const double* d_evb, int nb, int nvb, double mu_b,
                             const double* d_v_lo, const double* d_v_hi, const double* d_theta64, double sigma2,
                             int ozaki_slices, double& ec_os_lo, double& ec_os_hi) {
  ec_os_lo = 0.0;
  ec_os_hi = 0.0;
  if (na <= 0 || nva <= 0 || nb <= 0 || nvb <= 0 || sigma2 <= 0.0) return;
  const Sigma2LaplaceRule rule = sigma2_p1_nodes(sigma2);
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const int max_col = std::max({na, nva, nb, nvb});

  ArenaScope sc(dev.arena());
  ThcVCore<T> core_lo, core_hi;
  core_lo.build(dev, ne, nmu, d_v_lo, d_theta64, ozaki_slices);
  if (d_v_hi) core_hi.build(dev, ne, nmu, d_v_hi, d_theta64, ozaki_slices);

  const int max_r = std::max(core_lo.r, d_v_hi ? core_hi.r : 1);
  const i64 max_r2 = static_cast<i64>(max_r) * max_r;
  const bool need_cplx = !rule.complex_pairs.empty();
  const int cmult = need_cplx ? 2 : 1;

  // In RKS, reuse d_go in-place as d_pa (4*nmu^2 instead of 6*nmu^2 -> saves 33% of THC MR-OS VRAM!).
  // In UKS, reuse d_go in-place as d_pb after building d_pa (6*nmu^2 instead of 8*nmu^2).
  T* d_tmp_a = dev.arena().alloc<T>(static_cast<i64>(max_col) * nmu);
  T* d_tmp_b = need_cplx ? dev.arena().alloc<T>(static_cast<i64>(max_col) * nmu) : nullptr;
  T* d_go = dev.arena().alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_gv = dev.arena().alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_pa = is_rks ? d_go : dev.arena().alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_pb = d_go;
  T* d_qt = dev.arena().alloc<T>(static_cast<i64>(cmult) * max_r * nmu);
  T* d_ma = dev.arena().alloc<T>(static_cast<i64>(cmult) * max_r2);
  T* d_mb = is_rks ? d_ma : dev.arena().alloc<T>(static_cast<i64>(cmult) * max_r2);
  double* d_acc_lo = dev.arena().alloc_zero<double>(kRedBlocks);
  double* d_acc_hi = d_v_hi ? dev.arena().alloc_zero<double>(kRedBlocks) : nullptr;

  auto contract_core_real = [&](const ThcVCore<T>& core, const T* p_src, T* m_dst) {
    if (core.factored) {
      gemm_t<T>(dev, 'N', 'N', core.r, nmu, nmu, static_cast<T>(1), core.d_mat, core.r, p_src, nmu, static_cast<T>(0),
                d_qt, core.r, ozaki_slices);
      gemm_t<T>(dev, 'N', 'T', core.r, core.r, nmu, static_cast<T>(1), d_qt, core.r, core.d_mat, core.r,
                static_cast<T>(0), m_dst, core.r, ozaki_slices);
    } else {
      gemm_t<T>(dev, 'N', 'N', nmu, nmu, nmu, static_cast<T>(1), core.d_mat, nmu, p_src, nmu, static_cast<T>(0), m_dst,
                nmu, ozaki_slices);
    }
  };

  auto contract_core_cplx = [&](const ThcVCore<T>& core, const T* p_src, T* m_dst) {
    const i64 r2 = static_cast<i64>(core.r) * core.r;
    if (core.factored) {
      gemm_t<T>(dev, 'N', 'N', core.r, 2 * nmu, nmu, static_cast<T>(1), core.d_mat, core.r, p_src, nmu,
                static_cast<T>(0), d_qt, core.r, ozaki_slices);
      gemm_t<T>(dev, 'N', 'T', core.r, core.r, nmu, static_cast<T>(1), d_qt, core.r, core.d_mat, core.r,
                static_cast<T>(0), m_dst, core.r, ozaki_slices);
      gemm_t<T>(dev, 'N', 'T', core.r, core.r, nmu, static_cast<T>(1), d_qt + static_cast<i64>(core.r) * nmu, core.r,
                core.d_mat, core.r, static_cast<T>(0), m_dst + r2, core.r, ozaki_slices);
    } else {
      gemm_t<T>(dev, 'N', 'N', nmu, 2 * nmu, nmu, static_cast<T>(1), core.d_mat, nmu, p_src, nmu, static_cast<T>(0),
                m_dst, nmu, ozaki_slices);
    }
  };

  for (const auto& rn : rule.real_nodes) {
    build_thc_green_real<T>(dev, d_xoa, d_eoa, na, nmu, mu_a, +rn.t, d_tmp_a, d_go, ozaki_slices);
    build_thc_green_real<T>(dev, d_xva, d_eva, nva, nmu, mu_a, -rn.t, d_tmp_a, d_gv, ozaki_slices);
    parallel_for(dev, nmu2, [=] __device__(i64 q) { d_pa[q] = d_go[q] * d_gv[q]; });
    if (!is_rks) {
      build_thc_green_real<T>(dev, d_xob, d_eob, nb, nmu, mu_b, +rn.t, d_tmp_a, d_go, ozaki_slices);
      build_thc_green_real<T>(dev, d_xvb, d_evb, nvb, nmu, mu_b, -rn.t, d_tmp_a, d_gv, ozaki_slices);
      parallel_for(dev, nmu2, [=] __device__(i64 q) { d_pb[q] = d_go[q] * d_gv[q]; });
    }

    contract_core_real(core_lo, d_pa, d_ma);
    if (!is_rks) contract_core_real(core_lo, d_pb, d_mb);
    accum_tr_ab_real_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(core_lo.r, d_ma, d_mb, -rn.w, d_acc_lo);
    LDFT_CUDA(gpuGetLastError());

    if (d_v_hi) {
      contract_core_real(core_hi, d_pa, d_ma);
      if (!is_rks) contract_core_real(core_hi, d_pb, d_mb);
      accum_tr_ab_real_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(core_hi.r, d_ma, d_mb, -rn.w, d_acc_hi);
      LDFT_CUDA(gpuGetLastError());
    }
  }

  for (const auto& cp : rule.complex_pairs) {
    T* d_gor = d_go;
    T* d_goi = d_go + nmu2;
    T* d_gvr = d_gv;
    T* d_gvi = d_gv + nmu2;

    auto build_p_cplx = [&](const T* xo, const double* eo, int no, const T* xv, const double* ev, int nv, double mu_f,
                            T* p_dst) {
      build_thc_green_cplx<T>(dev, xo, eo, no, nmu, mu_f, +1.0, cp.re_z, cp.im_z, d_tmp_a, d_tmp_b, d_gor, d_goi,
                              ozaki_slices);
      build_thc_green_cplx<T>(dev, xv, ev, nv, nmu, mu_f, -1.0, cp.re_z, cp.im_z, d_tmp_a, d_tmp_b, d_gvr, d_gvi,
                              ozaki_slices);
      T* pr = p_dst;
      T* pi = p_dst + nmu2;
      parallel_for(dev, nmu2, [=] __device__(i64 q) {
        const double gor = static_cast<double>(d_gor[q]), goi = static_cast<double>(d_goi[q]);
        const double gvr = static_cast<double>(d_gvr[q]), gvi = static_cast<double>(d_gvi[q]);
        pr[q] = static_cast<T>(gor * gvr - goi * gvi);
        pi[q] = static_cast<T>(gor * gvi + goi * gvr);
      });
    };

    build_p_cplx(d_xoa, d_eoa, na, d_xva, d_eva, nva, mu_a, d_pa);
    if (!is_rks) build_p_cplx(d_xob, d_eob, nb, d_xvb, d_evb, nvb, mu_b, d_pb);

    {
      contract_core_cplx(core_lo, d_pa, d_ma);
      if (!is_rks) contract_core_cplx(core_lo, d_pb, d_mb);
      const i64 r2 = static_cast<i64>(core_lo.r) * core_lo.r;
      thc_accum_tr_ab_cplx_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
          core_lo.r, d_ma, d_ma + r2, d_mb, d_mb + r2, -cp.re_c, -cp.im_c, d_acc_lo);
      LDFT_CUDA(gpuGetLastError());
    }
    if (d_v_hi) {
      contract_core_cplx(core_hi, d_pa, d_ma);
      if (!is_rks) contract_core_cplx(core_hi, d_pb, d_mb);
      const i64 r2 = static_cast<i64>(core_hi.r) * core_hi.r;
      thc_accum_tr_ab_cplx_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
          core_hi.r, d_ma, d_ma + r2, d_mb, d_mb + r2, -cp.re_c, -cp.im_c, d_acc_hi);
      LDFT_CUDA(gpuGetLastError());
    }
  }

  ec_os_lo = sum_device_acc(dev, d_acc_lo, kRedBlocks);
  if (d_v_hi) ec_os_hi = sum_device_acc(dev, d_acc_hi, kRedBlocks);
}

// Build one batch of THC polarizability matrices Pi0_sigma(i*omega_{m0..m0+bm-1}) in subspace n_sub (O(N^3) time, O(N^2) VRAM).
template <class T>
void build_thc_pi0_batch(Device& dev, int n_sub, int nmu, const T* d_theta_sub, const T* d_xo, const T* d_xv,
                         const double* d_eo, const double* d_ev, int nocc, int nvirt, double mu_f, double spin_fac,
                         const ThcCosGrid& st, int m0, int bm, double* d_pi0_batch, int ozaki_slices) {
  const i64 nsub2 = static_cast<i64>(n_sub) * n_sub;
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  dev.zero(d_pi0_batch, static_cast<std::size_t>(bm) * static_cast<std::size_t>(nsub2) * sizeof(double));
  if (nocc <= 0 || nvirt <= 0 || bm <= 0) return;

  ArenaScope sc(dev.arena());
  const int ntau = st.ntau;
  const int max_col = std::max(nocc, nvirt);
  T* d_tmp_mo = dev.arena().alloc<T>(static_cast<i64>(max_col) * nmu);
  T* d_go = dev.arena().alloc<T>(nmu2);
  T* d_gv = dev.arena().alloc<T>(nmu2);
  T* d_tmp_am = dev.arena().alloc<T>(static_cast<i64>(n_sub) * nmu);
  T* d_mk_t = std::is_same_v<T, float> ? dev.arena().alloc<T>(nsub2) : nullptr;
  double* d_mk64 = dev.arena().alloc<double>(nsub2);
  double* d_gam = dev.arena().alloc<double>(static_cast<i64>(bm) * ntau);
  dev.upload(d_gam, st.gamma_cos.data() + static_cast<std::size_t>(m0) * ntau,
             static_cast<std::size_t>(bm) * ntau * sizeof(double));

  const T sf = static_cast<T>(spin_fac);
  for (int k = 0; k < ntau; ++k) {
    const double tau_k = st.tau[k];
    build_thc_green_real<T>(dev, d_xo, d_eo, nocc, nmu, mu_f, +tau_k, d_tmp_mo, d_go, ozaki_slices);
    build_thc_green_real<T>(dev, d_xv, d_ev, nvirt, nmu, mu_f, -tau_k, d_tmp_mo, d_gv, ozaki_slices);
    // Overwrite d_go in-place with P_k = sf * G_occ * G_virt (eliminates third nmu x nmu buffer).
    parallel_for(dev, nmu2, [=] __device__(i64 q) { d_go[q] = sf * d_go[q] * d_gv[q]; });
    gemm_t<T>(dev, 'N', 'N', n_sub, nmu, nmu, static_cast<T>(1), d_theta_sub, n_sub, d_go, nmu, static_cast<T>(0),
              d_tmp_am, n_sub, ozaki_slices);
    if constexpr (std::is_same_v<T, float>) {
      // Native FP32 SIMT SGEMM (24-bit mantissa; avoids SplitBf16 noise with ill-conditioned S^-1 Theta_j).
      gemm_batched(dev, 'N', 'T', n_sub, n_sub, nmu, 1.0f, d_tmp_am, n_sub, 0, d_theta_sub, n_sub, 0, 0.0f, d_mk_t,
                   n_sub, 0, 1);
      parallel_for(dev, nsub2, [=] __device__(i64 q) { d_mk64[q] = static_cast<double>(d_mk_t[q]); });
    } else {
      dgemm_dispatch(dev, 'N', 'T', n_sub, n_sub, nmu, 1.0, d_tmp_am, n_sub, d_theta_sub, n_sub, 0.0, d_mk64, n_sub,
                     ozaki_slices);
    }
    parallel_for(dev, static_cast<i64>(bm) * nsub2, [=] __device__(i64 gid) {
      const i64 b = gid / nsub2;
      const i64 q = gid - b * nsub2;
      d_pi0_batch[gid] += d_gam[b * ntau + k] * d_mk64[q];
    });
  }
}

// Single-pass THC polarizability builder for multi-batch Dyson (nbatches > 1):
// computes each imaginary-time slice M_k = Theta P_k Theta^T ONCE on GPU, downloads M_k to host,
// and accumulates all nomega frequencies in parallel on CPU via OpenMP before releasing all nmu x nmu GPU buffers.
template <class T>
void build_thc_pi0_all_host(Device& dev, int n_sub, int nmu, const T* d_theta_sub, const T* d_xo, const T* d_xv,
                            const double* d_eo, const double* d_ev, int nocc, int nvirt, double mu_f, double spin_fac,
                            const ThcCosGrid& st, int nomega, double* h_pi0_all, int ozaki_slices) {
  const i64 nsub2 = static_cast<i64>(n_sub) * n_sub;
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  std::memset(h_pi0_all, 0, static_cast<std::size_t>(nomega) * static_cast<std::size_t>(nsub2) * sizeof(double));
  if (nocc <= 0 || nvirt <= 0 || nomega <= 0) return;

  ArenaScope sc(dev.arena());
  const int ntau = st.ntau;
  const int max_col = std::max(nocc, nvirt);
  T* d_tmp_mo = dev.arena().alloc<T>(static_cast<i64>(max_col) * nmu);
  T* d_go = dev.arena().alloc<T>(nmu2);
  T* d_gv = dev.arena().alloc<T>(nmu2);
  T* d_tmp_am = dev.arena().alloc<T>(static_cast<i64>(n_sub) * nmu);
  T* d_mk_t = std::is_same_v<T, float> ? dev.arena().alloc<T>(nsub2) : nullptr;
  double* d_mk64 = dev.arena().alloc<double>(nsub2);
  std::vector<double> h_mk(static_cast<std::size_t>(nsub2));

  const T sf = static_cast<T>(spin_fac);
  for (int k = 0; k < ntau; ++k) {
    const double tau_k = st.tau[k];
    build_thc_green_real<T>(dev, d_xo, d_eo, nocc, nmu, mu_f, +tau_k, d_tmp_mo, d_go, ozaki_slices);
    build_thc_green_real<T>(dev, d_xv, d_ev, nvirt, nmu, mu_f, -tau_k, d_tmp_mo, d_gv, ozaki_slices);
    parallel_for(dev, nmu2, [=] __device__(i64 q) { d_go[q] = sf * d_go[q] * d_gv[q]; });
    gemm_t<T>(dev, 'N', 'N', n_sub, nmu, nmu, static_cast<T>(1), d_theta_sub, n_sub, d_go, nmu, static_cast<T>(0),
              d_tmp_am, n_sub, ozaki_slices);
    if constexpr (std::is_same_v<T, float>) {
      gemm_batched(dev, 'N', 'T', n_sub, n_sub, nmu, 1.0f, d_tmp_am, n_sub, 0, d_theta_sub, n_sub, 0, 0.0f, d_mk_t,
                   n_sub, 0, 1);
      parallel_for(dev, nsub2, [=] __device__(i64 q) { d_mk64[q] = static_cast<double>(d_mk_t[q]); });
    } else {
      dgemm_dispatch(dev, 'N', 'T', n_sub, n_sub, nmu, 1.0, d_tmp_am, n_sub, d_theta_sub, n_sub, 0.0, d_mk64, n_sub,
                     ozaki_slices);
    }
    dev.download(h_mk.data(), d_mk64, static_cast<std::size_t>(nsub2) * sizeof(double));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (nomega > 1 && nsub2 >= 16384)
#endif
    for (int m = 0; m < nomega; ++m) {
      const double g = st.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
      if (g == 0.0) continue;
      double* dst = h_pi0_all + static_cast<std::size_t>(m) * nsub2;
      const double* src = h_mk.data();
      for (i64 q = 0; q < nsub2; ++q) dst[q] += g * src[q];
    }
  }
}

void resolve_thc_theta(const GtoDf& df_j, const GtoThc& thc_j, const double*& d_theta64, const float*& d_theta32) {
  LDFT_REQUIRE(thc_j.nao() == df_j.nao(), "thc_v7_corr: thc_j nao (" << thc_j.nao() << ") != df_j nao (" << df_j.nao()
                                                                     << ")");
  if (thc_j.naux_lr() == df_j.naux()) {
    d_theta64 = thc_j.d_theta_lr();
    d_theta32 = thc_j.d_theta_lr_f32();
  } else if (thc_j.naux_full() == df_j.naux() && thc_j.d_theta_full() != nullptr) {
    d_theta64 = thc_j.d_theta_full();
    d_theta32 = thc_j.d_theta_full_f32();
  } else {
    LDFT_FAIL("thc_v7_corr: thc_j naux (" << thc_j.naux_lr() << "/" << thc_j.naux_full() << ") != df_j naux ("
                                          << df_j.naux() << ")");
  }
}

void build_v7_dyson_kernel_rks_impl(const GtoDf& df_j, const double* d_co_full, int nocc_full, const double* points,
                                    int npoints, double omega_lo, int fxc_mode, double pgg_rho_cut, int ozaki_slices,
                                    const double* d_v_lo, double* d_k_aux, PggStats* pgg_stats) {
  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int ne = df_j.naux();
  const i64 ne2 = static_cast<i64>(ne) * ne;

  if (fxc_mode == kDysonDrpa || nocc_full <= 0) {
    parallel_for(dev, ne2, [=] __device__(i64 idx) { d_k_aux[idx] = d_v_lo[idx]; });
    return;
  }
  const bool pure_pgg = (fxc_mode == kDysonIsoPgg || fxc_mode == kDysonFullPgg);
  if (pure_pgg && nocc_full == 1) {
    // Exact 2-electron singlet identity: W(r,r') == 1, w_iso == 1 everywhere => F_x^PGG = -1/2 V_LR => K = 1/2 V_LR.
    parallel_for(dev, ne2, [=] __device__(i64 idx) { d_k_aux[idx] = 0.5 * d_v_lo[idx]; });
    return;
  }

  ArenaScope sc_grid(dev.arena());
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

  const bool need_loc = (fxc_mode == kDysonIsoPggUeg || fxc_mode == kDysonIsoPggUegCs1);
  const bool need_sig = (fxc_mode == kDysonIsoPggUegCs1);
  const bool stage_phi_host = (ozaki_slices == -1);
  std::vector<float> h_phi_f;
  double* d_phi_o = nullptr;
  if (stage_phi_host) {
    h_phi_f.resize(static_cast<std::size_t>(npoints) * nocc_full);
  } else {
    d_phi_o = dev.arena().alloc<double>(static_cast<i64>(npoints) * nocc_full);
  }
  double* d_rho_s = dev.arena().alloc<double>(npoints);
  double* d_w_iso = dev.arena().alloc<double>(npoints);
  double* d_sig_s = need_sig ? dev.arena().alloc<double>(npoints) : nullptr;
  double* d_diag_loc = need_loc ? dev.arena().alloc<double>(npoints) : nullptr;
  build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts, npoints, d_co_full, nocc_full, d_phi_o,
                  d_rho_s, d_w_iso, d_sig_s, ozaki_slices, h_phi_f.empty() ? nullptr : h_phi_f.data());

  if (fxc_mode == kDysonFullPgg) {
    parallel_for(dev, npoints, [=] __device__(i64 g) { d_w_iso[g] = 1.0; });
  }
  if (need_loc) {
    const bool damp_cs1 = (fxc_mode == kDysonIsoPggUegCs1);
    parallel_for(dev, npoints, [=] __device__(i64 g) {
      const double w = d_w_iso[g];
      const double rt = 2.0 * d_rho_s[g];
      double fval = fxc_lr_ueg_eval(rt, omega_lo);
      if (damp_cs1 && rt > 1e-14) {
        constexpr double kKfC = 3.0936677262801359310;
        const double kf = kKfC * cbrt(rt);
        const double s2 = (4.0 * d_sig_s[g]) / fmax(4.0 * kf * kf * rt * rt, 1e-300);
        const double inv = 1.0 / (1.0 + s2);
        fval *= inv * inv;
      }
      d_diag_loc[g] = (1.0 - w * w) * fval;
    });
  }

  // Strictly size-intensive criterion (never depends on npoints!) so monomer/dimer use identical discretizations.
  const bool algebraic_sub = (nocc_full == 1);
  if (!algebraic_sub && pgg_rho_cut > 0.0) {
    const double rc2 = pgg_rho_cut * pgg_rho_cut;
    parallel_for(dev, npoints, [=] __device__(i64 g) {
      const double r = d_rho_s[g];
      const double r2 = r * r;
      d_w_iso[g] *= (r2 > 0.0) ? (r2 / (r2 + rc2)) : 0.0;
    });
  }

  double* d_floc_aux = need_loc ? dev.arena().alloc<double>(ne2) : nullptr;
  build_pgg_and_loc_aux(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, df_j.fitting_w(), ne, sorted_pts.data(),
                        d_pts, npoints, d_phi_o, nocc_full, d_rho_s, d_w_iso, d_diag_loc, omega_lo, 0.5, algebraic_sub,
                        d_k_aux, d_floc_aux, ozaki_slices, pgg_stats, h_phi_f.empty() ? nullptr : h_phi_f.data());
  if (d_floc_aux) {
    parallel_for(dev, ne2, [=] __device__(i64 idx) { d_k_aux[idx] += d_floc_aux[idx]; });
  }
  const double v_coef = algebraic_sub ? 0.5 : 1.0;
  parallel_for(dev, ne2, [=] __device__(i64 idx) { d_k_aux[idx] += v_coef * d_v_lo[idx]; });
  symmetrize_inplace(dev, ne, d_k_aux);
}

// Contract pre-accumulated RKS FP32 VarPro Laplace matrices (8 real + 10 complex pairs) against V_lo and V_hi.
void contract_mros_varpro_rks_f32(Device& dev, int ne, const Sigma2LaplaceRule& rule, const float* d_p_r,
                                  const float* d_p_c, const float* d_p_s, const double* d_v_lo, const double* d_v_hi,
                                  double& ec_os_lo, double& ec_os_hi) {
  const i64 nn = static_cast<i64>(ne) * ne;
  const bool has_vhi = (d_v_hi != nullptr);
  ArenaScope sc(dev.arena());
  float* d_vlo_f = dev.arena().alloc<float>(nn);
  parallel_for(dev, nn, [=] __device__(i64 q) { d_vlo_f[q] = static_cast<float>(d_v_lo[q]); });
  float* d_vhi_f = nullptr;
  if (has_vhi) {
    d_vhi_f = dev.arena().alloc<float>(nn);
    parallel_for(dev, nn, [=] __device__(i64 q) { d_vhi_f[q] = static_cast<float>(d_v_hi[q]); });
  }
  double* d_acc_lo = dev.arena().alloc_zero<double>(kRedBlocks);
  double* d_acc_hi = has_vhi ? dev.arena().alloc_zero<double>(kRedBlocks) : nullptr;
  float* d_pav = dev.arena().alloc<float>(nn);
  float* d_sav = dev.arena().alloc<float>(nn);
  auto mul_v = [&](const float* p_in, const float* v_mat, float* pv_out) {
    gemm_batched(dev, 'N', 'N', ne, ne, ne, 1.0f, p_in, ne, 0, v_mat, ne, 0, 0.0f, pv_out, ne, 0, 1);
  };
  for (int k = 0; k < static_cast<int>(rule.real_nodes.size()); ++k) {
    const auto& rn = rule.real_nodes[k];
    const float* pa = d_p_r + static_cast<i64>(k) * nn;
    if (has_vhi) {
      mul_v(pa, d_vhi_f, d_pav);
      accum_tr_ab_real_kernel<float><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(ne, d_pav, d_pav, -rn.w, d_acc_hi);
      LDFT_CUDA(gpuGetLastError());
    }
    mul_v(pa, d_vlo_f, d_pav);
    accum_tr_ab_real_kernel<float><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(ne, d_pav, d_pav, -rn.w, d_acc_lo);
    LDFT_CUDA(gpuGetLastError());
  }
  for (int k = 0; k < static_cast<int>(rule.complex_pairs.size()); ++k) {
    const auto& cp = rule.complex_pairs[k];
    const float* pac = d_p_c + static_cast<i64>(k) * nn;
    const float* pas = d_p_s + static_cast<i64>(k) * nn;
    if (has_vhi) {
      mul_v(pac, d_vhi_f, d_pav);
      mul_v(pas, d_vhi_f, d_sav);
      accum_tr_cossin_kernel<float><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
          ne, d_pav, d_sav, d_pav, d_sav, -cp.re_c, -cp.im_c, d_acc_hi);
      LDFT_CUDA(gpuGetLastError());
    }
    mul_v(pac, d_vlo_f, d_pav);
    mul_v(pas, d_vlo_f, d_sav);
    accum_tr_cossin_kernel<float><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
        ne, d_pav, d_sav, d_pav, d_sav, -cp.re_c, -cp.im_c, d_acc_lo);
    LDFT_CUDA(gpuGetLastError());
  }
  ec_os_lo = sum_device_acc(dev, d_acc_lo, kRedBlocks);
  if (has_vhi) ec_os_hi = sum_device_acc(dev, d_acc_hi, kRedBlocks);
}

}  // namespace

// ============================================================================
// Public Layer-3 API: build_v7_v_aux, build_v7_dyson_kernel_rks, ri_v7_corr[_uks], thc_v7_corr[_uks]
// ============================================================================

void build_v7_v_aux(Device& dev, const GtoDf& df_j, double omega, double* d_v_aux) {
  build_v_aux(dev, df_j, omega, d_v_aux);
}

void build_v7_dyson_kernel_rks(const GtoDf& df_j, const double* d_co_full, int nocc_full, const double* points,
                               int npoints, double omega_lo, int fxc_mode, double pgg_rho_cut, int ozaki_slices,
                               const double* d_v_lo, double* d_k_aux) {
  build_v7_dyson_kernel_rks_impl(df_j, d_co_full, nocc_full, points, npoints, omega_lo, fxc_mode, pgg_rho_cut,
                                 ozaki_slices, d_v_lo, d_k_aux, nullptr);
}

DysonV7Result ri_v7_corr(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eps_o_act, const double* eps_v, const double* points, int npoints,
                         double omega_lo, double omega_hi, double sigma2, const double* omegas, const double* weights,
                         int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut, int mr_mode, double mr_eta) {
  require_mr_screening(mr_eta, mr_mode, omega_lo, omega_hi, sigma2, nomega);
  DysonV7Result res;
  const int nocc_act = nocc_full - ncore;
  if (nocc_act <= 0 || nvirt <= 0 || npoints <= 0 || nomega <= 0) return res;
  LDFT_REQUIRE(ncore >= 0 && ncore <= nocc_full, "gto_dyson_rpa: invalid ncore " << ncore);
  LDFT_REQUIRE(omega_lo > 0.0, "gto_dyson_rpa: omega_lo must be > 0");
  LDFT_REQUIRE(fxc_mode >= kDysonDrpa && fxc_mode <= kDysonIsoPggUegCs1,
               "gto_dyson_rpa: invalid fxc_mode " << fxc_mode);
  LDFT_REQUIRE(mr_mode == kMrLegacy || mr_mode == kMrRingDiff || mr_mode == kMrLogRpa,
               "gto_dyson_rpa: invalid mr_mode " << mr_mode);
  const bool do_mros_log_rpa = (mr_mode == kMrLogRpa && omega_hi > omega_lo);
  if (mr_mode == kMrLogRpa) {
    LDFT_REQUIRE(sigma2 > 0.0, "gto_dyson_rpa: mr_mode=kMrLogRpa requires mr_beta (sigma2) > 0");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int nao = df_j.nao();
  const int ne = df_j.naux();
  const i64 ne2 = static_cast<i64>(ne) * ne;
  const i64 nov = static_cast<i64>(nocc_act) * nvirt;
  const bool use_f32 = (ozaki_slices == -1);
  const bool do_mros_ring_diff = (mr_mode == kMrRingDiff && omega_hi > omega_lo);
  const bool do_mros_diff = (!do_mros_ring_diff && !do_mros_log_rpa && omega_hi > omega_lo && sigma2 > 0.0);
  const bool do_mros_ring = (!do_mros_ring_diff && !do_mros_log_rpa && omega_hi > omega_lo && sigma2 < 0.0);
  const double alpha_ring = do_mros_ring ? -sigma2 : 0.0;
  const double mr_beta = do_mros_log_rpa ? sigma2 : 0.0;
  const bool is_drpa = (fxc_mode == kDysonDrpa);

  const std::size_t hw_outer = dev.base_arena().high_water();
  res.arena_hw_start = dev.base_arena().used();

  // Park small persistent post-SCF inputs/matrices (orbitals, V_lo, V_hi, K_aux) in fit_j's idle
  // SCF headroom inside base_arena() whenever they fit, so PostScfArenaGuard's temporary Arena
  // stays as small as possible (keeps NVML peak VRAM <= 8.8 / 12.3 / 16.5 GiB on C48 / C60 / C72).
  const std::size_t elem_b_est = use_f32 ? sizeof(float) : sizeof(double);
  const std::size_t ne2_f_b = static_cast<std::size_t>(ne2) * sizeof(float);
  const std::size_t ne2_d_b = static_cast<std::size_t>(ne2) * sizeof(double);
  const bool has_vhi_mat = (do_mros_diff || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa);
  const std::size_t base_persist_need =
      (static_cast<std::size_t>(nao) * (nocc_full + nvirt) + static_cast<std::size_t>(nocc_act + nvirt)) *
          sizeof(double) +
      (has_vhi_mat ? 3ULL : 2ULL) * ne2_d_b;
  ArenaScope base_persist_sc(dev.base_arena());
  const bool park_in_base =
      (dev.base_arena().capacity() - dev.base_arena().used() >= base_persist_need + (64ULL << 20));
  double* d_co_full = nullptr;
  double* d_cv = nullptr;
  double* d_eo = nullptr;
  double* d_ev = nullptr;
  double* d_v_lo = nullptr;
  double* d_v_hi = nullptr;
  double* d_k_aux = nullptr;
  if (park_in_base) {
    Arena& persist_ar = dev.base_arena();
    d_co_full = persist_ar.alloc<double>(static_cast<i64>(nao) * nocc_full);
    d_cv = persist_ar.alloc<double>(static_cast<i64>(nao) * nvirt);
    d_eo = persist_ar.alloc<double>(nocc_act);
    d_ev = persist_ar.alloc<double>(nvirt);
    d_v_lo = persist_ar.alloc<double>(ne2);
    if (has_vhi_mat) d_v_hi = persist_ar.alloc<double>(ne2);
    d_k_aux = persist_ar.alloc<double>(ne2);
  }

  // Compute tight desired post-SCF workspace so PostScfArenaGuard allocates ONLY what is needed
  // out of reclaimed fit_x VRAM (single-pass fused ri_tiled on C36/C48/C60, 2-pass cap on C72+).
  const std::size_t persist_extra = park_in_base ? 0ULL : (base_persist_need + (64ULL << 20));
  const std::size_t phi_pgg_b =
      static_cast<std::size_t>(static_cast<double>(npoints) * 0.55) * static_cast<std::size_t>(nocc_full) * elem_b_est;
  const std::size_t pgg_want =
      is_drpa ? (2ULL * ne2_d_b + persist_extra + (256ULL << 20))
              : (static_cast<std::size_t>(static_cast<double>(npoints) * 0.45 * 0.46) *
                     static_cast<std::size_t>(512 + ne) * elem_b_est +
                 phi_pgg_b + 2ULL * ne2_d_b + persist_extra + (448ULL << 20));
  const std::size_t fused_want =
      use_f32 ? (static_cast<std::size_t>(nomega + (do_mros_diff ? 28 : 0)) * ne2_f_b + persist_extra + (448ULL << 20))
              : (static_cast<std::size_t>(std::min(nomega, 4)) * 6ULL * ne2_d_b + persist_extra + (512ULL << 20));
  const std::size_t twopass_want =
      use_f32 ? (static_cast<std::size_t>(std::max(nomega, do_mros_diff ? 28 : nomega)) * ne2_f_b + persist_extra +
                 (448ULL << 20))
              : fused_want;
  const std::size_t dyson_want =
      use_f32 ? (static_cast<std::size_t>(std::min(nomega, 8)) * 3ULL * ne2_f_b + persist_extra + (384ULL << 20))
              : fused_want;
  std::size_t want_corr = std::max({pgg_want, fused_want, dyson_want});
  if (ri_tiled_env_override() == 0) {
    const std::size_t b_est = static_cast<std::size_t>(ne) * static_cast<std::size_t>(nov) * elem_b_est;
    want_corr = std::max(want_corr, b_est + dyson_want);
  } else if (use_f32) {
    std::size_t free_g = 0, total_g = 0;
    if (gpuMemGetInfo(&free_g, &total_g) == gpuSuccess && total_g > 0) {
      // Keep total NVML VRAM <= ~80% of board (<=16.0 GiB on 20 GiB Ada for C72): step from 1-pass to 2-pass if needed.
      const std::size_t soft_lim = (total_g * 79) / 100;
      const std::size_t base_plus_ctx = dev.base_arena().capacity() + (576ULL << 20);
      if (base_plus_ctx + want_corr > soft_lim) {
        want_corr = std::max({pgg_want, twopass_want, dyson_want});
      }
    }
  }
  PostScfArenaGuard post_guard(df_j, want_corr);
  ArenaScope sc(dev.arena());

  // 1. Upload orbitals & build exact analytical 2-center V_lo / V_hi and Dyson kernel K_aux.
  dev.arena().reset_high_water();
  const auto t0_grid = Clock::now();
  if (!park_in_base) {
    d_co_full = dev.arena().alloc<double>(static_cast<i64>(nao) * nocc_full);
    d_cv = dev.arena().alloc<double>(static_cast<i64>(nao) * nvirt);
    d_eo = dev.arena().alloc<double>(nocc_act);
    d_ev = dev.arena().alloc<double>(nvirt);
    d_v_lo = dev.arena().alloc<double>(ne2);
    if (has_vhi_mat) d_v_hi = dev.arena().alloc<double>(ne2);
    d_k_aux = dev.arena().alloc<double>(ne2);
  }
  dev.upload(d_co_full, co_full, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  dev.upload(d_cv, cv, static_cast<std::size_t>(nao) * nvirt * sizeof(double));
  dev.upload(d_eo, eps_o_act, static_cast<std::size_t>(nocc_act) * sizeof(double));
  dev.upload(d_ev, eps_v, static_cast<std::size_t>(nvirt) * sizeof(double));

  build_v_aux(dev, df_j, omega_lo, d_v_lo, ozaki_slices);
  if (has_vhi_mat) {
    build_v_aux(dev, df_j, omega_hi, d_v_hi, ozaki_slices);
  }

  PggStats pgg_st;
  build_v7_dyson_kernel_rks_impl(df_j, d_co_full, nocc_full, points, npoints, omega_lo, fxc_mode, pgg_rho_cut,
                                 ozaki_slices, d_v_lo, d_k_aux, &pgg_st);
  dev.sync();
  res.t_grid = elapsed_s(t0_grid);
  res.pgg_method = pgg_st.method;
  res.pgg_n_act = pgg_st.n_act;
  res.pgg_r_used = pgg_st.r_used;
  res.pgg_r_cap = pgg_st.r_cap;
  res.t_pgg_eval = pgg_st.t_eval;
  res.t_pgg_setup = std::max(0.0, res.t_grid - res.t_pgg_eval);
  res.arena_hw_grid = post_guard.total_hw();

  // Decide between in-core RI (full B_{P,ia}) and tiled/panelled RI middle tier.
  const std::size_t elem_b = use_f32 ? sizeof(float) : sizeof(double);
  const std::size_t b_bytes = static_cast<std::size_t>(ne) * static_cast<std::size_t>(nov) * elem_b;
  const std::size_t free_after_grid = dev.arena().capacity() - dev.arena().used();
  const bool fast_f32_dyson = (use_f32 && !do_mros_ring && !do_mros_ring_diff);
  const std::size_t per_w_est =
      fast_f32_dyson
          ? (static_cast<std::size_t>(ne2) * 3ULL * sizeof(float))
          : ((is_drpa && !do_mros_ring && !do_mros_ring_diff && !do_mros_log_rpa)
                 ? (static_cast<std::size_t>(ne2) * (use_f32 ? 3 : 4) * sizeof(double))
                 : (use_f32 ? (static_cast<std::size_t>(ne2) * 10 * sizeof(float))
                            : (static_cast<std::size_t>(ne2) * 6 * sizeof(double))));
  const int b_target = std::min(nomega, fast_f32_dyson ? nomega : 4);
  const std::size_t dyson_min =
      kNovScratchCapBytes + static_cast<std::size_t>(ne2) * 2 * sizeof(double) + (16ULL << 20) +
      static_cast<std::size_t>(b_target) * per_w_est;
  const int tiled_env = ri_tiled_env_override();
  const bool use_tiled =
      (tiled_env == 1) ||
      (tiled_env != 0 && b_bytes > 0 &&
       ((b_bytes + dyson_min > (free_after_grid * 85) / 100) || (b_bytes > (free_after_grid * 45) / 100) ||
        (fast_f32_dyson && b_bytes > (1024ULL << 20))));
  res.tiled_ri = use_tiled ? 1 : 0;

  // 2. Build B^J_{P, ia} ONCE: on device (in-core RI) or in host RAM via single-unpack slab streaming
  //    (tiled FP32 RI for large systems, eliminating 14-24x redundant B_j unpacks & skinny-N GEMMs!).
  const double* d_co_act = d_co_full + static_cast<i64>(ncore) * nao;
  double* d_b64 = nullptr;
  float* d_b32 = nullptr;
  std::unique_ptr<float[]> h_bia_f;
  dev.arena().reset_high_water();
  if (!use_tiled) {
    const auto t0_bia = Clock::now();
    d_b64 = use_f32 ? nullptr : dev.arena().alloc<double>(static_cast<i64>(ne) * nov);
    d_b32 = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(ne) * nov) : nullptr;
    if (use_f32) {
      df_j.mo_ov_tensor_f32(d_co_act, nocc_act, d_cv, nvirt, d_b32);
    } else {
      df_j.mo_ov_tensor(d_co_act, nocc_act, d_cv, nvirt, d_b64);
    }
    dev.sync();
    res.t_bia = elapsed_s(t0_bia);
  } else if (use_f32 && b_bytes >= (64ULL << 20) &&
             b_bytes * 2ULL + (1ULL << 30) <= host_mem_avail_bytes()) {
    h_bia_f.reset(new (std::nothrow) float[static_cast<std::size_t>(ne) * static_cast<std::size_t>(nov)]);
    if (h_bia_f) {
      const auto t0_bia = Clock::now();
      df_j.mo_ov_tensor_f32_to_host(d_co_act, nocc_act, d_cv, nvirt, h_bia_f.get());
      dev.sync();
      res.t_bia = elapsed_s(t0_bia);
    }
  }
  res.arena_hw_bia = post_guard.total_hw();

  // 3. Dyson LR-RPA + F_xc frequency loop (and fused single-pass MR-OS in direct-FP32 ri_tiled!).
  dev.arena().reset_high_water();
  const auto t0_dys = Clock::now();
  double t_ring_acc = 0.0;
  double ec_rd_hi = 0.0, ec_rd_ss_lo = 0.0;
  bool mros_done = false;
  DysonSubTimers dys_t;
  {
    ArenaScope sc_dys(dev.arena());
    const auto t0_vf = Clock::now();
    VloFactor vfac;
    vfac.build(dev, ne, d_v_lo, is_drpa, use_f32, /*need_f64=*/!fast_f32_dyson);
    KSubspace ksub;
    if (!is_drpa && fast_f32_dyson) {
      ksub.build(dev, ne, d_k_aux, true);
    }
    dev.sync();
    res.t_vfac += elapsed_s(t0_vf);

    VloFactor vfac_mr;
    if (do_mros_ring) {
      const auto t_mr0 = Clock::now();
      parallel_for(dev, ne2, [=] __device__(i64 q) { d_v_hi[q] = alpha_ring * (d_v_hi[q] - d_v_lo[q]); });
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    } else if (do_mros_ring_diff || do_mros_log_rpa) {
      const auto t_mr0 = Clock::now();
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32, /*need_f64=*/!fast_f32_dyson);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    }

    const bool allow_chol = (nov >= ne);
    const bool comp_drpa = want_drpa_diag(ne, do_mros_ring_diff);
    double x_min_seen = 1e30;

    if (fast_f32_dyson) {
      const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
      const std::size_t one_occ_bytes = static_cast<std::size_t>(ne) * static_cast<std::size_t>(nvirt) * sizeof(float);
      const std::size_t pi_all_bytes = static_cast<std::size_t>(nomega) * ne2_f_b;
      const Sigma2LaplaceRule mr_rule = do_mros_diff ? sigma2_p1_nodes(sigma2) : Sigma2LaplaceRule{};
      const int n_real_mr = static_cast<int>(mr_rule.real_nodes.size());
      const int n_cplx_mr = static_cast<int>(mr_rule.complex_pairs.size());
      const std::size_t mr_mats_bytes = static_cast<std::size_t>(n_real_mr + 2 * n_cplx_mr) * ne2_f_b;
      const std::size_t panel_min_bytes = one_occ_bytes + (128ULL << 20);
      const bool can_fuse_mros =
          (use_tiled && do_mros_diff && (pi_all_bytes + mr_mats_bytes + panel_min_bytes <= (free_b * 96) / 100));

      if (can_fuse_mros) {
        res.nbatches = 1;
        res.bmax = nomega;
        float* d_pi0_f = dev.arena().alloc<float>(static_cast<i64>(nomega) * ne2);
        double t_mros_fused = 0.0;
        {
          ArenaScope sc_mr(dev.arena());
          float* d_p_r = dev.arena().alloc<float>(static_cast<i64>(n_real_mr) * ne2);
          float* d_p_c = dev.arena().alloc<float>(static_cast<i64>(n_cplx_mr) * ne2);
          float* d_p_s = dev.arena().alloc<float>(static_cast<i64>(n_cplx_mr) * ne2);
          {
            ArenaScope sc_panel(dev.arena());
            const std::size_t free_p = dev.arena().capacity() - dev.arena().used();
            const std::size_t headroom = std::min<std::size_t>(free_p / 2, 224ULL << 20);
            const std::size_t cap = (df_j.b_device_cols() < ne) ? (768ULL << 20) : (320ULL << 20);
            const std::size_t budget = (free_p > headroom) ? std::min(cap, (free_p - headroom) / 2) : one_occ_bytes;
            const int io_blk = std::clamp<int>(static_cast<int>(budget / std::max<std::size_t>(one_occ_bytes, 1ULL)), 1,
                                               nocc_act);
            float* d_bp32 = dev.arena().alloc<float>(static_cast<i64>(ne) * io_blk * nvirt);
            res.ri_passes += 1;
            res.ri_panels = std::max(res.ri_panels, (nocc_act + io_blk - 1) / io_blk);
            for (int i0 = 0; i0 < nocc_act; i0 += io_blk) {
              const int ni = std::min(io_blk, nocc_act - i0);
              const auto t_p0 = Clock::now();
              if (h_bia_f) {
                dev.upload(d_bp32, h_bia_f.get() + static_cast<i64>(i0) * ne * nvirt,
                           static_cast<std::size_t>(ne) * ni * nvirt * sizeof(float));
              } else {
                df_j.mo_ov_tensor_f32(d_co_act + static_cast<i64>(i0) * nao, ni, d_cv, nvirt, d_bp32);
              }
              const bool acc = (i0 > 0);
              for (int b = 0; b < nomega; ++b) {
                form_pi0_omega_f32(dev, d_bp32, d_eo + i0, d_ev, ne, ni, nvirt, omegas[b], 2.0, d_pi0_f + b * ne2, acc,
                                   /*mirror_upper=*/false);
              }
              dev.sync();
              res.t_pi0 += elapsed_s(t_p0);

              const auto t_m0 = Clock::now();
              for (int k = 0; k < n_real_mr; ++k) {
                form_laplace_real_t<float>(dev, d_bp32, d_eo + i0, d_ev, ne, ni, nvirt, mr_rule.real_nodes[k].t,
                                           d_p_r + static_cast<i64>(k) * ne2, ozaki_slices, acc,
                                           /*mirror_upper=*/false);
              }
              for (int k = 0; k < n_cplx_mr; ++k) {
                const auto& cp = mr_rule.complex_pairs[k];
                form_laplace_cossin_t<float>(dev, d_bp32, d_eo + i0, d_ev, ne, ni, nvirt, cp.re_z, cp.im_z,
                                             d_p_c + static_cast<i64>(k) * ne2, d_p_s + static_cast<i64>(k) * ne2,
                                             ozaki_slices, acc, /*mirror_upper=*/false);
              }
              dev.sync();
              t_mros_fused += elapsed_s(t_m0);
            }
          }
          const auto t_mir0 = Clock::now();
          mirror_lower_to_upper_batch_f32(dev, ne, nomega, d_pi0_f);
          dev.sync();
          res.t_pi0 += elapsed_s(t_mir0);

          const auto t_mc0 = Clock::now();
          mirror_lower_to_upper_batch_f32(dev, ne, n_real_mr, d_p_r);
          mirror_lower_to_upper_batch_f32(dev, ne, n_cplx_mr, d_p_c);
          mirror_lower_to_upper_batch_f32(dev, ne, n_cplx_mr, d_p_s);
          contract_mros_varpro_rks_f32(dev, ne, mr_rule, d_p_r, d_p_c, d_p_s, d_v_lo, d_v_hi, res.ec_os_lo,
                                       res.ec_os_hi);
          res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
          dev.sync();
          t_mros_fused += elapsed_s(t_mc0);
          res.arena_hw_mros = post_guard.total_hw();
        }
        t_ring_acc += t_mros_fused;
        res.t_mros = t_mros_fused;
        mros_done = true;

        eval_dyson_batch_rks_f32(dev, ne, nomega, d_pi0_f, vfac, d_k_aux, ksub.active ? &ksub : nullptr, weights,
                                 is_drpa, allow_chol, comp_drpa, res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
      } else {
        const std::size_t log_rpa_min =
            do_mros_log_rpa
                ? (2ULL * ne2_f_b + (ozaki_enabled(dev) && ne <= 6144 ? 1ULL : 3ULL) * ne2_d_b + (16ULL << 20))
                : 0ULL;
        const std::size_t non_batch =
            std::max<std::size_t>({kNovScratchCapBytes, use_tiled ? (one_occ_bytes + (128ULL << 20)) : 0ULL, log_rpa_min}) +
            (64ULL << 20);
        const std::size_t per_w_f32 =
            ksub.active ? (ne2_f_b + 2ULL * static_cast<std::size_t>(ksub.r_k) * ksub.r_k * sizeof(float))
                        : (2ULL * ne2_f_b);
        const std::size_t usable = (free_b > non_batch) ? (free_b - non_batch) : (free_b / 2);
        const int bmax_raw =
            std::max(1, std::min(nomega, static_cast<int>(usable / std::max<std::size_t>(per_w_f32, 1ULL))));
        const int nbatches = (nomega + bmax_raw - 1) / bmax_raw;
        const int bmax = (nomega + nbatches - 1) / nbatches;
        res.nbatches = nbatches;
        res.bmax = bmax;

        float* d_pi0_f = dev.arena().alloc<float>(static_cast<i64>(bmax) * ne2);
        for (int m0 = 0; m0 < nomega; m0 += bmax) {
          const int bm = std::min(bmax, nomega - m0);
          const auto t0_p = Clock::now();
          if (!use_tiled) {
            for (int b = 0; b < bm; ++b) {
              form_pi0_omega_f32(dev, d_b32, d_eo, d_ev, ne, nocc_act, nvirt, omegas[m0 + b], 2.0, d_pi0_f + b * ne2,
                                 false, true);
            }
          } else {
            ArenaScope sc_panel(dev.arena());
            const std::size_t free_p = dev.arena().capacity() - dev.arena().used();
            const std::size_t headroom = std::min<std::size_t>(free_p / 2, 256ULL << 20);
            const std::size_t cap = (df_j.b_device_cols() < ne) ? (768ULL << 20) : (384ULL << 20);
            const std::size_t budget = (free_p > headroom) ? std::min(cap, (free_p - headroom) / 2) : one_occ_bytes;
            const int io_blk = std::clamp<int>(static_cast<int>(budget / std::max<std::size_t>(one_occ_bytes, 1ULL)), 1,
                                               nocc_act);
            float* d_bp32 = dev.arena().alloc<float>(static_cast<i64>(ne) * io_blk * nvirt);
            res.ri_passes += 1;
            res.ri_panels = std::max(res.ri_panels, (nocc_act + io_blk - 1) / io_blk);
            for (int i0 = 0; i0 < nocc_act; i0 += io_blk) {
              const int ni = std::min(io_blk, nocc_act - i0);
              if (h_bia_f) {
                dev.upload(d_bp32, h_bia_f.get() + static_cast<i64>(i0) * ne * nvirt,
                           static_cast<std::size_t>(ne) * ni * nvirt * sizeof(float));
              } else {
                df_j.mo_ov_tensor_f32(d_co_act + static_cast<i64>(i0) * nao, ni, d_cv, nvirt, d_bp32);
              }
              const bool acc = (i0 > 0);
              for (int b = 0; b < bm; ++b) {
                form_pi0_omega_f32(dev, d_bp32, d_eo + i0, d_ev, ne, ni, nvirt, omegas[m0 + b], 2.0, d_pi0_f + b * ne2,
                                   acc, false);
              }
            }
            mirror_lower_to_upper_batch_f32(dev, ne, bm, d_pi0_f);
          }
          dev.sync();
          res.t_pi0 += elapsed_s(t0_p);

          if (do_mros_log_rpa) {
            const auto t_mr0 = Clock::now();
            eval_mros_log_rpa_batch_rks_f32(dev, ne, bm, d_pi0_f, vfac_mr, vfac, mr_beta, mr_eta, weights + m0, res.ec_os_hi,
                                            res.ec_os_lo);
            dev.sync();
            t_ring_acc += elapsed_s(t_mr0);
          }
          eval_dyson_batch_rks_f32(dev, ne, bm, d_pi0_f, vfac, d_k_aux, ksub.active ? &ksub : nullptr, weights + m0,
                                   is_drpa, allow_chol, comp_drpa, res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
        }
      }
    } else {
      const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
      const std::size_t one_occ_bytes = static_cast<std::size_t>(ne) * static_cast<std::size_t>(nvirt) * elem_b;
      const std::size_t non_batch =
          std::max<std::size_t>(kNovScratchCapBytes, use_tiled ? (one_occ_bytes + (128ULL << 20)) : 0ULL) +
          static_cast<std::size_t>(ne2) * 2 * sizeof(double) + (16ULL << 20);
      const std::size_t usable = (free_b > non_batch) ? (free_b - non_batch) : (free_b / 2);
      const std::size_t per_w = per_w_est;
      const int bmax_raw = std::max(1, std::min(nomega, static_cast<int>(usable / std::max<std::size_t>(per_w, 1))));
      const int nbatches = (nomega + bmax_raw - 1) / bmax_raw;
      const int bmax = (nomega + nbatches - 1) / nbatches;
      res.nbatches = nbatches;
      res.bmax = bmax;

      double* d_pi0 = dev.arena().alloc<double>(static_cast<i64>(bmax) * ne2);
      for (int m0 = 0; m0 < nomega; m0 += bmax) {
        const int bm = std::min(bmax, nomega - m0);
        const auto t0_p = Clock::now();
        if (!use_tiled) {
          for (int b = 0; b < bm; ++b) {
            form_pi0_omega(dev, d_b64, d_b32, d_eo, d_ev, ne, nocc_act, nvirt, omegas[m0 + b], 2.0, d_pi0 + b * ne2,
                           ozaki_slices, false);
          }
        } else {
          ArenaScope sc_panel(dev.arena());
          const std::size_t free_p = dev.arena().capacity() - dev.arena().used();
          const std::size_t headroom = std::min<std::size_t>(free_p / 2, 256ULL << 20);
          const std::size_t cap = (df_j.b_device_cols() < ne) ? (768ULL << 20) : (384ULL << 20);
          const std::size_t budget = (free_p > headroom) ? std::min(cap, (free_p - headroom) / 2) : one_occ_bytes;
          const int io_blk = std::clamp<int>(static_cast<int>(budget / std::max<std::size_t>(one_occ_bytes, 1ULL)), 1,
                                             nocc_act);
          double* d_bp64 = use_f32 ? nullptr : dev.arena().alloc<double>(static_cast<i64>(ne) * io_blk * nvirt);
          float* d_bp32 = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(ne) * io_blk * nvirt) : nullptr;
          res.ri_passes += 1;
          res.ri_panels = std::max(res.ri_panels, (nocc_act + io_blk - 1) / io_blk);
          for (int i0 = 0; i0 < nocc_act; i0 += io_blk) {
            const int ni = std::min(io_blk, nocc_act - i0);
            if (use_f32) {
              df_j.mo_ov_tensor_f32(d_co_act + static_cast<i64>(i0) * nao, ni, d_cv, nvirt, d_bp32);
            } else {
              df_j.mo_ov_tensor(d_co_act + static_cast<i64>(i0) * nao, ni, d_cv, nvirt, d_bp64);
            }
            const bool acc = (i0 > 0);
            for (int b = 0; b < bm; ++b) {
              form_pi0_omega(dev, d_bp64, d_bp32, d_eo + i0, d_ev, ne, ni, nvirt, omegas[m0 + b], 2.0, d_pi0 + b * ne2,
                             ozaki_slices, acc);
            }
          }
        }
        dev.sync();
        res.t_pi0 += elapsed_s(t0_p);

        if (do_mros_ring) {
          const auto t_mr0 = Clock::now();
          eval_mros_ring_batch_rks(dev, ne, bm, d_pi0, vfac_mr, weights + m0, use_f32, ozaki_slices, res.ec_os_hi,
                                   res.ec_os_lo);
          dev.sync();
          t_ring_acc += elapsed_s(t_mr0);
        } else if (do_mros_ring_diff) {
          dev.sync();
          const auto t_mr0 = Clock::now();
          eval_mros_ring_diff_batch_rks(dev, ne, bm, d_pi0, vfac_mr, vfac, weights + m0, use_f32, ozaki_slices,
                                        ec_rd_hi, ec_rd_ss_lo);
          dev.sync();
          t_ring_acc += elapsed_s(t_mr0);
        } else if (do_mros_log_rpa) {
          dev.sync();
          const auto t_mr0 = Clock::now();
          eval_mros_log_rpa_batch_rks(dev, ne, bm, d_pi0, vfac_mr, vfac, mr_beta, mr_eta, weights + m0, use_f32, ozaki_slices,
                                      res.ec_os_hi, res.ec_os_lo);
          dev.sync();
          t_ring_acc += elapsed_s(t_mr0);
        }
        eval_dyson_batch_rks(dev, ne, bm, d_pi0, vfac, d_k_aux, weights + m0, is_drpa, allow_chol, use_f32,
                             ozaki_slices, res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
      }
    }
    res.x_min = (x_min_seen < 1e29) ? x_min_seen : 0.0;
  }
  dev.sync();
  res.t_dyson = std::max(0.0, elapsed_s(t0_dys) - t_ring_acc);
  res.t_pi0_factor = dys_t.t_pi0_factor;
  res.t_x_build = dys_t.t_x_build;
  res.t_syevd = dys_t.t_syevd;
  res.t_trace = dys_t.t_trace;
  res.t_drpa = dys_t.t_drpa;
  res.arena_hw_dyson = post_guard.total_hw();
  if (do_mros_ring || do_mros_log_rpa) {
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  } else if (do_mros_ring_diff) {
    res.ec_os_hi = ec_rd_hi;
    res.ec_os_lo = res.ec_drpa - ec_rd_ss_lo;
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  }

  // 4. Fused O(N^4) VarPro Laplace sigma^2-MR,OS-MP2 (skipped if already fused in single-pass tiled RI!).
  if (!mros_done) {
    dev.arena().reset_high_water();
    if (do_mros_diff) {
      const auto t0_mr = Clock::now();
      if (!use_tiled) {
        compute_mros_varpro(dev, ne, true, d_b64, d_b32, d_eo, d_ev, nocc_act, nvirt, d_b64, d_b32, d_eo, d_ev,
                            nocc_act, nvirt, d_v_lo, d_v_hi, sigma2, ozaki_slices, res.ec_os_lo, res.ec_os_hi);
      } else if (use_f32) {
        compute_mros_varpro_tiled<float>(df_j, ne, true, d_co_act, d_cv, d_eo, d_ev, nocc_act, nvirt, d_co_act, d_cv,
                                         d_eo, d_ev, nocc_act, nvirt, d_v_lo, d_v_hi, sigma2, ozaki_slices,
                                         res.ec_os_lo, res.ec_os_hi, res.ri_panels, res.ri_passes, h_bia_f.get(),
                                         h_bia_f.get());
      } else {
        compute_mros_varpro_tiled<double>(df_j, ne, true, d_co_act, d_cv, d_eo, d_ev, nocc_act, nvirt, d_co_act, d_cv,
                                          d_eo, d_ev, nocc_act, nvirt, d_v_lo, d_v_hi, sigma2, ozaki_slices,
                                          res.ec_os_lo, res.ec_os_hi, res.ri_panels, res.ri_passes);
      }
      res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
      dev.sync();
      res.t_mros = elapsed_s(t0_mr);
    }
    res.arena_hw_mros = post_guard.total_hw();
  }
  if (!post_guard.ov) {
    dev.arena().restore_high_water(
        std::max({hw_outer, res.arena_hw_grid, res.arena_hw_bia, res.arena_hw_dyson, res.arena_hw_mros}));
  }
  return res;
}

DysonV7Result ri_v7_corr_uks(const GtoDf& df_j, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             int mr_mode, const double* s_ao, int sosex_mode, double mr_eta) {
  require_mr_screening(mr_eta, mr_mode, omega_lo, omega_hi, sigma2, nomega);
  DysonV7Result res;
  const int na_act = nocca_full - ncore_a;
  const int nb_act = noccb_full - ncore_b;
  if ((na_act <= 0 && nb_act <= 0) || npoints <= 0 || nomega <= 0) return res;
  LDFT_REQUIRE(ncore_a >= 0 && ncore_a <= nocca_full && ncore_b >= 0 && ncore_b <= noccb_full,
               "gto_dyson_rpa_uks: invalid ncore");
  LDFT_REQUIRE(omega_lo > 0.0, "gto_dyson_rpa_uks: omega_lo must be > 0");
  LDFT_REQUIRE(fxc_mode >= kDysonDrpa && fxc_mode <= kDysonIsoPggUegCs1,
               "gto_dyson_rpa_uks: invalid fxc_mode " << fxc_mode);
  LDFT_REQUIRE(mr_mode == kMrLegacy || mr_mode == kMrRingDiff || mr_mode == kMrLogRpa,
               "gto_dyson_rpa_uks: invalid mr_mode " << mr_mode);
  LDFT_REQUIRE(sosex_mode == kSosexNone || sosex_mode == kSosexVhResW2,
               "gto_dyson_rpa_uks: invalid sosex_mode " << sosex_mode);
  if (mr_mode == kMrLogRpa) {
    LDFT_REQUIRE(sigma2 > 0.0, "gto_dyson_rpa_uks: mr_mode=kMrLogRpa requires mr_beta (sigma2) > 0");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int nao = df_j.nao();
  const int ne = df_j.naux();
  const i64 ne2 = static_cast<i64>(ne) * ne;
  const bool use_f32 = (ozaki_slices == -1);
  const bool has_a = (na_act > 0 && nvirta > 0);
  const bool has_b = (nb_act > 0 && nvirtb > 0);
  if (!has_a && !has_b) return res;
  const bool do_mros_ring_diff = (has_a && has_b && mr_mode == kMrRingDiff && omega_hi > omega_lo);
  const bool do_mros_log_rpa = (has_a && has_b && mr_mode == kMrLogRpa && omega_hi > omega_lo);
  const bool do_mros_diff =
      (!do_mros_ring_diff && !do_mros_log_rpa && has_a && has_b && omega_hi > omega_lo && sigma2 > 0.0);
  const bool do_mros_ring =
      (!do_mros_ring_diff && !do_mros_log_rpa && has_a && has_b && omega_hi > omega_lo && sigma2 < 0.0);
  const double alpha_ring = do_mros_ring ? -sigma2 : 0.0;
  const double mr_beta = do_mros_log_rpa ? sigma2 : 0.0;
  const bool do_sosex = (sosex_mode == kSosexVhResW2 && s_ao != nullptr && has_a && has_b);
  const bool is_drpa = (fxc_mode == kDysonDrpa);

  const std::size_t hw_outer = dev.base_arena().high_water();
  res.arena_hw_start = dev.base_arena().used();
  const std::size_t elem_b_est = use_f32 ? sizeof(float) : sizeof(double);
  const std::size_t ne2_d_b = static_cast<std::size_t>(ne2) * sizeof(double);
  const std::size_t phi_pgg_uks_b =
      static_cast<std::size_t>(static_cast<double>(npoints) * 0.55) *
      static_cast<std::size_t>(std::max(nocca_full, noccb_full)) * elem_b_est;
  const std::size_t pgg_want =
      is_drpa ? (6ULL * ne2_d_b + (256ULL << 20))
              : (static_cast<std::size_t>(static_cast<double>(npoints) * 0.45 * 0.62) *
                     static_cast<std::size_t>(512 + ne) * elem_b_est +
                 phi_pgg_uks_b + 8ULL * ne2_d_b + (512ULL << 20));
  const std::size_t dyson_want =
      static_cast<std::size_t>(std::min(nomega, 4)) * 16ULL * ne2_d_b + 8ULL * ne2_d_b + (512ULL << 20);
  PostScfArenaGuard post_guard(df_j, std::max(pgg_want, dyson_want));
  ArenaScope sc(dev.arena());

  // 1. Upload orbitals & build V_lo / V_hi and spin-resolved Dyson kernels (K_aa, K_bb, K_ab).
  dev.arena().reset_high_water();
  const auto t0_grid = Clock::now();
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
  build_v_aux(dev, df_j, omega_lo, d_v_lo, ozaki_slices);
  double* d_v_hi = nullptr;
  if (do_mros_diff || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
    d_v_hi = dev.arena().alloc<double>(ne2);
    build_v_aux(dev, df_j, omega_hi, d_v_hi, ozaki_slices);
  }

  double* d_kaa = has_a ? dev.arena().alloc<double>(ne2) : nullptr;
  double* d_kbb = has_b ? dev.arena().alloc<double>(ne2) : nullptr;
  double* d_kab = (has_a && has_b) ? dev.arena().alloc<double>(ne2) : nullptr;
  PggStats pgg_st;
  build_v7_dyson_kernels_uks(df_j, d_coa, nocca_full, has_a, d_cob, noccb_full, has_b, points, npoints, omega_lo,
                             fxc_mode, pgg_rho_cut, ozaki_slices, d_v_lo, d_kaa, d_kbb, d_kab, &pgg_st);
  dev.sync();
  res.t_grid = elapsed_s(t0_grid);
  res.pgg_method = pgg_st.method;
  res.pgg_n_act = pgg_st.n_act;
  res.pgg_r_used = pgg_st.r_used;
  res.pgg_r_cap = pgg_st.r_cap;
  res.t_pgg_eval = pgg_st.t_eval;
  res.t_pgg_setup = std::max(0.0, res.t_grid - res.t_pgg_eval);
  res.arena_hw_grid = post_guard.total_hw();

  // 1b. Optional TenXC v8 Experiment 1A-i: extract unpaired virtual-hole modes early so tiled/batch budgets account for them.
  const double* coa_act = has_a ? (d_coa + static_cast<i64>(ncore_a) * nao) : nullptr;
  const double* cob_act = has_b ? (d_cob + static_cast<i64>(ncore_b) * nao) : nullptr;
  UnpairedVhSpin vh_a, vh_b;
  if (do_sosex) {
    ArenaScope sc_s(dev.arena());
    double* d_s_ao = dev.arena().alloc<double>(static_cast<i64>(nao) * nao);
    dev.upload(d_s_ao, s_ao, static_cast<std::size_t>(nao) * nao * sizeof(double));
    extract_unpaired_vh_spin(dev, nao, na_act, nvirta, noccb_full, d_s_ao, d_cva, d_cob, vh_a);
    extract_unpaired_vh_spin(dev, nao, nb_act, nvirtb, nocca_full, d_s_ao, d_cvb, d_coa, vh_b);
  }
  const bool has_vh = (vh_a.n_modes > 0 || vh_b.n_modes > 0);
  const std::size_t max_m_vh =
      std::max(static_cast<std::size_t>(vh_a.n_modes) * static_cast<std::size_t>(na_act),
               static_cast<std::size_t>(vh_b.n_modes) * static_cast<std::size_t>(nb_act));
  const std::size_t sosex_non_batch_est =
      has_vh ? (2ULL * static_cast<std::size_t>(ne) * max_m_vh * sizeof(double) + (1024ULL * 1024ULL * sizeof(double)))
             : 0ULL;

  const i64 nova = has_a ? (static_cast<i64>(na_act) * nvirta) : 0;
  const i64 novb = has_b ? (static_cast<i64>(nb_act) * nvirtb) : 0;
  const std::size_t elem_b = use_f32 ? sizeof(float) : sizeof(double);
  const std::size_t b_bytes = static_cast<std::size_t>(ne) * static_cast<std::size_t>(nova + novb) * elem_b;
  const std::size_t free_after_grid = dev.arena().capacity() - dev.arena().used();
  const std::size_t per_w_est =
      (has_a && has_b && !is_drpa)
          ? (static_cast<std::size_t>(ne2) * (use_f32 ? 14 : 16) * sizeof(double))
          : ((has_a && has_b && (do_mros_ring || do_mros_ring_diff || do_mros_log_rpa || do_sosex))
                 ? (static_cast<std::size_t>(ne2) * (use_f32 ? 6 : 8) * sizeof(double))
                 : (use_f32 ? (static_cast<std::size_t>(ne2) * 10 * sizeof(float))
                            : (static_cast<std::size_t>(ne2) * 6 * sizeof(double))));
  const int b_target = std::min(nomega, 4);
  const std::size_t dyson_min =
      kNovScratchCapBytes + static_cast<std::size_t>(ne2) * 4 * sizeof(double) + (16ULL << 20) + sosex_non_batch_est +
      static_cast<std::size_t>(b_target) * (per_w_est + (has_vh ? static_cast<std::size_t>(ne2) * sizeof(double) : 0ULL));
  const int tiled_env = ri_tiled_env_override();
  const bool use_tiled =
      (tiled_env == 1) ||
      (tiled_env != 0 && b_bytes > 0 &&
       ((b_bytes + dyson_min > (free_after_grid * 85) / 100) || (b_bytes > (free_after_grid * 45) / 100)));
  res.tiled_ri = use_tiled ? 1 : 0;

  // 2. Build B^J for active alpha and/or beta channels (in-core RI only).
  double* d_ba64 = nullptr;
  float* d_ba32 = nullptr;
  double* d_bb64 = nullptr;
  float* d_bb32 = nullptr;
  dev.arena().reset_high_water();
  if (!use_tiled) {
    const auto t0_bia = Clock::now();
    d_ba64 = (has_a && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(ne) * nova) : nullptr;
    d_ba32 = (has_a && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(ne) * nova) : nullptr;
    d_bb64 = (has_b && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(ne) * novb) : nullptr;
    d_bb32 = (has_b && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(ne) * novb) : nullptr;
    if (has_a) {
      if (use_f32) df_j.mo_ov_tensor_f32(coa_act, na_act, d_cva, nvirta, d_ba32);
      else df_j.mo_ov_tensor(coa_act, na_act, d_cva, nvirta, d_ba64);
    }
    if (has_b) {
      if (use_f32) df_j.mo_ov_tensor_f32(cob_act, nb_act, d_cvb, nvirtb, d_bb32);
      else df_j.mo_ov_tensor(cob_act, nb_act, d_cvb, nvirtb, d_bb64);
    }
    dev.sync();
    res.t_bia = elapsed_s(t0_bia);
  }
  res.arena_hw_bia = post_guard.total_hw();

  // 2b. Precompute block-transposed K_{res,ji}^{(kl)} for 1A-i unpaired virtual-hole modes.
  if (vh_a.n_modes > 0) precompute_vh_kres_ri(dev, df_j, coa_act, d_cva, d_kaa, vh_a);
  if (vh_b.n_modes > 0) precompute_vh_kres_ri(dev, df_j, cob_act, d_cvb, d_kbb, vh_b);

  // 3. Batched spin-resolved Dyson frequency loop (and fused MR-OS-Ring / ring_diff / Log-RPA / 1A-i SOSEX!).
  dev.arena().reset_high_water();
  const auto t0_dys = Clock::now();
  double t_ring_acc = 0.0;
  double ec_rd_hi = 0.0, ec_rd_ss_lo = 0.0;
  DysonSubTimers dys_t;
  {
    ArenaScope sc_dys(dev.arena());
    const auto t0_vf = Clock::now();
    VloFactor vfac;
    vfac.build(dev, ne, d_v_lo, is_drpa, use_f32);
    dev.sync();
    res.t_vfac += elapsed_s(t0_vf);

    VloFactor vfac_mr;
    if (do_mros_ring) {
      const auto t_mr0 = Clock::now();
      parallel_for(dev, ne2, [=] __device__(i64 q) { d_v_hi[q] = alpha_ring * (d_v_hi[q] - d_v_lo[q]); });
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    } else if (do_mros_ring_diff || do_mros_log_rpa) {
      const auto t_mr0 = Clock::now();
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    }

    const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
    const std::size_t one_occ_max =
        static_cast<std::size_t>(ne) * static_cast<std::size_t>(std::max(has_a ? nvirta : 0, has_b ? nvirtb : 0)) * elem_b;
    const std::size_t sosex_non_batch =
        (has_vh && vfac.r_v > 0)
            ? (2ULL * static_cast<std::size_t>(vfac.r_v) * max_m_vh * sizeof(double) + (1024ULL * 1024ULL * sizeof(double)))
            : 0ULL;
    const std::size_t sosex_per_w =
        (has_vh && vfac.r_v > 0)
            ? (static_cast<std::size_t>(vfac.r_v) * static_cast<std::size_t>(vfac.r_v) * sizeof(double) +
               (use_tiled
                    ? ((static_cast<std::size_t>(vh_a.n_modes) * static_cast<std::size_t>(na_act) +
                        static_cast<std::size_t>(vh_b.n_modes) * static_cast<std::size_t>(nb_act)) *
                       static_cast<std::size_t>(vfac.r_v) * sizeof(double))
                    : 0ULL))
            : 0ULL;
    const std::size_t non_batch =
        std::max<std::size_t>(kNovScratchCapBytes, use_tiled ? (one_occ_max + (128ULL << 20)) : 0ULL) +
        static_cast<std::size_t>(ne2) * 4 * sizeof(double) + sosex_non_batch + (16ULL << 20);
    const std::size_t usable = (free_b > non_batch) ? (free_b - non_batch) : (free_b / 2);
    const std::size_t per_w = per_w_est + sosex_per_w;
    const int bmax_raw = std::max(1, std::min(nomega, static_cast<int>(usable / std::max<std::size_t>(per_w, 1))));
    const int nbatches = (nomega + bmax_raw - 1) / bmax_raw;
    const int bmax = (nomega + nbatches - 1) / nbatches;
    res.nbatches = nbatches;
    res.bmax = bmax;

    double* d_pia = has_a ? dev.arena().alloc<double>(static_cast<i64>(bmax) * ne2) : nullptr;
    double* d_pib = has_b ? dev.arena().alloc<double>(static_cast<i64>(bmax) * ne2) : nullptr;
    double* d_tklv_a = (use_tiled && vh_a.n_modes > 0 && vfac.r_v > 0)
                           ? dev.arena().alloc<double>(static_cast<i64>(bmax) * vh_a.n_modes * vfac.r_v * na_act)
                           : nullptr;
    double* d_tklv_b = (use_tiled && vh_b.n_modes > 0 && vfac.r_v > 0)
                           ? dev.arena().alloc<double>(static_cast<i64>(bmax) * vh_b.n_modes * vfac.r_v * nb_act)
                           : nullptr;
    double x_min_seen = 1e30;

    auto accum_spin_pi0 = [&](const double* d_co_s, const double* d_cv_s, const double* d_eo_s, const double* d_ev_s,
                              int no, int nv, int m0, int bm, double* d_pi_out, const UnpairedVhSpin& vh_s,
                              double* d_tklv_batch) {
      ArenaScope sc_panel(dev.arena());
      const std::size_t free_p = dev.arena().capacity() - dev.arena().used();
      const std::size_t one_occ = static_cast<std::size_t>(ne) * static_cast<std::size_t>(nv) * elem_b;
      const std::size_t headroom = std::min<std::size_t>(free_p / 2, 256ULL << 20);
      const std::size_t cap = (df_j.b_device_cols() < ne) ? (768ULL << 20) : (384ULL << 20);
      const std::size_t budget = (free_p > headroom) ? std::min(cap, (free_p - headroom) / 2) : one_occ;
      const int io_blk = std::clamp<int>(static_cast<int>(budget / std::max<std::size_t>(one_occ, 1ULL)), 1, no);
      double* d_bp64 = use_f32 ? nullptr : dev.arena().alloc<double>(static_cast<i64>(ne) * io_blk * nv);
      float* d_bp32 = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(ne) * io_blk * nv) : nullptr;
      res.ri_passes += 1;
      res.ri_panels = std::max(res.ri_panels, (no + io_blk - 1) / io_blk);
      for (int i0 = 0; i0 < no; i0 += io_blk) {
        const int ni = std::min(io_blk, no - i0);
        if (use_f32) {
          df_j.mo_ov_tensor_f32(d_co_s + static_cast<i64>(i0) * nao, ni, d_cv_s, nv, d_bp32);
        } else {
          df_j.mo_ov_tensor(d_co_s + static_cast<i64>(i0) * nao, ni, d_cv_s, nv, d_bp64);
        }
        const bool acc = (i0 > 0);
        for (int b = 0; b < bm; ++b) {
          form_pi0_omega(dev, d_bp64, d_bp32, d_eo_s + i0, d_ev_s, ne, ni, nv, omegas[m0 + b], 1.0, d_pi_out + b * ne2,
                         ozaki_slices, acc);
          if (d_tklv_batch && vh_s.n_modes > 0) {
            for (int k = 0; k < vh_s.n_modes; ++k) {
              double* dst = d_tklv_batch + (static_cast<i64>(b * vh_s.n_modes + k) * no + i0) * vfac.r_v;
              project_ri_panel_to_tklv(dev, ne, vfac.r_v, ni, nv, vfac.d_lv, d_bp64, d_bp32, d_eo_s + i0, d_ev_s,
                                       vh_s.d_u_vh + static_cast<i64>(k) * nv, omegas[m0 + b], dst);
            }
          }
        }
      }
    };

    for (int m0 = 0; m0 < nomega; m0 += bmax) {
      const int bm = std::min(bmax, nomega - m0);
      const auto t0_p = Clock::now();
      if (!use_tiled) {
        for (int b = 0; b < bm; ++b) {
          if (has_a) {
            form_pi0_omega(dev, d_ba64, d_ba32, d_eoa, d_eva, ne, na_act, nvirta, omegas[m0 + b], 1.0, d_pia + b * ne2,
                           ozaki_slices, false);
          }
          if (has_b) {
            form_pi0_omega(dev, d_bb64, d_bb32, d_eob, d_evb, ne, nb_act, nvirtb, omegas[m0 + b], 1.0, d_pib + b * ne2,
                           ozaki_slices, false);
          }
        }
      } else {
        if (has_a) accum_spin_pi0(coa_act, d_cva, d_eoa, d_eva, na_act, nvirta, m0, bm, d_pia, vh_a, d_tklv_a);
        if (has_b) accum_spin_pi0(cob_act, d_cvb, d_eob, d_evb, nb_act, nvirtb, m0, bm, d_pib, vh_b, d_tklv_b);
      }
      dev.sync();
      res.t_pi0 += elapsed_s(t0_p);

      if (has_vh && vfac.r_v > 0) {
        ArenaScope sc_sx(dev.arena());
        const int rv = vfac.r_v;
        const i64 rv2 = static_cast<i64>(rv) * rv;
        double* d_uh = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2);
        build_sosex_uh_batch(dev, ne, bm, d_pia, d_pib, vfac, use_f32, ozaki_slices, d_uh);
        const i64 max_m = std::max(static_cast<i64>(vh_a.n_modes) * vh_a.no_act, static_cast<i64>(vh_b.n_modes) * vh_b.no_act);
        double* d_tklv_all = (use_tiled || max_m <= 0) ? nullptr : dev.arena().alloc<double>(static_cast<i64>(rv) * max_m);
        auto run_spin_sx = [&](const UnpairedVhSpin& vh_s, const double* d_b64_s, const float* d_b32_s,
                               const double* d_eo_s, const double* d_ev_s, const double* d_tklv_batch) {
          if (vh_s.n_modes <= 0) return;
          for (int b = 0; b < bm; ++b) {
            const double wf = weights[m0 + b] / kTwoPi;
            const double* uh_b = d_uh + static_cast<i64>(b) * rv2;
            const double* tklv_b = nullptr;
            if (use_tiled) {
              tklv_b = d_tklv_batch + static_cast<i64>(b) * vh_s.n_modes * vh_s.no_act * rv;
            } else {
              for (int k = 0; k < vh_s.n_modes; ++k) {
                project_ri_panel_to_tklv(dev, ne, rv, vh_s.no_act, vh_s.nv, vfac.d_lv, d_b64_s, d_b32_s, d_eo_s, d_ev_s,
                                         vh_s.d_u_vh + static_cast<i64>(k) * vh_s.nv, omegas[m0 + b],
                                         d_tklv_all + static_cast<i64>(k) * vh_s.no_act * rv);
              }
              tklv_b = d_tklv_all;
            }
            accum_sosex_from_tklv_all(dev, rv, vh_s.no_act, vh_s.n_modes, wf, uh_b, tklv_b, vh_s.h_kres_T.data(),
                                      res.ec_sosex);
          }
        };
        run_spin_sx(vh_a, d_ba64, d_ba32, d_eoa, d_eva, d_tklv_a);
        run_spin_sx(vh_b, d_bb64, d_bb32, d_eob, d_evb, d_tklv_b);
      }

      if (do_mros_ring) {
        const auto t_mr0 = Clock::now();
        eval_mros_ring_batch_uks(dev, ne, bm, d_pia, d_pib, vfac_mr, weights + m0, use_f32, ozaki_slices, res.ec_os_hi,
                                 res.ec_os_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      } else if (do_mros_ring_diff) {
        dev.sync();
        const auto t_mr0 = Clock::now();
        eval_mros_ring_diff_batch_uks(dev, ne, bm, d_pia, d_pib, vfac_mr, vfac, weights + m0, use_f32, ozaki_slices,
                                      ec_rd_hi, ec_rd_ss_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      } else if (do_mros_log_rpa) {
        dev.sync();
        const auto t_mr0 = Clock::now();
        eval_mros_log_rpa_batch_uks(dev, ne, bm, d_pia, d_pib, vfac_mr, vfac, mr_beta, mr_eta, weights + m0, use_f32,
                                    ozaki_slices, res.ec_os_hi, res.ec_os_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      }
      if (has_a && has_b) {
        eval_dyson_batch_uks_both(dev, ne, bm, d_pia, d_pib, vfac, d_kaa, d_kbb, d_kab, weights + m0, is_drpa,
                                  nova >= ne, novb >= ne, use_f32, ozaki_slices, res.ec_drpa, res.ec_dyson, x_min_seen,
                                  &dys_t);
      } else if (has_a) {
        eval_dyson_batch_rks(dev, ne, bm, d_pia, vfac, d_kaa, weights + m0, is_drpa, nova >= ne, use_f32, ozaki_slices,
                             res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
      } else {
        eval_dyson_batch_rks(dev, ne, bm, d_pib, vfac, d_kbb, weights + m0, is_drpa, novb >= ne, use_f32, ozaki_slices,
                             res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
      }
    }
    res.x_min = (x_min_seen < 1e29) ? x_min_seen : 0.0;
  }
  dev.sync();
  res.t_dyson = std::max(0.0, elapsed_s(t0_dys) - t_ring_acc);
  res.t_pi0_factor = dys_t.t_pi0_factor;
  res.t_x_build = dys_t.t_x_build;
  res.t_syevd = dys_t.t_syevd;
  res.t_trace = dys_t.t_trace;
  res.t_drpa = dys_t.t_drpa;
  res.arena_hw_dyson = post_guard.total_hw();
  if (do_mros_ring || do_mros_log_rpa) {
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  } else if (do_mros_ring_diff) {
    res.ec_os_hi = ec_rd_hi;
    res.ec_os_lo = res.ec_drpa - ec_rd_ss_lo;
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  }

  // 4. Fused UKS VarPro Laplace sigma^2-MR,OS-MP2 (identically 0 if either spin has 0 electrons!).
  dev.arena().reset_high_water();
  if (do_mros_diff) {
    const auto t0_mr = Clock::now();
    if (!use_tiled) {
      compute_mros_varpro(dev, ne, false, d_ba64, d_ba32, d_eoa, d_eva, na_act, nvirta, d_bb64, d_bb32, d_eob, d_evb,
                          nb_act, nvirtb, d_v_lo, d_v_hi, sigma2, ozaki_slices, res.ec_os_lo, res.ec_os_hi);
    } else if (use_f32) {
      compute_mros_varpro_tiled<float>(df_j, ne, false, coa_act, d_cva, d_eoa, d_eva, na_act, nvirta, cob_act, d_cvb,
                                       d_eob, d_evb, nb_act, nvirtb, d_v_lo, d_v_hi, sigma2, ozaki_slices, res.ec_os_lo,
                                       res.ec_os_hi, res.ri_panels, res.ri_passes);
    } else {
      compute_mros_varpro_tiled<double>(df_j, ne, false, coa_act, d_cva, d_eoa, d_eva, na_act, nvirta, cob_act, d_cvb,
                                        d_eob, d_evb, nb_act, nvirtb, d_v_lo, d_v_hi, sigma2, ozaki_slices,
                                        res.ec_os_lo, res.ec_os_hi, res.ri_panels, res.ri_passes);
    }
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    dev.sync();
    res.t_mros = elapsed_s(t0_mr);
  }
  res.arena_hw_mros = post_guard.total_hw();
  if (!post_guard.ov) {
    dev.arena().restore_high_water(
        std::max({hw_outer, res.arena_hw_grid, res.arena_hw_bia, res.arena_hw_dyson, res.arena_hw_mros}));
  }
  return res;
}

DysonV7Result thc_v7_corr(const GtoDf& df_j, const GtoThc& thc_j, const double* co_full, int nocc_full, int ncore,
                          const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                          const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                          const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                          double pgg_rho_cut, int mr_mode, double mr_eta) {
  require_mr_screening(mr_eta, mr_mode, omega_lo, omega_hi, sigma2, nomega);
  DysonV7Result res;
  const int nocc_act = nocc_full - ncore;
  if (nocc_act <= 0 || nvirt <= 0 || npoints <= 0 || nomega <= 0) return res;
  LDFT_REQUIRE(ncore >= 0 && ncore <= nocc_full, "thc_v7_corr: invalid ncore " << ncore);
  LDFT_REQUIRE(omega_lo > 0.0, "thc_v7_corr: omega_lo must be > 0");
  LDFT_REQUIRE(fxc_mode >= kDysonDrpa && fxc_mode <= kDysonIsoPggUegCs1,
               "thc_v7_corr: invalid fxc_mode " << fxc_mode);
  LDFT_REQUIRE(mr_mode == kMrLegacy || mr_mode == kMrRingDiff || mr_mode == kMrLogRpa,
               "thc_v7_corr: invalid mr_mode " << mr_mode);
  if (mr_mode == kMrLogRpa) {
    LDFT_REQUIRE(sigma2 > 0.0, "thc_v7_corr: mr_mode=kMrLogRpa requires mr_beta (sigma2) > 0");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const std::size_t hw_outer = dev.arena().high_water();
  res.arena_hw_start = dev.arena().used();

  // 0. Lazy THC AO-factor solve (explicitly timed to eliminate unattributed wall time).
  const auto t0_thc_ao = Clock::now();
  const double* d_theta64 = nullptr;
  const float* d_theta32 = nullptr;
  resolve_thc_theta(df_j, thc_j, d_theta64, d_theta32);
  dev.sync();
  res.t_thc_ao_build = elapsed_s(t0_thc_ao);
  res.thc_nmu = thc_j.nmu();
  res.thc_solver_mode = thc_j.ao_solver_mode();

  const int nao = df_j.nao();
  const int ne = df_j.naux();
  const int nmu = thc_j.nmu();
  const i64 ne2 = static_cast<i64>(ne) * ne;
  const bool exact_small_occ = (nocc_act <= 4);
  const bool use_f32 = (ozaki_slices == -1) && !exact_small_occ;
  const bool do_mros_ring_diff = (mr_mode == kMrRingDiff && omega_hi > omega_lo);
  const bool do_mros_log_rpa = (mr_mode == kMrLogRpa && omega_hi > omega_lo);
  const bool do_mros_diff = (!do_mros_ring_diff && !do_mros_log_rpa && omega_hi > omega_lo && sigma2 > 0.0);
  const bool do_mros_ring = (!do_mros_ring_diff && !do_mros_log_rpa && omega_hi > omega_lo && sigma2 < 0.0);
  const double alpha_ring = do_mros_ring ? -sigma2 : 0.0;
  const double mr_beta = do_mros_log_rpa ? sigma2 : 0.0;

  ArenaScope sc(dev.arena());

  // 1. Upload orbitals & build exact analytical 2-center V_lo / V_hi and Dyson kernel K_aux.
  dev.arena().reset_high_water();
  const auto t0_grid = Clock::now();
  double* d_co_full = dev.arena().alloc<double>(static_cast<i64>(nao) * nocc_full);
  double* d_cv = dev.arena().alloc<double>(static_cast<i64>(nao) * nvirt);
  double* d_eo = dev.arena().alloc<double>(nocc_act);
  double* d_ev = dev.arena().alloc<double>(nvirt);
  dev.upload(d_co_full, co_full, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  dev.upload(d_cv, cv, static_cast<std::size_t>(nao) * nvirt * sizeof(double));
  dev.upload(d_eo, eps_o_act, static_cast<std::size_t>(nocc_act) * sizeof(double));
  dev.upload(d_ev, eps_v, static_cast<std::size_t>(nvirt) * sizeof(double));

  double* d_v_lo = dev.arena().alloc<double>(ne2);
  build_v_aux(dev, df_j, omega_lo, d_v_lo, ozaki_slices);
  double* d_v_hi = nullptr;
  if (do_mros_diff || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
    d_v_hi = dev.arena().alloc<double>(ne2);
    build_v_aux(dev, df_j, omega_hi, d_v_hi, ozaki_slices);
  }

  double* d_k_aux = dev.arena().alloc<double>(ne2);
  PggStats pgg_st;
  build_v7_dyson_kernel_rks_impl(df_j, d_co_full, nocc_full, points, npoints, omega_lo, fxc_mode, pgg_rho_cut,
                                 ozaki_slices, d_v_lo, d_k_aux, &pgg_st);
  dev.sync();
  res.t_grid = elapsed_s(t0_grid);
  res.pgg_method = pgg_st.method;
  res.pgg_n_act = pgg_st.n_act;
  res.pgg_r_used = pgg_st.r_used;
  res.pgg_r_cap = pgg_st.r_cap;
  res.t_pgg_eval = pgg_st.t_eval;
  res.t_pgg_setup = std::max(0.0, res.t_grid - res.t_pgg_eval);
  res.arena_hw_grid = dev.arena().high_water();

  // 2. O(N^2)-VRAM MO collocation X_o, X_v (NEVER allocates B^J_{P, ia}!).
  dev.arena().reset_high_water();
  const auto t0_bia = Clock::now();
  const double* d_co_act = d_co_full + static_cast<i64>(ncore) * nao;
  double* d_xo64 = !use_f32 ? dev.arena().alloc<double>(static_cast<i64>(nocc_act) * nmu) : nullptr;
  double* d_xv64 = !use_f32 ? dev.arena().alloc<double>(static_cast<i64>(nvirt) * nmu) : nullptr;
  float* d_xo32 = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(nocc_act) * nmu) : nullptr;
  float* d_xv32 = use_f32 ? dev.arena().alloc<float>(static_cast<i64>(nvirt) * nmu) : nullptr;
  if (use_f32) {
    thc_j.eval_mo_f32(d_co_act, nocc_act, d_xo32);
    thc_j.eval_mo_f32(d_cv, nvirt, d_xv32);
  } else {
    thc_j.eval_mo(d_co_act, nocc_act, d_xo64);
    thc_j.eval_mo(d_cv, nvirt, d_xv64);
  }
  dev.sync();
  res.t_bia = elapsed_s(t0_bia);
  res.arena_hw_bia = dev.arena().high_water();

  // 3. Strict O(N^3) THC Dyson LR-RPA + F_xc frequency loop (and fused MR-OS-Ring / ring_diff!).
  dev.arena().reset_high_water();
  const auto t0_dys = Clock::now();
  double t_ring_acc = 0.0;
  double ec_rd_hi = 0.0, ec_rd_ss_lo = 0.0;
  DysonSubTimers dys_t;
  const GapInfo gap = analyze_gaps(eps_o_act, nocc_act, eps_v, nvirt);
  {
    ArenaScope sc_dys(dev.arena());
    const bool is_drpa = (fxc_mode == kDysonDrpa);
    const bool compress_drpa = is_drpa && !do_mros_ring && !do_mros_ring_diff && !do_mros_log_rpa;
    const auto t0_vf = Clock::now();
    VloFactor vfac;
    vfac.build(dev, ne, d_v_lo, is_drpa, use_f32);
    dev.sync();
    res.t_vfac += elapsed_s(t0_vf);

    VloFactor vfac_mr;
    if (do_mros_ring) {
      const auto t_mr0 = Clock::now();
      parallel_for(dev, ne2, [=] __device__(i64 q) { d_v_hi[q] = alpha_ring * (d_v_hi[q] - d_v_lo[q]); });
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    } else if (do_mros_ring_diff || do_mros_log_rpa) {
      const auto t_mr0 = Clock::now();
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    }

    // For pure dRPA (without MR-OS-Ring/ring_diff): build G[b] = (L_v^T Theta_j) chi^0(iw) (L_v^T Theta_j)^T directly!
    const int n_d = compress_drpa ? vfac.r_v : ne;
    const i64 nd2 = static_cast<i64>(n_d) * n_d;
    const double* d_tsub64 = d_theta64;
    const float* d_tsub32 = d_theta32;
    if (compress_drpa) {
      double* dt64 = dev.arena().alloc<double>(static_cast<i64>(n_d) * nmu);
      dgemm_dispatch(dev, 'T', 'N', n_d, nmu, ne, 1.0, vfac.d_lv, ne, d_theta64, ne, 0.0, dt64, n_d, ozaki_slices);
      d_tsub64 = dt64;
      if (use_f32) {
        float* dt32 = dev.arena().alloc<float>(static_cast<i64>(n_d) * nmu);
        parallel_for(dev, static_cast<i64>(n_d) * nmu, [=] __device__(i64 q) { dt32[q] = static_cast<float>(dt64[q]); });
        d_tsub32 = dt32;
      }
    }

    const int force_bmax = thc_force_batch_max();
    const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
    const std::size_t thc_ws =
        static_cast<std::size_t>(2LL * nmu * nmu + 2LL * n_d * nmu + 2LL * nd2) * (use_f32 ? sizeof(float) : sizeof(double)) +
        static_cast<std::size_t>(2LL * nd2) * sizeof(double) + (32ULL << 20);
    const std::size_t usable_gpu = (free_b > thc_ws) ? (free_b - thc_ws) : (free_b / 2);
    const std::size_t per_w =
        compress_drpa ? (static_cast<std::size_t>(nd2) * 2 * sizeof(double))
                      : (use_f32 ? (static_cast<std::size_t>(nd2) * 10 * sizeof(float))
                                 : (static_cast<std::size_t>(nd2) * 6 * sizeof(double)));
    int bmax_gpu_raw = std::max(1, std::min(nomega, static_cast<int>(usable_gpu / std::max<std::size_t>(per_w, 1))));
    if (force_bmax > 0) bmax_gpu_raw = std::min(bmax_gpu_raw, force_bmax);
    const int nbatches_gpu = (nomega + bmax_gpu_raw - 1) / bmax_gpu_raw;

    const std::size_t host_pi0_bytes = static_cast<std::size_t>(nomega) * static_cast<std::size_t>(nd2) * sizeof(double);
    const bool use_host_pi0 =
        (!exact_small_occ && nbatches_gpu > 1 && host_pi0_bytes <= (host_mem_avail_bytes() * 45) / 100);

    std::vector<double> h_pi0_all;
    ThcCosGrid st;
    if (!exact_small_occ) {
      st = build_thc_cos_grid(gap.dmin, gap.dmax, omegas, nomega, /*high_prec=*/!use_f32);
      res.ntau = st.ntau;
    }

    if (use_host_pi0) {
      // Single-pass G_occ/G_virt build across all nomega frequencies on host before allocating Dyson batch!
      const auto t0_p = Clock::now();
      h_pi0_all.resize(static_cast<std::size_t>(nomega) * static_cast<std::size_t>(nd2));
      if (use_f32) {
        build_thc_pi0_all_host<float>(dev, n_d, nmu, d_tsub32, d_xo32, d_xv32, d_eo, d_ev, nocc_act, nvirt, gap.mu_f,
                                      2.0, st, nomega, h_pi0_all.data(), ozaki_slices);
      } else {
        build_thc_pi0_all_host<double>(dev, n_d, nmu, d_tsub64, d_xo64, d_xv64, d_eo, d_ev, nocc_act, nvirt, gap.mu_f,
                                       2.0, st, nomega, h_pi0_all.data(), ozaki_slices);
      }
      dev.sync();
      res.t_pi0 += elapsed_s(t0_p);
    }

    // Recompute batch size (without 4*nmu^2 THC Green scratch when use_host_pi0 freed it!).
    const std::size_t ws_after =
        use_host_pi0 ? (static_cast<std::size_t>(2LL * nd2) * sizeof(double) + (32ULL << 20)) : thc_ws;
    const std::size_t usable = (free_b > ws_after) ? (free_b - ws_after) : (free_b / 2);
    int bmax_raw = std::max(1, std::min(nomega, static_cast<int>(usable / std::max<std::size_t>(per_w, 1))));
    if (force_bmax > 0) bmax_raw = std::min(bmax_raw, force_bmax);
    const int nbatches = (nomega + bmax_raw - 1) / bmax_raw;
    const int bmax = (nomega + nbatches - 1) / nbatches;
    res.nbatches = nbatches;
    res.bmax = bmax;

    double* d_pi0_sub = dev.arena().alloc<double>(static_cast<i64>(bmax) * nd2);
    const bool allow_chol = (static_cast<i64>(nocc_act) * nvirt >= n_d);
    double x_min_seen = 1e30;

    auto eval_rks_thc_batch = [&](int m0, int bm, bool f32_flag) {
      if (do_mros_ring) {
        const auto t_mr0 = Clock::now();
        eval_mros_ring_batch_rks(dev, ne, bm, d_pi0_sub, vfac_mr, weights + m0, f32_flag, ozaki_slices, res.ec_os_hi,
                                 res.ec_os_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      } else if (do_mros_ring_diff) {
        dev.sync();
        const auto t_mr0 = Clock::now();
        eval_mros_ring_diff_batch_rks(dev, ne, bm, d_pi0_sub, vfac_mr, vfac, weights + m0, f32_flag, ozaki_slices,
                                      ec_rd_hi, ec_rd_ss_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      } else if (do_mros_log_rpa) {
        dev.sync();
        const auto t_mr0 = Clock::now();
        eval_mros_log_rpa_batch_rks(dev, ne, bm, d_pi0_sub, vfac_mr, vfac, mr_beta, mr_eta, weights + m0, f32_flag,
                                    ozaki_slices, res.ec_os_hi, res.ec_os_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      }
      if (compress_drpa) {
        const auto t0_dr = Clock::now();
        const double d_ec = eval_drpa_cholesky_batch(dev, n_d, bm, d_pi0_sub, weights + m0);
        dys_t.t_drpa += elapsed_s(t0_dr);
        res.ec_drpa += d_ec;
        res.ec_dyson += d_ec;
        x_min_seen = std::min(x_min_seen, 0.0);
      } else {
        eval_dyson_batch_rks(dev, ne, bm, d_pi0_sub, vfac, d_k_aux, weights + m0, is_drpa, allow_chol, f32_flag,
                             ozaki_slices, res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
      }
    };

    if (exact_small_occ) {
      const i64 nmu2 = static_cast<i64>(nmu) * nmu;
      double* d_chi0 = dev.arena().alloc<double>(nmu2);
      double* d_work_vn = dev.arena().alloc<double>(static_cast<i64>(nvirt) * nmu);
      double* d_tmp_am = dev.arena().alloc<double>(static_cast<i64>(n_d) * nmu);
      for (int m0 = 0; m0 < nomega; m0 += bmax) {
        const int bm = std::min(bmax, nomega - m0);
        const auto t0_p = Clock::now();
        for (int b = 0; b < bm; ++b) {
          dev.zero(d_chi0, static_cast<std::size_t>(nmu2) * sizeof(double));
          accum_thc_chi0_direct(dev, d_xo64, d_xv64, d_eo, d_ev, nocc_act, nvirt, nmu, omegas[m0 + b], 2.0, d_work_vn,
                                d_chi0);
          gemm_f64(dev, 'N', 'N', n_d, nmu, nmu, 1.0, d_tsub64, n_d, d_chi0, nmu, 0.0, d_tmp_am, n_d);
          gemm_f64(dev, 'N', 'T', n_d, n_d, nmu, 1.0, d_tmp_am, n_d, d_tsub64, n_d, 0.0, d_pi0_sub + b * nd2, n_d);
        }
        dev.sync();
        res.t_pi0 += elapsed_s(t0_p);
        eval_rks_thc_batch(m0, bm, false);
      }
    } else if (use_host_pi0) {
      for (int m0 = 0; m0 < nomega; m0 += bmax) {
        const int bm = std::min(bmax, nomega - m0);
        const auto t0_p = Clock::now();
        dev.upload(d_pi0_sub, h_pi0_all.data() + static_cast<std::size_t>(m0) * nd2,
                   static_cast<std::size_t>(bm) * static_cast<std::size_t>(nd2) * sizeof(double));
        dev.sync();
        res.t_pi0 += elapsed_s(t0_p);
        eval_rks_thc_batch(m0, bm, use_f32);
      }
    } else {
      for (int m0 = 0; m0 < nomega; m0 += bmax) {
        const int bm = std::min(bmax, nomega - m0);
        const auto t0_p = Clock::now();
        if (use_f32) {
          build_thc_pi0_batch<float>(dev, n_d, nmu, d_tsub32, d_xo32, d_xv32, d_eo, d_ev, nocc_act, nvirt, gap.mu_f,
                                     2.0, st, m0, bm, d_pi0_sub, ozaki_slices);
        } else {
          build_thc_pi0_batch<double>(dev, n_d, nmu, d_tsub64, d_xo64, d_xv64, d_eo, d_ev, nocc_act, nvirt, gap.mu_f,
                                      2.0, st, m0, bm, d_pi0_sub, ozaki_slices);
        }
        dev.sync();
        res.t_pi0 += elapsed_s(t0_p);
        eval_rks_thc_batch(m0, bm, use_f32);
      }
    }
    res.x_min = (x_min_seen < 1e29) ? x_min_seen : 0.0;
  }
  dev.sync();
  res.t_dyson = std::max(0.0, elapsed_s(t0_dys) - t_ring_acc);
  res.t_pi0_factor = dys_t.t_pi0_factor;
  res.t_x_build = dys_t.t_x_build;
  res.t_syevd = dys_t.t_syevd;
  res.t_trace = dys_t.t_trace;
  res.t_drpa = dys_t.t_drpa;
  res.arena_hw_dyson = dev.arena().high_water();
  if (do_mros_ring || do_mros_log_rpa) {
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  } else if (do_mros_ring_diff) {
    res.ec_os_hi = ec_rd_hi;
    res.ec_os_lo = res.ec_drpa - ec_rd_ss_lo;
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  }

  // 4. Strict O(N^3) 28-node contour-shifted THC sigma^2-MR,OS-MP2 = OS(omega_hi) - OS(omega_lo).
  dev.arena().reset_high_water();
  if (do_mros_diff) {
    const auto t0_mr = Clock::now();
    if (use_f32) {
      compute_mros_thc_varpro<float>(dev, ne, nmu, true, d_xo32, d_xv32, d_eo, d_ev, nocc_act, nvirt, gap.mu_f, d_xo32,
                                     d_xv32, d_eo, d_ev, nocc_act, nvirt, gap.mu_f, d_v_lo, d_v_hi, d_theta64, sigma2,
                                     ozaki_slices, res.ec_os_lo, res.ec_os_hi);
    } else {
      compute_mros_thc_varpro<double>(dev, ne, nmu, true, d_xo64, d_xv64, d_eo, d_ev, nocc_act, nvirt, gap.mu_f, d_xo64,
                                      d_xv64, d_eo, d_ev, nocc_act, nvirt, gap.mu_f, d_v_lo, d_v_hi, d_theta64, sigma2,
                                      ozaki_slices, res.ec_os_lo, res.ec_os_hi);
    }
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    dev.sync();
    res.t_mros = elapsed_s(t0_mr);
  }
  res.arena_hw_mros = dev.arena().high_water();
  dev.arena().restore_high_water(
      std::max({hw_outer, res.arena_hw_grid, res.arena_hw_bia, res.arena_hw_dyson, res.arena_hw_mros}));
  return res;
}

DysonV7Result thc_v7_corr_uks(const GtoDf& df_j, const GtoThc& thc_j, const double* co_a_full, int nocca_full,
                              int ncore_a, const double* cv_a, int nvirta, const double* eps_oa_act,
                              const double* eps_va, const double* co_b_full, int noccb_full, int ncore_b,
                              const double* cv_b, int nvirtb, const double* eps_ob_act, const double* eps_vb,
                              const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                              const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                              double pgg_rho_cut, int mr_mode, const double* s_ao, int sosex_mode, double mr_eta) {
  require_mr_screening(mr_eta, mr_mode, omega_lo, omega_hi, sigma2, nomega);
  DysonV7Result res;
  const int na_act = nocca_full - ncore_a;
  const int nb_act = noccb_full - ncore_b;
  if ((na_act <= 0 && nb_act <= 0) || npoints <= 0 || nomega <= 0) return res;
  LDFT_REQUIRE(ncore_a >= 0 && ncore_a <= nocca_full && ncore_b >= 0 && ncore_b <= noccb_full,
               "thc_v7_corr_uks: invalid ncore");
  LDFT_REQUIRE(omega_lo > 0.0, "thc_v7_corr_uks: omega_lo must be > 0");
  LDFT_REQUIRE(fxc_mode >= kDysonDrpa && fxc_mode <= kDysonIsoPggUegCs1,
               "thc_v7_corr_uks: invalid fxc_mode " << fxc_mode);
  LDFT_REQUIRE(mr_mode == kMrLegacy || mr_mode == kMrRingDiff || mr_mode == kMrLogRpa,
               "thc_v7_corr_uks: invalid mr_mode " << mr_mode);
  LDFT_REQUIRE(sosex_mode == kSosexNone || sosex_mode == kSosexVhResW2,
               "thc_v7_corr_uks: invalid sosex_mode " << sosex_mode);
  if (mr_mode == kMrLogRpa) {
    LDFT_REQUIRE(sigma2 > 0.0, "thc_v7_corr_uks: mr_mode=kMrLogRpa requires mr_beta (sigma2) > 0");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const std::size_t hw_outer = dev.arena().high_water();
  res.arena_hw_start = dev.arena().used();

  const auto t0_thc_ao = Clock::now();
  const double* d_theta64 = nullptr;
  const float* d_theta32 = nullptr;
  resolve_thc_theta(df_j, thc_j, d_theta64, d_theta32);
  dev.sync();
  res.t_thc_ao_build = elapsed_s(t0_thc_ao);
  res.thc_nmu = thc_j.nmu();
  res.thc_solver_mode = thc_j.ao_solver_mode();

  const int nao = df_j.nao();
  const int ne = df_j.naux();
  const int nmu = thc_j.nmu();
  const i64 ne2 = static_cast<i64>(ne) * ne;
  const bool has_a = (na_act > 0 && nvirta > 0);
  const bool has_b = (nb_act > 0 && nvirtb > 0);
  if (!has_a && !has_b) return res;
  const bool exact_small_occ = (std::max(has_a ? na_act : 0, has_b ? nb_act : 0) <= 4);
  const bool use_f32 = (ozaki_slices == -1) && !exact_small_occ;
  const bool do_mros_ring_diff = (has_a && has_b && mr_mode == kMrRingDiff && omega_hi > omega_lo);
  const bool do_mros_log_rpa = (has_a && has_b && mr_mode == kMrLogRpa && omega_hi > omega_lo);
  const bool do_mros_diff =
      (!do_mros_ring_diff && !do_mros_log_rpa && has_a && has_b && omega_hi > omega_lo && sigma2 > 0.0);
  const bool do_mros_ring =
      (!do_mros_ring_diff && !do_mros_log_rpa && has_a && has_b && omega_hi > omega_lo && sigma2 < 0.0);
  const double alpha_ring = do_mros_ring ? -sigma2 : 0.0;
  const double mr_beta = do_mros_log_rpa ? sigma2 : 0.0;
  const bool do_sosex = (sosex_mode == kSosexVhResW2 && s_ao != nullptr && has_a && has_b);

  ArenaScope sc(dev.arena());

  // 1. Upload orbitals & build V_lo / V_hi and spin-resolved Dyson kernels.
  dev.arena().reset_high_water();
  const auto t0_grid = Clock::now();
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
  build_v_aux(dev, df_j, omega_lo, d_v_lo, ozaki_slices);
  double* d_v_hi = nullptr;
  if (do_mros_diff || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
    d_v_hi = dev.arena().alloc<double>(ne2);
    build_v_aux(dev, df_j, omega_hi, d_v_hi, ozaki_slices);
  }

  double* d_kaa = has_a ? dev.arena().alloc<double>(ne2) : nullptr;
  double* d_kbb = has_b ? dev.arena().alloc<double>(ne2) : nullptr;
  double* d_kab = (has_a && has_b) ? dev.arena().alloc<double>(ne2) : nullptr;
  PggStats pgg_st;
  build_v7_dyson_kernels_uks(df_j, d_coa, nocca_full, has_a, d_cob, noccb_full, has_b, points, npoints, omega_lo,
                             fxc_mode, pgg_rho_cut, ozaki_slices, d_v_lo, d_kaa, d_kbb, d_kab, &pgg_st);
  dev.sync();
  res.t_grid = elapsed_s(t0_grid);
  res.pgg_method = pgg_st.method;
  res.pgg_n_act = pgg_st.n_act;
  res.pgg_r_used = pgg_st.r_used;
  res.pgg_r_cap = pgg_st.r_cap;
  res.t_pgg_eval = pgg_st.t_eval;
  res.t_pgg_setup = std::max(0.0, res.t_grid - res.t_pgg_eval);
  res.arena_hw_grid = dev.arena().high_water();

  // 2. O(N^2)-VRAM MO collocation X_o, X_v for active alpha / beta channels.
  dev.arena().reset_high_water();
  const auto t0_bia = Clock::now();
  double* d_xoa64 = (has_a && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(na_act) * nmu) : nullptr;
  double* d_xva64 = (has_a && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(nvirta) * nmu) : nullptr;
  float* d_xoa32 = (has_a && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(na_act) * nmu) : nullptr;
  float* d_xva32 = (has_a && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(nvirta) * nmu) : nullptr;
  double* d_xob64 = (has_b && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(nb_act) * nmu) : nullptr;
  double* d_xvb64 = (has_b && !use_f32) ? dev.arena().alloc<double>(static_cast<i64>(nvirtb) * nmu) : nullptr;
  float* d_xob32 = (has_b && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(nb_act) * nmu) : nullptr;
  float* d_xvb32 = (has_b && use_f32) ? dev.arena().alloc<float>(static_cast<i64>(nvirtb) * nmu) : nullptr;
  if (has_a) {
    const double* coa_act = d_coa + static_cast<i64>(ncore_a) * nao;
    if (use_f32) {
      thc_j.eval_mo_f32(coa_act, na_act, d_xoa32);
      thc_j.eval_mo_f32(d_cva, nvirta, d_xva32);
    } else {
      thc_j.eval_mo(coa_act, na_act, d_xoa64);
      thc_j.eval_mo(d_cva, nvirta, d_xva64);
    }
  }
  if (has_b) {
    const double* cob_act = d_cob + static_cast<i64>(ncore_b) * nao;
    if (use_f32) {
      thc_j.eval_mo_f32(cob_act, nb_act, d_xob32);
      thc_j.eval_mo_f32(d_cvb, nvirtb, d_xvb32);
    } else {
      thc_j.eval_mo(cob_act, nb_act, d_xob64);
      thc_j.eval_mo(d_cvb, nvirtb, d_xvb64);
    }
  }
  dev.sync();
  res.t_bia = elapsed_s(t0_bia);
  res.arena_hw_bia = dev.arena().high_water();

  // 2b. Optional TenXC v8 Experiment 1A-i: extract unpaired virtual-hole modes & precompute K_{res,ij}^{(k)} in O(N^3) THC.
  UnpairedVhSpin vh_a, vh_b;
  if (do_sosex) {
    ArenaScope sc_s(dev.arena());
    double* d_s_ao = dev.arena().alloc<double>(static_cast<i64>(nao) * nao);
    dev.upload(d_s_ao, s_ao, static_cast<std::size_t>(nao) * nao * sizeof(double));
    extract_unpaired_vh_spin(dev, nao, na_act, nvirta, noccb_full, d_s_ao, d_cva, d_cob, vh_a);
    extract_unpaired_vh_spin(dev, nao, nb_act, nvirtb, nocca_full, d_s_ao, d_cvb, d_coa, vh_b);
  }
  if (vh_a.n_modes > 0) {
    precompute_vh_kres_thc(dev, ne, nmu, d_theta64, d_xoa64, d_xoa32, d_xva64, d_xva32, d_kaa, vh_a);
  }
  if (vh_b.n_modes > 0) {
    precompute_vh_kres_thc(dev, ne, nmu, d_theta64, d_xob64, d_xob32, d_xvb64, d_xvb32, d_kbb, vh_b);
  }
  const bool has_vh = (vh_a.n_modes > 0 || vh_b.n_modes > 0);

  // 3. Strict O(N^3) spin-resolved THC Dyson frequency loop (and fused MR-OS-Ring / ring_diff / Log-RPA / 1A-i SOSEX!).
  dev.arena().reset_high_water();
  const auto t0_dys = Clock::now();
  double t_ring_acc = 0.0;
  double ec_rd_hi = 0.0, ec_rd_ss_lo = 0.0;
  DysonSubTimers dys_t;
  const GapInfo ga = has_a ? analyze_gaps(eps_oa_act, na_act, eps_va, nvirta) : GapInfo{};
  const GapInfo gb = has_b ? analyze_gaps(eps_ob_act, nb_act, eps_vb, nvirtb) : GapInfo{};
  double dmin_all = 1.0e300, dmax_all = 0.0;
  if (has_a) {
    dmin_all = std::min(dmin_all, ga.dmin);
    dmax_all = std::max(dmax_all, ga.dmax);
  }
  if (has_b) {
    dmin_all = std::min(dmin_all, gb.dmin);
    dmax_all = std::max(dmax_all, gb.dmax);
  }
  {
    ArenaScope sc_dys(dev.arena());
    const bool is_drpa = (fxc_mode == kDysonDrpa);
    const bool compress_drpa = is_drpa && !do_mros_ring && !do_mros_ring_diff && !do_mros_log_rpa && !has_vh;
    const auto t0_vf = Clock::now();
    VloFactor vfac;
    vfac.build(dev, ne, d_v_lo, is_drpa, use_f32);
    dev.sync();
    res.t_vfac += elapsed_s(t0_vf);

    double* d_lv_theta = nullptr;
    if (has_vh && vfac.r_v > 0) {
      d_lv_theta = dev.arena().alloc<double>(static_cast<i64>(vfac.r_v) * nmu);
      dgemm_dispatch(dev, 'T', 'N', vfac.r_v, nmu, ne, 1.0, vfac.d_lv, ne, d_theta64, ne, 0.0, d_lv_theta, vfac.r_v,
                     ozaki_slices);
    }

    VloFactor vfac_mr;
    if (do_mros_ring) {
      const auto t_mr0 = Clock::now();
      parallel_for(dev, ne2, [=] __device__(i64 q) { d_v_hi[q] = alpha_ring * (d_v_hi[q] - d_v_lo[q]); });
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    } else if (do_mros_ring_diff || do_mros_log_rpa) {
      const auto t_mr0 = Clock::now();
      symmetrize_inplace(dev, ne, d_v_hi);
      vfac_mr.build(dev, ne, d_v_hi, false, use_f32);
      dev.sync();
      t_ring_acc += elapsed_s(t_mr0);
    }

    const int n_d = compress_drpa ? vfac.r_v : ne;
    const i64 nd2 = static_cast<i64>(n_d) * n_d;
    const double* d_tsub64 = d_theta64;
    const float* d_tsub32 = d_theta32;
    if (compress_drpa) {
      double* dt64 = dev.arena().alloc<double>(static_cast<i64>(n_d) * nmu);
      dgemm_dispatch(dev, 'T', 'N', n_d, nmu, ne, 1.0, vfac.d_lv, ne, d_theta64, ne, 0.0, dt64, n_d, ozaki_slices);
      d_tsub64 = dt64;
      if (use_f32) {
        float* dt32 = dev.arena().alloc<float>(static_cast<i64>(n_d) * nmu);
        parallel_for(dev, static_cast<i64>(n_d) * nmu, [=] __device__(i64 q) { dt32[q] = static_cast<float>(dt64[q]); });
        d_tsub32 = dt32;
      }
    }

    const int force_bmax = thc_force_batch_max();
    const std::size_t free_b = dev.arena().capacity() - dev.arena().used();
    const std::size_t max_m_vh =
        std::max(static_cast<std::size_t>(vh_a.n_modes) * static_cast<std::size_t>(na_act),
                 static_cast<std::size_t>(vh_b.n_modes) * static_cast<std::size_t>(nb_act));
    const std::size_t sosex_non_batch =
        (has_vh && vfac.r_v > 0)
            ? (2ULL * static_cast<std::size_t>(vfac.r_v) * max_m_vh * sizeof(double) + (1024ULL * 1024ULL * sizeof(double)))
            : 0ULL;
    const std::size_t sosex_per_w =
        (has_vh && vfac.r_v > 0)
            ? (static_cast<std::size_t>(vfac.r_v) * static_cast<std::size_t>(vfac.r_v) * sizeof(double))
            : 0ULL;
    const std::size_t thc_ws =
        static_cast<std::size_t>(2LL * nmu * nmu + 2LL * n_d * nmu + 4LL * nd2) * (use_f32 ? sizeof(float) : sizeof(double)) +
        static_cast<std::size_t>(4LL * nd2) * sizeof(double) + sosex_non_batch + (32ULL << 20);
    const std::size_t usable_gpu = (free_b > thc_ws) ? (free_b - thc_ws) : (free_b / 2);
    const std::size_t per_w =
        ((has_a && has_b && !is_drpa)
             ? (static_cast<std::size_t>(nd2) * (use_f32 ? 14 : 16) * sizeof(double))
             : ((has_a && has_b && (do_mros_ring || do_mros_ring_diff || do_mros_log_rpa || has_vh))
                    ? (static_cast<std::size_t>(nd2) * (use_f32 ? 6 : 8) * sizeof(double))
                    : (compress_drpa ? (static_cast<std::size_t>(nd2) * 3 * sizeof(double))
                                     : (use_f32 ? (static_cast<std::size_t>(nd2) * 10 * sizeof(float))
                                                : (static_cast<std::size_t>(nd2) * 6 * sizeof(double)))))) +
        sosex_per_w;
    int bmax_gpu_raw = std::max(1, std::min(nomega, static_cast<int>(usable_gpu / std::max<std::size_t>(per_w, 1))));
    if (force_bmax > 0) bmax_gpu_raw = std::min(bmax_gpu_raw, force_bmax);
    const int nbatches_gpu = (nomega + bmax_gpu_raw - 1) / bmax_gpu_raw;

    const int n_spins = (has_a ? 1 : 0) + (has_b ? 1 : 0);
    const std::size_t host_pi0_bytes =
        static_cast<std::size_t>(n_spins) * static_cast<std::size_t>(nomega) * static_cast<std::size_t>(nd2) * sizeof(double);
    const bool use_host_pi0 =
        (!exact_small_occ && nbatches_gpu > 1 && host_pi0_bytes <= (host_mem_avail_bytes() * 45) / 100);

    std::vector<double> h_pia_all, h_pib_all;
    ThcCosGrid st;
    if (!exact_small_occ) {
      st = build_thc_cos_grid(dmin_all, dmax_all, omegas, nomega, /*high_prec=*/!use_f32);
      res.ntau = st.ntau;
    }

    if (use_host_pi0) {
      const auto t0_p = Clock::now();
      if (has_a) {
        h_pia_all.resize(static_cast<std::size_t>(nomega) * static_cast<std::size_t>(nd2));
        if (use_f32) {
          build_thc_pi0_all_host<float>(dev, n_d, nmu, d_tsub32, d_xoa32, d_xva32, d_eoa, d_eva, na_act, nvirta,
                                        ga.mu_f, 1.0, st, nomega, h_pia_all.data(), ozaki_slices);
        } else {
          build_thc_pi0_all_host<double>(dev, n_d, nmu, d_tsub64, d_xoa64, d_xva64, d_eoa, d_eva, na_act, nvirta,
                                         ga.mu_f, 1.0, st, nomega, h_pia_all.data(), ozaki_slices);
        }
      }
      if (has_b) {
        h_pib_all.resize(static_cast<std::size_t>(nomega) * static_cast<std::size_t>(nd2));
        if (use_f32) {
          build_thc_pi0_all_host<float>(dev, n_d, nmu, d_tsub32, d_xob32, d_xvb32, d_eob, d_evb, nb_act, nvirtb,
                                        gb.mu_f, 1.0, st, nomega, h_pib_all.data(), ozaki_slices);
        } else {
          build_thc_pi0_all_host<double>(dev, n_d, nmu, d_tsub64, d_xob64, d_xvb64, d_eob, d_evb, nb_act, nvirtb,
                                         gb.mu_f, 1.0, st, nomega, h_pib_all.data(), ozaki_slices);
        }
      }
      dev.sync();
      res.t_pi0 += elapsed_s(t0_p);
    }

    const std::size_t ws_after =
        use_host_pi0 ? (static_cast<std::size_t>(4LL * nd2) * sizeof(double) + sosex_non_batch + (32ULL << 20)) : thc_ws;
    const std::size_t usable = (free_b > ws_after) ? (free_b - ws_after) : (free_b / 2);
    int bmax_raw = std::max(1, std::min(nomega, static_cast<int>(usable / std::max<std::size_t>(per_w, 1))));
    if (force_bmax > 0) bmax_raw = std::min(bmax_raw, force_bmax);
    const int nbatches = (nomega + bmax_raw - 1) / bmax_raw;
    const int bmax = (nomega + nbatches - 1) / nbatches;
    res.nbatches = nbatches;
    res.bmax = bmax;

    double* d_pia = has_a ? dev.arena().alloc<double>(static_cast<i64>(bmax) * nd2) : nullptr;
    double* d_pib = has_b ? dev.arena().alloc<double>(static_cast<i64>(bmax) * nd2) : nullptr;
    const i64 nova = has_a ? (static_cast<i64>(na_act) * nvirta) : 0;
    const i64 novb = has_b ? (static_cast<i64>(nb_act) * nvirtb) : 0;
    double x_min_seen = 1e30;

    auto run_uks_batch = [&](int m0, int bm, bool f32_flag) {
      if (has_vh && vfac.r_v > 0) {
        ArenaScope sc_sx(dev.arena());
        const int rv = vfac.r_v;
        const i64 rv2 = static_cast<i64>(rv) * rv;
        double* d_uh = dev.arena().alloc<double>(static_cast<i64>(bm) * rv2);
        build_sosex_uh_batch(dev, ne, bm, d_pia, d_pib, vfac, f32_flag, ozaki_slices, d_uh);
        const i64 max_m = std::max(static_cast<i64>(vh_a.n_modes) * vh_a.no_act, static_cast<i64>(vh_b.n_modes) * vh_b.no_act);
        double* d_tklv_all = (max_m > 0) ? dev.arena().alloc<double>(static_cast<i64>(rv) * max_m) : nullptr;
        auto run_spin_sx = [&](const UnpairedVhSpin& vh_s, const double* d_xo64_s, const float* d_xo32_s,
                               const double* d_xv64_s, const float* d_xv32_s, const double* d_eo_s,
                               const double* d_ev_s) {
          if (vh_s.n_modes <= 0) return;
          for (int b = 0; b < bm; ++b) {
            const double wf = weights[m0 + b] / kTwoPi;
            const double* uh_b = d_uh + static_cast<i64>(b) * rv2;
            for (int k = 0; k < vh_s.n_modes; ++k) {
              project_thc_to_tklv(dev, rv, nmu, vh_s.no_act, vh_s.nv, d_lv_theta, d_xo64_s, d_xo32_s, d_xv64_s,
                                  d_xv32_s, d_eo_s, d_ev_s, vh_s.d_u_vh + static_cast<i64>(k) * vh_s.nv, omegas[m0 + b],
                                  d_tklv_all + static_cast<i64>(k) * vh_s.no_act * rv);
            }
            accum_sosex_from_tklv_all(dev, rv, vh_s.no_act, vh_s.n_modes, wf, uh_b, d_tklv_all, vh_s.h_kres_T.data(),
                                      res.ec_sosex);
          }
        };
        run_spin_sx(vh_a, d_xoa64, d_xoa32, d_xva64, d_xva32, d_eoa, d_eva);
        run_spin_sx(vh_b, d_xob64, d_xob32, d_xvb64, d_xvb32, d_eob, d_evb);
      }
      if (do_mros_ring) {
        const auto t_mr0 = Clock::now();
        eval_mros_ring_batch_uks(dev, ne, bm, d_pia, d_pib, vfac_mr, weights + m0, f32_flag, ozaki_slices, res.ec_os_hi,
                                 res.ec_os_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      } else if (do_mros_ring_diff) {
        dev.sync();
        const auto t_mr0 = Clock::now();
        eval_mros_ring_diff_batch_uks(dev, ne, bm, d_pia, d_pib, vfac_mr, vfac, weights + m0, f32_flag, ozaki_slices,
                                      ec_rd_hi, ec_rd_ss_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      } else if (do_mros_log_rpa) {
        dev.sync();
        const auto t_mr0 = Clock::now();
        eval_mros_log_rpa_batch_uks(dev, ne, bm, d_pia, d_pib, vfac_mr, vfac, mr_beta, mr_eta, weights + m0, f32_flag,
                                    ozaki_slices, res.ec_os_hi, res.ec_os_lo);
        dev.sync();
        t_ring_acc += elapsed_s(t_mr0);
      }
      if (compress_drpa) {
        const auto t0_dr = Clock::now();
        double* d_gtot = has_a ? d_pia : d_pib;
        if (has_a && has_b) {
          parallel_for(dev, static_cast<i64>(bm) * nd2, [=] __device__(i64 q) { d_pia[q] += d_pib[q]; });
        }
        const double d_ec = eval_drpa_cholesky_batch(dev, n_d, bm, d_gtot, weights + m0);
        dys_t.t_drpa += elapsed_s(t0_dr);
        res.ec_drpa += d_ec;
        res.ec_dyson += d_ec;
        x_min_seen = std::min(x_min_seen, 0.0);
      } else if (has_a && has_b) {
        eval_dyson_batch_uks_both(dev, ne, bm, d_pia, d_pib, vfac, d_kaa, d_kbb, d_kab, weights + m0, is_drpa,
                                  nova >= ne, novb >= ne, f32_flag, ozaki_slices, res.ec_drpa, res.ec_dyson,
                                  x_min_seen, &dys_t);
      } else if (has_a) {
        eval_dyson_batch_rks(dev, ne, bm, d_pia, vfac, d_kaa, weights + m0, is_drpa, nova >= ne, f32_flag, ozaki_slices,
                             res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
      } else {
        eval_dyson_batch_rks(dev, ne, bm, d_pib, vfac, d_kbb, weights + m0, is_drpa, novb >= ne, f32_flag, ozaki_slices,
                             res.ec_drpa, res.ec_dyson, x_min_seen, &dys_t);
      }
    };

    if (exact_small_occ) {
      const i64 nmu2 = static_cast<i64>(nmu) * nmu;
      const int max_nv = std::max(has_a ? nvirta : 1, has_b ? nvirtb : 1);
      double* d_chi0 = dev.arena().alloc<double>(nmu2);
      double* d_work_vn = dev.arena().alloc<double>(static_cast<i64>(max_nv) * nmu);
      double* d_tmp_am = dev.arena().alloc<double>(static_cast<i64>(n_d) * nmu);
      for (int m0 = 0; m0 < nomega; m0 += bmax) {
        const int bm = std::min(bmax, nomega - m0);
        const auto t0_p = Clock::now();
        for (int b = 0; b < bm; ++b) {
          if (has_a) {
            dev.zero(d_chi0, static_cast<std::size_t>(nmu2) * sizeof(double));
            accum_thc_chi0_direct(dev, d_xoa64, d_xva64, d_eoa, d_eva, na_act, nvirta, nmu, omegas[m0 + b], 1.0,
                                  d_work_vn, d_chi0);
            gemm_f64(dev, 'N', 'N', n_d, nmu, nmu, 1.0, d_tsub64, n_d, d_chi0, nmu, 0.0, d_tmp_am, n_d);
            gemm_f64(dev, 'N', 'T', n_d, n_d, nmu, 1.0, d_tmp_am, n_d, d_tsub64, n_d, 0.0, d_pia + b * nd2, n_d);
          }
          if (has_b) {
            dev.zero(d_chi0, static_cast<std::size_t>(nmu2) * sizeof(double));
            accum_thc_chi0_direct(dev, d_xob64, d_xvb64, d_eob, d_evb, nb_act, nvirtb, nmu, omegas[m0 + b], 1.0,
                                  d_work_vn, d_chi0);
            gemm_f64(dev, 'N', 'N', n_d, nmu, nmu, 1.0, d_tsub64, n_d, d_chi0, nmu, 0.0, d_tmp_am, n_d);
            gemm_f64(dev, 'N', 'T', n_d, n_d, nmu, 1.0, d_tmp_am, n_d, d_tsub64, n_d, 0.0, d_pib + b * nd2, n_d);
          }
        }
        dev.sync();
        res.t_pi0 += elapsed_s(t0_p);
        run_uks_batch(m0, bm, false);
      }
    } else if (use_host_pi0) {
      for (int m0 = 0; m0 < nomega; m0 += bmax) {
        const int bm = std::min(bmax, nomega - m0);
        const auto t0_p = Clock::now();
        if (has_a) {
          dev.upload(d_pia, h_pia_all.data() + static_cast<std::size_t>(m0) * nd2,
                     static_cast<std::size_t>(bm) * static_cast<std::size_t>(nd2) * sizeof(double));
        }
        if (has_b) {
          dev.upload(d_pib, h_pib_all.data() + static_cast<std::size_t>(m0) * nd2,
                     static_cast<std::size_t>(bm) * static_cast<std::size_t>(nd2) * sizeof(double));
        }
        dev.sync();
        res.t_pi0 += elapsed_s(t0_p);
        run_uks_batch(m0, bm, use_f32);
      }
    } else {
      for (int m0 = 0; m0 < nomega; m0 += bmax) {
        const int bm = std::min(bmax, nomega - m0);
        const auto t0_p = Clock::now();
        if (has_a) {
          if (use_f32) {
            build_thc_pi0_batch<float>(dev, n_d, nmu, d_tsub32, d_xoa32, d_xva32, d_eoa, d_eva, na_act, nvirta, ga.mu_f,
                                       1.0, st, m0, bm, d_pia, ozaki_slices);
          } else {
            build_thc_pi0_batch<double>(dev, n_d, nmu, d_tsub64, d_xoa64, d_xva64, d_eoa, d_eva, na_act, nvirta,
                                        ga.mu_f, 1.0, st, m0, bm, d_pia, ozaki_slices);
          }
        }
        if (has_b) {
          if (use_f32) {
            build_thc_pi0_batch<float>(dev, n_d, nmu, d_tsub32, d_xob32, d_xvb32, d_eob, d_evb, nb_act, nvirtb, gb.mu_f,
                                       1.0, st, m0, bm, d_pib, ozaki_slices);
          } else {
            build_thc_pi0_batch<double>(dev, n_d, nmu, d_tsub64, d_xob64, d_xvb64, d_eob, d_evb, nb_act, nvirtb,
                                        gb.mu_f, 1.0, st, m0, bm, d_pib, ozaki_slices);
          }
        }
        dev.sync();
        res.t_pi0 += elapsed_s(t0_p);
        run_uks_batch(m0, bm, use_f32);
      }
    }
    res.x_min = (x_min_seen < 1e29) ? x_min_seen : 0.0;
  }
  dev.sync();
  res.t_dyson = std::max(0.0, elapsed_s(t0_dys) - t_ring_acc);
  res.t_pi0_factor = dys_t.t_pi0_factor;
  res.t_x_build = dys_t.t_x_build;
  res.t_syevd = dys_t.t_syevd;
  res.t_trace = dys_t.t_trace;
  res.t_drpa = dys_t.t_drpa;
  res.arena_hw_dyson = dev.arena().high_water();
  if (do_mros_ring || do_mros_log_rpa) {
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  } else if (do_mros_ring_diff) {
    res.ec_os_hi = ec_rd_hi;
    res.ec_os_lo = res.ec_drpa - ec_rd_ss_lo;
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    res.t_mros = t_ring_acc;
  }

  // 4. Strict O(N^3) UKS VarPro Laplace sigma^2-MR,OS-MP2 (identically 0 if either spin has 0 electrons!).
  dev.arena().reset_high_water();
  if (do_mros_diff) {
    const auto t0_mr = Clock::now();
    if (use_f32) {
      compute_mros_thc_varpro<float>(dev, ne, nmu, false, d_xoa32, d_xva32, d_eoa, d_eva, na_act, nvirta, ga.mu_f,
                                     d_xob32, d_xvb32, d_eob, d_evb, nb_act, nvirtb, gb.mu_f, d_v_lo, d_v_hi, d_theta64,
                                     sigma2, ozaki_slices, res.ec_os_lo, res.ec_os_hi);
    } else {
      compute_mros_thc_varpro<double>(dev, ne, nmu, false, d_xoa64, d_xva64, d_eoa, d_eva, na_act, nvirta, ga.mu_f,
                                      d_xob64, d_xvb64, d_eob, d_evb, nb_act, nvirtb, gb.mu_f, d_v_lo, d_v_hi,
                                      d_theta64, sigma2, ozaki_slices, res.ec_os_lo, res.ec_os_hi);
    }
    res.ec_mr_os = res.ec_os_hi - res.ec_os_lo;
    dev.sync();
    res.t_mros = elapsed_s(t0_mr);
  }
  res.arena_hw_mros = dev.arena().high_water();
  dev.arena().restore_high_water(
      std::max({hw_outer, res.arena_hw_grid, res.arena_hw_bia, res.arena_hw_dyson, res.arena_hw_mros}));
  return res;
}

namespace {

// Exact analytical value + first derivatives of Becke-Edgecombe C^2 iso-orbital indicator w_iso(rho_s, sigma_s, tau_s)
// matching w_iso_beta_eval in xc_sr_v7.hpp (zero kink at beta=0 and beta=0.5 since dw/dbeta = -12 t (1-t)).
LDFT_HD inline void w_iso_beta_val_deriv(double rho_s, double sigma_s, double tau_s, double& w_out, double& dw_drho,
                                         double& dw_dsig, double& dw_dtau) {
  dw_drho = 0.0;
  dw_dsig = 0.0;
  dw_dtau = 0.0;
  if (rho_s <= 1e-14) {
    w_out = 1.0;
    return;
  }
  constexpr double kTauUegS = 0.3 * 15.192666241151988;  // 0.3 * (6 pi^2)^(2/3)
  const double tau_w = (sigma_s > 0.0) ? (sigma_s / (8.0 * rho_s)) : 0.0;
  const double tau_eff = (tau_s > tau_w) ? tau_s : tau_w;
  const double r13 = cbrt(rho_s);
  const double tau_ueg = kTauUegS * rho_s * r13 * r13;
  const double denom = tau_eff + tau_ueg;
  if (denom <= 1e-30) {
    w_out = 1.0;
    return;
  }
  const double beta = (tau_eff - tau_w) / denom;
  if (beta <= 0.0) {
    w_out = 1.0;
    return;
  }
  if (beta >= 0.5) {
    w_out = 0.0;
    return;
  }
  const double t = 2.0 * beta;
  w_out = 1.0 - t * t * (3.0 - 2.0 * t);
  if (tau_s > tau_w) {
    const double dw_dbeta = -12.0 * t * (1.0 - t);
    const double inv_den = 1.0 / denom;
    dw_dtau = dw_dbeta * (1.0 - beta) * inv_den;
    dw_dsig = (sigma_s > 0.0) ? (dw_dbeta * (-1.0 / (8.0 * rho_s)) * inv_den) : 0.0;
    dw_drho = dw_dbeta * (tau_w - (5.0 / 3.0) * beta * tau_ueg) / (rho_s * denom);
  }
}

// Evaluate v_LR(r) = erf(omega * r) / r and dvr = (d v_LR / dr) / r without cancellation near r = 0.
LDFT_HD inline void v_lr_and_dvr(double r2, double omega, double& v_lr, double& dvr) {
  const double omega2 = omega * omega;
  const double u = omega2 * r2;
  if (u < 1.0e-4) {
    v_lr = kTwoOverSqrtPi * omega * (1.0 - u * ((1.0 / 3.0) - u * (0.1 - u * ((1.0 / 42.0) - u / 216.0))));
    dvr = (2.0 * kTwoOverSqrtPi) * omega * omega2 *
          (-(1.0 / 3.0) + u * (0.2 - u * ((1.0 / 14.0) - u * ((1.0 / 54.0) - u / 264.0))));
  } else {
    const double r = sqrt(r2);
    v_lr = erf(omega * r) / r;
    dvr = (kTwoOverSqrtPi * omega * exp(-u) - v_lr) / r2;
  }
}

// Evaluate spherical basis values, 1st derivatives (4*ng x nsph), and 2nd derivatives (6*ng x nsph: xx,xy,xz,yy,yz,zz)
// on a flat point array pts (ng x 4) for arbitrary angular momentum l (Johnson, Gill & Pople, JCP 98, 5612 (1993)).
void eval_basis_val_grad_hess(Device& dev, const GtoDf::DevBasis& b, const int* d_sph_off, bool cartesian,
                              const double* pts, int ng, double* out_phi4, double* out_hes6) {
  const Shell* sh = b.shells;
  const double* ex = b.exps;
  const double* cf = b.coefs;
  const double* c2s = b.c2s;
  const int nc_all = b.ncart;
  const int nsh = b.nshell;
  const i64 ld4 = 4LL * ng;
  const i64 ld6 = 6LL * ng;
  parallel_for(dev, static_cast<i64>(ng) * nsh, [=] __device__(i64 idx) {
    const int g = static_cast<int>(idx % ng);
    const int s = static_cast<int>(idx / ng);
    const Shell S = sh[s];
    const double d[3] = {pts[4LL * g] - S.center[0], pts[4LL * g + 1] - S.center[1], pts[4LL * g + 2] - S.center[2]};
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    double R = 0.0, D = 0.0, F = 0.0;
    for (int p = 0; p < S.nprim; ++p) {
      const double a = ex[S.prim + p], ar2 = a * r2;
      if (ar2 > 60.0) continue;
      const double t = cf[S.prim + p] * exp(-ar2);
      R += t;
      D -= 2.0 * a * t;
      F += 4.0 * a * a * t;
    }
    R *= S.fac;
    D *= S.fac;
    F *= S.fac;
    const int l = S.l;
    const int nc = (l + 1) * (l + 2) / 2;
    const int nsp = cartesian ? nc : (2 * l + 1);
    const int s0 = d_sph_off[s];
    if (R == 0.0 && D == 0.0 && F == 0.0) {
      for (int j = 0; j < nsp; ++j) {
        double* o4 = out_phi4 + static_cast<i64>(s0 + j) * ld4 + g;
        for (int c = 0; c < 4; ++c) o4[static_cast<i64>(c) * ng] = 0.0;
        if (out_hes6) {
          double* o6 = out_hes6 + static_cast<i64>(s0 + j) * ld6 + g;
          for (int c = 0; c < 6; ++c) o6[static_cast<i64>(c) * ng] = 0.0;
        }
      }
      return;
    }
    constexpr int width = 3;
    for (int j0 = 0; j0 < nsp; j0 += width) {
      double v[width][10] = {};
      int m = 0;
      for (int ii = l; ii >= 0; --ii)
        for (int jj = l - ii; jj >= 0; --jj, ++m) {
          const int pw[3] = {ii, jj, l - ii - jj};
          double p[3], q[3], h[3];
          for (int x = 0; x < 3; ++x) {
            p[x] = 1.0;
            q[x] = 0.0;
            h[x] = 0.0;
            for (int t = 0; t < pw[x]; ++t) {
              h[x] = h[x] * d[x] + 2.0 * q[x];
              q[x] = q[x] * d[x] + p[x];
              p[x] *= d[x];
            }
          }
          const double mono = p[0] * p[1] * p[2];
          const double gm[3] = {q[0] * p[1] * p[2], p[0] * q[1] * p[2], p[0] * p[1] * q[2]};
          double cval[10];
          cval[0] = mono * R;
          cval[1] = gm[0] * R + mono * D * d[0];
          cval[2] = gm[1] * R + mono * D * d[1];
          cval[3] = gm[2] * R + mono * D * d[2];
          if (out_hes6) {
            int o = 4;
            for (int x = 0; x < 3; ++x)
              for (int y = x; y < 3; ++y, ++o) {
                double mxy;
                if (x == y) {
                  mxy = h[x] * p[(x + 1) % 3] * p[(x + 2) % 3];
                } else {
                  const int z = 3 - x - y;
                  mxy = q[x] * q[y] * p[z];
                }
                cval[o] = mxy * R + (gm[x] * d[y] + gm[y] * d[x]) * D + mono * (F * d[x] * d[y] + (x == y ? D : 0.0));
              }
          }
          const double* row = c2s + static_cast<i64>(s0 + j0) * nc_all + S.cart + m;
#pragma unroll
          for (int j = 0; j < width; ++j) {
            if (j0 + j >= nsp) continue;
            const double t = row[static_cast<i64>(j) * nc_all];
            v[j][0] += t * cval[0];
            v[j][1] += t * cval[1];
            v[j][2] += t * cval[2];
            v[j][3] += t * cval[3];
            if (out_hes6) {
              v[j][4] += t * cval[4];
              v[j][5] += t * cval[5];
              v[j][6] += t * cval[6];
              v[j][7] += t * cval[7];
              v[j][8] += t * cval[8];
              v[j][9] += t * cval[9];
            }
          }
        }
#pragma unroll
      for (int j = 0; j < width; ++j) {
        if (j0 + j >= nsp) continue;
        double* o4 = out_phi4 + static_cast<i64>(s0 + j0 + j) * ld4 + g;
        o4[0] = v[j][0];
        o4[ng] = v[j][1];
        o4[2LL * ng] = v[j][2];
        o4[3LL * ng] = v[j][3];
        if (out_hes6) {
          double* o6 = out_hes6 + static_cast<i64>(s0 + j0 + j) * ld6 + g;
          for (int c = 0; c < 6; ++c) o6[static_cast<i64>(c) * ng] = v[j][4 + c];
        }
      }
    }
  });
}

// Spatially reorder active PGG grid points into <=k_blk leaves via exact grid_chunks bisection.
std::vector<std::pair<int, int>> sort_active_pgg_tiles(const double* points, std::vector<int>& h_act, int k_blk) {
  const int n_act = static_cast<int>(h_act.size());
  if (n_act <= k_blk) return {{0, n_act}};
  std::vector<double> h_pts_act(4ULL * static_cast<std::size_t>(n_act));
  for (int i = 0; i < n_act; ++i) {
    const int g = h_act[i];
    h_pts_act[4LL * i + 0] = points[4LL * g + 0];
    h_pts_act[4LL * i + 1] = points[4LL * g + 1];
    h_pts_act[4LL * i + 2] = points[4LL * g + 2];
    h_pts_act[4LL * i + 3] = points[4LL * g + 3];
  }
  std::vector<int> ord(n_act);
  auto leaves = grid_chunks(n_act, 1, k_blk, h_pts_act.data(), ord.data());
  std::vector<int> h_sorted(n_act);
  for (int i = 0; i < n_act; ++i) h_sorted[i] = h_act[ord[i]];
  h_act.swap(h_sorted);
  return leaves;
}

// Exact zero-approximation tile-pair screen for PGG adjoints:
// S_t = Phi_tilde[t]^T @ Phi_tilde[t] (nocc x nocc) => T_gram[ti, tj] = Tr(S_ti S_tj) = sum_{i in ti, j in tj} gamma_{ij}^2.
// Since every gamma_{ij}^2 >= 0, T_gram[ti, tj] <= 0.9e-15 mathematically guarantees gamma_{ij}^2 < 1e-15 for every
// point pair in (ti, tj), matching the pointwise g2 <= 1e-15 screen bit-for-bit.
std::vector<char> build_pgg_tile_gram_skip(Device& dev, const double* d_phi_tilde, int n_act, int nocc_full,
                                           const std::vector<std::pair<int, int>>& tiles) {
  const int ntiles = static_cast<int>(tiles.size());
  std::vector<char> skip(static_cast<std::size_t>(ntiles) * ntiles, 0);
  if (ntiles <= 2 || nocc_full <= 0) return skip;
  const i64 m_occ2 = static_cast<i64>(nocc_full) * nocc_full;
  const std::size_t need_bytes =
      (static_cast<std::size_t>(m_occ2) * ntiles + static_cast<std::size_t>(ntiles) * ntiles) * sizeof(double);
  auto& ar = dev.arena();
  if (need_bytes > (128ULL << 20) || need_bytes + (32ULL << 20) >= ar.capacity() - ar.used()) return skip;
  ArenaScope sc(ar);
  double* d_s_all = ar.alloc<double>(m_occ2 * ntiles);
  double* d_tgram = ar.alloc<double>(static_cast<i64>(ntiles) * ntiles);
  for (int t = 0; t < ntiles; ++t) {
    const int i0 = tiles[t].first;
    const int ni = tiles[t].second - i0;
    gemm_f64(dev, 'T', 'N', nocc_full, nocc_full, ni, 1.0, d_phi_tilde + i0, n_act, d_phi_tilde + i0, n_act, 0.0,
             d_s_all + static_cast<i64>(t) * m_occ2, nocc_full);
  }
  gemm_f64(dev, 'T', 'N', ntiles, ntiles, static_cast<int>(m_occ2), 1.0, d_s_all, static_cast<int>(m_occ2), d_s_all,
           static_cast<int>(m_occ2), 0.0, d_tgram, ntiles);
  std::vector<double> h_tgram(static_cast<std::size_t>(ntiles) * ntiles);
  dev.download(h_tgram.data(), d_tgram, h_tgram.size() * sizeof(double));
  for (int tj = 0; tj < ntiles; ++tj) {
    for (int ti = 0; ti < ntiles; ++ti) {
      if (h_tgram[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles] <= 0.9e-15) {
        skip[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles] = 1;
      }
    }
  }
  return skip;
}

}  // namespace

void pgg_grad_rks(const GtoDf& df_j, const double* co_full, int nocc_full, const double* points, int npoints,
                  const int* owner, const double* vol, int natm, const double* atoms, const int* ao_atom,
                  const int* aux_atom, const double* radii_a, double omega_lo, int fxc_mode, double pgg_rho_cut,
                  const double* g_k_aux, double* v_pgg_ao, double* grad_atoms) {
  const int nao = df_j.nao();
  const int ne = df_j.naux();
  const int nr = df_j.naux_raw();
  if (v_pgg_ao && nao > 0 && nocc_full > 0) {
    std::memset(v_pgg_ao, 0, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  }
  if (grad_atoms && natm > 0) {
    std::memset(grad_atoms, 0, static_cast<std::size_t>(3 * natm) * sizeof(double));
  }
  if ((!v_pgg_ao && !grad_atoms) || fxc_mode == kDysonDrpa || nocc_full <= 1 || npoints <= 0 || ne <= 0 || nr <= 0) {
    return;
  }
  LDFT_REQUIRE(fxc_mode == kDysonIsoPgg || fxc_mode == kDysonFullPgg,
               "pgg_grad_rks: supports flagship kDysonIsoPgg (0) and kDysonFullPgg (1), got fxc_mode=" << fxc_mode);
  LDFT_REQUIRE(co_full != nullptr && points != nullptr && g_k_aux != nullptr, "pgg_grad_rks: null required pointer");
  const bool need_nuc = (grad_atoms != nullptr);
  if (need_nuc) {
    LDFT_REQUIRE(owner != nullptr && vol != nullptr && atoms != nullptr && ao_atom != nullptr &&
                     aux_atom != nullptr && radii_a != nullptr && natm > 0,
                 "pgg_grad_rks: null nuclear-gradient grid/atom metadata");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const double* d_wt = df_j.fitting_w();
  LDFT_REQUIRE(d_wt != nullptr, "pgg_grad_rks: df_j must be built before calling pgg_grad_rks");

  ArenaScope sc_top(dev.arena());
  auto& ar = dev.arena();

  // 1. Upload G_K (ne x ne) and form symmetric G_raw = W @ G_K^sym @ W^T (nr x nr).
  double* d_graw = ar.alloc<double>(static_cast<i64>(nr) * nr);
  {
    ArenaScope sc_g(ar);
    double* d_gk = ar.alloc<double>(static_cast<i64>(ne) * ne);
    double* d_tmp = ar.alloc<double>(static_cast<i64>(nr) * ne);
    dev.upload(d_gk, g_k_aux, static_cast<std::size_t>(ne) * ne * sizeof(double));
    symmetrize_inplace(dev, ne, d_gk);
    gemm_f64(dev, 'N', 'N', nr, ne, ne, 1.0, d_wt, nr, d_gk, ne, 0.0, d_tmp, nr);
    gemm_f64(dev, 'N', 'T', nr, nr, ne, 1.0, d_tmp, nr, d_wt, nr, 0.0, d_graw, nr);
    symmetrize_inplace(dev, nr, d_graw);
  }

  double* d_co_full = ar.alloc<double>(static_cast<i64>(nao) * nocc_full);
  dev.upload(d_co_full, co_full, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  double* d_pts_full = ar.alloc<double>(4LL * npoints);
  dev.upload(d_pts_full, points, static_cast<std::size_t>(4LL * npoints) * sizeof(double));

  bool orb_cart = false, aux_cart = false;
  const std::vector<int> h_orb_sph = shell_sph_offsets(df_j.orbital_host(), orb_cart);
  const std::vector<int> h_aux_sph = shell_sph_offsets(df_j.auxiliary_host(), aux_cart);
  int* d_orb_sph = ar.alloc<int>(static_cast<i64>(h_orb_sph.size()));
  int* d_aux_sph = ar.alloc<int>(static_cast<i64>(h_aux_sph.size()));
  dev.upload(d_orb_sph, h_orb_sph.data(), h_orb_sph.size() * sizeof(int));
  dev.upload(d_aux_sph, h_aux_sph.data(), h_aux_sph.size() * sizeof(int));

  // 2. Pass 1: evaluate ground-state phi_o, rho_s, w_eff on full grid & filter active points matching FP64 energy.
  double* d_phi_full = ar.alloc<double>(static_cast<i64>(npoints) * nocc_full);
  double* d_rho_full = ar.alloc<double>(npoints);
  double* d_wiso_full = ar.alloc<double>(npoints);
  build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts_full, npoints, d_co_full, nocc_full,
                  d_phi_full, d_rho_full, d_wiso_full, nullptr, /*ozaki_slices=*/0);
  const bool is_full_pgg = (fxc_mode == kDysonFullPgg);
  if (is_full_pgg) {
    parallel_for(dev, npoints, [=] __device__(i64 g) { d_wiso_full[g] = 1.0; });
  }
  if (pgg_rho_cut > 0.0) {
    const double rc2 = pgg_rho_cut * pgg_rho_cut;
    parallel_for(dev, npoints, [=] __device__(i64 g) {
      const double r = d_rho_full[g];
      const double r2 = r * r;
      d_wiso_full[g] *= (r2 > 0.0) ? (r2 / (r2 + rc2)) : 0.0;
    });
  }

  std::vector<double> h_rho(npoints), h_weff(npoints);
  dev.download(h_rho.data(), d_rho_full, static_cast<std::size_t>(npoints) * sizeof(double));
  dev.download(h_weff.data(), d_wiso_full, static_cast<std::size_t>(npoints) * sizeof(double));
  std::vector<int> h_act;
  h_act.reserve(npoints);
  for (int g = 0; g < npoints; ++g) {
    if (h_rho[g] > 1e-13 && h_weff[g] > 1e-12) h_act.push_back(g);
  }
  const int n_act = static_cast<int>(h_act.size());
  if (n_act == 0) return;
  constexpr int kPggBlk = 512;
  const auto pgg_tiles = sort_active_pgg_tiles(points, h_act, kPggBlk);

  int* d_act = ar.alloc<int>(n_act);
  dev.upload(d_act, h_act.data(), static_cast<std::size_t>(n_act) * sizeof(int));
  double* d_pts_a = ar.alloc<double>(4LL * n_act);
  double* d_rho_a = ar.alloc<double>(n_act);
  double* d_weff_a = ar.alloc<double>(n_act);
  double* d_phi_tilde = ar.alloc<double>(static_cast<i64>(n_act) * nocc_full);
  parallel_for(dev, n_act, [=] __device__(i64 i) {
    const int g = d_act[i];
    d_pts_a[4LL * i + 0] = d_pts_full[4LL * g + 0];
    d_pts_a[4LL * i + 1] = d_pts_full[4LL * g + 1];
    d_pts_a[4LL * i + 2] = d_pts_full[4LL * g + 2];
    d_pts_a[4LL * i + 3] = d_pts_full[4LL * g + 3];
    d_rho_a[i] = d_rho_full[g];
    d_weff_a[i] = d_wiso_full[g];
  });
  parallel_for(dev, static_cast<i64>(n_act) * nocc_full, [=] __device__(i64 idx) {
    const int i = static_cast<int>(idx % n_act);
    const int m = static_cast<int>(idx / n_act);
    const int g = d_act[i];
    const double r = d_rho_a[i];
    const double w = d_weff_a[i];
    d_phi_tilde[idx] = (r > 1e-16 && w > 0.0) ? (d_phi_full[g + static_cast<i64>(m) * npoints] * sqrt(w / r)) : 0.0;
  });

  // Upload nuclear metadata when nuclear gradient is requested
  int* d_own_full = nullptr;
  int* d_own_act = nullptr;
  double* d_vol_full = nullptr;
  int* d_ao_atom = nullptr;
  int* d_aux_atom = nullptr;
  double* d_gacc = nullptr;
  if (need_nuc) {
    d_own_full = ar.alloc<int>(npoints);
    d_own_act = ar.alloc<int>(n_act);
    d_vol_full = ar.alloc<double>(npoints);
    d_ao_atom = ar.alloc<int>(nao);
    d_aux_atom = ar.alloc<int>(nr);
    d_gacc = ar.alloc_zero<double>(3LL * natm);
    dev.upload(d_own_full, owner, static_cast<std::size_t>(npoints) * sizeof(int));
    dev.upload(d_vol_full, vol, static_cast<std::size_t>(npoints) * sizeof(double));
    dev.upload(d_ao_atom, ao_atom, static_cast<std::size_t>(nao) * sizeof(int));
    dev.upload(d_aux_atom, aux_atom, static_cast<std::size_t>(nr) * sizeof(int));
    parallel_for(dev, n_act, [=] __device__(i64 i) { d_own_act[i] = d_own_full[d_act[i]]; });
  }

  // 3. Pass 2: Pairwise tiled O(n_act^2) adjoint contraction computing:
  //      - d_phi_tilde_bar (n_act x nocc_full): dL / d(phi_tilde)
  //      - (if need_nuc) d_f_becke_a (n_act): dL / dw_i
  //      - (if need_nuc) d_grad_pts (3 * n_act): pairwise v_LR moving-point force
  //      - (if need_nuc) aux basis gradient via U_{i,P} = dL / d(chi_P(r_i))
  double* d_phi_tilde_bar = ar.alloc_zero<double>(static_cast<i64>(n_act) * nocc_full);
  double* d_f_becke_a = need_nuc ? ar.alloc_zero<double>(n_act) : nullptr;
  double* d_grad_pts = need_nuc ? ar.alloc_zero<double>(3LL * n_act) : nullptr;

  auto accum_aux_basis_grad = [&](int i0, int n_rows, const double* d_u_slab) {
    ArenaScope sc_ag(ar);
    const int blk_a = std::min(n_rows, 2048);
    double* d_chi4 = ar.alloc<double>(4LL * blk_a * nr);
    for (int off = 0; off < n_rows; off += blk_a) {
      const int nb = std::min(blk_a, n_rows - off);
      eval_basis_val_grad(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts_a + 4LL * (i0 + off), nb, d_chi4);
      const i64 ld4 = 4LL * nb;
      parallel_for(dev, static_cast<i64>(nb) * nr, [=] __device__(i64 idx) {
        const int loc = static_cast<int>(idx % nb);
        const int p = static_cast<int>(idx / nb);
        const double uval = d_u_slab[(off + loc) + static_cast<i64>(p) * n_rows];
        if (uval == 0.0) return;
        const double* col = d_chi4 + static_cast<i64>(p) * ld4 + loc;
        const double tx = uval * col[nb];
        const double ty = uval * col[2LL * nb];
        const double tz = uval * col[3LL * nb];
        const int at_p = d_aux_atom[p];
        const int at_g = d_own_act[i0 + off + loc];
        atomicAdd(&d_gacc[3 * at_p + 0], -tx);
        atomicAdd(&d_gacc[3 * at_p + 1], -ty);
        atomicAdd(&d_gacc[3 * at_p + 2], -tz);
        if (at_g >= 0) {
          atomicAdd(&d_gacc[3 * at_g + 0], +tx);
          atomicAdd(&d_gacc[3 * at_g + 1], +ty);
          atomicAdd(&d_gacc[3 * at_g + 2], +tz);
        }
      });
    }
  };

  {
    ArenaScope sc_pair(ar);
    const int ntiles = static_cast<int>(pgg_tiles.size());
    const auto tile_skip = build_pgg_tile_gram_skip(dev, d_phi_tilde, n_act, nocc_full, pgg_tiles);
    double* d_gam = ar.alloc<double>(static_cast<i64>(kPggBlk) * kPggBlk);
    double* d_mij = ar.alloc<double>(static_cast<i64>(kPggBlk) * kPggBlk);
    double* d_ku = need_nuc ? ar.alloc<double>(static_cast<i64>(kPggBlk) * kPggBlk) : nullptr;
    double* d_bphi = ar.alloc<double>(static_cast<i64>(kPggBlk) * kPggBlk);

    const std::size_t free_p = ar.capacity() - ar.used();
    const int n_mat_full = need_nuc ? 3 : 2;
    const std::size_t full_chi_bytes = static_cast<std::size_t>(n_mat_full) * static_cast<std::size_t>(n_act) * nr * sizeof(double);
    const bool resident_chi = (full_chi_bytes + (128ULL << 20) < free_p);

    auto build_chi_h_range = [&](int row0, int n_rows, double* dst_chi, double* dst_h) {
      ArenaScope sc_ch(ar);
      const int b_ev = std::min(n_rows, 4096);
      double* d_tmp = ar.alloc<double>(static_cast<i64>(b_ev) * nr);
      for (int off = 0; off < n_rows; off += b_ev) {
        const int nb = std::min(b_ev, n_rows - off);
        eval_basis_val(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts_a + 4LL * (row0 + off), nb, d_tmp,
                       /*scale_by_w=*/false);
        parallel_for(dev, static_cast<i64>(nb) * nr, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          const int p = static_cast<int>(idx / nb);
          dst_chi[(off + g) + static_cast<i64>(p) * n_rows] = d_tmp[idx];
        });
      }
      gemm_f64(dev, 'N', 'N', n_rows, nr, nr, 1.0, dst_chi, n_rows, d_graw, nr, 0.0, dst_h, n_rows);
    };

    auto process_tile_pair = [&](int i0, int ni, int gi_base, int n_si, const double* chi_si, const double* h_si,
                                 double* u_si, int j0, int nj, int gj_base, int n_sj, const double* chi_sj,
                                 const double* h_sj, double* u_sj, bool diag_tile) {
      // 1) gam_ij = phi_tilde[ti] @ phi_tilde[tj]^T (ni x nj)
      gemm_f64(dev, 'N', 'T', ni, nj, nocc_full, 1.0, d_phi_tilde + i0, n_act, d_phi_tilde + j0, n_act, 0.0, d_gam, ni);
      // 2) M_ij = chi[ti] @ H[tj]^T (ni x nj)
      gemm_f64(dev, 'N', 'T', ni, nj, nr, 1.0, chi_si + (i0 - gi_base), n_si, h_sj + (j0 - gj_base), n_sj, 0.0, d_mij,
               ni);
      // 3) Elementwise kernel filling d_bphi, d_ku, d_f_becke_a, d_grad_pts
      const i64 n_elem = static_cast<i64>(ni) * nj;
      parallel_for(dev, n_elem, [=] __device__(i64 idx) {
        const int li = static_cast<int>(idx % ni);
        const int lj = static_cast<int>(idx / ni);
        const int gi = i0 + li;
        const int gj = j0 + lj;
        const double gval = d_gam[idx];
        const double g2 = gval * gval;
        if (g2 <= 1e-15) {
          d_bphi[idx] = 0.0;
          if (need_nuc) d_ku[idx] = 0.0;
          return;
        }
        const double dx = d_pts_a[4LL * gi + 0] - d_pts_a[4LL * gj + 0];
        const double dy = d_pts_a[4LL * gi + 1] - d_pts_a[4LL * gj + 1];
        const double dz = d_pts_a[4LL * gi + 2] - d_pts_a[4LL * gj + 2];
        const double wi = d_pts_a[4LL * gi + 3];
        const double wj = d_pts_a[4LL * gj + 3];
        const double r2 = dx * dx + dy * dy + dz * dz;
        double v_lr, dvr;
        v_lr_and_dvr(r2, omega_lo, v_lr, dvr);
        const double mij = d_mij[idx];
        const double wiwj = wi * wj;
        d_bphi[idx] = -2.0 * wiwj * mij * v_lr * gval;
        if (need_nuc) {
          d_ku[idx] = -wiwj * g2 * v_lr;
          const double mv = mij * g2 * v_lr;
          atomicAdd(&d_f_becke_a[gi], -wj * mv);
          const double cv = -wiwj * mij * g2 * dvr;
          atomicAdd(&d_grad_pts[3LL * gi + 0], cv * dx);
          atomicAdd(&d_grad_pts[3LL * gi + 1], cv * dy);
          atomicAdd(&d_grad_pts[3LL * gi + 2], cv * dz);
          if (!diag_tile) {
            atomicAdd(&d_f_becke_a[gj], -wi * mv);
            atomicAdd(&d_grad_pts[3LL * gj + 0], -cv * dx);
            atomicAdd(&d_grad_pts[3LL * gj + 1], -cv * dy);
            atomicAdd(&d_grad_pts[3LL * gj + 2], -cv * dz);
          }
        }
      });
      // 4) Contract d_bphi into d_phi_tilde_bar and d_ku into U
      gemm_f64(dev, 'N', 'N', ni, nocc_full, nj, 1.0, d_bphi, ni, d_phi_tilde + j0, n_act, 1.0, d_phi_tilde_bar + i0,
               n_act);
      if (!diag_tile) {
        gemm_f64(dev, 'T', 'N', nj, nocc_full, ni, 1.0, d_bphi, ni, d_phi_tilde + i0, n_act, 1.0, d_phi_tilde_bar + j0,
                 n_act);
      }
      if (need_nuc) {
        gemm_f64(dev, 'N', 'N', ni, nr, nj, 1.0, d_ku, ni, h_sj + (j0 - gj_base), n_sj, 1.0, u_si + (i0 - gi_base),
                 n_si);
        if (!diag_tile && u_sj != nullptr) {
          gemm_f64(dev, 'T', 'N', nj, nr, ni, 1.0, d_ku, ni, h_si + (i0 - gi_base), n_si, 1.0, u_sj + (j0 - gj_base),
                   n_sj);
        }
      }
    };

    if (resident_chi) {
      double* d_chi_all = ar.alloc<double>(static_cast<i64>(n_act) * nr);
      double* d_h_all = ar.alloc<double>(static_cast<i64>(n_act) * nr);
      double* d_u_all = need_nuc ? ar.alloc_zero<double>(static_cast<i64>(n_act) * nr) : nullptr;
      build_chi_h_range(0, n_act, d_chi_all, d_h_all);
      for (int ti = 0; ti < ntiles; ++ti) {
        const int i0 = pgg_tiles[ti].first;
        const int ni = pgg_tiles[ti].second - i0;
        for (int tj = ti; tj < ntiles; ++tj) {
          if (tile_skip[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles]) continue;
          const int j0 = pgg_tiles[tj].first;
          const int nj = pgg_tiles[tj].second - j0;
          process_tile_pair(i0, ni, 0, n_act, d_chi_all, d_h_all, d_u_all, j0, nj, 0, n_act, d_chi_all, d_h_all,
                            d_u_all, ti == tj);
        }
      }
      if (need_nuc) accum_aux_basis_grad(0, n_act, d_u_all);
    } else {
      // Memory-safe slab fallback for very large n_act * nr
      const std::size_t rem_s = ar.capacity() - ar.used();
      const std::size_t row_b = static_cast<std::size_t>(need_nuc ? 5 : 4) * nr * sizeof(double);
      const int slab_tiles =
          std::max(1, std::min(ntiles, static_cast<int>(((rem_s / 2) / std::max<std::size_t>(row_b, 1ULL)) / kPggBlk)));
      const int max_srows = std::min(n_act, slab_tiles * kPggBlk);
      double* d_chi_si = ar.alloc<double>(static_cast<i64>(max_srows) * nr);
      double* d_h_si = ar.alloc<double>(static_cast<i64>(max_srows) * nr);
      double* d_u_si = need_nuc ? ar.alloc<double>(static_cast<i64>(max_srows) * nr) : nullptr;
      double* d_chi_sj = ar.alloc<double>(static_cast<i64>(max_srows) * nr);
      double* d_h_sj = ar.alloc<double>(static_cast<i64>(max_srows) * nr);
      for (int si0 = 0; si0 < ntiles; si0 += slab_tiles) {
        const int si1 = std::min(ntiles, si0 + slab_tiles);
        const int gi0 = pgg_tiles[si0].first;
        const int n_si = pgg_tiles[si1 - 1].second - gi0;
        build_chi_h_range(gi0, n_si, d_chi_si, d_h_si);
        if (need_nuc) dev.zero(d_u_si, static_cast<std::size_t>(n_si) * nr * sizeof(double));
        for (int sj0 = 0; sj0 < ntiles; sj0 += slab_tiles) {
          const int sj1 = std::min(ntiles, sj0 + slab_tiles);
          bool slab_active = false;
          for (int ti = si0; ti < si1 && !slab_active; ++ti) {
            for (int tj = sj0; tj < sj1; ++tj) {
              if (!tile_skip[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles]) {
                slab_active = true;
                break;
              }
            }
          }
          if (!slab_active) continue;
          const int gj0 = pgg_tiles[sj0].first;
          const int n_sj = pgg_tiles[sj1 - 1].second - gj0;
          const double* h_j = (sj0 == si0) ? d_h_si : d_h_sj;
          if (sj0 != si0) build_chi_h_range(gj0, n_sj, d_chi_sj, d_h_sj);
          for (int ti = si0; ti < si1; ++ti) {
            const int i0 = pgg_tiles[ti].first;
            const int ni = pgg_tiles[ti].second - i0;
            for (int tj = sj0; tj < sj1; ++tj) {
              if (tile_skip[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles]) continue;
              const int j0 = pgg_tiles[tj].first;
              const int nj = pgg_tiles[tj].second - j0;
              // Full (si, sj) pass for slab fallback: accumulate ONLY into row i (diag_tile=true behavior)
              // so u_si receives all j contributions cleanly and no cross-slab u_sj is needed!
              gemm_f64(dev, 'N', 'T', ni, nj, nocc_full, 1.0, d_phi_tilde + i0, n_act, d_phi_tilde + j0, n_act, 0.0,
                       d_gam, ni);
              gemm_f64(dev, 'N', 'T', ni, nj, nr, 1.0, d_chi_si + (i0 - gi0), n_si, h_j + (j0 - gj0), n_sj, 0.0, d_mij,
                       ni);
              const i64 n_elem = static_cast<i64>(ni) * nj;
              parallel_for(dev, n_elem, [=] __device__(i64 idx) {
                const int li = static_cast<int>(idx % ni);
                const int lj = static_cast<int>(idx / ni);
                const int gi = i0 + li;
                const int gj = j0 + lj;
                const double gval = d_gam[idx];
                const double g2 = gval * gval;
                if (g2 <= 1e-15) {
                  d_bphi[idx] = 0.0;
                  if (need_nuc) d_ku[idx] = 0.0;
                  return;
                }
                const double dx = d_pts_a[4LL * gi + 0] - d_pts_a[4LL * gj + 0];
                const double dy = d_pts_a[4LL * gi + 1] - d_pts_a[4LL * gj + 1];
                const double dz = d_pts_a[4LL * gi + 2] - d_pts_a[4LL * gj + 2];
                const double wi = d_pts_a[4LL * gi + 3];
                const double wj = d_pts_a[4LL * gj + 3];
                const double r2 = dx * dx + dy * dy + dz * dz;
                double v_lr, dvr;
                v_lr_and_dvr(r2, omega_lo, v_lr, dvr);
                const double mij = d_mij[idx];
                const double wiwj = wi * wj;
                d_bphi[idx] = -2.0 * wiwj * mij * v_lr * gval;
                if (need_nuc) {
                  d_ku[idx] = -wiwj * g2 * v_lr;
                  atomicAdd(&d_f_becke_a[gi], -wj * mij * g2 * v_lr);
                  const double cv = -wiwj * mij * g2 * dvr;
                  atomicAdd(&d_grad_pts[3LL * gi + 0], cv * dx);
                  atomicAdd(&d_grad_pts[3LL * gi + 1], cv * dy);
                  atomicAdd(&d_grad_pts[3LL * gi + 2], cv * dz);
                }
              });
              gemm_f64(dev, 'N', 'N', ni, nocc_full, nj, 1.0, d_bphi, ni, d_phi_tilde + j0, n_act, 1.0,
                       d_phi_tilde_bar + i0, n_act);
              if (need_nuc) {
                gemm_f64(dev, 'N', 'N', ni, nr, nj, 1.0, d_ku, ni, h_j + (j0 - gj0), n_sj, 1.0, d_u_si + (i0 - gi0),
                         n_si);
              }
            }
          }
        }
        if (need_nuc) accum_aux_basis_grad(gi0, n_si, d_u_si);
      }
    }
  }

  // 4. Pass 3a (if need_nuc): Scatter Becke weights & pairwise v_LR forces to atoms.
  if (need_nuc) {
    ArenaScope sc_b(ar);
    double* d_f_full = ar.alloc_zero<double>(npoints);
    parallel_for(dev, n_act, [=] __device__(i64 i) {
      d_f_full[d_act[i]] = d_f_becke_a[i];
      const int at_g = d_own_act[i];
      if (at_g >= 0) {
        atomicAdd(&d_gacc[3 * at_g + 0], d_grad_pts[3LL * i + 0]);
        atomicAdd(&d_gacc[3 * at_g + 1], d_grad_pts[3LL * i + 1]);
        atomicAdd(&d_gacc[3 * at_g + 2], d_grad_pts[3LL * i + 2]);
      }
    });
    accum_becke_weight_grad(dev, npoints, d_pts_full, d_own_full, d_vol_full, d_f_full, natm, atoms, radii_a, d_gacc);
  }

  // 5. Pass 3b: Pull back d_phi_tilde_bar through (w_eff, rho_s, grad rho_s, tau_s) into:
  //      - V_pgg_ao (nao x nocc_full): dL_PGG / dC_o
  //      - AO-center (-t) & moving-point (+t) nuclear gradients (if need_nuc).
  double* d_vpgg = v_pgg_ao ? ar.alloc_zero<double>(static_cast<i64>(nao) * nocc_full) : nullptr;
  {
    ArenaScope sc_ao(ar);
    const int blk = std::min(n_act, 1024);
    double* d_ao4 = ar.alloc<double>(4LL * blk * nao);
    double* d_hes6 = need_nuc ? ar.alloc<double>(6LL * blk * nao) : nullptr;
    double* d_mo4 = ar.alloc<double>(4LL * blk * nocc_full);
    double* d_ab4 = ar.alloc<double>(4LL * blk * nocc_full);
    double* d_ab_ao = need_nuc ? ar.alloc<double>(4LL * blk * nao) : nullptr;
    const double rc2 = pgg_rho_cut * pgg_rho_cut;
    const bool has_rc = (pgg_rho_cut > 0.0);

    for (int g0 = 0; g0 < n_act; g0 += blk) {
      const int nb = std::min(blk, n_act - g0);
      eval_basis_val_grad_hess(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts_a + 4LL * g0, nb, d_ao4, d_hes6);
      gemm_f64(dev, 'N', 'N', 4 * nb, nocc_full, nao, 1.0, d_ao4, 4 * nb, d_co_full, nao, 0.0, d_mo4, 4 * nb);

      const i64 ld4 = 4LL * nb;
      parallel_for(dev, nb, [=] __device__(i64 loc) {
        const i64 gi = g0 + loc;
        double rho = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, tau = 0.0, c_dot = 0.0;
        for (int m = 0; m < nocc_full; ++m) {
          const double* col = d_mo4 + static_cast<i64>(m) * ld4 + loc;
          const double p0 = col[0], px = col[nb], py = col[2LL * nb], pz = col[3LL * nb];
          rho += p0 * p0;
          gx += 2.0 * p0 * px;
          gy += 2.0 * p0 * py;
          gz += 2.0 * p0 * pz;
          tau += 0.5 * (px * px + py * py + pz * pz);
          const i64 pidx = gi + static_cast<i64>(m) * n_act;
          c_dot += d_phi_tilde_bar[pidx] * d_phi_tilde[pidx];
        }
        const double sig = gx * gx + gy * gy + gz * gz;
        double w_raw = 1.0, dw_dr = 0.0, dw_ds = 0.0, dw_dt = 0.0;
        if (!is_full_pgg) {
          w_iso_beta_val_deriv(rho, sig, tau, w_raw, dw_dr, dw_ds, dw_dt);
        }
        double s_vac = 1.0, ds_vac = 0.0;
        if (has_rc && rho > 0.0) {
          const double r2 = rho * rho;
          const double den = r2 + rc2;
          s_vac = r2 / den;
          ds_vac = (2.0 * rho * rc2) / (den * den);
        } else if (has_rc) {
          s_vac = 0.0;
        }
        const double w_eff = w_raw * s_vac;
        const double scale_s = (rho > 1e-16 && w_eff > 0.0) ? sqrt(w_eff / rho) : 0.0;
        const double rho_bar_norm = (rho > 1e-16) ? (-0.5 * c_dot / rho) : 0.0;
        const double weff_bar = (w_eff > 1e-30) ? (0.5 * c_dot / w_eff) : 0.0;
        const double rho_bar = rho_bar_norm + weff_bar * (s_vac * dw_dr + w_raw * ds_vac);
        const double sig_bar = weff_bar * s_vac * dw_ds;
        const double gbx = 2.0 * sig_bar * gx;
        const double gby = 2.0 * sig_bar * gy;
        const double gbz = 2.0 * sig_bar * gz;
        const double tau_bar = weff_bar * s_vac * dw_dt;

        for (int m = 0; m < nocc_full; ++m) {
          const double* col = d_mo4 + static_cast<i64>(m) * ld4 + loc;
          const double p0 = col[0], px = col[nb], py = col[2LL * nb], pz = col[3LL * nb];
          const double ptb = d_phi_tilde_bar[gi + static_cast<i64>(m) * n_act];
          double* dst = d_ab4 + static_cast<i64>(m) * ld4 + loc;
          dst[0] = scale_s * ptb + 2.0 * rho_bar * p0 + 2.0 * (gbx * px + gby * py + gbz * pz);
          dst[nb] = 2.0 * gbx * p0 + tau_bar * px;
          dst[2LL * nb] = 2.0 * gby * p0 + tau_bar * py;
          dst[3LL * nb] = 2.0 * gbz * p0 + tau_bar * pz;
        }
      });

      if (d_vpgg) {
        gemm_f64(dev, 'T', 'N', nao, nocc_full, 4 * nb, 1.0, d_ao4, 4 * nb, d_ab4, 4 * nb, 1.0, d_vpgg, nao);
      }
      if (need_nuc) {
        gemm_f64(dev, 'N', 'T', 4 * nb, nao, nocc_full, 1.0, d_ab4, 4 * nb, d_co_full, nao, 0.0, d_ab_ao, 4 * nb);
        const i64 ld6 = 6LL * nb;
        parallel_for(dev, static_cast<i64>(nb) * nao, [=] __device__(i64 idx) {
          const int loc = static_cast<int>(idx % nb);
          const int mu = static_cast<int>(idx / nb);
          const double* pm = d_ao4 + static_cast<i64>(mu) * ld4 + loc;
          const double* hm = d_hes6 + static_cast<i64>(mu) * ld6 + loc;
          const double* ab = d_ab_ao + static_cast<i64>(mu) * ld4 + loc;
          const double a0 = ab[0];
          const double bx = ab[nb], by = ab[2LL * nb], bz = ab[3LL * nb];
          const double tx = pm[nb] * a0 + hm[0] * bx + hm[nb] * by + hm[2LL * nb] * bz;
          const double ty = pm[2LL * nb] * a0 + hm[nb] * bx + hm[3LL * nb] * by + hm[4LL * nb] * bz;
          const double tz = pm[3LL * nb] * a0 + hm[2LL * nb] * bx + hm[4LL * nb] * by + hm[5LL * nb] * bz;
          const int at_mu = d_ao_atom[mu];
          const int at_g = d_own_act[g0 + loc];
          atomicAdd(&d_gacc[3 * at_mu + 0], -tx);
          atomicAdd(&d_gacc[3 * at_mu + 1], -ty);
          atomicAdd(&d_gacc[3 * at_mu + 2], -tz);
          if (at_g >= 0) {
            atomicAdd(&d_gacc[3 * at_g + 0], +tx);
            atomicAdd(&d_gacc[3 * at_g + 1], +ty);
            atomicAdd(&d_gacc[3 * at_g + 2], +tz);
          }
        });
      }
    }
  }

  if (v_pgg_ao) dev.download(v_pgg_ao, d_vpgg, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  if (grad_atoms) dev.download(grad_atoms, d_gacc, static_cast<std::size_t>(3 * natm) * sizeof(double));
}

namespace {

// A 32x32 pair panel is consumed twice: (B, D) on the i side and (B^T, -D^T)
// on the j side, with B = c (p_i.p_j) and D_x = c (p1_ix.p_j - p_i.p1_jx).
// Keep the panel on chip, writing one partial per output and opposing panel.
// No transposed update on a diagonal tile: all ordered pairs are already present.
constexpr int kPggSide = 32;
constexpr i64 kPggPartialBudget = (48LL << 20) / sizeof(double);

// Two directions, four channels, one FP64 partial per opposing panel.
constexpr i64 pgg_partials(int width, int no) {
  return 8LL * no * width * ((width + kPggSide - 1) / kPggSide);
}

// Keep the four co-used mixed-precision channels in one aligned transaction.
// The protected panel still consumes the original FP64 arrays.
struct PggOrbital {
  double x, y, z, w;
};

__device__ __forceinline__ PggOrbital pgg_orbital(const double* p, const double* p1, i64 i, i64 stride) {
  return {p[i], p1[i], p1[i + stride], p1[i + 2 * stride]};
}

__device__ __forceinline__ float4 pgg_orbital(const float4* p, const float4*, i64 i, i64) {
  return p[i];
}

template <class T, class P>
__device__ __forceinline__ void pgg_pair_panel(
    int ni, int nj, int i0, int j0, int n, int no, double omega, const double* __restrict__ pts,
    const P* __restrict__ p, const P* __restrict__ p1, const double* __restrict__ mij,
    double* __restrict__ part, bool both, const double* __restrict__ lut, T coeff[][kPggSide][kPggSide]) {
  constexpr int b = kPggSide;
  const int lane = threadIdx.x % b, row = threadIdx.x / b;
  const int li = blockIdx.x * b + lane;
  const int gi = i0 + (li < ni ? li : 0);
  const i64 stride = static_cast<i64>(no) * n;
  // Each lane owns four pairs in one row. Neighbouring lanes share the j operands.
  T g[4][4] = {};
  for (int m = 0; m < no; ++m) {
    const i64 im = gi + static_cast<i64>(m) * n;
    const auto a = pgg_orbital(p, p1, im, stride);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int lj = blockIdx.y * b + row + 8 * t;
      const i64 jm = j0 + (lj < nj ? lj : 0) + static_cast<i64>(m) * n;
      const auto v = pgg_orbital(p, p1, jm, stride);
      g[t][0] += a.x * v.x;
      g[t][1] += a.y * v.x;
      g[t][2] += a.z * v.x;
      g[t][3] += a.w * v.x;
      g[t][1] -= a.x * v.y;
      g[t][2] -= a.x * v.z;
      g[t][3] -= a.x * v.w;
    }
  }
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int col = row + 8 * t;
    const int lj = blockIdx.y * b + col;
    double c = 0.0;
    if (li < ni && lj < nj && g[t][0] * g[t][0] > 1e-15) {
      const int gj = j0 + lj;
      const double dx = pts[4LL * gi] - pts[4LL * gj];
      const double dy = pts[4LL * gi + 1] - pts[4LL * gj + 1];
      const double dz = pts[4LL * gi + 2] - pts[4LL * gj + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double u = omega * omega * r2;
      double v;
      if (u < 1e-4) {
        // Keep the adjoint's cancellation-safe series, including coincident points.
        double dv;
        v_lr_and_dvr(r2, omega, v, dv);
      } else {
        v = u >= ErfDivRLut::kU64 ? copysign(rsqrt(r2), omega) : pgg_radial_lut(u, omega, lut);
      }
      c = -2.0 * (pts[4LL * gi + 3] * pts[4LL * gj + 3]) * mij[li + lj * ni] * v;
    }
#pragma unroll
    for (int x = 0; x < 4; ++x) coeff[x][col][lane ^ col] = c * g[t][x];
  }
  __syncthreads();

  for (int side = 0; side <= static_cast<int>(both); ++side) {
    const int dest = side ? nj : ni;
    const int out = (side ? blockIdx.y : blockIdx.x) * b + lane;
    if (out >= dest) continue;
    const int first = (side ? blockIdx.x : blockIdx.y) * b;
    const int rem = (side ? ni : nj) - first;
    const int off = side ? 4 * no * ni * gridDim.y : 0;
    const int split = side ? blockIdx.x : blockIdx.y;
    for (int m = row; m < no; m += 8) {
      const i64 start = (side ? i0 : j0) + first + static_cast<i64>(m) * n;
      T s0 = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
#pragma unroll 4
      for (int k = 0; k < b && k < rem; ++k) {
        const int u = side ? lane : k, v = lane ^ k;
        const T w = coeff[0][u][v];
        const auto a = pgg_orbital(p, p1, start + k, stride);
        const T signed_a = side ? -a.x : a.x;
        s0 += w * a.x;
        sx += w * a.y;
        sy += w * a.z;
        sz += w * a.w;
        sx += coeff[1][u][v] * signed_a;
        sy += coeff[2][u][v] * signed_a;
        sz += coeff[3][u][v] * signed_a;
      }
      // A protected panel can still use the full double slot. In a far
      // panel pack each warp into the first half of the same slots.
      double* base = part + off + (split * 4 * no + m) * dest + (out - lane);
      constexpr int pitch = sizeof(double) / sizeof(T);
      T* dst = reinterpret_cast<T*>(base) + lane;
      dst[0] = s0;
      dst[pitch * no * dest] = sx;
      dst[2 * pitch * no * dest] = sy;
      dst[3 * pitch * no * dest] = sz;
    }
  }
}

template <bool Bulk>
__global__ LDFT_HIP_BOUNDS(256) void pgg_pair_adjoint(
    int ni, int nj, int i0, int j0, int n, int no, double omega, const double* pts, const double* p, const double* p1,
    const double* mij, double* part, bool both, const double* lut, const float4* pf, unsigned char* protected_panel) {
  // XOR swizzle coalesces both directions without padding past 32 KiB.
  constexpr int b = kPggSide;
  __shared__ union {
    double d[4][b][b];
    float f[4][b][b];
  } coeff;
#if !defined(LDFT_HIP)
  if constexpr (Bulk) {
    // All four channels, including the transposed update, use one precision
    // per panel. Protect the entire panel if any pair needs the small-u series.
    const int li = blockIdx.x * b + threadIdx.x % b;
    bool near_pair = false;
    if (li < ni) {
      const double* a = pts + 4LL * (i0 + li);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int lj = blockIdx.y * b + threadIdx.x / b + 8 * k;
        if (lj < nj) {
          const double* z = pts + 4LL * (j0 + lj);
          const double dx = a[0] - z[0], dy = a[1] - z[1], dz = a[2] - z[2];
          near_pair |= omega * omega * (dx * dx + dy * dy + dz * dz) < 1e-4;
        }
      }
    }
    const bool protect = __syncthreads_or(near_pair);
    if (!threadIdx.x) protected_panel[blockIdx.x + blockIdx.y * gridDim.x] = protect;
    if (!protect) {
      pgg_pair_panel(ni, nj, i0, j0, n, no, omega, pts, pf, pf, mij, part, both, lut, coeff.f);
      return;
    }
  }
#endif
  pgg_pair_panel(ni, nj, i0, j0, n, no, omega, pts, p, p1, mij, part, both, lut, coeff.d);
}

void pgg_fused_adjoint(Device& dev, int ni, int nj, int i0, int j0, int n, int no, double omega,
                       const double* pts, const double* p, const double* p1, const double* mij,
                       double* part, bool both, double* bar, double* bar1, const double* lut, const float4* pf,
                       unsigned char* protected_panel) {
  const int nx = (ni + kPggSide - 1) / kPggSide, ny = (nj + kPggSide - 1) / kPggSide;
  if (pf) {
    pgg_pair_adjoint<true><<<dim3(nx, ny), 256, 0, dev.stream()>>>(
        ni, nj, i0, j0, n, no, omega, pts, p, p1, mij, part, both, lut, pf, protected_panel);
  } else {
    pgg_pair_adjoint<false><<<dim3(nx, ny), 256, 0, dev.stream()>>>(
        ni, nj, i0, j0, n, no, omega, pts, p, p1, mij, part, both, lut, nullptr, nullptr);
  }
  LDFT_CUDA(gpuGetLastError());
  // Fixed reduction order, with no atomics or per-tile host synchronization.
  const int rows_i = 4 * no * ni;
  parallel_for(dev, rows_i + (both ? 4 * no * nj : 0), [=] __device__(i64 idx) {
    const bool trans = idx >= rows_i;
    const int local = static_cast<int>(idx) - (trans ? rows_i : 0);
    const int len = trans ? nj : ni;
    const int col = local / len, point = local % len + (trans ? j0 : i0);
    const double* src = part + (trans ? rows_i * ny : 0) + local;
    double sum = 0.0;
    const int panel = (local % len) / kPggSide, lane = (local % len) % kPggSide;
    for (int s = 0; s < (trans ? nx : ny); ++s) {
      const double* row = src + s * 4 * no * len;
      const int flag = trans ? s + nx * panel : panel + nx * s;
      sum += !protected_panel || protected_panel[flag] ? *row : reinterpret_cast<const float*>(row - lane)[lane];
    }
    if (col < no)
      bar[point + static_cast<i64>(col) * n] += sum;
    else
      bar1[point + static_cast<i64>(col - no) * n] += sum;
  });
}

}  // namespace

void pgg_nmr_rks(const GtoDf& df_j, const double* co_full, int nocc_full, const double* c1_o, const double* ao_centers,
                 const double* points, int npoints, double omega_lo, int fxc_mode, double pgg_rho_cut,
                 bool current_mgga, const double* g_k_aux, double* v_pgg_0, double* v_pgg_1) {
  const int nao = df_j.nao();
  const int ne = df_j.naux();
  if (v_pgg_0) std::memset(v_pgg_0, 0, static_cast<std::size_t>(nao) * std::max(nocc_full, 0) * sizeof(double));
  if (v_pgg_1) std::memset(v_pgg_1, 0, static_cast<std::size_t>(3) * nao * std::max(nocc_full, 0) * sizeof(double));
  if (fxc_mode == kDysonDrpa || nocc_full <= 1 || npoints <= 0 || ne <= 0 || (!v_pgg_0 && !v_pgg_1)) return;
  LDFT_REQUIRE(fxc_mode == kDysonIsoPgg || fxc_mode == kDysonFullPgg,
               "pgg_nmr_rks: only kDysonIsoPgg (0) and kDysonFullPgg (1) are supported (got " << fxc_mode << ")");
  LDFT_REQUIRE(co_full != nullptr && g_k_aux != nullptr && points != nullptr,
               "pgg_nmr_rks: co_full, g_k_aux, and points are required");
  if (v_pgg_1) {
    LDFT_REQUIRE(c1_o != nullptr && ao_centers != nullptr,
                 "pgg_nmr_rks: c1_o and ao_centers are required when v_pgg_1 is requested");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const int nr = df_j.naux_raw();
  const double* d_wt = df_j.fitting_w();
  LDFT_REQUIRE(d_wt != nullptr, "pgg_nmr_rks: df_j must be built before calling pgg_nmr_rks");
  const i64 no_sz = static_cast<i64>(nao) * nocc_full;
  const bool need_mag = (v_pgg_1 != nullptr);
  bool fused_mag = need_mag && nocc_full < 16;

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

  double* d_co_full = ar.alloc<double>(no_sz);
  dev.upload(d_co_full, co_full, static_cast<std::size_t>(no_sz) * sizeof(double));
  double* d_c1_o = need_mag ? ar.alloc<double>(3LL * no_sz) : nullptr;
  double* d_ao_r = need_mag ? ar.alloc<double>(3LL * nao) : nullptr;
  if (need_mag) {
    dev.upload(d_c1_o, c1_o, static_cast<std::size_t>(3LL * no_sz) * sizeof(double));
    dev.upload(d_ao_r, ao_centers, static_cast<std::size_t>(3LL * nao) * sizeof(double));
  }
  double* d_pts_full = ar.alloc<double>(4LL * npoints);
  dev.upload(d_pts_full, points, static_cast<std::size_t>(4LL * npoints) * sizeof(double));

  // Build the eigen-factored projection of G_K = U_g diag(lam_g) U_g^T (ne x ne),
  // keeping |lam_g| > 1e-9 * ||G_K||:
  //   P_proj = W @ (U_g[:, keep] * sqrt(|lam_g[keep]|))  (nr x r_g),   s_g[k] = sign(lam_g[k]) in {+1, -1},
  // so M_ij = (chi_i W G_K W^T chi_j^T) = (A_i diag(s_g) A_j^T) with A = chi @ P_proj (1 buffer instead of 2,
  // with inner rank r_g <= ne).
  int r_g = 0;
  std::vector<double> h_sg;
  double* d_pproj = nullptr;
  double* d_sg = nullptr;
  {
    std::vector<double> h_gk(static_cast<std::size_t>(ne) * ne);
    for (int j = 0; j < ne; ++j) {
      for (int i = 0; i <= j; ++i) {
        const double v = 0.5 * (g_k_aux[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ne] +
                                g_k_aux[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * ne]);
        h_gk[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ne] = v;
        h_gk[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * ne] = v;
      }
    }
    std::vector<double> h_gw(static_cast<std::size_t>(ne), 0.0);
    const int cpu_max_n = ozaki_enabled(dev) ? 6144 : 2048;
    if (host_lapack::available() && ne <= cpu_max_n) {
      const int info = host_lapack::syevd_batch(ne, 1, h_gk.data(), static_cast<i64>(ne) * ne, h_gw.data(), ne);
      LDFT_REQUIRE(info == 0, "pgg_nmr_rks: host_lapack::syevd_batch failed with info " << info);
    } else {
      ArenaScope sc_ev(ar);
      double* d_gk = ar.alloc<double>(static_cast<i64>(ne) * ne);
      double* d_gw = ar.alloc<double>(ne);
      dev.upload(d_gk, h_gk.data(), h_gk.size() * sizeof(double));
      dense_solver::syevd_real(dev, d_gk, ne, d_gw);
      dev.download(h_gk.data(), d_gk, h_gk.size() * sizeof(double));
      dev.download(h_gw.data(), d_gw, h_gw.size() * sizeof(double));
    }
    double gnorm = 0.0;
    for (double v : h_gw) gnorm = std::max(gnorm, std::fabs(v));
    if (gnorm == 0.0) return;
    const double gcut = 1.0e-9 * gnorm;
    std::vector<int> keep;
    keep.reserve(static_cast<std::size_t>(ne));
    h_sg.reserve(static_cast<std::size_t>(ne));
    for (int k = 0; k < ne; ++k) {
      if (std::fabs(h_gw[static_cast<std::size_t>(k)]) > gcut) {
        keep.push_back(k);
        h_sg.push_back(h_gw[static_cast<std::size_t>(k)] >= 0.0 ? 1.0 : -1.0);
      }
    }
    r_g = static_cast<int>(keep.size());
    if (r_g == 0) return;
    std::vector<double> h_us(static_cast<std::size_t>(ne) * r_g);
    for (int c = 0; c < r_g; ++c) {
      const int src_col = keep[static_cast<std::size_t>(c)];
      const double sc_val = std::sqrt(std::fabs(h_gw[static_cast<std::size_t>(src_col)]));
      const double* src = h_gk.data() + static_cast<std::size_t>(src_col) * ne;
      double* dst = h_us.data() + static_cast<std::size_t>(c) * ne;
      for (int i = 0; i < ne; ++i) dst[i] = src[i] * sc_val;
    }
    d_pproj = ar.alloc<double>(static_cast<i64>(nr) * r_g);
    d_sg = ar.alloc<double>(r_g);
    dev.upload(d_sg, h_sg.data(), h_sg.size() * sizeof(double));
    {
      ArenaScope sc_us(ar);
      double* d_us = ar.alloc<double>(static_cast<i64>(ne) * r_g);
      dev.upload(d_us, h_us.data(), h_us.size() * sizeof(double));
      gemm_f64(dev, 'N', 'N', nr, r_g, ne, 1.0, d_wt, nr, d_us, ne, 0.0, d_pproj, nr);
    }
  }

  bool orb_cart = false, aux_cart = false;
  const std::vector<int> h_orb_sph = shell_sph_offsets(df_j.orbital_host(), orb_cart);
  const std::vector<int> h_aux_sph = shell_sph_offsets(df_j.auxiliary_host(), aux_cart);
  int* d_orb_sph = ar.alloc<int>(static_cast<i64>(h_orb_sph.size()));
  int* d_aux_sph = ar.alloc<int>(static_cast<i64>(h_aux_sph.size()));
  dev.upload(d_orb_sph, h_orb_sph.data(), h_orb_sph.size() * sizeof(int));
  dev.upload(d_aux_sph, h_aux_sph.data(), h_aux_sph.size() * sizeof(int));

  // 1. Evaluate ground-state occupied MOs, rho_s, and w_iso on full grid; select active points (exact FP64 thresholds).
  double* d_phi_full = ar.alloc<double>(static_cast<i64>(npoints) * nocc_full);
  double* d_rho_full = ar.alloc<double>(npoints);
  double* d_wiso_full = ar.alloc<double>(npoints);
  build_spin_grid(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts_full, npoints, d_co_full, nocc_full,
                  d_phi_full, d_rho_full, d_wiso_full, nullptr, /*ozaki_slices=*/0);
  const bool is_full_pgg = (fxc_mode == kDysonFullPgg);
  if (is_full_pgg) {
    parallel_for(dev, npoints, [=] __device__(i64 g) { d_wiso_full[g] = 1.0; });
  }
  if (pgg_rho_cut > 0.0) {
    const double rc2 = pgg_rho_cut * pgg_rho_cut;
    parallel_for(dev, npoints, [=] __device__(i64 g) {
      const double r = d_rho_full[g];
      const double r2 = r * r;
      d_wiso_full[g] *= (r2 > 0.0) ? (r2 / (r2 + rc2)) : 0.0;
    });
  }

  std::vector<double> h_rho(npoints), h_weff(npoints);
  dev.download(h_rho.data(), d_rho_full, static_cast<std::size_t>(npoints) * sizeof(double));
  dev.download(h_weff.data(), d_wiso_full, static_cast<std::size_t>(npoints) * sizeof(double));
  std::vector<int> h_act;
  h_act.reserve(npoints);
  for (int g = 0; g < npoints; ++g) {
    if (h_rho[g] > 1e-13 && h_weff[g] > 1e-12) h_act.push_back(g);
  }
  int n_act = static_cast<int>(h_act.size());
  if (n_act == 0) return;

  // Strictly gauge-invariant Frobenius-weight active-point compaction (matching forward build_v7_dyson_kernel_rks):
  // every pairwise term scales with q_g = |w_g| * ||A_g||_2 * w_eff(r_g), independent of gauge origin R_0!
  if (n_act > 1024) {
    ArenaScope sc_cmp(ar);
    int* d_act0 = ar.alloc<int>(n_act);
    dev.upload(d_act0, h_act.data(), static_cast<std::size_t>(n_act) * sizeof(int));
    double* d_pts0 = ar.alloc<double>(4LL * n_act);
    parallel_for(dev, n_act, [=] __device__(i64 i) {
      const int g = d_act0[i];
      d_pts0[4LL * i + 0] = d_pts_full[4LL * g + 0];
      d_pts0[4LL * i + 1] = d_pts_full[4LL * g + 1];
      d_pts0[4LL * i + 2] = d_pts_full[4LL * g + 2];
      d_pts0[4LL * i + 3] = d_pts_full[4LL * g + 3];
    });
    double* d_anorm = ar.alloc<double>(n_act);
    const std::size_t free_n = ar.capacity() - ar.used();
    const std::size_t row_b = static_cast<std::size_t>(nr + r_g) * sizeof(double);
    const int max_b = std::max(1, static_cast<int>((free_n / 4) / std::max<std::size_t>(row_b, 1ULL)));
    const int b_ev = std::min({n_act, 4096, max_b});
    double* d_chi_tmp = ar.alloc<double>(static_cast<i64>(b_ev) * nr);
    double* d_a_tmp = ar.alloc<double>(static_cast<i64>(b_ev) * r_g);
    for (int off = 0; off < n_act; off += b_ev) {
      const int nb = std::min(b_ev, n_act - off);
      eval_basis_val(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts0 + 4LL * off, nb, d_chi_tmp,
                     /*scale_by_w=*/true);
      gemm_f64(dev, 'N', 'N', nb, r_g, nr, 1.0, d_chi_tmp, nb, d_pproj, nr, 0.0, d_a_tmp, nb);
      compute_row_norms<double>(dev, nb, r_g, d_a_tmp, d_anorm + off);
    }
    std::vector<double> h_anorm(static_cast<std::size_t>(n_act));
    dev.download(h_anorm.data(), d_anorm, h_anorm.size() * sizeof(double));
    double max_q = 0.0;
    for (int i = 0; i < n_act; ++i) {
      const double q = h_anorm[static_cast<std::size_t>(i)] * h_weff[static_cast<std::size_t>(h_act[static_cast<std::size_t>(i)])];
      if (q > max_q) max_q = q;
    }
    if (max_q > 0.0) {
      const double qcut = 1.0e-12 * max_q;
      std::vector<int> h_act_new;
      h_act_new.reserve(static_cast<std::size_t>(n_act));
      for (int i = 0; i < n_act; ++i) {
        const int g = h_act[static_cast<std::size_t>(i)];
        if (h_anorm[static_cast<std::size_t>(i)] * h_weff[static_cast<std::size_t>(g)] > qcut) {
          h_act_new.push_back(g);
        }
      }
      if (!h_act_new.empty()) {
        h_act = std::move(h_act_new);
        n_act = static_cast<int>(h_act.size());
      }
    }
  }
  const auto specified = [](const char* name) {
    const char* value = std::getenv(name);
    return value && *value;
  };
  const bool explicit_oz = specified("LOUPDFT_PGG_NMR_OZ") || specified("LOUPDFT_OZAKI_SLICES") ||
                           specified("LOUPDFT_OZAKI");
  bool wide = false;
#if !defined(LDFT_HIP)
  wide = !explicit_oz && !specified("LOUPDFT_GTO_GEMM_EMU") && need_mag && v_pgg_0 && !current_mgga &&
         !is_full_pgg && !dev.row_split() && dev.fp64_ratio() >= 16 && nao <= 128 && ne <= 640 &&
         npoints <= 36 * 1024 && nocc_full <= kPggValidatedOcc;
#endif
  // Shrink the spatial leaves rather than batch occupations: all occupations
  // contribute to gamma before any adjoint channel can be accumulated.
  int kPggBlk = 1024;
  if (wide) {
    while (pgg_partials(kPggBlk, nocc_full) > kPggPartialBudget) kPggBlk -= kPggSide;
  }
  const auto pgg_tiles = sort_active_pgg_tiles(points, h_act, kPggBlk);

  int* d_act = ar.alloc<int>(n_act);
  dev.upload(d_act, h_act.data(), static_cast<std::size_t>(n_act) * sizeof(int));
  double* d_pts_a = ar.alloc<double>(4LL * n_act);
  double* d_rho_a = ar.alloc<double>(n_act);
  double* d_weff_a = ar.alloc<double>(n_act);
  const i64 act_occ = static_cast<i64>(n_act) * nocc_full;
  double* d_phi_tilde = ar.alloc<double>(act_occ);
  parallel_for(dev, n_act, [=] __device__(i64 i) {
    const int g = d_act[i];
    d_pts_a[4LL * i + 0] = d_pts_full[4LL * g + 0];
    d_pts_a[4LL * i + 1] = d_pts_full[4LL * g + 1];
    d_pts_a[4LL * i + 2] = d_pts_full[4LL * g + 2];
    d_pts_a[4LL * i + 3] = d_pts_full[4LL * g + 3];
    d_rho_a[i] = d_rho_full[g];
    d_weff_a[i] = d_wiso_full[g];
  });
  parallel_for(dev, act_occ, [=] __device__(i64 idx) {
    const int i = static_cast<int>(idx % n_act);
    const int m = static_cast<int>(idx / n_act);
    const int g = d_act[i];
    const double r = d_rho_a[i];
    const double w = d_weff_a[i];
    d_phi_tilde[idx] = (r > 1e-16 && w > 0.0) ? (d_phi_full[g + static_cast<i64>(m) * npoints] * sqrt(w / r)) : 0.0;
  });

  // 2. Build R_mu-weighted C_o^(0) and 1st-order magnetic occupied orbitals d_phi1_tilde[0..2] (n_act x nocc_full).
  double* d_c0_r = need_mag ? ar.alloc<double>(3LL * no_sz) : nullptr;
  double* d_phi1_tilde = need_mag ? ar.alloc<double>(3LL * act_occ) : nullptr;
  if (need_mag) {
    parallel_for(dev, 3LL * no_sz, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx / no_sz);
      const i64 rem = idx - static_cast<i64>(a) * no_sz;
      const int mu = static_cast<int>(rem % nao);
      d_c0_r[idx] = d_ao_r[3LL * mu + a] * d_co_full[rem];
    });
    ArenaScope sc_p1(ar);
    const int blk = std::min(n_act, 2048);
    double* d_ao1 = ar.alloc<double>(static_cast<i64>(blk) * nao);
    double* d_phir = ar.alloc<double>(3LL * blk * nocc_full);
    double* d_phic1 = ar.alloc<double>(3LL * blk * nocc_full);
    for (int g0 = 0; g0 < n_act; g0 += blk) {
      const int nb = std::min(blk, n_act - g0);
      eval_basis_val(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts_a + 4LL * g0, nb, d_ao1,
                     /*scale_by_w=*/false);
      for (int a = 0; a < 3; ++a) {
        gemm_f64(dev, 'N', 'N', nb, nocc_full, nao, 1.0, d_ao1, nb, d_c0_r + a * no_sz, nao, 0.0,
                 d_phir + a * static_cast<i64>(nb) * nocc_full, nb);
        gemm_f64(dev, 'N', 'N', nb, nocc_full, nao, 1.0, d_ao1, nb, d_c1_o + a * no_sz, nao, 0.0,
                 d_phic1 + a * static_cast<i64>(nb) * nocc_full, nb);
      }
      const i64 b_occ = static_cast<i64>(nb) * nocc_full;
      parallel_for(dev, 3LL * b_occ, [=] __device__(i64 idx) {
        const int x = static_cast<int>(idx / b_occ);
        const i64 rem = idx - static_cast<i64>(x) * b_occ;
        const int loc = static_cast<int>(rem % nb);
        const int m = static_cast<int>(rem / nb);
        const int gi = g0 + loc;
        const int y = (x + 1) % 3;
        const int z = (x + 2) % 3;
        const double ry = d_pts_a[4LL * gi + y];
        const double rz = d_pts_a[4LL * gi + z];
        const double r = d_rho_a[gi];
        const double w = d_weff_a[gi];
        const double sc_s = (r > 1e-16 && w > 0.0) ? sqrt(w / r) : 0.0;
        const double p1 = d_phic1[x * b_occ + rem] - 0.5 * (rz * d_phir[y * b_occ + rem] - ry * d_phir[z * b_occ + rem]);
        d_phi1_tilde[x * act_occ + gi + static_cast<i64>(m) * n_act] = sc_s * p1;
      });
    }
  }

  // 3. Pairwise tiled O(n_act^2) adjoint contraction for T^(0) (d_phi_tilde_bar) and T^(1B,x) (d_phi1_tilde_bar).
  //    Uses eigen-factored A = chi @ P_proj (1 single n_act x r_g buffer, M_ij = A_i diag(s_g) A_j^T),
  //    6-slice Ozaki-I on M_ij and a fused 3-direction [p1x, p1y, p1z] contraction.
  double* d_phi_tilde_bar = ar.alloc_zero<double>(act_occ);
  double* d_phi1_tilde_bar = need_mag ? ar.alloc_zero<double>(3LL * act_occ) : nullptr;
  {
    ArenaScope sc_pair(ar);
    const int ntiles = static_cast<int>(pgg_tiles.size());
    const auto tile_skip = build_pgg_tile_gram_skip(dev, d_phi_tilde, n_act, nocc_full, pgg_tiles);
    const i64 panel = static_cast<i64>(kPggBlk) * kPggBlk;
    double* d_mij = ar.alloc<double>(panel);
    // Honour explicit Ozaki choices, including gemm_f64's fallback slice setting.
    const bool keep_oz = fused_mag && 3 * nocc_full >= 16 && ozaki_enabled(dev) && explicit_oz;
    i64 partials = 0;
    bool bulk = false;
    if (wide || fused_mag) {
      // Bisection can produce leaves much narrower than the upper bound.
      int longest = 0;
      for (const auto& leaf : pgg_tiles) longest = std::max(longest, leaf.second - leaf.first);
      partials = pgg_partials(longest, nocc_full);
    }
    if (wide) {
      // Reserve the projected matrix, usual 128 MiB headroom, LUT and alignment.
      const std::size_t free = ar.capacity() - ar.used();
      const std::size_t bytes = (partials + static_cast<i64>(n_act + kPggBlk) * r_g) * sizeof(double) + (129ULL << 20);
      fused_mag |= bytes < free;
      const char* request = std::getenv("LOUPDFT_PGG_NMR_F32");
      // Estimate directed pair work after point compaction. Below ~400M
      // orbital products the savings are small relative to full-call noise.
      const bool use_mixed = request ? std::strcmp(request, "1") == 0
                                     : static_cast<i64>(n_act) * n_act * nocc_full >= 400'000'000;
      bulk = use_mixed && bytes + 7LL * n_act * sizeof(double) + 4 * act_occ * sizeof(float) < free;
    }
    const bool need_panels = !fused_mag || keep_oz;
    const i64 work_size = need_panels ? (need_mag ? 4 : 3) * panel : partials;
    double* d_gam = ar.alloc<double>(work_size);
    const int panels = (kPggBlk + kPggSide - 1) / kPggSide;
    unsigned char* protected_panel = bulk ? ar.alloc<unsigned char>(panels * panels) : nullptr;
    double* d_cmat = need_panels ? d_gam + panel : nullptr;
    double* d_bphi = need_panels ? d_cmat + panel : nullptr;
    double* d_g1 = need_panels && need_mag ? d_bphi + panel : nullptr;
    double* d_ai_s = ar.alloc<double>(static_cast<i64>(kPggBlk) * r_g);
    int* d_any_act = need_panels ? ar.alloc<int>(1) : nullptr;
    double* d_lut = nullptr;
    if (fused_mag) {
      const auto& table = ErfDivRLut::instance().c64;
      d_lut = ar.alloc<double>(table.size());
      dev.upload(d_lut, table.data(), table.size() * sizeof(double));
    }

    double* pair_pts = d_pts_a;
    double* phase = nullptr;
    float4* pf = nullptr;
    if (bulk) {
      std::vector<std::array<double, 3>> centers;
      for (int mu = 0; mu < nao; ++mu) {
        const auto* r = ao_centers + 3 * mu;
        const std::array<double, 3> c{r[0], r[1], r[2]};
        if (std::find(centers.begin(), centers.end(), c) == centers.end()) centers.push_back(c);
      }
      double3 mid = make_double3(0.0, 0.0, 0.0);
      for (const auto& c : centers) {
        mid.x += c[0];
        mid.y += c[1];
        mid.z += c[2];
      }
      mid.x /= centers.size();
      mid.y /= centers.size();
      mid.z /= centers.size();
      pair_pts = ar.alloc<double>(4LL * n_act);
      phase = ar.alloc<double>(3LL * n_act);
      pf = ar.alloc<float4>(act_occ);
      parallel_for(dev, n_act, [=] __device__(i64 g) {
        pair_pts[4 * g] = d_pts_a[4 * g] - mid.x;
        pair_pts[4 * g + 1] = d_pts_a[4 * g + 1] - mid.y;
        pair_pts[4 * g + 2] = d_pts_a[4 * g + 2] - mid.z;
        pair_pts[4 * g + 3] = d_pts_a[4 * g + 3];
        // Remove the common local London phase before rounding. Substituting
        // p1_i - l_i p_i in D_ij cancels the l_j term from B_ij p1_j,
        // leaving T1_i - l_i T0_i. Restore the latter term in FP64 below.
        double den = 0.0, num[3] = {};
        for (int m = 0; m < nocc_full; ++m) {
          const i64 i = g + m * n_act;
          const double v = d_phi_tilde[i];
          den += v * v;
          for (int x = 0; x < 3; ++x) num[x] += v * d_phi1_tilde[i + x * act_occ];
        }
        for (int x = 0; x < 3; ++x) {
          num[x] = den > 0.0 ? num[x] / den : 0.0;
          phase[g + x * n_act] = num[x];
        }
        for (int m = 0; m < nocc_full; ++m) {
          const i64 i = g + m * n_act;
          const double v = d_phi_tilde[i];
          for (int x = 0; x < 3; ++x) d_phi1_tilde[i + x * act_occ] -= num[x] * v;
          pf[i] = make_float4(v, d_phi1_tilde[i], d_phi1_tilde[i + act_occ], d_phi1_tilde[i + 2 * act_occ]);
        }
      });
    }

    int pgg_oz = 6;
    if (const char* env_oz = std::getenv("LOUPDFT_PGG_NMR_OZ"); env_oz && *env_oz) {
      pgg_oz = std::atoi(env_oz);
    }
    auto pgg_gemm = [&](char ta, char tb, int m, int n, int k, double alpha, const double* a_ptr, int lda,
                        const double* b_ptr, int ldb, double beta, double* c_ptr, int ldc) {
      if (m <= 0 || n <= 0 || k <= 0) return;
      if (pgg_oz >= 2 && pgg_oz <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
          static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) >= 16777216.0) {
        if (dgemm_ozaki(dev, ta, tb, m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc, pgg_oz)) return;
      }
      gemm_f64(dev, ta, tb, m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc);
    };

    const std::size_t free_p = ar.capacity() - ar.used();
    const std::size_t full_a_bytes = static_cast<std::size_t>(n_act) * r_g * sizeof(double);
    const bool resident_a = (full_a_bytes + (128ULL << 20) < free_p);

    auto build_a_range = [&](int row0, int n_rows, double* dst_a) {
      ArenaScope sc_ch(ar);
      const std::size_t f_ch = ar.capacity() - ar.used();
      const std::size_t rb_ch = static_cast<std::size_t>(nr + r_g) * sizeof(double);
      const int max_ch = std::max(1, static_cast<int>((f_ch / 3) / std::max<std::size_t>(rb_ch, 1ULL)));
      const int b_ev = std::min({n_rows, 4096, max_ch});
      double* d_chi_tmp = ar.alloc<double>(static_cast<i64>(b_ev) * nr);
      double* d_a_tmp = ar.alloc<double>(static_cast<i64>(b_ev) * r_g);
      for (int off = 0; off < n_rows; off += b_ev) {
        const int nb = std::min(b_ev, n_rows - off);
        eval_basis_val(dev, df_j.auxiliary_basis(), d_aux_sph, aux_cart, d_pts_a + 4LL * (row0 + off), nb, d_chi_tmp,
                       /*scale_by_w=*/false);
        gemm_f64(dev, 'N', 'N', nb, r_g, nr, 1.0, d_chi_tmp, nb, d_pproj, nr, 0.0, d_a_tmp, nb);
        parallel_for(dev, static_cast<i64>(nb) * r_g, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nb);
          const int k = static_cast<int>(idx / nb);
          dst_a[(off + g) + static_cast<i64>(k) * n_rows] = d_a_tmp[idx];
        });
      }
    };

    int scaled_i0 = -1;
    auto process_tile_pair = [&](int i0, int ni, int gi_base, int n_si, const double* a_si, int j0, int nj,
                                 int gj_base, int n_sj, const double* a_sj) {
      // Both resident and streamed loops visit each unordered tile pair once.
      const bool diag_tile = i0 == j0;
      const i64 n_elem = static_cast<i64>(ni) * nj;
      const bool fused = fused_mag && !(keep_oz && ni >= 16 && nj >= 16 && n_elem * (3 * nocc_full) >= 16777216);
      if (!fused) {
        pgg_gemm('N', 'T', ni, nj, nocc_full, 1.0, d_phi_tilde + i0, n_act, d_phi_tilde + j0, n_act, 0.0, d_gam, ni);
      }
      // Fast exact zero-tile skip: if max|g0_ij|^2 <= 1e-15 on this tile pair, skip M_ij and all 16 GEMMs!
      if (!fused && !diag_tile) {
        dev.zero(d_any_act, sizeof(int));
        int* act_flag = d_any_act;
        parallel_for(dev, (n_elem + 31) / 32 * 32, [=] __device__(i64 idx) {
          const double gv = idx < n_elem ? d_gam[idx] : 0.0;
          if (ballot32(gv * gv > 1e-15) && idx % 32 == 0) atomicExch(act_flag, 1);
        });
        int h_any = 0;
        dev.download(&h_any, d_any_act, sizeof(int));
        if (!h_any) return;
      }
      if (scaled_i0 != i0) {
        const double* ai_src = a_si + (i0 - gi_base);
        const i64 ni64 = ni, nsi64 = n_si;
        parallel_for(dev, ni64 * r_g, [=] __device__(i64 idx) {
          const i64 li = idx % ni64;
          const i64 k = idx / ni64;
          d_ai_s[idx] = ai_src[li + k * nsi64] * d_sg[k];
        });
        scaled_i0 = i0;
      }
      pgg_gemm('N', 'T', ni, nj, r_g, 1.0, d_ai_s, ni, a_sj + (j0 - gj_base), n_sj, 0.0, d_mij, ni);
      if (fused) {
        pgg_fused_adjoint(dev, ni, nj, i0, j0, n_act, nocc_full, omega_lo, pair_pts, d_phi_tilde, d_phi1_tilde,
                          d_mij, d_gam, !diag_tile, d_phi_tilde_bar, d_phi1_tilde_bar, d_lut, pf, protected_panel);
        return;
      }
      parallel_for(dev, n_elem, [=] __device__(i64 idx) {
        const int li = static_cast<int>(idx % ni);
        const int lj = static_cast<int>(idx / ni);
        const int gi = i0 + li;
        const int gj = j0 + lj;
        const double gval = d_gam[idx];
        const double g2 = gval * gval;
        if (g2 <= 1e-15) {
          d_cmat[idx] = 0.0;
          d_bphi[idx] = 0.0;
          return;
        }
        const double dx = d_pts_a[4LL * gi + 0] - d_pts_a[4LL * gj + 0];
        const double dy = d_pts_a[4LL * gi + 1] - d_pts_a[4LL * gj + 1];
        const double dz = d_pts_a[4LL * gi + 2] - d_pts_a[4LL * gj + 2];
        const double wi = d_pts_a[4LL * gi + 3];
        const double wj = d_pts_a[4LL * gj + 3];
        double v_lr, dvr;
        v_lr_and_dvr(dx * dx + dy * dy + dz * dz, omega_lo, v_lr, dvr);
        const double c = -2.0 * (wi * wj) * d_mij[idx] * v_lr;
        d_cmat[idx] = c;
        d_bphi[idx] = c * gval;
      });
      // 0th-order T^(0)
      pgg_gemm('N', 'N', ni, nocc_full, nj, 1.0, d_bphi, ni, d_phi_tilde + j0, n_act, 1.0, d_phi_tilde_bar + i0, n_act);
      if (!diag_tile) {
        pgg_gemm('T', 'N', nj, nocc_full, ni, 1.0, d_bphi, ni, d_phi_tilde + i0, n_act, 1.0, d_phi_tilde_bar + j0,
                 n_act);
      }
      // 1st-order magnetic T^(1B,x) = sum_j (c_ij g0_ij) psi1_j - (c_ij g1_ij) psi0_j
      if (need_mag) {
        // Fused 3-direction contraction for d_bphi @ [p1x, p1y, p1z] (contiguous n_act x 3*nocc_full!).
        pgg_gemm('N', 'N', ni, 3 * nocc_full, nj, +1.0, d_bphi, ni, d_phi1_tilde + j0, n_act, 1.0,
                 d_phi1_tilde_bar + i0, n_act);
        if (!diag_tile) {
          pgg_gemm('T', 'N', nj, 3 * nocc_full, ni, +1.0, d_bphi, ni, d_phi1_tilde + i0, n_act, 1.0,
                   d_phi1_tilde_bar + j0, n_act);
        }
        for (int x = 0; x < 3; ++x) {
          const double* p1x = d_phi1_tilde + x * act_occ;
          double* t1x = d_phi1_tilde_bar + x * act_occ;
          // g1_ij = phi_tilde[i] @ p1x[j]^T - p1x[i] @ phi_tilde[j]^T (antisymmetric)
          pgg_gemm('N', 'T', ni, nj, nocc_full, +1.0, d_phi_tilde + i0, n_act, p1x + j0, n_act, 0.0, d_g1, ni);
          pgg_gemm('N', 'T', ni, nj, nocc_full, -1.0, p1x + i0, n_act, d_phi_tilde + j0, n_act, 1.0, d_g1, ni);
          parallel_for(dev, n_elem, [=] __device__(i64 idx) { d_g1[idx] = -d_cmat[idx] * d_g1[idx]; });
          pgg_gemm('N', 'N', ni, nocc_full, nj, +1.0, d_g1, ni, d_phi_tilde + j0, n_act, 1.0, t1x + i0, n_act);
          if (!diag_tile) {
            // Note d_g1 is antisymmetric (B1_ji = -B1_ij) -> -1.0 on transpose!
            pgg_gemm('T', 'N', nj, nocc_full, ni, -1.0, d_g1, ni, d_phi_tilde + i0, n_act, 1.0, t1x + j0, n_act);
          }
        }
      }
    };

    if (resident_a) {
      double* d_a_all = ar.alloc<double>(static_cast<i64>(n_act) * r_g);
      build_a_range(0, n_act, d_a_all);
      for (int ti = 0; ti < ntiles; ++ti) {
        const int i0 = pgg_tiles[ti].first;
        const int ni = pgg_tiles[ti].second - i0;
        for (int tj = ti; tj < ntiles; ++tj) {
          if (tile_skip[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles]) continue;
          const int j0 = pgg_tiles[tj].first;
          const int nj = pgg_tiles[tj].second - j0;
          process_tile_pair(i0, ni, 0, n_act, d_a_all, j0, nj, 0, n_act, d_a_all);
        }
      }
    } else {
      const std::size_t rem_s = ar.capacity() - ar.used();
      const std::size_t row_b = 2ULL * static_cast<std::size_t>(r_g) * sizeof(double);
      const int slab_tiles =
          std::max(1, std::min(ntiles, static_cast<int>(((rem_s / 2) / std::max<std::size_t>(row_b, 1ULL)) / kPggBlk)));
      const int max_srows = std::min(n_act, slab_tiles * kPggBlk);
      double* d_a_si = ar.alloc<double>(static_cast<i64>(max_srows) * r_g);
      double* d_a_sj = ar.alloc<double>(static_cast<i64>(max_srows) * r_g);
      for (int si0 = 0; si0 < ntiles; si0 += slab_tiles) {
        const int si1 = std::min(ntiles, si0 + slab_tiles);
        const int gi0 = pgg_tiles[si0].first;
        const int n_si = pgg_tiles[si1 - 1].second - gi0;
        build_a_range(gi0, n_si, d_a_si);
        for (int sj0 = si0; sj0 < ntiles; sj0 += slab_tiles) {
          const int sj1 = std::min(ntiles, sj0 + slab_tiles);
          bool slab_active = false;
          for (int ti = si0; ti < si1 && !slab_active; ++ti) {
            for (int tj = (sj0 == si0 ? ti : sj0); tj < sj1; ++tj) {
              if (!tile_skip[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles]) {
                slab_active = true;
                break;
              }
            }
          }
          if (!slab_active) continue;
          const int gj0 = pgg_tiles[sj0].first;
          const int n_sj = pgg_tiles[sj1 - 1].second - gj0;
          const double* a_j = (sj0 == si0) ? d_a_si : d_a_sj;
          if (sj0 != si0) build_a_range(gj0, n_sj, d_a_sj);
          for (int ti = si0; ti < si1; ++ti) {
            const int i0 = pgg_tiles[ti].first;
            const int ni = pgg_tiles[ti].second - i0;
            for (int tj = (sj0 == si0 ? ti : sj0); tj < sj1; ++tj) {
              if (tile_skip[static_cast<std::size_t>(ti) + static_cast<std::size_t>(tj) * ntiles]) continue;
              const int j0 = pgg_tiles[tj].first;
              const int nj = pgg_tiles[tj].second - j0;
              process_tile_pair(i0, ni, gi0, n_si, d_a_si, j0, nj, gj0, n_sj, a_j);
            }
          }
        }
      }
    }
    if (bulk) {
      parallel_for(dev, 3 * act_occ, [=] __device__(i64 q) {
        d_phi1_tilde_bar[q] += phase[q % n_act + (q / act_occ) * n_act] * d_phi_tilde_bar[q % act_occ];
      });
    }
  }

  // 4. Assemble V_pgg_0 (nao x nocc_full) and V_pgg_1 (3 x nao x nocc_full) via blocked AO contractions.
  double* d_vpgg0 = v_pgg_0 ? ar.alloc_zero<double>(no_sz) : nullptr;
  double* d_vpgg1 = need_mag ? ar.alloc_zero<double>(3LL * no_sz) : nullptr;
  double* d_wr = need_mag ? ar.alloc_zero<double>(3LL * no_sz) : nullptr;
  double* d_ug = need_mag && !fused_mag ? ar.alloc_zero<double>(3LL * no_sz) : nullptr;
  double* d_proj = fused_mag ? ar.alloc<double>(4 * no_sz) : nullptr;
  {
    ArenaScope sc_ao(ar);
    const int blk = std::min(n_act, 1024);
    const i64 ld4_max = 4LL * blk;
    double* d_ao4 = ar.alloc<double>(ld4_max * nao);
    double* d_mo4 = ar.alloc<double>(ld4_max * nocc_full);
    double* d_ab4 = ar.alloc<double>(ld4_max * nocc_full);
    double* d_mor4 = need_mag ? ar.alloc<double>(3LL * ld4_max * nocc_full) : nullptr;
    double* d_moc1 = need_mag ? ar.alloc<double>(3LL * ld4_max * nocc_full) : nullptr;
    double* d_ab_tmp = need_mag ? ar.alloc<double>(ld4_max * nocc_full) : nullptr;
    double* d_sbar = need_mag ? ar.alloc<double>(6LL * blk) : nullptr;  // [rho_bar, gbx, gby, gbz, tau_bar, scale_s]
    const double rc2 = pgg_rho_cut * pgg_rho_cut;
    const bool has_rc = (pgg_rho_cut > 0.0);

    for (int g0 = 0; g0 < n_act; g0 += blk) {
      const int nb = std::min(blk, n_act - g0);
      const i64 ld4 = 4LL * nb;
      const i64 mo4_sz = ld4 * nocc_full;
      eval_basis_val_grad(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts_a + 4LL * g0, nb, d_ao4);
      gemm_f64(dev, 'N', 'N', 4 * nb, nocc_full, nao, 1.0, d_ao4, 4 * nb, d_co_full, nao, 0.0, d_mo4, 4 * nb);

      // Compute 0th-order scalar multipliers (rho_bar, gb, tau_bar, scale_s) and S_0, G_0 in d_ab4
      parallel_for(dev, nb, [=] __device__(i64 loc) {
        const i64 gi = g0 + loc;
        double rho = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, tau = 0.0, c_dot = 0.0;
        for (int m = 0; m < nocc_full; ++m) {
          const double* col = d_mo4 + static_cast<i64>(m) * ld4 + loc;
          const double p0 = col[0], px = col[nb], py = col[2LL * nb], pz = col[3LL * nb];
          rho += p0 * p0;
          gx += 2.0 * p0 * px;
          gy += 2.0 * p0 * py;
          gz += 2.0 * p0 * pz;
          tau += 0.5 * (px * px + py * py + pz * pz);
          const i64 pidx = gi + static_cast<i64>(m) * n_act;
          c_dot += d_phi_tilde_bar[pidx] * d_phi_tilde[pidx];
        }
        const double sig = gx * gx + gy * gy + gz * gz;
        double w_raw = 1.0, dw_dr = 0.0, dw_ds = 0.0, dw_dt = 0.0;
        if (!is_full_pgg) {
          w_iso_beta_val_deriv(rho, sig, tau, w_raw, dw_dr, dw_ds, dw_dt);
        }
        double s_vac = 1.0, ds_vac = 0.0;
        if (has_rc && rho > 0.0) {
          const double r2 = rho * rho;
          const double den = r2 + rc2;
          s_vac = r2 / den;
          ds_vac = (2.0 * rho * rc2) / (den * den);
        } else if (has_rc) {
          s_vac = 0.0;
        }
        const double w_eff = w_raw * s_vac;
        const double scale_s = (rho > 1e-16 && w_eff > 0.0) ? sqrt(w_eff / rho) : 0.0;
        const double rho_bar_norm = (rho > 1e-16) ? (-0.5 * c_dot / rho) : 0.0;
        const double weff_bar = (w_eff > 1e-30) ? (0.5 * c_dot / w_eff) : 0.0;
        const double rho_bar = rho_bar_norm + weff_bar * (s_vac * dw_dr + w_raw * ds_vac);
        const double sig_bar = weff_bar * s_vac * dw_ds;
        const double gbx = 2.0 * sig_bar * gx;
        const double gby = 2.0 * sig_bar * gy;
        const double gbz = 2.0 * sig_bar * gz;
        const double tau_bar = weff_bar * s_vac * dw_dt;
        if (need_mag) {
          d_sbar[6LL * loc + 0] = rho_bar;
          d_sbar[6LL * loc + 1] = gbx;
          d_sbar[6LL * loc + 2] = gby;
          d_sbar[6LL * loc + 3] = gbz;
          d_sbar[6LL * loc + 4] = tau_bar;
          d_sbar[6LL * loc + 5] = scale_s;
        }
        for (int m = 0; m < nocc_full; ++m) {
          const double* col = d_mo4 + static_cast<i64>(m) * ld4 + loc;
          const double p0 = col[0], px = col[nb], py = col[2LL * nb], pz = col[3LL * nb];
          const double ptb = d_phi_tilde_bar[gi + static_cast<i64>(m) * n_act];
          double* dst = d_ab4 + static_cast<i64>(m) * ld4 + loc;
          dst[0] = scale_s * ptb + 2.0 * rho_bar * p0 + 2.0 * (gbx * px + gby * py + gbz * pz);
          dst[nb] = 2.0 * gbx * p0 + tau_bar * px;
          dst[2LL * nb] = 2.0 * gby * p0 + tau_bar * py;
          dst[3LL * nb] = 2.0 * gbz * p0 + tau_bar * pz;
        }
      });

      if (fused_mag) {
        // Short output, long reduction: one CTA per (mu,m), accumulate W_r + U_g
        // with the same AO values and S/G factors used for V0.
        reduce_rows_k<4>(dev, no_sz, nb, [=] __device__(i64 out, i64 loc, double* acc) {
          const double* a = d_ao4 + (out % nao) * ld4 + loc;
          const double* f = d_ab4 + (out / nao) * ld4 + loc;
          const double v = a[0] * f[0] + a[nb] * f[nb] + a[2 * nb] * f[2 * nb] + a[3 * nb] * f[3 * nb];
          acc[0] += v;
          for (int d = 0; d < 3; ++d)
            acc[d + 1] += d_pts_a[4 * (g0 + loc) + d] * v + a[0] * f[(d + 1) * nb];
        }, d_proj);
        parallel_for(dev, no_sz, [=] __device__(i64 i) {
          if (d_vpgg0) d_vpgg0[i] += d_proj[4 * i];
          for (int d = 0; d < 3; ++d) d_wr[i + d * no_sz] += d_proj[4 * i + d + 1];
        });
      } else if (d_vpgg0) {
        gemm_f64(dev, 'T', 'N', nao, nocc_full, 4 * nb, 1.0, d_ao4, 4 * nb, d_ab4, 4 * nb, 1.0, d_vpgg0, nao);
      }

      if (need_mag) {
        // Contract contiguous direction panels in native FP64, even when
        // the merged product alone crosses the automatic Ozaki threshold.
        if (fused_mag) {
          gemm_batched(dev, 'N', 'N', 4 * nb, 3 * nocc_full, nao, 1.0, d_ao4, 4 * nb, 0, d_c0_r, nao, 0,
                       0.0, d_mor4, 4 * nb, 0, 1);
          gemm_batched(dev, 'N', 'N', 4 * nb, 3 * nocc_full, nao, 1.0, d_ao4, 4 * nb, 0, d_c1_o, nao, 0,
                       0.0, d_moc1, 4 * nb, 0, 1);
        } else for (int a = 0; a < 3; ++a) {
          parallel_for(dev, mo4_sz, [=] __device__(i64 idx) {
            const int row = static_cast<int>(idx % ld4);
            const int loc = row % nb;
            d_ab_tmp[idx] = d_pts_a[4LL * (g0 + loc) + a] * d_ab4[idx];
          });
          gemm_f64(dev, 'T', 'N', nao, nocc_full, 4 * nb, 1.0, d_ao4, 4 * nb, d_ab_tmp, 4 * nb, 1.0, d_wr + a * no_sz,
                   nao);
          gemm_f64(dev, 'T', 'N', nao, nocc_full, nb, 1.0, d_ao4, 4 * nb, d_ab4 + static_cast<i64>(a + 1) * nb, 4 * nb,
                   1.0, d_ug + a * no_sz, nao);
          gemm_f64(dev, 'N', 'N', 4 * nb, nocc_full, nao, 1.0, d_ao4, 4 * nb, d_c0_r + a * no_sz, nao, 0.0,
                   d_mor4 + a * mo4_sz, 4 * nb);
          gemm_f64(dev, 'N', 'N', 4 * nb, nocc_full, nao, 1.0, d_ao4, 4 * nb, d_c1_o + a * no_sz, nao, 0.0,
                   d_moc1 + a * mo4_sz, 4 * nb);
        }

        // Form S_1^x and G_1^x in d_ab_tmp and contract into d_vpgg1[x]
        for (int x = 0; x < 3; ++x) {
          const int y = (x + 1) % 3;
          const int z = (x + 2) % 3;
          const double* t1x = d_phi1_tilde_bar + x * act_occ;
          const double* moc1_x = d_moc1 + x * mo4_sz;
          const double* mory = d_mor4 + y * mo4_sz;
          const double* morz = d_mor4 + z * mo4_sz;
          parallel_for(dev, nb, [=] __device__(i64 loc) {
            const i64 gi = g0 + loc;
            const double ry = d_pts_a[4LL * gi + y];
            const double rz = d_pts_a[4LL * gi + z];
            const double rho_bar = d_sbar[6LL * loc + 0];
            const double gbx = d_sbar[6LL * loc + 1];
            const double gby = d_sbar[6LL * loc + 2];
            const double gbz = d_sbar[6LL * loc + 3];
            const double tau_bar = d_sbar[6LL * loc + 4];
            const double scale_s = d_sbar[6LL * loc + 5];

            double cd[3] = {0.0, 0.0, 0.0};
            if (current_mgga && tau_bar != 0.0) {
              const double r = d_rho_a[gi];
              if (r > 1e-14) {
                double jp[3] = {0.0, 0.0, 0.0};
                for (int m = 0; m < nocc_full; ++m) {
                  const i64 off = static_cast<i64>(m) * ld4 + loc;
                  const double p0 = d_mo4[off];
                  const double g0v[3] = {d_mo4[off + nb], d_mo4[off + 2LL * nb], d_mo4[off + 3LL * nb]};
                  const double pry = mory[off], prz = morz[off];
                  const double p1 = moc1_x[off] - 0.5 * (rz * pry - ry * prz);
                  for (int d = 0; d < 3; ++d) {
                    const i64 doff = off + static_cast<i64>(d + 1) * nb;
                    double dp1 = moc1_x[doff] - 0.5 * (rz * mory[doff] - ry * morz[doff]);
                    if (d == y) dp1 += -0.5 * rz * p0 + 0.5 * prz;
                    if (d == z) dp1 += +0.5 * ry * p0 - 0.5 * pry;
                    jp[d] += p0 * dp1 - p1 * g0v[d];
                  }
                }
                const double fac = -tau_bar / r;
                cd[0] = fac * jp[0];
                cd[1] = fac * jp[1];
                cd[2] = fac * jp[2];
              }
            }

            for (int m = 0; m < nocc_full; ++m) {
              const i64 off = static_cast<i64>(m) * ld4 + loc;
              const double p0 = d_mo4[off];
              const double g0v[3] = {d_mo4[off + nb], d_mo4[off + 2LL * nb], d_mo4[off + 3LL * nb]};
              const double pry = mory[off], prz = morz[off];
              const double p1 = moc1_x[off] - 0.5 * (rz * pry - ry * prz);
              double dp1[3];
              for (int d = 0; d < 3; ++d) {
                const i64 doff = off + static_cast<i64>(d + 1) * nb;
                double v = moc1_x[doff] - 0.5 * (rz * mory[doff] - ry * morz[doff]);
                if (d == y) v += -0.5 * rz * p0 + 0.5 * prz;
                if (d == z) v += +0.5 * ry * p0 - 0.5 * pry;
                dp1[d] = v;
              }
              const double g0_y = d_ab4[off + static_cast<i64>(y + 1) * nb];
              const double g0_z = d_ab4[off + static_cast<i64>(z + 1) * nb];
              const double t1b = t1x[gi + static_cast<i64>(m) * n_act];
              double* dst = d_ab_tmp + off;
              dst[0] = scale_s * t1b + 2.0 * rho_bar * p1 + 2.0 * (gbx * dp1[0] + gby * dp1[1] + gbz * dp1[2]) -
                       0.5 * (ry * g0_z - rz * g0_y) - (cd[0] * g0v[0] + cd[1] * g0v[1] + cd[2] * g0v[2]);
              dst[nb] = 2.0 * gbx * p1 + tau_bar * dp1[0] + cd[0] * p0;
              dst[2LL * nb] = 2.0 * gby * p1 + tau_bar * dp1[1] + cd[1] * p0;
              dst[3LL * nb] = 2.0 * gbz * p1 + tau_bar * dp1[2] + cd[2] * p0;
            }
          });
          if (fused_mag) {
            reduce_rows(dev, no_sz, ld4, [=] __device__(i64 out, i64 loc) {
              return d_ao4[(out % nao) * ld4 + loc] * d_ab_tmp[(out / nao) * ld4 + loc];
            }, d_proj);
            parallel_for(dev, no_sz, [=] __device__(i64 i) { d_vpgg1[x * no_sz + i] += d_proj[i]; });
          } else {
            gemm_f64(dev, 'T', 'N', nao, nocc_full, 4 * nb, 1.0, d_ao4, 4 * nb, d_ab_tmp, 4 * nb, 1.0,
                     d_vpgg1 + x * no_sz, nao);
          }
        }
      }
    }
  }

  // 5. Add exact AO-center London phase & covariant-gradient terms:
  //      V_pgg_1[x][mu, m] += 0.5 * R_{mu, y} * (W_r[z] + U_g[z]) - 0.5 * R_{mu, z} * (W_r[y] + U_g[y]).
  if (need_mag) {
    parallel_for(dev, 3LL * no_sz, [=] __device__(i64 idx) {
      const int x = static_cast<int>(idx / no_sz);
      const i64 rem = idx - static_cast<i64>(x) * no_sz;
      const int mu = static_cast<int>(rem % nao);
      const int y = (x + 1) % 3;
      const int z = (x + 2) % 3;
      const double ry = d_ao_r[3LL * mu + y];
      const double rz = d_ao_r[3LL * mu + z];
      const double wz = d_wr[z * no_sz + rem] + (d_ug ? d_ug[z * no_sz + rem] : 0.0);
      const double wy = d_wr[y * no_sz + rem] + (d_ug ? d_ug[y * no_sz + rem] : 0.0);
      d_vpgg1[idx] += 0.5 * (ry * wz - rz * wy);
    });
  }

  if (v_pgg_0) dev.download(v_pgg_0, d_vpgg0, static_cast<std::size_t>(no_sz) * sizeof(double));
  if (v_pgg_1) dev.download(v_pgg_1, d_vpgg1, static_cast<std::size_t>(3LL * no_sz) * sizeof(double));
}

void eval_thc_x_grad_atoms(const GtoDf& df_j, const GtoThc& thc_j, const double* d_x_bar_tot, const int* owner,
                           const double* vol, int natm, const double* atoms, const int* ao_atom, double* grad_atoms) {
  if (!grad_atoms || natm <= 0) return;
  std::memset(grad_atoms, 0, static_cast<std::size_t>(3 * natm) * sizeof(double));
  const int nao = df_j.nao();
  const int nmu = thc_j.nmu();
  if (nao <= 0 || nmu <= 0 || !d_x_bar_tot) return;
  LDFT_REQUIRE(owner != nullptr && vol != nullptr && atoms != nullptr && ao_atom != nullptr,
               "eval_thc_x_grad_atoms: null grid/atom metadata");
  LDFT_REQUIRE(thc_j.nao() == nao, "eval_thc_x_grad_atoms: thc_j nao mismatch");

  Device& dev = const_cast<GtoDf&>(df_j).device();
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

  const std::vector<double>& h_pts = thc_j.points();
  LDFT_REQUIRE(static_cast<int>(h_pts.size()) == 4 * nmu, "eval_thc_x_grad_atoms: invalid thc points size");

  double* d_pts = ar.alloc<double>(4LL * nmu);
  int* d_owner = ar.alloc<int>(nmu);
  double* d_vol = ar.alloc<double>(nmu);
  int* d_ao_atom = ar.alloc<int>(nao);
  double* d_gacc = ar.alloc_zero<double>(3LL * natm);
  double* d_f_becke = ar.alloc_zero<double>(nmu);

  dev.upload(d_pts, h_pts.data(), static_cast<std::size_t>(4LL * nmu) * sizeof(double));
  dev.upload(d_owner, owner, static_cast<std::size_t>(nmu) * sizeof(int));
  dev.upload(d_vol, vol, static_cast<std::size_t>(nmu) * sizeof(double));
  dev.upload(d_ao_atom, ao_atom, static_cast<std::size_t>(nao) * sizeof(int));

  // 1. Becke weight derivative: d(w_g^{1/4} chi_mu)/dw_g = (0.25 / w_g) X_{mu, g}
  const double* d_x_ao = thc_j.d_x_ao();
  const i64 nao64 = nao;
  parallel_for(dev, nmu, [=] __device__(i64 g) {
    double dot = 0.0;
    for (i64 mu = 0; mu < nao64; ++mu) {
      dot += d_x_ao[mu + g * nao64] * d_x_bar_tot[mu + g * nao64];
    }
    const double w = d_pts[4LL * g + 3];
    d_f_becke[g] = (w > 1.0e-30) ? (0.25 * dot / w) : 0.0;
  });
  // Unadjusted original Becke partitioning (matching PySCF gen_grid.get_partition default radii_adjust=None)
  std::vector<double> h_radii_zero(static_cast<std::size_t>(natm) * natm, 0.0);
  accum_becke_weight_grad(dev, nmu, d_pts, d_owner, d_vol, d_f_becke, natm, atoms, h_radii_zero.data(), d_gacc);

  // 2. AO-center (-t) and moving-THC-grid-point (+t) derivatives of X_{mu, g} = w_g^{1/4} chi_mu(r_g - R_mu)
  bool orb_cart = false;
  const std::vector<int> h_orb_sph = shell_sph_offsets(df_j.orbital_host(), orb_cart);
  int* d_orb_sph = ar.alloc<int>(static_cast<i64>(h_orb_sph.size()));
  dev.upload(d_orb_sph, h_orb_sph.data(), h_orb_sph.size() * sizeof(int));

  const int blk = std::min(nmu, 2048);
  double* d_ao4 = ar.alloc<double>(4LL * blk * nao);
  for (int g0 = 0; g0 < nmu; g0 += blk) {
    const int nb = std::min(blk, nmu - g0);
    const i64 ld4 = 4LL * nb;
    eval_basis_val_grad(dev, df_j.orbital_basis(), d_orb_sph, orb_cart, d_pts + 4LL * g0, nb, d_ao4);
    parallel_for(dev, static_cast<i64>(nb) * nao, [=] __device__(i64 idx) {
      const int loc = static_cast<int>(idx % nb);
      const int mu = static_cast<int>(idx / nb);
      const i64 g = g0 + loc;
      const double xb = d_x_bar_tot[mu + g * nao64];
      if (xb == 0.0) return;
      const double w = d_pts[4LL * g + 3];
      const double fac = (w > 0.0) ? (xb * sqrt(sqrt(w))) : 0.0;
      const double* col = d_ao4 + static_cast<i64>(mu) * ld4 + loc;
      const double tx = fac * col[nb];
      const double ty = fac * col[2LL * nb];
      const double tz = fac * col[3LL * nb];
      const int at_mu = d_ao_atom[mu];
      const int at_g = d_owner[g];
      atomicAdd(&d_gacc[3 * at_mu + 0], -tx);
      atomicAdd(&d_gacc[3 * at_mu + 1], -ty);
      atomicAdd(&d_gacc[3 * at_mu + 2], -tz);
      if (at_g >= 0) {
        atomicAdd(&d_gacc[3 * at_g + 0], +tx);
        atomicAdd(&d_gacc[3 * at_g + 1], +ty);
        atomicAdd(&d_gacc[3 * at_g + 2], +tz);
      }
    });
  }

  dev.download(grad_atoms, d_gacc, static_cast<std::size_t>(3 * natm) * sizeof(double));
}

}  // namespace ldft::gto
