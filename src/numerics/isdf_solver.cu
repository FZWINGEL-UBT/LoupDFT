// Layer 1 (numerics): GPU Periodic Bloch-ISDF solver implementation.
//
// References:
//   - Lu & Ying, J. Comput. Phys. 302, 329 (2015) — Interpolative Separable Density Fitting (ISDF).
//   - Hu, Lin & Yang, J. Chem. Theory Comput. 13, 5420 (2017) — Separable pair-overlap normal equations
//     M = P^o o P^v and G = P^o_S o P^v_S in O(N_k N_fft N_mu) without forming N_o N_v pair products.
//   - Dong, Hu & Lin, J. Chem. Theory Comput. 14, 1311 (2018) — Weighted K-means / Centroidal Voronoi
//     Tessellation (CVT) interpolating point selection for periodic plane-wave DFT.
//   - Malone, Zhang & Morales, J. Chem. Theory Comput. 15, 256 (2019) — Periodic Bloch-ISDF.
//   - Yeh & Morales, J. Chem. Theory Comput. 19, 6197 (2023) — Bloch-ISDF with k-mesh FFT convolution.
#include "numerics/isdf_solver.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/host_lapack.hpp"
#include "numerics/ozaki.hpp"

namespace ldft {
namespace {

static_assert(sizeof(unsigned long long) == 8 && sizeof(long long) == 8,
              "isdf_solver requires 64-bit long long");

constexpr int kBlock256 = 256;
constexpr int kRedBlocks = 256;
constexpr int kCholBlock = 32;
constexpr long long kIsdfKmeshPlanTag = 2;
constexpr double kDblMaxFinite = 1.7976931348623157e+308;

// -----------------------------------------------------------------------------
// Portable scalar / complex helpers (zero std:: calls inside device code)
// -----------------------------------------------------------------------------

struct Lattice3x3f {
  float h0, h1, h2;  // a1 (column 0)
  float h3, h4, h5;  // a2 (column 1)
  float h6, h7, h8;  // a3 (column 2)
};

Lattice3x3f make_lattice_f32(const double h[9]) {
  if (!h) return {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  const double det = h[0] * (h[4] * h[8] - h[5] * h[7]) -
                     h[3] * (h[1] * h[8] - h[2] * h[7]) +
                     h[6] * (h[1] * h[5] - h[2] * h[4]);
  if (!std::isfinite(det) || std::abs(det) < 1.0e-30) {
    return {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  }
  return {static_cast<float>(h[0]), static_cast<float>(h[1]), static_cast<float>(h[2]),
          static_cast<float>(h[3]), static_cast<float>(h[4]), static_cast<float>(h[5]),
          static_cast<float>(h[6]), static_cast<float>(h[7]), static_cast<float>(h[8])};
}

__device__ __forceinline__ float wrap_frac_f(float df) { return df - floorf(df + 0.5f); }

__device__ __forceinline__ float periodic_dist2_f(const Lattice3x3f& lat, float dfx, float dfy, float dfz) {
  dfx = wrap_frac_f(dfx);
  dfy = wrap_frac_f(dfy);
  dfz = wrap_frac_f(dfz);
  const float dx = lat.h0 * dfx + lat.h3 * dfy + lat.h6 * dfz;
  const float dy = lat.h1 * dfx + lat.h4 * dfy + lat.h7 * dfz;
  const float dz = lat.h2 * dfx + lat.h5 * dfy + lat.h8 * dfz;
  return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ double sanitize_pos_weight(double x) {
  return (x > 0.0 && x <= kDblMaxFinite) ? x : 0.0;
}

LDFT_HD inline double conj_val(double x) { return x; }
LDFT_HD inline c64 conj_val(c64 x) { return conj(x); }
LDFT_HD inline double real_part(double x) { return x; }
LDFT_HD inline double real_part(c64 x) { return x.re; }
LDFT_HD inline double abs2_val(double x) { return x * x; }
LDFT_HD inline double abs2_val(c64 x) { return x.re * x.re + x.im * x.im; }
LDFT_HD inline double conj_mul_val(double a, double b) { return a * b; }
LDFT_HD inline c64 conj_mul_val(c64 a, c64 b) { return conj_mul(a, b); }
LDFT_HD inline double avg_herm(double a, double b) { return 0.5 * (a + b); }
LDFT_HD inline c64 avg_herm(c64 a, c64 b) { return {0.5 * (a.re + b.re), 0.5 * (a.im - b.im)}; }
LDFT_HD inline double make_real_diag(double a) { return a; }
LDFT_HD inline c64 make_real_diag(c64 a) { return {a.re, 0.0}; }

template <class Dst, class Src>
LDFT_HD inline Dst cast_elem(Src x);

template <> LDFT_HD inline double cast_elem<double, double>(double x) { return x; }
template <> LDFT_HD inline float cast_elem<float, double>(double x) { return static_cast<float>(x); }
template <> LDFT_HD inline double cast_elem<double, float>(float x) { return static_cast<double>(x); }
template <> LDFT_HD inline c64 cast_elem<c64, c64>(c64 x) { return x; }
template <> LDFT_HD inline c32 cast_elem<c32, c64>(c64 x) { return {static_cast<float>(x.re), static_cast<float>(x.im)}; }
template <> LDFT_HD inline c64 cast_elem<c64, c32>(c32 x) { return {static_cast<double>(x.re), static_cast<double>(x.im)}; }

template <class T>
struct ScalarTraits;

template <>
struct ScalarTraits<double> {
  using Low = float;
  static constexpr char kOpH = 'T';
  LDFT_HD static inline double zero() { return 0.0; }
  LDFT_HD static inline double one() { return 1.0; }
  LDFT_HD static inline double neg_one() { return -1.0; }
  LDFT_HD static inline float zero_low() { return 0.0f; }
  LDFT_HD static inline float one_low() { return 1.0f; }
  static inline void gemm(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha,
                          const double* a, int lda, const double* b, int ldb, double beta,
                          double* c, int ldc) {
    gemm_f64(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }
  static inline void gemm_low(Device& dev, char op_a, char op_b, int m, int n, int k, float alpha,
                              const float* a, int lda, const float* b, int ldb, float beta,
                              float* c, int ldc) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
  }
};

template <>
struct ScalarTraits<c64> {
  using Low = c32;
  static constexpr char kOpH = 'C';
  LDFT_HD static inline c64 zero() { return {0.0, 0.0}; }
  LDFT_HD static inline c64 one() { return {1.0, 0.0}; }
  LDFT_HD static inline c64 neg_one() { return {-1.0, 0.0}; }
  LDFT_HD static inline c32 zero_low() { return {0.0f, 0.0f}; }
  LDFT_HD static inline c32 one_low() { return {1.0f, 0.0f}; }
  static inline void gemm(Device& dev, char op_a, char op_b, int m, int n, int k, c64 alpha,
                          const c64* a, int lda, const c64* b, int ldb, c64 beta,
                          c64* c, int ldc) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
  }
  static inline void gemm_low(Device& dev, char op_a, char op_b, int m, int n, int k, c32 alpha,
                              const c32* a, int lda, const c32* b, int ldb, c32 beta,
                              c32* c, int ldc) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
  }
};

// -----------------------------------------------------------------------------
// 1. Deterministic GPU Periodic Weighted K-Means / CVT kernels (Dong-Hu-Lin 2018)
// -----------------------------------------------------------------------------

// Deterministic block-level argmax of sanitized non-negative weights (ties broken by smallest index).
__global__ LDFT_HIP_BOUNDS(kBlock256) void max_weight_kernel(int nfft, const double* __restrict__ d_weight,
                                                             double* __restrict__ d_blk_val,
                                                             int* __restrict__ d_blk_idx) {
  __shared__ double sh_v[kBlock256];
  __shared__ int sh_i[kBlock256];
  double best_v = -1.0;
  int best_i = -1;
  const int stride = static_cast<int>(gridDim.x) * kBlock256;
  for (int r = static_cast<int>(blockIdx.x) * kBlock256 + static_cast<int>(threadIdx.x); r < nfft; r += stride) {
    const double w = sanitize_pos_weight(d_weight[r]);
    if (w > best_v || (w == best_v && (best_i < 0 || r < best_i))) {
      best_v = w;
      best_i = r;
    }
  }
  const int t = static_cast<int>(threadIdx.x);
  sh_v[t] = best_v;
  sh_i[t] = best_i;
  __syncthreads();
  for (int s = kBlock256 / 2; s > 0; s >>= 1) {
    if (t < s && sh_i[t + s] >= 0 &&
        (sh_i[t] < 0 || sh_v[t + s] > sh_v[t] ||
         (sh_v[t + s] == sh_v[t] && sh_i[t + s] < sh_i[t]))) {
      sh_v[t] = sh_v[t + s];
      sh_i[t] = sh_i[t + s];
    }
    __syncthreads();
  }
  if (t == 0) {
    d_blk_val[blockIdx.x] = sh_v[0];
    d_blk_idx[blockIdx.x] = sh_i[0];
  }
}

// Fused FP32 min-distance update + weighted/unweighted farthest-point block argmax (zero host sync per seed).
// FP32 periodic distances run at full 64x ALU rate on consumer/workstation GPUs (sm_86/sm_89/sm_120)
// with 24-bit precision (~1e-7 fractional, >10^4x finer than any FFT voxel).
__global__ LDFT_HIP_BOUNDS(kBlock256) void kmeans_seed_step_kernel(
    int nfft, int nx, int ny, int nz, Lattice3x3f lat,
    const float* __restrict__ d_wn, float* __restrict__ d_min_d2,
    const float* __restrict__ d_cx, const float* __restrict__ d_cy, const float* __restrict__ d_cz,
    int prev_m, float* __restrict__ d_blk_s1, int* __restrict__ d_blk_i1,
    float* __restrict__ d_blk_s2, int* __restrict__ d_blk_i2) {
  __shared__ float sh_s1[kBlock256];
  __shared__ float sh_s2[kBlock256];
  __shared__ int sh_i1[kBlock256];
  __shared__ int sh_i2[kBlock256];

  const float pcx = d_cx[prev_m];
  const float pcy = d_cy[prev_m];
  const float pcz = d_cz[prev_m];
  const float inv_nx = 1.0f / static_cast<float>(nx);
  const float inv_ny = 1.0f / static_cast<float>(ny);
  const float inv_nz = 1.0f / static_cast<float>(nz);

  float best_s1 = -1.0f, best_s2 = -1.0f;
  int best_i1 = -1, best_i2 = -1;
  const int stride = static_cast<int>(gridDim.x) * kBlock256;
  for (int r = static_cast<int>(blockIdx.x) * kBlock256 + static_cast<int>(threadIdx.x); r < nfft; r += stride) {
    float md = d_min_d2[r];
    if (md < 0.0f) continue;
    const int iz = r % nz;
    const int tmp = r / nz;
    const int iy = tmp % ny;
    const int ix = tmp / ny;
    const float d2 = periodic_dist2_f(lat, ix * inv_nx - pcx, iy * inv_ny - pcy, iz * inv_nz - pcz);
    if (d2 < md) {
      md = d2;
      d_min_d2[r] = md;
    }
    const float s1 = d_wn[r] * md;
    if (s1 > best_s1 || (s1 == best_s1 && (best_i1 < 0 || r < best_i1))) {
      best_s1 = s1;
      best_i1 = r;
    }
    if (md > best_s2 || (md == best_s2 && (best_i2 < 0 || r < best_i2))) {
      best_s2 = md;
      best_i2 = r;
    }
  }

  const int t = static_cast<int>(threadIdx.x);
  sh_s1[t] = best_s1;
  sh_i1[t] = best_i1;
  sh_s2[t] = best_s2;
  sh_i2[t] = best_i2;
  __syncthreads();

  for (int s = kBlock256 / 2; s > 0; s >>= 1) {
    if (t < s) {
      if (sh_i1[t + s] >= 0 &&
          (sh_i1[t] < 0 || sh_s1[t + s] > sh_s1[t] ||
           (sh_s1[t + s] == sh_s1[t] && sh_i1[t + s] < sh_i1[t]))) {
        sh_s1[t] = sh_s1[t + s];
        sh_i1[t] = sh_i1[t + s];
      }
      if (sh_i2[t + s] >= 0 &&
          (sh_i2[t] < 0 || sh_s2[t + s] > sh_s2[t] ||
           (sh_s2[t + s] == sh_s2[t] && sh_i2[t + s] < sh_i2[t]))) {
        sh_s2[t] = sh_s2[t + s];
        sh_i2[t] = sh_i2[t + s];
      }
    }
    __syncthreads();
  }

  if (t == 0) {
    d_blk_s1[blockIdx.x] = sh_s1[0];
    d_blk_i1[blockIdx.x] = sh_i1[0];
    d_blk_s2[blockIdx.x] = sh_s2[0];
    d_blk_i2[blockIdx.x] = sh_i2[0];
  }
}

// Single-block deterministic reduction across partial block argmaxes -> writes seed `m`.
__global__ LDFT_HIP_BOUNDS(kBlock256) void kmeans_seed_finalize_kernel(
    int nb, int nx, int ny, int nz, int m,
    const float* __restrict__ d_blk_s1, const int* __restrict__ d_blk_i1,
    const float* __restrict__ d_blk_s2, const int* __restrict__ d_blk_i2,
    float* __restrict__ d_min_d2, int* __restrict__ d_seed_idx,
    float* __restrict__ d_cx, float* __restrict__ d_cy, float* __restrict__ d_cz) {
  __shared__ float sh_s1[kBlock256];
  __shared__ float sh_s2[kBlock256];
  __shared__ int sh_i1[kBlock256];
  __shared__ int sh_i2[kBlock256];

  const int t = static_cast<int>(threadIdx.x);
  if (t < nb) {
    sh_s1[t] = d_blk_s1[t];
    sh_i1[t] = d_blk_i1[t];
    sh_s2[t] = d_blk_s2[t];
    sh_i2[t] = d_blk_i2[t];
  } else {
    sh_s1[t] = -1.0f;
    sh_i1[t] = -1;
    sh_s2[t] = -1.0f;
    sh_i2[t] = -1;
  }
  __syncthreads();

  for (int s = kBlock256 / 2; s > 0; s >>= 1) {
    if (t < s) {
      if (sh_i1[t + s] >= 0 &&
          (sh_i1[t] < 0 || sh_s1[t + s] > sh_s1[t] ||
           (sh_s1[t + s] == sh_s1[t] && sh_i1[t + s] < sh_i1[t]))) {
        sh_s1[t] = sh_s1[t + s];
        sh_i1[t] = sh_i1[t + s];
      }
      if (sh_i2[t + s] >= 0 &&
          (sh_i2[t] < 0 || sh_s2[t + s] > sh_s2[t] ||
           (sh_s2[t + s] == sh_s2[t] && sh_i2[t + s] < sh_i2[t]))) {
        sh_s2[t] = sh_s2[t + s];
        sh_i2[t] = sh_i2[t + s];
      }
    }
    __syncthreads();
  }

  if (t == 0) {
    const int chosen = (sh_i1[0] >= 0 && sh_s1[0] > 0.0f) ? sh_i1[0] : sh_i2[0];
    d_seed_idx[m] = chosen;
    d_min_d2[chosen] = -1.0f;
    const int iz = chosen % nz;
    const int tmp = chosen / nz;
    const int iy = tmp % ny;
    const int ix = tmp / ny;
    d_cx[m] = static_cast<float>(ix) / static_cast<float>(nx);
    d_cy[m] = static_cast<float>(iy) / static_cast<float>(ny);
    d_cz[m] = static_cast<float>(iz) / static_cast<float>(nz);
  }
}

// Shared-memory tiled FP32 periodic Voronoi assignment + bit-reproducible 64-bit fixed-point
// accumulation of weighted minimum-image displacements relative to each centroid.
__global__ LDFT_HIP_BOUNDS(kBlock256) void kmeans_assign_accum_kernel(
    int nfft, int nx, int ny, int nz, Lattice3x3f lat, int nmu, double q_scale,
    const float* __restrict__ d_wn,
    const float* __restrict__ d_cx, const float* __restrict__ d_cy, const float* __restrict__ d_cz,
    unsigned long long* __restrict__ d_acc) {
  __shared__ float sh_cx[kBlock256];
  __shared__ float sh_cy[kBlock256];
  __shared__ float sh_cz[kBlock256];

  const int r = static_cast<int>(blockIdx.x) * kBlock256 + static_cast<int>(threadIdx.x);
  const bool valid = (r < nfft);
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  if (valid) {
    const int iz = r % nz;
    const int tmp = r / nz;
    const int iy = tmp % ny;
    const int ix = tmp / ny;
    fx = static_cast<float>(ix) / static_cast<float>(nx);
    fy = static_cast<float>(iy) / static_cast<float>(ny);
    fz = static_cast<float>(iz) / static_cast<float>(nz);
  }

  float best_d2 = 1.0e30f;
  float best_dfx = 0.0f, best_dfy = 0.0f, best_dfz = 0.0f;
  int best_mu = 0;

  const int t = static_cast<int>(threadIdx.x);
  for (int mu0 = 0; mu0 < nmu; mu0 += kBlock256) {
    const int tile = (nmu - mu0 < kBlock256) ? (nmu - mu0) : kBlock256;
    if (t < tile) {
      sh_cx[t] = d_cx[mu0 + t];
      sh_cy[t] = d_cy[mu0 + t];
      sh_cz[t] = d_cz[mu0 + t];
    }
    __syncthreads();
    if (valid) {
      for (int j = 0; j < tile; ++j) {
        const float dfx = wrap_frac_f(fx - sh_cx[j]);
        const float dfy = wrap_frac_f(fy - sh_cy[j]);
        const float dfz = wrap_frac_f(fz - sh_cz[j]);
        const float dx = lat.h0 * dfx + lat.h3 * dfy + lat.h6 * dfz;
        const float dy = lat.h1 * dfx + lat.h4 * dfy + lat.h7 * dfz;
        const float dz = lat.h2 * dfx + lat.h5 * dfy + lat.h8 * dfz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
          best_d2 = d2;
          best_mu = mu0 + j;
          best_dfx = dfx;
          best_dfy = dfy;
          best_dfz = dfz;
        }
      }
    }
    __syncthreads();
  }

  if (valid) {
    const double wn = static_cast<double>(d_wn[r]);
    if (wn > 0.0) {
      const long long qw = static_cast<long long>(floor(wn * q_scale + 0.5));
      if (qw > 0) {
        const long long qdx = static_cast<long long>(floor(wn * static_cast<double>(best_dfx) * q_scale + 0.5));
        const long long qdy = static_cast<long long>(floor(wn * static_cast<double>(best_dfy) * q_scale + 0.5));
        const long long qdz = static_cast<long long>(floor(wn * static_cast<double>(best_dfz) * q_scale + 0.5));
        const i64 base = static_cast<i64>(best_mu) * 4;
        atomicAdd(&d_acc[base + 0], static_cast<unsigned long long>(qdx));
        atomicAdd(&d_acc[base + 1], static_cast<unsigned long long>(qdy));
        atomicAdd(&d_acc[base + 2], static_cast<unsigned long long>(qdz));
        atomicAdd(&d_acc[base + 3], static_cast<unsigned long long>(qw));
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 2. Deterministic GPU Blocked Pivoted Cholesky on G = P^o o P^v
// -----------------------------------------------------------------------------

// Fused forward triangular solve L_1 R^H = S_blk + factor store + Schur residual diagonal update.
// R is b x b lower-triangular (col-major, b <= kCholBlock = 32) with real positive diagonal.
template <class T, class LS>
__global__ LDFT_HIP_BOUNDS(kBlock256) void pivoted_chol_panel_solve_kernel(
    int nfft, int m0, int b,
    const T* __restrict__ d_g_blk, const typename ScalarTraits<T>::Low* __restrict__ d_corr_low,
    const T* __restrict__ d_R, LS* __restrict__ d_L, double* __restrict__ d_diag) {
  __shared__ T sh_R[kCholBlock * kCholBlock];
  __shared__ double sh_inv_diag[kCholBlock];

  const int t = static_cast<int>(threadIdx.x);
  for (int idx = t; idx < b * b; idx += kBlock256) {
    sh_R[idx] = d_R[idx];
  }
  if (t < b) {
    const double d = real_part(d_R[t + t * b]);
    sh_inv_diag[t] = (d > 0.0) ? (1.0 / d) : 0.0;
  }
  __syncthreads();

  const int r = static_cast<int>(blockIdx.x) * kBlock256 + t;
  if (r >= nfft) return;

  double diag_sub = 0.0;
  for (int j = 0; j < b; ++j) {
    T val = d_g_blk[r + static_cast<i64>(j) * nfft];
    if (d_corr_low != nullptr) {
      val = val - cast_elem<T>(d_corr_low[r + static_cast<i64>(j) * nfft]);
    }
    for (int p = 0; p < j; ++p) {
      const T l_rp = cast_elem<T>(d_L[r + static_cast<i64>(m0 + p) * nfft]);
      const T r_jp_conj = conj_val(sh_R[j + p * b]);
      val = val - l_rp * r_jp_conj;
    }
    const T l_rj = val * sh_inv_diag[j];
    d_L[r + static_cast<i64>(m0 + j) * nfft] = cast_elem<LS>(l_rj);
    diag_sub += abs2_val(l_rj);
  }

  const double old_d = d_diag[r];
  if (old_d >= 0.0) {
    const double new_d = old_d - diag_sub;
    d_diag[r] = (new_d > 0.0) ? new_d : 0.0;
  }
}

template <class T, class LowT>
void sub_low_to_high(const Device& dev, i64 count, T* d_dst, const LowT* d_src) {
  parallel_for(dev, count, [=] __device__(i64 q) { d_dst[q] = d_dst[q] - cast_elem<T>(d_src[q]); });
}

template <class T, class LS>
int run_blocked_pivoted_chol(Device& dev, int nfft, int n_occ_tot, int n_vir_tot,
                             const T* d_u_occ, const T* d_u_vir,
                             double* d_diag, std::vector<double>& h_diag,
                             int limit, double d_max0, double thresh, int* d_out_idx) {
  using Traits = ScalarTraits<T>;
  using LowT = typename Traits::Low;
  constexpr bool kLowStorage = !std::is_same_v<LS, T>;

  ArenaScope scope(dev.arena());
  const int kCandMax = std::min(nfft, 8 * kCholBlock);

  LS* d_L = dev.arena().alloc<LS>(static_cast<i64>(nfft) * limit);
  int* d_cand_idx = dev.arena().alloc<int>(kCandMax);
  int* d_piv_idx = dev.arena().alloc<int>(kCholBlock);
  T* d_u_occ_C = dev.arena().alloc<T>(static_cast<i64>(kCandMax) * n_occ_tot);
  T* d_u_vir_C = dev.arena().alloc<T>(static_cast<i64>(kCandMax) * n_vir_tot);
  T* d_po_CC = dev.arena().alloc<T>(static_cast<i64>(kCandMax) * kCandMax);
  T* d_pv_CC = dev.arena().alloc<T>(static_cast<i64>(kCandMax) * kCandMax);
  T* d_S_CC = dev.arena().alloc<T>(static_cast<i64>(kCandMax) * kCandMax);
  LS* d_L0_C = dev.arena().alloc<LS>(static_cast<i64>(kCandMax) * limit);
  LS* d_L0_P = dev.arena().alloc<LS>(static_cast<i64>(kCholBlock) * limit);
  T* d_w_occ = dev.arena().alloc<T>(static_cast<i64>(n_occ_tot) * kCholBlock);
  T* d_w_vir = dev.arena().alloc<T>(static_cast<i64>(n_vir_tot) * kCholBlock);
  T* d_po_blk = dev.arena().alloc<T>(static_cast<i64>(nfft) * kCholBlock);
  T* d_pv_blk = dev.arena().alloc<T>(static_cast<i64>(nfft) * kCholBlock);
  T* d_g_blk = dev.arena().alloc<T>(static_cast<i64>(nfft) * kCholBlock);
  T* d_R = dev.arena().alloc<T>(static_cast<i64>(kCholBlock) * kCholBlock);

  [[maybe_unused]] LowT* d_corr_CC =
      kLowStorage ? dev.arena().alloc<LowT>(static_cast<i64>(kCandMax) * kCandMax) : nullptr;
  [[maybe_unused]] LowT* d_corr_blk =
      kLowStorage ? dev.arena().alloc<LowT>(static_cast<i64>(nfft) * kCholBlock) : nullptr;

  std::vector<int> h_pivots;
  h_pivots.reserve(static_cast<std::size_t>(limit));
  std::vector<int> cand;
  cand.reserve(static_cast<std::size_t>(nfft));
  std::vector<T> h_S(static_cast<std::size_t>(kCandMax) * kCandMax);
  std::vector<T> h_L_inner(static_cast<std::size_t>(kCandMax) * kCholBlock);
  std::vector<T> h_R(static_cast<std::size_t>(kCholBlock) * kCholBlock);
  std::vector<uint8_t> active(static_cast<std::size_t>(kCandMax));

  const double floor_eps = 1.0e-15 * d_max0;
  int n_sel = 0;
  int retries = 0;

  while (n_sel < limit) {
    cand.clear();
    for (int r = 0; r < nfft; ++r) {
      if (h_diag[r] > thresh && h_diag[r] > floor_eps) cand.push_back(r);
    }
    if (cand.empty()) break;

    auto cmp_diag = [&](int a, int b) {
      if (h_diag[a] != h_diag[b]) return h_diag[a] > h_diag[b];
      return a < b;
    };

    bool all_in_cand = true;
    double tau_C = thresh;
    if (static_cast<int>(cand.size()) > kCandMax) {
      std::nth_element(cand.begin(), cand.begin() + kCandMax, cand.end(), cmp_diag);
      tau_C = h_diag[cand[kCandMax]];
      cand.resize(static_cast<std::size_t>(kCandMax));
      all_in_cand = false;
    }
    std::sort(cand.begin(), cand.end(), cmp_diag);
    const int C = static_cast<int>(cand.size());
    dev.upload(d_cand_idx, cand.data(), static_cast<std::size_t>(C) * sizeof(int));

    // Gather candidate orbital rows and build exact C x C Schur complement S_CC = G_CC - L0_C L0_C^H.
    parallel_for(dev, static_cast<i64>(C) * n_occ_tot, [=] __device__(i64 q) {
      const int i = static_cast<int>(q % C);
      const int p = static_cast<int>(q / C);
      d_u_occ_C[q] = d_u_occ[d_cand_idx[i] + static_cast<i64>(p) * nfft];
    });
    parallel_for(dev, static_cast<i64>(C) * n_vir_tot, [=] __device__(i64 q) {
      const int i = static_cast<int>(q % C);
      const int p = static_cast<int>(q / C);
      d_u_vir_C[q] = d_u_vir[d_cand_idx[i] + static_cast<i64>(p) * nfft];
    });

    Traits::gemm(dev, 'N', Traits::kOpH, C, C, n_occ_tot, Traits::one(),
                 d_u_occ_C, C, d_u_occ_C, C, Traits::zero(), d_po_CC, C);
    Traits::gemm(dev, 'N', Traits::kOpH, C, C, n_vir_tot, Traits::one(),
                 d_u_vir_C, C, d_u_vir_C, C, Traits::zero(), d_pv_CC, C);
    parallel_for(dev, static_cast<i64>(C) * C, [=] __device__(i64 q) {
      d_S_CC[q] = conj_mul_val(d_po_CC[q], d_pv_CC[q]);
    });

    if (n_sel > 0) {
      parallel_for(dev, static_cast<i64>(C) * n_sel, [=] __device__(i64 q) {
        const int i = static_cast<int>(q % C);
        const int col = static_cast<int>(q / C);
        d_L0_C[q] = d_L[d_cand_idx[i] + static_cast<i64>(col) * nfft];
      });
      if constexpr (!kLowStorage) {
        Traits::gemm(dev, 'N', Traits::kOpH, C, C, n_sel, Traits::neg_one(),
                     d_L0_C, C, d_L0_C, C, Traits::one(), d_S_CC, C);
      } else {
        Traits::gemm_low(dev, 'N', Traits::kOpH, C, C, n_sel, Traits::one_low(),
                         d_L0_C, C, d_L0_C, C, Traits::zero_low(), d_corr_CC, C);
        sub_low_to_high(dev, static_cast<i64>(C) * C, d_S_CC, d_corr_CC);
      }
    }

    dev.download(h_S.data(), d_S_CC, static_cast<std::size_t>(C) * C * sizeof(T));

    // Explicitly Hermitianize/symmetrize S_CC and refresh candidate diagonals to eliminate roundoff drift.
    for (int j = 0; j < C; ++j) {
      const double dj = std::max(0.0, real_part(h_S[j + static_cast<std::size_t>(j) * C]));
      h_S[j + static_cast<std::size_t>(j) * C] = make_real_diag(h_S[j + static_cast<std::size_t>(j) * C]);
      if (real_part(h_S[j + static_cast<std::size_t>(j) * C]) < 0.0) {
        h_S[j + static_cast<std::size_t>(j) * C] = Traits::zero();
      }
      h_diag[cand[j]] = dj;
      for (int i = 0; i < j; ++i) {
        const std::size_t idx1 = static_cast<std::size_t>(j) * C + i;
        const std::size_t idx2 = static_cast<std::size_t>(i) * C + j;
        const T a = avg_herm(h_S[idx1], h_S[idx2]);
        h_S[idx1] = a;
        h_S[idx2] = conj_val(a);
      }
    }

    // Exact certified inner pivoted Cholesky inside the C x C Schur complement.
    // Because residual diagonals are monotonically non-increasing, any pivot with diagonal > tau_C
    // is provably identical to the global maximum diagonal over all nfft grid points.
    std::fill(active.begin(), active.begin() + C, static_cast<uint8_t>(1));
    int piv_local[kCholBlock];
    int piv_grid[kCholBlock];
    const int max_b = std::min(kCholBlock, limit - n_sel);
    int b = 0;
    double d_panel_0 = 0.0;

    for (int k = 0; k < max_b; ++k) {
      int best_i = -1;
      double d_best = -1.0;
      for (int i = 0; i < C; ++i) {
        if (!active[i]) continue;
        const double di = real_part(h_S[i + static_cast<std::size_t>(i) * C]);
        if (di > d_best || (di == d_best && (best_i < 0 || cand[i] < cand[best_i]))) {
          d_best = di;
          best_i = i;
        }
      }
      if (best_i < 0 || d_best <= thresh || d_best <= floor_eps) break;
      if (k == 0) {
        if (!all_in_cand && d_best < tau_C) break;
        d_panel_0 = d_best;
      } else {
        if (!all_in_cand && d_best <= tau_C) break;
        if (d_best < 1.0e-6 * d_panel_0) break;  // keep panel factor R well-conditioned (kappa <= 1e3)
      }

      piv_local[b] = best_i;
      piv_grid[b] = cand[best_i];
      active[best_i] = 0;

      const double inv_r = 1.0 / std::sqrt(d_best);
      for (int i = 0; i < C; ++i) {
        h_L_inner[i + static_cast<std::size_t>(b) * C] =
            h_S[i + static_cast<std::size_t>(best_i) * C] * inv_r;
      }
      h_L_inner[best_i + static_cast<std::size_t>(b) * C] = Traits::one() * std::sqrt(d_best);

      // Rank-1 update of active Schur complement entries.
      for (int j = 0; j < C; ++j) {
        if (!active[j]) continue;
        const T lj_conj = conj_val(h_L_inner[j + static_cast<std::size_t>(b) * C]);
        for (int i = 0; i < C; ++i) {
          if (!active[i]) continue;
          h_S[i + static_cast<std::size_t>(j) * C] =
              h_S[i + static_cast<std::size_t>(j) * C] -
              h_L_inner[i + static_cast<std::size_t>(b) * C] * lj_conj;
        }
      }
      h_S[best_i + static_cast<std::size_t>(best_i) * C] = Traits::zero();
      ++b;
    }

    if (b == 0) {
      if (!all_in_cand && retries < 8) {
        ++retries;
        dev.upload(d_diag, h_diag.data(), static_cast<std::size_t>(nfft) * sizeof(double));
        continue;
      }
      break;
    }
    retries = 0;

    // Extract lower-triangular b x b factor R (col-major, S_{P,P} = R R^H).
    std::fill(h_R.begin(), h_R.begin() + static_cast<std::size_t>(b) * b, Traits::zero());
    for (int col = 0; col < b; ++col) {
      for (int row = col; row < b; ++row) {
        h_R[row + static_cast<std::size_t>(col) * b] =
            h_L_inner[piv_local[row] + static_cast<std::size_t>(col) * C];
      }
    }

    dev.upload(d_piv_idx, piv_grid, static_cast<std::size_t>(b) * sizeof(int));
    dev.upload(d_R, h_R.data(), static_cast<std::size_t>(b) * b * sizeof(T));

    // Panel BLAS-3 evaluation of G_{:, P} = conj(U_occ * W_occ) o (U_vir * W_vir).
    parallel_for(dev, static_cast<i64>(n_occ_tot) * b, [=] __device__(i64 q) {
      const int p = static_cast<int>(q % n_occ_tot);
      const int j = static_cast<int>(q / n_occ_tot);
      d_w_occ[q] = conj_val(d_u_occ[d_piv_idx[j] + static_cast<i64>(p) * nfft]);
    });
    parallel_for(dev, static_cast<i64>(n_vir_tot) * b, [=] __device__(i64 q) {
      const int p = static_cast<int>(q % n_vir_tot);
      const int j = static_cast<int>(q / n_vir_tot);
      d_w_vir[q] = conj_val(d_u_vir[d_piv_idx[j] + static_cast<i64>(p) * nfft]);
    });

    Traits::gemm(dev, 'N', 'N', nfft, b, n_occ_tot, Traits::one(),
                 d_u_occ, nfft, d_w_occ, n_occ_tot, Traits::zero(), d_po_blk, nfft);
    Traits::gemm(dev, 'N', 'N', nfft, b, n_vir_tot, Traits::one(),
                 d_u_vir, nfft, d_w_vir, n_vir_tot, Traits::zero(), d_pv_blk, nfft);
    parallel_for(dev, static_cast<i64>(nfft) * b, [=] __device__(i64 q) {
      d_g_blk[q] = conj_mul_val(d_po_blk[q], d_pv_blk[q]);
    });

    // Subtract previous Cholesky columns via BLAS-3 GEMM: G_blk -= L_0 * L_{0, P}^H.
    const LowT* corr_ptr = nullptr;
    if (n_sel > 0) {
      parallel_for(dev, static_cast<i64>(b) * n_sel, [=] __device__(i64 q) {
        const int j = static_cast<int>(q % b);
        const int col = static_cast<int>(q / b);
        d_L0_P[q] = d_L[d_piv_idx[j] + static_cast<i64>(col) * nfft];
      });
      if constexpr (!kLowStorage) {
        Traits::gemm(dev, 'N', Traits::kOpH, nfft, b, n_sel, Traits::neg_one(),
                     d_L, nfft, d_L0_P, b, Traits::one(), d_g_blk, nfft);
      } else {
        Traits::gemm_low(dev, 'N', Traits::kOpH, nfft, b, n_sel, Traits::one_low(),
                         d_L, nfft, d_L0_P, b, Traits::zero_low(), d_corr_blk, nfft);
        corr_ptr = d_corr_blk;
      }
    }

    // Fused forward triangular solve L_1 = S_blk * R^{-H}, store into d_L, update d_diag.
    const unsigned nb = static_cast<unsigned>((nfft + kBlock256 - 1) / kBlock256);
    pivoted_chol_panel_solve_kernel<T, LS><<<nb, kBlock256, 0, dev.stream()>>>(
        nfft, n_sel, b, d_g_blk, corr_ptr, d_R, d_L, d_diag);
    LDFT_CUDA(gpuGetLastError());

    // Mark chosen pivots claimed (-1.0) so they can never be re-selected.
    parallel_for(dev, b, [=] __device__(i64 j) { d_diag[d_piv_idx[j]] = -1.0; });

    for (int j = 0; j < b; ++j) h_pivots.push_back(piv_grid[j]);
    n_sel += b;

    if (n_sel < limit) {
      dev.download(h_diag.data(), d_diag, static_cast<std::size_t>(nfft) * sizeof(double));
    }
  }

  if (n_sel > 0) {
    dev.upload(d_out_idx, h_pivots.data(), static_cast<std::size_t>(n_sel) * sizeof(int));
  }
  return n_sel;
}

template <class T>
int pivoted_chol_impl(Device& dev, int nfft, int n_occ_tot, int n_vir_tot,
                      const T* d_u_occ, const T* d_u_vir,
                      int nmu_max, double tol, int* d_out_idx) {
  LDFT_REQUIRE(nfft >= 0 && n_occ_tot >= 0 && n_vir_tot >= 0 && nmu_max >= 0,
               "isdf_select_points_pivoted_chol: negative dimension");
  if (nfft == 0 || n_occ_tot == 0 || n_vir_tot == 0 || nmu_max == 0) return 0;
  LDFT_REQUIRE(d_u_occ != nullptr && d_u_vir != nullptr && d_out_idx != nullptr,
               "isdf_select_points_pivoted_chol: null pointer argument");

  ScopedTimer timer(dev, "ISDF pivoted Cholesky");
  const int limit = std::min(nmu_max, nfft);
  ArenaScope scope(dev.arena());

  double* d_diag = dev.arena().alloc<double>(nfft);
  parallel_for(dev, nfft, [=] __device__(i64 r) {
    double po = 0.0;
    for (int p = 0; p < n_occ_tot; ++p) {
      po += abs2_val(d_u_occ[r + static_cast<i64>(p) * nfft]);
    }
    double pv = 0.0;
    for (int q = 0; q < n_vir_tot; ++q) {
      pv += abs2_val(d_u_vir[r + static_cast<i64>(q) * nfft]);
    }
    d_diag[r] = po * pv;
  });

  std::vector<double> h_diag(static_cast<std::size_t>(nfft));
  dev.download(h_diag.data(), d_diag, static_cast<std::size_t>(nfft) * sizeof(double));
  double d_max0 = 0.0;
  for (int r = 0; r < nfft; ++r) {
    if (std::isfinite(h_diag[r]) && h_diag[r] > d_max0) {
      d_max0 = h_diag[r];
    } else if (!std::isfinite(h_diag[r]) || h_diag[r] < 0.0) {
      h_diag[r] = 0.0;
    }
  }
  if (!(d_max0 > 0.0)) return 0;

  const double eff_tol = (tol > 0.0) ? tol : 1.0e-14;
  const double thresh = eff_tol * d_max0;

  // Choose FP64 storage for factor L when it comfortably fits in the arena, falling back to
  // FP32 storage for L (with FP64 panel Gram and R) if arena headroom is tight on huge grids.
  const int kCandMax = std::min(nfft, 8 * kCholBlock);
  const std::size_t avail = (dev.arena().capacity() > dev.arena().used())
                                ? (dev.arena().capacity() - dev.arena().used())
                                : 0;
  const std::size_t s_occ = static_cast<std::size_t>(n_occ_tot);
  const std::size_t s_vir = static_cast<std::size_t>(n_vir_tot);
  const std::size_t s_nfft = static_cast<std::size_t>(nfft);
  const std::size_t s_cand = static_cast<std::size_t>(kCandMax);
  const std::size_t s_blk = static_cast<std::size_t>(kCholBlock);
  const std::size_t panel_fixed =
      (s_cand * (s_occ + s_vir + 3 * s_cand) + (s_occ + s_vir + 3 * s_nfft + s_blk) * s_blk) * sizeof(T) +
      (s_cand + s_blk) * sizeof(int) + 65536;
  const std::size_t l_elems = (s_nfft + s_cand + s_blk) * static_cast<std::size_t>(limit);
  const std::size_t need_fp64 = panel_fixed + l_elems * sizeof(T);

  if (need_fp64 <= avail * 4 / 5) {
    return run_blocked_pivoted_chol<T, T>(dev, nfft, n_occ_tot, n_vir_tot, d_u_occ, d_u_vir,
                                          d_diag, h_diag, limit, d_max0, thresh, d_out_idx);
  }
  using LowT = typename ScalarTraits<T>::Low;
  const std::size_t need_fp32 =
      panel_fixed +
      (l_elems + static_cast<std::size_t>(kCandMax) * kCandMax +
       static_cast<std::size_t>(nfft) * kCholBlock) *
          sizeof(LowT);
  LDFT_REQUIRE(need_fp32 <= avail,
               "isdf_select_points_pivoted_chol: insufficient arena memory (need "
                   << (need_fp32 >> 20) << " MiB, free " << (avail >> 20) << " MiB)");
  return run_blocked_pivoted_chol<T, LowT>(dev, nfft, n_occ_tot, n_vir_tot, d_u_occ, d_u_vir,
                                           d_diag, h_diag, limit, d_max0, thresh, d_out_idx);
}

// -----------------------------------------------------------------------------
// 4. Batched 3D k-mesh FFT helpers (CUDA cuFFT + AMD ROCm hipFFT)
// -----------------------------------------------------------------------------

template <class R>
void exec_kmesh_fft(GpuFftHandle h, Cplx<R>* data, int dir);

template <>
void exec_kmesh_fft<float>(GpuFftHandle h, c32* data, int dir) {
  auto* p = reinterpret_cast<gpufftComplex*>(data);
  LDFT_LIB("cuFFT", gpufftExecC2C(h, p, p, dir));
}

template <>
void exec_kmesh_fft<double>(GpuFftHandle h, c64* data, int dir) {
  auto* p = reinterpret_cast<gpufftDoubleComplex*>(data);
  LDFT_LIB("cuFFT", gpufftExecZ2Z(h, p, p, dir));
}

struct KmeshPlanGuard {
  Device& dev;
  Device::FftPlanKey key{};
  Device::FftPlan plan{};
  bool active = false;
  bool allocated_own = false;
  ~KmeshPlanGuard() noexcept {
    if (active) {
      if (allocated_own) (void)gpuStreamSynchronize(dev.stream());
      dev.keep_fft_plan(key, plan);
    }
  }
};

template <class R>
void kmesh_fft3d_impl(Device& dev, int nkx, int nky, int nkz, int nbatch, bool inverse, Cplx<R>* d_data) {
  LDFT_REQUIRE(nkx > 0 && nky > 0 && nkz > 0,
               "isdf_kmesh_fft3d: k-mesh dimensions must be positive (" << nkx << "x" << nky << "x" << nkz << ")");
  LDFT_REQUIRE(nbatch >= 0, "isdf_kmesh_fft3d: negative batch " << nbatch);
  if (nbatch == 0) return;
  const i64 nk = static_cast<i64>(nkx) * nky * nkz;
  if (nk == 1) return;  // 1x1x1 DFT is the identity
  LDFT_REQUIRE(d_data != nullptr, "isdf_kmesh_fft3d: null data pointer");

  // Squeeze out length-1 axes: preserves exact memory layout and phase factors while avoiding
  // vendor FFT length-1 quirks on 1D/2D k-meshes (e.g., 4x4x1 slabs or 1x1x6 chains).
  int dims[3] = {0, 0, 0};
  int rank = 0;
  if (nkx > 1) dims[rank++] = nkx;
  if (nky > 1) dims[rank++] = nky;
  if (nkz > 1) dims[rank++] = nkz;

  constexpr bool kSingle = (sizeof(R) == sizeof(float));
  const auto kind = kSingle ? GPUFFT_C2C : GPUFFT_Z2Z;
  const int dir = inverse ? GPUFFT_INVERSE : GPUFFT_FORWARD;

  const std::size_t avail = (dev.arena().capacity() > dev.arena().used())
                                ? (dev.arena().capacity() - dev.arena().used())
                                : 0;
  const std::size_t work_budget = (avail > 4096) ? (avail - 4096) : 0;
  const std::size_t elem_bytes = sizeof(Cplx<R>);
  const std::size_t data_cap = std::min<std::size_t>(
      std::size_t(64) << 20, std::max<std::size_t>(avail / 4, static_cast<std::size_t>(nk) * elem_bytes));
  int chunk = static_cast<int>(std::min<i64>(
      static_cast<i64>(nbatch),
      std::min<i64>(524288, std::max<i64>(1, static_cast<i64>(data_cap / (static_cast<std::size_t>(nk) * elem_bytes))))));

  auto acquire_plan = [&](int b, KmeshPlanGuard& out) -> bool {
    const Device::FftPlanKey key{rank, static_cast<long long>(kind), dims[0], dims[1], dims[2], b, 0, kIsdfKmeshPlanTag};
    Device::FftPlan p;
    if (dev.take_fft_plan(key, p)) {
      if (p.own_area != nullptr || p.work <= work_budget || b == 1) {
        out.key = key;
        out.plan = p;
        out.active = true;
        return true;
      }
      dev.keep_fft_plan(key, p);
      return false;
    }
    gpufftHandle h{};
    LDFT_LIB("cuFFT", gpufftCreate(&h));
    LDFT_LIB("cuFFT", gpufftSetAutoAllocation(h, 0));
    std::size_t work = 0;
    const auto st = gpufftMakePlanMany(h, rank, dims, nullptr, 1, 0, nullptr, 1, 0, kind, b, &work);
    if (st != GPUFFT_SUCCESS) {
      gpufftDestroy(h);
      LDFT_FAIL("cuFFT status " << static_cast<int>(st) << " in gpufftMakePlanMany (k-mesh "
                                << nkx << "x" << nky << "x" << nkz << ", batch " << b << ")");
    }
    if (work > work_budget && b > 1) {
      gpufftDestroy(h);
      return false;
    }
    out.key = key;
    out.plan = Device::FftPlan{h, work, nullptr};
    out.active = true;
    return true;
  };

  int pos = 0;
  while (pos < nbatch) {
    const int left = nbatch - pos;
    int try_b = std::min(chunk, left);
    KmeshPlanGuard pg{dev};
    while (!acquire_plan(try_b, pg)) {
      LDFT_REQUIRE(try_b > 1, "isdf_kmesh_fft3d: FFT workspace exceeds available arena");
      try_b = std::max(1, try_b / 2);
    }
    {
      ArenaScope scope(dev.arena());
      void* area = pg.plan.own_area;
      if (!area) {
        const std::size_t wb = (pg.plan.work > 0) ? pg.plan.work : 256;
        if (wb <= work_budget) {
          area = dev.arena().alloc_bytes(wb);
        } else {
          LDFT_CUDA(gpuMalloc(&pg.plan.own_area, wb));
          pg.allocated_own = true;
          area = pg.plan.own_area;
        }
      }
      LDFT_LIB("cuFFT", gpufftSetWorkArea(pg.plan.handle, area));
      LDFT_LIB("cuFFT", gpufftSetStream(pg.plan.handle, dev.stream()));
      while (pos + try_b <= nbatch) {
        exec_kmesh_fft<R>(pg.plan.handle, d_data + static_cast<i64>(pos) * nk, dir);
        pos += try_b;
      }
    }
    chunk = try_b;
  }
}

// Stacked 56-bit INT8 Tensor-Core Ozaki complex FP64 GEMM for 'NN', 'NC', and 'CN' (self A^H A).
// Falls back cleanly to native cuBLAS ZGEMM when Ozaki is disabled, dimensions are small, or arena is tight.
void zgemm_f64_fast(Device& dev, char op_a, char op_b, int m, int n, int k,
                    const c64* a, int lda, const c64* b, int ldb, c64* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const double work = 4.0 * static_cast<double>(m) * n * k;
  const bool try_oz = ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 && work >= 16777216.0;
  Arena& ar = dev.arena();
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;

  if (try_oz && op_a == 'N' && op_b == 'N') {
    const std::size_t need =
        (4ULL * static_cast<std::size_t>(m) * k + 2ULL * static_cast<std::size_t>(k) * n +
         2ULL * static_cast<std::size_t>(m) * n) * sizeof(double);
    if (need <= avail / 3) {
      ArenaScope sc(ar);
      const i64 m2 = 2LL * m, k2 = 2LL * k;
      double* X = ar.alloc<double>(m2 * k2);
      double* Y = ar.alloc<double>(k2 * n);
      double* C_r = ar.alloc<double>(m2 * n);
      parallel_for(dev, static_cast<i64>(m) * k, [=] __device__(i64 t) {
        const i64 r = t % m, col = t / m;
        const c64 v = a[col * lda + r];
        X[col * m2 + r] = v.re;
        X[col * m2 + (m + r)] = v.im;
        X[(k + col) * m2 + r] = -v.im;
        X[(k + col) * m2 + (m + r)] = v.re;
      });
      parallel_for(dev, static_cast<i64>(k) * n, [=] __device__(i64 t) {
        const i64 r = t % k, col = t / k;
        const c64 v = b[col * ldb + r];
        Y[col * k2 + r] = v.re;
        Y[col * k2 + (k + r)] = v.im;
      });
      gemm_f64(dev, 'N', 'N', static_cast<int>(m2), n, static_cast<int>(k2), 1.0,
               X, static_cast<int>(m2), Y, static_cast<int>(k2), 0.0, C_r, static_cast<int>(m2));
      parallel_for(dev, static_cast<i64>(m) * n, [=] __device__(i64 t) {
        const i64 r = t % m, col = t / m;
        c[col * ldc + r] = c64{C_r[col * m2 + r], C_r[col * m2 + (m + r)]};
      });
      return;
    }
  } else if (try_oz && op_a == 'N' && op_b == 'C') {
    const std::size_t need =
        (4ULL * static_cast<std::size_t>(m) * k + 2ULL * static_cast<std::size_t>(n) * k +
         2ULL * static_cast<std::size_t>(m) * n) * sizeof(double);
    if (need <= avail / 3) {
      ArenaScope sc(ar);
      const i64 m2 = 2LL * m, k2 = 2LL * k;
      double* X = ar.alloc<double>(m2 * k2);
      double* Y = ar.alloc<double>(static_cast<i64>(n) * k2);
      double* C_r = ar.alloc<double>(m2 * n);
      parallel_for(dev, static_cast<i64>(m) * k, [=] __device__(i64 t) {
        const i64 r = t % m, col = t / m;
        const c64 v = a[col * lda + r];
        X[col * m2 + r] = v.re;
        X[col * m2 + (m + r)] = v.im;
        X[(k + col) * m2 + r] = v.im;
        X[(k + col) * m2 + (m + r)] = -v.re;
      });
      parallel_for(dev, static_cast<i64>(n) * k, [=] __device__(i64 t) {
        const i64 r = t % n, col = t / n;
        const c64 v = b[col * ldb + r];
        Y[col * n + r] = v.re;
        Y[(k + col) * n + r] = v.im;
      });
      gemm_f64(dev, 'N', 'T', static_cast<int>(m2), n, static_cast<int>(k2), 1.0,
               X, static_cast<int>(m2), Y, n, 0.0, C_r, static_cast<int>(m2));
      parallel_for(dev, static_cast<i64>(m) * n, [=] __device__(i64 t) {
        const i64 r = t % m, col = t / m;
        c[col * ldc + r] = c64{C_r[col * m2 + r], C_r[col * m2 + (m + r)]};
      });
      return;
    }
  } else if (try_oz && op_a == 'C' && op_b == 'N') {
    const std::size_t need =
        (2ULL * static_cast<std::size_t>(k) * m + 4ULL * static_cast<std::size_t>(k) * n +
         2ULL * static_cast<std::size_t>(m) * n) * sizeof(double);
    if (need <= avail / 3) {
      ArenaScope sc(ar);
      const i64 k2 = 2LL * k, n2 = 2LL * n;
      double* X = ar.alloc<double>(k2 * m);
      double* Y = ar.alloc<double>(k2 * n2);
      double* C_r = ar.alloc<double>(static_cast<i64>(m) * n2);
      parallel_for(dev, static_cast<i64>(k) * m, [=] __device__(i64 t) {
        const i64 r = t % k, col = t / k;
        const c64 v = a[col * lda + r];
        X[col * k2 + r] = v.re;
        X[col * k2 + (k + r)] = v.im;
      });
      parallel_for(dev, static_cast<i64>(k) * n, [=] __device__(i64 t) {
        const i64 r = t % k, col = t / k;
        const c64 v = b[col * ldb + r];
        Y[col * k2 + r] = v.re;
        Y[col * k2 + (k + r)] = v.im;
        Y[(n + col) * k2 + r] = v.im;
        Y[(n + col) * k2 + (k + r)] = -v.re;
      });
      gemm_f64(dev, 'T', 'N', m, static_cast<int>(n2), static_cast<int>(k2), 1.0,
               X, static_cast<int>(k2), Y, static_cast<int>(k2), 0.0, C_r, m);
      parallel_for(dev, static_cast<i64>(m) * n, [=] __device__(i64 t) {
        const i64 r = t % m, col = t / m;
        c[col * ldc + r] = c64{C_r[col * m + r], C_r[(n + col) * m + r]};
      });
      return;
    }
  }
  gemm_batched(dev, op_a, op_b, m, n, k, c64{1.0, 0.0}, a, lda, 0, b, ldb, 0, c64{0.0, 0.0}, c, ldc, 0, 1);
}

}  // namespace

// =============================================================================
// Public API implementations
// =============================================================================

void isdf_select_points_kmeans(Device& dev, int nx, int ny, int nz, const double h[9],
                               const double* d_weight, int nmu, int max_iters,
                               int* d_out_idx) {
  LDFT_REQUIRE(nx > 0 && ny > 0 && nz > 0,
               "isdf_select_points_kmeans: grid dimensions must be positive (" << nx << "x" << ny << "x" << nz << ")");
  const i64 nfft64 = static_cast<i64>(nx) * ny * nz;
  LDFT_REQUIRE(nfft64 <= std::numeric_limits<int>::max(),
               "isdf_select_points_kmeans: nfft (" << nfft64 << ") overflows 32-bit int");
  const int nfft = static_cast<int>(nfft64);
  LDFT_REQUIRE(nmu >= 0 && nmu <= nfft,
               "isdf_select_points_kmeans: nmu (" << nmu << ") out of range [0, " << nfft << "]");
  if (nmu == 0) return;
  LDFT_REQUIRE(d_out_idx != nullptr, "isdf_select_points_kmeans: null output pointer");

  ScopedTimer timer(dev, "ISDF K-means point selection");

  if (nmu == nfft) {
    parallel_for(dev, nfft, [=] __device__(i64 r) { d_out_idx[r] = static_cast<int>(r); });
    return;
  }

  const Lattice3x3f lat = make_lattice_f32(h);
  ArenaScope scope(dev.arena());

  float* d_wn = dev.arena().alloc<float>(nfft);
  float* d_min_d2 = dev.arena().alloc<float>(nfft);
  float* d_cx = dev.arena().alloc<float>(nmu);
  float* d_cy = dev.arena().alloc<float>(nmu);
  float* d_cz = dev.arena().alloc<float>(nmu);
  int* d_seed_idx = dev.arena().alloc<int>(nmu);

  const int nb_red = std::min<int>(kRedBlocks, (nfft + kBlock256 - 1) / kBlock256);
  double* d_blk_wmax = dev.arena().alloc<double>(nb_red);
  float* d_blk_s1 = dev.arena().alloc<float>(nb_red);
  float* d_blk_s2 = dev.arena().alloc<float>(nb_red);
  int* d_blk_i1 = dev.arena().alloc<int>(nb_red);
  int* d_blk_i2 = dev.arena().alloc<int>(nb_red);

  // Step 1: Sanitize and normalize density weights into [0, 1], and pick deterministic seed 0.
  double w_max = 0.0;
  int c0 = 0;
  if (d_weight != nullptr) {
    max_weight_kernel<<<static_cast<unsigned>(nb_red), kBlock256, 0, dev.stream()>>>(
        nfft, d_weight, d_blk_wmax, d_blk_i1);
    LDFT_CUDA(gpuGetLastError());
    std::vector<double> h_bv(static_cast<std::size_t>(nb_red));
    std::vector<int> h_bi(static_cast<std::size_t>(nb_red));
    dev.download(h_bv.data(), d_blk_wmax, static_cast<std::size_t>(nb_red) * sizeof(double));
    dev.download(h_bi.data(), d_blk_i1, static_cast<std::size_t>(nb_red) * sizeof(int));
    double best_v = -1.0;
    int best_i = 0;
    for (int b = 0; b < nb_red; ++b) {
      if (h_bi[b] >= 0 && (h_bv[b] > best_v || (h_bv[b] == best_v && h_bi[b] < best_i))) {
        best_v = h_bv[b];
        best_i = h_bi[b];
      }
    }
    if (best_v > 0.0) {
      w_max = best_v;
      c0 = best_i;
    }
  }

  if (w_max > 0.0) {
    const double inv_wmax = 1.0 / w_max;
    parallel_for(dev, nfft, [=] __device__(i64 r) {
      d_wn[r] = static_cast<float>(sanitize_pos_weight(d_weight[r]) * inv_wmax);
      d_min_d2[r] = (r == c0) ? -1.0f : 1.0e30f;
    });
  } else {
    parallel_for(dev, nfft, [=] __device__(i64 r) {
      d_wn[r] = 1.0f;
      d_min_d2[r] = (r == c0) ? -1.0f : 1.0e30f;
    });
  }

  {
    const int iz0 = c0 % nz;
    const int tmp0 = c0 / nz;
    const int iy0 = tmp0 % ny;
    const int ix0 = tmp0 / ny;
    const float cx0 = static_cast<float>(ix0) / static_cast<float>(nx);
    const float cy0 = static_cast<float>(iy0) / static_cast<float>(ny);
    const float cz0 = static_cast<float>(iz0) / static_cast<float>(nz);
    dev.upload(d_seed_idx, &c0, sizeof(int));
    dev.upload(d_cx, &cx0, sizeof(float));
    dev.upload(d_cy, &cy0, sizeof(float));
    dev.upload(d_cz, &cz0, sizeof(float));
  }

  // Step 2: Deterministic weighted farthest-point seeding (entirely on GPU, zero host syncs).
  for (int m = 1; m < nmu; ++m) {
    kmeans_seed_step_kernel<<<static_cast<unsigned>(nb_red), kBlock256, 0, dev.stream()>>>(
        nfft, nx, ny, nz, lat, d_wn, d_min_d2, d_cx, d_cy, d_cz, m - 1,
        d_blk_s1, d_blk_i1, d_blk_s2, d_blk_i2);
    LDFT_CUDA(gpuGetLastError());
    kmeans_seed_finalize_kernel<<<1u, kBlock256, 0, dev.stream()>>>(
        nb_red, nx, ny, nz, m, d_blk_s1, d_blk_i1, d_blk_s2, d_blk_i2,
        d_min_d2, d_seed_idx, d_cx, d_cy, d_cz);
    LDFT_CUDA(gpuGetLastError());
  }

  std::vector<int> h_idx(static_cast<std::size_t>(nmu));

  if (max_iters <= 0) {
    dev.download(h_idx.data(), d_seed_idx, static_cast<std::size_t>(nmu) * sizeof(int));
    std::sort(h_idx.begin(), h_idx.end());
    dev.upload(d_out_idx, h_idx.data(), static_cast<std::size_t>(nmu) * sizeof(int));
    return;
  }

  // Step 3: Deterministic periodic weighted K-means / CVT iterations (Dong-Hu-Lin 2018).
  // Fixed-point 64-bit integer accumulation guarantees exact bit-for-bit determinism across
  // arbitrary warp scheduling orders with <= 2^60 worst-case sum (zero int64 overflow).
  unsigned long long* d_acc = dev.arena().alloc<unsigned long long>(static_cast<i64>(nmu) * 4);
  const double q_scale = std::min(
      static_cast<double>(1ULL << 46),
      static_cast<double>(1ULL << 60) / std::max<double>(static_cast<double>(nfft), 1.0));
  const unsigned nb_assign = static_cast<unsigned>((nfft + kBlock256 - 1) / kBlock256);

  for (int it = 0; it < max_iters; ++it) {
    dev.zero(d_acc, static_cast<std::size_t>(nmu) * 4 * sizeof(unsigned long long));
    kmeans_assign_accum_kernel<<<nb_assign, kBlock256, 0, dev.stream()>>>(
        nfft, nx, ny, nz, lat, nmu, q_scale, d_wn, d_cx, d_cy, d_cz, d_acc);
    LDFT_CUDA(gpuGetLastError());
    parallel_for(dev, nmu, [=] __device__(i64 mu) {
      const i64 base = mu * 4;
      const long long sdx = static_cast<long long>(d_acc[base + 0]);
      const long long sdy = static_cast<long long>(d_acc[base + 1]);
      const long long sdz = static_cast<long long>(d_acc[base + 2]);
      const long long sw = static_cast<long long>(d_acc[base + 3]);
      if (sw > 0) {
        const double inv_sw = 1.0 / static_cast<double>(sw);
        double fx = static_cast<double>(d_cx[mu]) + static_cast<double>(sdx) * inv_sw;
        double fy = static_cast<double>(d_cy[mu]) + static_cast<double>(sdy) * inv_sw;
        double fz = static_cast<double>(d_cz[mu]) + static_cast<double>(sdz) * inv_sw;
        fx -= floor(fx);
        fy -= floor(fy);
        fz -= floor(fz);
        if (fx >= 1.0) fx = 0.0;
        if (fy >= 1.0) fy = 0.0;
        if (fz >= 1.0) fz = 0.0;
        d_cx[mu] = static_cast<float>(fx);
        d_cy[mu] = static_cast<float>(fy);
        d_cz[mu] = static_cast<float>(fz);
      }
    });
  }

  // Step 4: Snap continuous periodic centroids to nearest FFT voxels and resolve any collisions
  // deterministically by displacing duplicates to the highest-weighted unclaimed voxels.
  parallel_for(dev, nmu, [=] __device__(i64 mu) {
    int ix = static_cast<int>(floorf(d_cx[mu] * static_cast<float>(nx) + 0.5f)) % nx;
    int iy = static_cast<int>(floorf(d_cy[mu] * static_cast<float>(ny) + 0.5f)) % ny;
    int iz = static_cast<int>(floorf(d_cz[mu] * static_cast<float>(nz) + 0.5f)) % nz;
    if (ix < 0) ix += nx;
    if (iy < 0) iy += ny;
    if (iz < 0) iz += nz;
    d_out_idx[mu] = (ix * ny + iy) * nz + iz;
  });

  dev.download(h_idx.data(), d_out_idx, static_cast<std::size_t>(nmu) * sizeof(int));
  std::vector<uint8_t> claimed(static_cast<std::size_t>(nfft), static_cast<uint8_t>(0));
  std::vector<int> dup_slots;
  for (int m = 0; m < nmu; ++m) {
    const int r = h_idx[m];
    if (r >= 0 && r < nfft && !claimed[r]) {
      claimed[r] = 1;
    } else {
      dup_slots.push_back(m);
    }
  }

  if (!dup_slots.empty()) {
    std::vector<float> h_wn(static_cast<std::size_t>(nfft));
    dev.download(h_wn.data(), d_wn, static_cast<std::size_t>(nfft) * sizeof(float));
    std::vector<int> unclaimed;
    unclaimed.reserve(static_cast<std::size_t>(nfft - (nmu - static_cast<int>(dup_slots.size()))));
    for (int r = 0; r < nfft; ++r) {
      if (!claimed[r]) unclaimed.push_back(r);
    }
    auto cmp_unclaimed = [&](int a, int b) {
      if (h_wn[a] != h_wn[b]) return h_wn[a] > h_wn[b];
      return a < b;
    };
    const std::size_t need = dup_slots.size();
    if (need < unclaimed.size()) {
      std::nth_element(unclaimed.begin(), unclaimed.begin() + need, unclaimed.end(), cmp_unclaimed);
    }
    std::sort(unclaimed.begin(), unclaimed.begin() + need, cmp_unclaimed);
    for (std::size_t k = 0; k < need; ++k) {
      h_idx[dup_slots[k]] = unclaimed[k];
    }
  }

  // Canonical ascending order improves GPU memory coalescing when gathering u_{nk}(r_mu).
  std::sort(h_idx.begin(), h_idx.end());
  dev.upload(d_out_idx, h_idx.data(), static_cast<std::size_t>(nmu) * sizeof(int));
}

int isdf_select_points_pivoted_chol(Device& dev, int nfft, int n_occ_tot, int n_vir_tot,
                                    const double* d_u_occ, const double* d_u_vir,
                                    int nmu_max, double tol, int* d_out_idx) {
  return pivoted_chol_impl<double>(dev, nfft, n_occ_tot, n_vir_tot, d_u_occ, d_u_vir,
                                   nmu_max, tol, d_out_idx);
}

int isdf_select_points_pivoted_chol(Device& dev, int nfft, int n_occ_tot, int n_vir_tot,
                                    const c64* d_u_occ, const c64* d_u_vir,
                                    int nmu_max, double tol, int* d_out_idx) {
  return pivoted_chol_impl<c64>(dev, nfft, n_occ_tot, n_vir_tot, d_u_occ, d_u_vir,
                                nmu_max, tol, d_out_idx);
}

void isdf_solve_zeta_and_z_real(Device& dev, int ng_lr, int nmu, double tikhonov,
                                const double* d_m_g, const double* d_gram, const double* d_v_lr,
                                double* d_zeta_g, double* d_z) {
  LDFT_REQUIRE(ng_lr >= 0 && nmu >= 0,
               "isdf_solve_zeta_and_z_real: negative dimensions (" << ng_lr << " x " << nmu << ")");
  if (nmu == 0) return;
  if (ng_lr == 0) {
    if (d_z != nullptr) dev.zero(d_z, static_cast<std::size_t>(nmu) * nmu * sizeof(double));
    return;
  }
  LDFT_REQUIRE(d_m_g != nullptr && d_gram != nullptr, "isdf_solve_zeta_and_z_real: null input pointer");
  if (d_z != nullptr) LDFT_REQUIRE(d_v_lr != nullptr, "isdf_solve_zeta_and_z_real: null d_v_lr pointer");

  ScopedTimer timer(dev, "ISDF solve zeta & Z (real)");
  ArenaScope scope(dev.arena());

  const i64 nn = static_cast<i64>(nmu) * nmu;
  const i64 mn = static_cast<i64>(ng_lr) * nmu;
  double* zeta_out = d_zeta_g ? d_zeta_g : dev.arena().alloc<double>(mn);

  // Fast exact path for nmu == 1 (avoids any 1x1 dense-solver library overhead).
  if (nmu == 1) {
    double g00 = 0.0;
    dev.download(&g00, d_gram, sizeof(double));
    double inv_g = 0.0;
    if (tikhonov > 0.0) {
      inv_g = 1.0 / (std::max(g00, 0.0) + tikhonov);
    } else if (g00 > 0.0) {
      inv_g = 1.0 / g00;
    }
    parallel_for(dev, ng_lr, [=] __device__(i64 g) { zeta_out[g] = d_m_g[g] * inv_g; });
    if (d_z != nullptr) {
      const auto sum = reduce_sum<1>(dev, ng_lr, [=] __device__(i64 g, double* acc) {
        const double vg = d_v_lr[g];
        if (vg > 0.0) acc[0] += vg * zeta_out[g] * zeta_out[g];
      });
      const double z00 = std::max(0.0, sum[0]);
      dev.upload(d_z, &z00, sizeof(double));
    }
    return;
  }

  double* d_a = dev.arena().alloc<double>(nn);
  double* d_tmp = dev.arena().alloc<double>(mn);
  double* d_diag = dev.arena().alloc<double>(nmu);

  // Explicitly symmetrize d_gram into d_a and inspect diagonal scale.
  parallel_for(dev, nn, [=] __device__(i64 q) {
    const int row = static_cast<int>(q % nmu);
    const int col = static_cast<int>(q / nmu);
    const double v = 0.5 * (d_gram[row + static_cast<i64>(col) * nmu] +
                            d_gram[col + static_cast<i64>(row) * nmu]);
    d_a[q] = v;
    if (row == col) d_diag[row] = v;
  });

  std::vector<double> h_diag(static_cast<std::size_t>(nmu));
  dev.download(h_diag.data(), d_diag, static_cast<std::size_t>(nmu) * sizeof(double));
  double max_diag = 0.0;
  for (int i = 0; i < nmu; ++i) {
    if (std::isfinite(h_diag[i]) && h_diag[i] > max_diag) max_diag = h_diag[i];
  }

  if (!(max_diag > 0.0) && !(tikhonov > 0.0)) {
    dev.zero(zeta_out, static_cast<std::size_t>(mn) * sizeof(double));
    if (d_z != nullptr) dev.zero(d_z, static_cast<std::size_t>(nn) * sizeof(double));
    return;
  }

  // Primary fast path: FP64 Cholesky (G + lambda I = U^T U) when lambda is well above roundoff noise.
  bool solved = false;
  if (tikhonov > 0.0 && tikhonov >= 1.0e-12 * max_diag) {
    parallel_for(dev, nmu, [=] __device__(i64 i) { d_a[i + i * nmu] += tikhonov; });
    int chol_info = -1;
    if (nmu <= 512 && host_lapack::available()) {
      std::vector<double> h_a(static_cast<std::size_t>(nn));
      std::vector<double> h_inv(static_cast<std::size_t>(nn));
      dev.download(h_a.data(), d_a, static_cast<std::size_t>(nn) * sizeof(double));
      chol_info = host_lapack::potrf_inverse(nmu, h_a.data(), h_inv.data());
      if (chol_info == 0) {
        dev.upload(d_a, h_inv.data(), static_cast<std::size_t>(nn) * sizeof(double));
      }
    } else {
      chol_info = dense_solver::cholesky_upper_inv_real(dev, d_a, nmu);
    }
    if (chol_info == 0) {
      // d_a holds upper-triangular U^{-1} (strict lower zeroed), so (G + lambda I)^{-1} = U^{-1} U^{-T}.
      // Apply in two steps (M * U^{-1}) * U^{-T} to avoid squaring the condition number.
      gemm_f64(dev, 'N', 'N', ng_lr, nmu, nmu, 1.0, d_m_g, ng_lr, d_a, nmu, 0.0, d_tmp, ng_lr);
      gemm_f64(dev, 'N', 'T', ng_lr, nmu, nmu, 1.0, d_tmp, ng_lr, d_a, nmu, 0.0, zeta_out, ng_lr);
      solved = true;
    }
  }

  // Fallback path: exact FP64 spectral Tikhonov via host LAPACK syevd_batch or GPU syevd_real.
  if (!solved) {
    parallel_for(dev, nn, [=] __device__(i64 q) {
      const int row = static_cast<int>(q % nmu);
      const int col = static_cast<int>(q / nmu);
      d_a[q] = 0.5 * (d_gram[row + static_cast<i64>(col) * nmu] +
                      d_gram[col + static_cast<i64>(row) * nmu]);
    });
    double* d_w = dev.arena().alloc<double>(nmu);
    double* d_inv_w = dev.arena().alloc<double>(nmu);
    bool host_eig_ok = false;
    if (nmu <= 2500 && host_lapack::available()) {
      std::vector<double> h_a(static_cast<std::size_t>(nn));
      std::vector<double> h_w(static_cast<std::size_t>(nmu));
      dev.download(h_a.data(), d_a, static_cast<std::size_t>(nn) * sizeof(double));
      if (host_lapack::syevd_batch(nmu, 1, h_a.data(), nn, h_w.data(), nmu) == 0) {
        dev.upload(d_a, h_a.data(), static_cast<std::size_t>(nn) * sizeof(double));
        dev.upload(d_w, h_w.data(), static_cast<std::size_t>(nmu) * sizeof(double));
        host_eig_ok = true;
      }
    }
    if (!host_eig_ok) dense_solver::syevd_real(dev, d_a, nmu, d_w);
    parallel_for(dev, nmu, [=] __device__(i64 k) {
      const double wmax = d_w[nmu - 1];
      const double wk = d_w[k];
      if (tikhonov > 0.0) {
        const double wp = (wk > 0.0) ? wk : 0.0;
        const double lam = fmax(tikhonov, 1.0e-15 * fmax(wmax, 0.0));
        d_inv_w[k] = 1.0 / (wp + lam);
      } else {
        const double cut = 1.0e-14 * fmax(wmax, 0.0);
        d_inv_w[k] = (wk > cut && cut > 0.0) ? (1.0 / wk) : 0.0;
      }
    });
    gemm_f64(dev, 'N', 'N', ng_lr, nmu, nmu, 1.0, d_m_g, ng_lr, d_a, nmu, 0.0, d_tmp, ng_lr);
    parallel_for(dev, mn, [=] __device__(i64 q) { d_tmp[q] *= d_inv_w[q / ng_lr]; });
    gemm_f64(dev, 'N', 'T', ng_lr, nmu, nmu, 1.0, d_tmp, ng_lr, d_a, nmu, 0.0, zeta_out, ng_lr);
  }

  // Compute algebraically symmetric PSD LR Coulomb core: Z = (sqrt(v_lr) * zeta_g)^T (sqrt(v_lr) * zeta_g).
  if (d_z != nullptr) {
    parallel_for(dev, mn, [=] __device__(i64 q) {
      const i64 g = q % ng_lr;
      const double vg = d_v_lr[g];
      const double sv = (vg > 0.0) ? sqrt(vg) : 0.0;
      d_tmp[q] = zeta_out[q] * sv;
    });
    gemm_f64(dev, 'T', 'N', nmu, nmu, ng_lr, 1.0, d_tmp, ng_lr, d_tmp, ng_lr, 0.0, d_z, nmu);
    parallel_for(dev, nn, [=] __device__(i64 q) {
      const int row = static_cast<int>(q % nmu);
      const int col = static_cast<int>(q / nmu);
      if (row < col) {
        const i64 idx1 = static_cast<i64>(col) * nmu + row;
        const i64 idx2 = static_cast<i64>(row) * nmu + col;
        const double avg = 0.5 * (d_z[idx1] + d_z[idx2]);
        d_z[idx1] = avg;
        d_z[idx2] = avg;
      } else if (row == col) {
        const i64 idx = static_cast<i64>(col) * nmu + row;
        if (d_z[idx] < 0.0) d_z[idx] = 0.0;
      }
    });
  }
}

void isdf_solve_zeta_and_z_complex(Device& dev, int ng_lr, int nmu, double tikhonov,
                                   const c64* d_m_g, const c64* d_gram, const double* d_v_lr,
                                   c64* d_zeta_g, c64* d_z) {
  LDFT_REQUIRE(ng_lr >= 0 && nmu >= 0,
               "isdf_solve_zeta_and_z_complex: negative dimensions (" << ng_lr << " x " << nmu << ")");
  if (nmu == 0) return;
  if (ng_lr == 0) {
    if (d_z != nullptr) dev.zero(d_z, static_cast<std::size_t>(nmu) * nmu * sizeof(c64));
    return;
  }
  LDFT_REQUIRE(d_m_g != nullptr && d_gram != nullptr, "isdf_solve_zeta_and_z_complex: null input pointer");
  if (d_z != nullptr) LDFT_REQUIRE(d_v_lr != nullptr, "isdf_solve_zeta_and_z_complex: null d_v_lr pointer");

  ScopedTimer timer(dev, "ISDF solve zeta & Z (complex)");
  ArenaScope scope(dev.arena());

  const i64 nn = static_cast<i64>(nmu) * nmu;
  const i64 mn = static_cast<i64>(ng_lr) * nmu;
  c64* zeta_out = d_zeta_g ? d_zeta_g : dev.arena().alloc<c64>(mn);

  // Fast exact path for nmu == 1.
  if (nmu == 1) {
    c64 g00{0.0, 0.0};
    dev.download(&g00, d_gram, sizeof(c64));
    double inv_g = 0.0;
    if (tikhonov > 0.0) {
      inv_g = 1.0 / (std::max(g00.re, 0.0) + tikhonov);
    } else if (g00.re > 0.0) {
      inv_g = 1.0 / g00.re;
    }
    parallel_for(dev, ng_lr, [=] __device__(i64 g) { zeta_out[g] = d_m_g[g] * inv_g; });
    if (d_z != nullptr) {
      const auto sum = reduce_sum<1>(dev, ng_lr, [=] __device__(i64 g, double* acc) {
        const double vg = d_v_lr[g];
        if (vg > 0.0) acc[0] += vg * norm2(zeta_out[g]);
      });
      const c64 z00{std::max(0.0, sum[0]), 0.0};
      dev.upload(d_z, &z00, sizeof(c64));
    }
    return;
  }

  c64* d_a = dev.arena().alloc<c64>(nn);
  c64* d_tmp = dev.arena().alloc<c64>(mn);
  double* d_diag = dev.arena().alloc<double>(nmu);

  // Explicitly Hermitianize d_gram into d_a and inspect diagonal scale.
  parallel_for(dev, nn, [=] __device__(i64 q) {
    const int row = static_cast<int>(q % nmu);
    const int col = static_cast<int>(q / nmu);
    const c64 g1 = d_gram[row + static_cast<i64>(col) * nmu];
    const c64 g2 = d_gram[col + static_cast<i64>(row) * nmu];
    if (row == col) {
      d_a[q] = c64{g1.re, 0.0};
      d_diag[row] = g1.re;
    } else {
      d_a[q] = avg_herm(g1, g2);
    }
  });

  std::vector<double> h_diag(static_cast<std::size_t>(nmu));
  dev.download(h_diag.data(), d_diag, static_cast<std::size_t>(nmu) * sizeof(double));
  double max_diag = 0.0;
  for (int i = 0; i < nmu; ++i) {
    if (std::isfinite(h_diag[i]) && h_diag[i] > max_diag) max_diag = h_diag[i];
  }

  if (!(max_diag > 0.0) && !(tikhonov > 0.0)) {
    dev.zero(zeta_out, static_cast<std::size_t>(mn) * sizeof(c64));
    if (d_z != nullptr) dev.zero(d_z, static_cast<std::size_t>(nn) * sizeof(c64));
    return;
  }

  // Primary fast path: FP64 Hermitian Cholesky (G + lambda I = R^H R) when lambda is well above roundoff.
  bool solved = false;
  if (tikhonov > 0.0 && tikhonov >= 1.0e-12 * max_diag) {
    parallel_for(dev, nmu, [=] __device__(i64 i) { d_a[i + i * nmu].re += tikhonov; });
    ArenaScope chol_scope(dev.arena());
    c64* d_rinv = dev.arena().alloc<c64>(nn);
    int chol_info = -1;
    if (nmu <= 512 && host_lapack::available()) {
      std::vector<std::complex<double>> h_a(static_cast<std::size_t>(nn));
      std::vector<std::complex<double>> h_inv(static_cast<std::size_t>(nn));
      dev.download(h_a.data(), d_a, static_cast<std::size_t>(nn) * sizeof(c64));
      chol_info = host_lapack::potrf_inverse(nmu, h_a.data(), h_inv.data());
      if (chol_info == 0) {
        dev.upload(d_rinv, h_inv.data(), static_cast<std::size_t>(nn) * sizeof(c64));
      }
    } else {
      chol_info = cholesky_inverse(dev, d_a, nmu, 1, /*real_valued=*/false, d_rinv);
    }
    if (chol_info == 0) {
      // d_rinv holds upper-triangular R^{-1} (strict lower zeroed), so (G + lambda I)^{-1} = R^{-1} R^{-H}.
      zgemm_f64_fast(dev, 'N', 'N', ng_lr, nmu, nmu, d_m_g, ng_lr, d_rinv, nmu, d_tmp, ng_lr);
      zgemm_f64_fast(dev, 'N', 'C', ng_lr, nmu, nmu, d_tmp, ng_lr, d_rinv, nmu, zeta_out, ng_lr);
      solved = true;
    }
  }

  // Fallback path: exact FP64 spectral Tikhonov via host LAPACK heevd_batch or GPU heev_batched.
  if (!solved) {
    parallel_for(dev, nn, [=] __device__(i64 q) {
      const int row = static_cast<int>(q % nmu);
      const int col = static_cast<int>(q / nmu);
      const c64 g1 = d_gram[row + static_cast<i64>(col) * nmu];
      const c64 g2 = d_gram[col + static_cast<i64>(row) * nmu];
      d_a[q] = (row == col) ? c64{g1.re, 0.0} : avg_herm(g1, g2);
    });
    double* d_w = dev.arena().alloc<double>(nmu);
    double* d_inv_w = dev.arena().alloc<double>(nmu);
    bool host_eig_ok = false;
    if (nmu <= 2000 && host_lapack::available()) {
      std::vector<std::complex<double>> h_a(static_cast<std::size_t>(nn));
      std::vector<double> h_w(static_cast<std::size_t>(nmu));
      dev.download(h_a.data(), d_a, static_cast<std::size_t>(nn) * sizeof(c64));
      if (host_lapack::heevd_batch(nmu, 1, h_a.data(), nn, h_w.data(), nmu) == 0) {
        dev.upload(d_a, h_a.data(), static_cast<std::size_t>(nn) * sizeof(c64));
        dev.upload(d_w, h_w.data(), static_cast<std::size_t>(nmu) * sizeof(double));
        host_eig_ok = true;
      }
    }
    if (!host_eig_ok) heev_batched(dev, d_a, nmu, d_w, 1, /*real_valued=*/false);
    parallel_for(dev, nmu, [=] __device__(i64 k) {
      const double wmax = d_w[nmu - 1];
      const double wk = d_w[k];
      if (tikhonov > 0.0) {
        const double wp = (wk > 0.0) ? wk : 0.0;
        const double lam = fmax(tikhonov, 1.0e-15 * fmax(wmax, 0.0));
        d_inv_w[k] = 1.0 / (wp + lam);
      } else {
        const double cut = 1.0e-14 * fmax(wmax, 0.0);
        d_inv_w[k] = (wk > cut && cut > 0.0) ? (1.0 / wk) : 0.0;
      }
    });
    zgemm_f64_fast(dev, 'N', 'N', ng_lr, nmu, nmu, d_m_g, ng_lr, d_a, nmu, d_tmp, ng_lr);
    parallel_for(dev, mn, [=] __device__(i64 q) { d_tmp[q] = d_tmp[q] * d_inv_w[q / ng_lr]; });
    zgemm_f64_fast(dev, 'N', 'C', ng_lr, nmu, nmu, d_tmp, ng_lr, d_a, nmu, zeta_out, ng_lr);
  }

  // Compute algebraically Hermitian PSD LR Coulomb core: Z = (sqrt(v_lr) * zeta_g)^H (sqrt(v_lr) * zeta_g).
  if (d_z != nullptr) {
    parallel_for(dev, mn, [=] __device__(i64 q) {
      const i64 g = q % ng_lr;
      const double vg = d_v_lr[g];
      const double sv = (vg > 0.0) ? sqrt(vg) : 0.0;
      d_tmp[q] = zeta_out[q] * sv;
    });
    zgemm_f64_fast(dev, 'C', 'N', nmu, nmu, ng_lr, d_tmp, ng_lr, d_tmp, ng_lr, d_z, nmu);
    parallel_for(dev, nn, [=] __device__(i64 q) {
      const int row = static_cast<int>(q % nmu);
      const int col = static_cast<int>(q / nmu);
      if (row < col) {
        const i64 idx1 = static_cast<i64>(col) * nmu + row;
        const i64 idx2 = static_cast<i64>(row) * nmu + col;
        const c64 avg = avg_herm(d_z[idx1], d_z[idx2]);
        d_z[idx1] = avg;
        d_z[idx2] = conj(avg);
      } else if (row == col) {
        const i64 idx = static_cast<i64>(col) * nmu + row;
        const double re = d_z[idx].re;
        d_z[idx] = c64{(re > 0.0) ? re : 0.0, 0.0};
      }
    });
  }
}

void isdf_kmesh_fft3d(Device& dev, int nkx, int nky, int nkz, int nbatch, bool inverse, c32* d_data) {
  kmesh_fft3d_impl<float>(dev, nkx, nky, nkz, nbatch, inverse, d_data);
}

void isdf_kmesh_fft3d(Device& dev, int nkx, int nky, int nkz, int nbatch, bool inverse, c64* d_data) {
  kmesh_fft3d_impl<double>(dev, nkx, nky, nkz, nbatch, inverse, d_data);
}

}  // namespace ldft
