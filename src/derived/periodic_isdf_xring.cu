// Layer 5 (derived): Periodic Bloch-ISDF + 3D k-Space FFT Convolution Engine for long-range
// exchange-ring correlation (AC-SOSEX / AXK):
//   - O(N_k N_omega N^3) space-time minimax screening Q(q, i*omega_m) + exact q -> 0 head/wings,
//   - O(N_k^2 N_omega N^4) AC-SOSEX / AXK Piece 2 (HO) and Piece 1 (EX2) via 3D k-space FFT
//     convolution, with pure real (float/double) Gamma fast path (zero k-FFT),
//   - Exact (q = 0, p = 0) 13-direction Lebedev optical head+wings + p = 0 bare dipole head
//     preserving exact 1-electron self-correlation cancellation E_c^{dRPA} + E_c^{AC-SOSEX} == 0,
//   - Collinear spin polarization (nspin = 1, 2), metallic Fermi-Dirac fractional occupations,
//     runtime-verified crystal IBZ q-folding, and multi-GPU response_gpus sharding.
//
// References:
//   - Hu, Lin & Yang, J. Chem. Theory Comput. 13, 5420 (2017) (ISDF separable normal equations)
//   - Hummel, Tsatsoulis & Gruneis, J. Chem. Phys. 146, 124105 (2017) (low-rank exchange-ring)
//   - Kaltak & Kresse, Phys. Rev. B 101, 205145 (2020) (space-time minimax (tau, i*omega) grids)
//   - Yeh & Morales, J. Chem. Theory Comput. 19, 6197 (2023) (Bloch-ISDF + k-mesh FFT convolution)
//   - Jansen, Liu & Angyan, J. Chem. Phys. 133, 174106 (2010) (AC-SOSEX)
//   - Bates & Furche, J. Chem. Phys. 139, 171103 (2013) (AXK)
#include "derived/periodic_isdf_xring.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "api/system.hpp"
#include "api/system_exx.hpp"
#include "core/arena.hpp"
#include "core/comm.hpp"
#include "core/constants.hpp"
#include "core/device.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/host_lapack.hpp"
#include "numerics/isdf_solver.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/quadrature_tables.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
namespace {

using Index = std::array<int, 3>;

constexpr double kSqrt2 = 1.4142135623730950488;

int shifted_idx(const Index& k, const Index& q, int sign, const Index& mesh) {
  int code = 0;
  for (int a = 0; a < 3; ++a) code = code * mesh[a] + (k[a] + sign * q[a] + mesh[a]) % mesh[a];
  return code;
}

inline i64 pack_miller(int m0, int m1, int m2) {
  constexpr i64 kOff = 1 << 19;
  return ((static_cast<i64>(m0 + kOff) << 20) | static_cast<i64>(m1 + kOff)) << 20 | static_cast<i64>(m2 + kOff);
}

// Gauss-Legendre quadrature on (-1, 1) mapped to omega in (0, inf):
//   omega_j = omega0 * (1 + t_j) / (1 - t_j), W_j = (w_j / (2*pi)) * 2 * omega0 / (1 - t_j)^2.
void make_freq_quadrature(int n, double omega0, std::vector<double>& omegas, std::vector<double>& weights) {
  LDFT_REQUIRE(n >= 4 && n <= 128, "periodic Bloch-ISDF xring: nomega must be in [4, 128]");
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

void make_unit_gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.resize(n);
  w.resize(n);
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
    const double wgl = 2.0 / ((1.0 - z * z) * pp * pp);
    x[i] = 0.5 * (1.0 - z);
    w[i] = 0.5 * wgl;
    const int j = n - 1 - i;
    x[j] = 0.5 * (1.0 + z);
    w[j] = 0.5 * wgl;
  }
}

struct LebedevDir {
  double x, y, z, w;
};

// 13 inversion-unique directions of the 26-point octahedral Lebedev rule (exact up to L = 7).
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

// Direct-RPA integrand log(1 + x) - x with Taylor stabilization for small x >= 0.
inline double log1p_minus_x(double x) {
  if (x <= 0.0) return 0.0;
  if (x < 1.0e-4) return -x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
  return std::log1p(x) - x;
}

// Screening deviation delta_m_x(lambda) = 1/2 - m_x(lambda) >= 0:
//   mode == 1 (AC-SOSEX): m(x) = (x - ln(1+x))/x^2
//   mode == 2 (AXK):      m(x) = (ln(1+x) - x/(1+x))/x^2
inline double delta_mx(double lam, int mode) {
  if (lam <= 0.0) return 0.0;
  if (mode == 1) {
    if (lam < 1.0e-3) {
      return lam * (1.0 / 3.0 + lam * (-0.25 + lam * (0.2 - lam / 6.0)));
    }
    const double mx = (lam - std::log1p(lam)) / (lam * lam);
    return std::max(0.0, 0.5 - mx);
  }
  if (lam < 1.0e-3) {
    return lam * (2.0 / 3.0 + lam * (-0.75 + lam * (0.8 - (5.0 / 6.0) * lam)));
  }
  const double mx = (std::log1p(lam) - lam / (1.0 + lam)) / (lam * lam);
  return std::max(0.0, 0.5 - mx);
}

// -----------------------------------------------------------------------------
// Scalar traits unifying real-Gamma (float / double) and complex (c32 / c64)
// (Zero std:: calls inside LDFT_HD / __device__ functions for CUDA+HIP safety.)
// -----------------------------------------------------------------------------
template <class Q>
LDFT_HD inline Q q_zero() {
  if constexpr (std::is_same_v<Q, double>) return 0.0;
  else return c64{0.0, 0.0};
}

template <class Q>
LDFT_HD inline Q q_one() {
  if constexpr (std::is_same_v<Q, double>) return 1.0;
  else return c64{1.0, 0.0};
}

template <class Q>
LDFT_HD inline Q q_from_real(double v) {
  if constexpr (std::is_same_v<Q, double>) return v;
  else return c64{v, 0.0};
}

template <class Q>
LDFT_HD inline double q_real(Q v) {
  if constexpr (std::is_same_v<Q, double>) return v;
  else return v.re;
}

template <class Q>
LDFT_HD inline Q q_conj(Q v) {
  if constexpr (std::is_same_v<Q, double>) return v;
  else return c64{v.re, -v.im};
}

template <class Q>
LDFT_HD inline Q q_scale(Q v, double s) {
  if constexpr (std::is_same_v<Q, double>) return v * s;
  else return c64{v.re * s, v.im * s};
}

template <class Q>
LDFT_HD inline Q q_mul(Q a, Q b) {
  return a * b;
}

template <class Q>
LDFT_HD inline Q q_conj_mul(Q a, Q b) {
  if constexpr (std::is_same_v<Q, double>) return a * b;
  else return conj_mul(a, b);
}

template <class Q>
LDFT_HD inline double q_norm2(Q v) {
  if constexpr (std::is_same_v<Q, double>) return v * v;
  else return v.re * v.re + v.im * v.im;
}

template <class Q>
LDFT_HD inline double q_re_mul(Q a, Q b) {
  if constexpr (std::is_same_v<Q, double>) return a * b;
  else return a.re * b.re - a.im * b.im;
}

template <class Q>
LDFT_HD inline double q_re_conj_mul(Q a, Q b) {
  if constexpr (std::is_same_v<Q, double>) return a * b;
  else return a.re * b.re + a.im * b.im;
}

template <class T>
struct IsdfTraits;

template <>
struct IsdfTraits<float> {
  static constexpr bool is_real = true;
  static constexpr bool is_fp64 = false;
  using QScalar = double;
  using FftScalar = c32;
  static constexpr char trans_H = 'T';
  static LDFT_HD float zero() { return 0.0f; }
  static LDFT_HD float one() { return 1.0f; }
  static LDFT_HD float conj_v(float v) { return v; }
  static LDFT_HD double to_q(float v) { return static_cast<double>(v); }
  static LDFT_HD float from_q(double v) { return static_cast<float>(v); }
  static LDFT_HD float mul_v(float a, float b) { return a * b; }
  static LDFT_HD float scale_real(float v, double s) { return static_cast<float>(static_cast<double>(v) * s); }
  static LDFT_HD double re_conj_mul(float a, float b) { return static_cast<double>(a) * static_cast<double>(b); }
};

template <>
struct IsdfTraits<double> {
  static constexpr bool is_real = true;
  static constexpr bool is_fp64 = true;
  using QScalar = double;
  using FftScalar = c64;
  static constexpr char trans_H = 'T';
  static LDFT_HD double zero() { return 0.0; }
  static LDFT_HD double one() { return 1.0; }
  static LDFT_HD double conj_v(double v) { return v; }
  static LDFT_HD double to_q(double v) { return v; }
  static LDFT_HD double from_q(double v) { return v; }
  static LDFT_HD double mul_v(double a, double b) { return a * b; }
  static LDFT_HD double scale_real(double v, double s) { return v * s; }
  static LDFT_HD double re_conj_mul(double a, double b) { return a * b; }
};

template <>
struct IsdfTraits<c32> {
  static constexpr bool is_real = false;
  static constexpr bool is_fp64 = false;
  using QScalar = c64;
  using FftScalar = c32;
  static constexpr char trans_H = 'C';
  static LDFT_HD c32 zero() { return c32{0.0f, 0.0f}; }
  static LDFT_HD c32 one() { return c32{1.0f, 0.0f}; }
  static LDFT_HD c32 conj_v(c32 v) { return c32{v.re, -v.im}; }
  static LDFT_HD c64 to_q(c32 v) { return c64{static_cast<double>(v.re), static_cast<double>(v.im)}; }
  static LDFT_HD c32 from_q(c64 v) { return c32{static_cast<float>(v.re), static_cast<float>(v.im)}; }
  static LDFT_HD c32 mul_v(c32 a, c32 b) { return a * b; }
  static LDFT_HD c32 scale_real(c32 v, double s) {
    return c32{static_cast<float>(static_cast<double>(v.re) * s), static_cast<float>(static_cast<double>(v.im) * s)};
  }
  static LDFT_HD double re_conj_mul(c32 a, c32 b) {
    return static_cast<double>(a.re) * static_cast<double>(b.re) +
           static_cast<double>(a.im) * static_cast<double>(b.im);
  }
};

template <>
struct IsdfTraits<c64> {
  static constexpr bool is_real = false;
  static constexpr bool is_fp64 = true;
  using QScalar = c64;
  using FftScalar = c64;
  static constexpr char trans_H = 'C';
  static LDFT_HD c64 zero() { return c64{0.0, 0.0}; }
  static LDFT_HD c64 one() { return c64{1.0, 0.0}; }
  static LDFT_HD c64 conj_v(c64 v) { return c64{v.re, -v.im}; }
  static LDFT_HD c64 to_q(c64 v) { return v; }
  static LDFT_HD c64 from_q(c64 v) { return v; }
  static LDFT_HD c64 mul_v(c64 a, c64 b) { return a * b; }
  static LDFT_HD c64 scale_real(c64 v, double s) { return c64{v.re * s, v.im * s}; }
  static LDFT_HD double re_conj_mul(c64 a, c64 b) { return a.re * b.re + a.im * b.im; }
};

template <class T>
inline void isdf_body_gemm(Device& dev, [[maybe_unused]] TcMode tc_mode, char op_a, char op_b, int m, int n, int k,
                           T alpha, const T* a, int lda, i64 stride_a, const T* b, int ldb, i64 stride_b, T beta,
                           T* c, int ldc, i64 stride_c, int batch) {
  if (m <= 0 || n <= 0 || k <= 0 || batch <= 0) return;
  if constexpr (std::is_same_v<T, float>) {
    if (k < 64 || m < 64 || n < 64) {
      gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    } else {
      gemm_batched_tc(dev, tc_mode, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                      stride_c, batch);
    }
  } else if constexpr (std::is_same_v<T, c32>) {
    // Avoid 3M SplitBf16 (6 real planes + 9 GEMMs) on memory-bandwidth-bound small-k GEMMs.
    if (k < 64 || m < 64 || n < 64) {
      gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    } else {
      gemm_batched_c32_tc(dev, tc_mode, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                          stride_c, batch);
    }
  } else {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
  }
}

template <class QScalar>
void eigendecompose_one(Device& dev, QScalar* d_mat, int n, double* d_evals) {
  if (n <= 0) return;
  if (n == 1) {
    parallel_for(dev, 1, [=] __device__(i64) {
      d_evals[0] = q_real(d_mat[0]);
      d_mat[0] = q_one<QScalar>();
    });
    return;
  }
  if constexpr (std::is_same_v<QScalar, double>) {
    dense_solver::syevd_real(dev, d_mat, n, d_evals);
  } else {
    heev_batched(dev, d_mat, n, d_evals, 1, false);
  }
}

// Forward declaration for fast OpenMP small-matrix eigensolver (avoids OpenBLAS thread-pool restarts on n <= 48)
template <class QScalar>
void jacobi_eig_small(int n, std::vector<QScalar>& A, std::vector<double>& evals, std::vector<QScalar>& V);

// Parallel OpenMP host LAPACK batched eigensolver (syevd_batch / heevd_batch) with GPU fallback.
// Symmetrizes/Hermitianizes each n x n col-major matrix in-place; eigenvectors replace h_mats,
// ascending eigenvalues are written to h_evals.
template <class QScalar>
void eigendecompose_batch_host(Device& dev, int n, int batch, QScalar* h_mats, double* h_evals) {
  if (n <= 0 || batch <= 0) return;
  if (n == 1) {
    for (int b = 0; b < batch; ++b) {
      h_evals[b] = q_real(h_mats[b]);
      h_mats[b] = q_one<QScalar>();
    }
    return;
  }
  const i64 nn = static_cast<i64>(n) * n;
  for (int b = 0; b < batch; ++b) {
    QScalar* A = h_mats + static_cast<std::size_t>(b) * nn;
    for (int c = 0; c < n; ++c) {
      A[static_cast<std::size_t>(c) * n + c] =
          q_from_real<QScalar>(q_real(A[static_cast<std::size_t>(c) * n + c]));
      for (int r = 0; r < c; ++r) {
        const QScalar avg = q_scale(A[static_cast<std::size_t>(c) * n + r] +
                                    q_conj(A[static_cast<std::size_t>(r) * n + c]), 0.5);
        A[static_cast<std::size_t>(c) * n + r] = avg;
        A[static_cast<std::size_t>(r) * n + c] = q_conj(avg);
      }
    }
  }
  if (n <= 48 && batch >= 2) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int b = 0; b < batch; ++b) {
      QScalar* A_ptr = h_mats + static_cast<std::size_t>(b) * nn;
      std::vector<QScalar> A_loc(A_ptr, A_ptr + nn);
      std::vector<double> ev_loc;
      std::vector<QScalar> V_loc;
      jacobi_eig_small<QScalar>(n, A_loc, ev_loc, V_loc);
      std::vector<int> perm(n);
      for (int i = 0; i < n; ++i) perm[i] = i;
      std::sort(perm.begin(), perm.end(), [&](int a, int c) { return ev_loc[a] < ev_loc[c]; });
      double* ev_dst = h_evals + static_cast<std::size_t>(b) * n;
      for (int c = 0; c < n; ++c) {
        const int src_c = perm[c];
        ev_dst[c] = ev_loc[src_c];
        std::memcpy(A_ptr + static_cast<std::size_t>(c) * n,
                    V_loc.data() + static_cast<std::size_t>(src_c) * n,
                    static_cast<std::size_t>(n) * sizeof(QScalar));
      }
    }
    return;
  }
  if (host_lapack::available() && n <= 2048) {
    int info = -1;
    if constexpr (std::is_same_v<QScalar, double>) {
      info = host_lapack::syevd_batch(n, batch, h_mats, nn, h_evals, n);
    } else {
      static_assert(sizeof(c64) == sizeof(std::complex<double>) &&
                        alignof(c64) == alignof(std::complex<double>),
                    "c64 layout must match std::complex<double>");
      info = host_lapack::heevd_batch(
          n, batch, reinterpret_cast<std::complex<double>*>(h_mats), nn, h_evals, n);
    }
    if (info == 0) return;
  }
  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  QScalar* d_A = ar.alloc<QScalar>(nn);
  double* d_w = ar.alloc<double>(n);
  for (int b = 0; b < batch; ++b) {
    dev.upload(d_A, h_mats + static_cast<std::size_t>(b) * nn,
               static_cast<std::size_t>(nn) * sizeof(QScalar));
    eigendecompose_one<QScalar>(dev, d_A, n, d_w);
    dev.download(h_mats + static_cast<std::size_t>(b) * nn, d_A,
                 static_cast<std::size_t>(nn) * sizeof(QScalar));
    dev.download(h_evals + static_cast<std::size_t>(b) * n, d_w,
                 static_cast<std::size_t>(n) * sizeof(double));
  }
}

// Exact 24-bit FP32 or FP64 batched GEMM (no BF16x2 truncation; used for ISDF normal equations & Q_tau).
template <class T>
inline void isdf_exact_gemm(Device& dev, char op_a, char op_b, int m, int n, int k,
                            T alpha, const T* a, int lda, i64 stride_a, const T* b, int ldb, i64 stride_b,
                            T beta, T* c, int ldc, i64 stride_c, int batch) {
  if (m <= 0 || n <= 0 || k <= 0 || batch <= 0) return;
  if constexpr (std::is_same_v<T, double>) {
    if (batch == 1) {
      gemm_f64(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      return;
    }
  }
  gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
}

// Exact host cyclic Jacobi eigensolver for tiny (n <= 36) real/Hermitian matrices
template <class QScalar>
void jacobi_eig_small(int n, std::vector<QScalar>& A, std::vector<double>& evals, std::vector<QScalar>& V) {
  evals.assign(n, 0.0);
  V.assign(static_cast<std::size_t>(n) * n, q_zero<QScalar>());
  for (int i = 0; i < n; ++i) V[static_cast<std::size_t>(i) * n + i] = q_one<QScalar>();
  if (n <= 0) return;
  if (n == 1) {
    evals[0] = q_real(A[0]);
    return;
  }
  double scale = 0.0;
  for (int i = 0; i < n; ++i) scale = std::max(scale, std::abs(q_real(A[static_cast<std::size_t>(i) * n + i])));
  for (int q = 0; q < n; ++q)
    for (int p = 0; p < q; ++p) scale = std::max(scale, std::sqrt(q_norm2(A[static_cast<std::size_t>(q) * n + p])));
  if (scale == 0.0) return;

  for (int sweep = 0; sweep < 64; ++sweep) {
    double max_off = 0.0;
    for (int q = 1; q < n; ++q)
      for (int p = 0; p < q; ++p) max_off = std::max(max_off, std::sqrt(q_norm2(A[static_cast<std::size_t>(q) * n + p])));
    if (max_off <= 1.0e-15 * scale) break;
    for (int p = 0; p < n - 1; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const QScalar z = A[static_cast<std::size_t>(q) * n + p];
        const double r = std::sqrt(q_norm2(z));
        if (r <= 1.0e-30 * scale) continue;
        const double a = q_real(A[static_cast<std::size_t>(p) * n + p]);
        const double b = q_real(A[static_cast<std::size_t>(q) * n + q]);
        const double tau = (b - a) / (2.0 * r);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                      : (-1.0 / (-tau + std::hypot(1.0, tau)));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;
        const QScalar ep = q_scale(z, 1.0 / r);
        const QScalar em = q_conj(ep);

        A[static_cast<std::size_t>(p) * n + p] = q_from_real<QScalar>(a - t * r);
        A[static_cast<std::size_t>(q) * n + q] = q_from_real<QScalar>(b + t * r);
        A[static_cast<std::size_t>(q) * n + p] = q_zero<QScalar>();
        A[static_cast<std::size_t>(p) * n + q] = q_zero<QScalar>();
        for (int k = 0; k < n; ++k) {
          if (k == p || k == q) continue;
          const QScalar akp = A[static_cast<std::size_t>(p) * n + k];
          const QScalar akq = A[static_cast<std::size_t>(q) * n + k];
          const QScalar nkp = q_scale(akp, c) - q_scale(q_mul(em, akq), s);
          const QScalar nkq = q_scale(q_mul(ep, akp), s) + q_scale(akq, c);
          A[static_cast<std::size_t>(p) * n + k] = nkp;
          A[static_cast<std::size_t>(k) * n + p] = q_conj(nkp);
          A[static_cast<std::size_t>(q) * n + k] = nkq;
          A[static_cast<std::size_t>(k) * n + q] = q_conj(nkq);
        }
        for (int k = 0; k < n; ++k) {
          const QScalar vkp = V[static_cast<std::size_t>(p) * n + k];
          const QScalar vkq = V[static_cast<std::size_t>(q) * n + k];
          V[static_cast<std::size_t>(p) * n + k] = q_scale(vkp, c) - q_scale(q_mul(em, vkq), s);
          V[static_cast<std::size_t>(q) * n + k] = q_scale(q_mul(ep, vkp), s) + q_scale(vkq, c);
        }
      }
    }
  }
  for (int i = 0; i < n; ++i) evals[i] = q_real(A[static_cast<std::size_t>(i) * n + i]);
}

// Exact Schur/Cauchy head-wing perturbation E_d = Delta M_x(Q_d) - diag(0, Delta M_x(Q_body))
// (Jansen, Liu & Angyan, JCP 133, 174106 (2010); Bates & Furche, JCP 139, 171103 (2013)).
template <class QScalar>
void build_ed_perturbation(int ng_q, int mode, double tol_E, const std::vector<double>& h_evals,
                           const std::array<QScalar, 9>& h_H, const std::vector<QScalar>& h_W_hat,
                           std::array<int, 13>& r_E, std::array<int, 13>& off_E,
                           std::vector<QScalar>& h_F_head, std::vector<QScalar>& h_F_body_hat,
                           std::vector<double>& h_s_E) {
  r_E.fill(0);
  off_E.fill(0);
  h_F_head.clear();
  h_F_body_hat.clear();
  h_s_E.clear();

  if (ng_q == 0) {
    for (int d = 0; d < 13; ++d) {
      off_E[d] = static_cast<int>(h_s_E.size());
      const double qv[3] = {kLebedev26[d].x, kLebedev26[d].y, kLebedev26[d].z};
      double hd = 0.0;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) hd += qv[a] * q_real(h_H[b * 3 + a]) * qv[b];
      const double dm = delta_mx(std::max(0.0, hd), mode);
      if (dm > tol_E) {
        r_E[d] = 1;
        h_F_head.push_back(q_from_real<QScalar>(std::sqrt(dm)));
        h_s_E.push_back(1.0);
      }
    }
    return;
  }

  const double lam_max = std::max(0.0, h_evals[ng_q - 1]);
  double h_max = 0.0;
  for (int d = 0; d < 13; ++d) {
    const double qv[3] = {kLebedev26[d].x, kLebedev26[d].y, kLebedev26[d].z};
    double hd = 0.0;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) hd += qv[a] * q_real(h_H[b * 3 + a]) * qv[b];
    h_max = std::max(h_max, hd);
  }
  double w_frob2 = 0.0;
  for (const QScalar& v : h_W_hat) w_frob2 += q_norm2(v);
  const double c_bound = std::max(1.0, lam_max + h_max + std::sqrt(w_frob2));
  const int M_t = (c_bound > 100.0) ? 32 : 24;
  std::vector<double> ux, uw;
  make_unit_gauss_legendre(M_t, ux, uw);

  const int M = (mode == 1) ? M_t : (M_t + 1);
  std::vector<double> t_nodes(M), beta_nodes(M);
  const double log1pc = std::log1p(c_bound);
  const double jac_pref = log1pc / c_bound;
  for (int m = 0; m < M_t; ++m) {
    const double eu = std::exp(ux[m] * log1pc);
    const double tm = (eu - 1.0) / c_bound;
    const double wtm = uw[m] * jac_pref * eu;
    t_nodes[m] = tm;
    beta_nodes[m] = (mode == 1) ? (wtm * tm) : (-wtm * tm);
  }
  if (mode == 2) {
    t_nodes[M_t] = 1.0;
    beta_nodes[M_t] = 1.0;
  }

  std::vector<QScalar> w_d(ng_q), y_vec(ng_q);
  std::vector<double> sm_m1(M), s_val(M);
  std::vector<QScalar> Q_Y, R_Y, H_E, W_E;
  std::vector<double> mu_E;

  for (int d = 0; d < 13; ++d) {
    off_E[d] = static_cast<int>(h_s_E.size());
    const double qv[3] = {kLebedev26[d].x, kLebedev26[d].y, kLebedev26[d].z};
    double hd = 0.0;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) hd += qv[a] * q_real(h_H[b * 3 + a]) * qv[b];
    hd = std::max(0.0, hd);

    for (int g = 0; g < ng_q; ++g) {
      w_d[g] = q_scale(h_W_hat[0 * ng_q + g], qv[0]) +
               q_scale(h_W_hat[1 * ng_q + g], qv[1]) +
               q_scale(h_W_hat[2 * ng_q + g], qv[2]);
    }

    Q_Y.clear();
    Q_Y.reserve(static_cast<std::size_t>(M) * ng_q);
    R_Y.assign(static_cast<std::size_t>(M) * M, q_zero<QScalar>());
    int p_y = 0;

    for (int m = 0; m < M; ++m) {
      const double tm = t_nodes[m];
      double w2_term = 0.0, y_norm2 = 0.0;
      for (int g = 0; g < ng_q; ++g) {
        const double lam = std::max(0.0, h_evals[g]);
        const double inv_d = 1.0 / (1.0 + tm * lam);
        const QScalar yv = q_scale(w_d[g], -tm * inv_d);
        y_vec[g] = yv;
        w2_term += q_norm2(w_d[g]) * inv_d;
        y_norm2 += q_norm2(yv);
      }
      sm_m1[m] = tm * hd - tm * tm * w2_term;
      s_val[m] = std::max(1.0e-12, 1.0 + sm_m1[m]);

      const double norm0 = std::sqrt(y_norm2);
      if (norm0 <= 1.0e-15) continue;
      for (int pass = 0; pass < 2; ++pass) {
        for (int k = 0; k < p_y; ++k) {
          const QScalar* qk = Q_Y.data() + static_cast<std::size_t>(k) * ng_q;
          QScalar h = q_zero<QScalar>();
          for (int g = 0; g < ng_q; ++g) h += q_conj_mul(qk[g], y_vec[g]);
          R_Y[static_cast<std::size_t>(k) * M + m] += h;
          for (int g = 0; g < ng_q; ++g) y_vec[g] -= q_mul(h, qk[g]);
        }
      }
      double rem2 = 0.0;
      for (int g = 0; g < ng_q; ++g) rem2 += q_norm2(y_vec[g]);
      const double rem = std::sqrt(rem2);
      if (rem > 1.0e-14 * norm0) {
        const double inv_r = 1.0 / rem;
        const std::size_t base = Q_Y.size();
        Q_Y.resize(base + static_cast<std::size_t>(ng_q));
        for (int g = 0; g < ng_q; ++g) Q_Y[base + g] = q_scale(y_vec[g], inv_r);
        R_Y[static_cast<std::size_t>(p_y) * M + m] = q_from_real<QScalar>(rem);
        ++p_y;
      }
    }

    const int ne = 1 + p_y;
    H_E.assign(static_cast<std::size_t>(ne) * ne, q_zero<QScalar>());
    double h00 = 0.0;
    for (int m = 0; m < M; ++m) h00 += beta_nodes[m] * (sm_m1[m] / s_val[m]);
    H_E[0] = q_from_real<QScalar>(h00);
    for (int k = 0; k < p_y; ++k) {
      QScalar h0k = q_zero<QScalar>();
      for (int m = 0; m < M; ++m) {
        const double coeff = -beta_nodes[m] / s_val[m];
        h0k += q_scale(q_conj(R_Y[static_cast<std::size_t>(k) * M + m]), coeff);
      }
      H_E[static_cast<std::size_t>(1 + k) * ne + 0] = h0k;
      H_E[0 * ne + (1 + k)] = q_conj(h0k);
    }
    for (int k2 = 0; k2 < p_y; ++k2) {
      for (int k1 = 0; k1 <= k2; ++k1) {
        QScalar acc = q_zero<QScalar>();
        for (int m = 0; m < M; ++m) {
          const double coeff = -beta_nodes[m] / s_val[m];
          acc += q_scale(q_mul(R_Y[static_cast<std::size_t>(k1) * M + m],
                               q_conj(R_Y[static_cast<std::size_t>(k2) * M + m])),
                         coeff);
        }
        if (k1 == k2) {
          H_E[static_cast<std::size_t>(1 + k2) * ne + (1 + k1)] = q_from_real<QScalar>(q_real(acc));
        } else {
          H_E[static_cast<std::size_t>(1 + k2) * ne + (1 + k1)] = acc;
          H_E[static_cast<std::size_t>(1 + k1) * ne + (1 + k2)] = q_conj(acc);
        }
      }
    }

    jacobi_eig_small<QScalar>(ne, H_E, mu_E, W_E);
    int kept = 0;
    for (int k = 0; k < ne; ++k) {
      if (std::abs(mu_E[k]) <= tol_E) continue;
      const double sgn = (mu_E[k] >= 0.0) ? 1.0 : -1.0;
      const double sc = std::sqrt(std::abs(mu_E[k]));
      h_s_E.push_back(sgn);
      h_F_head.push_back(q_scale(W_E[static_cast<std::size_t>(k) * ne + 0], sc));
      const std::size_t b_off = h_F_body_hat.size();
      h_F_body_hat.resize(b_off + static_cast<std::size_t>(ng_q), q_zero<QScalar>());
      for (int j = 0; j < p_y; ++j) {
        const QScalar wj = q_scale(W_E[static_cast<std::size_t>(k) * ne + (1 + j)], sc);
        if (q_norm2(wj) == 0.0) continue;
        const QScalar* qj = Q_Y.data() + static_cast<std::size_t>(j) * ng_q;
        for (int g = 0; g < ng_q; ++g) h_F_body_hat[b_off + g] += q_mul(qj[g], wj);
      }
      ++kept;
    }
    r_E[d] = kept;
  }
}

struct CanonSphere {
  Vec3 q{{0.0, 0.0, 0.0}};
  std::vector<i32> miller;   // [3 * ng]
  std::vector<double> gain;  // [ng]: sqrt(v_LR(G + q) / (vol * nk))
  std::vector<i32> inv_g;    // [ng]: index g' in sp[neg_q] with G_{g'} + q_neg = -(G_g + q)
  int ng() const { return static_cast<int>(gain.size()); }
};

std::vector<CanonSphere> build_all_spheres(const Lattice& lat, const std::vector<Index>& qpos,
                                           const std::vector<int>& neg_q, const Index& mesh,
                                           double omega, double pcut, int nk) {
  const int nq = static_cast<int>(qpos.size());
  std::vector<CanonSphere> spheres(nq);
  const Mat3 a = lat.a(), b = lat.b();
  int lim[3];
  for (int d = 0; d < 3; ++d) {
    const Vec3 row{{a.m[d][0], a.m[d][1], a.m[d][2]}};
    lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi)) + 1;
  }
  const double pcut2 = pcut * pcut;
  const double scale = std::sqrt(kFourPi / (lat.volume() * static_cast<double>(nk)));
  const double inv_8w2 = 0.125 / (omega * omega);

  for (int qi = 0; qi < nq; ++qi) {
    if (qi > neg_q[qi]) continue;
    CanonSphere& sp = spheres[qi];
    for (int d = 0; d < 3; ++d) {
      const int s = qpos[qi][d];
      sp.q[d] = static_cast<double>(s > mesh[d] / 2 ? s - mesh[d] : s) / static_cast<double>(mesh[d]);
    }
    std::unordered_map<i64, i32> lut;
    for (int m0 = -lim[0]; m0 <= lim[0]; ++m0) {
      for (int m1 = -lim[1]; m1 <= lim[1]; ++m1) {
        for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
          const Vec3 p = vecmat({{m0 + sp.q[0], m1 + sp.q[1], m2 + sp.q[2]}}, b);
          const double p2 = dot(p, p);
          if (p2 < 1.0e-14 || p2 > pcut2) continue;
          const i32 idx = static_cast<i32>(sp.gain.size());
          sp.miller.push_back(m0);
          sp.miller.push_back(m1);
          sp.miller.push_back(m2);
          sp.gain.push_back(scale / std::sqrt(p2) * std::exp(-inv_8w2 * p2));
          if (qi == neg_q[qi]) lut[pack_miller(m0, m1, m2)] = idx;
        }
      }
    }
    const int ng = sp.ng();
    sp.inv_g.resize(ng);
    if (qi == neg_q[qi]) {
      const int g0[3] = {
          static_cast<int>(std::llround(2.0 * sp.q[0])),
          static_cast<int>(std::llround(2.0 * sp.q[1])),
          static_cast<int>(std::llround(2.0 * sp.q[2])),
      };
      for (int g = 0; g < ng; ++g) {
        const i64 key = pack_miller(-sp.miller[3 * g + 0] - g0[0],
                                    -sp.miller[3 * g + 1] - g0[1],
                                    -sp.miller[3 * g + 2] - g0[2]);
        const auto it = lut.find(key);
        LDFT_REQUIRE(it != lut.end(), "periodic Bloch-ISDF xring: self-inverse sphere involution missing");
        sp.inv_g[g] = it->second;
      }
    } else {
      for (int g = 0; g < ng; ++g) sp.inv_g[g] = g;
      CanonSphere& spn = spheres[neg_q[qi]];
      spn.q = {{-sp.q[0], -sp.q[1], -sp.q[2]}};
      spn.miller.resize(sp.miller.size());
      for (std::size_t i = 0; i < sp.miller.size(); ++i) spn.miller[i] = -sp.miller[i];
      spn.gain = sp.gain;
      spn.inv_g = sp.inv_g;
    }
  }
  return spheres;
}

int estimate_ng_lr_q0(const Lattice& lat, double pcut) {
  const Mat3 a = lat.a(), b = lat.b();
  int lim[3];
  for (int d = 0; d < 3; ++d) {
    const Vec3 row{{a.m[d][0], a.m[d][1], a.m[d][2]}};
    lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi)) + 1;
  }
  const double pcut2 = pcut * pcut;
  int cnt = 0;
  for (int m0 = -lim[0]; m0 <= lim[0]; ++m0) {
    for (int m1 = -lim[1]; m1 <= lim[1]; ++m1) {
      for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
        const Vec3 p = vecmat({{static_cast<double>(m0), static_cast<double>(m1), static_cast<double>(m2)}}, b);
        const double p2 = dot(p, p);
        if (p2 >= 1.0e-14 && p2 <= pcut2) ++cnt;
      }
    }
  }
  return cnt;
}

double parse_nmu_mult() {
  double mult = 1.2;
  if (const char* env = std::getenv("LOUPDFT_ISDF_NMU_MULT")) {
    const double v = std::atof(env);
    if (std::isfinite(v) && v >= 0.4 && v <= 8.0) mult = v;
  }
  return mult;
}

int choose_nmu(i64 nfft, int ng_lr_max, int n_occ_max, bool fp64_body = false) {
  double mult = parse_nmu_mult();
  const bool explicit_mult = (std::getenv("LOUPDFT_ISDF_NMU_MULT") != nullptr);
  if (!explicit_mult && fp64_body) mult = std::max(mult, 1.6);
  const int ng_safe = std::max(1, ng_lr_max);
  int nmu = static_cast<int>(std::ceil(mult * static_cast<double>(ng_safe)));
  if (!explicit_mult) {
    nmu = std::max(nmu, 6 * n_occ_max);
  }
  nmu = std::max(1, static_cast<int>(std::min<i64>(nfft, nmu)));
  return nmu;
}

// -----------------------------------------------------------------------------
// GPU Kernels (HIP-portable: LDFT_HIP_BOUNDS, zero warp-size assumptions, zero std:: in device code)
// -----------------------------------------------------------------------------

// Coalesced 32x32 shared-memory tiled transpose:
//   src[k * M + m] -> dst[m * nk + kc] where k = (d_slot ? d_slot[kc] : kc), optional conj.
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void isdf_transpose_nk_to_m_kernel(
    const T* __restrict__ src, T* __restrict__ dst, const int* __restrict__ d_slot,
    int nk, i64 M, bool do_conj) {
  __shared__ T tile[32][33];
  const int kc0 = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const i64 m_stride = static_cast<i64>(gridDim.x) * 32;

  for (i64 m0 = static_cast<i64>(blockIdx.x) * 32; m0 < M; m0 += m_stride) {
    for (int j = 0; j < 32; j += 8) {
      const int kc = kc0 + ty + j;
      const i64 m = m0 + tx;
      if (kc < nk && m < M) {
        const int k = d_slot ? d_slot[kc] : kc;
        T v = src[static_cast<i64>(k) * M + m];
        if (do_conj) v = IsdfTraits<T>::conj_v(v);
        tile[ty + j][tx] = v;
      }
    }
    __syncthreads();
    for (int j = 0; j < 32; j += 8) {
      const i64 m = m0 + ty + j;
      const int kc = kc0 + tx;
      if (m < M && kc < nk) {
        dst[m * nk + kc] = tile[tx][ty + j];
      }
    }
    __syncthreads();
  }
}

template <class T>
void launch_transpose_nk_to_m(const Device& dev, const T* src, T* dst, const int* d_slot,
                              int nk, i64 M, bool do_conj) {
  if (nk <= 0 || M <= 0) return;
  const dim3 block(32, 8);
  const dim3 grid(static_cast<unsigned>(std::min<i64>(65535, (M + 31) / 32)),
                  static_cast<unsigned>((nk + 31) / 32));
  isdf_transpose_nk_to_m_kernel<T><<<grid, block, 0, dev.stream()>>>(src, dst, d_slot, nk, M, do_conj);
  LDFT_CUDA(gpuGetLastError());
}

// Coalesced 32x32 tiled Real-Gamma nk == 1 fallback contraction:
//   sum_{r, lam, sig} w_mode[r] * Z0[lam, sig] * S1[r, lam, sig] * S1[r, sig, lam]
// Visits only upper-triangular 32x32 tiles (bi <= bj) with 100% coalesced reads of S1 and Z0.
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void isdf_contract_gamma_real_tiled_kernel(
    const T* __restrict__ Z0, const T* __restrict__ S1, const double* __restrict__ w_mode,
    int b_r, int nmu, double scale, double* __restrict__ d_acc) {
  __shared__ T sh_a[32][33];
  __shared__ T sh_b[32][33];
  __shared__ double sh_red[256];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = ty * 32 + tx;
  const int nt = (nmu + 31) / 32;
  const i64 n_utri = static_cast<i64>(nt) * (nt + 1) / 2;
  const i64 n_tasks = static_cast<i64>(b_r) * n_utri;
  const i64 mm = static_cast<i64>(nmu) * nmu;

  double local = 0.0;
  for (i64 task = blockIdx.x; task < n_tasks; task += gridDim.x) {
    const int r = static_cast<int>(task / n_utri);
    const i64 u = task - static_cast<i64>(r) * n_utri;
    // Map upper-triangular index u -> (bi <= bj)
    int bi = static_cast<int>((sqrt(8.0 * static_cast<double>(u) + 1.0) - 1.0) * 0.5);
    while (static_cast<i64>(bi + 1) * (bi + 2) / 2 <= u) ++bi;
    while (static_cast<i64>(bi) * (bi + 1) / 2 > u) --bi;
    const int bj = bi;
    const int row_blk = static_cast<int>(u - static_cast<i64>(bi) * (bi + 1) / 2);
    // Now row_blk <= bj!
    const int lam0 = row_blk * 32;
    const int sig0 = bj * 32;
    const T* S_r = S1 + static_cast<i64>(r) * mm;
    const double wr = w_mode[r];

    for (int j = 0; j < 32; j += 8) {
      const int l = lam0 + tx;
      const int s = sig0 + ty + j;
      sh_a[ty + j][tx] = (l < nmu && s < nmu) ? S_r[static_cast<i64>(s) * nmu + l] : IsdfTraits<T>::zero();
    }
    if (row_blk != bj) {
      for (int j = 0; j < 32; j += 8) {
        const int s = sig0 + tx;
        const int l = lam0 + ty + j;
        sh_b[ty + j][tx] = (l < nmu && s < nmu) ? S_r[static_cast<i64>(l) * nmu + s] : IsdfTraits<T>::zero();
      }
    }
    __syncthreads();

    const double sym = (row_blk == bj) ? 1.0 : 2.0;
    for (int j = 0; j < 32; j += 8) {
      const int l = lam0 + tx;
      const int s = sig0 + ty + j;
      if (l < nmu && s < nmu) {
        const double z = static_cast<double>(Z0[static_cast<i64>(s) * nmu + l]);
        const double s1 = static_cast<double>(sh_a[ty + j][tx]);
        const double s2 = static_cast<double>((row_blk == bj) ? sh_a[tx][ty + j] : sh_b[tx][ty + j]);
        local += (sym * wr) * z * s1 * s2;
      }
    }
    __syncthreads();
  }

  sh_red[tid] = local * scale;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sh_red[tid] += sh_red[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(d_acc, sh_red[0]);
}

// Complex nk == 1 contraction: sum_{r, lam, sig} w_mode[r] * Re(Z0[lam, sig] * S1[r, lam, sig] * conj(S2_bar[r, lam, sig]))
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_contract_gamma_cplx_kernel(
    const T* __restrict__ Z0, const T* __restrict__ S1, const T* __restrict__ S2_bar,
    const double* __restrict__ w_mode, int b_r, int nmu, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const i64 tot = static_cast<i64>(b_r) * mm;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 r = idx / mm;
    const i64 rem = idx - r * mm;
    const c64 z = IsdfTraits<T>::to_q(Z0[rem]);
    const c64 s1 = IsdfTraits<T>::to_q(S1[idx]);
    const c64 s2b = IsdfTraits<T>::to_q(S2_bar[idx]);
    const c64 zs1 = z * s1;
    local += w_mode[r] * (zs1.re * s2b.re + zs1.im * s2b.im);
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Device 1D forward DFT for small radix n in {1, 2, 3, 4} (forward sign: exp(-2pi i r k / n)).
template <class C>
__device__ __forceinline__ void dft1d_fwd_small(int n, C* v) {
  if (n == 2) {
    const C a0 = v[0], a1 = v[1];
    v[0] = a0 + a1;
    v[1] = a0 - a1;
  } else if (n == 3) {
    using R = decltype(v[0].re);
    const R kHalf = static_cast<R>(0.5);
    const R kS3H = static_cast<R>(0.86602540378443864676);
    const C a0 = v[0], a1 = v[1], a2 = v[2];
    const C s = a1 + a2;
    const C d = a1 - a2;
    const R rx = a0.re - kHalf * s.re;
    const R ix = a0.im - kHalf * s.im;
    v[0] = a0 + s;
    v[1] = C{rx + kS3H * d.im, ix - kS3H * d.re};
    v[2] = C{rx - kS3H * d.im, ix + kS3H * d.re};
  } else if (n == 4) {
    const C a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    const C t0 = a0 + a2, t1 = a0 - a2;
    const C t2 = a1 + a3, t3 = a1 - a3;
    v[0] = t0 + t2;
    v[1] = C{t1.re + t3.im, t1.im - t3.re};
    v[2] = t0 - t2;
    v[3] = C{t1.re - t3.im, t1.im + t3.re};
  }
}

// Fused 3D k-FFT + R-space contraction for small k-meshes (n0, n1, n2 in {1, 2, 3, 4}, nk <= 64).
// Eliminates ALL intermediate k-FFT transposes, cuFFT calls, and global memory traffic!
//   S1_k layout:  [k_code * (b_r * b_lam * nmu) + (r * nmu + sig) * b_lam + lam_l]
//   S2b_k layout: [k_code * (b_r * b_lam * nmu) + (sig * b_r + r) * b_lam + lam_l]
//   Z_R layout:   [R * (nmu * nmu) + sig * nmu + lam]
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_fused_kfft_contract_kernel(
    const T* __restrict__ Z_R, const c64* __restrict__ q_phase,
    const T* __restrict__ S1_k, const T* __restrict__ S2b_k,
    const double* __restrict__ w_mode,
    int n0, int n1, int n2, int b_r, int lam0, int b_lam, int nmu,
    double scale, double* __restrict__ d_acc) {
  __shared__ T sh_s1[64][17];
  __shared__ T sh_s2[64][17];
  __shared__ double sh_red[128];

  const int tid = static_cast<int>(threadIdx.x);
  const int nk = n0 * n1 * n2;
  const int n_lam_tiles = (b_lam + 15) / 16;
  const i64 n_tiles = static_cast<i64>(b_r) * nmu * n_lam_tiles;
  const i64 k_stride = static_cast<i64>(b_r) * b_lam * nmu;
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const int total_load = nk * 16;

  double local = 0.0;
  for (i64 tile_id = blockIdx.x; tile_id < n_tiles; tile_id += gridDim.x) {
    const i64 rs = tile_id / n_lam_tiles;
    const int lt = static_cast<int>(tile_id - rs * n_lam_tiles);
    const int r = static_cast<int>(rs / nmu);
    const int sig = static_cast<int>(rs - static_cast<i64>(r) * nmu);
    const int lam_l0 = lt * 16;
    const int nl = (b_lam - lam_l0 < 16) ? (b_lam - lam_l0) : 16;

    const i64 s1_off = (static_cast<i64>(r) * nmu + sig) * b_lam + lam_l0;
    const i64 s2_off = (static_cast<i64>(sig) * b_r + r) * b_lam + lam_l0;
    for (int idx = tid; idx < total_load; idx += 128) {
      const int kc = idx >> 4;
      const int l = idx & 15;
      if (l < nl) {
        sh_s1[kc][l] = S1_k[static_cast<i64>(kc) * k_stride + s1_off + l];
        sh_s2[kc][l] = S2b_k[static_cast<i64>(kc) * k_stride + s2_off + l];
      }
    }
    __syncthreads();

    // Forward 3D DFT along axis 2, axis 1, axis 0 in shared memory
    if (n2 > 1) {
      const int nlines = 2 * n0 * n1 * 16;
      for (int line = tid; line < nlines; line += 128) {
        const int which = line & 1;
        const int tmp = line >> 1;
        const int l = tmp & 15;
        const int p01 = tmp >> 4;
        if (l < nl) {
          T (*sh)[17] = (which == 0) ? sh_s1 : sh_s2;
          T v[4];
          const int base = p01 * n2;
          for (int k2 = 0; k2 < n2; ++k2) v[k2] = sh[base + k2][l];
          dft1d_fwd_small(n2, v);
          for (int k2 = 0; k2 < n2; ++k2) sh[base + k2][l] = v[k2];
        }
      }
      __syncthreads();
    }
    if (n1 > 1) {
      const int nlines = 2 * n0 * n2 * 16;
      for (int line = tid; line < nlines; line += 128) {
        const int which = line & 1;
        const int tmp = line >> 1;
        const int l = tmp & 15;
        const int p02 = tmp >> 4;
        const int k0 = p02 / n2;
        const int k2 = p02 - k0 * n2;
        if (l < nl) {
          T (*sh)[17] = (which == 0) ? sh_s1 : sh_s2;
          T v[4];
          for (int k1 = 0; k1 < n1; ++k1) v[k1] = sh[(k0 * n1 + k1) * n2 + k2][l];
          dft1d_fwd_small(n1, v);
          for (int k1 = 0; k1 < n1; ++k1) sh[(k0 * n1 + k1) * n2 + k2][l] = v[k1];
        }
      }
      __syncthreads();
    }
    if (n0 > 1) {
      const int nlines = 2 * n1 * n2 * 16;
      const int n12 = n1 * n2;
      for (int line = tid; line < nlines; line += 128) {
        const int which = line & 1;
        const int tmp = line >> 1;
        const int l = tmp & 15;
        const int p12 = tmp >> 4;
        if (l < nl) {
          T (*sh)[17] = (which == 0) ? sh_s1 : sh_s2;
          T v[4];
          for (int k0 = 0; k0 < n0; ++k0) v[k0] = sh[k0 * n12 + p12][l];
          dft1d_fwd_small(n0, v);
          for (int k0 = 0; k0 < n0; ++k0) sh[k0 * n12 + p12][l] = v[k0];
        }
      }
      __syncthreads();
    }

    const i64 z_base = static_cast<i64>(sig) * nmu + (lam0 + lam_l0);
    const double wr = w_mode[r];
    for (int idx = tid; idx < total_load; idx += 128) {
      const int R = idx >> 4;
      const int l = idx & 15;
      if (l < nl) {
        const T qp = IsdfTraits<T>::from_q(q_phase[R]);
        const T z = IsdfTraits<T>::mul_v(Z_R[static_cast<i64>(R) * mm + z_base + l], qp);
        const T zs1 = IsdfTraits<T>::mul_v(z, sh_s1[R][l]);
        local += wr * IsdfTraits<T>::re_conj_mul(zs1, sh_s2[R][l]);
      }
    }
    __syncthreads();
  }

  sh_red[tid] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (tid < s) sh_red[tid] += sh_red[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(d_acc, sh_red[0]);
}

// Fallback periodic 3D k-FFT R-space contraction (Yeh & Morales, JCTC 19, 6197 (2023)) for nk > 64 or mesh[a] > 4:
//   Z_R layout:        [R * (nmu * nmu) + sig * nmu + lam]
//   S1_R layout:       [((r * nmu + sig) * b_lam + lam_l) * nk + R]
//   S2b_R layout:      [((sig * b_r + r) * b_lam + lam_l) * nk + R]
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_contract_kfft_kernel(
    const T* __restrict__ Z_R, const c64* __restrict__ q_phase,
    const T* __restrict__ S1_R, const T* __restrict__ S2b_R,
    const double* __restrict__ w_mode, int b_r, int lam0, int b_lam, int nmu, int nk,
    double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const i64 pair_stride = static_cast<i64>(b_lam) * nmu * nk;
  const i64 tot = static_cast<i64>(b_r) * pair_stride;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 r = idx / pair_stride;
    const i64 rem = idx - r * pair_stride;
    const i64 R = rem % nk;
    const i64 sl = rem / nk;
    const i64 sig = sl / b_lam;
    const i64 lam_l = sl - sig * b_lam;
    const i64 lam = lam0 + lam_l;
    const c64 z = IsdfTraits<T>::to_q(Z_R[R * mm + sig * nmu + lam]) * q_phase[R];
    const c64 s1 = IsdfTraits<T>::to_q(S1_R[idx]);
    const i64 idx2 = ((sig * b_r + r) * b_lam + lam_l) * nk + R;
    const c64 s2b = IsdfTraits<T>::to_q(S2b_R[idx2]);
    const c64 zs1 = z * s1;
    local += w_mode[r] * (zs1.re * s2b.re + zs1.im * s2b.im);
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Batched Re(sum_{i, j} U1[k, r, i, j] * conj(U2[k, r, i, j])) for head-exchange contractions.
// Supports both U1[r][no x no] (stride_k = b_r*no*no) and stacked U1[k][(b_r*no) x no] / U2[k][no x (b_r*no)].
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_contract_u1_u2_stacked_kernel(
    const T* __restrict__ U1, const T* __restrict__ U2, const double* __restrict__ w_mode,
    int nk, int b_r, int no, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 oo = static_cast<i64>(no) * no;
  const i64 k_stride = static_cast<i64>(b_r) * oo;
  const i64 tot = static_cast<i64>(nk) * k_stride;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 k = idx / k_stride;
    const i64 rem = idx - k * k_stride;
    // U2[k] is col-major [no x (b_r * no)]: i fastest, then j, then r -> rem == (r * no + j) * no + i
    const i64 r = rem / oo;
    const i64 ji = rem - r * oo;
    const i64 i = ji % no;
    const i64 j = ji / no;
    // U1[k] is col-major [(b_r * no) x no]: (r * no + i) fastest, then j
    const i64 idx1 = k * k_stride + j * (static_cast<i64>(b_r) * no) + r * no + i;
    local += w_mode[r] * IsdfTraits<T>::re_conj_mul(U2[idx], U1[idx1]);
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Batched Re(sum_{i, j} U1[b, i, j] * conj(U2[b, i, j])) for uniform-batch head-exchange contractions
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_contract_u1_u2_kernel(
    const T* __restrict__ U1, const T* __restrict__ U2, const double* __restrict__ w_mode,
    int b_r, i64 oo, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 tot = static_cast<i64>(b_r) * oo;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 r = idx / oo;
    const double w = w_mode ? w_mode[r] : 1.0;
    local += w * IsdfTraits<T>::re_conj_mul(U2[idx], U1[idx]);
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Path 4A (nk == 1): 16x16 coalesced tiled exact analytic EX2 contraction on (i0..i0+bi, j0..j0+bj).
//   G_tile[(j_loc*nv + b) + (i_loc*nv + a) * (bj*nv)] = D_body[jb, ia]
//   conj(G_tile[(j_loc*nv + a) + (i_loc*nv + b) * (bj*nv)]) = K_body[ib, ja]
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void isdf_mo_ex2_tile_kernel(
    const T* __restrict__ G_tile,
    const typename IsdfTraits<T>::QScalar* __restrict__ A_head,
    const typename IsdfTraits<T>::QScalar* __restrict__ B_head,
    const double* __restrict__ d_qvec, bool do_hw,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    int i0, int bi, int j0, int bj, int nv, double scale, double* __restrict__ d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  __shared__ T sh_K[16][17];
  __shared__ double sh_red[256];

  const int tx = static_cast<int>(threadIdx.x);  // 0..15 (b in D, a in K-load)
  const int ty = static_cast<int>(threadIdx.y);  // 0..15 (a in D, b in K-load)
  const int tid = ty * 16 + tx;
  const int n_ab = (nv + 15) / 16;
  const i64 n_ab2 = static_cast<i64>(n_ab) * n_ab;
  const i64 n_tasks = static_cast<i64>(bi) * bj * n_ab2;
  const i64 n_jb = static_cast<i64>(bj) * nv;

  double local = 0.0;
  for (i64 task = blockIdx.x; task < n_tasks; task += gridDim.x) {
    const i64 ij = task / n_ab2;
    const i64 ab_t = task - ij * n_ab2;
    const int i_loc = static_cast<int>(ij / bj);
    const int j_loc = static_cast<int>(ij - static_cast<i64>(i_loc) * bj);
    const int at = static_cast<int>(ab_t / n_ab);
    const int bt = static_cast<int>(ab_t - static_cast<i64>(at) * n_ab);
    const int a0 = at * 16;
    const int b0 = bt * 16;

    if (G_tile != nullptr) {
      const int ak = a0 + tx;
      const int bk = b0 + ty;
      sh_K[ty][tx] = (ak < nv && bk < nv)
                         ? G_tile[(static_cast<i64>(j_loc) * nv + ak) +
                                  (static_cast<i64>(i_loc) * nv + bk) * n_jb]
                         : IsdfTraits<T>::zero();
    }
    __syncthreads();

    const int a = a0 + ty;
    const int b = b0 + tx;
    if (a < nv && b < nv) {
      const int i = i0 + i_loc;
      const int j = j0 + j_loc;
      const double df1 = fo[i] - fv[a];
      const double df2 = fo[j] - fv[b];
      const double d1 = ev[a] - eo[i];
      const double d2 = ev[b] - eo[j];
      if (df1 > 1.0e-12 && df2 > 1.0e-12 && d1 > 1.0e-10 && d2 > 1.0e-10) {
        const double w_ex = IsdfTraits<T>::is_fp64
                                ? (df1 * df2 / (d1 + d2))
                                : static_cast<double>(static_cast<float>(df1 * df2) / static_cast<float>(d1 + d2));
        if (!do_hw) {
          if (G_tile != nullptr) {
            const T dv = G_tile[(static_cast<i64>(j_loc) * nv + b) + (static_cast<i64>(i_loc) * nv + a) * n_jb];
            local += w_ex * IsdfTraits<T>::re_conj_mul(dv, sh_K[tx][ty]);
          }
        } else {
          const QScalar db = (G_tile != nullptr)
                                 ? IsdfTraits<T>::to_q(G_tile[(static_cast<i64>(j_loc) * nv + b) +
                                                              (static_cast<i64>(i_loc) * nv + a) * n_jb])
                                 : q_zero<QScalar>();
          const QScalar kb = (G_tile != nullptr) ? q_conj(IsdfTraits<T>::to_q(sh_K[tx][ty])) : q_zero<QScalar>();
          const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3;
          const i64 ib3 = (static_cast<i64>(i) * nv + b) * 3;
          const i64 ja3 = (static_cast<i64>(j) * nv + a) * 3;
          const i64 jb3 = (static_cast<i64>(j) * nv + b) * 3;
          const QScalar ha_ia0 = A_head[ia3 + 0], ha_ia1 = A_head[ia3 + 1], ha_ia2 = A_head[ia3 + 2];
          const QScalar ha_ib0 = A_head[ib3 + 0], ha_ib1 = A_head[ib3 + 1], ha_ib2 = A_head[ib3 + 2];
          const QScalar hb_ja0 = B_head[ja3 + 0], hb_ja1 = B_head[ja3 + 1], hb_ja2 = B_head[ja3 + 2];
          const QScalar hb_jb0 = B_head[jb3 + 0], hb_jb1 = B_head[jb3 + 1], hb_jb2 = B_head[jb3 + 2];
          double sum13 = 0.0;
          for (int d = 0; d < 13; ++d) {
            const double qx = d_qvec[4 * d + 0];
            const double qy = d_qvec[4 * d + 1];
            const double qz = d_qvec[4 * d + 2];
            const double wd = d_qvec[4 * d + 3];
            const QScalar a_ia = q_scale(ha_ia0, qx) + q_scale(ha_ia1, qy) + q_scale(ha_ia2, qz);
            const QScalar a_ib = q_scale(ha_ib0, qx) + q_scale(ha_ib1, qy) + q_scale(ha_ib2, qz);
            const QScalar b_ja = q_scale(hb_ja0, qx) + q_scale(hb_ja1, qy) + q_scale(hb_ja2, qz);
            const QScalar b_jb = q_scale(hb_jb0, qx) + q_scale(hb_jb1, qy) + q_scale(hb_jb2, qz);
            const QScalar dd = db + q_conj_mul(b_jb, a_ia);
            const QScalar kd = kb + q_conj_mul(a_ib, b_ja);
            sum13 += wd * q_re_mul(dd, kd);
          }
          local += w_ex * sum13;
        }
      }
    }
    __syncthreads();
  }

  sh_red[tid] = local * scale;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sh_red[tid] += sh_red[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(d_acc, sh_red[0]);
}

// Path 4A (nk == 1): 16x16 coalesced pure dot-product contraction of frequency-collapsed DW_sum against K_body (= conj(G_tile^T)).
// Zero energy lookups, zero divisions, 1x launch across all chunked frequencies!
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void isdf_mo_ho_sum_tile_kernel(
    const T* __restrict__ DW_tile, const T* __restrict__ G_tile,
    int bi, int bj, int nv, double scale, double* __restrict__ d_acc) {
  __shared__ T sh_K[16][17];
  __shared__ double sh_red[256];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = ty * 16 + tx;
  const int n_ab = (nv + 15) / 16;
  const i64 n_ab2 = static_cast<i64>(n_ab) * n_ab;
  const i64 n_tasks = static_cast<i64>(bi) * bj * n_ab2;
  const i64 n_jb = static_cast<i64>(bj) * nv;

  double local = 0.0;
  for (i64 task = blockIdx.x; task < n_tasks; task += gridDim.x) {
    const i64 ij = task / n_ab2;
    const i64 ab_t = task - ij * n_ab2;
    const int i_loc = static_cast<int>(ij / bj);
    const int j_loc = static_cast<int>(ij - static_cast<i64>(i_loc) * bj);
    const int at = static_cast<int>(ab_t / n_ab);
    const int bt = static_cast<int>(ab_t - static_cast<i64>(at) * n_ab);
    const int a0 = at * 16;
    const int b0 = bt * 16;

    const int ak = a0 + tx;
    const int bk = b0 + ty;
    sh_K[ty][tx] = (ak < nv && bk < nv)
                       ? G_tile[(static_cast<i64>(j_loc) * nv + ak) +
                                (static_cast<i64>(i_loc) * nv + bk) * n_jb]
                       : IsdfTraits<T>::zero();
    __syncthreads();

    const int a = a0 + ty;
    const int b = b0 + tx;
    if (a < nv && b < nv) {
      const T dw = DW_tile[(static_cast<i64>(j_loc) * nv + b) + (static_cast<i64>(i_loc) * nv + a) * n_jb];
      local += IsdfTraits<T>::re_conj_mul(dw, sh_K[tx][ty]);
    }
    __syncthreads();
  }

  sh_red[tid] = local * scale;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sh_red[tid] += sh_red[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(d_acc, sh_red[0]);
}

// Path 4A-Bloch (nk > 1): TILE x TILE (8 or 16) coalesced tiled exact analytic EX2 contraction on chunk (k1_0..+bk1, k2_0..+bk2).
//   D_buf layout: col-major [(bk2 * nov) x (bk1 * nov)], row = k2_loc*nov + j*nv + b (b fastest!), col = k1_loc*nov + i*nv + a
//   K_bar layout: [bk1 * bk2] contiguous [nov x nov] col-major, row = j*nv + a (a fastest!), col = i*nv + b; K_body = conj(K_bar).
template <class T, int TILE>
__global__ LDFT_HIP_BOUNDS(TILE * TILE) void isdf_bloch_mo_ex2_tile_kernel(
    const T* __restrict__ D_buf, const T* __restrict__ K_bar,
    const typename IsdfTraits<T>::QScalar* __restrict__ A_head,
    const typename IsdfTraits<T>::QScalar* __restrict__ B_head,
    const double* __restrict__ d_qvec,
    const int* __restrict__ d_kplus, const int* __restrict__ d_kminus,
    bool do_hw_q, bool do_p0_khead,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    int k1_0, int bk1, int k2_0, int bk2, int no, int nv, double scale, double* __restrict__ d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  __shared__ T sh_K[TILE][TILE + 1];
  __shared__ double sh_red[TILE * TILE];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = ty * TILE + tx;
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 nov2 = nov * nov;
  const i64 d_ld = static_cast<i64>(bk2) * nov;
  const int n_ab = (nv + TILE - 1) / TILE;
  const i64 n_ab2 = static_cast<i64>(n_ab) * n_ab;
  const i64 n_ij = static_cast<i64>(no) * no;
  const i64 n_per_pair = n_ij * n_ab2;
  const i64 n_tasks = static_cast<i64>(bk1) * bk2 * n_per_pair;

  double local = 0.0;
  for (i64 task = blockIdx.x; task < n_tasks; task += gridDim.x) {
    const i64 pair_u = task / n_per_pair;
    const i64 rem0 = task - pair_u * n_per_pair;
    const i64 ij = rem0 / n_ab2;
    const i64 ab_t = rem0 - ij * n_ab2;
    const int k1_loc = static_cast<int>(pair_u / bk2);
    const int k2_loc = static_cast<int>(pair_u - static_cast<i64>(k1_loc) * bk2);
    const int i = static_cast<int>(ij / no);
    const int j = static_cast<int>(ij - static_cast<i64>(i) * no);
    const int at = static_cast<int>(ab_t / n_ab);
    const int bt = static_cast<int>(ab_t - static_cast<i64>(at) * n_ab);
    const int a0 = at * TILE;
    const int b0 = bt * TILE;

    const T* K_u = K_bar + pair_u * nov2;
    {
      const int ak = a0 + tx;
      const int bk = b0 + ty;
      sh_K[ty][tx] = (ak < nv && bk < nv)
                         ? K_u[(static_cast<i64>(j) * nv + ak) + (static_cast<i64>(i) * nv + bk) * nov]
                         : IsdfTraits<T>::zero();
    }
    __syncthreads();

    const int a = a0 + ty;
    const int b = b0 + tx;
    if (a < nv && b < nv) {
      const int k1 = k1_0 + k1_loc;
      const int k2 = k2_0 + k2_loc;
      const int k1p = d_kplus[k1];
      const int k2m = d_kminus[k2];
      const double df1 = fo[static_cast<i64>(k1) * no + i] - fv[static_cast<i64>(k1p) * nv + a];
      const double df2 = fo[static_cast<i64>(k2) * no + j] - fv[static_cast<i64>(k2m) * nv + b];
      const double d1 = ev[static_cast<i64>(k1p) * nv + a] - eo[static_cast<i64>(k1) * no + i];
      const double d2 = ev[static_cast<i64>(k2m) * nv + b] - eo[static_cast<i64>(k2) * no + j];
      if (df1 > 1.0e-12 && df2 > 1.0e-12 && d1 > 1.0e-10 && d2 > 1.0e-10) {
        const T dv = (D_buf != nullptr)
                         ? D_buf[(static_cast<i64>(k2_loc) * nov + static_cast<i64>(j) * nv + b) +
                                 (static_cast<i64>(k1_loc) * nov + static_cast<i64>(i) * nv + a) * d_ld]
                         : IsdfTraits<T>::zero();
        const T kv_bar = sh_K[tx][ty];
        const bool is_p0 = do_p0_khead && (k2 == k1p);
        const double w_ex = IsdfTraits<T>::is_fp64
                                ? (df1 * df2 / (d1 + d2))
                                : static_cast<double>(static_cast<float>(df1 * df2) / static_cast<float>(d1 + d2));
        if (!do_hw_q && !is_p0) {
          local += w_ex * IsdfTraits<T>::re_conj_mul(dv, kv_bar);
        } else if (!do_hw_q && is_p0) {
          const i64 ib3 = ((static_cast<i64>(k1) * no + i) * nv + b) * 3;
          const i64 ja3 = ((static_cast<i64>(k2) * no + j) * nv + a) * 3;
          QScalar kh = q_zero<QScalar>();
          for (int c = 0; c < 3; ++c) kh += q_conj_mul(A_head[ib3 + c], B_head[ja3 + c]);
          const QScalar kb = q_conj(IsdfTraits<T>::to_q(kv_bar)) + q_scale(kh, 1.0 / 3.0);
          local += w_ex * q_re_mul(IsdfTraits<T>::to_q(dv), kb);
        } else if (do_hw_q && !is_p0) {
          const i64 ia3 = ((static_cast<i64>(k1) * no + i) * nv + a) * 3;
          const i64 jb3 = ((static_cast<i64>(k2) * no + j) * nv + b) * 3;
          QScalar dh = q_zero<QScalar>();
          for (int c = 0; c < 3; ++c) dh += q_conj_mul(B_head[jb3 + c], A_head[ia3 + c]);
          const QScalar db = IsdfTraits<T>::to_q(dv) + q_scale(dh, 1.0 / 3.0);
          local += w_ex * q_re_conj_mul(db, IsdfTraits<T>::to_q(kv_bar));
        } else {
          const QScalar db0 = IsdfTraits<T>::to_q(dv);
          const QScalar kb0 = q_conj(IsdfTraits<T>::to_q(kv_bar));
          const i64 ia3 = ((static_cast<i64>(k1) * no + i) * nv + a) * 3;
          const i64 ib3 = ((static_cast<i64>(k1) * no + i) * nv + b) * 3;
          const i64 ja3 = ((static_cast<i64>(k2) * no + j) * nv + a) * 3;
          const i64 jb3 = ((static_cast<i64>(k2) * no + j) * nv + b) * 3;
          const QScalar ha_ia0 = A_head[ia3 + 0], ha_ia1 = A_head[ia3 + 1], ha_ia2 = A_head[ia3 + 2];
          const QScalar ha_ib0 = A_head[ib3 + 0], ha_ib1 = A_head[ib3 + 1], ha_ib2 = A_head[ib3 + 2];
          const QScalar hb_ja0 = B_head[ja3 + 0], hb_ja1 = B_head[ja3 + 1], hb_ja2 = B_head[ja3 + 2];
          const QScalar hb_jb0 = B_head[jb3 + 0], hb_jb1 = B_head[jb3 + 1], hb_jb2 = B_head[jb3 + 2];
          double sum13 = 0.0;
          for (int d = 0; d < 13; ++d) {
            const double qx = d_qvec[4 * d + 0];
            const double qy = d_qvec[4 * d + 1];
            const double qz = d_qvec[4 * d + 2];
            const double wd = d_qvec[4 * d + 3];
            const QScalar a_ia = q_scale(ha_ia0, qx) + q_scale(ha_ia1, qy) + q_scale(ha_ia2, qz);
            const QScalar a_ib = q_scale(ha_ib0, qx) + q_scale(ha_ib1, qy) + q_scale(ha_ib2, qz);
            const QScalar b_ja = q_scale(hb_ja0, qx) + q_scale(hb_ja1, qy) + q_scale(hb_ja2, qz);
            const QScalar b_jb = q_scale(hb_jb0, qx) + q_scale(hb_jb1, qy) + q_scale(hb_jb2, qz);
            const QScalar dd = db0 + q_conj_mul(b_jb, a_ia);
            const QScalar kd = kb0 + q_conj_mul(a_ib, b_ja);
            sum13 += wd * q_re_mul(dd, kd);
          }
          local += w_ex * sum13;
        }
      }
    }
    __syncthreads();
  }

  sh_red[tid] = local * scale;
  __syncthreads();
  for (int s = (TILE * TILE) / 2; s > 0; s >>= 1) {
    if (tid < s) sh_red[tid] += sh_red[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(d_acc, sh_red[0]);
}

// Path 4A-Bloch (nk > 1): TILE x TILE coalesced pure dot-product contraction of frequency-collapsed DW_sum against K_bar.
// Zero energy lookups, zero divisions, 1x launch for ALL chunked frequencies!
template <class T, int TILE>
__global__ LDFT_HIP_BOUNDS(TILE * TILE) void isdf_bloch_mo_ho_sum_tile_kernel(
    const T* __restrict__ DW_buf, const T* __restrict__ K_bar,
    const typename IsdfTraits<T>::QScalar* __restrict__ A_head,
    const typename IsdfTraits<T>::QScalar* __restrict__ B_head,
    const int* __restrict__ d_kplus,
    bool add_p0_iso_khead,
    int k1_0, int bk1, int k2_0, int bk2, int no, int nv, double scale, double* __restrict__ d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  __shared__ T sh_K[TILE][TILE + 1];
  __shared__ double sh_red[TILE * TILE];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = ty * TILE + tx;
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 nov2 = nov * nov;
  const i64 d_ld = static_cast<i64>(bk2) * nov;
  const int n_ab = (nv + TILE - 1) / TILE;
  const i64 n_ab2 = static_cast<i64>(n_ab) * n_ab;
  const i64 n_ij = static_cast<i64>(no) * no;
  const i64 n_per_pair = n_ij * n_ab2;
  const i64 n_tasks = static_cast<i64>(bk1) * bk2 * n_per_pair;

  double local = 0.0;
  for (i64 task = blockIdx.x; task < n_tasks; task += gridDim.x) {
    const i64 pair_u = task / n_per_pair;
    const i64 rem0 = task - pair_u * n_per_pair;
    const i64 ij = rem0 / n_ab2;
    const i64 ab_t = rem0 - ij * n_ab2;
    const int k1_loc = static_cast<int>(pair_u / bk2);
    const int k2_loc = static_cast<int>(pair_u - static_cast<i64>(k1_loc) * bk2);
    const int i = static_cast<int>(ij / no);
    const int j = static_cast<int>(ij - static_cast<i64>(i) * no);
    const int at = static_cast<int>(ab_t / n_ab);
    const int bt = static_cast<int>(ab_t - static_cast<i64>(at) * n_ab);
    const int a0 = at * TILE;
    const int b0 = bt * TILE;

    const T* K_u = K_bar + pair_u * nov2;
    {
      const int ak = a0 + tx;
      const int bk = b0 + ty;
      sh_K[ty][tx] = (ak < nv && bk < nv)
                         ? K_u[(static_cast<i64>(j) * nv + ak) + (static_cast<i64>(i) * nv + bk) * nov]
                         : IsdfTraits<T>::zero();
    }
    __syncthreads();

    const int a = a0 + ty;
    const int b = b0 + tx;
    if (a < nv && b < nv) {
      const T dw = DW_buf[(static_cast<i64>(k2_loc) * nov + static_cast<i64>(j) * nv + b) +
                          (static_cast<i64>(k1_loc) * nov + static_cast<i64>(i) * nv + a) * d_ld];
      const T kv_bar = sh_K[tx][ty];
      const int k1 = k1_0 + k1_loc;
      const int k2 = k2_0 + k2_loc;
      if (!add_p0_iso_khead || k2 != d_kplus[k1]) {
        local += IsdfTraits<T>::re_conj_mul(dw, kv_bar);
      } else {
        const i64 ib3 = ((static_cast<i64>(k1) * no + i) * nv + b) * 3;
        const i64 ja3 = ((static_cast<i64>(k2) * no + j) * nv + a) * 3;
        QScalar kh = q_zero<QScalar>();
        for (int c = 0; c < 3; ++c) kh += q_conj_mul(A_head[ib3 + c], B_head[ja3 + c]);
        const QScalar kb = q_conj(IsdfTraits<T>::to_q(kv_bar)) + q_scale(kh, 1.0 / 3.0);
        local += q_re_mul(IsdfTraits<T>::to_q(dw), kb);
      }
    }
    __syncthreads();
  }

  sh_red[tid] = local * scale;
  __syncthreads();
  for (int s = (TILE * TILE) / 2; s > 0; s >>= 1) {
    if (tid < s) sh_red[tid] += sh_red[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(d_acc, sh_red[0]);
}

// Exact analytic EX2 for small nk == 1 (max_no <= 4, e.g. 1-electron H-atom machine-precision cancellation!)
template <class QScalar>
__global__ LDFT_HIP_BOUNDS(128) void isdf_exact_ex2_small_kernel(
    const QScalar* __restrict__ D_body, const QScalar* __restrict__ K_body,
    const QScalar* __restrict__ A_head, const QScalar* __restrict__ B_head,
    const double* __restrict__ d_qvec, bool do_hw,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    int no, int nv, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 tot = nov * nov;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 ia = idx / nov;
    const i64 jb = idx - ia * nov;
    const int i = static_cast<int>(ia / nv);
    const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
    const int j = static_cast<int>(jb / nv);
    const int b = static_cast<int>(jb - static_cast<i64>(j) * nv);
    const double df1 = fo[i] - fv[a];
    const double df2 = fo[j] - fv[b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = ev[a] - eo[i];
    const double d2 = ev[b] - eo[j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const QScalar db = (D_body != nullptr) ? D_body[jb + ia * nov] : q_zero<QScalar>();
    const QScalar kb = (K_body != nullptr) ? K_body[(static_cast<i64>(i) * nv + b) + (static_cast<i64>(j) * nv + a) * nov]
                                           : q_zero<QScalar>();
    if (!do_hw) {
      local += (df1 * df2 / (d1 + d2)) * q_re_mul(db, kb);
    } else {
      const i64 ia3 = ia * 3;
      const i64 ib3 = (static_cast<i64>(i) * nv + b) * 3;
      const i64 ja3 = (static_cast<i64>(j) * nv + a) * 3;
      const i64 jb3 = jb * 3;
      const QScalar ha_ia0 = A_head[ia3 + 0], ha_ia1 = A_head[ia3 + 1], ha_ia2 = A_head[ia3 + 2];
      const QScalar ha_ib0 = A_head[ib3 + 0], ha_ib1 = A_head[ib3 + 1], ha_ib2 = A_head[ib3 + 2];
      const QScalar hb_ja0 = B_head[ja3 + 0], hb_ja1 = B_head[ja3 + 1], hb_ja2 = B_head[ja3 + 2];
      const QScalar hb_jb0 = B_head[jb3 + 0], hb_jb1 = B_head[jb3 + 1], hb_jb2 = B_head[jb3 + 2];
      double sum13 = 0.0;
      for (int d = 0; d < 13; ++d) {
        const double qx = d_qvec[4 * d + 0];
        const double qy = d_qvec[4 * d + 1];
        const double qz = d_qvec[4 * d + 2];
        const double wd = d_qvec[4 * d + 3];
        const QScalar a_ia = q_scale(ha_ia0, qx) + q_scale(ha_ia1, qy) + q_scale(ha_ia2, qz);
        const QScalar a_ib = q_scale(ha_ib0, qx) + q_scale(ha_ib1, qy) + q_scale(ha_ib2, qz);
        const QScalar b_ja = q_scale(hb_ja0, qx) + q_scale(hb_ja1, qy) + q_scale(hb_ja2, qz);
        const QScalar b_jb = q_scale(hb_jb0, qx) + q_scale(hb_jb1, qy) + q_scale(hb_jb2, qz);
        const QScalar dd = db + q_conj_mul(b_jb, a_ia);
        const QScalar kd = kb + q_conj_mul(a_ib, b_ja);
        sum13 += wd * q_re_mul(dd, kd);
      }
      local += (df1 * df2 / (d1 + d2)) * sum13;
    }
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// -----------------------------------------------------------------------------
// Context & Shared Data Structures
// -----------------------------------------------------------------------------

struct SpinBands {
  int o_lo = 0, no = 0;
  int v_lo = 0, nv = 0;
  int act_lo = 0, n_act = 0;
};

struct QOrbit {
  int q_idx = 0;
  double q_weight = 0.0;  // orbit_size / nk
};

struct IsdfContext {
  int nspin = 1, nk = 1, nb = 0, mode = 1;
  int nomega_req = 16;
  int ng_lr_max = 0;
  double g_s = 2.0, lr_tol = 1.0e-7;
  bool has_tr = false, do_hw = false, used_ibz = false, use_real_gamma = false;
  bool is_clean_insulator = false;
  bool use_direct_omega = false;  // true for nk == 1 && max_no <= 4 (machine-precision 1-e H-atom!)
  Index mesh{1, 1, 1};
  std::vector<Index> pos;
  std::vector<int> slot;      // 3D code -> k_idx
  std::vector<int> inv_slot;  // k_idx -> 3D code
  std::vector<int> neg_k;
  std::vector<int> neg_q;
  std::vector<CanonSphere> spheres;
  std::vector<QOrbit> q_orbits;
  std::array<SpinBands, 2> sb{};
  std::array<double, 2> mu_spin{0.0, 0.0};
  double dmin_act = 1.0, dmax_act = 1.0;

  // Active quadrature grids (either exact Gauss-Legendre when use_direct_omega, or space-time MinimaxGrid!)
  int nomega = 0;
  int ntau = 0;
  std::vector<double> omegas;         // [nomega]
  std::vector<double> w_omegas;       // [nomega] (already includes 1 / (2*pi)!)
  std::vector<double> taus;           // [ntau]
  std::vector<double> w_taus;         // [ntau]
  std::vector<double> cos_transform;  // [nomega * ntau] row-major gamma[m * ntau + t]
  double dmin_mm = 1.0;

  // Per-spin energies, occupations, optical dipole heads, metallic plasma frequency
  std::array<std::vector<double>, 2> h_eo, h_fo, h_ev, h_fv;
  std::array<std::vector<double>, 2> h_e_act, h_f_act;
  std::array<std::vector<c64>, 2> h_head_plus, h_head_minus;
  std::array<std::vector<double>, 2> h_head_real;
  std::array<double, 3> omega_p_sq{0.0, 0.0, 0.0};
};

template <class QScalar>
struct DevSpinTables {
  double* eo = nullptr;
  double* fo = nullptr;
  double* ev = nullptr;
  double* fv = nullptr;
  QScalar* head_plus = nullptr;
  QScalar* head_minus = nullptr;
};

template <class T>
struct DevIsdfReplicas {
  using QScalar = typename IsdfTraits<T>::QScalar;
  int nmu = 0;
  std::array<DevSpinTables<QScalar>, 2> sp{};
  std::array<QScalar*, 2> psi_o_q{nullptr, nullptr};  // [nk][nmu x no]
  std::array<QScalar*, 2> psi_v_q{nullptr, nullptr};  // [nk][nmu x nv]
  std::array<T*, 2> psi_o_t{nullptr, nullptr};        // [nk][nmu x no]
  std::array<T*, 2> psi_v_t{nullptr, nullptr};        // [nk][nmu x nv]
  T* Z_0 = nullptr;                                   // [nmu x nmu] at p = 0 (body-only)
  T* Z_R = nullptr;                                   // [nk][nmu x nmu] forward k-FFT of Z(p) (nk > 1, R outermost)
  int r_Z_max = 0;                                    // uniform padded Coulomb rank across all p (Path 4A-Bloch)
  std::array<T*, 2> MB_all{nullptr, nullptr};         // [nk_p][nk_a][r_Z_max x nov] precomputed M_B(k_a, k_a+p)
  int* d_kdiff = nullptr;                             // [nk * nk]: kdiff[k1 * nk + k2] = (k2 - k1) mod mesh
  int* d_neg_q = nullptr;                             // [nk]: neg_q[p] = -p mod mesh
  double* d_qvec = nullptr;                           // [13 * 4] Lebedev directions if do_hw
};

struct QEvalStats {
  double ex2 = 0.0;
  double ho = 0.0;
  double drpa_body = 0.0;
  double drpa_head_wings = 0.0;
  std::array<double, 3> eps_inf{1.0, 1.0, 1.0};
  bool has_eps_inf = false;
  i64 rank_sum = 0;
  i64 rank_cnt = 0;
  double t_ex2 = 0.0;
  double t_q_gemm = 0.0;
  double t_q_eig = 0.0;
  double t_hw = 0.0;
  double t_ho_contract = 0.0;
  int r_z_last = 0;
  int r_b_last = 0;
};

inline bool isdf_profile_enabled() {
  static const bool on = []() {
    const char* env = std::getenv("LOUPDFT_ISDF_PROFILE");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
  }();
  return on;
}

inline double isdf_now_s(Device& dev, bool prof) {
  if (!prof) return 0.0;
  dev.sync();
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct DeviceReleaseGuard {
  Device* dev = nullptr;
  ~DeviceReleaseGuard() {
    if (dev) Device::release(dev);
  }
};

// Precomputed host payload produced once in Steps 1-3 and replicated cheaply to response_gpus workers.
template <class T>
struct IsdfSharedPayload {
  using QScalar = typename IsdfTraits<T>::QScalar;
  int nmu = 0;
  std::array<std::vector<QScalar>, 2> h_psi_o;        // [nk][nmu * no]
  std::array<std::vector<QScalar>, 2> h_psi_v;        // [nk][nmu * nv]
  std::vector<T> h_Z0;                                // [nmu * nmu]
  std::vector<T> h_Z_R;                               // [nk][nmu * nmu] (nk > 1, R outermost)
  std::vector<int> h_r_B;                             // [nq_ibz]: SVD-reduced basis rank r_B <= min(ng_q, nmu)
  std::vector<std::vector<QScalar>> h_B_Z_ibz;        // [nq_ibz][r_B * nmu] col-major
  std::vector<std::vector<double>> h_B_s_ibz;         // [nq_ibz][r_B] ascending singular-value^2 (empty if uncompressed)
  std::vector<std::vector<QScalar>> h_Q_red_ibz;      // [nq_ibz][nomega * r_B * r_B] col-major
  std::vector<QScalar> h_Q_stat_red0;                 // [r_B_0 * r_B_0] static q = 0 body matrix for eps_inf (if do_hw)
  bool use_bloch_mo_fast = false;                     // Path 4A-Bloch (nk > 1) precomputed M_B fast path
  int r_Z_max = 0;                                    // uniform padded Coulomb rank across all p
  std::vector<T> h_B_Z_all;                           // [nk][r_Z_max * nmu] col-major, B_Z(-p) == conj(B_Z(p))
};

template <class QScalar>
void upload_spin_tables(Device& dev, Arena& ar, const IsdfContext& ctx,
                        std::array<DevSpinTables<QScalar>, 2>& d_sp) {
  for (int sp = 0; sp < ctx.nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    if (no == 0 || nv == 0) continue;
    d_sp[sp].eo = ar.alloc<double>(static_cast<i64>(ctx.nk) * no);
    d_sp[sp].fo = ar.alloc<double>(static_cast<i64>(ctx.nk) * no);
    d_sp[sp].ev = ar.alloc<double>(static_cast<i64>(ctx.nk) * nv);
    d_sp[sp].fv = ar.alloc<double>(static_cast<i64>(ctx.nk) * nv);
    dev.upload(d_sp[sp].eo, ctx.h_eo[sp].data(), ctx.h_eo[sp].size() * sizeof(double));
    dev.upload(d_sp[sp].fo, ctx.h_fo[sp].data(), ctx.h_fo[sp].size() * sizeof(double));
    dev.upload(d_sp[sp].ev, ctx.h_ev[sp].data(), ctx.h_ev[sp].size() * sizeof(double));
    dev.upload(d_sp[sp].fv, ctx.h_fv[sp].data(), ctx.h_fv[sp].size() * sizeof(double));
    if (ctx.do_hw) {
      if constexpr (std::is_same_v<QScalar, double>) {
        d_sp[sp].head_plus = ar.alloc<double>(static_cast<i64>(ctx.h_head_real[sp].size()));
        dev.upload(d_sp[sp].head_plus, ctx.h_head_real[sp].data(), ctx.h_head_real[sp].size() * sizeof(double));
        d_sp[sp].head_minus = d_sp[sp].head_plus;
      } else {
        d_sp[sp].head_plus = ar.alloc<c64>(static_cast<i64>(ctx.h_head_plus[sp].size()));
        d_sp[sp].head_minus = ar.alloc<c64>(static_cast<i64>(ctx.h_head_minus[sp].size()));
        dev.upload(d_sp[sp].head_plus, ctx.h_head_plus[sp].data(), ctx.h_head_plus[sp].size() * sizeof(c64));
        dev.upload(d_sp[sp].head_minus, ctx.h_head_minus[sp].data(), ctx.h_head_minus[sp].size() * sizeof(c64));
      }
    }
  }
}

template <class T>
void upload_isdf_replica(Device& dev, Arena& ar, const IsdfContext& ctx,
                         const IsdfSharedPayload<T>& pay, DevIsdfReplicas<T>& rep) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_fp64 = IsdfTraits<T>::is_fp64;
  rep.nmu = pay.nmu;
  upload_spin_tables<QScalar>(dev, ar, ctx, rep.sp);
  for (int sp = 0; sp < ctx.nspin; ++sp) {
    if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
    const i64 no_elems = static_cast<i64>(pay.h_psi_o[sp].size());
    const i64 nv_elems = static_cast<i64>(pay.h_psi_v[sp].size());
    rep.psi_o_q[sp] = ar.alloc<QScalar>(no_elems);
    rep.psi_v_q[sp] = ar.alloc<QScalar>(nv_elems);
    dev.upload(rep.psi_o_q[sp], pay.h_psi_o[sp].data(), static_cast<std::size_t>(no_elems) * sizeof(QScalar));
    dev.upload(rep.psi_v_q[sp], pay.h_psi_v[sp].data(), static_cast<std::size_t>(nv_elems) * sizeof(QScalar));
    if constexpr (is_fp64) {
      rep.psi_o_t[sp] = rep.psi_o_q[sp];
      rep.psi_v_t[sp] = rep.psi_v_q[sp];
    } else {
      rep.psi_o_t[sp] = ar.alloc<T>(no_elems);
      rep.psi_v_t[sp] = ar.alloc<T>(nv_elems);
      const QScalar* poq = rep.psi_o_q[sp];
      const QScalar* pvq = rep.psi_v_q[sp];
      T* pot = rep.psi_o_t[sp];
      T* pvt = rep.psi_v_t[sp];
      parallel_for(dev, no_elems, [=] __device__(i64 i) { pot[i] = IsdfTraits<T>::from_q(poq[i]); });
      parallel_for(dev, nv_elems, [=] __device__(i64 i) { pvt[i] = IsdfTraits<T>::from_q(pvq[i]); });
    }
  }
  if (!pay.h_Z0.empty()) {
    rep.Z_0 = ar.alloc<T>(static_cast<i64>(pay.h_Z0.size()));
    dev.upload(rep.Z_0, pay.h_Z0.data(), pay.h_Z0.size() * sizeof(T));
  }
  if (ctx.nk > 1 && !pay.h_Z_R.empty()) {
    rep.Z_R = ar.alloc<T>(static_cast<i64>(pay.h_Z_R.size()));
    dev.upload(rep.Z_R, pay.h_Z_R.data(), pay.h_Z_R.size() * sizeof(T));
  }
  if constexpr (!IsdfTraits<T>::is_real) {
    if (pay.use_bloch_mo_fast && ctx.nk > 1 && pay.r_Z_max > 0 && !pay.h_B_Z_all.empty()) {
      const int nk = ctx.nk;
      const int nmu = pay.nmu;
      const int r_Z_max = pay.r_Z_max;
      rep.r_Z_max = r_Z_max;

      std::vector<int> h_kdiff(static_cast<std::size_t>(nk) * nk);
      for (int k1 = 0; k1 < nk; ++k1) {
        for (int k2 = 0; k2 < nk; ++k2) {
          h_kdiff[static_cast<std::size_t>(k1) * nk + k2] =
              ctx.slot[shifted_idx(ctx.pos[k2], ctx.pos[k1], -1, ctx.mesh)];
        }
      }
      rep.d_kdiff = ar.alloc<int>(static_cast<i64>(nk) * nk);
      rep.d_neg_q = ar.alloc<int>(nk);
      dev.upload(rep.d_kdiff, h_kdiff.data(), h_kdiff.size() * sizeof(int));
      dev.upload(rep.d_neg_q, ctx.neg_q.data(), ctx.neg_q.size() * sizeof(int));

      // Allocate persistent M_B_all[sp][p * nk + ka][r_Z_max x nov] ONCE per replica!
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        if (no == 0 || nv == 0) continue;
        const i64 nov = static_cast<i64>(no) * nv;
        rep.MB_all[sp] = ar.alloc<T>(static_cast<i64>(nk) * nk * r_Z_max * nov);
      }

      ArenaScope mb_sc(ar);
      T* d_BZ_all = ar.alloc<T>(static_cast<i64>(pay.h_B_Z_all.size()));
      dev.upload(d_BZ_all, pay.h_B_Z_all.data(), pay.h_B_Z_all.size() * sizeof(T));
      const T tone = IsdfTraits<T>::one();
      const T tzero = IsdfTraits<T>::zero();
      const i64 bz_stride = static_cast<i64>(r_Z_max) * nmu;

      std::vector<int> h_kplus_p(nk);
      int* d_kplus_p = ar.alloc<int>(nk);
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        if (no == 0 || nv == 0) continue;
        const i64 nov = static_cast<i64>(no) * nv;
        const i64 m_no = static_cast<i64>(nmu) * no;
        const i64 m_nv = static_cast<i64>(nmu) * nv;
        const i64 rz_nov = static_cast<i64>(r_Z_max) * nov;
        const std::size_t one_k_bytes = static_cast<std::size_t>(nmu) * static_cast<std::size_t>(nov) * sizeof(T);
        const int bk = std::min(nk, std::max(1, static_cast<int>((64ULL << 20) / std::max<std::size_t>(1, one_k_bytes))));
        ArenaScope sp_sc(ar);
        T* d_P = ar.alloc<T>(static_cast<i64>(bk) * nmu * nov);
        const T* po_all = rep.psi_o_t[sp];
        const T* pv_all = rep.psi_v_t[sp];

        for (int p = 0; p < nk; ++p) {
          for (int ka = 0; ka < nk; ++ka) {
            h_kplus_p[ka] = ctx.slot[shifted_idx(ctx.pos[ka], ctx.pos[p], 1, ctx.mesh)];
          }
          dev.upload(d_kplus_p, h_kplus_p.data(), static_cast<std::size_t>(nk) * sizeof(int));
          const T* d_BZp = d_BZ_all + static_cast<i64>(p) * bz_stride;
          T* dst_p = rep.MB_all[sp] + static_cast<i64>(p) * nk * rz_nov;
          for (int k0 = 0; k0 < nk; k0 += bk) {
            const int ck = std::min(bk, nk - k0);
            parallel_for(dev, static_cast<i64>(ck) * nmu * nov, [=] __device__(i64 t) {
              const i64 col = t / nmu;
              const i64 mu = t - col * nmu;
              const i64 k_loc = col / nov;
              const i64 ia = col - k_loc * nov;
              const i64 i = ia / nv;
              const i64 a = ia - i * nv;
              const i64 ka = k0 + k_loc;
              const i64 kb = d_kplus_p[ka];
              const T uo = po_all[ka * m_no + i * nmu + mu];
              const T uv = pv_all[kb * m_nv + a * nmu + mu];
              d_P[t] = IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(uo), uv);
            });
            isdf_exact_gemm<T>(dev, 'N', 'N', r_Z_max, static_cast<int>(static_cast<i64>(ck) * nov), nmu, tone,
                               d_BZp, r_Z_max, 0, d_P, nmu, 0, tzero,
                               dst_p + static_cast<i64>(k0) * rz_nov, r_Z_max, 0, 1);
          }
        }
      }
    }
  }
  if (ctx.do_hw) {
    rep.d_qvec = ar.alloc<double>(13 * 4);
    std::vector<double> h_qv(13 * 4);
    for (int d = 0; d < 13; ++d) {
      h_qv[4 * d + 0] = kLebedev26[d].x;
      h_qv[4 * d + 1] = kLebedev26[d].y;
      h_qv[4 * d + 2] = kLebedev26[d].z;
      h_qv[4 * d + 3] = kLebedev26[d].w;
    }
    dev.upload(rep.d_qvec, h_qv.data(), h_qv.size() * sizeof(double));
  }
}

// -----------------------------------------------------------------------------
// Step 4 Primitives: Head-exchange contraction & Tiled 3D k-FFT mode contraction
// -----------------------------------------------------------------------------

// Contract batch of b_r already-alpha-scaled mode amplitudes W1[r][no x nv] and W2[r][nv x no]
// against rank-1 dipole head pair K_head(ib, ja) = conj(ha[i, b]) * hb[j, a]:
//   acc += scale * sum_r w_mode[r] * Re(sum_{i,a,j,b} conj(W2[r, b, j]) * W1[r, i, a] * conj(ha[i, b]) * hb[j, a]).
template <class T>
void contract_modes_times_khead(Device& dev, TcMode tc_mode, int b_r, int no, int nv,
                                const T* d_W1, const T* d_W2,
                                const T* d_ha, const T* d_hb_conj,
                                const double* d_w_mode, double scale, double* d_acc) {
  if (b_r <= 0 || no <= 0 || nv <= 0) return;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 oo = static_cast<i64>(no) * no;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  T* d_U1 = ar.alloc<T>(static_cast<i64>(b_r) * oo);
  T* d_U2 = ar.alloc<T>(static_cast<i64>(b_r) * oo);

  // U1[r] = W1[r] * hb_conj^H  (no x nv) * (nv x no) -> U1[r][i, j] = sum_a W1[r][i, a] * hb[j, a]
  isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, no, no, nv, one,
                    d_W1, no, nov, d_hb_conj, no, 0, zero, d_U1, no, oo, b_r);
  // U2[r] = ha * W2[r]         (no x nv) * (nv x no) -> U2[r][i, j] = sum_b ha[i, b] * W2[r][b, j]
  isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', no, no, nv, one,
                    d_ha, no, 0, d_W2, nv, nov, zero, d_U2, no, oo, b_r);

  const i64 tot = static_cast<i64>(b_r) * oo;
  const int blocks = static_cast<int>(std::min<i64>(512, (tot + 127) / 128));
  isdf_contract_u1_u2_kernel<T><<<blocks, 128, 0, dev.stream()>>>(d_U1, d_U2, d_w_mode, b_r, oo, scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

// Build A_tilde[r][no x nv] and (if !is_real) B_tilde[r][nv x no] for one k and a tile of b_r modes.
//   A_tilde[r][i, a] = sum_mu conj(L_tilde[mu, r] * Psi_o[mu, i](k1)) * Psi_v[mu, a](ka)
//                      [+ sum_c conj(L_head[c, r]) * head_plus[k1, i, a, c]]
//   B_tilde[r][b, j] = sum_mu conj(L_tilde[mu, r] * Psi_v[mu, b](kb)) * Psi_o[mu, j](k2)
//                      [+ sum_c conj(L_head[c, r]) * head_minus[k2, j, b, c]]
template <class T>
void build_ab_tilde_tile(Device& dev, TcMode tc_mode, int nmu, int no, int nv, int b_r,
                         const T* d_L_tile, const typename IsdfTraits<T>::QScalar* d_L_head_tile,
                         const T* d_Psi_o_k1, const T* d_Psi_v_ka,
                         const T* d_Psi_o_k2, const T* d_Psi_v_kb,
                         const typename IsdfTraits<T>::QScalar* d_hp_k1,
                         const typename IsdfTraits<T>::QScalar* d_hm_k2,
                         T* d_A_out, T* d_B_out, T* d_LP_scratch) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();
  const i64 nov = static_cast<i64>(no) * nv;

  if (d_L_tile != nullptr) {
    const i64 m_no = static_cast<i64>(nmu) * no;
    parallel_for(dev, static_cast<i64>(b_r) * m_no, [=] __device__(i64 t) {
      const i64 r = t / m_no;
      const i64 rem = t - r * m_no;
      const i64 mu = rem % nmu;
      d_LP_scratch[t] = IsdfTraits<T>::mul_v(d_L_tile[r * nmu + mu], d_Psi_o_k1[rem]);
    });
    isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', no, nv, nmu, one,
                      d_LP_scratch, nmu, m_no, d_Psi_v_ka, nmu, 0, zero, d_A_out, no, nov, b_r);
  } else {
    dev.zero(d_A_out, static_cast<std::size_t>(b_r) * nov * sizeof(T));
  }

  if (d_L_head_tile != nullptr && d_hp_k1 != nullptr) {
    parallel_for(dev, static_cast<i64>(b_r) * nov, [=] __device__(i64 t) {
      const i64 r = t / nov;
      const i64 rem = t - r * nov;
      const int i = static_cast<int>(rem % no);
      const int a = static_cast<int>(rem / no);
      const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3;
      QScalar acc = IsdfTraits<T>::to_q(d_A_out[t]);
      acc += q_conj_mul(d_L_head_tile[r * 3 + 0], d_hp_k1[ia3 + 0]);
      acc += q_conj_mul(d_L_head_tile[r * 3 + 1], d_hp_k1[ia3 + 1]);
      acc += q_conj_mul(d_L_head_tile[r * 3 + 2], d_hp_k1[ia3 + 2]);
      d_A_out[t] = IsdfTraits<T>::from_q(acc);
    });
  }

  if constexpr (!is_real) {
    if (d_B_out != nullptr) {
      if (d_L_tile != nullptr) {
        const i64 m_nv = static_cast<i64>(nmu) * nv;
        parallel_for(dev, static_cast<i64>(b_r) * m_nv, [=] __device__(i64 t) {
          const i64 r = t / m_nv;
          const i64 rem = t - r * m_nv;
          const i64 mu = rem % nmu;
          d_LP_scratch[t] = IsdfTraits<T>::mul_v(d_L_tile[r * nmu + mu], d_Psi_v_kb[rem]);
        });
        isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', nv, no, nmu, one,
                          d_LP_scratch, nmu, m_nv, d_Psi_o_k2, nmu, 0, zero, d_B_out, nv, nov, b_r);
      } else {
        dev.zero(d_B_out, static_cast<std::size_t>(b_r) * nov * sizeof(T));
      }
      if (d_L_head_tile != nullptr && d_hm_k2 != nullptr) {
        parallel_for(dev, static_cast<i64>(b_r) * nov, [=] __device__(i64 t) {
          const i64 r = t / nov;
          const i64 rem = t - r * nov;
          const int b = static_cast<int>(rem % nv);
          const int j = static_cast<int>(rem / nv);
          const i64 jb3 = (static_cast<i64>(j) * nv + b) * 3;
          QScalar acc = IsdfTraits<T>::to_q(d_B_out[t]);
          acc += q_conj_mul(d_L_head_tile[r * 3 + 0], d_hm_k2[jb3 + 0]);
          acc += q_conj_mul(d_L_head_tile[r * 3 + 1], d_hm_k2[jb3 + 1]);
          acc += q_conj_mul(d_L_head_tile[r * 3 + 2], d_hm_k2[jb3 + 2]);
          d_B_out[t] = IsdfTraits<T>::from_q(acc);
        });
      }
    }
  }
}

// Unified VRAM-bounded O(N_k * R * N_o * N_mu * (N_v + N_mu)) mode-batch contraction engine:
//   - is_laplace == false (HO): alpha(d, df) = df * 2*d / (d^2 + param)  (param = omega^2)
//   - is_laplace == true  (EX2): alpha(d, df) = df * exp(-param * d)      (param = tau)
// Accepts a list of (params, scales, p0_scales) so EX2 hoists A_tilde/B_tilde across all ntau nodes!
// For nk > 1:
//   - Stacks br modes into matrix dimensions and runs ONE isdf_body_gemm(..., batch = nk) per stage,
//   - Uses fused shared-memory 3D k-FFT + contraction for n0, n1, n2 <= 4 (nk <= 64),
//   - Reuses W1[kc] and W2[kc2] directly for add_p0_khead (zero build_ab_tilde recomputation!).
template <class T>
void contract_modes_engine_multi(
    Device& dev, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep, int sp,
    const std::vector<int>& kplus, const std::vector<int>& kminus,
    const c64* d_q_phase,
    int R_tot, const T* d_L_tilde, const typename IsdfTraits<T>::QScalar* d_L_head,
    const double* d_w_mode,
    bool is_laplace, const std::vector<double>& params, const std::vector<double>& global_scales,
    bool add_p0_khead, const std::vector<double>& p0_khead_scales,
    double* d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();

  const int nk = ctx.nk;
  const int nmu = rep.nmu;
  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
  const int n_p = static_cast<int>(params.size());
  if (R_tot <= 0 || no <= 0 || nv <= 0 || nmu <= 0 || n_p <= 0) return;

  const TcMode tc_mode = default_corr_tc_mode(dev);
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 m_no = static_cast<i64>(nmu) * no;
  const i64 m_nv = static_cast<i64>(nmu) * nv;
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const i64 oo = static_cast<i64>(no) * no;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
  const std::size_t budget = std::min<std::size_t>(384ULL << 20, std::max<std::size_t>(32ULL << 20, avail / 3));

  const double* eo_all = rep.sp[sp].eo;
  const double* fo_all = rep.sp[sp].fo;
  const double* ev_all = rep.sp[sp].ev;
  const double* fv_all = rep.sp[sp].fv;

  // --- nk == 1 fallback path (used for huge-nv Gamma where Path 4A doesn't win, or small exact modes) ---
  if (nk == 1) {
    const std::size_t s_copies = is_real ? 1ULL : 2ULL;
    const std::size_t one_mode_bytes =
        (s_copies * static_cast<std::size_t>(mm) +
         static_cast<std::size_t>(std::max(m_no, m_nv)) +
         static_cast<std::size_t>(is_real ? 2 : 4) * static_cast<std::size_t>(nov) +
         static_cast<std::size_t>(is_real ? 1 : 2) * static_cast<std::size_t>(m_no)) *
        sizeof(T);
    const int b_r = std::min(R_tot, std::max(1, std::min(64, static_cast<int>(budget / std::max<std::size_t>(1, one_mode_bytes)))));

    T* d_LP = ar.alloc<T>(static_cast<i64>(b_r) * std::max(m_no, m_nv));
    T* d_A1 = ar.alloc<T>(static_cast<i64>(b_r) * nov);
    T* d_B1 = (!is_real) ? ar.alloc<T>(static_cast<i64>(b_r) * nov) : nullptr;
    T* d_W1 = ar.alloc<T>(static_cast<i64>(b_r) * nov);
    T* d_W2 = (!is_real) ? ar.alloc<T>(static_cast<i64>(b_r) * nov) : nullptr;
    T* d_T1 = ar.alloc<T>(static_cast<i64>(b_r) * m_no);
    T* d_U2 = (!is_real) ? ar.alloc<T>(static_cast<i64>(b_r) * m_no) : nullptr;
    T* d_S1 = ar.alloc<T>(static_cast<i64>(b_r) * mm);
    T* d_S2b = (!is_real) ? ar.alloc<T>(static_cast<i64>(b_r) * mm) : nullptr;
    T* d_ha = add_p0_khead ? ar.alloc<T>(nov) : nullptr;
    T* d_hb_conj = add_p0_khead ? ar.alloc<T>(nov) : nullptr;

    const QScalar* hp0 = rep.sp[sp].head_plus;
    const QScalar* hm0 = rep.sp[sp].head_minus;

    for (int r0 = 0; r0 < R_tot; r0 += b_r) {
      const int br = std::min(b_r, R_tot - r0);
      const T* L_tile = d_L_tilde ? (d_L_tilde + static_cast<i64>(r0) * nmu) : nullptr;
      const QScalar* Lh_tile = d_L_head ? (d_L_head + static_cast<i64>(r0) * 3) : nullptr;
      const double* w_tile = d_w_mode + r0;

      // Hoist A_tilde / B_tilde outside param (tau) loop!
      build_ab_tilde_tile<T>(dev, tc_mode, nmu, no, nv, br, L_tile, Lh_tile,
                             rep.psi_o_t[sp], rep.psi_v_t[sp],
                             rep.psi_o_t[sp], rep.psi_v_t[sp],
                             hp0, hm0, d_A1, d_B1, d_LP);

      for (int ip = 0; ip < n_p; ++ip) {
        const double param = params[ip];
        const double gscale = global_scales[ip];
        const double p0_scale = add_p0_khead ? p0_khead_scales[ip] : 0.0;

        parallel_for(dev, static_cast<i64>(br) * nov, [=] __device__(i64 t) {
          const i64 rem = t % nov;
          const int i = static_cast<int>(rem % no);
          const int a = static_cast<int>(rem / no);
          const double df = fo_all[i] - fv_all[a];
          const double de = ev_all[a] - eo_all[i];
          double al = 0.0;
          if (df > 1.0e-12 && de > 1.0e-10) {
            al = is_laplace ? (df * exp(-param * de)) : (df * (2.0 * de) / (de * de + param));
          }
          d_W1[t] = IsdfTraits<T>::scale_real(d_A1[t], al);
        });
        if constexpr (!is_real) {
          parallel_for(dev, static_cast<i64>(br) * nov, [=] __device__(i64 t) {
            const i64 rem = t % nov;
            const int b = static_cast<int>(rem % nv);
            const int j = static_cast<int>(rem / nv);
            const double df = fo_all[j] - fv_all[b];
            const double de = ev_all[b] - eo_all[j];
            double al = 0.0;
            if (df > 1.0e-12 && de > 1.0e-10) {
              al = is_laplace ? (df * exp(-param * de)) : (df * (2.0 * de) / (de * de + param));
            }
            d_W2[t] = IsdfTraits<T>::scale_real(d_B1[t], al);
          });
        }

        if (add_p0_khead && hp0 != nullptr) {
          const T* W2_khead = d_W2;
          ArenaScope kh_sc(ar);
          if constexpr (is_real) {
            T* W2_real_trans = ar.alloc<T>(static_cast<i64>(br) * nov);
            parallel_for(dev, static_cast<i64>(br) * nov, [=] __device__(i64 t) {
              const i64 r = t / nov;
              const i64 rem = t - r * nov;
              const int b = static_cast<int>(rem % nv);
              const int j = static_cast<int>(rem / nv);
              W2_real_trans[t] = d_W1[r * nov + static_cast<i64>(b) * no + j];
            });
            W2_khead = W2_real_trans;
          }
          for (int c = 0; c < 3; ++c) {
            parallel_for(dev, nov, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % no);
              const int a = static_cast<int>(idx / no);
              const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3 + c;
              d_ha[idx] = IsdfTraits<T>::from_q(hp0[ia3]);
              d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hm0[ia3]));
            });
            contract_modes_times_khead<T>(dev, tc_mode, br, no, nv, d_W1, W2_khead, d_ha, d_hb_conj,
                                          w_tile, p0_scale * (1.0 / 3.0), d_acc);
          }
        }

        isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, no, nmu, nv, one,
                          d_W1, no, nov, rep.psi_v_t[sp], nmu, 0, zero, d_T1, no, m_no, br);
        isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, nmu, no, one,
                          rep.psi_o_t[sp], nmu, 0, d_T1, no, m_no, zero, d_S1, nmu, mm, br);

        if constexpr (is_real) {
          const int nt = (nmu + 31) / 32;
          const i64 n_tasks = static_cast<i64>(br) * (static_cast<i64>(nt) * (nt + 1) / 2);
          const dim3 block(32, 8);
          const unsigned grid = static_cast<unsigned>(std::min<i64>(2048, n_tasks));
          isdf_contract_gamma_real_tiled_kernel<T><<<grid, block, 0, dev.stream()>>>(
              rep.Z_0, d_S1, w_tile, br, nmu, gscale, d_acc);
          LDFT_CUDA(gpuGetLastError());
        } else {
          isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, no, nv, one,
                            rep.psi_v_t[sp], nmu, 0, d_W2, nv, nov, zero, d_U2, nmu, m_no, br);
          isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, nmu, nmu, no, one,
                            d_U2, nmu, m_no, rep.psi_o_t[sp], nmu, 0, zero, d_S2b, nmu, mm, br);
          const i64 tot = static_cast<i64>(br) * mm;
          const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
          isdf_contract_gamma_cplx_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
              rep.Z_0, d_S1, d_S2b, w_tile, br, nmu, gscale, d_acc);
          LDFT_CUDA(gpuGetLastError());
        }
      }
    }
    return;
  }

  // --- nk > 1: Vectorized k-Batched Stacked-Mode 3D k-FFT Convolution ---
  if constexpr (!is_real) {
    const int n0 = ctx.mesh[0], n1 = ctx.mesh[1], n2 = ctx.mesh[2];
    const bool can_fuse_kfft = (n0 <= 4 && n1 <= 4 && n2 <= 4 && nk <= 64);

    // Pre-gather compact k_code-ordered orbitals & energies ONCE (tiny: < 2 MiB)!
    T* d_po_c = ar.alloc<T>(static_cast<i64>(nk) * m_no);
    T* d_pva_c = ar.alloc<T>(static_cast<i64>(nk) * m_nv);
    T* d_pvb_c = ar.alloc<T>(static_cast<i64>(nk) * m_nv);
    double* d_eo_c = ar.alloc<double>(static_cast<i64>(nk) * no);
    double* d_fo_c = ar.alloc<double>(static_cast<i64>(nk) * no);
    double* d_eva_c = ar.alloc<double>(static_cast<i64>(nk) * nv);
    double* d_fva_c = ar.alloc<double>(static_cast<i64>(nk) * nv);
    double* d_evb_c = ar.alloc<double>(static_cast<i64>(nk) * nv);
    double* d_fvb_c = ar.alloc<double>(static_cast<i64>(nk) * nv);
    int* d_slot_k = ar.alloc<int>(nk);
    int* d_kc_plus = ar.alloc<int>(nk);

    std::vector<int> h_kc_plus(nk), h_ka_c(nk), h_kb_c(nk);
    for (int kc = 0; kc < nk; ++kc) {
      const int k = ctx.slot[kc];
      h_ka_c[kc] = kplus[k];
      h_kb_c[kc] = kminus[k];
      h_kc_plus[kc] = ctx.inv_slot[kplus[k]];
    }
    int* d_ka_c = ar.alloc<int>(nk);
    int* d_kb_c = ar.alloc<int>(nk);
    dev.upload(d_slot_k, ctx.slot.data(), static_cast<std::size_t>(nk) * sizeof(int));
    dev.upload(d_ka_c, h_ka_c.data(), static_cast<std::size_t>(nk) * sizeof(int));
    dev.upload(d_kb_c, h_kb_c.data(), static_cast<std::size_t>(nk) * sizeof(int));
    dev.upload(d_kc_plus, h_kc_plus.data(), static_cast<std::size_t>(nk) * sizeof(int));

    const T* po_src = rep.psi_o_t[sp];
    const T* pv_src = rep.psi_v_t[sp];
    parallel_for(dev, static_cast<i64>(nk) * m_no, [=] __device__(i64 t) {
      const i64 kc = t / m_no;
      const i64 rem = t - kc * m_no;
      d_po_c[t] = po_src[static_cast<i64>(d_slot_k[kc]) * m_no + rem];
    });
    parallel_for(dev, static_cast<i64>(nk) * m_nv, [=] __device__(i64 t) {
      const i64 kc = t / m_nv;
      const i64 rem = t - kc * m_nv;
      d_pva_c[t] = pv_src[static_cast<i64>(d_ka_c[kc]) * m_nv + rem];
      d_pvb_c[t] = pv_src[static_cast<i64>(d_kb_c[kc]) * m_nv + rem];
    });
    parallel_for(dev, static_cast<i64>(nk) * no, [=] __device__(i64 t) {
      const i64 kc = t / no;
      const i64 i = t - kc * no;
      const i64 k = d_slot_k[kc];
      d_eo_c[t] = eo_all[k * no + i];
      d_fo_c[t] = fo_all[k * no + i];
    });
    parallel_for(dev, static_cast<i64>(nk) * nv, [=] __device__(i64 t) {
      const i64 kc = t / nv;
      const i64 a = t - kc * nv;
      const i64 ka = d_ka_c[kc];
      const i64 kb = d_kb_c[kc];
      d_eva_c[t] = ev_all[ka * nv + a];
      d_fva_c[t] = fv_all[ka * nv + a];
      d_evb_c[t] = ev_all[kb * nv + a];
      d_fvb_c[t] = fv_all[kb * nv + a];
    });

    // Optional p = 0 head matrices [3][nk][no x nv] pre-packed ONCE outside r0/ip loops!
    const bool do_p0_kh = add_p0_khead && (rep.sp[sp].head_plus != nullptr);
    T* d_ha_all = do_p0_kh ? ar.alloc<T>(3LL * nk * nov) : nullptr;
    T* d_hb_conj_all = do_p0_kh ? ar.alloc<T>(3LL * nk * nov) : nullptr;
    if (do_p0_kh) {
      const QScalar* hp_all = rep.sp[sp].head_plus;
      const QScalar* hm_all = rep.sp[sp].head_minus;
      parallel_for(dev, 3LL * nk * nov, [=] __device__(i64 t) {
        const i64 c = t / (static_cast<i64>(nk) * nov);
        const i64 rem0 = t - c * (static_cast<i64>(nk) * nov);
        const i64 kc = rem0 / nov;
        const i64 rem = rem0 - kc * nov;
        const int i = static_cast<int>(rem % no);
        const int a = static_cast<int>(rem / no);
        const i64 k1 = d_slot_k[kc];
        const i64 k2 = d_ka_c[kc];  // k2 = kplus[k1]
        d_ha_all[t] = IsdfTraits<T>::from_q(hp_all[((k1 * no + i) * nv + a) * 3 + c]);
        d_hb_conj_all[t] = IsdfTraits<T>::from_q(q_conj(hm_all[((k2 * no + i) * nv + a) * 3 + c]));
      });
    }

    // Budget (b_r, b_lam) cleanly across ALL temporary buffers (safe even at 512 MiB arena!)
    const std::size_t rem_avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
    const std::size_t eff_budget = std::min<std::size_t>(budget, (rem_avail * 3) / 4);
    const std::size_t s_mult = can_fuse_kfft ? 2ULL : 4ULL;  // S1_k+S2b_k (+ S1_R+S2b_R if fallback)
    const std::size_t kh_extra = do_p0_kh ? (static_cast<std::size_t>(nov) + 2ULL * static_cast<std::size_t>(oo)) : 0ULL;
    const std::size_t one_mode_full =
        static_cast<std::size_t>(nk) *
        (s_mult * static_cast<std::size_t>(mm) +
         static_cast<std::size_t>(std::max(m_no, m_nv)) +
         4ULL * static_cast<std::size_t>(nov) + kh_extra +
         4ULL * static_cast<std::size_t>(m_no)) *
        sizeof(T);

    int b_lam = nmu;
    int b_r = 1;
    if (one_mode_full <= eff_budget) {
      b_r = std::min(R_tot, std::max(1, std::min(64, static_cast<int>(eff_budget / std::max<std::size_t>(1, one_mode_full)))));
    } else {
      const std::size_t fixed_1 =
          static_cast<std::size_t>(nk) *
          (static_cast<std::size_t>(std::max(m_no, m_nv)) +
           4ULL * static_cast<std::size_t>(nov) + kh_extra +
           2ULL * static_cast<std::size_t>(m_no)) *
          sizeof(T);
      const std::size_t per_lam =
          static_cast<std::size_t>(nk) *
          (s_mult * static_cast<std::size_t>(nmu) + 2ULL * static_cast<std::size_t>(no)) *
          sizeof(T);
      const std::size_t rem_b = (eff_budget > fixed_1) ? (eff_budget - fixed_1) : (eff_budget / 2);
      b_lam = std::min(nmu, std::max(1, static_cast<int>(rem_b / std::max<std::size_t>(1, per_lam))));
      b_r = 1;
    }

    T* d_LP = ar.alloc<T>(static_cast<i64>(nk) * b_r * std::max(m_no, m_nv));
    T* d_A1_base = ar.alloc<T>(static_cast<i64>(nk) * b_r * nov);
    T* d_B1_base = ar.alloc<T>(static_cast<i64>(nk) * b_r * nov);
    T* d_W1 = ar.alloc<T>(static_cast<i64>(nk) * b_r * nov);
    T* d_W2 = ar.alloc<T>(static_cast<i64>(nk) * b_r * nov);
    T* d_T1_raw = ar.alloc<T>(static_cast<i64>(nk) * b_r * m_no);
    T* d_T1 = ar.alloc<T>(static_cast<i64>(nk) * b_r * m_no);
    T* d_U2 = ar.alloc<T>(static_cast<i64>(nk) * b_r * static_cast<i64>(b_lam) * no);
    T* d_U2_r = ar.alloc<T>(static_cast<i64>(nk) * b_r * static_cast<i64>(b_lam) * no);
    T* d_S1_k = ar.alloc<T>(static_cast<i64>(nk) * b_r * static_cast<i64>(b_lam) * nmu);
    T* d_S2b_k = ar.alloc<T>(static_cast<i64>(nk) * b_r * static_cast<i64>(b_lam) * nmu);
    T* d_S1_R = (!can_fuse_kfft) ? ar.alloc<T>(static_cast<i64>(nk) * b_r * static_cast<i64>(b_lam) * nmu) : nullptr;
    T* d_S2b_R = (!can_fuse_kfft) ? ar.alloc<T>(static_cast<i64>(nk) * b_r * static_cast<i64>(b_lam) * nmu) : nullptr;
    T* d_W2_p0 = do_p0_kh ? ar.alloc<T>(static_cast<i64>(nk) * b_r * nov) : nullptr;
    T* d_U1_kh = do_p0_kh ? ar.alloc<T>(static_cast<i64>(nk) * b_r * oo) : nullptr;
    T* d_U2_kh = do_p0_kh ? ar.alloc<T>(static_cast<i64>(nk) * b_r * oo) : nullptr;

    const QScalar* hp_all = rep.sp[sp].head_plus;
    const QScalar* hm_all = rep.sp[sp].head_minus;

    for (int r0 = 0; r0 < R_tot; r0 += b_r) {
      const int br = std::min(b_r, R_tot - r0);
      const T* L_tile = d_L_tilde ? (d_L_tilde + static_cast<i64>(r0) * nmu) : nullptr;
      const QScalar* Lh_tile = d_L_head ? (d_L_head + static_cast<i64>(r0) * 3) : nullptr;
      const double* w_tile = d_w_mode + r0;
      const i64 br_no = static_cast<i64>(br) * no;
      const i64 br_nv = static_cast<i64>(br) * nv;
      const i64 br_nov = static_cast<i64>(br) * nov;
      const i64 br_mno = static_cast<i64>(br) * m_no;
      const i64 br_mnv = static_cast<i64>(br) * m_nv;

      // Stage 1 (HOISTED across all params/taus!): Build A1_base[nk][(br*no) x nv] and B1_base[nk][(br*nv) x no]
      if (L_tile != nullptr) {
        parallel_for(dev, static_cast<i64>(nk) * br_mno, [=] __device__(i64 t) {
          const i64 kc = t / br_mno;
          const i64 rem = t - kc * br_mno;
          const i64 r = rem / m_no;
          const i64 rem2 = rem - r * m_no;
          const i64 mu = rem2 % nmu;
          d_LP[t] = IsdfTraits<T>::mul_v(L_tile[r * nmu + mu], d_po_c[kc * m_no + rem2]);
        });
        isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', static_cast<int>(br_no), nv, nmu, one,
                          d_LP, nmu, br_mno, d_pva_c, nmu, m_nv, zero, d_A1_base, static_cast<int>(br_no), br_nov, nk);

        parallel_for(dev, static_cast<i64>(nk) * br_mnv, [=] __device__(i64 t) {
          const i64 kc = t / br_mnv;
          const i64 rem = t - kc * br_mnv;
          const i64 r = rem / m_nv;
          const i64 rem2 = rem - r * m_nv;
          const i64 mu = rem2 % nmu;
          d_LP[t] = IsdfTraits<T>::mul_v(L_tile[r * nmu + mu], d_pvb_c[kc * m_nv + rem2]);
        });
        isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', static_cast<int>(br_nv), no, nmu, one,
                          d_LP, nmu, br_mnv, d_po_c, nmu, m_no, zero, d_B1_base, static_cast<int>(br_nv), br_nov, nk);
      } else {
        dev.zero(d_A1_base, static_cast<std::size_t>(nk) * br_nov * sizeof(T));
        dev.zero(d_B1_base, static_cast<std::size_t>(nk) * br_nov * sizeof(T));
      }

      if (Lh_tile != nullptr && hp_all != nullptr && hm_all != nullptr) {
        parallel_for(dev, static_cast<i64>(nk) * br_nov, [=] __device__(i64 t) {
          const i64 kc = t / br_nov;
          const i64 rem = t - kc * br_nov;
          const i64 k = d_slot_k[kc];
          // A1_base[kc]: col-major [(br * no) x nv]
          {
            const i64 a = rem / br_no;
            const i64 ri = rem - a * br_no;
            const i64 r = ri / no;
            const i64 i = ri - r * no;
            const i64 ia3 = ((k * no + i) * nv + a) * 3;
            QScalar acc = IsdfTraits<T>::to_q(d_A1_base[t]);
            acc += q_conj_mul(Lh_tile[r * 3 + 0], hp_all[ia3 + 0]);
            acc += q_conj_mul(Lh_tile[r * 3 + 1], hp_all[ia3 + 1]);
            acc += q_conj_mul(Lh_tile[r * 3 + 2], hp_all[ia3 + 2]);
            d_A1_base[t] = IsdfTraits<T>::from_q(acc);
          }
          // B1_base[kc]: col-major [(br * nv) x no]
          {
            const i64 j = rem / br_nv;
            const i64 rb_i = rem - j * br_nv;
            const i64 r = rb_i / nv;
            const i64 b = rb_i - r * nv;
            const i64 jb3 = ((k * no + j) * nv + b) * 3;
            QScalar acc = IsdfTraits<T>::to_q(d_B1_base[t]);
            acc += q_conj_mul(Lh_tile[r * 3 + 0], hm_all[jb3 + 0]);
            acc += q_conj_mul(Lh_tile[r * 3 + 1], hm_all[jb3 + 1]);
            acc += q_conj_mul(Lh_tile[r * 3 + 2], hm_all[jb3 + 2]);
            d_B1_base[t] = IsdfTraits<T>::from_q(acc);
          }
        });
      }

      // Loop over all params (1 for HO; n_my_tau for EX2 — reusing A1_base / B1_base!)
      for (int ip = 0; ip < n_p; ++ip) {
        const double param = params[ip];
        const double gscale = global_scales[ip];
        const double p0_scale = do_p0_kh ? p0_khead_scales[ip] : 0.0;

        // Scale A1_base -> W1[nk][(br*no) x nv] and scale+reshape B1_base -> W2[nk][nv x (br*no)]
        parallel_for(dev, static_cast<i64>(nk) * br_nov, [=] __device__(i64 t) {
          const i64 kc = t / br_nov;
          const i64 rem = t - kc * br_nov;
          // W1: [(br * no) x nv]
          {
            const int a = static_cast<int>(rem / br_no);
            const i64 ri = rem - static_cast<i64>(a) * br_no;
            const int i = static_cast<int>(ri % no);
            const double df1 = d_fo_c[kc * no + i] - d_fva_c[kc * nv + a];
            const double d1 = d_eva_c[kc * nv + a] - d_eo_c[kc * no + i];
            double al1 = 0.0;
            if (df1 > 1.0e-12 && d1 > 1.0e-10) {
              al1 = is_laplace ? (df1 * exp(-param * d1)) : (df1 * (2.0 * d1) / (d1 * d1 + param));
            }
            d_W1[t] = IsdfTraits<T>::scale_real(d_A1_base[t], al1);
          }
          // W2: [nv x (br * no)] col-major from B1_base [(br * nv) x no]
          {
            const int b = static_cast<int>(rem % nv);
            const i64 rj = rem / nv;
            const i64 r = rj / no;
            const int j = static_cast<int>(rj - r * no);
            const double df2 = d_fo_c[kc * no + j] - d_fvb_c[kc * nv + b];
            const double d2 = d_evb_c[kc * nv + b] - d_eo_c[kc * no + j];
            double al2 = 0.0;
            if (df2 > 1.0e-12 && d2 > 1.0e-10) {
              al2 = is_laplace ? (df2 * exp(-param * d2)) : (df2 * (2.0 * d2) / (d2 * d2 + param));
            }
            const i64 src_idx = kc * br_nov + static_cast<i64>(j) * br_nv + r * nv + b;
            d_W2[t] = IsdfTraits<T>::scale_real(d_B1_base[src_idx], al2);
          }
        });

        // Exact p = 0 dipole head reuse: W1[kc] paired with W2[kc_plus[kc]] across ALL nk in 2 batched GEMMs per dir!
        if (do_p0_kh) {
          parallel_for(dev, static_cast<i64>(nk) * br_nov, [=] __device__(i64 t) {
            const i64 kc = t / br_nov;
            const i64 rem = t - kc * br_nov;
            const i64 kc2 = d_kc_plus[kc];
            d_W2_p0[t] = d_W2[kc2 * br_nov + rem];
          });
          const i64 br_oo = static_cast<i64>(br) * oo;
          for (int c = 0; c < 3; ++c) {
            const T* ha_c = d_ha_all + static_cast<i64>(c) * nk * nov;
            const T* hb_c = d_hb_conj_all + static_cast<i64>(c) * nk * nov;
            // U1[kc] = W1[kc] * hb_c[kc]^H -> [(br*no) x no]
            isdf_body_gemm<T>(dev, tc_mode, 'N', 'C', static_cast<int>(br_no), no, nv, one,
                              d_W1, static_cast<int>(br_no), br_nov, hb_c, no, nov,
                              zero, d_U1_kh, static_cast<int>(br_no), br_oo, nk);
            // U2[kc] = ha_c[kc] * W2_p0[kc] -> [no x (br*no)]
            isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', no, static_cast<int>(br_no), nv, one,
                              ha_c, no, nov, d_W2_p0, nv, br_nov,
                              zero, d_U2_kh, no, br_oo, nk);
            const i64 tot = static_cast<i64>(nk) * br_oo;
            const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
            isdf_contract_u1_u2_stacked_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
                d_U1_kh, d_U2_kh, w_tile, nk, br, no, p0_scale * (1.0 / 3.0), d_acc);
            LDFT_CUDA(gpuGetLastError());
          }
        }

        // GEMM 2A (all nk in ONE call!): T1_raw[nk][(br*no) x nmu] = W1 * Psi_v(ka)^H
        isdf_body_gemm<T>(dev, tc_mode, 'N', 'C', static_cast<int>(br_no), nmu, nv, one,
                          d_W1, static_cast<int>(br_no), br_nov, d_pva_c, nmu, m_nv,
                          zero, d_T1_raw, static_cast<int>(br_no), br_mno, nk);
        // Reshape T1_raw[(br*no) x nmu] -> T1[no x (br*nmu)]
        parallel_for(dev, static_cast<i64>(nk) * br_mno, [=] __device__(i64 t) {
          const i64 kc = t / br_mno;
          const i64 rem = t - kc * br_mno;
          const i64 i = rem % no;
          const i64 rs = rem / no;
          const i64 r = rs / nmu;
          const i64 sig = rs - r * nmu;
          d_T1[t] = d_T1_raw[kc * br_mno + sig * br_no + r * no + i];
        });

        for (int lam0 = 0; lam0 < nmu; lam0 += b_lam) {
          const int bl = std::min(b_lam, nmu - lam0);
          const i64 br_bl = static_cast<i64>(br) * bl;
          const i64 br_bl_o = br_bl * no;
          const i64 br_bl_m = br_bl * nmu;

          // GEMM 3A: S1_k[nk][bl x (br*nmu)] = Psi_o[lam0..] * T1
          isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', bl, static_cast<int>(static_cast<i64>(br) * nmu), no, one,
                            d_po_c + lam0, nmu, m_no, d_T1, no, br_mno,
                            zero, d_S1_k, bl, br_bl_m, nk);

          // GEMM 2B: U2[nk][bl x (br*no)] = Psi_v(kb)[lam0..] * W2
          isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', bl, static_cast<int>(br_no), nv, one,
                            d_pvb_c + lam0, nmu, m_nv, d_W2, nv, br_nov,
                            zero, d_U2, bl, br_bl_o, nk);
          // Reshape U2[bl x (br*no)] -> U2_r[(br*bl) x no]
          parallel_for(dev, static_cast<i64>(nk) * br_bl_o, [=] __device__(i64 t) {
            const i64 kc = t / br_bl_o;
            const i64 rem = t - kc * br_bl_o;
            const i64 j = rem / br_bl;
            const i64 rl = rem - j * br_bl;
            const i64 r = rl / bl;
            const i64 lam_l = rl - r * bl;
            d_U2_r[t] = d_U2[kc * br_bl_o + (r * no + j) * bl + lam_l];
          });
          // GEMM 3B: S2b_k[nk][(br*bl) x nmu] = U2_r * Psi_o^H
          isdf_body_gemm<T>(dev, tc_mode, 'N', 'C', static_cast<int>(br_bl), nmu, no, one,
                            d_U2_r, static_cast<int>(br_bl), br_bl_o, d_po_c, nmu, m_no,
                            zero, d_S2b_k, static_cast<int>(br_bl), br_bl_m, nk);

          if (can_fuse_kfft) {
            const int n_lt = (bl + 15) / 16;
            const i64 n_tiles = static_cast<i64>(br) * nmu * n_lt;
            const int blocks = static_cast<int>(std::min<i64>(2048, n_tiles));
            isdf_fused_kfft_contract_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
                rep.Z_R, d_q_phase, d_S1_k, d_S2b_k, w_tile,
                n0, n1, n2, br, lam0, bl, nmu, gscale / static_cast<double>(nk), d_acc);
            LDFT_CUDA(gpuGetLastError());
          } else {
            launch_transpose_nk_to_m<T>(dev, d_S1_k, d_S1_R, nullptr, nk, br_bl_m, false);
            launch_transpose_nk_to_m<T>(dev, d_S2b_k, d_S2b_R, nullptr, nk, br_bl_m, false);
            isdf_kmesh_fft3d(dev, n0, n1, n2, static_cast<int>(br_bl_m), /*inverse=*/false, d_S1_R);
            isdf_kmesh_fft3d(dev, n0, n1, n2, static_cast<int>(br_bl_m), /*inverse=*/false, d_S2b_R);
            const i64 tot = br_bl_m * nk;
            const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
            isdf_contract_kfft_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
                rep.Z_R, d_q_phase, d_S1_R, d_S2b_R, w_tile, br, lam0, bl, nmu, nk,
                gscale / static_cast<double>(nk), d_acc);
            LDFT_CUDA(gpuGetLastError());
          }
        }
      }
    }
  }
}

template <class T>
void contract_modes_engine(
    Device& dev, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep, int sp,
    const std::vector<int>& kplus, const std::vector<int>& kminus,
    const c64* d_q_phase,
    int R_tot, const T* d_L_tilde, const typename IsdfTraits<T>::QScalar* d_L_head,
    const double* d_w_mode,
    bool is_laplace, double param, double global_scale,
    bool add_p0_khead, double p0_khead_scale,
    double* d_acc) {
  contract_modes_engine_multi<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase, R_tot, d_L_tilde, d_L_head, d_w_mode,
                                 is_laplace, {param}, {global_scale}, add_p0_khead, {p0_khead_scale}, d_acc);
}

// -----------------------------------------------------------------------------
// Exact (q = 0, p = 0) Coupled 13-Direction Lebedev Head+Wings Helpers (Batched over all k!)
// -----------------------------------------------------------------------------

// Evaluate exact 13-direction Lebedev EX2 head x head term across ALL k1 == k2 == k in ONE batched pass!
template <class T>
void add_ex2_head_head_laplace_allk(Device& dev, TcMode tc_mode, const IsdfContext& ctx,
                                    const DevIsdfReplicas<T>& rep, int sp,
                                    double tau, double scale, double* d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();

  const int nk = ctx.nk;
  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
  if (no == 0 || nv == 0 || !rep.sp[sp].head_plus) return;
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 oo = static_cast<i64>(no) * no;
  const int nbatch = 13 * nk;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  T* d_W1 = ar.alloc<T>(static_cast<i64>(nbatch) * nov);
  T* d_W2 = ar.alloc<T>(static_cast<i64>(nbatch) * nov);
  T* d_ha = ar.alloc<T>(static_cast<i64>(nbatch) * nov);
  T* d_hb_conj = ar.alloc<T>(static_cast<i64>(nbatch) * nov);
  T* d_U1 = ar.alloc<T>(static_cast<i64>(nbatch) * oo);
  T* d_U2 = ar.alloc<T>(static_cast<i64>(nbatch) * oo);
  double* d_wd = ar.alloc<double>(nbatch);

  const double* eo = rep.sp[sp].eo;
  const double* fo = rep.sp[sp].fo;
  const double* ev = rep.sp[sp].ev;
  const double* fv = rep.sp[sp].fv;
  const QScalar* hp = rep.sp[sp].head_plus;
  const QScalar* hm = rep.sp[sp].head_minus;
  const double* qvec = rep.d_qvec;

  parallel_for(dev, nbatch, [=] __device__(i64 b) {
    d_wd[b] = qvec[4 * (b % 13) + 3];
  });
  parallel_for(dev, static_cast<i64>(nbatch) * nov, [=] __device__(i64 idx) {
    const i64 b = idx / nov;
    const i64 rem = idx - b * nov;
    const int d = static_cast<int>(b % 13);
    const i64 k = b / 13;
    const int i = static_cast<int>(rem % no);
    const int a = static_cast<int>(rem / no);
    const i64 ia3 = ((k * no + i) * nv + a) * 3;
    const double qx = qvec[4 * d + 0];
    const double qy = qvec[4 * d + 1];
    const double qz = qvec[4 * d + 2];
    const QScalar ha_v = q_scale(hp[ia3 + 0], qx) + q_scale(hp[ia3 + 1], qy) + q_scale(hp[ia3 + 2], qz);
    const QScalar hb_v = q_scale(hm[ia3 + 0], qx) + q_scale(hm[ia3 + 1], qy) + q_scale(hm[ia3 + 2], qz);
    const double df = fo[k * no + i] - fv[k * nv + a];
    const double de = ev[k * nv + a] - eo[k * no + i];
    const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * exp(-tau * de)) : 0.0;
    d_ha[idx] = IsdfTraits<T>::from_q(ha_v);
    d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hb_v));
    d_W1[idx] = IsdfTraits<T>::from_q(q_scale(ha_v, al));
    d_W2[b * nov + static_cast<i64>(i) * nv + a] = IsdfTraits<T>::from_q(q_scale(hb_v, al));
  });

  isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, no, no, nv, one,
                    d_W1, no, nov, d_hb_conj, no, nov, zero, d_U1, no, oo, nbatch);
  isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', no, no, nv, one,
                    d_ha, no, nov, d_W2, nv, nov, zero, d_U2, no, oo, nbatch);
  const i64 tot = static_cast<i64>(nbatch) * oo;
  const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
  isdf_contract_u1_u2_kernel<T><<<blocks, 128, 0, dev.stream()>>>(d_U1, d_U2, d_wd, nbatch, oo, scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

// Batched diagonal k1 == k2 (q = 0, p = 0) HO E_d head-wing perturbation across ALL nk k-points!
//   - include_kbody == true (nk == 1 fallback): contracts dDW_{E,d} * (K_body + K_{head,d})
//   - include_kbody == false (nk > 1): contracts ONLY dDW_{E,d} * K_{head,d} across ALL nk in ONE batch per d!
template <class T>
void add_ho_ed_coupled_allk(Device& dev, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep,
                            int sp, double w2, double ho_pref,
                            const std::array<int, 13>& r_E, const std::array<int, 13>& off_E,
                            const std::vector<typename IsdfTraits<T>::QScalar>& h_F_head,
                            const std::vector<T>& h_Ft_body,
                            const std::vector<double>& h_s_E,
                            bool include_kbody, double* d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();

  const int R_E_tot = static_cast<int>(h_s_E.size());
  const int nk = ctx.nk;
  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv, nmu = rep.nmu;
  if (R_E_tot == 0 || no == 0 || nv == 0) return;

  const TcMode tc_mode = default_corr_tc_mode(dev);
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 oo = static_cast<i64>(no) * no;
  const i64 m_no = static_cast<i64>(nmu) * no;
  const i64 m_nv = static_cast<i64>(nmu) * nv;
  const i64 mm = static_cast<i64>(nmu) * nmu;

  int max_re = 0;
  for (int d = 0; d < 13; ++d) max_re = std::max(max_re, r_E[d]);
  if (max_re == 0) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  T* d_Ft_all = (!h_Ft_body.empty()) ? ar.alloc<T>(static_cast<i64>(nmu) * R_E_tot) : nullptr;
  if (d_Ft_all) dev.upload(d_Ft_all, h_Ft_body.data(), h_Ft_body.size() * sizeof(T));

  // Upload all 13 directions' Lh and ws ONCE!
  std::vector<QScalar> h_Lh_all(static_cast<std::size_t>(R_E_tot) * 3, q_zero<QScalar>());
  std::vector<double> h_ws_all(R_E_tot, 0.0);
  for (int d = 0; d < 13; ++d) {
    const int off = off_E[d], re = r_E[d];
    for (int r = 0; r < re; ++r) {
      const QScalar f0 = h_F_head[off + r];
      h_Lh_all[3 * (off + r) + 0] = q_scale(f0, kLebedev26[d].x);
      h_Lh_all[3 * (off + r) + 1] = q_scale(f0, kLebedev26[d].y);
      h_Lh_all[3 * (off + r) + 2] = q_scale(f0, kLebedev26[d].z);
      h_ws_all[off + r] = kLebedev26[d].w * h_s_E[off + r];
    }
  }
  QScalar* d_Lh_all = ar.alloc<QScalar>(static_cast<i64>(R_E_tot) * 3);
  double* d_ws_all = ar.alloc<double>(R_E_tot);
  dev.upload(d_Lh_all, h_Lh_all.data(), h_Lh_all.size() * sizeof(QScalar));
  dev.upload(d_ws_all, h_ws_all.data(), h_ws_all.size() * sizeof(double));

  const double* eo = rep.sp[sp].eo;
  const double* fo = rep.sp[sp].fo;
  const double* ev = rep.sp[sp].ev;
  const double* fv = rep.sp[sp].fv;
  const QScalar* hp = rep.sp[sp].head_plus;
  const QScalar* hm = rep.sp[sp].head_minus;
  const T* po = rep.psi_o_t[sp];
  const T* pv = rep.psi_v_t[sp];

  T* d_LP = ar.alloc<T>(static_cast<i64>(nk) * max_re * std::max(m_no, m_nv));
  T* d_W1 = ar.alloc<T>(static_cast<i64>(nk) * max_re * nov);
  T* d_W2 = ar.alloc<T>(static_cast<i64>(nk) * max_re * nov);
  T* d_Btmp = (!is_real) ? ar.alloc<T>(static_cast<i64>(nk) * max_re * nov) : nullptr;
  T* d_ha = ar.alloc<T>(static_cast<i64>(nk) * nov);
  T* d_hb_conj = ar.alloc<T>(static_cast<i64>(nk) * nov);
  T* d_U1 = ar.alloc<T>(static_cast<i64>(nk) * max_re * oo);
  T* d_U2 = ar.alloc<T>(static_cast<i64>(nk) * max_re * oo);

  T* d_T1 = (include_kbody && nk == 1) ? ar.alloc<T>(static_cast<i64>(max_re) * m_no) : nullptr;
  T* d_U2b = (include_kbody && nk == 1 && !is_real) ? ar.alloc<T>(static_cast<i64>(max_re) * m_no) : nullptr;
  T* d_S1 = (include_kbody && nk == 1) ? ar.alloc<T>(static_cast<i64>(max_re) * mm) : nullptr;
  T* d_S2b = (include_kbody && nk == 1 && !is_real) ? ar.alloc<T>(static_cast<i64>(max_re) * mm) : nullptr;

  for (int d = 0; d < 13; ++d) {
    const int re = r_E[d];
    if (re == 0) continue;
    const int off = off_E[d];
    const double qx = kLebedev26[d].x;
    const double qy = kLebedev26[d].y;
    const double qz = kLebedev26[d].z;
    const T* Ft_d = d_Ft_all ? (d_Ft_all + static_cast<i64>(off) * nmu) : nullptr;
    const QScalar* Lh_d = d_Lh_all + static_cast<i64>(off) * 3;
    const double* ws_d = d_ws_all + off;

    const i64 re_no = static_cast<i64>(re) * no;
    const i64 re_nv = static_cast<i64>(re) * nv;
    const i64 re_nov = static_cast<i64>(re) * nov;
    const i64 re_mno = static_cast<i64>(re) * m_no;
    const i64 re_mnv = static_cast<i64>(re) * m_nv;

    if (Ft_d != nullptr) {
      parallel_for(dev, static_cast<i64>(nk) * re_mno, [=] __device__(i64 t) {
        const i64 k = t / re_mno;
        const i64 rem = t - k * re_mno;
        const i64 r = rem / m_no;
        const i64 rem2 = rem - r * m_no;
        const i64 mu = rem2 % nmu;
        d_LP[t] = IsdfTraits<T>::mul_v(Ft_d[r * nmu + mu], po[k * m_no + rem2]);
      });
      isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', static_cast<int>(re_no), nv, nmu, one,
                        d_LP, nmu, re_mno, pv, nmu, m_nv, zero, d_W1, static_cast<int>(re_no), re_nov, nk);
      if constexpr (!is_real) {
        parallel_for(dev, static_cast<i64>(nk) * re_mnv, [=] __device__(i64 t) {
          const i64 k = t / re_mnv;
          const i64 rem = t - k * re_mnv;
          const i64 r = rem / m_nv;
          const i64 rem2 = rem - r * m_nv;
          const i64 mu = rem2 % nmu;
          d_LP[t] = IsdfTraits<T>::mul_v(Ft_d[r * nmu + mu], pv[k * m_nv + rem2]);
        });
        isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', static_cast<int>(re_nv), no, nmu, one,
                          d_LP, nmu, re_mnv, po, nmu, m_no, zero, d_Btmp, static_cast<int>(re_nv), re_nov, nk);
      }
    } else {
      dev.zero(d_W1, static_cast<std::size_t>(nk) * re_nov * sizeof(T));
      if constexpr (!is_real) dev.zero(d_Btmp, static_cast<std::size_t>(nk) * re_nov * sizeof(T));
    }

    // Add head Lh_d, scale by alpha(w2), and form W2[nk][nv x (re*no)]
    if constexpr (is_real) {
      parallel_for(dev, static_cast<i64>(nk) * re_nov, [=] __device__(i64 t) {
        const i64 k = t / re_nov;
        const i64 rem = t - k * re_nov;
        const int a = static_cast<int>(rem / re_no);
        const i64 ri = rem - static_cast<i64>(a) * re_no;
        const i64 r = ri / no;
        const int i = static_cast<int>(ri - r * no);
        const i64 ia3 = ((k * no + i) * nv + a) * 3;
        QScalar acc = IsdfTraits<T>::to_q(d_W1[t]);
        acc += q_conj_mul(Lh_d[r * 3 + 0], hp[ia3 + 0]);
        acc += q_conj_mul(Lh_d[r * 3 + 1], hp[ia3 + 1]);
        acc += q_conj_mul(Lh_d[r * 3 + 2], hp[ia3 + 2]);
        const double df = fo[k * no + i] - fv[k * nv + a];
        const double de = ev[k * nv + a] - eo[k * no + i];
        const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * (2.0 * de) / (de * de + w2)) : 0.0;
        const T v = IsdfTraits<T>::from_q(q_scale(acc, al));
        d_W1[t] = v;
        d_W2[k * re_nov + (r * no + i) * nv + a] = v;
      });
    } else {
      parallel_for(dev, static_cast<i64>(nk) * re_nov, [=] __device__(i64 t) {
        const i64 k = t / re_nov;
        const i64 rem = t - k * re_nov;
        // W1: [(re*no) x nv]
        {
          const int a = static_cast<int>(rem / re_no);
          const i64 ri = rem - static_cast<i64>(a) * re_no;
          const i64 r = ri / no;
          const int i = static_cast<int>(ri - r * no);
          const i64 ia3 = ((k * no + i) * nv + a) * 3;
          QScalar acc = IsdfTraits<T>::to_q(d_W1[t]);
          acc += q_conj_mul(Lh_d[r * 3 + 0], hp[ia3 + 0]);
          acc += q_conj_mul(Lh_d[r * 3 + 1], hp[ia3 + 1]);
          acc += q_conj_mul(Lh_d[r * 3 + 2], hp[ia3 + 2]);
          const double df1 = fo[k * no + i] - fv[k * nv + a];
          const double d1 = ev[k * nv + a] - eo[k * no + i];
          const double al1 = (df1 > 1.0e-12 && d1 > 1.0e-10) ? (df1 * (2.0 * d1) / (d1 * d1 + w2)) : 0.0;
          d_W1[t] = IsdfTraits<T>::from_q(q_scale(acc, al1));
        }
        // W2: [nv x (re*no)] from Btmp[(re*nv) x no]
        {
          const int b = static_cast<int>(rem % nv);
          const i64 rj = rem / nv;
          const i64 r = rj / no;
          const int j = static_cast<int>(rj - r * no);
          const i64 jb3 = ((k * no + j) * nv + b) * 3;
          const i64 src_idx = k * re_nov + static_cast<i64>(j) * re_nv + r * nv + b;
          QScalar acc = IsdfTraits<T>::to_q(d_Btmp[src_idx]);
          acc += q_conj_mul(Lh_d[r * 3 + 0], hm[jb3 + 0]);
          acc += q_conj_mul(Lh_d[r * 3 + 1], hm[jb3 + 1]);
          acc += q_conj_mul(Lh_d[r * 3 + 2], hm[jb3 + 2]);
          const double df2 = fo[k * no + j] - fv[k * nv + b];
          const double d2 = ev[k * nv + b] - eo[k * no + j];
          const double al2 = (df2 > 1.0e-12 && d2 > 1.0e-10) ? (df2 * (2.0 * d2) / (d2 * d2 + w2)) : 0.0;
          d_W2[t] = IsdfTraits<T>::from_q(q_scale(acc, al2));
        }
      });
    }

    // 1) dDW_{E,d} * K_{head,d} across ALL nk in 2 batched GEMMs!
    parallel_for(dev, static_cast<i64>(nk) * nov, [=] __device__(i64 idx) {
      const i64 k = idx / nov;
      const i64 rem = idx - k * nov;
      const int i = static_cast<int>(rem % no);
      const int a = static_cast<int>(rem / no);
      const i64 ia3 = ((k * no + i) * nv + a) * 3;
      const QScalar ha_v = q_scale(hp[ia3 + 0], qx) + q_scale(hp[ia3 + 1], qy) + q_scale(hp[ia3 + 2], qz);
      const QScalar hb_v = q_scale(hm[ia3 + 0], qx) + q_scale(hm[ia3 + 1], qy) + q_scale(hm[ia3 + 2], qz);
      d_ha[idx] = IsdfTraits<T>::from_q(ha_v);
      d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hb_v));
    });
    const i64 re_oo = static_cast<i64>(re) * oo;
    isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, static_cast<int>(re_no), no, nv, one,
                      d_W1, static_cast<int>(re_no), re_nov, d_hb_conj, no, nov,
                      zero, d_U1, static_cast<int>(re_no), re_oo, nk);
    isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', no, static_cast<int>(re_no), nv, one,
                      d_ha, no, nov, d_W2, nv, re_nov,
                      zero, d_U2, no, re_oo, nk);
    const i64 tot_kh = static_cast<i64>(nk) * re_oo;
    const int blocks_kh = static_cast<int>(std::min<i64>(1024, (tot_kh + 127) / 128));
    isdf_contract_u1_u2_stacked_kernel<T><<<blocks_kh, 128, 0, dev.stream()>>>(
        d_U1, d_U2, ws_d, nk, re, no, ho_pref, d_acc);
    LDFT_CUDA(gpuGetLastError());

    // 2) Optional dDW_{E,d} * K_body (nk == 1 Path 4B fallback only)
    if (include_kbody && nk == 1) {
      ArenaScope kb_sc(ar);
      T* d_T1_raw = ar.alloc<T>(static_cast<i64>(re) * m_no);
      isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, static_cast<int>(re_no), nmu, nv, one,
                        d_W1, static_cast<int>(re_no), 0, pv, nmu, 0, zero, d_T1_raw, static_cast<int>(re_no), 0, 1);
      parallel_for(dev, static_cast<i64>(re) * m_no, [=] __device__(i64 t) {
        const i64 i = t % no;
        const i64 rs = t / no;
        const i64 r = rs / nmu;
        const i64 sig = rs - r * nmu;
        d_T1[t] = d_T1_raw[sig * re_no + r * no + i];
      });
      isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, static_cast<int>(static_cast<i64>(re) * nmu), no, one,
                        po, nmu, 0, d_T1, no, 0, zero, d_S1, nmu, 0, 1);
      if constexpr (is_real) {
        const int nt = (nmu + 31) / 32;
        const i64 n_tasks = static_cast<i64>(re) * (static_cast<i64>(nt) * (nt + 1) / 2);
        const dim3 block(32, 8);
        const unsigned grid = static_cast<unsigned>(std::min<i64>(2048, n_tasks));
        isdf_contract_gamma_real_tiled_kernel<T><<<grid, block, 0, dev.stream()>>>(
            rep.Z_0, d_S1, ws_d, re, nmu, ho_pref, d_acc);
        LDFT_CUDA(gpuGetLastError());
      } else {
        isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, static_cast<int>(re_no), nv, one,
                          pv, nmu, 0, d_W2, nv, 0, zero, d_U2b, nmu, 0, 1);
        isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, nmu, nmu, no, one,
                          d_U2b, nmu, m_no, po, nmu, 0, zero, d_S2b, nmu, mm, re);
        const i64 tot = static_cast<i64>(re) * mm;
        const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
        isdf_contract_gamma_cplx_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
            rep.Z_0, d_S1, d_S2b, ws_d, re, nmu, ho_pref, d_acc);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Batched q = 0 Head (3x3, exact FP64) and Reduced Wings (r_B x 3) Builder
// -----------------------------------------------------------------------------
template <class T>
void build_q0_head_wings(Device& dev, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep,
                         const typename IsdfTraits<T>::QScalar* d_B_Z0, int r_B,
                         double w2, typename IsdfTraits<T>::QScalar* d_H,
                         typename IsdfTraits<T>::QScalar* d_W_red) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const QScalar qone = q_one<QScalar>();
  const QScalar qzero = q_zero<QScalar>();
  const T tone = IsdfTraits<T>::one();
  const T tzero = IsdfTraits<T>::zero();

  const int nk = ctx.nk;
  const int nmu = rep.nmu;
  dev.zero(d_H, 9 * sizeof(QScalar));
  if (r_B > 0) dev.zero(d_W_red, static_cast<i64>(r_B) * 3 * sizeof(QScalar));

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  QScalar* d_W_isdf = (r_B > 0) ? ar.alloc_zero<QScalar>(static_cast<i64>(nmu) * 3) : nullptr;

  const double gs_eff = is_real ? (2.0 * ctx.g_s) : ctx.g_s;

  for (int sp = 0; sp < ctx.nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    const i64 nov = static_cast<i64>(no) * nv;
    if (nov == 0) continue;
    ArenaScope sp_sc(ar);
    const i64 total_cols = static_cast<i64>(nk) * nov;
    QScalar* d_Sh = ar.alloc<QScalar>(total_cols * 3);
    const double* eo = rep.sp[sp].eo;
    const double* fo = rep.sp[sp].fo;
    const double* ev = rep.sp[sp].ev;
    const double* fv = rep.sp[sp].fv;

    const int n_sgn = is_real ? 1 : 2;
    for (int sgn = 0; sgn < n_sgn; ++sgn) {
      const QScalar* head_base = (sgn == 0) ? rep.sp[sp].head_plus : rep.sp[sp].head_minus;
      parallel_for(dev, total_cols * 3, [=] __device__(i64 t) {
        const i64 col = t / 3;
        const i64 dir = t - col * 3;
        const i64 k = col / nov;
        const i64 ia = col - k * nov;
        const int i = static_cast<int>(ia / nv);
        const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
        const double df = fo[k * no + i] - fv[k * nv + a];
        const double de = ev[k * nv + a] - eo[k * no + i];
        double sf = 0.0;
        if (df > 1.0e-12 && de > 1.0e-10) sf = sqrt(gs_eff * df * de / (de * de + w2));
        d_Sh[t] = q_scale(head_base[col * 3 + dir], sf);
      });
      gemm_batched(dev, 'N', trans_H, 3, 3, static_cast<int>(total_cols), qone,
                   d_Sh, 3, 0, d_Sh, 3, 0, qone, d_H, 3, 0, 1);
    }

    if (r_B > 0) {
      // Batched over k-chunks (3 directions stacked -> 2 GEMMs total instead of 6*nk!)
      const i64 m_no = static_cast<i64>(nmu) * no;
      const i64 m_nv = static_cast<i64>(nmu) * nv;
      const std::size_t per_k_b =
          3ULL * (static_cast<std::size_t>(nov) + static_cast<std::size_t>(std::max(m_no, m_nv))) * sizeof(T);
      const int k_blk = std::min(nk, std::max(1, static_cast<int>((32ULL << 20) / std::max<std::size_t>(1, per_k_b))));
      T* d_Hc = ar.alloc<T>(static_cast<i64>(k_blk) * 3 * nov);
      T* d_X = ar.alloc<T>(static_cast<i64>(k_blk) * 3 * std::max(m_no, m_nv));
      const QScalar* hp_sp = rep.sp[sp].head_plus;
      const QScalar* hm_sp = rep.sp[sp].head_minus;
      const T* po_sp = rep.psi_o_t[sp];
      const T* pv_sp = rep.psi_v_t[sp];

      for (int k0 = 0; k0 < nk; k0 += k_blk) {
        const int ck = std::min(k_blk, nk - k0);
        // (+) term: Hc[k_loc][(3*no) x nv], X[k_loc][nmu x (3*no)] = Psi_v * Hc^H
        parallel_for(dev, static_cast<i64>(ck) * 3 * nov, [=] __device__(i64 t) {
          const i64 kl = t / (3 * nov);
          const i64 rem = t - kl * (3 * nov);
          const int a = static_cast<int>(rem / (3 * no));
          const i64 di = rem - static_cast<i64>(a) * (3 * no);
          const int dir = static_cast<int>(di / no);
          const int i = static_cast<int>(di - static_cast<i64>(dir) * no);
          const i64 k = k0 + kl;
          const double df = fo[k * no + i] - fv[k * nv + a];
          const double de = ev[k * nv + a] - eo[k * no + i];
          const double w = (df > 1.0e-12 && de > 1.0e-10) ? (gs_eff * df * de / (de * de + w2)) : 0.0;
          d_Hc[t] = IsdfTraits<T>::from_q(q_scale(hp_sp[((k * no + i) * nv + a) * 3 + dir], w));
        });
        isdf_exact_gemm<T>(dev, 'N', trans_H, nmu, 3 * no, nv, tone,
                           pv_sp + static_cast<i64>(k0) * m_nv, nmu, m_nv,
                           d_Hc, 3 * no, 3 * nov, tzero, d_X, nmu, 3 * m_no, ck);
        parallel_for(dev, 3LL * nmu, [=] __device__(i64 idx) {
          const i64 mu = idx % nmu;
          const int dir = static_cast<int>(idx / nmu);
          QScalar s = q_zero<QScalar>();
          for (int kl = 0; kl < ck; ++kl) {
            const T* pok = po_sp + static_cast<i64>(k0 + kl) * m_no;
            const T* xk = d_X + (static_cast<i64>(kl) * 3 + dir) * m_no;
            for (int i = 0; i < no; ++i) {
              s += q_conj_mul(IsdfTraits<T>::to_q(pok[mu + static_cast<i64>(i) * nmu]),
                              IsdfTraits<T>::to_q(xk[mu + static_cast<i64>(i) * nmu]));
            }
          }
          d_W_isdf[idx] += s;
        });

        if constexpr (!is_real) {
          // (-) term: Hc[k_loc][(3*nv) x no], X[k_loc][nmu x (3*nv)] = Psi_o * Hc^H
          parallel_for(dev, static_cast<i64>(ck) * 3 * nov, [=] __device__(i64 t) {
            const i64 kl = t / (3 * nov);
            const i64 rem = t - kl * (3 * nov);
            const int i = static_cast<int>(rem / (3 * nv));
            const i64 da = rem - static_cast<i64>(i) * (3 * nv);
            const int dir = static_cast<int>(da / nv);
            const int a = static_cast<int>(da - static_cast<i64>(dir) * nv);
            const i64 k = k0 + kl;
            const double df = fo[k * no + i] - fv[k * nv + a];
            const double de = ev[k * nv + a] - eo[k * no + i];
            const double w = (df > 1.0e-12 && de > 1.0e-10) ? (gs_eff * df * de / (de * de + w2)) : 0.0;
            d_Hc[t] = IsdfTraits<T>::from_q(q_scale(hm_sp[((k * no + i) * nv + a) * 3 + dir], w));
          });
          isdf_exact_gemm<T>(dev, 'N', 'C', nmu, 3 * nv, no, tone,
                             po_sp + static_cast<i64>(k0) * m_no, nmu, m_no,
                             d_Hc, 3 * nv, 3 * nov, tzero, d_X, nmu, 3 * m_nv, ck);
          parallel_for(dev, 3LL * nmu, [=] __device__(i64 idx) {
            const i64 mu = idx % nmu;
            const int dir = static_cast<int>(idx / nmu);
            QScalar s = q_zero<QScalar>();
            for (int kl = 0; kl < ck; ++kl) {
              const T* pvk = pv_sp + static_cast<i64>(k0 + kl) * m_nv;
              const T* xk = d_X + (static_cast<i64>(kl) * 3 + dir) * m_nv;
              for (int a = 0; a < nv; ++a) {
                s += q_conj_mul(IsdfTraits<T>::to_q(pvk[mu + static_cast<i64>(a) * nmu]),
                                IsdfTraits<T>::to_q(xk[mu + static_cast<i64>(a) * nmu]));
              }
            }
            d_W_isdf[idx] += s;
          });
        }
      }
    }
  }

  if (r_B > 0) {
    gemm_batched(dev, 'N', 'N', r_B, 3, nmu, qone, d_B_Z0, r_B, 0, d_W_isdf, nmu, 0, qzero, d_W_red, r_B, 0, 1);
  }
}

// -----------------------------------------------------------------------------
// Path 4A Helper (nk == 1): Direct ISDF-MO Tiled Contraction (O(no^2 nv^2 r))
// Computes M_B = B_Z * P ONCE per spin, shares G_tile = B_Z_mo^H * A_Z_mo across
// exact analytic EX2 (zero Laplace error!) and frequency-chunked HO!
// -----------------------------------------------------------------------------
template <class T>
struct GammaIwPrep {
  using QScalar = typename IsdfTraits<T>::QScalar;
  int iw = 0;
  double w2 = 0.0;
  double ho_pref = 0.0;
  int rb = 0;
  std::vector<T> h_L_body_red;   // [r_B x rb] col-major
  int R_E_tot = 0;
  std::array<int, 13> r_E{};
  std::array<int, 13> off_E{};
  std::vector<QScalar> h_F_head;
  std::vector<T> h_F_red;        // [r_B x R_E_tot] col-major
  std::vector<double> h_s_E;
};

template <class T>
void eval_gamma_mo_fast(Device& dev, TcMode tc_mode, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep,
                        const T* d_B_Z_t, int r_B, int first_z, int r_Z,
                        bool do_hw_q, double q_weight, int iw_rank,
                        const std::vector<GammaIwPrep<T>>& iw_preps,
                        double* d_acc, double& t_ex2_acc, double& t_ho_acc, bool prof) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();
  const int nmu = rep.nmu;

  Arena& ar = dev.arena();
  for (int sp = 0; sp < ctx.nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    const i64 nov = static_cast<i64>(no) * nv;
    if (nov == 0) continue;
    ArenaScope sp_sc(ar);

    // 1) Build M_B = B_Z_t * P [r_B x nov] (and M_B_conj = B_Z_t * conj(P) if !is_real) ONCE!
    T* d_MB = (r_B > 0) ? ar.alloc<T>(static_cast<i64>(r_B) * nov) : nullptr;
    T* d_MB_conj = (r_B > 0) ? (is_real ? d_MB : ar.alloc<T>(static_cast<i64>(r_B) * nov)) : nullptr;
    if (r_B > 0) {
      ArenaScope mb_sc(ar);
      const std::size_t av = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
      const std::size_t p_cap = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(16ULL << 20, av / 4));
      const int p_occ = std::min(no, std::max(1, static_cast<int>(p_cap / std::max<std::size_t>(
          1, static_cast<std::size_t>(nmu) * static_cast<std::size_t>(nv) * sizeof(T)))));
      T* d_P = ar.alloc<T>(static_cast<i64>(nmu) * static_cast<i64>(p_occ) * nv);
      const T* po = rep.psi_o_t[sp];
      const T* pv = rep.psi_v_t[sp];
      for (int i0 = 0; i0 < no; i0 += p_occ) {
        const int bi = std::min(p_occ, no - i0);
        const i64 cols = static_cast<i64>(bi) * nv;
        parallel_for(dev, static_cast<i64>(nmu) * cols, [=] __device__(i64 t) {
          const i64 mu = t % nmu;
          const i64 col = t / nmu;
          const int i = i0 + static_cast<int>(col / nv);
          const int a = static_cast<int>(col - static_cast<i64>(i - i0) * nv);
          d_P[t] = IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(po[mu + static_cast<i64>(i) * nmu]),
                                        pv[mu + static_cast<i64>(a) * nmu]);
        });
        isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', r_B, static_cast<int>(cols), nmu, one,
                          d_B_Z_t, r_B, 0, d_P, nmu, 0, zero,
                          d_MB + static_cast<i64>(i0) * nv * r_B, r_B, 0, 1);
        if constexpr (!is_real) {
          parallel_for(dev, static_cast<i64>(nmu) * cols, [=] __device__(i64 t) {
            d_P[t] = IsdfTraits<T>::conj_v(d_P[t]);
          });
          isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', r_B, static_cast<int>(cols), nmu, one,
                            d_B_Z_t, r_B, 0, d_P, nmu, 0, zero,
                            d_MB_conj + static_cast<i64>(i0) * nv * r_B, r_B, 0, 1);
        }
      }
    }

    const double* eo = rep.sp[sp].eo;
    const double* fo = rep.sp[sp].fo;
    const double* ev = rep.sp[sp].ev;
    const double* fv = rep.sp[sp].fv;
    const QScalar* hp = rep.sp[sp].head_plus;
    const QScalar* hm = rep.sp[sp].head_minus;

    // Choose (i0, j0) tile size b_occ so 2 * (b_occ * nv)^2 * sizeof(T) <= min(128 MiB, avail/4)
    const std::size_t av_t = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
    const std::size_t tile_cap = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(8ULL << 20, av_t / 4));
    const double max_side = std::sqrt(static_cast<double>(tile_cap) / (2.0 * static_cast<double>(sizeof(T))));
    const int b_occ = std::min(no, std::max(1, static_cast<int>(max_side / static_cast<double>(nv))));
    const i64 max_tile_elems = static_cast<i64>(b_occ) * nv * static_cast<i64>(b_occ) * nv;
    T* d_G_tile = (r_Z > 0) ? ar.alloc<T>(max_tile_elems) : nullptr;
    T* d_DW_tile = (r_Z > 0) ? ar.alloc<T>(max_tile_elems) : nullptr;

    // Chunk my_iws so all A_kbody / B_kbody buffers in a chunk fit comfortably in <= min(384 MiB, avail/3)
    const std::size_t av_w = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
    const std::size_t chunk_cap = std::min<std::size_t>(384ULL << 20, std::max<std::size_t>(32ULL << 20, av_w / 3));

    const int n_iw = static_cast<int>(iw_preps.size());
    bool ex2_done = (iw_rank != 0);
    int w_pos = 0;

    // Run at least one chunk if EX2 is pending on iw_rank == 0 even when n_iw == 0
    while (w_pos < n_iw || !ex2_done) {
      ArenaScope ch_sc(ar);
      int w_end = w_pos;
      std::size_t ch_bytes = 0;
      while (w_end < n_iw) {
        const auto& pr = iw_preps[w_end];
        const int rk_tot = pr.rb + (do_hw_q ? pr.R_E_tot : 0);
        const bool need_b = (!is_real) || (do_hw_q && pr.R_E_tot > 0);
        const std::size_t need_iw = (need_b ? 2ULL : 1ULL) * static_cast<std::size_t>(rk_tot) *
                                    static_cast<std::size_t>(nov) * sizeof(T);
        if (w_end > w_pos && ch_bytes + need_iw > chunk_cap) break;
        ch_bytes += need_iw;
        ++w_end;
      }

      const int nw_ch = w_end - w_pos;
      std::vector<T*> d_Ak_list(nw_ch, nullptr);
      std::vector<T*> d_Bk_list(nw_ch, nullptr);
      std::vector<int> rk_list(nw_ch, 0);

      const double t_ho0 = isdf_now_s(dev, prof);
      // Prepare A_kbody / B_kbody for each iw in chunk AND evaluate O(R * no^2 * nv) rank-1 head terms!
      for (int c_i = 0; c_i < nw_ch; ++c_i) {
        const auto& pr = iw_preps[w_pos + c_i];
        const int rb = pr.rb;
        const int re_tot = do_hw_q ? pr.R_E_tot : 0;
        const int rk_tot = rb + re_tot;
        rk_list[c_i] = rk_tot;
        if (rk_tot == 0) continue;

        const bool need_b = (!is_real) || (re_tot > 0);
        T* d_Ak = ar.alloc<T>(static_cast<i64>(rk_tot) * nov);
        T* d_Bk = need_b ? ar.alloc<T>(static_cast<i64>(rk_tot) * nov) : d_Ak;
        d_Ak_list[c_i] = d_Ak;
        d_Bk_list[c_i] = d_Bk;

        // Body part: A_body = L_body_red^H * M_B [rb x nov] (stored in rows [0..rb) of Ak with ld = rk_tot!)
        if (rb > 0 && r_B > 0) {
          ArenaScope lb_sc(ar);
          T* d_Lb = ar.alloc<T>(static_cast<i64>(r_B) * rb);
          dev.upload(d_Lb, pr.h_L_body_red.data(), pr.h_L_body_red.size() * sizeof(T));
          isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', rb, static_cast<int>(nov), r_B, one,
                            d_Lb, r_B, 0, d_MB, r_B, 0, zero, d_Ak, rk_tot, 0, 1);
          if constexpr (!is_real) {
            isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', rb, static_cast<int>(nov), r_B, one,
                              d_Lb, r_B, 0, d_MB_conj, r_B, 0, zero, d_Bk, rk_tot, 0, 1);
          } else if (need_b) {
            parallel_for(dev, static_cast<i64>(rb) * nov, [=] __device__(i64 t) {
              const i64 r = t % rb;
              const i64 col = t / rb;
              d_Bk[col * rk_tot + r] = d_Ak[col * rk_tot + r];
            });
          }
        }

        // E_d head-wing part: rows [rb .. rb + re_tot)
        if (re_tot > 0) {
          ArenaScope ed_sc(ar);
          T* d_A_ed = ar.alloc<T>(static_cast<i64>(re_tot) * nov);
          T* d_B_ed = is_real ? d_A_ed : ar.alloc<T>(static_cast<i64>(re_tot) * nov);
          if (r_B > 0) {
            T* d_Fr = ar.alloc<T>(static_cast<i64>(r_B) * re_tot);
            dev.upload(d_Fr, pr.h_F_red.data(), pr.h_F_red.size() * sizeof(T));
            isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', re_tot, static_cast<int>(nov), r_B, one,
                              d_Fr, r_B, 0, d_MB, r_B, 0, zero, d_A_ed, re_tot, 0, 1);
            if constexpr (!is_real) {
              isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', re_tot, static_cast<int>(nov), r_B, one,
                                d_Fr, r_B, 0, d_MB_conj, r_B, 0, zero, d_B_ed, re_tot, 0, 1);
            }
          } else {
            dev.zero(d_A_ed, static_cast<std::size_t>(re_tot) * nov * sizeof(T));
            if constexpr (!is_real) dev.zero(d_B_ed, static_cast<std::size_t>(re_tot) * nov * sizeof(T));
          }

          // Upload per-mode (qx, qy, qz, sqrt(wd), s_E) and F_head
          std::vector<double> h_meta(static_cast<std::size_t>(re_tot) * 5, 0.0);
          std::vector<double> h_ws(re_tot, 0.0);
          for (int d = 0; d < 13; ++d) {
            const int off = pr.off_E[d], re = pr.r_E[d];
            const double swd = std::sqrt(kLebedev26[d].w);
            for (int j = 0; j < re; ++j) {
              const int col = off + j;
              h_meta[5 * col + 0] = kLebedev26[d].x;
              h_meta[5 * col + 1] = kLebedev26[d].y;
              h_meta[5 * col + 2] = kLebedev26[d].z;
              h_meta[5 * col + 3] = swd;
              h_meta[5 * col + 4] = pr.h_s_E[col];
              h_ws[col] = kLebedev26[d].w * pr.h_s_E[col];
            }
          }
          double* d_meta = ar.alloc<double>(static_cast<i64>(re_tot) * 5);
          double* d_ws = ar.alloc<double>(re_tot);
          QScalar* d_fh = ar.alloc<QScalar>(re_tot);
          dev.upload(d_meta, h_meta.data(), h_meta.size() * sizeof(double));
          dev.upload(d_ws, h_ws.data(), h_ws.size() * sizeof(double));
          dev.upload(d_fh, pr.h_F_head.data(), pr.h_F_head.size() * sizeof(QScalar));

          // Add conj(F_head) * (q_d . hp/hm) to A_ed/B_ed AND copy scaled rows into d_Ak/d_Bk!
          if constexpr (!is_real) {
            parallel_for(dev, static_cast<i64>(re_tot) * nov, [=] __device__(i64 t) {
              const i64 r = t % re_tot;
              const i64 col = t / re_tot;  // i * nv + a
              const double qx = d_meta[5 * r + 0];
              const double qy = d_meta[5 * r + 1];
              const double qz = d_meta[5 * r + 2];
              const double swd = d_meta[5 * r + 3];
              const double se = d_meta[5 * r + 4];
              const QScalar fh_c = q_conj(d_fh[r]);
              const i64 ia3 = col * 3;
              const QScalar hpa = q_scale(hp[ia3 + 0], qx) + q_scale(hp[ia3 + 1], qy) + q_scale(hp[ia3 + 2], qz);
              const QScalar hma = q_scale(hm[ia3 + 0], qx) + q_scale(hm[ia3 + 1], qy) + q_scale(hm[ia3 + 2], qz);
              const QScalar av = IsdfTraits<T>::to_q(d_A_ed[t]) + q_mul(fh_c, hpa);
              const QScalar bv = IsdfTraits<T>::to_q(d_B_ed[t]) + q_mul(fh_c, hma);
              d_A_ed[t] = IsdfTraits<T>::from_q(av);
              d_B_ed[t] = IsdfTraits<T>::from_q(bv);
              d_Ak[col * rk_tot + (rb + r)] = IsdfTraits<T>::from_q(q_scale(av, swd));
              d_Bk[col * rk_tot + (rb + r)] = IsdfTraits<T>::from_q(q_scale(bv, swd * se));
            });
          } else {
            parallel_for(dev, static_cast<i64>(re_tot) * nov, [=] __device__(i64 t) {
              const i64 r = t % re_tot;
              const i64 col = t / re_tot;  // i * nv + a
              const double qx = d_meta[5 * r + 0];
              const double qy = d_meta[5 * r + 1];
              const double qz = d_meta[5 * r + 2];
              const double swd = d_meta[5 * r + 3];
              const double se = d_meta[5 * r + 4];
              const QScalar fh_c = q_conj(d_fh[r]);
              const i64 ia3 = col * 3;
              const QScalar hpa = q_scale(hp[ia3 + 0], qx) + q_scale(hp[ia3 + 1], qy) + q_scale(hp[ia3 + 2], qz);
              const QScalar av = IsdfTraits<T>::to_q(d_A_ed[t]) + q_mul(fh_c, hpa);
              d_A_ed[t] = IsdfTraits<T>::from_q(av);
              d_Ak[col * rk_tot + (rb + r)] = IsdfTraits<T>::from_q(q_scale(av, swd));
              d_Bk[col * rk_tot + (rb + r)] = IsdfTraits<T>::from_q(q_scale(av, swd * se));
            });
          }

          // Rank-1 head contraction: sum_d wd * dDW_{E,d} * K_{head,d} in O(R_E * no^2 * nv) (< 0.2 ms!)
          T* d_W1 = ar.alloc<T>(static_cast<i64>(re_tot) * nov);
          T* d_W2 = ar.alloc<T>(static_cast<i64>(re_tot) * nov);
          T* d_ha = ar.alloc<T>(nov);
          T* d_hb_conj = ar.alloc<T>(nov);
          const double w2_iw = pr.w2;
          parallel_for(dev, static_cast<i64>(re_tot) * nov, [=] __device__(i64 t) {
            const i64 r = t % re_tot;
            const i64 col = t / re_tot;
            const int i = static_cast<int>(col / nv);
            const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
            const double df = fo[i] - fv[a];
            const double de = ev[a] - eo[i];
            const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * (2.0 * de) / (de * de + w2_iw)) : 0.0;
            d_W1[r * nov + static_cast<i64>(a) * no + i] = IsdfTraits<T>::scale_real(d_A_ed[t], al);
            d_W2[r * nov + static_cast<i64>(i) * nv + a] = IsdfTraits<T>::scale_real(d_B_ed[t], al);
          });
          for (int d = 0; d < 13; ++d) {
            const int re = pr.r_E[d];
            if (re == 0) continue;
            const int off = pr.off_E[d];
            const double qx = kLebedev26[d].x, qy = kLebedev26[d].y, qz = kLebedev26[d].z;
            parallel_for(dev, nov, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % no);
              const int a = static_cast<int>(idx / no);
              const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3;
              const QScalar ha_v = q_scale(hp[ia3 + 0], qx) + q_scale(hp[ia3 + 1], qy) + q_scale(hp[ia3 + 2], qz);
              const QScalar hb_v = q_scale(hm[ia3 + 0], qx) + q_scale(hm[ia3 + 1], qy) + q_scale(hm[ia3 + 2], qz);
              d_ha[idx] = IsdfTraits<T>::from_q(ha_v);
              d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hb_v));
            });
            contract_modes_times_khead<T>(dev, tc_mode, re, no, nv,
                                          d_W1 + static_cast<i64>(off) * nov,
                                          d_W2 + static_cast<i64>(off) * nov,
                                          d_ha, d_hb_conj, d_ws + off, pr.ho_pref, d_acc + 1);
          }
        }

        // Rank-1 isotropic head contraction: DW_body * (1/3) K_head_iso in O(rb * no^2 * nv) (< 0.5 ms!)
        if (do_hw_q && rb > 0 && hp != nullptr) {
          ArenaScope iso_sc(ar);
          T* d_W1 = ar.alloc<T>(static_cast<i64>(rb) * nov);
          T* d_W2 = ar.alloc<T>(static_cast<i64>(rb) * nov);
          T* d_ha = ar.alloc<T>(nov);
          T* d_hb_conj = ar.alloc<T>(nov);
          double* d_ones = ar.alloc<double>(rb);
          parallel_for(dev, rb, [=] __device__(i64 i) { d_ones[i] = 1.0; });
          const double w2_iw = pr.w2;
          parallel_for(dev, static_cast<i64>(rb) * nov, [=] __device__(i64 t) {
            const i64 r = t % rb;
            const i64 col = t / rb;
            const int i = static_cast<int>(col / nv);
            const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
            const double df = fo[i] - fv[a];
            const double de = ev[a] - eo[i];
            const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * (2.0 * de) / (de * de + w2_iw)) : 0.0;
            d_W1[r * nov + static_cast<i64>(a) * no + i] = IsdfTraits<T>::scale_real(d_Ak[col * rk_tot + r], al);
            d_W2[r * nov + static_cast<i64>(i) * nv + a] = IsdfTraits<T>::scale_real(d_Bk[col * rk_tot + r], al);
          });
          for (int c = 0; c < 3; ++c) {
            parallel_for(dev, nov, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % no);
              const int a = static_cast<int>(idx / no);
              const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3 + c;
              d_ha[idx] = IsdfTraits<T>::from_q(hp[ia3]);
              d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hm[ia3]));
            });
            contract_modes_times_khead<T>(dev, tc_mode, rb, no, nv, d_W1, d_W2, d_ha, d_hb_conj,
                                          d_ones, pr.ho_pref * (1.0 / 3.0), d_acc + 1);
          }
        }
        // Scale d_Ak and d_Bk in-place by sqrt(|ho_pref|) * al(i, a; w2) so ALL chunked frequencies collapse into ONE DW_sum!
        if (rk_tot > 0) {
          const double s_w = (pr.ho_pref < 0.0) ? std::sqrt(-pr.ho_pref) : 0.0;
          const double w2_iw = pr.w2;
          const bool distinct_b = (d_Bk != d_Ak);
          parallel_for(dev, static_cast<i64>(rk_tot) * nov, [=] __device__(i64 t) {
            const i64 col = t / rk_tot;
            const int i = static_cast<int>(col / nv);
            const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
            const double df = fo[i] - fv[a];
            const double de = ev[a] - eo[i];
            const double fac = (df > 1.0e-12 && de > 1.0e-10) ? (s_w * df * (2.0 * de) / (de * de + w2_iw)) : 0.0;
            d_Ak[t] = IsdfTraits<T>::scale_real(d_Ak[t], fac);
            if (distinct_b) d_Bk[t] = IsdfTraits<T>::scale_real(d_Bk[t], fac);
          });
        }
      }
      if (prof) t_ho_acc += (isdf_now_s(dev, prof) - t_ho0);

      // 2) Tiled (i0, j0) contraction: compute G_tile ONCE per tile for BOTH EX2 and frequency-collapsed DW_sum!
      const int n_ab = (nv + 15) / 16;
      const i64 n_ab2 = static_cast<i64>(n_ab) * n_ab;
      const dim3 block16(16, 16);

      for (int i0 = 0; i0 < no; i0 += b_occ) {
        const int bi = std::min(b_occ, no - i0);
        const int j_start = is_real ? i0 : 0;
        for (int j0 = j_start; j0 < no; j0 += b_occ) {
          const int bj = std::min(b_occ, no - j0);
          const double sym_fac = (is_real && j0 > i0) ? 2.0 : 1.0;
          const int m_jb = bj * nv;
          const int n_ia = bi * nv;
          const unsigned grid_t = static_cast<unsigned>(std::min<i64>(2048, static_cast<i64>(bi) * bj * n_ab2));

          // G_tile = B_Z_mo(j0)^H * A_Z_mo(i0)  (rows first_z .. first_z + r_Z of M_B!)
          const double t_g0 = isdf_now_s(dev, prof);
          if (r_Z > 0) {
            isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', m_jb, n_ia, r_Z, one,
                              d_MB_conj + static_cast<i64>(j0) * nv * r_B + first_z, r_B, 0,
                              d_MB + static_cast<i64>(i0) * nv * r_B + first_z, r_B, 0,
                              zero, d_G_tile, m_jb, 0, 1);
          }

          if (!ex2_done) {
            isdf_mo_ex2_tile_kernel<T><<<grid_t, block16, 0, dev.stream()>>>(
                d_G_tile, hp, hm, rep.d_qvec, do_hw_q,
                eo, fo, ev, fv, i0, bi, j0, bj, nv,
                0.5 * ctx.g_s * q_weight * sym_fac, d_acc + 0);
            LDFT_CUDA(gpuGetLastError());
            if (prof) t_ex2_acc += (isdf_now_s(dev, prof) - t_g0);
          } else if (prof) {
            t_ho_acc += (isdf_now_s(dev, prof) - t_g0);
          }

          const double t_hc0 = isdf_now_s(dev, prof);
          if (r_Z > 0) {
            bool any_dw = false;
            for (int c_i = 0; c_i < nw_ch; ++c_i) {
              const int rk_tot = rk_list[c_i];
              if (rk_tot == 0) continue;
              isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', m_jb, n_ia, rk_tot, one,
                                d_Bk_list[c_i] + static_cast<i64>(j0) * nv * rk_tot, rk_tot, 0,
                                d_Ak_list[c_i] + static_cast<i64>(i0) * nv * rk_tot, rk_tot, 0,
                                any_dw ? one : zero, d_DW_tile, m_jb, 0, 1);
              any_dw = true;
            }
            if (any_dw) {
              isdf_mo_ho_sum_tile_kernel<T><<<grid_t, block16, 0, dev.stream()>>>(
                  d_DW_tile, d_G_tile, bi, bj, nv, -sym_fac, d_acc + 1);
              LDFT_CUDA(gpuGetLastError());
            }
          }
          if (prof) t_ho_acc += (isdf_now_s(dev, prof) - t_hc0);
        }
      }

      ex2_done = true;
      w_pos = w_end;
    }
  }
}

// -----------------------------------------------------------------------------
// Path 4A-Bloch: Direct ISDF-MO Tiled Contraction for Periodic nk > 1!
// Reuses precomputed M_B_all[p][k_a] across ALL q-orbits, computes K_bar ONCE per
// (k1_chunk, k2_chunk) for exact analytic EX2 + all chunked HO frequencies, and uses
// giant batch=1 GEMMs for D_Z and D_ho (10x-100x faster than k-FFT for small/mid nov!).
// -----------------------------------------------------------------------------
template <class T>
struct BlochIwPrep {
  int iw = 0;
  double w2 = 0.0;
  double ho_pref = 0.0;
  int rk_main = 0;                                                  // rb (!do_hw_q) or rm (do_hw_q folded dM_bar)
  std::vector<T> h_L_main_red;                                      // [r_B * rk_main] col-major
  std::vector<typename IsdfTraits<T>::QScalar> h_L_main_head;       // [rk_main * 3] (do_hw_q only)
  int rb_body = 0;                                                  // do_hw_q diagonal k1==k2 body head
  std::vector<T> h_L_body_red;                                      // [r_B * rb_body]
  int R_E_tot = 0;                                                  // do_hw_q diagonal k1==k2 13-dir E_d head
  std::array<int, 13> r_E{};
  std::array<int, 13> off_E{};
  std::vector<typename IsdfTraits<T>::QScalar> h_F_head;
  std::vector<T> h_F_red;                                           // [r_B * R_E_tot]
  std::vector<double> h_s_E;
};

template <class T>
void eval_bloch_mo_fast(Device& dev, TcMode tc_mode, const IsdfContext& ctx,
                        const DevIsdfReplicas<T>& rep, int q_idx,
                        const std::vector<int>& kplus, const std::vector<int>& kminus,
                        const T* d_B_Z_t, int r_B,
                        bool do_hw_q, double q_weight, int iw_rank,
                        const std::vector<BlochIwPrep<T>>& iw_preps,
                        double* d_acc, double& t_ex2_acc, double& t_ho_acc, bool prof) {
  if constexpr (!IsdfTraits<T>::is_real) {
    using QScalar = typename IsdfTraits<T>::QScalar;
    const T one = IsdfTraits<T>::one();
    const T zero = IsdfTraits<T>::zero();
    const int nk = ctx.nk;
    const int nmu = rep.nmu;
    const int r_Z_max = rep.r_Z_max;
    const int n_iw = static_cast<int>(iw_preps.size());
    const double ex2_scale = 0.5 * ctx.g_s * q_weight;
    const int q_neg = ctx.neg_q[q_idx];

    Arena& ar = dev.arena();
    ArenaScope sc(ar);

    int* d_kplus = ar.alloc<int>(nk);
    int* d_kminus = ar.alloc<int>(nk);
    dev.upload(d_kplus, kplus.data(), static_cast<std::size_t>(nk) * sizeof(int));
    dev.upload(d_kminus, kminus.data(), static_cast<std::size_t>(nk) * sizeof(int));

    T* d_BZ_conj = nullptr;
    if (r_B > 0) {
      d_BZ_conj = ar.alloc<T>(static_cast<i64>(r_B) * nmu);
      parallel_for(dev, static_cast<i64>(r_B) * nmu, [=] __device__(i64 t) {
        d_BZ_conj[t] = IsdfTraits<T>::conj_v(d_B_Z_t[t]);
      });
    }

    for (int sp = 0; sp < ctx.nspin; ++sp) {
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      if (no == 0 || nv == 0) continue;
      const i64 nov = static_cast<i64>(no) * nv;
      const i64 nov2 = nov * nov;
      const i64 oo = static_cast<i64>(no) * no;
      const i64 m_no = static_cast<i64>(nmu) * no;
      const i64 m_nv = static_cast<i64>(nmu) * nv;
      const i64 rz_nov = static_cast<i64>(r_Z_max) * nov;
      const int tile_dim = (nv <= 8) ? 8 : 16;
      const int n_ab = (nv + tile_dim - 1) / tile_dim;
      const i64 n_per_pair = static_cast<i64>(no) * no * n_ab * n_ab;

      ArenaScope sp_sc(ar);
      const double* eo = rep.sp[sp].eo;
      const double* fo = rep.sp[sp].fo;
      const double* ev = rep.sp[sp].ev;
      const double* fv = rep.sp[sp].fv;
      const QScalar* hp = rep.sp[sp].head_plus;
      const QScalar* hm = rep.sp[sp].head_minus;
      const T* po_all = rep.psi_o_t[sp];
      const T* pv_all = rep.psi_v_t[sp];

      // Build M_B_full_plus[nk][r_B x nov] and M_B_full_minus[nk][r_B x nov] ONCE for this (q, sp)!
      T* d_MB_plus = (r_B > 0) ? ar.alloc<T>(static_cast<i64>(nk) * r_B * nov) : nullptr;
      T* d_MB_minus = (r_B > 0) ? ar.alloc<T>(static_cast<i64>(nk) * r_B * nov) : nullptr;
      if (r_B > 0) {
        ArenaScope mb_sc(ar);
        const std::size_t one_k_bytes = static_cast<std::size_t>(nmu) * static_cast<std::size_t>(nov) * sizeof(T);
        const int bk = std::min(nk, std::max(1, static_cast<int>((64ULL << 20) / std::max<std::size_t>(1, one_k_bytes))));
        T* d_P = ar.alloc<T>(static_cast<i64>(bk) * nmu * nov);
        const i64 rb_nov = static_cast<i64>(r_B) * nov;
        for (int k0 = 0; k0 < nk; k0 += bk) {
          const int ck = std::min(bk, nk - k0);
          parallel_for(dev, static_cast<i64>(ck) * nmu * nov, [=] __device__(i64 t) {
            const i64 col = t / nmu;
            const i64 mu = t - col * nmu;
            const i64 k_loc = col / nov;
            const i64 ia = col - k_loc * nov;
            const i64 i = ia / nv;
            const i64 a = ia - i * nv;
            const i64 k = k0 + k_loc;
            const i64 kp = d_kplus[k];
            d_P[t] = IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(po_all[k * m_no + i * nmu + mu]),
                                          pv_all[kp * m_nv + a * nmu + mu]);
          });
          isdf_exact_gemm<T>(dev, 'N', 'N', r_B, static_cast<int>(static_cast<i64>(ck) * nov), nmu, one,
                             d_B_Z_t, r_B, 0, d_P, nmu, 0, zero,
                             d_MB_plus + static_cast<i64>(k0) * rb_nov, r_B, 0, 1);

          parallel_for(dev, static_cast<i64>(ck) * nmu * nov, [=] __device__(i64 t) {
            const i64 col = t / nmu;
            const i64 mu = t - col * nmu;
            const i64 k_loc = col / nov;
            const i64 jb = col - k_loc * nov;
            const i64 j = jb / nv;
            const i64 b = jb - j * nv;
            const i64 k = k0 + k_loc;
            const i64 km = d_kminus[k];
            d_P[t] = IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(po_all[k * m_no + j * nmu + mu]),
                                          pv_all[km * m_nv + b * nmu + mu]);
          });
          isdf_exact_gemm<T>(dev, 'N', 'N', r_B, static_cast<int>(static_cast<i64>(ck) * nov), nmu, one,
                             d_BZ_conj, r_B, 0, d_P, nmu, 0, zero,
                             d_MB_minus + static_cast<i64>(k0) * rb_nov, r_B, 0, 1);
        }
      }

      // Process HO frequencies in chunks fitting comfortably inside 128 MiB of Ak/Bk buffers!
      int w_pos = 0;
      bool ex2_done = (iw_rank != 0);
      while (w_pos < n_iw || !ex2_done) {
        ArenaScope chunk_sc(ar);
        const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
        const std::size_t ab_budget = std::min<std::size_t>(128ULL << 20, avail / 3);

        int w_end = w_pos;
        std::size_t ab_used = 0;
        while (w_end < n_iw) {
          const int rk = iw_preps[w_end].rk_main;
          const std::size_t need = 2ULL * static_cast<std::size_t>(nk) * static_cast<std::size_t>(rk) *
                                   static_cast<std::size_t>(nov) * sizeof(T);
          if (w_end > w_pos && ab_used + need > ab_budget) break;
          ab_used += need;
          ++w_end;
        }
        const int n_chunk = w_end - w_pos;

        // Concatenate ALL n_chunk frequencies into ONE contiguous [R_sum x (nk * nov)] pair (d_Ak_all, d_Bk_all),
        // pre-scaled by sqrt(|ho_pref|) * alpha(k, i, a; w2), so ALL frequencies contract in ONE giant GEMM + ONE kernel!
        int R_sum = 0;
        std::vector<int> r_off_list(n_chunk, 0);
        for (int c_i = 0; c_i < n_chunk; ++c_i) {
          r_off_list[c_i] = R_sum;
          R_sum += iw_preps[w_pos + c_i].rk_main;
        }
        T* d_Ak_all = (R_sum > 0) ? ar.alloc<T>(static_cast<i64>(nk) * R_sum * nov) : nullptr;
        T* d_Bk_all = (R_sum > 0) ? ar.alloc<T>(static_cast<i64>(nk) * R_sum * nov) : nullptr;

        const double t_prep0 = isdf_now_s(dev, prof);
        for (int c_i = 0; c_i < n_chunk; ++c_i) {
          const auto& pr = iw_preps[w_pos + c_i];
          const int rk = pr.rk_main;
          const int r_off = r_off_list[c_i];
          if (rk > 0) {
            T* d_Ak_sub = d_Ak_all + r_off;
            T* d_Bk_sub = d_Bk_all + r_off;
            if (r_B > 0 && !pr.h_L_main_red.empty()) {
              ArenaScope lm_sc(ar);
              T* d_Lm = ar.alloc<T>(static_cast<i64>(r_B) * rk);
              dev.upload(d_Lm, pr.h_L_main_red.data(), pr.h_L_main_red.size() * sizeof(T));
              isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', rk, static_cast<int>(static_cast<i64>(nk) * nov), r_B, one,
                                d_Lm, r_B, 0, d_MB_plus, r_B, 0, zero, d_Ak_sub, R_sum, 0, 1);
              isdf_body_gemm<T>(dev, tc_mode, 'T', 'N', rk, static_cast<int>(static_cast<i64>(nk) * nov), r_B, one,
                                d_Lm, r_B, 0, d_MB_minus, r_B, 0, zero, d_Bk_sub, R_sum, 0, 1);
            } else {
              parallel_for(dev, static_cast<i64>(nk) * rk * nov, [=] __device__(i64 t) {
                const i64 r = t % rk;
                const i64 col = t / rk;
                d_Ak_all[col * R_sum + (r_off + r)] = IsdfTraits<T>::zero();
                d_Bk_all[col * R_sum + (r_off + r)] = IsdfTraits<T>::zero();
              });
            }
            // Add optional q=0 head contribution AND scale by sqrt(|ho_pref|) * al1/al2 in ONE fused pass!
            const double s_w = (pr.ho_pref < 0.0) ? std::sqrt(-pr.ho_pref) : 0.0;
            const double w2_iw = pr.w2;
            const bool has_lh = (do_hw_q && !pr.h_L_main_head.empty() && hp != nullptr && hm != nullptr);
            ArenaScope lh_sc(ar);
            QScalar* d_Lh = has_lh ? ar.alloc<QScalar>(static_cast<i64>(rk) * 3) : nullptr;
            if (has_lh) dev.upload(d_Lh, pr.h_L_main_head.data(), pr.h_L_main_head.size() * sizeof(QScalar));
            parallel_for(dev, static_cast<i64>(nk) * rk * nov, [=] __device__(i64 t) {
              const i64 r = t % rk;
              const i64 col = t / rk;  // k * nov + ia
              const i64 k = col / nov;
              const i64 ia = col - k * nov;
              const int i = static_cast<int>(ia / nv);
              const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
              const int kp = d_kplus[k];
              const int km = d_kminus[k];
              const double df1 = fo[k * no + i] - fv[static_cast<i64>(kp) * nv + a];
              const double d1 = ev[static_cast<i64>(kp) * nv + a] - eo[k * no + i];
              const double al1 = (df1 > 1.0e-12 && d1 > 1.0e-10) ? (s_w * df1 * (2.0 * d1) / (d1 * d1 + w2_iw)) : 0.0;
              const double df2 = fo[k * no + i] - fv[static_cast<i64>(km) * nv + a];
              const double d2 = ev[static_cast<i64>(km) * nv + a] - eo[k * no + i];
              const double al2 = (df2 > 1.0e-12 && d2 > 1.0e-10) ? (s_w * df2 * (2.0 * d2) / (d2 * d2 + w2_iw)) : 0.0;
              const i64 dst = col * R_sum + (r_off + r);
              if (has_lh) {
                const i64 ia3 = col * 3;
                QScalar av = IsdfTraits<T>::to_q(d_Ak_all[dst]);
                QScalar bv = IsdfTraits<T>::to_q(d_Bk_all[dst]);
                for (int c = 0; c < 3; ++c) {
                  av += q_conj_mul(d_Lh[r * 3 + c], hp[ia3 + c]);
                  bv += q_mul(d_Lh[r * 3 + c], q_conj(hm[ia3 + c]));
                }
                d_Ak_all[dst] = IsdfTraits<T>::from_q(q_scale(av, al1));
                d_Bk_all[dst] = IsdfTraits<T>::from_q(q_scale(bv, al2));
              } else {
                d_Ak_all[dst] = IsdfTraits<T>::scale_real(d_Ak_all[dst], al1);
                d_Bk_all[dst] = IsdfTraits<T>::scale_real(d_Bk_all[dst], al2);
              }
            });
          }

          // For q = 0 (do_hw_q), add diagonal k1 == k2 head terms (body*(1/3)K_head + 13-dir E_d*K_head_d) in O(nk*r*no^2*nv)!
          if (do_hw_q && hp != nullptr && hm != nullptr) {
            ArenaScope dkh_sc(ar);
            const double w2_iw = pr.w2;
            const i64 nk_nov = static_cast<i64>(nk) * nov;
            // 1) DW_body * (1/3) K_head_iso
            if (pr.rb_body > 0 && r_B > 0 && !pr.h_L_body_red.empty()) {
              ArenaScope bk_sc(ar);
              const int rb = pr.rb_body;
              const i64 rb_no = static_cast<i64>(rb) * no;
              const i64 rb_nov = static_cast<i64>(rb) * nov;
              const i64 rb_oo = static_cast<i64>(rb) * oo;
              T* d_Lb = ar.alloc<T>(static_cast<i64>(r_B) * rb);
              dev.upload(d_Lb, pr.h_L_body_red.data(), pr.h_L_body_red.size() * sizeof(T));
              T* d_Ab = ar.alloc<T>(static_cast<i64>(nk) * rb_nov);
              T* d_Bb = ar.alloc<T>(static_cast<i64>(nk) * rb_nov);
              isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', rb, static_cast<int>(nk_nov), r_B, one,
                                d_Lb, r_B, 0, d_MB_plus, r_B, 0, zero, d_Ab, rb, 0, 1);
              isdf_body_gemm<T>(dev, tc_mode, 'T', 'N', rb, static_cast<int>(nk_nov), r_B, one,
                                d_Lb, r_B, 0, d_MB_minus, r_B, 0, zero, d_Bb, rb, 0, 1);
              T* d_W1 = ar.alloc<T>(static_cast<i64>(nk) * rb_nov);
              T* d_W2 = ar.alloc<T>(static_cast<i64>(nk) * rb_nov);
              T* d_ha = ar.alloc<T>(nk_nov);
              T* d_hb_c = ar.alloc<T>(nk_nov);
              T* d_U1 = ar.alloc<T>(static_cast<i64>(nk) * rb_oo);
              T* d_U2 = ar.alloc<T>(static_cast<i64>(nk) * rb_oo);
              double* d_ones = ar.alloc<double>(rb);
              parallel_for(dev, rb, [=] __device__(i64 r) { d_ones[r] = 1.0; });
              parallel_for(dev, static_cast<i64>(nk) * rb_nov, [=] __device__(i64 t) {
                const i64 r = t % rb;
                const i64 col = t / rb;
                const i64 k = col / nov;
                const i64 ia = col - k * nov;
                const int i = static_cast<int>(ia / nv);
                const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
                const double df = fo[k * no + i] - fv[k * nv + a];
                const double de = ev[k * nv + a] - eo[k * no + i];
                const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * (2.0 * de) / (de * de + w2_iw)) : 0.0;
                d_W1[k * rb_nov + static_cast<i64>(a) * rb_no + r * no + i] = IsdfTraits<T>::scale_real(d_Ab[t], al);
                d_W2[k * rb_nov + (r * no + i) * nv + a] = IsdfTraits<T>::scale_real(IsdfTraits<T>::conj_v(d_Bb[t]), al);
              });
              for (int c = 0; c < 3; ++c) {
                parallel_for(dev, nk_nov, [=] __device__(i64 idx) {
                  const i64 k = idx / nov;
                  const i64 rem = idx - k * nov;
                  const int i = static_cast<int>(rem % no);
                  const int a = static_cast<int>(rem / no);
                  const i64 ia3 = ((k * no + i) * nv + a) * 3 + c;
                  d_ha[idx] = IsdfTraits<T>::from_q(hp[ia3]);
                  d_hb_c[idx] = IsdfTraits<T>::from_q(q_conj(hm[ia3]));
                });
                isdf_body_gemm<T>(dev, tc_mode, 'N', 'C', static_cast<int>(rb_no), no, nv, one,
                                  d_W1, static_cast<int>(rb_no), rb_nov, d_hb_c, no, nov, zero,
                                  d_U1, static_cast<int>(rb_no), rb_oo, nk);
                isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', no, static_cast<int>(rb_no), nv, one,
                                  d_ha, no, nov, d_W2, nv, rb_nov, zero,
                                  d_U2, no, rb_oo, nk);
                const i64 tot = static_cast<i64>(nk) * rb_oo;
                const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
                isdf_contract_u1_u2_stacked_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
                    d_U1, d_U2, d_ones, nk, rb, no, pr.ho_pref * (1.0 / 3.0), d_acc + 1);
                LDFT_CUDA(gpuGetLastError());
              }
            }
            // 2) sum_d w_d dDW_{E,d} * K_{head,d}
            if (pr.R_E_tot > 0) {
              ArenaScope ed_sc(ar);
              const int re_tot = pr.R_E_tot;
              T* d_Ae = ar.alloc<T>(static_cast<i64>(nk) * re_tot * nov);
              T* d_Be_c = ar.alloc<T>(static_cast<i64>(nk) * re_tot * nov);
              if (r_B > 0 && !pr.h_F_red.empty()) {
                T* d_Fr = ar.alloc<T>(static_cast<i64>(r_B) * re_tot);
                dev.upload(d_Fr, pr.h_F_red.data(), pr.h_F_red.size() * sizeof(T));
                isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', re_tot, static_cast<int>(nk_nov), r_B, one,
                                  d_Fr, r_B, 0, d_MB_plus, r_B, 0, zero, d_Ae, re_tot, 0, 1);
                isdf_body_gemm<T>(dev, tc_mode, 'T', 'N', re_tot, static_cast<int>(nk_nov), r_B, one,
                                  d_Fr, r_B, 0, d_MB_minus, r_B, 0, zero, d_Be_c, re_tot, 0, 1);
              } else {
                dev.zero(d_Ae, static_cast<std::size_t>(nk) * re_tot * nov * sizeof(T));
                dev.zero(d_Be_c, static_cast<std::size_t>(nk) * re_tot * nov * sizeof(T));
              }
              std::vector<double> h_meta(static_cast<std::size_t>(re_tot) * 3, 0.0);
              std::vector<double> h_ws(re_tot, 0.0);
              for (int d = 0; d < 13; ++d) {
                const int off = pr.off_E[d], re = pr.r_E[d];
                for (int j = 0; j < re; ++j) {
                  const int col = off + j;
                  h_meta[3 * col + 0] = kLebedev26[d].x;
                  h_meta[3 * col + 1] = kLebedev26[d].y;
                  h_meta[3 * col + 2] = kLebedev26[d].z;
                  h_ws[col] = kLebedev26[d].w * pr.h_s_E[col];
                }
              }
              double* d_meta = ar.alloc<double>(static_cast<i64>(re_tot) * 3);
              double* d_ws = ar.alloc<double>(re_tot);
              QScalar* d_fh = ar.alloc<QScalar>(re_tot);
              dev.upload(d_meta, h_meta.data(), h_meta.size() * sizeof(double));
              dev.upload(d_ws, h_ws.data(), h_ws.size() * sizeof(double));
              dev.upload(d_fh, pr.h_F_head.data(), pr.h_F_head.size() * sizeof(QScalar));
              parallel_for(dev, static_cast<i64>(nk) * re_tot * nov, [=] __device__(i64 t) {
                const i64 r = t % re_tot;
                const i64 col = t / re_tot;
                const i64 ia3 = col * 3;
                const double qx = d_meta[3 * r + 0], qy = d_meta[3 * r + 1], qz = d_meta[3 * r + 2];
                const QScalar hpa = q_scale(hp[ia3 + 0], qx) + q_scale(hp[ia3 + 1], qy) + q_scale(hp[ia3 + 2], qz);
                const QScalar hma = q_scale(hm[ia3 + 0], qx) + q_scale(hm[ia3 + 1], qy) + q_scale(hm[ia3 + 2], qz);
                d_Ae[t] = IsdfTraits<T>::from_q(IsdfTraits<T>::to_q(d_Ae[t]) + q_conj_mul(d_fh[r], hpa));
                d_Be_c[t] = IsdfTraits<T>::from_q(IsdfTraits<T>::to_q(d_Be_c[t]) + q_mul(d_fh[r], q_conj(hma)));
              });

              int max_re_d = 0;
              for (int d = 0; d < 13; ++d) max_re_d = std::max(max_re_d, pr.r_E[d]);
              if (max_re_d > 0) {
                T* d_W1 = ar.alloc<T>(static_cast<i64>(nk) * max_re_d * nov);
                T* d_W2 = ar.alloc<T>(static_cast<i64>(nk) * max_re_d * nov);
                T* d_ha = ar.alloc<T>(nk_nov);
                T* d_hb_c = ar.alloc<T>(nk_nov);
                T* d_U1 = ar.alloc<T>(static_cast<i64>(nk) * max_re_d * oo);
                T* d_U2 = ar.alloc<T>(static_cast<i64>(nk) * max_re_d * oo);
                for (int d = 0; d < 13; ++d) {
                  const int re = pr.r_E[d];
                  if (re == 0) continue;
                  const int off = pr.off_E[d];
                  const i64 re_no = static_cast<i64>(re) * no;
                  const i64 re_nov = static_cast<i64>(re) * nov;
                  const i64 re_oo = static_cast<i64>(re) * oo;
                  const double qx = kLebedev26[d].x, qy = kLebedev26[d].y, qz = kLebedev26[d].z;
                  parallel_for(dev, static_cast<i64>(nk) * re_nov, [=] __device__(i64 t) {
                    const i64 r = t % re;
                    const i64 col = t / re;
                    const i64 k = col / nov;
                    const i64 ia = col - k * nov;
                    const int i = static_cast<int>(ia / nv);
                    const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
                    const double df = fo[k * no + i] - fv[k * nv + a];
                    const double de = ev[k * nv + a] - eo[k * no + i];
                    const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * (2.0 * de) / (de * de + w2_iw)) : 0.0;
                    const i64 src = col * re_tot + (off + r);
                    d_W1[k * re_nov + static_cast<i64>(a) * re_no + r * no + i] = IsdfTraits<T>::scale_real(d_Ae[src], al);
                    d_W2[k * re_nov + (r * no + i) * nv + a] = IsdfTraits<T>::scale_real(IsdfTraits<T>::conj_v(d_Be_c[src]), al);
                  });
                  parallel_for(dev, nk_nov, [=] __device__(i64 idx) {
                    const i64 k = idx / nov;
                    const i64 rem = idx - k * nov;
                    const int i = static_cast<int>(rem % no);
                    const int a = static_cast<int>(rem / no);
                    const i64 ia3 = ((k * no + i) * nv + a) * 3;
                    const QScalar hpa = q_scale(hp[ia3 + 0], qx) + q_scale(hp[ia3 + 1], qy) + q_scale(hp[ia3 + 2], qz);
                    const QScalar hma = q_scale(hm[ia3 + 0], qx) + q_scale(hm[ia3 + 1], qy) + q_scale(hm[ia3 + 2], qz);
                    d_ha[idx] = IsdfTraits<T>::from_q(hpa);
                    d_hb_c[idx] = IsdfTraits<T>::from_q(q_conj(hma));
                  });
                  isdf_body_gemm<T>(dev, tc_mode, 'N', 'C', static_cast<int>(re_no), no, nv, one,
                                    d_W1, static_cast<int>(re_no), re_nov, d_hb_c, no, nov, zero,
                                    d_U1, static_cast<int>(re_no), re_oo, nk);
                  isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', no, static_cast<int>(re_no), nv, one,
                                    d_ha, no, nov, d_W2, nv, re_nov, zero,
                                    d_U2, no, re_oo, nk);
                  const i64 tot = static_cast<i64>(nk) * re_oo;
                  const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
                  isdf_contract_u1_u2_stacked_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
                      d_U1, d_U2, d_ws + off, nk, re, no, pr.ho_pref, d_acc + 1);
                  LDFT_CUDA(gpuGetLastError());
                }
              }
            }
          }
        }
        if (prof) t_ho_acc += (isdf_now_s(dev, prof) - t_prep0);

        // Choose (bk1, bk2) pair-chunk dimensions within pair_budget!
        const std::size_t rem_avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
        const std::size_t pair_budget = std::min<std::size_t>(320ULL << 20, (rem_avail * 2) / 3);
        const std::size_t pair_bytes =
            (2ULL * static_cast<std::size_t>(nov2) + 2ULL * static_cast<std::size_t>(rz_nov)) * sizeof(T);
        int bk1 = 1, bk2 = 1;
        if (static_cast<std::size_t>(nk) * nk * pair_bytes <= pair_budget) {
          bk1 = nk;
          bk2 = nk;
        } else if (static_cast<std::size_t>(nk) * pair_bytes <= pair_budget) {
          bk2 = nk;
          bk1 = std::min(nk, std::max(1, static_cast<int>(pair_budget / std::max<std::size_t>(1, static_cast<std::size_t>(nk) * pair_bytes))));
        } else {
          bk1 = 1;
          bk2 = std::min(nk, std::max(1, static_cast<int>(pair_budget / std::max<std::size_t>(1, pair_bytes))));
        }

        const i64 max_pairs = static_cast<i64>(bk1) * bk2;
        T* d_M1_pack = ar.alloc<T>(max_pairs * rz_nov);
        T* d_M2_pack = ar.alloc<T>(max_pairs * rz_nov);
        T* d_K_bar = ar.alloc<T>(max_pairs * nov2);
        T* d_D_buf = ar.alloc<T>(max_pairs * nov2);

        const T* MB_sp = rep.MB_all[sp];
        const int* d_kdiff = rep.d_kdiff;
        const int* d_neg_q = rep.d_neg_q;
        const T* d_M_plus_q = MB_sp + static_cast<i64>(q_idx) * nk * rz_nov;
        const T* d_M_minus_q = MB_sp + static_cast<i64>(q_neg) * nk * rz_nov;
        const dim3 block_t(tile_dim, tile_dim);

        for (int k1_0 = 0; k1_0 < nk; k1_0 += bk1) {
          const int ck1 = std::min(bk1, nk - k1_0);
          for (int k2_0 = 0; k2_0 < nk; k2_0 += bk2) {
            const int ck2 = std::min(bk2, nk - k2_0);
            const int n_pairs = ck1 * ck2;
            const i64 n_tasks = static_cast<i64>(n_pairs) * n_per_pair;
            const unsigned grid_t = static_cast<unsigned>(std::min<i64>(2048, n_tasks));

            // 1) Build K_bar[ck1 * ck2][nov x nov] ONCE per (k1_0, k2_0) chunk!
            const double tk0 = isdf_now_s(dev, prof);
            parallel_for(dev, static_cast<i64>(n_pairs) * rz_nov, [=] __device__(i64 t) {
              const i64 u = t / rz_nov;
              const i64 rem = t - u * rz_nov;
              const int k1 = k1_0 + static_cast<int>(u / ck2);
              const int k2 = k2_0 + static_cast<int>(u - static_cast<i64>(k1 - k1_0) * ck2);
              const int k2m = d_kminus[k2];
              const int p = d_kdiff[static_cast<i64>(k1) * nk + k2m];
              const int np = d_neg_q[p];
              d_M1_pack[t] = MB_sp[(static_cast<i64>(p) * nk + k1) * rz_nov + rem];
              d_M2_pack[t] = MB_sp[(static_cast<i64>(np) * nk + k2) * rz_nov + rem];
            });
            isdf_body_gemm<T>(dev, tc_mode, 'T', 'N', static_cast<int>(nov), static_cast<int>(nov), r_Z_max, one,
                              d_M2_pack, r_Z_max, rz_nov, d_M1_pack, r_Z_max, rz_nov, zero,
                              d_K_bar, static_cast<int>(nov), nov2, n_pairs);

            // 2) Exact analytic EX2 (ZERO Laplace grid!) on first chunk of iw_rank == 0
            if (!ex2_done) {
              isdf_body_gemm<T>(dev, tc_mode, 'T', 'N',
                                static_cast<int>(static_cast<i64>(ck2) * nov),
                                static_cast<int>(static_cast<i64>(ck1) * nov), r_Z_max, one,
                                d_M_minus_q + static_cast<i64>(k2_0) * rz_nov, r_Z_max, 0,
                                d_M_plus_q + static_cast<i64>(k1_0) * rz_nov, r_Z_max, 0, zero,
                                d_D_buf, static_cast<int>(static_cast<i64>(ck2) * nov), 0, 1);
              if (tile_dim == 8) {
                isdf_bloch_mo_ex2_tile_kernel<T, 8><<<grid_t, block_t, 0, dev.stream()>>>(
                    d_D_buf, d_K_bar, hp, hm, rep.d_qvec, d_kplus, d_kminus,
                    do_hw_q, ctx.do_hw, eo, fo, ev, fv,
                    k1_0, ck1, k2_0, ck2, no, nv, ex2_scale, d_acc + 0);
              } else {
                isdf_bloch_mo_ex2_tile_kernel<T, 16><<<grid_t, block_t, 0, dev.stream()>>>(
                    d_D_buf, d_K_bar, hp, hm, rep.d_qvec, d_kplus, d_kminus,
                    do_hw_q, ctx.do_hw, eo, fo, ev, fv,
                    k1_0, ck1, k2_0, ck2, no, nv, ex2_scale, d_acc + 0);
              }
              LDFT_CUDA(gpuGetLastError());
            }
            if (prof) {
              const double tk1 = isdf_now_s(dev, prof);
              if (!ex2_done) t_ex2_acc += (tk1 - tk0);
              else t_ho_acc += (tk1 - tk0);
            }

            // 3) ALL n_chunk HO frequencies collapsed into ONE giant GEMM (k = R_sum) + ONE pure dot-product kernel!
            const double th0 = isdf_now_s(dev, prof);
            if (R_sum > 0) {
              const bool add_p0_iso = ctx.do_hw && !do_hw_q;
              const i64 rs_nov = static_cast<i64>(R_sum) * nov;
              isdf_body_gemm<T>(dev, tc_mode, 'T', 'N',
                                static_cast<int>(static_cast<i64>(ck2) * nov),
                                static_cast<int>(static_cast<i64>(ck1) * nov), R_sum, one,
                                d_Bk_all + static_cast<i64>(k2_0) * rs_nov, R_sum, 0,
                                d_Ak_all + static_cast<i64>(k1_0) * rs_nov, R_sum, 0, zero,
                                d_D_buf, static_cast<int>(static_cast<i64>(ck2) * nov), 0, 1);
              if (tile_dim == 8) {
                isdf_bloch_mo_ho_sum_tile_kernel<T, 8><<<grid_t, block_t, 0, dev.stream()>>>(
                    d_D_buf, d_K_bar, hp, hm, d_kplus, add_p0_iso,
                    k1_0, ck1, k2_0, ck2, no, nv, -1.0, d_acc + 1);
              } else {
                isdf_bloch_mo_ho_sum_tile_kernel<T, 16><<<grid_t, block_t, 0, dev.stream()>>>(
                    d_D_buf, d_K_bar, hp, hm, d_kplus, add_p0_iso,
                    k1_0, ck1, k2_0, ck2, no, nv, -1.0, d_acc + 1);
              }
              LDFT_CUDA(gpuGetLastError());
            }
            if (prof) t_ho_acc += (isdf_now_s(dev, prof) - th0);
          }
        }

        ex2_done = true;
        w_pos = w_end;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Evaluate One IBZ q-Orbit (Host OpenMP Q_red Eigensolve + Fused dRPA + EX2 + HO)
// Supports iw_rank/iw_ranks sharding for nk == 1 multi-GPU!
// -----------------------------------------------------------------------------
template <class T>
QEvalStats eval_isdf_q_orbit(Device& dev, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep,
                             const IsdfSharedPayload<T>& pay, int orb_pos,
                             int iw_rank, int iw_ranks) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const QScalar qone = q_one<QScalar>();
  const QScalar qzero = q_zero<QScalar>();

  QEvalStats stats{};
  const QOrbit& orb = ctx.q_orbits[orb_pos];
  const int q_idx = orb.q_idx;
  const int nk = ctx.nk;
  const int nmu = rep.nmu;
  const int r_B = pay.h_r_B[orb_pos];
  const bool is_gamma_q = (ctx.pos[q_idx][0] == 0 && ctx.pos[q_idx][1] == 0 && ctx.pos[q_idx][2] == 0);
  const bool do_hw_q = is_gamma_q && ctx.do_hw;
  const bool need_offdiag = do_hw_q && (nk > 1);
  if ((do_hw_q ? 3 : 0) + r_B == 0) return stats;
  stats.r_b_last = r_B;

  const TcMode tc_mode = default_corr_tc_mode(dev);
  Arena& ar = dev.arena();
  ArenaScope qscope(ar);

  std::vector<int> kplus(nk), kminus(nk);
  for (int k = 0; k < nk; ++k) {
    kplus[k] = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[q_idx], 1, ctx.mesh)];
    kminus[k] = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[q_idx], -1, ctx.mesh)];
  }

  // Upload q-phase e^{-2*pi*i * q . R / N} for 3D k-FFT convolution (nk > 1)
  c64* d_q_phase = nullptr;
  if (nk > 1) {
    std::vector<c64> h_qp(nk);
    const int q0 = ctx.pos[q_idx][0], q1 = ctx.pos[q_idx][1], q2 = ctx.pos[q_idx][2];
    const int n0 = ctx.mesh[0], n1 = ctx.mesh[1], n2 = ctx.mesh[2];
    for (int r0 = 0; r0 < n0; ++r0) {
      for (int r1 = 0; r1 < n1; ++r1) {
        for (int r2 = 0; r2 < n2; ++r2) {
          const double ang = -kTwoPi * (static_cast<double>(q0 * r0) / n0 +
                                        static_cast<double>(q1 * r1) / n1 +
                                        static_cast<double>(q2 * r2) / n2);
          h_qp[(r0 * n1 + r1) * n2 + r2] = c64{std::cos(ang), std::sin(ang)};
        }
      }
    }
    d_q_phase = ar.alloc<c64>(nk);
    dev.upload(d_q_phase, h_qp.data(), h_qp.size() * sizeof(c64));
  }

  // Upload SVD-reduced weighted interpolating matrix B_Z(q) [r_B x nmu] (FP64 + T)
  QScalar* d_B_Z = (r_B > 0) ? ar.alloc<QScalar>(static_cast<i64>(r_B) * nmu) : nullptr;
  T* d_B_Z_t = nullptr;
  if (r_B > 0) {
    dev.upload(d_B_Z, pay.h_B_Z_ibz[orb_pos].data(), pay.h_B_Z_ibz[orb_pos].size() * sizeof(QScalar));
    if constexpr (IsdfTraits<T>::is_fp64) {
      d_B_Z_t = d_B_Z;
    } else {
      d_B_Z_t = ar.alloc<T>(static_cast<i64>(r_B) * nmu);
      parallel_for(dev, static_cast<i64>(r_B) * nmu, [=] __device__(i64 t) {
        d_B_Z_t[t] = IsdfTraits<T>::from_q(d_B_Z[t]);
      });
    }
  }

  // Determine EX2 SVD mode slice [first_z .. r_B) from h_B_s_ibz (optimal SVD truncation!)
  int first_z = 0;
  int r_Z = r_B;
  if (r_B > 0 && ctx.lr_tol > 0.0 && !pay.h_B_s_ibz[orb_pos].empty()) {
    const auto& bs = pay.h_B_s_ibz[orb_pos];
    const double s_max = std::max(0.0, bs[r_B - 1]);
    const double ex2_cut = std::min(1.0e-6, ctx.lr_tol * 10.0) * s_max;
    first_z = r_B;
    for (int c = 0; c < r_B; ++c) {
      if (bs[c] >= ex2_cut) {
        first_z = c;
        break;
      }
    }
    r_Z = r_B - first_z;
  }
  stats.r_z_last = r_Z;

  // Decide Path 4A (Direct ISDF-MO Tiled Contraction) vs Path 4B for nk == 1
  bool use_mo_gamma = false;
  if (nk == 1 && !ctx.use_direct_omega) {
    int max_no = 0, max_nv = 0;
    for (int sp = 0; sp < ctx.nspin; ++sp) {
      max_no = std::max(max_no, ctx.sb[sp].no);
      max_nv = std::max(max_nv, ctx.sb[sp].nv);
    }
    const double w4a = (is_real ? 0.5 : 1.0) * static_cast<double>(max_no) * max_no * max_nv * max_nv;
    const double w4b = (is_real ? 1.0 : 2.0) * static_cast<double>(max_no) * nmu * (2.0 * max_nv + nmu) * 2.0;
    const std::size_t av_now = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
    const std::size_t min_tile_b = 2ULL * static_cast<std::size_t>(max_nv) * static_cast<std::size_t>(max_nv) * sizeof(T);
    use_mo_gamma = (w4a <= w4b) && (min_tile_b <= av_now / 4);
  }

  double* d_acc = ar.alloc_zero<double>(2);  // d_acc[0] = ex2, d_acc[1] = ho
  const bool prof = isdf_profile_enabled();

  // =========================================================================
  // Step 4-Eig: Solve ALL my_iws reduced Q_red(oi, iw) [r_B x r_B] in ONE OpenMP batch!
  // =========================================================================
  std::vector<int> my_iws;
  for (int iw = iw_rank; iw < ctx.nomega; iw += iw_ranks) my_iws.push_back(iw);
  const int n_my_iw = static_cast<int>(my_iws.size());
  const i64 rb2 = static_cast<i64>(r_B) * r_B;

  std::vector<QScalar> h_Q_batch;
  std::vector<double> h_evals_batch;
  if (r_B > 0 && n_my_iw > 0) {
    const double te0 = isdf_now_s(dev, prof);
    h_Q_batch.resize(static_cast<std::size_t>(n_my_iw) * rb2);
    h_evals_batch.assign(static_cast<std::size_t>(n_my_iw) * r_B, 0.0);
    for (int li = 0; li < n_my_iw; ++li) {
      const int iw = my_iws[li];
      std::memcpy(h_Q_batch.data() + static_cast<std::size_t>(li) * rb2,
                  pay.h_Q_red_ibz[orb_pos].data() + static_cast<std::size_t>(iw) * rb2,
                  static_cast<std::size_t>(rb2) * sizeof(QScalar));
    }
    eigendecompose_batch_host<QScalar>(dev, r_B, n_my_iw, h_Q_batch.data(), h_evals_batch.data());
    stats.t_q_eig += (isdf_now_s(dev, prof) - te0);
  }

  // Static q = 0 dielectric tensor eps_inf[3] (only on Gamma orbit & iw_rank == 0 when do_hw_q)
  if (do_hw_q && iw_rank == 0) {
    ArenaScope eps_sc(ar);
    QScalar* d_H0 = ar.alloc<QScalar>(9);
    QScalar* d_W0 = (r_B > 0) ? ar.alloc<QScalar>(static_cast<i64>(r_B) * 3) : nullptr;
    build_q0_head_wings<T>(dev, ctx, rep, d_B_Z, r_B, /*w2=*/0.0, d_H0, d_W0);
    std::array<QScalar, 9> h_H0{};
    dev.download(h_H0.data(), d_H0, 9 * sizeof(QScalar));
    double A0[3] = {q_real(h_H0[0]), q_real(h_H0[4]), q_real(h_H0[8])};
    if (r_B > 0 && !pay.h_Q_stat_red0.empty()) {
      std::vector<QScalar> h_Qs = pay.h_Q_stat_red0;
      std::vector<double> h_ev0(r_B, 0.0);
      eigendecompose_batch_host<QScalar>(dev, r_B, 1, h_Qs.data(), h_ev0.data());
      std::vector<QScalar> h_W0(static_cast<std::size_t>(r_B) * 3);
      dev.download(h_W0.data(), d_W0, h_W0.size() * sizeof(QScalar));
      // W0_hat = U0^H * W0 -> L0[a] = sum_g |W0_hat[g, a]|^2 / (1 + max(0, h_ev0[g]))
      for (int a = 0; a < 3; ++a) {
        double la = 0.0;
        for (int g = 0; g < r_B; ++g) {
          QScalar wh = q_zero<QScalar>();
          const QScalar* ug = h_Qs.data() + static_cast<std::size_t>(g) * r_B;
          const QScalar* wa = h_W0.data() + static_cast<std::size_t>(a) * r_B;
          for (int p = 0; p < r_B; ++p) wh += q_conj_mul(ug[p], wa[p]);
          la += q_norm2(wh) / (1.0 + std::max(0.0, h_ev0[g]));
        }
        A0[a] -= la;
      }
    }
    for (int a = 0; a < 3; ++a) stats.eps_inf[a] = 1.0 + A0[a];
    stats.has_eps_inf = true;
  }

  // =========================================================================
  // Path 4A: Direct ISDF-MO Tiled Contraction for nk == 1 (EX2 + ALL my_iws HO!)
  // =========================================================================
  if (use_mo_gamma) {
    const double tol_E = (ctx.lr_tol > 0.0) ? std::min(ctx.lr_tol, 1.0e-10) : 1.0e-15;
    std::vector<GammaIwPrep<T>> iw_preps;
    iw_preps.reserve(n_my_iw);

    for (int li = 0; li < n_my_iw; ++li) {
      const int iw = my_iws[li];
      const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
      const double ho_pref = -ctx.g_s * orb.q_weight * ctx.w_omegas[iw];
      const double* evals_iw = (r_B > 0) ? (h_evals_batch.data() + static_cast<std::size_t>(li) * r_B) : nullptr;
      const QScalar* U_iw = (r_B > 0) ? (h_Q_batch.data() + static_cast<std::size_t>(li) * rb2) : nullptr;

      // Fused dRPA body
      if (r_B > 0) {
        double body_tr = 0.0;
        for (int c = 0; c < r_B; ++c) body_tr += log1p_minus_x(evals_iw[c]);
        stats.drpa_body += orb.q_weight * ctx.w_omegas[iw] * body_tr;
      }

      int first = r_B;
      for (int c = 0; c < r_B; ++c) {
        const double dm = delta_mx(evals_iw[c], ctx.mode);
        if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
          first = c;
          break;
        }
      }
      const int rb = r_B - first;
      stats.rank_sum += rb;
      stats.rank_cnt += 1;

      GammaIwPrep<T> pr{};
      pr.iw = iw;
      pr.w2 = w2;
      pr.ho_pref = ho_pref;
      pr.rb = rb;
      if (rb > 0) {
        pr.h_L_body_red.resize(static_cast<std::size_t>(r_B) * rb);
        for (int c = 0; c < rb; ++c) {
          const double sdm = std::sqrt(delta_mx(evals_iw[first + c], ctx.mode));
          const QScalar* u_col = U_iw + static_cast<std::size_t>(first + c) * r_B;
          T* dst_col = pr.h_L_body_red.data() + static_cast<std::size_t>(c) * r_B;
          for (int p = 0; p < r_B; ++p) dst_col[p] = IsdfTraits<T>::from_q(q_scale(u_col[p], sdm));
        }
      }

      if (do_hw_q) {
        const double thw0 = isdf_now_s(dev, prof);
        ArenaScope hw_sc(ar);
        QScalar* d_H = ar.alloc<QScalar>(9);
        QScalar* d_W = (r_B > 0) ? ar.alloc<QScalar>(static_cast<i64>(r_B) * 3) : nullptr;
        build_q0_head_wings<T>(dev, ctx, rep, d_B_Z, r_B, w2, d_H, d_W);
        std::array<QScalar, 9> h_H{};
        dev.download(h_H.data(), d_H, 9 * sizeof(QScalar));
        for (int r = 0; r < 3; ++r) {
          for (int c = r; c < 3; ++c) {
            const QScalar avg = q_scale(h_H[c * 3 + r] + q_conj(h_H[r * 3 + c]), 0.5);
            h_H[c * 3 + r] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : avg;
            h_H[r * 3 + c] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : q_conj(avg);
          }
        }
        std::vector<QScalar> h_W_hat(static_cast<std::size_t>(r_B) * 3, q_zero<QScalar>());
        if (r_B > 0) {
          QScalar* d_U = ar.alloc<QScalar>(rb2);
          dev.upload(d_U, U_iw, static_cast<std::size_t>(rb2) * sizeof(QScalar));
          QScalar* d_Wh = ar.alloc<QScalar>(static_cast<i64>(r_B) * 3);
          gemm_batched(dev, trans_H, 'N', r_B, 3, r_B, qone, d_U, r_B, 0, d_W, r_B, 0, qzero, d_Wh, r_B, 0, 1);
          dev.download(h_W_hat.data(), d_Wh, h_W_hat.size() * sizeof(QScalar));
        }
        // Fused dRPA head + wings (13-dir Lebedev)
        {
          double H_re[3][3], A_re[3][3];
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
              H_re[r][c] = q_real(h_H[c * 3 + r]);
              double l_rc = 0.0;
              for (int g = 0; g < r_B; ++g) {
                const double inv_d = 1.0 / (1.0 + std::max(0.0, evals_iw[g]));
                l_rc += q_re_conj_mul(h_W_hat[static_cast<std::size_t>(r) * r_B + g],
                                      h_W_hat[static_cast<std::size_t>(c) * r_B + g]) * inv_d;
              }
              A_re[r][c] = H_re[r][c] - l_rc;
            }
          }
          double hw_avg = 0.0;
          for (const auto& dir : kLebedev26) {
            const double qv[3] = {dir.x, dir.y, dir.z};
            double qAq = 0.0, qHq = 0.0;
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < 3; ++c) {
                const double p = qv[r] * qv[c];
                qAq += p * A_re[r][c];
                qHq += p * H_re[r][c];
              }
            const double xA = std::max(0.0, qAq);
            const double xH = std::max(0.0, qHq);
            hw_avg += dir.w * (log1p_minus_x(xA) + (xA - xH));
          }
          stats.drpa_head_wings += orb.q_weight * ctx.w_omegas[iw] * hw_avg;
        }
        std::vector<double> h_ev_vec(evals_iw, evals_iw + r_B);
        std::vector<QScalar> h_F_body_hat;
        build_ed_perturbation<QScalar>(r_B, ctx.mode, tol_E, h_ev_vec, h_H, h_W_hat,
                                       pr.r_E, pr.off_E, pr.h_F_head, h_F_body_hat, pr.h_s_E);
        pr.R_E_tot = static_cast<int>(pr.h_s_E.size());
        if (pr.R_E_tot > 0 && r_B > 0) {
          QScalar* d_U = ar.alloc<QScalar>(rb2);
          dev.upload(d_U, U_iw, static_cast<std::size_t>(rb2) * sizeof(QScalar));
          QScalar* d_Fh = ar.alloc<QScalar>(static_cast<i64>(r_B) * pr.R_E_tot);
          dev.upload(d_Fh, h_F_body_hat.data(), h_F_body_hat.size() * sizeof(QScalar));
          QScalar* d_Fr = ar.alloc<QScalar>(static_cast<i64>(r_B) * pr.R_E_tot);
          gemm_batched(dev, 'N', 'N', r_B, pr.R_E_tot, r_B, qone,
                       d_U, r_B, 0, d_Fh, r_B, 0, qzero, d_Fr, r_B, 0, 1);
          std::vector<QScalar> h_Fr_q(static_cast<std::size_t>(r_B) * pr.R_E_tot);
          dev.download(h_Fr_q.data(), d_Fr, h_Fr_q.size() * sizeof(QScalar));
          pr.h_F_red.resize(h_Fr_q.size());
          for (std::size_t idx = 0; idx < h_Fr_q.size(); ++idx) pr.h_F_red[idx] = IsdfTraits<T>::from_q(h_Fr_q[idx]);
        }
        stats.t_hw += (isdf_now_s(dev, prof) - thw0);
      }
      iw_preps.push_back(std::move(pr));
    }

    eval_gamma_mo_fast<T>(dev, tc_mode, ctx, rep, d_B_Z_t, r_B, first_z, r_Z,
                          do_hw_q, orb.q_weight, iw_rank, iw_preps,
                          d_acc, stats.t_ex2, stats.t_ho_contract, prof);

    double h_acc[2] = {0.0, 0.0};
    dev.download(h_acc, d_acc, 2 * sizeof(double));
    stats.ex2 = h_acc[0];
    stats.ho = h_acc[1];
    return stats;
  }

  // =========================================================================
  // Path 4A-Bloch: Direct ISDF-MO Tiled Contraction for Periodic nk > 1!
  // =========================================================================
  if constexpr (!is_real) {
    if (pay.use_bloch_mo_fast && nk > 1 && rep.r_Z_max > 0) {
      const int nrows_q = (do_hw_q ? 3 : 0) + r_B;
      const double tol_E = (ctx.lr_tol > 0.0) ? std::min(ctx.lr_tol, 1.0e-10) : 1.0e-15;
      std::vector<BlochIwPrep<T>> iw_preps;
      iw_preps.reserve(n_my_iw);

      for (int li = 0; li < n_my_iw; ++li) {
        ArenaScope wsc(ar);
        const int iw = my_iws[li];
        const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
        const double ho_pref = -ctx.g_s * orb.q_weight * ctx.w_omegas[iw];
        const double* evals_iw = (r_B > 0) ? (h_evals_batch.data() + static_cast<std::size_t>(li) * r_B) : nullptr;
        const QScalar* U_iw = (r_B > 0) ? (h_Q_batch.data() + static_cast<std::size_t>(li) * rb2) : nullptr;

        if (r_B > 0) {
          double body_tr = 0.0;
          for (int c = 0; c < r_B; ++c) body_tr += log1p_minus_x(evals_iw[c]);
          stats.drpa_body += orb.q_weight * ctx.w_omegas[iw] * body_tr;
        }

        int first = r_B;
        for (int c = 0; c < r_B; ++c) {
          const double dm = delta_mx(evals_iw[c], ctx.mode);
          if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
            first = c;
            break;
          }
        }
        const int rb = r_B - first;

        BlochIwPrep<T> pr{};
        pr.iw = iw;
        pr.w2 = w2;
        pr.ho_pref = ho_pref;

        if (!do_hw_q) {
          stats.rank_sum += rb;
          stats.rank_cnt += 1;
          pr.rk_main = rb;
          if (rb > 0) {
            pr.h_L_main_red.resize(static_cast<std::size_t>(r_B) * rb);
            for (int c = 0; c < rb; ++c) {
              const double sdm = std::sqrt(delta_mx(evals_iw[first + c], ctx.mode));
              const QScalar* u_col = U_iw + static_cast<std::size_t>(first + c) * r_B;
              T* dst_col = pr.h_L_main_red.data() + static_cast<std::size_t>(c) * r_B;
              for (int p = 0; p < r_B; ++p) dst_col[p] = IsdfTraits<T>::from_q(q_scale(u_col[p], sdm));
            }
          }
          iw_preps.push_back(std::move(pr));
          continue;
        }

        // q = 0 insulator: head/wings, fused dRPA hw, folded dM_bar (for all k1, k2 body), plus diagonal k1==k2 head modes!
        const double thw0 = isdf_now_s(dev, prof);
        QScalar* d_U_red = (r_B > 0) ? ar.alloc<QScalar>(rb2) : nullptr;
        if (r_B > 0) dev.upload(d_U_red, U_iw, static_cast<std::size_t>(rb2) * sizeof(QScalar));
        QScalar* d_H = ar.alloc<QScalar>(9);
        QScalar* d_W = (r_B > 0) ? ar.alloc<QScalar>(static_cast<i64>(r_B) * 3) : nullptr;
        build_q0_head_wings<T>(dev, ctx, rep, d_B_Z, r_B, w2, d_H, d_W);

        std::array<QScalar, 9> h_H{};
        dev.download(h_H.data(), d_H, 9 * sizeof(QScalar));
        for (int r = 0; r < 3; ++r) {
          for (int c = r; c < 3; ++c) {
            const QScalar avg = q_scale(h_H[c * 3 + r] + q_conj(h_H[r * 3 + c]), 0.5);
            h_H[c * 3 + r] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : avg;
            h_H[r * 3 + c] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : q_conj(avg);
          }
        }
        std::vector<QScalar> h_W_hat(static_cast<std::size_t>(r_B) * 3, q_zero<QScalar>());
        if (r_B > 0) {
          QScalar* d_W_hat = ar.alloc<QScalar>(static_cast<i64>(r_B) * 3);
          gemm_batched(dev, trans_H, 'N', r_B, 3, r_B, qone, d_U_red, r_B, 0, d_W, r_B, 0, qzero, d_W_hat, r_B, 0, 1);
          dev.download(h_W_hat.data(), d_W_hat, h_W_hat.size() * sizeof(QScalar));
        }

        // Fused dRPA head + wings
        {
          double H_re[3][3], A_re[3][3];
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
              H_re[r][c] = q_real(h_H[c * 3 + r]);
              double l_rc = 0.0;
              for (int g = 0; g < r_B; ++g) {
                const double inv_d = 1.0 / (1.0 + std::max(0.0, evals_iw[g]));
                l_rc += q_re_conj_mul(h_W_hat[static_cast<std::size_t>(r) * r_B + g],
                                      h_W_hat[static_cast<std::size_t>(c) * r_B + g]) * inv_d;
              }
              A_re[r][c] = H_re[r][c] - l_rc;
            }
          }
          double hw_avg = 0.0;
          for (const auto& dir : kLebedev26) {
            const double qv[3] = {dir.x, dir.y, dir.z};
            double qAq = 0.0, qHq = 0.0;
            for (int r = 0; r < 3; ++r)
              for (int c = 0; c < 3; ++c) {
                const double p = qv[r] * qv[c];
                qAq += p * A_re[r][c];
                qHq += p * H_re[r][c];
              }
            const double xA = std::max(0.0, qAq);
            const double xH = std::max(0.0, qHq);
            hw_avg += dir.w * (log1p_minus_x(xA) + (xA - xH));
          }
          stats.drpa_head_wings += orb.q_weight * ctx.w_omegas[iw] * hw_avg;
        }

        // Body red factor for diagonal k1 == k2 (1/3) K_head_iso
        pr.rb_body = rb;
        if (rb > 0) {
          pr.h_L_body_red.resize(static_cast<std::size_t>(r_B) * rb);
          for (int c = 0; c < rb; ++c) {
            const double sdm = std::sqrt(delta_mx(evals_iw[first + c], ctx.mode));
            const QScalar* u_col = U_iw + static_cast<std::size_t>(first + c) * r_B;
            T* dst_col = pr.h_L_body_red.data() + static_cast<std::size_t>(c) * r_B;
            for (int p = 0; p < r_B; ++p) dst_col[p] = IsdfTraits<T>::from_q(q_scale(u_col[p], sdm));
          }
        }

        std::vector<double> h_ev_vec(evals_iw, evals_iw + r_B);
        std::vector<QScalar> h_F_body_hat;
        build_ed_perturbation<QScalar>(r_B, ctx.mode, tol_E, h_ev_vec, h_H, h_W_hat,
                                       pr.r_E, pr.off_E, pr.h_F_head, h_F_body_hat, pr.h_s_E);
        pr.R_E_tot = static_cast<int>(pr.h_s_E.size());
        QScalar* d_F_red_q = (pr.R_E_tot > 0 && r_B > 0) ? ar.alloc<QScalar>(static_cast<i64>(r_B) * pr.R_E_tot) : nullptr;
        if (pr.R_E_tot > 0 && r_B > 0) {
          QScalar* d_Fh = ar.alloc<QScalar>(static_cast<i64>(r_B) * pr.R_E_tot);
          dev.upload(d_Fh, h_F_body_hat.data(), h_F_body_hat.size() * sizeof(QScalar));
          gemm_batched(dev, 'N', 'N', r_B, pr.R_E_tot, r_B, qone, d_U_red, r_B, 0, d_Fh, r_B, 0, qzero, d_F_red_q, r_B, 0, 1);
          std::vector<QScalar> h_Fr_q(static_cast<std::size_t>(r_B) * pr.R_E_tot);
          dev.download(h_Fr_q.data(), d_F_red_q, h_Fr_q.size() * sizeof(QScalar));
          pr.h_F_red.resize(h_Fr_q.size());
          for (std::size_t idx = 0; idx < h_Fr_q.size(); ++idx) pr.h_F_red[idx] = IsdfTraits<T>::from_q(h_Fr_q[idx]);
        }

        // Folded (3 + r_B) x (3 + r_B) Delta M_bar -> host OpenMP eigensolve
        const i64 mat_elems = static_cast<i64>(nrows_q) * nrows_q;
        QScalar* d_dM_bar = ar.alloc_zero<QScalar>(mat_elems);
        if (r_B > 0) {
          int first_ex = r_B;
          for (int c = 0; c < r_B; ++c) {
            if (delta_mx(evals_iw[c], ctx.mode) > 1.0e-15) {
              first_ex = c;
              break;
            }
          }
          const int r_ex = r_B - first_ex;
          if (r_ex > 0) {
            ArenaScope mb_sc(ar);
            std::vector<double> h_sdm(r_ex);
            for (int c = 0; c < r_ex; ++c) h_sdm[c] = std::sqrt(delta_mx(evals_iw[first_ex + c], ctx.mode));
            double* d_sdm = ar.alloc<double>(r_ex);
            dev.upload(d_sdm, h_sdm.data(), h_sdm.size() * sizeof(double));
            QScalar* d_Ltmp = ar.alloc<QScalar>(static_cast<i64>(r_B) * r_ex);
            const QScalar* U_src = d_U_red + static_cast<i64>(first_ex) * r_B;
            parallel_for(dev, static_cast<i64>(r_B) * r_ex, [=] __device__(i64 t) {
              d_Ltmp[t] = q_scale(U_src[t], d_sdm[t / r_B]);
            });
            QScalar* d_Mb = ar.alloc<QScalar>(rb2);
            gemm_batched(dev, 'N', trans_H, r_B, r_B, r_ex, qone, d_Ltmp, r_B, 0, d_Ltmp, r_B, 0, qzero, d_Mb, r_B, 0, 1);
            parallel_for(dev, rb2, [=] __device__(i64 t) {
              const i64 r = t % r_B;
              const i64 c = t / r_B;
              d_dM_bar[(c + 3) * nrows_q + (r + 3)] = d_Mb[t];
            });
          }
        }
        if (pr.R_E_tot > 0) {
          ArenaScope pf_sc(ar);
          std::vector<double> h_col_qv(static_cast<std::size_t>(pr.R_E_tot) * 4);
          for (int d = 0; d < 13; ++d) {
            const int off = pr.off_E[d], re = pr.r_E[d];
            for (int j = 0; j < re; ++j) {
              const int col = off + j;
              h_col_qv[4 * col + 0] = kLebedev26[d].x;
              h_col_qv[4 * col + 1] = kLebedev26[d].y;
              h_col_qv[4 * col + 2] = kLebedev26[d].z;
              h_col_qv[4 * col + 3] = kLebedev26[d].w * pr.h_s_E[col];
            }
          }
          double* d_col_qv = ar.alloc<double>(static_cast<i64>(pr.R_E_tot) * 4);
          QScalar* d_fhead = ar.alloc<QScalar>(pr.R_E_tot);
          dev.upload(d_col_qv, h_col_qv.data(), h_col_qv.size() * sizeof(double));
          dev.upload(d_fhead, pr.h_F_head.data(), pr.h_F_head.size() * sizeof(QScalar));
          QScalar* d_PF = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * pr.R_E_tot);
          QScalar* d_PF_w = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * pr.R_E_tot);
          parallel_for(dev, static_cast<i64>(nrows_q) * pr.R_E_tot, [=] __device__(i64 t) {
            const i64 r = t % nrows_q;
            const i64 col = t / nrows_q;
            const QScalar v = (r < 3) ? q_scale(d_fhead[col], d_col_qv[4 * col + r])
                                      : d_F_red_q[col * r_B + (r - 3)];
            d_PF[t] = v;
            d_PF_w[t] = q_scale(v, d_col_qv[4 * col + 3]);
          });
          gemm_batched(dev, 'N', trans_H, nrows_q, nrows_q, pr.R_E_tot, qone,
                       d_PF_w, nrows_q, 0, d_PF, nrows_q, 0, qone, d_dM_bar, nrows_q, 0, 1);
        }
        std::vector<QScalar> h_dM_bar(static_cast<std::size_t>(mat_elems));
        std::vector<double> h_evals_b(nrows_q, 0.0);
        dev.download(h_dM_bar.data(), d_dM_bar, h_dM_bar.size() * sizeof(QScalar));
        eigendecompose_batch_host<QScalar>(dev, nrows_q, 1, h_dM_bar.data(), h_evals_b.data());

        int first_b = nrows_q;
        for (int c = 0; c < nrows_q; ++c) {
          const double lam = h_evals_b[c];
          if ((ctx.lr_tol > 0.0 && lam > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && lam > 0.0)) {
            first_b = c;
            break;
          }
        }
        const int rm = nrows_q - first_b;
        stats.rank_sum += rm;
        stats.rank_cnt += 1;
        pr.rk_main = rm;
        if (rm > 0) {
          pr.h_L_main_head.resize(static_cast<std::size_t>(rm) * 3);
          if (r_B > 0) pr.h_L_main_red.resize(static_cast<std::size_t>(r_B) * rm);
          for (int col = 0; col < rm; ++col) {
            const double sdm = std::sqrt(std::max(0.0, h_evals_b[first_b + col]));
            const QScalar* u_col = h_dM_bar.data() + static_cast<std::size_t>(first_b + col) * nrows_q;
            for (int c = 0; c < 3; ++c) pr.h_L_main_head[static_cast<std::size_t>(col) * 3 + c] = q_scale(u_col[c], sdm);
            for (int g = 0; g < r_B; ++g)
              pr.h_L_main_red[static_cast<std::size_t>(col) * r_B + g] = IsdfTraits<T>::from_q(q_scale(u_col[g + 3], sdm));
          }
        }
        stats.t_hw += (isdf_now_s(dev, prof) - thw0);
        iw_preps.push_back(std::move(pr));
      }

      eval_bloch_mo_fast<T>(dev, tc_mode, ctx, rep, q_idx, kplus, kminus,
                            d_B_Z_t, r_B, do_hw_q, orb.q_weight, iw_rank, iw_preps,
                            d_acc, stats.t_ex2, stats.t_ho_contract, prof);

      double h_acc[2] = {0.0, 0.0};
      dev.download(h_acc, d_acc, 2 * sizeof(double));
      stats.ex2 = h_acc[0];
      stats.ho = h_acc[1];
      return stats;
    }
  }

  // =========================================================================
  // Piece 1 (Path 4B & use_direct_omega): EX2
  // =========================================================================
  double t_mark = isdf_now_s(dev, prof);
  if (ctx.use_direct_omega) {
    // Machine-precision exact EX2 on small nk == 1 systems (including 1-e H-atom!)
    if (iw_rank == 0) {
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        if (nov == 0) continue;
        ArenaScope ex_sc(ar);
        QScalar* d_D = nullptr;
        QScalar* d_K = nullptr;
        if (r_B > 0) {
          QScalar* d_C_ov = ar.alloc<QScalar>(static_cast<i64>(nmu) * nov);
          const QScalar* po = rep.psi_o_q[sp];
          const QScalar* pv = rep.psi_v_q[sp];
          parallel_for(dev, static_cast<i64>(nmu) * nov, [=] __device__(i64 t) {
            const i64 col = t / nmu;
            const i64 mu = t - col * nmu;
            const int i = static_cast<int>(col / nv);
            const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
            d_C_ov[t] = q_conj_mul(po[mu + static_cast<i64>(i) * nmu], pv[mu + static_cast<i64>(a) * nmu]);
          });
          QScalar* d_A = ar.alloc<QScalar>(static_cast<i64>(r_B) * nov);
          gemm_batched(dev, 'N', 'N', r_B, static_cast<int>(nov), nmu, qone,
                       d_B_Z, r_B, 0, d_C_ov, nmu, 0, qzero, d_A, r_B, 0, 1);
          QScalar* d_B = d_A;
          if constexpr (!is_real) {
            parallel_for(dev, static_cast<i64>(nmu) * nov, [=] __device__(i64 t) {
              const i64 col = t / nmu;
              const i64 mu = t - col * nmu;
              const int i = static_cast<int>(col / nv);
              const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
              d_C_ov[t] = q_conj_mul(pv[mu + static_cast<i64>(a) * nmu], po[mu + static_cast<i64>(i) * nmu]);
            });
            d_B = ar.alloc<QScalar>(static_cast<i64>(r_B) * nov);
            gemm_batched(dev, 'N', 'N', r_B, static_cast<int>(nov), nmu, qone,
                         d_B_Z, r_B, 0, d_C_ov, nmu, 0, qzero, d_B, r_B, 0, 1);
          }
          d_D = ar.alloc<QScalar>(nov * nov);
          d_K = ar.alloc<QScalar>(nov * nov);
          gemm_batched(dev, trans_H, 'N', static_cast<int>(nov), static_cast<int>(nov), r_B, qone,
                       d_B, r_B, 0, d_A, r_B, 0, qzero, d_D, static_cast<int>(nov), 0, 1);
          gemm_batched(dev, trans_H, 'N', static_cast<int>(nov), static_cast<int>(nov), r_B, qone,
                       d_A, r_B, 0, d_B, r_B, 0, qzero, d_K, static_cast<int>(nov), 0, 1);
        }
        const i64 tot = nov * nov;
        const int blocks = static_cast<int>(std::min<i64>(512, (tot + 127) / 128));
        isdf_exact_ex2_small_kernel<QScalar><<<blocks, 128, 0, dev.stream()>>>(
            d_D, d_K, rep.sp[sp].head_plus, rep.sp[sp].head_minus, rep.d_qvec, do_hw_q,
            rep.sp[sp].eo, rep.sp[sp].fo, rep.sp[sp].ev, rep.sp[sp].fv,
            no, nv, 0.5 * ctx.g_s * orb.q_weight, d_acc + 0);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  } else {
    // Hoisted Minimax Laplace EX2: build L_Z [nmu x r_Z] = B_Z[first_z..r_B)^H, contract ALL my_taus in ONE hoisted pass!
    ArenaScope ex2_sc(ar);
    T* d_LZ = nullptr;
    if (r_Z > 0) {
      d_LZ = ar.alloc<T>(static_cast<i64>(nmu) * r_Z);
      parallel_for(dev, static_cast<i64>(nmu) * r_Z, [=] __device__(i64 t) {
        const i64 mu = t % nmu;
        const i64 c = t / nmu;
        d_LZ[t] = IsdfTraits<T>::from_q(q_conj(d_B_Z[(first_z + c) + mu * r_B]));
      });
    }
    double* d_ones_z = (r_Z > 0) ? ar.alloc<double>(r_Z) : nullptr;
    if (r_Z > 0) parallel_for(dev, r_Z, [=] __device__(i64 i) { d_ones_z[i] = 1.0; });

    QScalar* d_eye3 = nullptr;
    double* d_w_third3 = nullptr;
    if (do_hw_q) {
      std::vector<QScalar> h_e3(9, q_zero<QScalar>());
      h_e3[0] = h_e3[4] = h_e3[8] = q_one<QScalar>();
      d_eye3 = ar.alloc<QScalar>(9);
      dev.upload(d_eye3, h_e3.data(), 9 * sizeof(QScalar));
      std::vector<double> h_w3(3, 1.0 / 3.0);
      d_w_third3 = ar.alloc<double>(3);
      dev.upload(d_w_third3, h_w3.data(), 3 * sizeof(double));
    }

    std::vector<double> taus_sub, prefs_sub;
    for (int t = iw_rank; t < ctx.ntau; t += iw_ranks) {
      taus_sub.push_back(ctx.taus[t]);
      prefs_sub.push_back(0.5 * ctx.g_s * orb.q_weight * ctx.w_taus[t]);
    }
    if (!taus_sub.empty()) {
      const bool add_p0_ex2_head = ctx.do_hw;
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
        if (r_Z > 0) {
          contract_modes_engine_multi<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                         r_Z, d_LZ, nullptr, d_ones_z,
                                         /*is_laplace=*/true, taus_sub, prefs_sub,
                                         add_p0_ex2_head, prefs_sub, d_acc + 0);
        }
        if (do_hw_q) {
          contract_modes_engine_multi<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                         3, nullptr, d_eye3, d_w_third3,
                                         /*is_laplace=*/true, taus_sub, prefs_sub,
                                         /*add_p0_khead=*/false, prefs_sub, d_acc + 0);
          for (std::size_t ip = 0; ip < taus_sub.size(); ++ip) {
            add_ex2_head_head_laplace_allk<T>(dev, tc_mode, ctx, rep, sp, taus_sub[ip], prefs_sub[ip], d_acc + 0);
          }
        }
      }
    }
  }
  if (prof) {
    const double t1 = isdf_now_s(dev, prof);
    stats.t_ex2 += (t1 - t_mark);
    t_mark = t1;
  }

  // =========================================================================
  // Piece 2 (Path 4B & use_direct_omega): HO + Fused dRPA
  // =========================================================================
  const int nrows_q = (do_hw_q ? 3 : 0) + r_B;
  const double tol_E = (ctx.lr_tol > 0.0) ? std::min(ctx.lr_tol, 1.0e-10) : 1.0e-15;

  for (int li = 0; li < n_my_iw; ++li) {
    ArenaScope wsc(ar);
    const int iw = my_iws[li];
    const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
    const double ho_pref = -ctx.g_s * orb.q_weight * ctx.w_omegas[iw];
    const double* evals_iw = (r_B > 0) ? (h_evals_batch.data() + static_cast<std::size_t>(li) * r_B) : nullptr;
    const QScalar* U_iw = (r_B > 0) ? (h_Q_batch.data() + static_cast<std::size_t>(li) * rb2) : nullptr;

    // Fused dRPA body
    if (r_B > 0) {
      double body_tr = 0.0;
      for (int c = 0; c < r_B; ++c) body_tr += log1p_minus_x(evals_iw[c]);
      stats.drpa_body += orb.q_weight * ctx.w_omegas[iw] * body_tr;
    }

    int first = r_B;
    for (int c = 0; c < r_B; ++c) {
      const double dm = delta_mx(evals_iw[c], ctx.mode);
      if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
        first = c;
        break;
      }
    }
    const int rb = r_B - first;
    if (!need_offdiag) {
      stats.rank_sum += rb;
      stats.rank_cnt += 1;
    }

    QScalar* d_U_red = (r_B > 0) ? ar.alloc<QScalar>(rb2) : nullptr;
    if (r_B > 0) dev.upload(d_U_red, U_iw, static_cast<std::size_t>(rb2) * sizeof(QScalar));

    // Build ISDF-projected body factor L_tilde_body = B_Z^H * L_body_red [nmu x rb]
    T* d_Lt_body = (rb > 0 && r_B > 0) ? ar.alloc<T>(static_cast<i64>(nmu) * rb) : nullptr;
    double* d_ones_b = (rb > 0 && r_B > 0) ? ar.alloc<double>(rb) : nullptr;
    if (rb > 0 && r_B > 0) {
      ArenaScope lb_sc(ar);
      std::vector<double> h_sdm(rb);
      for (int c = 0; c < rb; ++c) h_sdm[c] = std::sqrt(delta_mx(evals_iw[first + c], ctx.mode));
      double* d_sdm = ar.alloc<double>(rb);
      dev.upload(d_sdm, h_sdm.data(), h_sdm.size() * sizeof(double));
      QScalar* d_Lb_q = ar.alloc<QScalar>(static_cast<i64>(r_B) * rb);
      const QScalar* U_src = d_U_red + static_cast<i64>(first) * r_B;
      parallel_for(dev, static_cast<i64>(r_B) * rb, [=] __device__(i64 t) {
        d_Lb_q[t] = q_scale(U_src[t], d_sdm[t / r_B]);
      });
      QScalar* d_Lt_q = ar.alloc<QScalar>(static_cast<i64>(nmu) * rb);
      gemm_batched(dev, trans_H, 'N', nmu, rb, r_B, qone,
                   d_B_Z, r_B, 0, d_Lb_q, r_B, 0, qzero, d_Lt_q, nmu, 0, 1);
      parallel_for(dev, static_cast<i64>(nmu) * rb, [=] __device__(i64 t) {
        d_Lt_body[t] = IsdfTraits<T>::from_q(d_Lt_q[t]);
      });
      parallel_for(dev, rb, [=] __device__(i64 i) { d_ones_b[i] = 1.0; });
    }

    if (!do_hw_q) {
      const double th0 = isdf_now_s(dev, prof);
      if (rb > 0) {
        for (int sp = 0; sp < ctx.nspin; ++sp) {
          if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   rb, d_Lt_body, nullptr, d_ones_b,
                                   /*is_laplace=*/false, w2, ho_pref,
                                   /*add_p0_khead=*/ctx.do_hw, ho_pref, d_acc + 1);
        }
      }
      stats.t_ho_contract += (isdf_now_s(dev, prof) - th0);
      continue;
    }

    // --- q = 0 insulator with exact 13-direction Lebedev head & wings (in reduced r_B space!) ---
    const double thw0 = isdf_now_s(dev, prof);
    QScalar* d_H = ar.alloc<QScalar>(9);
    QScalar* d_W = (r_B > 0) ? ar.alloc<QScalar>(static_cast<i64>(r_B) * 3) : nullptr;
    build_q0_head_wings<T>(dev, ctx, rep, d_B_Z, r_B, w2, d_H, d_W);

    std::array<QScalar, 9> h_H{};
    dev.download(h_H.data(), d_H, 9 * sizeof(QScalar));
    for (int r = 0; r < 3; ++r) {
      for (int c = r; c < 3; ++c) {
        const QScalar avg = q_scale(h_H[c * 3 + r] + q_conj(h_H[r * 3 + c]), 0.5);
        h_H[c * 3 + r] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : avg;
        h_H[r * 3 + c] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : q_conj(avg);
      }
    }

    std::vector<QScalar> h_W_hat(static_cast<std::size_t>(r_B) * 3, q_zero<QScalar>());
    if (r_B > 0) {
      ArenaScope wh_sc(ar);
      QScalar* d_W_hat = ar.alloc<QScalar>(static_cast<i64>(r_B) * 3);
      gemm_batched(dev, trans_H, 'N', r_B, 3, r_B, qone,
                   d_U_red, r_B, 0, d_W, r_B, 0, qzero, d_W_hat, r_B, 0, 1);
      dev.download(h_W_hat.data(), d_W_hat, h_W_hat.size() * sizeof(QScalar));
    }

    // Fused dRPA head + wings (13-dir Lebedev)
    {
      double H_re[3][3], A_re[3][3];
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          H_re[r][c] = q_real(h_H[c * 3 + r]);
          double l_rc = 0.0;
          for (int g = 0; g < r_B; ++g) {
            const double inv_d = 1.0 / (1.0 + std::max(0.0, evals_iw[g]));
            l_rc += q_re_conj_mul(h_W_hat[static_cast<std::size_t>(r) * r_B + g],
                                  h_W_hat[static_cast<std::size_t>(c) * r_B + g]) * inv_d;
          }
          A_re[r][c] = H_re[r][c] - l_rc;
        }
      }
      double hw_avg = 0.0;
      for (const auto& dir : kLebedev26) {
        const double qv[3] = {dir.x, dir.y, dir.z};
        double qAq = 0.0, qHq = 0.0;
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            const double p = qv[r] * qv[c];
            qAq += p * A_re[r][c];
            qHq += p * H_re[r][c];
          }
        const double xA = std::max(0.0, qAq);
        const double xH = std::max(0.0, qHq);
        hw_avg += dir.w * (log1p_minus_x(xA) + (xA - xH));
      }
      stats.drpa_head_wings += orb.q_weight * ctx.w_omegas[iw] * hw_avg;
    }

    std::vector<double> h_ev_vec(evals_iw, evals_iw + r_B);
    std::array<int, 13> r_E{}, off_E{};
    std::vector<QScalar> h_F_head, h_F_body_hat;
    std::vector<double> h_s_E;
    build_ed_perturbation<QScalar>(r_B, ctx.mode, tol_E, h_ev_vec, h_H, h_W_hat,
                                   r_E, off_E, h_F_head, h_F_body_hat, h_s_E);

    const int R_E_tot = static_cast<int>(h_s_E.size());
    QScalar* d_F_red_q = (R_E_tot > 0 && r_B > 0) ? ar.alloc<QScalar>(static_cast<i64>(r_B) * R_E_tot) : nullptr;
    std::vector<T> h_Ft_body;
    if (R_E_tot > 0 && r_B > 0) {
      ArenaScope fb_sc(ar);
      QScalar* d_F_hat = ar.alloc<QScalar>(static_cast<i64>(r_B) * R_E_tot);
      dev.upload(d_F_hat, h_F_body_hat.data(), h_F_body_hat.size() * sizeof(QScalar));
      gemm_batched(dev, 'N', 'N', r_B, R_E_tot, r_B, qone,
                   d_U_red, r_B, 0, d_F_hat, r_B, 0, qzero, d_F_red_q, r_B, 0, 1);
      QScalar* d_Ft_q = ar.alloc<QScalar>(static_cast<i64>(nmu) * R_E_tot);
      gemm_batched(dev, trans_H, 'N', nmu, R_E_tot, r_B, qone,
                   d_B_Z, r_B, 0, d_F_red_q, r_B, 0, qzero, d_Ft_q, nmu, 0, 1);
      T* d_Ft_t = ar.alloc<T>(static_cast<i64>(nmu) * R_E_tot);
      parallel_for(dev, static_cast<i64>(nmu) * R_E_tot, [=] __device__(i64 t) {
        d_Ft_t[t] = IsdfTraits<T>::from_q(d_Ft_q[t]);
      });
      h_Ft_body.resize(static_cast<std::size_t>(nmu) * R_E_tot);
      dev.download(h_Ft_body.data(), d_Ft_t, h_Ft_body.size() * sizeof(T));
    }

    if (!need_offdiag) {
      stats.t_hw += (isdf_now_s(dev, prof) - thw0);
      const double th0 = isdf_now_s(dev, prof);
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
        if (rb > 0) {
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   rb, d_Lt_body, nullptr, d_ones_b,
                                   /*is_laplace=*/false, w2, ho_pref,
                                   /*add_p0_khead=*/true, ho_pref, d_acc + 1);
        }
        if (R_E_tot > 0) {
          add_ho_ed_coupled_allk<T>(dev, ctx, rep, sp, w2, ho_pref, r_E, off_E,
                                    h_F_head, h_Ft_body, h_s_E, /*include_kbody=*/true, d_acc + 1);
        }
      }
      stats.t_ho_contract += (isdf_now_s(dev, prof) - th0);
    } else {
      // nk > 1, q = 0 insulator: folded (3 + r_B) x (3 + r_B) Delta M_bar -> host OpenMP eigensolve!
      ArenaScope m_sc(ar);
      const i64 mat_elems = static_cast<i64>(nrows_q) * nrows_q;
      QScalar* d_dM_bar = ar.alloc_zero<QScalar>(mat_elems);
      if (r_B > 0) {
        int first_ex = r_B;
        for (int c = 0; c < r_B; ++c) {
          if (delta_mx(evals_iw[c], ctx.mode) > 1.0e-15) {
            first_ex = c;
            break;
          }
        }
        const int r_ex = r_B - first_ex;
        if (r_ex > 0) {
          ArenaScope mb_sc(ar);
          std::vector<double> h_sdm(r_ex);
          for (int c = 0; c < r_ex; ++c) h_sdm[c] = std::sqrt(delta_mx(evals_iw[first_ex + c], ctx.mode));
          double* d_sdm = ar.alloc<double>(r_ex);
          dev.upload(d_sdm, h_sdm.data(), h_sdm.size() * sizeof(double));
          QScalar* d_Ltmp = ar.alloc<QScalar>(static_cast<i64>(r_B) * r_ex);
          const QScalar* U_src = d_U_red + static_cast<i64>(first_ex) * r_B;
          parallel_for(dev, static_cast<i64>(r_B) * r_ex, [=] __device__(i64 t) {
            d_Ltmp[t] = q_scale(U_src[t], d_sdm[t / r_B]);
          });
          QScalar* d_Mb = ar.alloc<QScalar>(rb2);
          gemm_batched(dev, 'N', trans_H, r_B, r_B, r_ex, qone,
                       d_Ltmp, r_B, 0, d_Ltmp, r_B, 0, qzero, d_Mb, r_B, 0, 1);
          parallel_for(dev, rb2, [=] __device__(i64 t) {
            const i64 r = t % r_B;
            const i64 c = t / r_B;
            d_dM_bar[(c + 3) * nrows_q + (r + 3)] = d_Mb[t];
          });
        }
      }
      if (R_E_tot > 0) {
        ArenaScope pf_sc(ar);
        std::vector<double> h_col_qv(static_cast<std::size_t>(R_E_tot) * 4);
        for (int d = 0; d < 13; ++d) {
          const int off = off_E[d];
          const int re = r_E[d];
          for (int j = 0; j < re; ++j) {
            const int col = off + j;
            h_col_qv[4 * col + 0] = kLebedev26[d].x;
            h_col_qv[4 * col + 1] = kLebedev26[d].y;
            h_col_qv[4 * col + 2] = kLebedev26[d].z;
            h_col_qv[4 * col + 3] = kLebedev26[d].w * h_s_E[col];
          }
        }
        double* d_col_qv = ar.alloc<double>(static_cast<i64>(R_E_tot) * 4);
        QScalar* d_fhead = ar.alloc<QScalar>(R_E_tot);
        dev.upload(d_col_qv, h_col_qv.data(), h_col_qv.size() * sizeof(double));
        dev.upload(d_fhead, h_F_head.data(), h_F_head.size() * sizeof(QScalar));
        QScalar* d_PF = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * R_E_tot);
        QScalar* d_PF_w = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * R_E_tot);
        parallel_for(dev, static_cast<i64>(nrows_q) * R_E_tot, [=] __device__(i64 t) {
          const i64 r = t % nrows_q;
          const i64 col = t / nrows_q;
          const QScalar v = (r < 3) ? q_scale(d_fhead[col], d_col_qv[4 * col + r])
                                    : d_F_red_q[col * r_B + (r - 3)];
          d_PF[t] = v;
          d_PF_w[t] = q_scale(v, d_col_qv[4 * col + 3]);
        });
        gemm_batched(dev, 'N', trans_H, nrows_q, nrows_q, R_E_tot, qone,
                     d_PF_w, nrows_q, 0, d_PF, nrows_q, 0, qone, d_dM_bar, nrows_q, 0, 1);
      }

      std::vector<QScalar> h_dM_bar(static_cast<std::size_t>(mat_elems));
      std::vector<double> h_evals_b(nrows_q, 0.0);
      dev.download(h_dM_bar.data(), d_dM_bar, h_dM_bar.size() * sizeof(QScalar));
      eigendecompose_batch_host<QScalar>(dev, nrows_q, 1, h_dM_bar.data(), h_evals_b.data());
      dev.upload(d_dM_bar, h_dM_bar.data(), h_dM_bar.size() * sizeof(QScalar));

      int first_b = nrows_q;
      for (int c = 0; c < nrows_q; ++c) {
        const double lam = h_evals_b[c];
        if ((ctx.lr_tol > 0.0 && lam > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && lam > 0.0)) {
          first_b = c;
          break;
        }
      }
      const int rm = nrows_q - first_b;
      stats.rank_sum += rm;
      stats.rank_cnt += 1;

      if (rm > 0) {
        std::vector<double> h_sdm(rm);
        for (int c = 0; c < rm; ++c) h_sdm[c] = std::sqrt(std::max(0.0, h_evals_b[first_b + c]));
        double* d_sdm = ar.alloc<double>(rm);
        dev.upload(d_sdm, h_sdm.data(), h_sdm.size() * sizeof(double));
        QScalar* d_Lm_head = ar.alloc<QScalar>(static_cast<i64>(rm) * 3);
        const QScalar* U_src = d_dM_bar + static_cast<i64>(first_b) * nrows_q;
        parallel_for(dev, static_cast<i64>(rm) * 3, [=] __device__(i64 t) {
          const i64 c = t % 3;
          const i64 col = t / 3;
          d_Lm_head[t] = q_scale(U_src[col * nrows_q + c], d_sdm[col]);
        });
        T* d_Lt_main = nullptr;
        if (r_B > 0) {
          QScalar* d_Lm_red = ar.alloc<QScalar>(static_cast<i64>(r_B) * rm);
          parallel_for(dev, static_cast<i64>(r_B) * rm, [=] __device__(i64 t) {
            const i64 g = t % r_B;
            const i64 col = t / r_B;
            d_Lm_red[t] = q_scale(U_src[col * nrows_q + (g + 3)], d_sdm[col]);
          });
          QScalar* d_Lt_q = ar.alloc<QScalar>(static_cast<i64>(nmu) * rm);
          gemm_batched(dev, trans_H, 'N', nmu, rm, r_B, qone,
                       d_B_Z, r_B, 0, d_Lm_red, r_B, 0, qzero, d_Lt_q, nmu, 0, 1);
          d_Lt_main = ar.alloc<T>(static_cast<i64>(nmu) * rm);
          parallel_for(dev, static_cast<i64>(nmu) * rm, [=] __device__(i64 t) {
            d_Lt_main[t] = IsdfTraits<T>::from_q(d_Lt_q[t]);
          });
        }
        double* d_ones_m = ar.alloc<double>(rm);
        parallel_for(dev, rm, [=] __device__(i64 i) { d_ones_m[i] = 1.0; });
        stats.t_hw += (isdf_now_s(dev, prof) - thw0);
        const double th0 = isdf_now_s(dev, prof);

        for (int sp = 0; sp < ctx.nspin; ++sp) {
          if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   rm, d_Lt_main, d_Lm_head, d_ones_m,
                                   /*is_laplace=*/false, w2, ho_pref,
                                   /*add_p0_khead=*/false, 0.0, d_acc + 1);
        }
        stats.t_ho_contract += (isdf_now_s(dev, prof) - th0);
      } else {
        stats.t_hw += (isdf_now_s(dev, prof) - thw0);
      }

      // 2) Batched diagonal k1 == k2 head terms across ALL nk: DW_body * (1/3) K_head_iso + sum_d w_d dDW_{E,d} * K_{head,d}
      const double thk0 = isdf_now_s(dev, prof);
      const T tone = IsdfTraits<T>::one();
      const T tzero = IsdfTraits<T>::zero();
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        const i64 oo = static_cast<i64>(no) * no;
        if (nov == 0) continue;
        if (rb > 0 && d_Lt_body != nullptr) {
          ArenaScope bk_sc(ar);
          const i64 m_no = static_cast<i64>(nmu) * no;
          const i64 m_nv = static_cast<i64>(nmu) * nv;
          const std::size_t av_kh = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
          const std::size_t per_r = static_cast<std::size_t>(nk) *
                                    (static_cast<std::size_t>(std::max(m_no, m_nv)) +
                                     3ULL * static_cast<std::size_t>(nov) +
                                     2ULL * static_cast<std::size_t>(oo)) * sizeof(T);
          const int b_r = std::min(rb, std::max(1, std::min(32, static_cast<int>(std::min<std::size_t>(64ULL << 20, av_kh / 3) / std::max<std::size_t>(1, per_r)))));
          T* d_LP = ar.alloc<T>(static_cast<i64>(nk) * b_r * std::max(m_no, m_nv));
          T* d_W1 = ar.alloc<T>(static_cast<i64>(nk) * b_r * nov);
          T* d_Btmp = ar.alloc<T>(static_cast<i64>(nk) * b_r * nov);
          T* d_W2 = ar.alloc<T>(static_cast<i64>(nk) * b_r * nov);
          T* d_ha = ar.alloc<T>(static_cast<i64>(nk) * nov);
          T* d_hb_conj = ar.alloc<T>(static_cast<i64>(nk) * nov);
          T* d_U1 = ar.alloc<T>(static_cast<i64>(nk) * b_r * oo);
          T* d_U2 = ar.alloc<T>(static_cast<i64>(nk) * b_r * oo);
          const double* eo = rep.sp[sp].eo;
          const double* fo = rep.sp[sp].fo;
          const double* ev = rep.sp[sp].ev;
          const double* fv = rep.sp[sp].fv;
          const T* po = rep.psi_o_t[sp];
          const T* pv = rep.psi_v_t[sp];
          const QScalar* hp = rep.sp[sp].head_plus;
          const QScalar* hm = rep.sp[sp].head_minus;

          for (int r0 = 0; r0 < rb; r0 += b_r) {
            const int br = std::min(b_r, rb - r0);
            const T* Lt = d_Lt_body + static_cast<i64>(r0) * nmu;
            const i64 br_no = static_cast<i64>(br) * no;
            const i64 br_nv = static_cast<i64>(br) * nv;
            const i64 br_nov = static_cast<i64>(br) * nov;
            const i64 br_oo = static_cast<i64>(br) * oo;
            const i64 br_mno = static_cast<i64>(br) * m_no;
            const i64 br_mnv = static_cast<i64>(br) * m_nv;

            parallel_for(dev, static_cast<i64>(nk) * br_mno, [=] __device__(i64 t) {
              const i64 k = t / br_mno;
              const i64 rem = t - k * br_mno;
              const i64 r = rem / m_no;
              const i64 rem2 = rem - r * m_no;
              const i64 mu = rem2 % nmu;
              d_LP[t] = IsdfTraits<T>::mul_v(Lt[r * nmu + mu], po[k * m_no + rem2]);
            });
            isdf_body_gemm<T>(dev, tc_mode, trans_H, 'N', static_cast<int>(br_no), nv, nmu, tone,
                              d_LP, nmu, br_mno, pv, nmu, m_nv, tzero, d_W1, static_cast<int>(br_no), br_nov, nk);

            parallel_for(dev, static_cast<i64>(nk) * br_mnv, [=] __device__(i64 t) {
              const i64 k = t / br_mnv;
              const i64 rem = t - k * br_mnv;
              const i64 r = rem / m_nv;
              const i64 rem2 = rem - r * m_nv;
              const i64 mu = rem2 % nmu;
              d_LP[t] = IsdfTraits<T>::mul_v(Lt[r * nmu + mu], pv[k * m_nv + rem2]);
            });
            isdf_body_gemm<T>(dev, tc_mode, 'C', 'N', static_cast<int>(br_nv), no, nmu, tone,
                              d_LP, nmu, br_mnv, po, nmu, m_no, tzero, d_Btmp, static_cast<int>(br_nv), br_nov, nk);

            parallel_for(dev, static_cast<i64>(nk) * br_nov, [=] __device__(i64 t) {
              const i64 k = t / br_nov;
              const i64 rem = t - k * br_nov;
              {
                const int a = static_cast<int>(rem / br_no);
                const i64 ri = rem - static_cast<i64>(a) * br_no;
                const int i = static_cast<int>(ri % no);
                const double df1 = fo[k * no + i] - fv[k * nv + a];
                const double d1 = ev[k * nv + a] - eo[k * no + i];
                const double al1 = (df1 > 1.0e-12 && d1 > 1.0e-10) ? (df1 * (2.0 * d1) / (d1 * d1 + w2)) : 0.0;
                d_W1[t] = IsdfTraits<T>::scale_real(d_W1[t], al1);
              }
              {
                const int b = static_cast<int>(rem % nv);
                const i64 rj = rem / nv;
                const i64 r = rj / no;
                const int j = static_cast<int>(rj - r * no);
                const double df2 = fo[k * no + j] - fv[k * nv + b];
                const double d2 = ev[k * nv + b] - eo[k * no + j];
                const double al2 = (df2 > 1.0e-12 && d2 > 1.0e-10) ? (df2 * (2.0 * d2) / (d2 * d2 + w2)) : 0.0;
                const i64 src_idx = k * br_nov + static_cast<i64>(j) * br_nv + r * nv + b;
                d_W2[t] = IsdfTraits<T>::scale_real(d_Btmp[src_idx], al2);
              }
            });

            for (int c = 0; c < 3; ++c) {
              parallel_for(dev, static_cast<i64>(nk) * nov, [=] __device__(i64 idx) {
                const i64 k = idx / nov;
                const i64 rem = idx - k * nov;
                const int i = static_cast<int>(rem % no);
                const int a = static_cast<int>(rem / no);
                const i64 ia3 = ((k * no + i) * nv + a) * 3 + c;
                d_ha[idx] = IsdfTraits<T>::from_q(hp[ia3]);
                d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hm[ia3]));
              });
              isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, static_cast<int>(br_no), no, nv, tone,
                                d_W1, static_cast<int>(br_no), br_nov, d_hb_conj, no, nov,
                                tzero, d_U1, static_cast<int>(br_no), br_oo, nk);
              isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', no, static_cast<int>(br_no), nv, tone,
                                d_ha, no, nov, d_W2, nv, br_nov,
                                tzero, d_U2, no, br_oo, nk);
              const i64 tot_kh = static_cast<i64>(nk) * br_oo;
              const int blocks_kh = static_cast<int>(std::min<i64>(1024, (tot_kh + 127) / 128));
              isdf_contract_u1_u2_stacked_kernel<T><<<blocks_kh, 128, 0, dev.stream()>>>(
                  d_U1, d_U2, d_ones_b + r0, nk, br, no, ho_pref * (1.0 / 3.0), d_acc + 1);
              LDFT_CUDA(gpuGetLastError());
            }
          }
        }
        if (R_E_tot > 0) {
          add_ho_ed_coupled_allk<T>(dev, ctx, rep, sp, w2, ho_pref, r_E, off_E,
                                    h_F_head, h_Ft_body, h_s_E, /*include_kbody=*/false, d_acc + 1);
        }
      }
      stats.t_ho_contract += (isdf_now_s(dev, prof) - thk0);
    }
  }

  double h_acc[2] = {0.0, 0.0};
  dev.download(h_acc, d_acc, 2 * sizeof(double));
  stats.ex2 = h_acc[0];
  stats.ho = h_acc[1];
  return stats;
}

// -----------------------------------------------------------------------------
// Steps 1, 2, 3 Driver: Build ISDF points, Psi, zeta_w(q_ibz), Z_R, Pi(q_ibz, iw)
// -----------------------------------------------------------------------------

// IFFT active bands [b_lo, b_lo + cnt) for (sp, k) into dst [nfft x cnt] col-major,
// multiplying by Bloch phase e^{+i k.r} when !is_real.
// (Free function template so nvcc C++20 never sees a __device__ lambda inside a host lambda.)
template <class QScalar>
void fetch_bloch_orbs(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi_wf,
                      int nb, int nk, i64 sw_wf, int sp, int k, int b_lo, int cnt, QScalar* dst) {
  if (cnt <= 0) return;
  const c64* psi_sp = psi_wf + static_cast<i64>(sp) * nk * sw_wf;
  exchange_orbitals<QScalar>(dev, wf, psi_sp, nb, k, b_lo, cnt, dst);
  if constexpr (!std::is_same_v<QScalar, double>) {
    const Vec3 kf = full.kfrac()[k];
    if (std::abs(kf[0]) > 1.0e-14 || std::abs(kf[1]) > 1.0e-14 || std::abs(kf[2]) > 1.0e-14) {
      const int nx = wf.fft().n1(), ny = wf.fft().n2(), nz = wf.fft().n3();
      const i64 nfft = wf.nfft();
      const double fx = kTwoPi * kf[0] / static_cast<double>(nx);
      const double fy = kTwoPi * kf[1] / static_cast<double>(ny);
      const double fz = kTwoPi * kf[2] / static_cast<double>(nz);
      parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 t) {
        const i64 r = t % nfft;
        const int iz = static_cast<int>(r % nz);
        const i64 tmp = r / nz;
        const int iy = static_cast<int>(tmp % ny);
        const int ix = static_cast<int>(tmp / ny);
        const double ang = fx * ix + fy * iy + fz * iz;
        const c64 ph{cos(ang), sin(ang)};
        dst[t] = dst[t] * ph;
      });
    }
  }
}

// Fetch Bloch orbitals directly into T (double/c64 when is_fp64, float/c32 when !is_fp64).
template <class T>
void fetch_bloch_orbs_t(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi_wf,
                        int nb, int nk, i64 sw_wf, int sp, int k, int b_lo, int cnt, T* dst) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  if (cnt <= 0) return;
  if constexpr (IsdfTraits<T>::is_fp64) {
    fetch_bloch_orbs<QScalar>(dev, wf, full, psi_wf, nb, nk, sw_wf, sp, k, b_lo, cnt, dst);
  } else {
    Arena& ar = dev.arena();
    ArenaScope sc(ar);
    const i64 nfft = wf.nfft();
    QScalar* d_tmp = ar.alloc<QScalar>(static_cast<i64>(cnt) * nfft);
    fetch_bloch_orbs<QScalar>(dev, wf, full, psi_wf, nb, nk, sw_wf, sp, k, b_lo, cnt, d_tmp);
    parallel_for(dev, static_cast<i64>(cnt) * nfft, [=] __device__(i64 t) {
      dst[t] = IsdfTraits<T>::from_q(d_tmp[t]);
    });
  }
}

// SVD-compress weighted interpolating matrix zeta_w [ng_q x nmu] -> B_Z [r_B x nmu] (r_B <= min(ng_q, nmu)).
// Preserves B_Z^H * B_Z == zeta_w^H * zeta_w (within svd_cut) and Q_red = B_Z * Pi * B_Z^H isospectral to Q_body!
// When lr_tol <= 0 (e.g. exact FP64 reference / 1-e H-atom), skips truncation identically (B_Z == zeta_w).
template <class QScalar>
void compress_zeta_w_svd(Device& dev, int ng_q, int nmu, double lr_tol,
                         const QScalar* d_zeta_w, const QScalar* d_Z_q,
                         int& out_r_B, std::vector<QScalar>& out_B_Z, std::vector<double>& out_B_s) {
  out_r_B = 0;
  out_B_Z.clear();
  out_B_s.clear();
  if (ng_q <= 0 || nmu <= 0) return;

  constexpr char trans_H = std::is_same_v<QScalar, double> ? 'T' : 'C';
  const QScalar qone = q_one<QScalar>();
  const QScalar qzero = q_zero<QScalar>();

  if (lr_tol <= 0.0) {
    out_r_B = ng_q;
    out_B_Z.resize(static_cast<std::size_t>(ng_q) * nmu);
    dev.download(out_B_Z.data(), d_zeta_w, out_B_Z.size() * sizeof(QScalar));
    return;
  }

  const double svd_cut = std::min(1.0e-8, lr_tol * 0.1);
  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  if (ng_q <= nmu) {
    // Case A: eigendecompose K_G = zeta_w * zeta_w^H [ng_q x ng_q] on host via OpenMP LAPACK
    const i64 gg = static_cast<i64>(ng_q) * ng_q;
    QScalar* d_K = ar.alloc<QScalar>(gg);
    isdf_exact_gemm<QScalar>(dev, 'N', trans_H, ng_q, ng_q, nmu, qone,
                             d_zeta_w, ng_q, 0, d_zeta_w, ng_q, 0, qzero, d_K, ng_q, 0, 1);
    std::vector<QScalar> h_K(static_cast<std::size_t>(gg));
    std::vector<double> h_s(ng_q, 0.0);
    dev.download(h_K.data(), d_K, h_K.size() * sizeof(QScalar));
    eigendecompose_batch_host<QScalar>(dev, ng_q, 1, h_K.data(), h_s.data());

    const double s_max = std::max(0.0, h_s[ng_q - 1]);
    const double cut = svd_cut * s_max;
    int first = ng_q;
    for (int c = 0; c < ng_q; ++c) {
      if (h_s[c] > cut) {
        first = c;
        break;
      }
    }
    const int r_B = ng_q - first;
    if (r_B <= 0) return;

    QScalar* d_VB = ar.alloc<QScalar>(static_cast<i64>(ng_q) * r_B);
    dev.upload(d_VB, h_K.data() + static_cast<std::size_t>(first) * ng_q,
               static_cast<std::size_t>(ng_q) * r_B * sizeof(QScalar));
    QScalar* d_BZ = ar.alloc<QScalar>(static_cast<i64>(r_B) * nmu);
    isdf_exact_gemm<QScalar>(dev, trans_H, 'N', r_B, nmu, ng_q, qone,
                             d_VB, ng_q, 0, d_zeta_w, ng_q, 0, qzero, d_BZ, r_B, 0, 1);
    out_r_B = r_B;
    out_B_Z.resize(static_cast<std::size_t>(r_B) * nmu);
    dev.download(out_B_Z.data(), d_BZ, out_B_Z.size() * sizeof(QScalar));
    out_B_s.assign(h_s.begin() + first, h_s.end());
  } else {
    // Case B (nmu < ng_q): eigendecompose Z_q = zeta_w^H * zeta_w [nmu x nmu] directly -> B_Z = diag(sqrt(s)) U^H!
    const i64 nn = static_cast<i64>(nmu) * nmu;
    std::vector<QScalar> h_Z(static_cast<std::size_t>(nn));
    std::vector<double> h_s(nmu, 0.0);
    if (d_Z_q != nullptr) {
      dev.download(h_Z.data(), d_Z_q, h_Z.size() * sizeof(QScalar));
    } else {
      QScalar* d_Zt = ar.alloc<QScalar>(nn);
      isdf_exact_gemm<QScalar>(dev, trans_H, 'N', nmu, nmu, ng_q, qone,
                               d_zeta_w, ng_q, 0, d_zeta_w, ng_q, 0, qzero, d_Zt, nmu, 0, 1);
      dev.download(h_Z.data(), d_Zt, h_Z.size() * sizeof(QScalar));
    }
    eigendecompose_batch_host<QScalar>(dev, nmu, 1, h_Z.data(), h_s.data());

    const double s_max = std::max(0.0, h_s[nmu - 1]);
    const double cut = svd_cut * s_max;
    int first = nmu;
    for (int c = 0; c < nmu; ++c) {
      if (h_s[c] > cut) {
        first = c;
        break;
      }
    }
    const int r_B = nmu - first;
    if (r_B <= 0) return;

    out_r_B = r_B;
    out_B_Z.resize(static_cast<std::size_t>(r_B) * nmu);
    for (int c = 0; c < r_B; ++c) {
      const double sc_val = std::sqrt(std::max(0.0, h_s[first + c]));
      const QScalar* u_col = h_Z.data() + static_cast<std::size_t>(first + c) * nmu;
      for (int mu = 0; mu < nmu; ++mu) {
        out_B_Z[static_cast<std::size_t>(mu) * r_B + c] = q_scale(q_conj(u_col[mu]), sc_val);
      }
    }
    out_B_s.assign(h_s.begin() + first, h_s.end());
  }
}

template <class T>
PeriodicIsdfXringResult run_isdf_xring_typed(System& s, const IsdfContext& ctx, const c64* psi_in,
                                             const PeriodicXringOptions& opt) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr bool is_fp64 = IsdfTraits<T>::is_fp64;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const QScalar qone = q_one<QScalar>();
  const QScalar qzero = q_zero<QScalar>();
  const T tone = IsdfTraits<T>::one();
  const T tzero = IsdfTraits<T>::zero();

  Device& root = *s.dev;
  Arena& ar = root.arena();
  ArenaScope top_scope(ar);

  const PwBasis& full = *s.basis;
  const int nspin = ctx.nspin;
  const int nk = ctx.nk;
  const int nb = ctx.nb;
  const int nq_ibz = static_cast<int>(ctx.q_orbits.size());

  // Select matching WaveFft & psi pointer
  WaveFft* wf_ptr = nullptr;
  const c64* psi_wf = psi_in;
  if constexpr (is_real) {
    wf_ptr = &exchange_waves(s);
  } else {
    if (s.gamma_real) {
      psi_wf = s.expand_gamma(psi_in, nb);
      wf_ptr = s.wfft.get();
    } else {
      wf_ptr = &exchange_waves(s);
    }
  }
  WaveFft& wf = *wf_ptr;
  const int nx = wf.fft().n1(), ny = wf.fft().n2(), nz = wf.fft().n3();
  const i64 nyz = static_cast<i64>(ny) * nz;
  const i64 nfft = wf.nfft();
  const int npw_wf = wf.basis().npw_pad();
  const i64 sw_wf = static_cast<i64>(nb) * npw_wf;

  int max_no = 0, max_nv = 0;
  i64 total_pair_prods = 0;
  for (int sp = 0; sp < nspin; ++sp) {
    max_no = std::max(max_no, ctx.sb[sp].no);
    max_nv = std::max(max_nv, ctx.sb[sp].nv);
    total_pair_prods += static_cast<i64>(ctx.sb[sp].no) * ctx.sb[sp].nv;
  }

  // Determine LR sphere max |m0| for pruned x-slab FP32 spatial FFTs in Step 2!
  int mx_lr = 0;
  for (const auto& spq : ctx.spheres) {
    for (int g = 0; g < spq.ng(); ++g) {
      mx_lr = std::max(mx_lr, std::abs(static_cast<int>(spq.miller[3 * g + 0])));
    }
  }
  const bool use_slab_lr = (!is_fp64) && (2 * mx_lr + 1 < nx) && (4 * (2 * mx_lr + 1) <= 3 * nx);

  // ===========================================================================
  // STEP 1: Real-space Bloch orbitals u_{nk}(r) * e^{i k.r} & ISDF Points r_mu
  // ===========================================================================
  const bool prof = isdf_profile_enabled();
  double t_s1_orbs = 0.0, t_s1_pts = 0.0, t_s1_gath = 0.0;
  double t_s2_gram = 0.0, t_s2_mg = 0.0, t_s2_solve = 0.0;
  double t_s3_pi = 0.0, t_s3_cos = 0.0, t_s3_metal = 0.0;
  bool prof_cache_orbs = false;
  double t_p0 = isdf_now_s(root, prof);
  IsdfSharedPayload<T> pay{};
  {
    ArenaScope step12_scope(ar);

    // Cache active real-space orbitals in T (float/c32 when !is_fp64 -> 2x less VRAM!) if <= 35% of arena
    i64 total_orb_cols = 0;
    for (int sp = 0; sp < nspin; ++sp) total_orb_cols += static_cast<i64>(nk) * ctx.sb[sp].n_act;
    const std::size_t avail1 = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
    const std::size_t orb_cache_bytes = static_cast<std::size_t>(total_orb_cols) * static_cast<std::size_t>(nfft) * sizeof(T);
    const bool cache_orbs = (orb_cache_bytes <= (avail1 * 35) / 100);
    prof_cache_orbs = cache_orbs;

    std::array<T*, 2> d_orb_cache{nullptr, nullptr};
    double* d_weight = ar.alloc_zero<double>(nfft);

    if (cache_orbs) {
      for (int sp = 0; sp < nspin; ++sp) {
        const int nact = ctx.sb[sp].n_act;
        if (nact == 0) continue;
        d_orb_cache[sp] = ar.alloc<T>(static_cast<i64>(nk) * nact * nfft);
        for (int k = 0; k < nk; ++k) {
          T* dst = d_orb_cache[sp] + static_cast<i64>(k) * nact * nfft;
          fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].act_lo, nact, dst);
          parallel_for(root, nfft, [=] __device__(i64 r) {
            double s_rho = 0.0;
            for (int b = 0; b < nact; ++b) s_rho += q_norm2(IsdfTraits<T>::to_q(dst[r + static_cast<i64>(b) * nfft]));
            d_weight[r] += s_rho;
          });
        }
      }
    } else {
      ArenaScope w_sc(ar);
      const int chunk_b = std::max(1, wf.batch());
      T* d_tmp = ar.alloc<T>(static_cast<i64>(chunk_b) * nfft);
      for (int sp = 0; sp < nspin; ++sp) {
        const int nact = ctx.sb[sp].n_act;
        if (nact == 0) continue;
        for (int k = 0; k < nk; ++k) {
          for (int b0 = 0; b0 < nact; b0 += chunk_b) {
            const int cb = std::min(chunk_b, nact - b0);
            fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].act_lo + b0, cb, d_tmp);
            parallel_for(root, nfft, [=] __device__(i64 r) {
              double s_rho = 0.0;
              for (int b = 0; b < cb; ++b) s_rho += q_norm2(IsdfTraits<T>::to_q(d_tmp[r + static_cast<i64>(b) * nfft]));
              d_weight[r] += s_rho;
            });
          }
        }
      }
    }
    if (prof) {
      const double tp = isdf_now_s(root, prof);
      t_s1_orbs = tp - t_p0;
      t_p0 = tp;
    }

    // Select N_mu interpolating points via deterministic FP32 GPU weighted K-means (Dong-Hu-Lin 2018)
    // or blocked pivoted Cholesky (LOUPDFT_ISDF_CHOL=1 or tiny exact nk==1 case such as 1-e H-atom).
    int nmu_target = choose_nmu(nfft, ctx.ng_lr_max, max_no, opt.fp64_body);
    if (nk == 1 && max_no <= 1 && total_pair_prods > 0) {
      const i64 min_1e = std::min<i64>(nfft, is_real ? total_pair_prods : (4LL * total_pair_prods));
      nmu_target = std::max<int>(nmu_target, static_cast<int>(min_1e));
    }
    bool force_chol = false;
    bool forbid_chol = false;
    if (const char* env = std::getenv("LOUPDFT_ISDF_CHOL")) {
      if (env[0] == '1') force_chol = true;
      else if (env[0] == '0') forbid_chol = true;
    }
    const bool small_exact_chol =
        (!forbid_chol) && (nk == 1) && (total_pair_prods <= std::min<i64>(nmu_target, 256)) && cache_orbs;
    const bool use_chol = (force_chol && cache_orbs) || small_exact_chol;

    int* d_pts = ar.alloc<int>(nmu_target);
    int nmu = 0;
    bool used_exact_chol = false;
    if (use_chol) {
      ArenaScope ch_sc(ar);
      int n_occ_tot = 0, n_vir_tot = 0;
      for (int sp = 0; sp < nspin; ++sp) {
        n_occ_tot += nk * ctx.sb[sp].no;
        n_vir_tot += nk * ctx.sb[sp].nv;
      }
      const bool dup_conj = (!is_real) && small_exact_chol && (4LL * total_pair_prods <= nmu_target);
      const int n_occ_ch = dup_conj ? (2 * n_occ_tot) : n_occ_tot;
      const int n_vir_ch = dup_conj ? (2 * n_vir_tot) : n_vir_tot;
      const std::size_t ch_need =
          static_cast<std::size_t>(n_occ_ch + n_vir_ch) * static_cast<std::size_t>(nfft) * sizeof(QScalar);
      const std::size_t ch_avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
      if (n_occ_tot > 0 && n_vir_tot > 0 && ch_need <= ch_avail / 3) {
        QScalar* d_uo = ar.alloc<QScalar>(static_cast<i64>(nfft) * n_occ_ch);
        QScalar* d_uv = ar.alloc<QScalar>(static_cast<i64>(nfft) * n_vir_ch);
        i64 o_col = 0, v_col = 0;
        for (int sp = 0; sp < nspin; ++sp) {
          const int nact = ctx.sb[sp].n_act;
          const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
          if (no == 0 || nv == 0) continue;
          const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
          const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;
          for (int k = 0; k < nk; ++k) {
            const T* base = d_orb_cache[sp] + static_cast<i64>(k) * nact * nfft;
            const T* src_o = base + static_cast<i64>(o_off) * nfft;
            const T* src_v = base + static_cast<i64>(v_off) * nfft;
            QScalar* dst_o = d_uo + o_col * nfft;
            QScalar* dst_v = d_uv + v_col * nfft;
            parallel_for(root, static_cast<i64>(no) * nfft, [=] __device__(i64 t) { dst_o[t] = IsdfTraits<T>::to_q(src_o[t]); });
            parallel_for(root, static_cast<i64>(nv) * nfft, [=] __device__(i64 t) { dst_v[t] = IsdfTraits<T>::to_q(src_v[t]); });
            o_col += no;
            v_col += nv;
          }
        }
        if (dup_conj) {
          const i64 n_o_el = static_cast<i64>(nfft) * n_occ_tot;
          const i64 n_v_el = static_cast<i64>(nfft) * n_vir_tot;
          parallel_for(root, n_o_el, [=] __device__(i64 t) { d_uo[n_o_el + t] = q_conj(d_uo[t]); });
          parallel_for(root, n_v_el, [=] __device__(i64 t) { d_uv[n_v_el + t] = q_conj(d_uv[t]); });
        }
        const double ctol = small_exact_chol ? 1.0e-15 : 1.0e-6;
        nmu = isdf_select_points_pivoted_chol(root, static_cast<int>(nfft), n_occ_ch, n_vir_ch,
                                              d_uo, d_uv, nmu_target, ctol, d_pts);
        if (nmu > 0 && small_exact_chol) used_exact_chol = true;
      }
    }
    if (nmu <= 0) {
      const Mat3 A = full.lattice().a();
      const double h_lat[9] = {
          A.m[0][0], A.m[0][1], A.m[0][2],
          A.m[1][0], A.m[1][1], A.m[1][2],
          A.m[2][0], A.m[2][1], A.m[2][2],
      };
      nmu = nmu_target;
      isdf_select_points_kmeans(root, nx, ny, nz, h_lat, d_weight, nmu, /*max_iters=*/20, d_pts);
    }
    pay.nmu = nmu;
    if (prof) {
      const double tp = isdf_now_s(root, prof);
      t_s1_pts = tp - t_p0;
      t_p0 = tp;
    }

    // Gather compact O(N_k N_b N_mu) orbital matrices in both QScalar (for exact FP64 Gram) and T (for M_g & Step 3)
    std::array<QScalar*, 2> d_psi_act{nullptr, nullptr};
    std::array<QScalar*, 2> d_psi_o{nullptr, nullptr};
    std::array<QScalar*, 2> d_psi_v{nullptr, nullptr};
    std::array<T*, 2> d_psi_act_t{nullptr, nullptr};
    std::array<T*, 2> d_psi_o_t{nullptr, nullptr};
    std::array<T*, 2> d_psi_v_t{nullptr, nullptr};

    for (int sp = 0; sp < nspin; ++sp) {
      const int nact = ctx.sb[sp].n_act;
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      if (no == 0 || nv == 0) continue;
      d_psi_act[sp] = ar.alloc<QScalar>(static_cast<i64>(nk) * nmu * nact);
      d_psi_o[sp] = ar.alloc<QScalar>(static_cast<i64>(nk) * nmu * no);
      d_psi_v[sp] = ar.alloc<QScalar>(static_cast<i64>(nk) * nmu * nv);
      if (cache_orbs) {
        const T* src = d_orb_cache[sp];
        QScalar* dst = d_psi_act[sp];
        const i64 tot = static_cast<i64>(nk) * nact * nmu;
        parallel_for(root, tot, [=] __device__(i64 t) {
          const i64 mu = t % nmu;
          const i64 kb = t / nmu;
          const i64 k = kb / nact;
          const i64 b = kb - k * nact;
          dst[(k * nact + b) * nmu + mu] = IsdfTraits<T>::to_q(src[(k * nact + b) * nfft + d_pts[mu]]);
        });
      } else {
        ArenaScope g_sc(ar);
        const int chunk_b = std::max(1, wf.batch());
        T* d_tmp = ar.alloc<T>(static_cast<i64>(chunk_b) * nfft);
        QScalar* dst = d_psi_act[sp];
        for (int k = 0; k < nk; ++k) {
          for (int b0 = 0; b0 < nact; b0 += chunk_b) {
            const int cb = std::min(chunk_b, nact - b0);
            fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].act_lo + b0, cb, d_tmp);
            parallel_for(root, static_cast<i64>(cb) * nmu, [=] __device__(i64 t) {
              const i64 mu = t % nmu;
              const i64 bl = t / nmu;
              dst[(static_cast<i64>(k) * nact + (b0 + bl)) * nmu + mu] = IsdfTraits<T>::to_q(d_tmp[bl * nfft + d_pts[mu]]);
            });
          }
        }
      }
      const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
      const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;
      const QScalar* src_a = d_psi_act[sp];
      QScalar* dst_o = d_psi_o[sp];
      QScalar* dst_v = d_psi_v[sp];
      parallel_for(root, static_cast<i64>(nk) * no * nmu, [=] __device__(i64 t) {
        const i64 mu = t % nmu;
        const i64 ki = t / nmu;
        const i64 k = ki / no;
        const i64 i = ki - k * no;
        dst_o[t] = src_a[(k * nact + o_off + i) * nmu + mu];
      });
      parallel_for(root, static_cast<i64>(nk) * nv * nmu, [=] __device__(i64 t) {
        const i64 mu = t % nmu;
        const i64 ka = t / nmu;
        const i64 k = ka / nv;
        const i64 a = ka - k * nv;
        dst_v[t] = src_a[(k * nact + v_off + a) * nmu + mu];
      });
      if constexpr (is_fp64) {
        d_psi_act_t[sp] = d_psi_act[sp];
        d_psi_o_t[sp] = d_psi_o[sp];
        d_psi_v_t[sp] = d_psi_v[sp];
      } else {
        d_psi_act_t[sp] = ar.alloc<T>(static_cast<i64>(nk) * nmu * nact);
        d_psi_o_t[sp] = ar.alloc<T>(static_cast<i64>(nk) * nmu * no);
        d_psi_v_t[sp] = ar.alloc<T>(static_cast<i64>(nk) * nmu * nv);
        T* pat = d_psi_act_t[sp];
        T* pot = d_psi_o_t[sp];
        T* pvt = d_psi_v_t[sp];
        parallel_for(root, static_cast<i64>(nk) * nact * nmu, [=] __device__(i64 t) { pat[t] = IsdfTraits<T>::from_q(src_a[t]); });
        parallel_for(root, static_cast<i64>(nk) * no * nmu, [=] __device__(i64 t) { pot[t] = IsdfTraits<T>::from_q(dst_o[t]); });
        parallel_for(root, static_cast<i64>(nk) * nv * nmu, [=] __device__(i64 t) { pvt[t] = IsdfTraits<T>::from_q(dst_v[t]); });
      }
      pay.h_psi_o[sp].resize(static_cast<std::size_t>(nk) * nmu * no);
      pay.h_psi_v[sp].resize(static_cast<std::size_t>(nk) * nmu * nv);
      root.download(pay.h_psi_o[sp].data(), d_psi_o[sp], pay.h_psi_o[sp].size() * sizeof(QScalar));
      root.download(pay.h_psi_v[sp].data(), d_psi_v[sp], pay.h_psi_v[sp].size() * sizeof(QScalar));
    }
    if (prof) {
      const double tp = isdf_now_s(root, prof);
      t_s1_gath = tp - t_p0;
      t_p0 = tp;
    }

    // =========================================================================
    // STEP 2: Interpolating Vectors B_Z(q_ibz) (SVD-reduced) & Coulomb Cores Z_0, Z_R
    //         (Hu, Lin & Yang 2017 separable normal equations + FP32 M_g & pruned x-slab FFT)
    // =========================================================================
    double tikhonov = 1.0e-10;
    if (const char* env = std::getenv("LOUPDFT_ISDF_TIKHONOV")) {
      const double v = std::atof(env);
      if (std::isfinite(v) && v >= 0.0) tikhonov = v;
    } else if (used_exact_chol) {
      tikhonov = 0.0;
    } else {
      const double g_scale = std::max(1.0, static_cast<double>(nk) * static_cast<double>(std::max(1, max_no)) *
                                               static_cast<double>(std::max(1, max_nv)));
      tikhonov = (opt.fp64_body ? 1.0e-12 : 1.0e-9) * g_scale;
    }

    std::vector<int> q_to_ibz(nk, -1);
    for (int oi = 0; oi < nq_ibz; ++oi) q_to_ibz[ctx.q_orbits[oi].q_idx] = oi;
    pay.h_r_B.assign(nq_ibz, 0);
    pay.h_B_Z_ibz.resize(nq_ibz);
    pay.h_B_s_ibz.resize(nq_ibz);

    int* d_slot_dev = (nk > 1) ? ar.alloc<int>(nk) : nullptr;
    if (nk > 1) root.upload(d_slot_dev, ctx.slot.data(), static_cast<std::size_t>(nk) * sizeof(int));

    const i64 nmu2 = static_cast<i64>(nmu) * nmu;

    if (nk == 1) {
      const CanonSphere& sp0 = ctx.spheres[0];
      const int ng_0 = sp0.ng();
      pay.h_Z0.assign(static_cast<std::size_t>(nmu2), tzero);
      if (ng_0 > 0) {
        ArenaScope g1_sc(ar);
        // 1) Exact FP64 Gram matrix G [nmu x nmu]
        QScalar* d_G = ar.alloc_zero<QScalar>(nmu2);
        QScalar* d_Go = ar.alloc<QScalar>(nmu2);
        QScalar* d_Gv = ar.alloc<QScalar>(nmu2);
        for (int sp = 0; sp < nspin; ++sp) {
          const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
          if (no == 0 || nv == 0) continue;
          isdf_exact_gemm<QScalar>(root, 'N', trans_H, nmu, nmu, no, qone,
                                   d_psi_o[sp], nmu, 0, d_psi_o[sp], nmu, 0, qzero, d_Go, nmu, 0, 1);
          isdf_exact_gemm<QScalar>(root, 'N', trans_H, nmu, nmu, nv, qone,
                                   d_psi_v[sp], nmu, 0, d_psi_v[sp], nmu, 0, qzero, d_Gv, nmu, 0, 1);
          parallel_for(root, nmu2, [=] __device__(i64 t) { d_G[t] += q_conj_mul(d_Go[t], d_Gv[t]); });
        }
        if constexpr (!is_real) {
          parallel_for(root, nmu2, [=] __device__(i64 t) { d_G[t] = c64{2.0 * d_G[t].re, 0.0}; });
        }
        if (prof) {
          const double tp = isdf_now_s(root, prof);
          t_s2_gram = tp - t_p0;
          t_p0 = tp;
        }

        // 2) Build M_g [ng_0 x nmu] via mu-tiled exact 24-bit FP32/FP64 GEMM + pruned x-slab spatial FFT!
        QScalar* d_M_g = ar.alloc<QScalar>(static_cast<i64>(ng_0) * nmu);
        std::vector<double> h_v_lr(ng_0, 0.0);
        std::vector<double> h_gain_row(ng_0, 0.0);
        std::vector<i32> h_bins;
        int ng_half = 0;

        if constexpr (is_real) {
          std::vector<i32> h_lr_h_miller;
          h_lr_h_miller.reserve(static_cast<std::size_t>(ng_0 / 2) * 3);
          for (int g = 0; g < ng_0; ++g) {
            const i32 m0 = sp0.miller[3 * g + 0];
            const i32 m1 = sp0.miller[3 * g + 1];
            const i32 m2 = sp0.miller[3 * g + 2];
            const i32 lead = (m0 != 0) ? m0 : ((m1 != 0) ? m1 : m2);
            if (lead > 0) {
              h_lr_h_miller.push_back(m0);
              h_lr_h_miller.push_back(m1);
              h_lr_h_miller.push_back(m2);
              const double gn = sp0.gain[g];
              h_gain_row[2 * ng_half + 0] = gn;
              h_gain_row[2 * ng_half + 1] = gn;
              h_v_lr[2 * ng_half + 0] = gn * gn;
              h_v_lr[2 * ng_half + 1] = gn * gn;
              ++ng_half;
            }
          }
          LDFT_REQUIRE(2 * ng_half == ng_0, "periodic Bloch-ISDF: real-Gamma LR sphere parity mismatch");
          if constexpr (is_fp64) {
            const int nzh = nz / 2 + 1;
            h_bins.resize(static_cast<std::size_t>(ng_half) * 2);
            for (int h = 0; h < ng_half; ++h) {
              const int ix = ((h_lr_h_miller[3 * h + 0] % nx) + nx) % nx;
              const int iy = ((h_lr_h_miller[3 * h + 1] % ny) + ny) % ny;
              const int iz = ((h_lr_h_miller[3 * h + 2] % nz) + nz) % nz;
              if (iz <= nz / 2) {
                h_bins[2 * h + 0] = (ix * ny + iy) * nzh + iz;
                h_bins[2 * h + 1] = 1;
              } else {
                const int ixn = (nx - ix) % nx;
                const int iyn = (ny - iy) % ny;
                const int izn = nz - iz;
                h_bins[2 * h + 0] = (ixn * ny + iyn) * nzh + izn;
                h_bins[2 * h + 1] = -1;
              }
            }
          } else {
            // Store (r0, ryz, o0, oyz) for 2-real-per-complex pruned x-slab / FP32 FFT unpacking
            h_bins.resize(static_cast<std::size_t>(ng_half) * 4);
            for (int h = 0; h < ng_half; ++h) {
              const int m0 = h_lr_h_miller[3 * h + 0];
              const int m1 = h_lr_h_miller[3 * h + 1];
              const int m2 = h_lr_h_miller[3 * h + 2];
              const int r0 = ((m0 % nx) + nx) % nx;
              const int r1 = ((m1 % ny) + ny) % ny;
              const int r2 = ((m2 % nz) + nz) % nz;
              const int o0 = ((-m0 % nx) + nx) % nx;
              const int o1 = ((-m1 % ny) + ny) % ny;
              const int o2 = ((-m2 % nz) + nz) % nz;
              h_bins[4 * h + 0] = r0;
              h_bins[4 * h + 1] = r1 * nz + r2;
              h_bins[4 * h + 2] = o0;
              h_bins[4 * h + 3] = o1 * nz + o2;
            }
          }
        } else {
          h_bins.resize(static_cast<std::size_t>(ng_0) * (use_slab_lr ? 2 : 1));
          for (int g = 0; g < ng_0; ++g) {
            const int ix = ((sp0.miller[3 * g + 0] % nx) + nx) % nx;
            const int iy = ((sp0.miller[3 * g + 1] % ny) + ny) % ny;
            const int iz = ((sp0.miller[3 * g + 2] % nz) + nz) % nz;
            if (use_slab_lr) {
              h_bins[2 * g + 0] = ix;
              h_bins[2 * g + 1] = iy * nz + iz;
            } else {
              h_bins[g] = (ix * ny + iy) * nz + iz;
            }
            h_gain_row[g] = sp0.gain[g];
            h_v_lr[g] = sp0.gain[g] * sp0.gain[g];
          }
        }

        i32* d_bins = ar.alloc<i32>(static_cast<i64>(h_bins.size()));
        root.upload(d_bins, h_bins.data(), h_bins.size() * sizeof(i32));

        {
          ArenaScope m_sc(ar);
          const std::size_t m_avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
          const std::size_t m_cap = std::min<std::size_t>(384ULL << 20, std::max<std::size_t>(24ULL << 20, m_avail / 2));
          const int b_mu = std::min(nmu, std::max(1, static_cast<int>(m_cap / std::max<std::size_t>(1, 3ULL * static_cast<std::size_t>(nfft) * sizeof(T)))));
          T* d_Po = ar.alloc<T>(static_cast<i64>(nfft) * b_mu);
          T* d_Pv = ar.alloc<T>(static_cast<i64>(nfft) * b_mu);
          T* d_Mr = ar.alloc<T>(static_cast<i64>(nfft) * b_mu);
          const int chunk_b = std::max(1, wf.batch());
          T* d_orb_tmp = cache_orbs ? nullptr : ar.alloc<T>(static_cast<i64>(chunk_b) * nfft);

          const double inv_nfft = 1.0 / static_cast<double>(nfft);
          const i64 half_sz = wf.fft().half_size();
          c64* fft_box64 = wf.buffer();
          c32* fft_box32 = wf.box<float>();

          for (int mu0 = 0; mu0 < nmu; mu0 += b_mu) {
            const int bm = std::min(b_mu, nmu - mu0);
            root.zero(d_Mr, static_cast<std::size_t>(nfft) * bm * sizeof(T));
            for (int sp = 0; sp < nspin; ++sp) {
              const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
              if (no == 0 || nv == 0) continue;
              const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
              const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;
              if (cache_orbs) {
                const T* uo = d_orb_cache[sp] + static_cast<i64>(o_off) * nfft;
                const T* uv = d_orb_cache[sp] + static_cast<i64>(v_off) * nfft;
                isdf_exact_gemm<T>(root, 'N', trans_H, static_cast<int>(nfft), bm, no, tone,
                                   uo, static_cast<int>(nfft), 0, d_psi_o_t[sp] + mu0, nmu, 0,
                                   tzero, d_Po, static_cast<int>(nfft), 0, 1);
                isdf_exact_gemm<T>(root, 'N', trans_H, static_cast<int>(nfft), bm, nv, tone,
                                   uv, static_cast<int>(nfft), 0, d_psi_v_t[sp] + mu0, nmu, 0,
                                   tzero, d_Pv, static_cast<int>(nfft), 0, 1);
              } else {
                root.zero(d_Po, static_cast<std::size_t>(nfft) * bm * sizeof(T));
                root.zero(d_Pv, static_cast<std::size_t>(nfft) * bm * sizeof(T));
                for (int i0 = 0; i0 < no; i0 += chunk_b) {
                  const int ci = std::min(chunk_b, no - i0);
                  fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, 0, ctx.sb[sp].o_lo + i0, ci, d_orb_tmp);
                  isdf_exact_gemm<T>(root, 'N', trans_H, static_cast<int>(nfft), bm, ci, tone,
                                     d_orb_tmp, static_cast<int>(nfft), 0, d_psi_o_t[sp] + static_cast<i64>(i0) * nmu + mu0,
                                     nmu, 0, tone, d_Po, static_cast<int>(nfft), 0, 1);
                }
                for (int a0 = 0; a0 < nv; a0 += chunk_b) {
                  const int ca = std::min(chunk_b, nv - a0);
                  fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, 0, ctx.sb[sp].v_lo + a0, ca, d_orb_tmp);
                  isdf_exact_gemm<T>(root, 'N', trans_H, static_cast<int>(nfft), bm, ca, tone,
                                     d_orb_tmp, static_cast<int>(nfft), 0, d_psi_v_t[sp] + static_cast<i64>(a0) * nmu + mu0,
                                     nmu, 0, tone, d_Pv, static_cast<int>(nfft), 0, 1);
                }
              }
              parallel_for(root, static_cast<i64>(bm) * nfft, [=] __device__(i64 t) {
                d_Mr[t] = d_Mr[t] + IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(d_Po[t]), d_Pv[t]);
              });
            }

            // Spatial 3D FFT of bm columns of d_Mr -> gather LR G-sphere rows into FP64 d_M_g
            if constexpr (is_real && is_fp64) {
              for (int j0 = 0; j0 < bm; j0 += wf.batch()) {
                const int cf = std::min(bm - j0, wf.batch());
                wf.fft().forward_real(d_Mr + static_cast<i64>(j0) * nfft, fft_box64, cf);
                const double sc_h = kSqrt2 * inv_nfft;
                parallel_for(root, static_cast<i64>(cf) * ng_half, [=] __device__(i64 t) {
                  const i64 c = t / ng_half;
                  const i64 h = t - c * ng_half;
                  const i32 bin = d_bins[2 * h + 0];
                  const i32 sgn = d_bins[2 * h + 1];
                  const c64 v = fft_box64[c * half_sz + bin];
                  const i64 col = mu0 + j0 + c;
                  d_M_g[col * ng_0 + 2 * h + 0] = sc_h * v.re;
                  d_M_g[col * ng_0 + 2 * h + 1] = sc_h * (sgn > 0 ? v.im : -v.im);
                });
              }
            } else if constexpr (is_real && !is_fp64) {
              // Pack 2 real columns per complex c32 box: up to 4*wf.batch() real columns per pruned x-slab FFT!
              const int max_cols = use_slab_lr ? (4 * wf.batch()) : (2 * wf.batch());
              const double sc_h = 0.5 * kSqrt2 * inv_nfft;
              for (int j0 = 0; j0 < bm; j0 += max_cols) {
                const int cf = std::min(bm - j0, max_cols);
                const int nbox = (cf + 1) / 2;
                const float* mr_base = d_Mr + static_cast<i64>(j0) * nfft;
                if (use_slab_lr) {
                  parallel_for(root, static_cast<i64>(nbox) * nfft, [=] __device__(i64 t) {
                    const i64 p = t / nfft;
                    const i64 r = t - p * nfft;
                    const i64 x = r / nyz;
                    const i64 yz = r - x * nyz;
                    const i64 c0 = 2 * p;
                    const float fa = mr_base[c0 * nfft + r];
                    const float fb = (c0 + 1 < cf) ? mr_base[(c0 + 1) * nfft + r] : 0.0f;
                    fft_box32[(x * nbox + p) * nyz + yz] = c32{fa, fb};
                  });
                  wf.fft().slab<float>(fft_box32, nbox, mx_lr, false);
                  parallel_for(root, static_cast<i64>(nbox) * ng_half, [=] __device__(i64 t) {
                    const i64 p = t / ng_half;
                    const i64 h = t - p * ng_half;
                    const i64 r0 = d_bins[4 * h + 0];
                    const i64 ryz = d_bins[4 * h + 1];
                    const i64 o0 = d_bins[4 * h + 2];
                    const i64 oyz = d_bins[4 * h + 3];
                    const c32 a = fft_box32[(r0 * nbox + p) * nyz + ryz];
                    const c32 b = fft_box32[(o0 * nbox + p) * nyz + oyz];
                    const i64 col_a = mu0 + j0 + 2 * p;
                    d_M_g[col_a * ng_0 + 2 * h + 0] = sc_h * (static_cast<double>(a.re) + static_cast<double>(b.re));
                    d_M_g[col_a * ng_0 + 2 * h + 1] = sc_h * (static_cast<double>(a.im) - static_cast<double>(b.im));
                    if (2 * p + 1 < cf) {
                      const i64 col_b = col_a + 1;
                      d_M_g[col_b * ng_0 + 2 * h + 0] = sc_h * (static_cast<double>(a.im) + static_cast<double>(b.im));
                      d_M_g[col_b * ng_0 + 2 * h + 1] = sc_h * (static_cast<double>(b.re) - static_cast<double>(a.re));
                    }
                  });
                } else {
                  parallel_for(root, static_cast<i64>(nbox) * nfft, [=] __device__(i64 t) {
                    const i64 p = t / nfft;
                    const i64 r = t - p * nfft;
                    const i64 c0 = 2 * p;
                    const float fa = mr_base[c0 * nfft + r];
                    const float fb = (c0 + 1 < cf) ? mr_base[(c0 + 1) * nfft + r] : 0.0f;
                    fft_box32[t] = c32{fa, fb};
                  });
                  wf.fft().forward(fft_box32, nbox);
                  parallel_for(root, static_cast<i64>(nbox) * ng_half, [=] __device__(i64 t) {
                    const i64 p = t / ng_half;
                    const i64 h = t - p * ng_half;
                    const i64 idx_p = d_bins[4 * h + 0] * nyz + d_bins[4 * h + 1];
                    const i64 idx_o = d_bins[4 * h + 2] * nyz + d_bins[4 * h + 3];
                    const c32 a = fft_box32[p * nfft + idx_p];
                    const c32 b = fft_box32[p * nfft + idx_o];
                    const i64 col_a = mu0 + j0 + 2 * p;
                    d_M_g[col_a * ng_0 + 2 * h + 0] = sc_h * (static_cast<double>(a.re) + static_cast<double>(b.re));
                    d_M_g[col_a * ng_0 + 2 * h + 1] = sc_h * (static_cast<double>(a.im) - static_cast<double>(b.im));
                    if (2 * p + 1 < cf) {
                      const i64 col_b = col_a + 1;
                      d_M_g[col_b * ng_0 + 2 * h + 0] = sc_h * (static_cast<double>(a.im) + static_cast<double>(b.im));
                      d_M_g[col_b * ng_0 + 2 * h + 1] = sc_h * (static_cast<double>(b.re) - static_cast<double>(a.re));
                    }
                  });
                }
              }
            } else if constexpr (!is_real && !is_fp64) {
              const int max_box = use_slab_lr ? (2 * wf.batch()) : wf.batch();
              for (int j0 = 0; j0 < bm; j0 += max_box) {
                const int cf = std::min(bm - j0, max_box);
                const c32* mr_base = d_Mr + static_cast<i64>(j0) * nfft;
                if (use_slab_lr) {
                  parallel_for(root, static_cast<i64>(cf) * nfft, [=] __device__(i64 t) {
                    const i64 c = t / nfft;
                    const i64 r = t - c * nfft;
                    const i64 x = r / nyz;
                    const i64 yz = r - x * nyz;
                    fft_box32[(x * cf + c) * nyz + yz] = mr_base[t];
                  });
                  wf.fft().slab<float>(fft_box32, cf, mx_lr, false);
                  parallel_for(root, static_cast<i64>(cf) * ng_0, [=] __device__(i64 t) {
                    const i64 c = t / ng_0;
                    const i64 g = t - c * ng_0;
                    const i64 col = mu0 + j0 + c;
                    const c32 v = fft_box32[(static_cast<i64>(d_bins[2 * g + 0]) * cf + c) * nyz + d_bins[2 * g + 1]];
                    d_M_g[col * ng_0 + g] = c64{static_cast<double>(v.re) * inv_nfft, static_cast<double>(v.im) * inv_nfft};
                  });
                } else {
                  root.copy(fft_box32, mr_base, static_cast<std::size_t>(cf) * static_cast<std::size_t>(nfft) * sizeof(c32));
                  wf.fft().forward(fft_box32, cf);
                  parallel_for(root, static_cast<i64>(cf) * ng_0, [=] __device__(i64 t) {
                    const i64 c = t / ng_0;
                    const i64 g = t - c * ng_0;
                    const i64 col = mu0 + j0 + c;
                    const c32 v = fft_box32[c * nfft + d_bins[g]];
                    d_M_g[col * ng_0 + g] = c64{static_cast<double>(v.re) * inv_nfft, static_cast<double>(v.im) * inv_nfft};
                  });
                }
              }
            } else {
              for (int j0 = 0; j0 < bm; j0 += wf.batch()) {
                const int cf = std::min(bm - j0, wf.batch());
                root.copy(fft_box64, d_Mr + static_cast<i64>(j0) * nfft,
                          static_cast<std::size_t>(cf) * static_cast<std::size_t>(nfft) * sizeof(c64));
                wf.fft().forward(fft_box64, cf);
                parallel_for(root, static_cast<i64>(cf) * ng_0, [=] __device__(i64 t) {
                  const i64 c = t / ng_0;
                  const i64 g = t - c * ng_0;
                  const i64 col = mu0 + j0 + c;
                  d_M_g[col * ng_0 + g] = fft_box64[c * nfft + d_bins[g]] * inv_nfft;
                });
              }
            }
          }
        }

        if constexpr (!is_real) {
          ArenaScope sym_sc(ar);
          i32* d_inv0 = ar.alloc<i32>(ng_0);
          root.upload(d_inv0, sp0.inv_g.data(), sp0.inv_g.size() * sizeof(i32));
          c64* d_M_sym = ar.alloc<c64>(static_cast<i64>(ng_0) * nmu);
          parallel_for(root, static_cast<i64>(ng_0) * nmu, [=] __device__(i64 t) {
            const i64 col = t / ng_0;
            const i64 g = t - col * ng_0;
            d_M_sym[t] = d_M_g[t] + conj(d_M_g[col * ng_0 + d_inv0[g]]);
          });
          root.copy(d_M_g, d_M_sym, static_cast<std::size_t>(ng_0) * nmu * sizeof(c64));
        }
        if (prof) {
          const double tp = isdf_now_s(root, prof);
          t_s2_mg = tp - t_p0;
          t_p0 = tp;
        }

        // Solve ISDF normal equations in FP64 -> SVD compress zeta_w -> B_Z [r_B x nmu] + save Z_0 in T!
        double* d_v_lr = ar.alloc<double>(ng_0);
        double* d_gain_row = ar.alloc<double>(ng_0);
        root.upload(d_v_lr, h_v_lr.data(), h_v_lr.size() * sizeof(double));
        root.upload(d_gain_row, h_gain_row.data(), h_gain_row.size() * sizeof(double));
        QScalar* d_zeta = ar.alloc<QScalar>(static_cast<i64>(ng_0) * nmu);
        QScalar* d_Z0 = ar.alloc<QScalar>(nmu2);
        if constexpr (is_real) {
          isdf_solve_zeta_and_z_real(root, ng_0, nmu, tikhonov, d_M_g, d_G, d_v_lr, d_zeta, d_Z0);
        } else {
          isdf_solve_zeta_and_z_complex(root, ng_0, nmu, tikhonov, d_M_g, d_G, d_v_lr, d_zeta, d_Z0);
        }
        parallel_for(root, static_cast<i64>(ng_0) * nmu, [=] __device__(i64 t) {
          d_zeta[t] = q_scale(d_zeta[t], d_gain_row[t % ng_0]);
        });
        compress_zeta_w_svd<QScalar>(root, ng_0, nmu, ctx.lr_tol, d_zeta, d_Z0,
                                     pay.h_r_B[0], pay.h_B_Z_ibz[0], pay.h_B_s_ibz[0]);
        if constexpr (is_fp64) {
          root.download(pay.h_Z0.data(), d_Z0, pay.h_Z0.size() * sizeof(T));
        } else {
          T* d_Z0_t = ar.alloc<T>(nmu2);
          parallel_for(root, nmu2, [=] __device__(i64 t) { d_Z0_t[t] = IsdfTraits<T>::from_q(d_Z0[t]); });
          root.download(pay.h_Z0.data(), d_Z0_t, pay.h_Z0.size() * sizeof(T));
        }
        if (prof) {
          const double tp = isdf_now_s(root, prof);
          t_s2_solve = tp - t_p0;
          t_p0 = tp;
        }
      }
    } else {
      // --- nk > 1: Periodic Bloch-ISDF across all q via batched GEMMs + 3D k-FFT + pruned x-slab FFT ---
      if constexpr (!is_real) {
        ArenaScope g_sc(ar);
        // 1) Batched FP64 Gram matrix G_1(q) [nmu x nmu] for ALL q via 3D k-FFT
        c64* d_G_R = ar.alloc_zero<c64>(nmu2 * nk);
        {
          ArenaScope gg_sc(ar);
          c64* d_Go_k = ar.alloc<c64>(nmu2 * nk);
          c64* d_Gv_k = ar.alloc<c64>(nmu2 * nk);
          c64* d_mat_all = ar.alloc<c64>(nmu2 * nk);
          for (int sp = 0; sp < nspin; ++sp) {
            const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
            if (no == 0 || nv == 0) continue;
            gemm_batched(root, 'N', 'C', nmu, nmu, no, c64{1.0, 0.0},
                         d_psi_o[sp], nmu, static_cast<i64>(nmu) * no,
                         d_psi_o[sp], nmu, static_cast<i64>(nmu) * no,
                         c64{0.0, 0.0}, d_mat_all, nmu, nmu2, nk);
            launch_transpose_nk_to_m<c64>(root, d_mat_all, d_Go_k, d_slot_dev, nk, nmu2, /*do_conj=*/true);
            gemm_batched(root, 'N', 'C', nmu, nmu, nv, c64{1.0, 0.0},
                         d_psi_v[sp], nmu, static_cast<i64>(nmu) * nv,
                         d_psi_v[sp], nmu, static_cast<i64>(nmu) * nv,
                         c64{0.0, 0.0}, d_mat_all, nmu, nmu2, nk);
            launch_transpose_nk_to_m<c64>(root, d_mat_all, d_Gv_k, d_slot_dev, nk, nmu2, /*do_conj=*/false);
            isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_Go_k);
            isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/false, d_Gv_k);
            parallel_for(root, nmu2 * nk, [=] __device__(i64 t) { d_G_R[t] += d_Go_k[t] * d_Gv_k[t]; });
          }
        }
        isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_G_R);
        const double inv_nk = 1.0 / static_cast<double>(nk);
        parallel_for(root, nmu2 * nk, [=] __device__(i64 t) { d_G_R[t] = d_G_R[t] * inv_nk; });
        if (prof) {
          const double tp = isdf_now_s(root, prof);
          t_s2_gram = tp - t_p0;
          t_p0 = tp;
        }

        // 2) Build M_g_1[q] [ng_q x nmu] via batched exact 24-bit FP32/FP64 GEMM + 3D k-FFT + pruned x-slab FFT!
        std::vector<i64> q_mg_off(nk, 0);
        i64 total_mg_elems = 0;
        std::vector<i64> q_bin_off(nk, 0);
        i64 total_sp_g = 0;
        for (int qi = 0; qi < nk; ++qi) {
          q_mg_off[qi] = total_mg_elems;
          total_mg_elems += static_cast<i64>(ctx.spheres[qi].ng()) * nmu;
          q_bin_off[qi] = total_sp_g;
          total_sp_g += ctx.spheres[qi].ng();
        }
        c64* d_M_g_all = (total_mg_elems > 0) ? ar.alloc_zero<c64>(total_mg_elems) : nullptr;
        const int bin_stride = use_slab_lr ? 2 : 1;
        std::vector<i32> h_all_bins(static_cast<std::size_t>(std::max<i64>(1, total_sp_g * bin_stride)), 0);
        for (int qi = 0; qi < nk; ++qi) {
          const auto& spq = ctx.spheres[qi];
          for (int g = 0; g < spq.ng(); ++g) {
            const int ix = ((spq.miller[3 * g + 0] % nx) + nx) % nx;
            const int iy = ((spq.miller[3 * g + 1] % ny) + ny) % ny;
            const int iz = ((spq.miller[3 * g + 2] % nz) + nz) % nz;
            const std::size_t pos_b = static_cast<std::size_t>(q_bin_off[qi] + g) * bin_stride;
            if (use_slab_lr) {
              h_all_bins[pos_b + 0] = ix;
              h_all_bins[pos_b + 1] = iy * nz + iz;
            } else {
              h_all_bins[pos_b] = (ix * ny + iy) * nz + iz;
            }
          }
        }
        i32* d_all_bins = (total_sp_g > 0) ? ar.alloc<i32>(total_sp_g * bin_stride) : nullptr;
        if (total_sp_g > 0) {
          root.upload(d_all_bins, h_all_bins.data(), static_cast<std::size_t>(total_sp_g * bin_stride) * sizeof(i32));
        }

        if (total_mg_elems > 0) {
          ArenaScope mk_sc(ar);
          const std::size_t mk_avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
          const std::size_t mk_cap = std::min<std::size_t>(384ULL << 20, std::max<std::size_t>(32ULL << 20, mk_avail / 2));
          const std::size_t one_mu_kfft = (cache_orbs ? 4ULL : 3ULL) * static_cast<std::size_t>(nfft) * static_cast<std::size_t>(nk) * sizeof(T);
          const bool use_kfft_m = (one_mu_kfft <= mk_avail / 2);

          const double inv_nfft = 1.0 / static_cast<double>(nfft);
          c64* fft_box64 = wf.buffer();
          c32* fft_box32 = wf.box<float>();
          const int chunk_b = std::max(1, wf.batch());
          T* d_orb_tmp = cache_orbs ? nullptr : ar.alloc<T>(static_cast<i64>(chunk_b) * nfft);

          if (use_kfft_m) {
            const int b_mu = std::min(nmu, std::max(1, static_cast<int>(mk_cap / std::max<std::size_t>(1, one_mu_kfft))));
            T* d_Po_k = ar.alloc<T>(static_cast<i64>(b_mu) * nfft * nk);
            T* d_Pv_k = ar.alloc<T>(static_cast<i64>(b_mu) * nfft * nk);
            T* d_M_R = ar.alloc<T>(static_cast<i64>(b_mu) * nfft * nk);
            T* d_P_all = cache_orbs ? ar.alloc<T>(static_cast<i64>(b_mu) * nfft * nk) : nullptr;
            T* d_Po_tmp = cache_orbs ? nullptr : ar.alloc<T>(static_cast<i64>(nfft) * b_mu);
            T* d_Pv_tmp = cache_orbs ? nullptr : ar.alloc<T>(static_cast<i64>(nfft) * b_mu);

            for (int mu0 = 0; mu0 < nmu; mu0 += b_mu) {
              const int bm = std::min(b_mu, nmu - mu0);
              const i64 bm_nfft = static_cast<i64>(bm) * nfft;
              root.zero(d_M_R, static_cast<std::size_t>(bm_nfft) * nk * sizeof(T));

              for (int sp = 0; sp < nspin; ++sp) {
                const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
                const int nact = ctx.sb[sp].n_act;
                if (no == 0 || nv == 0) continue;
                const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
                const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;

                if (cache_orbs) {
                  // Batched across ALL nk k-points in ONE exact 24-bit FP32/FP64 GEMM + coalesced transpose!
                  isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, no, tone,
                                     d_orb_cache[sp] + static_cast<i64>(o_off) * nfft, static_cast<int>(nfft),
                                     static_cast<i64>(nact) * nfft,
                                     d_psi_o_t[sp] + mu0, nmu, static_cast<i64>(nmu) * no,
                                     tzero, d_P_all, static_cast<int>(nfft), bm_nfft, nk);
                  launch_transpose_nk_to_m<T>(root, d_P_all, d_Po_k, d_slot_dev, nk, bm_nfft, /*do_conj=*/true);

                  isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, nv, tone,
                                     d_orb_cache[sp] + static_cast<i64>(v_off) * nfft, static_cast<int>(nfft),
                                     static_cast<i64>(nact) * nfft,
                                     d_psi_v_t[sp] + mu0, nmu, static_cast<i64>(nmu) * nv,
                                     tzero, d_P_all, static_cast<int>(nfft), bm_nfft, nk);
                  launch_transpose_nk_to_m<T>(root, d_P_all, d_Pv_k, d_slot_dev, nk, bm_nfft, /*do_conj=*/false);
                } else {
                  for (int k_code = 0; k_code < nk; ++k_code) {
                    const int k = ctx.slot[k_code];
                    const T* pok = d_psi_o_t[sp] + static_cast<i64>(k) * nmu * no + mu0;
                    const T* pvk = d_psi_v_t[sp] + static_cast<i64>(k) * nmu * nv + mu0;
                    root.zero(d_Po_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(T));
                    root.zero(d_Pv_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(T));
                    for (int i0 = 0; i0 < no; i0 += chunk_b) {
                      const int ci = std::min(chunk_b, no - i0);
                      fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].o_lo + i0, ci, d_orb_tmp);
                      isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, ci, tone,
                                         d_orb_tmp, static_cast<int>(nfft), 0, pok + static_cast<i64>(i0) * nmu, nmu, 0,
                                         tone, d_Po_tmp, static_cast<int>(nfft), 0, 1);
                    }
                    for (int a0 = 0; a0 < nv; a0 += chunk_b) {
                      const int ca = std::min(chunk_b, nv - a0);
                      fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].v_lo + a0, ca, d_orb_tmp);
                      isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, ca, tone,
                                         d_orb_tmp, static_cast<int>(nfft), 0, pvk + static_cast<i64>(a0) * nmu, nmu, 0,
                                         tone, d_Pv_tmp, static_cast<int>(nfft), 0, 1);
                    }
                    parallel_for(root, bm_nfft, [=] __device__(i64 t) {
                      d_Po_k[t * nk + k_code] = IsdfTraits<T>::conj_v(d_Po_tmp[t]);
                      d_Pv_k[t * nk + k_code] = d_Pv_tmp[t];
                    });
                  }
                }

                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(bm_nfft), /*inverse=*/true, d_Po_k);
                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(bm_nfft), /*inverse=*/false, d_Pv_k);
                parallel_for(root, bm_nfft * nk, [=] __device__(i64 t) {
                  d_M_R[t] = d_M_R[t] + d_Po_k[t] * d_Pv_k[t];
                });
              }

              isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(bm_nfft), /*inverse=*/true, d_M_R);

              // Spatial FFT per q_code with Bloch phase e^{-i q.r} -> gather LR G-bins into FP64 d_M_g_all
              for (int q_code = 0; q_code < nk; ++q_code) {
                const int qi = ctx.slot[q_code];
                const int ng_q = ctx.spheres[qi].ng();
                if (ng_q == 0) continue;
                const Vec3 qv = ctx.spheres[qi].q;
                const double qx = -kTwoPi * qv[0] / static_cast<double>(nx);
                const double qy = -kTwoPi * qv[1] / static_cast<double>(ny);
                const double qz = -kTwoPi * qv[2] / static_cast<double>(nz);
                const i32* bins_q = d_all_bins + q_bin_off[qi] * bin_stride;
                c64* dst_q = d_M_g_all + q_mg_off[qi];

                if constexpr (!is_fp64) {
                  const int max_box = use_slab_lr ? (2 * wf.batch()) : wf.batch();
                  for (int j0 = 0; j0 < bm; j0 += max_box) {
                    const int cf = std::min(bm - j0, max_box);
                    if (use_slab_lr) {
                      parallel_for(root, static_cast<i64>(cf) * nfft, [=] __device__(i64 t) {
                        const i64 c = t / nfft;
                        const i64 r = t - c * nfft;
                        const i64 x = r / nyz;
                        const i64 yz = r - x * nyz;
                        const int iz = static_cast<int>(yz % nz);
                        const int iy = static_cast<int>(yz / nz);
                        const double ang = qx * static_cast<double>(x) + qy * iy + qz * iz;
                        const c32 ph{static_cast<float>(cos(ang) * inv_nk), static_cast<float>(sin(ang) * inv_nk)};
                        fft_box32[(x * cf + c) * nyz + yz] = d_M_R[((j0 + c) * nfft + r) * nk + q_code] * ph;
                      });
                      wf.fft().slab<float>(fft_box32, cf, mx_lr, false);
                      parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                        const i64 c = t / ng_q;
                        const i64 g = t - c * ng_q;
                        const c32 v = fft_box32[(static_cast<i64>(bins_q[2 * g + 0]) * cf + c) * nyz + bins_q[2 * g + 1]];
                        dst_q[(mu0 + j0 + c) * ng_q + g] = c64{static_cast<double>(v.re) * inv_nfft, static_cast<double>(v.im) * inv_nfft};
                      });
                    } else {
                      parallel_for(root, static_cast<i64>(cf) * nfft, [=] __device__(i64 t) {
                        const i64 c = t / nfft;
                        const i64 r = t - c * nfft;
                        const int iz = static_cast<int>(r % nz);
                        const i64 tmp = r / nz;
                        const int iy = static_cast<int>(tmp % ny);
                        const int ix = static_cast<int>(tmp / ny);
                        const double ang = qx * ix + qy * iy + qz * iz;
                        const c32 ph{static_cast<float>(cos(ang) * inv_nk), static_cast<float>(sin(ang) * inv_nk)};
                        fft_box32[t] = d_M_R[((j0 + c) * nfft + r) * nk + q_code] * ph;
                      });
                      wf.fft().forward(fft_box32, cf);
                      parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                        const i64 c = t / ng_q;
                        const i64 g = t - c * ng_q;
                        const c32 v = fft_box32[c * nfft + bins_q[g]];
                        dst_q[(mu0 + j0 + c) * ng_q + g] = c64{static_cast<double>(v.re) * inv_nfft, static_cast<double>(v.im) * inv_nfft};
                      });
                    }
                  }
                } else {
                  for (int j0 = 0; j0 < bm; j0 += wf.batch()) {
                    const int cf = std::min(bm - j0, wf.batch());
                    parallel_for(root, static_cast<i64>(cf) * nfft, [=] __device__(i64 t) {
                      const i64 c = t / nfft;
                      const i64 r = t - c * nfft;
                      const int iz = static_cast<int>(r % nz);
                      const i64 tmp = r / nz;
                      const int iy = static_cast<int>(tmp % ny);
                      const int ix = static_cast<int>(tmp / ny);
                      const double ang = qx * ix + qy * iy + qz * iz;
                      const c64 ph{cos(ang) * inv_nk, sin(ang) * inv_nk};
                      fft_box64[t] = d_M_R[((j0 + c) * nfft + r) * nk + q_code] * ph;
                    });
                    wf.fft().forward(fft_box64, cf);
                    parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                      const i64 c = t / ng_q;
                      const i64 g = t - c * ng_q;
                      dst_q[(mu0 + j0 + c) * ng_q + g] = fft_box64[c * nfft + bins_q[g]] * inv_nfft;
                    });
                  }
                }
              }
            }
          } else {
            // Ultra-low-VRAM fallback when 4*nfft*nk > avail/2: direct q-by-q accumulation
            const int b_mu = std::min(nmu, std::max(1, static_cast<int>(mk_cap / std::max<std::size_t>(1, 3ULL * static_cast<std::size_t>(nfft) * sizeof(T)))));
            T* d_Po_tmp = ar.alloc<T>(static_cast<i64>(nfft) * b_mu);
            T* d_Pv_tmp = ar.alloc<T>(static_cast<i64>(nfft) * b_mu);
            T* d_Mr = ar.alloc<T>(static_cast<i64>(nfft) * b_mu);
            for (int mu0 = 0; mu0 < nmu; mu0 += b_mu) {
              const int bm = std::min(b_mu, nmu - mu0);
              const i64 bm_nfft = static_cast<i64>(bm) * nfft;
              for (int qi = 0; qi < nk; ++qi) {
                const int ng_q = ctx.spheres[qi].ng();
                if (ng_q == 0) continue;
                root.zero(d_Mr, static_cast<std::size_t>(bm_nfft) * sizeof(T));
                for (int sp = 0; sp < nspin; ++sp) {
                  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
                  const int nact = ctx.sb[sp].n_act;
                  if (no == 0 || nv == 0) continue;
                  const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
                  const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;
                  for (int k1 = 0; k1 < nk; ++k1) {
                    const int k2 = ctx.slot[shifted_idx(ctx.pos[k1], ctx.pos[qi], 1, ctx.mesh)];
                    const T* po1 = d_psi_o_t[sp] + static_cast<i64>(k1) * nmu * no + mu0;
                    const T* pv2 = d_psi_v_t[sp] + static_cast<i64>(k2) * nmu * nv + mu0;
                    if (cache_orbs) {
                      isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, no, tone,
                                         d_orb_cache[sp] + (static_cast<i64>(k1) * nact + o_off) * nfft, static_cast<int>(nfft), 0,
                                         po1, nmu, 0, tzero, d_Po_tmp, static_cast<int>(nfft), 0, 1);
                      isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, nv, tone,
                                         d_orb_cache[sp] + (static_cast<i64>(k2) * nact + v_off) * nfft, static_cast<int>(nfft), 0,
                                         pv2, nmu, 0, tzero, d_Pv_tmp, static_cast<int>(nfft), 0, 1);
                    } else {
                      root.zero(d_Po_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(T));
                      root.zero(d_Pv_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(T));
                      for (int i0 = 0; i0 < no; i0 += chunk_b) {
                        const int ci = std::min(chunk_b, no - i0);
                        fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k1, ctx.sb[sp].o_lo + i0, ci, d_orb_tmp);
                        isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, ci, tone,
                                           d_orb_tmp, static_cast<int>(nfft), 0, po1 + static_cast<i64>(i0) * nmu, nmu, 0,
                                           tone, d_Po_tmp, static_cast<int>(nfft), 0, 1);
                      }
                      for (int a0 = 0; a0 < nv; a0 += chunk_b) {
                        const int ca = std::min(chunk_b, nv - a0);
                        fetch_bloch_orbs_t<T>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k2, ctx.sb[sp].v_lo + a0, ca, d_orb_tmp);
                        isdf_exact_gemm<T>(root, 'N', 'C', static_cast<int>(nfft), bm, ca, tone,
                                           d_orb_tmp, static_cast<int>(nfft), 0, pv2 + static_cast<i64>(a0) * nmu, nmu, 0,
                                           tone, d_Pv_tmp, static_cast<int>(nfft), 0, 1);
                      }
                    }
                    parallel_for(root, bm_nfft, [=] __device__(i64 t) {
                      d_Mr[t] = d_Mr[t] + IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(d_Po_tmp[t]), d_Pv_tmp[t]);
                    });
                  }
                }
                const Vec3 qv = ctx.spheres[qi].q;
                const double qx = -kTwoPi * qv[0] / static_cast<double>(nx);
                const double qy = -kTwoPi * qv[1] / static_cast<double>(ny);
                const double qz = -kTwoPi * qv[2] / static_cast<double>(nz);
                const i32* bins_q = d_all_bins + q_bin_off[qi] * bin_stride;
                c64* dst_q = d_M_g_all + q_mg_off[qi];
                if constexpr (!is_fp64) {
                  const int max_box = use_slab_lr ? (2 * wf.batch()) : wf.batch();
                  for (int j0 = 0; j0 < bm; j0 += max_box) {
                    const int cf = std::min(bm - j0, max_box);
                    if (use_slab_lr) {
                      parallel_for(root, static_cast<i64>(cf) * nfft, [=] __device__(i64 t) {
                        const i64 c = t / nfft;
                        const i64 r = t - c * nfft;
                        const i64 x = r / nyz;
                        const i64 yz = r - x * nyz;
                        const int iz = static_cast<int>(yz % nz);
                        const int iy = static_cast<int>(yz / nz);
                        const double ang = qx * static_cast<double>(x) + qy * iy + qz * iz;
                        fft_box32[(x * cf + c) * nyz + yz] = d_Mr[(j0 + c) * nfft + r] * c32{static_cast<float>(cos(ang)), static_cast<float>(sin(ang))};
                      });
                      wf.fft().slab<float>(fft_box32, cf, mx_lr, false);
                      parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                        const i64 c = t / ng_q;
                        const i64 g = t - c * ng_q;
                        const c32 v = fft_box32[(static_cast<i64>(bins_q[2 * g + 0]) * cf + c) * nyz + bins_q[2 * g + 1]];
                        dst_q[(mu0 + j0 + c) * ng_q + g] = c64{static_cast<double>(v.re) * inv_nfft, static_cast<double>(v.im) * inv_nfft};
                      });
                    } else {
                      parallel_for(root, static_cast<i64>(cf) * nfft, [=] __device__(i64 t) {
                        const i64 c = t / nfft;
                        const i64 r = t - c * nfft;
                        const int iz = static_cast<int>(r % nz);
                        const i64 tmp = r / nz;
                        const int iy = static_cast<int>(tmp % ny);
                        const int ix = static_cast<int>(tmp / ny);
                        const double ang = qx * ix + qy * iy + qz * iz;
                        fft_box32[t] = d_Mr[(j0 + c) * nfft + r] * c32{static_cast<float>(cos(ang)), static_cast<float>(sin(ang))};
                      });
                      wf.fft().forward(fft_box32, cf);
                      parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                        const i64 c = t / ng_q;
                        const i64 g = t - c * ng_q;
                        const c32 v = fft_box32[c * nfft + bins_q[g]];
                        dst_q[(mu0 + j0 + c) * ng_q + g] = c64{static_cast<double>(v.re) * inv_nfft, static_cast<double>(v.im) * inv_nfft};
                      });
                    }
                  }
                } else {
                  for (int j0 = 0; j0 < bm; j0 += wf.batch()) {
                    const int cf = std::min(bm - j0, wf.batch());
                    parallel_for(root, static_cast<i64>(cf) * nfft, [=] __device__(i64 t) {
                      const i64 c = t / nfft;
                      const i64 r = t - c * nfft;
                      const int iz = static_cast<int>(r % nz);
                      const i64 tmp = r / nz;
                      const int iy = static_cast<int>(tmp % ny);
                      const int ix = static_cast<int>(tmp / ny);
                      const double ang = qx * ix + qy * iy + qz * iz;
                      fft_box64[t] = d_Mr[(j0 + c) * nfft + r] * c64{cos(ang), sin(ang)};
                    });
                    wf.fft().forward(fft_box64, cf);
                    parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                      const i64 c = t / ng_q;
                      const i64 g = t - c * ng_q;
                      dst_q[(mu0 + j0 + c) * ng_q + g] = fft_box64[c * nfft + bins_q[g]] * inv_nfft;
                    });
                  }
                }
              }
            }
          }
        }

        if (prof) {
          const double tp = isdf_now_s(root, prof);
          t_s2_mg = tp - t_p0;
          t_p0 = tp;
        }

        // 3) Solve particle-hole-symmetrized ISDF normal equations + SVD compress B_Z -> build Z_R or Path 4A-Bloch B_Z_all!
        bool want_mo_bloch = false;
        {
          const char* mo_env = std::getenv("LOUPDFT_ISDF_MO_FAST");
          const bool allow_mo = (mo_env == nullptr || mo_env[0] == '\0' || mo_env[0] != '0');
          if (allow_mo && nk > 1 && ctx.ng_lr_max > 0) {
            i64 tot_nov = 0, max_nov = 0, max_no = 0;
            for (int sp = 0; sp < nspin; ++sp) {
              const i64 nov_sp = static_cast<i64>(ctx.sb[sp].no) * ctx.sb[sp].nv;
              tot_nov += nov_sp;
              max_nov = std::max(max_nov, nov_sp);
              max_no = std::max(max_no, static_cast<i64>(ctx.sb[sp].no));
            }
            const int rz_est = (ctx.lr_tol > 0.0) ? std::max(1, (ctx.ng_lr_max * 2) / 5) : ctx.ng_lr_max;
            const std::size_t mb_est_bytes =
                static_cast<std::size_t>(nk) * nk * static_cast<std::size_t>(rz_est) *
                static_cast<std::size_t>(tot_nov) * sizeof(T);
            const std::size_t pair_min_bytes = 2ULL * static_cast<std::size_t>(max_nov) * max_nov * sizeof(T);
            const std::size_t dev_cap = root.arena().capacity();
            const double work_4a = static_cast<double>(nk) * static_cast<double>(max_nov) * static_cast<double>(max_nov);
            const double work_4b = 4.0 * static_cast<double>(ctx.ntau + ctx.nomega) *
                                   static_cast<double>(nmu) * static_cast<double>(nmu) *
                                   static_cast<double>(std::max<i64>(1, max_no));
            want_mo_bloch = (mb_est_bytes <= std::min<std::size_t>(256ULL << 20, dev_cap / 4)) &&
                            (pair_min_bytes <= std::min<std::size_t>(256ULL << 20, dev_cap / 3)) &&
                            (work_4a <= work_4b);
          }
        }

        c64* d_Z_p = ar.alloc_zero<c64>(nmu2 * nk);
        c64* d_G_sym = ar.alloc<c64>(nmu2);
        c64* d_Z_tmp = ar.alloc<c64>(nmu2);
        c64* d_M_sym = (ctx.ng_lr_max > 0) ? ar.alloc<c64>(static_cast<i64>(ctx.ng_lr_max) * nmu) : nullptr;
        c64* d_zeta_tmp = (ctx.ng_lr_max > 0) ? ar.alloc<c64>(static_cast<i64>(ctx.ng_lr_max) * nmu) : nullptr;
        double* d_v_lr = (ctx.ng_lr_max > 0) ? ar.alloc<double>(ctx.ng_lr_max) : nullptr;
        double* d_gain_q = (ctx.ng_lr_max > 0) ? ar.alloc<double>(ctx.ng_lr_max) : nullptr;
        i32* d_inv_q = (ctx.ng_lr_max > 0) ? ar.alloc<i32>(ctx.ng_lr_max) : nullptr;

        std::vector<int> raw_r_Z(nk, 0);
        std::vector<std::vector<T>> raw_B_Z_all(nk);

        for (int qi = 0; qi < nk; ++qi) {
          const int qn = ctx.neg_q[qi];
          if (qi > qn) continue;
          const auto& spq = ctx.spheres[qi];
          const int ng_q = spq.ng();
          if (ng_q == 0) continue;

          const int qc_i = ctx.inv_slot[qi];
          const int qc_n = ctx.inv_slot[qn];
          parallel_for(root, nmu2, [=] __device__(i64 t) {
            d_G_sym[t] = d_G_R[t * nk + qc_i] + conj(d_G_R[t * nk + qc_n]);
          });
          root.upload(d_inv_q, spq.inv_g.data(), spq.inv_g.size() * sizeof(i32));
          const c64* src_i = d_M_g_all + q_mg_off[qi];
          const c64* src_n = d_M_g_all + q_mg_off[qn];
          parallel_for(root, static_cast<i64>(ng_q) * nmu, [=] __device__(i64 t) {
            const i64 col = t / ng_q;
            const i64 g = t - col * ng_q;
            d_M_sym[t] = src_i[t] + conj(src_n[col * ng_q + d_inv_q[g]]);
          });

          std::vector<double> h_v(ng_q);
          for (int g = 0; g < ng_q; ++g) h_v[g] = spq.gain[g] * spq.gain[g];
          root.upload(d_v_lr, h_v.data(), h_v.size() * sizeof(double));
          root.upload(d_gain_q, spq.gain.data(), spq.gain.size() * sizeof(double));

          const int ibz_i = q_to_ibz[qi];
          const int ibz_n = (qn != qi) ? q_to_ibz[qn] : -1;
          const bool need_zeta = (ibz_i >= 0 || ibz_n >= 0 || (want_mo_bloch && qi != qn));

          isdf_solve_zeta_and_z_complex(root, ng_q, nmu, tikhonov, d_M_sym, d_G_sym, d_v_lr,
                                        need_zeta ? d_zeta_tmp : nullptr, d_Z_tmp);

          parallel_for(root, nmu2, [=] __device__(i64 t) {
            d_Z_p[t * nk + qc_i] = d_Z_tmp[t];
            if (qc_n != qc_i) d_Z_p[t * nk + qc_n] = conj(d_Z_tmp[t]);
          });

          int r_B_loc = 0;
          std::vector<c64> B_Z_loc;
          std::vector<double> B_s_loc;
          if (need_zeta) {
            parallel_for(root, static_cast<i64>(ng_q) * nmu, [=] __device__(i64 t) {
              d_zeta_tmp[t] = d_zeta_tmp[t] * d_gain_q[t % ng_q];
            });
            compress_zeta_w_svd<c64>(root, ng_q, nmu, ctx.lr_tol, d_zeta_tmp, d_Z_tmp,
                                     r_B_loc, B_Z_loc, B_s_loc);
            if (ibz_i >= 0) {
              pay.h_r_B[ibz_i] = r_B_loc;
              pay.h_B_Z_ibz[ibz_i] = B_Z_loc;
              pay.h_B_s_ibz[ibz_i] = B_s_loc;
            }
            if (ibz_n >= 0) {
              // Z(-q) == conj(Z(q)) and zeta_w(-q) == P_inv * conj(zeta_w(q)) -> conj(B_Z(q)) is exact with ZERO 2nd SVD!
              pay.h_r_B[ibz_n] = r_B_loc;
              pay.h_B_Z_ibz[ibz_n].resize(B_Z_loc.size());
              for (std::size_t idx = 0; idx < B_Z_loc.size(); ++idx) pay.h_B_Z_ibz[ibz_n][idx] = conj(B_Z_loc[idx]);
              pay.h_B_s_ibz[ibz_n] = B_s_loc;
            }
          }

          // Extract phase-consistent Coulomb factor B_Z_all[p] satisfying B_Z_all[-p] == conj(B_Z_all[p]) universally!
          if (want_mo_bloch) {
            if (qi == qn) {
              // Self-inverse p (2p == 0 mod G): Z(p) is EXACTLY real symmetric -> real eigendecomposition guarantees
              // purely real B_Z_all[p] so conj(B_Z_all[p]) == B_Z_all[p] identically!
              std::vector<c64> h_Zc(static_cast<std::size_t>(nmu2));
              root.download(h_Zc.data(), d_Z_tmp, h_Zc.size() * sizeof(c64));
              std::vector<double> h_Zr(static_cast<std::size_t>(nmu2));
              for (std::size_t idx = 0; idx < h_Zc.size(); ++idx) h_Zr[idx] = h_Zc[idx].re;
              std::vector<double> h_s(nmu, 0.0);
              eigendecompose_batch_host<double>(root, nmu, 1, h_Zr.data(), h_s.data());
              const double s_max = std::max(0.0, h_s[nmu - 1]);
              const double cut = (ctx.lr_tol > 0.0) ? (std::min(1.0e-6, ctx.lr_tol * 10.0) * s_max)
                                                    : (1.0e-15 * s_max);
              int first_z = nmu;
              for (int c = 0; c < nmu; ++c) {
                if (h_s[c] >= cut && h_s[c] > 0.0) {
                  first_z = c;
                  break;
                }
              }
              const int rz = nmu - first_z;
              raw_r_Z[qi] = rz;
              if (rz > 0) {
                raw_B_Z_all[qi].resize(static_cast<std::size_t>(rz) * nmu);
                for (int r = 0; r < rz; ++r) {
                  const double sv = std::sqrt(std::max(0.0, h_s[first_z + r]));
                  const double* u_col = h_Zr.data() + static_cast<std::size_t>(first_z + r) * nmu;
                  for (int mu = 0; mu < nmu; ++mu) {
                    raw_B_Z_all[qi][static_cast<std::size_t>(mu) * rz + r] =
                        IsdfTraits<T>::from_q(c64{sv * u_col[mu], 0.0});
                  }
                }
              }
            } else if (r_B_loc > 0) {
              int first_z = 0;
              if (ctx.lr_tol > 0.0 && !B_s_loc.empty()) {
                const double s_max = std::max(0.0, B_s_loc[r_B_loc - 1]);
                const double cut = std::min(1.0e-6, ctx.lr_tol * 10.0) * s_max;
                first_z = r_B_loc;
                for (int c = 0; c < r_B_loc; ++c) {
                  if (B_s_loc[c] >= cut) {
                    first_z = c;
                    break;
                  }
                }
              }
              const int rz = r_B_loc - first_z;
              raw_r_Z[qi] = rz;
              raw_r_Z[qn] = rz;
              if (rz > 0) {
                raw_B_Z_all[qi].resize(static_cast<std::size_t>(rz) * nmu);
                raw_B_Z_all[qn].resize(static_cast<std::size_t>(rz) * nmu);
                for (int mu = 0; mu < nmu; ++mu) {
                  for (int r = 0; r < rz; ++r) {
                    const T v = IsdfTraits<T>::from_q(B_Z_loc[static_cast<std::size_t>(mu) * r_B_loc + (first_z + r)]);
                    raw_B_Z_all[qi][static_cast<std::size_t>(mu) * rz + r] = v;
                    raw_B_Z_all[qn][static_cast<std::size_t>(mu) * rz + r] = IsdfTraits<T>::conj_v(v);
                  }
                }
              }
            }
          }
        }

        if (want_mo_bloch) {
          int rz_max = 0;
          for (int p = 0; p < nk; ++p) rz_max = std::max(rz_max, raw_r_Z[p]);
          i64 tot_nov = 0;
          for (int sp = 0; sp < nspin; ++sp) tot_nov += static_cast<i64>(ctx.sb[sp].no) * ctx.sb[sp].nv;
          const std::size_t actual_mb_bytes =
              static_cast<std::size_t>(nk) * nk * static_cast<std::size_t>(rz_max) *
              static_cast<std::size_t>(tot_nov) * sizeof(T);
          const std::size_t dev_cap = root.arena().capacity();
          if (rz_max > 0 && actual_mb_bytes <= std::min<std::size_t>(256ULL << 20, dev_cap / 4)) {
            pay.use_bloch_mo_fast = true;
            pay.r_Z_max = rz_max;
            pay.h_B_Z_all.assign(static_cast<std::size_t>(nk) * rz_max * nmu, IsdfTraits<T>::zero());
            for (int p = 0; p < nk; ++p) {
              const int rz = raw_r_Z[p];
              if (rz <= 0) continue;
              T* dst_p = pay.h_B_Z_all.data() + static_cast<std::size_t>(p) * rz_max * nmu;
              for (int mu = 0; mu < nmu; ++mu) {
                for (int r = 0; r < rz; ++r) {
                  dst_p[static_cast<std::size_t>(mu) * rz_max + r] =
                      raw_B_Z_all[p][static_cast<std::size_t>(mu) * rz + r];
                }
              }
            }
          }
        }

        // Save body-only Z(p = 0) and Z_R (only needed when Path 4B k-FFT fallback is active!)
        if (!pay.use_bloch_mo_fast) {
          const int q0_code = ctx.inv_slot[ctx.slot[0]];
          T* d_Z0_t = ar.alloc<T>(nmu2);
          parallel_for(root, nmu2, [=] __device__(i64 t) { d_Z0_t[t] = IsdfTraits<T>::from_q(d_Z_p[t * nk + q0_code]); });
          pay.h_Z0.resize(static_cast<std::size_t>(nmu2));
          root.download(pay.h_Z0.data(), d_Z0_t, pay.h_Z0.size() * sizeof(T));

          // 3D k-FFT Z(p) -> Z_hat(R) -> transpose to [nk][nmu x nmu] (R outermost, lam fastest) in T!
          isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/false, d_Z_p);
          T* d_ZR_t = ar.alloc<T>(nmu2 * nk);
          parallel_for(root, nmu2 * nk, [=] __device__(i64 t) {
            const i64 R = t / nmu2;
            const i64 m = t - R * nmu2;
            d_ZR_t[t] = IsdfTraits<T>::from_q(d_Z_p[m * nk + R]);
          });
          pay.h_Z_R.resize(static_cast<std::size_t>(nmu2) * nk);
          root.download(pay.h_Z_R.data(), d_ZR_t, pay.h_Z_R.size() * sizeof(T));
        }
        if (prof) {
          const double tp = isdf_now_s(root, prof);
          t_s2_solve = tp - t_p0;
          t_p0 = tp;
        }
      }
    }

    // =========================================================================
    // STEP 3: O(N_k N_tau N_b N_mu^2) Space-Time Minimax Polarizability ->
    //         Immediate GPU Projection into Reduced Q_red(q_ibz, iw) [r_B x r_B]!
    // =========================================================================
    pay.h_Q_red_ibz.resize(nq_ibz);
    for (int oi = 0; oi < nq_ibz; ++oi) {
      const i64 rb = pay.h_r_B[oi];
      pay.h_Q_red_ibz[oi].assign(static_cast<std::size_t>(ctx.nomega) * static_cast<std::size_t>(rb * rb), qzero);
    }

    // Identify Gamma orbit index (if present) for static q = 0 Q_stat_red0 (eps_inf)
    int gamma_oi = -1;
    for (int oi = 0; oi < nq_ibz; ++oi) {
      const int qi = ctx.q_orbits[oi].q_idx;
      if (ctx.pos[qi][0] == 0 && ctx.pos[qi][1] == 0 && ctx.pos[qi][2] == 0) {
        gamma_oi = oi;
        break;
      }
    }
    const int r_B0 = (gamma_oi >= 0) ? pay.h_r_B[gamma_oi] : 0;

    if (ctx.use_direct_omega) {
      // Exact FP64 direct sum at Gauss-Legendre omega_m (nk == 1 && max_no <= 4 -> 1-e H-atom!)
      ArenaScope pi_sc(ar);
      const double gs_eff = is_real ? (2.0 * ctx.g_s) : ctx.g_s;
      const int r_B = pay.h_r_B[0];
      if (r_B > 0) {
        QScalar* d_BZ0 = ar.alloc<QScalar>(static_cast<i64>(r_B) * nmu);
        root.upload(d_BZ0, pay.h_B_Z_ibz[0].data(), pay.h_B_Z_ibz[0].size() * sizeof(QScalar));
        QScalar* d_Pi = ar.alloc<QScalar>(nmu2);
        QScalar* d_tmp = ar.alloc<QScalar>(static_cast<i64>(r_B) * nmu);
        QScalar* d_Q = ar.alloc<QScalar>(static_cast<i64>(r_B) * r_B);

        const int n_eval = ctx.do_hw ? (ctx.nomega + 1) : ctx.nomega;  // extra slot iw == nomega -> static w2 = 0
        for (int iw = 0; iw < n_eval; ++iw) {
          const bool is_stat = (iw == ctx.nomega);
          const double w2 = is_stat ? 0.0 : (ctx.omegas[iw] * ctx.omegas[iw]);
          root.zero(d_Pi, static_cast<std::size_t>(nmu2) * sizeof(QScalar));
          for (int sp = 0; sp < nspin; ++sp) {
            const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
            const i64 nov = static_cast<i64>(no) * nv;
            if (nov == 0) continue;
            ArenaScope sp_sc(ar);
            std::vector<double> h_sf(nov, 0.0);
            for (int i = 0; i < no; ++i) {
              for (int a = 0; a < nv; ++a) {
                const double df = ctx.h_fo[sp][i] - ctx.h_fv[sp][a];
                const double de = ctx.h_ev[sp][a] - ctx.h_eo[sp][i];
                if (df > 1.0e-12 && de > 1.0e-10) {
                  h_sf[static_cast<std::size_t>(i) * nv + a] = std::sqrt(gs_eff * df * de / (de * de + w2));
                }
              }
            }
            double* d_sf = ar.alloc<double>(nov);
            root.upload(d_sf, h_sf.data(), h_sf.size() * sizeof(double));
            QScalar* d_V = ar.alloc<QScalar>(static_cast<i64>(nmu) * nov);
            const QScalar* po = d_psi_o[sp];
            const QScalar* pv = d_psi_v[sp];
            parallel_for(root, static_cast<i64>(nmu) * nov, [=] __device__(i64 t) {
              const i64 col = t / nmu;
              const i64 mu = t - col * nmu;
              const int i = static_cast<int>(col / nv);
              const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
              d_V[t] = q_scale(q_conj_mul(po[mu + static_cast<i64>(i) * nmu], pv[mu + static_cast<i64>(a) * nmu]), d_sf[col]);
            });
            gemm_batched(root, 'N', trans_H, nmu, nmu, static_cast<int>(nov), qone,
                         d_V, nmu, 0, d_V, nmu, 0, qone, d_Pi, nmu, 0, 1);
            if constexpr (!is_real) {
              parallel_for(root, static_cast<i64>(nmu) * nov, [=] __device__(i64 t) {
                const i64 col = t / nmu;
                const i64 mu = t - col * nmu;
                const int i = static_cast<int>(col / nv);
                const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
                d_V[t] = q_scale(q_conj_mul(pv[mu + static_cast<i64>(a) * nmu], po[mu + static_cast<i64>(i) * nmu]), d_sf[col]);
              });
              gemm_batched(root, 'N', 'C', nmu, nmu, static_cast<int>(nov), qone,
                           d_V, nmu, 0, d_V, nmu, 0, qone, d_Pi, nmu, 0, 1);
            }
          }
          isdf_exact_gemm<QScalar>(root, 'N', 'N', r_B, nmu, nmu, qone, d_BZ0, r_B, 0, d_Pi, nmu, 0, qzero, d_tmp, r_B, 0, 1);
          isdf_exact_gemm<QScalar>(root, 'N', trans_H, r_B, r_B, nmu, qone, d_tmp, r_B, 0, d_BZ0, r_B, 0, qzero, d_Q, r_B, 0, 1);
          if (is_stat) {
            pay.h_Q_stat_red0.resize(static_cast<std::size_t>(r_B) * r_B);
            root.download(pay.h_Q_stat_red0.data(), d_Q, pay.h_Q_stat_red0.size() * sizeof(QScalar));
          } else {
            root.download(pay.h_Q_red_ibz[0].data() + static_cast<std::size_t>(iw) * static_cast<std::size_t>(r_B) * r_B,
                          d_Q, static_cast<std::size_t>(r_B) * r_B * sizeof(QScalar));
          }
        }
      }
    } else {
      // Space-time minimax O(N_k N_tau N_b N_mu^2) in exact 24-bit FP32/FP64 with IMMEDIATE GPU projection to Q_tau [r_B x r_B]!
      ArenaScope pi_sc(ar);
      const int ntau = ctx.ntau;
      const int nom = ctx.nomega;

      // Upload B_Z_t[oi] [r_B x nmu] for all IBZ orbits
      std::vector<T*> d_BZ_t(nq_ibz, nullptr);
      int max_r_B = 0;
      for (int oi = 0; oi < nq_ibz; ++oi) {
        const int r_B = pay.h_r_B[oi];
        max_r_B = std::max(max_r_B, r_B);
        if (r_B <= 0) continue;
        const std::size_t cnt = static_cast<std::size_t>(r_B) * nmu;
        if constexpr (is_fp64) {
          d_BZ_t[oi] = ar.alloc<T>(static_cast<i64>(cnt));
          root.upload(d_BZ_t[oi], pay.h_B_Z_ibz[oi].data(), cnt * sizeof(T));
        } else {
          std::vector<T> h_tmp(cnt);
          for (std::size_t i = 0; i < cnt; ++i) h_tmp[i] = IsdfTraits<T>::from_q(pay.h_B_Z_ibz[oi][i]);
          d_BZ_t[oi] = ar.alloc<T>(static_cast<i64>(cnt));
          root.upload(d_BZ_t[oi], h_tmp.data(), cnt * sizeof(T));
        }
      }

      // Pre-upload energies & occupations ONCE (zero per-(t,k) H2D syncs!)
      std::array<double*, 2> d_eo_s{nullptr, nullptr}, d_fo_s{nullptr, nullptr};
      std::array<double*, 2> d_ev_s{nullptr, nullptr}, d_fv_s{nullptr, nullptr};
      std::array<double*, 2> d_ea_s{nullptr, nullptr}, d_fa_s{nullptr, nullptr};
      int max_nact = 0;
      for (int sp = 0; sp < nspin; ++sp) {
        if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
        max_nact = std::max(max_nact, ctx.sb[sp].n_act);
        if (ctx.is_clean_insulator) {
          d_eo_s[sp] = ar.alloc<double>(static_cast<i64>(nk) * ctx.sb[sp].no);
          d_fo_s[sp] = ar.alloc<double>(static_cast<i64>(nk) * ctx.sb[sp].no);
          d_ev_s[sp] = ar.alloc<double>(static_cast<i64>(nk) * ctx.sb[sp].nv);
          d_fv_s[sp] = ar.alloc<double>(static_cast<i64>(nk) * ctx.sb[sp].nv);
          root.upload(d_eo_s[sp], ctx.h_eo[sp].data(), ctx.h_eo[sp].size() * sizeof(double));
          root.upload(d_fo_s[sp], ctx.h_fo[sp].data(), ctx.h_fo[sp].size() * sizeof(double));
          root.upload(d_ev_s[sp], ctx.h_ev[sp].data(), ctx.h_ev[sp].size() * sizeof(double));
          root.upload(d_fv_s[sp], ctx.h_fv[sp].data(), ctx.h_fv[sp].size() * sizeof(double));
        } else {
          d_ea_s[sp] = ar.alloc<double>(static_cast<i64>(nk) * ctx.sb[sp].n_act);
          d_fa_s[sp] = ar.alloc<double>(static_cast<i64>(nk) * ctx.sb[sp].n_act);
          root.upload(d_ea_s[sp], ctx.h_e_act[sp].data(), ctx.h_e_act[sp].size() * sizeof(double));
          root.upload(d_fa_s[sp], ctx.h_f_act[sp].data(), ctx.h_f_act[sp].size() * sizeof(double));
        }
      }

      // Compact host Q_tau [nq_ibz][ntau][r_B * r_B] (30x-80x smaller than Pi_tau!)
      std::vector<std::vector<QScalar>> h_Q_tau(nq_ibz);
      for (int oi = 0; oi < nq_ibz; ++oi) {
        const i64 rb = pay.h_r_B[oi];
        h_Q_tau[oi].assign(static_cast<std::size_t>(ntau) * static_cast<std::size_t>(rb * rb), qzero);
      }

      const int n_pairs_st = ctx.is_clean_insulator ? 1 : 2;
      const int psc_cols = ctx.is_clean_insulator ? std::max(1, std::max(max_no, max_nv)) : std::max(1, max_nact);
      T* d_Psc = ar.alloc<T>(static_cast<i64>(nk) * nmu * psc_cols);
      T* d_mat_all = ar.alloc<T>(nmu2 * nk);
      T* d_Gl_k = ar.alloc<T>(nmu2 * nk);
      T* d_Gg_k = ar.alloc<T>(nmu2 * nk);
      T* d_Pi_q = ar.alloc<T>(nmu2 * nk);
      T* d_Pi_oi = ar.alloc<T>(nmu2);
      T* d_Q_tmp = (max_r_B > 0) ? ar.alloc<T>(static_cast<i64>(max_r_B) * nmu) : nullptr;
      T* d_Q_out = (max_r_B > 0) ? ar.alloc<T>(static_cast<i64>(max_r_B) * max_r_B) : nullptr;
      std::vector<T> h_Q_buf(static_cast<std::size_t>(std::max(1, max_r_B)) * std::max(1, max_r_B));

      for (int t = 0; t < ntau; ++t) {
        const double tau = ctx.taus[t];
        root.zero(d_Pi_q, static_cast<std::size_t>(nmu2) * nk * sizeof(T));

        for (int sp = 0; sp < nspin; ++sp) {
          const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv, nact = ctx.sb[sp].n_act;
          if (no == 0 || nv == 0 || nact == 0) continue;
          const double mu_e = ctx.mu_spin[sp];

          if (ctx.is_clean_insulator) {
            // Fast clean-insulator path: nk-batched k = no (occupied) & k = nv (virtual)!
            const T* po = d_psi_o_t[sp];
            const T* pv = d_psi_v_t[sp];
            const double* eo = d_eo_s[sp];
            const double* fo = d_fo_s[sp];
            const double* ev = d_ev_s[sp];
            const double* fv = d_fv_s[sp];
            parallel_for(root, static_cast<i64>(nk) * no * nmu, [=] __device__(i64 idx) {
              const i64 col = idx / nmu;
              const double f = fo[col];
              const double e = eo[col];
              const double w = (f > 1.0e-15) ? sqrt(f * exp(tau * (e - mu_e))) : 0.0;
              d_Psc[idx] = IsdfTraits<T>::scale_real(po[idx], w);
            });
            isdf_exact_gemm<T>(root, 'N', trans_H, nmu, nmu, no, tone,
                               d_Psc, nmu, static_cast<i64>(nmu) * no,
                               d_Psc, nmu, static_cast<i64>(nmu) * no,
                               tzero, d_mat_all, nmu, nmu2, nk);
            if (nk == 1) {
              parallel_for(root, nmu2, [=] __device__(i64 i) { d_Gl_k[i] = IsdfTraits<T>::conj_v(d_mat_all[i]); });
            } else {
              launch_transpose_nk_to_m<T>(root, d_mat_all, d_Gl_k, d_slot_dev, nk, nmu2, /*do_conj=*/true);
            }

            parallel_for(root, static_cast<i64>(nk) * nv * nmu, [=] __device__(i64 idx) {
              const i64 col = idx / nmu;
              const double f = fv[col];
              const double e = ev[col];
              const double w = (1.0 - f > 1.0e-15) ? sqrt(exp(-tau * (e - mu_e))) : 0.0;
              d_Psc[idx] = IsdfTraits<T>::scale_real(pv[idx], w);
            });
            isdf_exact_gemm<T>(root, 'N', trans_H, nmu, nmu, nv, tone,
                               d_Psc, nmu, static_cast<i64>(nmu) * nv,
                               d_Psc, nmu, static_cast<i64>(nmu) * nv,
                               tzero, d_mat_all, nmu, nmu2, nk);
            if (nk == 1) {
              root.copy(d_Gg_k, d_mat_all, static_cast<std::size_t>(nmu2) * sizeof(T));
            } else {
              launch_transpose_nk_to_m<T>(root, d_mat_all, d_Gg_k, d_slot_dev, nk, nmu2, /*do_conj=*/false);
            }

            const double term_sign = ctx.g_s;
            if (nk == 1) {
              parallel_for(root, nmu2, [=] __device__(i64 i) {
                d_Pi_q[i] = d_Pi_q[i] + IsdfTraits<T>::scale_real(IsdfTraits<T>::mul_v(d_Gl_k[i], d_Gg_k[i]), term_sign);
              });
            } else {
              if constexpr (!is_real) {
                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_Gl_k);
                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/false, d_Gg_k);
                parallel_for(root, nmu2 * nk, [=] __device__(i64 i) {
                  d_Pi_q[i] = d_Pi_q[i] + IsdfTraits<T>::scale_real(d_Gl_k[i] * d_Gg_k[i], term_sign);
                });
              }
            }
          } else {
            // Smeared metal path: 2-term B->A batched over ALL nk!
            const T* pa = d_psi_act_t[sp];
            const double* ea = d_ea_s[sp];
            const double* fa = d_fa_s[sp];
            for (int pterm = 0; pterm < n_pairs_st; ++pterm) {
              const double term_sign = (pterm == 0) ? ctx.g_s : (-ctx.g_s);
              parallel_for(root, static_cast<i64>(nk) * nact * nmu, [=] __device__(i64 idx) {
                const i64 col = idx / nmu;
                const double e = ea[col];
                const double f = fa[col];
                double w = 0.0;
                if (e <= mu_e) {
                  const double wf_b = (pterm == 0) ? f : 1.0;
                  if (wf_b > 1.0e-15) w = sqrt(wf_b * exp(tau * (e - mu_e)));
                }
                d_Psc[idx] = IsdfTraits<T>::scale_real(pa[idx], w);
              });
              isdf_exact_gemm<T>(root, 'N', trans_H, nmu, nmu, nact, tone,
                                 d_Psc, nmu, static_cast<i64>(nmu) * nact,
                                 d_Psc, nmu, static_cast<i64>(nmu) * nact,
                                 tzero, d_mat_all, nmu, nmu2, nk);
              if (nk == 1) {
                parallel_for(root, nmu2, [=] __device__(i64 i) { d_Gl_k[i] = IsdfTraits<T>::conj_v(d_mat_all[i]); });
              } else {
                launch_transpose_nk_to_m<T>(root, d_mat_all, d_Gl_k, d_slot_dev, nk, nmu2, /*do_conj=*/true);
              }

              parallel_for(root, static_cast<i64>(nk) * nact * nmu, [=] __device__(i64 idx) {
                const i64 col = idx / nmu;
                const double e = ea[col];
                const double f = fa[col];
                double w = 0.0;
                if (e > mu_e) {
                  const double wf_a = (pterm == 0) ? 1.0 : f;
                  if (wf_a > 1.0e-15) w = sqrt(wf_a * exp(-tau * (e - mu_e)));
                }
                d_Psc[idx] = IsdfTraits<T>::scale_real(pa[idx], w);
              });
              isdf_exact_gemm<T>(root, 'N', trans_H, nmu, nmu, nact, tone,
                                 d_Psc, nmu, static_cast<i64>(nmu) * nact,
                                 d_Psc, nmu, static_cast<i64>(nmu) * nact,
                                 tzero, d_mat_all, nmu, nmu2, nk);
              if (nk == 1) {
                root.copy(d_Gg_k, d_mat_all, static_cast<std::size_t>(nmu2) * sizeof(T));
              } else {
                launch_transpose_nk_to_m<T>(root, d_mat_all, d_Gg_k, d_slot_dev, nk, nmu2, /*do_conj=*/false);
              }

              if (nk == 1) {
                parallel_for(root, nmu2, [=] __device__(i64 i) {
                  d_Pi_q[i] = d_Pi_q[i] + IsdfTraits<T>::scale_real(IsdfTraits<T>::mul_v(d_Gl_k[i], d_Gg_k[i]), term_sign);
                });
              } else {
                if constexpr (!is_real) {
                  isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_Gl_k);
                  isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/false, d_Gg_k);
                  parallel_for(root, nmu2 * nk, [=] __device__(i64 i) {
                    d_Pi_q[i] = d_Pi_q[i] + IsdfTraits<T>::scale_real(d_Gl_k[i] * d_Gg_k[i], term_sign);
                  });
                }
              }
            }
          }
        }

        if (nk > 1) {
          if constexpr (!is_real) {
            isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_Pi_q);
            const double inv_nk = 1.0 / static_cast<double>(nk);
            parallel_for(root, nmu2 * nk, [=] __device__(i64 i) { d_Pi_q[i] = IsdfTraits<T>::scale_real(d_Pi_q[i], inv_nk); });
          }
        }

        // Immediate GPU projection Pi_oi -> Q_tau[oi, t] = B_Z[oi] * Pi_oi * B_Z[oi]^H [r_B x r_B]!
        for (int oi = 0; oi < nq_ibz; ++oi) {
          const int r_B = pay.h_r_B[oi];
          if (r_B <= 0) continue;
          const int qi = ctx.q_orbits[oi].q_idx;
          const int qn = ctx.neg_q[qi];
          const int qc_i = ctx.inv_slot[qi];
          const int qc_n = ctx.inv_slot[qn];
          parallel_for(root, nmu2, [=] __device__(i64 i) {
            d_Pi_oi[i] = d_Pi_q[i * nk + qc_i] + IsdfTraits<T>::conj_v(d_Pi_q[i * nk + qc_n]);
          });
          isdf_exact_gemm<T>(root, 'N', 'N', r_B, nmu, nmu, tone, d_BZ_t[oi], r_B, 0, d_Pi_oi, nmu, 0, tzero, d_Q_tmp, r_B, 0, 1);
          isdf_exact_gemm<T>(root, 'N', trans_H, r_B, r_B, nmu, tone, d_Q_tmp, r_B, 0, d_BZ_t[oi], r_B, 0, tzero, d_Q_out, r_B, 0, 1);
          const std::size_t rb2_s = static_cast<std::size_t>(r_B) * r_B;
          root.download(h_Q_buf.data(), d_Q_out, rb2_s * sizeof(T));
          QScalar* dst = h_Q_tau[oi].data() + static_cast<std::size_t>(t) * rb2_s;
          for (std::size_t idx = 0; idx < rb2_s; ++idx) dst[idx] = IsdfTraits<T>::to_q(h_Q_buf[idx]);
        }
      }

      // Static q = 0 Q_stat_red0 [r_B0 x r_B0] for eps_inf (ZERO k-FFT, k1 == k2 only, uses 2*tau -> exact 1/de!)
      if (ctx.do_hw && gamma_oi >= 0 && r_B0 > 0) {
        root.zero(d_Pi_oi, static_cast<std::size_t>(nmu2) * sizeof(T));
        for (int t = 0; t < ntau; ++t) {
          const double tau2 = 2.0 * ctx.taus[t];
          const double wt2 = 2.0 * ctx.w_taus[t];
          for (int sp = 0; sp < nspin; ++sp) {
            const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
            if (no == 0 || nv == 0) continue;
            const double mu_e = ctx.mu_spin[sp];
            if (ctx.is_clean_insulator) {
              const T* po = d_psi_o_t[sp];
              const T* pv = d_psi_v_t[sp];
              const double* eo = d_eo_s[sp];
              const double* fo = d_fo_s[sp];
              const double* ev = d_ev_s[sp];
              const double* fv = d_fv_s[sp];
              parallel_for(root, static_cast<i64>(nk) * no * nmu, [=] __device__(i64 idx) {
                const i64 col = idx / nmu;
                const double w = (fo[col] > 1.0e-15) ? sqrt(fo[col] * exp(tau2 * (eo[col] - mu_e))) : 0.0;
                d_Psc[idx] = IsdfTraits<T>::scale_real(po[idx], w);
              });
              isdf_exact_gemm<T>(root, 'N', trans_H, nmu, nmu, no, tone,
                                 d_Psc, nmu, static_cast<i64>(nmu) * no,
                                 d_Psc, nmu, static_cast<i64>(nmu) * no,
                                 tzero, d_Gl_k, nmu, nmu2, nk);
              parallel_for(root, static_cast<i64>(nk) * nv * nmu, [=] __device__(i64 idx) {
                const i64 col = idx / nmu;
                const double w = (1.0 - fv[col] > 1.0e-15) ? sqrt(exp(-tau2 * (ev[col] - mu_e))) : 0.0;
                d_Psc[idx] = IsdfTraits<T>::scale_real(pv[idx], w);
              });
              isdf_exact_gemm<T>(root, 'N', trans_H, nmu, nmu, nv, tone,
                                 d_Psc, nmu, static_cast<i64>(nmu) * nv,
                                 d_Psc, nmu, static_cast<i64>(nmu) * nv,
                                 tzero, d_Gg_k, nmu, nmu2, nk);
              const double sc_stat = ctx.g_s * wt2;
              parallel_for(root, nmu2, [=] __device__(i64 i) {
                QScalar acc = q_zero<QScalar>();
                for (int k = 0; k < nk; ++k) {
                  acc += q_conj_mul(IsdfTraits<T>::to_q(d_Gl_k[static_cast<i64>(k) * nmu2 + i]),
                                    IsdfTraits<T>::to_q(d_Gg_k[static_cast<i64>(k) * nmu2 + i]));
                }
                const QScalar ph_sum = q_scale(acc + q_conj(acc), sc_stat);
                d_Pi_oi[i] = d_Pi_oi[i] + IsdfTraits<T>::from_q(ph_sum);
              });
            }
          }
        }
        isdf_exact_gemm<T>(root, 'N', 'N', r_B0, nmu, nmu, tone, d_BZ_t[gamma_oi], r_B0, 0, d_Pi_oi, nmu, 0, tzero, d_Q_tmp, r_B0, 0, 1);
        isdf_exact_gemm<T>(root, 'N', trans_H, r_B0, r_B0, nmu, tone, d_Q_tmp, r_B0, 0, d_BZ_t[gamma_oi], r_B0, 0, tzero, d_Q_out, r_B0, 0, 1);
        const std::size_t rb0_2 = static_cast<std::size_t>(r_B0) * r_B0;
        root.download(h_Q_buf.data(), d_Q_out, rb0_2 * sizeof(T));
        pay.h_Q_stat_red0.resize(rb0_2);
        for (std::size_t idx = 0; idx < rb0_2; ++idx) pay.h_Q_stat_red0[idx] = IsdfTraits<T>::to_q(h_Q_buf[idx]);
      }

      if (prof) {
        const double tp = isdf_now_s(root, prof);
        t_s3_pi = tp - t_p0;
        t_p0 = tp;
      }

      // Fast cosine transform on tiny [r_B x r_B] matrices (< 2 ms!)
      for (int oi = 0; oi < nq_ibz; ++oi) {
        const std::size_t rb2_s = static_cast<std::size_t>(pay.h_r_B[oi]) * pay.h_r_B[oi];
        if (rb2_s == 0) continue;
        for (int iw = 0; iw < nom; ++iw) {
          QScalar* dst = pay.h_Q_red_ibz[oi].data() + static_cast<std::size_t>(iw) * rb2_s;
          for (int t = 0; t < ntau; ++t) {
            const double gm = 0.5 * ctx.cos_transform[static_cast<std::size_t>(iw) * ntau + t];
            const QScalar* src = h_Q_tau[oi].data() + static_cast<std::size_t>(t) * rb2_s;
            for (std::size_t i = 0; i < rb2_s; ++i) dst[i] += q_scale(src[i], gm);
          }
        }
      }
      if (prof) {
        const double tp = isdf_now_s(root, prof);
        t_s3_cos = tp - t_p0;
        t_p0 = tp;
      }

      // Exact Fermi-window & intra-side correction for metals / fractional occupations directly in [r_B x r_B]!
      if (!ctx.is_clean_insulator) {
        struct CorrPair {
          int sp, k1, k2, b1, b2, sgn_dir;
          double de, df;
          bool is_cross;
        };
        for (int oi = 0; oi < nq_ibz; ++oi) {
          const int r_B = pay.h_r_B[oi];
          if (r_B <= 0) continue;
          const int qi = ctx.q_orbits[oi].q_idx;
          std::vector<CorrPair> pairs;
          for (int sp = 0; sp < nspin; ++sp) {
            const int nact = ctx.sb[sp].n_act;
            if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0 || nact == 0) continue;
            const double mu_e = ctx.mu_spin[sp];
            for (int k = 0; k < nk; ++k) {
              const int kp = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[qi], 1, ctx.mesh)];
              const int km = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[qi], -1, ctx.mesh)];
              const int n_dir = is_real ? 1 : 2;
              for (int dir = 0; dir < n_dir; ++dir) {
                const int kt = (dir == 0) ? kp : km;
                const int sgn_dir = (dir == 0) ? 1 : -1;
                for (int b1 = 0; b1 < nact; ++b1) {
                  const double e1 = ctx.h_e_act[sp][static_cast<std::size_t>(k) * nact + b1];
                  const double f1 = ctx.h_f_act[sp][static_cast<std::size_t>(k) * nact + b1];
                  for (int b2 = 0; b2 < nact; ++b2) {
                    const double e2 = ctx.h_e_act[sp][static_cast<std::size_t>(kt) * nact + b2];
                    const double f2 = ctx.h_f_act[sp][static_cast<std::size_t>(kt) * nact + b2];
                    const double df = f1 - f2;
                    const double de = e2 - e1;
                    if (df <= 1.0e-12 || de <= 1.0e-10) continue;
                    const bool cross = (e1 <= mu_e && e2 > mu_e);
                    if (cross && de >= ctx.dmin_mm) continue;
                    pairs.push_back({sp, k, kt, b1, b2, sgn_dir, de, df, cross});
                  }
                }
              }
            }
          }
          if (pairs.empty()) continue;

          // Hoist d_V_red = B_Z * d_V OUTSIDE frequency loop + batch ALL nom frequencies in ONE GEMM (exact T precision)!
          ArenaScope c_sc(ar);
          const double gs_corr = is_real ? (2.0 * ctx.g_s) : ctx.g_s;
          const int n_all = static_cast<int>(pairs.size());
          const std::size_t one_p_vw = static_cast<std::size_t>(nom) * static_cast<std::size_t>(r_B) * sizeof(T);
          const int chunk_p = std::min(n_all, std::max(1, std::min(1024, static_cast<int>((32ULL << 20) / std::max<std::size_t>(1, one_p_vw)))));
          const i64 rb2_i = static_cast<i64>(r_B) * r_B;

          std::vector<i32> h_meta_all(static_cast<std::size_t>(n_all) * 5);
          std::vector<double> h_w_mat(static_cast<std::size_t>(nom) * n_all, 0.0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
          for (int p = 0; p < n_all; ++p) {
            const auto& cp = pairs[p];
            h_meta_all[static_cast<std::size_t>(p) * 5 + 0] = cp.sp;
            h_meta_all[static_cast<std::size_t>(p) * 5 + 1] = cp.k1;
            h_meta_all[static_cast<std::size_t>(p) * 5 + 2] = cp.k2;
            h_meta_all[static_cast<std::size_t>(p) * 5 + 3] = cp.b1;
            h_meta_all[static_cast<std::size_t>(p) * 5 + 4] = cp.b2 * (cp.sgn_dir > 0 ? 1 : -1) - (cp.sgn_dir > 0 ? 0 : 1);
            double exp_t[24];
            if (cp.is_cross) {
              for (int t = 0; t < ntau; ++t) exp_t[t] = std::exp(-ctx.taus[t] * cp.de);
            }
            for (int iw = 0; iw < nom; ++iw) {
              const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
              double w_ex = cp.de / (cp.de * cp.de + w2);
              if (cp.is_cross) {
                double w_mm = 0.0;
                for (int t = 0; t < ntau; ++t) {
                  w_mm += 0.5 * ctx.cos_transform[static_cast<std::size_t>(iw) * ntau + t] * exp_t[t];
                }
                w_ex -= w_mm;
              }
              h_w_mat[static_cast<std::size_t>(iw) * n_all + p] = gs_corr * cp.df * w_ex;
            }
          }

          T* d_Q_corr = ar.alloc_zero<T>(static_cast<i64>(nom) * rb2_i);
          i32* d_meta_all = ar.alloc<i32>(static_cast<i64>(n_all) * 5);
          double* d_w_mat = ar.alloc<double>(static_cast<i64>(nom) * n_all);
          T* d_V = ar.alloc<T>(static_cast<i64>(nmu) * chunk_p);
          T* d_V_red = ar.alloc<T>(static_cast<i64>(r_B) * chunk_p);
          T* d_V_w = ar.alloc<T>(static_cast<i64>(nom) * r_B * chunk_p);

          root.upload(d_meta_all, h_meta_all.data(), h_meta_all.size() * sizeof(i32));
          root.upload(d_w_mat, h_w_mat.data(), h_w_mat.size() * sizeof(double));

          const T* pa0 = d_psi_act_t[0];
          const T* pa1 = d_psi_act_t[1];
          const int na0 = ctx.sb[0].n_act, na1 = ctx.sb[1].n_act;
          const T* d_BZ_oi = d_BZ_t[oi];
          for (int p0 = 0; p0 < n_all; p0 += chunk_p) {
            const int cp_n = std::min(chunk_p, n_all - p0);
            const i32* d_meta = d_meta_all + static_cast<i64>(p0) * 5;
            parallel_for(root, static_cast<i64>(cp_n) * nmu, [=] __device__(i64 t) {
              const i64 c = t / nmu;
              const i64 mu = t - c * nmu;
              const int sp = d_meta[5 * c + 0];
              const int k1 = d_meta[5 * c + 1];
              const int k2 = d_meta[5 * c + 2];
              const int b1 = d_meta[5 * c + 3];
              const int b2_enc = d_meta[5 * c + 4];
              const bool is_plus = (b2_enc >= 0);
              const int b2 = is_plus ? b2_enc : (-b2_enc - 1);
              const T* pa = (sp == 0) ? pa0 : pa1;
              const int na = (sp == 0) ? na0 : na1;
              const T u1 = pa[(static_cast<i64>(k1) * na + b1) * nmu + mu];
              const T u2 = pa[(static_cast<i64>(k2) * na + b2) * nmu + mu];
              d_V[t] = is_plus ? IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(u1), u2)
                               : IsdfTraits<T>::mul_v(IsdfTraits<T>::conj_v(u2), u1);
            });
            isdf_exact_gemm<T>(root, 'N', 'N', r_B, cp_n, nmu, tone, d_BZ_oi, r_B, 0, d_V, nmu, 0, tzero, d_V_red, r_B, 0, 1);
            const i64 rb_cp = static_cast<i64>(r_B) * cp_n;
            parallel_for(root, static_cast<i64>(nom) * rb_cp, [=] __device__(i64 t) {
              const i64 iw = t / rb_cp;
              const i64 rem = t - iw * rb_cp;
              const i64 c = rem / r_B;
              d_V_w[t] = IsdfTraits<T>::scale_real(d_V_red[rem], d_w_mat[iw * n_all + p0 + c]);
            });
            isdf_exact_gemm<T>(root, 'N', trans_H, r_B, r_B, cp_n, tone,
                               d_V_w, r_B, rb_cp, d_V_red, r_B, 0, tone,
                               d_Q_corr, r_B, rb2_i, nom);
          }
          std::vector<T> h_Q_corr(static_cast<std::size_t>(nom) * rb2_i);
          root.download(h_Q_corr.data(), d_Q_corr, h_Q_corr.size() * sizeof(T));
          for (std::size_t idx = 0; idx < h_Q_corr.size(); ++idx) {
            pay.h_Q_red_ibz[oi][idx] += IsdfTraits<T>::to_q(h_Q_corr[idx]);
          }
        }
      }
      if (prof) {
        const double tp = isdf_now_s(root, prof);
        t_s3_metal = tp - t_p0;
        t_p0 = tp;
      }
    }
  }  // end step12_scope: real-space orbital cache & M_g scratch completely freed before Step 4!

  // ===========================================================================
  // STEP 4: Multi-GPU response_gpus Sharding Across (q_orbit) or (iw / tau)
  // ===========================================================================
  PeriodicIsdfXringResult res{};
  res.xring.nq_eval = nq_ibz;
  res.xring.ng_lr_max = ctx.ng_lr_max;
  res.xring.used_ibz = ctx.used_ibz;
  res.xring.used_handoff = false;
  res.xring.used_streaming = false;
  res.has_drpa = true;
  for (int a = 0; a < 3; ++a) res.omega_p_sq[a] = ctx.omega_p_sq[a];

  const int req_gpus = static_cast<int>(opt.response_gpus.size());
  const bool shard_q = (req_gpus > 1 && nq_ibz > 1);
  const bool shard_w = (req_gpus > 1 && nq_ibz == 1);
  const int n_ranks = shard_q ? std::min(req_gpus, nq_ibz)
                    : (shard_w ? std::min(req_gpus, std::max(ctx.nomega, std::max(1, ctx.ntau))) : 1);

  const double t_rep0 = isdf_now_s(root, prof);
  DevIsdfReplicas<T> root_rep{};
  upload_isdf_replica<T>(root, ar, ctx, pay, root_rep);
  const double t_rep = isdf_now_s(root, prof) - t_rep0;

  if (n_ranks > 1) {
    root.sync();
    std::vector<int> ids(opt.response_gpus.begin(), opt.response_gpus.begin() + n_ranks);
    std::vector<Comm*> comm_ptrs(n_ranks, nullptr);
    RankThreads team(ids, comm_ptrs);

    const int nmu = pay.nmu;
    int max_rb = 1;
    for (int r_b : pay.h_r_B) max_rb = std::max(max_rb, r_b);
    const int max_ng = max_rb + (ctx.do_hw ? 3 : 0);
    std::size_t rep_bytes = static_cast<std::size_t>(nmu) * nmu * sizeof(T) +
                            ((nk > 1 && !pay.use_bloch_mo_fast) ? static_cast<std::size_t>(nmu) * nmu * nk * sizeof(T) : 0ULL);
    for (int sp = 0; sp < nspin; ++sp) {
      rep_bytes += 2ULL * static_cast<std::size_t>(nk) * nmu *
                   static_cast<std::size_t>(ctx.sb[sp].no + ctx.sb[sp].nv) * sizeof(QScalar);
      if (pay.use_bloch_mo_fast && pay.r_Z_max > 0) {
        rep_bytes += static_cast<std::size_t>(nk) * nk * static_cast<std::size_t>(pay.r_Z_max) *
                     static_cast<std::size_t>(ctx.sb[sp].no) * static_cast<std::size_t>(ctx.sb[sp].nv) * sizeof(T);
      }
    }
    if (pay.use_bloch_mo_fast) rep_bytes += (64ULL << 20);
    const std::size_t q_scratch =
        3ULL * static_cast<std::size_t>(max_ng) * max_ng * sizeof(QScalar) +
        2ULL * static_cast<std::size_t>(nmu) * max_ng * sizeof(QScalar) +
        (192ULL << 20);
    const auto worker_bytes = [&](int gpu) -> std::size_t {
      const std::size_t copy_b = (gpu == root.id()) ? 0ULL : rep_bytes;
      return copy_b + q_scratch;
    };

    team.run([&](int r) {
      if (r == 0 || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
      std::size_t free_b = 0, total_b = 0;
      LDFT_CUDA(gpuMemGetInfo(&free_b, &total_b));
      const std::size_t reserve = std::max<std::size_t>(512ULL << 20, total_b / 10);
      const auto copies = static_cast<std::size_t>(std::count(ids.begin() + 1, ids.end(), ids[r]));
      LDFT_REQUIRE(free_b > reserve && (free_b - reserve) / copies >= worker_bytes(ids[r]),
                   "periodic Bloch-ISDF xring: insufficient VRAM for response_gpus worker on GPU " << ids[r]);
    });

    std::vector<QEvalStats> partial(n_ranks);
    team.run([&](int r) {
      auto run_on_dev = [&](Device& d, const DevIsdfReplicas<T>& rep) {
        QEvalStats acc{};
        if (shard_q) {
          for (int oi = r; oi < nq_ibz; oi += n_ranks) {
            const auto st = eval_isdf_q_orbit<T>(d, ctx, rep, pay, oi, 0, 1);
            acc.ex2 += st.ex2;
            acc.ho += st.ho;
            acc.drpa_body += st.drpa_body;
            acc.drpa_head_wings += st.drpa_head_wings;
            if (st.has_eps_inf) {
              acc.eps_inf = st.eps_inf;
              acc.has_eps_inf = true;
            }
            acc.rank_sum += st.rank_sum;
            acc.rank_cnt += st.rank_cnt;
          }
        } else {
          acc = eval_isdf_q_orbit<T>(d, ctx, rep, pay, 0, r, n_ranks);
        }
        partial[r] = acc;
      };

      if (r == 0) {
        run_on_dev(root, root_rep);
        return;
      }
      DeviceReleaseGuard guard{Device::acquire(worker_bytes(ids[r]))};
      Device& worker = *guard.dev;
      worker.set_gemm_emulation(root.gemm_emulation_mode(), root.gemm_emulation_bits());
      worker.set_gemm_emulation_work(root.gemm_emulation_work());
      if (worker.id() == root.id()) {
        run_on_dev(worker, root_rep);
      } else {
        Arena& war = worker.arena();
        ArenaScope wsc(war);
        DevIsdfReplicas<T> w_rep{};
        upload_isdf_replica<T>(worker, war, ctx, pay, w_rep);
        worker.sync();
        run_on_dev(worker, w_rep);
      }
    });

    i64 rsum = 0, rcnt = 0;
    for (int r = 0; r < n_ranks; ++r) {
      res.xring.xring_ex2 += partial[r].ex2;
      res.xring.xring_ho += partial[r].ho;
      res.drpa_body += partial[r].drpa_body;
      res.drpa_head_wings += partial[r].drpa_head_wings;
      if (partial[r].has_eps_inf) {
        for (int a = 0; a < 3; ++a) res.eps_inf[a] = partial[r].eps_inf[a];
      }
      rsum += partial[r].rank_sum;
      rcnt += partial[r].rank_cnt;
    }
    res.xring.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
  } else {
    i64 rsum = 0, rcnt = 0;
    double tot_ex2 = 0.0, tot_q_gemm = 0.0, tot_q_eig = 0.0, tot_hw = 0.0, tot_ho_con = 0.0;
    int r_z_last = 0, r_b_last = 0;
    const double t_s4_0 = isdf_now_s(root, prof);
    for (int oi = 0; oi < nq_ibz; ++oi) {
      const auto st = eval_isdf_q_orbit<T>(root, ctx, root_rep, pay, oi, 0, 1);
      res.xring.xring_ex2 += st.ex2;
      res.xring.xring_ho += st.ho;
      res.drpa_body += st.drpa_body;
      res.drpa_head_wings += st.drpa_head_wings;
      if (st.has_eps_inf) {
        for (int a = 0; a < 3; ++a) res.eps_inf[a] = st.eps_inf[a];
      }
      rsum += st.rank_sum;
      rcnt += st.rank_cnt;
      tot_ex2 += st.t_ex2;
      tot_q_gemm += st.t_q_gemm;
      tot_q_eig += st.t_q_eig;
      tot_hw += st.t_hw;
      tot_ho_con += st.t_ho_contract;
      r_z_last = st.r_z_last;
      r_b_last = st.r_b_last;
    }
    res.xring.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
    res.drpa_total = res.drpa_body + res.drpa_head_wings;
    if (prof) {
      const double t_s4 = isdf_now_s(root, prof) - t_s4_0;
      const double t_all = t_s1_orbs + t_s1_pts + t_s1_gath + t_s2_gram + t_s2_mg + t_s2_solve +
                           t_s3_pi + t_s3_cos + t_s3_metal + t_rep + t_s4;
      std::fprintf(stderr,
                   "[ISDF_PROF] nk=%d nq_ibz=%d no=%d nv=%d nfft=%lld ng_lr=%d nmu=%d ntau=%d nom=%d "
                   "r_B=%d r_Z=%d avg_rk=%d real=%d fp64=%d cache=%d slab=%d mo=%d\n"
                   "  S1: orbs=%.3fs pts=%.3fs gath=%.3fs | S2: gram=%.3fs M_g=%.3fs solve=%.3fs | "
                   "S3: pi=%.3fs cos=%.3fs metal=%.3fs rep=%.3fs\n"
                   "  S4(tot=%.3fs): ex2=%.3fs Q_gemm=%.3fs Q_eig=%.3fs hw=%.3fs ho_con=%.3fs | SUM=%.3fs\n"
                   "  Fused dRPA: tot=%.8f (body=%.8f hw=%.8f) eps_inf=[%.4f,%.4f,%.4f]\n",
                   nk, nq_ibz, max_no, max_nv, static_cast<long long>(nfft), ctx.ng_lr_max, pay.nmu,
                   ctx.ntau, ctx.nomega, r_b_last, r_z_last, res.xring.avg_rank, is_real ? 1 : 0, is_fp64 ? 1 : 0,
                   prof_cache_orbs ? 1 : 0, use_slab_lr ? 1 : 0, pay.use_bloch_mo_fast ? 1 : 0,
                   t_s1_orbs, t_s1_pts, t_s1_gath, t_s2_gram, t_s2_mg, t_s2_solve,
                   t_s3_pi, t_s3_cos, t_s3_metal, t_rep,
                   t_s4, tot_ex2, tot_q_gemm, tot_q_eig, tot_hw, tot_ho_con, t_all,
                   res.drpa_total, res.drpa_body, res.drpa_head_wings,
                   res.eps_inf[0], res.eps_inf[1], res.eps_inf[2]);
      std::fflush(stderr);
    }
  }

  res.drpa_total = res.drpa_body + res.drpa_head_wings;
  res.xring.xring_total = res.xring.xring_ex2 + res.xring.xring_ho;
  LDFT_REQUIRE(std::isfinite(res.xring.xring_ex2) && std::isfinite(res.xring.xring_ho),
               "periodic Bloch-ISDF xring: nonfinite exchange-ring correlation energy");
  LDFT_REQUIRE(std::isfinite(res.drpa_body) && std::isfinite(res.drpa_head_wings),
               "periodic Bloch-ISDF xring: nonfinite fused dRPA correlation energy");
  return res;
}

}  // namespace

// =============================================================================
// Public API
// =============================================================================

bool periodic_isdf_should_engage(const System& s, const PeriodicXringOptions& opt,
                                 const double* occ, const std::array<int, 3>* /*mesh*/) {
  if (!s.committed() || !s.basis || !s.dev) return false;

  // Check LOUPDFT_TENXC_PERIODIC_ISDF override: "auto" (default), "0"/"off", "1"/"on"
  if (const char* env = std::getenv("LOUPDFT_TENXC_PERIODIC_ISDF")) {
    std::string val(env);
    for (char& ch : val) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (val == "0" || val == "off" || val == "false" || val == "no") return false;
    if (val == "1" || val == "on" || val == "true" || val == "yes") return true;
  }

  // "auto" mode: defer to Layer-0 exact G-space when caller explicitly requested Order A/B
  // or exact full-rank FP64 reference (preserves exact G-space verification & handoff tests!).
  if (opt.contraction_order != 0) return false;
  if (opt.fp64_body && opt.lr_tol <= 0.0) return false;

  const PwBasis& full = *s.basis;
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nb = s.nbands;
  const double g_s = 2.0 / static_cast<double>(nspin);

  // Estimate active occupied & virtual counts per spin
  const double* occ_src = occ ? occ
                              : (!s.last_scf.occupations.empty() ? s.last_scf.occupations.data() : nullptr);
  int max_no = 0, max_nv = 0;
  i64 sum_nov = 0;
  if (occ_src != nullptr) {
    for (int sp = 0; sp < nspin; ++sp) {
      int o_lo = nb, o_hi = opt.ncore;
      int v_lo = nb, v_hi = opt.ncore;
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        for (int b = opt.ncore; b < nb; ++b) {
          const double f = std::clamp(occ_src[static_cast<std::size_t>(ks) * nb + b] / g_s, 0.0, 1.0);
          if (f > 1.0e-12) {
            o_lo = std::min(o_lo, b);
            o_hi = std::max(o_hi, b + 1);
          }
          if (f < 1.0 - 1.0e-12) {
            v_lo = std::min(v_lo, b);
            v_hi = std::max(v_hi, b + 1);
          }
        }
      }
      if (o_lo < o_hi && v_lo < v_hi) {
        const int no = o_hi - o_lo;
        const int nv = v_hi - v_lo;
        max_no = std::max(max_no, no);
        max_nv = std::max(max_nv, nv);
        sum_nov += static_cast<i64>(no) * nv;
      }
    }
  } else {
    const int nocc_est = std::max(0, static_cast<int>(std::llround(s.nelec / g_s)) - opt.ncore);
    const int nvir_est = std::max(0, nb - opt.ncore - nocc_est);
    max_no = nocc_est;
    max_nv = nvir_est;
    sum_nov = static_cast<i64>(nspin) * nocc_est * nvir_est;
  }

  // Defer 1-electron systems (e.g., H-atom) in "auto" mode (forced ISDF=1 still runs ISDF accurately!)
  if (max_no <= 1 || max_nv <= 0 || sum_nov <= 0) return false;

  // Estimate LR G-sphere size, N_mu, exact G-space resident d_store footprint, and true FLOP crossover.
  const double pcut = opt.pcut_sigma * opt.omega;
  const int ng_est = std::max(1, estimate_ng_lr_q0(full.lattice(), pcut));
  const i64 nfft_est = s.fft_w ? s.fft_w->size() : full.nfft();
  const int nmu = choose_nmu(nfft_est, ng_est, max_no, opt.fp64_body);

  // 1) Automatic VRAM rescue: engage whenever exact G-space d_store would exceed 35% of remaining arena.
  const std::size_t elem_sz = s.gamma_real && (nk == 1)
                                  ? (opt.fp64_body ? sizeof(double) : sizeof(float))
                                  : (opt.fp64_body ? sizeof(c64) : sizeof(c32));
  const std::size_t exact_store_bytes =
      static_cast<std::size_t>(nk) * static_cast<std::size_t>(nk) * static_cast<std::size_t>(ng_est) *
      static_cast<std::size_t>(sum_nov) * elem_sz;
  const Arena& ar = s.dev->arena();
  std::size_t cap_eff = ar.capacity();
  if (s.params.arena_mb > 0.0) {
    const std::size_t req_cap = static_cast<std::size_t>(s.params.arena_mb * 1048576.0);
    cap_eff = std::min(cap_eff, req_cap);
  }
  const std::size_t avail = (cap_eff > ar.used()) ? (cap_eff - ar.used()) : 0;
  if (exact_store_bytes > (avail * 35) / 100) return true;

  // 2) Wall-time crossover calibrated against fused exact G-space (periodic_xring_gspace.cu)
  //    and Path 4A (direct ISDF-MO, nk == 1 & nk > 1) / Path 4B (k-FFT) periodic Bloch-ISDF:
  const double nov = static_cast<double>(max_no) * static_cast<double>(max_nv);
  const double ng_d = static_cast<double>(ng_est);
  const double nmu_d = static_cast<double>(nmu);
  const double nfft_d = static_cast<double>(nfft_est);
  const double rz_est = (opt.lr_tol > 0.0) ? (0.38 * ng_d) : ng_d;
  const double ntau_est = opt.fp64_body ? 16.0 : 12.0;
  const double nom_est = static_cast<double>(std::min(opt.nomega, opt.fp64_body ? 16 : 12));
  const double nq_eff = (nk == 1) ? 1.0 : std::max(1.0, 0.55 * static_cast<double>(nk));
  const double t_gsp =
      1.6e-10 * static_cast<double>(nk) * nq_eff * nov * nfft_d +
      2.4e-12 * nq_eff * static_cast<double>(nk) * nov * nov * ng_d +
      1.8e-11 * nq_eff * nom_est * (ng_d * ng_d * ng_d);
  const double rb_est = 0.55 * ng_d;
  const double t_setup =
      4.0e-2 * nq_eff +
      1.0e-10 * static_cast<double>(nk) * nmu_d * nfft_d +
      2.0e-11 * nq_eff * (nmu_d * nmu_d * nmu_d) +
      1.8e-11 * nq_eff * nom_est * (rb_est * rb_est * rb_est);
  const std::size_t mb_4a_bytes =
      static_cast<std::size_t>(nk) * static_cast<std::size_t>(nk) *
      static_cast<std::size_t>(std::max(1.0, rz_est)) * static_cast<std::size_t>(sum_nov) * elem_sz;
  const std::size_t pair_4a_bytes = 2ULL * static_cast<std::size_t>(max_no) * static_cast<std::size_t>(max_nv) *
                                    static_cast<std::size_t>(max_no) * static_cast<std::size_t>(max_nv) * elem_sz;
  const bool can_4a = (nk == 1) ||
                      (mb_4a_bytes <= std::min<std::size_t>(256ULL << 20, ar.capacity() / 4) &&
                       pair_4a_bytes <= std::min<std::size_t>(256ULL << 20, ar.capacity() / 3));
  const double sym_g = (nk == 1) ? 0.45 : 1.5;
  const double t_4a = t_setup + 1.8e-12 * sym_g * nq_eff * static_cast<double>(nk) * nov * nov * ng_d;
  const double t_4b = t_setup + 3.0e-13 * nq_eff * static_cast<double>(nk) *
                                    (ntau_est * rz_est + nom_est * 0.35 * ng_d) *
                                    static_cast<double>(max_no) * nmu_d * (static_cast<double>(max_nv) + nmu_d);
  const double t_isdf = can_4a ? std::min(t_4a, t_4b) : t_4b;
  if (t_isdf < t_gsp) return true;

  return false;
}

PeriodicIsdfXringResult periodic_isdf_xring_and_drpa(System& s, const c64* psi, const double* energies,
                                                     const double* occ, const double* dos_weight,
                                                     const std::array<int, 3>& mesh,
                                                     const PeriodicXringOptions& opt) {
  LDFT_REQUIRE(opt.mode == 1 || opt.mode == 2, "periodic Bloch-ISDF xring: mode must be 1 (AC-SOSEX) or 2 (AXK)");
  LDFT_REQUIRE(opt.omega > 0.0 && std::isfinite(opt.omega), "periodic Bloch-ISDF xring: omega must be positive");
  LDFT_REQUIRE(opt.pcut_sigma >= 4.0 && opt.pcut_sigma <= 16.0, "periodic Bloch-ISDF xring: invalid pcut_sigma");
  LDFT_REQUIRE(opt.ncore >= 0 && opt.ncore < s.nbands, "periodic Bloch-ISDF xring: invalid ncore");

  if (s.gamma_real) s.ensure_full();
  const PwBasis& full = *s.basis;
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nb = s.nbands;
  const int nks = nspin * nk;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const double vol = full.lattice().volume();

  IsdfContext ctx{};
  ctx.nspin = nspin;
  ctx.nk = nk;
  ctx.nb = nb;
  ctx.nomega_req = opt.nomega;
  ctx.mode = opt.mode;
  ctx.g_s = g_s;
  ctx.lr_tol = opt.lr_tol;
  ctx.mesh = mesh;

  // Map uniform k-mesh indices (pos[k], slot[code], inv_slot[k])
  const auto& points = full.kfrac();
  ctx.pos.resize(nk);
  ctx.slot.resize(nk);
  ctx.inv_slot.resize(nk);
  for (int k = 0; k < nk; ++k) {
    for (int a = 0; a < 3; ++a) {
      const auto step = std::llround((points[k][a] - points[0][a]) * mesh[a]);
      ctx.pos[k][a] = static_cast<int>((step % mesh[a] + mesh[a]) % mesh[a]);
    }
    const int code = shifted_idx({}, ctx.pos[k], 1, mesh);
    ctx.slot[code] = k;
    ctx.inv_slot[k] = code;
  }

  ctx.neg_q.resize(nk);
  for (int qi = 0; qi < nk; ++qi) {
    ctx.neg_q[qi] = ctx.slot[shifted_idx({}, ctx.pos[qi], -1, mesh)];
  }

  // Detect metallic Drude plasma frequency (identical criterion to periodic_xring_gspace.cu)
  constexpr double kDegTol = 1.0e-3;
  bool is_metal = false;
  const bool have_vel = opt.include_head_wings && opt.precomputed_vel && !opt.precomputed_vel->empty();
  if (have_vel && dos_weight) {
    const double dpref = kFourPi / (vol * nk);
    const i64 sb_mat = static_cast<i64>(nb) * nb;
    double wp2_tr = 0.0;
    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        for (int n = opt.ncore; n < nb; ++n) {
          const double dwn = dos_weight[ks * nb + n];
          const double en = energies[ks * nb + n];
          for (int m = opt.ncore; m < nb; ++m) {
            const double dw = 0.5 * (dwn + dos_weight[ks * nb + m]);
            if (dw <= 1.0e-15) continue;
            if (m != n && std::abs(energies[ks * nb + m] - en) >= kDegTol) continue;
            for (int a = 0; a < 3; ++a) {
              const c64 v = (*opt.precomputed_vel)[(static_cast<i64>(a) * nks + ks) * sb_mat +
                                                   static_cast<i64>(m) * nb + n];
              const double contrib = dpref * dw * (v.re * v.re + v.im * v.im);
              ctx.omega_p_sq[a] += contrib;
              wp2_tr += contrib;
            }
          }
        }
      }
    }
    is_metal = (wp2_tr >= 1.0e-4);
  }
  ctx.do_hw = have_vel && !is_metal;

  // Determine active occupied [o_lo, o_lo + no) and virtual/partial [v_lo, v_lo + nv) band ranges per spin.
  bool any_active = false;
  int max_no = 0;
  for (int sp = 0; sp < nspin; ++sp) {
    int o_lo = nb, o_hi = opt.ncore;
    int v_lo = nb, v_hi = opt.ncore;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int b = opt.ncore; b < nb; ++b) {
        const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
        if (f > 1.0e-12) {
          o_lo = std::min(o_lo, b);
          o_hi = std::max(o_hi, b + 1);
        }
        if (f < 1.0 - 1.0e-12) {
          v_lo = std::min(v_lo, b);
          v_hi = std::max(v_hi, b + 1);
        }
      }
    }
    if (o_lo < o_hi && v_lo < v_hi) {
      const int act_lo = std::min(o_lo, v_lo);
      const int act_hi = std::max(o_hi, v_hi);
      ctx.sb[sp] = {o_lo, o_hi - o_lo, v_lo, v_hi - v_lo, act_lo, act_hi - act_lo};
      max_no = std::max(max_no, ctx.sb[sp].no);
      any_active = true;
    }
  }
  if (!any_active) return PeriodicIsdfXringResult{};

  // Pack per-spin energies, occupations, chemical potentials, gap range, and optical dipole heads
  const double head_scale = std::sqrt(kFourPi / (vol * nk));
  const i64 sb_mat = static_cast<i64>(nb) * nb;
  bool clean_ins = true;
  double dmin_act = std::numeric_limits<double>::infinity();
  double dmax_act = 0.0;

  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv, nact = ctx.sb[sp].n_act;
    if (no == 0 || nv == 0) continue;
    ctx.h_eo[sp].resize(static_cast<std::size_t>(nk) * no);
    ctx.h_fo[sp].resize(static_cast<std::size_t>(nk) * no);
    ctx.h_ev[sp].resize(static_cast<std::size_t>(nk) * nv);
    ctx.h_fv[sp].resize(static_cast<std::size_t>(nk) * nv);
    ctx.h_e_act[sp].resize(static_cast<std::size_t>(nk) * nact);
    ctx.h_f_act[sp].resize(static_cast<std::size_t>(nk) * nact);
    if (ctx.do_hw) {
      ctx.h_head_plus[sp].assign(static_cast<std::size_t>(nk) * no * nv * 3, c64{0.0, 0.0});
      ctx.h_head_minus[sp].assign(static_cast<std::size_t>(nk) * no * nv * 3, c64{0.0, 0.0});
    }

    double max_occ_e = -std::numeric_limits<double>::infinity();
    double min_vir_e = std::numeric_limits<double>::infinity();
    double max_half_e = -std::numeric_limits<double>::infinity();
    double min_half_e = std::numeric_limits<double>::infinity();
    double w_mu_num = 0.0, w_mu_den = 0.0;

    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int i = 0; i < no; ++i) {
        const int bi = ctx.sb[sp].o_lo + i;
        ctx.h_eo[sp][static_cast<std::size_t>(k) * no + i] = energies[ks * nb + bi];
        ctx.h_fo[sp][static_cast<std::size_t>(k) * no + i] = std::clamp(occ[ks * nb + bi] / g_s, 0.0, 1.0);
      }
      for (int a = 0; a < nv; ++a) {
        const int ba = ctx.sb[sp].v_lo + a;
        ctx.h_ev[sp][static_cast<std::size_t>(k) * nv + a] = energies[ks * nb + ba];
        ctx.h_fv[sp][static_cast<std::size_t>(k) * nv + a] = std::clamp(occ[ks * nb + ba] / g_s, 0.0, 1.0);
      }
      for (int b = 0; b < nact; ++b) {
        const int bb = ctx.sb[sp].act_lo + b;
        const double e = energies[ks * nb + bb];
        const double f = std::clamp(occ[ks * nb + bb] / g_s, 0.0, 1.0);
        ctx.h_e_act[sp][static_cast<std::size_t>(k) * nact + b] = e;
        ctx.h_f_act[sp][static_cast<std::size_t>(k) * nact + b] = f;
        if (f > 1.0e-12 && f < 1.0 - 1.0e-12) {
          clean_ins = false;
          const double w = f * (1.0 - f);
          w_mu_num += w * e;
          w_mu_den += w;
        }
        if (f >= 0.5) max_half_e = std::max(max_half_e, e);
        else min_half_e = std::min(min_half_e, e);
        if (f > 1.0 - 1.0e-12) max_occ_e = std::max(max_occ_e, e);
        if (f < 1.0e-12) min_vir_e = std::min(min_vir_e, e);
      }
      if (ctx.do_hw) {
        for (int i = 0; i < no; ++i) {
          const int bi = ctx.sb[sp].o_lo + i;
          const double ei = energies[ks * nb + bi];
          for (int a = 0; a < nv; ++a) {
            const int ba = ctx.sb[sp].v_lo + a;
            const double delta = energies[ks * nb + ba] - ei;
            if (std::abs(delta) < kDegTol) continue;
            const std::size_t base = ((static_cast<std::size_t>(k) * no + i) * nv + a) * 3;
            for (int dir = 0; dir < 3; ++dir) {
              const c64 vnm = (*opt.precomputed_vel)[(static_cast<i64>(dir) * nks + ks) * sb_mat +
                                                     static_cast<i64>(ba) * nb + bi];
              ctx.h_head_plus[sp][base + dir] = vnm * (head_scale / delta);
              ctx.h_head_minus[sp][base + dir] = c64{-vnm.re, vnm.im} * (head_scale / delta);
            }
          }
        }
      }
    }

    if (clean_ins && std::isfinite(max_occ_e) && std::isfinite(min_vir_e) && min_vir_e > max_occ_e + 1.0e-4) {
      ctx.mu_spin[sp] = 0.5 * (max_occ_e + min_vir_e);
    } else {
      clean_ins = false;
      if (w_mu_den > 1.0e-15) ctx.mu_spin[sp] = w_mu_num / w_mu_den;
      else if (std::isfinite(max_half_e) && std::isfinite(min_half_e)) ctx.mu_spin[sp] = 0.5 * (max_half_e + min_half_e);
      else ctx.mu_spin[sp] = 0.0;
    }

    // Active excitation energy range [dmin_act, dmax_act] across all (k1, k2, i, a)
    for (int k1 = 0; k1 < nk; ++k1) {
      for (int i = 0; i < no; ++i) {
        const double ei = ctx.h_eo[sp][static_cast<std::size_t>(k1) * no + i];
        const double fi = ctx.h_fo[sp][static_cast<std::size_t>(k1) * no + i];
        for (int k2 = 0; k2 < nk; ++k2) {
          for (int a = 0; a < nv; ++a) {
            const double fa = ctx.h_fv[sp][static_cast<std::size_t>(k2) * nv + a];
            if (fi - fa <= 1.0e-12) continue;
            const double de = ctx.h_ev[sp][static_cast<std::size_t>(k2) * nv + a] - ei;
            if (de <= 1.0e-10) continue;
            dmin_act = std::min(dmin_act, de);
            dmax_act = std::max(dmax_act, de);
          }
        }
      }
    }
  }

  if (!std::isfinite(dmin_act) || dmax_act <= 1.0e-10) return PeriodicIsdfXringResult{};
  ctx.is_clean_insulator = clean_ins;
  ctx.dmin_act = dmin_act;
  ctx.dmax_act = dmax_act;
  ctx.use_direct_omega = (nk == 1 && max_no <= 4);
  // Preserve machine-precision (< 1e-12 Ha) 1-electron self-correlation cancellation even when
  // forced with default lr_tol / FP32 body options.
  const bool exact_1e = (nk == 1 && max_no <= 1);
  if (exact_1e) ctx.lr_tol = 0.0;

  if (ctx.use_direct_omega) {
    ctx.nomega = opt.nomega;
    ctx.ntau = 0;
    make_freq_quadrature(opt.nomega, 0.5, ctx.omegas, ctx.w_omegas);
  } else {
    // Space-time minimax (tau, i*omega, cos_transform) grid (Kaltak & Kresse, PRB 101, 205145 (2020))
    const double dmax_g = std::max(dmax_act, 1.0e-3);
    const double dmin_g = std::max(dmin_act, dmax_g / 9999.0);
    int n_mm = minimax_recommended_n(dmin_g, dmax_g, opt.fp64_body ? 1.0e-7 : 1.0e-5);
    if (!opt.fp64_body && n_mm < 10) n_mm = 10;
    if (opt.fp64_body && n_mm < 16) n_mm = 16;
    n_mm = std::min(24, n_mm);
    const MinimaxGrid mm = minimax_grid(n_mm, dmin_g, dmax_g);
    ctx.nomega = mm.n;
    ctx.ntau = mm.n;
    ctx.dmin_mm = dmin_g;
    ctx.omegas = mm.omega;
    ctx.w_omegas.resize(mm.n);
    for (int m = 0; m < mm.n; ++m) ctx.w_omegas[m] = mm.w_omega[m] / kTwoPi;
    ctx.taus = mm.tau;
    ctx.w_taus = mm.w_tau;
    ctx.cos_transform = mm.cos_transform;
  }

  // Real-Gamma half-sphere eligibility (identical to periodic_xring_gspace.cu)
  bool use_real_gamma = s.gamma_real && (nk == 1) && (s.basis_g != nullptr);
  if (use_real_gamma && ctx.do_hw) {
    double max_re = 0.0, max_im = 0.0;
    for (int sp = 0; sp < nspin; ++sp) {
      for (const c64& h : ctx.h_head_plus[sp]) {
        max_re = std::max(max_re, std::abs(h.re));
        max_im = std::max(max_im, std::abs(h.im));
      }
    }
    if (max_re > 1.0e-7 * (1.0 + max_im)) use_real_gamma = false;
  }
  ctx.use_real_gamma = use_real_gamma;
  if (use_real_gamma && ctx.do_hw) {
    for (int sp = 0; sp < nspin; ++sp) {
      ctx.h_head_real[sp].resize(ctx.h_head_plus[sp].size());
      for (std::size_t idx = 0; idx < ctx.h_head_plus[sp].size(); ++idx) {
        ctx.h_head_real[sp][idx] = ctx.h_head_plus[sp][idx].im;
      }
    }
  }

  // Build canonical LR spheres for all q in [0, nk)
  const double pcut = opt.pcut_sigma * opt.omega;
  ctx.spheres = build_all_spheres(full.lattice(), ctx.pos, ctx.neg_q, mesh, opt.omega, pcut, nk);
  ctx.ng_lr_max = 0;
  for (const auto& spq : ctx.spheres) ctx.ng_lr_max = std::max(ctx.ng_lr_max, spq.ng());

  // Build runtime-verified crystal IBZ q-orbits (identical to periodic_xring_gspace.cu)
  std::vector<std::array<std::array<int, 3>, 3>> valid_ops;
  valid_ops.push_back({{{{1, 0, 0}}, {{0, 1, 0}}, {{0, 0, 1}}}});
  if (opt.use_ibz && nk > 1) {
    const Symmetry sym = s.invariant_operations();
    for (int op = 0; op < sym.nops(); ++op) {
      const auto R = sym.recip(op);
      if (R[0][0] == 1 && R[0][1] == 0 && R[0][2] == 0 &&
          R[1][0] == 0 && R[1][1] == 1 && R[1][2] == 0 &&
          R[2][0] == 0 && R[2][1] == 0 && R[2][2] == 1)
        continue;
      bool op_ok = true;
      for (int k = 0; k < nk && op_ok; ++k) {
        Vec3 rk{{0.0, 0.0, 0.0}};
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) rk[a] += static_cast<double>(R[a][b]) * points[k][b];
        int found = -1;
        for (int j = 0; j < nk; ++j) {
          bool match = true;
          for (int a = 0; a < 3; ++a) {
            const double diff = rk[a] - points[j][a];
            if (std::abs(diff - std::round(diff)) > 1.0e-6) match = false;
          }
          if (match) {
            found = j;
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
          }
        }
      }
      if (op_ok) valid_ops.push_back(R);
    }
  }
  ctx.used_ibz = (valid_ops.size() > 1);

  std::vector<bool> visited(nk, false);
  for (int qi = 0; qi < nk; ++qi) {
    if (visited[qi]) continue;
    int orbit_sz = 0;
    const Vec3 qv = ctx.spheres[qi].q;
    for (const auto& R : valid_ops) {
      for (int sgn : {1, -1}) {
        Index q_rot{};
        bool on_grid = true;
        for (int a = 0; a < 3; ++a) {
          double val = 0.0;
          for (int b = 0; b < 3; ++b) val += static_cast<double>(sgn * R[a][b]) * qv[b];
          const double scaled = val * mesh[a];
          const long long iv = std::llround(scaled);
          if (std::abs(scaled - static_cast<double>(iv)) > 1.0e-5) {
            on_grid = false;
            break;
          }
          q_rot[a] = static_cast<int>((iv % mesh[a] + mesh[a]) % mesh[a]);
        }
        if (!on_grid) continue;
        const int qj = ctx.slot[shifted_idx({}, q_rot, 1, mesh)];
        if (!visited[qj]) {
          visited[qj] = true;
          ++orbit_sz;
        }
      }
    }
    if (orbit_sz > 0) {
      ctx.q_orbits.push_back({qi, static_cast<double>(orbit_sz) / static_cast<double>(nk)});
    }
  }

  const bool use_fp64 = opt.fp64_body || exact_1e;
  if (use_real_gamma) {
    if (use_fp64) return run_isdf_xring_typed<double>(s, ctx, psi, opt);
    return run_isdf_xring_typed<float>(s, ctx, psi, opt);
  }
  if (use_fp64) return run_isdf_xring_typed<c64>(s, ctx, psi, opt);
  return run_isdf_xring_typed<c32>(s, ctx, psi, opt);
}

PeriodicXringResult periodic_isdf_xring_gspace(System& s, const c64* psi, const double* energies,
                                               const double* occ, const double* dos_weight,
                                               const std::array<int, 3>& mesh,
                                               const PeriodicXringOptions& opt) {
  return periodic_isdf_xring_and_drpa(s, psi, energies, occ, dos_weight, mesh, opt).xring;
}

PeriodicXringResult periodic_isdf_xring_gspace(System& s, const PeriodicXringOptions& opt) {
  const ScfResult& r0 = s.last_scf;
  LDFT_REQUIRE(s.committed() && r0.converged && s.davidson != nullptr,
               "periodic Bloch-ISDF xring: need a converged SCF state");
  const auto mesh = uniform_kmesh_shape(s);
  return periodic_isdf_xring_gspace(s, s.davidson->psi(), r0.eigenvalues.data(),
                                    r0.occupations.data(), nullptr, mesh, opt);
}

}  // namespace ldft
