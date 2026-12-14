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
#include <cmath>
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
    gemm_batched_tc(dev, tc_mode, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                    stride_c, batch);
  } else if constexpr (std::is_same_v<T, c32>) {
    gemm_batched_c32_tc(dev, tc_mode, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                        stride_c, batch);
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

template <class QScalar>
void symmetrize_q_one(Device& dev, QScalar* d_mat, int n) {
  if (n <= 0) return;
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64;
    const i64 c = idx / n64;
    if (r <= c) {
      const i64 j = r * n64 + c;
      const QScalar a = q_scale(d_mat[idx] + q_conj(d_mat[j]), 0.5);
      d_mat[idx] = (r == c) ? q_from_real<QScalar>(q_real(a)) : a;
      d_mat[j] = (r == c) ? q_from_real<QScalar>(q_real(a)) : q_conj(a);
    }
  });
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
  double mult = 2.5;
  if (const char* env = std::getenv("LOUPDFT_ISDF_NMU_MULT")) {
    const double v = std::atof(env);
    if (std::isfinite(v) && v >= 1.0 && v <= 8.0) mult = v;
  }
  return mult;
}

int choose_nmu(i64 nfft, int ng_lr_max, int n_occ_max) {
  const double mult = parse_nmu_mult();
  const int ng_safe = std::max(1, ng_lr_max);
  int nmu = static_cast<int>(std::ceil(mult * static_cast<double>(ng_safe)));
  nmu = std::max(nmu, std::max(2 * ng_safe, 6 * n_occ_max));
  const bool explicit_mult = (std::getenv("LOUPDFT_ISDF_NMU_MULT") != nullptr);
  const int cap = explicit_mult
      ? static_cast<int>(std::min<i64>(nfft, static_cast<i64>(std::ceil(mult * static_cast<double>(ng_safe))) + 6 * n_occ_max))
      : static_cast<int>(std::min<i64>(nfft, 4LL * ng_safe));
  if (!explicit_mult) {
    nmu = std::min(nmu, std::max(cap, std::min<int>(static_cast<int>(nfft), 6 * n_occ_max)));
  } else {
    nmu = std::min(nmu, cap);
  }
  nmu = std::max(1, static_cast<int>(std::min<i64>(nfft, nmu)));
  return nmu;
}

// -----------------------------------------------------------------------------
// GPU Reduction Kernels (HIP-portable: LDFT_HIP_BOUNDS(128), zero warp-size assumptions)
// -----------------------------------------------------------------------------

// Real-Gamma nk == 1 contraction: sum_{r, lam, sig} w_mode[r] * Z0[lam, sig] * S1[r, lam, sig] * S1[r, sig, lam]
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_contract_gamma_real_kernel(
    const double* __restrict__ Z0, const T* __restrict__ S1, const double* __restrict__ w_mode,
    int b_r, int nmu, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const i64 tot = static_cast<i64>(b_r) * mm;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 r = idx / mm;
    const i64 rem = idx - r * mm;
    const i64 lam = rem % nmu;
    const i64 sig = rem / nmu;
    const double z = Z0[rem];
    const double s1 = static_cast<double>(S1[idx]);
    const double s2 = static_cast<double>(S1[r * mm + lam * nmu + sig]);
    local += w_mode[r] * z * s1 * s2;
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Complex nk == 1 contraction: sum_{r, lam, sig} w_mode[r] * Re(Z0[lam, sig] * S1[r, lam, sig] * conj(S2_bar[r, lam, sig]))
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_contract_gamma_cplx_kernel(
    const c64* __restrict__ Z0, const T* __restrict__ S1, const T* __restrict__ S2_bar,
    const double* __restrict__ w_mode, int b_r, int nmu, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 mm = static_cast<i64>(nmu) * nmu;
  const i64 tot = static_cast<i64>(b_r) * mm;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 r = idx / mm;
    const i64 rem = idx - r * mm;
    const c64 z = Z0[rem];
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

// Periodic 3D k-FFT R-space contraction (Yeh & Morales, JCTC 19, 6197 (2023)):
//   (1 / nk) * sum_{r, lam_loc, sig, R} w_mode[r] * Re(e^{-i q.R} * Z_R[lam, sig, R] * S1_R[r, lam_loc, sig, R] * conj(S2b_R[...]))
// Layout of Z_R: [(lam + sig * nmu) * nk + R].
// Layout of S1_R, S2b_R: [((r * b_lam + lam_loc) * nmu + sig) * nk + R].
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void isdf_contract_kfft_kernel(
    const c64* __restrict__ Z_R, const c64* __restrict__ q_phase,
    const T* __restrict__ S1_R, const T* __restrict__ S2b_R,
    const double* __restrict__ w_mode, int b_r, int lam0, int b_lam, int nmu, int nk,
    double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 pair_stride = static_cast<i64>(b_lam) * nmu * nk;
  const i64 tot = static_cast<i64>(b_r) * pair_stride;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 r = idx / pair_stride;
    const i64 rem = idx - r * pair_stride;
    const i64 R = rem % nk;
    const i64 ls = rem / nk;
    const i64 sig = ls % nmu;
    const i64 lam = lam0 + ls / nmu;
    const c64 z = Z_R[(lam + sig * nmu) * nk + R] * q_phase[R];
    const c64 s1 = IsdfTraits<T>::to_q(S1_R[idx]);
    const c64 s2b = IsdfTraits<T>::to_q(S2b_R[idx]);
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

// Batched Re(sum_{i, j} U1[r, i, j] * conj(U2[r, i, j])) for head-exchange contractions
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
    local += w_mode[r] * IsdfTraits<T>::re_conj_mul(U2[idx], U1[idx]);
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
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

  // Per-spin energies, occupations, optical dipole heads
  std::array<std::vector<double>, 2> h_eo, h_fo, h_ev, h_fv;
  std::array<std::vector<double>, 2> h_e_act, h_f_act;
  std::array<std::vector<c64>, 2> h_head_plus, h_head_minus;
  std::array<std::vector<double>, 2> h_head_real;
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
  QScalar* Z_0 = nullptr;                             // [nmu x nmu] at p = 0 (body-only)
  c64* Z_R = nullptr;                                 // [nmu * nmu * nk] forward k-FFT of Z(p) (nk > 1)
  double* d_qvec = nullptr;                           // [13 * 4] Lebedev directions if do_hw
};

struct QEvalStats {
  double ex2 = 0.0;
  double ho = 0.0;
  i64 rank_sum = 0;
  i64 rank_cnt = 0;
};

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
  std::vector<QScalar> h_Z0;                          // [nmu * nmu]
  std::vector<c64> h_Z_R;                             // [nmu * nmu * nk] (nk > 1)
  std::vector<std::vector<QScalar>> h_zeta_w_ibz;     // [nq_ibz][ng_q * nmu]
  std::vector<std::vector<QScalar>> h_pi_ibz;         // [nq_ibz][nomega * nmu * nmu]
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
  rep.Z_0 = ar.alloc<QScalar>(static_cast<i64>(pay.nmu) * pay.nmu);
  dev.upload(rep.Z_0, pay.h_Z0.data(), pay.h_Z0.size() * sizeof(QScalar));
  if (ctx.nk > 1) {
    rep.Z_R = ar.alloc<c64>(static_cast<i64>(pay.h_Z_R.size()));
    dev.upload(rep.Z_R, pay.h_Z_R.data(), pay.h_Z_R.size() * sizeof(c64));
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
// Handles BOTH nk == 1 (zero k-FFT; real-Gamma skips S2 completely!) and nk > 1 (3D k-FFT via isdf_kmesh_fft3d).
// Optionally also evaluates exact p = 0 dipole head K_head = (1/3) sum_c conj(h^+) h^- on the N_k pairs k2 = k1 + q
// reusing the ALREADY-computed W1 / W2!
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
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();

  const int nk = ctx.nk;
  const int nmu = rep.nmu;
  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
  if (R_tot <= 0 || no <= 0 || nv <= 0 || nmu <= 0) return;

  const TcMode tc_mode = default_corr_tc_mode(dev);
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 m_no = static_cast<i64>(nmu) * no;
  const i64 m_nv = static_cast<i64>(nmu) * nv;
  const i64 mm = static_cast<i64>(nmu) * nmu;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
  const std::size_t budget = std::min<std::size_t>(256ULL << 20, std::max<std::size_t>(32ULL << 20, avail / 3));

  // Choose lambda slab b_lam (always nmu when 1 mode fits in budget!) and mode tile b_r so VRAM <= budget.
  const std::size_t s_copies = (nk == 1 && is_real) ? 1ULL : 2ULL;
  const std::size_t one_mode_s = s_copies * static_cast<std::size_t>(mm) * static_cast<std::size_t>(nk) * sizeof(T);
  const std::size_t one_mode_work =
      (static_cast<std::size_t>(std::max(m_no, m_nv)) + 2ULL * static_cast<std::size_t>(nov) +
       2ULL * static_cast<std::size_t>(m_no) + static_cast<std::size_t>(mm)) *
      sizeof(T);

  int b_lam = nmu;
  int b_r = 1;
  if (one_mode_s + one_mode_work <= budget) {
    b_r = std::min(R_tot, std::max(1, std::min(64, static_cast<int>(budget / std::max<std::size_t>(1, one_mode_s + one_mode_work)))));
  } else if (nk > 1) {
    const std::size_t per_lam = s_copies * static_cast<std::size_t>(nmu) * static_cast<std::size_t>(nk) * sizeof(T) +
                                static_cast<std::size_t>(nmu) * sizeof(T);
    const std::size_t fixed_w = (static_cast<std::size_t>(std::max(m_no, m_nv)) + 2ULL * static_cast<std::size_t>(nov) +
                                 2ULL * static_cast<std::size_t>(m_no)) *
                                sizeof(T);
    const std::size_t rem_b = (budget > fixed_w) ? (budget - fixed_w) : (budget / 2);
    b_lam = std::min(nmu, std::max(1, static_cast<int>(rem_b / std::max<std::size_t>(1, per_lam))));
    b_r = 1;
  }

  T* d_LP = ar.alloc<T>(static_cast<i64>(b_r) * std::max(m_no, m_nv));
  T* d_W1 = ar.alloc<T>(static_cast<i64>(b_r) * nov);
  T* d_W2 = (!is_real || nk > 1) ? ar.alloc<T>(static_cast<i64>(b_r) * nov) : nullptr;
  T* d_T1 = ar.alloc<T>(static_cast<i64>(b_r) * m_no);
  T* d_U2 = (!is_real || nk > 1) ? ar.alloc<T>(static_cast<i64>(b_r) * static_cast<i64>(b_lam) * no) : nullptr;
  T* d_S_tmp = (nk > 1) ? ar.alloc<T>(static_cast<i64>(b_r) * static_cast<i64>(b_lam) * nmu) : nullptr;

  T* d_S1 = ar.alloc<T>(static_cast<i64>(b_r) * static_cast<i64>(b_lam) * nmu * nk);
  T* d_S2b = (nk == 1 && is_real) ? nullptr : ar.alloc<T>(static_cast<i64>(b_r) * static_cast<i64>(b_lam) * nmu * nk);

  // Optional scratch for p = 0 dipole head (ha[no x nv], hb_conj[no x nv])
  T* d_ha = add_p0_khead ? ar.alloc<T>(nov) : nullptr;
  T* d_hb_conj = add_p0_khead ? ar.alloc<T>(nov) : nullptr;

  const double* eo_all = rep.sp[sp].eo;
  const double* fo_all = rep.sp[sp].fo;
  const double* ev_all = rep.sp[sp].ev;
  const double* fv_all = rep.sp[sp].fv;

  for (int r0 = 0; r0 < R_tot; r0 += b_r) {
    const int br = std::min(b_r, R_tot - r0);
    const T* L_tile = d_L_tilde ? (d_L_tilde + static_cast<i64>(r0) * nmu) : nullptr;
    const QScalar* Lh_tile = d_L_head ? (d_L_head + static_cast<i64>(r0) * 3) : nullptr;
    const double* w_tile = d_w_mode + r0;

    if (nk == 1) {
      const QScalar* hp0 = rep.sp[sp].head_plus;
      const QScalar* hm0 = rep.sp[sp].head_minus;
      build_ab_tilde_tile<T>(dev, tc_mode, nmu, no, nv, br, L_tile, Lh_tile,
                             rep.psi_o_t[sp], rep.psi_v_t[sp],
                             rep.psi_o_t[sp], rep.psi_v_t[sp],
                             hp0, hm0, d_W1, d_W2, d_LP);
      // Scale W1 and W2 by alpha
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
        d_W1[t] = IsdfTraits<T>::scale_real(d_W1[t], al);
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
          d_W2[t] = IsdfTraits<T>::scale_real(d_W2[t], al);
        });
      }

      // Optional (1/3) K_head at p = 0 (reusing scaled W1, W2!)
      if (add_p0_khead && hp0 != nullptr) {
        const T* W2_khead = d_W2;
        T* W2_real_trans = nullptr;
        ArenaScope kh_sc(ar);
        if constexpr (is_real) {
          W2_real_trans = ar.alloc<T>(static_cast<i64>(br) * nov);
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
                                        w_tile, p0_khead_scale * (1.0 / 3.0), d_acc);
        }
      }

      // GEMM 2: T1[r] = W1[r] * Psi_v^H  (no x nmu)
      isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, no, nmu, nv, one,
                        d_W1, no, nov, rep.psi_v_t[sp], nmu, 0, zero, d_T1, no, m_no, br);
      // GEMM 3: S1[r] = Psi_o * T1[r]    (nmu x nmu)
      isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, nmu, no, one,
                        rep.psi_o_t[sp], nmu, 0, d_T1, no, m_no, zero, d_S1, nmu, mm, br);

      if constexpr (is_real) {
        const i64 tot = static_cast<i64>(br) * mm;
        const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
        isdf_contract_gamma_real_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
            rep.Z_0, d_S1, w_tile, br, nmu, global_scale, d_acc);
        LDFT_CUDA(gpuGetLastError());
      } else {
        // S2_bar[r] = (Psi_v * W2[r]) * Psi_o^H  -> O(no * nmu * (nv + nmu))
        isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, no, nv, one,
                          rep.psi_v_t[sp], nmu, 0, d_W2, nv, nov, zero, d_U2, nmu, m_no, br);
        isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, nmu, nmu, no, one,
                          d_U2, nmu, m_no, rep.psi_o_t[sp], nmu, 0, zero, d_S2b, nmu, mm, br);
        const i64 tot = static_cast<i64>(br) * mm;
        const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
        isdf_contract_gamma_cplx_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
            rep.Z_0, d_S1, d_S2b, w_tile, br, nmu, global_scale, d_acc);
        LDFT_CUDA(gpuGetLastError());
      }
      continue;
    }

    // --- nk > 1: Periodic 3D k-FFT Convolution (with optional lambda-slabbing if huge) ---
    if constexpr (!is_real) {
      // If p0_khead requested (q != 0, p = 0 => k2 = k1 + q = ka, kb = k1), evaluate ONCE outside lam0 loop!
      if (add_p0_khead && rep.sp[sp].head_plus != nullptr) {
        for (int k1 = 0; k1 < nk; ++k1) {
          const int ka = kplus[k1];
          const int k2 = ka;
          const int kb = k1;
          const T* po1 = rep.psi_o_t[sp] + static_cast<i64>(k1) * m_no;
          const T* pva = rep.psi_v_t[sp] + static_cast<i64>(ka) * m_nv;
          const T* po2 = rep.psi_o_t[sp] + static_cast<i64>(k2) * m_no;
          const T* pvb = rep.psi_v_t[sp] + static_cast<i64>(kb) * m_nv;
          const QScalar* hp1 = rep.sp[sp].head_plus + static_cast<i64>(k1) * nov * 3;
          const QScalar* hm2 = rep.sp[sp].head_minus + static_cast<i64>(k2) * nov * 3;
          build_ab_tilde_tile<T>(dev, tc_mode, nmu, no, nv, br, L_tile, Lh_tile,
                                 po1, pva, po2, pvb, Lh_tile ? hp1 : nullptr, Lh_tile ? hm2 : nullptr,
                                 d_W1, d_W2, d_LP);
          const double* eo1 = eo_all + static_cast<i64>(k1) * no;
          const double* fo1 = fo_all + static_cast<i64>(k1) * no;
          const double* eva = ev_all + static_cast<i64>(ka) * nv;
          const double* fva = fv_all + static_cast<i64>(ka) * nv;
          const double* eo2 = eo_all + static_cast<i64>(k2) * no;
          const double* fo2 = fo_all + static_cast<i64>(k2) * no;
          const double* evb = ev_all + static_cast<i64>(kb) * nv;
          const double* fvb = fv_all + static_cast<i64>(kb) * nv;
          parallel_for(dev, static_cast<i64>(br) * nov, [=] __device__(i64 t) {
            const i64 rem = t % nov;
            const int i = static_cast<int>(rem % no);
            const int a = static_cast<int>(rem / no);
            const double df1 = fo1[i] - fva[a];
            const double d1 = eva[a] - eo1[i];
            double al1 = 0.0;
            if (df1 > 1.0e-12 && d1 > 1.0e-10) {
              al1 = is_laplace ? (df1 * exp(-param * d1)) : (df1 * (2.0 * d1) / (d1 * d1 + param));
            }
            d_W1[t] = IsdfTraits<T>::scale_real(d_W1[t], al1);
            const int b = static_cast<int>(rem % nv);
            const int j = static_cast<int>(rem / nv);
            const double df2 = fo2[j] - fvb[b];
            const double d2 = evb[b] - eo2[j];
            double al2 = 0.0;
            if (df2 > 1.0e-12 && d2 > 1.0e-10) {
              al2 = is_laplace ? (df2 * exp(-param * d2)) : (df2 * (2.0 * d2) / (d2 * d2 + param));
            }
            d_W2[t] = IsdfTraits<T>::scale_real(d_W2[t], al2);
          });
          for (int c = 0; c < 3; ++c) {
            parallel_for(dev, nov, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % no);
              const int a = static_cast<int>(idx / no);
              const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3 + c;
              d_ha[idx] = IsdfTraits<T>::from_q(hp1[ia3]);
              d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hm2[ia3]));
            });
            contract_modes_times_khead<T>(dev, tc_mode, br, no, nv, d_W1, d_W2, d_ha, d_hb_conj,
                                          w_tile, p0_khead_scale * (1.0 / 3.0), d_acc);
          }
        }
      }

      for (int lam0 = 0; lam0 < nmu; lam0 += b_lam) {
        const int bl = std::min(b_lam, nmu - lam0);
        const i64 bl_m = static_cast<i64>(bl) * nmu;
        const i64 bl_o = static_cast<i64>(bl) * no;
        const i64 pair_stride = bl_m * nk;

        for (int k_code = 0; k_code < nk; ++k_code) {
          const int k = ctx.slot[k_code];
          const int ka = kplus[k];
          const int kb = kminus[k];
          const T* pok = rep.psi_o_t[sp] + static_cast<i64>(k) * m_no;
          const T* pva = rep.psi_v_t[sp] + static_cast<i64>(ka) * m_nv;
          const T* pvb = rep.psi_v_t[sp] + static_cast<i64>(kb) * m_nv;
          const QScalar* hpk = (Lh_tile && rep.sp[sp].head_plus)
                                   ? (rep.sp[sp].head_plus + static_cast<i64>(k) * nov * 3)
                                   : nullptr;
          const QScalar* hmk = (Lh_tile && rep.sp[sp].head_minus)
                                   ? (rep.sp[sp].head_minus + static_cast<i64>(k) * nov * 3)
                                   : nullptr;

          build_ab_tilde_tile<T>(dev, tc_mode, nmu, no, nv, br, L_tile, Lh_tile,
                                 pok, pva, pok, pvb, hpk, hmk, d_W1, d_W2, d_LP);

          const double* eok = eo_all + static_cast<i64>(k) * no;
          const double* fok = fo_all + static_cast<i64>(k) * no;
          const double* eva = ev_all + static_cast<i64>(ka) * nv;
          const double* fva = fv_all + static_cast<i64>(ka) * nv;
          const double* evb = ev_all + static_cast<i64>(kb) * nv;
          const double* fvb = fv_all + static_cast<i64>(kb) * nv;

          parallel_for(dev, static_cast<i64>(br) * nov, [=] __device__(i64 t) {
            const i64 rem = t % nov;
            const int i = static_cast<int>(rem % no);
            const int a = static_cast<int>(rem / no);
            const double df1 = fok[i] - fva[a];
            const double d1 = eva[a] - eok[i];
            double al1 = 0.0;
            if (df1 > 1.0e-12 && d1 > 1.0e-10) {
              al1 = is_laplace ? (df1 * exp(-param * d1)) : (df1 * (2.0 * d1) / (d1 * d1 + param));
            }
            d_W1[t] = IsdfTraits<T>::scale_real(d_W1[t], al1);
            const int b = static_cast<int>(rem % nv);
            const int j = static_cast<int>(rem / nv);
            const double df2 = fok[j] - fvb[b];
            const double d2 = evb[b] - eok[j];
            double al2 = 0.0;
            if (df2 > 1.0e-12 && d2 > 1.0e-10) {
              al2 = is_laplace ? (df2 * exp(-param * d2)) : (df2 * (2.0 * d2) / (d2 * d2 + param));
            }
            d_W2[t] = IsdfTraits<T>::scale_real(d_W2[t], al2);
          });

          // S1[r][bl x nmu] = Psi_o[lam0..lam0+bl, :] * (W1[r] * Psi_v(ka)^H)
          isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, no, nmu, nv, one,
                            d_W1, no, nov, pva, nmu, 0, zero, d_T1, no, m_no, br);
          isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', bl, nmu, no, one,
                            pok + lam0, nmu, 0, d_T1, no, m_no, zero, d_S_tmp, bl, bl_m, br);
          parallel_for(dev, static_cast<i64>(br) * bl_m, [=] __device__(i64 t) {
            const i64 r = t / bl_m;
            const i64 rem = t - r * bl_m;
            const i64 lam_l = rem % bl;
            const i64 sig = rem / bl;
            d_S1[r * pair_stride + (lam_l * nmu + sig) * nk + k_code] = d_S_tmp[t];
          });

          // S2_bar[r][bl x nmu] = (Psi_v(kb)[lam0..lam0+bl, :] * W2[r]) * Psi_o(k)^H
          isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', bl, no, nv, one,
                            pvb + lam0, nmu, 0, d_W2, nv, nov, zero, d_U2, bl, bl_o, br);
          isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, bl, nmu, no, one,
                            d_U2, bl, bl_o, pok, nmu, 0, zero, d_S_tmp, bl, bl_m, br);
          parallel_for(dev, static_cast<i64>(br) * bl_m, [=] __device__(i64 t) {
            const i64 r = t / bl_m;
            const i64 rem = t - r * bl_m;
            const i64 lam_l = rem % bl;
            const i64 sig = rem / bl;
            d_S2b[r * pair_stride + (lam_l * nmu + sig) * nk + k_code] = d_S_tmp[t];
          });
        }

        // Batched 3D k-FFT along k-mesh: S1(k1) -> S1_hat(R), S2_bar(k2) -> S2b_hat(R)
        const int nbatch_fft = static_cast<int>(static_cast<i64>(br) * bl_m);
        isdf_kmesh_fft3d(dev, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], nbatch_fft, /*inverse=*/false, d_S1);
        isdf_kmesh_fft3d(dev, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], nbatch_fft, /*inverse=*/false, d_S2b);

        const i64 tot = static_cast<i64>(br) * pair_stride;
        const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
        isdf_contract_kfft_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
            rep.Z_R, d_q_phase, d_S1, d_S2b, w_tile, br, lam0, bl, nmu, nk,
            global_scale / static_cast<double>(nk), d_acc);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Exact (q = 0, p = 0) Coupled 13-Direction Lebedev Head+Wings Helpers
// -----------------------------------------------------------------------------

// Evaluate exact 13-direction Lebedev EX2 head x head term at k1 = k2 = k for one Laplace node t:
//   0.5 * g_s * q_weight * w_tau * sum_d w_d * Re(D_head_d * K_head_d)
template <class T>
void add_ex2_head_head_laplace(Device& dev, TcMode tc_mode, const IsdfContext& ctx,
                               const DevIsdfReplicas<T>& rep, int sp, int k,
                               double tau, double scale, double* d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
  if (no == 0 || nv == 0 || !rep.sp[sp].head_plus) return;
  const i64 nov = static_cast<i64>(no) * nv;
  const double* eok = rep.sp[sp].eo + static_cast<i64>(k) * no;
  const double* fok = rep.sp[sp].fo + static_cast<i64>(k) * no;
  const double* evk = rep.sp[sp].ev + static_cast<i64>(k) * nv;
  const double* fvk = rep.sp[sp].fv + static_cast<i64>(k) * nv;
  const QScalar* hpk = rep.sp[sp].head_plus + static_cast<i64>(k) * nov * 3;
  const QScalar* hmk = rep.sp[sp].head_minus + static_cast<i64>(k) * nov * 3;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  T* d_W1 = ar.alloc<T>(nov);
  T* d_W2 = ar.alloc<T>(nov);
  T* d_ha = ar.alloc<T>(nov);
  T* d_hb_conj = ar.alloc<T>(nov);
  double* d_w1 = ar.alloc<double>(1);

  for (int d = 0; d < 13; ++d) {
    const double qx = kLebedev26[d].x;
    const double qy = kLebedev26[d].y;
    const double qz = kLebedev26[d].z;
    const double wd = kLebedev26[d].w;
    dev.upload(d_w1, &wd, sizeof(double));
    parallel_for(dev, nov, [=] __device__(i64 idx) {
      const int i = static_cast<int>(idx % no);
      const int a = static_cast<int>(idx / no);
      const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3;
      const QScalar ha_v = q_scale(hpk[ia3 + 0], qx) + q_scale(hpk[ia3 + 1], qy) + q_scale(hpk[ia3 + 2], qz);
      const QScalar hb_v = q_scale(hmk[ia3 + 0], qx) + q_scale(hmk[ia3 + 1], qy) + q_scale(hmk[ia3 + 2], qz);
      const double df = fok[i] - fvk[a];
      const double de = evk[a] - eok[i];
      const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * exp(-tau * de)) : 0.0;
      d_ha[idx] = IsdfTraits<T>::from_q(ha_v);
      d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hb_v));
      d_W1[idx] = IsdfTraits<T>::from_q(q_scale(ha_v, al));
      // W2 is col-major [nv x no]: W2[a + i * nv] = al * hb_v
      d_W2[static_cast<i64>(i) * nv + a] = IsdfTraits<T>::from_q(q_scale(hb_v, al));
    });
    contract_modes_times_khead<T>(dev, tc_mode, 1, no, nv, d_W1, d_W2, d_ha, d_hb_conj, d_w1, scale, d_acc);
  }
}

// Evaluate exact coupled (q = 0, p = 0) HO E_d head-wing perturbation for one frequency iw and one k:
//   - If include_kbody == true (nk == 1): contracts dDW_{E,d} * (K_body + K_{head,d})
//   - If include_kbody == false (nk > 1, where DW_main * K_body already included sum_d w_d dDW_{E,d} * K_body):
//     contracts ONLY dDW_{E,d} * K_{head,d}!
template <class T>
void add_ho_ed_coupled_k(Device& dev, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep,
                         int sp, int k, double w2, double ho_pref,
                         const std::array<int, 13>& r_E, const std::array<int, 13>& off_E,
                         const std::vector<typename IsdfTraits<T>::QScalar>& h_F_head,
                         const std::vector<T>& h_Ft_body,
                         const std::vector<double>& h_s_E,
                         bool include_kbody, double* d_acc) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  const int R_E_tot = static_cast<int>(h_s_E.size());
  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv, nmu = rep.nmu;
  if (R_E_tot == 0 || no == 0 || nv == 0) return;

  const TcMode tc_mode = default_corr_tc_mode(dev);
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 m_no = static_cast<i64>(nmu) * no;
  const i64 m_nv = static_cast<i64>(nmu) * nv;
  const i64 mm = static_cast<i64>(nmu) * nmu;

  const double* eok = rep.sp[sp].eo + static_cast<i64>(k) * no;
  const double* fok = rep.sp[sp].fo + static_cast<i64>(k) * no;
  const double* evk = rep.sp[sp].ev + static_cast<i64>(k) * nv;
  const double* fvk = rep.sp[sp].fv + static_cast<i64>(k) * nv;
  const QScalar* hpk = rep.sp[sp].head_plus + static_cast<i64>(k) * nov * 3;
  const QScalar* hmk = rep.sp[sp].head_minus + static_cast<i64>(k) * nov * 3;
  const T* pok = rep.psi_o_t[sp] + static_cast<i64>(k) * m_no;
  const T* pvk = rep.psi_v_t[sp] + static_cast<i64>(k) * m_nv;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);

  T* d_Ft_all = (!h_Ft_body.empty()) ? ar.alloc<T>(static_cast<i64>(nmu) * R_E_tot) : nullptr;
  if (d_Ft_all) dev.upload(d_Ft_all, h_Ft_body.data(), h_Ft_body.size() * sizeof(T));

  int max_re = 0;
  for (int d = 0; d < 13; ++d) max_re = std::max(max_re, r_E[d]);
  if (max_re == 0) return;

  T* d_LP = ar.alloc<T>(static_cast<i64>(max_re) * std::max(m_no, m_nv));
  T* d_W1 = ar.alloc<T>(static_cast<i64>(max_re) * nov);
  T* d_W2 = ar.alloc<T>(static_cast<i64>(max_re) * nov);
  T* d_ha = ar.alloc<T>(nov);
  T* d_hb_conj = ar.alloc<T>(nov);
  QScalar* d_Lh = ar.alloc<QScalar>(static_cast<i64>(max_re) * 3);
  double* d_ws = ar.alloc<double>(max_re);

  T* d_T1 = include_kbody ? ar.alloc<T>(static_cast<i64>(max_re) * m_no) : nullptr;
  T* d_U2 = (include_kbody && !is_real) ? ar.alloc<T>(static_cast<i64>(max_re) * m_no) : nullptr;
  T* d_S1 = include_kbody ? ar.alloc<T>(static_cast<i64>(max_re) * mm) : nullptr;
  T* d_S2b = (include_kbody && !is_real) ? ar.alloc<T>(static_cast<i64>(max_re) * mm) : nullptr;

  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const T one = IsdfTraits<T>::one();
  const T zero = IsdfTraits<T>::zero();

  for (int d = 0; d < 13; ++d) {
    const int re = r_E[d];
    if (re == 0) continue;
    const int off = off_E[d];
    const double qx = kLebedev26[d].x;
    const double qy = kLebedev26[d].y;
    const double qz = kLebedev26[d].z;
    const double wd = kLebedev26[d].w;

    std::vector<QScalar> h_Lh(static_cast<std::size_t>(re) * 3);
    std::vector<double> h_ws(re);
    for (int r = 0; r < re; ++r) {
      const QScalar f0 = h_F_head[off + r];
      h_Lh[3 * r + 0] = q_scale(f0, qx);
      h_Lh[3 * r + 1] = q_scale(f0, qy);
      h_Lh[3 * r + 2] = q_scale(f0, qz);
      h_ws[r] = wd * h_s_E[off + r];
    }
    dev.upload(d_Lh, h_Lh.data(), h_Lh.size() * sizeof(QScalar));
    dev.upload(d_ws, h_ws.data(), h_ws.size() * sizeof(double));

    const T* Ft_d = d_Ft_all ? (d_Ft_all + static_cast<i64>(off) * nmu) : nullptr;
    build_ab_tilde_tile<T>(dev, tc_mode, nmu, no, nv, re, Ft_d, d_Lh,
                           pok, pvk, pok, pvk, hpk, hmk, d_W1, is_real ? nullptr : d_W2, d_LP);

    if constexpr (is_real) {
      parallel_for(dev, static_cast<i64>(re) * nov, [=] __device__(i64 t) {
        const i64 r = t / nov;
        const i64 rem = t - r * nov;
        const int i = static_cast<int>(rem % no);
        const int a = static_cast<int>(rem / no);
        const double df = fok[i] - fvk[a];
        const double de = evk[a] - eok[i];
        const double al = (df > 1.0e-12 && de > 1.0e-10) ? (df * (2.0 * de) / (de * de + w2)) : 0.0;
        const T v = IsdfTraits<T>::scale_real(d_W1[t], al);
        d_W1[t] = v;
        // W2[r][a + i * nv] = W1[r][i + a * no]
        d_W2[r * nov + static_cast<i64>(i) * nv + a] = v;
      });
    } else {
      parallel_for(dev, static_cast<i64>(re) * nov, [=] __device__(i64 t) {
        const i64 rem = t % nov;
        const int i = static_cast<int>(rem % no);
        const int a = static_cast<int>(rem / no);
        const double df1 = fok[i] - fvk[a];
        const double d1 = evk[a] - eok[i];
        const double al1 = (df1 > 1.0e-12 && d1 > 1.0e-10) ? (df1 * (2.0 * d1) / (d1 * d1 + w2)) : 0.0;
        d_W1[t] = IsdfTraits<T>::scale_real(d_W1[t], al1);
        const int b = static_cast<int>(rem % nv);
        const int j = static_cast<int>(rem / nv);
        const double df2 = fok[j] - fvk[b];
        const double d2 = evk[b] - eok[j];
        const double al2 = (df2 > 1.0e-12 && d2 > 1.0e-10) ? (df2 * (2.0 * d2) / (d2 * d2 + w2)) : 0.0;
        d_W2[t] = IsdfTraits<T>::scale_real(d_W2[t], al2);
      });
    }

    // 1) dDW_{E,d} * K_{head,d}
    parallel_for(dev, nov, [=] __device__(i64 idx) {
      const int i = static_cast<int>(idx % no);
      const int a = static_cast<int>(idx / no);
      const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3;
      const QScalar ha_v = q_scale(hpk[ia3 + 0], qx) + q_scale(hpk[ia3 + 1], qy) + q_scale(hpk[ia3 + 2], qz);
      const QScalar hb_v = q_scale(hmk[ia3 + 0], qx) + q_scale(hmk[ia3 + 1], qy) + q_scale(hmk[ia3 + 2], qz);
      d_ha[idx] = IsdfTraits<T>::from_q(ha_v);
      d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hb_v));
    });
    contract_modes_times_khead<T>(dev, tc_mode, re, no, nv, d_W1, d_W2, d_ha, d_hb_conj, d_ws, ho_pref, d_acc);

    // 2) Optional dDW_{E,d} * K_body (for nk == 1 where L_main was not built)
    if (include_kbody) {
      isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, no, nmu, nv, one,
                        d_W1, no, nov, pvk, nmu, 0, zero, d_T1, no, m_no, re);
      isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, nmu, no, one,
                        pok, nmu, 0, d_T1, no, m_no, zero, d_S1, nmu, mm, re);
      if constexpr (is_real) {
        const i64 tot = static_cast<i64>(re) * mm;
        const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
        isdf_contract_gamma_real_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
            rep.Z_0, d_S1, d_ws, re, nmu, ho_pref, d_acc);
        LDFT_CUDA(gpuGetLastError());
      } else {
        isdf_body_gemm<T>(dev, tc_mode, 'N', 'N', nmu, no, nv, one,
                          pvk, nmu, 0, d_W2, nv, nov, zero, d_U2, nmu, m_no, re);
        isdf_body_gemm<T>(dev, tc_mode, 'N', trans_H, nmu, nmu, no, one,
                          d_U2, nmu, m_no, pok, nmu, 0, zero, d_S2b, nmu, mm, re);
        const i64 tot = static_cast<i64>(re) * mm;
        const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
        isdf_contract_gamma_cplx_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
            rep.Z_0, d_S1, d_S2b, d_ws, re, nmu, ho_pref, d_acc);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Exact q = 0 Head (3x3) and Wings (ng_q x 3) Builder in FP64
// -----------------------------------------------------------------------------
template <class T>
void build_q0_head_wings(Device& dev, const IsdfContext& ctx, const DevIsdfReplicas<T>& rep,
                         const typename IsdfTraits<T>::QScalar* d_zeta_w0, int ng_0,
                         double w2, typename IsdfTraits<T>::QScalar* d_H,
                         typename IsdfTraits<T>::QScalar* d_W) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const QScalar one = q_one<QScalar>();
  const QScalar zero = q_zero<QScalar>();

  const int nk = ctx.nk;
  const int nmu = rep.nmu;
  dev.zero(d_H, 9 * sizeof(QScalar));
  if (ng_0 > 0) dev.zero(d_W, static_cast<i64>(ng_0) * 3 * sizeof(QScalar));

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  QScalar* d_W_isdf = (ng_0 > 0) ? ar.alloc_zero<QScalar>(static_cast<i64>(nmu) * 3) : nullptr;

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
      gemm_batched(dev, 'N', trans_H, 3, 3, static_cast<int>(total_cols), one,
                   d_Sh, 3, 0, d_Sh, 3, 0, one, d_H, 3, 0, 1);
    }

    if (ng_0 > 0) {
      const i64 m_no = static_cast<i64>(nmu) * no;
      const i64 m_nv = static_cast<i64>(nmu) * nv;
      QScalar* d_Hc = ar.alloc<QScalar>(nov);
      QScalar* d_X = ar.alloc<QScalar>(std::max(m_no, m_nv));
      for (int k = 0; k < nk; ++k) {
        const double* eok = eo + static_cast<i64>(k) * no;
        const double* fok = fo + static_cast<i64>(k) * no;
        const double* evk = ev + static_cast<i64>(k) * nv;
        const double* fvk = fv + static_cast<i64>(k) * nv;
        const QScalar* hpk = rep.sp[sp].head_plus + static_cast<i64>(k) * nov * 3;
        const QScalar* hmk = rep.sp[sp].head_minus + static_cast<i64>(k) * nov * 3;
        const QScalar* pok = rep.psi_o_q[sp] + static_cast<i64>(k) * m_no;
        const QScalar* pvk = rep.psi_v_q[sp] + static_cast<i64>(k) * m_nv;

        for (int dir = 0; dir < 3; ++dir) {
          // (+) term: sum_{i, a} gs_eff * w_ia * conj(Psi_o[mu, i]) * Psi_v[mu, a] * conj(h_plus[i, a, dir])
          parallel_for(dev, nov, [=] __device__(i64 t) {
            const int i = static_cast<int>(t % no);
            const int a = static_cast<int>(t / no);
            const double df = fok[i] - fvk[a];
            const double de = evk[a] - eok[i];
            const double w = (df > 1.0e-12 && de > 1.0e-10) ? (gs_eff * df * de / (de * de + w2)) : 0.0;
            d_Hc[t] = q_scale(hpk[(static_cast<i64>(i) * nv + a) * 3 + dir], w);
          });
          // X[mu, i] = (Psi_v * Hc^H)[mu, i] = sum_a Psi_v[mu, a] * conj(Hc[i, a])
          gemm_batched(dev, 'N', trans_H, nmu, no, nv, one, pvk, nmu, 0, d_Hc, no, 0, zero, d_X, nmu, 0, 1);
          parallel_for(dev, nmu, [=] __device__(i64 mu) {
            QScalar s = q_zero<QScalar>();
            for (int i = 0; i < no; ++i) s += q_conj_mul(pok[mu + static_cast<i64>(i) * nmu], d_X[mu + static_cast<i64>(i) * nmu]);
            d_W_isdf[mu + static_cast<i64>(dir) * nmu] += s;
          });

          if constexpr (!is_real) {
            // (-) term: sum_{i, a} g_s * w_ia * Psi_o[mu, i] * conj(Psi_v[mu, a]) * conj(h_minus[i, a, dir])
            parallel_for(dev, nov, [=] __device__(i64 t) {
              const int a = static_cast<int>(t % nv);
              const int i = static_cast<int>(t / nv);
              const double df = fok[i] - fvk[a];
              const double de = evk[a] - eok[i];
              const double w = (df > 1.0e-12 && de > 1.0e-10) ? (gs_eff * df * de / (de * de + w2)) : 0.0;
              d_Hc[t] = q_scale(hmk[(static_cast<i64>(i) * nv + a) * 3 + dir], w);
            });
            // X[mu, a] = (Psi_o * Hc^H)[mu, a] = sum_i Psi_o[mu, i] * conj(Hc[a, i])
            gemm_batched(dev, 'N', trans_H, nmu, nv, no, one, pok, nmu, 0, d_Hc, nv, 0, zero, d_X, nmu, 0, 1);
            parallel_for(dev, nmu, [=] __device__(i64 mu) {
              QScalar s = q_zero<QScalar>();
              for (int a = 0; a < nv; ++a) s += q_conj_mul(pvk[mu + static_cast<i64>(a) * nmu], d_X[mu + static_cast<i64>(a) * nmu]);
              d_W_isdf[mu + static_cast<i64>(dir) * nmu] += s;
            });
          }
        }
      }
    }
  }

  if (ng_0 > 0) {
    gemm_batched(dev, 'N', 'N', ng_0, 3, nmu, one, d_zeta_w0, ng_0, 0, d_W_isdf, nmu, 0, zero, d_W, ng_0, 0, 1);
  }
}

// -----------------------------------------------------------------------------
// Evaluate One IBZ q-Orbit (Step 3 Q->L_tilde + Step 4 EX2 + Step 4 HO)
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
  const int ng_q = ctx.spheres[q_idx].ng();
  const bool is_gamma_q = (ctx.pos[q_idx][0] == 0 && ctx.pos[q_idx][1] == 0 && ctx.pos[q_idx][2] == 0);
  const bool do_hw_q = is_gamma_q && ctx.do_hw;
  const bool need_offdiag = do_hw_q && (nk > 1);
  if ((do_hw_q ? 3 : 0) + ng_q == 0) return stats;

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

  // Upload weighted interpolating vectors zeta_w(q) [ng_q x nmu] in FP64
  QScalar* d_zeta_w = (ng_q > 0) ? ar.alloc<QScalar>(static_cast<i64>(ng_q) * nmu) : nullptr;
  if (ng_q > 0) {
    dev.upload(d_zeta_w, pay.h_zeta_w_ibz[orb_pos].data(), pay.h_zeta_w_ibz[orb_pos].size() * sizeof(QScalar));
  }

  double* d_acc = ar.alloc_zero<double>(2);  // d_acc[0] = ex2, d_acc[1] = ho

  // =========================================================================
  // Piece 1: EX2 (Analytic exact for nk == 1 && max_no <= 4; else Minimax Laplace + 3D k-FFT!)
  // =========================================================================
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
        if (ng_q > 0) {
          // Reconstruct exact ISDF A_body [ng_q x nov] and B_body [ng_q x nov] in FP64 (tiny: no <= 4!)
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
          QScalar* d_A = ar.alloc<QScalar>(static_cast<i64>(ng_q) * nov);
          gemm_batched(dev, 'N', 'N', ng_q, static_cast<int>(nov), nmu, qone,
                       d_zeta_w, ng_q, 0, d_C_ov, nmu, 0, qzero, d_A, ng_q, 0, 1);
          QScalar* d_B = d_A;
          if constexpr (!is_real) {
            parallel_for(dev, static_cast<i64>(nmu) * nov, [=] __device__(i64 t) {
              const i64 col = t / nmu;
              const i64 mu = t - col * nmu;
              const int i = static_cast<int>(col / nv);
              const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
              d_C_ov[t] = q_conj_mul(pv[mu + static_cast<i64>(a) * nmu], po[mu + static_cast<i64>(i) * nmu]);
            });
            d_B = ar.alloc<QScalar>(static_cast<i64>(ng_q) * nov);
            gemm_batched(dev, 'N', 'N', ng_q, static_cast<int>(nov), nmu, qone,
                         d_zeta_w, ng_q, 0, d_C_ov, nmu, 0, qzero, d_B, ng_q, 0, 1);
          }
          d_D = ar.alloc<QScalar>(nov * nov);
          d_K = ar.alloc<QScalar>(nov * nov);
          gemm_batched(dev, trans_H, 'N', static_cast<int>(nov), static_cast<int>(nov), ng_q, qone,
                       d_B, ng_q, 0, d_A, ng_q, 0, qzero, d_D, static_cast<int>(nov), 0, 1);
          gemm_batched(dev, trans_H, 'N', static_cast<int>(nov), static_cast<int>(nov), ng_q, qone,
                       d_A, ng_q, 0, d_B, ng_q, 0, qzero, d_K, static_cast<int>(nov), 0, 1);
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
    // Minimax Laplace EX2 in O(N_k * N_tau * r_Z * N_o * N_mu * (N_v + N_mu)) = O(N_k^2 N_tau N^4)
    ArenaScope ex2_sc(ar);
    int r_Z = 0;
    T* d_LZ = nullptr;
    if (ng_q > 0) {
      if (nmu < ng_q) {
        // Low-nmu regime: eigendecompose Z(q) = zeta_w^H * zeta_w [nmu x nmu] -> rank r_Z <= nmu
        QScalar* d_Zq = ar.alloc<QScalar>(static_cast<i64>(nmu) * nmu);
        gemm_batched(dev, trans_H, 'N', nmu, nmu, ng_q, qone,
                     d_zeta_w, ng_q, 0, d_zeta_w, ng_q, 0, qzero, d_Zq, nmu, 0, 1);
        symmetrize_q_one<QScalar>(dev, d_Zq, nmu);
        double* d_ez = ar.alloc<double>(nmu);
        eigendecompose_one<QScalar>(dev, d_Zq, nmu, d_ez);
        std::vector<double> h_ez(nmu);
        dev.download(h_ez.data(), d_ez, static_cast<std::size_t>(nmu) * sizeof(double));
        const double zmax = std::max(0.0, h_ez[nmu - 1]);
        const double zcut = 1.0e-14 * zmax;
        int first_z = nmu;
        for (int c = 0; c < nmu; ++c) {
          if (h_ez[c] > zcut) {
            first_z = c;
            break;
          }
        }
        r_Z = nmu - first_z;
        if (r_Z > 0) {
          std::vector<double> h_sz(r_Z);
          for (int c = 0; c < r_Z; ++c) h_sz[c] = std::sqrt(h_ez[first_z + c]);
          double* d_sz = ar.alloc<double>(r_Z);
          dev.upload(d_sz, h_sz.data(), h_sz.size() * sizeof(double));
          d_LZ = ar.alloc<T>(static_cast<i64>(nmu) * r_Z);
          const QScalar* Vz = d_Zq + static_cast<i64>(first_z) * nmu;
          parallel_for(dev, static_cast<i64>(nmu) * r_Z, [=] __device__(i64 t) {
            d_LZ[t] = IsdfTraits<T>::from_q(q_scale(Vz[t], d_sz[t / nmu]));
          });
        }
      } else {
        // Standard regime (ng_q <= nmu): L_Z = zeta_w^H [nmu x r_Z], exact L_Z * L_Z^H == Z(q) with ZERO eigensolve!
        // When lr_tol > 0, prune negligible Gaussian-tail rows directly from row-norms ||zeta_w[g, :]||_2^2
        // (layout-independent across both real-Gamma Hartley and complex G-space bases). Because v_LR decays as
        // exp(-|q+G|^2 / (4 omega^2)), this prunes ~60-70% of G-modes in O(ng_q * nmu) while preserving EX2
        // accuracy to < 1e-6 Ha/atom (lr_tol <= 0 retains all ng_q modes identically).
        const auto& h_zw = pay.h_zeta_w_ibz[orb_pos];
        std::vector<int> keep_g;
        if (ctx.lr_tol > 0.0 && h_zw.size() == static_cast<std::size_t>(ng_q) * static_cast<std::size_t>(nmu)) {
          std::vector<double> row_n2(ng_q, 0.0);
          for (int mu = 0; mu < nmu; ++mu) {
            const std::size_t col_off = static_cast<std::size_t>(mu) * static_cast<std::size_t>(ng_q);
            for (int g = 0; g < ng_q; ++g) row_n2[g] += q_norm2(h_zw[col_off + g]);
          }
          double max_n2 = 0.0;
          for (int g = 0; g < ng_q; ++g) max_n2 = std::max(max_n2, row_n2[g]);
          const double n2_cut = std::min(1.0e-6, ctx.lr_tol * 10.0) * max_n2;
          keep_g.reserve(ng_q);
          for (int g = 0; g < ng_q; ++g) {
            if (row_n2[g] >= n2_cut) keep_g.push_back(g);
          }
        }
        if (!keep_g.empty() && static_cast<int>(keep_g.size()) < ng_q) {
          r_Z = static_cast<int>(keep_g.size());
          int* d_keep_g = ar.alloc<int>(r_Z);
          dev.upload(d_keep_g, keep_g.data(), keep_g.size() * sizeof(int));
          d_LZ = ar.alloc<T>(static_cast<i64>(nmu) * r_Z);
          parallel_for(dev, static_cast<i64>(nmu) * r_Z, [=] __device__(i64 t) {
            const i64 mu = t % nmu;
            const i64 c = t / nmu;
            const i64 g = d_keep_g[c];
            d_LZ[t] = IsdfTraits<T>::from_q(q_conj(d_zeta_w[g + mu * ng_q]));
          });
        } else {
          r_Z = ng_q;
          d_LZ = ar.alloc<T>(static_cast<i64>(nmu) * r_Z);
          parallel_for(dev, static_cast<i64>(nmu) * r_Z, [=] __device__(i64 t) {
            const i64 mu = t % nmu;
            const i64 g = t / nmu;
            d_LZ[t] = IsdfTraits<T>::from_q(q_conj(d_zeta_w[g + mu * ng_q]));
          });
        }
      }
    }

    double* d_ones_z = (r_Z > 0) ? ar.alloc<double>(r_Z) : nullptr;
    if (r_Z > 0) {
      parallel_for(dev, r_Z, [=] __device__(i64 i) { d_ones_z[i] = 1.0; });
    }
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

    const bool add_p0_ex2_head = ctx.do_hw;  // both q=0 (k1==k2) and q!=0 (k2==k1+q) need (1/3) D_body * K_head!
    for (int t = iw_rank; t < ctx.ntau; t += iw_ranks) {
      const double tau = ctx.taus[t];
      const double ex2_pref = 0.5 * ctx.g_s * orb.q_weight * ctx.w_taus[t];
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
        // 1) D_body * K_body (+ (1/3) D_body * K_head at p = 0)
        if (r_Z > 0) {
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   r_Z, d_LZ, nullptr, d_ones_z,
                                   /*is_laplace=*/true, tau, ex2_pref,
                                   add_p0_ex2_head, ex2_pref, d_acc + 0);
        }
        // 2) q = 0 insulators: (1/3) D_head * K_body (all k1, k2 via 3D k-FFT!) + 13-dir D_head * K_head (k1 == k2)
        if (do_hw_q) {
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   3, nullptr, d_eye3, d_w_third3,
                                   /*is_laplace=*/true, tau, ex2_pref,
                                   /*add_p0_khead=*/false, 0.0, d_acc + 0);
          for (int k = 0; k < nk; ++k) {
            add_ex2_head_head_laplace<T>(dev, tc_mode, ctx, rep, sp, k, tau, ex2_pref, d_acc + 0);
          }
        }
      }
    }
  }

  // =========================================================================
  // Piece 2: HO (-Delta M_x(q, i*omega_m) screening) across active frequencies
  // =========================================================================
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const i64 body_elems = static_cast<i64>(ng_q) * ng_q;
  const int nrows_q = (do_hw_q ? 3 : 0) + ng_q;
  const double tol_E = (ctx.lr_tol > 0.0) ? std::min(ctx.lr_tol, 1.0e-10) : 1.0e-15;

  for (int iw = iw_rank; iw < ctx.nomega; iw += iw_ranks) {
    ArenaScope wsc(ar);
    const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
    const double ho_pref = -ctx.g_s * orb.q_weight * ctx.w_omegas[iw];

    // Step 3a: Project Q_body(q, iw) = zeta_w * Pi(q, iw) * zeta_w^H in FP64 (O(N_mu^2 N_G + N_mu N_G^2))
    QScalar* d_Q_body = (ng_q > 0) ? ar.alloc<QScalar>(body_elems) : nullptr;
    std::vector<double> h_evals(ng_q, 0.0);
    if (ng_q > 0) {
      ArenaScope psc(ar);
      QScalar* d_Pi = ar.alloc<QScalar>(nmu2);
      dev.upload(d_Pi, pay.h_pi_ibz[orb_pos].data() + static_cast<std::size_t>(iw) * nmu2,
                 static_cast<std::size_t>(nmu2) * sizeof(QScalar));
      QScalar* d_tmp = ar.alloc<QScalar>(static_cast<i64>(ng_q) * nmu);
      gemm_batched(dev, 'N', 'N', ng_q, nmu, nmu, qone,
                   d_zeta_w, ng_q, 0, d_Pi, nmu, 0, qzero, d_tmp, ng_q, 0, 1);
      gemm_batched(dev, 'N', trans_H, ng_q, ng_q, nmu, qone,
                   d_tmp, ng_q, 0, d_zeta_w, ng_q, 0, qzero, d_Q_body, ng_q, 0, 1);
      symmetrize_q_one<QScalar>(dev, d_Q_body, ng_q);
      double* d_evals = ar.alloc<double>(ng_q);
      eigendecompose_one<QScalar>(dev, d_Q_body, ng_q, d_evals);
      dev.download(h_evals.data(), d_evals, static_cast<std::size_t>(ng_q) * sizeof(double));
    }

    int first = ng_q;
    for (int c = 0; c < ng_q; ++c) {
      const double dm = delta_mx(h_evals[c], ctx.mode);
      if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
        first = c;
        break;
      }
    }
    const int rb = ng_q - first;
    if (!need_offdiag) {
      stats.rank_sum += rb;
      stats.rank_cnt += 1;
    }

    // Build ISDF-projected body factor L_tilde_body = zeta_w^H * L_body [nmu x rb]
    // Allocate d_Lt_body and d_ones_b in wsc (OUTSIDE lb_sc) so they stay alive through all contractions!
    T* d_Lt_body = (rb > 0 && ng_q > 0) ? ar.alloc<T>(static_cast<i64>(nmu) * rb) : nullptr;
    double* d_ones_b = (rb > 0 && ng_q > 0) ? ar.alloc<double>(rb) : nullptr;
    if (rb > 0 && ng_q > 0) {
      ArenaScope lb_sc(ar);
      std::vector<double> h_sdm(rb);
      for (int c = 0; c < rb; ++c) h_sdm[c] = std::sqrt(delta_mx(h_evals[first + c], ctx.mode));
      double* d_sdm = ar.alloc<double>(rb);
      dev.upload(d_sdm, h_sdm.data(), h_sdm.size() * sizeof(double));
      QScalar* d_Lb_q = ar.alloc<QScalar>(static_cast<i64>(ng_q) * rb);
      const QScalar* U_src = d_Q_body + static_cast<i64>(first) * ng_q;
      parallel_for(dev, static_cast<i64>(ng_q) * rb, [=] __device__(i64 t) {
        d_Lb_q[t] = q_scale(U_src[t], d_sdm[t / ng_q]);
      });
      QScalar* d_Lt_q = ar.alloc<QScalar>(static_cast<i64>(nmu) * rb);
      gemm_batched(dev, trans_H, 'N', nmu, rb, ng_q, qone,
                   d_zeta_w, ng_q, 0, d_Lb_q, ng_q, 0, qzero, d_Lt_q, nmu, 0, 1);
      parallel_for(dev, static_cast<i64>(nmu) * rb, [=] __device__(i64 t) {
        d_Lt_body[t] = IsdfTraits<T>::from_q(d_Lt_q[t]);
      });
      parallel_for(dev, rb, [=] __device__(i64 i) { d_ones_b[i] = 1.0; });
    }

    if (!do_hw_q) {
      // Pure body q != 0 (or metal q = 0): 3D k-FFT DW_body * K_body (+ (1/3) DW_body * K_head if insulator p = 0)
      if (rb > 0) {
        for (int sp = 0; sp < ctx.nspin; ++sp) {
          if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   rb, d_Lt_body, nullptr, d_ones_b,
                                   /*is_laplace=*/false, w2, ho_pref,
                                   /*add_p0_khead=*/ctx.do_hw, ho_pref, d_acc + 1);
        }
      }
      continue;
    }

    // --- q = 0 insulator with exact 13-direction Lebedev head & wings ---
    QScalar* d_H = ar.alloc<QScalar>(9);
    QScalar* d_W = (ng_q > 0) ? ar.alloc<QScalar>(static_cast<i64>(ng_q) * 3) : nullptr;
    build_q0_head_wings<T>(dev, ctx, rep, d_zeta_w, ng_q, w2, d_H, d_W);

    std::array<QScalar, 9> h_H{};
    dev.download(h_H.data(), d_H, 9 * sizeof(QScalar));
    for (int r = 0; r < 3; ++r) {
      for (int c = r; c < 3; ++c) {
        const QScalar avg = q_scale(h_H[c * 3 + r] + q_conj(h_H[r * 3 + c]), 0.5);
        h_H[c * 3 + r] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : avg;
        h_H[r * 3 + c] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : q_conj(avg);
      }
    }

    std::vector<QScalar> h_W_hat(static_cast<std::size_t>(ng_q) * 3, q_zero<QScalar>());
    if (ng_q > 0) {
      ArenaScope wh_sc(ar);
      QScalar* d_W_hat = ar.alloc<QScalar>(static_cast<i64>(ng_q) * 3);
      gemm_batched(dev, trans_H, 'N', ng_q, 3, ng_q, qone,
                   d_Q_body, ng_q, 0, d_W, ng_q, 0, qzero, d_W_hat, ng_q, 0, 1);
      dev.download(h_W_hat.data(), d_W_hat, h_W_hat.size() * sizeof(QScalar));
    }

    std::array<int, 13> r_E{}, off_E{};
    std::vector<QScalar> h_F_head, h_F_body_hat;
    std::vector<double> h_s_E;
    build_ed_perturbation<QScalar>(ng_q, ctx.mode, tol_E, h_evals, h_H, h_W_hat,
                                   r_E, off_E, h_F_head, h_F_body_hat, h_s_E);

    const int R_E_tot = static_cast<int>(h_s_E.size());
    QScalar* d_F_body_q = (R_E_tot > 0 && ng_q > 0) ? ar.alloc<QScalar>(static_cast<i64>(ng_q) * R_E_tot) : nullptr;
    std::vector<T> h_Ft_body;
    if (R_E_tot > 0 && ng_q > 0) {
      ArenaScope fb_sc(ar);
      QScalar* d_F_hat = ar.alloc<QScalar>(static_cast<i64>(ng_q) * R_E_tot);
      dev.upload(d_F_hat, h_F_body_hat.data(), h_F_body_hat.size() * sizeof(QScalar));
      gemm_batched(dev, 'N', 'N', ng_q, R_E_tot, ng_q, qone,
                   d_Q_body, ng_q, 0, d_F_hat, ng_q, 0, qzero, d_F_body_q, ng_q, 0, 1);
      // Project F_body to ISDF space: Ft_body = zeta_w^H * F_body [nmu x R_E_tot]
      QScalar* d_Ft_q = ar.alloc<QScalar>(static_cast<i64>(nmu) * R_E_tot);
      gemm_batched(dev, trans_H, 'N', nmu, R_E_tot, ng_q, qone,
                   d_zeta_w, ng_q, 0, d_F_body_q, ng_q, 0, qzero, d_Ft_q, nmu, 0, 1);
      T* d_Ft_t = ar.alloc<T>(static_cast<i64>(nmu) * R_E_tot);
      parallel_for(dev, static_cast<i64>(nmu) * R_E_tot, [=] __device__(i64 t) {
        d_Ft_t[t] = IsdfTraits<T>::from_q(d_Ft_q[t]);
      });
      h_Ft_body.resize(static_cast<std::size_t>(nmu) * R_E_tot);
      dev.download(h_Ft_body.data(), d_Ft_t, h_Ft_body.size() * sizeof(T));
    }

    if (!need_offdiag) {
      // nk == 1 coupled (q = 0, p = 0):
      //   1) DW_body * (K_body + (1/3) K_head_iso)
      //   2) sum_d w_d dDW_{E,d} * (K_body + K_{head,d})
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
        if (rb > 0) {
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   rb, d_Lt_body, nullptr, d_ones_b,
                                   /*is_laplace=*/false, w2, ho_pref,
                                   /*add_p0_khead=*/true, ho_pref, d_acc + 1);
        }
        if (R_E_tot > 0) {
          add_ho_ed_coupled_k<T>(dev, ctx, rep, sp, 0, w2, ho_pref, r_E, off_E,
                                 h_F_head, h_Ft_body, h_s_E, /*include_kbody=*/true, d_acc + 1);
        }
      }
    } else {
      // nk > 1, q = 0 insulator:
      //   Build folded Delta M_bar = diag(0, Delta M_body) + sum_d w_d P_d^T E_d P_d = L_main L_main^H.
      //   - 3D k-FFT of L_main gives DW_main * K_body for ALL (k1, k2) (which at k1 == k2 ALREADY equals
      //     (DW_body + sum_d w_d dDW_{E,d}) * K_body!).
      //   - Then add ONLY the N_k diagonal K_head terms at k1 == k2:
      //       (a) DW_body * (1/3) K_head_iso,
      //       (b) sum_d w_d dDW_{E,d} * K_{head,d}!
      ArenaScope m_sc(ar);
      const i64 mat_elems = static_cast<i64>(nrows_q) * nrows_q;
      QScalar* d_dM_bar = ar.alloc_zero<QScalar>(mat_elems);
      if (ng_q > 0) {
        int first_ex = ng_q;
        for (int c = 0; c < ng_q; ++c) {
          if (delta_mx(h_evals[c], ctx.mode) > 1.0e-15) {
            first_ex = c;
            break;
          }
        }
        const int r_ex = ng_q - first_ex;
        if (r_ex > 0) {
          ArenaScope mb_sc(ar);
          std::vector<double> h_sdm(r_ex);
          for (int c = 0; c < r_ex; ++c) h_sdm[c] = std::sqrt(delta_mx(h_evals[first_ex + c], ctx.mode));
          double* d_sdm = ar.alloc<double>(r_ex);
          dev.upload(d_sdm, h_sdm.data(), h_sdm.size() * sizeof(double));
          QScalar* d_Ltmp = ar.alloc<QScalar>(static_cast<i64>(ng_q) * r_ex);
          const QScalar* U_src = d_Q_body + static_cast<i64>(first_ex) * ng_q;
          parallel_for(dev, static_cast<i64>(ng_q) * r_ex, [=] __device__(i64 t) {
            d_Ltmp[t] = q_scale(U_src[t], d_sdm[t / ng_q]);
          });
          QScalar* d_Mb = ar.alloc<QScalar>(body_elems);
          gemm_batched(dev, 'N', trans_H, ng_q, ng_q, r_ex, qone,
                       d_Ltmp, ng_q, 0, d_Ltmp, ng_q, 0, qzero, d_Mb, ng_q, 0, 1);
          parallel_for(dev, body_elems, [=] __device__(i64 t) {
            const i64 r = t % ng_q;
            const i64 c = t / ng_q;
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
                                    : d_F_body_q[col * ng_q + (r - 3)];
          d_PF[t] = v;
          d_PF_w[t] = q_scale(v, d_col_qv[4 * col + 3]);
        });
        gemm_batched(dev, 'N', trans_H, nrows_q, nrows_q, R_E_tot, qone,
                     d_PF_w, nrows_q, 0, d_PF, nrows_q, 0, qone, d_dM_bar, nrows_q, 0, 1);
      }

      symmetrize_q_one<QScalar>(dev, d_dM_bar, nrows_q);
      double* d_evals_b = ar.alloc<double>(nrows_q);
      eigendecompose_one<QScalar>(dev, d_dM_bar, nrows_q, d_evals_b);
      std::vector<double> h_evals_b(nrows_q);
      dev.download(h_evals_b.data(), d_evals_b, static_cast<std::size_t>(nrows_q) * sizeof(double));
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
        if (ng_q > 0) {
          QScalar* d_Lm_body = ar.alloc<QScalar>(static_cast<i64>(ng_q) * rm);
          parallel_for(dev, static_cast<i64>(ng_q) * rm, [=] __device__(i64 t) {
            const i64 g = t % ng_q;
            const i64 col = t / ng_q;
            d_Lm_body[t] = q_scale(U_src[col * nrows_q + (g + 3)], d_sdm[col]);
          });
          QScalar* d_Lt_q = ar.alloc<QScalar>(static_cast<i64>(nmu) * rm);
          gemm_batched(dev, trans_H, 'N', nmu, rm, ng_q, qone,
                       d_zeta_w, ng_q, 0, d_Lm_body, ng_q, 0, qzero, d_Lt_q, nmu, 0, 1);
          d_Lt_main = ar.alloc<T>(static_cast<i64>(nmu) * rm);
          parallel_for(dev, static_cast<i64>(nmu) * rm, [=] __device__(i64 t) {
            d_Lt_main[t] = IsdfTraits<T>::from_q(d_Lt_q[t]);
          });
        }
        double* d_ones_m = ar.alloc<double>(rm);
        parallel_for(dev, rm, [=] __device__(i64 i) { d_ones_m[i] = 1.0; });

        for (int sp = 0; sp < ctx.nspin; ++sp) {
          if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
          // 1) All (k1, k2): DW_main * K_body via 3D k-FFT!
          contract_modes_engine<T>(dev, ctx, rep, sp, kplus, kminus, d_q_phase,
                                   rm, d_Lt_main, d_Lm_head, d_ones_m,
                                   /*is_laplace=*/false, w2, ho_pref,
                                   /*add_p0_khead=*/false, 0.0, d_acc + 1);
        }
      }

      // 2) Diagonal k1 == k2 head terms: DW_body * (1/3) K_head_iso + sum_d w_d dDW_{E,d} * K_{head,d}
      for (int sp = 0; sp < ctx.nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        if (nov == 0) continue;
        if (rb > 0 && d_Lt_body != nullptr) {
          ArenaScope bk_sc(ar);
          const i64 m_no = static_cast<i64>(nmu) * no;
          const i64 m_nv = static_cast<i64>(nmu) * nv;
          const int b_r = std::min(rb, 32);
          T* d_LP = ar.alloc<T>(static_cast<i64>(b_r) * std::max(m_no, m_nv));
          T* d_W1 = ar.alloc<T>(static_cast<i64>(b_r) * nov);
          T* d_W2 = ar.alloc<T>(static_cast<i64>(b_r) * nov);
          T* d_ha = ar.alloc<T>(nov);
          T* d_hb_conj = ar.alloc<T>(nov);
          for (int k = 0; k < nk; ++k) {
            const double* eok = rep.sp[sp].eo + static_cast<i64>(k) * no;
            const double* fok = rep.sp[sp].fo + static_cast<i64>(k) * no;
            const double* evk = rep.sp[sp].ev + static_cast<i64>(k) * nv;
            const double* fvk = rep.sp[sp].fv + static_cast<i64>(k) * nv;
            const T* pok = rep.psi_o_t[sp] + static_cast<i64>(k) * m_no;
            const T* pvk = rep.psi_v_t[sp] + static_cast<i64>(k) * m_nv;
            const QScalar* hpk = rep.sp[sp].head_plus + static_cast<i64>(k) * nov * 3;
            const QScalar* hmk = rep.sp[sp].head_minus + static_cast<i64>(k) * nov * 3;
            for (int r0 = 0; r0 < rb; r0 += b_r) {
              const int br = std::min(b_r, rb - r0);
              build_ab_tilde_tile<T>(dev, tc_mode, nmu, no, nv, br,
                                     d_Lt_body + static_cast<i64>(r0) * nmu, nullptr,
                                     pok, pvk, pok, pvk, nullptr, nullptr, d_W1, d_W2, d_LP);
              parallel_for(dev, static_cast<i64>(br) * nov, [=] __device__(i64 t) {
                const i64 rem = t % nov;
                const int i = static_cast<int>(rem % no);
                const int a = static_cast<int>(rem / no);
                const double df1 = fok[i] - fvk[a];
                const double d1 = evk[a] - eok[i];
                const double al1 = (df1 > 1.0e-12 && d1 > 1.0e-10) ? (df1 * (2.0 * d1) / (d1 * d1 + w2)) : 0.0;
                d_W1[t] = IsdfTraits<T>::scale_real(d_W1[t], al1);
                const int b = static_cast<int>(rem % nv);
                const int j = static_cast<int>(rem / nv);
                const double df2 = fok[j] - fvk[b];
                const double d2 = evk[b] - eok[j];
                const double al2 = (df2 > 1.0e-12 && d2 > 1.0e-10) ? (df2 * (2.0 * d2) / (d2 * d2 + w2)) : 0.0;
                d_W2[t] = IsdfTraits<T>::scale_real(d_W2[t], al2);
              });
              for (int c = 0; c < 3; ++c) {
                parallel_for(dev, nov, [=] __device__(i64 idx) {
                  const int i = static_cast<int>(idx % no);
                  const int a = static_cast<int>(idx / no);
                  const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3 + c;
                  d_ha[idx] = IsdfTraits<T>::from_q(hpk[ia3]);
                  d_hb_conj[idx] = IsdfTraits<T>::from_q(q_conj(hmk[ia3]));
                });
                contract_modes_times_khead<T>(dev, tc_mode, br, no, nv, d_W1, d_W2, d_ha, d_hb_conj,
                                              d_ones_b + r0, ho_pref * (1.0 / 3.0), d_acc + 1);
              }
            }
          }
        }
        if (R_E_tot > 0) {
          for (int k = 0; k < nk; ++k) {
            add_ho_ed_coupled_k<T>(dev, ctx, rep, sp, k, w2, ho_pref, r_E, off_E,
                                   h_F_head, h_Ft_body, h_s_E, /*include_kbody=*/false, d_acc + 1);
          }
        }
      }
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

template <class T>
PeriodicXringResult run_isdf_xring_typed(System& s, const IsdfContext& ctx, const c64* psi_in,
                                         const PeriodicXringOptions& opt) {
  using QScalar = typename IsdfTraits<T>::QScalar;
  constexpr bool is_real = IsdfTraits<T>::is_real;
  constexpr char trans_H = IsdfTraits<T>::trans_H;
  const QScalar qone = q_one<QScalar>();
  const QScalar qzero = q_zero<QScalar>();

  Device& root = *s.dev;
  Arena& ar = root.arena();
  ArenaScope top_scope(ar);

  const PwBasis& full = *s.basis;
  const int nspin = ctx.nspin;
  const int nk = ctx.nk;
  const int nb = ctx.nb;
  const int nq_ibz = static_cast<int>(ctx.q_orbits.size());

  // Select matching WaveFft & psi pointer:
  //   - use_real_gamma == true:  wf = exchange_waves(s) (gamma_half), psi = psi_in (half-sphere)
  //   - !s.gamma_real:           wf = exchange_waves(s) (full-sphere), psi = psi_in (full-sphere)
  //   - s.gamma_real && !use_real_gamma (rare complex-head Gamma): expand psi_in and use *s.wfft!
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

  // ===========================================================================
  // STEP 1: Real-space Bloch orbitals u_{nk}(r) * e^{i k.r} & ISDF Points r_mu
  // ===========================================================================
  IsdfSharedPayload<T> pay{};
  {
    ArenaScope step12_scope(ar);

    // Check if all active real-space orbitals fit comfortably in <= 30% of arena (1-pass IFFT!)
    i64 total_orb_cols = 0;
    for (int sp = 0; sp < nspin; ++sp) total_orb_cols += static_cast<i64>(nk) * ctx.sb[sp].n_act;
    const std::size_t avail1 = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
    const std::size_t orb_cache_bytes = static_cast<std::size_t>(total_orb_cols) * static_cast<std::size_t>(nfft) * sizeof(QScalar);
    const bool cache_orbs = (orb_cache_bytes <= (avail1 * 30) / 100);

    std::array<QScalar*, 2> d_orb_cache{nullptr, nullptr};
    double* d_weight = ar.alloc_zero<double>(nfft);

    if (cache_orbs) {
      for (int sp = 0; sp < nspin; ++sp) {
        const int nact = ctx.sb[sp].n_act;
        if (nact == 0) continue;
        d_orb_cache[sp] = ar.alloc<QScalar>(static_cast<i64>(nk) * nact * nfft);
        for (int k = 0; k < nk; ++k) {
          QScalar* dst = d_orb_cache[sp] + static_cast<i64>(k) * nact * nfft;
          fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].act_lo, nact, dst);
          parallel_for(root, nfft, [=] __device__(i64 r) {
            double s_rho = 0.0;
            for (int b = 0; b < nact; ++b) s_rho += q_norm2(dst[r + static_cast<i64>(b) * nfft]);
            d_weight[r] += s_rho;
          });
        }
      }
    } else {
      ArenaScope w_sc(ar);
      const int chunk_b = std::max(1, wf.batch());
      QScalar* d_tmp = ar.alloc<QScalar>(static_cast<i64>(chunk_b) * nfft);
      for (int sp = 0; sp < nspin; ++sp) {
        const int nact = ctx.sb[sp].n_act;
        if (nact == 0) continue;
        for (int k = 0; k < nk; ++k) {
          for (int b0 = 0; b0 < nact; b0 += chunk_b) {
            const int cb = std::min(chunk_b, nact - b0);
            fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].act_lo + b0, cb, d_tmp);
            parallel_for(root, nfft, [=] __device__(i64 r) {
              double s_rho = 0.0;
              for (int b = 0; b < cb; ++b) s_rho += q_norm2(d_tmp[r + static_cast<i64>(b) * nfft]);
              d_weight[r] += s_rho;
            });
          }
        }
      }
    }

    // Select N_mu interpolating points via deterministic GPU weighted K-means (Dong-Hu-Lin 2018)
    // or blocked pivoted Cholesky (LOUPDFT_ISDF_CHOL=1 or tiny exact nk==1 case such as 1-e H-atom).
    int nmu_target = choose_nmu(nfft, ctx.ng_lr_max, max_no);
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
      // For complex Gamma exact Cholesky, augment with conjugates so P^o o P^v spans both u^* v and u v^*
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
            const QScalar* base = d_orb_cache[sp] + static_cast<i64>(k) * nact * nfft;
            root.copy(d_uo + o_col * nfft, base + static_cast<i64>(o_off) * nfft,
                      static_cast<std::size_t>(no) * static_cast<std::size_t>(nfft) * sizeof(QScalar));
            root.copy(d_uv + v_col * nfft, base + static_cast<i64>(v_off) * nfft,
                      static_cast<std::size_t>(nv) * static_cast<std::size_t>(nfft) * sizeof(QScalar));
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

    // Gather compact O(N_k N_b N_mu) orbital matrices Psi_act[sp][nk][nmu x n_act], Psi_o, Psi_v
    std::array<QScalar*, 2> d_psi_act{nullptr, nullptr};
    std::array<QScalar*, 2> d_psi_o{nullptr, nullptr};
    std::array<QScalar*, 2> d_psi_v{nullptr, nullptr};
    for (int sp = 0; sp < nspin; ++sp) {
      const int nact = ctx.sb[sp].n_act;
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      if (no == 0 || nv == 0) continue;
      d_psi_act[sp] = ar.alloc<QScalar>(static_cast<i64>(nk) * nmu * nact);
      d_psi_o[sp] = ar.alloc<QScalar>(static_cast<i64>(nk) * nmu * no);
      d_psi_v[sp] = ar.alloc<QScalar>(static_cast<i64>(nk) * nmu * nv);
      if (cache_orbs) {
        const QScalar* src = d_orb_cache[sp];
        QScalar* dst = d_psi_act[sp];
        const i64 tot = static_cast<i64>(nk) * nact * nmu;
        parallel_for(root, tot, [=] __device__(i64 t) {
          const i64 mu = t % nmu;
          const i64 kb = t / nmu;
          const i64 k = kb / nact;
          const i64 b = kb - k * nact;
          dst[(k * nact + b) * nmu + mu] = src[(k * nact + b) * nfft + d_pts[mu]];
        });
      } else {
        ArenaScope g_sc(ar);
        const int chunk_b = std::max(1, wf.batch());
        QScalar* d_tmp = ar.alloc<QScalar>(static_cast<i64>(chunk_b) * nfft);
        QScalar* dst = d_psi_act[sp];
        for (int k = 0; k < nk; ++k) {
          for (int b0 = 0; b0 < nact; b0 += chunk_b) {
            const int cb = std::min(chunk_b, nact - b0);
            fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].act_lo + b0, cb, d_tmp);
            parallel_for(root, static_cast<i64>(cb) * nmu, [=] __device__(i64 t) {
              const i64 mu = t % nmu;
              const i64 bl = t / nmu;
              dst[(static_cast<i64>(k) * nact + (b0 + bl)) * nmu + mu] = d_tmp[bl * nfft + d_pts[mu]];
            });
          }
        }
      }
      // Slice compact Psi_o and Psi_v from Psi_act and save host copy for replica upload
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
      pay.h_psi_o[sp].resize(static_cast<std::size_t>(nk) * nmu * no);
      pay.h_psi_v[sp].resize(static_cast<std::size_t>(nk) * nmu * nv);
      root.download(pay.h_psi_o[sp].data(), d_psi_o[sp], pay.h_psi_o[sp].size() * sizeof(QScalar));
      root.download(pay.h_psi_v[sp].data(), d_psi_v[sp], pay.h_psi_v[sp].size() * sizeof(QScalar));
    }

    // =========================================================================
    // STEP 2: Interpolating Vectors zeta_w(q) & Coulomb Cores Z(q) + Z_R
    //         (Hu, Lin & Yang 2017 separable normal equations, ZERO N_o N_v pairs!)
    // =========================================================================
    double tikhonov = 1.0e-10;
    if (const char* env = std::getenv("LOUPDFT_ISDF_TIKHONOV")) {
      const double v = std::atof(env);
      if (std::isfinite(v) && v >= 0.0) tikhonov = v;
    } else if (used_exact_chol) {
      tikhonov = 0.0;  // exact full-rank pivoted Cholesky -> exact pseudoinverse (< 1e-14 on H-atom!)
    } else {
      const double g_scale = std::max(1.0, static_cast<double>(nk) * static_cast<double>(std::max(1, max_no)) *
                                               static_cast<double>(std::max(1, max_nv)));
      tikhonov = (opt.fp64_body ? 1.0e-12 : 1.0e-10) * g_scale;
    }

    // Map q_idx -> orb_pos (or -1 if not an IBZ orbit representative)
    std::vector<int> q_to_ibz(nk, -1);
    for (int oi = 0; oi < nq_ibz; ++oi) q_to_ibz[ctx.q_orbits[oi].q_idx] = oi;
    pay.h_zeta_w_ibz.resize(nq_ibz);

    const i64 nmu2 = static_cast<i64>(nmu) * nmu;

    if (nk == 1) {
      const CanonSphere& sp0 = ctx.spheres[0];
      const int ng_0 = sp0.ng();
      pay.h_Z0.assign(static_cast<std::size_t>(nmu2), qzero);
      if (ng_0 > 0) {
        ArenaScope g1_sc(ar);
        // 1) Build Gram matrix G [nmu x nmu] = sum_sp conj(Psi_o Psi_o^H) o (Psi_v Psi_v^H)
        QScalar* d_G = ar.alloc_zero<QScalar>(nmu2);
        QScalar* d_Go = ar.alloc<QScalar>(nmu2);
        QScalar* d_Gv = ar.alloc<QScalar>(nmu2);
        for (int sp = 0; sp < nspin; ++sp) {
          const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
          if (no == 0 || nv == 0) continue;
          if constexpr (is_real) {
            gemm_f64(root, 'N', 'T', nmu, nmu, no, 1.0, d_psi_o[sp], nmu, d_psi_o[sp], nmu, 0.0, d_Go, nmu);
            gemm_f64(root, 'N', 'T', nmu, nmu, nv, 1.0, d_psi_v[sp], nmu, d_psi_v[sp], nmu, 0.0, d_Gv, nmu);
            parallel_for(root, nmu2, [=] __device__(i64 t) { d_G[t] += d_Go[t] * d_Gv[t]; });
          } else {
            gemm_batched(root, 'N', 'C', nmu, nmu, no, c64{1.0, 0.0}, d_psi_o[sp], nmu, 0, d_psi_o[sp], nmu, 0,
                         c64{0.0, 0.0}, d_Go, nmu, 0, 1);
            gemm_batched(root, 'N', 'C', nmu, nmu, nv, c64{1.0, 0.0}, d_psi_v[sp], nmu, 0, d_psi_v[sp], nmu, 0,
                         c64{0.0, 0.0}, d_Gv, nmu, 0, 1);
            parallel_for(root, nmu2, [=] __device__(i64 t) { d_G[t] += conj_mul(d_Go[t], d_Gv[t]); });
          }
        }
        if constexpr (!is_real) {
          // Particle-hole symmetrization at q = 0: G_sym = G_1 + conj(G_1)
          parallel_for(root, nmu2, [=] __device__(i64 t) { d_G[t] = c64{2.0 * d_G[t].re, 0.0}; });
        }

        // 2) Build M_g [ng_0 x nmu] via mu-tiled real-space GEMMs + 3D spatial FFT (ZERO N_o N_v pair products!)
        QScalar* d_M_g = ar.alloc<QScalar>(static_cast<i64>(ng_0) * nmu);
        std::vector<double> h_v_lr(ng_0, 0.0);
        std::vector<double> h_gain_row(ng_0, 0.0);
        std::vector<i32> h_bins;
        int ng_half = 0;

        if constexpr (is_real) {
          // Half-sphere Hartley basis matching periodic_xring_gspace.cu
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
          // Precompute half-spectrum bin & conjugate sign for forward_real output [nx][ny][nz/2 + 1]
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
          h_bins.resize(ng_0);
          for (int g = 0; g < ng_0; ++g) {
            const int ix = ((sp0.miller[3 * g + 0] % nx) + nx) % nx;
            const int iy = ((sp0.miller[3 * g + 1] % ny) + ny) % ny;
            const int iz = ((sp0.miller[3 * g + 2] % nz) + nz) % nz;
            h_bins[g] = (ix * ny + iy) * nz + iz;
            h_gain_row[g] = sp0.gain[g];
            h_v_lr[g] = sp0.gain[g] * sp0.gain[g];
          }
        }

        i32* d_bins = ar.alloc<i32>(static_cast<i64>(h_bins.size()));
        root.upload(d_bins, h_bins.data(), h_bins.size() * sizeof(i32));

        {
          ArenaScope m_sc(ar);
          const std::size_t m_avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
          const std::size_t m_cap = std::min<std::size_t>(96ULL << 20, std::max<std::size_t>(16ULL << 20, m_avail / 3));
          const int b_mu = std::min(nmu, std::max(1, static_cast<int>(m_cap / std::max<std::size_t>(1, 3ULL * static_cast<std::size_t>(nfft) * sizeof(QScalar)))));
          QScalar* d_Po = ar.alloc<QScalar>(static_cast<i64>(nfft) * b_mu);
          QScalar* d_Pv = ar.alloc<QScalar>(static_cast<i64>(nfft) * b_mu);
          QScalar* d_Mr = ar.alloc<QScalar>(static_cast<i64>(nfft) * b_mu);
          const int chunk_b = std::max(1, wf.batch());
          QScalar* d_orb_tmp = cache_orbs ? nullptr : ar.alloc<QScalar>(static_cast<i64>(chunk_b) * nfft);

          const double inv_nfft = 1.0 / static_cast<double>(nfft);
          const i64 half_sz = wf.fft().half_size();
          c64* fft_box = wf.buffer();

          for (int mu0 = 0; mu0 < nmu; mu0 += b_mu) {
            const int bm = std::min(b_mu, nmu - mu0);
            root.zero(d_Mr, static_cast<std::size_t>(nfft) * bm * sizeof(QScalar));
            for (int sp = 0; sp < nspin; ++sp) {
              const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
              if (no == 0 || nv == 0) continue;
              const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
              const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;
              if (cache_orbs) {
                const QScalar* uo = d_orb_cache[sp] + static_cast<i64>(o_off) * nfft;
                const QScalar* uv = d_orb_cache[sp] + static_cast<i64>(v_off) * nfft;
                if constexpr (is_real) {
                  gemm_f64(root, 'N', 'T', static_cast<int>(nfft), bm, no, 1.0,
                           uo, static_cast<int>(nfft), d_psi_o[sp] + mu0, nmu, 0.0, d_Po, static_cast<int>(nfft));
                  gemm_f64(root, 'N', 'T', static_cast<int>(nfft), bm, nv, 1.0,
                           uv, static_cast<int>(nfft), d_psi_v[sp] + mu0, nmu, 0.0, d_Pv, static_cast<int>(nfft));
                } else {
                  gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, no, c64{1.0, 0.0},
                               uo, static_cast<int>(nfft), 0, d_psi_o[sp] + mu0, nmu, 0,
                               c64{0.0, 0.0}, d_Po, static_cast<int>(nfft), 0, 1);
                  gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, nv, c64{1.0, 0.0},
                               uv, static_cast<int>(nfft), 0, d_psi_v[sp] + mu0, nmu, 0,
                               c64{0.0, 0.0}, d_Pv, static_cast<int>(nfft), 0, 1);
                }
              } else {
                root.zero(d_Po, static_cast<std::size_t>(nfft) * bm * sizeof(QScalar));
                root.zero(d_Pv, static_cast<std::size_t>(nfft) * bm * sizeof(QScalar));
                for (int i0 = 0; i0 < no; i0 += chunk_b) {
                  const int ci = std::min(chunk_b, no - i0);
                  fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, 0, ctx.sb[sp].o_lo + i0, ci, d_orb_tmp);
                  if constexpr (is_real) {
                    gemm_f64(root, 'N', 'T', static_cast<int>(nfft), bm, ci, 1.0,
                             d_orb_tmp, static_cast<int>(nfft), d_psi_o[sp] + static_cast<i64>(i0) * nmu + mu0, nmu,
                             1.0, d_Po, static_cast<int>(nfft));
                  } else {
                    gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, ci, c64{1.0, 0.0},
                                 d_orb_tmp, static_cast<int>(nfft), 0, d_psi_o[sp] + static_cast<i64>(i0) * nmu + mu0,
                                 nmu, 0, c64{1.0, 0.0}, d_Po, static_cast<int>(nfft), 0, 1);
                  }
                }
                for (int a0 = 0; a0 < nv; a0 += chunk_b) {
                  const int ca = std::min(chunk_b, nv - a0);
                  fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, 0, ctx.sb[sp].v_lo + a0, ca, d_orb_tmp);
                  if constexpr (is_real) {
                    gemm_f64(root, 'N', 'T', static_cast<int>(nfft), bm, ca, 1.0,
                             d_orb_tmp, static_cast<int>(nfft), d_psi_v[sp] + static_cast<i64>(a0) * nmu + mu0, nmu,
                             1.0, d_Pv, static_cast<int>(nfft));
                  } else {
                    gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, ca, c64{1.0, 0.0},
                                 d_orb_tmp, static_cast<int>(nfft), 0, d_psi_v[sp] + static_cast<i64>(a0) * nmu + mu0,
                                 nmu, 0, c64{1.0, 0.0}, d_Pv, static_cast<int>(nfft), 0, 1);
                  }
                }
              }
              parallel_for(root, static_cast<i64>(bm) * nfft, [=] __device__(i64 t) {
                d_Mr[t] += q_conj_mul(d_Po[t], d_Pv[t]);
              });
            }

            // Spatial 3D FFT of bm columns of d_Mr -> gather LR G-sphere rows into d_M_g
            for (int j0 = 0; j0 < bm; j0 += wf.batch()) {
              const int cf = std::min(bm - j0, wf.batch());
              if constexpr (is_real) {
                wf.fft().forward_real(d_Mr + static_cast<i64>(j0) * nfft, fft_box, cf);
                const double sc_h = kSqrt2 * inv_nfft;
                parallel_for(root, static_cast<i64>(cf) * ng_half, [=] __device__(i64 t) {
                  const i64 c = t / ng_half;
                  const i64 h = t - c * ng_half;
                  const i32 bin = d_bins[2 * h + 0];
                  const i32 sgn = d_bins[2 * h + 1];
                  const c64 v = fft_box[c * half_sz + bin];
                  const i64 col = mu0 + j0 + c;
                  d_M_g[col * ng_0 + 2 * h + 0] = sc_h * v.re;
                  d_M_g[col * ng_0 + 2 * h + 1] = sc_h * (sgn > 0 ? v.im : -v.im);
                });
              } else {
                root.copy(fft_box, d_Mr + static_cast<i64>(j0) * nfft,
                          static_cast<std::size_t>(cf) * static_cast<std::size_t>(nfft) * sizeof(c64));
                wf.fft().forward(fft_box, cf);
                parallel_for(root, static_cast<i64>(cf) * ng_0, [=] __device__(i64 t) {
                  const i64 c = t / ng_0;
                  const i64 g = t - c * ng_0;
                  const i64 col = mu0 + j0 + c;
                  d_M_g[col * ng_0 + g] = fft_box[c * nfft + d_bins[g]] * inv_nfft;
                });
              }
            }
          }
        }

        if constexpr (!is_real) {
          // Particle-hole symmetrization in G-space at q = 0: M_sym[g, mu] = M_1[g, mu] + conj(M_1[inv_g[g], mu])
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

        // Solve ISDF normal equations via Layer 2A solver!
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
        // Apply sqrt(v_lr) = gain_row to form weighted zeta_w [ng_0 x nmu]
        parallel_for(root, static_cast<i64>(ng_0) * nmu, [=] __device__(i64 t) {
          d_zeta[t] = q_scale(d_zeta[t], d_gain_row[t % ng_0]);
        });
        pay.h_zeta_w_ibz[0].resize(static_cast<std::size_t>(ng_0) * nmu);
        root.download(pay.h_zeta_w_ibz[0].data(), d_zeta, pay.h_zeta_w_ibz[0].size() * sizeof(QScalar));
        root.download(pay.h_Z0.data(), d_Z0, pay.h_Z0.size() * sizeof(QScalar));
      }
    } else {
      // --- nk > 1: Periodic Bloch-ISDF across all q via 3D k-FFT ---
      if constexpr (!is_real) {
        ArenaScope g_sc(ar);
        // 1) Build Gram matrix G_1(q) [nmu x nmu] for ALL q at once via 3D k-FFT!
        c64* d_G_R = ar.alloc_zero<c64>(nmu2 * nk);
        {
          ArenaScope gg_sc(ar);
          c64* d_Go_k = ar.alloc<c64>(nmu2 * nk);
          c64* d_Gv_k = ar.alloc<c64>(nmu2 * nk);
          c64* d_mat = ar.alloc<c64>(nmu2);
          for (int sp = 0; sp < nspin; ++sp) {
            const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
            if (no == 0 || nv == 0) continue;
            for (int k_code = 0; k_code < nk; ++k_code) {
              const int k = ctx.slot[k_code];
              const c64* pok = d_psi_o[sp] + static_cast<i64>(k) * nmu * no;
              const c64* pvk = d_psi_v[sp] + static_cast<i64>(k) * nmu * nv;
              gemm_batched(root, 'N', 'C', nmu, nmu, no, c64{1.0, 0.0}, pok, nmu, 0, pok, nmu, 0,
                           c64{0.0, 0.0}, d_mat, nmu, 0, 1);
              parallel_for(root, nmu2, [=] __device__(i64 t) { d_Go_k[t * nk + k_code] = conj(d_mat[t]); });
              gemm_batched(root, 'N', 'C', nmu, nmu, nv, c64{1.0, 0.0}, pvk, nmu, 0, pvk, nmu, 0,
                           c64{0.0, 0.0}, d_mat, nmu, 0, 1);
              parallel_for(root, nmu2, [=] __device__(i64 t) { d_Gv_k[t * nk + k_code] = d_mat[t]; });
            }
            isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_Go_k);
            isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/false, d_Gv_k);
            parallel_for(root, nmu2 * nk, [=] __device__(i64 t) { d_G_R[t] += d_Go_k[t] * d_Gv_k[t]; });
          }
        }
        isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_G_R);
        const double inv_nk = 1.0 / static_cast<double>(nk);
        parallel_for(root, nmu2 * nk, [=] __device__(i64 t) { d_G_R[t] = d_G_R[t] * inv_nk; });

        // 2) Build M_g_1[q] [ng_q x nmu] for ALL q via mu-chunked 3D k-FFT + spatial FFT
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
        std::vector<i32> h_all_bins(static_cast<std::size_t>(std::max<i64>(1, total_sp_g)), 0);
        for (int qi = 0; qi < nk; ++qi) {
          const auto& spq = ctx.spheres[qi];
          for (int g = 0; g < spq.ng(); ++g) {
            const int ix = ((spq.miller[3 * g + 0] % nx) + nx) % nx;
            const int iy = ((spq.miller[3 * g + 1] % ny) + ny) % ny;
            const int iz = ((spq.miller[3 * g + 2] % nz) + nz) % nz;
            h_all_bins[static_cast<std::size_t>(q_bin_off[qi] + g)] = (ix * ny + iy) * nz + iz;
          }
        }
        i32* d_all_bins = (total_sp_g > 0) ? ar.alloc<i32>(total_sp_g) : nullptr;
        if (total_sp_g > 0) root.upload(d_all_bins, h_all_bins.data(), static_cast<std::size_t>(total_sp_g) * sizeof(i32));

        if (total_mg_elems > 0) {
          ArenaScope mk_sc(ar);
          const std::size_t mk_avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
          const std::size_t mk_cap = std::min<std::size_t>(192ULL << 20, std::max<std::size_t>(32ULL << 20, mk_avail / 3));
          const std::size_t one_mu_kfft = 3ULL * static_cast<std::size_t>(nfft) * static_cast<std::size_t>(nk) * sizeof(c64);
          const bool use_kfft_m = (one_mu_kfft <= mk_avail / 2);

          const double inv_nfft = 1.0 / static_cast<double>(nfft);
          c64* fft_box = wf.buffer();
          const int chunk_b = std::max(1, wf.batch());
          c64* d_orb_tmp = cache_orbs ? nullptr : ar.alloc<c64>(static_cast<i64>(chunk_b) * nfft);

          if (use_kfft_m) {
            const int b_mu = std::min(nmu, std::max(1, static_cast<int>(mk_cap / std::max<std::size_t>(1, one_mu_kfft))));
            c64* d_Po_k = ar.alloc<c64>(static_cast<i64>(b_mu) * nfft * nk);
            c64* d_Pv_k = ar.alloc<c64>(static_cast<i64>(b_mu) * nfft * nk);
            c64* d_M_R = ar.alloc<c64>(static_cast<i64>(b_mu) * nfft * nk);
            c64* d_Po_tmp = ar.alloc<c64>(static_cast<i64>(nfft) * b_mu);
            c64* d_Pv_tmp = ar.alloc<c64>(static_cast<i64>(nfft) * b_mu);

            for (int mu0 = 0; mu0 < nmu; mu0 += b_mu) {
              const int bm = std::min(b_mu, nmu - mu0);
              const i64 bm_nfft = static_cast<i64>(bm) * nfft;
              root.zero(d_M_R, static_cast<std::size_t>(bm_nfft) * nk * sizeof(c64));

              for (int sp = 0; sp < nspin; ++sp) {
                const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
                const int nact = ctx.sb[sp].n_act;
                if (no == 0 || nv == 0) continue;
                const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
                const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;

                for (int k_code = 0; k_code < nk; ++k_code) {
                  const int k = ctx.slot[k_code];
                  const c64* pok = d_psi_o[sp] + static_cast<i64>(k) * nmu * no + mu0;
                  const c64* pvk = d_psi_v[sp] + static_cast<i64>(k) * nmu * nv + mu0;
                  if (cache_orbs) {
                    const c64* base = d_orb_cache[sp] + static_cast<i64>(k) * nact * nfft;
                    gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, no, c64{1.0, 0.0},
                                 base + static_cast<i64>(o_off) * nfft, static_cast<int>(nfft), 0,
                                 pok, nmu, 0, c64{0.0, 0.0}, d_Po_tmp, static_cast<int>(nfft), 0, 1);
                    gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, nv, c64{1.0, 0.0},
                                 base + static_cast<i64>(v_off) * nfft, static_cast<int>(nfft), 0,
                                 pvk, nmu, 0, c64{0.0, 0.0}, d_Pv_tmp, static_cast<int>(nfft), 0, 1);
                  } else {
                    root.zero(d_Po_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(c64));
                    root.zero(d_Pv_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(c64));
                    for (int i0 = 0; i0 < no; i0 += chunk_b) {
                      const int ci = std::min(chunk_b, no - i0);
                      fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].o_lo + i0, ci, d_orb_tmp);
                      gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, ci, c64{1.0, 0.0},
                                   d_orb_tmp, static_cast<int>(nfft), 0, pok + static_cast<i64>(i0) * nmu, nmu, 0,
                                   c64{1.0, 0.0}, d_Po_tmp, static_cast<int>(nfft), 0, 1);
                    }
                    for (int a0 = 0; a0 < nv; a0 += chunk_b) {
                      const int ca = std::min(chunk_b, nv - a0);
                      fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k, ctx.sb[sp].v_lo + a0, ca, d_orb_tmp);
                      gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, ca, c64{1.0, 0.0},
                                   d_orb_tmp, static_cast<int>(nfft), 0, pvk + static_cast<i64>(a0) * nmu, nmu, 0,
                                   c64{1.0, 0.0}, d_Pv_tmp, static_cast<int>(nfft), 0, 1);
                    }
                  }
                  parallel_for(root, bm_nfft, [=] __device__(i64 t) {
                    d_Po_k[t * nk + k_code] = conj(d_Po_tmp[t]);
                    d_Pv_k[t * nk + k_code] = d_Pv_tmp[t];
                  });
                }

                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(bm_nfft), /*inverse=*/true, d_Po_k);
                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(bm_nfft), /*inverse=*/false, d_Pv_k);
                parallel_for(root, bm_nfft * nk, [=] __device__(i64 t) {
                  d_M_R[t] += d_Po_k[t] * d_Pv_k[t];
                });
              }

              isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(bm_nfft), /*inverse=*/true, d_M_R);

              // Spatial FFT per q_code with Bloch phase e^{-i q.r} -> gather LR G-bins into d_M_g_all
              for (int q_code = 0; q_code < nk; ++q_code) {
                const int qi = ctx.slot[q_code];
                const int ng_q = ctx.spheres[qi].ng();
                if (ng_q == 0) continue;
                const Vec3 qv = ctx.spheres[qi].q;
                const double qx = -kTwoPi * qv[0] / static_cast<double>(nx);
                const double qy = -kTwoPi * qv[1] / static_cast<double>(ny);
                const double qz = -kTwoPi * qv[2] / static_cast<double>(nz);
                const i32* bins_q = d_all_bins + q_bin_off[qi];
                c64* dst_q = d_M_g_all + q_mg_off[qi];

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
                    fft_box[t] = d_M_R[((j0 + c) * nfft + r) * nk + q_code] * ph;
                  });
                  wf.fft().forward(fft_box, cf);
                  parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                    const i64 c = t / ng_q;
                    const i64 g = t - c * ng_q;
                    dst_q[(mu0 + j0 + c) * ng_q + g] = fft_box[c * nfft + bins_q[g]] * inv_nfft;
                  });
                }
              }
            }
          } else {
            // Ultra-low-VRAM fallback when even 3*nfft*nk > avail/2: direct q-by-q accumulation (b_mu = 1..8)
            const int b_mu = std::min(nmu, std::max(1, static_cast<int>(mk_cap / std::max<std::size_t>(1, 3ULL * static_cast<std::size_t>(nfft) * sizeof(c64)))));
            c64* d_Po_tmp = ar.alloc<c64>(static_cast<i64>(nfft) * b_mu);
            c64* d_Pv_tmp = ar.alloc<c64>(static_cast<i64>(nfft) * b_mu);
            c64* d_Mr = ar.alloc<c64>(static_cast<i64>(nfft) * b_mu);
            for (int mu0 = 0; mu0 < nmu; mu0 += b_mu) {
              const int bm = std::min(b_mu, nmu - mu0);
              const i64 bm_nfft = static_cast<i64>(bm) * nfft;
              for (int qi = 0; qi < nk; ++qi) {
                const int ng_q = ctx.spheres[qi].ng();
                if (ng_q == 0) continue;
                root.zero(d_Mr, static_cast<std::size_t>(bm_nfft) * sizeof(c64));
                for (int sp = 0; sp < nspin; ++sp) {
                  const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
                  const int nact = ctx.sb[sp].n_act;
                  if (no == 0 || nv == 0) continue;
                  const int o_off = ctx.sb[sp].o_lo - ctx.sb[sp].act_lo;
                  const int v_off = ctx.sb[sp].v_lo - ctx.sb[sp].act_lo;
                  for (int k1 = 0; k1 < nk; ++k1) {
                    const int k2 = ctx.slot[shifted_idx(ctx.pos[k1], ctx.pos[qi], 1, ctx.mesh)];
                    const c64* po1 = d_psi_o[sp] + static_cast<i64>(k1) * nmu * no + mu0;
                    const c64* pv2 = d_psi_v[sp] + static_cast<i64>(k2) * nmu * nv + mu0;
                    if (cache_orbs) {
                      gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, no, c64{1.0, 0.0},
                                   d_orb_cache[sp] + (static_cast<i64>(k1) * nact + o_off) * nfft, static_cast<int>(nfft), 0,
                                   po1, nmu, 0, c64{0.0, 0.0}, d_Po_tmp, static_cast<int>(nfft), 0, 1);
                      gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, nv, c64{1.0, 0.0},
                                   d_orb_cache[sp] + (static_cast<i64>(k2) * nact + v_off) * nfft, static_cast<int>(nfft), 0,
                                   pv2, nmu, 0, c64{0.0, 0.0}, d_Pv_tmp, static_cast<int>(nfft), 0, 1);
                    } else {
                      root.zero(d_Po_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(c64));
                      root.zero(d_Pv_tmp, static_cast<std::size_t>(bm_nfft) * sizeof(c64));
                      for (int i0 = 0; i0 < no; i0 += chunk_b) {
                        const int ci = std::min(chunk_b, no - i0);
                        fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k1, ctx.sb[sp].o_lo + i0, ci, d_orb_tmp);
                        gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, ci, c64{1.0, 0.0},
                                     d_orb_tmp, static_cast<int>(nfft), 0, po1 + static_cast<i64>(i0) * nmu, nmu, 0,
                                     c64{1.0, 0.0}, d_Po_tmp, static_cast<int>(nfft), 0, 1);
                      }
                      for (int a0 = 0; a0 < nv; a0 += chunk_b) {
                        const int ca = std::min(chunk_b, nv - a0);
                        fetch_bloch_orbs<QScalar>(root, wf, full, psi_wf, nb, nk, sw_wf, sp, k2, ctx.sb[sp].v_lo + a0, ca, d_orb_tmp);
                        gemm_batched(root, 'N', 'C', static_cast<int>(nfft), bm, ca, c64{1.0, 0.0},
                                     d_orb_tmp, static_cast<int>(nfft), 0, pv2 + static_cast<i64>(a0) * nmu, nmu, 0,
                                     c64{1.0, 0.0}, d_Pv_tmp, static_cast<int>(nfft), 0, 1);
                      }
                    }
                    parallel_for(root, bm_nfft, [=] __device__(i64 t) { d_Mr[t] += conj_mul(d_Po_tmp[t], d_Pv_tmp[t]); });
                  }
                }
                const Vec3 qv = ctx.spheres[qi].q;
                const double qx = -kTwoPi * qv[0] / static_cast<double>(nx);
                const double qy = -kTwoPi * qv[1] / static_cast<double>(ny);
                const double qz = -kTwoPi * qv[2] / static_cast<double>(nz);
                const i32* bins_q = d_all_bins + q_bin_off[qi];
                c64* dst_q = d_M_g_all + q_mg_off[qi];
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
                    fft_box[t] = d_Mr[(j0 + c) * nfft + r] * c64{cos(ang), sin(ang)};
                  });
                  wf.fft().forward(fft_box, cf);
                  parallel_for(root, static_cast<i64>(cf) * ng_q, [=] __device__(i64 t) {
                    const i64 c = t / ng_q;
                    const i64 g = t - c * ng_q;
                    dst_q[(mu0 + j0 + c) * ng_q + g] = fft_box[c * nfft + bins_q[g]] * inv_nfft;
                  });
                }
              }
            }
          }
        }

        // 3) Solve particle-hole-symmetrized ISDF normal equations for qi <= neg_q[qi]
        //    -> build Z(p) [nmu * nmu * nk] -> 3D k-FFT to Z_R!
        c64* d_Z_p = ar.alloc_zero<c64>(nmu2 * nk);
        c64* d_G_sym = ar.alloc<c64>(nmu2);
        c64* d_Z_tmp = ar.alloc<c64>(nmu2);
        c64* d_M_sym = (ctx.ng_lr_max > 0) ? ar.alloc<c64>(static_cast<i64>(ctx.ng_lr_max) * nmu) : nullptr;
        c64* d_zeta_tmp = (ctx.ng_lr_max > 0) ? ar.alloc<c64>(static_cast<i64>(ctx.ng_lr_max) * nmu) : nullptr;
        double* d_v_lr = (ctx.ng_lr_max > 0) ? ar.alloc<double>(ctx.ng_lr_max) : nullptr;
        double* d_gain_q = (ctx.ng_lr_max > 0) ? ar.alloc<double>(ctx.ng_lr_max) : nullptr;
        i32* d_inv_q = (ctx.ng_lr_max > 0) ? ar.alloc<i32>(ctx.ng_lr_max) : nullptr;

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
          const bool need_zeta = (ibz_i >= 0 || ibz_n >= 0);

          isdf_solve_zeta_and_z_complex(root, ng_q, nmu, tikhonov, d_M_sym, d_G_sym, d_v_lr,
                                        need_zeta ? d_zeta_tmp : nullptr, d_Z_tmp);

          parallel_for(root, nmu2, [=] __device__(i64 t) {
            d_Z_p[t * nk + qc_i] = d_Z_tmp[t];
            if (qc_n != qc_i) d_Z_p[t * nk + qc_n] = conj(d_Z_tmp[t]);
          });

          if (need_zeta) {
            parallel_for(root, static_cast<i64>(ng_q) * nmu, [=] __device__(i64 t) {
              d_zeta_tmp[t] = d_zeta_tmp[t] * d_gain_q[t % ng_q];
            });
            if (ibz_i >= 0) {
              pay.h_zeta_w_ibz[ibz_i].resize(static_cast<std::size_t>(ng_q) * nmu);
              root.download(pay.h_zeta_w_ibz[ibz_i].data(), d_zeta_tmp,
                            pay.h_zeta_w_ibz[ibz_i].size() * sizeof(c64));
            }
            if (ibz_n >= 0) {
              parallel_for(root, static_cast<i64>(ng_q) * nmu, [=] __device__(i64 t) {
                const i64 col = t / ng_q;
                const i64 g = t - col * ng_q;
                d_M_sym[col * ng_q + d_inv_q[g]] = conj(d_zeta_tmp[t]);
              });
              pay.h_zeta_w_ibz[ibz_n].resize(static_cast<std::size_t>(ng_q) * nmu);
              root.download(pay.h_zeta_w_ibz[ibz_n].data(), d_M_sym,
                            pay.h_zeta_w_ibz[ibz_n].size() * sizeof(c64));
            }
          }
        }

        // Save body-only Z(p = 0) to host before in-place 3D k-FFT to Z_R!
        const int q0_code = ctx.inv_slot[ctx.slot[0]];
        pay.h_Z0.resize(static_cast<std::size_t>(nmu2));
        parallel_for(root, nmu2, [=] __device__(i64 t) { d_Z_tmp[t] = d_Z_p[t * nk + q0_code]; });
        root.download(pay.h_Z0.data(), d_Z_tmp, pay.h_Z0.size() * sizeof(c64));

        // 3D k-FFT Z(p) -> Z_hat(R) (forward, unnormalized)
        isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/false, d_Z_p);
        pay.h_Z_R.resize(static_cast<std::size_t>(nmu2) * nk);
        root.download(pay.h_Z_R.data(), d_Z_p, pay.h_Z_R.size() * sizeof(c64));
      }
    }

    // =========================================================================
    // STEP 3: O(N_k N_tau N_b N_mu^2) Space-Time Minimax Polarizability Pi(q_ibz, iw)
    //         (or exact direct sum over omega_m when nk == 1 && max_no <= 4!)
    // =========================================================================
    pay.h_pi_ibz.resize(nq_ibz);
    for (int oi = 0; oi < nq_ibz; ++oi) {
      pay.h_pi_ibz[oi].assign(static_cast<std::size_t>(ctx.nomega) * nmu2, qzero);
    }

    if (ctx.use_direct_omega) {
      // Exact direct sum at Gauss-Legendre omega_m (nk == 1 && max_no <= 4 -> machine-precision 1-e H-atom!)
      ArenaScope pi_sc(ar);
      const double gs_eff = is_real ? (2.0 * ctx.g_s) : ctx.g_s;
      QScalar* d_Pi = ar.alloc<QScalar>(nmu2);
      for (int iw = 0; iw < ctx.nomega; ++iw) {
        const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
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
        root.download(pay.h_pi_ibz[0].data() + static_cast<std::size_t>(iw) * nmu2, d_Pi,
                      static_cast<std::size_t>(nmu2) * sizeof(QScalar));
      }
    } else {
      // Space-time minimax O(N_k N_tau N_b N_mu^2) Green's function polarizability (Kaltak & Kresse 2020):
      //   - Clean insulators: single G^<(k, tau) o G^>(k+q, tau) pass!
      //   - Smeared metals:   exact B->A two-term (f*1 - 1*f) space-time pass + exact direct correction for
      //                       intra-side (B->B, A->A) and small-gap (Delta < dmin_mm) Fermi-window pairs!
      ArenaScope pi_sc(ar);
      const int ntau = ctx.ntau;
      const int nom = ctx.nomega;

      // Store Pi_tau(q_ibz, t) [nq_ibz][ntau][nmu2] on host, then cosine-transform to Pi_ibz(q_ibz, iw)
      std::vector<std::vector<QScalar>> h_pi_tau(nq_ibz);
      for (int oi = 0; oi < nq_ibz; ++oi) {
        h_pi_tau[oi].assign(static_cast<std::size_t>(ntau) * nmu2, qzero);
      }

      const int n_pairs_st = ctx.is_clean_insulator ? 1 : 2;
      int max_nact = 0;
      for (int sp = 0; sp < nspin; ++sp) max_nact = std::max(max_nact, ctx.sb[sp].n_act);

      QScalar* d_Psc = ar.alloc<QScalar>(static_cast<i64>(nmu) * std::max(1, max_nact));
      double* d_col_w = ar.alloc<double>(std::max(1, max_nact));
      QScalar* d_mat = ar.alloc<QScalar>(nmu2);
      QScalar* d_Gl_k = ar.alloc<QScalar>(nmu2 * nk);
      QScalar* d_Gg_k = ar.alloc<QScalar>(nmu2 * nk);
      QScalar* d_Pi_q = ar.alloc<QScalar>(nmu2 * nk);

      for (int t = 0; t < ntau; ++t) {
        const double tau = ctx.taus[t];
        root.zero(d_Pi_q, static_cast<std::size_t>(nmu2) * nk * sizeof(QScalar));

        for (int sp = 0; sp < nspin; ++sp) {
          const int nact = ctx.sb[sp].n_act;
          if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0 || nact == 0) continue;
          const double mu_e = ctx.mu_spin[sp];

          for (int pterm = 0; pterm < n_pairs_st; ++pterm) {
            // pterm == 0: + (below: f * e^{+tau(e-mu)}) x (above: 1 * e^{-tau(e-mu)})
            // pterm == 1 (metals only): - (below: 1 * e^{+tau(e-mu)}) x (above: f * e^{-tau(e-mu)})
            const double term_sign = (pterm == 0) ? ctx.g_s : (-ctx.g_s);

            for (int k_code = 0; k_code < nk; ++k_code) {
              const int k = ctx.slot[k_code];
              const QScalar* pak = d_psi_act[sp] + static_cast<i64>(k) * nmu * nact;

              // Build G_below(k; tau)
              std::vector<double> h_w(nact, 0.0);
              int cnt_b = 0;
              for (int b = 0; b < nact; ++b) {
                const double e = ctx.h_e_act[sp][static_cast<std::size_t>(k) * nact + b];
                const double f = ctx.h_f_act[sp][static_cast<std::size_t>(k) * nact + b];
                if (e <= mu_e) {
                  const double wf_b = (pterm == 0) ? f : 1.0;
                  if (wf_b > 1.0e-15) {
                    h_w[b] = std::sqrt(wf_b * std::exp(tau * (e - mu_e)));
                    ++cnt_b;
                  }
                }
              }
              if (cnt_b > 0) {
                root.upload(d_col_w, h_w.data(), static_cast<std::size_t>(nact) * sizeof(double));
                parallel_for(root, static_cast<i64>(nmu) * nact, [=] __device__(i64 i) {
                  d_Psc[i] = q_scale(pak[i], d_col_w[i / nmu]);
                });
                if constexpr (is_real) {
                  gemm_f64(root, 'N', 'T', nmu, nmu, nact, 1.0, d_Psc, nmu, d_Psc, nmu, 0.0, d_mat, nmu);
                } else {
                  gemm_batched(root, 'N', 'C', nmu, nmu, nact, c64{1.0, 0.0}, d_Psc, nmu, 0, d_Psc, nmu, 0,
                               c64{0.0, 0.0}, d_mat, nmu, 0, 1);
                }
                parallel_for(root, nmu2, [=] __device__(i64 i) { d_Gl_k[i * nk + k_code] = q_conj(d_mat[i]); });
              } else {
                parallel_for(root, nmu2, [=] __device__(i64 i) { d_Gl_k[i * nk + k_code] = qzero; });
              }

              // Build G_above(k; tau)
              std::fill(h_w.begin(), h_w.end(), 0.0);
              int cnt_a = 0;
              for (int b = 0; b < nact; ++b) {
                const double e = ctx.h_e_act[sp][static_cast<std::size_t>(k) * nact + b];
                const double f = ctx.h_f_act[sp][static_cast<std::size_t>(k) * nact + b];
                if (e > mu_e) {
                  const double wf_a = (pterm == 0) ? 1.0 : f;
                  if (wf_a > 1.0e-15) {
                    h_w[b] = std::sqrt(wf_a * std::exp(-tau * (e - mu_e)));
                    ++cnt_a;
                  }
                }
              }
              if (cnt_a > 0) {
                root.upload(d_col_w, h_w.data(), static_cast<std::size_t>(nact) * sizeof(double));
                parallel_for(root, static_cast<i64>(nmu) * nact, [=] __device__(i64 i) {
                  d_Psc[i] = q_scale(pak[i], d_col_w[i / nmu]);
                });
                if constexpr (is_real) {
                  gemm_f64(root, 'N', 'T', nmu, nmu, nact, 1.0, d_Psc, nmu, d_Psc, nmu, 0.0, d_mat, nmu);
                } else {
                  gemm_batched(root, 'N', 'C', nmu, nmu, nact, c64{1.0, 0.0}, d_Psc, nmu, 0, d_Psc, nmu, 0,
                               c64{0.0, 0.0}, d_mat, nmu, 0, 1);
                }
                parallel_for(root, nmu2, [=] __device__(i64 i) { d_Gg_k[i * nk + k_code] = d_mat[i]; });
              } else {
                parallel_for(root, nmu2, [=] __device__(i64 i) { d_Gg_k[i * nk + k_code] = qzero; });
              }
            }

            if (nk == 1) {
              parallel_for(root, nmu2, [=] __device__(i64 i) {
                d_Pi_q[i] += q_scale(q_mul(d_Gl_k[i], d_Gg_k[i]), term_sign);
              });
            } else {
              if constexpr (!is_real) {
                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_Gl_k);
                isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/false, d_Gg_k);
                parallel_for(root, nmu2 * nk, [=] __device__(i64 i) {
                  d_Pi_q[i] += q_scale(d_Gl_k[i] * d_Gg_k[i], term_sign);
                });
              }
            }
          }
        }

        if (nk > 1) {
          if constexpr (!is_real) {
            isdf_kmesh_fft3d(root, ctx.mesh[0], ctx.mesh[1], ctx.mesh[2], static_cast<int>(nmu2), /*inverse=*/true, d_Pi_q);
            const double inv_nk = 1.0 / static_cast<double>(nk);
            parallel_for(root, nmu2 * nk, [=] __device__(i64 i) { d_Pi_q[i] = d_Pi_q[i] * inv_nk; });
          }
        }

        // Gather Pi(q; t) = Pi^{(+)}(q; t) + conj(Pi^{(+)}(-q; t)) for each IBZ orbit
        for (int oi = 0; oi < nq_ibz; ++oi) {
          const int qi = ctx.q_orbits[oi].q_idx;
          const int qn = ctx.neg_q[qi];
          const int qc_i = ctx.inv_slot[qi];
          const int qc_n = ctx.inv_slot[qn];
          parallel_for(root, nmu2, [=] __device__(i64 i) {
            d_mat[i] = d_Pi_q[i * nk + qc_i] + q_conj(d_Pi_q[i * nk + qc_n]);
          });
          root.download(h_pi_tau[oi].data() + static_cast<std::size_t>(t) * nmu2, d_mat,
                        static_cast<std::size_t>(nmu2) * sizeof(QScalar));
        }
      }

      // Cosine transform Pi(q_ibz, iw) = 0.5 * sum_t gamma[iw * ntau + t] * Pi_tau(q_ibz, t)
      for (int oi = 0; oi < nq_ibz; ++oi) {
        for (int iw = 0; iw < nom; ++iw) {
          QScalar* dst = pay.h_pi_ibz[oi].data() + static_cast<std::size_t>(iw) * nmu2;
          for (int t = 0; t < ntau; ++t) {
            const double gm = 0.5 * ctx.cos_transform[static_cast<std::size_t>(iw) * ntau + t];
            const QScalar* src = h_pi_tau[oi].data() + static_cast<std::size_t>(t) * nmu2;
            for (i64 i = 0; i < nmu2; ++i) dst[i] += q_scale(src[i], gm);
          }
        }
      }

      // Exact Fermi-window & intra-side correction for metals / fractional occupations (!is_clean_insulator):
      // Covers Region 2 (cross-mu with Delta < dmin_mm), Region 3 (B->B), and Region 4 (A->A) with ZERO error!
      if (!ctx.is_clean_insulator) {
        struct CorrPair {
          int sp, k1, k2, b1, b2, sgn_dir;  // sgn_dir: +1 (A-type: conj(b1)*b2), -1 (B-type: b1*conj(b2))
          double de, df;
          bool is_cross;  // true -> Region 2 (subtract minimax weight), false -> Region 3/4 (pure exact)
        };
        for (int oi = 0; oi < nq_ibz; ++oi) {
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
                    if (cross && de >= ctx.dmin_mm) continue;  // already accurate in space-time minimax!
                    pairs.push_back({sp, k, kt, b1, b2, sgn_dir, de, df, cross});
                  }
                }
              }
            }
          }
          if (pairs.empty()) continue;

          ArenaScope c_sc(ar);
          const double gs_corr = is_real ? (2.0 * ctx.g_s) : ctx.g_s;
          const int n_all = static_cast<int>(pairs.size());
          const int chunk_p = std::min(n_all, 1024);
          QScalar* d_V = ar.alloc<QScalar>(static_cast<i64>(nmu) * chunk_p);
          QScalar* d_Pi_c = ar.alloc<QScalar>(nmu2);
          i32* d_meta = ar.alloc<i32>(static_cast<i64>(chunk_p) * 5);
          double* d_sw = ar.alloc<double>(chunk_p);

          for (int iw = 0; iw < nom; ++iw) {
            const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
            root.upload(d_Pi_c, pay.h_pi_ibz[oi].data() + static_cast<std::size_t>(iw) * nmu2,
                        static_cast<std::size_t>(nmu2) * sizeof(QScalar));

            for (int sign_pass : {1, -1}) {
              std::vector<i32> h_m;
              std::vector<double> h_s;
              for (const auto& cp : pairs) {
                double w_ex = cp.de / (cp.de * cp.de + w2);
                if (cp.is_cross) {
                  double w_mm = 0.0;
                  for (int t = 0; t < ntau; ++t) {
                    w_mm += 0.5 * ctx.cos_transform[static_cast<std::size_t>(iw) * ntau + t] * std::exp(-ctx.taus[t] * cp.de);
                  }
                  w_ex -= w_mm;
                }
                const double dw = gs_corr * cp.df * w_ex;
                if ((sign_pass > 0 && dw > 1.0e-18) || (sign_pass < 0 && dw < -1.0e-18)) {
                  h_m.push_back(cp.sp);
                  h_m.push_back(cp.k1);
                  h_m.push_back(cp.k2);
                  h_m.push_back(cp.b1);
                  h_m.push_back(cp.b2 * (cp.sgn_dir > 0 ? 1 : -1) - (cp.sgn_dir > 0 ? 0 : 1));  // encode sign cleanly
                  h_s.push_back(std::sqrt(std::abs(dw)));
                }
              }
              const int np = static_cast<int>(h_s.size());
              if (np == 0) continue;
              const QScalar* pa0 = d_psi_act[0];
              const QScalar* pa1 = d_psi_act[1];
              const int na0 = ctx.sb[0].n_act, na1 = ctx.sb[1].n_act;
              for (int p0 = 0; p0 < np; p0 += chunk_p) {
                const int cp_n = std::min(chunk_p, np - p0);
                root.upload(d_meta, h_m.data() + static_cast<std::size_t>(p0) * 5,
                            static_cast<std::size_t>(cp_n) * 5 * sizeof(i32));
                root.upload(d_sw, h_s.data() + p0, static_cast<std::size_t>(cp_n) * sizeof(double));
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
                  const QScalar* pa = (sp == 0) ? pa0 : pa1;
                  const int na = (sp == 0) ? na0 : na1;
                  const QScalar u1 = pa[(static_cast<i64>(k1) * na + b1) * nmu + mu];
                  const QScalar u2 = pa[(static_cast<i64>(k2) * na + b2) * nmu + mu];
                  const QScalar prod = is_plus ? q_conj_mul(u1, u2) : q_conj_mul(u2, u1);
                  d_V[t] = q_scale(prod, d_sw[c]);
                });
                const QScalar alpha = q_from_real<QScalar>(sign_pass > 0 ? 1.0 : -1.0);
                gemm_batched(root, 'N', trans_H, nmu, nmu, cp_n, alpha,
                             d_V, nmu, 0, d_V, nmu, 0, qone, d_Pi_c, nmu, 0, 1);
              }
            }
            root.download(pay.h_pi_ibz[oi].data() + static_cast<std::size_t>(iw) * nmu2, d_Pi_c,
                          static_cast<std::size_t>(nmu2) * sizeof(QScalar));
          }
        }
      }
    }
  }  // end step12_scope: real-space orbital cache & M_g scratch completely freed before Step 4!

  // ===========================================================================
  // STEP 4: Multi-GPU response_gpus Sharding Across (q_orbit) or (iw / tau)
  // ===========================================================================
  PeriodicXringResult out{};
  out.nq_eval = nq_ibz;
  out.ng_lr_max = ctx.ng_lr_max;
  out.used_ibz = ctx.used_ibz;
  out.used_handoff = false;
  out.used_streaming = false;

  const int req_gpus = static_cast<int>(opt.response_gpus.size());
  const bool shard_q = (req_gpus > 1 && nq_ibz > 1);
  const bool shard_w = (req_gpus > 1 && nq_ibz == 1);
  const int n_ranks = shard_q ? std::min(req_gpus, nq_ibz)
                    : (shard_w ? std::min(req_gpus, std::max(ctx.nomega, std::max(1, ctx.ntau))) : 1);

  DevIsdfReplicas<T> root_rep{};
  upload_isdf_replica<T>(root, ar, ctx, pay, root_rep);

  if (n_ranks > 1) {
    root.sync();
    std::vector<int> ids(opt.response_gpus.begin(), opt.response_gpus.begin() + n_ranks);
    std::vector<Comm*> comm_ptrs(n_ranks, nullptr);
    RankThreads team(ids, comm_ptrs);

    // Compact worker arena sizing (replicas + 256 MiB tiled Step-4 scratch + eigensolver scratch)
    const int nmu = pay.nmu;
    const int max_ng = std::max(1, ctx.ng_lr_max) + (ctx.do_hw ? 3 : 0);
    std::size_t rep_bytes = static_cast<std::size_t>(nmu) * nmu * sizeof(QScalar) +
                            (nk > 1 ? static_cast<std::size_t>(nmu) * nmu * nk * sizeof(c64) : 0ULL);
    for (int sp = 0; sp < nspin; ++sp) {
      rep_bytes += 2ULL * static_cast<std::size_t>(nk) * nmu *
                   static_cast<std::size_t>(ctx.sb[sp].no + ctx.sb[sp].nv) * sizeof(QScalar);
    }
    const std::size_t eig_ws = (max_ng >= 256)
        ? (4ULL * static_cast<std::size_t>(max_ng) * max_ng * sizeof(QScalar) + (64ULL << 20))
        : heev_workspace_bound(max_ng, 1);
    const std::size_t q_scratch =
        3ULL * static_cast<std::size_t>(max_ng) * max_ng * sizeof(QScalar) +
        2ULL * static_cast<std::size_t>(nmu) * nmu * sizeof(QScalar) +
        eig_ws + (192ULL << 20);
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
      out.xring_ex2 += partial[r].ex2;
      out.xring_ho += partial[r].ho;
      rsum += partial[r].rank_sum;
      rcnt += partial[r].rank_cnt;
    }
    out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
  } else {
    i64 rsum = 0, rcnt = 0;
    for (int oi = 0; oi < nq_ibz; ++oi) {
      const auto st = eval_isdf_q_orbit<T>(root, ctx, root_rep, pay, oi, 0, 1);
      out.xring_ex2 += st.ex2;
      out.xring_ho += st.ho;
      rsum += st.rank_sum;
      rcnt += st.rank_cnt;
    }
    out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
  }

  out.xring_total = out.xring_ex2 + out.xring_ho;
  LDFT_REQUIRE(std::isfinite(out.xring_ex2) && std::isfinite(out.xring_ho),
               "periodic Bloch-ISDF xring: nonfinite exchange-ring correlation energy");
  return out;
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
  const int nmu = choose_nmu(nfft_est, ng_est, max_no);

  // 1) Automatic VRAM rescue: engage whenever exact G-space d_store would exceed 35% of remaining arena.
  const std::size_t elem_sz = s.gamma_real && (nk == 1)
                                  ? (opt.fp64_body ? sizeof(double) : sizeof(float))
                                  : (opt.fp64_body ? sizeof(c64) : sizeof(c32));
  const std::size_t exact_store_bytes =
      static_cast<std::size_t>(nk) * static_cast<std::size_t>(nk) * static_cast<std::size_t>(ng_est) *
      static_cast<std::size_t>(sum_nov) * elem_sz;
  const Arena& ar = s.dev->arena();
  const std::size_t avail = (ar.capacity() > ar.used()) ? (ar.capacity() - ar.used()) : 0;
  if (exact_store_bytes > (avail * 35) / 100) return true;

  // 2) Wall-time FLOP crossover: engage Bloch-ISDF only when O(N_k^2 N^4) ISDF beats O(N_k^3 N^5) G-space
  //    (avoids regressing small 2-atom primitive cells on 3x3x3/4x4x4 k-meshes where G-space takes < 10 s!).
  const double rz_est = (opt.lr_tol > 0.0) ? (0.35 * static_cast<double>(ng_est)) : static_cast<double>(ng_est);
  const double ntau_est = opt.fp64_body ? 16.0 : 12.0;
  const double rho_est = std::min(static_cast<double>(ng_est), std::max(12.0, 0.25 * static_cast<double>(ng_est)));
  const double w_gsp = 0.5 * static_cast<double>(nk) * static_cast<double>(nk) *
                       static_cast<double>(max_no) * static_cast<double>(max_no) *
                       static_cast<double>(max_nv) * static_cast<double>(max_nv) * static_cast<double>(ng_est);
  const double w_isdf = static_cast<double>(nk) *
                        (ntau_est * rz_est + static_cast<double>(opt.nomega) * rho_est) *
                        static_cast<double>(max_no) * static_cast<double>(nmu) *
                        static_cast<double>(max_nv + nmu);
  if (w_isdf < w_gsp) return true;

  return false;
}

PeriodicXringResult periodic_isdf_xring_gspace(System& s, const c64* psi, const double* energies,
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
              wp2_tr += dpref * dw * (v.re * v.re + v.im * v.im);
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
  if (!any_active) return PeriodicXringResult{};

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

  if (!std::isfinite(dmin_act) || dmax_act <= 1.0e-10) return PeriodicXringResult{};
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

PeriodicXringResult periodic_isdf_xring_gspace(System& s, const PeriodicXringOptions& opt) {
  const ScfResult& r0 = s.last_scf;
  LDFT_REQUIRE(s.committed() && r0.converged && s.davidson != nullptr,
               "periodic Bloch-ISDF xring: need a converged SCF state");
  const auto mesh = uniform_kmesh_shape(s);
  return periodic_isdf_xring_gspace(s, s.davidson->psi(), r0.eigenvalues.data(),
                                    r0.occupations.data(), nullptr, mesh, opt);
}

}  // namespace ldft
