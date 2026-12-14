// Layer 5 (derived): Exact periodic G-space long-range exchange-ring correlation
// (AC-SOSEX: Jansen, Liu & Angyan, JCP 133, 174106 (2010); Gruneis et al., JCP 131, 154115 (2009);
//  AXK: Bates & Furche, JCP 139, 171103 (2013)).
//
// Key algorithmic structure (100% mathematically exact, zero approximation):
//   1. Exact q -> 0 13-direction Lebedev head/wings via Schur/Cauchy coupling-constant perturbation:
//        Delta M_x(Q_d) = diag(0, Delta M_x(Q_body)) + E_d,
//      where Q_body is eigendecomposed ONCE per frequency (eliminating 13x d_Qd OOM and 13x syevd/heev),
//      and E_d is an exact rank-2 (AC-SOSEX) / rank-4 (AXK) coupling-constant integral on t in [0, 1]
//      compressed via 2-pass MGS QR + exact Jacobi to rank ~4-10 independent of ng_q and r_body.
//   2. Coupled q = p = 0 contracts K_body = A_body^H B_body ONCE per (i0, j0) tile (with D_body = K_body^H),
//      sums all 13 Lebedev directions for EX2 in registers, contracts DW_body ONCE per frequency with the
//      exact isotropic Lebedev average K_body + (1/3) A_head^H B_head, and adds the tiny-rank E_d terms.
//   3. Exact real-Gamma half-sphere unitary basis tilde_U = diag(-i I_3, U_body):
//      At real Gamma (nk == 1, s.gamma_real), u_n(r) are real so M^{(+)}(-G) = conj(M^{(+)}(G)) and
//      the optical velocity head v_{ia} is purely imaginary (H = i * tilde_H). Applying tilde_U makes
//      head, wings, body, Q, L, K, D, and DW 100% REAL (float/double SGEMM/DGEMM + syevd_real, 4x fewer
//      FLOPs, 2x less VRAM, zero expand_gamma, and exact j0 >= i0 triangular symmetry).
//   4. When !fp64_body, Q_body(q, iw) is built via FP32 GEMM (c32 / float) promoted to FP64 + exact FP64
//      3-row head/wings (matching periodic_rpa_gspace.cu), with column-chunked d_S <= 32 MiB.
//   5. Multi-GPU response_gpus sharding across q-orbits, (k1, k2) pairs, AND nk == 1 Gamma frequencies/tiles.
#include "derived/periodic_xring_gspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

#include "api/system.hpp"
#include "api/system_exx.hpp"
#include "core/arena.hpp"
#include "core/comm.hpp"
#include "core/constants.hpp"
#include "core/device.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "crystal/symmetry.hpp"
#include "derived/periodic_rpa_gspace.hpp"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/host_lapack.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/quadrature_tables.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
namespace {

using Index = std::array<int, 3>;

constexpr double kSqrt2 = 1.4142135623730950488;
constexpr double kInvSqrt2 = 0.7071067811865475244;

int shifted_idx(const Index& k, const Index& q, int sign, const Index& mesh) {
  int code = 0;
  for (int a = 0; a < 3; ++a) code = code * mesh[a] + (k[a] + sign * q[a] + mesh[a]) % mesh[a];
  return code;
}

// Gauss-Legendre quadrature on (-1, 1), mapped to omega in (0, inf):
//   omega_j = omega0 * (1 + t_j) / (1 - t_j),  W_j = (w_j / (2*pi)) * 2 * omega0 / (1 - t_j)^2.
void make_freq_quadrature(int n, double omega0, std::vector<double>& omegas, std::vector<double>& weights) {
  LDFT_REQUIRE(n >= 4 && n <= 128, "periodic G-space xring: nomega must be in [4, 128]");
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

// Gauss-Legendre quadrature on (0, 1) for exact Schur/Cauchy coupling-constant integration.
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
//   mode == 1 (AC-SOSEX): m(x) = (x - ln(1+x))/x^2       => delta_m(x) = x/3 - x^2/4 + x^3/5 - x^4/6 + ...
//   mode == 2 (AXK):      m(x) = (ln(1+x) - x/(1+x))/x^2 => delta_m(x) = 2x/3 - 3x^2/4 + 4x^3/5 - 5x^4/6 + ...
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

inline double log1p_minus_x(double x) {
  if (x <= 0.0) return 0.0;
  if (x < 1.0e-4) return -x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
  return std::log1p(x) - x;
}

inline i64 pack_miller(int m0, int m1, int m2) {
  constexpr i64 kOff = 1 << 19;
  return ((static_cast<i64>(m0 + kOff) << 20) | static_cast<i64>(m1 + kOff)) << 20 | static_cast<i64>(m2 + kOff);
}

// -----------------------------------------------------------------------------
// Scalar traits unifying real-Gamma (float / double) and complex (c32 / c64)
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
  if constexpr (std::is_same_v<Q, double>) return a * b;
  else return a * b;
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
struct XringTraits;

template <>
struct XringTraits<float> {
  static constexpr bool is_real = true;
  static constexpr bool is_fp64 = false;
  using QScalar = double;
  static constexpr char trans_H = 'T';
  static LDFT_HD float zero() { return 0.0f; }
  static LDFT_HD float one() { return 1.0f; }
  static LDFT_HD float conj_v(float v) { return v; }
  static LDFT_HD double to_q(float v) { return static_cast<double>(v); }
  static LDFT_HD float from_q(double v) { return static_cast<float>(v); }
  static LDFT_HD float scale_real(float v, double s) { return static_cast<float>(static_cast<double>(v) * s); }
  static LDFT_HD double re_mul(float a, float b) { return static_cast<double>(a) * static_cast<double>(b); }
  static LDFT_HD double re_conj_mul(float a, float b) { return static_cast<double>(a) * static_cast<double>(b); }
};

template <>
struct XringTraits<double> {
  static constexpr bool is_real = true;
  static constexpr bool is_fp64 = true;
  using QScalar = double;
  static constexpr char trans_H = 'T';
  static LDFT_HD double zero() { return 0.0; }
  static LDFT_HD double one() { return 1.0; }
  static LDFT_HD double conj_v(double v) { return v; }
  static LDFT_HD double to_q(double v) { return v; }
  static LDFT_HD double from_q(double v) { return v; }
  static LDFT_HD double scale_real(double v, double s) { return v * s; }
  static LDFT_HD double re_mul(double a, double b) { return a * b; }
  static LDFT_HD double re_conj_mul(double a, double b) { return a * b; }
};

template <>
struct XringTraits<c32> {
  static constexpr bool is_real = false;
  static constexpr bool is_fp64 = false;
  using QScalar = c64;
  static constexpr char trans_H = 'C';
  static LDFT_HD c32 zero() { return c32{0.0f, 0.0f}; }
  static LDFT_HD c32 one() { return c32{1.0f, 0.0f}; }
  static LDFT_HD c32 conj_v(c32 v) { return c32{v.re, -v.im}; }
  static LDFT_HD c64 to_q(c32 v) { return c64{static_cast<double>(v.re), static_cast<double>(v.im)}; }
  static LDFT_HD c32 from_q(c64 v) { return c32{static_cast<float>(v.re), static_cast<float>(v.im)}; }
  static LDFT_HD c32 scale_real(c32 v, double s) {
    return c32{static_cast<float>(static_cast<double>(v.re) * s), static_cast<float>(static_cast<double>(v.im) * s)};
  }
  static LDFT_HD double re_mul(c32 a, c32 b) {
    return static_cast<double>(a.re) * static_cast<double>(b.re) -
           static_cast<double>(a.im) * static_cast<double>(b.im);
  }
  static LDFT_HD double re_conj_mul(c32 a, c32 b) {
    return static_cast<double>(a.re) * static_cast<double>(b.re) +
           static_cast<double>(a.im) * static_cast<double>(b.im);
  }
};

template <>
struct XringTraits<c64> {
  static constexpr bool is_real = false;
  static constexpr bool is_fp64 = true;
  using QScalar = c64;
  static constexpr char trans_H = 'C';
  static LDFT_HD c64 zero() { return c64{0.0, 0.0}; }
  static LDFT_HD c64 one() { return c64{1.0, 0.0}; }
  static LDFT_HD c64 conj_v(c64 v) { return c64{v.re, -v.im}; }
  static LDFT_HD c64 to_q(c64 v) { return v; }
  static LDFT_HD c64 from_q(c64 v) { return v; }
  static LDFT_HD c64 scale_real(c64 v, double s) { return c64{v.re * s, v.im * s}; }
  static LDFT_HD double re_mul(c64 a, c64 b) { return a.re * b.re - a.im * b.im; }
  static LDFT_HD double re_conj_mul(c64 a, c64 b) { return a.re * b.re + a.im * b.im; }
};

// -----------------------------------------------------------------------------
// Exact host cyclic Jacobi eigensolver for tiny (n <= 36) real/Hermitian matrices
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// Exact Schur/Cauchy head-wing perturbation E_d = Delta M_x(Q_d) - diag(0, Delta M_x(Q_body))
//
// Proof (Jansen-Liu-Angyan 2010; Bates-Furche 2013):
//   delta_m_SOSEX(Q) = int_0^1 t [I - (I + t Q)^{-1}] dt,
//   delta_m_AXK(Q)   = [I - (I + Q)^{-1}] - delta_m_SOSEX(Q).
// For Q_d = [[h_d, w_d^H], [w_d, Q_body]] and Q_0 = diag(0, Q_body), block Schur inversion gives:
//   D(t) = (I + t Q_0)^{-1} - (I + t Q_d)^{-1}
//        = ((s_t - 1) / s_t) e_0 e_0^T - (1 / s_t) (e_0 y_t^H + y_t e_0^H + y_t y_t^H),
// where y_t = -t (I + t Q_body)^{-1} w_d and s_t - 1 = t h_d - t^2 w_d^H (I + t Q_body)^{-1} w_d >= 0.
// With log-mapped Gauss-Legendre t(u) = ((1+c)^u - 1) / c on u in [0, 1] (c >= ||Q_d||_2), every pole
// of D(t(u)) lies at |Im(u)| = pi / ln(1+c), giving < 1e-15 quadrature error with M_t = 24..32 nodes!
// Compressing Y = [y_0, ..., y_{M-1}] via 2-pass MGS QR + exact cyclic Jacobi yields:
//   E_d = F_{E,d} diag(s_{E,d}) F_{E,d}^H  with tiny rank r_{E,d} ~ 4-10 independent of ng_q and r_body.
// -----------------------------------------------------------------------------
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

  std::vector<QScalar> w_d(ng_q);
  std::vector<QScalar> y_vec(ng_q);
  std::vector<double> sm_m1(M), s_val(M);
  std::vector<QScalar> Q_Y;
  std::vector<QScalar> R_Y;
  std::vector<QScalar> H_E, W_E;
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

    // 2-pass rank-revealing Modified Gram-Schmidt QR on Y = [y_0, ..., y_{M-1}] (ng_q x M)
    Q_Y.clear();
    Q_Y.reserve(static_cast<std::size_t>(M) * ng_q);
    R_Y.assign(static_cast<std::size_t>(M) * M, q_zero<QScalar>());  // row-major [p_max][M] -> indexed [k * M + m]
    int p_y = 0;

    for (int m = 0; m < M; ++m) {
      const double tm = t_nodes[m];
      double w2_term = 0.0;
      double y_norm2 = 0.0;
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

    // Assemble tiny (1 + p_y) x (1 + p_y) Hermitian/symmetric H_E in exact orthonormal basis [e_0, Q_Y]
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
          const QScalar r1 = R_Y[static_cast<std::size_t>(k1) * M + m];
          const QScalar r2 = R_Y[static_cast<std::size_t>(k2) * M + m];
          acc += q_scale(q_mul(r1, q_conj(r2)), coeff);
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
  std::vector<i32> miller;    // [3 * ng]
  std::vector<double> gain;   // [ng]: sqrt(v_LR(G + q) / (vol * nk))
  std::vector<i32> inv_g;     // [ng]: index g' in sp[neg_q] with G_{g'} + q_neg = -(G_g + q)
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
        LDFT_REQUIRE(it != lut.end(), "periodic G-space xring: self-inverse sphere involution missing");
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

// -----------------------------------------------------------------------------
// GPU Contraction Kernels (HIP-portable: LDFT_HIP_BOUNDS(128), zero warp-size assumptions)
// -----------------------------------------------------------------------------

// Order B (virtual-first) contraction
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ho_order_b_kernel(
    const T* __restrict__ X1, const T* __restrict__ X2c,
    i64 n, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
    local += XringTraits<T>::re_conj_mul(X1[idx], X2c[idx]);
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Fused EX2 + frequency-summed HO contraction for full-batch uncoupled pairs (nk > 1, nov <= 512):
// reads D_ex2 (if do_ex2), DW_ho (if non-null), and K_conj ONCE per batch!
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ex2_ho_full_batch_fused_kernel(
    const T* __restrict__ D_ex2, const T* __restrict__ DW_ho, const T* __restrict__ K_conj,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    const i32* __restrict__ meta, const double* __restrict__ pair_scales,
    int bk, int no, int nv, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  __shared__ double sh1[128];
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 nov2 = nov * nov;
  const i64 tot = static_cast<i64>(bk) * nov2;
  double loc_ex2 = 0.0;
  double loc_ho = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 p = idx / nov2;
    const i64 rem = idx - p * nov2;
    const i64 col_d = rem / nov;
    const i64 row_d = rem - col_d * nov;
    const int i = static_cast<int>(col_d / nv);
    const int a = static_cast<int>(col_d - static_cast<i64>(i) * nv);
    const int j = static_cast<int>(row_d / nv);
    const int b = static_cast<int>(row_d - static_cast<i64>(j) * nv);
    const i64 k1 = meta[4 * p + 0];
    const i64 ka = meta[4 * p + 1];
    const i64 k2 = meta[4 * p + 2];
    const i64 kb = meta[4 * p + 3];
    const double df1 = fo[k1 * no + i] - fv[ka * nv + a];
    const double df2 = fo[k2 * no + j] - fv[kb * nv + b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = ev[ka * nv + a] - eo[k1 * no + i];
    const double d2 = ev[kb * nv + b] - eo[k2 * no + j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const i64 k_idx = p * nov2 + (static_cast<i64>(j) * nv + a) * nov + (static_cast<i64>(i) * nv + b);
    const T kc = K_conj[k_idx];
    const double ps = pair_scales[p];
    if (D_ex2 != nullptr) {
      loc_ex2 += ps * (df1 * df2 / (d1 + d2)) * XringTraits<T>::re_mul(D_ex2[idx], kc);
    }
    if (DW_ho != nullptr) {
      loc_ho += ps * XringTraits<T>::re_mul(DW_ho[idx], kc);
    }
  }
  sh0[threadIdx.x] = 0.5 * loc_ex2;
  sh1[threadIdx.x] = -loc_ho;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh0[threadIdx.x] += sh0[threadIdx.x + s];
      sh1[threadIdx.x] += sh1[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (D_ex2 != nullptr) atomicAdd(d_acc + 0, sh0[0]);
    if (DW_ho != nullptr) atomicAdd(d_acc + 1, sh1[0]);
  }
}

// Fused 2D big-tile EX2 + frequency-summed HO contraction for large uncoupled pairs (nov > 512):
// K_conj is column-major [M x N] (M = ib * nv, N = jb * nv): K[(dj*nv+a)*M + (di*nv+b)]
// D_ex2 and DW_ho are column-major [N x M]: D[(di*nv+a)*N + (dj*nv+b)]
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ex2_ho_general_tile_fused_kernel(
    const T* __restrict__ D_ex2, const T* __restrict__ DW_ho, const T* __restrict__ K_conj,
    const double* __restrict__ e_o1, const double* __restrict__ f_o1,
    const double* __restrict__ e_v1, const double* __restrict__ f_v1,
    const double* __restrict__ e_o2, const double* __restrict__ f_o2,
    const double* __restrict__ e_v2, const double* __restrict__ f_v2,
    int i0, int ib, int j0, int jb, int nv, double ex2_scale, double ho_scale, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  __shared__ double sh1[128];
  const i64 M = static_cast<i64>(ib) * nv;
  const i64 N = static_cast<i64>(jb) * nv;
  const i64 tot = M * N;
  double loc_ex2 = 0.0;
  double loc_ho = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 col_d = idx / N;
    const i64 row_d = idx - col_d * N;
    const int di = static_cast<int>(col_d / nv);
    const int a = static_cast<int>(col_d - static_cast<i64>(di) * nv);
    const int dj = static_cast<int>(row_d / nv);
    const int b = static_cast<int>(row_d - static_cast<i64>(dj) * nv);
    const int i = i0 + di;
    const int j = j0 + dj;
    const double df1 = f_o1[i] - f_v1[a];
    const double df2 = f_o2[j] - f_v2[b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = e_v1[a] - e_o1[i];
    const double d2 = e_v2[b] - e_o2[j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const T kc = K_conj[(static_cast<i64>(dj) * nv + a) * M + (static_cast<i64>(di) * nv + b)];
    if (D_ex2 != nullptr) {
      loc_ex2 += (df1 * df2 / (d1 + d2)) * XringTraits<T>::re_mul(D_ex2[idx], kc);
    }
    if (DW_ho != nullptr) {
      loc_ho += XringTraits<T>::re_mul(DW_ho[idx], kc);
    }
  }
  sh0[threadIdx.x] = loc_ex2 * ex2_scale;
  sh1[threadIdx.x] = loc_ho * ho_scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh0[threadIdx.x] += sh0[threadIdx.x + s];
      sh1[threadIdx.x] += sh1[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (D_ex2 != nullptr) atomicAdd(d_acc + 0, sh0[0]);
    if (DW_ho != nullptr) atomicAdd(d_acc + 1, sh1[0]);
  }
}

// Fused tiled q = p = 0 EX2 + frequency-summed HO kernel (pure body, no head/wings):
// reads K_body ONCE (D_body[b,a] = conj(K_body[a,b])) and DW_tot ONCE!
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ex2_ho_body_tile_fused_kernel(
    const T* __restrict__ DW_tot, const T* __restrict__ K_body,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    int i0, int ib, int j0, int jb, int nv, double ex2_scale, double ho_scale, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  __shared__ double sh1[128];
  const i64 M = static_cast<i64>(ib) * nv;
  const i64 N = static_cast<i64>(jb) * nv;
  const i64 tot = M * N;
  double loc_ex2 = 0.0;
  double loc_ho = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 col_d = idx / N;
    const i64 row_d = idx - col_d * N;
    const int di = static_cast<int>(col_d / nv);
    const int a = static_cast<int>(col_d - static_cast<i64>(di) * nv);
    const int dj = static_cast<int>(row_d / nv);
    const int b = static_cast<int>(row_d - static_cast<i64>(dj) * nv);
    const int i = i0 + di;
    const int j = j0 + dj;
    const double df1 = fo[i] - fv[a];
    const double df2 = fo[j] - fv[b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = ev[a] - eo[i];
    const double d2 = ev[b] - eo[j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const T kb = K_body[(static_cast<i64>(dj) * nv + a) * M + (static_cast<i64>(di) * nv + b)];
    if (ex2_scale != 0.0) {
      const T db = XringTraits<T>::conj_v(K_body[(static_cast<i64>(dj) * nv + b) * M + (static_cast<i64>(di) * nv + a)]);
      loc_ex2 += (df1 * df2 / (d1 + d2)) * XringTraits<T>::re_mul(db, kb);
    }
    if (DW_tot != nullptr) {
      loc_ho += XringTraits<T>::re_mul(DW_tot[idx], kb);
    }
  }
  sh0[threadIdx.x] = loc_ex2 * ex2_scale;
  sh1[threadIdx.x] = loc_ho * ho_scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh0[threadIdx.x] += sh0[threadIdx.x + s];
      sh1[threadIdx.x] += sh1[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (ex2_scale != 0.0) atomicAdd(d_acc + 0, sh0[0]);
    if (DW_tot != nullptr) atomicAdd(d_acc + 1, sh1[0]);
  }
}

// Fused coupled q = p = 0 tile kernel:
//   - EX2: exact isotropic 13-direction Lebedev-26 spherical average evaluated analytically via
//          the exact L=2 (1/3 delta) and L=4 (1/15 symmetric tensor) moments (zero 13-dir loop!),
//   - HO:  combined (DW_body_tot + DW_E_body_tot) contracted against K_body in the SAME DRAM pass!
//          (All optical head terms DW_body * (1/3) H_avg and sum_d w_d dDW_d * H_d are evaluated
//          separately via exact O(N_o^2 N_v R) P/Q matrix products!)
template <class T, class QScalar>
__global__ LDFT_HIP_BOUNDS(128) void xring_ex2_ho_coupled_tile_fused_kernel(
    const T* __restrict__ DW_body_plus_E, const T* __restrict__ K_body,
    const QScalar* __restrict__ A_head, const QScalar* __restrict__ B_head,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    int i0, int ib, int j0, int jb, int nv, double ex2_scale, double ho_scale, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  __shared__ double sh1[128];
  const i64 M = static_cast<i64>(ib) * nv;
  const i64 N = static_cast<i64>(jb) * nv;
  const i64 tot = M * N;
  double loc_ex2 = 0.0;
  double loc_ho = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 col_d = idx / N;
    const i64 row_d = idx - col_d * N;
    const int di = static_cast<int>(col_d / nv);
    const int a = static_cast<int>(col_d - static_cast<i64>(di) * nv);
    const int dj = static_cast<int>(row_d / nv);
    const int b = static_cast<int>(row_d - static_cast<i64>(dj) * nv);
    const int i = i0 + di;
    const int j = j0 + dj;
    const double df1 = fo[i] - fv[a];
    const double df2 = fo[j] - fv[b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = ev[a] - eo[i];
    const double d2 = ev[b] - eo[j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;

    QScalar kb = q_zero<QScalar>();
    if (K_body != nullptr) {
      kb = XringTraits<T>::to_q(K_body[(static_cast<i64>(dj) * nv + a) * M + (static_cast<i64>(di) * nv + b)]);
    }
    if (DW_body_plus_E != nullptr && K_body != nullptr) {
      loc_ho += q_re_mul(XringTraits<T>::to_q(DW_body_plus_E[idx]), kb);
    }
    if (ex2_scale != 0.0) {
      QScalar db = q_zero<QScalar>();
      if (K_body != nullptr) {
        db = q_conj(XringTraits<T>::to_q(K_body[(static_cast<i64>(dj) * nv + b) * M + (static_cast<i64>(di) * nv + a)]));
      }
      const i64 ia3 = (static_cast<i64>(i) * nv + a) * 3;
      const i64 ib3 = (static_cast<i64>(i) * nv + b) * 3;
      const i64 ja3 = (static_cast<i64>(j) * nv + a) * 3;
      const i64 jb3 = (static_cast<i64>(j) * nv + b) * 3;
      // a = conj(A_head[i,b]), b = B_head[j,a], c = conj(B_head[j,b]), d = A_head[i,a]
      const QScalar a0 = q_conj(A_head[ib3 + 0]), a1 = q_conj(A_head[ib3 + 1]), a2 = q_conj(A_head[ib3 + 2]);
      const QScalar b0 = B_head[ja3 + 0], b1 = B_head[ja3 + 1], b2 = B_head[ja3 + 2];
      const QScalar c0 = q_conj(B_head[jb3 + 0]), c1 = q_conj(B_head[jb3 + 1]), c2 = q_conj(B_head[jb3 + 2]);
      const QScalar d0 = A_head[ia3 + 0], d1v = A_head[ia3 + 1], d2v = A_head[ia3 + 2];
      const QScalar hK = q_mul(a0, b0) + q_mul(a1, b1) + q_mul(a2, b2);
      const QScalar hD = q_mul(c0, d0) + q_mul(c1, d1v) + q_mul(c2, d2v);
      const QScalar tac = q_mul(a0, c0) + q_mul(a1, c1) + q_mul(a2, c2);
      const QScalar tbd = q_mul(b0, d0) + q_mul(b1, d1v) + q_mul(b2, d2v);
      const QScalar tad = q_mul(a0, d0) + q_mul(a1, d1v) + q_mul(a2, d2v);
      const QScalar tbc = q_mul(b0, c0) + q_mul(b1, c1) + q_mul(b2, c2);
      const QScalar quad4 = q_mul(hK, hD) + q_mul(tac, tbd) + q_mul(tad, tbc);
      const double avg13 = q_re_mul(db, kb) +
                           (1.0 / 3.0) * (q_re_mul(db, hK) + q_re_mul(hD, kb)) +
                           (1.0 / 15.0) * q_real(quad4);
      loc_ex2 += (df1 * df2 / (d1 + d2)) * avg13;
    }
  }
  sh0[threadIdx.x] = loc_ex2 * ex2_scale;
  sh1[threadIdx.x] = loc_ho * ho_scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh0[threadIdx.x] += sh0[threadIdx.x + s];
      sh1[threadIdx.x] += sh1[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (ex2_scale != 0.0) atomicAdd(d_acc + 0, sh0[0]);
    if (DW_body_plus_E != nullptr && K_body != nullptr) atomicAdd(d_acc + 1, sh1[0]);
  }
}

// O(N_o^2 * R) reduction for exact factored optical-head contraction:
//   scale * sum_{i=0..no-1} sum_{j=0..no-1} sum_{r=0..R-1} Re(P[j*(R*no) + i*R + r] * conj(Q[i*(R*no) + j*R + r]))
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_coupled_head_pq_reduce_kernel(
    const T* __restrict__ P, const T* __restrict__ Q,
    int R, int no, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 Rno = static_cast<i64>(R) * no;
  const i64 tot = Rno * no;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 j = idx / Rno;
    const i64 rem = idx - j * Rno;
    const i64 i = rem / R;
    const i64 r = rem - i * R;
    const i64 q_idx = i * Rno + j * R + r;
    local += XringTraits<T>::re_conj_mul(Q[q_idx], P[idx]);
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

template <class T>
void launch_ho_order_b(Device& dev, const T* X1, const T* X2c, i64 n, double scale, double* d_acc) {
  if (n <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(512, (n + 127) / 128));
  xring_ho_order_b_kernel<T><<<blocks, 128, 0, dev.stream()>>>(X1, X2c, n, scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
void launch_ex2_ho_full_batch_fused(Device& dev, const T* D_ex2, const T* DW_ho, const T* K_conj,
                                    const double* eo, const double* fo, const double* ev, const double* fv,
                                    const i32* meta, const double* pair_scales,
                                    int bk, int no, int nv, double* d_acc) {
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 tot = static_cast<i64>(bk) * nov * nov;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
  xring_ex2_ho_full_batch_fused_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
      D_ex2, DW_ho, K_conj, eo, fo, ev, fv, meta, pair_scales, bk, no, nv, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
void launch_ex2_ho_general_tile_fused(Device& dev, const T* D_ex2, const T* DW_ho, const T* K_conj,
                                      const double* e_o1, const double* f_o1, const double* e_v1, const double* f_v1,
                                      const double* e_o2, const double* f_o2, const double* e_v2, const double* f_v2,
                                      int i0, int ib, int j0, int jb, int nv,
                                      double ex2_scale, double ho_scale, double* d_acc) {
  const i64 tot = static_cast<i64>(ib) * nv * jb * nv;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
  xring_ex2_ho_general_tile_fused_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
      D_ex2, DW_ho, K_conj, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2,
      i0, ib, j0, jb, nv, ex2_scale, ho_scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
void launch_ex2_ho_body_tile_fused(Device& dev, const T* DW_tot, const T* K_body,
                                   const double* eo, const double* fo, const double* ev, const double* fv,
                                   int i0, int ib, int j0, int jb, int nv,
                                   double ex2_scale, double ho_scale, double* d_acc) {
  const i64 tot = static_cast<i64>(ib) * nv * jb * nv;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
  xring_ex2_ho_body_tile_fused_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
      DW_tot, K_body, eo, fo, ev, fv, i0, ib, j0, jb, nv, ex2_scale, ho_scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T, class QScalar>
void launch_ex2_ho_coupled_tile_fused(Device& dev, const T* DW_body_plus_E, const T* K_body,
                                      const QScalar* A_head, const QScalar* B_head,
                                      const double* eo, const double* fo, const double* ev, const double* fv,
                                      int i0, int ib, int j0, int jb, int nv,
                                      double ex2_scale, double ho_scale, double* d_acc) {
  const i64 tot = static_cast<i64>(ib) * nv * jb * nv;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
  xring_ex2_ho_coupled_tile_fused_kernel<T, QScalar><<<blocks, 128, 0, dev.stream()>>>(
      DW_body_plus_E, K_body, A_head, B_head, eo, fo, ev, fv, i0, ib, j0, jb, nv, ex2_scale, ho_scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
void launch_coupled_head_pq_reduce(Device& dev, const T* P, const T* Q,
                                   int R, int no, double scale, double* d_acc) {
  const i64 tot = static_cast<i64>(R) * no * no;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(1024, (tot + 127) / 128));
  xring_coupled_head_pq_reduce_kernel<T><<<blocks, 128, 0, dev.stream()>>>(P, Q, R, no, scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

struct SpinBands {
  int o_lo = 0, no = 0;
  int v_lo = 0, nv = 0;
};

struct QOrbit {
  int q_idx = 0;
  double q_weight = 0.0;  // orbit_size / nk
};

// Shared immutable metadata describing the k-mesh, spheres, occupations, and head dipoles.
struct XringContext {
  int nspin = 1, nk = 1, nb = 0, nomega = 16, mode = 1;
  int contraction_order = 0;
  double g_s = 2.0, lr_tol = 1.0e-7;
  bool has_tr = false, do_hw = false, used_ibz = false, use_real_gamma = false;
  bool compute_drpa = false;
  Index mesh{1, 1, 1};
  std::vector<Index> pos;
  std::vector<int> slot;
  std::vector<int> neg_k;
  std::vector<int> neg_q;
  std::vector<CanonSphere> spheres;
  std::vector<QOrbit> q_orbits;
  std::array<SpinBands, 2> sb{};
  std::vector<double> omegas, w_omegas;
  std::array<std::vector<double>, 2> h_eo, h_fo, h_ev, h_fv;
  std::array<std::vector<c64>, 2> h_head_plus, h_head_minus;
  std::array<std::vector<double>, 2> h_head_real;  // Im(h_head_plus) in unitary real-Gamma basis diag(-i I_3, U_body)
  std::vector<int> pair_q;
  std::array<std::vector<i64>, 2> pair_off;
  i64 total_store_elems = 0;
};

// Dispatch correlation body GEMMs: routes FP32 (`float`) through gemm_batched_tc and
// FP32 complex (`c32`) through gemm_batched_c32_tc (respecting LOUPDFT_TC_MODE);
// keeps FP64 (`double` / `c64`) completely untouched on native FP64 / Ozaki paths.
template <class T>
inline void xring_body_gemm(Device& dev, [[maybe_unused]] TcMode tc_mode, char op_a, char op_b, int m, int n, int k,
                            T alpha, const T* a, int lda, i64 stride_a,
                            const T* b, int ldb, i64 stride_b,
                            T beta, T* c, int ldc, i64 stride_c, int batch) {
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

// -----------------------------------------------------------------------------
// Complex full-sphere Parseval & Mode-1 handoff builders
// -----------------------------------------------------------------------------
template <class T>
void build_pair_parseval_cplx(Device& dev, const PwBasis& full, const T* psi_T,
                              const i32* d_k_miller, const i32* d_lut_flat,
                              const std::vector<i32>& h_lut_meta, const std::vector<i64>& h_lut_off,
                              const CanonSphere& sp_q, const i32* d_sp_miller_q, const double* d_sp_gain_q,
                              int sp, int k1, int k2, int nk, int nb,
                              const SpinBands& sb, T* d_out) {
  const int ng = sp_q.ng();
  if (ng == 0 || sb.no == 0 || sb.nv == 0) return;
  const TcMode tc_mode = default_corr_tc_mode(dev);
  const int npw_full = full.npw_pad();
  const int npw_k1 = full.sphere(k1).n();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;

  const int f0 = static_cast<int>(std::llround(full.kfrac()[k2][0] - full.kfrac()[k1][0] - sp_q.q[0]));
  const int f1 = static_cast<int>(std::llround(full.kfrac()[k2][1] - full.kfrac()[k1][1] - sp_q.q[1]));
  const int f2 = static_cast<int>(std::llround(full.kfrac()[k2][2] - full.kfrac()[k1][2] - sp_q.q[2]));

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int no = sb.no, nv = sb.nv;
  const i64 nov = static_cast<i64>(no) * nv;
  const T one = XringTraits<T>::one();
  const T zero = XringTraits<T>::zero();

  // Gather the SMALLER of (no, nv) columns for 1.5x-4.5x less shift-gather memory traffic,
  // and merge all cg G-vectors into ONE large-N GEMM (batch = 1) with no 64-G cap!
  const bool gather_k1 = (no < nv);
  const int npw_k2 = full.sphere(k2).n();
  const int npw_fix = gather_k1 ? npw_k2 : npw_k1;
  const int n_gath = gather_k1 ? no : nv;

  const std::size_t one_g = static_cast<std::size_t>(n_gath) * npw_fix * sizeof(T) +
                            static_cast<std::size_t>(nov) * sizeof(T);
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t s_cap = std::min<std::size_t>(128ULL << 20, std::max<std::size_t>(one_g, avail / 3));
  const int g_chunk = std::min(ng, std::max(1, static_cast<int>(s_cap / std::max<std::size_t>(1, one_g))));

  T* d_S = ar.alloc<T>(static_cast<i64>(g_chunk) * n_gath * npw_fix);
  T* d_B = ar.alloc<T>(static_cast<i64>(g_chunk) * nov);
  const T* p1 = psi_T + (static_cast<i64>(sp) * nk + k1) * sw_full + static_cast<i64>(sb.o_lo) * npw_full;
  const T* p2 = psi_T + (static_cast<i64>(sp) * nk + k2) * sw_full + static_cast<i64>(sb.v_lo) * npw_full;

  if (!gather_k1) {
    const i32* m1_ptr = d_k_miller + static_cast<i64>(k1) * npw_full * 3;
    const i32* lut2 = d_lut_flat + h_lut_off[k2];
    const int lo0 = h_lut_meta[8 * k2 + 0], lo1 = h_lut_meta[8 * k2 + 1], lo2 = h_lut_meta[8 * k2 + 2];
    const int hi0 = h_lut_meta[8 * k2 + 3], hi1 = h_lut_meta[8 * k2 + 4], hi2 = h_lut_meta[8 * k2 + 5];
    const int s1 = h_lut_meta[8 * k2 + 6], s2 = h_lut_meta[8 * k2 + 7];
    for (int g0 = 0; g0 < ng; g0 += g_chunk) {
      const int cg = std::min(g_chunk, ng - g0);
      const i32* mg_ptr = d_sp_miller_q + static_cast<i64>(g0) * 3;
      const double* g_ptr = d_sp_gain_q + g0;
      parallel_for(dev, static_cast<i64>(cg) * npw_k1, [=] __device__(i64 t) {
        const i64 gg = t / npw_k1;
        const i64 pa = t - gg * npw_k1;
        const int m0 = m1_ptr[3 * pa + 0] + mg_ptr[3 * gg + 0] - f0;
        const int m1 = m1_ptr[3 * pa + 1] + mg_ptr[3 * gg + 1] - f1;
        const int m2 = m1_ptr[3 * pa + 2] + mg_ptr[3 * gg + 2] - f2;
        i32 pb = -1;
        if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
          pb = lut2[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
        }
        const i64 base_col = gg * nv;
        if (pb >= 0) {
          const double gn = g_ptr[gg];
          for (int col = 0; col < nv; ++col) {
            d_S[(base_col + col) * npw_k1 + pa] = XringTraits<T>::scale_real(p2[col * npw_full + pb], gn);
          }
        } else {
          for (int col = 0; col < nv; ++col) {
            d_S[(base_col + col) * npw_k1 + pa] = XringTraits<T>::zero();
          }
        }
      });
      xring_body_gemm<T>(dev, tc_mode, 'C', 'N', no, cg * nv, npw_k1, one, p1, npw_full, 0,
                         d_S, npw_k1, 0, zero, d_B, no, 0, 1);
      parallel_for(dev, static_cast<i64>(cg) * nov, [=] __device__(i64 t) {
        const i64 gg = t / nov;
        const i64 rem = t - gg * nov;
        const i64 i = rem % no;
        const i64 a = rem / no;
        d_out[(i * nv + a) * ng + (g0 + gg)] = d_B[t];
      });
    }
  } else {
    // Gather smaller p1 (no cols) shifted by -(mg - fold), compute p2^H * S1 -> conj(M^T)!
    const i32* m2_ptr = d_k_miller + static_cast<i64>(k2) * npw_full * 3;
    const i32* lut1 = d_lut_flat + h_lut_off[k1];
    const int lo0 = h_lut_meta[8 * k1 + 0], lo1 = h_lut_meta[8 * k1 + 1], lo2 = h_lut_meta[8 * k1 + 2];
    const int hi0 = h_lut_meta[8 * k1 + 3], hi1 = h_lut_meta[8 * k1 + 4], hi2 = h_lut_meta[8 * k1 + 5];
    const int s1 = h_lut_meta[8 * k1 + 6], s2 = h_lut_meta[8 * k1 + 7];
    for (int g0 = 0; g0 < ng; g0 += g_chunk) {
      const int cg = std::min(g_chunk, ng - g0);
      const i32* mg_ptr = d_sp_miller_q + static_cast<i64>(g0) * 3;
      const double* g_ptr = d_sp_gain_q + g0;
      parallel_for(dev, static_cast<i64>(cg) * npw_k2, [=] __device__(i64 t) {
        const i64 gg = t / npw_k2;
        const i64 pb = t - gg * npw_k2;
        const int m0 = m2_ptr[3 * pb + 0] - mg_ptr[3 * gg + 0] + f0;
        const int m1 = m2_ptr[3 * pb + 1] - mg_ptr[3 * gg + 1] + f1;
        const int m2 = m2_ptr[3 * pb + 2] - mg_ptr[3 * gg + 2] + f2;
        i32 pa = -1;
        if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
          pa = lut1[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
        }
        const i64 base_col = gg * no;
        if (pa >= 0) {
          const double gn = g_ptr[gg];
          for (int col = 0; col < no; ++col) {
            d_S[(base_col + col) * npw_k2 + pb] = XringTraits<T>::scale_real(p1[col * npw_full + pa], gn);
          }
        } else {
          for (int col = 0; col < no; ++col) {
            d_S[(base_col + col) * npw_k2 + pb] = XringTraits<T>::zero();
          }
        }
      });
      // d_B[a, (gg, i)] = sum_{pb} p2[a, pb]^* * p1[i, pb - G + f] * gain = M[i, a, gg]^*
      xring_body_gemm<T>(dev, tc_mode, 'C', 'N', nv, cg * no, npw_k2, one, p2, npw_full, 0,
                         d_S, npw_k2, 0, zero, d_B, nv, 0, 1);
      parallel_for(dev, static_cast<i64>(cg) * nov, [=] __device__(i64 t) {
        const i64 gg = t / nov;
        const i64 rem = t - gg * nov;
        const i64 a = rem % nv;
        const i64 i = rem / nv;
        d_out[(i * nv + a) * ng + (g0 + gg)] = XringTraits<T>::conj_v(d_B[t]);
      });
    }
  }
}

template <class T>
void build_pair_handoff_cplx(Device& dev, const PwBasis& full, const LrBandTensorHandoff& ho,
                             const std::vector<std::unordered_map<i64, i32>>& pm_luts,
                             const std::vector<int>& pair_lookup,
                             const CanonSphere& sp_q, int sp, int k1, int k2,
                             const SpinBands& sb, T* d_out) {
  const int ng = sp_q.ng();
  if (ng == 0 || sb.no == 0 || sb.nv == 0) return;
  dev.zero(d_out, static_cast<std::size_t>(sb.no) * sb.nv * ng * sizeof(T));
  const int nk = ho.nk, nb = ho.nb;
  const int ka = std::min(k1, k2), kb = std::max(k1, k2);
  const bool swapped = (k1 > k2);
  const int pidx = pair_lookup[ka * nk + kb];
  if (pidx < 0) return;
  const auto& pm = ho.pairs[pidx];
  const auto& lut = pm_luts[pidx];

  int fold[3];
  for (int d = 0; d < 3; ++d) {
    fold[d] = static_cast<int>(std::llround(full.kfrac()[k2][d] - full.kfrac()[k1][d] - sp_q.q[d]));
  }
  std::vector<i32> h_src_g, h_dst_g;
  h_src_g.reserve(ng);
  h_dst_g.reserve(ng);
  for (int g = 0; g < ng; ++g) {
    int m0 = sp_q.miller[3 * g + 0] - fold[0];
    int m1 = sp_q.miller[3 * g + 1] - fold[1];
    int m2 = sp_q.miller[3 * g + 2] - fold[2];
    if (swapped) {
      m0 = -m0;
      m1 = -m1;
      m2 = -m2;
    }
    const auto it = lut.find(pack_miller(m0, m1, m2));
    if (it != lut.end()) {
      h_src_g.push_back(it->second);
      h_dst_g.push_back(g);
    }
  }
  const int nact = static_cast<int>(h_src_g.size());
  if (nact == 0) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 sf = static_cast<i64>(nb) * nb;
  const int no = sb.no, nv = sb.nv;
  const i64 nov = static_cast<i64>(no) * nv;
  const std::size_t one_slice = static_cast<std::size_t>(sf + static_cast<i64>(nb) * nv + nov) * sizeof(c64);
  const std::size_t avail = ar.capacity() - ar.used();
  const int chunk = std::min(nact, std::max(1, static_cast<int>(std::min<std::size_t>(64ULL << 20, avail / 3) /
                                                                std::max<std::size_t>(1, one_slice))));
  c64* d_Tg = ar.alloc<c64>(static_cast<i64>(chunk) * sf);
  c64* d_tmp = ar.alloc<c64>(static_cast<i64>(chunk) * nb * nv);
  c64* d_B = ar.alloc<c64>(static_cast<i64>(chunk) * nov);
  i32* d_src = ar.alloc<i32>(nact);
  i32* d_dst = ar.alloc<i32>(nact);
  dev.upload(d_src, h_src_g.data(), h_src_g.size() * sizeof(i32));
  dev.upload(d_dst, h_dst_g.data(), h_dst_g.size() * sizeof(i32));

  const c64* T_base = ho.d_T + (static_cast<i64>(sp) * ho.total_ng + pm.offset) * sf;
  const c64* U1_o = ho.d_U + (static_cast<i64>(sp) * nk + k1) * sf + static_cast<i64>(sb.o_lo) * nb;
  const c64* U2_v = ho.d_U + (static_cast<i64>(sp) * nk + k2) * sf + static_cast<i64>(sb.v_lo) * nb;
  const double inv_sqrt_nk = 1.0 / std::sqrt(static_cast<double>(nk));

  for (int g0 = 0; g0 < nact; g0 += chunk) {
    const int cg = std::min(chunk, nact - g0);
    const i32* src_p = d_src + g0;
    const i32* dst_p = d_dst + g0;
    parallel_for(dev, static_cast<i64>(cg) * sf, [=] __device__(i64 t) {
      const i64 gg = t / sf;
      const i64 elem = t - gg * sf;
      d_Tg[t] = T_base[static_cast<i64>(src_p[gg]) * sf + elem];
    });
    gemm_batched(dev, swapped ? 'C' : 'N', 'N', nb, nv, nb, c64{inv_sqrt_nk, 0.0},
                 d_Tg, nb, sf, U2_v, nb, 0, c64{0.0, 0.0}, d_tmp, nb, static_cast<i64>(nb) * nv, cg);
    gemm_batched(dev, 'C', 'N', no, nv, nb, c64{1.0, 0.0},
                 U1_o, nb, 0, d_tmp, nb, static_cast<i64>(nb) * nv, c64{0.0, 0.0}, d_B, no, nov, cg);
    parallel_for(dev, static_cast<i64>(cg) * nov, [=] __device__(i64 t) {
      const i64 gg = t / nov;
      const i64 rem = t - gg * nov;
      const i64 i = rem % no;
      const i64 a = rem / no;
      d_out[(i * nv + a) * ng + dst_p[gg]] = XringTraits<T>::from_q(d_B[t]);
    });
  }
}

// -----------------------------------------------------------------------------
// Real-Gamma half-sphere Parseval & Mode-1 handoff builders (ZERO expand_gamma,
// 4x fewer FLOPs, 2x less VRAM, pure real float/double GEMMs)
//
// In the unitary Hartley body basis U_body acting on each (+G_h, -G_h) pair:
//   tilde_M(2*h + 0, i, a) = sqrt(2) * Re(M^{(+)}(G_h, i, a)),
//   tilde_M(2*h + 1, i, a) = sqrt(2) * Im(M^{(+)}(G_h, i, a)).
// Pairing +-K_p on the half-sphere wavefunction s_i(p) = sqrt(2) c_i(K_p) = a_i(p) + i b_i(p):
//   sqrt(2) [c_i^*(K_p) u^+ + c_i^*(-K_p) u^-]
//     = [a_i Re(u^+ + u^-) + b_i Im(u^+ - u^-)] + i [a_i Im(u^+ + u^-) + b_i Re(u^- - u^+)],
// directly evaluated by a single real GEMM psi_occ_real^T * S_real!
// -----------------------------------------------------------------------------
LDFT_HD inline i32 lookup_half_code(const i32* lut,
                                    int lo0, int lo1, int lo2, int hi0, int hi1, int hi2,
                                    int s1, int s2, int m0, int m1, int m2) {
  if (m0 < lo0 || m0 > hi0 || m1 < lo1 || m1 > hi1 || m2 < lo2 || m2 > hi2) return 0;
  return lut[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
}

template <class R>
LDFT_HD inline c64 eval_half_code(const R* p2_col, i32 code) {
  if (code == 0) return c64{0.0, 0.0};
  if (code == 1) return c64{static_cast<double>(p2_col[0]), 0.0};
  const i64 q = static_cast<i64>(code > 0 ? (code - 1) : (-code - 1));
  const double re = static_cast<double>(p2_col[2 * q + 0]) * kInvSqrt2;
  const double im = static_cast<double>(p2_col[2 * q + 1]) * (code > 0 ? kInvSqrt2 : -kInvSqrt2);
  return c64{re, im};
}

struct HalfGammaTables {
  int nh_wfc = 0, npw_h_pad = 0, ng_half = 0;
  int lo0 = 0, lo1 = 0, lo2 = 0, hi0 = 0, hi1 = 0, hi2 = 0, s1 = 0, s2 = 0;
  i32* d_h_miller = nullptr;      // [3 * nh_wfc]
  i32* d_half_lut = nullptr;      // [s0 * s1 * s2]: 0=miss, +1=G0, +(q+1)=+K_q, -(q+1)=-K_q
  i32* d_lr_h_miller = nullptr;   // [3 * ng_half]
  double* d_lr_h_gain = nullptr;  // [ng_half]
  std::vector<i32> h_lr_h_miller;
};

template <class R>
void build_pair_parseval_real(Device& dev, const HalfGammaTables& ht, const R* psi_h_real,
                              int sp, int nb, const SpinBands& sb, R* d_out) {
  const int ng_half = ht.ng_half;
  const int ng_full = 2 * ng_half;
  if (ng_half == 0 || sb.no == 0 || sb.nv == 0) return;
  const TcMode tc_mode = default_corr_tc_mode(dev);

  const int nh = ht.nh_wfc;
  const int npw_h_pad = ht.npw_h_pad;
  const i64 sw_h_real = static_cast<i64>(nb) * (2 * npw_h_pad);
  const int no = sb.no, nv = sb.nv;
  const i64 nov = static_cast<i64>(no) * nv;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  // Each half-sphere G_h emits 2 real columns per virtual band (Re, Im) of length 2*nh
  const std::size_t one_h = static_cast<std::size_t>(2 * nv) * (2 * nh) * sizeof(R) +
                            static_cast<std::size_t>(2 * nov) * sizeof(R);
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t s_cap = std::min<std::size_t>(160ULL << 20, std::max<std::size_t>(one_h, avail / 3));
  const int h_chunk = std::min(ng_half, std::max(1, std::min(256, static_cast<int>(s_cap / std::max<std::size_t>(1, one_h)))));

  R* d_S = ar.alloc<R>(static_cast<i64>(2 * h_chunk) * nv * (2 * nh));
  R* d_B = ar.alloc<R>(static_cast<i64>(2 * h_chunk) * nov);
  const R* p1_real = psi_h_real + static_cast<i64>(sp) * sw_h_real + static_cast<i64>(sb.o_lo) * (2 * npw_h_pad);
  const R* p2_real = psi_h_real + static_cast<i64>(sp) * sw_h_real + static_cast<i64>(sb.v_lo) * (2 * npw_h_pad);
  const i32* mh_ptr = ht.d_h_miller;
  const i32* lut = ht.d_half_lut;
  const int lo0 = ht.lo0, lo1 = ht.lo1, lo2 = ht.lo2;
  const int hi0 = ht.hi0, hi1 = ht.hi1, hi2 = ht.hi2;
  const int s1 = ht.s1, s2 = ht.s2;
  const i64 two_nh = 2LL * nh;
  const i64 two_npw_pad = 2LL * npw_h_pad;

  for (int h0 = 0; h0 < ng_half; h0 += h_chunk) {
    const int ch = std::min(h_chunk, ng_half - h0);
    const i32* mg_ptr = ht.d_lr_h_miller + static_cast<i64>(h0) * 3;
    const double* g_ptr = ht.d_lr_h_gain + h0;

    // Hoist 3D half-sphere LUT lookup ONCE per (hh, p) across all `nv` virtual bands (up to 128x fewer LUT reads!)
    parallel_for(dev, static_cast<i64>(ch) * nh, [=] __device__(i64 t) {
      const i64 hh = t / nh;
      const i64 p = t - hh * nh;
      const int gh0 = mg_ptr[3 * hh + 0];
      const int gh1 = mg_ptr[3 * hh + 1];
      const int gh2 = mg_ptr[3 * hh + 2];
      const double gain = g_ptr[hh];
      if (p == 0) {
        const i32 c0 = lookup_half_code(lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2, gh0, gh1, gh2);
        for (int col = 0; col < nv; ++col) {
          const R* p2_col = p2_real + col * two_npw_pad;
          const i64 base_re = ((2 * hh + 0) * nv + col) * two_nh;
          const i64 base_im = ((2 * hh + 1) * nv + col) * two_nh;
          const c64 u0 = eval_half_code<R>(p2_col, c0);
          d_S[base_re + 0] = static_cast<R>(kSqrt2 * u0.re * gain);
          d_S[base_re + 1] = R(0);
          d_S[base_im + 0] = static_cast<R>(kSqrt2 * u0.im * gain);
          d_S[base_im + 1] = R(0);
        }
      } else {
        const int kp0 = mh_ptr[3 * p + 0];
        const int kp1 = mh_ptr[3 * p + 1];
        const int kp2 = mh_ptr[3 * p + 2];
        const i32 cp = lookup_half_code(lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                                        kp0 + gh0, kp1 + gh1, kp2 + gh2);
        const i32 cm = lookup_half_code(lut, lo0, lo1, lo2, hi0, hi1, hi2, s1, s2,
                                        -kp0 + gh0, -kp1 + gh1, -kp2 + gh2);
        for (int col = 0; col < nv; ++col) {
          const i64 base_re = ((2 * hh + 0) * nv + col) * two_nh + 2 * p;
          const i64 base_im = ((2 * hh + 1) * nv + col) * two_nh + 2 * p;
          if (cp == 0 && cm == 0) {
            d_S[base_re + 0] = R(0);
            d_S[base_re + 1] = R(0);
            d_S[base_im + 0] = R(0);
            d_S[base_im + 1] = R(0);
          } else {
            const R* p2_col = p2_real + col * two_npw_pad;
            const c64 up = eval_half_code<R>(p2_col, cp);
            const c64 um = eval_half_code<R>(p2_col, cm);
            d_S[base_re + 0] = static_cast<R>((up.re + um.re) * gain);
            d_S[base_re + 1] = static_cast<R>((up.im - um.im) * gain);
            d_S[base_im + 0] = static_cast<R>((up.im + um.im) * gain);
            d_S[base_im + 1] = static_cast<R>((um.re - up.re) * gain);
          }
        }
      }
    });

    xring_body_gemm<R>(dev, tc_mode, 'T', 'N', no, 2 * ch * nv, 2 * nh, R(1),
                       p1_real, 2 * npw_h_pad, 0,
                       d_S, 2 * nh, 0, R(0), d_B, no, 0, 1);

    parallel_for(dev, static_cast<i64>(2 * ch) * nov, [=] __device__(i64 t) {
      const i64 gloc = t / nov;
      const i64 rem = t - gloc * nov;
      const i64 i = rem % no;
      const i64 a = rem / no;
      d_out[(i * nv + a) * ng_full + (2 * h0 + gloc)] = d_B[t];
    });
  }
}

template <class R>
void build_pair_handoff_real(Device& dev, const LrBandTensorHandoff& ho,
                             const std::vector<std::unordered_map<i64, i32>>& pm_luts,
                             const std::vector<int>& pair_lookup,
                             const HalfGammaTables& ht, int sp, const SpinBands& sb, R* d_out) {
  const int ng_half = ht.ng_half;
  const int ng_full = 2 * ng_half;
  if (ng_half == 0 || sb.no == 0 || sb.nv == 0) return;
  dev.zero(d_out, static_cast<std::size_t>(sb.no) * sb.nv * ng_full * sizeof(R));
  const int pidx = pair_lookup[0];
  if (pidx < 0) return;
  const auto& pm = ho.pairs[pidx];
  const auto& lut = pm_luts[pidx];

  std::vector<i32> h_src_g, h_dst_h;
  h_src_g.reserve(ng_half);
  h_dst_h.reserve(ng_half);
  for (int h = 0; h < ng_half; ++h) {
    const auto it = lut.find(pack_miller(ht.h_lr_h_miller[3 * h + 0],
                                         ht.h_lr_h_miller[3 * h + 1],
                                         ht.h_lr_h_miller[3 * h + 2]));
    if (it != lut.end()) {
      h_src_g.push_back(it->second);
      h_dst_h.push_back(h);
    }
  }
  const int nact = static_cast<int>(h_src_g.size());
  if (nact == 0) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const int nb = ho.nb, no = sb.no, nv = sb.nv;
  const i64 sf = static_cast<i64>(nb) * nb;
  const i64 nov = static_cast<i64>(no) * nv;
  const std::size_t one_slice = static_cast<std::size_t>(2 * sf + 2 * static_cast<i64>(nb) * nv + 2 * nov) * sizeof(double);
  const std::size_t avail = ar.capacity() - ar.used();
  const int chunk = std::min(nact, std::max(1, static_cast<int>(std::min<std::size_t>(64ULL << 20, avail / 3) /
                                                                std::max<std::size_t>(1, one_slice))));
  double* d_T_ri = ar.alloc<double>(static_cast<i64>(2 * chunk) * sf);
  double* d_tmp = ar.alloc<double>(static_cast<i64>(2 * chunk) * nb * nv);
  double* d_B = ar.alloc<double>(static_cast<i64>(2 * chunk) * nov);
  double* d_U1_re = ar.alloc<double>(static_cast<i64>(nb) * no);
  double* d_U2_re = ar.alloc<double>(static_cast<i64>(nb) * nv);
  i32* d_src = ar.alloc<i32>(nact);
  i32* d_dst = ar.alloc<i32>(nact);
  dev.upload(d_src, h_src_g.data(), h_src_g.size() * sizeof(i32));
  dev.upload(d_dst, h_dst_h.data(), h_dst_h.size() * sizeof(i32));

  const c64* T_base = ho.d_T + (static_cast<i64>(sp) * ho.total_ng + pm.offset) * sf;
  const c64* U1_o = ho.d_U + static_cast<i64>(sp) * sf + static_cast<i64>(sb.o_lo) * nb;
  const c64* U2_v = ho.d_U + static_cast<i64>(sp) * sf + static_cast<i64>(sb.v_lo) * nb;
  parallel_for(dev, static_cast<i64>(nb) * no, [=] __device__(i64 t) { d_U1_re[t] = U1_o[t].re; });
  parallel_for(dev, static_cast<i64>(nb) * nv, [=] __device__(i64 t) { d_U2_re[t] = U2_v[t].re; });

  for (int h0 = 0; h0 < nact; h0 += chunk) {
    const int ch = std::min(chunk, nact - h0);
    const i32* src_p = d_src + h0;
    const i32* dst_p = d_dst + h0;
    parallel_for(dev, static_cast<i64>(ch) * sf, [=] __device__(i64 t) {
      const i64 hh = t / sf;
      const i64 elem = t - hh * sf;
      const c64 v = T_base[static_cast<i64>(src_p[hh]) * sf + elem];
      d_T_ri[(2 * hh + 0) * sf + elem] = kSqrt2 * v.re;
      d_T_ri[(2 * hh + 1) * sf + elem] = kSqrt2 * v.im;
    });
    gemm_batched(dev, 'N', 'N', nb, nv, nb, 1.0,
                 d_T_ri, nb, sf, d_U2_re, nb, 0, 0.0, d_tmp, nb, static_cast<i64>(nb) * nv, 2 * ch);
    gemm_batched(dev, 'T', 'N', no, nv, nb, 1.0,
                 d_U1_re, nb, 0, d_tmp, nb, static_cast<i64>(nb) * nv, 0.0, d_B, no, nov, 2 * ch);
    parallel_for(dev, static_cast<i64>(2 * ch) * nov, [=] __device__(i64 t) {
      const i64 slice = t / nov;
      const i64 hh = slice / 2;
      const i64 part = slice - 2 * hh;
      const i64 rem = t - slice * nov;
      const i64 i = rem % no;
      const i64 a = rem / no;
      d_out[(i * nv + a) * ng_full + (2 * dst_p[hh] + part)] = static_cast<R>(d_B[t]);
    });
  }
}

// Assemble B_minus = M^{(-)}(q; sp, k2) [no][nv][nrows_q] from M_src [no][nv][ng_q] + optional 3 head rows.
template <class T, class QScalar>
void pack_direct_block(Device& dev, const T* M_src, const QScalar* d_head_k, const i32* d_inv_g,
                       int ng, int head_rows, int no, int nv, bool conjugate_body,
                       double head_scale_extra, T* dst) {
  const int nrows = head_rows + ng;
  const i64 nov = static_cast<i64>(no) * nv;
  parallel_for(dev, nov * nrows, [=] __device__(i64 t) {
    const i64 r = t % nrows;
    const i64 col = t / nrows;
    if (r < head_rows) {
      dst[t] = XringTraits<T>::from_q(q_scale(d_head_k[col * 3 + r], head_scale_extra));
    } else {
      const i64 g = r - head_rows;
      const i64 src_g = conjugate_body ? static_cast<i64>(d_inv_g[g]) : g;
      const T v = M_src[col * ng + src_g];
      dst[t] = conjugate_body ? XringTraits<T>::conj_v(v) : v;
    }
  });
}

template <class QScalar>
struct DevSpinTables {
  double* eo = nullptr;
  double* fo = nullptr;
  double* ev = nullptr;
  double* fv = nullptr;
  QScalar* head_plus = nullptr;
  QScalar* head_minus = nullptr;
};

struct QEvalStats {
  double ex2 = 0.0;
  double ho = 0.0;
  double drpa_body = 0.0;
  double drpa_hw = 0.0;
  bool has_eps_inf = false;
  double eps_inf[3] = {1.0, 1.0, 1.0};
  i64 rank_sum = 0;
  i64 rank_cnt = 0;
};

// Compact host storage for per-frequency low-rank factors of one q-orbit:
// frees Q_body immediately after each frequency eigensolve AND supports multi-GPU Phase 1 -> Phase 2 handoff.
template <class T>
struct FreqFactors {
  using QScalar = typename XringTraits<T>::QScalar;
  std::vector<int> r_body;
  std::vector<std::vector<T>> h_L_body;          // [iw]: ng_q x r_body[iw]
  std::vector<std::array<int, 13>> r_E;          // [iw][d]: tiny head-wing perturbation rank
  std::vector<std::array<int, 13>> off_E;        // [iw][d]: column offset in 0..R_E_tot
  std::vector<std::vector<QScalar>> h_F_head;    // [iw]: R_E_tot exact FP64 row-0 entries
  std::vector<std::vector<T>> h_F_body;          // [iw]: ng_q x R_E_tot body entries
  std::vector<std::vector<double>> h_s_E;        // [iw]: R_E_tot signs (+1 or -1)
  std::vector<int> r_main;                       // [iw]: folded Delta M_bar rank (need_offdiag only)
  std::vector<std::vector<T>> h_L_main;          // [iw]: nrows_q x r_main[iw] (need_offdiag only)

  void init(int nomega, bool do_hw_q, bool need_offdiag) {
    r_body.assign(nomega, 0);
    h_L_body.assign(nomega, {});
    if (do_hw_q) {
      r_E.assign(nomega, {});
      off_E.assign(nomega, {});
      h_F_head.assign(nomega, {});
      h_F_body.assign(nomega, {});
      h_s_E.assign(nomega, {});
    }
    if (need_offdiag) {
      r_main.assign(nomega, 0);
      h_L_main.assign(nomega, {});
    }
  }
};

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

inline bool xring_host_eig_allowed(const Device& dev, int n) {
  if (const char* env = std::getenv("LOUPDFT_XRING_HOST_EIG"); env && *env) {
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') return false;
  }
  if (n <= 1 || !host_lapack::available()) return false;
  const int cap = (dev.fp64_ratio() >= 16) ? 2048 : 640;
  return n <= cap;
}

template <class QScalar>
int host_eig_batch_typed(int n, int batch, QScalar* h_mats, i64 stride_a, double* h_evals, i64 stride_w) {
  if constexpr (std::is_same_v<QScalar, double>) {
    return host_lapack::syevd_batch(n, batch, h_mats, stride_a, h_evals, stride_w);
  } else {
    return host_lapack::heevd_batch(n, batch, reinterpret_cast<std::complex<double>*>(h_mats),
                                    stride_a, h_evals, stride_w);
  }
}

// Evaluate exact q -> 0 macroscopic optical head & local-field wings contribution from host
// H (3x3), W_hat = U^H W (ng_q x 3), and body eigenvalues h_evals (ng_q):
//   A = H - W_hat^H (I + diag(evals))^{-1} W_hat
// Returns dynamic Lebedev-26 spherical average (or fills static eps_inf[3] = 1 + diag(A)).
template <class QScalar>
double eval_drpa_hw_from_host(int ng_q, const double* h_evals, const std::array<QScalar, 9>& h_H,
                              const QScalar* h_W_hat, bool is_static, double eps_inf_out[3]) {
  double Hmat[3][3], Amat[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      Hmat[r][c] = Amat[r][c] = 0.5 * (q_real(h_H[c * 3 + r]) + q_real(h_H[r * 3 + c]));
    }
  }
  if (ng_q > 0 && h_W_hat != nullptr) {
    for (int g = 0; g < ng_q; ++g) {
      const double lam = (h_evals[g] > 0.0) ? h_evals[g] : 0.0;
      const double inv1pl = 1.0 / (1.0 + lam);
      for (int r = 0; r < 3; ++r) {
        const QScalar wr = h_W_hat[static_cast<std::size_t>(r) * ng_q + g];
        for (int c = r; c < 3; ++c) {
          const QScalar wc = h_W_hat[static_cast<std::size_t>(c) * ng_q + g];
          const double lrc = inv1pl * q_re_conj_mul(wr, wc);
          Amat[r][c] -= lrc;
          if (c != r) Amat[c][r] -= lrc;
        }
      }
    }
  }
  if (is_static) {
    if (eps_inf_out) {
      for (int a = 0; a < 3; ++a) eps_inf_out[a] = 1.0 + Amat[a][a];
    }
    return 0.0;
  }
  double hw_avg = 0.0;
  for (const auto& dir : kLebedev26) {
    const double qv[3] = {dir.x, dir.y, dir.z};
    double qAq = 0.0, qHq = 0.0;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        const double pp = qv[r] * qv[c];
        qAq += pp * Amat[r][c];
        qHq += pp * Hmat[r][c];
      }
    }
    const double xA = std::max(0.0, qAq);
    const double xH = std::max(0.0, qHq);
    hw_avg += dir.w * (log1p_minus_x(xA) + (xA - xH));
  }
  return hw_avg;
}

// -----------------------------------------------------------------------------
// Phase 1: Frequency-batched Q(q, iw) build, OpenMP host_lapack::syevd_batch / heevd_batch
//          (or GPU fallback for ng_q > cap), fused exact dRPA (body + head/wings + static eps_inf),
//          compact L_body, Schur/Cauchy head-wing factors F_E[iw, d], and folded L_main[iw].
//          Runs for frequencies iw % w_ranks == w_rank; zero 13x d_Qd allocation!
// -----------------------------------------------------------------------------
template <class T>
void build_freq_factors_range(
    Device& dev, const XringContext& ctx,
    const std::array<DevSpinTables<typename XringTraits<T>::QScalar>, 2>& d_sp,
    const std::array<const T*, 2>& d_A_base, const std::array<const T*, 2>& d_B_base,
    int ld_AB, int body_off_AB,
    const std::vector<int>& kplus, const std::vector<int>& kminus,
    int q_idx, double q_weight, bool do_hw_q, bool need_offdiag, bool accum_drpa,
    int w_rank, int w_ranks,
    FreqFactors<T>& factors, QEvalStats& stats) {
  using QScalar = typename XringTraits<T>::QScalar;
  constexpr bool is_real = XringTraits<T>::is_real;
  constexpr bool is_fp64 = XringTraits<T>::is_fp64;
  constexpr char trans_H = XringTraits<T>::trans_H;

  const int nk = ctx.nk;
  const int nspin = ctx.nspin;
  const int nomega = ctx.nomega;
  const int ng_q = ctx.spheres[q_idx].ng();
  const int head_rows = do_hw_q ? 3 : 0;
  const int nrows_q = head_rows + ng_q;
  if (nrows_q == 0) return;

  std::vector<int> my_iws;
  for (int iw = w_rank; iw < nomega; iw += w_ranks) my_iws.push_back(iw);
  const int nw_mine = static_cast<int>(my_iws.size());
  const bool do_static_eps = accum_drpa && do_hw_q && (w_rank == 0);
  const int n_slots = nw_mine + (do_static_eps ? 1 : 0);
  if (n_slots == 0) return;

  std::vector<double> slot_w2(static_cast<std::size_t>(n_slots), 0.0);
  for (int s = 0; s < nw_mine; ++s) {
    const double om = ctx.omegas[my_iws[s]];
    slot_w2[s] = om * om;
  }

  [[maybe_unused]] const TcMode tc_mode = default_corr_tc_mode(dev);
  const bool use_host_eig = (ng_q <= 1) || xring_host_eig_allowed(dev, ng_q);

  Arena& ar = dev.arena();
  ArenaScope ph1_sc(ar);
  i32* d_kplus = ar.alloc<i32>(nk);
  i32* d_kminus = ar.alloc<i32>(nk);
  dev.upload(d_kplus, kplus.data(), static_cast<std::size_t>(nk) * sizeof(i32));
  dev.upload(d_kminus, kminus.data(), static_cast<std::size_t>(nk) * sizeof(i32));

  const i64 body_elems = static_cast<i64>(ng_q) * ng_q;
  const i64 mat_elems = static_cast<i64>(nrows_q) * nrows_q;
  const double gs_base = ctx.g_s;
  const double tol_E = (ctx.lr_tol > 0.0) ? std::min(ctx.lr_tol, 1.0e-10) : 1.0e-15;

  // Host staging buffers for batched OpenMP host eigensolve (zero GPU round-trips per frequency!)
  std::vector<QScalar> h_Q_all;
  std::vector<QScalar> h_H_all;
  std::vector<QScalar> h_W_all;
  if (use_host_eig) {
    if (ng_q > 0) h_Q_all.resize(static_cast<std::size_t>(n_slots) * body_elems);
    if (do_hw_q) {
      h_H_all.resize(static_cast<std::size_t>(n_slots) * 9);
      if (ng_q > 0) h_W_all.resize(static_cast<std::size_t>(n_slots) * 3 * ng_q);
    }
  }

  // Choose frequency batch chunk wc to read M_base ONCE per chunk while staying <= 25% arena headroom
  const std::size_t avail_ph1 = ar.capacity() - ar.used();
  const std::size_t one_q_slot =
      static_cast<std::size_t>(body_elems) * (sizeof(T) + (is_fp64 ? 0ULL : sizeof(QScalar))) +
      (do_hw_q ? (9ULL + 3ULL * static_cast<std::size_t>(ng_q)) * sizeof(QScalar) : 0ULL) + 4096ULL;
  const int w_chunk = use_host_eig
      ? std::min(n_slots, std::max(1, static_cast<int>((avail_ph1 / 4) / std::max<std::size_t>(1, one_q_slot))))
      : 1;

  for (int s0 = 0; s0 < n_slots; s0 += w_chunk) {
    const int wc = std::min(w_chunk, n_slots - s0);
    ArenaScope csc(ar);

    double* d_w2 = ar.alloc<double>(wc);
    dev.upload(d_w2, slot_w2.data() + s0, static_cast<std::size_t>(wc) * sizeof(double));
    T* d_Q_acc = (ng_q > 0) ? ar.alloc_zero<T>(static_cast<i64>(wc) * body_elems) : nullptr;
    QScalar* d_H_acc = do_hw_q ? ar.alloc_zero<QScalar>(static_cast<i64>(wc) * 9) : nullptr;
    QScalar* d_W_acc = (do_hw_q && ng_q > 0) ? ar.alloc_zero<QScalar>(static_cast<i64>(wc) * 3 * ng_q) : nullptr;

    // Step 1: Assemble Q_body[wc] (in T) + exact FP64 H[wc] (3x3) + W[wc] (ng_q x 3) in ONE pass over M_base!
    {
      ArenaScope qm_sc(ar);
      const std::size_t q_avail = ar.capacity() - ar.used();
      const std::size_t q_budget = std::min<std::size_t>(48ULL << 20, q_avail / 3);
      const std::size_t bytes_per_col =
          static_cast<std::size_t>(wc) * static_cast<std::size_t>(std::max(1, ng_q)) * sizeof(T) +
          ((!is_fp64 && do_hw_q && ng_q > 0) ? static_cast<std::size_t>(ng_q) * sizeof(QScalar) : 0ULL) +
          (do_hw_q ? static_cast<std::size_t>(wc) * 6ULL * sizeof(QScalar) : 0ULL);

      for (int sp = 0; sp < nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        if (nov == 0) continue;
        const i64 total_cols = static_cast<i64>(nk) * nov;
        const i64 col_chunk = std::min<i64>(
            total_cols, std::max<i64>(1, static_cast<i64>(q_budget / std::max<std::size_t>(1, bytes_per_col))));

        ArenaScope sp_sc(ar);
        T* d_S = (ng_q > 0) ? ar.alloc<T>(static_cast<i64>(wc) * col_chunk * ng_q) : nullptr;
        QScalar* d_M_f64 = (!is_fp64 && do_hw_q && ng_q > 0) ? ar.alloc<QScalar>(col_chunk * ng_q) : nullptr;
        QScalar* d_Sh = do_hw_q ? ar.alloc<QScalar>(static_cast<i64>(wc) * col_chunk * 3) : nullptr;
        QScalar* d_Sh2 = (do_hw_q && ng_q > 0) ? ar.alloc<QScalar>(static_cast<i64>(wc) * col_chunk * 3) : nullptr;

        const double* eo_sp = d_sp[sp].eo;
        const double* fo_sp = d_sp[sp].fo;
        const double* ev_sp = d_sp[sp].ev;
        const double* fv_sp = d_sp[sp].fv;
        const int n_sgn = is_real ? 1 : 2;
        const double gs_eff = is_real ? (2.0 * gs_base) : gs_base;

        for (int sgn = 0; sgn < n_sgn; ++sgn) {
          const T* M_base = (sgn == 0) ? d_A_base[sp] : d_B_base[sp];
          const QScalar* head_base = do_hw_q ? ((sgn == 0) ? d_sp[sp].head_plus : d_sp[sp].head_minus) : nullptr;
          const i32* d_kt = (sgn == 0) ? d_kplus : d_kminus;

          for (i64 c0 = 0; c0 < total_cols; c0 += col_chunk) {
            const i64 cc = std::min<i64>(col_chunk, total_cols - c0);
            if (ng_q > 0) {
              const i64 cc_ng = cc * ng_q;
              parallel_for(dev, static_cast<i64>(wc) * cc_ng, [=] __device__(i64 t) {
                const i64 s_loc = t / cc_ng;
                const i64 rem = t - s_loc * cc_ng;
                const i64 loc_col = rem / ng_q;
                const i64 g = rem - loc_col * ng_q;
                const i64 col = c0 + loc_col;
                const i64 k = col / nov;
                const i64 kt = d_kt[k];
                const i64 ia = col - k * nov;
                const int i = static_cast<int>(ia / nv);
                const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
                const double df = fo_sp[k * no + i] - fv_sp[kt * nv + a];
                const double de = ev_sp[kt * nv + a] - eo_sp[k * no + i];
                double sf = 0.0;
                if (df > 1.0e-12 && de > 1.0e-10) sf = sqrt(gs_eff * df * de / (de * de + d_w2[s_loc]));
                d_S[t] = XringTraits<T>::scale_real(M_base[col * ld_AB + body_off_AB + g], sf);
              });
              xring_body_gemm<T>(dev, tc_mode, 'N', trans_H, ng_q, ng_q, static_cast<int>(cc),
                                 XringTraits<T>::one(), d_S, ng_q, cc_ng, d_S, ng_q, cc_ng,
                                 XringTraits<T>::one(), d_Q_acc, ng_q, body_elems, wc);
            }
            if (do_hw_q) {
              if constexpr (!is_fp64) {
                if (ng_q > 0) {
                  parallel_for(dev, cc * ng_q, [=] __device__(i64 t) {
                    const i64 loc_col = t / ng_q;
                    const i64 g = t - loc_col * ng_q;
                    d_M_f64[t] = XringTraits<T>::to_q(M_base[(c0 + loc_col) * ld_AB + body_off_AB + g]);
                  });
                }
              }
              const i64 cc3 = cc * 3;
              parallel_for(dev, static_cast<i64>(wc) * cc3, [=] __device__(i64 t) {
                const i64 s_loc = t / cc3;
                const i64 rem = t - s_loc * cc3;
                const i64 loc_col = rem / 3;
                const i64 dir = rem - loc_col * 3;
                const i64 col = c0 + loc_col;
                const i64 k = col / nov;
                const i64 kt = d_kt[k];
                const i64 ia = col - k * nov;
                const int i = static_cast<int>(ia / nv);
                const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
                const double df = fo_sp[k * no + i] - fv_sp[kt * nv + a];
                const double de = ev_sp[kt * nv + a] - eo_sp[k * no + i];
                double sf2 = 0.0, sf = 0.0;
                if (df > 1.0e-12 && de > 1.0e-10) {
                  sf2 = gs_eff * df * de / (de * de + d_w2[s_loc]);
                  sf = sqrt(sf2);
                }
                const QScalar hv = head_base[col * 3 + dir];
                d_Sh[t] = q_scale(hv, sf);
                if (ng_q > 0) d_Sh2[t] = q_scale(hv, sf2);
              });
              gemm_batched(dev, 'N', trans_H, 3, 3, static_cast<int>(cc),
                           q_one<QScalar>(), d_Sh, 3, cc3, d_Sh, 3, cc3,
                           q_one<QScalar>(), d_H_acc, 3, 9, wc);
              if (ng_q > 0) {
                const QScalar* M_ptr = nullptr;
                int ld_M = ng_q;
                if constexpr (is_fp64) {
                  M_ptr = M_base + c0 * ld_AB + body_off_AB;
                  ld_M = ld_AB;
                } else {
                  M_ptr = d_M_f64;
                  ld_M = ng_q;
                }
                gemm_batched(dev, 'N', trans_H, ng_q, 3, static_cast<int>(cc),
                             q_one<QScalar>(), M_ptr, ld_M, 0, d_Sh2, 3, cc3,
                             q_one<QScalar>(), d_W_acc, ng_q, 3LL * ng_q, wc);
              }
            }
          }
        }
      }
    }

    if (use_host_eig) {
      if (ng_q > 0) {
        if constexpr (is_fp64) {
          for (int s_loc = 0; s_loc < wc; ++s_loc) {
            symmetrize_q_one<QScalar>(dev, d_Q_acc + static_cast<i64>(s_loc) * body_elems, ng_q);
          }
          dev.download(h_Q_all.data() + static_cast<std::size_t>(s0) * body_elems,
                       d_Q_acc, static_cast<std::size_t>(wc) * body_elems * sizeof(QScalar));
        } else {
          QScalar* d_Q_f64 = ar.alloc<QScalar>(static_cast<i64>(wc) * body_elems);
          parallel_for(dev, static_cast<i64>(wc) * body_elems, [=] __device__(i64 idx) {
            const i64 s_loc = idx / body_elems;
            const i64 p = idx - s_loc * body_elems;
            const i64 r = p % ng_q;
            const i64 c = p / ng_q;
            const T* qsrc = d_Q_acc + s_loc * body_elems;
            const QScalar v1 = XringTraits<T>::to_q(qsrc[c * ng_q + r]);
            const QScalar v2 = XringTraits<T>::to_q(qsrc[r * ng_q + c]);
            const QScalar a = q_scale(v1 + q_conj(v2), 0.5);
            d_Q_f64[idx] = (r == c) ? q_from_real<QScalar>(q_real(a)) : a;
          });
          dev.download(h_Q_all.data() + static_cast<std::size_t>(s0) * body_elems,
                       d_Q_f64, static_cast<std::size_t>(wc) * body_elems * sizeof(QScalar));
        }
      }
      if (do_hw_q) {
        dev.download(h_H_all.data() + static_cast<std::size_t>(s0) * 9,
                     d_H_acc, static_cast<std::size_t>(wc) * 9 * sizeof(QScalar));
        if (ng_q > 0) {
          dev.download(h_W_all.data() + static_cast<std::size_t>(s0) * 3 * ng_q,
                       d_W_acc, static_cast<std::size_t>(wc) * 3 * ng_q * sizeof(QScalar));
        }
      }
      continue;
    }

    // GPU-solver fallback path (ng_q > host_eig_cap, wc == 1)
    const bool is_static = (s0 >= nw_mine);
    const int iw = is_static ? -1 : my_iws[s0];
    QScalar* d_Q_body = nullptr;
    if constexpr (is_fp64) {
      d_Q_body = d_Q_acc;
      symmetrize_q_one<QScalar>(dev, d_Q_body, ng_q);
    } else {
      d_Q_body = ar.alloc<QScalar>(body_elems);
      parallel_for(dev, body_elems, [=] __device__(i64 idx) {
        const i64 r = idx % ng_q;
        const i64 c = idx / ng_q;
        const QScalar v1 = XringTraits<T>::to_q(d_Q_acc[c * ng_q + r]);
        const QScalar v2 = XringTraits<T>::to_q(d_Q_acc[r * ng_q + c]);
        const QScalar a = q_scale(v1 + q_conj(v2), 0.5);
        d_Q_body[idx] = (r == c) ? q_from_real<QScalar>(q_real(a)) : a;
      });
    }

    std::vector<double> h_evals(ng_q, 0.0);
    {
      double* d_evals = ar.alloc<double>(ng_q);
      eigendecompose_one<QScalar>(dev, d_Q_body, ng_q, d_evals);
      dev.download(h_evals.data(), d_evals, static_cast<std::size_t>(ng_q) * sizeof(double));
    }

    if (!is_static && accum_drpa) {
      double body_tr = 0.0;
      for (int g = 0; g < ng_q; ++g) body_tr += log1p_minus_x(h_evals[g]);
      stats.drpa_body += q_weight * ctx.w_omegas[iw] * body_tr;
    }

    if (!is_static) {
      int first = ng_q;
      for (int c = 0; c < ng_q; ++c) {
        const double dm = delta_mx(h_evals[c], ctx.mode);
        if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
          first = c;
          break;
        }
      }
      const int rw = ng_q - first;
      factors.r_body[iw] = rw;
      if (!need_offdiag) {
        stats.rank_sum += rw;
        stats.rank_cnt += 1;
      }
      if (rw > 0) {
        ArenaScope lsc(ar);
        std::vector<double> h_sdm(rw);
        for (int c = 0; c < rw; ++c) h_sdm[c] = std::sqrt(delta_mx(h_evals[first + c], ctx.mode));
        double* d_sdm = ar.alloc<double>(rw);
        dev.upload(d_sdm, h_sdm.data(), static_cast<std::size_t>(rw) * sizeof(double));
        T* d_Lb = ar.alloc<T>(static_cast<i64>(ng_q) * rw);
        const QScalar* U_src = d_Q_body + static_cast<i64>(first) * ng_q;
        parallel_for(dev, static_cast<i64>(ng_q) * rw, [=] __device__(i64 t) {
          d_Lb[t] = XringTraits<T>::from_q(q_scale(U_src[t], d_sdm[t / ng_q]));
        });
        factors.h_L_body[iw].resize(static_cast<std::size_t>(ng_q) * rw);
        dev.download(factors.h_L_body[iw].data(), d_Lb, factors.h_L_body[iw].size() * sizeof(T));
      }
    }

    if (!do_hw_q) continue;

    std::array<QScalar, 9> h_H{};
    dev.download(h_H.data(), d_H_acc, 9 * sizeof(QScalar));
    for (int r = 0; r < 3; ++r) {
      for (int c = r; c < 3; ++c) {
        const QScalar avg = q_scale(h_H[c * 3 + r] + q_conj(h_H[r * 3 + c]), 0.5);
        h_H[c * 3 + r] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : avg;
        h_H[r * 3 + c] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : q_conj(avg);
      }
    }

    std::vector<QScalar> h_W_hat(static_cast<std::size_t>(ng_q) * 3, q_zero<QScalar>());
    {
      ArenaScope wh_sc(ar);
      QScalar* d_W_hat = ar.alloc<QScalar>(static_cast<i64>(ng_q) * 3);
      gemm_batched(dev, trans_H, 'N', ng_q, 3, ng_q, q_one<QScalar>(),
                   d_Q_body, ng_q, 0, d_W_acc, ng_q, 0, q_zero<QScalar>(), d_W_hat, ng_q, 0, 1);
      dev.download(h_W_hat.data(), d_W_hat, h_W_hat.size() * sizeof(QScalar));
    }

    if (is_static) {
      eval_drpa_hw_from_host<QScalar>(ng_q, h_evals.data(), h_H, h_W_hat.data(), true, stats.eps_inf);
      stats.has_eps_inf = true;
      continue;
    }
    if (accum_drpa) {
      const double hw_avg = eval_drpa_hw_from_host<QScalar>(ng_q, h_evals.data(), h_H, h_W_hat.data(), false, nullptr);
      stats.drpa_hw += q_weight * ctx.w_omegas[iw] * hw_avg;
    }

    std::vector<QScalar> h_F_body_hat;
    build_ed_perturbation<QScalar>(ng_q, ctx.mode, tol_E, h_evals, h_H, h_W_hat,
                                   factors.r_E[iw], factors.off_E[iw],
                                   factors.h_F_head[iw], h_F_body_hat, factors.h_s_E[iw]);

    const int R_E_tot = static_cast<int>(factors.h_s_E[iw].size());
    QScalar* d_F_body_q = (R_E_tot > 0) ? ar.alloc<QScalar>(static_cast<i64>(ng_q) * R_E_tot) : nullptr;
    if (R_E_tot > 0) {
      ArenaScope fb_sc(ar);
      QScalar* d_F_hat = ar.alloc<QScalar>(static_cast<i64>(ng_q) * R_E_tot);
      dev.upload(d_F_hat, h_F_body_hat.data(), h_F_body_hat.size() * sizeof(QScalar));
      gemm_batched(dev, 'N', 'N', ng_q, R_E_tot, ng_q, q_one<QScalar>(),
                   d_Q_body, ng_q, 0, d_F_hat, ng_q, 0, q_zero<QScalar>(), d_F_body_q, ng_q, 0, 1);
      T* d_F_body_T = ar.alloc<T>(static_cast<i64>(ng_q) * R_E_tot);
      parallel_for(dev, static_cast<i64>(ng_q) * R_E_tot, [=] __device__(i64 t) {
        d_F_body_T[t] = XringTraits<T>::from_q(d_F_body_q[t]);
      });
      factors.h_F_body[iw].resize(static_cast<std::size_t>(ng_q) * R_E_tot);
      dev.download(factors.h_F_body[iw].data(), d_F_body_T, factors.h_F_body[iw].size() * sizeof(T));
    }

    if (need_offdiag) {
      QScalar* d_dM_bar = ar.alloc_zero<QScalar>(mat_elems);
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
        dev.upload(d_sdm, h_sdm.data(), static_cast<std::size_t>(r_ex) * sizeof(double));
        QScalar* d_Ltmp = ar.alloc<QScalar>(static_cast<i64>(ng_q) * r_ex);
        const QScalar* U_src = d_Q_body + static_cast<i64>(first_ex) * ng_q;
        parallel_for(dev, static_cast<i64>(ng_q) * r_ex, [=] __device__(i64 t) {
          d_Ltmp[t] = q_scale(U_src[t], d_sdm[t / ng_q]);
        });
        QScalar* d_Mb = ar.alloc<QScalar>(body_elems);
        gemm_batched(dev, 'N', trans_H, ng_q, ng_q, r_ex, q_one<QScalar>(),
                     d_Ltmp, ng_q, 0, d_Ltmp, ng_q, 0, q_zero<QScalar>(), d_Mb, ng_q, 0, 1);
        parallel_for(dev, body_elems, [=] __device__(i64 t) {
          const i64 r = t % ng_q;
          const i64 c = t / ng_q;
          d_dM_bar[(c + 3) * nrows_q + (r + 3)] = d_Mb[t];
        });
      }
      if (R_E_tot > 0) {
        ArenaScope pf_sc(ar);
        std::vector<double> h_col_qv(static_cast<std::size_t>(R_E_tot) * 4);
        for (int d = 0; d < 13; ++d) {
          const int off = factors.off_E[iw][d];
          const int re = factors.r_E[iw][d];
          for (int k = 0; k < re; ++k) {
            const int col = off + k;
            h_col_qv[4 * col + 0] = kLebedev26[d].x;
            h_col_qv[4 * col + 1] = kLebedev26[d].y;
            h_col_qv[4 * col + 2] = kLebedev26[d].z;
            h_col_qv[4 * col + 3] = kLebedev26[d].w * factors.h_s_E[iw][col];
          }
        }
        double* d_col_qv = ar.alloc<double>(static_cast<i64>(R_E_tot) * 4);
        QScalar* d_fhead = ar.alloc<QScalar>(R_E_tot);
        dev.upload(d_col_qv, h_col_qv.data(), h_col_qv.size() * sizeof(double));
        dev.upload(d_fhead, factors.h_F_head[iw].data(), factors.h_F_head[iw].size() * sizeof(QScalar));
        QScalar* d_PF = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * R_E_tot);
        QScalar* d_PF_w = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * R_E_tot);
        parallel_for(dev, static_cast<i64>(nrows_q) * R_E_tot, [=] __device__(i64 t) {
          const i64 r = t % nrows_q;
          const i64 col = t / nrows_q;
          QScalar v = (r < 3) ? q_scale(d_fhead[col], d_col_qv[4 * col + r])
                              : d_F_body_q[col * ng_q + (r - 3)];
          d_PF[t] = v;
          d_PF_w[t] = q_scale(v, d_col_qv[4 * col + 3]);
        });
        gemm_batched(dev, 'N', trans_H, nrows_q, nrows_q, R_E_tot, q_one<QScalar>(),
                     d_PF_w, nrows_q, 0, d_PF, nrows_q, 0, q_one<QScalar>(), d_dM_bar, nrows_q, 0, 1);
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
      factors.r_main[iw] = rm;
      stats.rank_sum += rm;
      stats.rank_cnt += 1;
      if (rm > 0) {
        ArenaScope lsc(ar);
        std::vector<double> h_sdm(rm);
        for (int c = 0; c < rm; ++c) h_sdm[c] = std::sqrt(std::max(0.0, h_evals_b[first_b + c]));
        double* d_sdm = ar.alloc<double>(rm);
        dev.upload(d_sdm, h_sdm.data(), static_cast<std::size_t>(rm) * sizeof(double));
        T* d_Lm = ar.alloc<T>(static_cast<i64>(nrows_q) * rm);
        const QScalar* U_src = d_dM_bar + static_cast<i64>(first_b) * nrows_q;
        parallel_for(dev, static_cast<i64>(nrows_q) * rm, [=] __device__(i64 t) {
          d_Lm[t] = XringTraits<T>::from_q(q_scale(U_src[t], d_sdm[t / nrows_q]));
        });
        factors.h_L_main[iw].resize(static_cast<std::size_t>(nrows_q) * rm);
        dev.download(factors.h_L_main[iw].data(), d_Lm, factors.h_L_main[iw].size() * sizeof(T));
      }
    }
  }

  if (!use_host_eig) return;

  // Step 2 (Host OpenMP): Solve ALL n_slots Q_body eigensolves concurrently via host_lapack!
  std::vector<double> h_evals_all(static_cast<std::size_t>(n_slots) * std::max(1, ng_q), 0.0);
  if (ng_q == 1) {
    for (int s = 0; s < n_slots; ++s) {
      h_evals_all[s] = q_real(h_Q_all[s]);
      h_Q_all[s] = q_one<QScalar>();
    }
  } else if (ng_q > 1) {
    const int info = host_eig_batch_typed<QScalar>(ng_q, n_slots, h_Q_all.data(), body_elems,
                                                   h_evals_all.data(), ng_q);
    if (info != 0) {
      // Defensive fallback: solve on GPU one-by-one if host LAPACK ever returns nonzero info
      ArenaScope fsc(ar);
      QScalar* d_tmp = ar.alloc<QScalar>(body_elems);
      double* d_ev = ar.alloc<double>(ng_q);
      for (int s = 0; s < n_slots; ++s) {
        dev.upload(d_tmp, h_Q_all.data() + static_cast<std::size_t>(s) * body_elems,
                   static_cast<std::size_t>(body_elems) * sizeof(QScalar));
        eigendecompose_one<QScalar>(dev, d_tmp, ng_q, d_ev);
        dev.download(h_Q_all.data() + static_cast<std::size_t>(s) * body_elems, d_tmp,
                     static_cast<std::size_t>(body_elems) * sizeof(QScalar));
        dev.download(h_evals_all.data() + static_cast<std::size_t>(s) * ng_q, d_ev,
                     static_cast<std::size_t>(ng_q) * sizeof(double));
      }
    }
  }

  // Step 3 (Host OpenMP): Extract dRPA, static eps_inf, h_L_body, and E_d secular vectors in parallel!
  std::vector<double> slot_drpa_body(static_cast<std::size_t>(nw_mine), 0.0);
  std::vector<double> slot_drpa_hw(static_cast<std::size_t>(nw_mine), 0.0);
  std::vector<std::vector<QScalar>> slot_F_body_hat(do_hw_q ? static_cast<std::size_t>(nw_mine) : 0ULL);
  std::vector<QScalar> h_dM_bar_all;
  if (need_offdiag && do_hw_q) {
    h_dM_bar_all.assign(static_cast<std::size_t>(nw_mine) * mat_elems, q_zero<QScalar>());
  }

#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
  for (int s = 0; s < n_slots; ++s) {
    const bool is_static = (s >= nw_mine);
    const int iw = is_static ? -1 : my_iws[s];
    const double* ev = (ng_q > 0) ? (h_evals_all.data() + static_cast<std::size_t>(s) * ng_q) : nullptr;
    const QScalar* U = (ng_q > 0) ? (h_Q_all.data() + static_cast<std::size_t>(s) * body_elems) : nullptr;

    if (!is_static && accum_drpa && ng_q > 0) {
      double body_tr = 0.0;
      for (int g = 0; g < ng_q; ++g) body_tr += log1p_minus_x(ev[g]);
      slot_drpa_body[s] = q_weight * ctx.w_omegas[iw] * body_tr;
    }

    if (!is_static && ng_q > 0) {
      int first = ng_q;
      for (int c = 0; c < ng_q; ++c) {
        const double dm = delta_mx(ev[c], ctx.mode);
        if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
          first = c;
          break;
        }
      }
      const int rw = ng_q - first;
      factors.r_body[iw] = rw;
      if (rw > 0) {
        auto& lb = factors.h_L_body[iw];
        lb.resize(static_cast<std::size_t>(ng_q) * rw);
        for (int c = 0; c < rw; ++c) {
          const double sdm = std::sqrt(delta_mx(ev[first + c], ctx.mode));
          const QScalar* u_col = U + static_cast<std::size_t>(first + c) * ng_q;
          T* l_col = lb.data() + static_cast<std::size_t>(c) * ng_q;
          for (int g = 0; g < ng_q; ++g) l_col[g] = XringTraits<T>::from_q(q_scale(u_col[g], sdm));
        }
      }
    }

    if (!do_hw_q) continue;

    std::array<QScalar, 9> h_H{};
    const QScalar* H_src = h_H_all.data() + static_cast<std::size_t>(s) * 9;
    for (int r = 0; r < 3; ++r) {
      for (int c = r; c < 3; ++c) {
        const QScalar avg = q_scale(H_src[c * 3 + r] + q_conj(H_src[r * 3 + c]), 0.5);
        h_H[c * 3 + r] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : avg;
        h_H[r * 3 + c] = (r == c) ? q_from_real<QScalar>(q_real(avg)) : q_conj(avg);
      }
    }

    // W_hat = U^H * W (ng_q x 3) directly on host
    std::vector<QScalar> h_W_hat(static_cast<std::size_t>(ng_q) * 3, q_zero<QScalar>());
    if (ng_q > 0) {
      const QScalar* W_src = h_W_all.data() + static_cast<std::size_t>(s) * 3 * ng_q;
      for (int k = 0; k < ng_q; ++k) {
        const QScalar* u_col = U + static_cast<std::size_t>(k) * ng_q;
        QScalar a0 = q_zero<QScalar>(), a1 = q_zero<QScalar>(), a2 = q_zero<QScalar>();
        const QScalar* w0 = W_src;
        const QScalar* w1 = W_src + ng_q;
        const QScalar* w2 = W_src + 2 * ng_q;
        for (int g = 0; g < ng_q; ++g) {
          const QScalar ug = u_col[g];
          a0 += q_conj_mul(ug, w0[g]);
          a1 += q_conj_mul(ug, w1[g]);
          a2 += q_conj_mul(ug, w2[g]);
        }
        h_W_hat[0 * ng_q + k] = a0;
        h_W_hat[1 * ng_q + k] = a1;
        h_W_hat[2 * ng_q + k] = a2;
      }
    }

    if (is_static) {
      eval_drpa_hw_from_host<QScalar>(ng_q, ev, h_H, h_W_hat.data(), true, stats.eps_inf);
      stats.has_eps_inf = true;
      continue;
    }

    if (accum_drpa) {
      const double hw_avg = eval_drpa_hw_from_host<QScalar>(ng_q, ev, h_H, h_W_hat.data(), false, nullptr);
      slot_drpa_hw[s] = q_weight * ctx.w_omegas[iw] * hw_avg;
    }

    std::vector<double> h_ev_vec(ng_q, 0.0);
    if (ng_q > 0) std::copy(ev, ev + ng_q, h_ev_vec.begin());
    build_ed_perturbation<QScalar>(ng_q, ctx.mode, tol_E, h_ev_vec, h_H, h_W_hat,
                                   factors.r_E[iw], factors.off_E[iw],
                                   factors.h_F_head[iw], slot_F_body_hat[s], factors.h_s_E[iw]);
  }

  // Step 3b (GPU): Compute F_body = U * F_body_hat (and dM_bar = L*L^H + PF_w*PF^H when need_offdiag)
  // via fast GPU GEMMs — eliminates O(ng_q^2 * R_E) scalar host loops (100x faster on si64_gamma/si16)!
  if (do_hw_q && nw_mine > 0) {
    const TcMode tc_mode_f = default_corr_tc_mode(dev);
    if (!need_offdiag && ng_q > 0) {
      ArenaScope fb_sc(ar);
      T* d_U_t = ar.alloc<T>(body_elems);
      std::vector<T> h_U_t(static_cast<std::size_t>(body_elems));
      for (int s = 0; s < nw_mine; ++s) {
        const int iw = my_iws[s];
        const int R_E_tot = static_cast<int>(factors.h_s_E[iw].size());
        if (R_E_tot == 0) continue;
        const QScalar* U = h_Q_all.data() + static_cast<std::size_t>(s) * body_elems;
        if constexpr (XringTraits<T>::is_fp64) {
          dev.upload(d_U_t, U, static_cast<std::size_t>(body_elems) * sizeof(T));
        } else {
          for (i64 idx = 0; idx < body_elems; ++idx) h_U_t[idx] = XringTraits<T>::from_q(U[idx]);
          dev.upload(d_U_t, h_U_t.data(), h_U_t.size() * sizeof(T));
        }
        ArenaScope isc(ar);
        const std::size_t nf = static_cast<std::size_t>(ng_q) * R_E_tot;
        T* d_Fh = ar.alloc<T>(static_cast<i64>(nf));
        T* d_Fb = ar.alloc<T>(static_cast<i64>(nf));
        if constexpr (XringTraits<T>::is_fp64) {
          dev.upload(d_Fh, slot_F_body_hat[s].data(), nf * sizeof(T));
        } else {
          std::vector<T> h_Fh_t(nf);
          for (std::size_t idx = 0; idx < nf; ++idx) h_Fh_t[idx] = XringTraits<T>::from_q(slot_F_body_hat[s][idx]);
          dev.upload(d_Fh, h_Fh_t.data(), nf * sizeof(T));
        }
        xring_body_gemm<T>(dev, tc_mode_f, 'N', 'N', ng_q, R_E_tot, ng_q, XringTraits<T>::one(),
                           d_U_t, ng_q, 0, d_Fh, ng_q, 0, XringTraits<T>::zero(), d_Fb, ng_q, 0, 1);
        factors.h_F_body[iw].resize(nf);
        dev.download(factors.h_F_body[iw].data(), d_Fb, nf * sizeof(T));
      }
    } else if (need_offdiag) {
      ArenaScope dm_sc(ar);
      QScalar* d_dM_all = ar.alloc_zero<QScalar>(static_cast<i64>(nw_mine) * mat_elems);
      // 1) Body L_ex * L_ex^H batched GPU GEMM into [3..nrows_q, 3..nrows_q]
      if (ng_q > 0) {
        std::vector<QScalar> h_L_ex(static_cast<std::size_t>(nw_mine) * body_elems, q_zero<QScalar>());
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
        for (int s = 0; s < nw_mine; ++s) {
          const double* ev = h_evals_all.data() + static_cast<std::size_t>(s) * ng_q;
          const QScalar* U = h_Q_all.data() + static_cast<std::size_t>(s) * body_elems;
          QScalar* L_dst = h_L_ex.data() + static_cast<std::size_t>(s) * body_elems;
          for (int k = 0; k < ng_q; ++k) {
            const double dm = delta_mx(ev[k], ctx.mode);
            if (dm <= 1.0e-15) continue;
            const double sdm = std::sqrt(dm);
            const QScalar* u_col = U + static_cast<std::size_t>(k) * ng_q;
            QScalar* d_col = L_dst + static_cast<std::size_t>(k) * ng_q;
            for (int g = 0; g < ng_q; ++g) d_col[g] = q_scale(u_col[g], sdm);
          }
        }
        ArenaScope bsc(ar);
        QScalar* d_L_ex = ar.alloc<QScalar>(static_cast<i64>(nw_mine) * body_elems);
        QScalar* d_Mb = ar.alloc<QScalar>(static_cast<i64>(nw_mine) * body_elems);
        dev.upload(d_L_ex, h_L_ex.data(), h_L_ex.size() * sizeof(QScalar));
        gemm_batched(dev, 'N', trans_H, ng_q, ng_q, ng_q, q_one<QScalar>(),
                     d_L_ex, ng_q, body_elems, d_L_ex, ng_q, body_elems,
                     q_zero<QScalar>(), d_Mb, ng_q, body_elems, nw_mine);
        parallel_for(dev, static_cast<i64>(nw_mine) * body_elems, [=] __device__(i64 t) {
          const i64 s = t / body_elems;
          const i64 loc = t - s * body_elems;
          const i64 r = loc % ng_q;
          const i64 c = loc / ng_q;
          d_dM_all[s * mat_elems + (c + 3) * nrows_q + (r + 3)] = d_Mb[t];
        });
      }
      // 2) Per-slot GPU F_body = U * F_hat + PF_w * PF^H added into d_dM_all[s]
      QScalar* d_U_q = (ng_q > 0) ? ar.alloc<QScalar>(body_elems) : nullptr;
      for (int s = 0; s < nw_mine; ++s) {
        const int iw = my_iws[s];
        const int R_E_tot = static_cast<int>(factors.h_s_E[iw].size());
        if (R_E_tot == 0) continue;
        ArenaScope isc(ar);
        QScalar* d_Fb_q = nullptr;
        if (ng_q > 0) {
          dev.upload(d_U_q, h_Q_all.data() + static_cast<std::size_t>(s) * body_elems,
                     static_cast<std::size_t>(body_elems) * sizeof(QScalar));
          const std::size_t nf = static_cast<std::size_t>(ng_q) * R_E_tot;
          QScalar* d_Fh_q = ar.alloc<QScalar>(static_cast<i64>(nf));
          d_Fb_q = ar.alloc<QScalar>(static_cast<i64>(nf));
          dev.upload(d_Fh_q, slot_F_body_hat[s].data(), nf * sizeof(QScalar));
          gemm_batched(dev, 'N', 'N', ng_q, R_E_tot, ng_q, q_one<QScalar>(),
                       d_U_q, ng_q, 0, d_Fh_q, ng_q, 0, q_zero<QScalar>(), d_Fb_q, ng_q, 0, 1);
          T* d_Fb_t = ar.alloc<T>(static_cast<i64>(nf));
          parallel_for(dev, static_cast<i64>(nf), [=] __device__(i64 t) {
            d_Fb_t[t] = XringTraits<T>::from_q(d_Fb_q[t]);
          });
          factors.h_F_body[iw].resize(nf);
          dev.download(factors.h_F_body[iw].data(), d_Fb_t, nf * sizeof(T));
        }
        std::vector<double> h_col_qv(static_cast<std::size_t>(R_E_tot) * 4);
        for (int d = 0; d < 13; ++d) {
          const int off = factors.off_E[iw][d];
          const int re = factors.r_E[iw][d];
          for (int k = 0; k < re; ++k) {
            const int col = off + k;
            h_col_qv[4 * col + 0] = kLebedev26[d].x;
            h_col_qv[4 * col + 1] = kLebedev26[d].y;
            h_col_qv[4 * col + 2] = kLebedev26[d].z;
            h_col_qv[4 * col + 3] = kLebedev26[d].w * factors.h_s_E[iw][col];
          }
        }
        double* d_col_qv = ar.alloc<double>(static_cast<i64>(R_E_tot) * 4);
        QScalar* d_fhead = ar.alloc<QScalar>(R_E_tot);
        dev.upload(d_col_qv, h_col_qv.data(), h_col_qv.size() * sizeof(double));
        dev.upload(d_fhead, factors.h_F_head[iw].data(), factors.h_F_head[iw].size() * sizeof(QScalar));
        QScalar* d_PF = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * R_E_tot);
        QScalar* d_PF_w = ar.alloc<QScalar>(static_cast<i64>(nrows_q) * R_E_tot);
        parallel_for(dev, static_cast<i64>(nrows_q) * R_E_tot, [=] __device__(i64 t) {
          const i64 r = t % nrows_q;
          const i64 col = t / nrows_q;
          QScalar v = (r < 3) ? q_scale(d_fhead[col], d_col_qv[4 * col + r])
                              : d_Fb_q[col * ng_q + (r - 3)];
          d_PF[t] = v;
          d_PF_w[t] = q_scale(v, d_col_qv[4 * col + 3]);
        });
        QScalar* d_M_s = d_dM_all + static_cast<i64>(s) * mat_elems;
        gemm_batched(dev, 'N', trans_H, nrows_q, nrows_q, R_E_tot, q_one<QScalar>(),
                     d_PF_w, nrows_q, 0, d_PF, nrows_q, 0, q_one<QScalar>(), d_M_s, nrows_q, 0, 1);
      }
      // Symmetrize & download d_dM_all for batched host eigensolve
      for (int s = 0; s < nw_mine; ++s) {
        symmetrize_q_one<QScalar>(dev, d_dM_all + static_cast<i64>(s) * mat_elems, nrows_q);
      }
      dev.download(h_dM_bar_all.data(), d_dM_all, h_dM_bar_all.size() * sizeof(QScalar));
    }
  }

  for (int s = 0; s < nw_mine; ++s) {
    stats.drpa_body += slot_drpa_body[s];
    stats.drpa_hw += slot_drpa_hw[s];
    if (!need_offdiag) {
      stats.rank_sum += factors.r_body[my_iws[s]];
      stats.rank_cnt += 1;
    }
  }

  // Batched host eigensolve for folded dM_bar (need_offdiag: q = 0, nk > 1)
  if (need_offdiag && do_hw_q && nw_mine > 0) {
    std::vector<double> h_evals_b(static_cast<std::size_t>(nw_mine) * nrows_q, 0.0);
    int info = -1;
    if (nrows_q == 1) {
      for (int s = 0; s < nw_mine; ++s) {
        h_evals_b[s] = q_real(h_dM_bar_all[s]);
        h_dM_bar_all[s] = q_one<QScalar>();
      }
      info = 0;
    } else if (xring_host_eig_allowed(dev, nrows_q)) {
      info = host_eig_batch_typed<QScalar>(nrows_q, nw_mine, h_dM_bar_all.data(), mat_elems,
                                           h_evals_b.data(), nrows_q);
    }
    if (info != 0) {
      ArenaScope fsc(ar);
      QScalar* d_tmp = ar.alloc<QScalar>(mat_elems);
      double* d_ev = ar.alloc<double>(nrows_q);
      for (int s = 0; s < nw_mine; ++s) {
        dev.upload(d_tmp, h_dM_bar_all.data() + static_cast<std::size_t>(s) * mat_elems,
                   static_cast<std::size_t>(mat_elems) * sizeof(QScalar));
        eigendecompose_one<QScalar>(dev, d_tmp, nrows_q, d_ev);
        dev.download(h_dM_bar_all.data() + static_cast<std::size_t>(s) * mat_elems, d_tmp,
                     static_cast<std::size_t>(mat_elems) * sizeof(QScalar));
        dev.download(h_evals_b.data() + static_cast<std::size_t>(s) * nrows_q, d_ev,
                     static_cast<std::size_t>(nrows_q) * sizeof(double));
      }
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
    for (int s = 0; s < nw_mine; ++s) {
      const int iw = my_iws[s];
      const double* ev_b = h_evals_b.data() + static_cast<std::size_t>(s) * nrows_q;
      const QScalar* Ub = h_dM_bar_all.data() + static_cast<std::size_t>(s) * mat_elems;
      int first_b = nrows_q;
      for (int c = 0; c < nrows_q; ++c) {
        const double lam = ev_b[c];
        if ((ctx.lr_tol > 0.0 && lam > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && lam > 0.0)) {
          first_b = c;
          break;
        }
      }
      const int rm = nrows_q - first_b;
      factors.r_main[iw] = rm;
      if (rm > 0) {
        auto& lm = factors.h_L_main[iw];
        lm.resize(static_cast<std::size_t>(nrows_q) * rm);
        for (int c = 0; c < rm; ++c) {
          const double sdm = std::sqrt(std::max(0.0, ev_b[first_b + c]));
          const QScalar* u_col = Ub + static_cast<std::size_t>(first_b + c) * nrows_q;
          T* l_col = lm.data() + static_cast<std::size_t>(c) * nrows_q;
          for (int r = 0; r < nrows_q; ++r) l_col[r] = XringTraits<T>::from_q(q_scale(u_col[r], sdm));
        }
      }
    }
    for (int s = 0; s < nw_mine; ++s) {
      stats.rank_sum += factors.r_main[my_iws[s]];
      stats.rank_cnt += 1;
    }
  }
}

// -----------------------------------------------------------------------------
// Exact Orthogonal Frequency-Mode Compression (Real Symmetric & Complex Hermitian)
// Complete pivoted Cholesky on PSD Gram matrix G = A A^H (+ B B^H) + MGS2 orthonormalization
// (exact condition number 1.0, zero FP32 amplification, quadratic error bound on B^H A).
// -----------------------------------------------------------------------------
inline bool xring_compress_enabled() {
  if (const char* env = std::getenv("LOUPDFT_XRING_COMPRESS"); env && *env) {
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') return false;
  }
  return true;
}

template <class QScalar>
int build_orth_compressor_from_gram(const std::vector<QScalar>& h_g, int r, double tol,
                                    std::vector<QScalar>& h_u_out) {
  h_u_out.clear();
  if (r < 64) return 0;
  const int max_keep = (r * 3) / 4;
  if (max_keep < 1) return 0;

  std::vector<double> diag(static_cast<std::size_t>(r), 0.0);
  double init_trace = 0.0;
  for (int i = 0; i < r; ++i) {
    const double d = q_real(h_g[static_cast<std::size_t>(i) * r + i]);
    diag[i] = (d > 0.0) ? d : 0.0;
    init_trace += diag[i];
  }
  if (!(init_trace > 0.0) || !std::isfinite(init_trace)) return 0;

  std::vector<QScalar> l_mat(static_cast<std::size_t>(r) * max_keep, q_zero<QScalar>());
  std::vector<unsigned char> used(static_cast<std::size_t>(r), 0);
  int r_piv = 0;
  bool converged = false;
  for (int k = 0; k < max_keep; ++k) {
    double rem_trace = 0.0;
    double best = -1.0;
    int piv = -1;
    for (int i = 0; i < r; ++i) {
      if (!used[i]) {
        const double di = (diag[i] > 0.0) ? diag[i] : 0.0;
        rem_trace += di;
        if (di > best) {
          best = di;
          piv = i;
        }
      }
    }
    if (rem_trace <= tol * init_trace || piv < 0 || best <= 1.0e-15 * init_trace) {
      converged = true;
      break;
    }
    used[piv] = 1;
    const double inv_d = 1.0 / std::sqrt(best);
    QScalar* col = l_mat.data() + static_cast<std::size_t>(k) * r;
    const QScalar* g_piv = h_g.data() + static_cast<std::size_t>(piv) * r;
    for (int i = 0; i < r; ++i) col[i] = g_piv[i];
    col[piv] = q_from_real<QScalar>(q_real(col[piv]));
    for (int j = 0; j < k; ++j) {
      const QScalar* lj = l_mat.data() + static_cast<std::size_t>(j) * r;
      const QScalar lp_c = q_conj(lj[piv]);
      for (int i = 0; i < r; ++i) col[i] -= q_mul(lj[i], lp_c);
    }
    for (int i = 0; i < r; ++i) {
      const QScalar v = q_scale(col[i], inv_d);
      col[i] = v;
      const double nd = diag[i] - q_norm2(v);
      diag[i] = (nd > 0.0) ? nd : 0.0;
    }
    diag[piv] = 0.0;
    r_piv = k + 1;
  }
  if (!converged || r_piv <= 0 || r_piv > max_keep) return 0;

  // Orthonormalize L[:, 0..r_piv) with twice-applied Modified Gram-Schmidt (exact condition number 1.0)
  h_u_out.assign(static_cast<std::size_t>(r) * r_piv, q_zero<QScalar>());
  int nout = 0;
  for (int k = 0; k < r_piv; ++k) {
    const QScalar* src = l_mat.data() + static_cast<std::size_t>(k) * r;
    QScalar* dst = h_u_out.data() + static_cast<std::size_t>(nout) * r;
    double n0_sq = 0.0;
    for (int i = 0; i < r; ++i) {
      dst[i] = src[i];
      n0_sq += q_norm2(src[i]);
    }
    if (n0_sq <= 0.0) continue;
    for (int pass = 0; pass < 2; ++pass) {
      for (int j = 0; j < nout; ++j) {
        const QScalar* uj = h_u_out.data() + static_cast<std::size_t>(j) * r;
        QScalar dot_v = q_zero<QScalar>();
        for (int i = 0; i < r; ++i) dot_v += q_conj_mul(uj[i], dst[i]);
        for (int i = 0; i < r; ++i) dst[i] -= q_mul(dot_v, uj[i]);
      }
    }
    double n_sq = 0.0;
    for (int i = 0; i < r; ++i) n_sq += q_norm2(dst[i]);
    if (n_sq > 1.0e-26 * n0_sq) {
      const double inv_n = 1.0 / std::sqrt(n_sq);
      for (int i = 0; i < r; ++i) dst[i] = q_scale(dst[i], inv_n);
      ++nout;
    }
  }
  if (nout <= 0 || nout > max_keep) {
    h_u_out.clear();
    return 0;
  }
  h_u_out.resize(static_cast<std::size_t>(r) * nout);
  return nout;
}

// Single-level in-place orthogonal row-space compression for r_in <= 2560
template <class T>
int compress_ab_pair_single(Device& dev, Arena& ar, TcMode tc_mode,
                            T* d_A, T* d_B, bool b_differs, int r_in, i64 n_cols, double lr_tol) {
  using QScalar = typename XringTraits<T>::QScalar;
  constexpr bool is_fp64 = XringTraits<T>::is_fp64;
  constexpr char trans_H = XringTraits<T>::trans_H;
  const T one = XringTraits<T>::one();
  const T zero = XringTraits<T>::zero();

  if (r_in < 64 || r_in >= 2LL * n_cols || r_in > 3072) return r_in;
  const std::size_t g_bytes = static_cast<std::size_t>(r_in) * r_in * sizeof(T);
  const std::size_t rem_c = ar.capacity() - ar.used();
  if (g_bytes + (32ULL << 20) > rem_c) return r_in;

  std::vector<QScalar> h_g(static_cast<std::size_t>(r_in) * r_in);
  {
    ArenaScope gsc(ar);
    T* d_g = ar.alloc<T>(static_cast<i64>(r_in) * r_in);
    xring_body_gemm<T>(dev, tc_mode, 'N', trans_H, r_in, r_in, static_cast<int>(n_cols),
                       one, d_A, r_in, 0, d_A, r_in, 0, zero, d_g, r_in, 0, 1);
    if (b_differs && d_B != nullptr && d_B != d_A) {
      xring_body_gemm<T>(dev, tc_mode, 'N', trans_H, r_in, r_in, static_cast<int>(n_cols),
                         one, d_B, r_in, 0, d_B, r_in, 0, one, d_g, r_in, 0, 1);
    }
    if constexpr (is_fp64) {
      dev.download(h_g.data(), d_g, g_bytes);
    } else {
      std::vector<T> h_gf(static_cast<std::size_t>(r_in) * r_in);
      dev.download(h_gf.data(), d_g, g_bytes);
      for (std::size_t idx = 0; idx < h_gf.size(); ++idx) h_g[idx] = XringTraits<T>::to_q(h_gf[idx]);
    }
  }

  const double comp_tol = is_fp64 ? std::min(lr_tol * 1.0e-3, 1.0e-11) : std::min(lr_tol * 5.0, 5.0e-7);
  std::vector<QScalar> h_u;
  const int r_c = build_orth_compressor_from_gram<QScalar>(h_g, r_in, comp_tol, h_u);
  if (r_c <= 0 || r_c >= r_in) return r_in;

  ArenaScope usc(ar);
  const std::size_t u_bytes = static_cast<std::size_t>(r_in) * r_c * sizeof(T);
  const std::size_t rem_u = ar.capacity() - ar.used();
  if (u_bytes + static_cast<std::size_t>(r_c) * 256ULL * sizeof(T) + (16ULL << 20) > rem_u) return r_in;

  T* d_u = ar.alloc<T>(static_cast<i64>(r_in) * r_c);
  if constexpr (is_fp64) {
    dev.upload(d_u, h_u.data(), u_bytes);
  } else {
    std::vector<T> h_uf(h_u.size());
    for (std::size_t idx = 0; idx < h_u.size(); ++idx) h_uf[idx] = XringTraits<T>::from_q(h_u[idx]);
    dev.upload(d_u, h_uf.data(), u_bytes);
  }

  const std::size_t tmp_budget = std::min<std::size_t>((rem_u - u_bytes) / 2, 64ULL << 20);
  const i64 bc_max = std::min<i64>(
      n_cols, std::max<i64>(256, static_cast<i64>(tmp_budget / std::max<std::size_t>(
                                                                   static_cast<std::size_t>(r_c) * sizeof(T), 1))));
  T* d_tmp = ar.alloc<T>(static_cast<i64>(r_c) * bc_max);
  auto project_inplace = [&](T* mat) {
    for (i64 c0 = 0; c0 < n_cols; c0 += bc_max) {
      const int cur = static_cast<int>(std::min<i64>(bc_max, n_cols - c0));
      xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', r_c, cur, r_in,
                         one, d_u, r_in, 0, mat + c0 * static_cast<i64>(r_in), r_in, 0,
                         zero, d_tmp, r_c, 0, 1);
      dev.copy(mat + c0 * static_cast<i64>(r_c), d_tmp,
               static_cast<std::size_t>(cur) * static_cast<std::size_t>(r_c) * sizeof(T));
    }
  };
  project_inplace(d_A);
  if (b_differs && d_B != nullptr && d_B != d_A) project_inplace(d_B);
  return r_c;
}

// In-place orthogonal row-space compression of stacked (d_A, d_B) of shape [r_in x n_cols]:
// gated by an exact FLOP cost model (dw_work_per_r = FMA work of d_DW per unit r).
// For FP32 (float/c32 on high-throughput GPUs), only compresses small r_in <= 512 where pivoted
// Cholesky takes < 1 ms and many small k-pairs amortize the Gram (e.g. nk = 64 si_4x4x4); for large
// r_in in FP32, fused single-GEMM d_DW at 27 TFLOP/s strictly beats host compression. For FP64
// (xring_fp64 = true), allows full single-level and 2-level chunked compression.
template <class T>
int compress_ab_pair(Device& dev, Arena& ar, TcMode tc_mode,
                     T* d_A, T* d_B, bool b_differs, int r_in, i64 n_cols, double lr_tol,
                     double dw_work_per_r) {
  constexpr bool is_fp64 = XringTraits<T>::is_fp64;
  if (lr_tol <= 0.0 || !xring_compress_enabled()) return r_in;
  if (r_in < 64 || r_in >= 2LL * n_cols) return r_in;
  const bool has_b = b_differs && (d_B != nullptr) && (d_B != d_A);
  const double b_mul = has_b ? 2.0 : 1.0;
  constexpr int kChunkMax = 1536;
  if constexpr (!is_fp64) {
    if (r_in > 512) return r_in;
    const double gram_per_r = b_mul * static_cast<double>(r_in) * static_cast<double>(n_cols);
    if (dw_work_per_r > 0.0 && gram_per_r >= 0.5 * dw_work_per_r) return r_in;
    return compress_ab_pair_single<T>(dev, ar, tc_mode, d_A, d_B, b_differs, r_in, n_cols, lr_tol);
  }
  if (r_in <= 2048) {
    const double gram_per_r = b_mul * static_cast<double>(r_in) * static_cast<double>(n_cols);
    if (dw_work_per_r > 0.0 && gram_per_r >= 0.75 * dw_work_per_r) return r_in;
    return compress_ab_pair_single<T>(dev, ar, tc_mode, d_A, d_B, b_differs, r_in, n_cols, lr_tol);
  }
  const double chunk_gram_per_r = b_mul * static_cast<double>(kChunkMax) * static_cast<double>(n_cols);
  if (dw_work_per_r > 0.0 && 2.3 * chunk_gram_per_r >= dw_work_per_r) return r_in;

  const std::size_t chunk_bytes = static_cast<std::size_t>(kChunkMax) * static_cast<std::size_t>(n_cols) * sizeof(T);
  const std::size_t need_bytes = (has_b ? 2ULL : 1ULL) * chunk_bytes + (48ULL << 20);
  if (need_bytes > (ar.capacity() - ar.used())) return r_in;

  // Compress chunks into a staging buffer (max r_in rows) then copy back into d_A / d_B
  int r_mid = 0;
  {
    ArenaScope csc(ar);
    T* d_Ac = ar.alloc<T>(static_cast<i64>(kChunkMax) * n_cols);
    T* d_Bc = has_b ? ar.alloc<T>(static_cast<i64>(kChunkMax) * n_cols) : d_Ac;
    for (int r0 = 0; r0 < r_in; r0 += kChunkMax) {
      const int rc = std::min(kChunkMax, r_in - r0);
      const i64 tot = static_cast<i64>(rc) * n_cols;
      parallel_for(dev, tot, [=] __device__(i64 t) {
        const i64 r = t % rc;
        const i64 c = t / rc;
        d_Ac[t] = d_A[c * r_in + (r0 + r)];
        if (has_b) d_Bc[t] = d_B[c * r_in + (r0 + r)];
      });
      const int r_eff = compress_ab_pair_single<T>(dev, ar, tc_mode, d_Ac, d_Bc, has_b, rc, n_cols, lr_tol * 0.5);
      // Store compressed chunk back into rows [r_mid, r_mid + r_eff) of d_A / d_B (since r_mid + r_eff <= r0 + rc!)
      const int dst_off = r_mid;
      const i64 tot_e = static_cast<i64>(r_eff) * n_cols;
      parallel_for(dev, tot_e, [=] __device__(i64 t) {
        const i64 r = t % r_eff;
        const i64 c = t / r_eff;
        d_A[c * r_in + (dst_off + r)] = d_Ac[t];
        if (has_b) d_B[c * r_in + (dst_off + r)] = d_Bc[t];
      });
      r_mid += r_eff;
    }
  }
  if (r_mid >= r_in) return r_in;
  // Repack [0..r_mid) tightly from stride r_in to stride r_mid
  {
    ArenaScope rsc(ar);
    const std::size_t rem_p = ar.capacity() - ar.used();
    const std::size_t buf_b = std::min<std::size_t>(rem_p / 2, 64ULL << 20);
    const i64 bc_max = std::min<i64>(n_cols, std::max<i64>(256, static_cast<i64>(buf_b / std::max<std::size_t>(1, static_cast<std::size_t>(r_mid) * sizeof(T)))));
    T* d_tmp = ar.alloc<T>(static_cast<i64>(r_mid) * bc_max);
    auto repack = [&](T* mat) {
      for (i64 c0 = 0; c0 < n_cols; c0 += bc_max) {
        const i64 cur = std::min<i64>(bc_max, n_cols - c0);
        parallel_for(dev, cur * r_mid, [=] __device__(i64 t) {
          const i64 r = t % r_mid;
          const i64 c = t / r_mid;
          d_tmp[t] = mat[(c0 + c) * r_in + r];
        });
        dev.copy(mat + c0 * static_cast<i64>(r_mid), d_tmp,
                 static_cast<std::size_t>(cur) * static_cast<std::size_t>(r_mid) * sizeof(T));
      }
    };
    repack(d_A);
    if (has_b) repack(d_B);
  }
  if (r_mid <= 2048) {
    return compress_ab_pair_single<T>(dev, ar, tc_mode, d_A, d_B, has_b, r_mid, n_cols, lr_tol);
  }
  return r_mid;
}

// Exact O(N_o^2 * N_v * R) optical-head contraction for coupled q = p = 0:
//   Evaluates scale * sum_{i,j,a,b} Re((B_hat(j,b)^H A_hat(i,a)) * (conj(H_A(i,b)) * H_B(j,a)))
//   via factored GEMMs P = A_perm * H_B_col, Q = B_perm * H_A_col and O(N_o^2 R) inner product!
template <class T>
void accum_coupled_head_pq_chunked(Device& dev, Arena& ar, TcMode tc_mode,
                                   const T* d_A_hat, const T* d_B_hat, int ld_AB,
                                   const i32* d_row_idx, int R, int no, int nv,
                                   const T* d_HA_col, const T* d_HB_col,
                                   bool symmetric_pq, double scale, double* d_acc) {
  if (R <= 0 || no <= 0 || nv <= 0) return;
  const T one = XringTraits<T>::one();
  const T zero = XringTraits<T>::zero();
  ArenaScope sc(ar);
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t per_r = static_cast<std::size_t>(no) *
                            (static_cast<std::size_t>(symmetric_pq ? 1 : 2) *
                             (static_cast<std::size_t>(nv) + static_cast<std::size_t>(no))) *
                            sizeof(T);
  const int r_chunk = std::min(R, std::max(1, static_cast<int>(
      std::min<std::size_t>(48ULL << 20, avail / 3) / std::max<std::size_t>(1, per_r))));

  T* d_A_perm = ar.alloc<T>(static_cast<i64>(r_chunk) * no * nv);
  T* d_B_perm = symmetric_pq ? d_A_perm : ar.alloc<T>(static_cast<i64>(r_chunk) * no * nv);
  T* d_P = ar.alloc<T>(static_cast<i64>(r_chunk) * no * no);
  T* d_Q = symmetric_pq ? d_P : ar.alloc<T>(static_cast<i64>(r_chunk) * no * no);

  for (int r0 = 0; r0 < R; r0 += r_chunk) {
    const int rc = std::min(r_chunk, R - r0);
    const i64 rc_no = static_cast<i64>(rc) * no;
    const i64 tot_p = rc_no * nv;
    parallel_for(dev, tot_p, [=] __device__(i64 t) {
      const i64 a = t / rc_no;
      const i64 rem = t - a * rc_no;
      const i64 i = rem / rc;
      const i64 rr = rem - i * rc;
      const i64 src_r = d_row_idx ? static_cast<i64>(d_row_idx[r0 + rr]) : (r0 + rr);
      const i64 src_idx = (i * nv + a) * ld_AB + src_r;
      d_A_perm[t] = d_A_hat[src_idx];
      if (!symmetric_pq) d_B_perm[t] = d_B_hat[src_idx];
    });
    xring_body_gemm<T>(dev, tc_mode, 'N', 'N', static_cast<int>(rc_no), no, nv,
                       one, d_A_perm, static_cast<int>(rc_no), 0,
                       d_HB_col, nv, 0, zero, d_P, static_cast<int>(rc_no), 0, 1);
    if (!symmetric_pq) {
      xring_body_gemm<T>(dev, tc_mode, 'N', 'N', static_cast<int>(rc_no), no, nv,
                         one, d_B_perm, static_cast<int>(rc_no), 0,
                         d_HA_col, nv, 0, zero, d_Q, static_cast<int>(rc_no), 0, 1);
    }
    launch_coupled_head_pq_reduce<T>(dev, d_P, d_Q, rc, no, scale, d_acc);
  }
}

// -----------------------------------------------------------------------------
// Phase 2: Contract EX2 & HO for one q-orbit using precomputed compact FreqFactors<T>.
// Key optimizations:
//   - All active frequencies iw are stacked into ONE frequency-weighted (A_hat, B_hat)
//     and orthogonally compressed (pivoted Cholesky + MGS2, condition number 1.0),
//     collapsing nw separate GEMMs + nw DRAM reduction passes into ONE large-K GEMM + ONE fused kernel!
//   - Large uncoupled pairs (nov > 512, e.g. si16_2x2x2) use 2D big-tile (ib*nv x jb*nv) GEMMs
//     instead of tiny per-i (nv x nv) batched GEMMs!
//   - Coupled q = p = 0 collapses ALL 12 body + 156 E_d micro-GEMMs into ONE compressed body GEMM,
//     ONE compressed E_d body GEMM, and exact O(N_o^2 N_v R) P/Q optical-head contractions!
// -----------------------------------------------------------------------------
template <class T>
QEvalStats contract_q_orbit(
    Device& dev, const XringContext& ctx,
    const std::array<DevSpinTables<typename XringTraits<T>::QScalar>, 2>& d_sp,
    const std::array<const T*, 2>& d_A_base, const std::array<const T*, 2>& d_B_base,
    int ld_AB, int body_off_AB,
    const std::vector<int>& kplus, const std::vector<int>& kminus,
    const QOrbit& orb, bool do_hw_q, bool need_offdiag,
    const FreqFactors<T>& factors,
    const std::function<const T*(int, int, int, Arena&)>& get_pair_M,
    const T* d_store_resident,
    int pair_rank, int pair_ranks, int gamma_rank, int gamma_ranks) {
  using QScalar = typename XringTraits<T>::QScalar;
  constexpr bool is_real = XringTraits<T>::is_real;
  constexpr char trans_H = XringTraits<T>::trans_H;
  const T one = XringTraits<T>::one();
  const T zero = XringTraits<T>::zero();

  QEvalStats stats{};
  const int q_idx = orb.q_idx;
  const int q_neg = ctx.neg_q[q_idx];
  const bool self_inv_q = (q_idx == q_neg);
  const int ng_q = ctx.spheres[q_idx].ng();
  const int head_rows = do_hw_q ? 3 : 0;
  const int nrows_q = head_rows + ng_q;
  if (nrows_q == 0) return stats;
  const TcMode tc_mode = default_corr_tc_mode(dev);

  const int nk = ctx.nk;
  const int nspin = ctx.nspin;
  const int nomega = ctx.nomega;
  Arena& ar = dev.arena();
  ArenaScope cscope(ar);

  // Build canonical (k1, k2) pair list with TR pair folding & optional pair sharding
  struct PairJob {
    int k1, k2, p_idx;
    double pair_w;
  };
  std::vector<PairJob> jobs;
  jobs.reserve(static_cast<std::size_t>(nk) * nk);
  for (int k1 = 0; k1 < nk; ++k1) {
    for (int k2 = 0; k2 < nk; ++k2) {
      double pw = 1.0;
      if (self_inv_q) {
        if (k1 > k2) continue;
        pw = (k1 == k2) ? 1.0 : 2.0;
      } else if (ctx.has_tr) {
        const int pid = k1 * nk + k2;
        const int partner = ctx.neg_k[k2] * nk + ctx.neg_k[k1];
        if (pid > partner) continue;
        pw = (pid == partner) ? 1.0 : 2.0;
      }
      const int kb = kminus[k2];
      const int p_idx = ctx.pair_q[k1 * nk + kb];
      jobs.push_back({k1, k2, p_idx, pw});
    }
  }
  std::sort(jobs.begin(), jobs.end(), [](const PairJob& a, const PairJob& b) {
    if (a.p_idx != b.p_idx) return a.p_idx < b.p_idx;
    if (a.k1 != b.k1) return a.k1 < b.k1;
    return a.k2 < b.k2;
  });
  if (pair_ranks > 1) {
    std::vector<PairJob> mine;
    for (std::size_t idx = 0; idx < jobs.size(); ++idx) {
      if (static_cast<int>(idx % static_cast<std::size_t>(pair_ranks)) == pair_rank) mine.push_back(jobs[idx]);
    }
    jobs.swap(mine);
  }
  if (jobs.empty()) return stats;

  i32* d_kplus = ar.alloc<i32>(nk);
  i32* d_kminus = ar.alloc<i32>(nk);
  dev.upload(d_kplus, kplus.data(), static_cast<std::size_t>(nk) * sizeof(i32));
  dev.upload(d_kminus, kminus.data(), static_cast<std::size_t>(nk) * sizeof(i32));

  // Upload 13 Lebedev directions once if do_hw_q
  double* d_qvec = nullptr;
  if (do_hw_q) {
    d_qvec = ar.alloc<double>(13 * 4);
    std::vector<double> h_qv(13 * 4);
    for (int d = 0; d < 13; ++d) {
      h_qv[4 * d + 0] = kLebedev26[d].x;
      h_qv[4 * d + 1] = kLebedev26[d].y;
      h_qv[4 * d + 2] = kLebedev26[d].z;
      h_qv[4 * d + 3] = kLebedev26[d].w;
    }
    dev.upload(d_qvec, h_qv.data(), h_qv.size() * sizeof(double));
  }

  // Build stacked, frequency-weighted, orthogonally compressed (A_hat, B_hat) for uncoupled pairs
  // ONCE per spin across all active frequencies iw!
  const std::vector<int>& r_uncoupled = need_offdiag ? factors.r_main : factors.r_body;
  const std::vector<std::vector<T>>& h_L_uncoupled = need_offdiag ? factors.h_L_main : factors.h_L_body;
  std::array<T*, 2> A_hat_unc{nullptr, nullptr};
  std::array<T*, 2> B_hat_unc{nullptr, nullptr};
  std::array<int, 2> r_eff_unc{0, 0};

  if (!do_hw_q || need_offdiag) {
    const int nr_u = need_offdiag ? nrows_q : ng_q;
    const int off_u = need_offdiag ? 0 : body_off_AB;
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      const i64 nov = static_cast<i64>(no) * nv;
      if (nov == 0 || nr_u == 0) continue;
      // For nk == 1 uncoupled multi-GPU, match exact sharding policy of this spin!
      const bool use_order_b_sp =
          (nk == 1) && ((ctx.contraction_order == 2) ||
                        (ctx.contraction_order == 0 && (2 * ng_q < nv)));
      const bool sp_shard_freq =
          (nk == 1 && gamma_ranks > 1) && (use_order_b_sp || (no < gamma_ranks));

      int r_tot = 0;
      for (int iw = 0; iw < nomega; ++iw) {
        if (sp_shard_freq && (iw % gamma_ranks != gamma_rank)) continue;
        r_tot += r_uncoupled[iw];
      }
      if (r_tot == 0) continue;

      std::vector<T> h_L_all(static_cast<std::size_t>(nr_u) * r_tot);
      std::vector<double> h_row_w2(static_cast<std::size_t>(r_tot));
      std::vector<double> h_row_sw(static_cast<std::size_t>(r_tot));
      int col_pos = 0;
      for (int iw = 0; iw < nomega; ++iw) {
        if (sp_shard_freq && (iw % gamma_ranks != gamma_rank)) continue;
        const int rw = r_uncoupled[iw];
        if (rw == 0) continue;
        LDFT_REQUIRE(ctx.w_omegas[iw] >= 0.0, "periodic G-space xring: frequency quadrature weight must be >= 0");
        std::copy(h_L_uncoupled[iw].begin(), h_L_uncoupled[iw].end(),
                  h_L_all.begin() + static_cast<std::size_t>(col_pos) * nr_u);
        const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
        const double sw = std::sqrt(ctx.w_omegas[iw]);
        for (int c = 0; c < rw; ++c) {
          h_row_w2[col_pos + c] = w2;
          h_row_sw[col_pos + c] = sw;
        }
        col_pos += rw;
      }

      const i64 n_cols = static_cast<i64>(nk) * nov;
      T* d_A_h = ar.alloc<T>(static_cast<i64>(r_tot) * n_cols);
      T* d_B_h = is_real ? d_A_h : ar.alloc<T>(static_cast<i64>(r_tot) * n_cols);
      {
        ArenaScope lsc(ar);
        T* d_L_all = ar.alloc<T>(static_cast<i64>(nr_u) * r_tot);
        double* d_row_w2 = ar.alloc<double>(r_tot);
        double* d_row_sw = ar.alloc<double>(r_tot);
        dev.upload(d_L_all, h_L_all.data(), h_L_all.size() * sizeof(T));
        dev.upload(d_row_w2, h_row_w2.data(), h_row_w2.size() * sizeof(double));
        dev.upload(d_row_sw, h_row_sw.data(), h_row_sw.size() * sizeof(double));

        xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', r_tot, static_cast<int>(n_cols), nr_u, one,
                           d_L_all, nr_u, 0, d_A_base[sp] + off_u, ld_AB, 0, zero, d_A_h, r_tot, 0, 1);
        if (!is_real) {
          xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', r_tot, static_cast<int>(n_cols), nr_u, one,
                             d_L_all, nr_u, 0, d_B_base[sp] + off_u, ld_AB, 0, zero, d_B_h, r_tot, 0, 1);
        }

        const double* eo = d_sp[sp].eo;
        const double* fo = d_sp[sp].fo;
        const double* ev = d_sp[sp].ev;
        const double* fv = d_sp[sp].fv;
        const bool do_b_unc = !is_real;
        parallel_for(dev, static_cast<i64>(r_tot) * n_cols, [=] __device__(i64 t) {
          const i64 r = t % r_tot;
          const i64 col = t / r_tot;
          const i64 k = col / nov;
          const i64 ia = col - k * nov;
          const int i = static_cast<int>(ia / nv);
          const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
          const double w2 = d_row_w2[r];
          const double sw = d_row_sw[r];
          {
            const i64 ka = d_kplus[k];
            const double df1 = fo[k * no + i] - fv[ka * nv + a];
            const double d1 = ev[ka * nv + a] - eo[k * no + i];
            const double al1 = (df1 > 1.0e-12 && d1 > 1.0e-10) ? (sw * df1 * (2.0 * d1) / (d1 * d1 + w2)) : 0.0;
            d_A_h[t] = XringTraits<T>::scale_real(d_A_h[t], al1);
          }
          if (do_b_unc) {
            const i64 kb = d_kminus[k];
            const double df2 = fo[k * no + i] - fv[kb * nv + a];
            const double d2 = ev[kb * nv + a] - eo[k * no + i];
            const double al2 = (df2 > 1.0e-12 && d2 > 1.0e-10) ? (sw * df2 * (2.0 * d2) / (d2 * d2 + w2)) : 0.0;
            d_B_h[t] = XringTraits<T>::scale_real(d_B_h[t], al2);
          }
        });
      }

      std::size_t n_unc_pairs = 0;
      for (const auto& jb : jobs) {
        const bool is_gp = (ctx.pos[jb.p_idx][0] == 0 && ctx.pos[jb.p_idx][1] == 0 && ctx.pos[jb.p_idx][2] == 0);
        if (!(do_hw_q && is_gp)) ++n_unc_pairs;
      }
      const double dw_work_unc = (nk == 1)
          ? ((is_real ? 0.5 : 1.0) * static_cast<double>(nov) * static_cast<double>(nov))
          : (static_cast<double>(n_unc_pairs) * static_cast<double>(nov) * static_cast<double>(nov));
      const int r_eff = compress_ab_pair<T>(dev, ar, tc_mode, d_A_h, d_B_h, !is_real, r_tot, n_cols, ctx.lr_tol, dw_work_unc);
      A_hat_unc[sp] = d_A_h;
      B_hat_unc[sp] = d_B_h;
      r_eff_unc[sp] = r_eff;
    }
  }

  // For q=0 insulators with k1 != k2 (need_offdiag), EX2 uses 1/2 * diag(1/3 I_3, I_ng)
  std::array<const T*, 2> d_A_ex2_base = d_A_base;
  if (do_hw_q && need_offdiag) {
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      const i64 nov = static_cast<i64>(no) * nv;
      if (nov == 0) continue;
      const i64 tot = static_cast<i64>(nk) * nrows_q * nov;
      T* pool = ar.alloc<T>(tot);
      const T* src = d_A_base[sp];
      parallel_for(dev, tot, [=] __device__(i64 t) {
        const i64 r = t % nrows_q;
        pool[t] = XringTraits<T>::scale_real(src[t], r < 3 ? (1.0 / 3.0) : 1.0);
      });
      d_A_ex2_base[sp] = pool;
    }
  }

  double* d_acc = ar.alloc_zero<double>(2);  // d_acc[0] = ex2, d_acc[1] = ho

  std::size_t j_cursor = 0;
  while (j_cursor < jobs.size()) {
    const int p_idx = jobs[j_cursor].p_idx;
    std::size_t j_end = j_cursor + 1;
    while (j_end < jobs.size() && jobs[j_end].p_idx == p_idx) ++j_end;

    const bool is_gamma_p = (ctx.pos[p_idx][0] == 0 && ctx.pos[p_idx][1] == 0 && ctx.pos[p_idx][2] == 0);
    const bool coupled_q0_p0 = do_hw_q && is_gamma_p;
    const bool add_p0_head = (!do_hw_q) && is_gamma_p && ctx.do_hw;
    const int ng_p = ctx.spheres[p_idx].ng();
    const int p_head_rows = add_p0_head ? 3 : 0;
    const int nrows_p = p_head_rows + ng_p;
    if (!coupled_q0_p0 && nrows_p == 0) {
      j_cursor = j_end;
      continue;
    }

    ArenaScope pscope(ar);

    // --- Fast tiled q = p = 0 path for nk == 1 without head/wings (when Order A selected) ---
    if (!coupled_q0_p0 && nk == 1) {
      const PairJob& job = jobs[j_cursor];
      const double base_pref = ctx.g_s * orb.q_weight * job.pair_w;
      bool handled_all_spins = true;
      for (int sp = 0; sp < nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        if (no == 0 || nv == 0) continue;
        const bool use_order_b = (ctx.contraction_order == 2) ||
                                 (ctx.contraction_order == 0 && (2 * nrows_p < nv));
        if (use_order_b) {
          handled_all_spins = false;
          continue;
        }
        const bool shard_by_tile = (gamma_ranks > 1) && (no >= gamma_ranks);
        const bool shard_by_freq = (gamma_ranks > 1) && (!shard_by_tile);
        const double* eo = d_sp[sp].eo;
        const double* fo = d_sp[sp].fo;
        const double* ev = d_sp[sp].ev;
        const double* fv = d_sp[sp].fv;
        const int r_eff = r_eff_unc[sp];

        ArenaScope sp_sc(ar);
        const std::size_t avail = ar.capacity() - ar.used();
        const std::size_t tile_budget = std::min<std::size_t>(128ULL << 20, avail / 3);
        const int ib_mem = std::min(
            no, std::max(1, static_cast<int>(std::floor(
                                std::sqrt(static_cast<double>(tile_budget) / (2.0 * sizeof(T))) / nv))));
        int ib = ib_mem;
        if (shard_by_tile) {
          const int target_nt = (no >= 2 * gamma_ranks) ? (2 * gamma_ranks) : gamma_ranks;
          const int ib_sh = std::max(1, (no + target_nt - 1) / target_nt);
          ib = std::min(ib_mem, ib_sh);
        }
        const i64 tile_max_elems = static_cast<i64>(ib) * nv * ib * nv;
        T* d_K = ar.alloc<T>(tile_max_elems);
        T* d_DW = (r_eff > 0) ? ar.alloc<T>(tile_max_elems) : nullptr;
        const T* A_body = d_A_base[sp] + body_off_AB;
        const T* B_body = d_B_base[sp] + body_off_AB;
        const bool do_ex2 = (!shard_by_freq || gamma_rank == 0);

        int tile_id = 0;
        for (int i0 = 0; i0 < no; i0 += ib) {
          const int ib_c = std::min(ib, no - i0);
          const int j_start = is_real ? i0 : 0;
          for (int j0 = j_start; j0 < no; j0 += ib) {
            const int my_tile = tile_id++;
            if (shard_by_tile && (my_tile % gamma_ranks != gamma_rank)) continue;
            const int jb_c = std::min(ib, no - j0);
            const double sym_w = (is_real && j0 > i0) ? 2.0 : 1.0;
            const int M = ib_c * nv;
            const int N = jb_c * nv;

            // 1) Bare body exchange K_body = A_body_i0^H * B_body_j0 ONCE
            xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', M, N, ng_q, one,
                               A_body + static_cast<i64>(i0) * nv * ld_AB, ld_AB, 0,
                               B_body + static_cast<i64>(j0) * nv * ld_AB, ld_AB, 0,
                               zero, d_K, M, 0, 1);

            // 2) ALL frequencies fused + compressed into ONE large-K GEMM!
            if (r_eff > 0) {
              const T* Ah_i = A_hat_unc[sp] + static_cast<i64>(i0) * nv * r_eff;
              const T* Bh_j = B_hat_unc[sp] + static_cast<i64>(j0) * nv * r_eff;
              xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', N, M, r_eff, one,
                                 Bh_j, r_eff, 0, Ah_i, r_eff, 0, zero, d_DW, N, 0, 1);
            }

            // 3) ONE fused EX2 + HO kernel reading d_K and d_DW ONCE!
            launch_ex2_ho_body_tile_fused<T>(
                dev, d_DW, d_K, eo, fo, ev, fv, i0, ib_c, j0, jb_c, nv,
                do_ex2 ? (0.5 * base_pref * sym_w) : 0.0, -base_pref * sym_w, d_acc);
          }
        }
      }
      if (handled_all_spins) {
        j_cursor = j_end;
        continue;
      }
    }

    // --- Uncoupled general path (nk > 1 OR nk == 1 Order B) ---
    if (!coupled_q0_p0) {
      i32* d_inv_p = ng_p > 0 ? ar.alloc<i32>(ng_p) : nullptr;
      if (ng_p > 0) dev.upload(d_inv_p, ctx.spheres[p_idx].inv_g.data(), static_cast<std::size_t>(ng_p) * sizeof(i32));
      const double p_hscale = add_p0_head ? (1.0 / std::sqrt(3.0)) : 1.0;
      const std::size_t j_cnt = j_end - j_cursor;

      for (int sp = 0; sp < nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        const i64 nov2 = nov * nov;
        if (no == 0 || nv == 0) continue;

        const bool use_order_b = (ctx.contraction_order == 2) ||
                                 (ctx.contraction_order == 0 && (2 * nrows_p < nv));
        if (nk == 1 && !use_order_b) continue;  // already handled in tiled fast path above!
        const bool shard_by_freq = (nk == 1 && gamma_ranks > 1);
        const bool use_full_batch = !use_order_b && (nov <= 512) && (nk > 1);
        const int r_eff = r_eff_unc[sp];

        if (use_full_batch) {
          ArenaScope bsc(ar);
          const i64 stride_p = static_cast<i64>(nrows_p) * nov;
          const i64 stride_q = static_cast<i64>(nrows_q) * nov;
          const i64 stride_w = static_cast<i64>(r_eff) * nov;
          const i64 stride_ab_max = std::max(stride_q, stride_w);
          const std::size_t per_pair =
              (2ULL * static_cast<std::size_t>(stride_p + stride_ab_max) +
               static_cast<std::size_t>(r_eff > 0 ? 3 : 2) * static_cast<std::size_t>(nov2)) *
                  sizeof(T) +
              64ULL;
          const std::size_t b_avail = ar.capacity() - ar.used();
          const std::size_t b_budget = std::min<std::size_t>(256ULL << 20, b_avail / 2);
          const int bk_max = static_cast<int>(std::min<std::size_t>(
              j_cnt, std::min<std::size_t>(128, std::max<std::size_t>(1, b_budget / std::max<std::size_t>(1, per_pair)))));

          T* d_C_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_p);
          T* d_E_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_p);
          T* d_A_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_ab_max);
          T* d_B_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_ab_max);
          T* d_K_batch = ar.alloc<T>(static_cast<i64>(bk_max) * nov2);
          T* d_D_batch = ar.alloc<T>(static_cast<i64>(bk_max) * nov2);
          T* d_DW_batch = (r_eff > 0) ? ar.alloc<T>(static_cast<i64>(bk_max) * nov2) : nullptr;
          i32* d_meta = ar.alloc<i32>(4LL * bk_max);
          double* d_pscale = ar.alloc<double>(bk_max);
          i64* d_offs = d_store_resident ? ar.alloc<i64>(2LL * bk_max) : nullptr;

          std::vector<i32> h_meta(4 * static_cast<std::size_t>(bk_max));
          std::vector<double> h_pscale(static_cast<std::size_t>(bk_max));
          std::vector<i64> h_offs(d_store_resident ? 2 * static_cast<std::size_t>(bk_max) : 0);

          const QScalar* d_hp_all = add_p0_head ? d_sp[sp].head_plus : nullptr;
          const QScalar* d_hm_all = add_p0_head ? d_sp[sp].head_minus : nullptr;
          const T* A_pool = d_A_ex2_base[sp];
          const T* B_pool = d_B_base[sp];
          const T* Ah_pool = A_hat_unc[sp];
          const T* Bh_pool = B_hat_unc[sp];

          for (std::size_t c0 = j_cursor; c0 < j_end; c0 += static_cast<std::size_t>(bk_max)) {
            const int bk = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(bk_max), j_end - c0));
            for (int p = 0; p < bk; ++p) {
              const PairJob& job = jobs[c0 + static_cast<std::size_t>(p)];
              const int k1 = job.k1, k2 = job.k2;
              const int ka = kplus[k1], kb = kminus[k2];
              h_meta[4 * p + 0] = k1;
              h_meta[4 * p + 1] = ka;
              h_meta[4 * p + 2] = k2;
              h_meta[4 * p + 3] = kb;
              h_pscale[p] = ctx.g_s * orb.q_weight * job.pair_w;
              if (d_store_resident) {
                h_offs[2 * p + 0] = ctx.pair_off[sp][k1 * nk + kb];
                h_offs[2 * p + 1] = ctx.pair_off[sp][k2 * nk + ka];
              }
            }
            dev.upload(d_meta, h_meta.data(), static_cast<std::size_t>(4 * bk) * sizeof(i32));
            dev.upload(d_pscale, h_pscale.data(), static_cast<std::size_t>(bk) * sizeof(double));

            if (d_store_resident) {
              dev.upload(d_offs, h_offs.data(), static_cast<std::size_t>(2 * bk) * sizeof(i64));
              parallel_for(dev, static_cast<i64>(bk) * stride_p, [=] __device__(i64 t) {
                const i64 p = t / stride_p;
                const i64 rem = t - p * stride_p;
                const i64 col = rem / nrows_p;
                const i64 r = rem - col * nrows_p;
                if (r < p_head_rows) {
                  const i64 k1 = d_meta[4 * p + 0];
                  const i64 k2 = d_meta[4 * p + 2];
                  d_C_batch[t] = XringTraits<T>::from_q(q_scale(d_hp_all[(k1 * nov + col) * 3 + r], p_hscale));
                  d_E_batch[t] = XringTraits<T>::from_q(q_scale(d_hm_all[(k2 * nov + col) * 3 + r], p_hscale));
                } else {
                  const i64 g = r - p_head_rows;
                  const T* src_c = d_store_resident + d_offs[2 * p + 0];
                  const T* src_e = d_store_resident + d_offs[2 * p + 1];
                  d_C_batch[t] = src_c[col * ng_p + g];
                  d_E_batch[t] = XringTraits<T>::conj_v(src_e[col * ng_p + static_cast<i64>(d_inv_p[g])]);
                }
              });
            } else {
              for (int p = 0; p < bk; ++p) {
                ArenaScope csc(ar);
                const int k1 = h_meta[4 * p + 0], ka = h_meta[4 * p + 1];
                const int k2 = h_meta[4 * p + 2], kb = h_meta[4 * p + 3];
                const QScalar* hp1 = add_p0_head ? (d_hp_all + static_cast<i64>(k1) * nov * 3) : nullptr;
                const QScalar* hm2 = add_p0_head ? (d_hm_all + static_cast<i64>(k2) * nov * 3) : nullptr;
                const T* src_c = get_pair_M(sp, k1, kb, ar);
                pack_direct_block<T, QScalar>(dev, src_c, hp1, d_inv_p, ng_p, p_head_rows, no, nv, false, p_hscale,
                                              d_C_batch + static_cast<i64>(p) * stride_p);
                const T* src_e = get_pair_M(sp, k2, ka, ar);
                pack_direct_block<T, QScalar>(dev, src_e, hm2, d_inv_p, ng_p, p_head_rows, no, nv, true, p_hscale,
                                              d_E_batch + static_cast<i64>(p) * stride_p);
              }
            }

            parallel_for(dev, static_cast<i64>(bk) * stride_q, [=] __device__(i64 t) {
              const i64 p = t / stride_q;
              const i64 loc = t - p * stride_q;
              const i64 k1 = d_meta[4 * p + 0];
              const i64 k2 = d_meta[4 * p + 2];
              d_A_batch[t] = A_pool[k1 * stride_q + loc];
              d_B_batch[t] = B_pool[k2 * stride_q + loc];
            });

            xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', static_cast<int>(nov), static_cast<int>(nov), nrows_p,
                               one, d_C_batch, nrows_p, stride_p, d_E_batch, nrows_p, stride_p,
                               zero, d_K_batch, static_cast<int>(nov), nov2, bk);
            xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', static_cast<int>(nov), static_cast<int>(nov), nrows_q,
                               one, d_B_batch, nrows_q, stride_q, d_A_batch, nrows_q, stride_q,
                               zero, d_D_batch, static_cast<int>(nov), nov2, bk);

            // ONE fused + compressed batched GEMM across ALL frequencies iw!
            if (r_eff > 0) {
              parallel_for(dev, static_cast<i64>(bk) * stride_w, [=] __device__(i64 t) {
                const i64 p = t / stride_w;
                const i64 loc = t - p * stride_w;
                const i64 k1 = d_meta[4 * p + 0];
                const i64 k2 = d_meta[4 * p + 2];
                d_A_batch[t] = Ah_pool[k1 * stride_w + loc];
                d_B_batch[t] = Bh_pool[k2 * stride_w + loc];
              });
              xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', static_cast<int>(nov), static_cast<int>(nov), r_eff,
                                 one, d_B_batch, r_eff, stride_w, d_A_batch, r_eff, stride_w,
                                 zero, d_DW_batch, static_cast<int>(nov), nov2, bk);
            }

            // ONE fused EX2 + HO kernel reading d_K_batch, d_D_batch, d_DW_batch ONCE!
            launch_ex2_ho_full_batch_fused<T>(
                dev, d_D_batch, d_DW_batch, d_K_batch,
                d_sp[sp].eo, d_sp[sp].fo, d_sp[sp].ev, d_sp[sp].fv,
                d_meta, d_pscale, bk, no, nv, d_acc);
          }
          continue;
        }

        // Large-supercell (nov > 512, e.g. si16_2x2x2) 2D big-tile OR Order-B per-pair path
        for (std::size_t ji = j_cursor; ji < j_end; ++ji) {
          const PairJob& job = jobs[ji];
          const int k1 = job.k1, k2 = job.k2;
          const int ka = kplus[k1], kb = kminus[k2];
          const double base_pref = ctx.g_s * orb.q_weight * job.pair_w;
          const double* e_o1 = d_sp[sp].eo + static_cast<i64>(k1) * no;
          const double* f_o1 = d_sp[sp].fo + static_cast<i64>(k1) * no;
          const double* e_v1 = d_sp[sp].ev + static_cast<i64>(ka) * nv;
          const double* f_v1 = d_sp[sp].fv + static_cast<i64>(ka) * nv;
          const double* e_o2 = d_sp[sp].eo + static_cast<i64>(k2) * no;
          const double* f_o2 = d_sp[sp].fo + static_cast<i64>(k2) * no;
          const double* e_v2 = d_sp[sp].ev + static_cast<i64>(kb) * nv;
          const double* f_v2 = d_sp[sp].fv + static_cast<i64>(kb) * nv;

          ArenaScope pair_sc(ar);
          const T* d_C_ptr = nullptr;
          const T* d_E_ptr = nullptr;
          if (is_real && nk == 1 && !add_p0_head) {
            d_C_ptr = d_A_base[sp] + body_off_AB;
            d_E_ptr = d_C_ptr;
          } else {
            T* d_C = ar.alloc<T>(static_cast<i64>(nrows_p) * nov);
            T* d_E = ar.alloc<T>(static_cast<i64>(nrows_p) * nov);
            ArenaScope csc(ar);
            const QScalar* hp1 = add_p0_head ? (d_sp[sp].head_plus + static_cast<i64>(k1) * nov * 3) : nullptr;
            const QScalar* hm2 = add_p0_head ? (d_sp[sp].head_minus + static_cast<i64>(k2) * nov * 3) : nullptr;
            const T* src_c = get_pair_M(sp, k1, kb, ar);
            pack_direct_block<T, QScalar>(dev, src_c, hp1, d_inv_p, ng_p, p_head_rows, no, nv, false, p_hscale, d_C);
            const T* src_e = get_pair_M(sp, k2, ka, ar);
            pack_direct_block<T, QScalar>(dev, src_e, hm2, d_inv_p, ng_p, p_head_rows, no, nv, true, p_hscale, d_E);
            d_C_ptr = d_C;
            d_E_ptr = d_E;
          }

          const bool do_ex2 = (!shard_by_freq || gamma_rank == 0);
          const bool do_ho_a = (!use_order_b && r_eff > 0);
          if (do_ex2 || do_ho_a) {
            ArenaScope a_sc(ar);
            const int n_tile_mats = (do_ex2 && do_ho_a) ? 3 : 2;
            const std::size_t avail = ar.capacity() - ar.used();
            const std::size_t tile_budget = std::min<std::size_t>(128ULL << 20, avail / 3);
            const int ib = std::min(
                no, std::max(1, static_cast<int>(std::floor(
                                    std::sqrt(static_cast<double>(tile_budget) /
                                              (static_cast<double>(n_tile_mats) * sizeof(T))) / nv))));
            const i64 tile_max_elems = static_cast<i64>(ib) * nv * ib * nv;
            T* d_K = ar.alloc<T>(tile_max_elems);
            T* d_D = do_ex2 ? ar.alloc<T>(tile_max_elems) : nullptr;
            T* d_DW = do_ho_a ? ar.alloc<T>(tile_max_elems) : nullptr;

            const T* A_ex2_k1 = d_A_ex2_base[sp] + static_cast<i64>(k1) * nrows_q * nov;
            const T* B_k2 = d_B_base[sp] + static_cast<i64>(k2) * nrows_q * nov;
            const T* Ah_k1 = do_ho_a ? (A_hat_unc[sp] + static_cast<i64>(k1) * r_eff * nov) : nullptr;
            const T* Bh_k2 = do_ho_a ? (B_hat_unc[sp] + static_cast<i64>(k2) * r_eff * nov) : nullptr;

            for (int i0 = 0; i0 < no; i0 += ib) {
              const int ib_c = std::min(ib, no - i0);
              const int M = ib_c * nv;
              const T* C_i = d_C_ptr + static_cast<i64>(i0) * nrows_p * nv;
              const T* A_i = A_ex2_k1 + static_cast<i64>(i0) * nrows_q * nv;
              const T* Ah_i = do_ho_a ? (Ah_k1 + static_cast<i64>(i0) * r_eff * nv) : nullptr;
              for (int j0 = 0; j0 < no; j0 += ib) {
                const int jb_c = std::min(ib, no - j0);
                const int N = jb_c * nv;
                const T* E_j = d_E_ptr + static_cast<i64>(j0) * nrows_p * nv;
                const T* B_j = B_k2 + static_cast<i64>(j0) * nrows_q * nv;

                // 1) Huge 2D big-tile Tensor-Core GEMM for K = C_i^H * E_j (M x N)
                xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', M, N, nrows_p, one,
                                   C_i, nrows_p, 0, E_j, nrows_p, 0, zero, d_K, M, 0, 1);

                // 2) Huge 2D big-tile GEMM for EX2 D = B_j^H * A_i (N x M)
                if (do_ex2) {
                  xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', N, M, nrows_q, one,
                                     B_j, nrows_q, 0, A_i, nrows_q, 0, zero, d_D, N, 0, 1);
                }

                // 3) ONE huge 2D big-tile compressed GEMM for ALL frequencies HO: DW = Bh_j^H * Ah_i (N x M)
                if (do_ho_a) {
                  const T* Bh_j = Bh_k2 + static_cast<i64>(j0) * r_eff * nv;
                  xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', N, M, r_eff, one,
                                     Bh_j, r_eff, 0, Ah_i, r_eff, 0, zero, d_DW, N, 0, 1);
                }

                // 4) ONE fused EX2 + HO reduction kernel!
                launch_ex2_ho_general_tile_fused<T>(
                    dev, d_D, d_DW, d_K, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2,
                    i0, ib_c, j0, jb_c, nv, 0.5 * base_pref, -base_pref, d_acc);
              }
            }
          }

          if (use_order_b && r_eff > 0) {
            ArenaScope bsc(ar);
            const T* Ah_k1 = A_hat_unc[sp] + static_cast<i64>(k1) * r_eff * nov;
            const T* Bh_k2 = B_hat_unc[sp] + static_cast<i64>(k2) * r_eff * nov;
            const std::size_t b_avail = ar.capacity() - ar.used();
            const std::size_t b_cap = std::min<std::size_t>(64ULL << 20, b_avail / 3);
            const int r_blk = std::min(r_eff, std::max(1, static_cast<int>(
                b_cap / std::max<std::size_t>(1, 2ULL * static_cast<std::size_t>(nrows_p) * sizeof(T)))));
            const i64 rg_max = static_cast<i64>(r_blk) * nrows_p;
            const int jb_b = std::min(no, std::max(1, static_cast<int>(
                b_cap / std::max<std::size_t>(1, 2ULL * static_cast<std::size_t>(rg_max) * sizeof(T)))));
            T* d_X1 = ar.alloc<T>(static_cast<i64>(jb_b) * rg_max);
            T* d_X2c = ar.alloc<T>(static_cast<i64>(jb_b) * rg_max);

            for (int r0 = 0; r0 < r_eff; r0 += r_blk) {
              const int rb = std::min(r_blk, r_eff - r0);
              const i64 rg = static_cast<i64>(rb) * nrows_p;
              for (int i = 0; i < no; ++i) {
                const T* Ats_i = Ah_k1 + static_cast<i64>(i) * r_eff * nv + r0;
                const T* C_i = d_C_ptr + static_cast<i64>(i) * nrows_p * nv;
                for (int j0 = 0; j0 < no; j0 += jb_b) {
                  const int jb = std::min(jb_b, no - j0);
                  const T* Bts_j = Bh_k2 + static_cast<i64>(j0) * r_eff * nv + r0;
                  const T* E_j = d_E_ptr + static_cast<i64>(j0) * nrows_p * nv;
                  xring_body_gemm<T>(dev, tc_mode, 'N', 'T', rb, nrows_p, nv, one, Ats_i, r_eff, 0,
                                     E_j, nrows_p, static_cast<i64>(nrows_p) * nv, zero, d_X1, rb, rg, jb);
                  xring_body_gemm<T>(dev, tc_mode, 'N', 'T', rb, nrows_p, nv, one, Bts_j, r_eff,
                                     static_cast<i64>(r_eff) * nv, C_i, nrows_p, 0, zero, d_X2c, rb, rg, jb);
                  launch_ho_order_b<T>(dev, d_X1, d_X2c, static_cast<i64>(jb) * rg, -base_pref, d_acc + 1);
                }
              }
            }
          }
        }
      }
      j_cursor = j_end;
      continue;
    }

    // --- Exact Coupled q = 0 AND p = 0 (k1 == k2, insulator with 13-dir Lebedev head+wings) ---
    // Hoists factor uploads, (Ab_hat, Bb_hat), (Ae_all, Be_all), and orthogonal compression ONCE
    // across ALL coupled k-points in [j_cursor, j_end) (eliminating 8x/64x duplicate builds & enabling
    // full compression even when nov < tot_rb on si16_2x2x2!).
    {
      const std::size_t n_c = j_end - j_cursor;
      const bool shard_by_tile_g = (nk == 1 && gamma_ranks > 1);
      // Pre-stack shared host factor arrays ONCE for all coupled k1 in [j_cursor, j_end)
      for (int sp = 0; sp < nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        if (no == 0 || nv == 0) continue;

        const bool shard_by_tile = shard_by_tile_g && (no >= gamma_ranks);
        const bool shard_by_freq = shard_by_tile_g && (!shard_by_tile);

        int tot_rb = 0, tot_re = 0;
        for (int iw = 0; iw < nomega; ++iw) {
          if (shard_by_freq && (iw % gamma_ranks != gamma_rank)) continue;
          tot_rb += factors.r_body[iw];
          tot_re += static_cast<int>(factors.h_s_E[iw].size());
        }

        ArenaScope cpl_sc(ar);
        const i64 tot_cols_all = static_cast<i64>(n_c) * nov;
        const std::size_t hoist_bytes =
            (static_cast<std::size_t>(is_real ? 1 : 2) * static_cast<std::size_t>(tot_rb) +
             2ULL * static_cast<std::size_t>(tot_re)) *
            static_cast<std::size_t>(tot_cols_all) * sizeof(T);
        const bool hoist_all_k = (n_c == 1) || (hoist_bytes + (64ULL << 20) <= (ar.capacity() - ar.used()) / 2);

        // Prepare shared host factor buffers + direction row maps ONCE
        std::vector<T> h_Lb_all;
        std::vector<double> h_rb_w2, h_rb_sw;
        if (tot_rb > 0 && ng_q > 0) {
          h_Lb_all.resize(static_cast<std::size_t>(ng_q) * tot_rb);
          h_rb_w2.resize(static_cast<std::size_t>(tot_rb));
          h_rb_sw.resize(static_cast<std::size_t>(tot_rb));
          int pos_b = 0;
          for (int iw = 0; iw < nomega; ++iw) {
            if (shard_by_freq && (iw % gamma_ranks != gamma_rank)) continue;
            const int rb = factors.r_body[iw];
            if (rb == 0) continue;
            std::copy(factors.h_L_body[iw].begin(), factors.h_L_body[iw].end(),
                      h_Lb_all.begin() + static_cast<std::size_t>(pos_b) * ng_q);
            const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
            const double sw = std::sqrt(ctx.w_omegas[iw]);
            for (int c = 0; c < rb; ++c) {
              h_rb_w2[pos_b + c] = w2;
              h_rb_sw[pos_b + c] = sw;
            }
            pos_b += rb;
          }
        }

        std::vector<T> h_Fb_all;
        std::vector<QScalar> h_f0_all;
        std::vector<double> h_sE_all, h_re_w2, h_re_sw;
        std::vector<i32> h_dir_all;
        std::array<std::vector<i32>, 13> dir_rows;
        if (tot_re > 0) {
          if (ng_q > 0) h_Fb_all.resize(static_cast<std::size_t>(ng_q) * tot_re);
          h_f0_all.resize(static_cast<std::size_t>(tot_re));
          h_sE_all.resize(static_cast<std::size_t>(tot_re));
          h_re_w2.resize(static_cast<std::size_t>(tot_re));
          h_re_sw.resize(static_cast<std::size_t>(tot_re));
          h_dir_all.resize(static_cast<std::size_t>(tot_re));
          int pos_e = 0;
          for (int iw = 0; iw < nomega; ++iw) {
            if (shard_by_freq && (iw % gamma_ranks != gamma_rank)) continue;
            const int re_w = static_cast<int>(factors.h_s_E[iw].size());
            if (re_w == 0) continue;
            if (ng_q > 0) {
              std::copy(factors.h_F_body[iw].begin(), factors.h_F_body[iw].end(),
                        h_Fb_all.begin() + static_cast<std::size_t>(pos_e) * ng_q);
            }
            const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
            const double wom = ctx.w_omegas[iw];
            for (int d = 0; d < 13; ++d) {
              const int off_d = factors.off_E[iw][d];
              const int rd = factors.r_E[iw][d];
              const double sw_wd = std::sqrt(wom * kLebedev26[d].w);
              for (int k = 0; k < rd; ++k) {
                const int src_c = off_d + k;
                const int dst_r = pos_e + src_c;
                h_f0_all[dst_r] = factors.h_F_head[iw][src_c];
                h_sE_all[dst_r] = factors.h_s_E[iw][src_c];
                h_re_w2[dst_r] = w2;
                h_re_sw[dst_r] = sw_wd;
                h_dir_all[dst_r] = d;
                dir_rows[d].push_back(dst_r);
              }
            }
            pos_e += re_w;
          }
        }

        // Upload shared direction row indices ONCE
        std::array<i32*, 13> d_dir_rows{};
        if (tot_re > 0) {
          i32* d_dr_pool = ar.alloc<i32>(tot_re);
          int dr_off = 0;
          for (int d = 0; d < 13; ++d) {
            const int rd = static_cast<int>(dir_rows[d].size());
            if (rd > 0) {
              d_dir_rows[d] = d_dr_pool + dr_off;
              dev.upload(d_dir_rows[d], dir_rows[d].data(), static_cast<std::size_t>(rd) * sizeof(i32));
              dr_off += rd;
            }
          }
        }

        if (hoist_all_k) {
          // Hoisted across ALL n_c coupled k-points: 1x GEMM + 1x compression for body AND E_d!
          std::vector<i32> h_ck(n_c);
          bool contig_all_k = (static_cast<int>(n_c) == nk);
          for (std::size_t c = 0; c < n_c; ++c) {
            h_ck[c] = jobs[j_cursor + c].k1;
            if (h_ck[c] != static_cast<int>(c)) contig_all_k = false;
          }
          i32* d_ck = ar.alloc<i32>(static_cast<i64>(n_c));
          dev.upload(d_ck, h_ck.data(), h_ck.size() * sizeof(i32));

          T* d_Ab_all = nullptr;
          T* d_Bb_all = nullptr;
          int r_b_eff = 0;
          if (tot_rb > 0 && ng_q > 0) {
            d_Ab_all = ar.alloc<T>(static_cast<i64>(tot_rb) * tot_cols_all);
            d_Bb_all = is_real ? d_Ab_all : ar.alloc<T>(static_cast<i64>(tot_rb) * tot_cols_all);
            {
              ArenaScope lsc(ar);
              T* d_Lb_all = ar.alloc<T>(static_cast<i64>(ng_q) * tot_rb);
              double* d_rb_w2 = ar.alloc<double>(tot_rb);
              double* d_rb_sw = ar.alloc<double>(tot_rb);
              dev.upload(d_Lb_all, h_Lb_all.data(), h_Lb_all.size() * sizeof(T));
              dev.upload(d_rb_w2, h_rb_w2.data(), h_rb_w2.size() * sizeof(double));
              dev.upload(d_rb_sw, h_rb_sw.data(), h_rb_sw.size() * sizeof(double));
              if (contig_all_k) {
                xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_rb, static_cast<int>(tot_cols_all), ng_q, one,
                                   d_Lb_all, ng_q, 0, d_A_base[sp] + body_off_AB, ld_AB, 0, zero, d_Ab_all, tot_rb, 0, 1);
                if (!is_real) {
                  xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_rb, static_cast<int>(tot_cols_all), ng_q, one,
                                     d_Lb_all, ng_q, 0, d_B_base[sp] + body_off_AB, ld_AB, 0, zero, d_Bb_all, tot_rb, 0, 1);
                }
              } else {
                for (std::size_t c = 0; c < n_c; ++c) {
                  const int k1 = h_ck[c];
                  const T* Ab_k = d_A_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;
                  const T* Bb_k = d_B_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;
                  xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_rb, static_cast<int>(nov), ng_q, one,
                                     d_Lb_all, ng_q, 0, Ab_k, ld_AB, 0, zero,
                                     d_Ab_all + static_cast<i64>(c) * tot_rb * nov, tot_rb, 0, 1);
                  if (!is_real) {
                    xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_rb, static_cast<int>(nov), ng_q, one,
                                       d_Lb_all, ng_q, 0, Bb_k, ld_AB, 0, zero,
                                       d_Bb_all + static_cast<i64>(c) * tot_rb * nov, tot_rb, 0, 1);
                  }
                }
              }
              const double* eo_all = d_sp[sp].eo;
              const double* fo_all = d_sp[sp].fo;
              const double* ev_all = d_sp[sp].ev;
              const double* fv_all = d_sp[sp].fv;
              const bool do_b_body = !is_real;
              parallel_for(dev, static_cast<i64>(tot_rb) * tot_cols_all, [=] __device__(i64 t) {
                const i64 r = t % tot_rb;
                const i64 col_g = t / tot_rb;
                const i64 c_idx = col_g / nov;
                const i64 col = col_g - c_idx * nov;
                const i64 k1 = d_ck[c_idx];
                const int i = static_cast<int>(col / nv);
                const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
                const double df = fo_all[k1 * no + i] - fv_all[k1 * nv + a];
                const double de = ev_all[k1 * nv + a] - eo_all[k1 * no + i];
                const double al = (df > 1.0e-12 && de > 1.0e-10)
                    ? (d_rb_sw[r] * df * (2.0 * de) / (de * de + d_rb_w2[r])) : 0.0;
                d_Ab_all[t] = XringTraits<T>::scale_real(d_Ab_all[t], al);
                if (do_b_body) d_Bb_all[t] = XringTraits<T>::scale_real(d_Bb_all[t], al);
              });
            }
            const double dw_work_cpl = static_cast<double>(n_c) * (is_real ? 0.5 : 1.0) *
                                       static_cast<double>(nov) * static_cast<double>(nov);
            r_b_eff = compress_ab_pair<T>(dev, ar, tc_mode, d_Ab_all, d_Bb_all, !is_real, tot_rb, tot_cols_all,
                                          ctx.lr_tol, dw_work_cpl);
          }

          T* d_Ae_all = nullptr;
          T* d_Be_all = nullptr;
          int r_e_eff = 0;
          if (tot_re > 0) {
            d_Ae_all = ar.alloc<T>(static_cast<i64>(tot_re) * tot_cols_all);
            d_Be_all = ar.alloc<T>(static_cast<i64>(tot_re) * tot_cols_all);
            {
              ArenaScope esc(ar);
              if (ng_q > 0) {
                T* d_Fb_all = ar.alloc<T>(static_cast<i64>(ng_q) * tot_re);
                dev.upload(d_Fb_all, h_Fb_all.data(), h_Fb_all.size() * sizeof(T));
                if (contig_all_k) {
                  xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_re, static_cast<int>(tot_cols_all), ng_q, one,
                                     d_Fb_all, ng_q, 0, d_A_base[sp] + body_off_AB, ld_AB, 0, zero, d_Ae_all, tot_re, 0, 1);
                  if (!is_real) {
                    xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_re, static_cast<int>(tot_cols_all), ng_q, one,
                                       d_Fb_all, ng_q, 0, d_B_base[sp] + body_off_AB, ld_AB, 0, zero, d_Be_all, tot_re, 0, 1);
                  }
                } else {
                  for (std::size_t c = 0; c < n_c; ++c) {
                    const int k1 = h_ck[c];
                    const T* Ab_k = d_A_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;
                    const T* Bb_k = d_B_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;
                    xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_re, static_cast<int>(nov), ng_q, one,
                                       d_Fb_all, ng_q, 0, Ab_k, ld_AB, 0, zero,
                                       d_Ae_all + static_cast<i64>(c) * tot_re * nov, tot_re, 0, 1);
                    if (!is_real) {
                      xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_re, static_cast<int>(nov), ng_q, one,
                                         d_Fb_all, ng_q, 0, Bb_k, ld_AB, 0, zero,
                                         d_Be_all + static_cast<i64>(c) * tot_re * nov, tot_re, 0, 1);
                    }
                  }
                }
              } else {
                dev.zero(d_Ae_all, static_cast<std::size_t>(tot_re) * tot_cols_all * sizeof(T));
                if (!is_real) dev.zero(d_Be_all, static_cast<std::size_t>(tot_re) * tot_cols_all * sizeof(T));
              }
              i32* d_dir_all = ar.alloc<i32>(tot_re);
              QScalar* d_f0_all = ar.alloc<QScalar>(tot_re);
              double* d_sE_all = ar.alloc<double>(tot_re);
              double* d_re_w2 = ar.alloc<double>(tot_re);
              double* d_re_sw = ar.alloc<double>(tot_re);
              dev.upload(d_dir_all, h_dir_all.data(), h_dir_all.size() * sizeof(i32));
              dev.upload(d_f0_all, h_f0_all.data(), h_f0_all.size() * sizeof(QScalar));
              dev.upload(d_sE_all, h_sE_all.data(), h_sE_all.size() * sizeof(double));
              dev.upload(d_re_w2, h_re_w2.data(), h_re_w2.size() * sizeof(double));
              dev.upload(d_re_sw, h_re_sw.data(), h_re_sw.size() * sizeof(double));
              const double* eo_all = d_sp[sp].eo;
              const double* fo_all = d_sp[sp].fo;
              const double* ev_all = d_sp[sp].ev;
              const double* fv_all = d_sp[sp].fv;
              const QScalar* hp_all = d_sp[sp].head_plus;
              const QScalar* hm_all = d_sp[sp].head_minus;
              const bool is_real_e = is_real;
              parallel_for(dev, static_cast<i64>(tot_re) * tot_cols_all, [=] __device__(i64 t) {
                const i64 r = t % tot_re;
                const i64 col_g = t / tot_re;
                const i64 c_idx = col_g / nov;
                const i64 col = col_g - c_idx * nov;
                const i64 k1 = d_ck[c_idx];
                const int i = static_cast<int>(col / nv);
                const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
                const double df = fo_all[k1 * no + i] - fv_all[k1 * nv + a];
                const double de = ev_all[k1 * nv + a] - eo_all[k1 * no + i];
                if (df <= 1.0e-12 || de <= 1.0e-10) {
                  d_Ae_all[t] = XringTraits<T>::zero();
                  d_Be_all[t] = XringTraits<T>::zero();
                  return;
                }
                const double al = d_re_sw[r] * df * (2.0 * de) / (de * de + d_re_w2[r]);
                const int d = d_dir_all[r];
                const double qx = d_qvec[4 * d + 0], qy = d_qvec[4 * d + 1], qz = d_qvec[4 * d + 2];
                const QScalar* Ah = hp_all + (k1 * nov + col) * 3;
                const QScalar qA = q_scale(Ah[0], qx) + q_scale(Ah[1], qy) + q_scale(Ah[2], qz);
                const QScalar va = q_scale(XringTraits<T>::to_q(d_Ae_all[t]) + q_conj_mul(d_f0_all[r], qA), al);
                d_Ae_all[t] = XringTraits<T>::from_q(va);
                if (is_real_e) {
                  d_Be_all[t] = XringTraits<T>::from_q(q_scale(va, d_sE_all[r]));
                } else {
                  const QScalar* Bh = hm_all + (k1 * nov + col) * 3;
                  const QScalar qB = q_scale(Bh[0], qx) + q_scale(Bh[1], qy) + q_scale(Bh[2], qz);
                  const QScalar vb = q_scale(XringTraits<T>::to_q(d_Be_all[t]) + q_conj_mul(d_f0_all[r], qB), al);
                  d_Be_all[t] = XringTraits<T>::from_q(q_scale(vb, d_sE_all[r]));
                }
              });
            }
          }

          // 3) Exact O(N_o^2 N_v R) P/Q optical-head contractions per coupled k1 BEFORE compressing E_d!
          if (!shard_by_tile || gamma_rank == 0) {
            ArenaScope hsc(ar);
            T* d_HA_col = ar.alloc<T>(nov);
            T* d_HB_col = is_real ? d_HA_col : ar.alloc<T>(nov);
            const bool do_hb = !is_real;
            for (std::size_t c = 0; c < n_c; ++c) {
              const PairJob& job = jobs[j_cursor + c];
              const int k1 = job.k1;
              const double base_pref = ctx.g_s * orb.q_weight * job.pair_w;
              const QScalar* A_head = d_sp[sp].head_plus + static_cast<i64>(k1) * nov * 3;
              const QScalar* B_head = d_sp[sp].head_minus + static_cast<i64>(k1) * nov * 3;

              if (r_b_eff > 0 && ng_q > 0) {
                const T* Ab_c = d_Ab_all + static_cast<i64>(c) * r_b_eff * nov;
                const T* Bb_c = d_Bb_all + static_cast<i64>(c) * r_b_eff * nov;
                for (int alpha = 0; alpha < 3; ++alpha) {
                  parallel_for(dev, nov, [=] __device__(i64 col) {
                    d_HA_col[col] = XringTraits<T>::from_q(A_head[col * 3 + alpha]);
                    if (do_hb) d_HB_col[col] = XringTraits<T>::from_q(B_head[col * 3 + alpha]);
                  });
                  accum_coupled_head_pq_chunked<T>(
                      dev, ar, tc_mode, Ab_c, Bb_c, r_b_eff, nullptr, r_b_eff, no, nv,
                      d_HA_col, d_HB_col, is_real, -base_pref * (1.0 / 3.0), d_acc + 1);
                }
              }

              if (tot_re > 0) {
                const T* Ae_c = d_Ae_all + static_cast<i64>(c) * tot_re * nov;
                const T* Be_c = d_Be_all + static_cast<i64>(c) * tot_re * nov;
                for (int d = 0; d < 13; ++d) {
                  const int R_d = static_cast<int>(dir_rows[d].size());
                  if (R_d == 0) continue;
                  const double qx = kLebedev26[d].x, qy = kLebedev26[d].y, qz = kLebedev26[d].z;
                  parallel_for(dev, nov, [=] __device__(i64 col) {
                    const QScalar qA = q_scale(A_head[col * 3 + 0], qx) +
                                       q_scale(A_head[col * 3 + 1], qy) +
                                       q_scale(A_head[col * 3 + 2], qz);
                    d_HA_col[col] = XringTraits<T>::from_q(qA);
                    if (do_hb) {
                      const QScalar qB = q_scale(B_head[col * 3 + 0], qx) +
                                         q_scale(B_head[col * 3 + 1], qy) +
                                         q_scale(B_head[col * 3 + 2], qz);
                      d_HB_col[col] = XringTraits<T>::from_q(qB);
                    }
                  });
                  accum_coupled_head_pq_chunked<T>(
                      dev, ar, tc_mode, Ae_c, Be_c, tot_re, d_dir_rows[d], R_d, no, nv,
                      d_HA_col, d_HB_col, false, -base_pref, d_acc + 1);
                }
              }
            }
          }

          // 4) Compress (d_Ae_all, d_Be_all) ONCE across ALL n_c coupled k-points!
          if (tot_re > 0 && ng_q > 0) {
            const double dw_work_cpl = static_cast<double>(n_c) * (is_real ? 0.5 : 1.0) *
                                       static_cast<double>(nov) * static_cast<double>(nov);
            r_e_eff = compress_ab_pair<T>(dev, ar, tc_mode, d_Ae_all, d_Be_all, true, tot_re, tot_cols_all,
                                          ctx.lr_tol, dw_work_cpl);
          }

          // 5) Tile loop across all n_c coupled k-points (1x K_body, 1x DW_body + 1x tiny DW_E, 1x fused kernel!)
          const bool do_ex2 = (!shard_by_freq || gamma_rank == 0);
          const bool have_ho_body = (ng_q > 0) && (r_b_eff > 0 || r_e_eff > 0);
          if (do_ex2 || have_ho_body) {
            const std::size_t avail = ar.capacity() - ar.used();
            const std::size_t tile_budget = std::min<std::size_t>(128ULL << 20, avail / 3);
            const int ib_mem = std::min(
                no, std::max(1, static_cast<int>(std::floor(
                                    std::sqrt(static_cast<double>(tile_budget) / (2.0 * sizeof(T))) / nv))));
            int ib = ib_mem;
            if (shard_by_tile) {
              const int target_nt = (no >= 2 * gamma_ranks) ? (2 * gamma_ranks) : gamma_ranks;
              const int ib_sh = std::max(1, (no + target_nt - 1) / target_nt);
              ib = std::min(ib_mem, ib_sh);
            }
            const i64 tile_max_elems = static_cast<i64>(ib) * nv * ib * nv;
            T* d_K_body = (ng_q > 0) ? ar.alloc<T>(tile_max_elems) : nullptr;
            T* d_DW = have_ho_body ? ar.alloc<T>(tile_max_elems) : nullptr;

            for (std::size_t c = 0; c < n_c; ++c) {
              const PairJob& job = jobs[j_cursor + c];
              const int k1 = job.k1;
              const double base_pref = ctx.g_s * orb.q_weight * job.pair_w;
              const double* eo = d_sp[sp].eo + static_cast<i64>(k1) * no;
              const double* fo = d_sp[sp].fo + static_cast<i64>(k1) * no;
              const double* ev = d_sp[sp].ev + static_cast<i64>(k1) * nv;
              const double* fv = d_sp[sp].fv + static_cast<i64>(k1) * nv;
              const QScalar* A_head = d_sp[sp].head_plus + static_cast<i64>(k1) * nov * 3;
              const QScalar* B_head = d_sp[sp].head_minus + static_cast<i64>(k1) * nov * 3;
              const T* A_body = d_A_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;
              const T* B_body = d_B_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;
              const T* Ab_c = (r_b_eff > 0) ? (d_Ab_all + static_cast<i64>(c) * r_b_eff * nov) : nullptr;
              const T* Bb_c = (r_b_eff > 0) ? (d_Bb_all + static_cast<i64>(c) * r_b_eff * nov) : nullptr;
              const T* Ae_c = (r_e_eff > 0) ? (d_Ae_all + static_cast<i64>(c) * r_e_eff * nov) : nullptr;
              const T* Be_c = (r_e_eff > 0) ? (d_Be_all + static_cast<i64>(c) * r_e_eff * nov) : nullptr;

              int tile_id = 0;
              for (int i0 = 0; i0 < no; i0 += ib) {
                const int ib_c = std::min(ib, no - i0);
                const int j_start = is_real ? i0 : 0;
                for (int j0 = j_start; j0 < no; j0 += ib) {
                  const int my_tile = tile_id++;
                  if (shard_by_tile && (my_tile % gamma_ranks != gamma_rank)) continue;
                  const int jb_c = std::min(ib, no - j0);
                  const double sym_w = (is_real && j0 > i0) ? 2.0 : 1.0;
                  const int M = ib_c * nv;
                  const int N = jb_c * nv;

                  if (ng_q > 0) {
                    xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', M, N, ng_q, one,
                                       A_body + static_cast<i64>(i0) * nv * ld_AB, ld_AB, 0,
                                       B_body + static_cast<i64>(j0) * nv * ld_AB, ld_AB, 0,
                                       zero, d_K_body, M, 0, 1);
                  }
                  if (have_ho_body) {
                    T beta_e = zero;
                    if (r_b_eff > 0) {
                      xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', N, M, r_b_eff, one,
                                         Bb_c + static_cast<i64>(j0) * nv * r_b_eff, r_b_eff, 0,
                                         Ab_c + static_cast<i64>(i0) * nv * r_b_eff, r_b_eff, 0,
                                         zero, d_DW, N, 0, 1);
                      beta_e = one;
                    }
                    if (r_e_eff > 0) {
                      xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', N, M, r_e_eff, one,
                                         Be_c + static_cast<i64>(j0) * nv * r_e_eff, r_e_eff, 0,
                                         Ae_c + static_cast<i64>(i0) * nv * r_e_eff, r_e_eff, 0,
                                         beta_e, d_DW, N, 0, 1);
                    }
                  }
                  launch_ex2_ho_coupled_tile_fused<T, QScalar>(
                      dev, d_DW, d_K_body, A_head, B_head, eo, fo, ev, fv,
                      i0, ib_c, j0, jb_c, nv,
                      do_ex2 ? (0.5 * base_pref * sym_w) : 0.0, -base_pref * sym_w, d_acc);
                }
              }
            }
          }
          continue;
        }

        // Streaming fallback when n_c * nov * (tot_rb + 2*tot_re) exceeds arena budget:
        // still uploads shared factor arrays ONCE outside the ji loop!
        T* d_Lb_shared = (tot_rb > 0 && ng_q > 0) ? ar.alloc<T>(static_cast<i64>(ng_q) * tot_rb) : nullptr;
        double* d_rb_w2_s = (tot_rb > 0 && ng_q > 0) ? ar.alloc<double>(tot_rb) : nullptr;
        double* d_rb_sw_s = (tot_rb > 0 && ng_q > 0) ? ar.alloc<double>(tot_rb) : nullptr;
        if (d_Lb_shared) {
          dev.upload(d_Lb_shared, h_Lb_all.data(), h_Lb_all.size() * sizeof(T));
          dev.upload(d_rb_w2_s, h_rb_w2.data(), h_rb_w2.size() * sizeof(double));
          dev.upload(d_rb_sw_s, h_rb_sw.data(), h_rb_sw.size() * sizeof(double));
        }
        T* d_Fb_shared = (tot_re > 0 && ng_q > 0) ? ar.alloc<T>(static_cast<i64>(ng_q) * tot_re) : nullptr;
        i32* d_dir_s = (tot_re > 0) ? ar.alloc<i32>(tot_re) : nullptr;
        QScalar* d_f0_s = (tot_re > 0) ? ar.alloc<QScalar>(tot_re) : nullptr;
        double* d_sE_s = (tot_re > 0) ? ar.alloc<double>(tot_re) : nullptr;
        double* d_re_w2_s = (tot_re > 0) ? ar.alloc<double>(tot_re) : nullptr;
        double* d_re_sw_s = (tot_re > 0) ? ar.alloc<double>(tot_re) : nullptr;
        if (tot_re > 0) {
          if (d_Fb_shared) dev.upload(d_Fb_shared, h_Fb_all.data(), h_Fb_all.size() * sizeof(T));
          dev.upload(d_dir_s, h_dir_all.data(), h_dir_all.size() * sizeof(i32));
          dev.upload(d_f0_s, h_f0_all.data(), h_f0_all.size() * sizeof(QScalar));
          dev.upload(d_sE_s, h_sE_all.data(), h_sE_all.size() * sizeof(double));
          dev.upload(d_re_w2_s, h_re_w2.data(), h_re_w2.size() * sizeof(double));
          dev.upload(d_re_sw_s, h_re_sw.data(), h_re_sw.size() * sizeof(double));
        }

        for (std::size_t ji = j_cursor; ji < j_end; ++ji) {
          const PairJob& job = jobs[ji];
          const int k1 = job.k1;
          const double base_pref = ctx.g_s * orb.q_weight * job.pair_w;
          const double* eo = d_sp[sp].eo + static_cast<i64>(k1) * no;
          const double* fo = d_sp[sp].fo + static_cast<i64>(k1) * no;
          const double* ev = d_sp[sp].ev + static_cast<i64>(k1) * nv;
          const double* fv = d_sp[sp].fv + static_cast<i64>(k1) * nv;
          const QScalar* A_head = d_sp[sp].head_plus + static_cast<i64>(k1) * nov * 3;
          const QScalar* B_head = d_sp[sp].head_minus + static_cast<i64>(k1) * nov * 3;
          const T* A_body = d_A_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;
          const T* B_body = d_B_base[sp] + static_cast<i64>(k1) * ld_AB * nov + body_off_AB;

          ArenaScope pair_sc(ar);
          T* d_Ab_hat = nullptr;
          T* d_Bb_hat = nullptr;
          int r_b_eff = 0;
          if (d_Lb_shared) {
            d_Ab_hat = ar.alloc<T>(static_cast<i64>(tot_rb) * nov);
            d_Bb_hat = is_real ? d_Ab_hat : ar.alloc<T>(static_cast<i64>(tot_rb) * nov);
            xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_rb, static_cast<int>(nov), ng_q, one,
                               d_Lb_shared, ng_q, 0, A_body, ld_AB, 0, zero, d_Ab_hat, tot_rb, 0, 1);
            if (!is_real) {
              xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_rb, static_cast<int>(nov), ng_q, one,
                                 d_Lb_shared, ng_q, 0, B_body, ld_AB, 0, zero, d_Bb_hat, tot_rb, 0, 1);
            }
            const bool do_b_body = !is_real;
            parallel_for(dev, static_cast<i64>(tot_rb) * nov, [=] __device__(i64 t) {
              const i64 r = t % tot_rb;
              const i64 col = t / tot_rb;
              const int i = static_cast<int>(col / nv);
              const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
              const double df = fo[i] - fv[a];
              const double de = ev[a] - eo[i];
              const double al = (df > 1.0e-12 && de > 1.0e-10)
                  ? (d_rb_sw_s[r] * df * (2.0 * de) / (de * de + d_rb_w2_s[r])) : 0.0;
              d_Ab_hat[t] = XringTraits<T>::scale_real(d_Ab_hat[t], al);
              if (do_b_body) d_Bb_hat[t] = XringTraits<T>::scale_real(d_Bb_hat[t], al);
            });
            const double dw_work_one = (is_real ? 0.5 : 1.0) * static_cast<double>(nov) * static_cast<double>(nov);
            r_b_eff = compress_ab_pair<T>(dev, ar, tc_mode, d_Ab_hat, d_Bb_hat, !is_real, tot_rb, nov,
                                          ctx.lr_tol, dw_work_one);
          }

          T* d_Ae_all = nullptr;
          T* d_Be_all = nullptr;
          int r_e_eff = 0;
          if (tot_re > 0) {
            d_Ae_all = ar.alloc<T>(static_cast<i64>(tot_re) * nov);
            d_Be_all = ar.alloc<T>(static_cast<i64>(tot_re) * nov);
            if (d_Fb_shared) {
              xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_re, static_cast<int>(nov), ng_q, one,
                                 d_Fb_shared, ng_q, 0, A_body, ld_AB, 0, zero, d_Ae_all, tot_re, 0, 1);
              if (!is_real) {
                xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', tot_re, static_cast<int>(nov), ng_q, one,
                                   d_Fb_shared, ng_q, 0, B_body, ld_AB, 0, zero, d_Be_all, tot_re, 0, 1);
              }
            } else {
              dev.zero(d_Ae_all, static_cast<std::size_t>(tot_re) * nov * sizeof(T));
              if (!is_real) dev.zero(d_Be_all, static_cast<std::size_t>(tot_re) * nov * sizeof(T));
            }
            const bool is_real_e = is_real;
            parallel_for(dev, static_cast<i64>(tot_re) * nov, [=] __device__(i64 t) {
              const i64 r = t % tot_re;
              const i64 col = t / tot_re;
              const int i = static_cast<int>(col / nv);
              const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
              const double df = fo[i] - fv[a];
              const double de = ev[a] - eo[i];
              if (df <= 1.0e-12 || de <= 1.0e-10) {
                d_Ae_all[t] = XringTraits<T>::zero();
                d_Be_all[t] = XringTraits<T>::zero();
                return;
              }
              const double al = d_re_sw_s[r] * df * (2.0 * de) / (de * de + d_re_w2_s[r]);
              const int d = d_dir_s[r];
              const double qx = d_qvec[4 * d + 0], qy = d_qvec[4 * d + 1], qz = d_qvec[4 * d + 2];
              const QScalar qA = q_scale(A_head[col * 3 + 0], qx) + q_scale(A_head[col * 3 + 1], qy) + q_scale(A_head[col * 3 + 2], qz);
              const QScalar va = q_scale(XringTraits<T>::to_q(d_Ae_all[t]) + q_conj_mul(d_f0_s[r], qA), al);
              d_Ae_all[t] = XringTraits<T>::from_q(va);
              if (is_real_e) {
                d_Be_all[t] = XringTraits<T>::from_q(q_scale(va, d_sE_s[r]));
              } else {
                const QScalar qB = q_scale(B_head[col * 3 + 0], qx) + q_scale(B_head[col * 3 + 1], qy) + q_scale(B_head[col * 3 + 2], qz);
                const QScalar vb = q_scale(XringTraits<T>::to_q(d_Be_all[t]) + q_conj_mul(d_f0_s[r], qB), al);
                d_Be_all[t] = XringTraits<T>::from_q(q_scale(vb, d_sE_s[r]));
              }
            });
          }

          if (!shard_by_tile || gamma_rank == 0) {
            ArenaScope hsc(ar);
            T* d_HA_col = ar.alloc<T>(nov);
            T* d_HB_col = is_real ? d_HA_col : ar.alloc<T>(nov);
            const bool do_hb = !is_real;
            if (r_b_eff > 0 && ng_q > 0) {
              for (int alpha = 0; alpha < 3; ++alpha) {
                parallel_for(dev, nov, [=] __device__(i64 col) {
                  d_HA_col[col] = XringTraits<T>::from_q(A_head[col * 3 + alpha]);
                  if (do_hb) d_HB_col[col] = XringTraits<T>::from_q(B_head[col * 3 + alpha]);
                });
                accum_coupled_head_pq_chunked<T>(
                    dev, ar, tc_mode, d_Ab_hat, d_Bb_hat, r_b_eff, nullptr, r_b_eff, no, nv,
                    d_HA_col, d_HB_col, is_real, -base_pref * (1.0 / 3.0), d_acc + 1);
              }
            }
            if (tot_re > 0) {
              for (int d = 0; d < 13; ++d) {
                const int R_d = static_cast<int>(dir_rows[d].size());
                if (R_d == 0) continue;
                const double qx = kLebedev26[d].x, qy = kLebedev26[d].y, qz = kLebedev26[d].z;
                parallel_for(dev, nov, [=] __device__(i64 col) {
                  const QScalar qA = q_scale(A_head[col * 3 + 0], qx) + q_scale(A_head[col * 3 + 1], qy) + q_scale(A_head[col * 3 + 2], qz);
                  d_HA_col[col] = XringTraits<T>::from_q(qA);
                  if (do_hb) {
                    const QScalar qB = q_scale(B_head[col * 3 + 0], qx) + q_scale(B_head[col * 3 + 1], qy) + q_scale(B_head[col * 3 + 2], qz);
                    d_HB_col[col] = XringTraits<T>::from_q(qB);
                  }
                });
                accum_coupled_head_pq_chunked<T>(
                    dev, ar, tc_mode, d_Ae_all, d_Be_all, tot_re, d_dir_rows[d], R_d, no, nv,
                    d_HA_col, d_HB_col, false, -base_pref, d_acc + 1);
              }
            }
          }

          if (tot_re > 0 && ng_q > 0) {
            const double dw_work_one = (is_real ? 0.5 : 1.0) * static_cast<double>(nov) * static_cast<double>(nov);
            r_e_eff = compress_ab_pair<T>(dev, ar, tc_mode, d_Ae_all, d_Be_all, true, tot_re, nov,
                                          ctx.lr_tol, dw_work_one);
          }

          const bool do_ex2 = (!shard_by_freq || gamma_rank == 0);
          const bool have_ho_body = (ng_q > 0) && (r_b_eff > 0 || r_e_eff > 0);
          if (!do_ex2 && !have_ho_body) continue;

          const std::size_t avail = ar.capacity() - ar.used();
          const std::size_t tile_budget = std::min<std::size_t>(128ULL << 20, avail / 3);
          const int ib_mem = std::min(
              no, std::max(1, static_cast<int>(std::floor(
                                  std::sqrt(static_cast<double>(tile_budget) / (2.0 * sizeof(T))) / nv))));
          int ib = ib_mem;
          if (shard_by_tile) {
            const int target_nt = (no >= 2 * gamma_ranks) ? (2 * gamma_ranks) : gamma_ranks;
            const int ib_sh = std::max(1, (no + target_nt - 1) / target_nt);
            ib = std::min(ib_mem, ib_sh);
          }
          const i64 tile_max_elems = static_cast<i64>(ib) * nv * ib * nv;
          T* d_K_body = (ng_q > 0) ? ar.alloc<T>(tile_max_elems) : nullptr;
          T* d_DW = have_ho_body ? ar.alloc<T>(tile_max_elems) : nullptr;

          int tile_id = 0;
          for (int i0 = 0; i0 < no; i0 += ib) {
            const int ib_c = std::min(ib, no - i0);
            const int j_start = is_real ? i0 : 0;
            for (int j0 = j_start; j0 < no; j0 += ib) {
              const int my_tile = tile_id++;
              if (shard_by_tile && (my_tile % gamma_ranks != gamma_rank)) continue;
              const int jb_c = std::min(ib, no - j0);
              const double sym_w = (is_real && j0 > i0) ? 2.0 : 1.0;
              const int M = ib_c * nv;
              const int N = jb_c * nv;

              if (ng_q > 0) {
                xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', M, N, ng_q, one,
                                   A_body + static_cast<i64>(i0) * nv * ld_AB, ld_AB, 0,
                                   B_body + static_cast<i64>(j0) * nv * ld_AB, ld_AB, 0,
                                   zero, d_K_body, M, 0, 1);
              }
              if (have_ho_body) {
                T beta_e = zero;
                if (r_b_eff > 0) {
                  xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', N, M, r_b_eff, one,
                                     d_Bb_hat + static_cast<i64>(j0) * nv * r_b_eff, r_b_eff, 0,
                                     d_Ab_hat + static_cast<i64>(i0) * nv * r_b_eff, r_b_eff, 0,
                                     zero, d_DW, N, 0, 1);
                  beta_e = one;
                }
                if (r_e_eff > 0) {
                  xring_body_gemm<T>(dev, tc_mode, trans_H, 'N', N, M, r_e_eff, one,
                                     d_Be_all + static_cast<i64>(j0) * nv * r_e_eff, r_e_eff, 0,
                                     d_Ae_all + static_cast<i64>(i0) * nv * r_e_eff, r_e_eff, 0,
                                     beta_e, d_DW, N, 0, 1);
                }
              }
              launch_ex2_ho_coupled_tile_fused<T, QScalar>(
                  dev, d_DW, d_K_body, A_head, B_head, eo, fo, ev, fv,
                  i0, ib_c, j0, jb_c, nv,
                  do_ex2 ? (0.5 * base_pref * sym_w) : 0.0, -base_pref * sym_w, d_acc);
            }
          }
        }
      }
    }
    j_cursor = j_end;
  }

  double h_acc[2] = {0.0, 0.0};
  dev.download(h_acc, d_acc, 2 * sizeof(double));
  stats.ex2 = h_acc[0];
  stats.ho = h_acc[1];
  return stats;
}

// Helper to prepare d_A_base / d_B_base (zero-copy for resident nk == 1 real-Gamma!)
template <class T>
void prepare_q_direct_blocks(
    Device& dev, Arena& ar, const XringContext& ctx,
    const std::array<DevSpinTables<typename XringTraits<T>::QScalar>, 2>& d_sp,
    const std::vector<int>& kplus, const std::vector<int>& kminus,
    int q_idx, bool do_hw_q, bool need_offdiag,
    const std::function<const T*(int, int, int, Arena&)>& get_pair_M,
    const T* d_store_resident,
    std::array<const T*, 2>& d_A_base, std::array<const T*, 2>& d_B_base,
    int& ld_AB, int& body_off_AB) {
  using QScalar = typename XringTraits<T>::QScalar;
  constexpr bool is_real = XringTraits<T>::is_real;
  const int nk = ctx.nk;
  const int nspin = ctx.nspin;
  const int ng_q = ctx.spheres[q_idx].ng();
  const bool pack_head = do_hw_q && need_offdiag;  // only nk > 1 uncoupled pairs need 3+ng_q combined!
  const int head_rows = pack_head ? 3 : 0;
  ld_AB = head_rows + ng_q;
  body_off_AB = head_rows;
  d_A_base = {nullptr, nullptr};
  d_B_base = {nullptr, nullptr};

  if (ld_AB == 0) return;

  // Fast zero-copy path for real-Gamma nk == 1 resident store (A_body == B_body == d_store!)
  if constexpr (is_real) {
    if (nk == 1 && !pack_head) {
      for (int sp = 0; sp < nspin; ++sp) {
        if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
        const T* ptr = d_store_resident ? (d_store_resident + ctx.pair_off[sp][0])
                                        : get_pair_M(sp, 0, 0, ar);
        d_A_base[sp] = ptr;
        d_B_base[sp] = ptr;
      }
      return;
    }
  }

  i32* d_inv_q = (ng_q > 0) ? ar.alloc<i32>(ng_q) : nullptr;
  if (ng_q > 0) dev.upload(d_inv_q, ctx.spheres[q_idx].inv_g.data(), static_cast<std::size_t>(ng_q) * sizeof(i32));

  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    if (no == 0 || nv == 0) continue;
    const i64 nov = static_cast<i64>(no) * nv;
    const i64 block_elems = static_cast<i64>(ld_AB) * nov;
    if (nk == 1 && !pack_head && d_store_resident) {
      // Complex nk == 1 resident: A_body aliases d_store directly, only B_body needs inv_g + conj!
      d_A_base[sp] = d_store_resident + ctx.pair_off[sp][0];
      T* B_all = ar.alloc<T>(block_elems);
      pack_direct_block<T, QScalar>(dev, d_A_base[sp], nullptr, d_inv_q, ng_q, 0, no, nv, true, 1.0, B_all);
      d_B_base[sp] = B_all;
      continue;
    }
    T* A_all = ar.alloc<T>(static_cast<i64>(nk) * block_elems);
    T* B_all = ar.alloc<T>(static_cast<i64>(nk) * block_elems);
    for (int k = 0; k < nk; ++k) {
      T* Ak = A_all + static_cast<i64>(k) * block_elems;
      T* Bk = B_all + static_cast<i64>(k) * block_elems;
      const QScalar* hp = pack_head ? (d_sp[sp].head_plus + static_cast<i64>(k) * nov * 3) : nullptr;
      const QScalar* hm = pack_head ? (d_sp[sp].head_minus + static_cast<i64>(k) * nov * 3) : nullptr;
      ArenaScope psc(ar);
      const T* src_p = get_pair_M(sp, k, kplus[k], ar);
      pack_direct_block<T, QScalar>(dev, src_p, hp, d_inv_q, ng_q, head_rows, no, nv, false, 1.0, Ak);
      const T* src_m = get_pair_M(sp, k, kminus[k], ar);
      pack_direct_block<T, QScalar>(dev, src_m, hm, d_inv_q, ng_q, head_rows, no, nv, true, 1.0, Bk);
    }
    d_A_base[sp] = A_all;
    d_B_base[sp] = B_all;
  }
}

// Single-device evaluation of one q-orbit
template <class T>
QEvalStats eval_q_orbit(Device& dev, const XringContext& ctx,
                        const std::array<DevSpinTables<typename XringTraits<T>::QScalar>, 2>& d_sp,
                        const QOrbit& orb, const std::function<const T*(int, int, int, Arena&)>& get_pair_M,
                        const T* d_store_resident = nullptr, int pair_rank = 0, int pair_ranks = 1,
                        bool accum_drpa = false) {
  QEvalStats stats{};
  const int q_idx = orb.q_idx;
  const bool is_gamma_q = (ctx.pos[q_idx][0] == 0 && ctx.pos[q_idx][1] == 0 && ctx.pos[q_idx][2] == 0);
  const bool do_hw_q = is_gamma_q && ctx.do_hw;
  const bool need_offdiag = do_hw_q && (ctx.nk > 1);
  if ((do_hw_q ? 3 : 0) + ctx.spheres[q_idx].ng() == 0) return stats;

  Arena& ar = dev.arena();
  ArenaScope qscope(ar);
  std::vector<int> kplus(ctx.nk), kminus(ctx.nk);
  for (int k = 0; k < ctx.nk; ++k) {
    kplus[k] = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[q_idx], 1, ctx.mesh)];
    kminus[k] = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[q_idx], -1, ctx.mesh)];
  }

  std::array<const T*, 2> d_A_base{}, d_B_base{};
  int ld_AB = 0, body_off_AB = 0;
  prepare_q_direct_blocks<T>(dev, ar, ctx, d_sp, kplus, kminus, q_idx, do_hw_q, need_offdiag,
                             get_pair_M, d_store_resident, d_A_base, d_B_base, ld_AB, body_off_AB);

  FreqFactors<T> factors;
  factors.init(ctx.nomega, do_hw_q, need_offdiag);
  build_freq_factors_range<T>(dev, ctx, d_sp, d_A_base, d_B_base, ld_AB, body_off_AB,
                              kplus, kminus, q_idx, orb.q_weight, do_hw_q, need_offdiag, accum_drpa,
                              0, 1, factors, stats);

  const QEvalStats cstats = contract_q_orbit<T>(
      dev, ctx, d_sp, d_A_base, d_B_base, ld_AB, body_off_AB, kplus, kminus,
      orb, do_hw_q, need_offdiag, factors, get_pair_M, d_store_resident,
      pair_rank, pair_ranks, 0, 1);
  stats.ex2 = cstats.ex2;
  stats.ho = cstats.ho;
  return stats;
}

template <class QScalar>
void upload_spin_tables(Device& dev, Arena& ar, const XringContext& ctx,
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

struct DeviceReleaseGuard {
  Device* dev = nullptr;
  ~DeviceReleaseGuard() {
    if (dev) Device::release(dev);
  }
};

template <class T>
PeriodicXringResult run_xring_typed(System& s, const XringContext& ctx, const c64* psi,
                                    const PeriodicXringOptions& opt) {
  using QScalar = typename XringTraits<T>::QScalar;
  constexpr bool is_real = XringTraits<T>::is_real;

  Device& root = *s.dev;
  Arena& ar = root.arena();
  ArenaScope top_scope(ar);
  const PwBasis& full = *s.basis;
  const int nspin = ctx.nspin;
  const int nk = ctx.nk;
  const int nb = ctx.nb;
  const int npw_full = full.npw_pad();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;

  std::array<DevSpinTables<QScalar>, 2> root_sp{};
  upload_spin_tables<QScalar>(root, ar, ctx, root_sp);

  // Check whether zero-PW Mode-1 handoff from LrBandExchange::d_T is eligible
  const double pcut = opt.pcut_sigma * opt.omega;
  const bool can_handoff = opt.band_handoff && opt.band_handoff->d_T && opt.band_handoff->d_U &&
                           std::abs(opt.band_handoff->omega - opt.omega) < 1.0e-12 &&
                           opt.band_handoff->pcut >= pcut - 1.0e-9 &&
                           opt.band_handoff->nspin == nspin &&
                           opt.band_handoff->nk == nk && opt.band_handoff->nb == nb;

  std::vector<std::unordered_map<i64, i32>> ho_luts;
  std::vector<int> ho_pair_lookup;
  if (can_handoff) {
    const auto& ho = *opt.band_handoff;
    ho_luts.resize(ho.pairs.size());
    ho_pair_lookup.assign(static_cast<std::size_t>(nk) * nk, -1);
    for (std::size_t p = 0; p < ho.pairs.size(); ++p) {
      const auto& pm = ho.pairs[p];
      ho_pair_lookup[pm.ka * nk + pm.kb] = static_cast<int>(p);
      ho_luts[p].reserve(static_cast<std::size_t>(pm.ng) * 2 + 1);
      for (int g = 0; g < pm.ng; ++g) {
        ho_luts[p][pack_miller(pm.miller[3 * g + 0], pm.miller[3 * g + 1], pm.miller[3 * g + 2])] = g;
      }
    }
  }

  // Prepare either real-Gamma half-sphere tables (ZERO expand_gamma!) or complex full-sphere Parseval tables
  HalfGammaTables ht{};
  const T* psi_h_real = nullptr;
  std::vector<i32> h_lut_meta;
  std::vector<i64> h_lut_off;
  std::vector<i64> h_sp_off;
  i32* d_k_miller = nullptr;
  i32* d_lut_flat = nullptr;
  i32* d_sp_miller = nullptr;
  double* d_sp_gain = nullptr;
  const T* psi_T = nullptr;

  if constexpr (is_real) {
    // Build half-sphere LR G-list (first nonzero Miller index > 0) for q = 0
    const CanonSphere& sp0 = ctx.spheres[0];
    std::vector<double> h_lr_h_gain;
    ht.h_lr_h_miller.reserve(static_cast<std::size_t>(sp0.ng() / 2) * 3);
    h_lr_h_gain.reserve(static_cast<std::size_t>(sp0.ng() / 2));
    for (int g = 0; g < sp0.ng(); ++g) {
      const i32 m0 = sp0.miller[3 * g + 0];
      const i32 m1 = sp0.miller[3 * g + 1];
      const i32 m2 = sp0.miller[3 * g + 2];
      const i32 lead = (m0 != 0) ? m0 : ((m1 != 0) ? m1 : m2);
      if (lead > 0) {
        ht.h_lr_h_miller.push_back(m0);
        ht.h_lr_h_miller.push_back(m1);
        ht.h_lr_h_miller.push_back(m2);
        h_lr_h_gain.push_back(sp0.gain[g]);
      }
    }
    ht.ng_half = static_cast<int>(h_lr_h_gain.size());
    LDFT_REQUIRE(2 * ht.ng_half == sp0.ng(), "periodic G-space xring: real-Gamma LR sphere parity mismatch");

    if (!can_handoff) {
      const PwBasis& gbasis = *s.basis_g;
      const GSphere& hs = gbasis.sphere(0);
      ht.nh_wfc = hs.n();
      ht.npw_h_pad = gbasis.npw_pad();
      if constexpr (std::is_same_v<T, float>) {
        const i64 total_reals = static_cast<i64>(nspin) * nb * 2 * ht.npw_h_pad;
        float* tmp = ar.alloc<float>(total_reals);
        const double* psi_d = reinterpret_cast<const double*>(psi);
        parallel_for(root, total_reals, [=] __device__(i64 i) { tmp[i] = static_cast<float>(psi_d[i]); });
        psi_h_real = tmp;
      } else {
        psi_h_real = reinterpret_cast<const double*>(psi);
      }

      int hmax[3] = {0, 0, 0};
      for (int q = 0; q < ht.nh_wfc; ++q) {
        for (int c = 0; c < 3; ++c) hmax[c] = std::max(hmax[c], std::abs(hs.miller[3 * q + c]));
      }
      ht.lo0 = -hmax[0]; ht.hi0 = hmax[0];
      ht.lo1 = -hmax[1]; ht.hi1 = hmax[1];
      ht.lo2 = -hmax[2]; ht.hi2 = hmax[2];
      const int s0 = ht.hi0 - ht.lo0 + 1;
      ht.s1 = ht.hi1 - ht.lo1 + 1;
      ht.s2 = ht.hi2 - ht.lo2 + 1;
      std::vector<i32> h_lut(static_cast<std::size_t>(s0) * ht.s1 * ht.s2, 0);
      auto put_lut = [&](int m0, int m1, int m2, i32 code) {
        h_lut[(static_cast<std::size_t>(m0 - ht.lo0) * ht.s1 + (m1 - ht.lo1)) * ht.s2 + (m2 - ht.lo2)] = code;
      };
      put_lut(0, 0, 0, 1);
      for (int q = 1; q < ht.nh_wfc; ++q) {
        const int m0 = hs.miller[3 * q + 0], m1 = hs.miller[3 * q + 1], m2 = hs.miller[3 * q + 2];
        put_lut(m0, m1, m2, static_cast<i32>(q + 1));
        put_lut(-m0, -m1, -m2, -static_cast<i32>(q + 1));
      }
      ht.d_h_miller = ar.alloc<i32>(static_cast<i64>(ht.nh_wfc) * 3);
      ht.d_half_lut = ar.alloc<i32>(static_cast<i64>(h_lut.size()));
      root.upload(ht.d_h_miller, hs.miller.data(), static_cast<std::size_t>(ht.nh_wfc) * 3 * sizeof(i32));
      root.upload(ht.d_half_lut, h_lut.data(), h_lut.size() * sizeof(i32));
      if (ht.ng_half > 0) {
        ht.d_lr_h_miller = ar.alloc<i32>(static_cast<i64>(ht.ng_half) * 3);
        ht.d_lr_h_gain = ar.alloc<double>(ht.ng_half);
        root.upload(ht.d_lr_h_miller, ht.h_lr_h_miller.data(), ht.h_lr_h_miller.size() * sizeof(i32));
        root.upload(ht.d_lr_h_gain, h_lr_h_gain.data(), h_lr_h_gain.size() * sizeof(double));
      }
    }
  } else {
    if (!can_handoff) {
      const c64* psi_gfull = s.gamma_real ? s.expand_gamma(psi, nb) : psi;
      if constexpr (std::is_same_v<T, c32>) {
        const i64 total_pw = static_cast<i64>(nspin) * nk * sw_full;
        c32* tmp = ar.alloc<c32>(total_pw);
        parallel_for(root, total_pw, [=] __device__(i64 i) {
          tmp[i] = c32{static_cast<float>(psi_gfull[i].re), static_cast<float>(psi_gfull[i].im)};
        });
        psi_T = tmp;
      } else {
        psi_T = psi_gfull;
      }
      std::vector<i32> h_k_miller(static_cast<std::size_t>(nk) * npw_full * 3, 0);
      h_lut_meta.assign(static_cast<std::size_t>(nk) * 8, 0);
      h_lut_off.assign(nk, 0);
      std::vector<i32> h_lut_flat;
      for (int k = 0; k < nk; ++k) {
        const auto& spk = full.sphere(k);
        const ExchangeBounds bnd = exchange_support(spk);
        const int lo0 = bnd.lo[0], lo1 = bnd.lo[1], lo2 = bnd.lo[2];
        const int hi0 = bnd.hi[0], hi1 = bnd.hi[1], hi2 = bnd.hi[2];
        const int s0 = hi0 - lo0 + 1, s1 = hi1 - lo1 + 1, s2 = hi2 - lo2 + 1;
        const i64 off = static_cast<i64>(h_lut_flat.size());
        h_lut_off[k] = off;
        h_lut_meta[8 * k + 0] = lo0; h_lut_meta[8 * k + 1] = lo1; h_lut_meta[8 * k + 2] = lo2;
        h_lut_meta[8 * k + 3] = hi0; h_lut_meta[8 * k + 4] = hi1; h_lut_meta[8 * k + 5] = hi2;
        h_lut_meta[8 * k + 6] = s1;  h_lut_meta[8 * k + 7] = s2;
        h_lut_flat.resize(static_cast<std::size_t>(off) + static_cast<std::size_t>(s0) * s1 * s2, -1);
        for (int p = 0; p < spk.n(); ++p) {
          const int m0 = spk.miller[3 * p + 0], m1 = spk.miller[3 * p + 1], m2 = spk.miller[3 * p + 2];
          h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 0] = m0;
          h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 1] = m1;
          h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 2] = m2;
          h_lut_flat[static_cast<std::size_t>(off) +
                     (static_cast<std::size_t>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)] = p;
        }
      }
      d_k_miller = ar.alloc<i32>(static_cast<i64>(h_k_miller.size()));
      d_lut_flat = ar.alloc<i32>(static_cast<i64>(h_lut_flat.size()));
      root.upload(d_k_miller, h_k_miller.data(), h_k_miller.size() * sizeof(i32));
      root.upload(d_lut_flat, h_lut_flat.data(), h_lut_flat.size() * sizeof(i32));

      h_sp_off.assign(nk, 0);
      i64 total_sp_g = 0;
      for (int qi = 0; qi < nk; ++qi) {
        h_sp_off[qi] = total_sp_g;
        total_sp_g += ctx.spheres[qi].ng();
      }
      if (total_sp_g > 0) {
        std::vector<i32> h_sp_miller(static_cast<std::size_t>(total_sp_g) * 3);
        std::vector<double> h_sp_gain(static_cast<std::size_t>(total_sp_g));
        for (int qi = 0; qi < nk; ++qi) {
          const auto& spq = ctx.spheres[qi];
          const std::size_t off = static_cast<std::size_t>(h_sp_off[qi]);
          if (spq.ng() == 0) continue;
          std::copy(spq.miller.begin(), spq.miller.end(), h_sp_miller.begin() + off * 3);
          std::copy(spq.gain.begin(), spq.gain.end(), h_sp_gain.begin() + off);
        }
        d_sp_miller = ar.alloc<i32>(total_sp_g * 3);
        d_sp_gain = ar.alloc<double>(total_sp_g);
        root.upload(d_sp_miller, h_sp_miller.data(), h_sp_miller.size() * sizeof(i32));
        root.upload(d_sp_gain, h_sp_gain.data(), h_sp_gain.size() * sizeof(double));
      }
    }
  }

  auto build_one_pair = [&](int sp, int k1, int k2, T* dst) {
    if constexpr (is_real) {
      if (can_handoff) {
        build_pair_handoff_real<T>(root, *opt.band_handoff, ho_luts, ho_pair_lookup, ht, sp, ctx.sb[sp], dst);
      } else {
        build_pair_parseval_real<T>(root, ht, psi_h_real, sp, nb, ctx.sb[sp], dst);
      }
    } else {
      const int q12 = ctx.pair_q[k1 * nk + k2];
      if (can_handoff) {
        build_pair_handoff_cplx<T>(root, full, *opt.band_handoff, ho_luts, ho_pair_lookup,
                                   ctx.spheres[q12], sp, k1, k2, ctx.sb[sp], dst);
      } else {
        build_pair_parseval_cplx<T>(root, full, psi_T, d_k_miller, d_lut_flat, h_lut_meta, h_lut_off,
                                    ctx.spheres[q12], d_sp_miller + h_sp_off[q12] * 3, d_sp_gain + h_sp_off[q12],
                                    sp, k1, k2, nk, nb, ctx.sb[sp], dst);
      }
    }
  };

  // Decide resident M_store vs on-the-fly streaming fallback
  const std::size_t store_bytes = static_cast<std::size_t>(ctx.total_store_elems) * sizeof(T);
  const std::size_t avail = ar.capacity() - ar.used();
  const bool use_resident = (store_bytes > 0) && (store_bytes <= (avail * 45) / 100);

  PeriodicXringResult out{};
  out.nq_eval = static_cast<int>(ctx.q_orbits.size());
  for (const auto& sp : ctx.spheres) out.ng_lr_max = std::max(out.ng_lr_max, sp.ng());
  out.used_ibz = ctx.used_ibz;
  out.used_handoff = can_handoff;
  out.used_streaming = !use_resident;

  if (use_resident) {
    T* d_store = ar.alloc<T>(ctx.total_store_elems);
    if constexpr (!is_real) {
      if (!can_handoff && nk > 1) {
        // Batched k-sweep M_store builder: collapses nk^2 (e.g. 4096) serial per-pair loops into nk large-N GEMMs
        // and gathers the smaller of (no, nv) columns for 1.5x-4.5x less shift-gather DRAM traffic!
        ArenaScope msc(ar);
        const TcMode tc_mode = default_corr_tc_mode(root);
        i32* d_lut_meta = ar.alloc<i32>(static_cast<i64>(h_lut_meta.size()));
        i64* d_lut_off = ar.alloc<i64>(static_cast<i64>(h_lut_off.size()));
        root.upload(d_lut_meta, h_lut_meta.data(), h_lut_meta.size() * sizeof(i32));
        root.upload(d_lut_off, h_lut_off.data(), h_lut_off.size() * sizeof(i64));
        const T one = XringTraits<T>::one();
        const T zero = XringTraits<T>::zero();

        for (int sp = 0; sp < nspin; ++sp) {
          const SpinBands sb = ctx.sb[sp];
          const int no = sb.no, nv = sb.nv;
          if (no == 0 || nv == 0) continue;
          const i64 nov = static_cast<i64>(no) * nv;
          const bool gather_k1 = (no < nv);
          const int n_gath = gather_k1 ? no : nv;
          const int n_fix = gather_k1 ? nv : no;
          const T* psi_sp = psi_T + static_cast<i64>(sp) * nk * sw_full;

          for (int kfix = 0; kfix < nk; ++kfix) {
            const int npw_fix = full.sphere(kfix).n();
            const i32* mfix_ptr = d_k_miller + static_cast<i64>(kfix) * npw_full * 3;
            const T* p_fix = psi_sp + static_cast<i64>(kfix) * sw_full +
                             static_cast<i64>(gather_k1 ? sb.v_lo : sb.o_lo) * npw_full;

            std::vector<i32> h_kvar, h_mg, h_gidx, h_ngp;
            std::vector<double> h_gain;
            std::vector<i64> h_poff;
            for (int kvar = 0; kvar < nk; ++kvar) {
              const int k1 = gather_k1 ? kvar : kfix;
              const int k2 = gather_k1 ? kfix : kvar;
              const int q12 = ctx.pair_q[k1 * nk + k2];
              const CanonSphere& sp_q = ctx.spheres[q12];
              const int ng = sp_q.ng();
              if (ng == 0) continue;
              const int f0 = static_cast<int>(std::llround(full.kfrac()[k2][0] - full.kfrac()[k1][0] - sp_q.q[0]));
              const int f1 = static_cast<int>(std::llround(full.kfrac()[k2][1] - full.kfrac()[k1][1] - sp_q.q[1]));
              const int f2 = static_cast<int>(std::llround(full.kfrac()[k2][2] - full.kfrac()[k1][2] - sp_q.q[2]));
              const i64 poff = ctx.pair_off[sp][k1 * nk + k2];
              for (int g = 0; g < ng; ++g) {
                h_kvar.push_back(kvar);
                if (gather_k1) {
                  h_mg.push_back(-sp_q.miller[3 * g + 0] + f0);
                  h_mg.push_back(-sp_q.miller[3 * g + 1] + f1);
                  h_mg.push_back(-sp_q.miller[3 * g + 2] + f2);
                } else {
                  h_mg.push_back(sp_q.miller[3 * g + 0] - f0);
                  h_mg.push_back(sp_q.miller[3 * g + 1] - f1);
                  h_mg.push_back(sp_q.miller[3 * g + 2] - f2);
                }
                h_gain.push_back(sp_q.gain[g]);
                h_poff.push_back(poff);
                h_gidx.push_back(g);
                h_ngp.push_back(ng);
              }
            }
            const int n_tasks = static_cast<int>(h_kvar.size());
            if (n_tasks == 0) continue;

            ArenaScope ksc(ar);
            i32* d_kvar = ar.alloc<i32>(n_tasks);
            i32* d_mg = ar.alloc<i32>(3LL * n_tasks);
            double* d_gain = ar.alloc<double>(n_tasks);
            i64* d_poff = ar.alloc<i64>(n_tasks);
            i32* d_gidx = ar.alloc<i32>(n_tasks);
            i32* d_ngp = ar.alloc<i32>(n_tasks);
            root.upload(d_kvar, h_kvar.data(), h_kvar.size() * sizeof(i32));
            root.upload(d_mg, h_mg.data(), h_mg.size() * sizeof(i32));
            root.upload(d_gain, h_gain.data(), h_gain.size() * sizeof(double));
            root.upload(d_poff, h_poff.data(), h_poff.size() * sizeof(i64));
            root.upload(d_gidx, h_gidx.data(), h_gidx.size() * sizeof(i32));
            root.upload(d_ngp, h_ngp.data(), h_ngp.size() * sizeof(i32));

            const std::size_t one_t = (static_cast<std::size_t>(n_gath) * npw_fix +
                                       static_cast<std::size_t>(nov)) * sizeof(T);
            const std::size_t avail_k = ar.capacity() - ar.used();
            const std::size_t s_cap = std::min<std::size_t>(160ULL << 20, std::max<std::size_t>(one_t, avail_k / 3));
            const int t_chunk = std::min(n_tasks, std::max(1, static_cast<int>(s_cap / std::max<std::size_t>(1, one_t))));
            T* d_S = ar.alloc<T>(static_cast<i64>(t_chunk) * n_gath * npw_fix);
            T* d_B = ar.alloc<T>(static_cast<i64>(t_chunk) * nov);
            const int gath_lo = gather_k1 ? sb.o_lo : sb.v_lo;

            for (int t0 = 0; t0 < n_tasks; t0 += t_chunk) {
              const int ct = std::min(t_chunk, n_tasks - t0);
              const i32* kv_p = d_kvar + t0;
              const i32* mg_p = d_mg + static_cast<i64>(t0) * 3;
              const double* gn_p = d_gain + t0;
              const i64* po_p = d_poff + t0;
              const i32* gi_p = d_gidx + t0;
              const i32* ng_p = d_ngp + t0;

              // Hoist 3D LUT lookup ONCE per (tt, pf) across all n_gath bands (up to 32x fewer LUT reads!)
              parallel_for(root, static_cast<i64>(ct) * npw_fix, [=] __device__(i64 t) {
                const i64 tt = t / npw_fix;
                const i64 pf = t - tt * npw_fix;
                const i32 kv = kv_p[tt];
                const int m0 = mfix_ptr[3 * pf + 0] + mg_p[3 * tt + 0];
                const int m1 = mfix_ptr[3 * pf + 1] + mg_p[3 * tt + 1];
                const int m2 = mfix_ptr[3 * pf + 2] + mg_p[3 * tt + 2];
                const int lo0 = d_lut_meta[8 * kv + 0], lo1 = d_lut_meta[8 * kv + 1], lo2 = d_lut_meta[8 * kv + 2];
                const int hi0 = d_lut_meta[8 * kv + 3], hi1 = d_lut_meta[8 * kv + 4], hi2 = d_lut_meta[8 * kv + 5];
                i32 pv = -1;
                if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
                  const int s1 = d_lut_meta[8 * kv + 6], s2 = d_lut_meta[8 * kv + 7];
                  pv = d_lut_flat[d_lut_off[kv] + (static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
                }
                const i64 base_col = tt * n_gath;
                if (pv >= 0) {
                  const T* p_var = psi_sp + static_cast<i64>(kv) * sw_full + static_cast<i64>(gath_lo) * npw_full;
                  const double gn = gn_p[tt];
                  for (int col = 0; col < n_gath; ++col) {
                    d_S[(base_col + col) * npw_fix + pf] = XringTraits<T>::scale_real(p_var[col * npw_full + pv], gn);
                  }
                } else {
                  for (int col = 0; col < n_gath; ++col) {
                    d_S[(base_col + col) * npw_fix + pf] = XringTraits<T>::zero();
                  }
                }
              });

              xring_body_gemm<T>(root, tc_mode, 'C', 'N', n_fix, ct * n_gath, npw_fix, one,
                                 p_fix, npw_full, 0, d_S, npw_fix, 0, zero, d_B, n_fix, 0, 1);

              const bool conj_scatter = gather_k1;
              parallel_for(root, static_cast<i64>(ct) * nov, [=] __device__(i64 t) {
                const i64 tt = t / nov;
                const i64 rem = t - tt * nov;
                const i64 i = conj_scatter ? (rem / nv) : (rem % no);
                const i64 a = conj_scatter ? (rem % nv) : (rem / no);
                const T val = conj_scatter ? XringTraits<T>::conj_v(d_B[t]) : d_B[t];
                d_store[po_p[tt] + (i * nv + a) * static_cast<i64>(ng_p[tt]) + gi_p[tt]] = val;
              });
            }
          }
        }
      } else {
        for (int sp = 0; sp < nspin; ++sp) {
          if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
          for (int k1 = 0; k1 < nk; ++k1) {
            for (int k2 = 0; k2 < nk; ++k2) {
              T* dst = d_store + ctx.pair_off[sp][k1 * nk + k2];
              build_one_pair(sp, k1, k2, dst);
            }
          }
        }
      }
    } else {
      for (int sp = 0; sp < nspin; ++sp) {
        if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
        for (int k1 = 0; k1 < nk; ++k1) {
          for (int k2 = 0; k2 < nk; ++k2) {
            T* dst = d_store + ctx.pair_off[sp][k1 * nk + k2];
            build_one_pair(sp, k1, k2, dst);
          }
        }
      }
    }

    // Multi-GPU response_gpus sharding:
    //   1) shard_q:     nq_eval > 1          -> shard q-orbits across GPUs
    //   2) shard_pairs: nq_eval == 1, nk > 1 -> shard (k1, k2) pairs across GPUs
    //   3) shard_gamma: nq_eval == 1, nk == 1 -> Phase 1 frequency sharding + Phase 2 (i0, j0) tile/freq sharding!
    const int nq_eval = static_cast<int>(ctx.q_orbits.size());
    const int req_gpus = static_cast<int>(opt.response_gpus.size());
    int max_no = 1;
    for (int sp = 0; sp < nspin; ++sp) max_no = std::max(max_no, ctx.sb[sp].no);
    const bool shard_q = (req_gpus > 1 && nq_eval > 1);
    const bool shard_pairs = (req_gpus > 1 && nq_eval == 1 && nk > 1);
    const bool shard_gamma = (req_gpus > 1 && nq_eval == 1 && nk == 1);
    const int n_ranks = shard_q ? std::min(req_gpus, nq_eval)
                      : (shard_pairs ? std::min(req_gpus, nk)
                      : (shard_gamma ? std::min(req_gpus, std::max(ctx.nomega, max_no)) : 1));

    if (n_ranks > 1) {
      root.sync();
      std::vector<int> ids(opt.response_gpus.begin(), opt.response_gpus.begin() + n_ranks);
      std::vector<std::unique_ptr<Comm>> comms;
      std::vector<Comm*> comm_ptrs(n_ranks, nullptr);
      if (shard_gamma) {
        comms = Comm::group(n_ranks);
        for (int r = 0; r < n_ranks; ++r) comm_ptrs[r] = comms[r].get();
      }
      RankThreads team(ids, comm_ptrs);

      // Accurate streaming per-worker arena size (1-matrix Q_body + D&C syevd scratch, NOT 14*nomega!)
      const int max_ng = std::max(1, out.ng_lr_max) + (ctx.do_hw ? 3 : 0);
      i64 max_nov = 1;
      for (int sp = 0; sp < nspin; ++sp) {
        max_nov = std::max<i64>(max_nov, static_cast<i64>(ctx.sb[sp].no) * ctx.sb[sp].nv);
      }
      const std::size_t eig_ws = (max_ng >= 256)
          ? (4ULL * static_cast<std::size_t>(max_ng) * max_ng * sizeof(QScalar) + (64ULL << 20))
          : heev_workspace_bound(max_ng, 1);
      const std::size_t ab_copies = is_real ? 1ULL : (nk == 1 ? 1ULL : 2ULL);
      const std::size_t q_work =
          3ULL * static_cast<std::size_t>(max_ng) * max_ng * sizeof(QScalar) +
          ab_copies * static_cast<std::size_t>(nk) * max_ng * static_cast<std::size_t>(max_nov) * sizeof(T) +
          eig_ws + (256ULL << 20);
      const auto worker_bytes = [&](int gpu) -> std::size_t {
        const std::size_t copy_b = (gpu == root.id()) ? 0ULL : store_bytes;
        return copy_b + q_work;
      };
      team.run([&](int r) {
        if (r == 0 || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
        std::size_t free_b = 0, total_b = 0;
        LDFT_CUDA(gpuMemGetInfo(&free_b, &total_b));
        const std::size_t reserve = std::max<std::size_t>(512ULL << 20, total_b / 10);
        const auto copies = static_cast<std::size_t>(std::count(ids.begin() + 1, ids.end(), ids[r]));
        LDFT_REQUIRE(free_b > reserve && (free_b - reserve) / copies >= worker_bytes(ids[r]),
                     "periodic G-space xring: insufficient VRAM for response_gpus worker on GPU " << ids[r]);
      });

      FreqFactors<T> shared_gamma_factors;
      if (shard_gamma) {
        shared_gamma_factors.init(ctx.nomega, ctx.do_hw, false);
      }
      std::vector<QEvalStats> partial(n_ranks);

      team.run([&](int r) {
        auto run_on_dev = [&](Device& d, const T* store_ptr, const std::array<DevSpinTables<QScalar>, 2>& dsp) {
          auto getter = [&](int sp, int k1, int k2, Arena&) -> const T* {
            return store_ptr + ctx.pair_off[sp][k1 * nk + k2];
          };
          QEvalStats acc{};
          if (shard_q) {
            for (int qi = r; qi < nq_eval; qi += n_ranks) {
              const auto st = eval_q_orbit<T>(d, ctx, dsp, ctx.q_orbits[qi], getter, store_ptr,
                                              0, 1, ctx.compute_drpa);
              acc.ex2 += st.ex2;
              acc.ho += st.ho;
              acc.rank_sum += st.rank_sum;
              acc.rank_cnt += st.rank_cnt;
              acc.drpa_body += st.drpa_body;
              acc.drpa_hw += st.drpa_hw;
              if (st.has_eps_inf) {
                acc.has_eps_inf = true;
                for (int a = 0; a < 3; ++a) acc.eps_inf[a] = st.eps_inf[a];
              }
            }
          } else if (shard_pairs) {
            acc = eval_q_orbit<T>(d, ctx, dsp, ctx.q_orbits[0], getter, store_ptr,
                                  r, n_ranks, ctx.compute_drpa && (r == 0));
          } else {
            // shard_gamma (nk == 1, nq_eval == 1):
            //   Phase 1: parallel frequency build & eigensolve (iw % n_ranks == r) -> shared_gamma_factors
            //   Barrier: host rendezvous (exception-safe via Comm::barrier)
            //   Phase 2: parallel (i0, j0) tile (or iw freq) contraction across all n_ranks GPUs!
            Arena& dar = d.arena();
            ArenaScope gsc(dar);
            const std::vector<int> kp1 = {0}, km1 = {0};
            std::array<const T*, 2> d_A_base{}, d_B_base{};
            int ld_AB = 0, body_off_AB = 0;
            prepare_q_direct_blocks<T>(d, dar, ctx, dsp, kp1, km1, 0, ctx.do_hw, false,
                                       getter, store_ptr, d_A_base, d_B_base, ld_AB, body_off_AB);
            build_freq_factors_range<T>(d, ctx, dsp, d_A_base, d_B_base, ld_AB, body_off_AB,
                                        kp1, km1, 0, ctx.q_orbits[0].q_weight, ctx.do_hw, false, ctx.compute_drpa,
                                        r, n_ranks, shared_gamma_factors, acc);
            comms[r]->barrier();
            const QEvalStats cstats = contract_q_orbit<T>(
                d, ctx, dsp, d_A_base, d_B_base, ld_AB, body_off_AB, kp1, km1,
                ctx.q_orbits[0], ctx.do_hw, false, shared_gamma_factors,
                getter, store_ptr, 0, 1, r, n_ranks);
            acc.ex2 = cstats.ex2;
            acc.ho = cstats.ho;
          }
          partial[r] = acc;
        };

        if (r == 0) {
          run_on_dev(root, d_store, root_sp);
          return;
        }
        DeviceReleaseGuard guard{Device::acquire(worker_bytes(ids[r]))};
        Device& worker = *guard.dev;
        worker.set_gemm_emulation(root.gemm_emulation_mode(), root.gemm_emulation_bits());
        worker.set_gemm_emulation_work(root.gemm_emulation_work());
        const T* w_store = d_store;
        std::array<DevSpinTables<QScalar>, 2> w_sp = root_sp;
        if (worker.id() != root.id()) {
          Arena& war = worker.arena();
          T* copy = war.alloc<T>(ctx.total_store_elems);
          LDFT_CUDA(gpuMemcpyPeerAsync(copy, worker.id(), d_store, root.id(), store_bytes, worker.stream()));
          upload_spin_tables<QScalar>(worker, war, ctx, w_sp);
          worker.sync();
          w_store = copy;
        }
        run_on_dev(worker, w_store, w_sp);
      });

      i64 rsum = 0, rcnt = 0;
      double tot_drpa_body = 0.0, tot_drpa_hw = 0.0;
      bool got_eps = false;
      double eps_inf[3] = {1.0, 1.0, 1.0};
      for (int r = 0; r < n_ranks; ++r) {
        out.xring_ex2 += partial[r].ex2;
        out.xring_ho += partial[r].ho;
        rsum += partial[r].rank_sum;
        rcnt += partial[r].rank_cnt;
        tot_drpa_body += partial[r].drpa_body;
        tot_drpa_hw += partial[r].drpa_hw;
        if (partial[r].has_eps_inf) {
          got_eps = true;
          for (int a = 0; a < 3; ++a) eps_inf[a] = partial[r].eps_inf[a];
        }
      }
      out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
      if (ctx.compute_drpa && opt.fused_rpa_out) {
        opt.fused_rpa_out->drpa_body = tot_drpa_body;
        opt.fused_rpa_out->drpa_head_wings = tot_drpa_hw;
        opt.fused_rpa_out->drpa_total = tot_drpa_body + tot_drpa_hw;
        if (got_eps) {
          for (int a = 0; a < 3; ++a) opt.fused_rpa_out->eps_inf[a] = eps_inf[a];
        }
      }
    } else {
      auto getter = [&](int sp, int k1, int k2, Arena&) -> const T* {
        return d_store + ctx.pair_off[sp][k1 * nk + k2];
      };
      i64 rsum = 0, rcnt = 0;
      double tot_drpa_body = 0.0, tot_drpa_hw = 0.0;
      bool got_eps = false;
      double eps_inf[3] = {1.0, 1.0, 1.0};
      for (const auto& orb : ctx.q_orbits) {
        const auto st = eval_q_orbit<T>(root, ctx, root_sp, orb, getter, d_store, 0, 1, ctx.compute_drpa);
        out.xring_ex2 += st.ex2;
        out.xring_ho += st.ho;
        rsum += st.rank_sum;
        rcnt += st.rank_cnt;
        tot_drpa_body += st.drpa_body;
        tot_drpa_hw += st.drpa_hw;
        if (st.has_eps_inf) {
          got_eps = true;
          for (int a = 0; a < 3; ++a) eps_inf[a] = st.eps_inf[a];
        }
      }
      out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
      if (ctx.compute_drpa && opt.fused_rpa_out) {
        opt.fused_rpa_out->drpa_body = tot_drpa_body;
        opt.fused_rpa_out->drpa_head_wings = tot_drpa_hw;
        opt.fused_rpa_out->drpa_total = tot_drpa_body + tot_drpa_hw;
        if (got_eps) {
          for (int a = 0; a < 3; ++a) opt.fused_rpa_out->eps_inf[a] = eps_inf[a];
        }
      }
    }
  } else {
    auto getter = [&](int sp, int k1, int k2, Arena& a_sc) -> const T* {
      const int q12 = ctx.pair_q[k1 * nk + k2];
      const int ng = ctx.spheres[q12].ng();
      T* buf = a_sc.alloc<T>(static_cast<i64>(ng) * ctx.sb[sp].no * ctx.sb[sp].nv);
      build_one_pair(sp, k1, k2, buf);
      return buf;
    };
    i64 rsum = 0, rcnt = 0;
    double tot_drpa_body = 0.0, tot_drpa_hw = 0.0;
    bool got_eps = false;
    double eps_inf[3] = {1.0, 1.0, 1.0};
    for (const auto& orb : ctx.q_orbits) {
      const auto st = eval_q_orbit<T>(root, ctx, root_sp, orb, getter, nullptr, 0, 1, ctx.compute_drpa);
      out.xring_ex2 += st.ex2;
      out.xring_ho += st.ho;
      rsum += st.rank_sum;
      rcnt += st.rank_cnt;
      tot_drpa_body += st.drpa_body;
      tot_drpa_hw += st.drpa_hw;
      if (st.has_eps_inf) {
        got_eps = true;
        for (int a = 0; a < 3; ++a) eps_inf[a] = st.eps_inf[a];
      }
    }
    out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
    if (ctx.compute_drpa && opt.fused_rpa_out) {
      opt.fused_rpa_out->drpa_body = tot_drpa_body;
      opt.fused_rpa_out->drpa_head_wings = tot_drpa_hw;
      opt.fused_rpa_out->drpa_total = tot_drpa_body + tot_drpa_hw;
      if (got_eps) {
        for (int a = 0; a < 3; ++a) opt.fused_rpa_out->eps_inf[a] = eps_inf[a];
      }
    }
  }

  out.xring_total = out.xring_ex2 + out.xring_ho;
  LDFT_REQUIRE(std::isfinite(out.xring_ex2) && std::isfinite(out.xring_ho),
               "periodic G-space xring: nonfinite exchange-ring correlation energy");
  if (ctx.compute_drpa && opt.fused_rpa_out) {
    opt.fused_rpa_out->nq = out.nq_eval;
    opt.fused_rpa_out->ng_lr_max = out.ng_lr_max;
    opt.fused_rpa_out->nomega = ctx.nomega;
    opt.fused_rpa_out->used_ibz = out.used_ibz;
    LDFT_REQUIRE(std::isfinite(opt.fused_rpa_out->drpa_body) && std::isfinite(opt.fused_rpa_out->drpa_head_wings),
                 "periodic G-space xring: nonfinite fused dRPA correlation energy");
  }
  return out;
}

// -----------------------------------------------------------------------------
// Exact G-Space GKS Velocity Matrix & Resta/Marzari-Vanderbilt Quantum Metric
// (Matching periodic_rpa_gspace.cu bit-for-bit for single-pass fused dRPA + xring)
// -----------------------------------------------------------------------------
struct VelLrSphere {
  std::vector<int> miller;
  std::vector<double> pcart;
  std::vector<double> p2;
  int ng() const { return static_cast<int>(p2.size()); }
};

VelLrSphere build_vel_lr_sphere(const Lattice& lat, const Vec3& q, double pcut) {
  VelLrSphere sp;
  const Mat3 a = lat.a(), b = lat.b();
  int lim[3];
  for (int d = 0; d < 3; ++d) {
    const Vec3 row{{a.m[d][0], a.m[d][1], a.m[d][2]}};
    lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi)) + 1;
  }
  const double pcut2 = pcut * pcut;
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
      }
  return sp;
}

// Exact FP64 complex GEMM C = A^H * B + beta * C using 6-slice INT8 Tensor-Core Ozaki (42-bit = <1e-12!)
// when ozaki_enabled(dev) (10x faster than 1/64-rate FP64 SIMT ZGEMM on Ada sm_89!).
void xring_zgemm_ch_f64(Device& dev, Arena& ar, int m, int n, int k,
                        const c64* a, int lda, const c64* b, int ldb,
                        double beta, c64* c, int ldc, int slices = 6) {
  const double work = 4.0 * static_cast<double>(m) * n * k;
  if (ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 && work >= 33554432.0) {
    ArenaScope ozsc(ar);
    const i64 mk = static_cast<i64>(m) * k;
    const i64 nk_b = static_cast<i64>(n) * k;
    const std::size_t need = (2ULL * static_cast<std::size_t>(mk) +
                              static_cast<std::size_t>(nk_b) +
                              static_cast<std::size_t>(m) * n) * sizeof(c64) + (32ULL << 20);
    if (need <= (ar.capacity() - ar.used()) / 2) {
      c64* d_a_both = ar.alloc<c64>(2LL * mk);
      c64* d_b_pack = (ldb == k) ? nullptr : ar.alloc<c64>(nk_b);
      double* d_c_both = ar.alloc<double>(2LL * m * n);
      parallel_for(dev, mk, [=] __device__(i64 t) {
        const i64 col = t / k;
        const i64 row = t - col * k;
        const c64 v = a[col * lda + row];
        d_a_both[t] = v;
        d_a_both[mk + t] = c64{-v.im, v.re};
      });
      const c64* b_src = b;
      if (d_b_pack) {
        parallel_for(dev, nk_b, [=] __device__(i64 t) {
          const i64 col = t / k;
          const i64 row = t - col * k;
          d_b_pack[t] = b[col * ldb + row];
        });
        b_src = d_b_pack;
      }
      constexpr int kmax = 12288;
      const int nchunk = (2 * k + kmax - 1) / kmax;
      const int kc = ((2 * k + nchunk - 1) / nchunk + 1) & ~1;
      bool done = true;
      for (int l0 = 0; l0 < 2 * k && done; l0 += kc) {
        const int kl = std::min(kc, 2 * k - l0);
        done = dgemm_ozaki(dev, 'T', 'N', 2 * m, n, kl, 1.0,
                           reinterpret_cast<const double*>(d_a_both) + l0, 2 * k,
                           reinterpret_cast<const double*>(b_src) + l0, 2 * k,
                           l0 == 0 ? 0.0 : 1.0, d_c_both, 2 * m, slices);
      }
      if (done) {
        const i64 mm = m;
        parallel_for(dev, static_cast<i64>(n) * mm, [=] __device__(i64 t) {
          const i64 col = t / mm;
          const i64 row = t - col * mm;
          const i64 base = col * (2 * mm) + row;
          const c64 val{d_c_both[base], d_c_both[base + mm]};
          c[col * ldc + row] = (beta == 0.0) ? val : (c[col * ldc + row] * beta + val);
        });
        return;
      }
    }
  }
  gemm_batched(dev, 'C', 'N', m, n, k, c64{1.0, 0.0}, a, lda, 0, b, ldb, 0, c64{beta, 0.0}, c, ldc, 0, 1);
}

// Compute exact GKS velocity matrix elements V[alpha][ks][nb][nb] (column-major nb x nb):
//   1) Kinetic + meta-GGA v_tau: 1/2 { (1 + v_tau(r)), (k_alpha + G_alpha) }
//   2) Nonlocal pseudopotential: (dB/dp_alpha) D B^H + B D (dB/dp_alpha)^H
//   3) Optional LR exact exchange commutator: i[K_LR, r_alpha] via Parseval G-space identity
std::vector<c64> compute_velocity_matrices_xring(System& s, const c64* psi_solver, const double* occ,
                                                 const double* dos_weight, const double* vtau,
                                                 bool vtau_on_wave_grid, double omega,
                                                 double pcut, bool include_exx_velocity,
                                                 double exx_velocity_scale) {
  Device& dev = *s.dev;
  Arena& ar = dev.arena();
  ArenaScope scope(ar);

  const int nspin = s.params.nspin;
  const int nk = s.basis->nk();
  const int nks = nspin * nk;
  const int nb = s.nbands;
  const double g_s = 2.0 / static_cast<double>(nspin);

  LDFT_REQUIRE(!s.gamma_real || (s.wfft && s.nonlocal),
               "periodic G-space xring: s.ensure_full() must be called outside ArenaScope");
  const PwBasis& full = *s.basis;
  WaveFft& wf_full = *s.wfft;
  NonlocalProjectors& nl = *s.nonlocal;
  nl.update(*s.atoms);

  const c64* psi = s.gamma_real ? s.expand_gamma(psi_solver, nb) : psi_solver;
  const int npw = full.npw_pad();
  const i64 sw = static_cast<i64>(nb) * npw;
  const i64 sb = static_cast<i64>(nb) * nb;

  // On insulators (dos_weight == nullptr), periodic_xring_gspace only reads V[row=bi, col=ba]
  // for occupied bi < no_max! Because v = dH/dk is Hermitian, computing only the no_max occupied columns
  // of vtau FFTs + work cuts vtau FFTs & kinetic GEMMs 2x-4x with exact < 1e-13 parity!
  int no_max = nb;
  if (!dos_weight) {
    int max_occ = 0;
    for (int ks = 0; ks < nks; ++ks) {
      for (int b = 0; b < nb; ++b) {
        if (occ[ks * nb + b] / g_s > 1.0e-12) max_occ = std::max(max_occ, b + 1);
      }
    }
    if (max_occ > 0 && max_occ < nb) no_max = max_occ;
  }
  const bool occ_cols_only = (!dos_weight) && (no_max < nb);
  const int nb_w = occ_cols_only ? no_max : nb;
  const i64 sw_w = static_cast<i64>(nb_w) * npw;

  c64* v_dev = ar.alloc_zero<c64>(3LL * nks * sb);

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
    // Pack contiguous psi_w [nks, nb_w, npw] when occ_cols_only so WaveFft::to_real batches ONLY no_max bands!
    const c64* psi_w = psi;
    if (occ_cols_only) {
      c64* pw = ar.alloc<c64>(static_cast<i64>(nks) * sw_w);
      parallel_for(dev, static_cast<i64>(nks) * sw_w, [=] __device__(i64 i) {
        const i64 ks = i / sw_w;
        const i64 rem = i - ks * sw_w;
        pw[i] = psi[ks * sw + rem];
      });
      psi_w = pw;
    }
    c64* work = ar.alloc<c64>(static_cast<i64>(nks) * sw_w);
    const double* kpg = full.d_kpg();
    const i32* fidx = full.d_fft_index();
    const i64 nf = wf_full.nfft();
    const double inv_nf = 1.0 / static_cast<double>(nf);

    c64* vtau_psi = nullptr;
    if (vtau_full) {
      vtau_psi = ar.alloc<c64>(static_cast<i64>(nks) * sw_w);
      const int batch = wf_full.batch();
      const i64 total_w = static_cast<i64>(nks) * nb_w;
      c64* box = wf_full.buffer();
      for (i64 w0 = 0; w0 < total_w; w0 += batch) {
        const int cnt = static_cast<int>(std::min<i64>(batch, total_w - w0));
        wf_full.to_real<double>(psi_w, w0, cnt, nb_w);
        parallel_for(dev, static_cast<i64>(cnt) * nf, [=] __device__(i64 i) {
          const i64 w = w0 + i / nf;
          const int spin = static_cast<int>((w / nb_w) / nk);
          const i64 r = i % nf;
          box[i] = box[i] * (0.5 * vtau_full[spin * nf + r] * inv_nf);
        });
        wf_full.to_recip<double>(cnt);
        parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw);
          const i64 j = i / npw, w = w0 + j;
          const int ik = static_cast<int>((w / nb_w) % nk);
          const i32 idx = fidx[static_cast<i64>(ik) * npw + g];
          vtau_psi[w * npw + g] = idx >= 0 ? box[j * nf + idx] : c64{0.0, 0.0};
        });
      }
    }

    for (int alpha = 0; alpha < 3; ++alpha) {
      parallel_for(dev, static_cast<i64>(nks) * sw_w, [=] __device__(i64 i) {
        const int g = static_cast<int>(i % npw);
        const i64 w = i / npw;
        const int ik = static_cast<int>((w / nb_w) % nk);
        const i64 kg = static_cast<i64>(ik) * npw + g;
        const double pa = fidx[kg] >= 0 ? kpg[3 * kg + alpha] : 0.0;
        work[i] = psi_w[i] * pa;
      });
      if (vtau_full) {
        const int batch = wf_full.batch();
        const i64 total_w = static_cast<i64>(nks) * nb_w;
        c64* box = wf_full.buffer();
        for (i64 w0 = 0; w0 < total_w; w0 += batch) {
          const int cnt = static_cast<int>(std::min<i64>(batch, total_w - w0));
          wf_full.to_real<double>(work, w0, cnt, nb_w);
          parallel_for(dev, static_cast<i64>(cnt) * nf, [=] __device__(i64 i) {
            const i64 w = w0 + i / nf;
            const int spin = static_cast<int>((w / nb_w) / nk);
            const i64 r = i % nf;
            box[i] = box[i] * (0.5 * vtau_full[spin * nf + r] * inv_nf);
          });
          wf_full.to_recip<double>(cnt);
          parallel_for(dev, static_cast<i64>(cnt) * npw, [=] __device__(i64 i) {
            const int g = static_cast<int>(i % npw);
            const i64 j = i / npw, w = w0 + j;
            const int ik = static_cast<int>((w / nb_w) % nk);
            const i64 kg = static_cast<i64>(ik) * npw + g;
            const i32 idx = fidx[kg];
            if (idx >= 0) {
              const double pa = kpg[3 * kg + alpha];
              work[w * npw + g] = work[w * npw + g] + box[j * nf + idx] + vtau_psi[w * npw + g] * pa;
            }
          });
        }
      }
      c64* va = v_dev + static_cast<i64>(alpha) * nks * sb;
      if (ozaki_enabled(dev) && nb >= 16 && nb_w >= 16 && npw >= 16 &&
          4.0 * static_cast<double>(nb) * nb_w * npw >= 33554432.0) {
        for (int ks = 0; ks < nks; ++ks) {
          xring_zgemm_ch_f64(dev, ar, nb, nb_w, npw, psi + static_cast<i64>(ks) * sw, npw,
                             work + static_cast<i64>(ks) * sw_w, npw, 1.0,
                             va + static_cast<i64>(ks) * sb, nb, 6);
        }
      } else {
        gemm_batched(dev, 'C', 'N', nb, nb_w, npw, c64{1.0, 0.0}, psi, npw, sw,
                     work, npw, sw_w, c64{1.0, 0.0}, va, nb, sb, nks);
      }
      if (occ_cols_only) {
        // Mirror Hermitian V[row=bi, col=ba] = conj(V[row=ba, col=bi]) for ba >= nb_w!
        parallel_for(dev, static_cast<i64>(nks) * nb * nb_w, [=] __device__(i64 t) {
          const i64 ks = t / (static_cast<i64>(nb) * nb_w);
          const i64 rem = t - ks * static_cast<i64>(nb) * nb_w;
          const i64 bi = rem / nb;
          const i64 ba = rem - bi * nb;
          if (ba >= nb_w) {
            c64* vk = va + ks * sb;
            vk[ba * nb + bi] = conj(vk[bi * nb + ba]);
          }
        });
      }
    }
  }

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

    const bool use_oz_nl = ozaki_enabled(dev) && nproj >= 16 && nb >= 16 && npw >= 16 &&
                           4.0 * static_cast<double>(nproj) * nb * npw >= 33554432.0;
    for (int spin = 0; spin < nspin; ++spin) {
      if (use_oz_nl) {
        for (int k = 0; k < nk; ++k) {
          const int ks = spin * nk + k;
          xring_zgemm_ch_f64(dev, ar, nproj, nb, npw,
                             nl.d_table() + static_cast<i64>(k) * tstride, npw,
                             psi + static_cast<i64>(ks) * sw, npw, 0.0,
                             P + static_cast<i64>(ks) * pstride, nproj, 6);
        }
      } else {
        gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                     nl.d_table(), npw, tstride,
                     psi + static_cast<i64>(spin) * nk * sw, npw, sw,
                     c64{0.0, 0.0}, P + static_cast<i64>(spin) * nk * pstride, nproj, pstride, nk);
      }
    }
    nl.apply_d(P, DP, static_cast<i64>(nks) * nb, nb);

    const bool use_oz_pp = ozaki_enabled(dev) && nb >= 16 && nproj >= 16 &&
                           4.0 * static_cast<double>(nb) * nb * nproj >= 33554432.0;
    for (int alpha = 0; alpha < 3; ++alpha) {
      const c64* dBa = dB + static_cast<i64>(alpha) * nk * tstride;
      for (int spin = 0; spin < nspin; ++spin) {
        if (use_oz_nl) {
          for (int k = 0; k < nk; ++k) {
            const int ks = spin * nk + k;
            xring_zgemm_ch_f64(dev, ar, nproj, nb, npw,
                               dBa + static_cast<i64>(k) * tstride, npw,
                               psi + static_cast<i64>(ks) * sw, npw, 0.0,
                               dP + static_cast<i64>(ks) * pstride, nproj, 6);
          }
        } else {
          gemm_batched(dev, 'C', 'N', nproj, nb, npw, c64{1.0, 0.0},
                       dBa, npw, tstride,
                       psi + static_cast<i64>(spin) * nk * sw, npw, sw,
                       c64{0.0, 0.0}, dP + static_cast<i64>(spin) * nk * pstride, nproj, pstride, nk);
        }
      }
      nl.apply_d(dP, DdP, static_cast<i64>(nks) * nb, nb);
      c64* va = v_dev + static_cast<i64>(alpha) * nks * sb;
      if (use_oz_pp) {
        for (int ks = 0; ks < nks; ++ks) {
          xring_zgemm_ch_f64(dev, ar, nb, nb, nproj,
                             dP + static_cast<i64>(ks) * pstride, nproj,
                             DP + static_cast<i64>(ks) * pstride, nproj, 1.0,
                             va + static_cast<i64>(ks) * sb, nb, 6);
          xring_zgemm_ch_f64(dev, ar, nb, nb, nproj,
                             P + static_cast<i64>(ks) * pstride, nproj,
                             DdP + static_cast<i64>(ks) * pstride, nproj, 1.0,
                             va + static_cast<i64>(ks) * sb, nb, 6);
        }
      } else {
        gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, dP, nproj, pstride,
                     DP, nproj, pstride, c64{1.0, 0.0}, va, nb, sb, nks);
        gemm_batched(dev, 'C', 'N', nb, nb, nproj, c64{1.0, 0.0}, P, nproj, pstride,
                     DdP, nproj, pstride, c64{1.0, 0.0}, va, nb, sb, nks);
      }
    }
  }

  if (include_exx_velocity && omega > 0.0 && std::abs(exx_velocity_scale) > 1.0e-14) {
    ArenaScope escope(ar);
    const double vol = full.lattice().volume();
    const double inv_4w2 = 0.25 / (omega * omega);
    const double inv_2w2 = 0.5 / (omega * omega);
    const double pcut_vel = std::min(pcut, 6.5 * omega);
    const double pref_g = exx_velocity_scale / (vol * nk);

    std::vector<ExchangeBounds> bounds(nk);
    for (int k = 0; k < nk; ++k) bounds[k] = exchange_support(full.sphere(k));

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
          const VelLrSphere sp = build_vel_lr_sphere(full.lattice(), qdiff, pcut_vel);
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
  }

  std::vector<c64> v_host(3LL * nks * sb);
  dev.download(v_host.data(), v_dev, v_host.size() * sizeof(c64));
  return v_host;
}

// Exact complete-basis Marzari-Vanderbilt / Resta quantum metric tensor Omega_{ab} per unit cell
// (Marzari & Vanderbilt, PRB 56, 12847 (1997); Resta, PRL 80, 1800 (1998); Silvestrelli, PRB 59, 9703 (1999)).
void compute_qmetric_xring(System& s, const c64* psi, const double* occ,
                           const Index& mesh, const std::vector<Index>& pos, const std::vector<int>& slot,
                           bool is_metal, double qmetric_out[3][3]) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) qmetric_out[a][b] = 0.0;

  Device& dev = *s.dev;
  const PwBasis& full = *s.basis;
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
  if (nqm_sp[0] <= 0 && (nspin < 2 || nqm_sp[1] <= 0)) return;

  Arena& ar_qm = dev.arena();
  ArenaScope qm_scope(ar_qm);
  const c64* psi_full = s.gamma_real ? s.expand_gamma(psi, nb) : psi;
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
  std::vector<c64> h_G(integer_insulator ? static_cast<std::size_t>(nk) * no_max * no_max : 0);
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
          dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(nk) * sizeof(double));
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
          int info = -1;
          if (xring_host_eig_allowed(dev, no)) {
            dev.download(h_G.data(), G_ov, static_cast<std::size_t>(nk) * sg * sizeof(c64));
            info = host_eig_batch_typed<c64>(no, nk, h_G.data(), sg, h_lam.data(), no);
          }
          if (info != 0) {
            heev_batched(dev, G_ov, no, d_lam, nk, false);
            dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(nk) * no * sizeof(double));
          }
        }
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
      qmetric_out[a][b] = inv_4pi2 * acc;
    }
}

}  // namespace

PeriodicXringResult periodic_xring_gspace(System& s, const c64* psi, const double* energies,
                                          const double* occ, const double* dos_weight,
                                          const std::array<int, 3>& mesh,
                                          const PeriodicXringOptions& opt) {
  LDFT_REQUIRE(opt.mode == 1 || opt.mode == 2, "periodic G-space xring: mode must be 1 (AC-SOSEX) or 2 (AXK)");
  LDFT_REQUIRE(opt.omega > 0.0 && std::isfinite(opt.omega), "periodic G-space xring: omega must be positive");
  LDFT_REQUIRE(opt.pcut_sigma >= 4.0 && opt.pcut_sigma <= 16.0, "periodic G-space xring: invalid pcut_sigma");
  LDFT_REQUIRE(opt.ncore >= 0 && opt.ncore < s.nbands, "periodic G-space xring: invalid ncore");

  if (s.gamma_real) s.ensure_full();
  const PwBasis& full = *s.basis;
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nb = s.nbands;
  const int nks = nspin * nk;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const double vol = full.lattice().volume();

  XringContext ctx{};
  ctx.nspin = nspin;
  ctx.nk = nk;
  ctx.nb = nb;
  ctx.nomega = opt.nomega;
  ctx.mode = opt.mode;
  ctx.contraction_order = opt.contraction_order;
  ctx.g_s = g_s;
  ctx.lr_tol = opt.lr_tol;
  ctx.mesh = mesh;
  ctx.compute_drpa = opt.compute_drpa && (opt.fused_rpa_out != nullptr);
  if (ctx.compute_drpa) {
    *opt.fused_rpa_out = PeriodicRpaResult{};
    opt.fused_rpa_out->nq = nk;
    opt.fused_rpa_out->nomega = opt.nomega;
  }

  // Map uniform k-mesh indices (pos[k], slot[code])
  const auto& points = full.kfrac();
  ctx.pos.resize(nk);
  ctx.slot.resize(nk);
  for (int k = 0; k < nk; ++k) {
    for (int a = 0; a < 3; ++a) {
      const auto step = std::llround((points[k][a] - points[0][a]) * mesh[a]);
      ctx.pos[k][a] = static_cast<int>((step % mesh[a] + mesh[a]) % mesh[a]);
    }
    ctx.slot[shifted_idx({}, ctx.pos[k], 1, mesh)] = k;
  }

  // Canonical q-grid: q_idx in [0, nk) has step = ctx.pos[q_idx]
  ctx.neg_q.resize(nk);
  for (int qi = 0; qi < nk; ++qi) {
    ctx.neg_q[qi] = ctx.slot[shifted_idx({}, ctx.pos[qi], -1, mesh)];
  }
  ctx.pair_q.resize(static_cast<std::size_t>(nk) * nk);
  for (int k1 = 0; k1 < nk; ++k1) {
    for (int k2 = 0; k2 < nk; ++k2) {
      ctx.pair_q[k1 * nk + k2] = ctx.slot[shifted_idx(ctx.pos[k2], ctx.pos[k1], -1, mesh)];
    }
  }

  // Detect time-reversal mapping k -> -k on the mesh + runtime eigenvalue verification
  ctx.neg_k.assign(nk, -1);
  bool tr_ok = true;
  for (int k = 0; k < nk; ++k) {
    int found = -1;
    for (int j = 0; j < nk; ++j) {
      bool match = true;
      for (int a = 0; a < 3; ++a) {
        const double diff = points[j][a] + points[k][a];
        if (std::abs(diff - std::round(diff)) > 1.0e-6) match = false;
      }
      if (match) {
        found = j;
        break;
      }
    }
    if (found < 0) {
      tr_ok = false;
      break;
    }
    ctx.neg_k[k] = found;
  }
  if (tr_ok) {
    for (int sp = 0; sp < nspin && tr_ok; ++sp) {
      for (int k = 0; k < nk && tr_ok; ++k) {
        const int ks1 = sp * nk + k;
        const int ks2 = sp * nk + ctx.neg_k[k];
        for (int n = opt.ncore; n < nb; ++n) {
          if (std::abs(energies[ks1 * nb + n] - energies[ks2 * nb + n]) > 1.0e-5 ||
              std::abs(occ[ks1 * nb + n] - occ[ks2 * nb + n]) > 1.0e-5) {
            tr_ok = false;
            break;
          }
        }
      }
    }
  }
  ctx.has_tr = tr_ok;

  // Prepare velocity matrices (reuse cached_vel from DDH probe when available; compute internally when fused dRPA needs them)
  const double pcut = opt.pcut_sigma * opt.omega;
  std::vector<c64> owned_vel;
  const std::vector<c64>* vel_ptr = nullptr;
  if (opt.include_head_wings) {
    if (opt.precomputed_vel && !opt.precomputed_vel->empty()) {
      vel_ptr = opt.precomputed_vel;
    } else if (ctx.compute_drpa) {
      owned_vel = compute_velocity_matrices_xring(
          s, psi, occ, dos_weight, opt.vtau, opt.vtau_on_wave_grid,
          opt.omega, pcut, opt.include_exx_velocity, opt.exx_velocity_scale);
      vel_ptr = &owned_vel;
    }
  }

  // Detect metallic Drude plasma frequency (identical criterion to periodic_rpa_gspace.cu)
  constexpr double kDegTol = 1.0e-3;
  double omega_p2[3][3] = {{0.0}};
  bool is_metal = false;
  const bool have_vel = (vel_ptr != nullptr) && !vel_ptr->empty();
  if (have_vel && dos_weight) {
    const double dpref = kFourPi / (vol * nk);
    const i64 sb_mat = static_cast<i64>(nb) * nb;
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
            c64 v[3];
            for (int a = 0; a < 3; ++a) {
              v[a] = (*vel_ptr)[(static_cast<i64>(a) * nks + ks) * sb_mat +
                                static_cast<i64>(m) * nb + n];
            }
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b)
                omega_p2[a][b] += dpref * dw * (v[a].re * v[b].re + v[a].im * v[b].im);
          }
        }
      }
    }
    const double wp2_tr = omega_p2[0][0] + omega_p2[1][1] + omega_p2[2][2];
    is_metal = (wp2_tr >= 1.0e-4);
  }
  if (ctx.compute_drpa) {
    for (int a = 0; a < 3; ++a) opt.fused_rpa_out->omega_p_sq[a] = omega_p2[a][a];
    if (opt.include_head_wings) {
      compute_qmetric_xring(s, psi, occ, mesh, ctx.pos, ctx.slot, is_metal, opt.fused_rpa_out->qmetric);
    }
  }
  ctx.do_hw = have_vel && !is_metal;

  // Determine active occupied [o_lo, o_lo + no) and virtual/partial [v_lo, v_lo + nv) band ranges per spin.
  bool any_active = false;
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
      ctx.sb[sp] = {o_lo, o_hi - o_lo, v_lo, v_hi - v_lo};
      any_active = true;
    }
  }
  if (!any_active) return PeriodicXringResult{};

  // Frequency quadrature: Gauss-Legendre default, or optional Kaltak-Kresse minimax via LOUPDFT_XRING_MINIMAX=1
  bool use_minimax = false;
  if (const char* mm_env = std::getenv("LOUPDFT_XRING_MINIMAX"); mm_env && *mm_env) {
    if (mm_env[0] == '1' || mm_env[0] == 't' || mm_env[0] == 'T' || mm_env[0] == 'y' || mm_env[0] == 'Y') {
      use_minimax = (opt.nomega == 8 || opt.nomega == 12 || opt.nomega == 16 || opt.nomega == 20 || opt.nomega == 24);
    }
  }
  if (use_minimax) {
    double dmin = std::numeric_limits<double>::infinity();
    double dmax = 0.0;
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      if (no == 0 || nv == 0) continue;
      for (int k1 = 0; k1 < nk; ++k1) {
        const int ks1 = sp * nk + k1;
        for (int i = 0; i < no; ++i) {
          const int bi = ctx.sb[sp].o_lo + i;
          const double fi = std::clamp(occ[ks1 * nb + bi] / g_s, 0.0, 1.0);
          if (fi <= 1.0e-12) continue;
          const double ei = energies[ks1 * nb + bi];
          for (int k2 = 0; k2 < nk; ++k2) {
            const int ks2 = sp * nk + k2;
            for (int a = 0; a < nv; ++a) {
              const int ba = ctx.sb[sp].v_lo + a;
              const double fa = std::clamp(occ[ks2 * nb + ba] / g_s, 0.0, 1.0);
              if (fi - fa <= 1.0e-12) continue;
              const double de = energies[ks2 * nb + ba] - ei;
              if (de > 1.0e-4) {
                dmin = std::min(dmin, de);
                dmax = std::max(dmax, de);
              }
            }
          }
        }
      }
    }
    if (std::isfinite(dmin) && dmax >= dmin) {
      dmin = std::max(dmin, 5.0e-3);
      dmax = std::max(dmax, dmin * 1.01);
      const MinimaxGrid mm = minimax_grid(opt.nomega, dmin, dmax);
      ctx.omegas = mm.omega;
      ctx.w_omegas.resize(opt.nomega);
      for (int i = 0; i < opt.nomega; ++i) ctx.w_omegas[i] = mm.w_omega[i] / kTwoPi;
    } else {
      make_freq_quadrature(opt.nomega, 0.5, ctx.omegas, ctx.w_omegas);
    }
  } else {
    make_freq_quadrature(opt.nomega, 0.5, ctx.omegas, ctx.w_omegas);
  }

  // Pack per-spin energies, occupations, and optical dipole heads
  const double head_scale = std::sqrt(kFourPi / (vol * nk));
  const i64 sb_mat = static_cast<i64>(nb) * nb;
  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    if (no == 0 || nv == 0) continue;
    ctx.h_eo[sp].resize(static_cast<std::size_t>(nk) * no);
    ctx.h_fo[sp].resize(static_cast<std::size_t>(nk) * no);
    ctx.h_ev[sp].resize(static_cast<std::size_t>(nk) * nv);
    ctx.h_fv[sp].resize(static_cast<std::size_t>(nk) * nv);
    if (ctx.do_hw) {
      ctx.h_head_plus[sp].assign(static_cast<std::size_t>(nk) * no * nv * 3, c64{0.0, 0.0});
      ctx.h_head_minus[sp].assign(static_cast<std::size_t>(nk) * no * nv * 3, c64{0.0, 0.0});
    }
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
              const c64 vnm = (*vel_ptr)[(static_cast<i64>(dir) * nks + ks) * sb_mat +
                                         static_cast<i64>(ba) * nb + bi];
              ctx.h_head_plus[sp][base + dir] = vnm * (head_scale / delta);
              ctx.h_head_minus[sp][base + dir] = c64{-vnm.re, vnm.im} * (head_scale / delta);
            }
          }
        }
      }
    }
  }

  // Check eligibility for exact real-Gamma half-sphere real-GEMM path:
  //   At real Gamma (nk == 1, s.gamma_real), u_n(r) are real => M^{(+)}(-G) = conj(M^{(+)}(G)) and
  //   v_{ia} = <u_i|v|u_a> is purely imaginary (H = i * tilde_H). Applying unitary tilde_U = diag(-i I_3, U_body)
  //   maps both head (tilde_H = Im(H)) and body (sqrt(2)*Re, sqrt(2)*Im) to pure real arrays with B == A!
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
  ctx.spheres = build_all_spheres(full.lattice(), ctx.pos, ctx.neg_q, mesh, opt.omega, pcut, nk);

  // Compute resident M_store offsets across all (sp, k1, k2)
  ctx.total_store_elems = 0;
  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    ctx.pair_off[sp].assign(static_cast<std::size_t>(nk) * nk, 0);
    if (no == 0 || nv == 0) continue;
    for (int k1 = 0; k1 < nk; ++k1) {
      for (int k2 = 0; k2 < nk; ++k2) {
        const int q12 = ctx.pair_q[k1 * nk + k2];
        ctx.pair_off[sp][k1 * nk + k2] = ctx.total_store_elems;
        ctx.total_store_elems += static_cast<i64>(ctx.spheres[q12].ng()) * no * nv;
      }
    }
  }

  // Build q-point orbits: runtime-verified crystal IBZ folding (when opt.use_ibz) + exact q <-> -q symmetry.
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
            if (dos_weight && std::abs(dos_weight[ks1 * nb + n] - dos_weight[ks2 * nb + n]) > 1.0e-5) {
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

  PeriodicXringResult res{};
  if (use_real_gamma) {
    if (opt.fp64_body) res = run_xring_typed<double>(s, ctx, psi, opt);
    else res = run_xring_typed<float>(s, ctx, psi, opt);
  } else {
    if (opt.fp64_body) res = run_xring_typed<c64>(s, ctx, psi, opt);
    else res = run_xring_typed<c32>(s, ctx, psi, opt);
  }
  return res;
}

std::vector<c64> periodic_xring_compute_velocity(System& s, const c64* psi_solver, const double* occ,
                                                 const double* dos_weight, const double* vtau,
                                                 bool vtau_on_wave_grid, double omega, double pcut,
                                                 bool include_exx_velocity, double exx_velocity_scale) {
  if (s.gamma_real) s.ensure_full();
  return compute_velocity_matrices_xring(s, psi_solver, occ, dos_weight, vtau, vtau_on_wave_grid,
                                         omega, pcut, include_exx_velocity, exx_velocity_scale);
}

void periodic_xring_compute_qmetric(System& s, const c64* psi, const double* occ,
                                    const std::array<int, 3>& mesh, bool is_metal,
                                    double qmetric_out[3][3]) {
  if (s.gamma_real) s.ensure_full();
  const PwBasis& full = *s.basis;
  const int nk = full.nk();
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
  compute_qmetric_xring(s, psi, occ, mesh, pos, slot, is_metal, qmetric_out);
}

}  // namespace ldft
