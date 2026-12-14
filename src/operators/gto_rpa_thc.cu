// Layer 3 (operators): Unified O(N^4)/O(N^3) GPU molecular correlation engine (gto_rpa_thc.hpp).
//
// References:
// - LS-THC: R. M. Parrish, E. G. Hohenstein, T. J. Martinez & C. D. Sherrill,
//   J. Chem. Phys. 137, 224106 (2012); J. Chem. Phys. 138, 194107 (2013).
// - THC-MP2 & gradients: C. Song & T. J. Martinez,
//   J. Chem. Phys. 144, 174111 (2016); J. Chem. Phys. 147, 161723 (2017).
// - O(N^4) THC exchange-MP2 / SOSEX: J. Lee, L. Lin & M. Head-Gordon,
//   J. Chem. Theory Comput. 16, 243 (2020).
// - RI-dRPA / AC-SOSEX / AXK: H. Eshuis, J. Yarkony & F. Furche, J. Chem. Phys. 132, 234114 (2010);
//   G. Jansen, R.-F. Liu & J. G. Angyan, J. Chem. Phys. 133, 174106 (2010);
//   J. E. Bates & F. Furche, J. Chem. Phys. 139, 171103 (2013).
// - kappa-MP2 & sigma^2-MP2: J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018);
//   J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021).
// - Contour-shifted exponential sums: D. Braess & W. Hackbusch, IMA J. Numer. Anal. 25, 685 (2005);
//   G. Beylkin & L. Monzon, Appl. Comput. Harmon. Anal. 19, 17 (2005).
// - Minimax (tau, i*omega) grids: M. Kaltak & G. Kresse, Phys. Rev. B 101, 205145 (2020);
//   M. Azizi et al. (GreenX), J. Open Source Softw. 8, 5570 (2023).
// - Analytic RI-dRPA gradients & GIAO NMR: A. M. Burow, J. E. Bates, F. Furche & H. Eshuis,
//   J. Chem. Theory Comput. 10, 180 (2014); J. Gauss, J. Chem. Phys. 99, 3629 (1993);
//   S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012).
// - Split-BF16/FP16 & Ozaki-I GEMMs: G. Henry et al., Proc. ARITH 2019; H. Ootomo & R. Yokota,
//   IJHPCA 36, 517 (2022); K. Ozaki, T. Ogita, S. Oishi & S. M. Rump, Numer. Algorithms 59, 95 (2012).
#include "operators/gto_rpa_thc.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/arena.hpp"
#include "core/comm.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/host_lapack.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/quadrature_tables.hpp"

namespace ldft::gto {
namespace thc_detail {

constexpr double kTwoPi = 6.283185307179586476925;
constexpr double kDegTol = 1.0e-3;  // Degeneracy cluster threshold for exact 2nd Frechet derivatives (Ha)

inline double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

inline void propagate_precision(const Device& root, Device& worker) {
  const int mode = root.gemm_emulation_mode();
  const int bits = root.gemm_emulation_bits();
  if (mode != 0 || bits != 0) {
    worker.set_gemm_emulation(mode, bits);
    worker.set_gemm_emulation_work(root.gemm_emulation_work());
  }
}

struct DrainOnError {
  Device& root;
  ~DrainOnError() {
    if (std::uncaught_exceptions()) (void)gpuStreamSynchronize(root.stream());
  }
};

// ============================================================================
// BLAS / Tensor-Core / Ozaki-I dispatchers
// ============================================================================

inline void thc_sgemm_tc(Device& dev, char op_a, char op_b, int m, int n, int k, float alpha, const float* a, int lda,
                         const float* b, int ldb, float beta, float* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  gemm_batched_tc(dev, default_corr_tc_mode(dev), op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

inline void thc_dgemm(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                      const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) >= 16777216.0) {
    const int kp = std::min(k, 12288);
    const int kp16 = ((kp + 15) / 16) * 16;
    const int n_max = std::max(256, static_cast<int>((96ULL << 20) / (8ULL * static_cast<std::size_t>(kp16))));
    if (n <= n_max) {
      gemm_f64(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      return;
    }
    for (int j0 = 0; j0 < n; j0 += n_max) {
      const int nj = std::min(n_max, n - j0);
      const double* bj = b + (op_b == 'N' ? static_cast<i64>(j0) * ldb : static_cast<i64>(j0));
      double* cj = c + static_cast<i64>(j0) * ldc;
      gemm_f64(dev, op_a, op_b, m, nj, k, alpha, a, lda, bj, ldb, beta, cj, ldc);
    }
    return;
  }
  gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

template <class T>
inline void thc_gemm_t(Device& dev, char op_a, char op_b, int m, int n, int k, T alpha, const T* a, int lda,
                       const T* b, int ldb, T beta, T* c, int ldc) {
  if constexpr (std::is_same_v<T, float>) {
    thc_sgemm_tc(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  } else {
    thc_dgemm(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }
}

template <class T>
inline void thc_gemm_batched_t(Device& dev, char op_a, char op_b, int m, int n, int k, T alpha, const T* a, int lda,
                               i64 stride_a, const T* b, int ldb, i64 stride_b, T beta, T* c, int ldc, i64 stride_c,
                               int batch) {
  if (m <= 0 || n <= 0 || k <= 0 || batch <= 0) return;
  if constexpr (std::is_same_v<T, float>) {
    gemm_batched_tc(dev, default_corr_tc_mode(dev), op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b,
                    beta, c, ldc, stride_c, batch);
  } else {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
  }
}

// ============================================================================
// Device-safe scalar math primitives (ZERO std:: calls inside LDFT_HD)
// ============================================================================

// Higher-order exchange-ring screening defect Delta m(q) = 1/2 - m(q) >= 0 for q >= 0.
// xring_kind == 1 (AC-SOSEX): Jansen, Liu & Angyan, JCP 133, 174106 (2010).
// xring_kind == 2 (AXK):      Bates & Furche, JCP 139, 171103 (2013).
LDFT_HD inline double delta_m_eval(double q, int xring_kind) {
  if (q <= 0.0) return 0.0;
  if (xring_kind == 1) {
    if (q < 1.0e-4) {
      const double q2 = q * q;
      return q * (1.0 / 3.0) - q2 * 0.25 + q2 * q * 0.2 - q2 * q2 * (1.0 / 6.0);
    }
    const double dm = 0.5 - (q - log1p(q)) / (q * q);
    return dm > 0.0 ? dm : 0.0;
  }
  if (q < 1.0e-4) {
    const double q2 = q * q;
    return q * (2.0 / 3.0) - q2 * 0.75 + q2 * q * 0.8 - q2 * q2 * (5.0 / 6.0);
  }
  const double dm = 0.5 - (log1p(q) - q / (1.0 + q)) / (q * q);
  return dm > 0.0 ? dm : 0.0;
}

// Exact derivative Delta m'(q) for Daleckii-Krein implicit xring adjoints.
LDFT_HD inline double delta_m_prime(double q, int xring_kind) {
  if (q < 5.0e-2) {
    double acc = 0.0;
    double qp = 1.0;
    for (int n = 1; n <= 16; ++n) {
      const double num = (xring_kind == 1) ? static_cast<double>(n) : static_cast<double>(n * (n + 1));
      const double coef = num / static_cast<double>(n + 2);
      acc += ((n & 1) ? coef : -coef) * qp;
      qp *= q;
    }
    return acc;
  }
  const double q2 = q * q;
  const double q3 = q2 * q;
  if (xring_kind == 1) {
    return (q - 2.0 * log1p(q)) / q3 + 1.0 / (q2 * (1.0 + q));
  }
  const double u = 1.0 + q;
  return (2.0 * log1p(q)) / q3 - (2.0 + 3.0 * q) / (q2 * u * u);
}

// Exact first divided difference Delta m^[1](a, b) = (Delta m(a) - Delta m(b)) / (a - b).
LDFT_HD inline double delta_m_dd1(double a, double b, int xring_kind) {
  const double qa = a > 0.0 ? a : 0.0;
  const double qb = b > 0.0 ? b : 0.0;
  const double diff = qa - qb;
  const double mid = 0.5 * (qa + qb);
  if (fabs(diff) > 1.0e-3 * (mid > 1.0 ? mid : 1.0)) {
    return (delta_m_eval(qa, xring_kind) - delta_m_eval(qb, xring_kind)) / diff;
  }
  constexpr double kHalfInvSqrt3 = 0.28867513459481288225;
  const double off = kHalfInvSqrt3 * diff;
  return 0.5 * (delta_m_prime(mid - off, xring_kind) + delta_m_prime(mid + off, xring_kind));
}

// Reduced screening kernel psi(q) = Delta m(q) / q (C^inf smooth at q = 0: 1/3 for SOSEX, 2/3 for AXK).
LDFT_HD inline double psi_eval(double q, int xring_kind) {
  const double qq = q > 0.0 ? q : 0.0;
  if (qq < 5.0e-2) {
    double acc = 0.0;
    double qp = 1.0;
    for (int n = 0; n < 16; ++n) {
      const double coef = (xring_kind == 1) ? (1.0 / static_cast<double>(n + 3))
                                            : (static_cast<double>(n + 2) / static_cast<double>(n + 3));
      acc += ((n & 1) ? -coef : coef) * qp;
      qp *= qq;
    }
    return acc;
  }
  return delta_m_eval(qq, xring_kind) / qq;
}

LDFT_HD inline double psi_prime(double q, int xring_kind) {
  const double qq = q > 0.0 ? q : 0.0;
  if (qq < 5.0e-2) {
    double acc = 0.0;
    double qp = 1.0;
    for (int n = 1; n <= 16; ++n) {
      const double num = (xring_kind == 1) ? static_cast<double>(n) : static_cast<double>(n * (n + 2));
      const double coef = num / static_cast<double>(n + 3);
      acc += ((n & 1) ? -coef : coef) * qp;
      qp *= qq;
    }
    return acc;
  }
  const double q2 = qq * qq;
  const double q3 = q2 * qq;
  const double q4 = q2 * q2;
  const double u = 1.0 + qq;
  if (xring_kind == 1) {
    return -0.5 / q2 + 2.0 / q3 - 3.0 * log1p(qq) / q4 + 1.0 / (q3 * u);
  }
  return -0.5 / q2 + 3.0 * log1p(qq) / q4 - (3.0 + 4.0 * qq) / (q3 * u * u);
}

LDFT_HD inline double psi_dd1(double a, double b, int xring_kind) {
  const double qa = a > 0.0 ? a : 0.0;
  const double qb = b > 0.0 ? b : 0.0;
  const double diff = qa - qb;
  const double mid = 0.5 * (qa + qb);
  if (fabs(diff) > 1.0e-3 * (mid > 1.0 ? mid : 1.0)) {
    return (psi_eval(qa, xring_kind) - psi_eval(qb, xring_kind)) / diff;
  }
  constexpr double kHalfInvSqrt3 = 0.28867513459481288225;
  const double off = kHalfInvSqrt3 * diff;
  return 0.5 * (psi_prime(mid - off, xring_kind) + psi_prime(mid + off, xring_kind));
}

// Evaluate phi_1(z) = (exp(z) - 1) / z accurately for all real z <= 0.
LDFT_HD inline double phi1_neg_hd(double z) {
  if (fabs(z) < 1.0e-4) {
    return 1.0 + z * (0.5 + z * ((1.0 / 6.0) + z * ((1.0 / 24.0) + z * (1.0 / 120.0))));
  }
  return expm1(z) / z;
}

// Derivative phi_1'(z) = int_0^1 t exp(t z) dt for z <= 0.
LDFT_HD inline double phi1_prime_neg_hd(double z) {
  if (fabs(z) < 2.0e-2) {
    double acc = 0.0;
    double term = 1.0;
    for (int n = 0; n < 12; ++n) {
      acc += term / static_cast<double>(n + 2);
      term = term * z / static_cast<double>(n + 1);
    }
    return acc;
  }
  return (exp(z) - phi1_neg_hd(z)) / z;
}

// Smooth first divided difference D1(a, b; beta) = (exp(beta * a) - exp(beta * b)) / (a - b).
// Assumes beta * a <= 0 and beta * b <= 0 (guaranteed by Fermi-level energy shift).
LDFT_HD inline double exp_dd1_hd(double a, double b, double beta) {
  const double u = beta * a;
  const double v = beta * b;
  const double umax = u > v ? u : v;
  const double z = -fabs(u - v);
  return beta * exp(umax) * phi1_neg_hd(z);
}

// Smooth second divided difference exp_beta^[2](a, c, b) for arbitrary triplets (zero cancellation).
LDFT_HD inline double exp_dd2_hd(double a, double c, double b, double beta) {
  double u1 = beta * a;
  double u2 = beta * c;
  double u3 = beta * b;
  if (u1 < u2) {
    const double t = u1;
    u1 = u2;
    u2 = t;
  }
  if (u2 < u3) {
    const double t = u2;
    u2 = u3;
    u3 = t;
  }
  if (u1 < u2) {
    const double t = u1;
    u1 = u2;
    u2 = t;
  }
  // Now u3 <= u2 <= u1 <= 0.
  const double x = u2 - u1;  // <= 0
  const double y = u3 - u1;  // <= x <= 0
  double psi2 = 0.0;
  if (fabs(y) <= 1.0e-2) {
    // 4-point Gauss-Legendre on [0, 1] for int_0^1 (1 - s) exp(s x) phi_1((1 - s) y) ds.
    constexpr double kNodes[4] = {0.06943184420297371239, 0.33000947820757186760, 0.66999052179242813240,
                                  0.93056815579702628761};
    constexpr double kWeights[4] = {0.17392742256872692869, 0.32607257743127307131, 0.32607257743127307131,
                                    0.17392742256872692869};
    for (int q = 0; q < 4; ++q) {
      const double s = kNodes[q];
      const double oms = 1.0 - s;
      psi2 += kWeights[q] * oms * exp(s * x) * phi1_neg_hd(oms * y);
    }
  } else if (x - y > 1.0e-2) {
    psi2 = (phi1_neg_hd(x) - phi1_neg_hd(y)) / (x - y);
  } else {
    constexpr double kHalfInvSqrt3 = 0.28867513459481288225;
    const double mid = 0.5 * (x + y);
    const double off = kHalfInvSqrt3 * (x - y);
    psi2 = 0.5 * (phi1_prime_neg_hd(mid - off) + phi1_prime_neg_hd(mid + off));
  }
  return (beta * beta) * exp(u1) * psi2;
}

// ============================================================================
// Common GPU matrix utilities
// ============================================================================

inline void symmetrize_inplace(Device& dev, int n, double* mat) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 r = idx % n64;
    const i64 c = idx / n64;
    if (r >= c) return;
    const i64 i1 = r + n64 * c;
    const i64 i2 = c + n64 * r;
    const double s = 0.5 * (mat[i1] + mat[i2]);
    mat[i1] = s;
    mat[i2] = s;
  });
}

inline void antisymmetrize_inplace(Device& dev, int n, double* mat) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 r = idx % n64;
    const i64 c = idx / n64;
    if (r > c) return;
    if (r == c) {
      mat[r + n64 * c] = 0.0;
      return;
    }
    const i64 i1 = r + n64 * c;
    const i64 i2 = c + n64 * r;
    const double a = 0.5 * (mat[i1] - mat[i2]);
    mat[i1] = a;
    mat[i2] = -a;
  });
}

inline double trace_and_add_identity(Device& dev, double* pi, int n) {
  const i64 ld = n;
  const auto s = reduce_sum<1>(dev, n, [=] __device__(i64 p, double* acc) {
    const i64 d = p + ld * p;
    const double v = pi[d];
    acc[0] += v;
    pi[d] = 1.0 + v;
  });
  return s[0];
}

inline double logdet_from_cholesky(Device& dev, const double* u, int n) {
  const i64 ld = n;
  const auto s = reduce_sum<1>(dev, n, [=] __device__(i64 p, double* acc) {
    acc[0] += 2.0 * log(u[p + ld * p]);
  });
  return s[0];
}

inline void add_f32_to_f64(Device& dev, i64 n, const float* src, double* dst) {
  parallel_for(dev, n, [=] __device__(i64 q) { dst[q] += static_cast<double>(src[q]); });
}

inline void copy_f32_to_f64(Device& dev, i64 n, const float* src, double* dst) {
  parallel_for(dev, n, [=] __device__(i64 q) { dst[q] = static_cast<double>(src[q]); });
}

template <class T>
inline double frob_norm2_t(Device& dev, const T* mat, i64 nn) {
  const auto s = reduce_sum<1>(dev, nn, [=] __device__(i64 idx, double* acc) {
    const double v = static_cast<double>(mat[idx]);
    acc[0] += v * v;
  });
  return s[0];
}

template <class T>
inline double dot_mat_t(Device& dev, const T* a, const T* b, i64 nn) {
  const auto s = reduce_sum<1>(dev, nn, [=] __device__(i64 idx, double* acc) {
    acc[0] += static_cast<double>(a[idx]) * static_cast<double>(b[idx]);
  });
  return s[0];
}

// Compute M0 = (I + Pi0)^-1 (SPD) and Wc0 = M0 - I, and return (ln det(I + Pi0) - Tr(Pi0)).
// Uses Cholesky upper inverse with syevd_real fallback for numerical robustness.
inline double invert_spd_wc0_and_drpa(Device& dev, int naux, const double* d_pi0, double* d_work, double* d_m0,
                                      double* d_wc0) {
  const i64 n = naux;
  const i64 nn = n * n;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n;
    const i64 q = idx / n;
    const double sym = 0.5 * (d_pi0[p + q * n] + d_pi0[q + p * n]);
    d_work[idx] = sym + (p == q ? 1.0 : 0.0);
  });
  const double tr = reduce_sum<1>(dev, n, [=] __device__(i64 p, double* acc) {
    acc[0] += d_pi0[p + p * n];
  })[0];
  const int info = dense_solver::cholesky_upper_inv_real(dev, d_work, naux);
  double drpa_val = 0.0;
  if (info == 0) {
    // d_work holds upper triangular U^-1 where U^T U = I + Pi0, so ln det(I + Pi0) = -2 sum log(U^-1_{pp}).
    const double logdet = reduce_sum<1>(dev, n, [=] __device__(i64 p, double* acc) {
      acc[0] += -2.0 * log(fabs(d_work[p + p * n]));
    })[0];
    drpa_val = logdet - tr;
    thc_dgemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_work, naux, d_work, naux, 0.0, d_m0, naux);
  } else {
    ArenaScope sc(dev.arena());
    double* d_eig = dev.arena().alloc<double>(naux);
    double* d_tmp = dev.arena().alloc<double>(nn);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n;
      const i64 q = idx / n;
      d_work[idx] = 0.5 * (d_pi0[p + q * n] + d_pi0[q + p * n]);
    });
    dense_solver::syevd_real(dev, d_work, naux, d_eig);
    std::vector<double> h_q(naux);
    dev.download(h_q.data(), d_eig, static_cast<std::size_t>(naux) * sizeof(double));
    for (int p = 0; p < naux; ++p) {
      const double qp = h_q[p] > 0.0 ? h_q[p] : 0.0;
      drpa_val += (qp < 1.0e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
                                : (std::log1p(qp) - qp);
    }
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 q = idx / n;
      const double qp = d_eig[q] > 0.0 ? d_eig[q] : 0.0;
      d_tmp[idx] = d_work[idx] / (1.0 + qp);
    });
    thc_dgemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_work, naux, 0.0, d_m0, naux);
  }
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n;
    const i64 q = idx / n;
    const double sym = 0.5 * (d_m0[p + q * n] + d_m0[q + p * n]);
    d_m0[idx] = sym;
    d_wc0[idx] = sym - (p == q ? 1.0 : 0.0);
  });
  return drpa_val;
}

// ============================================================================
// Orbital gap analysis & Host quadrature builders (Laplace + cosine/sine)
// ============================================================================

struct GapInfo {
  double eo_min = 0.0;
  double eo_max = 0.0;
  double ev_min = 0.0;
  double ev_max = 0.0;
  double mu_f = 0.0;
  double dmin = 1.0e-5;
  double dmax = 1.0;
};

inline GapInfo analyze_gaps(const double* eps_o, int nocc, const double* eps_v, int nvirt) {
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
  const double dmin_raw = g.ev_min - g.eo_max;
  const double dmax_raw = g.ev_max - g.eo_min;
  g.dmin = std::max(dmin_raw, 1.0e-5);
  g.dmax = std::max(dmax_raw, g.dmin * 1.0001);
  return g;
}

// 16-point and 12-point Gauss-Legendre positive half-abscissas and weights on [-1, 1].
inline constexpr double kGl16X[8] = {
    0.09501250983763744019, 0.28160355077925891323, 0.45801677765722738634, 0.61787624440264374845,
    0.75540440835500303390, 0.86563120238783174388, 0.94457502307323257608, 0.98940093499164993260,
};
inline constexpr double kGl16W[8] = {
    0.18945061045506849629, 0.18260341504492358887, 0.16915651939500253819, 0.14959598881657673208,
    0.12462897125553387205, 0.09515851168249278481, 0.06225352393864789286, 0.02715245941175409485,
};
inline constexpr double kGl12X[6] = {
    0.12523340851146891547, 0.36783149899818019375, 0.58731795428661744730,
    0.76990267419430468704, 0.90411725637047485668, 0.98156063424671925069,
};
inline constexpr double kGl12W[6] = {
    0.24914704581340278500, 0.23349253653835480876, 0.20316742672306592175,
    0.16007832854334622633, 0.10693932599531843096, 0.04717533638651182719,
};

inline void append_gl16(std::vector<RealLaplaceNode>& out, double a, double b, double sign) {
  const double mid = 0.5 * (a + b);
  const double half = 0.5 * (b - a);
  for (int i = 7; i >= 0; --i) out.push_back({mid - half * kGl16X[i], sign * half * kGl16W[i]});
  for (int i = 0; i < 8; ++i) out.push_back({mid + half * kGl16X[i], sign * half * kGl16W[i]});
}

inline void append_gl12(std::vector<RealLaplaceNode>& out, double a, double b, double sign) {
  const double mid = 0.5 * (a + b);
  const double half = 0.5 * (b - a);
  for (int i = 5; i >= 0; --i) out.push_back({mid - half * kGl12X[i], sign * half * kGl12W[i]});
  for (int i = 0; i < 6; ++i) out.push_back({mid + half * kGl12X[i], sign * half * kGl12W[i]});
}

// Tiny dense host Householder QR factorization for overdetermined regularized least squares:
//   min_c || W (E c - b) ||_2^2 + ridge_sqrt^2 ||c||_2^2
// Avoids squaring condition numbers (kappa(E) vs kappa(E^T E) = kappa(E)^2) and is factored ONCE
// per SpaceTimeGrid / sigma2 rule compression (< 0.5 ms CPU).
struct HostQrFactor {
  int m_data = 0;
  int n_cols = 0;
  int rows = 0;
  std::vector<double> r_mat;   // [rows * n_cols] row-major (upper triangle in first n_cols rows)
  std::vector<double> v_store; // packed Householder vectors
  std::vector<int> v_off;      // offset of vector j in v_store
  std::vector<double> betas;   // [n_cols]

  void factor(int m, int n, const std::vector<double>& e_mat, const double* weights, double ridge_sqrt) {
    m_data = m;
    n_cols = n;
    rows = (ridge_sqrt > 0.0) ? (m + n) : m;
    r_mat.assign(static_cast<std::size_t>(rows) * n, 0.0);
    for (int p = 0; p < m; ++p) {
      const double wp = weights ? weights[p] : 1.0;
      const double* src = e_mat.data() + static_cast<std::size_t>(p) * n;
      double* dst = r_mat.data() + static_cast<std::size_t>(p) * n;
      for (int k = 0; k < n; ++k) dst[k] = src[k] * wp;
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
      const double u0 = a_jj + sign * norm;
      const double inv_u0 = 1.0 / u0;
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

  bool solve(const std::vector<double>& b_in, const double* weights, std::vector<double>& x_out) const {
    if (n_cols <= 0 || rows < n_cols || m_data < 0 || rows < m_data) return false;
    std::vector<double> rhs(static_cast<std::size_t>(rows), 0.0);
    for (int p = 0; p < m_data; ++p) rhs[p] = b_in[p] * (weights ? weights[p] : 1.0);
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

// Domain-adapted compression of the universal sigma^2-Laplace rule (valid up to u = 10^4) onto the
// molecule's actual denominator range u in [sqrt(alpha)*2*dmin, sqrt(alpha)*2*dmax]. Drops redundant
// tiny-t full-virtual nodes and refits weights via HostQrFactor only if verified max relative error <= tol
// and max|w| <= 1.2 (FP32-safe), plus prunes negligible high-decay complex pairs (< 0.1 * tol).
inline void append_compressed_sigma2_p1(Sigma2LaplaceRule& out, double alpha, double dmin, double dmax, double scale,
                                        bool high_prec) {
  const double s = std::sqrt(alpha);
  const double u_min = s * 2.0 * dmin;
  const double u_max = s * 2.0 * dmax;
  const double tol = high_prec ? 1.0e-9 : 1.0e-7;

  bool compressed = false;
  if (u_min > 0.02 && u_max > u_min * 1.05 && u_max < 2000.0) {
    constexpr int kM = 192;
    constexpr double kPi = 3.1415926535897932384626433832795;
    const double u0 = 0.95 * u_min;
    const double u1 = 1.05 * u_max;
    const double log0 = std::log(u0);
    const double log1 = std::log(u1);
    std::vector<double> u_grid(kM), y22(kM), wt(kM);
    for (int p = 0; p < kM; ++p) {
      const double x = std::cos(kPi * static_cast<double>(p) / static_cast<double>(kM - 1));
      const double u = std::exp(0.5 * (log0 + log1) + 0.5 * (log1 - log0) * x);
      u_grid[p] = u;
      double y = 0.0;
      for (const auto& r : kSigma2UnitRealNodes) y += r.w * std::exp(-r.t * u);
      y22[p] = y;
      const double y_ref = (-std::expm1(-u * u)) / u;
      wt[p] = 1.0 / std::max(y_ref, 1.0e-12);
    }

    for (int drop = 10; drop >= 1; --drop) {
      const int n_keep = kSigma2RealCount - drop;
      std::vector<double> e_mat(static_cast<std::size_t>(kM) * n_keep);
      for (int p = 0; p < kM; ++p) {
        const double u = u_grid[p];
        for (int j = 0; j < n_keep; ++j) {
          e_mat[static_cast<std::size_t>(p) * n_keep + j] = std::exp(-kSigma2UnitRealNodes[drop + j].t * u);
        }
      }
      HostQrFactor qr;
      qr.factor(kM, n_keep, e_mat, wt.data(), 1.0e-12);
      std::vector<double> c;
      if (!qr.solve(y22, wt.data(), c)) continue;
      double max_c = 0.0;
      for (double v : c) max_c = std::max(max_c, std::fabs(v));
      if (!(max_c <= 1.2)) continue;
      double max_rel = 0.0;
      for (int p = 0; p < kM; ++p) {
        double pred = 0.0;
        for (int j = 0; j < n_keep; ++j) pred += c[j] * e_mat[static_cast<std::size_t>(p) * n_keep + j];
        max_rel = std::max(max_rel, std::fabs(pred - y22[p]) * wt[p]);
      }
      if (max_rel <= tol) {
        for (int j = 0; j < n_keep; ++j) {
          out.real_nodes.push_back({s * kSigma2UnitRealNodes[drop + j].t, scale * s * c[j]});
        }
        compressed = true;
        break;
      }
    }
  }
  if (!compressed) {
    for (const auto& r : kSigma2UnitRealNodes) out.real_nodes.push_back({s * r.t, scale * s * r.w});
  }

  const double u0 = 0.95 * std::max(u_min, 1.0e-6);
  const double y_ref_min = (u_min > 0.02) ? ((-std::expm1(-u0 * u0)) / u0) : 1.0;
  for (const auto& c : kSigma2UnitComplexPairs) {
    if (u_min > 0.02) {
      const double mag = std::exp(-c.re_z * u0) * std::hypot(c.re_c, c.im_c) / std::max(y_ref_min, 1.0e-12);
      if (mag < 0.1 * tol) continue;
    }
    out.complex_pairs.push_back({s * c.re_z, s * c.im_z, scale * s * c.re_c, scale * s * c.im_c});
  }
}

// Build unified real + complex Laplace decoupling rule for arbitrary RpaReg::kind in {0, 1, 2, 3}.
//   kind == 0: 1/D via 80-bit Remez minimax_grid (Kaltak & Kresse, PRB 2020)
//   kind == 1: (1 - exp(-kappa * D))^2 / D = int_0^kappa e^{-tD} dt - int_kappa^{2kappa} e^{-tD} dt
//              (Lee & Head-Gordon, JCTC 14, 5203 (2018)) via adaptive subdivided Gauss-Legendre
//   kind == 2: (1 - exp(-sigma * D^2)) / D via domain-compressed contour-shifted sigma2_p1_nodes
//   kind == 3: (1 - exp(-sigma * D^2))^2 / D via domain-compressed contour-shifted sigma2_p2_nodes
inline Sigma2LaplaceRule build_mp2_laplace_rule(RpaReg reg, double dmin, double dmax, bool high_prec = true) {
  LDFT_REQUIRE(reg.kind >= 0 && reg.kind <= 3, "gto_rpa_thc: invalid RpaReg.kind " << reg.kind);
  LDFT_REQUIRE(reg.param >= 0.0, "gto_rpa_thc: negative RpaReg.param");
  if (reg.kind == 2 && reg.param > 0.0) {
    Sigma2LaplaceRule rule;
    append_compressed_sigma2_p1(rule, reg.param, dmin, dmax, +1.0, high_prec);
    return rule;
  }
  if (reg.kind == 3 && reg.param > 0.0) {
    Sigma2LaplaceRule rule;
    append_compressed_sigma2_p1(rule, reg.param, dmin, dmax, +2.0, high_prec);
    append_compressed_sigma2_p1(rule, 2.0 * reg.param, dmin, dmax, -1.0, high_prec);
    return rule;
  }
  if (reg.kind == 1 && reg.param > 0.0) {
    Sigma2LaplaceRule rule;
    const double kap = reg.param;
    const double u_max = 2.0 * kap * std::max(dmax, 1.0);
    if (u_max <= 40.0) {
      append_gl16(rule.real_nodes, 0.0, kap, +1.0);
    } else {
      std::vector<double> edges;
      edges.push_back(kap);
      double cut = kap;
      int splits = 0;
      while (cut * 2.0 * std::max(dmax, 1.0) > 12.0 && splits < 8) {
        cut *= 0.125;
        edges.push_back(cut);
        ++splits;
      }
      edges.push_back(0.0);
      std::reverse(edges.begin(), edges.end());
      for (std::size_t e = 0; e + 1 < edges.size(); ++e) {
        append_gl12(rule.real_nodes, edges[e], edges[e + 1], +1.0);
      }
    }
    append_gl16(rule.real_nodes, kap, 2.0 * kap, -1.0);
    return rule;
  }
  const double d0 = std::max(dmin, 1.0e-5);
  const double d1 = std::max(dmax, d0 * 1.0001);
  const int n = minimax_recommended_n(d0, d1, 1.0e-7);
  const MinimaxGrid mg = minimax_grid(n, d0, d1);
  Sigma2LaplaceRule rule;
  rule.real_nodes.reserve(n);
  for (int k = 0; k < n; ++k) rule.real_nodes.push_back({mg.tau[k], mg.w_tau[k]});
  return rule;
}

struct SpaceTimeGrid {
  int ntau = 0;                   // frequency-transform tau nodes (O(N^3) Stage 1 / grad / NMR)
  std::vector<double> tau;        // [ntau]
  std::vector<double> gamma_cos;  // [nomega * ntau] row-major: sum_k gamma[m, k] exp(-tau[k] D) ~ 2D/(D^2 + w_m^2)
  std::vector<double> sigma_sin;  // [nomega * ntau] row-major: sum_k sigma[m, k] exp(-tau[k] D) ~ w_m/(D^2 + w_m^2)
  int ntau_lap = 0;               // Laplace tau nodes (O(N^4) Piece 1 EX2)
  std::vector<double> tau_lap;    // [ntau_lap]
  std::vector<double> w_tau;      // [ntau_lap]: sum_k w_tau[k] exp(-tau_lap[k] (D1 + D2)) ~ 1/(D1 + D2)
};

// Build imaginary-time Laplace (tau_lap, w_tau) and frequency-transform (tau, gamma_cos, sigma_sin) grids.
// - high_prec == false (FP32/SplitBf16 energy path): compact Kaltak-Kresse minimax N in {16, 20, 24} with
//   tabulated cos_transform (if omegas match) or well-conditioned (|c| <= 250) Chebyshev-Lobatto QR fit.
// - high_prec == true (FP64 energy, smooth grad_dz, GIAO NMR): padded 24-node Kaltak-Kresse Laplace grid
//   ([0.85*d0, 1.15*d1], < 2e-8 endpoint derivative error) + 56-node log-uniform tau basis fitted on 256
//   padded Chebyshev-Gauss-Lobatto nodes via a single Householder QR factorization (< 1e-10 cos/sin & < 1e-8 FD).
inline SpaceTimeGrid build_space_time_grid(double dmin, double dmax, const double* omegas, int nomega,
                                           bool need_sine, bool high_prec = false) {
  const double d0 = std::max(dmin, 1.0e-5);
  const double d1 = std::max(dmax, d0 * 1.0001);
  constexpr double kPi = 3.1415926535897932384626433832795;

  SpaceTimeGrid st;
  if (high_prec) {
    // 1. Padded 24-node Kaltak-Kresse minimax Laplace rule for O(N^4) Piece 1 EX2 (smooth interior endpoints).
    const double d0_lap = std::max(0.85 * d0, 1.0e-6);
    const double d1_lap = std::max(1.15 * d1, d0_lap * 1.0001);
    const MinimaxGrid mg_lap = minimax_grid(24, d0_lap, d1_lap);
    st.ntau_lap = mg_lap.n;
    st.tau_lap = mg_lap.tau;
    st.w_tau = mg_lap.w_tau;

    // 2. High-precision 56-node log-uniform tau basis + single Householder QR on 256 padded Chebyshev-Lobatto nodes.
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
    if (need_sine) st.sigma_sin.assign(static_cast<std::size_t>(nomega) * kN, 0.0);

    const double a_log = std::log(x_lo);
    const double b_log = std::log(x_hi);
    std::vector<double> xgrid(kM);
    std::vector<double> E(static_cast<std::size_t>(kM) * kN);
    for (int p = 0; p < kM; ++p) {
      const double s = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(p) / (kM - 1)));
      xgrid[p] = std::exp(a_log + (b_log - a_log) * s);
      double* ep = E.data() + static_cast<std::size_t>(p) * kN;
      for (int k = 0; k < kN; ++k) ep[k] = std::exp(-tau_u[k] * xgrid[p]);
    }

    HostQrFactor qr;
    qr.factor(kM, kN, E, nullptr, 1.0e-13);

    std::vector<double> target(kM);
    std::vector<double> sol(kN);
    for (int m = 0; m < nomega; ++m) {
      const double wu = omegas[m] * inv_d0;
      const double wu2 = wu * wu;
      for (int p = 0; p < kM; ++p) target[p] = (2.0 * xgrid[p]) / (xgrid[p] * xgrid[p] + wu2);
      if (qr.solve(target, nullptr, sol)) {
        double* dst = st.gamma_cos.data() + static_cast<std::size_t>(m) * kN;
        for (int k = 0; k < kN; ++k) dst[k] = sol[k] * inv_d0;
      }
      if (need_sine) {
        for (int p = 0; p < kM; ++p) target[p] = wu / (xgrid[p] * xgrid[p] + wu2);
        if (qr.solve(target, nullptr, sol)) {
          double* dst = st.sigma_sin.data() + static_cast<std::size_t>(m) * kN;
          for (int k = 0; k < kN; ++k) dst[k] = sol[k] * inv_d0;
        }
      }
    }
    return st;
  }

  // Fast FP32/SplitBf16 path: compact Kaltak-Kresse minimax basis (1e-7 target required for < 0.05 kcal/mol dRPA).
  const int ntau = std::max(16, minimax_recommended_n(d0, d1, 1.0e-7));
  const MinimaxGrid mg = minimax_grid(ntau, d0, d1);
  st.ntau = ntau;
  st.tau = mg.tau;
  st.ntau_lap = ntau;
  st.tau_lap = mg.tau;
  st.w_tau = mg.w_tau;
  st.gamma_cos.assign(static_cast<std::size_t>(nomega) * ntau, 0.0);
  if (need_sine) st.sigma_sin.assign(static_cast<std::size_t>(nomega) * ntau, 0.0);

  bool exact_minimax_omega = (nomega == mg.n);
  if (exact_minimax_omega) {
    for (int m = 0; m < nomega; ++m) {
      const double scale = std::max(1.0, std::fabs(mg.omega[m]));
      if (std::fabs(omegas[m] - mg.omega[m]) > 1.0e-11 * scale) {
        exact_minimax_omega = false;
        break;
      }
    }
  }
  if (exact_minimax_omega) {
    st.gamma_cos = mg.cos_transform;
    if (!need_sine) return st;
  }

  // Chebyshev-Gauss-Lobatto nodes on [1, R] with ridge-guarded Householder QR (|c| <= 250 for FP32 safety).
  constexpr int kM = 200;
  const double r_span = std::max(d1 / d0, 1.0001);
  const double log_r = std::log(r_span);
  std::vector<double> xgrid(kM);
  std::vector<double> tau_u(ntau);
  for (int k = 0; k < ntau; ++k) tau_u[k] = mg.tau[k] * d0;
  for (int p = 0; p < kM; ++p) {
    const double s = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(p) / (kM - 1)));
    xgrid[p] = std::exp(log_r * s);
  }
  std::vector<double> E(static_cast<std::size_t>(kM) * ntau);
  for (int p = 0; p < kM; ++p) {
    for (int k = 0; k < ntau; ++k) E[static_cast<std::size_t>(p) * ntau + k] = std::exp(-tau_u[k] * xgrid[p]);
  }

  constexpr int kNumRidges = 6;
  constexpr double kRidges[kNumRidges] = {1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2};
  std::array<HostQrFactor, kNumRidges> qrs;
  for (int r = 0; r < kNumRidges; ++r) qrs[r].factor(kM, ntau, E, nullptr, kRidges[r]);

  const double inv_d0 = 1.0 / d0;
  std::vector<double> target(kM);
  std::vector<double> sol(ntau);
  auto fit_target = [&](const std::vector<double>& f_u, double* dst_row) {
    double fmax = 0.0;
    for (int p = 0; p < kM; ++p) fmax = std::max(fmax, std::fabs(f_u[p]));
    if (fmax <= 1.0e-30) {
      for (int k = 0; k < ntau; ++k) dst_row[k] = 0.0;
      return;
    }
    bool ok = false;
    for (int r = 0; r < kNumRidges; ++r) {
      if (!qrs[r].solve(f_u, nullptr, sol)) continue;
      double max_c = 0.0;
      for (double v : sol) max_c = std::max(max_c, std::fabs(v));
      if (max_c <= 250.0) {
        ok = true;
        break;
      }
    }
    if (!ok) (void)qrs[kNumRidges - 1].solve(f_u, nullptr, sol);
    for (int k = 0; k < ntau; ++k) dst_row[k] = sol[k] * inv_d0;
  };

  for (int m = 0; m < nomega; ++m) {
    const double wu = omegas[m] * inv_d0;
    const double wu2 = wu * wu;
    if (!exact_minimax_omega) {
      for (int p = 0; p < kM; ++p) target[p] = (2.0 * xgrid[p]) / (xgrid[p] * xgrid[p] + wu2);
      fit_target(target, st.gamma_cos.data() + static_cast<std::size_t>(m) * ntau);
    }
    if (need_sine) {
      for (int p = 0; p < kM; ++p) target[p] = wu / (xgrid[p] * xgrid[p] + wu2);
      fit_target(target, st.sigma_sin.data() + static_cast<std::size_t>(m) * ntau);
    }
  }
  return st;
}

// ============================================================================
// DELIVERABLE 1: Direct DF Contour-Shifted O(N^4) Regularized OS-MP2 (RKS/UKS)
// ============================================================================

template <class T>
inline void scale_bia_real_node(Device& dev, const T* bia, const double* eo, const double* ev, int naux, int nocc,
                                int nvirt, double t_node, bool allow_zero_gap, T* out) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const bool ok = allow_zero_gap ? (d >= -1.0e-12) : (d > 1.0e-14);
    const double dc = d > 0.0 ? d : 0.0;
    const T fac = ok ? static_cast<T>(exp(-0.5 * t_node * dc)) : static_cast<T>(0);
    out[idx] = bia[idx] * fac;
  });
}

template <class T>
inline void scale_bia_cplx_cos(Device& dev, const T* bia, const double* eo, const double* ev, int naux, int nocc,
                               int nvirt, double re_z, double im_z, bool allow_zero_gap, T* out_a, T* out_cos) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const bool ok = allow_zero_gap ? (d >= -1.0e-12) : (d > 1.0e-14);
    const double dc = d > 0.0 ? d : 0.0;
    if (ok) {
      const double av = static_cast<double>(bia[idx]) * exp(-0.5 * re_z * dc);
      out_a[idx] = static_cast<T>(av);
      out_cos[idx] = static_cast<T>(av * cos(im_z * dc));
    } else {
      out_a[idx] = static_cast<T>(0);
      out_cos[idx] = static_cast<T>(0);
    }
  });
}

template <class T>
inline void scale_bia_cplx_sin(Device& dev, const T* in_a, const double* eo, const double* ev, int naux, int nocc,
                               int nvirt, double im_z, bool allow_zero_gap, T* out_sin) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const bool ok = allow_zero_gap ? (d >= -1.0e-12) : (d > 1.0e-14);
    const double dc = d > 0.0 ? d : 0.0;
    out_sin[idx] = ok ? static_cast<T>(static_cast<double>(in_a[idx]) * sin(im_z * dc)) : static_cast<T>(0);
  });
}

template <class T>
inline double df_os_mp2_rks_slice(Device& dev, const T* d_bia, const double* d_eo, const double* d_ev, int naux,
                                  int nocc, int nvirt, const Sigma2LaplaceRule& rule, bool allow_zero_gap, int n0,
                                  int n1) {
  if (n0 >= n1) return 0.0;
  const int n_real = static_cast<int>(rule.real_nodes.size());
  const bool need_cplx = (n1 > n_real);
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  ArenaScope sc(dev.arena());
  T* d_a = dev.arena().alloc<T>(static_cast<i64>(naux) * nov);
  T* d_b = need_cplx ? dev.arena().alloc<T>(static_cast<i64>(naux) * nov) : nullptr;
  T* d_x = dev.arena().alloc<T>(nnaux);
  T* d_xs = need_cplx ? dev.arena().alloc<T>(nnaux) : nullptr;

  double e_os = 0.0;
  for (int idx = n0; idx < n1; ++idx) {
    if (idx < n_real) {
      const auto& rn = rule.real_nodes[idx];
      scale_bia_real_node<T>(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, rn.t, allow_zero_gap, d_a);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(nov), static_cast<T>(1), d_a, naux, d_a, naux,
                    static_cast<T>(0), d_x, naux);
      e_os -= rn.w * frob_norm2_t<T>(dev, d_x, nnaux);
    } else {
      const auto& cp = rule.complex_pairs[idx - n_real];
      scale_bia_cplx_cos<T>(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, cp.re_z, cp.im_z, allow_zero_gap, d_a, d_b);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(nov), static_cast<T>(1), d_a, naux, d_b, naux,
                    static_cast<T>(0), d_x, naux);
      scale_bia_cplx_sin<T>(dev, d_a, d_eo, d_ev, naux, nocc, nvirt, cp.im_z, allow_zero_gap, d_b);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(nov), static_cast<T>(1), d_a, naux, d_b, naux,
                    static_cast<T>(0), d_xs, naux);
      // Pair factor of 2 is already folded into (cp.re_c, cp.im_c) in quadrature_tables.hpp:
      //   Re((re_c + i im_c) * Tr((X_c - i X_s)^2)) = re_c * (||X_c||_F^2 - ||X_s||_F^2) + 2 im_c * Tr(X_c X_s).
      const auto s = reduce_sum<3>(dev, nnaux, [=] __device__(i64 q, double* acc) {
        const double xc = static_cast<double>(d_x[q]);
        const double xs = static_cast<double>(d_xs[q]);
        acc[0] += xc * xc;
        acc[1] += xs * xs;
        acc[2] += xc * xs;
      });
      e_os -= (cp.re_c * (s[0] - s[1]) + 2.0 * cp.im_c * s[2]);
    }
  }
  return e_os;
}

template <class T>
inline double df_os_mp2_uks_slice(Device& dev, const T* d_ba, const T* d_bb, const double* d_eoa, const double* d_eva,
                                  const double* d_eob, const double* d_evb, int naux, int nocca, int nvirta, int noccb,
                                  int nvirtb, const Sigma2LaplaceRule& rule, bool allow_zero_gap, int n0, int n1) {
  if (n0 >= n1) return 0.0;
  const int n_real = static_cast<int>(rule.real_nodes.size());
  const bool need_cplx = (n1 > n_real);
  const i64 nova = static_cast<i64>(nocca) * nvirta;
  const i64 novb = static_cast<i64>(noccb) * nvirtb;
  const i64 max_nov = std::max(nova, novb);
  const i64 nnaux = static_cast<i64>(naux) * naux;
  ArenaScope sc(dev.arena());
  T* d_a = dev.arena().alloc<T>(static_cast<i64>(naux) * max_nov);
  T* d_b = need_cplx ? dev.arena().alloc<T>(static_cast<i64>(naux) * max_nov) : nullptr;
  T* d_xa = dev.arena().alloc<T>(nnaux);
  T* d_xb = dev.arena().alloc<T>(nnaux);
  T* d_xsa = need_cplx ? dev.arena().alloc<T>(nnaux) : nullptr;
  T* d_xsb = need_cplx ? dev.arena().alloc<T>(nnaux) : nullptr;

  double e_os = 0.0;
  for (int idx = n0; idx < n1; ++idx) {
    if (idx < n_real) {
      const auto& rn = rule.real_nodes[idx];
      scale_bia_real_node<T>(dev, d_ba, d_eoa, d_eva, naux, nocca, nvirta, rn.t, allow_zero_gap, d_a);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(nova), static_cast<T>(1), d_a, naux, d_a, naux,
                    static_cast<T>(0), d_xa, naux);
      scale_bia_real_node<T>(dev, d_bb, d_eob, d_evb, naux, noccb, nvirtb, rn.t, allow_zero_gap, d_a);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(novb), static_cast<T>(1), d_a, naux, d_a, naux,
                    static_cast<T>(0), d_xb, naux);
      e_os -= rn.w * dot_mat_t<T>(dev, d_xa, d_xb, nnaux);
    } else {
      const auto& cp = rule.complex_pairs[idx - n_real];
      scale_bia_cplx_cos<T>(dev, d_ba, d_eoa, d_eva, naux, nocca, nvirta, cp.re_z, cp.im_z, allow_zero_gap, d_a, d_b);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(nova), static_cast<T>(1), d_a, naux, d_b, naux,
                    static_cast<T>(0), d_xa, naux);
      scale_bia_cplx_sin<T>(dev, d_a, d_eoa, d_eva, naux, nocca, nvirta, cp.im_z, allow_zero_gap, d_b);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(nova), static_cast<T>(1), d_a, naux, d_b, naux,
                    static_cast<T>(0), d_xsa, naux);

      scale_bia_cplx_cos<T>(dev, d_bb, d_eob, d_evb, naux, noccb, nvirtb, cp.re_z, cp.im_z, allow_zero_gap, d_a, d_b);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(novb), static_cast<T>(1), d_a, naux, d_b, naux,
                    static_cast<T>(0), d_xb, naux);
      scale_bia_cplx_sin<T>(dev, d_a, d_eob, d_evb, naux, noccb, nvirtb, cp.im_z, allow_zero_gap, d_b);
      thc_gemm_t<T>(dev, 'N', 'T', naux, naux, static_cast<int>(novb), static_cast<T>(1), d_a, naux, d_b, naux,
                    static_cast<T>(0), d_xsb, naux);

      // Re((re_c + i im_c) * Tr((X_ca - i X_sa)(X_cb - i X_sb)))
      //   = re_c * Tr(X_ca X_cb - X_sa X_sb) + im_c * Tr(X_ca X_sb + X_sa X_cb).
      const auto s = reduce_sum<4>(dev, nnaux, [=] __device__(i64 q, double* acc) {
        const double xca = static_cast<double>(d_xa[q]);
        const double xsa = static_cast<double>(d_xsa[q]);
        const double xcb = static_cast<double>(d_xb[q]);
        const double xsb = static_cast<double>(d_xsb[q]);
        acc[0] += xca * xcb;
        acc[1] += xsa * xsb;
        acc[2] += xca * xsb;
        acc[3] += xsa * xcb;
      });
      e_os -= (cp.re_c * (s[0] - s[1]) + cp.im_c * (s[2] + s[3]));
    }
  }
  return e_os;
}

template <class T>
inline double df_os_mp2_rks_chunked(const GtoDf& df, Device& dev, const double* d_co, const double* d_cv,
                                    const double* d_eo, const double* d_ev, int nocc, int nvirt,
                                    const Sigma2LaplaceRule& rule, bool allow_zero_gap) {
  const int nao = df.nao();
  const int naux = df.naux();
  const int n_real = static_cast<int>(rule.real_nodes.size());
  const int n_tot = static_cast<int>(rule.num_contractions());
  const bool has_cplx = !rule.complex_pairs.empty();
  const i64 nnaux = static_cast<i64>(naux) * naux;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = std::is_same_v<T, float> ? (128ULL << 20) : (256ULL << 20);
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);
  const std::size_t x_slot = static_cast<std::size_t>(nnaux) * sizeof(double) * (has_cplx ? 2ULL : 1ULL);
  const std::size_t per_occ = static_cast<std::size_t>(naux) * nvirt * sizeof(T) * (has_cplx ? 3ULL : 2ULL);
  const int mb = std::min(n_tot, std::max(1, static_cast<int>((usable / 2) / std::max<std::size_t>(x_slot, 1))));
  const std::size_t rem = usable > static_cast<std::size_t>(mb) * x_slot ? (usable - static_cast<std::size_t>(mb) * x_slot) : per_occ;
  const int ib = std::min(nocc, std::max(1, static_cast<int>(rem / std::max<std::size_t>(per_occ, 1))));

  double* d_x_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
  double* d_xs_batch = has_cplx ? ar.alloc<double>(static_cast<i64>(mb) * nnaux) : nullptr;
  T* d_bia = ar.alloc<T>(static_cast<i64>(naux) * ib * nvirt);
  T* d_a = ar.alloc<T>(static_cast<i64>(naux) * ib * nvirt);
  T* d_b = has_cplx ? ar.alloc<T>(static_cast<i64>(naux) * ib * nvirt) : nullptr;
  T* d_prod = std::is_same_v<T, float> ? ar.alloc<T>(nnaux) : nullptr;

  double e_os = 0.0;
  for (int m0 = 0; m0 < n_tot; m0 += mb) {
    const int mc = std::min(mb, n_tot - m0);
    dev.zero(d_x_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
    if (d_xs_batch) dev.zero(d_xs_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
    for (int i0 = 0; i0 < nocc; i0 += ib) {
      const int ic = std::min(ib, nocc - i0);
      const int nov_c = ic * nvirt;
      if constexpr (std::is_same_v<T, float>)
        df.mo_ov_tensor_f32(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bia);
      else
        df.mo_ov_tensor(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bia);
      for (int k = 0; k < mc; ++k) {
        const int idx = m0 + k;
        double* xk = d_x_batch + static_cast<i64>(k) * nnaux;
        if (idx < n_real) {
          scale_bia_real_node<T>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, rule.real_nodes[idx].t, allow_zero_gap,
                                 d_a);
          if constexpr (std::is_same_v<T, float>) {
            thc_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_a, naux, d_a, naux, 0.0f, d_prod, naux);
            add_f32_to_f64(dev, nnaux, d_prod, xk);
          } else {
            thc_dgemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_a, naux, d_a, naux, 1.0, xk, naux);
          }
        } else {
          const auto& cp = rule.complex_pairs[idx - n_real];
          double* xsk = d_xs_batch + static_cast<i64>(k) * nnaux;
          scale_bia_cplx_cos<T>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, cp.re_z, cp.im_z, allow_zero_gap, d_a,
                                d_b);
          if constexpr (std::is_same_v<T, float>) {
            thc_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_a, naux, d_b, naux, 0.0f, d_prod, naux);
            add_f32_to_f64(dev, nnaux, d_prod, xk);
          } else {
            thc_dgemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_a, naux, d_b, naux, 1.0, xk, naux);
          }
          scale_bia_cplx_sin<T>(dev, d_a, d_eo + i0, d_ev, naux, ic, nvirt, cp.im_z, allow_zero_gap, d_b);
          if constexpr (std::is_same_v<T, float>) {
            thc_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_a, naux, d_b, naux, 0.0f, d_prod, naux);
            add_f32_to_f64(dev, nnaux, d_prod, xsk);
          } else {
            thc_dgemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_a, naux, d_b, naux, 1.0, xsk, naux);
          }
        }
      }
    }
    for (int k = 0; k < mc; ++k) {
      const int idx = m0 + k;
      const double* xk = d_x_batch + static_cast<i64>(k) * nnaux;
      if (idx < n_real) {
        e_os -= rule.real_nodes[idx].w * frob_norm2_t<double>(dev, xk, nnaux);
      } else {
        const auto& cp = rule.complex_pairs[idx - n_real];
        const double* xsk = d_xs_batch + static_cast<i64>(k) * nnaux;
        const auto s = reduce_sum<3>(dev, nnaux, [=] __device__(i64 q, double* acc) {
          const double xc = xk[q], xs = xsk[q];
          acc[0] += xc * xc;
          acc[1] += xs * xs;
          acc[2] += xc * xs;
        });
        e_os -= (cp.re_c * (s[0] - s[1]) + 2.0 * cp.im_c * s[2]);
      }
    }
  }
  return e_os;
}

template <class T>
inline void df_os_mp2_uks_chunked_accum_spin(const GtoDf& df, Device& dev, const double* d_co, const double* d_cv,
                                             const double* d_eo, const double* d_ev, int nocc, int nvirt, int ib,
                                             int m0, int mc, int n_real, const Sigma2LaplaceRule& rule,
                                             bool allow_zero_gap, T* d_bia, T* d_a, T* d_b, T* d_prod,
                                             double* d_xc_out, double* d_xs_out) {
  const int nao = df.nao();
  const int naux = df.naux();
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const int ib_s = std::min(nocc, ib);
  for (int i0 = 0; i0 < nocc; i0 += ib_s) {
    const int ic = std::min(ib_s, nocc - i0);
    const int nov_c = ic * nvirt;
    if constexpr (std::is_same_v<T, float>)
      df.mo_ov_tensor_f32(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bia);
    else
      df.mo_ov_tensor(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bia);
    for (int k = 0; k < mc; ++k) {
      const int idx = m0 + k;
      double* xk = d_xc_out + static_cast<i64>(k) * nnaux;
      if (idx < n_real) {
        scale_bia_real_node<T>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, rule.real_nodes[idx].t, allow_zero_gap,
                               d_a);
        if constexpr (std::is_same_v<T, float>) {
          thc_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_a, naux, d_a, naux, 0.0f, d_prod, naux);
          add_f32_to_f64(dev, nnaux, d_prod, xk);
        } else {
          thc_dgemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_a, naux, d_a, naux, 1.0, xk, naux);
        }
      } else {
        const auto& cp = rule.complex_pairs[idx - n_real];
        double* xsk = d_xs_out + static_cast<i64>(k) * nnaux;
        scale_bia_cplx_cos<T>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, cp.re_z, cp.im_z, allow_zero_gap, d_a,
                              d_b);
        if constexpr (std::is_same_v<T, float>) {
          thc_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_a, naux, d_b, naux, 0.0f, d_prod, naux);
          add_f32_to_f64(dev, nnaux, d_prod, xk);
        } else {
          thc_dgemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_a, naux, d_b, naux, 1.0, xk, naux);
        }
        scale_bia_cplx_sin<T>(dev, d_a, d_eo + i0, d_ev, naux, ic, nvirt, cp.im_z, allow_zero_gap, d_b);
        if constexpr (std::is_same_v<T, float>) {
          thc_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_a, naux, d_b, naux, 0.0f, d_prod, naux);
          add_f32_to_f64(dev, nnaux, d_prod, xsk);
        } else {
          thc_dgemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_a, naux, d_b, naux, 1.0, xsk, naux);
        }
      }
    }
  }
}

template <class T>
inline double df_os_mp2_uks_chunked(const GtoDf& df, Device& dev, const double* d_coa, const double* d_cva,
                                    const double* d_eoa, const double* d_eva, int nocca, int nvirta,
                                    const double* d_cob, const double* d_cvb, const double* d_eob, const double* d_evb,
                                    int noccb, int nvirtb, const Sigma2LaplaceRule& rule, bool allow_zero_gap) {
  const int naux = df.naux();
  const int n_real = static_cast<int>(rule.real_nodes.size());
  const int n_tot = static_cast<int>(rule.num_contractions());
  const bool has_cplx = !rule.complex_pairs.empty();
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const int max_nv = std::max(nvirta, nvirtb);
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = std::is_same_v<T, float> ? (128ULL << 20) : (256ULL << 20);
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);
  const std::size_t x_slot = static_cast<std::size_t>(nnaux) * sizeof(double) * (has_cplx ? 4ULL : 2ULL);
  const std::size_t per_occ = static_cast<std::size_t>(naux) * max_nv * sizeof(T) * (has_cplx ? 3ULL : 2ULL);
  const int mb = std::min(n_tot, std::max(1, static_cast<int>((usable / 2) / std::max<std::size_t>(x_slot, 1))));
  const std::size_t rem = usable > static_cast<std::size_t>(mb) * x_slot ? (usable - static_cast<std::size_t>(mb) * x_slot) : per_occ;
  const int ib = std::max(1, static_cast<int>(rem / std::max<std::size_t>(per_occ, 1)));

  double* d_xa = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
  double* d_xb = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
  double* d_xsa = has_cplx ? ar.alloc<double>(static_cast<i64>(mb) * nnaux) : nullptr;
  double* d_xsb = has_cplx ? ar.alloc<double>(static_cast<i64>(mb) * nnaux) : nullptr;
  T* d_bia = ar.alloc<T>(static_cast<i64>(naux) * ib * max_nv);
  T* d_a = ar.alloc<T>(static_cast<i64>(naux) * ib * max_nv);
  T* d_b = has_cplx ? ar.alloc<T>(static_cast<i64>(naux) * ib * max_nv) : nullptr;
  T* d_prod = std::is_same_v<T, float> ? ar.alloc<T>(nnaux) : nullptr;

  double e_os = 0.0;
  for (int m0 = 0; m0 < n_tot; m0 += mb) {
    const int mc = std::min(mb, n_tot - m0);
    dev.zero(d_xa, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
    dev.zero(d_xb, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
    if (d_xsa) {
      dev.zero(d_xsa, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
      dev.zero(d_xsb, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
    }
    df_os_mp2_uks_chunked_accum_spin<T>(df, dev, d_coa, d_cva, d_eoa, d_eva, nocca, nvirta, ib, m0, mc, n_real, rule,
                                        allow_zero_gap, d_bia, d_a, d_b, d_prod, d_xa, d_xsa);
    df_os_mp2_uks_chunked_accum_spin<T>(df, dev, d_cob, d_cvb, d_eob, d_evb, noccb, nvirtb, ib, m0, mc, n_real, rule,
                                        allow_zero_gap, d_bia, d_a, d_b, d_prod, d_xb, d_xsb);
    for (int k = 0; k < mc; ++k) {
      const int idx = m0 + k;
      const double* xak = d_xa + static_cast<i64>(k) * nnaux;
      const double* xbk = d_xb + static_cast<i64>(k) * nnaux;
      if (idx < n_real) {
        e_os -= rule.real_nodes[idx].w * dot_mat_t<double>(dev, xak, xbk, nnaux);
      } else {
        const auto& cp = rule.complex_pairs[idx - n_real];
        const double* xsak = d_xsa + static_cast<i64>(k) * nnaux;
        const double* xsbk = d_xsb + static_cast<i64>(k) * nnaux;
        const auto s = reduce_sum<4>(dev, nnaux, [=] __device__(i64 q, double* acc) {
          const double xca = xak[q], xsa = xsak[q], xcb = xbk[q], xsb = xsbk[q];
          acc[0] += xca * xcb;
          acc[1] += xsa * xsb;
          acc[2] += xca * xsb;
          acc[3] += xsa * xcb;
        });
        e_os -= (cp.re_c * (s[0] - s[1]) + cp.im_c * (s[2] + s[3]));
      }
    }
  }
  return e_os;
}

template <class T>
struct DfWorkers {
  int size = 1;
  Device& root;
  std::vector<int> ids;
  std::unique_ptr<RankThreads> team;
  std::vector<std::unique_ptr<Device>> devs;
  std::vector<const T*> ba, bb;
  std::vector<const double*> eoa, eva, eob, evb;
  bool released = false;

  DfWorkers(Device& rt, const T* r_ba, const T* r_bb, const double* r_eoa, const double* r_eva, const double* r_eob,
            const double* r_evb, const double* h_eoa, const double* h_eva, const double* h_eob, const double* h_evb,
            int naux, int na, int nva, int nb, int nvb, const RpaDistribution* dist, std::size_t worker_ws)
      : size(dist ? dist->size : 1),
        root(rt),
        devs(size),
        ba(size, nullptr),
        bb(size, nullptr),
        eoa(size, nullptr),
        eva(size, nullptr),
        eob(size, nullptr),
        evb(size, nullptr) {
    ba[0] = r_ba;
    bb[0] = r_bb;
    eoa[0] = r_eoa;
    eva[0] = r_eva;
    eob[0] = r_eob;
    evb[0] = r_evb;
    if (size <= 1) return;
    ids.assign(dist->gpus, dist->gpus + size);
    team = std::make_unique<RankThreads>(ids, std::vector<Comm*>(size));
    const i64 nba = r_ba ? static_cast<i64>(naux) * na * nva : 0;
    const i64 nbb = r_bb ? static_cast<i64>(naux) * nb * nvb : 0;
    const std::size_t b_bytes = sizeof(T) * static_cast<std::size_t>(nba + nbb);
    const std::size_t total_ws = worker_ws + sizeof(double) * static_cast<std::size_t>(na + nva + nb + nvb);
    const auto bytes = [&](int gpu) {
      return (gpu == root.id() && total_ws > b_bytes) ? (total_ws - b_bytes) : total_ws;
    };
    team->run([&](int r) {
      if (!r || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
      std::size_t free_b = 0, tot_b = 0;
      LDFT_CUDA(gpuMemGetInfo(&free_b, &tot_b));
      const std::size_t reserve = std::max<std::size_t>(1ULL << 30, tot_b / 10);
      const auto copies = std::count(ids.begin() + 1, ids.end(), ids[r]);
      LDFT_REQUIRE(free_b > reserve && (free_b - reserve) / copies >= bytes(ids[r]),
                   "df_sigma2_os_mp2: insufficient memory for workers on GPU " << ids[r]);
    });
    team->run([&](int r) {
      if (!r) return;
      devs[r].reset(Device::acquire(bytes(ids[r])));
      propagate_precision(root, *devs[r]);
      if (devs[r]->id() != root.id()) {
        auto& ar = devs[r]->arena();
        if (r_ba && nba > 0) {
          T* ca = ar.alloc<T>(nba);
          double* oa = ar.alloc<double>(na);
          double* va = ar.alloc<double>(nva);
          devs[r]->upload(oa, h_eoa, static_cast<std::size_t>(na) * sizeof(double));
          devs[r]->upload(va, h_eva, static_cast<std::size_t>(nva) * sizeof(double));
          LDFT_CUDA(gpuMemcpyPeerAsync(ca, devs[r]->id(), r_ba, root.id(), sizeof(T) * nba, devs[r]->stream()));
          ba[r] = ca;
          eoa[r] = oa;
          eva[r] = va;
        }
        if (r_bb && nbb > 0) {
          T* cb = ar.alloc<T>(nbb);
          double* ob = ar.alloc<double>(nb);
          double* vb = ar.alloc<double>(nvb);
          devs[r]->upload(ob, h_eob, static_cast<std::size_t>(nb) * sizeof(double));
          devs[r]->upload(vb, h_evb, static_cast<std::size_t>(nvb) * sizeof(double));
          LDFT_CUDA(gpuMemcpyPeerAsync(cb, devs[r]->id(), r_bb, root.id(), sizeof(T) * nbb, devs[r]->stream()));
          bb[r] = cb;
          eob[r] = ob;
          evb[r] = vb;
        }
        devs[r]->sync();
      } else {
        ba[r] = r_ba;
        bb[r] = r_bb;
        eoa[r] = r_eoa;
        eva[r] = r_eva;
        eob[r] = r_eob;
        evb[r] = r_evb;
      }
    });
  }

  Device& dev(int r) { return r == 0 ? root : *devs[r]; }

  void release_pool() {
    if (released || size <= 1) return;
    released = true;
    team->run([&](int r) {
      if (r && devs[r]) Device::release(devs[r].release());
    });
  }

  ~DfWorkers() {
    if (!released && size > 1 && team) {
      try {
        team->run([&](int r) {
          if (r) devs[r].reset();
        });
      } catch (...) {
      }
    }
  }
};

template <class T>
inline double df_sigma2_os_mp2_typed(const GtoDf& df, Device& dev, const double* d_co, const double* d_cv,
                                     const double* d_eo, const double* d_ev, const double* h_eo_s,
                                     const double* h_ev_s, int nocc, int nvirt, const Sigma2LaplaceRule& rule,
                                     bool allow_zero_gap, const RpaDistribution* dist) {
  constexpr bool single = std::is_same_v<T, float>;
  const int naux = df.naux();
  const int n_tot = static_cast<int>(rule.num_contractions());
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  auto& ar = dev.arena();
  const bool has_cplx = !rule.complex_pairs.empty();
  const std::size_t reserve = single ? (128ULL << 20) : (256ULL << 20);
  const std::size_t work_bytes = static_cast<std::size_t>(naux * nov) * sizeof(T) * (has_cplx ? 3ULL : 2ULL) +
                                 static_cast<std::size_t>(nnaux) * sizeof(T) * (has_cplx ? 2ULL : 1ULL) + reserve;
  const std::size_t avail = ar.capacity() - ar.used();
  if (work_bytes > avail) {
    LDFT_REQUIRE(!dist || dist->size == 1, "df_sigma2_os_mp2: insufficient root arena for multi-GPU in-core");
    const double t0 = now_sec();
    const double val = df_os_mp2_rks_chunked<T>(df, dev, d_co, d_cv, d_eo, d_ev, nocc, nvirt, rule, allow_zero_gap);
    if (dist) {
      dist->compute[0] = now_sec() - t0;
      dist->layout[0] = dev.id();
      dist->layout[1] = 0;
      dist->layout[2] = n_tot;
      dist->layout[3] = sizeof(T);
    }
    return val;
  }

  T* d_bia = ar.alloc<T>(static_cast<i64>(naux) * nov);
  if constexpr (single)
    df.mo_ov_tensor_f32(d_co, nocc, d_cv, nvirt, d_bia);
  else
    df.mo_ov_tensor(d_co, nocc, d_cv, nvirt, d_bia);

  if (!dist || dist->size == 1) {
    const double t0 = now_sec();
    const double val =
        df_os_mp2_rks_slice<T>(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, rule, allow_zero_gap, 0, n_tot);
    if (dist) {
      dist->compute[0] = now_sec() - t0;
      dist->layout[0] = dev.id();
      dist->layout[1] = 0;
      dist->layout[2] = n_tot;
      dist->layout[3] = sizeof(T);
    }
    return val;
  }

  DfWorkers<T> pool(dev, d_bia, nullptr, d_eo, d_ev, nullptr, nullptr, h_eo_s, h_ev_s, nullptr, nullptr, naux, nocc,
                    nvirt, 0, 0, dist, work_bytes);
  std::vector<double> partial(pool.size, 0.0);
  pool.team->run([&](int r) {
    const int n0 = static_cast<int>(static_cast<i64>(n_tot) * r / pool.size);
    const int n1 = static_cast<int>(static_cast<i64>(n_tot) * (r + 1) / pool.size);
    const double t0 = now_sec();
    partial[r] = df_os_mp2_rks_slice<T>(pool.dev(r), pool.ba[r], pool.eoa[r], pool.eva[r], naux, nocc, nvirt, rule,
                                        allow_zero_gap, n0, n1);
    dist->compute[r] = now_sec() - t0;
    int* row = dist->layout + 4 * r;
    row[0] = pool.dev(r).id();
    row[1] = n0;
    row[2] = n1 - n0;
    row[3] = sizeof(T);
  });
  pool.release_pool();
  double total = 0.0;
  for (double v : partial) total += v;
  return total;
}

template <class T>
inline double df_sigma2_os_mp2_uks_typed(const GtoDf& df, Device& dev, const double* d_coa, const double* d_cva,
                                         const double* d_eoa, const double* d_eva, const double* h_eoa_s,
                                         const double* h_eva_s, int nocca, int nvirta, const double* d_cob,
                                         const double* d_cvb, const double* d_eob, const double* d_evb,
                                         const double* h_eob_s, const double* h_evb_s, int noccb, int nvirtb,
                                         const Sigma2LaplaceRule& rule, bool allow_zero_gap,
                                         const RpaDistribution* dist) {
  constexpr bool single = std::is_same_v<T, float>;
  const int naux = df.naux();
  const int n_tot = static_cast<int>(rule.num_contractions());
  const i64 nova = static_cast<i64>(nocca) * nvirta;
  const i64 novb = static_cast<i64>(noccb) * nvirtb;
  const i64 max_nov = std::max(nova, novb);
  const i64 nnaux = static_cast<i64>(naux) * naux;
  auto& ar = dev.arena();
  const bool has_cplx = !rule.complex_pairs.empty();
  const std::size_t reserve = single ? (128ULL << 20) : (256ULL << 20);
  const std::size_t work_bytes =
      static_cast<std::size_t>(naux * (nova + novb)) * sizeof(T) +
      static_cast<std::size_t>(naux * max_nov) * sizeof(T) * (has_cplx ? 2ULL : 1ULL) +
      static_cast<std::size_t>(nnaux) * sizeof(T) * (has_cplx ? 4ULL : 2ULL) + reserve;
  const std::size_t avail = ar.capacity() - ar.used();
  if (work_bytes > avail) {
    LDFT_REQUIRE(!dist || dist->size == 1, "df_sigma2_os_mp2_uks: insufficient root arena for multi-GPU in-core");
    const double t0 = now_sec();
    const double val = df_os_mp2_uks_chunked<T>(df, dev, d_coa, d_cva, d_eoa, d_eva, nocca, nvirta, d_cob, d_cvb,
                                                d_eob, d_evb, noccb, nvirtb, rule, allow_zero_gap);
    if (dist) {
      dist->compute[0] = now_sec() - t0;
      dist->layout[0] = dev.id();
      dist->layout[1] = 0;
      dist->layout[2] = n_tot;
      dist->layout[3] = sizeof(T);
    }
    return val;
  }

  T* d_ba = ar.alloc<T>(static_cast<i64>(naux) * nova);
  T* d_bb = ar.alloc<T>(static_cast<i64>(naux) * novb);
  if constexpr (single) {
    df.mo_ov_tensor_f32(d_coa, nocca, d_cva, nvirta, d_ba);
    df.mo_ov_tensor_f32(d_cob, noccb, d_cvb, nvirtb, d_bb);
  } else {
    df.mo_ov_tensor(d_coa, nocca, d_cva, nvirta, d_ba);
    df.mo_ov_tensor(d_cob, noccb, d_cvb, nvirtb, d_bb);
  }

  if (!dist || dist->size == 1) {
    const double t0 = now_sec();
    const double val = df_os_mp2_uks_slice<T>(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, naux, nocca, nvirta, noccb,
                                              nvirtb, rule, allow_zero_gap, 0, n_tot);
    if (dist) {
      dist->compute[0] = now_sec() - t0;
      dist->layout[0] = dev.id();
      dist->layout[1] = 0;
      dist->layout[2] = n_tot;
      dist->layout[3] = sizeof(T);
    }
    return val;
  }

  DfWorkers<T> pool(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, h_eoa_s, h_eva_s, h_eob_s, h_evb_s, naux, nocca,
                    nvirta, noccb, nvirtb, dist, work_bytes);
  std::vector<double> partial(pool.size, 0.0);
  pool.team->run([&](int r) {
    const int n0 = static_cast<int>(static_cast<i64>(n_tot) * r / pool.size);
    const int n1 = static_cast<int>(static_cast<i64>(n_tot) * (r + 1) / pool.size);
    const double t0 = now_sec();
    partial[r] = df_os_mp2_uks_slice<T>(pool.dev(r), pool.ba[r], pool.bb[r], pool.eoa[r], pool.eva[r], pool.eob[r],
                                        pool.evb[r], naux, nocca, nvirta, noccb, nvirtb, rule, allow_zero_gap, n0, n1);
    dist->compute[r] = now_sec() - t0;
    int* row = dist->layout + 4 * r;
    row[0] = pool.dev(r).id();
    row[1] = n0;
    row[2] = n1 - n0;
    row[3] = sizeof(T);
  });
  pool.release_pool();
  double total = 0.0;
  for (double v : partial) total += v;
  return total;
}

inline double df_sigma2_os_mp2_with_rule(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt,
                                         const double* eps_o, const double* eps_v, const GapInfo& gap,
                                         const Sigma2LaplaceRule& rule, bool allow_zero_gap, bool use_f32,
                                         const RpaDistribution* dist) {
  if (nocc <= 0 || nvirt <= 0) return 0.0;
  Device& dev = const_cast<GtoDf&>(df).device();
  const int n_tot = static_cast<int>(rule.num_contractions());
  if (dist) {
    LDFT_REQUIRE(dist->size > 0 && dist->size <= std::max(1, n_tot) && dist->gpus && dist->layout && dist->compute,
                 "df_sigma2_os_mp2: invalid RpaDistribution");
    LDFT_REQUIRE(dist->gpus[0] == dev.id(), "df_sigma2_os_mp2: dist root must own df");
  }

  std::vector<double> eo_s(nocc), ev_s(nvirt);
  for (int i = 0; i < nocc; ++i) eo_s[i] = eps_o[i] - gap.mu_f;
  for (int a = 0; a < nvirt; ++a) ev_s[a] = eps_v[a] - gap.mu_f;

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  DrainOnError drain{dev};
  const int nao = df.nao();
  double* d_co = ar.alloc<double>(static_cast<i64>(nao) * nocc);
  double* d_cv = ar.alloc<double>(static_cast<i64>(nao) * nvirt);
  double* d_eo = ar.alloc<double>(nocc);
  double* d_ev = ar.alloc<double>(nvirt);
  dev.upload(d_co, co, static_cast<std::size_t>(nao) * nocc * sizeof(double));
  dev.upload(d_cv, cv, static_cast<std::size_t>(nao) * nvirt * sizeof(double));
  dev.upload(d_eo, eo_s.data(), static_cast<std::size_t>(nocc) * sizeof(double));
  dev.upload(d_ev, ev_s.data(), static_cast<std::size_t>(nvirt) * sizeof(double));

  return use_f32
             ? df_sigma2_os_mp2_typed<float>(df, dev, d_co, d_cv, d_eo, d_ev, eo_s.data(), ev_s.data(), nocc, nvirt,
                                             rule, allow_zero_gap, dist)
             : df_sigma2_os_mp2_typed<double>(df, dev, d_co, d_cv, d_eo, d_ev, eo_s.data(), ev_s.data(), nocc, nvirt,
                                              rule, allow_zero_gap, dist);
}

inline double df_sigma2_os_mp2_uks_with_rule(const GtoDf& df, const double* co_a, int nocca, const double* cv_a,
                                             int nvirta, const double* eps_oa, const double* eps_va, const GapInfo& ga,
                                             const double* co_b, int noccb, const double* cv_b, int nvirtb,
                                             const double* eps_ob, const double* eps_vb, const GapInfo& gb,
                                             const Sigma2LaplaceRule& rule, bool allow_zero_gap, bool use_f32,
                                             const RpaDistribution* dist) {
  if (nocca <= 0 || nvirta <= 0 || noccb <= 0 || nvirtb <= 0) return 0.0;
  Device& dev = const_cast<GtoDf&>(df).device();
  const int n_tot = static_cast<int>(rule.num_contractions());
  if (dist) {
    LDFT_REQUIRE(dist->size > 0 && dist->size <= std::max(1, n_tot) && dist->gpus && dist->layout && dist->compute,
                 "df_sigma2_os_mp2_uks: invalid RpaDistribution");
    LDFT_REQUIRE(dist->gpus[0] == dev.id(), "df_sigma2_os_mp2_uks: dist root must own df");
  }

  std::vector<double> eoa_s(nocca), eva_s(nvirta), eob_s(noccb), evb_s(nvirtb);
  for (int i = 0; i < nocca; ++i) eoa_s[i] = eps_oa[i] - ga.mu_f;
  for (int a = 0; a < nvirta; ++a) eva_s[a] = eps_va[a] - ga.mu_f;
  for (int i = 0; i < noccb; ++i) eob_s[i] = eps_ob[i] - gb.mu_f;
  for (int a = 0; a < nvirtb; ++a) evb_s[a] = eps_vb[a] - gb.mu_f;

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  DrainOnError drain{dev};
  const int nao = df.nao();

  double* d_coa = ar.alloc<double>(static_cast<i64>(nao) * nocca);
  double* d_cva = ar.alloc<double>(static_cast<i64>(nao) * nvirta);
  double* d_eoa = ar.alloc<double>(nocca);
  double* d_eva = ar.alloc<double>(nvirta);
  double* d_cob = ar.alloc<double>(static_cast<i64>(nao) * noccb);
  double* d_cvb = ar.alloc<double>(static_cast<i64>(nao) * nvirtb);
  double* d_eob = ar.alloc<double>(noccb);
  double* d_evb = ar.alloc<double>(nvirtb);
  dev.upload(d_coa, co_a, static_cast<std::size_t>(nao) * nocca * sizeof(double));
  dev.upload(d_cva, cv_a, static_cast<std::size_t>(nao) * nvirta * sizeof(double));
  dev.upload(d_eoa, eoa_s.data(), static_cast<std::size_t>(nocca) * sizeof(double));
  dev.upload(d_eva, eva_s.data(), static_cast<std::size_t>(nvirta) * sizeof(double));
  dev.upload(d_cob, co_b, static_cast<std::size_t>(nao) * noccb * sizeof(double));
  dev.upload(d_cvb, cv_b, static_cast<std::size_t>(nao) * nvirtb * sizeof(double));
  dev.upload(d_eob, eob_s.data(), static_cast<std::size_t>(noccb) * sizeof(double));
  dev.upload(d_evb, evb_s.data(), static_cast<std::size_t>(nvirtb) * sizeof(double));

  return use_f32
             ? df_sigma2_os_mp2_uks_typed<float>(df, dev, d_coa, d_cva, d_eoa, d_eva, eoa_s.data(), eva_s.data(), nocca,
                                                 nvirta, d_cob, d_cvb, d_eob, d_evb, eob_s.data(), evb_s.data(), noccb,
                                                 nvirtb, rule, allow_zero_gap, dist)
             : df_sigma2_os_mp2_uks_typed<double>(df, dev, d_coa, d_cva, d_eoa, d_eva, eoa_s.data(), eva_s.data(),
                                                  nocca, nvirta, d_cob, d_cvb, d_eob, d_evb, eob_s.data(), evb_s.data(),
                                                  noccb, nvirtb, rule, allow_zero_gap, dist);
}

}  // namespace thc_detail

// ============================================================================
// Public Deliverable 1: df_sigma2_os_mp2 & df_sigma2_os_mp2_uks
// ============================================================================

double df_sigma2_os_mp2(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                        const double* eps_v, RpaReg reg, bool use_f32, const RpaDistribution* dist) {
  using namespace thc_detail;
  if (nocc <= 0 || nvirt <= 0) return 0.0;
  const GapInfo gap = analyze_gaps(eps_o, nocc, eps_v, nvirt);
  const Sigma2LaplaceRule rule = build_mp2_laplace_rule(reg, gap.dmin, gap.dmax, /*high_prec=*/!use_f32);
  const bool allow_zero_gap = (reg.kind != 0 && reg.param > 0.0);
  return df_sigma2_os_mp2_with_rule(df, co, nocc, cv, nvirt, eps_o, eps_v, gap, rule, allow_zero_gap, use_f32, dist);
}

double df_sigma2_os_mp2_uks(const GtoDf& df, const double* co_a, int nocca, const double* cv_a, int nvirta,
                            const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                            const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb, RpaReg reg,
                            bool use_f32, const RpaDistribution* dist) {
  using namespace thc_detail;
  if (nocca <= 0 || nvirta <= 0 || noccb <= 0 || nvirtb <= 0) return 0.0;
  const GapInfo ga = analyze_gaps(eps_oa, nocca, eps_va, nvirta);
  const GapInfo gb = analyze_gaps(eps_ob, noccb, eps_vb, nvirtb);
  const Sigma2LaplaceRule rule =
      build_mp2_laplace_rule(reg, std::min(ga.dmin, gb.dmin), std::max(ga.dmax, gb.dmax), /*high_prec=*/!use_f32);
  const bool allow_zero_gap = (reg.kind != 0 && reg.param > 0.0);
  return df_sigma2_os_mp2_uks_with_rule(df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, ga, co_b, noccb, cv_b, nvirtb,
                                        eps_ob, eps_vb, gb, rule, allow_zero_gap, use_f32, dist);
}


namespace thc_detail {

// ============================================================================
// Shared AO-LS-THC Green's functions & multi-GPU O(N^2) worker pool
// ============================================================================

// Build real symmetric imaginary-time Green's function G[g, h] = sum_c X[c, g] exp(beta * (eps[c] - mu_f)) X[c, h].
// Requires beta * (eps[c] - mu_f) <= 0 (guaranteed by Fermi shift: beta = +tau for occ, beta = -tau for virt).
// d_x_mo: ncol x nmu col-major; d_tmp: ncol x nmu scratch; d_g: nmu x nmu col-major output.
template <class T>
inline void build_thc_green_real(Device& dev, const T* d_x_mo, const double* d_eps, int ncol, int nmu, double mu_f,
                                 double beta, T* d_tmp, T* d_g) {
  if (ncol <= 0) {
    dev.zero(d_g, static_cast<std::size_t>(nmu) * nmu * sizeof(T));
    return;
  }
  const i64 tot = static_cast<i64>(ncol) * nmu;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int c = static_cast<int>(idx % ncol);
    const double arg = 0.5 * beta * (d_eps[c] - mu_f);
    const double e = arg < 50.0 ? exp(arg) : exp(50.0);
    d_tmp[idx] = static_cast<T>(static_cast<double>(d_x_mo[idx]) * e);
  });
  thc_gemm_t<T>(dev, 'T', 'N', nmu, nmu, ncol, static_cast<T>(1), d_tmp, ncol, d_tmp, ncol, static_cast<T>(0), d_g,
                nmu);
}

// Build complex symmetric Green's function G(z) = G_re + i G_im for contour node z = re_z + i im_z:
//   G[g, h] = sum_c X[c, g] * exp(sign * (re_z + i im_z) * (eps[c] - mu_f)) * X[c, h]
// where sign = +1.0 for occupied orbitals and sign = -1.0 for virtual orbitals.
template <class T>
inline void build_thc_green_cplx(Device& dev, const T* d_x_mo, const double* d_eps, int ncol, int nmu, double mu_f,
                                 double sign, double re_z, double im_z, T* d_tmp_a, T* d_tmp_b, T* d_g_re,
                                 T* d_g_im) {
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
    const double e = arg < 50.0 ? exp(arg) : exp(50.0);
    const double phi = sign * im_z * de;
    const double av = static_cast<double>(d_x_mo[idx]) * e;
    d_tmp_a[idx] = static_cast<T>(av);
    d_tmp_b[idx] = static_cast<T>(av * cos(phi));
  });
  thc_gemm_t<T>(dev, 'T', 'N', nmu, nmu, ncol, static_cast<T>(1), d_tmp_a, ncol, d_tmp_b, ncol, static_cast<T>(0),
                d_g_re, nmu);
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int c = static_cast<int>(idx % ncol);
    const double phi = sign * im_z * (d_eps[c] - mu_f);
    d_tmp_b[idx] = static_cast<T>(static_cast<double>(d_tmp_a[idx]) * sin(phi));
  });
  thc_gemm_t<T>(dev, 'T', 'N', nmu, nmu, ncol, static_cast<T>(1), d_tmp_a, ncol, d_tmp_b, ncol, static_cast<T>(0),
                d_g_im, nmu);
}

// Build exact discrete-frequency (-chi^0)(i omega_m) directly in O(N_o N_v N_mu^2) (used for N_o <= 4
// to guarantee < 1e-12 Ha Theorem 2 1-electron self-correlation cancellation at every N_omega).
inline void accum_thc_chi0_direct(Device& dev, const double* d_xo, const double* d_xv, const double* d_eo,
                                  const double* d_ev, int nocc, int nvirt, int nmu, double omega, double spin_factor,
                                  double* d_work_vn, double* d_chi0) {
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
    thc_dgemm(dev, 'T', 'N', nmu, nmu, nvirt, spin_factor, d_work_vn, nvirt, d_work_vn, nvirt, 1.0, d_chi0, nmu);
  }
}

template <class T>
struct ThcLowRankFactor {
  int freq_idx = 0;
  int rank = 0;
  const T* dev_ptr = nullptr;  // nmu x rank col-major (Ltilde_m = Theta_lr^T @ L_m)
  std::vector<T> data;         // host fallback (nmu * rank col-major)
};

template <class T>
struct ThcFactorPool {
  T* base = nullptr;
  int nmu = 0;
  i64 cap_cols = 0;
  i64 used_cols = 0;

  T* take(int r_m) {
    if (!base || r_m <= 0 || used_cols + r_m > cap_cols) return nullptr;
    T* ptr = base + used_cols * nmu;
    used_cols += r_m;
    return ptr;
  }
};

// Host OpenMP batched eigensolver for Stage 1 xring Pi(i omega_m) matrices (mirrors gto_rpa.cu).
struct ThcPendingXringPi {
  int freq_idx = 0;
  double weight = 0.0;
  double pi_frob = 0.0;
};

template <class T>
inline void thc_flush_xring_host_batch(Device& dev, int naux, int nmu, const T* d_theta, double spin_bound,
                                       int xring_kind, std::vector<ThcPendingXringPi>& pending,
                                       std::vector<double>& h_pi_all, std::vector<ThcLowRankFactor<T>>& factors,
                                       double& ec_drpa, double& t_chol, ThcFactorPool<T>* dev_pool = nullptr) {
  const int n_act = static_cast<int>(pending.size());
  if (n_act == 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const double skip_thr = single ? 1.0e-8 : 1.0e-14;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const double tc0 = now_sec();
  std::vector<double> h_q_all(static_cast<std::size_t>(n_act) * naux);
  const int info = host_lapack::syevd_batch(naux, n_act, h_pi_all.data(), nnaux, h_q_all.data(), naux);
  if (info != 0) {
    ArenaScope sc(dev.arena());
    double* d_pi = dev.arena().alloc<double>(nnaux);
    double* d_q = dev.arena().alloc<double>(naux);
    for (int s = 0; s < n_act; ++s) {
      dev.upload(d_pi, h_pi_all.data() + static_cast<i64>(s) * nnaux, static_cast<std::size_t>(nnaux) * sizeof(double));
      dense_solver::syevd_real(dev, d_pi, naux, d_q);
      dev.download(h_pi_all.data() + static_cast<i64>(s) * nnaux, d_pi,
                   static_cast<std::size_t>(nnaux) * sizeof(double));
      dev.download(h_q_all.data() + static_cast<i64>(s) * naux, d_q, static_cast<std::size_t>(naux) * sizeof(double));
    }
  }
  std::vector<T> h_lm_buf;
  for (int s = 0; s < n_act; ++s) {
    const auto& p = pending[s];
    auto& out = factors[p.freq_idx];
    out.freq_idx = p.freq_idx;
    out.rank = 0;
    out.dev_ptr = nullptr;
    out.data.clear();
    const double w_pref = spin_bound * (std::fabs(p.weight) / kTwoPi);
    const double* h_q = h_q_all.data() + static_cast<i64>(s) * naux;
    const double* h_u = h_pi_all.data() + static_cast<i64>(s) * nnaux;
    double tr_drpa = 0.0;
    int p_start = naux;
    double cum_err = 0.0;
    for (int j = 0; j < naux; ++j) {
      const double qp = h_q[j] > 0.0 ? h_q[j] : 0.0;
      tr_drpa += (qp < 1.0e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
                               : (std::log1p(qp) - qp);
      if (p_start == naux) {
        const double dmq = delta_m_eval(qp, xring_kind);
        cum_err += w_pref * p.pi_frob * qp * dmq;
        if (cum_err > skip_thr) p_start = j;
      }
    }
    ec_drpa += (p.weight / kTwoPi) * tr_drpa;
    const int r_m = naux - p_start;
    if (r_m > 0) {
      const i64 l_tot = static_cast<i64>(naux) * r_m;
      h_lm_buf.resize(static_cast<std::size_t>(l_tot));
      for (int c = 0; c < r_m; ++c) {
        const double qp = h_q[p_start + c] > 0.0 ? h_q[p_start + c] : 0.0;
        const double sdm = std::sqrt(delta_m_eval(qp, xring_kind));
        const double* ucol = h_u + static_cast<i64>(p_start + c) * naux;
        T* lcol = h_lm_buf.data() + static_cast<i64>(c) * naux;
        for (int row = 0; row < naux; ++row) lcol[row] = static_cast<T>(ucol[row] * sdm);
      }
      ArenaScope lsc(dev.arena());
      T* d_lm = dev.arena().alloc<T>(l_tot);
      dev.upload(d_lm, h_lm_buf.data(), static_cast<std::size_t>(l_tot) * sizeof(T));
      const i64 lt_tot = static_cast<i64>(nmu) * r_m;
      T* d_dst = dev_pool ? dev_pool->take(r_m) : nullptr;
      if (d_dst) {
        thc_gemm_t<T>(dev, 'T', 'N', nmu, r_m, naux, static_cast<T>(1), d_theta, naux, d_lm, naux, static_cast<T>(0),
                      d_dst, nmu);
        out.rank = r_m;
        out.dev_ptr = d_dst;
      } else {
        T* d_lt = dev.arena().alloc<T>(lt_tot);
        thc_gemm_t<T>(dev, 'T', 'N', nmu, r_m, naux, static_cast<T>(1), d_theta, naux, d_lm, naux, static_cast<T>(0),
                      d_lt, nmu);
        out.rank = r_m;
        out.data.resize(static_cast<std::size_t>(lt_tot));
        dev.download(out.data.data(), d_lt, static_cast<std::size_t>(lt_tot) * sizeof(T));
      }
    }
  }
  pending.clear();
  t_chol += now_sec() - tc0;
}

// Extract LR-dRPA energy and low-rank THC-projected screening factor Ltilde_m = Theta_lr^T @ L_m (nmu x r_m)
// from symmetric PSD Pi(i omega_m) (naux x naux FP64, overwritten).
template <class T>
inline void thc_extract_xring_factor(Device& dev, double* d_pi, double* d_q, const T* d_theta, int naux, int nmu,
                                     int m, double weight, double spin_bound, int xring_kind, bool exact_small_occ,
                                     double& ec_drpa, double& t_chol, ThcLowRankFactor<T>& out,
                                     ThcFactorPool<T>* dev_pool = nullptr) {
  constexpr bool single = std::is_same_v<T, float>;
  const double tc0 = now_sec();
  symmetrize_inplace(dev, naux, d_pi);
  const double pi_frob2 = frob_norm2_t<double>(dev, d_pi, static_cast<i64>(naux) * naux);
  const double pi_frob = std::sqrt(pi_frob2);
  const double skip_thr = exact_small_occ ? 1.0e-16 : (single ? 1.0e-8 : 1.0e-14);
  const double w_pref = spin_bound * (std::fabs(weight) / kTwoPi);
  const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);

  out.freq_idx = m;
  out.rank = 0;
  out.dev_ptr = nullptr;
  out.data.clear();

  // Rigorous Cauchy-Schwarz bound: |Piece-2(w_m)| <= dm_slope * w_pref * ||Pi||_F^3.
  if (!exact_small_occ && dm_slope * w_pref * pi_frob2 * pi_frob < skip_thr) {
    const double trace = trace_and_add_identity(dev, d_pi, naux);
    const int info = dense_solver::potrf_real(dev, d_pi, naux);
    if (info == 0) {
      ec_drpa += (weight / kTwoPi) * (logdet_from_cholesky(dev, d_pi, naux) - trace);
      t_chol += now_sec() - tc0;
      return;
    }
    // Restore diagonal if Cholesky failed due to tiny minimax negative eig and fall through to syevd_real.
    const i64 ld = naux;
    parallel_for(dev, naux, [=] __device__(i64 p) { d_pi[p + ld * p] -= 1.0; });
  }

  dense_solver::syevd_real(dev, d_pi, naux, d_q);
  std::vector<double> h_q(naux);
  dev.download(h_q.data(), d_q, static_cast<std::size_t>(naux) * sizeof(double));
  double tr_drpa = 0.0;
  int p_start = naux;
  double cum_err = 0.0;
  for (int p = 0; p < naux; ++p) {
    const double qp = h_q[p] > 0.0 ? h_q[p] : 0.0;
    tr_drpa += (qp < 1.0e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
                             : (std::log1p(qp) - qp);
    if (p_start == naux) {
      const double dmq = delta_m_eval(qp, xring_kind);
      if (exact_small_occ) {
        if (qp > 0.0 && dmq > 0.0) p_start = p;
      } else {
        cum_err += w_pref * pi_frob * qp * dmq;
        if (cum_err > skip_thr) p_start = p;
      }
    }
  }
  ec_drpa += (weight / kTwoPi) * tr_drpa;

  const int r_m = naux - p_start;
  if (r_m > 0) {
    ArenaScope lsc(dev.arena());
    const double* q_base = d_q + p_start;
    const double* u_base = d_pi + static_cast<i64>(p_start) * naux;
    const i64 l_tot = static_cast<i64>(naux) * r_m;
    T* d_lm = dev.arena().alloc<T>(l_tot);
    parallel_for(dev, l_tot, [=] __device__(i64 idx) {
      const int c = static_cast<int>(idx / naux);
      const double qp = q_base[c] > 0.0 ? q_base[c] : 0.0;
      const double sdm = sqrt(delta_m_eval(qp, xring_kind));
      d_lm[idx] = static_cast<T>(u_base[idx] * sdm);
    });
    // Project Ltilde_m = Theta_lr^T @ L_m (nmu x r_m) in O(r_m * naux * nmu) = O(N^3).
    const i64 lt_tot = static_cast<i64>(nmu) * r_m;
    T* d_dst = dev_pool ? dev_pool->take(r_m) : nullptr;
    if (d_dst) {
      thc_gemm_t<T>(dev, 'T', 'N', nmu, r_m, naux, static_cast<T>(1), d_theta, naux, d_lm, naux, static_cast<T>(0),
                    d_dst, nmu);
      out.rank = r_m;
      out.dev_ptr = d_dst;
    } else {
      T* d_lt = dev.arena().alloc<T>(lt_tot);
      thc_gemm_t<T>(dev, 'T', 'N', nmu, r_m, naux, static_cast<T>(1), d_theta, naux, d_lm, naux, static_cast<T>(0),
                    d_lt, nmu);
      out.rank = r_m;
      out.data.resize(static_cast<std::size_t>(lt_tot));
      dev.download(out.data.data(), d_lt, static_cast<std::size_t>(lt_tot) * sizeof(T));
    }
  }
  t_chol += now_sec() - tc0;
}

// Multi-GPU worker pool replicating strictly O(N^2) THC tensors via gpuMemcpyPeerAsync.
template <class T>
struct ThcWorkers {
  int size = 1;
  Device& root;
  std::vector<int> ids;
  std::unique_ptr<RankThreads> team;
  std::vector<std::unique_ptr<Device>> devs;
  std::vector<const T*> xoa, xva, xob, xvb;
  std::vector<const T*> theta_lr, z_lr, z_sr, z_comb;
  std::vector<const double*> z_lr_f64;
  std::vector<const double*> eoa, eva, eob, evb;
  std::vector<const SrThcPair*> sr_pairs;
  bool released = false;

  ThcWorkers(Device& rt, const T* r_xoa, const T* r_xva, const T* r_xob, const T* r_xvb, const T* r_theta,
             const T* r_zlr, const double* r_zlr64, const T* r_zsr, const T* r_zcomb, const SrThcPair* r_srp,
             const double* r_eoa, const double* r_eva, const double* r_eob, const double* r_evb,
             const double* h_eoa, const double* h_eva, const double* h_eob, const double* h_evb,
             int nmu, int naux, int na, int nva, int nb, int nvb, int sr_npairs,
             const RpaDistribution* dist, std::size_t extra_ws)
      : size(dist ? dist->size : 1),
        root(rt),
        devs(size),
        xoa(size, nullptr),
        xva(size, nullptr),
        xob(size, nullptr),
        xvb(size, nullptr),
        theta_lr(size, nullptr),
        z_lr(size, nullptr),
        z_sr(size, nullptr),
        z_comb(size, nullptr),
        z_lr_f64(size, nullptr),
        eoa(size, nullptr),
        eva(size, nullptr),
        eob(size, nullptr),
        evb(size, nullptr),
        sr_pairs(size, nullptr) {
    xoa[0] = r_xoa;
    xva[0] = r_xva;
    xob[0] = r_xob;
    xvb[0] = r_xvb;
    theta_lr[0] = r_theta;
    z_lr[0] = r_zlr;
    z_lr_f64[0] = r_zlr64;
    z_sr[0] = r_zsr;
    z_comb[0] = r_zcomb;
    sr_pairs[0] = r_srp;
    eoa[0] = r_eoa;
    eva[0] = r_eva;
    eob[0] = r_eob;
    evb[0] = r_evb;
    if (size <= 1) return;

    ids.assign(dist->gpus, dist->gpus + size);
    team = std::make_unique<RankThreads>(ids, std::vector<Comm*>(size));
    const i64 nmu2 = static_cast<i64>(nmu) * nmu;
    const std::size_t rep_bytes =
        (r_xoa ? static_cast<std::size_t>(na) * nmu * sizeof(T) : 0ULL) +
        (r_xva ? static_cast<std::size_t>(nva) * nmu * sizeof(T) : 0ULL) +
        (r_xob ? static_cast<std::size_t>(nb) * nmu * sizeof(T) : 0ULL) +
        (r_xvb ? static_cast<std::size_t>(nvb) * nmu * sizeof(T) : 0ULL) +
        (r_theta ? static_cast<std::size_t>(naux) * nmu * sizeof(T) : 0ULL) +
        (r_zlr ? static_cast<std::size_t>(nmu2) * sizeof(T) : 0ULL) +
        (r_zlr64 && !std::is_same_v<T, double> ? static_cast<std::size_t>(nmu2) * sizeof(double) : 0ULL) +
        (r_zsr ? static_cast<std::size_t>(nmu2) * sizeof(T) : 0ULL) +
        (r_zcomb ? static_cast<std::size_t>(nmu2) * sizeof(T) : 0ULL) +
        (r_srp ? static_cast<std::size_t>(sr_npairs) * sizeof(SrThcPair) : 0ULL) +
        sizeof(double) * static_cast<std::size_t>(na + nva + nb + nvb) + (4ULL << 20);
    const auto bytes = [&](int gpu) { return extra_ws + (gpu == root.id() ? 0ULL : rep_bytes); };

    team->run([&](int r) {
      if (!r || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
      std::size_t free_b = 0, tot_b = 0;
      LDFT_CUDA(gpuMemGetInfo(&free_b, &tot_b));
      const std::size_t reserve = std::max<std::size_t>(512ULL << 20, tot_b / 10);
      const auto copies = std::count(ids.begin() + 1, ids.end(), ids[r]);
      LDFT_REQUIRE(free_b > reserve && (free_b - reserve) / copies >= bytes(ids[r]),
                   "gto_rpa_thc: insufficient memory for multi-GPU workers on GPU " << ids[r]);
    });

    team->run([&](int r) {
      if (!r) return;
      devs[r].reset(Device::acquire(bytes(ids[r])));
      propagate_precision(root, *devs[r]);
      if (devs[r]->id() != root.id()) {
        auto& ar = devs[r]->arena();
        auto peer_copy = [&](auto* src, i64 cnt) -> std::remove_const_t<std::remove_pointer_t<decltype(src)>>* {
          using E = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
          if (!src || cnt <= 0) return nullptr;
          E* dst = ar.alloc<E>(cnt);
          LDFT_CUDA(gpuMemcpyPeerAsync(dst, devs[r]->id(), src, root.id(), static_cast<std::size_t>(cnt) * sizeof(E),
                                       devs[r]->stream()));
          return dst;
        };
        xoa[r] = peer_copy(r_xoa, static_cast<i64>(na) * nmu);
        xva[r] = peer_copy(r_xva, static_cast<i64>(nva) * nmu);
        xob[r] = peer_copy(r_xob, static_cast<i64>(nb) * nmu);
        xvb[r] = peer_copy(r_xvb, static_cast<i64>(nvb) * nmu);
        theta_lr[r] = peer_copy(r_theta, static_cast<i64>(naux) * nmu);
        z_lr[r] = peer_copy(r_zlr, nmu2);
        if constexpr (std::is_same_v<T, double>) {
          z_lr_f64[r] = z_lr[r];
        } else {
          z_lr_f64[r] = peer_copy(r_zlr64, nmu2);
        }
        z_sr[r] = peer_copy(r_zsr, nmu2);
        z_comb[r] = peer_copy(r_zcomb, nmu2);
        sr_pairs[r] = peer_copy(r_srp, sr_npairs);
        if (na > 0 && h_eoa) {
          double* oa = ar.alloc<double>(na);
          devs[r]->upload(oa, h_eoa, static_cast<std::size_t>(na) * sizeof(double));
          eoa[r] = oa;
        }
        if (nva > 0 && h_eva) {
          double* va = ar.alloc<double>(nva);
          devs[r]->upload(va, h_eva, static_cast<std::size_t>(nva) * sizeof(double));
          eva[r] = va;
        }
        if (nb > 0 && h_eob) {
          double* ob = ar.alloc<double>(nb);
          devs[r]->upload(ob, h_eob, static_cast<std::size_t>(nb) * sizeof(double));
          eob[r] = ob;
        }
        if (nvb > 0 && h_evb) {
          double* vb = ar.alloc<double>(nvb);
          devs[r]->upload(vb, h_evb, static_cast<std::size_t>(nvb) * sizeof(double));
          evb[r] = vb;
        }
        devs[r]->sync();
      } else {
        xoa[r] = r_xoa;
        xva[r] = r_xva;
        xob[r] = r_xob;
        xvb[r] = r_xvb;
        theta_lr[r] = r_theta;
        z_lr[r] = r_zlr;
        z_lr_f64[r] = r_zlr64;
        z_sr[r] = r_zsr;
        z_comb[r] = r_zcomb;
        sr_pairs[r] = r_srp;
        eoa[r] = r_eoa;
        eva[r] = r_eva;
        eob[r] = r_eob;
        evb[r] = r_evb;
      }
    });
  }

  Device& dev(int r) { return r == 0 ? root : *devs[r]; }

  void release_pool() {
    if (released || size <= 1) return;
    released = true;
    team->run([&](int r) {
      if (r && devs[r]) Device::release(devs[r].release());
    });
  }

  ~ThcWorkers() {
    if (!released && size > 1 && team) {
      try {
        team->run([&](int r) {
          if (r) devs[r].reset();
        });
      } catch (...) {
      }
    }
  }
};

// ============================================================================
// DELIVERABLE 2: Unified AO-LS-THC O(N^3) LR-dRPA + O(N^4) AC-SOSEX / AXK
// ============================================================================

template <class T>
struct ThcSpinInput {
  int nocc = 0;
  int nvirt = 0;
  double spin_factor = 1.0;
  double mu_f = 0.0;
  const T* d_xo = nullptr;
  const T* d_xv = nullptr;
  const double* d_eo = nullptr;
  const double* d_ev = nullptr;
  const double* h_eo = nullptr;
  const double* h_ev = nullptr;
  bool active() const { return nocc > 0 && nvirt > 0 && d_xo && d_xv; }
};

template <class T>
inline void thc_stage1_finish_pi_node(Device& dev, int naux, int nmu, const T* d_theta, int m, double weight,
                                      int xring_kind, bool exact_small_occ, bool want_free_os, double spin_bound,
                                      double* pi_ptr, double* d_q, std::vector<ThcLowRankFactor<T>>* factors,
                                      ThcFactorPool<T>* dev_pool, RpaResult& res,
                                      std::vector<ThcPendingXringPi>* host_pending = nullptr,
                                      std::vector<double>* host_pi_all = nullptr) {
  const i64 nnaux = static_cast<i64>(naux) * naux;
  if (xring_kind > 0) {
    if (host_pending && host_pi_all && !exact_small_occ) {
      constexpr bool single = std::is_same_v<T, float>;
      const double tc0 = now_sec();
      symmetrize_inplace(dev, naux, pi_ptr);
      const double pi_frob2 = frob_norm2_t<double>(dev, pi_ptr, nnaux);
      const double pi_frob = std::sqrt(pi_frob2);
      const double skip_thr = single ? 1.0e-8 : 1.0e-14;
      const double w_pref = spin_bound * (std::fabs(weight) / kTwoPi);
      const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);
      auto& out = (*factors)[m];
      out.freq_idx = m;
      out.rank = 0;
      out.dev_ptr = nullptr;
      out.data.clear();
      if (dm_slope * w_pref * pi_frob2 * pi_frob < skip_thr) {
        const double trace = trace_and_add_identity(dev, pi_ptr, naux);
        const int info = dense_solver::potrf_real(dev, pi_ptr, naux);
        if (info == 0) {
          res.ec_drpa += (weight / kTwoPi) * (logdet_from_cholesky(dev, pi_ptr, naux) - trace);
          res.t_chol += now_sec() - tc0;
          return;
        }
        const i64 ld = naux;
        parallel_for(dev, naux, [=] __device__(i64 p) { pi_ptr[p + ld * p] -= 1.0; });
      }
      const std::size_t off = host_pending->size() * static_cast<std::size_t>(nnaux);
      if (host_pi_all->size() < off + static_cast<std::size_t>(nnaux)) {
        host_pi_all->resize(off + static_cast<std::size_t>(nnaux));
      }
      dev.download(host_pi_all->data() + off, pi_ptr, static_cast<std::size_t>(nnaux) * sizeof(double));
      host_pending->push_back(ThcPendingXringPi{m, weight, pi_frob});
      res.t_chol += now_sec() - tc0;
      return;
    }
    thc_extract_xring_factor<T>(dev, pi_ptr, d_q, d_theta, naux, nmu, m, weight, spin_bound, xring_kind,
                                exact_small_occ, res.ec_drpa, res.t_chol, (*factors)[m], dev_pool);
    return;
  }
  const double tc0 = now_sec();
  symmetrize_inplace(dev, naux, pi_ptr);
  if (want_free_os) res.ec_os_mp2 -= (weight / (4.0 * kTwoPi)) * frob_norm2_t<double>(dev, pi_ptr, nnaux);
  const double trace = trace_and_add_identity(dev, pi_ptr, naux);
  const int info = dense_solver::potrf_real(dev, pi_ptr, naux);
  if (info == 0) {
    res.ec_drpa += (weight / kTwoPi) * (logdet_from_cholesky(dev, pi_ptr, naux) - trace);
  } else {
    const i64 ld = naux;
    parallel_for(dev, naux, [=] __device__(i64 p) { pi_ptr[p + ld * p] -= 1.0; });
    auto& ar = dev.arena();
    ArenaScope fsc(ar);
    double* d_eig = ar.alloc<double>(naux);
    dense_solver::syevd_real(dev, pi_ptr, naux, d_eig);
    std::vector<double> h_q(naux);
    dev.download(h_q.data(), d_eig, static_cast<std::size_t>(naux) * sizeof(double));
    double tr_val = 0.0;
    for (int p = 0; p < naux; ++p) {
      const double qp = h_q[p] > 0.0 ? h_q[p] : 0.0;
      tr_val += (qp < 1.0e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
                              : (std::log1p(qp) - qp);
    }
    res.ec_drpa += (weight / kTwoPi) * tr_val;
  }
  res.t_chol += now_sec() - tc0;
}

template <class T>
inline void thc_stage1_build_p_tau(Device& dev, int nmu, const ThcSpinInput<T>* sp, int nspin, double tau_k,
                                   T* d_tmp_mo, T* d_go, T* d_gv, T* d_pk) {
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  dev.zero(d_pk, static_cast<std::size_t>(nmu2) * sizeof(T));
  for (int s = 0; s < nspin; ++s) {
    if (!sp[s].active()) continue;
    build_thc_green_real<T>(dev, sp[s].d_xo, sp[s].d_eo, sp[s].nocc, nmu, sp[s].mu_f, +tau_k, d_tmp_mo, d_go);
    build_thc_green_real<T>(dev, sp[s].d_xv, sp[s].d_ev, sp[s].nvirt, nmu, sp[s].mu_f, -tau_k, d_tmp_mo, d_gv);
    const T sf = static_cast<T>(sp[s].spin_factor);
    parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_pk[idx] += sf * d_go[idx] * d_gv[idx]; });
  }
}

// Stage 1: Evaluate frequency slice [first, end) in O(N^3), computing ec_drpa (+ free ec_os_mp2 when
// xring_mode == 0 && rks_os) and projecting low-rank Ltilde_m = Theta_lr^T @ L_m when xring_kind > 0.
template <class T>
inline void thc_stage1_freq_slice(Device& dev, int naux, int nmu, const T* d_theta, const ThcSpinInput<T>* sp,
                                  int nspin, const double* omegas, const double* weights, int first, int end,
                                  int xring_kind, bool exact_small_occ, bool want_free_os, double spin_bound,
                                  const SpaceTimeGrid* st, std::vector<ThcLowRankFactor<T>>* factors,
                                  ThcFactorPool<T>* dev_pool, RpaResult& res) {
  if (first >= end) return;
  constexpr bool single = std::is_same_v<T, float>;
  const int mc = end - first;
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_pi = ar.alloc<double>(nnaux);
  double* d_q = (xring_kind > 0) ? ar.alloc<double>(naux) : nullptr;
  T* d_tmp_am = ar.alloc<T>(static_cast<i64>(naux) * nmu);
  T* d_pi_t = single ? ar.alloc<T>(nnaux) : nullptr;

  if (exact_small_occ) {
    // Exact direct frequency-domain (-chi^0)(i omega_m) in FP64 (zero tau-grid error -> exact 1-e Theorem 2).
    if constexpr (std::is_same_v<T, double>) {
      int max_nv = 1;
      for (int s = 0; s < nspin; ++s)
        if (sp[s].active()) max_nv = std::max(max_nv, sp[s].nvirt);
      double* d_chi0 = ar.alloc<double>(nmu2);
      double* d_work_vn = ar.alloc<double>(static_cast<i64>(max_nv) * nmu);
      for (int m = first; m < end; ++m) {
        const double tg0 = now_sec();
        dev.zero(d_chi0, static_cast<std::size_t>(nmu2) * sizeof(double));
        for (int s = 0; s < nspin; ++s) {
          if (!sp[s].active()) continue;
          accum_thc_chi0_direct(dev, sp[s].d_xo, sp[s].d_xv, sp[s].d_eo, sp[s].d_ev, sp[s].nocc, sp[s].nvirt, nmu,
                                omegas[m], sp[s].spin_factor, d_work_vn, d_chi0);
        }
        thc_dgemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_chi0, nmu, 0.0, d_tmp_am, naux);
        thc_dgemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_tmp_am, naux, d_theta, naux, 0.0, d_pi, naux);
        dev.sync();
        res.t_gemm += now_sec() - tg0;
        thc_stage1_finish_pi_node<T>(dev, naux, nmu, d_theta, m, weights[m], xring_kind, exact_small_occ, want_free_os,
                                     spin_bound, d_pi, d_q, factors, dev_pool, res);
      }
    }
    return;
  }

  // General O(N^3) minimax imaginary-time -> imaginary-frequency path.
  const int ntau = st->ntau;
  int max_col = 1;
  for (int s = 0; s < nspin; ++s)
    if (sp[s].active()) max_col = std::max({max_col, sp[s].nocc, sp[s].nvirt});
  T* d_tmp_mo = ar.alloc<T>(static_cast<i64>(max_col) * nmu);
  T* d_go = ar.alloc<T>(nmu2);
  T* d_gv = ar.alloc<T>(nmu2);
  T* d_pk = ar.alloc<T>(nmu2);

  // Order B: when ntau <= mc and ntau * naux^2 fits in 25% of free arena, project M_k = Theta P(tau_k) Theta^T
  // once per tau_k (ntau projections instead of mc!) then linearly combine Pi(iw_m) = sum_k gamma[m, k] M_k.
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t mk_bytes = static_cast<std::size_t>(ntau) * static_cast<std::size_t>(nnaux) * sizeof(double);
  const bool use_order_b = (ntau <= mc) && (mk_bytes <= avail / 4) && (mk_bytes <= (512ULL << 20));

  const bool use_host_syevd =
      (xring_kind > 0 && !exact_small_occ && factors != nullptr && host_lapack::available() && naux >= 128 &&
       static_cast<std::size_t>(mc) * static_cast<std::size_t>(nnaux) * sizeof(double) <= (1536ULL << 20));
  std::vector<ThcPendingXringPi> host_pending;
  std::vector<double> host_pi_all;
  if (use_host_syevd) {
    host_pending.reserve(static_cast<std::size_t>(mc));
    host_pi_all.reserve(static_cast<std::size_t>(mc) * static_cast<std::size_t>(nnaux));
  }

  if (use_order_b) {
    ArenaScope bsc(ar);
    double* d_mk_all = ar.alloc<double>(static_cast<i64>(ntau) * nnaux);
    const double tg0 = now_sec();
    for (int k = 0; k < ntau; ++k) {
      thc_stage1_build_p_tau<T>(dev, nmu, sp, nspin, st->tau[k], d_tmp_mo, d_go, d_gv, d_pk);
      double* mk = d_mk_all + static_cast<i64>(k) * nnaux;
      thc_gemm_t<T>(dev, 'N', 'N', naux, nmu, nmu, static_cast<T>(1), d_theta, naux, d_pk, nmu, static_cast<T>(0),
                    d_tmp_am, naux);
      if constexpr (single) {
        thc_sgemm_tc(dev, 'N', 'T', naux, naux, nmu, 1.0f, d_tmp_am, naux, d_theta, naux, 0.0f, d_pi_t, naux);
        copy_f32_to_f64(dev, nnaux, d_pi_t, mk);
      } else {
        thc_dgemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_tmp_am, naux, d_theta, naux, 0.0, mk, naux);
      }
    }
    double* d_gam_slice = ar.alloc<double>(static_cast<i64>(mc) * ntau);
    dev.upload(d_gam_slice, st->gamma_cos.data() + static_cast<std::size_t>(first) * ntau,
               static_cast<std::size_t>(mc) * ntau * sizeof(double));
    dev.sync();
    res.t_gemm += now_sec() - tg0;

    for (int ml = 0; ml < mc; ++ml) {
      const double tg1 = now_sec();
      const double* gm = d_gam_slice + static_cast<i64>(ml) * ntau;
      parallel_for(dev, nnaux, [=] __device__(i64 idx) {
        double acc = 0.0;
        for (int k = 0; k < ntau; ++k) acc += gm[k] * d_mk_all[idx + static_cast<i64>(k) * nnaux];
        d_pi[idx] = acc;
      });
      dev.sync();
      res.t_gemm += now_sec() - tg1;
      thc_stage1_finish_pi_node<T>(dev, naux, nmu, d_theta, first + ml, weights[first + ml], xring_kind,
                                   exact_small_occ, want_free_os, spin_bound, d_pi, d_q, factors, dev_pool, res,
                                   use_host_syevd ? &host_pending : nullptr, use_host_syevd ? &host_pi_all : nullptr);
    }
    if (use_host_syevd && !host_pending.empty()) {
      thc_flush_xring_host_batch<T>(dev, naux, nmu, d_theta, spin_bound, xring_kind, host_pending, host_pi_all,
                                    *factors, res.ec_drpa, res.t_chol, dev_pool);
    }
    return;
  }

  // Order A (streaming tau_k into batched chi0[mb x nmu^2] so VRAM stays strictly O(N^2)):
  const std::size_t chi_bytes = static_cast<std::size_t>(nmu2) * sizeof(T);
  const std::size_t chi_budget = std::min<std::size_t>(avail / 3, 256ULL << 20);
  const int mb = std::min(mc, std::max(1, static_cast<int>(chi_budget / std::max<std::size_t>(chi_bytes, 1))));
  ArenaScope asc(ar);
  T* d_chi_batch = ar.alloc<T>(static_cast<i64>(mb) * nmu2);
  for (int m0 = first; m0 < end; m0 += mb) {
    const int mcur = std::min(mb, end - m0);
    const double tg0 = now_sec();
    dev.zero(d_chi_batch, static_cast<std::size_t>(mcur) * nmu2 * sizeof(T));
    for (int k = 0; k < ntau; ++k) {
      thc_stage1_build_p_tau<T>(dev, nmu, sp, nspin, st->tau[k], d_tmp_mo, d_go, d_gv, d_pk);
      for (int ml = 0; ml < mcur; ++ml) {
        const T gmk = static_cast<T>(st->gamma_cos[static_cast<std::size_t>(m0 + ml) * ntau + k]);
        if (gmk == static_cast<T>(0)) continue;
        T* dst = d_chi_batch + static_cast<i64>(ml) * nmu2;
        parallel_for(dev, nmu2, [=] __device__(i64 idx) { dst[idx] += gmk * d_pk[idx]; });
      }
    }
    dev.sync();
    res.t_gemm += now_sec() - tg0;
    for (int ml = 0; ml < mcur; ++ml) {
      const double tg1 = now_sec();
      const T* chi_m = d_chi_batch + static_cast<i64>(ml) * nmu2;
      thc_gemm_t<T>(dev, 'N', 'N', naux, nmu, nmu, static_cast<T>(1), d_theta, naux, chi_m, nmu, static_cast<T>(0),
                    d_tmp_am, naux);
      if constexpr (single) {
        thc_sgemm_tc(dev, 'N', 'T', naux, naux, nmu, 1.0f, d_tmp_am, naux, d_theta, naux, 0.0f, d_pi_t, naux);
        copy_f32_to_f64(dev, nnaux, d_pi_t, d_pi);
      } else {
        thc_dgemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_tmp_am, naux, d_theta, naux, 0.0, d_pi, naux);
      }
      dev.sync();
      res.t_gemm += now_sec() - tg1;
      thc_stage1_finish_pi_node<T>(dev, naux, nmu, d_theta, m0 + ml, weights[m0 + ml], xring_kind, exact_small_occ,
                                   want_free_os, spin_bound, d_pi, d_q, factors, dev_pool, res,
                                   use_host_syevd ? &host_pending : nullptr, use_host_syevd ? &host_pi_all : nullptr);
    }
  }
  if (use_host_syevd && !host_pending.empty()) {
    thc_flush_xring_host_batch<T>(dev, naux, nmu, d_theta, spin_bound, xring_kind, host_pending, host_pi_all,
                                  *factors, res.ec_drpa, res.t_chol, dev_pool);
  }
}

// ============================================================================
// Coalesced shared-memory tiled upper-triangle deterministic 256-block GPU accumulators
// ============================================================================
// Replaces uncoalesced transposed global reads A[h + nmu * g] (32x cache-line waste) with
// 32x32 (16x16 for FP64 complex) shared-memory tiled upper-triangle sweeps (bg <= bh):
//   - 100% coalesced global memory reads in both tiles + zero shared-memory bank conflicts ([32][33])
//   - Exploits exact symmetry go[g, h] == go[h, g] (2x fewer G^o / Z reads) and a1 == a2 (2x fewer A reads)
//   - Portable across CUDA & AMD ROCm/HIP: LDFT_HIP_BOUNDS(256), zero warp intrinsics, zero atomicAdd.
inline constexpr int kRedBlocks = 256;
inline constexpr int kRedThreads = 256;

__device__ inline void decode_upper_tri_tile(i64 t, i64& bg, i64& bh) {
  i64 h = static_cast<i64>(floor((sqrt(8.0 * static_cast<double>(t) + 1.0) - 1.0) * 0.5));
  while (((h + 1) * (h + 2)) / 2 <= t) ++h;
  while ((h * (h + 1)) / 2 > t) --h;
  bh = h;
  bg = t - (h * (h + 1)) / 2;
}

template <class T, class GoT, bool SameA, bool HasGo>
__global__ LDFT_HIP_BOUNDS(256) void thc_accum_go_a1_a2_real_tiled_kernel(
    int nmu, const GoT* __restrict__ go, const T* __restrict__ a1, const T* __restrict__ a2, double coef,
    double* __restrict__ d_acc) {
  __shared__ T s_t1[32][33];
  __shared__ T s_t2[SameA ? 1 : 32][SameA ? 1 : 33];
  __shared__ double smem[256];

  const int tx = threadIdx.x & 31;
  const int ty = threadIdx.x >> 5;
  const i64 nmu64 = nmu;
  const i64 nb = (nmu64 + 31) / 32;
  const i64 ntiles = (nb * (nb + 1)) / 2;
  double acc = 0.0;

  for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
    i64 bg = 0, bh = 0;
    decode_upper_tri_tile(t, bg, bh);
    const i64 g0 = bg * 32;
    const i64 h0 = bh * 32;

    if (bg == bh) {
      const i64 g = g0 + tx;
      for (int y = ty; y < 32; y += 8) {
        const i64 h = g0 + y;
        s_t1[tx][y] = (g < nmu64 && h < nmu64) ? a2[g + nmu64 * h] : static_cast<T>(0);
      }
      __syncthreads();
      if (g < nmu64) {
        for (int y = ty; y < 32; y += 8) {
          const i64 h = g0 + y;
          if (h < nmu64) {
            const i64 idx = g + nmu64 * h;
            double v = static_cast<double>(a1[idx]) * static_cast<double>(s_t1[y][tx]);
            if constexpr (HasGo) v *= static_cast<double>(go[idx]);
            acc += v;
          }
        }
      }
      __syncthreads();
    } else {
      // Load transposed tile (bh, bg) coalesced: rows r = h0 + tx, cols c = g0 + y.
      const i64 r = h0 + tx;
      for (int y = ty; y < 32; y += 8) {
        const i64 c = g0 + y;
        if (r < nmu64 && c < nmu64) {
          const i64 ihg = r + nmu64 * c;
          s_t1[tx][y] = a2[ihg];
          if constexpr (!SameA) s_t2[tx][y] = a1[ihg];
        } else {
          s_t1[tx][y] = static_cast<T>(0);
          if constexpr (!SameA) s_t2[tx][y] = static_cast<T>(0);
        }
      }
      __syncthreads();
      // Sweep tile (bg, bh) coalesced: rows g = g0 + tx, cols h = h0 + y (covers both (g,h) and (h,g)).
      const i64 g = g0 + tx;
      if (g < nmu64) {
        for (int y = ty; y < 32; y += 8) {
          const i64 h = h0 + y;
          if (h < nmu64) {
            const i64 igh = g + nmu64 * h;
            const double a1_gh = static_cast<double>(a1[igh]);
            const double a2_hg = static_cast<double>(s_t1[y][tx]);
            double prod;
            if constexpr (SameA) {
              prod = 2.0 * a1_gh * a2_hg;
            } else {
              const double a2_gh = static_cast<double>(a2[igh]);
              const double a1_hg = static_cast<double>(s_t2[y][tx]);
              prod = a1_gh * a2_hg + a1_hg * a2_gh;
            }
            if constexpr (HasGo) prod *= static_cast<double>(go[igh]);
            acc += prod;
          }
        }
      }
      __syncthreads();
    }
  }

  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += coef * smem[0];
}

template <class T, bool SameA, bool HasGo>
__global__ LDFT_HIP_BOUNDS(256) void thc_accum_go_a1_a2_cplx_tiled_kernel(
    int nmu, const T* __restrict__ go_re, const T* __restrict__ go_im, const T* __restrict__ a1_re,
    const T* __restrict__ a1_im, const T* __restrict__ a2_re, const T* __restrict__ a2_im, double coef_re,
    double coef_im, double* __restrict__ d_acc) {
  constexpr int kTile = std::is_same_v<T, float> ? 32 : 16;
  constexpr int kYStep = 256 / kTile;
  __shared__ T s_a1r[kTile][kTile + 1];
  __shared__ T s_a1i[kTile][kTile + 1];
  __shared__ T s_a2r[SameA ? 1 : kTile][SameA ? 1 : (kTile + 1)];
  __shared__ T s_a2i[SameA ? 1 : kTile][SameA ? 1 : (kTile + 1)];
  __shared__ double smem[256];

  const int tx = threadIdx.x & (kTile - 1);
  const int ty = threadIdx.x / kTile;
  const i64 nmu64 = nmu;
  const i64 nb = (nmu64 + kTile - 1) / kTile;
  const i64 ntiles = (nb * (nb + 1)) / 2;
  double acc = 0.0;

  for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
    i64 bg = 0, bh = 0;
    decode_upper_tri_tile(t, bg, bh);
    const i64 g0 = bg * kTile;
    const i64 h0 = bh * kTile;

    if (bg == bh) {
      const i64 g = g0 + tx;
      for (int y = ty; y < kTile; y += kYStep) {
        const i64 h = g0 + y;
        if (g < nmu64 && h < nmu64) {
          const i64 idx = g + nmu64 * h;
          if constexpr (SameA) {
            s_a1r[tx][y] = a1_re[idx];
            s_a1i[tx][y] = a1_im[idx];
          } else {
            s_a2r[tx][y] = a2_re[idx];
            s_a2i[tx][y] = a2_im[idx];
          }
        } else {
          if constexpr (SameA) {
            s_a1r[tx][y] = static_cast<T>(0);
            s_a1i[tx][y] = static_cast<T>(0);
          } else {
            s_a2r[tx][y] = static_cast<T>(0);
            s_a2i[tx][y] = static_cast<T>(0);
          }
        }
      }
      __syncthreads();
      if (g < nmu64) {
        for (int y = ty; y < kTile; y += kYStep) {
          const i64 h = g0 + y;
          if (h < nmu64) {
            const i64 idx = g + nmu64 * h;
            const double a1r = static_cast<double>(a1_re[idx]);
            const double a1i = static_cast<double>(a1_im[idx]);
            double a2r, a2i;
            if constexpr (SameA) {
              a2r = static_cast<double>(s_a1r[y][tx]);
              a2i = static_cast<double>(s_a1i[y][tx]);
            } else {
              a2r = static_cast<double>(s_a2r[y][tx]);
              a2i = static_cast<double>(s_a2i[y][tx]);
            }
            const double p_re = a1r * a2r - a1i * a2i;
            const double p_im = a1r * a2i + a1i * a2r;
            if constexpr (HasGo) {
              const double gor = static_cast<double>(go_re[idx]);
              const double goi = static_cast<double>(go_im[idx]);
              const double s_re = gor * p_re - goi * p_im;
              const double s_im = gor * p_im + goi * p_re;
              acc += coef_re * s_re - coef_im * s_im;
            } else {
              acc += coef_re * p_re - coef_im * p_im;
            }
          }
        }
      }
      __syncthreads();
    } else {
      const i64 r = h0 + tx;
      for (int y = ty; y < kTile; y += kYStep) {
        const i64 c = g0 + y;
        if (r < nmu64 && c < nmu64) {
          const i64 ihg = r + nmu64 * c;
          s_a1r[tx][y] = a1_re[ihg];
          s_a1i[tx][y] = a1_im[ihg];
          if constexpr (!SameA) {
            s_a2r[tx][y] = a2_re[ihg];
            s_a2i[tx][y] = a2_im[ihg];
          }
        } else {
          s_a1r[tx][y] = static_cast<T>(0);
          s_a1i[tx][y] = static_cast<T>(0);
          if constexpr (!SameA) {
            s_a2r[tx][y] = static_cast<T>(0);
            s_a2i[tx][y] = static_cast<T>(0);
          }
        }
      }
      __syncthreads();
      const i64 g = g0 + tx;
      if (g < nmu64) {
        for (int y = ty; y < kTile; y += kYStep) {
          const i64 h = h0 + y;
          if (h < nmu64) {
            const i64 igh = g + nmu64 * h;
            const double a1r_gh = static_cast<double>(a1_re[igh]);
            const double a1i_gh = static_cast<double>(a1_im[igh]);
            const double a1r_hg = static_cast<double>(s_a1r[y][tx]);
            const double a1i_hg = static_cast<double>(s_a1i[y][tx]);
            double p_re, p_im;
            if constexpr (SameA) {
              p_re = 2.0 * (a1r_gh * a1r_hg - a1i_gh * a1i_hg);
              p_im = 2.0 * (a1r_gh * a1i_hg + a1i_gh * a1r_hg);
            } else {
              const double a2r_gh = static_cast<double>(a2_re[igh]);
              const double a2i_gh = static_cast<double>(a2_im[igh]);
              const double a2r_hg = static_cast<double>(s_a2r[y][tx]);
              const double a2i_hg = static_cast<double>(s_a2i[y][tx]);
              p_re = (a1r_gh * a2r_hg - a1i_gh * a2i_hg) + (a1r_hg * a2r_gh - a1i_hg * a2i_gh);
              p_im = (a1r_gh * a2i_hg + a1i_gh * a2r_hg) + (a1r_hg * a2i_gh + a1i_hg * a2r_gh);
            }
            if constexpr (HasGo) {
              const double gor = static_cast<double>(go_re[igh]);
              const double goi = static_cast<double>(go_im[igh]);
              const double s_re = gor * p_re - goi * p_im;
              const double s_im = gor * p_im + goi * p_re;
              acc += coef_re * s_re - coef_im * s_im;
            } else {
              acc += coef_re * p_re - coef_im * p_im;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += smem[0];
}

// Batched Stage 2 coalesced 32x32 upper-triangle reduction with register-cached Z_lr across all bp matrices:
//   d_acc[block] += sum_{pl=0}^{bp-1} d_sc[pl] * sum_{g, h} Z_lr[g, h] * S[pl, g, h] * S[pl, h, g].
template <class T>
__global__ LDFT_HIP_BOUNDS(256) void thc_stage2_accum_s_z_kernel(
    int nmu, int bp, const double* __restrict__ d_z_lr_f64, const T* __restrict__ d_s_batch,
    const double* __restrict__ d_sc, double* __restrict__ d_acc) {
  __shared__ T s_t[32][33];
  __shared__ double smem[256];

  const int tx = threadIdx.x & 31;
  const int ty = threadIdx.x >> 5;
  const i64 nmu64 = nmu;
  const i64 nmu2 = nmu64 * nmu64;
  const i64 nb = (nmu64 + 31) / 32;
  const i64 ntiles = (nb * (nb + 1)) / 2;
  double acc = 0.0;

  for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
    i64 bg = 0, bh = 0;
    decode_upper_tri_tile(t, bg, bh);
    const i64 g0 = bg * 32;
    const i64 h0 = bh * 32;
    const i64 g = g0 + tx;

    // Load Z_lr[g, h] ONCE per 32x32 tile into 4 registers and reuse across all bp matrices!
    double z_reg[4];
    const double sym_mult = (bg == bh) ? 1.0 : 2.0;
    for (int k = 0; k < 4; ++k) {
      const i64 h = h0 + ty + 8 * k;
      z_reg[k] = (g < nmu64 && h < nmu64) ? (sym_mult * d_z_lr_f64[g + nmu64 * h]) : 0.0;
    }

    for (int pl = 0; pl < bp; ++pl) {
      const T* s_pl = d_s_batch + static_cast<i64>(pl) * nmu2;
      const double sc_pl = d_sc[pl];
      if (bg == bh) {
        for (int k = 0; k < 4; ++k) {
          const int y = ty + 8 * k;
          const i64 h = g0 + y;
          s_t[tx][y] = (g < nmu64 && h < nmu64) ? s_pl[g + nmu64 * h] : static_cast<T>(0);
        }
        __syncthreads();
        if (g < nmu64) {
          for (int k = 0; k < 4; ++k) {
            const int y = ty + 8 * k;
            const i64 h = g0 + y;
            if (h < nmu64) {
              const i64 idx = g + nmu64 * h;
              acc += sc_pl * z_reg[k] * static_cast<double>(s_pl[idx]) * static_cast<double>(s_t[y][tx]);
            }
          }
        }
        __syncthreads();
      } else {
        const i64 r = h0 + tx;
        for (int k = 0; k < 4; ++k) {
          const int y = ty + 8 * k;
          const i64 c = g0 + y;
          s_t[tx][y] = (r < nmu64 && c < nmu64) ? s_pl[r + nmu64 * c] : static_cast<T>(0);
        }
        __syncthreads();
        if (g < nmu64) {
          for (int k = 0; k < 4; ++k) {
            const int y = ty + 8 * k;
            const i64 h = h0 + y;
            if (h < nmu64) {
              const i64 igh = g + nmu64 * h;
              acc += sc_pl * z_reg[k] * static_cast<double>(s_pl[igh]) * static_cast<double>(s_t[y][tx]);
            }
          }
        }
        __syncthreads();
      }
    }
  }

  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) d_acc[blockIdx.x] += smem[0];
}

inline double sum_device_acc(Device& dev, const double* d_acc, int nblocks = kRedBlocks) {
  std::array<double, kRedBlocks> h_acc{};
  dev.download(h_acc.data(), d_acc, static_cast<std::size_t>(nblocks) * sizeof(double));
  double total = 0.0;
  for (int b = 0; b < nblocks; ++b) total += h_acc[b];
  return total;
}

// Stage 2: O(R_tot N_o N_mu (N_v + N_mu)) = O(N^4) AC-SOSEX / AXK Piece 2 (ZERO tau-grid, O(b_p N_mu^2) VRAM).
// Computes -spin_factor * sum_{m, p} (w_m / 2pi) sum_{g, h} Z_lr[g, h] S_{p, g, h} S_{p, h, g}
// for active mode range [mode_beg, mode_end) belonging to this GPU rank.
template <class T>
inline double thc_stage2_piece2_channel(Device& dev, int nmu, const double* d_z_lr_f64, const ThcSpinInput<T>& sp,
                                        const std::vector<ThcLowRankFactor<T>>& factors, const double* omegas,
                                        const double* weights, int rank, int nrank) {
  if (!sp.active()) return 0.0;
  struct ModeRef {
    const ThcLowRankFactor<T>* fac;
    int col;
    double w2;
    double scale;  // weights[m] / (2*pi)
  };
  std::vector<ModeRef> all_modes;
  for (const auto& f : factors) {
    if (f.rank <= 0) continue;
    const int m = f.freq_idx;
    const double w2 = omegas[m] * omegas[m];
    const double sc = weights[m] / kTwoPi;
    for (int c = 0; c < f.rank; ++c) all_modes.push_back({&f, c, w2, sc});
  }
  const int r_tot = static_cast<int>(all_modes.size());
  if (r_tot == 0) return 0.0;

  const int p_beg = static_cast<int>(static_cast<i64>(r_tot) * rank / nrank);
  const int p_end = static_cast<int>(static_cast<i64>(r_tot) * (rank + 1) / nrank);
  const int r_own = p_end - p_beg;
  if (r_own <= 0) return 0.0;

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const int nocc = sp.nocc;
  const int nvirt = sp.nvirt;
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = std::is_same_v<T, float> ? (96ULL << 20) : (192ULL << 20);
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);

  // Tile active modes b_p so S [b_p x nmu x nmu] fits in <= min(512 MiB, usable / 2).
  const std::size_t s_budget = std::min<std::size_t>(usable / 2, 512ULL << 20);
  const std::size_t s_one = static_cast<std::size_t>(nmu2) * sizeof(T);
  const int bp_max = std::min(r_own, std::max(1, static_cast<int>(s_budget / std::max<std::size_t>(s_one, 1))));

  // Tile occupied orbitals ib so D [nmu x ib*bp], Y [nmu x ib*bp], Btilde [nv x ib*bp] fit in <= min(192 MiB, usable/3).
  const std::size_t work_budget = std::min<std::size_t>(usable / 3, 192ULL << 20);
  const std::size_t per_i = static_cast<std::size_t>(bp_max) * static_cast<std::size_t>(2 * nmu + nvirt) * sizeof(T);
  const int ib_max = std::min(nocc, std::max(1, static_cast<int>(work_budget / std::max<std::size_t>(per_i, 1))));

  T* d_lt_batch = ar.alloc<T>(static_cast<i64>(nmu) * bp_max);
  T* d_S = ar.alloc<T>(static_cast<i64>(bp_max) * nmu2);
  T* d_D = ar.alloc<T>(static_cast<i64>(nmu) * ib_max * bp_max);
  T* d_Bt = ar.alloc<T>(static_cast<i64>(nvirt) * ib_max * bp_max);
  T* d_Y = ar.alloc<T>(static_cast<i64>(nmu) * ib_max * bp_max);
  double* d_w2 = ar.alloc<double>(bp_max);
  double* d_sc = ar.alloc<double>(bp_max);
  double* d_acc = ar.alloc_zero<double>(kRedBlocks);

  std::vector<double> h_w2(bp_max), h_sc(bp_max);

  for (int p0 = p_beg; p0 < p_end; p0 += bp_max) {
    const int bp = std::min(bp_max, p_end - p0);
    // Stage Ltilde columns [p0, p0 + bp) contiguously onto device.
    for (int pl = 0; pl < bp; ++pl) {
      const auto& mr = all_modes[p0 + pl];
      h_w2[pl] = mr.w2;
      h_sc[pl] = mr.scale;
      T* dst_col = d_lt_batch + static_cast<i64>(pl) * nmu;
      if (mr.fac->dev_ptr) {
        dev.copy(dst_col, mr.fac->dev_ptr + static_cast<i64>(mr.col) * nmu,
                 static_cast<std::size_t>(nmu) * sizeof(T));
      } else {
        dev.upload(dst_col, mr.fac->data.data() + static_cast<i64>(mr.col) * nmu,
                   static_cast<std::size_t>(nmu) * sizeof(T));
      }
    }
    dev.upload(d_w2, h_w2.data(), static_cast<std::size_t>(bp) * sizeof(double));
    dev.upload(d_sc, h_sc.data(), static_cast<std::size_t>(bp) * sizeof(double));

    const T* d_xo = sp.d_xo;
    const T* d_xv = sp.d_xv;
    const double* d_eo = sp.d_eo;
    const double* d_ev = sp.d_ev;

    for (int i0 = 0; i0 < nocc; i0 += ib_max) {
      const int ic = std::min(ib_max, nocc - i0);
      const int ncols = ic * bp;
      // 1. D[g + nmu * (ii + ic * pl)] = Ltilde[g + nmu * pl] * X_o[(i0 + ii) + nocc * g]
      parallel_for(dev, static_cast<i64>(nmu) * ncols, [=] __device__(i64 idx) {
        const int g = static_cast<int>(idx % nmu);
        const int col = static_cast<int>(idx / nmu);
        const int ii = col % ic;
        const int pl = col / ic;
        d_D[idx] = d_lt_batch[g + static_cast<i64>(pl) * nmu] * d_xo[(i0 + ii) + static_cast<i64>(nocc) * g];
      });
      // 2. Btilde = X_v @ D  (nvirt x ncols)
      thc_gemm_t<T>(dev, 'N', 'N', nvirt, ncols, nmu, static_cast<T>(1), d_xv, nvirt, d_D, nmu, static_cast<T>(0),
                    d_Bt, nvirt);
      // 3. Scale Btilde by f_{i, a}(w_p) = 2 * d / (d^2 + w_p^2)
      parallel_for(dev, static_cast<i64>(nvirt) * ncols, [=] __device__(i64 idx) {
        const int a = static_cast<int>(idx % nvirt);
        const int col = static_cast<int>(idx / nvirt);
        const int ii = col % ic;
        const int pl = col / ic;
        const double d = d_ev[a] - d_eo[i0 + ii];
        const double f = (d > 1.0e-14) ? ((2.0 * d) / (d * d + d_w2[pl])) : 0.0;
        d_Bt[idx] = static_cast<T>(static_cast<double>(d_Bt[idx]) * f);
      });
      // 4. Y = X_v^T @ Btilde  (nmu x ncols), where block pl is Y_pl (nmu x ic) with stride nmu * ic!
      thc_gemm_t<T>(dev, 'T', 'N', nmu, ncols, nvirt, static_cast<T>(1), d_xv, nvirt, d_Bt, nvirt, static_cast<T>(0),
                    d_Y, nmu);
      // 5. Batched accumulate S_pl[g, h] += sum_{ii} X_o[i0 + ii, g] * Y_pl[h, ii]
      //    op_a='T' on X_o[i0:, :] (ic x nmu, lda=nocc, stride_a=0) -> nmu x ic
      //    op_b='T' on Y_pl (nmu x ic, ldb=nmu, stride_b=nmu*ic)    -> ic x nmu
      thc_gemm_batched_t<T>(dev, 'T', 'T', nmu, nmu, ic, static_cast<T>(1), d_xo + i0, nocc, 0, d_Y, nmu,
                            static_cast<i64>(nmu) * ic, i0 == 0 ? static_cast<T>(0) : static_cast<T>(1), d_S, nmu,
                            nmu2, bp);
    }

    // 6. Coalesced 32x32 tiled FP64 reduction (zero per-batch host sync!).
    thc_stage2_accum_s_z_kernel<T><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(nmu, bp, d_z_lr_f64, d_S, d_sc, d_acc);
    LDFT_CUDA(gpuGetLastError());
  }
  return -sp.spin_factor * sum_device_acc(dev, d_acc, kRedBlocks);
}

// Stage 3 (Path A, N_o <= 4): Exact discrete-frequency LR-EX2 Piece 1 in FP64 guaranteeing < 1e-12 Ha
// Theorem 2 1-electron self-correlation cancellation at every N_omega!
inline double thc_stage3_piece1_exact_small_occ(Device& dev, int nmu, const double* d_z_lr,
                                                const ThcSpinInput<double>& sp, const double* omegas,
                                                const double* weights, int nomega) {
  if (!sp.active()) return 0.0;
  const int nocc = sp.nocc;
  const int nvirt = sp.nvirt;
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_om = ar.alloc<double>(nomega);
  double* d_wt = ar.alloc<double>(nomega);
  dev.upload(d_om, omegas, static_cast<std::size_t>(nomega) * sizeof(double));
  dev.upload(d_wt, weights, static_cast<std::size_t>(nomega) * sizeof(double));

  double* d_ci = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
  double* d_ui = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
  double* d_cj = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
  double* d_vij = ar.alloc<double>(nv2);

  const double* d_xo = sp.d_xo;
  const double* d_xv = sp.d_xv;
  const double* d_eo = sp.d_eo;
  const double* d_ev = sp.d_ev;
  double e_p1 = 0.0;

  for (int i = 0; i < nocc; ++i) {
    // C_i[g, a] = X_o[i, g] * X_v[a, g]  (nmu x nvirt col-major)
    parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
      const int g = static_cast<int>(idx % nmu);
      const int a = static_cast<int>(idx / nmu);
      d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
    });
    // U_i = Z_lr @ C_i  (nmu x nvirt)
    thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_z_lr, nmu, d_ci, nmu, 0.0, d_ui, nmu);

    for (int j = i; j < nocc; ++j) {
      const double* cj_ptr = d_ci;
      if (j != i) {
        parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
          const int g = static_cast<int>(idx % nmu);
          const int a = static_cast<int>(idx / nmu);
          d_cj[idx] = d_xo[j + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
        });
        cj_ptr = d_cj;
      }
      // V_ij[a, b] = (i a | j b)_THC = (U_i^T @ C_j)[a, b]
      thc_dgemm(dev, 'T', 'N', nvirt, nvirt, nmu, 1.0, d_ui, nmu, cj_ptr, nmu, 0.0, d_vij, nvirt);
      const double mult = (j == i) ? 1.0 : 2.0;
      const auto s = reduce_sum<1>(dev, nv2, [=] __device__(i64 idx, double* acc) {
        const int a = static_cast<int>(idx % nvirt);
        const int b = static_cast<int>(idx / nvirt);
        const double dia = d_ev[a] - d_eo[i];
        const double djb = d_ev[b] - d_eo[j];
        if (dia <= 1.0e-14 || djb <= 1.0e-14) return;
        const double dia2 = dia * dia;
        const double djb2 = djb * djb;
        double qsum = 0.0;
        for (int m = 0; m < nomega; ++m) {
          const double w2 = d_om[m] * d_om[m];
          const double fa = (2.0 * dia) / (dia2 + w2);
          const double fb = (2.0 * djb) / (djb2 + w2);
          qsum += (d_wt[m] / kTwoPi) * fa * fb;
        }
        acc[0] += qsum * d_vij[a + static_cast<i64>(nvirt) * b] * d_vij[b + static_cast<i64>(nvirt) * a];
      });
      e_p1 += 0.5 * sp.spin_factor * mult * s[0];
    }
  }
  return e_p1;
}

// Helper: ensure virtual orbitals are sorted ascending by energy for exact active-virtual GEMM truncation.
// If sp.h_ev is already non-decreasing (the common case from eigh), returns zero-copy pointers.
template <class T>
struct SortedVirtView {
  const T* d_xv = nullptr;
  const double* d_ev = nullptr;
  std::vector<double> h_ev;
  bool copied = false;

  void init(Device& dev, int nvirt, int nmu, const ThcSpinInput<T>& sp) {
    h_ev.assign(sp.h_ev, sp.h_ev + nvirt);
    bool sorted = true;
    for (int a = 1; a < nvirt; ++a) {
      if (h_ev[a] < h_ev[a - 1]) {
        sorted = false;
        break;
      }
    }
    if (sorted) {
      d_xv = sp.d_xv;
      d_ev = sp.d_ev;
      copied = false;
      return;
    }
    std::vector<int> perm(nvirt);
    for (int a = 0; a < nvirt; ++a) perm[a] = a;
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return sp.h_ev[a] < sp.h_ev[b]; });
    for (int a = 0; a < nvirt; ++a) h_ev[a] = sp.h_ev[perm[a]];
    auto& ar = dev.arena();
    double* ev_s = ar.alloc<double>(nvirt);
    T* xv_s = ar.alloc<T>(static_cast<i64>(nvirt) * nmu);
    dev.upload(ev_s, h_ev.data(), static_cast<std::size_t>(nvirt) * sizeof(double));
    {
      ArenaScope psc(ar);
      int* d_perm = ar.alloc<int>(nvirt);
      dev.upload(d_perm, perm.data(), static_cast<std::size_t>(nvirt) * sizeof(int));
      const T* src_xv = sp.d_xv;
      const i64 nv64 = nvirt;
      parallel_for(dev, nv64 * nmu, [=] __device__(i64 idx) {
        const int a_new = static_cast<int>(idx % nv64);
        const i64 g = idx / nv64;
        xv_s[idx] = src_xv[d_perm[a_new] + nv64 * g];
      });
    }
    d_xv = xv_s;
    d_ev = ev_s;
    copied = true;
  }
};

inline int count_active_virt(const std::vector<double>& h_ev_sorted, double mu_f, double decay_rate, double v_cut) {
  const int nv = static_cast<int>(h_ev_sorted.size());
  if (nv <= 0) return 0;
  if (!(decay_rate > 0.0)) return nv;
  const double de_lim = -std::log(v_cut) / decay_rate;
  int lo = 0, hi = nv;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (h_ev_sorted[mid] - mu_f <= de_lim)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// Stage 3 (Path B, N_o > 4): O(N_tau N_o N_v_act N_mu^2) = O(N^4) 1-occ-explicit virtual-factored LR-EX2 (Piece 1).
// References: Song & Martinez, JCP 144, 174111 (2016); Lee, Lin & Head-Gordon, JCTC 16, 243 (2020).
// Hoists U_i = Z_lr @ C_i (factored via Theta_lr when 2*naux < nmu) ONCE per occupied orbital i, applies exact
// active-virtual energy truncation nv_act(tau_k) + occupied decay screening, and uses coalesced 32x32 tiled
// upper-triangle FP64 accumulation (zero per-(i, k) host syncs, strictly O(N^2) VRAM).
template <class T>
inline double thc_stage3_piece1_laplace(Device& dev, int nmu, int naux_lr, const T* d_theta_lr, const T* d_z_lr,
                                        const ThcSpinInput<T>& sp, const SpaceTimeGrid& st, int rank, int nrank) {
  if (!sp.active() || nmu <= 0) return 0.0;
  constexpr bool single = std::is_same_v<T, float>;
  const int nocc = sp.nocc;
  const int nvirt = sp.nvirt;
  const int ntau = st.ntau_lap;
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  SortedVirtView<T> sv;
  sv.init(dev, nvirt, nmu, sp);
  const double mu_f = sp.mu_f;
  const double v_cut = single ? 1.0e-9 : 1.0e-16;
  const double i_cut = single ? 1.0e-13 : 1.0e-22;

  double de_o_max = sp.h_eo[0] - mu_f;
  for (int i = 1; i < nocc; ++i) de_o_max = std::max(de_o_max, sp.h_eo[i] - mu_f);
  const double de_v_min = sv.h_ev[0] - mu_f;

  std::vector<int> nv_act(ntau, 0);
  int nv_max_act = 0;
  i64 xv_total_elems = 0;
  for (int k = 0; k < ntau; ++k) {
    nv_act[k] = count_active_virt(sv.h_ev, mu_f, st.tau_lap[k], v_cut);
    nv_max_act = std::max(nv_max_act, nv_act[k]);
    xv_total_elems += static_cast<i64>(nv_act[k]) * nmu;
  }
  if (nv_max_act <= 0) return 0.0;

  const bool use_theta = (d_theta_lr != nullptr && naux_lr > 0 && 2 * naux_lr < nmu);
  T* d_tmp_o = ar.alloc<T>(static_cast<i64>(nocc) * nmu);
  T* d_ci = ar.alloc<T>(static_cast<i64>(nmu) * nv_max_act);
  T* d_ui = ar.alloc<T>(static_cast<i64>(nmu) * nv_max_act);
  T* d_mi = use_theta ? ar.alloc<T>(static_cast<i64>(naux_lr) * nv_max_act) : nullptr;
  T* d_ai = ar.alloc<T>(nmu2);
  double* d_acc = ar.alloc_zero<double>(kRedBlocks);

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = single ? (64ULL << 20) : (128ULL << 20);
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);

  // Precompute compact active-virtual X_v(tau_k) buffers ONCE if they fit in <= min(192 MiB, usable/4).
  const std::size_t xv_bytes = static_cast<std::size_t>(xv_total_elems) * sizeof(T);
  const bool cache_xv = (xv_bytes <= std::min<std::size_t>(usable / 4, 192ULL << 20));
  T* d_xv_all = cache_xv ? ar.alloc<T>(std::max<i64>(xv_total_elems, 1)) : nullptr;
  T* d_xv_tmp = cache_xv ? nullptr : ar.alloc<T>(static_cast<i64>(nv_max_act) * nmu);
  std::vector<i64> xv_off(ntau, 0);

  const T* d_xo = sp.d_xo;
  const T* d_xv_s = sv.d_xv;
  const double* d_eo = sp.d_eo;
  const double* d_ev_s = sv.d_ev;

  auto fill_xv_tau = [&](int k, T* dst) {
    const int nvk = nv_act[k];
    if (nvk <= 0) return;
    const double tau_k = st.tau_lap[k];
    const i64 nvk64 = nvk;
    const i64 nv64 = nvirt;
    parallel_for(dev, nvk64 * nmu, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx % nvk64);
      const i64 g = idx / nvk64;
      const double arg_a = -tau_k * (d_ev_s[a] - mu_f);
      const double ea = (arg_a < 50.0) ? exp(arg_a) : exp(50.0);
      dst[idx] = static_cast<T>(static_cast<double>(d_xv_s[a + nv64 * g]) * ea);
    });
  };
  if (cache_xv) {
    i64 off = 0;
    for (int k = 0; k < ntau; ++k) {
      xv_off[k] = off;
      fill_xv_tau(k, d_xv_all + off);
      off += static_cast<i64>(nv_act[k]) * nmu;
    }
  }

  const std::size_t rem_avail = ar.capacity() - ar.used();
  const std::size_t rem_usable = rem_avail > reserve ? (rem_avail - reserve) : (rem_avail / 2);
  const std::size_t go_budget = std::min<std::size_t>(rem_usable * 3 / 5, 1024ULL << 20);
  const std::size_t go_one = std::max<std::size_t>(static_cast<std::size_t>(nmu2) * sizeof(T), 1ULL);
  const int kb_max = std::min(ntau, std::max(1, static_cast<int>(go_budget / go_one)));
  T* d_go_blk = ar.alloc<T>(static_cast<i64>(kb_max) * nmu2);

  for (int k0 = 0; k0 < ntau; k0 += kb_max) {
    const int kc = std::min(kb_max, ntau - k0);
    int nv_blk_max = 0;
    for (int kl = 0; kl < kc; ++kl) {
      const int k = k0 + kl;
      if (nv_act[k] <= 0) continue;
      nv_blk_max = std::max(nv_blk_max, nv_act[k]);
      build_thc_green_real<T>(dev, d_xo, d_eo, nocc, nmu, mu_f, +st.tau_lap[k], d_tmp_o,
                              d_go_blk + static_cast<i64>(kl) * nmu2);
    }
    if (nv_blk_max <= 0) continue;

    for (int i = rank; i < nocc; i += nrank) {
      const double de_i = sp.h_eo[i] - mu_f;
      // Check if any node in [k0, k0 + kc) is non-negligible for occupied orbital i.
      int nv_i_max = 0;
      for (int kl = 0; kl < kc; ++kl) {
        const int k = k0 + kl;
        if (nv_act[k] <= 0) continue;
        const double tau_k = st.tau_lap[k];
        const double bound = std::fabs(st.w_tau[k]) * std::exp(std::min(50.0, tau_k * (de_i + de_o_max - 2.0 * de_v_min)));
        if (bound >= i_cut) nv_i_max = std::max(nv_i_max, nv_act[k]);
      }
      if (nv_i_max <= 0) continue;

      // C_i[g, a] = X_o[i, g] * X_v_s[a, g]  (nmu x nv_i_max)
      parallel_for(dev, static_cast<i64>(nmu) * nv_i_max, [=] __device__(i64 idx) {
        const int g = static_cast<int>(idx % nmu);
        const int a = static_cast<int>(idx / nmu);
        d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv_s[a + static_cast<i64>(nvirt) * g];
      });
      // U_i = Z_lr @ C_i  (nmu x nv_i_max), factored via Theta_lr when 2*naux_lr < nmu!
      if (use_theta) {
        thc_gemm_t<T>(dev, 'N', 'N', naux_lr, nv_i_max, nmu, static_cast<T>(1), d_theta_lr, naux_lr, d_ci, nmu,
                      static_cast<T>(0), d_mi, naux_lr);
        thc_gemm_t<T>(dev, 'T', 'N', nmu, nv_i_max, naux_lr, static_cast<T>(1), d_theta_lr, naux_lr, d_mi, naux_lr,
                      static_cast<T>(0), d_ui, nmu);
      } else {
        thc_gemm_t<T>(dev, 'N', 'N', nmu, nv_i_max, nmu, static_cast<T>(1), d_z_lr, nmu, d_ci, nmu, static_cast<T>(0),
                      d_ui, nmu);
      }

      for (int kl = 0; kl < kc; ++kl) {
        const int k = k0 + kl;
        const int nvk = nv_act[k];
        if (nvk <= 0) continue;
        const double tau_k = st.tau_lap[k];
        const double w_k = st.w_tau[k];
        const double bound = std::fabs(w_k) * std::exp(std::min(50.0, tau_k * (de_i + de_o_max - 2.0 * de_v_min)));
        if (bound < i_cut) continue;
        const double arg_i = tau_k * de_i;
        const double exp_i = (arg_i < 50.0) ? std::exp(arg_i) : std::exp(50.0);
        const T* xv_k = nullptr;
        if (cache_xv) {
          xv_k = d_xv_all + xv_off[k];
        } else {
          fill_xv_tau(k, d_xv_tmp);
          xv_k = d_xv_tmp;
        }
        // A_i(tau_k) = U_i[:, :nvk] @ X_v_tau[:nvk, :]  (nmu x nmu, K = nvk!)
        thc_gemm_t<T>(dev, 'N', 'N', nmu, nmu, nvk, static_cast<T>(1), d_ui, nmu, xv_k, nvk, static_cast<T>(0), d_ai,
                      nmu);
        const T* go_k = d_go_blk + static_cast<i64>(kl) * nmu2;
        const double coef = 0.5 * sp.spin_factor * w_k * exp_i;
        thc_accum_go_a1_a2_real_tiled_kernel<T, T, true, true><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
            nmu, go_k, d_ai, d_ai, coef, d_acc);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  }
  return sum_device_acc(dev, d_acc, kRedBlocks);
}

template <class T>
inline RpaResult thc_lr_rpa_xring_typed(const GtoThc& thc, int nspin, const double* const* h_co, const int* nocc,
                                        const double* const* h_cv, const int* nvirt, const double* const* h_eo,
                                        const double* const* h_ev, const double* spin_f, const GapInfo* gaps,
                                        const double* omegas, const double* weights, int nomega, int xring_kind,
                                        bool exact_small_occ, bool want_free_os, double spin_bound,
                                        const SpaceTimeGrid& st_grid, const RpaDistribution* dist) {
  RpaResult res{};
  Device& dev = thc.dev();
  const int nao = thc.nao();
  const int naux = thc.naux_lr();
  auto& ar = dev.arena();

  ThcSpinInput<T> sp[2];
  const double tb0 = now_sec();
  const bool use_ov = thc.prune_enabled();
  int nmu = thc.nmu();
  const T* d_theta = nullptr;
  const T* d_zlr = nullptr;
  const double* d_zlr64 = nullptr;

  if (use_ov) {
    const OvThcData& ov = thc.build_or_get_ov_thc(nspin, h_co, nocc, h_cv, nvirt, h_eo, h_ev, /*want_full=*/false,
                                                  /*use_f32=*/std::is_same_v<T, float>);
    nmu = ov.nmu;
    for (int s = 0; s < nspin; ++s) {
      sp[s].nocc = nocc[s];
      sp[s].nvirt = nvirt[s];
      sp[s].spin_factor = spin_f[s];
      sp[s].mu_f = gaps[s].mu_f;
      sp[s].h_eo = h_eo[s];
      sp[s].h_ev = h_ev[s];
      if (nocc[s] <= 0 || nvirt[s] <= 0) continue;
      double* d_eo = ar.alloc<double>(nocc[s]);
      double* d_ev = ar.alloc<double>(nvirt[s]);
      dev.upload(d_eo, h_eo[s], static_cast<std::size_t>(nocc[s]) * sizeof(double));
      dev.upload(d_ev, h_ev[s], static_cast<std::size_t>(nvirt[s]) * sizeof(double));
      sp[s].d_eo = d_eo;
      sp[s].d_ev = d_ev;
      if constexpr (std::is_same_v<T, float>) {
        sp[s].d_xo = ov.d_xo_f32[s];
        sp[s].d_xv = ov.d_xv_f32[s];
      } else {
        sp[s].d_xo = ov.d_xo[s];
        sp[s].d_xv = ov.d_xv[s];
      }
    }
    if constexpr (std::is_same_v<T, float>) {
      d_theta = ov.d_theta_lr_f32;
      d_zlr = ov.d_z_lr_f32;
    } else {
      d_theta = ov.d_theta_lr;
      d_zlr = ov.d_z_lr;
    }
    d_zlr64 = ov.d_z_lr;
  } else {
    for (int s = 0; s < nspin; ++s) {
      sp[s].nocc = nocc[s];
      sp[s].nvirt = nvirt[s];
      sp[s].spin_factor = spin_f[s];
      sp[s].mu_f = gaps[s].mu_f;
      sp[s].h_eo = h_eo[s];
      sp[s].h_ev = h_ev[s];
      if (nocc[s] <= 0 || nvirt[s] <= 0) continue;
      double* d_eo = ar.alloc<double>(nocc[s]);
      double* d_ev = ar.alloc<double>(nvirt[s]);
      dev.upload(d_eo, h_eo[s], static_cast<std::size_t>(nocc[s]) * sizeof(double));
      dev.upload(d_ev, h_ev[s], static_cast<std::size_t>(nvirt[s]) * sizeof(double));
      sp[s].d_eo = d_eo;
      sp[s].d_ev = d_ev;

      T* d_xo = ar.alloc<T>(static_cast<i64>(nocc[s]) * nmu);
      T* d_xv = ar.alloc<T>(static_cast<i64>(nvirt[s]) * nmu);
      {
        ArenaScope csc(ar);
        double* d_co = ar.alloc<double>(static_cast<i64>(nao) * nocc[s]);
        double* d_cv = ar.alloc<double>(static_cast<i64>(nao) * nvirt[s]);
        dev.upload(d_co, h_co[s], static_cast<std::size_t>(nao) * nocc[s] * sizeof(double));
        dev.upload(d_cv, h_cv[s], static_cast<std::size_t>(nao) * nvirt[s] * sizeof(double));
        if constexpr (std::is_same_v<T, float>) {
          thc.eval_mo_f32(d_co, nocc[s], d_xo);
          thc.eval_mo_f32(d_cv, nvirt[s], d_xv);
        } else {
          thc.eval_mo(d_co, nocc[s], d_xo);
          thc.eval_mo(d_cv, nvirt[s], d_xv);
        }
      }
      sp[s].d_xo = d_xo;
      sp[s].d_xv = d_xv;
    }
    if constexpr (std::is_same_v<T, float>) {
      d_theta = thc.d_theta_lr_f32();
      d_zlr = thc.d_z_lr_f32();
    } else {
      d_theta = thc.d_theta_lr();
      d_zlr = thc.d_z_lr();
    }
    d_zlr64 = thc.d_z_lr();
  }
  dev.sync();
  res.t_bia = now_sec() - tb0;

  const int nrank = dist ? dist->size : 1;
  std::vector<ThcLowRankFactor<T>> factors(xring_kind > 0 ? nomega : 0);

  if (nrank == 1) {
    const double t0 = now_sec();
    ArenaScope pool_sc(ar);
    ThcFactorPool<T> dpool{};
    if (xring_kind > 0) {
      const std::size_t rem_now = ar.capacity() - ar.used();
      const std::size_t min_ws =
          static_cast<std::size_t>(4LL * nmu * nmu + 2LL * naux * naux) * sizeof(double) + (128ULL << 20);
      if (rem_now > min_ws + (32ULL << 20)) {
        const std::size_t cap_b = std::min<std::size_t>((rem_now - min_ws) / 4, 256ULL << 20);
        const i64 cap_cols =
            static_cast<i64>(cap_b / std::max<std::size_t>(static_cast<std::size_t>(nmu) * sizeof(T), 1));
        if (cap_cols > 0) {
          dpool.base = ar.alloc<T>(cap_cols * nmu);
          dpool.nmu = nmu;
          dpool.cap_cols = cap_cols;
        }
      }
    }
    thc_stage1_freq_slice<T>(dev, naux, nmu, d_theta, sp, nspin, omegas, weights, 0, nomega, xring_kind,
                             exact_small_occ, want_free_os, spin_bound, exact_small_occ ? nullptr : &st_grid,
                             xring_kind > 0 ? &factors : nullptr, dpool.base ? &dpool : nullptr, res);
    if (xring_kind > 0) {
      const double tx0 = now_sec();
      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        res.ec_xring += thc_stage2_piece2_channel<T>(dev, nmu, d_zlr64, sp[s], factors, omegas, weights, 0, 1);
        if constexpr (std::is_same_v<T, double>) {
          if (exact_small_occ) {
            res.ec_xring += thc_stage3_piece1_exact_small_occ(dev, nmu, d_zlr64, sp[s], omegas, weights, nomega);
          } else {
            res.ec_xring +=
                thc_stage3_piece1_laplace<double>(dev, nmu, naux, d_theta, d_zlr64, sp[s], st_grid, 0, 1);
          }
        } else {
          res.ec_xring += thc_stage3_piece1_laplace<T>(dev, nmu, naux, d_theta, d_zlr, sp[s], st_grid, 0, 1);
        }
      }
      res.t_xring += now_sec() - tx0;
    }
    if (dist) {
      dist->compute[0] = now_sec() - t0;
      dist->layout[0] = dev.id();
      dist->layout[1] = 0;
      dist->layout[2] = nomega;
      dist->layout[3] = sizeof(T);
    }
    return res;
  }

  // Multi-GPU path: replicate O(N^2) THC tensors via gpuMemcpyPeerAsync and shard omega_m + modes + i.
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const std::size_t extra_ws =
      std::min<std::size_t>(512ULL << 20,
                            static_cast<std::size_t>(8LL * nmu2 + 4LL * nnaux) * sizeof(double) + (128ULL << 20));
  ThcWorkers<T> pool(dev, sp[0].d_xo, sp[0].d_xv, nspin > 1 ? sp[1].d_xo : nullptr, nspin > 1 ? sp[1].d_xv : nullptr,
                     d_theta, d_zlr, d_zlr64, nullptr, nullptr, nullptr, sp[0].d_eo, sp[0].d_ev,
                     nspin > 1 ? sp[1].d_eo : nullptr, nspin > 1 ? sp[1].d_ev : nullptr, sp[0].h_eo, sp[0].h_ev,
                     nspin > 1 ? sp[1].h_eo : nullptr, nspin > 1 ? sp[1].h_ev : nullptr, nmu, naux, sp[0].nocc,
                     sp[0].nvirt, nspin > 1 ? sp[1].nocc : 0, nspin > 1 ? sp[1].nvirt : 0, 0, dist, extra_ws);

  std::vector<RpaResult> partial(nrank);
  std::vector<double> t_rank(nrank, 0.0);
  auto make_rank_sp = [&](int r, ThcSpinInput<T> out[2]) {
    out[0] = sp[0];
    out[0].d_xo = pool.xoa[r];
    out[0].d_xv = pool.xva[r];
    out[0].d_eo = pool.eoa[r];
    out[0].d_ev = pool.eva[r];
    if (nspin > 1) {
      out[1] = sp[1];
      out[1].d_xo = pool.xob[r];
      out[1].d_xv = pool.xvb[r];
      out[1].d_eo = pool.eob[r];
      out[1].d_ev = pool.evb[r];
    }
  };

  pool.team->run([&](int r) {
    const int first = static_cast<int>(static_cast<i64>(nomega) * r / nrank);
    const int end = static_cast<int>(static_cast<i64>(nomega) * (r + 1) / nrank);
    const double t0 = now_sec();
    ThcSpinInput<T> rsp[2];
    make_rank_sp(r, rsp);
    thc_stage1_freq_slice<T>(pool.dev(r), naux, nmu, pool.theta_lr[r], rsp, nspin, omegas, weights, first, end,
                             xring_kind, exact_small_occ, want_free_os, spin_bound,
                             exact_small_occ ? nullptr : &st_grid, xring_kind > 0 ? &factors : nullptr, nullptr,
                             r == 0 ? res : partial[r]);
    t_rank[r] += now_sec() - t0;
    int* row = dist->layout + 4 * r;
    row[0] = pool.dev(r).id();
    row[1] = first;
    row[2] = end - first;
    row[3] = sizeof(T);
  });

  if (xring_kind > 0) {
    const double tx0 = now_sec();
    pool.team->run([&](int r) {
      const double t0 = now_sec();
      ThcSpinInput<T> rsp[2];
      make_rank_sp(r, rsp);
      RpaResult& out = (r == 0) ? res : partial[r];
      for (int s = 0; s < nspin; ++s) {
        if (!rsp[s].active()) continue;
        out.ec_xring +=
            thc_stage2_piece2_channel<T>(pool.dev(r), nmu, pool.z_lr_f64[r], rsp[s], factors, omegas, weights, r, nrank);
        if constexpr (std::is_same_v<T, double>) {
          if (exact_small_occ) {
            if (r == 0)
              out.ec_xring +=
                  thc_stage3_piece1_exact_small_occ(pool.dev(r), nmu, pool.z_lr_f64[r], rsp[s], omegas, weights, nomega);
          } else {
            out.ec_xring += thc_stage3_piece1_laplace<double>(pool.dev(r), nmu, naux, pool.theta_lr[r],
                                                              pool.z_lr_f64[r], rsp[s], st_grid, r, nrank);
          }
        } else {
          out.ec_xring += thc_stage3_piece1_laplace<T>(pool.dev(r), nmu, naux, pool.theta_lr[r], pool.z_lr[r], rsp[s],
                                                       st_grid, r, nrank);
        }
      }
      t_rank[r] += now_sec() - t0;
    });
    res.t_xring += now_sec() - tx0;
  }

  for (int r = 0; r < nrank; ++r) dist->compute[r] = t_rank[r];
  pool.release_pool();
  for (int r = 1; r < nrank; ++r) {
    res.ec_drpa += partial[r].ec_drpa;
    res.ec_xring += partial[r].ec_xring;
    res.ec_os_mp2 += partial[r].ec_os_mp2;
  }
  return res;
}

inline RpaResult thc_lr_rpa_xring_impl(const GtoThc& thc, int nspin, const double* const* h_co, const int* nocc,
                                       const double* const* h_cv, const int* nvirt, const double* const* h_eo,
                                       const double* const* h_ev, const double* spin_f, const double* omegas,
                                       const double* weights, int nomega, int xring_mode, bool use_f32,
                                       const RpaDistribution* dist) {
  LDFT_REQUIRE(xring_mode >= 0 && xring_mode <= 2, "thc_lr_rpa_xring: unsupported xring_mode " << xring_mode);
  RpaResult res{};
  if (nomega <= 0) return res;
  bool any_act = false;
  int nocc_tot = 0;
  for (int s = 0; s < nspin; ++s) {
    if (nocc[s] > 0 && nvirt[s] > 0) {
      any_act = true;
      nocc_tot += nocc[s];
    }
  }
  if (!any_act) return res;

  Device& dev = thc.dev();
  if (dist) {
    LDFT_REQUIRE(dist->size > 0 && dist->size <= 1024 && dist->gpus && dist->layout && dist->compute,
                 "thc_lr_rpa_xring: invalid RpaDistribution");
    LDFT_REQUIRE(dist->gpus[0] == dev.id(), "thc_lr_rpa_xring: dist root must own GtoThc device");
  }

  // Exact discrete-omega FP64 path for small nocc_tot <= 4 guarantees Theorem 2 1-e cancellation < 1e-12 Ha.
  const bool exact_small_occ = (nocc_tot <= 4);
  const bool single = use_f32 && !exact_small_occ;
  const int xring_kind = xring_mode;
  const bool want_free_os = (nspin == 1 && xring_mode == 0 && spin_f[0] >= 1.5);
  const double spin_bound = (nspin == 1) ? spin_f[0] : 2.0;

  GapInfo gaps[2];
  double dmin_all = 1.0e300, dmax_all = 0.0;
  for (int s = 0; s < nspin; ++s) {
    if (nocc[s] > 0 && nvirt[s] > 0) {
      gaps[s] = analyze_gaps(h_eo[s], nocc[s], h_ev[s], nvirt[s]);
      dmin_all = std::min(dmin_all, gaps[s].dmin);
      dmax_all = std::max(dmax_all, gaps[s].dmax);
    }
  }
  SpaceTimeGrid st_grid;
  if (!exact_small_occ)
    st_grid = build_space_time_grid(dmin_all, dmax_all, omegas, nomega, /*need_sine=*/false, /*high_prec=*/!single);

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  DrainOnError drain{dev};

  return single
             ? thc_lr_rpa_xring_typed<float>(thc, nspin, h_co, nocc, h_cv, nvirt, h_eo, h_ev, spin_f, gaps, omegas,
                                             weights, nomega, xring_kind, exact_small_occ, want_free_os, spin_bound,
                                             st_grid, dist)
             : thc_lr_rpa_xring_typed<double>(thc, nspin, h_co, nocc, h_cv, nvirt, h_eo, h_ev, spin_f, gaps, omegas,
                                              weights, nomega, xring_kind, exact_small_occ, want_free_os, spin_bound,
                                              st_grid, dist);
}

// ============================================================================
// DELIVERABLE 3: Exact Unclipped AO-LS-THC O(N^3) OS-MP2 + O(N^4) 1-Occ-Explicit `sr_cross` SS-MP2-X
// ============================================================================
// Uses exact unclipped Z_sr = Z_full - Z_lr and Z_comb = Z_full + Z_lr (= 2 Z_lr + Z_sr) directly from
// GtoThc::d_z_full() and d_z_lr() so non-local S^-1 tails cancel identically (zero clipping error on
// transition-metal complexes & large molecules, exact < 1e-13 Ha 1-e H-atom cancellation!).
// - Direct terms (OS & same-spin direct): O(N_t N_mu^3) = O(N^3), sync-free 256-block GPU accumulators.
// - Same-spin exchange K(Z_comb, Z_sr): O(N_t N_o N_v N_mu^2) = O(N^4) 1-occ-explicit virtual-factored
//   (Song & Martinez, JCP 144, 174111 (2016); Lee, Lin & Head-Gordon, JCTC 16, 243 (2020)) with
//   U1_i = Z_sr @ C_i and U2_i = Z_comb @ C_i hoisted outside the contour loop and zero per-(i, k) host syncs!

// Direct O(N_t N_mu^3) slice [n0, n1) for `sr_cross` OS-MP2 and same-spin direct terms (sync-free!).
// When SameZ == true, evaluates single-core Tr(P Z P Z) scaled by `sign` (+1 for Z_full, -1 for Z_lr)
// using 1 GEMM per node instead of 2, and optionally skips OS accumulation when exact DF OS-MP2 is used.
template <class T, bool SameZ = false>
inline void thc_sr_cross_direct_slice(Device& dev, int nmu, const T* d_z_sr, const T* d_z_comb,
                                      const ThcSpinInput<T>* sp, int nspin, const Sigma2LaplaceRule& rule, int n0,
                                      int n1, RpaResult& res, double sign = 1.0, bool skip_os = false) {
  if (n0 >= n1 || nmu <= 0) return;
  const int n_real = static_cast<int>(rule.real_nodes.size());
  const bool need_cplx = (n1 > n_real);
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  int max_col = 1;
  for (int s = 0; s < nspin; ++s)
    if (sp[s].active()) max_col = std::max({max_col, sp[s].nocc, sp[s].nvirt});

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const int cmult = need_cplx ? 2 : 1;
  const bool uks_both = (nspin == 2 && sp[0].active() && sp[1].active());
  const bool rks_closed = (nspin == 1 && sp[0].spin_factor >= 1.5);

  T* d_tmp_a = ar.alloc<T>(static_cast<i64>(max_col) * nmu);
  T* d_tmp_b = need_cplx ? ar.alloc<T>(static_cast<i64>(max_col) * nmu) : nullptr;
  T* d_go = ar.alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_gv = ar.alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_P = ar.alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_A0 = ar.alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_B0 = SameZ ? nullptr : ar.alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_A1 = (uks_both && !skip_os) ? ar.alloc<T>(static_cast<i64>(cmult) * nmu2) : nullptr;
  T* d_B1 = (!SameZ && uks_both && !skip_os) ? ar.alloc<T>(static_cast<i64>(cmult) * nmu2) : nullptr;
  double* d_acc_os = ar.alloc_zero<double>(kRedBlocks);
  double* d_acc_ss_d = ar.alloc_zero<double>(kRedBlocks);

  const double tg0 = now_sec();
  for (int idx = n0; idx < n1; ++idx) {
    if (idx < n_real) {
      const auto& rn = rule.real_nodes[idx];
      const double rw = sign * rn.w;
      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        T* A_s = (s == 0 || !d_A1) ? d_A0 : d_A1;
        T* B_s = SameZ ? A_s : ((s == 0 || !d_B1) ? d_B0 : d_B1);
        build_thc_green_real<T>(dev, sp[s].d_xo, sp[s].d_eo, sp[s].nocc, nmu, sp[s].mu_f, +rn.t, d_tmp_a, d_go);
        build_thc_green_real<T>(dev, sp[s].d_xv, sp[s].d_ev, sp[s].nvirt, nmu, sp[s].mu_f, -rn.t, d_tmp_a, d_gv);
        parallel_for(dev, nmu2, [=] __device__(i64 q) { d_P[q] = d_go[q] * d_gv[q]; });
        thc_gemm_t<T>(dev, 'N', 'N', nmu, nmu, nmu, static_cast<T>(1), d_z_sr, nmu, d_P, nmu, static_cast<T>(0), A_s,
                      nmu);
        if constexpr (!SameZ) {
          thc_gemm_t<T>(dev, 'N', 'N', nmu, nmu, nmu, static_cast<T>(1), d_z_comb, nmu, d_P, nmu, static_cast<T>(0),
                        B_s, nmu);
        }

        if (rks_closed) {
          thc_accum_go_a1_a2_real_tiled_kernel<T, T, SameZ, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, A_s, B_s, -rw, d_acc_os);
          LDFT_CUDA(gpuGetLastError());
        } else {
          const double ss_w = (nspin == 1) ? (-0.5 * sp[0].spin_factor * rw) : (-0.5 * rw);
          thc_accum_go_a1_a2_real_tiled_kernel<T, T, SameZ, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, A_s, B_s, ss_w, d_acc_ss_d);
          LDFT_CUDA(gpuGetLastError());
        }
      }
      if (uks_both && !skip_os) {
        if constexpr (SameZ) {
          thc_accum_go_a1_a2_real_tiled_kernel<T, T, false, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, d_A0, d_A1, -rw, d_acc_os);
        } else {
          thc_accum_go_a1_a2_real_tiled_kernel<T, T, false, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, d_A0, d_B1, -0.5 * rw, d_acc_os);
          thc_accum_go_a1_a2_real_tiled_kernel<T, T, false, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, d_B0, d_A1, -0.5 * rw, d_acc_os);
        }
        LDFT_CUDA(gpuGetLastError());
      }
    } else {
      const auto& cp = rule.complex_pairs[idx - n_real];
      const double re_c = sign * cp.re_c;
      const double im_c = sign * cp.im_c;
      T* d_gor = d_go;
      T* d_goi = d_go + nmu2;
      T* d_gvr = d_gv;
      T* d_gvi = d_gv + nmu2;
      T* d_Pr = d_P;
      T* d_Pi = d_P + nmu2;

      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        T* A_s = (s == 0 || !d_A1) ? d_A0 : d_A1;
        T* B_s = SameZ ? A_s : ((s == 0 || !d_B1) ? d_B0 : d_B1);
        T* Ar = A_s;
        T* Ai = A_s + nmu2;
        T* Br = B_s;
        T* Bi = B_s + nmu2;
        build_thc_green_cplx<T>(dev, sp[s].d_xo, sp[s].d_eo, sp[s].nocc, nmu, sp[s].mu_f, +1.0, cp.re_z, cp.im_z,
                                d_tmp_a, d_tmp_b, d_gor, d_goi);
        build_thc_green_cplx<T>(dev, sp[s].d_xv, sp[s].d_ev, sp[s].nvirt, nmu, sp[s].mu_f, -1.0, cp.re_z, cp.im_z,
                                d_tmp_a, d_tmp_b, d_gvr, d_gvi);
        parallel_for(dev, nmu2, [=] __device__(i64 q) {
          const double gor = static_cast<double>(d_gor[q]);
          const double goi = static_cast<double>(d_goi[q]);
          const double gvr = static_cast<double>(d_gvr[q]);
          const double gvi = static_cast<double>(d_gvi[q]);
          d_Pr[q] = static_cast<T>(gor * gvr - goi * gvi);
          d_Pi[q] = static_cast<T>(gor * gvi + goi * gvr);
        });
        thc_gemm_t<T>(dev, 'N', 'N', nmu, 2 * nmu, nmu, static_cast<T>(1), d_z_sr, nmu, d_P, nmu, static_cast<T>(0),
                      A_s, nmu);
        if constexpr (!SameZ) {
          thc_gemm_t<T>(dev, 'N', 'N', nmu, 2 * nmu, nmu, static_cast<T>(1), d_z_comb, nmu, d_P, nmu, static_cast<T>(0),
                        B_s, nmu);
        }

        if (rks_closed) {
          thc_accum_go_a1_a2_cplx_tiled_kernel<T, SameZ, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, nullptr, Ar, Ai, Br, Bi, -re_c, -im_c, d_acc_os);
          LDFT_CUDA(gpuGetLastError());
        } else {
          const double fac = (nspin == 1) ? (-0.5 * sp[0].spin_factor) : -0.5;
          thc_accum_go_a1_a2_cplx_tiled_kernel<T, SameZ, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, nullptr, Ar, Ai, Br, Bi, fac * re_c, fac * im_c, d_acc_ss_d);
          LDFT_CUDA(gpuGetLastError());
        }
      }
      if (uks_both && !skip_os) {
        const T* A0r = d_A0;
        const T* A0i = d_A0 + nmu2;
        const T* A1r = d_A1;
        const T* A1i = d_A1 + nmu2;
        if constexpr (SameZ) {
          thc_accum_go_a1_a2_cplx_tiled_kernel<T, false, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, nullptr, A0r, A0i, A1r, A1i, -re_c, -im_c, d_acc_os);
        } else {
          const T* B0r = d_B0;
          const T* B0i = d_B0 + nmu2;
          const T* B1r = d_B1;
          const T* B1i = d_B1 + nmu2;
          thc_accum_go_a1_a2_cplx_tiled_kernel<T, false, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, nullptr, A0r, A0i, B1r, B1i, -0.5 * re_c, -0.5 * im_c, d_acc_os);
          thc_accum_go_a1_a2_cplx_tiled_kernel<T, false, false><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
              nmu, nullptr, nullptr, B0r, B0i, A1r, A1i, -0.5 * re_c, -0.5 * im_c, d_acc_os);
        }
        LDFT_CUDA(gpuGetLastError());
      }
    }
  }

  if (rks_closed) {
    const double d_val = sum_device_acc(dev, d_acc_os, kRedBlocks);
    if (!skip_os) res.ec_os_mp2 += d_val;
    res.ec_ss_mp2 += d_val;
  } else {
    if (uks_both && !skip_os) res.ec_os_mp2 += sum_device_acc(dev, d_acc_os, kRedBlocks);
    res.ec_ss_mp2 += sum_device_acc(dev, d_acc_ss_d, kRedBlocks);
  }
  res.t_gemm += now_sec() - tg0;
}

template <class T, bool SameZ = false>
inline void thc_sr_ss_x_build_u_occ(Device& dev, int nmu, int nocc, int nv_ld, int nv_use, int i, const T* d_xo,
                                    const T* d_xv, const T* d_z_sr, const T* d_z_comb, int naux, const T* d_theta,
                                    T* d_ci, T* d_mi, T* d_u1, T* d_u2) {
  parallel_for(dev, static_cast<i64>(nmu) * nv_use, [=] __device__(i64 idx) {
    const int g = static_cast<int>(idx % nmu);
    const int a = static_cast<int>(idx / nmu);
    d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nv_ld) * g];
  });
  if constexpr (SameZ) {
    if (d_theta && d_mi && naux > 0 && 2 * naux < nmu) {
      thc_gemm_t<T>(dev, 'N', 'N', naux, nv_use, nmu, static_cast<T>(1), d_theta, naux, d_ci, nmu, static_cast<T>(0),
                    d_mi, naux);
      thc_gemm_t<T>(dev, 'T', 'N', nmu, nv_use, naux, static_cast<T>(1), d_theta, naux, d_mi, naux, static_cast<T>(0),
                    d_u1, nmu);
    } else {
      thc_gemm_t<T>(dev, 'N', 'N', nmu, nv_use, nmu, static_cast<T>(1), d_z_sr, nmu, d_ci, nmu, static_cast<T>(0), d_u1,
                    nmu);
    }
  } else {
    thc_gemm_t<T>(dev, 'N', 'N', nmu, nv_use, nmu, static_cast<T>(1), d_z_sr, nmu, d_ci, nmu, static_cast<T>(0), d_u1,
                  nmu);
    thc_gemm_t<T>(dev, 'N', 'N', nmu, nv_use, nmu, static_cast<T>(1), d_z_comb, nmu, d_ci, nmu, static_cast<T>(0), d_u2,
                  nmu);
  }
}

// Exact 1-occ-explicit virtual-factored O(N_t N_o N_v_act N_mu^2) = O(N^4) `sr_cross` SS-MP2-X exchange
// (SameZ == false: coupled K(Z_comb, Z_sr); SameZ == true: decoupled single-core K(Z, Z) with 1 GEMM/node,
// Theta^T (Theta C_i) factoring when 2*naux < nmu, and SameA=true coalesced 32x32 tiled kernels!).
template <class T, bool SameZ = false>
inline double thc_sr_cross_ss_x_channel(Device& dev, int nmu, const T* d_z_sr, const T* d_z_comb,
                                        const ThcSpinInput<T>& sp, double ss_pref, const Sigma2LaplaceRule& rule,
                                        int rank, int nrank, int naux = 0, const T* d_theta = nullptr) {
  if (!sp.active() || nmu <= 0 || ss_pref == 0.0) return 0.0;
  constexpr bool single = std::is_same_v<T, float>;
  const int nocc = sp.nocc;
  const int nvirt = sp.nvirt;
  const int n_real = static_cast<int>(rule.real_nodes.size());
  const int n_cplx = static_cast<int>(rule.complex_pairs.size());
  if (n_real == 0 && n_cplx == 0) return 0.0;
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const int cmult = (n_cplx > 0) ? 2 : 1;

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  SortedVirtView<T> sv;
  sv.init(dev, nvirt, nmu, sp);
  const double mu_f = sp.mu_f;
  const double v_cut = single ? 1.0e-9 : 1.0e-16;
  const double i_cut = single ? 1.0e-13 : 1.0e-22;

  double de_o_max = sp.h_eo[0] - mu_f;
  for (int i = 1; i < nocc; ++i) de_o_max = std::max(de_o_max, sp.h_eo[i] - mu_f);
  const double de_v_min = sv.h_ev[0] - mu_f;

  std::vector<int> nv_act_r(n_real, 0), nv_act_c(n_cplx, 0);
  int nv_max_act = 0;
  i64 xv_r_elems = 0, xv_c_elems = 0;
  for (int k = 0; k < n_real; ++k) {
    nv_act_r[k] = count_active_virt(sv.h_ev, mu_f, rule.real_nodes[k].t, v_cut);
    nv_max_act = std::max(nv_max_act, nv_act_r[k]);
    xv_r_elems += static_cast<i64>(nv_act_r[k]) * nmu;
  }
  for (int p = 0; p < n_cplx; ++p) {
    nv_act_c[p] = count_active_virt(sv.h_ev, mu_f, rule.complex_pairs[p].re_z, v_cut);
    nv_max_act = std::max(nv_max_act, nv_act_c[p]);
    xv_c_elems += static_cast<i64>(2 * nv_act_c[p]) * nmu;
  }
  if (nv_max_act <= 0) return 0.0;

  const bool use_theta = SameZ && (d_theta != nullptr && naux > 0 && 2 * naux < nmu);
  T* d_tmp_a = ar.alloc<T>(static_cast<i64>(nocc) * nmu);
  T* d_tmp_b = (n_cplx > 0) ? ar.alloc<T>(static_cast<i64>(nocc) * nmu) : nullptr;
  T* d_ci = ar.alloc<T>(static_cast<i64>(nmu) * nv_max_act);
  T* d_mi = use_theta ? ar.alloc<T>(static_cast<i64>(naux) * nv_max_act) : nullptr;
  T* d_u1 = ar.alloc<T>(static_cast<i64>(nmu) * nv_max_act);
  T* d_u2 = SameZ ? nullptr : ar.alloc<T>(static_cast<i64>(nmu) * nv_max_act);
  T* d_a1 = ar.alloc<T>(static_cast<i64>(cmult) * nmu2);
  T* d_a2 = SameZ ? nullptr : ar.alloc<T>(static_cast<i64>(cmult) * nmu2);
  double* d_acc = ar.alloc_zero<double>(kRedBlocks);

  const T* d_xo = sp.d_xo;
  const T* d_xv_s = sv.d_xv;
  const double* d_eo = sp.d_eo;
  const double* d_ev_s = sv.d_ev;

  const std::size_t avail0 = ar.capacity() - ar.used();
  const std::size_t reserve = single ? (64ULL << 20) : (128ULL << 20);
  const std::size_t usable0 = avail0 > reserve ? (avail0 - reserve) : (avail0 / 2);

  const std::size_t xv_tot_bytes = static_cast<std::size_t>(xv_r_elems + xv_c_elems) * sizeof(T);
  const bool cache_xv = (xv_tot_bytes <= std::min<std::size_t>(usable0 / 4, 256ULL << 20));
  T* d_xv_r_all = (cache_xv && xv_r_elems > 0) ? ar.alloc<T>(xv_r_elems) : nullptr;
  T* d_xv_c_all = (cache_xv && xv_c_elems > 0) ? ar.alloc<T>(xv_c_elems) : nullptr;
  T* d_xv_work = cache_xv ? nullptr : ar.alloc<T>(static_cast<i64>(cmult) * nv_max_act * nmu);
  std::vector<i64> xv_r_off(n_real, 0), xv_c_off(n_cplx, 0);

  auto fill_xv_real = [&](int k, T* dst) {
    const int nvk = nv_act_r[k];
    if (nvk <= 0) return;
    const double t_k = rule.real_nodes[k].t;
    const i64 nvk64 = nvk, nv64 = nvirt;
    parallel_for(dev, nvk64 * nmu, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx % nvk64);
      const i64 g = idx / nvk64;
      const double arg_a = -t_k * (d_ev_s[a] - mu_f);
      const double ea = (arg_a < 50.0) ? exp(arg_a) : exp(50.0);
      dst[idx] = static_cast<T>(static_cast<double>(d_xv_s[a + nv64 * g]) * ea);
    });
  };
  auto fill_xv_cplx = [&](int p, T* dst) {
    const int nvp = nv_act_c[p];
    if (nvp <= 0) return;
    const double re_z = rule.complex_pairs[p].re_z;
    const double im_z = rule.complex_pairs[p].im_z;
    const i64 nvp64 = nvp, nv64 = nvirt;
    const i64 nvp_nmu = nvp64 * nmu;
    T* dst_re = dst;
    T* dst_im = dst + nvp_nmu;
    parallel_for(dev, nvp_nmu, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx % nvp64);
      const i64 g = idx / nvp64;
      const double de = d_ev_s[a] - mu_f;
      const double arg_a = -re_z * de;
      const double ea = (arg_a < 50.0) ? exp(arg_a) : exp(50.0);
      const double phi = im_z * de;
      const double xv_e = static_cast<double>(d_xv_s[a + nv64 * g]) * ea;
      dst_re[idx] = static_cast<T>(xv_e * cos(phi));
      dst_im[idx] = static_cast<T>(-xv_e * sin(phi));
    });
  };
  if (cache_xv) {
    i64 off = 0;
    for (int k = 0; k < n_real; ++k) {
      xv_r_off[k] = off;
      if (d_xv_r_all) fill_xv_real(k, d_xv_r_all + off);
      off += static_cast<i64>(nv_act_r[k]) * nmu;
    }
    off = 0;
    for (int p = 0; p < n_cplx; ++p) {
      xv_c_off[p] = off;
      if (d_xv_c_all) fill_xv_cplx(p, d_xv_c_all + off);
      off += static_cast<i64>(2 * nv_act_c[p]) * nmu;
    }
  }

  auto eval_real_range = [&](double de_i, const T* d_go_blk, int k0, int kc) {
    for (int kl = 0; kl < kc; ++kl) {
      const int k = k0 + kl;
      const int nvk = nv_act_r[k];
      if (nvk <= 0) continue;
      const auto& rn = rule.real_nodes[k];
      const double bound =
          std::fabs(rn.w) * std::exp(std::min(50.0, rn.t * (de_i + de_o_max - 2.0 * de_v_min)));
      if (bound < i_cut) continue;
      const double arg_i = rn.t * de_i;
      const double exp_i = (arg_i < 50.0) ? std::exp(arg_i) : std::exp(50.0);
      const T* xv_k = nullptr;
      if (cache_xv) {
        xv_k = d_xv_r_all + xv_r_off[k];
      } else {
        fill_xv_real(k, d_xv_work);
        xv_k = d_xv_work;
      }
      thc_gemm_t<T>(dev, 'N', 'N', nmu, nmu, nvk, static_cast<T>(1), d_u1, nmu, xv_k, nvk, static_cast<T>(0), d_a1,
                    nmu);
      if constexpr (!SameZ) {
        thc_gemm_t<T>(dev, 'N', 'N', nmu, nmu, nvk, static_cast<T>(1), d_u2, nmu, xv_k, nvk, static_cast<T>(0), d_a2,
                      nmu);
      }
      const T* go_k = d_go_blk + static_cast<i64>(kl) * nmu2;
      thc_accum_go_a1_a2_real_tiled_kernel<T, T, SameZ, true><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
          nmu, go_k, d_a1, SameZ ? d_a1 : d_a2, ss_pref * rn.w * exp_i, d_acc);
      LDFT_CUDA(gpuGetLastError());
    }
  };

  auto eval_cplx_range = [&](double de_i, const T* d_go_cplx_blk, int p0, int kp) {
    T* d_a1_re = d_a1;
    T* d_a1_im = d_a1 + nmu2;
    T* d_a2_re = SameZ ? d_a1_re : d_a2;
    T* d_a2_im = SameZ ? d_a1_im : (d_a2 + nmu2);
    for (int pl = 0; pl < kp; ++pl) {
      const int p = p0 + pl;
      const int nvp = nv_act_c[p];
      if (nvp <= 0) continue;
      const auto& cp = rule.complex_pairs[p];
      const double cmag = std::hypot(cp.re_c, cp.im_c);
      const double bound = cmag * std::exp(std::min(50.0, cp.re_z * (de_i + de_o_max - 2.0 * de_v_min)));
      if (bound < i_cut) continue;
      const double arg_i = cp.re_z * de_i;
      const double e_mag = (arg_i < 50.0) ? std::exp(arg_i) : std::exp(50.0);
      const double phi_i = cp.im_z * de_i;
      const double e_re = e_mag * std::cos(phi_i);
      const double e_im = e_mag * std::sin(phi_i);
      const double wc_re = ss_pref * (cp.re_c * e_re - cp.im_c * e_im);
      const double wc_im = ss_pref * (cp.re_c * e_im + cp.im_c * e_re);
      const T* xv_p = nullptr;
      if (cache_xv) {
        xv_p = d_xv_c_all + xv_c_off[p];
      } else {
        fill_xv_cplx(p, d_xv_work);
        xv_p = d_xv_work;
      }
      thc_gemm_t<T>(dev, 'N', 'N', nmu, 2 * nmu, nvp, static_cast<T>(1), d_u1, nmu, xv_p, nvp, static_cast<T>(0), d_a1,
                    nmu);
      if constexpr (!SameZ) {
        thc_gemm_t<T>(dev, 'N', 'N', nmu, 2 * nmu, nvp, static_cast<T>(1), d_u2, nmu, xv_p, nvp, static_cast<T>(0),
                      d_a2, nmu);
      }
      const T* go_re = d_go_cplx_blk + static_cast<i64>(2 * pl) * nmu2;
      const T* go_im = go_re + nmu2;
      thc_accum_go_a1_a2_cplx_tiled_kernel<T, SameZ, true><<<kRedBlocks, kRedThreads, 0, dev.stream()>>>(
          nmu, go_re, go_im, d_a1_re, d_a1_im, d_a2_re, d_a2_im, wc_re, wc_im, d_acc);
      LDFT_CUDA(gpuGetLastError());
    }
  };

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);
  const std::size_t go_budget = std::min<std::size_t>(usable * 3 / 5, 1024ULL << 20);
  const std::size_t go_one = std::max<std::size_t>(static_cast<std::size_t>(nmu2) * sizeof(T), 1ULL);
  const int tot_go_mats = n_real + 2 * n_cplx;
  const bool all_go_fit = (static_cast<std::size_t>(tot_go_mats) * go_one <= go_budget);

  if (all_go_fit) {
    T* d_go_real = (n_real > 0) ? ar.alloc<T>(static_cast<i64>(n_real) * nmu2) : nullptr;
    T* d_go_cplx = (n_cplx > 0) ? ar.alloc<T>(static_cast<i64>(2 * n_cplx) * nmu2) : nullptr;
    for (int k = 0; k < n_real; ++k) {
      if (nv_act_r[k] <= 0) continue;
      build_thc_green_real<T>(dev, d_xo, d_eo, nocc, nmu, mu_f, +rule.real_nodes[k].t, d_tmp_a,
                              d_go_real + static_cast<i64>(k) * nmu2);
    }
    for (int p = 0; p < n_cplx; ++p) {
      if (nv_act_c[p] <= 0) continue;
      const auto& cp = rule.complex_pairs[p];
      T* go_re = d_go_cplx + static_cast<i64>(2 * p) * nmu2;
      T* go_im = go_re + nmu2;
      build_thc_green_cplx<T>(dev, d_xo, d_eo, nocc, nmu, mu_f, +1.0, cp.re_z, cp.im_z, d_tmp_a, d_tmp_b, go_re, go_im);
    }
    for (int i = rank; i < nocc; i += nrank) {
      const double de_i = sp.h_eo[i] - mu_f;
      int nv_i_max = 0;
      for (int k = 0; k < n_real; ++k) {
        if (nv_act_r[k] <= 0) continue;
        const auto& rn = rule.real_nodes[k];
        if (std::fabs(rn.w) * std::exp(std::min(50.0, rn.t * (de_i + de_o_max - 2.0 * de_v_min))) >= i_cut)
          nv_i_max = std::max(nv_i_max, nv_act_r[k]);
      }
      for (int p = 0; p < n_cplx; ++p) {
        if (nv_act_c[p] <= 0) continue;
        const auto& cp = rule.complex_pairs[p];
        if (std::hypot(cp.re_c, cp.im_c) * std::exp(std::min(50.0, cp.re_z * (de_i + de_o_max - 2.0 * de_v_min))) >=
            i_cut)
          nv_i_max = std::max(nv_i_max, nv_act_c[p]);
      }
      if (nv_i_max <= 0) continue;
      thc_sr_ss_x_build_u_occ<T, SameZ>(dev, nmu, nocc, nvirt, nv_i_max, i, d_xo, d_xv_s, d_z_sr, d_z_comb, naux,
                                        d_theta, d_ci, d_mi, d_u1, d_u2);
      if (n_real > 0) eval_real_range(de_i, d_go_real, 0, n_real);
      if (n_cplx > 0) eval_cplx_range(de_i, d_go_cplx, 0, n_cplx);
    }
  } else {
    const int kb_max = std::max(1, static_cast<int>(go_budget / go_one));
    if (n_real > 0) {
      ArenaScope rsc(ar);
      const int kb = std::min(n_real, kb_max);
      T* d_go_blk = ar.alloc<T>(static_cast<i64>(kb) * nmu2);
      for (int k0 = 0; k0 < n_real; k0 += kb) {
        const int kc = std::min(kb, n_real - k0);
        for (int kl = 0; kl < kc; ++kl) {
          if (nv_act_r[k0 + kl] <= 0) continue;
          build_thc_green_real<T>(dev, d_xo, d_eo, nocc, nmu, mu_f, +rule.real_nodes[k0 + kl].t, d_tmp_a,
                                  d_go_blk + static_cast<i64>(kl) * nmu2);
        }
        for (int i = rank; i < nocc; i += nrank) {
          const double de_i = sp.h_eo[i] - mu_f;
          int nv_i_max = 0;
          for (int kl = 0; kl < kc; ++kl) {
            const int k = k0 + kl;
            if (nv_act_r[k] <= 0) continue;
            const auto& rn = rule.real_nodes[k];
            if (std::fabs(rn.w) * std::exp(std::min(50.0, rn.t * (de_i + de_o_max - 2.0 * de_v_min))) >= i_cut)
              nv_i_max = std::max(nv_i_max, nv_act_r[k]);
          }
          if (nv_i_max <= 0) continue;
          thc_sr_ss_x_build_u_occ<T, SameZ>(dev, nmu, nocc, nvirt, nv_i_max, i, d_xo, d_xv_s, d_z_sr, d_z_comb, naux,
                                            d_theta, d_ci, d_mi, d_u1, d_u2);
          eval_real_range(de_i, d_go_blk, k0, kc);
        }
      }
    }
    if (n_cplx > 0) {
      ArenaScope csc(ar);
      const int kp_max = std::min(n_cplx, std::max(1, kb_max / 2));
      T* d_go_cplx_blk = ar.alloc<T>(static_cast<i64>(2 * kp_max) * nmu2);
      for (int p0 = 0; p0 < n_cplx; p0 += kp_max) {
        const int kp = std::min(kp_max, n_cplx - p0);
        for (int pl = 0; pl < kp; ++pl) {
          if (nv_act_c[p0 + pl] <= 0) continue;
          const auto& cp = rule.complex_pairs[p0 + pl];
          T* go_re = d_go_cplx_blk + static_cast<i64>(2 * pl) * nmu2;
          T* go_im = go_re + nmu2;
          build_thc_green_cplx<T>(dev, d_xo, d_eo, nocc, nmu, mu_f, +1.0, cp.re_z, cp.im_z, d_tmp_a, d_tmp_b, go_re,
                                  go_im);
        }
        for (int i = rank; i < nocc; i += nrank) {
          const double de_i = sp.h_eo[i] - mu_f;
          int nv_i_max = 0;
          for (int pl = 0; pl < kp; ++pl) {
            const int p = p0 + pl;
            if (nv_act_c[p] <= 0) continue;
            const auto& cp = rule.complex_pairs[p];
            if (std::hypot(cp.re_c, cp.im_c) *
                    std::exp(std::min(50.0, cp.re_z * (de_i + de_o_max - 2.0 * de_v_min))) >=
                i_cut)
              nv_i_max = std::max(nv_i_max, nv_act_c[p]);
          }
          if (nv_i_max <= 0) continue;
          thc_sr_ss_x_build_u_occ<T, SameZ>(dev, nmu, nocc, nvirt, nv_i_max, i, d_xo, d_xv_s, d_z_sr, d_z_comb, naux,
                                            d_theta, d_ci, d_mi, d_u1, d_u2);
          eval_cplx_range(de_i, d_go_cplx_blk, p0, kp);
        }
      }
    }
  }
  return sum_device_acc(dev, d_acc, kRedBlocks);
}

// Helper: evaluate one decoupled OV-BOMP-THC MP2 core (either full with sign=+1 or lr with sign=-1).
// Uses exact identity K(Z_full + Z_lr, Z_full - Z_lr) = K(Z_full, Z_full) - K(Z_lr, Z_lr) (exact 1-e H
// cancellation on EACH grid independently!) with 1 GEMM per node, Theta^T(Theta C_i) factoring, and SameA=true!
template <class T>
inline void thc_sr_eval_single_ov(Device& dev, const OvThcData& ov, int naux, const T* d_theta, const T* d_z,
                                  int nspin, const int* nocc, const int* nvirt, const double* const* h_eo,
                                  const double* const* h_ev, const double* spin_f, const GapInfo* gaps,
                                  const Sigma2LaplaceRule& rule, double sign, bool skip_os, double ss_pref_ch,
                                  const RpaDistribution* dist, RpaResult& res) {
  const int nmu = ov.nmu;
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const int n_tot = static_cast<int>(rule.num_contractions());
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  ThcSpinInput<T> sp[2];
  for (int s = 0; s < nspin; ++s) {
    sp[s].nocc = nocc[s];
    sp[s].nvirt = nvirt[s];
    sp[s].spin_factor = spin_f[s];
    sp[s].mu_f = gaps[s].mu_f;
    sp[s].h_eo = h_eo[s];
    sp[s].h_ev = h_ev[s];
    if (nocc[s] <= 0 || nvirt[s] <= 0) continue;
    double* d_eo = ar.alloc<double>(nocc[s]);
    double* d_ev = ar.alloc<double>(nvirt[s]);
    dev.upload(d_eo, h_eo[s], static_cast<std::size_t>(nocc[s]) * sizeof(double));
    dev.upload(d_ev, h_ev[s], static_cast<std::size_t>(nvirt[s]) * sizeof(double));
    sp[s].d_eo = d_eo;
    sp[s].d_ev = d_ev;
    if constexpr (std::is_same_v<T, float>) {
      sp[s].d_xo = ov.d_xo_f32[s];
      sp[s].d_xv = ov.d_xv_f32[s];
    } else {
      sp[s].d_xo = ov.d_xo[s];
      sp[s].d_xv = ov.d_xv[s];
    }
  }

  const int nrank = dist ? dist->size : 1;
  if (nrank == 1) {
    const double t0 = now_sec();
    thc_sr_cross_direct_slice<T, true>(dev, nmu, d_z, nullptr, sp, nspin, rule, 0, n_tot, res, sign, skip_os);
    const double tx0 = now_sec();
    for (int s = 0; s < nspin; ++s) {
      if (!sp[s].active()) continue;
      res.ec_ss_mp2 += thc_sr_cross_ss_x_channel<T, true>(dev, nmu, d_z, nullptr, sp[s], sign * ss_pref_ch, rule, 0, 1,
                                                          naux, d_theta);
    }
    res.t_xring += now_sec() - tx0;
    if (dist) {
      dist->compute[0] += now_sec() - t0;
      dist->layout[0] = dev.id();
      dist->layout[1] = 0;
      dist->layout[2] = n_tot;
      dist->layout[3] = sizeof(T);
    }
    return;
  }

  const int cmult = rule.complex_pairs.empty() ? 1 : 2;
  const std::size_t extra_ws =
      std::min<std::size_t>(512ULL << 20, static_cast<std::size_t>(8 * cmult) * nmu2 * sizeof(T) + (192ULL << 20));
  ThcWorkers<T> pool(dev, sp[0].d_xo, sp[0].d_xv, nspin > 1 ? sp[1].d_xo : nullptr, nspin > 1 ? sp[1].d_xv : nullptr,
                     d_theta, nullptr, nullptr, d_z, nullptr, nullptr, sp[0].d_eo, sp[0].d_ev,
                     nspin > 1 ? sp[1].d_eo : nullptr, nspin > 1 ? sp[1].d_ev : nullptr, sp[0].h_eo, sp[0].h_ev,
                     nspin > 1 ? sp[1].h_eo : nullptr, nspin > 1 ? sp[1].h_ev : nullptr, nmu, naux, sp[0].nocc,
                     sp[0].nvirt, nspin > 1 ? sp[1].nocc : 0, nspin > 1 ? sp[1].nvirt : 0, 0, dist, extra_ws);
  std::vector<RpaResult> partial(nrank);
  pool.team->run([&](int r) {
    const int n0 = static_cast<int>(static_cast<i64>(n_tot) * r / nrank);
    const int n1 = static_cast<int>(static_cast<i64>(n_tot) * (r + 1) / nrank);
    const double t0 = now_sec();
    ThcSpinInput<T> rsp[2];
    rsp[0] = sp[0];
    rsp[0].d_xo = pool.xoa[r];
    rsp[0].d_xv = pool.xva[r];
    rsp[0].d_eo = pool.eoa[r];
    rsp[0].d_ev = pool.eva[r];
    if (nspin > 1) {
      rsp[1] = sp[1];
      rsp[1].d_xo = pool.xob[r];
      rsp[1].d_xv = pool.xvb[r];
      rsp[1].d_eo = pool.eob[r];
      rsp[1].d_ev = pool.evb[r];
    }
    RpaResult& out = (r == 0) ? res : partial[r];
    thc_sr_cross_direct_slice<T, true>(pool.dev(r), nmu, pool.z_sr[r], nullptr, rsp, nspin, rule, n0, n1, out, sign,
                                       skip_os);
    for (int s = 0; s < nspin; ++s) {
      if (!rsp[s].active()) continue;
      out.ec_ss_mp2 += thc_sr_cross_ss_x_channel<T, true>(pool.dev(r), nmu, pool.z_sr[r], nullptr, rsp[s],
                                                          sign * ss_pref_ch, rule, r, nrank, naux, pool.theta_lr[r]);
    }
    dist->compute[r] += now_sec() - t0;
    int* row = dist->layout + 4 * r;
    row[0] = pool.dev(r).id();
    row[1] = n0;
    row[2] = n1 - n0;
    row[3] = sizeof(T);
  });
  pool.release_pool();
  for (int r = 1; r < nrank; ++r) {
    res.ec_os_mp2 += partial[r].ec_os_mp2;
    res.ec_ss_mp2 += partial[r].ec_ss_mp2;
  }
}

template <class T>
inline RpaResult thc_sr_cross_mp2_typed(const GtoThc& thc, int nspin, const double* const* h_co, const int* nocc,
                                        const double* const* h_cv, const int* nvirt, const double* const* h_eo,
                                        const double* const* h_ev, const double* spin_f, const GapInfo* gaps,
                                        const Sigma2LaplaceRule& rule, bool allow_zero_gap,
                                        const RpaDistribution* dist) {
  RpaResult res{};
  Device& dev = thc.dev();
  const int nao = thc.nao();
  const int n_tot = static_cast<int>(rule.num_contractions());
  auto& ar = dev.arena();
  constexpr bool single = std::is_same_v<T, float>;

  const double ss_pref_ch =
      (nspin == 1) ? ((spin_f[0] >= 1.5) ? 1.0 : (0.5 * spin_f[0])) : 0.5;

  if (thc.prune_enabled()) {
    const bool rks_closed = (nspin == 1 && spin_f[0] >= 1.5 && nocc[0] > 0 && nvirt[0] > 0);
    const bool uks_both = (nspin == 2 && nocc[0] > 0 && nvirt[0] > 0 && nocc[1] > 0 && nvirt[1] > 0);
    const double naux_f = static_cast<double>(thc.naux_full());
    const double naux_l = static_cast<double>(thc.naux_lr());
    const double k_est = std::min(static_cast<double>(thc.nmu()), 1.45 * naux_f);
    double no_nv_max = 0.0;
    for (int s = 0; s < nspin; ++s) no_nv_max = std::max(no_nv_max, static_cast<double>(nocc[s]) * nvirt[s]);
    // Exact O(N^4) DF OS-MP2 (with O(N^2) chunked VRAM fallback) eliminates 100% of THC dOS error across
    // the entire molecular regime (nao <= ~1800), seamlessly switching to O(N^3) THC OS-MP2 for giant systems.
    const bool use_df_os = (rks_closed || uks_both) &&
                           (no_nv_max * (naux_f * naux_f + naux_l * naux_l) <= 16.0 * k_est * k_est * k_est);
    if (dist) {
      for (int r = 0; r < dist->size; ++r) dist->compute[r] = 0.0;
    }

    if (use_df_os) {
      const double tos0 = now_sec();
      if (rks_closed) {
        const double e_os_full = df_sigma2_os_mp2_with_rule(*thc.df_full(), h_co[0], nocc[0], h_cv[0], nvirt[0],
                                                            h_eo[0], h_ev[0], gaps[0], rule, allow_zero_gap, single,
                                                            nullptr);
        const double e_os_lr = df_sigma2_os_mp2_with_rule(thc.df_lr(), h_co[0], nocc[0], h_cv[0], nvirt[0], h_eo[0],
                                                          h_ev[0], gaps[0], rule, allow_zero_gap, single, nullptr);
        res.ec_os_mp2 = e_os_full - e_os_lr;
      } else {
        const double e_os_full = df_sigma2_os_mp2_uks_with_rule(
            *thc.df_full(), h_co[0], nocc[0], h_cv[0], nvirt[0], h_eo[0], h_ev[0], gaps[0], h_co[1], nocc[1], h_cv[1],
            nvirt[1], h_eo[1], h_ev[1], gaps[1], rule, allow_zero_gap, single, nullptr);
        const double e_os_lr = df_sigma2_os_mp2_uks_with_rule(
            thc.df_lr(), h_co[0], nocc[0], h_cv[0], nvirt[0], h_eo[0], h_ev[0], gaps[0], h_co[1], nocc[1], h_cv[1],
            nvirt[1], h_eo[1], h_ev[1], gaps[1], rule, allow_zero_gap, single, nullptr);
        res.ec_os_mp2 = e_os_full - e_os_lr;
      }
      res.t_gemm += now_sec() - tos0;
    }

    const double tb0 = now_sec();
    const OvThcData& ov_full =
        thc.build_or_get_ov_thc(nspin, h_co, nocc, h_cv, nvirt, h_eo, h_ev, /*want_full=*/true, /*use_f32=*/single);
    const OvThcData& ov_lr =
        thc.build_or_get_ov_thc(nspin, h_co, nocc, h_cv, nvirt, h_eo, h_ev, /*want_full=*/false, /*use_f32=*/single);
    dev.sync();
    res.t_bia = now_sec() - tb0;

    const T* d_th_full = nullptr;
    const T* d_z_full = nullptr;
    const T* d_th_lr = nullptr;
    const T* d_z_lr = nullptr;
    if constexpr (single) {
      d_th_full = ov_full.d_theta_full_f32;
      d_z_full = ov_full.d_z_full_f32;
      d_th_lr = ov_lr.d_theta_lr_f32;
      d_z_lr = ov_lr.d_z_lr_f32;
    } else {
      d_th_full = ov_full.d_theta_full;
      d_z_full = ov_full.d_z_full;
      d_th_lr = ov_lr.d_theta_lr;
      d_z_lr = ov_lr.d_z_lr;
    }

    thc_sr_eval_single_ov<T>(dev, ov_full, ov_full.naux_full, d_th_full, d_z_full, nspin, nocc, nvirt, h_eo, h_ev,
                             spin_f, gaps, rule, +1.0, use_df_os, ss_pref_ch, dist, res);
    thc_sr_eval_single_ov<T>(dev, ov_lr, ov_lr.naux_lr, d_th_lr, d_z_lr, nspin, nocc, nvirt, h_eo, h_ev, spin_f, gaps,
                             rule, -1.0, use_df_os, ss_pref_ch, dist, res);
    return res;
  }

  // Smooth fixed AO-grid coupled Z_sr = Z_full - Z_lr and Z_comb = Z_full + Z_lr (LOUPDFT_THC_PRUNE=0 / build_mag).
  const int nmu = thc.nmu();
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  ThcSpinInput<T> sp[2];
  const double tb0 = now_sec();
  for (int s = 0; s < nspin; ++s) {
    sp[s].nocc = nocc[s];
    sp[s].nvirt = nvirt[s];
    sp[s].spin_factor = spin_f[s];
    sp[s].mu_f = gaps[s].mu_f;
    sp[s].h_eo = h_eo[s];
    sp[s].h_ev = h_ev[s];
    if (nocc[s] <= 0 || nvirt[s] <= 0) continue;
    double* d_eo = ar.alloc<double>(nocc[s]);
    double* d_ev = ar.alloc<double>(nvirt[s]);
    dev.upload(d_eo, h_eo[s], static_cast<std::size_t>(nocc[s]) * sizeof(double));
    dev.upload(d_ev, h_ev[s], static_cast<std::size_t>(nvirt[s]) * sizeof(double));
    sp[s].d_eo = d_eo;
    sp[s].d_ev = d_ev;

    T* d_xo = ar.alloc<T>(static_cast<i64>(nocc[s]) * nmu);
    T* d_xv = ar.alloc<T>(static_cast<i64>(nvirt[s]) * nmu);
    {
      ArenaScope csc(ar);
      double* d_co = ar.alloc<double>(static_cast<i64>(nao) * nocc[s]);
      double* d_cv = ar.alloc<double>(static_cast<i64>(nao) * nvirt[s]);
      dev.upload(d_co, h_co[s], static_cast<std::size_t>(nao) * nocc[s] * sizeof(double));
      dev.upload(d_cv, h_cv[s], static_cast<std::size_t>(nao) * nvirt[s] * sizeof(double));
      if constexpr (single) {
        thc.eval_mo_f32(d_co, nocc[s], d_xo);
        thc.eval_mo_f32(d_cv, nvirt[s], d_xv);
      } else {
        thc.eval_mo(d_co, nocc[s], d_xo);
        thc.eval_mo(d_cv, nvirt[s], d_xv);
      }
    }
    sp[s].d_xo = d_xo;
    sp[s].d_xv = d_xv;
  }

  T* d_z_sr = ar.alloc<T>(nmu2);
  T* d_z_comb = ar.alloc<T>(nmu2);
  const double* d_zfull_src = thc.d_z_full();
  const double* d_zlr_src = thc.d_z_lr();
  parallel_for(dev, nmu2, [=] __device__(i64 idx) {
    const double zf = d_zfull_src[idx];
    const double zl = d_zlr_src[idx];
    d_z_sr[idx] = static_cast<T>(zf - zl);
    d_z_comb[idx] = static_cast<T>(zf + zl);
  });
  dev.sync();
  res.t_bia = now_sec() - tb0;

  const int nrank = dist ? dist->size : 1;
  if (nrank == 1) {
    const double t0 = now_sec();
    thc_sr_cross_direct_slice<T, false>(dev, nmu, d_z_sr, d_z_comb, sp, nspin, rule, 0, n_tot, res);
    const double tx0 = now_sec();
    for (int s = 0; s < nspin; ++s) {
      if (!sp[s].active()) continue;
      res.ec_ss_mp2 += thc_sr_cross_ss_x_channel<T, false>(dev, nmu, d_z_sr, d_z_comb, sp[s], ss_pref_ch, rule, 0, 1);
    }
    res.t_xring += now_sec() - tx0;
    if (dist) {
      dist->compute[0] = now_sec() - t0;
      dist->layout[0] = dev.id();
      dist->layout[1] = 0;
      dist->layout[2] = n_tot;
      dist->layout[3] = sizeof(T);
    }
    return res;
  }

  const int cmult = rule.complex_pairs.empty() ? 1 : 2;
  const std::size_t extra_ws =
      std::min<std::size_t>(512ULL << 20, static_cast<std::size_t>(12 * cmult) * nmu2 * sizeof(T) + (192ULL << 20));
  ThcWorkers<T> pool(dev, sp[0].d_xo, sp[0].d_xv, nspin > 1 ? sp[1].d_xo : nullptr, nspin > 1 ? sp[1].d_xv : nullptr,
                     nullptr, nullptr, nullptr, d_z_sr, d_z_comb, nullptr, sp[0].d_eo, sp[0].d_ev,
                     nspin > 1 ? sp[1].d_eo : nullptr, nspin > 1 ? sp[1].d_ev : nullptr, sp[0].h_eo, sp[0].h_ev,
                     nspin > 1 ? sp[1].h_eo : nullptr, nspin > 1 ? sp[1].h_ev : nullptr, nmu, 0, sp[0].nocc,
                     sp[0].nvirt, nspin > 1 ? sp[1].nocc : 0, nspin > 1 ? sp[1].nvirt : 0, 0, dist, extra_ws);
  std::vector<RpaResult> partial(nrank);
  pool.team->run([&](int r) {
    const int n0 = static_cast<int>(static_cast<i64>(n_tot) * r / nrank);
    const int n1 = static_cast<int>(static_cast<i64>(n_tot) * (r + 1) / nrank);
    const double t0 = now_sec();
    ThcSpinInput<T> rsp[2];
    rsp[0] = sp[0];
    rsp[0].d_xo = pool.xoa[r];
    rsp[0].d_xv = pool.xva[r];
    rsp[0].d_eo = pool.eoa[r];
    rsp[0].d_ev = pool.eva[r];
    if (nspin > 1) {
      rsp[1] = sp[1];
      rsp[1].d_xo = pool.xob[r];
      rsp[1].d_xv = pool.xvb[r];
      rsp[1].d_eo = pool.eob[r];
      rsp[1].d_ev = pool.evb[r];
    }
    RpaResult& out = (r == 0) ? res : partial[r];
    thc_sr_cross_direct_slice<T, false>(pool.dev(r), nmu, pool.z_sr[r], pool.z_comb[r], rsp, nspin, rule, n0, n1, out);
    for (int s = 0; s < nspin; ++s) {
      if (!rsp[s].active()) continue;
      out.ec_ss_mp2 += thc_sr_cross_ss_x_channel<T, false>(pool.dev(r), nmu, pool.z_sr[r], pool.z_comb[r], rsp[s],
                                                           ss_pref_ch, rule, r, nrank);
    }
    dist->compute[r] = now_sec() - t0;
    int* row = dist->layout + 4 * r;
    row[0] = pool.dev(r).id();
    row[1] = n0;
    row[2] = n1 - n0;
    row[3] = sizeof(T);
  });
  pool.release_pool();
  for (int r = 1; r < nrank; ++r) {
    res.ec_os_mp2 += partial[r].ec_os_mp2;
    res.ec_ss_mp2 += partial[r].ec_ss_mp2;
  }
  return res;
}

inline RpaResult thc_sr_cross_mp2_impl(const GtoThc& thc, int nspin, const double* const* h_co, const int* nocc,
                                       const double* const* h_cv, const int* nvirt, const double* const* h_eo,
                                       const double* const* h_ev, const double* spin_f, RpaReg reg, bool use_f32,
                                       const RpaDistribution* dist) {
  RpaResult res{};
  LDFT_REQUIRE(thc.has_full_df(),
               "thc_sr_cross_mp2: GtoThc must be constructed with df_full");

  bool any_act = false;
  int nocc_tot = 0;
  for (int s = 0; s < nspin; ++s) {
    if (nocc[s] > 0 && nvirt[s] > 0) {
      any_act = true;
      nocc_tot += nocc[s];
    }
  }
  if (!any_act) return res;

  Device& dev = thc.dev();

  GapInfo gaps[2];
  double dmin_all = 1.0e300, dmax_all = 0.0;
  for (int s = 0; s < nspin; ++s) {
    if (nocc[s] > 0 && nvirt[s] > 0) {
      gaps[s] = analyze_gaps(h_eo[s], nocc[s], h_ev[s], nvirt[s]);
      dmin_all = std::min(dmin_all, gaps[s].dmin);
      dmax_all = std::max(dmax_all, gaps[s].dmax);
    }
  }
  // Use FP64 on tiny 1-4 occ systems (e.g. 1-e H / He) so E_SS == 0 holds to machine precision!
  const bool single = use_f32 && (nocc_tot > 4);
  const bool allow_zero_gap = (reg.kind != 0 && reg.param > 0.0);
  const Sigma2LaplaceRule rule = build_mp2_laplace_rule(reg, dmin_all, dmax_all, /*high_prec=*/!single);
  const int n_tot = static_cast<int>(rule.num_contractions());
  if (dist) {
    LDFT_REQUIRE(dist->size > 0 && dist->size <= std::max(1, n_tot) && dist->gpus && dist->layout && dist->compute,
                 "thc_sr_cross_mp2: invalid RpaDistribution");
    LDFT_REQUIRE(dist->gpus[0] == dev.id(), "thc_sr_cross_mp2: dist root must own GtoThc device");
  }

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  DrainOnError drain{dev};

  return single ? thc_sr_cross_mp2_typed<float>(thc, nspin, h_co, nocc, h_cv, nvirt, h_eo, h_ev, spin_f, gaps, rule,
                                                allow_zero_gap, dist)
                : thc_sr_cross_mp2_typed<double>(thc, nspin, h_co, nocc, h_cv, nvirt, h_eo, h_ev, spin_f, gaps, rule,
                                                 allow_zero_gap, dist);
}

}  // namespace thc_detail

// ============================================================================
// Public Deliverable 2 & 3 Entry Points
// ============================================================================

RpaResult thc_lr_rpa_xring(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt,
                           const double* eps_o, const double* eps_v, const double* omegas, const double* weights,
                           int nomega, double spin_factor, int xring_mode, bool use_f32,
                           const RpaDistribution* dist) {
  const double* h_co[1] = {co};
  const double* h_cv[1] = {cv};
  const double* h_eo[1] = {eps_o};
  const double* h_ev[1] = {eps_v};
  const int no[1] = {nocc};
  const int nv[1] = {nvirt};
  const double sf[1] = {spin_factor};
  return thc_detail::thc_lr_rpa_xring_impl(thc, 1, h_co, no, h_cv, nv, h_eo, h_ev, sf, omegas, weights, nomega,
                                           xring_mode, use_f32, dist);
}

RpaResult thc_lr_rpa_xring_uks(const GtoThc& thc, const double* co_a, int nocca, const double* cv_a, int nvirta,
                               const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                               const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                               const double* omegas, const double* weights, int nomega, int xring_mode, bool use_f32,
                               const RpaDistribution* dist) {
  const double* h_co[2] = {co_a, co_b};
  const double* h_cv[2] = {cv_a, cv_b};
  const double* h_eo[2] = {eps_oa, eps_ob};
  const double* h_ev[2] = {eps_va, eps_vb};
  const int no[2] = {nocca, noccb};
  const int nv[2] = {nvirta, nvirtb};
  const double sf[2] = {1.0, 1.0};
  return thc_detail::thc_lr_rpa_xring_impl(thc, 2, h_co, no, h_cv, nv, h_eo, h_ev, sf, omegas, weights, nomega,
                                           xring_mode, use_f32, dist);
}

RpaResult thc_sr_cross_mp2(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt,
                           const double* eps_o, const double* eps_v, RpaReg reg, double spin_factor, bool use_f32,
                           const RpaDistribution* dist) {
  const double* h_co[1] = {co};
  const double* h_cv[1] = {cv};
  const double* h_eo[1] = {eps_o};
  const double* h_ev[1] = {eps_v};
  const int no[1] = {nocc};
  const int nv[1] = {nvirt};
  const double sf[1] = {spin_factor};
  return thc_detail::thc_sr_cross_mp2_impl(thc, 1, h_co, no, h_cv, nv, h_eo, h_ev, sf, reg, use_f32, dist);
}

RpaResult thc_sr_cross_mp2_uks(const GtoThc& thc, const double* co_a, int nocca, const double* cv_a, int nvirta,
                               const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                               const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb, RpaReg reg,
                               bool use_f32, const RpaDistribution* dist) {
  const double* h_co[2] = {co_a, co_b};
  const double* h_cv[2] = {cv_a, cv_b};
  const double* h_eo[2] = {eps_oa, eps_ob};
  const double* h_ev[2] = {eps_va, eps_vb};
  const int no[2] = {nocca, noccb};
  const int nv[2] = {nvirta, nvirtb};
  const double sf[2] = {1.0, 1.0};
  return thc_detail::thc_sr_cross_mp2_impl(thc, 2, h_co, no, h_cv, nv, h_eo, h_ev, sf, reg, use_f32, dist);
}


namespace thc_detail {

// ============================================================================
// DELIVERABLE 4A: THC Smooth Gradient Density Builder (dZ_lr, P0_oo, P0_vv, dX_ao)
// ============================================================================

struct GradSpinInput {
  int nocc = 0;
  int nvirt = 0;
  double spin_factor = 1.0;
  double mu_f = 0.0;
  const double* h_co = nullptr;
  const double* h_cv = nullptr;
  const double* h_eo = nullptr;
  const double* h_ev = nullptr;
  double* h_p0_oo = nullptr;
  double* h_p0_vv = nullptr;
  // Device arrays (owned by caller's ArenaScope):
  double* d_co = nullptr;
  double* d_cv = nullptr;
  double* d_xo = nullptr;
  double* d_xv = nullptr;
  double* d_eo = nullptr;
  double* d_ev = nullptr;
  double* d_p0_oo = nullptr;
  double* d_p0_vv = nullptr;
  double* d_gxo = nullptr;
  double* d_gxv = nullptr;
  bool active() const { return nocc > 0 && nvirt > 0; }
};

// Accumulate exact frequency-domain dRPA (or total Wc_grid) gradient densities for small N_o <= 4
// directly without tau-grid error.
inline void grad_accum_wc_grid_direct(Device& dev, int nmu, double w_m, double scale, const double* d_wc_grid,
                                      GradSpinInput& sp, bool need_dx) {
  if (!sp.active()) return;
  const int nocc = sp.nocc;
  const int nvirt = sp.nvirt;
  const double w2 = w_m * w_m;
  const double s_fac = sp.spin_factor;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_ci = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
  double* d_wi = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
  double* d_qvv = (sp.d_p0_vv != nullptr) ? ar.alloc<double>(static_cast<i64>(nvirt) * nvirt) : nullptr;
  double* d_all_w = (sp.d_p0_oo != nullptr) ? ar.alloc<double>(static_cast<i64>(nocc) * nmu * nvirt) : nullptr;
  const double* d_xo = sp.d_xo;
  const double* d_xv = sp.d_xv;
  const double* d_eo = sp.d_eo;
  const double* d_ev = sp.d_ev;

  for (int i = 0; i < nocc; ++i) {
    parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
      const int g = static_cast<int>(idx % nmu);
      const int a = static_cast<int>(idx / nmu);
      d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
    });
    double* wi_dst = d_all_w ? (d_all_w + static_cast<i64>(i) * nmu * nvirt) : d_wi;
    thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_wc_grid, nmu, d_ci, nmu, 0.0, wi_dst, nmu);

    if (d_qvv) {
      thc_dgemm(dev, 'T', 'N', nvirt, nvirt, nmu, 1.0, d_ci, nmu, wi_dst, nmu, 0.0, d_qvv, nvirt);
      double* p0_vv = sp.d_p0_vv;
      const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
      parallel_for(dev, nv2, [=] __device__(i64 idx) {
        const int a = static_cast<int>(idx % nvirt);
        const int ap = static_cast<int>(idx / nvirt);
        const double da = d_ev[a] - d_eo[i];
        const double dap = d_ev[ap] - d_eo[i];
        if (da <= 1.0e-14 || dap <= 1.0e-14) return;
        const double inv_a = 1.0 / (da * da + w2);
        const double inv_ap = 1.0 / (dap * dap + w2);
        const double wfac = (w_m * inv_a) * (w_m * inv_ap) - (da * inv_a) * (dap * inv_ap);
        p0_vv[idx] += (2.0 * s_fac * scale) * wfac * d_qvv[idx];
      });
    }
    if (need_dx) {
      double* gxo = sp.d_gxo;
      double* gxv = sp.d_gxv;
      // G_Xo[i, g] += 2 s scale * sum_a f_ia * W_i[g, a] * X_v[a, g]
      // G_Xv[a, g] += 2 s scale * f_ia * W_i[g, a] * X_o[i, g]
      parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
        const int g = static_cast<int>(idx % nmu);
        const int a = static_cast<int>(idx / nmu);
        const double d = d_ev[a] - d_eo[i];
        if (d <= 1.0e-14) return;
        const double f = (2.0 * d) / (d * d + w2);
        gxv[a + static_cast<i64>(nvirt) * g] +=
            (2.0 * s_fac * scale) * f * wi_dst[idx] * d_xo[i + static_cast<i64>(nocc) * g];
      });
      parallel_for(dev, nmu, [=] __device__(i64 g) {
        double acc = 0.0;
        for (int a = 0; a < nvirt; ++a) {
          const double d = d_ev[a] - d_eo[i];
          if (d <= 1.0e-14) continue;
          const double f = (2.0 * d) / (d * d + w2);
          acc += f * wi_dst[g + static_cast<i64>(nmu) * a] * d_xv[a + static_cast<i64>(nvirt) * g];
        }
        gxo[i + static_cast<i64>(nocc) * g] += (2.0 * s_fac * scale) * acc;
      });
    }
  }

  if (sp.d_p0_oo && d_all_w) {
    double* p0_oo = sp.d_p0_oo;
    for (int i = 0; i < nocc; ++i) {
      for (int ip = i; ip < nocc; ++ip) {
        const double* wip = d_all_w + static_cast<i64>(ip) * nmu * nvirt;
        const auto s = reduce_sum<1>(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx, double* acc) {
          const int g = static_cast<int>(idx % nmu);
          const int a = static_cast<int>(idx / nmu);
          const double di = d_ev[a] - d_eo[i];
          const double dip = d_ev[a] - d_eo[ip];
          if (di <= 1.0e-14 || dip <= 1.0e-14) return;
          const double inv_i = 1.0 / (di * di + w2);
          const double inv_ip = 1.0 / (dip * dip + w2);
          const double wfac = (w_m * inv_i) * (w_m * inv_ip) - (di * inv_i) * (dip * inv_ip);
          const double ci_ga = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
          acc[0] += wfac * ci_ga * wip[idx];
        });
        const double val = (-2.0 * s_fac * scale) * s[0];
        parallel_for(dev, 1, [=] __device__(i64) {
          p0_oo[i + static_cast<i64>(nocc) * ip] += val;
          if (i != ip) p0_oo[ip + static_cast<i64>(nocc) * i] += val;
        });
      }
    }
  }
}

// Accumulate Piece 1 (EX2) energy and exact smooth derivatives (dZ_lr, P0_oo, P0_vv, G_Xo, G_Xv) for one spin
// channel in O(N_tau N_o N_v N_mu^2) = O(N^4) (or exact discrete omega_m for small N_o <= 4).
inline double grad_xring_piece1_spin(Device& dev, int nmu, const double* d_z_lr, GradSpinInput& sp,
                                     const double* omegas, const double* weights, int nomega,
                                     bool exact_small_occ, const SpaceTimeGrid* st, double* d_dz_lr, bool need_dx) {
  if (!sp.active()) return 0.0;
  const int nocc = sp.nocc;
  const int nvirt = sp.nvirt;
  const double s_fac = sp.spin_factor;
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const double* d_xo = sp.d_xo;
  const double* d_xv = sp.d_xv;
  const double* d_eo = sp.d_eo;
  const double* d_ev = sp.d_ev;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  if (exact_small_occ) {
    // Exact discrete-frequency Piece 1 derivatives for N_o <= 4 (O(N_o^2 N_v^2 N_mu)).
    const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
    double* d_om = ar.alloc<double>(nomega);
    double* d_wt = ar.alloc<double>(nomega);
    dev.upload(d_om, omegas, static_cast<std::size_t>(nomega) * sizeof(double));
    dev.upload(d_wt, weights, static_cast<std::size_t>(nomega) * sizeof(double));
    double* d_all_c = ar.alloc<double>(static_cast<i64>(nocc) * nmu * nvirt);
    double* d_all_u = ar.alloc<double>(static_cast<i64>(nocc) * nmu * nvirt);
    for (int i = 0; i < nocc; ++i) {
      double* ci = d_all_c + static_cast<i64>(i) * nmu * nvirt;
      double* ui = d_all_u + static_cast<i64>(i) * nmu * nvirt;
      parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
        const int g = static_cast<int>(idx % nmu);
        const int a = static_cast<int>(idx / nmu);
        ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
      });
      thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_z_lr, nmu, ci, nmu, 0.0, ui, nmu);
    }
    double* d_vij = ar.alloc<double>(nv2);
    double* d_tij = ar.alloc<double>(nv2);
    double* d_tmp_mv = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
    double* d_v_ba = sp.d_p0_vv ? ar.alloc<double>(nv2) : nullptr;
    double* d_v_ab = sp.d_p0_vv ? ar.alloc<double>(nv2) : nullptr;
    double* d_prod = sp.d_p0_vv ? ar.alloc<double>(nv2) : nullptr;
    double e_p1 = 0.0;

    for (int i = 0; i < nocc; ++i) {
      const double* ci = d_all_c + static_cast<i64>(i) * nmu * nvirt;
      const double* ui = d_all_u + static_cast<i64>(i) * nmu * nvirt;
      for (int j = 0; j < nocc; ++j) {
        const double* cj = d_all_c + static_cast<i64>(j) * nmu * nvirt;
        thc_dgemm(dev, 'T', 'N', nvirt, nvirt, nmu, 1.0, ui, nmu, cj, nmu, 0.0, d_vij, nvirt);
        // T_ij[a, b] = qsum(ia, jb) * V_ij[b, a]
        parallel_for(dev, nv2, [=] __device__(i64 idx) {
          const int a = static_cast<int>(idx % nvirt);
          const int b = static_cast<int>(idx / nvirt);
          const double dia = d_ev[a] - d_eo[i];
          const double djb = d_ev[b] - d_eo[j];
          if (dia <= 1.0e-14 || djb <= 1.0e-14) {
            d_tij[idx] = 0.0;
            return;
          }
          double qsum = 0.0;
          for (int m = 0; m < nomega; ++m) {
            const double w2 = d_om[m] * d_om[m];
            qsum += (d_wt[m] / kTwoPi) * ((2.0 * dia) / (dia * dia + w2)) * ((2.0 * djb) / (djb * djb + w2));
          }
          d_tij[idx] = qsum * d_vij[b + static_cast<i64>(nvirt) * a];
        });
        const auto s = reduce_sum<1>(dev, nv2, [=] __device__(i64 idx, double* acc) {
          acc[0] += d_vij[idx] * d_tij[idx];
        });
        e_p1 += 0.5 * s_fac * s[0];

        if (d_dz_lr) {
          // dE/dZ[g, h] += s_fac * sum_{a, b} C_i[g, a] * T_ij[a, b] * C_j[h, b]
          thc_dgemm(dev, 'N', 'N', nmu, nvirt, nvirt, 1.0, ci, nmu, d_tij, nvirt, 0.0, d_tmp_mv, nmu);
          thc_dgemm(dev, 'N', 'T', nmu, nmu, nvirt, s_fac, d_tmp_mv, nmu, cj, nmu, 1.0, d_dz_lr, nmu);
        }
        if (need_dx) {
          // dE/dC_i[g, a] += 2 * s_fac * sum_b U_j[g, b] * T_ij[a, b]  (wait: d(ia|jb)/dC_i = U_j!)
          const double* uj = d_all_u + static_cast<i64>(j) * nmu * nvirt;
          thc_dgemm(dev, 'N', 'T', nmu, nvirt, nvirt, 2.0 * s_fac, uj, nmu, d_tij, nvirt, 0.0, d_tmp_mv, nmu);
          double* gxo = sp.d_gxo;
          double* gxv = sp.d_gxv;
          parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
            const int g = static_cast<int>(idx % nmu);
            const int a = static_cast<int>(idx / nmu);
            gxv[a + static_cast<i64>(nvirt) * g] += d_tmp_mv[idx] * d_xo[i + static_cast<i64>(nocc) * g];
          });
          parallel_for(dev, nmu, [=] __device__(i64 g) {
            double acc = 0.0;
            for (int a = 0; a < nvirt; ++a) acc += d_tmp_mv[g + static_cast<i64>(nmu) * a] * d_xv[a + static_cast<i64>(nvirt) * g];
            gxo[i + static_cast<i64>(nocc) * g] += acc;
          });
        }
        if (sp.d_p0_vv) {
          // Exact discrete-omega P0_vv for Piece 1:
          //   P0_vv[a, a'] += 2 s_fac * sum_{m, j, b} (w_m/2pi) (g_i(ia)g_i(ia') - g_r(ia)g_r(ia')) f_jb * V_ij[a,b] V_ij[b,a']
          double* p0_vv = sp.d_p0_vv;
          for (int m = 0; m < nomega; ++m) {
            const double w = omegas[m];
            const double w2 = w * w;
            const double sc_m = weights[m] / kTwoPi;
            // Real part:
            parallel_for(dev, nv2, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              const int b = static_cast<int>(idx / nvirt);
              const double dia = d_ev[a] - d_eo[i];
              const double djb = d_ev[b] - d_eo[j];
              const double gr = (dia > 1.0e-14) ? (dia / (dia * dia + w2)) : 0.0;
              const double fb = (djb > 1.0e-14) ? ((2.0 * djb) / (djb * djb + w2)) : 0.0;
              d_v_ab[idx] = d_vij[idx] * gr * fb;
              d_v_ba[idx] = d_vij[b + static_cast<i64>(nvirt) * a] * gr;
            });
            thc_dgemm(dev, 'N', 'T', nvirt, nvirt, nvirt, -2.0 * s_fac * sc_m, d_v_ab, nvirt, d_v_ba, nvirt, 0.0,
                      d_prod, nvirt);
            // Imag part:
            parallel_for(dev, nv2, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              const int b = static_cast<int>(idx / nvirt);
              const double dia = d_ev[a] - d_eo[i];
              const double djb = d_ev[b] - d_eo[j];
              const double gi = (dia > 1.0e-14) ? (w / (dia * dia + w2)) : 0.0;
              const double fb = (djb > 1.0e-14) ? ((2.0 * djb) / (djb * djb + w2)) : 0.0;
              d_v_ab[idx] = d_vij[idx] * gi * fb;
              d_v_ba[idx] = d_vij[b + static_cast<i64>(nvirt) * a] * gi;
            });
            thc_dgemm(dev, 'N', 'T', nvirt, nvirt, nvirt, +2.0 * s_fac * sc_m, d_v_ab, nvirt, d_v_ba, nvirt, 1.0,
                      d_prod, nvirt);
            parallel_for(dev, nv2, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              const int ap = static_cast<int>(idx / nvirt);
              p0_vv[idx] += 0.5 * (d_prod[a + static_cast<i64>(nvirt) * ap] + d_prod[ap + static_cast<i64>(nvirt) * a]);
            });
          }
        }
      }
    }
    if (sp.d_p0_oo) {
      double* p0_oo = sp.d_p0_oo;
      double* d_vi_j = ar.alloc<double>(nv2);
      double* d_vip_j = ar.alloc<double>(nv2);
      for (int i = 0; i < nocc; ++i) {
        const double* ui = d_all_u + static_cast<i64>(i) * nmu * nvirt;
        for (int ip = i; ip < nocc; ++ip) {
          const double* uip = d_all_u + static_cast<i64>(ip) * nmu * nvirt;
          double acc_o = 0.0;
          for (int j = 0; j < nocc; ++j) {
            const double* cj = d_all_c + static_cast<i64>(j) * nmu * nvirt;
            thc_dgemm(dev, 'T', 'N', nvirt, nvirt, nmu, 1.0, ui, nmu, cj, nmu, 0.0, d_vi_j, nvirt);
            thc_dgemm(dev, 'T', 'N', nvirt, nvirt, nmu, 1.0, uip, nmu, cj, nmu, 0.0, d_vip_j, nvirt);
            const auto s = reduce_sum<1>(dev, nv2, [=] __device__(i64 idx, double* acc) {
              const int a = static_cast<int>(idx % nvirt);
              const int b = static_cast<int>(idx / nvirt);
              const double di = d_ev[a] - d_eo[i];
              const double dip = d_ev[a] - d_eo[ip];
              const double djb = d_ev[b] - d_eo[j];
              if (di <= 1.0e-14 || dip <= 1.0e-14 || djb <= 1.0e-14) return;
              double qsum = 0.0;
              for (int m = 0; m < nomega; ++m) {
                const double w = d_om[m];
                const double w2 = w * w;
                const double inv_i = 1.0 / (di * di + w2);
                const double inv_ip = 1.0 / (dip * dip + w2);
                const double wfac = (w * inv_i) * (w * inv_ip) - (di * inv_i) * (dip * inv_ip);
                const double fb = (2.0 * djb) / (djb * djb + w2);
                qsum += (d_wt[m] / kTwoPi) * wfac * fb;
              }
              acc[0] += qsum * d_vi_j[a + static_cast<i64>(nvirt) * b] * d_vip_j[b + static_cast<i64>(nvirt) * a];
            });
            acc_o += (-2.0 * s_fac) * s[0];
          }
          parallel_for(dev, 1, [=] __device__(i64) {
            p0_oo[i + static_cast<i64>(nocc) * ip] += acc_o;
            if (i != ip) p0_oo[ip + static_cast<i64>(nocc) * i] += acc_o;
          });
        }
      }
    }
    return e_p1;
  }

  // General O(N_tau N_o N_v N_mu^2) = O(N^4) minimax Laplace Piece 1 energy + smooth derivatives!
  const int ntau = st->ntau_lap;
  const double mu_f = sp.mu_f;
  double* d_go = ar.alloc<double>(nmu2);
  double* d_tmp_o = ar.alloc<double>(static_cast<i64>(nocc) * nmu);
  double* d_ci = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
  double* d_ui = ar.alloc<double>(static_cast<i64>(nmu) * nvirt);
  double* d_xv_tau = ar.alloc<double>(static_cast<i64>(nvirt) * nmu);
  double* d_ai = ar.alloc<double>(nmu2);
  double* d_m_ik = (d_dz_lr || sp.d_p0_vv || need_dx) ? ar.alloc<double>(nmu2) : nullptr;
  double* d_q_ik = (d_dz_lr || sp.d_p0_vv || need_dx) ? ar.alloc<double>(static_cast<i64>(nvirt) * nmu) : nullptr;
  double* d_gz_tmp = d_dz_lr ? ar.alloc<double>(nmu2) : nullptr;
  double* d_mvv = sp.d_p0_vv ? ar.alloc<double>(static_cast<i64>(nvirt) * nvirt) : nullptr;
  double* d_moo = sp.d_p0_oo ? ar.alloc<double>(static_cast<i64>(nocc) * nocc) : nullptr;

  double e_p1 = 0.0;
  for (int k = 0; k < ntau; ++k) {
    const double tau_k = st->tau_lap[k];
    const double w_k = st->w_tau[k];
    build_thc_green_real<double>(dev, d_xo, d_eo, nocc, nmu, mu_f, +tau_k, d_tmp_o, d_go);
    parallel_for(dev, static_cast<i64>(nvirt) * nmu, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx % nvirt);
      d_xv_tau[idx] = d_xv[idx] * exp(-tau_k * (d_ev[a] - mu_f));
    });

    // Optional tile buffer of A_i(tau_k) for exact O(N^4) P0_oo contraction (all i, i' pairs).
    const std::size_t avail = ar.capacity() - ar.used();
    const std::size_t oo_budget = std::min<std::size_t>(avail / 3, 192ULL << 20);
    const std::size_t two_mats = std::max<std::size_t>(static_cast<std::size_t>(2 * nmu2) * sizeof(double), 1);
    const int bi_oo = sp.d_p0_oo ? std::min(nocc, std::max(1, static_cast<int>(oo_budget / two_mats))) : 0;
    const bool oo_full_fit = sp.d_p0_oo && (bi_oo == nocc) && (nmu2 <= 2147483647LL);
    ArenaScope ksc(ar);
    double* d_a_tile = oo_full_fit ? ar.alloc<double>(static_cast<i64>(nocc) * nmu2) : nullptr;

    for (int i = 0; i < nocc; ++i) {
      const double exp_i = std::exp(tau_k * (sp.h_eo[i] - mu_f));
      if (exp_i < 1.0e-30 && !sp.d_p0_oo) continue;

      parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
        const int g = static_cast<int>(idx % nmu);
        const int a = static_cast<int>(idx / nmu);
        d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
      });
      thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_z_lr, nmu, d_ci, nmu, 0.0, d_ui, nmu);
      double* ai_dst = d_a_tile ? (d_a_tile + static_cast<i64>(i) * nmu2) : d_ai;
      thc_dgemm(dev, 'N', 'N', nmu, nmu, nvirt, 1.0, d_ui, nmu, d_xv_tau, nvirt, 0.0, ai_dst, nmu);

      if (exp_i >= 1.0e-30) {
        const auto s = reduce_sum<1>(dev, nmu2, [=] __device__(i64 idx, double* acc) {
          const i64 g = idx % nmu;
          const i64 h = idx / nmu;
          acc[0] += d_go[idx] * ai_dst[idx] * ai_dst[h + static_cast<i64>(nmu) * g];
        });
        e_p1 += 0.5 * s_fac * w_k * exp_i * s[0];

        if (d_m_ik) {
          // M_ik[h', h] = G_o[h, h'] * A_i[h', h]  (nmu x nmu)
          parallel_for(dev, nmu2, [=] __device__(i64 idx) {
            const i64 hp = idx % nmu;
            const i64 h = idx / nmu;
            d_m_ik[idx] = d_go[h + static_cast<i64>(nmu) * hp] * ai_dst[idx];
          });
          // Q_ik = X_v @ M_ik  (nvirt x nmu)
          thc_dgemm(dev, 'N', 'N', nvirt, nmu, nmu, 1.0, d_xv, nvirt, d_m_ik, nmu, 0.0, d_q_ik, nvirt);

          if (sp.d_p0_vv) {
            // M_vv[a', a] = (U_i^T @ Q_ik^T)[a', a] = sum_h U_i[h, a'] * Q_ik[a, h]  (nvirt x nvirt)
            thc_dgemm(dev, 'T', 'T', nvirt, nvirt, nmu, 1.0, d_ui, nmu, d_q_ik, nvirt, 0.0, d_mvv, nvirt);
            double* p0_vv = sp.d_p0_vv;
            parallel_for(dev, static_cast<i64>(nvirt) * nvirt, [=] __device__(i64 idx) {
              const int ap = static_cast<int>(idx % nvirt);
              const int a = static_cast<int>(idx / nvirt);
              const double d1 = exp_dd1_hd(d_ev[ap] - mu_f, d_ev[a] - mu_f, -tau_k);
              p0_vv[idx] += s_fac * w_k * exp_i * d1 * d_mvv[idx];
            });
          }
          if (d_dz_lr || need_dx) {
            // Scale Q_ik[a, h] by exp(-tau_k * (ev[a] - mu_f))
            parallel_for(dev, static_cast<i64>(nvirt) * nmu, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              d_q_ik[idx] *= exp(-tau_k * (d_ev[a] - mu_f));
            });
            if (d_dz_lr) {
              thc_dgemm(dev, 'T', 'N', nmu, nmu, nvirt, 1.0, d_xv, nvirt, d_q_ik, nvirt, 0.0, d_gz_tmp, nmu);
              const double coef = s_fac * w_k * exp_i;
              parallel_for(dev, nmu2, [=] __device__(i64 idx) {
                const i64 g = idx % nmu;
                d_dz_lr[idx] += coef * d_xo[i + static_cast<i64>(nocc) * g] * d_gz_tmp[idx];
              });
            }
            if (need_dx) {
              // Explicit collocation derivative from C_i and X_v_tau contractions:
              //   dE/dC_i[g, a] += 2 * s_fac * w_k * exp_i * (Z_lr @ Q_ik^T)[g, a]
              thc_dgemm(dev, 'N', 'T', nmu, nvirt, nmu, 2.0 * s_fac * w_k * exp_i, d_z_lr, nmu, d_q_ik, nvirt, 0.0,
                        d_ci, nmu);
              double* gxo = sp.d_gxo;
              double* gxv = sp.d_gxv;
              parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
                const int g = static_cast<int>(idx % nmu);
                const int a = static_cast<int>(idx / nmu);
                gxv[a + static_cast<i64>(nvirt) * g] += d_ci[idx] * d_xo[i + static_cast<i64>(nocc) * g];
              });
              parallel_for(dev, nmu, [=] __device__(i64 g) {
                double acc = 0.0;
                for (int a = 0; a < nvirt; ++a) acc += d_ci[g + static_cast<i64>(nmu) * a] * d_xv[a + static_cast<i64>(nvirt) * g];
                gxo[i + static_cast<i64>(nocc) * g] += acc;
              });
            }
          }
        }
      }
    }

    if (sp.d_p0_oo && d_a_tile) {
      // Exact O(N_o^2 N_mu^2) = O(N^4) P0_oo contraction using cached A_i(tau_k)!
      // M_oo[i, i'] = sum_{h, l} G_o[h, l] * A_i[h, l] * A_{i'}[l, h].
      double* d_ga = ar.alloc<double>(static_cast<i64>(nocc) * nmu2);
      parallel_for(dev, static_cast<i64>(nocc) * nmu2, [=] __device__(i64 idx) {
        const i64 i = idx / nmu2;
        const i64 rem = idx - i * nmu2;
        const i64 h = rem % nmu;
        const i64 l = rem / nmu;
        // Store transposed in (l, h) weighted by G_o[h, l] so d_ga^T @ d_a_tile contracts directly!
        d_ga[i * nmu2 + l + static_cast<i64>(nmu) * h] = d_go[h + static_cast<i64>(nmu) * l] * d_a_tile[idx];
      });
      thc_dgemm(dev, 'T', 'N', nocc, nocc, static_cast<int>(nmu2), 1.0, d_ga, static_cast<int>(nmu2), d_a_tile,
                static_cast<int>(nmu2), 0.0, d_moo, nocc);
      double* p0_oo = sp.d_p0_oo;
      parallel_for(dev, static_cast<i64>(nocc) * nocc, [=] __device__(i64 idx) {
        const int i = static_cast<int>(idx % nocc);
        const int ip = static_cast<int>(idx / nocc);
        const double d1 = exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k);
        p0_oo[idx] += s_fac * w_k * d1 * d_moo[idx];
      });
    } else if (sp.d_p0_oo) {
      // Exact tiled O(N_o^2 N_mu^2) fallback for all (i, i') pairs when nocc * nmu^2 exceeds 192 MiB.
      const int bi = std::max(1, bi_oo);
      double* d_ai_blk = ar.alloc<double>(static_cast<i64>(bi) * nmu2);
      double* d_ga_blk = ar.alloc<double>(static_cast<i64>(bi) * nmu2);
      double* d_blk_moo = ar.alloc<double>(static_cast<i64>(bi) * bi);
      double* p0_oo = sp.d_p0_oo;
      for (int i0 = 0; i0 < nocc; i0 += bi) {
        const int ni = std::min(bi, nocc - i0);
        for (int il = 0; il < ni; ++il) {
          const int i = i0 + il;
          parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
            const int g = static_cast<int>(idx % nmu);
            const int a = static_cast<int>(idx / nmu);
            d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
          });
          thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_z_lr, nmu, d_ci, nmu, 0.0, d_ui, nmu);
          thc_dgemm(dev, 'N', 'N', nmu, nmu, nvirt, 1.0, d_ui, nmu, d_xv_tau, nvirt, 0.0,
                    d_ai_blk + static_cast<i64>(il) * nmu2, nmu);
        }
        parallel_for(dev, static_cast<i64>(ni) * nmu2, [=] __device__(i64 idx) {
          const i64 il = idx / nmu2;
          const i64 rem = idx - il * nmu2;
          const i64 h = rem % nmu;
          const i64 l = rem / nmu;
          d_ga_blk[il * nmu2 + l + static_cast<i64>(nmu) * h] = d_go[h + static_cast<i64>(nmu) * l] * d_ai_blk[idx];
        });
        // Diagonal block (i0, i0):
        if (nmu2 <= 2147483647LL) {
          thc_dgemm(dev, 'T', 'N', ni, ni, static_cast<int>(nmu2), 1.0, d_ga_blk, static_cast<int>(nmu2), d_ai_blk,
                    static_cast<int>(nmu2), 0.0, d_blk_moo, ni);
          parallel_for(dev, static_cast<i64>(ni) * ni, [=] __device__(i64 idx) {
            const int il = static_cast<int>(idx % ni);
            const int jl = static_cast<int>(idx / ni);
            const int i = i0 + il, ip = i0 + jl;
            const double d1 = exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k);
            p0_oo[i + static_cast<i64>(nocc) * ip] += s_fac * w_k * d1 * d_blk_moo[idx];
          });
        }
        // Off-diagonal blocks (i0, j0) with j0 > i0:
        for (int j0 = i0 + ni; j0 < nocc; j0 += bi) {
          const int nj = std::min(bi, nocc - j0);
          for (int jl = 0; jl < nj; ++jl) {
            const int j = j0 + jl;
            parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
              const int g = static_cast<int>(idx % nmu);
              const int a = static_cast<int>(idx / nmu);
              d_ci[idx] = d_xo[j + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
            });
            thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_z_lr, nmu, d_ci, nmu, 0.0, d_ui, nmu);
            thc_dgemm(dev, 'N', 'N', nmu, nmu, nvirt, 1.0, d_ui, nmu, d_xv_tau, nvirt, 0.0,
                      d_ai_blk + static_cast<i64>(jl) * nmu2, nmu);
          }
          if (nmu2 <= 2147483647LL) {
            thc_dgemm(dev, 'T', 'N', ni, nj, static_cast<int>(nmu2), 1.0, d_ga_blk, static_cast<int>(nmu2), d_ai_blk,
                      static_cast<int>(nmu2), 0.0, d_blk_moo, ni);
            parallel_for(dev, static_cast<i64>(ni) * nj, [=] __device__(i64 idx) {
              const int il = static_cast<int>(idx % ni);
              const int jl = static_cast<int>(idx / ni);
              const int i = i0 + il, ip = j0 + jl;
              const double v = s_fac * w_k * exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * d_blk_moo[idx];
              p0_oo[i + static_cast<i64>(nocc) * ip] += v;
              p0_oo[ip + static_cast<i64>(nocc) * i] += v;
            });
          }
        }
      }
    }
  }
  return e_p1;
}

inline RpaResult thc_drpa_grad_dz_impl(const GtoThc& thc, int nspin, GradSpinInput* sp, const double* omegas,
                                       const double* weights, int nomega, int xring_mode, double* d_dz_lr,
                                       double* d_dx_ao) {
  LDFT_REQUIRE(xring_mode >= 0 && xring_mode <= 2, "thc_drpa_grad_dz: unsupported xring_mode " << xring_mode);
  RpaResult res{};
  Device& dev = thc.dev();
  const int nao = thc.nao();
  const int nmu = thc.nmu();
  const int naux = thc.naux_lr();
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const i64 nnaux = static_cast<i64>(naux) * naux;

  if (d_dz_lr) dev.zero(d_dz_lr, static_cast<std::size_t>(nmu2) * sizeof(double));
  if (d_dx_ao) dev.zero(d_dx_ao, static_cast<std::size_t>(nao) * nmu * sizeof(double));
  for (int s = 0; s < nspin; ++s) {
    if (sp[s].h_p0_oo && sp[s].nocc > 0)
      std::memset(sp[s].h_p0_oo, 0, static_cast<std::size_t>(sp[s].nocc) * sp[s].nocc * sizeof(double));
    if (sp[s].h_p0_vv && sp[s].nvirt > 0)
      std::memset(sp[s].h_p0_vv, 0, static_cast<std::size_t>(sp[s].nvirt) * sp[s].nvirt * sizeof(double));
  }
  if (nomega <= 0) return res;

  bool any_act = false;
  int nocc_tot = 0;
  double dmin_all = 1.0e300, dmax_all = 0.0;
  for (int s = 0; s < nspin; ++s) {
    if (sp[s].active()) {
      any_act = true;
      nocc_tot += sp[s].nocc;
      const GapInfo g = analyze_gaps(sp[s].h_eo, sp[s].nocc, sp[s].h_ev, sp[s].nvirt);
      sp[s].mu_f = g.mu_f;
      dmin_all = std::min(dmin_all, g.dmin);
      dmax_all = std::max(dmax_all, g.dmax);
    }
  }
  if (!any_act) return res;

  const bool exact_small_occ = (nocc_tot <= 4);
  const bool need_dx = (d_dx_ao != nullptr);
  const bool need_xring = (xring_mode == 1 || xring_mode == 2);
  SpaceTimeGrid st_grid;
  if (!exact_small_occ)
    st_grid = build_space_time_grid(dmin_all, dmax_all, omegas, nomega, /*need_sine=*/false, /*high_prec=*/true);

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  DrainOnError drain{dev};

  const double* d_theta = thc.d_theta_lr();
  const double* d_zlr = thc.d_z_lr();

  int max_col = 1;
  for (int s = 0; s < nspin; ++s) {
    if (!sp[s].active()) continue;
    max_col = std::max({max_col, sp[s].nocc, sp[s].nvirt});
    sp[s].d_co = ar.alloc<double>(static_cast<i64>(nao) * sp[s].nocc);
    sp[s].d_cv = ar.alloc<double>(static_cast<i64>(nao) * sp[s].nvirt);
    sp[s].d_eo = ar.alloc<double>(sp[s].nocc);
    sp[s].d_ev = ar.alloc<double>(sp[s].nvirt);
    sp[s].d_xo = ar.alloc<double>(static_cast<i64>(sp[s].nocc) * nmu);
    sp[s].d_xv = ar.alloc<double>(static_cast<i64>(sp[s].nvirt) * nmu);
    dev.upload(sp[s].d_co, sp[s].h_co, static_cast<std::size_t>(nao) * sp[s].nocc * sizeof(double));
    dev.upload(sp[s].d_cv, sp[s].h_cv, static_cast<std::size_t>(nao) * sp[s].nvirt * sizeof(double));
    dev.upload(sp[s].d_eo, sp[s].h_eo, static_cast<std::size_t>(sp[s].nocc) * sizeof(double));
    dev.upload(sp[s].d_ev, sp[s].h_ev, static_cast<std::size_t>(sp[s].nvirt) * sizeof(double));
    thc.eval_mo(sp[s].d_co, sp[s].nocc, sp[s].d_xo);
    thc.eval_mo(sp[s].d_cv, sp[s].nvirt, sp[s].d_xv);
    if (sp[s].h_p0_oo) sp[s].d_p0_oo = ar.alloc_zero<double>(static_cast<i64>(sp[s].nocc) * sp[s].nocc);
    if (sp[s].h_p0_vv) sp[s].d_p0_vv = ar.alloc_zero<double>(static_cast<i64>(sp[s].nvirt) * sp[s].nvirt);
    if (need_dx) {
      sp[s].d_gxo = ar.alloc_zero<double>(static_cast<i64>(sp[s].nocc) * nmu);
      sp[s].d_gxv = ar.alloc_zero<double>(static_cast<i64>(sp[s].nvirt) * nmu);
    }
  }

  // If xring_mode > 0, precompute frequency-dependent T_tot(iw_m) = sum_s s_sigma T^(s)(iw_m) in O(N^4).
  // (Stored on host if nomega * nmu^2 is large, or directly on device.)
  std::vector<std::vector<double>> h_T_tot(need_xring ? nomega : 0);
  if (need_xring) {
    for (int m = 0; m < nomega; ++m) h_T_tot[m].assign(static_cast<std::size_t>(nmu2), 0.0);
    ArenaScope tsc(ar);
    double* d_T_m = ar.alloc<double>(nmu2);
    double* d_ci = ar.alloc<double>(static_cast<i64>(nmu) * max_col);
    double* d_ui = ar.alloc<double>(static_cast<i64>(nmu) * max_col);
    if (exact_small_occ) {
      // Exact direct frequency T^(s)(iw_m) for N_o <= 4.
      double* d_go_i = ar.alloc<double>(nmu2);
      double* d_q_im = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
      double* d_ai = ar.alloc<double>(nmu2);
      double* d_xv_f = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
      std::vector<double> h_buf(static_cast<std::size_t>(nmu2));
      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        const int nocc = sp[s].nocc, nvirt = sp[s].nvirt;
        const double* d_xo = sp[s].d_xo;
        const double* d_xv = sp[s].d_xv;
        const double* d_eo = sp[s].d_eo;
        const double* d_ev = sp[s].d_ev;
        for (int m = 0; m < nomega; ++m) {
          const double w2 = omegas[m] * omegas[m];
          dev.zero(d_T_m, static_cast<std::size_t>(nmu2) * sizeof(double));
          for (int i = 0; i < nocc; ++i) {
            parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
              const int g = static_cast<int>(idx % nmu);
              const int a = static_cast<int>(idx / nmu);
              d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
            });
            thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_zlr, nmu, d_ci, nmu, 0.0, d_ui, nmu);
            // Sum over j explicitly (nocc <= 4):
            dev.zero(d_q_im, static_cast<std::size_t>(nvirt) * nmu * sizeof(double));
            for (int j = 0; j < nocc; ++j) {
              parallel_for(dev, static_cast<i64>(nvirt) * nmu, [=] __device__(i64 idx) {
                const int b = static_cast<int>(idx % nvirt);
                const double d = d_ev[b] - d_eo[j];
                const double f = (d > 1.0e-14) ? ((2.0 * d) / (d * d + w2)) : 0.0;
                d_xv_f[idx] = f * d_xv[idx];
              });
              // A_{i,j}[k, h] = sum_b f_jb U_i[k, b] X_v[b, h]
              thc_dgemm(dev, 'N', 'N', nmu, nmu, nvirt, 1.0, d_ui, nmu, d_xv_f, nvirt, 0.0, d_ai, nmu);
              parallel_for(dev, nmu2, [=] __device__(i64 idx) {
                const i64 k = idx % nmu;
                const i64 h = idx / nmu;
                d_go_i[idx] = d_xo[j + static_cast<i64>(nocc) * k] * d_xo[j + static_cast<i64>(nocc) * h] * d_ai[idx];
              });
              thc_dgemm(dev, 'N', 'N', nvirt, nmu, nmu, 1.0, d_xv, nvirt, d_go_i, nmu, 1.0, d_q_im, nvirt);
            }
            parallel_for(dev, static_cast<i64>(nvirt) * nmu, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              const double d = d_ev[a] - d_eo[i];
              const double f = (d > 1.0e-14) ? ((2.0 * d) / (d * d + w2)) : 0.0;
              d_q_im[idx] *= f;
            });
            thc_dgemm(dev, 'T', 'N', nmu, nmu, nvirt, 1.0, d_xv, nvirt, d_q_im, nvirt, 0.0, d_ai, nmu);
            const double sf = sp[s].spin_factor;
            parallel_for(dev, nmu2, [=] __device__(i64 idx) {
              const i64 g = idx % nmu;
              d_T_m[idx] += sf * d_xo[i + static_cast<i64>(nocc) * g] * d_ai[idx];
            });
          }
          symmetrize_inplace(dev, nmu, d_T_m);
          dev.download(h_buf.data(), d_T_m, static_cast<std::size_t>(nmu2) * sizeof(double));
          for (i64 q = 0; q < nmu2; ++q) h_T_tot[m][q] += h_buf[q];
        }
      }
    } else {
      // General O(N_tau N_o N_v N_mu^2 + N_omega N_o N_v N_mu^2) = O(N^4) minimax T_tot(iw_m).
      const int ntau = st_grid.ntau;
      double* d_go = ar.alloc<double>(nmu2);
      double* d_tmp_o = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
      double* d_xv_tau = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
      double* d_ai = ar.alloc<double>(nmu2);
      double* d_mik = ar.alloc<double>(nmu2);
      double* d_q_all = ar.alloc<double>(static_cast<i64>(ntau) * max_col * nmu);
      double* d_q_m = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
      double* d_gam = ar.alloc<double>(static_cast<i64>(nomega) * ntau);
      dev.upload(d_gam, st_grid.gamma_cos.data(), static_cast<std::size_t>(nomega) * ntau * sizeof(double));
      std::vector<double> h_buf(static_cast<std::size_t>(nmu2));

      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        const int nocc = sp[s].nocc, nvirt = sp[s].nvirt;
        const double* d_xo = sp[s].d_xo;
        const double* d_xv = sp[s].d_xv;
        const double* d_eo = sp[s].d_eo;
        const double* d_ev = sp[s].d_ev;
        const double mu_f = sp[s].mu_f;
        const double sf = sp[s].spin_factor;
        const i64 nv_nmu = static_cast<i64>(nvirt) * nmu;

        for (int i = 0; i < nocc; ++i) {
          parallel_for(dev, static_cast<i64>(nmu) * nvirt, [=] __device__(i64 idx) {
            const int g = static_cast<int>(idx % nmu);
            const int a = static_cast<int>(idx / nmu);
            d_ci[idx] = d_xo[i + static_cast<i64>(nocc) * g] * d_xv[a + static_cast<i64>(nvirt) * g];
          });
          thc_dgemm(dev, 'N', 'N', nmu, nvirt, nmu, 1.0, d_zlr, nmu, d_ci, nmu, 0.0, d_ui, nmu);

          for (int k = 0; k < ntau; ++k) {
            const double tau_k = st_grid.tau[k];
            build_thc_green_real<double>(dev, d_xo, d_eo, nocc, nmu, mu_f, +tau_k, d_tmp_o, d_go);
            parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
              const int b = static_cast<int>(idx % nvirt);
              d_xv_tau[idx] = d_xv[idx] * exp(-tau_k * (d_ev[b] - mu_f));
            });
            thc_dgemm(dev, 'N', 'N', nmu, nmu, nvirt, 1.0, d_ui, nmu, d_xv_tau, nvirt, 0.0, d_ai, nmu);
            parallel_for(dev, nmu2, [=] __device__(i64 idx) {
              const i64 kp = idx % nmu;
              const i64 h = idx / nmu;
              d_mik[idx] = d_go[h + static_cast<i64>(nmu) * kp] * d_ai[idx];
            });
            thc_dgemm(dev, 'N', 'N', nvirt, nmu, nmu, 1.0, d_xv, nvirt, d_mik, nmu, 0.0,
                      d_q_all + static_cast<i64>(k) * nv_nmu, nvirt);
          }

          for (int m = 0; m < nomega; ++m) {
            const double w2 = omegas[m] * omegas[m];
            const double* gm = d_gam + static_cast<i64>(m) * ntau;
            parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              const double d = d_ev[a] - d_eo[i];
              if (d <= 1.0e-14) {
                d_q_m[idx] = 0.0;
                return;
              }
              double acc = 0.0;
              for (int k = 0; k < ntau; ++k) acc += gm[k] * d_q_all[idx + static_cast<i64>(k) * nv_nmu];
              d_q_m[idx] = ((2.0 * d) / (d * d + w2)) * acc;
            });
            thc_dgemm(dev, 'T', 'N', nmu, nmu, nvirt, 1.0, d_xv, nvirt, d_q_m, nvirt, 0.0, d_ai, nmu);
            parallel_for(dev, nmu2, [=] __device__(i64 idx) {
              const i64 g = idx % nmu;
              d_T_m[idx] = sf * d_xo[i + static_cast<i64>(nocc) * g] * d_ai[idx];
            });
            symmetrize_inplace(dev, nmu, d_T_m);
            dev.download(h_buf.data(), d_T_m, static_cast<std::size_t>(nmu2) * sizeof(double));
            for (i64 q = 0; q < nmu2; ++q) h_T_tot[m][q] += h_buf[q];
          }
        }
      }
    }
  }

  // Main frequency loop: build chi0(iw_m), Pi(iw_m), M0, Wc0 (+ implicit xring dWc0 and dZ_lr),
  // and accumulate Omega_k (or apply directly when exact_small_occ).
  double* d_chi0 = ar.alloc<double>(nmu2);
  double* d_am = ar.alloc<double>(static_cast<i64>(naux) * nmu);
  double* d_bm = ar.alloc<double>(static_cast<i64>(naux) * nmu);
  double* d_pi = ar.alloc<double>(nnaux);
  double* d_work = ar.alloc<double>(nnaux);
  double* d_m0 = ar.alloc<double>(nnaux);
  double* d_wc0 = ar.alloc<double>(nnaux);
  double* d_wc_grid = ar.alloc<double>(nmu2);

  // Allocate Omega_k storage on device when !exact_small_occ (or host fallback if giant).
  const int ntau = exact_small_occ ? 0 : st_grid.ntau;
  const std::size_t om_bytes = static_cast<std::size_t>(ntau) * static_cast<std::size_t>(nmu2) * sizeof(double);
  const bool omega_on_dev = !exact_small_occ && (om_bytes <= (ar.capacity() - ar.used()) / 3) && (om_bytes <= (512ULL << 20));
  double* d_omega_all = omega_on_dev ? ar.alloc_zero<double>(static_cast<i64>(ntau) * nmu2) : nullptr;
  std::vector<double> h_omega_all(omega_on_dev || exact_small_occ ? 0 : static_cast<std::size_t>(ntau) * nmu2, 0.0);
  std::vector<double> h_wc_tmp(omega_on_dev || exact_small_occ ? 0 : static_cast<std::size_t>(nmu2), 0.0);

  // Precompute P(tau_k) on host/device if !exact_small_occ so frequency loop builds chi0(iw_m) in O(N_tau N_mu^2).
  std::vector<std::vector<double>> h_ptau(exact_small_occ ? 0 : ntau);
  if (!exact_small_occ) {
    ArenaScope psc(ar);
    double* d_tmp_mo = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
    double* d_go = ar.alloc<double>(nmu2);
    double* d_gv = ar.alloc<double>(nmu2);
    double* d_pk = ar.alloc<double>(nmu2);
    for (int k = 0; k < ntau; ++k) {
      dev.zero(d_pk, static_cast<std::size_t>(nmu2) * sizeof(double));
      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        build_thc_green_real<double>(dev, sp[s].d_xo, sp[s].d_eo, sp[s].nocc, nmu, sp[s].mu_f, +st_grid.tau[k],
                                     d_tmp_mo, d_go);
        build_thc_green_real<double>(dev, sp[s].d_xv, sp[s].d_ev, sp[s].nvirt, nmu, sp[s].mu_f, -st_grid.tau[k],
                                     d_tmp_mo, d_gv);
        const double sf = sp[s].spin_factor;
        parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_pk[idx] += sf * d_go[idx] * d_gv[idx]; });
      }
      h_ptau[k].resize(static_cast<std::size_t>(nmu2));
      dev.download(h_ptau[k].data(), d_pk, static_cast<std::size_t>(nmu2) * sizeof(double));
    }
  }

  std::vector<ThcLowRankFactor<double>> xring_factors(need_xring ? nomega : 0);
  double* d_work_vn = exact_small_occ ? ar.alloc<double>(static_cast<i64>(max_col) * nmu) : nullptr;
  double* d_pk_stage = exact_small_occ ? nullptr : ar.alloc<double>(nmu2);

  for (int m = 0; m < nomega; ++m) {
    const double scale = weights[m] / kTwoPi;
    dev.zero(d_chi0, static_cast<std::size_t>(nmu2) * sizeof(double));
    if (exact_small_occ) {
      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        accum_thc_chi0_direct(dev, sp[s].d_xo, sp[s].d_xv, sp[s].d_eo, sp[s].d_ev, sp[s].nocc, sp[s].nvirt, nmu,
                              omegas[m], sp[s].spin_factor, d_work_vn, d_chi0);
      }
    } else {
      for (int k = 0; k < ntau; ++k) {
        const double gmk = st_grid.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
        if (gmk == 0.0) continue;
        dev.upload(d_pk_stage, h_ptau[k].data(), static_cast<std::size_t>(nmu2) * sizeof(double));
        parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_chi0[idx] += gmk * d_pk_stage[idx]; });
      }
    }
    symmetrize_inplace(dev, nmu, d_chi0);

    // A_m = Theta_lr @ chi0 (naux x nmu), Pi = A_m @ Theta_lr^T (naux x naux).
    thc_dgemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_chi0, nmu, 0.0, d_am, naux);
    thc_dgemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_am, naux, d_theta, naux, 0.0, d_pi, naux);
    symmetrize_inplace(dev, naux, d_pi);

    const double drpa_m = invert_spd_wc0_and_drpa(dev, naux, d_pi, d_work, d_m0, d_wc0);
    res.ec_drpa += scale * drpa_m;

    if (d_dz_lr) {
      // Exact dRPA derivative w.r.t. Z_lr: G_Z^{dRPA} -= (w_m / 2pi) * A_m^T @ M_0 @ A_m.
      thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_m0, naux, d_am, naux, 0.0, d_bm, naux);
      thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, -scale, d_am, naux, d_bm, naux, 1.0, d_dz_lr, nmu);
    }

    if (need_xring) {
      // Eigendecompose Pi = U diag(q) U^T for low-rank Ltilde_m AND exact Daleckii-Krein implicit xring adjoint!
      ArenaScope xsc(ar);
      double* d_u = ar.alloc<double>(nnaux);
      double* d_q = ar.alloc<double>(naux);
      dev.copy(d_u, d_pi, static_cast<std::size_t>(nnaux) * sizeof(double));
      dense_solver::syevd_real(dev, d_u, naux, d_q);

      std::vector<double> h_q(naux);
      dev.download(h_q.data(), d_q, static_cast<std::size_t>(naux) * sizeof(double));
      int p_start = naux;
      for (int p = 0; p < naux; ++p) {
        if (h_q[p] > 0.0 && delta_m_eval(h_q[p], xring_mode) > (exact_small_occ ? 0.0 : 1.0e-16)) {
          p_start = p;
          break;
        }
      }
      const int r_m = naux - p_start;
      xring_factors[m].freq_idx = m;
      xring_factors[m].rank = r_m;
      if (r_m > 0) {
        double* d_lm = ar.alloc<double>(static_cast<i64>(naux) * r_m);
        double* d_lt = ar.alloc<double>(static_cast<i64>(nmu) * r_m);
        const double* q_base = d_q + p_start;
        const double* u_base = d_u + static_cast<i64>(p_start) * naux;
        parallel_for(dev, static_cast<i64>(naux) * r_m, [=] __device__(i64 idx) {
          const int c = static_cast<int>(idx / naux);
          const double qp = q_base[c] > 0.0 ? q_base[c] : 0.0;
          d_lm[idx] = u_base[idx] * sqrt(delta_m_eval(qp, xring_mode));
        });
        thc_dgemm(dev, 'T', 'N', nmu, r_m, naux, 1.0, d_theta, naux, d_lm, naux, 0.0, d_lt, nmu);
        xring_factors[m].data.resize(static_cast<std::size_t>(nmu) * r_m);
        dev.download(xring_factors[m].data.data(), d_lt, static_cast<std::size_t>(nmu) * r_m * sizeof(double));
      }

      // Compute Z0_pos = Theta @ T_tot @ Theta^T (note Z0_tot = -Z0_pos), Zt = U^T @ Z0_pos @ U.
      double* d_T = ar.alloc<double>(nmu2);
      double* d_thT = ar.alloc<double>(static_cast<i64>(naux) * nmu);
      double* d_z0 = ar.alloc<double>(nnaux);
      double* d_zt = ar.alloc<double>(nnaux);
      double* d_fmat = ar.alloc<double>(nnaux);
      double* d_tmp = ar.alloc<double>(nnaux);
      dev.upload(d_T, h_T_tot[m].data(), static_cast<std::size_t>(nmu2) * sizeof(double));
      thc_dgemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_T, nmu, 0.0, d_thT, naux);
      thc_dgemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_thT, naux, d_theta, naux, 0.0, d_z0, naux);
      symmetrize_inplace(dev, naux, d_z0);
      thc_dgemm(dev, 'T', 'N', naux, naux, naux, 1.0, d_u, naux, d_z0, naux, 0.0, d_tmp, naux);
      thc_dgemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 0.0, d_zt, naux);
      symmetrize_inplace(dev, naux, d_zt);

      // Implicit dWc0 = U @ (dm_dd1(q_p, q_q) o (-Zt)) @ U^T -> add directly to d_wc0!
      parallel_for(dev, nnaux, [=] __device__(i64 idx) {
        const i64 p = idx % naux;
        const i64 q = idx / naux;
        d_fmat[idx] = -delta_m_dd1(d_q[p], d_q[q], xring_mode) * d_zt[idx];
      });
      thc_dgemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_u, naux, d_fmat, naux, 0.0, d_tmp, naux);
      thc_dgemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 1.0, d_wc0, naux);
      symmetrize_inplace(dev, naux, d_wc0);

      if (d_dz_lr) {
        // Exact non-commuting matrix derivative of -scale * Tr[DeltaM(Pi) Theta T_tot Theta^T] w.r.t. Z_lr:
        //   dZ_lr -= scale * (A_m^T F_2 A_m + A_m^T F_1 (Theta T_tot) + (Theta T_tot)^T F_1 A_m)
        // where F_1 = psi(Pi) = U diag(psi(q)) U^T and F_2 = U (psi_dd1(q_p, q_q) o Zt) U^T.
        parallel_for(dev, nnaux, [=] __device__(i64 idx) {
          const i64 p = idx % naux;
          const i64 q = idx / naux;
          d_fmat[idx] = psi_dd1(d_q[p], d_q[q], xring_mode) * d_zt[idx];
        });
        thc_dgemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_u, naux, d_fmat, naux, 0.0, d_tmp, naux);
        thc_dgemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 0.0, d_z0, naux);
        thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_z0, naux, d_am, naux, 0.0, d_bm, naux);
        thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, -scale, d_am, naux, d_bm, naux, 1.0, d_dz_lr, nmu);

        // F_1 = U diag(psi(q)) U^T -> reuse d_z0
        parallel_for(dev, nnaux, [=] __device__(i64 idx) {
          const i64 q = idx / naux;
          d_tmp[idx] = d_u[idx] * psi_eval(d_q[q], xring_mode);
        });
        thc_dgemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 0.0, d_z0, naux);
        thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_z0, naux, d_thT, naux, 0.0, d_bm, naux);
        thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, -scale, d_am, naux, d_bm, naux, 1.0, d_dz_lr, nmu);
        thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, -scale, d_bm, naux, d_am, naux, 1.0, d_dz_lr, nmu);
      }
    }

    // Pull total Wc0 (+ implicit xring dWc0) back to THC grid space: Wc_grid = Theta^T Wc0 Theta.
    thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_wc0, naux, d_theta, naux, 0.0, d_bm, naux);
    thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, naux, d_bm, naux, 0.0, d_wc_grid, nmu);
    symmetrize_inplace(dev, nmu, d_wc_grid);

    if (exact_small_occ) {
      for (int s = 0; s < nspin; ++s) grad_accum_wc_grid_direct(dev, nmu, omegas[m], scale, d_wc_grid, sp[s], need_dx);
    } else if (omega_on_dev) {
      for (int k = 0; k < ntau; ++k) {
        const double w_gmk = scale * st_grid.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
        if (w_gmk == 0.0) continue;
        double* dst = d_omega_all + static_cast<i64>(k) * nmu2;
        parallel_for(dev, nmu2, [=] __device__(i64 idx) { dst[idx] += w_gmk * d_wc_grid[idx]; });
      }
    } else {
      dev.download(h_wc_tmp.data(), d_wc_grid, static_cast<std::size_t>(nmu2) * sizeof(double));
      for (int k = 0; k < ntau; ++k) {
        const double w_gmk = scale * st_grid.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
        if (w_gmk == 0.0) continue;
        double* dst = h_omega_all.data() + static_cast<std::size_t>(k) * nmu2;
        for (i64 q = 0; q < nmu2; ++q) dst[q] += w_gmk * h_wc_tmp[q];
      }
    }
  }

  // O(N^3) smooth matrix-exponential Frechet derivative for P0_oo, P0_vv, and d_dx_ao from Omega_k!
  if (!exact_small_occ) {
    ArenaScope fsc(ar);
    double* d_om_k = omega_on_dev ? nullptr : ar.alloc<double>(nmu2);
    double* d_go = ar.alloc<double>(nmu2);
    double* d_gv = ar.alloc<double>(nmu2);
    double* d_mk = ar.alloc<double>(nmu2);
    double* d_tmp_mo = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
    double* d_h_mat = ar.alloc<double>(static_cast<i64>(max_col) * max_col);

    for (int k = 0; k < ntau; ++k) {
      const double tau_k = st_grid.tau[k];
      const double* om_k = nullptr;
      if (omega_on_dev) {
        om_k = d_omega_all + static_cast<i64>(k) * nmu2;
      } else {
        dev.upload(d_om_k, h_omega_all.data() + static_cast<std::size_t>(k) * nmu2,
                   static_cast<std::size_t>(nmu2) * sizeof(double));
        om_k = d_om_k;
      }
      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        const int nocc = sp[s].nocc, nvirt = sp[s].nvirt;
        const double sf = sp[s].spin_factor;
        const double mu_f = sp[s].mu_f;
        const double* d_xo = sp[s].d_xo;
        const double* d_xv = sp[s].d_xv;
        const double* d_eo = sp[s].d_eo;
        const double* d_ev = sp[s].d_ev;

        build_thc_green_real<double>(dev, d_xo, d_eo, nocc, nmu, mu_f, +tau_k, d_tmp_mo, d_go);
        build_thc_green_real<double>(dev, d_xv, d_ev, nvirt, nmu, mu_f, -tau_k, d_tmp_mo, d_gv);

        // Virtual block: M^v_k = Omega_k o G^o(tau_k)
        if (sp[s].d_p0_vv || need_dx) {
          parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = om_k[idx] * d_go[idx]; });
          thc_dgemm(dev, 'N', 'N', nvirt, nmu, nmu, 1.0, d_xv, nvirt, d_mk, nmu, 0.0, d_tmp_mo, nvirt);
          if (sp[s].d_p0_vv) {
            thc_dgemm(dev, 'N', 'T', nvirt, nvirt, nmu, 1.0, d_tmp_mo, nvirt, d_xv, nvirt, 0.0, d_h_mat, nvirt);
            double* p0_vv = sp[s].d_p0_vv;
            parallel_for(dev, static_cast<i64>(nvirt) * nvirt, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              const int ap = static_cast<int>(idx / nvirt);
              p0_vv[idx] += sf * exp_dd1_hd(d_ev[a] - mu_f, d_ev[ap] - mu_f, -tau_k) * d_h_mat[idx];
            });
          }
          if (need_dx) {
            double* gxv = sp[s].d_gxv;
            parallel_for(dev, static_cast<i64>(nvirt) * nmu, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nvirt);
              gxv[idx] += 2.0 * sf * exp(-tau_k * (d_ev[a] - mu_f)) * d_tmp_mo[idx];
            });
          }
        }
        // Occupied block: M^o_k = Omega_k o G^v(tau_k)
        if (sp[s].d_p0_oo || need_dx) {
          parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = om_k[idx] * d_gv[idx]; });
          thc_dgemm(dev, 'N', 'N', nocc, nmu, nmu, 1.0, d_xo, nocc, d_mk, nmu, 0.0, d_tmp_mo, nocc);
          if (sp[s].d_p0_oo) {
            thc_dgemm(dev, 'N', 'T', nocc, nocc, nmu, 1.0, d_tmp_mo, nocc, d_xo, nocc, 0.0, d_h_mat, nocc);
            double* p0_oo = sp[s].d_p0_oo;
            parallel_for(dev, static_cast<i64>(nocc) * nocc, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % nocc);
              const int ip = static_cast<int>(idx / nocc);
              p0_oo[idx] += sf * exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * d_h_mat[idx];
            });
          }
          if (need_dx) {
            double* gxo = sp[s].d_gxo;
            parallel_for(dev, static_cast<i64>(nocc) * nmu, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % nocc);
              gxo[idx] += 2.0 * sf * exp(+tau_k * (d_eo[i] - mu_f)) * d_tmp_mo[idx];
            });
          }
        }
      }
    }
  }

  // Piece 2 explicit derivatives + Piece 1 (EX2) energy & derivatives when xring_mode > 0.
  if (need_xring) {
    ArenaScope p2sc(ar);
    double* d_lt_col = ar.alloc<double>(nmu);
    double* d_D = ar.alloc<double>(static_cast<i64>(nmu) * max_col);
    double* d_Bt = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_Y = ar.alloc<double>(static_cast<i64>(nmu) * max_col);
    double* d_S = ar.alloc<double>(nmu2);
    double* d_R = ar.alloc<double>(nmu2);
    double* d_Kp = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_tmp_o = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
    double* d_tmp_v = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
    double* d_kr = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_ki = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_br = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_bi = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_pmat = ar.alloc<double>(static_cast<i64>(max_col) * max_col);

    for (int s = 0; s < nspin; ++s) {
      if (!sp[s].active()) continue;
      const int nocc = sp[s].nocc, nvirt = sp[s].nvirt;
      const double sf = sp[s].spin_factor;
      const double* d_xo = sp[s].d_xo;
      const double* d_xv = sp[s].d_xv;
      const double* d_eo = sp[s].d_eo;
      const double* d_ev = sp[s].d_ev;

      for (const auto& f : xring_factors) {
        if (f.rank <= 0) continue;
        const int m = f.freq_idx;
        const double w = omegas[m];
        const double w2 = w * w;
        const double scale = weights[m] / kTwoPi;
        for (int c = 0; c < f.rank; ++c) {
          dev.upload(d_lt_col, f.data.data() + static_cast<i64>(c) * nmu, static_cast<std::size_t>(nmu) * sizeof(double));
          // D[g, i] = Ltilde[g] * X_o[i, g]  (nmu x nocc)
          parallel_for(dev, static_cast<i64>(nmu) * nocc, [=] __device__(i64 idx) {
            const int g = static_cast<int>(idx % nmu);
            const int i = static_cast<int>(idx / nmu);
            d_D[idx] = d_lt_col[g] * d_xo[i + static_cast<i64>(nocc) * g];
          });
          // Btilde[a, i] = (X_v @ D)[a, i]  (nvirt x nocc)
          thc_dgemm(dev, 'N', 'N', nvirt, nocc, nmu, 1.0, d_xv, nvirt, d_D, nmu, 0.0, d_Bt, nvirt);
          // Scale -> fBt[a, i] (store scaled in d_br temporarily, keep raw Btilde in d_Bt!)
          parallel_for(dev, static_cast<i64>(nvirt) * nocc, [=] __device__(i64 idx) {
            const int a = static_cast<int>(idx % nvirt);
            const int i = static_cast<int>(idx / nvirt);
            const double d = d_ev[a] - d_eo[i];
            const double fi = (d > 1.0e-14) ? ((2.0 * d) / (d * d + w2)) : 0.0;
            d_br[idx] = d_Bt[idx] * fi;
          });
          // Y[h, i] = (X_v^T @ fBt)[h, i]  (nmu x nocc)
          thc_dgemm(dev, 'T', 'N', nmu, nocc, nvirt, 1.0, d_xv, nvirt, d_br, nvirt, 0.0, d_Y, nmu);
          // S[g, h] = sum_i X_o[i, g] * Y[h, i] = (X_o^T @ Y^T)[g, h]
          thc_dgemm(dev, 'T', 'T', nmu, nmu, nocc, 1.0, d_xo, nocc, d_Y, nmu, 0.0, d_S, nmu);

          const auto s_val = reduce_sum<1>(dev, nmu2, [=] __device__(i64 idx, double* acc) {
            const i64 g = idx % nmu;
            const i64 h = idx / nmu;
            acc[0] += d_zlr[idx] * d_S[idx] * d_S[h + static_cast<i64>(nmu) * g];
          });
          res.ec_xring -= sf * scale * s_val[0];

          if (d_dz_lr) {
            parallel_for(dev, nmu2, [=] __device__(i64 idx) {
              const i64 g = idx % nmu;
              const i64 h = idx / nmu;
              d_dz_lr[idx] -= sf * scale * d_S[idx] * d_S[h + static_cast<i64>(nmu) * g];
            });
          }

          if (sp[s].d_p0_vv || sp[s].d_p0_oo || need_dx) {
            // R[g, h] = Z_lr[g, h] * S[h, g]  (nmu x nmu)
            parallel_for(dev, nmu2, [=] __device__(i64 idx) {
              const i64 g = idx % nmu;
              const i64 h = idx / nmu;
              d_R[idx] = d_zlr[idx] * d_S[h + static_cast<i64>(nmu) * g];
            });
            // RXv = X_v @ R^T  (nvirt x nmu): (RXv)[a, g] = sum_h X_v[a, h] R[g, h]
            thc_dgemm(dev, 'N', 'T', nvirt, nmu, nmu, 1.0, d_xv, nvirt, d_R, nmu, 0.0, d_tmp_v, nvirt);
            // K^p[a, i] = (RXv @ X_o^T)[a, i] = sum_{g, h} X_o[i, g] R[g, h] X_v[a, h]  (nvirt x nocc)
            thc_dgemm(dev, 'N', 'T', nvirt, nocc, nmu, 1.0, d_tmp_v, nvirt, d_xo, nocc, 0.0, d_Kp, nvirt);

            if (sp[s].d_p0_vv || sp[s].d_p0_oo) {
              parallel_for(dev, static_cast<i64>(nvirt) * nocc, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nvirt);
                const int i = static_cast<int>(idx / nvirt);
                const double d = d_ev[a] - d_eo[i];
                const double inv = (d > 1.0e-14) ? (1.0 / (d * d + w2)) : 0.0;
                const double gr = d * inv;
                const double gi = w * inv;
                d_kr[idx] = d_Kp[idx] * gr;
                d_ki[idx] = d_Kp[idx] * gi;
                d_br[idx] = d_Bt[idx] * gr;
                d_bi[idx] = d_Bt[idx] * gi;
              });
              if (sp[s].d_p0_vv) {
                thc_dgemm(dev, 'N', 'T', nvirt, nvirt, nocc, +1.0, d_kr, nvirt, d_br, nvirt, 0.0, d_pmat, nvirt);
                thc_dgemm(dev, 'N', 'T', nvirt, nvirt, nocc, -1.0, d_ki, nvirt, d_bi, nvirt, 1.0, d_pmat, nvirt);
                double* p0_vv = sp[s].d_p0_vv;
                parallel_for(dev, static_cast<i64>(nvirt) * nvirt, [=] __device__(i64 idx) {
                  const int a = static_cast<int>(idx % nvirt);
                  const int ap = static_cast<int>(idx / nvirt);
                  p0_vv[idx] += (2.0 * sf * scale) *
                                (d_pmat[a + static_cast<i64>(nvirt) * ap] + d_pmat[ap + static_cast<i64>(nvirt) * a]);
                });
              }
              if (sp[s].d_p0_oo) {
                thc_dgemm(dev, 'T', 'N', nocc, nocc, nvirt, +1.0, d_kr, nvirt, d_br, nvirt, 0.0, d_pmat, nocc);
                thc_dgemm(dev, 'T', 'N', nocc, nocc, nvirt, -1.0, d_ki, nvirt, d_bi, nvirt, 1.0, d_pmat, nocc);
                double* p0_oo = sp[s].d_p0_oo;
                parallel_for(dev, static_cast<i64>(nocc) * nocc, [=] __device__(i64 idx) {
                  const int i = static_cast<int>(idx % nocc);
                  const int ip = static_cast<int>(idx / nocc);
                  p0_oo[idx] += (-2.0 * sf * scale) *
                                (d_pmat[i + static_cast<i64>(nocc) * ip] + d_pmat[ip + static_cast<i64>(nocc) * i]);
                });
              }
            }
            if (need_dx) {
              // Explicit X_o and X_v derivatives from S_{p, gh} and Btilde^p_{ia}:
              //   fBt[a, i] = f_ia Btilde[a, i] (recompute into d_br), fKp[a, i] = f_ia K^p[a, i] (into d_kr).
              parallel_for(dev, static_cast<i64>(nvirt) * nocc, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nvirt);
                const int i = static_cast<int>(idx / nvirt);
                const double d = d_ev[a] - d_eo[i];
                const double fi = (d > 1.0e-14) ? ((2.0 * d) / (d * d + w2)) : 0.0;
                d_br[idx] = d_Bt[idx] * fi;
                d_kr[idx] = d_Kp[idx] * fi;
              });
              // From S: G_Xo += -2 s scale * (fBt^T @ RXv), G_Xv += -2 s scale * (fBt @ (X_o @ R))
              thc_dgemm(dev, 'T', 'N', nocc, nmu, nvirt, -2.0 * sf * scale, d_br, nvirt, d_tmp_v, nvirt, 1.0,
                        sp[s].d_gxo, nocc);
              thc_dgemm(dev, 'N', 'N', nocc, nmu, nmu, 1.0, d_xo, nocc, d_R, nmu, 0.0, d_tmp_o, nocc);
              thc_dgemm(dev, 'N', 'N', nvirt, nmu, nocc, -2.0 * sf * scale, d_br, nvirt, d_tmp_o, nocc, 1.0, sp[s].d_gxv,
                        nvirt);
              // From Btilde: G_Xo[i, g] += -2 s scale * Ltilde[g] * (fKp^T @ X_v)[i, g]
              //              G_Xv[a, g] += -2 s scale * Ltilde[g] * (fKp @ X_o)[a, g]
              thc_dgemm(dev, 'T', 'N', nocc, nmu, nvirt, 1.0, d_kr, nvirt, d_xv, nvirt, 0.0, d_tmp_o, nocc);
              thc_dgemm(dev, 'N', 'N', nvirt, nmu, nocc, 1.0, d_kr, nvirt, d_xo, nocc, 0.0, d_tmp_v, nvirt);
              double* gxo = sp[s].d_gxo;
              double* gxv = sp[s].d_gxv;
              parallel_for(dev, static_cast<i64>(nocc) * nmu, [=] __device__(i64 idx) {
                const int g = static_cast<int>(idx / nocc);
                gxo[idx] += (-2.0 * sf * scale) * d_lt_col[g] * d_tmp_o[idx];
              });
              parallel_for(dev, static_cast<i64>(nvirt) * nmu, [=] __device__(i64 idx) {
                const int g = static_cast<int>(idx / nvirt);
                gxv[idx] += (-2.0 * sf * scale) * d_lt_col[g] * d_tmp_v[idx];
              });
            }
          }
        }
      }
      res.ec_xring += grad_xring_piece1_spin(dev, nmu, d_zlr, sp[s], omegas, weights, nomega, exact_small_occ,
                                             exact_small_occ ? nullptr : &st_grid, d_dz_lr, need_dx);
    }
  }

  // Finalize: symmetrize d_dz_lr, assemble d_dx_ao = sum_s (C_o G_Xo + C_v G_Xv), download P0_oo / P0_vv.
  if (d_dz_lr) symmetrize_inplace(dev, nmu, d_dz_lr);
  for (int s = 0; s < nspin; ++s) {
    if (!sp[s].active()) continue;
    if (need_dx) {
      thc_dgemm(dev, 'N', 'N', nao, nmu, sp[s].nocc, 1.0, sp[s].d_co, nao, sp[s].d_gxo, sp[s].nocc, 1.0, d_dx_ao, nao);
      thc_dgemm(dev, 'N', 'N', nao, nmu, sp[s].nvirt, 1.0, sp[s].d_cv, nao, sp[s].d_gxv, sp[s].nvirt, 1.0, d_dx_ao, nao);
    }
    if (sp[s].d_p0_oo && sp[s].h_p0_oo) {
      symmetrize_inplace(dev, sp[s].nocc, sp[s].d_p0_oo);
      dev.download(sp[s].h_p0_oo, sp[s].d_p0_oo, static_cast<std::size_t>(sp[s].nocc) * sp[s].nocc * sizeof(double));
    }
    if (sp[s].d_p0_vv && sp[s].h_p0_vv) {
      symmetrize_inplace(dev, sp[s].nvirt, sp[s].d_p0_vv);
      dev.download(sp[s].h_p0_vv, sp[s].d_p0_vv, static_cast<std::size_t>(sp[s].nvirt) * sp[s].nvirt * sizeof(double));
    }
  }
  dev.sync();
  return res;
}

// ============================================================================
// DELIVERABLE 4B: Theorem-3 O(N^3) AO-LS-THC GIAO NMR Magnetic Response
// ============================================================================

// Deterministic block-per-pair kernel for degenerate pairs (p < q, |e[p] - e[q]| <= kDegTol)
// in the exact 2nd Frechet derivative of exp(beta * (F - mu_f I)):
//   P1[p, q] += spin_scale * sum_r exp_dd2(e[p]-mu_f, e[r]-mu_f, e[q]-mu_f; beta) * (H[p, r] F1[r, q] + F1[p, r] H[r, q]).
// All matrices are column-major on device; output P1 is strictly antisymmetric.
__global__ LDFT_HIP_BOUNDS(256) void thc_nmr_deg_dd2_kernel(
    int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list, int n, double mu_f, double beta,
    double spin_scale, const double* __restrict__ d_e, const double* __restrict__ d_h, const double* __restrict__ d_f1,
    double* __restrict__ d_p1) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 n64 = n;
  const double ep = d_e[p] - mu_f;
  const double eq = d_e[q] - mu_f;
  double acc = 0.0;
  for (int r = threadIdx.x; r < n; r += blockDim.x) {
    const double er = d_e[r] - mu_f;
    const double d2 = exp_dd2_hd(ep, er, eq, beta);
    const double term = d_h[p + r * n64] * d_f1[r + q * n64] + d_f1[p + r * n64] * d_h[r + q * n64];
    acc += d2 * term;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = spin_scale * smem[0];
    d_p1[p + q * n64] += val;
    d_p1[q + p * n64] -= val;
  }
}

// Compute exact same-block 2nd Frechet derivative contribution to antisymmetric col-major d_p1 (n x n)
// using 2 GEMMs for separated pairs (|e[p] - e[q]| > kDegTol) + sparse thc_nmr_deg_dd2_kernel for degenerate pairs.
inline void apply_frechet_dd2_same_block(Device& dev, int n, double mu_f, double beta, double spin_scale,
                                         const double* d_e, const double* d_h, const double* d_f1,
                                         const int* d_deg_p, const int* d_deg_q, int n_deg, double* d_p1) {
  if (n <= 1) return;
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  ArenaScope sc(dev.arena());
  double* d_a = dev.arena().alloc<double>(nn);
  double* d_b = dev.arena().alloc<double>(nn);
  double* d_t1 = dev.arena().alloc<double>(nn);
  double* d_t2 = dev.arena().alloc<double>(nn);

  // A = D1 o H (sym), B = D1 o F1 (antisym)
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    const double d1 = exp_dd1_hd(d_e[p] - mu_f, d_e[q] - mu_f, beta);
    d_a[idx] = d1 * d_h[idx];
    d_b[idx] = d1 * d_f1[idx];
  });
  // T1 = A @ F1, T2 = B @ H -> separated P1[p, q] += spin_scale * ((T1 + T1^T) + (T2 + T2^T)) / (e[p] - e[q]).
  thc_dgemm(dev, 'N', 'N', n, n, n, 1.0, d_a, n, d_f1, n, 0.0, d_t1, n);
  thc_dgemm(dev, 'N', 'N', n, n, n, 1.0, d_b, n, d_h, n, 0.0, d_t2, n);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    const double de = d_e[p] - d_e[q];
    if (fabs(de) <= kDegTol) return;
    const i64 qp = q + p * n64;
    const double num = (d_t1[idx] + d_t1[qp]) + (d_t2[idx] + d_t2[qp]);
    d_p1[idx] += spin_scale * (num / de);
  });
  if (n_deg > 0) {
    thc_nmr_deg_dd2_kernel<<<n_deg, 256, 0, dev.stream()>>>(n_deg, d_deg_p, d_deg_q, n, mu_f, beta, spin_scale, d_e,
                                                            d_h, d_f1, d_p1);
    LDFT_CUDA(gpuGetLastError());
  }
}

struct NmrSpinInput {
  int nocc = 0;
  int nvirt = 0;
  double spin_factor = 1.0;
  double mu_f = 0.0;
  const double* h_co = nullptr;
  const double* h_cv = nullptr;
  const double* h_eo = nullptr;
  const double* h_ev = nullptr;
  const double* h_c1_o = nullptr;
  const double* h_c1_v = nullptr;
  const double* h_f1_oo = nullptr;
  const double* h_f1_vv = nullptr;
  double* h_p0_oo = nullptr;
  double* h_p0_vv = nullptr;
  double* h_p1_oo = nullptr;
  double* h_p1_vv = nullptr;

  double* d_co = nullptr;
  double* d_cv = nullptr;
  double* d_xo = nullptr;
  double* d_xv = nullptr;
  double* d_eo = nullptr;
  double* d_ev = nullptr;
  double* d_lo = nullptr;       // 3 x (nocc x nmu) col-major: X_mag_o - X1_o
  double* d_rv = nullptr;       // 3 x (nvirt x nmu) col-major: -X_mag_v + X1_v
  double* d_f1_oo_cm = nullptr; // 3 x (nocc x nocc) col-major antisym
  double* d_f1_vv_cm = nullptr; // 3 x (nvirt x nvirt) col-major antisym
  int* d_deg_op = nullptr;
  int* d_deg_oq = nullptr;
  int n_deg_o = 0;
  int* d_deg_vp = nullptr;
  int* d_deg_vq = nullptr;
  int n_deg_v = 0;
  double* d_p0_oo = nullptr;
  double* d_p0_vv = nullptr;
  double* d_p1_oo = nullptr;    // 3 x (nocc x nocc) col-major antisym
  double* d_p1_vv = nullptr;    // 3 x (nvirt x nvirt) col-major antisym
  double* d_gxo0 = nullptr;
  double* d_gxv0 = nullptr;
  double* d_gxo1 = nullptr;     // 3 x (nocc x nmu)
  double* d_gxv1 = nullptr;     // 3 x (nvirt x nmu)
  double* d_gxo_mag = nullptr;  // 3 x (nocc x nmu)
  double* d_gxv_mag = nullptr;  // 3 x (nvirt x nmu)
  bool active() const { return nocc > 0 && nvirt > 0; }
};

inline void upload_antisym_c_to_cm(Device& dev, int n, const double* h_c, double* d_cm) {
  const i64 nn = static_cast<i64>(n) * n;
  if (!h_c || nn <= 0) {
    dev.zero(d_cm, static_cast<std::size_t>(3 * nn) * sizeof(double));
    return;
  }
  std::vector<double> tmp(static_cast<std::size_t>(3 * nn), 0.0);
  for (int d = 0; d < 3; ++d) {
    const double* src = h_c + static_cast<std::size_t>(d) * nn;
    double* dst = tmp.data() + static_cast<std::size_t>(d) * nn;
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < n; ++c) {
        dst[r + static_cast<i64>(n) * c] = 0.5 * (src[static_cast<i64>(r) * n + c] - src[static_cast<i64>(c) * n + r]);
      }
    }
  }
  dev.upload(d_cm, tmp.data(), tmp.size() * sizeof(double));
}

inline void download_antisym_cm_to_c(Device& dev, int n, const double* d_cm, double* h_c) {
  const i64 nn = static_cast<i64>(n) * n;
  if (!h_c || nn <= 0) return;
  std::vector<double> tmp(static_cast<std::size_t>(3 * nn));
  dev.download(tmp.data(), d_cm, tmp.size() * sizeof(double));
  for (int d = 0; d < 3; ++d) {
    const double* src = tmp.data() + static_cast<std::size_t>(d) * nn;
    double* dst = h_c + static_cast<std::size_t>(d) * nn;
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < n; ++c) {
        dst[static_cast<i64>(r) * n + c] =
            0.5 * (src[r + static_cast<i64>(n) * c] - src[c + static_cast<i64>(n) * r]);
      }
    }
  }
}

inline void thc_nmr_response_impl(const GtoThc& thc, int nspin, NmrSpinInput* sp, const double* omegas,
                                  const double* weights, int nomega, bool need_mag, double* d_dz0_lr,
                                  double* d_dz1_lr, double* d_dx0_ao, double* d_dx1_ao, double* d_dx1_mag_ao) {
  Device& dev = thc.dev();
  const int nao = thc.nao();
  const int nmu = thc.nmu();
  const int naux = thc.naux_lr();
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const i64 nao_nmu = static_cast<i64>(nao) * nmu;

  if (d_dz0_lr) dev.zero(d_dz0_lr, static_cast<std::size_t>(nmu2) * sizeof(double));
  if (need_mag && d_dz1_lr) dev.zero(d_dz1_lr, static_cast<std::size_t>(3 * nmu2) * sizeof(double));
  if (d_dx0_ao) dev.zero(d_dx0_ao, static_cast<std::size_t>(nao_nmu) * sizeof(double));
  if (need_mag && d_dx1_ao) dev.zero(d_dx1_ao, static_cast<std::size_t>(3 * nao_nmu) * sizeof(double));
  if (need_mag && d_dx1_mag_ao) dev.zero(d_dx1_mag_ao, static_cast<std::size_t>(3 * nao_nmu) * sizeof(double));
  for (int s = 0; s < nspin; ++s) {
    if (sp[s].h_p0_oo && sp[s].nocc > 0)
      std::memset(sp[s].h_p0_oo, 0, static_cast<std::size_t>(sp[s].nocc) * sp[s].nocc * sizeof(double));
    if (sp[s].h_p0_vv && sp[s].nvirt > 0)
      std::memset(sp[s].h_p0_vv, 0, static_cast<std::size_t>(sp[s].nvirt) * sp[s].nvirt * sizeof(double));
    if (need_mag && sp[s].h_p1_oo && sp[s].nocc > 0)
      std::memset(sp[s].h_p1_oo, 0, static_cast<std::size_t>(3 * sp[s].nocc) * sp[s].nocc * sizeof(double));
    if (need_mag && sp[s].h_p1_vv && sp[s].nvirt > 0)
      std::memset(sp[s].h_p1_vv, 0, static_cast<std::size_t>(3 * sp[s].nvirt) * sp[s].nvirt * sizeof(double));
  }
  if (nomega <= 0) return;
  if (need_mag) {
    LDFT_REQUIRE(thc.has_mag(), "thc_nmr_response: GtoThc must be built with ThcOptions::build_mag = true");
  }

  bool any_act = false;
  double dmin_all = 1.0e300, dmax_all = 0.0;
  for (int s = 0; s < nspin; ++s) {
    if (sp[s].active()) {
      any_act = true;
      const GapInfo g = analyze_gaps(sp[s].h_eo, sp[s].nocc, sp[s].h_ev, sp[s].nvirt);
      sp[s].mu_f = g.mu_f;
      dmin_all = std::min(dmin_all, g.dmin);
      dmax_all = std::max(dmax_all, g.dmax);
    }
  }
  if (!any_act) return;

  // Build high-precision tau grid with BOTH cosine (2*D/(D^2+w^2)) and sine (w/(D^2+w^2)) transforms!
  const SpaceTimeGrid st =
      build_space_time_grid(dmin_all, dmax_all, omegas, nomega, /*need_sine=*/need_mag, /*high_prec=*/true);
  const int ntau = st.ntau;

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  DrainOnError drain{dev};
  const double* d_theta = thc.d_theta_lr();

  const bool need_dx0 = (d_dx0_ao != nullptr);
  const bool need_dx1 = need_mag && (d_dx1_ao != nullptr);
  const bool need_dxm = need_mag && (d_dx1_mag_ao != nullptr);

  int max_col = 1;
  for (int s = 0; s < nspin; ++s) {
    if (!sp[s].active()) continue;
    const int no = sp[s].nocc, nv = sp[s].nvirt;
    max_col = std::max({max_col, no, nv});
    sp[s].d_co = ar.alloc<double>(static_cast<i64>(nao) * no);
    sp[s].d_cv = ar.alloc<double>(static_cast<i64>(nao) * nv);
    sp[s].d_eo = ar.alloc<double>(no);
    sp[s].d_ev = ar.alloc<double>(nv);
    sp[s].d_xo = ar.alloc<double>(static_cast<i64>(no) * nmu);
    sp[s].d_xv = ar.alloc<double>(static_cast<i64>(nv) * nmu);
    dev.upload(sp[s].d_co, sp[s].h_co, static_cast<std::size_t>(nao) * no * sizeof(double));
    dev.upload(sp[s].d_cv, sp[s].h_cv, static_cast<std::size_t>(nao) * nv * sizeof(double));
    dev.upload(sp[s].d_eo, sp[s].h_eo, static_cast<std::size_t>(no) * sizeof(double));
    dev.upload(sp[s].d_ev, sp[s].h_ev, static_cast<std::size_t>(nv) * sizeof(double));
    thc.eval_mo(sp[s].d_co, no, sp[s].d_xo);
    thc.eval_mo(sp[s].d_cv, nv, sp[s].d_xv);
    if (sp[s].h_p0_oo) sp[s].d_p0_oo = ar.alloc_zero<double>(static_cast<i64>(no) * no);
    if (sp[s].h_p0_vv) sp[s].d_p0_vv = ar.alloc_zero<double>(static_cast<i64>(nv) * nv);
    if (need_dx0) {
      sp[s].d_gxo0 = ar.alloc_zero<double>(static_cast<i64>(no) * nmu);
      sp[s].d_gxv0 = ar.alloc_zero<double>(static_cast<i64>(nv) * nmu);
    }

    if (need_mag) {
      // Theorem 3 AO-LS-THC magnetic MO collocation:
      //   L^d_o = X_mag_o^d - X1_o^d  (3 x no x nmu)
      //   R^d_v = -X_mag_v^d + X1_v^d (3 x nv x nmu)
      const i64 no_nmu = static_cast<i64>(no) * nmu;
      const i64 nv_nmu = static_cast<i64>(nv) * nmu;
      sp[s].d_lo = ar.alloc<double>(3 * no_nmu);
      sp[s].d_rv = ar.alloc<double>(3 * nv_nmu);
      thc.eval_mo_mag(sp[s].d_co, no, sp[s].d_lo);
      thc.eval_mo_mag(sp[s].d_cv, nv, sp[s].d_rv);
      double* d_rv_p = sp[s].d_rv;
      parallel_for(dev, 3 * nv_nmu, [=] __device__(i64 idx) { d_rv_p[idx] = -d_rv_p[idx]; });
      if (sp[s].h_c1_o) {
        ArenaScope c1sc(ar);
        double* d_c1 = ar.alloc<double>(static_cast<i64>(nao) * no);
        double* d_x1 = ar.alloc<double>(no_nmu);
        for (int d = 0; d < 3; ++d) {
          dev.upload(d_c1, sp[s].h_c1_o + static_cast<std::size_t>(d) * nao * no,
                     static_cast<std::size_t>(nao) * no * sizeof(double));
          thc.eval_mo(d_c1, no, d_x1);
          double* lo_d = sp[s].d_lo + d * no_nmu;
          parallel_for(dev, no_nmu, [=] __device__(i64 idx) { lo_d[idx] -= d_x1[idx]; });
        }
      }
      if (sp[s].h_c1_v) {
        ArenaScope c1sc(ar);
        double* d_c1 = ar.alloc<double>(static_cast<i64>(nao) * nv);
        double* d_x1 = ar.alloc<double>(nv_nmu);
        for (int d = 0; d < 3; ++d) {
          dev.upload(d_c1, sp[s].h_c1_v + static_cast<std::size_t>(d) * nao * nv,
                     static_cast<std::size_t>(nao) * nv * sizeof(double));
          thc.eval_mo(d_c1, nv, d_x1);
          double* rv_d = sp[s].d_rv + d * nv_nmu;
          parallel_for(dev, nv_nmu, [=] __device__(i64 idx) { rv_d[idx] += d_x1[idx]; });
        }
      }
      sp[s].d_f1_oo_cm = ar.alloc<double>(static_cast<i64>(3) * no * no);
      sp[s].d_f1_vv_cm = ar.alloc<double>(static_cast<i64>(3) * nv * nv);
      upload_antisym_c_to_cm(dev, no, sp[s].h_f1_oo, sp[s].d_f1_oo_cm);
      upload_antisym_c_to_cm(dev, nv, sp[s].h_f1_vv, sp[s].d_f1_vv_cm);

      // Build degenerate orbital pair lists (p < q, |e[p] - e[q]| <= kDegTol) for exact 2nd Frechet derivatives.
      std::vector<int> op, oq, vp, vq;
      for (int i = 0; i < no; ++i)
        for (int j = i + 1; j < no; ++j)
          if (std::fabs(sp[s].h_eo[i] - sp[s].h_eo[j]) <= kDegTol) {
            op.push_back(i);
            oq.push_back(j);
          }
      for (int a = 0; a < nv; ++a)
        for (int b = a + 1; b < nv; ++b)
          if (std::fabs(sp[s].h_ev[a] - sp[s].h_ev[b]) <= kDegTol) {
            vp.push_back(a);
            vq.push_back(b);
          }
      sp[s].n_deg_o = static_cast<int>(op.size());
      if (sp[s].n_deg_o > 0) {
        sp[s].d_deg_op = ar.alloc<int>(sp[s].n_deg_o);
        sp[s].d_deg_oq = ar.alloc<int>(sp[s].n_deg_o);
        dev.upload(sp[s].d_deg_op, op.data(), op.size() * sizeof(int));
        dev.upload(sp[s].d_deg_oq, oq.data(), oq.size() * sizeof(int));
      }
      sp[s].n_deg_v = static_cast<int>(vp.size());
      if (sp[s].n_deg_v > 0) {
        sp[s].d_deg_vp = ar.alloc<int>(sp[s].n_deg_v);
        sp[s].d_deg_vq = ar.alloc<int>(sp[s].n_deg_v);
        dev.upload(sp[s].d_deg_vp, vp.data(), vp.size() * sizeof(int));
        dev.upload(sp[s].d_deg_vq, vq.data(), vq.size() * sizeof(int));
      }
      if (sp[s].h_p1_oo) sp[s].d_p1_oo = ar.alloc_zero<double>(static_cast<i64>(3) * no * no);
      if (sp[s].h_p1_vv) sp[s].d_p1_vv = ar.alloc_zero<double>(static_cast<i64>(3) * nv * nv);
      if (need_dx1) {
        sp[s].d_gxo1 = ar.alloc_zero<double>(3 * no_nmu);
        sp[s].d_gxv1 = ar.alloc_zero<double>(3 * nv_nmu);
      }
      if (need_dxm) {
        sp[s].d_gxo_mag = ar.alloc_zero<double>(3 * no_nmu);
        sp[s].d_gxv_mag = ar.alloc_zero<double>(3 * nv_nmu);
      }
    }
  }

  // Pass 1 (O(N_tau N^3)): build imaginary-time response kernels P0(tau_k) (sym) and P1[d](tau_k) (antisym)
  // so frequency-space Pi0(iw_m) and Pi1[d](iw_m) assemble in O(N_omega N_tau N_mu^2)!
  std::vector<std::vector<double>> h_p0_tau(ntau);
  std::vector<std::vector<double>> h_p1_tau(need_mag ? 3 * ntau : 0);
  {
    ArenaScope p1sc(ar);
    double* d_tmp_mo = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
    double* d_tmp_mat = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_go = ar.alloc<double>(nmu2);
    double* d_gv = ar.alloc<double>(nmu2);
    double* d_g_aux = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_p0 = ar.alloc<double>(nmu2);
    double* d_p1 = need_mag ? ar.alloc<double>(3 * nmu2) : nullptr;

    for (int k = 0; k < ntau; ++k) {
      const double tau_k = st.tau[k];
      dev.zero(d_p0, static_cast<std::size_t>(nmu2) * sizeof(double));
      if (need_mag) dev.zero(d_p1, static_cast<std::size_t>(3 * nmu2) * sizeof(double));

      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        const int no = sp[s].nocc, nv = sp[s].nvirt;
        const double sf = sp[s].spin_factor;
        const double mu_f = sp[s].mu_f;
        const double* d_xo = sp[s].d_xo;
        const double* d_xv = sp[s].d_xv;
        const double* d_eo = sp[s].d_eo;
        const double* d_ev = sp[s].d_ev;

        build_thc_green_real<double>(dev, d_xo, d_eo, no, nmu, mu_f, +tau_k, d_tmp_mo, d_go);
        build_thc_green_real<double>(dev, d_xv, d_ev, nv, nmu, mu_f, -tau_k, d_tmp_mo, d_gv);
        parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_p0[idx] += sf * d_go[idx] * d_gv[idx]; });

        if (need_mag) {
          for (int d = 0; d < 3; ++d) {
            double* p1_d = d_p1 + d * nmu2;
            const double* lo_d = sp[s].d_lo + d * static_cast<i64>(no) * nmu;
            const double* rv_d = sp[s].d_rv + d * static_cast<i64>(nv) * nmu;

            // (a) G^{o, L^d}[g, h] = sum_i L^d[i, g] exp(+tau*(eo[i]-mu_f)) X_o[i, h] -> add 2*s*antisym(G^{o,L} o G^v)
            parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % no);
              d_tmp_mo[idx] = lo_d[idx] * exp(+tau_k * (d_eo[i] - mu_f));
            });
            thc_dgemm(dev, 'T', 'N', nmu, nmu, no, 1.0, d_tmp_mo, no, d_xo, no, 0.0, d_g_aux, nmu);
            parallel_for(dev, nmu2, [=] __device__(i64 idx) {
              const i64 g = idx % nmu;
              const i64 h = idx / nmu;
              const i64 hg = h + static_cast<i64>(nmu) * g;
              p1_d[idx] += (2.0 * sf) * (d_g_aux[idx] - d_g_aux[hg]) * d_gv[idx];
            });

            // (b) G^{v, R^d}[g, h] = sum_a R^d[a, g] exp(-tau*(ev[a]-mu_f)) X_v[a, h] -> add 2*s*antisym(G^o o G^{v,R})
            parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nv);
              d_tmp_mo[idx] = rv_d[idx] * exp(-tau_k * (d_ev[a] - mu_f));
            });
            thc_dgemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_g_aux, nmu);
            parallel_for(dev, nmu2, [=] __device__(i64 idx) {
              const i64 g = idx % nmu;
              const i64 h = idx / nmu;
              const i64 hg = h + static_cast<i64>(nmu) * g;
              p1_d[idx] += (2.0 * sf) * d_go[idx] * (d_g_aux[idx] - d_g_aux[hg]);
            });

            // (c) F1_vv contribution: delta G^v = +X_v^T (exp_dd1(ev-mu, -tau) o F1_vv) X_v (already antisym;
            //     exp_dd1(..., -tau) carries the minus sign matching psi1_vv = -F1_vv * (2 g_r g_i)!)
            if (sp[s].h_f1_vv && nv > 1) {
              const double* f1v = sp[s].d_f1_vv_cm + d * static_cast<i64>(nv) * nv;
              parallel_for(dev, static_cast<i64>(nv) * nv, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                const int ap = static_cast<int>(idx / nv);
                d_tmp_mat[idx] = exp_dd1_hd(d_ev[a] - mu_f, d_ev[ap] - mu_f, -tau_k) * f1v[idx];
              });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nv, 1.0, d_tmp_mat, nv, d_xv, nv, 0.0, d_tmp_mo, nv);
              thc_dgemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_xv, nv, d_tmp_mo, nv, 0.0, d_g_aux, nmu);
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { p1_d[idx] += (2.0 * sf) * d_go[idx] * d_g_aux[idx]; });
            }

            // (d) F1_oo contribution: delta G^o = -X_o^T (exp_dd1(eo-mu, +tau) o F1_oo) X_o (already antisym!)
            if (sp[s].h_f1_oo && no > 1) {
              const double* f1o = sp[s].d_f1_oo_cm + d * static_cast<i64>(no) * no;
              parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                const int ip = static_cast<int>(idx / no);
                d_tmp_mat[idx] = -exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * f1o[idx];
              });
              thc_dgemm(dev, 'N', 'N', no, nmu, no, 1.0, d_tmp_mat, no, d_xo, no, 0.0, d_tmp_mo, no);
              thc_dgemm(dev, 'T', 'N', nmu, nmu, no, 1.0, d_xo, no, d_tmp_mo, no, 0.0, d_g_aux, nmu);
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { p1_d[idx] += (2.0 * sf) * d_g_aux[idx] * d_gv[idx]; });
            }
          }
        }
      }
      h_p0_tau[k].resize(static_cast<std::size_t>(nmu2));
      dev.download(h_p0_tau[k].data(), d_p0, static_cast<std::size_t>(nmu2) * sizeof(double));
      if (need_mag) {
        for (int d = 0; d < 3; ++d) {
          h_p1_tau[d * ntau + k].resize(static_cast<std::size_t>(nmu2));
          dev.download(h_p1_tau[d * ntau + k].data(), d_p1 + d * nmu2, static_cast<std::size_t>(nmu2) * sizeof(double));
        }
      }
    }
  }

  // Pass 2 (O(N_omega N^3)): for each frequency m, assemble (-chi0), (-chi1[d]), invert (I + Pi0) -> M0, Wc0,
  // form Wc1[d] = -M0 Pi1[d] M0, accumulate d_dz0_lr / d_dz1_lr, and transform Wc0_grid / Wc1_grid to tau-space
  // (Omega_k and Sigma1_k[d])!
  std::vector<std::vector<double>> h_omega_k(ntau);
  std::vector<std::vector<double>> h_sigma1_k(need_mag ? 3 * ntau : 0);
  for (int k = 0; k < ntau; ++k) h_omega_k[k].assign(static_cast<std::size_t>(nmu2), 0.0);
  if (need_mag)
    for (int idx = 0; idx < 3 * ntau; ++idx) h_sigma1_k[idx].assign(static_cast<std::size_t>(nmu2), 0.0);

  {
    ArenaScope p2sc(ar);
    double* d_chi0 = ar.alloc<double>(nmu2);
    double* d_chi1 = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_stage = ar.alloc<double>(nmu2);
    double* d_am0 = ar.alloc<double>(static_cast<i64>(naux) * nmu);
    double* d_am1 = need_mag ? ar.alloc<double>(static_cast<i64>(naux) * nmu) : nullptr;
    double* d_bm = ar.alloc<double>(static_cast<i64>(naux) * nmu);
    double* d_pi0 = ar.alloc<double>(nnaux);
    double* d_work = ar.alloc<double>(nnaux);
    double* d_m0 = ar.alloc<double>(nnaux);
    double* d_wc0 = ar.alloc<double>(nnaux);
    double* d_pi1 = need_mag ? ar.alloc<double>(nnaux) : nullptr;
    double* d_wc1 = need_mag ? ar.alloc<double>(nnaux) : nullptr;
    double* d_wc_grid = ar.alloc<double>(nmu2);
    std::vector<double> h_tmp(static_cast<std::size_t>(nmu2));

    for (int m = 0; m < nomega; ++m) {
      const double scale = weights[m] / kTwoPi;
      dev.zero(d_chi0, static_cast<std::size_t>(nmu2) * sizeof(double));
      for (int k = 0; k < ntau; ++k) {
        const double gmk = st.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
        if (gmk == 0.0) continue;
        dev.upload(d_stage, h_p0_tau[k].data(), static_cast<std::size_t>(nmu2) * sizeof(double));
        parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_chi0[idx] += gmk * d_stage[idx]; });
      }
      symmetrize_inplace(dev, nmu, d_chi0);
      thc_dgemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_chi0, nmu, 0.0, d_am0, naux);
      thc_dgemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_am0, naux, d_theta, naux, 0.0, d_pi0, naux);
      symmetrize_inplace(dev, naux, d_pi0);

      (void)invert_spd_wc0_and_drpa(dev, naux, d_pi0, d_work, d_m0, d_wc0);
      if (d_dz0_lr) {
        thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_m0, naux, d_am0, naux, 0.0, d_bm, naux);
        thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, -scale, d_am0, naux, d_bm, naux, 1.0, d_dz0_lr, nmu);
      }

      // Wc0_grid = Theta^T @ Wc0 @ Theta -> transform to Omega_k
      thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_wc0, naux, d_theta, naux, 0.0, d_bm, naux);
      thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, naux, d_bm, naux, 0.0, d_wc_grid, nmu);
      symmetrize_inplace(dev, nmu, d_wc_grid);
      dev.download(h_tmp.data(), d_wc_grid, static_cast<std::size_t>(nmu2) * sizeof(double));
      for (int k = 0; k < ntau; ++k) {
        const double wg = scale * st.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
        if (wg == 0.0) continue;
        double* dst = h_omega_k[k].data();
        for (i64 q = 0; q < nmu2; ++q) dst[q] += wg * h_tmp[q];
      }

      if (need_mag) {
        for (int d = 0; d < 3; ++d) {
          dev.zero(d_chi1, static_cast<std::size_t>(nmu2) * sizeof(double));
          for (int k = 0; k < ntau; ++k) {
            const double smk = st.sigma_sin[static_cast<std::size_t>(m) * ntau + k];
            if (smk == 0.0) continue;
            dev.upload(d_stage, h_p1_tau[d * ntau + k].data(), static_cast<std::size_t>(nmu2) * sizeof(double));
            parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_chi1[idx] += smk * d_stage[idx]; });
          }
          antisymmetrize_inplace(dev, nmu, d_chi1);
          // A_m1 = Theta @ (-chi1), Pi1 = A_m1 @ Theta^T (antisym)
          thc_dgemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_chi1, nmu, 0.0, d_am1, naux);
          thc_dgemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_am1, naux, d_theta, naux, 0.0, d_pi1, naux);
          antisymmetrize_inplace(dev, naux, d_pi1);
          // Wc1 = -M0 @ Pi1 @ M0 (antisym)
          thc_dgemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_m0, naux, d_pi1, naux, 0.0, d_work, naux);
          thc_dgemm(dev, 'N', 'N', naux, naux, naux, -1.0, d_work, naux, d_m0, naux, 0.0, d_wc1, naux);
          antisymmetrize_inplace(dev, naux, d_wc1);

          if (d_dz1_lr) {
            double* dz1_d = d_dz1_lr + d * nmu2;
            // dZ1_lr[d] -= scale * (A_m0^T Wc1 A_m0 + A_m0^T M0 A_m1 - A_m1^T M0 A_m0)
            thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_wc1, naux, d_am0, naux, 0.0, d_bm, naux);
            thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, -scale, d_am0, naux, d_bm, naux, 1.0, dz1_d, nmu);
            thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_m0, naux, d_am1, naux, 0.0, d_bm, naux);
            thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, -scale, d_am0, naux, d_bm, naux, 1.0, dz1_d, nmu);
            thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_m0, naux, d_am0, naux, 0.0, d_bm, naux);
            thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, +scale, d_am1, naux, d_bm, naux, 1.0, dz1_d, nmu);
          }

          // Wc1_grid = Theta^T @ Wc1 @ Theta (antisym) -> transform to Sigma1_k[d]
          thc_dgemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_wc1, naux, d_theta, naux, 0.0, d_bm, naux);
          thc_dgemm(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, naux, d_bm, naux, 0.0, d_wc_grid, nmu);
          antisymmetrize_inplace(dev, nmu, d_wc_grid);
          dev.download(h_tmp.data(), d_wc_grid, static_cast<std::size_t>(nmu2) * sizeof(double));
          for (int k = 0; k < ntau; ++k) {
            const double ws = scale * st.sigma_sin[static_cast<std::size_t>(m) * ntau + k];
            if (ws == 0.0) continue;
            double* dst = h_sigma1_k[d * ntau + k].data();
            for (i64 q = 0; q < nmu2; ++q) dst[q] += ws * h_tmp[q];
          }
        }
      }
    }
  }

  // Pass 3 (O(N_tau N^3)): Assemble P0_oo, P0_vv, P1_oo[3], P1_vv[3], d_dx0_ao, d_dx1_ao[3], d_dx1_mag_ao[3]!
  {
    ArenaScope p3sc(ar);
    double* d_om_k = ar.alloc<double>(nmu2);
    double* d_sig_k = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_go = ar.alloc<double>(nmu2);
    double* d_gv = ar.alloc<double>(nmu2);
    double* d_mk = ar.alloc<double>(nmu2);
    double* d_g_aux = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_tmp_mo = ar.alloc<double>(static_cast<i64>(max_col) * nmu);
    double* d_tmp_mo2 = need_mag ? ar.alloc<double>(static_cast<i64>(max_col) * nmu) : nullptr;
    double* d_h_mat = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_m_mat = need_mag ? ar.alloc<double>(static_cast<i64>(max_col) * max_col) : nullptr;

    for (int k = 0; k < ntau; ++k) {
      const double tau_k = st.tau[k];
      dev.upload(d_om_k, h_omega_k[k].data(), static_cast<std::size_t>(nmu2) * sizeof(double));

      for (int s = 0; s < nspin; ++s) {
        if (!sp[s].active()) continue;
        const int no = sp[s].nocc, nv = sp[s].nvirt;
        const double sf = sp[s].spin_factor;
        const double mu_f = sp[s].mu_f;
        const double* d_xo = sp[s].d_xo;
        const double* d_xv = sp[s].d_xv;
        const double* d_eo = sp[s].d_eo;
        const double* d_ev = sp[s].d_ev;

        build_thc_green_real<double>(dev, d_xo, d_eo, no, nmu, mu_f, +tau_k, d_tmp_mo, d_go);
        build_thc_green_real<double>(dev, d_xv, d_ev, nv, nmu, mu_f, -tau_k, d_tmp_mo, d_gv);

        // --- Ground-state Virtual block (H^v_k = X_v (Omega_k o G^o) X_v^T) ---
        if (sp[s].d_p0_vv || sp[s].d_p1_vv || need_dx0 || need_dx1) {
          parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_go[idx]; });
          thc_dgemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_mk, nmu, 0.0, d_tmp_mo, nv);
          if (sp[s].d_p0_vv || (need_mag && sp[s].d_p1_vv && sp[s].h_f1_vv)) {
            thc_dgemm(dev, 'N', 'T', nv, nv, nmu, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_h_mat, nv);
            symmetrize_inplace(dev, nv, d_h_mat);
            if (sp[s].d_p0_vv) {
              double* p0_vv = sp[s].d_p0_vv;
              parallel_for(dev, static_cast<i64>(nv) * nv, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                const int ap = static_cast<int>(idx / nv);
                p0_vv[idx] += sf * exp_dd1_hd(d_ev[a] - mu_f, d_ev[ap] - mu_f, -tau_k) * d_h_mat[idx];
              });
            }
            if (need_mag && sp[s].d_p1_vv && sp[s].h_f1_vv && nv > 1) {
              // Same-block 2nd Frechet derivative for F1_vv -> P1_vv[d]
              for (int d = 0; d < 3; ++d) {
                apply_frechet_dd2_same_block(dev, nv, mu_f, -tau_k, sf, d_ev, d_h_mat,
                                             sp[s].d_f1_vv_cm + d * static_cast<i64>(nv) * nv, sp[s].d_deg_vp,
                                             sp[s].d_deg_vq, sp[s].n_deg_v,
                                             sp[s].d_p1_vv + d * static_cast<i64>(nv) * nv);
              }
            }
          }
          if (need_dx0) {
            double* gxv0 = sp[s].d_gxv0;
            parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nv);
              gxv0[idx] += 2.0 * sf * exp(-tau_k * (d_ev[a] - mu_f)) * d_tmp_mo[idx];
            });
          }
          if (need_dx1 && sp[s].h_f1_vv && nv > 1) {
            // Same-block chi1_vv -> gxv1[d]: -sf * (exp_dd1(ev-mu, -tau) o F1_vv) @ [X_v (Omega_k o G^o)]
            for (int d = 0; d < 3; ++d) {
              const double* f1v = sp[s].d_f1_vv_cm + d * static_cast<i64>(nv) * nv;
              parallel_for(dev, static_cast<i64>(nv) * nv, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                const int c = static_cast<int>(idx / nv);
                d_m_mat[idx] = exp_dd1_hd(d_ev[a] - mu_f, d_ev[c] - mu_f, -tau_k) * f1v[idx];
              });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nv, -sf, d_m_mat, nv, d_tmp_mo, nv, 1.0,
                        sp[s].d_gxv1 + d * static_cast<i64>(nv) * nmu, nv);
            }
          }
        }

        // --- Ground-state Occupied block (H^o_k = X_o (Omega_k o G^v) X_o^T) ---
        if (sp[s].d_p0_oo || sp[s].d_p1_oo || need_dx0 || need_dx1) {
          parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_gv[idx]; });
          thc_dgemm(dev, 'N', 'N', no, nmu, nmu, 1.0, d_xo, no, d_mk, nmu, 0.0, d_tmp_mo, no);
          if (sp[s].d_p0_oo || (need_mag && sp[s].d_p1_oo && sp[s].h_f1_oo)) {
            thc_dgemm(dev, 'N', 'T', no, no, nmu, 1.0, d_tmp_mo, no, d_xo, no, 0.0, d_h_mat, no);
            symmetrize_inplace(dev, no, d_h_mat);
            if (sp[s].d_p0_oo) {
              double* p0_oo = sp[s].d_p0_oo;
              parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                const int ip = static_cast<int>(idx / no);
                p0_oo[idx] += sf * exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * d_h_mat[idx];
              });
            }
            if (need_mag && sp[s].d_p1_oo && sp[s].h_f1_oo && no > 1) {
              // Same-block 2nd Frechet derivative for F1_oo -> P1_oo[d]
              for (int d = 0; d < 3; ++d) {
                apply_frechet_dd2_same_block(dev, no, mu_f, +tau_k, sf, d_eo, d_h_mat,
                                             sp[s].d_f1_oo_cm + d * static_cast<i64>(no) * no, sp[s].d_deg_op,
                                             sp[s].d_deg_oq, sp[s].n_deg_o,
                                             sp[s].d_p1_oo + d * static_cast<i64>(no) * no);
              }
            }
          }
          if (need_dx0) {
            double* gxo0 = sp[s].d_gxo0;
            parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % no);
              gxo0[idx] += 2.0 * sf * exp(+tau_k * (d_eo[i] - mu_f)) * d_tmp_mo[idx];
            });
          }
          if (need_dx1 && sp[s].h_f1_oo && no > 1) {
            // Same-block chi1_oo -> gxo1[d]: +sf * (exp_dd1(eo-mu, +tau) o F1_oo) @ [X_o (Omega_k o G^v)]
            for (int d = 0; d < 3; ++d) {
              const double* f1o = sp[s].d_f1_oo_cm + d * static_cast<i64>(no) * no;
              parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                const int k_idx = static_cast<int>(idx / no);
                d_m_mat[idx] = exp_dd1_hd(d_eo[i] - mu_f, d_eo[k_idx] - mu_f, +tau_k) * f1o[idx];
              });
              thc_dgemm(dev, 'N', 'N', no, nmu, no, +sf, d_m_mat, no, d_tmp_mo, no, 1.0,
                        sp[s].d_gxo1 + d * static_cast<i64>(no) * nmu, no);
            }
          }
        }

        if (!need_mag) continue;

        // --- First-order magnetic response per direction d = 0, 1, 2 (Terms 1, 2, 3 cross-block) ---
        for (int d = 0; d < 3; ++d) {
          dev.upload(d_sig_k, h_sigma1_k[d * ntau + k].data(), static_cast<std::size_t>(nmu2) * sizeof(double));
          const double* lo_d = sp[s].d_lo + d * static_cast<i64>(no) * nmu;
          const double* rv_d = sp[s].d_rv + d * static_cast<i64>(nv) * nmu;

          // Term 1 (Wc1[d] via Sigma1_k[d]):
          // Note Sigma1_k is antisymmetric (Sigma1_k[h, g] = -Sigma1_k[g, h]), so (-2s g_i Wc1 B0) contributes
          // +2s to gxv1/gxo1, while d/dX_mag[0.5 Tr(Wc1 Pi1)] contributes -2s to gxv_mag and +2s to gxo_mag.
          if (sp[s].d_p1_vv || need_dx1 || need_dxm) {
            parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_sig_k[idx] * d_go[idx]; });
            thc_dgemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_mk, nmu, 0.0, d_tmp_mo, nv);
            if (sp[s].d_p1_vv) {
              thc_dgemm(dev, 'N', 'T', nv, nv, nmu, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_m_mat, nv);
              double* p1_vv = sp[s].d_p1_vv + d * static_cast<i64>(nv) * nv;
              parallel_for(dev, static_cast<i64>(nv) * nv, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                const int ap = static_cast<int>(idx / nv);
                p1_vv[idx] += (-2.0 * sf) * exp_dd1_hd(d_ev[a] - mu_f, d_ev[ap] - mu_f, -tau_k) * d_m_mat[idx];
              });
            }
            if (need_dx1) {
              double* gxv1 = sp[s].d_gxv1 + d * static_cast<i64>(nv) * nmu;
              parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                gxv1[idx] += (+2.0 * sf) * exp(-tau_k * (d_ev[a] - mu_f)) * d_tmp_mo[idx];
              });
            }
            if (need_dxm) {
              double* gxvm = sp[s].d_gxv_mag + d * static_cast<i64>(nv) * nmu;
              parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                gxvm[idx] += (-2.0 * sf) * exp(-tau_k * (d_ev[a] - mu_f)) * d_tmp_mo[idx];
              });
            }
          }
          if (sp[s].d_p1_oo || need_dx1 || need_dxm) {
            parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_sig_k[idx] * d_gv[idx]; });
            thc_dgemm(dev, 'N', 'N', no, nmu, nmu, 1.0, d_xo, no, d_mk, nmu, 0.0, d_tmp_mo, no);
            if (sp[s].d_p1_oo) {
              thc_dgemm(dev, 'N', 'T', no, no, nmu, 1.0, d_tmp_mo, no, d_xo, no, 0.0, d_m_mat, no);
              double* p1_oo = sp[s].d_p1_oo + d * static_cast<i64>(no) * no;
              parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                const int ip = static_cast<int>(idx / no);
                p1_oo[idx] += (+2.0 * sf) * exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * d_m_mat[idx];
              });
            }
            if (need_dx1) {
              double* gxo1 = sp[s].d_gxo1 + d * static_cast<i64>(no) * nmu;
              parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                gxo1[idx] += (+2.0 * sf) * exp(+tau_k * (d_eo[i] - mu_f)) * d_tmp_mo[idx];
              });
            }
            if (need_dxm) {
              double* gxom = sp[s].d_gxo_mag + d * static_cast<i64>(no) * nmu;
              parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                gxom[idx] += (+2.0 * sf) * exp(+tau_k * (d_eo[i] - mu_f)) * d_tmp_mo[idx];
              });
            }
          }

          // Term 2 (B1[d] via L^d_o and R^d_v) + Term 3 cross-block (F1_oo -> P1_vv, F1_vv -> P1_oo):
          // Virtual block P1_vv[d]:
          if (sp[s].d_p1_vv || need_dx1) {
            // d_g_aux[g, h] = sum_i X_o[i, g] exp(+tau*(eo[i]-mu_f)) L^d[i, h]
            parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 idx) {
              const int i = static_cast<int>(idx % no);
              d_tmp_mo[idx] = d_xo[idx] * exp(+tau_k * (d_eo[i] - mu_f));
            });
            thc_dgemm(dev, 'T', 'N', nmu, nmu, no, 1.0, d_tmp_mo, no, lo_d, no, 0.0, d_g_aux, nmu);
            if (sp[s].d_p1_vv) {
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_g_aux[idx]; });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_mk, nmu, 0.0, d_tmp_mo, nv);
              thc_dgemm(dev, 'N', 'T', nv, nv, nmu, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_m_mat, nv);
              // Plus X_v (Omega_k o G^o) R^d_v^T
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_go[idx]; });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_mk, nmu, 0.0, d_tmp_mo2, nv);
              thc_dgemm(dev, 'N', 'T', nv, nv, nmu, 1.0, d_tmp_mo2, nv, rv_d, nv, 1.0, d_m_mat, nv);
              double* p1_vv = sp[s].d_p1_vv + d * static_cast<i64>(nv) * nv;
              parallel_for(dev, static_cast<i64>(nv) * nv, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                const int ap = static_cast<int>(idx / nv);
                const double m_anti = d_m_mat[a + static_cast<i64>(nv) * ap] - d_m_mat[ap + static_cast<i64>(nv) * a];
                p1_vv[idx] += sf * exp_dd1_hd(d_ev[a] - mu_f, d_ev[ap] - mu_f, -tau_k) * m_anti;
              });
            }
            if (need_dx1) {
              // gxv1 needs G^{o, L^d}_T[g, h] = d_g_aux[h, g] (L^d on g, X_o on h) plus R^d_v (Omega_k o G^o).
              parallel_for(dev, nmu2, [=] __device__(i64 idx) {
                const i64 g = idx % nmu;
                const i64 h = idx / nmu;
                d_mk[idx] = d_om_k[idx] * d_g_aux[h + static_cast<i64>(nmu) * g];
              });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_mk, nmu, 0.0, d_tmp_mo, nv);
              double* gxv1 = sp[s].d_gxv1 + d * static_cast<i64>(nv) * nmu;
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_go[idx]; });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, rv_d, nv, d_mk, nmu, 0.0, d_tmp_mo2, nv);
              parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                gxv1[idx] += 2.0 * sf * exp(-tau_k * (d_ev[a] - mu_f)) * (d_tmp_mo[idx] + d_tmp_mo2[idx]);
              });
            }

            // Cross-block F1_oo -> P1_vv[d] & gxv1[d]: dGo_pos = X_o^T (exp_dd1(eo-mu, +tau) o F1_oo) X_o
            if (sp[s].h_f1_oo && no > 1) {
              const double* f1o = sp[s].d_f1_oo_cm + d * static_cast<i64>(no) * no;
              parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                const int ip = static_cast<int>(idx / no);
                d_h_mat[idx] = exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * f1o[idx];
              });
              thc_dgemm(dev, 'N', 'N', no, nmu, no, 1.0, d_h_mat, no, d_xo, no, 0.0, d_tmp_mo, no);
              thc_dgemm(dev, 'T', 'N', nmu, nmu, no, 1.0, d_xo, no, d_tmp_mo, no, 0.0, d_g_aux, nmu);
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_g_aux[idx]; });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_mk, nmu, 0.0, d_tmp_mo, nv);
              if (sp[s].d_p1_vv) {
                thc_dgemm(dev, 'N', 'T', nv, nv, nmu, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_m_mat, nv);
                double* p1_vv = sp[s].d_p1_vv + d * static_cast<i64>(nv) * nv;
                parallel_for(dev, static_cast<i64>(nv) * nv, [=] __device__(i64 idx) {
                  const int a = static_cast<int>(idx % nv);
                  const int ap = static_cast<int>(idx / nv);
                  p1_vv[idx] += sf * exp_dd1_hd(d_ev[a] - mu_f, d_ev[ap] - mu_f, -tau_k) * d_m_mat[idx];
                });
              }
              if (need_dx1) {
                double* gxv1 = sp[s].d_gxv1 + d * static_cast<i64>(nv) * nmu;
                parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 idx) {
                  const int a = static_cast<int>(idx % nv);
                  gxv1[idx] += (-1.0 * sf) * exp(-tau_k * (d_ev[a] - mu_f)) * d_tmp_mo[idx];
                });
              }
            }
          }

          // Occupied block P1_oo[d]:
          if (sp[s].d_p1_oo || need_dx1) {
            // G^{v, R^d}[g, h] = sum_a R^d[a, g] exp(-tau*(ev[a]-mu_f)) X_v[a, h]
            parallel_for(dev, static_cast<i64>(nv) * nmu, [=] __device__(i64 idx) {
              const int a = static_cast<int>(idx % nv);
              d_tmp_mo[idx] = rv_d[idx] * exp(-tau_k * (d_ev[a] - mu_f));
            });
            thc_dgemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_g_aux, nmu);
            parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_g_aux[idx]; });
            thc_dgemm(dev, 'N', 'N', no, nmu, nmu, 1.0, d_xo, no, d_mk, nmu, 0.0, d_tmp_mo, no);
            if (sp[s].d_p1_oo) {
              thc_dgemm(dev, 'N', 'T', no, no, nmu, 1.0, d_tmp_mo, no, d_xo, no, 0.0, d_m_mat, no);
              // Plus L^d_o (Omega_k o G^v) X_o^T
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_gv[idx]; });
              thc_dgemm(dev, 'N', 'N', no, nmu, nmu, 1.0, lo_d, no, d_mk, nmu, 0.0, d_tmp_mo2, no);
              thc_dgemm(dev, 'N', 'T', no, no, nmu, 1.0, d_tmp_mo2, no, d_xo, no, 1.0, d_m_mat, no);
              double* p1_oo = sp[s].d_p1_oo + d * static_cast<i64>(no) * no;
              parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                const int ip = static_cast<int>(idx / no);
                const double m_anti = d_m_mat[i + static_cast<i64>(no) * ip] - d_m_mat[ip + static_cast<i64>(no) * i];
                p1_oo[idx] += sf * exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * m_anti;
              });
            }
            if (need_dx1) {
              double* gxo1 = sp[s].d_gxo1 + d * static_cast<i64>(no) * nmu;
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_gv[idx]; });
              thc_dgemm(dev, 'N', 'N', no, nmu, nmu, 1.0, lo_d, no, d_mk, nmu, 0.0, d_tmp_mo2, no);
              parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 idx) {
                const int i = static_cast<int>(idx % no);
                gxo1[idx] += 2.0 * sf * exp(+tau_k * (d_eo[i] - mu_f)) * (d_tmp_mo[idx] + d_tmp_mo2[idx]);
              });
            }

            // Cross-block F1_vv -> P1_oo[d] & gxo1[d]: dGv_pos = X_v^T (exp_dd1(ev-mu, -tau) o F1_vv) X_v
            if (sp[s].h_f1_vv && nv > 1) {
              const double* f1v = sp[s].d_f1_vv_cm + d * static_cast<i64>(nv) * nv;
              parallel_for(dev, static_cast<i64>(nv) * nv, [=] __device__(i64 idx) {
                const int a = static_cast<int>(idx % nv);
                const int ap = static_cast<int>(idx / nv);
                d_h_mat[idx] = exp_dd1_hd(d_ev[a] - mu_f, d_ev[ap] - mu_f, -tau_k) * f1v[idx];
              });
              thc_dgemm(dev, 'N', 'N', nv, nmu, nv, 1.0, d_h_mat, nv, d_xv, nv, 0.0, d_tmp_mo, nv);
              thc_dgemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_xv, nv, d_tmp_mo, nv, 0.0, d_g_aux, nmu);
              parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_mk[idx] = d_om_k[idx] * d_g_aux[idx]; });
              thc_dgemm(dev, 'N', 'N', no, nmu, nmu, 1.0, d_xo, no, d_mk, nmu, 0.0, d_tmp_mo, no);
              if (sp[s].d_p1_oo) {
                thc_dgemm(dev, 'N', 'T', no, no, nmu, 1.0, d_tmp_mo, no, d_xo, no, 0.0, d_m_mat, no);
                double* p1_oo = sp[s].d_p1_oo + d * static_cast<i64>(no) * no;
                parallel_for(dev, static_cast<i64>(no) * no, [=] __device__(i64 idx) {
                  const int i = static_cast<int>(idx % no);
                  const int ip = static_cast<int>(idx / no);
                  p1_oo[idx] += sf * exp_dd1_hd(d_eo[i] - mu_f, d_eo[ip] - mu_f, +tau_k) * d_m_mat[idx];
                });
              }
              if (need_dx1) {
                double* gxo1 = sp[s].d_gxo1 + d * static_cast<i64>(no) * nmu;
                parallel_for(dev, static_cast<i64>(no) * nmu, [=] __device__(i64 idx) {
                  const int i = static_cast<int>(idx % no);
                  gxo1[idx] += (+1.0 * sf) * exp(+tau_k * (d_eo[i] - mu_f)) * d_tmp_mo[idx];
                });
              }
            }
          }
        }
      }
    }
  }

  // Finalize: symmetrize d_dz0_lr, antisymmetrize d_dz1_lr[3], project AO collocation gradients, download P0/P1.
  if (d_dz0_lr) symmetrize_inplace(dev, nmu, d_dz0_lr);
  if (need_mag && d_dz1_lr) {
    for (int d = 0; d < 3; ++d) antisymmetrize_inplace(dev, nmu, d_dz1_lr + d * nmu2);
  }
  for (int s = 0; s < nspin; ++s) {
    if (!sp[s].active()) continue;
    const int no = sp[s].nocc, nv = sp[s].nvirt;
    if (need_dx0) {
      thc_dgemm(dev, 'N', 'N', nao, nmu, no, 1.0, sp[s].d_co, nao, sp[s].d_gxo0, no, 1.0, d_dx0_ao, nao);
      thc_dgemm(dev, 'N', 'N', nao, nmu, nv, 1.0, sp[s].d_cv, nao, sp[s].d_gxv0, nv, 1.0, d_dx0_ao, nao);
    }
    if (need_dx1) {
      for (int d = 0; d < 3; ++d) {
        double* dst = d_dx1_ao + d * nao_nmu;
        thc_dgemm(dev, 'N', 'N', nao, nmu, no, 1.0, sp[s].d_co, nao, sp[s].d_gxo1 + d * static_cast<i64>(no) * nmu, no,
                  1.0, dst, nao);
        thc_dgemm(dev, 'N', 'N', nao, nmu, nv, 1.0, sp[s].d_cv, nao, sp[s].d_gxv1 + d * static_cast<i64>(nv) * nmu, nv,
                  1.0, dst, nao);
      }
    }
    if (need_dxm) {
      for (int d = 0; d < 3; ++d) {
        double* dst = d_dx1_mag_ao + d * nao_nmu;
        thc_dgemm(dev, 'N', 'N', nao, nmu, no, 1.0, sp[s].d_co, nao, sp[s].d_gxo_mag + d * static_cast<i64>(no) * nmu,
                  no, 1.0, dst, nao);
        thc_dgemm(dev, 'N', 'N', nao, nmu, nv, 1.0, sp[s].d_cv, nao, sp[s].d_gxv_mag + d * static_cast<i64>(nv) * nmu,
                  nv, 1.0, dst, nao);
      }
    }
    if (sp[s].d_p0_oo && sp[s].h_p0_oo) {
      symmetrize_inplace(dev, no, sp[s].d_p0_oo);
      dev.download(sp[s].h_p0_oo, sp[s].d_p0_oo, static_cast<std::size_t>(no) * no * sizeof(double));
    }
    if (sp[s].d_p0_vv && sp[s].h_p0_vv) {
      symmetrize_inplace(dev, nv, sp[s].d_p0_vv);
      dev.download(sp[s].h_p0_vv, sp[s].d_p0_vv, static_cast<std::size_t>(nv) * nv * sizeof(double));
    }
    if (need_mag && sp[s].d_p1_oo && sp[s].h_p1_oo) download_antisym_cm_to_c(dev, no, sp[s].d_p1_oo, sp[s].h_p1_oo);
    if (need_mag && sp[s].d_p1_vv && sp[s].h_p1_vv) download_antisym_cm_to_c(dev, nv, sp[s].d_p1_vv, sp[s].h_p1_vv);
  }
  dev.sync();
}

}  // namespace thc_detail

// ============================================================================
// Public Deliverable 4 Entry Points
// ============================================================================

RpaResult thc_drpa_grad_dz(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt,
                           const double* eps_o, const double* eps_v, const double* omegas, const double* weights,
                           int nomega, double spin_factor, int xring_mode, double* d_dz_lr, double* p0_oo,
                           double* p0_vv, double* d_dx_ao) {
  thc_detail::GradSpinInput sp[1];
  sp[0].nocc = nocc;
  sp[0].nvirt = nvirt;
  sp[0].spin_factor = spin_factor;
  sp[0].h_co = co;
  sp[0].h_cv = cv;
  sp[0].h_eo = eps_o;
  sp[0].h_ev = eps_v;
  sp[0].h_p0_oo = p0_oo;
  sp[0].h_p0_vv = p0_vv;
  return thc_detail::thc_drpa_grad_dz_impl(thc, 1, sp, omegas, weights, nomega, xring_mode, d_dz_lr, d_dx_ao);
}

RpaResult thc_drpa_grad_dz_uks(const GtoThc& thc, const double* co_a, int nocca, const double* cv_a, int nvirta,
                               const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                               const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                               const double* omegas, const double* weights, int nomega, int xring_mode,
                               double* d_dz_lr, double* p0_oo_a, double* p0_vv_a, double* p0_oo_b, double* p0_vv_b,
                               double* d_dx_ao) {
  thc_detail::GradSpinInput sp[2];
  sp[0].nocc = nocca;
  sp[0].nvirt = nvirta;
  sp[0].spin_factor = 1.0;
  sp[0].h_co = co_a;
  sp[0].h_cv = cv_a;
  sp[0].h_eo = eps_oa;
  sp[0].h_ev = eps_va;
  sp[0].h_p0_oo = p0_oo_a;
  sp[0].h_p0_vv = p0_vv_a;
  sp[1].nocc = noccb;
  sp[1].nvirt = nvirtb;
  sp[1].spin_factor = 1.0;
  sp[1].h_co = co_b;
  sp[1].h_cv = cv_b;
  sp[1].h_eo = eps_ob;
  sp[1].h_ev = eps_vb;
  sp[1].h_p0_oo = p0_oo_b;
  sp[1].h_p0_vv = p0_vv_b;
  return thc_detail::thc_drpa_grad_dz_impl(thc, 2, sp, omegas, weights, nomega, xring_mode, d_dz_lr, d_dx_ao);
}

void thc_nmr_response(const GtoThc& thc, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                      const double* eps_v, const double* c1_o, const double* c1_v, const double* f1_oo,
                      const double* f1_vv, const double* omegas, const double* weights, int nomega,
                      double spin_factor, bool need_mag, double* p0_oo, double* p0_vv, double* p1_oo, double* p1_vv,
                      double* d_dz0_lr, double* d_dz1_lr, double* d_dx0_ao, double* d_dx1_ao, double* d_dx1_mag_ao) {
  thc_detail::NmrSpinInput sp[1];
  sp[0].nocc = nocc;
  sp[0].nvirt = nvirt;
  sp[0].spin_factor = spin_factor;
  sp[0].h_co = co;
  sp[0].h_cv = cv;
  sp[0].h_eo = eps_o;
  sp[0].h_ev = eps_v;
  sp[0].h_c1_o = c1_o;
  sp[0].h_c1_v = c1_v;
  sp[0].h_f1_oo = f1_oo;
  sp[0].h_f1_vv = f1_vv;
  sp[0].h_p0_oo = p0_oo;
  sp[0].h_p0_vv = p0_vv;
  sp[0].h_p1_oo = p1_oo;
  sp[0].h_p1_vv = p1_vv;
  thc_detail::thc_nmr_response_impl(thc, 1, sp, omegas, weights, nomega, need_mag, d_dz0_lr, d_dz1_lr, d_dx0_ao,
                                    d_dx1_ao, d_dx1_mag_ao);
}

void thc_nmr_response_uks(const GtoThc& thc, const double* co_a, int nocca, const double* cv_a, int nvirta,
                          const double* eps_oa, const double* eps_va, const double* c1_oa, const double* c1_va,
                          const double* f1_ooa, const double* f1_vva, const double* co_b, int noccb,
                          const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                          const double* c1_ob, const double* c1_vb, const double* f1_oob, const double* f1_vvb,
                          const double* omegas, const double* weights, int nomega, bool need_mag,
                          double* p0_oo_a, double* p0_vv_a, double* p0_oo_b, double* p0_vv_b,
                          double* p1_oo_a, double* p1_vv_a, double* p1_oo_b, double* p1_vv_b,
                          double* d_dz0_lr, double* d_dz1_lr, double* d_dx0_ao, double* d_dx1_ao,
                          double* d_dx1_mag_ao) {
  thc_detail::NmrSpinInput sp[2];
  sp[0].nocc = nocca;
  sp[0].nvirt = nvirta;
  sp[0].spin_factor = 1.0;
  sp[0].h_co = co_a;
  sp[0].h_cv = cv_a;
  sp[0].h_eo = eps_oa;
  sp[0].h_ev = eps_va;
  sp[0].h_c1_o = c1_oa;
  sp[0].h_c1_v = c1_va;
  sp[0].h_f1_oo = f1_ooa;
  sp[0].h_f1_vv = f1_vva;
  sp[0].h_p0_oo = p0_oo_a;
  sp[0].h_p0_vv = p0_vv_a;
  sp[0].h_p1_oo = p1_oo_a;
  sp[0].h_p1_vv = p1_vv_a;
  sp[1].nocc = noccb;
  sp[1].nvirt = nvirtb;
  sp[1].spin_factor = 1.0;
  sp[1].h_co = co_b;
  sp[1].h_cv = cv_b;
  sp[1].h_eo = eps_ob;
  sp[1].h_ev = eps_vb;
  sp[1].h_c1_o = c1_ob;
  sp[1].h_c1_v = c1_vb;
  sp[1].h_f1_oo = f1_oob;
  sp[1].h_f1_vv = f1_vvb;
  sp[1].h_p0_oo = p0_oo_b;
  sp[1].h_p0_vv = p0_vv_b;
  sp[1].h_p1_oo = p1_oo_b;
  sp[1].h_p1_vv = p1_vv_b;
  thc_detail::thc_nmr_response_impl(thc, 2, sp, omegas, weights, nomega, need_mag, d_dz0_lr, d_dz1_lr, d_dx0_ao,
                                    d_dx1_ao, d_dx1_mag_ao);
}

}  // namespace ldft::gto
