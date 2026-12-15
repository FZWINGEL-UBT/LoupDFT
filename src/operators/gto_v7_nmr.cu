// Layer 3 (operators): Native GPU O(N^3)/O(N^4) analytic GIAO NMR & nuclear-gradient response
// engine for TenXC v7 (gto_v7_nmr.hpp).
//
// Part A: Exact 2-index GPU LR-ph-Dyson RPA (+ F_xc) Casida/ACFD response in J-metric:
//   - kDysonDrpa (-1): exact J-metric dRPA (wc0 = V (I + Pi0 V)^{-1} - V, wc1 = -W_tilde Pi1 W_tilde).
//   - ralda_mode == 0: K_+ = L_K L_K^T analytic N_lam=0 Daleckii-Krein response with exact 7-term Taylor
//     jet h_jet and 1st/2nd divided differences (exact J-metric match to loup_parquet_nmr.py).
//   - ralda_mode == 1: exact unfloored neutral-X Gauss-Legendre lambda in [0,1] via push-through
//     T_0(lam) = K - F diag(lam / (1 + lam * x_k)) F^T (zero raw-K floor; handles indefinite K).
//
// Part B: Exact 2-index GPU 28-node contour-shifted sigma^2-Laplace-Casida OS-MP2(v_hi) - OS-MP2(v_lo)
//   in ONE fused pass reusing A0/A1/X0/X1 for both V_hi and V_lo, with Fermi-level shift and exact
//   complex 1st/2nd Daleckii-Krein Fréchet derivatives for arbitrary degenerate orbital subspaces.
//
// References:
// - M. Petersilka, U. J. Gossmann & E. K. U. Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG kernel).
// - T. Olsen & K. S. Thygesen, Phys. Rev. B 86, 081103(R) (2012) (rALDA kernel).
// - J. Gauss, J. Chem. Phys. 99, 3629 (1993); S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012).
// - A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014).
// - J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021).
// - Yu. L. Daleckii & S. G. Krein, Usp. Mat. Nauk 11, 13 (1956).
// - K. Ozaki, T. Ogita, S. Oishi & S. M. Rump, Numer. Algorithms 59, 95 (2012).
#include "operators/gto_v7_nmr.hpp"

#include <algorithm>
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
#include "numerics/quadrature_tables.hpp"

namespace ldft::gto {
namespace v7_nmr_detail {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

// ---------------------------------------------------------------------------
// GEMM dispatch (exact FP64 or optional INT8 Ozaki-I emulation)
// ---------------------------------------------------------------------------

inline bool dgemm_ozaki_kchunk(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a,
                               int lda, const double* b, int ldb, double beta, double* c, int ldc, int slices) {
  constexpr int kmax = 12288;
  const int nchunk = (k + kmax - 1) / kmax;
  const int kc = (k + nchunk - 1) / nchunk;
  for (int l0 = 0; l0 < k; l0 += kc) {
    const int kl = std::min(kc, k - l0);
    const double* al = a + (op_a == 'N' ? static_cast<i64>(l0) * lda : l0);
    const double* bl = b + (op_b == 'N' ? l0 : static_cast<i64>(l0) * ldb);
    const bool ok =
        dgemm_ozaki(dev, op_a, op_b, m, n, kl, alpha, al, lda, bl, ldb, l0 == 0 ? beta : 1.0, c, ldc, slices);
    if (!ok) {
      if (l0 == 0) return false;
      gemm_f64(dev, op_a, op_b, m, n, k - l0, alpha, al, lda, bl, ldb, 1.0, c, ldc);
      return true;
    }
  }
  return true;
}

inline void v7_gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                    const double* b, int ldb, double beta, double* c, int ldc, int ozaki_slices) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const int sl = (ozaki_slices == -1) ? 9 : ozaki_slices;
  if (sl >= 2 && sl <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) >= 16777216.0) {
    if (dgemm_ozaki_kchunk(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, sl)) return;
  }
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// Split-complex real-GEMM dispatch: C = beta * C + alpha * op(A) * op(B) (where ai/bi may be nullptr when real).
inline void v7_cgemm_split(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* ar,
                           const double* ai, int lda, const double* br, const double* bi, int ldb, double beta,
                           double* cr, double* ci, int ldc, int ozaki_slices) {
  v7_gemm(dev, ta, tb, m, n, k, alpha, ar, lda, br, ldb, beta, cr, ldc, ozaki_slices);
  if (ai && bi) {
    v7_gemm(dev, ta, tb, m, n, k, -alpha, ai, lda, bi, ldb, 1.0, cr, ldc, ozaki_slices);
  }
  if (ci) {
    if (ai && bi) {
      v7_gemm(dev, ta, tb, m, n, k, alpha, ar, lda, bi, ldb, beta, ci, ldc, ozaki_slices);
      v7_gemm(dev, ta, tb, m, n, k, alpha, ai, lda, br, ldb, 1.0, ci, ldc, ozaki_slices);
    } else if (ai) {
      v7_gemm(dev, ta, tb, m, n, k, alpha, ai, lda, br, ldb, beta, ci, ldc, ozaki_slices);
    } else if (bi) {
      v7_gemm(dev, ta, tb, m, n, k, alpha, ar, lda, bi, ldb, beta, ci, ldc, ozaki_slices);
    } else if (beta == 0.0) {
      dev.zero(ci, static_cast<std::size_t>(ldc) * n * sizeof(double));
    } else if (beta != 1.0) {
      parallel_for(dev, static_cast<i64>(ldc) * n, [=] __device__(i64 idx) { ci[idx] *= beta; });
    }
  }
}

// ---------------------------------------------------------------------------
// Basic matrix & tensor utilities
// ---------------------------------------------------------------------------

inline void sym_eigh(Device& dev, int n, double* d_a, double* d_w, std::vector<double>& h_w) {
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    if (p < q) {
      const double s = 0.5 * (d_a[p + q * n64] + d_a[q + p * n64]);
      d_a[p + q * n64] = s;
      d_a[q + p * n64] = s;
    }
  });
  h_w.resize(static_cast<std::size_t>(n));
  if (host_lapack::available() && n <= 2048) {
    std::vector<double> h_a(static_cast<std::size_t>(nn));
    dev.download(h_a.data(), d_a, h_a.size() * sizeof(double));
    const int info = host_lapack::syevd(n, h_a.data(), h_w.data());
    LDFT_REQUIRE(info == 0, "gto_v7_nmr: host_lapack::syevd failed with info " << info);
    dev.upload(d_a, h_a.data(), h_a.size() * sizeof(double));
    dev.upload(d_w, h_w.data(), h_w.size() * sizeof(double));
  } else {
    dense_solver::syevd_real(dev, d_a, n, d_w);
    dev.download(h_w.data(), d_w, h_w.size() * sizeof(double));
  }
}

__global__ LDFT_HIP_BOUNDS(256) void trace_prod_kernel(int n, const double* __restrict__ a,
                                                       const double* __restrict__ b, bool transpose_b,
                                                       double* __restrict__ out) {
  __shared__ double sm[256];
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  double acc = 0.0;
  for (i64 idx = threadIdx.x; idx < nn; idx += blockDim.x) {
    if (transpose_b) {
      const i64 p = idx % n64;
      const i64 q = idx / n64;
      acc += a[idx] * b[q + p * n64];
    } else {
      acc += a[idx] * b[idx];
    }
  }
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[0] = sm[0];
}

inline double trace_prod(Device& dev, int n, const double* d_a, const double* d_b, bool transpose_b, double* d_acc) {
  if (n <= 0) return 0.0;
  trace_prod_kernel<<<1, 256, 0, dev.stream()>>>(n, d_a, d_b, transpose_b, d_acc);
  LDFT_CUDA(gpuGetLastError());
  double val = 0.0;
  dev.download(&val, d_acc, sizeof(double));
  return val;
}

inline void symmetrize_cm(Device& dev, int n, double* d_a) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    if (p < q) {
      const double s = 0.5 * (d_a[p + q * n64] + d_a[q + p * n64]);
      d_a[p + q * n64] = s;
      d_a[q + p * n64] = s;
    }
  });
}

inline void antisymmetrize_cm(Device& dev, int n, double* d_a) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 p = idx % n64;
    const i64 q = idx / n64;
    if (p == q) {
      d_a[idx] = 0.0;
    } else if (p < q) {
      const double a = 0.5 * (d_a[p + q * n64] - d_a[q + p * n64]);
      d_a[p + q * n64] = a;
      d_a[q + p * n64] = -a;
    }
  });
}

inline void accum_sym_row(Device& dev, int n, double scale, const double* t_cm, double* dst_row) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 col = idx % n64;
    const i64 row = idx / n64;
    dst_row[idx] += (0.5 * scale) * (t_cm[row + col * n64] + t_cm[col + row * n64]);
  });
}

inline void accum_antisym_row(Device& dev, int n, double scale, const double* t_cm, double* dst_row) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 col = idx % n64;
    const i64 row = idx / n64;
    dst_row[idx] += scale * (t_cm[row + col * n64] - t_cm[col + row * n64]);
  });
}

inline void transpose_pia_to_ipa(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  parallel_for(dev, npv * noc64, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    dst[(a + nv64 * p) + npv * i] = src[idx];
  });
}

inline void transpose_ipa_to_pia(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  parallel_for(dev, npv * noc64, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    dst[idx] = src[(a + nv64 * p) + npv * i];
  });
}

inline void transpose_pair_pia_to_ipa(Device& dev, int naux, int noc, int nv, const double* src0, const double* src1,
                                      double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  const i64 two_npv = 2 * npv;
  parallel_for(dev, npv * noc64, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    const i64 row = a + nv64 * p;
    const i64 col_off = two_npv * i;
    dst[row + col_off] = src0[idx];
    dst[row + npv + col_off] = src1[idx];
  });
}

inline void transpose_pair_pia_to_ipa_signed(Device& dev, int naux, int noc, int nv, const double* src0,
                                             const double* src1, double sign1, double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  const i64 two_npv = 2 * npv;
  parallel_for(dev, npv * noc64, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    const i64 row = a + nv64 * p;
    const i64 col_off = two_npv * i;
    dst[row + col_off] = src0[idx];
    dst[row + npv + col_off] = sign1 * src1[idx];
  });
}

inline void add_pair_ipa_to_pia(Device& dev, int naux, int noc, int nv, const double* src_ipa, double* dst0,
                                double* dst1) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  const i64 two_npv = 2 * npv;
  parallel_for(dev, npv * noc64, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    const i64 row = a + nv64 * p;
    const i64 col_off = two_npv * i;
    dst0[idx] += src_ipa[row + col_off];
    dst1[idx] += src_ipa[row + npv + col_off];
  });
}

// Covariant F1 action on pair (d_ar, d_ai) in PIA layout (d_foo, d_fvv in C-order row-major):
//   d_out = -(A @ f1_vv^T) + (f1_oo^T @ A).
inline void apply_covariant_f1_pair(Device& dev, int naux, int noc, int nv, const double* d_ar, const double* d_ai,
                                    const double* d_foo_row, const double* d_fvv_row, double* d_ipa_in,
                                    double* d_ipa_out, double* d_out_r, double* d_out_i, int ozaki_slices) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  v7_gemm(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, -1.0, d_fvv_row, nv, d_ar, nv, 0.0, d_out_r, nv,
          ozaki_slices);
  v7_gemm(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, -1.0, d_fvv_row, nv, d_ai, nv, 0.0, d_out_i, nv,
          ozaki_slices);
  if (noc > 0) {
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_ar, d_ai, d_ipa_in);
    v7_gemm(dev, 'N', 'T', static_cast<int>(2 * naux64 * nv64), noc, noc, 1.0, d_ipa_in,
            static_cast<int>(2 * naux64 * nv64), d_foo_row, noc, 0.0, d_ipa_out, static_cast<int>(2 * naux64 * nv64),
            ozaki_slices);
    add_pair_ipa_to_pia(dev, naux, noc, nv, d_ipa_out, d_out_r, d_out_i);
  }
}

// Exact N-point Gauss-Legendre quadrature on [0, 1] via Newton-Raphson on P_N(x).
inline void gauss_legendre_01(int n, std::vector<double>& nodes, std::vector<double>& weights) {
  nodes.resize(static_cast<std::size_t>(n));
  weights.resize(static_cast<std::size_t>(n));
  const int m = (n + 1) / 2;
  for (int i = 0; i < m; ++i) {
    double z = std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
    double pp = 0.0;
    for (int it = 0; it < 20; ++it) {
      double p1 = 1.0, p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
      }
      pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
      const double dz = p1 / pp;
      z -= dz;
      if (std::abs(dz) <= 1.0e-15) break;
    }
    const double w = 1.0 / ((1.0 - z * z) * pp * pp);
    nodes[static_cast<std::size_t>(i)] = 0.5 * (1.0 - z);
    nodes[static_cast<std::size_t>(n - 1 - i)] = 0.5 * (1.0 + z);
    weights[static_cast<std::size_t>(i)] = w;
    weights[static_cast<std::size_t>(n - 1 - i)] = w;
  }
}

// ---------------------------------------------------------------------------
// Part A scalar/device Taylor jets & Daleckii-Krein for h(x) = (ln(1+x)-x)/x^2
// and eta1(x) = (h(x) + 1/2)/x = int_0^1 lam^2 / (1 + lam*x) dlam
// ---------------------------------------------------------------------------

LDFT_HD inline void jet_mul7(const double a[7], const double b[7], double c[7]) {
  for (int k = 0; k < 7; ++k) {
    double s = 0.0;
    for (int j = 0; j <= k; ++j) s += a[j] * b[k - j];
    c[k] = s;
  }
}

// Taylor jet c[k] = h^(k)(x) / k! (k = 0..6) for h(x) = (ln(1+x) - x) / x^2 = sum_{n=0}^inf (-1)^(n+1)/(n+2) x^n.
LDFT_HD inline void h_jet(double x, double c[7]) {
  if (x < 1.0e-2) {
    for (int k = 0; k < 7; ++k) {
      double s = 0.0;
      for (int n = k; n < 30; ++n) {
        double coef = 1.0 / static_cast<double>(n + 2);
        if ((n & 1) == 0) coef = -coef;  // (-1)^(n+1)
        double binom = 1.0;
        for (int j = 1; j <= k; ++j) binom = binom * static_cast<double>(n - j + 1) / static_cast<double>(j);
        double xp = 1.0;
        for (int p = 0; p < n - k; ++p) xp *= x;
        s += coef * binom * xp;
      }
      c[k] = s;
    }
    return;
  }
  double L[7];
  L[0] = log1p(x);
  const double inv_u = 1.0 / (1.0 + x);
  double pu = inv_u;
  for (int k = 1; k < 7; ++k) {
    L[k] = ((k & 1) ? pu : -pu) / static_cast<double>(k);
    pu *= inv_u;
  }
  double num[7];
  for (int k = 0; k < 7; ++k) num[k] = L[k];
  num[0] -= x;
  num[1] -= 1.0;

  double invx2[7];
  const double ix = 1.0 / x;
  double px = ix * ix;
  for (int k = 0; k < 7; ++k) {
    invx2[k] = ((k & 1) ? -1.0 : 1.0) * static_cast<double>(k + 1) * px;
    px *= ix;
  }
  jet_mul7(num, invx2, c);
}

LDFT_HD inline double h_val(double x) {
  if (x <= 0.0) return -0.5;
  if (x < 1.0e-2) {
    double c[7];
    h_jet(x, c);
    return c[0];
  }
  return (log1p(x) - x) / (x * x);
}

LDFT_HD inline double h_dd1(double a, double b) {
  const double m = (a < b) ? a : b;
  const double thr = 1.0e-2 * (m > 1.0 ? m : 1.0);
  if (fabs(a - b) > thr) return (h_val(a) - h_val(b)) / (a - b);
  const double x0 = 0.5 * (a + b);
  const double hh = 0.5 * (a - b);
  const double h2 = hh * hh;
  double c[7];
  h_jet(x0, c);
  return c[1] + h2 * (c[3] + h2 * c[5]);
}

LDFT_HD inline double h_dd2(double a, double b, double c_val) {
  double u = a, v = b, w = c_val;
  if (u > v) {
    const double t = u;
    u = v;
    v = t;
  }
  if (v > w) {
    const double t = v;
    v = w;
    w = t;
  }
  if (u > v) {
    const double t = u;
    u = v;
    v = t;
  }
  const double thr = 2.0e-2 * (u > 1.0 ? u : 1.0);
  if (w - u <= thr) {
    const double x0 = (u + v + w) / 3.0;
    const double al = u - x0, be = v - x0, ga = w - x0;
    const double e2 = al * be + al * ga + be * ga;
    const double e3 = al * be * ga;
    double c[7];
    h_jet(x0, c);
    return c[2] - c[4] * e2 + c[5] * e3 + c[6] * (e2 * e2);
  }
  return (h_dd1(v, w) - h_dd1(u, v)) / (w - u);
}

LDFT_HD inline void eta1_jet(double x, double c[7]) {
  if (x < 1.0e-2) {
    for (int k = 0; k < 7; ++k) {
      double s = 0.0;
      for (int n = k; n < 30; ++n) {
        double coef = 1.0 / static_cast<double>(n + 3);
        if (n & 1) coef = -coef;
        double binom = 1.0;
        for (int j = 1; j <= k; ++j) binom = binom * static_cast<double>(n - j + 1) / static_cast<double>(j);
        double xp = 1.0;
        for (int p = 0; p < n - k; ++p) xp *= x;
        s += coef * binom * xp;
      }
      c[k] = s;
    }
    return;
  }
  double hj[7];
  h_jet(x, hj);
  hj[0] += 0.5;
  double invx[7];
  const double ix = 1.0 / x;
  double px = ix;
  for (int k = 0; k < 7; ++k) {
    invx[k] = (k & 1) ? -px : px;
    px *= ix;
  }
  jet_mul7(hj, invx, c);
}

LDFT_HD inline double eta1_val(double x) {
  if (x <= 0.0) return 1.0 / 3.0;
  if (x < 1.0e-2) {
    double c[7];
    eta1_jet(x, c);
    return c[0];
  }
  return (h_val(x) + 0.5) / x;
}

LDFT_HD inline double eta1_dd1(double a, double b) {
  const double m = (a < b) ? a : b;
  const double thr = 1.0e-2 * (m > 1.0 ? m : 1.0);
  if (fabs(a - b) > thr) return (eta1_val(a) - eta1_val(b)) / (a - b);
  const double x0 = 0.5 * (a + b);
  const double hh = 0.5 * (a - b);
  const double h2 = hh * hh;
  double c[7];
  eta1_jet(x0, c);
  return c[1] + h2 * (c[3] + h2 * c[5]);
}

// Block-per-pair kernel for near-degenerate pairs (p < q) in Dyson ralda_mode == 0 2nd Daleckii-Krein D_{2t}:
//   d2t[p, q] += sum_{r in act_r} h_dd2(lam[p], lam[r], lam[q]) * (y1t[p, r] * c0t[r, q] + c0t[p, r] * y1t[r, q]).
__global__ LDFT_HIP_BOUNDS(256) void dyson_dd2_near_kernel(
    int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list, int rdim, int n_act_r,
    const int* __restrict__ act_r, const double* __restrict__ lam, const double* __restrict__ y1t,
    const double* __restrict__ c0t, const double* __restrict__ bnd, double* __restrict__ d2t) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 n = rdim;
  if (bnd[p + static_cast<i64>(q) * n] + bnd[q + static_cast<i64>(p) * n] <= 1.0e-28) return;
  const double lp = lam[p];
  const double lq = lam[q];
  double acc = 0.0;
  for (int idx = threadIdx.x; idx < n_act_r; idx += blockDim.x) {
    const int r = act_r[idx];
    const double term =
        y1t[p + static_cast<i64>(r) * n] * c0t[r + static_cast<i64>(q) * n] +
        c0t[p + static_cast<i64>(r) * n] * y1t[r + static_cast<i64>(q) * n];
    if (term != 0.0) acc += h_dd2(lp, lam[r], lq) * term;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = smem[0];
    d2t[p + static_cast<i64>(q) * n] += val;
    d2t[q + static_cast<i64>(p) * n] -= val;
  }
}

// ---------------------------------------------------------------------------
// Part B complex arithmetic & exact 1st/2nd Daleckii-Krein for exp(beta * A)
// ---------------------------------------------------------------------------

struct Cplx {
  double r;
  double i;
};

LDFT_HD inline Cplx cadd(Cplx a, Cplx b) { return {a.r + b.r, a.i + b.i}; }
LDFT_HD inline Cplx csub(Cplx a, Cplx b) { return {a.r - b.r, a.i - b.i}; }
LDFT_HD inline Cplx cmul(Cplx a, Cplx b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
LDFT_HD inline Cplx cscale(Cplx a, double s) { return {a.r * s, a.i * s}; }
LDFT_HD inline double cabs(Cplx a) { return hypot(a.r, a.i); }

LDFT_HD inline Cplx cdiv(Cplx a, Cplx b) {
  const double d = b.r * b.r + b.i * b.i;
  return {(a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d};
}

LDFT_HD inline Cplx cexp(Cplx z) {
  const double er = exp(z.r);
  return {er * cos(z.i), er * sin(z.i)};
}

// Evaluate phi_1(u) = (exp(u) - 1) / u accurately for all u in C with Re(u) <= 0.
LDFT_HD inline Cplx cphi1(Cplx u) {
  const double mag = cabs(u);
  if (mag < 1.0e-3) {
    Cplx p = {1.0 / 5040.0, 0.0};
    p = cadd({1.0 / 720.0, 0.0}, cmul(u, p));
    p = cadd({1.0 / 120.0, 0.0}, cmul(u, p));
    p = cadd({1.0 / 24.0, 0.0}, cmul(u, p));
    p = cadd({1.0 / 6.0, 0.0}, cmul(u, p));
    p = cadd({0.5, 0.0}, cmul(u, p));
    p = cadd({1.0, 0.0}, cmul(u, p));
    return p;
  }
  if (u.i == 0.0) return {expm1(u.r) / u.r, 0.0};
  const double sh = sin(0.5 * u.i);
  const Cplx em1 = {expm1(u.r) * cos(u.i) - 2.0 * sh * sh, exp(u.r) * sin(u.i)};
  return cdiv(em1, u);
}

// Exact first divided difference (exp(beta * ap) - exp(beta * aq)) / (ap - aq),
// safe from overflow whenever Re(beta * a) <= 0 for all a.
LDFT_HD inline Cplx cexp_dd1(double ap, double aq, Cplx beta) {
  const double up_r = beta.r * ap;
  const double uq_r = beta.r * aq;
  const double a_hi = (up_r >= uq_r) ? ap : aq;
  const double a_lo = (up_r >= uq_r) ? aq : ap;
  const Cplx e_hi = cexp(cscale(beta, a_hi));
  const Cplx diff = cscale(beta, a_lo - a_hi);  // Re(diff) <= 0
  return cmul(cmul(beta, e_hi), cphi1(diff));
}

// Exact second divided difference exp_beta^[2](ap, ar, aq) for complex beta and Re(beta * a) <= 0.
LDFT_HD inline Cplx cexp_dd2(double ap, double ar, double aq, Cplx beta) {
  double a1 = ap, a2 = ar, a3 = aq;
  if (beta.r * a1 < beta.r * a2) {
    const double t = a1;
    a1 = a2;
    a2 = t;
  }
  if (beta.r * a2 < beta.r * a3) {
    const double t = a2;
    a2 = a3;
    a3 = t;
  }
  if (beta.r * a1 < beta.r * a2) {
    const double t = a1;
    a1 = a2;
    a2 = t;
  }
  // Re(beta * a1) >= Re(beta * a2) >= Re(beta * a3)
  const Cplx u = cscale(beta, a2 - a1);  // Re(u) <= 0
  const Cplx v = cscale(beta, a3 - a1);  // Re(v) <= Re(u) <= 0
  const Cplx d = csub(u, v);             // beta * (a2 - a3), Re(d) >= 0
  Cplx psi;
  if (cabs(d) > 1.0e-2) {
    psi = cdiv(csub(cphi1(u), cphi1(v)), d);
  } else {
    Cplx ik[7];
    if (cabs(u) <= 2.0) {
      for (int k = 1; k <= 6; ++k) ik[k] = {0.0, 0.0};
      Cplx term = {1.0, 0.0};
      for (int n = 0; n < 30; ++n) {
        for (int k = 1; k <= 6; ++k) {
          const double inv = 1.0 / static_cast<double>(n + k + 1);
          ik[k].r += term.r * inv;
          ik[k].i += term.i * inv;
        }
        term = cscale(cmul(term, u), 1.0 / static_cast<double>(n + 1));
      }
    } else {
      const Cplx eu = cexp(u);
      ik[0] = cphi1(u);
      for (int k = 1; k <= 6; ++k) {
        ik[k] = cdiv(csub(eu, cscale(ik[k - 1], static_cast<double>(k))), u);
      }
    }
    const Cplx d2 = cmul(d, d);
    const Cplx d3 = cmul(d2, d);
    const Cplx d4 = cmul(d2, d2);
    const Cplx d5 = cmul(d4, d);
    psi = ik[1];
    psi = csub(psi, cscale(cmul(ik[2], d), 0.5));
    psi = cadd(psi, cscale(cmul(ik[3], d2), 1.0 / 6.0));
    psi = csub(psi, cscale(cmul(ik[4], d3), 1.0 / 24.0));
    psi = cadd(psi, cscale(cmul(ik[5], d4), 1.0 / 120.0));
    psi = csub(psi, cscale(cmul(ik[6], d5), 1.0 / 720.0));
  }
  return cmul(cmul(cmul(beta, beta), cexp(cscale(beta, a1))), psi);
}

// Block-per-pair kernel for near-degenerate pairs (p < q) in Part B exp_frechet_1_and_2:
//   dp1[p, q] += sum_r cexp_dd2(a[p], a[r], a[q], beta) * (f1[p, r] * q0[r, q] + q0[p, r] * f1[r, q])
// where f1 is real antisymmetric col-major and q0 = (q0_r, q0_i) is complex symmetric col-major.
__global__ LDFT_HIP_BOUNDS(256) void exp_dd2_near_kernel(
    int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list, int n, Cplx beta,
    const double* __restrict__ a, const double* __restrict__ f1_cm, const double* __restrict__ q0_r,
    const double* __restrict__ q0_i, double* __restrict__ dp1_r, double* __restrict__ dp1_i) {
  __shared__ double sm_r[256];
  __shared__ double sm_i[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 n64 = n;
  const double ap = a[p];
  const double aq = a[q];
  double acc_r = 0.0;
  double acc_i = 0.0;
  for (int r = threadIdx.x; r < n; r += blockDim.x) {
    const double fpr = f1_cm[p + static_cast<i64>(r) * n64];
    const double frq = f1_cm[r + static_cast<i64>(q) * n64];
    const double qrq_r = q0_r[r + static_cast<i64>(q) * n64];
    const double qpr_r = q0_r[p + static_cast<i64>(r) * n64];
    const double tr = fpr * qrq_r + qpr_r * frq;
    double ti = 0.0;
    if (q0_i) {
      const double qrq_i = q0_i[r + static_cast<i64>(q) * n64];
      const double qpr_i = q0_i[p + static_cast<i64>(r) * n64];
      ti = fpr * qrq_i + qpr_i * frq;
    }
    if (tr != 0.0 || ti != 0.0) {
      const Cplx w2 = cexp_dd2(ap, a[r], aq, beta);
      acc_r += w2.r * tr - w2.i * ti;
      acc_i += w2.r * ti + w2.i * tr;
    }
  }
  sm_r[threadIdx.x] = acc_r;
  sm_i[threadIdx.x] = acc_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sm_r[threadIdx.x] += sm_r[threadIdx.x + s];
      sm_i[threadIdx.x] += sm_i[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    dp1_r[p + static_cast<i64>(q) * n64] += sm_r[0];
    dp1_r[q + static_cast<i64>(p) * n64] -= sm_r[0];
    if (dp1_i) {
      dp1_i[p + static_cast<i64>(q) * n64] += sm_i[0];
      dp1_i[q + static_cast<i64>(p) * n64] -= sm_i[0];
    }
  }
}

// Compute exact 1st-order magnetic derivative DP1 of D exp(beta * A(B))[Q(B)] and accumulate Re[DP1] into C-order dst.
// All 2D inputs (f1_cm, q0, q1, d1, e1, dp0) are column-major (n x n).
inline void exp_frechet_deriv1_accum_row(Device& dev, int n, Cplx beta, bool is_cplx, const double* h_a,
                                         const double* d_a, const double* d_f1_cm, const double* d_q0_r,
                                         const double* d_q0_i, const double* d_q1_r, const double* d_q1_i,
                                         const double* d_d1_r, const double* d_d1_i, const double* d_e1_r,
                                         const double* d_e1_i, const double* d_dp0_r, const double* d_dp0_i,
                                         double* d_dp1_r, double* d_dp1_i, double* d_num_r, double* d_num_i,
                                         double* d_dst_row, int ozaki_slices) {
  if (n <= 1) return;
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  // 1) dp1 = d1 * q1
  if (!is_cplx) {
    parallel_for(dev, nn, [=] __device__(i64 idx) { d_dp1_r[idx] = d_d1_r[idx] * d_q1_r[idx]; });
  } else {
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const double dr = d_d1_r[idx], di = d_d1_i[idx];
      const double qr = d_q1_r[idx], qi = d_q1_i[idx];
      d_dp1_r[idx] = dr * qr - di * qi;
      d_dp1_i[idx] = dr * qi + di * qr;
    });
  }

  // 2) Separated pairs: num = (e1 @ q0 + dp0 @ f1) - (f1 @ dp0 + q0 @ e1)
  const double* q0i = is_cplx ? d_q0_i : nullptr;
  const double* e1i = is_cplx ? d_e1_i : nullptr;
  const double* dp0i = is_cplx ? d_dp0_i : nullptr;
  double* numi = is_cplx ? d_num_i : nullptr;
  v7_cgemm_split(dev, 'N', 'N', n, n, n, +1.0, d_e1_r, e1i, n, d_q0_r, q0i, n, 0.0, d_num_r, numi, n, ozaki_slices);
  v7_cgemm_split(dev, 'N', 'N', n, n, n, +1.0, d_dp0_r, dp0i, n, d_f1_cm, nullptr, n, 1.0, d_num_r, numi, n,
                 ozaki_slices);
  v7_cgemm_split(dev, 'N', 'N', n, n, n, -1.0, d_f1_cm, nullptr, n, d_dp0_r, dp0i, n, 1.0, d_num_r, numi, n,
                 ozaki_slices);
  v7_cgemm_split(dev, 'N', 'N', n, n, n, -1.0, d_q0_r, q0i, n, d_e1_r, e1i, n, 1.0, d_num_r, numi, n, ozaki_slices);

  const double bmag = std::hypot(beta.r, beta.i);
  if (!is_cplx) {
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n64;
      const i64 q = idx / n64;
      const double da = d_a[p] - d_a[q];
      if (bmag * fabs(da) > 1.0e-2) d_dp1_r[idx] += d_num_r[idx] / da;
    });
  } else {
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n64;
      const i64 q = idx / n64;
      const double da = d_a[p] - d_a[q];
      if (bmag * fabs(da) > 1.0e-2) {
        d_dp1_r[idx] += d_num_r[idx] / da;
        d_dp1_i[idx] += d_num_i[idx] / da;
      }
    });
  }

  // 3) Near-degenerate off-diagonal pairs (p < q, |beta| * |a_p - a_q| <= 1e-2)
  std::vector<int> p_list, q_list;
  for (int p = 0; p < n; ++p) {
    for (int q = p + 1; q < n; ++q) {
      if (bmag * std::abs(h_a[p] - h_a[q]) <= 1.0e-2) {
        p_list.push_back(p);
        q_list.push_back(q);
      }
    }
  }
  const int npairs = static_cast<int>(p_list.size());
  if (npairs > 0) {
    ArenaScope sc_np(dev.arena());
    int* d_pl = dev.arena().alloc<int>(npairs);
    int* d_ql = dev.arena().alloc<int>(npairs);
    dev.upload(d_pl, p_list.data(), static_cast<std::size_t>(npairs) * sizeof(int));
    dev.upload(d_ql, q_list.data(), static_cast<std::size_t>(npairs) * sizeof(int));
    exp_dd2_near_kernel<<<npairs, 256, 0, dev.stream()>>>(npairs, d_pl, d_ql, n, beta, d_a, d_f1_cm, d_q0_r, q0i,
                                                          d_dp1_r, is_cplx ? d_dp1_i : nullptr);
    LDFT_CUDA(gpuGetLastError());
  }

  // 4) Skew-symmetrize Re[dp1] and accumulate into C-order dst_row
  accum_antisym_row(dev, n, 0.5, d_dp1_r, d_dst_row);
}

// ---------------------------------------------------------------------------
// Part A: Exact 2-index GPU LR-ph-Dyson RPA (+ F_xc) Casida/ACFD response
// ---------------------------------------------------------------------------

void run_part_a_dyson(Device& dev, const GtoDf& df_j, const double* d_co_full, int nocc_full, const double* points,
                      int npoints, int naux, int noc, int nv, const double* d_eo, const double* d_ev,
                      const double* d_b0, const double* d_b1, const double* d_f1_oo_row, const double* d_f1_vv_row,
                      const double* omegas, const double* weights, int nomega, const V7NmrOpts& opts, bool do_dyson,
                      bool do_mr_ring, bool do_mr_ring_diff, const double* d_v_lo, const double* d_v_hi,
                      double* d_p0_oo, double* d_p0_vv, double* d_gam0, double* d_p1_oo, double* d_p1_vv,
                      double* d_gam1, double* d_m_v_lo, double* d_m_v_hi, double& ec_dyson, double& ec_mr_ring_tot,
                      double& ec_mr_ring_ss) {
  ec_dyson = 0.0;
  ec_mr_ring_tot = 0.0;
  ec_mr_ring_ss = 0.0;
  if (nomega <= 0 || noc <= 0 || nv <= 0 || (!do_dyson && !do_mr_ring && !do_mr_ring_diff)) return;

  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nn = naux64 * naux64;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = naux64 * nov;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const bool need_mag = opts.need_mag;
  const bool is_drpa = (opts.fxc_mode == kDysonDrpa);
  const int ralda_mode = opts.ralda_mode;
  const int oz = opts.ozaki_slices;
  const double alpha_mr = do_mr_ring ? (-opts.sigma2) : 0.0;
  const double c_rd = do_mr_ring_diff ? opts.c_mr_os : 0.0;
  constexpr double kSpinFactor = 2.0;

  ArenaScope sc_a(dev.arena());
  auto& ar = dev.arena();

  bool run_dyson = do_dyson;
  // Build Dyson kernel K_aux = V_lo + F_xc (only when run_dyson)
  double* d_k_aux = nullptr;
  double* d_v_half = nullptr;
  double* d_uk = nullptr;
  double* d_kap = nullptr;
  double* d_lk = nullptr;
  int r_k = 0;
  std::vector<double> h_kap;

  if (run_dyson) {
    if (is_drpa) {
      // Precompute V_lo^{1/2} once for exact J-metric dRPA
      d_v_half = ar.alloc<double>(nn);
      ArenaScope sc_vh(ar);
      double* d_uv = ar.alloc<double>(nn);
      double* d_wv = ar.alloc<double>(naux);
      double* d_tmpv = ar.alloc<double>(nn);
      dev.copy(d_uv, d_v_lo, static_cast<std::size_t>(nn) * sizeof(double));
      std::vector<double> h_wv;
      sym_eigh(dev, naux, d_uv, d_wv, h_wv);
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double wv = d_wv[col];
        d_tmpv[idx] = d_uv[idx] * ((wv > 0.0) ? sqrt(wv) : 0.0);
      });
      v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpv, naux, d_uv, naux, 0.0, d_v_half, naux, oz);
      symmetrize_cm(dev, naux, d_v_half);
    } else {
      d_k_aux = ar.alloc<double>(nn);
      build_v7_dyson_kernel_rks(df_j, d_co_full, nocc_full, points, npoints, opts.omega_lo, opts.fxc_mode,
                                opts.pgg_rho_cut, oz, d_v_lo, d_k_aux);
      if (ralda_mode == 0) {
        // K = U_K diag(kap) U_K^T, keep positive modes -> L_K = U_K[:, keep] * sqrt(kap_keep)
        d_uk = ar.alloc<double>(nn);
        d_kap = ar.alloc<double>(naux);
        dev.copy(d_uk, d_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
        sym_eigh(dev, naux, d_uk, d_kap, h_kap);
        double kmax = 0.0;
        for (double v : h_kap) kmax = std::max(kmax, v);
        const double kthr = 1.0e-15 * std::max(kmax, 1.0);
        std::vector<int> keep_cols;
        std::vector<double> sqrt_kap;
        for (int p = 0; p < naux; ++p) {
          if (h_kap[static_cast<std::size_t>(p)] > kthr) {
            keep_cols.push_back(p);
            sqrt_kap.push_back(std::sqrt(h_kap[static_cast<std::size_t>(p)]));
          }
        }
        r_k = static_cast<int>(keep_cols.size());
        if (r_k == 0) {
          run_dyson = false;
        } else {
          d_lk = ar.alloc<double>(naux64 * r_k);
          ArenaScope sc_lk(ar);
          int* d_cols = ar.alloc<int>(r_k);
          double* d_sk = ar.alloc<double>(r_k);
          dev.upload(d_cols, keep_cols.data(), static_cast<std::size_t>(r_k) * sizeof(int));
          dev.upload(d_sk, sqrt_kap.data(), static_cast<std::size_t>(r_k) * sizeof(double));
          parallel_for(dev, naux64 * r_k, [=] __device__(i64 idx) {
            const i64 p = idx % naux64;
            const i64 c = idx / naux64;
            d_lk[idx] = d_uk[p + static_cast<i64>(d_cols[c]) * naux64] * d_sk[c];
          });
        }
      }
    }
  }
  if (!run_dyson && !do_mr_ring && !do_mr_ring_diff) return;

  auto build_psd_sqrt = [&](const double* d_src, double* d_dst) {
    ArenaScope sc_sq(ar);
    double* d_uv = ar.alloc<double>(nn);
    double* d_wv = ar.alloc<double>(naux);
    double* d_tmpv = ar.alloc<double>(nn);
    dev.copy(d_uv, d_src, static_cast<std::size_t>(nn) * sizeof(double));
    std::vector<double> h_wv;
    sym_eigh(dev, naux, d_uv, d_wv, h_wv);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 col = idx / naux64;
      const double wv = d_wv[col];
      d_tmpv[idx] = d_uv[idx] * ((wv > 0.0) ? sqrt(wv) : 0.0);
    });
    v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpv, naux, d_uv, naux, 0.0, d_dst, naux, oz);
    symmetrize_cm(dev, naux, d_dst);
  };

  // Precompute V_mr^{1/2} = (V_hi - V_lo)^{1/2} (ring) or V_hi^{1/2}, V_lo^{1/2} (v8 ring_diff).
  double* d_vmr_half = nullptr;
  double* d_vhi_half = nullptr;
  double* d_vlo_half_rd = nullptr;
  if (do_mr_ring) {
    d_vmr_half = ar.alloc<double>(nn);
    ArenaScope sc_mr(ar);
    double* d_diff = ar.alloc<double>(nn);
    parallel_for(dev, nn, [=] __device__(i64 idx) { d_diff[idx] = d_v_hi[idx] - d_v_lo[idx]; });
    build_psd_sqrt(d_diff, d_vmr_half);
  } else if (do_mr_ring_diff) {
    d_vhi_half = ar.alloc<double>(nn);
    build_psd_sqrt(d_v_hi, d_vhi_half);
    if (d_v_half != nullptr) {
      d_vlo_half_rd = d_v_half;
    } else {
      d_vlo_half_rd = ar.alloc<double>(nn);
      build_psd_sqrt(d_v_lo, d_vlo_half_rd);
    }
  }

  // Shared per-frequency workspace
  double* d_xr = ar.alloc<double>(nbuf);
  double* d_xi = ar.alloc<double>(nbuf);
  double* d_chi = ar.alloc<double>(nbuf);
  double* d_yr = ar.alloc<double>(nbuf);
  double* d_yi = ar.alloc<double>(nbuf);
  double* d_ipa1 = ar.alloc<double>(2 * nbuf);
  double* d_ipa2 = ar.alloc<double>(2 * nbuf);
  double* d_too = ar.alloc<double>(noo);
  double* d_tvv = ar.alloc<double>(nvv);

  double* d_d1r = need_mag ? ar.alloc<double>(3 * nbuf) : nullptr;
  double* d_d1i = need_mag ? ar.alloc<double>(3 * nbuf) : nullptr;
  double* d_chi1 = need_mag ? ar.alloc<double>(nbuf) : nullptr;
  double* d_psi1 = need_mag ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wb1 = need_mag ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wc1b0 = need_mag ? ar.alloc<double>(nbuf) : nullptr;

  double* d_pi0 = ar.alloc<double>(nn);
  double* d_pi1 = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_wc0 = ar.alloc<double>(nn);
  double* d_wc1 = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_tmpp = ar.alloc<double>(nn);
  double* d_tmpp2 = ar.alloc<double>(nn);
  double* d_tmpp3 = ar.alloc<double>(nn);
  double* d_tmpp4 = ar.alloc<double>(nn);
  double* d_acc = ar.alloc<double>(1);

  // Mode-specific 2-index workspace
  double* d_wtilde = ((run_dyson && is_drpa) || do_mr_ring || do_mr_ring_diff) ? ar.alloc<double>(nn) : nullptr;
  const bool use_ralda0 = run_dyson && !is_drpa && (ralda_mode == 0);
  const bool use_ralda1 = run_dyson && !is_drpa && (ralda_mode == 1);
  const i64 r64 = use_ralda0 ? static_cast<i64>(r_k) : 1;
  const i64 rr = r64 * r64;
  double* d_y0 = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_lam = use_ralda0 ? ar.alloc<double>(r64) : nullptr;
  double* d_dd1 = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_c0t = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_a0 = use_ralda0 ? ar.alloc<double>(nn) : nullptr;
  double* d_r1 = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_r2 = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_r3 = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_r4 = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_r5 = use_ralda0 ? ar.alloc<double>(rr) : nullptr;
  double* d_nr = use_ralda0 ? ar.alloc<double>(naux64 * r64) : nullptr;

  double* d_phalf = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
  double* d_ux = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
  double* d_xeig = use_ralda1 ? ar.alloc<double>(naux) : nullptr;
  double* d_fmat = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
  double* d_t0 = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
  double* d_q0 = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
  double* d_q0v = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
  double* d_s0 = use_ralda1 ? ar.alloc<double>(nn) : nullptr;

  std::vector<double> gl16_lam, gl16_w, gl32_lam, gl32_w;
  if (use_ralda1) {
    gauss_legendre_01(16, gl16_lam, gl16_w);
    gauss_legendre_01(32, gl32_lam, gl32_w);
  }
  std::vector<double> h_eig;

  for (int m = 0; m < nomega; ++m) {
    const double w = omegas[m];
    const double w2 = w * w;
    const double scale = weights[m] / kTwoPi;

    // 1) Form Xr, Xi, chi0 and Pi0 (exact Casida/ACFD)
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 i = (idx / nv64) % noc64;
      const double d = d_ev[a] - d_eo[i];
      const double inv = 1.0 / (d * d + w2);
      const double gr = d * inv;
      const double gi = w * inv;
      const double b = d_b0[idx];
      d_xr[idx] = b * gr;
      d_xi[idx] = b * gi;
      d_chi[idx] = b * (2.0 * kSpinFactor * gr);
    });
    v7_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_b0, static_cast<int>(nov), d_chi,
            static_cast<int>(nov), 0.0, d_pi0, naux, oz);
    symmetrize_cm(dev, naux, d_pi0);

    // 2) Form Pi1[0..2] (exact Casida/ACFD complex_rpa_mode=1: real antisymmetric)
    if (need_mag) {
      for (int x = 0; x < 3; ++x) {
        double* d1r = d_d1r + x * nbuf;
        double* d1i = d_d1i + x * nbuf;
        apply_covariant_f1_pair(dev, naux, noc, nv, d_xr, d_xi, d_f1_oo_row + x * noo, d_f1_vv_row + x * nvv, d_ipa1,
                                d_ipa2, d1r, d1i, oz);
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double d = d_ev[a] - d_eo[i];
          const double inv = 1.0 / (d * d + w2);
          const double gr = d * inv;
          const double gi = w * inv;
          const double dr = d1r[idx], di = d1i[idx];
          d_psi1[idx] = gi * dr + gr * di;
        });
        const double* b1x = d_b1 + x * nbuf;
        double* pi1x = d_pi1 + x * nn;
        v7_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, b1x, static_cast<int>(nov), d_xi,
                static_cast<int>(nov), 0.0, d_tmpp, naux, oz);
        v7_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_b0, static_cast<int>(nov), d_psi1,
                static_cast<int>(nov), 0.0, d_tmpp2, naux, oz);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 q = idx / naux64;
          pi1x[idx] = (2.0 * kSpinFactor) * (d_tmpp[p + q * naux64] - d_tmpp[q + p * naux64]) +
                      kSpinFactor * (d_tmpp2[p + q * naux64] - d_tmpp2[q + p * naux64]);
        });
      }
    }

    // 3a) LR-ph-Dyson RPA (+ F_xc) -> Wc0 (sym), Wc1[0..2] (antisym), ec_dyson, and optional m_v_lo
    if (!run_dyson) {
      dev.zero(d_wc0, static_cast<std::size_t>(nn) * sizeof(double));
      if (need_mag) dev.zero(d_wc1, static_cast<std::size_t>(3 * nn) * sizeof(double));
    } else if (is_drpa) {
      // Y_V = V^{1/2} Pi0 V^{1/2} = U diag(mu) U^T
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_half, naux, d_pi0, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_v_half, naux, 0.0, d_tmpp2, naux, oz);
      double* d_mu = d_tmpp3;  // reuse first naux entries
      sym_eigh(dev, naux, d_tmpp2, d_mu, h_eig);
      double ew = 0.0;
      for (double mu : h_eig) {
        if (mu > 0.0) ew += std::log1p(mu) - mu;
      }
      ec_dyson += scale * ew;
      // M_V = U diag(1 / (1 + max(mu, 0))) U^T, W_tilde = V^{1/2} M_V V^{1/2}
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double mu = fmax(d_mu[col], 0.0);
        d_tmpp[idx] = d_tmpp2[idx] / (1.0 + mu);
      });
      v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_half, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_v_half, naux, 0.0, d_wtilde, naux, oz);
      symmetrize_cm(dev, naux, d_wtilde);
      parallel_for(dev, nn, [=] __device__(i64 idx) { d_wc0[idx] = d_wtilde[idx] - d_v_lo[idx]; });
      if (d_m_v_lo) {
        // Exact dE/dV_lo = scale * ((I + Pi0 V)^{-1} - I) Pi0 = scale * (-Pi0 W_tilde Pi0)
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_wtilde, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, -scale, d_tmpp, naux, d_pi0, naux, 1.0, d_m_v_lo, naux, oz);
      }
      if (need_mag) {
        for (int x = 0; x < 3; ++x) {
          const double* pi1x = d_pi1 + x * nn;
          double* wc1x = d_wc1 + x * nn;
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_wtilde, naux, pi1x, naux, 0.0, d_tmpp, naux, oz);
          v7_gemm(dev, 'N', 'N', naux, naux, naux, -1.0, d_tmpp, naux, d_wtilde, naux, 0.0, wc1x, naux, oz);
          antisymmetrize_cm(dev, naux, wc1x);
        }
      }
    } else if (ralda_mode == 0) {
      // Y0 = L_K^T Pi0 L_K = U diag(lam) U^T  (r_k x r_k)
      v7_gemm(dev, 'N', 'N', naux, r_k, naux, 1.0, d_pi0, naux, d_lk, naux, 0.0, d_nr, naux, oz);
      v7_gemm(dev, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_y0, r_k, oz);
      sym_eigh(dev, r_k, d_y0, d_lam, h_eig);
      for (double& lv : h_eig) {
        if (lv < 0.0) lv = 0.0;
      }
      dev.upload(d_lam, h_eig.data(), static_cast<std::size_t>(r_k) * sizeof(double));

      // W0 = Pi0 V_lo Pi0 (stored in d_tmpp2), C0 = L_K^T W0 L_K, C0t = U^T C0 U
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_v_lo, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_pi0, naux, 0.0, d_tmpp2, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, r_k, naux, 1.0, d_tmpp2, naux, d_lk, naux, 0.0, d_nr, naux, oz);
      v7_gemm(dev, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_r1, r_k, oz);
      v7_gemm(dev, 'T', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r1, r_k, 0.0, d_r2, r_k, oz);
      v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_r2, r_k, d_y0, r_k, 0.0, d_c0t, r_k, oz);
      symmetrize_cm(dev, r_k, d_c0t);

      // Energy: e_val = sum_p C0t[p, p] * h(lam[p])
      parallel_for(dev, r64, [=] __device__(i64 p) { d_r1[p] = d_c0t[p + p * r64] * h_val(d_lam[p]); });
      std::vector<double> h_diag(static_cast<std::size_t>(r_k));
      dev.download(h_diag.data(), d_r1, h_diag.size() * sizeof(double));
      double ew = 0.0;
      for (double v : h_diag) ew += v;
      ec_dyson += scale * ew;

      // H0 = U diag(h(lam)) U^T, A0 = L_K H0 L_K^T
      parallel_for(dev, rr, [=] __device__(i64 idx) {
        const i64 col = idx / r64;
        d_r1[idx] = d_y0[idx] * h_val(d_lam[col]);
      });
      v7_gemm(dev, 'N', 'T', r_k, r_k, r_k, 1.0, d_r1, r_k, d_y0, r_k, 0.0, d_r2, r_k, oz);
      v7_gemm(dev, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r2, r_k, 0.0, d_nr, naux, oz);
      v7_gemm(dev, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 0.0, d_a0, naux, oz);
      symmetrize_cm(dev, naux, d_a0);

      // dd1[p, q] = h_dd1(lam[p], lam[q]), D1_0 = U (dd1 * C0t) U^T
      parallel_for(dev, rr, [=] __device__(i64 idx) {
        const i64 p = idx % r64;
        const i64 q = idx / r64;
        const double d1 = h_dd1(d_lam[p], d_lam[q]);
        d_dd1[idx] = d1;
        d_r1[idx] = d1 * d_c0t[idx];
      });
      v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r1, r_k, 0.0, d_r2, r_k, oz);
      v7_gemm(dev, 'N', 'T', r_k, r_k, r_k, 1.0, d_r2, r_k, d_y0, r_k, 0.0, d_r3, r_k, oz);
      v7_gemm(dev, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r3, r_k, 0.0, d_nr, naux, oz);
      v7_gemm(dev, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 0.0, d_wc0, naux, oz);

      // wc0 = (V_lo Pi0 A0) + (V_lo Pi0 A0)^T + L_K D1_0 L_K^T
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, naux, d_pi0, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_a0, naux, 0.0, d_tmpp3, naux, oz);
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 q = idx / naux64;
        if (p <= q) {
          const i64 pq = p + q * naux64;
          const i64 qp = q + p * naux64;
          const double val = 0.5 * (d_wc0[pq] + d_wc0[qp]) + d_tmpp3[pq] + d_tmpp3[qp];
          d_wc0[pq] = val;
          d_wc0[qp] = val;
        }
      });

      // Exact dE/dV_lo = scale * (Pi0 A0 Pi0 + dk_dvlo * dE/dK), where K = dk_dvlo * V_lo + F_xc^grid
      // (dk_dvlo = 0.5 for 2e singlets nocc_full == 1 where F_x^PGG = -0.5 V_lo algebraically, else 1.0).
      if (d_m_v_lo) {
        const double dk_dvlo = (nocc_full == 1) ? 0.5 : 1.0;
        // Explicit dE/dV_lo|_K = Pi0 A0 Pi0
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_a0, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, scale, d_tmpp, naux, d_pi0, naux, 1.0, d_m_v_lo, naux, oz);

        // Implicit dE/dK_+ = -0.5 W0 + (Pi0 (Z diag(eta1) Z^T) W0 + sym) + Pi0 Z (eta1_dd1 * C0t) Z^T Pi0
        // where W0 = Pi0 V_lo Pi0 is still in d_tmpp2 and Z = L_K U.
        v7_gemm(dev, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_y0, r_k, 0.0, d_nr, naux, oz);  // d_nr = Z
        ArenaScope sc_mv(ar);
        double* d_z = ar.alloc<double>(naux64 * r64);
        double* d_pz = ar.alloc<double>(naux64 * r64);
        double* d_ze = ar.alloc<double>(naux64 * r64);
        double* d_gk = ar.alloc<double>(nn);
        dev.copy(d_z, d_nr, static_cast<std::size_t>(naux64 * r64) * sizeof(double));
        v7_gemm(dev, 'N', 'N', naux, r_k, naux, 1.0, d_pi0, naux, d_z, naux, 0.0, d_pz, naux, oz);
        parallel_for(dev, naux64 * r64, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          d_ze[idx] = d_z[idx] * eta1_val(d_lam[col]);
        });
        v7_gemm(dev, 'N', 'T', naux, naux, r_k, 1.0, d_pz, naux, d_ze, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp3, naux, oz);
        // Quadratic term: Pi0 Z (eta1_dd1 * C0t) Z^T Pi0
        parallel_for(dev, rr, [=] __device__(i64 idx) {
          const i64 p = idx % r64;
          const i64 q = idx / r64;
          d_r1[idx] = eta1_dd1(d_lam[p], d_lam[q]) * d_c0t[idx];
        });
        v7_gemm(dev, 'N', 'N', naux, r_k, r_k, 1.0, d_pz, naux, d_r1, r_k, 0.0, d_ze, naux, oz);
        v7_gemm(dev, 'N', 'T', naux, naux, r_k, 1.0, d_ze, naux, d_pz, naux, 0.0, d_gk, naux, oz);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 q = idx / naux64;
          d_gk[idx] += -0.5 * d_tmpp2[idx] + d_tmpp3[p + q * naux64] + d_tmpp3[q + p * naux64];
        });
        // Project G_{K_+} through K -> K_+ = max(K, 0) via Daleckii-Krein of max(., 0)
        v7_gemm(dev, 'T', 'N', naux, naux, naux, 1.0, d_uk, naux, d_gk, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_uk, naux, 0.0, d_tmpp3, naux, oz);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 a = idx % naux64;
          const i64 b = idx / naux64;
          const double ka = d_kap[a], kb = d_kap[b];
          const double pa = (ka > 0.0) ? ka : 0.0;
          const double pb = (kb > 0.0) ? kb : 0.0;
          double phi = 0.0;
          if (ka > 0.0 && kb > 0.0) {
            phi = 1.0;
          } else if (ka > 0.0 || kb > 0.0) {
            phi = (pa - pb) / (ka - kb);
          }
          d_tmpp3[idx] *= phi;
        });
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_uk, naux, d_tmpp3, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(dev, 'N', 'T', naux, naux, naux, scale * dk_dvlo, d_tmpp, naux, d_uk, naux, 1.0, d_m_v_lo, naux, oz);
      }

      if (need_mag) {
        // Precompute near-degenerate pairs (p < q) and active r indices for this frequency
        std::vector<int> p_list, q_list, act_r;
        for (int p = 0; p < r_k; ++p) {
          for (int q = p + 1; q < r_k; ++q) {
            const double m_pq = std::min(h_eig[static_cast<std::size_t>(p)], h_eig[static_cast<std::size_t>(q)]);
            const double thr = 1.0e-2 * std::max(m_pq, 1.0);
            if (std::abs(h_eig[static_cast<std::size_t>(p)] - h_eig[static_cast<std::size_t>(q)]) <= thr) {
              p_list.push_back(p);
              q_list.push_back(q);
            }
          }
        }
        const int npairs = static_cast<int>(p_list.size());
        ArenaScope sc_np(ar);
        int* d_pl = nullptr;
        int* d_ql = nullptr;
        int* d_act_r = nullptr;
        double* d_abs_c0 = nullptr;
        double* d_abs_y1 = nullptr;
        double* d_bnd = nullptr;
        int n_act_r = 0;
        if (npairs > 0) {
          d_pl = ar.alloc<int>(npairs);
          d_ql = ar.alloc<int>(npairs);
          d_abs_c0 = ar.alloc<double>(rr);
          d_abs_y1 = ar.alloc<double>(rr);
          d_bnd = ar.alloc<double>(rr);
          dev.upload(d_pl, p_list.data(), static_cast<std::size_t>(npairs) * sizeof(int));
          dev.upload(d_ql, q_list.data(), static_cast<std::size_t>(npairs) * sizeof(int));
          parallel_for(dev, rr, [=] __device__(i64 idx) { d_abs_c0[idx] = fabs(d_c0t[idx]); });
          // Active r: all r where lam > 1e-14 or max_q |C0t[r, q]| > 1e-28
          std::vector<double> h_c0t(static_cast<std::size_t>(rr));
          dev.download(h_c0t.data(), d_c0t, h_c0t.size() * sizeof(double));
          for (int r = 0; r < r_k; ++r) {
            bool active = (h_eig[static_cast<std::size_t>(r)] > 1.0e-14);
            if (!active) {
              for (int q = 0; q < r_k; ++q) {
                if (std::abs(h_c0t[static_cast<std::size_t>(r) + static_cast<std::size_t>(q) * r_k]) > 1.0e-28) {
                  active = true;
                  break;
                }
              }
            }
            if (active) act_r.push_back(r);
          }
          n_act_r = static_cast<int>(act_r.size());
          if (n_act_r > 0) {
            d_act_r = ar.alloc<int>(n_act_r);
            dev.upload(d_act_r, act_r.data(), static_cast<std::size_t>(n_act_r) * sizeof(int));
          }
        }

        // Precompute d_tmpp4 = V_lo Pi0 (symmetric? No, general naux x naux)
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, naux, d_pi0, naux, 0.0, d_tmpp4, naux, oz);

        for (int x = 0; x < 3; ++x) {
          const double* pi1x = d_pi1 + x * nn;
          double* wc1x = d_wc1 + x * nn;

          // Y1 = L_K^T Pi1 L_K (antisym), Y1t = U^T Y1 U (in d_r1)
          v7_gemm(dev, 'N', 'N', naux, r_k, naux, 1.0, pi1x, naux, d_lk, naux, 0.0, d_nr, naux, oz);
          v7_gemm(dev, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_r2, r_k, oz);
          v7_gemm(dev, 'T', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r2, r_k, 0.0, d_r3, r_k, oz);
          v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_r3, r_k, d_y0, r_k, 0.0, d_r1, r_k, oz);
          antisymmetrize_cm(dev, r_k, d_r1);  // d_r1 = Y1t

          // H1 = U (dd1 * Y1t) U^T, A1 = L_K H1 L_K^T (in d_tmpp3)
          parallel_for(dev, rr, [=] __device__(i64 idx) { d_r2[idx] = d_dd1[idx] * d_r1[idx]; });
          v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r2, r_k, 0.0, d_r3, r_k, oz);
          v7_gemm(dev, 'N', 'T', r_k, r_k, r_k, 1.0, d_r3, r_k, d_y0, r_k, 0.0, d_r4, r_k, oz);
          v7_gemm(dev, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r4, r_k, 0.0, d_nr, naux, oz);
          v7_gemm(dev, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 0.0, d_tmpp3, naux, oz);
          antisymmetrize_cm(dev, naux, d_tmpp3);  // d_tmpp3 = A1

          // M1 = V_lo (Pi1 A0 + Pi0 A1) -> wc1x = M1 - M1^T (initialize wc1x!)
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, pi1x, naux, d_a0, naux, 0.0, d_tmpp, naux, oz);
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_tmpp3, naux, 1.0, d_tmpp, naux, oz);
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, naux, d_tmpp, naux, 0.0, d_tmpp2, naux, oz);
          parallel_for(dev, nn, [=] __device__(i64 idx) {
            const i64 p = idx % naux64;
            const i64 q = idx / naux64;
            wc1x[idx] = d_tmpp2[p + q * naux64] - d_tmpp2[q + p * naux64];
          });

          // C1 = L_K^T (Pi1 V_lo Pi0 + Pi0 V_lo Pi1) L_K: note Pi0 V_lo Pi1 = -(Pi1 V_lo Pi0)^T
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, pi1x, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
          parallel_for(dev, nn, [=] __device__(i64 idx) {
            const i64 p = idx % naux64;
            const i64 q = idx / naux64;
            d_tmpp2[idx] = d_tmpp[p + q * naux64] - d_tmpp[q + p * naux64];
          });
          v7_gemm(dev, 'N', 'N', naux, r_k, naux, 1.0, d_tmpp2, naux, d_lk, naux, 0.0, d_nr, naux, oz);
          v7_gemm(dev, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_r3, r_k, oz);
          v7_gemm(dev, 'T', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r3, r_k, 0.0, d_r4, r_k, oz);
          v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_r4, r_k, d_y0, r_k, 0.0, d_r5, r_k, oz);
          antisymmetrize_cm(dev, r_k, d_r5);  // d_r5 = C1t

          // D_{2t}: separated pairs via 2-GEMM T1 = (dd1 * Y1t) @ C0t, T2 = (dd1 * C0t) @ Y1t
          // Note d_r2 STILL holds dd1 * Y1t!
          v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_r2, r_k, d_c0t, r_k, 0.0, d_r3, r_k, oz);  // T1
          parallel_for(dev, rr, [=] __device__(i64 idx) { d_r4[idx] = d_dd1[idx] * d_c0t[idx]; });
          v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_r4, r_k, d_r1, r_k, 0.0, d_r2, r_k, oz);  // T2

          // Initialize d_r4 = dd1 * C1t + separated D_{2t}
          parallel_for(dev, rr, [=] __device__(i64 idx) {
            const i64 p = idx % r64;
            const i64 q = idx / r64;
            double v = d_dd1[idx] * d_r5[idx];
            const double lp = d_lam[p], lq = d_lam[q];
            const double m_pq = (lp < lq) ? lp : lq;
            const double thr = 1.0e-2 * (m_pq > 1.0 ? m_pq : 1.0);
            if (fabs(lp - lq) > thr) {
              const i64 idx_t = q + p * r64;
              const double num = (d_r3[idx] + d_r3[idx_t]) + (d_r2[idx] + d_r2[idx_t]);
              v += num / (lp - lq);
            }
            d_r4[idx] = v;
          });

          // Near-degenerate pairs via block-per-pair GPU kernel
          if (npairs > 0 && n_act_r > 0) {
            parallel_for(dev, rr, [=] __device__(i64 idx) { d_abs_y1[idx] = fabs(d_r1[idx]); });
            v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_abs_y1, r_k, d_abs_c0, r_k, 0.0, d_bnd, r_k, oz);
            dyson_dd2_near_kernel<<<npairs, 256, 0, dev.stream()>>>(npairs, d_pl, d_ql, r_k, n_act_r, d_act_r, d_lam,
                                                                    d_r1, d_c0t, d_bnd, d_r4);
            LDFT_CUDA(gpuGetLastError());
          }
          antisymmetrize_cm(dev, r_k, d_r4);

          // wc1x += L_K (U d_r4 U^T) L_K^T
          v7_gemm(dev, 'N', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r4, r_k, 0.0, d_r2, r_k, oz);
          v7_gemm(dev, 'N', 'T', r_k, r_k, r_k, 1.0, d_r2, r_k, d_y0, r_k, 0.0, d_r3, r_k, oz);
          v7_gemm(dev, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r3, r_k, 0.0, d_nr, naux, oz);
          v7_gemm(dev, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 1.0, wc1x, naux, oz);
          antisymmetrize_cm(dev, naux, wc1x);
        }
      }
    } else {
      // ralda_mode == 1: Exact unfloored neutral-X Gauss-Legendre lambda in [0, 1] via push-through:
      //   Pi0^{1/2}, X = Pi0^{1/2} K Pi0^{1/2} = U_X diag(x_k) U_X^T, F = K Pi0^{1/2} U_X
      //   T_0(lam) = K - F diag(lam / (1 + lam * x_k)) F^T = K (I + lam Pi0 K)^{-1}.
      dev.copy(d_tmpp, d_pi0, static_cast<std::size_t>(nn) * sizeof(double));
      sym_eigh(dev, naux, d_tmpp, d_xeig, h_eig);
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double ev_p = d_xeig[col];
        d_tmpp2[idx] = d_tmpp[idx] * ((ev_p > 0.0) ? sqrt(ev_p) : 0.0);
      });
      v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpp2, naux, d_tmpp, naux, 0.0, d_phalf, naux, oz);
      symmetrize_cm(dev, naux, d_phalf);

      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_phalf, naux, d_k_aux, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_phalf, naux, 0.0, d_ux, naux, oz);
      sym_eigh(dev, naux, d_ux, d_xeig, h_eig);

      // F = K Pi0^{1/2} U_X
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_k_aux, naux, d_phalf, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_ux, naux, 0.0, d_fmat, naux, oz);

      const double x_min = h_eig.empty() ? 0.0 : h_eig.front();
      const double x_max = h_eig.empty() ? 0.0 : h_eig.back();
      const bool use_32 = (x_max > 8.0 || x_min < -0.5);
      const auto& gl_lam = use_32 ? gl32_lam : gl16_lam;
      const auto& gl_w = use_32 ? gl32_w : gl16_w;
      const int n_gl = static_cast<int>(gl_lam.size());

      dev.zero(d_wc0, static_cast<std::size_t>(nn) * sizeof(double));
      if (need_mag) dev.zero(d_wc1, static_cast<std::size_t>(3 * nn) * sizeof(double));
      double ew = 0.0;

      for (int q = 0; q < n_gl; ++q) {
        const double lam = gl_lam[static_cast<std::size_t>(q)];
        const double wlam = gl_w[static_cast<std::size_t>(q)];
        const double wl = wlam * lam;

        // T_0(lam) = K - F diag(lam / max(1 + lam * x_k, 0.05)) F^T
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double denom = fmax(1.0 + lam * d_xeig[col], 0.05);
          d_tmpp[idx] = d_fmat[idx] * (lam / denom);
        });
        dev.copy(d_t0, d_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
        v7_gemm(dev, 'N', 'T', naux, naux, naux, -1.0, d_tmpp, naux, d_fmat, naux, 1.0, d_t0, naux, oz);
        symmetrize_cm(dev, naux, d_t0);

        // Q_0 = T_0 Pi_0, Q0V = Q_0 V_lo
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_t0, naux, d_pi0, naux, 0.0, d_q0, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_q0, naux, d_v_lo, naux, 0.0, d_q0v, naux, oz);

        // Energy: e_val -= wlam * lam * Tr(V_lo Pi0 T0 Pi0) = -wl * Tr(Q0V * Pi0)
        ew -= wl * trace_prod(dev, naux, d_q0v, d_pi0, true, d_acc);

        // wc0 -= wl * (Q0V + Q0V^T - lam * Q0V @ Q0^T)
        v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_q0v, naux, d_q0, naux, 0.0, d_tmpp, naux, oz);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 c = idx / naux64;
          d_wc0[idx] -= wl * (d_q0v[p + c * naux64] + d_q0v[c + p * naux64] - lam * d_tmpp[idx]);
        });

        // Optional exact dE/dV_lo = -scale * wl * (Pi0 T0 Pi0 + dk_dvlo * P_lam V_lo P_lam),
        // where P_lam = Pi0 - lam Pi0 T0 Pi0 and dk_dvlo = 0.5 for nocc_full == 1 (2e algebraic PGG) else 1.0.
        if (d_m_v_lo) {
          const double dk_dvlo = (nocc_full == 1) ? 0.5 : 1.0;
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_q0, naux, 0.0, d_tmpp, naux, oz);  // Pi0 T0 Pi0
          parallel_for(dev, nn, [=] __device__(i64 idx) {
            d_m_v_lo[idx] -= (scale * wl) * d_tmpp[idx];
            d_tmpp2[idx] = d_pi0[idx] - lam * d_tmpp[idx];  // P_lam (sym)
          });
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp2, naux, d_v_lo, naux, 0.0, d_tmpp, naux, oz);
          v7_gemm(dev, 'N', 'N', naux, naux, naux, -scale * wl * dk_dvlo, d_tmpp, naux, d_tmpp2, naux, 1.0, d_m_v_lo,
                  naux, oz);
        }

        // Magnetic Wc1: S0 = V_lo - lam * Q0V^T; for each x:
        //   T1 = -lam T0 Pi1 T0, Q1 = T1 Pi0 + T0 Pi1, R1 = Q1 S0, wc1 -= wl * (R1 - R1^T)
        if (need_mag) {
          parallel_for(dev, nn, [=] __device__(i64 idx) {
            const i64 p = idx % naux64;
            const i64 c = idx / naux64;
            d_s0[idx] = d_v_lo[idx] - lam * d_q0v[c + p * naux64];
          });
          for (int x = 0; x < 3; ++x) {
            const double* pi1x = d_pi1 + x * nn;
            double* wc1x = d_wc1 + x * nn;
            v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_t0, naux, pi1x, naux, 0.0, d_tmpp, naux, oz);  // T0 Pi1
            v7_gemm(dev, 'N', 'N', naux, naux, naux, -lam, d_tmpp, naux, d_t0, naux, 0.0, d_tmpp2, naux, oz);  // T1
            v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp2, naux, d_pi0, naux, 1.0, d_tmpp, naux, oz);  // Q1
            v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_s0, naux, 0.0, d_tmpp3, naux, oz);   // R1
            parallel_for(dev, nn, [=] __device__(i64 idx) {
              const i64 p = idx % naux64;
              const i64 c = idx / naux64;
              wc1x[idx] -= wl * (d_tmpp3[p + c * naux64] - d_tmpp3[c + p * naux64]);
            });
          }
        }
      }
      ec_dyson += scale * ew;
      symmetrize_cm(dev, naux, d_wc0);
      if (need_mag) {
        for (int x = 0; x < 3; ++x) antisymmetrize_cm(dev, naux, d_wc1 + x * nn);
      }
    }

    // 3b) Fused MR-OS-Ring (do_mr_ring) or v8 Design B ring_diff = c*[R_OS(V_hi) - R_OS(V_lo)] (do_mr_ring_diff),
    //     reusing Pi0 and Pi1 in the same frequency loop!
    auto accum_os_ring_term = [&](const double* d_vh, double alpha_s, double w_ring, double* d_mv_pos, double* d_mv_neg,
                                  double& e_tot_acc, double& e_ss_acc) {
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_pi0, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 0.0, d_tmpp2, naux, oz);
      double* d_mu = d_tmpp3;  // reuse first naux entries of d_tmpp3 (d_tmpp2 holds eigenvectors U)
      sym_eigh(dev, naux, d_tmpp2, d_mu, h_eig);

      auto f_rpa_eig = [](double x) -> double {
        if (x <= 0.0) return 0.0;
        if (x < 1.0e-4) {
          return -x * x * (0.5 - x * ((1.0 / 3.0) - x * (0.25 - 0.2 * x)));
        }
        return std::log1p(x) - x;
      };
      double ew_tot = 0.0, ew_ss = 0.0;
      for (double mu : h_eig) {
        if (mu > 0.0) {
          const double x1 = alpha_s * mu;
          ew_tot += f_rpa_eig(x1);
          ew_ss += 2.0 * f_rpa_eig(0.5 * x1);
        }
      }
      e_tot_acc += scale * ew_tot;
      e_ss_acc += scale * ew_ss;

      if (w_ring == 0.0) return;

      // Ground-state Wc0 += w_ring * V^{1/2} U diag(-0.5*a^2*mu / ((1+a*mu)(1+0.5*a*mu))) U^T V^{1/2}
      const double neg_half_a2 = -0.5 * alpha_s * alpha_s;
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double mu = fmax(d_mu[col], 0.0);
        const double x1 = alpha_s * mu;
        const double coef = (w_ring * neg_half_a2 * mu) / ((1.0 + x1) * (1.0 + 0.5 * x1));
        d_tmpp[idx] = d_tmpp2[idx] * coef;
      });
      v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 1.0, d_wc0, naux, oz);
      symmetrize_cm(dev, naux, d_wc0);

      // Exact cancellation-free d(w_ring * R_OS(alpha*V))/dV = w_ring * scale * Pi0 S Pi0
      if (d_mv_pos || d_mv_neg) {
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double mu = fmax(d_mu[col], 0.0);
          const double x1 = alpha_s * mu;
          const double coef = (w_ring * neg_half_a2) / ((1.0 + x1) * (1.0 + 0.5 * x1));
          d_tmpp[idx] = d_tmpp2[idx] * coef;
        });
        v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 0.0, d_wtilde, naux, oz);
        v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_wtilde, naux, 0.0, d_tmpp, naux, oz);
        if (d_mv_pos) {
          v7_gemm(dev, 'N', 'N', naux, naux, naux, +scale, d_tmpp, naux, d_pi0, naux, 1.0, d_mv_pos, naux, oz);
        }
        if (d_mv_neg) {
          v7_gemm(dev, 'N', 'N', naux, naux, naux, -scale, d_tmpp, naux, d_pi0, naux, 1.0, d_mv_neg, naux, oz);
        }
      }

      // Magnetic Wc1 += w_ring * (-W_tilde(a) Pi1 W_tilde(a) + 2 * W_tilde(0.5*a) Pi1 W_tilde(0.5*a))
      if (need_mag) {
        const double s_list[2] = {alpha_s, 0.5 * alpha_s};
        const double w_sign[2] = {-w_ring, +2.0 * w_ring};
        for (int pass = 0; pass < 2; ++pass) {
          const double s_cur = s_list[pass];
          const double w_cur = w_sign[pass];
          parallel_for(dev, nn, [=] __device__(i64 idx) {
            const i64 col = idx / naux64;
            const double mu = fmax(d_mu[col], 0.0);
            d_tmpp[idx] = d_tmpp2[idx] * (s_cur / (1.0 + s_cur * mu));
          });
          v7_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
          v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 0.0, d_wtilde, naux, oz);
          symmetrize_cm(dev, naux, d_wtilde);
          for (int x = 0; x < 3; ++x) {
            const double* pi1x = d_pi1 + x * nn;
            double* wc1x = d_wc1 + x * nn;
            v7_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_wtilde, naux, pi1x, naux, 0.0, d_tmpp, naux, oz);
            v7_gemm(dev, 'N', 'N', naux, naux, naux, w_cur, d_tmpp, naux, d_wtilde, naux, 1.0, wc1x, naux, oz);
            if (pass == 1) antisymmetrize_cm(dev, naux, wc1x);
          }
        }
      }
    };

    if (do_mr_ring) {
      accum_os_ring_term(d_vmr_half, alpha_mr, 1.0, d_m_v_hi, d_m_v_lo, ec_mr_ring_tot, ec_mr_ring_ss);
    } else if (do_mr_ring_diff) {
      double e_tot_hi = 0.0, e_ss_hi = 0.0, e_tot_lo = 0.0, e_ss_lo = 0.0;
      accum_os_ring_term(d_vhi_half, 1.0, +c_rd, d_m_v_hi, nullptr, e_tot_hi, e_ss_hi);
      accum_os_ring_term(d_vlo_half_rd, 1.0, -c_rd, d_m_v_lo, nullptr, e_tot_lo, e_ss_lo);
      ec_mr_ring_tot += (e_tot_hi - e_ss_hi);  // stores R_OS(V_hi)
      ec_mr_ring_ss += (e_tot_lo - e_ss_lo);   // stores R_OS(V_lo)
    }

    // 4) Exact Casida/ACFD (complex_rpa_mode=1) contractions of (Wc0, Wc1) into (p0, gam0, p1, gam1)
    v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_b0, static_cast<int>(nov), d_wc0, naux, 0.0,
            d_chi, static_cast<int>(nov), oz);
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 i = (idx / nv64) % noc64;
      const double d = d_ev[a] - d_eo[i];
      d_gam0[idx] += scale * (2.0 * kSpinFactor * d / (d * d + w2)) * d_chi[idx];
    });

    v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_xr, static_cast<int>(nov), d_wc0, naux, 0.0, d_yr,
            static_cast<int>(nov), oz);
    v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_xi, static_cast<int>(nov), d_wc0, naux, 0.0, d_yi,
            static_cast<int>(nov), oz);

    // P0_vv += (-2s*scale) * (yr_pa^T xr_pa - yi_pa^T xi_pa)
    v7_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), +1.0, d_yr, nv, d_xr, nv, 0.0, d_tvv, nv, oz);
    v7_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), -1.0, d_yi, nv, d_xi, nv, 1.0, d_tvv, nv, oz);
    accum_sym_row(dev, nv, -2.0 * kSpinFactor * scale, d_tvv, d_p0_vv);

    // P0_oo += (+2s*scale) * (xr_o yr_o^T - xi_o yi_o^T)
    transpose_pair_pia_to_ipa_signed(dev, naux, noc, nv, d_xr, d_xi, -1.0, d_ipa1);
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_yr, d_yi, d_ipa2);
    v7_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
            static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, noc, oz);
    accum_sym_row(dev, noc, +2.0 * kSpinFactor * scale, d_too, d_p0_oo);

    if (need_mag) {
      for (int x = 0; x < 3; ++x) {
        const double* wc1x = d_wc1 + x * nn;
        const double* b1x = d_b1 + x * nbuf;
        const double* d1r = d_d1r + x * nbuf;
        const double* d1i = d_d1i + x * nbuf;
        double* gam1x = d_gam1 + x * nbuf;
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double d = d_ev[a] - d_eo[i];
          const double inv = 1.0 / (d * d + w2);
          const double gr = d * inv;
          const double gi = w * inv;
          const double dr = d1r[idx], di = d1i[idx];
          d_chi1[idx] = -2.0 * kSpinFactor * (gr * dr - gi * di);
          d_psi1[idx] = gi * dr + gr * di;
        });
        v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, b1x, static_cast<int>(nov), d_wc0, naux, 0.0,
                d_wb1, static_cast<int>(nov), oz);
        v7_gemm(dev, 'N', 'T', static_cast<int>(nov), naux, naux, 1.0, d_b0, static_cast<int>(nov), wc1x, naux, 0.0,
                d_wc1b0, static_cast<int>(nov), oz);
        v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_chi1, static_cast<int>(nov), d_wc0, naux, 0.0,
                d_chi, static_cast<int>(nov), oz);
        v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_psi1, static_cast<int>(nov), d_wc0, naux, 0.0,
                d_chi1, static_cast<int>(nov), oz);
        const double inv2s = 1.0 / (2.0 * kSpinFactor);
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double d = d_ev[a] - d_eo[i];
          const double inv = 1.0 / (d * d + w2);
          const double gr = d * inv;
          const double gi = w * inv;
          const double chi0 = 2.0 * kSpinFactor * gr;
          const double wb1 = d_wb1[idx];
          const double wc1b0 = d_wc1b0[idx];
          const double wchi1 = d_chi[idx];
          const double wpsi1 = d_chi1[idx];
          gam1x[idx] += scale * (chi0 * wb1 - (2.0 * kSpinFactor * gi) * wc1b0 + wchi1);
          d_yr[idx] = gr * wb1 - 0.5 * gi * wc1b0 + inv2s * wchi1;
          d_yi[idx] = gi * wb1 + 0.5 * gr * wc1b0 - wpsi1;
        });

        // P1_vv[x] += (-2s*scale) * (t_vv - t_vv^T)
        v7_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), +1.0, d_xr, nv, d_yr, nv, 0.0, d_tvv, nv, oz);
        v7_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), -1.0, d_xi, nv, d_yi, nv, 1.0, d_tvv, nv, oz);
        accum_antisym_row(dev, nv, -2.0 * kSpinFactor * scale, d_tvv, d_p1_vv + x * nvv);

        // P1_oo[x] += (+2s*scale) * (t_oo - t_oo^T)
        transpose_pair_pia_to_ipa_signed(dev, naux, noc, nv, d_yr, d_yi, -1.0, d_ipa1);
        transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_xr, d_xi, d_ipa2);
        v7_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
                static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, noc, oz);
        accum_antisym_row(dev, noc, +2.0 * kSpinFactor * scale, d_too, d_p1_oo + x * noo);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Part B: Exact 2-index GPU 28-node contour-shifted sigma^2-Laplace-Casida
//         OS-MP2(v_hi) - OS-MP2(v_lo) weighted by c_mr_os
// ---------------------------------------------------------------------------

void run_part_b_mros(Device& dev, int naux, int noc, int nv, const double* eo_act, const double* ev,
                     const double* d_b0, const double* d_b1, const double* d_f1_oo_cm, const double* d_f1_vv_cm,
                     const double* d_v_lo, const double* d_v_hi, const V7NmrOpts& opts, double* d_p0_oo,
                     double* d_p0_vv, double* d_gam0, double* d_p1_oo, double* d_p1_vv, double* d_gam1,
                     double* d_m_v_lo, double* d_m_v_hi, double& ec_os_hi, double& ec_os_lo) {
  ec_os_hi = 0.0;
  ec_os_lo = 0.0;
  if (noc <= 0 || nv <= 0 || opts.sigma2 <= 0.0 || opts.omega_hi <= opts.omega_lo) return;

  const Sigma2LaplaceRule rule = sigma2_p1_nodes(opts.sigma2);
  const bool need_mag = opts.need_mag;
  const double c_wt = opts.c_mr_os;
  const bool do_resp = (c_wt != 0.0);
  const int oz = opts.ozaki_slices;

  // Fermi-level shift mu = 0.5 * (max(eo) + min(ev)) so ao <= 0 and av >= 0 -> zero overflow!
  double eo_max = eo_act[0];
  double ev_min = ev[0];
  for (int i = 1; i < noc; ++i) eo_max = std::max(eo_max, eo_act[i]);
  for (int a = 1; a < nv; ++a) ev_min = std::min(ev_min, ev[a]);
  const double mu = 0.5 * (eo_max + ev_min);

  std::vector<double> h_ao(static_cast<std::size_t>(noc));
  std::vector<double> h_av(static_cast<std::size_t>(nv));
  for (int i = 0; i < noc; ++i) h_ao[static_cast<std::size_t>(i)] = eo_act[i] - mu;
  for (int a = 0; a < nv; ++a) h_av[static_cast<std::size_t>(a)] = ev[a] - mu;

  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nn = naux64 * naux64;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = naux64 * nov;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;

  ArenaScope sc_b(dev.arena());
  auto& ar = dev.arena();

  double* d_ao = ar.alloc<double>(noc);
  double* d_av = ar.alloc<double>(nv);
  dev.upload(d_ao, h_ao.data(), h_ao.size() * sizeof(double));
  dev.upload(d_av, h_av.data(), h_av.size() * sizeof(double));

  // Pre-transpose B0 (and B1[0..2]) into IPA layout (naux*nv x noc col-major) for fast O(N^3) oo contractions
  double* d_b0_ipa = ar.alloc<double>(nbuf);
  transpose_pia_to_ipa(dev, naux, noc, nv, d_b0, d_b0_ipa);
  double* d_b1_ipa = (need_mag && do_resp) ? ar.alloc<double>(3 * nbuf) : nullptr;
  if (d_b1_ipa) {
    for (int x = 0; x < 3; ++x) {
      transpose_pia_to_ipa(dev, naux, noc, nv, d_b1 + x * nbuf, d_b1_ipa + x * nbuf);
    }
  }

  // Node workspace (real & imaginary parts; imaginary buffers reused across the 6 complex nodes)
  double* d_eo0_r = ar.alloc<double>(noc);
  double* d_eo0_i = ar.alloc<double>(noc);
  double* d_ev0_r = ar.alloc<double>(nv);
  double* d_ev0_i = ar.alloc<double>(nv);

  double* d_a0_r = ar.alloc<double>(nbuf);
  double* d_a0_i = ar.alloc<double>(nbuf);
  double* d_x0_r = ar.alloc<double>(nn);
  double* d_x0_i = ar.alloc<double>(nn);
  double* d_t1_r = ar.alloc<double>(nn);
  double* d_t1_i = ar.alloc<double>(nn);
  double* d_t2_r = ar.alloc<double>(nn);
  double* d_t2_i = ar.alloc<double>(nn);
  double* d_t3_r = ar.alloc<double>(nn);
  double* d_t3_i = ar.alloc<double>(nn);
  double* d_w0_r = ar.alloc<double>(nn);
  double* d_w0_i = ar.alloc<double>(nn);
  double* d_acc = ar.alloc<double>(1);

  double* d_bo0_r = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_bo0_i = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wbo0_r = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wbo0_i = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_bv0_r = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_bv0_i = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wbv0_r = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wbv0_i = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wbv0_ipa_r = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_wbv0_ipa_i = do_resp ? ar.alloc<double>(nbuf) : nullptr;

  double* d_d1o_r = do_resp ? ar.alloc<double>(noo) : nullptr;
  double* d_d1o_i = do_resp ? ar.alloc<double>(noo) : nullptr;
  double* d_d1v_r = do_resp ? ar.alloc<double>(nvv) : nullptr;
  double* d_d1v_i = do_resp ? ar.alloc<double>(nvv) : nullptr;
  double* d_q0o_r = do_resp ? ar.alloc<double>(noo) : nullptr;
  double* d_q0o_i = do_resp ? ar.alloc<double>(noo) : nullptr;
  double* d_q0v_r = do_resp ? ar.alloc<double>(nvv) : nullptr;
  double* d_q0v_i = do_resp ? ar.alloc<double>(nvv) : nullptr;
  double* d_dp0o_r = do_resp ? ar.alloc<double>(noo) : nullptr;
  double* d_dp0o_i = do_resp ? ar.alloc<double>(noo) : nullptr;
  double* d_dp0v_r = do_resp ? ar.alloc<double>(nvv) : nullptr;
  double* d_dp0v_i = do_resp ? ar.alloc<double>(nvv) : nullptr;

  // Magnetic-only workspace
  double* d_eo1_r = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_eo1_i = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_ev1_r = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_ev1_i = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_tmp_ipa_r = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_tmp_ipa_i = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_bo1_r = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_bo1_i = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_bv1_r = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_bv1_i = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_a1_r = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_a1_i = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_x1_r = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;
  double* d_x1_i = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;
  double* d_w1_r = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;
  double* d_w1_i = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;
  double* d_q1o_r = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_q1o_i = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_q1v_r = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_q1v_i = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_dp1o_r = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_dp1o_i = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_dp1v_r = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_dp1v_i = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_numo_r = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_numo_i = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_numv_r = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_numv_i = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;

  struct NodeSpec {
    Cplx z;
    Cplx c;
    bool is_cplx;
  };
  std::vector<NodeSpec> nodes;
  nodes.reserve(rule.real_nodes.size() + rule.complex_pairs.size());
  for (const auto& r : rule.real_nodes) nodes.push_back({{r.t, 0.0}, {r.w, 0.0}, false});
  for (const auto& c : rule.complex_pairs) nodes.push_back({{c.re_z, c.im_z}, {c.re_c, c.im_c}, true});

  for (const auto& nd : nodes) {
    const Cplx z = nd.z;
    const Cplx cnode = nd.c;
    const Cplx cw = {c_wt * cnode.r, c_wt * cnode.i};
    const bool is_cplx = nd.is_cplx;
    const Cplx beta_o = {z.r, z.i};
    const Cplx beta_v = {-z.r, -z.i};

    // 1) eo0 = exp(+z * ao), ev0 = exp(-z * av)
    parallel_for(dev, noc64, [=] __device__(i64 i) {
      const Cplx e = cexp(cscale(beta_o, d_ao[i]));
      d_eo0_r[i] = e.r;
      if (is_cplx) d_eo0_i[i] = e.i;
    });
    parallel_for(dev, nv64, [=] __device__(i64 a) {
      const Cplx e = cexp(cscale(beta_v, d_av[a]));
      d_ev0_r[a] = e.r;
      if (is_cplx) d_ev0_i[a] = e.i;
    });

    // 2) A0 = eo0 * B0 * ev0 (and Bo0, Bv0 if do_resp)
    if (!is_cplx) {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double b = d_b0[idx];
        const double eo = d_eo0_r[i];
        const double evv = d_ev0_r[a];
        d_a0_r[idx] = eo * b * evv;
        if (do_resp) {
          d_bo0_r[idx] = eo * b;
          d_bv0_r[idx] = b * evv;
        }
      });
    } else {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double b = d_b0[idx];
        const Cplx eo = {d_eo0_r[i], d_eo0_i[i]};
        const Cplx evv = {d_ev0_r[a], d_ev0_i[a]};
        const Cplx eov = cmul(eo, evv);
        d_a0_r[idx] = b * eov.r;
        d_a0_i[idx] = b * eov.i;
        if (do_resp) {
          d_bo0_r[idx] = b * eo.r;
          d_bo0_i[idx] = b * eo.i;
          d_bv0_r[idx] = b * evv.r;
          d_bv0_i[idx] = b * evv.i;
        }
      });
    }

    // 3) X0 = A0 @ B0^T (complex symmetric naux x naux)
    v7_cgemm_split(dev, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_a0_r, is_cplx ? d_a0_i : nullptr,
                   static_cast<int>(nov), d_b0, nullptr, static_cast<int>(nov), 0.0, d_x0_r,
                   is_cplx ? d_x0_i : nullptr, naux, oz);
    symmetrize_cm(dev, naux, d_x0_r);
    if (is_cplx) symmetrize_cm(dev, naux, d_x0_i);

    // 4) Unweighted energies, W0 = -2 * cw * (V_hi X0 V_hi - V_lo X0 V_lo), and optional m_v_hi / m_v_lo
    // 4a) V_hi block: T1 = V_hi @ X0
    v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_hi, nullptr, naux, d_x0_r, is_cplx ? d_x0_i : nullptr,
                   naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz);
    {
      const double tr_rr = trace_prod(dev, naux, d_t1_r, d_t1_r, true, d_acc);
      if (!is_cplx) {
        ec_os_hi -= cnode.r * tr_rr;
      } else {
        const double tr_ii = trace_prod(dev, naux, d_t1_i, d_t1_i, true, d_acc);
        const double tr_ri = trace_prod(dev, naux, d_t1_r, d_t1_i, true, d_acc);
        ec_os_hi -= cnode.r * (tr_rr - tr_ii) - 2.0 * cnode.i * tr_ri;
      }
    }
    if (do_resp) {
      // T2 = (V_hi X0) V_hi
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_hi, nullptr,
                     naux, 0.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz);
      if (d_m_v_hi) {
        // S = X0 (V_hi X0) = X0 T1 -> m_v_hi += Re[-2 * cw * S]
        v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_x0_r, is_cplx ? d_x0_i : nullptr, naux, d_t1_r,
                       is_cplx ? d_t1_i : nullptr, naux, 0.0, d_t3_r, is_cplx ? d_t3_i : nullptr, naux, oz);
        if (!is_cplx) {
          parallel_for(dev, nn, [=] __device__(i64 idx) { d_m_v_hi[idx] += (-2.0 * cw.r) * d_t3_r[idx]; });
        } else {
          parallel_for(dev, nn, [=] __device__(i64 idx) {
            d_m_v_hi[idx] += -2.0 * (cw.r * d_t3_r[idx] - cw.i * d_t3_i[idx]);
          });
        }
      }
    }

    // 4b) V_lo block: T1 = V_lo @ X0
    v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, nullptr, naux, d_x0_r, is_cplx ? d_x0_i : nullptr,
                   naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz);
    {
      const double tr_rr = trace_prod(dev, naux, d_t1_r, d_t1_r, true, d_acc);
      if (!is_cplx) {
        ec_os_lo -= cnode.r * tr_rr;
      } else {
        const double tr_ii = trace_prod(dev, naux, d_t1_i, d_t1_i, true, d_acc);
        const double tr_ri = trace_prod(dev, naux, d_t1_r, d_t1_i, true, d_acc);
        ec_os_lo -= cnode.r * (tr_rr - tr_ii) - 2.0 * cnode.i * tr_ri;
      }
    }
    if (!do_resp) continue;

    // T2 -= (V_lo X0) V_lo -> W0 = -2 * cw * T2
    v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, -1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_lo, nullptr,
                   naux, 1.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz);
    if (!is_cplx) {
      parallel_for(dev, nn, [=] __device__(i64 idx) { d_w0_r[idx] = (-2.0 * cw.r) * d_t2_r[idx]; });
      symmetrize_cm(dev, naux, d_w0_r);
    } else {
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const double ur = d_t2_r[idx], ui = d_t2_i[idx];
        d_w0_r[idx] = -2.0 * (cw.r * ur - cw.i * ui);
        d_w0_i[idx] = -2.0 * (cw.r * ui + cw.i * ur);
      });
      symmetrize_cm(dev, naux, d_w0_r);
      symmetrize_cm(dev, naux, d_w0_i);
    }
    if (d_m_v_lo) {
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_x0_r, is_cplx ? d_x0_i : nullptr, naux, d_t1_r,
                     is_cplx ? d_t1_i : nullptr, naux, 0.0, d_t3_r, is_cplx ? d_t3_i : nullptr, naux, oz);
      if (!is_cplx) {
        parallel_for(dev, nn, [=] __device__(i64 idx) { d_m_v_lo[idx] += (+2.0 * cw.r) * d_t3_r[idx]; });
      } else {
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          d_m_v_lo[idx] += +2.0 * (cw.r * d_t3_r[idx] - cw.i * d_t3_i[idx]);
        });
      }
    }

    // 5) Ground-state Gamma0 += Re[W0 @ A0] -> A0_cm @ W0_cm^T (W0 is symmetric)
    v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, +1.0, d_a0_r, static_cast<int>(nov), d_w0_r, naux, 1.0,
            d_gam0, static_cast<int>(nov), oz);
    if (is_cplx) {
      v7_gemm(dev, 'N', 'N', static_cast<int>(nov), naux, naux, -1.0, d_a0_i, static_cast<int>(nov), d_w0_i, naux, 1.0,
              d_gam0, static_cast<int>(nov), oz);
    }

    // 6) First divided differences d1_o(ao, +z) and d1_v(av, -z)
    parallel_for(dev, noo, [=] __device__(i64 idx) {
      const i64 i = idx % noc64;
      const i64 j = idx / noc64;
      const Cplx d = cexp_dd1(d_ao[i], d_ao[j], beta_o);
      d_d1o_r[idx] = d.r;
      if (is_cplx) d_d1o_i[idx] = d.i;
    });
    parallel_for(dev, nvv, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 b = idx / nv64;
      const Cplx d = cexp_dd1(d_av[a], d_av[b], beta_v);
      d_d1v_r[idx] = d.r;
      if (is_cplx) d_d1v_i[idx] = d.i;
    });

    // 7) Ground-state Q0_vv and P0_vv += Re[d1_v * Q0_vv]
    v7_cgemm_split(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_bo0_r, is_cplx ? d_bo0_i : nullptr,
                   static_cast<int>(nov), d_w0_r, is_cplx ? d_w0_i : nullptr, naux, 0.0, d_wbo0_r,
                   is_cplx ? d_wbo0_i : nullptr, static_cast<int>(nov), oz);
    v7_cgemm_split(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), 1.0, d_b0, nullptr, nv, d_wbo0_r,
                   is_cplx ? d_wbo0_i : nullptr, nv, 0.0, d_q0v_r, is_cplx ? d_q0v_i : nullptr, nv, oz);
    symmetrize_cm(dev, nv, d_q0v_r);
    if (is_cplx) symmetrize_cm(dev, nv, d_q0v_i);
    if (!is_cplx) {
      parallel_for(dev, nvv, [=] __device__(i64 idx) { d_dp0v_r[idx] = d_d1v_r[idx] * d_q0v_r[idx]; });
    } else {
      parallel_for(dev, nvv, [=] __device__(i64 idx) {
        const double dr = d_d1v_r[idx], di = d_d1v_i[idx];
        const double qr = d_q0v_r[idx], qi = d_q0v_i[idx];
        d_dp0v_r[idx] = dr * qr - di * qi;
        d_dp0v_i[idx] = dr * qi + di * qr;
      });
    }
    accum_sym_row(dev, nv, 1.0, d_dp0v_r, d_p0_vv);

    // 8) Ground-state Q0_oo and P0_oo += Re[d1_o * Q0_oo]
    v7_cgemm_split(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_bv0_r, is_cplx ? d_bv0_i : nullptr,
                   static_cast<int>(nov), d_w0_r, is_cplx ? d_w0_i : nullptr, naux, 0.0, d_wbv0_r,
                   is_cplx ? d_wbv0_i : nullptr, static_cast<int>(nov), oz);
    transpose_pia_to_ipa(dev, naux, noc, nv, d_wbv0_r, d_wbv0_ipa_r);
    if (is_cplx) transpose_pia_to_ipa(dev, naux, noc, nv, d_wbv0_i, d_wbv0_ipa_i);
    v7_cgemm_split(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), 1.0, d_wbv0_ipa_r,
                   is_cplx ? d_wbv0_ipa_i : nullptr, static_cast<int>(naux64 * nv64), d_b0_ipa, nullptr,
                   static_cast<int>(naux64 * nv64), 0.0, d_q0o_r, is_cplx ? d_q0o_i : nullptr, noc, oz);
    symmetrize_cm(dev, noc, d_q0o_r);
    if (is_cplx) symmetrize_cm(dev, noc, d_q0o_i);
    if (!is_cplx) {
      parallel_for(dev, noo, [=] __device__(i64 idx) { d_dp0o_r[idx] = d_d1o_r[idx] * d_q0o_r[idx]; });
    } else {
      parallel_for(dev, noo, [=] __device__(i64 idx) {
        const double dr = d_d1o_r[idx], di = d_d1o_i[idx];
        const double qr = d_q0o_r[idx], qi = d_q0o_i[idx];
        d_dp0o_r[idx] = dr * qr - di * qi;
        d_dp0o_i[idx] = dr * qi + di * qr;
      });
    }
    accum_sym_row(dev, noc, 1.0, d_dp0o_r, d_p0_oo);

    // 9) First-order magnetic response (x = 0, 1, 2)
    if (!need_mag) continue;
    for (int x = 0; x < 3; ++x) {
      const double* b1x = d_b1 + x * nbuf;
      const double* b1x_ipa = d_b1_ipa + x * nbuf;
      const double* f1o = d_f1_oo_cm + x * noo;
      const double* f1v = d_f1_vv_cm + x * nvv;
      double* gam1x = d_gam1 + x * nbuf;

      // eo1 = d1_o * f1_oo (complex skew-sym), ev1 = d1_v * f1_vv (complex skew-sym)
      parallel_for(dev, noo, [=] __device__(i64 idx) {
        const double fv = f1o[idx];
        d_eo1_r[idx] = d_d1o_r[idx] * fv;
        if (is_cplx) d_eo1_i[idx] = d_d1o_i[idx] * fv;
      });
      parallel_for(dev, nvv, [=] __device__(i64 idx) {
        const double fv = f1v[idx];
        d_ev1_r[idx] = d_d1v_r[idx] * fv;
        if (is_cplx) d_ev1_i[idx] = d_d1v_i[idx] * fv;
      });

      // eo1 @ B0 -> in IPA: B0_ipa @ eo1^T -> transpose to PIA in d_bo1
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(naux64 * nv64), noc, noc, 1.0, d_b0_ipa, nullptr,
                     static_cast<int>(naux64 * nv64), d_eo1_r, is_cplx ? d_eo1_i : nullptr, noc, 0.0, d_tmp_ipa_r,
                     is_cplx ? d_tmp_ipa_i : nullptr, static_cast<int>(naux64 * nv64), oz);
      transpose_ipa_to_pia(dev, naux, noc, nv, d_tmp_ipa_r, d_bo1_r);
      if (is_cplx) transpose_ipa_to_pia(dev, naux, noc, nv, d_tmp_ipa_i, d_bo1_i);

      // B0 @ ev1 -> in PIA (nv, naux*noc): ev1^T @ B0 -> store in d_bv1
      v7_cgemm_split(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, 1.0, d_ev1_r, is_cplx ? d_ev1_i : nullptr,
                     nv, d_b0, nullptr, nv, 0.0, d_bv1_r, is_cplx ? d_bv1_i : nullptr, nv, oz);

      // Combine:
      //   A1  = (eo0 * B1 + eo1 @ B0) * ev0 + eo0 * (B0 @ ev1)
      //   Bo1 = eo0 * B1 + eo1 @ B0
      //   Bv1 = B1 * ev0 + B0 @ ev1
      if (!is_cplx) {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double b1 = b1x[idx];
          const double eo = d_eo0_r[i];
          const double evv = d_ev0_r[a];
          const double bo1 = eo * b1 + d_bo1_r[idx];
          const double bev1 = d_bv1_r[idx];
          d_bo1_r[idx] = bo1;
          d_bv1_r[idx] = b1 * evv + bev1;
          d_a1_r[idx] = bo1 * evv + eo * bev1;
        });
      } else {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double b1 = b1x[idx];
          const Cplx eo = {d_eo0_r[i], d_eo0_i[i]};
          const Cplx evv = {d_ev0_r[a], d_ev0_i[a]};
          const Cplx bo1 = {eo.r * b1 + d_bo1_r[idx], eo.i * b1 + d_bo1_i[idx]};
          const Cplx bev1 = {d_bv1_r[idx], d_bv1_i[idx]};
          const Cplx bv1 = {b1 * evv.r + bev1.r, b1 * evv.i + bev1.i};
          const Cplx a1 = cadd(cmul(bo1, evv), cmul(eo, bev1));
          d_bo1_r[idx] = bo1.r;
          d_bo1_i[idx] = bo1.i;
          d_bv1_r[idx] = bv1.r;
          d_bv1_i[idx] = bv1.i;
          d_a1_r[idx] = a1.r;
          d_a1_i[idx] = a1.i;
        });
      }

      // X1 = antisym(A1 @ B0^T - A0 @ B1^T)
      v7_cgemm_split(dev, 'T', 'N', naux, naux, static_cast<int>(nov), +1.0, d_a1_r, is_cplx ? d_a1_i : nullptr,
                     static_cast<int>(nov), d_b0, nullptr, static_cast<int>(nov), 0.0, d_x1_r,
                     is_cplx ? d_x1_i : nullptr, naux, oz);
      v7_cgemm_split(dev, 'T', 'N', naux, naux, static_cast<int>(nov), -1.0, d_a0_r, is_cplx ? d_a0_i : nullptr,
                     static_cast<int>(nov), b1x, nullptr, static_cast<int>(nov), 1.0, d_x1_r,
                     is_cplx ? d_x1_i : nullptr, naux, oz);
      antisymmetrize_cm(dev, naux, d_x1_r);
      if (is_cplx) antisymmetrize_cm(dev, naux, d_x1_i);

      // W1 = -2 * cw * (V_hi X1 V_hi - V_lo X1 V_lo) (complex skew-sym)
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_hi, nullptr, naux, d_x1_r, is_cplx ? d_x1_i : nullptr,
                     naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_hi, nullptr,
                     naux, 0.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, nullptr, naux, d_x1_r, is_cplx ? d_x1_i : nullptr,
                     naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, -1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_lo, nullptr,
                     naux, 1.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz);
      if (!is_cplx) {
        parallel_for(dev, nn, [=] __device__(i64 idx) { d_w1_r[idx] = (-2.0 * cw.r) * d_t2_r[idx]; });
        antisymmetrize_cm(dev, naux, d_w1_r);
      } else {
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const double ur = d_t2_r[idx], ui = d_t2_i[idx];
          d_w1_r[idx] = -2.0 * (cw.r * ur - cw.i * ui);
          d_w1_i[idx] = -2.0 * (cw.r * ui + cw.i * ur);
        });
        antisymmetrize_cm(dev, naux, d_w1_r);
        antisymmetrize_cm(dev, naux, d_w1_i);
      }

      // gam1[x] += Re[-W1 @ A0 + W0 @ A1] -> in col-major (nov, naux): -A0 @ W1^T + A1 @ W0^T
      v7_gemm(dev, 'N', 'T', static_cast<int>(nov), naux, naux, -1.0, d_a0_r, static_cast<int>(nov), d_w1_r, naux, 1.0,
              gam1x, static_cast<int>(nov), oz);
      v7_gemm(dev, 'N', 'T', static_cast<int>(nov), naux, naux, +1.0, d_a1_r, static_cast<int>(nov), d_w0_r, naux, 1.0,
              gam1x, static_cast<int>(nov), oz);
      if (is_cplx) {
        v7_gemm(dev, 'N', 'T', static_cast<int>(nov), naux, naux, +1.0, d_a0_i, static_cast<int>(nov), d_w1_i, naux,
                1.0, gam1x, static_cast<int>(nov), oz);
        v7_gemm(dev, 'N', 'T', static_cast<int>(nov), naux, naux, -1.0, d_a1_i, static_cast<int>(nov), d_w0_i, naux,
                1.0, gam1x, static_cast<int>(nov), oz);
      }

      // W_Bo1 = W0 @ Bo1 - W1 @ Bo0 -> reuse d_a1 as W_Bo1 (A1 no longer needed!)
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(nov), naux, naux, +1.0, d_bo1_r, is_cplx ? d_bo1_i : nullptr,
                     static_cast<int>(nov), d_w0_r, is_cplx ? d_w0_i : nullptr, naux, 0.0, d_a1_r,
                     is_cplx ? d_a1_i : nullptr, static_cast<int>(nov), oz);
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(nov), naux, naux, -1.0, d_bo0_r, is_cplx ? d_bo0_i : nullptr,
                     static_cast<int>(nov), d_w1_r, is_cplx ? d_w1_i : nullptr, naux, 1.0, d_a1_r,
                     is_cplx ? d_a1_i : nullptr, static_cast<int>(nov), oz);

      // Q1_vv = antisym(B0^T @ W_Bo1 - B1^T @ W0_Bo0)
      v7_cgemm_split(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), +1.0, d_b0, nullptr, nv, d_a1_r,
                     is_cplx ? d_a1_i : nullptr, nv, 0.0, d_q1v_r, is_cplx ? d_q1v_i : nullptr, nv, oz);
      v7_cgemm_split(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), -1.0, b1x, nullptr, nv, d_wbo0_r,
                     is_cplx ? d_wbo0_i : nullptr, nv, 1.0, d_q1v_r, is_cplx ? d_q1v_i : nullptr, nv, oz);
      antisymmetrize_cm(dev, nv, d_q1v_r);
      if (is_cplx) antisymmetrize_cm(dev, nv, d_q1v_i);

      exp_frechet_deriv1_accum_row(dev, nv, beta_v, is_cplx, h_av.data(), d_av, f1v, d_q0v_r, d_q0v_i, d_q1v_r,
                                   d_q1v_i, d_d1v_r, d_d1v_i, d_ev1_r, d_ev1_i, d_dp0v_r, d_dp0v_i, d_dp1v_r, d_dp1v_i,
                                   d_numv_r, d_numv_i, d_p1_vv + x * nvv, oz);

      // W_Bv1 = W0 @ Bv1 - W1 @ Bv0 -> reuse d_a1
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(nov), naux, naux, +1.0, d_bv1_r, is_cplx ? d_bv1_i : nullptr,
                     static_cast<int>(nov), d_w0_r, is_cplx ? d_w0_i : nullptr, naux, 0.0, d_a1_r,
                     is_cplx ? d_a1_i : nullptr, static_cast<int>(nov), oz);
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(nov), naux, naux, -1.0, d_bv0_r, is_cplx ? d_bv0_i : nullptr,
                     static_cast<int>(nov), d_w1_r, is_cplx ? d_w1_i : nullptr, naux, 1.0, d_a1_r,
                     is_cplx ? d_a1_i : nullptr, static_cast<int>(nov), oz);
      transpose_pia_to_ipa(dev, naux, noc, nv, d_a1_r, d_tmp_ipa_r);
      if (is_cplx) transpose_pia_to_ipa(dev, naux, noc, nv, d_a1_i, d_tmp_ipa_i);

      // Q1_oo = antisym(W_Bv1_ipa^T @ B0_ipa - W0_Bv0_ipa^T @ B1_ipa)
      v7_cgemm_split(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), +1.0, d_tmp_ipa_r,
                     is_cplx ? d_tmp_ipa_i : nullptr, static_cast<int>(naux64 * nv64), d_b0_ipa, nullptr,
                     static_cast<int>(naux64 * nv64), 0.0, d_q1o_r, is_cplx ? d_q1o_i : nullptr, noc, oz);
      v7_cgemm_split(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), -1.0, d_wbv0_ipa_r,
                     is_cplx ? d_wbv0_ipa_i : nullptr, static_cast<int>(naux64 * nv64), b1x_ipa, nullptr,
                     static_cast<int>(naux64 * nv64), 1.0, d_q1o_r, is_cplx ? d_q1o_i : nullptr, noc, oz);
      antisymmetrize_cm(dev, noc, d_q1o_r);
      if (is_cplx) antisymmetrize_cm(dev, noc, d_q1o_i);

      exp_frechet_deriv1_accum_row(dev, noc, beta_o, is_cplx, h_ao.data(), d_ao, f1o, d_q0o_r, d_q0o_i, d_q1o_r,
                                   d_q1o_i, d_d1o_r, d_d1o_i, d_eo1_r, d_eo1_i, d_dp0o_r, d_dp0o_i, d_dp1o_r, d_dp1o_i,
                                   d_numo_r, d_numo_i, d_p1_oo + x * noo, oz);
    }
  }
}

}  // namespace v7_nmr_detail

void v7_nmr_response_rks(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eo_act, const double* ev, const double* b0_ia,
                         const double* b1_ia, const double* f1_oo_act, const double* f1_vv, const double* points,
                         int npoints, const double* omegas, const double* weights, int nomega,
                         const V7NmrOpts& opts, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo,
                         double* p1_vv, double* gam1, double* m_v_lo, double* m_v_hi, double* out_e) {
  LDFT_REQUIRE(ncore >= 0 && ncore <= nocc_full, "gto_v7_nmr: invalid ncore " << ncore);
  LDFT_REQUIRE(opts.fxc_mode >= kDysonDrpa && opts.fxc_mode <= kDysonIsoPggUegCs1,
               "gto_v7_nmr: invalid fxc_mode " << opts.fxc_mode);
  LDFT_REQUIRE(opts.ralda_mode == 0 || opts.ralda_mode == 1,
               "gto_v7_nmr: invalid ralda_mode " << opts.ralda_mode);

  const int noc = nocc_full - ncore;
  const int nv = nvirt;
  const int nao = df_j.nao();
  const int naux = df_j.naux();
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nn = naux64 * naux64;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const i64 nbuf = naux64 * noc64 * nv64;

  // Zero all non-null host outputs up front
  if (p0_oo && noo > 0) std::memset(p0_oo, 0, static_cast<std::size_t>(noo) * sizeof(double));
  if (p0_vv && nvv > 0) std::memset(p0_vv, 0, static_cast<std::size_t>(nvv) * sizeof(double));
  if (gam0 && nbuf > 0) std::memset(gam0, 0, static_cast<std::size_t>(nbuf) * sizeof(double));
  if (opts.need_mag) {
    if (p1_oo && noo > 0) std::memset(p1_oo, 0, static_cast<std::size_t>(3 * noo) * sizeof(double));
    if (p1_vv && nvv > 0) std::memset(p1_vv, 0, static_cast<std::size_t>(3 * nvv) * sizeof(double));
    if (gam1 && nbuf > 0) std::memset(gam1, 0, static_cast<std::size_t>(3 * nbuf) * sizeof(double));
  }
  if (m_v_lo && nn > 0) std::memset(m_v_lo, 0, static_cast<std::size_t>(nn) * sizeof(double));
  if (m_v_hi && nn > 0) std::memset(m_v_hi, 0, static_cast<std::size_t>(nn) * sizeof(double));
  if (out_e) {
    out_e[0] = 0.0;
    out_e[1] = 0.0;
    out_e[2] = 0.0;
    out_e[3] = 0.0;
  }

  if (noc <= 0 || nv <= 0 || naux <= 0) return;

  const bool do_dyson = opts.include_dyson && (nomega > 0) && (opts.omega_lo > 0.0);
  const bool do_mros_ring_diff =
      opts.include_mros && (nomega > 0) && (opts.mr_mode == kMrRingDiff) && (opts.omega_hi > opts.omega_lo);
  const bool do_mros_laplace =
      !do_mros_ring_diff && opts.include_mros && (opts.omega_hi > opts.omega_lo) && (opts.sigma2 > 0.0);
  const bool do_mros_ring =
      !do_mros_ring_diff && opts.include_mros && (nomega > 0) && (opts.omega_hi > opts.omega_lo) && (opts.sigma2 < 0.0);
  if (!do_dyson && !do_mros_laplace && !do_mros_ring && !do_mros_ring_diff) return;

  if (opts.need_mag) {
    LDFT_REQUIRE(b1_ia != nullptr && f1_oo_act != nullptr && f1_vv != nullptr,
                 "gto_v7_nmr: b1_ia, f1_oo_act, and f1_vv are required when need_mag is true");
  }
  if (do_dyson && opts.fxc_mode != kDysonDrpa) {
    LDFT_REQUIRE(co_full != nullptr && points != nullptr && npoints > 0,
                 "gto_v7_nmr: co_full and Becke grid points are required for Dyson F_xc");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

  // Upload orbitals if needed (for Dyson F_xc or building B0 on device)
  const bool need_co_full = (do_dyson && opts.fxc_mode != kDysonDrpa) || (b0_ia == nullptr);
  double* d_co_full = need_co_full ? ar.alloc<double>(static_cast<i64>(nao) * nocc_full) : nullptr;
  if (d_co_full) {
    LDFT_REQUIRE(co_full != nullptr, "gto_v7_nmr: co_full cannot be null");
    dev.upload(d_co_full, co_full, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  }

  double* d_eo = ar.alloc<double>(noc);
  double* d_ev = ar.alloc<double>(nv);
  dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc) * sizeof(double));
  dev.upload(d_ev, ev, static_cast<std::size_t>(nv) * sizeof(double));

  // Upload or build B0 in PIA layout (naux, noc, nv) C-order
  double* d_b0 = ar.alloc<double>(nbuf);
  if (b0_ia != nullptr) {
    dev.upload(d_b0, b0_ia, static_cast<std::size_t>(nbuf) * sizeof(double));
  } else {
    LDFT_REQUIRE(cv != nullptr, "gto_v7_nmr: cv cannot be null when b0_ia is null");
    ArenaScope sc_b0(ar);
    double* d_cv = ar.alloc<double>(static_cast<i64>(nao) * nv);
    double* d_b_oc = ar.alloc<double>(nbuf);
    dev.upload(d_cv, cv, static_cast<std::size_t>(nao) * nv * sizeof(double));
    const double* d_co_act = d_co_full + static_cast<i64>(ncore) * nao;
    df_j.mo_ov_tensor(d_co_act, noc, d_cv, nv, d_b_oc);
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 r = idx / nv64;
      const i64 i = r % noc64;
      const i64 p = r / noc64;
      d_b0[idx] = d_b_oc[p + naux64 * (a + nv64 * i)];
    });
  }

  // Upload magnetic inputs (if need_mag)
  double* d_b1 = opts.need_mag ? ar.alloc<double>(3 * nbuf) : nullptr;
  double* d_f1_oo_row = opts.need_mag ? ar.alloc<double>(3 * noo) : nullptr;
  double* d_f1_vv_row = opts.need_mag ? ar.alloc<double>(3 * nvv) : nullptr;
  double* d_f1_oo_cm = (opts.need_mag && do_mros_laplace) ? ar.alloc<double>(3 * noo) : nullptr;
  double* d_f1_vv_cm = (opts.need_mag && do_mros_laplace) ? ar.alloc<double>(3 * nvv) : nullptr;
  if (opts.need_mag) {
    dev.upload(d_b1, b1_ia, static_cast<std::size_t>(3 * nbuf) * sizeof(double));
    dev.upload(d_f1_oo_row, f1_oo_act, static_cast<std::size_t>(3 * noo) * sizeof(double));
    dev.upload(d_f1_vv_row, f1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
    if (do_mros_laplace) {
      parallel_for(dev, 3 * noo, [=] __device__(i64 idx) {
        const i64 x = idx / noo;
        const i64 j = idx % noo;
        const i64 r = j % noc64;
        const i64 c = j / noc64;
        d_f1_oo_cm[idx] = d_f1_oo_row[x * noo + r * noc64 + c];
      });
      parallel_for(dev, 3 * nvv, [=] __device__(i64 idx) {
        const i64 x = idx / nvv;
        const i64 j = idx % nvv;
        const i64 r = j % nv64;
        const i64 c = j / nv64;
        d_f1_vv_cm[idx] = d_f1_vv_row[x * nvv + r * nv64 + c];
      });
    }
  }

  // Exact analytical 2-center auxiliary Coulomb matrices V_lo and V_hi in J-metric (zero fit_lo / fit_hi!)
  double* d_v_lo = ar.alloc<double>(nn);
  build_v7_v_aux(dev, df_j, opts.omega_lo, d_v_lo);
  double* d_v_hi = nullptr;
  if (do_mros_laplace || do_mros_ring || do_mros_ring_diff) {
    d_v_hi = ar.alloc<double>(nn);
    build_v7_v_aux(dev, df_j, opts.omega_hi, d_v_hi);
  }

  // Device output accumulators
  double* d_p0_oo = ar.alloc_zero<double>(noo);
  double* d_p0_vv = ar.alloc_zero<double>(nvv);
  double* d_gam0 = ar.alloc_zero<double>(nbuf);
  double* d_p1_oo = opts.need_mag ? ar.alloc_zero<double>(3 * noo) : nullptr;
  double* d_p1_vv = opts.need_mag ? ar.alloc_zero<double>(3 * nvv) : nullptr;
  double* d_gam1 = opts.need_mag ? ar.alloc_zero<double>(3 * nbuf) : nullptr;
  double* d_m_v_lo = m_v_lo ? ar.alloc_zero<double>(nn) : nullptr;
  double* d_m_v_hi = m_v_hi ? ar.alloc_zero<double>(nn) : nullptr;

  double ec_dyson = 0.0, ec_os_hi = 0.0, ec_os_lo = 0.0, ec_mr_ring_tot = 0.0, ec_mr_ring_ss = 0.0;

  if (do_dyson || do_mros_ring || do_mros_ring_diff) {
    v7_nmr_detail::run_part_a_dyson(dev, df_j, d_co_full, nocc_full, points, npoints, naux, noc, nv, d_eo, d_ev, d_b0,
                                    d_b1, d_f1_oo_row, d_f1_vv_row, omegas, weights, nomega, opts, do_dyson,
                                    do_mros_ring, do_mros_ring_diff, d_v_lo, d_v_hi, d_p0_oo, d_p0_vv, d_gam0, d_p1_oo,
                                    d_p1_vv, d_gam1, d_m_v_lo, d_m_v_hi, ec_dyson, ec_mr_ring_tot, ec_mr_ring_ss);
  }

  if (do_mros_laplace) {
    v7_nmr_detail::run_part_b_mros(dev, naux, noc, nv, eo_act, ev, d_b0, d_b1, d_f1_oo_cm, d_f1_vv_cm, d_v_lo, d_v_hi,
                                   opts, d_p0_oo, d_p0_vv, d_gam0, d_p1_oo, d_p1_vv, d_gam1, d_m_v_lo, d_m_v_hi,
                                   ec_os_hi, ec_os_lo);
  }

  // Symmetrize optional m_v_lo / m_v_hi (symmetric C-order == symmetric col-major)
  if (d_m_v_lo) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_v_lo);
  if (d_m_v_hi) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_v_hi);

  // Download requested outputs
  if (p0_oo) dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
  if (p0_vv) dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
  if (gam0) dev.download(gam0, d_gam0, static_cast<std::size_t>(nbuf) * sizeof(double));
  if (opts.need_mag) {
    if (p1_oo) dev.download(p1_oo, d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
    if (p1_vv) dev.download(p1_vv, d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
    if (gam1) dev.download(gam1, d_gam1, static_cast<std::size_t>(3 * nbuf) * sizeof(double));
  }
  if (m_v_lo) dev.download(m_v_lo, d_m_v_lo, static_cast<std::size_t>(nn) * sizeof(double));
  if (m_v_hi) dev.download(m_v_hi, d_m_v_hi, static_cast<std::size_t>(nn) * sizeof(double));
  if (out_e) {
    out_e[0] = ec_dyson;
    if (do_mros_ring || do_mros_ring_diff) {
      out_e[1] = ec_mr_ring_tot - ec_mr_ring_ss;
      out_e[2] = ec_mr_ring_tot;
      out_e[3] = ec_mr_ring_ss;
    } else {
      out_e[1] = ec_os_hi - ec_os_lo;
      out_e[2] = ec_os_hi;
      out_e[3] = ec_os_lo;
    }
  }
}

}  // namespace ldft::gto
