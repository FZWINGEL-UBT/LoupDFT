// Layer 3 (operators): GPU analytic correlated GIAO-TenXC NMR response kernels (gto_rpa_nmr.hpp).
//
// Implements:
// 1. Exact Casida/ACFD & legacy Hermitized RI-dRPA NMR response (RKS & UKS) with ib-tiling and multi-GPU
//    frequency-node sharding (RpaDistribution).
// 2. Exact GPU LR-AC-SOSEX and LR-AXK GIAO NMR response (RKS & UKS) using M = 1/2 I - Delta M low-rank
//    spectral projection and exact 1st/2nd Daleckii-Krein implicit response adjoints.
// 3. Unified 1-pass arbitrary-regularizer GPU SCS-RI-MP2 & UKS OS-AB MP2 response (unregularized, kappa,
//    sigma^2 p=1, sigma^2 p=2) via the exact universal orbital-rotation Ward identity + sparse intra-cluster
//    Daleckii-Krein divided differences + 2D cluster-aligned occupied tiling + direction streaming.
//
// References:
// - J. Gauss, J. Chem. Phys. 99, 3629 (1993).
// - S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012).
// - A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014).
// - G. Jansen, R.-F. Liu & J. G. Angyan, J. Chem. Phys. 133, 174106 (2010).
// - J. E. Bates & F. Furche, J. Chem. Phys. 139, 171103 (2013).
// - G. L. Stoychev, A. A. Auer & F. Neese, J. Chem. Theory Comput. 14, 4756 (2018).
// - J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018).
// - J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021).
// - K. Ozaki, T. Ogita, S. Oishi & S. M. Rump, Numer. Algorithms 59, 95 (2012) (INT8 Ozaki-I FP64 GEMM).
#include "operators/gto_rpa_nmr.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "core/arena.hpp"
#include "core/comm.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/ozaki.hpp"

namespace ldft::gto {
namespace nmr_detail {

constexpr double kTwoPi = 6.283185307179586476925;
constexpr double kTauF = 1.0e-3;  // Degeneracy cluster split threshold (Ha)

inline double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Snake-balanced tile ownership across multi-GPU ranks (same pattern as gto_rpa.cu).
inline bool rank_owns_tile(int t, int rank, int nrank) {
  const int blk = t / nrank;
  const int pos = t % nrank;
  const int owner = (blk & 1) ? (nrank - 1 - pos) : pos;
  return owner == rank;
}

inline void propagate_precision_nmr(const Device& root, Device& worker) {
  const int mode = root.gemm_emulation_mode();
  const int bits = root.gemm_emulation_bits();
  if (mode != 0 || bits != 0) {
    worker.set_gemm_emulation(mode, bits);
    worker.set_gemm_emulation_work(root.gemm_emulation_work());
  }
}

// ---------------------------------------------------------------------------
// Exact LDFT_HD Taylor-jet divided differences for MP2 regularizers & xring
// ---------------------------------------------------------------------------

LDFT_HD inline void jet_exp7(const double a[7], double e[7]) {
  e[0] = exp(a[0]);
  for (int k = 1; k < 7; ++k) {
    double s = 0.0;
    for (int j = 1; j <= k; ++j) s += static_cast<double>(j) * a[j] * e[k - j];
    e[k] = s / static_cast<double>(k);
  }
}

LDFT_HD inline void jet_mul7(const double a[7], const double b[7], double c[7]) {
  for (int k = 0; k < 7; ++k) {
    double s = 0.0;
    for (int j = 0; j <= k; ++j) s += a[j] * b[k - j];
    c[k] = s;
  }
}

// Compute Taylor jet c[k] = w^(k)(x) / k! (k = 0..6) for regularizer w(D):
//   reg_mode 0: 1/D;  1: (1 - exp(-kappa*D))^2 / D;  2: (1 - exp(-sigma*D^2)) / D;  3: (1 - exp(-sigma*D^2))^2 / D.
LDFT_HD inline void reg_w_jet(int reg_mode, double reg_param, double x, double c[7]) {
  double invx[7];
  const double ix = 1.0 / x;
  double p = ix;
  for (int k = 0; k < 7; ++k) {
    invx[k] = (k & 1) ? -p : p;
    p *= ix;
  }
  if (reg_mode == kNmrMp2RegNone || reg_param <= 0.0) {
    for (int k = 0; k < 7; ++k) c[k] = invx[k];
    return;
  }
  double a[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (reg_mode == kNmrMp2RegKappa) {
    a[0] = -reg_param * x;
    a[1] = -reg_param;
  } else {
    a[0] = -reg_param * x * x;
    a[1] = -2.0 * reg_param * x;
    a[2] = -reg_param;
  }
  double e[7], f[7];
  jet_exp7(a, e);
  f[0] = -expm1(a[0]);
  for (int k = 1; k < 7; ++k) f[k] = -e[k];
  if (reg_mode == kNmrMp2RegSigma2P1) {
    jet_mul7(f, invx, c);
  } else {
    double f2[7];
    jet_mul7(f, f, f2);
    jet_mul7(f2, invx, c);
  }
}

LDFT_HD inline double reg_w0(int reg_mode, double reg_param, double x) {
  if (reg_mode == kNmrMp2RegNone || reg_param <= 0.0) return 1.0 / x;
  if (reg_mode == kNmrMp2RegKappa) {
    const double f = -expm1(-reg_param * x);
    return (f * f) / x;
  }
  const double f = -expm1(-reg_param * x * x);
  if (reg_mode == kNmrMp2RegSigma2P1) return f / x;
  return (f * f) / x;
}

LDFT_HD inline double reg_w1(int reg_mode, double reg_param, double x, double y) {
  if (reg_mode == kNmrMp2RegNone || reg_param <= 0.0) return -1.0 / (x * y);
  const double m = (x < y) ? x : y;
  const double thr = 1.0e-2 * (m < 1.0 ? m : 1.0);
  if (fabs(x - y) > thr) return (reg_w0(reg_mode, reg_param, x) - reg_w0(reg_mode, reg_param, y)) / (x - y);
  const double x0 = 0.5 * (x + y);
  const double h = 0.5 * (x - y);
  const double h2 = h * h;
  double c[7];
  reg_w_jet(reg_mode, reg_param, x0, c);
  return c[1] + h2 * (c[3] + h2 * c[5]);
}

LDFT_HD inline double reg_w2(int reg_mode, double reg_param, double x, double y, double z) {
  if (reg_mode == kNmrMp2RegNone || reg_param <= 0.0) return 1.0 / (x * y * z);
  double u = x, v = y, w = z;
  if (u > v) {
    double t = u;
    u = v;
    v = t;
  }
  if (v > w) {
    double t = v;
    v = w;
    w = t;
  }
  if (u > v) {
    double t = u;
    u = v;
    v = t;
  }
  const double thr = 2.0e-2 * (u < 1.0 ? u : 1.0);
  if (w - u <= thr) {
    const double x0 = (u + v + w) / 3.0;
    const double al = u - x0, be = v - x0, ga = w - x0;
    const double e2 = al * be + al * ga + be * ga;
    const double e3 = al * be * ga;
    double c[7];
    reg_w_jet(reg_mode, reg_param, x0, c);
    return c[2] - c[4] * e2 + c[5] * e3 + c[6] * (e2 * e2);
  }
  return (reg_w1(reg_mode, reg_param, v, w) - reg_w1(reg_mode, reg_param, u, v)) / (w - u);
}

// Taylor jet c[k] = dm^(k)(x) / k! (k = 0..6) for exchange-ring screening residual:
//   xring_kind == 1 (AC-SOSEX): dm(q) = 1/2 - (q - ln(1+q)) / q^2  >= 0
//   xring_kind == 2 (AXK):      dm(q) = 1/2 - (ln(1+q) - q/(1+q)) / q^2 >= 0
LDFT_HD inline void dm_jet(int xring_kind, double x, double c[7]) {
  if (x < 1.0e-2) {
    for (int k = 0; k < 7; ++k) {
      double s = 0.0;
      const int n0 = (k > 1) ? k : 1;
      for (int n = n0; n < 30; ++n) {
        double coef = (xring_kind == 1 ? 1.0 : static_cast<double>(n + 1)) / static_cast<double>(n + 2);
        if ((n - 1) & 1) coef = -coef;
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
  double invx2[7];
  const double ix = 1.0 / x;
  double px = ix * ix;
  for (int k = 0; k < 7; ++k) {
    invx2[k] = ((k & 1) ? -1.0 : 1.0) * static_cast<double>(k + 1) * px;
    px *= ix;
  }
  double num[7];
  if (xring_kind == 1) {
    for (int k = 0; k < 7; ++k) num[k] = -L[k];
    num[0] += x;
    num[1] += 1.0;
  } else {
    double iu[7];
    double p2 = inv_u;
    for (int k = 0; k < 7; ++k) {
      iu[k] = (k & 1) ? -p2 : p2;
      p2 *= inv_u;
    }
    for (int k = 0; k < 7; ++k) num[k] = L[k] + iu[k];
    num[0] -= 1.0;
  }
  double m[7];
  jet_mul7(num, invx2, m);
  for (int k = 0; k < 7; ++k) c[k] = -m[k];
  c[0] += 0.5;
}

LDFT_HD inline double dm_val(int xring_kind, double x) {
  if (x <= 0.0) return 0.0;
  if (x < 1.0e-2) {
    double c[7];
    dm_jet(xring_kind, x, c);
    return c[0];
  }
  if (xring_kind == 1) return 0.5 - (x - log1p(x)) / (x * x);
  return 0.5 - (log1p(x) - x / (1.0 + x)) / (x * x);
}

LDFT_HD inline double dm_dd1(int xring_kind, double a, double b) {
  const double m = (a < b) ? a : b;
  const double thr = 1.0e-2 * (m > 1.0 ? m : 1.0);
  if (fabs(a - b) > thr) return (dm_val(xring_kind, a) - dm_val(xring_kind, b)) / (a - b);
  const double x0 = 0.5 * (a + b);
  const double h = 0.5 * (a - b);
  const double h2 = h * h;
  double c[7];
  dm_jet(xring_kind, x0, c);
  return c[1] + h2 * (c[3] + h2 * c[5]);
}

LDFT_HD inline double dm_dd2(int xring_kind, double a, double b, double c_val) {
  double u = a, v = b, w = c_val;
  if (u > v) {
    double t = u;
    u = v;
    v = t;
  }
  if (v > w) {
    double t = v;
    v = w;
    w = t;
  }
  if (u > v) {
    double t = u;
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
    dm_jet(xring_kind, x0, c);
    return c[2] - c[4] * e2 + c[5] * e3 + c[6] * (e2 * e2);
  }
  return (dm_dd1(xring_kind, v, w) - dm_dd1(xring_kind, u, v)) / (w - u);
}

// ---------------------------------------------------------------------------
// GEMM dispatch (custom 9-slice INT8 Ozaki-I on consumer GPUs) and buffer utilities
// ---------------------------------------------------------------------------
// Reference: K. Ozaki, T. Ogita, S. Oishi & S. M. Rump, Numer. Algorithms 59, 95 (2012).
// Routing large batch==1 FP64 GEMMs directly through custom 9-slice Ozaki-I (63-bit mantissa,
// IEEE-equivalent accuracy on 300+ ppm GIAO NMR tensors) avoids cuBLAS ScopedFp64Emu's ~5 ms
// fixed launch overhead while delivering 5-8x speedup on consumer GPUs (Ada/A4000).

inline int nmr_ozaki_slices() {
  const char* env = std::getenv("LOUPDFT_OZAKI_SLICES");
  if (env && *env) {
    const int v = std::atoi(env);
    return std::max(2, std::min(9, v));
  }
  return 9;
}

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
      gemm_batched(dev, op_a, op_b, m, n, k - l0, alpha, al, lda, 0, bl, ldb, 0, 1.0, c, ldc, 0, 1);
      return true;
    }
  }
  return true;
}

inline void nmr_gemm(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                     const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) >= 16777216.0) {
    const int slices = nmr_ozaki_slices();
    const int kp = std::min(k, 12288);
    const int kp16 = ((kp + 15) / 16) * 16;
    const int n_max = std::max(256, static_cast<int>((96ULL << 20) / (static_cast<std::size_t>(slices) * kp16)));
    if (n <= n_max) {
      if (dgemm_ozaki_kchunk(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, slices)) return;
    } else {
      for (int j0 = 0; j0 < n; j0 += n_max) {
        const int nj = std::min(n_max, n - j0);
        const double* bj = b + (op_b == 'N' ? static_cast<i64>(j0) * ldb : static_cast<i64>(j0));
        double* cj = c + static_cast<i64>(j0) * ldc;
        const bool try_sl =
            (nj >= 16) && (static_cast<double>(m) * static_cast<double>(nj) * static_cast<double>(k) >= 16777216.0);
        if (!try_sl || !dgemm_ozaki_kchunk(dev, op_a, op_b, m, nj, k, alpha, a, lda, bj, ldb, beta, cj, ldc, slices)) {
          gemm_batched(dev, op_a, op_b, m, nj, k, alpha, a, lda, 0, bj, ldb, 0, beta, cj, ldc, 0, 1);
        }
      }
      return;
    }
  }
  gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

inline void zero_outputs(int naux, int noc, int nv, bool need_mag, double* p0_oo, double* p0_vv, double* gam0,
                         double* p1_oo, double* p1_vv, double* gam1) {
  const std::size_t soo = static_cast<std::size_t>(noc) * noc * sizeof(double);
  const std::size_t svv = static_cast<std::size_t>(nv) * nv * sizeof(double);
  const std::size_t sgam = static_cast<std::size_t>(naux) * noc * nv * sizeof(double);
  if (p0_oo && soo) std::memset(p0_oo, 0, soo);
  if (p0_vv && svv) std::memset(p0_vv, 0, svv);
  if (gam0 && sgam) std::memset(gam0, 0, sgam);
  if (need_mag) {
    if (p1_oo && soo) std::memset(p1_oo, 0, 3 * soo);
    if (p1_vv && svv) std::memset(p1_vv, 0, 3 * svv);
    if (gam1 && sgam) std::memset(gam1, 0, 3 * sgam);
  }
}

inline void invert_spd_and_wc0(Device& dev, int naux, const double* d_pi0, double* d_work, double* d_m0,
                               double* d_wc0) {
  const i64 n = naux;
  const i64 nn = n * n;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n;
    const i64 q = idx / n;
    const double sym = 0.5 * (d_pi0[p + q * n] + d_pi0[q + p * n]);
    d_work[idx] = sym + (p == q ? 1.0 : 0.0);
  });
  const int info = dense_solver::cholesky_upper_inv_real(dev, d_work, naux);
  if (info == 0) {
    nmr_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_work, naux, d_work, naux, 0.0, d_m0, naux);
  } else {
    ArenaScope sc(dev.arena());
    double* d_eig = dev.arena().alloc<double>(naux);
    double* d_tmp = dev.arena().alloc<double>(nn);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n;
      const i64 q = idx / n;
      const double sym = 0.5 * (d_pi0[p + q * n] + d_pi0[q + p * n]);
      d_work[idx] = sym + (p == q ? 1.0 : 0.0);
    });
    dense_solver::syevd_real(dev, d_work, naux, d_eig);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 q = idx / n;
      d_tmp[idx] = d_work[idx] / d_eig[q];
    });
    nmr_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_work, naux, 0.0, d_m0, naux);
  }
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n;
    const i64 q = idx / n;
    const double sym = 0.5 * (d_m0[p + q * n] + d_m0[q + p * n]);
    d_m0[idx] = sym;
    d_wc0[idx] = sym - (p == q ? 1.0 : 0.0);
  });
}

inline void transpose_pair_pia_to_ipa(Device& dev, int naux, int noc, int nv, const double* src0, const double* src1,
                                      double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  const i64 two_npv = 2 * npv;
  const i64 tot = npv * noc64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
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

inline void add_pair_ipa_to_pia(Device& dev, int naux, int noc, int nv, const double* src_ipa, double* dst0,
                                double* dst1) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  const i64 two_npv = 2 * npv;
  const i64 tot = npv * noc64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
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

inline void transpose_pia_to_oc(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 tot = naux64 * noc64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    dst[p + naux64 * (a + nv64 * i)] = src[idx];
  });
}

inline void transpose_oc_to_pia(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 tot = naux64 * noc64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 p = idx % naux64;
    const i64 r = idx / naux64;
    const i64 a = r % nv64;
    const i64 i = r / nv64;
    dst[a + nv64 * (i + noc64 * p)] = src[idx];
  });
}

// ---------------------------------------------------------------------------
// Orbital clustering, F1 = F1_sep + F1_deg splitting, and sorting utilities
// ---------------------------------------------------------------------------

struct OrbitalClusters {
  std::vector<int> c_beg;   // Cluster start indices (contiguous in sorted energy order)
  std::vector<int> c_end;   // Cluster end indices
  std::vector<int> cid;     // Orbital -> cluster id
  int max_csize = 1;
  // Symmetric intra-cluster pairs (p <= q with |e[p] - e[q]| <= tau_f) for P0
  std::vector<int> sym_p, sym_q;
  // Strictly upper intra-cluster pairs (p < q with |e[p] - e[q]| <= tau_f) for P1
  std::vector<int> anti_p, anti_q;
};

// Partition sorted orbital energies e[0..n-1] into contiguous indivisible clusters so that any
// pair (p, q) with |e[p] - e[q]| <= tau_f ALWAYS resides inside the same cluster.
inline OrbitalClusters build_clusters(const double* e, int n, double tau_f = kTauF) {
  OrbitalClusters cl;
  cl.cid.assign(n, 0);
  if (n <= 0) return cl;
  int s = 0;
  while (s < n) {
    int t = s + 1;
    while (t < n && std::fabs(e[t] - e[t - 1]) <= tau_f) ++t;
    const int id = static_cast<int>(cl.c_beg.size());
    cl.c_beg.push_back(s);
    cl.c_end.push_back(t);
    cl.max_csize = std::max(cl.max_csize, t - s);
    for (int k = s; k < t; ++k) cl.cid[k] = id;
    s = t;
  }
  for (int p = 0; p < n; ++p) {
    for (int q = p; q < n; ++q) {
      if (cl.cid[p] == cl.cid[q]) {
        cl.sym_p.push_back(p);
        cl.sym_q.push_back(q);
        if (p < q) {
          cl.anti_p.push_back(p);
          cl.anti_q.push_back(q);
        }
      }
    }
  }
  return cl;
}

// Partition clusters into tile ranges [t_beg[t], t_end[t]) of width <= max_width (never splitting a cluster!).
inline std::vector<std::pair<int, int>> build_cluster_tiles(const OrbitalClusters& cl, int max_width) {
  std::vector<std::pair<int, int>> tiles;
  const int nc = static_cast<int>(cl.c_beg.size());
  int c = 0;
  while (c < nc) {
    const int b = cl.c_beg[c];
    int e = cl.c_end[c];
    ++c;
    while (c < nc && (cl.c_end[c] - b) <= max_width) {
      e = cl.c_end[c];
      ++c;
    }
    tiles.emplace_back(b, e);
  }
  return tiles;
}

// Sparse CSR representation of intra-cluster F1_deg (for one Cartesian axis x).
// Stores entries (row r, col c) where |e[r] - e[c]| <= tau_f (same cluster) and |F1_deg[r, c]| > 0.
struct DegCsrHost {
  std::vector<int> off;
  std::vector<int> idx;
  std::vector<double> val;
};

// Split antisymmetric F1[3, n, n] (C-order row-major) into:
//   fhat[3, n, n] (C-order, symmetric): fhat[x, p, q] = -F1[x, p, q] / (e[p] - e[q]) when cid[p] != cid[q], else 0
//   fdeg[3, n, n] (C-order, antisymmetric): F1[x, p, q] when cid[p] == cid[q], else 0
//   csr_col[x]: for each column a, nonzero rows c with fdeg[x, c, a] != 0  (for virtual leg: sum_c fdeg_vv[c, a] * g_cb)
//   csr_row[x]: for each row i, nonzero cols k with -fdeg[x, i, k] != 0    (for occupied leg: sum_k (-fdeg_oo[i, k]) * g_kj)
inline void split_f1_by_clusters(const double* e, int n, const OrbitalClusters& cl, const double* f1,
                                 std::vector<double>& fhat, std::vector<double>& fdeg, DegCsrHost csr_col[3],
                                 DegCsrHost csr_row[3]) {
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  fhat.assign(3 * nn, 0.0);
  fdeg.assign(3 * nn, 0.0);
  for (int x = 0; x < 3; ++x) {
    const double* fx = f1 + static_cast<std::size_t>(x) * nn;
    double* fh = fhat.data() + static_cast<std::size_t>(x) * nn;
    double* fd = fdeg.data() + static_cast<std::size_t>(x) * nn;
    for (int p = 0; p < n; ++p) {
      for (int q = 0; q < n; ++q) {
        // Antisymmetrize defensively in case of 1e-16 numerical asymmetry
        const double v = 0.5 * (fx[p * n + q] - fx[q * n + p]);
        if (cl.cid[p] != cl.cid[q]) {
          fh[p * n + q] = -v / (e[p] - e[q]);
        } else {
          fd[p * n + q] = v;
        }
      }
    }
    csr_col[x].off.assign(n + 1, 0);
    csr_col[x].idx.clear();
    csr_col[x].val.clear();
    for (int a = 0; a < n; ++a) {
      csr_col[x].off[a] = static_cast<int>(csr_col[x].idx.size());
      for (int c = cl.c_beg[cl.cid[a]]; c < cl.c_end[cl.cid[a]]; ++c) {
        const double v = fd[c * n + a];
        if (v != 0.0) {
          csr_col[x].idx.push_back(c);
          csr_col[x].val.push_back(v);
        }
      }
    }
    csr_col[x].off[n] = static_cast<int>(csr_col[x].idx.size());

    csr_row[x].off.assign(n + 1, 0);
    csr_row[x].idx.clear();
    csr_row[x].val.clear();
    for (int i = 0; i < n; ++i) {
      csr_row[x].off[i] = static_cast<int>(csr_row[x].idx.size());
      for (int k = cl.c_beg[cl.cid[i]]; k < cl.c_end[cl.cid[i]]; ++k) {
        const double v = -fd[i * n + k];  // H1_{(ijab),(kjab)} = -fdeg_oo[i, k]
        if (v != 0.0) {
          csr_row[x].idx.push_back(k);
          csr_row[x].val.push_back(v);
        }
      }
    }
    csr_row[x].off[n] = static_cast<int>(csr_row[x].idx.size());
  }
}

struct DevCsr {
  int* off = nullptr;
  int* idx = nullptr;
  double* val = nullptr;
};

inline DevCsr upload_csr(Device& dev, const DegCsrHost& h) {
  DevCsr d;
  auto& ar = dev.arena();
  d.off = ar.alloc<int>(h.off.size());
  dev.upload(d.off, h.off.data(), h.off.size() * sizeof(int));
  if (!h.idx.empty()) {
    d.idx = ar.alloc<int>(h.idx.size());
    d.val = ar.alloc<double>(h.val.size());
    dev.upload(d.idx, h.idx.data(), h.idx.size() * sizeof(int));
    dev.upload(d.val, h.val.data(), h.val.size() * sizeof(double));
  }
  return d;
}

inline bool is_sorted_asc(const double* e, int n) {
  for (int i = 1; i < n; ++i)
    if (e[i] < e[i - 1]) return false;
  return true;
}

inline std::vector<int> argsort_asc(const double* e, int n) {
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) { return e[a] < e[b]; });
  return perm;
}

inline void permute_mat_2d(const double* src, double* dst, int n, const std::vector<int>& perm, bool invert) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (!invert) dst[static_cast<std::size_t>(i) * n + j] = src[static_cast<std::size_t>(perm[i]) * n + perm[j]];
      else dst[static_cast<std::size_t>(perm[i]) * n + perm[j]] = src[static_cast<std::size_t>(i) * n + j];
    }
  }
}

inline void permute_b_pia(const double* src, double* dst, int naux, int noc, int nv, const std::vector<int>& po,
                          const std::vector<int>& pv, bool invert) {
  const std::size_t nov = static_cast<std::size_t>(noc) * nv;
  for (int p = 0; p < naux; ++p) {
    const double* sp = src + static_cast<std::size_t>(p) * nov;
    double* dp = dst + static_cast<std::size_t>(p) * nov;
    for (int i = 0; i < noc; ++i) {
      for (int a = 0; a < nv; ++a) {
        if (!invert) dp[static_cast<std::size_t>(i) * nv + a] = sp[static_cast<std::size_t>(po[i]) * nv + pv[a]];
        else dp[static_cast<std::size_t>(po[i]) * nv + pv[a]] = sp[static_cast<std::size_t>(i) * nv + a];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Universal Ward Identity & fhat transform helpers (on GPU, OC layout)
// ---------------------------------------------------------------------------

// Transform B1_oc -> B1_breve_oc = B1_oc + B0_oc @ Fhat_vv - Fhat_oo @ B0_oc (all symmetric fhat).
// Layout of B_oc: col-major (naux, nv, noc), index p + naux*(a + nv*i).
// Layout of fhat_vv (nv x nv symmetric), fhat_oo (noc x noc symmetric).
inline void build_b1_breve_oc(Device& dev, int naux, int noc, int nv, const double* d_b0_oc, const double* d_b1_oc,
                              const double* d_fhat_oo, const double* d_fhat_vv, double* d_bb1_oc) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nbuf = naux64 * noc64 * nv64;
  dev.copy(d_bb1_oc, d_b1_oc, static_cast<std::size_t>(nbuf) * sizeof(double));
  // + B0_oc @ Fhat_vv: for each i in [0, noc), B0_i (naux x nv) @ Fhat_vv (nv x nv)
  if (nv > 1) {
    gemm_batched(dev, 'N', 'N', naux, nv, nv, +1.0, d_b0_oc, naux, naux64 * nv64, d_fhat_vv, nv, 0, 1.0, d_bb1_oc,
                 naux, naux64 * nv64, noc);
  }
  // - Fhat_oo @ B0_oc: view B0_oc as (naux*nv x noc) col-major -> B0_oc @ (-Fhat_oo^T) = B0_oc @ (-Fhat_oo)
  if (noc > 1) {
    nmr_gemm(dev, 'N', 'N', static_cast<int>(naux64 * nv64), noc, noc, -1.0, d_b0_oc, static_cast<int>(naux64 * nv64),
             d_fhat_oo, noc, 1.0, d_bb1_oc, static_cast<int>(naux64 * nv64));
  }
}

// Rotate Gamma1, P1_oo, P1_vv back from transformed basis to original basis (one Cartesian axis x):
//   Gamma1_oc = Gamma1_breve_oc + Fhat_oo @ Gamma0_oc - Gamma0_oc @ Fhat_vv
//   P1_vv     = P1_breve_vv + [Fhat_vv, P0_vv]   (stored C-order = col-major transpose!)
//   P1_oo     = P1_breve_oo + [Fhat_oo, P0_oo]
inline void rotate_back_from_fhat(Device& dev, int naux, int noc, int nv, const double* d_gam0_oc,
                                  const double* d_p0_oo, const double* d_p0_vv, const double* d_fhat_oo,
                                  const double* d_fhat_vv, double* d_gam1_oc, double* d_p1_oo, double* d_p1_vv) {
  const i64 naux64 = naux, nv64 = nv;
  if (noc > 1) {
    nmr_gemm(dev, 'N', 'N', static_cast<int>(naux64 * nv64), noc, noc, +1.0, d_gam0_oc, static_cast<int>(naux64 * nv64),
             d_fhat_oo, noc, 1.0, d_gam1_oc, static_cast<int>(naux64 * nv64));
  }
  if (nv > 1) {
    gemm_batched(dev, 'N', 'N', naux, nv, nv, -1.0, d_gam0_oc, naux, naux64 * nv64, d_fhat_vv, nv, 0, 1.0, d_gam1_oc,
                 naux, naux64 * nv64, noc);
  }
  // Commutator [Fhat, P0] in C-order:
  // Since Fhat and P0 are both symmetric, in col-major M_cm = P0 @ Fhat has M_cm[c, a] = (P0 @ Fhat)[c, a] = (Fhat @ P0)[a, c] (row-major [a, c]!).
  // So [Fhat, P0]_row[a, c] = M_cm[c, a] - M_cm[a, c]!
  auto add_comm = [&](int n, const double* d_fhat, const double* d_p0, double* d_p1) {
    if (n <= 1) return;
    ArenaScope sc(dev.arena());
    double* d_t = dev.arena().alloc<double>(static_cast<i64>(n) * n);
    nmr_gemm(dev, 'N', 'N', n, n, n, 1.0, d_p0, n, d_fhat, n, 0.0, d_t, n);
    const i64 n64 = n;
    parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
      const i64 c = idx % n64;
      const i64 a = idx / n64;
      d_p1[idx] += d_t[c + a * n64] - d_t[a + c * n64];
    });
  };
  add_comm(nv, d_fhat_vv, d_p0_vv, d_p1_vv);
  add_comm(noc, d_fhat_oo, d_p0_oo, d_p1_oo);
}

// Fill separated pairs (cid[p] != cid[q]) of P0_vv and P0_oo via exact Universal Ward Identity:
//   P0_vv[a, c] = sum_{P,i} (Gam0[P,i,a]*B0[P,i,c] - B0[P,i,a]*Gam0[P,i,c]) / (ev[a] - ev[c])
//   P0_oo[i, k] = sum_{P,a} (Gam0[P,i,a]*B0[P,k,a] - B0[P,i,a]*Gam0[P,k,a]) / (eo[i] - eo[k])
// B0_oc and Gam0_oc are in OC layout (naux, nv, noc) col-major. P0_vv/P0_oo are C-order (symmetric).
inline void apply_ward_p0_oc(Device& dev, int naux, int noc, int nv, const double* d_b0_oc, const double* d_gam0_oc,
                             const double* d_eo, const double* d_ev, const int* d_cid_o, const int* d_cid_v,
                             double* d_p0_oo, double* d_p0_vv) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  ArenaScope sc(dev.arena());
  if (nv > 1) {
    // M_vv_cm[a, c] = sum_{i, p} Gam0_i[p, a] * B0_i[p, c] = sum_i (Gam0_i^T @ B0_i)[a, c], chunked <= 64 MiB
    const int bi = std::max(1, std::min(noc, static_cast<int>((8ULL << 20) / std::max<i64>(1, nv64 * nv64))));
    double* d_part = dev.arena().alloc<double>(static_cast<i64>(bi) * nv64 * nv64);
    double* d_mvv = dev.arena().alloc_zero<double>(nv64 * nv64);
    for (int i0 = 0; i0 < noc; i0 += bi) {
      const int ni = std::min(bi, noc - i0);
      const i64 off = static_cast<i64>(i0) * naux64 * nv64;
      gemm_batched(dev, 'T', 'N', nv, nv, naux, 1.0, d_gam0_oc + off, naux, naux64 * nv64, d_b0_oc + off, naux,
                   naux64 * nv64, 0.0, d_part, nv, nv64 * nv64, ni);
      parallel_for(dev, nv64 * nv64, [=] __device__(i64 idx) {
        double s = 0.0;
        for (int k = 0; k < ni; ++k) s += d_part[idx + static_cast<i64>(k) * nv64 * nv64];
        d_mvv[idx] += s;
      });
    }
    // C-order P0_vv[a, c] = P0_vv[c + a * nv]; M_vv_cm[a + c * nv] = M_vv[a, c]
    parallel_for(dev, nv64 * nv64, [=] __device__(i64 idx) {
      const i64 c = idx % nv64;
      const i64 a = idx / nv64;
      if (d_cid_v[a] != d_cid_v[c]) {
        d_p0_vv[idx] = (d_mvv[a + c * nv64] - d_mvv[c + a * nv64]) / (d_ev[a] - d_ev[c]);
      }
    });
  }
  if (noc > 1) {
    // M_oo_cm[i, k] = sum_{p, a} Gam0_oc[p, a, i] * B0_oc[p, a, k] = (Gam0_oc^T @ B0_oc)[i, k]
    double* d_moo = dev.arena().alloc<double>(noc64 * noc64);
    nmr_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), 1.0, d_gam0_oc, static_cast<int>(naux64 * nv64),
             d_b0_oc, static_cast<int>(naux64 * nv64), 0.0, d_moo, noc);
    parallel_for(dev, noc64 * noc64, [=] __device__(i64 idx) {
      const i64 k = idx % noc64;
      const i64 i = idx / noc64;
      if (d_cid_o[i] != d_cid_o[k]) {
        d_p0_oo[idx] = (d_moo[i + k * noc64] - d_moo[k + i * noc64]) / (d_eo[i] - d_eo[k]);
      }
    });
  }
}

// Fill separated pairs (cid[p] != cid[q]) of P1_breve_vv and P1_breve_oo (one Cartesian direction x) via Ward Identity:
//   P1_vv[a, c] = ( [P0_vv, Fdeg_vv]_{ac} - (R_vv + R_vv^T)_{ac} ) / (ev[a] - ev[c]),
//     R_vv[a, c] = sum_{P,i} (B0[P,i,a]*Gam1_breve[P,i,c] - B1_breve[P,i,a]*Gam0[P,i,c])
//   P1_oo[i, k] = ( [P0_oo, Fdeg_oo]_{ik} + (R_oo + R_oo^T)_{ik} ) / (eo[i] - eo[k]),
//     R_oo[i, k] = sum_{P,a} (Gam1_breve[P,i,a]*B0[P,k,a] - Gam0[P,i,a]*B1_breve[P,k,a])
// Note: d_fdeg_vv / d_fdeg_oo are stored C-order (antisymmetric), so in col-major they equal Fdeg^T = -Fdeg!
inline void apply_ward_p1_oc(Device& dev, int naux, int noc, int nv, const double* d_b0_oc, const double* d_bb1_oc,
                             const double* d_gam0_oc, const double* d_bgam1_oc, const double* d_eo, const double* d_ev,
                             const int* d_cid_o, const int* d_cid_v, const double* d_p0_oo, const double* d_p0_vv,
                             const double* d_fdeg_oo, const double* d_fdeg_vv, double* d_p1_oo, double* d_p1_vv) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  ArenaScope sc(dev.arena());
  if (nv > 1) {
    const int bi = std::max(1, std::min(noc, static_cast<int>((8ULL << 20) / std::max<i64>(1, nv64 * nv64))));
    double* d_part = dev.arena().alloc<double>(static_cast<i64>(bi) * nv64 * nv64);
    double* d_rvv = dev.arena().alloc_zero<double>(nv64 * nv64);
    double* d_cvv = dev.arena().alloc<double>(nv64 * nv64);
    for (int i0 = 0; i0 < noc; i0 += bi) {
      const int ni = std::min(bi, noc - i0);
      const i64 off = static_cast<i64>(i0) * naux64 * nv64;
      gemm_batched(dev, 'T', 'N', nv, nv, naux, +1.0, d_b0_oc + off, naux, naux64 * nv64, d_bgam1_oc + off, naux,
                   naux64 * nv64, 0.0, d_part, nv, nv64 * nv64, ni);
      gemm_batched(dev, 'T', 'N', nv, nv, naux, -1.0, d_bb1_oc + off, naux, naux64 * nv64, d_gam0_oc + off, naux,
                   naux64 * nv64, 1.0, d_part, nv, nv64 * nv64, ni);
      parallel_for(dev, nv64 * nv64, [=] __device__(i64 idx) {
        double s = 0.0;
        for (int k = 0; k < ni; ++k) s += d_part[idx + static_cast<i64>(k) * nv64 * nv64];
        d_rvv[idx] += s;
      });
    }
    // C_vv[a, c] = (P0 @ Fdeg - Fdeg @ P0)[a, c]. Since P0 sym and Fdeg antisym: (P0 @ Fdeg)^T = -Fdeg @ P0,
    // so C_vv = P0 @ Fdeg + (P0 @ Fdeg)^T!
    // In col-major: d_fdeg_vv holds Fdeg^T, d_p0_vv holds P0; T_cm = d_p0_vv @ d_fdeg_vv^T = P0 @ Fdeg!
    nmr_gemm(dev, 'N', 'T', nv, nv, nv, 1.0, d_p0_vv, nv, d_fdeg_vv, nv, 0.0, d_cvv, nv);
    parallel_for(dev, nv64 * nv64, [=] __device__(i64 idx) {
      const i64 c = idx % nv64;
      const i64 a = idx / nv64;
      if (d_cid_v[a] != d_cid_v[c]) {
        const double comm = d_cvv[a + c * nv64] + d_cvv[c + a * nv64];
        const double rsym = d_rvv[a + c * nv64] + d_rvv[c + a * nv64];
        d_p1_vv[idx] = (comm - rsym) / (d_ev[a] - d_ev[c]);
      }
    });
  }
  if (noc > 1) {
    double* d_roo = dev.arena().alloc<double>(noc64 * noc64);
    double* d_coo = dev.arena().alloc<double>(noc64 * noc64);
    nmr_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), +1.0, d_bgam1_oc,
             static_cast<int>(naux64 * nv64), d_b0_oc, static_cast<int>(naux64 * nv64), 0.0, d_roo, noc);
    nmr_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), -1.0, d_gam0_oc, static_cast<int>(naux64 * nv64),
             d_bb1_oc, static_cast<int>(naux64 * nv64), 1.0, d_roo, noc);
    nmr_gemm(dev, 'N', 'T', noc, noc, noc, 1.0, d_p0_oo, noc, d_fdeg_oo, noc, 0.0, d_coo, noc);
    parallel_for(dev, noc64 * noc64, [=] __device__(i64 idx) {
      const i64 k = idx % noc64;
      const i64 i = idx / noc64;
      if (d_cid_o[i] != d_cid_o[k]) {
        const double comm = d_coo[i + k * noc64] + d_coo[k + i * noc64];
        const double rsym = d_roo[i + k * noc64] + d_roo[k + i * noc64];
        d_p1_oo[idx] = (comm + rsym) / (d_eo[i] - d_eo[k]);
      }
    });
  }
}

// ---------------------------------------------------------------------------
// MP2 GPU kernels: Unified 1-pass arbitrary regularizer + intra-cluster reductions
// ---------------------------------------------------------------------------

// Compute tt0_tile[(b + nv*dj) + (nj*nv)*(a + nv*dk)] from g0_tile in identical layout:
//   t0[k, j, a, b] = -w(D[k, j, a, b]) * g0[k, j, a, b]
//   tt0 = alpha * t0 - beta * t0^T_ab.
inline void build_tt0_tile_2d(Device& dev, int k0, int nk, int j0, int nj, int nv, double alpha, double beta,
                              int reg_mode, double reg_param, const double* d_g0, const double* d_eo,
                              const double* d_ev, double* d_tt0) {
  const i64 nv64 = nv, nj64 = nj, nk64 = nk;
  const i64 njv = nj64 * nv64;
  const i64 tot = nk64 * nj64 * nv64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 r = idx % njv;
    const i64 c = idx / njv;
    const i64 b = r % nv64;
    const i64 dj = r / nv64;
    const i64 a = c % nv64;
    const i64 dk = c / nv64;
    const double D = d_ev[a] + d_ev[b] - d_eo[k0 + dk] - d_eo[j0 + dj];
    const double w = reg_w0(reg_mode, reg_param, D);
    const double gab = d_g0[idx];
    const double gba = d_g0[(a + nv64 * dj) + njv * (b + nv64 * dk)];
    d_tt0[idx] = -w * (alpha * gab - beta * gba);
  });
}

// Build tt1_tile in place / into d_tt1 from g1_tile + sparse 4-leg intra-cluster F1_deg coupling on g0_tile!
// Note: requires d_tt1 != d_g1 when beta != 0 (because of a <-> b swap).
inline void build_tt1_tile_2d(Device& dev, int k0, int nk, int j0, int nj, int nv, double alpha, double beta,
                              int reg_mode, double reg_param, const double* d_g0, const double* d_g1,
                              const double* d_eo, const double* d_ev, const int* d_o_off, const int* d_o_idx,
                              const double* d_o_val, const int* d_v_off, const int* d_v_idx, const double* d_v_val,
                              double* d_t1_tmp, double* d_tt1) {
  const i64 nv64 = nv, nj64 = nj, nk64 = nk;
  const i64 njv = nj64 * nv64;
  const i64 tot = nk64 * nj64 * nv64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 r = idx % njv;
    const i64 c = idx / njv;
    const i64 b = r % nv64;
    const i64 dj = r / nv64;
    const i64 a = c % nv64;
    const i64 dk = c / nv64;
    const int i = k0 + static_cast<int>(dk);
    const int j = j0 + static_cast<int>(dj);
    const double D0 = d_ev[a] + d_ev[b] - d_eo[i] - d_eo[j];
    double val = -reg_w0(reg_mode, reg_param, D0) * d_g1[idx];
    // Sparse 4-leg intra-cluster F1_deg coupling (all degenerate partners are inside [k0, k0+nk) and [j0, j0+nj)!)
    double acc = 0.0;
    for (int e = d_v_off[a]; e < d_v_off[a + 1]; ++e) {
      const int cc = d_v_idx[e];
      const double D1 = d_ev[cc] + d_ev[b] - d_eo[i] - d_eo[j];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * d_v_val[e] * d_g0[(b + nv64 * dj) + njv * (cc + nv64 * dk)];
    }
    for (int e = d_v_off[b]; e < d_v_off[b + 1]; ++e) {
      const int dd = d_v_idx[e];
      const double D1 = d_ev[a] + d_ev[dd] - d_eo[i] - d_eo[j];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * d_v_val[e] * d_g0[(dd + nv64 * dj) + njv * (a + nv64 * dk)];
    }
    for (int e = d_o_off[i]; e < d_o_off[i + 1]; ++e) {
      const int kk = d_o_idx[e];
      const double D1 = d_ev[a] + d_ev[b] - d_eo[kk] - d_eo[j];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * d_o_val[e] * d_g0[(b + nv64 * dj) + njv * (a + nv64 * (kk - k0))];
    }
    for (int e = d_o_off[j]; e < d_o_off[j + 1]; ++e) {
      const int ll = d_o_idx[e];
      const double D1 = d_ev[a] + d_ev[b] - d_eo[i] - d_eo[ll];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * d_o_val[e] * d_g0[(b + nv64 * (ll - j0)) + njv * (a + nv64 * dk)];
    }
    d_t1_tmp[idx] = val - acc;
  });
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 r = idx % njv;
    const i64 c = idx / njv;
    const i64 b = r % nv64;
    const i64 dj = r / nv64;
    const i64 a = c % nv64;
    const i64 dk = c / nv64;
    const double tab = d_t1_tmp[idx];
    const double tba = d_t1_tmp[(a + nv64 * dj) + njv * (b + nv64 * dk)];
    d_tt1[idx] = alpha * tab - beta * tba;
  });
}

// Deterministic block-per-pair intra-cluster P0_vv reduction (zero atomicAdd, 100% HIP & CUDA portable).
__global__ LDFT_HIP_BOUNDS(256) void mp2_p0_vv_cluster_kernel(int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list,
                                         int k0, int nk, int j0, int nj, int nv, double alpha, double beta,
                                         int reg_mode, double reg_param, const double* __restrict__ g0,
                                         const double* __restrict__ eo, const double* __restrict__ ev,
                                         double* __restrict__ p0_vv) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int a = p_list[pid];
  const int c = q_list[pid];
  const i64 nv64 = nv, nj64 = nj, njv = nj64 * nv64;
  const i64 total = static_cast<i64>(nk) * nj64 * nv64;
  double acc = 0.0;
  for (i64 t = threadIdx.x; t < total; t += blockDim.x) {
    const i64 b = t % nv64;
    const i64 rem = t / nv64;
    const i64 dj = rem % nj64;
    const i64 dk = rem / nj64;
    const double da = ev[a] + ev[b] - eo[k0 + dk] - eo[j0 + dj];
    const double dc = ev[c] + ev[b] - eo[k0 + dk] - eo[j0 + dj];
    const double w1 = reg_w1(reg_mode, reg_param, da, dc);
    const double gab = g0[(b + nv64 * dj) + njv * (a + nv64 * dk)];
    const double gba = g0[(a + nv64 * dj) + njv * (b + nv64 * dk)];
    const double gcb = g0[(b + nv64 * dj) + njv * (c + nv64 * dk)];
    acc += (-2.0) * w1 * (alpha * gab - beta * gba) * gcb;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double v = smem[0];
    p0_vv[static_cast<i64>(a) * nv64 + c] += v;
    if (a != c) p0_vv[static_cast<i64>(c) * nv64 + a] += v;
  }
}

__global__ LDFT_HIP_BOUNDS(256) void mp2_p0_oo_cluster_kernel(int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list,
                                         int k0, int nk, int j0, int nj, int noc, int nv, double alpha, double beta,
                                         int reg_mode, double reg_param, const double* __restrict__ g0,
                                         const double* __restrict__ eo, const double* __restrict__ ev,
                                         double* __restrict__ p0_oo) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int i = p_list[pid];
  const int k = q_list[pid];
  if (i < k0 || i >= k0 + nk || k < k0 || k >= k0 + nk) return;
  const i64 nv64 = nv, nj64 = nj, noc64 = noc, njv = nj64 * nv64;
  const i64 di = i - k0, dk = k - k0;
  const i64 total = nj64 * nv64 * nv64;
  double acc = 0.0;
  for (i64 t = threadIdx.x; t < total; t += blockDim.x) {
    const i64 b = t % nv64;
    const i64 rem = t / nv64;
    const i64 a = rem % nv64;
    const i64 dj = rem / nv64;
    const double di_e = ev[a] + ev[b] - eo[i] - eo[j0 + dj];
    const double dk_e = ev[a] + ev[b] - eo[k] - eo[j0 + dj];
    const double w1 = reg_w1(reg_mode, reg_param, di_e, dk_e);
    const double g_iab = g0[(b + nv64 * dj) + njv * (a + nv64 * di)];
    const double g_iba = g0[(a + nv64 * dj) + njv * (b + nv64 * di)];
    const double g_kab = g0[(b + nv64 * dj) + njv * (a + nv64 * dk)];
    acc += (+2.0) * w1 * (alpha * g_iab - beta * g_iba) * g_kab;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double v = smem[0];
    p0_oo[static_cast<i64>(i) * noc64 + k] += v;
    if (i != k) p0_oo[static_cast<i64>(k) * noc64 + i] += v;
  }
}

// Helper device function: sparse 4-leg w^[2] sum around (ii, jj, aa, bb) with endpoints (d1, d2).
// If use_tilde is true, contracts against tg0 = alpha*g0 - beta*g0^T_ab; else against g0.
LDFT_HD inline double sum_h1_w2_rks(int ii, int jj, int aa, int bb, int k0, int j0, i64 njv, int nv, double d1,
                                    double d2, double alpha, double beta, bool use_tilde, int reg_mode,
                                    double reg_param, const double* g0, const double* eo, const double* ev,
                                    const int* o_off, const int* o_idx, const double* o_val, const int* v_off,
                                    const int* v_idx, const double* v_val) {
  const i64 nv64 = nv;
  auto get_val = [&](int i1, int j1, int a1, int b1) -> double {
    const i64 dkk = i1 - k0, djj = j1 - j0;
    const double v1 = g0[(b1 + nv64 * djj) + njv * (a1 + nv64 * dkk)];
    if (!use_tilde) return v1;
    const double v2 = g0[(a1 + nv64 * djj) + njv * (b1 + nv64 * dkk)];
    return alpha * v1 - beta * v2;
  };
  double s = 0.0;
  for (int e = v_off[aa]; e < v_off[aa + 1]; ++e) {
    const int cc = v_idx[e];
    const double d3 = ev[cc] + ev[bb] - eo[ii] - eo[jj];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * v_val[e] * get_val(ii, jj, cc, bb);
  }
  for (int e = v_off[bb]; e < v_off[bb + 1]; ++e) {
    const int dd = v_idx[e];
    const double d3 = ev[aa] + ev[dd] - eo[ii] - eo[jj];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * v_val[e] * get_val(ii, jj, aa, dd);
  }
  for (int e = o_off[ii]; e < o_off[ii + 1]; ++e) {
    const int kk = o_idx[e];
    const double d3 = ev[aa] + ev[bb] - eo[kk] - eo[jj];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * o_val[e] * get_val(kk, jj, aa, bb);
  }
  for (int e = o_off[jj]; e < o_off[jj + 1]; ++e) {
    const int ll = o_idx[e];
    const double d3 = ev[aa] + ev[bb] - eo[ii] - eo[ll];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * o_val[e] * get_val(ii, ll, aa, bb);
  }
  return s;
}

__global__ LDFT_HIP_BOUNDS(256) void mp2_p1_vv_cluster_kernel(int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list,
                                         int k0, int nk, int j0, int nj, int nv, double alpha, double beta,
                                         int reg_mode, double reg_param, const double* __restrict__ g0,
                                         const double* __restrict__ g1, const double* __restrict__ eo,
                                         const double* __restrict__ ev, const int* __restrict__ o_off,
                                         const int* __restrict__ o_idx, const double* __restrict__ o_val,
                                         const int* __restrict__ v_off, const int* __restrict__ v_idx,
                                         const double* __restrict__ v_val, double* __restrict__ p1_vv) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int a = p_list[pid];
  const int c = q_list[pid];
  const i64 nv64 = nv, nj64 = nj, njv = nj64 * nv64;
  const i64 total = static_cast<i64>(nk) * nj64 * nv64;
  double acc = 0.0;
  for (i64 t = threadIdx.x; t < total; t += blockDim.x) {
    const i64 b = t % nv64;
    const i64 rem = t / nv64;
    const i64 dj = rem % nj64;
    const i64 dk = rem / nj64;
    const int i = k0 + static_cast<int>(dk);
    const int j = j0 + static_cast<int>(dj);
    const double da = ev[a] + ev[b] - eo[i] - eo[j];
    const double dc = ev[c] + ev[b] - eo[i] - eo[j];
    const double w1 = reg_w1(reg_mode, reg_param, da, dc);
    const i64 iab = (b + nv64 * dj) + njv * (a + nv64 * dk);
    const i64 iba = (a + nv64 * dj) + njv * (b + nv64 * dk);
    const i64 icb = (b + nv64 * dj) + njv * (c + nv64 * dk);
    const double tg0_ab = alpha * g0[iab] - beta * g0[iba];
    const double tg1_ab = alpha * g1[iab] - beta * g1[iba];
    double term = w1 * (tg0_ab * g1[icb] - tg1_ab * g0[icb]);
    const double s_c = sum_h1_w2_rks(i, j, c, static_cast<int>(b), k0, j0, njv, nv, da, dc, alpha, beta, false,
                                     reg_mode, reg_param, g0, eo, ev, o_off, o_idx, o_val, v_off, v_idx, v_val);
    const double s_a = sum_h1_w2_rks(i, j, a, static_cast<int>(b), k0, j0, njv, nv, da, dc, alpha, beta, true,
                                     reg_mode, reg_param, g0, eo, ev, o_off, o_idx, o_val, v_off, v_idx, v_val);
    term += tg0_ab * s_c - g0[icb] * s_a;
    acc += (-2.0) * term;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double v = smem[0];
    p1_vv[static_cast<i64>(a) * nv64 + c] += v;
    p1_vv[static_cast<i64>(c) * nv64 + a] -= v;
  }
}

__global__ LDFT_HIP_BOUNDS(256) void mp2_p1_oo_cluster_kernel(int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list,
                                         int k0, int nk, int j0, int nj, int noc, int nv, double alpha, double beta,
                                         int reg_mode, double reg_param, const double* __restrict__ g0,
                                         const double* __restrict__ g1, const double* __restrict__ eo,
                                         const double* __restrict__ ev, const int* __restrict__ o_off,
                                         const int* __restrict__ o_idx, const double* __restrict__ o_val,
                                         const int* __restrict__ v_off, const int* __restrict__ v_idx,
                                         const double* __restrict__ v_val, double* __restrict__ p1_oo) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int i = p_list[pid];
  const int k = q_list[pid];
  if (i < k0 || i >= k0 + nk || k < k0 || k >= k0 + nk) return;
  const i64 nv64 = nv, nj64 = nj, noc64 = noc, njv = nj64 * nv64;
  const i64 di = i - k0, dk = k - k0;
  const i64 total = nj64 * nv64 * nv64;
  double acc = 0.0;
  for (i64 t = threadIdx.x; t < total; t += blockDim.x) {
    const i64 b = t % nv64;
    const i64 rem = t / nv64;
    const i64 a = rem % nv64;
    const i64 dj = rem / nv64;
    const int j = j0 + static_cast<int>(dj);
    const double di_e = ev[a] + ev[b] - eo[i] - eo[j];
    const double dk_e = ev[a] + ev[b] - eo[k] - eo[j];
    const double w1 = reg_w1(reg_mode, reg_param, di_e, dk_e);
    const i64 i_ab = (b + nv64 * dj) + njv * (a + nv64 * di);
    const i64 i_ba = (a + nv64 * dj) + njv * (b + nv64 * di);
    const i64 k_ab = (b + nv64 * dj) + njv * (a + nv64 * dk);
    const i64 k_ba = (a + nv64 * dj) + njv * (b + nv64 * dk);
    const double tg0_i = alpha * g0[i_ab] - beta * g0[i_ba];
    const double tg1_i = alpha * g1[i_ab] - beta * g1[i_ba];
    const double tg0_k = alpha * g0[k_ab] - beta * g0[k_ba];
    double term = w1 * (tg1_i * g0[k_ab] - tg0_i * g1[k_ab]);
    const double s_i = sum_h1_w2_rks(i, j, static_cast<int>(a), static_cast<int>(b), k0, j0, njv, nv, dk_e, di_e, alpha,
                                     beta, false, reg_mode, reg_param, g0, eo, ev, o_off, o_idx, o_val, v_off, v_idx,
                                     v_val);
    const double s_k = sum_h1_w2_rks(k, j, static_cast<int>(a), static_cast<int>(b), k0, j0, njv, nv, dk_e, di_e, alpha,
                                     beta, true, reg_mode, reg_param, g0, eo, ev, o_off, o_idx, o_val, v_off, v_idx,
                                     v_val);
    term += tg0_k * s_i - g0[i_ab] * s_k;
    acc += (+2.0) * term;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double v = smem[0];
    p1_oo[static_cast<i64>(i) * noc64 + k] += v;
    p1_oo[static_cast<i64>(k) * noc64 + i] -= v;
  }
}

// ---------------------------------------------------------------------------
// UKS OS-AB MP2 GPU kernels (alpha-beta opposite-spin, arbitrary regularizer)
// ---------------------------------------------------------------------------

inline void build_t0_os_ab_tile_2d(Device& dev, int i0, int ni, int j0, int nj, int nv_a, int nv_b, double c_os,
                                   int reg_mode, double reg_param, const double* d_g0, const double* d_eo_a,
                                   const double* d_ev_a, const double* d_eo_b, const double* d_ev_b, double* d_t0) {
  const i64 nva = nv_a, nvb = nv_b, nj64 = nj, ni64 = ni;
  const i64 njvb = nj64 * nvb;
  const i64 tot = ni64 * nj64 * nva * nvb;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 r = idx % njvb;
    const i64 c = idx / njvb;
    const i64 b = r % nvb;
    const i64 dj = r / nvb;
    const i64 a = c % nva;
    const i64 di = c / nva;
    const double D = d_ev_a[a] + d_ev_b[b] - d_eo_a[i0 + di] - d_eo_b[j0 + dj];
    d_t0[idx] = -c_os * reg_w0(reg_mode, reg_param, D) * d_g0[idx];
  });
}

inline void build_t1_os_ab_tile_2d(Device& dev, int i0, int ni, int j0, int nj, int nv_a, int nv_b, double c_os,
                                   int reg_mode, double reg_param, const double* d_g0, const double* d_g1,
                                   const double* d_eo_a, const double* d_ev_a, const double* d_eo_b,
                                   const double* d_ev_b, const int* oa_off, const int* oa_idx, const double* oa_val,
                                   const int* va_off, const int* va_idx, const double* va_val, const int* ob_off,
                                   const int* ob_idx, const double* ob_val, const int* vb_off, const int* vb_idx,
                                   const double* vb_val, double* d_t1) {
  const i64 nva = nv_a, nvb = nv_b, nj64 = nj, ni64 = ni;
  const i64 njvb = nj64 * nvb;
  const i64 tot = ni64 * nj64 * nva * nvb;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 r = idx % njvb;
    const i64 c = idx / njvb;
    const i64 b = r % nvb;
    const i64 dj = r / nvb;
    const i64 a = c % nva;
    const i64 di = c / nva;
    const int i = i0 + static_cast<int>(di);
    const int j = j0 + static_cast<int>(dj);
    const double D0 = d_ev_a[a] + d_ev_b[b] - d_eo_a[i] - d_eo_b[j];
    double acc = reg_w0(reg_mode, reg_param, D0) * d_g1[idx];
    for (int e = va_off[a]; e < va_off[a + 1]; ++e) {
      const int cc = va_idx[e];
      const double D1 = d_ev_a[cc] + d_ev_b[b] - d_eo_a[i] - d_eo_b[j];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * va_val[e] * d_g0[(b + nvb * dj) + njvb * (cc + nva * di)];
    }
    for (int e = vb_off[b]; e < vb_off[b + 1]; ++e) {
      const int dd = vb_idx[e];
      const double D1 = d_ev_a[a] + d_ev_b[dd] - d_eo_a[i] - d_eo_b[j];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * vb_val[e] * d_g0[(dd + nvb * dj) + njvb * (a + nva * di)];
    }
    for (int e = oa_off[i]; e < oa_off[i + 1]; ++e) {
      const int kk = oa_idx[e];
      const double D1 = d_ev_a[a] + d_ev_b[b] - d_eo_a[kk] - d_eo_b[j];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * oa_val[e] * d_g0[(b + nvb * dj) + njvb * (a + nva * (kk - i0))];
    }
    for (int e = ob_off[j]; e < ob_off[j + 1]; ++e) {
      const int ll = ob_idx[e];
      const double D1 = d_ev_a[a] + d_ev_b[b] - d_eo_a[i] - d_eo_b[ll];
      acc += reg_w1(reg_mode, reg_param, D0, D1) * ob_val[e] * d_g0[(b + nvb * (ll - j0)) + njvb * (a + nva * di)];
    }
    d_t1[idx] = -c_os * acc;
  });
}

LDFT_HD inline double sum_h1_w2_os_ab(int i, int j, int a, int b, int i0, int j0, i64 njvb, int nv_a, int nv_b,
                                      double d1, double d2, int reg_mode, double reg_param, const double* g0,
                                      const double* eo_a, const double* ev_a, const double* eo_b, const double* ev_b,
                                      const int* oa_off, const int* oa_idx, const double* oa_val, const int* va_off,
                                      const int* va_idx, const double* va_val, const int* ob_off, const int* ob_idx,
                                      const double* ob_val, const int* vb_off, const int* vb_idx,
                                      const double* vb_val) {
  const i64 nva = nv_a, nvb = nv_b;
  const i64 di = i - i0, dj = j - j0;
  double s = 0.0;
  for (int e = va_off[a]; e < va_off[a + 1]; ++e) {
    const int cc = va_idx[e];
    const double d3 = ev_a[cc] + ev_b[b] - eo_a[i] - eo_b[j];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * va_val[e] * g0[(b + nvb * dj) + njvb * (cc + nva * di)];
  }
  for (int e = vb_off[b]; e < vb_off[b + 1]; ++e) {
    const int dd = vb_idx[e];
    const double d3 = ev_a[a] + ev_b[dd] - eo_a[i] - eo_b[j];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * vb_val[e] * g0[(dd + nvb * dj) + njvb * (a + nva * di)];
  }
  for (int e = oa_off[i]; e < oa_off[i + 1]; ++e) {
    const int kk = oa_idx[e];
    const double d3 = ev_a[a] + ev_b[b] - eo_a[kk] - eo_b[j];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * oa_val[e] * g0[(b + nvb * dj) + njvb * (a + nva * (kk - i0))];
  }
  for (int e = ob_off[j]; e < ob_off[j + 1]; ++e) {
    const int ll = ob_idx[e];
    const double d3 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[ll];
    s += reg_w2(reg_mode, reg_param, d1, d2, d3) * ob_val[e] * g0[(b + nvb * (ll - j0)) + njvb * (a + nva * di)];
  }
  return s;
}

// Intra-cluster P0 for UKS OS-AB: target_spin = 0 (alpha), 1 (beta); is_virt = true (vv), false (oo).
__global__ LDFT_HIP_BOUNDS(256) void mp2_os_ab_p0_cluster_kernel(int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list,
                                            int target_spin, bool is_virt, int i0, int ni, int j0, int nj, int noc_a,
                                            int nv_a, int noc_b, int nv_b, double c_os, int reg_mode, double reg_param,
                                            const double* __restrict__ g0, const double* __restrict__ eo_a,
                                            const double* __restrict__ ev_a, const double* __restrict__ eo_b,
                                            const double* __restrict__ ev_b, double* __restrict__ dst) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 nva = nv_a, nvb = nv_b, ni64 = ni, nj64 = nj, njvb = nj64 * nvb;
  if (!is_virt) {
    if (target_spin == 0 && (p < i0 || p >= i0 + ni || q < i0 || q >= i0 + ni)) return;
    if (target_spin == 1 && (p < j0 || p >= j0 + nj || q < j0 || q >= j0 + nj)) return;
  }
  const i64 total = is_virt ? (target_spin == 0 ? ni64 * nj64 * nvb : ni64 * nj64 * nva)
                            : (target_spin == 0 ? nj64 * nva * nvb : ni64 * nva * nvb);
  const double pref = is_virt ? (-c_os) : (+c_os);
  double acc = 0.0;
  for (i64 t = threadIdx.x; t < total; t += blockDim.x) {
    int i, j, a, b;
    double d1, d2, g1v, g2v;
    if (is_virt && target_spin == 0) {
      b = static_cast<int>(t % nvb);
      const i64 rem = t / nvb;
      const i64 dj = rem % nj64;
      const i64 di = rem / nj64;
      i = i0 + static_cast<int>(di);
      j = j0 + static_cast<int>(dj);
      d1 = ev_a[p] + ev_b[b] - eo_a[i] - eo_b[j];
      d2 = ev_a[q] + ev_b[b] - eo_a[i] - eo_b[j];
      g1v = g0[(b + nvb * dj) + njvb * (p + nva * di)];
      g2v = g0[(b + nvb * dj) + njvb * (q + nva * di)];
    } else if (is_virt && target_spin == 1) {
      a = static_cast<int>(t % nva);
      const i64 rem = t / nva;
      const i64 dj = rem % nj64;
      const i64 di = rem / nj64;
      i = i0 + static_cast<int>(di);
      j = j0 + static_cast<int>(dj);
      d1 = ev_a[a] + ev_b[p] - eo_a[i] - eo_b[j];
      d2 = ev_a[a] + ev_b[q] - eo_a[i] - eo_b[j];
      g1v = g0[(p + nvb * dj) + njvb * (a + nva * di)];
      g2v = g0[(q + nvb * dj) + njvb * (a + nva * di)];
    } else if (!is_virt && target_spin == 0) {
      b = static_cast<int>(t % nvb);
      const i64 rem = t / nvb;
      a = static_cast<int>(rem % nva);
      const i64 dj = rem / nva;
      j = j0 + static_cast<int>(dj);
      d1 = ev_a[a] + ev_b[b] - eo_a[p] - eo_b[j];
      d2 = ev_a[a] + ev_b[b] - eo_a[q] - eo_b[j];
      g1v = g0[(b + nvb * dj) + njvb * (a + nva * (p - i0))];
      g2v = g0[(b + nvb * dj) + njvb * (a + nva * (q - i0))];
    } else {
      b = static_cast<int>(t % nvb);
      const i64 rem = t / nvb;
      a = static_cast<int>(rem % nva);
      const i64 di = rem / nva;
      i = i0 + static_cast<int>(di);
      d1 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[p];
      d2 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[q];
      g1v = g0[(b + nvb * (p - j0)) + njvb * (a + nva * di)];
      g2v = g0[(b + nvb * (q - j0)) + njvb * (a + nva * di)];
    }
    acc += pref * reg_w1(reg_mode, reg_param, d1, d2) * g1v * g2v;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const i64 dim = is_virt ? (target_spin == 0 ? nva : nvb) : (target_spin == 0 ? noc_a : noc_b);
    const double v = smem[0];
    dst[static_cast<i64>(p) * dim + q] += v;
    if (p != q) dst[static_cast<i64>(q) * dim + p] += v;
  }
}

__global__ LDFT_HIP_BOUNDS(256) void mp2_os_ab_p1_cluster_kernel(
    int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list, int target_spin, bool is_virt, int i0,
    int ni, int j0, int nj, int noc_a, int nv_a, int noc_b, int nv_b, double c_os, int reg_mode, double reg_param,
    const double* __restrict__ g0, const double* __restrict__ g1, const double* __restrict__ eo_a,
    const double* __restrict__ ev_a, const double* __restrict__ eo_b, const double* __restrict__ ev_b,
    const int* __restrict__ oa_off, const int* __restrict__ oa_idx, const double* __restrict__ oa_val,
    const int* __restrict__ va_off, const int* __restrict__ va_idx, const double* __restrict__ va_val,
    const int* __restrict__ ob_off, const int* __restrict__ ob_idx, const double* __restrict__ ob_val,
    const int* __restrict__ vb_off, const int* __restrict__ vb_idx, const double* __restrict__ vb_val,
    double* __restrict__ dst) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 nva = nv_a, nvb = nv_b, ni64 = ni, nj64 = nj, njvb = nj64 * nvb;
  if (!is_virt) {
    if (target_spin == 0 && (p < i0 || p >= i0 + ni || q < i0 || q >= i0 + ni)) return;
    if (target_spin == 1 && (p < j0 || p >= j0 + nj || q < j0 || q >= j0 + nj)) return;
  }
  const i64 total = is_virt ? (target_spin == 0 ? ni64 * nj64 * nvb : ni64 * nj64 * nva)
                            : (target_spin == 0 ? nj64 * nva * nvb : ni64 * nva * nvb);
  double acc = 0.0;
  for (i64 t = threadIdx.x; t < total; t += blockDim.x) {
    int i1, j1, a1, b1, i2, j2, a2, b2;
    if (is_virt && target_spin == 0) {
      b1 = b2 = static_cast<int>(t % nvb);
      const i64 rem = t / nvb;
      j1 = j2 = j0 + static_cast<int>(rem % nj64);
      i1 = i2 = i0 + static_cast<int>(rem / nj64);
      a1 = p;
      a2 = q;
    } else if (is_virt && target_spin == 1) {
      a1 = a2 = static_cast<int>(t % nva);
      const i64 rem = t / nva;
      j1 = j2 = j0 + static_cast<int>(rem % nj64);
      i1 = i2 = i0 + static_cast<int>(rem / nj64);
      b1 = p;
      b2 = q;
    } else if (!is_virt && target_spin == 0) {
      b1 = b2 = static_cast<int>(t % nvb);
      const i64 rem = t / nvb;
      a1 = a2 = static_cast<int>(rem % nva);
      j1 = j2 = j0 + static_cast<int>(rem / nva);
      i1 = p;
      i2 = q;
    } else {
      b1 = b2 = static_cast<int>(t % nvb);
      const i64 rem = t / nvb;
      a1 = a2 = static_cast<int>(rem % nva);
      i1 = i2 = i0 + static_cast<int>(rem / nva);
      j1 = p;
      j2 = q;
    }
    const double d1 = ev_a[a1] + ev_b[b1] - eo_a[i1] - eo_b[j1];
    const double d2 = ev_a[a2] + ev_b[b2] - eo_a[i2] - eo_b[j2];
    const double w1 = reg_w1(reg_mode, reg_param, d1, d2);
    const i64 idx1 = (b1 + nvb * (j1 - j0)) + njvb * (a1 + nva * (i1 - i0));
    const i64 idx2 = (b2 + nvb * (j2 - j0)) + njvb * (a2 + nva * (i2 - i0));
    const double s1 = sum_h1_w2_os_ab(i1, j1, a1, b1, i0, j0, njvb, nv_a, nv_b, d1, d2, reg_mode, reg_param, g0, eo_a,
                                      ev_a, eo_b, ev_b, oa_off, oa_idx, oa_val, va_off, va_idx, va_val, ob_off, ob_idx,
                                      ob_val, vb_off, vb_idx, vb_val);
    const double s2 = sum_h1_w2_os_ab(i2, j2, a2, b2, i0, j0, njvb, nv_a, nv_b, d1, d2, reg_mode, reg_param, g0, eo_a,
                                      ev_a, eo_b, ev_b, oa_off, oa_idx, oa_val, va_off, va_idx, va_val, ob_off, ob_idx,
                                      ob_val, vb_off, vb_idx, vb_val);
    if (is_virt) {
      acc += (-c_os) * (w1 * (g0[idx1] * g1[idx2] - g1[idx1] * g0[idx2]) + g0[idx1] * s2 - g0[idx2] * s1);
    } else {
      acc += (+c_os) * (w1 * (g1[idx1] * g0[idx2] - g0[idx1] * g1[idx2]) + g0[idx2] * s1 - g0[idx1] * s2);
    }
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const i64 dim = is_virt ? (target_spin == 0 ? nva : nvb) : (target_spin == 0 ? noc_a : noc_b);
    const double v = smem[0];
    dst[static_cast<i64>(p) * dim + q] += v;
    dst[static_cast<i64>(q) * dim + p] -= v;
  }
}

// ---------------------------------------------------------------------------
// Core sorted-order Unified 1-Pass MP2 NMR response (RKS & UKS same-spin)
// ---------------------------------------------------------------------------

void mp2_nmr_response_sorted(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                             const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                             double c_os, double c_ss, int reg_mode, double reg_param, bool need_mag, int max_tile_mb,
                             double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                             const RpaDistribution* dist) {
  const double alpha = c_os + c_ss;
  const double beta = c_ss;
  if (naux <= 0 || noc <= 0 || nv <= 0 || (alpha == 0.0 && beta == 0.0)) return;
  if (c_os == 0.0 && noc < 2) return;  // Same-spin Pauli exclusion

  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = naux64 * nov;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const std::size_t buf_bytes = static_cast<std::size_t>(nbuf) * sizeof(double);

  const OrbitalClusters cl_o = build_clusters(eo_act, noc, kTauF);
  const OrbitalClusters cl_v = build_clusters(ev, nv, kTauF);

  std::vector<double> fhat_oo_h, fdeg_oo_h, fhat_vv_h, fdeg_vv_h;
  DegCsrHost csr_o_col[3], csr_o_row[3], csr_v_col[3], csr_v_row[3];
  if (need_mag) {
    split_f1_by_clusters(eo_act, noc, cl_o, f1_oo, fhat_oo_h, fdeg_oo_h, csr_o_col, csr_o_row);
    split_f1_by_clusters(ev, nv, cl_v, f1_vv, fhat_vv_h, fdeg_vv_h, csr_v_col, csr_v_row);
  }

  // Decide cluster-aligned outer k_tiles and whether to shard across multiple GPUs.
  const bool force_lowmem = (max_tile_mb == -2);
  const i64 n_tile_bufs = need_mag ? 4 : 2;  // g0, tt0, (g1, t1_tmp/tt1)
  const std::size_t pair_bytes = static_cast<std::size_t>(nv64 * nv64) * sizeof(double);
  auto choose_bk_bj = [&](std::size_t avail_bytes, std::size_t oz_res_bytes, int& out_bk, int& out_bj) {
    std::size_t usable = avail_bytes > oz_res_bytes ? (avail_bytes - oz_res_bytes) : (avail_bytes / 2);
    if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);
    const i64 max_pairs =
        static_cast<i64>(usable / (static_cast<std::size_t>(n_tile_bufs) * std::max<std::size_t>(pair_bytes, 1)));
    out_bk = noc;
    out_bj = noc;
    if (max_tile_mb == -1 && noc > 1) {
      out_bk = std::max(cl_o.max_csize, noc / 2);
      out_bj = noc;
    } else if (max_tile_mb == -2 && noc > 1) {
      out_bk = cl_o.max_csize;
      out_bj = std::max(cl_o.max_csize, noc / 2);
    } else if (static_cast<i64>(noc) * noc > max_pairs) {
      const i64 bk_fit = max_pairs / std::max(1, noc);
      if (bk_fit >= cl_o.max_csize) {
        out_bk = static_cast<int>(std::min<i64>(noc, bk_fit));
        out_bj = noc;
      } else {
        out_bk = cl_o.max_csize;
        out_bj = static_cast<int>(std::max<i64>(cl_o.max_csize, max_pairs / std::max(1, out_bk)));
        out_bj = std::min(noc, out_bj);
      }
    }
  };

  // Multi-GPU snake-balanced sharding over outer cluster-aligned k_tiles (same proven pattern as gto_rpa.cu).
  const int req_ranks = (dist && dist->size > 1) ? dist->size : 1;
  if (req_ranks > 1 && cl_o.c_beg.size() > 1) {
    LDFT_REQUIRE(dist->gpus && dist->gpus[0] == dev.id(),
                 "gto_rpa_nmr: RpaDistribution gpus[0] must match root Device id");
    const std::size_t root_avail = dev.arena().capacity() - dev.arena().used();
    const std::size_t root_oz =
        ozaki_enabled(dev) ? std::min<std::size_t>(root_avail / 4, 384ULL << 20) : (64ULL << 20);
    int bk_mg = noc, bj_dummy = noc;
    choose_bk_bj(root_avail > 2 * buf_bytes ? (root_avail - 2 * buf_bytes) : (root_avail / 2), root_oz, bk_mg,
                 bj_dummy);
    auto k_tiles_mg = build_cluster_tiles(cl_o, bk_mg);
    if (k_tiles_mg.size() < static_cast<std::size_t>(req_ranks)) {
      bk_mg = std::max(cl_o.max_csize, (noc + req_ranks - 1) / req_ranks);
      k_tiles_mg = build_cluster_tiles(cl_o, bk_mg);
    }
    const int nrank = std::min<int>(req_ranks, static_cast<int>(k_tiles_mg.size()));
    if (nrank > 1) {
      int max_nk_all = 1;
      for (auto [b, e] : k_tiles_mg) max_nk_all = std::max(max_nk_all, e - b);

      // Disjoint column slices [k0, k1) per k_tile -> single shared host buffer with zero locks/copies!
      std::vector<double> h_gam0_oc(nbuf, 0.0);
      std::vector<double> h_bgam1_oc(need_mag ? 3 * nbuf : 0, 0.0);
      struct Mp2RankOut {
        std::vector<double> p0_oo, p0_vv, p1_oo, p1_vv;
        int ntiles = 0;
        double elapsed = 0.0;
      };
      std::vector<Mp2RankOut> rout(nrank);
      for (int r = 0; r < nrank; ++r) {
        rout[r].p0_oo.assign(noo, 0.0);
        rout[r].p0_vv.assign(nvv, 0.0);
        if (need_mag) {
          rout[r].p1_oo.assign(3 * noo, 0.0);
          rout[r].p1_vv.assign(3 * nvv, 0.0);
        }
      }

      std::vector<int> ids(dist->gpus, dist->gpus + nrank);
      const std::size_t est_need =
          (need_mag ? 5ULL : 2ULL) * buf_bytes +
          static_cast<std::size_t>(n_tile_bufs) * static_cast<std::size_t>(max_nk_all) * noc64 * pair_bytes +
          (384ULL << 20);

      RankThreads team(ids, std::vector<Comm*>(nrank));
      std::vector<std::unique_ptr<Device>> wdevs(nrank);
      std::vector<std::size_t> wbytes(nrank, 0);
      team.run([&](int r) {
        if (r == 0) return;
        std::size_t free_b = 0, tot_b = 0;
        LDFT_CUDA(gpuMemGetInfo(&free_b, &tot_b));
        const std::size_t reserve = std::min<std::size_t>(tot_b / 8, 512ULL << 20);
        const std::size_t copies = static_cast<std::size_t>(std::count(ids.begin() + 1, ids.end(), ids[r]));
        const std::size_t avail_r = (free_b > reserve) ? ((free_b - reserve) / std::max<std::size_t>(1, copies)) : 0;
        wbytes[r] = std::min(std::max<std::size_t>(est_need, 128ULL << 20), avail_r);
        LDFT_REQUIRE(wbytes[r] >= (32ULL << 20),
                     "gto_rpa_nmr: insufficient VRAM for MP2 worker on GPU " << ids[r]);
      });

      team.run([&](int r) {
        if (r > 0) {
          wdevs[r].reset(Device::acquire(wbytes[r]));
          propagate_precision_nmr(dev, *wdevs[r]);
        }
      });

      std::exception_ptr err;
      try {
        team.run([&](int r) {
          Device& d = (r == 0) ? dev : *wdevs[r];
          const double t0 = now_sec();
          auto& ar_r = d.arena();
          ArenaScope sc_r(ar_r);

          int max_nk_r = 1;
          int owned_cnt = 0;
          for (int kt = 0; kt < static_cast<int>(k_tiles_mg.size()); ++kt) {
            if (rank_owns_tile(kt, r, nrank)) {
              max_nk_r = std::max(max_nk_r, k_tiles_mg[kt].second - k_tiles_mg[kt].first);
              ++owned_cnt;
            }
          }
          rout[r].ntiles = owned_cnt;
          if (owned_cnt == 0) {
            rout[r].elapsed = now_sec() - t0;
            return;
          }

          double* d_eo = ar_r.alloc<double>(noc64);
          double* d_ev = ar_r.alloc<double>(nv64);
          d.upload(d_eo, eo_act, static_cast<std::size_t>(noc64) * sizeof(double));
          d.upload(d_ev, ev, static_cast<std::size_t>(nv64) * sizeof(double));
          int* d_sym_op = ar_r.alloc<int>(std::max<std::size_t>(1, cl_o.sym_p.size()));
          int* d_sym_oq = ar_r.alloc<int>(std::max<std::size_t>(1, cl_o.sym_q.size()));
          int* d_sym_vp = ar_r.alloc<int>(std::max<std::size_t>(1, cl_v.sym_p.size()));
          int* d_sym_vq = ar_r.alloc<int>(std::max<std::size_t>(1, cl_v.sym_q.size()));
          if (!cl_o.sym_p.empty()) {
            d.upload(d_sym_op, cl_o.sym_p.data(), cl_o.sym_p.size() * sizeof(int));
            d.upload(d_sym_oq, cl_o.sym_q.data(), cl_o.sym_q.size() * sizeof(int));
          }
          if (!cl_v.sym_p.empty()) {
            d.upload(d_sym_vp, cl_v.sym_p.data(), cl_v.sym_p.size() * sizeof(int));
            d.upload(d_sym_vq, cl_v.sym_q.data(), cl_v.sym_q.size() * sizeof(int));
          }
          int* d_anti_op = (need_mag && !cl_o.anti_p.empty()) ? ar_r.alloc<int>(cl_o.anti_p.size()) : nullptr;
          int* d_anti_oq = (need_mag && !cl_o.anti_q.empty()) ? ar_r.alloc<int>(cl_o.anti_q.size()) : nullptr;
          int* d_anti_vp = (need_mag && !cl_v.anti_p.empty()) ? ar_r.alloc<int>(cl_v.anti_p.size()) : nullptr;
          int* d_anti_vq = (need_mag && !cl_v.anti_q.empty()) ? ar_r.alloc<int>(cl_v.anti_q.size()) : nullptr;
          if (d_anti_op) {
            d.upload(d_anti_op, cl_o.anti_p.data(), cl_o.anti_p.size() * sizeof(int));
            d.upload(d_anti_oq, cl_o.anti_q.data(), cl_o.anti_q.size() * sizeof(int));
          }
          if (d_anti_vp) {
            d.upload(d_anti_vp, cl_v.anti_p.data(), cl_v.anti_p.size() * sizeof(int));
            d.upload(d_anti_vq, cl_v.anti_q.data(), cl_v.anti_q.size() * sizeof(int));
          }

          double* d_p0_oo = ar_r.alloc_zero<double>(noo);
          double* d_p0_vv = ar_r.alloc_zero<double>(nvv);
          double* d_p1_oo = need_mag ? ar_r.alloc_zero<double>(3 * noo) : nullptr;
          double* d_p1_vv = need_mag ? ar_r.alloc_zero<double>(3 * nvv) : nullptr;
          double* d_fhat_oo = need_mag ? ar_r.alloc<double>(3 * noo) : nullptr;
          double* d_fhat_vv = need_mag ? ar_r.alloc<double>(3 * nvv) : nullptr;
          DevCsr d_o_csr[3], d_v_csr[3];
          if (need_mag) {
            d.upload(d_fhat_oo, fhat_oo_h.data(), static_cast<std::size_t>(3 * noo) * sizeof(double));
            d.upload(d_fhat_vv, fhat_vv_h.data(), static_cast<std::size_t>(3 * nvv) * sizeof(double));
            for (int x = 0; x < 3; ++x) {
              d_o_csr[x] = upload_csr(d, csr_o_row[x]);
              d_v_csr[x] = upload_csr(d, csr_v_col[x]);
            }
          }

          double* d_b0_oc = ar_r.alloc<double>(nbuf);
          {
            ArenaScope sc_up(ar_r);
            double* d_raw = ar_r.alloc<double>(nbuf);
            d.upload(d_raw, b0_ia, buf_bytes);
            transpose_pia_to_oc(d, naux, noc, nv, d_raw, d_b0_oc);
          }

          const i64 kt_buf_elems = static_cast<i64>(max_nk_r) * naux64 * nv64;
          const std::size_t avail0_r = ar_r.capacity() - ar_r.used();
          const std::size_t oz_r =
              ozaki_enabled(d) ? std::min<std::size_t>(avail0_r / 4, 384ULL << 20) : (64ULL << 20);
          const std::size_t kt_bytes = static_cast<std::size_t>(kt_buf_elems) * sizeof(double);
          const bool res_mag_r =
              !need_mag || (!force_lowmem && (3ULL * buf_bytes + 4ULL * kt_bytes + oz_r + (64ULL << 20) <= avail0_r));

          double* d_gam0_kt = ar_r.alloc<double>(kt_buf_elems);
          double* d_bb1_oc = need_mag ? ar_r.alloc<double>((res_mag_r ? 3 : 1) * nbuf) : nullptr;
          double* d_bgam1_kt = need_mag ? ar_r.alloc<double>((res_mag_r ? 3 : 1) * kt_buf_elems) : nullptr;
          if (need_mag && res_mag_r) {
            ArenaScope sc_up(ar_r);
            double* d_raw = ar_r.alloc<double>(nbuf);
            double* d_tmp = ar_r.alloc<double>(nbuf);
            for (int x = 0; x < 3; ++x) {
              d.upload(d_raw, b1_ia + x * nbuf, buf_bytes);
              transpose_pia_to_oc(d, naux, noc, nv, d_raw, d_tmp);
              build_b1_breve_oc(d, naux, noc, nv, d_b0_oc, d_tmp, d_fhat_oo + x * noo, d_fhat_vv + x * nvv,
                                d_bb1_oc + x * nbuf);
            }
          }

          const std::size_t avail_r = ar_r.capacity() - ar_r.used();
          std::size_t usable_r = avail_r > oz_r ? (avail_r - oz_r) : (avail_r / 2);
          if (max_tile_mb > 0) usable_r = std::min(usable_r, static_cast<std::size_t>(max_tile_mb) << 20);
          const i64 max_pairs_r = static_cast<i64>(
              usable_r / (static_cast<std::size_t>(n_tile_bufs) * std::max<std::size_t>(pair_bytes, 1)));
          int bj_r = noc;
          if (max_tile_mb == -2 && noc > 1) {
            bj_r = std::max(cl_o.max_csize, noc / 2);
          } else if (static_cast<i64>(max_nk_r) * noc > max_pairs_r) {
            bj_r = static_cast<int>(std::max<i64>(cl_o.max_csize, max_pairs_r / std::max(1, max_nk_r)));
            bj_r = std::min(noc, bj_r);
          }
          const auto j_tiles_r = build_cluster_tiles(cl_o, bj_r);
          int max_nj_r = 1;
          for (auto [b, e] : j_tiles_r) max_nj_r = std::max(max_nj_r, e - b);
          const i64 tile_elems_r = static_cast<i64>(max_nk_r) * max_nj_r * nv64 * nv64;
          LDFT_REQUIRE(
              static_cast<std::size_t>(n_tile_bufs) * static_cast<std::size_t>(tile_elems_r) * sizeof(double) <=
                  avail_r,
              "gto_rpa_nmr: insufficient GPU arena on rank " << r << " for multi-GPU mp2_nmr_response");

          double* d_g0 = ar_r.alloc<double>(tile_elems_r);
          double* d_tt0 = ar_r.alloc<double>(tile_elems_r);
          double* d_g1 = need_mag ? ar_r.alloc<double>(tile_elems_r) : nullptr;
          double* d_t1_tmp = need_mag ? ar_r.alloc<double>(tile_elems_r) : nullptr;

          auto run_worker_tiles = [&](int x_only) {
            const bool do_ground = (x_only <= 0);
            const int x_beg = (x_only < 0) ? 0 : x_only;
            const int x_end = (x_only < 0) ? (need_mag ? 3 : 0) : (x_only + 1);
            for (int kt = 0; kt < static_cast<int>(k_tiles_mg.size()); ++kt) {
              if (!rank_owns_tile(kt, r, nrank)) continue;
              const int k0 = k_tiles_mg[kt].first;
              const int k1 = k_tiles_mg[kt].second;
              const int nk = k1 - k0;
              const i64 koff = static_cast<i64>(k0) * naux64 * nv64;
              const std::size_t k_bytes = static_cast<std::size_t>(nk) * naux64 * nv64 * sizeof(double);
              if (do_ground) d.zero(d_gam0_kt, k_bytes);
              for (int x = x_beg; x < x_end; ++x) {
                double* bg1_kt = res_mag_r ? (d_bgam1_kt + x * kt_buf_elems) : d_bgam1_kt;
                d.zero(bg1_kt, k_bytes);
              }
              for (auto [j0, j1] : j_tiles_r) {
                const int nj = j1 - j0;
                const i64 joff = static_cast<i64>(j0) * naux64 * nv64;
                nmr_gemm(d, 'T', 'N', nj * nv, nk * nv, naux, 1.0, d_b0_oc + joff, naux, d_b0_oc + koff, naux, 0.0,
                         d_g0, nj * nv);
                build_tt0_tile_2d(d, k0, nk, j0, nj, nv, alpha, beta, reg_mode, reg_param, d_g0, d_eo, d_ev, d_tt0);
                if (do_ground) {
                  nmr_gemm(d, 'N', 'N', naux, nk * nv, nj * nv, 2.0, d_b0_oc + joff, naux, d_tt0, nj * nv, 1.0,
                           d_gam0_kt, naux);
                  if (!cl_v.sym_p.empty()) {
                    mp2_p0_vv_cluster_kernel<<<static_cast<int>(cl_v.sym_p.size()), 256, 0, d.stream()>>>(
                        static_cast<int>(cl_v.sym_p.size()), d_sym_vp, d_sym_vq, k0, nk, j0, nj, nv, alpha, beta,
                        reg_mode, reg_param, d_g0, d_eo, d_ev, d_p0_vv);
                    LDFT_CUDA(gpuGetLastError());
                  }
                  if (!cl_o.sym_p.empty()) {
                    mp2_p0_oo_cluster_kernel<<<static_cast<int>(cl_o.sym_p.size()), 256, 0, d.stream()>>>(
                        static_cast<int>(cl_o.sym_p.size()), d_sym_op, d_sym_oq, k0, nk, j0, nj, noc, nv, alpha, beta,
                        reg_mode, reg_param, d_g0, d_eo, d_ev, d_p0_oo);
                    LDFT_CUDA(gpuGetLastError());
                  }
                }
                for (int x = x_beg; x < x_end; ++x) {
                  const double* bb1_x = res_mag_r ? (d_bb1_oc + x * nbuf) : d_bb1_oc;
                  double* bg1_kt = res_mag_r ? (d_bgam1_kt + x * kt_buf_elems) : d_bgam1_kt;
                  nmr_gemm(d, 'N', 'N', naux, nk * nv, nj * nv, -2.0, bb1_x + joff, naux, d_tt0, nj * nv, 1.0, bg1_kt,
                           naux);
                  nmr_gemm(d, 'T', 'N', nj * nv, nk * nv, naux, 1.0, d_b0_oc + joff, naux, bb1_x + koff, naux, 0.0,
                           d_g1, nj * nv);
                  nmr_gemm(d, 'T', 'N', nj * nv, nk * nv, naux, 1.0, bb1_x + joff, naux, d_b0_oc + koff, naux, 1.0,
                           d_g1, nj * nv);
                  if (d_anti_vp) {
                    mp2_p1_vv_cluster_kernel<<<static_cast<int>(cl_v.anti_p.size()), 256, 0, d.stream()>>>(
                        static_cast<int>(cl_v.anti_p.size()), d_anti_vp, d_anti_vq, k0, nk, j0, nj, nv, alpha, beta,
                        reg_mode, reg_param, d_g0, d_g1, d_eo, d_ev, d_o_csr[x].off, d_o_csr[x].idx, d_o_csr[x].val,
                        d_v_csr[x].off, d_v_csr[x].idx, d_v_csr[x].val, d_p1_vv + x * nvv);
                    LDFT_CUDA(gpuGetLastError());
                  }
                  if (d_anti_op) {
                    mp2_p1_oo_cluster_kernel<<<static_cast<int>(cl_o.anti_p.size()), 256, 0, d.stream()>>>(
                        static_cast<int>(cl_o.anti_p.size()), d_anti_op, d_anti_oq, k0, nk, j0, nj, noc, nv, alpha,
                        beta, reg_mode, reg_param, d_g0, d_g1, d_eo, d_ev, d_o_csr[x].off, d_o_csr[x].idx,
                        d_o_csr[x].val, d_v_csr[x].off, d_v_csr[x].idx, d_v_csr[x].val, d_p1_oo + x * noo);
                    LDFT_CUDA(gpuGetLastError());
                  }
                  build_tt1_tile_2d(d, k0, nk, j0, nj, nv, alpha, beta, reg_mode, reg_param, d_g0, d_g1, d_eo, d_ev,
                                    d_o_csr[x].off, d_o_csr[x].idx, d_o_csr[x].val, d_v_csr[x].off, d_v_csr[x].idx,
                                    d_v_csr[x].val, d_t1_tmp, d_g1);
                  nmr_gemm(d, 'N', 'N', naux, nk * nv, nj * nv, +2.0, d_b0_oc + joff, naux, d_g1, nj * nv, 1.0, bg1_kt,
                           naux);
                }
              }
              if (do_ground) d.download(h_gam0_oc.data() + koff, d_gam0_kt, k_bytes);
              for (int x = x_beg; x < x_end; ++x) {
                const double* bg1_kt = res_mag_r ? (d_bgam1_kt + x * kt_buf_elems) : d_bgam1_kt;
                d.download(h_bgam1_oc.data() + x * nbuf + koff, bg1_kt, k_bytes);
              }
            }
          };

          if (res_mag_r) {
            run_worker_tiles(-1);
          } else {
            for (int x = 0; x < 3; ++x) {
              {
                ArenaScope sc_up(ar_r);
                double* d_raw = ar_r.alloc<double>(nbuf);
                double* d_tmp = ar_r.alloc<double>(nbuf);
                d.upload(d_raw, b1_ia + x * nbuf, buf_bytes);
                transpose_pia_to_oc(d, naux, noc, nv, d_raw, d_tmp);
                build_b1_breve_oc(d, naux, noc, nv, d_b0_oc, d_tmp, d_fhat_oo + x * noo, d_fhat_vv + x * nvv,
                                  d_bb1_oc);
              }
              run_worker_tiles(x);
            }
          }

          d.download(rout[r].p0_oo.data(), d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
          d.download(rout[r].p0_vv.data(), d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
          if (need_mag) {
            d.download(rout[r].p1_oo.data(), d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
            d.download(rout[r].p1_vv.data(), d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
          }
          d.sync();
          rout[r].elapsed = now_sec() - t0;
        });
      } catch (...) {
        err = std::current_exception();
      }

      team.run([&](int r) {
        if (r > 0 && wdevs[r]) Device::release(wdevs[r].release());
      });
      if (err) std::rethrow_exception(err);

      // Sum partial intra-cluster P0/P1 on host, then finalize Ward identity + fhat back-rotation ONCE on root!
      std::vector<double> h_p0_oo(noo, 0.0), h_p0_vv(nvv, 0.0);
      std::vector<double> h_p1_oo(need_mag ? 3 * noo : 0, 0.0), h_p1_vv(need_mag ? 3 * nvv : 0, 0.0);
      for (int r = 0; r < nrank; ++r) {
        for (i64 k = 0; k < noo; ++k) h_p0_oo[k] += rout[r].p0_oo[k];
        for (i64 k = 0; k < nvv; ++k) h_p0_vv[k] += rout[r].p0_vv[k];
        if (need_mag) {
          for (i64 k = 0; k < 3 * noo; ++k) h_p1_oo[k] += rout[r].p1_oo[k];
          for (i64 k = 0; k < 3 * nvv; ++k) h_p1_vv[k] += rout[r].p1_vv[k];
        }
      }

      auto& ar = dev.arena();
      ArenaScope sc_fin(ar);
      double* d_eo = ar.alloc<double>(noc64);
      double* d_ev = ar.alloc<double>(nv64);
      int* d_cid_o = ar.alloc<int>(noc64);
      int* d_cid_v = ar.alloc<int>(nv64);
      dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc64) * sizeof(double));
      dev.upload(d_ev, ev, static_cast<std::size_t>(nv64) * sizeof(double));
      dev.upload(d_cid_o, cl_o.cid.data(), static_cast<std::size_t>(noc64) * sizeof(int));
      dev.upload(d_cid_v, cl_v.cid.data(), static_cast<std::size_t>(nv64) * sizeof(int));

      double* d_p0_oo = ar.alloc<double>(noo);
      double* d_p0_vv = ar.alloc<double>(nvv);
      dev.upload(d_p0_oo, h_p0_oo.data(), static_cast<std::size_t>(noo) * sizeof(double));
      dev.upload(d_p0_vv, h_p0_vv.data(), static_cast<std::size_t>(nvv) * sizeof(double));

      double* d_b0_oc = ar.alloc<double>(nbuf);
      double* d_gam0_oc = ar.alloc<double>(nbuf);
      double* d_tmp = ar.alloc<double>(nbuf);
      dev.upload(d_tmp, b0_ia, buf_bytes);
      transpose_pia_to_oc(dev, naux, noc, nv, d_tmp, d_b0_oc);
      dev.upload(d_gam0_oc, h_gam0_oc.data(), buf_bytes);

      apply_ward_p0_oc(dev, naux, noc, nv, d_b0_oc, d_gam0_oc, d_eo, d_ev, d_cid_o, d_cid_v, d_p0_oo, d_p0_vv);
      dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
      dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
      transpose_oc_to_pia(dev, naux, noc, nv, d_gam0_oc, d_tmp);
      dev.download(gam0, d_tmp, buf_bytes);

      if (need_mag) {
        double* d_p1_oo = ar.alloc<double>(3 * noo);
        double* d_p1_vv = ar.alloc<double>(3 * nvv);
        double* d_fhat_oo = ar.alloc<double>(3 * noo);
        double* d_fdeg_oo = ar.alloc<double>(3 * noo);
        double* d_fhat_vv = ar.alloc<double>(3 * nvv);
        double* d_fdeg_vv = ar.alloc<double>(3 * nvv);
        dev.upload(d_p1_oo, h_p1_oo.data(), static_cast<std::size_t>(3 * noo) * sizeof(double));
        dev.upload(d_p1_vv, h_p1_vv.data(), static_cast<std::size_t>(3 * nvv) * sizeof(double));
        dev.upload(d_fhat_oo, fhat_oo_h.data(), static_cast<std::size_t>(3 * noo) * sizeof(double));
        dev.upload(d_fdeg_oo, fdeg_oo_h.data(), static_cast<std::size_t>(3 * noo) * sizeof(double));
        dev.upload(d_fhat_vv, fhat_vv_h.data(), static_cast<std::size_t>(3 * nvv) * sizeof(double));
        dev.upload(d_fdeg_vv, fdeg_vv_h.data(), static_cast<std::size_t>(3 * nvv) * sizeof(double));
        double* d_bb1_oc = ar.alloc<double>(nbuf);
        double* d_bgam1_oc = ar.alloc<double>(nbuf);
        for (int x = 0; x < 3; ++x) {
          dev.upload(d_bgam1_oc, b1_ia + x * nbuf, buf_bytes);
          transpose_pia_to_oc(dev, naux, noc, nv, d_bgam1_oc, d_tmp);
          build_b1_breve_oc(dev, naux, noc, nv, d_b0_oc, d_tmp, d_fhat_oo + x * noo, d_fhat_vv + x * nvv, d_bb1_oc);
          dev.upload(d_bgam1_oc, h_bgam1_oc.data() + x * nbuf, buf_bytes);
          apply_ward_p1_oc(dev, naux, noc, nv, d_b0_oc, d_bb1_oc, d_gam0_oc, d_bgam1_oc, d_eo, d_ev, d_cid_o, d_cid_v,
                           d_p0_oo, d_p0_vv, d_fdeg_oo + x * noo, d_fdeg_vv + x * nvv, d_p1_oo + x * noo,
                           d_p1_vv + x * nvv);
          rotate_back_from_fhat(dev, naux, noc, nv, d_gam0_oc, d_p0_oo, d_p0_vv, d_fhat_oo + x * noo,
                                d_fhat_vv + x * nvv, d_bgam1_oc, d_p1_oo + x * noo, d_p1_vv + x * nvv);
          transpose_oc_to_pia(dev, naux, noc, nv, d_bgam1_oc, d_tmp);
          dev.download(gam1 + x * nbuf, d_tmp, buf_bytes);
        }
        dev.download(p1_oo, d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
        dev.download(p1_vv, d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
      }

      for (int r = 0; r < dist->size; ++r) {
        if (dist->layout) {
          dist->layout[4 * r + 0] = dist->gpus[r];
          dist->layout[4 * r + 1] = 0;
          dist->layout[4 * r + 2] = (r < nrank) ? rout[r].ntiles : 0;
          dist->layout[4 * r + 3] = static_cast<int>(sizeof(double));
        }
        if (dist->compute) dist->compute[r] = (r < nrank) ? rout[r].elapsed : 0.0;
      }
      return;
    }
  }

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_eo = ar.alloc<double>(noc64);
  double* d_ev = ar.alloc<double>(nv64);
  int* d_cid_o = ar.alloc<int>(noc64);
  int* d_cid_v = ar.alloc<int>(nv64);
  dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc64) * sizeof(double));
  dev.upload(d_ev, ev, static_cast<std::size_t>(nv64) * sizeof(double));
  dev.upload(d_cid_o, cl_o.cid.data(), static_cast<std::size_t>(noc64) * sizeof(int));
  dev.upload(d_cid_v, cl_v.cid.data(), static_cast<std::size_t>(nv64) * sizeof(int));

  int* d_sym_op = ar.alloc<int>(std::max<std::size_t>(1, cl_o.sym_p.size()));
  int* d_sym_oq = ar.alloc<int>(std::max<std::size_t>(1, cl_o.sym_q.size()));
  int* d_sym_vp = ar.alloc<int>(std::max<std::size_t>(1, cl_v.sym_p.size()));
  int* d_sym_vq = ar.alloc<int>(std::max<std::size_t>(1, cl_v.sym_q.size()));
  if (!cl_o.sym_p.empty()) {
    dev.upload(d_sym_op, cl_o.sym_p.data(), cl_o.sym_p.size() * sizeof(int));
    dev.upload(d_sym_oq, cl_o.sym_q.data(), cl_o.sym_q.size() * sizeof(int));
  }
  if (!cl_v.sym_p.empty()) {
    dev.upload(d_sym_vp, cl_v.sym_p.data(), cl_v.sym_p.size() * sizeof(int));
    dev.upload(d_sym_vq, cl_v.sym_q.data(), cl_v.sym_q.size() * sizeof(int));
  }
  int* d_anti_op = (need_mag && !cl_o.anti_p.empty()) ? ar.alloc<int>(cl_o.anti_p.size()) : nullptr;
  int* d_anti_oq = (need_mag && !cl_o.anti_q.empty()) ? ar.alloc<int>(cl_o.anti_q.size()) : nullptr;
  int* d_anti_vp = (need_mag && !cl_v.anti_p.empty()) ? ar.alloc<int>(cl_v.anti_p.size()) : nullptr;
  int* d_anti_vq = (need_mag && !cl_v.anti_q.empty()) ? ar.alloc<int>(cl_v.anti_q.size()) : nullptr;
  if (d_anti_op) {
    dev.upload(d_anti_op, cl_o.anti_p.data(), cl_o.anti_p.size() * sizeof(int));
    dev.upload(d_anti_oq, cl_o.anti_q.data(), cl_o.anti_q.size() * sizeof(int));
  }
  if (d_anti_vp) {
    dev.upload(d_anti_vp, cl_v.anti_p.data(), cl_v.anti_p.size() * sizeof(int));
    dev.upload(d_anti_vq, cl_v.anti_q.data(), cl_v.anti_q.size() * sizeof(int));
  }

  double* d_p0_oo = ar.alloc_zero<double>(noo);
  double* d_p0_vv = ar.alloc_zero<double>(nvv);
  double* d_p1_oo = need_mag ? ar.alloc_zero<double>(3 * noo) : nullptr;
  double* d_p1_vv = need_mag ? ar.alloc_zero<double>(3 * nvv) : nullptr;

  double* d_fhat_oo = need_mag ? ar.alloc<double>(3 * noo) : nullptr;
  double* d_fdeg_oo = need_mag ? ar.alloc<double>(3 * noo) : nullptr;
  double* d_fhat_vv = need_mag ? ar.alloc<double>(3 * nvv) : nullptr;
  double* d_fdeg_vv = need_mag ? ar.alloc<double>(3 * nvv) : nullptr;
  DevCsr d_o_csr[3], d_v_csr[3];
  if (need_mag) {
    dev.upload(d_fhat_oo, fhat_oo_h.data(), static_cast<std::size_t>(3 * noo) * sizeof(double));
    dev.upload(d_fdeg_oo, fdeg_oo_h.data(), static_cast<std::size_t>(3 * noo) * sizeof(double));
    dev.upload(d_fhat_vv, fhat_vv_h.data(), static_cast<std::size_t>(3 * nvv) * sizeof(double));
    dev.upload(d_fdeg_vv, fdeg_vv_h.data(), static_cast<std::size_t>(3 * nvv) * sizeof(double));
    for (int x = 0; x < 3; ++x) {
      d_o_csr[x] = upload_csr(dev, csr_o_row[x]);
      d_v_csr[x] = upload_csr(dev, csr_v_col[x]);
    }
  }

  double* d_b0_oc = ar.alloc<double>(nbuf);
  double* d_gam0_oc = ar.alloc_zero<double>(nbuf);
  {
    ArenaScope sc_up(ar);
    double* d_raw = ar.alloc<double>(nbuf);
    dev.upload(d_raw, b0_ia, buf_bytes);
    transpose_pia_to_oc(dev, naux, noc, nv, d_raw, d_b0_oc);
  }

  // Decide whether all 3 magnetic directions (bb1, gam1) stay GPU-resident or stream 1 direction at a time.
  const std::size_t avail0 = ar.capacity() - ar.used();
  const std::size_t ozaki_res =
      ozaki_enabled(dev) ? std::min<std::size_t>(avail0 / 4, 384ULL << 20) : (64ULL << 20);
  const bool resident_mag = !need_mag || (!force_lowmem && (6ULL * buf_bytes + ozaki_res + (64ULL << 20) <= avail0));

  double* d_bb1_oc = need_mag ? ar.alloc<double>((resident_mag ? 3 : 1) * nbuf) : nullptr;
  double* d_bgam1_oc = need_mag ? ar.alloc_zero<double>((resident_mag ? 3 : 1) * nbuf) : nullptr;
  if (need_mag && resident_mag) {
    ArenaScope sc_up(ar);
    double* d_raw = ar.alloc<double>(nbuf);
    double* d_tmp = ar.alloc<double>(nbuf);
    for (int x = 0; x < 3; ++x) {
      dev.upload(d_raw, b1_ia + x * nbuf, buf_bytes);
      transpose_pia_to_oc(dev, naux, noc, nv, d_raw, d_tmp);
      build_b1_breve_oc(dev, naux, noc, nv, d_b0_oc, d_tmp, d_fhat_oo + x * noo, d_fhat_vv + x * nvv,
                        d_bb1_oc + x * nbuf);
    }
  }

  // Choose 2D cluster-aligned tile sizes (bk, bj) so 3 tile buffers (g0, tt0/t1, g1/tt1) fit cleanly!
  const std::size_t avail = ar.capacity() - ar.used();
  int bk = noc, bj = noc;
  choose_bk_bj(avail, ozaki_res, bk, bj);
  const auto k_tiles = build_cluster_tiles(cl_o, bk);
  const auto j_tiles = build_cluster_tiles(cl_o, bj);
  int max_nk = 1, max_nj = 1;
  for (auto [b, e] : k_tiles) max_nk = std::max(max_nk, e - b);
  for (auto [b, e] : j_tiles) max_nj = std::max(max_nj, e - b);
  const i64 tile_elems = static_cast<i64>(max_nk) * max_nj * nv64 * nv64;
  LDFT_REQUIRE(static_cast<std::size_t>(n_tile_bufs) * static_cast<std::size_t>(tile_elems) * sizeof(double) <= avail,
               "gto_rpa_nmr: insufficient GPU arena for 2D-tiled mp2_nmr_response ("
                   << (static_cast<double>(n_tile_bufs) * tile_elems * 8.0 / (1ULL << 30)) << " GiB needed)");

  double* d_g0 = ar.alloc<double>(tile_elems);
  double* d_tt0 = ar.alloc<double>(tile_elems);
  double* d_g1 = need_mag ? ar.alloc<double>(tile_elems) : nullptr;
  double* d_t1_tmp = need_mag ? ar.alloc<double>(tile_elems) : nullptr;

  auto run_ground_and_mag = [&](int x_only) {
    // x_only == -1: run ground state + all resident directions; x_only in {0,1,2}: stream direction x_only
    const bool do_ground = (x_only <= 0);
    const int x_beg = (x_only < 0) ? 0 : x_only;
    const int x_end = (x_only < 0) ? (need_mag ? 3 : 0) : (x_only + 1);
    for (auto [k0, k1] : k_tiles) {
      const int nk = k1 - k0;
      const i64 koff = static_cast<i64>(k0) * naux64 * nv64;
      for (auto [j0, j1] : j_tiles) {
        const int nj = j1 - j0;
        const i64 joff = static_cast<i64>(j0) * naux64 * nv64;
        // 1) g0_tile[(b + nv*dj) + (nj*nv)*(a + nv*dk)] = B0_j^T @ B0_k
        nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, naux, 1.0, d_b0_oc + joff, naux, d_b0_oc + koff, naux, 0.0, d_g0,
                 nj * nv);
        build_tt0_tile_2d(dev, k0, nk, j0, nj, nv, alpha, beta, reg_mode, reg_param, d_g0, d_eo, d_ev, d_tt0);
        if (do_ground) {
          // Gamma0_oc[:, k0:k1] += 2 * B0_j @ tt0_tile
          nmr_gemm(dev, 'N', 'N', naux, nk * nv, nj * nv, 2.0, d_b0_oc + joff, naux, d_tt0, nj * nv, 1.0,
                   d_gam0_oc + koff, naux);
          if (!cl_v.sym_p.empty()) {
            mp2_p0_vv_cluster_kernel<<<static_cast<int>(cl_v.sym_p.size()), 256, 0, dev.stream()>>>(
                static_cast<int>(cl_v.sym_p.size()), d_sym_vp, d_sym_vq, k0, nk, j0, nj, nv, alpha, beta, reg_mode,
                reg_param, d_g0, d_eo, d_ev, d_p0_vv);
            LDFT_CUDA(gpuGetLastError());
          }
          if (!cl_o.sym_p.empty()) {
            mp2_p0_oo_cluster_kernel<<<static_cast<int>(cl_o.sym_p.size()), 256, 0, dev.stream()>>>(
                static_cast<int>(cl_o.sym_p.size()), d_sym_op, d_sym_oq, k0, nk, j0, nj, noc, nv, alpha, beta,
                reg_mode, reg_param, d_g0, d_eo, d_ev, d_p0_oo);
            LDFT_CUDA(gpuGetLastError());
          }
        }
        for (int x = x_beg; x < x_end; ++x) {
          const double* bb1_x = resident_mag ? (d_bb1_oc + x * nbuf) : d_bb1_oc;
          double* bgam1_x = resident_mag ? (d_bgam1_oc + x * nbuf) : d_bgam1_oc;
          // Gamma1_breve[:, k0:k1] += -2 * Bb1_j @ tt0_tile
          nmr_gemm(dev, 'N', 'N', naux, nk * nv, nj * nv, -2.0, bb1_x + joff, naux, d_tt0, nj * nv, 1.0, bgam1_x + koff,
                   naux);
          // g1_tile = B0_j^T @ Bb1_k + Bb1_j^T @ B0_k
          nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, naux, 1.0, d_b0_oc + joff, naux, bb1_x + koff, naux, 0.0, d_g1,
                   nj * nv);
          nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, naux, 1.0, bb1_x + joff, naux, d_b0_oc + koff, naux, 1.0, d_g1,
                   nj * nv);
          // Intra-cluster P1_vv and P1_oo (strictly upper pairs inside clusters)
          if (d_anti_vp) {
            mp2_p1_vv_cluster_kernel<<<static_cast<int>(cl_v.anti_p.size()), 256, 0, dev.stream()>>>(
                static_cast<int>(cl_v.anti_p.size()), d_anti_vp, d_anti_vq, k0, nk, j0, nj, nv, alpha, beta, reg_mode,
                reg_param, d_g0, d_g1, d_eo, d_ev, d_o_csr[x].off, d_o_csr[x].idx, d_o_csr[x].val, d_v_csr[x].off,
                d_v_csr[x].idx, d_v_csr[x].val, d_p1_vv + x * nvv);
            LDFT_CUDA(gpuGetLastError());
          }
          if (d_anti_op) {
            mp2_p1_oo_cluster_kernel<<<static_cast<int>(cl_o.anti_p.size()), 256, 0, dev.stream()>>>(
                static_cast<int>(cl_o.anti_p.size()), d_anti_op, d_anti_oq, k0, nk, j0, nj, noc, nv, alpha, beta,
                reg_mode, reg_param, d_g0, d_g1, d_eo, d_ev, d_o_csr[x].off, d_o_csr[x].idx, d_o_csr[x].val,
                d_v_csr[x].off, d_v_csr[x].idx, d_v_csr[x].val, d_p1_oo + x * noo);
            LDFT_CUDA(gpuGetLastError());
          }
          // Build tt1_tile (overwriting d_g1 safely via d_t1_tmp) and accumulate Gamma1_breve += 2 * B0_j @ tt1_tile
          build_tt1_tile_2d(dev, k0, nk, j0, nj, nv, alpha, beta, reg_mode, reg_param, d_g0, d_g1, d_eo, d_ev,
                            d_o_csr[x].off, d_o_csr[x].idx, d_o_csr[x].val, d_v_csr[x].off, d_v_csr[x].idx,
                            d_v_csr[x].val, d_t1_tmp, d_g1);
          nmr_gemm(dev, 'N', 'N', naux, nk * nv, nj * nv, +2.0, d_b0_oc + joff, naux, d_g1, nj * nv, 1.0,
                   bgam1_x + koff, naux);
        }
      }
    }
  };

  if (resident_mag) {
    run_ground_and_mag(-1);
    apply_ward_p0_oc(dev, naux, noc, nv, d_b0_oc, d_gam0_oc, d_eo, d_ev, d_cid_o, d_cid_v, d_p0_oo, d_p0_vv);
    if (need_mag) {
      for (int x = 0; x < 3; ++x) {
        apply_ward_p1_oc(dev, naux, noc, nv, d_b0_oc, d_bb1_oc + x * nbuf, d_gam0_oc, d_bgam1_oc + x * nbuf, d_eo, d_ev,
                         d_cid_o, d_cid_v, d_p0_oo, d_p0_vv, d_fdeg_oo + x * noo, d_fdeg_vv + x * nvv,
                         d_p1_oo + x * noo, d_p1_vv + x * nvv);
        rotate_back_from_fhat(dev, naux, noc, nv, d_gam0_oc, d_p0_oo, d_p0_vv, d_fhat_oo + x * noo, d_fhat_vv + x * nvv,
                              d_bgam1_oc + x * nbuf, d_p1_oo + x * noo, d_p1_vv + x * nvv);
      }
    }
  } else {
    // Direction-streaming mode: keep only ONE direction's (bb1, bgam1) on GPU at a time!
    for (int x = 0; x < 3; ++x) {
      {
        ArenaScope sc_up(ar);
        double* d_raw = ar.alloc<double>(nbuf);
        double* d_tmp = ar.alloc<double>(nbuf);
        dev.upload(d_raw, b1_ia + x * nbuf, buf_bytes);
        transpose_pia_to_oc(dev, naux, noc, nv, d_raw, d_tmp);
        build_b1_breve_oc(dev, naux, noc, nv, d_b0_oc, d_tmp, d_fhat_oo + x * noo, d_fhat_vv + x * nvv, d_bb1_oc);
      }
      dev.zero(d_bgam1_oc, buf_bytes);
      run_ground_and_mag(x);
      if (x == 0) {
        apply_ward_p0_oc(dev, naux, noc, nv, d_b0_oc, d_gam0_oc, d_eo, d_ev, d_cid_o, d_cid_v, d_p0_oo, d_p0_vv);
      }
      apply_ward_p1_oc(dev, naux, noc, nv, d_b0_oc, d_bb1_oc, d_gam0_oc, d_bgam1_oc, d_eo, d_ev, d_cid_o, d_cid_v,
                       d_p0_oo, d_p0_vv, d_fdeg_oo + x * noo, d_fdeg_vv + x * nvv, d_p1_oo + x * noo,
                       d_p1_vv + x * nvv);
      rotate_back_from_fhat(dev, naux, noc, nv, d_gam0_oc, d_p0_oo, d_p0_vv, d_fhat_oo + x * noo, d_fhat_vv + x * nvv,
                            d_bgam1_oc, d_p1_oo + x * noo, d_p1_vv + x * nvv);
      ArenaScope sc_dn(ar);
      double* d_out = ar.alloc<double>(nbuf);
      transpose_oc_to_pia(dev, naux, noc, nv, d_bgam1_oc, d_out);
      dev.download(gam1 + x * nbuf, d_out, buf_bytes);
    }
  }

  dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
  dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
  if (need_mag) {
    dev.download(p1_oo, d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
    dev.download(p1_vv, d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
  }
  {
    ArenaScope sc_dn(ar);
    double* d_out = ar.alloc<double>(nbuf);
    transpose_oc_to_pia(dev, naux, noc, nv, d_gam0_oc, d_out);
    dev.download(gam0, d_out, buf_bytes);
    if (need_mag && resident_mag) {
      for (int x = 0; x < 3; ++x) {
        transpose_oc_to_pia(dev, naux, noc, nv, d_bgam1_oc + x * nbuf, d_out);
        dev.download(gam1 + x * nbuf, d_out, buf_bytes);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Core sorted-order Unified 1-Pass UKS OS-AB MP2 NMR response
// ---------------------------------------------------------------------------

void mp2_os_ab_nmr_response_sorted(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                                   const double* eo_a, const double* ev_a, const double* f1_oo_a, const double* f1_vv_a,
                                   int noc_b, int nv_b, const double* b0_b, const double* b1_b, const double* eo_b,
                                   const double* ev_b, const double* f1_oo_b, const double* f1_vv_b, double c_os,
                                   int reg_mode, double reg_param, bool need_mag, int max_tile_mb, double* p0_oo_a,
                                   double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b, double* gam0_b,
                                   double* p1_oo_a, double* p1_vv_a, double* gam1_a, double* p1_oo_b, double* p1_vv_b,
                                   double* gam1_b, const RpaDistribution* dist) {
  if (naux <= 0 || noc_a <= 0 || nv_a <= 0 || noc_b <= 0 || nv_b <= 0 || c_os == 0.0) return;

  const i64 naux64 = naux, noca = noc_a, nva = nv_a, nocb = noc_b, nvb = nv_b;
  const i64 nbuf_a = naux64 * noca * nva;
  const i64 nbuf_b = naux64 * nocb * nvb;
  const i64 noo_a = noca * noca, nvv_a = nva * nva;
  const i64 noo_b = nocb * nocb, nvv_b = nvb * nvb;
  const std::size_t bytes_a = static_cast<std::size_t>(nbuf_a) * sizeof(double);
  const std::size_t bytes_b = static_cast<std::size_t>(nbuf_b) * sizeof(double);

  const OrbitalClusters cl_oa = build_clusters(eo_a, noc_a, kTauF);
  const OrbitalClusters cl_va = build_clusters(ev_a, nv_a, kTauF);
  const OrbitalClusters cl_ob = build_clusters(eo_b, noc_b, kTauF);
  const OrbitalClusters cl_vb = build_clusters(ev_b, nv_b, kTauF);

  std::vector<double> fhat_oa, fdeg_oa, fhat_va, fdeg_va, fhat_ob, fdeg_ob, fhat_vb, fdeg_vb;
  DegCsrHost csr_oa_col[3], csr_oa_row[3], csr_va_col[3], csr_va_row[3];
  DegCsrHost csr_ob_col[3], csr_ob_row[3], csr_vb_col[3], csr_vb_row[3];
  if (need_mag) {
    split_f1_by_clusters(eo_a, noc_a, cl_oa, f1_oo_a, fhat_oa, fdeg_oa, csr_oa_col, csr_oa_row);
    split_f1_by_clusters(ev_a, nv_a, cl_va, f1_vv_a, fhat_va, fdeg_va, csr_va_col, csr_va_row);
    split_f1_by_clusters(eo_b, noc_b, cl_ob, f1_oo_b, fhat_ob, fdeg_ob, csr_ob_col, csr_ob_row);
    split_f1_by_clusters(ev_b, nv_b, cl_vb, f1_vv_b, fhat_vb, fdeg_vb, csr_vb_col, csr_vb_row);
  }

  const bool force_lowmem = (max_tile_mb == -2);
  const i64 n_tile_bufs = need_mag ? 4 : 2;
  const std::size_t pair_bytes = static_cast<std::size_t>(nva * nvb) * sizeof(double);
  auto choose_bi_bj = [&](std::size_t avail_bytes, std::size_t oz_res_bytes, int& out_bi, int& out_bj) {
    std::size_t usable = avail_bytes > oz_res_bytes ? (avail_bytes - oz_res_bytes) : (avail_bytes / 2);
    if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);
    const i64 max_pairs =
        static_cast<i64>(usable / (static_cast<std::size_t>(n_tile_bufs) * std::max<std::size_t>(pair_bytes, 1)));
    out_bi = noc_a;
    out_bj = noc_b;
    if (max_tile_mb == -1 && noc_a > 1) {
      out_bi = std::max(cl_oa.max_csize, noc_a / 2);
      out_bj = noc_b;
    } else if (max_tile_mb == -2 && (noc_a > 1 || noc_b > 1)) {
      out_bi = cl_oa.max_csize;
      out_bj = std::max(cl_ob.max_csize, noc_b / 2);
    } else if (static_cast<i64>(noc_a) * noc_b > max_pairs) {
      const i64 bi_fit = max_pairs / std::max(1, noc_b);
      if (bi_fit >= cl_oa.max_csize) {
        out_bi = static_cast<int>(std::min<i64>(noc_a, bi_fit));
        out_bj = noc_b;
      } else {
        out_bi = cl_oa.max_csize;
        out_bj = static_cast<int>(std::max<i64>(cl_ob.max_csize, max_pairs / std::max(1, out_bi)));
        out_bj = std::min(noc_b, out_bj);
      }
    }
  };

  // Multi-GPU snake-balanced sharding over outer cluster-aligned alpha i_tiles.
  const int req_ranks = (dist && dist->size > 1) ? dist->size : 1;
  if (req_ranks > 1 && cl_oa.c_beg.size() > 1) {
    LDFT_REQUIRE(dist->gpus && dist->gpus[0] == dev.id(),
                 "gto_rpa_nmr: RpaDistribution gpus[0] must match root Device id");
    const std::size_t root_avail = dev.arena().capacity() - dev.arena().used();
    const std::size_t root_oz =
        ozaki_enabled(dev) ? std::min<std::size_t>(root_avail / 4, 384ULL << 20) : (64ULL << 20);
    int bi_mg = noc_a, bj_dummy = noc_b;
    const std::size_t b0_tot = bytes_a + bytes_b;
    choose_bi_bj(root_avail > 2 * b0_tot ? (root_avail - 2 * b0_tot) : (root_avail / 2), root_oz, bi_mg, bj_dummy);
    auto i_tiles_mg = build_cluster_tiles(cl_oa, bi_mg);
    if (i_tiles_mg.size() < static_cast<std::size_t>(req_ranks)) {
      bi_mg = std::max(cl_oa.max_csize, (noc_a + req_ranks - 1) / req_ranks);
      i_tiles_mg = build_cluster_tiles(cl_oa, bi_mg);
    }
    const int nrank = std::min<int>(req_ranks, static_cast<int>(i_tiles_mg.size()));
    if (nrank > 1) {
      int max_ni_all = 1;
      for (auto [b, e] : i_tiles_mg) max_ni_all = std::max(max_ni_all, e - b);

      // Alpha gam0/bgam1 slices [i0, i1) are disjoint across i_tiles; beta gam0/bgam1 are summed across ranks.
      std::vector<double> h_gam0_a_oc(nbuf_a, 0.0);
      std::vector<double> h_bgam1_a_oc(need_mag ? 3 * nbuf_a : 0, 0.0);
      struct OsAbRankOut {
        std::vector<double> p0_oo_a, p0_vv_a, p0_oo_b, p0_vv_b, gam0_b_oc;
        std::vector<double> p1_oo_a, p1_vv_a, p1_oo_b, p1_vv_b, bgam1_b_oc;
        int ntiles = 0;
        double elapsed = 0.0;
      };
      std::vector<OsAbRankOut> rout(nrank);
      for (int r = 0; r < nrank; ++r) {
        rout[r].p0_oo_a.assign(noo_a, 0.0);
        rout[r].p0_vv_a.assign(nvv_a, 0.0);
        rout[r].p0_oo_b.assign(noo_b, 0.0);
        rout[r].p0_vv_b.assign(nvv_b, 0.0);
        rout[r].gam0_b_oc.assign(nbuf_b, 0.0);
        if (need_mag) {
          rout[r].p1_oo_a.assign(3 * noo_a, 0.0);
          rout[r].p1_vv_a.assign(3 * nvv_a, 0.0);
          rout[r].p1_oo_b.assign(3 * noo_b, 0.0);
          rout[r].p1_vv_b.assign(3 * nvv_b, 0.0);
          rout[r].bgam1_b_oc.assign(3 * nbuf_b, 0.0);
        }
      }

      std::vector<int> ids(dist->gpus, dist->gpus + nrank);
      const std::size_t est_need =
          (need_mag ? 5ULL : 2ULL) * (bytes_a + bytes_b) +
          static_cast<std::size_t>(n_tile_bufs) * static_cast<std::size_t>(max_ni_all) * nocb * pair_bytes +
          (384ULL << 20);

      RankThreads team(ids, std::vector<Comm*>(nrank));
      std::vector<std::unique_ptr<Device>> wdevs(nrank);
      std::vector<std::size_t> wbytes(nrank, 0);
      team.run([&](int r) {
        if (r == 0) return;
        std::size_t free_b = 0, tot_b = 0;
        LDFT_CUDA(gpuMemGetInfo(&free_b, &tot_b));
        const std::size_t reserve = std::min<std::size_t>(tot_b / 8, 512ULL << 20);
        const std::size_t copies = static_cast<std::size_t>(std::count(ids.begin() + 1, ids.end(), ids[r]));
        const std::size_t avail_r = (free_b > reserve) ? ((free_b - reserve) / std::max<std::size_t>(1, copies)) : 0;
        wbytes[r] = std::min(std::max<std::size_t>(est_need, 128ULL << 20), avail_r);
        LDFT_REQUIRE(wbytes[r] >= (32ULL << 20),
                     "gto_rpa_nmr: insufficient VRAM for OS-AB MP2 worker on GPU " << ids[r]);
      });

      team.run([&](int r) {
        if (r > 0) {
          wdevs[r].reset(Device::acquire(wbytes[r]));
          propagate_precision_nmr(dev, *wdevs[r]);
        }
      });

      std::exception_ptr err;
      try {
        team.run([&](int r) {
          Device& d = (r == 0) ? dev : *wdevs[r];
          const double t0 = now_sec();
          auto& ar_r = d.arena();
          ArenaScope sc_r(ar_r);

          int max_ni_r = 1;
          int owned_cnt = 0;
          for (int it = 0; it < static_cast<int>(i_tiles_mg.size()); ++it) {
            if (rank_owns_tile(it, r, nrank)) {
              max_ni_r = std::max(max_ni_r, i_tiles_mg[it].second - i_tiles_mg[it].first);
              ++owned_cnt;
            }
          }
          rout[r].ntiles = owned_cnt;
          if (owned_cnt == 0) {
            rout[r].elapsed = now_sec() - t0;
            return;
          }

          auto up_d = [&](const double* p, std::size_t n) {
            double* q = ar_r.alloc<double>(n);
            if (n) d.upload(q, p, n * sizeof(double));
            return q;
          };
          auto up_i = [&](const std::vector<int>& v) -> int* {
            if (v.empty()) return nullptr;
            int* q = ar_r.alloc<int>(v.size());
            d.upload(q, v.data(), v.size() * sizeof(int));
            return q;
          };

          double* d_eo_a = up_d(eo_a, noc_a);
          double* d_ev_a = up_d(ev_a, nv_a);
          double* d_eo_b = up_d(eo_b, noc_b);
          double* d_ev_b = up_d(ev_b, nv_b);
          int* d_sym_oap = up_i(cl_oa.sym_p);
          int* d_sym_oaq = up_i(cl_oa.sym_q);
          int* d_sym_vap = up_i(cl_va.sym_p);
          int* d_sym_vaq = up_i(cl_va.sym_q);
          int* d_sym_obp = up_i(cl_ob.sym_p);
          int* d_sym_obq = up_i(cl_ob.sym_q);
          int* d_sym_vbp = up_i(cl_vb.sym_p);
          int* d_sym_vbq = up_i(cl_vb.sym_q);
          int* d_anti_oap = need_mag ? up_i(cl_oa.anti_p) : nullptr;
          int* d_anti_oaq = need_mag ? up_i(cl_oa.anti_q) : nullptr;
          int* d_anti_vap = need_mag ? up_i(cl_va.anti_p) : nullptr;
          int* d_anti_vaq = need_mag ? up_i(cl_va.anti_q) : nullptr;
          int* d_anti_obp = need_mag ? up_i(cl_ob.anti_p) : nullptr;
          int* d_anti_obq = need_mag ? up_i(cl_ob.anti_q) : nullptr;
          int* d_anti_vbp = need_mag ? up_i(cl_vb.anti_p) : nullptr;
          int* d_anti_vbq = need_mag ? up_i(cl_vb.anti_q) : nullptr;

          double* d_p0_oo_a = ar_r.alloc_zero<double>(noo_a);
          double* d_p0_vv_a = ar_r.alloc_zero<double>(nvv_a);
          double* d_p0_oo_b = ar_r.alloc_zero<double>(noo_b);
          double* d_p0_vv_b = ar_r.alloc_zero<double>(nvv_b);
          double* d_p1_oo_a = need_mag ? ar_r.alloc_zero<double>(3 * noo_a) : nullptr;
          double* d_p1_vv_a = need_mag ? ar_r.alloc_zero<double>(3 * nvv_a) : nullptr;
          double* d_p1_oo_b = need_mag ? ar_r.alloc_zero<double>(3 * noo_b) : nullptr;
          double* d_p1_vv_b = need_mag ? ar_r.alloc_zero<double>(3 * nvv_b) : nullptr;

          double* d_fhat_oa = need_mag ? up_d(fhat_oa.data(), 3 * noo_a) : nullptr;
          double* d_fhat_va = need_mag ? up_d(fhat_va.data(), 3 * nvv_a) : nullptr;
          double* d_fhat_ob = need_mag ? up_d(fhat_ob.data(), 3 * noo_b) : nullptr;
          double* d_fhat_vb = need_mag ? up_d(fhat_vb.data(), 3 * nvv_b) : nullptr;
          DevCsr d_oa_csr[3], d_va_csr[3], d_ob_csr[3], d_vb_csr[3];
          if (need_mag) {
            for (int x = 0; x < 3; ++x) {
              d_oa_csr[x] = upload_csr(d, csr_oa_row[x]);
              d_va_csr[x] = upload_csr(d, csr_va_col[x]);
              d_ob_csr[x] = upload_csr(d, csr_ob_row[x]);
              d_vb_csr[x] = upload_csr(d, csr_vb_col[x]);
            }
          }

          double* d_b0_a_oc = ar_r.alloc<double>(nbuf_a);
          double* d_b0_b_oc = ar_r.alloc<double>(nbuf_b);
          double* d_gam0_b_oc = ar_r.alloc_zero<double>(nbuf_b);
          {
            ArenaScope sc_up(ar_r);
            double* d_raw = ar_r.alloc<double>(std::max(nbuf_a, nbuf_b));
            d.upload(d_raw, b0_a, bytes_a);
            transpose_pia_to_oc(d, naux, noc_a, nv_a, d_raw, d_b0_a_oc);
            d.upload(d_raw, b0_b, bytes_b);
            transpose_pia_to_oc(d, naux, noc_b, nv_b, d_raw, d_b0_b_oc);
          }

          const i64 it_buf_a = static_cast<i64>(max_ni_r) * naux64 * nva;
          const std::size_t avail0_r = ar_r.capacity() - ar_r.used();
          const std::size_t oz_r =
              ozaki_enabled(d) ? std::min<std::size_t>(avail0_r / 4, 384ULL << 20) : (64ULL << 20);
          const std::size_t it_bytes_a = static_cast<std::size_t>(it_buf_a) * sizeof(double);
          const bool res_mag_r =
              !need_mag ||
              (!force_lowmem && (3ULL * bytes_a + 6ULL * bytes_b + 4ULL * it_bytes_a + oz_r + (64ULL << 20) <= avail0_r));

          double* d_gam0_a_it = ar_r.alloc<double>(it_buf_a);
          double* d_bb1_a_oc = need_mag ? ar_r.alloc<double>((res_mag_r ? 3 : 1) * nbuf_a) : nullptr;
          double* d_bb1_b_oc = need_mag ? ar_r.alloc<double>((res_mag_r ? 3 : 1) * nbuf_b) : nullptr;
          double* d_bgam1_a_it = need_mag ? ar_r.alloc<double>((res_mag_r ? 3 : 1) * it_buf_a) : nullptr;
          double* d_bgam1_b_oc = need_mag ? ar_r.alloc_zero<double>((res_mag_r ? 3 : 1) * nbuf_b) : nullptr;
          if (need_mag && res_mag_r) {
            ArenaScope sc_up(ar_r);
            const i64 nmax = std::max(nbuf_a, nbuf_b);
            double* d_raw = ar_r.alloc<double>(nmax);
            double* d_tmp = ar_r.alloc<double>(nmax);
            for (int x = 0; x < 3; ++x) {
              d.upload(d_raw, b1_a + x * nbuf_a, bytes_a);
              transpose_pia_to_oc(d, naux, noc_a, nv_a, d_raw, d_tmp);
              build_b1_breve_oc(d, naux, noc_a, nv_a, d_b0_a_oc, d_tmp, d_fhat_oa + x * noo_a, d_fhat_va + x * nvv_a,
                                d_bb1_a_oc + x * nbuf_a);
              d.upload(d_raw, b1_b + x * nbuf_b, bytes_b);
              transpose_pia_to_oc(d, naux, noc_b, nv_b, d_raw, d_tmp);
              build_b1_breve_oc(d, naux, noc_b, nv_b, d_b0_b_oc, d_tmp, d_fhat_ob + x * noo_b, d_fhat_vb + x * nvv_b,
                                d_bb1_b_oc + x * nbuf_b);
            }
          }

          const std::size_t avail_r = ar_r.capacity() - ar_r.used();
          std::size_t usable_r = avail_r > oz_r ? (avail_r - oz_r) : (avail_r / 2);
          if (max_tile_mb > 0) usable_r = std::min(usable_r, static_cast<std::size_t>(max_tile_mb) << 20);
          const i64 max_pairs_r = static_cast<i64>(
              usable_r / (static_cast<std::size_t>(n_tile_bufs) * std::max<std::size_t>(pair_bytes, 1)));
          int bj_r = noc_b;
          if (max_tile_mb == -2 && noc_b > 1) {
            bj_r = std::max(cl_ob.max_csize, noc_b / 2);
          } else if (static_cast<i64>(max_ni_r) * noc_b > max_pairs_r) {
            bj_r = static_cast<int>(std::max<i64>(cl_ob.max_csize, max_pairs_r / std::max(1, max_ni_r)));
            bj_r = std::min(noc_b, bj_r);
          }
          const auto j_tiles_r = build_cluster_tiles(cl_ob, bj_r);
          int max_nj_r = 1;
          for (auto [b, e] : j_tiles_r) max_nj_r = std::max(max_nj_r, e - b);
          const i64 tile_elems_r = static_cast<i64>(max_ni_r) * max_nj_r * nva * nvb;
          LDFT_REQUIRE(
              static_cast<std::size_t>(n_tile_bufs) * static_cast<std::size_t>(tile_elems_r) * sizeof(double) <=
                  avail_r,
              "gto_rpa_nmr: insufficient GPU arena on rank " << r << " for multi-GPU mp2_os_ab_nmr_response");

          double* d_g0 = ar_r.alloc<double>(tile_elems_r);
          double* d_t0 = ar_r.alloc<double>(tile_elems_r);
          double* d_g1 = need_mag ? ar_r.alloc<double>(tile_elems_r) : nullptr;
          double* d_t1 = need_mag ? ar_r.alloc<double>(tile_elems_r) : nullptr;

          auto run_worker_pass = [&](int x_only) {
            const bool do_ground = (x_only <= 0);
            const int x_beg = (x_only < 0) ? 0 : x_only;
            const int x_end = (x_only < 0) ? (need_mag ? 3 : 0) : (x_only + 1);
            for (int it = 0; it < static_cast<int>(i_tiles_mg.size()); ++it) {
              if (!rank_owns_tile(it, r, nrank)) continue;
              const int i0 = i_tiles_mg[it].first;
              const int i1 = i_tiles_mg[it].second;
              const int ni = i1 - i0;
              const i64 ioff = static_cast<i64>(i0) * naux64 * nva;
              const std::size_t i_bytes = static_cast<std::size_t>(ni) * naux64 * nva * sizeof(double);
              if (do_ground) d.zero(d_gam0_a_it, i_bytes);
              for (int x = x_beg; x < x_end; ++x) {
                double* bg1_a = res_mag_r ? (d_bgam1_a_it + x * it_buf_a) : d_bgam1_a_it;
                d.zero(bg1_a, i_bytes);
              }
              for (auto [j0, j1] : j_tiles_r) {
                const int nj = j1 - j0;
                const i64 joff = static_cast<i64>(j0) * naux64 * nvb;
                nmr_gemm(d, 'T', 'N', nj * nv_b, ni * nv_a, naux, 1.0, d_b0_b_oc + joff, naux, d_b0_a_oc + ioff, naux,
                         0.0, d_g0, nj * nv_b);
                build_t0_os_ab_tile_2d(d, i0, ni, j0, nj, nv_a, nv_b, c_os, reg_mode, reg_param, d_g0, d_eo_a, d_ev_a,
                                       d_eo_b, d_ev_b, d_t0);
                if (do_ground) {
                  nmr_gemm(d, 'N', 'N', naux, ni * nv_a, nj * nv_b, 1.0, d_b0_b_oc + joff, naux, d_t0, nj * nv_b, 1.0,
                           d_gam0_a_it, naux);
                  nmr_gemm(d, 'N', 'T', naux, nj * nv_b, ni * nv_a, 1.0, d_b0_a_oc + ioff, naux, d_t0, nj * nv_b, 1.0,
                           d_gam0_b_oc + joff, naux);
                  auto launch_p0 = [&](int np, const int* pl, const int* ql, int spin, bool is_v, double* dst) {
                    if (np <= 0) return;
                    mp2_os_ab_p0_cluster_kernel<<<np, 256, 0, d.stream()>>>(
                        np, pl, ql, spin, is_v, i0, ni, j0, nj, noc_a, nv_a, noc_b, nv_b, c_os, reg_mode, reg_param,
                        d_g0, d_eo_a, d_ev_a, d_eo_b, d_ev_b, dst);
                    LDFT_CUDA(gpuGetLastError());
                  };
                  launch_p0(static_cast<int>(cl_va.sym_p.size()), d_sym_vap, d_sym_vaq, 0, true, d_p0_vv_a);
                  launch_p0(static_cast<int>(cl_vb.sym_p.size()), d_sym_vbp, d_sym_vbq, 1, true, d_p0_vv_b);
                  launch_p0(static_cast<int>(cl_oa.sym_p.size()), d_sym_oap, d_sym_oaq, 0, false, d_p0_oo_a);
                  launch_p0(static_cast<int>(cl_ob.sym_p.size()), d_sym_obp, d_sym_obq, 1, false, d_p0_oo_b);
                }
                for (int x = x_beg; x < x_end; ++x) {
                  const double* bb1_a = res_mag_r ? (d_bb1_a_oc + x * nbuf_a) : d_bb1_a_oc;
                  const double* bb1_b = res_mag_r ? (d_bb1_b_oc + x * nbuf_b) : d_bb1_b_oc;
                  double* bgam1_a = res_mag_r ? (d_bgam1_a_it + x * it_buf_a) : d_bgam1_a_it;
                  double* bgam1_b = res_mag_r ? (d_bgam1_b_oc + x * nbuf_b) : d_bgam1_b_oc;
                  nmr_gemm(d, 'N', 'N', naux, ni * nv_a, nj * nv_b, -1.0, bb1_b + joff, naux, d_t0, nj * nv_b, 1.0,
                           bgam1_a, naux);
                  nmr_gemm(d, 'N', 'T', naux, nj * nv_b, ni * nv_a, -1.0, bb1_a + ioff, naux, d_t0, nj * nv_b, 1.0,
                           bgam1_b + joff, naux);
                  nmr_gemm(d, 'T', 'N', nj * nv_b, ni * nv_a, naux, 1.0, d_b0_b_oc + joff, naux, bb1_a + ioff, naux,
                           0.0, d_g1, nj * nv_b);
                  nmr_gemm(d, 'T', 'N', nj * nv_b, ni * nv_a, naux, 1.0, bb1_b + joff, naux, d_b0_a_oc + ioff, naux,
                           1.0, d_g1, nj * nv_b);
                  auto launch_p1 = [&](int np, const int* pl, const int* ql, int spin, bool is_v, double* dst) {
                    if (np <= 0) return;
                    mp2_os_ab_p1_cluster_kernel<<<np, 256, 0, d.stream()>>>(
                        np, pl, ql, spin, is_v, i0, ni, j0, nj, noc_a, nv_a, noc_b, nv_b, c_os, reg_mode, reg_param,
                        d_g0, d_g1, d_eo_a, d_ev_a, d_eo_b, d_ev_b, d_oa_csr[x].off, d_oa_csr[x].idx, d_oa_csr[x].val,
                        d_va_csr[x].off, d_va_csr[x].idx, d_va_csr[x].val, d_ob_csr[x].off, d_ob_csr[x].idx,
                        d_ob_csr[x].val, d_vb_csr[x].off, d_vb_csr[x].idx, d_vb_csr[x].val, dst);
                    LDFT_CUDA(gpuGetLastError());
                  };
                  launch_p1(static_cast<int>(cl_va.anti_p.size()), d_anti_vap, d_anti_vaq, 0, true,
                            d_p1_vv_a + x * nvv_a);
                  launch_p1(static_cast<int>(cl_vb.anti_p.size()), d_anti_vbp, d_anti_vbq, 1, true,
                            d_p1_vv_b + x * nvv_b);
                  launch_p1(static_cast<int>(cl_oa.anti_p.size()), d_anti_oap, d_anti_oaq, 0, false,
                            d_p1_oo_a + x * noo_a);
                  launch_p1(static_cast<int>(cl_ob.anti_p.size()), d_anti_obp, d_anti_obq, 1, false,
                            d_p1_oo_b + x * noo_b);

                  build_t1_os_ab_tile_2d(d, i0, ni, j0, nj, nv_a, nv_b, c_os, reg_mode, reg_param, d_g0, d_g1, d_eo_a,
                                         d_ev_a, d_eo_b, d_ev_b, d_oa_csr[x].off, d_oa_csr[x].idx, d_oa_csr[x].val,
                                         d_va_csr[x].off, d_va_csr[x].idx, d_va_csr[x].val, d_ob_csr[x].off,
                                         d_ob_csr[x].idx, d_ob_csr[x].val, d_vb_csr[x].off, d_vb_csr[x].idx,
                                         d_vb_csr[x].val, d_t1);
                  nmr_gemm(d, 'N', 'N', naux, ni * nv_a, nj * nv_b, +1.0, d_b0_b_oc + joff, naux, d_t1, nj * nv_b, 1.0,
                           bgam1_a, naux);
                  nmr_gemm(d, 'N', 'T', naux, nj * nv_b, ni * nv_a, +1.0, d_b0_a_oc + ioff, naux, d_t1, nj * nv_b, 1.0,
                           bgam1_b + joff, naux);
                }
              }
              if (do_ground) d.download(h_gam0_a_oc.data() + ioff, d_gam0_a_it, i_bytes);
              for (int x = x_beg; x < x_end; ++x) {
                const double* bg1_a = res_mag_r ? (d_bgam1_a_it + x * it_buf_a) : d_bgam1_a_it;
                d.download(h_bgam1_a_oc.data() + x * nbuf_a + ioff, bg1_a, i_bytes);
              }
            }
          };

          if (res_mag_r) {
            run_worker_pass(-1);
            if (need_mag) d.download(rout[r].bgam1_b_oc.data(), d_bgam1_b_oc, 3 * bytes_b);
          } else {
            for (int x = 0; x < 3; ++x) {
              {
                ArenaScope sc_up(ar_r);
                const i64 nmax = std::max(nbuf_a, nbuf_b);
                double* d_raw = ar_r.alloc<double>(nmax);
                double* d_tmp = ar_r.alloc<double>(nmax);
                d.upload(d_raw, b1_a + x * nbuf_a, bytes_a);
                transpose_pia_to_oc(d, naux, noc_a, nv_a, d_raw, d_tmp);
                build_b1_breve_oc(d, naux, noc_a, nv_a, d_b0_a_oc, d_tmp, d_fhat_oa + x * noo_a, d_fhat_va + x * nvv_a,
                                  d_bb1_a_oc);
                d.upload(d_raw, b1_b + x * nbuf_b, bytes_b);
                transpose_pia_to_oc(d, naux, noc_b, nv_b, d_raw, d_tmp);
                build_b1_breve_oc(d, naux, noc_b, nv_b, d_b0_b_oc, d_tmp, d_fhat_ob + x * noo_b, d_fhat_vb + x * nvv_b,
                                  d_bb1_b_oc);
              }
              d.zero(d_bgam1_b_oc, bytes_b);
              run_worker_pass(x);
              d.download(rout[r].bgam1_b_oc.data() + x * nbuf_b, d_bgam1_b_oc, bytes_b);
            }
          }

          d.download(rout[r].p0_oo_a.data(), d_p0_oo_a, static_cast<std::size_t>(noo_a) * sizeof(double));
          d.download(rout[r].p0_vv_a.data(), d_p0_vv_a, static_cast<std::size_t>(nvv_a) * sizeof(double));
          d.download(rout[r].p0_oo_b.data(), d_p0_oo_b, static_cast<std::size_t>(noo_b) * sizeof(double));
          d.download(rout[r].p0_vv_b.data(), d_p0_vv_b, static_cast<std::size_t>(nvv_b) * sizeof(double));
          d.download(rout[r].gam0_b_oc.data(), d_gam0_b_oc, bytes_b);
          if (need_mag) {
            d.download(rout[r].p1_oo_a.data(), d_p1_oo_a, static_cast<std::size_t>(3 * noo_a) * sizeof(double));
            d.download(rout[r].p1_vv_a.data(), d_p1_vv_a, static_cast<std::size_t>(3 * nvv_a) * sizeof(double));
            d.download(rout[r].p1_oo_b.data(), d_p1_oo_b, static_cast<std::size_t>(3 * noo_b) * sizeof(double));
            d.download(rout[r].p1_vv_b.data(), d_p1_vv_b, static_cast<std::size_t>(3 * nvv_b) * sizeof(double));
          }
          d.sync();
          rout[r].elapsed = now_sec() - t0;
        });
      } catch (...) {
        err = std::current_exception();
      }

      team.run([&](int r) {
        if (r > 0 && wdevs[r]) Device::release(wdevs[r].release());
      });
      if (err) std::rethrow_exception(err);

      // Reduce partials across ranks and finalize Ward identity + back-rotation ONCE on root for alpha & beta!
      std::vector<double> h_p0_oo_a(noo_a, 0.0), h_p0_vv_a(nvv_a, 0.0);
      std::vector<double> h_p0_oo_b(noo_b, 0.0), h_p0_vv_b(nvv_b, 0.0), h_gam0_b_oc(nbuf_b, 0.0);
      std::vector<double> h_p1_oo_a(need_mag ? 3 * noo_a : 0, 0.0), h_p1_vv_a(need_mag ? 3 * nvv_a : 0, 0.0);
      std::vector<double> h_p1_oo_b(need_mag ? 3 * noo_b : 0, 0.0), h_p1_vv_b(need_mag ? 3 * nvv_b : 0, 0.0);
      std::vector<double> h_bgam1_b_oc(need_mag ? 3 * nbuf_b : 0, 0.0);
      for (int r = 0; r < nrank; ++r) {
        for (i64 k = 0; k < noo_a; ++k) h_p0_oo_a[k] += rout[r].p0_oo_a[k];
        for (i64 k = 0; k < nvv_a; ++k) h_p0_vv_a[k] += rout[r].p0_vv_a[k];
        for (i64 k = 0; k < noo_b; ++k) h_p0_oo_b[k] += rout[r].p0_oo_b[k];
        for (i64 k = 0; k < nvv_b; ++k) h_p0_vv_b[k] += rout[r].p0_vv_b[k];
        for (i64 k = 0; k < nbuf_b; ++k) h_gam0_b_oc[k] += rout[r].gam0_b_oc[k];
        if (need_mag) {
          for (i64 k = 0; k < 3 * noo_a; ++k) h_p1_oo_a[k] += rout[r].p1_oo_a[k];
          for (i64 k = 0; k < 3 * nvv_a; ++k) h_p1_vv_a[k] += rout[r].p1_vv_a[k];
          for (i64 k = 0; k < 3 * noo_b; ++k) h_p1_oo_b[k] += rout[r].p1_oo_b[k];
          for (i64 k = 0; k < 3 * nvv_b; ++k) h_p1_vv_b[k] += rout[r].p1_vv_b[k];
          for (i64 k = 0; k < 3 * nbuf_b; ++k) h_bgam1_b_oc[k] += rout[r].bgam1_b_oc[k];
        }
      }

      auto finalize_spin = [&](int noc_s, int nv_s, const double* b0_s, const double* b1_s, const double* eo_s,
                               const double* ev_s, const OrbitalClusters& cl_os, const OrbitalClusters& cl_vs,
                               const std::vector<double>& fhat_os, const std::vector<double>& fdeg_os,
                               const std::vector<double>& fhat_vs, const std::vector<double>& fdeg_vs,
                               const std::vector<double>& hp0_oo, const std::vector<double>& hp0_vv,
                               const std::vector<double>& hgam0_oc, const std::vector<double>& hp1_oo,
                               const std::vector<double>& hp1_vv, const std::vector<double>& hbgam1_oc,
                               double* out_p0_oo, double* out_p0_vv, double* out_gam0, double* out_p1_oo,
                               double* out_p1_vv, double* out_gam1) {
        const i64 ns_o = noc_s, ns_v = nv_s, ns_oo = ns_o * ns_o, ns_vv = ns_v * ns_v;
        const i64 ns_buf = naux64 * ns_o * ns_v;
        const std::size_t ns_bytes = static_cast<std::size_t>(ns_buf) * sizeof(double);
        auto& ar_f = dev.arena();
        ArenaScope sc_f(ar_f);
        double* d_eo = ar_f.alloc<double>(ns_o);
        double* d_ev = ar_f.alloc<double>(ns_v);
        int* d_cid_o = ar_f.alloc<int>(ns_o);
        int* d_cid_v = ar_f.alloc<int>(ns_v);
        dev.upload(d_eo, eo_s, static_cast<std::size_t>(ns_o) * sizeof(double));
        dev.upload(d_ev, ev_s, static_cast<std::size_t>(ns_v) * sizeof(double));
        dev.upload(d_cid_o, cl_os.cid.data(), static_cast<std::size_t>(ns_o) * sizeof(int));
        dev.upload(d_cid_v, cl_vs.cid.data(), static_cast<std::size_t>(ns_v) * sizeof(int));
        double* d_p0_oo = ar_f.alloc<double>(ns_oo);
        double* d_p0_vv = ar_f.alloc<double>(ns_vv);
        dev.upload(d_p0_oo, hp0_oo.data(), static_cast<std::size_t>(ns_oo) * sizeof(double));
        dev.upload(d_p0_vv, hp0_vv.data(), static_cast<std::size_t>(ns_vv) * sizeof(double));
        double* d_b0_oc = ar_f.alloc<double>(ns_buf);
        double* d_gam0_oc = ar_f.alloc<double>(ns_buf);
        double* d_tmp = ar_f.alloc<double>(ns_buf);
        dev.upload(d_tmp, b0_s, ns_bytes);
        transpose_pia_to_oc(dev, naux, noc_s, nv_s, d_tmp, d_b0_oc);
        dev.upload(d_gam0_oc, hgam0_oc.data(), ns_bytes);

        apply_ward_p0_oc(dev, naux, noc_s, nv_s, d_b0_oc, d_gam0_oc, d_eo, d_ev, d_cid_o, d_cid_v, d_p0_oo, d_p0_vv);
        dev.download(out_p0_oo, d_p0_oo, static_cast<std::size_t>(ns_oo) * sizeof(double));
        dev.download(out_p0_vv, d_p0_vv, static_cast<std::size_t>(ns_vv) * sizeof(double));
        transpose_oc_to_pia(dev, naux, noc_s, nv_s, d_gam0_oc, d_tmp);
        dev.download(out_gam0, d_tmp, ns_bytes);

        if (need_mag) {
          double* d_p1_oo = ar_f.alloc<double>(3 * ns_oo);
          double* d_p1_vv = ar_f.alloc<double>(3 * ns_vv);
          double* d_fh_o = ar_f.alloc<double>(3 * ns_oo);
          double* d_fd_o = ar_f.alloc<double>(3 * ns_oo);
          double* d_fh_v = ar_f.alloc<double>(3 * ns_vv);
          double* d_fd_v = ar_f.alloc<double>(3 * ns_vv);
          dev.upload(d_p1_oo, hp1_oo.data(), static_cast<std::size_t>(3 * ns_oo) * sizeof(double));
          dev.upload(d_p1_vv, hp1_vv.data(), static_cast<std::size_t>(3 * ns_vv) * sizeof(double));
          dev.upload(d_fh_o, fhat_os.data(), static_cast<std::size_t>(3 * ns_oo) * sizeof(double));
          dev.upload(d_fd_o, fdeg_os.data(), static_cast<std::size_t>(3 * ns_oo) * sizeof(double));
          dev.upload(d_fh_v, fhat_vs.data(), static_cast<std::size_t>(3 * ns_vv) * sizeof(double));
          dev.upload(d_fd_v, fdeg_vs.data(), static_cast<std::size_t>(3 * ns_vv) * sizeof(double));
          double* d_bb1_oc = ar_f.alloc<double>(ns_buf);
          double* d_bgam1_oc = ar_f.alloc<double>(ns_buf);
          for (int x = 0; x < 3; ++x) {
            dev.upload(d_bgam1_oc, b1_s + x * ns_buf, ns_bytes);
            transpose_pia_to_oc(dev, naux, noc_s, nv_s, d_bgam1_oc, d_tmp);
            build_b1_breve_oc(dev, naux, noc_s, nv_s, d_b0_oc, d_tmp, d_fh_o + x * ns_oo, d_fh_v + x * ns_vv,
                              d_bb1_oc);
            dev.upload(d_bgam1_oc, hbgam1_oc.data() + x * ns_buf, ns_bytes);
            apply_ward_p1_oc(dev, naux, noc_s, nv_s, d_b0_oc, d_bb1_oc, d_gam0_oc, d_bgam1_oc, d_eo, d_ev, d_cid_o,
                             d_cid_v, d_p0_oo, d_p0_vv, d_fd_o + x * ns_oo, d_fd_v + x * ns_vv, d_p1_oo + x * ns_oo,
                             d_p1_vv + x * ns_vv);
            rotate_back_from_fhat(dev, naux, noc_s, nv_s, d_gam0_oc, d_p0_oo, d_p0_vv, d_fh_o + x * ns_oo,
                                  d_fh_v + x * ns_vv, d_bgam1_oc, d_p1_oo + x * ns_oo, d_p1_vv + x * ns_vv);
            transpose_oc_to_pia(dev, naux, noc_s, nv_s, d_bgam1_oc, d_tmp);
            dev.download(out_gam1 + x * ns_buf, d_tmp, ns_bytes);
          }
          dev.download(out_p1_oo, d_p1_oo, static_cast<std::size_t>(3 * ns_oo) * sizeof(double));
          dev.download(out_p1_vv, d_p1_vv, static_cast<std::size_t>(3 * ns_vv) * sizeof(double));
        }
      };

      finalize_spin(noc_a, nv_a, b0_a, b1_a, eo_a, ev_a, cl_oa, cl_va, fhat_oa, fdeg_oa, fhat_va, fdeg_va, h_p0_oo_a,
                    h_p0_vv_a, h_gam0_a_oc, h_p1_oo_a, h_p1_vv_a, h_bgam1_a_oc, p0_oo_a, p0_vv_a, gam0_a, p1_oo_a,
                    p1_vv_a, gam1_a);
      finalize_spin(noc_b, nv_b, b0_b, b1_b, eo_b, ev_b, cl_ob, cl_vb, fhat_ob, fdeg_ob, fhat_vb, fdeg_vb, h_p0_oo_b,
                    h_p0_vv_b, h_gam0_b_oc, h_p1_oo_b, h_p1_vv_b, h_bgam1_b_oc, p0_oo_b, p0_vv_b, gam0_b, p1_oo_b,
                    p1_vv_b, gam1_b);

      for (int r = 0; r < dist->size; ++r) {
        if (dist->layout) {
          dist->layout[4 * r + 0] = dist->gpus[r];
          dist->layout[4 * r + 1] = 0;
          dist->layout[4 * r + 2] = (r < nrank) ? rout[r].ntiles : 0;
          dist->layout[4 * r + 3] = static_cast<int>(sizeof(double));
        }
        if (dist->compute) dist->compute[r] = (r < nrank) ? rout[r].elapsed : 0.0;
      }
      return;
    }
  }

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  auto up_vec_d = [&](const double* p, std::size_t n) {
    double* d = ar.alloc<double>(n);
    if (n) dev.upload(d, p, n * sizeof(double));
    return d;
  };
  auto up_vec_i = [&](const std::vector<int>& v) -> int* {
    if (v.empty()) return nullptr;
    int* d = ar.alloc<int>(v.size());
    dev.upload(d, v.data(), v.size() * sizeof(int));
    return d;
  };

  double* d_eo_a = up_vec_d(eo_a, noc_a);
  double* d_ev_a = up_vec_d(ev_a, nv_a);
  double* d_eo_b = up_vec_d(eo_b, noc_b);
  double* d_ev_b = up_vec_d(ev_b, nv_b);
  int* d_cid_oa = up_vec_i(cl_oa.cid);
  int* d_cid_va = up_vec_i(cl_va.cid);
  int* d_cid_ob = up_vec_i(cl_ob.cid);
  int* d_cid_vb = up_vec_i(cl_vb.cid);

  int* d_sym_oap = up_vec_i(cl_oa.sym_p);
  int* d_sym_oaq = up_vec_i(cl_oa.sym_q);
  int* d_sym_vap = up_vec_i(cl_va.sym_p);
  int* d_sym_vaq = up_vec_i(cl_va.sym_q);
  int* d_sym_obp = up_vec_i(cl_ob.sym_p);
  int* d_sym_obq = up_vec_i(cl_ob.sym_q);
  int* d_sym_vbp = up_vec_i(cl_vb.sym_p);
  int* d_sym_vbq = up_vec_i(cl_vb.sym_q);

  int* d_anti_oap = need_mag ? up_vec_i(cl_oa.anti_p) : nullptr;
  int* d_anti_oaq = need_mag ? up_vec_i(cl_oa.anti_q) : nullptr;
  int* d_anti_vap = need_mag ? up_vec_i(cl_va.anti_p) : nullptr;
  int* d_anti_vaq = need_mag ? up_vec_i(cl_va.anti_q) : nullptr;
  int* d_anti_obp = need_mag ? up_vec_i(cl_ob.anti_p) : nullptr;
  int* d_anti_obq = need_mag ? up_vec_i(cl_ob.anti_q) : nullptr;
  int* d_anti_vbp = need_mag ? up_vec_i(cl_vb.anti_p) : nullptr;
  int* d_anti_vbq = need_mag ? up_vec_i(cl_vb.anti_q) : nullptr;

  double* d_p0_oo_a = ar.alloc_zero<double>(noo_a);
  double* d_p0_vv_a = ar.alloc_zero<double>(nvv_a);
  double* d_p0_oo_b = ar.alloc_zero<double>(noo_b);
  double* d_p0_vv_b = ar.alloc_zero<double>(nvv_b);
  double* d_p1_oo_a = need_mag ? ar.alloc_zero<double>(3 * noo_a) : nullptr;
  double* d_p1_vv_a = need_mag ? ar.alloc_zero<double>(3 * nvv_a) : nullptr;
  double* d_p1_oo_b = need_mag ? ar.alloc_zero<double>(3 * noo_b) : nullptr;
  double* d_p1_vv_b = need_mag ? ar.alloc_zero<double>(3 * nvv_b) : nullptr;

  double* d_fhat_oa = need_mag ? up_vec_d(fhat_oa.data(), 3 * noo_a) : nullptr;
  double* d_fdeg_oa = need_mag ? up_vec_d(fdeg_oa.data(), 3 * noo_a) : nullptr;
  double* d_fhat_va = need_mag ? up_vec_d(fhat_va.data(), 3 * nvv_a) : nullptr;
  double* d_fdeg_va = need_mag ? up_vec_d(fdeg_va.data(), 3 * nvv_a) : nullptr;
  double* d_fhat_ob = need_mag ? up_vec_d(fhat_ob.data(), 3 * noo_b) : nullptr;
  double* d_fdeg_ob = need_mag ? up_vec_d(fdeg_ob.data(), 3 * noo_b) : nullptr;
  double* d_fhat_vb = need_mag ? up_vec_d(fhat_vb.data(), 3 * nvv_b) : nullptr;
  double* d_fdeg_vb = need_mag ? up_vec_d(fdeg_vb.data(), 3 * nvv_b) : nullptr;
  DevCsr d_oa_csr[3], d_va_csr[3], d_ob_csr[3], d_vb_csr[3];
  if (need_mag) {
    for (int x = 0; x < 3; ++x) {
      d_oa_csr[x] = upload_csr(dev, csr_oa_row[x]);
      d_va_csr[x] = upload_csr(dev, csr_va_col[x]);
      d_ob_csr[x] = upload_csr(dev, csr_ob_row[x]);
      d_vb_csr[x] = upload_csr(dev, csr_vb_col[x]);
    }
  }

  double* d_b0_a_oc = ar.alloc<double>(nbuf_a);
  double* d_b0_b_oc = ar.alloc<double>(nbuf_b);
  double* d_gam0_a_oc = ar.alloc_zero<double>(nbuf_a);
  double* d_gam0_b_oc = ar.alloc_zero<double>(nbuf_b);
  {
    ArenaScope sc_up(ar);
    double* d_raw = ar.alloc<double>(std::max(nbuf_a, nbuf_b));
    dev.upload(d_raw, b0_a, bytes_a);
    transpose_pia_to_oc(dev, naux, noc_a, nv_a, d_raw, d_b0_a_oc);
    dev.upload(d_raw, b0_b, bytes_b);
    transpose_pia_to_oc(dev, naux, noc_b, nv_b, d_raw, d_b0_b_oc);
  }

  const std::size_t avail0 = ar.capacity() - ar.used();
  const std::size_t ozaki_res =
      ozaki_enabled(dev) ? std::min<std::size_t>(avail0 / 4, 384ULL << 20) : (64ULL << 20);
  const bool resident_mag =
      !need_mag || (!force_lowmem && (6ULL * (bytes_a + bytes_b) + ozaki_res + (64ULL << 20) <= avail0));

  double* d_bb1_a_oc = need_mag ? ar.alloc<double>((resident_mag ? 3 : 1) * nbuf_a) : nullptr;
  double* d_bb1_b_oc = need_mag ? ar.alloc<double>((resident_mag ? 3 : 1) * nbuf_b) : nullptr;
  double* d_bgam1_a_oc = need_mag ? ar.alloc_zero<double>((resident_mag ? 3 : 1) * nbuf_a) : nullptr;
  double* d_bgam1_b_oc = need_mag ? ar.alloc_zero<double>((resident_mag ? 3 : 1) * nbuf_b) : nullptr;
  if (need_mag && resident_mag) {
    ArenaScope sc_up(ar);
    const i64 nmax = std::max(nbuf_a, nbuf_b);
    double* d_raw = ar.alloc<double>(nmax);
    double* d_tmp = ar.alloc<double>(nmax);
    for (int x = 0; x < 3; ++x) {
      dev.upload(d_raw, b1_a + x * nbuf_a, bytes_a);
      transpose_pia_to_oc(dev, naux, noc_a, nv_a, d_raw, d_tmp);
      build_b1_breve_oc(dev, naux, noc_a, nv_a, d_b0_a_oc, d_tmp, d_fhat_oa + x * noo_a, d_fhat_va + x * nvv_a,
                        d_bb1_a_oc + x * nbuf_a);
      dev.upload(d_raw, b1_b + x * nbuf_b, bytes_b);
      transpose_pia_to_oc(dev, naux, noc_b, nv_b, d_raw, d_tmp);
      build_b1_breve_oc(dev, naux, noc_b, nv_b, d_b0_b_oc, d_tmp, d_fhat_ob + x * noo_b, d_fhat_vb + x * nvv_b,
                        d_bb1_b_oc + x * nbuf_b);
    }
  }

  // Choose 2D cluster-aligned tile sizes (bi, bj) for 3 tile buffers (g0, t0, g1/t1)
  const std::size_t avail = ar.capacity() - ar.used();
  int bi = noc_a, bj = noc_b;
  choose_bi_bj(avail, ozaki_res, bi, bj);
  const auto i_tiles = build_cluster_tiles(cl_oa, bi);
  const auto j_tiles = build_cluster_tiles(cl_ob, bj);
  int max_ni = 1, max_nj = 1;
  for (auto [b, e] : i_tiles) max_ni = std::max(max_ni, e - b);
  for (auto [b, e] : j_tiles) max_nj = std::max(max_nj, e - b);
  const i64 tile_elems = static_cast<i64>(max_ni) * max_nj * nva * nvb;
  LDFT_REQUIRE(static_cast<std::size_t>(n_tile_bufs) * static_cast<std::size_t>(tile_elems) * sizeof(double) <= avail,
               "gto_rpa_nmr: insufficient GPU arena for 2D-tiled mp2_os_ab_nmr_response");

  double* d_g0 = ar.alloc<double>(tile_elems);
  double* d_t0 = ar.alloc<double>(tile_elems);
  double* d_g1 = need_mag ? ar.alloc<double>(tile_elems) : nullptr;
  double* d_t1 = need_mag ? ar.alloc<double>(tile_elems) : nullptr;

  auto run_pass = [&](int x_only) {
    const bool do_ground = (x_only <= 0);
    const int x_beg = (x_only < 0) ? 0 : x_only;
    const int x_end = (x_only < 0) ? (need_mag ? 3 : 0) : (x_only + 1);
    for (auto [i0, i1] : i_tiles) {
      const int ni = i1 - i0;
      const i64 ioff = static_cast<i64>(i0) * naux64 * nva;
      for (auto [j0, j1] : j_tiles) {
        const int nj = j1 - j0;
        const i64 joff = static_cast<i64>(j0) * naux64 * nvb;
        // g0_tile[(b + nvb*dj) + (nj*nvb)*(a + nva*di)] = B0_b_j^T @ B0_a_i
        nmr_gemm(dev, 'T', 'N', nj * nv_b, ni * nv_a, naux, 1.0, d_b0_b_oc + joff, naux, d_b0_a_oc + ioff, naux, 0.0,
                 d_g0, nj * nv_b);
        build_t0_os_ab_tile_2d(dev, i0, ni, j0, nj, nv_a, nv_b, c_os, reg_mode, reg_param, d_g0, d_eo_a, d_ev_a,
                               d_eo_b, d_ev_b, d_t0);
        if (do_ground) {
          // gam0_a[:, i0:i1] += B0_b_j @ t0_tile; gam0_b[:, j0:j1] += B0_a_i @ t0_tile^T
          nmr_gemm(dev, 'N', 'N', naux, ni * nv_a, nj * nv_b, 1.0, d_b0_b_oc + joff, naux, d_t0, nj * nv_b, 1.0,
                   d_gam0_a_oc + ioff, naux);
          nmr_gemm(dev, 'N', 'T', naux, nj * nv_b, ni * nv_a, 1.0, d_b0_a_oc + ioff, naux, d_t0, nj * nv_b, 1.0,
                   d_gam0_b_oc + joff, naux);
          auto launch_p0 = [&](int np, const int* pl, const int* ql, int spin, bool is_v, double* dst) {
            if (np <= 0) return;
            mp2_os_ab_p0_cluster_kernel<<<np, 256, 0, dev.stream()>>>(
                np, pl, ql, spin, is_v, i0, ni, j0, nj, noc_a, nv_a, noc_b, nv_b, c_os, reg_mode, reg_param, d_g0,
                d_eo_a, d_ev_a, d_eo_b, d_ev_b, dst);
            LDFT_CUDA(gpuGetLastError());
          };
          launch_p0(static_cast<int>(cl_va.sym_p.size()), d_sym_vap, d_sym_vaq, 0, true, d_p0_vv_a);
          launch_p0(static_cast<int>(cl_vb.sym_p.size()), d_sym_vbp, d_sym_vbq, 1, true, d_p0_vv_b);
          launch_p0(static_cast<int>(cl_oa.sym_p.size()), d_sym_oap, d_sym_oaq, 0, false, d_p0_oo_a);
          launch_p0(static_cast<int>(cl_ob.sym_p.size()), d_sym_obp, d_sym_obq, 1, false, d_p0_oo_b);
        }
        for (int x = x_beg; x < x_end; ++x) {
          const double* bb1_a = resident_mag ? (d_bb1_a_oc + x * nbuf_a) : d_bb1_a_oc;
          const double* bb1_b = resident_mag ? (d_bb1_b_oc + x * nbuf_b) : d_bb1_b_oc;
          double* bgam1_a = resident_mag ? (d_bgam1_a_oc + x * nbuf_a) : d_bgam1_a_oc;
          double* bgam1_b = resident_mag ? (d_bgam1_b_oc + x * nbuf_b) : d_bgam1_b_oc;
          // gam1_a += -bb1_b @ t0; gam1_b += -bb1_a @ t0^T
          nmr_gemm(dev, 'N', 'N', naux, ni * nv_a, nj * nv_b, -1.0, bb1_b + joff, naux, d_t0, nj * nv_b, 1.0,
                   bgam1_a + ioff, naux);
          nmr_gemm(dev, 'N', 'T', naux, nj * nv_b, ni * nv_a, -1.0, bb1_a + ioff, naux, d_t0, nj * nv_b, 1.0,
                   bgam1_b + joff, naux);
          // g1_tile = B0_b_j^T @ Bb1_a_i + Bb1_b_j^T @ B0_a_i
          nmr_gemm(dev, 'T', 'N', nj * nv_b, ni * nv_a, naux, 1.0, d_b0_b_oc + joff, naux, bb1_a + ioff, naux, 0.0,
                   d_g1, nj * nv_b);
          nmr_gemm(dev, 'T', 'N', nj * nv_b, ni * nv_a, naux, 1.0, bb1_b + joff, naux, d_b0_a_oc + ioff, naux, 1.0,
                   d_g1, nj * nv_b);
          auto launch_p1 = [&](int np, const int* pl, const int* ql, int spin, bool is_v, double* dst) {
            if (np <= 0) return;
            mp2_os_ab_p1_cluster_kernel<<<np, 256, 0, dev.stream()>>>(
                np, pl, ql, spin, is_v, i0, ni, j0, nj, noc_a, nv_a, noc_b, nv_b, c_os, reg_mode, reg_param, d_g0,
                d_g1, d_eo_a, d_ev_a, d_eo_b, d_ev_b, d_oa_csr[x].off, d_oa_csr[x].idx, d_oa_csr[x].val,
                d_va_csr[x].off, d_va_csr[x].idx, d_va_csr[x].val, d_ob_csr[x].off, d_ob_csr[x].idx, d_ob_csr[x].val,
                d_vb_csr[x].off, d_vb_csr[x].idx, d_vb_csr[x].val, dst);
            LDFT_CUDA(gpuGetLastError());
          };
          launch_p1(static_cast<int>(cl_va.anti_p.size()), d_anti_vap, d_anti_vaq, 0, true, d_p1_vv_a + x * nvv_a);
          launch_p1(static_cast<int>(cl_vb.anti_p.size()), d_anti_vbp, d_anti_vbq, 1, true, d_p1_vv_b + x * nvv_b);
          launch_p1(static_cast<int>(cl_oa.anti_p.size()), d_anti_oap, d_anti_oaq, 0, false, d_p1_oo_a + x * noo_a);
          launch_p1(static_cast<int>(cl_ob.anti_p.size()), d_anti_obp, d_anti_obq, 1, false, d_p1_oo_b + x * noo_b);

          build_t1_os_ab_tile_2d(dev, i0, ni, j0, nj, nv_a, nv_b, c_os, reg_mode, reg_param, d_g0, d_g1, d_eo_a, d_ev_a,
                                 d_eo_b, d_ev_b, d_oa_csr[x].off, d_oa_csr[x].idx, d_oa_csr[x].val, d_va_csr[x].off,
                                 d_va_csr[x].idx, d_va_csr[x].val, d_ob_csr[x].off, d_ob_csr[x].idx, d_ob_csr[x].val,
                                 d_vb_csr[x].off, d_vb_csr[x].idx, d_vb_csr[x].val, d_t1);
          nmr_gemm(dev, 'N', 'N', naux, ni * nv_a, nj * nv_b, +1.0, d_b0_b_oc + joff, naux, d_t1, nj * nv_b, 1.0,
                   bgam1_a + ioff, naux);
          nmr_gemm(dev, 'N', 'T', naux, nj * nv_b, ni * nv_a, +1.0, d_b0_a_oc + ioff, naux, d_t1, nj * nv_b, 1.0,
                   bgam1_b + joff, naux);
        }
      }
    }
  };

  if (resident_mag) {
    run_pass(-1);
    apply_ward_p0_oc(dev, naux, noc_a, nv_a, d_b0_a_oc, d_gam0_a_oc, d_eo_a, d_ev_a, d_cid_oa, d_cid_va, d_p0_oo_a,
                     d_p0_vv_a);
    apply_ward_p0_oc(dev, naux, noc_b, nv_b, d_b0_b_oc, d_gam0_b_oc, d_eo_b, d_ev_b, d_cid_ob, d_cid_vb, d_p0_oo_b,
                     d_p0_vv_b);
    if (need_mag) {
      for (int x = 0; x < 3; ++x) {
        apply_ward_p1_oc(dev, naux, noc_a, nv_a, d_b0_a_oc, d_bb1_a_oc + x * nbuf_a, d_gam0_a_oc,
                         d_bgam1_a_oc + x * nbuf_a, d_eo_a, d_ev_a, d_cid_oa, d_cid_va, d_p0_oo_a, d_p0_vv_a,
                         d_fdeg_oa + x * noo_a, d_fdeg_va + x * nvv_a, d_p1_oo_a + x * noo_a, d_p1_vv_a + x * nvv_a);
        apply_ward_p1_oc(dev, naux, noc_b, nv_b, d_b0_b_oc, d_bb1_b_oc + x * nbuf_b, d_gam0_b_oc,
                         d_bgam1_b_oc + x * nbuf_b, d_eo_b, d_ev_b, d_cid_ob, d_cid_vb, d_p0_oo_b, d_p0_vv_b,
                         d_fdeg_ob + x * noo_b, d_fdeg_vb + x * nvv_b, d_p1_oo_b + x * noo_b, d_p1_vv_b + x * nvv_b);
        rotate_back_from_fhat(dev, naux, noc_a, nv_a, d_gam0_a_oc, d_p0_oo_a, d_p0_vv_a, d_fhat_oa + x * noo_a,
                              d_fhat_va + x * nvv_a, d_bgam1_a_oc + x * nbuf_a, d_p1_oo_a + x * noo_a,
                              d_p1_vv_a + x * nvv_a);
        rotate_back_from_fhat(dev, naux, noc_b, nv_b, d_gam0_b_oc, d_p0_oo_b, d_p0_vv_b, d_fhat_ob + x * noo_b,
                              d_fhat_vb + x * nvv_b, d_bgam1_b_oc + x * nbuf_b, d_p1_oo_b + x * noo_b,
                              d_p1_vv_b + x * nvv_b);
      }
    }
  } else {
    for (int x = 0; x < 3; ++x) {
      {
        ArenaScope sc_up(ar);
        const i64 nmax = std::max(nbuf_a, nbuf_b);
        double* d_raw = ar.alloc<double>(nmax);
        double* d_tmp = ar.alloc<double>(nmax);
        dev.upload(d_raw, b1_a + x * nbuf_a, bytes_a);
        transpose_pia_to_oc(dev, naux, noc_a, nv_a, d_raw, d_tmp);
        build_b1_breve_oc(dev, naux, noc_a, nv_a, d_b0_a_oc, d_tmp, d_fhat_oa + x * noo_a, d_fhat_va + x * nvv_a,
                          d_bb1_a_oc);
        dev.upload(d_raw, b1_b + x * nbuf_b, bytes_b);
        transpose_pia_to_oc(dev, naux, noc_b, nv_b, d_raw, d_tmp);
        build_b1_breve_oc(dev, naux, noc_b, nv_b, d_b0_b_oc, d_tmp, d_fhat_ob + x * noo_b, d_fhat_vb + x * nvv_b,
                          d_bb1_b_oc);
      }
      dev.zero(d_bgam1_a_oc, bytes_a);
      dev.zero(d_bgam1_b_oc, bytes_b);
      run_pass(x);
      if (x == 0) {
        apply_ward_p0_oc(dev, naux, noc_a, nv_a, d_b0_a_oc, d_gam0_a_oc, d_eo_a, d_ev_a, d_cid_oa, d_cid_va, d_p0_oo_a,
                         d_p0_vv_a);
        apply_ward_p0_oc(dev, naux, noc_b, nv_b, d_b0_b_oc, d_gam0_b_oc, d_eo_b, d_ev_b, d_cid_ob, d_cid_vb, d_p0_oo_b,
                         d_p0_vv_b);
      }
      apply_ward_p1_oc(dev, naux, noc_a, nv_a, d_b0_a_oc, d_bb1_a_oc, d_gam0_a_oc, d_bgam1_a_oc, d_eo_a, d_ev_a,
                       d_cid_oa, d_cid_va, d_p0_oo_a, d_p0_vv_a, d_fdeg_oa + x * noo_a, d_fdeg_va + x * nvv_a,
                       d_p1_oo_a + x * noo_a, d_p1_vv_a + x * nvv_a);
      apply_ward_p1_oc(dev, naux, noc_b, nv_b, d_b0_b_oc, d_bb1_b_oc, d_gam0_b_oc, d_bgam1_b_oc, d_eo_b, d_ev_b,
                       d_cid_ob, d_cid_vb, d_p0_oo_b, d_p0_vv_b, d_fdeg_ob + x * noo_b, d_fdeg_vb + x * nvv_b,
                       d_p1_oo_b + x * noo_b, d_p1_vv_b + x * nvv_b);
      rotate_back_from_fhat(dev, naux, noc_a, nv_a, d_gam0_a_oc, d_p0_oo_a, d_p0_vv_a, d_fhat_oa + x * noo_a,
                            d_fhat_va + x * nvv_a, d_bgam1_a_oc, d_p1_oo_a + x * noo_a, d_p1_vv_a + x * nvv_a);
      rotate_back_from_fhat(dev, naux, noc_b, nv_b, d_gam0_b_oc, d_p0_oo_b, d_p0_vv_b, d_fhat_ob + x * noo_b,
                            d_fhat_vb + x * nvv_b, d_bgam1_b_oc, d_p1_oo_b + x * noo_b, d_p1_vv_b + x * nvv_b);
      ArenaScope sc_dn(ar);
      double* d_out = ar.alloc<double>(std::max(nbuf_a, nbuf_b));
      transpose_oc_to_pia(dev, naux, noc_a, nv_a, d_bgam1_a_oc, d_out);
      dev.download(gam1_a + x * nbuf_a, d_out, bytes_a);
      transpose_oc_to_pia(dev, naux, noc_b, nv_b, d_bgam1_b_oc, d_out);
      dev.download(gam1_b + x * nbuf_b, d_out, bytes_b);
    }
  }

  dev.download(p0_oo_a, d_p0_oo_a, static_cast<std::size_t>(noo_a) * sizeof(double));
  dev.download(p0_vv_a, d_p0_vv_a, static_cast<std::size_t>(nvv_a) * sizeof(double));
  dev.download(p0_oo_b, d_p0_oo_b, static_cast<std::size_t>(noo_b) * sizeof(double));
  dev.download(p0_vv_b, d_p0_vv_b, static_cast<std::size_t>(nvv_b) * sizeof(double));
  if (need_mag) {
    dev.download(p1_oo_a, d_p1_oo_a, static_cast<std::size_t>(3 * noo_a) * sizeof(double));
    dev.download(p1_vv_a, d_p1_vv_a, static_cast<std::size_t>(3 * nvv_a) * sizeof(double));
    dev.download(p1_oo_b, d_p1_oo_b, static_cast<std::size_t>(3 * noo_b) * sizeof(double));
    dev.download(p1_vv_b, d_p1_vv_b, static_cast<std::size_t>(3 * nvv_b) * sizeof(double));
  }
  {
    ArenaScope sc_dn(ar);
    double* d_out = ar.alloc<double>(std::max(nbuf_a, nbuf_b));
    transpose_oc_to_pia(dev, naux, noc_a, nv_a, d_gam0_a_oc, d_out);
    dev.download(gam0_a, d_out, bytes_a);
    transpose_oc_to_pia(dev, naux, noc_b, nv_b, d_gam0_b_oc, d_out);
    dev.download(gam0_b, d_out, bytes_b);
    if (need_mag && resident_mag) {
      for (int x = 0; x < 3; ++x) {
        transpose_oc_to_pia(dev, naux, noc_a, nv_a, d_bgam1_a_oc + x * nbuf_a, d_out);
        dev.download(gam1_a + x * nbuf_a, d_out, bytes_a);
        transpose_oc_to_pia(dev, naux, noc_b, nv_b, d_bgam1_b_oc + x * nbuf_b, d_out);
        dev.download(gam1_b + x * nbuf_b, d_out, bytes_b);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Exchange-ring (LR-AC-SOSEX / LR-AXK) Piece 2 GPU kernels & Daleckii-Krein
// ---------------------------------------------------------------------------

inline void transpose_pair_pia_to_ipa_signed(Device& dev, int naux, int noc, int nv, const double* src0,
                                             const double* src1, double sign1, double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  const i64 two_npv = 2 * npv;
  const i64 tot = npv * noc64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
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

// Compute covariant F1 action on pair (d_ar, d_ai) in PIA layout (naux, noc, nv):
//   d_out_r = -(ar_pa @ fvv^T) + (foo^T @ ar_i)
//   d_out_i = -(ai_pa @ fvv^T) + (foo^T @ ai_i)
// Exact for both antisymmetric and general non-antisymmetric f1_oo / f1_vv (incl. noc == 1 or nv == 1).
// Requires d_ipa_in and d_ipa_out scratch of size 2 * naux * noc * nv.
inline void apply_covariant_f1_pair(Device& dev, int naux, int noc, int nv, const double* d_ar, const double* d_ai,
                                    const double* d_foo, const double* d_fvv, double* d_ipa_in, double* d_ipa_out,
                                    double* d_out_r, double* d_out_i) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  // Virtual part: in col-major, d_fvv[r, c] = f1_vv[c, r], so d_fvv^T[a, c] = f1_vv[a, c].
  // (-1.0 * d_fvv^T @ A_cm)[a, pi] = -sum_c f1_vv[a, c] * A[p, i, c] = -(A_pa @ f1_vv^T)[p, i, a].
  nmr_gemm(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, -1.0, d_fvv, nv, d_ar, nv, 0.0, d_out_r, nv);
  nmr_gemm(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, -1.0, d_fvv, nv, d_ai, nv, 0.0, d_out_i, nv);
  // Occupied part: d_ipa_in is col-major (2*naux*nv, noc);
  // (d_ipa_in @ M_foo^T)[row, i] = sum_k d_ipa_in[row, k] * f1_oo[k, i] = (f1_oo^T @ A)[i].
  if (noc > 0) {
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_ar, d_ai, d_ipa_in);
    nmr_gemm(dev, 'N', 'T', static_cast<int>(2 * naux64 * nv64), noc, noc, 1.0, d_ipa_in,
             static_cast<int>(2 * naux64 * nv64), d_foo, noc, 0.0, d_ipa_out, static_cast<int>(2 * naux64 * nv64));
    add_pair_ipa_to_pia(dev, naux, noc, nv, d_ipa_out, d_out_r, d_out_i);
  }
}

// Swap virtual indices a <-> b in a 2D tile matrix of shape (nj*nv, nk*nv) col-major:
//   dst[(b + nv*dj) + (nj*nv)*(a + nv*dk)] = src[(a + nv*dj) + (nj*nv)*(b + nv*dk)]
inline void swap_ab_tile_2d(Device& dev, int nk, int nj, int nv, const double* src, double* dst) {
  const i64 nv64 = nv, nj64 = nj, nk64 = nk;
  const i64 njv = nj64 * nv64;
  const i64 tot = nk64 * nj64 * nv64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 r = idx % njv;
    const i64 c = idx / njv;
    const i64 b = r % nv64;
    const i64 dj = r / nv64;
    const i64 a = c % nv64;
    const i64 dk = c / nv64;
    dst[idx] = src[(a + nv64 * dj) + njv * (b + nv64 * dk)];
  });
}

// Deterministic block-per-pair kernel for near-degenerate pairs (p < q) in 2nd Daleckii-Krein derivative dWc1_t:
//   dWc1_t[p, q] = sum_{r in act_r} dm_dd2(lam[p], lam[r], lam[q]) * (Pi1t[p, r] * Zt[r, q] + Zt[p, r] * Pi1t[r, q]).
// Prunes identically zero nullspace pairs via exact upper bound (|Pi1t|@|Zt| + |Zt|@|Pi1t|)[p, q] <= 1e-28
// (matching CPU tenxc_nmr.py) and iterates r only over non-nullspace modes act_r (lam > 1e-14 or |Zt| row > 1e-28).
__global__ LDFT_HIP_BOUNDS(256) void xring_dd2_near_kernel(
    int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list, int naux, int n_act_r,
    const int* __restrict__ act_r, int xring_kind, const double* __restrict__ lam, const double* __restrict__ pi1t,
    const double* __restrict__ zt, const double* __restrict__ bnd, double* __restrict__ dwc1_t) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 n = naux;
  if (bnd[p + static_cast<i64>(q) * n] + bnd[q + static_cast<i64>(p) * n] <= 1.0e-28) return;
  const double lp = lam[p];
  const double lq = lam[q];
  double acc = 0.0;
  for (int k = threadIdx.x; k < n_act_r; k += blockDim.x) {
    const int r = act_r[k];
    const double w2 = dm_dd2(xring_kind, lp, lam[r], lq);
    acc += w2 * (pi1t[p + static_cast<i64>(r) * n] * zt[r + static_cast<i64>(q) * n] +
                 zt[p + static_cast<i64>(r) * n] * pi1t[r + static_cast<i64>(q) * n]);
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double v = smem[0];
    dwc1_t[p + static_cast<i64>(q) * n] = v;
    dwc1_t[q + static_cast<i64>(p) * n] = -v;
  }
}

// Compute implicit exchange-ring adjoints dWc0 (symmetric) and dWc1[0..2] (col-major antisymmetric) from
// eigendecomposition Pi0 = U diag(lam) U^T and total symmetric Z0_tot, adding them directly onto d_wc0 and d_wc1!
inline void xring_add_implicit_dwc(Device& dev, int naux, int xring_kind, bool need_mag, const double* h_lam,
                                   const double* d_lam, const double* d_u, const double* d_z0, const double* d_pi1_cm,
                                   double* d_wc0, double* d_wc1_cm) {
  const i64 n = naux;
  const i64 nn = n * n;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_tmp = ar.alloc<double>(nn);
  double* d_zt = ar.alloc<double>(nn);
  double* d_dwc0_t = ar.alloc<double>(nn);
  double* d_out = ar.alloc<double>(nn);

  // Zt = U^T @ Z0 @ U (symmetric)
  nmr_gemm(dev, 'T', 'N', naux, naux, naux, 1.0, d_u, naux, d_z0, naux, 0.0, d_tmp, naux);
  nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 0.0, d_zt, naux);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n;
    const i64 q = idx / n;
    const double z_sym = 0.5 * (d_zt[p + q * n] + d_zt[q + p * n]);
    d_dwc0_t[idx] = dm_dd1(xring_kind, d_lam[p], d_lam[q]) * z_sym;
  });
  // dWc0 = U @ dWc0_t @ U^T -> add to d_wc0
  nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_u, naux, d_dwc0_t, naux, 0.0, d_tmp, naux);
  nmr_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 0.0, d_out, naux);
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n;
    const i64 q = idx / n;
    d_wc0[idx] += 0.5 * (d_out[p + q * n] + d_out[q + p * n]);
  });

  if (!need_mag) return;

  // Compute |Zt| and per-row max |Zt[r, :]| once to prune the huge lam <= 1e-14 LR nullspace!
  // On the LR nullspace, both Zt[r, :] == 0 and Pi1t[r, :] == 0; on a B0 rank-deficiency nullspace,
  // Zt[r, :] == 0 so both null-null (p, q) pairs and null r-indices vanish identically.
  double* d_abs_zt = ar.alloc<double>(nn);
  double* d_row_max = ar.alloc<double>(naux);
  parallel_for(dev, nn, [=] __device__(i64 idx) { d_abs_zt[idx] = fabs(d_zt[idx]); });
  parallel_for(dev, n, [=] __device__(i64 p) {
    double mx = 0.0;
    for (i64 q = 0; q < n; ++q) {
      const double v = d_abs_zt[p + q * n];
      if (v > mx) mx = v;
    }
    d_row_max[p] = mx;
  });
  std::vector<double> h_zrow(naux, 0.0), h_p1row(naux, 0.0);
  dev.download(h_zrow.data(), d_row_max, static_cast<std::size_t>(naux) * sizeof(double));

  std::vector<int> act_r;
  act_r.reserve(naux);
  for (int r = 0; r < naux; ++r) {
    if (h_lam[r] > 1.0e-14 || h_zrow[r] > 1.0e-28) act_r.push_back(r);
  }
  int* d_act_r = nullptr;
  if (!act_r.empty()) {
    d_act_r = ar.alloc<int>(act_r.size());
    dev.upload(d_act_r, act_r.data(), act_r.size() * sizeof(int));
  }

  double* d_pi1t = ar.alloc<double>(nn);
  double* d_amat = ar.alloc<double>(nn);
  double* d_t1 = ar.alloc<double>(nn);
  double* d_t2 = ar.alloc<double>(nn);
  double* d_dwc1_t = ar.alloc<double>(nn);

  std::vector<int> active_pq, near_p, near_q;
  active_pq.reserve(naux);
  for (int x = 0; x < 3; ++x) {
    const double* pi1x = d_pi1_cm + static_cast<i64>(x) * nn;
    double* wc1x = d_wc1_cm + static_cast<i64>(x) * nn;
    // Pi1t = U^T @ Pi1 @ U (col-major antisymmetric)
    nmr_gemm(dev, 'T', 'N', naux, naux, naux, 1.0, d_u, naux, pi1x, naux, 0.0, d_tmp, naux);
    nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 0.0, d_pi1t, naux);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n;
      const i64 q = idx / n;
      const double a = 0.5 * (d_pi1t[p + q * n] - d_pi1t[q + p * n]);
      d_amat[idx] = dm_dd1(xring_kind, d_lam[p], d_lam[q]) * a;
    });
    // Ensure d_pi1t is strictly antisymmetric
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n;
      const i64 q = idx / n;
      d_tmp[idx] = 0.5 * (d_pi1t[p + q * n] - d_pi1t[q + p * n]);
    });
    dev.copy(d_pi1t, d_tmp, static_cast<std::size_t>(nn) * sizeof(double));

    // Separated pairs via exact 2-GEMM reduction:
    //   M_sep = (A_mat @ Zt + (A_mat @ Zt)^T) + (dWc0_t @ Pi1t + (dWc0_t @ Pi1t)^T)
    //   dWc1_t[p, q] = M_sep[p, q] / (lam[p] - lam[q])
    nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_amat, naux, d_zt, naux, 0.0, d_t1, naux);
    nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_dwc0_t, naux, d_pi1t, naux, 0.0, d_t2, naux);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n;
      const i64 q = idx / n;
      const double lp = d_lam[p], lq = d_lam[q];
      const double m = (lp < lq) ? lp : lq;
      const double thr = 1.0e-2 * (m > 1.0 ? m : 1.0);
      if (fabs(lp - lq) > thr) {
        const double num = (d_t1[p + q * n] + d_t1[q + p * n]) + (d_t2[p + q * n] + d_t2[q + p * n]);
        d_dwc1_t[idx] = num / (lp - lq);
      } else {
        d_dwc1_t[idx] = 0.0;
      }
    });

    if (!act_r.empty()) {
      // Reuse dead d_amat as |Pi1t| and dead d_t1 as upper bound |Pi1t| @ |Zt| (exact match to tenxc_nmr.py!).
      parallel_for(dev, nn, [=] __device__(i64 idx) { d_amat[idx] = fabs(d_pi1t[idx]); });
      nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_amat, naux, d_abs_zt, naux, 0.0, d_t1, naux);
      parallel_for(dev, n, [=] __device__(i64 p) {
        double mx = 0.0;
        for (i64 q = 0; q < n; ++q) {
          const double v = d_amat[p + q * n];
          if (v > mx) mx = v;
        }
        d_row_max[p] = mx;
      });
      dev.download(h_p1row.data(), d_row_max, static_cast<std::size_t>(naux) * sizeof(double));

      // Keep only non-nullspace candidate indices (eliminates O(N_null^2) host loop and kernel launches!).
      active_pq.clear();
      for (int p = 0; p < naux; ++p) {
        if (h_lam[p] > 1.0e-14 || h_zrow[p] > 1.0e-28 || h_p1row[p] > 1.0e-28) active_pq.push_back(p);
      }
      near_p.clear();
      near_q.clear();
      const int na = static_cast<int>(active_pq.size());
      for (int ii = 0; ii < na; ++ii) {
        const int p = active_pq[ii];
        const bool p_null = (h_lam[p] <= 1.0e-14 && h_zrow[p] <= 1.0e-28);
        for (int jj = ii + 1; jj < na; ++jj) {
          const int q = active_pq[jj];
          if (p_null && h_lam[q] <= 1.0e-14 && h_zrow[q] <= 1.0e-28) continue;
          const double m = std::min(h_lam[p], h_lam[q]);
          const double thr = 1.0e-2 * (m > 1.0 ? m : 1.0);
          if (std::fabs(h_lam[p] - h_lam[q]) <= thr) {
            near_p.push_back(p);
            near_q.push_back(q);
          }
        }
      }
      if (!near_p.empty()) {
        ArenaScope sc_near(ar);
        int* d_near_p = ar.alloc<int>(near_p.size());
        int* d_near_q = ar.alloc<int>(near_q.size());
        dev.upload(d_near_p, near_p.data(), near_p.size() * sizeof(int));
        dev.upload(d_near_q, near_q.data(), near_q.size() * sizeof(int));
        xring_dd2_near_kernel<<<static_cast<int>(near_p.size()), 256, 0, dev.stream()>>>(
            static_cast<int>(near_p.size()), d_near_p, d_near_q, naux, static_cast<int>(act_r.size()), d_act_r,
            xring_kind, d_lam, d_pi1t, d_zt, d_t1, d_dwc1_t);
        LDFT_CUDA(gpuGetLastError());
      }
    }

    // dWc1 = U @ dWc1_t @ U^T -> add to wc1x
    nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_u, naux, d_dwc1_t, naux, 0.0, d_tmp, naux);
    nmr_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_u, naux, 0.0, d_out, naux);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n;
      const i64 q = idx / n;
      wc1x[idx] += 0.5 * (d_out[p + q * n] - d_out[q + p * n]);
    });
  }
}

// Compute Piece 2 explicit contributions + Z0_spin for ONE spin channel at ONE frequency w!
// Inputs:
//   d_b0_pia, d_b1_pia[3], d_b0_oc, d_b1_oc[3], d_xr, d_xi, d_d1r[3], d_d1i[3]
//   d_ma0_cached (optional full noc*nv x noc*nv swapped A0 tile; nullptr => compute on the fly in tiles)
//   d_ma1_cached (optional 3 * (noc*nv)^2 swapped A1 tiles; nullptr => compute on the fly in tiles)
//   d_lm (naux x rm col-major low-rank factor of Delta M0 = L_m L_m^T, rm >= 0), d_dm0 (naux x naux symmetric)
// Accumulates into: d_z0_tot (naux x naux), d_p0_oo, d_p0_vv, d_gam0_pia, d_p1_oo, d_p1_vv, d_gam1_pia.
inline void xring_p2_freq_accumulate_spin(
    Device& dev, int naux, int noc, int nv, double spin_factor, double w, double scale, bool need_mag, int max_tile_mb,
    int rm, const double* d_lm, const double* d_dm0, const double* d_eo, const double* d_ev, const double* d_f1_oo,
    const double* d_f1_vv, const double* d_b0_pia, const double* d_b1_pia, const double* d_b0_oc, const double* d_b1_oc,
    const double* d_xr, const double* d_xi, const double* d_d1r, const double* d_d1i, const double* d_ma0_cached,
    const double* d_ma1_cached, double* d_z0_tot, double* d_p0_oo, double* d_p0_vv, double* d_gam0_pia, double* d_p1_oo,
    double* d_p1_vv, double* d_gam1_pia) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = naux64 * nov;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const i64 nn = naux64 * naux64;
  const double w2 = w * w;

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  // Allocate outputs that persist across sub-phases FIRST so transient tile/C0/T0 buffers free immediately after Phase 1.
  double* d_k0_r = (rm > 0) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_k0_i = (rm > 0) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_tk1_oc = (need_mag && rm > 0) ? ar.alloc_zero<double>(3 * static_cast<i64>(rm) * nov) : nullptr;
  double* d_gam1_bare_oc = (need_mag && rm > 0) ? ar.alloc_zero<double>(3 * nbuf) : nullptr;

  {
    ArenaScope sc_p1(ar);
    // Build C0_oc = (2 * g_r) * B0_oc (col-major naux x nov in OC order: p + naux*(a + nv*i))
    double* d_c0_oc = ar.alloc<double>(nbuf);
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 r = idx / naux64;
      const i64 a = r % nv64;
      const i64 i = r / nv64;
      const double d = d_ev[a] - d_eo[i];
      const double chi1 = 2.0 * d / (d * d + w2);
      d_c0_oc[idx] = d_b0_oc[idx] * chi1;
    });

    double* d_tc0_oc = (rm > 0) ? ar.alloc<double>(static_cast<i64>(rm) * nov) : nullptr;
    if (rm > 0) {
      nmr_gemm(dev, 'T', 'N', rm, static_cast<int>(nov), naux, 1.0, d_lm, naux, d_c0_oc, naux, 0.0, d_tc0_oc, rm);
    }

    double* d_t0_oc = ar.alloc_zero<double>(nbuf);
    double* d_gam0_bare_oc = (rm > 0) ? ar.alloc_zero<double>(nbuf) : nullptr;
    double* d_tc1_oc = (need_mag && rm > 0) ? ar.alloc<double>(3 * static_cast<i64>(rm) * nov) : nullptr;

    if (need_mag && rm > 0) {
      // C1_pia[x] = (2*g_r) * B1_pia[x] - 2 * (g_r * d1_r[x] - g_i * d1_i[x]), transpose -> 1-buf C1_oc -> tc1[x]
      ArenaScope sc_c1(ar);
      double* d_c1_pia = ar.alloc<double>(nbuf);
      double* d_c1_oc = ar.alloc<double>(nbuf);
      for (int x = 0; x < 3; ++x) {
        const double* b1x = d_b1_pia + x * nbuf;
        const double* d1rx = d_d1r + x * nbuf;
        const double* d1ix = d_d1i + x * nbuf;
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double d = d_ev[a] - d_eo[i];
          const double den = d * d + w2;
          const double gr = d / den;
          const double gi = w / den;
          d_c1_pia[idx] = (2.0 * gr) * b1x[idx] - 2.0 * (gr * d1rx[idx] - gi * d1ix[idx]);
        });
        transpose_pia_to_oc(dev, naux, noc, nv, d_c1_pia, d_c1_oc);
        nmr_gemm(dev, 'T', 'N', rm, static_cast<int>(nov), naux, 1.0, d_lm, naux, d_c1_oc, naux, 0.0,
                 d_tc1_oc + x * static_cast<i64>(rm) * nov, rm);
      }
    }

    // Decide tile sizes (bk, bj) over occupied indices [0, noc)
    const bool have_ma0 = (d_ma0_cached != nullptr);
    const bool have_ma1 = (d_ma1_cached != nullptr);
    int bk = noc, bj = noc;
    if (!have_ma0) {
      const std::size_t avail = ar.capacity() - ar.used();
      const std::size_t oz_res = ozaki_enabled(dev) ? std::min<std::size_t>(avail / 4, 256ULL << 20) : (32ULL << 20);
      std::size_t usable = avail > oz_res ? (avail - oz_res) : (avail / 2);
      if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);
      const i64 nbufs = (rm > 0 && need_mag) ? 4 : (rm > 0 ? 3 : 2);
      const std::size_t pair_bytes = static_cast<std::size_t>(nv64 * nv64) * sizeof(double);
      const i64 max_pairs =
          static_cast<i64>(usable / (static_cast<std::size_t>(nbufs) * std::max<std::size_t>(pair_bytes, 1)));
      if (max_tile_mb == -1 && noc > 1) {
        bk = std::max(1, noc / 2);
        bj = noc;
      } else if (max_tile_mb == -2 && noc > 1) {
        bk = 1;
        bj = std::max(1, noc / 2);
      } else if (noc64 * noc64 > max_pairs) {
        const i64 bk_fit = max_pairs / std::max(1, noc);
        if (bk_fit >= 1) {
          bk = static_cast<int>(std::min<i64>(noc, bk_fit));
          bj = noc;
        } else {
          bk = 1;
          bj = static_cast<int>(std::max<i64>(1, std::min<i64>(noc, max_pairs)));
        }
      }
    } else if (rm > 0) {
      bk = noc;
      bj = noc;
    }

    {
      ArenaScope sc_tile(ar);
      const i64 tile_elems = static_cast<i64>(bk) * bj * nv64 * nv64;
      double* d_tmp = ar.alloc<double>(tile_elems);
      double* d_ma0 = have_ma0 ? nullptr : ar.alloc<double>(tile_elems);
      double* d_mw0 = (rm > 0) ? ar.alloc<double>(tile_elems) : nullptr;
      double* d_mw1_or_a1 = (rm > 0 && need_mag) ? ar.alloc<double>(tile_elems) : nullptr;

      for (int k0 = 0; k0 < noc; k0 += bk) {
        const int nk = std::min(bk, noc - k0);
        const i64 koff = static_cast<i64>(k0) * naux64 * nv64;
        const i64 koff_r = static_cast<i64>(k0) * rm * nv64;
        for (int j0 = 0; j0 < noc; j0 += bj) {
          const int nj = std::min(bj, noc - j0);
          const i64 joff = static_cast<i64>(j0) * naux64 * nv64;
          const i64 joff_r = static_cast<i64>(j0) * rm * nv64;

          const double* ma0_ptr = d_ma0_cached;
          if (!have_ma0) {
            nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, naux, 1.0, d_b0_oc + joff, naux, d_b0_oc + koff, naux, 0.0, d_tmp,
                     nj * nv);
            swap_ab_tile_2d(dev, nk, nj, nv, d_tmp, d_ma0);
            ma0_ptr = d_ma0;
          }
          // T0_oc[:, k0:k1] += C0_oc_j @ M_A0_tile
          nmr_gemm(dev, 'N', 'N', naux, nk * nv, nj * nv, 1.0, d_c0_oc + joff, naux, ma0_ptr, nj * nv, 1.0,
                   d_t0_oc + koff, naux);

          if (rm > 0) {
            nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, rm, 1.0, d_tc0_oc + joff_r, rm, d_tc0_oc + koff_r, rm, 0.0, d_tmp,
                     nj * nv);
            swap_ab_tile_2d(dev, nk, nj, nv, d_tmp, d_mw0);
            // Gam0_bare_oc[:, k0:k1] += B0_oc_j @ M_W0_tile
            nmr_gemm(dev, 'N', 'N', naux, nk * nv, nj * nv, 1.0, d_b0_oc + joff, naux, d_mw0, nj * nv, 1.0,
                     d_gam0_bare_oc + koff, naux);

            if (need_mag) {
              for (int x = 0; x < 3; ++x) {
                const double* b1x = d_b1_oc + x * nbuf;
                const double* tc1x = d_tc1_oc + x * static_cast<i64>(rm) * nov;
                double* tk1x = d_tk1_oc + x * static_cast<i64>(rm) * nov;
                double* g1bx = d_gam1_bare_oc + x * nbuf;

                nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, rm, 1.0, tc1x + joff_r, rm, d_tc0_oc + koff_r, rm, 0.0, d_tmp,
                         nj * nv);
                nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, rm, 1.0, d_tc0_oc + joff_r, rm, tc1x + koff_r, rm, 1.0, d_tmp,
                         nj * nv);
                swap_ab_tile_2d(dev, nk, nj, nv, d_tmp, d_mw1_or_a1);

                nmr_gemm(dev, 'N', 'N', naux, nk * nv, nj * nv, +1.0, d_b0_oc + joff, naux, d_mw1_or_a1, nj * nv, 1.0,
                         g1bx + koff, naux);
                nmr_gemm(dev, 'N', 'N', naux, nk * nv, nj * nv, -1.0, b1x + joff, naux, d_mw0, nj * nv, 1.0,
                         g1bx + koff, naux);

                const double* ma1_ptr = have_ma1 ? (d_ma1_cached + static_cast<i64>(x) * nov * nov) : d_mw1_or_a1;
                if (!have_ma1) {
                  nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, naux, 1.0, b1x + joff, naux, d_b0_oc + koff, naux, 0.0,
                           d_tmp, nj * nv);
                  nmr_gemm(dev, 'T', 'N', nj * nv, nk * nv, naux, 1.0, d_b0_oc + joff, naux, b1x + koff, naux, 1.0,
                           d_tmp, nj * nv);
                  swap_ab_tile_2d(dev, nk, nj, nv, d_tmp, d_mw1_or_a1);
                }

                nmr_gemm(dev, 'N', 'N', rm, nk * nv, nj * nv, +1.0, d_tc0_oc + joff_r, rm, ma1_ptr, nj * nv, 1.0,
                         tk1x + koff_r, rm);
                nmr_gemm(dev, 'N', 'N', rm, nk * nv, nj * nv, -1.0, tc1x + joff_r, rm, ma0_ptr, nj * nv, 1.0,
                         tk1x + koff_r, rm);
              }
            }
          }
        }
      }
    }

    // Z0_tot += -spin_factor * sym(C0_oc @ T0_oc^T)
    {
      ArenaScope sc_z(ar);
      double* d_ztmp = ar.alloc<double>(nn);
      nmr_gemm(dev, 'N', 'T', naux, naux, static_cast<int>(nov), -spin_factor, d_c0_oc, naux, d_t0_oc, naux, 0.0,
               d_ztmp, naux);
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 q = idx / naux64;
        d_z0_tot[idx] += 0.5 * (d_ztmp[p + q * naux64] + d_ztmp[q + p * naux64]);
      });
    }

    if (rm <= 0) return;

    // Compute K0_oc = dM0 @ T0_oc (reuse d_c0_oc), transpose K0_oc -> d_t0_oc (PIA) and Gam0_bare_oc -> d_c0_oc (PIA)
    nmr_gemm(dev, 'N', 'N', naux, static_cast<int>(nov), naux, 1.0, d_dm0, naux, d_t0_oc, naux, 0.0, d_c0_oc, naux);
    transpose_oc_to_pia(dev, naux, noc, nv, d_c0_oc, d_t0_oc);
    transpose_oc_to_pia(dev, naux, noc, nv, d_gam0_bare_oc, d_c0_oc);
    const double pref = -spin_factor * scale;
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 i = (idx / nv64) % noc64;
      const double d = d_ev[a] - d_eo[i];
      const double den = d * d + w2;
      const double gr = d / den;
      const double gi = w / den;
      const double k0v = d_t0_oc[idx];
      d_k0_r[idx] = k0v * gr;
      d_k0_i[idx] = k0v * gi;
      d_gam0_pia[idx] += pref * (d_c0_oc[idx] + (2.0 * gr) * k0v);
    });
  }  // Releases d_c0_oc, d_tc0_oc, d_t0_oc, d_gam0_bare_oc, d_tc1_oc before Phase 2!

  // Explicit P0_vv and P0_oo from K0 (uses only 2 IPA buffers instead of 4!)
  double* d_ipa1 = ar.alloc<double>(2 * nbuf);
  double* d_ipa2 = ar.alloc<double>(2 * nbuf);
  double* d_tvv = ar.alloc<double>(nvv);
  double* d_too = ar.alloc<double>(noo);
  {
    nmr_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), +1.0, d_k0_r, nv, d_xr, nv, 0.0, d_tvv, nv);
    nmr_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), -1.0, d_k0_i, nv, d_xi, nv, 1.0, d_tvv, nv);
    accum_sym_row(dev, nv, +4.0 * spin_factor * scale, d_tvv, d_p0_vv);

    transpose_pair_pia_to_ipa_signed(dev, naux, noc, nv, d_k0_r, d_k0_i, -1.0, d_ipa1);
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_xr, d_xi, d_ipa2);
    nmr_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
             static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, noc);
    accum_sym_row(dev, noc, -4.0 * spin_factor * scale, d_too, d_p0_oo);
  }

  if (!need_mag) return;

  // Explicit 1st-order magnetic response per direction x = 0, 1, 2 (compact 4-buf reuse!)
  double* d_buf1 = ar.alloc<double>(nbuf);  // k1_oc -> g1b_pia -> x1_r
  double* d_buf2 = ar.alloc<double>(nbuf);  // k1_pia  -> x1_i
  double* d_buf3 = ar.alloc<double>(nbuf);  // dk0_r   -> xk1_r
  double* d_buf4 = ar.alloc<double>(nbuf);  // dk0_i   -> xk1_i

  for (int x = 0; x < 3; ++x) {
    const double* tk1x = d_tk1_oc + x * static_cast<i64>(rm) * nov;
    const double* g1bx_oc = d_gam1_bare_oc + x * nbuf;
    const double* b1x_pia = d_b1_pia + x * nbuf;
    const double* d1rx = d_d1r + x * nbuf;
    const double* d1ix = d_d1i + x * nbuf;
    double* gam1x = d_gam1_pia + x * nbuf;

    // K1_oc = L_m @ tildeK1[x] -> d_buf1, transpose to d_buf2 (k1_pia); transpose g1bx_oc -> d_buf1 (g1b_pia)
    nmr_gemm(dev, 'N', 'N', naux, static_cast<int>(nov), rm, 1.0, d_lm, naux, tk1x, rm, 0.0, d_buf1, naux);
    transpose_oc_to_pia(dev, naux, noc, nv, d_buf1, d_buf2);
    transpose_oc_to_pia(dev, naux, noc, nv, g1bx_oc, d_buf1);

    // dk0_r (d_buf3), dk0_i (d_buf4) = D^(1) (k0_r, k0_i)
    apply_covariant_f1_pair(dev, naux, noc, nv, d_k0_r, d_k0_i, d_f1_oo + x * noo, d_f1_vv + x * nvv, d_ipa1, d_ipa2,
                            d_buf3, d_buf4);

    const double pref = -spin_factor * scale;
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 i = (idx / nv64) % noc64;
      const double d = d_ev[a] - d_eo[i];
      const double den = d * d + w2;
      const double gr = d / den;
      const double gi = w / den;
      const double g1bv = d_buf1[idx];
      const double k1v = d_buf2[idx];
      const double dkr = d_buf3[idx], dki = d_buf4[idx];
      const double chi1_k0 = -2.0 * (gr * dkr - gi * dki);
      gam1x[idx] += pref * (g1bv + (2.0 * gr) * k1v + chi1_k0);

      const double ur = b1x_pia[idx] - d1rx[idx];
      const double ui_d = d1ix[idx];
      d_buf1[idx] = gr * ur + gi * ui_d;   // x1_r
      d_buf2[idx] = gi * ur - gr * ui_d;   // x1_i

      const double ukr = k1v - dkr;
      d_buf3[idx] = gr * ukr + gi * dki;   // xk1_r
      d_buf4[idx] = gi * ukr - gr * dki;   // xk1_i
    });

    // tv1 = (K0_r_cm @ X1_r_cm^T - K0_i_cm @ X1_i_cm^T) - (XK1_r_cm @ X_r_cm^T - XK1_i_cm @ X_i_cm^T)
    nmr_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), +1.0, d_k0_r, nv, d_buf1, nv, 0.0, d_tvv, nv);
    nmr_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), -1.0, d_k0_i, nv, d_buf2, nv, 1.0, d_tvv, nv);
    nmr_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), -1.0, d_buf3, nv, d_xr, nv, 1.0, d_tvv, nv);
    nmr_gemm(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), +1.0, d_buf4, nv, d_xi, nv, 1.0, d_tvv, nv);
    accum_antisym_row(dev, nv, +2.0 * spin_factor * scale, d_tvv, d_p1_vv + x * nvv);

    // to1 = (X1_r_o @ K0_r_o^T - X1_i_o @ K0_i_o^T) - (X_r_o @ XK1_r_o^T - X_i_o @ XK1_i_o^T)
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_buf1, d_buf2, d_ipa1);
    transpose_pair_pia_to_ipa_signed(dev, naux, noc, nv, d_k0_r, d_k0_i, -1.0, d_ipa2);
    nmr_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(2 * naux64 * nv64), +1.0, d_ipa1,
             static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, noc);
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_xr, d_xi, d_ipa1);
    transpose_pair_pia_to_ipa_signed(dev, naux, noc, nv, d_buf3, d_buf4, -1.0, d_ipa2);
    nmr_gemm(dev, 'T', 'N', noc, noc, static_cast<int>(2 * naux64 * nv64), -1.0, d_ipa1,
             static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 1.0, d_too, noc);
    accum_antisym_row(dev, noc, -2.0 * spin_factor * scale, d_too, d_p1_oo + x * noo);
  }
}

// ---------------------------------------------------------------------------
// Unified 1-or-2 spin channel dRPA / AC-SOSEX P2 / AXK P2 engine (single GPU)
// ---------------------------------------------------------------------------

struct SpinChanArgs {
  int noc = 0;
  int nv = 0;
  const double* b0 = nullptr;
  const double* b1 = nullptr;
  const double* eo = nullptr;
  const double* ev = nullptr;
  const double* f1_oo = nullptr;
  const double* f1_vv = nullptr;
  double* p0_oo = nullptr;
  double* p0_vv = nullptr;
  double* gam0 = nullptr;
  double* p1_oo = nullptr;
  double* p1_vv = nullptr;
  double* gam1 = nullptr;
  bool active() const { return noc > 0 && nv > 0; }
};

// Memory-bounded ib-tiled dRPA path (cluster-aligned occupied tiles + exact Occupied Ward Identity).
// Supports nspin = 1 or 2, complex_rpa_mode = 0 or 1, need_mag = true or false (xring_kind == 0).
void drpa_nmr_response_tiled_single_gpu(Device& dev, int naux, int nspin, const SpinChanArgs* ch, double spin_factor,
                                        const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                                        bool need_mag, int max_tile_mb) {
  const i64 naux64 = naux;
  const i64 nn = naux64 * naux64;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  struct TiledSpin {
    bool act = false;
    int noc = 0, nv = 0;
    bool sorted = true;
    std::vector<int> perm_o;
    std::vector<double> eo_s, b0_s, b1_s, f1_oo_s;
    OrbitalClusters cl_o;
    std::vector<double> fhat_oo, fdeg_oo;
    std::vector<double> bb1;   // (3, naux, noc, nv) in sorted eo order
    std::vector<double> gam0;  // (naux, noc, nv)
    std::vector<double> bgam1; // (3, naux, noc, nv)
    std::vector<std::pair<int, int>> tiles;
    int max_ni = 1;
    double* d_eo = nullptr;
    double* d_ev = nullptr;
    double* d_fdeg_oo = nullptr;
    double* d_f1_vv = nullptr;
    double* d_p0_oo = nullptr;
    double* d_p0_vv = nullptr;
    double* d_p1_oo = nullptr;
    double* d_p1_vv = nullptr;
  };

  TiledSpin ts[2];
  int max_ni_nv = 1;
  int max_noc = 1, max_nv = 1;
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ch[sp].active()) continue;
    auto& t = ts[sp];
    t.act = true;
    t.noc = ch[sp].noc;
    t.nv = ch[sp].nv;
    max_noc = std::max(max_noc, t.noc);
    max_nv = std::max(max_nv, t.nv);
    const std::size_t nbuf = static_cast<std::size_t>(naux) * t.noc * t.nv;
    const std::size_t noo = static_cast<std::size_t>(t.noc) * t.noc;
    const std::size_t nvv = static_cast<std::size_t>(t.nv) * t.nv;

    t.sorted = is_sorted_asc(ch[sp].eo, t.noc);
    if (t.sorted) {
      t.eo_s.assign(ch[sp].eo, ch[sp].eo + t.noc);
    } else {
      t.perm_o = argsort_asc(ch[sp].eo, t.noc);
      t.eo_s.resize(t.noc);
      for (int i = 0; i < t.noc; ++i) t.eo_s[i] = ch[sp].eo[t.perm_o[i]];
      std::vector<int> id_v(t.nv);
      std::iota(id_v.begin(), id_v.end(), 0);
      t.b0_s.resize(nbuf);
      permute_b_pia(ch[sp].b0, t.b0_s.data(), naux, t.noc, t.nv, t.perm_o, id_v, false);
      if (need_mag) {
        t.b1_s.resize(3 * nbuf);
        t.f1_oo_s.resize(3 * noo);
        for (int x = 0; x < 3; ++x) {
          permute_b_pia(ch[sp].b1 + x * nbuf, t.b1_s.data() + x * nbuf, naux, t.noc, t.nv, t.perm_o, id_v, false);
          permute_mat_2d(ch[sp].f1_oo + x * noo, t.f1_oo_s.data() + x * noo, t.noc, t.perm_o, false);
        }
      }
    }
    const double* b0_use = t.sorted ? ch[sp].b0 : t.b0_s.data();
    const double* b1_use = t.sorted ? ch[sp].b1 : t.b1_s.data();
    const double* f1_oo_use = t.sorted ? ch[sp].f1_oo : t.f1_oo_s.data();

    t.cl_o = build_clusters(t.eo_s.data(), t.noc, kTauF);
    t.gam0.assign(nbuf, 0.0);

    if (need_mag) {
      DegCsrHost dummy_c[3], dummy_r[3];
      split_f1_by_clusters(t.eo_s.data(), t.noc, t.cl_o, f1_oo_use, t.fhat_oo, t.fdeg_oo, dummy_c, dummy_r);
      t.bb1.resize(3 * nbuf);
      t.bgam1.assign(3 * nbuf, 0.0);
      // Stream over p-slices on GPU: bb1[x, p, i, a] = b1[x, p, i, a] - sum_k fhat_oo[x, i, k] * b0[p, k, a]
      ArenaScope sc_rot(ar);
      double* d_fh = ar.alloc<double>(3 * noo);
      dev.upload(d_fh, t.fhat_oo.data(), 3 * noo * sizeof(double));
      const int bp = std::max(1, std::min(naux, static_cast<int>((8ULL << 20) / std::max<i64>(1, static_cast<i64>(t.noc) * t.nv))));
      double* d_s0 = ar.alloc<double>(static_cast<i64>(bp) * t.noc * t.nv);
      double* d_s1 = ar.alloc<double>(static_cast<i64>(bp) * t.noc * t.nv);
      for (int p0 = 0; p0 < naux; p0 += bp) {
        const int np = std::min(bp, naux - p0);
        const std::size_t off = static_cast<std::size_t>(p0) * t.noc * t.nv;
        const std::size_t sz = static_cast<std::size_t>(np) * t.noc * t.nv;
        dev.upload(d_s0, b0_use + off, sz * sizeof(double));
        for (int x = 0; x < 3; ++x) {
          dev.upload(d_s1, b1_use + x * nbuf + off, sz * sizeof(double));
          // For each p in [0, np): s1_p (nv x noc col-major) -= s0_p @ fhat_oo[x]^T (symmetric!)
          if (t.noc > 1) {
            gemm_batched(dev, 'N', 'N', t.nv, t.noc, t.noc, -1.0, d_s0, t.nv, static_cast<i64>(t.nv) * t.noc,
                         d_fh + x * noo, t.noc, 0, 1.0, d_s1, t.nv, static_cast<i64>(t.nv) * t.noc, np);
          }
          dev.download(t.bb1.data() + x * nbuf + off, d_s1, sz * sizeof(double));
        }
      }
    }

    t.d_eo = ar.alloc<double>(t.noc);
    t.d_ev = ar.alloc<double>(t.nv);
    dev.upload(t.d_eo, t.eo_s.data(), static_cast<std::size_t>(t.noc) * sizeof(double));
    dev.upload(t.d_ev, ch[sp].ev, static_cast<std::size_t>(t.nv) * sizeof(double));
    t.d_p0_oo = ar.alloc_zero<double>(noo);
    t.d_p0_vv = ar.alloc_zero<double>(nvv);
    if (need_mag) {
      t.d_fdeg_oo = ar.alloc<double>(3 * noo);
      t.d_f1_vv = ar.alloc<double>(3 * nvv);
      dev.upload(t.d_fdeg_oo, t.fdeg_oo.data(), 3 * noo * sizeof(double));
      dev.upload(t.d_f1_vv, ch[sp].f1_vv, 3 * nvv * sizeof(double));
      t.d_p1_oo = ar.alloc_zero<double>(3 * noo);
      t.d_p1_vv = ar.alloc_zero<double>(3 * nvv);
    }
  }

  // Allocate shared naux x naux matrices
  double* d_pi0 = ar.alloc<double>(nn);
  double* d_m0 = ar.alloc<double>(nn);
  double* d_wc0 = ar.alloc<double>(nn);
  double* d_work = ar.alloc<double>(nn);
  double* d_pi1_cm = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_wc1_cm = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_tmpp = need_mag ? ar.alloc<double>(nn) : nullptr;
  double* d_tmpp2 = need_mag ? ar.alloc<double>(nn) : nullptr;

  // Choose tile width bi per active spin so 12 * naux * bi * nv fits comfortably
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t oz_res = ozaki_enabled(dev) ? std::min<std::size_t>(avail / 4, 256ULL << 20) : (48ULL << 20);
  std::size_t usable = avail > oz_res ? (avail - oz_res) : (avail / 2);
  if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);
  const std::size_t n_tile_arrs = need_mag ? 14 : 6;
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ts[sp].act) continue;
    auto& t = ts[sp];
    const std::size_t row_bytes = n_tile_arrs * static_cast<std::size_t>(naux) * t.nv * sizeof(double);
    int bi = static_cast<int>(std::max<std::size_t>(t.cl_o.max_csize, usable / std::max<std::size_t>(row_bytes, 1)));
    bi = std::min(t.noc, bi);
    if (max_tile_mb == -1 && t.noc > 1) bi = std::max(t.cl_o.max_csize, t.noc / 2);
    if (max_tile_mb == -2 && t.noc > 1) bi = t.cl_o.max_csize;
    t.tiles = build_cluster_tiles(t.cl_o, bi);
    t.max_ni = 1;
    for (auto [b, e] : t.tiles) t.max_ni = std::max(t.max_ni, e - b);
    max_ni_nv = std::max(max_ni_nv, t.max_ni * t.nv);
  }

  const i64 tbuf_max = naux64 * max_ni_nv;
  double* d_tb0 = ar.alloc<double>(tbuf_max);
  double* d_txr = ar.alloc<double>(tbuf_max);
  double* d_txi = ar.alloc<double>(tbuf_max);
  double* d_tchi = ar.alloc<double>(tbuf_max);
  double* d_tyr = ar.alloc<double>(tbuf_max);
  double* d_tyi = ar.alloc<double>(tbuf_max);
  double* d_tg0 = ar.alloc<double>(tbuf_max);
  double* d_tb1 = need_mag ? ar.alloc<double>(tbuf_max) : nullptr;
  double* d_td1r = need_mag ? ar.alloc<double>(tbuf_max) : nullptr;
  double* d_td1i = need_mag ? ar.alloc<double>(tbuf_max) : nullptr;
  double* d_tchi1 = need_mag ? ar.alloc<double>(tbuf_max) : nullptr;
  double* d_tpsi1 = need_mag ? ar.alloc<double>(tbuf_max) : nullptr;
  double* d_twb1 = need_mag ? ar.alloc<double>(tbuf_max) : nullptr;
  double* d_twc1b0 = need_mag ? ar.alloc<double>(tbuf_max) : nullptr;
  double* d_tipa1 = ar.alloc<double>(2 * tbuf_max);
  double* d_tipa2 = ar.alloc<double>(2 * tbuf_max);
  double* d_fdeg_tile = need_mag ? ar.alloc<double>(static_cast<i64>(max_noc) * max_noc) : nullptr;
  double* d_tvv = ar.alloc<double>(static_cast<i64>(max_nv) * max_nv);
  double* d_too = ar.alloc<double>(static_cast<i64>(max_noc) * max_noc);

  std::vector<double> h_tile_buf(static_cast<std::size_t>(tbuf_max));
  std::vector<double> h_tile_out(static_cast<std::size_t>(tbuf_max));

  auto pack_tile_from_host = [&](const double* src_pia, int noc, int nv, int i0, int ni, double* dst_dev) {
    const std::size_t stride_src = static_cast<std::size_t>(noc) * nv;
    const std::size_t stride_dst = static_cast<std::size_t>(ni) * nv;
    const std::size_t off_i = static_cast<std::size_t>(i0) * nv;
    for (int p = 0; p < naux; ++p) {
      std::memcpy(h_tile_buf.data() + p * stride_dst, src_pia + p * stride_src + off_i, stride_dst * sizeof(double));
    }
    dev.upload(dst_dev, h_tile_buf.data(), static_cast<std::size_t>(naux) * stride_dst * sizeof(double));
  };

  auto add_tile_to_host = [&](const double* src_dev, int noc, int nv, int i0, int ni, double* dst_pia) {
    const std::size_t stride_dst = static_cast<std::size_t>(noc) * nv;
    const std::size_t stride_src = static_cast<std::size_t>(ni) * nv;
    const std::size_t off_i = static_cast<std::size_t>(i0) * nv;
    dev.download(h_tile_out.data(), src_dev, static_cast<std::size_t>(naux) * stride_src * sizeof(double));
    for (int p = 0; p < naux; ++p) {
      double* dp = dst_pia + p * stride_dst + off_i;
      const double* sp = h_tile_out.data() + p * stride_src;
      for (std::size_t k = 0; k < stride_src; ++k) dp[k] += sp[k];
    }
  };

  auto extract_fdeg_tile = [&](const double* fdeg_full, int noc, int i0, int ni) {
    std::vector<double> sub(static_cast<std::size_t>(ni) * ni);
    for (int r = 0; r < ni; ++r) {
      std::memcpy(sub.data() + static_cast<std::size_t>(r) * ni,
                  fdeg_full + static_cast<std::size_t>(i0 + r) * noc + i0, static_cast<std::size_t>(ni) * sizeof(double));
    }
    dev.upload(d_fdeg_tile, sub.data(), sub.size() * sizeof(double));
  };

  auto accum_too_into_block = [&](int noc, int i0, int ni, double alpha, bool antisym, const double* t_cm,
                                  double* dst_full) {
    const i64 noc64 = noc, ni64 = ni;
    parallel_for(dev, ni64 * ni64, [=] __device__(i64 idx) {
      const i64 col = idx % ni64;
      const i64 row = idx / ni64;
      const i64 gidx = (i0 + col) + (i0 + row) * noc64;
      if (antisym) dst_full[gidx] += alpha * (t_cm[row + col * ni64] - t_cm[col + row * ni64]);
      else dst_full[gidx] += (0.5 * alpha) * (t_cm[row + col * ni64] + t_cm[col + row * ni64]);
    });
  };

  for (int m = 0; m < nomega; ++m) {
    const double w = omegas[m];
    const double w2 = w * w;
    const double scale = weights[m] / kTwoPi;
    dev.zero(d_pi0, static_cast<std::size_t>(nn) * sizeof(double));
    if (need_mag) dev.zero(d_pi1_cm, static_cast<std::size_t>(3 * nn) * sizeof(double));

    // Pass 1: accumulate Pi0 and Pi1[0..2] over all active spins & tiles
    for (int sp = 0; sp < nspin; ++sp) {
      if (!ts[sp].act) continue;
      auto& t = ts[sp];
      const double* b0_host = t.sorted ? ch[sp].b0 : t.b0_s.data();
      const i64 nv64 = t.nv;
      const i64 nvv = nv64 * nv64;
      const i64 noo = static_cast<i64>(t.noc) * t.noc;
      const std::size_t nbuf_full = static_cast<std::size_t>(naux) * t.noc * t.nv;
      for (auto [i0, i1] : t.tiles) {
        const int ni = i1 - i0;
        const i64 ni64 = ni;
        const i64 nov_t = ni64 * nv64;
        const i64 nbuf_t = naux64 * nov_t;
        pack_tile_from_host(b0_host, t.noc, t.nv, i0, ni, d_tb0);
        const double* d_eo_t = t.d_eo + i0;
        const double* d_ev_t = t.d_ev;
        parallel_for(dev, nbuf_t, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % ni64;
          const double d = d_ev_t[a] - d_eo_t[i];
          const double inv = 1.0 / (d * d + w2);
          const double gr = d * inv;
          const double gi = w * inv;
          const double b = d_tb0[idx];
          d_txr[idx] = b * gr;
          d_txi[idx] = b * gi;
          d_tchi[idx] = b * (2.0 * spin_factor * gr);
        });
        nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov_t), 1.0, d_tb0, static_cast<int>(nov_t), d_tchi,
                 static_cast<int>(nov_t), 1.0, d_pi0, naux);
        if (need_mag) {
          for (int x = 0; x < 3; ++x) {
            pack_tile_from_host(t.bb1.data() + x * nbuf_full, t.noc, t.nv, i0, ni, d_tb1);
            extract_fdeg_tile(t.fdeg_oo.data() + x * noo, t.noc, i0, ni);
            apply_covariant_f1_pair(dev, naux, ni, t.nv, d_txr, d_txi, d_fdeg_tile, t.d_f1_vv + x * nvv, d_tipa1,
                                    d_tipa2, d_td1r, d_td1i);
            parallel_for(dev, nbuf_t, [=] __device__(i64 idx) {
              const i64 a = idx % nv64;
              const i64 i = (idx / nv64) % ni64;
              const double d = d_ev_t[a] - d_eo_t[i];
              const double inv = 1.0 / (d * d + w2);
              const double gr = d * inv;
              const double gi = w * inv;
              const double dr = d_td1r[idx], di = d_td1i[idx];
              d_tchi1[idx] = -2.0 * spin_factor * (gr * dr - gi * di);
              d_tpsi1[idx] = gi * dr + gr * di;
            });
            double* pi1x = d_pi1_cm + x * nn;
            if (complex_rpa_mode == 0) {
              nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov_t), 1.0, d_tchi, static_cast<int>(nov_t), d_tb1,
                       static_cast<int>(nov_t), 0.0, d_tmpp, naux);
              nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov_t), 1.0, d_tb0, static_cast<int>(nov_t), d_tchi1,
                       static_cast<int>(nov_t), 0.0, d_tmpp2, naux);
              parallel_for(dev, nn, [=] __device__(i64 idx) {
                const i64 p = idx % naux64;
                const i64 q = idx / naux64;
                pi1x[idx] += (d_tmpp[p + q * naux64] - d_tmpp[q + p * naux64]) +
                             0.5 * (d_tmpp2[p + q * naux64] - d_tmpp2[q + p * naux64]);
              });
            } else {
              nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov_t), 1.0, d_tb1, static_cast<int>(nov_t), d_txi,
                       static_cast<int>(nov_t), 0.0, d_tmpp, naux);
              nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov_t), 1.0, d_tb0, static_cast<int>(nov_t), d_tpsi1,
                       static_cast<int>(nov_t), 0.0, d_tmpp2, naux);
              parallel_for(dev, nn, [=] __device__(i64 idx) {
                const i64 p = idx % naux64;
                const i64 q = idx / naux64;
                pi1x[idx] += (2.0 * spin_factor) * (d_tmpp[p + q * naux64] - d_tmpp[q + p * naux64]) +
                             spin_factor * (d_tmpp2[p + q * naux64] - d_tmpp2[q + p * naux64]);
              });
            }
          }
        }
      }
    }

    // Invert (I + Pi0) -> M0, Wc0; form Wc1 = -M0 @ Pi1 @ M0
    invert_spd_and_wc0(dev, naux, d_pi0, d_work, d_m0, d_wc0);
    if (need_mag) {
      for (int x = 0; x < 3; ++x) {
        const double* pi1x = d_pi1_cm + x * nn;
        double* wc1x = d_wc1_cm + x * nn;
        nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_m0, naux, pi1x, naux, 0.0, d_tmpp, naux);
        nmr_gemm(dev, 'N', 'N', naux, naux, naux, -1.0, d_tmpp, naux, d_m0, naux, 0.0, wc1x, naux);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 q = idx / naux64;
          d_tmpp2[idx] = 0.5 * (wc1x[p + q * naux64] - wc1x[q + p * naux64]);
        });
        dev.copy(wc1x, d_tmpp2, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }

    // Pass 2: accumulate Gam0, Gam1, P0_vv, P1_vv, and intra-tile P0_oo, P1_oo
    for (int sp = 0; sp < nspin; ++sp) {
      if (!ts[sp].act) continue;
      auto& t = ts[sp];
      const double* b0_host = t.sorted ? ch[sp].b0 : t.b0_s.data();
      const i64 nv64 = t.nv;
      const i64 nvv = nv64 * nv64;
      const i64 noo = static_cast<i64>(t.noc) * t.noc;
      const std::size_t nbuf_full = static_cast<std::size_t>(naux) * t.noc * t.nv;
      for (auto [i0, i1] : t.tiles) {
        const int ni = i1 - i0;
        const i64 ni64 = ni;
        const i64 nov_t = ni64 * nv64;
        const i64 nbuf_t = naux64 * nov_t;
        pack_tile_from_host(b0_host, t.noc, t.nv, i0, ni, d_tb0);
        const double* d_eo_t = t.d_eo + i0;
        const double* d_ev_t = t.d_ev;
        parallel_for(dev, nbuf_t, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % ni64;
          const double d = d_ev_t[a] - d_eo_t[i];
          const double inv = 1.0 / (d * d + w2);
          const double b = d_tb0[idx];
          d_txr[idx] = b * (d * inv);
          d_txi[idx] = b * (w * inv);
        });
        // Ground-state Gam0_tile = scale * chi0 * (Wc0 @ B0_tile)
        nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_tb0, static_cast<int>(nov_t), d_wc0, naux,
                 0.0, d_tg0, static_cast<int>(nov_t));
        parallel_for(dev, nbuf_t, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % ni64;
          const double d = d_ev_t[a] - d_eo_t[i];
          d_tg0[idx] *= scale * (2.0 * spin_factor * d / (d * d + w2));
        });
        add_tile_to_host(d_tg0, t.noc, t.nv, i0, ni, t.gam0.data());

        // Y = Wc0 @ X
        nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_txr, static_cast<int>(nov_t), d_wc0, naux,
                 0.0, d_tyr, static_cast<int>(nov_t));
        nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_txi, static_cast<int>(nov_t), d_wc0, naux,
                 0.0, d_tyi, static_cast<int>(nov_t));
        // P0_vv
        nmr_gemm(dev, 'N', 'T', t.nv, t.nv, static_cast<int>(naux64 * ni64), +1.0, d_tyr, t.nv, d_txr, t.nv, 0.0, d_tvv,
                 t.nv);
        nmr_gemm(dev, 'N', 'T', t.nv, t.nv, static_cast<int>(naux64 * ni64), -1.0, d_tyi, t.nv, d_txi, t.nv, 1.0, d_tvv,
                 t.nv);
        accum_sym_row(dev, t.nv, -2.0 * spin_factor * scale, d_tvv, t.d_p0_vv);
        // Intra-tile P0_oo[i0:i1, i0:i1]
        transpose_pair_pia_to_ipa_signed(dev, naux, ni, t.nv, d_txr, d_txi, -1.0, d_tipa1);
        transpose_pair_pia_to_ipa(dev, naux, ni, t.nv, d_tyr, d_tyi, d_tipa2);
        nmr_gemm(dev, 'T', 'N', ni, ni, static_cast<int>(2 * naux64 * nv64), 1.0, d_tipa1,
                 static_cast<int>(2 * naux64 * nv64), d_tipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, ni);
        accum_too_into_block(t.noc, i0, ni, +2.0 * spin_factor * scale, false, d_too, t.d_p0_oo);

        if (need_mag) {
          for (int x = 0; x < 3; ++x) {
            const double* wc1x = d_wc1_cm + x * nn;
            pack_tile_from_host(t.bb1.data() + x * nbuf_full, t.noc, t.nv, i0, ni, d_tb1);
            extract_fdeg_tile(t.fdeg_oo.data() + x * noo, t.noc, i0, ni);
            apply_covariant_f1_pair(dev, naux, ni, t.nv, d_txr, d_txi, d_fdeg_tile, t.d_f1_vv + x * nvv, d_tipa1,
                                    d_tipa2, d_td1r, d_td1i);
            parallel_for(dev, nbuf_t, [=] __device__(i64 idx) {
              const i64 a = idx % nv64;
              const i64 i = (idx / nv64) % ni64;
              const double d = d_ev_t[a] - d_eo_t[i];
              const double inv = 1.0 / (d * d + w2);
              const double gr = d * inv;
              const double gi = w * inv;
              const double dr = d_td1r[idx], di = d_td1i[idx];
              d_tchi1[idx] = -2.0 * spin_factor * (gr * dr - gi * di);
              d_tpsi1[idx] = gi * dr + gr * di;
            });
            // wb1 = Wc0 @ B1, wc1b0 = Wc1 @ B0 (= d_tb0 @ Wc1_cm^T), wchi1 = Wc0 @ chi1_b0
            nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_tb1, static_cast<int>(nov_t), d_wc0,
                     naux, 0.0, d_twb1, static_cast<int>(nov_t));
            nmr_gemm(dev, 'N', 'T', static_cast<int>(nov_t), naux, naux, 1.0, d_tb0, static_cast<int>(nov_t), wc1x,
                     naux, 0.0, d_twc1b0, static_cast<int>(nov_t));
            nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_tchi1, static_cast<int>(nov_t), d_wc0,
                     naux, 0.0, d_tchi, static_cast<int>(nov_t));

            if (complex_rpa_mode == 0) {
              parallel_for(dev, nbuf_t, [=] __device__(i64 idx) {
                const i64 a = idx % nv64;
                const i64 i = (idx / nv64) % ni64;
                const double d = d_ev_t[a] - d_eo_t[i];
                const double inv = 1.0 / (d * d + w2);
                const double gr = d * inv;
                const double gi = w * inv;
                const double chi0 = 2.0 * spin_factor * gr;
                d_tg0[idx] = scale * ((d_twb1[idx] - d_twc1b0[idx]) * chi0 + d_tchi[idx]);
                const double ur = d_tb1[idx] - d_td1r[idx];
                const double di = d_td1i[idx];
                d_tchi1[idx] = gr * ur + gi * di;  // reuse as x1_r
                d_tpsi1[idx] = gi * ur - gr * di;  // reuse as x1_i
              });
              add_tile_to_host(d_tg0, t.noc, t.nv, i0, ni, t.bgam1.data() + x * nbuf_full);
              // m1_r = Wc0 @ x1_r - 0.5 * Wc1 @ xr, m1_i = Wc0 @ x1_i - 0.5 * Wc1 @ xi (store in d_tyr, d_tyi)
              nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_tchi1, static_cast<int>(nov_t), d_wc0,
                       naux, 0.0, d_tyr, static_cast<int>(nov_t));
              nmr_gemm(dev, 'N', 'T', static_cast<int>(nov_t), naux, naux, -0.5, d_txr, static_cast<int>(nov_t), wc1x,
                       naux, 1.0, d_tyr, static_cast<int>(nov_t));
              nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_tpsi1, static_cast<int>(nov_t), d_wc0,
                       naux, 0.0, d_tyi, static_cast<int>(nov_t));
              nmr_gemm(dev, 'N', 'T', static_cast<int>(nov_t), naux, naux, -0.5, d_txi, static_cast<int>(nov_t), wc1x,
                       naux, 1.0, d_tyi, static_cast<int>(nov_t));
            } else {
              // wpsi1 = Wc0 @ psi1 -> reuse d_tchi1
              nmr_gemm(dev, 'N', 'N', static_cast<int>(nov_t), naux, naux, 1.0, d_tpsi1, static_cast<int>(nov_t), d_wc0,
                       naux, 0.0, d_tchi1, static_cast<int>(nov_t));
              const double inv2s = 1.0 / (2.0 * spin_factor);
              parallel_for(dev, nbuf_t, [=] __device__(i64 idx) {
                const i64 a = idx % nv64;
                const i64 i = (idx / nv64) % ni64;
                const double d = d_ev_t[a] - d_eo_t[i];
                const double inv = 1.0 / (d * d + w2);
                const double gr = d * inv;
                const double gi = w * inv;
                const double chi0 = 2.0 * spin_factor * gr;
                const double wb1 = d_twb1[idx];
                const double wc1b0 = d_twc1b0[idx];
                const double wchi1 = d_tchi[idx];
                const double wpsi1 = d_tchi1[idx];
                d_tg0[idx] = scale * (chi0 * wb1 - (2.0 * spin_factor * gi) * wc1b0 + wchi1);
                d_tyr[idx] = gr * wb1 - 0.5 * gi * wc1b0 + inv2s * wchi1;
                d_tyi[idx] = gi * wb1 + 0.5 * gr * wc1b0 - wpsi1;
              });
              add_tile_to_host(d_tg0, t.noc, t.nv, i0, ni, t.bgam1.data() + x * nbuf_full);
            }

            // P1_vv[x] += (-2s*scale) * (t_vv - t_vv^T)
            nmr_gemm(dev, 'N', 'T', t.nv, t.nv, static_cast<int>(naux64 * ni64), +1.0, d_txr, t.nv, d_tyr, t.nv, 0.0,
                     d_tvv, t.nv);
            nmr_gemm(dev, 'N', 'T', t.nv, t.nv, static_cast<int>(naux64 * ni64), -1.0, d_txi, t.nv, d_tyi, t.nv, 1.0,
                     d_tvv, t.nv);
            accum_antisym_row(dev, t.nv, -2.0 * spin_factor * scale, d_tvv, t.d_p1_vv + x * nvv);

            // Intra-tile P1_oo[x, i0:i1, i0:i1] += (+2s*scale) * (t_oo - t_oo^T)
            transpose_pair_pia_to_ipa_signed(dev, naux, ni, t.nv, d_tyr, d_tyi, -1.0, d_tipa1);
            transpose_pair_pia_to_ipa(dev, naux, ni, t.nv, d_txr, d_txi, d_tipa2);
            nmr_gemm(dev, 'T', 'N', ni, ni, static_cast<int>(2 * naux64 * nv64), 1.0, d_tipa1,
                     static_cast<int>(2 * naux64 * nv64), d_tipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, ni);
            accum_too_into_block(t.noc, i0, ni, +2.0 * spin_factor * scale, true, d_too, t.d_p1_oo + x * noo);
          }
        }
      }
    }
  }

  // Finalize each active spin channel: Occupied Ward Identity for inter-cluster P0_oo / P1_oo + rotate back fhat_oo!
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ts[sp].act) continue;
    auto& t = ts[sp];
    const double* b0_host = t.sorted ? ch[sp].b0 : t.b0_s.data();
    const i64 noc64 = t.noc, nv64 = t.nv;
    const i64 noo = noc64 * noc64, nvv = nv64 * nv64;
    const std::size_t nbuf_full = static_cast<std::size_t>(naux) * t.noc * t.nv;

    if (t.noc > 1) {
      ArenaScope sc_w(ar);
      int* d_cid_o = ar.alloc<int>(t.noc);
      dev.upload(d_cid_o, t.cl_o.cid.data(), static_cast<std::size_t>(t.noc) * sizeof(int));
      double* d_moo = ar.alloc_zero<double>(noo);
      double* d_roo = need_mag ? ar.alloc_zero<double>(3 * noo) : nullptr;
      const std::size_t avail_w = ar.capacity() - ar.used();
      const std::size_t n_slice_arrs = need_mag ? 8 : 4;
      const std::size_t slice_cap = std::min<std::size_t>(avail_w / 2, static_cast<std::size_t>(n_slice_arrs) * (32ULL << 20));
      const int bp = std::max(
          1, std::min(naux, static_cast<int>(slice_cap / std::max<std::size_t>(1, n_slice_arrs * static_cast<std::size_t>(noc64 * nv64) * sizeof(double)))));
      double* d_sb0 = ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64);
      double* d_sg0 = ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64);
      double* d_sb0_o = ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64);
      double* d_sg0_o = ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64);
      double* d_sb1 = need_mag ? ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64) : nullptr;
      double* d_sg1 = need_mag ? ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64) : nullptr;
      double* d_sb1_o = need_mag ? ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64) : nullptr;
      double* d_sg1_o = need_mag ? ar.alloc<double>(static_cast<i64>(bp) * noc64 * nv64) : nullptr;
      double* d_fh = need_mag ? ar.alloc<double>(3 * noo) : nullptr;
      if (need_mag) dev.upload(d_fh, t.fhat_oo.data(), static_cast<std::size_t>(3 * noo) * sizeof(double));

      for (int p0 = 0; p0 < naux; p0 += bp) {
        const int np = std::min(bp, naux - p0);
        const std::size_t off = static_cast<std::size_t>(p0) * t.noc * t.nv;
        const std::size_t sz = static_cast<std::size_t>(np) * t.noc * t.nv;
        dev.upload(d_sb0, b0_host + off, sz * sizeof(double));
        dev.upload(d_sg0, t.gam0.data() + off, sz * sizeof(double));
        transpose_pia_to_oc(dev, np, t.noc, t.nv, d_sb0, d_sb0_o);
        transpose_pia_to_oc(dev, np, t.noc, t.nv, d_sg0, d_sg0_o);
        nmr_gemm(dev, 'T', 'N', t.noc, t.noc, static_cast<int>(static_cast<i64>(np) * nv64), 1.0, d_sg0_o,
                 static_cast<int>(static_cast<i64>(np) * nv64), d_sb0_o, static_cast<int>(static_cast<i64>(np) * nv64),
                 1.0, d_moo, t.noc);
        if (need_mag) {
          for (int x = 0; x < 3; ++x) {
            dev.upload(d_sb1, t.bb1.data() + x * nbuf_full + off, sz * sizeof(double));
            dev.upload(d_sg1, t.bgam1.data() + x * nbuf_full + off, sz * sizeof(double));
            transpose_pia_to_oc(dev, np, t.noc, t.nv, d_sb1, d_sb1_o);
            transpose_pia_to_oc(dev, np, t.noc, t.nv, d_sg1, d_sg1_o);
            nmr_gemm(dev, 'T', 'N', t.noc, t.noc, static_cast<int>(static_cast<i64>(np) * nv64), +1.0, d_sg1_o,
                     static_cast<int>(static_cast<i64>(np) * nv64), d_sb0_o,
                     static_cast<int>(static_cast<i64>(np) * nv64), 1.0, d_roo + x * noo, t.noc);
            nmr_gemm(dev, 'T', 'N', t.noc, t.noc, static_cast<int>(static_cast<i64>(np) * nv64), -1.0, d_sg0_o,
                     static_cast<int>(static_cast<i64>(np) * nv64), d_sb1_o,
                     static_cast<int>(static_cast<i64>(np) * nv64), 1.0, d_roo + x * noo, t.noc);
            // Rotate bgam1 back: gam1 = bgam1 + fhat_oo @ gam0
            gemm_batched(dev, 'N', 'N', t.nv, t.noc, t.noc, +1.0, d_sg0, t.nv, nv64 * noc64, d_fh + x * noo, t.noc, 0,
                         1.0, d_sg1, t.nv, nv64 * noc64, np);
            dev.download(t.bgam1.data() + x * nbuf_full + off, d_sg1, sz * sizeof(double));
          }
        }
      }

      // Fill separated (cid[i] != cid[k]) entries of P0_oo
      const double* d_eo = t.d_eo;
      double* d_p0_oo = t.d_p0_oo;
      parallel_for(dev, noo, [=] __device__(i64 idx) {
        const i64 k = idx % noc64;
        const i64 i = idx / noc64;
        if (d_cid_o[i] != d_cid_o[k]) {
          d_p0_oo[idx] = (d_moo[i + k * noc64] - d_moo[k + i * noc64]) / (d_eo[i] - d_eo[k]);
        }
      });

      if (need_mag) {
        double* d_coo = ar.alloc<double>(noo);
        double* d_comm = ar.alloc<double>(noo);
        for (int x = 0; x < 3; ++x) {
          double* d_p1x = t.d_p1_oo + x * noo;
          const double* d_roox = d_roo + x * noo;
          nmr_gemm(dev, 'N', 'T', t.noc, t.noc, t.noc, 1.0, d_p0_oo, t.noc, t.d_fdeg_oo + x * noo, t.noc, 0.0, d_coo,
                   t.noc);
          parallel_for(dev, noo, [=] __device__(i64 idx) {
            const i64 k = idx % noc64;
            const i64 i = idx / noc64;
            if (d_cid_o[i] != d_cid_o[k]) {
              const double comm = d_coo[i + k * noc64] + d_coo[k + i * noc64];
              const double rsym = d_roox[i + k * noc64] + d_roox[k + i * noc64];
              d_p1x[idx] = (comm + rsym) / (d_eo[i] - d_eo[k]);
            }
          });
          // Rotate back P1_oo += [fhat_oo, P0_oo]
          nmr_gemm(dev, 'N', 'N', t.noc, t.noc, t.noc, 1.0, d_p0_oo, t.noc, d_fh + x * noo, t.noc, 0.0, d_comm, t.noc);
          parallel_for(dev, noo, [=] __device__(i64 idx) {
            const i64 k = idx % noc64;
            const i64 i = idx / noc64;
            d_p1x[idx] += d_comm[k + i * noc64] - d_comm[i + k * noc64];
          });
        }
      }
    }

    // Download & unpermute if needed, adding into caller output buffers
    std::vector<double> h_p0_oo(noo), h_p0_vv(nvv);
    dev.download(h_p0_oo.data(), t.d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
    dev.download(h_p0_vv.data(), t.d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
    if (t.sorted) {
      for (i64 k = 0; k < noo; ++k) ch[sp].p0_oo[k] += h_p0_oo[k];
      for (std::size_t k = 0; k < nbuf_full; ++k) ch[sp].gam0[k] += t.gam0[k];
    } else {
      std::vector<double> tmp_oo(noo), tmp_b(nbuf_full);
      std::vector<int> id_v(t.nv);
      std::iota(id_v.begin(), id_v.end(), 0);
      permute_mat_2d(h_p0_oo.data(), tmp_oo.data(), t.noc, t.perm_o, true);
      permute_b_pia(t.gam0.data(), tmp_b.data(), naux, t.noc, t.nv, t.perm_o, id_v, true);
      for (i64 k = 0; k < noo; ++k) ch[sp].p0_oo[k] += tmp_oo[k];
      for (std::size_t k = 0; k < nbuf_full; ++k) ch[sp].gam0[k] += tmp_b[k];
    }
    for (i64 k = 0; k < nvv; ++k) ch[sp].p0_vv[k] += h_p0_vv[k];

    if (need_mag) {
      std::vector<double> h_p1_oo(3 * noo), h_p1_vv(3 * nvv);
      dev.download(h_p1_oo.data(), t.d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
      dev.download(h_p1_vv.data(), t.d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
      for (i64 k = 0; k < 3 * nvv; ++k) ch[sp].p1_vv[k] += h_p1_vv[k];
      if (t.sorted) {
        for (i64 k = 0; k < 3 * noo; ++k) ch[sp].p1_oo[k] += h_p1_oo[k];
        for (std::size_t k = 0; k < 3 * nbuf_full; ++k) ch[sp].gam1[k] += t.bgam1[k];
      } else {
        std::vector<double> tmp_oo(noo), tmp_b(nbuf_full);
        std::vector<int> id_v(t.nv);
        std::iota(id_v.begin(), id_v.end(), 0);
        for (int x = 0; x < 3; ++x) {
          permute_mat_2d(h_p1_oo.data() + x * noo, tmp_oo.data(), t.noc, t.perm_o, true);
          permute_b_pia(t.bgam1.data() + x * nbuf_full, tmp_b.data(), naux, t.noc, t.nv, t.perm_o, id_v, true);
          for (i64 k = 0; k < noo; ++k) ch[sp].p1_oo[x * noo + k] += tmp_oo[k];
          for (std::size_t k = 0; k < nbuf_full; ++k) ch[sp].gam1[x * nbuf_full + k] += tmp_b[k];
        }
      }
    }
  }
}

// Memory-bounded streaming dRPA + xring Piece 2 engine (1 or 2 spin channels, single GPU).
// Triggered automatically when in-core xring exceeds GPU arena (or max_tile_mb == -2 / positive cap).
// Keeps B0, B1[3], Gam0, Gam1[3] in caller host memory, processes one spin channel and one magnetic
// direction at a time, and streams uncached M_A0 / M_A1 (bk, bj) tiles on-the-fly, cutting peak GPU
// memory by 4-8x relative to the in-core path while preserving machine-precision parity (< 1e-12 ppm).
// References: G. Jansen, R.-F. Liu & J. G. Angyan, J. Chem. Phys. 133, 174106 (2010);
//             J. E. Bates & F. Furche, J. Chem. Phys. 139, 171103 (2013).
void drpa_xring_nmr_response_lowmem_single_gpu(Device& dev, int naux, int nspin, const SpinChanArgs* ch,
                                               double spin_factor, const double* omegas, const double* weights,
                                               int nomega, int xring_kind, bool need_mag, int max_tile_mb) {
  const i64 naux64 = naux;
  const i64 nn = naux64 * naux64;
  auto& ar = dev.arena();
  ArenaScope sc(ar);

  struct LowMemSpin {
    bool act = false;
    int noc = 0, nv = 0;
    i64 nov = 0, nbuf = 0, noo = 0, nvv = 0;
    double* d_eo = nullptr;
    double* d_ev = nullptr;
    double* d_f1_oo = nullptr;
    double* d_f1_vv = nullptr;
    double* d_p0_oo = nullptr;
    double* d_p0_vv = nullptr;
    double* d_p1_oo = nullptr;
    double* d_p1_vv = nullptr;
  };

  LowMemSpin lms[2];
  i64 max_nbuf = 0;
  int max_noc = 1, max_nv = 1;
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ch[sp].active()) continue;
    auto& s = lms[sp];
    s.act = true;
    s.noc = ch[sp].noc;
    s.nv = ch[sp].nv;
    s.nov = static_cast<i64>(s.noc) * s.nv;
    s.nbuf = naux64 * s.nov;
    s.noo = static_cast<i64>(s.noc) * s.noc;
    s.nvv = static_cast<i64>(s.nv) * s.nv;
    max_nbuf = std::max(max_nbuf, s.nbuf);
    max_noc = std::max(max_noc, s.noc);
    max_nv = std::max(max_nv, s.nv);

    s.d_eo = ar.alloc<double>(s.noc);
    s.d_ev = ar.alloc<double>(s.nv);
    s.d_p0_oo = ar.alloc_zero<double>(s.noo);
    s.d_p0_vv = ar.alloc_zero<double>(s.nvv);
    dev.upload(s.d_eo, ch[sp].eo, static_cast<std::size_t>(s.noc) * sizeof(double));
    dev.upload(s.d_ev, ch[sp].ev, static_cast<std::size_t>(s.nv) * sizeof(double));
    if (need_mag) {
      s.d_f1_oo = ar.alloc<double>(3 * s.noo);
      s.d_f1_vv = ar.alloc<double>(3 * s.nvv);
      s.d_p1_oo = ar.alloc_zero<double>(3 * s.noo);
      s.d_p1_vv = ar.alloc_zero<double>(3 * s.nvv);
      dev.upload(s.d_f1_oo, ch[sp].f1_oo, static_cast<std::size_t>(3 * s.noo) * sizeof(double));
      dev.upload(s.d_f1_vv, ch[sp].f1_vv, static_cast<std::size_t>(3 * s.nvv) * sizeof(double));
    }
  }

  // Shared O(naux^2) matrices
  double* d_pi0 = ar.alloc<double>(nn);
  double* d_m0 = ar.alloc<double>(nn);
  double* d_wc0 = ar.alloc<double>(nn);
  double* d_work = ar.alloc<double>(nn);
  double* d_u = ar.alloc<double>(nn);
  double* d_lam = ar.alloc<double>(naux64);
  double* d_dm0 = ar.alloc<double>(nn);
  double* d_lm = ar.alloc<double>(nn);
  double* d_z0_tot = ar.alloc<double>(nn);
  double* d_pi1_cm = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_wc1_cm = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_tmpp = need_mag ? ar.alloc<double>(nn) : nullptr;
  double* d_tmpp2 = need_mag ? ar.alloc<double>(nn) : nullptr;
  double* d_tvv = ar.alloc<double>(static_cast<i64>(max_nv) * max_nv);
  double* d_too = ar.alloc<double>(static_cast<i64>(max_noc) * max_noc);

  const std::size_t min_need = static_cast<std::size_t>(need_mag ? 13 : 8) * static_cast<std::size_t>(max_nbuf) *
                               sizeof(double);
  LDFT_REQUIRE(ar.capacity() - ar.used() > min_need,
               "gto_rpa_nmr: insufficient GPU arena even for low-memory streaming xring Piece 2 ("
                   << (static_cast<double>(min_need) / (1ULL << 30)) << " GiB needed)");

  std::vector<double> h_lam(naux, 0.0);
  std::vector<double> h_tmp_add(static_cast<std::size_t>(max_nbuf));
  auto download_add = [&](double* h_dst, const double* d_src, i64 cnt) {
    dev.download(h_tmp_add.data(), d_src, static_cast<std::size_t>(cnt) * sizeof(double));
    for (i64 k = 0; k < cnt; ++k) h_dst[k] += h_tmp_add[k];
  };

  auto choose_xring_tiles = [&](int noc, int nv, int n_tbufs, int& bk, int& bj) {
    const std::size_t avail = ar.capacity() - ar.used();
    const std::size_t oz_res = ozaki_enabled(dev) ? std::min<std::size_t>(avail / 4, 256ULL << 20) : (32ULL << 20);
    std::size_t usable = avail > oz_res ? (avail - oz_res) : (avail / 2);
    if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);
    const std::size_t pair_b = static_cast<std::size_t>(nv) * nv * sizeof(double);
    const i64 max_pairs =
        static_cast<i64>(usable / (static_cast<std::size_t>(n_tbufs) * std::max<std::size_t>(pair_b, 1)));
    bk = noc;
    bj = noc;
    if (max_tile_mb == -1 && noc > 1) {
      bk = std::max(1, noc / 2);
      bj = noc;
    } else if (max_tile_mb == -2 && noc > 1) {
      bk = 1;
      bj = std::max(1, noc / 2);
    } else if (static_cast<i64>(noc) * noc > max_pairs) {
      const i64 bk_fit = max_pairs / std::max(1, noc);
      if (bk_fit >= 1) {
        bk = static_cast<int>(std::min<i64>(noc, bk_fit));
        bj = noc;
      } else {
        bk = 1;
        bj = static_cast<int>(std::max<i64>(1, std::min<i64>(noc, max_pairs)));
      }
    }
    const std::size_t tbytes = static_cast<std::size_t>(n_tbufs) * static_cast<std::size_t>(bk) * bj * pair_b;
    if (tbytes >= avail) {
      bk = 1;
      bj = 1;
    }
  };

  for (int m = 0; m < nomega; ++m) {
    const double w = omegas[m];
    const double w2 = w * w;
    const double scale = weights[m] / kTwoPi;
    dev.zero(d_pi0, static_cast<std::size_t>(nn) * sizeof(double));
    if (need_mag) dev.zero(d_pi1_cm, static_cast<std::size_t>(3 * nn) * sizeof(double));

    // Step 1: accumulate Pi0 and Pi1[0..2] (exact Casida complex_rpa_mode == 1) streaming 1 spin & 1 dir at a time.
    for (int sp = 0; sp < nspin; ++sp) {
      if (!lms[sp].act) continue;
      auto& s = lms[sp];
      const i64 noc64 = s.noc, nv64 = s.nv;
      const double* d_eo = s.d_eo;
      const double* d_ev = s.d_ev;
      const std::size_t s_bytes = static_cast<std::size_t>(s.nbuf) * sizeof(double);
      ArenaScope sc1(ar);
      double* d_b0 = ar.alloc<double>(s.nbuf);
      double* d_xr = ar.alloc<double>(s.nbuf);
      double* d_xi = ar.alloc<double>(s.nbuf);
      double* d_chi = ar.alloc<double>(s.nbuf);  // Reused as d_b1x after Pi0 GEMM!
      dev.upload(d_b0, ch[sp].b0, s_bytes);
      parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double d = d_ev[a] - d_eo[i];
        const double inv = 1.0 / (d * d + w2);
        const double b = d_b0[idx];
        d_xr[idx] = b * (d * inv);
        d_xi[idx] = b * (w * inv);
        d_chi[idx] = b * (2.0 * spin_factor * d * inv);
      });
      nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, d_b0, static_cast<int>(s.nov), d_chi,
               static_cast<int>(s.nov), 1.0, d_pi0, naux);

      if (need_mag) {
        double* d_d1r = ar.alloc<double>(s.nbuf);
        double* d_d1i = ar.alloc<double>(s.nbuf);
        double* d_ipa1 = ar.alloc<double>(2 * s.nbuf);
        double* d_ipa2 = ar.alloc<double>(2 * s.nbuf);
        for (int x = 0; x < 3; ++x) {
          dev.upload(d_chi, ch[sp].b1 + x * s.nbuf, s_bytes);  // d_b1x
          apply_covariant_f1_pair(dev, naux, s.noc, s.nv, d_xr, d_xi, s.d_f1_oo + x * s.noo, s.d_f1_vv + x * s.nvv,
                                  d_ipa1, d_ipa2, d_d1r, d_d1i);
          parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
            const i64 a = idx % nv64;
            const i64 i = (idx / nv64) % noc64;
            const double d = d_ev[a] - d_eo[i];
            const double inv = 1.0 / (d * d + w2);
            const double dr = d_d1r[idx], di = d_d1i[idx];
            d_d1r[idx] = (w * inv) * dr + (d * inv) * di;  // psi1 in-place
          });
          double* pi1x = d_pi1_cm + x * nn;
          nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, d_chi, static_cast<int>(s.nov), d_xi,
                   static_cast<int>(s.nov), 0.0, d_tmpp, naux);
          nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, d_b0, static_cast<int>(s.nov), d_d1r,
                   static_cast<int>(s.nov), 0.0, d_tmpp2, naux);
          parallel_for(dev, nn, [=] __device__(i64 idx) {
            const i64 p = idx % naux64;
            const i64 q = idx / naux64;
            pi1x[idx] += (2.0 * spin_factor) * (d_tmpp[p + q * naux64] - d_tmpp[q + p * naux64]) +
                         spin_factor * (d_tmpp2[p + q * naux64] - d_tmpp2[q + p * naux64]);
          });
        }
      }
    }

    // Step 2: Eigendecompose Pi0 -> M0, Wc0, L_m, dM0, Wc1[0..2].
    int rm = 0;
    double lam_max = 0.0;
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % naux64;
      const i64 q = idx / naux64;
      d_u[idx] = 0.5 * (d_pi0[p + q * naux64] + d_pi0[q + p * naux64]);
    });
    dense_solver::syevd_real(dev, d_u, naux, d_lam);
    dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(naux) * sizeof(double));
    std::vector<int> keep_cols;
    std::vector<double> sqrt_dm;
    for (int p = 0; p < naux; ++p) {
      if (h_lam[p] < 0.0) h_lam[p] = 0.0;
      lam_max = std::max(lam_max, h_lam[p]);
      const double dmv = dm_val(xring_kind, h_lam[p]);
      if (dmv > 1.0e-14) {
        keep_cols.push_back(p);
        sqrt_dm.push_back(std::sqrt(dmv));
      }
    }
    dev.upload(d_lam, h_lam.data(), static_cast<std::size_t>(naux) * sizeof(double));
    rm = static_cast<int>(keep_cols.size());
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 q = idx / naux64;
      d_work[idx] = d_u[idx] / (1.0 + d_lam[q]);
    });
    nmr_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_work, naux, d_u, naux, 0.0, d_m0, naux);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % naux64;
      const i64 q = idx / naux64;
      const double sym = 0.5 * (d_m0[p + q * naux64] + d_m0[q + p * naux64]);
      d_m0[idx] = sym;
      d_wc0[idx] = sym - (p == q ? 1.0 : 0.0);
    });
    if (rm > 0) {
      ArenaScope sc_lm(ar);
      int* d_cols = ar.alloc<int>(rm);
      double* d_sdm = ar.alloc<double>(rm);
      dev.upload(d_cols, keep_cols.data(), static_cast<std::size_t>(rm) * sizeof(int));
      dev.upload(d_sdm, sqrt_dm.data(), static_cast<std::size_t>(rm) * sizeof(double));
      parallel_for(dev, naux64 * rm, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 c = idx / naux64;
        d_lm[idx] = d_u[p + static_cast<i64>(d_cols[c]) * naux64] * d_sdm[c];
      });
      nmr_gemm(dev, 'N', 'T', naux, naux, rm, 1.0, d_lm, naux, d_lm, naux, 0.0, d_dm0, naux);
    } else {
      dev.zero(d_dm0, static_cast<std::size_t>(nn) * sizeof(double));
    }

    if (need_mag) {
      for (int x = 0; x < 3; ++x) {
        const double* pi1x = d_pi1_cm + x * nn;
        double* wc1x = d_wc1_cm + x * nn;
        nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_m0, naux, pi1x, naux, 0.0, d_tmpp, naux);
        nmr_gemm(dev, 'N', 'N', naux, naux, naux, -1.0, d_tmpp, naux, d_m0, naux, 0.0, wc1x, naux);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 q = idx / naux64;
          d_tmpp2[idx] = 0.5 * (wc1x[p + q * naux64] - wc1x[q + p * naux64]);
        });
        dev.copy(wc1x, d_tmpp2, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }

    // Step 3: Piece 2 explicit + Z0_tot streaming 1 spin, 1 direction, and uncached (bk, bj) tiles at a time!
    if (lam_max > 1.0e-14) {
      dev.zero(d_z0_tot, static_cast<std::size_t>(nn) * sizeof(double));
      const double pref = -spin_factor * scale;
      for (int sp = 0; sp < nspin; ++sp) {
        if (!lms[sp].act) continue;
        auto& s = lms[sp];
        const i64 noc64 = s.noc, nv64 = s.nv;
        const double* d_eo = s.d_eo;
        const double* d_ev = s.d_ev;
        const std::size_t s_bytes = static_cast<std::size_t>(s.nbuf) * sizeof(double);
        ArenaScope sc3(ar);

        double* d_b0_oc = ar.alloc<double>(s.nbuf);
        double* d_tc0_oc = (rm > 0) ? ar.alloc<double>(static_cast<i64>(rm) * s.nov) : nullptr;
        double* d_k0_r = (rm > 0) ? ar.alloc<double>(s.nbuf) : nullptr;
        double* d_k0_i = (rm > 0) ? ar.alloc<double>(s.nbuf) : nullptr;

        // Sub-step 3a: Ground-state Piece 2 + Z0_tot
        {
          ArenaScope sc3a(ar);
          {
            ArenaScope sc_up(ar);
            double* d_raw = ar.alloc<double>(s.nbuf);
            dev.upload(d_raw, ch[sp].b0, s_bytes);
            transpose_pia_to_oc(dev, naux, s.noc, s.nv, d_raw, d_b0_oc);
          }
          double* d_c0_oc = ar.alloc<double>(s.nbuf);
          parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
            const i64 r = idx / naux64;
            const i64 a = r % nv64;
            const i64 i = r / nv64;
            const double d = d_ev[a] - d_eo[i];
            d_c0_oc[idx] = d_b0_oc[idx] * (2.0 * d / (d * d + w2));
          });
          if (rm > 0) {
            nmr_gemm(dev, 'T', 'N', rm, static_cast<int>(s.nov), naux, 1.0, d_lm, naux, d_c0_oc, naux, 0.0, d_tc0_oc,
                     rm);
          }
          double* d_t0_oc = ar.alloc_zero<double>(s.nbuf);
          double* d_gam0_bare_oc = (rm > 0) ? ar.alloc_zero<double>(s.nbuf) : nullptr;

          {
            ArenaScope sc_t0(ar);
            int bk = s.noc, bj = s.noc;
            choose_xring_tiles(s.noc, s.nv, rm > 0 ? 3 : 2, bk, bj);
            const i64 telems = static_cast<i64>(bk) * bj * nv64 * nv64;
            double* d_tmp = ar.alloc<double>(telems);
            double* d_ma0 = ar.alloc<double>(telems);
            double* d_mw0 = (rm > 0) ? ar.alloc<double>(telems) : nullptr;
            for (int k0 = 0; k0 < s.noc; k0 += bk) {
              const int nk = std::min(bk, s.noc - k0);
              const i64 koff = static_cast<i64>(k0) * naux64 * nv64;
              const i64 koff_r = static_cast<i64>(k0) * rm * nv64;
              for (int j0 = 0; j0 < s.noc; j0 += bj) {
                const int nj = std::min(bj, s.noc - j0);
                const i64 joff = static_cast<i64>(j0) * naux64 * nv64;
                const i64 joff_r = static_cast<i64>(j0) * rm * nv64;
                nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, naux, 1.0, d_b0_oc + joff, naux, d_b0_oc + koff, naux,
                         0.0, d_tmp, nj * s.nv);
                swap_ab_tile_2d(dev, nk, nj, s.nv, d_tmp, d_ma0);
                nmr_gemm(dev, 'N', 'N', naux, nk * s.nv, nj * s.nv, 1.0, d_c0_oc + joff, naux, d_ma0, nj * s.nv, 1.0,
                         d_t0_oc + koff, naux);
                if (rm > 0) {
                  nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, rm, 1.0, d_tc0_oc + joff_r, rm, d_tc0_oc + koff_r, rm,
                           0.0, d_tmp, nj * s.nv);
                  swap_ab_tile_2d(dev, nk, nj, s.nv, d_tmp, d_mw0);
                  nmr_gemm(dev, 'N', 'N', naux, nk * s.nv, nj * s.nv, 1.0, d_b0_oc + joff, naux, d_mw0, nj * s.nv, 1.0,
                           d_gam0_bare_oc + koff, naux);
                }
              }
            }
          }

          {
            ArenaScope sc_z(ar);
            double* d_ztmp = ar.alloc<double>(nn);
            nmr_gemm(dev, 'N', 'T', naux, naux, static_cast<int>(s.nov), -spin_factor, d_c0_oc, naux, d_t0_oc, naux,
                     0.0, d_ztmp, naux);
            parallel_for(dev, nn, [=] __device__(i64 idx) {
              const i64 p = idx % naux64;
              const i64 q = idx / naux64;
              d_z0_tot[idx] += 0.5 * (d_ztmp[p + q * naux64] + d_ztmp[q + p * naux64]);
            });
          }

          if (rm > 0) {
            // Reuse d_c0_oc as k0_oc -> transpose to d_t0_oc (k0_pia); transpose d_gam0_bare_oc -> d_c0_oc (g0b_pia).
            nmr_gemm(dev, 'N', 'N', naux, static_cast<int>(s.nov), naux, 1.0, d_dm0, naux, d_t0_oc, naux, 0.0, d_c0_oc,
                     naux);
            transpose_oc_to_pia(dev, naux, s.noc, s.nv, d_c0_oc, d_t0_oc);
            transpose_oc_to_pia(dev, naux, s.noc, s.nv, d_gam0_bare_oc, d_c0_oc);
            parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
              const i64 a = idx % nv64;
              const i64 i = (idx / nv64) % noc64;
              const double d = d_ev[a] - d_eo[i];
              const double den = d * d + w2;
              const double gr = d / den;
              const double gi = w / den;
              const double k0v = d_t0_oc[idx];
              d_k0_r[idx] = k0v * gr;
              d_k0_i[idx] = k0v * gi;
              d_c0_oc[idx] = pref * (d_c0_oc[idx] + (2.0 * gr) * k0v);
            });
            download_add(ch[sp].gam0, d_c0_oc, s.nbuf);
          }
        }

        if (rm <= 0) continue;

        // Build X_r, X_i in PIA directly from resident d_b0_oc and accumulate explicit P0_vv, P0_oo.
        double* d_xr = ar.alloc<double>(s.nbuf);
        double* d_xi = ar.alloc<double>(s.nbuf);
        parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 r = idx / nv64;
          const i64 i = r % noc64;
          const i64 p = r / noc64;
          const double d = d_ev[a] - d_eo[i];
          const double inv = 1.0 / (d * d + w2);
          const double b = d_b0_oc[p + naux64 * (a + nv64 * i)];
          d_xr[idx] = b * (d * inv);
          d_xi[idx] = b * (w * inv);
        });
        {
          ArenaScope sc_p0(ar);
          nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), +1.0, d_k0_r, s.nv, d_xr, s.nv, 0.0,
                   d_tvv, s.nv);
          nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), -1.0, d_k0_i, s.nv, d_xi, s.nv, 1.0,
                   d_tvv, s.nv);
          accum_sym_row(dev, s.nv, +4.0 * spin_factor * scale, d_tvv, s.d_p0_vv);
          double* d_ipa1 = ar.alloc<double>(2 * s.nbuf);
          double* d_ipa2 = ar.alloc<double>(2 * s.nbuf);
          transpose_pair_pia_to_ipa_signed(dev, naux, s.noc, s.nv, d_k0_r, d_k0_i, -1.0, d_ipa1);
          transpose_pair_pia_to_ipa(dev, naux, s.noc, s.nv, d_xr, d_xi, d_ipa2);
          nmr_gemm(dev, 'T', 'N', s.noc, s.noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
                   static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, s.noc);
          accum_sym_row(dev, s.noc, -4.0 * spin_factor * scale, d_too, s.d_p0_oo);
        }

        // Sub-step 3b: Magnetic Piece 2, streaming 1 direction x at a time!
        if (need_mag) {
          for (int x = 0; x < 3; ++x) {
            ArenaScope sc3x(ar);
            double* d_b1_pia = ar.alloc<double>(s.nbuf);
            double* d_d1r = ar.alloc<double>(s.nbuf);
            double* d_d1i = ar.alloc<double>(s.nbuf);
            double* d_tk1_oc = ar.alloc_zero<double>(static_cast<i64>(rm) * s.nov);
            double* d_gam1_bare_oc = ar.alloc<double>(s.nbuf);  // Temporarily holds c1_pia before zeroing!

            dev.upload(d_b1_pia, ch[sp].b1 + x * s.nbuf, s_bytes);
            {
              ArenaScope sc_f1(ar);
              double* d_ipa1 = ar.alloc<double>(2 * s.nbuf);
              double* d_ipa2 = ar.alloc<double>(2 * s.nbuf);
              apply_covariant_f1_pair(dev, naux, s.noc, s.nv, d_xr, d_xi, s.d_f1_oo + x * s.noo, s.d_f1_vv + x * s.nvv,
                                      d_ipa1, d_ipa2, d_d1r, d_d1i);
            }
            {
              ArenaScope sc_tx(ar);
              double* d_tc1_oc = ar.alloc<double>(static_cast<i64>(rm) * s.nov);
              double* d_b1_oc = ar.alloc<double>(s.nbuf);  // Temporarily holds c1_oc, then b1_oc!
              parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
                const i64 a = idx % nv64;
                const i64 i = (idx / nv64) % noc64;
                const double d = d_ev[a] - d_eo[i];
                const double den = d * d + w2;
                const double gr = d / den;
                const double gi = w / den;
                d_gam1_bare_oc[idx] = (2.0 * gr) * d_b1_pia[idx] - 2.0 * (gr * d_d1r[idx] - gi * d_d1i[idx]);
              });
              transpose_pia_to_oc(dev, naux, s.noc, s.nv, d_gam1_bare_oc, d_b1_oc);
              nmr_gemm(dev, 'T', 'N', rm, static_cast<int>(s.nov), naux, 1.0, d_lm, naux, d_b1_oc, naux, 0.0, d_tc1_oc,
                       rm);
              transpose_pia_to_oc(dev, naux, s.noc, s.nv, d_b1_pia, d_b1_oc);
              dev.zero(d_gam1_bare_oc, s_bytes);

              int bk = s.noc, bj = s.noc;
              choose_xring_tiles(s.noc, s.nv, 4, bk, bj);
              const i64 telems = static_cast<i64>(bk) * bj * nv64 * nv64;
              double* d_tmp = ar.alloc<double>(telems);
              double* d_ma0 = ar.alloc<double>(telems);
              double* d_mw0 = ar.alloc<double>(telems);
              double* d_mw1_or_a1 = ar.alloc<double>(telems);
              for (int k0 = 0; k0 < s.noc; k0 += bk) {
                const int nk = std::min(bk, s.noc - k0);
                const i64 koff = static_cast<i64>(k0) * naux64 * nv64;
                const i64 koff_r = static_cast<i64>(k0) * rm * nv64;
                for (int j0 = 0; j0 < s.noc; j0 += bj) {
                  const int nj = std::min(bj, s.noc - j0);
                  const i64 joff = static_cast<i64>(j0) * naux64 * nv64;
                  const i64 joff_r = static_cast<i64>(j0) * rm * nv64;

                  nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, naux, 1.0, d_b0_oc + joff, naux, d_b0_oc + koff, naux,
                           0.0, d_tmp, nj * s.nv);
                  swap_ab_tile_2d(dev, nk, nj, s.nv, d_tmp, d_ma0);

                  nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, rm, 1.0, d_tc0_oc + joff_r, rm, d_tc0_oc + koff_r, rm,
                           0.0, d_tmp, nj * s.nv);
                  swap_ab_tile_2d(dev, nk, nj, s.nv, d_tmp, d_mw0);

                  nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, rm, 1.0, d_tc1_oc + joff_r, rm, d_tc0_oc + koff_r, rm,
                           0.0, d_tmp, nj * s.nv);
                  nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, rm, 1.0, d_tc0_oc + joff_r, rm, d_tc1_oc + koff_r, rm,
                           1.0, d_tmp, nj * s.nv);
                  swap_ab_tile_2d(dev, nk, nj, s.nv, d_tmp, d_mw1_or_a1);

                  nmr_gemm(dev, 'N', 'N', naux, nk * s.nv, nj * s.nv, +1.0, d_b0_oc + joff, naux, d_mw1_or_a1,
                           nj * s.nv, 1.0, d_gam1_bare_oc + koff, naux);
                  nmr_gemm(dev, 'N', 'N', naux, nk * s.nv, nj * s.nv, -1.0, d_b1_oc + joff, naux, d_mw0, nj * s.nv, 1.0,
                           d_gam1_bare_oc + koff, naux);

                  nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, naux, 1.0, d_b1_oc + joff, naux, d_b0_oc + koff, naux,
                           0.0, d_tmp, nj * s.nv);
                  nmr_gemm(dev, 'T', 'N', nj * s.nv, nk * s.nv, naux, 1.0, d_b0_oc + joff, naux, d_b1_oc + koff, naux,
                           1.0, d_tmp, nj * s.nv);
                  swap_ab_tile_2d(dev, nk, nj, s.nv, d_tmp, d_mw1_or_a1);

                  nmr_gemm(dev, 'N', 'N', rm, nk * s.nv, nj * s.nv, +1.0, d_tc0_oc + joff_r, rm, d_mw1_or_a1, nj * s.nv,
                           1.0, d_tk1_oc + koff_r, rm);
                  nmr_gemm(dev, 'N', 'N', rm, nk * s.nv, nj * s.nv, -1.0, d_tc1_oc + joff_r, rm, d_ma0, nj * s.nv, 1.0,
                           d_tk1_oc + koff_r, rm);
                }
              }
            }  // Releases d_tc1_oc, d_b1_oc, and all 4 tile buffers!

            double* d_buf1 = ar.alloc<double>(s.nbuf);  // k1_oc -> g1b_pia -> x1_r
            double* d_buf2 = ar.alloc<double>(s.nbuf);  // k1_pia -> x1_i
            double* d_buf3 = ar.alloc<double>(s.nbuf);  // dk0_r  -> xk1_r
            double* d_buf4 = ar.alloc<double>(s.nbuf);  // dk0_i  -> xk1_i
            double* d_ipa1 = ar.alloc<double>(2 * s.nbuf);
            double* d_ipa2 = ar.alloc<double>(2 * s.nbuf);

            nmr_gemm(dev, 'N', 'N', naux, static_cast<int>(s.nov), rm, 1.0, d_lm, naux, d_tk1_oc, rm, 0.0, d_buf1,
                     naux);
            transpose_oc_to_pia(dev, naux, s.noc, s.nv, d_buf1, d_buf2);
            transpose_oc_to_pia(dev, naux, s.noc, s.nv, d_gam1_bare_oc, d_buf1);
            apply_covariant_f1_pair(dev, naux, s.noc, s.nv, d_k0_r, d_k0_i, s.d_f1_oo + x * s.noo,
                                    s.d_f1_vv + x * s.nvv, d_ipa1, d_ipa2, d_buf3, d_buf4);
            parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
              const i64 a = idx % nv64;
              const i64 i = (idx / nv64) % noc64;
              const double d = d_ev[a] - d_eo[i];
              const double den = d * d + w2;
              const double gr = d / den;
              const double gi = w / den;
              const double g1bv = d_buf1[idx];
              const double k1v = d_buf2[idx];
              const double dkr = d_buf3[idx], dki = d_buf4[idx];
              const double chi1_k0 = -2.0 * (gr * dkr - gi * dki);
              d_gam1_bare_oc[idx] = pref * (g1bv + (2.0 * gr) * k1v + chi1_k0);
              const double ur = d_b1_pia[idx] - d_d1r[idx];
              const double ui_d = d_d1i[idx];
              d_buf1[idx] = gr * ur + gi * ui_d;
              d_buf2[idx] = gi * ur - gr * ui_d;
              const double ukr = k1v - dkr;
              d_buf3[idx] = gr * ukr + gi * dki;
              d_buf4[idx] = gi * ukr - gr * dki;
            });
            download_add(ch[sp].gam1 + x * s.nbuf, d_gam1_bare_oc, s.nbuf);

            nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), +1.0, d_k0_r, s.nv, d_buf1, s.nv, 0.0,
                     d_tvv, s.nv);
            nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), -1.0, d_k0_i, s.nv, d_buf2, s.nv, 1.0,
                     d_tvv, s.nv);
            nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), -1.0, d_buf3, s.nv, d_xr, s.nv, 1.0,
                     d_tvv, s.nv);
            nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), +1.0, d_buf4, s.nv, d_xi, s.nv, 1.0,
                     d_tvv, s.nv);
            accum_antisym_row(dev, s.nv, +2.0 * spin_factor * scale, d_tvv, s.d_p1_vv + x * s.nvv);

            transpose_pair_pia_to_ipa(dev, naux, s.noc, s.nv, d_buf1, d_buf2, d_ipa1);
            transpose_pair_pia_to_ipa_signed(dev, naux, s.noc, s.nv, d_k0_r, d_k0_i, -1.0, d_ipa2);
            nmr_gemm(dev, 'T', 'N', s.noc, s.noc, static_cast<int>(2 * naux64 * nv64), +1.0, d_ipa1,
                     static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too,
                     s.noc);
            transpose_pair_pia_to_ipa(dev, naux, s.noc, s.nv, d_xr, d_xi, d_ipa1);
            transpose_pair_pia_to_ipa_signed(dev, naux, s.noc, s.nv, d_buf3, d_buf4, -1.0, d_ipa2);
            nmr_gemm(dev, 'T', 'N', s.noc, s.noc, static_cast<int>(2 * naux64 * nv64), -1.0, d_ipa1,
                     static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 1.0, d_too,
                     s.noc);
            accum_antisym_row(dev, s.noc, -2.0 * spin_factor * scale, d_too, s.d_p1_oo + x * s.noo);
          }
        }
      }
      xring_add_implicit_dwc(dev, naux, xring_kind, need_mag, h_lam.data(), d_lam, d_u, d_z0_tot, d_pi1_cm, d_wc0,
                             d_wc1_cm);
    }

    // Step 4: Accumulate dRPA (+ implicit xring via modified Wc0, Wc1) streaming 1 spin & 1 direction at a time!
    for (int sp = 0; sp < nspin; ++sp) {
      if (!lms[sp].act) continue;
      auto& s = lms[sp];
      const i64 noc64 = s.noc, nv64 = s.nv;
      const double* d_eo = s.d_eo;
      const double* d_ev = s.d_ev;
      const std::size_t s_bytes = static_cast<std::size_t>(s.nbuf) * sizeof(double);
      ArenaScope sc4(ar);
      double* d_b0 = ar.alloc<double>(s.nbuf);
      double* d_xr = ar.alloc<double>(s.nbuf);
      double* d_xi = ar.alloc<double>(s.nbuf);
      double* d_chi = ar.alloc<double>(s.nbuf);
      double* d_yr = ar.alloc<double>(s.nbuf);
      double* d_yi = ar.alloc<double>(s.nbuf);
      dev.upload(d_b0, ch[sp].b0, s_bytes);
      parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double d = d_ev[a] - d_eo[i];
        const double inv = 1.0 / (d * d + w2);
        const double b = d_b0[idx];
        d_xr[idx] = b * (d * inv);
        d_xi[idx] = b * (w * inv);
      });

      nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_b0, static_cast<int>(s.nov), d_wc0, naux, 0.0,
               d_chi, static_cast<int>(s.nov));
      parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double d = d_ev[a] - d_eo[i];
        d_chi[idx] *= scale * (2.0 * spin_factor * d / (d * d + w2));
      });
      download_add(ch[sp].gam0, d_chi, s.nbuf);

      nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_xr, static_cast<int>(s.nov), d_wc0, naux, 0.0,
               d_yr, static_cast<int>(s.nov));
      nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_xi, static_cast<int>(s.nov), d_wc0, naux, 0.0,
               d_yi, static_cast<int>(s.nov));
      nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), +1.0, d_yr, s.nv, d_xr, s.nv, 0.0, d_tvv,
               s.nv);
      nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), -1.0, d_yi, s.nv, d_xi, s.nv, 1.0, d_tvv,
               s.nv);
      accum_sym_row(dev, s.nv, -2.0 * spin_factor * scale, d_tvv, s.d_p0_vv);
      {
        ArenaScope sc_oo(ar);
        double* d_ipa1 = ar.alloc<double>(2 * s.nbuf);
        double* d_ipa2 = ar.alloc<double>(2 * s.nbuf);
        transpose_pair_pia_to_ipa_signed(dev, naux, s.noc, s.nv, d_xr, d_xi, -1.0, d_ipa1);
        transpose_pair_pia_to_ipa(dev, naux, s.noc, s.nv, d_yr, d_yi, d_ipa2);
        nmr_gemm(dev, 'T', 'N', s.noc, s.noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
                 static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, s.noc);
        accum_sym_row(dev, s.noc, +2.0 * spin_factor * scale, d_too, s.d_p0_oo);
      }

      if (need_mag) {
        double* d_b1x = ar.alloc<double>(s.nbuf);
        double* d_d1r = ar.alloc<double>(s.nbuf);
        double* d_d1i = ar.alloc<double>(s.nbuf);
        double* d_wb1 = ar.alloc<double>(s.nbuf);
        double* d_wc1b0 = ar.alloc<double>(s.nbuf);
        double* d_chi1 = ar.alloc<double>(s.nbuf);
        double* d_ipa1 = ar.alloc<double>(2 * s.nbuf);
        double* d_ipa2 = ar.alloc<double>(2 * s.nbuf);
        const double inv2s = 1.0 / (2.0 * spin_factor);
        for (int x = 0; x < 3; ++x) {
          const double* wc1x = d_wc1_cm + x * nn;
          dev.upload(d_b1x, ch[sp].b1 + x * s.nbuf, s_bytes);
          apply_covariant_f1_pair(dev, naux, s.noc, s.nv, d_xr, d_xi, s.d_f1_oo + x * s.noo, s.d_f1_vv + x * s.nvv,
                                  d_ipa1, d_ipa2, d_d1r, d_d1i);
          parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
            const i64 a = idx % nv64;
            const i64 i = (idx / nv64) % noc64;
            const double d = d_ev[a] - d_eo[i];
            const double inv = 1.0 / (d * d + w2);
            const double gr = d * inv;
            const double gi = w * inv;
            const double dr = d_d1r[idx], di = d_d1i[idx];
            d_d1r[idx] = -2.0 * spin_factor * (gr * dr - gi * di);  // chi1 in-place
            d_d1i[idx] = gi * dr + gr * di;                         // psi1 in-place
          });
          nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_b1x, static_cast<int>(s.nov), d_wc0, naux,
                   0.0, d_wb1, static_cast<int>(s.nov));
          nmr_gemm(dev, 'N', 'T', static_cast<int>(s.nov), naux, naux, 1.0, d_b0, static_cast<int>(s.nov), wc1x, naux,
                   0.0, d_wc1b0, static_cast<int>(s.nov));
          nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_d1r, static_cast<int>(s.nov), d_wc0, naux,
                   0.0, d_chi, static_cast<int>(s.nov));
          nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_d1i, static_cast<int>(s.nov), d_wc0, naux,
                   0.0, d_chi1, static_cast<int>(s.nov));
          parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
            const i64 a = idx % nv64;
            const i64 i = (idx / nv64) % noc64;
            const double d = d_ev[a] - d_eo[i];
            const double inv = 1.0 / (d * d + w2);
            const double gr = d * inv;
            const double gi = w * inv;
            const double chi0 = 2.0 * spin_factor * gr;
            const double wb1 = d_wb1[idx];
            const double wc1b0 = d_wc1b0[idx];
            const double wchi1 = d_chi[idx];
            const double wpsi1 = d_chi1[idx];
            d_b1x[idx] = scale * (chi0 * wb1 - (2.0 * spin_factor * gi) * wc1b0 + wchi1);
            d_yr[idx] = gr * wb1 - 0.5 * gi * wc1b0 + inv2s * wchi1;
            d_yi[idx] = gi * wb1 + 0.5 * gr * wc1b0 - wpsi1;
          });
          download_add(ch[sp].gam1 + x * s.nbuf, d_b1x, s.nbuf);

          nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), +1.0, d_xr, s.nv, d_yr, s.nv, 0.0,
                   d_tvv, s.nv);
          nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), -1.0, d_xi, s.nv, d_yi, s.nv, 1.0,
                   d_tvv, s.nv);
          accum_antisym_row(dev, s.nv, -2.0 * spin_factor * scale, d_tvv, s.d_p1_vv + x * s.nvv);

          transpose_pair_pia_to_ipa_signed(dev, naux, s.noc, s.nv, d_yr, d_yi, -1.0, d_ipa1);
          transpose_pair_pia_to_ipa(dev, naux, s.noc, s.nv, d_xr, d_xi, d_ipa2);
          nmr_gemm(dev, 'T', 'N', s.noc, s.noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
                   static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, s.noc);
          accum_antisym_row(dev, s.noc, +2.0 * spin_factor * scale, d_too, s.d_p1_oo + x * s.noo);
        }
      }
    }
  }

  // Download P0/P1 accumulators and add into caller buffers (Gam0/Gam1 already accumulated on host).
  for (int sp = 0; sp < nspin; ++sp) {
    if (!lms[sp].act) continue;
    auto& s = lms[sp];
    download_add(ch[sp].p0_oo, s.d_p0_oo, s.noo);
    download_add(ch[sp].p0_vv, s.d_p0_vv, s.nvv);
    if (need_mag) {
      download_add(ch[sp].p1_oo, s.d_p1_oo, 3 * s.noo);
      download_add(ch[sp].p1_vv, s.d_p1_vv, 3 * s.nvv);
    }
  }
}

// Fast in-core dRPA + optional xring Piece 2 engine (1 or 2 spin channels, single GPU).
// Automatically dispatches to ib-tiled dRPA or streaming low-memory xring fallback when in-core exceeds GPU arena.
// Adds results into caller's output buffers (caller zeroes outputs once before dispatch).
void drpa_nmr_response_single_gpu(Device& dev, int naux, int nspin, const SpinChanArgs* ch, double spin_factor,
                                  const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                                  int xring_kind, bool need_mag, int max_tile_mb) {
  if (naux <= 0 || nomega <= 0) return;
  bool any_active = false;
  i64 max_nbuf = 0, sum_nbuf = 0;
  int max_noc = 0, max_nv = 0;
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ch[sp].active()) continue;
    any_active = true;
    const i64 nb = static_cast<i64>(naux) * ch[sp].noc * ch[sp].nv;
    max_nbuf = std::max(max_nbuf, nb);
    sum_nbuf += nb;
    max_noc = std::max(max_noc, ch[sp].noc);
    max_nv = std::max(max_nv, ch[sp].nv);
  }
  if (!any_active) return;

  auto& ar = dev.arena();
  const i64 naux64 = naux;
  const i64 nn = naux64 * naux64;
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t oz_res = ozaki_enabled(dev) ? std::min<std::size_t>(avail / 4, 384ULL << 20) : (64ULL << 20);
  const std::size_t per_spin_mult = (xring_kind > 0) ? (need_mag ? 20 : 5) : (need_mag ? 8 : 2);
  const std::size_t scratch_mult = (xring_kind > 0) ? (need_mag ? 22 : 12) : (need_mag ? 10 : 6);
  const std::size_t mat_mult = xring_kind > 0 ? 18 : 10;
  const std::size_t in_core_bytes =
      (per_spin_mult * static_cast<std::size_t>(sum_nbuf) + scratch_mult * static_cast<std::size_t>(max_nbuf) +
       mat_mult * static_cast<std::size_t>(nn)) *
      sizeof(double);

  const bool force_tile = (xring_kind == 0) ? (max_tile_mb < 0) : (max_tile_mb == -2);
  const bool need_tile =
      force_tile || (in_core_bytes + oz_res + (32ULL << 20) > avail) ||
      (max_tile_mb > 0 && in_core_bytes > (static_cast<std::size_t>(max_tile_mb) << 20));
  if (need_tile) {
    if (xring_kind == 0) {
      drpa_nmr_response_tiled_single_gpu(dev, naux, nspin, ch, spin_factor, omegas, weights, nomega, complex_rpa_mode,
                                         need_mag, max_tile_mb);
    } else {
      drpa_xring_nmr_response_lowmem_single_gpu(dev, naux, nspin, ch, spin_factor, omegas, weights, nomega, xring_kind,
                                               need_mag, max_tile_mb);
    }
    return;
  }

  ArenaScope sc(ar);

  struct DevSpin {
    bool act = false;
    int noc = 0, nv = 0;
    i64 nov = 0, nbuf = 0, noo = 0, nvv = 0;
    double* d_eo = nullptr;
    double* d_ev = nullptr;
    double* d_b0 = nullptr;
    double* d_b1 = nullptr;
    double* d_f1_oo = nullptr;
    double* d_f1_vv = nullptr;
    double* d_p0_oo = nullptr;
    double* d_p0_vv = nullptr;
    double* d_gam0 = nullptr;
    double* d_p1_oo = nullptr;
    double* d_p1_vv = nullptr;
    double* d_gam1 = nullptr;
    // Cached per-spin intermediates for xring_kind > 0
    double* d_b0_oc = nullptr;
    double* d_b1_oc = nullptr;
    double* d_xr = nullptr;
    double* d_xi = nullptr;
    double* d_d1r = nullptr;
    double* d_d1i = nullptr;
    double* d_ma0_cached = nullptr;
    double* d_ma1_cached = nullptr;
  };

  DevSpin ds[2];
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ch[sp].active()) continue;
    auto& s = ds[sp];
    s.act = true;
    s.noc = ch[sp].noc;
    s.nv = ch[sp].nv;
    s.nov = static_cast<i64>(s.noc) * s.nv;
    s.nbuf = naux64 * s.nov;
    s.noo = static_cast<i64>(s.noc) * s.noc;
    s.nvv = static_cast<i64>(s.nv) * s.nv;
    s.d_eo = ar.alloc<double>(s.noc);
    s.d_ev = ar.alloc<double>(s.nv);
    s.d_b0 = ar.alloc<double>(s.nbuf);
    s.d_p0_oo = ar.alloc_zero<double>(s.noo);
    s.d_p0_vv = ar.alloc_zero<double>(s.nvv);
    s.d_gam0 = ar.alloc_zero<double>(s.nbuf);
    dev.upload(s.d_eo, ch[sp].eo, static_cast<std::size_t>(s.noc) * sizeof(double));
    dev.upload(s.d_ev, ch[sp].ev, static_cast<std::size_t>(s.nv) * sizeof(double));
    dev.upload(s.d_b0, ch[sp].b0, static_cast<std::size_t>(s.nbuf) * sizeof(double));
    if (need_mag) {
      s.d_b1 = ar.alloc<double>(3 * s.nbuf);
      s.d_f1_oo = ar.alloc<double>(3 * s.noo);
      s.d_f1_vv = ar.alloc<double>(3 * s.nvv);
      s.d_p1_oo = ar.alloc_zero<double>(3 * s.noo);
      s.d_p1_vv = ar.alloc_zero<double>(3 * s.nvv);
      s.d_gam1 = ar.alloc_zero<double>(3 * s.nbuf);
      dev.upload(s.d_b1, ch[sp].b1, static_cast<std::size_t>(3 * s.nbuf) * sizeof(double));
      dev.upload(s.d_f1_oo, ch[sp].f1_oo, static_cast<std::size_t>(3 * s.noo) * sizeof(double));
      dev.upload(s.d_f1_vv, ch[sp].f1_vv, static_cast<std::size_t>(3 * s.nvv) * sizeof(double));
    }
    if (xring_kind > 0) {
      s.d_b0_oc = ar.alloc<double>(s.nbuf);
      transpose_pia_to_oc(dev, naux, s.noc, s.nv, s.d_b0, s.d_b0_oc);
      s.d_xr = ar.alloc<double>(s.nbuf);
      s.d_xi = ar.alloc<double>(s.nbuf);
      if (need_mag) {
        s.d_b1_oc = ar.alloc<double>(3 * s.nbuf);
        for (int x = 0; x < 3; ++x) {
          transpose_pia_to_oc(dev, naux, s.noc, s.nv, s.d_b1 + x * s.nbuf, s.d_b1_oc + x * s.nbuf);
        }
        s.d_d1r = ar.alloc<double>(3 * s.nbuf);
        s.d_d1i = ar.alloc<double>(3 * s.nbuf);
      }
    }
  }

  // Optionally precompute & cache A0 (and A1[3]) once across all nomega when xring_kind > 0 and memory allows!
  if (xring_kind > 0 && max_tile_mb >= 0) {
    for (int sp = 0; sp < nspin; ++sp) {
      if (!ds[sp].act) continue;
      auto& s = ds[sp];
      const std::size_t a_bytes = static_cast<std::size_t>(s.nov * s.nov) * sizeof(double);
      const std::size_t free_now = ar.capacity() - ar.used();
      const std::size_t cap_a = (max_tile_mb > 0) ? std::min(free_now / 4, static_cast<std::size_t>(max_tile_mb) << 20)
                                                  : (free_now / 4);
      if (a_bytes * (need_mag ? 5 : 2) <= cap_a) {
        s.d_ma0_cached = ar.alloc<double>(s.nov * s.nov);
        if (need_mag) s.d_ma1_cached = ar.alloc<double>(3 * s.nov * s.nov);
        ArenaScope sc_a(ar);
        double* d_tmp_a = ar.alloc<double>(s.nov * s.nov);
        nmr_gemm(dev, 'T', 'N', static_cast<int>(s.nov), static_cast<int>(s.nov), naux, 1.0, s.d_b0_oc, naux, s.d_b0_oc,
                 naux, 0.0, d_tmp_a, static_cast<int>(s.nov));
        swap_ab_tile_2d(dev, s.noc, s.noc, s.nv, d_tmp_a, s.d_ma0_cached);
        if (need_mag) {
          for (int x = 0; x < 3; ++x) {
            const double* b1x = s.d_b1_oc + x * s.nbuf;
            nmr_gemm(dev, 'T', 'N', static_cast<int>(s.nov), static_cast<int>(s.nov), naux, 1.0, b1x, naux, s.d_b0_oc,
                     naux, 0.0, d_tmp_a, static_cast<int>(s.nov));
            nmr_gemm(dev, 'T', 'N', static_cast<int>(s.nov), static_cast<int>(s.nov), naux, 1.0, s.d_b0_oc, naux, b1x,
                     naux, 1.0, d_tmp_a, static_cast<int>(s.nov));
            swap_ab_tile_2d(dev, s.noc, s.noc, s.nv, d_tmp_a, s.d_ma1_cached + x * s.nov * s.nov);
          }
        }
      }
    }
  }

  // Shared naux x naux buffers
  double* d_pi0 = ar.alloc<double>(nn);
  double* d_m0 = ar.alloc<double>(nn);
  double* d_wc0 = ar.alloc<double>(nn);
  double* d_work = ar.alloc<double>(nn);
  double* d_pi1_cm = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_wc1_cm = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
  double* d_tmpp = need_mag ? ar.alloc<double>(nn) : nullptr;
  double* d_tmpp2 = need_mag ? ar.alloc<double>(nn) : nullptr;

  double* d_u = (xring_kind > 0) ? ar.alloc<double>(nn) : nullptr;
  double* d_lam = (xring_kind > 0) ? ar.alloc<double>(naux64) : nullptr;
  double* d_dm0 = (xring_kind > 0) ? ar.alloc<double>(nn) : nullptr;
  double* d_lm = (xring_kind > 0) ? ar.alloc<double>(nn) : nullptr;
  double* d_z0_tot = (xring_kind > 0) ? ar.alloc<double>(nn) : nullptr;

  // Shared per-frequency scratch sized to max_nbuf
  double* d_xr_sh = (xring_kind == 0) ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_xi_sh = (xring_kind == 0) ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_chi = ar.alloc<double>(max_nbuf);
  double* d_yr = ar.alloc<double>(max_nbuf);
  double* d_yi = ar.alloc<double>(max_nbuf);
  double* d_d1r_sh = (need_mag && xring_kind == 0) ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_d1i_sh = (need_mag && xring_kind == 0) ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_chi1 = need_mag ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_psi1 = need_mag ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_wb1 = need_mag ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_wc1b0 = need_mag ? ar.alloc<double>(max_nbuf) : nullptr;
  double* d_ipa1 = ar.alloc<double>(2 * max_nbuf);
  double* d_ipa2 = ar.alloc<double>(2 * max_nbuf);
  double* d_tvv = ar.alloc<double>(static_cast<i64>(max_nv) * max_nv);
  double* d_too = ar.alloc<double>(static_cast<i64>(max_noc) * max_noc);

  std::vector<double> h_lam(xring_kind > 0 ? naux : 0);

  for (int m = 0; m < nomega; ++m) {
    const double w = omegas[m];
    const double w2 = w * w;
    const double scale = weights[m] / kTwoPi;
    dev.zero(d_pi0, static_cast<std::size_t>(nn) * sizeof(double));
    if (need_mag) dev.zero(d_pi1_cm, static_cast<std::size_t>(3 * nn) * sizeof(double));

    // Step 1: accumulate Pi0 and Pi1[0..2] over active spin channels
    for (int sp = 0; sp < nspin; ++sp) {
      if (!ds[sp].act) continue;
      auto& s = ds[sp];
      double* xr = (xring_kind > 0) ? s.d_xr : d_xr_sh;
      double* xi = (xring_kind > 0) ? s.d_xi : d_xi_sh;
      const i64 noc64 = s.noc, nv64 = s.nv;
      const double* d_eo = s.d_eo;
      const double* d_ev = s.d_ev;
      const double* d_b0 = s.d_b0;
      parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double d = d_ev[a] - d_eo[i];
        const double inv = 1.0 / (d * d + w2);
        const double gr = d * inv;
        const double gi = w * inv;
        const double b = d_b0[idx];
        xr[idx] = b * gr;
        xi[idx] = b * gi;
        d_chi[idx] = b * (2.0 * spin_factor * gr);
      });
      nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, s.d_b0, static_cast<int>(s.nov), d_chi,
               static_cast<int>(s.nov), 1.0, d_pi0, naux);

      if (need_mag) {
        for (int x = 0; x < 3; ++x) {
          double* d1r = (xring_kind > 0) ? (s.d_d1r + x * s.nbuf) : d_d1r_sh;
          double* d1i = (xring_kind > 0) ? (s.d_d1i + x * s.nbuf) : d_d1i_sh;
          apply_covariant_f1_pair(dev, naux, s.noc, s.nv, xr, xi, s.d_f1_oo + x * s.noo, s.d_f1_vv + x * s.nvv, d_ipa1,
                                  d_ipa2, d1r, d1i);
          parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
            const i64 a = idx % nv64;
            const i64 i = (idx / nv64) % noc64;
            const double d = d_ev[a] - d_eo[i];
            const double inv = 1.0 / (d * d + w2);
            const double gr = d * inv;
            const double gi = w * inv;
            const double dr = d1r[idx], di = d1i[idx];
            d_chi1[idx] = -2.0 * spin_factor * (gr * dr - gi * di);
            d_psi1[idx] = gi * dr + gr * di;
          });
          double* pi1x = d_pi1_cm + x * nn;
          const double* b1x = s.d_b1 + x * s.nbuf;
          if (complex_rpa_mode == 0) {
            nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, d_chi, static_cast<int>(s.nov), b1x,
                     static_cast<int>(s.nov), 0.0, d_tmpp, naux);
            nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, s.d_b0, static_cast<int>(s.nov), d_chi1,
                     static_cast<int>(s.nov), 0.0, d_tmpp2, naux);
            parallel_for(dev, nn, [=] __device__(i64 idx) {
              const i64 p = idx % naux64;
              const i64 q = idx / naux64;
              pi1x[idx] += (d_tmpp[p + q * naux64] - d_tmpp[q + p * naux64]) +
                           0.5 * (d_tmpp2[p + q * naux64] - d_tmpp2[q + p * naux64]);
            });
          } else {
            nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, b1x, static_cast<int>(s.nov), xi,
                     static_cast<int>(s.nov), 0.0, d_tmpp, naux);
            nmr_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(s.nov), 1.0, s.d_b0, static_cast<int>(s.nov), d_psi1,
                     static_cast<int>(s.nov), 0.0, d_tmpp2, naux);
            parallel_for(dev, nn, [=] __device__(i64 idx) {
              const i64 p = idx % naux64;
              const i64 q = idx / naux64;
              pi1x[idx] += (2.0 * spin_factor) * (d_tmpp[p + q * naux64] - d_tmpp[q + p * naux64]) +
                           spin_factor * (d_tmpp2[p + q * naux64] - d_tmpp2[q + p * naux64]);
            });
          }
        }
      }
    }

    // Step 2: M0, Wc0, Wc1 (plus eigendecomposition U, lam if xring_kind > 0!)
    int rm = 0;
    double lam_max = 0.0;
    if (xring_kind == 0) {
      invert_spd_and_wc0(dev, naux, d_pi0, d_work, d_m0, d_wc0);
    } else {
      // Single syevd_real on Pi0 gives BOTH M0 = U (1/(1+lam)) U^T AND dM0 = U dm(lam) U^T = L_m L_m^T!
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 q = idx / naux64;
        d_u[idx] = 0.5 * (d_pi0[p + q * naux64] + d_pi0[q + p * naux64]);
      });
      dense_solver::syevd_real(dev, d_u, naux, d_lam);
      dev.download(h_lam.data(), d_lam, static_cast<std::size_t>(naux) * sizeof(double));
      std::vector<int> keep_cols;
      std::vector<double> sqrt_dm;
      for (int p = 0; p < naux; ++p) {
        if (h_lam[p] < 0.0) h_lam[p] = 0.0;
        lam_max = std::max(lam_max, h_lam[p]);
        const double dmv = dm_val(xring_kind, h_lam[p]);
        if (dmv > 1.0e-14) {
          keep_cols.push_back(p);
          sqrt_dm.push_back(std::sqrt(dmv));
        }
      }
      dev.upload(d_lam, h_lam.data(), static_cast<std::size_t>(naux) * sizeof(double));
      rm = static_cast<int>(keep_cols.size());
      // Build M0 = U diag(1/(1+lam)) U^T and Wc0 = M0 - I
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 q = idx / naux64;
        d_work[idx] = d_u[idx] / (1.0 + d_lam[q]);
      });
      nmr_gemm(dev, 'N', 'T', naux, naux, naux, 1.0, d_work, naux, d_u, naux, 0.0, d_m0, naux);
      parallel_for(dev, nn, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 q = idx / naux64;
        const double sym = 0.5 * (d_m0[p + q * naux64] + d_m0[q + p * naux64]);
        d_m0[idx] = sym;
        d_wc0[idx] = sym - (p == q ? 1.0 : 0.0);
      });
      // Build L_m (naux x rm) and dM0 = L_m @ L_m^T
      if (rm > 0) {
        ArenaScope sc_lm(ar);
        int* d_cols = ar.alloc<int>(rm);
        double* d_sdm = ar.alloc<double>(rm);
        dev.upload(d_cols, keep_cols.data(), static_cast<std::size_t>(rm) * sizeof(int));
        dev.upload(d_sdm, sqrt_dm.data(), static_cast<std::size_t>(rm) * sizeof(double));
        parallel_for(dev, naux64 * rm, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 c = idx / naux64;
          d_lm[idx] = d_u[p + static_cast<i64>(d_cols[c]) * naux64] * d_sdm[c];
        });
        nmr_gemm(dev, 'N', 'T', naux, naux, rm, 1.0, d_lm, naux, d_lm, naux, 0.0, d_dm0, naux);
      } else {
        dev.zero(d_dm0, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }

    if (need_mag) {
      for (int x = 0; x < 3; ++x) {
        const double* pi1x = d_pi1_cm + x * nn;
        double* wc1x = d_wc1_cm + x * nn;
        nmr_gemm(dev, 'N', 'N', naux, naux, naux, 1.0, d_m0, naux, pi1x, naux, 0.0, d_tmpp, naux);
        nmr_gemm(dev, 'N', 'N', naux, naux, naux, -1.0, d_tmpp, naux, d_m0, naux, 0.0, wc1x, naux);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 q = idx / naux64;
          d_tmpp2[idx] = 0.5 * (wc1x[p + q * naux64] - wc1x[q + p * naux64]);
        });
        dev.copy(wc1x, d_tmpp2, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }

    // Step 3: If xring_kind > 0 and Pi0 is non-trivial, accumulate Piece 2 explicit terms + Z0_tot -> add dWc0, dWc1!
    if (xring_kind > 0 && lam_max > 1.0e-14) {
      dev.zero(d_z0_tot, static_cast<std::size_t>(nn) * sizeof(double));
      for (int sp = 0; sp < nspin; ++sp) {
        if (!ds[sp].act) continue;
        auto& s = ds[sp];
        xring_p2_freq_accumulate_spin(dev, naux, s.noc, s.nv, spin_factor, w, scale, need_mag, max_tile_mb, rm, d_lm,
                                      d_dm0, s.d_eo, s.d_ev, s.d_f1_oo, s.d_f1_vv, s.d_b0, s.d_b1, s.d_b0_oc, s.d_b1_oc,
                                      s.d_xr, s.d_xi, s.d_d1r, s.d_d1i, s.d_ma0_cached, s.d_ma1_cached, d_z0_tot,
                                      s.d_p0_oo, s.d_p0_vv, s.d_gam0, s.d_p1_oo, s.d_p1_vv, s.d_gam1);
      }
      xring_add_implicit_dwc(dev, naux, xring_kind, need_mag, h_lam.data(), d_lam, d_u, d_z0_tot, d_pi1_cm, d_wc0,
                             d_wc1_cm);
    }

    // Step 4: Accumulate dRPA (+ implicit xring via modified Wc0, Wc1) into Gam0, P0, Gam1, P1 per active spin!
    for (int sp = 0; sp < nspin; ++sp) {
      if (!ds[sp].act) continue;
      auto& s = ds[sp];
      const i64 noc64 = s.noc, nv64 = s.nv;
      const double* d_eo = s.d_eo;
      const double* d_ev = s.d_ev;
      const double* d_b0 = s.d_b0;
      double* xr = (xring_kind > 0) ? s.d_xr : d_xr_sh;
      double* xi = (xring_kind > 0) ? s.d_xi : d_xi_sh;
      if (xring_kind == 0 && nspin > 1 && ds[0].act && ds[1].act) {
        // Recompute shared xr, xi for EVERY active spin channel (sp=0 was overwritten by sp=1 in Step 1,
        // and sp=1 would otherwise read sp=0's freshly written xr, xi!).
        parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double d = d_ev[a] - d_eo[i];
          const double inv = 1.0 / (d * d + w2);
          const double b = d_b0[idx];
          xr[idx] = b * (d * inv);
          xi[idx] = b * (w * inv);
        });
      }

      // Ground-state Gam0 += scale * chi0 * (Wc0 @ B0)
      nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, s.d_b0, static_cast<int>(s.nov), d_wc0, naux,
               0.0, d_chi, static_cast<int>(s.nov));
      double* d_gam0 = s.d_gam0;
      parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double d = d_ev[a] - d_eo[i];
        d_gam0[idx] += scale * (2.0 * spin_factor * d / (d * d + w2)) * d_chi[idx];
      });

      // Y = Wc0 @ X
      nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, xr, static_cast<int>(s.nov), d_wc0, naux, 0.0,
               d_yr, static_cast<int>(s.nov));
      nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, xi, static_cast<int>(s.nov), d_wc0, naux, 0.0,
               d_yi, static_cast<int>(s.nov));
      // P0_vv += (-2s*scale) * (yr_pa^T xr_pa - yi_pa^T xi_pa)
      nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), +1.0, d_yr, s.nv, xr, s.nv, 0.0, d_tvv,
               s.nv);
      nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), -1.0, d_yi, s.nv, xi, s.nv, 1.0, d_tvv,
               s.nv);
      accum_sym_row(dev, s.nv, -2.0 * spin_factor * scale, d_tvv, s.d_p0_vv);
      // P0_oo += (+2s*scale) * (xr_o yr_o^T - xi_o yi_o^T)
      transpose_pair_pia_to_ipa_signed(dev, naux, s.noc, s.nv, xr, xi, -1.0, d_ipa1);
      transpose_pair_pia_to_ipa(dev, naux, s.noc, s.nv, d_yr, d_yi, d_ipa2);
      nmr_gemm(dev, 'T', 'N', s.noc, s.noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
               static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, s.noc);
      accum_sym_row(dev, s.noc, +2.0 * spin_factor * scale, d_too, s.d_p0_oo);

      if (need_mag) {
        for (int x = 0; x < 3; ++x) {
          const double* wc1x = d_wc1_cm + x * nn;
          const double* b1x = s.d_b1 + x * s.nbuf;
          double* gam1x = s.d_gam1 + x * s.nbuf;
          double* d1r = (xring_kind > 0) ? (s.d_d1r + x * s.nbuf) : d_d1r_sh;
          double* d1i = (xring_kind > 0) ? (s.d_d1i + x * s.nbuf) : d_d1i_sh;
          if (xring_kind == 0) {
            apply_covariant_f1_pair(dev, naux, s.noc, s.nv, xr, xi, s.d_f1_oo + x * s.noo, s.d_f1_vv + x * s.nvv,
                                    d_ipa1, d_ipa2, d1r, d1i);
          }
          parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
            const i64 a = idx % nv64;
            const i64 i = (idx / nv64) % noc64;
            const double d = d_ev[a] - d_eo[i];
            const double inv = 1.0 / (d * d + w2);
            const double gr = d * inv;
            const double gi = w * inv;
            const double dr = d1r[idx], di = d1i[idx];
            d_chi1[idx] = -2.0 * spin_factor * (gr * dr - gi * di);
            d_psi1[idx] = gi * dr + gr * di;
          });
          nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, b1x, static_cast<int>(s.nov), d_wc0, naux,
                   0.0, d_wb1, static_cast<int>(s.nov));
          nmr_gemm(dev, 'N', 'T', static_cast<int>(s.nov), naux, naux, 1.0, s.d_b0, static_cast<int>(s.nov), wc1x, naux,
                   0.0, d_wc1b0, static_cast<int>(s.nov));
          nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_chi1, static_cast<int>(s.nov), d_wc0,
                   naux, 0.0, d_chi, static_cast<int>(s.nov));

          if (complex_rpa_mode == 0) {
            parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
              const i64 a = idx % nv64;
              const i64 i = (idx / nv64) % noc64;
              const double d = d_ev[a] - d_eo[i];
              const double inv = 1.0 / (d * d + w2);
              const double gr = d * inv;
              const double gi = w * inv;
              const double chi0 = 2.0 * spin_factor * gr;
              gam1x[idx] += scale * ((d_wb1[idx] - d_wc1b0[idx]) * chi0 + d_chi[idx]);
              const double ur = b1x[idx] - d1r[idx];
              const double di = d1i[idx];
              d_chi1[idx] = gr * ur + gi * di;  // reuse as x1_r
              d_psi1[idx] = gi * ur - gr * di;  // reuse as x1_i
            });
            nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_chi1, static_cast<int>(s.nov), d_wc0,
                     naux, 0.0, d_yr, static_cast<int>(s.nov));
            nmr_gemm(dev, 'N', 'T', static_cast<int>(s.nov), naux, naux, -0.5, xr, static_cast<int>(s.nov), wc1x, naux,
                     1.0, d_yr, static_cast<int>(s.nov));
            nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_psi1, static_cast<int>(s.nov), d_wc0,
                     naux, 0.0, d_yi, static_cast<int>(s.nov));
            nmr_gemm(dev, 'N', 'T', static_cast<int>(s.nov), naux, naux, -0.5, xi, static_cast<int>(s.nov), wc1x, naux,
                     1.0, d_yi, static_cast<int>(s.nov));
          } else {
            nmr_gemm(dev, 'N', 'N', static_cast<int>(s.nov), naux, naux, 1.0, d_psi1, static_cast<int>(s.nov), d_wc0,
                     naux, 0.0, d_chi1, static_cast<int>(s.nov));
            const double inv2s = 1.0 / (2.0 * spin_factor);
            parallel_for(dev, s.nbuf, [=] __device__(i64 idx) {
              const i64 a = idx % nv64;
              const i64 i = (idx / nv64) % noc64;
              const double d = d_ev[a] - d_eo[i];
              const double inv = 1.0 / (d * d + w2);
              const double gr = d * inv;
              const double gi = w * inv;
              const double chi0 = 2.0 * spin_factor * gr;
              const double wb1 = d_wb1[idx];
              const double wc1b0 = d_wc1b0[idx];
              const double wchi1 = d_chi[idx];
              const double wpsi1 = d_chi1[idx];
              gam1x[idx] += scale * (chi0 * wb1 - (2.0 * spin_factor * gi) * wc1b0 + wchi1);
              d_yr[idx] = gr * wb1 - 0.5 * gi * wc1b0 + inv2s * wchi1;
              d_yi[idx] = gi * wb1 + 0.5 * gr * wc1b0 - wpsi1;
            });
          }

          // P1_vv[x] += (-2s*scale) * (t_vv - t_vv^T)
          nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), +1.0, xr, s.nv, d_yr, s.nv, 0.0, d_tvv,
                   s.nv);
          nmr_gemm(dev, 'N', 'T', s.nv, s.nv, static_cast<int>(naux64 * noc64), -1.0, xi, s.nv, d_yi, s.nv, 1.0, d_tvv,
                   s.nv);
          accum_antisym_row(dev, s.nv, -2.0 * spin_factor * scale, d_tvv, s.d_p1_vv + x * s.nvv);

          // P1_oo[x] += (+2s*scale) * (t_oo - t_oo^T)
          transpose_pair_pia_to_ipa_signed(dev, naux, s.noc, s.nv, d_yr, d_yi, -1.0, d_ipa1);
          transpose_pair_pia_to_ipa(dev, naux, s.noc, s.nv, xr, xi, d_ipa2);
          nmr_gemm(dev, 'T', 'N', s.noc, s.noc, static_cast<int>(2 * naux64 * nv64), 1.0, d_ipa1,
                   static_cast<int>(2 * naux64 * nv64), d_ipa2, static_cast<int>(2 * naux64 * nv64), 0.0, d_too, s.noc);
          accum_antisym_row(dev, s.noc, +2.0 * spin_factor * scale, d_too, s.d_p1_oo + x * s.noo);
        }
      }
    }
  }

  // Download and add into caller output buffers
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ds[sp].act) continue;
    auto& s = ds[sp];
    auto add_down = [&](double* dst, const double* d_src, i64 cnt) {
      std::vector<double> tmp(static_cast<std::size_t>(cnt));
      dev.download(tmp.data(), d_src, static_cast<std::size_t>(cnt) * sizeof(double));
      for (i64 k = 0; k < cnt; ++k) dst[k] += tmp[k];
    };
    add_down(ch[sp].p0_oo, s.d_p0_oo, s.noo);
    add_down(ch[sp].p0_vv, s.d_p0_vv, s.nvv);
    add_down(ch[sp].gam0, s.d_gam0, s.nbuf);
    if (need_mag) {
      add_down(ch[sp].p1_oo, s.d_p1_oo, 3 * s.noo);
      add_down(ch[sp].p1_vv, s.d_p1_vv, 3 * s.nvv);
      add_down(ch[sp].gam1, s.d_gam1, 3 * s.nbuf);
    }
  }
}

// Multi-GPU frequency-node sharding dispatcher for 1 or 2 spin channels.
void drpa_nmr_dispatch(Device& root, int naux, int nspin, SpinChanArgs* ch, double spin_factor, const double* omegas,
                       const double* weights, int nomega, int complex_rpa_mode, int xring_mode, bool need_mag,
                       int max_tile_mb, const RpaDistribution* dist) {
  LDFT_REQUIRE(complex_rpa_mode == 0 || complex_rpa_mode == 1,
               "gto_rpa_nmr: invalid complex_rpa_mode " << complex_rpa_mode);
  const int xring_kind = (xring_mode == kNmrXringSosex || xring_mode == kNmrXringSosexPiece2)
                             ? 1
                             : ((xring_mode == kNmrXringAxk || xring_mode == kNmrXringAxkPiece2) ? 2 : 0);
  const bool include_p1 = (xring_mode == kNmrXringSosex || xring_mode == kNmrXringAxk);
  LDFT_REQUIRE(xring_mode == kNmrXringNone || xring_kind > 0, "gto_rpa_nmr: invalid xring_mode " << xring_mode);
  LDFT_REQUIRE(xring_kind == 0 || complex_rpa_mode == 1,
               "gto_rpa_nmr: xring_mode != 0 requires exact Casida complex_rpa_mode = 1");

  // Zero caller outputs once
  for (int sp = 0; sp < nspin; ++sp) {
    if (!ch[sp].active()) continue;
    zero_outputs(naux, ch[sp].noc, ch[sp].nv, need_mag, ch[sp].p0_oo, ch[sp].p0_vv, ch[sp].gam0, ch[sp].p1_oo,
                 ch[sp].p1_vv, ch[sp].gam1);
  }

  // Frequency-node integration (single GPU or multi-GPU RpaDistribution)
  if (nomega > 0) {
    const int req_ranks = (dist && dist->size > 1) ? dist->size : 1;
    if (req_ranks <= 1 || nomega == 1) {
      const double t0 = now_sec();
      drpa_nmr_response_single_gpu(root, naux, nspin, ch, spin_factor, omegas, weights, nomega, complex_rpa_mode,
                                   xring_kind, need_mag, max_tile_mb);
      const double dt = now_sec() - t0;
      if (dist && dist->size >= 1) {
        for (int r = 0; r < dist->size; ++r) {
          if (dist->layout) {
            dist->layout[4 * r + 0] = (r == 0) ? root.id() : dist->gpus[r];
            dist->layout[4 * r + 1] = (r == 0) ? 0 : nomega;
            dist->layout[4 * r + 2] = (r == 0) ? nomega : 0;
            dist->layout[4 * r + 3] = static_cast<int>(sizeof(double));
          }
          if (dist->compute) dist->compute[r] = (r == 0) ? dt : 0.0;
        }
      }
    } else {
      LDFT_REQUIRE(dist->gpus && dist->gpus[0] == root.id(),
                   "gto_rpa_nmr: RpaDistribution gpus[0] must match root Device id");
      const int nrank = std::min(req_ranks, nomega);
      std::vector<int> ids(dist->gpus, dist->gpus + nrank);
      std::vector<int> first(nrank, 0), count(nrank, 0);
      const int base = nomega / nrank;
      const int rem = nomega % nrank;
      int cur = 0;
      for (int r = 0; r < nrank; ++r) {
        first[r] = cur;
        count[r] = base + (r < rem ? 1 : 0);
        cur += count[r];
      }

      // Compute reasonable worker arena size per rank (respecting duplicate GPU IDs like [0, 0])
      i64 sum_nbuf = 0, max_nbuf = 0;
      for (int sp = 0; sp < nspin; ++sp) {
        if (!ch[sp].active()) continue;
        const i64 nb = static_cast<i64>(naux) * ch[sp].noc * ch[sp].nv;
        sum_nbuf += nb;
        max_nbuf = std::max(max_nbuf, nb);
      }
      const std::size_t nn_b = static_cast<std::size_t>(naux) * naux * sizeof(double);
      const std::size_t est_need =
          ((need_mag ? 16ULL : 6ULL) * static_cast<std::size_t>(sum_nbuf) +
           (need_mag ? 12ULL : 6ULL) * static_cast<std::size_t>(max_nbuf)) *
              sizeof(double) +
          24ULL * nn_b + (256ULL << 20);

      // Rank-private host output buffers for r = 1..nrank-1
      struct RankOut {
        std::vector<double> p0_oo[2], p0_vv[2], gam0[2], p1_oo[2], p1_vv[2], gam1[2];
        SpinChanArgs ch_r[2];
        double elapsed = 0.0;
      };
      std::vector<RankOut> rout(nrank);
      for (int r = 1; r < nrank; ++r) {
        for (int sp = 0; sp < nspin; ++sp) {
          rout[r].ch_r[sp] = ch[sp];
          if (!ch[sp].active()) continue;
          const std::size_t noo = static_cast<std::size_t>(ch[sp].noc) * ch[sp].noc;
          const std::size_t nvv = static_cast<std::size_t>(ch[sp].nv) * ch[sp].nv;
          const std::size_t nb = static_cast<std::size_t>(naux) * ch[sp].noc * ch[sp].nv;
          rout[r].p0_oo[sp].assign(noo, 0.0);
          rout[r].p0_vv[sp].assign(nvv, 0.0);
          rout[r].gam0[sp].assign(nb, 0.0);
          rout[r].ch_r[sp].p0_oo = rout[r].p0_oo[sp].data();
          rout[r].ch_r[sp].p0_vv = rout[r].p0_vv[sp].data();
          rout[r].ch_r[sp].gam0 = rout[r].gam0[sp].data();
          if (need_mag) {
            rout[r].p1_oo[sp].assign(3 * noo, 0.0);
            rout[r].p1_vv[sp].assign(3 * nvv, 0.0);
            rout[r].gam1[sp].assign(3 * nb, 0.0);
            rout[r].ch_r[sp].p1_oo = rout[r].p1_oo[sp].data();
            rout[r].ch_r[sp].p1_vv = rout[r].p1_vv[sp].data();
            rout[r].ch_r[sp].gam1 = rout[r].gam1[sp].data();
          }
        }
      }

      RankThreads team(ids, std::vector<Comm*>(nrank));
      std::vector<std::unique_ptr<Device>> wdevs(nrank);
      std::vector<std::size_t> wbytes(nrank, 0);
      team.run([&](int r) {
        if (r == 0) return;
        std::size_t free_b = 0, tot_b = 0;
        LDFT_CUDA(gpuMemGetInfo(&free_b, &tot_b));
        const std::size_t reserve = std::min<std::size_t>(tot_b / 8, 512ULL << 20);
        const std::size_t copies = static_cast<std::size_t>(std::count(ids.begin() + 1, ids.end(), ids[r]));
        const std::size_t avail_r = (free_b > reserve) ? ((free_b - reserve) / std::max<std::size_t>(1, copies)) : 0;
        wbytes[r] = std::min(std::max<std::size_t>(est_need, 128ULL << 20), avail_r);
        LDFT_REQUIRE(wbytes[r] >= (32ULL << 20), "gto_rpa_nmr: insufficient VRAM for response worker on GPU " << ids[r]);
      });

      team.run([&](int r) {
        if (r > 0) {
          wdevs[r].reset(Device::acquire(wbytes[r]));
          propagate_precision_nmr(root, *wdevs[r]);
        }
      });

      std::exception_ptr err;
      try {
        team.run([&](int r) {
          Device& d = (r == 0) ? root : *wdevs[r];
          SpinChanArgs* c_ptr = (r == 0) ? ch : rout[r].ch_r;
          const double t0 = now_sec();
          drpa_nmr_response_single_gpu(d, naux, nspin, c_ptr, spin_factor, omegas + first[r], weights + first[r],
                                       count[r], complex_rpa_mode, xring_kind, need_mag, max_tile_mb);
          d.sync();
          rout[r].elapsed = now_sec() - t0;
        });
      } catch (...) {
        err = std::current_exception();
      }

      team.run([&](int r) {
        if (r > 0 && wdevs[r]) Device::release(wdevs[r].release());
      });
      if (err) std::rethrow_exception(err);

      // Sum worker outputs into rank 0 caller buffers
      for (int r = 1; r < nrank; ++r) {
        for (int sp = 0; sp < nspin; ++sp) {
          if (!ch[sp].active()) continue;
          const std::size_t noo = static_cast<std::size_t>(ch[sp].noc) * ch[sp].noc;
          const std::size_t nvv = static_cast<std::size_t>(ch[sp].nv) * ch[sp].nv;
          const std::size_t nb = static_cast<std::size_t>(naux) * ch[sp].noc * ch[sp].nv;
          for (std::size_t k = 0; k < noo; ++k) ch[sp].p0_oo[k] += rout[r].p0_oo[sp][k];
          for (std::size_t k = 0; k < nvv; ++k) ch[sp].p0_vv[k] += rout[r].p0_vv[sp][k];
          for (std::size_t k = 0; k < nb; ++k) ch[sp].gam0[k] += rout[r].gam0[sp][k];
          if (need_mag) {
            for (std::size_t k = 0; k < 3 * noo; ++k) ch[sp].p1_oo[k] += rout[r].p1_oo[sp][k];
            for (std::size_t k = 0; k < 3 * nvv; ++k) ch[sp].p1_vv[k] += rout[r].p1_vv[sp][k];
            for (std::size_t k = 0; k < 3 * nb; ++k) ch[sp].gam1[k] += rout[r].gam1[sp][k];
          }
        }
      }

      // Populate RpaDistribution telemetry
      for (int r = 0; r < dist->size; ++r) {
        if (dist->layout) {
          dist->layout[4 * r + 0] = dist->gpus[r];
          dist->layout[4 * r + 1] = (r < nrank) ? first[r] : nomega;
          dist->layout[4 * r + 2] = (r < nrank) ? count[r] : 0;
          dist->layout[4 * r + 3] = static_cast<int>(sizeof(double));
        }
        if (dist->compute) dist->compute[r] = (r < nrank) ? rout[r].elapsed : 0.0;
      }
    }
  }

  // Piece 1 (bare unregularized 2nd-order exchange EX2 = 1/2 I): shard across dist->gpus when xring_mode in {1, 2}!
  // RKS (spin_factor == 2.0): c_os = -1.0, c_ss = +1.0 => E_EX2 = +sum (ia|jb)(ib|ja)/D
  // UKS (spin_factor == 1.0): c_os = -0.5, c_ss = +0.5 per spin channel => E_EX2_sigma = +0.5 sum (ia|jb)(ib|ja)/D
  if (include_p1) {
    const double c_ss_p1 = 0.5 * spin_factor;
    const double c_os_p1 = -c_ss_p1;
    // Pass GPU list without overwriting frequency-node telemetry already populated in dist->layout / dist->compute.
    const RpaDistribution p1_dist{dist ? dist->size : 0, dist ? dist->gpus : nullptr, nullptr, nullptr};
    const RpaDistribution* p1_dist_ptr = (dist && dist->size > 1 && dist->gpus) ? &p1_dist : nullptr;
    for (int sp = 0; sp < nspin; ++sp) {
      if (!ch[sp].active()) continue;
      const std::size_t noo = static_cast<std::size_t>(ch[sp].noc) * ch[sp].noc;
      const std::size_t nvv = static_cast<std::size_t>(ch[sp].nv) * ch[sp].nv;
      const std::size_t nb = static_cast<std::size_t>(naux) * ch[sp].noc * ch[sp].nv;
      std::vector<double> t_p0_oo(noo, 0.0), t_p0_vv(nvv, 0.0), t_gam0(nb, 0.0);
      std::vector<double> t_p1_oo(need_mag ? 3 * noo : 0, 0.0);
      std::vector<double> t_p1_vv(need_mag ? 3 * nvv : 0, 0.0);
      std::vector<double> t_gam1(need_mag ? 3 * nb : 0, 0.0);
      mp2_nmr_response_ex(root, naux, ch[sp].noc, ch[sp].nv, ch[sp].b0, ch[sp].b1, ch[sp].eo, ch[sp].ev, ch[sp].f1_oo,
                          ch[sp].f1_vv, c_os_p1, c_ss_p1, kNmrMp2RegNone, 0.0, need_mag, max_tile_mb, t_p0_oo.data(),
                          t_p0_vv.data(), t_gam0.data(), need_mag ? t_p1_oo.data() : nullptr,
                          need_mag ? t_p1_vv.data() : nullptr, need_mag ? t_gam1.data() : nullptr, p1_dist_ptr);
      for (std::size_t k = 0; k < noo; ++k) ch[sp].p0_oo[k] += t_p0_oo[k];
      for (std::size_t k = 0; k < nvv; ++k) ch[sp].p0_vv[k] += t_p0_vv[k];
      for (std::size_t k = 0; k < nb; ++k) ch[sp].gam0[k] += t_gam0[k];
      if (need_mag) {
        for (std::size_t k = 0; k < 3 * noo; ++k) ch[sp].p1_oo[k] += t_p1_oo[k];
        for (std::size_t k = 0; k < 3 * nvv; ++k) ch[sp].p1_vv[k] += t_p1_vv[k];
        for (std::size_t k = 0; k < 3 * nb; ++k) ch[sp].gam1[k] += t_gam1[k];
      }
    }
  }
}

}  // namespace nmr_detail

// ---------------------------------------------------------------------------
// Public API implementations
// ---------------------------------------------------------------------------

void mp2_nmr_response_ex(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                         const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv, double c_os,
                         double c_ss, int reg_mode, double reg_param, bool need_mag, int max_tile_mb, double* p0_oo,
                         double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                         const RpaDistribution* dist) {
  LDFT_REQUIRE(reg_mode >= kNmrMp2RegNone && reg_mode <= kNmrMp2RegSigma2P2,
               "gto_rpa_nmr: invalid reg_mode " << reg_mode);
  LDFT_REQUIRE(reg_param >= 0.0, "gto_rpa_nmr: negative reg_param");
  nmr_detail::zero_outputs(naux, noc, nv, need_mag, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1);
  if (naux <= 0 || noc <= 0 || nv <= 0 || (c_os == 0.0 && c_ss == 0.0)) return;
  if (c_os == 0.0 && noc < 2) return;

  if (nmr_detail::is_sorted_asc(eo_act, noc) && nmr_detail::is_sorted_asc(ev, nv)) {
    nmr_detail::mp2_nmr_response_sorted(dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss,
                                        reg_mode, reg_param, need_mag, max_tile_mb, p0_oo, p0_vv, gam0, p1_oo, p1_vv,
                                        gam1, dist);
    return;
  }

  const auto po = nmr_detail::argsort_asc(eo_act, noc);
  const auto pv = nmr_detail::argsort_asc(ev, nv);
  const std::size_t nbuf = static_cast<std::size_t>(naux) * noc * nv;
  const std::size_t noo = static_cast<std::size_t>(noc) * noc;
  const std::size_t nvv = static_cast<std::size_t>(nv) * nv;
  std::vector<double> eo_s(noc), ev_s(nv), b0_s(nbuf), p0_oo_s(noo), p0_vv_s(nvv), gam0_s(nbuf);
  for (int i = 0; i < noc; ++i) eo_s[i] = eo_act[po[i]];
  for (int a = 0; a < nv; ++a) ev_s[a] = ev[pv[a]];
  nmr_detail::permute_b_pia(b0_ia, b0_s.data(), naux, noc, nv, po, pv, false);

  std::vector<double> b1_s, f1_oo_s, f1_vv_s, p1_oo_s, p1_vv_s, gam1_s;
  if (need_mag) {
    b1_s.resize(3 * nbuf);
    f1_oo_s.resize(3 * noo);
    f1_vv_s.resize(3 * nvv);
    p1_oo_s.resize(3 * noo);
    p1_vv_s.resize(3 * nvv);
    gam1_s.resize(3 * nbuf);
    for (int x = 0; x < 3; ++x) {
      nmr_detail::permute_b_pia(b1_ia + x * nbuf, b1_s.data() + x * nbuf, naux, noc, nv, po, pv, false);
      nmr_detail::permute_mat_2d(f1_oo + x * noo, f1_oo_s.data() + x * noo, noc, po, false);
      nmr_detail::permute_mat_2d(f1_vv + x * nvv, f1_vv_s.data() + x * nvv, nv, pv, false);
    }
  }
  nmr_detail::mp2_nmr_response_sorted(
      dev, naux, noc, nv, b0_s.data(), need_mag ? b1_s.data() : nullptr, eo_s.data(), ev_s.data(),
      need_mag ? f1_oo_s.data() : nullptr, need_mag ? f1_vv_s.data() : nullptr, c_os, c_ss, reg_mode, reg_param,
      need_mag, max_tile_mb, p0_oo_s.data(), p0_vv_s.data(), gam0_s.data(), need_mag ? p1_oo_s.data() : nullptr,
      need_mag ? p1_vv_s.data() : nullptr, need_mag ? gam1_s.data() : nullptr, dist);

  nmr_detail::permute_mat_2d(p0_oo_s.data(), p0_oo, noc, po, true);
  nmr_detail::permute_mat_2d(p0_vv_s.data(), p0_vv, nv, pv, true);
  nmr_detail::permute_b_pia(gam0_s.data(), gam0, naux, noc, nv, po, pv, true);
  if (need_mag) {
    for (int x = 0; x < 3; ++x) {
      nmr_detail::permute_mat_2d(p1_oo_s.data() + x * noo, p1_oo + x * noo, noc, po, true);
      nmr_detail::permute_mat_2d(p1_vv_s.data() + x * nvv, p1_vv + x * nvv, nv, pv, true);
      nmr_detail::permute_b_pia(gam1_s.data() + x * nbuf, gam1 + x * nbuf, naux, noc, nv, po, pv, true);
    }
  }
}

void mp2_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                      const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv, double c_os,
                      double c_ss, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv,
                      double* gam1, int max_tile_mb) {
  mp2_nmr_response_ex(dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, kNmrMp2RegNone, 0.0,
                      /*need_mag=*/true, max_tile_mb, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, nullptr);
}

void mp2_os_ab_nmr_response(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                            const double* eo_a, const double* ev_a, const double* f1_oo_a, const double* f1_vv_a,
                            int noc_b, int nv_b, const double* b0_b, const double* b1_b, const double* eo_b,
                            const double* ev_b, const double* f1_oo_b, const double* f1_vv_b, double c_os,
                            int reg_mode, double reg_param, bool need_mag, int max_tile_mb, double* p0_oo_a,
                            double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b, double* gam0_b,
                            double* p1_oo_a, double* p1_vv_a, double* gam1_a, double* p1_oo_b, double* p1_vv_b,
                            double* gam1_b, const RpaDistribution* dist) {
  LDFT_REQUIRE(reg_mode >= kNmrMp2RegNone && reg_mode <= kNmrMp2RegSigma2P2,
               "gto_rpa_nmr: invalid reg_mode " << reg_mode);
  LDFT_REQUIRE(reg_param >= 0.0, "gto_rpa_nmr: negative reg_param");
  nmr_detail::zero_outputs(naux, noc_a, nv_a, need_mag, p0_oo_a, p0_vv_a, gam0_a, p1_oo_a, p1_vv_a, gam1_a);
  nmr_detail::zero_outputs(naux, noc_b, nv_b, need_mag, p0_oo_b, p0_vv_b, gam0_b, p1_oo_b, p1_vv_b, gam1_b);
  if (naux <= 0 || noc_a <= 0 || nv_a <= 0 || noc_b <= 0 || nv_b <= 0 || c_os == 0.0) return;

  if (nmr_detail::is_sorted_asc(eo_a, noc_a) && nmr_detail::is_sorted_asc(ev_a, nv_a) &&
      nmr_detail::is_sorted_asc(eo_b, noc_b) && nmr_detail::is_sorted_asc(ev_b, nv_b)) {
    nmr_detail::mp2_os_ab_nmr_response_sorted(dev, naux, noc_a, nv_a, b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a, noc_b,
                                              nv_b, b0_b, b1_b, eo_b, ev_b, f1_oo_b, f1_vv_b, c_os, reg_mode, reg_param,
                                              need_mag, max_tile_mb, p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
                                              p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b, dist);
    return;
  }

  const auto po_a = nmr_detail::argsort_asc(eo_a, noc_a);
  const auto pv_a = nmr_detail::argsort_asc(ev_a, nv_a);
  const auto po_b = nmr_detail::argsort_asc(eo_b, noc_b);
  const auto pv_b = nmr_detail::argsort_asc(ev_b, nv_b);
  const std::size_t nbuf_a = static_cast<std::size_t>(naux) * noc_a * nv_a;
  const std::size_t nbuf_b = static_cast<std::size_t>(naux) * noc_b * nv_b;
  const std::size_t noo_a = static_cast<std::size_t>(noc_a) * noc_a;
  const std::size_t nvv_a = static_cast<std::size_t>(nv_a) * nv_a;
  const std::size_t noo_b = static_cast<std::size_t>(noc_b) * noc_b;
  const std::size_t nvv_b = static_cast<std::size_t>(nv_b) * nv_b;

  std::vector<double> eo_as(noc_a), ev_as(nv_a), b0_as(nbuf_a), p0_oo_as(noo_a), p0_vv_as(nvv_a), gam0_as(nbuf_a);
  std::vector<double> eo_bs(noc_b), ev_bs(nv_b), b0_bs(nbuf_b), p0_oo_bs(noo_b), p0_vv_bs(nvv_b), gam0_bs(nbuf_b);
  for (int i = 0; i < noc_a; ++i) eo_as[i] = eo_a[po_a[i]];
  for (int a = 0; a < nv_a; ++a) ev_as[a] = ev_a[pv_a[a]];
  for (int i = 0; i < noc_b; ++i) eo_bs[i] = eo_b[po_b[i]];
  for (int a = 0; a < nv_b; ++a) ev_bs[a] = ev_b[pv_b[a]];
  nmr_detail::permute_b_pia(b0_a, b0_as.data(), naux, noc_a, nv_a, po_a, pv_a, false);
  nmr_detail::permute_b_pia(b0_b, b0_bs.data(), naux, noc_b, nv_b, po_b, pv_b, false);

  std::vector<double> b1_as, f1_oo_as, f1_vv_as, p1_oo_as, p1_vv_as, gam1_as;
  std::vector<double> b1_bs, f1_oo_bs, f1_vv_bs, p1_oo_bs, p1_vv_bs, gam1_bs;
  if (need_mag) {
    b1_as.resize(3 * nbuf_a);
    f1_oo_as.resize(3 * noo_a);
    f1_vv_as.resize(3 * nvv_a);
    p1_oo_as.resize(3 * noo_a);
    p1_vv_as.resize(3 * nvv_a);
    gam1_as.resize(3 * nbuf_a);
    b1_bs.resize(3 * nbuf_b);
    f1_oo_bs.resize(3 * noo_b);
    f1_vv_bs.resize(3 * nvv_b);
    p1_oo_bs.resize(3 * noo_b);
    p1_vv_bs.resize(3 * nvv_b);
    gam1_bs.resize(3 * nbuf_b);
    for (int x = 0; x < 3; ++x) {
      nmr_detail::permute_b_pia(b1_a + x * nbuf_a, b1_as.data() + x * nbuf_a, naux, noc_a, nv_a, po_a, pv_a, false);
      nmr_detail::permute_mat_2d(f1_oo_a + x * noo_a, f1_oo_as.data() + x * noo_a, noc_a, po_a, false);
      nmr_detail::permute_mat_2d(f1_vv_a + x * nvv_a, f1_vv_as.data() + x * nvv_a, nv_a, pv_a, false);
      nmr_detail::permute_b_pia(b1_b + x * nbuf_b, b1_bs.data() + x * nbuf_b, naux, noc_b, nv_b, po_b, pv_b, false);
      nmr_detail::permute_mat_2d(f1_oo_b + x * noo_b, f1_oo_bs.data() + x * noo_b, noc_b, po_b, false);
      nmr_detail::permute_mat_2d(f1_vv_b + x * nvv_b, f1_vv_bs.data() + x * nvv_b, nv_b, pv_b, false);
    }
  }
  nmr_detail::mp2_os_ab_nmr_response_sorted(
      dev, naux, noc_a, nv_a, b0_as.data(), need_mag ? b1_as.data() : nullptr, eo_as.data(), ev_as.data(),
      need_mag ? f1_oo_as.data() : nullptr, need_mag ? f1_vv_as.data() : nullptr, noc_b, nv_b, b0_bs.data(),
      need_mag ? b1_bs.data() : nullptr, eo_bs.data(), ev_bs.data(), need_mag ? f1_oo_bs.data() : nullptr,
      need_mag ? f1_vv_bs.data() : nullptr, c_os, reg_mode, reg_param, need_mag, max_tile_mb, p0_oo_as.data(),
      p0_vv_as.data(), gam0_as.data(), p0_oo_bs.data(), p0_vv_bs.data(), gam0_bs.data(),
      need_mag ? p1_oo_as.data() : nullptr, need_mag ? p1_vv_as.data() : nullptr, need_mag ? gam1_as.data() : nullptr,
      need_mag ? p1_oo_bs.data() : nullptr, need_mag ? p1_vv_bs.data() : nullptr, need_mag ? gam1_bs.data() : nullptr,
      dist);

  nmr_detail::permute_mat_2d(p0_oo_as.data(), p0_oo_a, noc_a, po_a, true);
  nmr_detail::permute_mat_2d(p0_vv_as.data(), p0_vv_a, nv_a, pv_a, true);
  nmr_detail::permute_b_pia(gam0_as.data(), gam0_a, naux, noc_a, nv_a, po_a, pv_a, true);
  nmr_detail::permute_mat_2d(p0_oo_bs.data(), p0_oo_b, noc_b, po_b, true);
  nmr_detail::permute_mat_2d(p0_vv_bs.data(), p0_vv_b, nv_b, pv_b, true);
  nmr_detail::permute_b_pia(gam0_bs.data(), gam0_b, naux, noc_b, nv_b, po_b, pv_b, true);
  if (need_mag) {
    for (int x = 0; x < 3; ++x) {
      nmr_detail::permute_mat_2d(p1_oo_as.data() + x * noo_a, p1_oo_a + x * noo_a, noc_a, po_a, true);
      nmr_detail::permute_mat_2d(p1_vv_as.data() + x * nvv_a, p1_vv_a + x * nvv_a, nv_a, pv_a, true);
      nmr_detail::permute_b_pia(gam1_as.data() + x * nbuf_a, gam1_a + x * nbuf_a, naux, noc_a, nv_a, po_a, pv_a, true);
      nmr_detail::permute_mat_2d(p1_oo_bs.data() + x * noo_b, p1_oo_b + x * noo_b, noc_b, po_b, true);
      nmr_detail::permute_mat_2d(p1_vv_bs.data() + x * nvv_b, p1_vv_b + x * nvv_b, nv_b, pv_b, true);
      nmr_detail::permute_b_pia(gam1_bs.data() + x * nbuf_b, gam1_b + x * nbuf_b, naux, noc_b, nv_b, po_b, pv_b, true);
    }
  }
}

void drpa_nmr_response_ex(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                          const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                          const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                          int xring_mode, bool need_mag, int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0,
                          double* p1_oo, double* p1_vv, double* gam1, const RpaDistribution* dist) {
  nmr_detail::SpinChanArgs ch[1];
  ch[0] = {noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1};
  nmr_detail::drpa_nmr_dispatch(dev, naux, 1, ch, /*spin_factor=*/2.0, omegas, weights, nomega, complex_rpa_mode,
                                xring_mode, need_mag, max_tile_mb, dist);
}

void drpa_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                       const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                       const double* omegas, const double* weights, int nomega, double* p0_oo, double* p0_vv,
                       double* gam0, double* p1_oo, double* p1_vv, double* gam1) {
  drpa_nmr_response_ex(dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights, nomega,
                       /*complex_rpa_mode=*/0, /*xring_mode=*/kNmrXringNone, /*need_mag=*/true, /*max_tile_mb=*/0,
                       p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, nullptr);
}

void drpa_nmr_response_uks(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                           const double* eo_a, const double* ev_a, const double* f1_oo_a, const double* f1_vv_a,
                           int noc_b, int nv_b, const double* b0_b, const double* b1_b, const double* eo_b,
                           const double* ev_b, const double* f1_oo_b, const double* f1_vv_b, const double* omegas,
                           const double* weights, int nomega, int complex_rpa_mode, int xring_mode, bool need_mag,
                           int max_tile_mb, double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b,
                           double* p0_vv_b, double* gam0_b, double* p1_oo_a, double* p1_vv_a, double* gam1_a,
                           double* p1_oo_b, double* p1_vv_b, double* gam1_b, const RpaDistribution* dist) {
  nmr_detail::SpinChanArgs ch[2];
  ch[0] = {noc_a, nv_a, b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a, p0_oo_a, p0_vv_a, gam0_a, p1_oo_a, p1_vv_a, gam1_a};
  ch[1] = {noc_b, nv_b, b0_b, b1_b, eo_b, ev_b, f1_oo_b, f1_vv_b, p0_oo_b, p0_vv_b, gam0_b, p1_oo_b, p1_vv_b, gam1_b};
  nmr_detail::drpa_nmr_dispatch(dev, naux, 2, ch, /*spin_factor=*/1.0, omegas, weights, nomega, complex_rpa_mode,
                                xring_mode, need_mag, max_tile_mb, dist);
}

}  // namespace ldft::gto
