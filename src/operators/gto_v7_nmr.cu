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
#include <future>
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

inline bool v7_nmr_f32_enabled() {
  const char* env = std::getenv("LOUPDFT_V7_NMR_F32");
  return env && std::atoi(env) != 0;
}

// Opt-in 24-bit FP32 SIMT contraction with FP64 accumulation (activated when ozaki_slices == -2).
// Leaves default FP64 / Ozaki paths bit-identical and falls back cleanly if arena room is tight.
inline bool v7_gemm_f32(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                        const double* b, int ldb, double beta, double* c, int ldc) {
  const i64 ra = (ta == 'N') ? m : k, ca = (ta == 'N') ? k : m;
  const i64 rb = (tb == 'N') ? k : n, cb = (tb == 'N') ? n : k;
  const i64 na = ra * ca, nb = rb * cb, nc = static_cast<i64>(m) * n;
  auto& ar = dev.arena();
  const std::size_t need = static_cast<std::size_t>(na + nb + nc) * sizeof(float) + (2ULL << 20);
  if (ar.used() + need > ar.capacity()) return false;
  ArenaScope sc(ar);
  float* fa = ar.alloc<float>(na);
  float* fb = ar.alloc<float>(nb);
  float* fc = ar.alloc<float>(nc);
  const i64 lda64 = lda, ldb64 = ldb, ldc64 = ldc, m64 = m;
  parallel_for(dev, na, [=] __device__(i64 idx) {
    fa[idx] = static_cast<float>(a[(idx % ra) + (idx / ra) * lda64]);
  });
  parallel_for(dev, nb, [=] __device__(i64 idx) {
    fb[idx] = static_cast<float>(b[(idx % rb) + (idx / rb) * ldb64]);
  });
  gemm_batched(dev, ta, tb, m, n, k, static_cast<float>(alpha), fa, static_cast<int>(ra), 0,
               fb, static_cast<int>(rb), 0, 0.0f, fc, m, 0, 1);
  if (beta == 0.0) {
    parallel_for(dev, nc, [=] __device__(i64 idx) {
      c[(idx % m64) + (idx / m64) * ldc64] = static_cast<double>(fc[idx]);
    });
  } else if (beta == 1.0) {
    parallel_for(dev, nc, [=] __device__(i64 idx) {
      c[(idx % m64) + (idx / m64) * ldc64] += static_cast<double>(fc[idx]);
    });
  } else {
    parallel_for(dev, nc, [=] __device__(i64 idx) {
      double& dst = c[(idx % m64) + (idx / m64) * ldc64];
      dst = beta * dst + static_cast<double>(fc[idx]);
    });
  }
  return true;
}

template <bool Auxiliary = false>
inline void v7_gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                    const double* b, int ldb, double beta, double* c, int ldc, int ozaki_slices) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (ozaki_slices == -2 && v7_gemm_f32(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) return;
  // Only specialize products below the common Ozaki threshold. Larger contractions
  // keep both explicit slice requests and the default gemm_f64 policy.
  if constexpr (Auxiliary) {
    if (static_cast<double>(m) * n * k < 16777216.0) {
      gemm_small_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      return;
    }
  }
  const int sl = (ozaki_slices == -1) ? 9 : ozaki_slices;
  if (sl >= 2 && sl <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) >= 16777216.0) {
    if (dgemm_ozaki_kchunk(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, sl)) return;
  }
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// 7-slice Ozaki-I (~1e-13 accuracy, 28 vs 36 INT8 GEMMs -> 1.29x faster) for well-conditioned
// 1st-order magnetic response contractions while keeping ground-state energies at full 8-slice precision.
inline int nmr_mag_oz(Device& dev, int oz) {
  if (oz != 0 || !ozaki_enabled(dev)) return oz;
  if (const char* env = std::getenv("LOUPDFT_NMR_MAG_OZ"); env && *env) return std::atoi(env);
  return 7;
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

// Split-complex strided-batched real-GEMM dispatch (for in-place PIA eo1 @ U0 with zero IPA transpose).
inline void v7_cgemm_batched_split(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* ar,
                                   const double* ai, int lda, i64 stride_a, const double* br, const double* bi, int ldb,
                                   i64 stride_b, double beta, double* cr, double* ci, int ldc, i64 stride_c,
                                   int batch) {
  if (m <= 0 || n <= 0 || k <= 0 || batch <= 0) return;
  gemm_batched(dev, ta, tb, m, n, k, alpha, ar, lda, stride_a, br, ldb, stride_b, beta, cr, ldc, stride_c, batch);
  if (ai && bi) {
    gemm_batched(dev, ta, tb, m, n, k, -alpha, ai, lda, stride_a, bi, ldb, stride_b, 1.0, cr, ldc, stride_c, batch);
  }
  if (ci) {
    if (ai && bi) {
      gemm_batched(dev, ta, tb, m, n, k, alpha, ar, lda, stride_a, bi, ldb, stride_b, beta, ci, ldc, stride_c, batch);
      gemm_batched(dev, ta, tb, m, n, k, alpha, ai, lda, stride_a, br, ldb, stride_b, 1.0, ci, ldc, stride_c, batch);
    } else if (ai) {
      gemm_batched(dev, ta, tb, m, n, k, alpha, ai, lda, stride_a, br, ldb, stride_b, beta, ci, ldc, stride_c, batch);
    } else if (bi) {
      gemm_batched(dev, ta, tb, m, n, k, alpha, ar, lda, stride_a, bi, ldb, stride_b, beta, ci, ldc, stride_c, batch);
    } else if (beta == 0.0) {
      dev.zero(ci, static_cast<std::size_t>(stride_c) * batch * sizeof(double));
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
  const int cpu_max_n = ozaki_enabled(dev) ? 6144 : 2048;
  if (host_lapack::available() && n <= cpu_max_n) {
    std::vector<double> h_a(static_cast<std::size_t>(nn));
    dev.download(h_a.data(), d_a, h_a.size() * sizeof(double));
    const int info = host_lapack::syevd_batch(n, 1, h_a.data(), nn, h_w.data(), n);
    LDFT_REQUIRE(info == 0, "gto_v7_nmr: host_lapack::syevd_batch failed with info " << info);
    dev.upload(d_a, h_a.data(), h_a.size() * sizeof(double));
    dev.upload(d_w, h_w.data(), h_w.size() * sizeof(double));
  } else {
    dense_solver::syevd_real(dev, d_a, n, d_w);
    dev.download(h_w.data(), d_w, h_w.size() * sizeof(double));
  }
}

// Complete-pivoted Cholesky factorization Pi0 = L L^T (L is n x r_out, column-major) via LAPACK dpstrf
// (Higham, 1990; Lucas, LAPACK WN 161). Handles rank-deficient PSD Pi0 cleanly without inversion and is
// ~4x faster than CPU dsyevd. The caller checks LAPACK availability and size before staging Pi0.
inline int pivot_pi0(int n, std::vector<double>& h_a, std::vector<double>& h_l) {
  const i64 n64 = n;
  double dmax = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = h_a[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * n];
    if (d > dmax) dmax = d;
    for (int j = i + 1; j < n; ++j) {
      const double s = 0.5 * (h_a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] +
                              h_a[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * n]);
      h_a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] = s;
      h_a[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * n] = s;
    }
  }
  const double tol = 1.0e-14 * std::max(dmax, 1.0);
  std::vector<int> h_piv(static_cast<std::size_t>(n), 0);
  int rank = 0;
  const int rc = host_lapack::pstrf_lower(n, h_a.data(), h_piv.data(), rank, tol);
  if (rc < 0 || rank < 0 || rank > n) return -1;
  if (rank == 0) return 0;
  h_l.assign(n64 * rank, 0.0);
  for (int col = 0; col < rank; ++col) {
    const double* src_col = h_a.data() + static_cast<std::size_t>(col) * n;
    double* dst_col = h_l.data() + static_cast<std::size_t>(col) * n;
    for (int row = col; row < n; ++row) {
      dst_col[h_piv[static_cast<std::size_t>(row)]] = src_col[row];
    }
  }
  return rank;
}

inline bool factor_psd_pivchol(Device& dev, int n, const double* d_pi0, double* d_lmat, int& r_out) {
  const int cpu_max_n = ozaki_enabled(dev) ? 6144 : 2048;
  if (!host_lapack::has_pstrf() || n <= 0 || n > cpu_max_n) return false;
  std::vector<double> h_a(static_cast<std::size_t>(n) * n);
  dev.download(h_a.data(), d_pi0, h_a.size() * sizeof(double));
  std::vector<double> h_l;
  r_out = pivot_pi0(n, h_a, h_l);
  if (r_out > 0) dev.upload(d_lmat, h_l.data(), h_l.size() * sizeof(double));
  return r_out >= 0;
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

inline void add_ipa_to_pia(Device& dev, int naux, int noc, int nv, const double* src_ipa, double* dst) {
  const i64 nv64 = nv, noc64 = noc, naux64 = naux;
  const i64 npv = naux64 * nv64;
  parallel_for(dev, npv * noc64, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    dst[idx] += src_ipa[(a + nv64 * p) + npv * i];
  });
}

// Column-major occupied product sum_{P,a} (Ar_i Br_j - Ai_i Bi_j) from PIA inputs.
// Below the Ozaki minimum output dimension, split each long dot across blocks
// and reduce in fixed order rather than packing IPA for two tiny-output GEMMs.
inline void occupied_product(Device& dev, int naux, int noc, int nv, const double* ar, const double* br,
                             const double* ai, const double* bi, double* tmp_a, double* tmp_b,
                             double* out, int oz) {
  const i64 o = noc, v = nv;
  if (noc < 16) {
    reduce_rows_tiled_k<1>(dev, o * o, naux * v, [=] __device__(i64 row, i64 k, double* acc) {
      const i64 base = k + (k / v) * ((o - 1) * v);
      const i64 i = base + (row % o) * v;
      const i64 j = base + (row / o) * v;
      acc[0] += ar[i] * br[j] - ai[i] * bi[j];
    }, out);
    return;
  }
  const int k = static_cast<int>(naux * v);
  transpose_pia_to_ipa(dev, naux, noc, nv, ar, tmp_a);
  transpose_pia_to_ipa(dev, naux, noc, nv, br, tmp_b);
  v7_gemm(dev, 'T', 'N', noc, noc, k, +1.0, tmp_a, k, tmp_b, k, 0.0, out, noc, oz);
  transpose_pia_to_ipa(dev, naux, noc, nv, ai, tmp_a);
  transpose_pia_to_ipa(dev, naux, noc, nv, bi, tmp_b);
  v7_gemm(dev, 'T', 'N', noc, noc, k, -1.0, tmp_a, k, tmp_b, k, 1.0, out, noc, oz);
}

// Covariant F1 action on a single tensor d_a in PIA layout (d_foo_row, d_fvv_row in C-order row-major):
//   d_out = -(A @ f1_vv^T) + (f1_oo^T @ A), using only 1*nbuf each for d_ipa_in and d_ipa_out.
inline void apply_covariant_f1_single(Device& dev, int naux, int noc, int nv, const double* d_a,
                                      const double* d_foo_row, const double* d_fvv_row, double* d_ipa_in,
                                      double* d_ipa_out, double* d_out, int ozaki_slices) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  v7_gemm(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, -1.0, d_fvv_row, nv, d_a, nv, 0.0, d_out, nv,
          ozaki_slices);
  if (noc > 0) {
    transpose_pia_to_ipa(dev, naux, noc, nv, d_a, d_ipa_in);
    v7_gemm(dev, 'N', 'T', static_cast<int>(naux64 * nv64), noc, noc, 1.0, d_ipa_in, static_cast<int>(naux64 * nv64),
            d_foo_row, noc, 0.0, d_ipa_out, static_cast<int>(naux64 * nv64), ozaki_slices);
    add_ipa_to_pia(dev, naux, noc, nv, d_ipa_out, d_out);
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
  if (fabs(x) < 1.0e-2) {
    double xp[11];
    xp[0] = 1.0;
    for (int m = 1; m <= 10; ++m) xp[m] = xp[m - 1] * x;
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      double s = 0.0;
      double binom = 1.0;
      double sgn = (k & 1) ? 1.0 : -1.0;  // (-1)^(k+1)
#pragma unroll
      for (int m = 0; m <= 10; ++m) {
        s += (sgn * binom / static_cast<double>(m + k + 2)) * xp[m];
        sgn = -sgn;
        binom = binom * static_cast<double>(m + k + 1) / static_cast<double>(m + 1);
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
  if (fabs(x) < 1.0e-2) {
    double xp[11];
    xp[0] = 1.0;
    for (int m = 1; m <= 10; ++m) xp[m] = xp[m - 1] * x;
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      double s = 0.0;
      double binom = 1.0;
      double sgn = (k & 1) ? -1.0 : 1.0;  // (-1)^k
#pragma unroll
      for (int m = 0; m <= 10; ++m) {
        s += (sgn * binom / static_cast<double>(m + k + 3)) * xp[m];
        sgn = -sgn;
        binom = binom * static_cast<double>(m + k + 1) / static_cast<double>(m + 1);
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
// Part A ralda_mode == 2: Unified C^inf shifted-SiLU smooth-X spectral jets
//   f(x) = g(p_sh(x)),  g(p) = 1 - ln(1+p)/p,
//   p_sh(x) = x / (1 + exp(-(x + kDysonSmoothShift) / kDysonSmoothEps))
// Matching dyson_f_scalar in gto_dyson_rpa.cu to full FP64 precision!
// ---------------------------------------------------------------------------

LDFT_HD inline void g_dyson_jet7(double p, double c[7]) {
  if (fabs(p) < 1.0e-2) {
    double pp[12];
    pp[0] = 1.0;
    for (int m = 1; m <= 11; ++m) pp[m] = pp[m - 1] * p;
    {
      double s0 = 0.0;
      double sgn = 1.0;
#pragma unroll
      for (int n = 1; n <= 11; ++n) {
        s0 += (sgn / static_cast<double>(n + 1)) * pp[n];
        sgn = -sgn;
      }
      c[0] = s0;
    }
#pragma unroll
    for (int k = 1; k < 7; ++k) {
      double s = 0.0;
      double binom = 1.0;
      double sgn = ((k - 1) & 1) ? -1.0 : 1.0;
#pragma unroll
      for (int m = 0; m <= 10; ++m) {
        s += (sgn * binom / static_cast<double>(m + k + 1)) * pp[m];
        sgn = -sgn;
        binom = binom * static_cast<double>(m + k + 1) / static_cast<double>(m + 1);
      }
      c[k] = s;
    }
    return;
  }
  double L[7];
  L[0] = log1p(p);
  const double inv_u = 1.0 / (1.0 + p);
  double pu = inv_u;
  for (int k = 1; k < 7; ++k) {
    L[k] = ((k & 1) ? pu : -pu) / static_cast<double>(k);
    pu *= inv_u;
  }
  double invp[7];
  const double ip = 1.0 / p;
  double pp = ip;
  for (int k = 0; k < 7; ++k) {
    invp[k] = (k & 1) ? -pp : pp;
    pp *= ip;
  }
  double prod[7];
  jet_mul7(L, invp, prod);
  for (int k = 0; k < 7; ++k) c[k] = -prod[k];
  c[0] += 1.0;
}

LDFT_HD inline void compose_jet7(const double g_j[7], const double p_j[7], double out[7]) {
  double dp[7];
  dp[0] = 0.0;
  for (int k = 1; k < 7; ++k) dp[k] = p_j[k];
  out[0] = g_j[0];
  for (int k = 1; k < 7; ++k) out[k] = 0.0;
  double pw[7] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int m = 1; m < 7; ++m) {
    double nxt[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = m; k < 7; ++k) {
      double s = 0.0;
      for (int j = 1; j <= k - m + 1; ++j) s += dp[j] * pw[k - j];
      nxt[k] = s;
    }
    for (int k = 0; k < 7; ++k) {
      pw[k] = nxt[k];
      out[k] += g_j[m] * pw[k];
    }
  }
}

LDFT_HD inline void p_sh_jet7(double x, double p[7]) {
  const double t = (x + kDysonSmoothShift) / kDysonSmoothEps;
  if (t > 42.0) {
    p[0] = x;
    p[1] = 1.0;
    for (int k = 2; k < 7; ++k) p[k] = 0.0;
    return;
  }
  if (t < -42.0) {
    for (int k = 0; k < 7; ++k) p[k] = 0.0;
    return;
  }
  double sig0;
  if (t >= 0.0) {
    sig0 = 1.0 / (1.0 + exp(-t));
  } else {
    const double et = exp(t);
    sig0 = et / (1.0 + et);
  }
  double st[7];
  st[0] = sig0;
  for (int k = 1; k < 7; ++k) {
    double conv = 0.0;
    for (int j = 0; j < k; ++j) conv += st[j] * st[k - 1 - j];
    st[k] = (st[k - 1] - conv) / static_cast<double>(k);
  }
  const double inv_e = 1.0 / kDysonSmoothEps;
  double sx[7];
  double pe = 1.0;
  for (int k = 0; k < 7; ++k) {
    sx[k] = st[k] * pe;
    pe *= inv_e;
  }
  p[0] = x * sx[0];
  for (int k = 1; k < 7; ++k) p[k] = x * sx[k] + sx[k - 1];
}

LDFT_HD inline void f_sh_jet7(double x, double c[7]) {
  const double t = (x + kDysonSmoothShift) / kDysonSmoothEps;
  if (t > 42.0) {
    g_dyson_jet7(x, c);
    return;
  }
  if (t < -42.0) {
    for (int k = 0; k < 7; ++k) c[k] = 0.0;
    return;
  }
  double pj[7], gj[7];
  p_sh_jet7(x, pj);
  g_dyson_jet7(pj[0], gj);
  compose_jet7(gj, pj, c);
}

LDFT_HD inline double f_sh_val(double x) {
  const double t = (x + kDysonSmoothShift) / kDysonSmoothEps;
  double p;
  if (t > 42.0) {
    p = x;
  } else if (t < -42.0) {
    return 0.0;
  } else if (t >= 0.0) {
    p = x / (1.0 + exp(-t));
  } else {
    const double et = exp(t);
    p = x * (et / (1.0 + et));
  }
  if (fabs(p) < 1.0e-5) return 0.5 * p - (1.0 / 3.0) * p * p + 0.25 * p * p * p - 0.2 * p * p * p * p;
  return 1.0 - log1p(p) / p;
}

LDFT_HD inline void q_sh_jet7(double x, double c[7]) {
  // For |x| < 0.05 * shift (4.2e-5), (x + shift)/eps >= 39.9 -> p_sh(x) == x to FP64 precision -> q(x) = -h(x).
  if (fabs(x) < 0.05 * kDysonSmoothShift) {
    double hj[7];
    h_jet(x, hj);
    for (int k = 0; k < 7; ++k) c[k] = -hj[k];
    return;
  }
  double fj[7], invx[7];
  f_sh_jet7(x, fj);
  const double ix = 1.0 / x;
  double px = ix;
  for (int k = 0; k < 7; ++k) {
    invx[k] = (k & 1) ? -px : px;
    px *= ix;
  }
  jet_mul7(fj, invx, c);
}

LDFT_HD inline double q_sh_val(double x) {
  if (fabs(x) < 0.05 * kDysonSmoothShift) {
    double hj[7];
    h_jet(x, hj);
    return -hj[0];
  }
  return f_sh_val(x) / x;
}

LDFT_HD inline void r_sh_jet7(double x, double c[7]) {
  // For |x| < 0.05 * shift, p_sh(x) == x -> r(x) = (f(x) - 0.5*x)/x^2 = -eta1(x).
  if (fabs(x) < 0.05 * kDysonSmoothShift) {
    double ej[7];
    eta1_jet(x, ej);
    for (int k = 0; k < 7; ++k) c[k] = -ej[k];
    return;
  }
  double fj[7], invx2[7];
  f_sh_jet7(x, fj);
  fj[0] -= 0.5 * x;
  fj[1] -= 0.5;
  const double ix = 1.0 / x;
  double px = ix * ix;
  for (int k = 0; k < 7; ++k) {
    invx2[k] = ((k & 1) ? -1.0 : 1.0) * static_cast<double>(k + 1) * px;
    px *= ix;
  }
  jet_mul7(fj, invx2, c);
}

LDFT_HD inline double r_sh_val(double x) {
  if (fabs(x) < 0.05 * kDysonSmoothShift) {
    double ej[7];
    eta1_jet(x, ej);
    return -ej[0];
  }
  return (f_sh_val(x) - 0.5 * x) / (x * x);
}

LDFT_HD inline double sh_interval_scale(double lo, double hi) {
  // Pure right branch (lo >= -0.02*shift => t >= 41.16 => p_sh(x) == x to FP64 precision)
  if (lo >= -0.02 * kDysonSmoothShift) {
    const double ax = fabs(lo);
    return (ax > 1.0) ? ax : 1.0;
  }
  // Pure left zero branch (hi <= -2.02*shift => t <= -42.84 => p_sh(x) == 0 to FP64 precision)
  if (hi <= -2.02 * kDysonSmoothShift) {
    const double ax = fabs(hi);
    return (ax > 1.0) ? ax : 1.0;
  }
  // Interval overlaps the sigmoid transition zone [-2.02*shift, -0.02*shift]: scale is kDysonSmoothEps!
  return kDysonSmoothEps;
}

LDFT_HD inline double f_sh_dd1(double a, double b) {
  const double lo = (a < b) ? a : b;
  const double hi = (a < b) ? b : a;
  const double sc = sh_interval_scale(lo, hi);
  if (hi - lo > 1.0e-2 * sc) return (f_sh_val(a) - f_sh_val(b)) / (a - b);
  const double x0 = 0.5 * (a + b);
  const double hh = 0.5 * (a - b);
  const double h2 = hh * hh;
  double c[7];
  f_sh_jet7(x0, c);
  return c[1] + h2 * (c[3] + h2 * c[5]);
}

LDFT_HD inline double q_sh_dd1(double a, double b) {
  const double lo = (a < b) ? a : b;
  const double hi = (a < b) ? b : a;
  const double sc = sh_interval_scale(lo, hi);
  if (hi - lo > 1.0e-2 * sc) return (q_sh_val(a) - q_sh_val(b)) / (a - b);
  const double x0 = 0.5 * (a + b);
  const double hh = 0.5 * (a - b);
  const double h2 = hh * hh;
  double c[7];
  q_sh_jet7(x0, c);
  return c[1] + h2 * (c[3] + h2 * c[5]);
}

LDFT_HD inline double r_sh_dd1(double a, double b) {
  const double lo = (a < b) ? a : b;
  const double hi = (a < b) ? b : a;
  const double sc = sh_interval_scale(lo, hi);
  if (hi - lo > 1.0e-2 * sc) return (r_sh_val(a) - r_sh_val(b)) / (a - b);
  const double x0 = 0.5 * (a + b);
  const double hh = 0.5 * (a - b);
  const double h2 = hh * hh;
  double c[7];
  r_sh_jet7(x0, c);
  return c[1] + h2 * (c[3] + h2 * c[5]);
}

// Sorted close triples only. Keep the centroid expansion and its evaluation order:
// a difference of two cached first differences is ill-conditioned here.
LDFT_HD inline double r_sh_dd2_close(double u, double v, double w) {
  const double x0 = (u + v + w) / 3.0;
  const double al = u - x0, be = v - x0, ga = w - x0;
  const double e2 = al * be + al * ga + be * ga;
  const double e3 = al * be * ga;
  double cj[7];
  r_sh_jet7(x0, cj);
  return cj[2] - cj[4] * e2 + cj[5] * e3 + cj[6] * (e2 * e2);
}

// Block-per-pair kernel for near-degenerate pairs (p < q) in Dyson ralda_mode == 2 2nd Daleckii-Krein D2_anti:
//   d2a[p, q] += sum_{t in act_t} r_sh_dd2(x[p], x[t], x[q]) * (y1[p, t] * m0[t, q] + m0[p, t] * y1[t, q]).
__global__ LDFT_HIP_BOUNDS(256) void dyson_sh_dd2_near_kernel(
    int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list, int rdim, int n_act_t,
    const int* __restrict__ act_t, const double* __restrict__ xval, const double* __restrict__ y1,
    const double* __restrict__ m0, const double* __restrict__ bnd, const double* __restrict__ dd1,
    double* __restrict__ d2a) {
  __shared__ double smem[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 n = rdim;
  if (bnd[p + static_cast<i64>(q) * n] + bnd[q + static_cast<i64>(p) * n] <= 1.0e-28) return;
  const double xp = xval[p];
  const double xq = xval[q];
  const double dpq = dd1[p + q * n];
  double acc = 0.0;
  for (int idx = threadIdx.x; idx < n_act_t; idx += blockDim.x) {
    const i64 t = act_t[idx];
    // Y1 is skew and M0 symmetric. Keep the original factor order, read contiguous columns.
    const double term = -y1[t + p * n] * m0[t + q * n] + m0[t + p * n] * y1[t + q * n];
    if (term == 0.0) continue;
    const double xt = xval[t];
    const double u = xt < xp ? xt : xp;
    const double w = xt > xq ? xt : xq;
    double weight;
    if (w - u <= 2.0e-2 * sh_interval_scale(u, w)) {
      weight = r_sh_dd2_close(u, xt < xp ? xp : (xt > xq ? xq : xt), w);
    } else {
      // p,q is itself near, so a separated t lies outside [p,q].
      const double diff = xt < xp ? dpq - dd1[t + p * n] : dd1[t + q * n] - dpq;
      weight = diff / (w - u);
    }
    acc += weight * term;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = smem[0];
    d2a[p + static_cast<i64>(q) * n] += val;
    d2a[q + static_cast<i64>(p) * n] -= val;
  }
}

// Exact zero-approximation accelerator for the 2nd Daleckii-Krein near-degenerate sum:
//   D2[p, q] += sum_t phi^[2](x_p, x_t, x_q) * (Y1[p, t] M0[t, q] + M0[p, t] Y1[t, q]).
// For the contiguous small-eigenvalue cluster S = [s_lo, s_hi) with 0 <= x_i <= 0.999e-2, both
// h(x) (mode 0, off=2) and r_sh(x) = -eta1(x) (mode 2, off=3, t >= 42 => p_sh(x) == x to 53 bits)
// equal sum_{n=0}^{10} ((-1)^(n+1)/(n+off)) x^n to < 5e-18. Hence for (p, q, t) in S^3:
//   phi^[2](x_p, x_t, x_q) = sum_{j=0}^8 x_t^j * Q_j(x_p, x_q),
// collapsing O(|S|^3) scalar calls into <= 9 O(|S|^3) GEMMs T_j = (Y1_SS diag(x_S^j)) M0_SS (using
// Y1_SS diag(x_S^j) M0_SS + M0_SS diag(x_S^j) Y1_SS = T_j - T_j^T since Y1^T = -Y1, M0^T = +M0).
// For t outside S, reuse the symmetric first-difference matrix at the same frequency.
struct NearDd2Plan {
  int s_lo = 0;
  int s_hi = 0;
  int ns = 0;
  double max_x_s = 0.0;
  std::vector<double> h_eig_s;
  int n_act_R = 0;
  int* d_act_R = nullptr;
  int l_hi = 0;
  int nl = 0;
  int npairs_L = 0;
  int* d_pl_L = nullptr;
  int* d_ql_L = nullptr;
  int n_act_notL = 0;
  int* d_act_notL = nullptr;
  int npairs = 0;
  int* d_pl = nullptr;
  int* d_ql = nullptr;
  int n_act_all = 0;
  int* d_act_all = nullptr;
  double* d_abs_c0 = nullptr;
  double* d_abs_y1 = nullptr;
  double* d_bnd = nullptr;
};

inline void build_near_dd2_plan(Device& dev, int r_cur, const std::vector<double>& h_eig, const double* d_c0t,
                                bool is_mode2, NearDd2Plan& plan) {
  plan = NearDd2Plan{};
  if (r_cur <= 1) return;
  auto& ar = dev.arena();
  const i64 r64 = r_cur;
  const i64 rr = r64 * r64;

  // Identify contiguous small-analytic cluster S = [s_lo, s_hi).
  // For mode 0: 0.0 <= x <= 0.999e-2.
  // For mode 2: -0.019*kDysonSmoothShift (-1.596e-5) <= x <= 0.998e-2, where (x + shift)/eps >= 41.2
  // so p_sh(x) == x and r_sh(x) == -eta1(x) to < 1.3e-18, and every pair in S x S satisfies
  // hi - lo <= 0.9996e-2 < 1.0e-2 * sh_interval_scale(lo, hi).
  const double s_min = is_mode2 ? (-0.019 * kDysonSmoothShift) : 0.0;
  const double s_max = is_mode2 ? 0.998e-2 : 0.999e-2;
  int s_lo = 0;
  while (s_lo < r_cur && h_eig[static_cast<std::size_t>(s_lo)] < s_min) ++s_lo;
  int s_hi = s_lo;
  while (s_hi < r_cur && h_eig[static_cast<std::size_t>(s_hi)] <= s_max) ++s_hi;
  const bool use_poly = (s_hi - s_lo >= 16);
  if (use_poly) {
    plan.s_lo = s_lo;
    plan.s_hi = s_hi;
    plan.ns = s_hi - s_lo;
    plan.max_x_s =
        std::max(std::fabs(h_eig[static_cast<std::size_t>(s_lo)]), std::fabs(h_eig[static_cast<std::size_t>(s_hi - 1)]));
    plan.h_eig_s.assign(h_eig.begin() + s_lo, h_eig.begin() + s_hi);
  }

  // For mode 2, identify pure left zero-branch cluster L = [0, l_hi) with x <= -2.02*kDysonSmoothShift,
  // where f_sh(x) == 0 to < 1e-18 so r_sh(x) = -0.5/x and r_sh^[2](a, b, c) = -0.5/(a*b*c) exactly (rank-1).
  int l_hi = 0;
  if (is_mode2) {
    while (l_hi < r_cur && h_eig[static_cast<std::size_t>(l_hi)] <= -2.02 * kDysonSmoothShift) ++l_hi;
  }

  // Collect near-degenerate pairs (p < q) inside L x L and residual pairs NOT in S x S.
  std::vector<int> p_L, q_L, p_list, q_list;
  for (int p = 0; p < r_cur; ++p) {
    const double xp = h_eig[static_cast<std::size_t>(p)];
    for (int q = p + 1; q < r_cur; ++q) {
      if (use_poly && p >= s_lo && q < s_hi) continue;
      const double xq = h_eig[static_cast<std::size_t>(q)];
      const double lo = (xp < xq) ? xp : xq;
      const double hi = (xp < xq) ? xq : xp;
      const double sc = is_mode2 ? sh_interval_scale(lo, hi) : ((lo > 1.0) ? lo : 1.0);
      if (hi - lo <= 1.0e-2 * sc) {
        if (is_mode2 && l_hi >= 16 && q < l_hi) {
          p_L.push_back(p);
          q_L.push_back(q);
        } else {
          p_list.push_back(p);
          q_list.push_back(q);
        }
      }
    }
  }
  const bool use_L = is_mode2 && (l_hi >= 16) && (p_L.size() >= 16);
  if (use_L) {
    plan.l_hi = l_hi;
    plan.nl = l_hi;
    plan.npairs_L = static_cast<int>(p_L.size());
  } else if (!p_L.empty()) {
    p_list.insert(p_list.end(), p_L.begin(), p_L.end());
    q_list.insert(q_list.end(), q_L.begin(), q_L.end());
  }
  plan.npairs = static_cast<int>(p_list.size());
  if (!use_poly && !use_L && plan.npairs == 0) return;

  std::vector<double> h_m0(static_cast<std::size_t>(rr));
  dev.download(h_m0.data(), d_c0t, h_m0.size() * sizeof(double));
  std::vector<int> act_all, act_R, act_notL;
  act_all.reserve(static_cast<std::size_t>(r_cur));
  for (int t = 0; t < r_cur; ++t) {
    bool active = (!is_mode2 && h_eig[static_cast<std::size_t>(t)] > 1.0e-14);
    if (!active) {
      for (int q = 0; q < r_cur; ++q) {
        if (std::abs(h_m0[static_cast<std::size_t>(t) + static_cast<std::size_t>(q) * r_cur]) > 1.0e-28) {
          active = true;
          break;
        }
      }
    }
    if (active) {
      act_all.push_back(t);
      if (use_poly && (t < s_lo || t >= s_hi)) act_R.push_back(t);
      if (use_L && t >= l_hi) act_notL.push_back(t);
    }
  }
  plan.n_act_all = static_cast<int>(act_all.size());
  plan.n_act_R = static_cast<int>(act_R.size());
  plan.n_act_notL = static_cast<int>(act_notL.size());

  const bool need_scalar_R = use_poly && (plan.n_act_R > 0);
  const bool need_L_notL = use_L && (plan.n_act_notL > 0);
  const bool need_residual = (plan.npairs > 0) && (plan.n_act_all > 0);
  if (need_scalar_R || need_L_notL || need_residual) {
    plan.d_abs_c0 = ar.alloc<double>(rr);
    plan.d_abs_y1 = ar.alloc<double>(rr);
    plan.d_bnd = ar.alloc<double>(rr);
    double* d_ac0 = plan.d_abs_c0;
    parallel_for(dev, rr, [=] __device__(i64 idx) { d_ac0[idx] = fabs(d_c0t[idx]); });
  }
  if (need_scalar_R) {
    plan.d_act_R = ar.alloc<int>(plan.n_act_R);
    dev.upload(plan.d_act_R, act_R.data(), static_cast<std::size_t>(plan.n_act_R) * sizeof(int));
  }
  if (use_L) {
    plan.d_pl_L = ar.alloc<int>(plan.npairs_L);
    plan.d_ql_L = ar.alloc<int>(plan.npairs_L);
    dev.upload(plan.d_pl_L, p_L.data(), static_cast<std::size_t>(plan.npairs_L) * sizeof(int));
    dev.upload(plan.d_ql_L, q_L.data(), static_cast<std::size_t>(plan.npairs_L) * sizeof(int));
    if (need_L_notL) {
      plan.d_act_notL = ar.alloc<int>(plan.n_act_notL);
      dev.upload(plan.d_act_notL, act_notL.data(), static_cast<std::size_t>(plan.n_act_notL) * sizeof(int));
    }
  }
  if (need_residual) {
    plan.d_pl = ar.alloc<int>(plan.npairs);
    plan.d_ql = ar.alloc<int>(plan.npairs);
    plan.d_act_all = ar.alloc<int>(plan.n_act_all);
    dev.upload(plan.d_pl, p_list.data(), static_cast<std::size_t>(plan.npairs) * sizeof(int));
    dev.upload(plan.d_ql, q_list.data(), static_cast<std::size_t>(plan.npairs) * sizeof(int));
    dev.upload(plan.d_act_all, act_all.data(), static_cast<std::size_t>(plan.n_act_all) * sizeof(int));
  }
}

inline void apply_near_dd2(Device& dev, int r_cur, bool is_mode2, const NearDd2Plan& plan, const double* d_lam,
                           const double* d_dd1, const double* d_r1, const double* d_c0t, double* d_r2, double* d_r3,
                           double* d_r4, int oz) {
  constexpr auto v7_gemm = v7_nmr_detail::v7_gemm<true>;
  const i64 r64 = r_cur;
  const i64 rr = r64 * r64;
  const bool need_scalar_R = (plan.ns >= 16) && (plan.n_act_R > 0);
  const bool use_L = is_mode2 && (plan.nl >= 16) && (plan.npairs_L > 0);
  const bool need_L_notL = use_L && (plan.n_act_notL > 0);
  const bool need_residual = (plan.npairs > 0) && (plan.n_act_all > 0);

  // 1) Exact 9-GEMM polynomial contraction for all (p, q, t) in S^3 (error < 5e-18), with exact
  //    inner-dimension pruning dropping modes with |x_t|^j < 1e-17 (collapses j >= 3 GEMMs by 5-20x).
  if (plan.ns >= 16) {
    const int s_lo = plan.s_lo;
    const int ns = plan.ns;
    const i64 ns64 = ns;
    double xp_pow_max = 1.0;
    for (int j = 0; j <= 8; ++j) {
      if (j > 0) xp_pow_max *= plan.max_x_s;
      if (j > 0 && xp_pow_max < 1.0e-18) break;
      int z_lo = 0, z_hi = 0;
      if (j >= 1 && static_cast<int>(plan.h_eig_s.size()) == ns) {
        const double x_cut = std::pow(1.0e-17, 1.0 / static_cast<double>(j));
        while (z_lo < ns && plan.h_eig_s[static_cast<std::size_t>(z_lo)] <= -x_cut) ++z_lo;
        z_hi = z_lo;
        while (z_hi < ns && plan.h_eig_s[static_cast<std::size_t>(z_hi)] < x_cut) ++z_hi;
      }
      const int k_act = z_lo + (ns - z_hi);
      if (k_act == 0) continue;
      if (j >= 1 && k_act <= ns / 2) {
        const i64 ka64 = k_act;
        double* d_c0_sub = d_r2 + ns64 * ka64;
        parallel_for(dev, ns64 * ka64, [=] __device__(i64 idx) {
          const i64 p = idx % ns64;
          const i64 c = idx / ns64;
          const i64 t_loc = (c < z_lo) ? c : (z_hi + (c - z_lo));
          const double xt = d_lam[s_lo + t_loc];
          double pw = xt;
          for (int e = 1; e < j; ++e) pw *= xt;
          d_r2[idx] = d_r1[(s_lo + p) + (s_lo + t_loc) * r64] * pw;
          d_c0_sub[c + p * ka64] = d_c0t[(s_lo + t_loc) + (s_lo + p) * r64];
        });
        v7_gemm(dev, 'N', 'N', ns, ns, k_act, 1.0, d_r2, ns, d_c0_sub, k_act, 0.0, d_r3, ns, oz);
      } else {
        parallel_for(dev, ns64 * ns64, [=] __device__(i64 idx) {
          const i64 p = idx % ns64;
          const i64 q = idx / ns64;
          double pw = 1.0;
          const double xq = d_lam[s_lo + q];
          for (int e = 0; e < j; ++e) pw *= xq;
          d_r2[idx] = d_r1[(s_lo + p) + (s_lo + q) * r64] * pw;
        });
        v7_gemm(dev, 'N', 'N', ns, ns, ns, 1.0, d_r2, ns, d_c0t + s_lo + static_cast<i64>(s_lo) * r64, r_cur, 0.0, d_r3,
                ns, oz);
      }
      parallel_for(dev, ns64 * ns64, [=] __device__(i64 idx) {
        const i64 p = idx % ns64;
        const i64 q = idx / ns64;
        if (p == q) return;
        const double xp = d_lam[s_lo + p];
        const double xq = d_lam[s_lo + q];
        // Every inner Horner polynomial is the next one's suffix. Reuse it,
        // preserving both Horner orders. Select the reciprocal, not the divisor:
        // otherwise nvcc sinks the mode selection into a runtime FP64 division.
        constexpr double inv[] = {1.0 / 4, 1.0 / 5, 1.0 / 6, 1.0 / 7, 1.0 / 8,
                                  1.0 / 9, 1.0 / 10, 1.0 / 11, 1.0 / 12, 1.0 / 13};
        double inner = 0.0, qval = 0.0;
#pragma unroll
        for (int n = 10; n >= 2; --n) {
          if (n < j + 2) break;
          const double sign = (n & 1) ? 1.0 : -1.0;
          const double an = sign * (is_mode2 ? inv[n - 1] : inv[n - 2]);
          inner = inner * xq + an;
          qval = qval * xp + inner;
        }
        d_r4[(s_lo + p) + (s_lo + q) * r64] += qval * (d_r3[p + q * ns64] - d_r3[q + p * ns64]);
      });
    }
  }

  // 1b) Exact 1-GEMM rank-1 contraction for near-degenerate (p, q) in L x L and t in L (mode 2 left zero branch).
  if (use_L) {
    const int nl = plan.nl;
    const i64 nl64 = nl;
    parallel_for(dev, nl64 * nl64, [=] __device__(i64 idx) {
      const i64 p = idx % nl64;
      const i64 t = idx / nl64;
      d_r2[idx] = d_r1[p + t * r64] / d_lam[t];
    });
    v7_gemm(dev, 'N', 'N', nl, nl, nl, 1.0, d_r2, nl, d_c0t, r_cur, 0.0, d_r3, nl, oz);
    const int* d_pl_L = plan.d_pl_L;
    const int* d_ql_L = plan.d_ql_L;
    parallel_for(dev, static_cast<i64>(plan.npairs_L), [=] __device__(i64 pid) {
      const i64 p = d_pl_L[pid];
      const i64 q = d_ql_L[pid];
      const double val = (-0.5 / (d_lam[p] * d_lam[q])) * (d_r3[p + q * nl64] - d_r3[q + p * nl64]);
      d_r4[p + q * r64] += val;
      d_r4[q + p * r64] -= val;
    });
  }

  // 2) Bounding matrix for fast skipping in remaining scalar passes.
  if (need_scalar_R || need_L_notL || need_residual) {
    double* d_ay1 = plan.d_abs_y1;
    parallel_for(dev, rr, [=] __device__(i64 idx) { d_ay1[idx] = fabs(d_r1[idx]); });
    v7_gemm(dev, 'N', 'N', r_cur, r_cur, r_cur, 1.0, plan.d_abs_y1, r_cur, plan.d_abs_c0, r_cur, 0.0, plan.d_bnd, r_cur,
            oz);
  }

  // Reuse dead product scratch for inverse outer spans of separated triples.
  // Zero marks a close pair; the corresponding weight still needs a Taylor jet.
  if (need_scalar_R || need_L_notL) {
    parallel_for(dev, rr, [=] __device__(i64 idx) {
      const double u = d_lam[idx % r64], v = d_lam[idx / r64];
      const double lo = fmin(u, v), hi = fmax(u, v);
      const double scale = is_mode2 ? sh_interval_scale(lo, hi) : 1.0;
      d_r2[idx] = hi - lo > 1.0e-2 * scale ? 1.0 / (hi - lo) : 0.0;
    });
  }
  // 3) S x S with t outside S. Use the existing DD1 table on the adjacent intervals.
  // The split-cluster paths retain their original 1e-2 outer-span threshold, not the
  // residual path's 2e-2. For t > Q, read [Q,t] so neighboring P threads share it.
  if (need_scalar_R) {
    const int s_lo = plan.s_lo;
    const int ns = plan.ns;
    const i64 ns64 = ns;
    const int n_act_R = plan.n_act_R;
    const int* d_act_R = plan.d_act_R;
    const double* d_bnd = plan.d_bnd;
    parallel_for(dev, ns64 * ns64, [=] __device__(i64 idx) {
      const i64 p = idx % ns64;
      const i64 q = idx / ns64;
      if (p >= q) return;
      const i64 P = s_lo + p;
      const i64 Q = s_lo + q;
      if (d_bnd[P + Q * r64] + d_bnd[Q + P * r64] <= 1.0e-28) return;
      const double xp = d_lam[P];
      const double xq = d_lam[Q];
      const double d1_pq = d_dd1[P + Q * r64];
      const double* r1_colQ = d_r1 + Q * r64;
      const double* c0_colQ = d_c0t + Q * r64;
      double acc = 0.0;
      for (int k = 0; k < n_act_R; ++k) {
        const i64 t = d_act_R[k];
        // Adjacent lanes use adjacent P. Y1^T = -Y1 and M0^T = M0.
        const double term = d_c0t[P + t * r64] * r1_colQ[t] + d_r1[P + t * r64] * c0_colQ[t];
        if (term == 0.0) continue;
        const double xt = d_lam[t];
        double w2;
        if (is_mode2 && xt < xp) {
          if (const double inv = d_r2[Q + t * r64]) {
            w2 = (d1_pq - d_dd1[P + t * r64]) * inv;
          } else {
            w2 = r_sh_dd2_close(xt, xp, xq);
          }
        } else if (const double inv = d_r2[P + t * r64]) {
          w2 = (d_dd1[Q + t * r64] - d1_pq) * inv;
        } else {
          w2 = is_mode2 ? r_sh_dd2_close(xp, xq, xt) : h_dd2(xp, xt, xq);
        }
        acc += w2 * term;
      }
      d_r4[P + Q * r64] += acc;
      d_r4[Q + P * r64] -= acc;
    });
  }

  // 3b) Fast 1-thread-per-pair contraction for near-degenerate (p, q) in L x L and t not in L.
  if (need_L_notL) {
    const int n_act_notL = plan.n_act_notL;
    const int* d_act_notL = plan.d_act_notL;
    const int* d_pl_L = plan.d_pl_L;
    const int* d_ql_L = plan.d_ql_L;
    const double* d_bnd = plan.d_bnd;
    parallel_for(dev, static_cast<i64>(plan.npairs_L), [=] __device__(i64 pid) {
      const i64 P = d_pl_L[pid];
      const i64 Q = d_ql_L[pid];
      if (d_bnd[P + Q * r64] + d_bnd[Q + P * r64] <= 1.0e-28) return;
      const double xp = d_lam[P];
      const double xq = d_lam[Q];
      const double d1_pq = d_dd1[P + Q * r64];
      const double* r1_colP = d_r1 + P * r64;
      const double* c0_colP = d_c0t + P * r64;
      double acc = 0.0;
      for (int k = 0; k < n_act_notL; ++k) {
        const i64 t = d_act_notL[k];
        // L pairs are sorted by P then Q, so traverse Q contiguously.
        const double term = -c0_colP[t] * d_r1[Q + t * r64] - r1_colP[t] * d_c0t[Q + t * r64];
        if (term == 0.0) continue;
        const double xt = d_lam[t];
        const double inv = d_r2[P + t * r64];
        const double w2 = inv ? (d_dd1[Q + t * r64] - d1_pq) * inv : r_sh_dd2_close(xp, xq, xt);
        acc += w2 * term;
      }
      d_r4[P + Q * r64] += acc;
      d_r4[Q + P * r64] -= acc;
    });
  }

  // 4) Residual near-degenerate pairs NOT both in S (and not handled by L).
  if (need_residual) {
    if (is_mode2) {
      dyson_sh_dd2_near_kernel<<<plan.npairs, 256, 0, dev.stream()>>>(plan.npairs, plan.d_pl, plan.d_ql, r_cur,
                                                                      plan.n_act_all, plan.d_act_all, d_lam, d_r1,
                                                                      d_c0t, plan.d_bnd, d_dd1, d_r4);
    } else {
      dyson_dd2_near_kernel<<<plan.npairs, 256, 0, dev.stream()>>>(plan.npairs, plan.d_pl, plan.d_ql, r_cur,
                                                                   plan.n_act_all, plan.d_act_all, d_lam, d_r1, d_c0t,
                                                                   plan.d_bnd, d_r4);
    }
    LDFT_CUDA(gpuGetLastError());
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

// Block-per-pair kernel for near-degenerate pairs (p < q, |beta|*|ap - aq| <= 1e-2) in Part B exp_frechet_1_and_2:
//   dp1[p, q] += sum_r cexp_dd2(a[p], a[r], a[q], beta) * (f1[p, r] * q0[r, q] + q0[p, r] * f1[r, q])
// Uses precomputed 1st divided differences d_d1[r, q] for separated r (4 FLOPs, exact < 1e-14) and a 6-term
// elementary-symmetric Taylor expansion around (ap + ar + aq)/3 for clustered r (0 exp/sin/cos calls, < 5e-14).
__global__ LDFT_HIP_BOUNDS(256) void exp_dd2_near_kernel(
    int npairs, const int* __restrict__ p_list, const int* __restrict__ q_list, int n, Cplx beta, double bmag,
    const double* __restrict__ a, const double* __restrict__ d_d1_r, const double* __restrict__ d_d1_i,
    const double* __restrict__ f1_cm, const double* __restrict__ q0_r, const double* __restrict__ q0_i,
    double* __restrict__ dp1_r, double* __restrict__ dp1_i) {
  __shared__ double sm_r[256];
  __shared__ double sm_i[256];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int p = p_list[pid];
  const int q = q_list[pid];
  const i64 n64 = n;
  const double ap = a[p];
  const double aq = a[q];
  const Cplx d1_pq = {d_d1_r[p + static_cast<i64>(q) * n64],
                      d_d1_i ? d_d1_i[p + static_cast<i64>(q) * n64] : 0.0};
  const Cplx ep = cexp(cscale(beta, ap));
  const Cplx b2_ep = cmul(cmul(beta, beta), ep);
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
      const double ar = a[r];
      const double drp = ar - ap;
      const double drq = ar - aq;
      Cplx w2;
      if (bmag * fabs(drp) > 2.0e-2 && bmag * fabs(drq) > 2.0e-2) {
        const i64 rq = r + static_cast<i64>(q) * n64;
        const double inv_drp = 1.0 / drp;
        w2.r = (d_d1_r[rq] - d1_pq.r) * inv_drp;
        w2.i = d_d1_i ? ((d_d1_i[rq] - d1_pq.i) * inv_drp) : 0.0;
      } else {
        // |beta*(a_i - a0)| <= 0.025: exact Newton symmetric polynomial Taylor of exp^[2](du, dv, dw) around a0.
        const double a0 = (ap + ar + aq) * (1.0 / 3.0);
        const Cplx du = cscale(beta, ap - a0);
        const Cplx dv = cscale(beta, ar - a0);
        const Cplx dw = cscale(beta, aq - a0);
        const Cplx e2 = cadd(cmul(du, dv), cmul(cadd(du, dv), dw));
        const Cplx e3 = cmul(cmul(du, dv), dw);
        const Cplx e2_2 = cmul(e2, e2);
        const Cplx e2_3 = cmul(e2_2, e2);
        const Cplx e3_2 = cmul(e3, e3);
        const Cplx e2e3 = cmul(e2, e3);
        Cplx poly = {0.5, 0.0};
        poly = csub(poly, cscale(e2, 1.0 / 24.0));
        poly = cadd(poly, cscale(e3, 1.0 / 120.0));
        poly = cadd(poly, cscale(e2_2, 1.0 / 720.0));
        poly = csub(poly, cscale(e2e3, 1.0 / 2520.0));
        poly = cadd(poly, cscale(csub(e3_2, e2_3), 1.0 / 40320.0));
        const Cplx z = cscale(beta, a0 - ap);
        Cplx ez = cadd({1.0 / 720.0, 0.0}, cscale(z, 1.0 / 5040.0));
        ez = cadd({1.0 / 120.0, 0.0}, cmul(z, ez));
        ez = cadd({1.0 / 24.0, 0.0}, cmul(z, ez));
        ez = cadd({1.0 / 6.0, 0.0}, cmul(z, ez));
        ez = cadd({0.5, 0.0}, cmul(z, ez));
        ez = cadd({1.0, 0.0}, cmul(z, ez));
        ez = cadd({1.0, 0.0}, cmul(z, ez));
        w2 = cmul(cmul(b2_ep, ez), poly);
      }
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
    exp_dd2_near_kernel<<<npairs, 256, 0, dev.stream()>>>(npairs, d_pl, d_ql, n, beta, bmag, d_a, d_d1_r,
                                                          is_cplx ? d_d1_i : nullptr, d_f1_cm, d_q0_r, q0i, d_dp1_r,
                                                          is_cplx ? d_dp1_i : nullptr);
    LDFT_CUDA(gpuGetLastError());
  }

  // 4) Skew-symmetrize Re[dp1] and accumulate into C-order dst_row
  accum_antisym_row(dev, n, 0.5, d_dp1_r, d_dst_row);
}

// ---------------------------------------------------------------------------
// Reusable 2-index auxiliary-space Dyson (+ F_xc) & MR-OS-Ring solver
// Shared by both dense RI (`run_part_a_dyson`) and O(N^3) AO-LS-THC (`thc_v7_response_rks`).
// ---------------------------------------------------------------------------

struct DysonAuxFreqState {
  int r_cur = 0;
  bool use_32_r1 = false;
  NearDd2Plan dd2_plan;
};

struct DysonAuxSolver {
  // At most five extra host matrices (second log pair, next Y, Pi and L): 40 MiB.
  static constexpr int kMaxStagedAux = 1024;
  // The staged lookahead forms the same auxiliary products as eval_ground.
  static constexpr auto v7_gemm = v7_nmr_detail::v7_gemm<true>;

  Device* dev = nullptr;
  int naux = 0;
  bool need_mag = false;
  bool run_dyson = false;
  bool do_mr_ring = false;
  bool do_mr_ring_diff = false;
  bool do_mr_log_rpa = false;
  bool is_drpa = false;
  int ralda_mode = 0;
  int oz = 0;
  double alpha_mr = 0.0;
  double c_rd = 0.0;
  double mr_beta = 1.0;
  double mr_eta = 0.0;
  double* d_mr_t_hi = nullptr;
  double* d_mr_t_lo = nullptr;
  double dk_dvlo = 1.0;

  const double* d_v_lo = nullptr;
  const double* d_v_hi = nullptr;

  double* d_k_aux = nullptr;
  double* d_v_half = nullptr;
  double* d_uk = nullptr;
  double* d_kap = nullptr;
  double* d_lk = nullptr;
  int r_k = 0;
  std::vector<double> h_kap;

  double* d_vmr_half = nullptr;
  double* d_vhi_half = nullptr;
  double* d_vlo_half_rd = nullptr;
  double* d_l_hi = nullptr;
  double* d_l_lo = nullptr;
  double* d_z_lo = nullptr;
  int r_hi = 0;
  int r_lo = 0;
  double* d_tmpp = nullptr;
  double* d_tmpp2 = nullptr;
  double* d_tmpp3 = nullptr;
  double* d_tmpp4 = nullptr;
  double* d_acc = nullptr;

  double* d_wtilde = nullptr;
  double* d_wmr_1 = nullptr;
  double* d_wmr_2 = nullptr;
  double* d_wmr_lo1 = nullptr;
  double* d_wmr_lo2 = nullptr;

  bool use_ralda0 = false;
  bool use_ralda1 = false;
  bool use_ralda2 = false;
  bool use_uk = false;
  int r_uk = 0;
  double* d_uk_sub = nullptr;
  double* d_lam_k = nullptr;

  double* d_y0 = nullptr;
  double* d_lam = nullptr;
  double* d_dd1 = nullptr;
  double* d_c0t = nullptr;
  double* d_a0 = nullptr;
  double* d_r1 = nullptr;
  double* d_r2 = nullptr;
  double* d_r3 = nullptr;
  double* d_r4 = nullptr;
  double* d_r5 = nullptr;
  double* d_nr = nullptr;
  double* d_zmat = nullptr;
  double* d_vul = nullptr;
  double* d_rval = nullptr;
  double* d_rm0 = nullptr;

  double* d_phalf = nullptr;
  double* d_ux = nullptr;
  double* d_xeig = nullptr;
  double* d_fmat = nullptr;
  double* d_t0 = nullptr;
  double* d_q0 = nullptr;
  double* d_q0v = nullptr;
  double* d_s0 = nullptr;

  std::vector<double> gl16_lam, gl16_w, gl32_lam, gl32_w;
  std::vector<double> h_eig;
  bool dense_psd = false;
  struct LogFactor {
    std::vector<double> a, inv;
    double energy = 0.0;
    bool valid = false;
  };
  LogFactor log_factor[2], drpa_factor;
  bool scalar_logs = false, window_roots = false;
  std::vector<double> next_y, next_pi, next_l, log_diag, log_diag_hi;
  int next_rank = -1;
  bool overlap = false;
  // Last member: even on exception the worker joins before its inputs die.
  // Only the submitting thread touches the device, including all transfers.
  std::future<int> pending;

  template <class F>
  static auto host_task(F solve) {
    return std::async(std::launch::async | std::launch::deferred, [solve] {
#if defined(_OPENMP)
      // A new thread need not inherit the caller's OpenMP team size.
      omp_set_num_threads(1);
#endif
      return solve();
    });
  }

  // The two unperturbed dRPA window metrics are independent of the
  // three-centre projection. Stage their ordinary sym_eigh inputs in
  // the existing log buffers and overlap both endpoint solves with the
  // projection. No GPU operation is submitted by that worker.
  void stage_roots(Device& device, int n, const double* low, const double* high, double* tmp) {
    const i64 nn = i64(n) * n;
    h_eig.resize(2 * n);
    for (int j = 0; j < 2; ++j) {
      auto& a = log_factor[j].a;
      a.resize(nn);
      device.copy(tmp, j ? low : high, nn * sizeof(double));
      symmetrize_cm(device, n, tmp);
      device.download(a.data(), tmp, nn * sizeof(double));
    }
    pending = host_task([this, n, nn] {
      auto high = host_task([this, n, nn] {
        return host_lapack::syevd_batch(n, 1, log_factor[0].a.data(), nn, h_eig.data(), n);
      });
      const int lo = host_lapack::syevd_batch(n, 1, log_factor[1].a.data(), nn, h_eig.data() + n, n);
      const int hi = high.get();
      return lo ? lo : hi;
    });
    window_roots = true;
  }

  static double log1pmx(double x) {
    if (x < 1.0e-4) return -x * x * (0.5 - x * ((1.0 / 3.0) - x * (0.25 - 0.2 * x)));
    return std::log1p(x) - x;
  }

  void factor_log(LogFactor& f, double s_log, int dim = 0) {
    auto& a = f.a;
    const int m = (dim > 0) ? dim : naux;
    auto& diag = scalar_logs && &f == &log_factor[0] ? log_diag_hi : log_diag;
    if (dense_psd) diag.resize(m);
    f.valid = false;
    double tr_x = 0.0, frob2_x = 0.0;
    const i64 n = m;
    // potrf_inverse uses the upper triangle only. Save s X_ii before adding one.
    for (int j = 0; j < n; ++j) {
      const i64 col = j * n;
      const double djj = a[j + col];
      const double scaled = s_log * djj;
      a[j + col] = 1.0 + scaled;
      if (dense_psd) {
        diag[j] = scaled;
      } else {
        tr_x += djj;
        frob2_x += djj * djj;
      }
      for (int i = j + 1; i < n; ++i) {
        const i64 upper = j + i * n;
        const double sym = 0.5 * (a[i + col] + a[upper]);
        a[upper] = s_log * sym;
        if (!dense_psd) frob2_x += 2.0 * sym * sym;
      }
    }
    if (!dense_psd && !(tr_x > 0.0 && s_log * frob2_x >= 1.0e-2 * tr_x)) return;
    f.inv.resize(n * n);
    if (host_lapack::potrf_inverse(m, a.data(), f.inv.data()) != 0) return;
    double e_log = 0.0;
    for (int i = 0; i < n; ++i) {
      const double* u = a.data() + i * n;
      if (!(u[i] > 0.0) || !std::isfinite(u[i])) return;
      if (dense_psd) {
        // U^T U = I + s X. Compute U_ii^2 - 1 without subtracting from unity.
        double off = 0.0;
        for (int k = 0; k < i; ++k) off += u[k] * u[k];
        const double d = diag[i] - off;
        if (!(d >= 0.0) || !std::isfinite(d)) return;
        e_log += log1pmx(d) - off;
      } else {
        e_log += 2.0 * std::log(u[i]);
      }
    }
    f.energy = (0.5 / (s_log * s_log)) * (dense_psd ? e_log : e_log - s_log * tr_x);
    f.valid = true;
  }

  void form_log(const double* vh, const double* pi0) {
    v7_gemm(*dev, 'N', 'N', naux, naux, naux, 1.0, vh, naux, pi0, naux, 0.0, d_tmpp, naux, oz);
    v7_gemm(*dev, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, vh, naux, 0.0, d_tmpp2, naux, oz);
  }

  void form_log_sub(const double* l_sub, int r, const double* pi0) {
    v7_gemm(*dev, 'N', 'N', naux, r, naux, 1.0, pi0, naux, l_sub, naux, 0.0, d_tmpp, naux, oz);
    v7_gemm(*dev, 'T', 'N', r, r, naux, 1.0, l_sub, naux, d_tmpp, naux, 0.0, d_tmpp2, r, oz);
  }

  // For K=V the LR integrand is 2*g_2, not g_2. Both shifts of
  // X_lo=V_lo^(1/2) Pi V_lo^(1/2) use the identical unscaled product.
  // Streaming the next frequency here uses only dead ground scratch;
  // the current three field directions need only the completed screens.
  void stage_scalar(const double* pi0) {
    const i64 nn = static_cast<i64>(naux) * naux;
    auto read_x = [&](LogFactor& f, const double* vh, const double* l_sub, int r) {
      if (l_sub && r > 0) {
        const i64 rr = static_cast<i64>(r) * r;
        f.a.resize(rr);
        form_log_sub(l_sub, r, pi0);
        dev->download(f.a.data(), d_tmpp2, rr * sizeof(double));
      } else {
        f.a.resize(nn);
        form_log(vh, pi0);
        dev->download(f.a.data(), d_tmpp2, nn * sizeof(double));
      }
    };
    read_x(log_factor[1], d_vlo_half_rd, d_l_lo, r_lo);
    read_x(log_factor[0], d_vhi_half, d_l_hi, r_hi);
    const bool local = host_lapack::can_overlap();
    const int dim_hi = (d_l_hi && r_hi > 0) ? r_hi : naux;
    const int dim_lo = (d_l_lo && r_lo > 0) ? r_lo : naux;
    auto solve = [this, local, dim_hi, dim_lo] {
      // High and low use distinct matrices and diagonal workspaces. Join
      // both before publishing a screen or taking the ordinary fallback.
      auto solve_hi = [this, dim_hi] { factor_log(log_factor[0], 0.5 * mr_beta, dim_hi); };
      std::future<void> hi;
      if (local && dim_hi >= 192) hi = host_task(solve_hi);
      if (mr_beta != 2.0) {
        drpa_factor.a = log_factor[1].a;
        factor_log(drpa_factor, 1.0, dim_lo);
      }
      factor_log(log_factor[1], 0.5 * mr_beta, dim_lo);
      if (hi.valid()) hi.get();
      else solve_hi();
      return 0;
    };
    // This future owns all three host factors until the next eval_ground.
    // The device needs only W_s during magnetic contractions, not the factors.
    if (local) pending = host_task(solve);
    else solve();
  }

  // W_s=V^(1/2)(I+sX)^-1 V^(1/2). Reuse the Log-RPA inverse
  // triangle for both the ground derivative and all magnetic directions.
  void log_screen(const LogFactor& f, const double* vh, double* w, int precision) {
    dev->upload(d_tmpp2, f.inv.data(), f.inv.size() * sizeof(double));
    v7_gemm(*dev, 'N', 'N', naux, naux, naux, 1.0, vh, naux, d_tmpp2, naux, 0.0, d_tmpp, naux, precision);
    v7_gemm(*dev, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp, naux, 0.0, w, naux, precision);
    symmetrize_cm(*dev, naux, w);
  }

  // Exact subspace screen W_s = L (I_r + s L^T Pi0 L)^{-1} L^T = Z Z^T, Z = L U_r^{-1} (naux x r).
  void log_screen_sub(const LogFactor& f, const double* l_sub, int r, double* w, int precision, double* z_dst) {
    dev->upload(d_tmpp2, f.inv.data(), f.inv.size() * sizeof(double));
    v7_gemm(*dev, 'N', 'N', naux, r, r, 1.0, l_sub, naux, d_tmpp2, r, 0.0, z_dst, naux, precision);
    v7_gemm(*dev, 'N', 'T', naux, naux, r, 1.0, z_dst, naux, z_dst, naux, 0.0, w, naux, precision);
    symmetrize_cm(*dev, naux, w);
  }

  void stage_pivot(const double* pi0) {
    // When serial, the previous Y has already been consumed by eval_ground.
    auto& pi = overlap ? next_pi : next_y;
    pi.resize(static_cast<i64>(naux) * naux);
    dev->download(pi.data(), pi0, pi.size() * sizeof(double));
    if (overlap) pending = host_task([this] { return pivot_pi0(naux, next_pi, next_l); });
  }

  int solve_y() {
    return host_lapack::syevd_batch(next_rank, 1, next_y.data(), next_y.size(), h_eig.data(), next_rank);
  }

  // Full-rank mode 2 only. The current magnetic response uses Z, Vul and A0
  // but no longer needs N. Reuse N for the next L, without storing OV panels.
  void stage_next(const double* pi0) {
    next_rank = overlap ? pending.get() : pivot_pi0(naux, next_y, next_l);
    const int r = next_rank;
    if (r < 0) return;
    if (r > 0) {
      dev->upload(d_nr, next_l.data(), next_l.size() * sizeof(double));
      v7_gemm(*dev, 'N', 'N', naux, r, naux, 1.0, d_k_aux, naux, d_nr, naux, 0.0, d_tmpp3, naux, oz);
      v7_gemm(*dev, 'T', 'N', r, r, naux, 1.0, d_nr, naux, d_tmpp3, naux, 0.0, d_y0, r, oz);
      symmetrize_cm(*dev, r, d_y0);
      next_y.resize(static_cast<i64>(r) * r);
      dev->download(next_y.data(), d_y0, next_y.size() * sizeof(double));
      h_eig.resize(r);
      if (overlap && r >= 256) pending = host_task([this] { return solve_y(); });
    }
    for (int j = 0; j < 2; ++j) {
      auto& a = log_factor[j].a;
      a.resize(static_cast<i64>(naux) * naux);
      form_log(j ? d_vlo_half_rd : d_vhi_half, pi0);
      dev->download(a.data(), d_tmpp2, a.size() * sizeof(double));
    }
  }

  // The two Log-RPA inverses and Y solve have disjoint host scratch.
  void solve_next() {
    if (next_rank < 0) return;
    for (auto& f : log_factor) factor_log(f, 0.5 * mr_beta);
    if (next_rank > 0) {
      const int info = pending.valid() ? pending.get() : solve_y();
      LDFT_REQUIRE(info == 0, "gto_v7_nmr: host_lapack::syevd_batch failed with info " << info);
    }
  }

  bool active() const { return run_dyson || do_mr_ring || do_mr_ring_diff || do_mr_log_rpa; }

  void init(Device& device, const GtoDf& df_j, const double* d_co_full, int nocc_full, const double* points,
            int npoints, int naux_in, const V7NmrOpts& opts, bool do_dyson_in, bool do_mr_ring_in,
            bool do_mr_ring_diff_in, bool do_mr_log_rpa_in, const double* d_v_lo_in, const double* d_v_hi_in) {
    dev = &device;
    naux = naux_in;
    need_mag = opts.need_mag;
    run_dyson = do_dyson_in;
    do_mr_ring = do_mr_ring_in;
    do_mr_ring_diff = do_mr_ring_diff_in;
    do_mr_log_rpa = do_mr_log_rpa_in;
    is_drpa = (opts.fxc_mode == kDysonDrpa);
    ralda_mode = opts.ralda_mode;
    oz = (opts.ozaki_slices == 0 && v7_nmr_f32_enabled()) ? -2 : opts.ozaki_slices;
    alpha_mr = do_mr_ring ? (-opts.sigma2) : 0.0;
    c_rd = (do_mr_ring_diff || do_mr_log_rpa) ? opts.c_mr_os : 0.0;
    mr_beta = do_mr_log_rpa ? opts.sigma2 : 1.0;
    mr_eta = opts.mr_eta;
    if (do_mr_log_rpa) {
      LDFT_REQUIRE(mr_beta > 0.0, "DysonAuxSolver: kMrLogRpa requires mr_beta (opts.sigma2) > 0, got " << mr_beta);
    }
    dk_dvlo = (nocc_full == 1) ? 0.5 : 1.0;
    d_v_lo = d_v_lo_in;
    d_v_hi = d_v_hi_in;

    auto& ar = device.arena();
    const i64 naux64 = naux;
    const i64 nn = naux64 * naux64;

    // Both Log-RPA metrics are independent of K. Stage the same symmetrized
    // LAPACK inputs before submitting K so the eigensolves can run while
    // the device is busy. Reuse the two bounded host lookahead matrices.
    const bool stage_sqrt = run_dyson && !is_drpa && ralda_mode == 2 && do_mr_log_rpa && mr_eta == 0.0 &&
                            need_mag && naux >= 64 && naux <= kMaxStagedAux && host_lapack::available();
    if (stage_sqrt) {
      ArenaScope sc_sqrt(ar);
      double* uv = ar.alloc<double>(nn);
      for (int j = 0; j < 2; ++j) {
        auto& a = log_factor[j].a;
        a.resize(nn);
        device.copy(uv, j ? d_v_lo : d_v_hi, nn * sizeof(double));
        symmetrize_cm(device, naux, uv);
        device.download(a.data(), uv, nn * sizeof(double));
      }
    }

    // K construction may synchronize for the U_K spectrum. Start the two
    // metric solves before that barrier, not after K has drained the stream.
    overlap = stage_sqrt && naux >= 256 && host_lapack::can_overlap();
    auto solve_metrics = [this, nn] {
      h_eig.resize(2 * naux);
      for (int j = 0; j < 2; ++j) {
        const int info = host_lapack::syevd_batch(naux, 1, log_factor[j].a.data(), nn, h_eig.data() + j * naux, naux);
        LDFT_REQUIRE(info == 0, "gto_v7_nmr: Log-RPA metric eigensolve failed with info " << info);
      }
    };
    std::future<void> metrics;
    if (overlap) metrics = host_task(solve_metrics);

    if (run_dyson) {
      if (is_drpa) {
        d_v_half = ar.alloc<double>(nn);
        ArenaScope sc_vh(ar);
        double* d_uv = ar.alloc<double>(nn);
        double* d_wv = ar.alloc<double>(naux);
        double* d_tmpv = ar.alloc<double>(nn);
        if (window_roots) {
          const int info = pending.get();
          LDFT_REQUIRE(info == 0, "gto_v7_nmr: window metric eigensolve failed with info " << info);
          device.upload(d_uv, log_factor[1].a.data(), nn * sizeof(double));
          device.upload(d_wv, h_eig.data() + naux, naux * sizeof(double));
        } else {
          device.copy(d_uv, d_v_lo, static_cast<std::size_t>(nn) * sizeof(double));
          std::vector<double> h_wv;
          sym_eigh(device, naux, d_uv, d_wv, h_wv);
        }
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double wv = d_wv[col];
          d_tmpv[idx] = d_uv[idx] * ((wv > 0.0) ? sqrt(wv) : 0.0);
        });
        v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpv, naux, d_uv, naux, 0.0, d_v_half, naux, oz);
        symmetrize_cm(device, naux, d_v_half);
      } else {
        d_k_aux = ar.alloc<double>(nn);
        build_v7_dyson_kernel_rks(df_j, d_co_full, nocc_full, points, npoints, opts.omega_lo, opts.fxc_mode,
                                  opts.pgg_rho_cut, oz, d_v_lo, d_k_aux);
        if (ralda_mode == 0) {
          d_uk = ar.alloc<double>(nn);
          d_kap = ar.alloc<double>(naux);
          device.copy(d_uk, d_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
          sym_eigh(device, naux, d_uk, d_kap, h_kap);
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
            device.upload(d_cols, keep_cols.data(), static_cast<std::size_t>(r_k) * sizeof(int));
            device.upload(d_sk, sqrt_kap.data(), static_cast<std::size_t>(r_k) * sizeof(double));
            double* lk_p = d_lk;
            const double* uk_p = d_uk;
            parallel_for(device, naux64 * r_k, [=] __device__(i64 idx) {
              const i64 p = idx % naux64;
              const i64 c = idx / naux64;
              lk_p[idx] = uk_p[p + static_cast<i64>(d_cols[c]) * naux64] * d_sk[c];
            });
          }
        } else if (ralda_mode == 2) {
          // Exact algebraic U_K reduction (K = U_K diag(lam_K) U_K^T keeping BOTH +/- eigs |lam| > uk_thr * ||K||).
          // Activated when r_uk < 0.85 * naux; preserves exact full-space M_K = -scale * Pi0 A0 Pi0 with zero
          // off-subspace loss. Default uk_thr = 1e-6 (override via LOUPDFT_NMR_UK_THR, 0 disables).
          double uk_thr = 1.0e-6;
          if (const char* env_thr = std::getenv("LOUPDFT_NMR_UK_THR"); env_thr && *env_thr) {
            uk_thr = std::atof(env_thr);
          }
          if (uk_thr > 0.0 && naux >= 64 && host_lapack::has_thin_qr()) {
            std::vector<double> h_uk_cols;
            std::vector<double> h_uk_vals;
            {
              ArenaScope sc_uk(ar);
              double* d_ke = ar.alloc<double>(nn);
              double* d_kw = ar.alloc<double>(naux);
              device.copy(d_ke, d_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
              std::vector<double> h_kw;
              sym_eigh(device, naux, d_ke, d_kw, h_kw);
              double knorm = 0.0;
              for (double v : h_kw) knorm = std::max(knorm, std::fabs(v));
              const double cut = uk_thr * knorm;
              std::vector<int> keep_cols;
              keep_cols.reserve(static_cast<std::size_t>(naux));
              h_uk_vals.reserve(static_cast<std::size_t>(naux));
              for (int p = 0; p < naux; ++p) {
                if (std::fabs(h_kw[static_cast<std::size_t>(p)]) > cut) {
                  keep_cols.push_back(p);
                  h_uk_vals.push_back(h_kw[static_cast<std::size_t>(p)]);
                }
              }
              const int rk = static_cast<int>(keep_cols.size());
              if (rk > 0 && rk < static_cast<int>(0.85 * naux)) {
                use_uk = true;
                r_uk = rk;
                std::vector<double> h_ke(static_cast<std::size_t>(nn));
                device.download(h_ke.data(), d_ke, h_ke.size() * sizeof(double));
                h_uk_cols.resize(static_cast<std::size_t>(naux64) * static_cast<std::size_t>(rk));
                for (int c = 0; c < rk; ++c) {
                  const double* src = h_ke.data() + static_cast<std::size_t>(keep_cols[static_cast<std::size_t>(c)]) * naux;
                  double* dst = h_uk_cols.data() + static_cast<std::size_t>(c) * naux;
                  std::memcpy(dst, src, static_cast<std::size_t>(naux) * sizeof(double));
                }
              }
            }
            if (use_uk) {
              d_uk_sub = ar.alloc<double>(naux64 * r_uk);
              d_lam_k = ar.alloc<double>(r_uk);
              device.upload(d_uk_sub, h_uk_cols.data(), h_uk_cols.size() * sizeof(double));
              device.upload(d_lam_k, h_uk_vals.data(), h_uk_vals.size() * sizeof(double));
            }
          }
        }
      }
    }
    if (!run_dyson && !do_mr_ring && !do_mr_ring_diff && !do_mr_log_rpa) return;

    if (overlap) metrics.get();
    else if (stage_sqrt) solve_metrics();
    auto build_psd_sqrt = [&](const double* d_src, double* d_dst) {
      ArenaScope sc_sq(ar);
      double* d_uv = ar.alloc<double>(nn);
      double* d_wv = ar.alloc<double>(naux);
      double* d_tmpv = ar.alloc<double>(nn);
      if (stage_sqrt || window_roots) {
        const int j = d_src == d_v_lo;
        device.upload(d_uv, log_factor[j].a.data(), nn * sizeof(double));
        device.upload(d_wv, h_eig.data() + j * naux, naux * sizeof(double));
      } else {
        device.copy(d_uv, d_src, static_cast<std::size_t>(nn) * sizeof(double));
        std::vector<double> h_wv;
        sym_eigh(device, naux, d_uv, d_wv, h_wv);
      }
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double wv = d_wv[col];
        d_tmpv[idx] = d_uv[idx] * ((wv > 0.0) ? sqrt(wv) : 0.0);
      });
      v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpv, naux, d_uv, naux, 0.0, d_dst, naux, oz == -2 ? 0 : oz);
      symmetrize_cm(device, naux, d_dst);
    };

    if (do_mr_ring) {
      d_vmr_half = ar.alloc<double>(nn);
      ArenaScope sc_mr(ar);
      double* d_diff = ar.alloc<double>(nn);
      const double* vh = d_v_hi;
      const double* vl = d_v_lo;
      parallel_for(device, nn, [=] __device__(i64 idx) { d_diff[idx] = vh[idx] - vl[idx]; });
      build_psd_sqrt(d_diff, d_vmr_half);
    } else if (do_mr_ring_diff || do_mr_log_rpa) {
      d_vhi_half = ar.alloc<double>(nn);
      build_psd_sqrt(d_v_hi, d_vhi_half);
      if (d_v_half != nullptr) {
        d_vlo_half_rd = d_v_half;
      } else {
        d_vlo_half_rd = ar.alloc<double>(nn);
        build_psd_sqrt(d_v_lo, d_vlo_half_rd);
      }
      // Exact algebraic rank reduction of V_hi and V_lo when window_roots/stage_sqrt owns their spectra.
      const double v_rank_thr = opts.v_rank_thr;
      if (v_rank_thr > 0.0 && do_mr_log_rpa && mr_eta == 0.0 && (stage_sqrt || window_roots) && naux >= 64) {
        auto build_thin = [&](int j, double*& d_l, int& r_out) {
          const double* eig = h_eig.data() + j * naux;
          const double* u = log_factor[j].a.data();
          double vmax = 0.0;
          for (int p = 0; p < naux; ++p) vmax = std::max(vmax, eig[p]);
          const double cut = v_rank_thr * std::max(vmax, 1.0);
          std::vector<int> keep;
          keep.reserve(naux);
          for (int p = 0; p < naux; ++p) {
            if (eig[p] > cut) keep.push_back(p);
          }
          const int rk = static_cast<int>(keep.size());
          if (rk > 0 && rk <= static_cast<int>(0.90 * naux)) {
            std::vector<double> hl(static_cast<std::size_t>(naux64) * rk);
            for (int c = 0; c < rk; ++c) {
              const int p = keep[static_cast<std::size_t>(c)];
              const double sv = std::sqrt(eig[p]);
              const double* src = u + static_cast<std::size_t>(p) * naux;
              double* dst = hl.data() + static_cast<std::size_t>(c) * naux;
              for (int i = 0; i < naux; ++i) dst[i] = src[i] * sv;
            }
            d_l = ar.alloc<double>(naux64 * rk);
            device.upload(d_l, hl.data(), hl.size() * sizeof(double));
            r_out = rk;
          }
        };
        build_thin(0, d_l_hi, r_hi);
        build_thin(1, d_l_lo, r_lo);
        if (d_l_lo != nullptr) d_z_lo = ar.alloc<double>(naux64 * r_lo);
      }
    }

    d_tmpp = ar.alloc<double>(nn);
    d_tmpp2 = ar.alloc<double>(nn);
    d_tmpp3 = ar.alloc<double>(nn);
    d_tmpp4 = ar.alloc<double>(nn);
    d_acc = ar.alloc<double>(1);

    d_wtilde = (run_dyson && is_drpa) ? ar.alloc<double>(nn) : nullptr;
    d_wmr_1 = ((do_mr_ring || do_mr_ring_diff || do_mr_log_rpa) && need_mag) ? ar.alloc<double>(nn) : nullptr;
    d_wmr_2 = ((do_mr_ring || do_mr_ring_diff) && need_mag) ? ar.alloc<double>(nn) : nullptr;
    d_wmr_lo1 = ((do_mr_ring_diff || do_mr_log_rpa) && need_mag) ? ar.alloc<double>(nn) : nullptr;
    d_wmr_lo2 = (do_mr_ring_diff && need_mag) ? ar.alloc<double>(nn) : nullptr;
    if (mr_eta != 0.0 && need_mag) {
      d_mr_t_hi = ar.alloc<double>(naux);
      d_mr_t_lo = ar.alloc<double>(naux);
    }

    use_ralda0 = run_dyson && !is_drpa && (ralda_mode == 0);
    use_ralda1 = run_dyson && !is_drpa && (ralda_mode == 1);
    use_ralda2 = run_dyson && !is_drpa && (ralda_mode == 2);
    const i64 r64_alloc =
        use_ralda0 ? static_cast<i64>(r_k) : (use_ralda2 ? (use_uk ? static_cast<i64>(r_uk) : naux64) : 1);
    const i64 rr_alloc = r64_alloc * r64_alloc;

    d_lam = (use_ralda0 || use_ralda2) ? ar.alloc<double>(r64_alloc) : nullptr;
    d_dd1 = (use_ralda0 || use_ralda2) ? ar.alloc<double>(rr_alloc) : nullptr;
    d_c0t = (use_ralda0 || use_ralda2) ? ar.alloc<double>(rr_alloc) : nullptr;
    d_a0 = (use_ralda0 || use_ralda2) ? ar.alloc<double>(nn) : nullptr;
    d_r1 = (use_ralda0 || use_ralda2) ? ar.alloc<double>(rr_alloc) : nullptr;
    d_r2 = (use_ralda0 || use_ralda2) ? ar.alloc<double>(rr_alloc) : nullptr;
    d_r3 = (use_ralda0 || use_ralda2) ? ar.alloc<double>(rr_alloc) : nullptr;
    d_r4 = (use_ralda0 || use_ralda2) ? ar.alloc<double>(rr_alloc) : nullptr;
    d_r5 = (use_ralda0 || use_ralda2) ? ar.alloc<double>(rr_alloc) : nullptr;
    // In ralda_mode==2, d_y0 is dead during eval_mag and disjoint from d_r3; alias d_y0 = d_r3 (saves 1*rr_alloc).
    d_y0 = use_ralda0 ? ar.alloc<double>(rr_alloc) : (use_ralda2 ? d_r3 : nullptr);
    d_nr = (use_ralda0 || use_ralda2) ? ar.alloc<double>(naux64 * r64_alloc) : nullptr;
    d_zmat = use_ralda2 ? ar.alloc<double>(naux64 * r64_alloc) : nullptr;
    d_vul = use_ralda2 ? ar.alloc<double>(naux64 * r64_alloc) : nullptr;
    d_rval = (use_ralda2 && need_mag) ? ar.alloc<double>(r64_alloc) : nullptr;
    d_rm0 = (use_ralda2 && need_mag) ? ar.alloc<double>(rr_alloc) : nullptr;

    d_phalf = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
    d_ux = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
    d_xeig = use_ralda1 ? ar.alloc<double>(naux) : nullptr;
    d_fmat = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
    d_t0 = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
    d_q0 = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
    d_q0v = use_ralda1 ? ar.alloc<double>(nn) : nullptr;
    d_s0 = use_ralda1 ? ar.alloc<double>(nn) : nullptr;

    if (use_ralda1) {
      gauss_legendre_01(16, gl16_lam, gl16_w);
      gauss_legendre_01(32, gl32_lam, gl32_w);
    }
  }

  void eval_ground(const double* d_pi0, double scale, double* d_wc0, double* d_m_v_lo, double* d_m_v_hi,
                   double* d_m_k_aux, double& ec_dyson, double& ec_mr_ring_tot, double& ec_mr_ring_ss,
                   DysonAuxFreqState& st, double* out_ew_m = nullptr) {
    Device& device = *dev;
    auto& ar = device.arena();
    const i64 naux64 = naux;
    const i64 nn = naux64 * naux64;
    st = DysonAuxFreqState{};
    double ew_m_total = 0.0;

    if (scalar_logs && pending.valid()) pending.get();
    const bool scalar = scalar_logs && log_factor[0].valid && log_factor[1].valid &&
                        (mr_beta == 2.0 || drpa_factor.valid);
    if (scalar) {
      const auto& lr = mr_beta == 2.0 ? log_factor[1] : drpa_factor;
      ec_dyson += scale * (2.0 * lr.energy);
      ew_m_total += 2.0 * lr.energy;
      if (d_l_lo && r_lo > 0) {
        log_screen_sub(lr, d_l_lo, r_lo, d_wtilde, oz, d_z_lo);
      } else {
        log_screen(lr, d_vlo_half_rd, d_wtilde, oz);
      }
      // Keep stock W-V for LR, and leave the V Pi W MR branch in its
      // original precision and accumulation order (including the low sign).
    } else if (!run_dyson) {
      device.zero(d_wc0, static_cast<std::size_t>(nn) * sizeof(double));
    } else if (is_drpa) {
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_v_half, naux, d_pi0, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_v_half, naux, 0.0, d_tmpp2, naux, oz);
      double* d_mu = d_tmpp3;
      sym_eigh(device, naux, d_tmpp2, d_mu, h_eig);
      double ew = 0.0;
      for (double mu : h_eig) {
        if (mu > 0.0) ew += std::log1p(mu) - mu;
      }
      ec_dyson += scale * ew;
      ew_m_total += ew;
      double* tp = d_tmpp;
      const double* tp2 = d_tmpp2;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double mu = fmax(d_mu[col], 0.0);
        tp[idx] = tp2[idx] / (1.0 + mu);
      });
      v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_v_half, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_v_half, naux, 0.0, d_wtilde, naux, oz);
      symmetrize_cm(device, naux, d_wtilde);
    } else if (ralda_mode == 0) {
      st.r_cur = r_k;
      const i64 r64 = r_k;
      const i64 rr = r64 * r64;
      v7_gemm(device, 'N', 'N', naux, r_k, naux, 1.0, d_pi0, naux, d_lk, naux, 0.0, d_nr, naux, oz);
      v7_gemm(device, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_y0, r_k, oz);
      sym_eigh(device, r_k, d_y0, d_lam, h_eig);
      for (double& lv : h_eig) {
        if (lv < 0.0) lv = 0.0;
      }
      device.upload(d_lam, h_eig.data(), static_cast<std::size_t>(r_k) * sizeof(double));

      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_v_lo, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_pi0, naux, 0.0, d_tmpp2, naux, oz);
      v7_gemm(device, 'N', 'N', naux, r_k, naux, 1.0, d_tmpp2, naux, d_lk, naux, 0.0, d_nr, naux, oz);
      v7_gemm(device, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_r1, r_k, oz);
      v7_gemm(device, 'T', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r1, r_k, 0.0, d_r2, r_k, oz);
      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_r2, r_k, d_y0, r_k, 0.0, d_c0t, r_k, oz);
      symmetrize_cm(device, r_k, d_c0t);

      double* r1 = d_r1;
      const double* c0t = d_c0t;
      const double* lam_p = d_lam;
      const double* y0 = d_y0;
      double* dd1 = d_dd1;
      parallel_for(device, r64, [=] __device__(i64 p) { r1[p] = c0t[p + p * r64] * h_val(lam_p[p]); });
      std::vector<double> h_diag(static_cast<std::size_t>(r_k));
      device.download(h_diag.data(), d_r1, h_diag.size() * sizeof(double));
      double ew = 0.0;
      for (double v : h_diag) ew += v;
      ec_dyson += scale * ew;
      ew_m_total += ew;

      parallel_for(device, rr, [=] __device__(i64 idx) {
        const i64 col = idx / r64;
        r1[idx] = y0[idx] * h_val(lam_p[col]);
      });
      v7_gemm(device, 'N', 'T', r_k, r_k, r_k, 1.0, d_r1, r_k, d_y0, r_k, 0.0, d_r2, r_k, oz);
      v7_gemm(device, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r2, r_k, 0.0, d_nr, naux, oz);
      v7_gemm(device, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 0.0, d_a0, naux, oz);
      symmetrize_cm(device, naux, d_a0);

      parallel_for(device, rr, [=] __device__(i64 idx) {
        const i64 p = idx % r64;
        const i64 q = idx / r64;
        const double d1 = h_dd1(lam_p[p], lam_p[q]);
        dd1[idx] = d1;
        r1[idx] = d1 * c0t[idx];
      });
      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r1, r_k, 0.0, d_r2, r_k, oz);
      v7_gemm(device, 'N', 'T', r_k, r_k, r_k, 1.0, d_r2, r_k, d_y0, r_k, 0.0, d_r3, r_k, oz);
      v7_gemm(device, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r3, r_k, 0.0, d_nr, naux, oz);
      v7_gemm(device, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 0.0, d_wc0, naux, oz);

      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, naux, d_pi0, naux, 0.0, d_tmpp4, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp4, naux, d_a0, naux, 0.0, d_tmpp3, naux, oz);
      const double* tp3 = d_tmpp3;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 q = idx / naux64;
        if (p <= q) {
          const i64 pq = p + q * naux64;
          const i64 qp = q + p * naux64;
          const double val = 0.5 * (d_wc0[pq] + d_wc0[qp]) + tp3[pq] + tp3[qp];
          d_wc0[pq] = val;
          d_wc0[qp] = val;
        }
      });

      if (d_m_v_lo || d_m_k_aux) {
        if (d_m_v_lo) {
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_a0, naux, 0.0, d_tmpp, naux, oz);
          v7_gemm(device, 'N', 'N', naux, naux, naux, scale, d_tmpp, naux, d_pi0, naux, 1.0, d_m_v_lo, naux, oz);
        }
        v7_gemm(device, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_y0, r_k, 0.0, d_nr, naux, oz);
        ArenaScope sc_mv(ar);
        double* d_z = ar.alloc<double>(naux64 * r64);
        double* d_pz = ar.alloc<double>(naux64 * r64);
        double* d_ze = ar.alloc<double>(naux64 * r64);
        double* d_gk = ar.alloc<double>(nn);
        device.copy(d_z, d_nr, static_cast<std::size_t>(naux64 * r64) * sizeof(double));
        v7_gemm(device, 'N', 'N', naux, r_k, naux, 1.0, d_pi0, naux, d_z, naux, 0.0, d_pz, naux, oz);
        parallel_for(device, naux64 * r64, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          d_ze[idx] = d_z[idx] * eta1_val(lam_p[col]);
        });
        v7_gemm(device, 'N', 'T', naux, naux, r_k, 1.0, d_pz, naux, d_ze, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp3, naux, oz);
        parallel_for(device, rr, [=] __device__(i64 idx) {
          const i64 p = idx % r64;
          const i64 q = idx / r64;
          r1[idx] = eta1_dd1(lam_p[p], lam_p[q]) * c0t[idx];
        });
        v7_gemm(device, 'N', 'N', naux, r_k, r_k, 1.0, d_pz, naux, d_r1, r_k, 0.0, d_ze, naux, oz);
        v7_gemm(device, 'N', 'T', naux, naux, r_k, 1.0, d_ze, naux, d_pz, naux, 0.0, d_gk, naux, oz);
        const double* tp2_p = d_tmpp2;
        const double* tp3_p = d_tmpp3;
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 q = idx / naux64;
          d_gk[idx] += -0.5 * tp2_p[idx] + tp3_p[p + q * naux64] + tp3_p[q + p * naux64];
        });
        v7_gemm(device, 'T', 'N', naux, naux, naux, 1.0, d_uk, naux, d_gk, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_uk, naux, 0.0, d_tmpp3, naux, oz);
        double* tp3_mut = d_tmpp3;
        const double* kap_p = d_kap;
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 a = idx % naux64;
          const i64 b = idx / naux64;
          const double ka = kap_p[a], kb = kap_p[b];
          const double pa = (ka > 0.0) ? ka : 0.0;
          const double pb = (kb > 0.0) ? kb : 0.0;
          double phi = 0.0;
          if (ka > 0.0 && kb > 0.0) {
            phi = 1.0;
          } else if (ka > 0.0 || kb > 0.0) {
            phi = (pa - pb) / (ka - kb);
          }
          tp3_mut[idx] *= phi;
        });
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_uk, naux, d_tmpp3, naux, 0.0, d_tmpp, naux, oz);
        if (d_m_v_lo) {
          v7_gemm(device, 'N', 'T', naux, naux, naux, scale * dk_dvlo, d_tmpp, naux, d_uk, naux, 1.0, d_m_v_lo, naux,
                  oz);
        }
        if (d_m_k_aux) {
          v7_gemm(device, 'N', 'T', naux, naux, naux, scale, d_tmpp, naux, d_uk, naux, 1.0, d_m_k_aux, naux, oz);
        }
      }

      if (need_mag) {
        build_near_dd2_plan(device, r_k, h_eig, d_c0t, /*is_mode2=*/false, st.dd2_plan);
      }
    } else if (ralda_mode == 2) {
      // Unified C^inf shifted-SiLU smooth-X spectral response matching dyson_f_scalar identically!
      int r_cur = 0;
      // The rank-reduced branch releases tmpp2/3 after forming N and Z. The full
      // branch uses these same two buffers for L and K L, respectively.
      double* d_tmp_nr = d_tmpp3;
      if (use_uk) {
        // Zero-inversion, condition-number-1 algebraic U_K reduction (K = U_K diag(lam_K) U_K^T):
        //   1) Pivoted Cholesky Pi0 = L L^T  (naux x r_pi, zero inversion of small Pi0 eigenvalues!).
        //   2) M = L^T U_K  (r_pi x r_uk).
        //   3a) If r_pi <= r_uk: X = M diag(lam_K) M^T = Y diag(lam) Y^T, N_+ = L Y, Z_+ = U_K (diag(lam_K) M^T Y).
        //   3b) If r_pi > r_uk: thin Householder QR M = Q R (Q: r_pi x r_uk orthonormal, R: r_uk x r_uk upper-tri),
        //       X_small = R diag(lam_K) R^T = Y_s diag(lam) Y_s^T, N_+ = L (Q Y_s), Z_+ = U_K (diag(lam_K) R^T Y_s).
        int r_pi = 0;
        if (!factor_psd_pivchol(device, naux, d_pi0, d_tmpp2, r_pi)) {
          device.copy(d_tmpp, d_pi0, static_cast<std::size_t>(nn) * sizeof(double));
          std::vector<double> h_ep;
          sym_eigh(device, naux, d_tmpp, d_tmpp3, h_ep);
          const double ep_max = h_ep.empty() ? 0.0 : h_ep.back();
          const double pthr = 1.0e-14 * std::max(ep_max, 1.0);
          int first = 0;
          while (first < naux && h_ep[static_cast<std::size_t>(first)] <= pthr) ++first;
          r_pi = naux - first;
          if (r_pi > 0) {
            const i64 rpi64 = r_pi;
            const double* u_base = d_tmpp + static_cast<i64>(first) * naux64;
            const double* ep_base = d_tmpp3 + first;
            double* ldst = d_tmpp2;
            parallel_for(device, naux64 * rpi64, [=] __device__(i64 idx) {
              const i64 col = idx / naux64;
              const double ev_p = ep_base[col];
              ldst[idx] = u_base[idx] * ((ev_p > 0.0) ? sqrt(ev_p) : 0.0);
            });
          }
        }
        if (r_pi == 0) {
          r_cur = 0;
          st.r_cur = 0;
        } else {
          const i64 rpi64 = r_pi;
          const i64 ruk64 = r_uk;
          // M = L^T U_K (r_pi x r_uk) into d_tmpp
          v7_gemm(device, 'T', 'N', r_pi, r_uk, naux, 1.0, d_tmpp2, naux, d_uk_sub, naux, 0.0, d_tmpp, r_pi, oz);
          const double* lk_vals = d_lam_k;
          if (r_pi <= r_uk) {
            r_cur = r_pi;
            st.r_cur = r_cur;
            const double* mp = d_tmpp;
            double* mkp = d_tmpp3;
            parallel_for(device, rpi64 * ruk64, [=] __device__(i64 idx) {
              const i64 col = idx / rpi64;
              mkp[idx] = mp[idx] * lk_vals[col];
            });
            v7_gemm(device, 'N', 'T', r_pi, r_pi, r_uk, 1.0, d_tmpp, r_pi, d_tmpp3, r_pi, 0.0, d_y0, r_pi, oz);
            sym_eigh(device, r_pi, d_y0, d_lam, h_eig);
            v7_gemm(device, 'N', 'N', naux, r_pi, r_pi, 1.0, d_tmpp2, naux, d_y0, r_pi, 0.0, d_nr, naux, oz);
            v7_gemm(device, 'T', 'N', r_uk, r_pi, r_pi, 1.0, d_tmpp3, r_pi, d_y0, r_pi, 0.0, d_tmpp4, r_uk, oz);
            v7_gemm(device, 'N', 'N', naux, r_pi, r_uk, 1.0, d_uk_sub, naux, d_tmpp4, r_uk, 0.0, d_zmat, naux, oz);
          } else {
            r_cur = r_uk;
            st.r_cur = r_cur;
            std::vector<double> h_q(static_cast<std::size_t>(rpi64) * static_cast<std::size_t>(ruk64));
            std::vector<double> h_r(static_cast<std::size_t>(ruk64) * static_cast<std::size_t>(ruk64));
            device.download(h_q.data(), d_tmpp, h_q.size() * sizeof(double));
            const int qr_rc = host_lapack::thin_qr(r_pi, r_uk, h_q.data(), h_r.data());
            LDFT_REQUIRE(qr_rc == 0, "DysonAuxSolver::eval_ground thin_qr failed with info=" << qr_rc);
            device.upload(d_tmpp, h_q.data(), h_q.size() * sizeof(double));
            device.upload(d_r1, h_r.data(), h_r.size() * sizeof(double));
            const double* rp = d_r1;
            double* rkp = d_r2;
            parallel_for(device, ruk64 * ruk64, [=] __device__(i64 idx) {
              const i64 col = idx / ruk64;
              rkp[idx] = rp[idx] * lk_vals[col];
            });
            v7_gemm(device, 'N', 'T', r_uk, r_uk, r_uk, 1.0, d_r1, r_uk, d_r2, r_uk, 0.0, d_y0, r_uk, oz);
            sym_eigh(device, r_uk, d_y0, d_lam, h_eig);
            v7_gemm(device, 'N', 'N', r_pi, r_uk, r_uk, 1.0, d_tmpp, r_pi, d_y0, r_uk, 0.0, d_tmpp3, r_pi, oz);
            v7_gemm(device, 'N', 'N', naux, r_uk, r_pi, 1.0, d_tmpp2, naux, d_tmpp3, r_pi, 0.0, d_nr, naux, oz);
            v7_gemm(device, 'T', 'N', r_uk, r_uk, r_uk, 1.0, d_r2, r_uk, d_y0, r_uk, 0.0, d_r4, r_uk, oz);
            v7_gemm(device, 'N', 'N', naux, r_uk, r_uk, 1.0, d_uk_sub, naux, d_r4, r_uk, 0.0, d_zmat, naux, oz);
          }
        }
      } else {
        // Full-rank path: complete-pivoted Cholesky Pi0 = L L^T via LAPACK dpstrf (~4.4x faster than dsyevd,
        // handles rank-deficient PSD Pi0 cleanly without inversion), with automatic sym_eigh fallback.
        double* d_lmat = d_tmpp2;
        if (next_rank >= 0) {
          r_cur = next_rank;
          if (r_cur > 0) device.copy(d_lmat, d_nr, sizeof(double) * naux64 * r_cur);
        } else if (!factor_psd_pivchol(device, naux, d_pi0, d_lmat, r_cur)) {
          device.copy(d_tmpp, d_pi0, static_cast<std::size_t>(nn) * sizeof(double));
          std::vector<double> h_ep;
          sym_eigh(device, naux, d_tmpp, d_lam, h_ep);
          const double ep_max = h_ep.empty() ? 0.0 : h_ep.back();
          const double pthr = 1.0e-14 * std::max(ep_max, 1.0);
          int first = 0;
          while (first < naux && h_ep[static_cast<std::size_t>(first)] <= pthr) ++first;
          r_cur = naux - first;
          if (r_cur > 0) {
            const i64 r64 = r_cur;
            const double* u_base = d_tmpp + static_cast<i64>(first) * naux64;
            const double* ep_base = d_lam + first;
            double* lmat_p = d_lmat;
            parallel_for(device, naux64 * r64, [=] __device__(i64 idx) {
              const i64 col = idx / naux64;
              const double ev_p = ep_base[col];
              lmat_p[idx] = u_base[idx] * ((ev_p > 0.0) ? sqrt(ev_p) : 0.0);
            });
          }
        }
        st.r_cur = r_cur;
        if (r_cur > 0) {
          if (next_rank >= 0) {
            device.upload(d_y0, next_y.data(), next_y.size() * sizeof(double));
            device.upload(d_lam, h_eig.data(), h_eig.size() * sizeof(double));
          } else {
            v7_gemm(device, 'N', 'N', naux, r_cur, naux, 1.0, d_k_aux, naux, d_lmat, naux, 0.0, d_tmp_nr, naux, oz);
            v7_gemm(device, 'T', 'N', r_cur, r_cur, naux, 1.0, d_lmat, naux, d_tmp_nr, naux, 0.0, d_y0, r_cur, oz);
            sym_eigh(device, r_cur, d_y0, d_lam, h_eig);
          }
          v7_gemm(device, 'N', 'N', naux, r_cur, r_cur, 1.0, d_lmat, naux, d_y0, r_cur, 0.0, d_nr, naux, oz);
          v7_gemm(device, 'N', 'N', naux, r_cur, naux, 1.0, d_k_aux, naux, d_nr, naux, 0.0, d_zmat, naux, oz);
        }
      }

      if (r_cur == 0) {
        device.zero(d_wc0, static_cast<std::size_t>(nn) * sizeof(double));
        if (use_uk && (need_mag || d_m_k_aux || d_m_v_lo)) {
          double* a0 = d_a0;
          const double* vl = d_v_lo;
          parallel_for(device, nn, [=] __device__(i64 idx) { a0[idx] = 0.5 * vl[idx]; });
          if (d_m_k_aux || d_m_v_lo) {
            v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_a0, naux, 0.0, d_tmpp, naux, oz);
            if (d_m_k_aux) {
              v7_gemm(device, 'N', 'N', naux, naux, naux, -scale, d_tmpp, naux, d_pi0, naux, 1.0, d_m_k_aux, naux, oz);
            }
            if (d_m_v_lo) {
              v7_gemm(device, 'N', 'N', naux, naux, naux, -scale * dk_dvlo, d_tmpp, naux, d_pi0, naux, 1.0, d_m_v_lo,
                      naux, oz);
            }
          }
        }
      } else {
        const i64 r64 = r_cur;
        const i64 rr = r64 * r64;
        v7_gemm(device, 'N', 'N', naux, r_cur, naux, 1.0, d_v_lo, naux, d_nr, naux, 0.0, d_vul, naux, oz);
        v7_gemm(device, 'T', 'N', r_cur, r_cur, naux, 1.0, d_nr, naux, d_vul, naux, 0.0, d_c0t, r_cur, oz);
        symmetrize_cm(device, r_cur, d_c0t);

        double* r1 = d_r1;
        const double* c0t = d_c0t;
        const double* lam_p = d_lam;
        parallel_for(device, r64, [=] __device__(i64 p) { r1[p] = c0t[p + p * r64] * f_sh_val(lam_p[p]); });
        std::vector<double> h_diag(static_cast<std::size_t>(r_cur));
        device.download(h_diag.data(), d_r1, h_diag.size() * sizeof(double));
        double ew = 0.0;
        for (double v : h_diag) ew += v;
        ec_dyson -= scale * ew;
        ew_m_total -= ew;

        const int oz_resp = need_mag ? nmr_mag_oz(device, oz) : oz;
        double* tnr = d_tmp_nr;
        const double* zm = d_zmat;
        parallel_for(device, naux64 * r64, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          tnr[idx] = zm[idx] * q_sh_val(lam_p[col]);
        });
        v7_gemm(device, 'N', 'T', naux, naux, r_cur, -1.0, d_tmp_nr, naux, d_vul, naux, 0.0, d_tmpp, naux, oz_resp);
        parallel_for(device, rr, [=] __device__(i64 idx) {
          const i64 p = idx % r64;
          const i64 q = idx / r64;
          if (p <= q) {
            const double v = q_sh_dd1(lam_p[p], lam_p[q]) * c0t[idx];
            r1[idx] = v;
            r1[q + p * r64] = v;
          }
        });
        v7_gemm(device, 'N', 'N', naux, r_cur, r_cur, 1.0, d_zmat, naux, d_r1, r_cur, 0.0, d_tmp_nr, naux, oz_resp);
        v7_gemm(device, 'N', 'T', naux, naux, r_cur, -1.0, d_tmp_nr, naux, d_zmat, naux, 0.0, d_wc0, naux, oz_resp);
        const double* tp_p = d_tmpp;
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 q = idx / naux64;
          if (p <= q) {
            const i64 pq = p + q * naux64;
            const i64 qp = q + p * naux64;
            const double val = 0.5 * (d_wc0[pq] + d_wc0[qp]) + tp_p[pq] + tp_p[qp];
            d_wc0[pq] = val;
            d_wc0[qp] = val;
          }
        });

        // Build A0 when need_mag OR when use_uk needs exact full-space M_K = -scale * Pi0 A0 Pi0.
        const bool need_a0 = need_mag || (use_uk && (d_m_v_lo != nullptr || d_m_k_aux != nullptr));
        if (need_a0) {
          double* dd1 = d_dd1;
          double* rm0 = need_mag ? d_rm0 : d_r2;
          double* zr = d_tmpp2;
          double* rval = d_rval;
          parallel_for(device, rr, [=] __device__(i64 idx) {
            const i64 p = idx % r64;
            const i64 q = idx / r64;
            if (p <= q) {
              const double r1v = r_sh_dd1(lam_p[p], lam_p[q]);
              const double v = r1v * c0t[idx];
              dd1[idx] = dd1[q + p * r64] = r1v;
              rm0[idx] = rm0[q + p * r64] = v;
            }
          });
          parallel_for(device, naux64 * r64, [=] __device__(i64 idx) {
            const i64 col = idx / naux64;
            const double r = r_sh_val(lam_p[col]);
            zr[idx] = zm[idx] * r;
            if (rval && idx % naux64 == 0) rval[col] = r;
          });
          v7_gemm(device, 'N', 'T', naux, naux, r_cur, 1.0, d_vul, naux, zr, naux, 0.0, d_tmpp, naux, oz_resp);
          v7_gemm(device, 'N', 'N', naux, r_cur, r_cur, 1.0, d_zmat, naux, rm0, r_cur, 0.0, d_tmp_nr, naux, oz_resp);
          v7_gemm(device, 'N', 'T', naux, naux, r_cur, 1.0, d_tmp_nr, naux, d_zmat, naux, 0.0, d_a0, naux, oz_resp);
          double* a0 = d_a0;
          const double* vl = d_v_lo;
          parallel_for(device, nn, [=] __device__(i64 idx) {
            const i64 p = idx % naux64;
            const i64 q = idx / naux64;
            if (p <= q) {
              const i64 pq = p + q * naux64;
              const i64 qp = q + p * naux64;
              const double val = 0.5 * vl[pq] + (tp_p[pq] + tp_p[qp]) + 0.5 * (a0[pq] + a0[qp]);
              a0[pq] = val;
              a0[qp] = val;
            }
          });
        }

        if (d_m_v_lo || d_m_k_aux) {
          if (d_m_v_lo) {
            const double* nr_p = d_nr;
            parallel_for(device, naux64 * r64, [=] __device__(i64 idx) {
              const i64 col = idx / naux64;
              tnr[idx] = nr_p[idx] * f_sh_val(lam_p[col]);
            });
            v7_gemm(device, 'N', 'T', naux, naux, r_cur, -scale, d_tmp_nr, naux, d_nr, naux, 1.0, d_m_v_lo, naux,
                    oz_resp);
          }
          if (use_uk) {
            // Exact full-space identity (zero off-subspace loss): M_K = -scale * Pi0 A0 Pi0.
            v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_a0, naux, 0.0, d_tmpp, naux, oz_resp);
            if (d_m_v_lo) {
              v7_gemm(device, 'N', 'N', naux, naux, naux, -scale * dk_dvlo, d_tmpp, naux, d_pi0, naux, 1.0, d_m_v_lo,
                      naux, oz_resp);
            }
            if (d_m_k_aux) {
              v7_gemm(device, 'N', 'N', naux, naux, naux, -scale, d_tmpp, naux, d_pi0, naux, 1.0, d_m_k_aux, naux,
                      oz_resp);
            }
          } else {
            parallel_for(device, rr, [=] __device__(i64 idx) {
              const i64 p = idx % r64;
              const i64 q = idx / r64;
              if (p <= q) {
                const double v = f_sh_dd1(lam_p[p], lam_p[q]) * c0t[idx];
                r1[idx] = v;
                r1[q + p * r64] = v;
              }
            });
            v7_gemm(device, 'N', 'N', naux, r_cur, r_cur, 1.0, d_nr, naux, d_r1, r_cur, 0.0, d_tmp_nr, naux, oz_resp);
            if (d_m_v_lo) {
              v7_gemm(device, 'N', 'T', naux, naux, r_cur, -scale * dk_dvlo, d_tmp_nr, naux, d_nr, naux, 1.0, d_m_v_lo,
                      naux, oz_resp);
            }
            if (d_m_k_aux) {
              v7_gemm(device, 'N', 'T', naux, naux, r_cur, -scale, d_tmp_nr, naux, d_nr, naux, 1.0, d_m_k_aux, naux,
                      oz_resp);
            }
          }
        }

        if (need_mag) {
          build_near_dd2_plan(device, r_cur, h_eig, d_c0t, /*is_mode2=*/true, st.dd2_plan);
        }
      }
    } else {
      // ralda_mode == 1: Exact unfloored neutral-X Gauss-Legendre lambda in [0, 1]
      device.copy(d_tmpp, d_pi0, static_cast<std::size_t>(nn) * sizeof(double));
      sym_eigh(device, naux, d_tmpp, d_xeig, h_eig);
      double* tp2 = d_tmpp2;
      const double* tp = d_tmpp;
      const double* xe = d_xeig;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double ev_p = xe[col];
        tp2[idx] = tp[idx] * ((ev_p > 0.0) ? sqrt(ev_p) : 0.0);
      });
      v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpp2, naux, d_tmpp, naux, 0.0, d_phalf, naux, oz);
      symmetrize_cm(device, naux, d_phalf);

      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_phalf, naux, d_k_aux, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_phalf, naux, 0.0, d_ux, naux, oz);
      sym_eigh(device, naux, d_ux, d_xeig, h_eig);

      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_k_aux, naux, d_phalf, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_ux, naux, 0.0, d_fmat, naux, oz);

      const double x_min = h_eig.empty() ? 0.0 : h_eig.front();
      const double x_max = h_eig.empty() ? 0.0 : h_eig.back();
      st.use_32_r1 = (x_max > 8.0 || x_min < -0.5);
      const auto& gl_lam = st.use_32_r1 ? gl32_lam : gl16_lam;
      const auto& gl_w = st.use_32_r1 ? gl32_w : gl16_w;
      const int n_gl = static_cast<int>(gl_lam.size());

      device.zero(d_wc0, static_cast<std::size_t>(nn) * sizeof(double));
      double ew = 0.0;
      double* tp_mut = d_tmpp;
      const double* fm = d_fmat;
      const double* q0v_p = d_q0v;

      for (int q = 0; q < n_gl; ++q) {
        const double lam = gl_lam[static_cast<std::size_t>(q)];
        const double wlam = gl_w[static_cast<std::size_t>(q)];
        const double wl = wlam * lam;

        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double denom = fmax(1.0 + lam * xe[col], 0.05);
          tp_mut[idx] = fm[idx] * (lam / denom);
        });
        device.copy(d_t0, d_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
        v7_gemm(device, 'N', 'T', naux, naux, naux, -1.0, d_tmpp, naux, d_fmat, naux, 1.0, d_t0, naux, oz);
        symmetrize_cm(device, naux, d_t0);

        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_t0, naux, d_pi0, naux, 0.0, d_q0, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_q0, naux, d_v_lo, naux, 0.0, d_q0v, naux, oz);

        ew -= wl * trace_prod(device, naux, d_q0v, d_pi0, true, d_acc);

        v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_q0v, naux, d_q0, naux, 0.0, d_tmpp, naux, oz);
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 c = idx / naux64;
          d_wc0[idx] -= wl * (q0v_p[p + c * naux64] + q0v_p[c + p * naux64] - lam * tp[idx]);
        });

        if (d_m_v_lo || d_m_k_aux) {
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_q0, naux, 0.0, d_tmpp, naux, oz);
          if (d_m_v_lo) {
            parallel_for(device, nn, [=] __device__(i64 idx) { d_m_v_lo[idx] -= (scale * wl) * tp[idx]; });
          }
          parallel_for(device, nn, [=] __device__(i64 idx) { tp2[idx] = d_pi0[idx] - lam * tp[idx]; });
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp2, naux, d_v_lo, naux, 0.0, d_tmpp, naux, oz);
          if (d_m_v_lo) {
            v7_gemm(device, 'N', 'N', naux, naux, naux, -scale * wl * dk_dvlo, d_tmpp, naux, d_tmpp2, naux, 1.0,
                    d_m_v_lo, naux, oz);
          }
          if (d_m_k_aux) {
            v7_gemm(device, 'N', 'N', naux, naux, naux, -scale * wl, d_tmpp, naux, d_tmpp2, naux, 1.0, d_m_k_aux, naux,
                    oz);
          }
        }
      }
      ec_dyson += scale * ew;
      ew_m_total += ew;
      symmetrize_cm(device, naux, d_wc0);
    }

    // 3b) Fused MR-OS-Ring (do_mr_ring) or v7.2 Design B ring_diff = c*[R_OS(V_hi) - R_OS(V_lo)] (do_mr_ring_diff).
    auto accum_os_ring_term = [&](const double* d_vh, double alpha_s, double w_ring, double* d_mv_pos, double* d_mv_neg,
                                  double* w_dst1, double* w_dst2, double& e_tot_acc, double& e_ss_acc) {
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_pi0, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 0.0, d_tmpp2, naux, oz);
      double* d_mu = d_tmpp3;
      sym_eigh(device, naux, d_tmpp2, d_mu, h_eig);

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
      ew_m_total += w_ring * (ew_tot - ew_ss);

      if (w_ring == 0.0) return;

      const double neg_half_a2 = -0.5 * alpha_s * alpha_s;
      double* tp = d_tmpp;
      const double* tp2 = d_tmpp2;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double mu = fmax(d_mu[col], 0.0);
        const double x1 = alpha_s * mu;
        const double coef = (w_ring * neg_half_a2 * mu) / ((1.0 + x1) * (1.0 + 0.5 * x1));
        tp[idx] = tp2[idx] * coef;
      });
      v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 1.0, d_wc0, naux, oz);
      symmetrize_cm(device, naux, d_wc0);

      if (d_mv_pos || d_mv_neg) {
        ArenaScope sc_mrg(ar);
        double* d_smr = ar.alloc<double>(nn);
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double mu = fmax(d_mu[col], 0.0);
          const double x1 = alpha_s * mu;
          const double coef = (w_ring * neg_half_a2) / ((1.0 + x1) * (1.0 + 0.5 * x1));
          tp[idx] = tp2[idx] * coef;
        });
        v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 0.0, d_smr, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_smr, naux, 0.0, d_tmpp, naux, oz);
        if (d_mv_pos) {
          v7_gemm(device, 'N', 'N', naux, naux, naux, +scale, d_tmpp, naux, d_pi0, naux, 1.0, d_mv_pos, naux, oz);
        }
        if (d_mv_neg) {
          v7_gemm(device, 'N', 'N', naux, naux, naux, -scale, d_tmpp, naux, d_pi0, naux, 1.0, d_mv_neg, naux, oz);
        }
      }

      if (need_mag) {
        const double s_list[2] = {alpha_s, 0.5 * alpha_s};
        double* w_dst[2] = {w_dst1, w_dst2};
        for (int pass = 0; pass < 2; ++pass) {
          const double s_cur = s_list[pass];
          parallel_for(device, nn, [=] __device__(i64 idx) {
            const i64 col = idx / naux64;
            const double mu = fmax(d_mu[col], 0.0);
            tp[idx] = tp2[idx] * (s_cur / (1.0 + s_cur * mu));
          });
          v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz);
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz);
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 0.0, w_dst[pass], naux, oz);
          symmetrize_cm(device, naux, w_dst[pass]);
        }
      }
    };

    // 3c) TenXC v8 Log-RPA OS-MR: g_log(mu/2; beta) = (ln(1 + s*mu) - s*mu) / (2 s^2), s = 0.5*beta > 0.
    //     Strictly concave everywhere (g'' = -0.5/(1 + s*mu)^2 < 0); exact 1st & 2nd derivatives share a single
    //     W_log = V^{1/2} (I + s V^{1/2} Pi0 V^{1/2})^{-1} V^{1/2} factor (half the magnetic matrices of ring_diff!).
    //     Dense RI with nonnegative gaps certifies X >= 0 before rounding. For these nodes retain
    //     the Cholesky response even in the tail, accumulating logdet - trace at second order.
    //     Other inputs keep the original Cholesky gate and clipped spectral tail.
    if (run_dyson && is_drpa) {
      if (scalar && d_l_lo && r_lo > 0 && d_z_lo) {
        // Exact subspace form: W_tilde - V_sub = -V_sub Pi0 W_tilde = -(L_lo (L_lo^T (Pi0 Z_lo))) Z_lo^T.
        v7_gemm(device, 'N', 'N', naux, r_lo, naux, 1.0, d_pi0, naux, d_z_lo, naux, 0.0, d_tmpp3, naux, oz);
        v7_gemm(device, 'T', 'N', r_lo, r_lo, naux, 1.0, d_l_lo, naux, d_tmpp3, naux, 0.0, d_tmpp2, r_lo, oz);
        v7_gemm(device, 'N', 'N', naux, r_lo, r_lo, 1.0, d_l_lo, naux, d_tmpp2, r_lo, 0.0, d_tmpp4, naux, oz);
        v7_gemm(device, 'N', 'T', naux, naux, r_lo, -1.0, d_tmpp4, naux, d_z_lo, naux, 0.0, d_wc0, naux, oz);
        symmetrize_cm(device, naux, d_wc0);
        if (d_m_v_lo) {
          v7_gemm(device, 'N', 'T', naux, naux, r_lo, -scale, d_tmpp3, naux, d_tmpp3, naux, 1.0, d_m_v_lo, naux, oz);
        }
      } else {
        const double* wt = d_wtilde;
        const double* vl = d_v_lo;
        parallel_for(device, nn, [=] __device__(i64 idx) { d_wc0[idx] = wt[idx] - vl[idx]; });
        if (d_m_v_lo) {
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_wtilde, naux, 0.0, d_tmpp, naux, oz);
          v7_gemm(device, 'N', 'N', naux, naux, naux, -scale, d_tmpp, naux, d_pi0, naux, 1.0, d_m_v_lo, naux, oz);
        }
      }
    }

    auto accum_log_rpa_term = [&](const double* d_v_src, const double* d_vh, double s_log, double w_ring,
                                  double* d_mv_pos, double* w_dst1, double* d_t, double& e_acc) {
      const bool staged = scalar || next_rank >= 0;
      auto& factor = log_factor[staged && d_vh == d_vlo_half_rd];
      if (!staged || !factor.valid) form_log(d_vh, d_pi0);
      const double inv_2s2 = 0.5 / (s_log * s_log);
      const double neg_half_w = -0.5 * w_ring;
      const int oz_lr = need_mag ? nmr_mag_oz(device, oz) : oz;

      // v9: X = U diag(x) U^T, Z = V^(1/2) U. Keep Z and t=s*x for
      // all three magnetic directions, not a second factorization per direction.
      if (mr_eta != 0.0) {
        double* d_mu = d_tmpp3;
        sym_eigh(device, naux, d_tmpp2, d_mu, h_eig);
        double ew = 0.0;
        for (double x : h_eig) ew += inv_2s2 * mr_log_integrand(s_log * x, mr_eta);
        e_acc += scale * ew;
        ew_m_total += w_ring * ew;
        if (w_ring == 0.0) return;

        double* z = need_mag ? w_dst1 : d_tmpp;
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp2, naux, 0.0, z, naux, oz_lr);
        // H(x)=g'(x)/x is regular at zero. dE/dPi=Z diag(x H) Z^T,
        // dE/dV=(Pi Z) diag(H) (Pi Z)^T; no inverse square roots.
        const double eta = mr_eta;
        double* tmp = d_tmpp4;
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double x = fmax(d_mu[col], 0.0);
          const double t = s_log * x;
          const double r = 1.0 / (1.0 + t), q = t * r;
          const double h = r * (-0.5 + eta * q * q * (1.0 + 3.0 * r));
          tmp[idx] = z[idx] * (x * h);
          if (d_t && idx % naux64 == 0) d_t[col] = t;
        });
        v7_gemm(device, 'N', 'T', naux, naux, naux, w_ring, tmp, naux, z, naux, 1.0, d_wc0, naux, oz_lr);
        symmetrize_cm(device, naux, d_wc0);
        if (d_mv_pos) {
          double* piz = d_tmpp2;
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, z, naux, 0.0, piz, naux, oz_lr);
          parallel_for(device, nn, [=] __device__(i64 idx) {
            const double t = s_log * fmax(d_mu[idx / naux64], 0.0);
            const double r = 1.0 / (1.0 + t), q = t * r;
            tmp[idx] = piz[idx] * (r * (-0.5 + eta * q * q * (1.0 + 3.0 * r)));
          });
          v7_gemm(device, 'N', 'T', naux, naux, naux, w_ring * scale, tmp, naux, piz, naux, 1.0, d_mv_pos, naux, oz_lr);
        }
        return;
      }

      if (naux >= 64 && host_lapack::available()) {
        if (!staged) {
          factor.a.resize(nn);
          device.download(factor.a.data(), d_tmpp2, factor.a.size() * sizeof(double));
          factor_log(factor, s_log);
        }
        if (factor.valid) {
          e_acc += scale * factor.energy;
          ew_m_total += w_ring * factor.energy;
          if (w_ring == 0.0) return;
          ArenaScope sc_mlog(ar);
          double* d_wlog = (need_mag && w_dst1) ? w_dst1 : ar.alloc<double>(nn);
          // Z = V^{1/2} U^{-1}, W_log = Z Z^T. Form the response as V Pi0 W_log
          // instead of subtracting nearly equal screens in the high-frequency tail.
          const bool is_lo = (d_vh == d_vlo_half_rd);
          const double* l_sub = is_lo ? d_l_lo : d_l_hi;
          const int r_sub = is_lo ? r_lo : r_hi;
          if (scalar && l_sub && r_sub > 0) {
            double* z_sub = d_tmpp;
            if (is_lo && mr_beta == 2.0 && d_z_lo) {
              device.copy(d_wlog, d_wtilde, nn * sizeof(double));
              z_sub = d_z_lo;
            } else {
              log_screen_sub(factor, l_sub, r_sub, d_wlog, oz_lr, z_sub);
            }
            // P_r = Pi0 @ Z_r (naux x r); Q_r = L^T @ P_r (r x r); VP_r = L @ Q_r (naux x r)
            v7_gemm(device, 'N', 'N', naux, r_sub, naux, 1.0, d_pi0, naux, z_sub, naux, 0.0, d_tmpp3, naux, oz_lr);
            v7_gemm(device, 'T', 'N', r_sub, r_sub, naux, 1.0, l_sub, naux, d_tmpp3, naux, 0.0, d_tmpp2, r_sub, oz_lr);
            v7_gemm(device, 'N', 'N', naux, r_sub, r_sub, 1.0, l_sub, naux, d_tmpp2, r_sub, 0.0, d_tmpp4, naux, oz_lr);
            v7_gemm(device, 'N', 'T', naux, naux, r_sub, neg_half_w, d_tmpp4, naux, z_sub, naux, 1.0, d_wc0, naux, oz_lr);
            symmetrize_cm(device, naux, d_wc0);
            if (d_mv_pos) {
              v7_gemm(device, 'N', 'T', naux, naux, r_sub, neg_half_w * scale, d_tmpp3, naux, d_tmpp3, naux, 1.0,
                      d_mv_pos, naux, oz_lr);
            }
            return;
          }
          if (scalar && is_lo && mr_beta == 2.0) {
            device.copy(d_wlog, d_wtilde, nn * sizeof(double));
          } else {
            log_screen(factor, d_vh, d_wlog, oz_lr);
          }
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_wlog, naux, 0.0, d_tmpp, naux, oz_lr);
          v7_gemm(device, 'N', 'N', naux, naux, naux, neg_half_w, d_v_src, naux, d_tmpp, naux, 1.0, d_wc0, naux, oz_lr);
          symmetrize_cm(device, naux, d_wc0);
          if (d_mv_pos) {
            v7_gemm(device, 'N', 'N', naux, naux, naux, neg_half_w * scale, d_tmpp, naux, d_pi0, naux, 1.0,
                    d_mv_pos, naux, oz_lr);
          }
          return;
        }
      }

      double* d_mu = d_tmpp3;
      sym_eigh(device, naux, d_tmpp2, d_mu, h_eig);

      double ew_log = 0.0;
      for (double mu : h_eig) {
        if (mu > 0.0) ew_log += inv_2s2 * log1pmx(s_log * mu);
      }
      e_acc += scale * ew_log;
      ew_m_total += w_ring * ew_log;

      if (w_ring == 0.0) return;

      double* tp = d_tmpp;
      const double* tp2 = d_tmpp2;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 col = idx / naux64;
        const double mu = fmax(d_mu[col], 0.0);
        tp[idx] = tp2[idx] * ((neg_half_w * mu) / (1.0 + s_log * mu));
      });
      v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz_lr);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz_lr);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 1.0, d_wc0, naux, oz_lr);
      symmetrize_cm(device, naux, d_wc0);

      if (d_mv_pos || need_mag) {
        ArenaScope sc_mlog(ar);
        double* d_wlog = (need_mag && w_dst1) ? w_dst1 : ar.alloc<double>(nn);
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double mu = fmax(d_mu[col], 0.0);
          tp[idx] = tp2[idx] / (1.0 + s_log * mu);
        });
        v7_gemm(device, 'N', 'T', naux, naux, naux, 1.0, d_tmpp, naux, d_tmpp2, naux, 0.0, d_tmpp4, naux, oz_lr);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_vh, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz_lr);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_vh, naux, 0.0, d_wlog, naux, oz_lr);
        symmetrize_cm(device, naux, d_wlog);
        if (d_mv_pos) {
          v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_wlog, naux, 0.0, d_tmpp, naux, oz_lr);
          v7_gemm(device, 'N', 'N', naux, naux, naux, neg_half_w * scale, d_tmpp, naux, d_pi0, naux, 1.0, d_mv_pos,
                  naux, oz_lr);
        }
      }
    };

    if (do_mr_ring) {
      accum_os_ring_term(d_vmr_half, alpha_mr, 1.0, d_m_v_hi, d_m_v_lo, d_wmr_1, d_wmr_2, ec_mr_ring_tot,
                         ec_mr_ring_ss);
    } else if (do_mr_ring_diff) {
      double e_tot_hi = 0.0, e_ss_hi = 0.0, e_tot_lo = 0.0, e_ss_lo = 0.0;
      accum_os_ring_term(d_vhi_half, 1.0, +c_rd, d_m_v_hi, nullptr, d_wmr_1, d_wmr_2, e_tot_hi, e_ss_hi);
      accum_os_ring_term(d_vlo_half_rd, 1.0, -c_rd, d_m_v_lo, nullptr, d_wmr_lo1, d_wmr_lo2, e_tot_lo, e_ss_lo);
      ec_mr_ring_tot += (e_tot_hi - e_ss_hi);  // stores R_OS(V_hi)
      ec_mr_ring_ss += (e_tot_lo - e_ss_lo);   // stores R_OS(V_lo)
    } else if (do_mr_log_rpa) {
      const double s_log = 0.5 * mr_beta;
      accum_log_rpa_term(d_v_hi, d_vhi_half, s_log, +c_rd, d_m_v_hi, d_wmr_1, d_mr_t_hi, ec_mr_ring_tot);
      accum_log_rpa_term(d_v_lo, d_vlo_half_rd, s_log, -c_rd, d_m_v_lo, d_wmr_lo1, d_mr_t_lo, ec_mr_ring_ss);
      if (need_mag && mr_eta == 0.0 && c_rd != 0.0) {
        // Reuse the two symmetric screens as difference and mean for all three field directions.
        // Nonzero eta stores eigenfactors instead and must retain them for the divided differences.
        double* diff = d_wmr_1;
        double* mean = d_wmr_lo1;
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const double hi = diff[idx], lo = mean[idx];
          diff[idx] = hi - lo;
          mean[idx] = 0.5 * (hi + lo);
        });
      }
    }

    if (use_ralda0 && need_mag && (do_mr_ring || do_mr_ring_diff || do_mr_log_rpa)) {
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, naux, d_pi0, naux, 0.0, d_tmpp4, naux, oz);
    }
    if (out_ew_m) *out_ew_m = ew_m_total;
  }

  void eval_mag(const double* d_pi0, const double* d_pi1, double* d_wc1, const DysonAuxFreqState& st) {
    Device& device = *dev;
    const i64 naux64 = naux;
    const i64 nn = naux64 * naux64;
    const int oz_m = nmr_mag_oz(device, oz);

    if (!run_dyson) {
      device.zero(d_wc1, static_cast<std::size_t>(nn) * sizeof(double));
    } else if (is_drpa) {
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wtilde, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, -1.0, d_tmpp, naux, d_wtilde, naux, 0.0, d_wc1, naux, oz_m);
      antisymmetrize_cm(device, naux, d_wc1);
    } else if (ralda_mode == 0) {
      const i64 r64 = r_k;
      const i64 rr = r64 * r64;
      v7_gemm(device, 'N', 'N', naux, r_k, naux, 1.0, d_pi1, naux, d_lk, naux, 0.0, d_nr, naux, oz_m);
      v7_gemm(device, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_r2, r_k, oz_m);
      v7_gemm(device, 'T', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r2, r_k, 0.0, d_r3, r_k, oz_m);
      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_r3, r_k, d_y0, r_k, 0.0, d_r1, r_k, oz_m);
      antisymmetrize_cm(device, r_k, d_r1);

      double* r2 = d_r2;
      double* r4 = d_r4;
      const double* dd1 = d_dd1;
      const double* r1 = d_r1;
      const double* r3 = d_r3;
      const double* r5 = d_r5;
      const double* c0t = d_c0t;
      const double* lam_p = d_lam;
      parallel_for(device, rr, [=] __device__(i64 idx) { r2[idx] = dd1[idx] * r1[idx]; });
      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r2, r_k, 0.0, d_r3, r_k, oz_m);
      v7_gemm(device, 'N', 'T', r_k, r_k, r_k, 1.0, d_r3, r_k, d_y0, r_k, 0.0, d_r4, r_k, oz_m);
      v7_gemm(device, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r4, r_k, 0.0, d_nr, naux, oz_m);
      v7_gemm(device, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 0.0, d_tmpp3, naux, oz_m);
      antisymmetrize_cm(device, naux, d_tmpp3);

      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi1, naux, d_a0, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi0, naux, d_tmpp3, naux, 1.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, naux, d_tmpp, naux, 0.0, d_tmpp2, naux, oz_m);
      const double* tp2 = d_tmpp2;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 q = idx / naux64;
        d_wc1[idx] = tp2[p + q * naux64] - tp2[q + p * naux64];
      });

      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi1, naux, d_tmpp4, naux, 0.0, d_tmpp, naux, oz_m);
      const double* tp = d_tmpp;
      double* tp2_mut = d_tmpp2;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 p = idx % naux64;
        const i64 q = idx / naux64;
        tp2_mut[idx] = tp[p + q * naux64] - tp[q + p * naux64];
      });
      v7_gemm(device, 'N', 'N', naux, r_k, naux, 1.0, d_tmpp2, naux, d_lk, naux, 0.0, d_nr, naux, oz_m);
      v7_gemm(device, 'T', 'N', r_k, r_k, naux, 1.0, d_lk, naux, d_nr, naux, 0.0, d_r3, r_k, oz_m);
      v7_gemm(device, 'T', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r3, r_k, 0.0, d_r4, r_k, oz_m);
      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_r4, r_k, d_y0, r_k, 0.0, d_r5, r_k, oz_m);
      antisymmetrize_cm(device, r_k, d_r5);

      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_r2, r_k, d_c0t, r_k, 0.0, d_r3, r_k, oz_m);
      parallel_for(device, rr, [=] __device__(i64 idx) { r4[idx] = dd1[idx] * c0t[idx]; });
      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_r4, r_k, d_r1, r_k, 0.0, d_r2, r_k, oz_m);

      parallel_for(device, rr, [=] __device__(i64 idx) {
        const i64 p = idx % r64;
        const i64 q = idx / r64;
        double v = dd1[idx] * r5[idx];
        const double lp = lam_p[p], lq = lam_p[q];
        const double m_pq = (lp < lq) ? lp : lq;
        const double thr = 1.0e-2 * (m_pq > 1.0 ? m_pq : 1.0);
        if (fabs(lp - lq) > thr) {
          const i64 idx_t = q + p * r64;
          const double num = (r3[idx] + r3[idx_t]) + (r2[idx] + r2[idx_t]);
          v += num / (lp - lq);
        }
        r4[idx] = v;
      });
      apply_near_dd2(device, r_k, /*is_mode2=*/false, st.dd2_plan, d_lam, d_dd1, d_r1, d_c0t, d_r2, d_r3, d_r4, oz_m);
      antisymmetrize_cm(device, r_k, d_r4);
      v7_gemm(device, 'N', 'N', r_k, r_k, r_k, 1.0, d_y0, r_k, d_r4, r_k, 0.0, d_r2, r_k, oz_m);
      v7_gemm(device, 'N', 'T', r_k, r_k, r_k, 1.0, d_r2, r_k, d_y0, r_k, 0.0, d_r3, r_k, oz_m);
      v7_gemm(device, 'N', 'N', naux, r_k, r_k, 1.0, d_lk, naux, d_r3, r_k, 0.0, d_nr, naux, oz_m);
      v7_gemm(device, 'N', 'T', naux, naux, r_k, 1.0, d_nr, naux, d_lk, naux, 1.0, d_wc1, naux, oz_m);
      antisymmetrize_cm(device, naux, d_wc1);
    } else if (ralda_mode == 2) {
      const int r_cur = st.r_cur;
      if (r_cur == 0) {
        device.zero(d_wc1, static_cast<std::size_t>(nn) * sizeof(double));
      } else {
        const i64 r64 = r_cur;
        const i64 rr = r64 * r64;
        // H = Pi1 is skew. Reuse Y = H Z for both Z^T H Vul = -Y^T Vul and
        // Z^T H Vlo = -Y^T Vlo. All three terms with left factor Z accumulate
        // into one r x n bracket; tmpp3 holds Y only until its last read.
        double* y = d_tmpp3;
        double* bracket = d_tmpp2;
        v7_gemm(device, 'N', 'N', naux, r_cur, naux, 1.0, d_pi1, naux, d_zmat, naux, 0.0, y, naux, oz_m);
        v7_gemm(device, 'T', 'N', r_cur, r_cur, naux, 1.0, d_zmat, naux, y, naux, 0.0, d_r1, r_cur, oz_m);
        v7_gemm(device, 'T', 'N', r_cur, r_cur, naux, -1.0, y, naux, d_vul, naux, 0.0, d_r5, r_cur, oz_m);
        v7_gemm(device, 'T', 'N', r_cur, naux, naux, 1.0, y, naux, d_v_lo, naux, 0.0, bracket, r_cur, oz_m);

        double* r1 = d_r1;
        double* r2 = d_r2;
        double* r4 = d_r4;
        const double* dd1 = d_dd1;
        const double* r3 = d_r3;
        const double* r5 = d_r5;
        const double* lam_p = d_lam;
        const double* rval = d_rval;
        parallel_for(device, r64 * naux64, [=] __device__(i64 idx) {
          const i64 p = idx % r64;
          const i64 q = idx / r64;
          bracket[idx] *= rval[p];
          // Only the first r columns are present in the r x r spectral arrays.
          if (q < r64 && p <= q) {
            const i64 tr = q + p * r64;
            const double skew = 0.5 * (r1[idx] - r1[tr]);
            r1[idx] = skew;
            r1[tr] = -skew;
            r2[idx] = dd1[idx] * skew;
            r2[tr] = -dd1[tr] * skew;
          }
        });
        // U = dd1 o skew(Z^T Y). Consume U before the near-pair work reuses r2.
        v7_gemm(device, 'N', 'T', r_cur, naux, r_cur, -1.0, d_r2, r_cur, d_vul, naux, 1.0, bracket, r_cur, oz_m);
        v7_gemm(device, 'N', 'N', r_cur, r_cur, r_cur, 1.0, d_r2, r_cur, d_c0t, r_cur, 0.0, d_r3, r_cur, oz_m);
        v7_gemm(device, 'N', 'N', r_cur, r_cur, r_cur, 1.0, d_rm0, r_cur, d_r1, r_cur, 0.0, d_r2, r_cur, oz_m);
        parallel_for(device, rr, [=] __device__(i64 idx) {
          const i64 p = idx % r64;
          const i64 q = idx / r64;
          const double xp = lam_p[p], xq = lam_p[q];
          const double lo = (xp < xq) ? xp : xq;
          const double hi = (xp < xq) ? xq : xp;
          const double thr = 1.0e-2 * sh_interval_scale(lo, hi);
          double v = 0.0;
          if (hi - lo > thr) {
            const i64 idx_t = q + p * r64;
            v = ((r3[idx] + r3[idx_t]) + (r2[idx] + r2[idx_t])) / (xp - xq);
          }
          r4[idx] = v;
        });
        apply_near_dd2(device, r_cur, /*is_mode2=*/true, st.dd2_plan, d_lam, d_dd1, d_r1, d_c0t, d_r2, d_r3, d_r4, oz_m);
        parallel_for(device, rr, [=] __device__(i64 idx) {
          const i64 p = idx % r64;
          const i64 q = idx / r64;
          if (p <= q) {
            const i64 tr = q + p * r64;
            const double t = 0.5 * (r4[idx] - r4[tr]) + dd1[idx] * (r5[idx] - r5[tr]);
            r4[idx] = t;
            r4[tr] = -t;
          }
        });

        // Alt(A) = A - A^T. Since T = r4 is skew, Alt(Z T Z^T / 2) = Z T Z^T.
        // W1 = Alt(Z [diag(r) Y^T Vlo - U Vul^T - T Z^T / 2] - K H A0).
        v7_gemm(device, 'N', 'T', r_cur, naux, r_cur, -0.5, d_r4, r_cur, d_zmat, naux, 1.0, bracket, r_cur, oz_m);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi1, naux, d_a0, naux, 0.0, d_tmpp, naux, oz_m);
        v7_gemm(device, 'N', 'N', naux, naux, naux, -1.0, d_k_aux, naux, d_tmpp, naux, 0.0, d_tmpp3, naux, oz_m);
        v7_gemm(device, 'N', 'N', naux, naux, r_cur, 1.0, d_zmat, naux, bracket, r_cur, 1.0, d_tmpp3, naux, oz_m);
        const double* tp3 = d_tmpp3;
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 tr = idx / naux64 + (idx % naux64) * naux64;
          d_wc1[idx] = tp3[idx] - tp3[tr];
        });
      }
    } else {
      const auto& gl_lam = st.use_32_r1 ? gl32_lam : gl16_lam;
      const auto& gl_w = st.use_32_r1 ? gl32_w : gl16_w;
      const int n_gl = static_cast<int>(gl_lam.size());
      device.zero(d_wc1, static_cast<std::size_t>(nn) * sizeof(double));
      double* tp = d_tmpp;
      const double* xe = d_xeig;
      const double* fm = d_fmat;
      const double* vl = d_v_lo;
      const double* q0v_p = d_q0v;
      double* s0_p = d_s0;
      const double* tp3 = d_tmpp3;
      for (int q = 0; q < n_gl; ++q) {
        const double lam = gl_lam[static_cast<std::size_t>(q)];
        const double wl = gl_w[static_cast<std::size_t>(q)] * lam;
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 col = idx / naux64;
          const double denom = fmax(1.0 + lam * xe[col], 0.05);
          tp[idx] = fm[idx] * (lam / denom);
        });
        device.copy(d_t0, d_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
        v7_gemm(device, 'N', 'T', naux, naux, naux, -1.0, d_tmpp, naux, d_fmat, naux, 1.0, d_t0, naux, oz);
        symmetrize_cm(device, naux, d_t0);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_t0, naux, d_pi0, naux, 0.0, d_q0, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_q0, naux, d_v_lo, naux, 0.0, d_q0v, naux, oz);
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 c = idx / naux64;
          s0_p[idx] = vl[idx] - lam * q0v_p[c + p * naux64];
        });
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_t0, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, -lam, d_tmpp, naux, d_t0, naux, 0.0, d_tmpp2, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp2, naux, d_pi0, naux, 1.0, d_tmpp, naux, oz);
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_s0, naux, 0.0, d_tmpp3, naux, oz);
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const i64 p = idx % naux64;
          const i64 c = idx / naux64;
          d_wc1[idx] -= wl * (tp3[p + c * naux64] - tp3[c + p * naux64]);
        });
      }
      antisymmetrize_cm(device, naux, d_wc1);
    }

    if (do_mr_ring) {
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wmr_1, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, -1.0, d_tmpp, naux, d_wmr_1, naux, 1.0, d_wc1, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wmr_2, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, +2.0, d_tmpp, naux, d_wmr_2, naux, 1.0, d_wc1, naux, oz_m);
      antisymmetrize_cm(device, naux, d_wc1);
    } else if (do_mr_ring_diff && c_rd != 0.0) {
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wmr_1, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, -c_rd, d_tmpp, naux, d_wmr_1, naux, 1.0, d_wc1, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wmr_2, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, +2.0 * c_rd, d_tmpp, naux, d_wmr_2, naux, 1.0, d_wc1, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wmr_lo1, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, +c_rd, d_tmpp, naux, d_wmr_lo1, naux, 1.0, d_wc1, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wmr_lo2, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, -2.0 * c_rd, d_tmpp, naux, d_wmr_lo2, naux, 1.0, d_wc1, naux, oz_m);
      antisymmetrize_cm(device, naux, d_wc1);
    } else if (do_mr_log_rpa && c_rd != 0.0 && mr_eta != 0.0) {
      // Daleckii-Krein: [g'](a,b) o (Z^T Pi1 Z). Use q=t/(1+t), r=1/(1+t):
      // s*g'=-q/2+eta*(4q^3-3q^4), [q](a,b)=s*r_a*r_b. The polynomial
      // divided difference works unchanged at exact and near degeneracies.
      const double eta = mr_eta;
      auto add_screened = [&](const double* z, const double* t, double weight) {
        double* tmp = d_tmpp;
        double* m = d_tmpp2;
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_pi1, naux, z, naux, 0.0, tmp, naux, oz_m);
        v7_gemm(device, 'T', 'N', naux, naux, naux, 1.0, z, naux, tmp, naux, 0.0, m, naux, oz_m);
        parallel_for(device, nn, [=] __device__(i64 idx) {
          const double a = t[idx % naux64], b = t[idx / naux64];
          const double ra = 1.0 / (1.0 + a), rb = 1.0 / (1.0 + b);
          const double u = a * ra, v = b * rb;
          const double squares = u * u + v * v;
          const double dd = 4.0 * (squares + u * v) - 3.0 * (u + v) * squares;
          m[idx] *= ra * rb * (-0.5 + eta * dd);
        });
        v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, z, naux, m, naux, 0.0, tmp, naux, oz_m);
        v7_gemm(device, 'N', 'T', naux, naux, naux, weight, tmp, naux, z, naux, 1.0, d_wc1, naux, oz_m);
      };
      add_screened(d_wmr_1, d_mr_t_hi, +c_rd);
      add_screened(d_wmr_lo1, d_mr_t_lo, -c_rd);
      antisymmetrize_cm(device, naux, d_wc1);
    } else if (do_mr_log_rpa && c_rd != 0.0) {
      // For skew Pi1, W_hi Pi1 W_hi - W_lo Pi1 W_lo = T - T^T,
      // T = (W_hi - W_lo) Pi1 (W_hi + W_lo)/2. The LR response is already skew.
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_wmr_1, naux, d_pi1, naux, 0.0, d_tmpp, naux, oz_m);
      v7_gemm(device, 'N', 'N', naux, naux, naux, 1.0, d_tmpp, naux, d_wmr_lo1, naux, 0.0, d_tmpp2, naux, oz_m);
      const double* t = d_tmpp2;
      const double weight = -0.5 * c_rd;
      parallel_for(device, nn, [=] __device__(i64 idx) {
        const i64 tr = idx / naux64 + (idx % naux64) * naux64;
        d_wc1[idx] += weight * (t[idx] - t[tr]);
      });
    }
  }
};

// ---------------------------------------------------------------------------
// Part A: Exact 2-index GPU LR-ph-Dyson RPA (+ F_xc) Casida/ACFD response
// ---------------------------------------------------------------------------

void run_part_a_dyson(DysonAuxSolver& dyson, Device& dev, const GtoDf& df_j, const double* d_co_full,
                      int nocc_full, const double* points,
                      int npoints, int naux, int noc, int nv, const double* d_eo, const double* d_ev,
                      const double* eo, const double* ev, const double* d_b0, double* d_b1,
                      const double* d_f1_oo_row, const double* d_f1_vv_row,
                      const double* omegas, const double* weights, int nomega, const V7NmrOpts& opts, bool do_dyson,
                      bool do_mr_ring, bool do_mr_ring_diff, bool do_mr_log_rpa, bool dense_psd, const double* d_v_lo,
                      const double* d_v_hi, double* d_p0_oo, double* d_p0_vv, double* d_gam0, double* d_p1_oo,
                      double* d_p1_vv, double* d_gam1, double* d_m_v_lo, double* d_m_v_hi, double* d_m_k_aux,
                      double& ec_dyson, double& ec_mr_ring_tot, double& ec_mr_ring_ss, double* out_e_omega = nullptr,
                      double* out_de_dw = nullptr) {
  ec_dyson = 0.0;
  ec_mr_ring_tot = 0.0;
  ec_mr_ring_ss = 0.0;
  if (nomega <= 0 || noc <= 0 || nv <= 0 || (!do_dyson && !do_mr_ring && !do_mr_ring_diff && !do_mr_log_rpa)) return;

  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nn = naux64 * naux64;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = naux64 * nov;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const bool need_mag = opts.need_mag;
  const int oz = (opts.ozaki_slices == 0 && v7_nmr_f32_enabled()) ? -2 : opts.ozaki_slices;
  constexpr double kSpinFactor = 2.0;

  ArenaScope sc_a(dev.arena());
  auto& ar = dev.arena();

  dyson.init(dev, df_j, d_co_full, nocc_full, points, npoints, naux, opts, do_dyson, do_mr_ring, do_mr_ring_diff,
             do_mr_log_rpa, d_v_lo, d_v_hi);
  if (!dyson.active()) return;

  dyson.dense_psd = dense_psd;
  // Lean 1-direction streaming per-frequency workspace:
  //   8 * nbuf (d_xr, d_xi, d_yr, d_yi, d_s1..d_s4; down from 19 * nbuf!) and 1 * nn each for d_pi1 & d_wc1!
  double* d_xr = ar.alloc<double>(nbuf);
  double* d_xi = ar.alloc<double>(nbuf);
  double* d_yr = ar.alloc<double>(nbuf);
  double* d_yi = ar.alloc<double>(nbuf);
  double* d_s1 = ar.alloc<double>(nbuf);
  double* d_s2 = ar.alloc<double>(nbuf);
  double* d_s3 = need_mag ? ar.alloc<double>(nbuf) : nullptr;
  double* d_s4 = need_mag ? ar.alloc<double>(nbuf) : nullptr;
  double* d_too = ar.alloc<double>(noo);
  double* d_tvv = ar.alloc<double>(nvv);

  double* d_pi0 = ar.alloc<double>(nn);
  double* d_pi1 = need_mag ? ar.alloc<double>(nn) : nullptr;
  double* d_wc0 = ar.alloc<double>(nn);
  double* d_wc1 = need_mag ? ar.alloc<double>(nn) : nullptr;
  // Polarization scratch is disjoint in time from eval_ground and eval_mag.
  double* d_tmpp = dyson.d_tmpp;
  const int oz_resp = need_mag ? nmr_mag_oz(dev, oz) : oz;

  // Reuse only scratch dead between ground and magnetic stages.
  const bool pipeline = need_mag && dense_psd && do_mr_log_rpa && dyson.mr_eta == 0.0 && dyson.use_ralda2 &&
                        !dyson.use_uk && naux >= 64 && naux <= DysonAuxSolver::kMaxStagedAux &&
                        nomega > 1 && host_lapack::has_pstrf();

  // The scalar path has three host log factors (matrix + inverse) and
  // two independent diagonals, not the pivot workspace. Budget those buffers
  // independently so the pivot limit does not disable all three shortcuts.
  const bool scalar_room = (6 * nn + 2 * naux64) * sizeof(double) <= (64ULL << 20);
  dyson.scalar_logs = opts.common_window && need_mag && dense_psd && do_dyson && dyson.is_drpa && do_mr_log_rpa &&
                      dyson.mr_eta == 0.0 && naux >= 64 && scalar_room && host_lapack::available();

  // Move well-separated virtual pairs to a first-order rotated basis.
  // For G_a = 1/(e_a-e_i-iw), G_a F_ab G_b = (G_a-G_b) R_ab,
  // R_ab=F_ab/(e_b-e_a) symmetric. Hence B1'=B1+R B0 and only
  // F_near remains inside the frequency loop. Keep ALL near pairs
  // explicitly (including degeneracies); this split is not a truncation.
  // d_b1 is a private device copy and is dead after this log-RPA call.
  constexpr int max_rot_occ = 32;
  const bool rotate = dyson.scalar_logs && nv >= 64 && noc <= max_rot_occ;
  double* rotation = rotate ? ar.alloc<double>(3 * nvv) : nullptr;
  int* near_count = rotate ? ar.alloc<int>(nv) : nullptr;
  int* near_index = rotate ? ar.alloc<int>(nvv) : nullptr;
  const int panels = naux * noc;
  // Keep at most eight bits of amplification per divided difference.
  // Pairs at and below the boundary (including each degenerate block)
  // are still integrated directly without an energy division.
  const double split = nv >= 320 ? 1. / 256. : 0.04;
  int width = 0;
  // The commutator needs a virtual square, not an auxiliary square.
  // After the frequency loop d_s1 is dead and has nv * panels slots.
  // Allow diffuse orbital bases with more virtuals than auxiliaries.
  if (rotate && nv <= panels && nbuf <= 2147483647LL) {
    for (int a = 0; a < nv; ++a) {
      int count = 0;
      for (int b = 0; b < nv; ++b) count += std::abs(ev[a] - ev[b]) <= split;
      width = std::max(width, count);
    }
  }
  constexpr int tiles = 96;
  const bool ward = width > 0 && width <= 32 && panels >= width * tiles;
  if (rotate) {
    parallel_for(dev, nv64, [=] __device__(i64 a) {
      int count = 0;
      for (int b = 0; b < nv; ++b) {
        const double gap = d_ev[b] - d_ev[a];
        const bool near = fabs(gap) <= split;
        if (near) near_index[a + count++ * nv64] = b;
        for (int x = 0; x < 3; ++x) {
          const i64 k = x * nvv + a * nv64 + b;
          rotation[k] = near ? 0.0 : d_f1_vv_row[k] / gap;
        }
      }
      near_count[a] = count;
    });
    for (int x = 0; x < 3; ++x)
      v7_gemm(dev, 'T', 'N', nv, panels, nv, 1.0, rotation + x * nvv, nv, d_b0, nv, 1.0, d_b1 + x * nbuf, nv, oz);
  }
  const bool tile_near = ward && (dev.compute_capability() == 86 || dev.compute_capability() == 89) &&
                         naux > 768 && oz_resp == 7;
  auto near_action = [&](const double* a, const double* foo, const double* fvv, const double* b1, double* out) {
    if (tile_near) {
      // Four occupied rows share each virtual coefficient and each
      // occupied input value. Keep the two dot orders unchanged.
      const int groups = (noc + 3) / 4;
      parallel_for(dev, naux64 * groups * nv, [=] __device__(i64 k) {
        const int row = int(k) / nv, v = int(k) % nv, i = (row % groups) * 4;
        const int base = (row / groups) * noc * nv;
        double sum[4] = {};
        for (int j = 0; j < near_count[v]; ++j) {
          const int u = near_index[v + j * nv];
          const double w = fvv[v * nv + u];
#pragma unroll
          for (int t = 0; t < 4; ++t)
            if (i + t < noc) sum[t] += w * a[base + (i + t) * nv + u];
        }
        for (int j = 0; j < noc; ++j) {
          const double x = a[base + j * nv + v];
#pragma unroll
          for (int t = 0; t < 4; ++t)
            if (i + t < noc) sum[t] += foo[(i + t) * noc + j] * x;
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int l = base + (i + t) * nv + v;
          if (i + t < noc) out[l] = b1 ? b1[l] + sum[t] : -sum[t];
        }
      });
      return;
    }
    parallel_for(dev, nbuf, [=] __device__(i64 k) {
      const int v = k % nv64;
      const int i = (k / nv64) % noc64;
      double sum = 0.0;
      for (int j = 0; j < near_count[v]; ++j) {
        const int u = near_index[v + j * nv64];
        sum += fvv[v * nv64 + u] * a[k + u - v];
      }
      for (int j = 0; j < noc; ++j) sum += foo[i * noc64 + j] * a[k + (j - i) * nv64];
      out[k] = b1 ? b1[k] + sum : -sum;
    });
  };

  // Retain direct quadrature for near pairs where a divided difference
  // loses accuracy. Partition the long dot deterministically; the two
  // ordered contributions update a single symmetric/antisymmetric pair.
  auto near_vv = [&](const double* ar0, const double* br0, const double* ai0, const double* bi0,
                     double* scratch, double* dst, double scale, bool skew) {
    const i64 pairs = nv64 * width;
    if (tile_near) {
      // The list is ordered by virtual index. Walk backward from the
      // upper end in groups of four so the four streams at i are read
      // only once. Keep every p traversal and reduction slot unchanged.
      const int groups = (width + 3) / 4, stripe = groups * nv;
      parallel_for(dev, stripe * tiles, [=] __device__(i64 k) {
        const int a = int(k) % nv, group = (int(k) / nv) % groups;
        const int tile = int(k) / stripe, last = near_count[a] - 1 - 4 * group;
        if (last < 0 || near_index[a + last * nv] < a + int(skew)) return;
        int b[4];
        double ab[4] = {}, ba[4] = {};
#pragma unroll
        for (int t = 0; t < 4; ++t) b[t] = last >= t ? near_index[a + (last - t) * nv] : -1;
        for (int p = tile; p < panels; p += tiles) {
          const int i = a + p * nv;
          const double ar = ar0[i], ai = ai0[i], br = br0[i], bi = bi0[i];
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            if (b[t] < a + int(skew)) continue;
            const int j = b[t] + p * nv;
            ab[t] += ar * br0[j] - ai * bi0[j];
            ba[t] += ar0[j] * br - ai0[j] * bi;
          }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t)
          if (b[t] >= a + int(skew))
            scratch[a + (last - t) * nv + tile * pairs] = skew ? ab[t] - ba[t] : 0.5 * (ab[t] + ba[t]);
      });
    } else parallel_for(dev, pairs * tiles, [=] __device__(i64 k) {
      const int a = k % nv64;
      const int slot = (k / nv64) % width;
      if (slot >= near_count[a]) return;
      const int b = near_index[a + slot * nv64];
      if (b < a || (skew && a == b)) return;
      double ab = 0., ba = 0.;
      for (i64 p = k / pairs; p < panels; p += tiles) {
        const i64 i = a + p * nv64, j = b + p * nv64;
        ab += ar0[i] * br0[j] - ai0[i] * bi0[j];
        ba += ar0[j] * br0[i] - ai0[j] * bi0[i];
      }
      scratch[k] = skew ? ab - ba : 0.5 * (ab + ba);
    });
    parallel_for(dev, pairs, [=] __device__(i64 k) {
      const int a = k % nv64, slot = k / nv64;
      if (slot >= near_count[a]) return;
      const int b = near_index[k];
      if (b < a || (skew && a == b)) return;
      double sum = 0.;
      for (int t = 0; t < tiles; ++t) sum += scratch[k + t * pairs];
      const double v = dst[a * nv64 + b] + scale * sum;
      dst[a * nv64 + b] = v;
      if (a != b) dst[b * nv64 + a] = skew ? -v : v;
    });
  };

  // For a small virtual square and long contraction the INT8 packing and
  // reduction cost more than native DGEMM. Leave explicit slice policies alone.
  const int vv_k = static_cast<int>(naux64 * noc64);
  const bool native_vv = need_mag && nv >= 16 && nv <= 128 && vv_k >= 1024 && nvv * vv_k >= (1LL << 24) &&
                         oz == 0 && !std::getenv("LOUPDFT_NMR_MAG_OZ") && !std::getenv("LOUPDFT_OZAKI") &&
                         ozaki_enabled(dev);
  auto vv_product = [&](const double* left, const double* right, double alpha, double beta) {
    if (native_vv) {
      gemm_batched(dev, 'N', 'T', nv, nv, vv_k, alpha, left, nv, 0, right, nv, 0, beta, d_tvv, nv, 0, 1);
    } else {
      v7_gemm(dev, 'N', 'T', nv, nv, vv_k, alpha, left, nv, right, nv, beta, d_tvv, nv, oz_resp);
    }
  };
  // Bound the integer plane footprint so an otherwise bandwidth-bound
  // contraction accumulates once, not one FP64 sweep per diagonal. Split
  // only the free rows, preserving K order, exponents and slice policies.
  const int rows = static_cast<int>(nov);
  int slab = rows;
  if (ward && oz_resp >= 6 && oz_resp <= 8 && nbuf > (1 << 21) && naux >= 128) {
    const int limit = (1 << 21) / ((naux + 3) & ~3) / 128 * 128;
    const int parts = (rows + limit - 1) / limit;
    slab = (rows + parts * 128 - 1) / (parts * 128) * 128;
  }
  // Occupied counterpart of the virtual commutator. For fixed a,
  // (e_j-e_i) G_ia G_ja = G_ja-G_ia. Integrate the long products for
  // diagonal / nearly degenerate pairs only; no pair is dropped. Unlike
  // virtuals there is no occupied basis rotation or second gap division.
  // Limit cancellation amplification to eight bits in this division.
  constexpr double occ_split = 1. / 256.;
  const i64 occ_k = naux64 * nv64;
  int off_diag = 0;
  int* occ_pairs = nullptr;
  if (ward && noc >= 4) {
    // Pack both orders, then the diagonal, so the magnetic pass can skip
    // all diagonal dots. Keep dense products for large degenerate blocks.
    // ward bounds PIA to int and noc <= max_rot_occ.
    int pairs[max_rot_occ * max_rot_occ];
    for (int j = 0; j < noc; ++j)
      for (int i = 0; i < noc; ++i)
        if (i != j && std::abs(eo[j] - eo[i]) <= occ_split) pairs[off_diag++] = i + noc * j;
    // On the direct-dot path below 16 occupied rows, require a
    // reduction in the number of long products even after the four
    // dense commutator contractions outside the quadrature.
    if (off_diag + noc <= 4 * noc && (noc >= 16 || off_diag + noc <= noo / 2)) {
      for (int i = 0; i < noc; ++i) pairs[off_diag + i] = i * (noc + 1);
      occ_pairs = ar.alloc<int>(off_diag + noc);
      dev.upload(occ_pairs, pairs, (off_diag + noc) * sizeof(int));
      dev.zero(d_too, noo * sizeof(double));
    }
  }
  auto occ_product = [&](const double* a, const double* b, const double* ai, const double* bi,
                         double* t1, double* t2, bool skew) {
    if (!occ_pairs) {
      occupied_product(dev, naux, noc, nv, a, b, ai, bi, t1, t2, d_too, oz_resp);
      return;
    }
    const int count = skew ? off_diag : off_diag + noc;
    if (!count) return;
    reduce_rows_tiled_k<1>(dev, count, occ_k, [=] __device__(i64 slot, i64 k, double* acc) {
      const int row = occ_pairs[slot], i = row % noc, j = row / noc;
      const int offset = int(k) + (int(k) / nv) * ((noc - 1) * nv);
      const int l = offset + i * nv, r = offset + j * nv;
      acc[0] += a[l] * b[r] - ai[l] * bi[r];
    }, t1);
    parallel_for(dev, count, [=] __device__(i64 slot) { d_too[occ_pairs[slot]] = t1[slot]; });
  };
  // Yr dies after both ground density products, before S4 is used
  // for any magnetic direction. Give its old slot to invariant B0
  // and frequency-local W0 digits without growing the arena.
  OzakiTransport packed;
  const bool reuse = ward && oz_resp == 7 && packed.prepare(dev, rows, naux, slab, d_b0, d_yr);
  if (ward) df_j.mark_field_path(GtoDf::Ward);
  if (rotate && nv >= 320) df_j.mark_field_path(GtoDf::Narrow);
  if (dyson.window_roots) df_j.mark_field_path(GtoDf::WindowRoots);
  if (occ_pairs) df_j.mark_field_path(GtoDf::Occupied);
  if (tile_near) df_j.mark_field_path(GtoDf::Tiled);
  if (reuse) df_j.mark_field_path(GtoDf::Transport);
  if (reuse) d_yr = d_s4;
  auto transport = [&](const double* a, char tb, const double* w, double* y) {
    if (reuse) return packed.apply(dev, a, tb, w, y);
    for (int p = 0; p < rows; p += slab)
      v7_gemm(dev, 'N', tb, std::min(rows - p, slab), naux, naux, 1., a + p, rows, w, naux, 0., y + p, rows, oz_resp);
  };
  auto form_pi0 = [&](const double* xr, double* pi) {
    v7_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov), 2.0 * kSpinFactor, d_b0, static_cast<int>(nov), xr,
            static_cast<int>(nov), 0.0, pi, naux, oz);
    symmetrize_cm(dev, naux, pi);
  };
  for (int m = 0; m < nomega; ++m) {
    ArenaScope sc_freq(ar);
    const double w = omegas[m];
    const double w2 = w * w;
    const double scale = weights[m] / kTwoPi;

    // 1) Form Xr, Xi and Pi0 = (2*s) * B0^T @ Xr
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 i = (idx / nv64) % noc64;
      const double d = d_ev[a] - d_eo[i];
      const double inv = 1.0 / (d * d + w2);
      const double b = d_b0[idx];
      d_xr[idx] = b * (d * inv);
      d_xi[idx] = b * (w * inv);
    });
    if ((!pipeline && !dyson.scalar_logs) || m == 0) form_pi0(d_xr, d_pi0);
    if (dyson.scalar_logs && m == 0) dyson.stage_scalar(d_pi0);
    const bool stage = pipeline && m + 1 < nomega;
    const bool early = stage && dyson.overlap;
    auto prepare_next = [&](double* pi) {
      const double wnext2 = omegas[m + 1] * omegas[m + 1];
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const double d = d_ev[idx % nv64] - d_eo[(idx / nv64) % noc64];
        const double inv = 1.0 / (d * d + wnext2);
        d_s3[idx] = d_b0[idx] * (d * inv);
      });
      form_pi0(d_s3, pi);
      if (dyson.scalar_logs) dyson.stage_scalar(pi);
      else dyson.stage_pivot(pi);
    };
    // Pi1 is dead until the magnetic stage. Use its storage for the next
    // polarization so the CPU pivot can run throughout this ground response.
    if (early) prepare_next(d_pi1);

    // 2) Ground-state Dyson + optional MR-OS-Ring -> Wc0, energies, m_v_lo/hi, m_k_aux, frequency-common factors
    DysonAuxFreqState fstate;
    double ew_m = 0.0;
    dyson.eval_ground(d_pi0, scale, d_wc0, d_m_v_lo, d_m_v_hi, d_m_k_aux, ec_dyson, ec_mr_ring_tot, ec_mr_ring_ss,
                      fstate, &ew_m);
    if (out_e_omega) out_e_omega[m] = ew_m;
    if (early) {
      std::swap(d_pi0, d_pi1);
      dyson.stage_next(d_pi0);
    }

    // 3) Ground-state response contractions using ONE O(N_aux^2 N_o N_v) GEMM: d_s1 = B0 @ Wc0
    //    Use magnetic precision only for response contractions, not the energy above.
    transport(d_b0, 'N', d_wc0, d_s1);
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      const i64 i = (idx / nv64) % noc64;
      const double d = d_ev[a] - d_eo[i];
      const double inv = 1.0 / (d * d + w2);
      const double gr = d * inv;
      const double gi = w * inv;
      const double wb = d_s1[idx];
      d_gam0[idx] += scale * (2.0 * kSpinFactor * gr) * wb;
      d_yr[idx] = gr * wb;
      d_yi[idx] = gi * wb;
    });
    // Exact zero-cost analytic frequency derivative de(w_m)/dw_m = Tr[Wc0 * dPi0/dw_m] = -4*s * <Xi, Yr>.
    if (out_de_dw) {
      const auto dot = reduce_sum<1>(dev, nbuf, [=] __device__(i64 idx, double* acc) {
        acc[0] += d_xi[idx] * d_yr[idx];
      });
      out_de_dw[m] = (-4.0 * kSpinFactor) * dot[0];
    }

    // Serial LAPACK still overlaps the pivot with queued P0 and Pi1 work.
    if ((stage && !early) || (dyson.scalar_logs && m + 1 < nomega)) prepare_next(d_pi0);

    // P0_vv += (-2s*scale) * (yr_pa^T xr_pa - yi_pa^T xi_pa)
    if (ward) {
      near_vv(d_yr, d_xr, d_yi, d_xi, d_s1, d_p0_vv, -2.0 * kSpinFactor * scale, false);
    } else {
      vv_product(d_yr, d_xr, +1.0, 0.0);
      vv_product(d_yi, d_xi, -1.0, 1.0);
      accum_sym_row(dev, nv, -2.0 * kSpinFactor * scale, d_tvv, d_p0_vv);
    }

    // P0_oo += (+2s*scale) * (xr_o yr_o^T - xi_o yi_o^T)
    occ_product(d_xr, d_yr, d_xi, d_yi, d_s1, d_s2, false);
    accum_sym_row(dev, noc, +2.0 * kSpinFactor * scale, d_too, d_p0_oo);

    // 4) Stream ONE magnetic Cartesian direction x in {0, 1, 2} at a time
    if (need_mag) {
      const int oz_mag = oz_resp;

      for (int x = 0; x < 3; ++x) {
        const double* b1x = d_b1 + x * nbuf;
        const double* foo = d_f1_oo_row + x * noo;
        const double* fvv = d_f1_vv_row + x * nvv;
        double* gam1x = d_gam1 + x * nbuf;

        // 4a) F is skew on transitions: Xr^T F(Xi) = -(Xi^T F(Xr))^T.
        // Pi1 = 2s (T - T^T), T = D1^T Xi. Retain D1 = B1 - F(Xr) in s1 through eval_mag.
        if (rotate) {
          near_action(d_xr, foo, fvv, b1x, d_s1);
        } else {
          apply_covariant_f1_single(dev, naux, noc, nv, d_xr, foo, fvv, d_s3, d_s4, d_s1, oz_mag);
          parallel_for(dev, nbuf, [=] __device__(i64 idx) { d_s1[idx] = b1x[idx] - d_s1[idx]; });
        }
        v7_gemm(dev, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_s1, static_cast<int>(nov), d_xi,
                static_cast<int>(nov), 0.0, d_tmpp, naux, oz_mag);
        parallel_for(dev, nn, [=] __device__(i64 idx) {
          const i64 tr = idx / naux64 + (idx % naux64) * naux64;
          d_pi1[idx] = (2.0 * kSpinFactor) * (d_tmpp[idx] - d_tmpp[tr]);
        });

        if (stage && !early && x == 0) dyson.stage_next(d_pi0);

        // 4b) Compute d_wc1 (1*nn) from d_pi1 using frequency-common Dyson + MR-Ring factors
        dyson.eval_mag(d_pi0, d_pi1, d_wc1, fstate);

        // 4c) F acts only on orbital indices, so B1 Wc0 - F(Yr) = D1 Wc0.
        if (rotate) near_action(d_yi, foo, fvv, nullptr, d_s2);
        else apply_covariant_f1_single(dev, naux, noc, nv, d_yi, foo, fvv, d_s3, d_s4, d_s2, oz_mag);
        transport(d_s1, 'N', d_wc0, d_s3);
        transport(d_b0, 'T', d_wc1, d_s4);

        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double d = d_ev[a] - d_eo[i];
          const double inv = 1.0 / (d * d + w2);
          const double gr = d * inv;
          const double gi = w * inv;
          const double t = d_s3[idx];  // D1 Wc0
          const double u = d_s2[idx];  // F(Yi)
          const double j = d_s4[idx];  // B0 Wc1^T: full in Gamma1, half in each density leg
          gam1x[idx] += scale * (2.0 * kSpinFactor) * (gr * t + gi * (u - j));
          const double half_leg = u - 0.5 * j;
          d_s1[idx] = gr * t + gi * half_leg;
          d_s2[idx] = gi * t - gr * half_leg;
        });

        if (ward) {
          near_vv(d_xr, d_s1, d_xi, d_s2, d_s3, d_p1_vv + x * nvv, -2.0 * kSpinFactor * scale, true);
        } else {
          vv_product(d_xr, d_s1, +1.0, 0.0);
          vv_product(d_xi, d_s2, -1.0, 1.0);
          accum_antisym_row(dev, nv, -2.0 * kSpinFactor * scale, d_tvv, d_p1_vv + x * nvv);
        }

        // A 1 x 1 skew block is identically zero; leave its zeroed accumulator untouched.
        if (noc > 1) {
          occ_product(d_s1, d_xr, d_s2, d_xi, d_s3, d_s4, true);
          accum_antisym_row(dev, noc, +2.0 * kSpinFactor * scale, d_too, d_p1_oo + x * noo);
        }
      }
    }
    if (stage) dyson.solve_next();
  }
  if (rotate) {
    if (ward) {
      // G_a G_b=(G_a-G_b)/(e_b-e_a). After quadrature the off-block
      // derivatives follow from the orbital commutator with Gamma and B.
      // T0=B Gamma0^T, T1=B Gamma1^T-B1 Gamma0^T+F_near P0.
      auto finish = [&](double* dst, bool skew) {
        parallel_for(dev, nvv, [=] __device__(i64 k) {
          const i64 a = k / nv64, b = k % nv64, t = a + nv64 * b;
          const double gap = d_ev[b] - d_ev[a];
          if (fabs(gap) > split) dst[k] = (d_tvv[t] + (skew ? d_tvv[k] : -d_tvv[k])) / gap;
        });
      };
      v7_gemm(dev, 'N', 'T', nv, nv, panels, 1., d_b0, nv, d_gam0, nv, 0., d_tvv, nv, oz);
      finish(d_p0_vv, false);
      for (int x = 0; x < 3; ++x) {
        const double* f = d_f1_vv_row + x * nvv;
        parallel_for(dev, nvv, [=] __device__(i64 k) {
          d_s1[k] = fabs(d_ev[k/nv64]-d_ev[k%nv64]) <= split ? f[k] : 0.;
        });
        v7_gemm(dev, 'N', 'T', nv, nv, panels, 1., d_b0, nv, d_gam1 + x * nbuf, nv, 0., d_tvv, nv, oz);
        v7_gemm(dev, 'N', 'T', nv, nv, panels, -1., d_b1 + x * nbuf, nv, d_gam0, nv, 1., d_tvv, nv, oz);
        v7_gemm(dev, 'T', 'T', nv, nv, nv, 1., d_s1, nv, d_p0_vv, nv, 1., d_tvv, nv, oz);
        finish(d_p1_vv + x * nvv, true);
      }
    }
    if (occ_pairs) {
      // B and Gamma here are still in the same (virtually rotated) basis.
      // T0=B Gamma0^T, T1=B Gamma1^T-B1 Gamma0^T-Foo P0. The ordered
      // magnetic product in oo is S X^T, not X S^T as in vv. Therefore
      // gap*P1=-(T1+T1^T); the virtual F contributions cancel by skewness.
      auto finish_occ = [&](const double* gam, const double* b1, const double* foo, double* dst) {
        reduce_rows_tiled_k<1>(dev, noo, occ_k, [=] __device__(i64 row, i64 k, double* acc) {
          const int i = int(row) / noc, j = int(row) % noc;
          if (fabs(d_eo[j] - d_eo[i]) <= occ_split) return;
          const int offset = int(k) + (int(k) / nv) * ((noc - 1) * nv);
          const int l = offset + i * nv, r = offset + j * nv;
          acc[0] += d_b0[l] * gam[r] - (b1 ? b1[l] * d_gam0[r] : 0.);
        }, d_too);
        parallel_for(dev, noo, [=] __device__(i64 k) {
          const int i = int(k) / noc, j = int(k) % noc;
          const double gap = d_eo[j] - d_eo[i];
          if (i >= j || fabs(gap) <= occ_split) return;
          const int t = j * noc + i;
          double v = d_too[k] - d_too[t];
          if (foo) {
            v = -d_too[k] - d_too[t];
            for (int l = 0; l < noc; ++l)
              v += foo[i * noc + l] * d_p0_oo[l * noc + j] + foo[j * noc + l] * d_p0_oo[l * noc + i];
          }
          dst[k] = v / gap;
          dst[t] = foo ? -dst[k] : dst[k];
        });
      };
      finish_occ(d_gam0, nullptr, nullptr, d_p0_oo);
      for (int x = 0; x < 3; ++x)
        finish_occ(d_gam1 + x * nbuf, d_b1 + x * nbuf, d_f1_oo_row + x * noo, d_p1_oo + x * noo);
    }
    // Undo the basis rotation exactly once: Gamma1 = Gamma1' - R Gamma0,
    // P1_vv = P1'_vv + [R,P0_vv]. P1_oo is invariant (R symmetric).
    for (int x = 0; x < 3; ++x) {
      const auto* r = rotation + x * nvv;
      v7_gemm(dev, 'T', 'N', nv, panels, nv, -1.0, r, nv, d_gam0, nv, 1.0, d_gam1 + x * nbuf, nv, oz);
      v7_gemm(dev, 'T', 'T', nv, nv, nv, 1.0, r, nv, d_p0_vv, nv, 0.0, d_tvv, nv, oz);
      accum_antisym_row(dev, nv, 1.0, d_tvv, d_p1_vv + x * nvv);
    }
  }
}

// ---------------------------------------------------------------------------
// Part B: Exact 2-index GPU 28-node contour-shifted sigma^2-Laplace-Casida
//         OS-MP2(v_hi) - OS-MP2(v_lo) weighted by c_mr_os
//         Factored U0 = W0 B0 & U1 = W0 B1 - W1 B0 cuts O(N_aux^2 N_o N_v) GEMMs
//         from 952 -> 392 (2.43x fewer!) and workspace from 24 -> 11 nbuf!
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

  // Pre-transpose B0 into IPA layout once (1*nbuf); B1_ipa is streamed per-direction (saves 3*nbuf!)
  double* d_b0_ipa = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  if (d_b0_ipa) transpose_pia_to_ipa(dev, naux, noc, nv, d_b0, d_b0_ipa);

  double* d_eo0_r = ar.alloc<double>(noc);
  double* d_eo0_i = ar.alloc<double>(noc);
  double* d_ev0_r = ar.alloc<double>(nv);
  double* d_ev0_i = ar.alloc<double>(nv);

  // Ultra-lean 3-index workspace: 7 * nbuf max (d_b0_ipa + d_u0[2] + d_s1[2] + d_s2[2]), saving 4*nbuf (~630 MiB on
  // Caffeine) so Ozaki-I always keeps >= 500 MiB arena headroom and never falls back to 1:64 FP64 SIMT.
  double* d_s1_r = ar.alloc<double>(nbuf);
  double* d_s1_i = ar.alloc<double>(nbuf);
  double* d_u0_r = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_u0_i = do_resp ? ar.alloc<double>(nbuf) : nullptr;
  double* d_s2_r = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;
  double* d_s2_i = (need_mag && do_resp) ? ar.alloc<double>(nbuf) : nullptr;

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

  double* d_eo1_r = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_eo1_i = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_ev1_r = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_ev1_i = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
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

  auto fill_a0 = [&](bool is_cplx, double* dst_r, double* dst_i) {
    if (!is_cplx) {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        dst_r[idx] = d_eo0_r[i] * d_b0[idx] * d_ev0_r[a];
      });
    } else {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double b = d_b0[idx];
        const Cplx eov = cmul({d_eo0_r[i], d_eo0_i[i]}, {d_ev0_r[a], d_ev0_i[a]});
        dst_r[idx] = b * eov.r;
        dst_i[idx] = b * eov.i;
      });
    }
  };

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

    // 2-3) A0 = eo0 * B0 * ev0 (in d_s1) -> X0 = A0 @ B0^T
    fill_a0(is_cplx, d_s1_r, d_s1_i);
    v7_cgemm_split(dev, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_s1_r, is_cplx ? d_s1_i : nullptr,
                   static_cast<int>(nov), d_b0, nullptr, static_cast<int>(nov), 0.0, d_x0_r,
                   is_cplx ? d_x0_i : nullptr, naux, oz);
    symmetrize_cm(dev, naux, d_x0_r);
    if (is_cplx) symmetrize_cm(dev, naux, d_x0_i);

    // 4) Unweighted energies, W0 = -2 * cw * (V_hi X0 V_hi - V_lo X0 V_lo), and optional m_v_hi / m_v_lo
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
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_hi, nullptr,
                     naux, 0.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz);
      if (d_m_v_hi) {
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

    // 5) Factored U0 = W0 @ B0 (ONLY 1 real GEMM / 2 complex GEMMs instead of 3 / 10!)
    //    Reused for gam0, Q0_vv, Q0_oo, AND all 3 magnetic directions!
    //    Ground-state energies ec_os_hi / ec_os_lo above stayed at exact 8-slice oz; response steps use oz_mag.
    const int oz_mag = nmr_mag_oz(dev, oz);
    v7_cgemm_split(dev, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_b0, nullptr, static_cast<int>(nov), d_w0_r,
                   is_cplx ? d_w0_i : nullptr, naux, 0.0, d_u0_r, is_cplx ? d_u0_i : nullptr, static_cast<int>(nov),
                   oz_mag);
    if (!is_cplx) {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const double eo = d_eo0_r[i];
        const double u0 = d_u0_r[idx];
        d_gam0[idx] += (eo * d_ev0_r[a]) * u0;
        d_s1_r[idx] = eo * u0;  // W0 @ Bo0 for Q0_vv!
      });
    } else {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 i = (idx / nv64) % noc64;
        const Cplx eo = {d_eo0_r[i], d_eo0_i[i]};
        const Cplx evv = {d_ev0_r[a], d_ev0_i[a]};
        const Cplx u0 = {d_u0_r[idx], d_u0_i[idx]};
        const Cplx eo_u0 = cmul(eo, u0);
        d_gam0[idx] += eo_u0.r * evv.r - eo_u0.i * evv.i;
        d_s1_r[idx] = eo_u0.r;
        d_s1_i[idx] = eo_u0.i;
      });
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

    // 7) Ground-state Q0_vv = B0^T @ (eo0 * U0) and P0_vv += Re[d1_v * Q0_vv] (d_s1 already holds eo0 * U0!)
    v7_cgemm_split(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), 1.0, d_b0, nullptr, nv, d_s1_r,
                   is_cplx ? d_s1_i : nullptr, nv, 0.0, d_q0v_r, is_cplx ? d_q0v_i : nullptr, nv, oz_mag);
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

    // 8) Ground-state Q0_oo = (ev0 * U0_ipa)^T @ B0_ipa and P0_oo += Re[d1_o * Q0_oo] (transposed into d_s1, 0 u0_ipa)
    transpose_pia_to_ipa(dev, naux, noc, nv, d_u0_r, d_s1_r);
    if (is_cplx) transpose_pia_to_ipa(dev, naux, noc, nv, d_u0_i, d_s1_i);
    if (!is_cplx) {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) { d_s1_r[idx] *= d_ev0_r[idx % nv64]; });
    } else {
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const Cplx v = cmul({d_ev0_r[a], d_ev0_i[a]}, {d_s1_r[idx], d_s1_i[idx]});
        d_s1_r[idx] = v.r;
        d_s1_i[idx] = v.i;
      });
    }
    v7_cgemm_split(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), 1.0, d_s1_r, is_cplx ? d_s1_i : nullptr,
                   static_cast<int>(naux64 * nv64), d_b0_ipa, nullptr, static_cast<int>(naux64 * nv64), 0.0, d_q0o_r,
                   is_cplx ? d_q0o_i : nullptr, noc, oz_mag);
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

    // 9) First-order magnetic response (streamed x = 0, 1, 2 with factored U1 = W0 B1 - W1 B0 in 7*nbuf)
    if (!need_mag) continue;
    for (int x = 0; x < 3; ++x) {
      const double* b1x = d_b1 + x * nbuf;
      const double* f1o = d_f1_oo_cm + x * noo;
      const double* f1v = d_f1_vv_cm + x * nvv;
      double* gam1x = d_gam1 + x * nbuf;

      // eo1 = d1_o * f1_oo, ev1 = d1_v * f1_vv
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

      // Build A1 = (eo0 * B1 + eo1 @ B0) * ev0 + eo0 * (B0 @ ev1) in d_s1
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(naux64 * nv64), noc, noc, 1.0, d_b0_ipa, nullptr,
                     static_cast<int>(naux64 * nv64), d_eo1_r, is_cplx ? d_eo1_i : nullptr, noc, 0.0, d_s2_r,
                     is_cplx ? d_s2_i : nullptr, static_cast<int>(naux64 * nv64), oz_mag);
      transpose_ipa_to_pia(dev, naux, noc, nv, d_s2_r, d_s1_r);
      if (is_cplx) transpose_ipa_to_pia(dev, naux, noc, nv, d_s2_i, d_s1_i);
      v7_cgemm_split(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, 1.0, d_ev1_r, is_cplx ? d_ev1_i : nullptr,
                     nv, d_b0, nullptr, nv, 0.0, d_s2_r, is_cplx ? d_s2_i : nullptr, nv, oz_mag);
      if (!is_cplx) {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double eo = d_eo0_r[i];
          const double evv = d_ev0_r[a];
          d_s1_r[idx] = (eo * b1x[idx] + d_s1_r[idx]) * evv + eo * d_s2_r[idx];
        });
      } else {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double b1 = b1x[idx];
          const Cplx eo = {d_eo0_r[i], d_eo0_i[i]};
          const Cplx evv = {d_ev0_r[a], d_ev0_i[a]};
          const Cplx bo1 = {eo.r * b1 + d_s1_r[idx], eo.i * b1 + d_s1_i[idx]};
          const Cplx a1 = cadd(cmul(bo1, evv), cmul(eo, {d_s2_r[idx], d_s2_i[idx]}));
          d_s1_r[idx] = a1.r;
          d_s1_i[idx] = a1.i;
        });
      }

      // X1 = antisym(A1 @ B0^T - A0 @ B1^T)
      v7_cgemm_split(dev, 'T', 'N', naux, naux, static_cast<int>(nov), +1.0, d_s1_r, is_cplx ? d_s1_i : nullptr,
                     static_cast<int>(nov), d_b0, nullptr, static_cast<int>(nov), 0.0, d_x1_r,
                     is_cplx ? d_x1_i : nullptr, naux, oz_mag);
      fill_a0(is_cplx, d_s2_r, d_s2_i);
      v7_cgemm_split(dev, 'T', 'N', naux, naux, static_cast<int>(nov), -1.0, d_s2_r, is_cplx ? d_s2_i : nullptr,
                     static_cast<int>(nov), b1x, nullptr, static_cast<int>(nov), 1.0, d_x1_r,
                     is_cplx ? d_x1_i : nullptr, naux, oz_mag);
      antisymmetrize_cm(dev, naux, d_x1_r);
      if (is_cplx) antisymmetrize_cm(dev, naux, d_x1_i);

      // W1 = -2 * cw * (V_hi X1 V_hi - V_lo X1 V_lo) (complex skew-sym)
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_hi, nullptr, naux, d_x1_r, is_cplx ? d_x1_i : nullptr,
                     naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_hi, nullptr,
                     naux, 0.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, nullptr, naux, d_x1_r, is_cplx ? d_x1_i : nullptr,
                     naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, -1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_lo, nullptr,
                     naux, 1.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz_mag);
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

      // Factored U1 = W0 @ B1 - W1 @ B0 -> in col-major: B1 @ W0^T - B0 @ W1^T (in d_s1)
      // ONLY 2 real GEMMs (real nodes) / 4 real GEMMs (complex nodes) instead of 6 / 20!
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(nov), naux, naux, +1.0, b1x, nullptr, static_cast<int>(nov),
                     d_w0_r, is_cplx ? d_w0_i : nullptr, naux, 0.0, d_s1_r, is_cplx ? d_s1_i : nullptr,
                     static_cast<int>(nov), oz_mag);
      v7_cgemm_split(dev, 'N', 'T', static_cast<int>(nov), naux, naux, -1.0, d_b0, nullptr, static_cast<int>(nov),
                     d_w1_r, is_cplx ? d_w1_i : nullptr, naux, 1.0, d_s1_r, is_cplx ? d_s1_i : nullptr,
                     static_cast<int>(nov), oz_mag);

      // Q1_vv term 2 FIRST: -B1^T @ (eo0 * U0) (uses d_s2, freeing d_s3 completely!)
      if (!is_cplx) {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 i = (idx / nv64) % noc64;
          d_s2_r[idx] = d_eo0_r[i] * d_u0_r[idx];
        });
      } else {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 i = (idx / nv64) % noc64;
          const Cplx eo_u0 = cmul({d_eo0_r[i], d_eo0_i[i]}, {d_u0_r[idx], d_u0_i[idx]});
          d_s2_r[idx] = eo_u0.r;
          d_s2_i[idx] = eo_u0.i;
        });
      }
      v7_cgemm_split(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), -1.0, b1x, nullptr, nv, d_s2_r,
                     is_cplx ? d_s2_i : nullptr, nv, 0.0, d_q1v_r, is_cplx ? d_q1v_i : nullptr, nv, oz_mag);

      // d_s2 = eo1 @ U0 directly in PIA layout via strided-batched GEMM (zero IPA transpose, zero u0_ipa/s3!)
      v7_cgemm_batched_split(dev, 'N', 'T', nv, noc, noc, 1.0, d_u0_r, is_cplx ? d_u0_i : nullptr, nv, nov, d_eo1_r,
                             is_cplx ? d_eo1_i : nullptr, noc, 0, 0.0, d_s2_r, is_cplx ? d_s2_i : nullptr, nv, nov,
                             naux);

      // In-place d_s2 = W_Bo1 = eo0 * U1 + (eo1 @ U0); accumulate Re[W_Bo1 * ev0] into gam1x
      if (!is_cplx) {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double wbo1 = d_eo0_r[i] * d_s1_r[idx] + d_s2_r[idx];
          d_s2_r[idx] = wbo1;
          gam1x[idx] += wbo1 * d_ev0_r[a];
        });
      } else {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const Cplx eo = {d_eo0_r[i], d_eo0_i[i]};
          const Cplx evv = {d_ev0_r[a], d_ev0_i[a]};
          const Cplx wbo1 = cadd(cmul(eo, {d_s1_r[idx], d_s1_i[idx]}), {d_s2_r[idx], d_s2_i[idx]});
          d_s2_r[idx] = wbo1.r;
          d_s2_i[idx] = wbo1.i;
          gam1x[idx] += wbo1.r * evv.r - wbo1.i * evv.i;
        });
      }

      // Q1_vv term 1: +B0^T @ W_Bo1
      v7_cgemm_split(dev, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), +1.0, d_b0, nullptr, nv, d_s2_r,
                     is_cplx ? d_s2_i : nullptr, nv, 1.0, d_q1v_r, is_cplx ? d_q1v_i : nullptr, nv, oz_mag);
      antisymmetrize_cm(dev, nv, d_q1v_r);
      if (is_cplx) antisymmetrize_cm(dev, nv, d_q1v_i);
      exp_frechet_deriv1_accum_row(dev, nv, beta_v, is_cplx, h_av.data(), d_av, f1v, d_q0v_r, d_q0v_i, d_q1v_r,
                                   d_q1v_i, d_d1v_r, d_d1v_i, d_ev1_r, d_ev1_i, d_dp0v_r, d_dp0v_i, d_dp1v_r, d_dp1v_i,
                                   d_numv_r, d_numv_i, d_p1_vv + x * nvv, oz_mag);

      // d_s2 = U0 @ ev1 -> accumulate remaining Re[eo0 * (U0 @ ev1)] into gam1x and form W_Bv1 = U1 * ev0 + (U0 @ ev1)
      v7_cgemm_split(dev, 'T', 'N', nv, static_cast<int>(naux64 * noc64), nv, 1.0, d_ev1_r, is_cplx ? d_ev1_i : nullptr,
                     nv, d_u0_r, is_cplx ? d_u0_i : nullptr, nv, 0.0, d_s2_r, is_cplx ? d_s2_i : nullptr, nv, oz_mag);
      if (!is_cplx) {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const double u0_ev1 = d_s2_r[idx];
          gam1x[idx] += d_eo0_r[i] * u0_ev1;
          d_s2_r[idx] = d_s1_r[idx] * d_ev0_r[a] + u0_ev1;
        });
      } else {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 i = (idx / nv64) % noc64;
          const Cplx eo = {d_eo0_r[i], d_eo0_i[i]};
          const Cplx evv = {d_ev0_r[a], d_ev0_i[a]};
          const Cplx u0_ev1 = {d_s2_r[idx], d_s2_i[idx]};
          gam1x[idx] += eo.r * u0_ev1.r - eo.i * u0_ev1.i;
          const Cplx wbv1 = cadd(cmul({d_s1_r[idx], d_s1_i[idx]}, evv), u0_ev1);
          d_s2_r[idx] = wbv1.r;
          d_s2_i[idx] = wbv1.i;
        });
      }

      // Q1_oo = antisym(W_Bv1_ipa^T @ B0_ipa - (ev0 * U0_ipa)^T @ B1_ipa)
      transpose_pia_to_ipa(dev, naux, noc, nv, d_s2_r, d_s1_r);
      if (is_cplx) transpose_pia_to_ipa(dev, naux, noc, nv, d_s2_i, d_s1_i);
      v7_cgemm_split(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), +1.0, d_s1_r, is_cplx ? d_s1_i : nullptr,
                     static_cast<int>(naux64 * nv64), d_b0_ipa, nullptr, static_cast<int>(naux64 * nv64), 0.0, d_q1o_r,
                     is_cplx ? d_q1o_i : nullptr, noc, oz_mag);
      transpose_pia_to_ipa(dev, naux, noc, nv, d_u0_r, d_s1_r);
      if (is_cplx) transpose_pia_to_ipa(dev, naux, noc, nv, d_u0_i, d_s1_i);
      if (!is_cplx) {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) { d_s1_r[idx] *= d_ev0_r[idx % nv64]; });
      } else {
        parallel_for(dev, nbuf, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const Cplx v = cmul({d_ev0_r[a], d_ev0_i[a]}, {d_s1_r[idx], d_s1_i[idx]});
          d_s1_r[idx] = v.r;
          d_s1_i[idx] = v.i;
        });
      }
      transpose_pia_to_ipa(dev, naux, noc, nv, b1x, d_s2_r);
      v7_cgemm_split(dev, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), -1.0, d_s1_r, is_cplx ? d_s1_i : nullptr,
                     static_cast<int>(naux64 * nv64), d_s2_r, nullptr, static_cast<int>(naux64 * nv64), 1.0, d_q1o_r,
                     is_cplx ? d_q1o_i : nullptr, noc, oz_mag);
      antisymmetrize_cm(dev, noc, d_q1o_r);
      if (is_cplx) antisymmetrize_cm(dev, noc, d_q1o_i);
      exp_frechet_deriv1_accum_row(dev, noc, beta_o, is_cplx, h_ao.data(), d_ao, f1o, d_q0o_r, d_q0o_i, d_q1o_r,
                                   d_q1o_i, d_d1o_r, d_d1o_i, d_eo1_r, d_eo1_i, d_dp0o_r, d_dp0o_i, d_dp1o_r, d_dp1o_i,
                                   d_numo_r, d_numo_i, d_p1_oo + x * noo, oz_mag);
    }
  }
}

}  // namespace v7_nmr_detail

void v7_nmr_response_rks(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eo_act, const double* ev, const double* b0_ia,
                         const double* b1_ia, const double* f1_oo_act, const double* f1_vv, const double* points,
                         int npoints, const double* omegas, const double* weights, int nomega,
                         const V7NmrOpts& opts, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo,
                         double* p1_vv, double* gam1, double* m_v_lo, double* m_v_hi, double* out_e,
                         double* m_k_aux, double* out_e_omega, double* out_de_dw) {
  LDFT_REQUIRE(ncore >= 0 && ncore <= nocc_full, "gto_v7_nmr: invalid ncore " << ncore);
  LDFT_REQUIRE(opts.fxc_mode >= kDysonDrpa && opts.fxc_mode <= kDysonIsoPggUegCs1,
               "gto_v7_nmr: invalid fxc_mode " << opts.fxc_mode);
  LDFT_REQUIRE(opts.ralda_mode >= 0 && opts.ralda_mode <= 2,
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
  if (m_k_aux && nn > 0) std::memset(m_k_aux, 0, static_cast<std::size_t>(nn) * sizeof(double));
  if (out_e) {
    out_e[0] = 0.0;
    out_e[1] = 0.0;
    out_e[2] = 0.0;
    out_e[3] = 0.0;
  }
  if (out_e_omega && nomega > 0) std::memset(out_e_omega, 0, static_cast<std::size_t>(nomega) * sizeof(double));
  if (out_de_dw && nomega > 0) std::memset(out_de_dw, 0, static_cast<std::size_t>(nomega) * sizeof(double));

  if (noc <= 0 || nv <= 0 || naux <= 0) return;

  const bool do_dyson = opts.include_dyson && (nomega > 0) && (opts.omega_lo > 0.0);
  const bool do_mros_ring_diff =
      opts.include_mros && (nomega > 0) && (opts.mr_mode == kMrRingDiff) && (opts.omega_hi > opts.omega_lo);
  const bool do_mros_log_rpa =
      opts.include_mros && (nomega > 0) && (opts.mr_mode == kMrLogRpa) && (opts.omega_hi > opts.omega_lo);
  LDFT_REQUIRE(opts.mr_eta == 0.0 || (std::abs(opts.mr_eta) < 9.0 / 32.0 && do_mros_log_rpa &&
                                      std::isfinite(opts.sigma2) && opts.c_mr_os != 0.0),
               "mr_eta requires |eta| < 9/32 and active Log-RPA with finite positive beta");
  if (do_mros_log_rpa) {
    LDFT_REQUIRE(opts.sigma2 > 0.0, "gto_v7_nmr: kMrLogRpa requires mr_beta (opts.sigma2) > 0, got " << opts.sigma2);
  }
  const bool do_mros_laplace = !do_mros_ring_diff && !do_mros_log_rpa && opts.include_mros &&
                               (opts.omega_hi > opts.omega_lo) && (opts.sigma2 > 0.0);
  const bool do_mros_ring = !do_mros_ring_diff && !do_mros_log_rpa && opts.include_mros && (nomega > 0) &&
                            (opts.omega_hi > opts.omega_lo) && (opts.sigma2 < 0.0);
  if (!do_dyson && !do_mros_laplace && !do_mros_ring && !do_mros_ring_diff && !do_mros_log_rpa) return;

  if (opts.need_mag) {
    LDFT_REQUIRE((opts.projection || b1_ia != nullptr) && f1_oo_act != nullptr && f1_vv != nullptr,
                 "gto_v7_nmr: b1_ia, f1_oo_act, and f1_vv are required when need_mag is true");
  }
  if (do_dyson && opts.fxc_mode != kDysonDrpa) {
    LDFT_REQUIRE(co_full != nullptr && points != nullptr && npoints > 0,
                 "gto_v7_nmr: co_full and Becke grid points are required for Dyson F_xc");
  }

  Device& dev = const_cast<GtoDf&>(df_j).device();
  // fit_j's arena is sized for the SCF. Part A keeps 16 nbuf + 22 naux^2, plus margin for the Ozaki products.
  const PostScfArenaGuard guard(df_j, static_cast<std::size_t>(22 * (nbuf + nn)) * sizeof(double) + (1ULL << 30));
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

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

  // The projection and its adjoint share only the MO coefficients and
  // Gamma. Use Gamma1 (dead until Part A) for the raw London projection;
  // release all Part A work before evaluating the adjoint.
  const auto* projection = opts.projection;
  const i64 nmo = static_cast<i64>(nao) * nao;
  double* d_cv_full = projection ? ar.alloc<double>(static_cast<i64>(nao) * nv) : nullptr;
  double* d_c1_full = projection ? ar.alloc<double>(3 * nmo) : nullptr;
  double* d_gam0 = projection ? ar.alloc<double>(nbuf) : nullptr;
  double* d_gam1 = projection ? ar.alloc<double>(3 * nbuf) : nullptr;
  v7_nmr_detail::DysonAuxSolver dyson;
  if (projection && opts.common_window && do_dyson && opts.fxc_mode == kDysonDrpa && do_mros_log_rpa &&
      opts.mr_eta == 0. && naux >= 128 && (6 * nn + 2 * naux64) * sizeof(double) <= (64ULL << 20) &&
      nbuf >= 2 * nn && host_lapack::can_overlap()) {
    // Gamma0 is dead through the transitions; Gamma1 is not needed
    // until the London projection. Preserve the same arena high water.
    build_v7_v_aux(dev, df_j, opts.omega_lo, d_gam0);
    build_v7_v_aux(dev, df_j, opts.omega_hi, d_gam0 + nn);
    dyson.stage_roots(dev, naux, d_gam0, d_gam0 + nn, d_gam1);
  }
  const auto part_a = ar.mark();
  double* d_b0 = ar.alloc<double>(nbuf);
  double* d_b1 = projection ? ar.alloc<double>(3 * nbuf) : nullptr;
  Arena::Tail saved, moments;
  std::vector<double> centres;
  if (projection) {
    auto& fit = const_cast<GtoDf&>(df_j);
    dev.upload(d_cv_full, cv, static_cast<std::size_t>(nao) * nv * sizeof(double));
    dev.upload(d_c1_full, projection->c1, 3 * nmo * sizeof(double));
    const auto* co = d_co_full + static_cast<i64>(ncore) * nao;
    centres.assign(projection->centres, projection->centres + 3LL * nao);
    const i64 np = static_cast<i64>(nao) * (nao + 1) / 2;
    const auto bytes = 3 * np * fit.naux_raw() * sizeof(double);
    if (!fit.projected_fields(centres)) saved = ar.borrow_tail(bytes, Arena::Priority::Secondary);
    // If the AO London loan cannot survive even the eight transition
    // buffers and six auxiliary matrices of Part A, replace it with four
    // occupied moments. A replacement invalidates the first loan; keep
    // its original availability for the adjoint's panel-size decision.
    const auto floor = ar.used() + (8 * nbuf + 6 * nn) * sizeof(double);
    if ((!saved.data || bytes + floor > ar.capacity()) && fit.naux_raw() == naux && nv >= 3 * nocc_full &&
        !fit.combined_exchange() && (dev.compute_capability() == 86 || dev.compute_capability() == 89) &&
        dev.gemm_emulation_mode() == 0 &&
        !std::getenv("LOUPDFT_NMR_EMU") && !std::getenv("LOUPDFT_GTO_GEMM_EMU") &&
        !std::getenv("LOUPDFT_OZAKI") && !std::getenv("LOUPDFT_OZAKI_SLICES"))
      moments = ar.borrow_tail(4 * naux64 * noc * nocc_full * sizeof(double), Arena::Priority::Secondary, floor);
    // B0 is dead until the ordinary transitions, so its prefix can stage
    // three raw London oo blocks without changing the forward panel sizes.
    const GtoDf::OccupiedLondon oo{d_co_full, nocc_full, d_b0};
    fit.giao_mo_tensor(co, noc, d_cv_full, nv, centres, d_gam1, saved, moments.data ? &oo : nullptr,
                       co_full + static_cast<i64>(ncore) * nao);
    fit.nmr_transitions(d_co_full, nocc_full, ncore, d_cv_full, nv, d_c1_full, d_gam1, d_b0, d_b1, moments);
  } else if (b0_ia != nullptr) {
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

  if (opts.need_mag && !projection) d_b1 = ar.alloc<double>(3 * nbuf);
  double* d_f1_oo_row = opts.need_mag ? ar.alloc<double>(3 * noo) : nullptr;
  double* d_f1_vv_row = opts.need_mag ? ar.alloc<double>(3 * nvv) : nullptr;
  double* d_f1_oo_cm = (opts.need_mag && do_mros_laplace) ? ar.alloc<double>(3 * noo) : nullptr;
  double* d_f1_vv_cm = (opts.need_mag && do_mros_laplace) ? ar.alloc<double>(3 * nvv) : nullptr;
  if (opts.need_mag) {
    if (!projection) dev.upload(d_b1, b1_ia, static_cast<std::size_t>(3 * nbuf) * sizeof(double));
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

  double* d_v_lo = ar.alloc<double>(nn);
  if (dyson.window_roots) dev.copy(d_v_lo, d_gam0, nn * sizeof(double));
  else build_v7_v_aux(dev, df_j, opts.omega_lo, d_v_lo);
  double* d_v_hi = nullptr;
  if (do_mros_laplace || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
    d_v_hi = ar.alloc<double>(nn);
    if (dyson.window_roots) dev.copy(d_v_hi, d_gam0 + nn, nn * sizeof(double));
    else build_v7_v_aux(dev, df_j, opts.omega_hi, d_v_hi);
  }
  if (projection) dev.zero(d_gam0, nbuf * sizeof(double));

  double* d_p0_oo = ar.alloc_zero<double>(noo);
  double* d_p0_vv = ar.alloc_zero<double>(nvv);
  if (!projection) d_gam0 = ar.alloc_zero<double>(nbuf);
  double* d_p1_oo = opts.need_mag ? ar.alloc_zero<double>(3 * noo) : nullptr;
  double* d_p1_vv = opts.need_mag ? ar.alloc_zero<double>(3 * nvv) : nullptr;
  if (projection) dev.zero(d_gam1, 3 * nbuf * sizeof(double));
  else if (opts.need_mag) d_gam1 = ar.alloc_zero<double>(3 * nbuf);
  double* d_m_v_lo = m_v_lo ? ar.alloc_zero<double>(nn) : nullptr;
  double* d_m_v_hi = m_v_hi ? ar.alloc_zero<double>(nn) : nullptr;
  double* d_m_k_aux = m_k_aux ? ar.alloc_zero<double>(nn) : nullptr;

  double ec_dyson = 0.0, ec_os_hi = 0.0, ec_os_lo = 0.0, ec_mr_ring_tot = 0.0, ec_mr_ring_ss = 0.0;

  if (do_dyson || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
    // Pi0 = B^T diag(4*gap/(gap^2+w^2)) B. This certificate applies only to dense RI.
    const auto finite = [](double e) { return std::isfinite(e); };
    const bool dense_psd = do_mros_log_rpa && opts.mr_eta == 0.0 &&
                           std::all_of(eo_act, eo_act + noc, finite) && std::all_of(ev, ev + nv, finite) &&
                           *std::min_element(ev, ev + nv) >= *std::max_element(eo_act, eo_act + noc);
    v7_nmr_detail::run_part_a_dyson(dyson, dev, df_j, d_co_full, nocc_full, points, npoints, naux, noc, nv, d_eo, d_ev,
                                    eo_act, ev, d_b0, d_b1, d_f1_oo_row, d_f1_vv_row, omegas, weights, nomega, opts,
                                    do_dyson, do_mros_ring, do_mros_ring_diff, do_mros_log_rpa, dense_psd, d_v_lo, d_v_hi,
                                    d_p0_oo, d_p0_vv, d_gam0, d_p1_oo, d_p1_vv, d_gam1, d_m_v_lo, d_m_v_hi,
                                    d_m_k_aux, ec_dyson, ec_mr_ring_tot, ec_mr_ring_ss, out_e_omega, out_de_dw);
  }

  if (do_mros_laplace) {
    v7_nmr_detail::run_part_b_mros(dev, naux, noc, nv, eo_act, ev, d_b0, d_b1, d_f1_oo_cm, d_f1_vv_cm, d_v_lo, d_v_hi,
                                   opts, d_p0_oo, d_p0_vv, d_gam0, d_p1_oo, d_p1_vv, d_gam1, d_m_v_lo, d_m_v_hi,
                                   ec_os_hi, ec_os_lo);
  }

  if (d_m_v_lo) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_v_lo);
  if (d_m_v_hi) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_v_hi);
  if (d_m_k_aux) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_k_aux);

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
  if (m_k_aux) dev.download(m_k_aux, d_m_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
  if (projection) {
    ar.release(part_a);
    const i64 ai = nv64 * nocc_full, ic = noc64 * ncore;
    auto* l_ai = ar.alloc<double>(4 * ai);
    auto* l_ic = ar.alloc<double>(4 * ic);
    const_cast<GtoDf&>(df_j).gamma_lagrangian_nmr(
        d_co_full, nocc_full, d_co_full + static_cast<i64>(ncore) * nao, noc, d_co_full, ncore,
        d_cv_full, nv, d_c1_full, d_gam0, d_gam1, centres, l_ai, l_ai + ai, l_ic, l_ic + ic, true, saved, moments);
    dev.download(projection->l0_ai, l_ai, ai * sizeof(double));
    dev.download(projection->l1_ai, l_ai + ai, 3 * ai * sizeof(double));
    if (ic > 0) {
      dev.download(projection->l0_ic, l_ic, ic * sizeof(double));
      dev.download(projection->l1_ic, l_ic + ic, 3 * ic * sizeof(double));
    }
  }
  if (out_e) {
    out_e[0] = ec_dyson;
    if (do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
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

// ===========================================================================
// Strict O(N^3)-time, O(N^2)-VRAM AO-LS-THC TenXC v7 Response (Grad & NMR)
// References:
//   - R. M. Parrish et al., J. Chem. Phys. 137, 224106 (2012) (LS-THC).
//   - C. Song & T. J. Martinez, J. Chem. Phys. 147, 161723 (2017) (smooth THC gradients).
// ===========================================================================

namespace v7_nmr_detail {

struct ThcHostQr {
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

struct ThcSpaceTimeGrid {
  int ntau = 0;
  std::vector<double> tau;            // [ntau]
  std::vector<double> gamma_cos;      // [nomega * ntau]: sum_k gamma[m, k] exp(-tau[k] D) ~ 2D/(D^2 + w_m^2)
  std::vector<double> dgamma_cos_dw;  // [nomega * ntau]: exact d(gamma_cos[m, k])/d(w_m)
  std::vector<double> sigma_sin;      // [nomega * ntau]: sum_k sigma[m, k] exp(-tau[k] D) ~ w_m/(D^2 + w_m^2)
};

// High-precision 56-node log-uniform imaginary-time grid matching thc_v7_corr (gto_dyson_rpa.cu)
// and thc_nmr_response (gto_rpa_thc.cu) identically (< 1e-11 cos/sin fit error).
inline ThcSpaceTimeGrid build_thc_spacetime_grid(double dmin, double dmax, const double* omegas, int nomega,
                                                 bool need_sine, bool need_dw = false) {
  constexpr int kN = 56;
  constexpr int kM = 256;
  const double d0 = std::max(dmin, 1.0e-5);
  const double d1 = std::max(dmax, d0 * 1.0001);
  const double r_span = std::max(d1 / d0, 1.0001);
  const double x_lo = 0.95;
  const double x_hi = r_span * 1.05;
  const double tmin = 0.005 / x_hi;
  const double tmax = 25.0 / x_lo;
  const double ratio = tmax / tmin;
  const double inv_d0 = 1.0 / d0;

  ThcSpaceTimeGrid st;
  st.ntau = kN;
  st.tau.resize(kN);
  std::vector<double> tau_u(kN);
  for (int k = 0; k < kN; ++k) {
    tau_u[k] = tmin * std::pow(ratio, static_cast<double>(k) / (kN - 1));
    st.tau[k] = tau_u[k] * inv_d0;
  }
  st.gamma_cos.assign(static_cast<std::size_t>(nomega) * kN, 0.0);
  if (need_dw) st.dgamma_cos_dw.assign(static_cast<std::size_t>(nomega) * kN, 0.0);
  if (need_sine) st.sigma_sin.assign(static_cast<std::size_t>(nomega) * kN, 0.0);

  const double a_log = std::log(x_lo), b_log = std::log(x_hi);
  std::vector<double> xgrid(kM), E(static_cast<std::size_t>(kM) * kN);
  for (int p = 0; p < kM; ++p) {
    const double s = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(p) / (kM - 1)));
    xgrid[p] = std::exp(a_log + (b_log - a_log) * s);
    double* ep = E.data() + static_cast<std::size_t>(p) * kN;
    for (int k = 0; k < kN; ++k) ep[k] = std::exp(-tau_u[k] * xgrid[p]);
  }
  ThcHostQr qr;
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
    if (need_dw) {
      for (int p = 0; p < kM; ++p) {
        const double den = xgrid[p] * xgrid[p] + wu2;
        target[p] = (-4.0 * wu * xgrid[p] * inv_d0) / (den * den);
      }
      if (qr.solve(target, sol)) {
        double* dst = st.dgamma_cos_dw.data() + static_cast<std::size_t>(m) * kN;
        for (int k = 0; k < kN; ++k) dst[k] = sol[k] * inv_d0;
      }
    }
    if (need_sine) {
      for (int p = 0; p < kM; ++p) target[p] = wu / (xgrid[p] * xgrid[p] + wu2);
      if (qr.solve(target, sol)) {
        double* dst = st.sigma_sin.data() + static_cast<std::size_t>(m) * kN;
        for (int k = 0; k < kN; ++k) dst[k] = sol[k] * inv_d0;
      }
    }
  }
  return st;
}

inline void build_thc_green_real_cm(Device& dev, const double* d_x_mo, const double* d_a_shift, int ncol, int nmu,
                                    double beta, double* d_tmp, double* d_g, int oz) {
  const i64 nmu2 = static_cast<i64>(nmu) * nmu;
  if (ncol <= 0) {
    dev.zero(d_g, static_cast<std::size_t>(nmu2) * sizeof(double));
    return;
  }
  const i64 tot = static_cast<i64>(ncol) * nmu;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int c = static_cast<int>(idx % ncol);
    const double arg = 0.5 * beta * d_a_shift[c];
    const double e = (arg < 50.0) ? exp(arg) : exp(50.0);
    d_tmp[idx] = d_x_mo[idx] * e;
  });
  v7_gemm(dev, 'T', 'N', nmu, nmu, ncol, 1.0, d_tmp, ncol, d_tmp, ncol, 0.0, d_g, nmu, oz);
}

// Elementwise complex Hadamard product C = A o B for split-complex buffers (ai/bi/ci may be nullptr if real).
inline void cplx_hadamard(Device& dev, i64 n, const double* ar, const double* ai, const double* br, const double* bi,
                          double* cr, double* ci, double scale = 1.0) {
  if (!ci) {
    parallel_for(dev, n, [=] __device__(i64 idx) { cr[idx] = scale * ar[idx] * br[idx]; });
  } else if (ai && bi) {
    parallel_for(dev, n, [=] __device__(i64 idx) {
      const double a_r = ar[idx], a_i = ai[idx], b_r = br[idx], b_i = bi[idx];
      cr[idx] = scale * (a_r * b_r - a_i * b_i);
      ci[idx] = scale * (a_r * b_i + a_i * b_r);
    });
  } else if (ai) {
    parallel_for(dev, n, [=] __device__(i64 idx) {
      const double b_r = br[idx];
      cr[idx] = scale * ar[idx] * b_r;
      ci[idx] = scale * ai[idx] * b_r;
    });
  } else {
    parallel_for(dev, n, [=] __device__(i64 idx) {
      const double a_r = ar[idx];
      cr[idx] = scale * a_r * br[idx];
      ci[idx] = scale * a_r * bi[idx];
    });
  }
}

// Exact direct-frequency Part A THC gradient response for tiny active occ (noc <= 4, !need_mag),
// matching thc_v7_corr's exact_small_occ branch bit-for-bit!
void run_thc_part_a_direct_grad(Device& dev, const GtoDf& df_j, const double* d_co_full, int nocc_full,
                                const double* points, int npoints, int naux, int nmu, int noc, int nv,
                                const double* d_theta, const double* d_xo, const double* d_xv, const double* d_eo,
                                const double* d_ev, const double* omegas, const double* weights, int nomega,
                                const V7NmrOpts& opts, bool do_dyson, bool do_mr_ring, bool do_mr_ring_diff,
                                bool do_mr_log_rpa, const double* d_v_lo, const double* d_v_hi, double* d_p0_oo,
                                double* d_p0_vv, double* d_q0_o, double* d_q0_v, double* d_dtheta, double* d_m_v_lo,
                                double* d_m_v_hi, double* d_m_k_aux, double& ec_dyson, double& ec_mr_ring_tot,
                                double& ec_mr_ring_ss, double* out_e_omega = nullptr, double* out_de_dw = nullptr) {
  ec_dyson = 0.0;
  ec_mr_ring_tot = 0.0;
  ec_mr_ring_ss = 0.0;
  if (nomega <= 0 || noc <= 0 || nv <= 0 || (!do_dyson && !do_mr_ring && !do_mr_ring_diff && !do_mr_log_rpa)) return;

  const i64 naux64 = naux, nmu64 = nmu, noc64 = noc, nv64 = nv;
  const i64 nn = naux64 * naux64;
  const i64 nmu2 = nmu64 * nmu64;
  const int oz = opts.ozaki_slices;
  constexpr double kSpinFactor = 2.0;

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

  DysonAuxSolver dyson;
  dyson.init(dev, df_j, d_co_full, nocc_full, points, npoints, naux, opts, do_dyson, do_mr_ring, do_mr_ring_diff,
             do_mr_log_rpa, d_v_lo, d_v_hi);
  if (!dyson.active()) return;

  double* d_chi0 = ar.alloc<double>(nmu2);
  double* d_om_w = ar.alloc<double>(nmu2);
  double* d_am0 = ar.alloc<double>(naux64 * nmu64);
  double* d_tmp_am = ar.alloc<double>(naux64 * nmu64);
  double* d_pi0 = ar.alloc<double>(nn);
  double* d_wc0 = ar.alloc<double>(nn);
  double* d_bi = ar.alloc<double>(nv64 * nmu64);
  double* d_vi = ar.alloc<double>(nv64 * nmu64);
  double* d_wa = ar.alloc<double>(nv64 * nmu64);
  double* d_hi = ar.alloc<double>(nv64 * nv64);
  double* d_saj = ar.alloc<double>(nv64 * noc64);
  double* d_gr_a = ar.alloc<double>(nv64);
  double* d_too = ar.alloc_zero<double>(noc64 * noc64);

  for (int m = 0; m < nomega; ++m) {
    ArenaScope sc_freq(ar);
    const double w = omegas[m];
    const double w2 = w * w;
    const double scale = weights[m] / kTwoPi;

    // 1) Exact direct chi0(iw) matching accum_thc_chi0_direct
    dev.zero(d_chi0, static_cast<std::size_t>(nmu2) * sizeof(double));
    for (int i = 0; i < noc; ++i) {
      parallel_for(dev, nv64 * nmu64, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 g = idx / nv64;
        const double d = d_ev[a] - d_eo[i];
        const double f = (d > 1.0e-14) ? sqrt((2.0 * d) / (d * d + w2)) : 0.0;
        d_bi[idx] = f * d_xo[i + noc64 * g] * d_xv[idx];
      });
      v7_gemm(dev, 'T', 'N', nmu, nmu, nv, kSpinFactor, d_bi, nv, d_bi, nv, 1.0, d_chi0, nmu, oz);
    }
    symmetrize_cm(dev, nmu, d_chi0);

    // 2) Pi0 = Theta chi0 Theta^T -> DysonAuxSolver -> Wc0 & d_dtheta
    v7_gemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_chi0, nmu, 0.0, d_am0, naux, oz);
    v7_gemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_am0, naux, d_theta, naux, 0.0, d_pi0, naux, oz);
    symmetrize_cm(dev, naux, d_pi0);

    DysonAuxFreqState fstate;
    double ew_m = 0.0;
    dyson.eval_ground(d_pi0, scale, d_wc0, d_m_v_lo, d_m_v_hi, d_m_k_aux, ec_dyson, ec_mr_ring_tot, ec_mr_ring_ss,
                      fstate, &ew_m);
    if (out_e_omega) out_e_omega[m] = ew_m;

    if (d_dtheta) {
      v7_gemm(dev, 'N', 'N', naux, nmu, naux, 2.0 * scale, d_wc0, naux, d_am0, naux, 1.0, d_dtheta, naux, oz);
    }
    v7_gemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_wc0, naux, d_theta, naux, 0.0, d_tmp_am, naux, oz);
    v7_gemm(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, naux, d_tmp_am, naux, 0.0, d_om_w, nmu, oz);
    symmetrize_cm(dev, nmu, d_om_w);

    // 3) Exact frequency-domain contractions into Q0_o, Q0_v, P0_oo, P0_vv
    double de_dw_m = 0.0;
    for (int i = 0; i < noc; ++i) {
      parallel_for(dev, nv64 * nmu64, [=] __device__(i64 idx) {
        const i64 g = idx / nv64;
        d_bi[idx] = d_xo[i + noc64 * g] * d_xv[idx];
      });
      v7_gemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_bi, nv, d_om_w, nmu, 0.0, d_vi, nv, oz);
      v7_gemm(dev, 'N', 'T', nv, nv, nmu, 1.0, d_bi, nv, d_vi, nv, 0.0, d_hi, nv, oz);

      if (out_de_dw) {
        parallel_for(dev, nv64, [=] __device__(i64 a) {
          const double da = d_ev[a] - d_eo[i];
          if (da <= 1.0e-14) {
            d_gr_a[a] = 0.0;
          } else {
            const double inv = 1.0 / (da * da + w2);
            d_gr_a[a] = (-4.0 * kSpinFactor * w * da * inv * inv) * d_hi[a + a * nv64];
          }
        });
        std::vector<double> h_dw(static_cast<std::size_t>(nv));
        dev.download(h_dw.data(), d_gr_a, h_dw.size() * sizeof(double));
        for (double v : h_dw) de_dw_m += v;
      }

      if (d_p0_vv) {
        parallel_for(dev, nv64 * nv64, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const i64 b = idx / nv64;
          const double da = d_ev[a] - d_eo[i];
          const double db = d_ev[b] - d_eo[i];
          if (da <= 1.0e-14 || db <= 1.0e-14) return;
          const double inva = 1.0 / (da * da + w2);
          const double invb = 1.0 / (db * db + w2);
          const double coef = (da * db - w2) * inva * invb;
          d_p0_vv[a * nv64 + b] += (-2.0 * kSpinFactor * scale) * coef * d_hi[idx];
        });
      }

      parallel_for(dev, nv64, [=] __device__(i64 a) {
        const double da = d_ev[a] - d_eo[i];
        d_gr_a[a] = (da > 1.0e-14) ? (scale * 2.0 * kSpinFactor * (da / (da * da + w2))) : 0.0;
      });
      parallel_for(dev, nv64 * nmu64, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 g = idx / nv64;
        const double vg = d_vi[idx];
        d_q0_v[idx] += d_gr_a[a] * vg * d_xo[i + noc64 * g];
        d_wa[idx] = vg * d_xv[idx];
      });

      // Q0_o[i, g] += sum_a d_gr_a[a] * d_wa[a, g]
      parallel_for(dev, nmu64, [=] __device__(i64 g) {
        double acc = 0.0;
        const double* col = d_wa + g * nv64;
        for (i64 a = 0; a < nv64; ++a) acc += d_gr_a[a] * col[a];
        d_q0_o[i + noc64 * g] += acc;
      });

      if (d_p0_oo) {
        // d_saj[a, j] = sum_g d_wa[a, g] * d_xo[j, g]
        v7_gemm(dev, 'N', 'T', nv, noc, nmu, 1.0, d_wa, nv, d_xo, noc, 0.0, d_saj, nv, oz);
        parallel_for(dev, noc64, [=] __device__(i64 j) {
          double acc = 0.0;
          for (i64 a = 0; a < nv64; ++a) {
            const double di = d_ev[a] - d_eo[i];
            const double dj = d_ev[a] - d_eo[j];
            if (di <= 1.0e-14 || dj <= 1.0e-14) continue;
            const double coef = (di * dj - w2) / ((di * di + w2) * (dj * dj + w2));
            acc += coef * d_saj[a + nv64 * j];
          }
          d_too[i + noc64 * j] += (+2.0 * kSpinFactor * scale) * acc;
        });
      }
    }
    if (out_de_dw) out_de_dw[m] = de_dw_m;
  }

  if (d_p0_oo) accum_sym_row(dev, noc, 1.0, d_too, d_p0_oo);
}

// Strict O(N^3)-time, O(N^2)-VRAM 56-node space-time Part A THC Dyson (+ F_xc + MR-OS-Ring) response
// supporting both smooth nuclear gradients (noc > 4, !need_mag) and Theorem-3 GIAO NMR (need_mag).
void run_thc_part_a_spacetime(Device& dev, const GtoDf& df_j, const double* d_co_full, int nocc_full,
                              const double* points, int npoints, int naux, int nmu, int noc, int nv,
                              const double* eo_act, const double* ev, const double* d_theta, const double* d_xo,
                              const double* d_xv, const double* d_lo_act, const double* d_rv, const double* d_f1_oo_cm,
                              const double* d_f1_vv_cm, const double* omegas, const double* weights, int nomega,
                              const V7NmrOpts& opts, bool do_dyson, bool do_mr_ring, bool do_mr_ring_diff,
                              bool do_mr_log_rpa, const double* d_v_lo, const double* d_v_hi, double* d_p0_oo,
                              double* d_p0_vv, double* d_q0_o, double* d_q0_v, double* d_p1_oo, double* d_p1_vv,
                              double* d_q1_o, double* d_q1_v, double* d_dtheta, double* d_m_v_lo, double* d_m_v_hi,
                              double* d_m_k_aux, double& ec_dyson, double& ec_mr_ring_tot, double& ec_mr_ring_ss,
                              double* out_e_omega = nullptr, double* out_de_dw = nullptr) {
  ec_dyson = 0.0;
  ec_mr_ring_tot = 0.0;
  ec_mr_ring_ss = 0.0;
  if (nomega <= 0 || noc <= 0 || nv <= 0 || (!do_dyson && !do_mr_ring && !do_mr_ring_diff && !do_mr_log_rpa)) return;

  double eo_min = eo_act[0], eo_max = eo_act[0];
  for (int i = 1; i < noc; ++i) {
    eo_min = std::min(eo_min, eo_act[i]);
    eo_max = std::max(eo_max, eo_act[i]);
  }
  double ev_min = ev[0], ev_max = ev[0];
  for (int a = 1; a < nv; ++a) {
    ev_min = std::min(ev_min, ev[a]);
    ev_max = std::max(ev_max, ev[a]);
  }
  const double mu_f = 0.5 * (eo_max + ev_min);
  const double dmin = std::max(ev_min - eo_max, 1.0e-5);
  const double dmax = std::max(ev_max - eo_min, dmin * 1.0001);

  std::vector<double> h_ao(static_cast<std::size_t>(noc));
  std::vector<double> h_av(static_cast<std::size_t>(nv));
  for (int i = 0; i < noc; ++i) h_ao[static_cast<std::size_t>(i)] = eo_act[i] - mu_f;
  for (int a = 0; a < nv; ++a) h_av[static_cast<std::size_t>(a)] = ev[a] - mu_f;

  const bool need_mag = opts.need_mag;
  const int oz = (opts.ozaki_slices == 0 && v7_nmr_f32_enabled()) ? -2 : opts.ozaki_slices;
  constexpr double kSpinFactor = 2.0;

  const ThcSpaceTimeGrid st =
      build_thc_spacetime_grid(dmin, dmax, omegas, nomega, /*need_sine=*/need_mag, /*need_dw=*/(out_de_dw != nullptr));
  const int ntau = st.ntau;

  const i64 naux64 = naux, nmu64 = nmu, noc64 = noc, nv64 = nv;
  const i64 nn = naux64 * naux64;
  const i64 nmu2 = nmu64 * nmu64;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const i64 no_nmu = noc64 * nmu64;
  const i64 nv_nmu = nv64 * nmu64;
  const int max_col = std::max(noc, nv);

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

  double* d_ao = ar.alloc<double>(noc);
  double* d_av = ar.alloc<double>(nv);
  dev.upload(d_ao, h_ao.data(), h_ao.size() * sizeof(double));
  dev.upload(d_av, h_av.data(), h_av.size() * sizeof(double));

  // Pass 1: Build compact naux x naux M0(tau_k) = Theta P0(tau_k) Theta^T and (if need_mag) M1[d](tau_k).
  std::vector<std::vector<double>> h_m0_tau(static_cast<std::size_t>(ntau));
  std::vector<std::vector<double>> h_m1_tau(static_cast<std::size_t>(need_mag ? 3 * ntau : 0));
  {
    ArenaScope sc1(ar);
    double* d_tmp_mo = ar.alloc<double>(static_cast<i64>(max_col) * nmu64);
    double* d_tmp_mat = ar.alloc<double>(static_cast<i64>(max_col) * max_col);
    double* d_go = ar.alloc<double>(nmu2);
    double* d_gv = ar.alloc<double>(nmu2);
    double* d_g_aux = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_pk = ar.alloc<double>(nmu2);
    double* d_am = ar.alloc<double>(naux64 * nmu64);
    double* d_mk = ar.alloc<double>(nn);

    for (int k = 0; k < ntau; ++k) {
      const double tau_k = st.tau[static_cast<std::size_t>(k)];
      build_thc_green_real_cm(dev, d_xo, d_ao, noc, nmu, +tau_k, d_tmp_mo, d_go, oz);
      build_thc_green_real_cm(dev, d_xv, d_av, nv, nmu, -tau_k, d_tmp_mo, d_gv, oz);
      parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_pk[idx] = kSpinFactor * d_go[idx] * d_gv[idx]; });
      v7_gemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_pk, nmu, 0.0, d_am, naux, oz);
      v7_gemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_am, naux, d_theta, naux, 0.0, d_mk, naux, oz);
      symmetrize_cm(dev, naux, d_mk);
      h_m0_tau[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(nn));
      dev.download(h_m0_tau[static_cast<std::size_t>(k)].data(), d_mk, static_cast<std::size_t>(nn) * sizeof(double));

      if (need_mag) {
        const int oz_mag = nmr_mag_oz(dev, oz);
        const Cplx beta_o = {+tau_k, 0.0};
        const Cplx beta_v = {-tau_k, 0.0};
        for (int d = 0; d < 3; ++d) {
          const double* lo_d = d_lo_act + d * no_nmu;
          const double* rv_d = d_rv + d * nv_nmu;
          dev.zero(d_pk, static_cast<std::size_t>(nmu2) * sizeof(double));

          // (a) G^{o, L^d}_anti o G^v
          parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
            const i64 i = idx % noc64;
            d_tmp_mo[idx] = lo_d[idx] * exp(+tau_k * d_ao[i]);
          });
          v7_gemm(dev, 'T', 'N', nmu, nmu, noc, 1.0, d_tmp_mo, noc, d_xo, noc, 0.0, d_g_aux, nmu, oz_mag);
          parallel_for(dev, nmu2, [=] __device__(i64 idx) {
            const i64 g = idx % nmu64;
            const i64 h = idx / nmu64;
            d_pk[idx] += (2.0 * kSpinFactor) * (d_g_aux[idx] - d_g_aux[h + g * nmu64]) * d_gv[idx];
          });

          // (b) G^o o G^{v, R^d}_anti
          parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
            const i64 a = idx % nv64;
            d_tmp_mo[idx] = rv_d[idx] * exp(-tau_k * d_av[a]);
          });
          v7_gemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_g_aux, nmu, oz_mag);
          parallel_for(dev, nmu2, [=] __device__(i64 idx) {
            const i64 g = idx % nmu64;
            const i64 h = idx / nmu64;
            d_pk[idx] += (2.0 * kSpinFactor) * d_go[idx] * (d_g_aux[idx] - d_g_aux[h + g * nmu64]);
          });

          // (c) +G^o o dGv_pos
          if (d_f1_vv_cm && nv > 1) {
            const double* f1v = d_f1_vv_cm + d * nvv;
            parallel_for(dev, nvv, [=] __device__(i64 idx) {
              const i64 a = idx % nv64;
              const i64 b = idx / nv64;
              d_tmp_mat[idx] = cexp_dd1(d_av[a], d_av[b], beta_v).r * f1v[idx];
            });
            v7_gemm(dev, 'N', 'N', nv, nmu, nv, 1.0, d_tmp_mat, nv, d_xv, nv, 0.0, d_tmp_mo, nv, oz_mag);
            v7_gemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_xv, nv, d_tmp_mo, nv, 0.0, d_g_aux, nmu, oz_mag);
            parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_pk[idx] += (2.0 * kSpinFactor) * d_go[idx] * d_g_aux[idx]; });
          }

          // (d) -dGo_pos o G^v
          if (d_f1_oo_cm && noc > 1) {
            const double* f1o = d_f1_oo_cm + d * noo;
            parallel_for(dev, noo, [=] __device__(i64 idx) {
              const i64 i = idx % noc64;
              const i64 j = idx / noc64;
              d_tmp_mat[idx] = -cexp_dd1(d_ao[i], d_ao[j], beta_o).r * f1o[idx];
            });
            v7_gemm(dev, 'N', 'N', noc, nmu, noc, 1.0, d_tmp_mat, noc, d_xo, noc, 0.0, d_tmp_mo, noc, oz_mag);
            v7_gemm(dev, 'T', 'N', nmu, nmu, noc, 1.0, d_xo, noc, d_tmp_mo, noc, 0.0, d_g_aux, nmu, oz_mag);
            parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_pk[idx] += (2.0 * kSpinFactor) * d_g_aux[idx] * d_gv[idx]; });
          }

          antisymmetrize_cm(dev, nmu, d_pk);
          v7_gemm(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, naux, d_pk, nmu, 0.0, d_am, naux, oz_mag);
          v7_gemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_am, naux, d_theta, naux, 0.0, d_mk, naux, oz_mag);
          antisymmetrize_cm(dev, naux, d_mk);
          auto& dst_vec = h_m1_tau[static_cast<std::size_t>(d * ntau + k)];
          dst_vec.resize(static_cast<std::size_t>(nn));
          dev.download(dst_vec.data(), d_mk, static_cast<std::size_t>(nn) * sizeof(double));
        }
      }
    }
  }

  // Pass 2: Frequency-space Dyson (+ F_xc + MR-OS-Ring) in auxiliary space (naux x naux) -> Wc0_tau[k], Wc1_tau[d, k].
  std::vector<std::vector<double>> h_wc0_tau(static_cast<std::size_t>(ntau));
  std::vector<std::vector<double>> h_wc1_tau(static_cast<std::size_t>(need_mag ? 3 * ntau : 0));
  for (int k = 0; k < ntau; ++k) h_wc0_tau[static_cast<std::size_t>(k)].assign(static_cast<std::size_t>(nn), 0.0);
  if (need_mag) {
    for (int idx = 0; idx < 3 * ntau; ++idx) {
      h_wc1_tau[static_cast<std::size_t>(idx)].assign(static_cast<std::size_t>(nn), 0.0);
    }
  }

  {
    ArenaScope sc2(ar);
    DysonAuxSolver dyson;
    dyson.init(dev, df_j, d_co_full, nocc_full, points, npoints, naux, opts, do_dyson, do_mr_ring, do_mr_ring_diff,
               do_mr_log_rpa, d_v_lo, d_v_hi);
    if (!dyson.active()) return;

    double* d_pi0 = ar.alloc<double>(nn);
    double* d_wc0 = ar.alloc<double>(nn);
    double* d_pi1 = need_mag ? ar.alloc<double>(nn) : nullptr;
    double* d_wc1 = need_mag ? ar.alloc<double>(nn) : nullptr;
    std::vector<double> h_buf(static_cast<std::size_t>(nn));

    for (int m = 0; m < nomega; ++m) {
      ArenaScope sc_freq(ar);
      const double scale = weights[m] / kTwoPi;

      std::fill(h_buf.begin(), h_buf.end(), 0.0);
      for (int k = 0; k < ntau; ++k) {
        const double gmk = st.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
        if (gmk == 0.0) continue;
        const double* src = h_m0_tau[static_cast<std::size_t>(k)].data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (i64 q = 0; q < nn; ++q) h_buf[static_cast<std::size_t>(q)] += gmk * src[q];
      }
      dev.upload(d_pi0, h_buf.data(), static_cast<std::size_t>(nn) * sizeof(double));
      symmetrize_cm(dev, naux, d_pi0);

      DysonAuxFreqState fstate;
      double ew_m = 0.0;
      dyson.eval_ground(d_pi0, scale, d_wc0, d_m_v_lo, d_m_v_hi, d_m_k_aux, ec_dyson, ec_mr_ring_tot, ec_mr_ring_ss,
                        fstate, &ew_m);
      if (out_e_omega) out_e_omega[m] = ew_m;

      dev.download(h_buf.data(), d_wc0, static_cast<std::size_t>(nn) * sizeof(double));
      double de_dw_m = 0.0;
      for (int k = 0; k < ntau; ++k) {
        const double wg = scale * st.gamma_cos[static_cast<std::size_t>(m) * ntau + k];
        if (wg != 0.0) {
          double* dst = h_wc0_tau[static_cast<std::size_t>(k)].data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
          for (i64 q = 0; q < nn; ++q) dst[q] += wg * h_buf[static_cast<std::size_t>(q)];
        }
        if (out_de_dw) {
          const double dg = st.dgamma_cos_dw[static_cast<std::size_t>(m) * ntau + k];
          if (dg != 0.0) {
            const double* m0k = h_m0_tau[static_cast<std::size_t>(k)].data();
            double dot_k = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for reduction(+ : dot_k) schedule(static)
#endif
            for (i64 q = 0; q < nn; ++q) dot_k += h_buf[static_cast<std::size_t>(q)] * m0k[q];
            de_dw_m += dg * dot_k;
          }
        }
      }
      if (out_de_dw) out_de_dw[m] = de_dw_m;

      if (need_mag) {
        for (int d = 0; d < 3; ++d) {
          std::fill(h_buf.begin(), h_buf.end(), 0.0);
          for (int k = 0; k < ntau; ++k) {
            const double smk = st.sigma_sin[static_cast<std::size_t>(m) * ntau + k];
            if (smk == 0.0) continue;
            const double* src = h_m1_tau[static_cast<std::size_t>(d * ntau + k)].data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (i64 q = 0; q < nn; ++q) h_buf[static_cast<std::size_t>(q)] += smk * src[q];
          }
          dev.upload(d_pi1, h_buf.data(), static_cast<std::size_t>(nn) * sizeof(double));
          antisymmetrize_cm(dev, naux, d_pi1);

          dyson.eval_mag(d_pi0, d_pi1, d_wc1, fstate);

          dev.download(h_buf.data(), d_wc1, static_cast<std::size_t>(nn) * sizeof(double));
          for (int k = 0; k < ntau; ++k) {
            const double ws = scale * st.sigma_sin[static_cast<std::size_t>(m) * ntau + k];
            if (ws == 0.0) continue;
            double* dst = h_wc1_tau[static_cast<std::size_t>(d * ntau + k)].data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (i64 q = 0; q < nn; ++q) dst[q] += ws * h_buf[static_cast<std::size_t>(q)];
          }
        }
      }
    }
  }
  h_m0_tau.clear();
  h_m1_tau.clear();

  // Pass 3: Transform Wc0_tau[k] -> Omega_k, Wc1_tau[d, k] -> Sigma1_k[d] and assemble
  //         d_dtheta, P0_oo, P0_vv, Q0_o, Q0_v, and (if need_mag) P1_oo, P1_vv, Q1_o_tilde, Q1_v_tilde!
  {
    ArenaScope sc3(ar);
    double* d_wc_aux = ar.alloc<double>(nn);
    double* d_tmp_am = ar.alloc<double>(naux64 * nmu64);
    double* d_om_k = ar.alloc<double>(nmu2);
    double* d_sig_k = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_go = ar.alloc<double>(nmu2);
    double* d_gv = ar.alloc<double>(nmu2);
    double* d_m0_o = ar.alloc<double>(nmu2);
    double* d_m0_v = ar.alloc<double>(nmu2);
    double* d_m1 = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_g_aux = need_mag ? ar.alloc<double>(nmu2) : nullptr;
    double* d_to = ar.alloc<double>(no_nmu);
    double* d_tv = ar.alloc<double>(nv_nmu);
    double* d_tmp_mo = ar.alloc<double>(static_cast<i64>(max_col) * nmu64);
    double* d_tmp_mo2 = need_mag ? ar.alloc<double>(static_cast<i64>(max_col) * nmu64) : nullptr;

    double* d_d1o = ar.alloc<double>(noo);
    double* d_d1v = ar.alloc<double>(nvv);
    double* d_q0o = ar.alloc<double>(noo);
    double* d_q0v = ar.alloc<double>(nvv);
    double* d_dp0o = ar.alloc<double>(noo);
    double* d_dp0v = ar.alloc<double>(nvv);

    double* d_eo1 = need_mag ? ar.alloc<double>(noo) : nullptr;
    double* d_ev1 = need_mag ? ar.alloc<double>(nvv) : nullptr;
    double* d_q1o = need_mag ? ar.alloc<double>(noo) : nullptr;
    double* d_q1v = need_mag ? ar.alloc<double>(nvv) : nullptr;
    double* d_dp1o = need_mag ? ar.alloc<double>(noo) : nullptr;
    double* d_dp1v = need_mag ? ar.alloc<double>(nvv) : nullptr;
    double* d_numo = need_mag ? ar.alloc<double>(noo) : nullptr;
    double* d_numv = need_mag ? ar.alloc<double>(nvv) : nullptr;

    const int oz_mag = need_mag ? nmr_mag_oz(dev, oz) : oz;
    for (int k = 0; k < ntau; ++k) {
      const double tau_k = st.tau[static_cast<std::size_t>(k)];
      const Cplx beta_o = {+tau_k, 0.0};
      const Cplx beta_v = {-tau_k, 0.0};

      build_thc_green_real_cm(dev, d_xo, d_ao, noc, nmu, +tau_k, d_tmp_mo, d_go, oz_mag);
      build_thc_green_real_cm(dev, d_xv, d_av, nv, nmu, -tau_k, d_tmp_mo, d_gv, oz_mag);

      dev.upload(d_wc_aux, h_wc0_tau[static_cast<std::size_t>(k)].data(), static_cast<std::size_t>(nn) * sizeof(double));
      v7_gemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_wc_aux, naux, d_theta, naux, 0.0, d_tmp_am, naux, oz_mag);
      if (d_dtheta) {
        parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_om_k[idx] = kSpinFactor * d_go[idx] * d_gv[idx]; });
        v7_gemm(dev, 'N', 'N', naux, nmu, nmu, 2.0, d_tmp_am, naux, d_om_k, nmu, 1.0, d_dtheta, naux, oz_mag);
      }
      v7_gemm(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, naux, d_tmp_am, naux, 0.0, d_om_k, nmu, oz_mag);
      symmetrize_cm(dev, nmu, d_om_k);

      // Divided differences d1_o(+tau_k), d1_v(-tau_k)
      parallel_for(dev, noo, [=] __device__(i64 idx) {
        d_d1o[idx] = cexp_dd1(d_ao[idx % noc64], d_ao[idx / noc64], beta_o).r;
      });
      parallel_for(dev, nvv, [=] __device__(i64 idx) {
        d_d1v[idx] = cexp_dd1(d_av[idx % nv64], d_av[idx / nv64], beta_v).r;
      });

      // Ground-state M0_o = Omega_k o G^v, T_o = X_o @ M0_o, Q0_o, P0_oo
      parallel_for(dev, nmu2, [=] __device__(i64 idx) {
        d_m0_o[idx] = d_om_k[idx] * d_gv[idx];
        d_m0_v[idx] = d_om_k[idx] * d_go[idx];
      });
      v7_gemm(dev, 'N', 'N', noc, nmu, nmu, 1.0, d_xo, noc, d_m0_o, nmu, 0.0, d_to, noc, oz_mag);
      v7_gemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_m0_v, nmu, 0.0, d_tv, nv, oz_mag);

      parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
        d_q0_o[idx] += kSpinFactor * exp(+tau_k * d_ao[idx % noc64]) * d_to[idx];
      });
      parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
        d_q0_v[idx] += kSpinFactor * exp(-tau_k * d_av[idx % nv64]) * d_tv[idx];
      });

      if (d_p0_oo || (need_mag && d_p1_oo)) {
        v7_gemm(dev, 'N', 'T', noc, noc, nmu, kSpinFactor, d_to, noc, d_xo, noc, 0.0, d_q0o, noc, oz_mag);
        symmetrize_cm(dev, noc, d_q0o);
        parallel_for(dev, noo, [=] __device__(i64 idx) { d_dp0o[idx] = d_d1o[idx] * d_q0o[idx]; });
        if (d_p0_oo) accum_sym_row(dev, noc, 1.0, d_dp0o, d_p0_oo);
      }
      if (d_p0_vv || (need_mag && d_p1_vv)) {
        v7_gemm(dev, 'N', 'T', nv, nv, nmu, kSpinFactor, d_tv, nv, d_xv, nv, 0.0, d_q0v, nv, oz_mag);
        symmetrize_cm(dev, nv, d_q0v);
        parallel_for(dev, nvv, [=] __device__(i64 idx) { d_dp0v[idx] = d_d1v[idx] * d_q0v[idx]; });
        if (d_p0_vv) accum_sym_row(dev, nv, 1.0, d_dp0v, d_p0_vv);
      }

      if (!need_mag) continue;

      for (int d = 0; d < 3; ++d) {
        const double* lo_d = d_lo_act + d * no_nmu;
        const double* rv_d = d_rv + d * nv_nmu;
        const double* f1o = d_f1_oo_cm + d * noo;
        const double* f1v = d_f1_vv_cm + d * nvv;
        double* q1o_d = d_q1_o + d * no_nmu;
        double* q1v_d = d_q1_v + d * nv_nmu;

        dev.upload(d_wc_aux, h_wc1_tau[static_cast<std::size_t>(d * ntau + k)].data(),
                   static_cast<std::size_t>(nn) * sizeof(double));
        v7_gemm(dev, 'N', 'N', naux, nmu, naux, 1.0, d_wc_aux, naux, d_theta, naux, 0.0, d_tmp_am, naux, oz_mag);
        v7_gemm(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, naux, d_tmp_am, naux, 0.0, d_sig_k, nmu, oz_mag);
        antisymmetrize_cm(dev, nmu, d_sig_k);

        parallel_for(dev, noo, [=] __device__(i64 idx) { d_eo1[idx] = d_d1o[idx] * f1o[idx]; });
        parallel_for(dev, nvv, [=] __device__(i64 idx) { d_ev1[idx] = d_d1v[idx] * f1v[idx]; });

        // --- Occupied block: M1_o = 2 * Sigma1 o Gv + Omega o (G^{v,R}_anti + dGv_pos) ---
        parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
          d_tmp_mo[idx] = rv_d[idx] * exp(-tau_k * d_av[idx % nv64]);
        });
        v7_gemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_tmp_mo, nv, d_xv, nv, 0.0, d_g_aux, nmu, oz_mag);
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          const i64 g = idx % nmu64;
          const i64 h = idx / nmu64;
          d_m1[idx] = 2.0 * d_sig_k[idx] * d_gv[idx] + d_om_k[idx] * (d_g_aux[idx] - d_g_aux[h + g * nmu64]);
        });
        if (nv > 1) {
          v7_gemm(dev, 'N', 'N', nv, nmu, nv, 1.0, d_ev1, nv, d_xv, nv, 0.0, d_tmp_mo, nv, oz_mag);
          v7_gemm(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_xv, nv, d_tmp_mo, nv, 0.0, d_g_aux, nmu, oz_mag);
          parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_m1[idx] += d_om_k[idx] * d_g_aux[idx]; });
        }
        antisymmetrize_cm(dev, nmu, d_m1);

        // S_o = X_o @ M1_o (in d_tmp_mo), L_o @ M0_o (in d_tmp_mo2)
        v7_gemm(dev, 'N', 'N', noc, nmu, nmu, 1.0, d_xo, noc, d_m1, nmu, 0.0, d_tmp_mo, noc, oz_mag);
        v7_gemm(dev, 'N', 'N', noc, nmu, nmu, 1.0, lo_d, noc, d_m0_o, nmu, 0.0, d_tmp_mo2, noc, oz_mag);
        parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
          q1o_d[idx] += kSpinFactor * exp(+tau_k * d_ao[idx % noc64]) * (d_tmp_mo[idx] + d_tmp_mo2[idx]);
        });
        if (noc > 1) {
          v7_gemm(dev, 'N', 'N', noc, nmu, noc, +kSpinFactor, d_eo1, noc, d_to, noc, 1.0, q1o_d, noc, oz_mag);
        }
        if (d_p1_oo && noc > 1) {
          // Q1_oo = sf * (+X_o M1_o X_o^T + L_o T_o^T - T_o L_o^T)
          v7_gemm(dev, 'N', 'T', noc, noc, nmu, +kSpinFactor, d_tmp_mo, noc, d_xo, noc, 0.0, d_q1o, noc, oz_mag);
          v7_gemm(dev, 'N', 'T', noc, noc, nmu, +kSpinFactor, lo_d, noc, d_to, noc, 1.0, d_q1o, noc, oz_mag);
          v7_gemm(dev, 'N', 'T', noc, noc, nmu, -kSpinFactor, d_to, noc, lo_d, noc, 1.0, d_q1o, noc, oz_mag);
          antisymmetrize_cm(dev, noc, d_q1o);
          exp_frechet_deriv1_accum_row(dev, noc, beta_o, /*is_cplx=*/false, h_ao.data(), d_ao, f1o, d_q0o, nullptr,
                                       d_q1o, nullptr, d_d1o, nullptr, d_eo1, nullptr, d_dp0o, nullptr, d_dp1o, nullptr,
                                       d_numo, nullptr, d_p1_oo + d * noo, oz_mag);
        }

        // --- Virtual block: M1_v = 2 * Sigma1 o Go + Omega o (G^{o,L}_anti - dGo_pos) ---
        parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
          d_tmp_mo[idx] = lo_d[idx] * exp(+tau_k * d_ao[idx % noc64]);
        });
        v7_gemm(dev, 'T', 'N', nmu, nmu, noc, 1.0, d_tmp_mo, noc, d_xo, noc, 0.0, d_g_aux, nmu, oz_mag);
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          const i64 g = idx % nmu64;
          const i64 h = idx / nmu64;
          d_m1[idx] = 2.0 * d_sig_k[idx] * d_go[idx] + d_om_k[idx] * (d_g_aux[idx] - d_g_aux[h + g * nmu64]);
        });
        if (noc > 1) {
          v7_gemm(dev, 'N', 'N', noc, nmu, noc, 1.0, d_eo1, noc, d_xo, noc, 0.0, d_tmp_mo, noc, oz_mag);
          v7_gemm(dev, 'T', 'N', nmu, nmu, noc, 1.0, d_xo, noc, d_tmp_mo, noc, 0.0, d_g_aux, nmu, oz_mag);
          parallel_for(dev, nmu2, [=] __device__(i64 idx) { d_m1[idx] -= d_om_k[idx] * d_g_aux[idx]; });
        }
        antisymmetrize_cm(dev, nmu, d_m1);

        // S_v = X_v @ M1_v (in d_tmp_mo), R_v @ M0_v (in d_tmp_mo2)
        v7_gemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nv, d_m1, nmu, 0.0, d_tmp_mo, nv, oz_mag);
        v7_gemm(dev, 'N', 'N', nv, nmu, nmu, 1.0, rv_d, nv, d_m0_v, nmu, 0.0, d_tmp_mo2, nv, oz_mag);
        parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
          q1v_d[idx] += kSpinFactor * exp(-tau_k * d_av[idx % nv64]) * (d_tmp_mo[idx] + d_tmp_mo2[idx]);
        });
        if (nv > 1) {
          v7_gemm(dev, 'N', 'N', nv, nmu, nv, -kSpinFactor, d_ev1, nv, d_tv, nv, 1.0, q1v_d, nv, oz_mag);
        }
        if (d_p1_vv && nv > 1) {
          // Q1_vv = sf * (-X_v M1_v X_v^T + T_v R_v^T - R_v T_v^T)
          v7_gemm(dev, 'N', 'T', nv, nv, nmu, -kSpinFactor, d_tmp_mo, nv, d_xv, nv, 0.0, d_q1v, nv, oz_mag);
          v7_gemm(dev, 'N', 'T', nv, nv, nmu, +kSpinFactor, d_tv, nv, rv_d, nv, 1.0, d_q1v, nv, oz_mag);
          v7_gemm(dev, 'N', 'T', nv, nv, nmu, -kSpinFactor, rv_d, nv, d_tv, nv, 1.0, d_q1v, nv, oz_mag);
          antisymmetrize_cm(dev, nv, d_q1v);
          exp_frechet_deriv1_accum_row(dev, nv, beta_v, /*is_cplx=*/false, h_av.data(), d_av, f1v, d_q0v, nullptr,
                                       d_q1v, nullptr, d_d1v, nullptr, d_ev1, nullptr, d_dp0v, nullptr, d_dp1v, nullptr,
                                       d_numv, nullptr, d_p1_vv + d * nvv, oz_mag);
        }
      }
    }
  }
}

// Strict O(N^3)-time, O(N^2)-VRAM 28-node contour-shifted sigma^2-Laplace THC MR-OS-MP2 response
// supporting both smooth nuclear gradients and Theorem-3 GIAO NMR.
void run_thc_part_b_mros(Device& dev, int naux, int nmu, int noc, int nv, const double* eo_act, const double* ev,
                         const double* d_theta, const double* d_xo, const double* d_xv, const double* d_lo_act,
                         const double* d_rv, const double* d_f1_oo_cm, const double* d_f1_vv_cm, const double* d_v_lo,
                         const double* d_v_hi, const V7NmrOpts& opts, double* d_p0_oo, double* d_p0_vv, double* d_q0_o,
                         double* d_q0_v, double* d_p1_oo, double* d_p1_vv, double* d_q1_o, double* d_q1_v,
                         double* d_dtheta, double* d_m_v_lo, double* d_m_v_hi, double& ec_os_hi, double& ec_os_lo) {
  ec_os_hi = 0.0;
  ec_os_lo = 0.0;
  if (noc <= 0 || nv <= 0 || opts.sigma2 <= 0.0 || opts.omega_hi <= opts.omega_lo) return;

  const Sigma2LaplaceRule rule = sigma2_p1_nodes(opts.sigma2);
  const bool need_mag = opts.need_mag;
  const double c_wt = opts.c_mr_os;
  const bool do_resp = (c_wt != 0.0);
  const int oz = opts.ozaki_slices;

  double eo_max = eo_act[0], ev_min = ev[0];
  for (int i = 1; i < noc; ++i) eo_max = std::max(eo_max, eo_act[i]);
  for (int a = 1; a < nv; ++a) ev_min = std::min(ev_min, ev[a]);
  const double mu = 0.5 * (eo_max + ev_min);

  std::vector<double> h_ao(static_cast<std::size_t>(noc));
  std::vector<double> h_av(static_cast<std::size_t>(nv));
  for (int i = 0; i < noc; ++i) h_ao[static_cast<std::size_t>(i)] = eo_act[i] - mu;
  for (int a = 0; a < nv; ++a) h_av[static_cast<std::size_t>(a)] = ev[a] - mu;

  const i64 naux64 = naux, nmu64 = nmu, noc64 = noc, nv64 = nv;
  const i64 nn = naux64 * naux64;
  const i64 nmu2 = nmu64 * nmu64;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const i64 no_nmu = noc64 * nmu64;
  const i64 nv_nmu = nv64 * nmu64;
  const int max_col = std::max(noc, nv);

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

  double* d_ao = ar.alloc<double>(noc);
  double* d_av = ar.alloc<double>(nv);
  dev.upload(d_ao, h_ao.data(), h_ao.size() * sizeof(double));
  dev.upload(d_av, h_av.data(), h_av.size() * sizeof(double));

  double* d_eo0_r = ar.alloc<double>(noc);
  double* d_eo0_i = ar.alloc<double>(noc);
  double* d_ev0_r = ar.alloc<double>(nv);
  double* d_ev0_i = ar.alloc<double>(nv);

  double* d_go_r = ar.alloc<double>(nmu2);
  double* d_go_i = ar.alloc<double>(nmu2);
  double* d_gv_r = ar.alloc<double>(nmu2);
  double* d_gv_i = ar.alloc<double>(nmu2);
  double* d_p0_r = ar.alloc<double>(nmu2);
  double* d_p0_i = ar.alloc<double>(nmu2);
  double* d_a0_r = ar.alloc<double>(naux64 * nmu64);
  double* d_a0_i = ar.alloc<double>(naux64 * nmu64);
  double* d_x0_r = ar.alloc<double>(nn);
  double* d_x0_i = ar.alloc<double>(nn);
  double* d_w0_r = ar.alloc<double>(nn);
  double* d_w0_i = ar.alloc<double>(nn);
  double* d_t1_r = ar.alloc<double>(nn);
  double* d_t1_i = ar.alloc<double>(nn);
  double* d_t2_r = ar.alloc<double>(nn);
  double* d_t2_i = ar.alloc<double>(nn);
  double* d_t3_r = (d_m_v_hi || d_m_v_lo) ? ar.alloc<double>(nn) : nullptr;
  double* d_t3_i = (d_m_v_hi || d_m_v_lo) ? ar.alloc<double>(nn) : nullptr;
  double* d_acc = ar.alloc<double>(1);

  // Reuse d_p0_r/i for d_om0_r/i (disjoint lifetimes: d_p0 dies after Step 2, d_om0 starts in Step 4).
  // Recompute cheap elementwise M0_o = om0 o gv and M0_v = om0 o go in d_m1_r/i on demand (saves 4 nmu^2 buffers).
  double* d_om0_r = do_resp ? d_p0_r : nullptr;
  double* d_om0_i = do_resp ? d_p0_i : nullptr;
  double* d_m1_r = do_resp ? ar.alloc<double>(nmu2) : nullptr;
  double* d_m1_i = do_resp ? ar.alloc<double>(nmu2) : nullptr;
  double* d_to_r = do_resp ? ar.alloc<double>(no_nmu) : nullptr;
  double* d_to_i = do_resp ? ar.alloc<double>(no_nmu) : nullptr;
  double* d_tv_r = do_resp ? ar.alloc<double>(nv_nmu) : nullptr;
  double* d_tv_i = do_resp ? ar.alloc<double>(nv_nmu) : nullptr;

  double* d_tmp_mo_r = ar.alloc<double>(static_cast<i64>(max_col) * nmu64);
  double* d_tmp_mo_i = ar.alloc<double>(static_cast<i64>(max_col) * nmu64);
  double* d_tmp_mo2_r = (need_mag && do_resp) ? ar.alloc<double>(static_cast<i64>(max_col) * nmu64) : nullptr;
  double* d_tmp_mo2_i = (need_mag && do_resp) ? ar.alloc<double>(static_cast<i64>(max_col) * nmu64) : nullptr;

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

  // d_gol holds (G^{o,L}_anti - dGo_pos), d_gvr holds (G^{v,R}_anti + dGv_pos); alias d_om1 onto d_gol (recomputing
  // cheap O(noc * nmu^2) d_gol into dead d_gvr before virtual block) -> 12*nmu^2 max (saves 2*nmu^2 ~400 MiB on Cr(CO)6).
  double* d_gol_r = (need_mag && do_resp) ? ar.alloc<double>(nmu2) : nullptr;
  double* d_gol_i = (need_mag && do_resp) ? ar.alloc<double>(nmu2) : nullptr;
  double* d_gvr_r = (need_mag && do_resp) ? ar.alloc<double>(nmu2) : nullptr;
  double* d_gvr_i = (need_mag && do_resp) ? ar.alloc<double>(nmu2) : nullptr;
  double* d_om1_r = d_gol_r;
  double* d_om1_i = d_gol_i;
  double* d_x1_r = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;
  double* d_x1_i = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;
  double* d_w1_r = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;
  double* d_w1_i = (need_mag && do_resp) ? ar.alloc<double>(nn) : nullptr;

  double* d_eo1_r = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_eo1_i = (need_mag && do_resp) ? ar.alloc<double>(noo) : nullptr;
  double* d_ev1_r = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
  double* d_ev1_i = (need_mag && do_resp) ? ar.alloc<double>(nvv) : nullptr;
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

    // 1) eo0 = exp(+z * ao), ev0 = exp(-z * av), Go = X_o^T diag(eo0) X_o, Gv = X_v^T diag(ev0) X_v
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

    parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
      const i64 i = idx % noc64;
      d_tmp_mo_r[idx] = d_xo[idx] * d_eo0_r[i];
      if (is_cplx) d_tmp_mo_i[idx] = d_xo[idx] * d_eo0_i[i];
    });
    v7_cgemm_split(dev, 'T', 'N', nmu, nmu, noc, 1.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, noc, d_xo, nullptr,
                   noc, 0.0, d_go_r, is_cplx ? d_go_i : nullptr, nmu, oz);
    symmetrize_cm(dev, nmu, d_go_r);
    if (is_cplx) symmetrize_cm(dev, nmu, d_go_i);

    parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
      const i64 a = idx % nv64;
      d_tmp_mo_r[idx] = d_xv[idx] * d_ev0_r[a];
      if (is_cplx) d_tmp_mo_i[idx] = d_xv[idx] * d_ev0_i[a];
    });
    v7_cgemm_split(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, nv, d_xv, nullptr, nv,
                   0.0, d_gv_r, is_cplx ? d_gv_i : nullptr, nmu, oz);
    symmetrize_cm(dev, nmu, d_gv_r);
    if (is_cplx) symmetrize_cm(dev, nmu, d_gv_i);

    // 2) P0 = Go o Gv, A0 = Theta P0, X0 = sym(A0 Theta^T)
    cplx_hadamard(dev, nmu2, d_go_r, is_cplx ? d_go_i : nullptr, d_gv_r, is_cplx ? d_gv_i : nullptr, d_p0_r,
                  is_cplx ? d_p0_i : nullptr);
    v7_cgemm_split(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, nullptr, naux, d_p0_r, is_cplx ? d_p0_i : nullptr, nmu,
                   0.0, d_a0_r, is_cplx ? d_a0_i : nullptr, naux, oz);
    v7_cgemm_split(dev, 'N', 'T', naux, naux, nmu, 1.0, d_a0_r, is_cplx ? d_a0_i : nullptr, naux, d_theta, nullptr,
                   naux, 0.0, d_x0_r, is_cplx ? d_x0_i : nullptr, naux, oz);
    symmetrize_cm(dev, naux, d_x0_r);
    if (is_cplx) symmetrize_cm(dev, naux, d_x0_i);

    // 3) Energies, W0 = -2 * cw * (V_hi X0 V_hi - V_lo X0 V_lo), m_v_hi, m_v_lo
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
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_hi, nullptr,
                     naux, 0.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz);
      if (d_m_v_hi) {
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

    // 4) d_dtheta += Re[2 * W0 @ A0], Omega0 = sym(Theta^T W0 Theta)
    const int oz_mag = need_mag ? nmr_mag_oz(dev, oz) : oz;
    if (d_dtheta) {
      v7_gemm(dev, 'N', 'N', naux, nmu, naux, +2.0, d_w0_r, naux, d_a0_r, naux, 1.0, d_dtheta, naux, oz_mag);
      if (is_cplx) {
        v7_gemm(dev, 'N', 'N', naux, nmu, naux, -2.0, d_w0_i, naux, d_a0_i, naux, 1.0, d_dtheta, naux, oz_mag);
      }
    }
    v7_cgemm_split(dev, 'N', 'N', naux, nmu, naux, 1.0, d_w0_r, is_cplx ? d_w0_i : nullptr, naux, d_theta, nullptr,
                   naux, 0.0, d_a0_r, is_cplx ? d_a0_i : nullptr, naux, oz_mag);
    v7_cgemm_split(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, nullptr, naux, d_a0_r, is_cplx ? d_a0_i : nullptr, naux,
                   0.0, d_om0_r, is_cplx ? d_om0_i : nullptr, nmu, oz_mag);
    symmetrize_cm(dev, nmu, d_om0_r);
    if (is_cplx) symmetrize_cm(dev, nmu, d_om0_i);

    // 5) Ground-state T_o = X_o (Omega0 o Gv), T_v = X_v (Omega0 o Go), Q0_o, Q0_v, P0_oo, P0_vv
    cplx_hadamard(dev, nmu2, d_om0_r, is_cplx ? d_om0_i : nullptr, d_gv_r, is_cplx ? d_gv_i : nullptr, d_m1_r,
                  is_cplx ? d_m1_i : nullptr);
    v7_cgemm_split(dev, 'N', 'N', noc, nmu, nmu, 1.0, d_xo, nullptr, noc, d_m1_r, is_cplx ? d_m1_i : nullptr, nmu,
                   0.0, d_to_r, is_cplx ? d_to_i : nullptr, noc, oz_mag);
    cplx_hadamard(dev, nmu2, d_om0_r, is_cplx ? d_om0_i : nullptr, d_go_r, is_cplx ? d_go_i : nullptr, d_m1_r,
                  is_cplx ? d_m1_i : nullptr);
    v7_cgemm_split(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nullptr, nv, d_m1_r, is_cplx ? d_m1_i : nullptr, nmu, 0.0,
                   d_tv_r, is_cplx ? d_tv_i : nullptr, nv, oz_mag);

    if (!is_cplx) {
      parallel_for(dev, no_nmu, [=] __device__(i64 idx) { d_q0_o[idx] += d_eo0_r[idx % noc64] * d_to_r[idx]; });
      parallel_for(dev, nv_nmu, [=] __device__(i64 idx) { d_q0_v[idx] += d_ev0_r[idx % nv64] * d_tv_r[idx]; });
    } else {
      parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
        const i64 i = idx % noc64;
        d_q0_o[idx] += d_eo0_r[i] * d_to_r[idx] - d_eo0_i[i] * d_to_i[idx];
      });
      parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        d_q0_v[idx] += d_ev0_r[a] * d_tv_r[idx] - d_ev0_i[a] * d_tv_i[idx];
      });
    }

    parallel_for(dev, noo, [=] __device__(i64 idx) {
      const Cplx d = cexp_dd1(d_ao[idx % noc64], d_ao[idx / noc64], beta_o);
      d_d1o_r[idx] = d.r;
      if (is_cplx) d_d1o_i[idx] = d.i;
    });
    parallel_for(dev, nvv, [=] __device__(i64 idx) {
      const Cplx d = cexp_dd1(d_av[idx % nv64], d_av[idx / nv64], beta_v);
      d_d1v_r[idx] = d.r;
      if (is_cplx) d_d1v_i[idx] = d.i;
    });

    v7_cgemm_split(dev, 'N', 'T', noc, noc, nmu, 1.0, d_to_r, is_cplx ? d_to_i : nullptr, noc, d_xo, nullptr, noc, 0.0,
                   d_q0o_r, is_cplx ? d_q0o_i : nullptr, noc, oz_mag);
    symmetrize_cm(dev, noc, d_q0o_r);
    if (is_cplx) symmetrize_cm(dev, noc, d_q0o_i);
    cplx_hadamard(dev, noo, d_d1o_r, is_cplx ? d_d1o_i : nullptr, d_q0o_r, is_cplx ? d_q0o_i : nullptr, d_dp0o_r,
                  is_cplx ? d_dp0o_i : nullptr);
    if (d_p0_oo) accum_sym_row(dev, noc, 1.0, d_dp0o_r, d_p0_oo);

    v7_cgemm_split(dev, 'N', 'T', nv, nv, nmu, 1.0, d_tv_r, is_cplx ? d_tv_i : nullptr, nv, d_xv, nullptr, nv, 0.0,
                   d_q0v_r, is_cplx ? d_q0v_i : nullptr, nv, oz_mag);
    symmetrize_cm(dev, nv, d_q0v_r);
    if (is_cplx) symmetrize_cm(dev, nv, d_q0v_i);
    cplx_hadamard(dev, nvv, d_d1v_r, is_cplx ? d_d1v_i : nullptr, d_q0v_r, is_cplx ? d_q0v_i : nullptr, d_dp0v_r,
                  is_cplx ? d_dp0v_i : nullptr);
    if (d_p0_vv) accum_sym_row(dev, nv, 1.0, d_dp0v_r, d_p0_vv);

    if (!need_mag) continue;

    // 6) First-order magnetic response per direction x = 0, 1, 2
    for (int x = 0; x < 3; ++x) {
      const double* lo_x = d_lo_act + x * no_nmu;
      const double* rv_x = d_rv + x * nv_nmu;
      const double* f1o = d_f1_oo_cm + x * noo;
      const double* f1v = d_f1_vv_cm + x * nvv;
      double* q1o_x = d_q1_o + x * no_nmu;
      double* q1v_x = d_q1_v + x * nv_nmu;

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

      auto build_gol = [&](double* dst_r, double* dst_i) {
        parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
          const i64 i = idx % noc64;
          d_tmp_mo_r[idx] = lo_x[idx] * d_eo0_r[i];
          if (is_cplx) d_tmp_mo_i[idx] = lo_x[idx] * d_eo0_i[i];
        });
        v7_cgemm_split(dev, 'T', 'N', nmu, nmu, noc, 2.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, noc, d_xo,
                       nullptr, noc, 0.0, dst_r, is_cplx ? dst_i : nullptr, nmu, oz_mag);
        if (noc > 1) {
          v7_cgemm_split(dev, 'N', 'N', noc, nmu, noc, 1.0, d_eo1_r, is_cplx ? d_eo1_i : nullptr, noc, d_xo, nullptr,
                         noc, 0.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, noc, oz_mag);
          v7_cgemm_split(dev, 'T', 'N', nmu, nmu, noc, -1.0, d_xo, nullptr, noc, d_tmp_mo_r,
                         is_cplx ? d_tmp_mo_i : nullptr, noc, 1.0, dst_r, is_cplx ? dst_i : nullptr, nmu, oz_mag);
        }
        antisymmetrize_cm(dev, nmu, dst_r);
        if (is_cplx) antisymmetrize_cm(dev, nmu, dst_i);
      };

      // d_gol = G^{o,L}_anti - dGo_pos = antisym(2 * L_o^T diag(eo0) X_o - X_o^T eo1 X_o)
      build_gol(d_gol_r, d_gol_i);

      // d_gvr = G^{v,R}_anti + dGv_pos = antisym(2 * R_v^T diag(ev0) X_v + X_v^T ev1 X_v)
      parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        d_tmp_mo_r[idx] = rv_x[idx] * d_ev0_r[a];
        if (is_cplx) d_tmp_mo_i[idx] = rv_x[idx] * d_ev0_i[a];
      });
      v7_cgemm_split(dev, 'T', 'N', nmu, nmu, nv, 2.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, nv, d_xv, nullptr,
                     nv, 0.0, d_gvr_r, is_cplx ? d_gvr_i : nullptr, nmu, oz_mag);
      if (nv > 1) {
        v7_cgemm_split(dev, 'N', 'N', nv, nmu, nv, 1.0, d_ev1_r, is_cplx ? d_ev1_i : nullptr, nv, d_xv, nullptr, nv,
                       0.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, nv, oz_mag);
        v7_cgemm_split(dev, 'T', 'N', nmu, nmu, nv, 1.0, d_xv, nullptr, nv, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr,
                       nv, 1.0, d_gvr_r, is_cplx ? d_gvr_i : nullptr, nmu, oz_mag);
      }
      antisymmetrize_cm(dev, nmu, d_gvr_r);
      if (is_cplx) antisymmetrize_cm(dev, nmu, d_gvr_i);

      // P1 = d_gol o Gv + Go o d_gvr  (stored in d_m1)
      if (!is_cplx) {
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          d_m1_r[idx] = d_gol_r[idx] * d_gv_r[idx] + d_go_r[idx] * d_gvr_r[idx];
        });
      } else {
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          const Cplx p = cadd(cmul({d_gol_r[idx], d_gol_i[idx]}, {d_gv_r[idx], d_gv_i[idx]}),
                              cmul({d_go_r[idx], d_go_i[idx]}, {d_gvr_r[idx], d_gvr_i[idx]}));
          d_m1_r[idx] = p.r;
          d_m1_i[idx] = p.i;
        });
      }

      // X1 = antisym(Theta P1 Theta^T), W1 = -2*cw*(V_hi X1 V_hi - V_lo X1 V_lo), Omega1 = antisym(Theta^T W1 Theta)
      // Note d_om1 aliases d_gol (which is rebuilt cheaply into dead d_gvr right before the virtual block).
      v7_cgemm_split(dev, 'N', 'N', naux, nmu, nmu, 1.0, d_theta, nullptr, naux, d_m1_r, is_cplx ? d_m1_i : nullptr,
                     nmu, 0.0, d_a0_r, is_cplx ? d_a0_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'N', 'T', naux, naux, nmu, 1.0, d_a0_r, is_cplx ? d_a0_i : nullptr, naux, d_theta, nullptr,
                     naux, 0.0, d_x1_r, is_cplx ? d_x1_i : nullptr, naux, oz_mag);
      antisymmetrize_cm(dev, naux, d_x1_r);
      if (is_cplx) antisymmetrize_cm(dev, naux, d_x1_i);

      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_hi, nullptr, naux, d_x1_r, is_cplx ? d_x1_i : nullptr,
                     naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_hi, nullptr,
                     naux, 0.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, 1.0, d_v_lo, nullptr, naux, d_x1_r, is_cplx ? d_x1_i : nullptr,
                     naux, 0.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'N', 'N', naux, naux, naux, -1.0, d_t1_r, is_cplx ? d_t1_i : nullptr, naux, d_v_lo, nullptr,
                     naux, 1.0, d_t2_r, is_cplx ? d_t2_i : nullptr, naux, oz_mag);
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
      v7_cgemm_split(dev, 'N', 'N', naux, nmu, naux, 1.0, d_w1_r, is_cplx ? d_w1_i : nullptr, naux, d_theta, nullptr,
                     naux, 0.0, d_a0_r, is_cplx ? d_a0_i : nullptr, naux, oz_mag);
      v7_cgemm_split(dev, 'T', 'N', nmu, nmu, naux, 1.0, d_theta, nullptr, naux, d_a0_r, is_cplx ? d_a0_i : nullptr,
                     naux, 0.0, d_om1_r, is_cplx ? d_om1_i : nullptr, nmu, oz_mag);
      antisymmetrize_cm(dev, nmu, d_om1_r);
      if (is_cplx) antisymmetrize_cm(dev, nmu, d_om1_i);

      // --- Occupied block: M1_o = Omega1 o Gv + Omega0 o d_gvr ---
      if (!is_cplx) {
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          d_m1_r[idx] = d_om1_r[idx] * d_gv_r[idx] + d_om0_r[idx] * d_gvr_r[idx];
        });
      } else {
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          const Cplx m = cadd(cmul({d_om1_r[idx], d_om1_i[idx]}, {d_gv_r[idx], d_gv_i[idx]}),
                              cmul({d_om0_r[idx], d_om0_i[idx]}, {d_gvr_r[idx], d_gvr_i[idx]}));
          d_m1_r[idx] = m.r;
          d_m1_i[idx] = m.i;
        });
      }
      v7_cgemm_split(dev, 'N', 'N', noc, nmu, nmu, 1.0, d_xo, nullptr, noc, d_m1_r, is_cplx ? d_m1_i : nullptr, nmu,
                     0.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, noc, oz_mag);
      cplx_hadamard(dev, nmu2, d_om0_r, is_cplx ? d_om0_i : nullptr, d_gv_r, is_cplx ? d_gv_i : nullptr, d_m1_r,
                    is_cplx ? d_m1_i : nullptr);
      v7_cgemm_split(dev, 'N', 'N', noc, nmu, nmu, 1.0, lo_x, nullptr, noc, d_m1_r, is_cplx ? d_m1_i : nullptr, nmu,
                     0.0, d_tmp_mo2_r, is_cplx ? d_tmp_mo2_i : nullptr, noc, oz_mag);
      if (!is_cplx) {
        parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
          q1o_x[idx] += d_eo0_r[idx % noc64] * (d_tmp_mo_r[idx] + d_tmp_mo2_r[idx]);
        });
      } else {
        parallel_for(dev, no_nmu, [=] __device__(i64 idx) {
          const i64 i = idx % noc64;
          const double sr = d_tmp_mo_r[idx] + d_tmp_mo2_r[idx];
          const double si = d_tmp_mo_i[idx] + d_tmp_mo2_i[idx];
          q1o_x[idx] += d_eo0_r[i] * sr - d_eo0_i[i] * si;
        });
      }
      if (noc > 1) {
        v7_gemm(dev, 'N', 'N', noc, nmu, noc, +1.0, d_eo1_r, noc, d_to_r, noc, 1.0, q1o_x, noc, oz_mag);
        if (is_cplx) v7_gemm(dev, 'N', 'N', noc, nmu, noc, -1.0, d_eo1_i, noc, d_to_i, noc, 1.0, q1o_x, noc, oz_mag);
      }
      if (d_p1_oo && noc > 1) {
        v7_cgemm_split(dev, 'N', 'T', noc, noc, nmu, +1.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, noc, d_xo,
                       nullptr, noc, 0.0, d_q1o_r, is_cplx ? d_q1o_i : nullptr, noc, oz_mag);
        v7_cgemm_split(dev, 'N', 'T', noc, noc, nmu, +1.0, lo_x, nullptr, noc, d_to_r, is_cplx ? d_to_i : nullptr, noc,
                       1.0, d_q1o_r, is_cplx ? d_q1o_i : nullptr, noc, oz_mag);
        v7_cgemm_split(dev, 'N', 'T', noc, noc, nmu, -1.0, d_to_r, is_cplx ? d_to_i : nullptr, noc, lo_x, nullptr, noc,
                       1.0, d_q1o_r, is_cplx ? d_q1o_i : nullptr, noc, oz_mag);
        antisymmetrize_cm(dev, noc, d_q1o_r);
        if (is_cplx) antisymmetrize_cm(dev, noc, d_q1o_i);
        exp_frechet_deriv1_accum_row(dev, noc, beta_o, is_cplx, h_ao.data(), d_ao, f1o, d_q0o_r, d_q0o_i, d_q1o_r,
                                     d_q1o_i, d_d1o_r, d_d1o_i, d_eo1_r, d_eo1_i, d_dp0o_r, d_dp0o_i, d_dp1o_r,
                                     d_dp1o_i, d_numo_r, d_numo_i, d_p1_oo + x * noo, oz_mag);
      }

      // --- Virtual block: rebuild cheap O(noc*nmu^2) d_gol into dead d_gvr, then M1_v = Omega1 o Go + Omega0 o d_gol ---
      build_gol(d_gvr_r, d_gvr_i);
      if (!is_cplx) {
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          d_m1_r[idx] = d_om1_r[idx] * d_go_r[idx] + d_om0_r[idx] * d_gvr_r[idx];
        });
      } else {
        parallel_for(dev, nmu2, [=] __device__(i64 idx) {
          const Cplx m = cadd(cmul({d_om1_r[idx], d_om1_i[idx]}, {d_go_r[idx], d_go_i[idx]}),
                              cmul({d_om0_r[idx], d_om0_i[idx]}, {d_gvr_r[idx], d_gvr_i[idx]}));
          d_m1_r[idx] = m.r;
          d_m1_i[idx] = m.i;
        });
      }
      v7_cgemm_split(dev, 'N', 'N', nv, nmu, nmu, 1.0, d_xv, nullptr, nv, d_m1_r, is_cplx ? d_m1_i : nullptr, nmu, 0.0,
                     d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, nv, oz_mag);
      cplx_hadamard(dev, nmu2, d_om0_r, is_cplx ? d_om0_i : nullptr, d_go_r, is_cplx ? d_go_i : nullptr, d_m1_r,
                    is_cplx ? d_m1_i : nullptr);
      v7_cgemm_split(dev, 'N', 'N', nv, nmu, nmu, 1.0, rv_x, nullptr, nv, d_m1_r, is_cplx ? d_m1_i : nullptr, nmu,
                     0.0, d_tmp_mo2_r, is_cplx ? d_tmp_mo2_i : nullptr, nv, oz_mag);
      if (!is_cplx) {
        parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
          q1v_x[idx] += d_ev0_r[idx % nv64] * (d_tmp_mo_r[idx] + d_tmp_mo2_r[idx]);
        });
      } else {
        parallel_for(dev, nv_nmu, [=] __device__(i64 idx) {
          const i64 a = idx % nv64;
          const double sr = d_tmp_mo_r[idx] + d_tmp_mo2_r[idx];
          const double si = d_tmp_mo_i[idx] + d_tmp_mo2_i[idx];
          q1v_x[idx] += d_ev0_r[a] * sr - d_ev0_i[a] * si;
        });
      }
      if (nv > 1) {
        v7_gemm(dev, 'N', 'N', nv, nmu, nv, -1.0, d_ev1_r, nv, d_tv_r, nv, 1.0, q1v_x, nv, oz_mag);
        if (is_cplx) v7_gemm(dev, 'N', 'N', nv, nmu, nv, +1.0, d_ev1_i, nv, d_tv_i, nv, 1.0, q1v_x, nv, oz_mag);
      }
      if (d_p1_vv && nv > 1) {
        v7_cgemm_split(dev, 'N', 'T', nv, nv, nmu, -1.0, d_tmp_mo_r, is_cplx ? d_tmp_mo_i : nullptr, nv, d_xv, nullptr,
                       nv, 0.0, d_q1v_r, is_cplx ? d_q1v_i : nullptr, nv, oz_mag);
        v7_cgemm_split(dev, 'N', 'T', nv, nv, nmu, +1.0, d_tv_r, is_cplx ? d_tv_i : nullptr, nv, rv_x, nullptr, nv, 1.0,
                       d_q1v_r, is_cplx ? d_q1v_i : nullptr, nv, oz_mag);
        v7_cgemm_split(dev, 'N', 'T', nv, nv, nmu, -1.0, rv_x, nullptr, nv, d_tv_r, is_cplx ? d_tv_i : nullptr, nv, 1.0,
                       d_q1v_r, is_cplx ? d_q1v_i : nullptr, nv, oz_mag);
        antisymmetrize_cm(dev, nv, d_q1v_r);
        if (is_cplx) antisymmetrize_cm(dev, nv, d_q1v_i);
        exp_frechet_deriv1_accum_row(dev, nv, beta_v, is_cplx, h_av.data(), d_av, f1v, d_q0v_r, d_q0v_i, d_q1v_r,
                                     d_q1v_i, d_d1v_r, d_d1v_i, d_ev1_r, d_ev1_i, d_dp0v_r, d_dp0v_i, d_dp1v_r,
                                     d_dp1v_i, d_numv_r, d_numv_i, d_p1_vv + x * nvv, oz_mag);
      }
    }
  }
}

}  // namespace v7_nmr_detail

void thc_v7_response_rks(const GtoDf& df_j, const GtoThc& thc_j, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eo_act, const double* ev, const double* c1_full,
                         const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                         const double* omegas, const double* weights, int nomega, const V7NmrOpts& opts,
                         const int* thc_owner, const double* thc_vol, int natm, const double* atoms, const int* ao_atom,
                         double* p0_oo, double* p0_vv, double* l0_ai, double* l0_ic, double* x_oo_act, double* y_ov,
                         double* y_vv, double* p1_oo, double* p1_vv, double* l1_ai, double* l1_ic, double* m_v_lo,
                         double* m_v_hi, double* m_k_aux, double* l_j_aux, double* grad_df_ao, double* grad_df_aux,
                         double* grad_thc_atoms, double* out_e, double* out_e_omega, double* out_de_dw) {
  LDFT_REQUIRE(ncore >= 0 && ncore <= nocc_full, "thc_v7_response_rks: invalid ncore " << ncore);
  LDFT_REQUIRE(opts.fxc_mode >= kDysonDrpa && opts.fxc_mode <= kDysonIsoPggUegCs1,
               "thc_v7_response_rks: invalid fxc_mode " << opts.fxc_mode);
  LDFT_REQUIRE(opts.ralda_mode >= 0 && opts.ralda_mode <= 2,
               "thc_v7_response_rks: invalid ralda_mode " << opts.ralda_mode);
  LDFT_REQUIRE(thc_j.nao() == df_j.nao() && thc_j.naux_lr() == df_j.naux(),
               "thc_v7_response_rks: thc_j must match df_j nao and naux");

  const int noc = nocc_full - ncore;
  const int nv = nvirt;
  const int nao = df_j.nao();
  const int naux = df_j.naux();
  const int naux_raw = df_j.naux_raw();
  const int nmu = thc_j.nmu();
  const i64 naux64 = naux, nmu64 = nmu, noc64 = noc, nv64 = nv, nocc64 = nocc_full;
  const i64 nn = naux64 * naux64;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const i64 n_ai = nv64 * nocc64;
  const i64 n_ic = noc64 * static_cast<i64>(ncore);

  if (p0_oo && noo > 0) std::memset(p0_oo, 0, static_cast<std::size_t>(noo) * sizeof(double));
  if (p0_vv && nvv > 0) std::memset(p0_vv, 0, static_cast<std::size_t>(nvv) * sizeof(double));
  if (l0_ai && n_ai > 0) std::memset(l0_ai, 0, static_cast<std::size_t>(n_ai) * sizeof(double));
  if (l0_ic && n_ic > 0) std::memset(l0_ic, 0, static_cast<std::size_t>(n_ic) * sizeof(double));
  if (x_oo_act && noo > 0) std::memset(x_oo_act, 0, static_cast<std::size_t>(noo) * sizeof(double));
  if (y_ov && n_ai > 0) std::memset(y_ov, 0, static_cast<std::size_t>(n_ai) * sizeof(double));
  if (y_vv && nvv > 0) std::memset(y_vv, 0, static_cast<std::size_t>(nvv) * sizeof(double));
  if (opts.need_mag) {
    if (p1_oo && noo > 0) std::memset(p1_oo, 0, static_cast<std::size_t>(3 * noo) * sizeof(double));
    if (p1_vv && nvv > 0) std::memset(p1_vv, 0, static_cast<std::size_t>(3 * nvv) * sizeof(double));
    if (l1_ai && n_ai > 0) std::memset(l1_ai, 0, static_cast<std::size_t>(3 * n_ai) * sizeof(double));
    if (l1_ic && n_ic > 0) std::memset(l1_ic, 0, static_cast<std::size_t>(3 * n_ic) * sizeof(double));
  }
  if (m_v_lo && nn > 0) std::memset(m_v_lo, 0, static_cast<std::size_t>(nn) * sizeof(double));
  if (m_v_hi && nn > 0) std::memset(m_v_hi, 0, static_cast<std::size_t>(nn) * sizeof(double));
  if (m_k_aux && nn > 0) std::memset(m_k_aux, 0, static_cast<std::size_t>(nn) * sizeof(double));
  if (l_j_aux && nn > 0) std::memset(l_j_aux, 0, static_cast<std::size_t>(nn) * sizeof(double));
  if (grad_df_ao && nao > 0) std::memset(grad_df_ao, 0, static_cast<std::size_t>(3 * nao) * sizeof(double));
  if (grad_df_aux && naux_raw > 0) std::memset(grad_df_aux, 0, static_cast<std::size_t>(3 * naux_raw) * sizeof(double));
  if (grad_thc_atoms && natm > 0) std::memset(grad_thc_atoms, 0, static_cast<std::size_t>(3 * natm) * sizeof(double));
  if (out_e) {
    out_e[0] = out_e[1] = out_e[2] = out_e[3] = 0.0;
  }
  if (out_e_omega && nomega > 0) std::memset(out_e_omega, 0, static_cast<std::size_t>(nomega) * sizeof(double));
  if (out_de_dw && nomega > 0) std::memset(out_de_dw, 0, static_cast<std::size_t>(nomega) * sizeof(double));

  if (noc <= 0 || nv <= 0 || naux <= 0 || nmu <= 0) return;

  const bool do_dyson = opts.include_dyson && (nomega > 0) && (opts.omega_lo > 0.0);
  const bool do_mros_ring_diff =
      opts.include_mros && (nomega > 0) && (opts.mr_mode == kMrRingDiff) && (opts.omega_hi > opts.omega_lo);
  const bool do_mros_log_rpa =
      opts.include_mros && (nomega > 0) && (opts.mr_mode == kMrLogRpa) && (opts.omega_hi > opts.omega_lo);
  LDFT_REQUIRE(opts.mr_eta == 0.0 || (std::abs(opts.mr_eta) < 9.0 / 32.0 && do_mros_log_rpa &&
                                      std::isfinite(opts.sigma2) && opts.c_mr_os != 0.0),
               "mr_eta requires |eta| < 9/32 and active Log-RPA with finite positive beta");
  if (do_mros_log_rpa) {
    LDFT_REQUIRE(opts.sigma2 > 0.0, "gto_v7_nmr: kMrLogRpa requires mr_beta (opts.sigma2) > 0, got " << opts.sigma2);
  }
  const bool do_mros_laplace = !do_mros_ring_diff && !do_mros_log_rpa && opts.include_mros &&
                               (opts.omega_hi > opts.omega_lo) && (opts.sigma2 > 0.0);
  const bool do_mros_ring = !do_mros_ring_diff && !do_mros_log_rpa && opts.include_mros && (nomega > 0) &&
                            (opts.omega_hi > opts.omega_lo) && (opts.sigma2 < 0.0);
  if (!do_dyson && !do_mros_laplace && !do_mros_ring && !do_mros_ring_diff && !do_mros_log_rpa) return;

  if (opts.need_mag) {
    LDFT_REQUIRE(thc_j.has_mag(), "thc_v7_response_rks: need_mag=true requires GtoThc built with build_mag=true");
    LDFT_REQUIRE(c1_full != nullptr && f1_oo_act != nullptr && f1_vv != nullptr,
                 "thc_v7_response_rks: c1_full, f1_oo_act, and f1_vv are required when need_mag=true");
  }
  if (do_dyson && opts.fxc_mode != kDysonDrpa) {
    LDFT_REQUIRE(co_full != nullptr && points != nullptr && npoints > 0,
                 "thc_v7_response_rks: co_full and Becke grid points are required for Dyson F_xc");
  }
  const bool need_grad_df = (grad_df_ao != nullptr && grad_df_aux != nullptr);
  const bool need_grad_thc = (grad_thc_atoms != nullptr);
  const bool need_dtheta = (l_j_aux != nullptr) || need_grad_df || need_grad_thc;

  Device& dev = const_cast<GtoDf&>(df_j).device();
  const double* d_theta = thc_j.d_theta_lr();
  const int oz = opts.ozaki_slices;
  // As above. The orbital collocations and their response weights: at most 8 (nocc + noc + nv) nmu; the space-time
  // stages: about 8 nmu^2 (12 with the difference kernel), plus margin for the Ozaki products.
  const i64 want = 8 * (nocc64 + noc64 + nv64) * nmu64 + naux64 * nmu64 + 14 * nmu64 * nmu64 + 22 * nn;
  const PostScfArenaGuard guard(df_j, static_cast<std::size_t>(want) * sizeof(double) + (1ULL << 30));
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();

  double* d_co_full = ar.alloc<double>(static_cast<i64>(nao) * nocc_full);
  double* d_cv = ar.alloc<double>(static_cast<i64>(nao) * nv);
  double* d_eo = ar.alloc<double>(noc);
  double* d_ev = ar.alloc<double>(nv);
  dev.upload(d_co_full, co_full, static_cast<std::size_t>(nao) * nocc_full * sizeof(double));
  dev.upload(d_cv, cv, static_cast<std::size_t>(nao) * nv * sizeof(double));
  dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc) * sizeof(double));
  dev.upload(d_ev, ev, static_cast<std::size_t>(nv) * sizeof(double));
  const double* d_co_act = d_co_full + static_cast<i64>(ncore) * nao;

  // MO collocations X_o_full, X_o (act), X_core, X_v (strictly O(N^2) VRAM)
  double* d_xo_full = ar.alloc<double>(nocc64 * nmu64);
  double* d_xo = ar.alloc<double>(noc64 * nmu64);
  double* d_x_core = (ncore > 0) ? ar.alloc<double>(static_cast<i64>(ncore) * nmu64) : nullptr;
  double* d_xv = ar.alloc<double>(nv64 * nmu64);
  thc_j.eval_mo(d_co_full, nocc_full, d_xo_full);
  thc_j.eval_mo(d_co_act, noc, d_xo);
  if (ncore > 0) thc_j.eval_mo(d_co_full, ncore, d_x_core);
  thc_j.eval_mo(d_cv, nv, d_xv);

  // Magnetic MO collocations (Theorem 3) & C-order -> col-major F1
  double* d_ro_full = opts.need_mag ? ar.alloc<double>(3 * nocc64 * nmu64) : nullptr;
  double* d_lo_act = opts.need_mag ? ar.alloc<double>(3 * noc64 * nmu64) : nullptr;
  double* d_lo_core = (opts.need_mag && ncore > 0) ? ar.alloc<double>(3 * static_cast<i64>(ncore) * nmu64) : nullptr;
  double* d_rv = opts.need_mag ? ar.alloc<double>(3 * nv64 * nmu64) : nullptr;
  double* d_f1_oo_cm = opts.need_mag ? ar.alloc<double>(3 * noo) : nullptr;
  double* d_f1_vv_cm = opts.need_mag ? ar.alloc<double>(3 * nvv) : nullptr;

  if (opts.need_mag) {
    ArenaScope sc_m(ar);
    const i64 n_of = nocc64 * nmu64;
    const i64 n_ac = noc64 * nmu64;
    const i64 n_co = static_cast<i64>(ncore) * nmu64;
    const i64 n_vn = nv64 * nmu64;
    double* d_lo_full = ar.alloc<double>(3 * n_of);
    double* d_c1_buf = ar.alloc<double>(static_cast<i64>(nao) * nao);
    double* d_x1_o = ar.alloc<double>(n_of);
    double* d_x1_v = ar.alloc<double>(n_vn);
    thc_j.eval_mo_mag(d_co_full, nocc_full, d_lo_full);
    thc_j.eval_mo_mag(d_cv, nv, d_rv);
    parallel_for(dev, 3 * n_vn, [=] __device__(i64 idx) { d_rv[idx] = -d_rv[idx]; });
    for (int d = 0; d < 3; ++d) {
      dev.upload(d_c1_buf, c1_full + static_cast<std::size_t>(d) * nao * nao,
                 static_cast<std::size_t>(nao) * nao * sizeof(double));
      thc_j.eval_mo(d_c1_buf, nocc_full, d_x1_o);
      thc_j.eval_mo(d_c1_buf + static_cast<i64>(nocc_full) * nao, nv, d_x1_v);
      double* lof = d_lo_full + d * n_of;
      double* rof = d_ro_full + d * n_of;
      double* rvd = d_rv + d * n_vn;
      parallel_for(dev, n_of, [=] __device__(i64 idx) {
        const double v = lof[idx] - d_x1_o[idx];
        lof[idx] = v;
        rof[idx] = -v;
      });
      parallel_for(dev, n_vn, [=] __device__(i64 idx) { rvd[idx] += d_x1_v[idx]; });

      double* loa = d_lo_act + d * n_ac;
      parallel_for(dev, n_ac, [=] __device__(i64 idx) {
        const i64 i = idx % noc64;
        const i64 g = idx / noc64;
        loa[idx] = lof[(ncore + i) + nocc64 * g];
      });
      if (ncore > 0) {
        double* loc = d_lo_core + d * n_co;
        const i64 nc64 = ncore;
        parallel_for(dev, n_co, [=] __device__(i64 idx) {
          const i64 c = idx % nc64;
          const i64 g = idx / nc64;
          loc[idx] = lof[c + nocc64 * g];
        });
      }
    }

    double* d_f1o_row = ar.alloc<double>(3 * noo);
    double* d_f1v_row = ar.alloc<double>(3 * nvv);
    dev.upload(d_f1o_row, f1_oo_act, static_cast<std::size_t>(3 * noo) * sizeof(double));
    dev.upload(d_f1v_row, f1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
    parallel_for(dev, 3 * noo, [=] __device__(i64 idx) {
      const i64 x = idx / noo;
      const i64 j = idx % noo;
      const i64 r = j % noc64;
      const i64 c = j / noc64;
      d_f1_oo_cm[idx] = d_f1o_row[x * noo + r * noc64 + c];
    });
    parallel_for(dev, 3 * nvv, [=] __device__(i64 idx) {
      const i64 x = idx / nvv;
      const i64 j = idx % nvv;
      const i64 r = j % nv64;
      const i64 c = j / nv64;
      d_f1_vv_cm[idx] = d_f1v_row[x * nvv + r * nv64 + c];
    });
  }

  double* d_v_lo = ar.alloc<double>(nn);
  build_v7_v_aux(dev, df_j, opts.omega_lo, d_v_lo);
  double* d_v_hi = nullptr;
  if (do_mros_laplace || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
    d_v_hi = ar.alloc<double>(nn);
    build_v7_v_aux(dev, df_j, opts.omega_hi, d_v_hi);
  }

  double* d_p0_oo = (p0_oo != nullptr) ? ar.alloc_zero<double>(noo) : nullptr;
  double* d_p0_vv = (p0_vv != nullptr) ? ar.alloc_zero<double>(nvv) : nullptr;
  double* d_q0_o = ar.alloc_zero<double>(noc64 * nmu64);
  double* d_q0_v = ar.alloc_zero<double>(nv64 * nmu64);
  double* d_p1_oo = (opts.need_mag && p1_oo != nullptr) ? ar.alloc_zero<double>(3 * noo) : nullptr;
  double* d_p1_vv = (opts.need_mag && p1_vv != nullptr) ? ar.alloc_zero<double>(3 * nvv) : nullptr;
  double* d_q1_o = opts.need_mag ? ar.alloc_zero<double>(3 * noc64 * nmu64) : nullptr;
  double* d_q1_v = opts.need_mag ? ar.alloc_zero<double>(3 * nv64 * nmu64) : nullptr;
  double* d_dtheta = need_dtheta ? ar.alloc_zero<double>(naux64 * nmu64) : nullptr;
  double* d_m_v_lo = m_v_lo ? ar.alloc_zero<double>(nn) : nullptr;
  double* d_m_v_hi = m_v_hi ? ar.alloc_zero<double>(nn) : nullptr;
  double* d_m_k_aux = m_k_aux ? ar.alloc_zero<double>(nn) : nullptr;

  double ec_dyson = 0.0, ec_os_hi = 0.0, ec_os_lo = 0.0, ec_mr_ring_tot = 0.0, ec_mr_ring_ss = 0.0;

  if (do_dyson || do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
    if (!opts.need_mag && noc <= 4) {
      v7_nmr_detail::run_thc_part_a_direct_grad(dev, df_j, d_co_full, nocc_full, points, npoints, naux, nmu, noc, nv,
                                                d_theta, d_xo, d_xv, d_eo, d_ev, omegas, weights, nomega, opts,
                                                do_dyson, do_mros_ring, do_mros_ring_diff, do_mros_log_rpa, d_v_lo,
                                                d_v_hi, d_p0_oo, d_p0_vv, d_q0_o, d_q0_v, d_dtheta, d_m_v_lo, d_m_v_hi,
                                                d_m_k_aux, ec_dyson, ec_mr_ring_tot, ec_mr_ring_ss, out_e_omega,
                                                out_de_dw);
    } else {
      v7_nmr_detail::run_thc_part_a_spacetime(dev, df_j, d_co_full, nocc_full, points, npoints, naux, nmu, noc, nv,
                                              eo_act, ev, d_theta, d_xo, d_xv, d_lo_act, d_rv, d_f1_oo_cm, d_f1_vv_cm,
                                              omegas, weights, nomega, opts, do_dyson, do_mros_ring,
                                              do_mros_ring_diff, do_mros_log_rpa, d_v_lo, d_v_hi, d_p0_oo, d_p0_vv,
                                              d_q0_o, d_q0_v, d_p1_oo, d_p1_vv, d_q1_o, d_q1_v, d_dtheta, d_m_v_lo,
                                              d_m_v_hi, d_m_k_aux, ec_dyson, ec_mr_ring_tot, ec_mr_ring_ss, out_e_omega,
                                              out_de_dw);
    }
  }

  if (do_mros_laplace) {
    v7_nmr_detail::run_thc_part_b_mros(dev, naux, nmu, noc, nv, eo_act, ev, d_theta, d_xo, d_xv, d_lo_act, d_rv,
                                       d_f1_oo_cm, d_f1_vv_cm, d_v_lo, d_v_hi, opts, d_p0_oo, d_p0_vv, d_q0_o, d_q0_v,
                                       d_p1_oo, d_p1_vv, d_q1_o, d_q1_v, d_dtheta, d_m_v_lo, d_m_v_hi, ec_os_hi,
                                       ec_os_lo);
  }

  // Assemble MO Lagrangian blocks directly in C-order (zero Gamma / B_{P,ia} materialized!)
  {
    ArenaScope sc_out(ar);
    if (l0_ai) {
      double* d_l0_ai = ar.alloc<double>(n_ai);
      v7_nmr_detail::v7_gemm(dev, 'N', 'T', nocc_full, nv, nmu, -1.0, d_xo_full, nocc_full, d_q0_v, nv, 0.0, d_l0_ai,
                             nocc_full, oz);
      v7_nmr_detail::v7_gemm(dev, 'N', 'T', noc, nv, nmu, +1.0, d_q0_o, noc, d_xv, nv, 1.0, d_l0_ai + ncore, nocc_full,
                             oz);
      dev.download(l0_ai, d_l0_ai, static_cast<std::size_t>(n_ai) * sizeof(double));
    }
    if (l0_ic && ncore > 0) {
      double* d_l0_ic = ar.alloc<double>(n_ic);
      v7_nmr_detail::v7_gemm(dev, 'N', 'T', ncore, noc, nmu, -1.0, d_x_core, ncore, d_q0_o, noc, 0.0, d_l0_ic, ncore,
                             oz);
      dev.download(l0_ic, d_l0_ic, static_cast<std::size_t>(n_ic) * sizeof(double));
    }
    if (x_oo_act) {
      double* d_xoo = ar.alloc<double>(noo);
      v7_nmr_detail::v7_gemm(dev, 'N', 'T', noc, noc, nmu, 1.0, d_q0_o, noc, d_xo, noc, 0.0, d_xoo, noc, oz);
      dev.download(x_oo_act, d_xoo, static_cast<std::size_t>(noo) * sizeof(double));
    }
    if (y_ov) {
      double* d_yov = ar.alloc<double>(n_ai);
      v7_nmr_detail::v7_gemm(dev, 'N', 'T', nv, nocc_full, nmu, 1.0, d_q0_v, nv, d_xo_full, nocc_full, 0.0, d_yov, nv,
                             oz);
      dev.download(y_ov, d_yov, static_cast<std::size_t>(n_ai) * sizeof(double));
    }
    if (y_vv) {
      double* d_yvv = ar.alloc<double>(nvv);
      v7_nmr_detail::v7_gemm(dev, 'N', 'T', nv, nv, nmu, 1.0, d_q0_v, nv, d_xv, nv, 0.0, d_yvv, nv, oz);
      dev.download(y_vv, d_yvv, static_cast<std::size_t>(nvv) * sizeof(double));
    }

    if (opts.need_mag) {
      if (l1_ai) {
        double* d_l1_ai = ar.alloc<double>(n_ai);
        for (int x = 0; x < 3; ++x) {
          const double* q1vx = d_q1_v + x * nv64 * nmu64;
          const double* q1ox = d_q1_o + x * noc64 * nmu64;
          const double* rofx = d_ro_full + x * nocc64 * nmu64;
          const double* rvx = d_rv + x * nv64 * nmu64;
          v7_nmr_detail::v7_gemm(dev, 'N', 'T', nocc_full, nv, nmu, +1.0, d_xo_full, nocc_full, q1vx, nv, 0.0, d_l1_ai,
                                 nocc_full, oz);
          v7_nmr_detail::v7_gemm(dev, 'N', 'T', nocc_full, nv, nmu, -1.0, rofx, nocc_full, d_q0_v, nv, 1.0, d_l1_ai,
                                 nocc_full, oz);
          v7_nmr_detail::v7_gemm(dev, 'N', 'T', noc, nv, nmu, -1.0, q1ox, noc, d_xv, nv, 1.0, d_l1_ai + ncore,
                                 nocc_full, oz);
          v7_nmr_detail::v7_gemm(dev, 'N', 'T', noc, nv, nmu, -1.0, d_q0_o, noc, rvx, nv, 1.0, d_l1_ai + ncore,
                                 nocc_full, oz);
          dev.download(l1_ai + x * n_ai, d_l1_ai, static_cast<std::size_t>(n_ai) * sizeof(double));
        }
      }
      if (l1_ic && ncore > 0) {
        double* d_l1_ic = ar.alloc<double>(n_ic);
        for (int x = 0; x < 3; ++x) {
          const double* q1ox = d_q1_o + x * noc64 * nmu64;
          const double* locx = d_lo_core + x * static_cast<i64>(ncore) * nmu64;
          v7_nmr_detail::v7_gemm(dev, 'N', 'T', ncore, noc, nmu, -1.0, d_x_core, ncore, q1ox, noc, 0.0, d_l1_ic, ncore,
                                 oz);
          v7_nmr_detail::v7_gemm(dev, 'N', 'T', ncore, noc, nmu, +1.0, locx, ncore, d_q0_o, noc, 1.0, d_l1_ic, ncore,
                                 oz);
          dev.download(l1_ic + x * n_ic, d_l1_ic, static_cast<std::size_t>(n_ic) * sizeof(double));
        }
      }
    }
  }

  // Smooth C^inf THC pullback into DF 3c+2c integral derivatives & THC collocation/grid atomic forces
  if (need_dtheta) {
    ArenaScope sc_pb(ar);
    double* d_lj = ar.alloc<double>(nn);
    v7_nmr_detail::v7_gemm(dev, 'N', 'T', naux, naux, nmu, 1.0, d_dtheta, naux, d_theta, naux, 0.0, d_lj, naux, oz);
    v7_nmr_detail::symmetrize_cm(dev, naux, d_lj);
    if (l_j_aux) dev.download(l_j_aux, d_lj, static_cast<std::size_t>(nn) * sizeof(double));

    if (need_grad_df || need_grad_thc) {
      double* d_e_bar = need_grad_df ? ar.alloc<double>(naux64 * nmu64) : nullptr;
      double* d_x_bar = need_grad_thc ? ar.alloc<double>(static_cast<i64>(nao) * nmu64) : nullptr;
      thc_j.grad_pullback_theta(d_dtheta, d_e_bar, d_x_bar);

      if (need_grad_df) {
        ArenaScope sc_df(ar);
        double* d_hao = ar.alloc<double>(3LL * nao);
        double* d_haux = ar.alloc<double>(3LL * naux_raw);
        const_cast<GtoDf&>(df_j).grad_corr_thc(thc_j.d_x_ao(), nmu, d_e_bar, d_lj, d_hao, d_haux);
        dev.download(grad_df_ao, d_hao, static_cast<std::size_t>(3LL * nao) * sizeof(double));
        dev.download(grad_df_aux, d_haux, static_cast<std::size_t>(3LL * naux_raw) * sizeof(double));
      }
      if (need_grad_thc) {
        // Add explicit MO collocation derivative dE/dX_ao = 2 * (C_o_act @ Q0_o + C_v @ Q0_v)
        v7_nmr_detail::v7_gemm(dev, 'N', 'N', nao, nmu, noc, 2.0, d_co_act, nao, d_q0_o, noc, 1.0, d_x_bar, nao, oz);
        v7_nmr_detail::v7_gemm(dev, 'N', 'N', nao, nmu, nv, 2.0, d_cv, nao, d_q0_v, nv, 1.0, d_x_bar, nao, oz);
        eval_thc_x_grad_atoms(df_j, thc_j, d_x_bar, thc_owner, thc_vol, natm, atoms, ao_atom, grad_thc_atoms);
      }
    }
  }

  if (d_m_v_lo) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_v_lo);
  if (d_m_v_hi) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_v_hi);
  if (d_m_k_aux) v7_nmr_detail::symmetrize_cm(dev, naux, d_m_k_aux);

  if (p0_oo) dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
  if (p0_vv) dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
  if (opts.need_mag) {
    if (p1_oo) dev.download(p1_oo, d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
    if (p1_vv) dev.download(p1_vv, d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
  }
  if (m_v_lo) dev.download(m_v_lo, d_m_v_lo, static_cast<std::size_t>(nn) * sizeof(double));
  if (m_v_hi) dev.download(m_v_hi, d_m_v_hi, static_cast<std::size_t>(nn) * sizeof(double));
  if (m_k_aux) dev.download(m_k_aux, d_m_k_aux, static_cast<std::size_t>(nn) * sizeof(double));
  if (out_e) {
    out_e[0] = ec_dyson;
    if (do_mros_ring || do_mros_ring_diff || do_mros_log_rpa) {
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
