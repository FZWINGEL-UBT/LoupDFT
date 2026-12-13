// Layer 3 (operators): GPU analytic correlated GIAO-TenXC NMR response kernels (gto_rpa_nmr.hpp).
//
// References:
// - J. Gauss, J. Chem. Phys. 99, 3629 (1993) (non-canonical GIAO-MP2 magnetic response).
// - S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012) (RI/DF GIAO-MP2).
// - A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA response).
// - G. L. Stoychev, A. A. Auer & F. Neese, J. Chem. Theory Comput. 14, 4756 (2018) (GIAO double-hybrid DFT).
#include "operators/gto_rpa_nmr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/ozaki.hpp"

namespace ldft::gto {
namespace {

constexpr double kTwoPi = 6.283185307179586476925;

// Scoped cuBLAS PERFORMANT 53-bit fixed-point FP64 emulation (CUDA 13+, weak-FP64 GPUs) for large
// correlated NMR products; restores the Device math mode cleanly on scope exit.
struct ScopedFp64Emu {
  Device& dev;
  int prev_mode = 0;
  int prev_bits = 0;
  bool active = false;

  explicit ScopedFp64Emu(Device& d) : dev(d) {
#if LDFT_GEMM_EMULATION
    const char* env = std::getenv("LOUPDFT_NMR_EMU");
    const bool allow = !(env && *env == '0');
    if (allow && dev.fp64_ratio() >= 16) {
      prev_mode = dev.gemm_emulation_mode();
      prev_bits = dev.gemm_emulation_bits();
      if (prev_mode == 0) dev.set_gemm_emulation(1, 53);
      active = true;
    }
#endif
  }

  ~ScopedFp64Emu() {
#if LDFT_GEMM_EMULATION
    if (active && prev_mode == 0) dev.set_gemm_emulation(prev_mode, prev_bits);
#endif
  }
};

// Column-chunked gemm_f64 fallback (Ozaki-I path for CUDA < 13 or LOUPDFT_NMR_EMU=0).
void gemm_f64_nchunk(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                     const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const int kp = std::min(k, 12288);
  const int kp16 = ((kp + 15) / 16) * 16;
  const int n_max = std::max(256, static_cast<int>((96ULL << 20) / (8ULL * static_cast<std::size_t>(kp16))));
  if (n <= n_max || m < 16 || k < 16 || !ozaki_enabled(dev)) {
    gemm_f64(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  for (int j0 = 0; j0 < n; j0 += n_max) {
    const int nj = std::min(n_max, n - j0);
    const double* bj = b + (op_b == 'N' ? static_cast<i64>(j0) * ldb : static_cast<i64>(j0));
    double* cj = c + static_cast<i64>(j0) * ldc;
    gemm_f64(dev, op_a, op_b, m, nj, k, alpha, a, lda, bj, ldb, beta, cj, ldc);
  }
}

// Fast exact FP64 GEMM for correlated NMR: uses cuBLAS PERFORMANT FP64 emulation (or native full-rate FP64 on
// high-FP64 GPUs) when active, otherwise falls back to chunked Ozaki-I.
void nmr_gemm(Device& dev, bool use_direct, char op_a, char op_b, int m, int n, int k, double alpha, const double* a,
              int lda, const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (use_direct || dev.fp64_ratio() < 16) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
    return;
  }
  gemm_f64_nchunk(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void zero_outputs(int naux, int noc, int nv, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv,
                  double* gam1) {
  const std::size_t soo = static_cast<std::size_t>(noc) * noc * sizeof(double);
  const std::size_t svv = static_cast<std::size_t>(nv) * nv * sizeof(double);
  const std::size_t sgam = static_cast<std::size_t>(naux) * noc * nv * sizeof(double);
  if (p0_oo && soo) std::memset(p0_oo, 0, soo);
  if (p0_vv && svv) std::memset(p0_vv, 0, svv);
  if (gam0 && sgam) std::memset(gam0, 0, sgam);
  if (p1_oo && soo) std::memset(p1_oo, 0, 3 * soo);
  if (p1_vv && svv) std::memset(p1_vv, 0, 3 * svv);
  if (gam1 && sgam) std::memset(gam1, 0, 3 * sgam);
}

// Invert real symmetric positive-definite A = I + 0.5*(Pi0 + Pi0^T) -> M0, Wc0 = M0 - I.
// Uses Cholesky U^T U = A -> U^-1 (trtri) -> M0 = U^-1 (U^-1)^T with syevd fallback.
void invert_spd_and_wc0(Device& dev, bool use_direct, int naux, const double* d_pi0, double* d_work, double* d_m0,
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
    nmr_gemm(dev, use_direct, 'N', 'T', naux, naux, naux, 1.0, d_work, naux, d_work, naux, 0.0, d_m0, naux);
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
    nmr_gemm(dev, use_direct, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_work, naux, 0.0, d_m0, naux);
  }
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n;
    const i64 q = idx / n;
    const double sym = 0.5 * (d_m0[p + q * n] + d_m0[q + p * n]);
    d_m0[idx] = sym;
    d_wc0[idx] = sym - (p == q ? 1.0 : 0.0);
  });
}

// Transpose pair of (nv, noc, naux) col-major tensors into one stacked (2*naux*nv, noc) col-major matrix:
// for each occupied index i, rows [0, npv) hold src0[a, i, p] and rows [npv, 2*npv) hold src1[a, i, p].
void transpose_pair_pia_to_ipa(Device& dev, int naux, int noc, int nv, const double* src0, const double* src1,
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

// Add stacked (2*naux*nv, noc) col-major matrix back into pair of (nv, noc, naux) col-major tensors.
void add_pair_ipa_to_pia(Device& dev, int naux, int noc, int nv, const double* src_ipa, double* dst0, double* dst1) {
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

// Accumulate antisymmetric scale * (T - T^T) into dst (n x n col-major).
void accum_antisym(Device& dev, int n, double scale, const double* t, double* dst) {
  const i64 n64 = n;
  const i64 nn = n64 * n64;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 r = idx % n64;
    const i64 c = idx / n64;
    dst[idx] += scale * (t[r + c * n64] - t[c + r * n64]);
  });
}

// MP2 helper: transpose (nv, noc, naux) col-major [a + nv*(i + noc*p)] <-> (naux, nv, noc) col-major [p + naux*(a + nv*i)].
void transpose_pia_to_oc(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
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

void transpose_oc_to_pia(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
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

// Build t0_blk [b + nv*(a + nv*(j + noc*dk))] (and optionally tt0_blk = alpha*t0 - beta*t0^T_ab) from
// g0 [(b + nv*j) + (noc*nv)*(a + nv*dk)] = ((k0+dk) a | j b).
void build_t0_from_g0(Device& dev, int noc, int nv, int k0, int nb, double alpha, double beta, const double* g0,
                      const double* eo, const double* ev, double* t0_blk, double* tt0_blk) {
  const i64 nv64 = nv, noc64 = noc, nb64 = nb;
  const i64 nov = noc64 * nv64;
  const i64 tot = nb64 * noc64 * nv64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 b = idx % nv64;
    const i64 r1 = idx / nv64;
    const i64 a = r1 % nv64;
    const i64 r2 = r1 / nv64;
    const i64 j = r2 % noc64;
    const i64 dk = r2 / noc64;
    const double denom = eo[k0 + dk] + eo[j] - ev[a] - ev[b];
    const double tab = g0[(b + nv64 * j) + nov * (a + nv64 * dk)] / denom;
    t0_blk[idx] = tab;
    if (tt0_blk) {
      const double tba = g0[(a + nv64 * j) + nov * (b + nv64 * dk)] / denom;
      tt0_blk[idx] = alpha * tab - beta * tba;
    }
  });
}

// Compute tt = alpha * t - beta * t^T_ab from t into distinct dst (both [b + nv*(a + nv*(j + noc*dk))]).
void form_tt_from_t(Device& dev, int noc, int nv, int nb, double alpha, double beta, const double* t, double* tt) {
  const i64 nv64 = nv, nv2 = nv64 * nv64;
  const i64 nslices = static_cast<i64>(nb) * noc;
  const i64 tot = nslices * nv2;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 s = idx / nv2;
    const i64 rem = idx - s * nv2;
    const i64 b = rem % nv64;
    const i64 a = rem / nv64;
    const i64 base = s * nv2;
    tt[idx] = alpha * t[base + b + a * nv64] - beta * t[base + a + b * nv64];
  });
}

// In-place t -> tt = alpha * t - beta * t^T_ab over (a <= b) pairs of every (j, dk) slice.
void form_tt_inplace(Device& dev, int noc, int nv, int nb, double alpha, double beta, double* t) {
  const i64 nv64 = nv, nv2 = nv64 * nv64;
  const i64 ntri = nv64 * (nv64 + 1) / 2;
  const i64 nslices = static_cast<i64>(nb) * noc;
  const i64 tot = nslices * ntri;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 s = idx / ntri;
    const i64 rem = idx - s * ntri;
    i64 a = static_cast<i64>(floor((sqrt(8.0 * static_cast<double>(rem) + 1.0) - 1.0) * 0.5));
    while ((a + 1) * (a + 2) / 2 <= rem) ++a;
    while (a * (a + 1) / 2 > rem) --a;
    const i64 b = rem - a * (a + 1) / 2;
    const i64 base = s * nv2;
    const i64 i_ab = base + b + a * nv64;
    const i64 i_ba = base + a + b * nv64;
    const double tab = t[i_ab];
    const double tba = t[i_ba];
    t[i_ab] = alpha * tab - beta * tba;
    if (a != b) t[i_ba] = alpha * tba - beta * tab;
  });
}

// Permute [b + nv*(a + nv*(j + noc*dk))] -> [(b + nv*j) + (noc*nv)*(a + nv*dk)] for Gamma = 2 B_oc @ tt_bj_a.
void perm_bajk_to_bjak(Device& dev, int noc, int nv, int nb, const double* src, double* dst) {
  const i64 nv64 = nv, noc64 = noc, nb64 = nb;
  const i64 nov = noc64 * nv64;
  const i64 tot = nb64 * noc64 * nv64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 b = idx % nv64;
    const i64 r1 = idx / nv64;
    const i64 a = r1 % nv64;
    const i64 r2 = r1 / nv64;
    const i64 j = r2 % noc64;
    const i64 dk = r2 / noc64;
    dst[(b + nv64 * j) + nov * (a + nv64 * dk)] = src[idx];
  });
}

// Swap (a <-> b) within each of nslices consecutive nv x nv matrices: dst[a + nv*b + s*nv^2] = src[b + nv*a + s*nv^2].
void swap_ab_slices(Device& dev, int nv, i64 nslices, const double* src, double* dst, bool add) {
  const i64 nv64 = nv, nv2 = nv64 * nv64;
  const i64 tot = nslices * nv2;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 s = idx / nv2;
    const i64 rem = idx - s * nv2;
    const i64 b = rem % nv64;
    const i64 a = rem / nv64;
    const double val = src[s * nv2 + a + b * nv64];
    if (add) dst[idx] += val;
    else dst[idx] = val;
  });
}

// Add Term A = -f_vv @ t0 into rhs (tiled path) using work as scratch.
void add_fvv_left_term(Device& dev, bool use_direct, int nv, i64 nslices, const double* d_fvv, const double* d_t0,
                       double* d_work, double* d_rhs, bool rhs_add) {
  const i64 nv2 = static_cast<i64>(nv) * nv;
  if (nslices <= 1) {
    nmr_gemm(dev, use_direct, 'N', 'N', nv, nv, nv, -1.0, d_t0, nv, d_fvv, nv, rhs_add ? 1.0 : 0.0, d_rhs, nv);
    return;
  }
  const i64 half = nslices / 2;
  double* w0 = d_work;
  double* w1 = d_work + half * nv2;
  for (i64 s0 = 0; s0 < nslices; s0 += half) {
    const i64 sc = std::min(half, nslices - s0);
    swap_ab_slices(dev, nv, sc, d_t0 + s0 * nv2, w0, false);
    nmr_gemm(dev, use_direct, 'T', 'N', nv, static_cast<int>(sc * nv), nv, -1.0, d_fvv, nv, w0, nv, 0.0, w1, nv);
    swap_ab_slices(dev, nv, sc, w1, d_rhs + s0 * nv2, rhs_add);
  }
}

// Add g1 [(b + nv*j) + (noc*nv)*(a + nv*dk)] to rhs [b + nv*(a + nv*(j + noc*dk))] and divide by denom -> t1.
void finalize_t1_blk(Device& dev, int noc, int nv, int k0, int nb, const double* g1, const double* eo, const double* ev,
                     double* rhs) {
  const i64 nv64 = nv, noc64 = noc, nb64 = nb;
  const i64 nov = noc64 * nv64;
  const i64 tot = nb64 * noc64 * nv64 * nv64;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 b = idx % nv64;
    const i64 r1 = idx / nv64;
    const i64 a = r1 % nv64;
    const i64 r2 = r1 / nv64;
    const i64 j = r2 % noc64;
    const i64 dk = r2 / noc64;
    const double denom = eo[k0 + dk] + eo[j] - ev[a] - ev[b];
    rhs[idx] = (rhs[idx] + g1[(b + nv64 * j) + nov * (a + nv64 * dk)]) / denom;
  });
}

// In-core exact (k,a) <-> (j,b) symmetrized finalize_t1:
// Given rhs = TermB + TermD and g1_half = B0_oc^T @ B1_oc[x], uses t0[k,j,a,b] == t0[j,k,b,a] to form
//   t1[k,j,a,b] = (rhs[k,j,a,b] + rhs[j,k,b,a] + g1_half[jb, ka] + g1_half[ka, jb]) / denom
// in place over unordered pairs 0 <= jb <= ka < noc*nv (eliminates 50% of covariant Fock & g1 GEMMs!).
void finalize_t1_in_core_sym(Device& dev, int noc, int nv, const double* g1_half, const double* eo, const double* ev,
                             double* rhs) {
  const i64 nv64 = nv, noc64 = noc;
  const i64 nov = noc64 * nv64;
  const i64 ntri = nov * (nov + 1) / 2;
  parallel_for(dev, ntri, [=] __device__(i64 idx) {
    i64 ka = static_cast<i64>(floor((sqrt(8.0 * static_cast<double>(idx) + 1.0) - 1.0) * 0.5));
    while ((ka + 1) * (ka + 2) / 2 <= idx) ++ka;
    while (ka * (ka + 1) / 2 > idx) --ka;
    const i64 jb = idx - ka * (ka + 1) / 2;
    const i64 k = ka / nv64;
    const i64 a = ka - k * nv64;
    const i64 j = jb / nv64;
    const i64 b = jb - j * nv64;
    const i64 pos1 = b + nv64 * (a + nv64 * (j + noc64 * k));
    const i64 pos2 = a + nv64 * (b + nv64 * (k + noc64 * j));
    const double denom = eo[k] + eo[j] - ev[a] - ev[b];
    const double val = (rhs[pos1] + rhs[pos2] + g1_half[jb + nov * ka] + g1_half[ka + nov * jb]) / denom;
    rhs[pos1] = val;
    if (pos1 != pos2) rhs[pos2] = val;
  });
}

// Accumulate P_oo block via a single strided-batched GEMM + reduction over nb slices:
// dst_cm (noc x noc) += scale * sum_{dk=0}^{nb-1} (b_blk[dk]^T @ a_blk[dk]), each slice (nv^2 x noc) col-major.
void accum_oo_blk(Device& dev, int noc, int nv, int nb, double scale, const double* a_blk, const double* b_blk,
                  double* dst, bool reset_dst) {
  const i64 nv2 = static_cast<i64>(nv) * nv;
  const i64 s_k = static_cast<i64>(noc) * nv2;
  const i64 noo = static_cast<i64>(noc) * noc;
  if (nb == 1) {
    gemm_batched(dev, 'T', 'N', noc, noc, static_cast<int>(nv2), scale, b_blk, static_cast<int>(nv2), 0, a_blk,
                 static_cast<int>(nv2), 0, reset_dst ? 0.0 : 1.0, dst, noc, 0, 1);
    return;
  }
  ArenaScope sc(dev.arena());
  double* d_part = dev.arena().alloc<double>(static_cast<i64>(nb) * noo);
  gemm_batched(dev, 'T', 'N', noc, noc, static_cast<int>(nv2), scale, b_blk, static_cast<int>(nv2), s_k, a_blk,
               static_cast<int>(nv2), s_k, 0.0, d_part, noc, noo, nb);
  parallel_for(dev, noo, [=] __device__(i64 idx) {
    double s = reset_dst ? 0.0 : dst[idx];
    for (int dk = 0; dk < nb; ++dk) s += d_part[idx + static_cast<i64>(dk) * noo];
    dst[idx] = s;
  });
}

// Emit Gamma0 and all 3 (-2 * B1[x] @ tt0) terms for block k0..k1 in ONE perm_bajk_to_bjak pass.
void accum_gamma_tt0_blk(Device& dev, bool use_direct, int naux, int noc, int nv, int k0, int nb,
                         const double* d_b0_oc, const double* d_b1_oc, const double* d_tt0_blk, double* d_work,
                         double* d_gam0_oc, double* d_gam1_oc) {
  const i64 nv64 = nv, noc64 = noc, nb64 = nb;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = static_cast<i64>(naux) * nov;
  const i64 blk_off = static_cast<i64>(k0) * naux * nv64;
  perm_bajk_to_bjak(dev, noc, nv, nb, d_tt0_blk, d_work);
  nmr_gemm(dev, use_direct, 'N', 'N', naux, static_cast<int>(nb64 * nv64), static_cast<int>(nov), 2.0, d_b0_oc, naux,
           d_work, static_cast<int>(nov), 1.0, d_gam0_oc + blk_off, naux);
  for (int x = 0; x < 3; ++x) {
    nmr_gemm(dev, use_direct, 'N', 'N', naux, static_cast<int>(nb64 * nv64), static_cast<int>(nov), -2.0,
             d_b1_oc + x * nbuf, naux, d_work, static_cast<int>(nov), 1.0, d_gam1_oc + x * nbuf + blk_off, naux);
  }
}

// Process one Cartesian direction x in MP2 (Gamma1 -2*B1@tt0 contribution already accumulated by accum_gamma_tt0_blk).
void mp2_solve_direction(Device& dev, bool use_direct, int naux, int noc, int nv, int k0, int nb, double alpha,
                         double beta, bool in_core, const double* d_b0_oc, const double* d_b1x_oc, const double* d_eo,
                         const double* d_ev, const double* d_foo_x, const double* d_fvv_x, const double* d_t0_blk,
                         const double* d_tt0_blk, double* d_work, double* d_rhs, double* d_mvv, double* d_moo,
                         double* d_p1_vv_x, double* d_p1_oo_x, double* d_gam1x_oc) {
  const i64 nv64 = nv, noc64 = noc, nb64 = nb;
  const i64 nov = noc64 * nv64;
  const i64 nv2 = nv64 * nv64;
  const i64 s_k = noc64 * nv2;
  const i64 nslices = nb64 * noc64;
  const i64 blk_off = static_cast<i64>(k0) * naux * nv64;

  if (in_core) {
    // Exact (k,a) <-> (j,b) symmetry cuts covariant Fock coupling & g1 GEMMs in half!
    // 1) Half covariant Fock coupling: Term B (-t0 @ f_vv^T) + Term D (t0 @ f_oo^T) into d_rhs
    nmr_gemm(dev, use_direct, 'T', 'N', nv, static_cast<int>(nslices * nv64), nv, -1.0, d_fvv_x, nv, d_t0_blk, nv, 0.0,
             d_rhs, nv);
    nmr_gemm(dev, use_direct, 'N', 'T', static_cast<int>(s_k), noc, noc, 1.0, d_t0_blk, static_cast<int>(s_k), d_foo_x,
             noc, 1.0, d_rhs, static_cast<int>(s_k));
    // 2) Half first-order integrals: g1_half = B0_oc^T @ B1_oc[x] into d_work (B1^T B0 = g1_half^T!)
    nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), static_cast<int>(nov), naux, 1.0, d_b0_oc, naux,
             d_b1x_oc, naux, 0.0, d_work, static_cast<int>(nov));
    // 3) Symmetrize & divide by orbital energy denominator -> exact t1 in place in d_rhs
    finalize_t1_in_core_sym(dev, noc, nv, d_work, d_eo, d_ev, d_rhs);
  } else {
    // 1) Full covariant Fock coupling for block k0..k1 (d_rhs already holds Term D rot_k[x])
    add_fvv_left_term(dev, use_direct, nv, nslices, d_fvv_x, d_t0_blk, d_work, d_rhs, true);
    nmr_gemm(dev, use_direct, 'T', 'N', nv, static_cast<int>(nslices * nv64), nv, -1.0, d_fvv_x, nv, d_t0_blk, nv, 1.0,
             d_rhs, nv);
    // Term C across nb slices in one strided-batched GEMM
    gemm_batched(dev, 'N', 'T', static_cast<int>(nv2), noc, noc, 1.0, d_t0_blk, static_cast<int>(nv2), s_k, d_foo_x, noc,
                 0, 1.0, d_rhs, static_cast<int>(nv2), s_k, nb);
    // 2) First-order integrals g1_blk = B0_oc^T @ B1_blk[x] + B1_oc[x]^T @ B0_blk into d_work
    nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), static_cast<int>(nb64 * nv64), naux, 1.0, d_b0_oc, naux,
             d_b1x_oc + blk_off, naux, 0.0, d_work, static_cast<int>(nov));
    nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), static_cast<int>(nb64 * nv64), naux, 1.0, d_b1x_oc, naux,
             d_b0_oc + blk_off, naux, 1.0, d_work, static_cast<int>(nov));
    // 3) t1_blk = (rhs + g1_blk) / denom (in-place in d_rhs)
    finalize_t1_blk(dev, noc, nv, k0, nb, d_work, d_eo, d_ev, d_rhs);
  }

  // 4) P1_vv[x] += m_vv - m_vv^T, where m_vv_cm = 2.0 * (t1_blk @ tt0_blk^T)
  nmr_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(nslices * nv64), 2.0, d_rhs, nv, d_tt0_blk, nv, 0.0,
           d_mvv, nv);
  accum_antisym(dev, nv, 1.0, d_mvv, d_p1_vv_x);

  // 5) Transform t1_blk -> tt1_blk in place in d_rhs
  form_tt_inplace(dev, noc, nv, nb, alpha, beta, d_rhs);

  // 6) P1_oo[x] += m_oo - m_oo^T, where m_oo = -2.0 * sum_dk (t0_blk[dk]^T @ tt1_blk[dk])
  accum_oo_blk(dev, noc, nv, nb, -2.0, d_rhs, d_t0_blk, d_moo, true);
  accum_antisym(dev, noc, 1.0, d_moo, d_p1_oo_x);

  // 7) Gamma1[x, :, k0:k1, :] += 2.0 * (B0_oc @ tt1_bj_a)  (-2 B1 @ tt0 already done once per block)
  perm_bajk_to_bjak(dev, noc, nv, nb, d_rhs, d_work);
  nmr_gemm(dev, use_direct, 'N', 'N', naux, static_cast<int>(nb64 * nv64), static_cast<int>(nov), 2.0, d_b0_oc, naux,
           d_work, static_cast<int>(nov), 1.0, d_gam1x_oc + blk_off, naux);
}

}  // namespace

void drpa_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                       const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                       const double* omegas, const double* weights, int nomega, double* p0_oo, double* p0_vv,
                       double* gam0, double* p1_oo, double* p1_vv, double* gam1) {
  zero_outputs(naux, noc, nv, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1);
  if (naux <= 0 || noc <= 0 || nv <= 0 || nomega <= 0) return;

  ScopedFp64Emu emu(dev);
  const bool use_direct = emu.active;

  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = naux64 * nov;
  const i64 nnaux = naux64 * naux64;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const i64 npv = naux64 * nv64;
  const i64 npo = naux64 * noc64;

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_eo = ar.alloc<double>(noc64);
  double* d_ev = ar.alloc<double>(nv64);
  double* d_foo = ar.alloc<double>(3 * noo);
  double* d_fvv = ar.alloc<double>(3 * nvv);
  dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc64) * sizeof(double));
  dev.upload(d_ev, ev, static_cast<std::size_t>(nv64) * sizeof(double));
  dev.upload(d_foo, f1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
  dev.upload(d_fvv, f1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));

  double* d_p0_oo = ar.alloc_zero<double>(noo);
  double* d_p0_vv = ar.alloc_zero<double>(nvv);
  double* d_p1_oo = ar.alloc_zero<double>(3 * noo);
  double* d_p1_vv = ar.alloc_zero<double>(3 * nvv);
  double* d_tvv = ar.alloc<double>(nvv);
  double* d_too = ar.alloc<double>(noo);

  double* d_chi0 = ar.alloc<double>(nov);
  double* d_gr = ar.alloc<double>(nov);
  double* d_gi = ar.alloc<double>(nov);

  double* d_pi0 = ar.alloc<double>(nnaux);
  double* d_m0 = ar.alloc<double>(nnaux);
  double* d_wc0 = ar.alloc<double>(nnaux);
  double* d_pi1 = ar.alloc<double>(nnaux);
  double* d_wc1 = ar.alloc<double>(nnaux);
  double* d_tmpp = ar.alloc<double>(nnaux);

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t buf_bytes = static_cast<std::size_t>(nbuf) * sizeof(double);
  const std::size_t ozaki_res = use_direct ? (64ULL << 20) : std::min<std::size_t>(avail / 4, 384ULL << 20);
  const bool resident_b1 = (18ULL * buf_bytes + ozaki_res <= avail);
  LDFT_REQUIRE(14ULL * buf_bytes <= avail,
               "gto_rpa_nmr: insufficient GPU arena for drpa_nmr_response (" << (14.0 * buf_bytes / (1ULL << 30))
                                                                             << " GiB needed)");

  double* d_b0 = ar.alloc<double>(nbuf);
  double* d_gam0 = ar.alloc_zero<double>(nbuf);
  dev.upload(d_b0, b0_ia, buf_bytes);

  double* d_b1 = resident_b1 ? ar.alloc<double>(3 * nbuf) : ar.alloc<double>(nbuf);
  double* d_gam1 = resident_b1 ? ar.alloc_zero<double>(3 * nbuf) : ar.alloc<double>(nbuf);
  if (resident_b1) dev.upload(d_b1, b1_ia, 3 * buf_bytes);
  std::vector<double> h_gam1_tmp;
  if (!resident_b1) h_gam1_tmp.resize(static_cast<std::size_t>(nbuf));

  // 10 working buffers of size nbuf arranged in contiguous pairs so real/imag GEMMs merge into single 2x wider calls.
  double* d_b0_chi = ar.alloc<double>(nbuf);
  double* d_xri = ar.alloc<double>(2 * nbuf);      // [X_r | X_i]
  double* d_xr = d_xri;
  double* d_xi = d_xri + nbuf;
  double* d_xri_ipa = ar.alloc<double>(2 * nbuf);  // stacked (2*npv, noc) col-major [X_r_ipa; X_i_ipa]
  double* d_buf01 = ar.alloc<double>(2 * nbuf);    // [buf0 | buf1]
  double* d_buf0 = d_buf01;
  double* d_buf1 = d_buf01 + nbuf;
  double* d_buf23 = ar.alloc<double>(2 * nbuf);    // [buf2 | buf3]
  double* d_buf2 = d_buf23;
  double* d_buf3 = d_buf23 + nbuf;
  double* d_buf4 = ar.alloc<double>(nbuf);

  for (int m = 0; m < nomega; ++m) {
    const double w = omegas[m];
    const double scale = weights[m] / kTwoPi;
    const double w2 = w * w;

    parallel_for(dev, nov, [=] __device__(i64 ia) {
      const i64 a = ia % nv64;
      const i64 i = ia / nv64;
      const double d = d_ev[a] - d_eo[i];
      const double inv_den = 1.0 / (d * d + w2);
      d_chi0[ia] = 4.0 * d * inv_den;
      d_gr[ia] = d * inv_den;
      d_gi[ia] = w * inv_den;
    });

    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 ia = idx % nov;
      const double b = d_b0[idx];
      d_b0_chi[idx] = b * d_chi0[ia];
      d_xr[idx] = b * d_gr[ia];
      d_xi[idx] = b * d_gi[ia];
    });

    // Pi0 = B0_cm^T @ B0_chi_cm; M0 = (I + Pi0)^-1; Wc0 = M0 - I
    nmr_gemm(dev, use_direct, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_b0, static_cast<int>(nov), d_b0_chi,
             static_cast<int>(nov), 0.0, d_pi0, naux);
    invert_spd_and_wc0(dev, use_direct, naux, d_pi0, d_tmpp, d_m0, d_wc0);

    // Wc0_B0 = B0_cm @ Wc0 into d_buf4; exact identity Y_r = Wc0_B0 * g_r, -Y_i = -Wc0_B0 * g_i into d_buf01
    nmr_gemm(dev, use_direct, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_b0, static_cast<int>(nov), d_wc0,
             naux, 0.0, d_buf4, static_cast<int>(nov));
    parallel_for(dev, nbuf, [=] __device__(i64 idx) {
      const i64 ia = idx % nov;
      const double wb = d_buf4[idx];
      d_gam0[idx] += scale * wb * d_chi0[ia];
      d_buf0[idx] = wb * d_gr[ia];   // Y_r
      d_buf1[idx] = -wb * d_gi[ia];  // -Y_i (sign fused for single merged GEMM)
    });

    // P0_vv += (-4*scale) * ([X_r | X_i] @ [Y_r | -Y_i]^T)  (1 merged GEMM!)
    nmr_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(2 * npo), -4.0 * scale, d_xri, nv, d_buf01, nv, 1.0,
             d_p0_vv, nv);

    // Stacked IPA layout (2*npv, noc) for [X_r_ipa; X_i_ipa] and [Y_r_ipa; -Y_i_ipa]; P0_oo in 1 merged GEMM!
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_xr, d_xi, d_xri_ipa);
    transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_buf0, d_buf1, d_buf23);
    nmr_gemm(dev, use_direct, 'T', 'N', noc, noc, static_cast<int>(2 * npv), +4.0 * scale, d_buf23,
             static_cast<int>(2 * npv), d_xri_ipa, static_cast<int>(2 * npv), 1.0, d_p0_oo, noc);

    for (int x = 0; x < 3; ++x) {
      const double* d_b1_x = resident_b1 ? (d_b1 + x * nbuf) : d_b1;
      double* d_gam1_x = resident_b1 ? (d_gam1 + x * nbuf) : d_gam1;
      if (!resident_b1) dev.upload(d_b1, b1_ia + x * nbuf, buf_bytes);
      const double* d_foo_x = d_foo + x * noo;
      const double* d_fvv_x = d_fvv + x * nvv;

      // Merged [d1_r | d1_i] into d_buf01: -F_vv^T @ [X_r | X_i] + add_pair([X_r_ipa; X_i_ipa] @ F_oo^T)
      nmr_gemm(dev, use_direct, 'T', 'N', nv, static_cast<int>(2 * npo), nv, -1.0, d_fvv_x, nv, d_xri, nv, 0.0,
               d_buf01, nv);
      nmr_gemm(dev, use_direct, 'N', 'T', static_cast<int>(2 * npv), noc, noc, 1.0, d_xri_ipa,
               static_cast<int>(2 * npv), d_foo_x, noc, 0.0, d_buf23, static_cast<int>(2 * npv));
      add_pair_ipa_to_pia(dev, naux, noc, nv, d_buf23, d_buf0, d_buf1);

      // Fused in-place (d1_r, d1_i) -> (chi1_b0 in d_buf0, psi1 in d_buf1)
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 ia = idx % nov;
        const double gr = d_gr[ia], gi = d_gi[ia];
        const double dr = d_buf0[idx], di = d_buf1[idx];
        d_buf0[idx] = -4.0 * (gr * dr - gi * di);  // chi1_b0
        d_buf1[idx] = gi * dr + gr * di;           // psi1
      });

      // Pi1_cm = (t_b1 - t_b1^T) + 0.5*(t_c1 - t_c1^T); Wc1_cm = -(M0 @ Pi1_cm @ M0)
      nmr_gemm(dev, use_direct, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_b1_x, static_cast<int>(nov),
               d_b0_chi, static_cast<int>(nov), 0.0, d_pi1, naux);
      nmr_gemm(dev, use_direct, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_buf0, static_cast<int>(nov), d_b0,
               static_cast<int>(nov), 0.0, d_tmpp, naux);
      parallel_for(dev, nnaux, [=] __device__(i64 idx) {
        const i64 q = idx % naux64;
        const i64 p = idx / naux64;
        const i64 t = p + q * naux64;
        d_wc1[idx] = (d_pi1[idx] - d_pi1[t]) + 0.5 * (d_tmpp[idx] - d_tmpp[t]);
      });
      nmr_gemm(dev, use_direct, 'N', 'N', naux, naux, naux, 1.0, d_m0, naux, d_wc1, naux, 0.0, d_tmpp, naux);
      nmr_gemm(dev, use_direct, 'N', 'N', naux, naux, naux, -1.0, d_tmpp, naux, d_m0, naux, 0.0, d_pi1, naux);
      parallel_for(dev, nnaux, [=] __device__(i64 idx) {
        const i64 q = idx % naux64;
        const i64 p = idx / naux64;
        d_wc1[idx] = 0.5 * (d_pi1[idx] - d_pi1[p + q * naux64]);
      });

      // 4 products with Wc0/Wc1 (exact identities eliminate Wc0@X1_r, Wc1@X_r, Wc1@X_i)
      nmr_gemm(dev, use_direct, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_b1_x, static_cast<int>(nov), d_wc0,
               naux, 0.0, d_buf2, static_cast<int>(nov));  // wb1
      nmr_gemm(dev, use_direct, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_b0, static_cast<int>(nov), d_wc1,
               naux, 0.0, d_buf3, static_cast<int>(nov));  // wc1_b0
      nmr_gemm(dev, use_direct, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_buf0, static_cast<int>(nov), d_wc0,
               naux, 0.0, d_buf4, static_cast<int>(nov));  // wchi1 (d_buf0 now free)
      nmr_gemm(dev, use_direct, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_buf1, static_cast<int>(nov), d_wc0,
               naux, 0.0, d_buf0, static_cast<int>(nov));  // wpsi1 (overwrites dead chi1)

      // Fused update of Gamma1[x] and [M1_r | -M1_i] contiguously in d_buf01
      const bool add_gam = resident_b1;
      parallel_for(dev, nbuf, [=] __device__(i64 idx) {
        const i64 ia = idx % nov;
        const double wb1 = d_buf2[idx];
        const double wc1b0 = d_buf3[idx];
        const double wchi1 = d_buf4[idx];
        const double wpsi1 = d_buf0[idx];
        const double dg = scale * ((wb1 - wc1b0) * d_chi0[ia] + wchi1);
        if (add_gam) d_gam1_x[idx] += dg;
        else d_gam1_x[idx] = dg;
        const double h = wb1 - 0.5 * wc1b0;
        d_buf0[idx] = d_gr[ia] * h + 0.25 * wchi1;  // M1_r
        d_buf1[idx] = -(d_gi[ia] * h - wpsi1);      // -M1_i (sign fused for single merged GEMM)
      });
      if (!resident_b1) {
        dev.download(h_gam1_tmp.data(), d_gam1, buf_bytes);
        double* dst = gam1 + x * nbuf;
        for (i64 k = 0; k < nbuf; ++k) dst[k] += h_gam1_tmp[static_cast<std::size_t>(k)];
      }

      // P1_vv[x] += (-4*scale) * (t_vv - t_vv^T) in 1 merged GEMM: t_vv = [M1_r | -M1_i] @ [X_r | X_i]^T
      nmr_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(2 * npo), 1.0, d_buf01, nv, d_xri, nv, 0.0, d_tvv,
               nv);
      accum_antisym(dev, nv, -4.0 * scale, d_tvv, d_p1_vv + x * nvv);

      // P1_oo[x] += (+4*scale) * (t_oo - t_oo^T) in 1 merged GEMM
      transpose_pair_pia_to_ipa(dev, naux, noc, nv, d_buf0, d_buf1, d_buf23);
      nmr_gemm(dev, use_direct, 'T', 'N', noc, noc, static_cast<int>(2 * npv), 1.0, d_xri_ipa,
               static_cast<int>(2 * npv), d_buf23, static_cast<int>(2 * npv), 0.0, d_too, noc);
      accum_antisym(dev, noc, +4.0 * scale, d_too, d_p1_oo + x * noo);
    }
  }

  dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
  dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
  dev.download(gam0, d_gam0, buf_bytes);
  dev.download(p1_oo, d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
  dev.download(p1_vv, d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
  if (resident_b1) dev.download(gam1, d_gam1, 3 * buf_bytes);
}

void mp2_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                      const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv, double c_os,
                      double c_ss, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv,
                      double* gam1, int max_tile_mb) {
  zero_outputs(naux, noc, nv, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1);
  const double alpha = c_os + c_ss;
  const double beta = c_ss;
  if (naux <= 0 || noc <= 0 || nv <= 0 || (alpha == 0.0 && beta == 0.0)) return;

  ScopedFp64Emu emu(dev);
  const bool use_direct = emu.active;

  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64;
  const i64 nbuf = naux64 * nov;
  const i64 noo = noc64 * noc64;
  const i64 nvv = nv64 * nv64;
  const i64 nv2 = nv64 * nv64;
  const i64 slice_elems = noc64 * nv2;
  const std::size_t buf_bytes = static_cast<std::size_t>(nbuf) * sizeof(double);
  const std::size_t slice_bytes = static_cast<std::size_t>(slice_elems) * sizeof(double);

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_eo = ar.alloc<double>(noc64);
  double* d_ev = ar.alloc<double>(nv64);
  double* d_foo = ar.alloc<double>(3 * noo);
  double* d_fvv = ar.alloc<double>(3 * nvv);
  dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc64) * sizeof(double));
  dev.upload(d_ev, ev, static_cast<std::size_t>(nv64) * sizeof(double));
  dev.upload(d_foo, f1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
  dev.upload(d_fvv, f1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));

  double* d_p0_oo = ar.alloc_zero<double>(noo);
  double* d_p0_vv = ar.alloc_zero<double>(nvv);
  double* d_p1_oo = ar.alloc_zero<double>(3 * noo);
  double* d_p1_vv = ar.alloc_zero<double>(3 * nvv);
  double* d_mvv = ar.alloc<double>(nvv);
  double* d_moo = ar.alloc<double>(noo);

  double* d_b0_oc = ar.alloc<double>(nbuf);
  double* d_b1_oc = ar.alloc<double>(3 * nbuf);
  double* d_gam0_oc = ar.alloc_zero<double>(nbuf);
  double* d_gam1_oc = ar.alloc_zero<double>(3 * nbuf);
  {
    ArenaScope sc_up(ar);
    double* d_raw = ar.alloc<double>(nbuf);
    dev.upload(d_raw, b0_ia, buf_bytes);
    transpose_pia_to_oc(dev, naux, noc, nv, d_raw, d_b0_oc);
    for (int x = 0; x < 3; ++x) {
      dev.upload(d_raw, b1_ia + x * nbuf, buf_bytes);
      transpose_pia_to_oc(dev, naux, noc, nv, d_raw, d_b1_oc + x * nbuf);
    }
  }

  // Choose in-core (4 full buffers) vs 6-buffer tiled vs ultra-low-memory 4-buffer tiled path.
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t ozaki_res = use_direct ? (64ULL << 20) : std::min<std::size_t>(avail / 4, 384ULL << 20);
  std::size_t usable = avail > ozaki_res ? (avail - ozaki_res) : (avail / 2);
  if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);

  const bool force_6buf = (max_tile_mb == -1);
  const bool force_4buf = (max_tile_mb == -2);
  const bool use_in_core = !force_6buf && !force_4buf && (4ULL * static_cast<std::size_t>(noc64) * slice_bytes <= usable);
  const bool use_6buf_tiled = !use_in_core && !force_4buf && (force_6buf || 6ULL * slice_bytes <= usable);

  if (use_in_core) {
    const i64 full_elems = noc64 * slice_elems;
    double* d_t0 = ar.alloc<double>(full_elems);
    double* d_tt0 = ar.alloc<double>(full_elems);
    double* d_work = ar.alloc<double>(full_elems);
    double* d_rhs = ar.alloc<double>(full_elems);

    // Build full t0 and tt0 via one giant GEMM B0_oc^T @ B0_oc
    nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), static_cast<int>(nov), naux, 1.0, d_b0_oc, naux,
             d_b0_oc, naux, 0.0, d_work, static_cast<int>(nov));
    build_t0_from_g0(dev, noc, nv, 0, noc, alpha, beta, d_work, d_eo, d_ev, d_t0, d_tt0);

    // Ground-state P0_vv, P0_oo, plus Gamma0 and all three -2 B1[x] @ tt0 in ONE perm_bajk_to_bjak pass
    nmr_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(noc64 * noc64 * nv64), 2.0, d_t0, nv, d_tt0, nv, 1.0,
             d_p0_vv, nv);
    accum_oo_blk(dev, noc, nv, noc, -2.0, d_tt0, d_t0, d_p0_oo, false);
    accum_gamma_tt0_blk(dev, use_direct, naux, noc, nv, 0, noc, d_b0_oc, d_b1_oc, d_tt0, d_work, d_gam0_oc, d_gam1_oc);

    for (int x = 0; x < 3; ++x) {
      mp2_solve_direction(dev, use_direct, naux, noc, nv, 0, noc, alpha, beta, true, d_b0_oc, d_b1_oc + x * nbuf, d_eo,
                          d_ev, d_foo + x * noo, d_fvv + x * nvv, d_t0, d_tt0, d_work, d_rhs, d_mvv, d_moo,
                          d_p1_vv + x * nvv, d_p1_oo + x * noo, d_gam1_oc + x * nbuf);
    }
  } else if (use_6buf_tiled) {
    int bk = std::min(noc, std::max(1, static_cast<int>(usable / (6ULL * slice_bytes))));
    if (force_6buf && noc > 1) bk = std::min(bk, std::max(1, noc / 2));
    const i64 tile_elems = static_cast<i64>(bk) * slice_elems;
    double* d_t0_blk = ar.alloc<double>(tile_elems);
    double* d_buf1 = ar.alloc<double>(tile_elems);
    double* d_work = ar.alloc<double>(tile_elems);
    double* d_rot[3] = {ar.alloc<double>(tile_elems), ar.alloc<double>(tile_elems), ar.alloc<double>(tile_elems)};

    for (int k0 = 0; k0 < noc; k0 += bk) {
      const int k1 = std::min(noc, k0 + bk);
      const int nb = k1 - k0;
      const i64 blk_off = static_cast<i64>(k0) * naux * nv64;

      nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), nb * nv, naux, 1.0, d_b0_oc, naux, d_b0_oc + blk_off,
               naux, 0.0, d_work, static_cast<int>(nov));
      build_t0_from_g0(dev, noc, nv, k0, nb, alpha, beta, d_work, d_eo, d_ev, d_t0_blk, d_buf1);

      nmr_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(static_cast<i64>(nb) * noc64 * nv64), 2.0, d_t0_blk,
               nv, d_buf1, nv, 1.0, d_p0_vv, nv);
      accum_oo_blk(dev, noc, nv, nb, -2.0, d_buf1, d_t0_blk, d_p0_oo, false);
      accum_gamma_tt0_blk(dev, use_direct, naux, noc, nv, k0, nb, d_b0_oc, d_b1_oc, d_buf1, d_work, d_gam0_oc,
                          d_gam1_oc);

      for (int l0 = 0; l0 < noc; l0 += bk) {
        const int l1 = std::min(noc, l0 + bk);
        const int nl = l1 - l0;
        const double* d_t0_l = d_t0_blk;
        if (l0 != k0) {
          const i64 l_off = static_cast<i64>(l0) * naux * nv64;
          nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), nl * nv, naux, 1.0, d_b0_oc, naux,
                   d_b0_oc + l_off, naux, 0.0, d_work, static_cast<int>(nov));
          build_t0_from_g0(dev, noc, nv, l0, nl, alpha, beta, d_work, d_eo, d_ev, d_buf1, nullptr);
          d_t0_l = d_buf1;
        }
        const double b_acc = (l0 == 0) ? 0.0 : 1.0;
        for (int x = 0; x < 3; ++x) {
          nmr_gemm(dev, use_direct, 'N', 'T', static_cast<int>(slice_elems), nb, nl, 1.0, d_t0_l,
                   static_cast<int>(slice_elems), d_foo + x * noo + k0 + static_cast<i64>(l0) * noc64, noc, b_acc,
                   d_rot[x], static_cast<int>(slice_elems));
        }
      }

      if (bk < noc) form_tt_from_t(dev, noc, nv, nb, alpha, beta, d_t0_blk, d_buf1);

      for (int x = 0; x < 3; ++x) {
        mp2_solve_direction(dev, use_direct, naux, noc, nv, k0, nb, alpha, beta, false, d_b0_oc, d_b1_oc + x * nbuf,
                            d_eo, d_ev, d_foo + x * noo, d_fvv + x * nvv, d_t0_blk, d_buf1, d_work, d_rot[x], d_mvv,
                            d_moo, d_p1_vv + x * nvv, d_p1_oo + x * noo, d_gam1_oc + x * nbuf);
      }
    }
  } else {
    LDFT_REQUIRE(4ULL * slice_bytes <= avail,
                 "gto_rpa_nmr: insufficient GPU arena for tiled mp2_nmr_response ("
                     << (4.0 * slice_bytes / (1ULL << 30)) << " GiB needed for bk=1)");
    int bk = std::min(noc, std::max(1, static_cast<int>(usable / (4ULL * slice_bytes))));
    if (force_4buf && noc > 1) bk = std::min(bk, std::max(1, noc / 2));
    const i64 tile_elems = static_cast<i64>(bk) * slice_elems;
    double* d_t0_blk = ar.alloc<double>(tile_elems);
    double* d_buf1 = ar.alloc<double>(tile_elems);
    double* d_work = ar.alloc<double>(tile_elems);
    double* d_rot = ar.alloc<double>(tile_elems);

    for (int k0 = 0; k0 < noc; k0 += bk) {
      const int k1 = std::min(noc, k0 + bk);
      const int nb = k1 - k0;
      const i64 blk_off = static_cast<i64>(k0) * naux * nv64;

      nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), nb * nv, naux, 1.0, d_b0_oc, naux, d_b0_oc + blk_off,
               naux, 0.0, d_work, static_cast<int>(nov));
      build_t0_from_g0(dev, noc, nv, k0, nb, alpha, beta, d_work, d_eo, d_ev, d_t0_blk, d_buf1);

      nmr_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(static_cast<i64>(nb) * noc64 * nv64), 2.0, d_t0_blk,
               nv, d_buf1, nv, 1.0, d_p0_vv, nv);
      accum_oo_blk(dev, noc, nv, nb, -2.0, d_buf1, d_t0_blk, d_p0_oo, false);
      accum_gamma_tt0_blk(dev, use_direct, naux, noc, nv, k0, nb, d_b0_oc, d_b1_oc, d_buf1, d_work, d_gam0_oc,
                          d_gam1_oc);

      for (int x = 0; x < 3; ++x) {
        for (int l0 = 0; l0 < noc; l0 += bk) {
          const int l1 = std::min(noc, l0 + bk);
          const int nl = l1 - l0;
          const double* d_t0_l = d_t0_blk;
          if (l0 != k0) {
            const i64 l_off = static_cast<i64>(l0) * naux * nv64;
            nmr_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), nl * nv, naux, 1.0, d_b0_oc, naux,
                     d_b0_oc + l_off, naux, 0.0, d_work, static_cast<int>(nov));
            build_t0_from_g0(dev, noc, nv, l0, nl, alpha, beta, d_work, d_eo, d_ev, d_buf1, nullptr);
            d_t0_l = d_buf1;
          }
          nmr_gemm(dev, use_direct, 'N', 'T', static_cast<int>(slice_elems), nb, nl, 1.0, d_t0_l,
                   static_cast<int>(slice_elems), d_foo + x * noo + k0 + static_cast<i64>(l0) * noc64, noc,
                   (l0 == 0) ? 0.0 : 1.0, d_rot, static_cast<int>(slice_elems));
        }
        if (bk < noc) form_tt_from_t(dev, noc, nv, nb, alpha, beta, d_t0_blk, d_buf1);
        mp2_solve_direction(dev, use_direct, naux, noc, nv, k0, nb, alpha, beta, false, d_b0_oc, d_b1_oc + x * nbuf,
                            d_eo, d_ev, d_foo + x * noo, d_fvv + x * nvv, d_t0_blk, d_buf1, d_work, d_rot, d_mvv, d_moo,
                            d_p1_vv + x * nvv, d_p1_oo + x * noo, d_gam1_oc + x * nbuf);
      }
    }
  }

  dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
  dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
  dev.download(p1_oo, d_p1_oo, static_cast<std::size_t>(3 * noo) * sizeof(double));
  dev.download(p1_vv, d_p1_vv, static_cast<std::size_t>(3 * nvv) * sizeof(double));
  {
    ArenaScope sc_dn(ar);
    double* d_out = ar.alloc<double>(nbuf);
    transpose_oc_to_pia(dev, naux, noc, nv, d_gam0_oc, d_out);
    dev.download(gam0, d_out, buf_bytes);
    for (int x = 0; x < 3; ++x) {
      transpose_oc_to_pia(dev, naux, noc, nv, d_gam1_oc + x * nbuf, d_out);
      dev.download(gam1 + x * nbuf, d_out, buf_bytes);
    }
  }
}

}  // namespace ldft::gto
