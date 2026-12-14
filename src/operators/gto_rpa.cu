// Layer 3 (operators): GPU Sylvester RI-dRPA, fast low-rank AC-SOSEX/AXK, and regularized RI-MP2 (gto_rpa.hpp).
#include "operators/gto_rpa.hpp"
#include "operators/gto_mgpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <type_traits>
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
namespace {

constexpr double kTwoPi = 6.283185307179586476925;

struct RpaFitRef {
  const GtoDf* df = nullptr;
  GtoMgpu* mgpu = nullptr;
  Device& device() const { return mgpu ? mgpu->root_device() : const_cast<GtoDf*>(df)->device(); }
  int nao() const { return mgpu ? mgpu->nao() : df->nao(); }
  int naux() const { return mgpu ? mgpu->naux() : df->naux(); }
  bool direct() const { return df ? df->direct() : false; }
  void mo_ov_tensor(const double* cl, int nL, const double* cr, int nR, double* out) const {
    if (mgpu) mgpu->mo_ov_tensor_dev(cl, nL, cr, nR, out);
    else df->mo_ov_tensor(cl, nL, cr, nR, out);
  }
  void mo_ov_tensor_f32(const double* cl, int nL, const double* cr, int nR, float* out) const {
    if (mgpu) mgpu->mo_ov_tensor_dev_f32(cl, nL, cr, nR, out);
    else df->mo_ov_tensor_f32(cl, nL, cr, nR, out);
  }
};

double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Snake-balanced row ownership for symmetric upper-triangular (i <= j) pair loops (imbalance <= 1 pair).
inline bool rank_owns_i(int i, int rank, int nrank) {
  if (nrank <= 1) return true;
  const int blk = i / nrank;
  const int pos = i % nrank;
  const int owner = (blk & 1) ? (nrank - 1 - pos) : pos;
  return owner == rank;
}

inline int count_owned_i(int nocc, int rank, int nrank) {
  int c = 0;
  for (int i = 0; i < nocc; ++i)
    if (rank_owns_i(i, rank, nrank)) ++c;
  return c;
}

void propagate_precision(const Device& root, Device& worker) {
  const int mode = root.gemm_emulation_mode();
  const int bits = root.gemm_emulation_bits();
  if (mode != 0 || bits != 0) {
    worker.set_gemm_emulation(mode, bits);
    worker.set_gemm_emulation_work(root.gemm_emulation_work());
  }
}

RpaReg resolve_reg(RpaReg reg, int mode, const double* omegas, int nomega) {
  LDFT_REQUIRE(reg.kind >= 0 && reg.kind <= 3, "gto_rpa: invalid RpaReg.kind " << reg.kind);
  LDFT_REQUIRE(reg.param >= 0.0, "gto_rpa: negative RpaReg.param");
  if (reg.kind == 0 && reg.param == 0.0) {
    if (mode == 7 && nomega > 0 && omegas[0] > 0.0) return {1, omegas[0]};
    if (mode == 8 && nomega >= 2 && omegas[nomega - 1] > 0.0) return {1, omegas[nomega - 1]};
  }
  return reg;
}

LDFT_HD inline double mp2_reg_weight(double d, int reg_kind, double reg_param) {
  if (reg_kind == 0 || reg_param <= 0.0) return 1.0 / d;
  if (reg_kind == 1) {
    // Lee & Head-Gordon, JCTC 14, 5203 (2018): (1 - exp(-kappa * D))^2 / D
    const double em = -expm1(-reg_param * d);
    return (em * em) / d;
  }
  if (reg_kind == 2) {
    // Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021): (1 - exp(-sigma * D^2)) / D
    const double em = -expm1(-reg_param * d * d);
    return em / d;
  }
  if (reg_kind == 3) {
    // Squared sigma^2-MP2: (1 - exp(-sigma * D^2))^2 / D
    const double em = -expm1(-reg_param * d * d);
    return (em * em) / d;
  }
  return 1.0 / d;
}

// Higher-order exchange-ring screening defect Delta m(q) = 1/2 - m(q) >= 0 for q >= 0.
// xring_kind == 1 (AC-SOSEX): 1/2 - (q - ln(1 + q)) / q^2
// xring_kind == 2 (AXK):      1/2 - (ln(1 + q) - q / (1 + q)) / q^2
inline double delta_m_eval(double q, int xring_kind) {
  if (q <= 0.0) return 0.0;
  if (xring_kind == 1) {
    if (q < 1e-4) {
      const double q2 = q * q;
      return q * (1.0 / 3.0) - q2 * 0.25 + q2 * q * 0.2 - q2 * q2 * (1.0 / 6.0);
    }
    const double dm = 0.5 - (q - std::log1p(q)) / (q * q);
    return dm > 0.0 ? dm : 0.0;
  }
  if (q < 1e-4) {
    const double q2 = q * q;
    return q * (2.0 / 3.0) - q2 * 0.75 + q2 * q * 0.8 - q2 * q2 * (5.0 / 6.0);
  }
  const double dm = 0.5 - (std::log1p(q) - q / (1.0 + q)) / (q * q);
  return dm > 0.0 ? dm : 0.0;
}

// Scale columns of B_{P,ia} (naux x (nocc * nvirt), column-major) by sqrt(spin_factor * 2 * d_ia / (d_ia^2 + w^2)).
template <class T>
void scale_bia_t(Device& dev, const T* bia, const double* eo, const double* ev, int naux, int nocc, int nvirt,
                 double omega, double spin_factor, T* wout) {
  const double w2 = omega * omega;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const T fac = (d > 1e-14) ? static_cast<T>(sqrt(spin_factor * 2.0 * d / (d * d + w2))) : static_cast<T>(0);
    wout[idx] = bia[idx] * fac;
  });
}

// Each column gets exp(-tau*d_ia/2); X = W W^T contains exp(-tau*d_ia).
template <class T>
void scale_bia_laplace_t(Device& dev, const T* bia, const double* eo, const double* ev, int naux, int nocc, int nvirt,
                         double tau, T* wout) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const T fac = (d > 1e-14) ? static_cast<T>(exp(-0.5 * tau * d)) : static_cast<T>(0);
    wout[idx] = bia[idx] * fac;
  });
}

void promote_f32_to_f64(Device& dev, const float* src, double* dst, i64 n) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] = static_cast<double>(src[i]); });
}

void add_f32_to_f64(Device& dev, const float* src, double* dst, i64 n) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] += static_cast<double>(src[i]); });
}

// Correlation GEMM dispatcher: uses custom Ozaki slice count (e.g. 5 slices = 2.4x faster) when requested.
void rpa_gemm(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
              const double* b, int ldb, double beta, double* c, int ldc, int ozaki_slices) {
  if (ozaki_slices >= 2 && ozaki_slices <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16 &&
      static_cast<i64>(m) * n * k >= (1LL << 24)) {
    if (dgemm_ozaki(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, ozaki_slices)) return;
  }
  gemm_f64(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <class T>
void rpa_gemm_t(Device& dev, char op_a, char op_b, int m, int n, int k, T alpha, const T* a, int lda, const T* b,
                int ldb, T beta, T* c, int ldc, int ozaki_slices) {
  if constexpr (std::is_same_v<T, float>) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
  } else {
    rpa_gemm(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, ozaki_slices);
  }
}

// Compute trace of Pi (naux x naux) and add 1.0 to its diagonal in place (Pi <- I + Pi).
double trace_and_add_identity(Device& dev, double* pi, int naux) {
  const i64 ld = naux;
  const auto s = reduce_sum<1>(dev, naux, [=] __device__(i64 p, double* acc) {
    const i64 d = p + ld * p;
    const double v = pi[d];
    acc[0] += v;
    pi[d] = 1.0 + v;
  });
  return s[0];
}

// Sum 2 * log(U_{PP}) of upper Cholesky factor U (naux x naux).
double logdet_from_cholesky(Device& dev, const double* u, int naux) {
  const i64 ld = naux;
  const auto s = reduce_sum<1>(dev, naux, [=] __device__(i64 p, double* acc) {
    acc[0] += 2.0 * log(u[p + ld * p]);
  });
  return s[0];
}

// Squared Frobenius norm Tr(Pi^2) = sum_{P,Q} Pi_{PQ}^2 for symmetric Pi (naux x naux).
double frob_norm2(Device& dev, const double* pi, int naux) {
  const i64 nn = static_cast<i64>(naux) * naux;
  const auto s = reduce_sum<1>(dev, nn, [=] __device__(i64 idx, double* acc) {
    const double v = pi[idx];
    acc[0] += v * v;
  });
  return s[0];
}

// Fused asynchronous GPU block-reduction kernel accumulating canonical regularized OS/SS RI-MP2 and/or
// Piece-1 exact quadrature 2nd-order exchange-ring energy (+(spin/2) sum_m (w_m/2pi) f_ia f_jb A_ij(a,b) A_ij(b,a))
// into d_acc[0..2] without per-(i, j0) host synchronization stalls.
template <class T>
__global__ void mp2_os_ss_x2_accum_kernel(const T* __restrict__ achunk, const double* __restrict__ eo,
                                          const double* __restrict__ ev, int i, int j0, int jb, int nvirt,
                                          int reg_kind, double reg_param, bool do_mp2, bool do_x2, double spin_x2,
                                          const double* __restrict__ d_omegas, const double* __restrict__ d_weights,
                                          int nomega_rpa, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  __shared__ double sh1[128];
  __shared__ double sh2[128];
  const i64 nv = nvirt;
  const i64 nv2 = nv * nv;
  const i64 tot = static_cast<i64>(jb) * nv2;
  double a0 = 0.0, a1 = 0.0, a2 = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nv2);
    const i64 rem = idx - static_cast<i64>(k) * nv2;
    const int a = static_cast<int>(rem % nv);
    const int b = static_cast<int>(rem / nv);
    const int j = j0 + k;
    const double dia = ev[a] - eo[i];
    const double djb = ev[b] - eo[j];
    const double d = dia + djb;
    if (d <= 1e-14) continue;
    const double a_ab = static_cast<double>(achunk[idx]);
    const double mult = (j == i) ? 1.0 : 2.0;
    const bool need_ba = (j != i) && (do_mp2 || do_x2);
    const double a_ba =
        need_ba ? static_cast<double>(achunk[static_cast<i64>(k) * nv2 + static_cast<i64>(a) * nv + b]) : a_ab;
    if (do_mp2) {
      const double reg = mp2_reg_weight(d, reg_kind, reg_param);
      a0 -= mult * reg * a_ab * a_ab;
      if (j != i) a1 -= mult * reg * a_ab * (a_ab - a_ba);
    }
    if (do_x2 && dia > 1e-14 && djb > 1e-14) {
      double qsum = 0.0;
      const double dia2 = dia * dia;
      const double djb2 = djb * djb;
      for (int m = 0; m < nomega_rpa; ++m) {
        const double w2 = d_omegas[m] * d_omegas[m];
        const double fa = (2.0 * dia) / (dia2 + w2);
        const double fb = (2.0 * djb) / (djb2 + w2);
        qsum += (d_weights[m] / kTwoPi) * fa * fb;
      }
      a2 += mult * 0.5 * spin_x2 * qsum * a_ab * a_ba;
    }
  }
  sh0[threadIdx.x] = a0;
  sh1[threadIdx.x] = a1;
  sh2[threadIdx.x] = a2;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh0[threadIdx.x] += sh0[threadIdx.x + s];
      sh1[threadIdx.x] += sh1[threadIdx.x + s];
      sh2[threadIdx.x] += sh2[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (do_mp2) {
      atomicAdd(&d_acc[0], sh0[0]);
      atomicAdd(&d_acc[1], sh1[0]);
    }
    if (do_x2) atomicAdd(&d_acc[2], sh2[0]);
  }
}

// Asynchronous GPU block-reduction kernel subtracting Piece-2 low-rank exchange-ring screening defect:
//   -spin_factor * (weight / 2pi) * sum_{k,a,b} mult(i,j) * f_ia(w) * f_jb(w) * A_ij(b,a) * DeltaW_ij(a,b)
// into d_acc[2] without host synchronization.
template <class T>
__global__ void xring_piece2_accum_kernel(const T* __restrict__ achunk, const T* __restrict__ wchunk,
                                          const double* __restrict__ eo, const double* __restrict__ ev, int i, int j0,
                                          int jb, int nvirt, double omega, double pref, double* __restrict__ d_acc2) {
  __shared__ double sh0[128];
  const double w2 = omega * omega;
  const i64 nv = nvirt;
  const i64 nv2 = nv * nv;
  const i64 tot = static_cast<i64>(jb) * nv2;
  double a0 = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nv2);
    const i64 rem = idx - static_cast<i64>(k) * nv2;
    const int a = static_cast<int>(rem % nv);
    const int b = static_cast<int>(rem / nv);
    const int j = j0 + k;
    const double dia = ev[a] - eo[i];
    const double djb = ev[b] - eo[j];
    if (dia <= 1e-14 || djb <= 1e-14) continue;
    const double fa = (2.0 * dia) / (dia * dia + w2);
    const double fb = (2.0 * djb) / (djb * djb + w2);
    const double a_ba = (j == i) ? static_cast<double>(achunk[idx])
                                 : static_cast<double>(achunk[static_cast<i64>(k) * nv2 + static_cast<i64>(a) * nv + b]);
    const double dw_ab = static_cast<double>(wchunk[idx]);
    const double mult = (j == i) ? 1.0 : 2.0;
    a0 -= mult * pref * fa * fb * a_ba * dw_ab;
  }
  sh0[threadIdx.x] = a0;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh0[threadIdx.x] += sh0[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc2, sh0[0]);
}

template <class T>
__global__ void mp2_os_ab_accum_kernel(const T* __restrict__ achunk, const double* __restrict__ eo_a,
                                       const double* __restrict__ ev_a, const double* __restrict__ eo_b,
                                       const double* __restrict__ ev_b, int i, int j0, int jb, int nva, int nvb,
                                       int reg_kind, double reg_param, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  const i64 nva64 = nva;
  const i64 nvab = static_cast<i64>(nva) * nvb;
  const i64 tot = static_cast<i64>(jb) * nvab;
  double a0 = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nvab);
    const i64 rem = idx - static_cast<i64>(k) * nvab;
    const int a = static_cast<int>(rem % nva64);
    const int b = static_cast<int>(rem / nva64);
    const int j = j0 + k;
    const double d = (ev_a[a] - eo_a[i]) + (ev_b[b] - eo_b[j]);
    if (d <= 1e-14) continue;
    const double reg = mp2_reg_weight(d, reg_kind, reg_param);
    const double v = static_cast<double>(achunk[idx]);
    a0 -= reg * v * v;
  }
  sh0[threadIdx.x] = a0;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh0[threadIdx.x] += sh0[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(&d_acc[0], sh0[0]);
}

// Compact host storage of low-rank screening factor L_m (naux x r_m, column-major) for frequency m.
template <class T>
struct LowRankFactor {
  int freq_idx = 0;
  int rank = 0;
  std::vector<T> data;  // naux * rank, column-major
};

// Given symmetric PSD d_pi (naux x naux double, overwritten), accumulate ec_drpa and extract compact low-rank
// factor L_m (naux x r_m) of Delta M(iw_m) = U diag(Delta m(q)) U^T on host. Skips syevd_real via fast
// potrf_real when the upper bound on Piece-2 energy is below skip_thr.
template <class T>
void extract_xring_factor(Device& dev, double* d_pi, double* d_q, int naux, int m, double weight, double spin_factor,
                          int xring_kind, double& ec_drpa, double& t_chol, LowRankFactor<T>& out) {
  constexpr bool single = std::is_same_v<T, float>;
  const double tc0 = now_sec();
  const double pi_frob2 = frob_norm2(dev, d_pi, naux);
  const double pi_frob = std::sqrt(pi_frob2);
  const double skip_thr = single ? 1e-8 : 1e-12;
  const double w_pref = spin_factor * (std::fabs(weight) / kTwoPi);
  const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);
  out.freq_idx = m;
  out.rank = 0;
  out.data.clear();

  // Rigorous Cauchy-Schwarz bound: |Piece-2(w_m)| <= w_pref * ||Pi||_F * sum_p q_p * Delta m(q_p) <= dm_slope * w_pref * ||Pi||_F^3.
  if (dm_slope * w_pref * pi_frob2 * pi_frob < skip_thr) {
    const double trace = trace_and_add_identity(dev, d_pi, naux);
    const int info = dense_solver::potrf_real(dev, d_pi, naux);
    LDFT_REQUIRE(info == 0, "gto_rpa: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
    ec_drpa += (weight / kTwoPi) * (logdet_from_cholesky(dev, d_pi, naux) - trace);
    t_chol += now_sec() - tc0;
    return;
  }

  dense_solver::syevd_real(dev, d_pi, naux, d_q);
  std::vector<double> h_q(naux);
  dev.download(h_q.data(), d_q, static_cast<std::size_t>(naux) * sizeof(double));
  double tr_drpa = 0.0;
  int p_start = naux;
  std::vector<double> h_sdm(naux, 0.0);
  double cum_err = 0.0;
  for (int p = 0; p < naux; ++p) {
    const double qp = h_q[p] > 0.0 ? h_q[p] : 0.0;
    tr_drpa += (qp < 1e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
                           : (std::log1p(qp) - qp);
    const double dmq = delta_m_eval(qp, xring_kind);
    h_sdm[p] = std::sqrt(dmq);
    if (p_start == naux) {
      cum_err += w_pref * pi_frob * qp * dmq;
      if (cum_err > skip_thr) p_start = p;
    }
  }
  ec_drpa += (weight / kTwoPi) * tr_drpa;

  const int r_m = naux - p_start;
  if (r_m > 0) {
    ArenaScope lsc(dev.arena());
    double* d_sdm = dev.arena().alloc<double>(r_m);
    T* d_lm = dev.arena().alloc<T>(static_cast<i64>(naux) * r_m);
    dev.upload(d_sdm, h_sdm.data() + p_start, static_cast<std::size_t>(r_m) * sizeof(double));
    const double* u_base = d_pi + static_cast<i64>(p_start) * naux;
    const i64 tot = static_cast<i64>(naux) * r_m;
    parallel_for(dev, tot, [=] __device__(i64 idx) {
      const int c = static_cast<int>(idx / naux);
      d_lm[idx] = static_cast<T>(u_base[idx] * d_sdm[c]);
    });
    out.rank = r_m;
    out.data.resize(static_cast<std::size_t>(tot));
    dev.download(out.data.data(), d_lm, static_cast<std::size_t>(tot) * sizeof(T));
  }
  t_chol += now_sec() - tc0;
}

// Canonical regularized OS/SS RI-MP2 over in-core B_ia with optional snake rank partition.
template <class T>
void canonical_mp2_in_core(Device& dev, const T* d_bia, const double* d_eo, const double* d_ev, int naux, int nocc,
                           int nvirt, RpaReg reg, int slices, std::size_t chunk_budget_bytes, RpaResult& res,
                           int rank = 0, int nrank = 1) {
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  const std::size_t pair_bytes = static_cast<std::size_t>(nv2) * sizeof(T);
  const std::size_t cap = std::min<std::size_t>(chunk_budget_bytes, 256ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvirt, 1));
  const int jb_max =
      std::min({nocc, max_jb_int, std::max(1, static_cast<int>(cap / std::max<std::size_t>(pair_bytes, 1)))});
  ArenaScope sc(dev.arena());
  T* d_chunk = dev.arena().alloc<T>(static_cast<i64>(jb_max) * nv2);
  double* d_acc = dev.arena().alloc_zero<double>(3);
  const i64 sv = static_cast<i64>(naux) * nvirt;
  const double t0 = now_sec();
  for (int i = 0; i < nocc; ++i) {
    if (!rank_owns_i(i, rank, nrank)) continue;
    const T* bi = d_bia + static_cast<i64>(i) * sv;
    for (int j0 = i; j0 < nocc; j0 += jb_max) {
      const int jb = std::min(jb_max, nocc - j0);
      const T* bj = d_bia + static_cast<i64>(j0) * sv;
      rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux, static_cast<T>(0),
                    d_chunk, nvirt, slices);
      const i64 tot = static_cast<i64>(jb) * nv2;
      const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
      mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
          d_chunk, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, true, false, 0.0, nullptr, nullptr, 0, d_acc);
      LDFT_CUDA(gpuGetLastError());
    }
  }
  double h_acc[3] = {0.0, 0.0, 0.0};
  dev.download(h_acc, d_acc, 3 * sizeof(double));
  res.t_gemm += now_sec() - t0;
  res.ec_os_mp2 += h_acc[0];
  res.ec_drpa += h_acc[0];
  res.ec_ss_mp2 += h_acc[1];
  res.ec_xring += h_acc[1];
}

// Canonical UKS opposite-spin (alpha-beta) regularized RI-MP2 over in-core (d_bia_a, d_bia_b) with optional rank split.
template <class T>
void canonical_mp2_os_ab_in_core(Device& dev, const T* d_bia_a, const T* d_bia_b, const double* d_eoa,
                                 const double* d_eva, const double* d_eob, const double* d_evb, int naux, int na,
                                 int nva, int nb, int nvb, RpaReg reg, int slices, std::size_t chunk_budget_bytes,
                                 RpaResult& res, int rank = 0, int nrank = 1) {
  const i64 nvab = static_cast<i64>(nva) * nvb;
  const std::size_t pair_bytes = static_cast<std::size_t>(nvab) * sizeof(T);
  const std::size_t cap = std::min<std::size_t>(chunk_budget_bytes, 256ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvb, 1));
  const int jb_max =
      std::min({nb, max_jb_int, std::max(1, static_cast<int>(cap / std::max<std::size_t>(pair_bytes, 1)))});
  ArenaScope sc(dev.arena());
  T* d_chunk = dev.arena().alloc<T>(static_cast<i64>(jb_max) * nvab);
  double* d_acc = dev.arena().alloc_zero<double>(1);
  const i64 sva = static_cast<i64>(naux) * nva;
  const i64 svb = static_cast<i64>(naux) * nvb;
  const double t0 = now_sec();
  for (int i = 0; i < na; ++i) {
    if (!rank_owns_i(i, rank, nrank)) continue;
    const T* bi = d_bia_a + static_cast<i64>(i) * sva;
    for (int j0 = 0; j0 < nb; j0 += jb_max) {
      const int jb = std::min(jb_max, nb - j0);
      const T* bj = d_bia_b + static_cast<i64>(j0) * svb;
      rpa_gemm_t<T>(dev, 'T', 'N', nva, jb * nvb, naux, static_cast<T>(1), bi, naux, bj, naux, static_cast<T>(0),
                    d_chunk, nva, slices);
      const i64 tot = static_cast<i64>(jb) * nvab;
      const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
      mp2_os_ab_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
          d_chunk, d_eoa, d_eva, d_eob, d_evb, i, j0, jb, nva, nvb, reg.kind, reg.param, d_acc);
      LDFT_CUDA(gpuGetLastError());
    }
  }
  double h_os = 0.0;
  dev.download(&h_os, d_acc, sizeof(double));
  res.t_gemm += now_sec() - t0;
  res.ec_os_mp2 += h_os;
  res.ec_drpa += h_os;
}

// Fused low-rank exchange-ring + optional canonical regularized OS/SS MP2 contraction for one spin channel
// over in-core d_bia (naux x nov). Evaluates A_ij ONCE per frequency batch (ONCE total when all active L_m fit!),
// automatically batching frequencies if R_tot * nov exceeds available arena headroom.
template <class T>
void fused_xring_mp2_channel_in_core(Device& dev, const T* d_bia, const double* d_eo, const double* d_ev, int naux,
                                     int nocc, int nvirt, const double* omegas, const double* weights, int nomega_rpa,
                                     double spin_x2, bool do_mp2, RpaReg reg, int slices,
                                     const std::vector<LowRankFactor<T>>& factors, double& ec_os_out, double& ec_ss_out,
                                     double& ec_xring_out, double& t_xring, int rank = 0, int nrank = 1) {
  if (!d_bia || nocc <= 0 || nvirt <= 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  const i64 sv = static_cast<i64>(naux) * nvirt;
  const double tx0 = now_sec();

  // Gather active factors (rank > 0)
  std::vector<const LowRankFactor<T>*> active;
  active.reserve(factors.size());
  for (const auto& f : factors)
    if (f.rank > 0) active.push_back(&f);

  ArenaScope base_sc(dev.arena());
  double* d_om = dev.arena().alloc<double>(nomega_rpa);
  double* d_wt = dev.arena().alloc<double>(nomega_rpa);
  double* d_acc = dev.arena().alloc_zero<double>(3);
  dev.upload(d_om, omegas, static_cast<std::size_t>(nomega_rpa) * sizeof(double));
  dev.upload(d_wt, weights, static_cast<std::size_t>(nomega_rpa) * sizeof(double));

  const std::size_t reserve = single ? (96ULL << 20) : (192ULL << 20);
  const std::size_t rem_all = dev.arena().capacity() - dev.arena().used();
  const std::size_t usable = rem_all > reserve ? rem_all - reserve : rem_all / 2;
  const std::size_t pair_bytes = static_cast<std::size_t>(nv2) * sizeof(T);
  const std::size_t chunk_cap = std::min<std::size_t>(usable / 3, 128ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvirt, 1));
  const int jb_max =
      std::min({nocc, max_jb_int, std::max(1, static_cast<int>(chunk_cap / std::max<std::size_t>(pair_bytes, 1)))});
  T* d_achunk = dev.arena().alloc<T>(static_cast<i64>(jb_max) * nv2);
  T* d_wchunk = active.empty() ? nullptr : dev.arena().alloc<T>(static_cast<i64>(jb_max) * nv2);

  // If no active Piece-2 frequencies, run a single pass for Piece-1 + optional MP2!
  if (active.empty()) {
    for (int i = 0; i < nocc; ++i) {
      if (!rank_owns_i(i, rank, nrank)) continue;
      const T* bi = d_bia + static_cast<i64>(i) * sv;
      for (int j0 = i; j0 < nocc; j0 += jb_max) {
        const int jb = std::min(jb_max, nocc - j0);
        const T* bj = d_bia + static_cast<i64>(j0) * sv;
        rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                      static_cast<T>(0), d_achunk, nvirt, slices);
        const i64 tot = static_cast<i64>(jb) * nv2;
        const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
        mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
            d_achunk, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_mp2, true, spin_x2, d_om, d_wt, nomega_rpa,
            d_acc);
        LDFT_CUDA(gpuGetLastError());
      }
    }
    double h_acc[3] = {0.0, 0.0, 0.0};
    dev.download(h_acc, d_acc, 3 * sizeof(double));
    ec_os_out += h_acc[0];
    ec_ss_out += h_acc[1];
    ec_xring_out += h_acc[2];
    t_xring += now_sec() - tx0;
    return;
  }

  // Budget for concatenated L_batch (naux x R_batch) + Btilde_batch (R_batch x nov).
  // Split any single factor exceeding max_r_batch into column slices (Delta M = sum_s L_s L_s^T is additive).
  const std::size_t rem_bt = dev.arena().capacity() - dev.arena().used();
  const std::size_t bt_budget =
      std::min<std::size_t>(rem_bt > reserve ? rem_bt - reserve : rem_bt / 2, 768ULL << 20);
  const std::size_t per_rank_bytes = static_cast<std::size_t>(naux + nov) * sizeof(T);
  const int max_r_batch = std::max(1, static_cast<int>(bt_budget / std::max<std::size_t>(per_rank_bytes, 1)));

  struct FactorSlice {
    const LowRankFactor<T>* f;
    int col_off;
    int cols;
  };
  std::vector<FactorSlice> slices_vec;
  slices_vec.reserve(active.size());
  for (const auto* f : active) {
    for (int c0 = 0; c0 < f->rank; c0 += max_r_batch) {
      slices_vec.push_back({f, c0, std::min(max_r_batch, f->rank - c0)});
    }
  }

  std::size_t f_pos = 0;
  bool first_batch = true;
  while (f_pos < slices_vec.size()) {
    int r_batch = 0;
    std::size_t f_end = f_pos;
    while (f_end < slices_vec.size()) {
      const int next_r = slices_vec[f_end].cols;
      if (f_end > f_pos && r_batch + next_r > max_r_batch) break;
      r_batch += next_r;
      ++f_end;
    }

    ArenaScope bsc(dev.arena());
    T* d_lbatch = dev.arena().alloc<T>(static_cast<i64>(naux) * r_batch);
    T* d_btilde = dev.arena().alloc<T>(static_cast<i64>(r_batch) * nov);
    std::vector<int> offsets(f_end - f_pos);
    int cur_off = 0;
    for (std::size_t idx = f_pos; idx < f_end; ++idx) {
      offsets[idx - f_pos] = cur_off;
      const auto& fs = slices_vec[idx];
      dev.upload(d_lbatch + static_cast<i64>(cur_off) * naux,
                 fs.f->data.data() + static_cast<i64>(fs.col_off) * naux,
                 static_cast<std::size_t>(naux) * fs.cols * sizeof(T));
      cur_off += fs.cols;
    }
    // Single large GEMM projects ALL active factor slices in this batch: Btilde = L_batch^T * B_ia (r_batch x nov)
    rpa_gemm_t<T>(dev, 'T', 'N', r_batch, static_cast<int>(nov), naux, static_cast<T>(1), d_lbatch, naux, d_bia, naux,
                  static_cast<T>(0), d_btilde, r_batch, slices);

    const i64 sv_bt = static_cast<i64>(r_batch) * nvirt;
    for (int i = 0; i < nocc; ++i) {
      if (!rank_owns_i(i, rank, nrank)) continue;
      const T* bi = d_bia + static_cast<i64>(i) * sv;
      const T* bti_base = d_btilde + static_cast<i64>(i) * sv_bt;
      for (int j0 = i; j0 < nocc; j0 += jb_max) {
        const int jb = std::min(jb_max, nocc - j0);
        const T* bj = d_bia + static_cast<i64>(j0) * sv;
        const T* btj_base = d_btilde + static_cast<i64>(j0) * sv_bt;
        rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                      static_cast<T>(0), d_achunk, nvirt, slices);
        const i64 tot = static_cast<i64>(jb) * nv2;
        const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
        if (first_batch) {
          mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
              d_achunk, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_mp2, true, spin_x2, d_om, d_wt,
              nomega_rpa, d_acc);
          LDFT_CUDA(gpuGetLastError());
        }
        for (std::size_t idx = f_pos; idx < f_end; ++idx) {
          const auto& fs = slices_vec[idx];
          const int off_m = offsets[idx - f_pos];
          const int r_m = fs.cols;
          const int m = fs.f->freq_idx;
          rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_m, static_cast<T>(1), bti_base + off_m, r_batch,
                        btj_base + off_m, r_batch, static_cast<T>(0), d_wchunk, nvirt, slices);
          const double pref = spin_x2 * (weights[m] / kTwoPi);
          xring_piece2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
              d_achunk, d_wchunk, d_eo, d_ev, i, j0, jb, nvirt, omegas[m], pref, &d_acc[2]);
          LDFT_CUDA(gpuGetLastError());
        }
      }
    }
    first_batch = false;
    f_pos = f_end;
  }

  double h_acc[3] = {0.0, 0.0, 0.0};
  dev.download(h_acc, d_acc, 3 * sizeof(double));
  ec_os_out += h_acc[0];
  ec_ss_out += h_acc[1];
  ec_xring_out += h_acc[2];
  t_xring += now_sec() - tx0;
}

// Occupied-chunked fallback for giant molecules where full B_ov exceeds arena in xring modes.
void xring_mp2_channel_chunked(const RpaFitRef& df, Device& dev, const double* d_co, const double* d_cv, const double* d_eo,
                               const double* d_ev, int nocc, int nvirt, const double* omegas, const double* weights,
                               int nomega_rpa, double spin_x2, bool do_mp2, RpaReg reg, int slices,
                               const std::vector<LowRankFactor<double>>& factors, double& ec_os_out, double& ec_ss_out,
                               double& ec_xring_out, double& t_bia, double& t_xring) {
  if (nocc <= 0 || nvirt <= 0) return;
  const int nao = df.nao(), naux = df.naux();
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  const i64 sv = static_cast<i64>(naux) * nvirt;

  std::vector<const LowRankFactor<double>*> active;
  int r_tot = 0;
  for (const auto& f : factors) {
    if (f.rank > 0) {
      active.push_back(&f);
      r_tot += f.rank;
    }
  }

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  double* d_om = ar.alloc<double>(nomega_rpa);
  double* d_wt = ar.alloc<double>(nomega_rpa);
  double* d_acc = ar.alloc_zero<double>(3);
  dev.upload(d_om, omegas, static_cast<std::size_t>(nomega_rpa) * sizeof(double));
  dev.upload(d_wt, weights, static_cast<std::size_t>(nomega_rpa) * sizeof(double));

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t headroom = std::min<std::size_t>(avail * 2 / 3, 2048ULL << 20);
  const std::size_t usable = avail > headroom ? avail - headroom : avail / 3;
  const std::size_t pair_need = static_cast<std::size_t>(2LL * nv2) * sizeof(double);
  const int r_cap_l = std::max(1, static_cast<int>((usable / 4) / std::max<std::size_t>(static_cast<std::size_t>(naux) * sizeof(double), 1)));
  const int max_r_batch = active.empty() ? 0 : std::max(1, std::min({r_tot, 2 * naux, r_cap_l}));
  const std::size_t l_need = static_cast<std::size_t>(naux) * max_r_batch * sizeof(double);
  const std::size_t per_occ = static_cast<std::size_t>(2LL * (naux + max_r_batch) * nvirt) * sizeof(double);
  LDFT_REQUIRE(usable > pair_need + l_need + per_occ, "gto_rpa: insufficient arena for chunked xring");
  const int ib = std::min(nocc, std::max(1, static_cast<int>((usable - pair_need - l_need) / per_occ)));

  double* d_bi = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
  double* d_bj = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
  double* d_pair = ar.alloc<double>(nv2);
  double* d_wpair = active.empty() ? nullptr : ar.alloc<double>(nv2);

  struct ChunkSlice {
    const LowRankFactor<double>* f;
    int col_off;
    int cols;
  };
  std::vector<ChunkSlice> cslices;
  for (const auto* f : active) {
    for (int c0 = 0; c0 < f->rank; c0 += max_r_batch) {
      cslices.push_back({f, c0, std::min(max_r_batch, f->rank - c0)});
    }
  }

  std::size_t f_pos = 0;
  bool first_batch = true;
  do {
    int r_batch = 0;
    std::size_t f_end = f_pos;
    while (f_end < cslices.size()) {
      const int nr = cslices[f_end].cols;
      if (f_end > f_pos && r_batch + nr > max_r_batch) break;
      r_batch += nr;
      ++f_end;
    }
    ArenaScope bsc(ar);
    double* d_lbatch = r_batch > 0 ? ar.alloc<double>(static_cast<i64>(naux) * r_batch) : nullptr;
    double* d_bti = r_batch > 0 ? ar.alloc<double>(static_cast<i64>(r_batch) * ib * nvirt) : nullptr;
    double* d_btj = r_batch > 0 ? ar.alloc<double>(static_cast<i64>(r_batch) * ib * nvirt) : nullptr;
    std::vector<int> offsets(f_end - f_pos);
    int cur = 0;
    for (std::size_t idx = f_pos; idx < f_end; ++idx) {
      offsets[idx - f_pos] = cur;
      const auto& cs = cslices[idx];
      dev.upload(d_lbatch + static_cast<i64>(cur) * naux,
                 cs.f->data.data() + static_cast<i64>(cs.col_off) * naux,
                 static_cast<std::size_t>(naux) * cs.cols * sizeof(double));
      cur += cs.cols;
    }

    for (int i0 = 0; i0 < nocc; i0 += ib) {
      const int ic = std::min(ib, nocc - i0);
      double t0 = now_sec();
      df.mo_ov_tensor(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bi);
      dev.sync();
      t_bia += now_sec() - t0;
      const double tx0 = now_sec();
      if (r_batch > 0)
        rpa_gemm(dev, 'T', 'N', r_batch, ic * nvirt, naux, 1.0, d_lbatch, naux, d_bi, naux, 0.0, d_bti, r_batch, slices);
      t_xring += now_sec() - tx0;
      for (int j0 = i0; j0 < nocc; j0 += ib) {
        const int jc = std::min(ib, nocc - j0);
        const double* bj_base = d_bi;
        const double* btj_base = d_bti;
        if (j0 != i0) {
          double t1 = now_sec();
          df.mo_ov_tensor(d_co + static_cast<i64>(j0) * nao, jc, d_cv, nvirt, d_bj);
          dev.sync();
          t_bia += now_sec() - t1;
          bj_base = d_bj;
          if (r_batch > 0) {
            const double tx1 = now_sec();
            rpa_gemm(dev, 'T', 'N', r_batch, jc * nvirt, naux, 1.0, d_lbatch, naux, d_bj, naux, 0.0, d_btj, r_batch,
                     slices);
            t_xring += now_sec() - tx1;
            btj_base = d_btj;
          }
        }
        const double tx2 = now_sec();
        const i64 sv_bt = static_cast<i64>(r_batch) * nvirt;
        const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (nv2 + 127) / 128));
        for (int ii = 0; ii < ic; ++ii) {
          const int i = i0 + ii;
          const int jj_start = (j0 == i0) ? ii : 0;
          for (int jj = jj_start; jj < jc; ++jj) {
            const int j = j0 + jj;
            rpa_gemm(dev, 'T', 'N', nvirt, nvirt, naux, 1.0, d_bi + static_cast<i64>(ii) * sv, naux,
                     bj_base + static_cast<i64>(jj) * sv, naux, 0.0, d_pair, nvirt, slices);
            if (first_batch) {
              mp2_os_ss_x2_accum_kernel<double><<<nb_blk, 128, 0, dev.stream()>>>(
                  d_pair, d_eo, d_ev, i, j, 1, nvirt, reg.kind, reg.param, do_mp2, true, spin_x2, d_om, d_wt,
                  nomega_rpa, d_acc);
              LDFT_CUDA(gpuGetLastError());
            }
            for (std::size_t idx = f_pos; idx < f_end; ++idx) {
              const auto& cs = cslices[idx];
              const int off_m = offsets[idx - f_pos];
              const int m = cs.f->freq_idx;
              rpa_gemm(dev, 'T', 'N', nvirt, nvirt, cs.cols, 1.0, d_bti + static_cast<i64>(ii) * sv_bt + off_m, r_batch,
                       btj_base + static_cast<i64>(jj) * sv_bt + off_m, r_batch, 0.0, d_wpair, nvirt, slices);
              const double pref = spin_x2 * (weights[m] / kTwoPi);
              xring_piece2_accum_kernel<double><<<nb_blk, 128, 0, dev.stream()>>>(
                  d_pair, d_wpair, d_eo, d_ev, i, j, 1, nvirt, omegas[m], pref, &d_acc[2]);
              LDFT_CUDA(gpuGetLastError());
            }
          }
        }
        dev.sync();
        t_xring += now_sec() - tx2;
      }
    }
    first_batch = false;
    f_pos = f_end;
  } while (f_pos < cslices.size());

  double h_acc[3] = {0.0, 0.0, 0.0};
  dev.download(h_acc, d_acc, 3 * sizeof(double));
  ec_os_out += h_acc[0];
  ec_ss_out += h_acc[1];
  ec_xring_out += h_acc[2];
}

// Accumulate Pi_sigma(iw_k) into d_pi_batch directly from an already-built in-core d_bia.
template <class T>
void accumulate_spin_pi_from_bia(Device& dev, const T* d_bia, int naux, int nocc, int nvirt, const double* d_eo,
                                 const double* d_ev, const double* omegas, int m0, int mc, double* d_pi_batch,
                                 int ozaki_slices, RpaResult& res) {
  if (!d_bia || nocc <= 0 || nvirt <= 0 || mc <= 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  ArenaScope sc(dev.arena());
  T* d_w = dev.arena().alloc<T>(static_cast<i64>(naux) * nov);
  T* d_prod = single ? dev.arena().alloc<T>(nnaux) : nullptr;
  const double t0 = now_sec();
  for (int k = 0; k < mc; ++k) {
    scale_bia_t<T>(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, omegas[m0 + k], 1.0, d_w);
    if constexpr (single) {
      gemm_batched(dev, 'N', 'T', naux, naux, static_cast<int>(nov), 1.0f, d_w, naux, 0, d_w, naux, 0, 0.0f, d_prod,
                   naux, 0, 1);
      add_f32_to_f64(dev, d_prod, d_pi_batch + static_cast<i64>(k) * nnaux, nnaux);
    } else {
      rpa_gemm(dev, 'N', 'T', naux, naux, static_cast<int>(nov), 1.0, d_w, naux, d_w, naux, 1.0,
               d_pi_batch + static_cast<i64>(k) * nnaux, naux, ozaki_slices);
    }
  }
  dev.sync();
  res.t_gemm += now_sec() - t0;
}

void accumulate_spin_pi_uks(const RpaFitRef& df, Device& dev, const double* d_co, int nocc, const double* d_cv, int nvirt,
                            const double* d_eo, const double* d_ev, const double* omegas, int m0, int mc,
                            double* d_pi_batch, int ozaki_slices, bool use_f32, RpaResult& res) {
  if (nocc <= 0 || nvirt <= 0) return;
  const int nao = df.nao(), naux = df.naux();
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const std::size_t avail = ar.capacity() - ar.used();
  if (use_f32) {
    const std::size_t need = static_cast<std::size_t>(2LL * naux * nov + nnaux) * sizeof(float) + (128ULL << 20);
    if (need <= avail) {
      float* d_bia = ar.alloc<float>(static_cast<i64>(naux) * nov);
      dev.sync();
      double t0 = now_sec();
      df.mo_ov_tensor_f32(d_co, nocc, d_cv, nvirt, d_bia);
      dev.sync();
      res.t_bia += now_sec() - t0;
      accumulate_spin_pi_from_bia(dev, d_bia, naux, nocc, nvirt, d_eo, d_ev, omegas, m0, mc, d_pi_batch, ozaki_slices,
                                  res);
      return;
    }
  }
  const std::size_t need64 = static_cast<std::size_t>(2LL * naux * nov) * sizeof(double) + (256ULL << 20);
  if (need64 <= avail) {
    double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * nov);
    dev.sync();
    double t0 = now_sec();
    df.mo_ov_tensor(d_co, nocc, d_cv, nvirt, d_bia);
    dev.sync();
    res.t_bia += now_sec() - t0;
    accumulate_spin_pi_from_bia(dev, d_bia, naux, nocc, nvirt, d_eo, d_ev, omegas, m0, mc, d_pi_batch, ozaki_slices,
                                res);
    return;
  }
  const std::size_t headroom = std::min<std::size_t>(avail * 2 / 3, 2560ULL << 20);
  const std::size_t usable = avail > headroom ? avail - headroom : avail / 3;
  const std::size_t per_occ = static_cast<std::size_t>(2LL * naux * nvirt) * sizeof(double);
  const int ib = std::min(nocc, std::max(1, static_cast<int>(usable / std::max<std::size_t>(per_occ, 1))));
  double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
  double* d_w = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
  for (int i0 = 0; i0 < nocc; i0 += ib) {
    const int ic = std::min(ib, nocc - i0);
    const int nov_c = ic * nvirt;
    dev.sync();
    double t0 = now_sec();
    df.mo_ov_tensor(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bia);
    dev.sync();
    res.t_bia += now_sec() - t0;
    const double tg = now_sec();
    for (int k = 0; k < mc; ++k) {
      scale_bia_t<double>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], 1.0, d_w);
      rpa_gemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_w, naux, d_w, naux, 1.0,
               d_pi_batch + static_cast<i64>(k) * nnaux, naux, ozaki_slices);
    }
    dev.sync();
    res.t_gemm += now_sec() - tg;
  }
}

// Helper for multi-GPU in-core worker management (peer-copies immutable B_ia once per worker and keeps
// worker Device handles live across multi-stage xring or fused RPA+MP2 without re-copying).
template <class T>
struct RksWorkers {
  int size = 1;
  Device& root;
  std::vector<int> ids;
  std::unique_ptr<RankThreads> team;
  std::vector<std::unique_ptr<Device>> devs;
  std::vector<const T*> bia;
  std::vector<const double*> eo, ev;
  bool released = false;

  RksWorkers(Device& rt, const T* root_bia, const double* root_eo, const double* root_ev, const double* h_eo,
             const double* h_ev, int naux, int nocc, int nvirt, const RpaDistribution* dist, std::size_t worker_ws)
      : size(dist ? dist->size : 1), root(rt), devs(size), bia(size, nullptr), eo(size, nullptr), ev(size, nullptr) {
    bia[0] = root_bia;
    eo[0] = root_eo;
    ev[0] = root_ev;
    if (size <= 1) return;
    ids.assign(dist->gpus, dist->gpus + size);
    team = std::make_unique<RankThreads>(ids, std::vector<Comm*>(size));
    const i64 nb = static_cast<i64>(naux) * nocc * nvirt;
    const std::size_t total_ws = worker_ws + sizeof(double) * (static_cast<i64>(nocc) + nvirt);
    const auto bytes = [&](int gpu) { return total_ws - (gpu == root.id() ? sizeof(T) * nb : 0); };
    team->run([&](int r) {
      if (!r || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
      std::size_t free_b, tot_b;
      LDFT_CUDA(gpuMemGetInfo(&free_b, &tot_b));
      const std::size_t reserve = std::max<std::size_t>(1ULL << 30, tot_b / 10);
      const auto copies = std::count(ids.begin() + 1, ids.end(), ids[r]);
      LDFT_REQUIRE(free_b > reserve && (free_b - reserve) / copies >= bytes(ids[r]),
                   "insufficient memory for in-core response workers on GPU " << ids[r]);
    });
    team->run([&](int r) {
      if (!r) return;
      devs[r].reset(Device::acquire(bytes(ids[r])));
      propagate_precision(root, *devs[r]);
      if (devs[r]->id() != root.id()) {
        auto& ar = devs[r]->arena();
        T* copy = ar.alloc<T>(nb);
        double* occ = ar.alloc<double>(nocc);
        double* virt = ar.alloc<double>(nvirt);
        devs[r]->upload(occ, h_eo, sizeof(double) * nocc);
        devs[r]->upload(virt, h_ev, sizeof(double) * nvirt);
        LDFT_CUDA(gpuMemcpyPeerAsync(copy, devs[r]->id(), root_bia, root.id(), sizeof(T) * nb, devs[r]->stream()));
        devs[r]->sync();
        bia[r] = copy;
        eo[r] = occ;
        ev[r] = virt;
      } else {
        bia[r] = root_bia;
        eo[r] = root_eo;
        ev[r] = root_ev;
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

  ~RksWorkers() {
    if (!released && size > 1 && team) {
      // On exception, destroy worker devices on their own threads to drain peer DMA before rewinding root arena.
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
struct UksWorkers {
  int size = 1;
  Device& root;
  std::vector<int> ids;
  std::unique_ptr<RankThreads> team;
  std::vector<std::unique_ptr<Device>> devs;
  std::vector<const T*> ba, bb;
  std::vector<const double*> eoa, eva, eob, evb;
  bool released = false;

  UksWorkers(Device& rt, const T* r_ba, const T* r_bb, const double* r_eoa, const double* r_eva, const double* r_eob,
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
    const i64 nba = static_cast<i64>(naux) * na * nva;
    const i64 nbb = static_cast<i64>(naux) * nb * nvb;
    const std::size_t b_bytes = sizeof(T) * static_cast<std::size_t>(nba + nbb);
    const std::size_t total_ws = worker_ws + sizeof(double) * static_cast<std::size_t>(na + nva + nb + nvb);
    const auto bytes = [&](int gpu) { return total_ws - (gpu == root.id() ? b_bytes : 0); };
    team->run([&](int r) {
      if (!r || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
      std::size_t free_b, tot_b;
      LDFT_CUDA(gpuMemGetInfo(&free_b, &tot_b));
      const std::size_t reserve = std::max<std::size_t>(1ULL << 30, tot_b / 10);
      const auto copies = std::count(ids.begin() + 1, ids.end(), ids[r]);
      LDFT_REQUIRE(free_b > reserve && (free_b - reserve) / copies >= bytes(ids[r]),
                   "insufficient memory for in-core UKS response workers on GPU " << ids[r]);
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
          devs[r]->upload(oa, h_eoa, sizeof(double) * na);
          devs[r]->upload(va, h_eva, sizeof(double) * nva);
          LDFT_CUDA(gpuMemcpyPeerAsync(ca, devs[r]->id(), r_ba, root.id(), sizeof(T) * nba, devs[r]->stream()));
          ba[r] = ca;
          eoa[r] = oa;
          eva[r] = va;
        }
        if (r_bb && nbb > 0) {
          T* cb = ar.alloc<T>(nbb);
          double* ob = ar.alloc<double>(nb);
          double* vb = ar.alloc<double>(nvb);
          devs[r]->upload(ob, h_eob, sizeof(double) * nb);
          devs[r]->upload(vb, h_evb, sizeof(double) * nvb);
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

  ~UksWorkers() {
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

struct Response {
  int naux, nocc, nvirt, nodes, mode, slices;
  double spin, response;
  const double *omega, *weight;
  RpaReg reg;

  void accumulate(Device& dev, double* pi, int m, RpaResult& res) const {
    const double start = now_sec();
    if (mode == 3 || mode == 4) {
      const double scale = mode == 4 ? weight[m] : weight[m] / (4.0 * kTwoPi);
      res.ec_drpa -= scale * frob_norm2(dev, pi, naux);
    } else {
      if (mode == 0 && spin >= 1.5) res.ec_os_mp2 -= (weight[m] / (4.0 * kTwoPi)) * frob_norm2(dev, pi, naux);
      const double trace = trace_and_add_identity(dev, pi, naux);
      const int info = dense_solver::potrf_real(dev, pi, naux);
      LDFT_REQUIRE(info == 0, "gto_rpa: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
      res.ec_drpa += (weight[m] / kTwoPi) * (logdet_from_cholesky(dev, pi, naux) - trace);
    }
    res.t_chol += now_sec() - start;
  }

  template <class T>
  void integrate_drpa(Device& dev, const T* bia, const double* eo, const double* ev, int first, int end,
                      RpaResult& res) const {
    constexpr bool single = std::is_same_v<T, float>;
    const int nov = nocc * nvirt;
    const i64 nn = static_cast<i64>(naux) * naux;
    ArenaScope sc(dev.arena());
    T* w = dev.arena().alloc<T>(static_cast<i64>(naux) * nov);
    T* product = single ? dev.arena().alloc<T>(nn) : nullptr;
    double* pi = dev.arena().alloc<double>(nn);
    for (int m = first; m < end; ++m) {
      const double tg = now_sec();
      if (mode == 4) scale_bia_laplace_t<T>(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], w);
      else scale_bia_t<T>(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], response, w);
      if constexpr (single) {
        gemm_batched(dev, 'N', 'T', naux, naux, nov, 1.0f, w, naux, 0, w, naux, 0, 0.0f, product, naux, 0, 1);
        promote_f32_to_f64(dev, product, pi, nn);
      } else {
        rpa_gemm(dev, 'N', 'T', naux, naux, nov, 1.0, w, naux, w, naux, 0.0, pi, naux, slices);
      }
      res.t_gemm += now_sec() - tg;
      accumulate(dev, pi, m, res);
    }
  }

  template <class T>
  void integrate_xring_factors(Device& dev, const T* bia, const double* eo, const double* ev, int first, int end,
                               int xring_kind, std::vector<LowRankFactor<T>>& factors, RpaResult& res) const {
    constexpr bool single = std::is_same_v<T, float>;
    const int nov = nocc * nvirt;
    const i64 nn = static_cast<i64>(naux) * naux;
    ArenaScope sc(dev.arena());
    T* w = dev.arena().alloc<T>(static_cast<i64>(naux) * nov);
    T* prod = single ? dev.arena().alloc<T>(nn) : nullptr;
    double* pi = dev.arena().alloc<double>(nn);
    double* q = dev.arena().alloc<double>(naux);
    for (int m = first; m < end; ++m) {
      const double tg = now_sec();
      scale_bia_t<T>(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], spin, w);
      if constexpr (single) {
        gemm_batched(dev, 'N', 'T', naux, naux, nov, 1.0f, w, naux, 0, w, naux, 0, 0.0f, prod, naux, 0, 1);
        promote_f32_to_f64(dev, prod, pi, nn);
      } else {
        rpa_gemm(dev, 'N', 'T', naux, naux, nov, 1.0, w, naux, w, naux, 0.0, pi, naux, slices);
      }
      dev.sync();
      res.t_gemm += now_sec() - tg;
      extract_xring_factor<T>(dev, pi, q, naux, m, weight[m], spin, xring_kind, res.ec_drpa, res.t_chol, factors[m]);
    }
  }

  // Runs modes 0, 3, 4, 8 (non-xring) in-core on 1 or dist->size GPUs.
  template <class T>
  void run_non_xring(Device& root, const T* bia, const double* eo, const double* ev, const double* h_eo,
                     const double* h_ev, const RpaDistribution* dist, std::size_t workspace, RpaResult& res) const {
    const bool fused_mp2 = (mode == 8) && (spin >= 1.5);
    const auto compute = [&](int r, int nrank, Device& dev, const T* b, const double* o, const double* v,
                             RpaResult& result) {
      const int first = static_cast<i64>(nodes) * r / nrank;
      const int end = static_cast<i64>(nodes) * (r + 1) / nrank;
      const double t = now_sec();
      integrate_drpa<T>(dev, b, o, v, first, end, result);
      if (fused_mp2) {
        const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
        const std::size_t rem = dev.arena().capacity() - dev.arena().used();
        const std::size_t resv = std::is_same_v<T, float> ? (128ULL << 20) : (256ULL << 20);
        const std::size_t budget = rem > resv ? rem - resv : static_cast<std::size_t>(nv2) * sizeof(T);
        RpaResult mp2{};
        canonical_mp2_in_core<T>(dev, b, o, v, naux, nocc, nvirt, reg, slices, budget, mp2, r, nrank);
        result.ec_os_mp2 = mp2.ec_os_mp2;
        result.ec_ss_mp2 = mp2.ec_ss_mp2;
        result.ec_xring = mp2.ec_ss_mp2;
        result.t_gemm += mp2.t_gemm;
      }
      LDFT_REQUIRE(std::isfinite(result.ec_drpa) && std::isfinite(result.ec_os_mp2) && std::isfinite(result.ec_ss_mp2),
                   "nonfinite response energy on rank " << r);
      if (dist) {
        dist->compute[r] = now_sec() - t;
        int* row = dist->layout + 4 * r;
        row[0] = dev.id();
        row[1] = first;
        row[2] = end - first;
        row[3] = sizeof(T);
      }
    };
    if (!dist || dist->size == 1) {
      compute(0, 1, root, bia, eo, ev, res);
      return;
    }
    const std::size_t w_extra = fused_mp2 ? std::min<std::size_t>(static_cast<std::size_t>(nvirt) * nvirt * sizeof(T) * nocc, 256ULL << 20) : 0;
    RksWorkers<T> pool(root, bia, eo, ev, h_eo, h_ev, naux, nocc, nvirt, dist, workspace + w_extra);
    std::vector<RpaResult> partial(pool.size);
    pool.team->run([&](int r) {
      compute(r, pool.size, pool.dev(r), pool.bia[r], pool.eo[r], pool.ev[r], r == 0 ? res : partial[r]);
    });
    pool.release_pool();
    for (int r = 1; r < pool.size; ++r) {
      res.ec_drpa += partial[r].ec_drpa;
      res.ec_os_mp2 += partial[r].ec_os_mp2;
      res.ec_ss_mp2 += partial[r].ec_ss_mp2;
      res.ec_xring += partial[r].ec_xring;
    }
  }

  // Runs modes 1, 2, 9, 10 (fast low-rank xring [+ fused regularized MP2]) in-core on 1 or dist->size GPUs.
  template <class T>
  void run_xring(Device& root, const T* bia, const double* eo, const double* ev, const double* h_eo, const double* h_ev,
                 const RpaDistribution* dist, std::size_t workspace, int xring_kind, bool do_mp2, RpaResult& res) const {
    const int size = dist ? dist->size : 1;
    std::vector<LowRankFactor<T>> factors(nodes);
    if (size == 1) {
      const double t = now_sec();
      integrate_xring_factors<T>(root, bia, eo, ev, 0, nodes, xring_kind, factors, res);
      fused_xring_mp2_channel_in_core<T>(root, bia, eo, ev, naux, nocc, nvirt, omega, weight, nodes, spin, do_mp2, reg,
                                         slices, factors, res.ec_os_mp2, res.ec_ss_mp2, res.ec_xring, res.t_xring, 0, 1);
      LDFT_REQUIRE(std::isfinite(res.ec_drpa) && std::isfinite(res.ec_xring) && std::isfinite(res.ec_os_mp2) &&
                       std::isfinite(res.ec_ss_mp2),
                   "nonfinite xring response energy");
      if (dist) {
        dist->compute[0] = now_sec() - t;
        dist->layout[0] = root.id();
        dist->layout[1] = 0;
        dist->layout[2] = nodes;
        dist->layout[3] = sizeof(T);
      }
      return;
    }

    RksWorkers<T> pool(root, bia, eo, ev, h_eo, h_ev, naux, nocc, nvirt, dist, workspace);
    std::vector<RpaResult> partial(size);
    std::vector<double> t_rank(size, 0.0);
    // Stage 1: Distributed frequency loop (Pi + syevd + compact L_m extraction into disjoint factors[m])
    pool.team->run([&](int r) {
      const int first = static_cast<i64>(nodes) * r / size;
      const int end = static_cast<i64>(nodes) * (r + 1) / size;
      const double t0 = now_sec();
      integrate_xring_factors<T>(pool.dev(r), pool.bia[r], pool.eo[r], pool.ev[r], first, end, xring_kind, factors,
                                 r == 0 ? res : partial[r]);
      t_rank[r] += now_sec() - t0;
      int* row = dist->layout + 4 * r;
      row[0] = pool.dev(r).id();
      row[1] = first;
      row[2] = end - first;
      row[3] = sizeof(T);
    });
    // Stage 2: Distributed snake-balanced pair-chunk contraction reusing the already-resident B_ia!
    pool.team->run([&](int r) {
      const double t0 = now_sec();
      RpaResult& out = (r == 0) ? res : partial[r];
      fused_xring_mp2_channel_in_core<T>(pool.dev(r), pool.bia[r], pool.eo[r], pool.ev[r], naux, nocc, nvirt, omega,
                                         weight, nodes, spin, do_mp2, reg, slices, factors, out.ec_os_mp2,
                                         out.ec_ss_mp2, out.ec_xring, out.t_xring, r, size);
      t_rank[r] += now_sec() - t0;
      LDFT_REQUIRE(std::isfinite(out.ec_drpa) && std::isfinite(out.ec_xring) && std::isfinite(out.ec_os_mp2) &&
                       std::isfinite(out.ec_ss_mp2),
                   "nonfinite xring response energy on rank " << r);
      dist->compute[r] = t_rank[r];
    });
    pool.release_pool();
    for (int r = 1; r < size; ++r) {
      res.ec_drpa += partial[r].ec_drpa;
      res.ec_xring += partial[r].ec_xring;
      res.ec_os_mp2 += partial[r].ec_os_mp2;
      res.ec_ss_mp2 += partial[r].ec_ss_mp2;
    }
  }
};

}  // namespace

RpaResult ri_drpa_impl(const RpaFitRef& df, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                       const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                       int xring_mode, int ozaki_slices, const RpaDistribution* dist, RpaReg reg) {
  RpaResult res;
  const bool screened_lr = xring_mode == 5, screened_sr = xring_mode == 6;
  if (screened_lr || screened_sr) {
    LDFT_REQUIRE(spin_factor == 2.0, "TenXC.screened requires a closed-shell response");
    xring_mode = screened_lr ? 0 : 4;
  }
  LDFT_REQUIRE((xring_mode >= 0 && xring_mode <= 4) || (xring_mode >= 7 && xring_mode <= 10),
               "gto_rpa: unsupported xring_mode " << xring_mode);
  const double response = screened_lr ? kTenXcScreening * spin_factor : spin_factor;
  const auto finish = [&]() {
    if (screened_lr) {
      constexpr double norm = 1.0 / (kTenXcScreening * kTenXcScreening);
      res.ec_drpa *= norm;
      res.ec_os_mp2 *= norm;
    } else if (screened_sr) {
      res.ec_drpa *= 0.5 * (kTenXcScreening - 1.0);
    }
    return res;
  };

  const bool canonical_mp2 = (xring_mode == 7);
  const bool fused_rpa_mp2 = (xring_mode == 8);
  const bool fused_xring_mp2 = (xring_mode == 9 || xring_mode == 10);
  const bool need_xring = (xring_mode == 1 || xring_mode == 2 || fused_xring_mp2);
  const int xring_kind = (xring_mode == 1 || xring_mode == 9) ? 1 : ((xring_mode == 2 || xring_mode == 10) ? 2 : 0);

  if (fused_rpa_mp2) {
    LDFT_REQUIRE(nomega >= 2 && (reg.kind != 0 || omegas[nomega - 1] >= 0.0),
                 "gto_rpa: fused mode 8 requires nomega >= 2 (RPA nodes + kappa >= 0)");
  }
  const int nomega_rpa = fused_rpa_mp2 ? (nomega - 1) : nomega;
  const RpaReg eff_reg = resolve_reg(reg, xring_mode, omegas, nomega);

  if (dist) {
    const int max_ranks = canonical_mp2 ? 1024 : std::min(1024, std::max(1, nomega_rpa));
    LDFT_REQUIRE(dist->size > 0 && dist->size <= max_ranks && dist->gpus && dist->layout && dist->compute,
                 "response_gpus requires valid rank count and layout buffers");
    LDFT_REQUIRE(nocc > 0 && nvirt > 0, "response_gpus requires active orbitals");
    LDFT_REQUIRE(ozaki_slices == -1 || ozaki_slices == 0 || (ozaki_slices >= 2 && ozaki_slices <= 9),
                 "invalid response precision");
  }
  if (nocc <= 0 || nvirt <= 0 || nomega <= 0) return res;
  if ((xring_mode == 3 || xring_mode == 4 || canonical_mp2) && spin_factor < 1.5) return res;

  Device& dev = df.device();
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  struct DrainOnError {
    Device& root;
    ~DrainOnError() {
      if (std::uncaught_exceptions()) (void)gpuStreamSynchronize(root.stream());
    }
  } drain{dev};

  const int nao = df.nao();
  const int naux = df.naux();
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  constexpr i64 max_elements = std::numeric_limits<std::size_t>::max() / 64;
  LDFT_REQUIRE(naux > 0 && nov <= std::numeric_limits<int>::max() && nov * naux <= max_elements &&
                   nnaux <= max_elements && static_cast<i64>(nao) * std::max(nocc, nvirt) <= max_elements,
               "RPA matrix dimensions out of range");
  if (dist) LDFT_REQUIRE(dist->gpus[0] == dev.id(), "response_gpus root must own the density fit");

  const Response calc{naux, nocc, nvirt, nomega_rpa, xring_mode, ozaki_slices, spin_factor, response, omegas, weights,
                      eff_reg};

  double* d_co = ar.alloc<double>(static_cast<i64>(nao) * nocc);
  double* d_cv = ar.alloc<double>(static_cast<i64>(nao) * nvirt);
  double* d_eo = ar.alloc<double>(nocc);
  double* d_ev = ar.alloc<double>(nvirt);
  dev.upload(d_co, co, static_cast<i64>(nao) * nocc * sizeof(double));
  dev.upload(d_cv, cv, static_cast<i64>(nao) * nvirt * sizeof(double));
  dev.upload(d_eo, eps_o, nocc * sizeof(double));
  dev.upload(d_ev, eps_v, nvirt * sizeof(double));

  const std::size_t avail = ar.capacity() - ar.used();
  const bool use_f32 = (ozaki_slices < 0);
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;

  // Mode 7: Canonical regularized OS+SS RI-MP2 (supports both 1-GPU and multi-GPU RpaDistribution!).
  if (canonical_mp2) {
    auto run_mp2_in_core = [&](auto* d_bia, std::size_t resv) {
      using T = std::remove_cv_t<std::remove_pointer_t<decltype(d_bia)>>;
      if (!dist || dist->size == 1) {
        const double t0 = now_sec();
        const std::size_t rem = ar.capacity() - ar.used();
        const std::size_t budget = rem > resv ? rem - resv : static_cast<std::size_t>(nv2) * sizeof(T);
        canonical_mp2_in_core<T>(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, eff_reg, ozaki_slices, budget, res, 0, 1);
        if (dist) {
          dist->compute[0] = now_sec() - t0;
          dist->layout[0] = dev.id();
          dist->layout[1] = 0;
          dist->layout[2] = nocc;
          dist->layout[3] = sizeof(T);
        }
        return;
      }
      const std::size_t pair_ws = std::min<std::size_t>(static_cast<std::size_t>(nocc) * nv2 * sizeof(T), 256ULL << 20);
      const std::size_t w_bytes = static_cast<std::size_t>(naux * nov) * sizeof(T) + pair_ws + resv;
      RksWorkers<T> pool(dev, d_bia, d_eo, d_ev, eps_o, eps_v, naux, nocc, nvirt, dist, w_bytes);
      std::vector<RpaResult> partial(pool.size);
      pool.team->run([&](int r) {
        const double t0 = now_sec();
        Device& d = pool.dev(r);
        const std::size_t rem = d.arena().capacity() - d.arena().used();
        const std::size_t budget = rem > resv ? rem - resv : static_cast<std::size_t>(nv2) * sizeof(T);
        RpaResult& out = (r == 0) ? res : partial[r];
        canonical_mp2_in_core<T>(d, pool.bia[r], pool.eo[r], pool.ev[r], naux, nocc, nvirt, eff_reg, ozaki_slices,
                                 budget, out, r, pool.size);
        LDFT_REQUIRE(std::isfinite(out.ec_os_mp2) && std::isfinite(out.ec_ss_mp2),
                     "nonfinite canonical MP2 energy on rank " << r);
        dist->compute[r] = now_sec() - t0;
        int* row = dist->layout + 4 * r;
        row[0] = d.id();
        row[1] = r;
        row[2] = count_owned_i(nocc, r, pool.size);
        row[3] = sizeof(T);
      });
      pool.release_pool();
      for (int r = 1; r < pool.size; ++r) {
        res.ec_os_mp2 += partial[r].ec_os_mp2;
        res.ec_drpa += partial[r].ec_drpa;
        res.ec_ss_mp2 += partial[r].ec_ss_mp2;
        res.ec_xring += partial[r].ec_xring;
      }
    };

    if (use_f32) {
      const std::size_t need_f32 = static_cast<std::size_t>(naux * nov + nv2) * sizeof(float) + (128ULL << 20);
      if (need_f32 <= avail) {
        float* d_bia_f = ar.alloc<float>(static_cast<i64>(naux) * nov);
        dev.sync();
        double t0 = now_sec();
        df.mo_ov_tensor_f32(d_co, nocc, d_cv, nvirt, d_bia_f);
        dev.sync();
        res.t_bia = now_sec() - t0;
        run_mp2_in_core(d_bia_f, 128ULL << 20);
        return finish();
      }
      LDFT_REQUIRE(!dist, "insufficient root arena for in-core FP32 canonical MP2");
    }
    const std::size_t need_f64 = static_cast<std::size_t>(naux * nov + nv2) * sizeof(double) + (256ULL << 20);
    if (need_f64 <= avail) {
      double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * nov);
      dev.sync();
      double t0 = now_sec();
      df.mo_ov_tensor(d_co, nocc, d_cv, nvirt, d_bia);
      dev.sync();
      res.t_bia = now_sec() - t0;
      run_mp2_in_core(d_bia, 256ULL << 20);
      return finish();
    }
    LDFT_REQUIRE(!dist, "insufficient root arena for in-core FP64 canonical MP2");

    // Occupied-chunked fallback for huge molecules where full B_ov exceeds arena.
    const std::size_t headroom = std::min<std::size_t>(avail * 2 / 3, 2560ULL << 20);
    const std::size_t usable = avail > headroom ? avail - headroom : avail / 3;
    const std::size_t per_occ = static_cast<std::size_t>(2LL * naux * nvirt) * sizeof(double);
    const std::size_t chunk_need = static_cast<std::size_t>(nv2) * sizeof(double);
    LDFT_REQUIRE(usable > chunk_need + per_occ, "gto_rpa: insufficient arena for chunked canonical MP2");
    const int ib = std::min(nocc, std::max(1, static_cast<int>((usable - chunk_need) / per_occ)));
    double* d_bi = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
    double* d_bj = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
    double* d_pair = ar.alloc<double>(nv2);
    double* d_acc = ar.alloc_zero<double>(3);
    const i64 sv = static_cast<i64>(naux) * nvirt;
    const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (nv2 + 127) / 128));
    for (int i0 = 0; i0 < nocc; i0 += ib) {
      const int ic = std::min(ib, nocc - i0);
      double t0 = now_sec();
      df.mo_ov_tensor(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bi);
      dev.sync();
      res.t_bia += now_sec() - t0;
      for (int j0 = i0; j0 < nocc; j0 += ib) {
        const int jc = std::min(ib, nocc - j0);
        const double* bj_base = d_bi;
        if (j0 != i0) {
          double t1 = now_sec();
          df.mo_ov_tensor(d_co + static_cast<i64>(j0) * nao, jc, d_cv, nvirt, d_bj);
          dev.sync();
          res.t_bia += now_sec() - t1;
          bj_base = d_bj;
        }
        const double tg = now_sec();
        for (int ii = 0; ii < ic; ++ii) {
          const int i = i0 + ii;
          const int jj_start = (j0 == i0) ? ii : 0;
          for (int jj = jj_start; jj < jc; ++jj) {
            const int j = j0 + jj;
            rpa_gemm(dev, 'T', 'N', nvirt, nvirt, naux, 1.0, d_bi + static_cast<i64>(ii) * sv, naux,
                     bj_base + static_cast<i64>(jj) * sv, naux, 0.0, d_pair, nvirt, ozaki_slices);
            mp2_os_ss_x2_accum_kernel<double><<<nb_blk, 128, 0, dev.stream()>>>(
                d_pair, d_eo, d_ev, i, j, 1, nvirt, eff_reg.kind, eff_reg.param, true, false, 0.0, nullptr, nullptr, 0,
                d_acc);
            LDFT_CUDA(gpuGetLastError());
          }
        }
        dev.sync();
        res.t_gemm += now_sec() - tg;
      }
    }
    double h_acc[3] = {0.0, 0.0, 0.0};
    dev.download(h_acc, d_acc, 3 * sizeof(double));
    res.ec_os_mp2 = h_acc[0];
    res.ec_drpa = h_acc[0];
    res.ec_ss_mp2 = h_acc[1];
    res.ec_xring = h_acc[1];
    return finish();
  }

  // In-core FP32 path (all modes 0..4, 8, 9, 10).
  if (use_f32) {
    const std::size_t xring_extra =
        need_xring ? (std::min<std::size_t>(static_cast<std::size_t>(2LL * naux * nov) * sizeof(float), 256ULL << 20) +
                      static_cast<std::size_t>(2LL * nv2) * sizeof(float))
                   : 0;
    const std::size_t need_f32 =
        static_cast<std::size_t>(2LL * naux * nov + nnaux) * sizeof(float) +
        static_cast<std::size_t>(nnaux) * sizeof(double) + xring_extra + (128ULL << 20);
    if (need_f32 <= avail) {
      float* d_bia_f = ar.alloc<float>(static_cast<i64>(naux) * nov);
      dev.sync();
      double t0 = now_sec();
      df.mo_ov_tensor_f32(d_co, nocc, d_cv, nvirt, d_bia_f);
      dev.sync();
      res.t_bia = now_sec() - t0;
      if (need_xring) {
        const bool do_mp2 = fused_xring_mp2 && (spin_factor >= 1.5);
        calc.run_xring<float>(dev, d_bia_f, d_eo, d_ev, eps_o, eps_v, dist, need_f32, xring_kind, do_mp2, res);
      } else {
        calc.run_non_xring<float>(dev, d_bia_f, d_eo, d_ev, eps_o, eps_v, dist, need_f32, res);
      }
      return finish();
    }
    LDFT_REQUIRE(!dist, "insufficient root arena for in-core FP32 response");
  }

  // In-core FP64 path (all modes 0..4, 8, 9, 10).
  const std::size_t xring_extra64 =
      need_xring ? (std::min<std::size_t>(static_cast<std::size_t>(2LL * naux * nov) * sizeof(double), 384ULL << 20) +
                    static_cast<std::size_t>(2LL * nv2) * sizeof(double))
                 : 0;
  const std::size_t need_full =
      static_cast<std::size_t>(2LL * naux * nov + nnaux) * sizeof(double) + xring_extra64 + (256ULL << 20);
  LDFT_REQUIRE(!dist || need_full <= avail, "insufficient root arena for in-core FP64 response");
  if (need_full <= avail) {
    double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * nov);
    dev.sync();
    double t0 = now_sec();
    df.mo_ov_tensor(d_co, nocc, d_cv, nvirt, d_bia);
    dev.sync();
    res.t_bia = now_sec() - t0;
    if (need_xring) {
      const bool do_mp2 = fused_xring_mp2 && (spin_factor >= 1.5);
      calc.run_xring<double>(dev, d_bia, d_eo, d_ev, eps_o, eps_v, dist, need_full, xring_kind, do_mp2, res);
    } else {
      calc.run_non_xring<double>(dev, d_bia, d_eo, d_ev, eps_o, eps_v, dist, need_full, res);
    }
    return finish();
  }

  // Occupied-chunked fallback for giant molecules where full B_ov exceeds GPU arena.
  const std::size_t headroom = std::min<std::size_t>(avail * 2 / 3, 2560ULL << 20);
  const std::size_t usable = avail > headroom ? avail - headroom : avail / 3;
  const std::size_t pi_bytes = static_cast<std::size_t>(nnaux) * sizeof(double);
  const std::size_t per_occ = static_cast<std::size_t>(2LL * naux * nvirt) * sizeof(double);
  int mb = std::min(nomega_rpa, std::max(1, static_cast<int>((usable / 2) / std::max<std::size_t>(pi_bytes, 1))));
  const std::size_t rem =
      usable > static_cast<std::size_t>(mb) * pi_bytes ? usable - static_cast<std::size_t>(mb) * pi_bytes : per_occ;
  int ib = std::min(nocc, std::max(1, static_cast<int>(rem / std::max<std::size_t>(per_occ, 1))));

  std::vector<LowRankFactor<double>> factors(need_xring ? nomega_rpa : 0);
  {
    ArenaScope csc(ar);
    double* d_pi_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
    double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
    double* d_w = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
    double* d_q = need_xring ? ar.alloc<double>(naux) : nullptr;

    for (int m0 = 0; m0 < nomega_rpa; m0 += mb) {
      const int mc = std::min(mb, nomega_rpa - m0);
      dev.zero(d_pi_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
      for (int i0 = 0; i0 < nocc; i0 += ib) {
        const int ic = std::min(ib, nocc - i0);
        const int nov_c = ic * nvirt;
        dev.sync();
        double t0 = now_sec();
        df.mo_ov_tensor(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_bia);
        dev.sync();
        res.t_bia += now_sec() - t0;

        const double tg = now_sec();
        for (int k = 0; k < mc; ++k) {
          if (xring_mode == 4)
            scale_bia_laplace_t<double>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], d_w);
          else
            scale_bia_t<double>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], response, d_w);
          double* pi_k = d_pi_batch + static_cast<i64>(k) * nnaux;
          rpa_gemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_w, naux, d_w, naux, 1.0, pi_k, naux, ozaki_slices);
        }
        dev.sync();
        res.t_gemm += now_sec() - tg;
      }
      for (int k = 0; k < mc; ++k) {
        double* pi_k = d_pi_batch + static_cast<i64>(k) * nnaux;
        if (need_xring)
          extract_xring_factor<double>(dev, pi_k, d_q, naux, m0 + k, weights[m0 + k], spin_factor, xring_kind,
                                       res.ec_drpa, res.t_chol, factors[m0 + k]);
        else
          calc.accumulate(dev, pi_k, m0 + k, res);
      }
    }
  }
  if (need_xring) {
    const bool do_mp2 = fused_xring_mp2 && (spin_factor >= 1.5);
    xring_mp2_channel_chunked(df, dev, d_co, d_cv, d_eo, d_ev, nocc, nvirt, omegas, weights, nomega_rpa, spin_factor,
                              do_mp2, eff_reg, ozaki_slices, factors, res.ec_os_mp2, res.ec_ss_mp2, res.ec_xring,
                              res.t_bia, res.t_xring);
  } else if (fused_rpa_mp2 && spin_factor >= 1.5) {
    const double z0 = 0.0, w1 = 1.0;
    RpaResult mp2 = ri_drpa_impl(df, co, nocc, cv, nvirt, eps_o, eps_v, &z0, &w1, 1, spin_factor, 7, ozaki_slices, nullptr,
                            eff_reg);
    res.ec_os_mp2 = mp2.ec_os_mp2;
    res.ec_ss_mp2 = mp2.ec_ss_mp2;
    res.ec_xring = mp2.ec_ss_mp2;
    res.t_bia += mp2.t_bia;
    res.t_gemm += mp2.t_gemm;
    res.t_xring += mp2.t_xring;
  }
  return finish();
}

RpaResult ri_drpa_uks_impl(const RpaFitRef& df, const double* co_a, int nocca, const double* cv_a, int nvirta,
                      const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                      int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                      const double* weights, int nomega, int xring_mode, int ozaki_slices, const RpaDistribution* dist,
                      RpaReg reg) {
  LDFT_REQUIRE(xring_mode == 0 || xring_mode == 1 || xring_mode == 2 || xring_mode == 7 || xring_mode == 8 ||
                   xring_mode == 9 || xring_mode == 10,
               "gto_rpa_uks: supported modes are 0 (dRPA), 1 (AC-SOSEX), 2 (AXK), 7 (MP2), 8 (fused dRPA+MP2), "
               "9 (fused dRPA+SOSEX+MP2), 10 (fused dRPA+AXK+MP2)");
  LDFT_REQUIRE(!df.direct(), "gto_rpa_uks: direct mode is unsupported; requires stored B");
  LDFT_REQUIRE(nomega > 0 && nocca >= 0 && noccb >= 0 && nvirta >= 0 && nvirtb >= 0, "gto_rpa_uks: invalid dimensions");
  RpaResult res{};
  if ((nocca == 0 || nvirta == 0) && (noccb == 0 || nvirtb == 0)) return res;

  const bool canonical_mp2 = (xring_mode == 7);
  const bool fused_rpa_mp2 = (xring_mode == 8);
  const bool fused_xring_mp2 = (xring_mode == 9 || xring_mode == 10);
  const bool need_xring = (xring_mode == 1 || xring_mode == 2 || fused_xring_mp2);
  const int xring_kind = (xring_mode == 1 || xring_mode == 9) ? 1 : ((xring_mode == 2 || xring_mode == 10) ? 2 : 0);

  if (fused_rpa_mp2) {
    LDFT_REQUIRE(nomega >= 2 && (reg.kind != 0 || omegas[nomega - 1] >= 0.0),
                 "gto_rpa_uks: fused mode 8 requires nomega >= 2 (RPA nodes + kappa >= 0)");
  }
  const int nomega_rpa = fused_rpa_mp2 ? (nomega - 1) : nomega;
  const RpaReg eff_reg = resolve_reg(reg, xring_mode, omegas, nomega);

  Device& dev = df.device();
  if (dist) {
    const int max_ranks = canonical_mp2 ? 1024 : std::min(1024, std::max(1, nomega_rpa));
    LDFT_REQUIRE(dist->size > 0 && dist->size <= max_ranks && dist->gpus && dist->layout && dist->compute,
                 "gto_rpa_uks: response_gpus requires valid rank count and layout buffers");
    LDFT_REQUIRE(dist->gpus[0] == dev.id(), "gto_rpa_uks: response_gpus root must own the density fit");
    LDFT_REQUIRE(ozaki_slices == -1 || ozaki_slices == 0 || (ozaki_slices >= 2 && ozaki_slices <= 9),
                 "gto_rpa_uks: invalid response precision");
  }

  auto& ar = dev.arena();
  ArenaScope sc(ar);
  struct DrainOnError {
    Device& root;
    ~DrainOnError() {
      if (std::uncaught_exceptions()) (void)gpuStreamSynchronize(root.stream());
    }
  } drain{dev};

  const int nao = df.nao(), naux = df.naux();
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const i64 nova = static_cast<i64>(nocca) * nvirta;
  const i64 novb = static_cast<i64>(noccb) * nvirtb;
  const i64 max_nov = std::max(nova, novb);
  const i64 max_nv2 = std::max({static_cast<i64>(nvirta) * nvirta, static_cast<i64>(nvirtb) * nvirtb,
                                static_cast<i64>(nvirta) * nvirtb, static_cast<i64>(1)});
  const bool use_f32 = (ozaki_slices < 0);

  double *d_coa = nullptr, *d_cva = nullptr, *d_eoa = nullptr, *d_eva = nullptr;
  if (nocca > 0 && nvirta > 0) {
    d_coa = ar.alloc<double>(static_cast<i64>(nao) * nocca);
    d_cva = ar.alloc<double>(static_cast<i64>(nao) * nvirta);
    d_eoa = ar.alloc<double>(nocca);
    d_eva = ar.alloc<double>(nvirta);
    dev.upload(d_coa, co_a, static_cast<i64>(nao) * nocca * sizeof(double));
    dev.upload(d_cva, cv_a, static_cast<i64>(nao) * nvirta * sizeof(double));
    dev.upload(d_eoa, eps_oa, nocca * sizeof(double));
    dev.upload(d_eva, eps_va, nvirta * sizeof(double));
  }
  double *d_cob = nullptr, *d_cvb = nullptr, *d_eob = nullptr, *d_evb = nullptr;
  if (noccb > 0 && nvirtb > 0) {
    d_cob = ar.alloc<double>(static_cast<i64>(nao) * noccb);
    d_cvb = ar.alloc<double>(static_cast<i64>(nao) * nvirtb);
    d_eob = ar.alloc<double>(noccb);
    d_evb = ar.alloc<double>(nvirtb);
    dev.upload(d_cob, co_b, static_cast<i64>(nao) * noccb * sizeof(double));
    dev.upload(d_cvb, cv_b, static_cast<i64>(nao) * nvirtb * sizeof(double));
    dev.upload(d_eob, eps_ob, noccb * sizeof(double));
    dev.upload(d_evb, eps_vb, nvirtb * sizeof(double));
  }

  // Helper: evaluate UKS frequency range [first, end) for either pure dRPA (extract_xring=false) or low-rank xring.
  auto uks_freq_slice = [&](auto* d_ba, auto* d_bb, Device& d, const double* eoa, const double* eva, const double* eob,
                            const double* evb, int first, int end, bool extract_xring, auto* factors_ptr,
                            RpaResult& out) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(d_ba)>>;
    constexpr bool single = std::is_same_v<T, float>;
    if (first >= end) return;
    ArenaScope rsc(d.arena());
    T* d_w = d.arena().alloc<T>(static_cast<i64>(naux) * max_nov);
    T* d_prod = single ? d.arena().alloc<T>(nnaux) : nullptr;
    double* d_pi = d.arena().alloc<double>(nnaux);
    double* d_q = extract_xring ? d.arena().alloc<double>(naux) : nullptr;
    for (int m = first; m < end; ++m) {
      d.zero(d_pi, static_cast<std::size_t>(nnaux) * sizeof(double));
      const double tg = now_sec();
      if (d_ba && nova > 0) {
        scale_bia_t<T>(d, d_ba, eoa, eva, naux, nocca, nvirta, omegas[m], 1.0, d_w);
        if constexpr (single) {
          gemm_batched(d, 'N', 'T', naux, naux, static_cast<int>(nova), 1.0f, d_w, naux, 0, d_w, naux, 0, 0.0f, d_prod,
                       naux, 0, 1);
          add_f32_to_f64(d, d_prod, d_pi, nnaux);
        } else {
          rpa_gemm(d, 'N', 'T', naux, naux, static_cast<int>(nova), 1.0, d_w, naux, d_w, naux, 1.0, d_pi, naux,
                   ozaki_slices);
        }
      }
      if (d_bb && novb > 0) {
        scale_bia_t<T>(d, d_bb, eob, evb, naux, noccb, nvirtb, omegas[m], 1.0, d_w);
        if constexpr (single) {
          gemm_batched(d, 'N', 'T', naux, naux, static_cast<int>(novb), 1.0f, d_w, naux, 0, d_w, naux, 0, 0.0f, d_prod,
                       naux, 0, 1);
          add_f32_to_f64(d, d_prod, d_pi, nnaux);
        } else {
          rpa_gemm(d, 'N', 'T', naux, naux, static_cast<int>(novb), 1.0, d_w, naux, d_w, naux, 1.0, d_pi, naux,
                   ozaki_slices);
        }
      }
      d.sync();
      out.t_gemm += now_sec() - tg;

      if (extract_xring) {
        // Use conservative 2.0 upper-bound spin factor for threshold check (sum of alpha + beta channels).
        extract_xring_factor<T>(d, d_pi, d_q, naux, m, weights[m], 2.0, xring_kind, out.ec_drpa, out.t_chol,
                                (*factors_ptr)[m]);
      } else {
        const double tc = now_sec();
        const double trace = trace_and_add_identity(d, d_pi, naux);
        const int info = dense_solver::potrf_real(d, d_pi, naux);
        LDFT_REQUIRE(info == 0, "gto_rpa_uks: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
        out.ec_drpa += (weights[m] / kTwoPi) * (logdet_from_cholesky(d, d_pi, naux) - trace);
        out.t_chol += now_sec() - tc;
      }
    }
  };

  // Unified in-core executor for ALL UKS modes (0, 1, 2, 7, 8, 9, 10) on 1 or dist->size GPUs.
  auto run_uks_in_core = [&](auto* d_ba, auto* d_bb, std::size_t worker_ws, std::size_t resv) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(d_ba)>>;
    const int size = dist ? dist->size : 1;

    auto run_mp2_on_rank = [&](Device& d, const T* ba_r, const T* bb_r, const double* eoa_r, const double* eva_r,
                               const double* eob_r, const double* evb_r, int r, int nrank, RpaResult& out) {
      const std::size_t rem = d.arena().capacity() - d.arena().used();
      const std::size_t budget = rem > resv ? rem - resv : static_cast<std::size_t>(max_nv2) * sizeof(T);
      if (nocca >= 2 && nvirta > 0 && ba_r) {
        RpaResult ta{};
        canonical_mp2_in_core<T>(d, ba_r, eoa_r, eva_r, naux, nocca, nvirta, eff_reg, ozaki_slices, budget, ta, r,
                                 nrank);
        out.ec_ss_mp2 += 0.5 * ta.ec_ss_mp2;
        out.t_gemm += ta.t_gemm;
      }
      if (noccb >= 2 && nvirtb > 0 && bb_r) {
        RpaResult tb{};
        canonical_mp2_in_core<T>(d, bb_r, eob_r, evb_r, naux, noccb, nvirtb, eff_reg, ozaki_slices, budget, tb, r,
                                 nrank);
        out.ec_ss_mp2 += 0.5 * tb.ec_ss_mp2;
        out.t_gemm += tb.t_gemm;
      }
      if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0 && ba_r && bb_r) {
        RpaResult tab{};
        canonical_mp2_os_ab_in_core<T>(d, ba_r, bb_r, eoa_r, eva_r, eob_r, evb_r, naux, nocca, nvirta, noccb, nvirtb,
                                       eff_reg, ozaki_slices, budget, tab, r, nrank);
        out.ec_os_mp2 += tab.ec_os_mp2;
        out.t_gemm += tab.t_gemm;
      }
    };

    if (need_xring) {
      std::vector<LowRankFactor<T>> factors(nomega_rpa);
      auto run_xring_rank = [&](Device& d, const T* ba_r, const T* bb_r, const double* eoa_r, const double* eva_r,
                                const double* eob_r, const double* evb_r, int r, int nrank, RpaResult& out) {
        if (ba_r && nocca > 0 && nvirta > 0) {
          double dummy_os = 0.0, ss_a = 0.0;
          const bool do_ss_a = fused_xring_mp2 && (nocca >= 2);
          fused_xring_mp2_channel_in_core<T>(d, ba_r, eoa_r, eva_r, naux, nocca, nvirta, omegas, weights, nomega_rpa,
                                             1.0, do_ss_a, eff_reg, ozaki_slices, factors, dummy_os, ss_a, out.ec_xring,
                                             out.t_xring, r, nrank);
          out.ec_ss_mp2 += 0.5 * ss_a;
        }
        if (bb_r && noccb > 0 && nvirtb > 0) {
          double dummy_os = 0.0, ss_b = 0.0;
          const bool do_ss_b = fused_xring_mp2 && (noccb >= 2);
          fused_xring_mp2_channel_in_core<T>(d, bb_r, eob_r, evb_r, naux, noccb, nvirtb, omegas, weights, nomega_rpa,
                                             1.0, do_ss_b, eff_reg, ozaki_slices, factors, dummy_os, ss_b, out.ec_xring,
                                             out.t_xring, r, nrank);
          out.ec_ss_mp2 += 0.5 * ss_b;
        }
        if (fused_xring_mp2 && nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0 && ba_r && bb_r) {
          const std::size_t rem = d.arena().capacity() - d.arena().used();
          const std::size_t budget = rem > resv ? rem - resv : static_cast<std::size_t>(max_nv2) * sizeof(T);
          RpaResult tab{};
          canonical_mp2_os_ab_in_core<T>(d, ba_r, bb_r, eoa_r, eva_r, eob_r, evb_r, naux, nocca, nvirta, noccb, nvirtb,
                                         eff_reg, ozaki_slices, budget, tab, r, nrank);
          out.ec_os_mp2 += tab.ec_os_mp2;
          out.t_gemm += tab.t_gemm;
        }
      };

      if (size == 1) {
        const double t0 = now_sec();
        uks_freq_slice(d_ba, d_bb, dev, d_eoa, d_eva, d_eob, d_evb, 0, nomega_rpa, true, &factors, res);
        run_xring_rank(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, 0, 1, res);
        if (dist) {
          dist->compute[0] = now_sec() - t0;
          dist->layout[0] = dev.id();
          dist->layout[1] = 0;
          dist->layout[2] = nomega_rpa;
          dist->layout[3] = sizeof(T);
        }
        return;
      }

      UksWorkers<T> pool(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, eps_oa, eps_va, eps_ob, eps_vb, naux, nocca,
                         nvirta, noccb, nvirtb, dist, worker_ws);
      std::vector<RpaResult> partial(size);
      std::vector<double> t_rank(size, 0.0);
      pool.team->run([&](int r) {
        const int first = static_cast<i64>(nomega_rpa) * r / size;
        const int end = static_cast<i64>(nomega_rpa) * (r + 1) / size;
        const double t0 = now_sec();
        uks_freq_slice(pool.ba[r], pool.bb[r], pool.dev(r), pool.eoa[r], pool.eva[r], pool.eob[r], pool.evb[r], first,
                       end, true, &factors, r == 0 ? res : partial[r]);
        t_rank[r] += now_sec() - t0;
        int* row = dist->layout + 4 * r;
        row[0] = pool.dev(r).id();
        row[1] = first;
        row[2] = end - first;
        row[3] = sizeof(T);
      });
      pool.team->run([&](int r) {
        const double t0 = now_sec();
        RpaResult& out = (r == 0) ? res : partial[r];
        run_xring_rank(pool.dev(r), pool.ba[r], pool.bb[r], pool.eoa[r], pool.eva[r], pool.eob[r], pool.evb[r], r, size,
                       out);
        t_rank[r] += now_sec() - t0;
        LDFT_REQUIRE(std::isfinite(out.ec_drpa) && std::isfinite(out.ec_xring) && std::isfinite(out.ec_os_mp2) &&
                         std::isfinite(out.ec_ss_mp2),
                     "nonfinite UKS xring response energy on rank " << r);
        dist->compute[r] = t_rank[r];
      });
      pool.release_pool();
      for (int r = 1; r < size; ++r) {
        res.ec_drpa += partial[r].ec_drpa;
        res.ec_xring += partial[r].ec_xring;
        res.ec_os_mp2 += partial[r].ec_os_mp2;
        res.ec_ss_mp2 += partial[r].ec_ss_mp2;
      }
      return;
    }

    // Non-xring UKS modes: 0 (dRPA), 7 (MP2), 8 (fused dRPA + MP2).
    auto compute_non_xring = [&](Device& d, const T* ba_r, const T* bb_r, const double* eoa_r, const double* eva_r,
                                 const double* eob_r, const double* evb_r, int r, int nrank, RpaResult& out) {
      const double t0 = now_sec();
      int first = 0, cnt = 0;
      if (!canonical_mp2) {
        first = static_cast<i64>(nomega_rpa) * r / nrank;
        const int end = static_cast<i64>(nomega_rpa) * (r + 1) / nrank;
        cnt = end - first;
        std::vector<LowRankFactor<T>>* no_fac = nullptr;
        uks_freq_slice(ba_r, bb_r, d, eoa_r, eva_r, eob_r, evb_r, first, end, false, no_fac, out);
      } else {
        first = r;
        cnt = count_owned_i(std::max(nocca, noccb), r, nrank);
      }
      if (canonical_mp2 || fused_rpa_mp2) {
        run_mp2_on_rank(d, ba_r, bb_r, eoa_r, eva_r, eob_r, evb_r, r, nrank, out);
        if (canonical_mp2) out.ec_drpa = out.ec_os_mp2;
        out.ec_xring = out.ec_ss_mp2;
      }
      LDFT_REQUIRE(std::isfinite(out.ec_drpa) && std::isfinite(out.ec_os_mp2) && std::isfinite(out.ec_ss_mp2),
                   "nonfinite UKS response energy on rank " << r);
      if (dist) {
        dist->compute[r] = now_sec() - t0;
        int* row = dist->layout + 4 * r;
        row[0] = d.id();
        row[1] = first;
        row[2] = cnt;
        row[3] = sizeof(T);
      }
    };

    if (size == 1) {
      compute_non_xring(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, 0, 1, res);
      return;
    }
    UksWorkers<T> pool(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, eps_oa, eps_va, eps_ob, eps_vb, naux, nocca, nvirta,
                       noccb, nvirtb, dist, worker_ws);
    std::vector<RpaResult> partial(size);
    pool.team->run([&](int r) {
      compute_non_xring(pool.dev(r), pool.ba[r], pool.bb[r], pool.eoa[r], pool.eva[r], pool.eob[r], pool.evb[r], r,
                        size, r == 0 ? res : partial[r]);
    });
    pool.release_pool();
    for (int r = 1; r < size; ++r) {
      res.ec_drpa += partial[r].ec_drpa;
      res.ec_os_mp2 += partial[r].ec_os_mp2;
      res.ec_ss_mp2 += partial[r].ec_ss_mp2;
      res.ec_xring += partial[r].ec_xring;
    }
  };

  // Try in-core FP32, then in-core FP64 (all UKS modes 0, 1, 2, 7, 8, 9, 10).
  const std::size_t avail = ar.capacity() - ar.used();
  if (use_f32) {
    const std::size_t work_w =
        std::max<std::size_t>(static_cast<std::size_t>(max_nv2) * sizeof(float),
                              canonical_mp2 ? 0ULL
                                            : static_cast<std::size_t>(naux * max_nov + nnaux) * sizeof(float) +
                                                  static_cast<std::size_t>(nnaux) * sizeof(double));
    const std::size_t x_extra =
        need_xring ? (std::min<std::size_t>(static_cast<std::size_t>(2LL * naux * max_nov) * sizeof(float), 256ULL << 20) +
                      static_cast<std::size_t>(2LL * max_nv2) * sizeof(float))
                   : 0;
    const std::size_t need =
        static_cast<std::size_t>(static_cast<i64>(naux) * (nova + novb)) * sizeof(float) + work_w + x_extra +
        (128ULL << 20);
    if (need <= avail) {
      float* d_ba = nova > 0 ? ar.alloc<float>(static_cast<i64>(naux) * nova) : nullptr;
      float* d_bb = novb > 0 ? ar.alloc<float>(static_cast<i64>(naux) * novb) : nullptr;
      dev.sync();
      const double t0 = now_sec();
      if (d_ba) df.mo_ov_tensor_f32(d_coa, nocca, d_cva, nvirta, d_ba);
      if (d_bb) df.mo_ov_tensor_f32(d_cob, noccb, d_cvb, nvirtb, d_bb);
      dev.sync();
      res.t_bia = now_sec() - t0;
      run_uks_in_core(d_ba, d_bb, need, 128ULL << 20);
      return res;
    }
    LDFT_REQUIRE(!dist, "gto_rpa_uks: insufficient root arena for in-core FP32 response");
  }
  {
    const std::size_t work_w =
        std::max<std::size_t>(static_cast<std::size_t>(max_nv2) * sizeof(double),
                              canonical_mp2 ? 0ULL
                                            : static_cast<std::size_t>(naux * max_nov + nnaux) * sizeof(double));
    const std::size_t x_extra =
        need_xring ? (std::min<std::size_t>(static_cast<std::size_t>(2LL * naux * max_nov) * sizeof(double), 384ULL << 20) +
                      static_cast<std::size_t>(2LL * max_nv2) * sizeof(double))
                   : 0;
    const std::size_t need64 =
        static_cast<std::size_t>(static_cast<i64>(naux) * (nova + novb)) * sizeof(double) + work_w + x_extra +
        (256ULL << 20);
    if (need64 <= avail) {
      double* d_ba = nova > 0 ? ar.alloc<double>(static_cast<i64>(naux) * nova) : nullptr;
      double* d_bb = novb > 0 ? ar.alloc<double>(static_cast<i64>(naux) * novb) : nullptr;
      dev.sync();
      const double t0 = now_sec();
      if (d_ba) df.mo_ov_tensor(d_coa, nocca, d_cva, nvirta, d_ba);
      if (d_bb) df.mo_ov_tensor(d_cob, noccb, d_cvb, nvirtb, d_bb);
      dev.sync();
      res.t_bia = now_sec() - t0;
      run_uks_in_core(d_ba, d_bb, need64, 256ULL << 20);
      return res;
    }
    LDFT_REQUIRE(!dist, "gto_rpa_uks: insufficient root arena for in-core FP64 response");
  }

  // Occupied-chunked fallback for very large UKS systems (all modes).
  if (canonical_mp2) {
    if (nocca >= 2 && nvirta > 0) {
      const double z0 = 0.0, w1 = 1.0;
      RpaResult ta = ri_drpa_impl(df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, &z0, &w1, 1, 2.0, 7, ozaki_slices, nullptr,
                             eff_reg);
      res.ec_ss_mp2 += 0.5 * ta.ec_ss_mp2;
      res.t_bia += ta.t_bia;
      res.t_gemm += ta.t_gemm;
    }
    if (noccb >= 2 && nvirtb > 0) {
      const double z0 = 0.0, w1 = 1.0;
      RpaResult tb = ri_drpa_impl(df, co_b, noccb, cv_b, nvirtb, eps_ob, eps_vb, &z0, &w1, 1, 2.0, 7, ozaki_slices, nullptr,
                             eff_reg);
      res.ec_ss_mp2 += 0.5 * tb.ec_ss_mp2;
      res.t_bia += tb.t_bia;
      res.t_gemm += tb.t_gemm;
    }
    if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
      const i64 nvab = static_cast<i64>(nvirta) * nvirtb;
      const std::size_t headroom = std::min<std::size_t>(avail * 2 / 3, 2560ULL << 20);
      const std::size_t usable = avail > headroom ? avail - headroom : avail / 3;
      const std::size_t per_occ = static_cast<std::size_t>(naux) * (nvirta + nvirtb) * sizeof(double);
      const std::size_t chunk_need = static_cast<std::size_t>(nvab) * sizeof(double);
      LDFT_REQUIRE(usable > chunk_need + per_occ, "gto_rpa_uks: insufficient arena for chunked UKS OS-MP2");
      const int ib = std::min(
          {nocca, noccb, std::max(1, static_cast<int>((usable - chunk_need) / std::max<std::size_t>(per_occ, 1)))});
      double* d_bi = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirta);
      double* d_bj = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirtb);
      double* d_pair = ar.alloc<double>(nvab);
      double* d_acc = ar.alloc_zero<double>(1);
      const i64 sva = static_cast<i64>(naux) * nvirta;
      const i64 svb = static_cast<i64>(naux) * nvirtb;
      const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (nvab + 127) / 128));
      for (int i0 = 0; i0 < nocca; i0 += ib) {
        const int ic = std::min(ib, nocca - i0);
        double t0 = now_sec();
        df.mo_ov_tensor(d_coa + static_cast<i64>(i0) * nao, ic, d_cva, nvirta, d_bi);
        dev.sync();
        res.t_bia += now_sec() - t0;
        for (int j0 = 0; j0 < noccb; j0 += ib) {
          const int jc = std::min(ib, noccb - j0);
          double t1 = now_sec();
          df.mo_ov_tensor(d_cob + static_cast<i64>(j0) * nao, jc, d_cvb, nvirtb, d_bj);
          dev.sync();
          res.t_bia += now_sec() - t1;
          const double tg = now_sec();
          for (int ii = 0; ii < ic; ++ii) {
            for (int jj = 0; jj < jc; ++jj) {
              rpa_gemm(dev, 'T', 'N', nvirta, nvirtb, naux, 1.0, d_bi + static_cast<i64>(ii) * sva, naux,
                       d_bj + static_cast<i64>(jj) * svb, naux, 0.0, d_pair, nvirta, ozaki_slices);
              mp2_os_ab_accum_kernel<double><<<nb_blk, 128, 0, dev.stream()>>>(
                  d_pair, d_eoa, d_eva, d_eob, d_evb, i0 + ii, j0 + jj, 1, nvirta, nvirtb, eff_reg.kind, eff_reg.param,
                  d_acc);
              LDFT_CUDA(gpuGetLastError());
            }
          }
          dev.sync();
          res.t_gemm += now_sec() - tg;
        }
      }
      double h_os = 0.0;
      dev.download(&h_os, d_acc, sizeof(double));
      res.ec_os_mp2 = h_os;
    }
    res.ec_drpa = res.ec_os_mp2;
    res.ec_xring = res.ec_ss_mp2;
    return res;
  }

  // Occupied-chunked frequency loop for modes 0, 1, 2, 8, 9, 10.
  const std::size_t pi_bytes = static_cast<std::size_t>(nnaux) * sizeof(double);
  const std::size_t pi_budget = std::max(pi_bytes, avail / 3);
  const int mb = std::min(nomega_rpa, std::max(1, static_cast<int>(pi_budget / std::max<std::size_t>(pi_bytes, 1))));
  std::vector<LowRankFactor<double>> factors(need_xring ? nomega_rpa : 0);
  {
    ArenaScope csc(ar);
    double* d_pi_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
    double* d_q = need_xring ? ar.alloc<double>(naux) : nullptr;
    for (int m0 = 0; m0 < nomega_rpa; m0 += mb) {
      const int mc = std::min(mb, nomega_rpa - m0);
      dev.zero(d_pi_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
      accumulate_spin_pi_uks(df, dev, d_coa, nocca, d_cva, nvirta, d_eoa, d_eva, omegas, m0, mc, d_pi_batch,
                             ozaki_slices, use_f32, res);
      accumulate_spin_pi_uks(df, dev, d_cob, noccb, d_cvb, nvirtb, d_eob, d_evb, omegas, m0, mc, d_pi_batch,
                             ozaki_slices, use_f32, res);
      for (int k = 0; k < mc; ++k) {
        double* pi = d_pi_batch + static_cast<i64>(k) * nnaux;
        if (need_xring) {
          extract_xring_factor<double>(dev, pi, d_q, naux, m0 + k, weights[m0 + k], 2.0, xring_kind, res.ec_drpa,
                                       res.t_chol, factors[m0 + k]);
        } else {
          const double tc = now_sec();
          const double trace = trace_and_add_identity(dev, pi, naux);
          const int info = dense_solver::potrf_real(dev, pi, naux);
          LDFT_REQUIRE(info == 0, "gto_rpa_uks: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
          res.ec_drpa += (weights[m0 + k] / kTwoPi) * (logdet_from_cholesky(dev, pi, naux) - trace);
          dev.sync();
          res.t_chol += now_sec() - tc;
        }
      }
    }
  }
  if (need_xring) {
    if (nocca > 0 && nvirta > 0) {
      double dummy_os = 0.0, ss_a = 0.0;
      xring_mp2_channel_chunked(df, dev, d_coa, d_cva, d_eoa, d_eva, nocca, nvirta, omegas, weights, nomega_rpa, 1.0,
                                fused_xring_mp2 && (nocca >= 2), eff_reg, ozaki_slices, factors, dummy_os, ss_a,
                                res.ec_xring, res.t_bia, res.t_xring);
      res.ec_ss_mp2 += 0.5 * ss_a;
    }
    if (noccb > 0 && nvirtb > 0) {
      double dummy_os = 0.0, ss_b = 0.0;
      xring_mp2_channel_chunked(df, dev, d_cob, d_cvb, d_eob, d_evb, noccb, nvirtb, omegas, weights, nomega_rpa, 1.0,
                                fused_xring_mp2 && (noccb >= 2), eff_reg, ozaki_slices, factors, dummy_os, ss_b,
                                res.ec_xring, res.t_bia, res.t_xring);
      res.ec_ss_mp2 += 0.5 * ss_b;
    }
    if (fused_xring_mp2 && nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
      const double z0 = 0.0, w1 = 1.0;
      RpaResult r7 = ri_drpa_uks_impl(df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb, eps_ob,
                                      eps_vb, &z0, &w1, 1, 7, ozaki_slices, nullptr, eff_reg);
      res.ec_os_mp2 = r7.ec_os_mp2;
      res.t_bia += r7.t_bia;
      res.t_gemm += r7.t_gemm;
    }
  } else if (fused_rpa_mp2) {
    const double z0 = 0.0, w1 = 1.0;
    RpaResult r7 = ri_drpa_uks_impl(df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb, eps_ob,
                                    eps_vb, &z0, &w1, 1, 7, ozaki_slices, nullptr, eff_reg);
    res.ec_os_mp2 = r7.ec_os_mp2;
    res.ec_ss_mp2 = r7.ec_ss_mp2;
    res.ec_xring = r7.ec_ss_mp2;
    res.t_bia += r7.t_bia;
    res.t_gemm += r7.t_gemm;
  }
  return res;
}

RpaResult ri_drpa(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                  const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                  int xring_mode, int ozaki_slices, const RpaDistribution* dist, RpaReg reg) {
  return ri_drpa_impl(RpaFitRef{&df, nullptr}, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor,
                      xring_mode, ozaki_slices, dist, reg);
}

RpaResult ri_drpa(GtoMgpu& mgpu, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                  const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                  int xring_mode, int ozaki_slices, const RpaDistribution* dist, RpaReg reg) {
  return ri_drpa_impl(RpaFitRef{nullptr, &mgpu}, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega,
                      spin_factor, xring_mode, ozaki_slices, dist, reg);
}

RpaResult ri_drpa_uks(const GtoDf& df, const double* co_a, int nocca, const double* cv_a, int nvirta,
                      const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                      int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                      const double* weights, int nomega, int xring_mode, int ozaki_slices,
                      const RpaDistribution* dist, RpaReg reg) {
  return ri_drpa_uks_impl(RpaFitRef{&df, nullptr}, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb,
                          eps_ob, eps_vb, omegas, weights, nomega, xring_mode, ozaki_slices, dist, reg);
}

RpaResult ri_drpa_uks(GtoMgpu& mgpu, const double* co_a, int nocca, const double* cv_a, int nvirta,
                      const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                      int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                      const double* weights, int nomega, int xring_mode, int ozaki_slices,
                      const RpaDistribution* dist, RpaReg reg) {
  return ri_drpa_uks_impl(RpaFitRef{nullptr, &mgpu}, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b,
                          nvirtb, eps_ob, eps_vb, omegas, weights, nomega, xring_mode, ozaki_slices, dist, reg);
}

}  // namespace ldft::gto
