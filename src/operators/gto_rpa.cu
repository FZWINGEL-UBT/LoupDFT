// Layer 3 (operators): GPU Sylvester RI-dRPA, fast low-rank AC-SOSEX/AXK, and regularized RI-MP2 (gto_rpa.hpp).
#include "operators/gto_rpa.hpp"
#include "operators/gto_mgpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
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

LDFT_HD inline float mp2_reg_weight_f32(float d, int reg_kind, float reg_param) {
  if (reg_kind == 0 || reg_param <= 0.0f) return 1.0f / d;
  if (reg_kind == 1) {
    const float em = -expm1f(-reg_param * d);
    return (em * em) / d;
  }
  if (reg_kind == 2) {
    const float em = -expm1f(-reg_param * d * d);
    return em / d;
  }
  if (reg_kind == 3) {
    const float em = -expm1f(-reg_param * d * d);
    return (em * em) / d;
  }
  return 1.0f / d;
}

bool use_host_syevd(const Device& dev, int n) {
  if (!host_lapack::available() || n <= 0) return false;
  const int cap = (dev.fp64_ratio() >= 16) ? 2048 : 640;
  return n <= cap;
}

// Verify on an 8x8 log-spaced grid over [dmin, dmax] whether the imaginary-frequency quadrature
// matches the exact Casimir-Polder identity (1/2pi) int_0^inf f(d1,w) f(d2,w) dw = 2 / (d1 + d2)
// to <= 1e-9 relative error. Used only for nocc > 4 so small-nocc (H atom Theorem 2) stays
// bit-exact at arbitrary N_omega.
bool quadrature_matches_analytic_x2(const double* omegas, const double* weights, int nomega, double dmin, double dmax) {
  if (nomega <= 0 || !omegas || !weights || dmin <= 1e-12 || dmax < dmin) return false;
  double pts[8];
  const double l0 = std::log(dmin);
  const double l1 = std::log(std::max(dmax, dmin * (1.0 + 1e-9)));
  for (int k = 0; k < 8; ++k) pts[k] = std::exp(l0 + (l1 - l0) * (static_cast<double>(k) / 7.0));
  for (int a = 0; a < 8; ++a) {
    const double d1 = pts[a], d12 = d1 * d1;
    for (int b = a; b < 8; ++b) {
      const double d2 = pts[b], d22 = d2 * d2;
      double qsum = 0.0;
      for (int m = 0; m < nomega; ++m) {
        const double w2 = omegas[m] * omegas[m];
        qsum += (weights[m] / kTwoPi) * ((2.0 * d1) / (d12 + w2)) * ((2.0 * d2) / (d22 + w2));
      }
      const double exact = 2.0 / (d1 + d2);
      if (std::fabs(qsum - exact) > 1.0e-9 * exact) return false;
    }
  }
  return true;
}

bool check_analytic_x2_from_dev(Device& dev, const double* d_eo, int nocc, const double* d_ev, int nvirt,
                                const double* omegas, const double* weights, int nomega) {
  if (nocc <= 4 || nvirt <= 0 || nomega <= 0) return false;
  std::vector<double> heo(nocc), hev(nvirt);
  dev.download(heo.data(), d_eo, static_cast<std::size_t>(nocc) * sizeof(double));
  dev.download(hev.data(), d_ev, static_cast<std::size_t>(nvirt) * sizeof(double));
  double eo_min = heo[0], eo_max = heo[0], ev_min = hev[0], ev_max = hev[0];
  for (double v : heo) {
    eo_min = std::min(eo_min, v);
    eo_max = std::max(eo_max, v);
  }
  for (double v : hev) {
    ev_min = std::min(ev_min, v);
    ev_max = std::max(ev_max, v);
  }
  const double dmin = ev_min - eo_max;
  const double dmax = ev_max - eo_min;
  return quadrature_matches_analytic_x2(omegas, weights, nomega, dmin, dmax);
}

// Higher-order exchange-ring screening defect Delta m(q) = 1/2 - m(q) >= 0 for q >= 0.
// xring_kind == 1 (AC-SOSEX): 1/2 - (q - ln(1 + q)) / q^2  (Jansen, Liu & Angyan, JCP 133, 174106, 2010)
// xring_kind == 2 (AXK):      1/2 - (ln(1 + q) - q / (1 + q)) / q^2  (Bates & Furche, JCP 139, 171103, 2013)
LDFT_HD inline double delta_m_eval(double q, int xring_kind) {
  if (q <= 0.0) return 0.0;
  if (xring_kind == 1) {
    if (q < 1e-4) {
      const double q2 = q * q;
      return q * (1.0 / 3.0) - q2 * 0.25 + q2 * q * 0.2 - q2 * q2 * (1.0 / 6.0);
    }
    const double dm = 0.5 - (q - log1p(q)) / (q * q);
    return dm > 0.0 ? dm : 0.0;
  }
  if (q < 1e-4) {
    const double q2 = q * q;
    return q * (2.0 / 3.0) - q2 * 0.75 + q2 * q * 0.8 - q2 * q2 * (5.0 / 6.0);
  }
  const double dm = 0.5 - (log1p(q) - q / (1.0 + q)) / (q * q);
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

// Tensor-core accelerated FP32 correlation GEMM dispatch via LOUPDFT_TC_MODE (simt / tf32 / bf16x2 / fp16x2).
// References: G. Henry et al., Proc. ARITH 2019; H. Ootomo & R. Yokota, IJHPCA 36, 517 (2022).
inline void rpa_sgemm_tc(Device& dev, char op_a, char op_b, int m, int n, int k, float alpha, const float* a, int lda,
                         const float* b, int ldb, float beta, float* c, int ldc) {
  gemm_batched_tc(dev, default_corr_tc_mode(dev), op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

template <class T>
void rpa_gemm_t(Device& dev, char op_a, char op_b, int m, int n, int k, T alpha, const T* a, int lda, const T* b,
                int ldb, T beta, T* c, int ldc, int ozaki_slices) {
  if constexpr (std::is_same_v<T, float>) {
    rpa_sgemm_tc(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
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

// Fused asynchronous GPU block-reduction kernel accumulating canonical regularized OS/SS RI-MP2,
// Piece-1 exact quadrature 2nd-order exchange-ring energy (+(spin/2) sum_m (w_m/2pi) f_ia f_jb A_ij(a,b) A_ij(b,a)),
// and optional fused Piece-2 low-rank exchange-ring screening defect (-spin * A_ij(b,a) * W_ij(a,b))
// into d_acc[0..2] without per-(i, j0) host synchronization stalls.
// References: Jansen, Liu & Angyan, JCP 133, 174106 (2010); Bates & Furche, JCP 139, 171103 (2013).
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void mp2_os_ss_x2_accum_kernel(
    const T* __restrict__ achunk, const T* __restrict__ wchunk, const double* __restrict__ eo,
    const double* __restrict__ ev, int i, int j0, int jb, int nvirt, int reg_kind, double reg_param, bool do_os,
    bool do_ss, bool do_x2, double spin_x2, const double* __restrict__ d_omegas, const double* __restrict__ d_weights,
    int nomega_rpa, double* __restrict__ d_acc, bool use_analytic_x2 = false) {
  __shared__ double sh0[128];
  __shared__ double sh1[128];
  __shared__ double sh2[128];
  const i64 nv = nvirt;
  const i64 nv2 = nv * nv;
  const i64 tot = static_cast<i64>(jb) * nv2;
  const bool have_w = (wchunk != nullptr);
  const double eo_i = eo[i];
  const float reg_pf = static_cast<float>(reg_param);
  const float spin_x2_f = static_cast<float>(spin_x2);
  double a0 = 0.0, a1 = 0.0, a2 = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nv2);
    const i64 rem = idx - static_cast<i64>(k) * nv2;
    const int a = static_cast<int>(rem % nv);
    const int b = static_cast<int>(rem / nv);
    const int j = j0 + k;
    const bool need_ba = (j != i) && (do_ss || do_x2 || have_w);
    if constexpr (std::is_same_v<T, float>) {
      const float dia = static_cast<float>(ev[a] - eo_i);
      const float djb = static_cast<float>(ev[b] - eo[j]);
      const float d = dia + djb;
      if (d <= 1e-14f) continue;
      const float a_ab = achunk[idx];
      const float mult = (j == i) ? 1.0f : 2.0f;
      const float a_ba = need_ba ? achunk[static_cast<i64>(k) * nv2 + static_cast<i64>(a) * nv + b] : a_ab;
      if (do_os || (do_ss && j != i)) {
        const float reg = mp2_reg_weight_f32(d, reg_kind, reg_pf);
        if (do_os) a0 -= static_cast<double>(mult * reg * a_ab * a_ab);
        if (do_ss && j != i) a1 -= static_cast<double>(mult * reg * a_ab * (a_ab - a_ba));
      }
      if ((do_x2 || have_w) && dia > 1e-14f && djb > 1e-14f) {
        if (do_x2) {
          float qsum;
          if (use_analytic_x2) {
            qsum = 2.0f / d;
          } else {
            double qs = 0.0;
            const double dia_d = static_cast<double>(dia), djb_d = static_cast<double>(djb);
            const double dia2 = dia_d * dia_d, djb2 = djb_d * djb_d;
            for (int m = 0; m < nomega_rpa; ++m) {
              const double w2 = d_omegas[m] * d_omegas[m];
              qs += (d_weights[m] / kTwoPi) * ((2.0 * dia_d) / (dia2 + w2)) * ((2.0 * djb_d) / (djb2 + w2));
            }
            qsum = static_cast<float>(qs);
          }
          a2 += static_cast<double>(mult * 0.5f * spin_x2_f * qsum * a_ab * a_ba);
        }
        if (have_w) {
          a2 -= static_cast<double>(mult * spin_x2_f * a_ba * wchunk[idx]);
        }
      }
    } else {
      const double dia = ev[a] - eo_i;
      const double djb = ev[b] - eo[j];
      const double d = dia + djb;
      if (d <= 1e-14) continue;
      const double a_ab = static_cast<double>(achunk[idx]);
      const double mult = (j == i) ? 1.0 : 2.0;
      const double a_ba =
          need_ba ? static_cast<double>(achunk[static_cast<i64>(k) * nv2 + static_cast<i64>(a) * nv + b]) : a_ab;
      if (do_os || (do_ss && j != i)) {
        const double reg = mp2_reg_weight(d, reg_kind, reg_param);
        if (do_os) a0 -= mult * reg * a_ab * a_ab;
        if (do_ss && j != i) a1 -= mult * reg * a_ab * (a_ab - a_ba);
      }
      if ((do_x2 || have_w) && dia > 1e-14 && djb > 1e-14) {
        if (do_x2) {
          double qsum = 0.0;
          if (use_analytic_x2) {
            qsum = 2.0 / d;
          } else {
            const double dia2 = dia * dia;
            const double djb2 = djb * djb;
            for (int m = 0; m < nomega_rpa; ++m) {
              const double w2 = d_omegas[m] * d_omegas[m];
              const double fa = (2.0 * dia) / (dia2 + w2);
              const double fb = (2.0 * djb) / (djb2 + w2);
              qsum += (d_weights[m] / kTwoPi) * fa * fb;
            }
          }
          a2 += mult * 0.5 * spin_x2 * qsum * a_ab * a_ba;
        }
        if (have_w) {
          a2 -= mult * spin_x2 * a_ba * static_cast<double>(wchunk[idx]);
        }
      }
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
    if (do_os) atomicAdd(&d_acc[0], sh0[0]);
    if (do_ss) atomicAdd(&d_acc[1], sh1[0]);
    if (do_x2 || have_w) atomicAdd(&d_acc[2], sh2[0]);
  }
}

template <class T>
__global__ LDFT_HIP_BOUNDS(128) void mp2_os_ab_accum_kernel(
    const T* __restrict__ achunk, const double* __restrict__ eo_a, const double* __restrict__ ev_a,
    const double* __restrict__ eo_b, const double* __restrict__ ev_b, int i, int j0, int jb, int nva, int nvb,
    int reg_kind, double reg_param, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  const i64 nva64 = nva;
  const i64 nvab = static_cast<i64>(nva) * nvb;
  const i64 tot = static_cast<i64>(jb) * nvab;
  const double eo_ai = eo_a[i];
  const float reg_pf = static_cast<float>(reg_param);
  double a0 = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nvab);
    const i64 rem = idx - static_cast<i64>(k) * nvab;
    const int a = static_cast<int>(rem % nva64);
    const int b = static_cast<int>(rem / nva64);
    const int j = j0 + k;
    if constexpr (std::is_same_v<T, float>) {
      const float d = static_cast<float>((ev_a[a] - eo_ai) + (ev_b[b] - eo_b[j]));
      if (d <= 1e-14f) continue;
      const float reg = mp2_reg_weight_f32(d, reg_kind, reg_pf);
      const float v = achunk[idx];
      a0 -= static_cast<double>(reg * v * v);
    } else {
      const double d = (ev_a[a] - eo_ai) + (ev_b[b] - eo_b[j]);
      if (d <= 1e-14) continue;
      const double reg = mp2_reg_weight(d, reg_kind, reg_param);
      const double v = static_cast<double>(achunk[idx]);
      a0 -= reg * v * v;
    }
  }
  sh0[threadIdx.x] = a0;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh0[threadIdx.x] += sh0[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(&d_acc[0], sh0[0]);
}

// Compact storage of low-rank screening factor L_m (naux x r_m, column-major) for frequency m.
// On single-GPU runs, dev_ptr points directly into a stack-allocated DeviceFactorPool to eliminate
// per-frequency host download/re-upload syncs; host data is used on multi-GPU or when the pool fills.
template <class T>
struct LowRankFactor {
  int freq_idx = 0;
  int rank = 0;
  const T* dev_ptr = nullptr;
  std::vector<T> data;  // naux * rank, column-major (host fallback)
};

// Stack-allocated device pool holding L_m factors across Stage 1 -> Stage 2 on single-GPU runs.
template <class T>
struct DeviceFactorPool {
  T* base = nullptr;
  int naux = 0;
  i64 cap_cols = 0;
  i64 used_cols = 0;

  T* take(int r_m) {
    if (!base || r_m <= 0 || used_cols + r_m > cap_cols) return nullptr;
    T* ptr = base + used_cols * naux;
    used_cols += r_m;
    return ptr;
  }
};

// Given symmetric PSD d_pi (naux x naux double, overwritten), accumulate ec_drpa and extract compact low-rank
// factor L_m (naux x r_m) of Delta M(iw_m) = U diag(Delta m(q)) U^T. On single-GPU with dev_pool, writes L_m
// directly into device memory (zero host round-trips); otherwise downloads to host out.data. Skips syevd_real
// via fast potrf_real when the Cauchy-Schwarz upper bound on Piece-2 energy is below skip_thr.
template <class T>
void extract_xring_factor(Device& dev, double* d_pi, double* d_q, int naux, int m, double weight, double spin_factor,
                          int xring_kind, double& ec_drpa, double& t_chol, LowRankFactor<T>& out,
                          DeviceFactorPool<T>* dev_pool = nullptr) {
  constexpr bool single = std::is_same_v<T, float>;
  const double tc0 = now_sec();
  const double pi_frob2 = frob_norm2(dev, d_pi, naux);
  const double pi_frob = std::sqrt(pi_frob2);
  // Tight 1e-14 threshold in FP64 eliminates discrete rank jumps in adaptive quadrature endpoint derivatives.
  const double skip_thr = single ? 1e-8 : 1e-14;
  const double w_pref = spin_factor * (std::fabs(weight) / kTwoPi);
  const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);
  out.freq_idx = m;
  out.rank = 0;
  out.dev_ptr = nullptr;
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

  if (use_host_syevd(dev, naux)) {
    const i64 nn = static_cast<i64>(naux) * naux;
    std::vector<double> h_pi(static_cast<std::size_t>(nn));
    std::vector<double> h_q(static_cast<std::size_t>(naux));
    dev.download(h_pi.data(), d_pi, static_cast<std::size_t>(nn) * sizeof(double));
    if (host_lapack::syevd_batch(naux, 1, h_pi.data(), nn, h_q.data(), naux) == 0) {
      double tr_drpa = 0.0;
      int p_start = naux;
      double cum_err = 0.0;
      for (int p = 0; p < naux; ++p) {
        const double qp = h_q[p] > 0.0 ? h_q[p] : 0.0;
        tr_drpa += (qp < 1e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
                               : (std::log1p(qp) - qp);
        if (p_start == naux) {
          const double dmq = delta_m_eval(qp, xring_kind);
          cum_err += w_pref * pi_frob * qp * dmq;
          if (cum_err > skip_thr) p_start = p;
        }
      }
      ec_drpa += (weight / kTwoPi) * tr_drpa;
      const int r_m = naux - p_start;
      if (r_m > 0) {
        const i64 tot = static_cast<i64>(naux) * r_m;
        T* d_dst = dev_pool ? dev_pool->take(r_m) : nullptr;
        std::vector<T> h_lm_buf;
        T* dst_h = nullptr;
        if (d_dst) {
          h_lm_buf.resize(static_cast<std::size_t>(tot));
          dst_h = h_lm_buf.data();
        } else {
          out.data.resize(static_cast<std::size_t>(tot));
          dst_h = out.data.data();
        }
        for (int c = 0; c < r_m; ++c) {
          const double qp = h_q[p_start + c] > 0.0 ? h_q[p_start + c] : 0.0;
          const double sdm = std::sqrt(delta_m_eval(qp, xring_kind));
          const double* u_col = h_pi.data() + static_cast<i64>(p_start + c) * naux;
          T* l_col = dst_h + static_cast<i64>(c) * naux;
          for (int p = 0; p < naux; ++p) l_col[p] = static_cast<T>(u_col[p] * sdm);
        }
        out.rank = r_m;
        if (d_dst) {
          dev.upload(d_dst, h_lm_buf.data(), static_cast<std::size_t>(tot) * sizeof(T));
          out.dev_ptr = d_dst;
        }
      }
      t_chol += now_sec() - tc0;
      return;
    }
  }

  dense_solver::syevd_real(dev, d_pi, naux, d_q);
  std::vector<double> h_q(naux);
  dev.download(h_q.data(), d_q, static_cast<std::size_t>(naux) * sizeof(double));
  double tr_drpa = 0.0;
  int p_start = naux;
  double cum_err = 0.0;
  for (int p = 0; p < naux; ++p) {
    const double qp = h_q[p] > 0.0 ? h_q[p] : 0.0;
    tr_drpa += (qp < 1e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
                           : (std::log1p(qp) - qp);
    if (p_start == naux) {
      const double dmq = delta_m_eval(qp, xring_kind);
      cum_err += w_pref * pi_frob * qp * dmq;
      if (cum_err > skip_thr) p_start = p;
    }
  }
  ec_drpa += (weight / kTwoPi) * tr_drpa;

  const int r_m = naux - p_start;
  if (r_m > 0) {
    const double* q_base = d_q + p_start;
    const double* u_base = d_pi + static_cast<i64>(p_start) * naux;
    const i64 tot = static_cast<i64>(naux) * r_m;
    T* d_dst = dev_pool ? dev_pool->take(r_m) : nullptr;
    if (d_dst) {
      parallel_for(dev, tot, [=] __device__(i64 idx) {
        const int c = static_cast<int>(idx / naux);
        const double qp = q_base[c] > 0.0 ? q_base[c] : 0.0;
        const double sdm = sqrt(delta_m_eval(qp, xring_kind));
        d_dst[idx] = static_cast<T>(u_base[idx] * sdm);
      });
      out.rank = r_m;
      out.dev_ptr = d_dst;
    } else {
      ArenaScope lsc(dev.arena());
      T* d_lm = dev.arena().alloc<T>(tot);
      parallel_for(dev, tot, [=] __device__(i64 idx) {
        const int c = static_cast<int>(idx / naux);
        const double qp = q_base[c] > 0.0 ? q_base[c] : 0.0;
        const double sdm = sqrt(delta_m_eval(qp, xring_kind));
        d_lm[idx] = static_cast<T>(u_base[idx] * sdm);
      });
      out.rank = r_m;
      out.data.resize(static_cast<std::size_t>(tot));
      dev.download(out.data.data(), d_lm, static_cast<std::size_t>(tot) * sizeof(T));
    }
  }
  t_chol += now_sec() - tc0;
}

struct PendingXringPi {
  int freq_idx = 0;
  double weight = 0.0;
  double pi_frob = 0.0;
};

// Solve a batch of downloaded Pi(iw_m) matrices concurrently via OpenMP host_lapack::syevd_batch
// and pack compact low-rank factors L_m directly into dev_pool (or host out.data).
template <class T>
void flush_xring_host_batch(Device& dev, int naux, double spin_factor, int xring_kind,
                            std::vector<PendingXringPi>& pending, std::vector<double>& h_pi_all,
                            std::vector<LowRankFactor<T>>& factors, double& ec_drpa, double& t_chol,
                            DeviceFactorPool<T>* dev_pool = nullptr) {
  const int n_act = static_cast<int>(pending.size());
  if (n_act == 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const double skip_thr = single ? 1e-8 : 1e-14;
  const i64 nn = static_cast<i64>(naux) * naux;
  const double tc0 = now_sec();
  std::vector<double> h_q_all(static_cast<std::size_t>(n_act) * naux);
  const int info = host_lapack::syevd_batch(naux, n_act, h_pi_all.data(), nn, h_q_all.data(), naux);
  if (info != 0) {
    // Rare host LAPACK fallback: solve on device one-by-one.
    ArenaScope sc(dev.arena());
    double* d_pi = dev.arena().alloc<double>(nn);
    double* d_q = dev.arena().alloc<double>(naux);
    for (int s = 0; s < n_act; ++s) {
      const auto& p = pending[s];
      dev.upload(d_pi, h_pi_all.data() + static_cast<i64>(s) * nn, static_cast<std::size_t>(nn) * sizeof(double));
      dense_solver::syevd_real(dev, d_pi, naux, d_q);
      dev.download(h_pi_all.data() + static_cast<i64>(s) * nn, d_pi, static_cast<std::size_t>(nn) * sizeof(double));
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
    const double w_pref = spin_factor * (std::fabs(p.weight) / kTwoPi);
    const double* h_q = h_q_all.data() + static_cast<i64>(s) * naux;
    const double* h_u = h_pi_all.data() + static_cast<i64>(s) * nn;
    double tr_drpa = 0.0;
    int p_start = naux;
    double cum_err = 0.0;
    for (int j = 0; j < naux; ++j) {
      const double qp = h_q[j] > 0.0 ? h_q[j] : 0.0;
      tr_drpa += (qp < 1e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0 - 0.25 * qp * qp * qp * qp)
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
      const i64 tot = static_cast<i64>(naux) * r_m;
      T* d_dst = dev_pool ? dev_pool->take(r_m) : nullptr;
      T* dst_h = nullptr;
      if (d_dst) {
        h_lm_buf.resize(static_cast<std::size_t>(tot));
        dst_h = h_lm_buf.data();
      } else {
        out.data.resize(static_cast<std::size_t>(tot));
        dst_h = out.data.data();
      }
      for (int c = 0; c < r_m; ++c) {
        const double qp = h_q[p_start + c] > 0.0 ? h_q[p_start + c] : 0.0;
        const double sdm = std::sqrt(delta_m_eval(qp, xring_kind));
        const double* u_col = h_u + static_cast<i64>(p_start + c) * naux;
        T* l_col = dst_h + static_cast<i64>(c) * naux;
        for (int row = 0; row < naux; ++row) l_col[row] = static_cast<T>(u_col[row] * sdm);
      }
      out.rank = r_m;
      if (d_dst) {
        dev.upload(d_dst, h_lm_buf.data(), static_cast<std::size_t>(tot) * sizeof(T));
        out.dev_ptr = d_dst;
      }
    }
  }
  pending.clear();
  t_chol += now_sec() - tc0;
}

bool xring_compress_enabled() {
  if (const char* env = std::getenv("LOUPDFT_XRING_COMPRESS"); env && *env) {
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') return false;
  }
  return true;
}

// Build an exact orthonormal basis U (r x r_eff, column-major, U^T U = I) for the dominant row space
// of Btilde (r x nov) from its symmetric PSD Gram matrix G = Btilde Btilde^T (r x r, column-major),
// satisfying Tr((I - U U^T) G) <= tol * Tr(G). Uses O(r * r_eff^2) complete pivoted Cholesky followed
// by reorthogonalized Modified Gram-Schmidt (exact condition number 1.0, zero FP32 amplification).
// Returns r_eff > 0 on compression win (r_eff <= 3*r/4), or 0 to keep uncompressed rows.
int build_orth_compressor_from_gram(const std::vector<double>& h_g, int r, double tol, std::vector<double>& h_u_out) {
  if (r < 64) return 0;
  std::vector<double> diag(static_cast<std::size_t>(r));
  double init_trace = 0.0;
  for (int i = 0; i < r; ++i) {
    const double d = h_g[static_cast<i64>(i) * r + i];
    diag[i] = d > 0.0 ? d : 0.0;
    init_trace += diag[i];
  }
  if (!(init_trace > 0.0) || !std::isfinite(init_trace)) return 0;
  const int max_keep = (r * 3) / 4;
  if (max_keep < 1) return 0;

  std::vector<double> l_mat(static_cast<std::size_t>(r) * max_keep, 0.0);
  std::vector<unsigned char> used(static_cast<std::size_t>(r), 0);
  int r_piv = 0;
  bool converged = false;
  for (int k = 0; k < max_keep; ++k) {
    double rem_trace = 0.0;
    double best = -1.0;
    int piv = -1;
    for (int i = 0; i < r; ++i) {
      if (!used[i]) {
        const double di = diag[i] > 0.0 ? diag[i] : 0.0;
        rem_trace += di;
        if (di > best) {
          best = di;
          piv = i;
        }
      }
    }
    if (rem_trace <= tol * init_trace || piv < 0 || best <= 1e-15 * init_trace) {
      converged = true;
      break;
    }
    used[piv] = 1;
    const double inv_d = 1.0 / std::sqrt(best);
    double* col = l_mat.data() + static_cast<i64>(k) * r;
    const double* g_piv = h_g.data() + static_cast<i64>(piv) * r;
    for (int i = 0; i < r; ++i) col[i] = 0.5 * (g_piv[i] + h_g[static_cast<i64>(i) * r + piv]);
    for (int j = 0; j < k; ++j) {
      const double* lj = l_mat.data() + static_cast<i64>(j) * r;
      const double lp = lj[piv];
      for (int i = 0; i < r; ++i) col[i] -= lj[i] * lp;
    }
    for (int i = 0; i < r; ++i) {
      const double v = col[i] * inv_d;
      col[i] = v;
      const double nd = diag[i] - v * v;
      diag[i] = nd > 0.0 ? nd : 0.0;
    }
    diag[piv] = 0.0;
    r_piv = k + 1;
  }
  if (!converged || r_piv <= 0 || r_piv > max_keep) return 0;

  // Orthonormalize L[:, 0..r_piv) with twice-applied Modified Gram-Schmidt (exact condition number 1.0).
  h_u_out.assign(static_cast<std::size_t>(r) * r_piv, 0.0);
  int nout = 0;
  for (int k = 0; k < r_piv; ++k) {
    const double* src = l_mat.data() + static_cast<i64>(k) * r;
    double* dst = h_u_out.data() + static_cast<i64>(nout) * r;
    double n0_sq = 0.0;
    for (int i = 0; i < r; ++i) {
      dst[i] = src[i];
      n0_sq += src[i] * src[i];
    }
    if (n0_sq <= 0.0) continue;
    for (int pass = 0; pass < 2; ++pass) {
      for (int j = 0; j < nout; ++j) {
        const double* uj = h_u_out.data() + static_cast<i64>(j) * r;
        double dot = 0.0;
        for (int i = 0; i < r; ++i) dot += uj[i] * dst[i];
        for (int i = 0; i < r; ++i) dst[i] -= dot * uj[i];
      }
    }
    double n_sq = 0.0;
    for (int i = 0; i < r; ++i) n_sq += dst[i] * dst[i];
    if (n_sq > 1e-26 * n0_sq) {
      const double inv_n = 1.0 / std::sqrt(n_sq);
      for (int i = 0; i < r; ++i) dst[i] *= inv_n;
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

// Scale projected Btilde (r_sub x (ic * nvirt), column-major) in-place by sqrt(|w_m| / 2pi) * 2*d_ia / (d_ia^2 + w_m^2)
// so all active Piece-2 frequencies collapse into ONE large-k GEMM (Bti_hat^T * Btj_hat) per (i, j0) tile.
template <class T>
void weight_btilde_inplace(Device& dev, T* d_bt, int r_sub, int r_off, int i0, int ic, int nvirt, const double* d_eo,
                           const double* d_ev, const double* d_row_w2, const double* d_row_sw) {
  const i64 cols = static_cast<i64>(ic) * nvirt;
  const i64 tot = static_cast<i64>(r_sub) * cols;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int r = static_cast<int>(idx % r_sub);
    const i64 col = idx / r_sub;
    const int ii = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double dia = d_ev[a] - d_eo[i0 + ii];
    if (dia > 1e-14) {
      const double f = (2.0 * dia) / (dia * dia + d_row_w2[r_off + r]);
      d_bt[idx] = static_cast<T>(static_cast<double>(d_bt[idx]) * (d_row_sw[r_off + r] * f));
    } else {
      d_bt[idx] = static_cast<T>(0);
    }
  });
}

// Copy a LowRankFactor column range [col_off, col_off + cols) onto device (D2D if device-resident, else H2D).
template <class T>
void stage_factor_cols(Device& dev, T* d_dst, const LowRankFactor<T>& f, int naux, int col_off, int cols) {
  const std::size_t bytes = static_cast<std::size_t>(naux) * cols * sizeof(T);
  if (f.dev_ptr) {
    dev.copy(d_dst, f.dev_ptr + static_cast<i64>(col_off) * naux, bytes);
  } else {
    dev.upload(d_dst, f.data.data() + static_cast<i64>(col_off) * naux, bytes);
  }
}

// Canonical regularized OS/SS RI-MP2 over in-core B_ia with optional snake rank partition and channel selection.
template <class T>
void canonical_mp2_in_core(Device& dev, const T* d_bia, const double* d_eo, const double* d_ev, int naux, int nocc,
                           int nvirt, RpaReg reg, int slices, std::size_t chunk_budget_bytes, RpaResult& res,
                           int rank = 0, int nrank = 1, bool do_os = true, bool do_ss = true) {
  if (!do_os && !do_ss) return;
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
  const bool ss_only = (!do_os && do_ss);
  for (int i = 0; i < nocc; ++i) {
    if (!rank_owns_i(i, rank, nrank)) continue;
    const T* bi = d_bia + static_cast<i64>(i) * sv;
    // When only SS-MP2 is needed (UKS alpha-alpha / beta-beta), diagonal (i == j) vanishes identically.
    for (int j0 = ss_only ? (i + 1) : i; j0 < nocc; j0 += jb_max) {
      const int jb = std::min(jb_max, nocc - j0);
      const T* bj = d_bia + static_cast<i64>(j0) * sv;
      rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux, static_cast<T>(0),
                    d_chunk, nvirt, slices);
      const i64 tot = static_cast<i64>(jb) * nv2;
      const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
      mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
          d_chunk, nullptr, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_os, do_ss, false, 0.0, nullptr,
          nullptr, 0, d_acc);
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
// over in-core d_bia (naux x nov). Guarantees the O(N^5) A_ij = B_i^T B_j GEMM is evaluated EXACTLY ONCE per
// (i, j0) tile across ALL memory regimes (full Btilde, 2D occupied-tiled Btilde, or factor-streamed fallback),
// and fuses all active Piece-2 frequencies into a single frequency-weighted large-k GEMM + fused reduction kernel.
template <class T>
void fused_xring_mp2_channel_in_core(Device& dev, const T* d_bia, const double* d_eo, const double* d_ev, int naux,
                                     int nocc, int nvirt, const double* omegas, const double* weights, int nomega_rpa,
                                     double spin_x2, bool do_os, bool do_ss, RpaReg reg, int slices,
                                     const std::vector<LowRankFactor<T>>& factors, double& ec_os_out, double& ec_ss_out,
                                     double& ec_xring_out, double& t_xring, int rank = 0, int nrank = 1) {
  if (!d_bia || nocc <= 0 || nvirt <= 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  const i64 sv = static_cast<i64>(naux) * nvirt;
  const double tx0 = now_sec();

  // Partition active factors (rank > 0) into positive-weight first, negative-weight second so Piece 2
  // collapses into ONE large-k GEMM (+ one optional subtraction GEMM if any quadrature weight < 0).
  std::vector<const LowRankFactor<T>*> ordered;
  ordered.reserve(factors.size());
  int r_pos = 0, r_neg = 0;
  for (const auto& f : factors) {
    if (f.rank > 0 && weights[f.freq_idx] >= 0.0) {
      ordered.push_back(&f);
      r_pos += f.rank;
    }
  }
  for (const auto& f : factors) {
    if (f.rank > 0 && weights[f.freq_idx] < 0.0) {
      ordered.push_back(&f);
      r_neg += f.rank;
    }
  }
  const int r_tot = r_pos + r_neg;

  ArenaScope base_sc(dev.arena());
  double* d_om = dev.arena().alloc<double>(nomega_rpa);
  double* d_wt = dev.arena().alloc<double>(nomega_rpa);
  double* d_acc = dev.arena().alloc_zero<double>(3);
  dev.upload(d_om, omegas, static_cast<std::size_t>(nomega_rpa) * sizeof(double));
  dev.upload(d_wt, weights, static_cast<std::size_t>(nomega_rpa) * sizeof(double));
  const bool use_analytic_x2 = check_analytic_x2_from_dev(dev, d_eo, nocc, d_ev, nvirt, omegas, weights, nomega_rpa);

  const std::size_t reserve = single ? (96ULL << 20) : (ozaki_enabled(dev) ? (256ULL << 20) : (192ULL << 20));
  const std::size_t rem_all = dev.arena().capacity() - dev.arena().used();
  const std::size_t usable = rem_all > reserve ? rem_all - reserve : rem_all / 2;
  const std::size_t pair_bytes = static_cast<std::size_t>(nv2) * sizeof(T);
  const std::size_t chunk_cap = std::min<std::size_t>(usable / 3, 128ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvirt, 1));
  const int jb_max =
      std::min({nocc, max_jb_int, std::max(1, static_cast<int>(chunk_cap / std::max<std::size_t>(pair_bytes, 1)))});
  T* d_achunk = dev.arena().alloc<T>(static_cast<i64>(jb_max) * nv2);
  T* d_wchunk = (r_tot == 0) ? nullptr : dev.arena().alloc<T>(static_cast<i64>(jb_max) * nv2);

  // If no active Piece-2 frequencies, run a single pass for Piece-1 + optional MP2.
  if (r_tot == 0) {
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
            d_achunk, nullptr, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_os, do_ss, true, spin_x2, d_om,
            d_wt, nomega_rpa, d_acc, use_analytic_x2);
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

  // Upload per-row (omega_m^2, sqrt(|w_m| / 2pi)) metadata for fused frequency-weighted Piece-2 GEMM.
  std::vector<double> h_row_w2(r_tot), h_row_sw(r_tot);
  {
    int pos = 0;
    for (const auto* f : ordered) {
      const int m = f->freq_idx;
      const double w2 = omegas[m] * omegas[m];
      const double sw = std::sqrt(std::fabs(weights[m]) / kTwoPi);
      for (int c = 0; c < f->rank; ++c) {
        h_row_w2[pos + c] = w2;
        h_row_sw[pos + c] = sw;
      }
      pos += f->rank;
    }
  }
  double* d_row_w2 = dev.arena().alloc<double>(r_tot);
  double* d_row_sw = dev.arena().alloc<double>(r_tot);
  dev.upload(d_row_w2, h_row_w2.data(), static_cast<std::size_t>(r_tot) * sizeof(double));
  dev.upload(d_row_sw, h_row_sw.data(), static_cast<std::size_t>(r_tot) * sizeof(double));

  // Check if all ordered active factors already sit contiguously in DeviceFactorPool (zero-copy!).
  bool contiguous_dev = (ordered[0]->dev_ptr != nullptr);
  if (contiguous_dev) {
    const T* expect = ordered[0]->dev_ptr;
    for (const auto* f : ordered) {
      if (f->dev_ptr != expect) {
        contiguous_dev = false;
        break;
      }
      expect += static_cast<i64>(naux) * f->rank;
    }
  }

  auto eval_wchunk_full = [&](const T* bti, const T* btj, int jb) {
    if (r_pos > 0) {
      rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_pos, static_cast<T>(1), bti, r_tot, btj, r_tot,
                    static_cast<T>(0), d_wchunk, nvirt, slices);
    }
    if (r_neg > 0) {
      rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_neg, static_cast<T>(-1), bti + r_pos, r_tot, btj + r_pos, r_tot,
                    r_pos > 0 ? static_cast<T>(1) : static_cast<T>(0), d_wchunk, nvirt, slices);
    }
  };

  // Use all available arena headroom (no artificial 768 MiB cap).
  const std::size_t rem_bt = dev.arena().capacity() - dev.arena().used();
  const std::size_t bt_budget = rem_bt > reserve ? (rem_bt - reserve) : (rem_bt / 2);
  const std::size_t l_all_bytes = contiguous_dev ? 0ULL : (static_cast<std::size_t>(naux) * r_tot * sizeof(T));
  const std::size_t full_bt_bytes = static_cast<std::size_t>(r_tot) * nov * sizeof(T);
  const std::size_t two_occ_bt_bytes = static_cast<std::size_t>(2LL * r_tot * nvirt) * sizeof(T);

  if (l_all_bytes + full_bt_bytes <= bt_budget) {
    // Case 1 (fast path): all factors + full frequency-weighted Btilde (r_tot x nov) fit in arena.
    ArenaScope bsc(dev.arena());
    const T* d_l_all = ordered[0]->dev_ptr;
    if (!contiguous_dev) {
      T* d_l_buf = dev.arena().alloc<T>(static_cast<i64>(naux) * r_tot);
      int off = 0;
      for (const auto* f : ordered) {
        stage_factor_cols<T>(dev, d_l_buf + static_cast<i64>(off) * naux, *f, naux, 0, f->rank);
        off += f->rank;
      }
      d_l_all = d_l_buf;
    }
    T* d_btilde = dev.arena().alloc<T>(static_cast<i64>(r_tot) * nov);
    rpa_gemm_t<T>(dev, 'T', 'N', r_tot, static_cast<int>(nov), naux, static_cast<T>(1), d_l_all, naux, d_bia, naux,
                  static_cast<T>(0), d_btilde, r_tot, slices);
    weight_btilde_inplace<T>(dev, d_btilde, r_tot, 0, 0, nocc, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);

    // Exact orthogonal frequency-mode compression: collapse redundant frequency rows of Btilde via
    // complete pivoted Cholesky on G = Btilde Btilde^T + MGS2 orthonormalization (condition number 1.0).
    int r_eff = r_pos;
    int ld_bt = r_tot;
    if (r_neg == 0 && xring_compress_enabled() && r_pos >= 64 && 4LL * r_pos < nov && r_pos <= 6144) {
      const std::size_t g_bytes = static_cast<std::size_t>(r_pos) * r_pos * sizeof(T);
      const std::size_t rem_c = dev.arena().capacity() - dev.arena().used();
      if (g_bytes + (32ULL << 20) <= rem_c) {
        std::vector<double> h_g(static_cast<std::size_t>(r_pos) * r_pos);
        {
          ArenaScope gsc(dev.arena());
          T* d_g = dev.arena().alloc<T>(static_cast<i64>(r_pos) * r_pos);
          rpa_gemm_t<T>(dev, 'N', 'T', r_pos, r_pos, static_cast<int>(nov), static_cast<T>(1), d_btilde, r_pos,
                        d_btilde, r_pos, static_cast<T>(0), d_g, r_pos, slices);
          if constexpr (single) {
            std::vector<float> h_gf(static_cast<std::size_t>(r_pos) * r_pos);
            dev.download(h_gf.data(), d_g, g_bytes);
            for (std::size_t idx = 0; idx < h_gf.size(); ++idx) h_g[idx] = static_cast<double>(h_gf[idx]);
          } else {
            dev.download(h_g.data(), d_g, g_bytes);
          }
        }
        std::vector<double> h_u;
        const int r_c = build_orth_compressor_from_gram(h_g, r_pos, single ? 1.0e-6 : 1.0e-12, h_u);
        if (r_c > 0 && r_c < r_pos) {
          ArenaScope usc(dev.arena());
          const std::size_t u_bytes = static_cast<std::size_t>(r_pos) * r_c * sizeof(T);
          const std::size_t rem_u = dev.arena().capacity() - dev.arena().used();
          if (u_bytes + static_cast<std::size_t>(r_c) * 256ULL * sizeof(T) + (16ULL << 20) <= rem_u) {
            T* d_u = dev.arena().alloc<T>(static_cast<i64>(r_pos) * r_c);
            if constexpr (single) {
              std::vector<float> h_uf(h_u.size());
              for (std::size_t idx = 0; idx < h_u.size(); ++idx) h_uf[idx] = static_cast<float>(h_u[idx]);
              dev.upload(d_u, h_uf.data(), u_bytes);
            } else {
              dev.upload(d_u, h_u.data(), u_bytes);
            }
            const std::size_t tmp_budget = std::min<std::size_t>((rem_u - u_bytes) / 2, 64ULL << 20);
            const i64 bc_max = std::min<i64>(
                nov, std::max<i64>(256, static_cast<i64>(tmp_budget / std::max<std::size_t>(static_cast<std::size_t>(r_c) * sizeof(T), 1))));
            T* d_tmp = dev.arena().alloc<T>(static_cast<i64>(r_c) * bc_max);
            for (i64 c0 = 0; c0 < nov; c0 += bc_max) {
              const int cur = static_cast<int>(std::min<i64>(bc_max, nov - c0));
              rpa_gemm_t<T>(dev, 'T', 'N', r_c, cur, r_pos, static_cast<T>(1), d_u, r_pos,
                            d_btilde + c0 * static_cast<i64>(r_pos), r_pos, static_cast<T>(0), d_tmp, r_c, slices);
              dev.copy(d_btilde + c0 * static_cast<i64>(r_c), d_tmp,
                       static_cast<std::size_t>(cur) * static_cast<std::size_t>(r_c) * sizeof(T));
            }
            r_eff = r_c;
            ld_bt = r_c;
          }
        }
      }
    }

    const i64 sv_bt = static_cast<i64>(ld_bt) * nvirt;
    for (int i = 0; i < nocc; ++i) {
      if (!rank_owns_i(i, rank, nrank)) continue;
      const T* bi = d_bia + static_cast<i64>(i) * sv;
      const T* bti = d_btilde + static_cast<i64>(i) * sv_bt;
      for (int j0 = i; j0 < nocc; j0 += jb_max) {
        const int jb = std::min(jb_max, nocc - j0);
        const T* bj = d_bia + static_cast<i64>(j0) * sv;
        const T* btj = d_btilde + static_cast<i64>(j0) * sv_bt;
        rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                      static_cast<T>(0), d_achunk, nvirt, slices);
        if (r_eff > 0) {
          rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_eff, static_cast<T>(1), bti, ld_bt, btj, ld_bt,
                        static_cast<T>(0), d_wchunk, nvirt, slices);
        }
        if (r_neg > 0) {
          rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_neg, static_cast<T>(-1), bti + r_pos, ld_bt,
                        btj + r_pos, ld_bt, r_eff > 0 ? static_cast<T>(1) : static_cast<T>(0), d_wchunk, nvirt,
                        slices);
        }
        const i64 tot = static_cast<i64>(jb) * nv2;
        const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
        mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
            d_achunk, d_wchunk, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_os, do_ss, true, spin_x2, d_om,
            d_wt, nomega_rpa, d_acc, use_analytic_x2);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  } else if (l_all_bytes + two_occ_bt_bytes <= bt_budget) {
    // Case 2 (2D occupied-block tiled Btilde): first attempt streaming orthogonal mode compression
    // (G = sum Btilde_blk Btilde_blk^T) to upgrade directly into full-resident Case 1; otherwise fall back
    // to 2D tiled projection with snake j-block reuse.
    ArenaScope bsc(dev.arena());
    const T* d_l_all = ordered[0]->dev_ptr;
    if (!contiguous_dev) {
      T* d_l_buf = dev.arena().alloc<T>(static_cast<i64>(naux) * r_tot);
      int off = 0;
      for (const auto* f : ordered) {
        stage_factor_cols<T>(dev, d_l_buf + static_cast<i64>(off) * naux, *f, naux, 0, f->rank);
        off += f->rank;
      }
      d_l_all = d_l_buf;
    }
    const std::size_t bt_rem = bt_budget - l_all_bytes;
    bool upgraded_to_c1 = false;
    if (r_neg == 0 && xring_compress_enabled() && r_pos >= 64 && 4LL * r_pos < nov && r_pos <= 6144) {
      const std::size_t g_bytes = static_cast<std::size_t>(r_pos) * r_pos * sizeof(T);
      const std::size_t one_occ_bt = static_cast<std::size_t>(r_pos) * nvirt * sizeof(T);
      if (g_bytes + one_occ_bt + (32ULL << 20) <= bt_rem) {
        std::vector<double> h_g(static_cast<std::size_t>(r_pos) * r_pos);
        {
          ArenaScope gsc(dev.arena());
          T* d_g = dev.arena().alloc<T>(static_cast<i64>(r_pos) * r_pos);
          const int ib_g = std::min(nocc, std::max(1, static_cast<int>((bt_rem - g_bytes - (32ULL << 20)) /
                                                                       std::max<std::size_t>(one_occ_bt, 1))));
          T* d_blk = dev.arena().alloc<T>(static_cast<i64>(r_pos) * ib_g * nvirt);
          for (int i0 = 0; i0 < nocc; i0 += ib_g) {
            const int ic = std::min(ib_g, nocc - i0);
            rpa_gemm_t<T>(dev, 'T', 'N', r_pos, ic * nvirt, naux, static_cast<T>(1), d_l_all, naux,
                          d_bia + static_cast<i64>(i0) * sv, naux, static_cast<T>(0), d_blk, r_pos, slices);
            weight_btilde_inplace<T>(dev, d_blk, r_pos, 0, i0, ic, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
            rpa_gemm_t<T>(dev, 'N', 'T', r_pos, r_pos, ic * nvirt, static_cast<T>(1), d_blk, r_pos, d_blk, r_pos,
                          i0 == 0 ? static_cast<T>(0) : static_cast<T>(1), d_g, r_pos, slices);
          }
          if constexpr (single) {
            std::vector<float> h_gf(static_cast<std::size_t>(r_pos) * r_pos);
            dev.download(h_gf.data(), d_g, g_bytes);
            for (std::size_t idx = 0; idx < h_gf.size(); ++idx) h_g[idx] = static_cast<double>(h_gf[idx]);
          } else {
            dev.download(h_g.data(), d_g, g_bytes);
          }
        }
        std::vector<double> h_u;
        const int r_c = build_orth_compressor_from_gram(h_g, r_pos, single ? 1.0e-6 : 1.0e-12, h_u);
        if (r_c > 0 && r_c < r_pos) {
          const std::size_t btc_bytes = static_cast<std::size_t>(r_c) * nov * sizeof(T);
          const std::size_t u_bytes = static_cast<std::size_t>(r_pos) * r_c * sizeof(T);
          if (btc_bytes + u_bytes + one_occ_bt + (16ULL << 20) <= bt_rem) {
            T* d_btc = dev.arena().alloc<T>(static_cast<i64>(r_c) * nov);
            {
              ArenaScope psc(dev.arena());
              T* d_u = dev.arena().alloc<T>(static_cast<i64>(r_pos) * r_c);
              if constexpr (single) {
                std::vector<float> h_uf(h_u.size());
                for (std::size_t idx = 0; idx < h_u.size(); ++idx) h_uf[idx] = static_cast<float>(h_u[idx]);
                dev.upload(d_u, h_uf.data(), u_bytes);
              } else {
                dev.upload(d_u, h_u.data(), u_bytes);
              }
              const int ib_p = std::min(nocc, std::max(1, static_cast<int>((bt_rem - btc_bytes - u_bytes - (16ULL << 20)) /
                                                                           std::max<std::size_t>(one_occ_bt, 1))));
              T* d_blk = dev.arena().alloc<T>(static_cast<i64>(r_pos) * ib_p * nvirt);
              for (int i0 = 0; i0 < nocc; i0 += ib_p) {
                const int ic = std::min(ib_p, nocc - i0);
                rpa_gemm_t<T>(dev, 'T', 'N', r_pos, ic * nvirt, naux, static_cast<T>(1), d_l_all, naux,
                              d_bia + static_cast<i64>(i0) * sv, naux, static_cast<T>(0), d_blk, r_pos, slices);
                weight_btilde_inplace<T>(dev, d_blk, r_pos, 0, i0, ic, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
                rpa_gemm_t<T>(dev, 'T', 'N', r_c, ic * nvirt, r_pos, static_cast<T>(1), d_u, r_pos, d_blk, r_pos,
                              static_cast<T>(0), d_btc + static_cast<i64>(i0) * nvirt * r_c, r_c, slices);
              }
            }
            const i64 sv_bt = static_cast<i64>(r_c) * nvirt;
            for (int i = 0; i < nocc; ++i) {
              if (!rank_owns_i(i, rank, nrank)) continue;
              const T* bi = d_bia + static_cast<i64>(i) * sv;
              const T* bti = d_btc + static_cast<i64>(i) * sv_bt;
              for (int j0 = i; j0 < nocc; j0 += jb_max) {
                const int jb = std::min(jb_max, nocc - j0);
                const T* bj = d_bia + static_cast<i64>(j0) * sv;
                const T* btj = d_btc + static_cast<i64>(j0) * sv_bt;
                rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                              static_cast<T>(0), d_achunk, nvirt, slices);
                rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_c, static_cast<T>(1), bti, r_c, btj, r_c,
                              static_cast<T>(0), d_wchunk, nvirt, slices);
                const i64 tot = static_cast<i64>(jb) * nv2;
                const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
                mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
                    d_achunk, d_wchunk, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_os, do_ss, true, spin_x2,
                    d_om, d_wt, nomega_rpa, d_acc, use_analytic_x2);
                LDFT_CUDA(gpuGetLastError());
              }
            }
            upgraded_to_c1 = true;
          }
        }
      }
    }
    if (!upgraded_to_c1) {
    const int ib = std::min(nocc, std::max(1, static_cast<int>(bt_rem / std::max<std::size_t>(two_occ_bt_bytes, 1))));
    T* d_bti_blk = dev.arena().alloc<T>(static_cast<i64>(r_tot) * ib * nvirt);
    T* d_btj_blk = dev.arena().alloc<T>(static_cast<i64>(r_tot) * ib * nvirt);
    const i64 sv_bt = static_cast<i64>(r_tot) * nvirt;
    int cached_j0 = -1;

    for (int i0 = 0; i0 < nocc; i0 += ib) {
      const int ic = std::min(ib, nocc - i0);
      bool owns_any = false;
      for (int ii = 0; ii < ic; ++ii) {
        if (rank_owns_i(i0 + ii, rank, nrank)) {
          owns_any = true;
          break;
        }
      }
      if (!owns_any) continue;

      rpa_gemm_t<T>(dev, 'T', 'N', r_tot, ic * nvirt, naux, static_cast<T>(1), d_l_all, naux,
                    d_bia + static_cast<i64>(i0) * sv, naux, static_cast<T>(0), d_bti_blk, r_tot, slices);
      weight_btilde_inplace<T>(dev, d_bti_blk, r_tot, 0, i0, ic, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);

      const int jb_cnt = ((nocc - i0) + ib - 1) / ib;
      const bool rev = (((i0 / ib) & 1) != 0);
      for (int bj_idx = 0; bj_idx < jb_cnt; ++bj_idx) {
        const int b_off = rev ? (jb_cnt - 1 - bj_idx) : bj_idx;
        const int j0_blk = i0 + b_off * ib;
        const int jc = std::min(ib, nocc - j0_blk);
        const T* btj_blk = d_bti_blk;
        if (j0_blk != i0) {
          if (cached_j0 != j0_blk) {
            rpa_gemm_t<T>(dev, 'T', 'N', r_tot, jc * nvirt, naux, static_cast<T>(1), d_l_all, naux,
                          d_bia + static_cast<i64>(j0_blk) * sv, naux, static_cast<T>(0), d_btj_blk, r_tot, slices);
            weight_btilde_inplace<T>(dev, d_btj_blk, r_tot, 0, j0_blk, jc, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
            cached_j0 = j0_blk;
          }
          btj_blk = d_btj_blk;
        }

        for (int ii = 0; ii < ic; ++ii) {
          const int i = i0 + ii;
          if (!rank_owns_i(i, rank, nrank)) continue;
          const T* bi = d_bia + static_cast<i64>(i) * sv;
          const T* bti = d_bti_blk + static_cast<i64>(ii) * sv_bt;
          const int j_start = (j0_blk == i0) ? i : j0_blk;
          const int j_end = j0_blk + jc;
          for (int j0 = j_start; j0 < j_end; j0 += jb_max) {
            const int jb = std::min(jb_max, j_end - j0);
            const T* bj = d_bia + static_cast<i64>(j0) * sv;
            const T* btj = btj_blk + static_cast<i64>(j0 - j0_blk) * sv_bt;
            rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                          static_cast<T>(0), d_achunk, nvirt, slices);
            eval_wchunk_full(bti, btj, jb);
            const i64 tot = static_cast<i64>(jb) * nv2;
            const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
            mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
                d_achunk, d_wchunk, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_os, do_ss, true, spin_x2,
                d_om, d_wt, nomega_rpa, d_acc, use_analytic_x2);
            LDFT_CUDA(gpuGetLastError());
          }
        }
      }
    }
    }
  } else {
    // Case 3 (extreme tight-VRAM fallback): outer (i, j0) still computes A_ij ONCE per tile and streams
    // uniform-sign factor sub-batches into resident d_wchunk before launching the single fused reduction kernel.
    ArenaScope bsc(dev.arena());
    const std::size_t base_r = static_cast<std::size_t>((contiguous_dev ? 0 : naux) + nvirt) * sizeof(T);
    int jb_sub = jb_max;
    if (bt_budget > base_r) {
      const int fit_jb = static_cast<int>((bt_budget - base_r) / std::max<std::size_t>(static_cast<std::size_t>(nvirt) * sizeof(T), 1));
      jb_sub = std::min(jb_max, std::max(1, fit_jb));
    } else {
      jb_sub = 1;
    }
    const std::size_t per_r_sub =
        static_cast<std::size_t>((contiguous_dev ? 0 : naux) + (1 + jb_sub) * nvirt) * sizeof(T);
    const int max_r_sub = std::max(1, static_cast<int>(bt_budget / std::max<std::size_t>(per_r_sub, 1)));
    T* d_lsub = contiguous_dev ? nullptr : dev.arena().alloc<T>(static_cast<i64>(naux) * max_r_sub);
    T* d_bti_sub = dev.arena().alloc<T>(static_cast<i64>(max_r_sub) * nvirt);
    T* d_btj_sub = dev.arena().alloc<T>(static_cast<i64>(max_r_sub) * jb_sub * nvirt);

    struct SubSlice {
      const LowRankFactor<T>* f;
      int col_off;
      int cols;
      int row_off;
      T sign;
    };
    std::vector<SubSlice> subs;
    {
      int row_pos = 0;
      for (const auto* f : ordered) {
        const T sgn = (weights[f->freq_idx] >= 0.0) ? static_cast<T>(1) : static_cast<T>(-1);
        for (int c0 = 0; c0 < f->rank; c0 += max_r_sub) {
          const int cc = std::min(max_r_sub, f->rank - c0);
          subs.push_back({f, c0, cc, row_pos + c0, sgn});
        }
        row_pos += f->rank;
      }
    }

    for (int i = 0; i < nocc; ++i) {
      if (!rank_owns_i(i, rank, nrank)) continue;
      const T* bi = d_bia + static_cast<i64>(i) * sv;
      for (int j0 = i; j0 < nocc; j0 += jb_sub) {
        const int jb = std::min(jb_sub, nocc - j0);
        const T* bj = d_bia + static_cast<i64>(j0) * sv;
        rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                      static_cast<T>(0), d_achunk, nvirt, slices);

        std::size_t sp = 0;
        bool first_sub = true;
        while (sp < subs.size()) {
          int r_sub = 0;
          const int row0 = subs[sp].row_off;
          const T sgn = subs[sp].sign;
          std::size_t se = sp;
          while (se < subs.size() && subs[se].sign == sgn) {
            if (se > sp && r_sub + subs[se].cols > max_r_sub) break;
            r_sub += subs[se].cols;
            ++se;
          }
          const T* l_ptr = nullptr;
          if (contiguous_dev) {
            l_ptr = ordered[0]->dev_ptr + static_cast<i64>(row0) * naux;
          } else {
            int off = 0;
            for (std::size_t idx = sp; idx < se; ++idx) {
              stage_factor_cols<T>(dev, d_lsub + static_cast<i64>(off) * naux, *subs[idx].f, naux, subs[idx].col_off,
                                   subs[idx].cols);
              off += subs[idx].cols;
            }
            l_ptr = d_lsub;
          }
          rpa_gemm_t<T>(dev, 'T', 'N', r_sub, nvirt, naux, static_cast<T>(1), l_ptr, naux, bi, naux,
                        static_cast<T>(0), d_bti_sub, r_sub, slices);
          rpa_gemm_t<T>(dev, 'T', 'N', r_sub, jb * nvirt, naux, static_cast<T>(1), l_ptr, naux, bj, naux,
                        static_cast<T>(0), d_btj_sub, r_sub, slices);
          weight_btilde_inplace<T>(dev, d_bti_sub, r_sub, row0, i, 1, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
          weight_btilde_inplace<T>(dev, d_btj_sub, r_sub, row0, j0, jb, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
          rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_sub, sgn, d_bti_sub, r_sub, d_btj_sub, r_sub,
                        first_sub ? static_cast<T>(0) : static_cast<T>(1), d_wchunk, nvirt, slices);
          first_sub = false;
          sp = se;
        }

        const i64 tot = static_cast<i64>(jb) * nv2;
        const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
        mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
            d_achunk, d_wchunk, d_eo, d_ev, i, j0, jb, nvirt, reg.kind, reg.param, do_os, do_ss, true, spin_x2, d_om,
            d_wt, nomega_rpa, d_acc, use_analytic_x2);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  }

  double h_acc[3] = {0.0, 0.0, 0.0};
  dev.download(h_acc, d_acc, 3 * sizeof(double));
  ec_os_out += h_acc[0];
  ec_ss_out += h_acc[1];
  ec_xring_out += h_acc[2];
  t_xring += now_sec() - tx0;
}

// Host-RAM cache for out-of-core B_{P,ia} slices (naux x nocc*nvirt of type T).
// Eliminates O((N_o/ib)^2) redundant df.mo_ov_tensor calls in chunked MP2/xring/dRPA and lets
// Stage 1 (dRPA) and Stage 2 (xring/MP2) share B_ov cleanly without dropping FP32 to FP64.
// Capped at 16 GiB by default (override via LOUPDFT_HOST_BOV_GIB; 0 disables caching) and bad_alloc-safe.
template <class T>
struct HostBovCache {
  const RpaFitRef& df;
  Device& dev;
  const double* d_co = nullptr;
  const double* d_cv = nullptr;
  int nao = 0, naux = 0, nocc = 0, nvirt = 0;
  i64 sv = 0;
  int n_cached = 0;
  std::vector<T> buf;
  std::vector<unsigned char> valid;

  HostBovCache(const RpaFitRef& df_in, Device& dev_in, const double* co, const double* cv, int nocc_in, int nvirt_in)
      : df(df_in),
        dev(dev_in),
        d_co(co),
        d_cv(cv),
        nao(df_in.nao()),
        naux(df_in.naux()),
        nocc(nocc_in),
        nvirt(nvirt_in),
        sv(static_cast<i64>(df_in.naux()) * nvirt_in) {
    if (nocc <= 0 || nvirt <= 0 || sv <= 0) return;
    std::size_t gib = 16;
    if (const char* env = std::getenv("LOUPDFT_HOST_BOV_GIB")) {
      const long long v = std::atoll(env);
      gib = (v <= 0) ? 0 : static_cast<std::size_t>(v);
    }
    const std::size_t max_bytes = gib << 30;
    const std::size_t per_orb = static_cast<std::size_t>(sv) * sizeof(T);
    int want = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nocc), max_bytes / std::max<std::size_t>(per_orb, 1)));
    while (want > 0) {
      try {
        buf.resize(static_cast<std::size_t>(want) * static_cast<std::size_t>(sv));
        valid.assign(static_cast<std::size_t>(want), 0);
        n_cached = want;
        break;
      } catch (const std::bad_alloc&) {
        buf.clear();
        buf.shrink_to_fit();
        want /= 2;
      }
    }
  }

  void compute_direct(int i0, int ic, T* d_dst) const {
    if constexpr (std::is_same_v<T, float>)
      df.mo_ov_tensor_f32(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_dst);
    else
      df.mo_ov_tensor(d_co + static_cast<i64>(i0) * nao, ic, d_cv, nvirt, d_dst);
  }

  void load_range(int i0, int ic, T* d_dst, double& t_bia) {
    if (ic <= 0) return;
    const double t0 = now_sec();
    const int c_end = std::min(i0 + ic, n_cached);
    int cur = i0;
    while (cur < c_end) {
      const unsigned char state = valid[cur];
      int run_end = cur + 1;
      while (run_end < c_end && valid[run_end] == state) ++run_end;
      const int cnt = run_end - cur;
      T* dst_ptr = d_dst + static_cast<i64>(cur - i0) * sv;
      T* host_ptr = buf.data() + static_cast<i64>(cur) * sv;
      const std::size_t bytes = static_cast<std::size_t>(cnt) * static_cast<std::size_t>(sv) * sizeof(T);
      if (state) {
        dev.upload(dst_ptr, host_ptr, bytes);
      } else {
        dev.sync();
        compute_direct(cur, cnt, dst_ptr);
        dev.download(host_ptr, dst_ptr, bytes);
        for (int k = cur; k < run_end; ++k) valid[k] = 1;
      }
      cur = run_end;
    }
    if (c_end < i0 + ic) {
      const int r0 = std::max(i0, n_cached);
      const int cnt = (i0 + ic) - r0;
      dev.sync();
      compute_direct(r0, cnt, d_dst + static_cast<i64>(r0 - i0) * sv);
      dev.sync();
    }
    t_bia += now_sec() - t0;
  }
};

// Occupied-chunked canonical regularized OS/SS RI-MP2 (templated on float/double with jb > 1 batching and HostBovCache).
template <class T>
void canonical_mp2_chunked(HostBovCache<T>& cache, Device& dev, const double* d_eo, const double* d_ev, int naux,
                           int nocc, int nvirt, RpaReg reg, int slices, RpaResult& res, bool do_os = true,
                           bool do_ss = true) {
  if ((!do_os && !do_ss) || nocc <= 0 || nvirt <= 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  const i64 sv = static_cast<i64>(naux) * nvirt;
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = single ? (128ULL << 20) : (256ULL << 20);
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);
  const std::size_t pair_bytes = static_cast<std::size_t>(nv2) * sizeof(T);
  const std::size_t per_occ = static_cast<std::size_t>(2LL * sv) * sizeof(T);
  LDFT_REQUIRE(usable > pair_bytes + per_occ, "gto_rpa: insufficient arena for chunked canonical MP2");
  const std::size_t chunk_cap = std::min<std::size_t>((usable - per_occ) / 3, 256ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvirt, 1));
  int jb_max = std::min({nocc, max_jb_int, std::max(1, static_cast<int>(chunk_cap / std::max<std::size_t>(pair_bytes, 1)))});
  const std::size_t achunk_bytes = static_cast<std::size_t>(jb_max) * pair_bytes;
  const int ib = std::min(nocc, std::max(1, static_cast<int>((usable - achunk_bytes) / std::max<std::size_t>(per_occ, 1))));
  jb_max = std::min(jb_max, ib);

  T* d_bi = ar.alloc<T>(static_cast<i64>(ib) * sv);
  T* d_bj = ar.alloc<T>(static_cast<i64>(ib) * sv);
  T* d_achunk = ar.alloc<T>(static_cast<i64>(jb_max) * nv2);
  double* d_acc = ar.alloc_zero<double>(3);
  const bool ss_only = (!do_os && do_ss);
  int cached_j0 = -1;

  for (int i0 = 0; i0 < nocc; i0 += ib) {
    const int ic = std::min(ib, nocc - i0);
    cache.load_range(i0, ic, d_bi, res.t_bia);
    const int jb_cnt = ((nocc - i0) + ib - 1) / ib;
    const bool rev = (((i0 / ib) & 1) != 0);
    for (int bj_idx = 0; bj_idx < jb_cnt; ++bj_idx) {
      const int b_off = rev ? (jb_cnt - 1 - bj_idx) : bj_idx;
      const int j0 = i0 + b_off * ib;
      const int jc = std::min(ib, nocc - j0);
      const T* bj_base = d_bi;
      if (j0 != i0) {
        if (cached_j0 != j0) {
          cache.load_range(j0, jc, d_bj, res.t_bia);
          cached_j0 = j0;
        }
        bj_base = d_bj;
      }
      const double tg = now_sec();
      for (int ii = 0; ii < ic; ++ii) {
        const int i = i0 + ii;
        const int jj_start = (j0 == i0) ? (ss_only ? (ii + 1) : ii) : 0;
        const T* bi = d_bi + static_cast<i64>(ii) * sv;
        for (int jj = jj_start; jj < jc; jj += jb_max) {
          const int jb = std::min(jb_max, jc - jj);
          const T* bj = bj_base + static_cast<i64>(jj) * sv;
          rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                        static_cast<T>(0), d_achunk, nvirt, slices);
          const i64 tot = static_cast<i64>(jb) * nv2;
          const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
          mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
              d_achunk, nullptr, d_eo, d_ev, i, j0 + jj, jb, nvirt, reg.kind, reg.param, do_os, do_ss, false, 0.0,
              nullptr, nullptr, 0, d_acc);
          LDFT_CUDA(gpuGetLastError());
        }
      }
      dev.sync();
      res.t_gemm += now_sec() - tg;
    }
  }
  double h_acc[3] = {0.0, 0.0, 0.0};
  dev.download(h_acc, d_acc, 3 * sizeof(double));
  res.ec_os_mp2 += h_acc[0];
  res.ec_drpa += h_acc[0];
  res.ec_ss_mp2 += h_acc[1];
  res.ec_xring += h_acc[1];
}

// Occupied-chunked UKS opposite-spin (alpha-beta) regularized RI-MP2 (templated on float/double with jb > 1 batching).
template <class T>
void canonical_mp2_os_ab_chunked(HostBovCache<T>& cache_a, HostBovCache<T>& cache_b, Device& dev, const double* d_eoa,
                                 const double* d_eva, const double* d_eob, const double* d_evb, int naux, int na,
                                 int nva, int nb, int nvb, RpaReg reg, int slices, RpaResult& res) {
  if (na <= 0 || nb <= 0 || nva <= 0 || nvb <= 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nvab = static_cast<i64>(nva) * nvb;
  const i64 sva = static_cast<i64>(naux) * nva;
  const i64 svb = static_cast<i64>(naux) * nvb;
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = single ? (128ULL << 20) : (256ULL << 20);
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);
  const std::size_t pair_bytes = static_cast<std::size_t>(nvab) * sizeof(T);
  const std::size_t per_occ = static_cast<std::size_t>(sva + svb) * sizeof(T);
  LDFT_REQUIRE(usable > pair_bytes + per_occ, "gto_rpa_uks: insufficient arena for chunked UKS OS-MP2");
  const std::size_t chunk_cap = std::min<std::size_t>((usable - per_occ) / 3, 256ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvb, 1));
  int jb_max = std::min({nb, max_jb_int, std::max(1, static_cast<int>(chunk_cap / std::max<std::size_t>(pair_bytes, 1)))});
  const std::size_t achunk_bytes = static_cast<std::size_t>(jb_max) * pair_bytes;
  const int ib = std::min(
      {std::max(na, nb), std::max(1, static_cast<int>((usable - achunk_bytes) / std::max<std::size_t>(per_occ, 1)))});
  const int iba = std::min(na, ib);
  const int ibb = std::min(nb, ib);
  jb_max = std::min(jb_max, ibb);

  T* d_bi = ar.alloc<T>(static_cast<i64>(iba) * sva);
  T* d_bj = ar.alloc<T>(static_cast<i64>(ibb) * svb);
  T* d_achunk = ar.alloc<T>(static_cast<i64>(jb_max) * nvab);
  double* d_acc = ar.alloc_zero<double>(1);
  const int jb_cnt = (nb + ibb - 1) / ibb;
  int cached_j0 = -1;

  for (int i0 = 0; i0 < na; i0 += iba) {
    const int ic = std::min(iba, na - i0);
    cache_a.load_range(i0, ic, d_bi, res.t_bia);
    const bool rev = (((i0 / iba) & 1) != 0);
    for (int bj_idx = 0; bj_idx < jb_cnt; ++bj_idx) {
      const int b_off = rev ? (jb_cnt - 1 - bj_idx) : bj_idx;
      const int j0 = b_off * ibb;
      const int jc = std::min(ibb, nb - j0);
      if (cached_j0 != j0) {
        cache_b.load_range(j0, jc, d_bj, res.t_bia);
        cached_j0 = j0;
      }
      const double tg = now_sec();
      for (int ii = 0; ii < ic; ++ii) {
        const T* bi = d_bi + static_cast<i64>(ii) * sva;
        for (int jj = 0; jj < jc; jj += jb_max) {
          const int jb = std::min(jb_max, jc - jj);
          const T* bj = d_bj + static_cast<i64>(jj) * svb;
          rpa_gemm_t<T>(dev, 'T', 'N', nva, jb * nvb, naux, static_cast<T>(1), bi, naux, bj, naux, static_cast<T>(0),
                        d_achunk, nva, slices);
          const i64 tot = static_cast<i64>(jb) * nvab;
          const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
          mp2_os_ab_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
              d_achunk, d_eoa, d_eva, d_eob, d_evb, i0 + ii, j0 + jj, jb, nva, nvb, reg.kind, reg.param, d_acc);
          LDFT_CUDA(gpuGetLastError());
        }
      }
      dev.sync();
      res.t_gemm += now_sec() - tg;
    }
  }
  double h_os = 0.0;
  dev.download(&h_os, d_acc, sizeof(double));
  res.ec_os_mp2 += h_os;
  res.ec_drpa += h_os;
}

// Occupied-chunked fallback for giant molecules where full B_ov exceeds arena in xring modes.
// Preserves FP32 when requested (T = float), uses jb > 1 batched GEMMs, HostBovCache (O(N_o/ib) MO transforms),
// fused Piece-2 frequency GEMMs, and evaluates A_ij ONCE per (i, j0) tile.
template <class T>
void xring_mp2_channel_chunked(HostBovCache<T>& cache, Device& dev, const double* d_eo, const double* d_ev, int naux,
                               int nocc, int nvirt, const double* omegas, const double* weights, int nomega_rpa,
                               double spin_x2, bool do_os, bool do_ss, RpaReg reg, int slices,
                               const std::vector<LowRankFactor<T>>& factors, double& ec_os_out, double& ec_ss_out,
                               double& ec_xring_out, double& t_bia, double& t_xring) {
  if (nocc <= 0 || nvirt <= 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  const i64 sv = static_cast<i64>(naux) * nvirt;

  std::vector<const LowRankFactor<T>*> ordered;
  int r_pos = 0, r_neg = 0;
  for (const auto& f : factors) {
    if (f.rank > 0 && weights[f.freq_idx] >= 0.0) {
      ordered.push_back(&f);
      r_pos += f.rank;
    }
  }
  for (const auto& f : factors) {
    if (f.rank > 0 && weights[f.freq_idx] < 0.0) {
      ordered.push_back(&f);
      r_neg += f.rank;
    }
  }
  const int r_tot = r_pos + r_neg;

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  double* d_om = ar.alloc<double>(nomega_rpa);
  double* d_wt = ar.alloc<double>(nomega_rpa);
  double* d_acc = ar.alloc_zero<double>(3);
  dev.upload(d_om, omegas, static_cast<std::size_t>(nomega_rpa) * sizeof(double));
  dev.upload(d_wt, weights, static_cast<std::size_t>(nomega_rpa) * sizeof(double));
  const bool use_analytic_x2 = check_analytic_x2_from_dev(dev, d_eo, nocc, d_ev, nvirt, omegas, weights, nomega_rpa);

  double* d_row_w2 = nullptr;
  double* d_row_sw = nullptr;
  if (r_tot > 0) {
    std::vector<double> h_row_w2(r_tot), h_row_sw(r_tot);
    int pos = 0;
    for (const auto* f : ordered) {
      const int m = f->freq_idx;
      const double w2 = omegas[m] * omegas[m];
      const double sw = std::sqrt(std::fabs(weights[m]) / kTwoPi);
      for (int c = 0; c < f->rank; ++c) {
        h_row_w2[pos + c] = w2;
        h_row_sw[pos + c] = sw;
      }
      pos += f->rank;
    }
    d_row_w2 = ar.alloc<double>(r_tot);
    d_row_sw = ar.alloc<double>(r_tot);
    dev.upload(d_row_w2, h_row_w2.data(), static_cast<std::size_t>(r_tot) * sizeof(double));
    dev.upload(d_row_sw, h_row_sw.data(), static_cast<std::size_t>(r_tot) * sizeof(double));
  }

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = single ? (128ULL << 20) : (256ULL << 20);
  const std::size_t usable = avail > reserve ? (avail - reserve) : (avail / 2);
  const std::size_t pair_bytes = static_cast<std::size_t>(nv2) * sizeof(T);
  const std::size_t pair_mult = (r_tot > 0) ? 2ULL : 1ULL;
  const std::size_t chunk_cap = std::min<std::size_t>(usable / 6, 128ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvirt, 1));
  int jb_max = std::min(
      {nocc, max_jb_int, std::max(1, static_cast<int>(chunk_cap / std::max<std::size_t>(pair_mult * pair_bytes, 1)))});
  const std::size_t chunk_bytes = static_cast<std::size_t>(jb_max) * pair_mult * pair_bytes;
  LDFT_REQUIRE(usable > chunk_bytes, "gto_rpa: insufficient arena for chunked xring");
  const std::size_t rem_u = usable - chunk_bytes;

  // Prefer keeping all L_m + block-projected Btilde_i/j resident so each (i0, j0) block projects once.
  const std::size_t l_all_bytes = static_cast<std::size_t>(naux) * r_tot * sizeof(T);
  const std::size_t per_occ_full = static_cast<std::size_t>(2LL * (naux + r_tot) * nvirt) * sizeof(T);
  const bool full_l_resident = (r_tot == 0) || (l_all_bytes + per_occ_full <= rem_u);

  if (full_l_resident) {
    const int ib = std::min(
        nocc, std::max(1, static_cast<int>((rem_u - l_all_bytes) / std::max<std::size_t>(per_occ_full, 1))));
    jb_max = std::min(jb_max, ib);
    T* d_bi = ar.alloc<T>(static_cast<i64>(ib) * sv);
    T* d_bj = ar.alloc<T>(static_cast<i64>(ib) * sv);
    T* d_achunk = ar.alloc<T>(static_cast<i64>(jb_max) * nv2);
    T* d_wchunk = (r_tot > 0) ? ar.alloc<T>(static_cast<i64>(jb_max) * nv2) : nullptr;
    T* d_l_all = (r_tot > 0) ? ar.alloc<T>(static_cast<i64>(naux) * r_tot) : nullptr;
    T* d_bti = (r_tot > 0) ? ar.alloc<T>(static_cast<i64>(r_tot) * ib * nvirt) : nullptr;
    T* d_btj = (r_tot > 0) ? ar.alloc<T>(static_cast<i64>(r_tot) * ib * nvirt) : nullptr;

    if (r_tot > 0) {
      int off = 0;
      for (const auto* f : ordered) {
        stage_factor_cols<T>(dev, d_l_all + static_cast<i64>(off) * naux, *f, naux, 0, f->rank);
        off += f->rank;
      }
    }

    const i64 sv_bt = static_cast<i64>(r_tot) * nvirt;
    int cached_j0 = -1;
    for (int i0 = 0; i0 < nocc; i0 += ib) {
      const int ic = std::min(ib, nocc - i0);
      cache.load_range(i0, ic, d_bi, t_bia);
      if (r_tot > 0) {
        const double tx0 = now_sec();
        rpa_gemm_t<T>(dev, 'T', 'N', r_tot, ic * nvirt, naux, static_cast<T>(1), d_l_all, naux, d_bi, naux,
                      static_cast<T>(0), d_bti, r_tot, slices);
        weight_btilde_inplace<T>(dev, d_bti, r_tot, 0, i0, ic, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
        t_xring += now_sec() - tx0;
      }
      const int jb_cnt = ((nocc - i0) + ib - 1) / ib;
      const bool rev = (((i0 / ib) & 1) != 0);
      for (int bj_idx = 0; bj_idx < jb_cnt; ++bj_idx) {
        const int b_off = rev ? (jb_cnt - 1 - bj_idx) : bj_idx;
        const int j0 = i0 + b_off * ib;
        const int jc = std::min(ib, nocc - j0);
        const T* bj_base = d_bi;
        const T* btj_base = d_bti;
        if (j0 != i0) {
          if (cached_j0 != j0) {
            cache.load_range(j0, jc, d_bj, t_bia);
            if (r_tot > 0) {
              const double tx1 = now_sec();
              rpa_gemm_t<T>(dev, 'T', 'N', r_tot, jc * nvirt, naux, static_cast<T>(1), d_l_all, naux, d_bj, naux,
                            static_cast<T>(0), d_btj, r_tot, slices);
              weight_btilde_inplace<T>(dev, d_btj, r_tot, 0, j0, jc, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
              t_xring += now_sec() - tx1;
            }
            cached_j0 = j0;
          }
          bj_base = d_bj;
          btj_base = d_btj;
        }
        const double tx2 = now_sec();
        for (int ii = 0; ii < ic; ++ii) {
          const int i = i0 + ii;
          const int jj_start = (j0 == i0) ? ii : 0;
          const T* bi = d_bi + static_cast<i64>(ii) * sv;
          const T* bti = (r_tot > 0) ? (d_bti + static_cast<i64>(ii) * sv_bt) : nullptr;
          for (int jj = jj_start; jj < jc; jj += jb_max) {
            const int jb = std::min(jb_max, jc - jj);
            const T* bj = bj_base + static_cast<i64>(jj) * sv;
            rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                          static_cast<T>(0), d_achunk, nvirt, slices);
            if (r_tot > 0) {
              const T* btj = btj_base + static_cast<i64>(jj) * sv_bt;
              if (r_pos > 0) {
                rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_pos, static_cast<T>(1), bti, r_tot, btj, r_tot,
                              static_cast<T>(0), d_wchunk, nvirt, slices);
              }
              if (r_neg > 0) {
                rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_neg, static_cast<T>(-1), bti + r_pos, r_tot,
                              btj + r_pos, r_tot, r_pos > 0 ? static_cast<T>(1) : static_cast<T>(0), d_wchunk, nvirt,
                              slices);
              }
            }
            const i64 tot = static_cast<i64>(jb) * nv2;
            const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
            mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
                d_achunk, d_wchunk, d_eo, d_ev, i, j0 + jj, jb, nvirt, reg.kind, reg.param, do_os, do_ss, true, spin_x2,
                d_om, d_wt, nomega_rpa, d_acc, use_analytic_x2);
            LDFT_CUDA(gpuGetLastError());
          }
        }
        dev.sync();
        t_xring += now_sec() - tx2;
      }
    }
  } else {
    // Extreme tight-VRAM chunked fallback: stream factor sub-batches inside (ii, jj) so A_ij is still computed ONCE!
    const std::size_t per_occ_b = static_cast<std::size_t>(2LL * sv) * sizeof(T);
    const std::size_t min_sub = static_cast<std::size_t>(naux + 2 * nvirt) * sizeof(T);
    LDFT_REQUIRE(rem_u > per_occ_b + min_sub, "gto_rpa: insufficient arena for chunked xring");
    const std::size_t sub_target = std::min<std::size_t>(rem_u - per_occ_b, std::min<std::size_t>(rem_u / 3, 128ULL << 20));
    const int ib = std::min(nocc, std::max(1, static_cast<int>((rem_u - sub_target) / std::max<std::size_t>(per_occ_b, 1))));
    const std::size_t sub_actual = rem_u - static_cast<std::size_t>(ib) * per_occ_b;
    jb_max = std::min(jb_max, ib);
    if (static_cast<std::size_t>(naux + (1 + jb_max) * nvirt) * sizeof(T) > sub_actual) {
      const std::size_t base_r = static_cast<std::size_t>(naux + nvirt) * sizeof(T);
      const int fit_jb = (sub_actual > base_r)
                             ? static_cast<int>((sub_actual - base_r) / std::max<std::size_t>(static_cast<std::size_t>(nvirt) * sizeof(T), 1))
                             : 1;
      jb_max = std::min(jb_max, std::max(1, fit_jb));
    }
    const std::size_t per_r_sub = static_cast<std::size_t>(naux + (1 + jb_max) * nvirt) * sizeof(T);
    const int max_r_sub = std::max(1, static_cast<int>(sub_actual / std::max<std::size_t>(per_r_sub, 1)));

    T* d_bi = ar.alloc<T>(static_cast<i64>(ib) * sv);
    T* d_bj = ar.alloc<T>(static_cast<i64>(ib) * sv);
    T* d_achunk = ar.alloc<T>(static_cast<i64>(jb_max) * nv2);
    T* d_wchunk = ar.alloc<T>(static_cast<i64>(jb_max) * nv2);
    T* d_lsub = ar.alloc<T>(static_cast<i64>(naux) * max_r_sub);
    T* d_bti_sub = ar.alloc<T>(static_cast<i64>(max_r_sub) * nvirt);
    T* d_btj_sub = ar.alloc<T>(static_cast<i64>(max_r_sub) * jb_max * nvirt);

    struct SubSlice {
      const LowRankFactor<T>* f;
      int col_off;
      int cols;
      int row_off;
      T sign;
    };
    std::vector<SubSlice> subs;
    {
      int row_pos = 0;
      for (const auto* f : ordered) {
        const T sgn = (weights[f->freq_idx] >= 0.0) ? static_cast<T>(1) : static_cast<T>(-1);
        for (int c0 = 0; c0 < f->rank; c0 += max_r_sub) {
          const int cc = std::min(max_r_sub, f->rank - c0);
          subs.push_back({f, c0, cc, row_pos + c0, sgn});
        }
        row_pos += f->rank;
      }
    }

    int cached_j0 = -1;
    for (int i0 = 0; i0 < nocc; i0 += ib) {
      const int ic = std::min(ib, nocc - i0);
      cache.load_range(i0, ic, d_bi, t_bia);
      const int jb_cnt = ((nocc - i0) + ib - 1) / ib;
      const bool rev = (((i0 / ib) & 1) != 0);
      for (int bj_idx = 0; bj_idx < jb_cnt; ++bj_idx) {
        const int b_off = rev ? (jb_cnt - 1 - bj_idx) : bj_idx;
        const int j0 = i0 + b_off * ib;
        const int jc = std::min(ib, nocc - j0);
        const T* bj_base = d_bi;
        if (j0 != i0) {
          if (cached_j0 != j0) {
            cache.load_range(j0, jc, d_bj, t_bia);
            cached_j0 = j0;
          }
          bj_base = d_bj;
        }
        const double tx2 = now_sec();
        for (int ii = 0; ii < ic; ++ii) {
          const int i = i0 + ii;
          const int jj_start = (j0 == i0) ? ii : 0;
          const T* bi = d_bi + static_cast<i64>(ii) * sv;
          for (int jj = jj_start; jj < jc; jj += jb_max) {
            const int jb = std::min(jb_max, jc - jj);
            const T* bj = bj_base + static_cast<i64>(jj) * sv;
            rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, naux, static_cast<T>(1), bi, naux, bj, naux,
                          static_cast<T>(0), d_achunk, nvirt, slices);
            std::size_t sp = 0;
            bool first_sub = true;
            while (sp < subs.size()) {
              int r_sub = 0;
              const int row0 = subs[sp].row_off;
              const T sgn = subs[sp].sign;
              std::size_t se = sp;
              while (se < subs.size() && subs[se].sign == sgn) {
                if (se > sp && r_sub + subs[se].cols > max_r_sub) break;
                r_sub += subs[se].cols;
                ++se;
              }
              int off = 0;
              for (std::size_t idx = sp; idx < se; ++idx) {
                stage_factor_cols<T>(dev, d_lsub + static_cast<i64>(off) * naux, *subs[idx].f, naux, subs[idx].col_off,
                                     subs[idx].cols);
                off += subs[idx].cols;
              }
              rpa_gemm_t<T>(dev, 'T', 'N', r_sub, nvirt, naux, static_cast<T>(1), d_lsub, naux, bi, naux,
                            static_cast<T>(0), d_bti_sub, r_sub, slices);
              rpa_gemm_t<T>(dev, 'T', 'N', r_sub, jb * nvirt, naux, static_cast<T>(1), d_lsub, naux, bj, naux,
                            static_cast<T>(0), d_btj_sub, r_sub, slices);
              weight_btilde_inplace<T>(dev, d_bti_sub, r_sub, row0, i, 1, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
              weight_btilde_inplace<T>(dev, d_btj_sub, r_sub, row0, j0 + jj, jb, nvirt, d_eo, d_ev, d_row_w2, d_row_sw);
              rpa_gemm_t<T>(dev, 'T', 'N', nvirt, jb * nvirt, r_sub, sgn, d_bti_sub, r_sub, d_btj_sub, r_sub,
                            first_sub ? static_cast<T>(0) : static_cast<T>(1), d_wchunk, nvirt, slices);
              first_sub = false;
              sp = se;
            }
            const i64 tot = static_cast<i64>(jb) * nv2;
            const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
            mp2_os_ss_x2_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(
                d_achunk, d_wchunk, d_eo, d_ev, i, j0 + jj, jb, nvirt, reg.kind, reg.param, do_os, do_ss, true, spin_x2,
                d_om, d_wt, nomega_rpa, d_acc, use_analytic_x2);
            LDFT_CUDA(gpuGetLastError());
          }
        }
        dev.sync();
        t_xring += now_sec() - tx2;
      }
    }
  }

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
      rpa_sgemm_tc(dev, 'N', 'T', naux, naux, static_cast<int>(nov), 1.0f, d_w, naux, d_w, naux, 0.0f, d_prod, naux);
      add_f32_to_f64(dev, d_prod, d_pi_batch + static_cast<i64>(k) * nnaux, nnaux);
    } else {
      rpa_gemm(dev, 'N', 'T', naux, naux, static_cast<int>(nov), 1.0, d_w, naux, d_w, naux, 1.0,
               d_pi_batch + static_cast<i64>(k) * nnaux, naux, ozaki_slices);
    }
  }
  dev.sync();
  res.t_gemm += now_sec() - t0;
}

// Templated UKS occupied-chunked Pi accumulator (preserves FP32 when T=float and shares HostBovCache).
template <class T>
void accumulate_spin_pi_uks_t(HostBovCache<T>& cache, Device& dev, int naux, int nocc, int nvirt, const double* d_eo,
                              const double* d_ev, const double* omegas, int m0, int mc, double* d_pi_batch,
                              int ozaki_slices, RpaResult& res) {
  if (nocc <= 0 || nvirt <= 0 || mc <= 0) return;
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t reserve = single ? (128ULL << 20) : (256ULL << 20);
  const std::size_t prod_bytes = single ? (static_cast<std::size_t>(nnaux) * sizeof(float)) : 0ULL;
  const std::size_t need_full = static_cast<std::size_t>(2LL * naux * nov) * sizeof(T) + prod_bytes + reserve;
  if (need_full <= avail) {
    T* d_bia = ar.alloc<T>(static_cast<i64>(naux) * nov);
    cache.load_range(0, nocc, d_bia, res.t_bia);
    accumulate_spin_pi_from_bia<T>(dev, d_bia, naux, nocc, nvirt, d_eo, d_ev, omegas, m0, mc, d_pi_batch, ozaki_slices,
                                   res);
    return;
  }
  const std::size_t usable = avail > (reserve + prod_bytes) ? (avail - reserve - prod_bytes) : (avail / 2);
  const std::size_t per_occ = static_cast<std::size_t>(2LL * naux * nvirt) * sizeof(T);
  const int ib = std::min(nocc, std::max(1, static_cast<int>(usable / std::max<std::size_t>(per_occ, 1))));
  T* d_bia = ar.alloc<T>(static_cast<i64>(naux) * ib * nvirt);
  T* d_w = ar.alloc<T>(static_cast<i64>(naux) * ib * nvirt);
  T* d_prod = single ? ar.alloc<T>(nnaux) : nullptr;
  for (int i0 = 0; i0 < nocc; i0 += ib) {
    const int ic = std::min(ib, nocc - i0);
    const int nov_c = ic * nvirt;
    cache.load_range(i0, ic, d_bia, res.t_bia);
    const double tg = now_sec();
    for (int k = 0; k < mc; ++k) {
      scale_bia_t<T>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], 1.0, d_w);
      double* pi_k = d_pi_batch + static_cast<i64>(k) * nnaux;
      if constexpr (single) {
        rpa_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_w, naux, d_w, naux, 0.0f, d_prod, naux);
        add_f32_to_f64(dev, d_prod, pi_k, nnaux);
      } else {
        rpa_gemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_w, naux, d_w, naux, 1.0, pi_k, naux, ozaki_slices);
      }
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
        rpa_sgemm_tc(dev, 'N', 'T', naux, naux, nov, 1.0f, w, naux, w, naux, 0.0f, product, naux);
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
                               int xring_kind, std::vector<LowRankFactor<T>>& factors, RpaResult& res,
                               DeviceFactorPool<T>* dev_pool = nullptr) const {
    constexpr bool single = std::is_same_v<T, float>;
    const int nov = nocc * nvirt;
    const i64 nn = static_cast<i64>(naux) * naux;
    ArenaScope sc(dev.arena());
    T* w = dev.arena().alloc<T>(static_cast<i64>(naux) * nov);
    T* prod = single ? dev.arena().alloc<T>(nn) : nullptr;
    double* pi = dev.arena().alloc<double>(nn);
    const bool batch_host = use_host_syevd(dev, naux) && (end - first > 1);
    double* q = batch_host ? nullptr : dev.arena().alloc<double>(naux);
    const int max_hbatch =
        batch_host ? std::min(end - first, std::max(1, static_cast<int>((512ULL << 20) /
                                                                        std::max<std::size_t>(static_cast<std::size_t>(nn) * sizeof(double), 1))))
                   : 0;
    std::vector<PendingXringPi> pending;
    std::vector<double> h_pi_all;
    if (batch_host) {
      pending.reserve(static_cast<std::size_t>(max_hbatch));
      h_pi_all.resize(static_cast<std::size_t>(max_hbatch) * static_cast<std::size_t>(nn));
    }
    const double skip_thr = single ? 1e-8 : 1e-14;
    const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);
    for (int m = first; m < end; ++m) {
      const double tg = now_sec();
      scale_bia_t<T>(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], spin, w);
      if constexpr (single) {
        rpa_sgemm_tc(dev, 'N', 'T', naux, naux, nov, 1.0f, w, naux, w, naux, 0.0f, prod, naux);
        promote_f32_to_f64(dev, prod, pi, nn);
      } else {
        rpa_gemm(dev, 'N', 'T', naux, naux, nov, 1.0, w, naux, w, naux, 0.0, pi, naux, slices);
      }
      dev.sync();
      res.t_gemm += now_sec() - tg;
      if (batch_host) {
        const double tc0 = now_sec();
        const double pi_frob2 = frob_norm2(dev, pi, naux);
        const double pi_frob = std::sqrt(pi_frob2);
        const double w_pref = spin * (std::fabs(weight[m]) / kTwoPi);
        if (dm_slope * w_pref * pi_frob2 * pi_frob < skip_thr) {
          factors[m].freq_idx = m;
          factors[m].rank = 0;
          factors[m].dev_ptr = nullptr;
          factors[m].data.clear();
          const double trace = trace_and_add_identity(dev, pi, naux);
          const int info = dense_solver::potrf_real(dev, pi, naux);
          LDFT_REQUIRE(info == 0, "gto_rpa: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
          res.ec_drpa += (weight[m] / kTwoPi) * (logdet_from_cholesky(dev, pi, naux) - trace);
          res.t_chol += now_sec() - tc0;
        } else {
          const int slot = static_cast<int>(pending.size());
          dev.download(h_pi_all.data() + static_cast<i64>(slot) * nn, pi,
                       static_cast<std::size_t>(nn) * sizeof(double));
          pending.push_back({m, weight[m], pi_frob});
          res.t_chol += now_sec() - tc0;
          if (static_cast<int>(pending.size()) == max_hbatch) {
            flush_xring_host_batch<T>(dev, naux, spin, xring_kind, pending, h_pi_all, factors, res.ec_drpa, res.t_chol,
                                      dev_pool);
          }
        }
      } else {
        extract_xring_factor<T>(dev, pi, q, naux, m, weight[m], spin, xring_kind, res.ec_drpa, res.t_chol, factors[m],
                                dev_pool);
      }
    }
    if (batch_host && !pending.empty()) {
      flush_xring_host_batch<T>(dev, naux, spin, xring_kind, pending, h_pi_all, factors, res.ec_drpa, res.t_chol,
                                dev_pool);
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
    constexpr bool single = std::is_same_v<T, float>;
    const int size = dist ? dist->size : 1;
    std::vector<LowRankFactor<T>> factors(nodes);
    if (size == 1) {
      const double t = now_sec();
      // Keep extracted L_m factors resident in a stack-scoped arena pool on single-GPU runs (zero H2D/D2H syncs).
      ArenaScope pool_sc(root.arena());
      DeviceFactorPool<T> dpool{};
      const i64 nov = static_cast<i64>(nocc) * nvirt;
      const i64 nn = static_cast<i64>(naux) * naux;
      const std::size_t stage1_min = static_cast<std::size_t>(naux) * static_cast<std::size_t>(nov) * sizeof(T) +
                                     (single ? static_cast<std::size_t>(nn) * sizeof(float) : 0ULL) +
                                     static_cast<std::size_t>(3LL * nn + naux) * sizeof(double) +
                                     (single ? (128ULL << 20) : (256ULL << 20));
      const std::size_t rem_now = root.arena().capacity() - root.arena().used();
      if (rem_now > stage1_min + (64ULL << 20)) {
        const std::size_t max_pool =
            static_cast<std::size_t>(nodes) * static_cast<std::size_t>(nn) * sizeof(T);
        const std::size_t pool_bytes =
            std::min({max_pool, (rem_now - stage1_min) / 4, static_cast<std::size_t>(512ULL << 20)});
        const i64 cap_cols =
            static_cast<i64>(pool_bytes / std::max<std::size_t>(static_cast<std::size_t>(naux) * sizeof(T), 1));
        if (cap_cols > 0) {
          dpool.base = root.arena().alloc<T>(cap_cols * naux);
          dpool.naux = naux;
          dpool.cap_cols = cap_cols;
        }
      }
      integrate_xring_factors<T>(root, bia, eo, ev, 0, nodes, xring_kind, factors, res, dpool.base ? &dpool : nullptr);
      fused_xring_mp2_channel_in_core<T>(root, bia, eo, ev, naux, nocc, nvirt, omega, weight, nodes, spin, do_mp2,
                                         do_mp2, reg, slices, factors, res.ec_os_mp2, res.ec_ss_mp2, res.ec_xring,
                                         res.t_xring, 0, 1);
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
                                         weight, nodes, spin, do_mp2, do_mp2, reg, slices, factors, out.ec_os_mp2,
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
      // Out-of-core FP32 chunked canonical MP2 (stays FP32 with jb > 1 batching and HostBovCache).
      HostBovCache<float> cache(df, dev, d_co, d_cv, nocc, nvirt);
      canonical_mp2_chunked<float>(cache, dev, d_eo, d_ev, naux, nocc, nvirt, eff_reg, ozaki_slices, res, true, true);
      return finish();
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

    // Out-of-core FP64 chunked canonical MP2 (jb > 1 batching and HostBovCache).
    HostBovCache<double> cache(df, dev, d_co, d_cv, nocc, nvirt);
    canonical_mp2_chunked<double>(cache, dev, d_eo, d_ev, naux, nocc, nvirt, eff_reg, ozaki_slices, res, true, true);
    return finish();
  }

  // Templated occupied-chunked fallback for giant molecules (preserves FP32 when use_f32, shares HostBovCache).
  auto run_rks_chunked = [&](auto type_tag) {
    using T = decltype(type_tag);
    constexpr bool single = std::is_same_v<T, float>;
    HostBovCache<T> cache(df, dev, d_co, d_cv, nocc, nvirt);

    const std::size_t reserve = single ? (128ULL << 20) : (256ULL << 20);
    const std::size_t prod_bytes = single ? (static_cast<std::size_t>(nnaux) * sizeof(float)) : 0ULL;
    const std::size_t usable = avail > (reserve + prod_bytes) ? (avail - reserve - prod_bytes) : (avail / 2);
    const std::size_t pi_bytes = static_cast<std::size_t>(nnaux) * sizeof(double);
    const std::size_t per_occ = static_cast<std::size_t>(2LL * naux * nvirt) * sizeof(T);
    const int mb = std::min(nomega_rpa, std::max(1, static_cast<int>((usable / 2) / std::max<std::size_t>(pi_bytes, 1))));
    const std::size_t rem =
        usable > static_cast<std::size_t>(mb) * pi_bytes ? usable - static_cast<std::size_t>(mb) * pi_bytes : per_occ;
    const int ib = std::min(nocc, std::max(1, static_cast<int>(rem / std::max<std::size_t>(per_occ, 1))));

    std::vector<LowRankFactor<T>> factors(need_xring ? nomega_rpa : 0);
    {
      ArenaScope csc(ar);
      double* d_pi_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
      T* d_bia = ar.alloc<T>(static_cast<i64>(naux) * ib * nvirt);
      T* d_w = ar.alloc<T>(static_cast<i64>(naux) * ib * nvirt);
      T* d_prod = single ? ar.alloc<T>(nnaux) : nullptr;
      double* d_q = need_xring ? ar.alloc<double>(naux) : nullptr;

      for (int m0 = 0; m0 < nomega_rpa; m0 += mb) {
        const int mc = std::min(mb, nomega_rpa - m0);
        dev.zero(d_pi_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
        for (int i0 = 0; i0 < nocc; i0 += ib) {
          const int ic = std::min(ib, nocc - i0);
          const int nov_c = ic * nvirt;
          cache.load_range(i0, ic, d_bia, res.t_bia);

          const double tg = now_sec();
          for (int k = 0; k < mc; ++k) {
            if (xring_mode == 4)
              scale_bia_laplace_t<T>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], d_w);
            else
              scale_bia_t<T>(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], response, d_w);
            double* pi_k = d_pi_batch + static_cast<i64>(k) * nnaux;
            if constexpr (single) {
              rpa_sgemm_tc(dev, 'N', 'T', naux, naux, nov_c, 1.0f, d_w, naux, d_w, naux, 0.0f, d_prod, naux);
              add_f32_to_f64(dev, d_prod, pi_k, nnaux);
            } else {
              rpa_gemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_w, naux, d_w, naux, 1.0, pi_k, naux, ozaki_slices);
            }
          }
          dev.sync();
          res.t_gemm += now_sec() - tg;
        }
        if (need_xring && use_host_syevd(dev, naux) && mc > 1) {
          const double skip_thr = single ? 1e-8 : 1e-14;
          const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);
          const int max_hbatch = std::min(
              mc, std::max(1, static_cast<int>((512ULL << 20) /
                                               std::max<std::size_t>(static_cast<std::size_t>(nnaux) * sizeof(double), 1))));
          std::vector<PendingXringPi> pending;
          pending.reserve(static_cast<std::size_t>(max_hbatch));
          std::vector<double> h_pi_all(static_cast<std::size_t>(max_hbatch) * static_cast<std::size_t>(nnaux));
          for (int k = 0; k < mc; ++k) {
            double* pi_k = d_pi_batch + static_cast<i64>(k) * nnaux;
            const double tc0 = now_sec();
            const double pi_frob2 = frob_norm2(dev, pi_k, naux);
            const double pi_frob = std::sqrt(pi_frob2);
            const double w_pref = spin_factor * (std::fabs(weights[m0 + k]) / kTwoPi);
            if (dm_slope * w_pref * pi_frob2 * pi_frob < skip_thr) {
              factors[m0 + k].freq_idx = m0 + k;
              factors[m0 + k].rank = 0;
              factors[m0 + k].dev_ptr = nullptr;
              factors[m0 + k].data.clear();
              const double trace = trace_and_add_identity(dev, pi_k, naux);
              const int info = dense_solver::potrf_real(dev, pi_k, naux);
              LDFT_REQUIRE(info == 0, "gto_rpa: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
              res.ec_drpa += (weights[m0 + k] / kTwoPi) * (logdet_from_cholesky(dev, pi_k, naux) - trace);
              res.t_chol += now_sec() - tc0;
            } else {
              const int slot = static_cast<int>(pending.size());
              dev.download(h_pi_all.data() + static_cast<i64>(slot) * nnaux, pi_k,
                           static_cast<std::size_t>(nnaux) * sizeof(double));
              pending.push_back({m0 + k, weights[m0 + k], pi_frob});
              res.t_chol += now_sec() - tc0;
              if (static_cast<int>(pending.size()) == max_hbatch) {
                flush_xring_host_batch<T>(dev, naux, spin_factor, xring_kind, pending, h_pi_all, factors, res.ec_drpa,
                                          res.t_chol, nullptr);
              }
            }
          }
          if (!pending.empty()) {
            flush_xring_host_batch<T>(dev, naux, spin_factor, xring_kind, pending, h_pi_all, factors, res.ec_drpa,
                                      res.t_chol, nullptr);
          }
        } else {
          for (int k = 0; k < mc; ++k) {
            double* pi_k = d_pi_batch + static_cast<i64>(k) * nnaux;
            if (need_xring)
              extract_xring_factor<T>(dev, pi_k, d_q, naux, m0 + k, weights[m0 + k], spin_factor, xring_kind,
                                      res.ec_drpa, res.t_chol, factors[m0 + k]);
            else
              calc.accumulate(dev, pi_k, m0 + k, res);
          }
        }
      }
    }
    if (need_xring) {
      const bool do_mp2 = fused_xring_mp2 && (spin_factor >= 1.5);
      xring_mp2_channel_chunked<T>(cache, dev, d_eo, d_ev, naux, nocc, nvirt, omegas, weights, nomega_rpa, spin_factor,
                                   do_mp2, do_mp2, eff_reg, ozaki_slices, factors, res.ec_os_mp2, res.ec_ss_mp2,
                                   res.ec_xring, res.t_bia, res.t_xring);
    } else if (fused_rpa_mp2 && spin_factor >= 1.5) {
      RpaResult mp2{};
      canonical_mp2_chunked<T>(cache, dev, d_eo, d_ev, naux, nocc, nvirt, eff_reg, ozaki_slices, mp2, true, true);
      res.ec_os_mp2 = mp2.ec_os_mp2;
      res.ec_ss_mp2 = mp2.ec_ss_mp2;
      res.ec_xring = mp2.ec_ss_mp2;
      res.t_bia += mp2.t_bia;
      res.t_gemm += mp2.t_gemm;
    }
  };

  // In-core FP32 path (all modes 0..4, 8, 9, 10), falling back to FP32 chunked instead of silently dropping to FP64.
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
    run_rks_chunked(float{});
    return finish();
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

  run_rks_chunked(double{});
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
                            auto* dev_pool_ptr, RpaResult& out) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(d_ba)>>;
    constexpr bool single = std::is_same_v<T, float>;
    if (first >= end) return;
    ArenaScope rsc(d.arena());
    T* d_w = d.arena().alloc<T>(static_cast<i64>(naux) * max_nov);
    T* d_prod = single ? d.arena().alloc<T>(nnaux) : nullptr;
    double* d_pi = d.arena().alloc<double>(nnaux);
    const bool batch_host = extract_xring && use_host_syevd(d, naux) && (end - first > 1);
    double* d_q = (extract_xring && !batch_host) ? d.arena().alloc<double>(naux) : nullptr;
    const int max_hbatch =
        batch_host ? std::min(end - first, std::max(1, static_cast<int>((512ULL << 20) /
                                                                        std::max<std::size_t>(static_cast<std::size_t>(nnaux) * sizeof(double), 1))))
                   : 0;
    std::vector<PendingXringPi> pending;
    std::vector<double> h_pi_all;
    if (batch_host) {
      pending.reserve(static_cast<std::size_t>(max_hbatch));
      h_pi_all.resize(static_cast<std::size_t>(max_hbatch) * static_cast<std::size_t>(nnaux));
    }
    const double skip_thr = single ? 1e-8 : 1e-14;
    const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);
    for (int m = first; m < end; ++m) {
      d.zero(d_pi, static_cast<std::size_t>(nnaux) * sizeof(double));
      const double tg = now_sec();
      if (d_ba && nova > 0) {
        scale_bia_t<T>(d, d_ba, eoa, eva, naux, nocca, nvirta, omegas[m], 1.0, d_w);
        if constexpr (single) {
          rpa_sgemm_tc(d, 'N', 'T', naux, naux, static_cast<int>(nova), 1.0f, d_w, naux, d_w, naux, 0.0f, d_prod, naux);
          add_f32_to_f64(d, d_prod, d_pi, nnaux);
        } else {
          rpa_gemm(d, 'N', 'T', naux, naux, static_cast<int>(nova), 1.0, d_w, naux, d_w, naux, 1.0, d_pi, naux,
                   ozaki_slices);
        }
      }
      if (d_bb && novb > 0) {
        scale_bia_t<T>(d, d_bb, eob, evb, naux, noccb, nvirtb, omegas[m], 1.0, d_w);
        if constexpr (single) {
          rpa_sgemm_tc(d, 'N', 'T', naux, naux, static_cast<int>(novb), 1.0f, d_w, naux, d_w, naux, 0.0f, d_prod, naux);
          add_f32_to_f64(d, d_prod, d_pi, nnaux);
        } else {
          rpa_gemm(d, 'N', 'T', naux, naux, static_cast<int>(novb), 1.0, d_w, naux, d_w, naux, 1.0, d_pi, naux,
                   ozaki_slices);
        }
      }
      d.sync();
      out.t_gemm += now_sec() - tg;

      if (extract_xring) {
        if (batch_host) {
          const double tc0 = now_sec();
          const double pi_frob2 = frob_norm2(d, d_pi, naux);
          const double pi_frob = std::sqrt(pi_frob2);
          const double w_pref = 2.0 * (std::fabs(weights[m]) / kTwoPi);
          if (dm_slope * w_pref * pi_frob2 * pi_frob < skip_thr) {
            (*factors_ptr)[m].freq_idx = m;
            (*factors_ptr)[m].rank = 0;
            (*factors_ptr)[m].dev_ptr = nullptr;
            (*factors_ptr)[m].data.clear();
            const double trace = trace_and_add_identity(d, d_pi, naux);
            const int info = dense_solver::potrf_real(d, d_pi, naux);
            LDFT_REQUIRE(info == 0, "gto_rpa_uks: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
            out.ec_drpa += (weights[m] / kTwoPi) * (logdet_from_cholesky(d, d_pi, naux) - trace);
            out.t_chol += now_sec() - tc0;
          } else {
            const int slot = static_cast<int>(pending.size());
            d.download(h_pi_all.data() + static_cast<i64>(slot) * nnaux, d_pi,
                       static_cast<std::size_t>(nnaux) * sizeof(double));
            pending.push_back({m, weights[m], pi_frob});
            out.t_chol += now_sec() - tc0;
            if (static_cast<int>(pending.size()) == max_hbatch) {
              flush_xring_host_batch<T>(d, naux, 2.0, xring_kind, pending, h_pi_all, *factors_ptr, out.ec_drpa,
                                        out.t_chol, dev_pool_ptr);
            }
          }
        } else {
          // Use conservative 2.0 upper-bound spin factor for threshold check (sum of alpha + beta channels).
          extract_xring_factor<T>(d, d_pi, d_q, naux, m, weights[m], 2.0, xring_kind, out.ec_drpa, out.t_chol,
                                  (*factors_ptr)[m], dev_pool_ptr);
        }
      } else {
        const double tc = now_sec();
        const double trace = trace_and_add_identity(d, d_pi, naux);
        const int info = dense_solver::potrf_real(d, d_pi, naux);
        LDFT_REQUIRE(info == 0, "gto_rpa_uks: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
        out.ec_drpa += (weights[m] / kTwoPi) * (logdet_from_cholesky(d, d_pi, naux) - trace);
        out.t_chol += now_sec() - tc;
      }
    }
    if (batch_host && !pending.empty()) {
      flush_xring_host_batch<T>(d, naux, 2.0, xring_kind, pending, h_pi_all, *factors_ptr, out.ec_drpa, out.t_chol,
                                dev_pool_ptr);
    }
  };

  // Unified in-core executor for ALL UKS modes (0, 1, 2, 7, 8, 9, 10) on 1 or dist->size GPUs.
  auto run_uks_in_core = [&](auto* d_ba, auto* d_bb, std::size_t worker_ws, std::size_t resv) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(d_ba)>>;
    constexpr bool single = std::is_same_v<T, float>;
    const int size = dist ? dist->size : 1;

    auto run_mp2_on_rank = [&](Device& d, const T* ba_r, const T* bb_r, const double* eoa_r, const double* eva_r,
                               const double* eob_r, const double* evb_r, int r, int nrank, RpaResult& out) {
      const std::size_t rem = d.arena().capacity() - d.arena().used();
      const std::size_t budget = rem > resv ? rem - resv : static_cast<std::size_t>(max_nv2) * sizeof(T);
      if (nocca >= 2 && nvirta > 0 && ba_r) {
        RpaResult ta{};
        // Same-spin alpha-alpha only: skip unused OS sum and diagonal (i == j) GEMMs.
        canonical_mp2_in_core<T>(d, ba_r, eoa_r, eva_r, naux, nocca, nvirta, eff_reg, ozaki_slices, budget, ta, r,
                                 nrank, /*do_os=*/false, /*do_ss=*/true);
        out.ec_ss_mp2 += 0.5 * ta.ec_ss_mp2;
        out.t_gemm += ta.t_gemm;
      }
      if (noccb >= 2 && nvirtb > 0 && bb_r) {
        RpaResult tb{};
        // Same-spin beta-beta only: skip unused OS sum and diagonal (i == j) GEMMs.
        canonical_mp2_in_core<T>(d, bb_r, eob_r, evb_r, naux, noccb, nvirtb, eff_reg, ozaki_slices, budget, tb, r,
                                 nrank, /*do_os=*/false, /*do_ss=*/true);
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
                                             1.0, /*do_os=*/false, do_ss_a, eff_reg, ozaki_slices, factors, dummy_os,
                                             ss_a, out.ec_xring, out.t_xring, r, nrank);
          out.ec_ss_mp2 += 0.5 * ss_a;
        }
        if (bb_r && noccb > 0 && nvirtb > 0) {
          double dummy_os = 0.0, ss_b = 0.0;
          const bool do_ss_b = fused_xring_mp2 && (noccb >= 2);
          fused_xring_mp2_channel_in_core<T>(d, bb_r, eob_r, evb_r, naux, noccb, nvirtb, omegas, weights, nomega_rpa,
                                             1.0, /*do_os=*/false, do_ss_b, eff_reg, ozaki_slices, factors, dummy_os,
                                             ss_b, out.ec_xring, out.t_xring, r, nrank);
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
        // Keep extracted L_m factors resident on device across Stage 1 -> Stage 2 (alpha + beta reuse!).
        ArenaScope pool_sc(dev.arena());
        DeviceFactorPool<T> dpool{};
        const std::size_t stage1_min = static_cast<std::size_t>(naux) * static_cast<std::size_t>(max_nov) * sizeof(T) +
                                       (single ? static_cast<std::size_t>(nnaux) * sizeof(float) : 0ULL) +
                                       static_cast<std::size_t>(3LL * nnaux + naux) * sizeof(double) +
                                       (single ? (128ULL << 20) : (256ULL << 20));
        const std::size_t rem_now = dev.arena().capacity() - dev.arena().used();
        if (rem_now > stage1_min + (64ULL << 20)) {
          const std::size_t max_pool =
              static_cast<std::size_t>(nomega_rpa) * static_cast<std::size_t>(nnaux) * sizeof(T);
          const std::size_t pool_bytes =
              std::min({max_pool, (rem_now - stage1_min) / 4, static_cast<std::size_t>(512ULL << 20)});
          const i64 cap_cols =
              static_cast<i64>(pool_bytes / std::max<std::size_t>(static_cast<std::size_t>(naux) * sizeof(T), 1));
          if (cap_cols > 0) {
            dpool.base = dev.arena().alloc<T>(cap_cols * naux);
            dpool.naux = naux;
            dpool.cap_cols = cap_cols;
          }
        }
        uks_freq_slice(d_ba, d_bb, dev, d_eoa, d_eva, d_eob, d_evb, 0, nomega_rpa, true, &factors,
                       dpool.base ? &dpool : nullptr, res);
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
        DeviceFactorPool<T>* no_pool = nullptr;
        uks_freq_slice(pool.ba[r], pool.bb[r], pool.dev(r), pool.eoa[r], pool.eva[r], pool.eob[r], pool.evb[r], first,
                       end, true, &factors, no_pool, r == 0 ? res : partial[r]);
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
        DeviceFactorPool<T>* no_pool = nullptr;
        uks_freq_slice(ba_r, bb_r, d, eoa_r, eva_r, eob_r, evb_r, first, end, false, no_fac, no_pool, out);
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

  // Templated occupied-chunked UKS fallback for all modes (preserves FP32 when use_f32 and shares HostBovCache).
  auto run_uks_chunked = [&](auto type_tag) {
    using T = decltype(type_tag);
    HostBovCache<T> cache_a(df, dev, d_coa, d_cva, nocca, nvirta);
    HostBovCache<T> cache_b(df, dev, d_cob, d_cvb, noccb, nvirtb);

    if (canonical_mp2) {
      if (nocca >= 2 && nvirta > 0) {
        RpaResult ta{};
        canonical_mp2_chunked<T>(cache_a, dev, d_eoa, d_eva, naux, nocca, nvirta, eff_reg, ozaki_slices, ta,
                                 /*do_os=*/false, /*do_ss=*/true);
        res.ec_ss_mp2 += 0.5 * ta.ec_ss_mp2;
        res.t_bia += ta.t_bia;
        res.t_gemm += ta.t_gemm;
      }
      if (noccb >= 2 && nvirtb > 0) {
        RpaResult tb{};
        canonical_mp2_chunked<T>(cache_b, dev, d_eob, d_evb, naux, noccb, nvirtb, eff_reg, ozaki_slices, tb,
                                 /*do_os=*/false, /*do_ss=*/true);
        res.ec_ss_mp2 += 0.5 * tb.ec_ss_mp2;
        res.t_bia += tb.t_bia;
        res.t_gemm += tb.t_gemm;
      }
      if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
        RpaResult tab{};
        canonical_mp2_os_ab_chunked<T>(cache_a, cache_b, dev, d_eoa, d_eva, d_eob, d_evb, naux, nocca, nvirta, noccb,
                                       nvirtb, eff_reg, ozaki_slices, tab);
        res.ec_os_mp2 = tab.ec_os_mp2;
        res.t_bia += tab.t_bia;
        res.t_gemm += tab.t_gemm;
      }
      res.ec_drpa = res.ec_os_mp2;
      res.ec_xring = res.ec_ss_mp2;
      return;
    }

    // Occupied-chunked frequency loop for modes 0, 1, 2, 8, 9, 10.
    const std::size_t avail_chk = ar.capacity() - ar.used();
    const std::size_t pi_bytes = static_cast<std::size_t>(nnaux) * sizeof(double);
    const std::size_t pi_budget = std::max(pi_bytes, avail_chk / 3);
    const int mb = std::min(nomega_rpa, std::max(1, static_cast<int>(pi_budget / std::max<std::size_t>(pi_bytes, 1))));
    std::vector<LowRankFactor<T>> factors(need_xring ? nomega_rpa : 0);
    {
      ArenaScope csc(ar);
      double* d_pi_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
      double* d_q = need_xring ? ar.alloc<double>(naux) : nullptr;
      for (int m0 = 0; m0 < nomega_rpa; m0 += mb) {
        const int mc = std::min(mb, nomega_rpa - m0);
        dev.zero(d_pi_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
        accumulate_spin_pi_uks_t<T>(cache_a, dev, naux, nocca, nvirta, d_eoa, d_eva, omegas, m0, mc, d_pi_batch,
                                    ozaki_slices, res);
        accumulate_spin_pi_uks_t<T>(cache_b, dev, naux, noccb, nvirtb, d_eob, d_evb, omegas, m0, mc, d_pi_batch,
                                    ozaki_slices, res);
        if (need_xring && use_host_syevd(dev, naux) && mc > 1) {
          constexpr bool single = std::is_same_v<T, float>;
          const double skip_thr = single ? 1e-8 : 1e-14;
          const double dm_slope = (xring_kind == 1) ? (1.0 / 3.0) : (2.0 / 3.0);
          const int max_hbatch = std::min(
              mc, std::max(1, static_cast<int>((512ULL << 20) /
                                               std::max<std::size_t>(static_cast<std::size_t>(nnaux) * sizeof(double), 1))));
          std::vector<PendingXringPi> pending;
          pending.reserve(static_cast<std::size_t>(max_hbatch));
          std::vector<double> h_pi_all(static_cast<std::size_t>(max_hbatch) * static_cast<std::size_t>(nnaux));
          for (int k = 0; k < mc; ++k) {
            double* pi = d_pi_batch + static_cast<i64>(k) * nnaux;
            const double tc0 = now_sec();
            const double pi_frob2 = frob_norm2(dev, pi, naux);
            const double pi_frob = std::sqrt(pi_frob2);
            const double w_pref = 2.0 * (std::fabs(weights[m0 + k]) / kTwoPi);
            if (dm_slope * w_pref * pi_frob2 * pi_frob < skip_thr) {
              factors[m0 + k].freq_idx = m0 + k;
              factors[m0 + k].rank = 0;
              factors[m0 + k].dev_ptr = nullptr;
              factors[m0 + k].data.clear();
              const double trace = trace_and_add_identity(dev, pi, naux);
              const int info = dense_solver::potrf_real(dev, pi, naux);
              LDFT_REQUIRE(info == 0, "gto_rpa_uks: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
              res.ec_drpa += (weights[m0 + k] / kTwoPi) * (logdet_from_cholesky(dev, pi, naux) - trace);
              res.t_chol += now_sec() - tc0;
            } else {
              const int slot = static_cast<int>(pending.size());
              dev.download(h_pi_all.data() + static_cast<i64>(slot) * nnaux, pi,
                           static_cast<std::size_t>(nnaux) * sizeof(double));
              pending.push_back({m0 + k, weights[m0 + k], pi_frob});
              res.t_chol += now_sec() - tc0;
              if (static_cast<int>(pending.size()) == max_hbatch) {
                flush_xring_host_batch<T>(dev, naux, 2.0, xring_kind, pending, h_pi_all, factors, res.ec_drpa,
                                          res.t_chol, nullptr);
              }
            }
          }
          if (!pending.empty()) {
            flush_xring_host_batch<T>(dev, naux, 2.0, xring_kind, pending, h_pi_all, factors, res.ec_drpa,
                                      res.t_chol, nullptr);
          }
        } else {
          for (int k = 0; k < mc; ++k) {
            double* pi = d_pi_batch + static_cast<i64>(k) * nnaux;
            if (need_xring) {
              extract_xring_factor<T>(dev, pi, d_q, naux, m0 + k, weights[m0 + k], 2.0, xring_kind, res.ec_drpa,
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
    }
    if (need_xring) {
      if (nocca > 0 && nvirta > 0) {
        double dummy_os = 0.0, ss_a = 0.0;
        xring_mp2_channel_chunked<T>(cache_a, dev, d_eoa, d_eva, naux, nocca, nvirta, omegas, weights, nomega_rpa, 1.0,
                                     /*do_os=*/false, fused_xring_mp2 && (nocca >= 2), eff_reg, ozaki_slices, factors,
                                     dummy_os, ss_a, res.ec_xring, res.t_bia, res.t_xring);
        res.ec_ss_mp2 += 0.5 * ss_a;
      }
      if (noccb > 0 && nvirtb > 0) {
        double dummy_os = 0.0, ss_b = 0.0;
        xring_mp2_channel_chunked<T>(cache_b, dev, d_eob, d_evb, naux, noccb, nvirtb, omegas, weights, nomega_rpa, 1.0,
                                     /*do_os=*/false, fused_xring_mp2 && (noccb >= 2), eff_reg, ozaki_slices, factors,
                                     dummy_os, ss_b, res.ec_xring, res.t_bia, res.t_xring);
        res.ec_ss_mp2 += 0.5 * ss_b;
      }
      if (fused_xring_mp2 && nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
        RpaResult tab{};
        canonical_mp2_os_ab_chunked<T>(cache_a, cache_b, dev, d_eoa, d_eva, d_eob, d_evb, naux, nocca, nvirta, noccb,
                                       nvirtb, eff_reg, ozaki_slices, tab);
        res.ec_os_mp2 = tab.ec_os_mp2;
        res.t_bia += tab.t_bia;
        res.t_gemm += tab.t_gemm;
      }
    } else if (fused_rpa_mp2) {
      if (nocca >= 2 && nvirta > 0) {
        RpaResult ta{};
        canonical_mp2_chunked<T>(cache_a, dev, d_eoa, d_eva, naux, nocca, nvirta, eff_reg, ozaki_slices, ta,
                                 /*do_os=*/false, /*do_ss=*/true);
        res.ec_ss_mp2 += 0.5 * ta.ec_ss_mp2;
        res.t_bia += ta.t_bia;
        res.t_gemm += ta.t_gemm;
      }
      if (noccb >= 2 && nvirtb > 0) {
        RpaResult tb{};
        canonical_mp2_chunked<T>(cache_b, dev, d_eob, d_evb, naux, noccb, nvirtb, eff_reg, ozaki_slices, tb,
                                 /*do_os=*/false, /*do_ss=*/true);
        res.ec_ss_mp2 += 0.5 * tb.ec_ss_mp2;
        res.t_bia += tb.t_bia;
        res.t_gemm += tb.t_gemm;
      }
      if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
        RpaResult tab{};
        canonical_mp2_os_ab_chunked<T>(cache_a, cache_b, dev, d_eoa, d_eva, d_eob, d_evb, naux, nocca, nvirta, noccb,
                                       nvirtb, eff_reg, ozaki_slices, tab);
        res.ec_os_mp2 = tab.ec_os_mp2;
        res.t_bia += tab.t_bia;
        res.t_gemm += tab.t_gemm;
      }
      res.ec_xring = res.ec_ss_mp2;
    }
  };

  // Try in-core FP32 (falling back to FP32 chunked), else in-core FP64 (falling back to FP64 chunked).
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
    run_uks_chunked(float{});
    return res;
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

  run_uks_chunked(double{});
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
