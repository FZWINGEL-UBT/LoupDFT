// Layer 3 (operators): GPU Sylvester RI-dRPA, AC-SOSEX, and AXK correlation (gto_rpa.hpp).
#include "operators/gto_rpa.hpp"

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

double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Scale columns of B_{P,ia} (naux x (nocc * nvirt), column-major) by sqrt(spin_factor * 2 * d_ia / (d_ia^2 + w^2)).
void scale_bia(Device& dev, const double* bia, const double* eo, const double* ev, int naux, int nocc, int nvirt,
               double omega, double spin_factor, double* wout) {
  const double w2 = omega * omega;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const double fac = (d > 1e-14) ? sqrt(spin_factor * 2.0 * d / (d * d + w2)) : 0.0;
    wout[idx] = bia[idx] * fac;
  });
}

// Each column gets exp(-tau*d_ia/2); X = W W^T contains exp(-tau*d_ia).
void scale_bia_laplace(Device& dev, const double* bia, const double* eo, const double* ev, int naux, int nocc,
                       int nvirt, double tau, double* wout) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const double fac = (d > 1e-14) ? exp(-0.5 * tau * d) : 0.0;
    wout[idx] = bia[idx] * fac;
  });
}

// FP32 scaling helpers for opt-in SGEMM correlation; scale factors are evaluated in double.
void scale_bia_f32(Device& dev, const float* bia, const double* eo, const double* ev, int naux, int nocc, int nvirt,
                   double omega, double spin_factor, float* wout) {
  const double w2 = omega * omega;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const float fac = (d > 1e-14) ? static_cast<float>(sqrt(spin_factor * 2.0 * d / (d * d + w2))) : 0.0f;
    wout[idx] = bia[idx] * fac;
  });
}

void scale_bia_laplace_f32(Device& dev, const float* bia, const double* eo, const double* ev, int naux, int nocc,
                           int nvirt, double tau, float* wout) {
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  const i64 tot = static_cast<i64>(naux) * nov;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 col = idx / naux;
    const int i = static_cast<int>(col / nvirt);
    const int a = static_cast<int>(col % nvirt);
    const double d = ev[a] - eo[i];
    const float fac = (d > 1e-14) ? static_cast<float>(exp(-0.5 * tau * d)) : 0.0f;
    wout[idx] = bia[idx] * fac;
  });
}

void promote_f32_to_f64(Device& dev, const float* src, double* dst, i64 n) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] = static_cast<double>(src[i]); });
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

// From eigenvalues q[0..naux-1] of Pi, compute sum (log1p(q) - q) and scale columns of U by sqrt(m(q))
// where mode 1 = AC-SOSEX: m(q) = (q - log1p(q)) / q^2, mode 2 = AXK: m(q) = (log1p(q) - q / (1 + q)) / q^2.
double eig_drpa_and_scale(Device& dev, const double* u, const double* q, int naux, int xring_mode, double* uscaled) {
  const auto s = reduce_sum<1>(dev, naux, [=] __device__(i64 p, double* acc) {
    const double qp = q[p] > 0.0 ? q[p] : 0.0;
    acc[0] += (qp < 1e-6) ? (-0.5 * qp * qp + (qp * qp * qp) / 3.0) : (log1p(qp) - qp);
  });
  const i64 tot = static_cast<i64>(naux) * naux;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const int col = static_cast<int>(idx / naux);
    const double qp = q[col] > 0.0 ? q[col] : 0.0;
    double mq = 0.0;
    if (xring_mode == 1) {
      // AC-SOSEX: int_0^1 lambda / (1 + lambda q) dlambda = (q - ln(1 + q)) / q^2
      if (qp < 1e-4)
        mq = 0.5 - qp / 3.0 + qp * qp * 0.25 - qp * qp * qp * 0.2;
      else
        mq = (qp - log1p(qp)) / (qp * qp);
    } else {
      // AXK (Bates & Furche, JCP 139, 171103 (2013)): int_0^1 lambda / (1 + lambda q)^2 dlambda
      // = (ln(1 + q) - q / (1 + q)) / q^2
      if (qp < 1e-4)
        mq = 0.5 - (2.0 / 3.0) * qp + 0.75 * qp * qp - 0.8 * qp * qp * qp;
      else
        mq = (log1p(qp) - qp / (1.0 + qp)) / (qp * qp);
    }
    uscaled[idx] = u[idx] * sqrt(mq > 0.0 ? mq : 0.0);
  });
  return s[0];
}

// Exchange-ring contraction for pair (i, j):
// sum_{a,b} d_{ia}(w) * d_{jb}(w) * A_ij(b, a) * W_ij(a, b)
// where A_ij = B_i^T B_j (row b, col a), W_ij = Bbar_i^T Bbar_j (row a, col b).
double contract_xring_pair(Device& dev, const double* aij, const double* wij, const double* eo, const double* ev,
                           int i, int j, int nvirt, double omega) {
  const double w2 = omega * omega;
  const i64 nv = nvirt;
  const auto s = reduce_sum<1>(dev, nv * nv, [=] __device__(i64 idx, double* acc) {
    const int a = static_cast<int>(idx % nv);
    const int b = static_cast<int>(idx / nv);
    const double dia = ev[a] - eo[i];
    const double djb = ev[b] - eo[j];
    if (dia <= 1e-14 || djb <= 1e-14) return;
    const double fa = (2.0 * dia) / (dia * dia + w2);
    const double fb = (2.0 * djb) / (djb * djb + w2);
    // wij[a + nv * b] = [B^T M B]_{ia, jb}; aij[b + nv * a] = (ib | ja)
    acc[0] += fa * fb * aij[b + nv * a] * wij[a + nv * b];
  });
  return s[0];
}

// Asynchronous GPU block-reduction kernels accumulating exact canonical OS/SS RI-MP2 into d_acc
// without per-(i,j0) host synchronization stalls (eliminates 2 * nocc pipeline flushes per call).
template <class T>
__global__ void mp2_os_ss_accum_kernel(const T* __restrict__ achunk, const double* __restrict__ eo,
                                       const double* __restrict__ ev, int i, int j0, int jb, int nvirt,
                                       double kappa, double* __restrict__ d_acc) {
  __shared__ double sh0[128];
  __shared__ double sh1[128];
  const i64 nv = nvirt;
  const i64 nv2 = nv * nv;
  const i64 tot = static_cast<i64>(jb) * nv2;
  double a0 = 0.0, a1 = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nv2);
    const i64 rem = idx - static_cast<i64>(k) * nv2;
    const int a = static_cast<int>(rem % nv);
    const int b = static_cast<int>(rem / nv);
    const int j = j0 + k;
    const double d = (ev[a] - eo[i]) + (ev[b] - eo[j]);
    if (d <= 1e-14) continue;
    double reg = 1.0 / d;
    if (kappa > 0.0) {
      const double em = -expm1(-kappa * d);
      reg = (em * em) / d;
    }
    const double a_ab = static_cast<double>(achunk[idx]);
    const double mult = (j == i) ? 1.0 : 2.0;
    a0 -= mult * reg * a_ab * a_ab;
    if (j != i) {
      const double a_ba = static_cast<double>(achunk[static_cast<i64>(k) * nv2 + static_cast<i64>(a) * nv + b]);
      a1 -= mult * reg * a_ab * (a_ab - a_ba);
    }
  }
  sh0[threadIdx.x] = a0;
  sh1[threadIdx.x] = a1;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh0[threadIdx.x] += sh0[threadIdx.x + s];
      sh1[threadIdx.x] += sh1[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(&d_acc[0], sh0[0]);
    atomicAdd(&d_acc[1], sh1[0]);
  }
}

template <class T>
__global__ void mp2_os_ab_accum_kernel(const T* __restrict__ achunk, const double* __restrict__ eo_a,
                                       const double* __restrict__ ev_a, const double* __restrict__ eo_b,
                                       const double* __restrict__ ev_b, int i, int j0, int jb, int nva, int nvb,
                                       double kappa, double* __restrict__ d_acc) {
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
    double reg = 1.0 / d;
    if (kappa > 0.0) {
      const double em = -expm1(-kappa * d);
      reg = (em * em) / d;
    }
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

// Exact canonical closed-shell RI-MP2 reduction over a chunk of pairs (i, j0..j0+jb-1).
// achunk stores column-major A_{i, j0+k}(a, b) = (ia | (j0+k) b) at offset k * nv^2 + b * nv + a.
// Returns {ec_os_chunk, ec_ss_chunk} accumulated in FP64 with optional Lee-Head-Gordon kappa regularizer
// (Grimme, JCP 118, 9095 (2003); Lee & Head-Gordon, JCTC 14, 5203 (2018)).
template <class T>
std::array<double, 2> reduce_mp2_os_ss_chunk(Device& dev, const T* achunk, const double* eo, const double* ev, int i,
                                             int j0, int jb, int nvirt, double kappa) {
  const i64 nv = nvirt;
  const i64 nv2 = nv * nv;
  const i64 tot = static_cast<i64>(jb) * nv2;
  return reduce_sum<2>(dev, tot, [=] __device__(i64 idx, double* acc) {
    const int k = static_cast<int>(idx / nv2);
    const i64 rem = idx - static_cast<i64>(k) * nv2;
    const int a = static_cast<int>(rem % nv);
    const int b = static_cast<int>(rem / nv);
    const int j = j0 + k;
    const double d = (ev[a] - eo[i]) + (ev[b] - eo[j]);
    if (d <= 1e-14) return;
    double reg = 1.0 / d;
    if (kappa > 0.0) {
      const double em = -expm1(-kappa * d);
      reg = (em * em) / d;
    }
    const double a_ab = static_cast<double>(achunk[idx]);
    const double mult = (j == i) ? 1.0 : 2.0;
    acc[0] -= mult * reg * a_ab * a_ab;
    if (j != i) {
      const double a_ba = static_cast<double>(achunk[static_cast<i64>(k) * nv2 + static_cast<i64>(a) * nv + b]);
      acc[1] -= mult * reg * a_ab * (a_ab - a_ba);
    }
  });
}

template <class T>
void canonical_mp2_in_core(Device& dev, const T* d_bia, const double* d_eo, const double* d_ev, int naux, int nocc,
                           int nvirt, double kappa, int slices, std::size_t chunk_budget_bytes, RpaResult& res) {
  constexpr bool single = std::is_same_v<T, float>;
  const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
  const std::size_t pair_bytes = static_cast<std::size_t>(nv2) * sizeof(T);
  const std::size_t cap = std::min<std::size_t>(chunk_budget_bytes, 256ULL << 20);
  const int max_jb_int = std::max(1, std::numeric_limits<int>::max() / std::max(nvirt, 1));
  const int jb_max =
      std::min({nocc, max_jb_int, std::max(1, static_cast<int>(cap / std::max<std::size_t>(pair_bytes, 1)))});
  ArenaScope sc(dev.arena());
  T* d_chunk = dev.arena().alloc<T>(static_cast<i64>(jb_max) * nv2);
  double* d_acc = dev.arena().alloc_zero<double>(2);
  const i64 sv = static_cast<i64>(naux) * nvirt;
  const double t0 = now_sec();
  for (int i = 0; i < nocc; ++i) {
    const T* bi = d_bia + static_cast<i64>(i) * sv;
    for (int j0 = i; j0 < nocc; j0 += jb_max) {
      const int jb = std::min(jb_max, nocc - j0);
      const T* bj = d_bia + static_cast<i64>(j0) * sv;
      if constexpr (single) {
        gemm_batched(dev, 'T', 'N', nvirt, jb * nvirt, naux, 1.0f, bi, naux, 0, bj, naux, 0, 0.0f, d_chunk, nvirt, 0,
                     1);
      } else {
        rpa_gemm(dev, 'T', 'N', nvirt, jb * nvirt, naux, 1.0, bi, naux, bj, naux, 0.0, d_chunk, nvirt, slices);
      }
      const i64 tot = static_cast<i64>(jb) * nv2;
      const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
      mp2_os_ss_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(d_chunk, d_eo, d_ev, i, j0, jb, nvirt, kappa, d_acc);
      LDFT_CUDA(gpuGetLastError());
    }
  }
  double h_acc[2] = {0.0, 0.0};
  dev.download(h_acc, d_acc, 2 * sizeof(double));
  res.t_gemm += now_sec() - t0;
  res.ec_os_mp2 += h_acc[0];
  res.ec_drpa += h_acc[0];
  res.ec_xring += h_acc[1];
}

// Exact canonical UKS opposite-spin (alpha-beta) RI-MP2 reduction over chunk (i_a, j0..j0+jb-1).
// achunk stores column-major A_{i, j0+k}(a, b) = (i_a a_a | (j0+k)_b b_b) at k*(nva*nvb) + b*nva + a.
template <class T>
double reduce_mp2_os_ab_chunk(Device& dev, const T* achunk, const double* eo_a, const double* ev_a, const double* eo_b,
                              const double* ev_b, int i, int j0, int jb, int nva, int nvb, double kappa) {
  const i64 nva64 = nva;
  const i64 nvab = static_cast<i64>(nva) * nvb;
  const i64 tot = static_cast<i64>(jb) * nvab;
  const auto s = reduce_sum<1>(dev, tot, [=] __device__(i64 idx, double* acc) {
    const int k = static_cast<int>(idx / nvab);
    const i64 rem = idx - static_cast<i64>(k) * nvab;
    const int a = static_cast<int>(rem % nva64);
    const int b = static_cast<int>(rem / nva64);
    const int j = j0 + k;
    const double d = (ev_a[a] - eo_a[i]) + (ev_b[b] - eo_b[j]);
    if (d <= 1e-14) return;
    double reg = 1.0 / d;
    if (kappa > 0.0) {
      const double em = -expm1(-kappa * d);
      reg = (em * em) / d;
    }
    const double v = static_cast<double>(achunk[idx]);
    acc[0] -= reg * v * v;
  });
  return s[0];
}

template <class T>
void canonical_mp2_os_ab_in_core(Device& dev, const T* d_bia_a, const T* d_bia_b, const double* d_eoa,
                                 const double* d_eva, const double* d_eob, const double* d_evb, int naux, int na,
                                 int nva, int nb, int nvb, double kappa, int slices, std::size_t chunk_budget_bytes,
                                 RpaResult& res) {
  constexpr bool single = std::is_same_v<T, float>;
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
    const T* bi = d_bia_a + static_cast<i64>(i) * sva;
    for (int j0 = 0; j0 < nb; j0 += jb_max) {
      const int jb = std::min(jb_max, nb - j0);
      const T* bj = d_bia_b + static_cast<i64>(j0) * svb;
      if constexpr (single) {
        gemm_batched(dev, 'T', 'N', nva, jb * nvb, naux, 1.0f, bi, naux, 0, bj, naux, 0, 0.0f, d_chunk, nva, 0, 1);
      } else {
        rpa_gemm(dev, 'T', 'N', nva, jb * nvb, naux, 1.0, bi, naux, bj, naux, 0.0, d_chunk, nva, slices);
      }
      const i64 tot = static_cast<i64>(jb) * nvab;
      const unsigned nb_blk = static_cast<unsigned>(std::min<i64>(Device::kReduceBlocks, (tot + 127) / 128));
      mp2_os_ab_accum_kernel<T><<<nb_blk, 128, 0, dev.stream()>>>(d_chunk, d_eoa, d_eva, d_eob, d_evb, i, j0, jb, nva,
                                                                  nvb, kappa, d_acc);
      LDFT_CUDA(gpuGetLastError());
    }
  }
  double h_os = 0.0;
  dev.download(&h_os, d_acc, sizeof(double));
  res.t_gemm += now_sec() - t0;
  res.ec_os_mp2 += h_os;
  res.ec_drpa += h_os;
}

void add_f32_to_f64(Device& dev, const float* src, double* dst, i64 n) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] += static_cast<double>(src[i]); });
}

// Accumulate Pi_sigma(iw_k) into d_pi_batch directly from an already-built in-core d_bia (zero sync inside k loop!).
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
    if constexpr (single) {
      scale_bia_f32(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, omegas[m0 + k], 1.0, d_w);
      gemm_batched(dev, 'N', 'T', naux, naux, static_cast<int>(nov), 1.0f, d_w, naux, 0, d_w, naux, 0, 0.0f, d_prod,
                   naux, 0, 1);
      add_f32_to_f64(dev, d_prod, d_pi_batch + static_cast<i64>(k) * nnaux, nnaux);
    } else {
      scale_bia(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, omegas[m0 + k], 1.0, d_w);
      rpa_gemm(dev, 'N', 'T', naux, naux, static_cast<int>(nov), 1.0, d_w, naux, d_w, naux, 1.0,
               d_pi_batch + static_cast<i64>(k) * nnaux, naux, ozaki_slices);
    }
  }
  dev.sync();
  res.t_gemm += now_sec() - t0;
}

void accumulate_spin_pi_uks(const GtoDf& df, Device& dev, const double* d_co, int nocc, const double* d_cv, int nvirt,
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
    const std::size_t need =
        static_cast<std::size_t>(2LL * naux * nov + nnaux) * sizeof(float) + (128ULL << 20);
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
  // Occupied-chunked fallback when full B_ov exceeds remaining arena.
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
      scale_bia(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], 1.0, d_w);
      rpa_gemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_w, naux, d_w, naux, 1.0,
               d_pi_batch + static_cast<i64>(k) * nnaux, naux, ozaki_slices);
    }
    dev.sync();
    res.t_gemm += now_sec() - tg;
  }
}

struct Response {
  int naux, nocc, nvirt, nodes, mode, slices;
  double spin, response;
  const double *omega, *weight;

  // The same trace/logdet and OS normalization for every precision, partition and occupied chunk size.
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
  void integrate(Device& dev, const T* bia, const double* eo, const double* ev, int first, int end,
                 RpaResult& res) const {
    constexpr bool single = std::is_same_v<T, float>;
    const int nov = nocc * nvirt;
    const i64 nn = static_cast<i64>(naux) * naux;
    ArenaScope sc(dev.arena());
    T* w = dev.arena().alloc<T>(static_cast<i64>(naux) * nov);
    T* product = dev.arena().alloc<T>(nn);
    double* pi;
    if constexpr (single) pi = dev.arena().alloc<double>(nn);
    else pi = product;
    for (int m = first; m < end; ++m) {
      const double tg = now_sec();
      if constexpr (single) {
        if (mode == 4) scale_bia_laplace_f32(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], w);
        else scale_bia_f32(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], response, w);
        gemm_batched(dev, 'N', 'T', naux, naux, nov, 1.0f, w, naux, 0, w, naux, 0, 0.0f, product, naux, 0, 1);
        promote_f32_to_f64(dev, product, pi, nn);
      } else {
        if (mode == 4) scale_bia_laplace(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], w);
        else scale_bia(dev, bia, eo, ev, naux, nocc, nvirt, omega[m], response, w);
        rpa_gemm(dev, 'N', 'T', naux, naux, nov, 1.0, w, naux, w, naux, 0.0, pi, naux, slices);
      }
      res.t_gemm += now_sec() - tg;
      accumulate(dev, pi, m, res);
    }
  }

  template <class T>
  void run(Device& root, const T* bia, const double* eo, const double* ev, const double* eps_o,
           const double* eps_v, const RpaDistribution* dist, std::size_t workspace, RpaResult& res) const {
    if (!dist) return integrate(root, bia, eo, ev, 0, nodes, res);
    const int size = dist->size;
    const auto compute = [&](int r, Device& dev, const T* b, const double* o, const double* v, RpaResult& result) {
      const int first = static_cast<i64>(nodes) * r / size;
      const int end = static_cast<i64>(nodes) * (r + 1) / size;
      const double t = now_sec();
      integrate(dev, b, o, v, first, end, result);
      LDFT_REQUIRE(std::isfinite(result.ec_drpa) && std::isfinite(result.ec_os_mp2),
                   "nonfinite response energy on rank " << r);
      dist->compute[r] = now_sec() - t;
      int* row = dist->layout + 4 * r;
      row[0] = dev.id();
      row[1] = first;
      row[2] = end - first;
      row[3] = sizeof(T);
    };
    if (size == 1) return compute(0, root, bia, eo, ev, res);

    // Independent node sums: no vendor collectives or worker-to-worker waits. The root
    // transform has synchronized; its immutable data remain live until all workers return.
    const std::vector<int> ids(dist->gpus, dist->gpus + size);
    RankThreads team(ids, std::vector<Comm*>(size));
    const i64 nb = static_cast<i64>(naux) * nocc * nvirt;
    const std::size_t worker_bytes = workspace + sizeof(double) * (static_cast<i64>(nocc) + nvirt);
    const auto bytes = [&](int gpu) { return worker_bytes - (gpu == root.id() ? sizeof(T) * nb : 0); };
    // Check once per card before any worker reserves memory; duplicate ordinals share its free budget.
    team.run([&](int r) {
      if (!r || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
      std::size_t free, total;
      LDFT_CUDA(gpuMemGetInfo(&free, &total));
      const std::size_t reserve = std::max<std::size_t>(1ULL << 30, total / 10);
      const auto copies = std::count(ids.begin() + 1, ids.end(), ids[r]);
      LDFT_REQUIRE(free > reserve && (free - reserve) / copies >= bytes(ids[r]),
                   "insufficient memory for in-core response workers on GPU " << ids[r]);
    });
    std::vector<RpaResult> partial(size);
    team.run([&](int r) {
      if (!r) return compute(0, root, bia, eo, ev, res);
      // A failing rank destroys its device on its own thread, draining any peer DMA and
      // shared-tensor reads before the caller can release the root arena. Pool only success.
      std::unique_ptr<Device> worker(Device::acquire(bytes(ids[r])));
      const T* b = bia;
      const double *o = eo, *v = ev;
      if (worker->id() != root.id()) {
        auto& arena = worker->arena();
        auto* copy = arena.alloc<T>(nb);
        auto* occ = arena.alloc<double>(nocc);
        auto* virt = arena.alloc<double>(nvirt);
        worker->upload(occ, eps_o, sizeof(double) * nocc);
        worker->upload(virt, eps_v, sizeof(double) * nvirt);
        // Runtime peer copies may be driver-staged where direct P2P is unavailable.
        LDFT_CUDA(gpuMemcpyPeerAsync(copy, worker->id(), bia, root.id(), sizeof(T) * nb, worker->stream()));
        worker->sync();
        b = copy;
        o = occ;
        v = virt;
      }
      compute(r, *worker, b, o, v, partial[r]);
      Device::release(worker.release());
    });
    for (int r = 1; r < size; ++r) {
      res.ec_drpa += partial[r].ec_drpa;
      res.ec_os_mp2 += partial[r].ec_os_mp2;
    }
  }
};

}  // namespace

RpaResult ri_drpa(const GtoDf& df, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                  const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                  int xring_mode, int ozaki_slices, const RpaDistribution* dist) {
  RpaResult res;
  const bool screened_lr = xring_mode == 5, screened_sr = xring_mode == 6;
  if (screened_lr || screened_sr) {
    LDFT_REQUIRE(spin_factor == 2.0, "TenXC.screened requires a closed-shell response");
    xring_mode = screened_lr ? 0 : 4;
  }
  // Scale Pi, not the physical spin. Dividing by t² preserves the leading direct
  // term and exactly removes the scale from Tr[(t Pi)^2] used for OS(full-LR).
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
  if (dist) {
    LDFT_REQUIRE(dist->size > 0 && dist->size <= nomega && dist->size <= 1024 && dist->gpus && dist->layout &&
                     dist->compute, "response_gpus requires at least one node per rank and valid layout buffers");
    LDFT_REQUIRE(nocc > 0 && nvirt > 0 && (xring_mode == 0 || ((xring_mode == 3 || xring_mode == 4) &&
                     spin_factor >= 1.5)), "response_gpus requires active orbitals and non-ring response modes");
    LDFT_REQUIRE(ozaki_slices == -1 || ozaki_slices == 0 || (ozaki_slices >= 2 && ozaki_slices <= 9),
                 "invalid response precision");
  }
  if (nocc <= 0 || nvirt <= 0 || nomega <= 0) return res;
  // Opposite-spin / canonical closed-shell MP2 (modes 3, 4, 7) vanish for single-spin / 1-electron systems.
  if ((xring_mode == 3 || xring_mode == 4 || xring_mode == 7) && spin_factor < 1.5) return res;
  Device& dev = const_cast<GtoDf&>(df).device();
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  // All readers are joined inside Response::run. On failure also drain the root stream
  // before the scope rewinds its arena (including failed uploads or a failed transform).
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
  if (dist) {
    LDFT_REQUIRE(dist->gpus[0] == dev.id(), "response_gpus root must own the density fit");
    LDFT_REQUIRE(dist->size == 1 || (dev.gemm_emulation_mode() == 0 && ozaki_slices <= 0),
                 "distributed response does not support LOUPDFT_GTO_GEMM_EMU or custom Ozaki slices");
  }
  const bool fused_rpa_mp2 = (xring_mode == 8);
  if (fused_rpa_mp2) {
    LDFT_REQUIRE(!dist, "gto_rpa: fused dRPA + canonical MP2 (mode 8) does not support response_gpus");
    LDFT_REQUIRE(nomega >= 2 && omegas[nomega - 1] >= 0.0,
                 "gto_rpa: fused mode 8 requires nomega >= 2 (RPA nodes + kappa >= 0)");
  }
  const int nomega_rpa = fused_rpa_mp2 ? (nomega - 1) : nomega;
  const double fused_kappa = fused_rpa_mp2 ? omegas[nomega - 1] : 0.0;
  const Response calc{naux, nocc, nvirt, nomega_rpa, xring_mode, ozaki_slices, spin_factor, response, omegas, weights};

  double* d_co = ar.alloc<double>(static_cast<i64>(nao) * nocc);
  double* d_cv = ar.alloc<double>(static_cast<i64>(nao) * nvirt);
  double* d_eo = ar.alloc<double>(nocc);
  double* d_ev = ar.alloc<double>(nvirt);
  dev.upload(d_co, co, static_cast<i64>(nao) * nocc * sizeof(double));
  dev.upload(d_cv, cv, static_cast<i64>(nao) * nvirt * sizeof(double));
  dev.upload(d_eo, eps_o, nocc * sizeof(double));
  dev.upload(d_ev, eps_v, nvirt * sizeof(double));

  // Decide whether full B_ov + W + Pi fits in the arena (fast path) or occupied-chunked path is needed.
  const std::size_t avail = ar.capacity() - ar.used();
  const bool need_xring = (xring_mode == 1 || xring_mode == 2);
  const bool canonical_mp2 = (xring_mode == 7);
  const bool use_f32 = (ozaki_slices < 0) && !need_xring;

  if (canonical_mp2) {
    LDFT_REQUIRE(!dist, "gto_rpa: canonical OS+SS MP2 (mode 7) does not support response_gpus");
    const double kappa = (nomega > 0 && omegas[0] > 0.0) ? omegas[0] : 0.0;
    const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
    if (use_f32) {
      const std::size_t need_f32 =
          static_cast<std::size_t>(naux * nov + nv2) * sizeof(float) + (128ULL << 20);
      if (need_f32 <= avail) {
        float* d_bia_f = ar.alloc<float>(static_cast<i64>(naux) * nov);
        dev.sync();
        double t0 = now_sec();
        df.mo_ov_tensor_f32(d_co, nocc, d_cv, nvirt, d_bia_f);
        dev.sync();
        res.t_bia = now_sec() - t0;
        const std::size_t rem_bytes = ar.capacity() - ar.used();
        const std::size_t budget = rem_bytes > (128ULL << 20) ? rem_bytes - (128ULL << 20) : nv2 * sizeof(float);
        canonical_mp2_in_core(dev, d_bia_f, d_eo, d_ev, naux, nocc, nvirt, kappa, ozaki_slices, budget, res);
        return finish();
      }
    }
    const std::size_t need_f64 =
        static_cast<std::size_t>(naux * nov + nv2) * sizeof(double) + (256ULL << 20);
    if (need_f64 <= avail) {
      double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * nov);
      dev.sync();
      double t0 = now_sec();
      df.mo_ov_tensor(d_co, nocc, d_cv, nvirt, d_bia);
      dev.sync();
      res.t_bia = now_sec() - t0;
      const std::size_t rem_bytes = ar.capacity() - ar.used();
      const std::size_t budget = rem_bytes > (256ULL << 20) ? rem_bytes - (256ULL << 20) : nv2 * sizeof(double);
      canonical_mp2_in_core(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, kappa, ozaki_slices, budget, res);
      return finish();
    }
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
    const i64 sv = static_cast<i64>(naux) * nvirt;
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
        for (int ii = 0; ii < ic; ++ii) {
          const int i = i0 + ii;
          const int jj_start = (j0 == i0) ? ii : 0;
          for (int jj = jj_start; jj < jc; ++jj) {
            const int j = j0 + jj;
            const double tg = now_sec();
            rpa_gemm(dev, 'T', 'N', nvirt, nvirt, naux, 1.0, d_bi + static_cast<i64>(ii) * sv, naux,
                     bj_base + static_cast<i64>(jj) * sv, naux, 0.0, d_pair, nvirt, ozaki_slices);
            dev.sync();
            res.t_gemm += now_sec() - tg;
            const double tr = now_sec();
            const auto s = reduce_mp2_os_ss_chunk(dev, d_pair, d_eo, d_ev, i, j, 1, nvirt, kappa);
            dev.sync();
            res.t_xring += now_sec() - tr;
            res.ec_os_mp2 += s[0];
            res.ec_drpa += s[0];
            res.ec_xring += s[1];
          }
        }
      }
    }
    return finish();
  }

  // FP32 B_ov + SGEMM Pi = W W^T + FP64 Cholesky/logdet.
  if (use_f32) {
    const std::size_t need_f32 =
        static_cast<std::size_t>(2LL * naux * nov + nnaux) * sizeof(float) +
        static_cast<std::size_t>(nnaux) * sizeof(double) + (128ULL << 20);
    if (need_f32 <= avail) {
      float* d_bia_f = ar.alloc<float>(static_cast<i64>(naux) * nov);
      // Leave the full remaining arena available for the unpacked AO block and half-transform.
      dev.sync();
      double t0 = now_sec();
      df.mo_ov_tensor_f32(d_co, nocc, d_cv, nvirt, d_bia_f);
      dev.sync();
      res.t_bia = now_sec() - t0;
      calc.run(dev, d_bia_f, d_eo, d_ev, eps_o, eps_v, dist, need_f32, res);
      if (fused_rpa_mp2 && spin_factor >= 1.5) {
        const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
        const std::size_t rem_bytes = ar.capacity() - ar.used();
        const std::size_t budget = rem_bytes > (128ULL << 20) ? rem_bytes - (128ULL << 20) : nv2 * sizeof(float);
        RpaResult mp2{};
        canonical_mp2_in_core(dev, d_bia_f, d_eo, d_ev, naux, nocc, nvirt, fused_kappa, ozaki_slices, budget, mp2);
        res.ec_os_mp2 = mp2.ec_os_mp2;
        res.ec_xring = mp2.ec_xring;
        res.t_gemm += mp2.t_gemm;
        res.t_xring += mp2.t_xring;
      }
      return finish();
    }
    LDFT_REQUIRE(!dist, "insufficient root arena for in-core FP32 response");
  }

  const std::size_t need_full =
      static_cast<std::size_t>(2LL * naux * nov + (need_xring ? 3LL : 1LL) * nnaux) * sizeof(double) +
      (256ULL << 20);  // headroom for Ozaki / cuSOLVER scratch
  LDFT_REQUIRE(!dist || need_full <= avail, "insufficient root arena for in-core FP64 response");
  if (need_xring || need_full <= avail) {
    // Fast path: build full B_{P,ia} once on GPU, reuse across all frequencies.
    double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * nov);
    dev.sync();
    double t0 = now_sec();
    df.mo_ov_tensor(d_co, nocc, d_cv, nvirt, d_bia);
    dev.sync();
    res.t_bia = now_sec() - t0;

    if (!need_xring) {
      calc.run(dev, d_bia, d_eo, d_ev, eps_o, eps_v, dist, need_full, res);
      if (fused_rpa_mp2 && spin_factor >= 1.5) {
        const i64 nv2 = static_cast<i64>(nvirt) * nvirt;
        const std::size_t rem_bytes = ar.capacity() - ar.used();
        const std::size_t budget = rem_bytes > (256ULL << 20) ? rem_bytes - (256ULL << 20) : nv2 * sizeof(double);
        RpaResult mp2{};
        canonical_mp2_in_core(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, fused_kappa, ozaki_slices, budget, mp2);
        res.ec_os_mp2 = mp2.ec_os_mp2;
        res.ec_xring = mp2.ec_xring;
        res.t_gemm += mp2.t_gemm;
        res.t_xring += mp2.t_xring;
      }
    } else {
      // dRPA + AC-SOSEX (mode 1) or AXK (mode 2)
      double* d_w = ar.alloc<double>(static_cast<i64>(naux) * nov);
      double* d_pi = ar.alloc<double>(nnaux);
      double* d_q = ar.alloc<double>(naux);
      double* d_us = ar.alloc<double>(nnaux);
      double* d_mhalf = ar.alloc<double>(nnaux);
      double* d_aij = ar.alloc<double>(static_cast<i64>(nvirt) * nvirt);
      double* d_wij = ar.alloc<double>(static_cast<i64>(nvirt) * nvirt);
      const i64 sv = static_cast<i64>(naux) * nvirt;
      for (int m = 0; m < nomega; ++m) {
        double ts = now_sec();
        scale_bia(dev, d_bia, d_eo, d_ev, naux, nocc, nvirt, omegas[m], spin_factor, d_w);
        dev.sync();
        res.t_scale += now_sec() - ts;

        double tg = now_sec();
        gemm_f64(dev, 'N', 'T', naux, naux, static_cast<int>(nov), 1.0, d_w, naux, d_w, naux, 0.0, d_pi, naux);
        dev.sync();
        res.t_gemm += now_sec() - tg;

        double tc = now_sec();
        dense_solver::syevd_real(dev, d_pi, naux, d_q);
        const double tr_drpa = eig_drpa_and_scale(dev, d_pi, d_q, naux, xring_mode, d_us);
        res.ec_drpa += (weights[m] / kTwoPi) * tr_drpa;
        dev.sync();
        res.t_chol += now_sec() - tc;

        double tx = now_sec();
        // M^{1/2} = U diag(sqrt(m(q))) U^T
        gemm_f64(dev, 'N', 'T', naux, naux, naux, 1.0, d_us, naux, d_pi, naux, 0.0, d_mhalf, naux);
        // Reuse d_w to store B_bar = M^{1/2} B_ov (naux x nov)
        gemm_f64(dev, 'N', 'N', naux, static_cast<int>(nov), naux, 1.0, d_mhalf, naux, d_bia, naux, 0.0, d_w, naux);
        double xsum = 0.0;
        for (int i = 0; i < nocc; ++i) {
          const double* bi = d_bia + i * sv;
          const double* bbi = d_w + i * sv;
          for (int j = i; j < nocc; ++j) {
            const double* bj = d_bia + j * sv;
            const double* bbj = d_w + j * sv;
            // A_ij = B_i^T B_j (nvirt x nvirt), W_ij = Bbar_i^T Bbar_j (nvirt x nvirt)
            gemm_f64(dev, 'T', 'N', nvirt, nvirt, naux, 1.0, bi, naux, bj, naux, 0.0, d_aij, nvirt);
            gemm_f64(dev, 'T', 'N', nvirt, nvirt, naux, 1.0, bbi, naux, bbj, naux, 0.0, d_wij, nvirt);
            const double val = contract_xring_pair(dev, d_aij, d_wij, d_eo, d_ev, i, j, nvirt, omegas[m]);
            xsum += (i == j ? 1.0 : 2.0) * val;
          }
        }
        dev.sync();
        res.t_xring += now_sec() - tx;
        // spin_factor == 2.0 (RKS): 2 same-spin channels; spin_factor == 1.0 (1-el / single-spin): 1 channel
        res.ec_xring += spin_factor * (weights[m] / kTwoPi) * xsum;
      }
    }
    return finish();
  }

  // Occupied-chunked path for very large systems (e.g., ala8) where full B_ov exceeds GPU arena:
  // reserve room for mo_ov_tensor (one 1 GiB unpacked block + bx + z) and Ozaki GEMM scratch (~2.5 GiB).
  const std::size_t headroom = std::min<std::size_t>(avail * 2 / 3, 2560ULL << 20);
  const std::size_t usable = avail > headroom ? avail - headroom : avail / 3;
  const std::size_t pi_bytes = static_cast<std::size_t>(nnaux) * sizeof(double);
  const std::size_t per_occ = static_cast<std::size_t>(2LL * naux * nvirt) * sizeof(double);
  int mb = std::min(nomega_rpa, std::max(1, static_cast<int>((usable / 2) / std::max<std::size_t>(pi_bytes, 1))));
  const std::size_t rem = usable > static_cast<std::size_t>(mb) * pi_bytes ? usable - static_cast<std::size_t>(mb) * pi_bytes : per_occ;
  int ib = std::min(nocc, std::max(1, static_cast<int>(rem / std::max<std::size_t>(per_occ, 1))));

  double* d_pi_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
  double* d_bia = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);
  double* d_w = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirt);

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
          scale_bia_laplace(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], d_w);
        else
          scale_bia(dev, d_bia, d_eo + i0, d_ev, naux, ic, nvirt, omegas[m0 + k], response, d_w);
        double* pi_k = d_pi_batch + static_cast<i64>(k) * nnaux;
        rpa_gemm(dev, 'N', 'T', naux, naux, nov_c, 1.0, d_w, naux, d_w, naux, 1.0, pi_k, naux, ozaki_slices);
      }
      dev.sync();
      res.t_gemm += now_sec() - tg;
    }
    for (int k = 0; k < mc; ++k)
      calc.accumulate(dev, d_pi_batch + static_cast<i64>(k) * nnaux, m0 + k, res);
  }
  if (fused_rpa_mp2 && spin_factor >= 1.5) {
    const double kap = fused_kappa, w1 = 1.0;
    RpaResult mp2 = ri_drpa(df, co, nocc, cv, nvirt, eps_o, eps_v, &kap, &w1, 1, spin_factor, 7, ozaki_slices);
    res.ec_os_mp2 = mp2.ec_os_mp2;
    res.ec_xring = mp2.ec_xring;
    res.t_bia += mp2.t_bia;
    res.t_gemm += mp2.t_gemm;
    res.t_xring += mp2.t_xring;
  }
  return finish();
}

RpaResult ri_drpa_uks(const GtoDf& df, const double* co_a, int nocca, const double* cv_a, int nvirta,
                      const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                      int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                      const double* weights, int nomega, int xring_mode, int ozaki_slices) {
  LDFT_REQUIRE(xring_mode == 0 || xring_mode == 1 || xring_mode == 2 || xring_mode == 7 || xring_mode == 8,
               "gto_rpa_uks: only xring_mode 0 (dRPA), 1 (AC-SOSEX), 2 (AXK), 7 (MP2), and 8 (fused) are supported");
  LDFT_REQUIRE(!df.direct(), "gto_rpa_uks: direct mode is unsupported; requires stored B");
  LDFT_REQUIRE(nomega > 0 && nocca >= 0 && noccb >= 0 && nvirta >= 0 && nvirtb >= 0,
               "gto_rpa_uks: invalid dimensions");
  RpaResult res{};
  if ((nocca == 0 || nvirta == 0) && (noccb == 0 || nvirtb == 0)) return res;

  Device& dev = const_cast<GtoDf&>(df).device();
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const int nao = df.nao(), naux = df.naux();
  const i64 nnaux = static_cast<i64>(naux) * naux;
  const bool use_f32 = (ozaki_slices == -1);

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

  if (xring_mode == 8) {
    LDFT_REQUIRE(nomega >= 2 && omegas[nomega - 1] >= 0.0,
                 "gto_rpa_uks: fused mode 8 requires nomega >= 2 (RPA nodes + kappa >= 0)");
    const int nomega_rpa = nomega - 1;
    const double kappa = omegas[nomega - 1];
    const i64 nova = static_cast<i64>(nocca) * nvirta;
    const i64 novb = static_cast<i64>(noccb) * nvirtb;
    const i64 max_nov = std::max(nova, novb);
    const i64 max_nv2 = std::max({static_cast<i64>(nvirta) * nvirta, static_cast<i64>(nvirtb) * nvirtb,
                                  static_cast<i64>(nvirta) * nvirtb, static_cast<i64>(1)});
    const std::size_t avail = ar.capacity() - ar.used();
    auto run_fused_uks = [&](auto* d_ba, auto* d_bb, std::size_t reserve_bytes) {
      using T = std::remove_pointer_t<decltype(d_ba)>;
      // 1. UKS RI-dRPA directly from d_ba & d_bb (zero second MO transform!)
      {
        ArenaScope rpa_sc(ar);
        const std::size_t rem_rpa = ar.capacity() - ar.used();
        const std::size_t w_bytes = static_cast<std::size_t>(naux * max_nov) * sizeof(T) +
                                    (std::is_same_v<T, float> ? static_cast<std::size_t>(nnaux) * sizeof(float) : 0);
        const std::size_t pi_bytes = static_cast<std::size_t>(nnaux) * sizeof(double);
        const std::size_t pi_budget =
            rem_rpa > w_bytes + reserve_bytes ? (rem_rpa - w_bytes - reserve_bytes) / 2 : pi_bytes;
        const int mb = std::min(nomega_rpa, std::max(1, static_cast<int>(pi_budget / std::max<std::size_t>(pi_bytes, 1))));
        double* d_pi_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
        for (int m0 = 0; m0 < nomega_rpa; m0 += mb) {
          const int mc = std::min(mb, nomega_rpa - m0);
          dev.zero(d_pi_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
          accumulate_spin_pi_from_bia(dev, d_ba, naux, nocca, nvirta, d_eoa, d_eva, omegas, m0, mc, d_pi_batch,
                                      ozaki_slices, res);
          accumulate_spin_pi_from_bia(dev, d_bb, naux, noccb, nvirtb, d_eob, d_evb, omegas, m0, mc, d_pi_batch,
                                      ozaki_slices, res);
          for (int k = 0; k < mc; ++k) {
            const double tc = now_sec();
            double* pi = d_pi_batch + static_cast<i64>(k) * nnaux;
            const double trace = trace_and_add_identity(dev, pi, naux);
            const int info = dense_solver::potrf_real(dev, pi, naux);
            LDFT_REQUIRE(info == 0, "gto_rpa_uks: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
            res.ec_drpa += (weights[m0 + k] / kTwoPi) * (logdet_from_cholesky(dev, pi, naux) - trace);
            res.t_chol += now_sec() - tc;
          }
        }
      }
      // 2. Canonical UKS OS + SS kappa-MP2 directly from the SAME d_ba & d_bb!
      const std::size_t rem = ar.capacity() - ar.used();
      const std::size_t budget = rem > reserve_bytes ? rem - reserve_bytes : static_cast<std::size_t>(max_nv2) * sizeof(T);
      if (nocca >= 2 && nvirta > 0) {
        RpaResult ta{};
        canonical_mp2_in_core(dev, d_ba, d_eoa, d_eva, naux, nocca, nvirta, kappa, ozaki_slices, budget, ta);
        res.ec_xring += 0.5 * ta.ec_xring;
        res.t_gemm += ta.t_gemm;
        res.t_xring += ta.t_xring;
      }
      if (noccb >= 2 && nvirtb > 0) {
        RpaResult tb{};
        canonical_mp2_in_core(dev, d_bb, d_eob, d_evb, naux, noccb, nvirtb, kappa, ozaki_slices, budget, tb);
        res.ec_xring += 0.5 * tb.ec_xring;
        res.t_gemm += tb.t_gemm;
        res.t_xring += tb.t_xring;
      }
      if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
        RpaResult tab{};
        canonical_mp2_os_ab_in_core(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, naux, nocca, nvirta, noccb, nvirtb,
                                    kappa, ozaki_slices, budget, tab);
        res.ec_os_mp2 = tab.ec_os_mp2;
        res.t_gemm += tab.t_gemm;
        res.t_xring += tab.t_xring;
      }
    };
    if (use_f32) {
      const std::size_t need =
          static_cast<std::size_t>(static_cast<i64>(naux) * (nova + novb + max_nov) + nnaux) * sizeof(float) +
          static_cast<std::size_t>(nnaux) * sizeof(double) + (128ULL << 20);
      if (need <= avail) {
        float* d_ba = nova > 0 ? ar.alloc<float>(static_cast<i64>(naux) * nova) : nullptr;
        float* d_bb = novb > 0 ? ar.alloc<float>(static_cast<i64>(naux) * novb) : nullptr;
        dev.sync();
        const double t0 = now_sec();
        if (d_ba) df.mo_ov_tensor_f32(d_coa, nocca, d_cva, nvirta, d_ba);
        if (d_bb) df.mo_ov_tensor_f32(d_cob, noccb, d_cvb, nvirtb, d_bb);
        dev.sync();
        res.t_bia = now_sec() - t0;
        run_fused_uks(d_ba, d_bb, 128ULL << 20);
        return res;
      }
    }
    const std::size_t need64 =
        static_cast<std::size_t>(static_cast<i64>(naux) * (nova + novb + max_nov) + nnaux) * sizeof(double) +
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
      run_fused_uks(d_ba, d_bb, 256ULL << 20);
      return res;
    }
    // Occupied-chunked fallback for giant UKS systems
    RpaResult r0 = ri_drpa_uks(df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb, eps_ob,
                               eps_vb, omegas, weights, nomega_rpa, 0, ozaki_slices);
    const double kap = kappa, w1 = 1.0;
    RpaResult r7 = ri_drpa_uks(df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb, eps_ob,
                               eps_vb, &kap, &w1, 1, 7, ozaki_slices);
    r0.ec_os_mp2 = r7.ec_os_mp2;
    r0.ec_xring = r7.ec_xring;
    r0.t_bia += r7.t_bia;
    r0.t_gemm += r7.t_gemm;
    r0.t_xring += r7.t_xring;
    return r0;
  }

  if (xring_mode == 7) {
    const double kappa = omegas[0];
    LDFT_REQUIRE(kappa >= 0.0, "gto_rpa_uks: canonical MP2 requires kappa >= 0");
    const i64 nova = static_cast<i64>(nocca) * nvirta;
    const i64 novb = static_cast<i64>(noccb) * nvirtb;
    const i64 max_nv2 = std::max({static_cast<i64>(nvirta) * nvirta, static_cast<i64>(nvirtb) * nvirtb,
                                  static_cast<i64>(nvirta) * nvirtb, static_cast<i64>(1)});
    const std::size_t avail = ar.capacity() - ar.used();
    if (use_f32) {
      const std::size_t need =
          static_cast<std::size_t>(static_cast<i64>(naux) * (nova + novb) + max_nv2) * sizeof(float) + (128ULL << 20);
      if (need <= avail) {
        float* d_ba = nova > 0 ? ar.alloc<float>(static_cast<i64>(naux) * nova) : nullptr;
        float* d_bb = novb > 0 ? ar.alloc<float>(static_cast<i64>(naux) * novb) : nullptr;
        dev.sync();
        double t0 = now_sec();
        if (d_ba) df.mo_ov_tensor_f32(d_coa, nocca, d_cva, nvirta, d_ba);
        if (d_bb) df.mo_ov_tensor_f32(d_cob, noccb, d_cvb, nvirtb, d_bb);
        dev.sync();
        res.t_bia = now_sec() - t0;
        const std::size_t rem = ar.capacity() - ar.used();
        const std::size_t budget = rem > (128ULL << 20) ? rem - (128ULL << 20) : max_nv2 * sizeof(float);
        if (nocca >= 2 && nvirta > 0) {
          RpaResult ta{};
          ArenaScope s1(ar);
          canonical_mp2_in_core(dev, d_ba, d_eoa, d_eva, naux, nocca, nvirta, kappa, -1, budget, ta);
          res.ec_xring += 0.5 * ta.ec_xring;
          res.t_gemm += ta.t_gemm;
          res.t_xring += ta.t_xring;
        }
        if (noccb >= 2 && nvirtb > 0) {
          RpaResult tb{};
          ArenaScope s2(ar);
          canonical_mp2_in_core(dev, d_bb, d_eob, d_evb, naux, noccb, nvirtb, kappa, -1, budget, tb);
          res.ec_xring += 0.5 * tb.ec_xring;
          res.t_gemm += tb.t_gemm;
          res.t_xring += tb.t_xring;
        }
        if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
          canonical_mp2_os_ab_in_core(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, naux, nocca, nvirta, noccb, nvirtb,
                                      kappa, -1, budget, res);
        }
        return res;
      }
    }
    const std::size_t need64 =
        static_cast<std::size_t>(static_cast<i64>(naux) * (nova + novb) + max_nv2) * sizeof(double) + (256ULL << 20);
    if (need64 <= avail) {
      double* d_ba = nova > 0 ? ar.alloc<double>(static_cast<i64>(naux) * nova) : nullptr;
      double* d_bb = novb > 0 ? ar.alloc<double>(static_cast<i64>(naux) * novb) : nullptr;
      dev.sync();
      double t0 = now_sec();
      if (d_ba) df.mo_ov_tensor(d_coa, nocca, d_cva, nvirta, d_ba);
      if (d_bb) df.mo_ov_tensor(d_cob, noccb, d_cvb, nvirtb, d_bb);
      dev.sync();
      res.t_bia = now_sec() - t0;
      const std::size_t rem = ar.capacity() - ar.used();
      const std::size_t budget = rem > (256ULL << 20) ? rem - (256ULL << 20) : max_nv2 * sizeof(double);
      if (nocca >= 2 && nvirta > 0) {
        RpaResult ta{};
        ArenaScope s1(ar);
        canonical_mp2_in_core(dev, d_ba, d_eoa, d_eva, naux, nocca, nvirta, kappa, ozaki_slices, budget, ta);
        res.ec_xring += 0.5 * ta.ec_xring;
        res.t_gemm += ta.t_gemm;
        res.t_xring += ta.t_xring;
      }
      if (noccb >= 2 && nvirtb > 0) {
        RpaResult tb{};
        ArenaScope s2(ar);
        canonical_mp2_in_core(dev, d_bb, d_eob, d_evb, naux, noccb, nvirtb, kappa, ozaki_slices, budget, tb);
        res.ec_xring += 0.5 * tb.ec_xring;
        res.t_gemm += tb.t_gemm;
        res.t_xring += tb.t_xring;
      }
      if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
        canonical_mp2_os_ab_in_core(dev, d_ba, d_bb, d_eoa, d_eva, d_eob, d_evb, naux, nocca, nvirta, noccb, nvirtb,
                                    kappa, ozaki_slices, budget, res);
      }
      return res;
    }
    // Occupied-chunked fallback for very large UKS systems.
    if (nocca >= 2 && nvirta > 0) {
      RpaResult ta = ri_drpa(df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, omegas, weights, 1, 2.0, 7, ozaki_slices);
      res.ec_xring += 0.5 * ta.ec_xring;
      res.t_bia += ta.t_bia;
      res.t_gemm += ta.t_gemm;
      res.t_xring += ta.t_xring;
    }
    if (noccb >= 2 && nvirtb > 0) {
      RpaResult tb = ri_drpa(df, co_b, noccb, cv_b, nvirtb, eps_ob, eps_vb, omegas, weights, 1, 2.0, 7, ozaki_slices);
      res.ec_xring += 0.5 * tb.ec_xring;
      res.t_bia += tb.t_bia;
      res.t_gemm += tb.t_gemm;
      res.t_xring += tb.t_xring;
    }
    if (nocca > 0 && noccb > 0 && nvirta > 0 && nvirtb > 0) {
      const i64 nvab = static_cast<i64>(nvirta) * nvirtb;
      const std::size_t headroom = std::min<std::size_t>(avail * 2 / 3, 2560ULL << 20);
      const std::size_t usable = avail > headroom ? avail - headroom : avail / 3;
      const std::size_t per_occ = static_cast<std::size_t>(naux) * (nvirta + nvirtb) * sizeof(double);
      const std::size_t chunk_need = static_cast<std::size_t>(nvab) * sizeof(double);
      LDFT_REQUIRE(usable > chunk_need + per_occ, "gto_rpa_uks: insufficient arena for chunked UKS OS-MP2");
      const int ib =
          std::min({nocca, noccb, std::max(1, static_cast<int>((usable - chunk_need) / std::max<std::size_t>(per_occ, 1)))});
      double* d_bi = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirta);
      double* d_bj = ar.alloc<double>(static_cast<i64>(naux) * ib * nvirtb);
      double* d_pair = ar.alloc<double>(nvab);
      const i64 sva = static_cast<i64>(naux) * nvirta;
      const i64 svb = static_cast<i64>(naux) * nvirtb;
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
          for (int ii = 0; ii < ic; ++ii) {
            for (int jj = 0; jj < jc; ++jj) {
              double tg = now_sec();
              rpa_gemm(dev, 'T', 'N', nvirta, nvirtb, naux, 1.0, d_bi + static_cast<i64>(ii) * sva, naux,
                       d_bj + static_cast<i64>(jj) * svb, naux, 0.0, d_pair, nvirta, ozaki_slices);
              dev.sync();
              res.t_gemm += now_sec() - tg;
              double tr = now_sec();
              const double os_val =
                  reduce_mp2_os_ab_chunk(dev, d_pair, d_eoa, d_eva, d_eob, d_evb, i0 + ii, j0 + jj, 1, nvirta, nvirtb, kappa);
              dev.sync();
              res.t_xring += now_sec() - tr;
              res.ec_os_mp2 += os_val;
              res.ec_drpa += os_val;
            }
          }
        }
      }
    }
    return res;
  }

  // Modes 1 (AC-SOSEX) and 2 (AXK): unrestricted GPU exchange-ring correlation
  // (Jansen et al., JCP 133, 124109 (2010); Bates & Furche, JCP 139, 171103 (2013)).
  // Total response Pi(iw) = Pi_a(iw) + Pi_b(iw) defines the screened exchange kernel M^{1/2}(iw);
  // exchange rings couple only same-spin particle-hole pairs (alpha-alpha + beta-beta).
  if (xring_mode == 1 || xring_mode == 2) {
    const i64 nova = static_cast<i64>(nocca) * nvirta;
    const i64 novb = static_cast<i64>(noccb) * nvirtb;
    const i64 max_nov = std::max(nova, novb);
    const i64 max_nv2 = std::max({static_cast<i64>(nvirta) * nvirta, static_cast<i64>(nvirtb) * nvirtb,
                                  static_cast<i64>(1)});
    double* d_ba = nova > 0 ? ar.alloc<double>(static_cast<i64>(naux) * nova) : nullptr;
    double* d_bb = novb > 0 ? ar.alloc<double>(static_cast<i64>(naux) * novb) : nullptr;
    dev.sync();
    const double tb0 = now_sec();
    if (d_ba) df.mo_ov_tensor(d_coa, nocca, d_cva, nvirta, d_ba);
    if (d_bb) df.mo_ov_tensor(d_cob, noccb, d_cvb, nvirtb, d_bb);
    dev.sync();
    res.t_bia = now_sec() - tb0;

    double* d_w = ar.alloc<double>(static_cast<i64>(naux) * max_nov);
    double* d_pi = ar.alloc<double>(nnaux);
    double* d_q = ar.alloc<double>(naux);
    double* d_us = ar.alloc<double>(nnaux);
    double* d_mhalf = ar.alloc<double>(nnaux);
    double* d_aij = ar.alloc<double>(max_nv2);
    double* d_wij = ar.alloc<double>(max_nv2);

    auto accum_spin_xring = [&](const double* d_b, const double* d_eo, const double* d_ev,
                                int nocc_s, int nvirt_s, double omega) -> double {
      if (!d_b || nocc_s <= 0 || nvirt_s <= 0) return 0.0;
      const i64 nov_s = static_cast<i64>(nocc_s) * nvirt_s;
      const i64 sv = static_cast<i64>(naux) * nvirt_s;
      gemm_f64(dev, 'N', 'N', naux, static_cast<int>(nov_s), naux, 1.0, d_mhalf, naux, d_b, naux, 0.0, d_w, naux);
      double xsum = 0.0;
      for (int i = 0; i < nocc_s; ++i) {
        const double* bi = d_b + i * sv;
        const double* bbi = d_w + i * sv;
        for (int j = i; j < nocc_s; ++j) {
          const double* bj = d_b + j * sv;
          const double* bbj = d_w + j * sv;
          gemm_f64(dev, 'T', 'N', nvirt_s, nvirt_s, naux, 1.0, bi, naux, bj, naux, 0.0, d_aij, nvirt_s);
          gemm_f64(dev, 'T', 'N', nvirt_s, nvirt_s, naux, 1.0, bbi, naux, bbj, naux, 0.0, d_wij, nvirt_s);
          const double val = contract_xring_pair(dev, d_aij, d_wij, d_eo, d_ev, i, j, nvirt_s, omega);
          xsum += (i == j ? 1.0 : 2.0) * val;
        }
      }
      return xsum;
    };

    for (int m = 0; m < nomega; ++m) {
      dev.zero(d_pi, static_cast<std::size_t>(nnaux) * sizeof(double));
      double ts = now_sec();
      if (d_ba) scale_bia(dev, d_ba, d_eoa, d_eva, naux, nocca, nvirta, omegas[m], 1.0, d_w);
      dev.sync();
      res.t_scale += now_sec() - ts;
      double tg = now_sec();
      if (d_ba) gemm_f64(dev, 'N', 'T', naux, naux, static_cast<int>(nova), 1.0, d_w, naux, d_w, naux, 1.0, d_pi, naux);
      dev.sync();
      res.t_gemm += now_sec() - tg;

      ts = now_sec();
      if (d_bb) scale_bia(dev, d_bb, d_eob, d_evb, naux, noccb, nvirtb, omegas[m], 1.0, d_w);
      dev.sync();
      res.t_scale += now_sec() - ts;
      tg = now_sec();
      if (d_bb) gemm_f64(dev, 'N', 'T', naux, naux, static_cast<int>(novb), 1.0, d_w, naux, d_w, naux, 1.0, d_pi, naux);
      dev.sync();
      res.t_gemm += now_sec() - tg;

      double tc = now_sec();
      dense_solver::syevd_real(dev, d_pi, naux, d_q);
      const double tr_drpa = eig_drpa_and_scale(dev, d_pi, d_q, naux, xring_mode, d_us);
      res.ec_drpa += (weights[m] / kTwoPi) * tr_drpa;
      dev.sync();
      res.t_chol += now_sec() - tc;

      double tx = now_sec();
      gemm_f64(dev, 'N', 'T', naux, naux, naux, 1.0, d_us, naux, d_pi, naux, 0.0, d_mhalf, naux);
      const double xsum_a = accum_spin_xring(d_ba, d_eoa, d_eva, nocca, nvirta, omegas[m]);
      const double xsum_b = accum_spin_xring(d_bb, d_eob, d_evb, noccb, nvirtb, omegas[m]);
      dev.sync();
      res.t_xring += now_sec() - tx;
      res.ec_xring += (weights[m] / kTwoPi) * (xsum_a + xsum_b);
    }
    return res;
  }

  // Mode 0: Unrestricted GPU Sylvester RI-dRPA: Pi(iw) = Pi_alpha(iw) + Pi_beta(iw)
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t pi_bytes = static_cast<std::size_t>(nnaux) * sizeof(double);
  const std::size_t pi_budget = std::max(pi_bytes, avail / 3);
  const int mb = std::min(nomega, std::max(1, static_cast<int>(pi_budget / std::max<std::size_t>(pi_bytes, 1))));
  double* d_pi_batch = ar.alloc<double>(static_cast<i64>(mb) * nnaux);
  for (int m0 = 0; m0 < nomega; m0 += mb) {
    const int mc = std::min(mb, nomega - m0);
    dev.zero(d_pi_batch, static_cast<std::size_t>(mc) * nnaux * sizeof(double));
    accumulate_spin_pi_uks(df, dev, d_coa, nocca, d_cva, nvirta, d_eoa, d_eva, omegas, m0, mc, d_pi_batch, ozaki_slices,
                           use_f32, res);
    accumulate_spin_pi_uks(df, dev, d_cob, noccb, d_cvb, nvirtb, d_eob, d_evb, omegas, m0, mc, d_pi_batch, ozaki_slices,
                           use_f32, res);
    for (int k = 0; k < mc; ++k) {
      double tc = now_sec();
      double* pi = d_pi_batch + static_cast<i64>(k) * nnaux;
      const double trace = trace_and_add_identity(dev, pi, naux);
      const int info = dense_solver::potrf_real(dev, pi, naux);
      LDFT_REQUIRE(info == 0, "gto_rpa_uks: Cholesky failed on I + Pi (info " << info << "); retry in FP64");
      res.ec_drpa += (weights[m0 + k] / kTwoPi) * (logdet_from_cholesky(dev, pi, naux) - trace);
      dev.sync();
      res.t_chol += now_sec() - tc;
    }
  }
  return res;
}

}  // namespace ldft::gto
