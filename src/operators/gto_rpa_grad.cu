// Layer 3 (operators): GPU 0th-order ground-state correlated densities (P0_oo, P0_vv) and 3-index Gamma0
// for analytic nuclear gradients of TenXC (gto_rpa_grad.hpp).
//
// References:
// - A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA gradients).
// - F. Weigend & M. Haeser, Theor. Chem. Acc. 97, 331 (1997) (RI-MP2 gradients).
// - J. Lee & M. Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018) (kappa-MP2).
// - J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021) (sigma2-MP2).
#include "operators/gto_rpa_grad.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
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
constexpr double kDegTol = 1.0e-4;  // orbital degeneracy cluster threshold (Ha)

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

void grad_gemm(Device& dev, bool use_direct, char op_a, char op_b, int m, int n, int k, double alpha, const double* a,
               int lda, const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (use_direct || dev.fp64_ratio() < 16 || !ozaki_enabled(dev)) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
    return;
  }
  const int kp = std::min(k, 12288);
  const int kp16 = ((kp + 15) / 16) * 16;
  const int n_max = std::max(256, static_cast<int>((96ULL << 20) / (8ULL * static_cast<std::size_t>(kp16))));
  if (n <= n_max || m < 16 || k < 16) {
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

// Evaluate regularizer weight w(D) for D > 0.
__device__ inline double reg_w(int mode, double param, double d) {
  if (mode == 0 || param <= 0.0) return 1.0 / d;
  if (mode == 1) {
    const double x = param * d;
    if (x < 1.0e-3) return param * x * (1.0 - x * (1.0 - x * (7.0 / 12.0 - x * 0.25)));
    const double f = -expm1(-x);
    return (f * f) / d;
  }
  if (mode == 2) {
    const double u = param * d * d;
    if (u < 1.0e-3) return param * d * (1.0 - u * (0.5 - u * (1.0 / 6.0 - u / 24.0)));
    return (-expm1(-u)) / d;
  }
  // mode == 3: (1 - exp(-sigma * D^2))^2 / D
  const double u = param * d * d;
  if (u < 1.0e-3) return (param * param) * (d * d * d) * (1.0 - u * (1.0 - u * (7.0 / 12.0 - u * 0.25)));
  const double f = -expm1(-u);
  return (f * f) / d;
}

// Evaluate exact derivative w'(D) = d w(D) / dD for D > 0.
__device__ inline double reg_wp(int mode, double param, double d) {
  if (mode == 0 || param <= 0.0) return -1.0 / (d * d);
  if (mode == 1) {
    const double x = param * d;
    if (x < 1.0e-3) return (param * param) * (1.0 - x * (2.0 - x * (7.0 / 4.0 - x)));
    const double emx = exp(-x);
    const double f = -expm1(-x);
    return (2.0 * param * emx * f) / d - (f * f) / (d * d);
  }
  if (mode == 2) {
    const double u = param * d * d;
    if (u < 1.0e-3) return param * (1.0 - u * (1.5 - u * (5.0 / 6.0 - u * (7.0 / 24.0))));
    const double emu = exp(-u);
    const double f = -expm1(-u);
    return 2.0 * param * emu - f / (d * d);
  }
  // mode == 3: d/dD [(1 - exp(-sigma * D^2))^2 / D]
  const double u = param * d * d;
  if (u < 1.0e-3) return (param * param) * (d * d) * (3.0 - u * (5.0 - u * (49.0 / 12.0 - u * 2.25)));
  const double emu = exp(-u);
  const double f = -expm1(-u);
  return 4.0 * param * emu * f - (f * f) / (d * d);
}

// Exact first divided difference w^[1](d1, d2) = (w(d1) - w(d2)) / (d1 - d2), smooth to machine precision as d1 -> d2.
__device__ inline double reg_w1(int mode, double param, double d1, double d2) {
  if (mode == 0 || param <= 0.0) return -1.0 / (d1 * d2);
  const double diff = d1 - d2;
  const double mid = 0.5 * (d1 + d2);
  if (fabs(diff) > 1.0e-4 * fmax(1.0, mid)) return (reg_w(mode, param, d1) - reg_w(mode, param, d2)) / diff;
  // 2-point Gauss-Legendre on int_0^1 w'(d2 + t*(d1 - d2)) dt: error O(diff^4 / 4320) < 1e-18.
  constexpr double kHalfInvSqrt3 = 0.28867513459481288225;
  const double off = kHalfInvSqrt3 * diff;
  return 0.5 * (reg_wp(mode, param, mid - off) + reg_wp(mode, param, mid + off));
}

// Compute M0 = (I + Pi0)^-1 (SPD) and Wc0 = M0 - I.
void invert_spd_and_wc0(Device& dev, bool use_direct, int naux, const double* d_pi0, double* d_work, double* d_m0,
                        double* d_wc0) {
  const i64 n = naux, nn = n * n;
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n, q = idx / n;
    const double sym = 0.5 * (d_pi0[p + q * n] + d_pi0[q + p * n]);
    d_work[idx] = sym + (p == q ? 1.0 : 0.0);
  });
  const int info = dense_solver::cholesky_upper_inv_real(dev, d_work, naux);
  if (info == 0) {
    grad_gemm(dev, use_direct, 'N', 'T', naux, naux, naux, 1.0, d_work, naux, d_work, naux, 0.0, d_m0, naux);
  } else {
    ArenaScope sc(dev.arena());
    double* d_eig = dev.arena().alloc<double>(naux);
    double* d_tmp = dev.arena().alloc<double>(nn);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 p = idx % n, q = idx / n;
      const double sym = 0.5 * (d_pi0[p + q * n] + d_pi0[q + p * n]);
      d_work[idx] = sym + (p == q ? 1.0 : 0.0);
    });
    dense_solver::syevd_real(dev, d_work, naux, d_eig);
    parallel_for(dev, nn, [=] __device__(i64 idx) {
      const i64 q = idx / n;
      d_tmp[idx] = d_work[idx] / d_eig[q];
    });
    grad_gemm(dev, use_direct, 'N', 'T', naux, naux, naux, 1.0, d_tmp, naux, d_work, naux, 0.0, d_m0, naux);
  }
  parallel_for(dev, nn, [=] __device__(i64 idx) {
    const i64 p = idx % n, q = idx / n;
    const double sym = 0.5 * (d_m0[p + q * n] + d_m0[q + p * n]);
    d_m0[idx] = sym;
    d_wc0[idx] = sym - (p == q ? 1.0 : 0.0);
  });
}

// Transpose C-contiguous (naux, noc, nv) -> col-major (naux, noc * nv): dst[P + naux * (a + nv * i)] = src[a + nv*(i + noc*P)].
void transpose_pia_to_oc(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64;
  parallel_for(dev, naux64 * nov, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    dst[p + naux64 * (a + nv64 * i)] = src[idx];
  });
}

// Transpose col-major (naux, noc * nv) -> C-contiguous (naux, noc, nv).
void transpose_oc_to_pia(Device& dev, int naux, int noc, int nv, const double* src, double* dst) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64;
  parallel_for(dev, naux64 * nov, [=] __device__(i64 idx) {
    const i64 p = idx % naux64;
    const i64 ia = idx / naux64;
    dst[ia + nov * p] = src[idx];
  });
}

// Symmetrize n x n device matrix in place.
void symmetrize_inplace(Device& dev, int n, double* mat) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 r = idx % n64, c = idx / n64;
    if (r >= c) return;
    const i64 i1 = r + n64 * c, i2 = c + n64 * r;
    const double s = 0.5 * (mat[i1] + mat[i2]);
    mat[i1] = s;
    mat[i2] = s;
  });
}

// Build list of unordered degenerate orbital pairs (p <= q) with |e[p] - e[q]| <= kDegTol (always includes p == q).
std::vector<int> build_deg_pairs(const double* e, int n) {
  std::vector<int> pairs;
  pairs.reserve(static_cast<std::size_t>(2 * n));
  for (int p = 0; p < n; ++p)
    for (int q = p; q < n; ++q)
      if (std::fabs(e[p] - e[q]) <= kDegTol) {
        pairs.push_back(p);
        pairs.push_back(q);
      }
  return pairs;
}

// Fill non-degenerate entries of symmetric P (n x n) via exact Ward identity:
//   P[p, q] = -(M[p, q] - M[q, p]) / (e[p] - e[q])  for |e[p] - e[q]| > kDegTol,
// while leaving degenerate-cluster entries (|e[p] - e[q]| <= kDegTol, already computed directly) untouched.
void fill_ward_offdiag(Device& dev, int n, const double* d_e, const double* d_m, double* d_p) {
  const i64 n64 = n;
  parallel_for(dev, n64 * n64, [=] __device__(i64 idx) {
    const i64 p = idx % n64, q = idx / n64;
    const double de = d_e[p] - d_e[q];
    if (fabs(de) <= kDegTol) return;
    d_p[idx] = -(d_m[p + n64 * q] - d_m[q + n64 * p]) / de;
  });
}

// Accumulate one frequency node's dRPA ground-state contribution for a single spin channel (spin_weight = 4 for RKS,
// 2 for UKS). Reuses d_wcb (Wc0 @ B0), d_t1, d_t2 (5 total nbuf buffers).
void drpa_accum_spin_node(Device& dev, bool use_direct, int naux, int noc, int nv, double scale, double spin_weight,
                          const double* d_b0, const double* d_chi0, const double* d_gr, const double* d_gi,
                          const double* d_wc0, double* d_wcb, double* d_t1, double* d_t2, double* d_p0_oo,
                          double* d_p0_vv, double* d_gam0) {
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64, nbuf = naux64 * nov;
  const i64 npo = naux64 * noc64, npv = naux64 * nv64;

  // Wc0_B0 = B0_cm @ Wc0 (col-major nov x naux)
  grad_gemm(dev, use_direct, 'N', 'N', static_cast<int>(nov), naux, naux, 1.0, d_b0, static_cast<int>(nov), d_wc0,
            naux, 0.0, d_wcb, static_cast<int>(nov));

  // Gam0 += scale * Wc0_B0 * chi0; real part X_r, Y_r into d_t1, d_t2 for P0_vv
  parallel_for(dev, nbuf, [=] __device__(i64 idx) {
    const i64 ia = idx % nov;
    const double wb = d_wcb[idx];
    const double gr = d_gr[ia];
    d_gam0[idx] += scale * wb * d_chi0[ia];
    d_t1[idx] = d_b0[idx] * gr;
    d_t2[idx] = wb * gr;
  });
  grad_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(npo), -spin_weight * scale, d_t2, nv, d_t1, nv, 1.0,
            d_p0_vv, nv);

  // Real part transposed directly to (naux * nv, noc) for P0_oo
  parallel_for(dev, nbuf, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    const i64 ia = a + nv64 * i;
    const double gr = d_gr[ia];
    const i64 dst = (a + nv64 * p) + npv * i;
    d_t1[dst] = d_b0[idx] * gr;
    d_t2[dst] = d_wcb[idx] * gr;
  });
  grad_gemm(dev, use_direct, 'T', 'N', noc, noc, static_cast<int>(npv), +spin_weight * scale, d_t2,
            static_cast<int>(npv), d_t1, static_cast<int>(npv), 1.0, d_p0_oo, noc);

  // Imag part X_i, Y_i for P0_vv (+spin_weight * scale)
  parallel_for(dev, nbuf, [=] __device__(i64 idx) {
    const i64 ia = idx % nov;
    const double gi = d_gi[ia];
    d_t1[idx] = d_b0[idx] * gi;
    d_t2[idx] = d_wcb[idx] * gi;
  });
  grad_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(npo), +spin_weight * scale, d_t2, nv, d_t1, nv, 1.0,
            d_p0_vv, nv);

  // Imag part transposed directly to (naux * nv, noc) for P0_oo (-spin_weight * scale)
  parallel_for(dev, nbuf, [=] __device__(i64 idx) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 i = r % noc64;
    const i64 p = r / noc64;
    const i64 ia = a + nv64 * i;
    const double gi = d_gi[ia];
    const i64 dst = (a + nv64 * p) + npv * i;
    d_t1[dst] = d_b0[idx] * gi;
    d_t2[dst] = d_wcb[idx] * gi;
  });
  grad_gemm(dev, use_direct, 'T', 'N', noc, noc, static_cast<int>(npv), -spin_weight * scale, d_t2,
            static_cast<int>(npv), d_t1, static_cast<int>(npv), 1.0, d_p0_oo, noc);
}

// Sparse degenerate-cluster reduction kernels for mp2_grad_density (1 block per degenerate pair, 256 threads).
constexpr int kRedThreads = 256;

__global__ __launch_bounds__(kRedThreads) void mp2_deg_vv_kernel(int noc, int nv, int k0, int nb, double alpha,
                                                                 double beta, int reg_mode, double reg_param,
                                                                 const double* eo, const double* ev, const double* g,
                                                                 const int* pairs, int npairs, double* p0_vv) {
  __shared__ double sh[kRedThreads];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int a = pairs[2 * pid], ap = pairs[2 * pid + 1];
  const i64 nv64 = nv, noc64 = noc, nov = noc64 * nv64;
  const i64 tot = static_cast<i64>(nb) * noc64 * nv64;
  double acc = 0.0;
  for (i64 idx = threadIdx.x; idx < tot; idx += kRedThreads) {
    const i64 b = idx % nv64;
    const i64 r = idx / nv64;
    const i64 j = r % noc64;
    const i64 dk = r / noc64;
    const int k = k0 + static_cast<int>(dk);
    const double d1 = ev[a] + ev[b] - eo[j] - eo[k];
    const double d2 = ev[ap] + ev[b] - eo[j] - eo[k];
    const double w1 = reg_w1(reg_mode, reg_param, d1, d2);
    const double g1 = g[(a + nv64 * j) + nov * (b + nv64 * dk)];
    const double g2_dir = g[(ap + nv64 * j) + nov * (b + nv64 * dk)];
    const double g2_ex = g[(b + nv64 * j) + nov * (ap + nv64 * dk)];
    acc += w1 * g1 * (alpha * g2_dir - beta * g2_ex);
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kRedThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = -2.0 * sh[0];
    p0_vv[a + nv64 * ap] += val;
    if (a != ap) p0_vv[ap + nv64 * a] += val;
  }
}

__global__ __launch_bounds__(kRedThreads) void mp2_deg_oo_kernel(int noc, int nv, int k0, int nb, double alpha,
                                                                 double beta, int reg_mode, double reg_param,
                                                                 const double* eo, const double* ev, const double* g,
                                                                 const int* pairs, int npairs, double* p0_oo) {
  __shared__ double sh[kRedThreads];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int j = pairs[2 * pid], jp = pairs[2 * pid + 1];
  const i64 nv64 = nv, noc64 = noc, nov = noc64 * nv64;
  const i64 tot = static_cast<i64>(nb) * nv64 * nv64;
  double acc = 0.0;
  for (i64 idx = threadIdx.x; idx < tot; idx += kRedThreads) {
    const i64 a = idx % nv64;
    const i64 r = idx / nv64;
    const i64 b = r % nv64;
    const i64 dk = r / nv64;
    const int k = k0 + static_cast<int>(dk);
    const double d1 = ev[a] + ev[b] - eo[j] - eo[k];
    const double d2 = ev[a] + ev[b] - eo[jp] - eo[k];
    const double w1 = reg_w1(reg_mode, reg_param, d1, d2);
    const double g1 = g[(a + nv64 * j) + nov * (b + nv64 * dk)];
    const double g2_dir = g[(a + nv64 * jp) + nov * (b + nv64 * dk)];
    const double g2_ex = g[(b + nv64 * jp) + nov * (a + nv64 * dk)];
    acc += w1 * g1 * (alpha * g2_dir - beta * g2_ex);
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kRedThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = +2.0 * sh[0];
    p0_oo[j + noc64 * jp] += val;
    if (j != jp) p0_oo[jp + noc64 * j] += val;
  }
}

// Sparse degenerate-cluster reduction kernels for UKS opposite-spin alpha-beta RI-MP2.
// G layout: col-major (noc_b * nv_b) x (nb_a * nv_a): G[(b + nv_b * j) + nov_b * (a + nv_a * di)].
__global__ __launch_bounds__(kRedThreads) void mp2_os_deg_va_kernel(int noc_b, int nv_a, int nv_b, int i0, int bi,
                                                                    double c_os, int reg_mode, double reg_param,
                                                                    const double* eo_a, const double* ev_a,
                                                                    const double* eo_b, const double* ev_b,
                                                                    const double* g, const int* pairs, int npairs,
                                                                    double* p0_vv_a) {
  __shared__ double sh[kRedThreads];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int a = pairs[2 * pid], ap = pairs[2 * pid + 1];
  const i64 nva = nv_a, nvb = nv_b, nob = noc_b, nov_b = nob * nvb;
  const i64 tot = static_cast<i64>(bi) * nov_b;
  double acc = 0.0;
  for (i64 idx = threadIdx.x; idx < tot; idx += kRedThreads) {
    const i64 jb = idx % nov_b;
    const i64 di = idx / nov_b;
    const i64 b = jb % nvb, j = jb / nvb;
    const int i = i0 + static_cast<int>(di);
    const double d1 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[j];
    const double d2 = ev_a[ap] + ev_b[b] - eo_a[i] - eo_b[j];
    const double w1 = reg_w1(reg_mode, reg_param, d1, d2);
    acc += w1 * g[jb + nov_b * (a + nva * di)] * g[jb + nov_b * (ap + nva * di)];
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kRedThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = -c_os * sh[0];
    p0_vv_a[a + nva * ap] += val;
    if (a != ap) p0_vv_a[ap + nva * a] += val;
  }
}

__global__ __launch_bounds__(kRedThreads) void mp2_os_deg_vb_kernel(int noc_b, int nv_a, int nv_b, int i0, int bi,
                                                                    double c_os, int reg_mode, double reg_param,
                                                                    const double* eo_a, const double* ev_a,
                                                                    const double* eo_b, const double* ev_b,
                                                                    const double* g, const int* pairs, int npairs,
                                                                    double* p0_vv_b) {
  __shared__ double sh[kRedThreads];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int b = pairs[2 * pid], bp = pairs[2 * pid + 1];
  const i64 nva = nv_a, nvb = nv_b, nob = noc_b, nov_b = nob * nvb;
  const i64 tot = static_cast<i64>(bi) * nva * nob;
  double acc = 0.0;
  for (i64 idx = threadIdx.x; idx < tot; idx += kRedThreads) {
    const i64 a = idx % nva;
    const i64 r = idx / nva;
    const i64 j = r % nob;
    const i64 di = r / nob;
    const int i = i0 + static_cast<int>(di);
    const double d1 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[j];
    const double d2 = ev_a[a] + ev_b[bp] - eo_a[i] - eo_b[j];
    const double w1 = reg_w1(reg_mode, reg_param, d1, d2);
    const i64 col = a + nva * di;
    acc += w1 * g[(b + nvb * j) + nov_b * col] * g[(bp + nvb * j) + nov_b * col];
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kRedThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = -c_os * sh[0];
    p0_vv_b[b + nvb * bp] += val;
    if (b != bp) p0_vv_b[bp + nvb * b] += val;
  }
}

__global__ __launch_bounds__(kRedThreads) void mp2_os_deg_ob_kernel(int noc_b, int nv_a, int nv_b, int i0, int bi,
                                                                    double c_os, int reg_mode, double reg_param,
                                                                    const double* eo_a, const double* ev_a,
                                                                    const double* eo_b, const double* ev_b,
                                                                    const double* g, const int* pairs, int npairs,
                                                                    double* p0_oo_b) {
  __shared__ double sh[kRedThreads];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int j = pairs[2 * pid], jp = pairs[2 * pid + 1];
  const i64 nva = nv_a, nvb = nv_b, nob = noc_b, nov_b = nob * nvb;
  const i64 tot = static_cast<i64>(bi) * nva * nvb;
  double acc = 0.0;
  for (i64 idx = threadIdx.x; idx < tot; idx += kRedThreads) {
    const i64 b = idx % nvb;
    const i64 r = idx / nvb;
    const i64 a = r % nva;
    const i64 di = r / nva;
    const int i = i0 + static_cast<int>(di);
    const double d1 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[j];
    const double d2 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[jp];
    const double w1 = reg_w1(reg_mode, reg_param, d1, d2);
    const i64 col = a + nva * di;
    acc += w1 * g[(b + nvb * j) + nov_b * col] * g[(b + nvb * jp) + nov_b * col];
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kRedThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = +c_os * sh[0];
    p0_oo_b[j + nob * jp] += val;
    if (j != jp) p0_oo_b[jp + nob * j] += val;
  }
}

__global__ __launch_bounds__(kRedThreads) void mp2_os_deg_oa_kernel(int noc_a, int noc_b, int nv_a, int nv_b, int i0,
                                                                    int bi, double c_os, int reg_mode, double reg_param,
                                                                    const double* eo_a, const double* ev_a,
                                                                    const double* eo_b, const double* ev_b,
                                                                    const double* g, const int* pairs, int npairs,
                                                                    double* p0_oo_a) {
  __shared__ double sh[kRedThreads];
  const int pid = blockIdx.x;
  if (pid >= npairs) return;
  const int i = pairs[2 * pid], ip = pairs[2 * pid + 1];
  if (i < i0 || i >= i0 + bi || ip < i0 || ip >= i0 + bi) return;
  const int di = i - i0, dip = ip - i0;
  const i64 noa = noc_a, nva = nv_a, nvb = nv_b, nob = noc_b, nov_b = nob * nvb;
  const i64 tot = nva * nov_b;
  double acc = 0.0;
  for (i64 idx = threadIdx.x; idx < tot; idx += kRedThreads) {
    const i64 jb = idx % nov_b;
    const i64 a = idx / nov_b;
    const i64 b = jb % nvb, j = jb / nvb;
    const double d1 = ev_a[a] + ev_b[b] - eo_a[i] - eo_b[j];
    const double d2 = ev_a[a] + ev_b[b] - eo_a[ip] - eo_b[j];
    const double w1 = reg_w1(reg_mode, reg_param, d1, d2);
    acc += w1 * g[jb + nov_b * (a + nva * di)] * g[jb + nov_b * (a + nva * dip)];
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kRedThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double val = +c_os * sh[0];
    p0_oo_a[i + noa * ip] += val;
    if (i != ip) p0_oo_a[ip + noa * i] += val;
  }
}

}  // namespace

void drpa_grad_density(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                       const double* ev, const double* omegas, const double* weights, int nomega, double* p0_oo,
                       double* p0_vv, double* gam0) {
  if (noc > 0) std::memset(p0_oo, 0, static_cast<std::size_t>(noc) * noc * sizeof(double));
  if (nv > 0) std::memset(p0_vv, 0, static_cast<std::size_t>(nv) * nv * sizeof(double));
  if (naux > 0 && noc > 0 && nv > 0)
    std::memset(gam0, 0, static_cast<std::size_t>(naux) * noc * nv * sizeof(double));
  if (naux <= 0 || noc <= 0 || nv <= 0 || nomega <= 0) return;

  ScopedFp64Emu emu(dev);
  const bool use_direct = (dev.gemm_emulation_mode() != 0);
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64, nbuf = naux64 * nov;
  const i64 nnaux = naux64 * naux64, noo = noc64 * noc64, nvv = nv64 * nv64;

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_eo = ar.alloc<double>(noc64);
  double* d_ev = ar.alloc<double>(nv64);
  dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc64) * sizeof(double));
  dev.upload(d_ev, ev, static_cast<std::size_t>(nv64) * sizeof(double));

  double* d_p0_oo = ar.alloc_zero<double>(noo);
  double* d_p0_vv = ar.alloc_zero<double>(nvv);
  double* d_chi0 = ar.alloc<double>(nov);
  double* d_gr = ar.alloc<double>(nov);
  double* d_gi = ar.alloc<double>(nov);
  double* d_pi0 = ar.alloc<double>(nnaux);
  double* d_m0 = ar.alloc<double>(nnaux);
  double* d_wc0 = ar.alloc<double>(nnaux);
  double* d_work = ar.alloc<double>(nnaux);

  const std::size_t buf_bytes = static_cast<std::size_t>(nbuf) * sizeof(double);
  LDFT_REQUIRE(5ULL * buf_bytes <= (ar.capacity() - ar.used()),
               "gto_rpa_grad: insufficient GPU arena for drpa_grad_density (" << (5.0 * buf_bytes / (1ULL << 30))
                                                                              << " GiB needed)");
  double* d_b0 = ar.alloc<double>(nbuf);
  double* d_gam0 = ar.alloc_zero<double>(nbuf);
  double* d_wcb = ar.alloc<double>(nbuf);
  double* d_t1 = ar.alloc<double>(nbuf);
  double* d_t2 = ar.alloc<double>(nbuf);
  dev.upload(d_b0, b0_ia, buf_bytes);

  for (int iw = 0; iw < nomega; ++iw) {
    const double w = omegas[iw], w2 = w * w, scale = weights[iw] / kTwoPi;
    parallel_for(dev, nov, [=] __device__(i64 ia) {
      const i64 a = ia % nv64, i = ia / nv64;
      const double d = d_ev[a] - d_eo[i];
      const double inv_den = 1.0 / (d * d + w2);
      d_chi0[ia] = 4.0 * d * inv_den;
      d_gr[ia] = d * inv_den;
      d_gi[ia] = w * inv_den;
    });
    parallel_for(dev, nbuf, [=] __device__(i64 idx) { d_t1[idx] = d_b0[idx] * d_chi0[idx % nov]; });
    grad_gemm(dev, use_direct, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, d_b0, static_cast<int>(nov), d_t1,
              static_cast<int>(nov), 0.0, d_pi0, naux);
    invert_spd_and_wc0(dev, use_direct, naux, d_pi0, d_work, d_m0, d_wc0);
    drpa_accum_spin_node(dev, use_direct, naux, noc, nv, scale, 4.0, d_b0, d_chi0, d_gr, d_gi, d_wc0, d_wcb, d_t1, d_t2,
                         d_p0_oo, d_p0_vv, d_gam0);
  }

  symmetrize_inplace(dev, noc, d_p0_oo);
  symmetrize_inplace(dev, nv, d_p0_vv);
  dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
  dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
  dev.download(gam0, d_gam0, buf_bytes);
}

void drpa_grad_density_uks(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                           const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                           const double* ev_b, const double* omegas, const double* weights, int nomega,
                           double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b,
                           double* gam0_b) {
  if (noc_a > 0 && p0_oo_a) std::memset(p0_oo_a, 0, static_cast<std::size_t>(noc_a) * noc_a * sizeof(double));
  if (nv_a > 0 && p0_vv_a) std::memset(p0_vv_a, 0, static_cast<std::size_t>(nv_a) * nv_a * sizeof(double));
  if (naux > 0 && noc_a > 0 && nv_a > 0 && gam0_a)
    std::memset(gam0_a, 0, static_cast<std::size_t>(naux) * noc_a * nv_a * sizeof(double));
  if (noc_b > 0 && p0_oo_b) std::memset(p0_oo_b, 0, static_cast<std::size_t>(noc_b) * noc_b * sizeof(double));
  if (nv_b > 0 && p0_vv_b) std::memset(p0_vv_b, 0, static_cast<std::size_t>(nv_b) * nv_b * sizeof(double));
  if (naux > 0 && noc_b > 0 && nv_b > 0 && gam0_b)
    std::memset(gam0_b, 0, static_cast<std::size_t>(naux) * noc_b * nv_b * sizeof(double));

  const bool has_a = (noc_a > 0 && nv_a > 0 && b0_a != nullptr);
  const bool has_b = (noc_b > 0 && nv_b > 0 && b0_b != nullptr);
  if (naux <= 0 || nomega <= 0 || (!has_a && !has_b)) return;

  ScopedFp64Emu emu(dev);
  const bool use_direct = (dev.gemm_emulation_mode() != 0);
  const i64 naux64 = naux, nnaux = naux64 * naux64;
  const int nocs[2] = {has_a ? noc_a : 0, has_b ? noc_b : 0};
  const int nvs[2] = {has_a ? nv_a : 0, has_b ? nv_b : 0};
  const i64 novs[2] = {static_cast<i64>(nocs[0]) * nvs[0], static_cast<i64>(nocs[1]) * nvs[1]};
  const i64 nbufs[2] = {naux64 * novs[0], naux64 * novs[1]};
  const i64 nbuf_max = std::max(nbufs[0], nbufs[1]);

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double *d_eo[2] = {nullptr, nullptr}, *d_ev[2] = {nullptr, nullptr};
  double *d_p0_oo[2] = {nullptr, nullptr}, *d_p0_vv[2] = {nullptr, nullptr};
  double *d_chi0[2] = {nullptr, nullptr}, *d_gr[2] = {nullptr, nullptr}, *d_gi[2] = {nullptr, nullptr};
  double *d_b0[2] = {nullptr, nullptr}, *d_gam0[2] = {nullptr, nullptr};
  const double* h_eo[2] = {eo_a, eo_b};
  const double* h_ev[2] = {ev_a, ev_b};
  const double* h_b0[2] = {b0_a, b0_b};

  for (int sp = 0; sp < 2; ++sp) {
    if (novs[sp] <= 0) continue;
    d_eo[sp] = ar.alloc<double>(nocs[sp]);
    d_ev[sp] = ar.alloc<double>(nvs[sp]);
    dev.upload(d_eo[sp], h_eo[sp], static_cast<std::size_t>(nocs[sp]) * sizeof(double));
    dev.upload(d_ev[sp], h_ev[sp], static_cast<std::size_t>(nvs[sp]) * sizeof(double));
    d_p0_oo[sp] = ar.alloc_zero<double>(static_cast<i64>(nocs[sp]) * nocs[sp]);
    d_p0_vv[sp] = ar.alloc_zero<double>(static_cast<i64>(nvs[sp]) * nvs[sp]);
    d_chi0[sp] = ar.alloc<double>(novs[sp]);
    d_gr[sp] = ar.alloc<double>(novs[sp]);
    d_gi[sp] = ar.alloc<double>(novs[sp]);
    d_b0[sp] = ar.alloc<double>(nbufs[sp]);
    d_gam0[sp] = ar.alloc_zero<double>(nbufs[sp]);
    dev.upload(d_b0[sp], h_b0[sp], static_cast<std::size_t>(nbufs[sp]) * sizeof(double));
  }

  double* d_pi0 = ar.alloc<double>(nnaux);
  double* d_m0 = ar.alloc<double>(nnaux);
  double* d_wc0 = ar.alloc<double>(nnaux);
  double* d_work = ar.alloc<double>(nnaux);
  double* d_wcb = ar.alloc<double>(nbuf_max);
  double* d_t1 = ar.alloc<double>(nbuf_max);
  double* d_t2 = ar.alloc<double>(nbuf_max);

  for (int iw = 0; iw < nomega; ++iw) {
    const double w = omegas[iw], w2 = w * w, scale = weights[iw] / kTwoPi;
    bool first = true;
    for (int sp = 0; sp < 2; ++sp) {
      if (novs[sp] <= 0) continue;
      const i64 nv64 = nvs[sp], nov = novs[sp];
      const double *eo_p = d_eo[sp], *ev_p = d_ev[sp];
      double *ch_p = d_chi0[sp], *gr_p = d_gr[sp], *gi_p = d_gi[sp];
      parallel_for(dev, nov, [=] __device__(i64 ia) {
        const i64 a = ia % nv64, i = ia / nv64;
        const double d = ev_p[a] - eo_p[i];
        const double inv_den = 1.0 / (d * d + w2);
        ch_p[ia] = 2.0 * d * inv_den;
        gr_p[ia] = d * inv_den;
        gi_p[ia] = w * inv_den;
      });
      const double* b0_p = d_b0[sp];
      parallel_for(dev, nbufs[sp], [=] __device__(i64 idx) { d_t1[idx] = b0_p[idx] * ch_p[idx % nov]; });
      grad_gemm(dev, use_direct, 'T', 'N', naux, naux, static_cast<int>(nov), 1.0, b0_p, static_cast<int>(nov), d_t1,
                static_cast<int>(nov), first ? 0.0 : 1.0, d_pi0, naux);
      first = false;
    }
    invert_spd_and_wc0(dev, use_direct, naux, d_pi0, d_work, d_m0, d_wc0);
    for (int sp = 0; sp < 2; ++sp) {
      if (novs[sp] <= 0) continue;
      drpa_accum_spin_node(dev, use_direct, naux, nocs[sp], nvs[sp], scale, 2.0, d_b0[sp], d_chi0[sp], d_gr[sp],
                           d_gi[sp], d_wc0, d_wcb, d_t1, d_t2, d_p0_oo[sp], d_p0_vv[sp], d_gam0[sp]);
    }
  }

  double* h_po[2] = {p0_oo_a, p0_oo_b};
  double* h_pv[2] = {p0_vv_a, p0_vv_b};
  double* h_g0[2] = {gam0_a, gam0_b};
  for (int sp = 0; sp < 2; ++sp) {
    if (novs[sp] <= 0) continue;
    symmetrize_inplace(dev, nocs[sp], d_p0_oo[sp]);
    symmetrize_inplace(dev, nvs[sp], d_p0_vv[sp]);
    dev.download(h_po[sp], d_p0_oo[sp], static_cast<std::size_t>(nocs[sp]) * nocs[sp] * sizeof(double));
    dev.download(h_pv[sp], d_p0_vv[sp], static_cast<std::size_t>(nvs[sp]) * nvs[sp] * sizeof(double));
    dev.download(h_g0[sp], d_gam0[sp], static_cast<std::size_t>(nbufs[sp]) * sizeof(double));
  }
}

void mp2_grad_density(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                      const double* ev, double c_os, double c_ss, int reg_mode, double reg_param, double* p0_oo,
                      double* p0_vv, double* gam0, int max_tile_mb) {
  if (noc > 0) std::memset(p0_oo, 0, static_cast<std::size_t>(noc) * noc * sizeof(double));
  if (nv > 0) std::memset(p0_vv, 0, static_cast<std::size_t>(nv) * nv * sizeof(double));
  if (naux > 0 && noc > 0 && nv > 0)
    std::memset(gam0, 0, static_cast<std::size_t>(naux) * noc * nv * sizeof(double));
  const double alpha = c_os + c_ss, beta = c_ss;
  if (naux <= 0 || noc <= 0 || nv <= 0 || (alpha == 0.0 && beta == 0.0)) return;
  LDFT_REQUIRE(reg_mode >= 0 && reg_mode <= 3, "gto_rpa_grad: invalid reg_mode " << reg_mode);

  ScopedFp64Emu emu(dev);
  const bool use_direct = (dev.gemm_emulation_mode() != 0);
  const i64 naux64 = naux, noc64 = noc, nv64 = nv;
  const i64 nov = noc64 * nv64, nbuf = naux64 * nov;
  const i64 noo = noc64 * noc64, nvv = nv64 * nv64;
  const i64 slice_elems = noc64 * nv64 * nv64;
  const std::size_t slice_bytes = static_cast<std::size_t>(slice_elems) * sizeof(double);
  const std::size_t buf_bytes = static_cast<std::size_t>(nbuf) * sizeof(double);

  const auto deg_o = build_deg_pairs(eo_act, noc);
  const auto deg_v = build_deg_pairs(ev, nv);
  const int n_deg_o = static_cast<int>(deg_o.size() / 2);
  const int n_deg_v = static_cast<int>(deg_v.size() / 2);

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_eo = ar.alloc<double>(noc64);
  double* d_ev = ar.alloc<double>(nv64);
  dev.upload(d_eo, eo_act, static_cast<std::size_t>(noc64) * sizeof(double));
  dev.upload(d_ev, ev, static_cast<std::size_t>(nv64) * sizeof(double));
  int* d_deg_o = ar.alloc<int>(std::max<std::size_t>(1, deg_o.size()));
  int* d_deg_v = ar.alloc<int>(std::max<std::size_t>(1, deg_v.size()));
  if (!deg_o.empty()) dev.upload(d_deg_o, deg_o.data(), deg_o.size() * sizeof(int));
  if (!deg_v.empty()) dev.upload(d_deg_v, deg_v.data(), deg_v.size() * sizeof(int));

  double* d_p0_oo = ar.alloc_zero<double>(noo);
  double* d_p0_vv = ar.alloc_zero<double>(nvv);
  double* d_b0_raw = ar.alloc<double>(nbuf);
  double* d_b0_oc = ar.alloc<double>(nbuf);
  double* d_gam0_oc = ar.alloc_zero<double>(nbuf);
  dev.upload(d_b0_raw, b0_ia, buf_bytes);
  transpose_pia_to_oc(dev, naux, noc, nv, d_b0_raw, d_b0_oc);

  // Tile over k in [0, noc) using only 2 tile buffers (G_blk and tt_blk).
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t res = use_direct ? (64ULL << 20) : std::min<std::size_t>(avail / 4, 384ULL << 20);
  std::size_t usable = avail > res ? (avail - res) : (avail / 2);
  if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);
  LDFT_REQUIRE(2ULL * slice_bytes <= avail,
               "gto_rpa_grad: insufficient GPU arena for mp2_grad_density (" << (2.0 * slice_bytes / (1ULL << 30))
                                                                             << " GiB needed for bk=1)");
  const int bk = std::min(noc, std::max(1, static_cast<int>(usable / (2ULL * slice_bytes))));
  const i64 tile_elems = static_cast<i64>(bk) * slice_elems;
  {
    ArenaScope sc_tile(ar);
    double* d_g = ar.alloc<double>(tile_elems);
    double* d_tt = ar.alloc<double>(tile_elems);
    for (int k0 = 0; k0 < noc; k0 += bk) {
      const int nb = std::min(bk, noc - k0);
      const i64 blk_off = static_cast<i64>(k0) * naux64 * nv64;
      // G[(a + nv*j) + nov*(b + nv*dk)] = (j a | k b)
      grad_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov), nb * nv, naux, 1.0, d_b0_oc, naux,
                d_b0_oc + blk_off, naux, 0.0, d_g, static_cast<int>(nov));
      // Build tt_blk[(a + nv*j) + nov*(b + nv*dk)] = -w(D) * (alpha * g_dir - beta * g_ex)
      const i64 tot = static_cast<i64>(nb) * slice_elems;
      const double* gp = d_g;
      double* ttp = d_tt;
      parallel_for(dev, tot, [=] __device__(i64 idx) {
        const i64 ja = idx % nov;
        const i64 kb = idx / nov;
        const i64 a = ja % nv64, j = ja / nv64;
        const i64 b = kb % nv64, dk = kb / nv64;
        const double d = d_ev[a] + d_ev[b] - d_eo[j] - d_eo[k0 + dk];
        const double w = reg_w(reg_mode, reg_param, d);
        const double g_dir = gp[idx];
        const double g_ex = gp[(b + nv64 * j) + nov * (a + nv64 * dk)];
        ttp[idx] = -w * (alpha * g_dir - beta * g_ex);
      });
      // Gamma0_oc[:, k0:k1] = 2 * B0_oc @ tt_blk
      grad_gemm(dev, use_direct, 'N', 'N', naux, nb * nv, static_cast<int>(nov), 2.0, d_b0_oc, naux, d_tt,
                static_cast<int>(nov), 0.0, d_gam0_oc + blk_off, naux);
      // Sparse degenerate-cluster entries of P0_vv and P0_oo (including diagonal)
      if (n_deg_v > 0) {
        mp2_deg_vv_kernel<<<n_deg_v, kRedThreads, 0, dev.stream()>>>(noc, nv, k0, nb, alpha, beta, reg_mode, reg_param,
                                                                     d_eo, d_ev, d_g, d_deg_v, n_deg_v, d_p0_vv);
        LDFT_CUDA(gpuGetLastError());
      }
      if (n_deg_o > 0) {
        mp2_deg_oo_kernel<<<n_deg_o, kRedThreads, 0, dev.stream()>>>(noc, nv, k0, nb, alpha, beta, reg_mode, reg_param,
                                                                     d_eo, d_ev, d_g, d_deg_o, n_deg_o, d_p0_oo);
        LDFT_CUDA(gpuGetLastError());
      }
    }
  }

  // Exact Ward identity for all non-degenerate off-diagonal entries of P0_oo and P0_vv:
  //   X = B0_oc^T @ Gam0_oc  ((naux*nv) x noc -> noc x noc)
  //   Y = B0_raw @ Gam0_raw^T (nv x (naux*noc) -> nv x nv)
  double* d_gam0_raw = ar.alloc<double>(nbuf);
  transpose_oc_to_pia(dev, naux, noc, nv, d_gam0_oc, d_gam0_raw);
  {
    ArenaScope sc_w(ar);
    double* d_x = ar.alloc<double>(noo);
    double* d_y = ar.alloc<double>(nvv);
    grad_gemm(dev, use_direct, 'T', 'N', noc, noc, static_cast<int>(naux64 * nv64), 1.0, d_b0_oc,
              static_cast<int>(naux64 * nv64), d_gam0_oc, static_cast<int>(naux64 * nv64), 0.0, d_x, noc);
    grad_gemm(dev, use_direct, 'N', 'T', nv, nv, static_cast<int>(naux64 * noc64), 1.0, d_b0_raw, nv, d_gam0_raw, nv,
              0.0, d_y, nv);
    fill_ward_offdiag(dev, noc, d_eo, d_x, d_p0_oo);
    fill_ward_offdiag(dev, nv, d_ev, d_y, d_p0_vv);
  }

  symmetrize_inplace(dev, noc, d_p0_oo);
  symmetrize_inplace(dev, nv, d_p0_vv);
  dev.download(p0_oo, d_p0_oo, static_cast<std::size_t>(noo) * sizeof(double));
  dev.download(p0_vv, d_p0_vv, static_cast<std::size_t>(nvv) * sizeof(double));
  dev.download(gam0, d_gam0_raw, buf_bytes);
}

void mp2_os_ab_grad_density(Device& dev, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                            const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                            const double* ev_b, double c_os, int reg_mode, double reg_param, double* p0_oo_a,
                            double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b, double* gam0_b,
                            int max_tile_mb) {
  if (noc_a > 0 && p0_oo_a) std::memset(p0_oo_a, 0, static_cast<std::size_t>(noc_a) * noc_a * sizeof(double));
  if (nv_a > 0 && p0_vv_a) std::memset(p0_vv_a, 0, static_cast<std::size_t>(nv_a) * nv_a * sizeof(double));
  if (naux > 0 && noc_a > 0 && nv_a > 0 && gam0_a)
    std::memset(gam0_a, 0, static_cast<std::size_t>(naux) * noc_a * nv_a * sizeof(double));
  if (noc_b > 0 && p0_oo_b) std::memset(p0_oo_b, 0, static_cast<std::size_t>(noc_b) * noc_b * sizeof(double));
  if (nv_b > 0 && p0_vv_b) std::memset(p0_vv_b, 0, static_cast<std::size_t>(nv_b) * nv_b * sizeof(double));
  if (naux > 0 && noc_b > 0 && nv_b > 0 && gam0_b)
    std::memset(gam0_b, 0, static_cast<std::size_t>(naux) * noc_b * nv_b * sizeof(double));
  if (naux <= 0 || noc_a <= 0 || nv_a <= 0 || noc_b <= 0 || nv_b <= 0 || c_os == 0.0) return;
  LDFT_REQUIRE(reg_mode >= 0 && reg_mode <= 3, "gto_rpa_grad: invalid reg_mode " << reg_mode);

  ScopedFp64Emu emu(dev);
  const bool use_direct = (dev.gemm_emulation_mode() != 0);
  const i64 naux64 = naux, noa = noc_a, nva = nv_a, nob = noc_b, nvb = nv_b;
  const i64 nov_a = noa * nva, nov_b = nob * nvb;
  const i64 nbuf_a = naux64 * nov_a, nbuf_b = naux64 * nov_b;
  const i64 slice_elems = nva * nov_b;
  const std::size_t slice_bytes = static_cast<std::size_t>(slice_elems) * sizeof(double);

  const auto deg_oa = build_deg_pairs(eo_a, noc_a);
  const auto deg_va = build_deg_pairs(ev_a, nv_a);
  const auto deg_ob = build_deg_pairs(eo_b, noc_b);
  const auto deg_vb = build_deg_pairs(ev_b, nv_b);

  // Compute contiguous degenerate cluster extents in eo_a so no tile splits an alpha-occupied degenerate shell.
  std::vector<int> cl_end(noc_a);
  for (int i = 0; i < noc_a; ++i) {
    int e = i + 1;
    for (int j = i + 1; j < noc_a; ++j)
      if (std::fabs(eo_a[j] - eo_a[i]) <= kDegTol) e = j + 1;
    cl_end[i] = e;
  }
  int max_cl = 1;
  for (int i = 0; i < noc_a; ++i) max_cl = std::max(max_cl, cl_end[i] - i);

  auto& ar = dev.arena();
  ArenaScope sc(ar);

  double* d_eoa = ar.alloc<double>(noa);
  double* d_eva = ar.alloc<double>(nva);
  double* d_eob = ar.alloc<double>(nob);
  double* d_evb = ar.alloc<double>(nvb);
  dev.upload(d_eoa, eo_a, static_cast<std::size_t>(noa) * sizeof(double));
  dev.upload(d_eva, ev_a, static_cast<std::size_t>(nva) * sizeof(double));
  dev.upload(d_eob, eo_b, static_cast<std::size_t>(nob) * sizeof(double));
  dev.upload(d_evb, ev_b, static_cast<std::size_t>(nvb) * sizeof(double));

  auto up_pairs = [&](const std::vector<int>& v) {
    int* p = ar.alloc<int>(std::max<std::size_t>(1, v.size()));
    if (!v.empty()) dev.upload(p, v.data(), v.size() * sizeof(int));
    return p;
  };
  int* d_deg_oa = up_pairs(deg_oa);
  int* d_deg_va = up_pairs(deg_va);
  int* d_deg_ob = up_pairs(deg_ob);
  int* d_deg_vb = up_pairs(deg_vb);

  double* d_p0_ooa = ar.alloc_zero<double>(noa * noa);
  double* d_p0_vva = ar.alloc_zero<double>(nva * nva);
  double* d_p0_oob = ar.alloc_zero<double>(nob * nob);
  double* d_p0_vvb = ar.alloc_zero<double>(nvb * nvb);
  double* d_b0a_raw = ar.alloc<double>(nbuf_a);
  double* d_b0b_raw = ar.alloc<double>(nbuf_b);
  double* d_b0a_oc = ar.alloc<double>(nbuf_a);
  double* d_b0b_oc = ar.alloc<double>(nbuf_b);
  double* d_g0a_oc = ar.alloc_zero<double>(nbuf_a);
  double* d_g0b_oc = ar.alloc_zero<double>(nbuf_b);
  dev.upload(d_b0a_raw, b0_a, static_cast<std::size_t>(nbuf_a) * sizeof(double));
  dev.upload(d_b0b_raw, b0_b, static_cast<std::size_t>(nbuf_b) * sizeof(double));
  transpose_pia_to_oc(dev, naux, noc_a, nv_a, d_b0a_raw, d_b0a_oc);
  transpose_pia_to_oc(dev, naux, noc_b, nv_b, d_b0b_raw, d_b0b_oc);

  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t res = use_direct ? (64ULL << 20) : std::min<std::size_t>(avail / 4, 384ULL << 20);
  std::size_t usable = avail > res ? (avail - res) : (avail / 2);
  if (max_tile_mb > 0) usable = std::min(usable, static_cast<std::size_t>(max_tile_mb) << 20);
  const int bi_cap = std::min(noc_a, std::max(max_cl, static_cast<int>(usable / (2ULL * slice_bytes))));
  LDFT_REQUIRE(2ULL * static_cast<std::size_t>(bi_cap) * slice_bytes <= avail,
               "gto_rpa_grad: insufficient GPU arena for mp2_os_ab_grad_density");
  {
    ArenaScope sc_tile(ar);
    double* d_g = ar.alloc<double>(static_cast<i64>(bi_cap) * slice_elems);
    double* d_t = ar.alloc<double>(static_cast<i64>(bi_cap) * slice_elems);
    int i0 = 0;
    while (i0 < noc_a) {
      int i1 = std::min(noc_a, i0 + bi_cap);
      // Do not split inside an alpha-occupied degenerate cluster.
      while (i1 < noc_a && i1 > i0 + 1 && std::fabs(eo_a[i1] - eo_a[i1 - 1]) <= kDegTol) --i1;
      if (i1 < cl_end[i0]) i1 = cl_end[i0];
      const int bi = i1 - i0;
      const i64 blk_off = static_cast<i64>(i0) * naux64 * nva;
      // G[(b + nv_b*j) + nov_b*(a + nv_a*di)] = (j_b b_b | i_a a_a)
      grad_gemm(dev, use_direct, 'T', 'N', static_cast<int>(nov_b), bi * nv_a, naux, 1.0, d_b0b_oc, naux,
                d_b0a_oc + blk_off, naux, 0.0, d_g, static_cast<int>(nov_b));
      const i64 tot = static_cast<i64>(bi) * slice_elems;
      const double* gp = d_g;
      double* tp = d_t;
      parallel_for(dev, tot, [=] __device__(i64 idx) {
        const i64 jb = idx % nov_b;
        const i64 ia = idx / nov_b;
        const i64 b = jb % nvb, j = jb / nvb;
        const i64 a = ia % nva, di = ia / nva;
        const double d = d_eva[a] + d_evb[b] - d_eoa[i0 + di] - d_eob[j];
        tp[idx] = -c_os * reg_w(reg_mode, reg_param, d) * gp[idx];
      });
      // gam0_a[:, i0:i1] = B0_b_oc @ T; gam0_b += B0_a_oc[:, i0:i1] @ T^T
      grad_gemm(dev, use_direct, 'N', 'N', naux, bi * nv_a, static_cast<int>(nov_b), 1.0, d_b0b_oc, naux, d_t,
                static_cast<int>(nov_b), 0.0, d_g0a_oc + blk_off, naux);
      grad_gemm(dev, use_direct, 'N', 'T', naux, static_cast<int>(nov_b), bi * nv_a, 1.0, d_b0a_oc + blk_off, naux, d_t,
                static_cast<int>(nov_b), 1.0, d_g0b_oc, naux);
      if (!deg_va.empty()) {
        mp2_os_deg_va_kernel<<<static_cast<int>(deg_va.size() / 2), kRedThreads, 0, dev.stream()>>>(
            noc_b, nv_a, nv_b, i0, bi, c_os, reg_mode, reg_param, d_eoa, d_eva, d_eob, d_evb, d_g, d_deg_va,
            static_cast<int>(deg_va.size() / 2), d_p0_vva);
        LDFT_CUDA(gpuGetLastError());
      }
      if (!deg_vb.empty()) {
        mp2_os_deg_vb_kernel<<<static_cast<int>(deg_vb.size() / 2), kRedThreads, 0, dev.stream()>>>(
            noc_b, nv_a, nv_b, i0, bi, c_os, reg_mode, reg_param, d_eoa, d_eva, d_eob, d_evb, d_g, d_deg_vb,
            static_cast<int>(deg_vb.size() / 2), d_p0_vvb);
        LDFT_CUDA(gpuGetLastError());
      }
      if (!deg_ob.empty()) {
        mp2_os_deg_ob_kernel<<<static_cast<int>(deg_ob.size() / 2), kRedThreads, 0, dev.stream()>>>(
            noc_b, nv_a, nv_b, i0, bi, c_os, reg_mode, reg_param, d_eoa, d_eva, d_eob, d_evb, d_g, d_deg_ob,
            static_cast<int>(deg_ob.size() / 2), d_p0_oob);
        LDFT_CUDA(gpuGetLastError());
      }
      if (!deg_oa.empty()) {
        mp2_os_deg_oa_kernel<<<static_cast<int>(deg_oa.size() / 2), kRedThreads, 0, dev.stream()>>>(
            noc_a, noc_b, nv_a, nv_b, i0, bi, c_os, reg_mode, reg_param, d_eoa, d_eva, d_eob, d_evb, d_g, d_deg_oa,
            static_cast<int>(deg_oa.size() / 2), d_p0_ooa);
        LDFT_CUDA(gpuGetLastError());
      }
      i0 = i1;
    }
  }

  // Exact Ward identity for all non-degenerate off-diagonal entries of P0_oo_{a,b} and P0_vv_{a,b}
  double* d_g0a_raw = ar.alloc<double>(nbuf_a);
  double* d_g0b_raw = ar.alloc<double>(nbuf_b);
  transpose_oc_to_pia(dev, naux, noc_a, nv_a, d_g0a_oc, d_g0a_raw);
  transpose_oc_to_pia(dev, naux, noc_b, nv_b, d_g0b_oc, d_g0b_raw);
  {
    ArenaScope sc_w(ar);
    const i64 n_sq = std::max(std::max(noa * noa, nob * nob), std::max(nva * nva, nvb * nvb));
    double* d_m = ar.alloc<double>(n_sq);
    grad_gemm(dev, use_direct, 'T', 'N', noc_a, noc_a, static_cast<int>(naux64 * nva), 1.0, d_b0a_oc,
              static_cast<int>(naux64 * nva), d_g0a_oc, static_cast<int>(naux64 * nva), 0.0, d_m, noc_a);
    fill_ward_offdiag(dev, noc_a, d_eoa, d_m, d_p0_ooa);
    grad_gemm(dev, use_direct, 'N', 'T', nv_a, nv_a, static_cast<int>(naux64 * noa), 1.0, d_b0a_raw, nv_a, d_g0a_raw,
              nv_a, 0.0, d_m, nv_a);
    fill_ward_offdiag(dev, nv_a, d_eva, d_m, d_p0_vva);
    grad_gemm(dev, use_direct, 'T', 'N', noc_b, noc_b, static_cast<int>(naux64 * nvb), 1.0, d_b0b_oc,
              static_cast<int>(naux64 * nvb), d_g0b_oc, static_cast<int>(naux64 * nvb), 0.0, d_m, noc_b);
    fill_ward_offdiag(dev, noc_b, d_eob, d_m, d_p0_oob);
    grad_gemm(dev, use_direct, 'N', 'T', nv_b, nv_b, static_cast<int>(naux64 * nob), 1.0, d_b0b_raw, nv_b, d_g0b_raw,
              nv_b, 0.0, d_m, nv_b);
    fill_ward_offdiag(dev, nv_b, d_evb, d_m, d_p0_vvb);
  }

  symmetrize_inplace(dev, noc_a, d_p0_ooa);
  symmetrize_inplace(dev, nv_a, d_p0_vva);
  symmetrize_inplace(dev, noc_b, d_p0_oob);
  symmetrize_inplace(dev, nv_b, d_p0_vvb);
  dev.download(p0_oo_a, d_p0_ooa, static_cast<std::size_t>(noa * noa) * sizeof(double));
  dev.download(p0_vv_a, d_p0_vva, static_cast<std::size_t>(nva * nva) * sizeof(double));
  dev.download(gam0_a, d_g0a_raw, static_cast<std::size_t>(nbuf_a) * sizeof(double));
  dev.download(p0_oo_b, d_p0_oob, static_cast<std::size_t>(nob * nob) * sizeof(double));
  dev.download(p0_vv_b, d_p0_vvb, static_cast<std::size_t>(nvb * nvb) * sizeof(double));
  dev.download(gam0_b, d_g0b_raw, static_cast<std::size_t>(nbuf_b) * sizeof(double));
}

}  // namespace ldft::gto
