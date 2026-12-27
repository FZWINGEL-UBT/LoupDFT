// Layer 3 (operators): XC on a molecular grid over a Gaussian basis (gto_grid.hpp).
#include "operators/gto_grid.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <numeric>
#include <type_traits>

#include "core/arena.hpp"
#include "core/phase_timer.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/ozaki_digits.cuh"
#if !defined(LDFT_HIP)
#include "numerics/ozaki_imma.cuh"
#endif
#include "operators/gto_rpa.hpp"
#include "operators/xc_generated.hpp"
#include "operators/xc_sr.hpp"
#include "operators/xc_sr_v7.hpp"

namespace ldft::gto {
namespace {

constexpr double kAoCut = 1e-15;  // shell extent: |value| and |gradient| of a Cartesian component below this
constexpr int kDefaultChunk = 4096;

// double-precision products: INT8 Ozaki scheme on cards with a weak FP64 unit (numerics/ozaki.hpp)
void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
          const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

bool v8_response(const GtoXc& xc) {
  return xc.kind == kGtoSrR2ScanItyhV7 && xc.mr_mode_xc == kV72MrLogRpa;
}

// RKS response: Phi D (NN) or Phi^T W (TN). In auto mode INT8 slice
// staging dominates if either the active AO or right panel is narrow,
// especially for long TN reductions. Keep the wide-panel Ozaki path.
bool response_dgemm(const GtoXc& xc, bool tn, int width) {
  if (!v8_response(xc) || width > (tn ? 128 : 80)) return false;
  const char* mode = std::getenv("LOUPDFT_OZAKI");
  return !mode || !*mode || std::atoi(mode) < 0;
}

// Only on the automatic common-window source path, never on a Z
// certificate or an explicit emulation/precision request. Tiny fields
// can share the split-K planes; use all eight signed digits there.
bool window_digits(Device& dev, const GtoXc& xc) {
  return xc.window_source && v8_response(xc) && ozaki_enabled(dev) && !dev.gemm_emulation_mode() &&
         !std::getenv("LOUPDFT_OZAKI_SLICES") && !std::getenv("LOUPDFT_OZAKI") && !std::getenv("LOUPDFT_NMR_EMU");
}

void response_gemm(Device& dev, const GtoXc& xc, char op, int na, int rows, const double* a, int lda,
                   const double* b, int ldb, double beta, double* c, int cols = 0) {
  const bool tn = op == 'T';
  const int m = tn ? na : rows, k = tn ? rows : na, n = cols ? cols : na;
  if (!tn && rows >= 4096 && na >= 32 && n >= 24 && std::min(na, n) <= 80 && window_digits(dev, xc) &&
      dgemm_ozaki(dev, op, 'N', m, n, k, 1., a, lda, b, ldb, beta, c, m, 8)) return;
  if (response_dgemm(xc, tn, std::min(na, n))) {
    gemm_batched(dev, op, 'N', m, n, k, 1.0, a, lda, 0, b, ldb, 0, beta, c, m, 0, 1);
    return;
  }
  gemm(dev, op, 'N', m, n, k, 1.0, a, lda, b, ldb, beta, c, m);
}

#if !defined(LDFT_HIP)
// Grid adjoint: reduce a warp's 8 x W occupied tile directly in FP64.
// The contiguous grid coordinate is the long reduction axis. A fixed
// split and ordered fold eliminate atomics and partial tensor rounding.
template <int W>
__global__ void occupied_projection(int m, int n, int k, const double* __restrict__ a,
                                    const double* __restrict__ b, double* __restrict__ out) {
  const int lane = threadIdx.x % 32, row = blockIdx.x * 16 + 8 * (threadIdx.x / 32);
  const int col = blockIdx.y * W;
  if (row >= m) return;
  double sums[8][W] = {};
#pragma unroll 1
  for (int l = blockIdx.z * 32 + lane; l < k; l += gridDim.z * 32) {
    double x[8], y[W];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = a[l + min(m - 1, row + i) * k];
#pragma unroll
    for (int j = 0; j < W; ++j) y[j] = b[l + min(n - 1, col + j) * k];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int j = 0; j < W; ++j) sums[i][j] += x[i] * y[j];
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < W; ++j) {
      double v = sums[i][j];
#pragma unroll
      for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
      if (!lane && row + i < m && col + j < n) out[row + i + m * (col + j + n * blockIdx.z)] = v;
    }
}
#endif

bool project_occupied(Device& dev, const GtoXc& xc, int m, int n, int k, const double* a,
                      const double* b, double* out) {
#if !defined(LDFT_HIP)
  if (n <= 40 && m >= 24 && k >= 1024 && k <= 65536 && m <= 8192 && xc.window_source &&
      (dev.compute_capability() == 86 || dev.compute_capability() == 89) &&
      !std::getenv("LOUPDFT_OZAKI") && !dev.gemm_emulation_mode()) {
    const int splits = m * n <= 2048 ? 8 : 4;
    auto& ar = dev.arena();
    const int entries = n * m;
    if (ar.capacity() - ar.used() < sizeof(double) * entries * splits + 256) return false;
    ArenaScope scope(ar);
    auto* partial = ar.alloc<double>(entries * splits);
    auto launch = [&]<int W>() {
      const dim3 grid((m + 15) / 16, (n + W - 1) / W, splits);
      occupied_projection<W><<<grid, 64, 0, dev.stream()>>>(m, n, k, a, b, partial);
    };
    if (n % 4 == 0) launch.template operator()<4>();
    else if (n % 6 == 0) launch.template operator()<6>();
    else launch.template operator()<5>();
    LDFT_CUDA(gpuGetLastError());
    parallel_for(dev, entries, [=] __device__(i64 i) {
      double v = partial[i];
      for (int j = 1; j < splits; ++j) v += partial[i + j * entries];
      out[i] = v;
    });
    return true;
  }
#endif
  return false;
}

// The two FP64 potential evaluations per point are independent. At the
// default 4096 points, 256-thread blocks leave only 16 SMs doing this work.
// Spread the same point kernel over more SMs without changing its arithmetic.
template <class F>
void response_points(const Device& dev, const GtoXc& xc, int n, F f) {
#if !defined(LDFT_HIP)
  if (v8_response(xc) && n > 0) {
    constexpr int bs = 32;
    ldft::detail::pf_kernel<F><<<(n + bs - 1LL) / bs, bs, 0, dev.stream()>>>(n, f);
    LDFT_CUDA(gpuGetLastError());
    return;
  }
#endif
  parallel_for(dev, n, f);
}

#if !defined(LDFT_HIP)
// L2-resident batched INT8 Ozaki contraction C (+)= A^T B (for both V_0 = phi_0^T W and fused
// V_tau = sum_{a=1}^3 phi_a^T diag(q) phi_a without materializing W_tau).
// Launching all s*(s+1)/2 = 36 slice pairs in one cublasGemmBatchedEx saturates all SMs even when
// na = 200..500 while keeping slice-major A/B chunks (k <= 4096) resident in L2 cache.
__global__ LDFT_HIP_BOUNDS(256) void ozaki_tn_exp_warp(const double* __restrict__ a, i64 lda,
                                                       const double* __restrict__ b, i64 ldb,
                                                       const double* __restrict__ q, int na, int nb, int l0, int kl,
                                                       int* __restrict__ ea, int* __restrict__ eb) {
  const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (r >= max(na, nb)) return;
  const double* ra = r < na ? a + static_cast<i64>(r) * lda + l0 : nullptr;
  const double* rb = b && r < nb ? (b + static_cast<i64>(r) * ldb + l0) : nullptr;
  double ma = 0.0, mb = 0.0;
  for (int l = lane; l < kl; l += 32) {
    const double va = ra ? ra[l] : 0.;
    const double vb = rb ? rb[l] : (b ? 0. : va * q[l0 + l]);
    ma = fmax(ma, fabs(va));
    mb = fmax(mb, fabs(vb));
  }
  for (int o = 16; o > 0; o /= 2) {
    ma = fmax(ma, shfl_xor32(ma, o));
    mb = fmax(mb, shfl_xor32(mb, o));
  }
  if (lane == 0) {
    int exa = 0, exb = 0;
    if (ma > 0.0) frexp(ma, &exa);
    if (mb > 0.0) frexp(mb, &exb);
    if (r < na) ea[r] = exa;
    if (r < nb) eb[r] = exb;
  }
}

template <bool Grouped, int Width = 8>
__global__ LDFT_HIP_BOUNDS(256) void ozaki_tn_slice_kernel(const double* __restrict__ a, i64 lda,
                                                           const double* __restrict__ b, i64 ldb,
                                                           const double* __restrict__ q, int na, int nb,
                                                           int na16, int nb16, int l0, int kl, int kp,
                                                           const int* __restrict__ ea,
                                                           const int* __restrict__ eb, int s, int8_t* __restrict__ as,
                                                           int8_t* __restrict__ bs) {
  constexpr int kT = 32;
  const int r0 = blockIdx.y * kT, l_base = blockIdx.x * kT;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int l = l_base + tx;
  if (l >= kp) return;
  const double ql = (!b && l < kl) ? q[l0 + l] : 0.0;
  const i64 sa = static_cast<i64>(na16) * kp, sb = static_cast<i64>(nb16) * kp;
  for (int y = ty; y < kT; y += blockDim.y) {
    const int r = r0 + y;
    const i64 off = static_cast<i64>(r) * (Grouped ? Width : 1) * kp + l;
    auto put = [&](double x, int scale, int8_t* out, i64 stride) {
      if (s == Width) ozaki_store_digits<Width>(x, scale, s, out, stride);
      else ozaki_store_digits<0>(x, scale, s, out, stride);
    };
    const double va = r < na && l < kl ? a[static_cast<i64>(r) * lda + l0 + l] : 0.;
    if (r < na16) put(va, r < na ? ea[r] : 0, as + off, Grouped ? kp : sa);
    if (r < nb16) {
      const double vb = b ? (r < nb && l < kl ? b[static_cast<i64>(r) * ldb + l0 + l] : 0.) : va * ql;
      put(vb, r < nb ? eb[r] : 0, bs + off + (Grouped ? (Width - 1) * kp : 0), Grouped ? -kp : sb);
    }
  }
}

__global__ LDFT_HIP_BOUNDS(64) void ozaki_fill_batch_ptrs(const int8_t* as, const int8_t* bs, int32_t* sum,
                                                          i64 sa, i64 sb, i64 mat_stride, int s, const void** d_a,
                                                          const void** d_b, void** d_c) {
  if (threadIdx.x != 0) return;
  int idx = 0;
  for (int d = 2; d <= s + 1; ++d) {
    for (int p = 0; p < d - 1; ++p) {
      const int q = (d - 2) - p;
      d_a[idx] = as + p * sa;
      d_b[idx] = bs + q * sb;
      d_c[idx] = sum + idx * mat_stride;
      ++idx;
    }
  }
}

__global__ LDFT_HIP_BOUNDS(256) void ozaki_tn_epilogue(const int32_t* __restrict__ sum, i64 mat_stride, int na,
                                                       int nb, int na16, int s, const int* __restrict__ ea,
                                                       const int* __restrict__ eb, bool add, double* __restrict__ sub) {
  const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  const i64 total = static_cast<i64>(na) * nb;
  if (idx >= total) return;
  const int i = static_cast<int>(idx % na);
  const int j = static_cast<int>(idx / na);
  const i64 c_off = i + static_cast<i64>(j) * na16;
  double acc = 0.0;
  int bidx = 0;
  for (int d = 2; d <= s + 1; ++d) {
    long long dsum = 0;
    for (int p = 0; p < d - 1; ++p) {
      dsum += sum[bidx * mat_stride + c_off];
      ++bidx;
    }
    acc += ldexp(static_cast<double>(dsum), -7 * d);
  }
  const double val = ldexp(acc, ea[i] + eb[j]);
  double* out = sub + idx;
  *out = add ? (*out + val) : val;
}

#if defined(LDFT_OZAKI_IMMA)
// Reduce disjoint pieces of each signed radix-128 diagonal before
// conversion to double. Even 4096 * 8 * 127^2 is below INT32_MAX.
template <int Parts>
__global__ void tn_fold(const int* sum, i64 plane, int na, int nb, int ld, const int* ea, const int* eb,
                        bool add, double* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= na || j >= nb) return;
  auto dot = [&](int d) {
    int r = 0;
#pragma unroll
    for (int p = 0; p < Parts; ++p) r += sum[(d * Parts + p) * plane + j * ld + i];
    return r;
  };
  ozaki_store(ozaki_fold<8>(dot, false), ea[i] + eb[j], 1., add ? 1. : 0., out[i + na * j]);
}
#endif

bool batched_ozaki_tn_multi(Device& dev, int n, int na, int ncomp, const double* a0, i64 a_comp_stride, i64 lda,
                            const double* b, i64 ldb, const double* q, double* sub, bool add, int cols = 0,
                            bool window = false) {
  const int nb = cols ? cols : na;
  if (!ozaki_enabled(dev) || std::min(na, nb) < 32 || n < 16) return false;
  const char* sv = std::getenv("LOUPDFT_OZAKI_SLICES");
  const int s = (sv && *sv) ? std::atoi(sv) : 8;
  if (s < 2 || s > 9) return false;
  if (static_cast<double>(na) * nb * n * ncomp < 16777216.0) return false;
  constexpr int kmax = 4096;
  const int kc = std::min(n, kmax);
  const int kp_max = (kc + 15) / 16 * 16;
  const int na16 = (na + 15) / 16 * 16;
  const int nbatch = s * (s + 1) / 2;
  const int nb16 = (nb + 15) / 16 * 16;
  const i64 mat_stride = static_cast<i64>(na16) * nb16;
  const std::size_t need = static_cast<std::size_t>(i64(na16 + nb16) * s * kp_max + 4LL * nbatch * mat_stride +
                                                    4LL * (na + nb) + 24LL * nbatch + 65536);
  auto& ar = dev.arena();
  if (ar.capacity() - ar.used() < need) return false;

  // Use 4 pieces per diagonal to fill the device for a single AO tile.
  // Saving 4 of the original 36 planes covers at most 48 extra columns
  // of zero padding on both panels for na >= 128. Keep the same gate.
#if defined(LDFT_OZAKI_IMMA)
  const bool grouped = s == 8 && n >= 1024 && n <= kmax && na == nb && na >= 128 && na <= 512;
#else
  constexpr bool grouped = false;
#endif
  const int pitch = grouped ? (kc + 63) / 64 * 64 : kp_max;
  ArenaScope sc(ar);
  int8_t* as = ar.alloc<int8_t>(static_cast<i64>(s) * na16 * pitch);
  int8_t* bs = ar.alloc<int8_t>(static_cast<i64>(s) * nb16 * pitch);
  int32_t* sum = ar.alloc<int32_t>(static_cast<i64>(grouped ? 32 : nbatch) * mat_stride);
  int* ea = ar.alloc<int>(na);
  int* eb = ar.alloc<int>(nb);
  const void** d_a = grouped ? nullptr : ar.alloc<const void*>(nbatch);
  const void** d_b = grouped ? nullptr : ar.alloc<const void*>(nbatch);
  void** d_c = grouped ? nullptr : ar.alloc<void*>(nbatch);
  const int32_t one = 1, zero = 0;

  int last_kp = -1;
  bool first_write = !add;
  for (int comp = 0; comp < ncomp; ++comp) {
    const double* ac = a0 + comp * a_comp_stride;
    for (int l0 = 0; l0 < n; l0 += kc) {
      const int kl = std::min(kc, n - l0);
      const int kp = grouped ? pitch : (kl + 15) / 16 * 16;
      if (!grouped && kp != last_kp) {
        ozaki_fill_batch_ptrs<<<1, 64, 0, dev.stream()>>>(as, bs, sum, i64(na16) * kp, i64(nb16) * kp,
                                                          mat_stride, s, d_a, d_b, d_c);
        LDFT_CUDA(gpuGetLastError());
        last_kp = kp;
      }
      const int width = std::max(na, nb);
      ozaki_tn_exp_warp<<<(width + 7) / 8, 256, 0, dev.stream()>>>(ac, lda, b, ldb, q, na, nb, l0, kl, ea, eb);
      LDFT_CUDA(gpuGetLastError());
      const dim3 sgrid((kp + 31) / 32, (width + 31) / 32), sblk(32, 8);
#if defined(LDFT_OZAKI_IMMA)
      if (grouped) {
        ozaki_tn_slice_kernel<true><<<sgrid, sblk, 0, dev.stream()>>>(ac, lda, b, ldb, q, na, nb, na16, nb16,
                                                                     l0, kl, kp, ea, eb, s, as, bs);
        LDFT_CUDA(gpuGetLastError());
        // At small active width, shrink the CTA to avoid paying for
        // a largely empty fourth strip. Larger slabs have enough CTAs
        // for two pieces per digit instead of four. The complete signed
        // INT32 sum is identical before the unchanged FP64 fold.
        auto schedule = [&]<int Parts, bool Half>() {
          constexpr int tile = Half ? 64 : 128;
          const dim3 tiles((na + tile - 1) / tile, (nb + tile - 1) / tile, 8 * Parts);
          ozaki_planes<Parts, true, Half><<<tiles, Half ? 128 : 256, 0, dev.stream()>>>(
              na16, nb16, kp, 8 * kp, as, bs, sum, na16);
          LDFT_CUDA(gpuGetLastError());
          const dim3 block(64, 4), grid((na + 63) / 64, (nb + 3) / 4);
          tn_fold<Parts><<<grid, block, 0, dev.stream()>>>(sum, mat_stride, na, nb, na16, ea, eb, !first_write, sub);
          LDFT_CUDA(gpuGetLastError());
        };
        const int arch = window ? dev.compute_capability() : 0;
        if ((arch == 86 && na <= 320) || (arch == 89 && na <= 192))
          schedule.template operator()<4, true>();
        else if ((arch == 86 || arch == 89) && na > 320)
          schedule.template operator()<2, false>();
        else
          schedule.template operator()<4, false>();
        first_write = false;
        continue;
      }
#endif
      ozaki_tn_slice_kernel<false><<<sgrid, sblk, 0, dev.stream()>>>(ac, lda, b, ldb, q, na, nb, na16, nb16,
                                                                    l0, kl, kp, ea, eb, s, as, bs);
      LDFT_CUDA(gpuGetLastError());

      const cublasStatus_t st = cublasGemmBatchedEx(
          dev.blas(), CUBLAS_OP_T, CUBLAS_OP_N, na16, nb16, kp, &one, d_a, CUDA_R_8I, kp, d_b, CUDA_R_8I, kp, &zero,
          d_c, CUDA_R_32I, na16, nbatch, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
      if (st == CUBLAS_STATUS_NOT_SUPPORTED && comp == 0 && l0 == 0) return false;
      LDFT_REQUIRE(st == CUBLAS_STATUS_SUCCESS, "batched_ozaki_tn: cuBLAS INT8 status " << st);

      const i64 nout = static_cast<i64>(na) * nb;
      ozaki_tn_epilogue<<<(nout + 255) / 256, 256, 0, dev.stream()>>>(sum, mat_stride, na, nb, na16, s, ea, eb,
                                                                      !first_write, sub);
      LDFT_CUDA(gpuGetLastError());
      first_write = false;
    }
  }
  return true;
}
#endif

#if defined(LDFT_OZAKI_IMMA)
__global__ void add_symmetric_moment(int na, int pitch, const int* sums, const int* ea, const int* eb, double* sub) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= na || j >= na || i < j) return;
  auto dot = [&](int d) {
    int r = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) r += sums[(d * 4 + p) * pitch * pitch + j * pitch + i];
    return r;
  };
  double value;
  ozaki_store(ozaki_fold<6>(dot, false), ea[i] + eb[j], 1., 0., value);
  sub[i + na * j] += value;
  if (i != j) sub[j + na * i] += value;
}
#endif

// M_a = grad(Phi)^T diag(r_a q) grad(Phi) is symmetric. Keep the
// existing six source digits, generate the weighted operand directly
// while slicing, and add each distinct dot to both sides of C_a.
inline bool vxc_giao_f32_enabled(const GtoXc& xc) {
  if (!xc.f32_giao_xc) return false;
  const char* mode = std::getenv("LOUPDFT_GIAO_F32");
  return !mode || std::atoi(mode) != 0;
}

bool tn_f32_gemm(Device& dev, int na, int width, int rows, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c) {
  auto& ar = dev.arena();
  const i64 n_a = i64(rows) * na, n_b = i64(rows) * width, n_c = i64(na) * width;
  if ((n_a + n_b + n_c) * sizeof(float) + 4096 > ar.capacity() - ar.used()) return false;
  ArenaScope sc(ar);
  float* af = ar.alloc<float>(n_a);
  float* bf = ar.alloc<float>(n_b);
  float* cf = ar.alloc<float>(n_c);
  if (lda == rows) {
    parallel_for(dev, n_a, [=] __device__(i64 i) { af[i] = static_cast<float>(a[i]); });
  } else {
    parallel_for(dev, n_a, [=] __device__(i64 i) {
      const int r = static_cast<int>(i) % rows, col = static_cast<int>(i) / rows;
      af[i] = static_cast<float>(a[r + i64(col) * lda]);
    });
  }
  if (ldb == rows) {
    parallel_for(dev, n_b, [=] __device__(i64 i) { bf[i] = static_cast<float>(b[i]); });
  } else {
    parallel_for(dev, n_b, [=] __device__(i64 i) {
      const int r = static_cast<int>(i) % rows, col = static_cast<int>(i) / rows;
      bf[i] = static_cast<float>(b[r + i64(col) * ldb]);
    });
  }
  gemm_batched(dev, 'T', 'N', na, width, rows, 1.0f, af, rows, 0, bf, rows, 0, 0.0f, cf, na, 0, 1);
  if (beta == 0.0) {
    parallel_for(dev, n_c, [=] __device__(i64 i) { c[i] = static_cast<double>(cf[i]); });
  } else {
    parallel_for(dev, n_c, [=] __device__(i64 i) { c[i] = beta * c[i] + static_cast<double>(cf[i]); });
  }
  return true;
}

bool symmetric_moment(Device& dev, const GtoXc& xc, int n, int na, const double* phi,
                      const double* pts, int axis, const double* q, double* weights, double* sub) {
  if (vxc_giao_f32_enabled(xc)) return false;
#if defined(LDFT_OZAKI_IMMA)
  if (na < 192 || na > 640 || n < 1024 || n > 4096 || !window_digits(dev, xc)) return false;
  auto& ar = dev.arena();
  const int pitch = (na + 15) & ~15, length = 3 * n, kp = (length + 63) & ~63;
  // 6 * 12288 * 128^2 < INT32_MAX. Keep each dot whole until the FP64 fold.
  const int panel = pitch * 6 * kp, entries = 24 * pitch * pitch;
  if (ar.capacity() - ar.used() < 2 * panel + sizeof(int) * (entries + 2 * na) + 4096) return false;
  ArenaScope scope(ar);
  auto* a = ar.alloc<int8_t>(panel);
  auto* b = ar.alloc<int8_t>(panel);
  auto* sum = ar.alloc<int>(entries);
  auto* ea = ar.alloc<int>(na);
  auto* eb = ar.alloc<int>(na);
  parallel_for(dev, n, [=] __device__(i64 i) {
    const double v = q[i] * pts[i * 4 + axis];
    weights[i] = weights[i + n] = weights[i + 2 * n] = v;
  });
  ozaki_tn_exp_warp<<<(na + 7) / 8, 256, 0, dev.stream()>>>(
      phi + n, 4 * n, nullptr, 0, weights, na, na, 0, length, ea, eb);
  const dim3 grid(kp / 32, (na + 31) / 32), block(32, 8);
  ozaki_tn_slice_kernel<true, 6><<<grid, block, 0, dev.stream()>>>(
      phi + n, 4 * n, nullptr, 0, weights, na, na, pitch, pitch, 0, length, kp, ea, eb, 6, a, b);
  const dim3 tiles((na + 127) / 128, (na + 127) / 128, 24);
  ozaki_planes<4, true, false, true><<<tiles, 256, 0, dev.stream()>>>(pitch, pitch, kp, 6 * kp, a, b, sum, pitch);
  const dim3 out((na + 63) / 64, (na + 3) / 4), dim(64, 4);
  add_symmetric_moment<<<out, dim, 0, dev.stream()>>>(na, pitch, sum, ea, eb, sub);
  LDFT_CUDA(gpuGetLastError());
  return true;
#else
  return false;
#endif
}

// Optional mixed London moments: keep all six leading radix-2^7 digits.
// The FD potential samples and true FP64 orbital operator stay untouched.
// This affects only explicit field sources, never the ground-state XC.
bool window_field_tn(Device& dev, const GtoXc& xc, int na, int rows, const double* a, int lda,
                     const double* b, int ldb, double beta, double* c, int cols = 0) {
  const int width = cols ? cols : na;
  if (vxc_giao_f32_enabled(xc) && tn_f32_gemm(dev, na, width, rows, a, lda, b, ldb, beta, c)) return true;
  const int w = std::min(na, width);
  if (w < 32 || (w > 64 && w <= 128) || !window_digits(dev, xc)) return false;
  return dgemm_ozaki(dev, 'T', 'N', na, width, rows, 1., a, lda, b, ldb, beta, c, na, w <= 64 ? 8 : 6);
}

// Long magnetic reductions with mid-size active panels are large enough
// to batch all 36 slice pairs together. Keep small panels, explicit precision
// overrides, wide grids and all FP64 residual checks on their existing paths.
void magnetic_tn(Device& dev, const GtoXc& xc, int na, int rows, const double* a, int lda,
                 const double* b, int ldb, double* c, int cols = 0) {
  if (window_field_tn(dev, xc, na, rows, a, lda, b, ldb, 0., c, cols)) return;
#if !defined(LDFT_HIP)
  if (na >= 64 && response_dgemm(xc, true, na) && !dev.gemm_emulation_mode()) {
    const char* sv = std::getenv("LOUPDFT_OZAKI_SLICES");
    if ((!sv || !*sv || std::atoi(sv) == 8) &&
        batched_ozaki_tn_multi(dev, rows, na, 1, a, 0, lda, b, ldb, nullptr, c, false, cols))
      return;
  }
#endif
  response_gemm(dev, xc, 'T', na, rows, a, lda, b, ldb, 0., c, cols);
}

// One contiguous run of grid points (or AO rows) per block. In particular the
// pointwise projections need no integer division by a variable chunk size.
template <class F>
__global__ LDFT_HIP_BOUNDS(128) void matrix_kernel(int rows, int cols, F f) {
  const i64 r = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  for (i64 c = blockIdx.y; c < cols; c += gridDim.y) f(r, c, r + c * rows);
}

template <class F>
void matrix_for(Device& dev, int rows, int cols, F f) {
  if (!rows || !cols) return;
  const dim3 grid((rows + 127LL) / 128, std::min(cols, 65535));
  matrix_kernel<<<grid, 128, 0, dev.stream()>>>(rows, cols, f);
  LDFT_CUDA(gpuGetLastError());
}

// C = A X for a tall A (4 n grid rows) and few columns. Schedule neighbouring
// column tiles together so they can reuse the same patch of A in cache. Each
// thread still contracts one row in increasing AO order.
constexpr int kSkinnyTile = 32, kSkinnyThreads = 128;

template <int Cols>
__global__ __launch_bounds__(kSkinnyThreads) void skinny_kernel(const double* a, int rows, int na,
                                                               const double* x, int ncol, double* c) {
  __shared__ double xs[Cols][kSkinnyTile];
  const unsigned tiles = (ncol + Cols - 1) / Cols;
  const i64 r = static_cast<i64>(blockIdx.x / tiles) * kSkinnyThreads + threadIdx.x;
  const int c0 = (blockIdx.x % tiles) * Cols;
  double acc[Cols] = {};
  for (int m0 = 0; m0 < na; m0 += kSkinnyTile) {
    // Consecutive lanes load consecutive AO rows of X, not strided orbitals.
#pragma unroll
    for (int t = threadIdx.x; t < kSkinnyTile * Cols; t += kSkinnyThreads) {
      const int mm = t % kSkinnyTile, cc = t / kSkinnyTile;
      xs[cc][mm] = (m0 + mm < na && c0 + cc < ncol) ? x[(m0 + mm) + static_cast<i64>(na) * (c0 + cc)] : 0.0;
    }
    __syncthreads();
    const int me = min(kSkinnyTile, na - m0);
    for (int mm = 0; mm < me; ++mm) {
      const double v = r < rows ? a[r + static_cast<i64>(rows) * (m0 + mm)] : 0.0;
#pragma unroll
      for (int j = 0; j < Cols; ++j) acc[j] += v * xs[j][mm];
    }
    __syncthreads();
  }
  if (r < rows) {
#pragma unroll
    for (int j = 0; j < Cols; ++j)
      if (c0 + j < ncol) c[r + static_cast<i64>(rows) * (c0 + j)] = acc[j];
  }
}

void skinny_gemm(const Device& dev, int rows, int na, int ncol, const double* a, const double* x, double* c) {
  if (!rows || !ncol) return;
  const int tiles = (rows + kSkinnyThreads - 1) / kSkinnyThreads;
  auto launch = [&]<int Cols>() {
    const int blocks = ((ncol + Cols - 1) / Cols) * tiles;
    skinny_kernel<Cols><<<blocks, kSkinnyThreads, 0, dev.stream()>>>(a, rows, na, x, ncol, c);
  };
  // On high-throughput FP64 parts trade registers for fewer reads of Phi.
  if (dev.fp64_ratio() < 16 && ncol >= 32) launch.operator()<16>();
  else launch.operator()<8>();
  LDFT_CUDA(gpuGetLastError());
}

void dense_proj_f64(Device& dev, int rows, int na, int ncol, const double* a, const double* x, double* c) {
  if (!rows || !ncol) return;
  if (ozaki_enabled(dev) && ncol >= 16 && na >= 16 && static_cast<i64>(rows) * ncol * na >= (1LL << 24)) {
    gemm(dev, 'N', 'N', rows, ncol, na, 1.0, a, rows, x, na, 0.0, c, rows);
  } else {
    skinny_gemm(dev, rows, na, ncol, a, x, c);
  }
}

// The three tau products form one symmetric G^T diag(w,w,w) G with signed w.
// Tile the lower triangle, splitting the long xyz-point dimension for occupancy
// even on small AO blocks. Each partial has a unique writer; reduce in split order.
__global__ __launch_bounds__(128) void tau_product(int n, int na, const double* phi, const double* weight,
                                                   double* partial) {
  const int br = blockIdx.x * 32, bc = blockIdx.y * 32;
  if (br < bc) return;
  const int r = threadIdx.x % 8, c = threadIdx.x / 8;
  const int i = threadIdx.x % 16, j = threadIdx.x / 16;
  __shared__ double a[16][32], b[16][32];
  double acc[4][2] = {};
  for (int off = blockIdx.z * 16; off < 3 * n; off += gridDim.z * 16) {
    const int g = off + i;
    const double w = g < 3 * n ? weight[g % n] : 0.;
    const double* p = phi + n + g;
#pragma unroll
    for (int q = 0; q < 32; q += 8) {
      const int row = br + j + q, col = bc + j + q;
      a[i][j + q] = g < 3 * n && row < na ? p[row * 4LL * n] : 0.;
      b[i][j + q] = g < 3 * n && col < na ? p[col * 4LL * n] * w : 0.;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        acc[u][0] += a[k][r + 8 * u] * b[k][c];
        acc[u][1] += a[k][r + 8 * u] * b[k][c + 16];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int row = br + r + 8 * u;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int col = bc + c + 16 * v;
      if (row < na && col <= row) partial[row + static_cast<i64>(na) * (col + na * blockIdx.z)] = acc[u][v];
    }
  }
}

#if !defined(LDFT_HIP)
// First moments M_a = G^T diag(q r_a) G of the signed tau product.
// Reuse each gradient tile for all three axes. Only (R_i - R_j) x M_ij
// enters the magnetic field, so single-centre tiles need no products.
__global__ __launch_bounds__(64) void tau_moments(int n, int na, const double* phi, const double* weight,
                                                 const double* pts, const int* ids, const double* centres,
                                                 double* partial) {
  const int br = 16 * blockIdx.x, bc = 16 * blockIdx.y;
  if (br < bc) return;
  const int t = threadIdx.x, i = t % 16, j = t / 16, r = t % 8, c = t / 8;
  const double* ref = centres + 3LL * ids[bc];
  const double* rr = br + i < na ? centres + 3LL * ids[br + i] : ref;
  const double* rc = bc + i < na ? centres + 3LL * ids[bc + i] : ref;
  const bool one = __syncthreads_and(rr[0] == ref[0] && rr[1] == ref[1] && rr[2] == ref[2] &&
                                    rc[0] == ref[0] && rc[1] == ref[1] && rc[2] == ref[2]);
  __shared__ double a[16][16], b[16][16], w[3][16];
  double acc[3][2][2] = {};
  if (!one) {
    for (int off = blockIdx.z * 16; off < 3 * n; off += gridDim.z * 16) {
      const int g = off + i;
      if (j < 3) w[j][i] = g < 3 * n ? pts[4LL * (g % n) + j] * weight[g % n] : 0.;
#pragma unroll
      for (int q = 0; q < 16; q += 4) {
        const int row = br + j + q, col = bc + j + q;
        a[i][j + q] = g < 3 * n && row < na ? phi[row * 4LL * n + n + g] : 0.;
        b[i][j + q] = g < 3 * n && col < na ? phi[col * 4LL * n + n + g] : 0.;
      }
      __syncthreads();
#pragma unroll 4
      for (int k = 0; k < 16; ++k) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
#pragma unroll
          for (int v = 0; v < 2; ++v) {
            const double wb = w[d][k] * b[k][c + 8 * v];
            acc[d][0][v] += a[k][r] * wb;
            acc[d][1][v] += a[k][r + 8] * wb;
          }
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int row = br + r + 8 * u;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int col = bc + c + 8 * v;
      if (row < na && col <= row) {
#pragma unroll
        for (int d = 0; d < 3; ++d)
          partial[row + i64(na) * (col + na * (d + 3 * blockIdx.z))] = acc[d][u][v];
      }
    }
  }
}
#endif

// energy density per volume and its derivatives by rho, sigma = |grad rho|^2, and tau (closed shell)
__device__ inline void xc_eval(GtoXc xc, double rho, double sigma, double tau, double& e, double& vr, double& vs,
                               double& vt, bool response = false) {
  e = vr = vs = vt = 0.0;
  if (rho <= 1e-25) return;
  if (sigma < 0.0) sigma = 0.0;
  double ex = 0.0, dx = 0.0, sx = 0.0, tx = 0.0;
  double ec = 0.0, dc = 0.0, sc = 0.0, tc = 0.0;
  const bool two_scale = xc.kind == kGtoSrR2ScanItyhV7 && xc.x_sr2_scale != 0.0 && xc.omega_x2 > 0.0;
  double ex2 = 0.0, dx2 = 0.0, sx2 = 0.0, tx2 = 0.0;
  if (xc.kind == kGtoLda) {
    xcg_lda_x(rho, ex, dx);
    xcg_lda_c_pw_u(rho, ec, dc);
  } else if (xc.kind == kGtoPbe) {
    xcg_gga_x_pbe(rho, sigma, ex, dx, sx);
    xcg_gga_c_pbe_u(rho, sigma, ec, dc, sc);
  } else if (xc.kind == kGtoSrPbeDrpa) {
    xcg_sr_pbe_x_chg(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 1.0, ec, dc, sc);
  } else if (xc.kind == kGtoSrPbe) {
    xcg_sr_pbe_x_chg(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 0.0, ec, dc, sc);
  } else if (xc.kind == kGtoSrLda) {
    xcg_sr_lda_x(rho, xc.omega, ex, dx);
    xcg_sr_lda_c(rho, xc.omega, 1.0, ec, dc);
  } else if (xc.kind == kGtoSrHjsDrpa) {
    xcg_sr_pbe_x_hjs(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 1.0, ec, dc, sc);
  } else if (xc.kind == kGtoSrHjs) {
    xcg_sr_pbe_x_hjs(rho, sigma, xc.omega, ex, dx, sx);
    xcg_sr_pbe_c(rho, sigma, xc.omega, 0.0, ec, dc, sc);
  } else if (xc.kind == kGtoR2Scan) {
    xcg_sr_r2scan_x(rho, sigma, tau, 0.0, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, 0.0, 0.0, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanDrpa) {
    xcg_sr_r2scan_x(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, xc.omega, 1.0, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2Scan) {
    xcg_sr_r2scan_x(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, xc.omega, 0.0, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanItyhDrpa) {
    xcg_sr_r2scan_x_ityh(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, xc.omega, 1.0, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanItyh) {
    xcg_sr_r2scan_x_ityh(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c(rho, sigma, tau, xc.omega, 0.0, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanItyhSosex) {
    xcg_sr_r2scan_x_ityh(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c_v6(rho, sigma, tau, xc.omega, SrCorrMode::kSosex, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanItyhAxk) {
    xcg_sr_r2scan_x_ityh(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c_v6(rho, sigma, tau, xc.omega, SrCorrMode::kAxk, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanItyhDrpaDamp) {
    xcg_sr_r2scan_x_ityh(rho, sigma, tau, xc.omega, ex, dx, sx, tx);
    xcg_sr_r2scan_c_v6(rho, sigma, tau, xc.omega, SrCorrMode::kDrpaDamp, ec, dc, sc, tc);
  } else if (xc.kind == kGtoSrR2ScanItyhV7) {
    const double om_lo = (xc.omega_c_lo > 0.0) ? xc.omega_c_lo : xc.omega;
    const auto full = ityh_exchange(rho, sigma, tau, response);
    full.screen(xc.omega, ex, dx, sx, tx);
    if (two_scale) full.screen(xc.omega_x2, ex2, dx2, sx2, tx2);
    // window_source persists on the Coulomb owner when its transient
    // XC state is reset. Require the active v10 two-scale log as well.
    const bool bulk = xc.window_source && xc.mr_mode_xc == kV72MrLogRpa &&
                      xc.x_sr2_scale != 0. && xc.omega_x2 > 0. && xc.c_mr_os != 0. &&
                      xc.omega_c_hi > om_lo;
    xcg_sr_r2scan_c_v7(rho, sigma, tau, om_lo, xc.omega_c_hi, xc.c_mr_os, ec, dc, sc, tc,
                        xc.mr_mode_xc, xc.mr_beta, xc.mr_eta, response, bulk);
  }
  e = xc.x_scale * ex + xc.c_scale * ec;
  vr = xc.x_scale * dx + xc.c_scale * dc;
  vs = xc.x_scale * sx + xc.c_scale * sc;
  vt = xc.x_scale * tx + xc.c_scale * tc;
  // TenXC v7.2 Design A: two-scale SR exchange +delta * E_x^{SR-ITYH-r2SCAN}(omega_f)
  // (Henderson, Izmaylov, Scuseria & Savin, J. Chem. Phys. 128, 194105 (2008)).
  if (two_scale) {
    e += xc.x_sr2_scale * ex2;
    vr += xc.x_sr2_scale * dx2;
    vs += xc.x_sr2_scale * sx2;
    vt += xc.x_sr2_scale * tx2;
  }
}

// Single-spin unpolarized exchange helper for Oliver-Perdew spin-scaling:
// E_x[rho_a, rho_b] = (1/2) E_x[2 rho_a] + (1/2) E_x[2 rho_b] (exact for full-range and short-range exchange).
__device__ inline void xc_eval_x_channel(GtoXc xc, double r2, double s4, double t2, double& ex, double& dx, double& sx,
                                         double& tx) {
  ex = dx = sx = tx = 0.0;
  if (xc.kind == kGtoLda) {
    xcg_lda_x(r2, ex, dx);
  } else if (xc.kind == kGtoPbe) {
    xcg_gga_x_pbe(r2, s4, ex, dx, sx);
  } else if (xc.kind == kGtoSrPbeDrpa || xc.kind == kGtoSrPbe) {
    xcg_sr_pbe_x_chg(r2, s4, xc.omega, ex, dx, sx);
  } else if (xc.kind == kGtoSrLda) {
    xcg_sr_lda_x(r2, xc.omega, ex, dx);
  } else if (xc.kind == kGtoSrHjsDrpa || xc.kind == kGtoSrHjs) {
    xcg_sr_pbe_x_hjs(r2, s4, xc.omega, ex, dx, sx);
  } else if (xc.kind == kGtoR2Scan) {
    xcg_sr_r2scan_x(r2, s4, t2, 0.0, ex, dx, sx, tx);
  } else if (xc.kind == kGtoSrR2ScanDrpa || xc.kind == kGtoSrR2Scan) {
    xcg_sr_r2scan_x(r2, s4, t2, xc.omega, ex, dx, sx, tx);
  } else if (xc.kind == kGtoSrR2ScanItyhDrpa || xc.kind == kGtoSrR2ScanItyh ||
             xc.kind == kGtoSrR2ScanItyhSosex || xc.kind == kGtoSrR2ScanItyhAxk ||
             xc.kind == kGtoSrR2ScanItyhDrpaDamp || xc.kind == kGtoSrR2ScanItyhV7) {
    xcg_sr_r2scan_x_ityh(r2, s4, t2, xc.omega, ex, dx, sx, tx);
  }
}

// Unrestricted spin-polarized XC energy density and partial derivatives.
__device__ inline void xc_eval_uks(GtoXc xc, double ra, double rb, double saa, double sab, double sbb, double ta,
                                   double tb, double& e, double& vra, double& vrb, double& vsaa, double& vsab,
                                   double& vsbb, double& vta, double& vtb) {
  e = vra = vrb = vsaa = vsab = vsbb = vta = vtb = 0.0;
  if (ra < 0.0) ra = 0.0;
  if (rb < 0.0) rb = 0.0;
  const double rt = ra + rb;
  const bool mgga = is_gto_mgga(xc.kind);
  const double vac = mgga ? 1e-20 : 1e-25;
  if (rt <= vac) return;
  if (saa < 0.0) saa = 0.0;
  if (sbb < 0.0) sbb = 0.0;

  double ex = 0.0, dxa = 0.0, dxb = 0.0, sxa = 0.0, sxb = 0.0, txa = 0.0, txb = 0.0;
  if (xc.x_scale != 0.0) {
    if (ra > 0.5 * vac) {
      double e1, d1, s1, t1;
      xc_eval_x_channel(xc, 2.0 * ra, 4.0 * saa, 2.0 * ta, e1, d1, s1, t1);
      ex += 0.5 * e1;
      dxa = d1;
      sxa = 2.0 * s1;
      txa = t1;
    }
    if (rb > 0.5 * vac) {
      double e1, d1, s1, t1;
      xc_eval_x_channel(xc, 2.0 * rb, 4.0 * sbb, 2.0 * tb, e1, d1, s1, t1);
      ex += 0.5 * e1;
      dxb = d1;
      sxb = 2.0 * s1;
      txb = t1;
    }
  }

  double ec = 0.0, dca = 0.0, dcb = 0.0, dsc = 0.0, dtc = 0.0;
  if (xc.c_scale != 0.0) {
    double st = saa + 2.0 * sab + sbb;
    if (st < 0.0) st = 0.0;
    const double lo = 2.3e-16 * rt;
    const double ca = (ra < lo) ? lo : ra;
    const double cb = (rb < lo) ? lo : rb;
    if (xc.kind == kGtoLda) {
      xcg_lda_c_pw(ca, cb, ec, dca, dcb);
    } else if (xc.kind == kGtoPbe) {
      xcg_gga_c_pbe(ca, cb, st, ec, dca, dcb, dsc);
    } else if (xc.kind == kGtoSrPbeDrpa || xc.kind == kGtoSrHjsDrpa) {
      xcg_sr_pbe_c_uks(ra, rb, st, xc.omega, 1.0, ec, dca, dcb, dsc);
    } else if (xc.kind == kGtoSrPbe || xc.kind == kGtoSrHjs) {
      xcg_sr_pbe_c_uks(ra, rb, st, xc.omega, 0.0, ec, dca, dcb, dsc);
    } else if (xc.kind == kGtoSrLda) {
      xcg_sr_lda_c_uks(ra, rb, xc.omega, 1.0, ec, dca, dcb);
    } else if (xc.kind == kGtoR2Scan) {
      xcg_sr_r2scan_c_uks(ra, rb, st, ta + tb, 0.0, 0.0, ec, dca, dcb, dsc, dtc);
    } else if (xc.kind == kGtoSrR2ScanDrpa || xc.kind == kGtoSrR2ScanItyhDrpa) {
      xcg_sr_r2scan_c_uks(ra, rb, st, ta + tb, xc.omega, 1.0, ec, dca, dcb, dsc, dtc);
    } else if (xc.kind == kGtoSrR2Scan || xc.kind == kGtoSrR2ScanItyh) {
      xcg_sr_r2scan_c_uks(ra, rb, st, ta + tb, xc.omega, 0.0, ec, dca, dcb, dsc, dtc);
    } else if (xc.kind == kGtoSrR2ScanItyhSosex) {
      xcg_sr_r2scan_c_v6_uks(ra, rb, st, ta + tb, xc.omega, SrCorrMode::kSosex, ec, dca, dcb, dsc, dtc);
    } else if (xc.kind == kGtoSrR2ScanItyhAxk) {
      xcg_sr_r2scan_c_v6_uks(ra, rb, st, ta + tb, xc.omega, SrCorrMode::kAxk, ec, dca, dcb, dsc, dtc);
    } else if (xc.kind == kGtoSrR2ScanItyhDrpaDamp) {
      xcg_sr_r2scan_c_v6_uks(ra, rb, st, ta + tb, xc.omega, SrCorrMode::kDrpaDamp, ec, dca, dcb, dsc, dtc);
    } else if (xc.kind == kGtoSrR2ScanItyhV7) {
      const double om_lo = (xc.omega_c_lo > 0.0) ? xc.omega_c_lo : xc.omega;
      xcg_sr_r2scan_c_v7_uks(ra, rb, st, ta + tb, om_lo, xc.omega_c_hi, xc.c_mr_os, ec, dca, dcb, dsc, dtc,
                             xc.mr_mode_xc, xc.mr_beta, xc.mr_eta);
    }
  }

  e = xc.x_scale * ex + xc.c_scale * ec;
  vra = xc.x_scale * dxa + xc.c_scale * dca;
  vrb = xc.x_scale * dxb + xc.c_scale * dcb;
  vsaa = xc.x_scale * sxa + xc.c_scale * dsc;
  vsab = xc.c_scale * (2.0 * dsc);
  vsbb = xc.x_scale * sxb + xc.c_scale * dsc;
  vta = xc.x_scale * txa + xc.c_scale * dtc;
  vtb = xc.x_scale * txb + xc.c_scale * dtc;

  // TenXC v7.2 Design A: two-scale SR exchange +delta * E_x^{SR-ITYH-r2SCAN}(omega_f) with exact
  // Oliver-Perdew spin scaling (Henderson, Izmaylov, Scuseria & Savin, J. Chem. Phys. 128, 194105 (2008)).
  if (xc.kind == kGtoSrR2ScanItyhV7 && xc.x_sr2_scale != 0.0 && xc.omega_x2 > 0.0) {
    if (ra > 0.5 * vac) {
      double e2 = 0.0, d2 = 0.0, s2 = 0.0, t2 = 0.0;
      xcg_sr_r2scan_x_ityh(2.0 * ra, 4.0 * saa, 2.0 * ta, xc.omega_x2, e2, d2, s2, t2);
      e += xc.x_sr2_scale * (0.5 * e2);
      vra += xc.x_sr2_scale * d2;
      vsaa += xc.x_sr2_scale * (2.0 * s2);
      vta += xc.x_sr2_scale * t2;
    }
    if (rb > 0.5 * vac) {
      double e2 = 0.0, d2 = 0.0, s2 = 0.0, t2 = 0.0;
      xcg_sr_r2scan_x_ityh(2.0 * rb, 4.0 * sbb, 2.0 * tb, xc.omega_x2, e2, d2, s2, t2);
      e += xc.x_sr2_scale * (0.5 * e2);
      vrb += xc.x_sr2_scale * d2;
      vsbb += xc.x_sr2_scale * (2.0 * s2);
      vtb += xc.x_sr2_scale * t2;
    }
  }
}

void density_and_potential_uks(Device& dev, const GtoXc& xc, int n, int ncola, const double* pxa, const double* pya,
                               int ncolb, const double* pxb, const double* pyb, const double* pts, double* pva,
                               double* pvb, double* ew, double* nw, const double* base_a = nullptr,
                               const double* base_b = nullptr, double* rga = nullptr, double* rgb = nullptr) {
  const i64 ld = 4LL * n;
  const bool mgga = is_gto_mgga(xc.kind);
  parallel_for(dev, n, [=] __device__(i64 g) {
    double ra = 0.0, gra[3] = {0.0, 0.0, 0.0}, ta = 0.0;
    if (base_a) {
      ra = base_a[g];
      for (int a = 0; a < 3; ++a) gra[a] = base_a[(a + 1) * static_cast<i64>(n) + g];
      if (mgga) ta = base_a[4LL * n + g];
    }
    for (int k = 0; k < ncola; ++k) {
      const double* xk = pxa + k * ld;
      const double* yk = pya + k * ld;
      const double x0 = xk[g], y0 = yk[g];
      const double x1 = xk[n + g], y1 = yk[n + g];
      const double x2 = xk[2 * n + g], y2 = yk[2 * n + g];
      const double x3 = xk[3 * n + g], y3 = yk[3 * n + g];
      ra += x0 * y0;
      gra[0] += x1 * y0 + x0 * y1;
      gra[1] += x2 * y0 + x0 * y2;
      gra[2] += x3 * y0 + x0 * y3;
      if (mgga) ta += 0.5 * (x1 * y1 + x2 * y2 + x3 * y3);
    }
    double rb = 0.0, grb[3] = {0.0, 0.0, 0.0}, tb = 0.0;
    if (base_b) {
      rb = base_b[g];
      for (int a = 0; a < 3; ++a) grb[a] = base_b[(a + 1) * static_cast<i64>(n) + g];
      if (mgga) tb = base_b[4LL * n + g];
    }
    for (int k = 0; k < ncolb; ++k) {
      const double* xk = pxb + k * ld;
      const double* yk = pyb + k * ld;
      const double x0 = xk[g], y0 = yk[g];
      const double x1 = xk[n + g], y1 = yk[n + g];
      const double x2 = xk[2 * n + g], y2 = yk[2 * n + g];
      const double x3 = xk[3 * n + g], y3 = yk[3 * n + g];
      rb += x0 * y0;
      grb[0] += x1 * y0 + x0 * y1;
      grb[1] += x2 * y0 + x0 * y2;
      grb[2] += x3 * y0 + x0 * y3;
      if (mgga) tb += 0.5 * (x1 * y1 + x2 * y2 + x3 * y3);
    }
    if (rga) {
      rga[g] = ra;
      for (int a = 0; a < 3; ++a) rga[(a + 1) * static_cast<i64>(n) + g] = gra[a];
      if (mgga) rga[4LL * n + g] = ta;
    }
    if (rgb) {
      rgb[g] = rb;
      for (int a = 0; a < 3; ++a) rgb[(a + 1) * static_cast<i64>(n) + g] = grb[a];
      if (mgga) rgb[4LL * n + g] = tb;
    }
    const double saa = gra[0] * gra[0] + gra[1] * gra[1] + gra[2] * gra[2];
    const double sbb = grb[0] * grb[0] + grb[1] * grb[1] + grb[2] * grb[2];
    const double sab = gra[0] * grb[0] + gra[1] * grb[1] + gra[2] * grb[2];
    double e, vra, vrb, vsaa, vsab, vsbb, vta, vtb;
    xc_eval_uks(xc, ra, rb, saa, sab, sbb, ta, tb, e, vra, vrb, vsaa, vsab, vsbb, vta, vtb);
    const double w = pts[4 * g + 3];
    pva[g] = w * vra;
    pvb[g] = w * vrb;
    for (int a = 0; a < 3; ++a) {
      pva[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsaa * gra[a] + vsab * grb[a]);
      pvb[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsbb * grb[a] + vsab * gra[a]);
    }
    if (mgga) {
      pva[4LL * n + g] = 0.25 * w * vta;
      pvb[4LL * n + g] = 0.25 * w * vtb;
    }
    ew[g] = w * e;
    nw[g] = w * (ra + rb);
  });
}

// Spin-polarized LDA / PBE energy density per volume and first derivatives w.r.t.
// (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb). Kept separate from the general mGGA/SR overload so
// LDA/PBE UKS and GIAO UKS retain exact bit-for-bit parity and low register pressure.
__device__ inline void xc_eval_uks(GtoXc xc, double ra, double rb, double saa, double sab, double sbb, double& e,
                                   double& vra, double& vrb, double& vsaa, double& vsab, double& vsbb) {
  e = vra = vrb = vsaa = vsab = vsbb = 0.0;
  if (ra < 0.0) ra = 0.0;
  if (rb < 0.0) rb = 0.0;
  const double rt = ra + rb;
  if (rt <= 1e-25) return;
  if (saa < 0.0) saa = 0.0;
  if (sbb < 0.0) sbb = 0.0;
  if (xc.x_scale != 0.0) {
    if (ra > 0.5e-25) {
      double ex = 0.0, dx = 0.0, sx = 0.0;
      if (xc.kind == kGtoLda) xcg_lda_x(2.0 * ra, ex, dx);
      else if (xc.kind == kGtoPbe) xcg_gga_x_pbe(2.0 * ra, 4.0 * saa, ex, dx, sx);
      e += xc.x_scale * (0.5 * ex);
      vra += xc.x_scale * dx;
      vsaa += xc.x_scale * (2.0 * sx);
    }
    if (rb > 0.5e-25) {
      double ex = 0.0, dx = 0.0, sx = 0.0;
      if (xc.kind == kGtoLda) xcg_lda_x(2.0 * rb, ex, dx);
      else if (xc.kind == kGtoPbe) xcg_gga_x_pbe(2.0 * rb, 4.0 * sbb, ex, dx, sx);
      e += xc.x_scale * (0.5 * ex);
      vrb += xc.x_scale * dx;
      vsbb += xc.x_scale * (2.0 * sx);
    }
  }
  if (xc.c_scale != 0.0) {
    const double lo = 2.3e-16 * rt;
    const double ca = ra < lo ? lo : ra;
    const double cb = rb < lo ? lo : rb;
    double ec = 0.0, da = 0.0, db = 0.0, ds = 0.0;
    if (xc.kind == kGtoLda) {
      xcg_lda_c_pw(ca, cb, ec, da, db);
    } else if (xc.kind == kGtoPbe) {
      double st = saa + 2.0 * sab + sbb;
      if (st < 0.0) st = 0.0;
      xcg_gga_c_pbe(ca, cb, st, ec, da, db, ds);
    }
    e += xc.c_scale * ec;
    vra += xc.c_scale * da;
    vrb += xc.c_scale * db;
    vsaa += xc.c_scale * ds;
    vsab += xc.c_scale * (2.0 * ds);
    vsbb += xc.c_scale * ds;
  }
}

void density_and_potential_uks(Device& dev, const GtoXc& xc, int n, int na_occ, int nb_occ, const double* pxa,
                               const double* pxb, const double* pts, double* pva, double* pvb, double* ew,
                               double* nwa, double* nwb) {
  const i64 ld = 4LL * n;
  parallel_for(dev, n, [=] __device__(i64 g) {
    double ra = 0.0, gra[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < na_occ; ++k) {
      const double* xk = pxa + k * ld;
      const double x0 = xk[g];
      ra += x0 * x0;
      gra[0] += 2.0 * xk[n + g] * x0;
      gra[1] += 2.0 * xk[2 * n + g] * x0;
      gra[2] += 2.0 * xk[3 * n + g] * x0;
    }
    double rb = 0.0, grb[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < nb_occ; ++k) {
      const double* xk = pxb + k * ld;
      const double x0 = xk[g];
      rb += x0 * x0;
      grb[0] += 2.0 * xk[n + g] * x0;
      grb[1] += 2.0 * xk[2 * n + g] * x0;
      grb[2] += 2.0 * xk[3 * n + g] * x0;
    }
    const double saa = gra[0] * gra[0] + gra[1] * gra[1] + gra[2] * gra[2];
    const double sab = gra[0] * grb[0] + gra[1] * grb[1] + gra[2] * grb[2];
    const double sbb = grb[0] * grb[0] + grb[1] * grb[1] + grb[2] * grb[2];
    double e, vra, vrb, vsaa, vsab, vsbb;
    xc_eval_uks(xc, ra, rb, saa, sab, sbb, e, vra, vrb, vsaa, vsab, vsbb);
    const double w = pts[4 * g + 3];
    pva[g] = w * vra;
    pvb[g] = w * vrb;
    for (int a = 0; a < 3; ++a) {
      pva[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsaa * gra[a] + vsab * grb[a]);
      pvb[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsbb * grb[a] + vsab * gra[a]);
    }
    ew[g] = w * e;
    nwa[g] = w * ra;
    nwb[g] = w * rb;
  });
}

// Per point of a chunk, from PX = Phi X and PY = Phi Y (4 n x ncol each; D = X Y^T symmetric):
// rho = sum_k PX0 PY0, d_a rho = sum_k (PXa PY0 + PX0 PYa), tau = 0.5 sum_k (PXa PYa), and weighted potential factors
// v[0] = w vrho, v[1 + a] = w 2 vsigma d_a rho, v[4] = 0.25 w vtau (mgga; symmetrized acc+acc^T gives 0.5 w vtau).
template <class T>
void density_and_potential(Device& dev, const GtoXc& xc, int n, int ncol, const T* px, const T* py,
                           const double* pts, double* v, double* ew, double* nw, const double* base, double* rg,
                           const double* frozen = nullptr) {
  const i64 ld = 4LL * n;
  const bool mgga = is_gto_mgga(xc.kind);
  auto point = [=] __device__(i64 g) {
    double r = 0.0, gr[3] = {0.0, 0.0, 0.0}, tau = 0.0;
    if (base) {
      r = base[g];
      for (int a = 0; a < 3; ++a) gr[a] = base[(a + 1) * static_cast<i64>(n) + g];
      if (mgga) tau = base[4LL * n + g];
    }
    for (int k = 0; k < ncol; ++k) {
      const T* xk = px + k * ld;
      const T* yk = py + k * ld;
      const double x0 = xk[g], y0 = yk[g];
      const double x1 = xk[n + g], y1 = yk[n + g];
      const double x2 = xk[2 * n + g], y2 = yk[2 * n + g];
      const double x3 = xk[3 * n + g], y3 = yk[3 * n + g];
      r += x0 * y0;
      gr[0] += x1 * y0 + x0 * y1;
      gr[1] += x2 * y0 + x0 * y2;
      gr[2] += x3 * y0 + x0 * y3;
      if (mgga) tau += 0.5 * (x1 * y1 + x2 * y2 + x3 * y3);
    }
    if (rg) {
      rg[g] = r;
      for (int a = 0; a < 3; ++a) rg[(a + 1) * static_cast<i64>(n) + g] = gr[a];
      if (mgga) rg[4LL * n + g] = tau;
    }
    const double sigma = gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2];
    double e, vr, vs, vt;
    xc_eval(xc, r, sigma, tau, e, vr, vs, vt);
    const double w = pts[4 * g + 3];
    v[g] = w * vr;
    for (int a = 0; a < 3; ++a) v[(a + 1) * static_cast<i64>(n) + g] = 2.0 * w * vs * gr[a];
    if (mgga) v[4LL * n + g] = 0.25 * w * vt;
    if (frozen && frozen[g] > 1e-14) {
      const GtoXc pbe{};
      const double rf = frozen[g];
      double gf[3], sf = 0.0, st = 0.0;
      for (int a = 0; a < 3; ++a) {
        gf[a] = frozen[(a + 1) * static_cast<i64>(n) + g];
        sf += gf[a] * gf[a];
        st += (gr[a] + gf[a]) * (gr[a] + gf[a]);
      }
      double ea, ra, sa, eb, rb, sb, et, rt, tt, unused;
      xc_eval(pbe, r, sigma, 0.0, ea, ra, sa, unused);
      xc_eval(pbe, rf, sf, 0.0, eb, rb, sb, unused);
      xc_eval(pbe, r + rf, st, 0.0, et, rt, tt, unused);
      v[g] += w * (rt - ra);
      for (int a = 0; a < 3; ++a)
        v[(a + 1) * static_cast<i64>(n) + g] += 2.0 * w * (tt * (gr[a] + gf[a]) - sa * gr[a]);
      e += et - ea - eb;
    }
    ew[g] = w * e;
    nw[g] = w * r;
  };
  // Spread the serial occupied-orbital loops over more SMs: a typical
  // 4k-point chunk otherwise launches only 16 blocks.
  const int bs = v8_response(xc) ? 32 : 64;
  detail::pf_kernel<<<(n + bs - 1) / bs, bs, 0, dev.stream()>>>(n, point);
  LDFT_CUDA(gpuGetLastError());
}

// Largest distance at which a Cartesian component of the shell (value or gradient) can reach kAoCut.
double shell_extent(const Shell& s, const std::vector<double>& exps, const std::vector<double>& coefs) {
  auto bound = [&](double r) {
    double v = 0.0;
    for (int p = 0; p < s.nprim; ++p) {
      const double a = exps[s.prim + p], c = std::fabs(coefs[s.prim + p] * s.fac);
      const double e = std::exp(-a * r * r);
      const double val = c * std::pow(r, s.l) * e;
      const double grd = c * (s.l * std::pow(r, std::max(s.l - 1, 0)) + 2.0 * a * std::pow(r, s.l + 1)) * e;
      v += std::max(val, grd);
    }
    return v;
  };
  // Keep the original samples (including the rounding of repeated subtraction).
  // Beyond the last maximum of r^k exp(-a r^2), k <= l+1, the entire
  // nonnegative envelope decreases. Only that tail is safe to bisect.
  static const auto radii = [] {
    std::vector<double> rs;
    for (double r = 60.0; r > 0.0; r -= 0.05) rs.push_back(r);
    return rs;
  }();
  if (!s.nprim) return 0.05;
  const double amin = *std::min_element(exps.begin() + s.prim, exps.begin() + s.prim + s.nprim);
  auto it = std::partition_point(radii.begin(), radii.end(), [&](double r) {
    return 2.0 * amin * r * r >= s.l + 1 && bound(r) < kAoCut;
  });
  for (; it != radii.end(); ++it)
    if (bound(*it) >= kAoCut) return *it + 0.05;
  return 0.05;
}

}  // namespace

std::vector<std::pair<int, int>> grid_chunks(int n, int ranks, int block, const double* points, int* order) {
  int target = block > 0 ? block : kDefaultChunk;
  if (ranks > 1) target = std::min(target, std::max(1, n / ranks / 2));
  if (points) std::iota(order, order + n, 0);
  if (n <= 0) return {};
  // Level-by-level parallel recursive bisection: every interval at a level is a disjoint slice of
  // `order`, so OpenMP splits run race-free while preserving exact left-to-right chunk order.
  std::vector<std::pair<int, int>> nodes{{0, n}};
  while (true) {
    bool any_big = false;
    for (auto [b, e] : nodes) {
      if (e - b > target) {
        any_big = true;
        break;
      }
    }
    if (!any_big) break;
    if (points) {
      const int nn = static_cast<int>(nodes.size());
#pragma omp parallel for schedule(dynamic) if (nn >= 2 && n >= 16384)
      for (int idx = 0; idx < nn; ++idx) {
        const auto [b, e] = nodes[idx];
        if (e - b <= target) continue;
        const int mid = b + (e - b) / 2;
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (int i = b; i < e; ++i)
          for (int x = 0; x < 3; ++x) {
            const double v = points[4LL * order[i] + x];
            if (v < lo[x]) lo[x] = v;
            if (v > hi[x]) hi[x] = v;
          }
        int ax = 0;
        for (int x = 1; x < 3; ++x)
          if (hi[x] - lo[x] > hi[ax] - lo[ax]) ax = x;
        std::nth_element(order + b, order + mid, order + e,
                         [&](int i, int j) { return points[4LL * i + ax] < points[4LL * j + ax]; });
      }
    }
    std::vector<std::pair<int, int>> next;
    next.reserve(nodes.size() * 2);
    for (auto [b, e] : nodes) {
      if (e - b <= target) {
        if (e > b) next.emplace_back(b, e);
      } else {
        const int mid = b + (e - b) / 2;
        next.emplace_back(b, mid);
        next.emplace_back(mid, e);
      }
    }
    nodes.swap(next);
  }
  return nodes;
}

namespace {
struct FxcCoefficientCast {
  const double* src;
  float* dst;
  __device__ void operator()(i64 i) const { dst[i] = static_cast<float>(src[i]); }
};
}  // namespace

// One dense FP32 AO panel and its occupied projection for the inner PCG only.
// Not a tail loan: exact K/J and FD applications share the arena between corrections.
struct GtoGrid::FxcInner {
  int occ = 0;
  double *ref = nullptr, *hessian = nullptr, *work = nullptr;
  float *phi = nullptr, *py = nullptr, *px = nullptr, *coeff = nullptr;

  ~FxcInner() {
    if (ref) (void)gpuFree(ref);
  }

  void project(Device& dev, const double* x, float* dst, int rows, int nao) const {
    const i64 count = i64(nao) * occ;
    dev.upload(work, x, count * sizeof(double));
    parallel_for(dev, count, FxcCoefficientCast{work, coeff});
    gemm_batched(dev, 'N', 'N', rows, occ, nao, 1.f, phi, rows, 0, coeff, nao, 0, 0.f, dst, rows, 0, 1);
  }
};

GtoGrid::GtoGrid(Device& dev, const std::vector<Shell>& shells, const std::vector<double>& exps,
                 const std::vector<double>& coefs, const double* c2s, int nao,
                 const std::vector<double>& centres, std::span<const double> points, int block,
                 const std::vector<std::pair<int, int>>* ranges, const int* order)
    : dev_(dev), nshell_(static_cast<int>(shells.size())), nao_(nao), npoints_(static_cast<int>(points.size() / 4)) {
  for (const Shell& s : shells) {
    LDFT_REQUIRE((s.l + 1) * (s.l + 2) / 2 <= kMaxGridCart, "GtoGrid: orbital l " << s.l << " above 6");
    ncart_ = std::max(ncart_, s.cart + (s.l + 1) * (s.l + 2) / 2);
  }
  auto& ar = dev_.arena();
  auto send = [&](std::span<const double> h) {
    double* p = ar.alloc<double>(std::max<std::size_t>(h.size(), 1));
    dev_.upload(p, h.data(), h.size() * sizeof(double));
    return p;
  };
  auto send_int = [&](const std::vector<int>& h) {
    int* p = ar.alloc<int>(std::max<std::size_t>(h.size(), 1));
    dev_.upload(p, h.data(), h.size() * sizeof(int));
    return p;
  };
  shells_ = ar.alloc<Shell>(nshell_);
  dev_.upload(shells_, shells.data(), nshell_ * sizeof(Shell));
  exps_ = send(exps);
  coefs_ = send(coefs);
  c2s_ = c2s;
  // shells in AO order: running sums of 2l + 1 (Cartesian bases: of the Cartesian counts)
  cartesian_ = (ncart_ == nao);
  std::vector<int> so(nshell_), nsp(nshell_);
  int off = 0;
  for (int s = 0; s < nshell_; ++s) {
    so[s] = off;
    nsp[s] = cartesian_ ? (shells[s].l + 1) * (shells[s].l + 2) / 2 : 2 * shells[s].l + 1;
    off += nsp[s];
  }
  LDFT_REQUIRE(off == nao, "GtoGrid: " << off << " functions in the shells, " << nao << " in c2s");
  sph_ = send_int(so);
  centres_ = send(centres);

  // chunks: recursive bisection of the points along the longest side of their box
  const int target = block > 0 ? block : kDefaultChunk;
  perm_.resize(npoints_);
  std::vector<std::pair<int, int>> local;
  std::vector<double> reordered;
  auto sorted = points;
  if (ranges) {
    // The distributed partitioner already packed each spatial chunk.
    // Re-bisecting a whole rank mixes those chunks and undoes load balancing.
    std::iota(perm_.begin(), perm_.end(), 0);
    int next = 0;
    for (auto [b, e] : *ranges) {
      LDFT_REQUIRE(b == next && e > b && e <= npoints_ && e - b <= target, "GtoGrid: invalid grid chunk");
      next = e;
    }
    LDFT_REQUIRE(next == npoints_, "GtoGrid: incomplete grid partition");
  } else {
    auto& idx = perm_;
    if (order) std::copy_n(order, npoints_, idx.data());
    local = grid_chunks(npoints_, 1, block, order ? nullptr : points.data(), idx.data());
    ranges = &local;
    reordered.resize(points.size());
#pragma omp parallel for schedule(static) if (npoints_ >= 16384)
    for (int i = 0; i < npoints_; ++i)
      for (int c = 0; c < 4; ++c) reordered[4LL * i + c] = points[4LL * idx[i] + c];
    sorted = reordered;
  }
  points_ = send(sorted);
  pv_ref_ = ar.alloc<double>(5LL * std::max(npoints_, 1));  // incremental XC (modes 2, 3; 5 cols for mgga)
  rg_ref_ = ar.alloc<double>(5LL * std::max(npoints_, 1));

  std::vector<double> ext(nshell_);
#pragma omp parallel for schedule(dynamic) if (nshell_ >= 64)
  for (int s = 0; s < nshell_; ++s) ext[s] = shell_extent(shells[s], exps, coefs);
  const int nch = static_cast<int>(ranges->size());
  std::vector<std::vector<int>> ch_ash(nch), ch_acol(nch), ch_aao(nch);
  std::vector<int> ch_na(nch, 0);
#pragma omp parallel for schedule(dynamic) if (nch >= 4)
  for (int k = 0; k < nch; ++k) {
    const auto [b, e] = (*ranges)[k];
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = b; i < e; ++i)
      for (int x = 0; x < 3; ++x) {
        const double v = sorted[4LL * i + x];
        if (v < lo[x]) lo[x] = v;
        if (v > hi[x]) hi[x] = v;
      }
    auto& lash = ch_ash[k];
    auto& lacol = ch_acol[k];
    auto& laao = ch_aao[k];
    int na = 0;
    for (int s = 0; s < nshell_; ++s) {
      double d2 = 0.0;
      for (int x = 0; x < 3; ++x) {
        const double c = shells[s].center[x];
        const double d = c < lo[x] ? lo[x] - c : (c > hi[x] ? c - hi[x] : 0.0);
        d2 += d * d;
      }
      if (d2 > ext[s] * ext[s]) continue;
      lash.push_back(s);
      lacol.push_back(na);
      for (int j = 0; j < nsp[s]; ++j) laao.push_back(so[s] + j);
      na += nsp[s];
    }
    ch_na[k] = na;
  }
  std::vector<int> ash, acol, aao;
  chunks_.reserve(nch);
  for (int k = 0; k < nch; ++k) {
    const auto [b, e] = (*ranges)[k];
    Chunk ch{b, e - b, static_cast<int>(ash.size()), static_cast<int>(ch_ash[k].size()),
             static_cast<int>(aao.size()), ch_na[k]};
    ash.insert(ash.end(), ch_ash[k].begin(), ch_ash[k].end());
    acol.insert(acol.end(), ch_acol[k].begin(), ch_acol[k].end());
    aao.insert(aao.end(), ch_aao[k].begin(), ch_aao[k].end());
    nact_max_ = std::max(nact_max_, ch.na);
    chunks_.push_back(ch);
  }
  act_shell_ = send_int(ash);
  act_col_ = send_int(acol);
  act_ao_ = send_int(aao);
  block_ = 0;
  for (const Chunk& c : chunks_) block_ = std::max(block_, c.n);
}

void GtoGrid::eval_ao(int c, double* phi) {
  const Chunk ch = chunks_[c];
  const int n = ch.n;
  const Shell* sh = shells_;
  const int* sph = sph_;
  const int* ash = act_shell_ + ch.s0;
  const int* acol = act_col_ + ch.s0;
  const double *ex = exps_, *cf = coefs_, *pts = points_ + 4LL * ch.p0, *c2s = c2s_;
  const int nc_all = ncart_;
  const bool cart = cartesian_;
  const i64 ld = 4LL * n;
  parallel_for(dev_, static_cast<i64>(n) * ch.ns, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % n), k = static_cast<int>(i / n), s = ash[k];
    const Shell S = sh[s];
    const double dx = pts[4 * g] - S.center[0], dy = pts[4 * g + 1] - S.center[1], dz = pts[4 * g + 2] - S.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double R = 0.0, D = 0.0;  // radial part and its derivative factor: d R / d x = D x
    for (int p = 0; p < S.nprim; ++p) {
      const double a = ex[S.prim + p], ar2 = a * r2;
      if (ar2 > 60.0) continue;
      const double t = cf[S.prim + p] * exp(-ar2);
      R += t;
      D -= 2.0 * a * t;
    }
    R *= S.fac;
    D *= S.fac;
    const int l = S.l;
    const int nc = (l + 1) * (l + 2) / 2, nsp = cart ? nc : 2 * l + 1;
    // Stream Cartesian monomials through a register tile of spherical outputs
    // instead of dynamically indexing 4 x 28 doubles of per-thread scratch.
    // All spherical s..f shells fit in one pass. Each output still sees the
    // original libcint monomial order, even for higher l and Cartesian bases.
    constexpr int width = 7;
    for (int j0 = 0; j0 < nsp; j0 += width) {
      double v[width][4] = {};
      int m = 0;
      for (int ii = l; ii >= 0; --ii)
        for (int jj = l - ii; jj >= 0; --jj, ++m) {
          const int kk = l - ii - jj;
          double px = 1.0, py = 1.0, pz = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
          for (int q = 0; q < ii; ++q) {
            qx = qx * dx + px;
            px *= dx;
          }
          for (int q = 0; q < jj; ++q) {
            qy = qy * dy + py;
            py *= dy;
          }
          for (int q = 0; q < kk; ++q) {
            qz = qz * dz + pz;
            pz *= dz;
          }
          const double mono = px * py * pz;
          const double v0 = mono * R;
          const double v1 = (qx * py * pz) * R + mono * D * dx;
          const double v2 = (px * qy * pz) * R + mono * D * dy;
          const double v3 = (px * py * qz) * R + mono * D * dz;
          const double* row = c2s + static_cast<i64>(sph[s] + j0) * nc_all + S.cart + m;
#pragma unroll
          for (int j = 0; j < width; ++j) {
            if (j0 + j >= nsp) continue;
            const double t = row[static_cast<i64>(j) * nc_all];
            v[j][0] += t * v0;
            v[j][1] += t * v1;
            v[j][2] += t * v2;
            v[j][3] += t * v3;
          }
        }
#pragma unroll
      for (int j = 0; j < width; ++j) {
        if (j0 + j >= nsp) continue;
        double* o = phi + static_cast<i64>(acol[k] + j0 + j) * ld + g;
        o[0] = v[j][0];
        o[n] = v[j][1];
        o[2 * n] = v[j][2];
        o[3 * n] = v[j][3];
      }
    }
  });
}

long long GtoGrid::next_id() {
  static std::atomic<long long> next{0};
  return next++;
}

GtoGrid::~GtoGrid() {
  if (frozen_map_) (void)gpuFree(frozen_map_);
  if (phi_cache_ && !phi_tail_.data) (void)gpuFree(phi_cache_);
  if (pv_ref_uks_) (void)gpuFree(pv_ref_uks_);
  if (rg_ref_uks_) (void)gpuFree(rg_ref_uks_);
  if (frozen_) (void)gpuFree(frozen_);
  if (wt_c_) (void)gpuFree(wt_c_);
  if (wt_ca_) (void)gpuFree(wt_ca_);
  if (wt_cb_) (void)gpuFree(wt_cb_);
  if (fxc_rg0_) (void)gpuFree(fxc_rg0_);
  if (fxc_rg0_uks_) (void)gpuFree(fxc_rg0_uks_);
}

// The grid stays fixed through the SCF and the NMR terms, so each chunk's AO values and gradients are kept after
// their first evaluation. Coarse grids often fit below the exchange cache. After eviction, use the usual
// separate allocation or evaluate into scratch rather than repeatedly evicting and refilling the same grid.
const double* GtoGrid::ao(int c, double* scratch, bool fixed_workspace, std::size_t cache_floor) {
  auto& ar = dev_.arena();
  const bool evicted = phi_tail_.data && (!fixed_workspace || !ar.valid(phi_tail_));
  if (!phi_tried_ || evicted) {
    phi_tried_ = true;
    phi_tail_ = {};
    phi_cache_ = nullptr;
    projection_tail_ = {};
    projection_chunks_ = 0;
    phi_ok_.clear();
    const char* off = std::getenv("LOUPDFT_GTO_AOCACHE");
    if (!(off && std::string(off) == "0")) {
      const int nch = static_cast<int>(chunks_.size());
      long long total = 0;
      phi_off_.resize(nch);
      for (int k = 0; k < nch; ++k) {
        phi_off_[k] = total;
        total += 4LL * chunks_[k].n * chunks_[k].na;
      }
      const auto bytes = sizeof(double) * static_cast<std::size_t>(total);
      const char* cap = std::getenv("LOUPDFT_GTO_AOCACHE_GIB");
      const std::size_t cap_bytes =
          (cap && *cap) ? static_cast<std::size_t>(std::atof(cap) * (1ULL << 30)) : ~std::size_t(0);
      auto chunk_count = [&](int end) -> long long { return end == nch ? total : phi_off_[end]; };
      auto try_external = [&](int end) -> bool {
        if (end <= 0) return false;
        const std::size_t eb = sizeof(double) * static_cast<std::size_t>(chunk_count(end));
        if (!eb || eb > cap_bytes) return false;
        std::size_t free_b = 0, total_b = 0;
        if (gpuMemGetInfo(&free_b, &total_b) != gpuSuccess) return false;
        const std::size_t reserve = std::max(std::size_t(1) << 30, total_b / 10);
        if (eb + reserve > free_b) return false;
        if (gpuMalloc(reinterpret_cast<void**>(&phi_cache_), eb) != gpuSuccess) {
          phi_cache_ = nullptr;
          (void)gpuGetLastError();
          return false;
        }
        phi_ok_.assign(end, 0);
        return true;
      };
      if (bytes) {
        // On Ozaki-enabled GPUs, FP64 cycles set fixed_workspace=false and would evict a borrowed
        // arena tail; prefer external gpuMalloc first when the full grid fits so FP64 never re-evaluates
        // AOs and FP32 can immediately borrow projection_tail_.
        const bool prefer_ext = ozaki_enabled(dev_);
        if (prefer_ext) try_external(nch);
        if (!phi_cache_ && fixed_workspace && !evicted && bytes <= cap_bytes) {
          phi_tail_ = ar.borrow_tail(bytes, Arena::Priority::Secondary, cache_floor);
          phi_cache_ = static_cast<double*>(phi_tail_.data);
          if (phi_cache_) phi_ok_.assign(nch, 0);
        }
        if (!phi_cache_ && !prefer_ext) try_external(nch);
        // Partial-chunk external cache fallback when full FP64 AO cache exceeds free VRAM.
        if (!phi_cache_) {
          std::size_t free_b = 0, total_b = 0;
          if (gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
            const std::size_t reserve = std::max(std::size_t(1) << 30, total_b / 10);
            const std::size_t avail = free_b > reserve ? std::min(free_b - reserve, cap_bytes) : 0;
            for (int end = nch - 1; end > 0; --end) {
              if (sizeof(double) * static_cast<std::size_t>(chunk_count(end)) <= avail) {
                if (try_external(end)) break;
              }
            }
          }
        }
        if (phi_cache_) {
          const int phi_end = static_cast<int>(phi_ok_.size());
          // When the grid lives outside the arena, the secondary loan is free.
          // Keep as many complete FP32 density panels as fit below exchange.
          if (!phi_tail_.data && fixed_workspace && (single_ || mode_ == 3) && !cap) {
            for (int end = phi_end; end > 0; --end) {
              const auto count = chunk_count(end);
              projection_tail_ = ar.borrow_tail(sizeof(float) * static_cast<std::size_t>(count),
                                                Arena::Priority::Secondary, cache_floor);
              if (projection_tail_.data) {
                projection_chunks_ = end;
                break;
              }
            }
          }
        }
      }
    }
  }
  if (!phi_cache_ || c >= static_cast<int>(phi_ok_.size())) {
    eval_ao(c, scratch);
    return scratch;
  }
  double* p = phi_cache_ + phi_off_[c];
  if (!phi_ok_[c]) {
    eval_ao(c, p);
    phi_ok_[c] = 1;
  }
  return p;
}

template <class T>
void GtoGrid::gather_rows(int c, const double* x, int ncol, T* xsub) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  matrix_for(dev_, na, ncol, [=] __device__(i64 r, i64 q, i64 i) {
    xsub[i] = static_cast<T>(x[ao[r] + nao * q]);
  });
}

template <class T>
void GtoGrid::density(int c, const GtoXc& xc, const T* phi, const double* x, const double* y, int ncol,
                      T* xs, T* px, T* py, double* pv, double* ew, double* nw, PhaseTimer* pt,
                      const double* base, double* rg) {
  const int n = chunks_[c].n, na = chunks_[c].na;
  const int ld = 4 * n;
  if constexpr (std::is_same_v<T, float>) {
    // For incremental XC both the difference and sum project through
    // the same AO matrix. Gather and multiply the two panels together.
    const int cols = x == y ? ncol : 2 * ncol;
    const int* ao = act_ao_ + chunks_[c].a0;
    const i64 nao = nao_;
    matrix_for(dev_, na, cols, [=] __device__(i64 r, i64 q, i64 i) {
      xs[i] = static_cast<float>(q < ncol ? x[ao[r] + nao * q] : y[ao[r] + nao * (q - ncol)]);
    });
    if (pt) pt->mark("dens_gather");
    gemm_batched(dev_, 'N', 'N', ld, cols, na, 1.0f, phi, ld, 0, xs, na, 0, 0.0f, px, ld, 0, 1);
    if (pt) pt->mark("dens_gemm");
  } else {
    for (int side = 0; side < (y != x ? 2 : 1); ++side) {
      gather_rows(c, side ? y : x, ncol, xs);
      if (pt) pt->mark("dens_gather");
      dense_proj_f64(dev_, ld, na, ncol, phi, xs, side ? py : px);
      if (pt) pt->mark("dens_gemm");
    }
  }
  density_and_potential(dev_, xc, n, ncol, px, y != x ? py : px, points_ + 4LL * chunks_[c].p0, pv, ew, nw, base, rg,
                        frozen_ ? frozen_ + 4LL * chunks_[c].p0 : nullptr);
  if (pt) pt->mark("dens_xc");
}

void pbe_points(Device& dev, long long n, const double* rho, double* v) {
  parallel_for(dev, n, [=] __device__(i64 g) {
    const double* r = rho + 4 * g;
    double e = 0.0, vr = 0.0, vs = 0.0, vt = 0.0;
    if (r[0] > 1e-14) xc_eval(GtoXc{}, r[0], r[1] * r[1] + r[2] * r[2] + r[3] * r[3], 0.0, e, vr, vs, vt);
    v[4 * g] = vr;
    for (int a = 1; a < 4; ++a) v[4 * g + a] = 2.0 * vs * r[a];
  });
}

void GtoGrid::set_frozen_density(const double* rho) {
  if (!rho) {
    if (frozen_) (void)gpuFree(frozen_);
    frozen_ = nullptr;
    return;
  }
  if (!frozen_)
    LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&frozen_), 4 * sizeof(double) * static_cast<std::size_t>(npoints_)));
  std::vector<double> h(4 * static_cast<std::size_t>(npoints_));
#pragma omp parallel for schedule(static)
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const i64 p0 = chunks_[c].p0, n = chunks_[c].n;
    for (i64 g = 0; g < n; ++g)
      for (int a = 0; a < 4; ++a) h[4 * p0 + a * n + g] = rho[4LL * perm_[p0 + g] + a];
  }
  dev_.upload(frozen_, h.data(), h.size() * sizeof(double));
}

void GtoGrid::set_frozen_orbitals(GtoGrid& source, const double* x, int ncol) {
  LDFT_REQUIRE(source.npoints_ == npoints_ && ncol > 0, "gto: the frozen orbitals' grid has other points");
  if (!frozen_)
    LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&frozen_), 4 * sizeof(double) * static_cast<std::size_t>(npoints_)));
  if (frozen_source_ != source.id_) {   // element of the source's chunked array for every element of ours
    std::vector<i64> at(npoints_), stride(npoints_), map(4 * static_cast<std::size_t>(npoints_));
    for (const auto& c : source.chunks_)
      for (i64 g = 0; g < c.n; ++g) {
        at[source.perm_[c.p0 + g]] = 4 * static_cast<i64>(c.p0) + g;
        stride[source.perm_[c.p0 + g]] = c.n;
      }
    for (const auto& c : chunks_)
      for (int a = 0; a < 4; ++a)
        for (i64 g = 0; g < c.n; ++g) {
          const int q = perm_[c.p0 + g];
          map[4 * static_cast<i64>(c.p0) + a * static_cast<i64>(c.n) + g] = at[q] + a * stride[q];
        }
    if (!frozen_map_)
      LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&frozen_map_), map.size() * sizeof(i64)));
    dev_.upload(frozen_map_, map.data(), map.size() * sizeof(i64));
    frozen_source_ = source.id_;
  }
  auto& ar = source.dev_.arena();
  ArenaScope sc(ar);
  double* xd = ar.alloc<double>(static_cast<i64>(source.nao_) * ncol);
  double* rho = ar.alloc_zero<double>(4LL * npoints_);
  source.dev_.upload(xd, x, static_cast<std::size_t>(source.nao_) * ncol * sizeof(double));
  source.density_device(xd, ncol, rho);
  LDFT_CUDA(gpuStreamSynchronize(source.dev_.stream()));
  double* to = frozen_;
  const i64* map = frozen_map_;
  parallel_for(dev_, 4LL * npoints_, [=] __device__(i64 i) { to[i] = rho[map[i]]; });
  LDFT_CUDA(gpuStreamSynchronize(dev_.stream()));   // rho belongs to the other device's arena
}

void GtoGrid::density_values(const double* x, int ncol, double* rho) {
  ArenaScope sc(dev_.arena());
  double* out = dev_.arena().alloc_zero<double>(4LL * npoints_);
  density_device(x, ncol, out);
  std::vector<double> h(4 * static_cast<std::size_t>(npoints_));
  dev_.download(h.data(), out, h.size() * sizeof(double));
#pragma omp parallel for schedule(static)
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const i64 p0 = chunks_[c].p0, n = chunks_[c].n;
    for (i64 g = 0; g < n; ++g)
      for (int a = 0; a < 4; ++a) rho[4LL * perm_[p0 + g] + a] = h[4 * p0 + a * n + g];
  }
}

// rho and grad rho of 2 X X^T, chunk-major (4 n values per chunk at 4 p0); out must be zero.
void GtoGrid::density_device(const double* x, int ncol, double* out) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nm = nact_max_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  float* pf = ar.alloc<float>(4LL * nb * nm);
  float* xs = ar.alloc<float>(static_cast<i64>(nm) * ncol);
  float* px = ar.alloc<float>(4LL * nb * ncol);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, true);
    parallel_for(dev_, ld * na, [=] __device__(i64 i) { pf[i] = static_cast<float>(phi[i]); });
    gather_rows(c, x, ncol, xs);
    gemm_batched(dev_, 'N', 'N', static_cast<int>(ld), ncol, na, 1.0f, pf, static_cast<int>(ld), 0, xs, na, 0, 0.0f, px,
                 static_cast<int>(ld), 0, 1);
    double* o = out + 4LL * chunks_[c].p0;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      double r[4] = {0.0, 0.0, 0.0, 0.0};
      for (int k = 0; k < ncol; ++k) {
        const float* p = px + k * ld;
        const double p0 = p[g];
        r[0] += p0 * p0;
        for (int a = 1; a < 4; ++a) r[a] += 2.0 * p0 * p[a * static_cast<i64>(n) + g];
      }
      for (int a = 0; a < 4; ++a) o[a * static_cast<i64>(n) + g] = 2.0 * r[a];
    });
  }
}

// The analytic gradient calls the double specialization from gto_grid_grad.cu.
template void GtoGrid::density<double>(int, const GtoXc&, const double*, const double*, const double*, int,
                                       double*, double*, double*, double*, double*, double*, PhaseTimer*,
                                       const double*, double*);

void GtoGrid::density_uks(int c, const GtoXc& xc, const double* phi, const double* xa, int na_occ, const double* xb,
                          int nb_occ, double* xsa, double* xsb, double* pxa, double* pxb, double* pva, double* pvb,
                          double* ew, double* nwa, double* nwb, PhaseTimer* pt, bool f32) {
  const int n = chunks_[c].n, na = chunks_[c].na;
  const int ld = 4 * n;
  if (!f32) {
    if (na_occ > 0) {
      gather_rows(c, xa, na_occ, xsa);
      dense_proj_f64(dev_, ld, na, na_occ, phi, xsa, pxa);
    }
    if (nb_occ > 0) {
      gather_rows(c, xb, nb_occ, xsb);
      dense_proj_f64(dev_, ld, na, nb_occ, phi, xsb, pxb);
    }
  } else if (na_occ > 0 || nb_occ > 0) {
    auto& ar = dev_.arena();
    ArenaScope sc(ar);
    const i64 nph = static_cast<i64>(ld) * na;
    const int nmax = std::max(na_occ, nb_occ);
    float* phf = ar.alloc<float>(nph);
    float* xsf = ar.alloc<float>(static_cast<i64>(na) * nmax);
    float* pf = ar.alloc<float>(static_cast<i64>(ld) * nmax);
    {
      const double* ph = phi;
      parallel_for(dev_, nph, [=] __device__(i64 i) { phf[i] = static_cast<float>(ph[i]); });
    }
    auto eval_spin = [&](const double* x, int noc, double* px) {
      if (noc <= 0) return;
      gather_rows(c, x, noc, xsf);
      const i64 npx = static_cast<i64>(ld) * noc;
      gemm_batched(dev_, 'N', 'N', ld, noc, na, 1.0f, phf, ld, 0, xsf, na, 0, 0.0f, pf, ld, 0, 1);
      const float* pp = pf;
      parallel_for(dev_, npx, [=] __device__(i64 i) { px[i] = static_cast<double>(pp[i]); });
    };
    eval_spin(xa, na_occ, pxa);
    eval_spin(xb, nb_occ, pxb);
  }
  if (pt) pt->mark("dens_gemm");
  if (xc.kind == kGtoLda || xc.kind == kGtoPbe) {
    density_and_potential_uks(dev_, xc, n, na_occ, nb_occ, pxa, pxb, points_ + 4LL * chunks_[c].p0, pva, pvb, ew, nwa,
                              nwb);
  } else {
    density_and_potential_uks(dev_, xc, n, na_occ, pxa, pxa, nb_occ, pxb, pxb, points_ + 4LL * chunks_[c].p0, pva, pvb,
                              ew, nwa);
  }
  if (pt) pt->mark("dens_xc");
}

template <class T>
void GtoGrid::scatter_add(int c, const T* sub, double* acc) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  matrix_for(dev_, na, na, [=] __device__(i64 r, i64 q, i64 i) {
    acc[ao[r] + nao * ao[q]] += sub[i];
  });
}

// LR UEG coordinate scaling: Pi -> t Pi and E -> E/t² corresponds to (t rs, mu/t).
// Use the existing fitted LR attenuation times PW92 Table I (PRB 45, 13244, RPA).
// This is an energy correction only; neither SCF nor the target singles use its derivative.
static __device__ inline double fitted_lr_ueg(double rs, double mu) {
  double g, ec, unused;
  ueg_lr_drpa_frac(rs, mu, g, unused);
  pw92_g(rs, 0.031091, 0.082477, 5.1486, 1.6483, 0.23647, 0.20614, 0.75, ec, unused);
  return g * ec;
}

std::pair<double, double> GtoGrid::vxc(const GtoXc& xc, const double* xf, const double* yf, int ncol, double* v,
                                       double* screened_ueg, double* device_en, std::size_t cache_floor) {
  if (device_en) dev_.zero(device_en, 2 * sizeof(double));
  if (screened_ueg) {
    LDFT_REQUIRE(!single_ && mode_ == 0 && xc.kind == kGtoSrR2ScanDrpa, "screened target requires full XC");
    *screened_ueg = 0.0;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const int mode = mode_;
  const bool single = single_ || mode >= 2;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);  // scratch without the AO cache
  double* w = single ? nullptr : ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* sub = single ? nullptr : ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pv_s = mode == 1 ? nullptr : ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  double* acc = ar.alloc_zero<double>(static_cast<i64>(nao) * nao);
  LDFT_REQUIRE(mode < 2 || ref_kind_ == xc.kind, "gto: incremental XC without a matching reference");
  if (mode == 1) ref_kind_ = xc.kind;
  const bool project_float = single_ || mode == 3;
  const bool mgga = is_gto_mgga(xc.kind);
  const bool stack_tau_f32 =
      single && mgga && project_float &&
      (ar.capacity() - ar.used() > static_cast<std::size_t>(6LL * nb * nm) * sizeof(float) + (32ULL << 20));
  float* wf = single ? ar.alloc<float>((stack_tau_f32 ? 3LL : 1LL) * nb * nm) : nullptr;
  float* subf = single ? ar.alloc<float>(static_cast<i64>(nm) * nm) : nullptr;
  const i64 ncomp = mgga ? 5 : 4;
  // Leave reference and incremental builds in their original reduction order.
  // On fast FP64 devices and in emulated modes retain the selected BLAS path.
  // Ozaki's double products may take additional arena scratch while reading Phi.
  const bool fixed_workspace = single || !ozaki_enabled(dev_);
  const bool split_tau = mgga && !single && mode == 0 && dev_.fp64_ratio() >= 16 &&
                         !dev_.gemm_emulation_mode() && fixed_workspace;
  // On weak-FP64 CUDA cards, sym_ozaki_tau fuses q*grad_phi slicing and computes only lower-triangular
  // tiles without materializing w3. Keep stack_tau as fallback when Ozaki is disabled or unavailable.
  const bool try_sym_ozaki = mgga && !single && !split_tau && ozaki_enabled(dev_);
  const std::size_t tau3_bytes = static_cast<std::size_t>(3LL * nb * nm) * sizeof(double);
  const bool stack_tau =
      mgga && !single && !split_tau && !try_sym_ozaki && (ar.capacity() - ar.used() > 2 * tau3_bytes + (64ULL << 20));
  double* w3 = stack_tau ? ar.alloc<double>(3LL * nb * nm) : nullptr;
  double exc = 0.0, nel = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    pt.mark("other");
    const i64 r0 = 5LL * chunks_[c].p0;
    double* pv = mode == 1 ? pv_ref_ + r0 : pv_s;
    // The projected panel already contains the values and all three
    // derivatives needed by the potential products. Mode 2 projects in
    // double, so only that mode needs a separate compact FP32 panel.
    ArenaScope chunk(ar);
    const int ldf = project_float ? static_cast<int>(ld) : n;
    float* phif = single ? ar.alloc<float>(i64(ldf) * na) : nullptr;
    const double* phi;
    {
      // Take all scratch before acquiring either potentially borrowed panel.
      ArenaScope tmp(ar);
      const i64 cols = xf == yf ? ncol : 2LL * ncol;
      double* rg = mode == 1 ? rg_ref_ + r0 : nullptr;
      if (project_float) {
        float* xs = cols * na <= i64(nb) * nm ? wf : ar.alloc<float>(cols * na);
        float* px = ar.alloc<float>(ld * cols);
        phi = ao(c, phi_s, fixed_workspace, cache_floor);
        pt.mark("eval_ao");
        const bool cached = c < projection_chunks_ && ar.valid(projection_tail_);
        if (cached) phif = static_cast<float*>(projection_tail_.data) + phi_off_[c];
        if (!cached || phi_ok_[c] != 2) {
          parallel_for(dev_, ld * na, [=] __device__(i64 i) { phif[i] = static_cast<float>(phi[i]); });
          if (cached) phi_ok_[c] = 2;
        }
        density(c, xc, phif, xf, yf, ncol, xs, px, xf == yf ? px : px + ld * ncol, pv, ew, nw, &pt,
                mode == 3 ? rg_ref_ + r0 : nullptr, rg);
      } else {
        double* xs = ar.alloc<double>(i64(na) * ncol);
        double* px = ar.alloc<double>(ld * cols);
        phi = ao(c, phi_s, fixed_workspace, cache_floor);
        pt.mark("eval_ao");
        density(c, xc, phi, xf, yf, ncol, xs, px, xf == yf ? px : px + ld * ncol, pv, ew, nw, &pt, nullptr, rg);
      }
    }
    pt.mark("density");
    if (mode >= 2) {
      double* pp = pv;
      const double* rr = pv_ref_ + r0;
      parallel_for(dev_, ncomp * n, [=] __device__(i64 i) { pp[i] -= rr[i]; });
    }
    const double* ph = phi;
    const double* vv = pv;
    double* ww = w;
    if (single && project_float) {
      const float* pf0 = phif;
      float* wff = wf;
      matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
        const float* pm = pf0 + m * ld;
        const double weight = 0.5 * vv[g] * static_cast<double>(pm[g]) + vv[n + g] * static_cast<double>(pm[n + g]) +
                              vv[2 * n + g] * static_cast<double>(pm[2 * n + g]) +
                              vv[3 * n + g] * static_cast<double>(pm[3 * n + g]);
        wff[i] = static_cast<float>(weight);
      });
    } else {
      matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
        const double* pm = ph + m * ld;
        const double weight = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                              vv[3 * n + g] * pm[3 * n + g];
        if (single) {
          phif[i] = static_cast<float>(pm[g]);
          wf[i] = static_cast<float>(weight);
        } else {
          ww[i] = weight;
        }
      });
    }
    pt.mark("w");
    if (single) {
      gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, phif, ldf, 0, wf, n, 0, 0.0f, subf, na, 0, 1);
      if (mgga) {
        if (stack_tau_f32) {
          const i64 n3 = 3LL * n;
          const float* pf_g = phif + n;
          float* wff = wf;
          parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
            const i64 k = i % n3, m = i / n3;
            const i64 g = k % n;
            wff[i] = static_cast<float>(vv[4LL * n + g] * static_cast<double>(pf_g[m * ld + k]));
          });
          gemm_batched(dev_, 'T', 'N', na, na, static_cast<int>(n3), 1.0f, phif + n, ldf, 0, wf,
                       static_cast<int>(n3), 0, 1.0f, subf, na, 0, 1);
        } else {
          for (int a = 1; a <= 3; ++a) {
            const i64 off = static_cast<i64>(a) * n;
            float* pf = project_float ? phif + off : phif;
            matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
              const double pg = project_float ? static_cast<double>(pf[m * ld + g]) : ph[m * ld + off + g];
              if (!project_float) pf[i] = static_cast<float>(pg);
              wf[i] = static_cast<float>(vv[4LL * n + g] * pg);
            });
            gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, pf, ldf, 0, wf, n, 0, 1.0f, subf, na, 0, 1);
          }
        }
      }
    } else {
      bool v0_done = false;
#if !defined(LDFT_HIP)
      if (ozaki_enabled(dev_))
        v0_done = batched_ozaki_tn_multi(dev_, n, na, 1, phi, 0, ld, w, n, nullptr, sub, false, 0, xc.window_source);
#endif
      if (!v0_done) gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), w, n, 0.0, sub, na);
      if (split_tau && na >= 96 && n / na >= 4) {
        // Reuse the now-dead n x na W buffer, so splits * na^2 never increases peak memory.
        const int splits = std::min(n / na, 16);
        const dim3 grid((na + 31) / 32, (na + 31) / 32, splits);
        tau_product<<<grid, 128, 0, dev_.stream()>>>(n, na, phi, vv + 4LL * n, w);
        LDFT_CUDA(gpuGetLastError());
        double* sd = sub;
        parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
          const i64 r = i % na, q = i / na;
          const i64 rc = r >= q ? i : r * na + q;
          double s = 0.;
          for (int k = 0; k < splits; ++k) s += ww[rc + k * static_cast<i64>(na) * na];
          sd[i] += s;  // the first (rho, sigma) product is not symmetric
        });
      } else if (mgga) {
        bool tau_done = false;
#if !defined(LDFT_HIP)
        if (try_sym_ozaki)
          tau_done = batched_ozaki_tn_multi(dev_, n, na, 3, phi + n, n, ld, nullptr, 0, vv + 4LL * n, sub,
                                           true, 0, xc.window_source);
#endif
        if (!tau_done && stack_tau) {
          const i64 n3 = 3LL * n;
          double* ww3 = w3;
          parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
            const i64 k = i % n3, m = i / n3;
            const i64 g = k % n;
            ww3[i] = vv[4LL * n + g] * ph[m * ld + n + k];
          });
          gemm(dev_, 'T', 'N', na, na, static_cast<int>(n3), 1.0, phi + n, static_cast<int>(ld), w3,
               static_cast<int>(n3), 1.0, sub, na);
        } else if (!tau_done) {
          for (int a = 1; a <= 3; ++a) {
            const i64 off = static_cast<i64>(a) * n;
            matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
              ww[i] = vv[4LL * n + g] * ph[m * ld + off + g];
            });
            gemm(dev_, 'T', 'N', na, na, n, 1.0, phi + off, static_cast<int>(ld), w, n, 1.0, sub, na);
          }
        }
      }
    }
    pt.mark("gemm_v");
    if (single) scatter_add(c, subf, acc);
    else scatter_add(c, sub, acc);
    const double* e1 = ew;
    const double* n1 = nw;
    if (screened_ueg) {
      const double* pts = points_ + 4LL * chunks_[c].p0;
      const double mu = xc.omega;
      const auto s = reduce_sum<3>(dev_, n, [=] __device__(i64 g, double* a) {
        a[0] += e1[g];
        a[1] += n1[g];
        const double weight = pts[4 * g + 3];
        // Becke weights may be negative; the cutoff applies to density, not weight*density.
        const double rho = weight != 0.0 ? n1[g] / weight : 0.0;
        if (rho > 1e-15) {
          const double rs = cbrt(0.238732414637843 / rho);
          a[2] += n1[g] * (fitted_lr_ueg(rs, mu) - fitted_lr_ueg(kTenXcScreening * rs, mu / kTenXcScreening));
        }
      });
      exc += s[0];
      nel += s[1];
      *screened_ueg += s[2];
    } else if (device_en) {
      // Preserve reduce_sum's block order and compensated finish on the device.
      // No stream synchronization or partial sums sent to the CPU between chunks.
      constexpr int bs = 128;
      const int blocks = std::min(Device::kReduceBlocks, (n + bs - 1) / bs);
      double* part = dev_.reduce_buf();
      detail::reduce_kernel<2><<<blocks, bs, 2 * bs * sizeof(double), dev_.stream()>>>(
          n, [=] __device__(i64 g, double* a) { a[0] += e1[g]; a[1] += n1[g]; }, part);
      LDFT_CUDA(gpuGetLastError());
      parallel_for(dev_, 2, [=] __device__(i64 k) {
        double sum = 0.0, corr = 0.0;
        for (int b = 0; b < blocks; ++b) {
          const double y = part[2 * b + k] - corr;
          const double t = sum + y;
          corr = (t - sum) - y;
          sum = t;
        }
        device_en[k] += sum;
      });
    } else {
      const auto s = reduce_sum<2>(dev_, n, [=] __device__(i64 g, double* a) {
        a[0] += e1[g];
        a[1] += n1[g];
      });
      exc += s[0];
      nel += s[1];
    }
  }
  const double* a = acc;
  parallel_for(dev_, static_cast<i64>(nao) * nao, [=] __device__(i64 i) {
    const i64 r = i % nao, c = i / nao;
    v[i] = a[i] + a[r * nao + c];
  });
  return {exc, nel};
}

std::pair<double, double> GtoGrid::vxc_uks(const GtoXc& xc, const double* xa, const double* ya, int ncola,
                                           const double* xb, const double* yb, int ncolb, double* va, double* vb) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nao = nao_, nm = nact_max_;
  const int maxcol = std::max({ncola, ncolb, 1});
  const int mode = mode_;
  const bool mgga = is_gto_mgga(xc.kind);
  const i64 ncomp = mgga ? 5 : 4;
  if (mode == 1) {
    const std::size_t ref_bytes = static_cast<std::size_t>(10LL * std::max(npoints_, 1)) * sizeof(double);
    if (!pv_ref_uks_) LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&pv_ref_uks_), ref_bytes));
    if (!rg_ref_uks_) LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&rg_ref_uks_), ref_bytes));
    ref_kind_uks_ = xc.kind;
  } else if (mode >= 2) {
    LDFT_REQUIRE(ref_kind_uks_ == xc.kind && pv_ref_uks_ && rg_ref_uks_,
                 "gto: incremental UKS XC without a matching reference");
  }
  const bool single = single_ || mode >= 2;
  const bool dens_f32 = single_ || mode == 3;
  const bool fixed_workspace = !single && !dens_f32 && !ozaki_enabled(dev_);
  const bool stack_dens = mgga && !dens_f32 && ncola > 0 && ncolb > 0 && ya == xa && yb == xb;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* xs = dens_f32 ? nullptr : ar.alloc<double>(static_cast<i64>(nm) * (stack_dens ? (ncola + ncolb) : maxcol));
  double* px_both = stack_dens ? ar.alloc<double>(4LL * nb * (ncola + ncolb)) : nullptr;
  double* pxa = stack_dens ? px_both : (ncola > 0 ? ar.alloc<double>(4LL * nb * ncola) : nullptr);
  double* pya = (ncola > 0 && ya != xa) ? ar.alloc<double>(4LL * nb * ncola) : pxa;
  double* pxb = stack_dens ? nullptr : (ncolb > 0 ? ar.alloc<double>(4LL * nb * ncolb) : nullptr);
  double* pyb = (ncolb > 0 && yb != xb) ? ar.alloc<double>(4LL * nb * ncolb) : pxb;
  double* pva = ar.alloc<double>(5LL * nb);
  double* pvb = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  const i64 nn = static_cast<i64>(nao) * nao;
  double* acc_a = ar.alloc_zero<double>(nn);
  double* acc_b = ar.alloc_zero<double>(nn);

  // Dual-spin stacked GEMMs + 3*n-stacked mGGA tau GEMM:
  //   - 2 GEMMs per chunk instead of 8 (phi A-matrix sliced once across both spins & all 3 grad axes)
  //   - In FP32, cast phi (4n x na) ONCE per chunk and reuse for density projection, w, and 3n tau!
  const std::size_t dual_bytes =
      single ? (static_cast<std::size_t>(4LL * nb * nm + (mgga ? 6LL : 2LL) * nb * nm + 2LL * nm * nm) * sizeof(float))
             : (static_cast<std::size_t>((mgga ? 6LL : 2LL) * nb * nm + 2LL * nm * nm) * sizeof(double));
  const bool dual_stack = mgga && (!single || mode >= 2) && (ar.capacity() - ar.used() > 2 * dual_bytes + (128ULL << 20));
  double* w = single ? nullptr : ar.alloc<double>((dual_stack ? (mgga ? 6LL : 2LL) : 1LL) * nb * nm);
  double* sub = single ? nullptr : ar.alloc<double>((dual_stack ? 2LL : 1LL) * nm * nm);
  float* ph4f = (single || dens_f32) ? ar.alloc<float>(4LL * nb * nm) : nullptr;
  float* wf = single ? ar.alloc<float>((dual_stack ? (mgga ? 6LL : 2LL) : 1LL) * nb * nm) : nullptr;
  float* subf = single ? ar.alloc<float>((dual_stack ? 2LL : 1LL) * nm * nm) : nullptr;
  float* xsf = dens_f32 ? ar.alloc<float>(static_cast<i64>(nm) * maxcol) : nullptr;
  float* pf_dens = dens_f32 ? ar.alloc<float>(4LL * nb * maxcol) : nullptr;
  const bool split_tau = mgga && fixed_workspace && !dual_stack && dev_.fp64_ratio() >= 16 &&
                         !dev_.gemm_emulation_mode();

  double exc = 0.0, nel = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    if (single || dens_f32) {
      const i64 nph = static_cast<i64>(ld) * na;
      const double* ph0 = phi;
      float* p4 = ph4f;
      parallel_for(dev_, nph, [=] __device__(i64 i) { p4[i] = static_cast<float>(ph0[i]); });
    }
    if (!dens_f32) {
      if (stack_dens) {
        gather_rows(c, xa, ncola, xs);
        gather_rows(c, xb, ncolb, xs + static_cast<i64>(na) * ncola);
        dense_proj_f64(dev_, static_cast<int>(ld), na, ncola + ncolb, phi, xs, px_both);
        pxb = px_both + ld * ncola;
        pyb = pxb;
      } else {
        if (ncola > 0) {
          gather_rows(c, xa, ncola, xs);
          dense_proj_f64(dev_, static_cast<int>(ld), na, ncola, phi, xs, pxa);
          if (ya != xa) {
            gather_rows(c, ya, ncola, xs);
            dense_proj_f64(dev_, static_cast<int>(ld), na, ncola, phi, xs, pya);
          }
        }
        if (ncolb > 0) {
          gather_rows(c, xb, ncolb, xs);
          dense_proj_f64(dev_, static_cast<int>(ld), na, ncolb, phi, xs, pxb);
          if (yb != xb) {
            gather_rows(c, yb, ncolb, xs);
            dense_proj_f64(dev_, static_cast<int>(ld), na, ncolb, phi, xs, pyb);
          }
        }
      }
    } else {
      auto proj_f32 = [&](const double* xmat, int ncol, double* out) {
        gather_rows(c, xmat, ncol, xsf);
        const i64 npx = static_cast<i64>(ld) * ncol;
        gemm_batched(dev_, 'N', 'N', static_cast<int>(ld), ncol, na, 1.0f, ph4f, static_cast<int>(ld), 0,
                     xsf, na, 0, 0.0f, pf_dens, static_cast<int>(ld), 0, 1);
        const float* pfd = pf_dens;
        parallel_for(dev_, npx, [=] __device__(i64 i) { out[i] = static_cast<double>(pfd[i]); });
      };
      if (ncola > 0) {
        proj_f32(xa, ncola, pxa);
        if (ya != xa) proj_f32(ya, ncola, pya);
      }
      if (ncolb > 0) {
        proj_f32(xb, ncolb, pxb);
        if (yb != xb) proj_f32(yb, ncolb, pyb);
      }
    }
    const i64 r0a = 10LL * chunks_[c].p0;
    const i64 r0b = r0a + 5LL * n;
    density_and_potential_uks(dev_, xc, n, ncola, pxa, pya, ncolb, pxb, pyb, points_ + 4LL * chunks_[c].p0, pva, pvb, ew,
                              nw, mode == 3 ? rg_ref_uks_ + r0a : nullptr, mode == 3 ? rg_ref_uks_ + r0b : nullptr,
                              mode == 1 ? rg_ref_uks_ + r0a : nullptr, mode == 1 ? rg_ref_uks_ + r0b : nullptr);
    if (mode == 1) {
      dev_.copy(pv_ref_uks_ + r0a, pva, ncomp * n * sizeof(double));
      dev_.copy(pv_ref_uks_ + r0b, pvb, ncomp * n * sizeof(double));
    } else if (mode >= 2) {
      double* ppa = pva;
      double* ppb = pvb;
      const double* rra = pv_ref_uks_ + r0a;
      const double* rrb = pv_ref_uks_ + r0b;
      parallel_for(dev_, ncomp * n, [=] __device__(i64 i) {
        ppa[i] -= rra[i];
        ppb[i] -= rrb[i];
      });
    }
    const double* ph = phi;
    const double* va_p = pva;
    const double* vb_p = pvb;
    if (dual_stack) {
      const i64 nna = static_cast<i64>(n) * na;
      if (single) {
        float* wff = wf;
        parallel_for(dev_, 2LL * nna, [=] __device__(i64 i) {
          const i64 sp = i / nna;
          const i64 j = i - sp * nna;
          const i64 g = j % n, m = j / n;
          const double* pm = ph + m * ld;
          const double* vv = (sp == 0) ? va_p : vb_p;
          wff[i] = static_cast<float>(0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                                      vv[3 * n + g] * pm[3 * n + g]);
        });
        gemm_batched(dev_, 'T', 'N', na, 2 * na, n, 1.0f, ph4f, static_cast<int>(ld), 0, wf, n, 0, 0.0f, subf, na, 0,
                     1);
        if (mgga) {
          const i64 n3 = 3LL * n;
          const i64 n3na = n3 * na;
          parallel_for(dev_, 2LL * n3na, [=] __device__(i64 i) {
            const i64 sp = i / n3na;
            const i64 j = i - sp * n3na;
            const i64 k = j % n3, m = j / n3;
            const i64 g = k % n;
            const double* vv = (sp == 0) ? va_p : vb_p;
            wff[i] = static_cast<float>(vv[4LL * n + g] * ph[m * ld + n + k]);
          });
          gemm_batched(dev_, 'T', 'N', na, 2 * na, static_cast<int>(n3), 1.0f, ph4f + n, static_cast<int>(ld), 0, wf,
                       static_cast<int>(n3), 0, 1.0f, subf, na, 0, 1);
        }
        scatter_add(c, subf, acc_a);
        scatter_add(c, subf + static_cast<i64>(na) * na, acc_b);
      } else {
        double* ww = w;
        parallel_for(dev_, 2LL * nna, [=] __device__(i64 i) {
          const i64 sp = i / nna;
          const i64 j = i - sp * nna;
          const i64 g = j % n, m = j / n;
          const double* pm = ph + m * ld;
          const double* vv = (sp == 0) ? va_p : vb_p;
          ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                  vv[3 * n + g] * pm[3 * n + g];
        });
        gemm(dev_, 'T', 'N', na, 2 * na, n, 1.0, phi, static_cast<int>(ld), w, n, 0.0, sub, na);
        if (mgga) {
          const i64 n3 = 3LL * n;
          const i64 n3na = n3 * na;
          parallel_for(dev_, 2LL * n3na, [=] __device__(i64 i) {
            const i64 sp = i / n3na;
            const i64 j = i - sp * n3na;
            const i64 k = j % n3, m = j / n3;
            const i64 g = k % n;
            const double* vv = (sp == 0) ? va_p : vb_p;
            ww[i] = vv[4LL * n + g] * ph[m * ld + n + k];
          });
          gemm(dev_, 'T', 'N', na, 2 * na, static_cast<int>(n3), 1.0, phi + n, static_cast<int>(ld), w,
               static_cast<int>(n3), 1.0, sub, na);
        }
        scatter_add(c, sub, acc_a);
        scatter_add(c, sub + static_cast<i64>(na) * na, acc_b);
      }
    } else {
      for (int sp = 0; sp < 2; ++sp) {
        const double* vv = (sp == 0) ? pva : pvb;
        double* acc_sp = (sp == 0) ? acc_a : acc_b;
        if (single) {
          float* wff = wf;
          matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
            const double* pm = ph + m * ld;
            wff[i] = static_cast<float>(0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                                        vv[3 * n + g] * pm[3 * n + g]);
          });
          gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, ph4f, static_cast<int>(ld), 0, wf, n, 0, 0.0f, subf, na, 0, 1);
          if (mgga) {
            for (int a = 1; a <= 3; ++a) {
              const i64 off = static_cast<i64>(a) * n;
              matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
                wff[i] = static_cast<float>(vv[4LL * n + g] * ph[m * ld + off + g]);
              });
              gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, ph4f + off, static_cast<int>(ld), 0, wf, n, 0, 1.0f, subf,
                           na, 0, 1);
            }
          }
          scatter_add(c, subf, acc_sp);
        } else {
          double* ww = w;
          matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
            const double* pm = ph + m * ld;
            ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                    vv[3 * n + g] * pm[3 * n + g];
          });
          gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), w, n, 0.0, sub, na);
          if (split_tau && na >= 96 && n / na >= 4) {
            const int splits = std::min(n / na, 16);
            const dim3 grid((na + 31) / 32, (na + 31) / 32, splits);
            tau_product<<<grid, 128, 0, dev_.stream()>>>(n, na, phi, vv + 4LL * n, w);
            LDFT_CUDA(gpuGetLastError());
            double* sd = sub;
            parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
              const i64 r = i % na, q = i / na;
              const i64 rc = r >= q ? i : r * na + q;
              double s = 0.;
              for (int k = 0; k < splits; ++k) s += ww[rc + k * static_cast<i64>(na) * na];
              sd[i] += s;
            });
          } else if (mgga) {
            for (int a = 1; a <= 3; ++a) {
              const i64 off = static_cast<i64>(a) * n;
              matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
                ww[i] = vv[4LL * n + g] * ph[m * ld + off + g];
              });
              gemm(dev_, 'T', 'N', na, na, n, 1.0, phi + off, static_cast<int>(ld), w, n, 1.0, sub, na);
            }
          }
          scatter_add(c, sub, acc_sp);
        }
      }
    }
    const double* e1 = ew;
    const double* n1 = nw;
    const auto s = reduce_sum<2>(dev_, n, [=] __device__(i64 g, double* a) {
      a[0] += e1[g];
      a[1] += n1[g];
    });
    exc += s[0];
    nel += s[1];
  }
  const double* aa = acc_a;
  const double* ab = acc_b;
  parallel_for(dev_, nn, [=] __device__(i64 i) {
    const i64 r = i % nao, c = i / nao;
    const i64 t = r * nao + c;
    va[i] = aa[i] + aa[t];
    vb[i] = ab[i] + ab[t];
  });
  return {exc, nel};
}

namespace {

constexpr int kVv10Tile = 128;

// Tiled O(N_act^2) GPU kernel for Vydrov & Van Voorhis (J. Chem. Phys. 133, 244103 (2010)) VV10 nonlocal
// correlation: accumulates F_i = sum_j w_j rho_j Phi_ij, U_i = sum_j w_j rho_j dPhi_ij/dg_i,
// and W_i = sum_j w_j rho_j R_ij^2 dPhi_ij/dg_i.
__global__ void vv10_pair_kernel(int nact, const double* __restrict__ ax, const double* __restrict__ ay,
                                 const double* __restrict__ az, const double* __restrict__ awrho,
                                 const double* __restrict__ aw0, const double* __restrict__ akap,
                                 double* __restrict__ out_F, double* __restrict__ out_U, double* __restrict__ out_W) {
  __shared__ double sx[kVv10Tile], sy[kVv10Tile], sz[kVv10Tile];
  __shared__ double swr[kVv10Tile], sw0[kVv10Tile], skap[kVv10Tile];
  const int i = blockIdx.x * kVv10Tile + threadIdx.x;
  const bool valid = (i < nact);
  double xi = 0.0, yi = 0.0, zi = 0.0, w0i = 1.0, kapi = 1.0;
  if (valid) {
    xi = ax[i];
    yi = ay[i];
    zi = az[i];
    w0i = aw0[i];
    kapi = akap[i];
  }
  double Fi = 0.0, Ui = 0.0, Wi = 0.0;
  for (int base = 0; base < nact; base += kVv10Tile) {
    const int jg = base + threadIdx.x;
    if (jg < nact) {
      sx[threadIdx.x] = ax[jg];
      sy[threadIdx.x] = ay[jg];
      sz[threadIdx.x] = az[jg];
      swr[threadIdx.x] = awrho[jg];
      sw0[threadIdx.x] = aw0[jg];
      skap[threadIdx.x] = akap[jg];
    }
    __syncthreads();
    if (valid) {
      const int lim = (nact - base < kVv10Tile) ? (nact - base) : kVv10Tile;
      for (int j = 0; j < lim; ++j) {
        const double dx = xi - sx[j];
        const double dy = yi - sy[j];
        const double dz = zi - sz[j];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double gi = w0i * r2 + kapi;
        const double gj = sw0[j] * r2 + skap[j];
        const double inv_gi = 1.0 / gi;
        const double inv_sum = 1.0 / (gi + gj);
        const double wphi = swr[j] * (-1.5 * inv_gi * inv_sum / gj);
        Fi += wphi;
        const double dgi = -wphi * (inv_gi + inv_sum);
        Ui += dgi;
        Wi += r2 * dgi;
      }
    }
    __syncthreads();
  }
  if (valid) {
    out_F[i] = Fi;
    out_U[i] = Ui;
    out_W[i] = Wi;
  }
}

}  // namespace

std::pair<double, double> GtoGrid::vv10(double b, double c_param, const double* xf, const double* yf, int ncol,
                                        double* v) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nao = nao_, nm = nact_max_, N = npoints_;
  const i64 nn = static_cast<i64>(nao) * nao;
  if (ncol == 0 || N == 0) {
    parallel_for(dev_, nn, [=] __device__(i64 i) { v[i] = 0.0; });
    return {0.0, 0.0};
  }
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol);
  double* px = ar.alloc<double>(4LL * nb * ncol);
  double* py = yf != xf ? ar.alloc<double>(4LL * nb * ncol) : px;
  double* rho_all = ar.alloc<double>(N);
  double* gx_all = ar.alloc<double>(N);
  double* gy_all = ar.alloc<double>(N);
  double* gz_all = ar.alloc<double>(N);

  // Pass 1: evaluate total density and gradient across all chunks
  for (int ch = 0; ch < static_cast<int>(chunks_.size()); ++ch) {
    const int n = chunks_[ch].n, na = chunks_[ch].na, p0 = chunks_[ch].p0;
    if (na == 0) {
      parallel_for(dev_, n, [=] __device__(i64 g) {
        rho_all[p0 + g] = 0.0;
        gx_all[p0 + g] = gy_all[p0 + g] = gz_all[p0 + g] = 0.0;
      });
      continue;
    }
    const i64 ld = 4LL * n;
    const double* phi = ao(ch, phi_s, !ozaki_enabled(dev_));
    gather_rows(ch, xf, ncol, xs);
    dense_proj_f64(dev_, static_cast<int>(ld), na, ncol, phi, xs, px);
    if (yf != xf) {
      gather_rows(ch, yf, ncol, xs);
      dense_proj_f64(dev_, static_cast<int>(ld), na, ncol, phi, xs, py);
    }
    parallel_for(dev_, n, [=] __device__(i64 g) {
      double r = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
      for (int k = 0; k < ncol; ++k) {
        const double* xk = px + k * ld;
        const double* yk = py + k * ld;
        const double x0 = xk[g], y0 = yk[g];
        r += x0 * y0;
        gx += xk[n + g] * y0 + x0 * yk[n + g];
        gy += xk[2 * n + g] * y0 + x0 * yk[2 * n + g];
        gz += xk[3 * n + g] * y0 + x0 * yk[3 * n + g];
      }
      rho_all[p0 + g] = r;
      gx_all[p0 + g] = gx;
      gy_all[p0 + g] = gy;
      gz_all[p0 + g] = gz;
    });
  }

  // Pass 2: compact active grid points (rho > 1e-10 and |w| > 1e-15) and run tiled VV10 kernel
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kFourPiOver3 = 4.0 * kPi / 3.0;
  const double kap_fac = b * 1.5 * kPi * std::pow(1.0 / (9.0 * kPi), 1.0 / 6.0);
  const double beta = (1.0 / 32.0) * std::pow(3.0 / (b * b), 0.75);

  int* d_nact = ar.alloc_zero<int>(1);
  int* act_orig = ar.alloc<int>(N);
  double* ax = ar.alloc<double>(N);
  double* ay = ar.alloc<double>(N);
  double* az = ar.alloc<double>(N);
  double* awrho = ar.alloc<double>(N);
  double* aw0 = ar.alloc<double>(N);
  double* akap = ar.alloc<double>(N);
  const double* pts = points_;
  parallel_for(dev_, N, [=] __device__(i64 g) {
    const double r = rho_all[g];
    const double w = pts[4 * g + 3];
    if (r <= 1e-10 || fabs(w) <= 1e-15) return;
    const double gx = gx_all[g], gy = gy_all[g], gz = gz_all[g];
    const double sig = gx * gx + gy * gy + gz * gz;
    const double r2 = r * r;
    const double wg2 = c_param * (sig / r2) * (sig / r2);
    const double w0 = sqrt(wg2 + kFourPiOver3 * r);
    const double kap = kap_fac * pow(r, 1.0 / 6.0);
    const int idx = atomicAdd(d_nact, 1);
    act_orig[idx] = static_cast<int>(g);
    ax[idx] = pts[4 * g];
    ay[idx] = pts[4 * g + 1];
    az[idx] = pts[4 * g + 2];
    awrho[idx] = w * r;
    aw0[idx] = w0;
    akap[idx] = kap;
  });
  int nact = 0;
  dev_.download(&nact, d_nact, sizeof(int));

  double* pv_all = ar.alloc_zero<double>(4LL * N);
  double* ew_all = ar.alloc_zero<double>(N);
  if (nact > 0) {
    double* out_F = ar.alloc<double>(nact);
    double* out_U = ar.alloc<double>(nact);
    double* out_W = ar.alloc<double>(nact);
    const int blocks = (nact + kVv10Tile - 1) / kVv10Tile;
    vv10_pair_kernel<<<blocks, kVv10Tile, 0, dev_.stream()>>>(nact, ax, ay, az, awrho, aw0, akap, out_F, out_U, out_W);
    LDFT_CUDA(gpuGetLastError());
    parallel_for(dev_, nact, [=] __device__(i64 idx) {
      const i64 g = act_orig[idx];
      const double r = rho_all[g];
      const double gx = gx_all[g], gy = gy_all[g], gz = gz_all[g];
      const double sig = gx * gx + gy * gy + gz * gz;
      const double w = pts[4 * g + 3];
      const double w0 = aw0[idx], kap = akap[idx];
      const double Fi = out_F[idx], Ui = out_U[idx], Wi = out_W[idx];
      const double r2 = r * r, r4 = r2 * r2;
      const double dkap_dr = kap / (6.0 * r);
      const double dw0_dr = (kFourPiOver3 - 4.0 * c_param * sig * sig / (r4 * r)) / (2.0 * w0);
      const double dw0_ds = (c_param * sig) / (w0 * r4);
      const double vrho = beta + Fi + r * (dkap_dr * Ui + dw0_dr * Wi);
      const double vsig = r * dw0_ds * Wi;
      pv_all[g] = w * vrho;
      pv_all[N + g] = w * 2.0 * vsig * gx;
      pv_all[2LL * N + g] = w * 2.0 * vsig * gy;
      pv_all[3LL * N + g] = w * 2.0 * vsig * gz;
      ew_all[g] = w * r * (beta + 0.5 * Fi);
    });
  }

  // Pass 3: assemble AO potential matrix V_mn and reduce energy / electron count
  double* wbuf = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* acc = ar.alloc_zero<double>(nn);
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int ch = 0; ch < static_cast<int>(chunks_.size()); ++ch) {
    const int n = chunks_[ch].n, na = chunks_[ch].na, p0 = chunks_[ch].p0;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(ch, phi_s, fixed_workspace);
    parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
      const i64 g = i % n, m = i / n;
      const i64 gg = p0 + g;
      const double* pm = phi + m * ld;
      wbuf[i] = 0.5 * pv_all[gg] * pm[g] + pv_all[N + gg] * pm[n + g] + pv_all[2LL * N + gg] * pm[2 * n + g] +
                pv_all[3LL * N + gg] * pm[3 * n + g];
    });
    gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), wbuf, n, 0.0, sub, na);
    scatter_add(ch, sub, acc);
  }
  parallel_for(dev_, nn, [=] __device__(i64 i) {
    const i64 r = i % nao, c = i / nao;
    v[i] = acc[i] + acc[r * nao + c];
  });
  const auto totals = reduce_sum<2>(dev_, N, [=] __device__(i64 g, double* a) {
    a[0] += ew_all[g];
    a[1] += pts[4 * g + 3] * rho_all[g];
  });
  return {totals[0], totals[1]};
}

namespace {
// The angular part of Maximoff & Scuseria, Chem. Phys. Lett. 390
// (2004), has no radial derivative. On a complete real solid-harmonic
// shell every (r-R) x grad is an exact mixing of that shell's AOs.
// Use the Fischer product <x^a,x^b> = a! delta_ab to project back
// to the actual cart2sph supplied by the caller. Verify the polynomial
// identity, so nonstandard transforms or different origins stay direct.
constexpr int max_sph = 13;
double* angular_map(Device& dev, int nshell, const Shell* shells, const int* sph, const double* c2s,
                    int nc, int nao, const double* centres) {
  auto& ar = dev.arena();
  auto* map = ar.alloc<double>(3LL * max_sph * nao);
  auto* invalid = ar.alloc_zero<int>(1);
  parallel_for(dev, 3LL * nshell * max_sph, [=] __device__(i64 k) {
    const int s = k / (3 * max_sph), axis = (k / max_sph) % 3, m = k % max_sph;
    const auto sh = shells[s];
    const int l = sh.l, width = 2 * l + 1, ncart = (l + 1) * (l + 2) / 2;
    if (m >= width) return;
    const int row = sph[s] + m;
    if (centres[3 * row + axis] != sh.center[axis]) atomicExch(invalid, 1);
    const int y = (axis + 1) % 3, z = (axis + 2) % 3;
    constexpr int fact[] = {1, 1, 2, 6, 24, 120, 720};
    double target[kMaxGridCart] = {}, weight[kMaxGridCart];
    const auto* t = c2s + i64(sph[s]) * nc + sh.cart;
    for (int h = 0, i = 0; h <= l; ++h) {
      for (int r = 0; r <= h; ++r, ++i) {
        const int e[] = {l - h, h - r, r};
        weight[i] = fact[e[0]] * fact[e[1]] * fact[e[2]];
        const double a = t[i + i64(m) * nc];
        for (int sign = 1; sign >= -1; sign -= 2) {
          const int from = sign > 0 ? z : y, to = sign > 0 ? y : z;
          if (!e[from]) continue;
          const int h1 = h + (from == 0) - (to == 0), r1 = r + (to == 2) - (from == 2);
          target[h1 * (h1 + 1) / 2 + r1] += sign * e[from] * a;
        }
      }
    }
    auto* out = map + (3LL * row + axis) * max_sph;
    for (int j = 0; j < width; ++j) {
      double dot = 0., norm = 0.;
      for (int i = 0; i < ncart; ++i) {
        const double b = t[i + i64(j) * nc];
        dot += b * weight[i] * target[i];
        norm += b * weight[i] * b;
      }
      out[j] = dot / norm;
    }
    for (int i = 0; i < ncart; ++i) {
      double residual = target[i];
      for (int j = 0; j < width; ++j) residual -= out[j] * t[i + i64(j) * nc];
      if (!(fabs(residual) <= 1.e-12)) atomicExch(invalid, 1);
    }
  });
  int error;
  dev.download(&error, invalid, sizeof(int));
  return error ? nullptr : map;
}
}  // namespace

void GtoGrid::vxc_giao(const GtoXc& xc, const double* xf, const double* yf, int ncol, double* v) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown GIAO XC kind " << xc.kind);
  // (R_m x r)_x is linear in R_m: with the symmetric
  //   T^a_mn = int r_a [vrho phi_m phi_n + u . (grad phi_m phi_n + phi_m grad phi_n)] + int u_a phi_m phi_n,
  // u = 2 vsigma grad rho, = C_a + C_a^T, C_a = Phi0^T (r_a w + u_a phi0 / 2), w = vrho phi0 / 2 + u . grad phi
  // (the integrand of vxc), int v[g_x,m phi_n] = (R_m,y T^z_mn - R_m,z T^y_mn) / 2; then minus its transpose.
  // For meta-GGAs (tau_phys = 1/2 sum |(-i grad + 1/2 B x r) psi|^2, Maximoff & Scuseria CPL 390, 408 (2004)),
  // with q = 1/4 w v_tau (stored in pv[4n..5n)):
  //   V_tau^(1),x_rq = [(R_r - R_q) x M_rq]_x + (A^x_rq - A^x_qr),
  // where M^a_rq = int q r_a (grad phi_r . grad phi_q) (symmetric, accumulated directly into C_a so T^a adds 2 M^a),
  // and A^x_rq = int q [(r - R_q) x grad phi_r]_x phi_q. Evaluate angular momentum about the differentiated
  // AO's own centre R_r instead. The omitted term in A - A^T is (R_r - R_q) x int q grad(phi_r phi_q):
  // add 2 q grad phi to the existing C_a right factor, since assembly multiplies C_a + C_a^T by 1/2.
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc_giao");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const bool mgga = is_gto_mgga(xc.kind);
  double* phi_s = ar.alloc<double>(4LL * nb * nm);  // scratch without the AO cache
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* lhs = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* xs = ncol > 0 ? ar.alloc<double>(static_cast<i64>(nm) * ncol) : nullptr;
  double* px = ncol > 0 ? ar.alloc<double>(4LL * nb * ncol) : nullptr;
  double* py = (ncol > 0 && yf != xf) ? ar.alloc<double>(4LL * nb * ncol) : px;
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pv = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  const i64 nn = static_cast<i64>(nao) * nao;
  double* acc = ar.alloc_zero<double>(3 * nn);  // C_a (+ M_a for mGGA) accumulated, a = x, y, z
  double* w3 = mgga ? ar.alloc<double>(3LL * nb * nm) : nullptr;
  double* qphi0 = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* lbuf = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* acc_l = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  const double* R = centres_;
  const int* so = sph_;
  const auto* sh = shells_;
  const std::size_t extra = (3LL * max_sph * nao + nn) * sizeof(double) + 4096;
  const bool compact = mgga && !cartesian_ && nao >= 64 && window_digits(dev_, xc) &&
                       ar.capacity() - ar.used() >= extra + (64ULL << 20);
  auto* rotations = compact ? angular_map(dev_, nshell_, sh, so, c2s_, ncart_, nao, R) : nullptr;
  auto* moment = rotations ? ar.alloc_zero<double>(nn) : nullptr;
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    pt.mark("other");
    const double* phi = ao(c, phi_s, fixed_workspace);
    pt.mark("eval_ao");
    density(c, xc, phi, xf, yf, ncol, xs, px, py, pv, ew, nw, &pt);
    pt.mark("density");
    const double* ph = phi;
    const double* vv = pv;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    // Keep Ozaki for wide panels. On weak-FP64 CUDA devices split the
    // long TN reduction into the existing w3 scratch: splits * na <= n.
    int splits = 0;
#if !defined(LDFT_HIP)
    const bool narrow = na >= 32 && na <= 64 && window_digits(dev_, xc);
    if (mgga && !narrow && response_dgemm(xc, true, na) && n >= 4 * na && dev_.fp64_ratio() >= 16 &&
        !dev_.gemm_emulation_mode()) {
      splits = std::min(n / na, 24);
      const dim3 grid((na + 15) / 16, (na + 15) / 16, splits);
      tau_moments<<<grid, 64, 0, dev_.stream()>>>(n, na, phi, vv + 4LL * n, pts, act_ao_ + chunks_[c].a0, R, w3);
      LDFT_CUDA(gpuGetLastError());
      pt.mark("tau_moments");
    }
#endif
    for (int a = 0; a < 3; ++a) {
      // Form the common potential and its first moment in one pass over Phi.
      matrix_for(dev_, n, na, [=] __device__(i64 g, i64 m, i64 i) {
        const double* pm = ph + m * ld;
        double weight;
        if (a == 0) {
          weight = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                   vv[3 * n + g] * pm[3 * n + g];
          w[i] = weight;
        } else {
          weight = w[i];
        }
        lhs[i] = pts[4 * g + a] * weight + 0.5 * vv[(a + 1) * n + g] * pm[g];
        if (mgga) lhs[i] += 2.0 * vv[4LL * n + g] * pm[(a + 1) * n + g];
      });
      pt.mark("lhs");
      magnetic_tn(dev_, xc, na, n, phi, static_cast<int>(ld), lhs, n, sub);
      if (splits) {
        // Only M is symmetric; the preceding density/gradient product is not.
        parallel_for(dev_, i64(na) * na, [=] __device__(i64 i) {
          const i64 r = i % na, q = i / na, rc = r >= q ? i : r * na + q;
          double s = 0.;
          for (int k = 0; k < splits; ++k) s += w3[rc + i64(na) * na * (a + 3 * k)];
          sub[i] += s;
        });
      } else if (mgga && !symmetric_moment(dev_, xc, n, na, ph, pts, a, vv + 4LL * n, w3, sub)) {
        const i64 n3 = 3LL * n;
        double* ww3 = w3;
        parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
          const i64 k = i % n3, m = i / n3;
          const i64 g = k % n;
          ww3[i] = pts[4 * g + a] * vv[4LL * n + g] * ph[m * ld + n + k];
        });
        if (!window_field_tn(dev_, xc, na, int(n3), phi + n, int(ld), w3, int(n3), 1., sub))
          response_gemm(dev_, xc, 'T', na, int(n3), phi + n, int(ld), w3, int(n3), 1., sub);
      }
      pt.mark("gemm");
      scatter_add(c, sub, acc + static_cast<i64>(a) * nn);
      pt.mark("scatter");
    }
    if (mgga) {
      double* qp = qphi0;
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        qp[i] = vv[4LL * n + g] * ph[m * ld + g];
      });
      if (rotations) {
        magnetic_tn(dev_, xc, na, n, phi, int(ld), qphi0, n, sub);
        scatter_add(c, sub, moment);
        continue;
      }
      const int* ids = act_ao_ + chunks_[c].a0;
      double* lb = lbuf;
      for (int x = 0; x < 3; ++x) {
        const int y = (x + 1) % 3, z = (x + 2) % 3;
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
          const i64 g = i % n, m = i / n;
          const double* pm = ph + m * ld;
          const double* origin = R + 3LL * ids[m];
          lb[i] = (pts[4 * g + y] - origin[y]) * pm[(z + 1) * n + g] -
                  (pts[4 * g + z] - origin[z]) * pm[(y + 1) * n + g];
        });
        magnetic_tn(dev_, xc, na, n, lbuf, n, qphi0, n, sub);
        scatter_add(c, sub, acc_l + static_cast<i64>(x) * nn);
      }
    }
  }
  if (rotations) {
    const int nshell = nshell_;
    parallel_for(dev_, 3LL * nshell * nao, [=] __device__(i64 k) {
      const int axis = k % 3, s = k / 3 % nshell, q = k / (3 * nshell);
      const int width = 2 * sh[s].l + 1, start = so[s];
      for (int m = 0; m < width; ++m) {
        const auto* mix = rotations + (3LL * (start + m) + axis) * max_sph;
        double value = 0.;
        for (int j = 0; j < width; ++j) value += mix[j] * moment[start + j + i64(q) * nao];
        acc_l[start + m + i64(q) * nao + axis * nn] = value;
      }
    });
  }
  // T^a = C_a + C_a^T in place of acc (upper and lower together: each pair once)
  double* t = acc;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
    if (r > q) return;
    const double s = t[i] + t[k * nn + q + r * static_cast<i64>(nao)];
    t[i] = s;
    t[k * nn + q + r * static_cast<i64>(nao)] = s;
  });
  const double* al = acc_l;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {  // column-major: element (r, q) of block k at r + q nao
    const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
    const int y = static_cast<int>((k + 1) % 3), z = static_cast<int>((k + 2) % 3);
    const double* Ty = t + y * nn;
    const double* Tz = t + z * nn;
    double val = 0.5 * ((R[3 * r + y] - R[3 * q + y]) * Tz[j] - (R[3 * r + z] - R[3 * q + z]) * Ty[j]);
    if (mgga) {
      const i64 jt = q + r * static_cast<i64>(nao);
      const double* Lx = al + k * nn;
      val += Lx[j] - Lx[jt];
    }
    v[i] = val;
  });
}

std::array<double, 3> GtoGrid::vxc_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ,
                                       double* va, double* vb) {
  LDFT_REQUIRE(xc.kind == kGtoLda || xc.kind == kGtoPbe, "gto: UKS XC supports only LDA and PBE");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc_uks");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  const bool single = single_;
  const bool fixed_workspace = !single && !ozaki_enabled(dev_);
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* xsa = single ? nullptr : ar.alloc<double>(static_cast<i64>(nm) * std::max(na_occ, 1));
  double* xsb = single ? nullptr : ar.alloc<double>(static_cast<i64>(nm) * std::max(nb_occ, 1));
  double* pxa = ar.alloc<double>(4LL * nb * std::max(na_occ, 1));
  double* pxb = ar.alloc<double>(4LL * nb * std::max(nb_occ, 1));
  double* sub = single ? nullptr : ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pva = ar.alloc<double>(4LL * nb);
  double* pvb = ar.alloc<double>(4LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nwa = ar.alloc<double>(nb);
  double* nwb = ar.alloc<double>(nb);
  double* acc_a = ar.alloc_zero<double>(nn);
  double* acc_b = ar.alloc_zero<double>(nn);
  float* phif = single ? ar.alloc<float>(static_cast<i64>(nb) * nm) : nullptr;
  float* wf = single ? ar.alloc<float>(static_cast<i64>(nb) * nm) : nullptr;
  float* subf = single ? ar.alloc<float>(static_cast<i64>(nm) * nm) : nullptr;
  double exc = 0.0, nel_a = 0.0, nel_b = 0.0;
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    density_uks(c, xc, phi, xa, na_occ, xb, nb_occ, xsa, xsb, pxa, pxb, pva, pvb, ew, nwa, nwb, &pt, single);
    const double* ph = phi;
    double* ww = w;
    if (single) {
      float* pf = phif;
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        pf[i] = static_cast<float>(ph[m * ld + g]);
      });
    }
    const double* pvs[2] = {pva, pvb};
    double* accs[2] = {acc_a, acc_b};
    for (int spin = 0; spin < 2; ++spin) {
      const double* vv = pvs[spin];
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        const double* pm = ph + m * ld;
        ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                vv[3 * n + g] * pm[3 * n + g];
      });
      if (single) {
        float* wff = wf;
        const double* wd = w;
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) { wff[i] = static_cast<float>(wd[i]); });
        gemm_batched(dev_, 'T', 'N', na, na, n, 1.0f, phif, n, 0, wf, n, 0, 0.0f, subf, na, 0, 1);
        scatter_add(c, subf, accs[spin]);
      } else {
        gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), w, n, 0.0, sub, na);
        scatter_add(c, sub, accs[spin]);
      }
    }
    const double *e1 = ew, *na1 = nwa, *nb1 = nwb;
    const auto s = reduce_sum<3>(dev_, n, [=] __device__(i64 g, double* a) {
      a[0] += e1[g];
      a[1] += na1[g];
      a[2] += nb1[g];
    });
    exc += s[0];
    nel_a += s[1];
    nel_b += s[2];
  }
  const double *aa = acc_a, *ab = acc_b;
  parallel_for(dev_, nn, [=] __device__(i64 i) {
    const i64 r = i % nao, c = i / nao;
    const i64 it = r * nao + c;
    va[i] = aa[i] + aa[it];
    vb[i] = ab[i] + ab[it];
  });
  return {exc, nel_a, nel_b};
}

void GtoGrid::vxc_giao_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ, double* va,
                           double* vb) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown UKS GIAO XC kind " << xc.kind);
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "vxc_giao_uks");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  const bool mgga = is_gto_mgga(xc.kind);
  const bool legacy_lda_pbe = (xc.kind == kGtoLda || xc.kind == kGtoPbe);
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* lhs = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* xsa = ar.alloc<double>(static_cast<i64>(nm) * std::max(na_occ, 1));
  double* xsb = ar.alloc<double>(static_cast<i64>(nm) * std::max(nb_occ, 1));
  double* pxa = ar.alloc<double>(4LL * nb * std::max(na_occ, 1));
  double* pxb = ar.alloc<double>(4LL * nb * std::max(nb_occ, 1));
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pva = ar.alloc<double>(5LL * nb);
  double* pvb = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nwa = ar.alloc<double>(nb);
  double* nwb = ar.alloc<double>(nb);
  double* acc_a = ar.alloc_zero<double>(3 * nn);
  double* acc_b = ar.alloc_zero<double>(3 * nn);
  double* w3 = mgga ? ar.alloc<double>(3LL * nb * nm) : nullptr;
  double* qphi0 = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* lbuf = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* acc_da = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  double* acc_db = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  double* acc_la = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  double* acc_lb = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  const double* R = centres_;
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    if (legacy_lda_pbe) {
      density_uks(c, xc, phi, xa, na_occ, xb, nb_occ, xsa, xsb, pxa, pxb, pva, pvb, ew, nwa, nwb, &pt, false);
    } else {
      if (na_occ > 0) {
        gather_rows(c, xa, na_occ, xsa);
        dense_proj_f64(dev_, static_cast<int>(ld), na, na_occ, phi, xsa, pxa);
      }
      if (nb_occ > 0) {
        gather_rows(c, xb, nb_occ, xsb);
        dense_proj_f64(dev_, static_cast<int>(ld), na, nb_occ, phi, xsb, pxb);
      }
      density_and_potential_uks(dev_, xc, n, na_occ, pxa, pxa, nb_occ, pxb, pxb, points_ + 4LL * chunks_[c].p0, pva,
                                pvb, ew, nwa);
    }
    const double* ph = phi;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    double* ww = w;
    double* L = lhs;
    const double* pvs[2] = {pva, pvb};
    double* accs[2] = {acc_a, acc_b};
    double* acc_ds[2] = {acc_da, acc_db};
    double* acc_ls[2] = {acc_la, acc_lb};
    for (int spin = 0; spin < 2; ++spin) {
      const double* vv = pvs[spin];
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        const double* pm = ph + m * ld;
        ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] +
                vv[3 * n + g] * pm[3 * n + g];
      });
      for (int a = 0; a < 3; ++a) {
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
          const i64 g = i % n, m = i / n;
          L[i] = pts[4 * g + a] * ww[i] + 0.5 * vv[(a + 1) * n + g] * ph[m * ld + g];
        });
        gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), lhs, n, 0.0, sub, na);
        if (mgga) {
          const i64 n3 = 3LL * n;
          double* ww3 = w3;
          parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
            const i64 k = i % n3, m = i / n3;
            const i64 g = k % n;
            ww3[i] = pts[4 * g + a] * vv[4LL * n + g] * ph[m * ld + n + k];
          });
          gemm(dev_, 'T', 'N', na, na, static_cast<int>(n3), 1.0, phi + n, static_cast<int>(ld), w3,
               static_cast<int>(n3), 1.0, sub, na);
        }
        scatter_add(c, sub, accs[spin] + static_cast<i64>(a) * nn);
      }
      if (mgga) {
        double* qp = qphi0;
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
          const i64 g = i % n, m = i / n;
          qp[i] = vv[4LL * n + g] * ph[m * ld + g];
        });
        for (int b = 0; b < 3; ++b) {
          gemm(dev_, 'T', 'N', na, na, n, 1.0, phi + static_cast<i64>(b + 1) * n, static_cast<int>(ld), qphi0, n, 0.0,
               sub, na);
          scatter_add(c, sub, acc_ds[spin] + static_cast<i64>(b) * nn);
        }
        double* lb = lbuf;
        for (int x = 0; x < 3; ++x) {
          const int y = (x + 1) % 3, z = (x + 2) % 3;
          parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
            const i64 g = i % n, m = i / n;
            const double* pm = ph + m * ld;
            lb[i] = (pts[4 * g + y] - R[y]) * pm[(z + 1) * n + g] - (pts[4 * g + z] - R[z]) * pm[(y + 1) * n + g];
          });
          gemm(dev_, 'T', 'N', na, na, n, 1.0, lbuf, n, qphi0, n, 0.0, sub, na);
          scatter_add(c, sub, acc_ls[spin] + static_cast<i64>(x) * nn);
        }
      }
    }
  }
  double* accs[2] = {acc_a, acc_b};
  double* acc_ds[2] = {acc_da, acc_db};
  double* acc_ls[2] = {acc_la, acc_lb};
  double* outs[2] = {va, vb};
  for (int spin = 0; spin < 2; ++spin) {
    double* t = accs[spin];
    parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
      const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
      if (r > q) return;
      const double s = t[i] + t[k * nn + q + r * static_cast<i64>(nao)];
      t[i] = s;
      t[k * nn + q + r * static_cast<i64>(nao)] = s;
    });
    double* vout = outs[spin];
    const double* ad = acc_ds[spin];
    const double* al = acc_ls[spin];
    parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
      const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
      const int y = static_cast<int>((k + 1) % 3), z = static_cast<int>((k + 2) % 3);
      const double* Ty = t + y * nn;
      const double* Tz = t + z * nn;
      double val = 0.5 * ((R[3 * r + y] - R[3 * q + y]) * Tz[j] - (R[3 * r + z] - R[3 * q + z]) * Ty[j]);
      if (mgga) {
        const i64 jt = q + r * static_cast<i64>(nao);
        const double* Lx = al + k * nn;
        const double* Dy = ad + y * nn;
        const double* Dz = ad + z * nn;
        const double a_rq = Lx[j] - (R[3 * q + y] - R[y]) * Dz[j] + (R[3 * q + z] - R[z]) * Dy[j];
        const double a_qr = Lx[jt] - (R[3 * r + y] - R[y]) * Dz[jt] + (R[3 * r + z] - R[z]) * Dy[jt];
        val += a_rq - a_qr;
      }
      vout[i] = val;
    });
  }
}

namespace {

// Assemble V_curr[j]^(x)_rq = 1/2 int wt_c(g) j^(x)(g) . (phi_r grad phi_q - phi_q grad phi_r)
// for a single chunk c: adds Phi_0^T W_x to acc + x*nn (x = 0,1,2), where jcur layout is
// jcur[g + (3*x + a)*n] for field direction x in {0,1,2}, spatial component a in {0,1,2}.
void accumulate_current_chunk(Device& dev, GtoGrid& grid, int c, int n, int na, const double* phi, const double* wt_c,
                              const double* jcur, double* wbuf, double* sub, bool stack3, double* acc, i64 nn) {
  const i64 ld = 4LL * n;
  const i64 nna = static_cast<i64>(n) * na;
  if (stack3) {
    parallel_for(dev, 3LL * nna, [=] __device__(i64 i) {
      const i64 x = i / nna;
      const i64 rem = i - x * nna;
      const i64 g = rem % n, m = rem / n;
      const double w = 0.5 * wt_c[g];
      if (w == 0.0) {
        wbuf[i] = 0.0;
        return;
      }
      const double* pm = phi + m * ld;
      const double jx = jcur[g + (3 * x + 0) * n];
      const double jy = jcur[g + (3 * x + 1) * n];
      const double jz = jcur[g + (3 * x + 2) * n];
      wbuf[i] = w * (jx * pm[n + g] + jy * pm[2 * n + g] + jz * pm[3 * n + g]);
    });
    gemm(dev, 'T', 'N', na, 3 * na, n, 1.0, phi, static_cast<int>(ld), wbuf, n, 0.0, sub, na);
    for (int x = 0; x < 3; ++x) grid.scatter_add(c, sub + static_cast<i64>(x) * na * na, acc + static_cast<i64>(x) * nn);
  } else {
    for (int x = 0; x < 3; ++x) {
      parallel_for(dev, nna, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        const double w = 0.5 * wt_c[g];
        if (w == 0.0) {
          wbuf[i] = 0.0;
          return;
        }
        const double* pm = phi + m * ld;
        const double jx = jcur[g + (3 * x + 0) * n];
        const double jy = jcur[g + (3 * x + 1) * n];
        const double jz = jcur[g + (3 * x + 2) * n];
        wbuf[i] = w * (jx * pm[n + g] + jy * pm[2 * n + g] + jz * pm[3 * n + g]);
      });
      gemm(dev, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), wbuf, n, 0.0, sub, na);
      grid.scatter_add(c, sub, acc + static_cast<i64>(x) * nn);
    }
  }
}

void antisymmetrize_3(Device& dev, int nao, const double* acc, double* out) {
  const i64 nn = static_cast<i64>(nao) * nao;
  parallel_for(dev, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
    const i64 jt = q + r * static_cast<i64>(nao);
    out[i] = acc[k * nn + j] - acc[k * nn + jt];
  });
}

// Compute j_ext^(x) - j_p^(x)[L_oo] on a chunk from px = Phi X (4n x ncol), pq = Phi (R - R0) X (4n x 3*ncol),
// and optional pl = Phi L_oo (4n x 3*ncol). Writes jcur[g + (3*x + a)*n].
void eval_current_rhs_chunk(Device& dev, int n, int ncol, const double* pts, const double* R0, const double* px,
                            const double* pq, const double* pl, double* jcur) {
  const i64 ld = 4LL * n;
  parallel_for(dev, n, [=] __device__(i64 g) {
    const double rx = pts[4 * g], ry = pts[4 * g + 1], rz = pts[4 * g + 2];
    const double r[3] = {rx, ry, rz};
    const double dr[3] = {rx - R0[0], ry - R0[1], rz - R0[2]};
    double rho = 0.0;
    double pq0[3] = {0.0, 0.0, 0.0};
    double G[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (int k = 0; k < ncol; ++k) {
      const double* xk = px + k * ld;
      const double p0 = xk[g];
      const double dp[3] = {xk[n + g], xk[2 * n + g], xk[3 * n + g]};
      rho += p0 * p0;
      for (int b = 0; b < 3; ++b) {
        const double* qk = pq + (b * ncol + k) * ld;
        const double q0 = qk[g];
        pq0[b] += p0 * q0;
        G[b][0] += q0 * dp[0] - p0 * qk[n + g];
        G[b][1] += q0 * dp[1] - p0 * qk[2 * n + g];
        G[b][2] += q0 * dp[2] - p0 * qk[3 * n + g];
      }
    }
    const double d[3] = {dr[0] * rho - pq0[0], dr[1] * rho - pq0[1], dr[2] * rho - pq0[2]};
    for (int x = 0; x < 3; ++x) {
      const int y = (x + 1) % 3, z = (x + 2) % 3;
      double jv[3] = {0.0, 0.0, 0.0};
      // Diamagnetic: 1/2 e_x x (r - R_nu) phi_mu phi_nu -> (e_x x d)_y = -d_z, (e_x x d)_z = +d_y
      jv[y] -= 0.5 * d[z];
      jv[z] += 0.5 * d[y];
      // London gauge: 1/2 [(R_mu - R_nu) x r]_x phi_mu grad phi_nu
      for (int a = 0; a < 3; ++a) jv[a] += 0.5 * (r[z] * G[y][a] - r[y] * G[z][a]);
      // Subtract paramagnetic j_p[D_oo^(1),x] when provided
      if (pl) {
        for (int k = 0; k < ncol; ++k) {
          const double* xk = px + k * ld;
          const double* lk = pl + (x * ncol + k) * ld;
          const double p0 = xk[g], l0 = lk[g];
          jv[0] -= l0 * xk[n + g] - p0 * lk[n + g];
          jv[1] -= l0 * xk[2 * n + g] - p0 * lk[2 * n + g];
          jv[2] -= l0 * xk[3 * n + g] - p0 * lk[3 * n + g];
        }
      }
      jcur[g + (3 * x + 0) * n] = jv[0];
      jcur[g + (3 * x + 1) * n] = jv[1];
      jcur[g + (3 * x + 2) * n] = jv[2];
    }
  });
}

}  // namespace

void GtoGrid::vxc_giao_current_rhs(const GtoXc& xc, const double* xf, int ncol, const double* l_oo, double* v_curr) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown current XC kind " << xc.kind);
  const i64 nn = static_cast<i64>(nao_) * nao_;
  const std::size_t wt_bytes = static_cast<std::size_t>(std::max(npoints_, 1)) * sizeof(double);
  if (!wt_c_) LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&wt_c_), wt_bytes));
  if (!is_gto_mgga(xc.kind) || ncol <= 0) {
    dev_.zero(wt_c_, wt_bytes);
    dev_.zero(v_curr, 3 * nn * sizeof(double));
    return;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nao = nao_, nm = nact_max_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol);
  double* rxs = ar.alloc<double>(3LL * nm * ncol);
  double* lxs = l_oo ? ar.alloc<double>(3LL * nm * ncol) : nullptr;
  double* px = ar.alloc<double>(4LL * nb * ncol);
  double* pq = ar.alloc<double>(12LL * nb * ncol);
  double* pl = l_oo ? ar.alloc<double>(12LL * nb * ncol) : nullptr;
  double* pv = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  double* jcur = ar.alloc<double>(9LL * nb);
  double* acc = ar.alloc_zero<double>(3 * nn);
  const std::size_t stack3_bytes = (3LL * nb * nm + 3LL * nm * nm) * sizeof(double);
  const bool stack3 = (ar.capacity() - ar.used() > 2 * stack3_bytes + (64ULL << 20));
  double* wbuf = ar.alloc<double>((stack3 ? 3LL : 1LL) * nb * nm);
  double* sub = ar.alloc<double>((stack3 ? 3LL : 1LL) * nm * nm);
  const double* R = centres_;
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, p0 = chunks_[c].p0;
    if (na == 0) {
      dev_.zero(wt_c_ + p0, static_cast<std::size_t>(n) * sizeof(double));
      continue;
    }
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    gather_rows(c, xf, ncol, xs);
    dense_proj_f64(dev_, static_cast<int>(ld), na, ncol, phi, xs, px);
    const double* pts = points_ + 4LL * p0;
    density_and_potential(dev_, xc, n, ncol, px, px, pts, pv, ew, nw, nullptr, nullptr);
    double* wt_out = wt_c_ + p0;
    const double* vv = pv;
    const double* pxd = px;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      double rho = 0.0;
      for (int k = 0; k < ncol; ++k) {
        const double x0 = pxd[g + k * ld];
        rho += x0 * x0;
      }
      wt_out[g] = (rho > 1e-12) ? (4.0 * vv[4LL * n + g] / rho) : 0.0;
    });
    const int* ao_idx = act_ao_ + chunks_[c].a0;
    double* rxd = rxs;
    const double* xsd = xs;
    parallel_for(dev_, 3LL * na * ncol, [=] __device__(i64 i) {
      const i64 m = i % na, col = i / na;
      const int b = static_cast<int>(col / ncol), k = static_cast<int>(col % ncol);
      const int mu = ao_idx[m];
      rxd[i] = (R[3 * mu + b] - R[b]) * xsd[m + static_cast<i64>(k) * na];
    });
    dense_proj_f64(dev_, static_cast<int>(ld), na, 3 * ncol, phi, rxs, pq);
    if (l_oo) {
      for (int x = 0; x < 3; ++x)
        gather_rows(c, l_oo + static_cast<i64>(x) * nao * ncol, ncol, lxs + static_cast<i64>(x) * na * ncol);
      dense_proj_f64(dev_, static_cast<int>(ld), na, 3 * ncol, phi, lxs, pl);
    }
    eval_current_rhs_chunk(dev_, n, ncol, pts, R, px, pq, pl, jcur);
    accumulate_current_chunk(dev_, *this, c, n, na, phi, wt_out, jcur, wbuf, sub, stack3, acc, nn);
  }
  antisymmetrize_3(dev_, nao, acc, v_curr);
}

void GtoGrid::vxc_giao_current_rhs_uks(const GtoXc& xc, const double* xa, int na_occ, const double* l_oo_a,
                                       const double* xb, int nb_occ, const double* l_oo_b, double* va_curr,
                                       double* vb_curr) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown UKS current XC kind " << xc.kind);
  const i64 nn = static_cast<i64>(nao_) * nao_;
  const std::size_t wt_bytes = static_cast<std::size_t>(std::max(npoints_, 1)) * sizeof(double);
  if (!wt_ca_) LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&wt_ca_), wt_bytes));
  if (!wt_cb_) LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&wt_cb_), wt_bytes));
  if (!is_gto_mgga(xc.kind)) {
    dev_.zero(wt_ca_, wt_bytes);
    dev_.zero(wt_cb_, wt_bytes);
    dev_.zero(va_curr, 3 * nn * sizeof(double));
    dev_.zero(vb_curr, 3 * nn * sizeof(double));
    return;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nao = nao_, nm = nact_max_;
  const int maxcol = std::max({na_occ, nb_occ, 1});
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* xsa = na_occ > 0 ? ar.alloc<double>(static_cast<i64>(nm) * na_occ) : nullptr;
  double* xsb = nb_occ > 0 ? ar.alloc<double>(static_cast<i64>(nm) * nb_occ) : nullptr;
  double* rxs = ar.alloc<double>(3LL * nm * maxcol);
  double* lxs = (l_oo_a || l_oo_b) ? ar.alloc<double>(3LL * nm * maxcol) : nullptr;
  double* pxa = na_occ > 0 ? ar.alloc<double>(4LL * nb * na_occ) : nullptr;
  double* pxb = nb_occ > 0 ? ar.alloc<double>(4LL * nb * nb_occ) : nullptr;
  double* pq = ar.alloc<double>(12LL * nb * maxcol);
  double* pl = (l_oo_a || l_oo_b) ? ar.alloc<double>(12LL * nb * maxcol) : nullptr;
  double* pva = ar.alloc<double>(5LL * nb);
  double* pvb = ar.alloc<double>(5LL * nb);
  double* ew = ar.alloc<double>(nb);
  double* nw = ar.alloc<double>(nb);
  double* jcur = ar.alloc<double>(9LL * nb);
  double* acc_a = ar.alloc_zero<double>(3 * nn);
  double* acc_b = ar.alloc_zero<double>(3 * nn);
  const std::size_t stack3_bytes = (3LL * nb * nm + 3LL * nm * nm) * sizeof(double);
  const bool stack3 = (ar.capacity() - ar.used() > 2 * stack3_bytes + (64ULL << 20));
  double* wbuf = ar.alloc<double>((stack3 ? 3LL : 1LL) * nb * nm);
  double* sub = ar.alloc<double>((stack3 ? 3LL : 1LL) * nm * nm);
  const double* R = centres_;
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, p0 = chunks_[c].p0;
    if (na == 0) {
      dev_.zero(wt_ca_ + p0, static_cast<std::size_t>(n) * sizeof(double));
      dev_.zero(wt_cb_ + p0, static_cast<std::size_t>(n) * sizeof(double));
      continue;
    }
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    if (na_occ > 0) {
      gather_rows(c, xa, na_occ, xsa);
      dense_proj_f64(dev_, static_cast<int>(ld), na, na_occ, phi, xsa, pxa);
    }
    if (nb_occ > 0) {
      gather_rows(c, xb, nb_occ, xsb);
      dense_proj_f64(dev_, static_cast<int>(ld), na, nb_occ, phi, xsb, pxb);
    }
    const double* pts = points_ + 4LL * p0;
    density_and_potential_uks(dev_, xc, n, na_occ, pxa, pxa, nb_occ, pxb, pxb, pts, pva, pvb, ew, nw);
    const int* ao_idx = act_ao_ + chunks_[c].a0;
    const double* xss[2] = {xsa, xsb};
    const double* pxs[2] = {pxa, pxb};
    const double* loos[2] = {l_oo_a, l_oo_b};
    const double* pvs[2] = {pva, pvb};
    const int ncols[2] = {na_occ, nb_occ};
    double* wts[2] = {wt_ca_ + p0, wt_cb_ + p0};
    double* accs[2] = {acc_a, acc_b};
    for (int sp = 0; sp < 2; ++sp) {
      const int nc = ncols[sp];
      double* wt_out = wts[sp];
      if (nc <= 0) {
        dev_.zero(wt_out, static_cast<std::size_t>(n) * sizeof(double));
        continue;
      }
      const double* vv = pvs[sp];
      const double* pxd = pxs[sp];
      parallel_for(dev_, n, [=] __device__(i64 g) {
        double rho = 0.0;
        for (int k = 0; k < nc; ++k) {
          const double x0 = pxd[g + k * ld];
          rho += x0 * x0;
        }
        wt_out[g] = (rho > 1e-12) ? (4.0 * vv[4LL * n + g] / rho) : 0.0;
      });
      double* rxd = rxs;
      const double* xsd = xss[sp];
      parallel_for(dev_, 3LL * na * nc, [=] __device__(i64 i) {
        const i64 m = i % na, col = i / na;
        const int b = static_cast<int>(col / nc), k = static_cast<int>(col % nc);
        const int mu = ao_idx[m];
        rxd[i] = (R[3 * mu + b] - R[b]) * xsd[m + static_cast<i64>(k) * na];
      });
      dense_proj_f64(dev_, static_cast<int>(ld), na, 3 * nc, phi, rxs, pq);
      const double* loo = loos[sp];
      if (loo) {
        for (int x = 0; x < 3; ++x)
          gather_rows(c, loo + static_cast<i64>(x) * nao * nc, nc, lxs + static_cast<i64>(x) * na * nc);
        dense_proj_f64(dev_, static_cast<int>(ld), na, 3 * nc, phi, lxs, pl);
      }
      eval_current_rhs_chunk(dev_, n, nc, pts, R, pxd, pq, loo ? pl : nullptr, jcur);
      accumulate_current_chunk(dev_, *this, c, n, na, phi, wt_out, jcur, wbuf, sub, stack3, accs[sp], nn);
    }
  }
  antisymmetrize_3(dev_, nao, acc_a, va_curr);
  antisymmetrize_3(dev_, nao, acc_b, vb_curr);
}

void GtoGrid::vxc_current_kernel(int spin, const double* xf, int ncol, const double* l_pert, double* v_curr) {
  LDFT_REQUIRE(spin >= 0 && spin <= 2, "gto: current kernel spin must be 0 (RKS), 1 (UKS a), or 2 (UKS b)");
  const double* wt_base = (spin == 0) ? wt_c_ : (spin == 1 ? wt_ca_ : wt_cb_);
  LDFT_REQUIRE(wt_base != nullptr, "gto: current kernel requires a prior vxc_giao_current_rhs call");
  const i64 nn = static_cast<i64>(nao_) * nao_;
  if (ncol <= 0) {
    dev_.zero(v_curr, 3 * nn * sizeof(double));
    return;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nao = nao_, nm = nact_max_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol);
  double* lxs = ar.alloc<double>(3LL * nm * ncol);
  double* px = ar.alloc<double>(4LL * nb * ncol);
  double* pl = ar.alloc<double>(12LL * nb * ncol);
  double* jcur = ar.alloc<double>(9LL * nb);
  double* acc = ar.alloc_zero<double>(3 * nn);
  const std::size_t stack3_bytes = (3LL * nb * nm + 3LL * nm * nm) * sizeof(double);
  const bool stack3 = (ar.capacity() - ar.used() > 2 * stack3_bytes + (64ULL << 20));
  double* wbuf = ar.alloc<double>((stack3 ? 3LL : 1LL) * nb * nm);
  double* sub = ar.alloc<double>((stack3 ? 3LL : 1LL) * nm * nm);
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, p0 = chunks_[c].p0;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    gather_rows(c, xf, ncol, xs);
    dense_proj_f64(dev_, static_cast<int>(ld), na, ncol, phi, xs, px);
    for (int x = 0; x < 3; ++x)
      gather_rows(c, l_pert + static_cast<i64>(x) * nao * ncol, ncol, lxs + static_cast<i64>(x) * na * ncol);
    dense_proj_f64(dev_, static_cast<int>(ld), na, 3 * ncol, phi, lxs, pl);
    const double* pxd = px;
    const double* pld = pl;
    double* jc = jcur;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      for (int x = 0; x < 3; ++x) {
        double j0 = 0.0, j1 = 0.0, j2 = 0.0;
        for (int k = 0; k < ncol; ++k) {
          const double* xk = pxd + k * ld;
          const double* lk = pld + (x * ncol + k) * ld;
          const double p0v = xk[g], l0v = lk[g];
          j0 += l0v * xk[n + g] - p0v * lk[n + g];
          j1 += l0v * xk[2 * n + g] - p0v * lk[2 * n + g];
          j2 += l0v * xk[3 * n + g] - p0v * lk[3 * n + g];
        }
        jc[g + (3 * x + 0) * n] = j0;
        jc[g + (3 * x + 1) * n] = j1;
        jc[g + (3 * x + 2) * n] = j2;
      }
    });
    accumulate_current_chunk(dev_, *this, c, n, na, phi, wt_base + p0, jcur, wbuf, sub, stack3, acc, nn);
  }
  antisymmetrize_3(dev_, nao, acc, v_curr);
}

void GtoGrid::fxc_set_ref(const double* x0, int ncol0) {
  fxc_inner_.reset();
  const std::size_t bytes = static_cast<std::size_t>(5LL * std::max(npoints_, 1)) * sizeof(double);
  if (!fxc_rg0_) LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&fxc_rg0_), bytes));
  dev_.zero(fxc_rg0_, bytes);
  if (ncol0 <= 0 || npoints_ <= 0) return;
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nm = nact_max_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* xs = ar.alloc<double>(static_cast<i64>(nm) * ncol0);
  double* px = ar.alloc<double>(4LL * nb * ncol0);
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    gather_rows(c, x0, ncol0, xs);
    dense_proj_f64(dev_, static_cast<int>(ld), na, ncol0, phi, xs, px);
    double* rg = fxc_rg0_ + 5LL * chunks_[c].p0;
    const double* pxd = px;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      double r = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, tau = 0.0;
      for (int k = 0; k < ncol0; ++k) {
        const double* xk = pxd + k * ld;
        const double x0v = xk[g], x1 = xk[n + g], x2 = xk[2 * n + g], x3 = xk[3 * n + g];
        r += x0v * x0v;
        gx += 2.0 * x1 * x0v;
        gy += 2.0 * x2 * x0v;
        gz += 2.0 * x3 * x0v;
        tau += 0.5 * (x1 * x1 + x2 * x2 + x3 * x3);
      }
      rg[g] = r;
      rg[n + g] = gx;
      rg[2LL * n + g] = gy;
      rg[3LL * n + g] = gz;
      rg[4LL * n + g] = tau;
    });
  }
}

std::size_t GtoGrid::fxc_inner_bytes(int occ) const {
  const auto floats = 4LL * npoints_ * (nao_ + 2LL * occ) + i64(nao_) * occ;
  return 31LL * npoints_ * sizeof(double) + floats * sizeof(float);
}

bool GtoGrid::fxc_inner_configure(const GtoXc& xc, const double* co, int occ) {
  fxc_inner_.reset();
  if (!occ) return false;
  LDFT_REQUIRE(co && occ > 0 && occ <= nao_ && fxc_rg0_, "gto: invalid occupied fxc reference");
  if (!v8_response(xc) || npoints_ <= 0) return false;

  // Cap the temporary cache and leave room for other fits. The six-point
  // potential workspace becomes the host transfer buffer once H is packed.
  const int n = npoints_, nao = nao_;
  constexpr std::size_t gib = 1ULL << 30;
  if (i64(nao) * occ > 18LL * n || 31LL * n * sizeof(double) > gib) return false;
  const int rows = 4 * n;
  const std::size_t bytes = fxc_inner_bytes(occ);
  // Only the shared-window J handle admits a second ITYH scale here.
  // Legacy single-scale response retains the 1 GiB limit and reserve.
  const bool window = xc.x_sr2_scale != 0.;
  if (!window && bytes > gib) return false;
  std::size_t available, total;
  LDFT_CUDA(gpuMemGetInfo(&available, &total));
  if (bytes + std::max(total / 10, gib) > available) return false;
  if (window) {
    // At most half the remaining free VRAM and a third of the device.
    // The J/K and exact FD arenas are already resident; never borrow them.
    if (bytes > std::min(available / 2, total / 3)) return false;
    const char* off = std::getenv("LOUPDFT_GTO_AOCACHE");
    if (off && std::string(off) == "0") return false;
    const char* cap = std::getenv("LOUPDFT_GTO_AOCACHE_GIB");
    if (cap && *cap && !(bytes <= std::atof(cap) * gib)) return false;
  }
  auto cache = std::make_unique<FxcInner>();
  auto alloc = gpuMalloc(reinterpret_cast<void**>(&cache->ref), bytes);
  if (alloc == gpuErrorMemoryAllocation) {
    (void)gpuGetLastError();
    return false;
  }
  LDFT_CUDA(alloc);
  cache->occ = occ;
  double* ref = cache->ref;
  double* H = cache->hessian = ref + 6LL * n;
  double* fd = cache->work = H + 7LL * n;
  float* panel = cache->phi = reinterpret_cast<float*>(fd + 18LL * n);
  cache->py = panel + i64(rows) * nao;
  cache->px = cache->py + i64(rows) * occ;
  cache->coeff = cache->px + i64(rows) * occ;

  auto& ar = dev_.arena();
  ArenaScope scope(ar);
  double* scratch = ar.alloc<double>(4LL * block_ * nact_max_);
  if (std::any_of(chunks_.begin(), chunks_.end(), [nao](const auto& ch) { return ch.na != nao; }))
    dev_.zero(panel, i64(rows) * nao * sizeof(float));
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const auto& ch = chunks_[c];
    const int m = ch.n, off = ch.p0;
    const double* r0 = fxc_rg0_ + 5LL * off;
    const double* pts = points_ + 4LL * off;
    parallel_for(dev_, m, [=] __device__(i64 g) {
      for (int j = 0; j < 5; ++j) ref[g + off + j * n] = r0[g + j * m];
      ref[g + off + 5 * n] = pts[4 * g + 3];
    });
    if (!ch.na) continue;
    const double* raw = ao(c, scratch, false);
    const int* ids = act_ao_ + ch.a0;
    parallel_for(dev_, i64(m) * ch.na, [=] __device__(i64 i) {
      const i64 g = i % m, a = i / m;
      float* dst = panel + g + off + i64(ids[a]) * rows;
      for (int j = 0; j < 4; ++j) dst[j * n] = static_cast<float>(raw[g + (4 * a + j) * m]);
    });
  }

  // Local Hessian in (rho, sigma, tau) from six independent potential
  // evaluations, including the same response continuation as the outer FD.
  // Drop the dilute tail only in this preconditioner; clip sigma at zero.
  parallel_for(dev_, 6LL * n, [=] __device__(i64 idx) {
    const int i = idx % n, lane = idx / n;
    double r = ref[i], t = ref[i + 4 * n];
    if (r <= 1e-18) return;
    const double gx = ref[i + n], gy = ref[i + 2 * n], gz = ref[i + 3 * n];
    double s = gx * gx + gy * gy + gz * gz;
    const double scale = r * cbrt(r) * cbrt(r);
    const double step = 2.e-5 * (lane < 2 ? r : lane < 4 ? fmax(s, r * scale) : fmax(t, scale));
    const double d = (lane & 1) ? -step : step;
    if (lane < 2) r += d;
    else if (lane < 4) s = fmax(0., s + d);
    else t += d;
    // Exactly the outer response potential, including both signed ITYH scales.
    double e, vr, vs, vt;
    xc_eval(xc, r, s, t, e, vr, vs, vt, true);
    fd[idx] = vr;
    fd[idx + 6 * n] = vs;
    fd[idx + 12 * n] = vt;
  });
  parallel_for(dev_, n, [=] __device__(i64 i) {
    const double r = ref[i], gx = ref[i + n], gy = ref[i + 2 * n], gz = ref[i + 3 * n], t = ref[i + 4 * n];
    if (r <= 1e-18) {
      for (int j = 0; j < 7; ++j) H[i + j * n] = 0.;
      return;
    }
    const double s = gx * gx + gy * gy + gz * gz, scale = r * cbrt(r) * cbrt(r);
    const double ds = 2.e-5 * fmax(s, r * scale);
    const double step[3] = {4.e-5 * r, ds + fmin(s, ds), 4.e-5 * fmax(t, scale)};
    double mat[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) mat[j] = (fd[i + 2 * j * n] - fd[i + (2 * j + 1) * n]) / step[j % 3];
    const double w = ref[i + 5 * n];
    H[i] = w * mat[0];
    H[i + n] = w * .5 * (mat[1] + mat[3]);
    H[i + 2 * n] = w * .5 * (mat[2] + mat[6]);
    H[i + 3 * n] = w * mat[4];
    H[i + 4 * n] = w * .5 * (mat[5] + mat[7]);
    H[i + 5 * n] = w * mat[8];
    H[i + 6 * n] = w * (fd[i + 6 * n] + fd[i + 7 * n]);  // 2 w v_sigma from the gradient chain rule
  });
  cache->project(dev_, co, cache->py, rows, nao);
  fxc_inner_ = std::move(cache);
  return true;
}

void GtoGrid::fxc_inner_apply(const double* dx, int occ, double* v) {
  LDFT_REQUIRE(fxc_inner_ && occ == fxc_inner_->occ && dx && v, "gto: missing or mismatched fxc inner reference");
  const auto& cache = *fxc_inner_;
  const int n = npoints_, rows = 4 * n;
  cache.project(dev_, dx, cache.px, rows, nao_);
  float* x = cache.px;
  const float* y = cache.py;
  const double* H = cache.hessian;
  const double* ref = cache.ref;
  parallel_for(dev_, n, [=] __device__(i64 i) {
    double dr = 0., dgx = 0., dgy = 0., dgz = 0., dt = 0.;
    for (int k = 0; k < occ; ++k) {
      const float* p = x + i + k * rows;
      const float* q = y + i + k * rows;
      const double a = p[0], b = p[n], c = p[2 * n], d = p[3 * n];
      const double a0 = q[0], b0 = q[n], c0 = q[2 * n], d0 = q[3 * n];
      dr += 2 * a * a0;
      dgx += 2 * (a * b0 + b * a0);
      dgy += 2 * (a * c0 + c * a0);
      dgz += 2 * (a * d0 + d * a0);
      dt += b * b0 + c * c0 + d * d0;
    }
    const double gx = ref[i + n], gy = ref[i + 2 * n], gz = ref[i + 3 * n];
    const double ds = 2 * (gx * dgx + gy * dgy + gz * dgz);
    const double vr = H[i] * dr + H[i + n] * ds + H[i + 2 * n] * dt;
    const double vs = 2 * (H[i + n] * dr + H[i + 3 * n] * ds + H[i + 4 * n] * dt);
    const double vt = .5 * (H[i + 2 * n] * dr + H[i + 4 * n] * ds + H[i + 5 * n] * dt);
    const double vx = vs * gx + H[i + 6 * n] * dgx;
    const double vy = vs * gy + H[i + 6 * n] * dgy;
    const double vz = vs * gz + H[i + 6 * n] * dgz;
    for (int k = 0; k < occ; ++k) {
      float* p = x + i + k * rows;
      const float* q = y + i + k * rows;
      p[0] = vr * q[0] + vx * q[n] + vy * q[2 * n] + vz * q[3 * n];
      p[n] = vx * q[0] + vt * q[n];
      p[2 * n] = vy * q[0] + vt * q[2 * n];
      p[3 * n] = vz * q[0] + vt * q[3 * n];
    }
  });
  gemm_batched(dev_, 'T', 'N', nao_, occ, rows, 1.f, cache.phi, rows, 0, x, rows, 0, 0.f, cache.coeff, nao_, 0, 1);
  const i64 count = i64(nao_) * occ;
  double* buf = cache.work;
  const float* coeff = cache.coeff;
  parallel_for(dev_, count, [=] __device__(i64 i) { buf[i] = coeff[i]; });
  dev_.download(v, buf, count * sizeof(double));
}

void GtoGrid::fxc_apply(const GtoXc& xc, const double* dx, const double* dy, int ncol_d, double h, double* v,
                        bool proj_right) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown XC kind " << xc.kind);
  LDFT_REQUIRE(fxc_rg0_ != nullptr, "gto: fxc_apply requires a prior fxc_set_ref call");
  LDFT_REQUIRE(h > 0.0, "gto: fxc_apply requires h > 0");
  LDFT_REQUIRE(!proj_right || ncol_d > 0, "gto: fxc_apply(proj_right) requires factor mode (ncol_d > 0)");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  const i64 out_elems = proj_right ? static_cast<i64>(nao) * ncol_d : nn;
  if (npoints_ <= 0 || dx == nullptr) {
    dev_.zero(v, static_cast<std::size_t>(out_elems) * sizeof(double));
    return;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const bool mgga = is_gto_mgga(xc.kind);
  const bool dm_mode = (ncol_d <= 0);
  const bool f32_proj = proj_right && single_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* pv = ar.alloc<double>(5LL * nb);
  double* w = proj_right ? nullptr : ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* sub = f32_proj ? nullptr
                         : ar.alloc<double>(proj_right ? (static_cast<i64>(nm) * ncol_d) : (static_cast<i64>(nm) * nm));
  double* acc = proj_right ? nullptr : ar.alloc_zero<double>(nn);
  if (proj_right) dev_.zero(v, static_cast<std::size_t>(out_elems) * sizeof(double));
  double* xs = dm_mode ? nullptr : ar.alloc<double>(static_cast<i64>(nm) * 2 * ncol_d);
  double* pxy = (dm_mode || f32_proj) ? nullptr : ar.alloc<double>(4LL * nb * 2 * ncol_d);
  float* phif = f32_proj ? ar.alloc<float>(4LL * nb * nm) : nullptr;
  float* xsf = f32_proj ? ar.alloc<float>(static_cast<i64>(nm) * 2 * ncol_d) : nullptr;
  float* pxyf = f32_proj ? ar.alloc<float>(4LL * nb * 2 * ncol_d) : nullptr;
  float* subf = f32_proj ? ar.alloc<float>(static_cast<i64>(nm) * ncol_d) : nullptr;
  double* msub = dm_mode ? ar.alloc<double>(static_cast<i64>(nm) * nm) : nullptr;
  double* qbuf = dm_mode ? ar.alloc<double>(4LL * nb * nm) : nullptr;
  const std::size_t tau3_bytes = static_cast<std::size_t>(3LL * nb * nm) * sizeof(double);
  const bool stack_tau = !proj_right && mgga && (ar.capacity() - ar.used() > 2 * tau3_bytes + (64ULL << 20));
  double* w3 = stack_tau ? ar.alloc<double>(3LL * nb * nm) : nullptr;
  const double inv2h = 0.5 / h;
  const bool fixed_workspace = !ozaki_enabled(dev_);

  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    const double* rg0 = fxc_rg0_ + 5LL * chunks_[c].p0;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    double* vv = pv;
    double* px = (dm_mode || f32_proj) ? nullptr : pxy;
    double* py = (dm_mode || f32_proj) ? nullptr : (pxy + ld * ncol_d);
    if (f32_proj) {
      // Single-precision SGEMM for inner PCG iterations (with FP64 xc_eval & FP64 outer iterative refinement):
      // avoids 64x FP64 throughput penalty on weak-FP64 GPUs while keeping central-FD subtraction exact in FP64.
      const i64 nph = ld * na;
      const i64 nxs = static_cast<i64>(na) * 2 * ncol_d;
      gather_rows(c, dx, ncol_d, xs);
      gather_rows(c, dy, ncol_d, xs + static_cast<i64>(na) * ncol_d);
      const double* ph0 = phi;
      float* pf = phif;
      parallel_for(dev_, nph, [=] __device__(i64 i) { pf[i] = static_cast<float>(ph0[i]); });
      const double* xd = xs;
      float* xf = xsf;
      parallel_for(dev_, nxs, [=] __device__(i64 i) { xf[i] = static_cast<float>(xd[i]); });
      gemm_batched(dev_, 'N', 'N', static_cast<int>(ld), 2 * ncol_d, na, 1.0f, phif, static_cast<int>(ld), 0, xsf, na,
                   0, 0.0f, pxyf, static_cast<int>(ld), 0, 1);
      float* pxf = pxyf;
      const float* pyf = pxyf + ld * ncol_d;
      parallel_for(dev_, n, [=] __device__(i64 g) {
        double dr = 0.0, dgx = 0.0, dgy = 0.0, dgz = 0.0, dt = 0.0;
        for (int k = 0; k < ncol_d; ++k) {
          const float* xk = pxf + k * ld;
          const float* yk = pyf + k * ld;
          const double x0v = static_cast<double>(xk[g]), y0v = static_cast<double>(yk[g]);
          const double x1 = static_cast<double>(xk[n + g]), y1 = static_cast<double>(yk[n + g]);
          const double x2 = static_cast<double>(xk[2 * n + g]), y2 = static_cast<double>(yk[2 * n + g]);
          const double x3 = static_cast<double>(xk[3 * n + g]), y3 = static_cast<double>(yk[3 * n + g]);
          dr += 2.0 * x0v * y0v;
          dgx += 2.0 * (x1 * y0v + x0v * y1);
          dgy += 2.0 * (x2 * y0v + x0v * y2);
          dgz += 2.0 * (x3 * y0v + x0v * y3);
          if (mgga) dt += x1 * y1 + x2 * y2 + x3 * y3;
        }
        const double r0 = rg0[g], gx0 = rg0[n + g], gy0 = rg0[2LL * n + g], gz0 = rg0[3LL * n + g];
        const double t0 = mgga ? rg0[4LL * n + g] : 0.0;
        const double rp = r0 + h * dr, gxp = gx0 + h * dgx, gyp = gy0 + h * dgy, gzp = gz0 + h * dgz;
        const double rm = r0 - h * dr, gxm = gx0 - h * dgx, gym = gy0 - h * dgy, gzm = gz0 - h * dgz;
        double ep, vrp, vsp, vtp, em, vrm, vsm, vtm;
        xc_eval(xc, rp, gxp * gxp + gyp * gyp + gzp * gzp, t0 + h * dt, ep, vrp, vsp, vtp, true);
        xc_eval(xc, rm, gxm * gxm + gym * gym + gzm * gzm, t0 - h * dt, em, vrm, vsm, vtm, true);
        const double wg = pts[4 * g + 3];
        vv[g] = inv2h * wg * (vrp - vrm);
        vv[n + g] = inv2h * 2.0 * wg * (vsp * gxp - vsm * gxm);
        vv[2 * n + g] = inv2h * 2.0 * wg * (vsp * gyp - vsm * gym);
        vv[3 * n + g] = inv2h * 2.0 * wg * (vsp * gzp - vsm * gzm);
        if (mgga) vv[4LL * n + g] = inv2h * 0.25 * wg * (vtp - vtm);
      });
      parallel_for(dev_, static_cast<i64>(n) * ncol_d, [=] __device__(i64 i) {
        const i64 g = i % n, k = i / n;
        const float* yk = pyf + k * ld;
        float* uk = pxf + k * ld;
        const double y0 = static_cast<double>(yk[g]), y1 = static_cast<double>(yk[n + g]);
        const double y2 = static_cast<double>(yk[2 * n + g]), y3 = static_cast<double>(yk[3 * n + g]);
        const double v0 = vv[g], v1 = vv[n + g], v2 = vv[2 * n + g], v3 = vv[3 * n + g];
        const double v4 = mgga ? 2.0 * vv[4LL * n + g] : 0.0;
        uk[g] = static_cast<float>(v0 * y0 + v1 * y1 + v2 * y2 + v3 * y3);
        uk[n + g] = static_cast<float>(v1 * y0 + v4 * y1);
        uk[2 * n + g] = static_cast<float>(v2 * y0 + v4 * y2);
        uk[3 * n + g] = static_cast<float>(v3 * y0 + v4 * y3);
      });
      gemm_batched(dev_, 'T', 'N', na, ncol_d, static_cast<int>(ld), 1.0f, phif, static_cast<int>(ld), 0, pxf,
                   static_cast<int>(ld), 0, 0.0f, subf, na, 0, 1);
      const int* ao_idx = act_ao_ + chunks_[c].a0;
      const float* sf = subf;
      parallel_for(dev_, static_cast<i64>(na) * ncol_d, [=] __device__(i64 i) {
        const i64 r = i % na, k = i / na;
        v[ao_idx[r] + k * nao] += static_cast<double>(sf[i]);
      });
      continue;
    }
    if (dm_mode) {
      const int* ao_idx = act_ao_ + chunks_[c].a0;
      double* ms = msub;
      parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
        const i64 r = i % na, q = i / na;
        ms[i] = dx[ao_idx[r] + static_cast<i64>(nao) * ao_idx[q]];
      });
      response_gemm(dev_, xc, 'N', na, static_cast<int>(ld), phi, static_cast<int>(ld), msub, na, 0.0, qbuf);
      const double* ph = phi;
      const double* qb = qbuf;
      response_points(dev_, xc, n, [=] __device__(i64 g) {
        double dr = 0.0, dgx = 0.0, dgy = 0.0, dgz = 0.0, dt = 0.0;
        for (int m = 0; m < na; ++m) {
          const double* pm = ph + m * ld;
          const double* qm = qb + m * ld;
          const double q0 = qm[g];
          dr += pm[g] * q0;
          dgx += 2.0 * pm[n + g] * q0;
          dgy += 2.0 * pm[2 * n + g] * q0;
          dgz += 2.0 * pm[3 * n + g] * q0;
          if (mgga) dt += 0.5 * (pm[n + g] * qm[n + g] + pm[2 * n + g] * qm[2 * n + g] + pm[3 * n + g] * qm[3 * n + g]);
        }
        const double r0 = rg0[g], gx0 = rg0[n + g], gy0 = rg0[2LL * n + g], gz0 = rg0[3LL * n + g];
        const double t0 = mgga ? rg0[4LL * n + g] : 0.0;
        const double rp = r0 + h * dr, gxp = gx0 + h * dgx, gyp = gy0 + h * dgy, gzp = gz0 + h * dgz;
        const double rm = r0 - h * dr, gxm = gx0 - h * dgx, gym = gy0 - h * dgy, gzm = gz0 - h * dgz;
        double ep, vrp, vsp, vtp, em, vrm, vsm, vtm;
        xc_eval(xc, rp, gxp * gxp + gyp * gyp + gzp * gzp, t0 + h * dt, ep, vrp, vsp, vtp, true);
        xc_eval(xc, rm, gxm * gxm + gym * gym + gzm * gzm, t0 - h * dt, em, vrm, vsm, vtm, true);
        const double wg = pts[4 * g + 3];
        vv[g] = inv2h * wg * (vrp - vrm);
        vv[n + g] = inv2h * 2.0 * wg * (vsp * gxp - vsm * gxm);
        vv[2 * n + g] = inv2h * 2.0 * wg * (vsp * gyp - vsm * gym);
        vv[3 * n + g] = inv2h * 2.0 * wg * (vsp * gzp - vsm * gzm);
        if (mgga) vv[4LL * n + g] = inv2h * 0.25 * wg * (vtp - vtm);
      });
    } else {
      // Stack [dx | dy] into a single projection pass so phi is streamed once instead of twice.
      gather_rows(c, dx, ncol_d, xs);
      gather_rows(c, dy, ncol_d, xs + static_cast<i64>(na) * ncol_d);
      dense_proj_f64(dev_, static_cast<int>(ld), na, 2 * ncol_d, phi, xs, pxy);
      const double* pxd = px;
      const double* pyd = py;
      response_points(dev_, xc, n, [=] __device__(i64 g) {
        double dr = 0.0, dgx = 0.0, dgy = 0.0, dgz = 0.0, dt = 0.0;
        for (int k = 0; k < ncol_d; ++k) {
          const double* xk = pxd + k * ld;
          const double* yk = pyd + k * ld;
          const double x0v = xk[g], y0v = yk[g];
          const double x1 = xk[n + g], y1 = yk[n + g];
          const double x2 = xk[2 * n + g], y2 = yk[2 * n + g];
          const double x3 = xk[3 * n + g], y3 = yk[3 * n + g];
          dr += 2.0 * x0v * y0v;
          dgx += 2.0 * (x1 * y0v + x0v * y1);
          dgy += 2.0 * (x2 * y0v + x0v * y2);
          dgz += 2.0 * (x3 * y0v + x0v * y3);
          if (mgga) dt += x1 * y1 + x2 * y2 + x3 * y3;
        }
        const double r0 = rg0[g], gx0 = rg0[n + g], gy0 = rg0[2LL * n + g], gz0 = rg0[3LL * n + g];
        const double t0 = mgga ? rg0[4LL * n + g] : 0.0;
        const double rp = r0 + h * dr, gxp = gx0 + h * dgx, gyp = gy0 + h * dgy, gzp = gz0 + h * dgz;
        const double rm = r0 - h * dr, gxm = gx0 - h * dgx, gym = gy0 - h * dgy, gzm = gz0 - h * dgz;
        double ep, vrp, vsp, vtp, em, vrm, vsm, vtm;
        xc_eval(xc, rp, gxp * gxp + gyp * gyp + gzp * gzp, t0 + h * dt, ep, vrp, vsp, vtp, true);
        xc_eval(xc, rm, gxm * gxm + gym * gym + gzm * gzm, t0 - h * dt, em, vrm, vsm, vtm, true);
        const double wg = pts[4 * g + 3];
        vv[g] = inv2h * wg * (vrp - vrm);
        vv[n + g] = inv2h * 2.0 * wg * (vsp * gxp - vsm * gxm);
        vv[2 * n + g] = inv2h * 2.0 * wg * (vsp * gyp - vsm * gym);
        vv[3 * n + g] = inv2h * 2.0 * wg * (vsp * gzp - vsm * gzm);
        if (mgga) vv[4LL * n + g] = inv2h * 0.25 * wg * (vtp - vtm);
      });
    }
    if (proj_right) {
      // Direct right projection (f_xc[delta_D] @ dy) = sum_c phi^T @ U with U[4n, ncol_d] overwriting px in place:
      // replaces O(na^2 * 4n) potential matrix assembly with a single O(na * ncol_d * 4n) GEMM (8-10x fewer FLOPs!).
      double* ud = px;
      const double* pyd = py;
      parallel_for(dev_, static_cast<i64>(n) * ncol_d, [=] __device__(i64 i) {
        const i64 g = i % n, k = i / n;
        const double* yk = pyd + k * ld;
        double* uk = ud + k * ld;
        const double y0 = yk[g], y1 = yk[n + g], y2 = yk[2 * n + g], y3 = yk[3 * n + g];
        const double v0 = vv[g], v1 = vv[n + g], v2 = vv[2 * n + g], v3 = vv[3 * n + g];
        const double v4 = mgga ? 2.0 * vv[4LL * n + g] : 0.0;
        uk[g] = v0 * y0 + v1 * y1 + v2 * y2 + v3 * y3;
        uk[n + g] = v1 * y0 + v4 * y1;
        uk[2 * n + g] = v2 * y0 + v4 * y2;
        uk[3 * n + g] = v3 * y0 + v4 * y3;
      });
      if (ncol_d <= 64) {
        if (!project_occupied(dev_, xc, na, ncol_d, static_cast<int>(ld), phi, px, sub))
          gemm_batched(dev_, 'T', 'N', na, ncol_d, static_cast<int>(ld), 1.0, phi, static_cast<int>(ld), 0, px,
                       static_cast<int>(ld), 0, 0.0, sub, na, 0, 1);
      } else {
        gemm(dev_, 'T', 'N', na, ncol_d, static_cast<int>(ld), 1.0, phi, static_cast<int>(ld), px,
             static_cast<int>(ld), 0.0, sub, na);
      }
      const int* ao_idx = act_ao_ + chunks_[c].a0;
      const double* sd = sub;
      parallel_for(dev_, static_cast<i64>(na) * ncol_d, [=] __device__(i64 i) {
        const i64 r = i % na, k = i / na;
        v[ao_idx[r] + k * nao] += sd[i];
      });
      continue;
    }
    const double* ph = phi;
    double* ww = w;
    parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
      const i64 g = i % n, m = i / n;
      const double* pm = ph + m * ld;
      ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] + vv[3 * n + g] * pm[3 * n + g];
    });
    response_gemm(dev_, xc, 'T', na, n, phi, static_cast<int>(ld), w, n, 0.0, sub);
    if (mgga) {
      if (stack_tau) {
        const i64 n3 = 3LL * n;
        double* ww3 = w3;
        parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
          const i64 k = i % n3, m = i / n3;
          const i64 g = k % n;
          ww3[i] = vv[4LL * n + g] * ph[m * ld + n + k];
        });
        response_gemm(dev_, xc, 'T', na, static_cast<int>(n3), phi + n, static_cast<int>(ld), w3,
                      static_cast<int>(n3), 1.0, sub);
      } else {
        for (int a = 1; a <= 3; ++a) {
          const i64 off = static_cast<i64>(a) * n;
          parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
            const i64 g = i % n, m = i / n;
            ww[i] = vv[4LL * n + g] * ph[m * ld + off + g];
          });
          response_gemm(dev_, xc, 'T', na, n, phi + off, static_cast<int>(ld), w, n, 1.0, sub);
        }
      }
    }
    scatter_add(c, sub, acc);
  }
  if (!proj_right) {
    const double* a = acc;
    parallel_for(dev_, nn, [=] __device__(i64 i) {
      const i64 r = i % nao, c = i / nao;
      v[i] = a[i] + a[r * nao + c];
    });
  }
}

namespace {
// Same full-density FD for the square and right-projected magnetic adjoints.
void fxc_dm_points(Device& dev, const GtoXc& xc, int n, int na, int nao, const int* ids, const double* pts,
                   const double* rg0, const double* dm, double h, const double* phi, double* sub, double* q, double* v,
                   double* points = nullptr, double scale = 1., int occ = 0) {
  const int ld = 4 * n;
  if (!occ) {
    parallel_for(dev, i64(na) * na, [=] __device__(i64 i) {
      sub[i] = dm[ids[i % na] + i64(nao) * ids[i / na]];
    });
    response_gemm(dev, xc, 'N', na, ld, phi, ld, sub, na, 0., q);
  }
  const bool mgga = is_gto_mgga(xc.kind);
  const double inv2h = .5 / h;
  response_points(dev, xc, n, [=] __device__(i64 g) {
    double dr = 0., dgx = 0., dgy = 0., dgz = 0., dt = 0.;
    if (occ) {
      // The Z update is Cx Co^T + Co Cx^T. Combine directions BEFORE
      // the normalized FD probe, never the two nonlinear FD potentials.
      const double* t = points + g;
      dr = scale * t[0];
      dgx = scale * t[n];
      dgy = scale * t[2 * n];
      dgz = scale * t[3 * n];
      dt = scale * t[4 * n];
      for (int i = 0; i < occ; ++i) {
        const double* y = q + i64(i) * ld + g;
        const double* x = y + 7LL * occ * ld;
        dr += 2. * x[0] * y[0];
        dgx += 2. * (x[n] * y[0] + y[n] * x[0]);
        dgy += 2. * (x[2 * n] * y[0] + y[2 * n] * x[0]);
        dgz += 2. * (x[3 * n] * y[0] + y[3 * n] * x[0]);
        dt += x[n] * y[n] + x[2 * n] * y[2 * n] + x[3 * n] * y[3 * n];
      }
    } else {
      for (int m = 0; m < na; ++m) {
        const double* pm = phi + i64(m) * ld + g;
        const double* qm = q + i64(m) * ld + g;
        dr += pm[0] * qm[0];
        dgx += 2. * pm[n] * qm[0];
        dgy += 2. * pm[2 * n] * qm[0];
        dgz += 2. * pm[3 * n] * qm[0];
        if (mgga) dt += .5 * (pm[n] * qm[n] + pm[2 * n] * qm[2 * n] + pm[3 * n] * qm[3 * n]);
      }
      if (points) {
        double* t = points + g;
        t[0] = dr;
        t[n] = dgx;
        t[2 * n] = dgy;
        t[3 * n] = dgz;
        t[4 * n] = dt;
      }
    }
    const double r0 = rg0[g], gx0 = rg0[n + g], gy0 = rg0[2LL * n + g], gz0 = rg0[3LL * n + g];
    const double t0 = mgga ? rg0[4LL * n + g] : 0.;
    const double rp = r0 + h * dr, gxp = gx0 + h * dgx, gyp = gy0 + h * dgy, gzp = gz0 + h * dgz;
    const double rm = r0 - h * dr, gxm = gx0 - h * dgx, gym = gy0 - h * dgy, gzm = gz0 - h * dgz;
    double ep, vrp, vsp, vtp, em, vrm, vsm, vtm;
    xc_eval(xc, rp, gxp * gxp + gyp * gyp + gzp * gzp, t0 + h * dt, ep, vrp, vsp, vtp, true);
    xc_eval(xc, rm, gxm * gxm + gym * gym + gzm * gzm, t0 - h * dt, em, vrm, vsm, vtm, true);
    const double wg = pts[4 * g + 3];
    v[g] = inv2h * wg * (vrp - vrm);
    v[n + g] = inv2h * 2. * wg * (vsp * gxp - vsm * gxm);
    v[2 * n + g] = inv2h * 2. * wg * (vsp * gyp - vsm * gym);
    v[3 * n + g] = inv2h * 2. * wg * (vsp * gzp - vsm * gzm);
    v[4LL * n + g] = mgga ? (inv2h * .25 * wg * (vtp - vtm)) : 0.0;
  });
}

// M maps (phi, grad phi) to the symmetric scalar adjoint, i.e. both
// halves of the square update. v[4*n] = w delta(v_tau)/4.
__device__ inline void fxc_contract(double* out, int n, const double* v, double p, double x, double y, double z) {
  const double tau = 2. * v[4 * n];
  out[0] = v[0] * p + v[n] * x + v[2 * n] * y + v[3 * n] * z;
  out[n] = v[n] * p + tau * x;
  out[2 * n] = v[2 * n] * p + tau * y;
  out[3 * n] = v[3 * n] * p + tau * z;
}
}  // namespace

bool GtoGrid::fxc_project(const GtoXc& xc, const double* dm, const double* right, int occ, bool magnetic,
                          double h, double* v, double* points, double scale) {
  LDFT_REQUIRE(fxc_rg0_ && v8_response(xc) && h > 0. && occ > 0 && occ <= nao_ && dm && right && v,
               "gto: invalid projected v8 fxc action");
  const int nao = nao_, nb = block_, nm = nact_max_;
  const int nw = magnetic ? 7 * occ : occ;   // Co, Co1, R Co
  const int ny = magnetic ? 10 * occ : occ;  // scalar, magnetic, row-centre coefficients
  const bool update = magnetic && points;
  const int nx = update ? nw + occ : nw;
  const int nd = update ? occ : nao;
  const int nc = magnetic ? 4 * occ : occ;
  const auto* R = centres_;
  auto& ar = dev_.arena();
  ArenaScope scope(ar);
  const int active = update ? 0 : nm;
  const i64 scratch = i64(nao) * (nd + nc + nw) + i64(nm) * (active + ny)
                    + i64(nb) * (4 * nm + 4 * std::max(active, nx) + 5 + 4 * ny);
  if (scratch * sizeof(double) + 4096 > ar.capacity() - ar.used()) return false;
  auto* delta = ar.alloc<double>(i64(nao) * nd);
  auto* co = ar.alloc<double>(i64(nao) * nc);
  dev_.upload(delta, dm, i64(nao) * nd * sizeof(double));
  dev_.upload(co, right, i64(nao) * nc * sizeof(double));
  auto* result = ar.alloc_zero<double>(i64(nao) * nw);
  auto* phi_s = ar.alloc<double>(4LL * nb * nm);
  auto* sub = update ? nullptr : ar.alloc<double>(i64(nm) * nm);
  auto* q = ar.alloc<double>(4LL * nb * std::max(active, nx));
  auto* pv = ar.alloc<double>(5LL * nb);
  auto* xs = ar.alloc<double>(i64(nm) * ny);
  auto* panel = ar.alloc<double>(4LL * nb * ny);
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na, ld = 4 * n;
    if (!na) continue;
    const double* phi = ao(c, phi_s, fixed_workspace);
    const int* ids = act_ao_ + chunks_[c].a0;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    auto* saved = points ? points + 5LL * chunks_[c].p0 : nullptr;
    auto* rg = fxc_rg0_ + 5LL * chunks_[c].p0;
    if (!update) fxc_dm_points(dev_, xc, n, na, nao, ids, pts, rg, delta, h, phi, sub, q, pv, saved);
    // The common origin R* cancels in Ri-Rj; shift the angular terms
    // consistently but leave the absolute London phase coordinate r intact.
    parallel_for(dev_, i64(na) * nx, [=] __device__(i64 i) {
      const int j = ids[i % na], k = i / na;
      xs[i] = k < nc ? co[j + nao * k] : k >= nw ? delta[j + nao * (k - nw)]
              : co[j + nao * (k % occ)] * (R[3 * j + k / occ - 4] - R[k / occ - 4]);
    });
    response_gemm(dev_, xc, 'N', na, ld, phi, ld, xs, na, 0., q, nx);
    if (update) fxc_dm_points(dev_, xc, n, na, nao, ids, pts, rg, nullptr, h, phi, nullptr, q, pv, saved, scale, occ);
    parallel_for(dev_, i64(n) * occ, [=] __device__(i64 i) {
      const int g = i % n, k = i / n;
      const i64 stride = i64(ld) * occ;
      const double* d = pv + g;
      const double* p = q + i64(k) * ld + g;
      double* w = panel + i64(k) * ld + g;
      fxc_contract(w, n, d, p[0], p[n], p[2 * n], p[3 * n]);
      if (!magnetic) return;
      const double* r = pts + 4 * g;
      const double t = d[4 * n];
      // A1_ij = (Ri-Rj) x [r A0_ij + v_grad phi_i phi_j]/2
      //       + t [(r-Rj) x grad_i phi_j - (r-Ri) x grad_j phi_i].
      // Accumulate Rj before Phi^T, Ri after it, preserving antisymmetry.
      for (int a = 0; a < 3; ++a) {
        const int y = (a + 1) % 3, z = (a + 2) % 3;
        const double* ca = p + (1 + a) * stride;
        fxc_contract(w + (1 + a) * stride, n, d, ca[0], ca[n], ca[2 * n], ca[3 * n]);
        double* row = w + (7 + a) * stride;
        for (int b = 0; b < 4; ++b) row[b * n] = .5 * r[a] * w[b * n];
        row[0] += .5 * d[(a + 1) * n] * p[0] + t * p[(a + 1) * n];
        const double* py = p + (4 + y) * stride;
        const double* pz = p + (4 + z) * stride;
        double* u = w + (4 + a) * stride;
        double col[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) col[b] = .5 * (r[y] * pz[b * n] - r[z] * py[b * n]);
        fxc_contract(u, n, d, col[0], col[1], col[2], col[3]);
        const double sy = r[y] - R[y], sz = r[z] - R[z];
        u[0] += .5 * (d[(y + 1) * n] * pz[0] - d[(z + 1) * n] * py[0])
              - t * (sy * p[(z + 1) * n] - sz * p[(y + 1) * n]);
        u[(y + 1) * n] -= t * (sz * p[0] - pz[0]);
        u[(z + 1) * n] += t * (sy * p[0] - py[0]);
      }
    });
    if (magnetic) magnetic_tn(dev_, xc, na, ld, phi, ld, panel, ld, xs, ny);
    else if (!project_occupied(dev_, xc, na, ny, ld, phi, panel, xs))
      response_gemm(dev_, xc, 'T', na, ld, phi, ld, panel, ld, 0., xs, ny);
    parallel_for(dev_, i64(na) * nw, [=] __device__(i64 i) {
      const int m = i % na, k = i / na, j = ids[m];
      double value = xs[i];
      if (k >= nc) {
        const int a = k / occ - 4, y = (a + 1) % 3, z = (a + 2) % 3;
        value += (R[3 * j + y] - R[y]) * xs[m + na * ((7 + z) * occ + k % occ)]
               - (R[3 * j + z] - R[z]) * xs[m + na * ((7 + y) * occ + k % occ)];
      }
      result[j + nao * k] += value;
    });
  }
  dev_.download(v, result, i64(nao) * nw * sizeof(double));
  return true;
}

void GtoGrid::fxc_giao(const GtoXc& xc, const double* dm_delta, double h, double* v) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown GIAO XC kind " << xc.kind);
  LDFT_REQUIRE(fxc_rg0_ != nullptr, "gto: fxc_giao requires a prior fxc_set_ref call");
  LDFT_REQUIRE(h > 0.0, "gto: fxc_giao requires h > 0");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  if (npoints_ <= 0 || dm_delta == nullptr) {
    dev_.zero(v, 3 * nn * sizeof(double));
    return;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const bool mgga = is_gto_mgga(xc.kind);
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* lhs = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* msub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* qbuf = ar.alloc<double>(4LL * nb * nm);
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pv = ar.alloc<double>(5LL * nb);
  double* acc = ar.alloc_zero<double>(3 * nn);
  double* w3 = mgga ? ar.alloc<double>(3LL * nb * nm) : nullptr;
  double* qphi0 = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* lbuf = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* acc_l = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  const double* R = centres_;
  const bool fixed_workspace = !ozaki_enabled(dev_);

  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    const double* pts = points_ + 4LL * chunks_[c].p0;
    fxc_dm_points(dev_, xc, n, na, nao, act_ao_ + chunks_[c].a0, pts, fxc_rg0_ + 5LL * chunks_[c].p0,
                  dm_delta, h, phi, msub, qbuf, pv);
    const double* ph = phi;
    const double* vv = pv;
    double* ww = w;
    parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
      const i64 g = i % n, m = i / n;
      const double* pm = ph + m * ld;
      ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] + vv[3 * n + g] * pm[3 * n + g];
    });
    double* L = lhs;
    for (int a = 0; a < 3; ++a) {
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        L[i] = pts[4 * g + a] * ww[i] + 0.5 * vv[(a + 1) * n + g] * ph[m * ld + g];
        // Same AO-centred decomposition as vxc_giao, with the directional potential.
        if (mgga) L[i] += 2.0 * vv[4LL * n + g] * ph[m * ld + (a + 1) * n + g];
      });
      if (!(vxc_giao_f32_enabled(xc) && tn_f32_gemm(dev_, na, na, n, phi, static_cast<int>(ld), lhs, n, 0.0, sub)))
        response_gemm(dev_, xc, 'T', na, n, phi, static_cast<int>(ld), lhs, n, 0.0, sub);
      if (mgga) {
        const i64 n3 = 3LL * n;
        double* ww3 = w3;
        parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
          const i64 k = i % n3, m = i / n3;
          const i64 g = k % n;
          ww3[i] = pts[4 * g + a] * vv[4LL * n + g] * ph[m * ld + n + k];
        });
        if (!(vxc_giao_f32_enabled(xc)
              && tn_f32_gemm(dev_, na, na, static_cast<int>(n3), phi + n, static_cast<int>(ld), w3,
                             static_cast<int>(n3), 1.0, sub)))
          response_gemm(dev_, xc, 'T', na, static_cast<int>(n3), phi + n, static_cast<int>(ld), w3,
                        static_cast<int>(n3), 1.0, sub);
      }
      scatter_add(c, sub, acc + static_cast<i64>(a) * nn);
    }
    if (mgga) {
      double* qp = qphi0;
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        qp[i] = vv[4LL * n + g] * ph[m * ld + g];
      });
      const int* ids = act_ao_ + chunks_[c].a0;
      double* lb = lbuf;
      for (int x = 0; x < 3; ++x) {
        const int y = (x + 1) % 3, z = (x + 2) % 3;
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
          const i64 g = i % n, m = i / n;
          const double* pm = ph + m * ld;
          const double* origin = R + 3LL * ids[m];
          lb[i] = (pts[4 * g + y] - origin[y]) * pm[(z + 1) * n + g] -
                  (pts[4 * g + z] - origin[z]) * pm[(y + 1) * n + g];
        });
        response_gemm(dev_, xc, 'T', na, n, lbuf, n, qphi0, n, 0.0, sub);
        scatter_add(c, sub, acc_l + static_cast<i64>(x) * nn);
      }
    }
  }
  double* t = acc;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
    if (r > q) return;
    const double s = t[i] + t[k * nn + q + r * static_cast<i64>(nao)];
    t[i] = s;
    t[k * nn + q + r * static_cast<i64>(nao)] = s;
  });
  const double* al = acc_l;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, r = j % nao, q = j / nao;
    const int y = static_cast<int>((k + 1) % 3), z = static_cast<int>((k + 2) % 3);
    const double* Ty = t + y * nn;
    const double* Tz = t + z * nn;
    double val = 0.5 * ((R[3 * r + y] - R[3 * q + y]) * Tz[j] - (R[3 * r + z] - R[3 * q + z]) * Ty[j]);
    if (mgga) {
      const i64 jt = q + r * static_cast<i64>(nao);
      const double* Lx = al + k * nn;
      val += Lx[j] - Lx[jt];
    }
    v[i] = val;
  });
}

void GtoGrid::xc_pot_and_deriv(int c, const GtoXc& xc, const double* phi, const double* q0, const double* qp, double h,
                               double* pv0, double* pvd, double* ew0, double* ewd) {
  const int n = chunks_[c].n, na = chunks_[c].na;
  const i64 ld = 4LL * n;
  const bool mgga = is_gto_mgga(xc.kind);
  const double* pts = points_ + 4LL * chunks_[c].p0;
  parallel_for(dev_, n, [=] __device__(i64 g) {
    double r0 = 0.0, g0x = 0.0, g0y = 0.0, g0z = 0.0, t0 = 0.0;
    double dr = 0.0, dgx = 0.0, dgy = 0.0, dgz = 0.0, dt = 0.0;
    for (int m = 0; m < na; ++m) {
      const double* pm = phi + m * ld;
      const double* q0m = q0 + m * ld;
      const double* qpm = qp + m * ld;
      const double p0 = pm[g], px = pm[n + g], py = pm[2 * n + g], pz = pm[3 * n + g];
      const double q00 = q0m[g], qp0 = qpm[g];
      r0 += p0 * q00;
      g0x += 2.0 * px * q00;
      g0y += 2.0 * py * q00;
      g0z += 2.0 * pz * q00;
      dr += p0 * qp0;
      dgx += 2.0 * px * qp0;
      dgy += 2.0 * py * qp0;
      dgz += 2.0 * pz * qp0;
      if (mgga) {
        t0 += 0.5 * (px * q0m[n + g] + py * q0m[2 * n + g] + pz * q0m[3 * n + g]);
        dt += 0.5 * (px * qpm[n + g] + py * qpm[2 * n + g] + pz * qpm[3 * n + g]);
      }
    }
    const double w = pts[4 * g + 3];
    double e0, vr0, vs0, vt0;
    xc_eval(xc, r0, g0x * g0x + g0y * g0y + g0z * g0z, t0, e0, vr0, vs0, vt0);
    pv0[g] = w * vr0;
    pv0[n + g] = 2.0 * w * vs0 * g0x;
    pv0[2 * n + g] = 2.0 * w * vs0 * g0y;
    pv0[3 * n + g] = 2.0 * w * vs0 * g0z;
    if (mgga) pv0[4LL * n + g] = 0.25 * w * vt0;
    ew0[g] = w * e0;

    if (r0 <= 1.0e-14) {
      pvd[g] = pvd[n + g] = pvd[2 * n + g] = pvd[3 * n + g] = 0.0;
      if (mgga) pvd[4LL * n + g] = 0.0;
      ewd[g] = 0.0;
      return;
    }
    double hl = h;
    const double ar = fabs(dr);
    if (hl * ar > 0.25 * r0) hl = 0.25 * r0 / ar;
    if (mgga && t0 > 1.0e-14) {
      const double at = fabs(dt);
      if (hl * at > 0.25 * t0) hl = 0.25 * t0 / at;
    }
    if (hl <= 1.0e-15) {
      pvd[g] = pvd[n + g] = pvd[2 * n + g] = pvd[3 * n + g] = 0.0;
      if (mgga) pvd[4LL * n + g] = 0.0;
      ewd[g] = 0.0;
      return;
    }
    const double gpx = g0x + hl * dgx, gpy = g0y + hl * dgy, gpz = g0z + hl * dgz;
    const double gmx = g0x - hl * dgx, gmy = g0y - hl * dgy, gmz = g0z - hl * dgz;
    double ep, vrp, vsp, vtp, em, vrm, vsm, vtm;
    xc_eval(xc, r0 + hl * dr, gpx * gpx + gpy * gpy + gpz * gpz, t0 + hl * dt, ep, vrp, vsp, vtp, true);
    xc_eval(xc, r0 - hl * dr, gmx * gmx + gmy * gmy + gmz * gmz, t0 - hl * dt, em, vrm, vsm, vtm, true);
    const double inv2h = 0.5 / hl;
    pvd[g] = inv2h * w * (vrp - vrm);
    pvd[n + g] = inv2h * 2.0 * w * (vsp * gpx - vsm * gmx);
    pvd[2 * n + g] = inv2h * 2.0 * w * (vsp * gpy - vsm * gmy);
    pvd[3 * n + g] = inv2h * 2.0 * w * (vsp * gpz - vsm * gmz);
    if (mgga) pvd[4LL * n + g] = inv2h * 0.25 * w * (vtp - vtm);
    ewd[g] = inv2h * w * (ep - em);
  });
}

void GtoGrid::xc_pot_and_deriv_uks(int c, const GtoXc& xc, const double* phi, const double* q0a, const double* q0b,
                                   const double* qpa, const double* qpb, double h, double* pv0a, double* pv0b,
                                   double* pvda, double* pvdb, double* ew0, double* ewd) {
  const int n = chunks_[c].n, na = chunks_[c].na;
  const i64 ld = 4LL * n;
  const bool mgga = is_gto_mgga(xc.kind);
  const double* pts = points_ + 4LL * chunks_[c].p0;
  parallel_for(dev_, n, [=] __device__(i64 g) {
    double ra0 = 0.0, ga0[3] = {0.0, 0.0, 0.0}, ta0 = 0.0;
    double dra = 0.0, dga[3] = {0.0, 0.0, 0.0}, dta = 0.0;
    double rb0 = 0.0, gb0[3] = {0.0, 0.0, 0.0}, tb0 = 0.0;
    double drb = 0.0, dgb[3] = {0.0, 0.0, 0.0}, dtb = 0.0;
    for (int m = 0; m < na; ++m) {
      const double* pm = phi + m * ld;
      const double p0 = pm[g], px = pm[n + g], py = pm[2 * n + g], pz = pm[3 * n + g];
      if (q0a) {
        const double* qm = q0a + m * ld;
        const double q00 = qm[g];
        ra0 += p0 * q00;
        ga0[0] += 2.0 * px * q00;
        ga0[1] += 2.0 * py * q00;
        ga0[2] += 2.0 * pz * q00;
        if (mgga) ta0 += 0.5 * (px * qm[n + g] + py * qm[2 * n + g] + pz * qm[3 * n + g]);
      }
      if (qpa) {
        const double* qm = qpa + m * ld;
        const double q00 = qm[g];
        dra += p0 * q00;
        dga[0] += 2.0 * px * q00;
        dga[1] += 2.0 * py * q00;
        dga[2] += 2.0 * pz * q00;
        if (mgga) dta += 0.5 * (px * qm[n + g] + py * qm[2 * n + g] + pz * qm[3 * n + g]);
      }
      if (q0b) {
        const double* qm = q0b + m * ld;
        const double q00 = qm[g];
        rb0 += p0 * q00;
        gb0[0] += 2.0 * px * q00;
        gb0[1] += 2.0 * py * q00;
        gb0[2] += 2.0 * pz * q00;
        if (mgga) tb0 += 0.5 * (px * qm[n + g] + py * qm[2 * n + g] + pz * qm[3 * n + g]);
      }
      if (qpb) {
        const double* qm = qpb + m * ld;
        const double q00 = qm[g];
        drb += p0 * q00;
        dgb[0] += 2.0 * px * q00;
        dgb[1] += 2.0 * py * q00;
        dgb[2] += 2.0 * pz * q00;
        if (mgga) dtb += 0.5 * (px * qm[n + g] + py * qm[2 * n + g] + pz * qm[3 * n + g]);
      }
    }
    const double w = pts[4 * g + 3];
    const double saa0 = ga0[0] * ga0[0] + ga0[1] * ga0[1] + ga0[2] * ga0[2];
    const double sbb0 = gb0[0] * gb0[0] + gb0[1] * gb0[1] + gb0[2] * gb0[2];
    const double sab0 = ga0[0] * gb0[0] + ga0[1] * gb0[1] + ga0[2] * gb0[2];
    double e0, vra0, vrb0, vsaa0, vsab0, vsbb0, vta0, vtb0;
    xc_eval_uks(xc, ra0, rb0, saa0, sab0, sbb0, ta0, tb0, e0, vra0, vrb0, vsaa0, vsab0, vsbb0, vta0, vtb0);
    pv0a[g] = w * vra0;
    pv0b[g] = w * vrb0;
    for (int a = 0; a < 3; ++a) {
      pv0a[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsaa0 * ga0[a] + vsab0 * gb0[a]);
      pv0b[(a + 1) * static_cast<i64>(n) + g] = w * (2.0 * vsbb0 * gb0[a] + vsab0 * ga0[a]);
    }
    if (mgga) {
      pv0a[4LL * n + g] = 0.25 * w * vta0;
      pv0b[4LL * n + g] = 0.25 * w * vtb0;
    }
    ew0[g] = w * e0;

    if (ra0 <= 1.0e-14) { dra = dga[0] = dga[1] = dga[2] = dta = 0.0; }
    if (rb0 <= 1.0e-14) { drb = dgb[0] = dgb[1] = dgb[2] = dtb = 0.0; }
    if (ra0 + rb0 <= 1.0e-14) {
      for (int a = 0; a < 4; ++a) {
        pvda[a * static_cast<i64>(n) + g] = 0.0;
        pvdb[a * static_cast<i64>(n) + g] = 0.0;
      }
      if (mgga) { pvda[4LL * n + g] = pvdb[4LL * n + g] = 0.0; }
      ewd[g] = 0.0;
      return;
    }
    double hl = h;
    if (ra0 > 1.0e-14) {
      const double ara = fabs(dra);
      if (hl * ara > 0.25 * ra0) hl = 0.25 * ra0 / ara;
      if (mgga && ta0 > 1.0e-14) {
        const double ata = fabs(dta);
        if (hl * ata > 0.25 * ta0) hl = 0.25 * ta0 / ata;
      }
    }
    if (rb0 > 1.0e-14) {
      const double arb = fabs(drb);
      if (hl * arb > 0.25 * rb0) hl = 0.25 * rb0 / arb;
      if (mgga && tb0 > 1.0e-14) {
        const double atb = fabs(dtb);
        if (hl * atb > 0.25 * tb0) hl = 0.25 * tb0 / atb;
      }
    }
    if (hl <= 1.0e-15) {
      for (int a = 0; a < 4; ++a) {
        pvda[a * static_cast<i64>(n) + g] = 0.0;
        pvdb[a * static_cast<i64>(n) + g] = 0.0;
      }
      if (mgga) { pvda[4LL * n + g] = pvdb[4LL * n + g] = 0.0; }
      ewd[g] = 0.0;
      return;
    }
    double gap[3], gam[3], gbp[3], gbm[3];
    for (int a = 0; a < 3; ++a) {
      gap[a] = ga0[a] + hl * dga[a];
      gam[a] = ga0[a] - hl * dga[a];
      gbp[a] = gb0[a] + hl * dgb[a];
      gbm[a] = gb0[a] - hl * dgb[a];
    }
    const double saap = gap[0] * gap[0] + gap[1] * gap[1] + gap[2] * gap[2];
    const double sbbp = gbp[0] * gbp[0] + gbp[1] * gbp[1] + gbp[2] * gbp[2];
    const double sabp = gap[0] * gbp[0] + gap[1] * gbp[1] + gap[2] * gbp[2];
    const double saam = gam[0] * gam[0] + gam[1] * gam[1] + gam[2] * gam[2];
    const double sbbm = gbm[0] * gbm[0] + gbm[1] * gbm[1] + gbm[2] * gbm[2];
    const double sabm = gam[0] * gbm[0] + gam[1] * gbm[1] + gam[2] * gbm[2];
    double ep, vrap, vrbp, vsaap, vsabp, vsbbp, vtap, vtbp;
    double em, vram, vrbm, vsaam, vsabm, vsbbm, vtam, vtbm;
    xc_eval_uks(xc, ra0 + hl * dra, rb0 + hl * drb, saap, sabp, sbbp, ta0 + hl * dta, tb0 + hl * dtb,
                ep, vrap, vrbp, vsaap, vsabp, vsbbp, vtap, vtbp);
    xc_eval_uks(xc, ra0 - hl * dra, rb0 - hl * drb, saam, sabm, sbbm, ta0 - hl * dta, tb0 - hl * dtb,
                em, vram, vrbm, vsaam, vsabm, vsbbm, vtam, vtbm);
    const double inv2h = 0.5 / hl;
    pvda[g] = inv2h * w * (vrap - vram);
    pvdb[g] = inv2h * w * (vrbp - vrbm);
    for (int a = 0; a < 3; ++a) {
      pvda[(a + 1) * static_cast<i64>(n) + g] =
          inv2h * w * ((2.0 * vsaap * gap[a] + vsabp * gbp[a]) - (2.0 * vsaam * gam[a] + vsabm * gbm[a]));
      pvdb[(a + 1) * static_cast<i64>(n) + g] =
          inv2h * w * ((2.0 * vsbbp * gbp[a] + vsabp * gap[a]) - (2.0 * vsbbm * gbm[a] + vsabm * gam[a]));
    }
    if (mgga) {
      pvda[4LL * n + g] = inv2h * 0.25 * w * (vtap - vtam);
      pvdb[4LL * n + g] = inv2h * 0.25 * w * (vtbp - vtbm);
    }
    ewd[g] = inv2h * w * (ep - em);
  });
}

void GtoGrid::fxc_set_ref_uks(const double* xa0, int na0, const double* xb0, int nb0) {
  const std::size_t bytes = static_cast<std::size_t>(10LL * std::max(npoints_, 1)) * sizeof(double);
  if (!fxc_rg0_uks_) LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&fxc_rg0_uks_), bytes));
  dev_.zero(fxc_rg0_uks_, bytes);
  if ((na0 <= 0 && nb0 <= 0) || npoints_ <= 0) return;
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nb = block_, nm = nact_max_;
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* xsa = (na0 > 0) ? ar.alloc<double>(static_cast<i64>(nm) * na0) : nullptr;
  double* xsb = (nb0 > 0) ? ar.alloc<double>(static_cast<i64>(nm) * nb0) : nullptr;
  double* pxa = (na0 > 0) ? ar.alloc<double>(4LL * nb * na0) : nullptr;
  double* pxb = (nb0 > 0) ? ar.alloc<double>(4LL * nb * nb0) : nullptr;
  const bool fixed_workspace = !ozaki_enabled(dev_);
  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    if (na0 > 0) {
      gather_rows(c, xa0, na0, xsa);
      dense_proj_f64(dev_, static_cast<int>(ld), na, na0, phi, xsa, pxa);
    }
    if (nb0 > 0) {
      gather_rows(c, xb0, nb0, xsb);
      dense_proj_f64(dev_, static_cast<int>(ld), na, nb0, phi, xsb, pxb);
    }
    double* rg = fxc_rg0_uks_ + 10LL * chunks_[c].p0;
    const double* pa = pxa;
    const double* pb = pxb;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      double ra = 0.0, gax = 0.0, gay = 0.0, gaz = 0.0, ta = 0.0;
      for (int k = 0; k < na0; ++k) {
        const double* xk = pa + k * ld;
        const double x0v = xk[g], x1 = xk[n + g], x2 = xk[2 * n + g], x3 = xk[3 * n + g];
        ra += x0v * x0v;
        gax += 2.0 * x1 * x0v;
        gay += 2.0 * x2 * x0v;
        gaz += 2.0 * x3 * x0v;
        ta += 0.5 * (x1 * x1 + x2 * x2 + x3 * x3);
      }
      double rb = 0.0, gbx = 0.0, gby = 0.0, gbz = 0.0, tb = 0.0;
      for (int k = 0; k < nb0; ++k) {
        const double* xk = pb + k * ld;
        const double x0v = xk[g], x1 = xk[n + g], x2 = xk[2 * n + g], x3 = xk[3 * n + g];
        rb += x0v * x0v;
        gbx += 2.0 * x1 * x0v;
        gby += 2.0 * x2 * x0v;
        gbz += 2.0 * x3 * x0v;
        tb += 0.5 * (x1 * x1 + x2 * x2 + x3 * x3);
      }
      rg[0LL * n + g] = ra;
      rg[1LL * n + g] = gax;
      rg[2LL * n + g] = gay;
      rg[3LL * n + g] = gaz;
      rg[4LL * n + g] = ta;
      rg[5LL * n + g] = rb;
      rg[6LL * n + g] = gbx;
      rg[7LL * n + g] = gby;
      rg[8LL * n + g] = gbz;
      rg[9LL * n + g] = tb;
    });
  }
}

void GtoGrid::fxc_apply_uks(const GtoXc& xc, const double* dxa, const double* dya, int na_d, const double* dxb,
                            const double* dyb, int nb_d, double h, double* va, double* vb, bool proj_right) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown XC kind " << xc.kind);
  LDFT_REQUIRE(fxc_rg0_uks_ != nullptr, "gto: fxc_apply_uks requires a prior fxc_set_ref_uks call");
  LDFT_REQUIRE(h > 0.0, "gto: fxc_apply_uks requires h > 0");
  const bool dm_mode = (na_d < 0 && nb_d < 0);
  LDFT_REQUIRE(!proj_right || !dm_mode, "gto: fxc_apply_uks(proj_right) requires factor mode");
  LDFT_REQUIRE(dm_mode || (na_d >= 0 && nb_d >= 0), "gto: invalid UKS fxc_apply column counts");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  const i64 out_a = proj_right ? static_cast<i64>(nao) * na_d : nn;
  const i64 out_b = proj_right ? static_cast<i64>(nao) * nb_d : nn;
  if (va && out_a > 0) dev_.zero(va, static_cast<std::size_t>(out_a) * sizeof(double));
  if (vb && out_b > 0) dev_.zero(vb, static_cast<std::size_t>(out_b) * sizeof(double));
  if (npoints_ <= 0 || (!dm_mode && na_d == 0 && nb_d == 0)) return;
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const bool mgga = is_gto_mgga(xc.kind);
  const int ntot_d = dm_mode ? 0 : (na_d + nb_d);
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* pva = ar.alloc<double>(5LL * nb);
  double* pvb = ar.alloc<double>(5LL * nb);
  double* w = proj_right ? nullptr : ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* sub = ar.alloc<double>(proj_right ? (static_cast<i64>(nm) * std::max({na_d, nb_d, 1}))
                                            : (static_cast<i64>(nm) * nm));
  double* acc_a = proj_right ? nullptr : ar.alloc_zero<double>(nn);
  double* acc_b = proj_right ? nullptr : ar.alloc_zero<double>(nn);
  double* xs = dm_mode ? nullptr : ar.alloc<double>(static_cast<i64>(nm) * 2 * ntot_d);
  double* pxy = dm_mode ? nullptr : ar.alloc<double>(4LL * nb * 2 * ntot_d);
  double* msub = dm_mode ? ar.alloc<double>(static_cast<i64>(nm) * nm) : nullptr;
  double* qbuf_a = dm_mode ? ar.alloc<double>(4LL * nb * nm) : nullptr;
  double* qbuf_b = dm_mode ? ar.alloc<double>(4LL * nb * nm) : nullptr;
  const std::size_t tau3_bytes = static_cast<std::size_t>(3LL * nb * nm) * sizeof(double);
  const bool stack_tau = !proj_right && mgga && (ar.capacity() - ar.used() > 2 * tau3_bytes + (64ULL << 20));
  double* w3 = stack_tau ? ar.alloc<double>(3LL * nb * nm) : nullptr;
  const bool fixed_workspace = !ozaki_enabled(dev_);

  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    const double* rg0 = fxc_rg0_uks_ + 10LL * chunks_[c].p0;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    double* pxa = nullptr;
    double* pya = nullptr;
    double* pxb = nullptr;
    double* pyb = nullptr;
    if (dm_mode) {
      const int* ao_idx = act_ao_ + chunks_[c].a0;
      double* ms = msub;
      if (dxa) {
        parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
          const i64 r = i % na, q = i / na;
          ms[i] = dxa[ao_idx[r] + static_cast<i64>(nao) * ao_idx[q]];
        });
        gemm(dev_, 'N', 'N', static_cast<int>(ld), na, na, 1.0, phi, static_cast<int>(ld), msub, na, 0.0, qbuf_a,
             static_cast<int>(ld));
      } else {
        dev_.zero(qbuf_a, static_cast<std::size_t>(ld) * na * sizeof(double));
      }
      if (dxb) {
        parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
          const i64 r = i % na, q = i / na;
          ms[i] = dxb[ao_idx[r] + static_cast<i64>(nao) * ao_idx[q]];
        });
        gemm(dev_, 'N', 'N', static_cast<int>(ld), na, na, 1.0, phi, static_cast<int>(ld), msub, na, 0.0, qbuf_b,
             static_cast<int>(ld));
      } else {
        dev_.zero(qbuf_b, static_cast<std::size_t>(ld) * na * sizeof(double));
      }
    } else {
      i64 col_off = 0;
      if (na_d > 0) {
        gather_rows(c, dxa, na_d, xs + col_off * na);
        gather_rows(c, dya, na_d, xs + (col_off + na_d) * na);
        pxa = pxy + col_off * ld;
        pya = pxy + (col_off + na_d) * ld;
        col_off += 2 * na_d;
      }
      if (nb_d > 0) {
        gather_rows(c, dxb, nb_d, xs + col_off * na);
        gather_rows(c, dyb, nb_d, xs + (col_off + nb_d) * na);
        pxb = pxy + col_off * ld;
        pyb = pxy + (col_off + nb_d) * ld;
        col_off += 2 * nb_d;
      }
      dense_proj_f64(dev_, static_cast<int>(ld), na, 2 * ntot_d, phi, xs, pxy);
    }

    const double* ph = phi;
    const double* qba = qbuf_a;
    const double* qbb = qbuf_b;
    const double* p_xa = pxa;
    const double* p_ya = pya;
    const double* p_xb = pxb;
    const double* p_yb = pyb;
    double* vva = pva;
    double* vvb = pvb;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      double dra = 0.0, dga0 = 0.0, dga1 = 0.0, dga2 = 0.0, dta = 0.0;
      double drb = 0.0, dgb0 = 0.0, dgb1 = 0.0, dgb2 = 0.0, dtb = 0.0;
      if (dm_mode) {
        for (int m = 0; m < na; ++m) {
          const double* pm = ph + m * ld;
          const double p0 = pm[g], p1 = pm[n + g], p2 = pm[2 * n + g], p3 = pm[3 * n + g];
          const double* qma = qba + m * ld;
          const double qa0 = qma[g];
          dra += p0 * qa0;
          dga0 += 2.0 * p1 * qa0;
          dga1 += 2.0 * p2 * qa0;
          dga2 += 2.0 * p3 * qa0;
          if (mgga) dta += 0.5 * (p1 * qma[n + g] + p2 * qma[2 * n + g] + p3 * qma[3 * n + g]);
          const double* qmb = qbb + m * ld;
          const double qb0 = qmb[g];
          drb += p0 * qb0;
          dgb0 += 2.0 * p1 * qb0;
          dgb1 += 2.0 * p2 * qb0;
          dgb2 += 2.0 * p3 * qb0;
          if (mgga) dtb += 0.5 * (p1 * qmb[n + g] + p2 * qmb[2 * n + g] + p3 * qmb[3 * n + g]);
        }
      } else {
        for (int k = 0; k < na_d; ++k) {
          const double* xk = p_xa + k * ld;
          const double* yk = p_ya + k * ld;
          const double x0v = xk[g], y0v = yk[g];
          const double x1 = xk[n + g], y1 = yk[n + g];
          const double x2 = xk[2 * n + g], y2 = yk[2 * n + g];
          const double x3 = xk[3 * n + g], y3 = yk[3 * n + g];
          dra += 2.0 * x0v * y0v;
          dga0 += 2.0 * (x1 * y0v + x0v * y1);
          dga1 += 2.0 * (x2 * y0v + x0v * y2);
          dga2 += 2.0 * (x3 * y0v + x0v * y3);
          if (mgga) dta += x1 * y1 + x2 * y2 + x3 * y3;
        }
        for (int k = 0; k < nb_d; ++k) {
          const double* xk = p_xb + k * ld;
          const double* yk = p_yb + k * ld;
          const double x0v = xk[g], y0v = yk[g];
          const double x1 = xk[n + g], y1 = yk[n + g];
          const double x2 = xk[2 * n + g], y2 = yk[2 * n + g];
          const double x3 = xk[3 * n + g], y3 = yk[3 * n + g];
          drb += 2.0 * x0v * y0v;
          dgb0 += 2.0 * (x1 * y0v + x0v * y1);
          dgb1 += 2.0 * (x2 * y0v + x0v * y2);
          dgb2 += 2.0 * (x3 * y0v + x0v * y3);
          if (mgga) dtb += x1 * y1 + x2 * y2 + x3 * y3;
        }
      }
      const double ra0 = rg0[0LL * n + g], ga0x = rg0[1LL * n + g], ga0y = rg0[2LL * n + g], ga0z = rg0[3LL * n + g];
      const double ta0 = mgga ? rg0[4LL * n + g] : 0.0;
      const double rb0 = rg0[5LL * n + g], gb0x = rg0[6LL * n + g], gb0y = rg0[7LL * n + g], gb0z = rg0[8LL * n + g];
      const double tb0 = mgga ? rg0[9LL * n + g] : 0.0;
      if (ra0 <= 1.0e-14) { dra = dga0 = dga1 = dga2 = dta = 0.0; }
      if (rb0 <= 1.0e-14) { drb = dgb0 = dgb1 = dgb2 = dtb = 0.0; }
      if (ra0 + rb0 <= 1.0e-14) {
        for (int a = 0; a < 5; ++a) { vva[a * static_cast<i64>(n) + g] = vvb[a * static_cast<i64>(n) + g] = 0.0; }
        return;
      }
      double hl = h;
      if (ra0 > 1.0e-14) {
        const double ara = fabs(dra);
        if (hl * ara > 0.25 * ra0) hl = 0.25 * ra0 / ara;
        if (mgga && ta0 > 1.0e-14) {
          const double ata = fabs(dta);
          if (hl * ata > 0.25 * ta0) hl = 0.25 * ta0 / ata;
        }
      }
      if (rb0 > 1.0e-14) {
        const double arb = fabs(drb);
        if (hl * arb > 0.25 * rb0) hl = 0.25 * rb0 / arb;
        if (mgga && tb0 > 1.0e-14) {
          const double atb = fabs(dtb);
          if (hl * atb > 0.25 * tb0) hl = 0.25 * tb0 / atb;
        }
      }
      if (hl <= 1.0e-15) {
        for (int a = 0; a < 5; ++a) { vva[a * static_cast<i64>(n) + g] = vvb[a * static_cast<i64>(n) + g] = 0.0; }
        return;
      }
      const double gaxp = ga0x + hl * dga0, gayp = ga0y + hl * dga1, gazp = ga0z + hl * dga2;
      const double gaxm = ga0x - hl * dga0, gaym = ga0y - hl * dga1, gazm = ga0z - hl * dga2;
      const double gbxp = gb0x + hl * dgb0, gbyp = gb0y + hl * dgb1, gbzp = gb0z + hl * dgb2;
      const double gbxm = gb0x - hl * dgb0, gbym = gb0y - hl * dgb1, gbzm = gb0z - hl * dgb2;
      const double saap = gaxp * gaxp + gayp * gayp + gazp * gazp;
      const double sbbp = gbxp * gbxp + gbyp * gbyp + gbzp * gbzp;
      const double sabp = gaxp * gbxp + gayp * gbyp + gazp * gbzp;
      const double saam = gaxm * gaxm + gaym * gaym + gazm * gazm;
      const double sbbm = gbxm * gbxm + gbym * gbym + gbzm * gbzm;
      const double sabm = gaxm * gbxm + gaym * gbym + gazm * gbzm;
      double ep, vrap, vrbp, vsaap, vsabp, vsbbp, vtap, vtbp;
      double em, vram, vrbm, vsaam, vsabm, vsbbm, vtam, vtbm;
      xc_eval_uks(xc, ra0 + hl * dra, rb0 + hl * drb, saap, sabp, sbbp, ta0 + hl * dta, tb0 + hl * dtb,
                  ep, vrap, vrbp, vsaap, vsabp, vsbbp, vtap, vtbp);
      xc_eval_uks(xc, ra0 - hl * dra, rb0 - hl * drb, saam, sabm, sbbm, ta0 - hl * dta, tb0 - hl * dtb,
                  em, vram, vrbm, vsaam, vsabm, vsbbm, vtam, vtbm);
      const double inv2h = 0.5 / hl;
      const double wg = pts[4 * g + 3];
      vva[g] = inv2h * wg * (vrap - vram);
      vvb[g] = inv2h * wg * (vrbp - vrbm);
      vva[n + g] = inv2h * wg * ((2.0 * vsaap * gaxp + vsabp * gbxp) - (2.0 * vsaam * gaxm + vsabm * gbxm));
      vva[2 * n + g] = inv2h * wg * ((2.0 * vsaap * gayp + vsabp * gbyp) - (2.0 * vsaam * gaym + vsabm * gbym));
      vva[3 * n + g] = inv2h * wg * ((2.0 * vsaap * gazp + vsabp * gbzp) - (2.0 * vsaam * gazm + vsabm * gbzm));
      vvb[n + g] = inv2h * wg * ((2.0 * vsbbp * gbxp + vsabp * gaxp) - (2.0 * vsbbm * gbxm + vsabm * gaxm));
      vvb[2 * n + g] = inv2h * wg * ((2.0 * vsbbp * gbyp + vsabp * gayp) - (2.0 * vsbbm * gbym + vsabm * gaym));
      vvb[3 * n + g] = inv2h * wg * ((2.0 * vsbbp * gbzp + vsabp * gazp) - (2.0 * vsbbm * gbzm + vsabm * gazm));
      vva[4LL * n + g] = mgga ? inv2h * 0.25 * wg * (vtap - vtam) : 0.0;
      vvb[4LL * n + g] = mgga ? inv2h * 0.25 * wg * (vtbp - vtbm) : 0.0;
    });

    if (proj_right) {
      auto finish_proj = [&](double* ud, const double* pyd, const double* vv, int ncol_s, double* vout) {
        if (ncol_s <= 0 || !vout) return;
        parallel_for(dev_, static_cast<i64>(n) * ncol_s, [=] __device__(i64 i) {
          const i64 g = i % n, k = i / n;
          const double* yk = pyd + k * ld;
          double* uk = ud + k * ld;
          const double y0 = yk[g], y1 = yk[n + g], y2 = yk[2 * n + g], y3 = yk[3 * n + g];
          const double v0 = vv[g], v1 = vv[n + g], v2 = vv[2 * n + g], v3 = vv[3 * n + g];
          const double v4 = mgga ? 2.0 * vv[4LL * n + g] : 0.0;
          uk[g] = v0 * y0 + v1 * y1 + v2 * y2 + v3 * y3;
          uk[n + g] = v1 * y0 + v4 * y1;
          uk[2 * n + g] = v2 * y0 + v4 * y2;
          uk[3 * n + g] = v3 * y0 + v4 * y3;
        });
        if (ncol_s <= 64) {
          gemm_batched(dev_, 'T', 'N', na, ncol_s, static_cast<int>(ld), 1.0, phi, static_cast<int>(ld), 0, ud,
                       static_cast<int>(ld), 0, 0.0, sub, na, 0, 1);
        } else {
          gemm(dev_, 'T', 'N', na, ncol_s, static_cast<int>(ld), 1.0, phi, static_cast<int>(ld), ud,
               static_cast<int>(ld), 0.0, sub, na);
        }
        const int* ao_idx = act_ao_ + chunks_[c].a0;
        const double* sd = sub;
        parallel_for(dev_, static_cast<i64>(na) * ncol_s, [=] __device__(i64 i) {
          const i64 r = i % na, k = i / na;
          vout[ao_idx[r] + k * nao] += sd[i];
        });
      };
      finish_proj(pxa, pya, pva, na_d, va);
      finish_proj(pxb, pyb, pvb, nb_d, vb);
      continue;
    }

    auto accum_spin = [&](const double* vv, double* acc) {
      double* ww = w;
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        const double* pm = ph + m * ld;
        ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] + vv[3 * n + g] * pm[3 * n + g];
      });
      gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), w, n, 0.0, sub, na);
      if (mgga) {
        if (stack_tau) {
          const i64 n3 = 3LL * n;
          double* ww3 = w3;
          parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
            const i64 k = i % n3, m = i / n3;
            const i64 g = k % n;
            ww3[i] = vv[4LL * n + g] * ph[m * ld + n + k];
          });
          gemm(dev_, 'T', 'N', na, na, static_cast<int>(n3), 1.0, phi + n, static_cast<int>(ld), w3,
               static_cast<int>(n3), 1.0, sub, na);
        } else {
          for (int a = 1; a <= 3; ++a) {
            const i64 off = static_cast<i64>(a) * n;
            parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
              const i64 g = i % n, m = i / n;
              ww[i] = vv[4LL * n + g] * ph[m * ld + off + g];
            });
            gemm(dev_, 'T', 'N', na, na, n, 1.0, phi + off, static_cast<int>(ld), w, n, 1.0, sub, na);
          }
        }
      }
      scatter_add(c, sub, acc);
    };
    accum_spin(pva, acc_a);
    accum_spin(pvb, acc_b);
  }
  if (!proj_right) {
    const double* aa = acc_a;
    const double* ab = acc_b;
    parallel_for(dev_, nn, [=] __device__(i64 i) {
      const i64 r = i % nao, c = i / nao;
      va[i] = aa[i] + aa[r * nao + c];
      vb[i] = ab[i] + ab[r * nao + c];
    });
  }
}

void GtoGrid::fxc_giao_uks(const GtoXc& xc, const double* dma_delta, const double* dmb_delta, double h, double* va,
                           double* vb) {
  LDFT_REQUIRE(xc.kind >= kGtoLda && xc.kind <= kGtoXcKindMax, "gto: unknown GIAO XC kind " << xc.kind);
  LDFT_REQUIRE(fxc_rg0_uks_ != nullptr, "gto: fxc_giao_uks requires a prior fxc_set_ref_uks call");
  LDFT_REQUIRE(h > 0.0, "gto: fxc_giao_uks requires h > 0");
  const int nb = block_, nao = nao_, nm = nact_max_;
  const i64 nn = static_cast<i64>(nao) * nao;
  if (npoints_ <= 0 || (!dma_delta && !dmb_delta)) {
    dev_.zero(va, 3 * nn * sizeof(double));
    dev_.zero(vb, 3 * nn * sizeof(double));
    return;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const bool mgga = is_gto_mgga(xc.kind);
  double* phi_s = ar.alloc<double>(4LL * nb * nm);
  double* w = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* lhs = ar.alloc<double>(static_cast<i64>(nb) * nm);
  double* msub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* qbuf_a = ar.alloc<double>(4LL * nb * nm);
  double* qbuf_b = ar.alloc<double>(4LL * nb * nm);
  double* sub = ar.alloc<double>(static_cast<i64>(nm) * nm);
  double* pva = ar.alloc<double>(5LL * nb);
  double* pvb = ar.alloc<double>(5LL * nb);
  double* acc_a = ar.alloc_zero<double>(3 * nn);
  double* acc_b = ar.alloc_zero<double>(3 * nn);
  double* w3 = mgga ? ar.alloc<double>(3LL * nb * nm) : nullptr;
  double* qphi0 = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* lbuf = mgga ? ar.alloc<double>(static_cast<i64>(nb) * nm) : nullptr;
  double* acc_da = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  double* acc_la = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  double* acc_db = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  double* acc_lb = mgga ? ar.alloc_zero<double>(3 * nn) : nullptr;
  const double* R = centres_;
  const bool fixed_workspace = !ozaki_enabled(dev_);

  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const i64 ld = 4LL * n;
    const double* phi = ao(c, phi_s, fixed_workspace);
    const int* ao_idx = act_ao_ + chunks_[c].a0;
    double* ms = msub;
    if (dma_delta) {
      parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
        const i64 r = i % na, q = i / na;
        ms[i] = dma_delta[ao_idx[r] + static_cast<i64>(nao) * ao_idx[q]];
      });
      gemm(dev_, 'N', 'N', static_cast<int>(ld), na, na, 1.0, phi, static_cast<int>(ld), msub, na, 0.0, qbuf_a,
           static_cast<int>(ld));
    } else {
      dev_.zero(qbuf_a, static_cast<std::size_t>(ld) * na * sizeof(double));
    }
    if (dmb_delta) {
      parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
        const i64 r = i % na, q = i / na;
        ms[i] = dmb_delta[ao_idx[r] + static_cast<i64>(nao) * ao_idx[q]];
      });
      gemm(dev_, 'N', 'N', static_cast<int>(ld), na, na, 1.0, phi, static_cast<int>(ld), msub, na, 0.0, qbuf_b,
           static_cast<int>(ld));
    } else {
      dev_.zero(qbuf_b, static_cast<std::size_t>(ld) * na * sizeof(double));
    }
    const double* rg0 = fxc_rg0_uks_ + 10LL * chunks_[c].p0;
    const double* pts = points_ + 4LL * chunks_[c].p0;
    const double* ph = phi;
    const double* qba = qbuf_a;
    const double* qbb = qbuf_b;
    double* vva = pva;
    double* vvb = pvb;
    parallel_for(dev_, n, [=] __device__(i64 g) {
      double dra = 0.0, dga0 = 0.0, dga1 = 0.0, dga2 = 0.0, dta = 0.0;
      double drb = 0.0, dgb0 = 0.0, dgb1 = 0.0, dgb2 = 0.0, dtb = 0.0;
      for (int m = 0; m < na; ++m) {
        const double* pm = ph + m * ld;
        const double p0 = pm[g], p1 = pm[n + g], p2 = pm[2 * n + g], p3 = pm[3 * n + g];
        const double* qma = qba + m * ld;
        const double qa0 = qma[g];
        dra += p0 * qa0;
        dga0 += 2.0 * p1 * qa0;
        dga1 += 2.0 * p2 * qa0;
        dga2 += 2.0 * p3 * qa0;
        if (mgga) dta += 0.5 * (p1 * qma[n + g] + p2 * qma[2 * n + g] + p3 * qma[3 * n + g]);
        const double* qmb = qbb + m * ld;
        const double qb0 = qmb[g];
        drb += p0 * qb0;
        dgb0 += 2.0 * p1 * qb0;
        dgb1 += 2.0 * p2 * qb0;
        dgb2 += 2.0 * p3 * qb0;
        if (mgga) dtb += 0.5 * (p1 * qmb[n + g] + p2 * qmb[2 * n + g] + p3 * qmb[3 * n + g]);
      }
      const double ra0 = rg0[0LL * n + g], ga0x = rg0[1LL * n + g], ga0y = rg0[2LL * n + g], ga0z = rg0[3LL * n + g];
      const double ta0 = mgga ? rg0[4LL * n + g] : 0.0;
      const double rb0 = rg0[5LL * n + g], gb0x = rg0[6LL * n + g], gb0y = rg0[7LL * n + g], gb0z = rg0[8LL * n + g];
      const double tb0 = mgga ? rg0[9LL * n + g] : 0.0;
      if (ra0 <= 1.0e-14) { dra = dga0 = dga1 = dga2 = dta = 0.0; }
      if (rb0 <= 1.0e-14) { drb = dgb0 = dgb1 = dgb2 = dtb = 0.0; }
      if (ra0 + rb0 <= 1.0e-14) {
        for (int a = 0; a < 5; ++a) { vva[a * static_cast<i64>(n) + g] = vvb[a * static_cast<i64>(n) + g] = 0.0; }
        return;
      }
      double hl = h;
      if (ra0 > 1.0e-14) {
        const double ara = fabs(dra);
        if (hl * ara > 0.25 * ra0) hl = 0.25 * ra0 / ara;
        if (mgga && ta0 > 1.0e-14) {
          const double ata = fabs(dta);
          if (hl * ata > 0.25 * ta0) hl = 0.25 * ta0 / ata;
        }
      }
      if (rb0 > 1.0e-14) {
        const double arb = fabs(drb);
        if (hl * arb > 0.25 * rb0) hl = 0.25 * rb0 / arb;
        if (mgga && tb0 > 1.0e-14) {
          const double atb = fabs(dtb);
          if (hl * atb > 0.25 * tb0) hl = 0.25 * tb0 / atb;
        }
      }
      if (hl <= 1.0e-15) {
        for (int a = 0; a < 5; ++a) { vva[a * static_cast<i64>(n) + g] = vvb[a * static_cast<i64>(n) + g] = 0.0; }
        return;
      }
      const double gaxp = ga0x + hl * dga0, gayp = ga0y + hl * dga1, gazp = ga0z + hl * dga2;
      const double gaxm = ga0x - hl * dga0, gaym = ga0y - hl * dga1, gazm = ga0z - hl * dga2;
      const double gbxp = gb0x + hl * dgb0, gbyp = gb0y + hl * dgb1, gbzp = gb0z + hl * dgb2;
      const double gbxm = gb0x - hl * dgb0, gbym = gb0y - hl * dgb1, gbzm = gb0z - hl * dgb2;
      const double saap = gaxp * gaxp + gayp * gayp + gazp * gazp;
      const double sbbp = gbxp * gbxp + gbyp * gbyp + gbzp * gbzp;
      const double sabp = gaxp * gbxp + gayp * gbyp + gazp * gbzp;
      const double saam = gaxm * gaxm + gaym * gaym + gazm * gazm;
      const double sbbm = gbxm * gbxm + gbym * gbym + gbzm * gbzm;
      const double sabm = gaxm * gbxm + gaym * gbym + gazm * gbzm;
      double ep, vrap, vrbp, vsaap, vsabp, vsbbp, vtap, vtbp;
      double em, vram, vrbm, vsaam, vsabm, vsbbm, vtam, vtbm;
      xc_eval_uks(xc, ra0 + hl * dra, rb0 + hl * drb, saap, sabp, sbbp, ta0 + hl * dta, tb0 + hl * dtb,
                  ep, vrap, vrbp, vsaap, vsabp, vsbbp, vtap, vtbp);
      xc_eval_uks(xc, ra0 - hl * dra, rb0 - hl * drb, saam, sabm, sbbm, ta0 - hl * dta, tb0 - hl * dtb,
                  em, vram, vrbm, vsaam, vsabm, vsbbm, vtam, vtbm);
      const double inv2h = 0.5 / hl;
      const double wg = pts[4 * g + 3];
      vva[g] = inv2h * wg * (vrap - vram);
      vvb[g] = inv2h * wg * (vrbp - vrbm);
      vva[n + g] = inv2h * wg * ((2.0 * vsaap * gaxp + vsabp * gbxp) - (2.0 * vsaam * gaxm + vsabm * gbxm));
      vva[2 * n + g] = inv2h * wg * ((2.0 * vsaap * gayp + vsabp * gbyp) - (2.0 * vsaam * gaym + vsabm * gbym));
      vva[3 * n + g] = inv2h * wg * ((2.0 * vsaap * gazp + vsabp * gbzp) - (2.0 * vsaam * gazm + vsabm * gbzm));
      vvb[n + g] = inv2h * wg * ((2.0 * vsbbp * gbxp + vsabp * gaxp) - (2.0 * vsbbm * gbxm + vsabm * gaxm));
      vvb[2 * n + g] = inv2h * wg * ((2.0 * vsbbp * gbyp + vsabp * gayp) - (2.0 * vsbbm * gbym + vsabm * gaym));
      vvb[3 * n + g] = inv2h * wg * ((2.0 * vsbbp * gbzp + vsabp * gazp) - (2.0 * vsbbm * gbzm + vsabm * gazm));
      vva[4LL * n + g] = mgga ? inv2h * 0.25 * wg * (vtap - vtam) : 0.0;
      vvb[4LL * n + g] = mgga ? inv2h * 0.25 * wg * (vtbp - vtbm) : 0.0;
    });

    auto accum_giao_spin = [&](const double* vv, double* acc, double* acc_d, double* acc_l) {
      double* ww = w;
      parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
        const i64 g = i % n, m = i / n;
        const double* pm = ph + m * ld;
        ww[i] = 0.5 * vv[g] * pm[g] + vv[n + g] * pm[n + g] + vv[2 * n + g] * pm[2 * n + g] + vv[3 * n + g] * pm[3 * n + g];
      });
      double* L = lhs;
      for (int a = 0; a < 3; ++a) {
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
          const i64 g = i % n, m = i / n;
          L[i] = pts[4 * g + a] * ww[i] + 0.5 * vv[(a + 1) * n + g] * ph[m * ld + g];
        });
        gemm(dev_, 'T', 'N', na, na, n, 1.0, phi, static_cast<int>(ld), lhs, n, 0.0, sub, na);
        if (mgga) {
          const i64 n3 = 3LL * n;
          double* ww3 = w3;
          parallel_for(dev_, n3 * na, [=] __device__(i64 i) {
            const i64 k = i % n3, m = i / n3;
            const i64 g = k % n;
            ww3[i] = pts[4 * g + a] * vv[4LL * n + g] * ph[m * ld + n + k];
          });
          gemm(dev_, 'T', 'N', na, na, static_cast<int>(n3), 1.0, phi + n, static_cast<int>(ld), w3,
               static_cast<int>(n3), 1.0, sub, na);
        }
        scatter_add(c, sub, acc + static_cast<i64>(a) * nn);
      }
      if (mgga) {
        double* qp = qphi0;
        parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
          const i64 g = i % n, m = i / n;
          qp[i] = vv[4LL * n + g] * ph[m * ld + g];
        });
        for (int b = 0; b < 3; ++b) {
          gemm(dev_, 'T', 'N', na, na, n, 1.0, phi + static_cast<i64>(b + 1) * n, static_cast<int>(ld), qp, n, 0.0, sub, na);
          scatter_add(c, sub, acc_d + static_cast<i64>(b) * nn);
        }
        double* lb = lbuf;
        for (int a = 0; a < 3; ++a) {
          const int c1 = (a + 1) % 3, c2 = (a + 2) % 3;
          parallel_for(dev_, static_cast<i64>(n) * na, [=] __device__(i64 i) {
            const i64 g = i % n, m = i / n;
            const double* pm = ph + m * ld;
            lb[i] = (pts[4 * g + c1] - R[c1]) * pm[static_cast<i64>(c2 + 1) * n + g] -
                    (pts[4 * g + c2] - R[c2]) * pm[static_cast<i64>(c1 + 1) * n + g];
          });
          gemm(dev_, 'T', 'N', na, na, n, 1.0, lb, n, qp, n, 0.0, sub, na);
          scatter_add(c, sub, acc_l + static_cast<i64>(a) * nn);
        }
      }
    };
    accum_giao_spin(pva, acc_a, acc_da, acc_la);
    accum_giao_spin(pvb, acc_b, acc_db, acc_lb);
  }

  auto finish_giao_spin = [&](const double* A, const double* AD, const double* AL, double* vout) {
    parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
      const i64 a = i / nn, mn = i % nn;
      const i64 m = mn % nao, n_i = mn / nao;
      const i64 b = (a + 1) % 3, c_ax = (a + 2) % 3;
      const double rmb = R[3 * m + b], rmc = R[3 * m + c_ax];
      const double rnb = R[3 * n_i + b], rnc = R[3 * n_i + c_ax];
      const i64 nm_idx = n_i + m * nao;
      const double db = A[b * nn + mn] + A[b * nn + nm_idx];
      const double dc = A[c_ax * nn + mn] + A[c_ax * nn + nm_idx];
      double val = 0.5 * ((rmb - rnb) * dc - (rmc - rnc) * db);
      if (mgga) {
        const double a_mn = AL[a * nn + mn] - (rnb - R[b]) * AD[c_ax * nn + mn] + (rnc - R[c_ax]) * AD[b * nn + mn];
        const double a_nm = AL[a * nn + nm_idx] - (rmb - R[b]) * AD[c_ax * nn + nm_idx] + (rmc - R[c_ax]) * AD[b * nn + nm_idx];
        val += a_mn - a_nm;
      }
      vout[i] = val;
    });
  };
  finish_giao_spin(acc_a, acc_da, acc_la, va);
  finish_giao_spin(acc_b, acc_db, acc_lb, vb);
}

}  // namespace ldft::gto
