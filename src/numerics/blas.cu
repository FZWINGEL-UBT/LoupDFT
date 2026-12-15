#include "numerics/blas.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "core/arena.hpp"
#include "core/comm.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"

namespace ldft {
namespace {

gpublasOperation_t op_of(char c) {
  if (c == 'N') return GPUBLAS_OP_N;
  if (c == 'C') return GPUBLAS_OP_C;
  if (c == 'T') return GPUBLAS_OP_T;
  LDFT_FAIL("bad matrix operation '" << c << "'");
}

// For real GEMMs (FP32 / BF16 / FP16), 'C' is equivalent to 'T'; passing OP_T avoids
// backend quirks where GemmEx rejects OP_C on real 16-bit types.
gpublasOperation_t real_op_of(char c) {
  if (c == 'N') return GPUBLAS_OP_N;
  if (c == 'T' || c == 'C') return GPUBLAS_OP_T;
  LDFT_FAIL("bad real matrix operation '" << c << "'");
}

static_assert(sizeof(gpuBf16) == 2 && sizeof(gpuFp16) == 2, "16-bit GPU float types must be 2 bytes");

// 2-term BF16 split kernel: x = hi + lo + O(2^-16 |x|), padding rows [rows, ld_dst) with zero so
// 16-byte-aligned leading dimensions stay initialized for tensor-core loads and initcheck.
// Ref: Henry, Tang & Heinecke, Proc. IEEE ARITH 2019; Ootomo & Yokota, IJHPCA 36, 517 (2022).
__global__ LDFT_HIP_BOUNDS(256) void split_bf16_kernel(const float* __restrict__ src, int rows, int cols,
                                                       int ld_src, i64 stride_src, int ld_dst, i64 n_tot,
                                                       gpuBf16* __restrict__ hi, gpuBf16* __restrict__ lo) {
  const i64 mat_elems = static_cast<i64>(ld_dst) * cols;
  const i64 step = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 q = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; q < n_tot; q += step) {
    const i64 b = q / mat_elems;
    const i64 rem = q - b * mat_elems;
    const int col = static_cast<int>(rem / ld_dst);
    const int row = static_cast<int>(rem - static_cast<i64>(col) * ld_dst);
    if (row < rows) {
      const float x = src[b * stride_src + static_cast<i64>(col) * ld_src + row];
      const gpuBf16 h = float_to_bf16(x);
      const float r = x - bf16_to_float(h);
      hi[q] = h;
      lo[q] = float_to_bf16(r);
    } else {
      const gpuBf16 z = float_to_bf16(0.0f);
      hi[q] = z;
      lo[q] = z;
    }
  }
}

// Max-scaled 2-term FP16 split kernel: scale * x = hi + 2^-11 * lo + O(2^-22 |scale * x|).
// Scaling max|scale * x| into [8192, 16384) prevents FP16 overflow (max 65504) while keeping both
// hi and 2^11 * residual in normal FP16 across 28 binary orders of magnitude (Henry et al. 2019).
__global__ LDFT_HIP_BOUNDS(256) void split_fp16_kernel(const float* __restrict__ src, int rows, int cols,
                                                       int ld_src, i64 stride_src, int ld_dst, i64 n_tot,
                                                       float scale, gpuFp16* __restrict__ hi,
                                                       gpuFp16* __restrict__ lo) {
  const i64 mat_elems = static_cast<i64>(ld_dst) * cols;
  const i64 step = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 q = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; q < n_tot; q += step) {
    const i64 b = q / mat_elems;
    const i64 rem = q - b * mat_elems;
    const int col = static_cast<int>(rem / ld_dst);
    const int row = static_cast<int>(rem - static_cast<i64>(col) * ld_dst);
    if (row < rows) {
      const float xs = src[b * stride_src + static_cast<i64>(col) * ld_src + row] * scale;
      const gpuFp16 h = float_to_fp16(xs);
      const float r = (xs - fp16_to_float(h)) * 2048.0f;
      hi[q] = h;
      lo[q] = float_to_fp16(r);
    } else {
      const gpuFp16 z = float_to_fp16(0.0f);
      hi[q] = z;
      lo[q] = z;
    }
  }
}

// Deterministic max-abs reduction on a strided batch of column-major matrices into an IEEE-754
// bit-ordered unsigned int. Comparing __float_as_uint(fabsf(x)) preserves exact order on all
// non-negative floats and propagates NaN/Inf cleanly (unlike fmaxf, which drops NaN).
__global__ LDFT_HIP_BOUNDS(256) void max_abs_u32_kernel(const float* __restrict__ src, int rows, int cols,
                                                        int ld_src, i64 stride_src, i64 n_tot,
                                                        unsigned int* __restrict__ out_u) {
  __shared__ unsigned int sh[256];
  const i64 mat_elems = static_cast<i64>(rows) * cols;
  const i64 step = static_cast<i64>(gridDim.x) * blockDim.x;
  unsigned int best = 0u;
  for (i64 q = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; q < n_tot; q += step) {
    const i64 b = q / mat_elems;
    const i64 rem = q - b * mat_elems;
    const int col = static_cast<int>(rem / rows);
    const int row = static_cast<int>(rem - static_cast<i64>(col) * rows);
    const float v = src[b * stride_src + static_cast<i64>(col) * ld_src + row];
    const unsigned int u = __float_as_uint(fabsf(v));
    if (u > best) best = u;
  }
  const int t = threadIdx.x;
  sh[t] = best;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s && sh[t + s] > sh[t]) sh[t] = sh[t + s];
    __syncthreads();
  }
  if (t == 0 && sh[0] > 0u) atomicMax(out_u, sh[0]);
}

// Unpack a strided batch of column-major c32 matrices into contiguous real/imag planes with sign_im
// (+1 for 'N'/'T', -1 for conjugate transpose 'C').
__global__ LDFT_HIP_BOUNDS(256) void deinterleave_c32_kernel(const c32* __restrict__ src, int rows, int cols,
                                                             int ld_src, i64 stride_src, i64 n_tot, float sign_im,
                                                             float* __restrict__ re, float* __restrict__ im) {
  const i64 mat_elems = static_cast<i64>(rows) * cols;
  const i64 step = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 q = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; q < n_tot; q += step) {
    const i64 b = q / mat_elems;
    const i64 rem = q - b * mat_elems;
    const int col = static_cast<int>(rem / rows);
    const int row = static_cast<int>(rem - static_cast<i64>(col) * rows);
    const c32 v = src[b * stride_src + static_cast<i64>(col) * ld_src + row];
    re[q] = v.re;
    im[q] = sign_im * v.im;
  }
}

void launch_split_bf16(const Device& dev, const float* src, int rows, int cols, int ld_src, i64 stride_src,
                       int ld_dst, int batch_n, gpuBf16* hi, gpuBf16* lo) {
  const i64 n_tot = static_cast<i64>(batch_n) * cols * ld_dst;
  if (n_tot <= 0) return;
  const unsigned nb = static_cast<unsigned>(std::min<i64>((n_tot + 255) / 256, 65535));
  split_bf16_kernel<<<nb, 256, 0, dev.stream()>>>(src, rows, cols, ld_src, stride_src, ld_dst, n_tot, hi, lo);
  LDFT_CUDA(gpuGetLastError());
}

void launch_split_fp16(const Device& dev, const float* src, int rows, int cols, int ld_src, i64 stride_src,
                       int ld_dst, int batch_n, float scale, gpuFp16* hi, gpuFp16* lo) {
  const i64 n_tot = static_cast<i64>(batch_n) * cols * ld_dst;
  if (n_tot <= 0) return;
  const unsigned nb = static_cast<unsigned>(std::min<i64>((n_tot + 255) / 256, 65535));
  split_fp16_kernel<<<nb, 256, 0, dev.stream()>>>(src, rows, cols, ld_src, stride_src, ld_dst, n_tot, scale, hi, lo);
  LDFT_CUDA(gpuGetLastError());
}

void launch_max_abs_u32(const Device& dev, const float* src, int rows, int cols, int ld_src, i64 stride_src,
                        int batch_n, unsigned int* out_u) {
  const i64 n_tot = static_cast<i64>(batch_n) * cols * rows;
  if (n_tot <= 0) return;
  const unsigned nb = static_cast<unsigned>(std::min<i64>((n_tot + 255) / 256, 256));
  max_abs_u32_kernel<<<nb, 256, 0, dev.stream()>>>(src, rows, cols, ld_src, stride_src, n_tot, out_u);
  LDFT_CUDA(gpuGetLastError());
}

void launch_deinterleave_c32(const Device& dev, const c32* src, int rows, int cols, int ld_src, i64 stride_src,
                             int batch_n, float sign_im, float* re, float* im) {
  const i64 n_tot = static_cast<i64>(batch_n) * cols * rows;
  if (n_tot <= 0) return;
  const unsigned nb = static_cast<unsigned>(std::min<i64>((n_tot + 255) / 256, 65535));
  deinterleave_c32_kernel<<<nb, 256, 0, dev.stream()>>>(src, rows, cols, ld_src, stride_src, n_tot, sign_im, re, im);
  LDFT_CUDA(gpuGetLastError());
}

bool arena_has_room(const Arena& ar, double bytes_need) {
  if (ar.capacity() <= ar.used()) return false;
  return bytes_need <= static_cast<double>(ar.capacity() - ar.used());
}

#if !defined(LDFT_HIP)
// Only the tall products in the early wavefunction predictor. Leave
// small projected matrices and all double-precision products unchanged.
template <class T>
bool predict_product(const Device& dev, char op_a, char op_b, int m, int n, int k, T alpha, const T* a, int lda,
                     i64 stride_a, const T* b, int ldb, i64 stride_b, T beta, T* c, int ldc, i64 stride_c, int batch) {
  if (!dev.predictor() || m < 64 || n < 64 || k < 64 || (m < 2048 && k < 2048)) return false;
  const auto type = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_C_32F;
  LDFT_LIB("cuBLAS", cublasGemmStridedBatchedEx(dev.blas(), op_of(op_a), op_of(op_b), m, n, k, &alpha, a, type,
                                                 lda, stride_a, b, type, ldb, stride_b, &beta, c, type, ldc,
                                                 stride_c, batch, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
  return true;
}
#endif

}  // namespace

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c64 alpha, const c64* a, int lda,
                  i64 stride_a, const c64* b, int ldb, i64 stride_b, c64 beta, c64* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  // The fixed-point emulation is chosen per product, not per batch (its fixed cost is paid by every
  // member), and only this call runs in that mode.
  const bool emulated = dev.begin_gemm(4.0 * m * n * k);
  LDFT_LIB("cuBLAS", gpublasZgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k,
                                               reinterpret_cast<const gpuDoubleComplex*>(&alpha),
                                               reinterpret_cast<const gpuDoubleComplex*>(a), lda, stride_a,
                                               reinterpret_cast<const gpuDoubleComplex*>(b), ldb, stride_b,
                                               reinterpret_cast<const gpuDoubleComplex*>(&beta),
                                               reinterpret_cast<gpuDoubleComplex*>(c), ldc, stride_c, batch));
  if (emulated) dev.end_gemm();
}

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c32 alpha, const c32* a, int lda,
                  i64 stride_a, const c32* b, int ldb, i64 stride_b, c32 beta, c32* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
#if !defined(LDFT_HIP)
  if (predict_product(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch))
    return;
#endif
  LDFT_LIB("cuBLAS", gpublasCgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k,
                                               reinterpret_cast<const gpuFloatComplex*>(&alpha),
                                               reinterpret_cast<const gpuFloatComplex*>(a), lda, stride_a,
                                               reinterpret_cast<const gpuFloatComplex*>(b), ldb, stride_b,
                                               reinterpret_cast<const gpuFloatComplex*>(&beta),
                                               reinterpret_cast<gpuFloatComplex*>(c), ldc, stride_c, batch));
}

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a,
                  int lda, i64 stride_a, const double* b, int ldb, i64 stride_b, double beta, double* c, int ldc,
                  i64 stride_c, int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  const bool emulated = dev.begin_gemm(static_cast<double>(m) * n * k);
  LDFT_LIB("cuBLAS", gpublasDgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k, &alpha, a, lda,
                                               stride_a, b, ldb, stride_b, &beta, c, ldc, stride_c, batch));
  if (emulated) dev.end_gemm();
}

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, float alpha, const float* a, int lda,
                  i64 stride_a, const float* b, int ldb, i64 stride_b, float beta, float* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
#if !defined(LDFT_HIP)
  if (predict_product(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch))
    return;
#endif
  LDFT_LIB("cuBLAS", gpublasSgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k, &alpha, a, lda,
                                               stride_a, b, ldb, stride_b, &beta, c, ldc, stride_c, batch));
}

void trsm_real(const Device& dev, char side, char uplo, char transa, char diag, int m, int n, double alpha,
               const double* a, int lda, double* b, int ldb) {
  if (m <= 0 || n <= 0) return;
  LDFT_REQUIRE(side == 'L' || side == 'R', "trsm_real: bad side '" << side << "'");
  LDFT_REQUIRE(uplo == 'U' || uplo == 'L', "trsm_real: bad uplo '" << uplo << "'");
  LDFT_REQUIRE(diag == 'N' || diag == 'U', "trsm_real: bad diag '" << diag << "'");
  const auto sd = (side == 'L') ? GPUBLAS_SIDE_LEFT : GPUBLAS_SIDE_RIGHT;
  const auto ul = (uplo == 'U') ? GPUBLAS_FILL_MODE_UPPER : GPUBLAS_FILL_MODE_LOWER;
  const auto dg = (diag == 'N') ? GPUBLAS_DIAG_NON_UNIT : GPUBLAS_DIAG_UNIT;
  LDFT_LIB("cuBLAS", gpublasDtrsm(dev.blas(), sd, ul, real_op_of(transa), dg, m, n, &alpha, a, lda, b, ldb));
}

void trsm_f32(const Device& dev, char side, char uplo, char transa, char diag, int m, int n, float alpha,
              const float* a, int lda, float* b, int ldb) {
  if (m <= 0 || n <= 0) return;
  LDFT_REQUIRE(side == 'L' || side == 'R', "trsm_f32: bad side '" << side << "'");
  LDFT_REQUIRE(uplo == 'U' || uplo == 'L', "trsm_f32: bad uplo '" << uplo << "'");
  LDFT_REQUIRE(diag == 'N' || diag == 'U', "trsm_f32: bad diag '" << diag << "'");
  const auto sd = (side == 'L') ? GPUBLAS_SIDE_LEFT : GPUBLAS_SIDE_RIGHT;
  const auto ul = (uplo == 'U') ? GPUBLAS_FILL_MODE_UPPER : GPUBLAS_FILL_MODE_LOWER;
  const auto dg = (diag == 'N') ? GPUBLAS_DIAG_NON_UNIT : GPUBLAS_DIAG_UNIT;
  LDFT_LIB("cuBLAS", gpublasStrsm(dev.blas(), sd, ul, real_op_of(transa), dg, m, n, &alpha, a, lda, b, ldb));
}

void syrk_f32(const Device& dev, char uplo, char op, int n, int k, float alpha, const float* a, int lda, float beta,
              float* c, int ldc) {
  if (n <= 0) return;
  LDFT_REQUIRE(uplo == 'U' || uplo == 'L', "syrk_f32: bad uplo '" << uplo << "'");
  const auto ul = (uplo == 'U') ? GPUBLAS_FILL_MODE_UPPER : GPUBLAS_FILL_MODE_LOWER;
  LDFT_LIB("cuBLAS", gpublasSsyrk(dev.blas(), ul, real_op_of(op), n, k, &alpha, a, lda, &beta, c, ldc));
}

void gemm_product32(const Device& dev, char op_b, int m, int n, int k, const float* a, int lda, const float* b,
                    int ldb, float* c, int ldc, bool tf32) {
#if LDFT_HAS_TF32
  if (tf32 && dev.compute_capability() >= 80) {
    const float one = 1.0f, zero = 0.0f;
    LDFT_LIB("cuBLAS", gpublasGemmEx(dev.blas(), GPUBLAS_OP_N, op_of(op_b), m, n, k, &one, a, GPU_R_32F, lda, b,
                                     GPU_R_32F, ldb, &zero, c, GPU_R_32F, ldc, GPUBLAS_COMPUTE_32F_FAST_TF32,
                                     GPUBLAS_GEMM_DEFAULT));
    return;
  }
#endif
  gemm_batched(dev, 'N', op_b, m, n, k, 1.0f, a, lda, 0, b, ldb, 0, 0.0f, c, ldc, 0, 1);
}

TcMode default_corr_tc_mode(const Device& dev) {
  if (const char* env = std::getenv("LOUPDFT_TC_MODE"); env && *env) {
    std::string s(env);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "simt" || s == "fp32" || s == "none") return TcMode::Simt;
    if (s == "1" || s == "tf32") return TcMode::Tf32;
    if (s == "2" || s == "bf16x2" || s == "bf16" || s == "splitbf16" || s == "split_bf16") return TcMode::SplitBf16;
    if (s == "3" || s == "fp16x2" || s == "fp16" || s == "splitfp16" || s == "split_fp16") return TcMode::SplitFp16;
    LDFT_FAIL("unknown LOUPDFT_TC_MODE='" << env << "' (expected simt/0, tf32/1, bf16x2/2, or fp16x2/3)");
  }
#if defined(LDFT_HIP)
  (void)dev;
  return TcMode::SplitBf16;
#else
  // Datacenter NVIDIA GPUs (A100 sm_80, H100 sm_90, B200 sm_100) provide 8x-16x BF16_ACC_FP32
  // throughput over FP32 SIMT, making 3x-GEMM SplitBf16 a 3x-5x net win at ~15-bit mantissa.
  // Consumer/workstation GPUs (sm_86, sm_89 Ada, sm_120) cap BF16_ACC_FP32 at 2x FP32 SIMT, so
  // 3x BF16 GEMMs + split kernels are measured 15-21% slower and lower precision than 1x FP32 SIMT.
  const int cc = dev.compute_capability();
  return (cc == 80 || cc == 90 || cc == 100) ? TcMode::SplitBf16 : TcMode::Simt;
#endif
}

void gemm_batched_tc(Device& dev, TcMode mode, char op_a, char op_b, int m, int n, int k, float alpha,
                     const float* a, int lda, i64 stride_a, const float* b, int ldb, i64 stride_b,
                     float beta, float* c, int ldc, i64 stride_c, int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  if (k == 0 || alpha == 0.0f || mode == TcMode::Simt) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  const gpublasOperation_t ga = real_op_of(op_a);
  const gpublasOperation_t gb = real_op_of(op_b);
  const double work = static_cast<double>(m) * n * k * batch;

  // CUDA Graph capture prohibits host-sync downloads needed by SplitFp16's dynamic max scaling;
  // downgrade cleanly to zero-sync SplitBf16.
  if (mode == TcMode::SplitFp16 && dev.capturing()) mode = TcMode::SplitBf16;

  if (mode == TcMode::Tf32) {
#if LDFT_HAS_TF32
    if (dev.compute_capability() >= 80 && work >= 16384.0) {
      LDFT_LIB("cuBLAS", gpublasGemmStridedBatchedEx(
                             dev.blas(), ga, gb, m, n, k, &alpha, a, GPU_R_32F, lda, stride_a, b, GPU_R_32F, ldb,
                             stride_b, &beta, c, GPU_R_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F_FAST_TF32,
                             GPUBLAS_GEMM_DEFAULT));
      return;
    }
#endif
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }

  // SplitBf16 and SplitFp16: 2-term split into 3 tensor-core GEMMs with FP32 accumulation.
  // Require enough work to amortize split + 3 launches, and fall back to Simt (higher accuracy)
  // rather than silently degrading precision if arena room or hardware support is missing.
  constexpr double kSplitMinWork = 1048576.0;  // 2^20 FMAs
  if (work < kSplitMinWork || m < 16 || n < 16 || k < 16) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
#if !defined(LDFT_HIP)
  const int min_cc = (mode == TcMode::SplitBf16) ? 80 : 70;
  if (dev.compute_capability() < min_cc) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
#endif

  const int rows_a = (op_a == 'N') ? m : k;
  const int cols_a = (op_a == 'N') ? k : m;
  const int rows_b = (op_b == 'N') ? k : n;
  const int cols_b = (op_b == 'N') ? n : k;
  // Pad leading dimensions to multiples of 8 (16 bytes for 16-bit elements) for aligned TC loads.
  const int lda_p = (rows_a + 7) / 8 * 8;
  const int ldb_p = (rows_b + 7) / 8 * 8;
  const int batch_a = (batch > 1 && stride_a != 0) ? batch : 1;
  const int batch_b = (batch > 1 && stride_b != 0) ? batch : 1;
  const i64 st_a_p = (batch_a > 1) ? static_cast<i64>(lda_p) * cols_a : 0;
  const i64 st_b_p = (batch_b > 1) ? static_cast<i64>(ldb_p) * cols_b : 0;
  const i64 n_a = static_cast<i64>(batch_a) * lda_p * cols_a;
  const i64 n_b = static_cast<i64>(batch_b) * ldb_p * cols_b;

  Arena& ar = dev.arena();
  const double bytes_need =
      2.0 * (static_cast<double>(n_a) + static_cast<double>(n_b)) * sizeof(gpuBf16) + 2048.0;
  if (!arena_has_room(ar, bytes_need)) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }

  ArenaScope scope(ar);
  const float one = 1.0f;

  if (mode == TcMode::SplitBf16) {
    // A = A_hi + A_lo, B = B_hi + B_lo in BF16 (full FP32 exponent range -> zero overflow):
    //   C = alpha * (A_hi*B_hi + A_hi*B_lo + A_lo*B_hi) + beta * C  (~15-bit mantissa).
    gpuBf16* a_hi = ar.alloc<gpuBf16>(n_a);
    gpuBf16* a_lo = ar.alloc<gpuBf16>(n_a);
    gpuBf16* b_hi = ar.alloc<gpuBf16>(n_b);
    gpuBf16* b_lo = ar.alloc<gpuBf16>(n_b);
    launch_split_bf16(dev, a, rows_a, cols_a, lda, stride_a, lda_p, batch_a, a_hi, a_lo);
    launch_split_bf16(dev, b, rows_b, cols_b, ldb, stride_b, ldb_p, batch_b, b_hi, b_lo);

    const gpublasStatus_t st0 = gpublasGemmStridedBatchedEx(
        dev.blas(), ga, gb, m, n, k, &alpha, a_hi, GPU_R_16BF, lda_p, st_a_p, b_hi, GPU_R_16BF, ldb_p, st_b_p,
        &beta, c, GPU_R_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F, GPUBLAS_GEMM_DEFAULT);
    if (st0 == GPUBLAS_STATUS_NOT_SUPPORTED) {
      gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
      return;
    }
    LDFT_REQUIRE(st0 == GPUBLAS_STATUS_SUCCESS, "split-bf16 GEMM 1 failed with status " << static_cast<int>(st0));
    LDFT_LIB("cuBLAS", gpublasGemmStridedBatchedEx(
                           dev.blas(), ga, gb, m, n, k, &alpha, a_hi, GPU_R_16BF, lda_p, st_a_p, b_lo, GPU_R_16BF,
                           ldb_p, st_b_p, &one, c, GPU_R_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F,
                           GPUBLAS_GEMM_DEFAULT));
    LDFT_LIB("cuBLAS", gpublasGemmStridedBatchedEx(
                           dev.blas(), ga, gb, m, n, k, &alpha, a_lo, GPU_R_16BF, lda_p, st_a_p, b_hi, GPU_R_16BF,
                           ldb_p, st_b_p, &one, c, GPU_R_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F,
                           GPUBLAS_GEMM_DEFAULT));
    return;
  }

  // TcMode::SplitFp16: dynamic power-of-two max scaling + 2^11-shifted FP16 residual (~21-bit mantissa).
  unsigned int* d_umax = ar.alloc<unsigned int>(2);
  dev.zero(d_umax, 2 * sizeof(unsigned int));
  launch_max_abs_u32(dev, a, rows_a, cols_a, lda, stride_a, batch_a, d_umax);
  launch_max_abs_u32(dev, b, rows_b, cols_b, ldb, stride_b, batch_b, d_umax + 1);
  unsigned int h_umax[2] = {0u, 0u};
  dev.download(h_umax, d_umax, 2 * sizeof(unsigned int));
  float max_a = 0.0f, max_b = 0.0f;
  std::memcpy(&max_a, &h_umax[0], sizeof(float));
  std::memcpy(&max_b, &h_umax[1], sizeof(float));
  if (!std::isfinite(max_a) || !std::isfinite(max_b) || max_a == 0.0f || max_b == 0.0f) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  int ea = 0, eb = 0;
  std::frexp(max_a, &ea);
  std::frexp(max_b, &eb);
  const int pa = 14 - ea;  // maps max|A| into [8192, 16384), 4x below FP16 max (65504)
  const int pb = 14 - eb;
  if (pa < -120 || pa > 120 || pb < -120 || pb > 120) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  const float scale_a = std::ldexp(1.0f, pa);
  const float scale_b = std::ldexp(1.0f, pb);
  const float alpha0 = static_cast<float>(static_cast<double>(alpha) * std::ldexp(1.0, -(pa + pb)));
  const float alpha1 = static_cast<float>(static_cast<double>(alpha) * std::ldexp(1.0, -(pa + pb + 11)));
  if (!std::isfinite(alpha0) || !std::isfinite(alpha1) || alpha0 == 0.0f || alpha1 == 0.0f) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }

  gpuFp16* a_hi = ar.alloc<gpuFp16>(n_a);
  gpuFp16* a_lo = ar.alloc<gpuFp16>(n_a);
  gpuFp16* b_hi = ar.alloc<gpuFp16>(n_b);
  gpuFp16* b_lo = ar.alloc<gpuFp16>(n_b);
  launch_split_fp16(dev, a, rows_a, cols_a, lda, stride_a, lda_p, batch_a, scale_a, a_hi, a_lo);
  launch_split_fp16(dev, b, rows_b, cols_b, ldb, stride_b, ldb_p, batch_b, scale_b, b_hi, b_lo);

  const gpublasStatus_t st0 = gpublasGemmStridedBatchedEx(
      dev.blas(), ga, gb, m, n, k, &alpha0, a_hi, GPU_R_16F, lda_p, st_a_p, b_hi, GPU_R_16F, ldb_p, st_b_p,
      &beta, c, GPU_R_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F, GPUBLAS_GEMM_DEFAULT);
  if (st0 == GPUBLAS_STATUS_NOT_SUPPORTED) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  LDFT_REQUIRE(st0 == GPUBLAS_STATUS_SUCCESS, "split-fp16 GEMM 1 failed with status " << static_cast<int>(st0));
  LDFT_LIB("cuBLAS", gpublasGemmStridedBatchedEx(
                         dev.blas(), ga, gb, m, n, k, &alpha1, a_hi, GPU_R_16F, lda_p, st_a_p, b_lo, GPU_R_16F,
                         ldb_p, st_b_p, &one, c, GPU_R_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F,
                         GPUBLAS_GEMM_DEFAULT));
  LDFT_LIB("cuBLAS", gpublasGemmStridedBatchedEx(
                         dev.blas(), ga, gb, m, n, k, &alpha1, a_lo, GPU_R_16F, lda_p, st_a_p, b_hi, GPU_R_16F,
                         ldb_p, st_b_p, &one, c, GPU_R_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F,
                         GPUBLAS_GEMM_DEFAULT));
}

void gemm_batched_c32_tc(Device& dev, TcMode mode, char op_a, char op_b, int m, int n, int k, c32 alpha,
                         const c32* a, int lda, i64 stride_a, const c32* b, int ldb, i64 stride_b,
                         c32 beta, c32* c, int ldc, i64 stride_c, int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  if (k == 0 || (alpha.re == 0.0f && alpha.im == 0.0f) || mode == TcMode::Simt) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  const gpublasOperation_t ga = op_of(op_a);
  const gpublasOperation_t gb = op_of(op_b);
  (void)ga;
  (void)gb;
  const double work = static_cast<double>(m) * n * k * batch;

  // Native single-kernel TF32 complex GEMM on CUDA sm_80+: zero 3M deinterleave or scratch overhead.
  if (mode == TcMode::Tf32) {
#if LDFT_HAS_TF32
    if (dev.compute_capability() >= 80 && work >= 16384.0) {
      LDFT_LIB("cuBLAS", gpublasGemmStridedBatchedEx(
                             dev.blas(), ga, gb, m, n, k, &alpha, a, GPU_C_32F, lda, stride_a, b, GPU_C_32F, ldb,
                             stride_b, &beta, c, GPU_C_32F, ldc, stride_c, batch, GPUBLAS_COMPUTE_32F_FAST_TF32,
                             GPUBLAS_GEMM_DEFAULT));
      return;
    }
#endif
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }

  constexpr double k3mMinWork = 524288.0;  // 2^19 complex FMAs
  if (work < k3mMinWork || m < 16 || n < 16 || k < 16) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }

  // op_a(A) = rop_a(Re(A)) + i * rop_a(s_a * Im(A)), with s_a = -1 for 'C' and +1 for 'N'/'T'.
  // Identically for B. This covers all 9 (op_a, op_b) in {'N','T','C'}^2 exactly with 3 real GEMMs:
  //   P1 = op(Ar)*op(Br), P2 = op(Ai)*op(Bi), P3 = op(Ar + Ai)*op(Br + Bi),
  //   Re(P) = P1 - P2,  Im(P) = P3 - P1 - P2  (Van Zee & Smith, ACM TOMS 44, Art. 7 (2017)).
  const char rop_a = (op_a == 'N') ? 'N' : 'T';
  const char rop_b = (op_b == 'N') ? 'N' : 'T';
  const float sign_a = (op_a == 'C') ? -1.0f : 1.0f;
  const float sign_b = (op_b == 'C') ? -1.0f : 1.0f;

  const int rows_a = (op_a == 'N') ? m : k;
  const int cols_a = (op_a == 'N') ? k : m;
  const int rows_b = (op_b == 'N') ? k : n;
  const int cols_b = (op_b == 'N') ? n : k;
  const int batch_a = (batch > 1 && stride_a != 0) ? batch : 1;
  const int batch_b = (batch > 1 && stride_b != 0) ? batch : 1;
  const i64 n_a = static_cast<i64>(batch_a) * rows_a * cols_a;
  const i64 n_b = static_cast<i64>(batch_b) * rows_b * cols_b;
  const i64 mat_c = static_cast<i64>(m) * n;
  const i64 n_c = static_cast<i64>(batch) * mat_c;

  // Reserve room for the 6 real 3M planes plus any nested SplitBf16/SplitFp16 scratch.
  double bytes_need = 2.0 * (static_cast<double>(n_a) + static_cast<double>(n_b) + static_cast<double>(n_c)) *
                          sizeof(float) +
                      3072.0;
  if (mode == TcMode::SplitBf16 || mode == TcMode::SplitFp16) {
    const i64 lda_p = (rows_a + 7) / 8 * 8;
    const i64 ldb_p = (rows_b + 7) / 8 * 8;
    bytes_need +=
        2.0 * (static_cast<double>(batch_a) * lda_p * cols_a + static_cast<double>(batch_b) * ldb_p * cols_b) *
            sizeof(gpuBf16) +
        2048.0;
  }
  Arena& ar = dev.arena();
  if (!arena_has_room(ar, bytes_need)) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }

  ArenaScope scope(ar);
  float* ar_buf = ar.alloc<float>(n_a);
  float* ai_buf = ar.alloc<float>(n_a);
  float* br_buf = ar.alloc<float>(n_b);
  float* bi_buf = ar.alloc<float>(n_b);
  float* pr_buf = ar.alloc<float>(n_c);
  float* pi_buf = ar.alloc<float>(n_c);

  launch_deinterleave_c32(dev, a, rows_a, cols_a, lda, stride_a, batch_a, sign_a, ar_buf, ai_buf);
  launch_deinterleave_c32(dev, b, rows_b, cols_b, ldb, stride_b, batch_b, sign_b, br_buf, bi_buf);

  const i64 st_a = (batch_a > 1) ? static_cast<i64>(rows_a) * cols_a : 0;
  const i64 st_b = (batch_b > 1) ? static_cast<i64>(rows_b) * cols_b : 0;
  const i64 st_c = (batch > 1) ? mat_c : 0;

  // 1) Pi = P1 = op(Ar)*op(Br), 2) Pr = P2 = op(Ai)*op(Bi)
  gemm_batched_tc(dev, mode, rop_a, rop_b, m, n, k, 1.0f, ar_buf, rows_a, st_a, br_buf, rows_b, st_b, 0.0f, pi_buf, m,
                  st_c, batch);
  gemm_batched_tc(dev, mode, rop_a, rop_b, m, n, k, 1.0f, ai_buf, rows_a, st_a, bi_buf, rows_b, st_b, 0.0f, pr_buf, m,
                  st_c, batch);

  // 3) Pr <- P1 - P2 = Re(P); Pi <- -(P1 + P2); Ar <- Ar + Ai; Br <- Br + Bi
  parallel_for(dev, n_c, [=] __device__(i64 q) {
    const float p1 = pi_buf[q];
    const float p2 = pr_buf[q];
    pr_buf[q] = p1 - p2;
    pi_buf[q] = -(p1 + p2);
  });
  parallel_for(dev, n_a, [=] __device__(i64 q) { ar_buf[q] += ai_buf[q]; });
  parallel_for(dev, n_b, [=] __device__(i64 q) { br_buf[q] += bi_buf[q]; });

  // 4) Pi <- P3 + (-(P1 + P2)) = Im(P)
  gemm_batched_tc(dev, mode, rop_a, rop_b, m, n, k, 1.0f, ar_buf, rows_a, st_a, br_buf, rows_b, st_b, 1.0f, pi_buf, m,
                  st_c, batch);

  // 5) C = alpha * (Pr + i Pi) + beta * C (avoiding reading C when beta == 0)
  const bool has_beta = (beta.re != 0.0f || beta.im != 0.0f);
  const i64 mm = m, ldcc = ldc;
  parallel_for(dev, n_c, [=] __device__(i64 q) {
    const i64 b_idx = q / mat_c;
    const i64 rem = q - b_idx * mat_c;
    const i64 col = rem / mm;
    const i64 row = rem - col * mm;
    const c32 p{pr_buf[q], pi_buf[q]};
    c32 out = alpha * p;
    c32* dst = c + b_idx * stride_c + col * ldcc + row;
    if (has_beta) out += beta * (*dst);
    *dst = out;
  });
}

namespace {

// Rotation communication scales with m*n whereas work scales with m*n*k.
// Also used by the projection so that small problems keep their Gram split.
bool split_columns(Device& dev, Comm& group, int m, int n, int k, int batch) {
  return m == dev.row_split_rows() && n >= group.size() && k > 0 &&
         (dev.row_split_min() == 0 || (k >= 256 && static_cast<double>(m) * n * k * batch >= dev.row_split_min()));
}

struct Columns {
  int n, ranks, first, width;

  Columns(int n, const Comm* group) : n(n), ranks(group ? group->size() : 1) {
    const int rank = group ? group->rank() : 0;
    first = start(rank);
    width = start(rank + 1) - first;
  }
  int start(int q) const { return static_cast<int>(i64(n) * q / ranks); }

  std::vector<Comm::Segment> segments(int batch, std::size_t column_bytes, std::size_t batch_bytes) const {
    std::vector<Comm::Segment> seg;
    seg.reserve(static_cast<std::size_t>(batch) * ranks);
    for (int bt = 0; bt < batch; ++bt)
      for (int q = 0; q < ranks; ++q) {
        const int j = start(q);
        seg.push_back({bt * batch_bytes + j * column_bytes, (start(q + 1) - j) * column_bytes, q});
      }
    return seg;
  }
};

// Both images read the same coefficient panel. In the real half-sphere
// representation pack just the owned columns once, not once per image.
template <class R>
void rotate_columns(Device& dev, bool real, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                    int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
                    i64 stride_c, int batch, const Cplx<R>* ha, Cplx<R>* hc, Comm* split = nullptr, bool partial = false,
                    bool local_image = false) {
  const Columns cols(n, split);
  const int first = cols.first, width = cols.width;
  const Cplx<R>* panel = op_b == 'N' ? b + i64(first) * ldb : b + first;
  const i64 st = i64(k) * width;
  ArenaScope scope(dev.arena());
  R* t = nullptr;
  if (real) {
    LDFT_REQUIRE(op_b == 'N' && alpha.im == 0 && beta.im == 0, "wave_gemm: invalid real rotation");
    t = dev.arena().alloc<R>(batch * st);
    parallel_for(dev, batch * st, [=] __device__(i64 i) {
      const i64 bt = i / st, e = i % st;
      t[i] = panel[bt * stride_b + (e / k) * ldb + e % k].re;
    });
  }
  auto product = [&](const Cplx<R>* in, Cplx<R>* out) {
    out += i64(first) * ldc;
    if (real)
      gemm_batched(dev, 'N', 'N', 2 * m, width, k, alpha.re, reinterpret_cast<const R*>(in), 2 * lda, 2 * stride_a,
                   t, k, st, beta.re, reinterpret_cast<R*>(out), 2 * ldc, 2 * stride_c, batch);
    else
      gemm_batched(dev, 'N', op_b, m, width, k, alpha, in, lda, stride_a, panel, ldb, stride_b, beta, out, ldc,
                   stride_c, batch);
  };
  product(a, c);
  if (!split || partial) {
    if (ha) product(ha, hc);
    return;
  }
  const auto seg = cols.segments(batch, ldc * sizeof(Cplx<R>), stride_c * sizeof(Cplx<R>));
  if (ha) {
    ScopedTimer timer(dev, "wave_gemm: paired gather");
    split->allgather_device(c, seg, [&] { product(ha, hc); });
    if (!local_image) split->allgather_device(hc, seg);
  } else {
    split->allgather_device(c, seg);
  }
}

template <class R>
void wave_gemm_impl(Device& dev, bool real, char op_a, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                    int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
                    i64 stride_c, int batch, Comm* rs, int next_k, const Cplx<R>* ha = nullptr, Cplx<R>* hc = nullptr,
                    bool local_image = false) {
  // several GPUs on the same wavefunctions (Device::set_row_split):
  //  - Gram products A^H B ('C', 'N', k == npw_pad): this rank's plane-wave rows, summed over the group;
  //  - rotations A op(B) ('N', m == npw_pad): this rank's output columns [j0, j1) computed in place
  //    (contiguous in column-major layout, zero extra scratch or unpack) and allgathered.
  if (m == 0 || n == 0 || batch == 0) return;
  if (rs) {
    if (op_a == 'C' && op_b == 'N' && k == dev.row_split_rows() && k > 0 &&
        static_cast<double>(m) * n * k * batch >= dev.row_split_min()) {
      const int g = rs->size(), r = rs->rank();
      ScopedTimer timer(dev, "wave_gemm: split gram");
      const int k0 = static_cast<int>(static_cast<long long>(k) * r / g);
      const int k1 = static_cast<int>(static_cast<long long>(k) * (r + 1) / g);
      const i64 st = static_cast<i64>(m) * n;
      ArenaScope scope(dev.arena());
      if (real) {
        LDFT_REQUIRE(alpha.im == 0 && beta.im == 0, "wave_gemm: real blocks take real factors");
        R* tr = dev.arena().alloc<R>(static_cast<i64>(batch) * st);
        gemm_batched(dev, 'T', 'N', m, n, 2 * (k1 - k0), R(1), reinterpret_cast<const R*>(a + k0), 2 * lda,
                     2 * stride_a, reinterpret_cast<const R*>(b + k0), 2 * ldb, 2 * stride_b, R(0), tr, m, st, batch);
        rs->allreduce_device(tr, static_cast<i64>(batch) * st);
        const R al = alpha.re, be = beta.re;
        parallel_for(dev, static_cast<i64>(batch) * st, [=] __device__(i64 i) {
          const i64 bt = i / st, e = i % st;
          Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
          out = Cplx<R>{al * tr[i] + (be != 0 ? be * out.re : R(0)), R(0)};
        });
        return;
      }
      Cplx<R>* t = dev.arena().alloc<Cplx<R>>(static_cast<i64>(batch) * st);
      gemm_batched(dev, op_a, op_b, m, n, k1 - k0, alpha, a + k0, lda, stride_a, b + k0, ldb, stride_b,
                   Cplx<R>{R(0), R(0)}, t, m, st, batch);
      rs->allreduce_device(reinterpret_cast<R*>(t), 2 * static_cast<i64>(batch) * st);
      const bool keep = beta.re != 0 || beta.im != 0;
      parallel_for(dev, static_cast<i64>(batch) * st, [=] __device__(i64 i) {
        const i64 bt = i / st, e = i % st;
        Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
        out = keep ? t[i] + beta * out : t[i];
      });
      return;
    }
    if (op_a == 'N' && ldc == m && split_columns(dev, *rs, m, n, k, batch) &&
        (batch == 1 || stride_c >= static_cast<i64>(n) * ldc)) {
      // The next summand reads exactly these columns of C if it too splits. A narrower search
      // block can fall below either threshold; then every rank needs the whole intermediate.
      const bool partial = split_columns(dev, *rs, m, n, next_k, batch);
      ScopedTimer timer(dev, partial ? "wave_gemm: split rotate partial" : "wave_gemm: split rotate");
      return rotate_columns(dev, real, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                            stride_c, batch, ha, hc, rs, partial, local_image);
    }
  }
  if (op_a == 'N' && (real || ha))
    return rotate_columns(dev, real, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                          stride_c, batch, ha, hc);
  if (!real) {
    gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
    return;
  }
  LDFT_REQUIRE(alpha.im == 0 && beta.im == 0, "wave_gemm: real blocks take real factors");
  LDFT_REQUIRE(op_b == 'N' && op_a == 'C', "wave_gemm: shape not supported");
  ArenaScope scope(dev.arena());
  // t = A^T B over 2 k reals; c = alpha t + beta c with zero imaginary parts
  const i64 st = i64(m) * n;
  R* t = dev.arena().alloc<R>(batch * st);
  gemm_batched(dev, 'T', 'N', m, n, 2 * k, R(1), reinterpret_cast<const R*>(a), 2 * lda, 2 * stride_a,
               reinterpret_cast<const R*>(b), 2 * ldb, 2 * stride_b, R(0), t, m, st, batch);
  const R al = alpha.re, be = beta.re;
  parallel_for(dev, batch * st, [=] __device__(i64 i) {
    const i64 bt = i / st, e = i % st;
    Cplx<R>& out = c[bt * stride_c + (e / m) * ldc + e % m];
    out = Cplx<R>{al * t[i] + (be != 0 ? be * out.re : R(0)), R(0)};
  });
}

}  // namespace

// As for the independent magnetic fields, pack the projected panels
// together. Write GEMM results directly into one reduction buffer.
template <class R>
void wave_grams(Device& dev, bool real, int npw, int batch, const WaveGram<R>* jobs, int count) {
  using C = Cplx<R>;
  Comm* team = dev.row_split();
  auto serial = [&] {
    for (int j = 0; j < count; ++j) {
      const auto& p = jobs[j];
      wave_gemm(dev, real, 'C', 'N', p.m, p.n, npw, C{1, 0}, p.a, npw, i64(npw) * p.m,
                p.b, npw, i64(npw) * p.n, C{0, 0}, p.c, p.ldc, p.stride, batch);
    }
  };
  if (!team || count < 2 || npw != dev.row_split_rows()) return serial();
  const int components = real ? 1 : 2;
  i64 total = 0;
  for (int j = 0; j < count; ++j) {
    const i64 elements = i64(jobs[j].m) * jobs[j].n * batch;
    if (!elements || double(elements) * npw < dev.row_split_min()) return serial();
    total += elements * components;
  }
  auto& ar = dev.arena();
  if (team->any(ar.capacity() - ar.used() < total * sizeof(R) + 256)) return serial();
  ScopedTimer timer(dev, "wave_gemm: grouped Gram sum");
  ArenaScope scope(ar);
  R* scratch = ar.alloc<R>(total);
  const int rank = team->rank(), size = team->size();
  const int first = i64(npw) * rank / size, rows = i64(npw) * (rank + 1) / size - first;
  R* dst = scratch;
  for (int j = 0; j < count; ++j) {
    const auto& p = jobs[j];
    const i64 sa = i64(npw) * p.m, sb = i64(npw) * p.n, sc = i64(p.m) * p.n;
    if (real)
      gemm_batched(dev, 'T', 'N', p.m, p.n, 2 * rows, R(1), reinterpret_cast<const R*>(p.a + first), 2 * npw,
                   2 * sa, reinterpret_cast<const R*>(p.b + first), 2 * npw, 2 * sb, R(0), dst, p.m, sc, batch);
    else
      gemm_batched(dev, 'C', 'N', p.m, p.n, rows, C{1, 0}, p.a + first, npw, sa, p.b + first, npw, sb,
                   C{0, 0}, reinterpret_cast<C*>(dst), p.m, sc, batch);
    dst += sc * batch * components;
  }
  team->allreduce_device(scratch, total);
  const R* src = scratch;
  for (int j = 0; j < count; ++j) {
    const auto p = jobs[j];
    const i64 st = i64(p.m) * p.n;
    parallel_for(dev, batch * st, [=] __device__(i64 i) {
      const i64 e = i % st;
      p.c[(i / st) * p.stride + (e / p.m) * p.ldc + e % p.m] =
          real ? C{src[i], 0} : reinterpret_cast<const C*>(src)[i];
    });
    src += st * batch * components;
  }
}

template void wave_grams(Device&, bool, int, int, const WaveGram<float>*, int);
template void wave_grams(Device&, bool, int, int, const WaveGram<double>*, int);

template <class R>
void wave_project_twice(Device& dev, bool real, int npw, int nbx, int nbw, const Cplx<R>* x, const Cplx<R>* y,
                        Cplx<R>* w, int batch) {
  using C = Cplx<R>;
  Comm* rs = dev.row_split();
  Comm* split = rs && split_columns(dev, *rs, npw, nbw, nbx, batch) ? rs : nullptr;
  ScopedTimer timer(dev, split ? "project out: owned columns" :
                         (sizeof(R) == sizeof(double) ? "project out (GEMM)" : "project out (GEMM, single)"));
  // Each owned column uses all plane waves. Never row-split these products:
  // neighbouring ranks are projecting different columns (and sometimes different widths).
  const Columns cols(nbw, split);
  Comm* rows = split ? nullptr : rs;
  const i64 sx = i64(nbx) * npw, sw = i64(nbw) * npw, sc = i64(nbx) * cols.width;
  C* panel = w + i64(cols.first) * npw;
  ArenaScope scope(dev.arena());
  C* c = dev.arena().alloc<C>(batch * sc);
  for (int pass = 0; pass < 2; ++pass) {
    wave_gemm_impl(dev, real, 'C', 'N', nbx, cols.width, npw, C{1, 0}, y, npw, sx, panel, npw, sw,
                   C{0, 0}, c, nbx, sc, batch, rows, 0);
    wave_gemm_impl(dev, real, 'N', 'N', npw, cols.width, nbx, C{-1, 0}, x, npw, sx, c, nbx, sc,
                   C{1, 0}, panel, npw, sw, batch, rows, 0);
  }
  if (split) split->allgather_device(w, cols.segments(batch, npw * sizeof(C), sw * sizeof(C)));
}

template void wave_project_twice<double>(Device&, bool, int, int, int, const c64*, const c64*, c64*, int);
template void wave_project_twice<float>(Device&, bool, int, int, int, const c32*, const c32*, c32*, int);

template <class R>
void wave_gemm(Device& dev, bool real, char op_a, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
               int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
               i64 stride_c, int batch) {
  wave_gemm_impl(dev, real, op_a, op_b, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c,
                 batch, dev.row_split(), 0);
}

template <class R>
void wave_rotate_term(Device& dev, bool real, int npw, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                      const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int batch, int next_k) {
  wave_gemm_impl(dev, real, 'N', 'N', npw, n, k, alpha, a, npw, static_cast<i64>(npw) * k, b, ldb, stride_b,
                 beta, c, npw, static_cast<i64>(npw) * n, batch, dev.row_split(), next_k);
}

template <class R>
void wave_rotate_pair(Device& dev, bool real, int npw, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                      const Cplx<R>* ha, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c,
                      Cplx<R>* hc, int batch, int next_k, bool local_image) {
  wave_gemm_impl(dev, real, 'N', 'N', npw, n, k, alpha, a, npw, i64(npw) * k, b, ldb, stride_b, beta, c, npw,
                 i64(npw) * n, batch, dev.row_split(), next_k, ha, hc, local_image);
}

template <class R>
void wave_merge_step(Device& dev, int npw, int n, int batch, Cplx<R>* x, Cplx<R>* hx, const Cplx<R>* p,
                     const Cplx<R>* hp) {
  const i64 stride = i64(npw) * n;
  Comm* group = dev.row_split();
  if (!group || !split_columns(dev, *group, npw, n, n, batch)) {
    parallel_for(dev, batch * stride, [=] __device__(i64 i) {
      x[i] = x[i] + p[i];
      hx[i] = hx[i] + hp[i];
    });
    return;
  }
  ScopedTimer timer(dev, "Ritz: merge owned images");
  const Columns cols(n, group);
  const i64 first = i64(npw) * cols.first, count = i64(npw) * cols.width;
  parallel_for(dev, batch * count, [=] __device__(i64 i) {
    const i64 j = (i / count) * stride + first + i % count;
    hx[j] = hx[j] + hp[j];
  });
  group->allgather_device(hx, cols.segments(batch, npw * sizeof(Cplx<R>), stride * sizeof(Cplx<R>)), [&] {
    parallel_for(dev, batch * stride, [=] __device__(i64 i) { x[i] = x[i] + p[i]; });
  });
}

template void wave_merge_step<double>(Device&, int, int, int, c64*, c64*, const c64*, const c64*);
template void wave_merge_step<float>(Device&, int, int, int, c32*, c32*, const c32*, const c32*);
template void wave_rotate_pair<double>(Device&, bool, int, int, int, c64, const c64*, const c64*, const c64*, int,
                                       i64, c64, c64*, c64*, int, int, bool);
template void wave_rotate_pair<float>(Device&, bool, int, int, int, c32, const c32*, const c32*, const c32*, int,
                                      i64, c32, c32*, c32*, int, int, bool);
template void wave_rotate_term<double>(Device&, bool, int, int, int, c64, const c64*, const c64*, int, i64, c64,
                                       c64*, int, int);
template void wave_rotate_term<float>(Device&, bool, int, int, int, c32, const c32*, const c32*, int, i64, c32,
                                      c32*, int, int);
template void wave_gemm<double>(Device&, bool, char, char, int, int, int, c64, const c64*, int, i64, const c64*, int,
                                i64, c64, c64*, int, i64, int);
template void wave_gemm<float>(Device&, bool, char, char, int, int, int, c32, const c32*, int, i64, const c32*, int,
                               i64, c32, c32*, int, i64, int);

}  // namespace ldft
