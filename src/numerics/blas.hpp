// Layer 1 (numerics): dense matrix products on the device (cuBLAS), batched over a uniform stride.
//
// Matrices are column-major. A batch is `batch` matrices of the same shape, `stride` elements apart.
// This is the single place GEMMs are dispatched from, so the precision modes of the blueprint (native
// FP32 / FP64, BF16x9 and fixed-point FP64 emulation, G-shell blocking) attach here.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

// C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b].  op: 'N' none, 'C' conjugate transpose.
// m, n: rows and columns of C; k: the contracted dimension.
void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c64 alpha, const c64* a, int lda,
                  i64 stride_a, const c64* b, int ldb, i64 stride_b, c64 beta, c64* c, int ldc, i64 stride_c,
                  int batch);
void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c32 alpha, const c32* a, int lda,
                  i64 stride_a, const c32* b, int ldb, i64 stride_b, c32 beta, c32* c, int ldc, i64 stride_c,
                  int batch);
// Real matrices: op 'N' or 'T'.
void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a,
                  int lda, i64 stride_a, const double* b, int ldb, i64 stride_b, double beta, double* c, int ldc,
                  i64 stride_c, int batch);
void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, float alpha, const float* a, int lda,
                  i64 stride_a, const float* b, int ldb, i64 stride_b, float beta, float* c, int ldc, i64 stride_c,
                  int batch);

// C = A op(B); only a caller with an explicit residual correction may request TF32 inputs.
void gemm_product32(const Device& dev, char op_b, int m, int n, int k, const float* a, int lda, const float* b,
                    int ldb, float* c, int ldc, bool tf32);

// Real double-precision triangular solve: op(A) X = alpha B (side='L') or X op(A) = alpha B (side='R'),
// overwriting B (m x n col-major). uplo in {'U','L'}, transa in {'N','T'}, diag in {'N','U'}.
void trsm_real(const Device& dev, char side, char uplo, char transa, char diag, int m, int n, double alpha,
               const double* a, int lda, double* b, int ldb);
// Real single-precision triangular solve (same conventions as trsm_real).
void trsm_f32(const Device& dev, char side, char uplo, char transa, char diag, int m, int n, float alpha,
              const float* a, int lda, float* b, int ldb);
// Real single-precision symmetric rank-k update: C = alpha * op(A) * op(A)^T + beta * C (fills uplo triangle only).
// op in {'N', 'T'}, uplo in {'U', 'L'}.
void syrk_f32(const Device& dev, char uplo, char op, int n, int k, float alpha, const float* a, int lda, float beta,
              float* c, int ldc);

// Tensor-core dispatch mode for single-precision correlation GEMMs (FP32 and c32).
//   Simt:      native FP32 SIMT (SGEMM / CGEMM), 24-bit mantissa.
//   Tf32:      TF32 tensor cores (10-bit mantissa, FP32 accumulation) on CUDA cc >= 80;
//              falls back to Simt on ROCm/HIP or small dimensions (m*n*k*batch < 16384).
//   SplitBf16: 2-term split BF16->FP32 (Henry et al., Proc. ARITH 2019; Ootomo & Yokota,
//              IJHPCA 36, 517 (2022)), ~15-bit effective mantissa, full FP32 exponent range
//              (zero FP16 overflow), portable across CUDA cc >= 80 and AMD CDNA/RDNA3.
//   SplitFp16: max-scaled 2-term split FP16->FP32 (Henry et al., Proc. ARITH 2019), ~21-bit
//              effective mantissa with dynamic power-of-two scaling to prevent FP16 overflow
//              and residual underflow, portable across CUDA cc >= 70 and AMD CDNA/RDNA3.
enum class TcMode : int {
  Simt = 0,
  Tf32 = 1,
  SplitBf16 = 2,
  SplitFp16 = 3,
};

// Default tensor-core mode for correlation GEMMs on `dev`.
// Reads LOUPDFT_TC_MODE: "simt"/"0", "tf32"/"1", "bf16x2"/"bf16"/"2", "fp16x2"/"fp16"/"3".
// When unset: SplitBf16 (~15-bit mantissa, zero host sync, full FP32 exponent range) on
// CUDA cc >= 80 and ROCm/HIP; Simt on older CUDA. (10-bit Tf32 is opt-in via LOUPDFT_TC_MODE=tf32.)
TcMode default_corr_tc_mode(const Device& dev);

// Tensor-core accelerated strided-batched single-precision real GEMM:
//   C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b],  op in {'N', 'T'}.
// Guards arena scratch and problem size cleanly, falling back to Simt if arena room is
// insufficient, dimensions are below threshold, or the backend reports unsupported.
void gemm_batched_tc(Device& dev, TcMode mode, char op_a, char op_b, int m, int n, int k, float alpha,
                     const float* a, int lda, i64 stride_a, const float* b, int ldb, i64 stride_b,
                     float beta, float* c, int ldc, i64 stride_c, int batch);

// Tensor-core accelerated strided-batched single-precision complex GEMM via 3M Gauss complex
// multiplication (Van Zee & Smith, ACM Trans. Math. Softw. 44, Art. 7 (2017)) backed by
// gemm_batched_tc. Handles all 9 combinations of op_a, op_b in {'N', 'T', 'C'}.
// Falls back cleanly to native CGEMM when mode == Simt, m*n*k*batch < 2^19 (or m,n,k < 16),
// or arena scratch is insufficient.
void gemm_batched_c32_tc(Device& dev, TcMode mode, char op_a, char op_b, int m, int n, int k, c32 alpha,
                         const c32* a, int lda, i64 stride_a, const c32* b, int ldb, i64 stride_b,
                         c32 beta, c32* c, int ldc, i64 stride_c, int batch);

// Products with blocks of wavefunctions (columns of length k or m in complex elements).
//
// real = false: gemm_batched. real = true: the columns hold real functions as their coefficients on half
// of the plane-wave sphere, scaled so that the inner product of two functions is the real dot product of
// the 2 k real numbers of two columns (PwBasis, gamma_half). Small coefficient matrices stay complex-typed
// with zero imaginary parts, so the code around is the same in both modes; the product itself is a real
// GEMM over the reinterpreted blocks (a quarter of the arithmetic of the complex product over the full
// sphere). Two shapes occur, told apart by op_a:
//   ('C', 'N'):  C[m x n] = alpha A^H B (+ beta C), A and B blocks of length k   (Gram matrices, projections)
//   ('N', 'N'):  C[m x n] = alpha A B + beta C, A and C blocks of length m, B small  (linear combinations)
// alpha and beta must be real in the real mode. Synchronises there (scratch for the real matrices).
template <class R>
void wave_gemm(Device& dev, bool real, char op_a, char op_b, int m, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
               int lda, i64 stride_a, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int ldc,
               i64 stride_c, int batch);

// Independent A^H B projections of contiguous batched wave blocks.
// Each destination can be a different submatrix. No input aliases any output.
template <class R>
struct WaveGram {
  int m, n;
  const Cplx<R> *a, *b;
  Cplx<R>* c;
  int ldc;
  i64 stride;
};

template <class R>
void wave_grams(Device& dev, bool real, int npw, int batch, const WaveGram<R>* jobs, int count);

// One term C = alpha A B + beta C of a sum of rotations, with contiguous wave blocks A[npw x k],
// C[npw x n] per channel. next_k is the width of the NEXT term accumulating into this same C, or
// zero for the last term. Until then only the owning rank's columns may be valid: no other reads
// of C (including Gram products), layout changes or changes of split group between terms.
template <class R>
void wave_rotate_term(Device& dev, bool real, int npw, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                      const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c, int batch, int next_k);

// Two passes of W <- W - X (Y^H W) with Y = X or S X. The same rank
// can own a column through both passes, including the two Gram products.
template <class R>
void wave_project_twice(Device& dev, bool real, int npw, int nbx, int nbw, const Cplx<R>* x, const Cplx<R>* y,
                        Cplx<R>* w, int batch);

// Apply the same term to A and its Hamiltonian image HA. The two outputs
// must be disjoint; the HA product may run during the gather of C.
// With local_image, only HC's owned columns are valid after a split.
// The next use must keep the same owners (wave_merge_step below).
template <class R>
void wave_rotate_pair(Device& dev, bool real, int npw, int n, int k, Cplx<R> alpha, const Cplx<R>* a,
                      const Cplx<R>* ha, const Cplx<R>* b, int ldb, i64 stride_b, Cplx<R> beta, Cplx<R>* c,
                      Cplx<R>* hc, int batch, int next_k = 0, bool local_image = false);

// X += P and HX += HP after two equal-width local_image rotations.
// Gather HX, leaving HP on its owners for the next in-place projection.
template <class R>
void wave_merge_step(Device& dev, int npw, int n, int batch, Cplx<R>* x, Cplx<R>* hx, const Cplx<R>* p,
                     const Cplx<R>* hp);

}  // namespace ldft
