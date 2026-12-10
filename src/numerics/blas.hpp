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
// The upper triangle of C = alpha (A^T B + B^T A) + beta C (A, B: k x n column-major; C: n x n).
void syr2k_upper_t(const Device& dev, int n, int k, double alpha, const double* a, int lda, const double* b, int ldb,
                   double beta, double* c, int ldc);

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a,
                  int lda, i64 stride_a, const double* b, int ldb, i64 stride_b, double beta, double* c, int ldc,
                  i64 stride_c, int batch);
void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, float alpha, const float* a, int lda,
                  i64 stride_a, const float* b, int ldb, i64 stride_b, float beta, float* c, int ldc, i64 stride_c,
                  int batch);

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

}  // namespace ldft
