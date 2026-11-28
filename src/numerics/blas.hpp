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

}  // namespace ldft
