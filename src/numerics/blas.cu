#include "numerics/blas.hpp"

#include <cublas_v2.h>

#include "core/error.hpp"

namespace ldft {
namespace {

cublasOperation_t op_of(char c) {
  if (c == 'N') return CUBLAS_OP_N;
  if (c == 'C') return CUBLAS_OP_C;
  if (c == 'T') return CUBLAS_OP_T;
  LDFT_FAIL("bad matrix operation '" << c << "'");
}

}  // namespace

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c64 alpha, const c64* a, int lda,
                  i64 stride_a, const c64* b, int ldb, i64 stride_b, c64 beta, c64* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  LDFT_LIB("cuBLAS", cublasZgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k,
                                               reinterpret_cast<const cuDoubleComplex*>(&alpha),
                                               reinterpret_cast<const cuDoubleComplex*>(a), lda, stride_a,
                                               reinterpret_cast<const cuDoubleComplex*>(b), ldb, stride_b,
                                               reinterpret_cast<const cuDoubleComplex*>(&beta),
                                               reinterpret_cast<cuDoubleComplex*>(c), ldc, stride_c, batch));
}

void gemm_batched(const Device& dev, char op_a, char op_b, int m, int n, int k, c32 alpha, const c32* a, int lda,
                  i64 stride_a, const c32* b, int ldb, i64 stride_b, c32 beta, c32* c, int ldc, i64 stride_c,
                  int batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  LDFT_LIB("cuBLAS", cublasCgemmStridedBatched(dev.blas(), op_of(op_a), op_of(op_b), m, n, k,
                                               reinterpret_cast<const cuComplex*>(&alpha),
                                               reinterpret_cast<const cuComplex*>(a), lda, stride_a,
                                               reinterpret_cast<const cuComplex*>(b), ldb, stride_b,
                                               reinterpret_cast<const cuComplex*>(&beta),
                                               reinterpret_cast<cuComplex*>(c), ldc, stride_c, batch));
}

}  // namespace ldft
