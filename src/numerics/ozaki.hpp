// Layer 1 (numerics): double-precision matrix products from exact INT8 tensor-core products (Ozaki scheme I).
//
// Each row of op(A) and each column of op(B) is scaled by a power of two to below 1 in magnitude and cut into
// `slices` signed 7-bit digits (int8): x 2^-e = sum_t d_t 2^-7t + O(2^-7s). The product is
//   C_ij = 2^(e_i + f_j) sum_{t + u <= s + 1} 2^-7(t + u) (A_t B_u)_ij,
// every (A_t B_u) exact in int32; the pairs with the same t + u are one INT8 product over the concatenated
// contracted dimension, so s products in all (s (s + 1) / 2 slice pairs). Eight slices keep 56 bits relative
// to max_l |A_il| max_l |B_lj| (the error is relative to those, not to |C_ij|). On cards with a weak
// double-precision unit (RTX 4000 Ada: 0.4 TF/s FP64, 211 TOP/s INT8) this runs several times faster than DGEMM.
#pragma once
#include <cstdint>
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

// Whether gemm_f64 uses the scheme on this device: LOUPDFT_OZAKI=1 always, 0 never; unset: when the device's
// single- to double-precision rate ratio is at least 16 (CUDA only).
bool ozaki_enabled(const Device& dev);

// C = alpha op(A) op(B) + beta C (column-major, op 'N' or 'T'), by the scheme when enabled, large enough
// (m n k >= 2^24, all of m, n, k >= 16; k in chunks) and the arena has room for its work; DGEMM otherwise.
void gemm_f64(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
              const double* b, int ldb, double beta, double* c, int ldc);

// Native FP64 product, same arguments as gemm_f64. Use after any Ozaki policy decision:
// small underfilled CUDA products use a finer tile; other shapes and HIP use vendor DGEMM.
void gemm_small_f64(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                    const double* b, int ldb, double beta, double* c, int ldc);

// The scheme alone (false: not done, e.g. no room or ROCm). slices: 2 .. 9.
bool dgemm_ozaki(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc, int slices = 8);

// Left operand generated on device: for rows [row0,row0+rows), emit exponent e[r] and
// digit t of column l at digits[(r*slices+t)*kp+l], zero-padded to kp. Here r is local.
using OzakiRowGenerator = void (*)(Device&, const void*, int row0, int rows, int kp, int slices,
                                   std::int8_t* digits, int* e);

// C = generated_A @ B + beta C. For a single contracted panel only; returns false
// without writing C when the usual Ozaki dispatch or workspace conditions aren't met.
bool ozaki_generated_left(Device& dev, int m, int n, int k, OzakiRowGenerator generate, const void* context,
                          const double* b, int ldb, double beta, double* c, int ldc, int slices);

// Seven-slice rectangular products on one stream. prepare stores A's
// digits once in the caller's m*n double workspace. The first product
// at each frequency is A W; reuse W on D W, and A on A V^T.
class OzakiTransport {
 public:
  bool prepare(Device& dev, int rows, int cols, int slab, const double* a, double* workspace);
  void apply(Device& dev, const double* left, char op_b, const double* right, double* dst);

 private:
  int m_, n_, slab_;
  const double *a_, *w_ = nullptr;
  std::int8_t *as_, *bs_;
  int *e_, *f_;
};

}  // namespace ldft
