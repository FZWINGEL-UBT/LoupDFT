// Layer 1 (numerics): small dense factorisations, batched over the (k, spin) channels (cuSOLVER / cuBLAS).
//
// Matrices are column-major n x n with leading dimension n, stored contiguously [batch][n * n].
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

// Cholesky factorisation A = R^H R (R upper triangular, written into the upper triangle).
// Returns the number of matrices that were not positive definite. Synchronises the stream.
int potrf_batched(Device& dev, c64* a, int n, int batch);

// X[b] <- X[b] R[b]^{-1} for m x n matrices X (leading dimension ldx, stride_x elements apart) and
// upper-triangular n x n factors R[b] with leading dimension ldr, stride_r elements apart (so R may be a
// diagonal block of a larger factor of potrf_batched).
void trsm_right_upper_batched(Device& dev, const c64* r, int n, int ldr, i64 stride_r, c64* x, int m, int ldx,
                              i64 stride_x, int batch);

// The same for single-precision X: the factors (double precision, from potrf_batched) are rounded to
// single precision for the solve.
void trsm_right_upper_batched(Device& dev, const c64* r, int n, int ldr, i64 stride_r, c32* x, int m, int ldx,
                              i64 stride_x, int batch);

// Eigen-decomposition of Hermitian matrices in place: eigenvectors replace A (columns), eigenvalues
// go to w[batch][n] in ascending order. Fails if any decomposition did not converge. Synchronises.
// real_valued: the matrices are real symmetric (their imaginary parts are not read); the real problem is
// solved and the eigenvectors come back with zero imaginary parts.
void heev_batched(Device& dev, c64* a, int n, double* w, int batch, bool real_valued = false);

}  // namespace ldft
