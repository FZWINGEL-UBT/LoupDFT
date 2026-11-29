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
// The same factors, and their inverses inv[batch][n][n] (upper triangular, zeros below the diagonal).
// Returns the number of matrices that are not positive definite (their inverses are then undefined).
// One or two large matrices are factored and inverted one at a time by cuSOLVER's blocked routines (potrf,
// trtri; real arithmetic for real_valued matrices): the batched ones are made for many small matrices and
// treat a 500 x 500 one column by column. Otherwise: potrf_batched and a batched solve on the identity.
int cholesky_inverse(Device& dev, c64* a, int n, int batch, bool real_valued, c64* inv);
// false: cholesky_inverse always takes the batched routines (for comparisons).
void set_cholesky_single(bool on);

// The upper triangular factors R of QR factorisations of m x n matrices (m >= n), column-major with leading
// dimension lda, stride elements apart: complex, or real when real_valued (the array is then read as doubles,
// lda and stride counted in doubles). R goes to r[batch][n * n] (column-major, zeros below the diagonal,
// complex-typed); the matrices are left as they were. On the host, one matrix at a time (host_lapack::geqrf;
// for the small randomised sketches of the orthonormalisation ladder). Returns the number of failures.
int geqrf_r_batched(Device& dev, void* a, int m, int n, int lda, i64 stride, int batch, bool real_valued, c64* r);
// Largest ratio max_i |r_ii| / min_i |r_ii| over upper factors r[batch] (leading dimension ldr, stride
// elements apart): the condition estimate of the ladder (infinite if a diagonal entry is zero). Synchronises.
double diag_ratio(Device& dev, const c64* r, int n, int ldr, i64 stride, int batch);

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
// The library's device workspace is about 1.2 MiB per matrix of a batch whatever n is (measured: 1123 kB
// at n = 8, 1339 kB at n = 24, plus about 0.5 kB per element for large n), so batches are solved in chunks
// of at most kHeevChunk matrices: 512 k-points would otherwise take 685 MiB of scratch.
inline constexpr int kHeevChunk = 64;
// Scratch one call needs at most (bytes), for the arena's size.
std::size_t heev_workspace_bound(int n, int batch);
void heev_batched(Device& dev, c64* a, int n, double* w, int batch, bool real_valued = false);

// The same for callers that need only the lowest eigenpairs (a Rayleigh-Ritz step keeps a third of them).
// method 0: heev_batched. 1: cuSOLVER's divide and conquer, one matrix at a time. 2: its selected-range
// routine for the nlowest lowest pairs: w[0 .. nlowest) and the first nlowest columns of a are set, the
// other columns are zero. Real-valued matrices only for 1 and 2 (others fall back to 0).
void heev_lowest(Device& dev, c64* a, int n, double* w, int batch, bool real_valued, int nlowest, int method);
// The real symmetric problem in single precision, for single-precision Rayleigh-Ritz matrices with zero
// imaginary parts (the single-precision solver with real wavefunctions): eigenvectors replace a,
// eigenvalues (converted) go to w. Same chunking.
void syev_single_batched(Device& dev, c32* a, int n, double* w, int batch);

}  // namespace ldft
