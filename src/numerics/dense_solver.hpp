// Layer 1 (numerics): the dense LAPACK-type kernels on the GPU, one backend per vendor library.
// dense_solver_cuda.cu (cuSOLVER) and dense_solver_rocm.cu (rocSOLVER) each define all of them; the build
// compiles the one for its platform (the other is empty). Callers: numerics/dense_batched.cu and the
// molecular SCF. Matrices are column-major on the device; info arrays are device ints.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft::dense_solver {

// Eigenpairs of `batch` symmetric / Hermitian n x n matrices (upper triangle) stored as complex: the real
// parts (real_chunk, single_chunk) or the full matrices (complex_chunk). Eigenvectors replace the matrices,
// eigenvalues go to w ([batch][n], ascending). Throws on a library error or a failed matrix.
void syev_real_chunk(Device& dev, c64* a, int n, double* w, int batch);
void syev_single_chunk(Device& dev, c32* a, int n, double* w, int batch);
void heev_complex_chunk(Device& dev, c64* a, int n, double* w, int batch);

// One real symmetric matrix (stored complex): method 1 all pairs, 2 the nlowest lowest (columns beyond them
// zeroed).
void syev_real_one(Device& dev, c64* a, int n, double* w, int nlowest, int method);

// Cholesky factors U^H U of `batch` Hermitian matrices, one library call; returns the number that failed.
int potrf_batched(Device& dev, c64* a, int n, int batch);

// Cholesky factor and its inverse per matrix (factor in a, inverse of the factor in inv, upper triangles),
// one matrix after another; real_valued: the factorisation of the real parts. Returns the number that failed.
int cholesky_inverse_each(Device& dev, c64* a, int n, int batch, bool real_valued, c64* inv);

// Generalized symmetric-definite eigenproblem A x = lambda B x (lower triangles, type 1), A and B
// overwritten. sygvd_lower_lwork: the work array (doubles) sygvd_lower needs for this n.
int sygvd_lower_lwork(Device& dev, int n, double* a, double* b, double* w);
void sygvd_lower(Device& dev, int n, double* a, double* b, double* w, double* work, int lwork, int* info);

// Real symmetric positive-definite Cholesky (upper triangle U^T U = A, in place); returns cuSOLVER/rocSOLVER info (0 = ok).
int potrf_real(Device& dev, double* a, int n);
// Backward-stable right-side Cholesky solve: given upper triangular U with U^T U = S (n x n, col-major) and
// B (m x n, col-major, ldb = m), overwrites B with B S^-1 = (B U^-1) U^-T via two triangular TRSM solves
// (never forms explicit S^-1 = U^-1 U^-T, preventing O(cond(S)) rounding amplification).
void potrs_right_real(Device& dev, const double* u, int n, int m, double* b);
// Real symmetric positive-definite upper Cholesky factor inverse: factors A = U^T U and overwrites A with upper
// triangular U^-1 (strict lower triangle zeroed), so A^-1 = U^-1 (U^-1)^T. Returns 0 on success, >0 on failure.
int cholesky_upper_inv_real(Device& dev, double* a, int n);
// Invert a real upper-triangular factor in place. The lower triangle is not part of the result.
void trtri_real(Device& dev, double* a, int n);
// Real symmetric eigendecomposition A = V diag(w) V^T (upper triangle, eigenvectors overwrite A, w ascending).
void syevd_real(Device& dev, double* a, int n, double* w);

// Eigenvalues only, ascending, of one real symmetric (a: double*) or complex Hermitian (a: c64*)
// matrix. Upper triangle, input destroyed. eigvals_bytes queries the arena scratch, including info
// and alignment, without reading or modifying a or w. ROCm's solver pool is outside the arena.
std::size_t eigvals_bytes(Device& dev, void* a, int n, double* w, bool real);
void eigvals(Device& dev, void* a, int n, double* w, bool real);
// Orthogonal polar factor a = U Sigma V^T -> rotation = U V^T. Destroys a (distinct from rotation).
// Keep reflections and the full singular bases (Schoenemann, Psychometrika 31, 1966).
void polar_real(Device& dev, double* a, int n, double* rotation);

}  // namespace ldft::dense_solver

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
namespace ldft::dense_solver {
// Device array of pointers base + b * stride (arena scratch of the caller's scope).
template <class T>
T** pointer_array(Device& dev, T* base, i64 stride, int batch) {
  T** p = dev.arena().alloc<T*>(batch);
  parallel_for(dev, batch, [=] __device__(i64 b) { p[b] = base + b * stride; });
  return p;
}

inline void finish_polar(Device& dev, const double* u, const double* vt, int n, double* rotation, const int* info) {
  int h = 0;
  dev.download(&h, info, sizeof(h));
  LDFT_REQUIRE(h == 0, "polar factor SVD failed (info " << h << ")");
  gemm_batched(dev, 'N', 'N', n, n, n, 1.0, u, n, 0, vt, n, 0, 0.0, rotation, n, 0, 1);
}
}  // namespace ldft::dense_solver
#endif
