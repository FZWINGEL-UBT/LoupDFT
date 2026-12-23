#pragma once
// Small dense problems on the host. A projected matrix of a few dozen rows costs cuSOLVER a long chain of tiny
// kernels and status downloads; LAPACK on one CPU core solves it in a fraction of that, transfers included.
// The library is opened at run time (no build dependency): the path given with set_library, else the one the
// environment names (LOUPDFT_LAPACK), else the usual system names. The Python package hands over the OpenBLAS
// that SciPy or NumPy ship (LP64 "scipy_dsyevd_" or ILP64 "scipy_dsyevd_64_" symbols are both understood).
// Without a library every caller keeps its GPU path. All state is process-wide.

#include <complex>
#include <cstdint>
#include <string>

namespace ldft::host_lapack {

// "" = automatic, "none" = never use the host. Takes effect at the next use.
void set_library(const std::string& path);
// path of the library in use ("" when none could be opened)
std::string library();
// True when a host LAPACK shared library is loaded and ready for direct calls.
bool available();
// Two independent one-thread solves can run without changing process-wide BLAS settings.
bool can_overlap();
// Largest order solved on the host (0 = never) and largest batch: many small matrices (k-points) are the
// batched GPU solvers' case (measured on an RTX 4000 Ada, PLAN.md: up to 192 rows and 4 matrices gain, 16 and
// 29 small ones lose). BLAS threads for matrices of 128 rows or more (smaller ones always take one).
void set_max_order(int n);
int max_order();
void set_max_batch(int batch);
void set_threads(int threads);
bool use(int n, int batch);

// Column-major, upper triangle referenced. Eigenvalues ascending, eigenvectors in the columns of a.
// Return LAPACK's info (0 = success).
int syevd(int n, double* a, double* w);
int heevd(int n, std::complex<double>* a, double* w);
// Parallel OpenMP batched eigensolver on the host (runs 1-thread LAPACK per OpenMP worker for batch > 1,
// or multi-threaded LAPACK for batch == 1 and n >= 256). Returns -1 if no host LAPACK library is available,
// 0 on success, or the first nonzero LAPACK info.
int syevd_batch(int n, int batch, double* a, std::int64_t stride_a, double* w, std::int64_t stride_w);
int ssyevd_batch(int n, int batch, float* a, std::int64_t stride_a, float* w, std::int64_t stride_w,
                 bool need_vecs = true);
int heevd_batch(int n, int batch, std::complex<double>* a, std::int64_t stride_a, double* w, std::int64_t stride_w);
// Cholesky factor R (A = R^H R) into the upper triangle of a (lower triangle untouched).
int potrf(int n, std::complex<double>* a);
// Multi-threaded real symmetric positive-definite Cholesky (A = U^T U) into upper triangle of a.
// Returns -1 if no host LAPACK library is available, 0 on success, or LAPACK info > 0.
int potrf_upper(int n, double* a);
// Multi-threaded complete-pivoted Cholesky (P^T A P = L L^T) for positive-semidefinite matrices (LAPACK dpstrf).
// On exit (return >= 0): lower triangle of columns 0..rank-1 of a holds L_piv, piv_out[0..n-1] holds 0-based
// permutation indices so row piv_out[i] of unpermuted L equals row i of L_piv. Returns -1 if dpstrf is unavailable,
// 0 if full rank, or LAPACK info > 0 if numerically rank-deficient (valid truncated factorization of rank `rank`).
bool has_pstrf();
int pstrf_lower(int n, double* a, int* piv_out, int& rank, double tol);
// Multi-threaded thin Householder QR (A = Q R) for m >= n column-major matrices (LAPACK dgeqrf + dorgqr).
// Overwrites a (m x n) with orthonormal Q (m x n) and writes upper-triangular R (n x n) to r_out.
// Returns -1 if dgeqrf/dorgqr are unavailable, 0 on success, or LAPACK info.
bool has_thin_qr();
int thin_qr(int m, int n, double* a, double* r_out);
// The same, and R^-1 into the upper triangle of inv (lower triangle zeroed). Return 0, or LAPACK's info of the
// step that failed.
int potrf_inverse(int n, double* a, double* inv);
int potrf_inverse(int n, std::complex<double>* a, std::complex<double>* inv);
// Householder QR of the m x n matrix a (m >= n, leading dimension lda): R into the upper triangle (below it
// LAPACK's reflectors, or zeros). LAPACK's geqrf when the library has it, else a plain loop on this thread
// (used for the small randomised sketches of the orthonormalisation ladder, not limited by use()).
int geqrf(int m, int n, double* a, int lda);
int geqrf(int m, int n, std::complex<double>* a, int lda);

}  // namespace ldft::host_lapack
