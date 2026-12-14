// Layer 1 (numerics): GPU Periodic Bloch-ISDF (Interpolative Separable Density Fitting) primitives.
//
// Provides:
//   1. Deterministic GPU weighted K-means / Centroidal Voronoi Tessellation (CVT) on a 3D periodic
//      FFT grid with periodic minimum-image distance (Dong, Hu & Lin, JCTC 14, 1311 (2018)).
//   2. Deterministic GPU blocked pivoted Cholesky on the matrix-free real-space pair-overlap Gram
//      matrix G_{rs} = P^o_{rs} * P^v_{rs} without forming O(N_o N_v) pair products or calling
//      cuSOLVER geqrf (Lu & Ying, J. Comput. Phys. 302, 329 (2015); Malone, Zhang & Morales,
//      JCTC 15, 256 (2019); Yeh & Morales, JCTC 19, 6197 (2023)).
//   3. Regularized FP64 normal-equation solver for ISDF interpolating vectors zeta_g and Hermitian
//      PSD long-range Coulomb core matrix Z(q) (Hu, Lin & Yang, JCTC 13, 5420 (2017)).
//   4. Batched 3D discrete FFT on arbitrary (nkx, nky, nkz) k-meshes for Bloch-ISDF 3D k-space
//      convolution (Yeh & Morales, JCTC 19, 6197 (2023)).
#pragma once

#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

struct IsdfOptions {
  int nmu = 0;                  // desired interpolating point count (0 = auto)
  int kmeans_iters = 20;        // deterministic weighted K-means/CVT iterations (Dong-Hu-Lin 2018)
  double tikhonov = 1.0e-10;    // smooth Tikhonov regularization for (C C^H + lambda I)^-1
  bool use_chol_pivots = false; // false = GPU weighted K-means (O(N_fft * N_mu)); true = GPU blocked pivoted Cholesky on P^o o P^v
  double chol_tol = 1.0e-6;     // stopping tolerance when use_chol_pivots = true
};

// 1. Deterministic GPU Weighted K-Means / Centroidal Voronoi Tessellation on a 3D periodic FFT grid
//    (nx, ny, nz), with periodic minimum-image distance in fractional coords (or Cartesian lattice `h[9]`
//    col-major: a1, a2, a3).
//    d_weight[nfft]: non-negative real density weight (e.g. sum_{n,k} |u_{nk}(r)|^2) on device.
//    Writes `nmu` distinct integer FFT grid indices `d_out_idx[0..nmu-1]` on device.
//    100% deterministic seeding (max-weight + weighted farthest-point initialization).
void isdf_select_points_kmeans(Device& dev, int nx, int ny, int nz, const double h[9],
                               const double* d_weight, int nmu, int max_iters,
                               int* d_out_idx);

// 2. Alternative: Deterministic GPU Blocked Pivoted Cholesky on the real-space pair-overlap Gram
//    matrix G_{rs} = (sum_{ik} u^*_{ik}(r) u_{ik}(s)) * (sum_{ak} u_{ak}(r) u^*_{ak}(s)) (exact rank-revealing
//    selection without cuSOLVER geqrf).
//    d_u_occ: [nfft x n_occ_tot] (double for real Gamma, c64 for complex), col-major;
//    d_u_vir: [nfft x n_vir_tot], col-major.
//    Returns actual selected count `nmu_out <= nmu_max`, writing distinct indices to `d_out_idx`.
int isdf_select_points_pivoted_chol(Device& dev, int nfft, int n_occ_tot, int n_vir_tot,
                                    const double* d_u_occ, const double* d_u_vir,
                                    int nmu_max, double tol, int* d_out_idx);
int isdf_select_points_pivoted_chol(Device& dev, int nfft, int n_occ_tot, int n_vir_tot,
                                    const c64* d_u_occ, const c64* d_u_vir,
                                    int nmu_max, double tol, int* d_out_idx);

// 3. Solve regularized normal equations for ISDF interpolating vectors in G-space (LR sphere):
//    Given pre-FFT'd LR G-space rows `d_m_g` [ng_lr x nmu] (c64 or real-Gamma double, col-major) and
//    `d_gram` [nmu x nmu] (c64 Hermitian PSD or real symmetric PSD, col-major):
//    Solves `d_zeta_g = d_m_g * (d_gram + tikhonov * I)^-1` [ng_lr x nmu] via FP64 Cholesky
//    with automatic spectral Tikhonov fallback (`syevd_real` / `heev_batched`), AND computes the
//    algebraically symmetric/Hermitian PSD LR Coulomb core matrix:
//      Z_{mu, nu}(q) = sum_{g=0..ng_lr-1} d_v_lr[g] * conj(zeta_g[g, mu]) * zeta_g[g, nu]  [nmu x nmu].
//    `d_v_lr[ng_lr]` (real double >= 0) already includes 1/(Omega * N_k) normalization and zeros out G=0 at q=0.
void isdf_solve_zeta_and_z_real(Device& dev, int ng_lr, int nmu, double tikhonov,
                                const double* d_m_g, const double* d_gram, const double* d_v_lr,
                                double* d_zeta_g, double* d_z);
void isdf_solve_zeta_and_z_complex(Device& dev, int ng_lr, int nmu, double tikhonov,
                                   const c64* d_m_g, const c64* d_gram, const double* d_v_lr,
                                   c64* d_zeta_g, c64* d_z);

// 4. Batched 3D discrete FFT along the k-mesh (nkx, nky, nkz) for `nbatch` independent arrays
//    of length `nk = nkx * nky * nkz` (contiguous stride `nk`, c32 or c64), forward (-1) or inverse (+1):
//    Used by Bloch-ISDF 3D k-space convolution: sum_{k1,k2} Z(k2-k1-q) S1(k1) S2^*(k2).
//    Implemented via cached gpufftMakePlanMany with automatic batch chunking to fit arena memory.
void isdf_kmesh_fft3d(Device& dev, int nkx, int nky, int nkz, int nbatch, bool inverse, c32* d_data);
void isdf_kmesh_fft3d(Device& dev, int nkx, int nky, int nkz, int nbatch, bool inverse, c64* d_data);

}  // namespace ldft
