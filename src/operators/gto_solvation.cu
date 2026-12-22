// Layer 3 (operators): GPU implicit solvation (SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE, O(N) ddCOSMO / ddPCM)
// and variational Thole-damped induced-dipole Polarizable Embedding (gto_solvation.hpp).
//
// References:
//   - York & Karplus, J. Phys. Chem. A 103, 11060 (1999).
//   - Lange & Herbert, J. Chem. Phys. 133, 244111 (2010).
//   - Cances, Maday, Stamm, J. Chem. Phys. 139, 054111 (2013).
//   - Lipparini, Stamm, Cances, Maday, Mennucci, J. Chem. Theory Comput. 9, 3637 (2013).
//   - Lipparini et al., J. Chem. Phys. 141, 184108 (2014).
//   - Stamm, Cances, Lipparini, Maday, J. Chem. Phys. 144, 054101 (2016).
//   - Thole, Chem. Phys. 59, 341 (1981); van Duijnen & Swart, J. Phys. Chem. A 102, 2399 (1998).
//   - Olsen, Aidas, Kongsted, J. Chem. Theory Comput. 6, 3721 (2010).
#include "operators/gto_solvation.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft::gto {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kInvSqrtPi = 0.56418958354775628694807945156077;
constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
constexpr int kTile = 128;
constexpr int kMaxDdL = 10;
constexpr int kMaxDdNlm = (kMaxDdL + 1) * (kMaxDdL + 1);  // 121

template <class T>
T* dev_alloc(std::size_t n) {
  if (n == 0) return nullptr;
  T* p = nullptr;
  LDFT_CUDA(gpuMalloc(&p, n * sizeof(T)));
  return p;
}

template <class T>
void dev_free(T*& p) {
  if (p) {
    (void)gpuFree(p);
    p = nullptr;
  }
}

template <class T>
T* dev_upload_new(const Device& dev, const T* src, std::size_t n) {
  if (n == 0) return nullptr;
  T* p = dev_alloc<T>(n);
  dev.upload(p, src, n * sizeof(T));
  return p;
}

inline void dgemm1(const Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                   const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_batched(dev, ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

inline double gpu_dot(const Device& dev, int n, const double* x, const double* y) {
  return reduce_sum<1>(dev, n, [=] __device__(i64 i, double* acc) { acc[0] += x[i] * y[i]; })[0];
}

inline double gpu_nrm2(const Device& dev, int n, const double* x) {
  return std::sqrt(std::max(0.0, gpu_dot(dev, n, x, x)));
}

// ========================================================================================================
// Real solid harmonics R_{lm}(x, y, z) = r^l Y_{lm}(r_hat), orthonormal on S^2 (Helgaker Eq. 6.4.70).
// Index: idx(l, m) = l*l + l + m, m in [-l, ..., +l].
// ========================================================================================================

LDFT_HD inline int lm_idx(int l, int m) { return l * l + l + m; }

LDFT_HD inline void eval_solid_harmonics(int lmax, double x, double y, double z, double* R) {
  // First build Racah-normalized solid harmonics S~_{lm}, then multiply by sqrt((2l+1)/(4*pi)).
  const double r2 = x * x + y * y + z * z;
  R[0] = 1.0;
  if (lmax >= 1) {
    R[lm_idx(1, -1)] = y;
    R[lm_idx(1, 0)] = z;
    R[lm_idx(1, 1)] = x;
  }
  for (int l = 2; l <= lmax; ++l) {
    const double cl = sqrt(static_cast<double>(2 * l - 1) / static_cast<double>(2 * l));
    const double sm_p = R[lm_idx(l - 1, l - 1)];
    const double sm_m = R[lm_idx(l - 1, -(l - 1))];
    R[lm_idx(l, l)] = cl * (x * sm_p - y * sm_m);
    R[lm_idx(l, -l)] = cl * (y * sm_p + x * sm_m);

    const double dl = sqrt(static_cast<double>(2 * l - 1));
    R[lm_idx(l, l - 1)] = dl * z * sm_p;
    R[lm_idx(l, -(l - 1))] = dl * z * sm_m;

    const double a_l = static_cast<double>(2 * l - 1);
    for (int m = -(l - 2); m <= (l - 2); ++m) {
      const double denom = 1.0 / sqrt(static_cast<double>(l * l - m * m));
      const double b_lm = sqrt(static_cast<double>((l - 1) * (l - 1) - m * m));
      R[lm_idx(l, m)] = (a_l * z * R[lm_idx(l - 1, m)] - b_lm * r2 * R[lm_idx(l - 2, m)]) * denom;
    }
  }
  for (int l = 0; l <= lmax; ++l) {
    const double norm = sqrt(static_cast<double>(2 * l + 1) / (4.0 * kPi));
    const int base = l * l;
    for (int k = 0; k < 2 * l + 1; ++k) R[base + k] *= norm;
  }
}

// Solid harmonics and their Cartesian gradients dR/dx, dR/dy, dR/dz simultaneously.
LDFT_HD inline void eval_solid_harmonics_grad(int lmax, double x, double y, double z, double* R, double* dRx,
                                              double* dRy, double* dRz) {
  const double r2 = x * x + y * y + z * z;
  R[0] = 1.0;
  dRx[0] = 0.0;
  dRy[0] = 0.0;
  dRz[0] = 0.0;
  if (lmax >= 1) {
    R[1] = y;  dRx[1] = 0.0; dRy[1] = 1.0; dRz[1] = 0.0;
    R[2] = z;  dRx[2] = 0.0; dRy[2] = 0.0; dRz[2] = 1.0;
    R[3] = x;  dRx[3] = 1.0; dRy[3] = 0.0; dRz[3] = 0.0;
  }
  for (int l = 2; l <= lmax; ++l) {
    const double cl = sqrt(static_cast<double>(2 * l - 1) / static_cast<double>(2 * l));
    const int ip = lm_idx(l - 1, l - 1);
    const int im = lm_idx(l - 1, -(l - 1));
    const int op = lm_idx(l, l);
    const int om = lm_idx(l, -l);
    R[op] = cl * (x * R[ip] - y * R[im]);
    dRx[op] = cl * (R[ip] + x * dRx[ip] - y * dRx[im]);
    dRy[op] = cl * (x * dRy[ip] - R[im] - y * dRy[im]);
    dRz[op] = cl * (x * dRz[ip] - y * dRz[im]);

    R[om] = cl * (y * R[ip] + x * R[im]);
    dRx[om] = cl * (y * dRx[ip] + R[im] + x * dRx[im]);
    dRy[om] = cl * (R[ip] + y * dRy[ip] + x * dRy[im]);
    dRz[om] = cl * (y * dRz[ip] + x * dRz[im]);

    const double dl = sqrt(static_cast<double>(2 * l - 1));
    const int op1 = lm_idx(l, l - 1);
    const int om1 = lm_idx(l, -(l - 1));
    R[op1] = dl * z * R[ip];
    dRx[op1] = dl * z * dRx[ip];
    dRy[op1] = dl * z * dRy[ip];
    dRz[op1] = dl * (R[ip] + z * dRz[ip]);

    R[om1] = dl * z * R[im];
    dRx[om1] = dl * z * dRx[im];
    dRy[om1] = dl * z * dRy[im];
    dRz[om1] = dl * (R[im] + z * dRz[im]);

    const double a_l = static_cast<double>(2 * l - 1);
    for (int m = -(l - 2); m <= (l - 2); ++m) {
      const double denom = 1.0 / sqrt(static_cast<double>(l * l - m * m));
      const double b_lm = sqrt(static_cast<double>((l - 1) * (l - 1) - m * m));
      const int idx0 = lm_idx(l, m);
      const int idx1 = lm_idx(l - 1, m);
      const int idx2 = lm_idx(l - 2, m);
      R[idx0] = (a_l * z * R[idx1] - b_lm * r2 * R[idx2]) * denom;
      dRx[idx0] = (a_l * z * dRx[idx1] - b_lm * (2.0 * x * R[idx2] + r2 * dRx[idx2])) * denom;
      dRy[idx0] = (a_l * z * dRy[idx1] - b_lm * (2.0 * y * R[idx2] + r2 * dRy[idx2])) * denom;
      dRz[idx0] = (a_l * (R[idx1] + z * dRz[idx1]) - b_lm * (2.0 * z * R[idx2] + r2 * dRz[idx2])) * denom;
    }
  }
  for (int l = 0; l <= lmax; ++l) {
    const double norm = sqrt(static_cast<double>(2 * l + 1) / (4.0 * kPi));
    const int base = l * l;
    for (int k = 0; k < 2 * l + 1; ++k) {
      R[base + k] *= norm;
      dRx[base + k] *= norm;
      dRy[base + k] *= norm;
      dRz[base + k] *= norm;
    }
  }
}

// ========================================================================================================
// GtoPcm GPU kernels (SwIG C-PCM / COSMO / IEF-PCM / SS(V)PE)
// ========================================================================================================

// Safe erf(z)/r^3 - 2*zeta/(sqrt(pi)*r^2) * exp(-z^2) and its radial derivative factor (1/r)*d/dr.
__device__ __forceinline__ void pcm_kernel_factors(double r, double zeta, double& s_val, double& a1, double& da1_r) {
  const double z = zeta * r;
  if (z < 1e-3) {
    const double z2 = z * z;
    const double z4 = z2 * z2;
    const double z6 = z4 * z2;
    const double c = 2.0 * kInvSqrtPi * zeta;
    s_val = c * (1.0 - z2 / 3.0 + z4 / 10.0 - z6 / 42.0);
    const double zeta3 = zeta * zeta * zeta;
    a1 = (4.0 / 3.0) * kInvSqrtPi * zeta3 * (1.0 - 0.6 * z2 + (3.0 / 14.0) * z4 - z6 / 18.0);
    da1_r = 4.0 * kInvSqrtPi * zeta3 * zeta * zeta * (-0.4 + (2.0 / 7.0) * z2 - z4 / 9.0);
  } else {
    const double inv_r = 1.0 / r;
    const double inv_r2 = inv_r * inv_r;
    const double ez = exp(-z * z);
    s_val = erf(z) * inv_r;
    const double g = 2.0 * kInvSqrtPi * zeta * ez;
    a1 = (s_val - g) * inv_r2;
    da1_r = (-3.0 * a1 + 4.0 * kInvSqrtPi * zeta * zeta * zeta * ez) * inv_r2;
  }
}

__global__ LDFT_HIP_BOUNDS(kTile) void pcm_apply_S_kernel(int n, const double* coords, const double* zetas,
                                                          const double* s_diag, const double* x, double* y) {
  __shared__ double sh_c[kTile][3];
  __shared__ double sh_z[kTile];
  __shared__ double sh_x[kTile];

  const int i = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  double ci[3] = {0.0, 0.0, 0.0};
  double zi = 0.0, acc = 0.0;
  if (i < n) {
    ci[0] = coords[3 * i + 0];
    ci[1] = coords[3 * i + 1];
    ci[2] = coords[3 * i + 2];
    zi = zetas[i];
    acc = s_diag[i] * x[i];
  }
  const double zi2 = zi * zi;
  for (int j0 = 0; j0 < n; j0 += kTile) {
    const int j = j0 + tid;
    if (j < n) {
      sh_c[tid][0] = coords[3 * j + 0];
      sh_c[tid][1] = coords[3 * j + 1];
      sh_c[tid][2] = coords[3 * j + 2];
      sh_z[tid] = zetas[j];
      sh_x[tid] = x[j];
    }
    __syncthreads();
    if (i < n) {
      const int lim = (n - j0 < kTile) ? (n - j0) : kTile;
      for (int k = 0; k < lim; ++k) {
        const int gj = j0 + k;
        if (gj == i) continue;
        const double dx = ci[0] - sh_c[k][0];
        const double dy = ci[1] - sh_c[k][1];
        const double dz = ci[2] - sh_c[k][2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double zj = sh_z[k];
        const double zij = (zi * zj) * rsqrt(zi2 + zj * zj);
        const double z = zij * r;
        const double sij = (z < 1e-4) ? (2.0 * kInvSqrtPi * zij * (1.0 - z * z / 3.0 + z * z * z * z / 10.0))
                                      : (erf(z) / r);
        acc += sij * sh_x[k];
      }
    }
    __syncthreads();
  }
  if (i < n) y[i] = acc;
}

template <bool kTranspose>
__global__ LDFT_HIP_BOUNDS(kTile) void pcm_apply_D_kernel(int n, const double* coords, const double* normals,
                                                          const double* zetas, const double* d_diag, const double* x,
                                                          double* y) {
  __shared__ double sh_c[kTile][3];
  __shared__ double sh_n[kTile][3];
  __shared__ double sh_z[kTile];
  __shared__ double sh_x[kTile];

  const int i = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  double ci[3] = {0.0, 0.0, 0.0}, ni[3] = {0.0, 0.0, 0.0};
  double zi = 0.0, acc = 0.0;
  if (i < n) {
    ci[0] = coords[3 * i + 0];
    ci[1] = coords[3 * i + 1];
    ci[2] = coords[3 * i + 2];
    ni[0] = normals[3 * i + 0];
    ni[1] = normals[3 * i + 1];
    ni[2] = normals[3 * i + 2];
    zi = zetas[i];
    acc = d_diag[i] * x[i];
  }
  const double zi2 = zi * zi;
  for (int j0 = 0; j0 < n; j0 += kTile) {
    const int j = j0 + tid;
    if (j < n) {
      sh_c[tid][0] = coords[3 * j + 0];
      sh_c[tid][1] = coords[3 * j + 1];
      sh_c[tid][2] = coords[3 * j + 2];
      sh_n[tid][0] = normals[3 * j + 0];
      sh_n[tid][1] = normals[3 * j + 1];
      sh_n[tid][2] = normals[3 * j + 2];
      sh_z[tid] = zetas[j];
      sh_x[tid] = x[j];
    }
    __syncthreads();
    if (i < n) {
      const int lim = (n - j0 < kTile) ? (n - j0) : kTile;
      for (int k = 0; k < lim; ++k) {
        const int gj = j0 + k;
        if (gj == i) continue;
        // D_{ij} = a1 * ((r_i - r_j) . n_j); (D^T)_{ij} = D_{ji} = a1 * ((r_j - r_i) . n_i)
        const double dx = ci[0] - sh_c[k][0];
        const double dy = ci[1] - sh_c[k][1];
        const double dz = ci[2] - sh_c[k][2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double zj = sh_z[k];
        const double zij = (zi * zj) * rsqrt(zi2 + zj * zj);
        double s_val, a1, da1_r;
        pcm_kernel_factors(r, zij, s_val, a1, da1_r);
        double dot_n;
        if constexpr (!kTranspose) {
          dot_n = dx * sh_n[k][0] + dy * sh_n[k][1] + dz * sh_n[k][2];
        } else {
          dot_n = -(dx * ni[0] + dy * ni[1] + dz * ni[2]);
        }
        acc += (a1 * dot_n) * sh_x[k];
      }
    }
    __syncthreads();
  }
  if (i < n) y[i] = acc;
}

// Computes per-tessera gradient contributions g_tess[i, 0..2] (added to owner[i]) from:
//   -0.5 * (u1^T dS v1 + u2^T dS v2) + cD * (p1^T dD r1 + p2^T dD r2)
// For off-diagonal S_ij: dS_ij/dr_i = -a1 * (r_i - r_j), so g_i += +0.5 * (u1[i]*v1[j] + u1[j]*v1[i] + ...) * a1 * d_ij.
// For off-diagonal D_ij: g_i += cD * [p1[i]*r1[j] * grad_{d_ij} D_ij - p1[j]*r1[i] * grad_{d_ji} D_ji].
template <bool kHasD, bool kHasSecond>
__global__ LDFT_HIP_BOUNDS(kTile) void pcm_pair_grad_kernel(
    int n, const double* coords, const double* normals, const double* zetas, const double* u1, const double* v1,
    const double* u2, const double* v2, double cD, const double* p1, const double* r1, const double* p2,
    const double* r2, double* g_tess) {
  __shared__ double sh_c[kTile][3];
  __shared__ double sh_n[kTile][3];
  __shared__ double sh_z[kTile];
  __shared__ double sh_u1[kTile], sh_v1[kTile];
  __shared__ double sh_u2[kTile], sh_v2[kTile];
  __shared__ double sh_p1[kTile], sh_r1[kTile];
  __shared__ double sh_p2[kTile], sh_r2[kTile];

  const int i = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  double ci[3] = {0.0, 0.0, 0.0}, ni[3] = {0.0, 0.0, 0.0};
  double zi = 0.0, u1i = 0.0, v1i = 0.0, u2i = 0.0, v2i = 0.0;
  double p1i = 0.0, r1i = 0.0, p2i = 0.0, r2i = 0.0;
  if (i < n) {
    ci[0] = coords[3 * i + 0];
    ci[1] = coords[3 * i + 1];
    ci[2] = coords[3 * i + 2];
    ni[0] = normals[3 * i + 0];
    ni[1] = normals[3 * i + 1];
    ni[2] = normals[3 * i + 2];
    zi = zetas[i];
    u1i = u1[i];
    v1i = v1[i];
    if constexpr (kHasSecond) {
      u2i = u2[i];
      v2i = v2[i];
    }
    if constexpr (kHasD) {
      p1i = p1[i];
      r1i = r1[i];
      if constexpr (kHasSecond) {
        p2i = p2[i];
        r2i = r2[i];
      }
    }
  }
  const double zi2 = zi * zi;
  double gi[3] = {0.0, 0.0, 0.0};

  for (int j0 = 0; j0 < n; j0 += kTile) {
    const int j = j0 + tid;
    if (j < n) {
      sh_c[tid][0] = coords[3 * j + 0];
      sh_c[tid][1] = coords[3 * j + 1];
      sh_c[tid][2] = coords[3 * j + 2];
      sh_n[tid][0] = normals[3 * j + 0];
      sh_n[tid][1] = normals[3 * j + 1];
      sh_n[tid][2] = normals[3 * j + 2];
      sh_z[tid] = zetas[j];
      sh_u1[tid] = u1[j];
      sh_v1[tid] = v1[j];
      if constexpr (kHasSecond) {
        sh_u2[tid] = u2[j];
        sh_v2[tid] = v2[j];
      }
      if constexpr (kHasD) {
        sh_p1[tid] = p1[j];
        sh_r1[tid] = r1[j];
        if constexpr (kHasSecond) {
          sh_p2[tid] = p2[j];
          sh_r2[tid] = r2[j];
        }
      }
    }
    __syncthreads();
    if (i < n) {
      const int lim = (n - j0 < kTile) ? (n - j0) : kTile;
      for (int k = 0; k < lim; ++k) {
        const int gj = j0 + k;
        if (gj == i) continue;
        const double dx = ci[0] - sh_c[k][0];
        const double dy = ci[1] - sh_c[k][1];
        const double dz = ci[2] - sh_c[k][2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double zj = sh_z[k];
        const double zij = (zi * zj) * rsqrt(zi2 + zj * zj);
        double s_val, a1, da1_r;
        pcm_kernel_factors(r, zij, s_val, a1, da1_r);

        // dS/dr_i = -a1 * (r_i - r_j), so -0.5 * (u_i v_j + u_j v_i) * dS/dr_i = +0.5 * (...) * a1 * d
        double ws = u1i * sh_v1[k] + sh_u1[k] * v1i;
        if constexpr (kHasSecond) ws += u2i * sh_v2[k] + sh_u2[k] * v2i;
        const double fs = 0.5 * ws * a1;
        gi[0] += fs * dx;
        gi[1] += fs * dy;
        gi[2] += fs * dz;

        if constexpr (kHasD) {
          // Term 1: (i, j) pair: cD * w_ij * (a1 * n_j + da1_r * (d . n_j) * d)
          double wij = p1i * sh_r1[k];
          double wji = sh_p1[k] * r1i;
          if constexpr (kHasSecond) {
            wij += p2i * sh_r2[k];
            wji += sh_p2[k] * r2i;
          }
          const double dnj = dx * sh_n[k][0] + dy * sh_n[k][1] + dz * sh_n[k][2];
          const double dni = dx * ni[0] + dy * ni[1] + dz * ni[2];
          // For (j, i), d_ji = -d, so grad_{r_i} D_ji = -grad_{d_ji} D_ji = -(a1 * n_i + da1_r * (-dni) * (-d))
          // = -a1 * n_i - da1_r * dni * d!
          const double c_ij = cD * wij;
          const double c_ji = cD * wji;
          const double fd = c_ij * da1_r * dnj - c_ji * da1_r * dni;
          gi[0] += c_ij * a1 * sh_n[k][0] - c_ji * a1 * ni[0] + fd * dx;
          gi[1] += c_ij * a1 * sh_n[k][1] - c_ji * a1 * ni[1] + fd * dy;
          gi[2] += c_ij * a1 * sh_n[k][2] - c_ji * a1 * ni[2] + fd * dz;
        }
      }
    }
    __syncthreads();
  }
  if (i < n) {
    g_tess[3 * i + 0] = gi[0];
    g_tess[3 * i + 1] = gi[1];
    g_tess[3 * i + 2] = gi[2];
  }
}

// ========================================================================================================
// GtoDdCosmo GPU AO evaluation & Becke weight derivative kernels (arbitrary l <= 6)
// ========================================================================================================

LDFT_HD inline int ncart_dd(int l) { return (l + 1) * (l + 2) / 2; }
LDFT_HD inline void cart_powers_dd(int l, int m, int& i, int& j, int& k) {
  int ii = l;
  while (m > l - ii) {
    m -= l - ii + 1;
    --ii;
  }
  i = ii;
  j = l - ii - m;
  k = m;
}

// Clean explicit AO value + optional gradient kernel (with explicit ncart stride for dphi_cart).
template <bool kNeedGrad>
__global__ LDFT_HIP_BOUNDS(128) void eval_ao_cart_kernel(
    const Shell* shells, const double* exps, const double* coefs, int nshell, int ncart_tot, const double* g_coords,
    int g0, int npts, double* phi_cart, double* dphi_cart) {
  const int g = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (g >= npts) return;
  const double gx = g_coords[3 * (g0 + g) + 0];
  const double gy = g_coords[3 * (g0 + g) + 1];
  const double gz = g_coords[3 * (g0 + g) + 2];
  const i64 npts64 = static_cast<i64>(npts);
  const i64 mat_stride = npts64 * ncart_tot;

  for (int sh = 0; sh < nshell; ++sh) {
    const Shell A = shells[sh];
    const double dx = gx - A.center[0];
    const double dy = gy - A.center[1];
    const double dz = gz - A.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double rad = 0.0, drad = 0.0;
    for (int p = 0; p < A.nprim; ++p) {
      const double al = exps[A.prim + p];
      const double ex = -al * r2;
      if (ex < -45.0) continue;
      const double c_e = coefs[A.prim + p] * exp(ex);
      rad += c_e;
      if constexpr (kNeedGrad) drad -= 2.0 * al * c_e;
    }
    rad *= A.fac;
    if constexpr (kNeedGrad) drad *= A.fac;
    const int l = A.l, na = ncart_dd(l);
    if (rad == 0.0 && (!kNeedGrad || drad == 0.0)) {
      for (int m = 0; m < na; ++m) {
        const i64 idx = g + npts64 * (A.cart + m);
        phi_cart[idx] = 0.0;
        if constexpr (kNeedGrad) {
          dphi_cart[0 * mat_stride + idx] = 0.0;
          dphi_cart[1 * mat_stride + idx] = 0.0;
          dphi_cart[2 * mat_stride + idx] = 0.0;
        }
      }
      continue;
    }
    double px[kExtMaxL + 1], py[kExtMaxL + 1], pz[kExtMaxL + 1];
    px[0] = 1.0;
    py[0] = 1.0;
    pz[0] = 1.0;
    for (int k = 1; k <= l; ++k) {
      px[k] = px[k - 1] * dx;
      py[k] = py[k - 1] * dy;
      pz[k] = pz[k - 1] * dz;
    }
    for (int m = 0; m < na; ++m) {
      int ix, iy, iz;
      cart_powers_dd(l, m, ix, iy, iz);
      const double poly = px[ix] * py[iy] * pz[iz];
      const i64 idx = g + npts64 * (A.cart + m);
      phi_cart[idx] = poly * rad;
      if constexpr (kNeedGrad) {
        dphi_cart[0 * mat_stride + idx] =
            (ix > 0 ? static_cast<double>(ix) * px[ix - 1] * py[iy] * pz[iz] * rad : 0.0) + poly * dx * drad;
        dphi_cart[1 * mat_stride + idx] =
            (iy > 0 ? static_cast<double>(iy) * px[ix] * py[iy - 1] * pz[iz] * rad : 0.0) + poly * dy * drad;
        dphi_cart[2 * mat_stride + idx] =
            (iz > 0 ? static_cast<double>(iz) * px[ix] * py[iy] * pz[iz - 1] * rad : 0.0) + poly * dz * drad;
      }
    }
  }
}

__device__ __forceinline__ void dd_becke_s(double nu, double& s, double& ds) {
  const double p0 = nu;
  const double p1 = 0.5 * (3.0 - p0 * p0) * p0;
  const double p2 = 0.5 * (3.0 - p1 * p1) * p1;
  const double p3 = 0.5 * (3.0 - p2 * p2) * p2;
  s = 0.5 * (1.0 - p3);
  ds = -0.5 * (27.0 / 8.0) * (1.0 - p2 * p2) * (1.0 - p1 * p1) * (1.0 - p0 * p0);
}

// Zero-atomic per-block Becke weight gradient kernel: each block writes its partial 3*natm sum to blk_grad.
__global__ LDFT_HIP_BOUNDS(128) void dd_becke_grad_kernel(
    int npts, const double* g_coords, const int* owner, const double* vol, const double* f, int natm,
    const double* R, const double* rinv, const double* ra, double* blk_grad) {
  const int tid = static_cast<int>(threadIdx.x);
  const int g = static_cast<int>(blockIdx.x) * 128 + tid;
  const int own = (g < npts) ? owner[g] : -1;
  extern __shared__ double sg[];  // 3 * natm doubles
  for (int i = tid; i < 3 * natm; i += 128) sg[i] = 0.0;
  __syncthreads();

  // Compute P_b and z once per point, then accumulate into block-shared sg safely
  // Note: to completely avoid hot FP64 atomicAdd, each block writes per-atom sum via warp-serialized or per-atom pass.
  if (own >= 0 && f[g] != 0.0 && vol[g] != 0.0) {
    const double r[3] = {g_coords[3 * g + 0], g_coords[3 * g + 1], g_coords[3 * g + 2]};
    auto dist = [&](int b) {
      const double dx = r[0] - R[3 * b + 0], dy = r[1] - R[3 * b + 1], dz = r[2] - R[3 * b + 2];
      return sqrt(dx * dx + dy * dy + dz * dz);
    };
    auto partition = [&](int b, double db) {
      double p = 1.0;
      for (int c = 0; c < natm && p != 0.0; ++c) {
        if (c == b) continue;
        const double mu = (db - dist(c)) * rinv[b * natm + c];
        double s, ds;
        dd_becke_s(mu + ra[b * natm + c] * (1.0 - mu * mu), s, ds);
        p *= s;
      }
      return p;
    };
    double z = 0.0, pown = 0.0;
    for (int b = 0; b < natm; ++b) {
      const double p = partition(b, dist(b));
      z += p;
      if (b == own) pown = p;
    }
    if (z > 0.0) {
      const double fv = f[g] * vol[g];
      double gown[3] = {0.0, 0.0, 0.0};
      for (int b = 0; b < natm; ++b) {
        const double db = dist(b);
        const double pb = partition(b, db);
        const double cb = fv * ((b == own ? 1.0 : 0.0) - pown / z) / z * pb;
        if (cb == 0.0) continue;
        const double ib = db > 0.0 ? 1.0 / db : 0.0;
        const double eb[3] = {(r[0] - R[3 * b + 0]) * ib, (r[1] - R[3 * b + 1]) * ib, (r[2] - R[3 * b + 2]) * ib};
        double gb[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < natm; ++c) {
          if (c == b) continue;
          const double dc = dist(c), rbc = rinv[b * natm + c], a = ra[b * natm + c];
          const double mu = (db - dc) * rbc;
          double s, ds;
          dd_becke_s(mu + a * (1.0 - mu * mu), s, ds);
          if (s <= 0.0) continue;
          const double k = cb * ds * (1.0 - 2.0 * a * mu) / s;
          const double ic = dc > 0.0 ? 1.0 / dc : 0.0;
          for (int x = 0; x < 3; ++x) {
            const double ec = (r[x] - R[3 * c + x]) * ic;
            const double rr = (R[3 * b + x] - R[3 * c + x]) * (db - dc) * rbc * rbc * rbc;
            const double dmb = -eb[x] * rbc - rr;
            const double dmc = ec * rbc + rr;
            gown[x] += k * (eb[x] - ec) * rbc;
            gb[x] += k * dmb;
            atomicAdd(&sg[3 * c + x], k * dmc);
          }
        }
        for (int x = 0; x < 3; ++x) atomicAdd(&sg[3 * b + x], gb[x]);
      }
      for (int x = 0; x < 3; ++x) atomicAdd(&sg[3 * own + x], gown[x]);
    }
  }
  __syncthreads();
  double* out = blk_grad + static_cast<i64>(blockIdx.x) * (3 * natm);
  for (int i = tid; i < 3 * natm; i += 128) out[i] = sg[i];
}

// ========================================================================================================
// GtoPe GPU kernels (Variational Thole-damped induced dipoles, Olsen/Aidas/Kongsted 2010; Thole 1981)
// ========================================================================================================

// Exponential Thole damping factors lambda_3(v), lambda_5(v), lambda_7(v) for v = a * r / (alpha_i alpha_j)^(1/6):
//   lambda_3 = 1 - (1 + v + v^2/2) exp(-v)
//   lambda_5 = 1 - (1 + v + v^2/2 + v^3/6) exp(-v)
//   lambda_7 = 1 - (1 + v + v^2/2 + v^3/6 + v^4/30) exp(-v)
__device__ __forceinline__ void thole_lambdas_exact(double v, double& l3, double& l5, double& l7) {
  if (v < 1e-3) {
    const double v2 = v * v;
    const double v3 = v2 * v;
    const double v4 = v3 * v;
    const double v5 = v4 * v;
    l3 = v3 * (1.0 / 6.0 - v / 8.0 + v2 / 20.0);
    l5 = v4 * (1.0 / 24.0 - v / 30.0 + v2 / 72.0);
    l7 = v5 * (1.0 / 120.0 - v / 144.0);
  } else {
    const double ev = exp(-v);
    const double p2 = 0.5 * v * v;
    const double p3 = (1.0 / 6.0) * v * v * v;
    const double p4 = (1.0 / 30.0) * v * v * v * v;
    l3 = 1.0 - (1.0 + v + p2) * ev;
    l5 = 1.0 - (1.0 + v + p2 + p3) * ev;
    l7 = 1.0 - (1.0 + v + p2 + p3 + p4) * ev;
  }
}

// Tiled permanent MM-MM electric field E_perm[a, 0..2] from charges and permanent dipoles of other sites.
__global__ LDFT_HIP_BOUNDS(kTile) void pe_eperm_kernel(
    int n, const double* coords, const double* charges, const double* perm_dip, const double* alpha_iso,
    const int* mol_ids, double thole_a, bool damp_perm, double* e_perm) {
  __shared__ double sh_c[kTile][3];
  __shared__ double sh_q[kTile];
  __shared__ double sh_p[kTile][3];
  __shared__ double sh_a[kTile];
  __shared__ int sh_m[kTile];

  const int i = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  double ci[3] = {0.0, 0.0, 0.0}, ai = 0.0;
  int mi = -1;
  if (i < n) {
    ci[0] = coords[3 * i + 0];
    ci[1] = coords[3 * i + 1];
    ci[2] = coords[3 * i + 2];
    ai = alpha_iso[i];
    mi = mol_ids ? mol_ids[i] : -1;
  }
  double ei[3] = {0.0, 0.0, 0.0};
  for (int j0 = 0; j0 < n; j0 += kTile) {
    const int j = j0 + tid;
    if (j < n) {
      sh_c[tid][0] = coords[3 * j + 0];
      sh_c[tid][1] = coords[3 * j + 1];
      sh_c[tid][2] = coords[3 * j + 2];
      sh_q[tid] = charges ? charges[j] : 0.0;
      sh_p[tid][0] = perm_dip ? perm_dip[3 * j + 0] : 0.0;
      sh_p[tid][1] = perm_dip ? perm_dip[3 * j + 1] : 0.0;
      sh_p[tid][2] = perm_dip ? perm_dip[3 * j + 2] : 0.0;
      sh_a[tid] = alpha_iso[j];
      sh_m[tid] = mol_ids ? mol_ids[j] : -1;
    }
    __syncthreads();
    if (i < n && ai > 1e-12) {
      const int lim = (n - j0 < kTile) ? (n - j0) : kTile;
      for (int k = 0; k < lim; ++k) {
        const int gj = j0 + k;
        if (gj == i) continue;
        if (mi >= 0 && mi == sh_m[k]) continue;
        const double dx = ci[0] - sh_c[k][0];
        const double dy = ci[1] - sh_c[k][1];
        const double dz = ci[2] - sh_c[k][2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = sqrt(r2);
        const double inv_r = 1.0 / r;
        const double inv_r3 = inv_r * inv_r * inv_r;
        const double inv_r5 = inv_r3 * inv_r * inv_r;
        double l3 = 1.0, l5 = 1.0, l7 = 1.0;
        if (damp_perm && thole_a > 0.0) {
          const double aj = (sh_a[k] > 1e-12) ? sh_a[k] : ai;
          const double s = pow(ai * aj, 1.0 / 6.0);
          thole_lambdas_exact(thole_a * r / s, l3, l5, l7);
        }
        // E_q = +q_j * l3 * (r_i - r_j) / r^3
        const double fq = sh_q[k] * l3 * inv_r3;
        ei[0] += fq * dx;
        ei[1] += fq * dy;
        ei[2] += fq * dz;
        // E_p = T^(2) p_j = (3 * l5 * (p_j . d) / r^5) d - (l3 / r^3) p_j
        const double pd = sh_p[k][0] * dx + sh_p[k][1] * dy + sh_p[k][2] * dz;
        const double c5 = 3.0 * l5 * pd * inv_r5;
        const double c3 = l3 * inv_r3;
        ei[0] += c5 * dx - c3 * sh_p[k][0];
        ei[1] += c5 * dy - c3 * sh_p[k][1];
        ei[2] += c5 * dz - c3 * sh_p[k][2];
      }
    }
    __syncthreads();
  }
  if (i < n) {
    e_perm[3 * i + 0] = ei[0];
    e_perm[3 * i + 1] = ei[1];
    e_perm[3 * i + 2] = ei[2];
  }
}

// Matrix-free tiled A * mu = alpha^-1 mu - T_Thole mu (SPD for valid Thole damping).
__global__ LDFT_HIP_BOUNDS(kTile) void pe_apply_A_kernel(
    int n, const double* coords, const double* alpha_inv, const double* alpha_iso, const int* mol_ids, double thole_a,
    const double* mu, double* out) {
  __shared__ double sh_c[kTile][3];
  __shared__ double sh_m[kTile][3];
  __shared__ double sh_a[kTile];
  __shared__ int sh_id[kTile];

  const int i = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  double ci[3] = {0.0, 0.0, 0.0}, ai = 0.0;
  int mi = -1;
  double res[3] = {0.0, 0.0, 0.0};
  if (i < n) {
    ci[0] = coords[3 * i + 0];
    ci[1] = coords[3 * i + 1];
    ci[2] = coords[3 * i + 2];
    ai = alpha_iso[i];
    mi = mol_ids ? mol_ids[i] : -1;
    if (ai > 1e-12) {
      const double mx = mu[3 * i + 0], my = mu[3 * i + 1], mz = mu[3 * i + 2];
      const double* inv = alpha_inv + 6 * i;
      res[0] = inv[0] * mx + inv[1] * my + inv[2] * mz;
      res[1] = inv[1] * mx + inv[3] * my + inv[4] * mz;
      res[2] = inv[2] * mx + inv[4] * my + inv[5] * mz;
    } else {
      res[0] = mu[3 * i + 0];
      res[1] = mu[3 * i + 1];
      res[2] = mu[3 * i + 2];
    }
  }

  for (int j0 = 0; j0 < n; j0 += kTile) {
    const int j = j0 + tid;
    if (j < n) {
      sh_c[tid][0] = coords[3 * j + 0];
      sh_c[tid][1] = coords[3 * j + 1];
      sh_c[tid][2] = coords[3 * j + 2];
      sh_m[tid][0] = mu[3 * j + 0];
      sh_m[tid][1] = mu[3 * j + 1];
      sh_m[tid][2] = mu[3 * j + 2];
      sh_a[tid] = alpha_iso[j];
      sh_id[tid] = mol_ids ? mol_ids[j] : -1;
    }
    __syncthreads();
    if (i < n && ai > 1e-12) {
      const int lim = (n - j0 < kTile) ? (n - j0) : kTile;
      for (int k = 0; k < lim; ++k) {
        const int gj = j0 + k;
        if (gj == i || sh_a[k] <= 1e-12) continue;
        if (mi >= 0 && mi == sh_id[k]) continue;
        const double dx = ci[0] - sh_c[k][0];
        const double dy = ci[1] - sh_c[k][1];
        const double dz = ci[2] - sh_c[k][2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double inv_r = 1.0 / r;
        const double inv_r3 = inv_r * inv_r * inv_r;
        const double inv_r5 = inv_r3 * inv_r * inv_r;
        double l3 = 1.0, l5 = 1.0, l7 = 1.0;
        if (thole_a > 0.0) {
          const double s = pow(ai * sh_a[k], 1.0 / 6.0);
          thole_lambdas_exact(thole_a * r / s, l3, l5, l7);
        }
        const double md = sh_m[k][0] * dx + sh_m[k][1] * dy + sh_m[k][2] * dz;
        const double c5 = 3.0 * l5 * md * inv_r5;
        const double c3 = l3 * inv_r3;
        // Subtract T_ij mu_j
        res[0] -= (c5 * dx - c3 * sh_m[k][0]);
        res[1] -= (c5 * dy - c3 * sh_m[k][1]);
        res[2] -= (c5 * dz - c3 * sh_m[k][2]);
      }
    }
    __syncthreads();
  }
  if (i < n) {
    out[3 * i + 0] = res[0];
    out[3 * i + 1] = res[1];
    out[3 * i + 2] = res[2];
  }
}

// Exact variational MM nuclear gradient for GtoPe:
//   dE/dR_i = -q_i E_QM_i + H_QM_i (p_i + mu_i)
//           - 0.5 * sum_{j != i} mu_i^T (grad_i T_ij) mu_j - 0.5 * sum_{j != i} mu_j^T (grad_i T_ji) mu_i
//           - sum_{j != i} [ mu_i . (grad_i E_perm(i <- j)) + mu_j . (grad_i E_perm(j <- i)) ]
__global__ LDFT_HIP_BOUNDS(kTile) void pe_grad_mm_kernel(
    int n, const double* coords, const double* charges, const double* perm_dip, const double* alpha_iso,
    const int* mol_ids, double thole_a, bool damp_perm, const double* mu, const double* e_qm, const double* hess_qm,
    double* grad_mm) {
  __shared__ double sh_c[kTile][3];
  __shared__ double sh_q[kTile];
  __shared__ double sh_p[kTile][3];
  __shared__ double sh_m[kTile][3];
  __shared__ double sh_a[kTile];
  __shared__ int sh_id[kTile];

  const int i = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  double ci[3] = {0.0, 0.0, 0.0}, pi[3] = {0.0, 0.0, 0.0}, mui[3] = {0.0, 0.0, 0.0};
  double qi = 0.0, ai = 0.0;
  int mi = -1;
  double gi[3] = {0.0, 0.0, 0.0};

  if (i < n) {
    ci[0] = coords[3 * i + 0];
    ci[1] = coords[3 * i + 1];
    ci[2] = coords[3 * i + 2];
    qi = charges ? charges[i] : 0.0;
    pi[0] = perm_dip ? perm_dip[3 * i + 0] : 0.0;
    pi[1] = perm_dip ? perm_dip[3 * i + 1] : 0.0;
    pi[2] = perm_dip ? perm_dip[3 * i + 2] : 0.0;
    mui[0] = mu[3 * i + 0];
    mui[1] = mu[3 * i + 1];
    mui[2] = mu[3 * i + 2];
    ai = alpha_iso[i];
    mi = mol_ids ? mol_ids[i] : -1;

    // Direct QM-MM gradient: -q_i E_QM_i + H_QM_i (p_i + mu_i)
    if (e_qm) {
      gi[0] -= qi * e_qm[3 * i + 0];
      gi[1] -= qi * e_qm[3 * i + 1];
      gi[2] -= qi * e_qm[3 * i + 2];
    }
    if (hess_qm) {
      const double tx = pi[0] + mui[0], ty = pi[1] + mui[1], tz = pi[2] + mui[2];
      const double* h = hess_qm + 6 * i;
      gi[0] += h[0] * tx + h[1] * ty + h[2] * tz;
      gi[1] += h[1] * tx + h[3] * ty + h[4] * tz;
      gi[2] += h[2] * tx + h[4] * ty + h[5] * tz;
    }
  }

  for (int j0 = 0; j0 < n; j0 += kTile) {
    const int j = j0 + tid;
    if (j < n) {
      sh_c[tid][0] = coords[3 * j + 0];
      sh_c[tid][1] = coords[3 * j + 1];
      sh_c[tid][2] = coords[3 * j + 2];
      sh_q[tid] = charges ? charges[j] : 0.0;
      sh_p[tid][0] = perm_dip ? perm_dip[3 * j + 0] : 0.0;
      sh_p[tid][1] = perm_dip ? perm_dip[3 * j + 1] : 0.0;
      sh_p[tid][2] = perm_dip ? perm_dip[3 * j + 2] : 0.0;
      sh_m[tid][0] = mu[3 * j + 0];
      sh_m[tid][1] = mu[3 * j + 1];
      sh_m[tid][2] = mu[3 * j + 2];
      sh_a[tid] = alpha_iso[j];
      sh_id[tid] = mol_ids ? mol_ids[j] : -1;
    }
    __syncthreads();
    if (i < n) {
      const int lim = (n - j0 < kTile) ? (n - j0) : kTile;
      for (int k = 0; k < lim; ++k) {
        const int gj = j0 + k;
        if (gj == i) continue;
        if (mi >= 0 && mi == sh_id[k]) continue;
        const double dx = ci[0] - sh_c[k][0];
        const double dy = ci[1] - sh_c[k][1];
        const double dz = ci[2] - sh_c[k][2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double inv_r = 1.0 / r;
        const double inv_r3 = inv_r * inv_r * inv_r;
        const double inv_r5 = inv_r3 * inv_r * inv_r;
        const double inv_r7 = inv_r5 * inv_r * inv_r;

        // 1. Induced-induced: -mu_i^T (grad_d T_ij) mu_j  (factor 2 * 0.5 = 1 since both (i,j) and (j,i) depend on r_i)
        if (ai > 1e-12 && sh_a[k] > 1e-12) {
          double l3 = 1.0, l5 = 1.0, l7 = 1.0;
          if (thole_a > 0.0) {
            const double s = pow(ai * sh_a[k], 1.0 / 6.0);
            thole_lambdas_exact(thole_a * r / s, l3, l5, l7);
          }
          const double mi_d = mui[0] * dx + mui[1] * dy + mui[2] * dz;
          const double mj_d = sh_m[k][0] * dx + sh_m[k][1] * dy + sh_m[k][2] * dz;
          const double mi_mj = mui[0] * sh_m[k][0] + mui[1] * sh_m[k][1] + mui[2] * sh_m[k][2];
          // grad_d (mu_i^T T mu_j) = 3*l5/r^5 * (mj_d * mu_i + mi_d * mu_j + mi_mj * d) - 15*l7/r^7 * mi_d * mj_d * d
          const double c5 = 3.0 * l5 * inv_r5;
          const double c7 = 15.0 * l7 * inv_r7 * mi_d * mj_d;
          gi[0] -= c5 * (mj_d * mui[0] + mi_d * sh_m[k][0] + mi_mj * dx) - c7 * dx;
          gi[1] -= c5 * (mj_d * mui[1] + mi_d * sh_m[k][1] + mi_mj * dy) - c7 * dy;
          gi[2] -= c5 * (mj_d * mui[2] + mi_d * sh_m[k][2] + mi_mj * dz) - c7 * dz;
        }

        // 2. Permanent-induced:
        //   E_pi = -mu_i . E_perm(i <- j) - mu_j . E_perm(j <- i)
        //   (a) term -mu_i . E_perm(i <- j) when ai > 1e-12
        if (ai > 1e-12) {
          double l3 = 1.0, l5 = 1.0, l7 = 1.0;
          if (damp_perm && thole_a > 0.0) {
            const double aj_eff = (sh_a[k] > 1e-12) ? sh_a[k] : ai;
            const double s = pow(ai * aj_eff, 1.0 / 6.0);
            thole_lambdas_exact(thole_a * r / s, l3, l5, l7);
          }
          // Charge j polarizing mu_i: -mu_i . (q_j l3 d / r^3) -> grad_d = -q_j * (l3/r^3 * mu_i - 3*l5/r^5 * (mu_i.d) d)
          const double qj = sh_q[k];
          if (qj != 0.0) {
            const double mi_d = mui[0] * dx + mui[1] * dy + mui[2] * dz;
            const double c3 = qj * l3 * inv_r3;
            const double c5 = 3.0 * qj * l5 * mi_d * inv_r5;
            gi[0] -= c3 * mui[0] - c5 * dx;
            gi[1] -= c3 * mui[1] - c5 * dy;
            gi[2] -= c3 * mui[2] - c5 * dz;
          }
          // Perm dipole j polarizing mu_i: -mu_i^T T p_j
          const double pj0 = sh_p[k][0], pj1 = sh_p[k][1], pj2 = sh_p[k][2];
          if (pj0 != 0.0 || pj1 != 0.0 || pj2 != 0.0) {
            const double mi_d = mui[0] * dx + mui[1] * dy + mui[2] * dz;
            const double pj_d = pj0 * dx + pj1 * dy + pj2 * dz;
            const double mi_pj = mui[0] * pj0 + mui[1] * pj1 + mui[2] * pj2;
            const double c5 = 3.0 * l5 * inv_r5;
            const double c7 = 15.0 * l7 * inv_r7 * mi_d * pj_d;
            gi[0] -= c5 * (pj_d * mui[0] + mi_d * pj0 + mi_pj * dx) - c7 * dx;
            gi[1] -= c5 * (pj_d * mui[1] + mi_d * pj1 + mi_pj * dy) - c7 * dy;
            gi[2] -= c5 * (pj_d * mui[2] + mi_d * pj2 + mi_pj * dz) - c7 * dz;
          }
        }
        //   (b) term -mu_j . E_perm(j <- i) when sh_a[k] > 1e-12 (note d_ji = -d, so grad_{r_i} = -grad_{d_ji}!)
        if (sh_a[k] > 1e-12) {
          double l3 = 1.0, l5 = 1.0, l7 = 1.0;
          if (damp_perm && thole_a > 0.0) {
            const double ai_eff = (ai > 1e-12) ? ai : sh_a[k];
            const double s = pow(ai_eff * sh_a[k], 1.0 / 6.0);
            thole_lambdas_exact(thole_a * r / s, l3, l5, l7);
          }
          // Charge i polarizing mu_j: -mu_j . (q_i l3 (-d) / r^3) = +q_i l3 (mu_j . d) / r^3
          // grad_d = +q_i * (l3/r^3 * mu_j - 3*l5/r^5 * (mu_j.d) d)
          if (qi != 0.0) {
            const double mj_d = sh_m[k][0] * dx + sh_m[k][1] * dy + sh_m[k][2] * dz;
            const double c3 = qi * l3 * inv_r3;
            const double c5 = 3.0 * qi * l5 * mj_d * inv_r5;
            gi[0] += c3 * sh_m[k][0] - c5 * dx;
            gi[1] += c3 * sh_m[k][1] - c5 * dy;
            gi[2] += c3 * sh_m[k][2] - c5 * dz;
          }
          // Perm dipole i polarizing mu_j: -mu_j^T T p_i (even in d -> same formula as above!)
          if (pi[0] != 0.0 || pi[1] != 0.0 || pi[2] != 0.0) {
            const double mj_d = sh_m[k][0] * dx + sh_m[k][1] * dy + sh_m[k][2] * dz;
            const double pi_d = pi[0] * dx + pi[1] * dy + pi[2] * dz;
            const double mj_pi = sh_m[k][0] * pi[0] + sh_m[k][1] * pi[1] + sh_m[k][2] * pi[2];
            const double c5 = 3.0 * l5 * inv_r5;
            const double c7 = 15.0 * l7 * inv_r7 * mj_d * pi_d;
            gi[0] -= c5 * (pi_d * sh_m[k][0] + mj_d * pi[0] + mj_pi * dx) - c7 * dx;
            gi[1] -= c5 * (pi_d * sh_m[k][1] + mj_d * pi[1] + mj_pi * dy) - c7 * dy;
            gi[2] -= c5 * (pi_d * sh_m[k][2] + mj_d * pi[2] + mj_pi * dz) - c7 * dz;
          }
        }
      }
    }
    __syncthreads();
  }
  if (i < n) {
    grad_mm[3 * i + 0] = gi[0];
    grad_mm[3 * i + 1] = gi[1];
    grad_mm[3 * i + 2] = gi[2];
  }
}

// Host small linear solve A x = b (Gaussian elimination with partial pivoting, n <= 32).
void solve_small_dense(int n, std::vector<double> A, std::vector<double>& b) {
  for (int i = 0; i < n; ++i) {
    int piv = i;
    double best = std::fabs(A[i * n + i]);
    for (int r = i + 1; r < n; ++r) {
      if (std::fabs(A[r * n + i]) > best) {
        best = std::fabs(A[r * n + i]);
        piv = r;
      }
    }
    if (piv != i) {
      for (int c = i; c < n; ++c) std::swap(A[i * n + c], A[piv * n + c]);
      std::swap(b[i], b[piv]);
    }
    const double diag = A[i * n + i];
    if (std::fabs(diag) < 1e-30) continue;
    for (int r = i + 1; r < n; ++r) {
      const double f = A[r * n + i] / diag;
      for (int c = i + 1; c < n; ++c) A[r * n + c] -= f * A[i * n + c];
      b[r] -= f * b[i];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int c = i + 1; c < n; ++c) s -= A[i * n + c] * b[c];
    b[i] = (std::fabs(A[i * n + i]) > 1e-30) ? (s / A[i * n + i]) : 0.0;
  }
}

// Host ddCOSMO smooth switching function chi_eta(t) and its derivative chi'_eta(t) (Lipparini et al. 2013 JCTC 9, 3637).
inline void dd_switch_chi(double t, double eta, double& chi, double& dchi) {
  if (t <= 1.0 - eta) {
    chi = 1.0;
    dchi = 0.0;
  } else if (t >= 1.0) {
    chi = 0.0;
    dchi = 0.0;
  } else {
    const double s = (1.0 - t) / eta;
    chi = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
    dchi = -(30.0 / eta) * s * s * (1.0 - s) * (1.0 - s);
  }
}

// SwIG switching function h(d) and h'(d) (Lange & Herbert 2010 Eq. 3.19).
LDFT_HD inline void swig_h(double d, double& h, double& dh) {
  if (d < 1e-8) {
    h = 0.0;
    dh = 0.0;
  } else if (d >= 1.0) {
    h = 1.0;
    dh = 0.0;
  } else {
    const double d2 = d * d;
    h = d2 * d * (10.0 - 15.0 * d + 6.0 * d2);
    dh = 30.0 * d2 * (1.0 - d) * (1.0 - d);
  }
}

}  // namespace

// ========================================================================================================
// GtoExtBasis
// ========================================================================================================

GtoExtBasis::~GtoExtBasis() { release(); }

void GtoExtBasis::release() {
  if (dev_) dev_->sync();
  dev_free(d_shells_);
  dev_free(d_exps_);
  dev_free(d_coefs_);
  dev_free(d_c2s_);
  dev_free(d_shell_atom_);
  dev_free(d_pa_);
  dev_free(d_pb_);
  dev_free(d_pa2_);
  dev_free(d_pb2_);
  view_ = {};
  pairs_ = {};
  pairs_2c_ = {};
  dev_ = nullptr;
}

void GtoExtBasis::init(Device& dev, const HostBasis& hb, const std::vector<int>& shell_atom, bool build_pairs) {
  release();
  dev_ = &dev;
  host_ = hb;
  int nc = 0;
  for (auto& sh : host_.shells) {
    sh.cart = nc;
    nc += (sh.l + 1) * (sh.l + 2) / 2;
  }
  const int nsh = static_cast<int>(host_.shells.size());
  const int ns = host_.nsph;
  // External-potential GEMMs consume the dense column-major transform.
  std::vector<double> c2s_col(static_cast<std::size_t>(nc) * ns);
  for (int s = 0; s < ns; ++s)
    for (int k = host_.offsets()[s]; k < host_.offsets()[s + 1]; ++k)
      c2s_col[host_.rows()[k] + static_cast<std::size_t>(s) * nc] = host_.val[k];

  d_shells_ = dev_upload_new(dev, host_.shells.data(), host_.shells.size());
  d_exps_ = dev_upload_new(dev, host_.exps.data(), host_.exps.size());
  d_coefs_ = dev_upload_new(dev, host_.coefs.data(), host_.coefs.size());
  d_c2s_ = dev_upload_new(dev, c2s_col.data(), c2s_col.size());
  if (!shell_atom.empty()) {
    LDFT_REQUIRE(static_cast<int>(shell_atom.size()) == nsh, "GtoExtBasis: shell_atom size mismatch");
    d_shell_atom_ = dev_upload_new(dev, shell_atom.data(), shell_atom.size());
  }
  view_.shells = d_shells_;
  view_.exps = d_exps_;
  view_.coefs = d_coefs_;
  view_.c2s = d_c2s_;
  view_.shell_atom = d_shell_atom_;
  view_.nshell = nsh;
  view_.ncart = nc;
  view_.nsph = ns;

  if (build_pairs) {
    std::vector<int> pa, pb, pa2, pb2;
    const int nsmall = build_ext_pairs(host_.shells, host_.exps, host_.coefs, false, pa, pb);
    const int nsmall2 = build_ext_pairs(host_.shells, host_.exps, host_.coefs, true, pa2, pb2);
    d_pa_ = dev_upload_new(dev, pa.data(), pa.size());
    d_pb_ = dev_upload_new(dev, pb.data(), pb.size());
    d_pa2_ = dev_upload_new(dev, pa2.data(), pa2.size());
    d_pb2_ = dev_upload_new(dev, pb2.data(), pb2.size());
    pairs_ = {d_pa_, d_pb_, static_cast<int>(pa.size()), nsmall};
    pairs_2c_ = {d_pa2_, d_pb2_, static_cast<int>(pa2.size()), nsmall2};
  }
}

// ========================================================================================================
// GtoPcm implementation
// ========================================================================================================

GtoPcm::~GtoPcm() { free_buffers(); }

void GtoPcm::free_buffers() {
  dev_.sync();
  dev_free(d_atom_coords_);
  dev_free(d_atom_charges_);
  dev_free(d_atom_radii_);
  dev_free(d_r_in_);
  dev_free(d_r_sw_);
  dev_free(d_coords_);
  dev_free(d_normals_);
  dev_free(d_zetas_);
  dev_free(d_weights_);
  dev_free(d_F_);
  dev_free(d_area_);
  dev_free(d_r_vdw_);
  dev_free(d_s_diag_);
  dev_free(d_d_diag_);
  dev_free(d_k_inv_);
  dev_free(d_owner_);
  dev_free(d_v_nuc_);
  dev_free(d_v_ext_);
  dev_free(d_phi_);
  dev_free(d_q_);
  dev_free(d_y_adj_);
  dev_free(d_q_sym_);
  npts_ = 0;
  natm_ = 0;
  has_guess_ = false;
}

void GtoPcm::setup(int natm, const double* atom_coords, const double* atom_charges, const double* atom_radii, int nleb,
                   const double* leb_xyz, const double* leb_w, double xi_leb, PcmMethod method, double eps,
                   int swig_mode) {
  free_buffers();
  LDFT_REQUIRE(natm > 0 && nleb > 0, "GtoPcm::setup: empty molecule or Lebedev grid");
  natm_ = natm;
  method_ = method;
  eps_ = eps;
  swig_mode_ = swig_mode;

  if (std::isinf(eps)) {
    f_eps_ = 1.0;
  } else if (method == PcmMethod::kCpcm) {
    f_eps_ = (eps - 1.0) / eps;
  } else if (method == PcmMethod::kCosmo) {
    f_eps_ = (eps - 1.0) / (eps + 0.5);
  } else {
    f_eps_ = (eps - 1.0) / (eps + 1.0);
  }

  // SwIG radial switching parameters (Lange & Herbert 2010 JCP 133, 244111)
  std::vector<double> r_sw(natm), r_in(natm);
  for (int J = 0; J < natm; ++J) {
    const double R = atom_radii[J];
    const double rsw = R * std::sqrt(14.0 / static_cast<double>(nleb));
    const double ratio = R / rsw;
    const double alpha = 0.5 + ratio - std::sqrt(ratio * ratio - 1.0 / 28.0);
    r_sw[J] = rsw;
    r_in[J] = R - alpha * rsw;
  }

  std::vector<double> coords, normals, zetas, weights, F, area, r_vdw, s_diag, d_diag, k_inv;
  std::vector<int> owner;
  coords.reserve(static_cast<std::size_t>(natm) * nleb * 3);

  for (int I = 0; I < natm; ++I) {
    const double RI = atom_radii[I];
    const double ax = atom_coords[3 * I + 0], ay = atom_coords[3 * I + 1], az = atom_coords[3 * I + 2];
    for (int n = 0; n < nleb; ++n) {
      const double nx = leb_xyz[3 * n + 0], ny = leb_xyz[3 * n + 1], nz = leb_xyz[3 * n + 2];
      const double w = leb_w[n];
      const double gx = ax + RI * nx, gy = ay + RI * ny, gz = az + RI * nz;
      const double xi = xi_leb / (RI * std::sqrt(w));

      double swf = 1.0;
      for (int J = 0; J < natm; ++J) {
        if (J == I) continue;
        const double dx = gx - atom_coords[3 * J + 0];
        const double dy = gy - atom_coords[3 * J + 1];
        const double dz = gz - atom_coords[3 * J + 2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        double fij = 1.0;
        if (swig_mode == 0) {
          double h, dh;
          swig_h((r - r_in[J]) / r_sw[J], h, dh);
          fij = h;
        } else {
          fij = 1.0 - 0.5 * (std::erf(xi * (atom_radii[J] - r)) + std::erf(xi * (atom_radii[J] + r)));
          if (fij < 1e-8) fij = 0.0;
        }
        swf *= fij;
        if (swf == 0.0) break;
      }
      if (w * swf <= 1e-16) continue;

      coords.push_back(gx);
      coords.push_back(gy);
      coords.push_back(gz);
      normals.push_back(nx);
      normals.push_back(ny);
      normals.push_back(nz);
      zetas.push_back(xi);
      weights.push_back(w);
      F.push_back(swf);
      const double ai = w * RI * RI * swf;
      area.push_back(ai);
      r_vdw.push_back(RI);
      owner.push_back(I);

      const double sii = xi * kSqrt2OverPi / swf;
      const double dii = -xi * kSqrt2OverPi / (2.0 * RI);
      s_diag.push_back(sii);
      d_diag.push_back(dii);
      double kii = sii;
      if (method == PcmMethod::kIefpcm || method == PcmMethod::kSsvpe) {
        kii = sii * (1.0 - (f_eps_ / (2.0 * kPi)) * dii * ai);
      }
      k_inv.push_back(1.0 / kii);
    }
  }
  npts_ = static_cast<int>(owner.size());
  LDFT_REQUIRE(npts_ > 0, "GtoPcm::setup: zero exposed cavity points");

  d_atom_coords_ = dev_upload_new(dev_, atom_coords, static_cast<std::size_t>(natm) * 3);
  d_atom_charges_ = dev_upload_new(dev_, atom_charges, static_cast<std::size_t>(natm));
  d_atom_radii_ = dev_upload_new(dev_, atom_radii, static_cast<std::size_t>(natm));
  d_r_in_ = dev_upload_new(dev_, r_in.data(), static_cast<std::size_t>(natm));
  d_r_sw_ = dev_upload_new(dev_, r_sw.data(), static_cast<std::size_t>(natm));

  d_coords_ = dev_upload_new(dev_, coords.data(), coords.size());
  d_normals_ = dev_upload_new(dev_, normals.data(), normals.size());
  d_zetas_ = dev_upload_new(dev_, zetas.data(), zetas.size());
  d_weights_ = dev_upload_new(dev_, weights.data(), weights.size());
  d_F_ = dev_upload_new(dev_, F.data(), F.size());
  d_area_ = dev_upload_new(dev_, area.data(), area.size());
  d_r_vdw_ = dev_upload_new(dev_, r_vdw.data(), r_vdw.size());
  d_s_diag_ = dev_upload_new(dev_, s_diag.data(), s_diag.size());
  d_d_diag_ = dev_upload_new(dev_, d_diag.data(), d_diag.size());
  d_k_inv_ = dev_upload_new(dev_, k_inv.data(), k_inv.size());
  d_owner_ = dev_upload_new(dev_, owner.data(), owner.size());

  d_v_nuc_ = dev_alloc<double>(npts_);
  d_phi_ = dev_alloc<double>(npts_);
  d_q_ = dev_alloc<double>(npts_);
  d_y_adj_ = dev_alloc<double>(npts_);
  d_q_sym_ = dev_alloc<double>(npts_);
  dev_.zero(d_q_, static_cast<std::size_t>(npts_) * sizeof(double));
  dev_.zero(d_y_adj_, static_cast<std::size_t>(npts_) * sizeof(double));

  // Precompute Gaussian-smeared nuclear electrostatic potential on cavity points:
  //   v_nuc[i] = sum_J Z_J * erf(zeta_i * |r_i - R_J|) / |r_i - R_J|
  const double* c = d_coords_;
  const double* zt = d_zetas_;
  const double* ac = d_atom_coords_;
  const double* az = d_atom_charges_;
  double* vn = d_v_nuc_;
  const int na = natm_;
  parallel_for(dev_, npts_, [=] __device__(i64 i) {
    const double xi = c[3 * i + 0], yi = c[3 * i + 1], zi = c[3 * i + 2];
    const double zeta = zt[i];
    double s = 0.0;
    for (int J = 0; J < na; ++J) {
      const double dx = xi - ac[3 * J + 0];
      const double dy = yi - ac[3 * J + 1];
      const double dz = zi - ac[3 * J + 2];
      const double r = sqrt(dx * dx + dy * dy + dz * dz);
      const double zz = zeta * r;
      const double v = (zz < 1e-4) ? (2.0 * kInvSqrtPi * zeta * (1.0 - zz * zz / 3.0)) : (erf(zz) / r);
      s += az[J] * v;
    }
    vn[i] = s;
  });
}

void GtoPcm::set_sites(int nsites, const double* coords, const double* charges, const double* dipoles,
                       const double* zetas) {
  LDFT_REQUIRE(npts_ > 0, "GtoPcm::set_sites: call setup() first");
  if (nsites <= 0) {
    dev_.sync();
    dev_free(d_v_ext_);
    return;
  }
  if (!d_v_ext_) d_v_ext_ = dev_alloc<double>(npts_);
  ArenaScope sc(dev_.arena());
  const auto up = [&](const double* host, i64 n) -> const double* {
    if (!host) return nullptr;
    double* d = dev_.arena().alloc<double>(n);
    dev_.upload(d, host, static_cast<std::size_t>(n) * sizeof(double));
    return d;
  };
  const double *x = up(coords, 3LL * nsites), *q = up(charges, nsites), *p = up(dipoles, 3LL * nsites),
               *za = up(zetas, nsites), *c = d_coords_, *zt = d_zetas_;
  // v_i = sum_a (q_a + p_a . grad_a) erf(z r) / r with 1 / z^2 = 1 / zeta_i^2 + 1 / zeta_a^2 (zeta_a = 0: point site)
  reduce_rows(dev_, npts_, nsites, [=] __device__(i64 i, i64 a) {
    const double dx = c[3 * i] - x[3 * a], dy = c[3 * i + 1] - x[3 * a + 1], dz = c[3 * i + 2] - x[3 * a + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double zi = zt[i], zs = za ? za[a] : 0.0;
    const double z = zs > 0.0 ? zi * zs / sqrt(zi * zi + zs * zs) : zi;
    const double zz2 = z * z * r2;
    double f, g;  // erf(z r) / r and -(d/dr of it) / r
    if (zz2 < 1e-4) {
      f = 2.0 * kInvSqrtPi * z * (1.0 - zz2 / 3.0 + zz2 * zz2 / 10.0);
      g = 4.0 * kInvSqrtPi * z * z * z * (1.0 / 3.0 - zz2 / 5.0 + zz2 * zz2 / 14.0);
    } else {
      const double r = sqrt(r2);
      f = erf(z * r) / r;
      g = (f - 2.0 * kInvSqrtPi * z * exp(-zz2)) / r2;
    }
    double v = q ? q[a] * f : 0.0;
    if (p) v += (p[3 * a] * dx + p[3 * a + 1] * dy + p[3 * a + 2] * dz) * g;
    return v;
  }, d_v_ext_);
  dev_.sync();
}

void GtoPcm::apply_S(const double* x, double* y) const {
  const int nb = (npts_ + kTile - 1) / kTile;
  pcm_apply_S_kernel<<<nb, kTile, 0, dev_.stream()>>>(npts_, d_coords_, d_zetas_, d_s_diag_, x, y);
  LDFT_CUDA(gpuGetLastError());
}

void GtoPcm::apply_D(const double* x, double* y, bool transpose) const {
  const int nb = (npts_ + kTile - 1) / kTile;
  if (transpose) {
    pcm_apply_D_kernel<true><<<nb, kTile, 0, dev_.stream()>>>(npts_, d_coords_, d_normals_, d_zetas_, d_d_diag_, x, y);
  } else {
    pcm_apply_D_kernel<false><<<nb, kTile, 0, dev_.stream()>>>(npts_, d_coords_, d_normals_, d_zetas_, d_d_diag_, x, y);
  }
  LDFT_CUDA(gpuGetLastError());
}

void GtoPcm::apply_K(const double* x, double* y, bool transpose) const {
  if (method_ == PcmMethod::kCpcm || method_ == PcmMethod::kCosmo) {
    apply_S(x, y);
    return;
  }
  ArenaScope sc(dev_.arena());
  double* t1 = dev_.arena().alloc<double>(npts_);
  double* t2 = dev_.arena().alloc<double>(npts_);
  const double* A = d_area_;
  const double c = f_eps_ / (2.0 * kPi);

  if (method_ == PcmMethod::kIefpcm) {
    if (!transpose) {
      // K x = S x - (f_eps / 2pi) D (A (S x))
      apply_S(x, t1);
      parallel_for(dev_, npts_, [=] __device__(i64 i) { t2[i] = A[i] * t1[i]; });
      apply_D(t2, y, false);
      parallel_for(dev_, npts_, [=] __device__(i64 i) { y[i] = t1[i] - c * y[i]; });
    } else {
      // K^T x = S x - (f_eps / 2pi) S (A (D^T x)) = S (x - (f_eps / 2pi) A (D^T x))
      apply_D(x, t1, true);
      parallel_for(dev_, npts_, [=] __device__(i64 i) { t2[i] = x[i] - c * A[i] * t1[i]; });
      apply_S(t2, y);
    }
  } else {
    // SS(V)PE: K = K^T = S - (f_eps / 4pi) (D A S + S A D^T)
    const double c2 = 0.5 * c;
    double* t3 = dev_.arena().alloc<double>(npts_);
    apply_S(x, t1);
    parallel_for(dev_, npts_, [=] __device__(i64 i) { t2[i] = A[i] * t1[i]; });
    apply_D(t2, t3, false);  // t3 = D A S x
    apply_D(x, t2, true);    // t2 = D^T x
    parallel_for(dev_, npts_, [=] __device__(i64 i) { t2[i] = A[i] * t2[i]; });
    apply_S(t2, y);          // y = S A D^T x
    parallel_for(dev_, npts_, [=] __device__(i64 i) { y[i] = t1[i] - c2 * (t3[i] + y[i]); });
  }
}

void GtoPcm::apply_R(const double* x, double* y, bool transpose) const {
  const double fe = f_eps_;
  if (method_ == PcmMethod::kCpcm || method_ == PcmMethod::kCosmo) {
    parallel_for(dev_, npts_, [=] __device__(i64 i) { y[i] = -fe * x[i]; });
    return;
  }
  ArenaScope sc(dev_.arena());
  double* t1 = dev_.arena().alloc<double>(npts_);
  const double* A = d_area_;
  const double inv2pi = 1.0 / (2.0 * kPi);
  if (!transpose) {
    // R x = -f_eps * (x - (1 / 2pi) D (A x))
    parallel_for(dev_, npts_, [=] __device__(i64 i) { t1[i] = A[i] * x[i]; });
    apply_D(t1, y, false);
    parallel_for(dev_, npts_, [=] __device__(i64 i) { y[i] = -fe * (x[i] - inv2pi * y[i]); });
  } else {
    // R^T x = -f_eps * (x - (1 / 2pi) A (D^T x))
    apply_D(x, t1, true);
    parallel_for(dev_, npts_, [=] __device__(i64 i) { y[i] = -fe * (x[i] - inv2pi * A[i] * t1[i]); });
  }
}

double GtoPcm::solve_cg(const double* rhs, double* x, double tol, int max_iter) {
  ArenaScope sc(dev_.arena());
  const int n = npts_;
  double* r = dev_.arena().alloc<double>(n);
  double* z = dev_.arena().alloc<double>(n);
  double* p = dev_.arena().alloc<double>(n);
  double* Ap = dev_.arena().alloc<double>(n);
  const double* minv = d_k_inv_;

  const double bnorm = std::max(gpu_nrm2(dev_, n, rhs), 1e-30);
  if (has_guess_) {
    apply_S(x, Ap);
    parallel_for(dev_, n, [=] __device__(i64 i) { r[i] = rhs[i] - Ap[i]; });
  } else {
    dev_.zero(x, static_cast<std::size_t>(n) * sizeof(double));
    dev_.copy(r, rhs, static_cast<std::size_t>(n) * sizeof(double));
  }
  double rnorm = gpu_nrm2(dev_, n, r);
  if (rnorm <= tol * bnorm) {
    last_iters_ = 0;
    last_res_ = rnorm / bnorm;
    return last_res_;
  }
  parallel_for(dev_, n, [=] __device__(i64 i) {
    z[i] = minv[i] * r[i];
    p[i] = z[i];
  });
  double rz = gpu_dot(dev_, n, r, z);
  int it = 0;
  for (; it < max_iter; ++it) {
    apply_S(p, Ap);
    const double pAp = gpu_dot(dev_, n, p, Ap);
    if (std::fabs(pAp) < 1e-30) break;
    const double alpha = rz / pAp;
    parallel_for(dev_, n, [=] __device__(i64 i) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    });
    rnorm = gpu_nrm2(dev_, n, r);
    if (rnorm <= tol * bnorm) {
      ++it;
      break;
    }
    parallel_for(dev_, n, [=] __device__(i64 i) { z[i] = minv[i] * r[i]; });
    const double rz_new = gpu_dot(dev_, n, r, z);
    const double beta = rz_new / rz;
    parallel_for(dev_, n, [=] __device__(i64 i) { p[i] = z[i] + beta * p[i]; });
    rz = rz_new;
  }
  last_iters_ = it;
  last_res_ = rnorm / bnorm;
  return last_res_;
}

// Right Jacobi-preconditioned restarted GMRES(30) for K x = rhs (or K^T x = rhs).
// Uses 2-pass Classical Gram-Schmidt (CGS2) via BLAS dgemv to replace O(j) sequential
// host-sync gpu_dot calls with 2 GEMV + 1 small download per pass (10-20x faster on GPU).
double GtoPcm::solve_gmres(const double* rhs, double* x, bool transpose, double tol, int max_iter) {
  ArenaScope sc(dev_.arena());
  const int n = npts_;
  constexpr int kRestart = 30;
  const int m = std::min(kRestart, std::max(1, n));
  double* V = dev_.arena().alloc<double>(static_cast<i64>(m + 1) * n);
  double* w = dev_.arena().alloc<double>(n);
  double* z = dev_.arena().alloc<double>(n);
  double* d_h = dev_.arena().alloc<double>(m + 1);
  const double* minv = d_k_inv_;

  const double bnorm = std::max(gpu_nrm2(dev_, n, rhs), 1e-30);
  if (!has_guess_) dev_.zero(x, static_cast<std::size_t>(n) * sizeof(double));

  std::vector<double> H((m + 1) * m, 0.0), cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0), h_col(m + 1, 0.0);
  int total_it = 0;
  double rel_res = 1.0;

  while (total_it < max_iter) {
    apply_K(x, w, transpose);
    parallel_for(dev_, n, [=] __device__(i64 i) { w[i] = rhs[i] - w[i]; });
    const double beta = gpu_nrm2(dev_, n, w);
    rel_res = beta / bnorm;
    if (rel_res <= tol) break;

    const double inv_beta = 1.0 / beta;
    double* v0 = V;
    parallel_for(dev_, n, [=] __device__(i64 i) { v0[i] = w[i] * inv_beta; });
    std::fill(H.begin(), H.end(), 0.0);
    std::fill(g.begin(), g.end(), 0.0);
    g[0] = beta;

    int j = 0;
    for (; j < m && total_it < max_iter; ++j, ++total_it) {
      const double* vj = V + static_cast<i64>(j) * n;
      parallel_for(dev_, n, [=] __device__(i64 i) { z[i] = minv[i] * vj[i]; });
      apply_K(z, w, transpose);

      // 2-pass BLAS CGS2 orthogonalization against V[:, 0..j]
      const int ncols = j + 1;
      for (int pass = 0; pass < 2; ++pass) {
        dgemm1(dev_, 'T', 'N', ncols, 1, n, 1.0, V, n, w, n, 0.0, d_h, ncols);
        dgemm1(dev_, 'N', 'N', n, 1, ncols, -1.0, V, n, d_h, ncols, 1.0, w, n);
        dev_.download(h_col.data(), d_h, static_cast<std::size_t>(ncols) * sizeof(double));
        for (int i = 0; i <= j; ++i) H[i * m + j] += h_col[i];
      }
      const double h_next = gpu_nrm2(dev_, n, w);
      H[(j + 1) * m + j] = h_next;
      if (h_next > 1e-30) {
        const double inv_h = 1.0 / h_next;
        double* vnext = V + static_cast<i64>(j + 1) * n;
        parallel_for(dev_, n, [=] __device__(i64 k) { vnext[k] = w[k] * inv_h; });
      }
      // Apply previous Givens rotations to column j
      for (int i = 0; i < j; ++i) {
        const double t = cs[i] * H[i * m + j] + sn[i] * H[(i + 1) * m + j];
        H[(i + 1) * m + j] = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j];
        H[i * m + j] = t;
      }
      const double a = H[j * m + j], b = H[(j + 1) * m + j];
      const double r = std::hypot(a, b);
      if (r > 0.0) {
        cs[j] = a / r;
        sn[j] = b / r;
      } else {
        cs[j] = 1.0;
        sn[j] = 0.0;
      }
      H[j * m + j] = cs[j] * a + sn[j] * b;
      H[(j + 1) * m + j] = 0.0;
      g[j + 1] = -sn[j] * g[j];
      g[j] = cs[j] * g[j];
      rel_res = std::fabs(g[j + 1]) / bnorm;
      if (rel_res <= tol) {
        ++j;
        ++total_it;
        break;
      }
    }
    // Back-substitution for y_sol[0..j-1] and single BLAS GEMV update z = V[:, 0..j-1] * y_sol
    std::vector<double> y_sol(j, 0.0);
    for (int i = j - 1; i >= 0; --i) {
      double s = g[i];
      for (int k = i + 1; k < j; ++k) s -= H[i * m + k] * y_sol[k];
      y_sol[i] = (std::fabs(H[i * m + i]) > 1e-30) ? (s / H[i * m + i]) : 0.0;
    }
    if (j > 0) {
      dev_.upload(d_h, y_sol.data(), static_cast<std::size_t>(j) * sizeof(double));
      dgemm1(dev_, 'N', 'N', n, 1, j, 1.0, V, n, d_h, j, 0.0, z, n);
      parallel_for(dev_, n, [=] __device__(i64 k) { x[k] += minv[k] * z[k]; });
    }
    if (rel_res <= tol) break;
  }
  last_iters_ = total_it;
  last_res_ = rel_res;
  return rel_res;
}

double GtoPcm::solve(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph,
                     double* d_v_out, double tol, int max_iter) {
  LDFT_REQUIRE(npts_ > 0, "GtoPcm::solve: call setup() first");
  ArenaScope sc(dev_.arena());
  const int n = npts_;
  double* v_elec = dev_.arena().alloc<double>(n);
  double* rhs = dev_.arena().alloc<double>(n);

  // 1. Electronic potential at Gaussian-smeared cavity points
  ext1e_phi_field(dev_, orb, pairs, rys, d_dm_sph, d_coords_, d_zetas_, n, v_elec, nullptr, nullptr);
  const double* vn = d_v_nuc_;
  double* phi = d_phi_;
  const double* vx = d_v_ext_;
  parallel_for(dev_, n, [=] __device__(i64 i) { phi[i] = vn[i] + v_elec[i] + (vx ? vx[i] : 0.0); });

  // 2. Solve K q = R phi and K^T y = phi
  apply_R(phi, rhs, false);
  if (method_ == PcmMethod::kCpcm || method_ == PcmMethod::kCosmo) {
    solve_cg(rhs, d_q_, tol, max_iter);
    const double inv_fe = (std::fabs(f_eps_) > 1e-30) ? (-1.0 / f_eps_) : 0.0;
    double* q = d_q_;
    double* qs = d_q_sym_;
    double* y = d_y_adj_;
    parallel_for(dev_, n, [=] __device__(i64 i) {
      qs[i] = q[i];
      y[i] = inv_fe * q[i];
    });
  } else {
    solve_gmres(rhs, d_q_, false, tol, max_iter);
    const int it1 = last_iters_;
    const double r1 = last_res_;
    solve_gmres(phi, d_y_adj_, true, tol, max_iter);
    last_iters_ = it1 + last_iters_;
    last_res_ = std::max(r1, last_res_);
    double* qt = dev_.arena().alloc<double>(n);
    apply_R(d_y_adj_, qt, true);
    const double* q = d_q_;
    double* qs = d_q_sym_;
    parallel_for(dev_, n, [=] __device__(i64 i) { qs[i] = 0.5 * (q[i] + qt[i]); });
  }
  has_guess_ = true;

  // 3. Variational energy E_PCM = 0.5 * q_sym . phi and Fock matrix V_PCM
  const double e_pcm = 0.5 * gpu_dot(dev_, n, d_q_sym_, d_phi_);
  if (d_v_out) {
    ext1e_vmat(dev_, orb, pairs, rys, d_coords_, d_q_sym_, nullptr, d_zetas_, n, d_v_out);
  }
  return e_pcm;
}

void GtoPcm::giao_h1(const ExtBasis& orb, const ExtPairs& pairs_2c, const double* rys, double* d_h1_out) const {
  LDFT_REQUIRE(has_guess_, "GtoPcm::giao_h1: call solve() first");
  ext1e_giao_h1(dev_, orb, pairs_2c, rys, d_coords_, d_q_sym_, nullptr, d_zetas_, npts_, d_h1_out);
}

void GtoPcm::grad(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph,
                  double* d_grad_out) const {
  LDFT_REQUIRE(has_guess_, "GtoPcm::grad: call solve() first");
  ArenaScope sc(dev_.arena());
  const int n = npts_, na = natm_;

  // 1. QM electronic Pulay term
  ext1e_grad_qm(dev_, orb, pairs, rys, d_dm_sph, d_coords_, d_q_sym_, nullptr, d_zetas_, n, na, d_grad_out);

  // 2. Electronic field at moving cavity tesserae: g[owner[i]] += -q_sym[i] * E_elec[i]
  double* e_elec = dev_.arena().alloc<double>(static_cast<i64>(n) * 3);
  ext1e_phi_field(dev_, orb, pairs, rys, d_dm_sph, d_coords_, d_zetas_, n, nullptr, e_elec, nullptr);

  // 3. Cavity matrix derivative vectors (u1, v1, [u2, v2], p1, r1, [p2, r2], cF)
  double* u1 = dev_.arena().alloc<double>(n);
  double* v1 = dev_.arena().alloc<double>(n);
  double* u2 = nullptr;
  double* v2 = nullptr;
  double* p1 = nullptr;
  double* r1 = nullptr;
  double* p2 = nullptr;
  double* r2 = nullptr;
  double* cF = dev_.arena().alloc<double>(n);
  const double* A = d_area_;
  const double* F = d_F_;
  const double* s_diag = d_s_diag_;
  const double* q = d_q_;
  const double* y = d_y_adj_;
  const double* phi = d_phi_;
  const double fe = f_eps_;
  const double c2pi = fe / (2.0 * kPi);
  const double c4pi = fe / (4.0 * kPi);

  if (method_ == PcmMethod::kCpcm || method_ == PcmMethod::kCosmo) {
    dev_.copy(u1, y, static_cast<std::size_t>(n) * sizeof(double));
    dev_.copy(v1, q, static_cast<std::size_t>(n) * sizeof(double));
    parallel_for(dev_, n, [=] __device__(i64 i) { cF[i] = 0.5 * u1[i] * v1[i] * (s_diag[i] / F[i]); });
  } else if (method_ == PcmMethod::kIefpcm) {
    double* Sq = dev_.arena().alloc<double>(n);
    double* Dty = dev_.arena().alloc<double>(n);
    apply_S(q, Sq);
    apply_D(y, Dty, true);
    p1 = dev_.arena().alloc<double>(n);
    r1 = dev_.arena().alloc<double>(n);
    parallel_for(dev_, n, [=] __device__(i64 i) {
      const double wi = phi[i] + Sq[i];
      u1[i] = y[i] - c2pi * A[i] * Dty[i];
      v1[i] = q[i];
      p1[i] = y[i];
      r1[i] = A[i] * wi;
      cF[i] = 0.5 * u1[i] * v1[i] * (s_diag[i] / F[i]) + c4pi * Dty[i] * wi * (A[i] / F[i]);
    });
  } else {
    // SS(V)PE
    double* Sq = dev_.arena().alloc<double>(n);
    double* Sy = dev_.arena().alloc<double>(n);
    double* Dty = dev_.arena().alloc<double>(n);
    double* Dtq = dev_.arena().alloc<double>(n);
    apply_S(q, Sq);
    apply_S(y, Sy);
    apply_D(y, Dty, true);
    apply_D(q, Dtq, true);
    u2 = dev_.arena().alloc<double>(n);
    v2 = dev_.arena().alloc<double>(n);
    p1 = dev_.arena().alloc<double>(n);
    r1 = dev_.arena().alloc<double>(n);
    p2 = dev_.arena().alloc<double>(n);
    r2 = dev_.arena().alloc<double>(n);
    parallel_for(dev_, n, [=] __device__(i64 i) {
      const double w1 = phi[i] + 0.5 * Sq[i];
      const double w2 = 0.5 * Sy[i];
      u1[i] = y[i] - c4pi * A[i] * Dty[i];
      v1[i] = q[i];
      u2[i] = -c4pi * y[i];
      v2[i] = A[i] * Dtq[i];
      p1[i] = y[i];
      r1[i] = A[i] * w1;
      p2[i] = q[i];
      r2[i] = A[i] * w2;
      cF[i] = 0.5 * (u1[i] * v1[i] + u2[i] * v2[i]) * (s_diag[i] / F[i]) +
              c4pi * (Dty[i] * w1 + Dtq[i] * w2) * (A[i] / F[i]);
    });
  }

  // 4. Tiled dS + dD off-diagonal per-tessera gradient g_tess[n, 3]
  double* g_tess = dev_.arena().alloc<double>(static_cast<i64>(n) * 3);
  const int nb = (n + kTile - 1) / kTile;
  if (method_ == PcmMethod::kCpcm || method_ == PcmMethod::kCosmo) {
    pcm_pair_grad_kernel<false, false><<<nb, kTile, 0, dev_.stream()>>>(
        n, d_coords_, d_normals_, d_zetas_, u1, v1, nullptr, nullptr, 0.0, nullptr, nullptr, nullptr, nullptr, g_tess);
  } else if (method_ == PcmMethod::kIefpcm) {
    pcm_pair_grad_kernel<true, false><<<nb, kTile, 0, dev_.stream()>>>(
        n, d_coords_, d_normals_, d_zetas_, u1, v1, nullptr, nullptr, c4pi, p1, r1, nullptr, nullptr, g_tess);
  } else {
    pcm_pair_grad_kernel<true, true><<<nb, kTile, 0, dev_.stream()>>>(
        n, d_coords_, d_normals_, d_zetas_, u1, v1, u2, v2, c4pi, p1, r1, p2, r2, g_tess);
  }
  LDFT_CUDA(gpuGetLastError());

  // 5. Reduce all per-tessera terms (g_tess, -q_sym * E_elec, nuclear-tessera, switching dF) to atoms (zero atomics!)
  const double* coords = d_coords_;
  const double* zetas = d_zetas_;
  const double* qs = d_q_sym_;
  const int* own = d_owner_;
  const double* ac = d_atom_coords_;
  const double* az = d_atom_charges_;
  const double* arad = d_atom_radii_;
  const double* rin = d_r_in_;
  const double* rsw = d_r_sw_;
  const int smode = swig_mode_;
  double* g_cav = dev_.arena().alloc<double>(static_cast<i64>(na) * 3);

  reduce_rows_k<3>(
      dev_, na, n,
      [=] __device__(i64 atm, i64 i, double* acc) {
        const int I = own[i];
        const double ri[3] = {coords[3 * i + 0], coords[3 * i + 1], coords[3 * i + 2]};
        const double zi = zetas[i];

        if (I == atm) {
          // Off-diagonal dS/dD + moving tessera electronic field
          acc[0] += g_tess[3 * i + 0] - qs[i] * e_elec[3 * i + 0];
          acc[1] += g_tess[3 * i + 1] - qs[i] * e_elec[3 * i + 1];
          acc[2] += g_tess[3 * i + 2] - qs[i] * e_elec[3 * i + 2];
        }

        // Nuclear-tessera interaction (atom I owns i, nucleus J):
        // g_iJ = q_sym[i] * Z_J * (-a1) * (r_i - R_J) -> +g_iJ on I, -g_iJ on J.
        if (I == atm) {
          for (int J = 0; J < na; ++J) {
            if (J == I) continue;
            const double dx = ri[0] - ac[3 * J + 0];
            const double dy = ri[1] - ac[3 * J + 1];
            const double dz = ri[2] - ac[3 * J + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            double sv, a1, da1;
            pcm_kernel_factors(r, zi, sv, a1, da1);
            const double fac = -qs[i] * az[J] * a1;
            acc[0] += fac * dx;
            acc[1] += fac * dy;
            acc[2] += fac * dz;
          }
        } else {
          // atm == J != I: nucleus atm interacts with tessera i on atom I
          const double dx = ri[0] - ac[3 * atm + 0];
          const double dy = ri[1] - ac[3 * atm + 1];
          const double dz = ri[2] - ac[3 * atm + 2];
          const double r = sqrt(dx * dx + dy * dy + dz * dz);
          double sv, a1, da1;
          pcm_kernel_factors(r, zi, sv, a1, da1);
          const double fac = +qs[i] * az[atm] * a1;
          acc[0] += fac * dx;
          acc[1] += fac * dy;
          acc[2] += fac * dz;
        }

        // Switching function derivative cF[i] * dF_i/dR_atm
        const double cf = cF[i];
        if (cf != 0.0) {
          if (I == atm) {
            for (int J = 0; J < na; ++J) {
              if (J == I) continue;
              const double dx = ri[0] - ac[3 * J + 0];
              const double dy = ri[1] - ac[3 * J + 1];
              const double dz = ri[2] - ac[3 * J + 2];
              const double r = sqrt(dx * dx + dy * dy + dz * dz);
              double fij = 1.0, df_dr = 0.0;
              if (smode == 0) {
                double h, dh;
                swig_h((r - rin[J]) / rsw[J], h, dh);
                fij = h;
                df_dr = dh / rsw[J];
              } else {
                const double t1 = zi * (arad[J] - r), t2 = zi * (arad[J] + r);
                fij = 1.0 - 0.5 * (erf(t1) + erf(t2));
                df_dr = zi * kInvSqrtPi * (exp(-t1 * t1) - exp(-t2 * t2));
              }
              if (df_dr == 0.0 || r < 1e-14) continue;
              double prod_other = 1.0;
              if (fij > 1e-6) {
                prod_other = F[i] / fij;
              } else {
                for (int K = 0; K < na; ++K) {
                  if (K == I || K == J) continue;
                  const double ex = ri[0] - ac[3 * K + 0], ey = ri[1] - ac[3 * K + 1], ez = ri[2] - ac[3 * K + 2];
                  const double rk = sqrt(ex * ex + ey * ey + ez * ez);
                  double fk = 1.0;
                  if (smode == 0) {
                    double h, dh;
                    swig_h((rk - rin[K]) / rsw[K], h, dh);
                    fk = h;
                  } else {
                    fk = 1.0 - 0.5 * (erf(zi * (arad[K] - rk)) + erf(zi * (arad[K] + rk)));
                  }
                  prod_other *= fk;
                }
              }
              const double gfac = cf * prod_other * df_dr / r;
              acc[0] += gfac * dx;
              acc[1] += gfac * dy;
              acc[2] += gfac * dz;
            }
          } else {
            // atm == J != I: -cF[i] * dF_i / dr_{iJ}
            const double dx = ri[0] - ac[3 * atm + 0];
            const double dy = ri[1] - ac[3 * atm + 1];
            const double dz = ri[2] - ac[3 * atm + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            double fij = 1.0, df_dr = 0.0;
            if (smode == 0) {
              double h, dh;
              swig_h((r - rin[atm]) / rsw[atm], h, dh);
              fij = h;
              df_dr = dh / rsw[atm];
            } else {
              const double t1 = zi * (arad[atm] - r), t2 = zi * (arad[atm] + r);
              fij = 1.0 - 0.5 * (erf(t1) + erf(t2));
              df_dr = zi * kInvSqrtPi * (exp(-t1 * t1) - exp(-t2 * t2));
            }
            if (df_dr != 0.0 && r >= 1e-14) {
              double prod_other = 1.0;
              if (fij > 1e-6) {
                prod_other = F[i] / fij;
              } else {
                for (int K = 0; K < na; ++K) {
                  if (K == I || K == atm) continue;
                  const double ex = ri[0] - ac[3 * K + 0], ey = ri[1] - ac[3 * K + 1], ez = ri[2] - ac[3 * K + 2];
                  const double rk = sqrt(ex * ex + ey * ey + ez * ez);
                  double fk = 1.0;
                  if (smode == 0) {
                    double h, dh;
                    swig_h((rk - rin[K]) / rsw[K], h, dh);
                    fk = h;
                  } else {
                    fk = 1.0 - 0.5 * (erf(zi * (arad[K] - rk)) + erf(zi * (arad[K] + rk)));
                  }
                  prod_other *= fk;
                }
              }
              const double gfac = -cf * prod_other * df_dr / r;
              acc[0] += gfac * dx;
              acc[1] += gfac * dy;
              acc[2] += gfac * dz;
            }
          }
        }
      },
      g_cav);

  parallel_for(dev_, static_cast<i64>(na) * 3, [=] __device__(i64 k) { d_grad_out[k] += g_cav[k]; });
}

// ========================================================================================================
// GtoDdCosmo implementation (O(N) ddCOSMO & ddPCM)
// ========================================================================================================

GtoDdCosmo::~GtoDdCosmo() {
  free_cavity();
  free_vol_grid();
}

void GtoDdCosmo::free_cavity() {
  dev_.sync();
  dev_free(d_atom_coords_);
  dev_free(d_atom_charges_);
  dev_free(d_atom_radii_);
  dev_free(d_leb_xyz_);
  dev_free(d_leb_w_);
  dev_free(d_ylm_1sph_);
  dev_free(d_ui_);
  dev_free(d_fi_);
  dev_free(d_exp_coords_);
  dev_free(d_exp_atom_);
  dev_free(d_exp_leb_);
  dev_free(d_v_nuc_exp_);
  dev_free(d_L_diag_);
  dev_free(d_L_blocks_);
  dev_free(d_D_diag_);
  dev_free(d_D_blocks_);
  dev_free(d_nbr_row_ptr_);
  dev_free(d_nbr_col_idx_);
  dev_free(d_nbr_t_row_ptr_);
  dev_free(d_nbr_t_col_idx_);
  dev_free(d_nbr_t_blk_idx_);
  dev_free(d_phi_);
  dev_free(d_psi_);
  dev_free(d_x_sol_);
  dev_free(d_s_adj_);
  dev_free(d_s_eff_);
  dev_free(d_q_surf_);
  natm_ = 0;
  nexp_ = 0;
  nnbr_ = 0;
  has_guess_ = false;
}

void GtoDdCosmo::free_vol_grid() {
  dev_.sync();
  dev_free(d_g_coords_);
  dev_free(d_g_weights_);
  dev_free(d_g_vol_);
  dev_free(d_radii_a_);
  dev_free(d_g_owner_);
  dev_free(d_fak_pol_);
  ngrid_ = 0;
}

void GtoDdCosmo::setup(int natm, const double* atom_coords, const double* atom_charges, const double* atom_radii,
                       int nleb, const double* leb_xyz, const double* leb_w, int lmax, double eta, double eps,
                       bool is_ddpcm) {
  free_cavity();
  LDFT_REQUIRE(natm > 0 && nleb > 0 && lmax >= 0 && lmax <= kMaxDdL,
               "GtoDdCosmo::setup: invalid arguments or lmax > " << kMaxDdL);
  natm_ = natm;
  nleb_ = nleb;
  lmax_ = lmax;
  nlm_ = (lmax + 1) * (lmax + 1);
  eta_ = eta;
  eps_ = eps;
  is_ddpcm_ = is_ddpcm;
  f_eps_ = std::isinf(eps) ? 1.0 : ((eps - 1.0) / eps);

  h_atom_coords_.assign(atom_coords, atom_coords + static_cast<std::size_t>(natm) * 3);
  h_atom_charges_.assign(atom_charges, atom_charges + natm);
  h_atom_radii_.assign(atom_radii, atom_radii + natm);
  h_leb_xyz_.assign(leb_xyz, leb_xyz + static_cast<std::size_t>(nleb) * 3);
  h_leb_w_.assign(leb_w, leb_w + nleb);

  // Precompute Y_lm on unit Lebedev sphere: ylm_1sph[lm * nleb + n]
  h_ylm_1sph_.assign(static_cast<std::size_t>(nlm_) * nleb, 0.0);
  double Rtmp[kMaxDdNlm];
  for (int n = 0; n < nleb; ++n) {
    eval_solid_harmonics(lmax, leb_xyz[3 * n + 0], leb_xyz[3 * n + 1], leb_xyz[3 * n + 2], Rtmp);
    for (int lm = 0; lm < nlm_; ++lm) h_ylm_1sph_[static_cast<std::size_t>(lm) * nleb + n] = Rtmp[lm];
  }

  // Build sparse overlapping neighbor CSR graph: |R_j - R_k| < R_j + R_k (O(N))
  h_nbr_row_ptr_.assign(natm + 1, 0);
  h_nbr_col_idx_.clear();
  for (int j = 0; j < natm; ++j) {
    for (int k = 0; k < natm; ++k) {
      if (k == j) continue;
      const double dx = atom_coords[3 * j + 0] - atom_coords[3 * k + 0];
      const double dy = atom_coords[3 * j + 1] - atom_coords[3 * k + 1];
      const double dz = atom_coords[3 * j + 2] - atom_coords[3 * k + 2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      const double rsum = atom_radii[j] + atom_radii[k];
      if (d2 < rsum * rsum) h_nbr_col_idx_.push_back(k);
    }
    h_nbr_row_ptr_[j + 1] = static_cast<int>(h_nbr_col_idx_.size());
  }
  nnbr_ = static_cast<int>(h_nbr_col_idx_.size());

  // Build transpose CSR for O(N) L^T / D^T matvecs
  h_nbr_t_row_ptr_.assign(natm + 1, 0);
  for (int idx = 0; idx < nnbr_; ++idx) h_nbr_t_row_ptr_[h_nbr_col_idx_[idx] + 1]++;
  for (int i = 0; i < natm; ++i) h_nbr_t_row_ptr_[i + 1] += h_nbr_t_row_ptr_[i];
  h_nbr_t_col_idx_.assign(nnbr_, 0);
  h_nbr_t_blk_idx_.assign(nnbr_, 0);
  std::vector<int> cur = h_nbr_t_row_ptr_;
  for (int j = 0; j < natm; ++j) {
    for (int e = h_nbr_row_ptr_[j]; e < h_nbr_row_ptr_[j + 1]; ++e) {
      const int k = h_nbr_col_idx_[e];
      const int dst = cur[k]++;
      h_nbr_t_col_idx_[dst] = j;
      h_nbr_t_blk_idx_[dst] = e;
    }
  }

  // Compute f_i, U_i = max(0, 1 - f_i), and exposed cavity points list
  std::vector<double> fi(static_cast<std::size_t>(natm) * nleb, 0.0);
  std::vector<double> ui(static_cast<std::size_t>(natm) * nleb, 0.0);
  std::vector<double> exp_coords;
  std::vector<int> exp_atom, exp_leb;

  for (int j = 0; j < natm; ++j) {
    const double Rj = atom_radii[j];
    const double ax = atom_coords[3 * j + 0], ay = atom_coords[3 * j + 1], az = atom_coords[3 * j + 2];
    for (int n = 0; n < nleb; ++n) {
      const double gx = ax + Rj * leb_xyz[3 * n + 0];
      const double gy = ay + Rj * leb_xyz[3 * n + 1];
      const double gz = az + Rj * leb_xyz[3 * n + 2];
      double fval = 0.0;
      for (int e = h_nbr_row_ptr_[j]; e < h_nbr_row_ptr_[j + 1]; ++e) {
        const int k = h_nbr_col_idx_[e];
        const double vx = gx - atom_coords[3 * k + 0];
        const double vy = gy - atom_coords[3 * k + 1];
        const double vz = gz - atom_coords[3 * k + 2];
        const double t = std::sqrt(vx * vx + vy * vy + vz * vz) / atom_radii[k];
        double chi, dchi;
        dd_switch_chi(t, eta, chi, dchi);
        fval += chi;
      }
      if (fval < 1e-20) fval = 0.0;
      fi[static_cast<std::size_t>(j) * nleb + n] = fval;
      const double uval = std::max(0.0, 1.0 - fval);
      ui[static_cast<std::size_t>(j) * nleb + n] = uval;
      if (uval > 0.0) {
        exp_coords.push_back(gx);
        exp_coords.push_back(gy);
        exp_coords.push_back(gz);
        exp_atom.push_back(j);
        exp_leb.push_back(n);
      }
    }
  }
  nexp_ = static_cast<int>(exp_atom.size());
  LDFT_REQUIRE(nexp_ > 0, "GtoDdCosmo::setup: zero exposed cavity points");

  // Diagonal of L: 4*pi / ((2*l + 1) * R_j)
  std::vector<double> L_diag(static_cast<std::size_t>(natm) * nlm_, 0.0);
  for (int j = 0; j < natm; ++j) {
    const double invR = 1.0 / atom_radii[j];
    for (int l = 0; l <= lmax; ++l) {
      const double v = (4.0 * kPi / static_cast<double>(2 * l + 1)) * invR;
      for (int k = 0; k < 2 * l + 1; ++k) L_diag[static_cast<std::size_t>(j) * nlm_ + l * l + k] = v;
    }
  }

  // Sparse off-diagonal blocks L_jk (nnbr x nlm x nlm)
  std::vector<double> L_blocks(static_cast<std::size_t>(nnbr_) * nlm_ * nlm_, 0.0);
  std::vector<double> D_diag, D_blocks;
  if (is_ddpcm) {
    D_diag.assign(static_cast<std::size_t>(natm) * nlm_ * nlm_, 0.0);
    D_blocks.assign(static_cast<std::size_t>(nnbr_) * nlm_ * nlm_, 0.0);
  }

  for (int j = 0; j < natm; ++j) {
    const double Rj = atom_radii[j];
    const double ax = atom_coords[3 * j + 0], ay = atom_coords[3 * j + 1], az = atom_coords[3 * j + 2];

    if (is_ddpcm) {
      // D_{jj, lm, l'm'} = -2*pi / (2*l' + 1) * sum_n w_n U_{j,n} Y_{lm}(s_n) Y_{l'm'}(s_n)
      double* dj = D_diag.data() + static_cast<std::size_t>(j) * nlm_ * nlm_;
      for (int n = 0; n < nleb; ++n) {
        const double wu = leb_w[n] * ui[static_cast<std::size_t>(j) * nleb + n];
        if (wu == 0.0) continue;
        for (int lm = 0; lm < nlm_; ++lm) {
          const double y1 = wu * h_ylm_1sph_[static_cast<std::size_t>(lm) * nleb + n];
          for (int l = 0; l <= lmax; ++l) {
            const double fac = -2.0 * kPi / static_cast<double>(2 * l + 1);
            for (int k = 0; k < 2 * l + 1; ++k) {
              const int lmp = l * l + k;
              dj[lm * nlm_ + lmp] += fac * y1 * h_ylm_1sph_[static_cast<std::size_t>(lmp) * nleb + n];
            }
          }
        }
      }
    }

    for (int e = h_nbr_row_ptr_[j]; e < h_nbr_row_ptr_[j + 1]; ++e) {
      const int k = h_nbr_col_idx_[e];
      const double Rk = atom_radii[k];
      double* Ljk = L_blocks.data() + static_cast<std::size_t>(e) * nlm_ * nlm_;
      double* Djk = is_ddpcm ? (D_blocks.data() + static_cast<std::size_t>(e) * nlm_ * nlm_) : nullptr;

      double inv_rk_pow[kMaxDdL + 2];
      double rk_pow[kMaxDdL + 2];
      inv_rk_pow[0] = 1.0;
      rk_pow[0] = 1.0;
      for (int l = 1; l <= lmax + 1; ++l) {
        inv_rk_pow[l] = inv_rk_pow[l - 1] / Rk;
        rk_pow[l] = rk_pow[l - 1] * Rk;
      }

      for (int n = 0; n < nleb; ++n) {
        const double vx = ax + Rj * leb_xyz[3 * n + 0] - atom_coords[3 * k + 0];
        const double vy = ay + Rj * leb_xyz[3 * n + 1] - atom_coords[3 * k + 1];
        const double vz = az + Rj * leb_xyz[3 * n + 2] - atom_coords[3 * k + 2];
        const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
        const double t = r / Rk;
        double chi, dchi;
        dd_switch_chi(t, eta, chi, dchi);
        const double fv = fi[static_cast<std::size_t>(j) * nleb + n];
        const double wu = is_ddpcm ? (leb_w[n] * ui[static_cast<std::size_t>(j) * nleb + n]) : 0.0;
        if (chi == 0.0 && wu == 0.0) continue;

        eval_solid_harmonics(lmax, vx, vy, vz, Rtmp);

        if (chi > 0.0) {
          const double om = (fv > 1.0) ? (leb_w[n] / fv) : leb_w[n];
          const double wchi = om * chi;
          for (int lm = 0; lm < nlm_; ++lm) {
            const double y1 = wchi * h_ylm_1sph_[static_cast<std::size_t>(lm) * nleb + n];
            for (int l = 0; l <= lmax; ++l) {
              const double fac = -(4.0 * kPi / static_cast<double>(2 * l + 1)) * inv_rk_pow[l + 1];
              for (int m = 0; m < 2 * l + 1; ++m) {
                const int lmp = l * l + m;
                Ljk[lm * nlm_ + lmp] += fac * y1 * Rtmp[lmp];
              }
            }
          }
        }
        if (is_ddpcm && wu > 0.0 && r > 1e-12) {
          // D_{jk, lm, l'm'} = +4*pi*l'/(2*l'+1) * R_k^{l'+1} * sum_n w_n U_{j,n} Y_{lm}(s_n) R_{l'm'}(v) / r^{2*l'+1}
          const double inv_r = 1.0 / r;
          const double inv_r2 = inv_r * inv_r;
          double inv_r_2l1 = inv_r;  // r^{-(2l+1)}
          for (int l = 0; l <= lmax; ++l) {
            if (l > 0) {
              const double fac = (4.0 * kPi * static_cast<double>(l) / static_cast<double>(2 * l + 1)) *
                                 rk_pow[l + 1] * inv_r_2l1;
              for (int lm = 0; lm < nlm_; ++lm) {
                const double y1 = wu * h_ylm_1sph_[static_cast<std::size_t>(lm) * nleb + n];
                for (int m = 0; m < 2 * l + 1; ++m) {
                  const int lmp = l * l + m;
                  Djk[lm * nlm_ + lmp] += fac * y1 * Rtmp[lmp];
                }
              }
            }
            inv_r_2l1 *= inv_r2;
          }
        }
      }
    }
  }

  // Upload cavity and sparse operators to GPU
  d_atom_coords_ = dev_upload_new(dev_, h_atom_coords_.data(), h_atom_coords_.size());
  d_atom_charges_ = dev_upload_new(dev_, h_atom_charges_.data(), h_atom_charges_.size());
  d_atom_radii_ = dev_upload_new(dev_, h_atom_radii_.data(), h_atom_radii_.size());
  d_leb_xyz_ = dev_upload_new(dev_, h_leb_xyz_.data(), h_leb_xyz_.size());
  d_leb_w_ = dev_upload_new(dev_, h_leb_w_.data(), h_leb_w_.size());
  d_ylm_1sph_ = dev_upload_new(dev_, h_ylm_1sph_.data(), h_ylm_1sph_.size());
  d_ui_ = dev_upload_new(dev_, ui.data(), ui.size());
  d_fi_ = dev_upload_new(dev_, fi.data(), fi.size());
  d_exp_coords_ = dev_upload_new(dev_, exp_coords.data(), exp_coords.size());
  d_exp_atom_ = dev_upload_new(dev_, exp_atom.data(), exp_atom.size());
  d_exp_leb_ = dev_upload_new(dev_, exp_leb.data(), exp_leb.size());

  d_L_diag_ = dev_upload_new(dev_, L_diag.data(), L_diag.size());
  d_L_blocks_ = dev_upload_new(dev_, L_blocks.data(), L_blocks.size());
  if (is_ddpcm) {
    d_D_diag_ = dev_upload_new(dev_, D_diag.data(), D_diag.size());
    d_D_blocks_ = dev_upload_new(dev_, D_blocks.data(), D_blocks.size());
  }
  d_nbr_row_ptr_ = dev_upload_new(dev_, h_nbr_row_ptr_.data(), h_nbr_row_ptr_.size());
  d_nbr_col_idx_ = dev_upload_new(dev_, h_nbr_col_idx_.data(), h_nbr_col_idx_.size());
  d_nbr_t_row_ptr_ = dev_upload_new(dev_, h_nbr_t_row_ptr_.data(), h_nbr_t_row_ptr_.size());
  d_nbr_t_col_idx_ = dev_upload_new(dev_, h_nbr_t_col_idx_.data(), h_nbr_t_col_idx_.size());
  d_nbr_t_blk_idx_ = dev_upload_new(dev_, h_nbr_t_blk_idx_.data(), h_nbr_t_blk_idx_.size());

  const std::size_t nvec = static_cast<std::size_t>(natm) * nlm_;
  d_v_nuc_exp_ = dev_alloc<double>(nexp_);
  d_phi_ = dev_alloc<double>(nvec);
  d_psi_ = dev_alloc<double>(nvec);
  d_x_sol_ = dev_alloc<double>(nvec);
  d_s_adj_ = dev_alloc<double>(nvec);
  d_s_eff_ = dev_alloc<double>(nvec);
  d_q_surf_ = dev_alloc<double>(nexp_);
  dev_.zero(d_x_sol_, nvec * sizeof(double));
  dev_.zero(d_s_adj_, nvec * sizeof(double));

  // Precompute bare nuclear potential at exposed cavity points on GPU
  const double* ec = d_exp_coords_;
  const double* ac = d_atom_coords_;
  const double* az = d_atom_charges_;
  double* vn = d_v_nuc_exp_;
  const int na = natm_;
  parallel_for(dev_, nexp_, [=] __device__(i64 i) {
    const double xi = ec[3 * i + 0], yi = ec[3 * i + 1], zi = ec[3 * i + 2];
    double s = 0.0;
    for (int J = 0; J < na; ++J) {
      const double dx = xi - ac[3 * J + 0], dy = yi - ac[3 * J + 1], dz = zi - ac[3 * J + 2];
      s += az[J] * rsqrt(dx * dx + dy * dy + dz * dz);
    }
    vn[i] = s;
  });
}

void GtoDdCosmo::set_vol_grid(int ngrid, const double* grid_coords, const double* grid_weights, const int* grid_owner,
                              const double* grid_vol, const double* becke_radii_a) {
  free_vol_grid();
  LDFT_REQUIRE(natm_ > 0 && ngrid > 0, "GtoDdCosmo::set_vol_grid: call setup() first with non-empty grid");
  ngrid_ = ngrid;
  d_g_coords_ = dev_upload_new(dev_, grid_coords, static_cast<std::size_t>(ngrid) * 3);
  d_g_weights_ = dev_upload_new(dev_, grid_weights, static_cast<std::size_t>(ngrid));
  d_g_owner_ = dev_upload_new(dev_, grid_owner, static_cast<std::size_t>(ngrid));
  if (grid_vol) d_g_vol_ = dev_upload_new(dev_, grid_vol, static_cast<std::size_t>(ngrid));
  if (becke_radii_a) d_radii_a_ = dev_upload_new(dev_, becke_radii_a, static_cast<std::size_t>(natm_) * natm_);

  // Precompute fake multipoles on GPU: fak_pol[g, lm] = (4*pi/(2l+1)) * (r_<^l / r_>^{l+1}) * Y_lm(r_hat)
  // (Lipparini et al. 2014 JCP 141, 184108 Eq. 31)
  d_fak_pol_ = dev_alloc<double>(static_cast<std::size_t>(ngrid) * nlm_);
  const double* gc = d_g_coords_;
  const int* go = d_g_owner_;
  const double* ac = d_atom_coords_;
  const double* ar = d_atom_radii_;
  double* fp = d_fak_pol_;
  const int lmax = lmax_, nlm = nlm_;
  parallel_for(dev_, ngrid, [=] __device__(i64 g) {
    const int I = go[g];
    if (I < 0) {
      for (int lm = 0; lm < nlm; ++lm) fp[g * nlm + lm] = 0.0;
      return;
    }
    const double dx = gc[3 * g + 0] - ac[3 * I + 0];
    const double dy = gc[3 * g + 1] - ac[3 * I + 1];
    const double dz = gc[3 * g + 2] - ac[3 * I + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double RI = ar[I];
    double Rtmp[kMaxDdNlm];
    eval_solid_harmonics(lmax, dx, dy, dz, Rtmp);
    const bool leaked = (r > RI);
    double inv_ri_pow = 1.0 / RI;
    const double ratio = leaked ? (RI / r) : 1.0;
    const double ratio2 = ratio * ratio;
    double leak_fac = leaked ? ratio : 1.0;  // (RI / r)^(2l + 1)
    for (int l = 0; l <= lmax; ++l) {
      const double fac = (4.0 * kPi / static_cast<double>(2 * l + 1)) * inv_ri_pow * leak_fac;
      const int base = l * l;
      for (int m = 0; m < 2 * l + 1; ++m) fp[g * nlm + base + m] = fac * Rtmp[base + m];
      inv_ri_pow /= RI;
      leak_fac *= ratio2;
    }
  });
}

void GtoDdCosmo::apply_L(const double* x, double* y, bool transpose) const {
  const int na = natm_, nlm = nlm_;
  const double* Ld = d_L_diag_;
  const double* Lb = d_L_blocks_;
  const i64 blk_stride = static_cast<i64>(nlm) * nlm;
  if (!transpose) {
    const int* rp = d_nbr_row_ptr_;
    const int* ci = d_nbr_col_idx_;
    parallel_for(dev_, static_cast<i64>(na) * nlm, [=] __device__(i64 idx) {
      const int j = static_cast<int>(idx / nlm);
      const int lm = static_cast<int>(idx % nlm);
      double s = Ld[idx] * x[idx];
      for (int e = rp[j]; e < rp[j + 1]; ++e) {
        const int k = ci[e];
        const double* row = Lb + e * blk_stride + lm * nlm;
        const double* xk = x + static_cast<i64>(k) * nlm;
        for (int lmp = 0; lmp < nlm; ++lmp) s += row[lmp] * xk[lmp];
      }
      y[idx] = s;
    });
  } else {
    const int* rp = d_nbr_t_row_ptr_;
    const int* ci = d_nbr_t_col_idx_;
    const int* bi = d_nbr_t_blk_idx_;
    parallel_for(dev_, static_cast<i64>(na) * nlm, [=] __device__(i64 idx) {
      const int k = static_cast<int>(idx / nlm);
      const int lmp = static_cast<int>(idx % nlm);
      double s = Ld[idx] * x[idx];
      for (int e = rp[k]; e < rp[k + 1]; ++e) {
        const int j = ci[e];
        const int blk = bi[e];
        const double* B = Lb + blk * blk_stride;
        const double* xj = x + static_cast<i64>(j) * nlm;
        for (int lm = 0; lm < nlm; ++lm) s += B[lm * nlm + lmp] * xj[lm];
      }
      y[idx] = s;
    });
  }
}

void GtoDdCosmo::apply_D_ddpcm(const double* x, double* y, bool transpose) const {
  const int na = natm_, nlm = nlm_;
  const double* Dd = d_D_diag_;
  const double* Db = d_D_blocks_;
  const i64 blk_stride = static_cast<i64>(nlm) * nlm;
  if (!transpose) {
    const int* rp = d_nbr_row_ptr_;
    const int* ci = d_nbr_col_idx_;
    parallel_for(dev_, static_cast<i64>(na) * nlm, [=] __device__(i64 idx) {
      const int j = static_cast<int>(idx / nlm);
      const int lm = static_cast<int>(idx % nlm);
      const double* Dj = Dd + j * blk_stride + lm * nlm;
      const double* xj = x + static_cast<i64>(j) * nlm;
      double s = 0.0;
      for (int lmp = 0; lmp < nlm; ++lmp) s += Dj[lmp] * xj[lmp];
      for (int e = rp[j]; e < rp[j + 1]; ++e) {
        const int k = ci[e];
        const double* row = Db + e * blk_stride + lm * nlm;
        const double* xk = x + static_cast<i64>(k) * nlm;
        for (int lmp = 0; lmp < nlm; ++lmp) s += row[lmp] * xk[lmp];
      }
      y[idx] = s;
    });
  } else {
    const int* rp = d_nbr_t_row_ptr_;
    const int* ci = d_nbr_t_col_idx_;
    const int* bi = d_nbr_t_blk_idx_;
    parallel_for(dev_, static_cast<i64>(na) * nlm, [=] __device__(i64 idx) {
      const int k = static_cast<int>(idx / nlm);
      const int lmp = static_cast<int>(idx % nlm);
      const double* Dk = Dd + k * blk_stride;
      const double* xk = x + static_cast<i64>(k) * nlm;
      double s = 0.0;
      for (int lm = 0; lm < nlm; ++lm) s += Dk[lm * nlm + lmp] * xk[lm];
      for (int e = rp[k]; e < rp[k + 1]; ++e) {
        const int j = ci[e];
        const int blk = bi[e];
        const double* B = Db + blk * blk_stride;
        const double* xj = x + static_cast<i64>(j) * nlm;
        for (int lm = 0; lm < nlm; ++lm) s += B[lm * nlm + lmp] * xj[lm];
      }
      y[idx] = s;
    });
  }
}

void GtoDdCosmo::apply_B_ddpcm(const double* x, double* y, double diag_scale, bool transpose) const {
  apply_D_ddpcm(x, y, transpose);
  const int n = natm_ * nlm_;
  parallel_for(dev_, n, [=] __device__(i64 i) { y[i] = diag_scale * x[i] - y[i]; });
}

// Sparse O(N) GPU Jacobi + Pulay DIIS solver for L x = rhs or L^T x = rhs (Lipparini et al. 2013/2014).
void GtoDdCosmo::solve_L_diis(const double* rhs, double* x, bool transpose, double tol, int max_iter) {
  ArenaScope sc(dev_.arena());
  const int n = natm_ * nlm_;
  constexpr int kDiis = 10;
  double* r = dev_.arena().alloc<double>(n);
  double* lx = dev_.arena().alloc<double>(n);
  double* x_hist = dev_.arena().alloc<double>(static_cast<i64>(kDiis) * n);
  double* e_hist = dev_.arena().alloc<double>(static_cast<i64>(kDiis) * n);
  const double* Ld = d_L_diag_;

  const double bnorm = std::max(gpu_nrm2(dev_, n, rhs), 1e-30);
  if (!has_guess_) {
    parallel_for(dev_, n, [=] __device__(i64 i) { x[i] = rhs[i] / Ld[i]; });
  }
  int hist_len = 0, hist_pos = 0;
  double Bmat[kDiis][kDiis] = {};
  double rel_res = 1.0;
  int it = 0;

  for (; it < max_iter; ++it) {
    apply_L(x, lx, transpose);
    parallel_for(dev_, n, [=] __device__(i64 i) { r[i] = rhs[i] - lx[i]; });
    rel_res = gpu_nrm2(dev_, n, r) / bnorm;
    if (rel_res <= tol) break;

    // Preconditioned Jacobi step: x_new = x + L_diag^-1 * r
    double* xh = x_hist + static_cast<i64>(hist_pos) * n;
    double* eh = e_hist + static_cast<i64>(hist_pos) * n;
    parallel_for(dev_, n, [=] __device__(i64 i) {
      const double step = r[i] / Ld[i];
      eh[i] = step;
      xh[i] = x[i] + step;
    });

    const int cur_slot = hist_pos;
    hist_pos = (hist_pos + 1) % kDiis;
    if (hist_len < kDiis) ++hist_len;

    for (int j = 0; j < hist_len; ++j) {
      const double d = gpu_dot(dev_, n, e_hist + static_cast<i64>(cur_slot) * n, e_hist + static_cast<i64>(j) * n);
      Bmat[cur_slot][j] = d;
      Bmat[j][cur_slot] = d;
    }

    if (hist_len == 1) {
      dev_.copy(x, xh, static_cast<std::size_t>(n) * sizeof(double));
    } else {
      const int m = hist_len;
      std::vector<double> M((m + 1) * (m + 1), 0.0);
      std::vector<double> b(m + 1, 0.0);
      double scale = 0.0;
      for (int i = 0; i < m; ++i) scale = std::max(scale, std::fabs(Bmat[i][i]));
      if (scale < 1e-30) scale = 1.0;
      for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) M[i * (m + 1) + j] = Bmat[i][j] / scale;
        M[i * (m + 1) + m] = -1.0;
        M[m * (m + 1) + i] = -1.0;
      }
      b[m] = -1.0;
      solve_small_dense(m + 1, M, b);
      dev_.zero(x, static_cast<std::size_t>(n) * sizeof(double));
      for (int j = 0; j < m; ++j) {
        const double cj = b[j];
        const double* xj = x_hist + static_cast<i64>(j) * n;
        parallel_for(dev_, n, [=] __device__(i64 i) { x[i] += cj * xj[i]; });
      }
    }
  }
  last_iters_ = it;
  last_res_ = rel_res;
}

// Sparse GMRES(30) for ddPCM double-layer equation (diag_scale * I - D) x = rhs (BLAS CGS2).
void GtoDdCosmo::solve_B_gmres(const double* rhs, double* x, double diag_scale, bool transpose, double tol,
                               int max_iter) {
  ArenaScope sc(dev_.arena());
  const int n = natm_ * nlm_;
  constexpr int kRestart = 30;
  const int m = std::min(kRestart, std::max(1, n));
  double* V = dev_.arena().alloc<double>(static_cast<i64>(m + 1) * n);
  double* w = dev_.arena().alloc<double>(n);
  double* d_h = dev_.arena().alloc<double>(m + 1);
  const double bnorm = std::max(gpu_nrm2(dev_, n, rhs), 1e-30);
  const double inv_d = 1.0 / diag_scale;
  parallel_for(dev_, n, [=] __device__(i64 i) { x[i] = rhs[i] * inv_d; });

  std::vector<double> H((m + 1) * m, 0.0), cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0), h_col(m + 1, 0.0);
  int total_it = 0;
  double rel_res = 1.0;

  while (total_it < max_iter) {
    apply_B_ddpcm(x, w, diag_scale, transpose);
    parallel_for(dev_, n, [=] __device__(i64 i) { w[i] = rhs[i] - w[i]; });
    const double beta = gpu_nrm2(dev_, n, w);
    rel_res = beta / bnorm;
    if (rel_res <= tol) break;

    const double inv_beta = 1.0 / beta;
    double* v0 = V;
    parallel_for(dev_, n, [=] __device__(i64 i) { v0[i] = w[i] * inv_beta; });
    std::fill(H.begin(), H.end(), 0.0);
    std::fill(g.begin(), g.end(), 0.0);
    g[0] = beta;

    int j = 0;
    for (; j < m && total_it < max_iter; ++j, ++total_it) {
      const double* vj = V + static_cast<i64>(j) * n;
      apply_B_ddpcm(vj, w, diag_scale, transpose);
      const int ncols = j + 1;
      for (int pass = 0; pass < 2; ++pass) {
        dgemm1(dev_, 'T', 'N', ncols, 1, n, 1.0, V, n, w, n, 0.0, d_h, ncols);
        dgemm1(dev_, 'N', 'N', n, 1, ncols, -1.0, V, n, d_h, ncols, 1.0, w, n);
        dev_.download(h_col.data(), d_h, static_cast<std::size_t>(ncols) * sizeof(double));
        for (int i = 0; i <= j; ++i) H[i * m + j] += h_col[i];
      }
      const double h_next = gpu_nrm2(dev_, n, w);
      H[(j + 1) * m + j] = h_next;
      if (h_next > 1e-30) {
        const double inv_h = 1.0 / h_next;
        double* vnext = V + static_cast<i64>(j + 1) * n;
        parallel_for(dev_, n, [=] __device__(i64 k) { vnext[k] = w[k] * inv_h; });
      }
      for (int i = 0; i < j; ++i) {
        const double t = cs[i] * H[i * m + j] + sn[i] * H[(i + 1) * m + j];
        H[(i + 1) * m + j] = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j];
        H[i * m + j] = t;
      }
      const double a = H[j * m + j], b = H[(j + 1) * m + j];
      const double r = std::hypot(a, b);
      cs[j] = r > 0.0 ? a / r : 1.0;
      sn[j] = r > 0.0 ? b / r : 0.0;
      H[j * m + j] = cs[j] * a + sn[j] * b;
      H[(j + 1) * m + j] = 0.0;
      g[j + 1] = -sn[j] * g[j];
      g[j] = cs[j] * g[j];
      rel_res = std::fabs(g[j + 1]) / bnorm;
      if (rel_res <= tol) {
        ++j;
        ++total_it;
        break;
      }
    }
    std::vector<double> y_sol(j, 0.0);
    for (int i = j - 1; i >= 0; --i) {
      double s = g[i];
      for (int k = i + 1; k < j; ++k) s -= H[i * m + k] * y_sol[k];
      y_sol[i] = (std::fabs(H[i * m + i]) > 1e-30) ? (s / H[i * m + i]) : 0.0;
    }
    if (j > 0) {
      dev_.upload(d_h, y_sol.data(), static_cast<std::size_t>(j) * sizeof(double));
      dgemm1(dev_, 'N', 'N', n, 1, j, 1.0, V, n, d_h, j, 1.0, x, n);
    }
    if (rel_res <= tol) break;
  }
}

// Evaluates volume multipoles Psi_{j, lm} (electronic + nuclear) and V_psi on GPU in chunks.
void GtoDdCosmo::eval_psi_and_vpsi(const ExtBasis& orb, const double* d_dm_sph, const double* d_x_sol,
                                   double* d_psi_out, double* d_vpsi_out) const {
  LDFT_REQUIRE(ngrid_ > 0, "GtoDdCosmo: call set_vol_grid() before solve()");
  ArenaScope sc(dev_.arena());
  const int nc = orb.ncart, ns = orb.nsph, na = natm_, nlm = nlm_;
  const int chunk = std::min(ngrid_, 8192);

  double* phi_c = dev_.arena().alloc<double>(static_cast<i64>(chunk) * nc);
  double* phi_s = dev_.arena().alloc<double>(static_cast<i64>(chunk) * ns);
  double* dm_phi = dev_.arena().alloc<double>(static_cast<i64>(chunk) * ns);
  double* rho_all = dev_.arena().alloc<double>(ngrid_);

  if (d_vpsi_out) dev_.zero(d_vpsi_out, static_cast<std::size_t>(ns) * ns * sizeof(double));

  const double* gw = d_g_weights_;
  const int* go = d_g_owner_;
  const double* fp = d_fak_pol_;

  for (int g0 = 0; g0 < ngrid_; g0 += chunk) {
    ArenaScope chunk_sc(dev_.arena());
    const int npts = std::min(chunk, ngrid_ - g0);
    const int nb = (npts + 127) / 128;
    eval_ao_cart_kernel<false><<<nb, 128, 0, dev_.stream()>>>(
        orb.shells, orb.exps, orb.coefs, orb.nshell, nc, d_g_coords_, g0, npts, phi_c, nullptr);
    LDFT_CUDA(gpuGetLastError());

    // phi_s (npts x ns, col-major) = phi_c (npts x nc) * c2s (nc x ns)
    dgemm1(dev_, 'N', 'N', npts, ns, nc, 1.0, phi_c, npts, orb.c2s, nc, 0.0, phi_s, npts);
    // dm_phi = phi_s * D_sph
    dgemm1(dev_, 'N', 'N', npts, ns, ns, 1.0, phi_s, npts, d_dm_sph, ns, 0.0, dm_phi, npts);

    // rho[g0 + g] = sum_mu phi_s[g, mu] * dm_phi[g, mu]
    parallel_for(dev_, npts, [=] __device__(i64 g) {
      double s = 0.0;
      for (int mu = 0; mu < ns; ++mu) s += phi_s[g + mu * npts] * dm_phi[g + mu * npts];
      rho_all[g0 + g] = s * gw[g0 + g];
    });

    if (d_vpsi_out && d_x_sol) {
      // Scale phi_s by w_g * (X[owner(g)] . fak_pol[g]) -> dm_phi, then V_psi -= phi_s^T * dm_phi
      parallel_for(dev_, npts, [=] __device__(i64 g) {
        const i64 gg = g0 + g;
        const int I = go[gg];
        double wv = 0.0;
        if (I >= 0) {
          const double* xI = d_x_sol + static_cast<i64>(I) * nlm;
          const double* fg = fp + gg * nlm;
          for (int lm = 0; lm < nlm; ++lm) wv += xI[lm] * fg[lm];
          wv *= gw[gg];
        }
        for (int mu = 0; mu < ns; ++mu) dm_phi[g + mu * npts] = phi_s[g + mu * npts] * wv;
      });
      dgemm1(dev_, 'T', 'N', ns, ns, npts, -1.0, phi_s, npts, dm_phi, npts, 1.0, d_vpsi_out, ns);
    }
  }

  // Accumulate Psi[I, lm] = -sum_{g: owner(g)==I} (w_g * rho_g) * fak_pol[g, lm] + delta_{lm,0} * sqrt(4*pi)/R_I * Z_I
  const double* az = d_atom_charges_;
  const double* ar = d_atom_radii_;
  const double s4pi = std::sqrt(4.0 * kPi);
  reduce_rows(
      dev_, static_cast<i64>(na) * nlm, ngrid_,
      [=] __device__(i64 row, i64 g) -> double {
        const int I = static_cast<int>(row / nlm);
        const int lm = static_cast<int>(row % nlm);
        if (go[g] != I) return 0.0;
        return -rho_all[g] * fp[g * nlm + lm];
      },
      d_psi_out);
  parallel_for(dev_, na, [=] __device__(i64 I) { d_psi_out[I * nlm] += (s4pi / ar[I]) * az[I]; });
}

double GtoDdCosmo::solve(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph,
                         double* d_v_out, double tol, int max_iter) {
  LDFT_REQUIRE(natm_ > 0 && ngrid_ > 0, "GtoDdCosmo::solve: call setup() and set_vol_grid() first");
  ArenaScope sc(dev_.arena());
  const int na = natm_, nlm = nlm_, nvec = na * nlm;

  // 1. Electronic potential at exposed cavity points (bare 1/r, zeta = 0)
  double* v_elec = dev_.arena().alloc<double>(nexp_);
  ext1e_phi_field(dev_, orb, pairs, rys, d_dm_sph, d_exp_coords_, nullptr, nexp_, v_elec, nullptr, nullptr);

  // Project Phi[j, lm] = -sum_{exp on j} w_n * Y_lm(s_n) * U_{j,n} * (v_nuc + v_elec)
  const double* vn = d_v_nuc_exp_;
  const double* lw = d_leb_w_;
  const double* ylm = d_ylm_1sph_;
  const double* ui = d_ui_;
  const int* ea = d_exp_atom_;
  const int* el = d_exp_leb_;
  const int nleb = nleb_;
  reduce_rows(
      dev_, nvec, nexp_,
      [=] __device__(i64 row, i64 i) -> double {
        const int j = static_cast<int>(row / nlm);
        if (ea[i] != j) return 0.0;
        const int lm = static_cast<int>(row % nlm);
        const int n = el[i];
        return -lw[n] * ylm[static_cast<i64>(lm) * nleb + n] * ui[static_cast<i64>(j) * nleb + n] *
               (vn[i] + v_elec[i]);
      },
      d_phi_);

  // 2. Solve L X = phi_eff (with ddPCM double-layer operator B_eps^-1 B_inf if is_ddpcm_)
  double* phi_eff = d_phi_;
  if (is_ddpcm_) {
    double* rhs_b = dev_.arena().alloc<double>(nvec);
    phi_eff = dev_.arena().alloc<double>(nvec);
    apply_B_ddpcm(d_phi_, rhs_b, 2.0 * kPi, false);
    const double d_eps = std::isinf(eps_) ? (2.0 * kPi) : (2.0 * kPi * (eps_ + 1.0) / (eps_ - 1.0));
    solve_B_gmres(rhs_b, phi_eff, d_eps, false, tol, max_iter);
  }
  solve_L_diis(phi_eff, d_x_sol_, false, tol, max_iter);

  // 3. Evaluate Psi and V_psi on GPU
  const i64 nn = static_cast<i64>(orb.nsph) * orb.nsph;
  double* v_psi = d_v_out ? dev_.arena().alloc<double>(nn) : nullptr;
  eval_psi_and_vpsi(orb, d_dm_sph, d_x_sol_, d_psi_, v_psi);

  // 4. Adjoint solve: L^T S = Psi (and S_eff = B_inf^T B_eps^{-T} S for ddPCM)
  solve_L_diis(d_psi_, d_s_adj_, true, tol, max_iter);
  if (is_ddpcm_) {
    double* s_tilde = dev_.arena().alloc<double>(nvec);
    const double d_eps = std::isinf(eps_) ? (2.0 * kPi) : (2.0 * kPi * (eps_ + 1.0) / (eps_ - 1.0));
    solve_B_gmres(d_s_adj_, s_tilde, d_eps, true, tol, max_iter);
    apply_B_ddpcm(s_tilde, d_s_eff_, 2.0 * kPi, true);
  } else {
    dev_.copy(d_s_eff_, d_s_adj_, static_cast<std::size_t>(nvec) * sizeof(double));
  }
  has_guess_ = true;

  const double scale = is_ddpcm_ ? 0.5 : (0.5 * f_eps_);
  const double e_solv = scale * gpu_dot(dev_, nvec, d_psi_, d_x_sol_);

  // 5. Effective surface charges q_surf[i] = -scale * w_n * U_{j,n} * sum_lm Y_lm(s_n) * S_eff[j, lm]
  //    so ext1e_vmat(q_surf) = +scale * sum xi * <mu|1/r|nu>, matching V_solv = scale * (V_psi + V_phi)
  const double* seff = d_s_eff_;
  double* qsurf = d_q_surf_;
  parallel_for(dev_, nexp_, [=] __device__(i64 i) {
    const int j = ea[i], n = el[i];
    double s = 0.0;
    const double* sj = seff + static_cast<i64>(j) * nlm;
    for (int lm = 0; lm < nlm; ++lm) s += ylm[static_cast<i64>(lm) * nleb + n] * sj[lm];
    qsurf[i] = -scale * lw[n] * ui[static_cast<i64>(j) * nleb + n] * s;
  });

  if (d_v_out) {
    ext1e_vmat(dev_, orb, pairs, rys, d_exp_coords_, d_q_surf_, nullptr, nullptr, nexp_, d_v_out);
    parallel_for(dev_, nn, [=] __device__(i64 i) { d_v_out[i] += scale * v_psi[i]; });
  }
  return e_solv;
}

void GtoDdCosmo::giao_h1(const ExtBasis& orb, const ExtPairs& pairs_2c, const double* rys, const double* d_ao_centers,
                         double* d_h1_out) const {
  LDFT_REQUIRE(has_guess_, "GtoDdCosmo::giao_h1: call solve() first");
  ArenaScope sc(dev_.arena());
  const int nc = orb.ncart, ns = orb.nsph, nlm = nlm_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const double scale = is_ddpcm_ ? 0.5 : (0.5 * f_eps_);

  // 1. Surface charge GIAO term via ext1e_giao_h1
  ext1e_giao_h1(dev_, orb, pairs_2c, rys, d_exp_coords_, d_q_surf_, nullptr, nullptr, nexp_, d_h1_out);

  // 2. Volume potential W_psi(r_g) GIAO term: +0.5 * [(R_mu - R_nu) x <mu| r W_psi |nu>]_x
  //    where W_psi(r_g) = -scale * (X[owner(g)] . fak_pol[g])
  const int chunk = std::min(ngrid_, 8192);
  double* phi_c = dev_.arena().alloc<double>(static_cast<i64>(chunk) * nc);
  double* phi_s = dev_.arena().alloc<double>(static_cast<i64>(chunk) * ns);
  double* w_phi = dev_.arena().alloc<double>(static_cast<i64>(chunk) * ns);
  double* m_xyz = dev_.arena().alloc_zero<double>(3 * nn);

  const double* gc = d_g_coords_;
  const double* gw = d_g_weights_;
  const int* go = d_g_owner_;
  const double* fp = d_fak_pol_;
  const double* xsol = d_x_sol_;

  for (int g0 = 0; g0 < ngrid_; g0 += chunk) {
    ArenaScope chunk_sc(dev_.arena());
    const int npts = std::min(chunk, ngrid_ - g0);
    const int nb = (npts + 127) / 128;
    eval_ao_cart_kernel<false><<<nb, 128, 0, dev_.stream()>>>(
        orb.shells, orb.exps, orb.coefs, orb.nshell, nc, gc, g0, npts, phi_c, nullptr);
    LDFT_CUDA(gpuGetLastError());
    dgemm1(dev_, 'N', 'N', npts, ns, nc, 1.0, phi_c, npts, orb.c2s, nc, 0.0, phi_s, npts);

    for (int d = 0; d < 3; ++d) {
      parallel_for(dev_, npts, [=] __device__(i64 g) {
        const i64 gg = g0 + g;
        const int I = go[gg];
        double wv = 0.0;
        if (I >= 0) {
          const double* xI = xsol + static_cast<i64>(I) * nlm;
          const double* fg = fp + gg * nlm;
          for (int lm = 0; lm < nlm; ++lm) wv += xI[lm] * fg[lm];
          wv *= -scale * gw[gg] * gc[3 * gg + d];
        }
        for (int mu = 0; mu < ns; ++mu) w_phi[g + mu * npts] = phi_s[g + mu * npts] * wv;
      });
      dgemm1(dev_, 'T', 'N', ns, ns, npts, 1.0, phi_s, npts, w_phi, npts, 1.0, m_xyz + d * nn, ns);
    }
  }

  // Add +0.5 * ((R_mu - R_nu) x M)_x into C row-major h1_out[x * nn + mu * ns + nu]
  // Note M_d is symmetric so col-major M[mu + nu * ns] == row-major M[mu * ns + nu].
  parallel_for(dev_, nn, [=] __device__(i64 idx) {
    const int mu = static_cast<int>(idx / ns);
    const int nu = static_cast<int>(idx % ns);
    const double dx = d_ao_centers[3 * mu + 0] - d_ao_centers[3 * nu + 0];
    const double dy = d_ao_centers[3 * mu + 1] - d_ao_centers[3 * nu + 1];
    const double dz = d_ao_centers[3 * mu + 2] - d_ao_centers[3 * nu + 2];
    const double mx = m_xyz[0 * nn + idx], my = m_xyz[1 * nn + idx], mz = m_xyz[2 * nn + idx];
    d_h1_out[0 * nn + idx] += 0.5 * (dy * mz - dz * my);
    d_h1_out[1 * nn + idx] += 0.5 * (dz * mx - dx * mz);
    d_h1_out[2 * nn + idx] += 0.5 * (dx * my - dy * mx);
  });
}

void GtoDdCosmo::grad(const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* d_dm_sph,
                      double* d_grad_out) const {
  LDFT_REQUIRE(has_guess_, "GtoDdCosmo::grad: call solve() first");
  ArenaScope sc(dev_.arena());
  const int na = natm_, nlm = nlm_, nvec = na * nlm, nleb = nleb_;
  const double scale = is_ddpcm_ ? 0.5 : (0.5 * f_eps_);

  // 1. Surface Phi QM Pulay derivative using q_surf (already carries -scale * xi!)
  ext1e_grad_qm(dev_, orb, pairs, rys, d_dm_sph, d_exp_coords_, d_q_surf_, nullptr, nullptr, nexp_, na, d_grad_out);

  // 2. Surface Phi moving-point electronic potential & field
  double* v_elec = dev_.arena().alloc<double>(nexp_);
  double* e_elec = dev_.arena().alloc<double>(static_cast<i64>(nexp_) * 3);
  ext1e_phi_field(dev_, orb, pairs, rys, d_dm_sph, d_exp_coords_, nullptr, nexp_, v_elec, e_elec, nullptr);

  // Moving exposed surface points (-q_surf * E_elec) + nuclear-surface gradient
  const double* ec = d_exp_coords_;
  const double* qs = d_q_surf_;
  const int* ea = d_exp_atom_;
  const double* ac = d_atom_coords_;
  const double* az = d_atom_charges_;
  double* g_surf = dev_.arena().alloc<double>(static_cast<i64>(na) * 3);

  reduce_rows_k<3>(
      dev_, na, nexp_,
      [=] __device__(i64 atm, i64 i, double* acc) {
        const int I = ea[i];
        const double ri[3] = {ec[3 * i + 0], ec[3 * i + 1], ec[3 * i + 2]};
        if (I == atm) {
          acc[0] -= qs[i] * e_elec[3 * i + 0];
          acc[1] -= qs[i] * e_elec[3 * i + 1];
          acc[2] -= qs[i] * e_elec[3 * i + 2];
          for (int J = 0; J < na; ++J) {
            if (J == I) continue;
            const double dx = ri[0] - ac[3 * J + 0], dy = ri[1] - ac[3 * J + 1], dz = ri[2] - ac[3 * J + 2];
            const double inv_r = rsqrt(dx * dx + dy * dy + dz * dz);
            const double fac = -qs[i] * az[J] * inv_r * inv_r * inv_r;
            acc[0] += fac * dx;
            acc[1] += fac * dy;
            acc[2] += fac * dz;
          }
        } else {
          const double dx = ri[0] - ac[3 * atm + 0], dy = ri[1] - ac[3 * atm + 1], dz = ri[2] - ac[3 * atm + 2];
          const double inv_r = rsqrt(dx * dx + dy * dy + dz * dz);
          const double fac = +qs[i] * az[atm] * inv_r * inv_r * inv_r;
          acc[0] += fac * dx;
          acc[1] += fac * dy;
          acc[2] += fac * dz;
        }
      },
      g_surf);

  // 3. Switching dU + sparse -scale * S^T (dL) X (+ ddPCM dD term) computed cleanly on host (O(N) sparse, < 1 ms!)
  std::vector<double> h_x(nvec), h_s(nvec), h_seff(nvec), h_phi(nvec), h_vtot(static_cast<std::size_t>(na) * nleb, 0.0);
  std::vector<double> h_ve(nexp_), h_vn(nexp_), h_fi(static_cast<std::size_t>(na) * nleb);
  std::vector<int> h_ea(nexp_), h_el(nexp_);
  dev_.download(h_x.data(), d_x_sol_, nvec * sizeof(double));
  dev_.download(h_s.data(), d_s_adj_, nvec * sizeof(double));
  dev_.download(h_seff.data(), d_s_eff_, nvec * sizeof(double));
  dev_.download(h_phi.data(), d_phi_, nvec * sizeof(double));
  dev_.download(h_ve.data(), v_elec, nexp_ * sizeof(double));
  dev_.download(h_vn.data(), d_v_nuc_exp_, nexp_ * sizeof(double));
  dev_.download(h_fi.data(), d_fi_, h_fi.size() * sizeof(double));
  dev_.download(h_ea.data(), d_exp_atom_, nexp_ * sizeof(int));
  dev_.download(h_el.data(), d_exp_leb_, nexp_ * sizeof(int));
  for (int i = 0; i < nexp_; ++i) h_vtot[static_cast<std::size_t>(h_ea[i]) * nleb + h_el[i]] = h_vn[i] + h_ve[i];

  std::vector<double> h_stilde, h_dphi;
  if (is_ddpcm_) {
    h_stilde.assign(nvec, 0.0);
    h_dphi.assign(nvec, 0.0);
    double* d_st = dev_.arena().alloc<double>(nvec);
    double* d_lx = dev_.arena().alloc<double>(nvec);
    const double d_eps = std::isinf(eps_) ? (2.0 * kPi) : (2.0 * kPi * (eps_ + 1.0) / (eps_ - 1.0));
    // Reconstruct s_tilde and phi_tilde - phi = L X - phi
    {
      // Cast away const solely for reusing arena scratch in solver; no member state is modified
      auto* self = const_cast<GtoDdCosmo*>(this);
      self->solve_B_gmres(d_s_adj_, d_st, d_eps, true, 1e-12, 200);
    }
    apply_L(d_x_sol_, d_lx, false);
    dev_.download(h_stilde.data(), d_st, nvec * sizeof(double));
    dev_.download(h_dphi.data(), d_lx, nvec * sizeof(double));
    for (int i = 0; i < nvec; ++i) h_dphi[i] -= h_phi[i];
  }

  std::vector<double> g_host(static_cast<std::size_t>(na) * 3, 0.0);
  double Rtmp[kMaxDdNlm], dRx[kMaxDdNlm], dRy[kMaxDdNlm], dRz[kMaxDdNlm];

  for (int j = 0; j < na; ++j) {
    const double Rj = h_atom_radii_[j];
    const double ax = h_atom_coords_[3 * j + 0], ay = h_atom_coords_[3 * j + 1], az_j = h_atom_coords_[3 * j + 2];

    for (int n = 0; n < nleb; ++n) {
      const double gx = ax + Rj * h_leb_xyz_[3 * n + 0];
      const double gy = ay + Rj * h_leb_xyz_[3 * n + 1];
      const double gz = az_j + Rj * h_leb_xyz_[3 * n + 2];
      const double fv = h_fi[static_cast<std::size_t>(j) * nleb + n];
      const double uv = std::max(0.0, 1.0 - fv);
      const double wn = h_leb_w_[n];

      double s_val = 0.0, seff_val = 0.0, st_val = 0.0;
      for (int lm = 0; lm < nlm; ++lm) {
        const double yv = h_ylm_1sph_[static_cast<std::size_t>(lm) * nleb + n];
        s_val += h_s[static_cast<std::size_t>(j) * nlm + lm] * yv;
        seff_val += h_seff[static_cast<std::size_t>(j) * nlm + lm] * yv;
        if (is_ddpcm_) st_val += h_stilde[static_cast<std::size_t>(j) * nlm + lm] * yv;
      }

      // (a) Switching derivative dU_{j,n} for 0 < fv < 1: dU = -df
      double cU = 0.0;
      if (fv > 0.0 && fv < 1.0) {
        cU = -scale * wn * seff_val * h_vtot[static_cast<std::size_t>(j) * nleb + n];
        if (is_ddpcm_) {
          // Diagonal D_jj depends on U: +0.5 * stilde^T dD_jj (phi_tilde - phi)
          double djj_rhs = 0.0;
          for (int l = 0; l <= lmax_; ++l) {
            const double fac = -2.0 * kPi / static_cast<double>(2 * l + 1);
            for (int m = 0; m < 2 * l + 1; ++m) {
              const int lmp = l * l + m;
              djj_rhs += fac * h_ylm_1sph_[static_cast<std::size_t>(lmp) * nleb + n] *
                         h_dphi[static_cast<std::size_t>(j) * nlm + lmp];
            }
          }
          cU += 0.5 * wn * st_val * djj_rhs;
        }
      }

      // (b) -scale * S^T (dL_jk) X and ddPCM 0.5 * stilde^T (dD_jk) dphi
      const double om = (fv > 1.0) ? (wn / fv) : wn;
      double Q_jn = 0.0;

      for (int e = h_nbr_row_ptr_[j]; e < h_nbr_row_ptr_[j + 1]; ++e) {
        const int k = h_nbr_col_idx_[e];
        const double Rk = h_atom_radii_[k];
        const double vx = gx - h_atom_coords_[3 * k + 0];
        const double vy = gy - h_atom_coords_[3 * k + 1];
        const double vz = gz - h_atom_coords_[3 * k + 2];
        const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
        const double t = r / Rk;
        double chi, dchi;
        dd_switch_chi(t, eta_, chi, dchi);

        const bool need_L = (chi > 0.0 || dchi != 0.0);
        const bool need_D = (is_ddpcm_ && (uv > 0.0 || (fv > 0.0 && fv < 1.0)) && r > 1e-12);
        if (!need_L && !need_D) continue;

        eval_solid_harmonics_grad(lmax_, vx, vy, vz, Rtmp, dRx, dRy, dRz);

        if (need_L) {
          double pjk = 0.0, dpx = 0.0, dpy = 0.0, dpz = 0.0;
          double inv_rk = 1.0 / Rk;
          for (int l = 0; l <= lmax_; ++l) {
            const double fac = (4.0 * kPi / static_cast<double>(2 * l + 1)) * inv_rk;
            const int base = l * l;
            for (int m = 0; m < 2 * l + 1; ++m) {
              const double xk = h_x[static_cast<std::size_t>(k) * nlm + base + m] * fac;
              pjk += xk * Rtmp[base + m];
              dpx += xk * dRx[base + m];
              dpy += xk * dRy[base + m];
              dpz += xk * dRz[base + m];
            }
            inv_rk /= Rk;
          }
          Q_jn += chi * pjk;
          const double coef = scale * s_val * om;
          const double gchi = (r > 1e-14) ? (coef * dchi * pjk / (Rk * r)) : 0.0;
          const double g0 = gchi * vx + coef * chi * dpx;
          const double g1 = gchi * vy + coef * chi * dpy;
          const double g2 = gchi * vz + coef * chi * dpz;
          g_host[3 * j + 0] += g0;
          g_host[3 * j + 1] += g1;
          g_host[3 * j + 2] += g2;
          g_host[3 * k + 0] -= g0;
          g_host[3 * k + 1] -= g1;
          g_host[3 * k + 2] -= g2;
        }

        if (need_D) {
          // 0.5 * wn * st_val * U_{j,n} * sum_{l>=1, m} fac * dphi[k, lm] * R_lm(v) / r^(2l+1)
          double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r, inv_r_2l1 = inv_r;
          double rk_pow = Rk;
          double valD = 0.0, dxD = 0.0, dyD = 0.0, dzD = 0.0;
          for (int l = 0; l <= lmax_; ++l) {
            if (l > 0) {
              const double fac = (4.0 * kPi * static_cast<double>(l) / static_cast<double>(2 * l + 1)) *
                                 rk_pow * inv_r_2l1;
              const double c_r = -static_cast<double>(2 * l + 1) * inv_r2;
              const int base = l * l;
              for (int m = 0; m < 2 * l + 1; ++m) {
                const double wlm = h_dphi[static_cast<std::size_t>(k) * nlm + base + m] * fac;
                const double rv = Rtmp[base + m];
                valD += wlm * rv;
                dxD += wlm * (dRx[base + m] + c_r * rv * vx);
                dyD += wlm * (dRy[base + m] + c_r * rv * vy);
                dzD += wlm * (dRz[base + m] + c_r * rv * vz);
              }
            }
            rk_pow *= Rk;
            inv_r_2l1 *= inv_r2;
          }
          if (fv > 0.0 && fv < 1.0) cU += 0.5 * wn * st_val * valD;
          if (uv > 0.0) {
            const double cD = 0.5 * wn * st_val * uv;
            g_host[3 * j + 0] += cD * dxD;
            g_host[3 * j + 1] += cD * dyD;
            g_host[3 * j + 2] += cD * dzD;
            g_host[3 * k + 0] -= cD * dxD;
            g_host[3 * k + 1] -= cD * dyD;
            g_host[3 * k + 2] -= cD * dzD;
          }
        }
      }

      // Apply df_{j,n} multiplier from BOTH cU (dU = -df) and d(omega)/df (when fv > 1: -om/fv * df)
      const double c_df = -cU + ((fv > 1.0) ? (-scale * s_val * (om / fv) * Q_jn) : 0.0);
      if (c_df != 0.0) {
        for (int e = h_nbr_row_ptr_[j]; e < h_nbr_row_ptr_[j + 1]; ++e) {
          const int k = h_nbr_col_idx_[e];
          const double Rk = h_atom_radii_[k];
          const double vx = gx - h_atom_coords_[3 * k + 0];
          const double vy = gy - h_atom_coords_[3 * k + 1];
          const double vz = gz - h_atom_coords_[3 * k + 2];
          const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
          double chi, dchi;
          dd_switch_chi(r / Rk, eta_, chi, dchi);
          if (dchi == 0.0 || r < 1e-14) continue;
          const double fac = c_df * dchi / (Rk * r);
          g_host[3 * j + 0] += fac * vx;
          g_host[3 * j + 1] += fac * vy;
          g_host[3 * j + 2] += fac * vz;
          g_host[3 * k + 0] -= fac * vx;
          g_host[3 * k + 1] -= fac * vy;
          g_host[3 * k + 2] -= fac * vz;
        }
      }
    }
  }

  double* d_ghost = dev_.arena().alloc<double>(static_cast<i64>(na) * 3);
  dev_.upload(d_ghost, g_host.data(), g_host.size() * sizeof(double));
  parallel_for(dev_, static_cast<i64>(na) * 3,
               [=] __device__(i64 i) { d_grad_out[i] += g_surf[i] + d_ghost[i]; });

  // 4. Volume Psi derivative: orbital gradient + moving grid point + Becke weight response
  const int nc = orb.ncart, ns = orb.nsph;
  const int chunk = std::min(ngrid_, 4096);
  double* phi_c = dev_.arena().alloc<double>(static_cast<i64>(chunk) * nc);
  double* dphi_c = dev_.arena().alloc<double>(static_cast<i64>(chunk) * nc * 3);
  double* phi_s = dev_.arena().alloc<double>(static_cast<i64>(chunk) * ns);
  double* dphi_s = dev_.arena().alloc<double>(static_cast<i64>(chunk) * ns * 3);
  double* q0 = dev_.arena().alloc<double>(static_cast<i64>(chunk) * ns);
  double* ao_grad = dev_.arena().alloc_zero<double>(static_cast<i64>(ns) * 3);
  double* own_grad = dev_.arena().alloc_zero<double>(static_cast<i64>(na) * 3);
  double* f_becke = d_g_vol_ ? dev_.arena().alloc<double>(ngrid_) : nullptr;

  const double* gc = d_g_coords_;
  const double* gw = d_g_weights_;
  const int* go = d_g_owner_;
  const double* fp = d_fak_pol_;
  const double* xsol = d_x_sol_;

  // Build ao_atom array on device from orb.shell_atom
  LDFT_REQUIRE(orb.shell_atom != nullptr, "GtoDdCosmo::grad: orb.shell_atom is required");
  std::vector<int> h_shell_atom(orb.nshell), h_ao_atom(ns, 0);
  std::vector<Shell> h_shells(orb.nshell);
  dev_.download(h_shell_atom.data(), orb.shell_atom, static_cast<std::size_t>(orb.nshell) * sizeof(int));
  dev_.download(h_shells.data(), orb.shells, static_cast<std::size_t>(orb.nshell) * sizeof(Shell));
  int ao_pos = 0;
  const bool is_cart = (orb.ncart == orb.nsph);
  for (int sh = 0; sh < orb.nshell; ++sh) {
    const int cnt = is_cart ? ncart_dd(h_shells[sh].l) : (2 * h_shells[sh].l + 1);
    for (int k = 0; k < cnt && ao_pos < ns; ++k) h_ao_atom[ao_pos++] = h_shell_atom[sh];
  }
  int* d_ao_atom = dev_.arena().alloc<int>(ns);
  dev_.upload(d_ao_atom, h_ao_atom.data(), static_cast<std::size_t>(ns) * sizeof(int));

  for (int g0 = 0; g0 < ngrid_; g0 += chunk) {
    ArenaScope chunk_sc(dev_.arena());
    const int npts = std::min(chunk, ngrid_ - g0);
    const int nb = (npts + 127) / 128;
    eval_ao_cart_kernel<true><<<nb, 128, 0, dev_.stream()>>>(
        orb.shells, orb.exps, orb.coefs, orb.nshell, nc, gc, g0, npts, phi_c, dphi_c);
    LDFT_CUDA(gpuGetLastError());

    dgemm1(dev_, 'N', 'N', npts, ns, nc, 1.0, phi_c, npts, orb.c2s, nc, 0.0, phi_s, npts);
    for (int d = 0; d < 3; ++d) {
      dgemm1(dev_, 'N', 'N', npts, ns, nc, 1.0, dphi_c + static_cast<i64>(d) * npts * nc, npts, orb.c2s, nc, 0.0,
             dphi_s + static_cast<i64>(d) * npts * ns, npts);
    }
    // q0 = phi_s * D_sph
    dgemm1(dev_, 'N', 'N', npts, ns, ns, 1.0, phi_s, npts, d_dm_sph, ns, 0.0, q0, npts);

    // Compute per-point scalar weight W_g = scale * (X[owner(g)] . fak_pol[g]) and integrand f_becke[g] = -W_g * rho_g
    double* w_chunk = dev_.arena().alloc<double>(npts);
    parallel_for(dev_, npts, [=] __device__(i64 g) {
      const i64 gg = g0 + g;
      const int I = go[gg];
      double wv = 0.0;
      if (I >= 0) {
        const double* xI = xsol + static_cast<i64>(I) * nlm;
        const double* fg = fp + gg * nlm;
        for (int lm = 0; lm < nlm; ++lm) wv += xI[lm] * fg[lm];
        wv *= scale;
      }
      w_chunk[g] = wv * gw[gg];
      if (f_becke) {
        double rho = 0.0;
        for (int mu = 0; mu < ns; ++mu) rho += phi_s[g + mu * npts] * q0[g + mu * npts];
        f_becke[gg] = -wv * rho;
      }
    });

    // Orbital derivative: ao_grad[mu, d] += 2 * sum_g (w_chunk[g] * dphi_s[d, g, mu] * q0[g, mu])
    // Moving-point derivative: own_grad[owner(g), d] -= 2 * sum_mu (w_chunk[g] * dphi_s[d, g, mu] * q0[g, mu])
    double* pt_grad = dev_.arena().alloc<double>(static_cast<i64>(npts) * 3);
    parallel_for(dev_, npts, [=] __device__(i64 g) {
      const double wg2 = 2.0 * w_chunk[g];
      double g0v = 0.0, g1v = 0.0, g2v = 0.0;
      for (int mu = 0; mu < ns; ++mu) {
        const double qm = wg2 * q0[g + mu * npts];
        g0v += qm * dphi_s[0 * static_cast<i64>(npts) * ns + g + mu * npts];
        g1v += qm * dphi_s[1 * static_cast<i64>(npts) * ns + g + mu * npts];
        g2v += qm * dphi_s[2 * static_cast<i64>(npts) * ns + g + mu * npts];
      }
      pt_grad[3 * g + 0] = g0v;
      pt_grad[3 * g + 1] = g1v;
      pt_grad[3 * g + 2] = g2v;
    });

    double* ao_g_chunk = dev_.arena().alloc<double>(static_cast<i64>(ns) * 3);
    reduce_rows_k<3>(
        dev_, ns, npts,
        [=] __device__(i64 mu, i64 g, double* acc) {
          const double qm = 2.0 * w_chunk[g] * q0[g + mu * npts];
          acc[0] += qm * dphi_s[0 * static_cast<i64>(npts) * ns + g + mu * npts];
          acc[1] += qm * dphi_s[1 * static_cast<i64>(npts) * ns + g + mu * npts];
          acc[2] += qm * dphi_s[2 * static_cast<i64>(npts) * ns + g + mu * npts];
        },
        ao_g_chunk);
    parallel_for(dev_, static_cast<i64>(ns) * 3, [=] __device__(i64 i) { ao_grad[i] += ao_g_chunk[i]; });

    double* own_g_chunk = dev_.arena().alloc<double>(static_cast<i64>(na) * 3);
    reduce_rows_k<3>(
        dev_, na, npts,
        [=] __device__(i64 atm, i64 g, double* acc) {
          if (go[g0 + g] == atm) {
            acc[0] -= pt_grad[3 * g + 0];
            acc[1] -= pt_grad[3 * g + 1];
            acc[2] -= pt_grad[3 * g + 2];
          }
        },
        own_g_chunk);
    parallel_for(dev_, static_cast<i64>(na) * 3, [=] __device__(i64 i) { own_grad[i] += own_g_chunk[i]; });
  }

  double* g_vol = dev_.arena().alloc<double>(static_cast<i64>(na) * 3);
  reduce_rows_k<3>(
      dev_, na, ns,
      [=] __device__(i64 atm, i64 mu, double* acc) {
        if (d_ao_atom[mu] == atm) {
          acc[0] += ao_grad[3 * mu + 0];
          acc[1] += ao_grad[3 * mu + 1];
          acc[2] += ao_grad[3 * mu + 2];
        }
      },
      g_vol);
  parallel_for(dev_, static_cast<i64>(na) * 3,
               [=] __device__(i64 i) { d_grad_out[i] += g_vol[i] + own_grad[i]; });

  // Becke weight response (if vol and radii_a were provided)
  if (d_g_vol_ && d_radii_a_) {
    std::vector<double> rinv(static_cast<std::size_t>(na) * na, 0.0);
    for (int i = 0; i < na; ++i)
      for (int j = 0; j < na; ++j)
        if (i != j) {
          const double dx = h_atom_coords_[3 * i + 0] - h_atom_coords_[3 * j + 0];
          const double dy = h_atom_coords_[3 * i + 1] - h_atom_coords_[3 * j + 1];
          const double dz = h_atom_coords_[3 * i + 2] - h_atom_coords_[3 * j + 2];
          rinv[static_cast<std::size_t>(i) * na + j] = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
        }
    double* d_rinv = dev_.arena().alloc<double>(static_cast<i64>(na) * na);
    dev_.upload(d_rinv, rinv.data(), rinv.size() * sizeof(double));
    const int nblk = (ngrid_ + 127) / 128;
    double* blk_grad = dev_.arena().alloc<double>(static_cast<i64>(nblk) * 3 * na);
    dd_becke_grad_kernel<<<nblk, 128, static_cast<std::size_t>(3 * na) * sizeof(double), dev_.stream()>>>(
        ngrid_, d_g_coords_, d_g_owner_, d_g_vol_, f_becke, na, d_atom_coords_, d_rinv, d_radii_a_, blk_grad);
    LDFT_CUDA(gpuGetLastError());
    double* g_becke = dev_.arena().alloc<double>(static_cast<i64>(na) * 3);
    reduce_rows(
        dev_, static_cast<i64>(na) * 3, nblk,
        [=] __device__(i64 comp, i64 b) -> double { return blk_grad[b * (3 * na) + comp]; }, g_becke);
    parallel_for(dev_, static_cast<i64>(na) * 3, [=] __device__(i64 i) { d_grad_out[i] += g_becke[i]; });
  }
}

// ========================================================================================================
// GtoPe implementation (Variational Thole-Damped Induced-Dipole Polarizable Embedding)
// ========================================================================================================

GtoPe::~GtoPe() { free_buffers(); }

void GtoPe::free_buffers() {
  dev_.sync();
  dev_free(d_coords_);
  dev_free(d_charges_);
  dev_free(d_perm_dip_);
  dev_free(d_alpha_sym_);
  dev_free(d_alpha_inv_);
  dev_free(d_alpha_iso_);
  dev_free(d_mol_ids_);
  dev_free(d_e_perm_);
  dev_free(d_mu_ind_);
  nsites_ = 0;
  has_guess_ = false;
}

void GtoPe::setup(int nsites, const double* coords, const double* charges, const double* perm_dipoles,
                  const double* alphas_pol, bool aniso, double thole_a, const int* mol_ids, bool damp_perm) {
  free_buffers();
  LDFT_REQUIRE(nsites > 0, "GtoPe::setup: empty site list");
  nsites_ = nsites;
  thole_a_ = thole_a;
  damp_perm_ = damp_perm;

  std::vector<double> a_sym(static_cast<std::size_t>(nsites) * 6, 0.0);
  std::vector<double> a_inv(static_cast<std::size_t>(nsites) * 6, 0.0);
  std::vector<double> a_iso(nsites, 0.0);

  for (int i = 0; i < nsites; ++i) {
    double xx, xy, xz, yy, yz, zz;
    if (!aniso) {
      const double a = alphas_pol[i];
      xx = yy = zz = a;
      xy = xz = yz = 0.0;
    } else {
      xx = alphas_pol[6 * i + 0];
      xy = alphas_pol[6 * i + 1];
      xz = alphas_pol[6 * i + 2];
      yy = alphas_pol[6 * i + 3];
      yz = alphas_pol[6 * i + 4];
      zz = alphas_pol[6 * i + 5];
    }
    a_sym[6 * i + 0] = xx;
    a_sym[6 * i + 1] = xy;
    a_sym[6 * i + 2] = xz;
    a_sym[6 * i + 3] = yy;
    a_sym[6 * i + 4] = yz;
    a_sym[6 * i + 5] = zz;
    const double iso = (xx + yy + zz) / 3.0;
    a_iso[i] = iso;
    if (iso > 1e-12) {
      const double c00 = yy * zz - yz * yz;
      const double c01 = xz * yz - xy * zz;
      const double c02 = xy * yz - xz * yy;
      const double c11 = xx * zz - xz * xz;
      const double c12 = xy * xz - xx * yz;
      const double c22 = xx * yy - xy * xy;
      const double det = xx * c00 + xy * c01 + xz * c02;
      LDFT_REQUIRE(det > 1e-24, "GtoPe::setup: non-positive-definite polarizability tensor at site " << i);
      const double idet = 1.0 / det;
      a_inv[6 * i + 0] = c00 * idet;
      a_inv[6 * i + 1] = c01 * idet;
      a_inv[6 * i + 2] = c02 * idet;
      a_inv[6 * i + 3] = c11 * idet;
      a_inv[6 * i + 4] = c12 * idet;
      a_inv[6 * i + 5] = c22 * idet;
    }
  }

  d_coords_ = dev_upload_new(dev_, coords, static_cast<std::size_t>(nsites) * 3);
  if (charges) d_charges_ = dev_upload_new(dev_, charges, static_cast<std::size_t>(nsites));
  if (perm_dipoles) d_perm_dip_ = dev_upload_new(dev_, perm_dipoles, static_cast<std::size_t>(nsites) * 3);
  d_alpha_sym_ = dev_upload_new(dev_, a_sym.data(), a_sym.size());
  d_alpha_inv_ = dev_upload_new(dev_, a_inv.data(), a_inv.size());
  d_alpha_iso_ = dev_upload_new(dev_, a_iso.data(), a_iso.size());
  if (mol_ids) d_mol_ids_ = dev_upload_new(dev_, mol_ids, static_cast<std::size_t>(nsites));

  d_e_perm_ = dev_alloc<double>(static_cast<std::size_t>(nsites) * 3);
  d_mu_ind_ = dev_alloc<double>(static_cast<std::size_t>(nsites) * 3);
  dev_.zero(d_mu_ind_, static_cast<std::size_t>(nsites) * 3 * sizeof(double));

  if (d_charges_ || d_perm_dip_) {
    const int nb = (nsites + kTile - 1) / kTile;
    pe_eperm_kernel<<<nb, kTile, 0, dev_.stream()>>>(nsites, d_coords_, d_charges_, d_perm_dip_, d_alpha_iso_,
                                                     d_mol_ids_, thole_a_, damp_perm_, d_e_perm_);
    LDFT_CUDA(gpuGetLastError());
  } else {
    dev_.zero(d_e_perm_, static_cast<std::size_t>(nsites) * 3 * sizeof(double));
  }
}

void GtoPe::apply_A(const double* mu, double* out) const {
  const int nb = (nsites_ + kTile - 1) / kTile;
  pe_apply_A_kernel<<<nb, kTile, 0, dev_.stream()>>>(nsites_, d_coords_, d_alpha_inv_, d_alpha_iso_, d_mol_ids_,
                                                     thole_a_, mu, out);
  LDFT_CUDA(gpuGetLastError());
}

void GtoPe::apply_precond(const double* r, double* z) const {
  const double* a_sym = d_alpha_sym_;
  const double* a_iso = d_alpha_iso_;
  parallel_for(dev_, nsites_, [=] __device__(i64 i) {
    if (a_iso[i] > 1e-12) {
      const double rx = r[3 * i + 0], ry = r[3 * i + 1], rz = r[3 * i + 2];
      const double* a = a_sym + 6 * i;
      z[3 * i + 0] = a[0] * rx + a[1] * ry + a[2] * rz;
      z[3 * i + 1] = a[1] * rx + a[3] * ry + a[4] * rz;
      z[3 * i + 2] = a[2] * rx + a[4] * ry + a[5] * rz;
    } else {
      z[3 * i + 0] = 0.0;
      z[3 * i + 1] = 0.0;
      z[3 * i + 2] = 0.0;
    }
  });
}

double GtoPe::solve(const double* d_e_qm, double* d_mu_ind_out, double tol, int max_iter) {
  LDFT_REQUIRE(nsites_ > 0, "GtoPe::solve: call setup() first");
  ArenaScope sc(dev_.arena());
  const int n3 = nsites_ * 3;
  double* rhs = dev_.arena().alloc<double>(n3);
  double* r = dev_.arena().alloc<double>(n3);
  double* z = dev_.arena().alloc<double>(n3);
  double* p = dev_.arena().alloc<double>(n3);
  double* Ap = dev_.arena().alloc<double>(n3);

  const double* ep = d_e_perm_;
  const double* a_iso = d_alpha_iso_;
  parallel_for(dev_, nsites_, [=] __device__(i64 i) {
    const double mask = (a_iso[i] > 1e-12) ? 1.0 : 0.0;
    rhs[3 * i + 0] = mask * ((d_e_qm ? d_e_qm[3 * i + 0] : 0.0) + ep[3 * i + 0]);
    rhs[3 * i + 1] = mask * ((d_e_qm ? d_e_qm[3 * i + 1] : 0.0) + ep[3 * i + 1]);
    rhs[3 * i + 2] = mask * ((d_e_qm ? d_e_qm[3 * i + 2] : 0.0) + ep[3 * i + 2]);
  });

  const double bnorm = std::max(gpu_nrm2(dev_, n3, rhs), 1e-30);
  double* mu = d_mu_ind_;
  if (has_guess_) {
    apply_A(mu, Ap);
    parallel_for(dev_, n3, [=] __device__(i64 i) { r[i] = rhs[i] - Ap[i]; });
  } else {
    apply_precond(rhs, mu);
    apply_A(mu, Ap);
    parallel_for(dev_, n3, [=] __device__(i64 i) { r[i] = rhs[i] - Ap[i]; });
  }
  double rnorm = gpu_nrm2(dev_, n3, r);
  int it = 0;
  if (rnorm > tol * bnorm) {
    apply_precond(r, z);
    dev_.copy(p, z, static_cast<std::size_t>(n3) * sizeof(double));
    double rz = gpu_dot(dev_, n3, r, z);
    for (; it < max_iter; ++it) {
      apply_A(p, Ap);
      const double pAp = gpu_dot(dev_, n3, p, Ap);
      if (std::fabs(pAp) < 1e-30) break;
      const double alpha = rz / pAp;
      parallel_for(dev_, n3, [=] __device__(i64 i) {
        mu[i] += alpha * p[i];
        r[i] -= alpha * Ap[i];
      });
      rnorm = gpu_nrm2(dev_, n3, r);
      if (rnorm <= tol * bnorm) {
        ++it;
        break;
      }
      apply_precond(r, z);
      const double rz_new = gpu_dot(dev_, n3, r, z);
      const double beta = rz_new / rz;
      parallel_for(dev_, n3, [=] __device__(i64 i) { p[i] = z[i] + beta * p[i]; });
      rz = rz_new;
    }
  }
  has_guess_ = true;
  last_iters_ = it;
  last_res_ = rnorm / bnorm;
  if (d_mu_ind_out) dev_.copy(d_mu_ind_out, mu, static_cast<std::size_t>(n3) * sizeof(double));
  return -0.5 * gpu_dot(dev_, n3, mu, rhs);
}

void GtoPe::grad_mm(const double* d_e_qm, const double* d_hess_qm, double* d_grad_mm_out) const {
  LDFT_REQUIRE(nsites_ > 0, "GtoPe::grad_mm: call setup() first");
  const int nb = (nsites_ + kTile - 1) / kTile;
  pe_grad_mm_kernel<<<nb, kTile, 0, dev_.stream()>>>(nsites_, d_coords_, d_charges_, d_perm_dip_, d_alpha_iso_,
                                                     d_mol_ids_, thole_a_, damp_perm_, d_mu_ind_, d_e_qm, d_hess_qm,
                                                     d_grad_mm_out);
  LDFT_CUDA(gpuGetLastError());
}

// ========================================================================================================
// GtoProjector
// ========================================================================================================

void GtoProjector::release() {
  dev_free(d_shells_);
  dev_free(d_exps_);
  dev_free(d_coefs_);
  dev_free(d_c_);
  dev_free(d_w_);
  dev_free(d_cen_);
  dev_free(d_s_);
  dev_free(d_sw_);
}

void GtoProjector::setup(const ExtBasis& orb, int nmol, int nsh_mol, std::vector<Shell> shells, const double* exps,
                         const double* coefs, int nprim, int nocc, const double* c_cart, const double* weights,
                         const double* centers) {
  LDFT_REQUIRE(nmol > 0 && nsh_mol > 0 && nocc > 0 && shells.size() == static_cast<std::size_t>(nmol) * nsh_mol,
               "projector: molecules must share one shell sequence");
  dev_.sync();
  release();
  nmol_ = nmol;
  nsh_mol_ = nsh_mol;
  nocc_ = nocc;
  nao_ = orb.nsph;
  int nc = 0;
  for (std::size_t i = 0; i < shells.size(); ++i) {
    LDFT_REQUIRE(shells[i].l <= kExtMaxL, "projector: angular momentum " << shells[i].l << " > " << kExtMaxL);
    LDFT_REQUIRE(shells[i].l == shells[i % nsh_mol].l, "projector: molecules must share one shell sequence");
    shells[i].cart = nc;
    nc += (shells[i].l + 1) * (shells[i].l + 2) / 2;
  }
  ncart_mol_ = nc / nmol;
  const std::size_t nk = norb();
  d_shells_ = dev_upload_new(dev_, shells.data(), shells.size());
  d_exps_ = dev_upload_new(dev_, exps, nprim);
  d_coefs_ = dev_upload_new(dev_, coefs, nprim);
  d_c_ = dev_upload_new(dev_, c_cart, nk * ncart_mol_);
  d_w_ = dev_upload_new(dev_, weights, nk);
  d_cen_ = dev_upload_new(dev_, centers, 3 * nk);
  d_s_ = dev_alloc<double>(nk * nao_);
  d_sw_ = dev_alloc<double>(nk * nao_);
  half(orb, CrossWhat::Overlap, d_s_);
  const double *s = d_s_, *w = d_w_;
  double* sw = d_sw_;
  const int n = nao_;
  parallel_for(dev_, static_cast<i64>(nk) * n, [=] __device__(i64 i) { sw[i] = s[i] * w[i / n]; });
  dev_.sync();  // the uploads' host buffers belong to the caller
}

void GtoProjector::half(const ExtBasis& orb, CrossWhat what, double* d_out) const {
  const int ncomp = what == CrossWhat::Overlap ? 1 : 3, nco = orb.ncart, nk = norb();
  const i64 per_mol = static_cast<i64>(nco) * ncart_mol_;
  // Cartesian blocks of a few molecules at a time (<= 64 MiB)
  const int chunk = static_cast<int>(std::clamp<i64>((i64(1) << 23) / (ncomp * per_mol), 1, nmol_));
  ArenaScope sc(dev_.arena());
  double* m = dev_.arena().alloc<double>(ncomp * per_mol * chunk);
  double* t = dev_.arena().alloc<double>(static_cast<i64>(nco) * nocc_ * chunk);
  for (int m0 = 0; m0 < nmol_; m0 += chunk) {
    const int nm = std::min(chunk, nmol_ - m0);
    ext1e_cross(dev_, orb, d_shells_ + static_cast<i64>(m0) * nsh_mol_, d_exps_, d_coefs_, nm * nsh_mol_,
                nm * ncart_mol_, what, m);
    for (int c = 0; c < ncomp; ++c) {
      gemm_batched(dev_, 'N', 'N', nco, nocc_, ncart_mol_, 1.0, m + c * per_mol * nm, nco, per_mol,
                   d_c_ + static_cast<i64>(m0) * nocc_ * ncart_mol_, ncart_mol_,
                   static_cast<i64>(nocc_) * ncart_mol_, 0.0, t, nco, static_cast<i64>(nco) * nocc_, nm);
      dgemm1(dev_, 'T', 'N', nao_, nm * nocc_, nco, 1.0, orb.c2s, nco, t, nco, 0.0,
             d_out + (static_cast<i64>(c) * nk + static_cast<i64>(m0) * nocc_) * nao_, nao_);
    }
  }
}

void GtoProjector::vmat(double* d_v) const {
  dgemm1(dev_, 'N', 'T', nao_, nao_, norb(), 1.0, d_sw_, nao_, d_s_, nao_, 0.0, d_v, nao_);
}

void GtoProjector::giao_h1(const ExtBasis& orb, const double* d_ao_centers, double* d_h1) const {
  // d<m|k>/dB = 1/2 (R_m - R_k) x <m| r |k>, R_k the center of the molecule's phase; bra minus its transpose
  const int n = nao_, nk = norb();
  const i64 nn = static_cast<i64>(n) * n, ns = static_cast<i64>(n) * nk;
  ArenaScope sc(dev_.arena());
  double* r = dev_.arena().alloc<double>(3 * ns);
  double* g = dev_.arena().alloc<double>(nn);
  half(orb, CrossWhat::Moment, r);
  const double* cen = d_cen_;
  parallel_for(dev_, ns, [=] __device__(i64 i) {
    const i64 a = i % n, k = i / n;
    double d[3], x[3];
    for (int c = 0; c < 3; ++c) {
      d[c] = 0.5 * (d_ao_centers[3 * a + c] - cen[3 * k + c]);
      x[c] = r[c * ns + i];
    }
    r[i] = d[1] * x[2] - d[2] * x[1];
    r[ns + i] = d[2] * x[0] - d[0] * x[2];
    r[2 * ns + i] = d[0] * x[1] - d[1] * x[0];
  });
  for (int c = 0; c < 3; ++c) {
    dgemm1(dev_, 'N', 'T', n, n, nk, 1.0, d_sw_, n, r + c * ns, n, 0.0, g, n);  // g[nu + mu n]
    double* h = d_h1 + c * nn;
    parallel_for(dev_, nn, [=] __device__(i64 i) { h[i] = g[i] - g[(i % n) * n + i / n]; });
  }
}

void GtoProjector::energies(const double* d_dm, double* d_e) const {
  const int n = nao_, nk = norb();
  ArenaScope sc(dev_.arena());
  double* x = dev_.arena().alloc<double>(static_cast<i64>(n) * nk);
  dgemm1(dev_, 'N', 'N', n, nk, n, 1.0, d_dm, n, d_s_, n, 0.0, x, n);
  const double* sw = d_sw_;
  reduce_rows(dev_, nk, n, [=] __device__(i64 k, i64 a) { return sw[k * n + a] * x[k * n + a]; }, d_e);
}

void GtoProjector::grad_ao(const ExtBasis& orb, const double* d_dm, double* d_g) const {
  const int n = nao_, nk = norb();
  const i64 ns = static_cast<i64>(n) * nk;
  ArenaScope sc(dev_.arena());
  double* x = dev_.arena().alloc<double>(ns);
  double* ds = dev_.arena().alloc<double>(3 * ns);
  dgemm1(dev_, 'N', 'N', n, nk, n, 2.0, d_dm, n, d_sw_, n, 0.0, x, n);
  half(orb, CrossWhat::GradBra, ds);
  reduce_rows_k<3>(dev_, n, nk, [=] __device__(i64 a, i64 k, double* acc) {
    for (int c = 0; c < 3; ++c) acc[c] += x[k * n + a] * ds[c * ns + k * n + a];
  }, d_g);
}

}  // namespace ldft::gto
