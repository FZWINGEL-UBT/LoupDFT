// Layer 5 (derived): Exact periodic G-space long-range exchange-ring correlation
// (AC-SOSEX: Jansen, Liu & Angyan, JCP 133, 174106 (2010); Gruneis et al., JCP 131, 154115 (2009);
//  AXK: Bates & Furche, JCP 139, 171103 (2013)).
#include "derived/periodic_xring_gspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "api/system.hpp"
#include "core/arena.hpp"
#include "core/comm.hpp"
#include "core/constants.hpp"
#include "core/device.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/dense_solver.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
namespace {

using Index = std::array<int, 3>;

int shifted_idx(const Index& k, const Index& q, int sign, const Index& mesh) {
  int code = 0;
  for (int a = 0; a < 3; ++a) code = code * mesh[a] + (k[a] + sign * q[a] + mesh[a]) % mesh[a];
  return code;
}

// Gauss-Legendre quadrature on (-1, 1), mapped to omega in (0, inf):
//   omega_j = omega0 * (1 + t_j) / (1 - t_j),  W_j = (w_j / (2*pi)) * 2 * omega0 / (1 - t_j)^2.
void make_freq_quadrature(int n, double omega0, std::vector<double>& omegas, std::vector<double>& weights) {
  LDFT_REQUIRE(n >= 4 && n <= 128, "periodic G-space xring: nomega must be in [4, 128]");
  omegas.resize(n);
  weights.resize(n);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
    double pp = 0.0;
    for (int it = 0; it < 60; ++it) {
      double p1 = 1.0, p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1.0);
      const double dz = p1 / pp;
      z -= dz;
      if (std::abs(dz) <= 1.0e-15) break;
    }
    const double w = 2.0 / ((1.0 - z * z) * pp * pp);
    const double t_lo = -z, t_hi = z;
    omegas[i] = omega0 * (1.0 + t_lo) / (1.0 - t_lo);
    weights[i] = (w / kTwoPi) * 2.0 * omega0 / ((1.0 - t_lo) * (1.0 - t_lo));
    const int j = n - 1 - i;
    omegas[j] = omega0 * (1.0 + t_hi) / (1.0 - t_hi);
    weights[j] = (w / kTwoPi) * 2.0 * omega0 / ((1.0 - t_hi) * (1.0 - t_hi));
  }
}

struct LebedevDir {
  double x, y, z, w;
};

// 13 inversion-unique directions of the 26-point octahedral Lebedev rule (exact up to L = 7).
const std::array<LebedevDir, 13> kLebedev26 = {{
    {1.0, 0.0, 0.0, 2.0 / 21.0},
    {0.0, 1.0, 0.0, 2.0 / 21.0},
    {0.0, 0.0, 1.0, 2.0 / 21.0},
    {0.70710678118654752, 0.70710678118654752, 0.0, 8.0 / 105.0},
    {0.70710678118654752, -0.70710678118654752, 0.0, 8.0 / 105.0},
    {0.70710678118654752, 0.0, 0.70710678118654752, 8.0 / 105.0},
    {0.70710678118654752, 0.0, -0.70710678118654752, 8.0 / 105.0},
    {0.0, 0.70710678118654752, 0.70710678118654752, 8.0 / 105.0},
    {0.0, 0.70710678118654752, -0.70710678118654752, 8.0 / 105.0},
    {0.57735026918962576, 0.57735026918962576, 0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, 0.57735026918962576, -0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, -0.57735026918962576, 0.57735026918962576, 9.0 / 140.0},
    {0.57735026918962576, -0.57735026918962576, -0.57735026918962576, 9.0 / 140.0},
}};

// Screening deviation delta_m_x(lambda) = 1/2 - m_x(lambda) >= 0:
//   mode == 1 (AC-SOSEX): m(x) = (x - ln(1+x))/x^2       => delta_m(x) = x/3 - x^2/4 + x^3/5 - x^4/6 + ...
//   mode == 2 (AXK):      m(x) = (ln(1+x) - x/(1+x))/x^2 => delta_m(x) = 2x/3 - 3x^2/4 + 4x^3/5 - 5x^4/6 + ...
inline double delta_mx(double lam, int mode) {
  if (lam <= 0.0) return 0.0;
  if (mode == 1) {
    if (lam < 1.0e-3) {
      return lam * (1.0 / 3.0 + lam * (-0.25 + lam * (0.2 - lam / 6.0)));
    }
    const double mx = (lam - std::log1p(lam)) / (lam * lam);
    return std::max(0.0, 0.5 - mx);
  }
  if (lam < 1.0e-3) {
    return lam * (2.0 / 3.0 + lam * (-0.75 + lam * (0.8 - (5.0 / 6.0) * lam)));
  }
  const double mx = (std::log1p(lam) - lam / (1.0 + lam)) / (lam * lam);
  return std::max(0.0, 0.5 - mx);
}

inline i64 pack_miller(int m0, int m1, int m2) {
  constexpr i64 kOff = 1 << 19;
  return ((static_cast<i64>(m0 + kOff) << 20) | static_cast<i64>(m1 + kOff)) << 20 | static_cast<i64>(m2 + kOff);
}

struct CanonSphere {
  Vec3 q{{0.0, 0.0, 0.0}};
  std::vector<i32> miller;    // [3 * ng]
  std::vector<double> gain;   // [ng]: sqrt(v_LR(G + q) / (vol * nk))
  std::vector<i32> inv_g;     // [ng]: index g' in sp[neg_q] with G_{g'} + q_neg = -(G_g + q)
  int ng() const { return static_cast<int>(gain.size()); }
};

std::vector<CanonSphere> build_all_spheres(const Lattice& lat, const std::vector<Index>& qpos,
                                           const std::vector<int>& neg_q, const Index& mesh,
                                           double omega, double pcut, int nk) {
  const int nq = static_cast<int>(qpos.size());
  std::vector<CanonSphere> spheres(nq);
  const Mat3 a = lat.a(), b = lat.b();
  int lim[3];
  for (int d = 0; d < 3; ++d) {
    const Vec3 row{{a.m[d][0], a.m[d][1], a.m[d][2]}};
    lim[d] = static_cast<int>(std::ceil(norm(row) * pcut / kTwoPi)) + 1;
  }
  const double pcut2 = pcut * pcut;
  const double scale = std::sqrt(kFourPi / (lat.volume() * static_cast<double>(nk)));
  const double inv_8w2 = 0.125 / (omega * omega);

  for (int qi = 0; qi < nq; ++qi) {
    if (qi > neg_q[qi]) continue;
    CanonSphere& sp = spheres[qi];
    for (int d = 0; d < 3; ++d) {
      const int s = qpos[qi][d];
      sp.q[d] = static_cast<double>(s > mesh[d] / 2 ? s - mesh[d] : s) / static_cast<double>(mesh[d]);
    }
    std::unordered_map<i64, i32> lut;
    for (int m0 = -lim[0]; m0 <= lim[0]; ++m0) {
      for (int m1 = -lim[1]; m1 <= lim[1]; ++m1) {
        for (int m2 = -lim[2]; m2 <= lim[2]; ++m2) {
          const Vec3 p = vecmat({{m0 + sp.q[0], m1 + sp.q[1], m2 + sp.q[2]}}, b);
          const double p2 = dot(p, p);
          if (p2 < 1.0e-14 || p2 > pcut2) continue;
          const i32 idx = static_cast<i32>(sp.gain.size());
          sp.miller.push_back(m0);
          sp.miller.push_back(m1);
          sp.miller.push_back(m2);
          sp.gain.push_back(scale / std::sqrt(p2) * std::exp(-inv_8w2 * p2));
          if (qi == neg_q[qi]) lut[pack_miller(m0, m1, m2)] = idx;
        }
      }
    }
    const int ng = sp.ng();
    sp.inv_g.resize(ng);
    if (qi == neg_q[qi]) {
      // Self-inverse q: 2*q = g0 is an exact integer vector; -(G + q) = (-G - g0) + q.
      const int g0[3] = {
          static_cast<int>(std::llround(2.0 * sp.q[0])),
          static_cast<int>(std::llround(2.0 * sp.q[1])),
          static_cast<int>(std::llround(2.0 * sp.q[2])),
      };
      for (int g = 0; g < ng; ++g) {
        const i64 key = pack_miller(-sp.miller[3 * g + 0] - g0[0],
                                    -sp.miller[3 * g + 1] - g0[1],
                                    -sp.miller[3 * g + 2] - g0[2]);
        const auto it = lut.find(key);
        LDFT_REQUIRE(it != lut.end(), "periodic G-space xring: self-inverse sphere involution missing");
        sp.inv_g[g] = it->second;
      }
    } else {
      for (int g = 0; g < ng; ++g) sp.inv_g[g] = g;
      // Partner -q sphere stored in exact negated order so inv_g[g] == g identically.
      CanonSphere& spn = spheres[neg_q[qi]];
      spn.q = {{-sp.q[0], -sp.q[1], -sp.q[2]}};
      spn.miller.resize(sp.miller.size());
      for (std::size_t i = 0; i < sp.miller.size(); ++i) spn.miller[i] = -sp.miller[i];
      spn.gain = sp.gain;
      spn.inv_g = sp.inv_g;
    }
  }
  return spheres;
}

template <class T>
LDFT_HD inline T make_cplx(double re, double im) {
  if constexpr (std::is_same_v<T, c32>) return c32{static_cast<float>(re), static_cast<float>(im)};
  else return c64{re, im};
}

template <class T>
LDFT_HD inline c64 to_c64(T v) {
  if constexpr (std::is_same_v<T, c32>) return c64{static_cast<double>(v.re), static_cast<double>(v.im)};
  else return v;
}

// Asynchronous FP64 block-reduction kernel for analytic EX2 contraction (Order A):
//   acc[0] += scale * sum_{k=0..jb-1} sum_{a,b} (df_{i,a} * df_{j,b}) / (Delta_{i,a} + Delta_{j,b})
//             * Re(D[k, a, b] * K_conj[k, a, b])
// where D and K_conj are both column-major [jb][nv][nv] with entry (b, a) at k*nv^2 + a*nv + b.
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ex2_accum_kernel(
    const T* __restrict__ D, const T* __restrict__ K_conj,
    const double* __restrict__ e_o1, const double* __restrict__ f_o1,
    const double* __restrict__ e_v1, const double* __restrict__ f_v1,
    const double* __restrict__ e_o2, const double* __restrict__ f_o2,
    const double* __restrict__ e_v2, const double* __restrict__ f_v2,
    int i, int j0, int jb, int nv, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 nv64 = nv;
  const i64 nv2 = nv64 * nv64;
  const i64 tot = static_cast<i64>(jb) * nv2;
  const double ei = e_o1[i], fi = f_o1[i];
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nv2);
    const i64 rem = idx - static_cast<i64>(k) * nv2;
    const int b = static_cast<int>(rem % nv64);
    const int a = static_cast<int>(rem / nv64);
    const int j = j0 + k;
    const double df1 = fi - f_v1[a];
    const double df2 = f_o2[j] - f_v2[b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = e_v1[a] - ei;
    const double d2 = e_v2[b] - e_o2[j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const c64 dv = to_c64(D[idx]);
    const c64 kv = to_c64(K_conj[idx]);
    const double re_prod = dv.re * kv.re - dv.im * kv.im;
    local += (df1 * df2 / (d1 + d2)) * re_prod;
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Asynchronous FP64 block-reduction kernel for higher-order screening contraction (Order A):
//   acc[0] += scale * sum_{k=0..jb-1} sum_{a,b} alpha1(i, a, w) * alpha2(j, b, w) * Re(DW[k, a, b] * K_conj[k, a, b])
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ho_order_a_kernel(
    const T* __restrict__ DW, const T* __restrict__ K_conj,
    const double* __restrict__ e_o1, const double* __restrict__ f_o1,
    const double* __restrict__ e_v1, const double* __restrict__ f_v1,
    const double* __restrict__ e_o2, const double* __restrict__ f_o2,
    const double* __restrict__ e_v2, const double* __restrict__ f_v2,
    int i, int j0, int jb, int nv, double w2, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 nv64 = nv;
  const i64 nv2 = nv64 * nv64;
  const i64 tot = static_cast<i64>(jb) * nv2;
  const double ei = e_o1[i], fi = f_o1[i];
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int k = static_cast<int>(idx / nv2);
    const i64 rem = idx - static_cast<i64>(k) * nv2;
    const int b = static_cast<int>(rem % nv64);
    const int a = static_cast<int>(rem / nv64);
    const int j = j0 + k;
    const double df1 = fi - f_v1[a];
    const double df2 = f_o2[j] - f_v2[b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = e_v1[a] - ei;
    const double d2 = e_v2[b] - e_o2[j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const double al1 = df1 * (2.0 * d1) / (d1 * d1 + w2);
    const double al2 = df2 * (2.0 * d2) / (d2 * d2 + w2);
    const c64 dv = to_c64(DW[idx]);
    const c64 kv = to_c64(K_conj[idx]);
    const double re_prod = dv.re * kv.re - dv.im * kv.im;
    local += (al1 * al2) * re_prod;
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

// Asynchronous FP64 block-reduction kernel for Order B (virtual-first) contraction:
//   acc[0] += scale * sum_{idx=0..n-1} Re(X1[idx] * conj(X2c[idx]))
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ho_order_b_kernel(
    const T* __restrict__ X1, const T* __restrict__ X2c,
    i64 n, double scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
    const c64 a = to_c64(X1[idx]);
    const c64 b = to_c64(X2c[idx]);
    local += a.re * b.re + a.im * b.im;
  }
  sh[threadIdx.x] = local * scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

template <class T>
void launch_ex2_accum(Device& dev, const T* D, const T* K_conj,
                      const double* e_o1, const double* f_o1, const double* e_v1, const double* f_v1,
                      const double* e_o2, const double* f_o2, const double* e_v2, const double* f_v2,
                      int i, int j0, int jb, int nv, double scale, double* d_acc) {
  const i64 tot = static_cast<i64>(jb) * nv * nv;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(512, (tot + 127) / 128));
  xring_ex2_accum_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
      D, K_conj, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2, i, j0, jb, nv, scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
void launch_ho_order_a(Device& dev, const T* DW, const T* K_conj,
                       const double* e_o1, const double* f_o1, const double* e_v1, const double* f_v1,
                       const double* e_o2, const double* f_o2, const double* e_v2, const double* f_v2,
                       int i, int j0, int jb, int nv, double w2, double scale, double* d_acc) {
  const i64 tot = static_cast<i64>(jb) * nv * nv;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(512, (tot + 127) / 128));
  xring_ho_order_a_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
      DW, K_conj, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2, i, j0, jb, nv, w2, scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ex2_full_batch_kernel(
    const T* __restrict__ D, const T* __restrict__ K_conj,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    const i32* __restrict__ meta, const double* __restrict__ pair_scales,
    int bk, int no, int nv, double global_scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 nov2 = nov * nov;
  const i64 tot = static_cast<i64>(bk) * nov2;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 p = idx / nov2;
    const i64 rem = idx - p * nov2;
    const i64 col_d = rem / nov;
    const i64 row_d = rem - col_d * nov;
    const int i = static_cast<int>(col_d / nv);
    const int a = static_cast<int>(col_d - static_cast<i64>(i) * nv);
    const int j = static_cast<int>(row_d / nv);
    const int b = static_cast<int>(row_d - static_cast<i64>(j) * nv);
    const i64 k1 = meta[4 * p + 0];
    const i64 ka = meta[4 * p + 1];
    const i64 k2 = meta[4 * p + 2];
    const i64 kb = meta[4 * p + 3];
    const double df1 = fo[k1 * no + i] - fv[ka * nv + a];
    const double df2 = fo[k2 * no + j] - fv[kb * nv + b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = ev[ka * nv + a] - eo[k1 * no + i];
    const double d2 = ev[kb * nv + b] - eo[k2 * no + j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const c64 dv = to_c64(D[idx]);
    const i64 k_idx = p * nov2 + (static_cast<i64>(j) * nv + a) * nov + (static_cast<i64>(i) * nv + b);
    const c64 kv = to_c64(K_conj[k_idx]);
    const double re_prod = dv.re * kv.re - dv.im * kv.im;
    local += pair_scales[p] * (df1 * df2 / (d1 + d2)) * re_prod;
  }
  sh[threadIdx.x] = local * global_scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

template <class T>
__global__ LDFT_HIP_BOUNDS(128) void xring_ho_full_batch_kernel(
    const T* __restrict__ DW, const T* __restrict__ K_conj,
    const double* __restrict__ eo, const double* __restrict__ fo,
    const double* __restrict__ ev, const double* __restrict__ fv,
    const i32* __restrict__ meta, const double* __restrict__ pair_scales,
    int bk, int no, int nv, double w2, double global_scale, double* __restrict__ d_acc) {
  __shared__ double sh[128];
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 nov2 = nov * nov;
  const i64 tot = static_cast<i64>(bk) * nov2;
  double local = 0.0;
  const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
  for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const i64 p = idx / nov2;
    const i64 rem = idx - p * nov2;
    const i64 col_d = rem / nov;
    const i64 row_d = rem - col_d * nov;
    const int i = static_cast<int>(col_d / nv);
    const int a = static_cast<int>(col_d - static_cast<i64>(i) * nv);
    const int j = static_cast<int>(row_d / nv);
    const int b = static_cast<int>(row_d - static_cast<i64>(j) * nv);
    const i64 k1 = meta[4 * p + 0];
    const i64 ka = meta[4 * p + 1];
    const i64 k2 = meta[4 * p + 2];
    const i64 kb = meta[4 * p + 3];
    const double df1 = fo[k1 * no + i] - fv[ka * nv + a];
    const double df2 = fo[k2 * no + j] - fv[kb * nv + b];
    if (df1 <= 1.0e-12 || df2 <= 1.0e-12) continue;
    const double d1 = ev[ka * nv + a] - eo[k1 * no + i];
    const double d2 = ev[kb * nv + b] - eo[k2 * no + j];
    if (d1 <= 1.0e-10 || d2 <= 1.0e-10) continue;
    const double al1 = df1 * (2.0 * d1) / (d1 * d1 + w2);
    const double al2 = df2 * (2.0 * d2) / (d2 * d2 + w2);
    const c64 dv = to_c64(DW[idx]);
    const i64 k_idx = p * nov2 + (static_cast<i64>(j) * nv + a) * nov + (static_cast<i64>(i) * nv + b);
    const c64 kv = to_c64(K_conj[k_idx]);
    const double re_prod = dv.re * kv.re - dv.im * kv.im;
    local += pair_scales[p] * (al1 * al2) * re_prod;
  }
  sh[threadIdx.x] = local * global_scale;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(d_acc, sh[0]);
}

template <class T>
void launch_ex2_full_batch(Device& dev, const T* D, const T* K_conj,
                           const double* eo, const double* fo, const double* ev, const double* fv,
                           const i32* meta, const double* pair_scales,
                           int bk, int no, int nv, double global_scale, double* d_acc) {
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 tot = static_cast<i64>(bk) * nov * nov;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
  xring_ex2_full_batch_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
      D, K_conj, eo, fo, ev, fv, meta, pair_scales, bk, no, nv, global_scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
void launch_ho_full_batch(Device& dev, const T* DW, const T* K_conj,
                          const double* eo, const double* fo, const double* ev, const double* fv,
                          const i32* meta, const double* pair_scales,
                          int bk, int no, int nv, double w2, double global_scale, double* d_acc) {
  const i64 nov = static_cast<i64>(no) * nv;
  const i64 tot = static_cast<i64>(bk) * nov * nov;
  if (tot <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(2048, (tot + 127) / 128));
  xring_ho_full_batch_kernel<T><<<blocks, 128, 0, dev.stream()>>>(
      DW, K_conj, eo, fo, ev, fv, meta, pair_scales, bk, no, nv, w2, global_scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

template <class T>
void launch_ho_order_b(Device& dev, const T* X1, const T* X2c, i64 n, double scale, double* d_acc) {
  if (n <= 0) return;
  const int blocks = static_cast<int>(std::min<i64>(512, (n + 127) / 128));
  xring_ho_order_b_kernel<T><<<blocks, 128, 0, dev.stream()>>>(X1, X2c, n, scale, d_acc);
  LDFT_CUDA(gpuGetLastError());
}

struct SpinBands {
  int o_lo = 0, no = 0;
  int v_lo = 0, nv = 0;
};

struct QOrbit {
  int q_idx = 0;
  double q_weight = 0.0;  // orbit_size / nk
};

// Shared immutable metadata describing the k-mesh, spheres, occupations, and head dipoles.
struct XringContext {
  int nspin = 1, nk = 1, nb = 0, nomega = 16, mode = 1;
  int contraction_order = 0;
  double g_s = 2.0, lr_tol = 1.0e-7;
  bool has_tr = false, do_hw = false, used_ibz = false;
  Index mesh{1, 1, 1};
  std::vector<Index> pos;
  std::vector<int> slot;
  std::vector<int> neg_k;
  std::vector<int> neg_q;
  std::vector<CanonSphere> spheres;
  std::vector<QOrbit> q_orbits;
  std::array<SpinBands, 2> sb{};
  std::vector<double> omegas, w_omegas;
  // Per-spin flattened host energies/occupations for occupied and virtual slices:
  //   h_eo[sp][k * no + i], h_fo[sp][k * no + i], h_ev[sp][k * nv + a], h_fv[sp][k * nv + a]
  std::array<std::vector<double>, 2> h_eo, h_fo, h_ev, h_fv;
  // Optical head vectors for insulators (q = 0 / p = 0):
  //   h_head_plus[sp][k][i][a][3] and h_head_minus[sp][k][i][a][3]
  std::array<std::vector<c64>, 2> h_head_plus, h_head_minus;
  // Precomputed pair offsets inside resident M_store (in elements of T):
  //   pair_off[sp][k1 * nk + k2], pair_q[k1 * nk + k2]
  std::vector<int> pair_q;
  std::array<std::vector<i64>, 2> pair_off;
  i64 total_store_elems = 0;
};

// Build M^{(+)}(sp, k1 -> k2) [no][nv][ng] (column-major ng x nv per i) via G-space Parseval GEMMs.
// Uses pre-uploaded per-q canonical sphere tables (d_sp_miller_q, d_sp_gain_q) for zero per-pair host uploads!
template <class T>
void build_pair_parseval(Device& dev, const PwBasis& full, const T* psi_T,
                         const i32* d_k_miller, const i32* d_lut_flat,
                         const std::vector<i32>& h_lut_meta, const std::vector<i64>& h_lut_off,
                         const CanonSphere& sp_q, const i32* d_sp_miller_q, const double* d_sp_gain_q,
                         int sp, int k1, int k2, int nk, int nb,
                         const SpinBands& sb, T* d_out) {
  const int ng = sp_q.ng();
  if (ng == 0 || sb.no == 0 || sb.nv == 0) return;
  const int npw_full = full.npw_pad();
  const int npw_k1 = full.sphere(k1).n();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;

  const int f0 = static_cast<int>(std::llround(full.kfrac()[k2][0] - full.kfrac()[k1][0] - sp_q.q[0]));
  const int f1 = static_cast<int>(std::llround(full.kfrac()[k2][1] - full.kfrac()[k1][1] - sp_q.q[1]));
  const int f2 = static_cast<int>(std::llround(full.kfrac()[k2][2] - full.kfrac()[k1][2] - sp_q.q[2]));

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const std::size_t one_g = static_cast<std::size_t>(sb.nv) * npw_k1 * sizeof(T) +
                            static_cast<std::size_t>(sb.no) * sb.nv * sizeof(T);
  const std::size_t avail = ar.capacity() - ar.used();
  const std::size_t s_cap = std::min<std::size_t>(64ULL << 20, std::max<std::size_t>(one_g, avail / 3));
  const int g_chunk = std::min(ng, std::max(1, std::min(64, static_cast<int>(s_cap / std::max<std::size_t>(1, one_g)))));

  T* d_S = ar.alloc<T>(static_cast<i64>(g_chunk) * sb.nv * npw_k1);
  T* d_B = ar.alloc<T>(static_cast<i64>(g_chunk) * sb.no * sb.nv);
  const T* p1 = psi_T + (static_cast<i64>(sp) * nk + k1) * sw_full + static_cast<i64>(sb.o_lo) * npw_full;
  const T* p2 = psi_T + (static_cast<i64>(sp) * nk + k2) * sw_full + static_cast<i64>(sb.v_lo) * npw_full;
  const i32* m1_ptr = d_k_miller + static_cast<i64>(k1) * npw_full * 3;
  const i32* lut2 = d_lut_flat + h_lut_off[k2];
  const int lo0 = h_lut_meta[8 * k2 + 0], lo1 = h_lut_meta[8 * k2 + 1], lo2 = h_lut_meta[8 * k2 + 2];
  const int hi0 = h_lut_meta[8 * k2 + 3], hi1 = h_lut_meta[8 * k2 + 4], hi2 = h_lut_meta[8 * k2 + 5];
  const int s1 = h_lut_meta[8 * k2 + 6], s2 = h_lut_meta[8 * k2 + 7];
  const i64 n_per_g = static_cast<i64>(sb.nv) * npw_k1;
  const i64 nov = static_cast<i64>(sb.no) * sb.nv;
  const int no = sb.no, nv = sb.nv;
  const T one = make_cplx<T>(1.0, 0.0);
  const T zero = make_cplx<T>(0.0, 0.0);

  for (int g0 = 0; g0 < ng; g0 += g_chunk) {
    const int cg = std::min(g_chunk, ng - g0);
    const i32* mg_ptr = d_sp_miller_q + static_cast<i64>(g0) * 3;
    const double* g_ptr = d_sp_gain_q + g0;
    parallel_for(dev, static_cast<i64>(cg) * n_per_g, [=] __device__(i64 t) {
      const i64 gg = t / n_per_g;
      const i64 rem = t - gg * n_per_g;
      const i64 col = rem / npw_k1;
      const i64 pa = rem - col * npw_k1;
      const int m0 = m1_ptr[3 * pa + 0] + mg_ptr[3 * gg + 0] - f0;
      const int m1 = m1_ptr[3 * pa + 1] + mg_ptr[3 * gg + 1] - f1;
      const int m2 = m1_ptr[3 * pa + 2] + mg_ptr[3 * gg + 2] - f2;
      i32 pb = -1;
      if (m0 >= lo0 && m0 <= hi0 && m1 >= lo1 && m1 <= hi1 && m2 >= lo2 && m2 <= hi2) {
        pb = lut2[(static_cast<i64>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)];
      }
      if (pb >= 0) {
        const c64 v = to_c64(p2[col * npw_full + pb]) * g_ptr[gg];
        d_S[t] = make_cplx<T>(v.re, v.im);
      } else {
        d_S[t] = make_cplx<T>(0.0, 0.0);
      }
    });
    gemm_batched(dev, 'C', 'N', no, nv, npw_k1, one, p1, npw_full, 0,
                 d_S, npw_k1, n_per_g, zero, d_B, no, nov, cg);
    parallel_for(dev, static_cast<i64>(cg) * nov, [=] __device__(i64 t) {
      const i64 gg = t / nov;
      const i64 rem = t - gg * nov;
      const i64 i = rem % no;
      const i64 a = rem / no;
      d_out[(i * nv + a) * ng + (g0 + gg)] = d_B[t];
    });
  }
}

// Build M^{(+)}(sp, k1 -> k2) [no][nv][ng] via zero-PW Mode-1 handoff from LrBandExchange::d_T.
template <class T>
void build_pair_handoff(Device& dev, const PwBasis& full, const LrBandTensorHandoff& ho,
                        const std::vector<std::unordered_map<i64, i32>>& pm_luts,
                        const std::vector<int>& pair_lookup,
                        const CanonSphere& sp_q, int sp, int k1, int k2,
                        const SpinBands& sb, T* d_out) {
  const int ng = sp_q.ng();
  if (ng == 0 || sb.no == 0 || sb.nv == 0) return;
  dev.zero(d_out, static_cast<std::size_t>(sb.no) * sb.nv * ng * sizeof(T));
  const int nk = ho.nk, nb = ho.nb;
  const int ka = std::min(k1, k2), kb = std::max(k1, k2);
  const bool swapped = (k1 > k2);
  const int pidx = pair_lookup[ka * nk + kb];
  if (pidx < 0) return;
  const auto& pm = ho.pairs[pidx];
  const auto& lut = pm_luts[pidx];

  int fold[3];
  for (int d = 0; d < 3; ++d) {
    fold[d] = static_cast<int>(std::llround(full.kfrac()[k2][d] - full.kfrac()[k1][d] - sp_q.q[d]));
  }
  std::vector<i32> h_src_g, h_dst_g;
  h_src_g.reserve(ng);
  h_dst_g.reserve(ng);
  for (int g = 0; g < ng; ++g) {
    int m0 = sp_q.miller[3 * g + 0] - fold[0];
    int m1 = sp_q.miller[3 * g + 1] - fold[1];
    int m2 = sp_q.miller[3 * g + 2] - fold[2];
    if (swapped) {
      m0 = -m0;
      m1 = -m1;
      m2 = -m2;
    }
    const auto it = lut.find(pack_miller(m0, m1, m2));
    if (it != lut.end()) {
      h_src_g.push_back(it->second);
      h_dst_g.push_back(g);
    }
  }
  const int nact = static_cast<int>(h_src_g.size());
  if (nact == 0) return;

  Arena& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 sf = static_cast<i64>(nb) * nb;
  const int no = sb.no, nv = sb.nv;
  const i64 nov = static_cast<i64>(no) * nv;
  const std::size_t one_slice = static_cast<std::size_t>(sf + static_cast<i64>(nb) * nv + nov) * sizeof(c64);
  const std::size_t avail = ar.capacity() - ar.used();
  const int chunk = std::min(nact, std::max(1, static_cast<int>(std::min<std::size_t>(64ULL << 20, avail / 3) /
                                                                std::max<std::size_t>(1, one_slice))));
  c64* d_Tg = ar.alloc<c64>(static_cast<i64>(chunk) * sf);
  c64* d_tmp = ar.alloc<c64>(static_cast<i64>(chunk) * nb * nv);
  c64* d_B = ar.alloc<c64>(static_cast<i64>(chunk) * nov);
  i32* d_src = ar.alloc<i32>(nact);
  i32* d_dst = ar.alloc<i32>(nact);
  dev.upload(d_src, h_src_g.data(), h_src_g.size() * sizeof(i32));
  dev.upload(d_dst, h_dst_g.data(), h_dst_g.size() * sizeof(i32));

  const c64* T_base = ho.d_T + (static_cast<i64>(sp) * ho.total_ng + pm.offset) * sf;
  const c64* U1_o = ho.d_U + (static_cast<i64>(sp) * nk + k1) * sf + static_cast<i64>(sb.o_lo) * nb;
  const c64* U2_v = ho.d_U + (static_cast<i64>(sp) * nk + k2) * sf + static_cast<i64>(sb.v_lo) * nb;
  const double inv_sqrt_nk = 1.0 / std::sqrt(static_cast<double>(nk));

  for (int g0 = 0; g0 < nact; g0 += chunk) {
    const int cg = std::min(chunk, nact - g0);
    const i32* src_p = d_src + g0;
    const i32* dst_p = d_dst + g0;
    parallel_for(dev, static_cast<i64>(cg) * sf, [=] __device__(i64 t) {
      const i64 gg = t / sf;
      const i64 elem = t - gg * sf;
      d_Tg[t] = T_base[static_cast<i64>(src_p[gg]) * sf + elem];
    });
    gemm_batched(dev, swapped ? 'C' : 'N', 'N', nb, nv, nb, c64{inv_sqrt_nk, 0.0},
                 d_Tg, nb, sf, U2_v, nb, 0, c64{0.0, 0.0}, d_tmp, nb, static_cast<i64>(nb) * nv, cg);
    gemm_batched(dev, 'C', 'N', no, nv, nb, c64{1.0, 0.0},
                 U1_o, nb, 0, d_tmp, nb, static_cast<i64>(nb) * nv, c64{0.0, 0.0}, d_B, no, nov, cg);
    parallel_for(dev, static_cast<i64>(cg) * nov, [=] __device__(i64 t) {
      const i64 gg = t / nov;
      const i64 rem = t - gg * nov;
      const i64 i = rem % no;
      const i64 a = rem / no;
      const c64 v = d_B[t];
      d_out[(i * nv + a) * ng + dst_p[gg]] = make_cplx<T>(v.re, v.im);
    });
  }
}

// Assemble B_minus = M^{(-)}(q; sp, k2) [no][nv][nrows_q] from M_src = M^{(+)}(neg_q; sp, k2) [no][nv][ng_q]
// (and optional 3 head rows for q=0 insulators): B_minus(head+g, i, a) = conj(M_src(inv_g[g], i, a)).
template <class T>
void pack_direct_block(Device& dev, const T* M_src, const c64* d_head_k, const i32* d_inv_g,
                       int ng, int head_rows, int no, int nv, bool conjugate_body,
                       double head_scale_extra, T* dst) {
  const int nrows = head_rows + ng;
  const i64 nov = static_cast<i64>(no) * nv;
  parallel_for(dev, nov * nrows, [=] __device__(i64 t) {
    const i64 r = t % nrows;
    const i64 col = t / nrows;
    if (r < head_rows) {
      const c64 h = d_head_k[col * 3 + r] * head_scale_extra;
      dst[t] = make_cplx<T>(h.re, h.im);
    } else {
      const i64 g = r - head_rows;
      const i64 src_g = conjugate_body ? static_cast<i64>(d_inv_g[g]) : g;
      const T v = M_src[col * ng + src_g];
      dst[t] = conjugate_body ? conj(v) : v;
    }
  });
}

// Pack projected (1 + ng) x (no * nv) block for a single Lebedev direction hat_q at q = 0.
template <class T>
void project_lebedev_block(Device& dev, const T* M_full, int ng, int no, int nv,
                           double qx, double qy, double qz, T* dst) {
  const int nr_src = 3 + ng;
  const int nr_dst = 1 + ng;
  const i64 nov = static_cast<i64>(no) * nv;
  parallel_for(dev, nov * nr_dst, [=] __device__(i64 t) {
    const i64 r = t % nr_dst;
    const i64 col = t / nr_dst;
    const T* src_col = M_full + col * nr_src;
    if (r == 0) {
      const c64 h0 = to_c64(src_col[0]);
      const c64 h1 = to_c64(src_col[1]);
      const c64 h2 = to_c64(src_col[2]);
      const double re = qx * h0.re + qy * h1.re + qz * h2.re;
      const double im = qx * h0.im + qy * h1.im + qz * h2.im;
      dst[t] = make_cplx<T>(re, im);
    } else {
      dst[t] = src_col[r + 2];
    }
  });
}

struct DevSpinTables {
  double* eo = nullptr;
  double* fo = nullptr;
  double* ev = nullptr;
  double* fv = nullptr;
  c64* head_plus = nullptr;
  c64* head_minus = nullptr;
};

struct QEvalStats {
  double ex2 = 0.0;
  double ho = 0.0;
  i64 rank_sum = 0;
  i64 rank_cnt = 0;
};

// Evaluate one q-orbit on a given Device using resident M_store (or streaming M_direct / M_exch callback).
template <class T>
QEvalStats eval_q_orbit(Device& dev, const XringContext& ctx, const std::array<DevSpinTables, 2>& d_sp,
                        const QOrbit& orb, const std::function<const T*(int, int, int, Arena&)>& get_pair_M,
                        const T* d_store_resident = nullptr, int pair_rank = 0, int pair_ranks = 1) {
  QEvalStats stats{};
  const int q_idx = orb.q_idx;
  const int q_neg = ctx.neg_q[q_idx];
  const bool self_inv_q = (q_idx == q_neg);
  const bool is_gamma_q = (ctx.pos[q_idx][0] == 0 && ctx.pos[q_idx][1] == 0 && ctx.pos[q_idx][2] == 0);
  const bool do_hw_q = is_gamma_q && ctx.do_hw;
  const int ng_q = ctx.spheres[q_idx].ng();
  const int head_rows = do_hw_q ? 3 : 0;
  const int nrows_q = head_rows + ng_q;
  if (nrows_q == 0) return stats;

  const int nk = ctx.nk;
  const int nspin = ctx.nspin;
  const int nomega = ctx.nomega;
  Arena& ar = dev.arena();
  ArenaScope qscope(ar);

  std::vector<int> kplus(nk), kminus(nk);
  for (int k = 0; k < nk; ++k) {
    kplus[k] = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[q_idx], 1, ctx.mesh)];
    kminus[k] = ctx.slot[shifted_idx(ctx.pos[k], ctx.pos[q_idx], -1, ctx.mesh)];
  }

  i32* d_inv_q = ng_q > 0 ? ar.alloc<i32>(ng_q) : nullptr;
  if (ng_q > 0) dev.upload(d_inv_q, ctx.spheres[q_idx].inv_g.data(), static_cast<std::size_t>(ng_q) * sizeof(i32));

  // Build direct A[sp][k] = M^{(+)}(q; sp, k) and B[sp][k] = M^{(-)}(q; sp, k) of shape [nrows_q x (no*nv)].
  std::array<std::vector<T*>, 2> d_A, d_B;
  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    if (no == 0 || nv == 0) continue;
    d_A[sp].resize(nk, nullptr);
    d_B[sp].resize(nk, nullptr);
    const i64 block_elems = static_cast<i64>(nrows_q) * no * nv;
    T* A_all = ar.alloc<T>(static_cast<i64>(nk) * block_elems);
    T* B_all = ar.alloc<T>(static_cast<i64>(nk) * block_elems);
    for (int k = 0; k < nk; ++k) {
      d_A[sp][k] = A_all + static_cast<i64>(k) * block_elems;
      d_B[sp][k] = B_all + static_cast<i64>(k) * block_elems;
      const c64* hp = do_hw_q ? (d_sp[sp].head_plus + static_cast<i64>(k) * no * nv * 3) : nullptr;
      const c64* hm = do_hw_q ? (d_sp[sp].head_minus + static_cast<i64>(k) * no * nv * 3) : nullptr;
      ArenaScope psc(ar);
      const T* src_p = get_pair_M(sp, k, kplus[k], ar);
      pack_direct_block<T>(dev, src_p, hp, d_inv_q, ng_q, head_rows, no, nv, false, 1.0, d_A[sp][k]);
      const T* src_m = get_pair_M(sp, k, kminus[k], ar);
      pack_direct_block<T>(dev, src_m, hm, d_inv_q, ng_q, head_rows, no, nv, true, 1.0, d_B[sp][k]);
    }
  }

  // --- Step 1: Assemble Q(q, iw) [nomega][nrows_q][nrows_q] in FP64 (exact match with periodic_rpa_gspace) ---
  // Batches k-points into large [nrows_q x (kc*nov)] GEMMs to avoid O(nk*nomega) micro-launches on dense k-meshes.
  const i64 mat_elems = static_cast<i64>(nrows_q) * nrows_q;
  c64* d_Q = ar.alloc_zero<c64>(static_cast<i64>(nomega) * mat_elems);
  {
    ArenaScope qm_sc(ar);
    i32* d_kplus = ar.alloc<i32>(nk);
    i32* d_kminus = ar.alloc<i32>(nk);
    dev.upload(d_kplus, kplus.data(), static_cast<std::size_t>(nk) * sizeof(i32));
    dev.upload(d_kminus, kminus.data(), static_cast<std::size_t>(nk) * sizeof(i32));
    const double gs = ctx.g_s;
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      const i64 nov = static_cast<i64>(no) * nv;
      if (nov == 0) continue;
      ArenaScope sp_sc(ar);
      const std::size_t one_k_b = static_cast<std::size_t>(nrows_q) * static_cast<std::size_t>(nov) * sizeof(c64);
      const std::size_t q_avail = ar.capacity() - ar.used();
      const std::size_t q_budget = std::min<std::size_t>(32ULL << 20, q_avail / 4);
      const int k_chunk = std::min(nk, std::max(1, static_cast<int>(q_budget / std::max<std::size_t>(1, one_k_b))));
      c64* d_S = ar.alloc<c64>(static_cast<i64>(k_chunk) * nrows_q * nov);
      const double* eo_sp = d_sp[sp].eo;
      const double* fo_sp = d_sp[sp].fo;
      const double* ev_sp = d_sp[sp].ev;
      const double* fv_sp = d_sp[sp].fv;
      for (int sgn = 0; sgn < 2; ++sgn) {
        const T* M_base = (sgn == 0) ? d_A[sp][0] : d_B[sp][0];
        const i32* d_kt = (sgn == 0) ? d_kplus : d_kminus;
        for (int k0 = 0; k0 < nk; k0 += k_chunk) {
          const int kc = std::min(k_chunk, nk - k0);
          const i64 kc_nov = static_cast<i64>(kc) * nov;
          const T* M_src = M_base + static_cast<i64>(k0) * nrows_q * nov;
          for (int iw = 0; iw < nomega; ++iw) {
            const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
            parallel_for(dev, kc_nov * nrows_q, [=] __device__(i64 t) {
              const i64 col = t / nrows_q;
              const i64 dk = col / nov;
              const i64 k = k0 + dk;
              const i64 kt = d_kt[k];
              const i64 ia = col - dk * nov;
              const int i = static_cast<int>(ia / nv);
              const int a = static_cast<int>(ia - static_cast<i64>(i) * nv);
              const double df = fo_sp[k * no + i] - fv_sp[kt * nv + a];
              const double de = ev_sp[kt * nv + a] - eo_sp[k * no + i];
              double sf = 0.0;
              if (df > 1.0e-12 && de > 1.0e-10) sf = sqrt(gs * df * de / (de * de + w2));
              d_S[t] = to_c64(M_src[t]) * sf;
            });
            gemm_batched(dev, 'N', 'C', nrows_q, nrows_q, static_cast<int>(kc_nov),
                         c64{1.0, 0.0}, d_S, nrows_q, 0, d_S, nrows_q, 0,
                         c64{1.0, 0.0}, d_Q + static_cast<i64>(iw) * mat_elems, nrows_q, 0, 1);
          }
        }
      }
    }
    // Enforce exact Hermitian symmetry on Q
    parallel_for(dev, static_cast<i64>(nomega) * mat_elems, [=] __device__(i64 idx) {
      const i64 iw = idx / mat_elems;
      const i64 loc = idx - iw * mat_elems;
      const i64 r = loc % nrows_q, c = loc / nrows_q;
      if (r <= c) {
        const i64 j = iw * mat_elems + r * nrows_q + c;
        const c64 a = (d_Q[idx] + conj(d_Q[j])) * 0.5;
        d_Q[idx] = (r == c) ? c64{a.re, 0.0} : a;
        d_Q[j] = (r == c) ? c64{a.re, 0.0} : conj(a);
      }
    });
  }

  // --- Step 2: Eigendecompose Q(q, iw) and extract low-rank Delta M_x = L_w L_w^H ---
  // For general q (or metals): L_w is [nrows_q x r_w] directly from heev_batched(d_Q).
  // For q=0 insulators (do_hw_q):
  //   - L_dir[w][d] is [(1 + ng_q) x r_{w,d}] for exact 13-dir coupled (q=0, k1==k2) pairs,
  //   - L_bar[w] is [(3 + ng_q) x r_bar_w] folded over 13 Lebedev directions for k1 != k2 pairs.
  std::vector<int> r_main(nomega, 0);
  std::vector<T*> L_main(nomega, nullptr);
  std::vector<int> r_dir(do_hw_q ? nomega * 13 : 0, 0);
  std::vector<T*> L_dir(do_hw_q ? nomega * 13 : 0, nullptr);

  if (!do_hw_q) {
    double* d_evals = ar.alloc<double>(static_cast<i64>(nomega) * nrows_q);
    heev_batched(dev, d_Q, nrows_q, d_evals, nomega, false);
    std::vector<double> h_evals(static_cast<std::size_t>(nomega) * nrows_q);
    dev.download(h_evals.data(), d_evals, h_evals.size() * sizeof(double));

    for (int iw = 0; iw < nomega; ++iw) {
      int first = nrows_q;
      for (int c = 0; c < nrows_q; ++c) {
        const double dm = delta_mx(h_evals[static_cast<std::size_t>(iw) * nrows_q + c], ctx.mode);
        if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
          first = c;
          break;
        }
      }
      const int rw = nrows_q - first;
      r_main[iw] = rw;
      stats.rank_sum += rw;
      stats.rank_cnt += 1;
      if (rw == 0) continue;
      std::vector<double> h_sdm(rw);
      for (int c = 0; c < rw; ++c)
        h_sdm[c] = std::sqrt(delta_mx(h_evals[static_cast<std::size_t>(iw) * nrows_q + first + c], ctx.mode));
      double* d_sdm = ar.alloc<double>(rw);
      dev.upload(d_sdm, h_sdm.data(), static_cast<std::size_t>(rw) * sizeof(double));
      L_main[iw] = ar.alloc<T>(static_cast<i64>(nrows_q) * rw);
      const c64* U_src = d_Q + static_cast<i64>(iw) * mat_elems + static_cast<i64>(first) * nrows_q;
      T* L_dst = L_main[iw];
      parallel_for(dev, static_cast<i64>(nrows_q) * rw, [=] __device__(i64 t) {
        const i64 col = t / nrows_q;
        const c64 v = U_src[t] * d_sdm[col];
        L_dst[t] = make_cplx<T>(v.re, v.im);
      });
    }
  } else {
    // q = 0 insulator: project Q(3+ng) -> 13 Lebedev Q_d(1+ng), batch eigendecompose,
    // keep L_dir[w, d] for coupled k1 == k2 AND fold Delta M_bar(3+ng) for k1 != k2!
    const int n1 = 1 + ng_q;
    const i64 n1_sq = static_cast<i64>(n1) * n1;
    const int n_wd = nomega * 13;
    c64* d_Qd = ar.alloc<c64>(static_cast<i64>(n_wd) * n1_sq);
    double* d_qvec = ar.alloc<double>(13 * 4);
    {
      std::vector<double> h_qv(13 * 4);
      for (int d = 0; d < 13; ++d) {
        h_qv[4 * d + 0] = kLebedev26[d].x;
        h_qv[4 * d + 1] = kLebedev26[d].y;
        h_qv[4 * d + 2] = kLebedev26[d].z;
        h_qv[4 * d + 3] = kLebedev26[d].w;
      }
      dev.upload(d_qvec, h_qv.data(), h_qv.size() * sizeof(double));
    }
    parallel_for(dev, static_cast<i64>(n_wd) * n1_sq, [=] __device__(i64 idx) {
      const i64 wd = idx / n1_sq;
      const i64 iw = wd / 13, d = wd - iw * 13;
      const i64 loc = idx - wd * n1_sq;
      const i64 r = loc % n1, c = loc / n1;
      const c64* Qw = d_Q + iw * mat_elems;
      const double qx = d_qvec[4 * d + 0], qy = d_qvec[4 * d + 1], qz = d_qvec[4 * d + 2];
      const double qv[3] = {qx, qy, qz};
      if (r == 0 && c == 0) {
        double s = 0.0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) s += qv[a] * Qw[b * nrows_q + a].re * qv[b];
        d_Qd[idx] = c64{s, 0.0};
      } else if (r == 0) {
        c64 s{0.0, 0.0};
        for (int a = 0; a < 3; ++a) s += Qw[(c + 2) * nrows_q + a] * qv[a];
        d_Qd[idx] = s;
      } else if (c == 0) {
        c64 s{0.0, 0.0};
        for (int b = 0; b < 3; ++b) s += Qw[b * nrows_q + (r + 2)] * qv[b];
        d_Qd[idx] = s;
      } else {
        d_Qd[idx] = Qw[(c + 2) * nrows_q + (r + 2)];
      }
    });
    double* d_evals_d = ar.alloc<double>(static_cast<i64>(n_wd) * n1);
    heev_batched(dev, d_Qd, n1, d_evals_d, n_wd, false);
    std::vector<double> h_evals_d(static_cast<std::size_t>(n_wd) * n1);
    dev.download(h_evals_d.data(), d_evals_d, h_evals_d.size() * sizeof(double));

    // Reuse d_Q to accumulate folded Delta M_bar[nomega][nrows_q][nrows_q] for k1 != k2 pairs!
    const bool need_offdiag = (nk > 1);
    if (need_offdiag) dev.zero(d_Q, static_cast<std::size_t>(nomega) * mat_elems * sizeof(c64));
    c64* d_dMd = need_offdiag ? ar.alloc<c64>(n1_sq) : nullptr;
    c64* d_Ltmp = need_offdiag ? ar.alloc<c64>(n1_sq) : nullptr;

    for (int iw = 0; iw < nomega; ++iw) {
      for (int d = 0; d < 13; ++d) {
        const int wd = iw * 13 + d;
        int first = n1;
        for (int c = 0; c < n1; ++c) {
          const double dm = delta_mx(h_evals_d[static_cast<std::size_t>(wd) * n1 + c], ctx.mode);
          if ((ctx.lr_tol > 0.0 && dm > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && dm > 0.0)) {
            first = c;
            break;
          }
        }
        const int rw = n1 - first;
        r_dir[wd] = rw;
        if (!need_offdiag) {
          stats.rank_sum += rw;
          stats.rank_cnt += 1;
        }
        if (rw == 0 || !need_offdiag) continue;
        std::vector<double> h_sdm(rw);
        for (int c = 0; c < rw; ++c)
          h_sdm[c] = std::sqrt(delta_mx(h_evals_d[static_cast<std::size_t>(wd) * n1 + first + c], ctx.mode));
        ArenaScope lsc(ar);
        double* d_sdm = ar.alloc<double>(rw);
        dev.upload(d_sdm, h_sdm.data(), static_cast<std::size_t>(rw) * sizeof(double));
        const c64* U_src = d_Qd + static_cast<i64>(wd) * n1_sq + static_cast<i64>(first) * n1;
        parallel_for(dev, static_cast<i64>(n1) * rw, [=] __device__(i64 t) {
          const i64 col = t / n1;
          d_Ltmp[t] = U_src[t] * d_sdm[col];
        });
        gemm_batched(dev, 'N', 'C', n1, n1, rw, c64{1.0, 0.0}, d_Ltmp, n1, 0,
                     d_Ltmp, n1, 0, c64{0.0, 0.0}, d_dMd, n1, 0, 1);
        const double wd_w = kLebedev26[d].w;
        const double qx = kLebedev26[d].x, qy = kLebedev26[d].y, qz = kLebedev26[d].z;
        c64* dM_bar_w = d_Q + static_cast<i64>(iw) * mat_elems;
        parallel_for(dev, mat_elems, [=] __device__(i64 loc) {
          const i64 r = loc % nrows_q, c = loc / nrows_q;
          const double qv[3] = {qx, qy, qz};
          c64 add{0.0, 0.0};
          if (r < 3 && c < 3) {
            add = d_dMd[0] * (wd_w * qv[r] * qv[c]);
          } else if (r < 3) {
            add = d_dMd[(c - 2) * n1 + 0] * (wd_w * qv[r]);
          } else if (c < 3) {
            add = d_dMd[0 * n1 + (r - 2)] * (wd_w * qv[c]);
          } else {
            add = d_dMd[(c - 2) * n1 + (r - 2)] * wd_w;
          }
          dM_bar_w[loc] += add;
        });
      }
    }
    // Allocate persistent L_dir[0..n_wd-1] in qscope and populate cleanly.
    i64 total_ldir_elems = 0;
    for (int wd = 0; wd < n_wd; ++wd) total_ldir_elems += static_cast<i64>(n1) * r_dir[wd];
    T* L_dir_pool = total_ldir_elems > 0 ? ar.alloc<T>(total_ldir_elems) : nullptr;
    {
      ArenaScope lsc(ar);
      double* d_sdm = ar.alloc<double>(n1);
      i64 off = 0;
      for (int wd = 0; wd < n_wd; ++wd) {
        const int rw = r_dir[wd];
        if (rw == 0) continue;
        L_dir[wd] = L_dir_pool + off;
        off += static_cast<i64>(n1) * rw;
        const int first = n1 - rw;
        std::vector<double> h_sdm(rw);
        for (int c = 0; c < rw; ++c)
          h_sdm[c] = std::sqrt(delta_mx(h_evals_d[static_cast<std::size_t>(wd) * n1 + first + c], ctx.mode));
        dev.upload(d_sdm, h_sdm.data(), static_cast<std::size_t>(rw) * sizeof(double));
        const c64* U_src = d_Qd + static_cast<i64>(wd) * n1_sq + static_cast<i64>(first) * n1;
        T* L_dst = L_dir[wd];
        parallel_for(dev, static_cast<i64>(n1) * rw, [=] __device__(i64 t) {
          const i64 col = t / n1;
          const c64 v = U_src[t] * d_sdm[col];
          L_dst[t] = make_cplx<T>(v.re, v.im);
        });
      }
    }
    if (need_offdiag) {
      // Symmetrize folded Delta M_bar and eigendecompose for low-rank L_main[iw]
      parallel_for(dev, static_cast<i64>(nomega) * mat_elems, [=] __device__(i64 idx) {
        const i64 iw = idx / mat_elems;
        const i64 loc = idx - iw * mat_elems;
        const i64 r = loc % nrows_q, c = loc / nrows_q;
        if (r <= c) {
          const i64 j = iw * mat_elems + r * nrows_q + c;
          const c64 a = (d_Q[idx] + conj(d_Q[j])) * 0.5;
          d_Q[idx] = (r == c) ? c64{a.re, 0.0} : a;
          d_Q[j] = (r == c) ? c64{a.re, 0.0} : conj(a);
        }
      });
      double* d_evals_b = ar.alloc<double>(static_cast<i64>(nomega) * nrows_q);
      heev_batched(dev, d_Q, nrows_q, d_evals_b, nomega, false);
      std::vector<double> h_evals_b(static_cast<std::size_t>(nomega) * nrows_q);
      dev.download(h_evals_b.data(), d_evals_b, h_evals_b.size() * sizeof(double));

      i64 total_lbar = 0;
      for (int iw = 0; iw < nomega; ++iw) {
        int first = nrows_q;
        for (int c = 0; c < nrows_q; ++c) {
          const double lam = h_evals_b[static_cast<std::size_t>(iw) * nrows_q + c];
          if ((ctx.lr_tol > 0.0 && lam > ctx.lr_tol) || (ctx.lr_tol <= 0.0 && lam > 0.0)) {
            first = c;
            break;
          }
        }
        r_main[iw] = nrows_q - first;
        stats.rank_sum += r_main[iw];
        stats.rank_cnt += 1;
        total_lbar += static_cast<i64>(nrows_q) * r_main[iw];
      }
      T* L_bar_pool = total_lbar > 0 ? ar.alloc<T>(total_lbar) : nullptr;
      ArenaScope lsc(ar);
      double* d_sdm = ar.alloc<double>(nrows_q);
      i64 off = 0;
      for (int iw = 0; iw < nomega; ++iw) {
        const int rw = r_main[iw];
        if (rw == 0) continue;
        L_main[iw] = L_bar_pool + off;
        off += static_cast<i64>(nrows_q) * rw;
        const int first = nrows_q - rw;
        std::vector<double> h_sdm(rw);
        for (int c = 0; c < rw; ++c)
          h_sdm[c] = std::sqrt(std::max(0.0, h_evals_b[static_cast<std::size_t>(iw) * nrows_q + first + c]));
        dev.upload(d_sdm, h_sdm.data(), static_cast<std::size_t>(rw) * sizeof(double));
        const c64* U_src = d_Q + static_cast<i64>(iw) * mat_elems + static_cast<i64>(first) * nrows_q;
        T* L_dst = L_main[iw];
        parallel_for(dev, static_cast<i64>(nrows_q) * rw, [=] __device__(i64 t) {
          const i64 col = t / nrows_q;
          const c64 v = U_src[t] * d_sdm[col];
          L_dst[t] = make_cplx<T>(v.re, v.im);
        });
      }
    }
  }

  // --- Step 3: Build canonical (k1, k2) pair list with TR pair folding & optional pair sharding ---
  struct PairJob {
    int k1, k2, p_idx;
    double pair_w;
  };
  std::vector<PairJob> jobs;
  jobs.reserve(static_cast<std::size_t>(nk) * nk);
  for (int k1 = 0; k1 < nk; ++k1) {
    for (int k2 = 0; k2 < nk; ++k2) {
      double pw = 1.0;
      if (self_inv_q) {
        if (k1 > k2) continue;
        pw = (k1 == k2) ? 1.0 : 2.0;
      } else if (ctx.has_tr) {
        const int pid = k1 * nk + k2;
        const int partner = ctx.neg_k[k2] * nk + ctx.neg_k[k1];
        if (pid > partner) continue;
        pw = (pid == partner) ? 1.0 : 2.0;
      }
      const int kb = kminus[k2];
      const int p_idx = ctx.pair_q[k1 * nk + kb];
      jobs.push_back({k1, k2, p_idx, pw});
    }
  }
  // Group jobs by p_idx so streaming mode builds exchange pairs ONCE per p_idx!
  std::sort(jobs.begin(), jobs.end(), [](const PairJob& a, const PairJob& b) {
    if (a.p_idx != b.p_idx) return a.p_idx < b.p_idx;
    if (a.k1 != b.k1) return a.k1 < b.k1;
    return a.k2 < b.k2;
  });

  // Apply optional rank sharding over jobs when sharding inside a single q-orbit (e.g. nk==1 or nq==1)
  if (pair_ranks > 1) {
    std::vector<PairJob> mine;
    for (std::size_t idx = 0; idx < jobs.size(); ++idx) {
      if (static_cast<int>(idx % static_cast<std::size_t>(pair_ranks)) == pair_rank) mine.push_back(jobs[idx]);
    }
    jobs.swap(mine);
  }
  if (jobs.empty()) return stats;

  // Precompute Atilde[sp][iw][k] = L_main[iw]^H * A[sp][k] and Btilde[sp][iw][k] = L_main[iw]^H * B[sp][k]
  // ONCE per (q, iw) for all uncoupled pairs (all pairs if !do_hw_q, or all k1 != k2 if do_hw_q).
  std::array<std::vector<T*>, 2> Atilde, Btilde;
  i64 total_rw = 0;
  for (int iw = 0; iw < nomega; ++iw) total_rw += r_main[iw];
  const T one = make_cplx<T>(1.0, 0.0);
  const T zero = make_cplx<T>(0.0, 0.0);
  if (total_rw > 0) {
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      const i64 nov = static_cast<i64>(no) * nv;
      if (nov == 0) continue;
      Atilde[sp].resize(static_cast<std::size_t>(nomega) * nk, nullptr);
      Btilde[sp].resize(static_cast<std::size_t>(nomega) * nk, nullptr);
      T* pool_a = ar.alloc<T>(total_rw * nk * nov);
      T* pool_b = ar.alloc<T>(total_rw * nk * nov);
      i64 off = 0;
      for (int iw = 0; iw < nomega; ++iw) {
        const int rw = r_main[iw];
        if (rw == 0) continue;
        T* ap_w = pool_a + off;
        T* bp_w = pool_b + off;
        for (int k = 0; k < nk; ++k) {
          Atilde[sp][static_cast<std::size_t>(iw) * nk + k] = ap_w + static_cast<i64>(k) * rw * nov;
          Btilde[sp][static_cast<std::size_t>(iw) * nk + k] = bp_w + static_cast<i64>(k) * rw * nov;
        }
        off += static_cast<i64>(nk) * rw * nov;
        // Project all nk contiguous k-blocks in 2 single GEMMs instead of 2*nk micro-launches!
        gemm_batched(dev, 'C', 'N', rw, static_cast<int>(static_cast<i64>(nk) * nov), nrows_q, one,
                     L_main[iw], nrows_q, 0, d_A[sp][0], nrows_q, 0, zero, ap_w, rw, 0, 1);
        gemm_batched(dev, 'C', 'N', rw, static_cast<int>(static_cast<i64>(nk) * nov), nrows_q, one,
                     L_main[iw], nrows_q, 0, d_B[sp][0], nrows_q, 0, zero, bp_w, rw, 0, 1);
      }
    }
  }

  // For q=0 insulators with k1 != k2, EX2 uses 1/2 * diag(1/3 I_3, I_ng): prepare head-scaled copy A_ex2!
  std::array<std::vector<T*>, 2> d_A_ex2 = d_A;
  if (do_hw_q && nk > 1) {
    for (int sp = 0; sp < nspin; ++sp) {
      const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
      const i64 nov = static_cast<i64>(no) * nv;
      if (nov == 0) continue;
      const i64 blk = static_cast<i64>(nrows_q) * nov;
      T* pool = ar.alloc<T>(static_cast<i64>(nk) * blk);
      for (int k = 0; k < nk; ++k) {
        d_A_ex2[sp][k] = pool + static_cast<i64>(k) * blk;
        const T* src = d_A[sp][k];
        T* dst = d_A_ex2[sp][k];
        parallel_for(dev, blk, [=] __device__(i64 t) {
          const i64 r = t % nrows_q;
          const c64 v = to_c64(src[t]) * (r < 3 ? (1.0 / 3.0) : 1.0);
          dst[t] = make_cplx<T>(v.re, v.im);
        });
      }
    }
  }

  double* d_acc = ar.alloc_zero<double>(2);  // d_acc[0] = ex2, d_acc[1] = ho

  // --- Step 4: Contract all (k1, k2) pairs grouped by exchange momentum p ---
  std::size_t j_cursor = 0;
  while (j_cursor < jobs.size()) {
    const int p_idx = jobs[j_cursor].p_idx;
    std::size_t j_end = j_cursor + 1;
    while (j_end < jobs.size() && jobs[j_end].p_idx == p_idx) ++j_end;

    const bool is_gamma_p = (ctx.pos[p_idx][0] == 0 && ctx.pos[p_idx][1] == 0 && ctx.pos[p_idx][2] == 0);
    const bool coupled_q0_p0 = do_hw_q && is_gamma_p;
    const bool add_p0_head = (!do_hw_q) && is_gamma_p && ctx.do_hw;
    const int ng_p = ctx.spheres[p_idx].ng();
    const int p_head_rows = add_p0_head ? 3 : 0;
    const int nrows_p = p_head_rows + ng_p;
    if (!coupled_q0_p0 && nrows_p == 0) {
      j_cursor = j_end;
      continue;
    }

    ArenaScope pscope(ar);
    i32* d_inv_p = ng_p > 0 ? ar.alloc<i32>(ng_p) : nullptr;
    if (ng_p > 0) dev.upload(d_inv_p, ctx.spheres[p_idx].inv_g.data(), static_cast<std::size_t>(ng_p) * sizeof(i32));

    // --- Fast path: collapse (i, j) AND batch up to 128 (k1, k2) pairs sharing p_idx into [nov x nov] GEMMs ---
    // Cuts 5x5x5 Fe BCC from ~55M tiny 12x12 launches down to ~130k saturated batched 120x120 launches!
    if (!coupled_q0_p0) {
      const double p_hscale = add_p0_head ? (1.0 / std::sqrt(3.0)) : 1.0;
      const std::size_t j_cnt = j_end - j_cursor;
      for (int sp = 0; sp < nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        const i64 nov2 = nov * nov;
        const i64 nv2 = static_cast<i64>(nv) * nv;
        if (no == 0 || nv == 0) continue;

        const bool use_order_b = (ctx.contraction_order == 2) ||
                                 (ctx.contraction_order == 0 && (2 * nrows_p < nv));
        const bool use_full_batch = !use_order_b && (nov <= 512);

        if (use_full_batch) {
          ArenaScope bsc(ar);
          const i64 stride_p = static_cast<i64>(nrows_p) * nov;
          const i64 stride_q = static_cast<i64>(nrows_q) * nov;
          const std::size_t per_pair =
              (2ULL * static_cast<std::size_t>(stride_p + stride_q) + 2ULL * static_cast<std::size_t>(nov2)) *
                  sizeof(T) +
              64ULL;
          const std::size_t b_avail = ar.capacity() - ar.used();
          const std::size_t b_budget = std::min<std::size_t>(256ULL << 20, b_avail / 2);
          const int bk_max = static_cast<int>(std::min<std::size_t>(
              j_cnt, std::min<std::size_t>(128, std::max<std::size_t>(1, b_budget / std::max<std::size_t>(1, per_pair)))));

          T* d_C_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_p);
          T* d_E_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_p);
          T* d_A_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_q);
          T* d_B_batch = ar.alloc<T>(static_cast<i64>(bk_max) * stride_q);
          T* d_K_batch = ar.alloc<T>(static_cast<i64>(bk_max) * nov2);
          T* d_D_batch = ar.alloc<T>(static_cast<i64>(bk_max) * nov2);
          i32* d_meta = ar.alloc<i32>(4LL * bk_max);
          double* d_pscale = ar.alloc<double>(bk_max);
          i64* d_offs = d_store_resident ? ar.alloc<i64>(2LL * bk_max) : nullptr;

          std::vector<i32> h_meta(4 * static_cast<std::size_t>(bk_max));
          std::vector<double> h_pscale(static_cast<std::size_t>(bk_max));
          std::vector<i64> h_offs(d_store_resident ? 2 * static_cast<std::size_t>(bk_max) : 0);

          const c64* d_hp_all = add_p0_head ? d_sp[sp].head_plus : nullptr;
          const c64* d_hm_all = add_p0_head ? d_sp[sp].head_minus : nullptr;
          const T* A_pool = d_A_ex2[sp][0];
          const T* B_pool = d_B[sp][0];

          for (std::size_t c0 = j_cursor; c0 < j_end; c0 += static_cast<std::size_t>(bk_max)) {
            const int bk = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(bk_max), j_end - c0));
            for (int p = 0; p < bk; ++p) {
              const PairJob& job = jobs[c0 + static_cast<std::size_t>(p)];
              const int k1 = job.k1, k2 = job.k2;
              const int ka = kplus[k1], kb = kminus[k2];
              h_meta[4 * p + 0] = k1;
              h_meta[4 * p + 1] = ka;
              h_meta[4 * p + 2] = k2;
              h_meta[4 * p + 3] = kb;
              h_pscale[p] = ctx.g_s * orb.q_weight * job.pair_w;
              if (d_store_resident) {
                h_offs[2 * p + 0] = ctx.pair_off[sp][k1 * nk + kb];
                h_offs[2 * p + 1] = ctx.pair_off[sp][k2 * nk + ka];
              }
            }
            dev.upload(d_meta, h_meta.data(), static_cast<std::size_t>(4 * bk) * sizeof(i32));
            dev.upload(d_pscale, h_pscale.data(), static_cast<std::size_t>(bk) * sizeof(double));

            if (d_store_resident) {
              dev.upload(d_offs, h_offs.data(), static_cast<std::size_t>(2 * bk) * sizeof(i64));
              parallel_for(dev, static_cast<i64>(bk) * stride_p, [=] __device__(i64 t) {
                const i64 p = t / stride_p;
                const i64 rem = t - p * stride_p;
                const i64 col = rem / nrows_p;
                const i64 r = rem - col * nrows_p;
                if (r < p_head_rows) {
                  const i64 k1 = d_meta[4 * p + 0];
                  const i64 k2 = d_meta[4 * p + 2];
                  const c64 hc = d_hp_all[(k1 * nov + col) * 3 + r] * p_hscale;
                  const c64 he = d_hm_all[(k2 * nov + col) * 3 + r] * p_hscale;
                  d_C_batch[t] = make_cplx<T>(hc.re, hc.im);
                  d_E_batch[t] = make_cplx<T>(he.re, he.im);
                } else {
                  const i64 g = r - p_head_rows;
                  const T* src_c = d_store_resident + d_offs[2 * p + 0];
                  const T* src_e = d_store_resident + d_offs[2 * p + 1];
                  d_C_batch[t] = src_c[col * ng_p + g];
                  d_E_batch[t] = conj(src_e[col * ng_p + static_cast<i64>(d_inv_p[g])]);
                }
              });
            } else {
              for (int p = 0; p < bk; ++p) {
                ArenaScope csc(ar);
                const int k1 = h_meta[4 * p + 0], ka = h_meta[4 * p + 1];
                const int k2 = h_meta[4 * p + 2], kb = h_meta[4 * p + 3];
                const c64* hp1 = add_p0_head ? (d_hp_all + static_cast<i64>(k1) * nov * 3) : nullptr;
                const c64* hm2 = add_p0_head ? (d_hm_all + static_cast<i64>(k2) * nov * 3) : nullptr;
                const T* src_c = get_pair_M(sp, k1, kb, ar);
                pack_direct_block<T>(dev, src_c, hp1, d_inv_p, ng_p, p_head_rows, no, nv, false, p_hscale,
                                     d_C_batch + static_cast<i64>(p) * stride_p);
                const T* src_e = get_pair_M(sp, k2, ka, ar);
                pack_direct_block<T>(dev, src_e, hm2, d_inv_p, ng_p, p_head_rows, no, nv, true, p_hscale,
                                     d_E_batch + static_cast<i64>(p) * stride_p);
              }
            }

            // Gather bk slices of A_ex2(k1) and B(k2) into contiguous [bk][nrows_q x nov] batches
            parallel_for(dev, static_cast<i64>(bk) * stride_q, [=] __device__(i64 t) {
              const i64 p = t / stride_q;
              const i64 loc = t - p * stride_q;
              const i64 k1 = d_meta[4 * p + 0];
              const i64 k2 = d_meta[4 * p + 2];
              d_A_batch[t] = A_pool[k1 * stride_q + loc];
              d_B_batch[t] = B_pool[k2 * stride_q + loc];
            });

            // 1) Bare exchange K_conj[p] = C[p]^H * E[p] ([nov x nov], computed ONCE and reused across all iw!)
            gemm_batched(dev, 'C', 'N', static_cast<int>(nov), static_cast<int>(nov), nrows_p,
                         one, d_C_batch, nrows_p, stride_p, d_E_batch, nrows_p, stride_p,
                         zero, d_K_batch, static_cast<int>(nov), nov2, bk);

            // 2) Analytic EX2: D[p] = B[p]^H * A_ex2[p] ([nov x nov], zero omega-loop!)
            gemm_batched(dev, 'C', 'N', static_cast<int>(nov), static_cast<int>(nov), nrows_q,
                         one, d_B_batch, nrows_q, stride_q, d_A_batch, nrows_q, stride_q,
                         zero, d_D_batch, static_cast<int>(nov), nov2, bk);
            launch_ex2_full_batch<T>(dev, d_D_batch, d_K_batch,
                                     d_sp[sp].eo, d_sp[sp].fo, d_sp[sp].ev, d_sp[sp].fv,
                                     d_meta, d_pscale, bk, no, nv, 0.5, d_acc + 0);

            // 3) Higher-order screening across all nomega frequencies (reusing d_A_batch/d_B_batch since rw <= nrows_q)
            if (total_rw > 0) {
              for (int iw = 0; iw < nomega; ++iw) {
                const int rw = r_main[iw];
                if (rw == 0) continue;
                const i64 stride_w = static_cast<i64>(rw) * nov;
                const T* At_pool = Atilde[sp][static_cast<std::size_t>(iw) * nk];
                const T* Bt_pool = Btilde[sp][static_cast<std::size_t>(iw) * nk];
                parallel_for(dev, static_cast<i64>(bk) * stride_w, [=] __device__(i64 t) {
                  const i64 p = t / stride_w;
                  const i64 loc = t - p * stride_w;
                  const i64 k1 = d_meta[4 * p + 0];
                  const i64 k2 = d_meta[4 * p + 2];
                  d_A_batch[t] = At_pool[k1 * stride_w + loc];
                  d_B_batch[t] = Bt_pool[k2 * stride_w + loc];
                });
                gemm_batched(dev, 'C', 'N', static_cast<int>(nov), static_cast<int>(nov), rw,
                             one, d_B_batch, rw, stride_w, d_A_batch, rw, stride_w,
                             zero, d_D_batch, static_cast<int>(nov), nov2, bk);
                const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
                launch_ho_full_batch<T>(dev, d_D_batch, d_K_batch,
                                        d_sp[sp].eo, d_sp[sp].fo, d_sp[sp].ev, d_sp[sp].fv,
                                        d_meta, d_pscale, bk, no, nv, w2, -ctx.w_omegas[iw], d_acc + 1);
              }
            }
          }
          continue;
        }

        // Large-supercell (nov > 512) or Order-B per-pair path
        for (std::size_t ji = j_cursor; ji < j_end; ++ji) {
          const PairJob& job = jobs[ji];
          const int k1 = job.k1, k2 = job.k2;
          const int ka = kplus[k1], kb = kminus[k2];
          const double base_pref = ctx.g_s * orb.q_weight * job.pair_w;
          const double* e_o1 = d_sp[sp].eo + static_cast<i64>(k1) * no;
          const double* f_o1 = d_sp[sp].fo + static_cast<i64>(k1) * no;
          const double* e_v1 = d_sp[sp].ev + static_cast<i64>(ka) * nv;
          const double* f_v1 = d_sp[sp].fv + static_cast<i64>(ka) * nv;
          const double* e_o2 = d_sp[sp].eo + static_cast<i64>(k2) * no;
          const double* f_o2 = d_sp[sp].fo + static_cast<i64>(k2) * no;
          const double* e_v2 = d_sp[sp].ev + static_cast<i64>(kb) * nv;
          const double* f_v2 = d_sp[sp].fv + static_cast<i64>(kb) * nv;

          ArenaScope pair_sc(ar);
          T* d_C = ar.alloc<T>(static_cast<i64>(nrows_p) * nov);
          T* d_E = ar.alloc<T>(static_cast<i64>(nrows_p) * nov);
          {
            ArenaScope csc(ar);
            const c64* hp1 = add_p0_head ? (d_sp[sp].head_plus + static_cast<i64>(k1) * nov * 3) : nullptr;
            const c64* hm2 = add_p0_head ? (d_sp[sp].head_minus + static_cast<i64>(k2) * nov * 3) : nullptr;
            const T* src_c = get_pair_M(sp, k1, kb, ar);
            pack_direct_block<T>(dev, src_c, hp1, d_inv_p, ng_p, p_head_rows, no, nv, false, p_hscale, d_C);
            const T* src_e = get_pair_M(sp, k2, ka, ar);
            pack_direct_block<T>(dev, src_e, hm2, d_inv_p, ng_p, p_head_rows, no, nv, true, p_hscale, d_E);
          }

          const std::size_t avail = ar.capacity() - ar.used();
          const std::size_t per_j_a = static_cast<std::size_t>(2LL * nv2) * sizeof(T);
          const int jb_a = std::min(no, std::max(1, static_cast<int>(std::min<std::size_t>(64ULL << 20, avail / 3) /
                                                                      std::max<std::size_t>(1, per_j_a))));
          T* d_K = ar.alloc<T>(static_cast<i64>(jb_a) * nv2);
          T* d_D = ar.alloc<T>(static_cast<i64>(jb_a) * nv2);

          const T* A_ex2_k1 = d_A_ex2[sp][k1];
          const T* B_k2 = d_B[sp][k2];

          for (int i = 0; i < no; ++i) {
            const T* A_i = A_ex2_k1 + static_cast<i64>(i) * nrows_q * nv;
            const T* C_i = d_C + static_cast<i64>(i) * nrows_p * nv;
            for (int j0 = 0; j0 < no; j0 += jb_a) {
              const int jb = std::min(jb_a, no - j0);
              const T* B_j = B_k2 + static_cast<i64>(j0) * nrows_q * nv;
              const T* E_j = d_E + static_cast<i64>(j0) * nrows_p * nv;

              // 1) Bare exchange K_conj = C_i^H * E_j (computed ONCE, reused by EX2 and all Order-A frequencies!)
              gemm_batched(dev, 'C', 'N', nv, nv, nrows_p, one, C_i, nrows_p, 0,
                           E_j, nrows_p, static_cast<i64>(nrows_p) * nv, zero, d_K, nv, nv2, jb);

              // 2) Analytic EX2: D = B_j^H * A_i (zero omega-loop!)
              gemm_batched(dev, 'C', 'N', nv, nv, nrows_q, one, B_j, nrows_q, static_cast<i64>(nrows_q) * nv,
                           A_i, nrows_q, 0, zero, d_D, nv, nv2, jb);
              launch_ex2_accum<T>(dev, d_D, d_K, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2,
                                  i, j0, jb, nv, 0.5 * base_pref, d_acc + 0);

              // 3A) Higher-order screening via Order A (reuses d_K in L2/VRAM!)
              if (!use_order_b && total_rw > 0) {
                for (int iw = 0; iw < nomega; ++iw) {
                  const int rw = r_main[iw];
                  if (rw == 0) continue;
                  const T* At_i = Atilde[sp][static_cast<std::size_t>(iw) * nk + k1] + static_cast<i64>(i) * rw * nv;
                  const T* Bt_j = Btilde[sp][static_cast<std::size_t>(iw) * nk + k2] + static_cast<i64>(j0) * rw * nv;
                  gemm_batched(dev, 'C', 'N', nv, nv, rw, one, Bt_j, rw, static_cast<i64>(rw) * nv,
                               At_i, rw, 0, zero, d_D, nv, nv2, jb);
                  const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
                  launch_ho_order_a<T>(dev, d_D, d_K, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2,
                                       i, j0, jb, nv, w2, -base_pref * ctx.w_omegas[iw], d_acc + 1);
                }
              }
            }
          }

          // 3B) Higher-order screening via Order B (virtual-first, O(no^2 * nv * ng_p * r_w) when 2 * ng_p < nv)
          if (use_order_b && total_rw > 0) {
            int max_rw = 0;
            for (int iw = 0; iw < nomega; ++iw) max_rw = std::max(max_rw, r_main[iw]);
            ArenaScope bsc(ar);
            T* At_scaled = ar.alloc<T>(static_cast<i64>(max_rw) * nov);
            T* Bt_scaled = ar.alloc<T>(static_cast<i64>(max_rw) * nov);
            const i64 rg_max = static_cast<i64>(max_rw) * nrows_p;
            const std::size_t b_avail = ar.capacity() - ar.used();
            const int jb_b = std::min(no, std::max(1, static_cast<int>(
                std::min<std::size_t>(64ULL << 20, b_avail / 3) /
                std::max<std::size_t>(1, static_cast<std::size_t>(2 * rg_max) * sizeof(T)))));
            T* d_X1 = ar.alloc<T>(static_cast<i64>(jb_b) * rg_max);
            T* d_X2c = ar.alloc<T>(static_cast<i64>(jb_b) * rg_max);

            for (int iw = 0; iw < nomega; ++iw) {
              const int rw = r_main[iw];
              if (rw == 0) continue;
              const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
              const T* At_src = Atilde[sp][static_cast<std::size_t>(iw) * nk + k1];
              const T* Bt_src = Btilde[sp][static_cast<std::size_t>(iw) * nk + k2];
              const i64 rnov = static_cast<i64>(rw) * nov;
              parallel_for(dev, rnov, [=] __device__(i64 t) {
                const i64 col = t / rw;
                const int i = static_cast<int>(col / nv);
                const int a = static_cast<int>(col - static_cast<i64>(i) * nv);
                const double df1 = f_o1[i] - f_v1[a];
                const double d1 = e_v1[a] - e_o1[i];
                const double al1 = (df1 > 1.0e-12 && d1 > 1.0e-10) ? (df1 * 2.0 * d1 / (d1 * d1 + w2)) : 0.0;
                const c64 va = to_c64(At_src[t]) * al1;
                At_scaled[t] = make_cplx<T>(va.re, va.im);

                const double df2 = f_o2[i] - f_v2[a];
                const double d2 = e_v2[a] - e_o2[i];
                const double al2 = (df2 > 1.0e-12 && d2 > 1.0e-10) ? (df2 * 2.0 * d2 / (d2 * d2 + w2)) : 0.0;
                const c64 vb = to_c64(Bt_src[t]) * al2;
                Bt_scaled[t] = make_cplx<T>(vb.re, vb.im);
              });
              const i64 rg = static_cast<i64>(rw) * nrows_p;
              for (int i = 0; i < no; ++i) {
                const T* Ats_i = At_scaled + static_cast<i64>(i) * rw * nv;
                const T* C_i = d_C + static_cast<i64>(i) * nrows_p * nv;
                for (int j0 = 0; j0 < no; j0 += jb_b) {
                  const int jb = std::min(jb_b, no - j0);
                  const T* Bts_j = Bt_scaled + static_cast<i64>(j0) * rw * nv;
                  const T* E_j = d_E + static_cast<i64>(j0) * nrows_p * nv;
                  // X1 = Ats_i * E_j^T [rw x nrows_p], X2c = Bts_j * C_i^T [rw x nrows_p]
                  gemm_batched(dev, 'N', 'T', rw, nrows_p, nv, one, Ats_i, rw, 0,
                               E_j, nrows_p, static_cast<i64>(nrows_p) * nv, zero, d_X1, rw, rg, jb);
                  gemm_batched(dev, 'N', 'T', rw, nrows_p, nv, one, Bts_j, rw, static_cast<i64>(rw) * nv,
                               C_i, nrows_p, 0, zero, d_X2c, rw, rg, jb);
                  launch_ho_order_b<T>(dev, d_X1, d_X2c, static_cast<i64>(jb) * rg,
                                       -base_pref * ctx.w_omegas[iw], d_acc + 1);
                }
              }
            }
          }
        }
      }
      j_cursor = j_end;
      continue;
    }

    // --- Special exact coupled case: q = 0 AND p = 0 (k1 == k2, insulator with head+wings) ---
    for (std::size_t ji = j_cursor; ji < j_end; ++ji) {
      const PairJob& job = jobs[ji];
      const int k1 = job.k1, k2 = job.k2;
      const int ka = kplus[k1], kb = kminus[k2];
      const double base_pref = ctx.g_s * orb.q_weight * job.pair_w;

      for (int sp = 0; sp < nspin; ++sp) {
        const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
        const i64 nov = static_cast<i64>(no) * nv;
        const i64 nv2 = static_cast<i64>(nv) * nv;
        if (no == 0 || nv == 0) continue;

        const double* e_o1 = d_sp[sp].eo + static_cast<i64>(k1) * no;
        const double* f_o1 = d_sp[sp].fo + static_cast<i64>(k1) * no;
        const double* e_v1 = d_sp[sp].ev + static_cast<i64>(ka) * nv;
        const double* f_v1 = d_sp[sp].fv + static_cast<i64>(ka) * nv;
        const double* e_o2 = d_sp[sp].eo + static_cast<i64>(k2) * no;
        const double* f_o2 = d_sp[sp].fo + static_cast<i64>(k2) * no;
        const double* e_v2 = d_sp[sp].ev + static_cast<i64>(kb) * nv;
        const double* f_v2 = d_sp[sp].fv + static_cast<i64>(kb) * nv;

        ArenaScope pair_sc(ar);
        // Exact 13-direction coupled Lebedev average preserving E_dRPA + E_AC-SOSEX == 0 on 1e H atom!
        const int n1 = 1 + ng_q;
        T* Ad = ar.alloc<T>(static_cast<i64>(n1) * nov);
        T* Bd = ar.alloc<T>(static_cast<i64>(n1) * nov);
        const std::size_t avail = ar.capacity() - ar.used();
        const std::size_t per_j = static_cast<std::size_t>(2LL * nv2) * sizeof(T);
        const int jb_max = std::min(no, std::max(1, static_cast<int>(std::min<std::size_t>(64ULL << 20, avail / 3) /
                                                                      std::max<std::size_t>(1, per_j))));
        T* d_K = ar.alloc<T>(static_cast<i64>(jb_max) * nv2);
        T* d_D = ar.alloc<T>(static_cast<i64>(jb_max) * nv2);
        i64 total_rdir_d = 0;
        for (int d = 0; d < 13; ++d) {
          i64 s_d = 0;
          for (int iw = 0; iw < nomega; ++iw) s_d += r_dir[iw * 13 + d];
          total_rdir_d = std::max(total_rdir_d, s_d);
        }
        T* At_all_d = total_rdir_d > 0 ? ar.alloc<T>(total_rdir_d * nov) : nullptr;
        T* Bt_all_d = total_rdir_d > 0 ? ar.alloc<T>(total_rdir_d * nov) : nullptr;

        for (int d = 0; d < 13; ++d) {
          const double wd_w = kLebedev26[d].w;
          project_lebedev_block<T>(dev, d_A[sp][k1], ng_q, no, nv,
                                   kLebedev26[d].x, kLebedev26[d].y, kLebedev26[d].z, Ad);
          project_lebedev_block<T>(dev, d_B[sp][k2], ng_q, no, nv,
                                   kLebedev26[d].x, kLebedev26[d].y, kLebedev26[d].z, Bd);

          std::vector<T*> At_w(nomega, nullptr), Bt_w(nomega, nullptr);
          i64 off_d = 0;
          for (int iw = 0; iw < nomega; ++iw) {
            const int wd = iw * 13 + d;
            const int rw = r_dir[wd];
            if (rw == 0) continue;
            At_w[iw] = At_all_d + off_d;
            Bt_w[iw] = Bt_all_d + off_d;
            off_d += static_cast<i64>(rw) * nov;
            gemm_batched(dev, 'C', 'N', rw, static_cast<int>(nov), n1, one,
                         L_dir[wd], n1, 0, Ad, n1, 0, zero, At_w[iw], rw, 0, 1);
            gemm_batched(dev, 'C', 'N', rw, static_cast<int>(nov), n1, one,
                         L_dir[wd], n1, 0, Bd, n1, 0, zero, Bt_w[iw], rw, 0, 1);
          }

          // Single (i, j0) sweep computing K_conj ONCE per direction d for EX2 + all nomega HO terms!
          for (int i = 0; i < no; ++i) {
            const T* Ad_i = Ad + static_cast<i64>(i) * n1 * nv;
            for (int j0 = 0; j0 < no; j0 += jb_max) {
              const int jb = std::min(jb_max, no - j0);
              const T* Bd_j = Bd + static_cast<i64>(j0) * n1 * nv;
              // K_conj = Ad_i^H * Bd_j, D = Bd_j^H * Ad_i
              gemm_batched(dev, 'C', 'N', nv, nv, n1, one, Ad_i, n1, 0,
                           Bd_j, n1, static_cast<i64>(n1) * nv, zero, d_K, nv, nv2, jb);
              gemm_batched(dev, 'C', 'N', nv, nv, n1, one, Bd_j, n1, static_cast<i64>(n1) * nv,
                           Ad_i, n1, 0, zero, d_D, nv, nv2, jb);
              launch_ex2_accum<T>(dev, d_D, d_K, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2,
                                  i, j0, jb, nv, 0.5 * base_pref * wd_w, d_acc + 0);
              for (int iw = 0; iw < nomega; ++iw) {
                const int rw = r_dir[iw * 13 + d];
                if (rw == 0) continue;
                const T* At_i = At_w[iw] + static_cast<i64>(i) * rw * nv;
                const T* Bt_j = Bt_w[iw] + static_cast<i64>(j0) * rw * nv;
                gemm_batched(dev, 'C', 'N', nv, nv, rw, one, Bt_j, rw, static_cast<i64>(rw) * nv,
                             At_i, rw, 0, zero, d_D, nv, nv2, jb);
                const double w2 = ctx.omegas[iw] * ctx.omegas[iw];
                launch_ho_order_a<T>(dev, d_D, d_K, e_o1, f_o1, e_v1, f_v1, e_o2, f_o2, e_v2, f_v2,
                                     i, j0, jb, nv, w2, -base_pref * wd_w * ctx.w_omegas[iw], d_acc + 1);
              }
            }
          }
        }
      }
    }
    j_cursor = j_end;
  }

  double h_acc[2] = {0.0, 0.0};
  dev.download(h_acc, d_acc, 2 * sizeof(double));
  stats.ex2 = h_acc[0];
  stats.ho = h_acc[1];
  return stats;
}

template <class T>
PeriodicXringResult run_xring_typed(System& s, const XringContext& ctx, const c64* psi,
                                    const PeriodicXringOptions& opt) {
  Device& root = *s.dev;
  Arena& ar = root.arena();
  ArenaScope top_scope(ar);
  const PwBasis& full = *s.basis;
  const int nspin = ctx.nspin;
  const int nk = ctx.nk;
  const int nb = ctx.nb;
  const int npw_full = full.npw_pad();
  const i64 sw_full = static_cast<i64>(nb) * npw_full;

  // Upload per-spin energies, occupations, and optical heads onto root GPU
  std::array<DevSpinTables, 2> root_sp{};
  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    if (no == 0 || nv == 0) continue;
    root_sp[sp].eo = ar.alloc<double>(static_cast<i64>(nk) * no);
    root_sp[sp].fo = ar.alloc<double>(static_cast<i64>(nk) * no);
    root_sp[sp].ev = ar.alloc<double>(static_cast<i64>(nk) * nv);
    root_sp[sp].fv = ar.alloc<double>(static_cast<i64>(nk) * nv);
    root.upload(root_sp[sp].eo, ctx.h_eo[sp].data(), ctx.h_eo[sp].size() * sizeof(double));
    root.upload(root_sp[sp].fo, ctx.h_fo[sp].data(), ctx.h_fo[sp].size() * sizeof(double));
    root.upload(root_sp[sp].ev, ctx.h_ev[sp].data(), ctx.h_ev[sp].size() * sizeof(double));
    root.upload(root_sp[sp].fv, ctx.h_fv[sp].data(), ctx.h_fv[sp].size() * sizeof(double));
    if (ctx.do_hw) {
      root_sp[sp].head_plus = ar.alloc<c64>(static_cast<i64>(ctx.h_head_plus[sp].size()));
      root_sp[sp].head_minus = ar.alloc<c64>(static_cast<i64>(ctx.h_head_minus[sp].size()));
      root.upload(root_sp[sp].head_plus, ctx.h_head_plus[sp].data(), ctx.h_head_plus[sp].size() * sizeof(c64));
      root.upload(root_sp[sp].head_minus, ctx.h_head_minus[sp].data(), ctx.h_head_minus[sp].size() * sizeof(c64));
    }
  }

  // Check whether zero-PW Mode-1 handoff from LrBandExchange::d_T is eligible
  const double pcut = opt.pcut_sigma * opt.omega;
  const bool can_handoff = opt.band_handoff && opt.band_handoff->d_T && opt.band_handoff->d_U &&
                           std::abs(opt.band_handoff->omega - opt.omega) < 1.0e-12 &&
                           opt.band_handoff->pcut >= pcut - 1.0e-9 &&
                           opt.band_handoff->nspin == nspin &&
                           opt.band_handoff->nk == nk && opt.band_handoff->nb == nb;

  std::vector<std::unordered_map<i64, i32>> ho_luts;
  std::vector<int> ho_pair_lookup;
  if (can_handoff) {
    const auto& ho = *opt.band_handoff;
    ho_luts.resize(ho.pairs.size());
    ho_pair_lookup.assign(static_cast<std::size_t>(nk) * nk, -1);
    for (std::size_t p = 0; p < ho.pairs.size(); ++p) {
      const auto& pm = ho.pairs[p];
      ho_pair_lookup[pm.ka * nk + pm.kb] = static_cast<int>(p);
      ho_luts[p].reserve(static_cast<std::size_t>(pm.ng) * 2 + 1);
      for (int g = 0; g < pm.ng; ++g) {
        ho_luts[p][pack_miller(pm.miller[3 * g + 0], pm.miller[3 * g + 1], pm.miller[3 * g + 2])] = g;
      }
    }
  }

  // Prepare G-space Parseval tables + pre-uploaded per-q sphere tables when handoff is not used
  std::vector<i32> h_lut_meta;
  std::vector<i64> h_lut_off;
  std::vector<i64> h_sp_off;
  i32* d_k_miller = nullptr;
  i32* d_lut_flat = nullptr;
  i32* d_sp_miller = nullptr;
  double* d_sp_gain = nullptr;
  const T* psi_T = nullptr;
  if (!can_handoff) {
    const c64* psi_gfull = s.gamma_real ? s.expand_gamma(psi, nb) : psi;
    if constexpr (std::is_same_v<T, c32>) {
      const i64 total_pw = static_cast<i64>(nspin) * nk * sw_full;
      c32* tmp = ar.alloc<c32>(total_pw);
      parallel_for(root, total_pw, [=] __device__(i64 i) {
        tmp[i] = c32{static_cast<float>(psi_gfull[i].re), static_cast<float>(psi_gfull[i].im)};
      });
      psi_T = tmp;
    } else {
      psi_T = psi_gfull;
    }
    std::vector<i32> h_k_miller(static_cast<std::size_t>(nk) * npw_full * 3, 0);
    h_lut_meta.assign(static_cast<std::size_t>(nk) * 8, 0);
    h_lut_off.assign(nk, 0);
    std::vector<i32> h_lut_flat;
    for (int k = 0; k < nk; ++k) {
      const auto& spk = full.sphere(k);
      const ExchangeBounds bnd = exchange_support(spk);
      const int lo0 = bnd.lo[0], lo1 = bnd.lo[1], lo2 = bnd.lo[2];
      const int hi0 = bnd.hi[0], hi1 = bnd.hi[1], hi2 = bnd.hi[2];
      const int s0 = hi0 - lo0 + 1, s1 = hi1 - lo1 + 1, s2 = hi2 - lo2 + 1;
      const i64 off = static_cast<i64>(h_lut_flat.size());
      h_lut_off[k] = off;
      h_lut_meta[8 * k + 0] = lo0; h_lut_meta[8 * k + 1] = lo1; h_lut_meta[8 * k + 2] = lo2;
      h_lut_meta[8 * k + 3] = hi0; h_lut_meta[8 * k + 4] = hi1; h_lut_meta[8 * k + 5] = hi2;
      h_lut_meta[8 * k + 6] = s1;  h_lut_meta[8 * k + 7] = s2;
      h_lut_flat.resize(static_cast<std::size_t>(off) + static_cast<std::size_t>(s0) * s1 * s2, -1);
      for (int p = 0; p < spk.n(); ++p) {
        const int m0 = spk.miller[3 * p + 0], m1 = spk.miller[3 * p + 1], m2 = spk.miller[3 * p + 2];
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 0] = m0;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 1] = m1;
        h_k_miller[(static_cast<std::size_t>(k) * npw_full + p) * 3 + 2] = m2;
        h_lut_flat[static_cast<std::size_t>(off) +
                   (static_cast<std::size_t>(m0 - lo0) * s1 + (m1 - lo1)) * s2 + (m2 - lo2)] = p;
      }
    }
    d_k_miller = ar.alloc<i32>(static_cast<i64>(h_k_miller.size()));
    d_lut_flat = ar.alloc<i32>(static_cast<i64>(h_lut_flat.size()));
    root.upload(d_k_miller, h_k_miller.data(), h_k_miller.size() * sizeof(i32));
    root.upload(d_lut_flat, h_lut_flat.data(), h_lut_flat.size() * sizeof(i32));

    // Upload all nk canonical LR sphere miller/gain tables ONCE (zero per-pair host uploads!)
    h_sp_off.assign(nk, 0);
    i64 total_sp_g = 0;
    for (int qi = 0; qi < nk; ++qi) {
      h_sp_off[qi] = total_sp_g;
      total_sp_g += ctx.spheres[qi].ng();
    }
    if (total_sp_g > 0) {
      std::vector<i32> h_sp_miller(static_cast<std::size_t>(total_sp_g) * 3);
      std::vector<double> h_sp_gain(static_cast<std::size_t>(total_sp_g));
      for (int qi = 0; qi < nk; ++qi) {
        const auto& spq = ctx.spheres[qi];
        const std::size_t off = static_cast<std::size_t>(h_sp_off[qi]);
        if (spq.ng() == 0) continue;
        std::copy(spq.miller.begin(), spq.miller.end(), h_sp_miller.begin() + off * 3);
        std::copy(spq.gain.begin(), spq.gain.end(), h_sp_gain.begin() + off);
      }
      d_sp_miller = ar.alloc<i32>(total_sp_g * 3);
      d_sp_gain = ar.alloc<double>(total_sp_g);
      root.upload(d_sp_miller, h_sp_miller.data(), h_sp_miller.size() * sizeof(i32));
      root.upload(d_sp_gain, h_sp_gain.data(), h_sp_gain.size() * sizeof(double));
    }
  }

  // Decide resident M_store vs on-the-fly streaming fallback
  const std::size_t store_bytes = static_cast<std::size_t>(ctx.total_store_elems) * sizeof(T);
  const std::size_t avail = ar.capacity() - ar.used();
  const bool use_resident = (store_bytes > 0) && (store_bytes <= (avail * 45) / 100);

  PeriodicXringResult out{};
  out.nq_eval = static_cast<int>(ctx.q_orbits.size());
  for (const auto& sp : ctx.spheres) out.ng_lr_max = std::max(out.ng_lr_max, sp.ng());
  out.used_ibz = ctx.used_ibz;
  out.used_handoff = can_handoff;
  out.used_streaming = !use_resident;

  if (use_resident) {
    T* d_store = ar.alloc<T>(ctx.total_store_elems);
    for (int sp = 0; sp < nspin; ++sp) {
      if (ctx.sb[sp].no == 0 || ctx.sb[sp].nv == 0) continue;
      for (int k1 = 0; k1 < nk; ++k1) {
        for (int k2 = 0; k2 < nk; ++k2) {
          const int q12 = ctx.pair_q[k1 * nk + k2];
          T* dst = d_store + ctx.pair_off[sp][k1 * nk + k2];
          if (can_handoff) {
            build_pair_handoff<T>(root, full, *opt.band_handoff, ho_luts, ho_pair_lookup,
                                  ctx.spheres[q12], sp, k1, k2, ctx.sb[sp], dst);
          } else {
            build_pair_parseval<T>(root, full, psi_T, d_k_miller, d_lut_flat, h_lut_meta, h_lut_off,
                                   ctx.spheres[q12], d_sp_miller + h_sp_off[q12] * 3, d_sp_gain + h_sp_off[q12],
                                   sp, k1, k2, nk, nb, ctx.sb[sp], dst);
          }
        }
      }
    }

    // Check multi-GPU response_gpus sharding (HIP-portable RankThreads + gpuMemcpyPeerAsync)
    const int nq_eval = static_cast<int>(ctx.q_orbits.size());
    const int req_gpus = static_cast<int>(opt.response_gpus.size());
    const bool shard_q = (req_gpus > 1 && nq_eval > 1);
    const bool shard_pairs = (req_gpus > 1 && nq_eval == 1 && nk > 1);
    const int n_ranks = shard_q ? std::min(req_gpus, nq_eval) : (shard_pairs ? std::min(req_gpus, nk) : 1);

    if (n_ranks > 1) {
      root.sync();
      std::vector<int> ids(opt.response_gpus.begin(), opt.response_gpus.begin() + n_ranks);
      RankThreads team(ids, std::vector<Comm*>(n_ranks));

      // Estimate per-worker arena size conservatively (M_store + tables + Q/L/contraction scratch)
      int max_ng = std::max(1, out.ng_lr_max) + (ctx.do_hw ? 3 : 0);
      int max_nov = 1;
      for (int sp = 0; sp < nspin; ++sp) {
        max_nov = std::max(max_nov, ctx.sb[sp].no * ctx.sb[sp].nv);
      }
      const std::size_t q_work =
          static_cast<std::size_t>(ctx.nomega) * 14ULL * max_ng * max_ng * sizeof(c64) +
          static_cast<std::size_t>(4LL * nk * max_ng * max_nov) * sizeof(T) +
          static_cast<std::size_t>(2LL * ctx.nomega * nk * max_ng * max_nov) * sizeof(T) +
          heev_workspace_bound(max_ng, std::min(kHeevChunk, ctx.nomega * 13)) +
          (256ULL << 20);
      const auto worker_bytes = [&](int gpu) -> std::size_t {
        const std::size_t copy_b = (gpu == root.id()) ? 0ULL : store_bytes;
        return copy_b + q_work;
      };
      // Pre-check free VRAM on each unique worker card
      team.run([&](int r) {
        if (r == 0 || std::find(ids.begin() + 1, ids.begin() + r, ids[r]) != ids.begin() + r) return;
        std::size_t free_b = 0, total_b = 0;
        LDFT_CUDA(gpuMemGetInfo(&free_b, &total_b));
        const std::size_t reserve = std::max<std::size_t>(512ULL << 20, total_b / 10);
        const auto copies = static_cast<std::size_t>(std::count(ids.begin() + 1, ids.end(), ids[r]));
        LDFT_REQUIRE(free_b > reserve && (free_b - reserve) / copies >= worker_bytes(ids[r]),
                     "periodic G-space xring: insufficient VRAM for response_gpus worker on GPU " << ids[r]);
      });

      std::vector<QEvalStats> partial(n_ranks);
      team.run([&](int r) {
        auto run_on_dev = [&](Device& d, const T* store_ptr, const std::array<DevSpinTables, 2>& dsp) {
          auto getter = [&](int sp, int k1, int k2, Arena&) -> const T* {
            return store_ptr + ctx.pair_off[sp][k1 * nk + k2];
          };
          QEvalStats acc{};
          if (shard_q) {
            for (int qi = r; qi < nq_eval; qi += n_ranks) {
              const auto st = eval_q_orbit<T>(d, ctx, dsp, ctx.q_orbits[qi], getter, store_ptr, 0, 1);
              acc.ex2 += st.ex2;
              acc.ho += st.ho;
              acc.rank_sum += st.rank_sum;
              acc.rank_cnt += st.rank_cnt;
            }
          } else {
            acc = eval_q_orbit<T>(d, ctx, dsp, ctx.q_orbits[0], getter, store_ptr, r, n_ranks);
          }
          partial[r] = acc;
        };

        if (r == 0) {
          run_on_dev(root, d_store, root_sp);
          return;
        }
        std::unique_ptr<Device> worker(Device::acquire(worker_bytes(ids[r])));
        worker->set_gemm_emulation(root.gemm_emulation_mode(), root.gemm_emulation_bits());
        worker->set_gemm_emulation_work(root.gemm_emulation_work());
        const T* w_store = d_store;
        std::array<DevSpinTables, 2> w_sp = root_sp;
        if (worker->id() != root.id()) {
          Arena& war = worker->arena();
          T* copy = war.alloc<T>(ctx.total_store_elems);
          LDFT_CUDA(gpuMemcpyPeerAsync(copy, worker->id(), d_store, root.id(), store_bytes, worker->stream()));
          for (int sp = 0; sp < nspin; ++sp) {
            const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
            if (no == 0 || nv == 0) continue;
            w_sp[sp].eo = war.alloc<double>(static_cast<i64>(nk) * no);
            w_sp[sp].fo = war.alloc<double>(static_cast<i64>(nk) * no);
            w_sp[sp].ev = war.alloc<double>(static_cast<i64>(nk) * nv);
            w_sp[sp].fv = war.alloc<double>(static_cast<i64>(nk) * nv);
            worker->upload(w_sp[sp].eo, ctx.h_eo[sp].data(), ctx.h_eo[sp].size() * sizeof(double));
            worker->upload(w_sp[sp].fo, ctx.h_fo[sp].data(), ctx.h_fo[sp].size() * sizeof(double));
            worker->upload(w_sp[sp].ev, ctx.h_ev[sp].data(), ctx.h_ev[sp].size() * sizeof(double));
            worker->upload(w_sp[sp].fv, ctx.h_fv[sp].data(), ctx.h_fv[sp].size() * sizeof(double));
            if (ctx.do_hw) {
              w_sp[sp].head_plus = war.alloc<c64>(static_cast<i64>(ctx.h_head_plus[sp].size()));
              w_sp[sp].head_minus = war.alloc<c64>(static_cast<i64>(ctx.h_head_minus[sp].size()));
              worker->upload(w_sp[sp].head_plus, ctx.h_head_plus[sp].data(), ctx.h_head_plus[sp].size() * sizeof(c64));
              worker->upload(w_sp[sp].head_minus, ctx.h_head_minus[sp].data(), ctx.h_head_minus[sp].size() * sizeof(c64));
            }
          }
          worker->sync();
          w_store = copy;
        }
        run_on_dev(*worker, w_store, w_sp);
        Device::release(worker.release());
      });

      i64 rsum = 0, rcnt = 0;
      for (int r = 0; r < n_ranks; ++r) {
        out.xring_ex2 += partial[r].ex2;
        out.xring_ho += partial[r].ho;
        rsum += partial[r].rank_sum;
        rcnt += partial[r].rank_cnt;
      }
      out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
    } else {
      auto getter = [&](int sp, int k1, int k2, Arena&) -> const T* {
        return d_store + ctx.pair_off[sp][k1 * nk + k2];
      };
      i64 rsum = 0, rcnt = 0;
      for (const auto& orb : ctx.q_orbits) {
        const auto st = eval_q_orbit<T>(root, ctx, root_sp, orb, getter, d_store);
        out.xring_ex2 += st.ex2;
        out.xring_ho += st.ho;
        rsum += st.rank_sum;
        rcnt += st.rank_cnt;
      }
      out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
    }
  } else {
    // Streaming fallback for huge supercells where full M_store exceeds arena headroom:
    // builds each requested (sp, k1, k2) block on the fly inside the caller's short ArenaScope.
    auto getter = [&](int sp, int k1, int k2, Arena& a_sc) -> const T* {
      const int q12 = ctx.pair_q[k1 * nk + k2];
      const int ng = ctx.spheres[q12].ng();
      T* buf = a_sc.alloc<T>(static_cast<i64>(ng) * ctx.sb[sp].no * ctx.sb[sp].nv);
      if (can_handoff) {
        build_pair_handoff<T>(root, full, *opt.band_handoff, ho_luts, ho_pair_lookup,
                              ctx.spheres[q12], sp, k1, k2, ctx.sb[sp], buf);
      } else {
        build_pair_parseval<T>(root, full, psi_T, d_k_miller, d_lut_flat, h_lut_meta, h_lut_off,
                               ctx.spheres[q12], d_sp_miller + h_sp_off[q12] * 3, d_sp_gain + h_sp_off[q12],
                               sp, k1, k2, nk, nb, ctx.sb[sp], buf);
      }
      return buf;
    };
    i64 rsum = 0, rcnt = 0;
    for (const auto& orb : ctx.q_orbits) {
      const auto st = eval_q_orbit<T>(root, ctx, root_sp, orb, getter, nullptr);
      out.xring_ex2 += st.ex2;
      out.xring_ho += st.ho;
      rsum += st.rank_sum;
      rcnt += st.rank_cnt;
    }
    out.avg_rank = rcnt > 0 ? static_cast<int>(std::llround(static_cast<double>(rsum) / rcnt)) : 0;
  }

  out.xring_total = out.xring_ex2 + out.xring_ho;
  LDFT_REQUIRE(std::isfinite(out.xring_ex2) && std::isfinite(out.xring_ho),
               "periodic G-space xring: nonfinite exchange-ring correlation energy");
  return out;
}

}  // namespace

PeriodicXringResult periodic_xring_gspace(System& s, const c64* psi, const double* energies,
                                          const double* occ, const double* dos_weight,
                                          const std::array<int, 3>& mesh,
                                          const PeriodicXringOptions& opt) {
  LDFT_REQUIRE(opt.mode == 1 || opt.mode == 2, "periodic G-space xring: mode must be 1 (AC-SOSEX) or 2 (AXK)");
  LDFT_REQUIRE(opt.omega > 0.0 && std::isfinite(opt.omega), "periodic G-space xring: omega must be positive");
  LDFT_REQUIRE(opt.pcut_sigma >= 4.0 && opt.pcut_sigma <= 16.0, "periodic G-space xring: invalid pcut_sigma");
  LDFT_REQUIRE(opt.ncore >= 0 && opt.ncore < s.nbands, "periodic G-space xring: invalid ncore");

  if (s.gamma_real) s.ensure_full();
  const PwBasis& full = *s.basis;
  const int nspin = s.params.nspin;
  const int nk = full.nk();
  const int nb = s.nbands;
  const int nks = nspin * nk;
  const double g_s = 2.0 / static_cast<double>(nspin);
  const double vol = full.lattice().volume();

  XringContext ctx{};
  ctx.nspin = nspin;
  ctx.nk = nk;
  ctx.nb = nb;
  ctx.nomega = opt.nomega;
  ctx.mode = opt.mode;
  ctx.contraction_order = opt.contraction_order;
  ctx.g_s = g_s;
  ctx.lr_tol = opt.lr_tol;
  ctx.mesh = mesh;
  make_freq_quadrature(opt.nomega, 0.5, ctx.omegas, ctx.w_omegas);

  // Map uniform k-mesh indices (pos[k], slot[code])
  const auto& points = full.kfrac();
  ctx.pos.resize(nk);
  ctx.slot.resize(nk);
  for (int k = 0; k < nk; ++k) {
    for (int a = 0; a < 3; ++a) {
      const auto step = std::llround((points[k][a] - points[0][a]) * mesh[a]);
      ctx.pos[k][a] = static_cast<int>((step % mesh[a] + mesh[a]) % mesh[a]);
    }
    ctx.slot[shifted_idx({}, ctx.pos[k], 1, mesh)] = k;
  }

  // Canonical q-grid: q_idx in [0, nk) has step = ctx.pos[q_idx]
  ctx.neg_q.resize(nk);
  for (int qi = 0; qi < nk; ++qi) {
    ctx.neg_q[qi] = ctx.slot[shifted_idx({}, ctx.pos[qi], -1, mesh)];
  }
  ctx.pair_q.resize(static_cast<std::size_t>(nk) * nk);
  for (int k1 = 0; k1 < nk; ++k1) {
    for (int k2 = 0; k2 < nk; ++k2) {
      ctx.pair_q[k1 * nk + k2] = ctx.slot[shifted_idx(ctx.pos[k2], ctx.pos[k1], -1, mesh)];
    }
  }

  // Detect time-reversal mapping k -> -k on the mesh + runtime eigenvalue verification
  ctx.neg_k.assign(nk, -1);
  bool tr_ok = true;
  for (int k = 0; k < nk; ++k) {
    int found = -1;
    for (int j = 0; j < nk; ++j) {
      bool match = true;
      for (int a = 0; a < 3; ++a) {
        const double diff = points[j][a] + points[k][a];
        if (std::abs(diff - std::round(diff)) > 1.0e-6) match = false;
      }
      if (match) {
        found = j;
        break;
      }
    }
    if (found < 0) {
      tr_ok = false;
      break;
    }
    ctx.neg_k[k] = found;
  }
  if (tr_ok) {
    for (int sp = 0; sp < nspin && tr_ok; ++sp) {
      for (int k = 0; k < nk && tr_ok; ++k) {
        const int ks1 = sp * nk + k;
        const int ks2 = sp * nk + ctx.neg_k[k];
        for (int n = opt.ncore; n < nb; ++n) {
          if (std::abs(energies[ks1 * nb + n] - energies[ks2 * nb + n]) > 1.0e-5 ||
              std::abs(occ[ks1 * nb + n] - occ[ks2 * nb + n]) > 1.0e-5) {
            tr_ok = false;
            break;
          }
        }
      }
    }
  }
  ctx.has_tr = tr_ok;

  // Detect metallic Drude plasma frequency (identical criterion to periodic_rpa_gspace.cu)
  constexpr double kDegTol = 1.0e-3;
  bool is_metal = false;
  const bool have_vel = opt.include_head_wings && opt.precomputed_vel && !opt.precomputed_vel->empty();
  if (have_vel && dos_weight) {
    const double dpref = kFourPi / (vol * nk);
    const i64 sb_mat = static_cast<i64>(nb) * nb;
    double wp2_tr = 0.0;
    for (int sp = 0; sp < nspin; ++sp) {
      for (int k = 0; k < nk; ++k) {
        const int ks = sp * nk + k;
        for (int n = opt.ncore; n < nb; ++n) {
          const double dwn = dos_weight[ks * nb + n];
          const double en = energies[ks * nb + n];
          for (int m = opt.ncore; m < nb; ++m) {
            const double dw = 0.5 * (dwn + dos_weight[ks * nb + m]);
            if (dw <= 1.0e-15) continue;
            if (m != n && std::abs(energies[ks * nb + m] - en) >= kDegTol) continue;
            for (int a = 0; a < 3; ++a) {
              const c64 v = (*opt.precomputed_vel)[(static_cast<i64>(a) * nks + ks) * sb_mat +
                                                   static_cast<i64>(m) * nb + n];
              wp2_tr += dpref * dw * (v.re * v.re + v.im * v.im);
            }
          }
        }
      }
    }
    is_metal = (wp2_tr >= 1.0e-4);
  }
  ctx.do_hw = have_vel && !is_metal;

  // Determine active occupied [o_lo, o_lo + no) and virtual/partial [v_lo, v_lo + nv) band ranges per spin.
  // Crucially, for smeared metals partially occupied bands belong to BOTH ranges so all exchange pairs exist!
  bool any_active = false;
  for (int sp = 0; sp < nspin; ++sp) {
    int o_lo = nb, o_hi = opt.ncore;
    int v_lo = nb, v_hi = opt.ncore;
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int b = opt.ncore; b < nb; ++b) {
        const double f = std::clamp(occ[ks * nb + b] / g_s, 0.0, 1.0);
        if (f > 1.0e-12) {
          o_lo = std::min(o_lo, b);
          o_hi = std::max(o_hi, b + 1);
        }
        if (f < 1.0 - 1.0e-12) {
          v_lo = std::min(v_lo, b);
          v_hi = std::max(v_hi, b + 1);
        }
      }
    }
    if (o_lo < o_hi && v_lo < v_hi) {
      ctx.sb[sp] = {o_lo, o_hi - o_lo, v_lo, v_hi - v_lo};
      any_active = true;
    }
  }
  if (!any_active) return PeriodicXringResult{};

  // Pack per-spin energies, occupations, and optical dipole heads
  const double head_scale = std::sqrt(kFourPi / (vol * nk));
  const i64 sb_mat = static_cast<i64>(nb) * nb;
  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    if (no == 0 || nv == 0) continue;
    ctx.h_eo[sp].resize(static_cast<std::size_t>(nk) * no);
    ctx.h_fo[sp].resize(static_cast<std::size_t>(nk) * no);
    ctx.h_ev[sp].resize(static_cast<std::size_t>(nk) * nv);
    ctx.h_fv[sp].resize(static_cast<std::size_t>(nk) * nv);
    if (ctx.do_hw) {
      ctx.h_head_plus[sp].assign(static_cast<std::size_t>(nk) * no * nv * 3, c64{0.0, 0.0});
      ctx.h_head_minus[sp].assign(static_cast<std::size_t>(nk) * no * nv * 3, c64{0.0, 0.0});
    }
    for (int k = 0; k < nk; ++k) {
      const int ks = sp * nk + k;
      for (int i = 0; i < no; ++i) {
        const int bi = ctx.sb[sp].o_lo + i;
        ctx.h_eo[sp][static_cast<std::size_t>(k) * no + i] = energies[ks * nb + bi];
        ctx.h_fo[sp][static_cast<std::size_t>(k) * no + i] = std::clamp(occ[ks * nb + bi] / g_s, 0.0, 1.0);
      }
      for (int a = 0; a < nv; ++a) {
        const int ba = ctx.sb[sp].v_lo + a;
        ctx.h_ev[sp][static_cast<std::size_t>(k) * nv + a] = energies[ks * nb + ba];
        ctx.h_fv[sp][static_cast<std::size_t>(k) * nv + a] = std::clamp(occ[ks * nb + ba] / g_s, 0.0, 1.0);
      }
      if (ctx.do_hw) {
        for (int i = 0; i < no; ++i) {
          const int bi = ctx.sb[sp].o_lo + i;
          const double ei = energies[ks * nb + bi];
          for (int a = 0; a < nv; ++a) {
            const int ba = ctx.sb[sp].v_lo + a;
            const double delta = energies[ks * nb + ba] - ei;
            if (std::abs(delta) < kDegTol) continue;
            const std::size_t base = ((static_cast<std::size_t>(k) * no + i) * nv + a) * 3;
            for (int dir = 0; dir < 3; ++dir) {
              const c64 vnm = (*opt.precomputed_vel)[(static_cast<i64>(dir) * nks + ks) * sb_mat +
                                                     static_cast<i64>(ba) * nb + bi];
              ctx.h_head_plus[sp][base + dir] = vnm * (head_scale / delta);
              ctx.h_head_minus[sp][base + dir] = c64{-vnm.re, vnm.im} * (head_scale / delta);
            }
          }
        }
      }
    }
  }

  // Build canonical LR spheres for all q in [0, nk)
  const double pcut = opt.pcut_sigma * opt.omega;
  ctx.spheres = build_all_spheres(full.lattice(), ctx.pos, ctx.neg_q, mesh, opt.omega, pcut, nk);

  // Compute resident M_store offsets across all (sp, k1, k2)
  ctx.total_store_elems = 0;
  for (int sp = 0; sp < nspin; ++sp) {
    const int no = ctx.sb[sp].no, nv = ctx.sb[sp].nv;
    ctx.pair_off[sp].assign(static_cast<std::size_t>(nk) * nk, 0);
    if (no == 0 || nv == 0) continue;
    for (int k1 = 0; k1 < nk; ++k1) {
      for (int k2 = 0; k2 < nk; ++k2) {
        const int q12 = ctx.pair_q[k1 * nk + k2];
        ctx.pair_off[sp][k1 * nk + k2] = ctx.total_store_elems;
        ctx.total_store_elems += static_cast<i64>(ctx.spheres[q12].ng()) * no * nv;
      }
    }
  }

  // Build q-point orbits: runtime-verified crystal IBZ folding (when opt.use_ibz) + exact q <-> -q symmetry.
  std::vector<std::array<std::array<int, 3>, 3>> valid_ops;
  valid_ops.push_back({{{{1, 0, 0}}, {{0, 1, 0}}, {{0, 0, 1}}}});
  if (opt.use_ibz && nk > 1) {
    const Symmetry sym = s.invariant_operations();
    for (int op = 0; op < sym.nops(); ++op) {
      const auto R = sym.recip(op);
      // Skip identity (already included)
      if (R[0][0] == 1 && R[0][1] == 0 && R[0][2] == 0 &&
          R[1][0] == 0 && R[1][1] == 1 && R[1][2] == 0 &&
          R[2][0] == 0 && R[2][1] == 0 && R[2][2] == 1)
        continue;
      bool op_ok = true;
      for (int k = 0; k < nk && op_ok; ++k) {
        Vec3 rk{{0.0, 0.0, 0.0}};
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) rk[a] += static_cast<double>(R[a][b]) * points[k][b];
        int found = -1;
        for (int j = 0; j < nk; ++j) {
          bool match = true;
          for (int a = 0; a < 3; ++a) {
            const double diff = rk[a] - points[j][a];
            if (std::abs(diff - std::round(diff)) > 1.0e-6) match = false;
          }
          if (match) {
            found = j;
            break;
          }
        }
        if (found < 0) {
          op_ok = false;
          break;
        }
        for (int sp = 0; sp < nspin && op_ok; ++sp) {
          const int ks1 = sp * nk + k;
          const int ks2 = sp * nk + found;
          for (int n = opt.ncore; n < nb; ++n) {
            if (std::abs(energies[ks1 * nb + n] - energies[ks2 * nb + n]) > 1.0e-5 ||
                std::abs(occ[ks1 * nb + n] - occ[ks2 * nb + n]) > 1.0e-5) {
              op_ok = false;
              break;
            }
          }
        }
      }
      if (op_ok) valid_ops.push_back(R);
    }
  }
  ctx.used_ibz = (valid_ops.size() > 1);

  std::vector<bool> visited(nk, false);
  for (int qi = 0; qi < nk; ++qi) {
    if (visited[qi]) continue;
    int orbit_sz = 0;
    const Vec3 qv = ctx.spheres[qi].q;
    for (const auto& R : valid_ops) {
      for (int sgn : {1, -1}) {
        Index q_rot{};
        bool on_grid = true;
        for (int a = 0; a < 3; ++a) {
          double val = 0.0;
          for (int b = 0; b < 3; ++b) val += static_cast<double>(sgn * R[a][b]) * qv[b];
          const double scaled = val * mesh[a];
          const long long iv = std::llround(scaled);
          if (std::abs(scaled - static_cast<double>(iv)) > 1.0e-5) {
            on_grid = false;
            break;
          }
          q_rot[a] = static_cast<int>((iv % mesh[a] + mesh[a]) % mesh[a]);
        }
        if (!on_grid) continue;
        const int qj = ctx.slot[shifted_idx({}, q_rot, 1, mesh)];
        if (!visited[qj]) {
          visited[qj] = true;
          ++orbit_sz;
        }
      }
    }
    if (orbit_sz > 0) {
      ctx.q_orbits.push_back({qi, static_cast<double>(orbit_sz) / static_cast<double>(nk)});
    }
  }

  if (opt.fp64_body) return run_xring_typed<c64>(s, ctx, psi, opt);
  return run_xring_typed<c32>(s, ctx, psi, opt);
}

}  // namespace ldft
