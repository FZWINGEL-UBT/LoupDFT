// Layer 3 (operators): seminumerical exact exchange (COSX / sn-K) over a Gaussian basis on the GPU (gto_snk.hpp).
//
// References:
//   - Neese, Wennmohs, Hansen, Becker, Chem. Phys. 356, 98 (2009).
//   - Izsak & Neese, J. Chem. Phys. 135, 144105 (2011).
//   - Helmich-Paris, de Souza, Neese, Izsak, J. Chem. Phys. 155, 104109 (2021).
//   - Laqua, Thompson, Kussmann, Ochsenfeld, J. Chem. Theory Comput. 16, 2046 (2020).
//   - Gill & Adamson, Chem. Phys. Lett. 261, 105 (1996); Ahlrichs, Phys. Chem. Chem. Phys. 8, 3072 (2006)
//     (exact erf(omega * r) / r Rys quadrature shift).
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012) (LS-THC AO collocation).
#include "operators/gto_snk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <string>
#include <type_traits>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "core/phase_timer.hpp"
#include "numerics/blas.hpp"
#include "numerics/gto_rys.cuh"
#include "numerics/gto_rys.hpp"
#include "numerics/ozaki.hpp"
#include "operators/gto_df.hpp"

namespace ldft::gto {
namespace {

constexpr double kSnkAoCut = 1e-13;     // shell extent for value-only AO on COSX grid
constexpr double kSnkPairCut = 1e-14;   // primitive pair screening threshold at build time
constexpr int kSnkDefaultChunk = 1024;  // grid points per spatial chunk
constexpr int kSnkMaxGroupPairs = 64;   // max partner shells B per SnkPairGroup (load balance)

// Compact Rys tables (interval width 1.0) for nr = 1..4:
//   FP32: [0, 36), degree 7  (< 1e-8 rel error, 7 FMAs)
//   FP64: [0, 52), degree 11 (< 1e-15 rel error, 11 FMAs vs 18, L1-resident)
constexpr int kF32Intervals = 36, kF32Degree = 7;
constexpr int kF64Intervals = 52, kF64Degree = 11;
constexpr int kFastMaxRoots = 4;

template <int kIv, int kDeg>
LDFT_HD constexpr int compact_rys_offset(int n) {
  return n * (n - 1) * (kIv * (kDeg + 1) + 1);
}

template <class Real, int kIv, int kDeg>
const std::vector<Real>& cached_rys_table_compact() {
  static const std::vector<Real> tab = [] {
    std::vector<Real> out(compact_rys_offset<kIv, kDeg>(kFastMaxRoots + 1), Real(0));
    constexpr int nd = kDeg + 1;
    double nodes[nd], cos_t[nd][nd];
    for (int j = 0; j < nd; ++j) {
      const double th = M_PI * (2 * j + 1) / (2.0 * nd);
      nodes[j] = std::cos(th);
      for (int k = 0; k < nd; ++k) cos_t[k][j] = std::cos(k * th);
    }
    for (int n = 1; n <= kFastMaxRoots; ++n) {
      Real* blk = out.data() + compact_rys_offset<kIv, kDeg>(n);
      double x[kFastMaxRoots], w[kFastMaxRoots], f[2 * kFastMaxRoots][nd];
      for (int iv = 0; iv < kIv; ++iv) {
        const double mid = iv + 0.5;
        for (int j = 0; j < nd; ++j) {
          rys_rule(n, mid + 0.5 * nodes[j], x, w);
          for (int r = 0; r < n; ++r) {
            f[r][j] = x[r];
            f[n + r][j] = w[r];
          }
        }
        for (int v = 0; v < 2 * n; ++v) {
          Real* c = blk + (iv * 2 * n + v) * nd;
          for (int k = 0; k < nd; ++k) {
            double s = 0.0;
            for (int j = 0; j < nd; ++j) s += f[v][j] * cos_t[k][j];
            c[k] = static_cast<Real>((k == 0 ? 1.0 : 2.0) * s / nd);
          }
        }
      }
      // Asymptotic Laguerre constants (l_r = T * x_r, W_r / 2 = sqrt(T) * w_r) from T = 1000
      rys_rule(n, 1000.0, x, w);
      Real* asym = blk + kIv * 2 * n * nd;
      for (int r = 0; r < n; ++r) {
        asym[r] = static_cast<Real>(1000.0 * x[r]);
        asym[n + r] = static_cast<Real>(std::sqrt(1000.0) * w[r]);
      }
    }
    return out;
  }();
  return tab;
}

LDFT_HD inline int ncart_of(int l) { return (l + 1) * (l + 2) / 2; }

LDFT_HD inline int class_id(int la, int lb) {
  // la >= lb, la <= 3: triangular index la * (la + 1) / 2 + lb in [0, 9]
  if (la <= kSnkFastMaxL && lb <= kSnkFastMaxL) return la * (la + 1) / 2 + lb;
  return kSnkFastClasses;
}

// Exponents (i, j, k) of Cartesian component m of shell l (PySCF / libcint order: i descending, then j).
LDFT_HD inline void cart_powers_snk(int l, int m, int& i, int& j, int& k) {
  int ii = l;
  while (m > l - ii) {
    m -= l - ii + 1;
    --ii;
  }
  i = ii;
  j = l - ii - m;
  k = m;
}

// Compile-time Cartesian power helpers (constexpr so I[][][] stays in registers when LA, LB, a, b are constant)
LDFT_HD constexpr int cart_i(int l, int m) {
  int ii = l;
  while (m > l - ii) {
    m -= l - ii + 1;
    --ii;
  }
  return ii;
}
LDFT_HD constexpr int cart_j(int l, int m) {
  int ii = l;
  while (m > l - ii) {
    m -= l - ii + 1;
    --ii;
  }
  return l - ii - m;
}
LDFT_HD constexpr int cart_k(int l, int m) {
  int ii = l;
  while (m > l - ii) {
    m -= l - ii + 1;
    --ii;
  }
  return m;
}

// Compile-time integer loop so Cartesian powers stay constexpr and I[][][] stays in registers (0 local stack).
template <int N, class F, int... Is>
__device__ __forceinline__ void static_for_impl(F&& f, std::integer_sequence<int, Is...>) {
  (f(std::integral_constant<int, Is>{}), ...);
}
template <int N, class F>
__device__ __forceinline__ void static_for(F&& f) {
  static_for_impl<N>(f, std::make_integer_sequence<int, N>{});
}

// 1-D Rys vertical recurrence + Head-Gordon-Pople horizontal transfer to b, fully unrolled in registers.
template <class Real, int LA, int LB>
__device__ __forceinline__ void axis_1d(Real c00, Real b10, Real ab, Real g0, Real* out) {
  constexpr int E = LA + LB;
  Real H[E + 1];
  H[0] = g0;
  if constexpr (E >= 1) H[1] = c00 * H[0];
#pragma unroll
  for (int e = 1; e < E; ++e) H[e + 1] = c00 * H[e] + static_cast<Real>(e) * b10 * H[e - 1];
#pragma unroll
  for (int a = 0; a <= LA; ++a) out[a * (LB + 1) + 0] = H[a];
#pragma unroll
  for (int b = 1; b <= LB; ++b) {
#pragma unroll
    for (int a = 0; a <= E - b; ++a) H[a] = H[a + 1] + ab * H[a];
#pragma unroll
    for (int a = 0; a <= LA; ++a) out[a * (LB + 1) + b] = H[a];
  }
}

// Fast Boys F_0(T) = w_0(T) for (s, s) pairs (skips u_0 evaluation completely).
__device__ __forceinline__ double eval_f0_fast(const double* __restrict__ tab, double T) {
  if (T >= 40.0) return 0.88622692545275801365 * rsqrt(T);
  const double* blk = tab + compact_rys_offset<kF64Intervals, kF64Degree>(1);
  constexpr int nd = kF64Degree + 1;
  int iv = static_cast<int>(T);
  if (iv >= kF64Intervals) iv = kF64Intervals - 1;
  const double s = 2.0 * (T - static_cast<double>(iv)) - 1.0;
  const double s2 = 2.0 * s;
  const double* cw = blk + (iv * 2 + 1) * nd;
  double b1 = 0.0, b2 = 0.0;
#pragma unroll
  for (int k = nd - 1; k >= 1; --k) {
    const double b0 = s2 * b1 - b2 + cw[k];
    b2 = b1;
    b1 = b0;
  }
  return s * b1 - b2 + cw[0];
}

__device__ __forceinline__ float eval_f0_fast(const float* __restrict__ tab, float T) {
  if (T >= 20.0f) return 0.88622692545f * rsqrtf(T);
  const float* blk = tab + compact_rys_offset<kF32Intervals, kF32Degree>(1);
  constexpr int nd = kF32Degree + 1;
  int iv = static_cast<int>(T);
  if (iv >= kF32Intervals) iv = kF32Intervals - 1;
  const float s = 2.0f * (T - static_cast<float>(iv)) - 1.0f;
  const float s2 = 2.0f * s;
  const float* cw = blk + (iv * 2 + 1) * nd;
  float b1 = 0.0f, b2 = 0.0f;
#pragma unroll
  for (int k = nd - 1; k >= 1; --k) {
    const float b0 = s2 * b1 - b2 + cw[k];
    b2 = b1;
    b1 = b0;
  }
  return s * b1 - b2 + cw[0];
}

// Fast device Rys evaluation for order NR (1..4) in double or float, with closed-form Laguerre asymptotics for NR=1,2.
template <int NR>
__device__ __forceinline__ void eval_rys_fast(const double* __restrict__ tab, double T, double* u, double* w) {
  constexpr double kAsym = 36.0 + 4.0 * NR;
  if (T >= kAsym) {
    const double invT = 1.0 / T;
    const double rsq = rsqrt(T);
    if constexpr (NR == 1) {
      u[0] = 0.5 * invT;
      w[0] = 0.88622692545275801365 * rsq;
    } else if constexpr (NR == 2) {
      u[0] = 0.27525512860841095090 * invT;
      u[1] = 2.72474487139158904910 * invT;
      w[0] = 0.80491410234822473500 * rsq;
      w[1] = 0.08131282310453327865 * rsq;
    } else {
      constexpr int nd = kF64Degree + 1;
      const double* asym = tab + compact_rys_offset<kF64Intervals, kF64Degree>(NR) + kF64Intervals * 2 * NR * nd;
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        u[r] = asym[r] * invT;
        w[r] = asym[NR + r] * rsq;
      }
    }
    return;
  }
  const double* blk = tab + compact_rys_offset<kF64Intervals, kF64Degree>(NR);
  constexpr int nd = kF64Degree + 1;
  int iv = static_cast<int>(T);
  if (iv >= kF64Intervals) iv = kF64Intervals - 1;
  const double s = 2.0 * (T - static_cast<double>(iv)) - 1.0;
  const double s2 = 2.0 * s;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const double* cu = blk + (iv * 2 * NR + r) * nd;
    double b1 = 0.0, b2 = 0.0;
#pragma unroll
    for (int k = nd - 1; k >= 1; --k) {
      const double b0 = s2 * b1 - b2 + cu[k];
      b2 = b1;
      b1 = b0;
    }
    u[r] = s * b1 - b2 + cu[0];
    const double* cw = blk + (iv * 2 * NR + NR + r) * nd;
    b1 = 0.0;
    b2 = 0.0;
#pragma unroll
    for (int k = nd - 1; k >= 1; --k) {
      const double b0 = s2 * b1 - b2 + cw[k];
      b2 = b1;
      b1 = b0;
    }
    w[r] = s * b1 - b2 + cw[0];
  }
}

template <int NR>
__device__ __forceinline__ void eval_rys_fast(const float* __restrict__ tab, float T, float* u, float* w) {
  constexpr float kAsym = 18.0f + 4.0f * NR;
  if (T >= kAsym) {
    const float invT = 1.0f / T;
    const float rsq = rsqrtf(T);
    if constexpr (NR == 1) {
      u[0] = 0.5f * invT;
      w[0] = 0.88622692545f * rsq;
    } else if constexpr (NR == 2) {
      u[0] = 0.2752551286f * invT;
      u[1] = 2.7247448714f * invT;
      w[0] = 0.8049141023f * rsq;
      w[1] = 0.0813128231f * rsq;
    } else {
      constexpr int nd = kF32Degree + 1;
      const float* asym = tab + compact_rys_offset<kF32Intervals, kF32Degree>(NR) + kF32Intervals * 2 * NR * nd;
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        u[r] = asym[r] * invT;
        w[r] = asym[NR + r] * rsq;
      }
    }
    return;
  }
  const float* blk = tab + compact_rys_offset<kF32Intervals, kF32Degree>(NR);
  constexpr int nd = kF32Degree + 1;
  int iv = static_cast<int>(T);
  if (iv >= kF32Intervals) iv = kF32Intervals - 1;
  const float s = 2.0f * (T - static_cast<float>(iv)) - 1.0f;
  const float s2 = 2.0f * s;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float* cu = blk + (iv * 2 * NR + r) * nd;
    float b1 = 0.0f, b2 = 0.0f;
#pragma unroll
    for (int k = nd - 1; k >= 1; --k) {
      const float b0 = s2 * b1 - b2 + cu[k];
      b2 = b1;
      b1 = b0;
    }
    u[r] = s * b1 - b2 + cu[0];
    const float* cw = blk + (iv * 2 * NR + NR + r) * nd;
    b1 = 0.0f;
    b2 = 0.0f;
#pragma unroll
    for (int k = nd - 1; k >= 1; --k) {
      const float b0 = s2 * b1 - b2 + cw[k];
      b2 = b1;
      b1 = b0;
    }
    w[r] = s * b1 - b2 + cw[0];
  }
}

__device__ __forceinline__ double rsqrt_t(double x) { return rsqrt(x); }
__device__ __forceinline__ float rsqrt_t(float x) { return rsqrtf(x); }
__device__ __forceinline__ double fabs_t(double x) { return fabs(x); }
__device__ __forceinline__ float fabs_t(float x) { return fabsf(x); }

// Box distance from point c to [lo, hi], minus sphere radius (clamped at 0).
template <class Real>
__device__ __forceinline__ Real box_sphere_dist(const Real c[3], Real rad, const Real lo[3], const Real hi[3]) {
  Real d2 = Real(0);
#pragma unroll
  for (int x = 0; x < 3; ++x) {
    const Real d = c[x] < lo[x] ? (lo[x] - c[x]) : (c[x] > hi[x] ? (c[x] - hi[x]) : Real(0));
    d2 += d * d;
  }
  if (d2 <= rad * rad) return Real(0);
  const Real dist = d2 * rsqrt_t(d2);
  return dist > rad ? (dist - rad) : Real(0);
}

struct SnkBoxF {
  float lo[3], hi[3];
};

__device__ __forceinline__ float box_sphere_dist_f(const float c[3], float rad, SnkBoxF b) {
  float d2 = 0.0f;
#pragma unroll
  for (int x = 0; x < 3; ++x) {
    const float d = c[x] < b.lo[x] ? (b.lo[x] - c[x]) : (c[x] > b.hi[x] ? (c[x] - b.hi[x]) : 0.0f);
    d2 += d * d;
  }
  if (d2 <= rad * rad) return 0.0f;
  const float dist = d2 * rsqrtf(d2);
  return dist > rad ? (dist - rad) : 0.0f;
}

// Specialised GPU sn-K nuclear-attraction + contraction kernel for (LA, LB) with 3 >= LA >= LB >= 0 and NSET sets.
// One thread per grid point g (100% coalesced reads/writes on pts, F, G); one block per (SnkPairGroup, g-tile).
// F_A and G_A stay in registers across all partner shells B in the group.
// Split mode (hyb_thr_f > 0): Real=double evaluates strong pairs (b_f >= hyb_thr_f); Real=float evaluates weak
// pairs (lo_thr_f <= b_f < hyb_thr_f), using identical float screening math so strong/weak never overlap or gap.
template <class Real, int LA, int LB, int NSET>
__global__ __launch_bounds__(128) void snk_pair_kernel(
    const SnkPairGroup* __restrict__ groups, const SnkShellPairT<Real>* __restrict__ pairs,
    const SnkPrimPairT<Real>* __restrict__ prims, const Real* __restrict__ rys, const Real* __restrict__ px,
    const Real* __restrict__ py, const Real* __restrict__ pz, int ng, int ncart, const Real* __restrict__ f,
    Real* __restrict__ g_out, const Real* __restrict__ fmax, Real lo0, Real lo1, Real lo2, Real hi0, Real hi1,
    Real hi2, Real chunk_thr, const float* __restrict__ fmax_f, SnkBoxF box_f, float lo_thr_f, float hyb_thr_f,
    Real omega2) {
  constexpr int NA = (LA + 1) * (LA + 2) / 2;
  constexpr int NB = (LB + 1) * (LB + 2) / 2;
  constexpr int E = LA + LB;
  constexpr int NR = E / 2 + 1;

  const int g = blockIdx.x * 128 + threadIdx.x;
  if (g >= ng) return;

  const SnkPairGroup grp = groups[blockIdx.y];
  const Real gx = px[g], gy = py[g], gz = pz[g];
  const Real lo[3] = {lo0, lo1, lo2};
  const Real hi[3] = {hi0, hi1, hi2};
  const Real fa_max = fmax[grp.a];
  const i64 n_stride = static_cast<i64>(ng);
  const i64 set_stride = n_stride * ncart;

  Real fa[NSET][NA];
  Real ga[NSET][NA];
#pragma unroll
  for (int s = 0; s < NSET; ++s) {
    const Real* fbase = f + s * set_stride + static_cast<i64>(grp.ca) * n_stride + g;
#pragma unroll
    for (int a = 0; a < NA; ++a) {
      fa[s][a] = fbase[a * n_stride];
      ga[s][a] = Real(0);
    }
  }

  bool any_a = false;
  // Stagger B-loop start per (shell A, g-tile) to avoid atomicAdd collisions on G[g, b]
  const int start = (grp.a * 17 + blockIdx.x * 31) % grp.nb;
  for (int step = 0; step < grp.nb; ++step) {
    const int ip = grp.b0 + (start + step < grp.nb ? start + step : start + step - grp.nb);
    const SnkShellPairT<Real> pr = pairs[ip];
    const Real fb_max = fmax[pr.b];
    const Real fm = fa_max > fb_max ? fa_max : fb_max;
    if (fm <= Real(0)) continue;
    if (hyb_thr_f > 0.0f) {
      const float c_f[3] = {static_cast<float>(pr.center[0]), static_cast<float>(pr.center[1]),
                            static_cast<float>(pr.center[2])};
      const float rmin_f = box_sphere_dist_f(c_f, static_cast<float>(pr.radius), box_f);
      const float abound_f = static_cast<float>(pr.bound) *
                             rsqrtf(1.0f + 0.5f * static_cast<float>(pr.p_min) * rmin_f * rmin_f);
      const float fa_f = fmax_f[grp.a], fb_f = fmax_f[pr.b];
      const float fm_f = fa_f > fb_f ? fa_f : fb_f;
      const float prod_f = abound_f * fm_f;
      if constexpr (sizeof(Real) == 8) {
        if (prod_f < hyb_thr_f) continue;
      } else {
        if (prod_f < lo_thr_f || prod_f >= hyb_thr_f) continue;
      }
    } else {
      const Real rmin = box_sphere_dist(pr.center, pr.radius, lo, hi);
      const Real abound = pr.bound * rsqrt_t(Real(1) + Real(0.5) * pr.p_min * rmin * rmin);
      if (abound * fm < chunk_thr) continue;
    }

    any_a = true;
    Real fb[NSET][NB];
    Real gb[NSET][NB];
#pragma unroll
    for (int s = 0; s < NSET; ++s) {
      const Real* fbase = f + s * set_stride + static_cast<i64>(pr.cb) * n_stride + g;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        fb[s][b] = fbase[b * n_stride];
        gb[s][b] = Real(0);
      }
    }

    const Real ab0 = pr.AB[0], ab1 = pr.AB[1], ab2 = pr.AB[2];

    for (int k = pr.p0; k < pr.p0 + pr.np; ++k) {
      const SnkPrimPairT<Real> pp = prims[k];
      // Exact Gill-Adamson (1996) / Ahlrichs (2006) Rys modification for erf(omega r) / r:
      // theta = omega^2 / (p + omega^2), T_eff = p * theta * |P - g|^2, u_eff = theta * u
      // (sqrt(theta) prefactor already folded into pp.pref and pp.bound at build time).
      const Real theta = (omega2 > Real(0)) ? (omega2 / (pp.p + omega2)) : Real(1);
      const Real p_eff = pp.p * theta;
      if (pr.np > 1) {
        const Real dp = box_sphere_dist(pp.P, Real(0), lo, hi);
        if (pp.bound * rsqrt_t(Real(1) + Real(0.5) * p_eff * dp * dp) * fm < chunk_thr) continue;
      }
      const Real pcx = pp.P[0] - gx, pcy = pp.P[1] - gy, pcz = pp.P[2] - gz;
      const Real T = p_eff * (pcx * pcx + pcy * pcy + pcz * pcz);

      if constexpr (LA == 0 && LB == 0) {
        const Real v = pp.pref * eval_f0_fast(rys, T);
#pragma unroll
        for (int s = 0; s < NSET; ++s) {
          ga[s][0] += v * fb[s][0];
          gb[s][0] += v * fa[s][0];
        }
      } else if constexpr (LA == 1 && LB == 0) {
        Real u[1], w[1];
        eval_rys_fast<1>(rys, T, u, w);
        const Real ur = theta * u[0];
        const Real g0 = pp.pref * w[0];
        const Real v0 = (pp.PA[0] - ur * pcx) * g0;
        const Real v1 = (pp.PA[1] - ur * pcy) * g0;
        const Real v2 = (pp.PA[2] - ur * pcz) * g0;
#pragma unroll
        for (int s = 0; s < NSET; ++s) {
          const Real fbs = fb[s][0];
          ga[s][0] += v0 * fbs;
          ga[s][1] += v1 * fbs;
          ga[s][2] += v2 * fbs;
          gb[s][0] += v0 * fa[s][0] + v1 * fa[s][1] + v2 * fa[s][2];
        }
      } else {
        Real u[NR], w[NR];
        eval_rys_fast<NR>(rys, T, u, w);
        const Real inv2p = Real(0.5) / pp.p;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const Real ur = theta * u[r];
          const Real b10 = (Real(1) - ur) * inv2p;
          Real Ix[(LA + 1) * (LB + 1)], Iy[(LA + 1) * (LB + 1)], Iz[(LA + 1) * (LB + 1)];
          axis_1d<Real, LA, LB>(pp.PA[0] - ur * pcx, b10, ab0, w[r] * pp.pref, Ix);
          axis_1d<Real, LA, LB>(pp.PA[1] - ur * pcy, b10, ab1, Real(1), Iy);
          axis_1d<Real, LA, LB>(pp.PA[2] - ur * pcz, b10, ab2, Real(1), Iz);
          static_for<NA>([&](auto a_c) {
            constexpr int a = decltype(a_c)::value;
            constexpr int ax = cart_i(LA, a), ay = cart_j(LA, a), az = cart_k(LA, a);
            static_for<NB>([&](auto b_c) {
              constexpr int b = decltype(b_c)::value;
              constexpr int bx = cart_i(LB, b), by = cart_j(LB, b), bz = cart_k(LB, b);
              const Real v = Ix[ax * (LB + 1) + bx] * Iy[ay * (LB + 1) + by] * Iz[az * (LB + 1) + bz];
#pragma unroll
              for (int s = 0; s < NSET; ++s) {
                ga[s][a] += v * fb[s][b];
                gb[s][b] += v * fa[s][a];
              }
            });
          });
        }
      }
    }
    if (!pr.same) {
#pragma unroll
      for (int s = 0; s < NSET; ++s) {
        Real* gbase = g_out + s * set_stride + static_cast<i64>(pr.cb) * n_stride + g;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          if (gb[s][b] != Real(0)) atomicAdd(gbase + b * n_stride, gb[s][b]);
        }
      }
    }
  }

  if (any_a) {
#pragma unroll
    for (int s = 0; s < NSET; ++s) {
      Real* gbase = g_out + s * set_stride + static_cast<i64>(grp.ca) * n_stride + g;
#pragma unroll
      for (int a = 0; a < NA; ++a) {
        if (ga[s][a] != Real(0)) atomicAdd(gbase + a * n_stride, ga[s][a]);
      }
    }
  }
}

// General fallback kernel for la > 3 (up to l = 6, E <= 12, NR <= 7), single set per launch.
template <class Real>
__global__ __launch_bounds__(128) void snk_pair_general_kernel(
    const Shell* __restrict__ shells, const SnkPairGroup* __restrict__ groups,
    const SnkShellPairT<Real>* __restrict__ pairs, const SnkPrimPairT<Real>* __restrict__ prims,
    const double* __restrict__ rys64, const Real* __restrict__ px, const Real* __restrict__ py,
    const Real* __restrict__ pz, int ng, int ncart, const Real* __restrict__ f, Real* __restrict__ g_out,
    const Real* __restrict__ fmax, Real lo0, Real lo1, Real lo2, Real hi0, Real hi1, Real hi2, Real chunk_thr,
    double omega2) {
  const int g = blockIdx.y * 128 + threadIdx.x;
  if (g >= ng) return;

  const SnkPairGroup grp = groups[blockIdx.x];
  const int la = shells[grp.a].l;
  const int na = ncart_of(la);
  const Real gx = px[g], gy = py[g], gz = pz[g];
  const Real lo[3] = {lo0, lo1, lo2};
  const Real hi[3] = {hi0, hi1, hi2};
  const Real fa_max = fmax[grp.a];
  const i64 n_stride = static_cast<i64>(ng);

  double fa[kSnkMaxCart], ga[kSnkMaxCart];
  for (int a = 0; a < na; ++a) {
    fa[a] = static_cast<double>(f[static_cast<i64>(grp.ca + a) * n_stride + g]);
    ga[a] = 0.0;
  }

  bool any_a = false;
  for (int ip = grp.b0; ip < grp.b0 + grp.nb; ++ip) {
    const SnkShellPairT<Real> pr = pairs[ip];
    const Real fb_max = fmax[pr.b];
    const Real fm = fa_max > fb_max ? fa_max : fb_max;
    if (fm <= Real(0)) continue;
    const Real rmin = box_sphere_dist(pr.center, pr.radius, lo, hi);
    const Real abound = pr.bound * rsqrt_t(Real(1) + Real(0.5) * pr.p_min * rmin * rmin);
    if (abound * fm < chunk_thr) continue;

    any_a = true;
    const int lb = shells[pr.b].l;
    const int nb = ncart_of(lb);
    const int E = la + lb;
    const int nr = E / 2 + 1;
    double fb[kSnkMaxCart], gb[kSnkMaxCart];
    for (int b = 0; b < nb; ++b) {
      fb[b] = static_cast<double>(f[static_cast<i64>(pr.cb + b) * n_stride + g]);
      gb[b] = 0.0;
    }

    const double ab[3] = {static_cast<double>(pr.AB[0]), static_cast<double>(pr.AB[1]), static_cast<double>(pr.AB[2])};
    for (int k = pr.p0; k < pr.p0 + pr.np; ++k) {
      const SnkPrimPairT<Real> pp = prims[k];
      const double p = static_cast<double>(pp.p);
      // Gill & Adamson (1996) / Ahlrichs (2006) erf(omega r) / r Rys shift (sqrt(theta) already in pp.pref).
      const double theta = (omega2 > 0.0) ? (omega2 / (p + omega2)) : 1.0;
      const double p_eff = p * theta;
      const double pc[3] = {static_cast<double>(pp.P[0]) - static_cast<double>(gx),
                            static_cast<double>(pp.P[1]) - static_cast<double>(gy),
                            static_cast<double>(pp.P[2]) - static_cast<double>(gz)};
      const double T = p_eff * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
      const double inv2p = 0.5 / p;
      const double pref = static_cast<double>(pp.pref);

      for (int r = 0; r < nr; ++r) {
        const double ur = theta * rys_value(rys64, nr, T, r);
        const double wr = rys_value(rys64, nr, T, nr + r);
        const double b10 = (1.0 - ur) * inv2p;
        double I[3][7][7];
        for (int d = 0; d < 3; ++d) {
          const double c00 = static_cast<double>(pp.PA[d]) - ur * pc[d];
          double H[13];
          H[0] = (d == 0) ? (wr * pref) : 1.0;
          if (E >= 1) H[1] = c00 * H[0];
          for (int e = 1; e < E; ++e) H[e + 1] = c00 * H[e] + e * b10 * H[e - 1];
          for (int a = 0; a <= la; ++a) I[d][a][0] = H[a];
          for (int b = 1; b <= lb; ++b) {
            for (int a = 0; a <= E - b; ++a) H[a] = H[a + 1] + ab[d] * H[a];
            for (int a = 0; a <= la; ++a) I[d][a][b] = H[a];
          }
        }
        for (int a = 0; a < na; ++a) {
          int ax, ay, az;
          cart_powers_snk(la, a, ax, ay, az);
          for (int b = 0; b < nb; ++b) {
            int bx, by, bz;
            cart_powers_snk(lb, b, bx, by, bz);
            const double v = I[0][ax][bx] * I[1][ay][by] * I[2][az][bz];
            ga[a] += v * fb[b];
            gb[b] += v * fa[a];
          }
        }
      }
    }
    if (!pr.same) {
      for (int b = 0; b < nb; ++b) {
        if (gb[b] != 0.0) atomicAdd(g_out + static_cast<i64>(pr.cb + b) * n_stride + g, static_cast<Real>(gb[b]));
      }
    }
  }
  if (any_a) {
    for (int a = 0; a < na; ++a) {
      if (ga[a] != 0.0) atomicAdd(g_out + static_cast<i64>(grp.ca + a) * n_stride + g, static_cast<Real>(ga[a]));
    }
  }
}

// Per-shell max |F_cart| over all sets and grid points in a chunk (1 block per shell).
template <class Real>
__global__ __launch_bounds__(128) void f_shell_max_kernel(const int* __restrict__ sh_cart,
                                                          const int* __restrict__ sh_ncart, int ng, int ncart,
                                                          int nset, const Real* __restrict__ f,
                                                          Real* __restrict__ fmax) {
  __shared__ Real sdata[128];
  const int s = blockIdx.x;
  const int c0 = sh_cart[s], nc = sh_ncart[s];
  const i64 n_stride = static_cast<i64>(ng);
  const i64 set_stride = n_stride * ncart;
  Real mx = Real(0);
  for (int iset = 0; iset < nset; ++iset) {
    const Real* fset = f + iset * set_stride + static_cast<i64>(c0) * n_stride;
    const i64 tot = static_cast<i64>(nc) * ng;
    for (i64 idx = threadIdx.x; idx < tot; idx += 128) {
      const Real v = fabs_t(fset[idx]);
      if (v > mx) mx = v;
    }
  }
  sdata[threadIdx.x] = mx;
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (threadIdx.x < off && sdata[threadIdx.x + off] > sdata[threadIdx.x]) sdata[threadIdx.x] = sdata[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) fmax[s] = sdata[0];
}

// Largest distance at which a Cartesian component of the shell reaches kSnkAoCut (value only).
double shell_extent_val(const Shell& s, const std::vector<double>& exps, const std::vector<double>& coefs) {
  auto bound = [&](double r) {
    double v = 0.0;
    for (int p = 0; p < s.nprim; ++p) {
      const double a = exps[s.prim + p], c = std::fabs(coefs[s.prim + p] * s.fac);
      v += c * std::pow(r, s.l) * std::exp(-a * r * r);
    }
    return v;
  };
  for (double r = 60.0; r > 0.0; r -= 0.05)
    if (bound(r) >= kSnkAoCut) return r + 0.05;
  return 0.05;
}

// Launch helper for all 10 compile-time (LA, LB) classes for a given Real and NSET (1 or 3).
template <class Real, int NSET>
void launch_fast_classes(const Device& dev, const SnkPairGroup* groups, const int* g0, const int* ng_cls,
                         const SnkShellPairT<Real>* pairs, const SnkPrimPairT<Real>* prims, const Real* rys,
                         const Real* px, const Real* py, const Real* pz, int ng, int ncart, const Real* f, Real* g_out,
                         const Real* fmax, Real lo0, Real lo1, Real lo2, Real hi0, Real hi1, Real hi2, Real thr,
                         const float* fmax_f, SnkBoxF box_f, float lo_thr_f, float hyb_thr_f, Real omega2) {
  const int gy = (ng + 127) / 128;
  auto go = [&](auto la_c, auto lb_c, int cid) {
    constexpr int LA = decltype(la_c)::value;
    constexpr int LB = decltype(lb_c)::value;
    const int ngrp = ng_cls[cid];
    if (ngrp <= 0) return;
    // Put g-tiles in gridDim.x so SMs spread across different g-tiles first (less atomicAdd contention);
    // chunk ngrp by 65535 for gridDim.y safety on huge molecules.
    for (int off = 0; off < ngrp; off += 65535) {
      const int cnt = std::min(65535, ngrp - off);
      if constexpr (sizeof(Real) == 8 && LA == 3 && NSET > 1) {
        const i64 ss = static_cast<i64>(ng) * ncart;
        for (int s = 0; s < NSET; ++s) {
          snk_pair_kernel<Real, LA, LB, 1><<<dim3(gy, cnt), 128, 0, dev.stream()>>>(
              groups + g0[cid] + off, pairs, prims, rys, px, py, pz, ng, ncart, f + s * ss, g_out + s * ss, fmax, lo0,
              lo1, lo2, hi0, hi1, hi2, thr, fmax_f, box_f, lo_thr_f, hyb_thr_f, omega2);
        }
      } else {
        snk_pair_kernel<Real, LA, LB, NSET><<<dim3(gy, cnt), 128, 0, dev.stream()>>>(
            groups + g0[cid] + off, pairs, prims, rys, px, py, pz, ng, ncart, f, g_out, fmax, lo0, lo1, lo2, hi0, hi1,
            hi2, thr, fmax_f, box_f, lo_thr_f, hyb_thr_f, omega2);
      }
    }
    LDFT_CUDA(gpuGetLastError());
  };
  go(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, 0);
  go(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, 1);
  go(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, 2);
  go(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{}, 3);
  go(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, 4);
  go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, 5);
  go(std::integral_constant<int, 3>{}, std::integral_constant<int, 0>{}, 6);
  go(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{}, 7);
  go(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, 8);
  go(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{}, 9);
}

void scale_by_weight_d(Device& dev, int n, int cols, const double* w, double* g) {
  parallel_for(dev, static_cast<i64>(n) * cols, [=] __device__(i64 i) { g[i] *= w[i % n]; });
}

void scale_by_weight_f(Device& dev, int n, int cols, const float* w, float* g) {
  parallel_for(dev, static_cast<i64>(n) * cols, [=] __device__(i64 i) { g[i] *= w[i % n]; });
}

void cast_d2f(Device& dev, i64 n, const double* in, float* out) {
  parallel_for(dev, n, [=] __device__(i64 i) { out[i] = static_cast<float>(in[i]); });
}

void add_f32_to_f64(Device& dev, i64 n, const float* in, double* out) {
  parallel_for(dev, n, [=] __device__(i64 i) { out[i] += static_cast<double>(in[i]); });
}

void sym_finish(Device& dev, int n, const double* m, double* out, bool sym, bool anti) {
  const i64 nn = static_cast<i64>(n) * n;
  if (anti) {
    parallel_for(dev, nn, [=] __device__(i64 i) {
      const i64 r = i % n, c = i / n;
      out[i] = 0.5 * (m[r + c * n] - m[c + r * n]);
    });
  } else if (sym) {
    parallel_for(dev, nn, [=] __device__(i64 i) {
      const i64 r = i % n, c = i / n;
      out[i] = 0.5 * (m[r + c * n] + m[c + r * n]);
    });
  } else {
    parallel_for(dev, nn, [=] __device__(i64 i) { out[i] = m[i]; });
  }
}

void compute_sum_wphi(Device& dev, int n, int na, const double* phi, const double* w, double* col_sums) {
  parallel_for(dev, na, [=] __device__(i64 a) {
    const double* col = phi + a * n;
    double s = 0.0;
    for (int g = 0; g < n; ++g) s += fabs(w[g] * col[g]);
    col_sums[a] = s;
  });
}

}  // namespace

GtoSnK::GtoSnK(Device& dev, const std::vector<Shell>& shells, const std::vector<double>& exps,
               const std::vector<double>& coefs, const double* c2s, int nao,
               const std::vector<double>& points, int block, double omega)
    : dev_(dev),
      nshell_(static_cast<int>(shells.size())),
      nao_(nao),
      npoints_(static_cast<int>(points.size() / 4)),
      omega_(omega) {
  LDFT_REQUIRE(omega_ >= 0.0, "GtoSnK: negative omega (" << omega_ << ") not supported; use omega >= 0");
  if (const char* env_thr = std::getenv("LOUPDFT_COSX_THR")) thr_ = std::atof(env_thr);
  if (const char* env_hyb = std::getenv("LOUPDFT_COSX_HYBRID_THR")) hybrid_thr_ = std::atof(env_hyb);
  if (block <= 0) {
    if (const char* env_blk = std::getenv("LOUPDFT_COSX_BLOCK")) block = std::atoi(env_blk);
  }
  for (const Shell& s : shells) {
    LDFT_REQUIRE(ncart_of(s.l) <= kSnkMaxCart, "GtoSnK: orbital l " << s.l << " above 6");
    ncart_ = std::max(ncart_, s.cart + ncart_of(s.l));
  }

  auto& ar = dev_.arena();
  auto send_d = [&](const std::vector<double>& h) {
    double* p = ar.alloc<double>(std::max<std::size_t>(h.size(), 1));
    if (!h.empty()) dev_.upload(p, h.data(), h.size() * sizeof(double));
    return p;
  };
  auto send_f = [&](const std::vector<float>& h) {
    float* p = ar.alloc<float>(std::max<std::size_t>(h.size(), 1));
    if (!h.empty()) dev_.upload(p, h.data(), h.size() * sizeof(float));
    return p;
  };
  auto send_i = [&](const std::vector<int>& h) {
    int* p = ar.alloc<int>(std::max<std::size_t>(h.size(), 1));
    if (!h.empty()) dev_.upload(p, h.data(), h.size() * sizeof(int));
    return p;
  };

  shells_ = ar.alloc<Shell>(std::max(nshell_, 1));
  dev_.upload(shells_, shells.data(), nshell_ * sizeof(Shell));
  exps_ = send_d(exps);
  coefs_ = send_d(coefs);

  c2s_ = c2s;

  cartesian_ = (ncart_ == nao_);
  std::vector<int> so(nshell_), nsp(nshell_), scart(nshell_), sncart(nshell_);
  int off = 0;
  for (int s = 0; s < nshell_; ++s) {
    so[s] = off;
    nsp[s] = cartesian_ ? ncart_of(shells[s].l) : 2 * shells[s].l + 1;
    scart[s] = shells[s].cart;
    sncart[s] = ncart_of(shells[s].l);
    off += nsp[s];
  }
  LDFT_REQUIRE(off == nao_, "GtoSnK: " << off << " functions in shells, " << nao_ << " in c2s");
  sph_ = send_i(so);
  shell_cart_ = send_i(scart);
  shell_ncart_ = send_i(sncart);

  q_ = ar.alloc<double>(static_cast<i64>(nao_) * nao_);
  rys64_ = send_d(rys_table());
  rys64_fast_ = send_d(cached_rys_table_compact<double, kF64Intervals, kF64Degree>());
  rys32_ = send_f(cached_rys_table_compact<float, kF32Intervals, kF32Degree>());

  // Spatial chunks via recursive bisection along the longest bounding-box axis (as GtoGrid)
  const int target = block > 0 ? block : kSnkDefaultChunk;
  std::vector<int> idx(npoints_);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<std::pair<int, int>> ranges;
  std::vector<std::pair<int, int>> stack{{0, npoints_}};
  while (!stack.empty()) {
    auto [b, e] = stack.back();
    stack.pop_back();
    if (e - b <= target) {
      if (e > b) ranges.push_back({b, e});
      continue;
    }
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = b; i < e; ++i)
      for (int x = 0; x < 3; ++x) {
        lo[x] = std::min(lo[x], points[4LL * idx[i] + x]);
        hi[x] = std::max(hi[x], points[4LL * idx[i] + x]);
      }
    int ax = 0;
    for (int x = 1; x < 3; ++x)
      if (hi[x] - lo[x] > hi[ax] - lo[ax]) ax = x;
    const int mid = b + (e - b) / 2;
    std::nth_element(idx.begin() + b, idx.begin() + mid, idx.begin() + e,
                     [&](int i, int j) { return points[4LL * i + ax] < points[4LL * j + ax]; });
    stack.push_back({mid, e});
    stack.push_back({b, mid});
  }

  std::vector<double> px(npoints_), py(npoints_), pz(npoints_), pw(npoints_);
  std::vector<float> pxf(npoints_), pyf(npoints_), pzf(npoints_), pwf(npoints_);
  for (int i = 0; i < npoints_; ++i) {
    const i64 src = 4LL * idx[i];
    px[i] = points[src];
    py[i] = points[src + 1];
    pz[i] = points[src + 2];
    pw[i] = points[src + 3];
    pxf[i] = static_cast<float>(px[i]);
    pyf[i] = static_cast<float>(py[i]);
    pzf[i] = static_cast<float>(pz[i]);
    pwf[i] = static_cast<float>(pw[i]);
  }
  px_ = send_d(px);
  py_ = send_d(py);
  pz_ = send_d(pz);
  pw_ = send_d(pw);
  pxf_ = send_f(pxf);
  pyf_ = send_f(pyf);
  pzf_ = send_f(pzf);
  pwf_ = send_f(pwf);

  std::vector<double> ext(nshell_);
  for (int s = 0; s < nshell_; ++s) ext[s] = shell_extent_val(shells[s], exps, coefs);

  std::vector<int> ash, acol, aao;
  for (auto [b, e] : ranges) {
    Chunk ch{};
    ch.p0 = b;
    ch.n = e - b;
    ch.s0 = static_cast<int>(ash.size());
    ch.a0 = static_cast<int>(aao.size());
    ch.sum_wphi_max = 1.0;
    for (int x = 0; x < 3; ++x) {
      ch.lo[x] = 1e300;
      ch.hi[x] = -1e300;
    }
    for (int i = b; i < e; ++i) {
      ch.lo[0] = std::min(ch.lo[0], px[i]);
      ch.hi[0] = std::max(ch.hi[0], px[i]);
      ch.lo[1] = std::min(ch.lo[1], py[i]);
      ch.hi[1] = std::max(ch.hi[1], py[i]);
      ch.lo[2] = std::min(ch.lo[2], pz[i]);
      ch.hi[2] = std::max(ch.hi[2], pz[i]);
    }
    for (int s = 0; s < nshell_; ++s) {
      double d2 = 0.0;
      for (int x = 0; x < 3; ++x) {
        const double c = shells[s].center[x];
        const double d = c < ch.lo[x] ? ch.lo[x] - c : (c > ch.hi[x] ? c - ch.hi[x] : 0.0);
        d2 += d * d;
      }
      if (d2 > ext[s] * ext[s]) continue;
      ash.push_back(s);
      acol.push_back(ch.na);
      for (int j = 0; j < nsp[s]; ++j) aao.push_back(so[s] + j);
      ++ch.ns;
      ch.na += nsp[s];
    }
    nact_max_ = std::max(nact_max_, ch.na);
    chunks_.push_back(ch);
  }
  act_shell_ = send_i(ash);
  act_col_ = send_i(acol);
  act_ao_ = send_i(aao);
  block_ = 0;
  for (const Chunk& c : chunks_) block_ = std::max(block_, c.n);

  // Build screened primitive & shell pairs, bucketed by (la, lb) class (la >= lb)
  const double omega2 = omega_ * omega_;
  std::vector<SnkPrimPairT<double>> h_prims64;
  std::vector<std::vector<SnkShellPairT<double>>> cls_pairs(kSnkFastClasses + 1);
  for (int i = 0; i < nshell_; ++i) {
    for (int j = 0; j <= i; ++j) {
      int a = i, b = j;
      if (shells[a].l < shells[b].l) std::swap(a, b);
      const Shell& A = shells[a];
      const Shell& B = shells[b];
      const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
      const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
      const double fac = A.fac * B.fac;

      const int p0 = static_cast<int>(h_prims64.size());
      double sum_bound = 0.0, p_min = 1e300;
      double csum[3] = {0.0, 0.0, 0.0};
      int np = 0;
      for (int ia = 0; ia < A.nprim; ++ia) {
        const double al = exps[A.prim + ia], ca = coefs[A.prim + ia];
        for (int ib = 0; ib < B.nprim; ++ib) {
          const double be = exps[B.prim + ib], cb = coefs[B.prim + ib];
          const double p = al + be;
          const double arg = al * be / p * ab2;
          if (arg > 60.0) continue;
          // Gill & Adamson (1996) / Ahlrichs (2006): fold sqrt(theta) into pref and use p_eff = p * theta
          // for distance-decay screening so tight core primitives are never over-screened at finite omega.
          const double theta = (omega2 > 0.0) ? (omega2 / (p + omega2)) : 1.0;
          const double p_eff = p * theta;
          const double pref = (2.0 * M_PI / p) * std::exp(-arg) * ca * cb * fac * std::sqrt(theta);
          double P[3], PA[3], PB[3];
          double pa2 = 0.0, pb2 = 0.0;
          for (int x = 0; x < 3; ++x) {
            P[x] = (al * A.center[x] + be * B.center[x]) / p;
            PA[x] = P[x] - A.center[x];
            PB[x] = P[x] - B.center[x];
            pa2 += PA[x] * PA[x];
            pb2 += PB[x] * PB[x];
          }
          // Rigorous upper bound on max_{a,b} |A_ab(g)| at R = 0
          const double poly_a = A.l == 0 ? 1.0 : std::pow(std::sqrt(pa2) + std::sqrt(A.l / p), A.l);
          const double poly_b = B.l == 0 ? 1.0 : std::pow(std::sqrt(pb2) + std::sqrt(B.l / p), B.l);
          const double qbound = 2.0 * std::fabs(pref) * poly_a * poly_b;
          if (qbound < kSnkPairCut) continue;

          SnkPrimPairT<double> pp;
          pp.p = p;
          pp.pref = pref;
          for (int x = 0; x < 3; ++x) {
            pp.P[x] = P[x];
            pp.PA[x] = PA[x];
            csum[x] += P[x];
          }
          pp.bound = qbound;
          h_prims64.push_back(pp);
          sum_bound += qbound;
          p_min = std::min(p_min, p_eff);
          ++np;
        }
      }
      if (np == 0) continue;
      SnkShellPairT<double> sp{};
      sp.a = a;
      sp.b = b;
      sp.ca = A.cart;
      sp.cb = B.cart;
      sp.p0 = p0;
      sp.np = np;
      sp.same = (a == b) ? 1 : 0;
      for (int x = 0; x < 3; ++x) {
        sp.AB[x] = AB[x];
        sp.center[x] = csum[x] / np;
      }
      double r2max = 0.0;
      for (int k = p0; k < p0 + np; ++k) {
        double d2 = 0.0;
        for (int x = 0; x < 3; ++x) {
          const double dx = h_prims64[k].P[x] - sp.center[x];
          d2 += dx * dx;
        }
        r2max = std::max(r2max, d2);
      }
      sp.radius = std::sqrt(r2max);
      sp.p_min = p_min;
      sp.bound = sum_bound;
      cls_pairs[class_id(A.l, B.l)].push_back(sp);
    }
  }

  std::vector<SnkShellPairT<double>> h_pairs64;
  std::vector<SnkPairGroup> h_groups;
  for (int cid = 0; cid <= kSnkFastClasses; ++cid) {
    auto& vp = cls_pairs[cid];
    std::sort(vp.begin(), vp.end(), [](const auto& u, const auto& v) {
      return u.a != v.a ? u.a < v.a : u.b < v.b;
    });
    class_g0_[cid] = static_cast<int>(h_groups.size());
    std::size_t idx_p = 0;
    while (idx_p < vp.size()) {
      const int a = vp[idx_p].a, ca = vp[idx_p].ca;
      const int b0 = static_cast<int>(h_pairs64.size());
      int cnt = 0;
      while (idx_p < vp.size() && vp[idx_p].a == a && cnt < kSnkMaxGroupPairs) {
        h_pairs64.push_back(vp[idx_p]);
        ++idx_p;
        ++cnt;
      }
      h_groups.push_back({a, ca, b0, cnt});
    }
    class_ng_[cid] = static_cast<int>(h_groups.size()) - class_g0_[cid];
  }

  std::vector<SnkPrimPairT<float>> h_prims32(h_prims64.size());
  for (std::size_t i = 0; i < h_prims64.size(); ++i) {
    h_prims32[i].p = static_cast<float>(h_prims64[i].p);
    h_prims32[i].pref = static_cast<float>(h_prims64[i].pref);
    for (int x = 0; x < 3; ++x) {
      h_prims32[i].P[x] = static_cast<float>(h_prims64[i].P[x]);
      h_prims32[i].PA[x] = static_cast<float>(h_prims64[i].PA[x]);
    }
    h_prims32[i].bound = static_cast<float>(h_prims64[i].bound);
  }
  std::vector<SnkShellPairT<float>> h_pairs32(h_pairs64.size());
  for (std::size_t i = 0; i < h_pairs64.size(); ++i) {
    const auto& s = h_pairs64[i];
    auto& d = h_pairs32[i];
    d.a = s.a;
    d.b = s.b;
    d.ca = s.ca;
    d.cb = s.cb;
    d.p0 = s.p0;
    d.np = s.np;
    d.same = s.same;
    for (int x = 0; x < 3; ++x) {
      d.AB[x] = static_cast<float>(s.AB[x]);
      d.center[x] = static_cast<float>(s.center[x]);
    }
    d.radius = static_cast<float>(s.radius);
    d.p_min = static_cast<float>(s.p_min);
    d.bound = static_cast<float>(s.bound);
  }

  prims64_ = ar.alloc<SnkPrimPairT<double>>(std::max<std::size_t>(h_prims64.size(), 1));
  if (!h_prims64.empty()) dev_.upload(prims64_, h_prims64.data(), h_prims64.size() * sizeof(SnkPrimPairT<double>));
  pairs64_ = ar.alloc<SnkShellPairT<double>>(std::max<std::size_t>(h_pairs64.size(), 1));
  if (!h_pairs64.empty()) dev_.upload(pairs64_, h_pairs64.data(), h_pairs64.size() * sizeof(SnkShellPairT<double>));
  prims32_ = ar.alloc<SnkPrimPairT<float>>(std::max<std::size_t>(h_prims32.size(), 1));
  if (!h_prims32.empty()) dev_.upload(prims32_, h_prims32.data(), h_prims32.size() * sizeof(SnkPrimPairT<float>));
  pairs32_ = ar.alloc<SnkShellPairT<float>>(std::max<std::size_t>(h_pairs32.size(), 1));
  if (!h_pairs32.empty()) dev_.upload(pairs32_, h_pairs32.data(), h_pairs32.size() * sizeof(SnkShellPairT<float>));
  groups_ = ar.alloc<SnkPairGroup>(std::max<std::size_t>(h_groups.size(), 1));
  if (!h_groups.empty()) dev_.upload(groups_, h_groups.data(), h_groups.size() * sizeof(SnkPairGroup));
}

GtoSnK::~GtoSnK() {
  if (phi_cache_f32_) (void)gpuFree(phi_cache_f32_);
  if (phi_cache_) (void)gpuFree(phi_cache_);
  if (ycart_cache_) (void)gpuFree(ycart_cache_);
}

void GtoSnK::eval_ao(int c, double* phi) {
  const Chunk ch = chunks_[c];
  const int n = ch.n;
  const Shell* sh = shells_;
  const int* sph = sph_;
  const int* ash = act_shell_ + ch.s0;
  const int* acol = act_col_ + ch.s0;
  const double *ex = exps_, *cf = coefs_, *c2s = c2s_;
  const double *px = px_ + ch.p0, *py = py_ + ch.p0, *pz = pz_ + ch.p0;
  const int nc_all = ncart_;
  const bool cart = cartesian_;
  parallel_for(dev_, static_cast<i64>(n) * ch.ns, [=] __device__(i64 i) {
    const int g = static_cast<int>(i % n), k = static_cast<int>(i / n), s = ash[k];
    const Shell S = sh[s];
    const double dx = px[g] - S.center[0], dy = py[g] - S.center[1], dz = pz[g] - S.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double R = 0.0;
    for (int p = 0; p < S.nprim; ++p) {
      const double ar2 = ex[S.prim + p] * r2;
      if (ar2 > 60.0) continue;
      R += cf[S.prim + p] * exp(-ar2);
    }
    R *= S.fac;
    const int l = S.l;
    double cv[kSnkMaxCart];
    int m = 0;
    for (int ii = l; ii >= 0; --ii)
      for (int jj = l - ii; jj >= 0; --jj, ++m) {
        const int kk = l - ii - jj;
        double pval = 1.0;
        for (int q = 0; q < ii; ++q) pval *= dx;
        for (int q = 0; q < jj; ++q) pval *= dy;
        for (int q = 0; q < kk; ++q) pval *= dz;
        cv[m] = pval * R;
      }
    const int nc = (l + 1) * (l + 2) / 2, nsp = cart ? nc : 2 * l + 1;
    for (int j = 0; j < nsp; ++j) {
      const double* col = c2s + static_cast<i64>(sph[s] + j) * nc_all + S.cart;
      double v = 0.0;
      for (int q = 0; q < nc; ++q) v += col[q] * cv[q];
      phi[static_cast<i64>(acol[k] + j) * n + g] = v;
    }
  });
}

const double* GtoSnK::ao(int c, double* scratch) {
  if (!phi_tried_) {
    phi_tried_ = true;
    const char* off = std::getenv("LOUPDFT_COSX_AOCACHE");
    if (!(off && std::string(off) == "0")) {
      i64 total = 0;
      phi_off_.resize(chunks_.size());
      for (std::size_t k = 0; k < chunks_.size(); ++k) {
        phi_off_[k] = total;
        total += static_cast<i64>(chunks_[k].n) * chunks_[k].na;
      }
      std::size_t free_b = 0, total_b = 0;
      if (total > 0 && gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
        const double room = static_cast<double>(free_b) - std::max(static_cast<double>(1ULL << 30), 0.1 * total_b);
        if (8.0 * total <= room &&
            gpuMalloc(reinterpret_cast<void**>(&phi_cache_), static_cast<std::size_t>(8 * total)) == gpuSuccess) {
          phi_ok_.assign(chunks_.size(), 0);
        } else {
          phi_cache_ = nullptr;
          (void)gpuGetLastError();
        }
      }
    }
  }
  if (!phi_cache_) {
    eval_ao(c, scratch);
    return scratch;
  }
  double* p = phi_cache_ + phi_off_[c];
  if (!phi_ok_[c]) {
    eval_ao(c, p);
    phi_ok_[c] = 1;
  }
  return p;
}

const float* GtoSnK::ao_f32(int c, double* phi_scr_d, float* scratch_f) {
  if (!phi_f32_tried_) {
    phi_f32_tried_ = true;
    const char* off = std::getenv("LOUPDFT_COSX_AOCACHE");
    if (!(off && std::string(off) == "0")) {
      i64 total = 0;
      if (phi_off_.empty()) {
        phi_off_.resize(chunks_.size());
        for (std::size_t k = 0; k < chunks_.size(); ++k) {
          phi_off_[k] = total;
          total += static_cast<i64>(chunks_[k].n) * chunks_[k].na;
        }
      } else if (!chunks_.empty()) {
        total = phi_off_.back() + static_cast<i64>(chunks_.back().n) * chunks_.back().na;
      }
      std::size_t free_b = 0, total_b = 0;
      if (total > 0 && gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
        const double room = static_cast<double>(free_b) - std::max(static_cast<double>(1ULL << 30), 0.1 * total_b);
        if (4.0 * total <= room &&
            gpuMalloc(reinterpret_cast<void**>(&phi_cache_f32_), static_cast<std::size_t>(4 * total)) == gpuSuccess) {
          phi_f32_ok_.assign(chunks_.size(), 0);
        } else {
          phi_cache_f32_ = nullptr;
          (void)gpuGetLastError();
        }
      }
    }
  }
  const i64 cnt = static_cast<i64>(chunks_[c].n) * chunks_[c].na;
  if (!phi_cache_f32_) {
    cast_d2f(dev_, cnt, ao(c, phi_scr_d), scratch_f);
    return scratch_f;
  }
  float* p = phi_cache_f32_ + phi_off_[c];
  if (!phi_f32_ok_[c]) {
    cast_d2f(dev_, cnt, ao(c, phi_scr_d), p);
    phi_f32_ok_[c] = 1;
  }
  return p;
}

void GtoSnK::gather_rows(int c, const double* x, int ncol, double* xsub) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  parallel_for(dev_, static_cast<i64>(na) * ncol, [=] __device__(i64 i) {
    const i64 r = i % na, q = i / na;
    xsub[i] = x[ao[r] + nao * q];
  });
}

void GtoSnK::scatter_add_half(int c, const double* sub, int nset, double* khalf) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  const i64 cols = static_cast<i64>(ncart_) * nset;
  parallel_for(dev_, static_cast<i64>(na) * cols, [=] __device__(i64 i) {
    const i64 r = i % na, col = i / na;
    khalf[ao[r] + nao * col] += sub[i];
  });
}

void GtoSnK::scatter_add_half_f32(int c, const float* sub, int nset, double* khalf) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  const i64 cols = static_cast<i64>(ncart_) * nset;
  parallel_for(dev_, static_cast<i64>(na) * cols, [=] __device__(i64 i) {
    const i64 r = i % na, col = i / na;
    khalf[ao[r] + nao * col] += static_cast<double>(sub[i]);
  });
}

void GtoSnK::scatter_add_sym(int c, const double* sub, double* acc) {
  const int na = chunks_[c].na;
  const int* ao = act_ao_ + chunks_[c].a0;
  const i64 nao = nao_;
  parallel_for(dev_, static_cast<i64>(na) * na, [=] __device__(i64 i) {
    const i64 r = i % na, col = i / na;
    acc[ao[r] + nao * ao[col]] += sub[i];
  });
}

std::vector<double> GtoSnK::numerical_overlap() {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const i64 nn = static_cast<i64>(nao_) * nao_;
  double* s_dev = ar.alloc<double>(nn);
  dev_.zero(s_dev, nn * sizeof(double));
  double* phi_scr = ar.alloc<double>(std::max<i64>(1, static_cast<i64>(block_) * nact_max_));
  double* wphi = ar.alloc<double>(std::max<i64>(1, static_cast<i64>(block_) * nact_max_));
  double* sub = ar.alloc<double>(std::max<i64>(1, static_cast<i64>(nact_max_) * nact_max_));
  double* csums = ar.alloc<double>(std::max(1, nact_max_));
  std::vector<double> h_csums(std::max(1, nact_max_));

  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const int n = chunks_[c].n, na = chunks_[c].na;
    if (na == 0) continue;
    const double* phi = ao(c, phi_scr);
    dev_.copy(wphi, phi, static_cast<i64>(n) * na * sizeof(double));
    scale_by_weight_d(dev_, n, na, pw_ + chunks_[c].p0, wphi);
    gemm_f64(dev_, 'T', 'N', na, na, n, 1.0, phi, n, wphi, n, 0.0, sub, na);
    scatter_add_sym(c, sub, s_dev);

    // Precompute exact max_mu sum_g |w_g phi_mu(g)| for rigorous chunk-level pair screening
    compute_sum_wphi(dev_, n, na, phi, pw_ + chunks_[c].p0, csums);
    dev_.download(h_csums.data(), csums, na * sizeof(double));
    double mx = 0.0;
    for (int a = 0; a < na; ++a) mx = std::max(mx, h_csums[a]);
    chunks_[c].sum_wphi_max = mx;
  }

  std::vector<double> out(nn);
  dev_.download(out.data(), s_dev, nn * sizeof(double));
  return out;
}

void GtoSnK::set_q(const std::vector<double>& q) {
  const i64 nn = static_cast<i64>(nao_) * nao_;
  LDFT_REQUIRE(static_cast<i64>(q.size()) == nn, "GtoSnK::set_q size mismatch");
  dev_.upload(q_, q.data(), nn * sizeof(double));
  has_q_ = true;
}

void GtoSnK::set_right(const double* y, int ncol) {
  if (ncol > right_cap_) {
    if (ycart_cache_) (void)gpuFree(ycart_cache_);
    ycart_cache_ = nullptr;
    LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&ycart_cache_),
                        static_cast<std::size_t>(ncart_ + nao_) * ncol * sizeof(double)));
    right_cap_ = ncol;
  }
  right_cols_ = ncol;
  dev_.copy(ycart_cache_ + static_cast<i64>(ncart_) * ncol, y, static_cast<i64>(nao_) * ncol * sizeof(double));
  gemm_f64(dev_, 'N', 'N', ncart_, ncol, nao_, 1.0, c2s_, ncart_, y, nao_, 0.0, ycart_cache_, ncart_);
}

template <class Real>
void GtoSnK::run_chunks(const double* x, int nset, const double* ycart, int ncol, double* khalf,
                         const double* reverse_y, double sign) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);

  const i64 n_phi_max = std::max<i64>(1, static_cast<i64>(block_) * nact_max_);
  const i64 n_xsub_max = std::max<i64>(1, static_cast<i64>(nact_max_) * ncol * nset);
  const i64 n_psi_max = std::max<i64>(1, static_cast<i64>(block_) * ncol * nset);
  const i64 n_fg_max = std::max<i64>(1, static_cast<i64>(block_) * ncart_ * nset);
  const i64 n_ksub_max = std::max<i64>(1, static_cast<i64>(nact_max_) * ncart_ * nset);

  // Base FP32 screening threshold can be slightly looser (1e-9 vs 1e-11) unless overridden
  const double base_thr = (sizeof(Real) == 4 && thr_ < 1e-9) ? 1e-9 : thr_;
  const bool hyb_on = (sizeof(Real) == 8) && (hybrid_thr_ > base_thr);

  double* phi_scr = phi_cache_ ? nullptr : ar.alloc<double>(n_phi_max);
  double* xsub_d = ar.alloc<double>(n_xsub_max);
  Real* f_buf = ar.alloc<Real>(n_fg_max);
  Real* g_buf = ar.alloc<Real>(n_fg_max);
  Real* fmax_buf = ar.alloc<Real>(std::max(1, nshell_));

  // Precision-specific / hybrid scratch
  Real* ycart_r = nullptr;
  Real* phi_r = nullptr;
  Real* xsub_r = nullptr;
  Real* psi_r = ar.alloc<Real>(n_psi_max);
  Real* ksub_r = ar.alloc<Real>(n_ksub_max);
  float* f_f32 = nullptr;
  float* g_f32 = nullptr;
  float* fmax_f32 = nullptr;
  if constexpr (sizeof(Real) == 4) {
    ycart_r = ar.alloc<Real>(std::max<i64>(1, static_cast<i64>(ncart_) * ncol));
    cast_d2f(dev_, static_cast<i64>(ncart_) * ncol, ycart, ycart_r);
    phi_r = phi_cache_f32_ ? nullptr : ar.alloc<Real>(n_phi_max);
    xsub_r = ar.alloc<Real>(n_xsub_max);
  } else if (hyb_on) {
    f_f32 = ar.alloc<float>(n_fg_max);
    g_f32 = ar.alloc<float>(n_fg_max);
    fmax_f32 = ar.alloc<float>(std::max(1, nshell_));
  }

  // The reverse product needs X_cart for each perturbation and one common Phi Y.
  // Reuse the forward gather/Psi scratch; the expensive A_cart contraction runs only once.
  Real* xcart = nullptr;
  const i64 stride = static_cast<i64>(ncart_) * ncol;
  if (reverse_y) {
    xcart = ar.alloc<Real>(stride * nset);
    ArenaScope scx(ar);
    double* xc;
    if constexpr (sizeof(Real) == 8) xc = xcart;
    else xc = ar.alloc<double>(stride * nset);
    gemm_f64(dev_, 'N', 'N', ncart_, ncol * nset, nao_, 1.0, c2s_, ncart_, x, nao_, 0.0, xc, ncart_);
    if constexpr (sizeof(Real) == 4) cast_d2f(dev_, stride * nset, xc, xcart);
  }

  const SnkShellPairT<Real>* d_pairs = nullptr;
  const SnkPrimPairT<Real>* d_prims = nullptr;
  const Real* d_rys = nullptr;
  const Real *d_px = nullptr, *d_py = nullptr, *d_pz = nullptr, *d_pw = nullptr;
  if constexpr (sizeof(Real) == 8) {
    d_pairs = pairs64_;
    d_prims = prims64_;
    d_rys = rys64_fast_;
    d_px = px_;
    d_py = py_;
    d_pz = pz_;
    d_pw = pw_;
  } else {
    d_pairs = pairs32_;
    d_prims = prims32_;
    d_rys = rys32_;
    d_px = pxf_;
    d_py = pyf_;
    d_pz = pzf_;
    d_pw = pwf_;
  }

  for (int c = 0; c < static_cast<int>(chunks_.size()); ++c) {
    const Chunk& ch = chunks_[c];
    const int n = ch.n, na = ch.na;
    if (na == 0 || ch.sum_wphi_max <= 0.0) continue;

    const double* phi_d = nullptr;
    const float* phi_f = nullptr;
    gather_rows(c, x, ncol * nset, xsub_d);

    // 1. Psi = Phi_c * X_sub (n x (ncol * nset)), then F_cart[s] = Psi[s] * Y_cart^T (n x ncart)
    if constexpr (sizeof(Real) == 8) {
      phi_d = ao(c, phi_scr);
      gemm_f64(dev_, 'N', 'N', n, ncol * nset, na, 1.0, phi_d, n, xsub_d, na, 0.0, psi_r, n);
      for (int s = 0; s < nset; ++s) {
        gemm_f64(dev_, 'N', 'T', n, ncart_, ncol, 1.0, psi_r + static_cast<i64>(s) * n * ncol, n, ycart, ncart_, 0.0,
                 f_buf + static_cast<i64>(s) * n * ncart_, n);
      }
    } else {
      phi_f = ao_f32(c, phi_scr, phi_r);
      cast_d2f(dev_, static_cast<i64>(na) * ncol * nset, xsub_d, xsub_r);
      gemm_batched(dev_, 'N', 'N', n, ncol * nset, na, 1.0f, phi_f, n, 0, xsub_r, na, 0, 0.0f, psi_r, n, 0, 1);
      gemm_batched(dev_, 'N', 'T', n, ncart_, ncol, 1.0f, psi_r, n, static_cast<i64>(n) * ncol, ycart_r, ncart_, 0,
                   0.0f, f_buf, n, static_cast<i64>(n) * ncart_, nset);
    }

    if (reverse_y) {
      gather_rows(c, reverse_y, ncol, xsub_d);
      if constexpr (sizeof(Real) == 8) {
        gemm_f64(dev_, 'N', 'N', n, ncol, na, 1.0, phi_d, n, xsub_d, na, 0.0, psi_r, n);
        for (int s = 0; s < nset; ++s)
          gemm_f64(dev_, 'N', 'T', n, ncart_, ncol, sign, psi_r, n, xcart + s * stride, ncart_, 1.0,
                   f_buf + static_cast<i64>(s) * n * ncart_, n);
      } else {
        cast_d2f(dev_, static_cast<i64>(na) * ncol, xsub_d, xsub_r);
        gemm_batched(dev_, 'N', 'N', n, ncol, na, 1.0f, phi_f, n, 0, xsub_r, na, 0, 0.0f, psi_r, n, 0, 1);
        gemm_batched(dev_, 'N', 'T', n, ncart_, ncol, static_cast<float>(sign), psi_r, n, 0, xcart, ncart_, stride, 1.0f,
                     f_buf, n, static_cast<i64>(n) * ncart_, nset);
      }
    }

    // 2. Per-shell max |F_cart| for chunk-level pair screening
    f_shell_max_kernel<Real><<<nshell_, 128, 0, dev_.stream()>>>(shell_cart_, shell_ncart_, n, ncart_, nset, f_buf,
                                                                 fmax_buf);
    LDFT_CUDA(gpuGetLastError());
    if constexpr (sizeof(Real) == 8) {
      if (hyb_on) {
        cast_d2f(dev_, static_cast<i64>(n) * ncart_ * nset, f_buf, f_f32);
        cast_d2f(dev_, nshell_, fmax_buf, fmax_f32);
      }
    }

    // 3. Nuclear-attraction integrals + on-the-fly contraction: G_cart = A_cart F_cart
    dev_.zero(g_buf, static_cast<i64>(n) * ncart_ * nset * sizeof(Real));
    const double inv_swp = 1.0 / std::max(ch.sum_wphi_max, 1e-30);
    const Real chunk_thr = static_cast<Real>(base_thr * inv_swp);
    const Real lo0 = static_cast<Real>(ch.lo[0]), lo1 = static_cast<Real>(ch.lo[1]), lo2 = static_cast<Real>(ch.lo[2]);
    const Real hi0 = static_cast<Real>(ch.hi[0]), hi1 = static_cast<Real>(ch.hi[1]), hi2 = static_cast<Real>(ch.hi[2]);
    const Real *cpx = d_px + ch.p0, *cpy = d_py + ch.p0, *cpz = d_pz + ch.p0;
    const SnkBoxF box_f{{static_cast<float>(ch.lo[0]), static_cast<float>(ch.lo[1]), static_cast<float>(ch.lo[2])},
                        {static_cast<float>(ch.hi[0]), static_cast<float>(ch.hi[1]), static_cast<float>(ch.hi[2])}};
    const float lo_thr_f = static_cast<float>(base_thr * inv_swp);
    const float hyb_thr_f = hyb_on ? static_cast<float>(hybrid_thr_ * inv_swp) : 0.0f;

    const double omega2_d = omega_ * omega_;
    auto dispatch = [&](auto* ptr_marker, const auto* p_pairs, const auto* p_prims, const auto* p_rys,
                        const auto* gx, const auto* gy, const auto* gz, const auto* p_f, auto* p_g,
                        const auto* p_fmax, auto xlo0, auto xlo1, auto xlo2, auto xhi0, auto xhi1, auto xhi2,
                        auto xthr) {
      using T = std::remove_pointer_t<decltype(ptr_marker)>;
      const T omega2_t = static_cast<T>(omega2_d);
      if (nset == 1) {
        launch_fast_classes<T, 1>(dev_, groups_, class_g0_, class_ng_, p_pairs, p_prims, p_rys, gx, gy, gz, n, ncart_,
                                  p_f, p_g, p_fmax, xlo0, xlo1, xlo2, xhi0, xhi1, xhi2, xthr, fmax_f32, box_f,
                                  lo_thr_f, hyb_thr_f, omega2_t);
      } else if (nset == 3) {
        launch_fast_classes<T, 3>(dev_, groups_, class_g0_, class_ng_, p_pairs, p_prims, p_rys, gx, gy, gz, n, ncart_,
                                  p_f, p_g, p_fmax, xlo0, xlo1, xlo2, xhi0, xhi1, xhi2, xthr, fmax_f32, box_f,
                                  lo_thr_f, hyb_thr_f, omega2_t);
      } else {
        const i64 ss = static_cast<i64>(n) * ncart_;
        for (int s = 0; s < nset; ++s) {
          launch_fast_classes<T, 1>(dev_, groups_, class_g0_, class_ng_, p_pairs, p_prims, p_rys, gx, gy, gz, n,
                                    ncart_, p_f + s * ss, p_g + s * ss, p_fmax, xlo0, xlo1, xlo2, xhi0, xhi1, xhi2,
                                    xthr, fmax_f32, box_f, lo_thr_f, hyb_thr_f, omega2_t);
        }
      }
    };

    dispatch(static_cast<Real*>(nullptr), d_pairs, d_prims, d_rys, cpx, cpy, cpz, f_buf, g_buf, fmax_buf, lo0, lo1,
             lo2, hi0, hi1, hi2, chunk_thr);

    if constexpr (sizeof(Real) == 8) {
      if (hyb_on) {
        dev_.zero(g_f32, static_cast<i64>(n) * ncart_ * nset * sizeof(float));
        dispatch(static_cast<float*>(nullptr), pairs32_, prims32_, rys32_, pxf_ + ch.p0, pyf_ + ch.p0, pzf_ + ch.p0,
                 f_f32, g_f32, fmax_f32, box_f.lo[0], box_f.lo[1], box_f.lo[2], box_f.hi[0], box_f.hi[1], box_f.hi[2],
                 lo_thr_f);
        add_f32_to_f64(dev_, static_cast<i64>(n) * ncart_ * nset, g_f32, g_buf);
      }
    }

    // General fallback class for la > 3 (if any)
    const int ngen = class_ng_[kSnkFastClasses];
    if (ngen > 0) {
      const int gy = (n + 127) / 128;
      const i64 ss = static_cast<i64>(n) * ncart_;
      for (int s = 0; s < nset; ++s) {
        snk_pair_general_kernel<Real><<<dim3(ngen, gy), 128, 0, dev_.stream()>>>(
            shells_, groups_ + class_g0_[kSnkFastClasses], d_pairs, d_prims, rys64_, cpx, cpy, cpz, n, ncart_,
            f_buf + s * ss, g_buf + s * ss, fmax_buf, lo0, lo1, lo2, hi0, hi1, hi2, chunk_thr, omega2_d);
        LDFT_CUDA(gpuGetLastError());
      }
    }

    // 4. Scale G_cart by grid weights w_g and accumulate K_half += Phi_c^T (W_c G_cart)
    if constexpr (sizeof(Real) == 8) {
      scale_by_weight_d(dev_, n, ncart_ * nset, d_pw + ch.p0, g_buf);
      gemm_f64(dev_, 'T', 'N', na, ncart_ * nset, n, 1.0, phi_d, n, g_buf, n, 0.0, ksub_r, na);
      scatter_add_half(c, ksub_r, nset, khalf);
    } else {
      scale_by_weight_f(dev_, n, ncart_ * nset, d_pw + ch.p0, g_buf);
      gemm_batched(dev_, 'T', 'N', na, ncart_ * nset, n, 1.0f, phi_f, n, 0, g_buf, n, 0, 0.0f, ksub_r, na, 0, 1);
      scatter_add_half_f32(c, ksub_r, nset, khalf);
    }
  }
}

void GtoSnK::compute(const double* x, int nset, const double* ycart, int ncol, double* k_out, bool sym, bool anti,
                     const double* reverse_y) {
  PhaseTimer pt(dev_, single_ ? "snk_f32" : "snk_f64");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const i64 n_khalf = static_cast<i64>(nao_) * ncart_ * nset;
  const i64 nn = static_cast<i64>(nao_) * nao_;
  double* khalf = ar.alloc<double>(n_khalf);
  dev_.zero(khalf, n_khalf * sizeof(double));

  if (single_) {
    run_chunks<float>(x, nset, ycart, ncol, khalf, reverse_y, anti ? -1.0 : 1.0);
  } else {
    run_chunks<double>(x, nset, ycart, ncol, khalf, reverse_y, anti ? -1.0 : 1.0);
  }
  pt.mark("chunks");

  // Transform right axis Cartesian -> Spherical, apply overlap-fitting Q = S S_num^-1 on left, symmetrise/antisymmetrise
  double* kraw = ar.alloc<double>(nn);
  double* mq = has_q_ ? ar.alloc<double>(nn) : nullptr;
  for (int s = 0; s < nset; ++s) {
    const double* kh = khalf + static_cast<i64>(s) * nao_ * ncart_;
    gemm_f64(dev_, 'N', 'N', nao_, nao_, ncart_, 1.0, kh, nao_, c2s_, ncart_, 0.0, kraw, nao_);
    const double* mat = kraw;
    if (has_q_) {
      gemm_f64(dev_, 'N', 'N', nao_, nao_, nao_, 1.0, q_, nao_, kraw, nao_, 0.0, mq, nao_);
      mat = mq;
    }
    sym_finish(dev_, nao_, mat, k_out + s * nn, sym, anti);
  }
  pt.mark("finish");
}

void GtoSnK::exchange(const double* x, const double* y, int ncol, double* k, bool update) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  double* ycart = ar.alloc<double>(std::max<i64>(1, static_cast<i64>(ncart_) * ncol));
  gemm_f64(dev_, 'N', 'N', ncart_, ncol, nao_, 1.0, c2s_, ncart_, y, nao_, 0.0, ycart, ncart_);
  compute(x, 1, ycart, ncol, k, update || x == y, false, update ? y : nullptr);
}

void GtoSnK::exchange_right(const double* x, int nset, double* k, bool anti) {
  LDFT_REQUIRE(ycart_cache_ && right_cols_ > 0, "GtoSnK::exchange_right: set_right not called");
  compute(x, nset, ycart_cache_, right_cols_, k, false, anti,
          anti ? ycart_cache_ + static_cast<i64>(ncart_) * right_cols_ : nullptr);
}

void eval_ao_on_points(Device& dev, const GtoDf& df, const std::vector<double>& points, double* d_x_ao,
                       bool weight_quarter_root) {
  LDFT_REQUIRE(points.size() % 4 == 0, "eval_ao_on_points: points length must be a multiple of 4 (x, y, z, w)");
  const int npts = static_cast<int>(points.size() / 4);
  const GtoDf::DevBasis& orb = df.orbital_basis();
  const int nao = orb.nsph, nshell = orb.nshell, ncart = orb.ncart;
  if (npts <= 0 || nao <= 0 || nshell <= 0) return;
  LDFT_REQUIRE(d_x_ao != nullptr, "eval_ao_on_points: null output buffer");

  // Compute each shell's starting spherical (or Cartesian) AO index from orb.shells on host.
  std::vector<Shell> h_shells(nshell);
  dev.download(h_shells.data(), orb.shells, static_cast<std::size_t>(nshell) * sizeof(Shell));
  const bool cart = (ncart == nao);
  std::vector<int> h_sph(nshell);
  int off = 0;
  for (int s = 0; s < nshell; ++s) {
    LDFT_REQUIRE(h_shells[s].l >= 0 && ncart_of(h_shells[s].l) <= kSnkMaxCart,
                 "eval_ao_on_points: orbital angular momentum l=" << h_shells[s].l << " outside [0, 6]");
    h_sph[s] = off;
    off += cart ? ncart_of(h_shells[s].l) : (2 * h_shells[s].l + 1);
  }
  LDFT_REQUIRE(off == nao, "eval_ao_on_points: shell AO count " << off << " != nao " << nao);

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  int* d_sph = ar.alloc<int>(nshell);
  dev.upload(d_sph, h_sph.data(), static_cast<std::size_t>(nshell) * sizeof(int));
  double* d_pts = ar.alloc<double>(static_cast<i64>(npts) * 4);
  dev.upload(d_pts, points.data(), static_cast<std::size_t>(npts) * 4 * sizeof(double));

  const Shell* sh = orb.shells;
  const double* ex = orb.exps;
  const double* cf = orb.coefs;
  const int* sph_off = orb.sph_off;
  const int* sph_row = orb.sph_row;
  const double* sph_val = orb.sph_val;
  const i64 n_ao = nao;
  const bool w_qroot = weight_quarter_root;

  // Map consecutive threads across grid points g for the same shell s: zero warp divergence on (l, nprim)
  // and coalesced reads from d_pts. Evaluates X_{alpha, g} = (w_g^{1/4} or 1) * chi_alpha(r_g) col-major.
  parallel_for(dev, static_cast<i64>(npts) * nshell, [=] __device__(i64 idx) {
    const int g = static_cast<int>(idx % npts);
    const int s = static_cast<int>(idx / npts);
    const Shell S = sh[s];
    const int l = S.l;
    const int nc = (l + 1) * (l + 2) / 2;
    const int nsp = cart ? nc : (2 * l + 1);
    const int ao0 = d_sph[s];
    const double pw = d_pts[4LL * g + 3];
    const double wt = w_qroot ? (pw > 0.0 ? sqrt(sqrt(pw)) : 0.0) : 1.0;
    if (wt == 0.0) {
      for (int j = 0; j < nsp; ++j) d_x_ao[(ao0 + j) + n_ao * g] = 0.0;
      return;
    }
    const double dx = d_pts[4LL * g + 0] - S.center[0];
    const double dy = d_pts[4LL * g + 1] - S.center[1];
    const double dz = d_pts[4LL * g + 2] - S.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double R = 0.0;
    for (int p = 0; p < S.nprim; ++p) {
      const double ar2 = ex[S.prim + p] * r2;
      if (ar2 > 80.0) continue;
      R += cf[S.prim + p] * exp(-ar2);
    }
    R *= S.fac * wt;
    if (R == 0.0) {
      for (int j = 0; j < nsp; ++j) d_x_ao[(ao0 + j) + n_ao * g] = 0.0;
      return;
    }
    double xp[7], yp[7], zp[7];
    xp[0] = 1.0;
    yp[0] = 1.0;
    zp[0] = 1.0;
    for (int q = 1; q <= l; ++q) {
      xp[q] = xp[q - 1] * dx;
      yp[q] = yp[q - 1] * dy;
      zp[q] = zp[q - 1] * dz;
    }
    double cv[kSnkMaxCart];
    int m = 0;
    for (int ii = l; ii >= 0; --ii)
      for (int jj = l - ii; jj >= 0; --jj, ++m) {
        const int kk = l - ii - jj;
        cv[m] = xp[ii] * yp[jj] * zp[kk] * R;
      }
    for (int j = 0; j < nsp; ++j) {
      const int ao = ao0 + j;
      double v = 0.0;
      for (int k = sph_off[ao], end = sph_off[ao + 1]; k < end; ++k) v += sph_val[k] * cv[sph_row[k] - S.cart];
      d_x_ao[ao + n_ao * g] = v;
    }
  });
}

}  // namespace ldft::gto
