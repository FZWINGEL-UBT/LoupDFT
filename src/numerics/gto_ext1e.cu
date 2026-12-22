// Layer 1 (numerics): unified GPU one-electron external-potential engine (gto_ext1e.hpp).
//
// References:
//   - Rys, Dupuis, King, J. Chem. Phys. 65, 111 (1976).
//   - Gill & Adamson, Chem. Phys. Lett. 261, 105 (1996); Ahlrichs, PCCP 8, 3072 (2006).
//   - York & Karplus, J. Phys. Chem. A 103, 11060 (1999).
//   - Laio, VandeVondele, Rothlisberger, J. Chem. Phys. 116, 6941 (2002).
//   - Helgaker, Jorgensen, Olsen, Molecular Electronic-Structure Theory (Wiley, 2000), Ch. 9.
#include "numerics/gto_ext1e.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <type_traits>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/gto_rys.cuh"
#include "numerics/gto_rys.hpp"

namespace ldft::gto {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kPairScreenCut = 1e-16;
constexpr int kMaxCart1 = (kExtMaxL + 1) * (kExtMaxL + 2) / 2;  // 28 for l = 6
constexpr int kMaxPairEl = kMaxCart1 * kMaxCart1;               // 784 for (i, i)
constexpr int kMaxE = 2 * kExtMaxL + 1;                         // 13 (with +1 raise for GIAO/grad)
constexpr int kMaxI = (kExtMaxL + 1) * (kExtMaxL + 2);          // 56 (a <= 6, b <= 7)

LDFT_HD inline int ncart(int l) { return (l + 1) * (l + 2) / 2; }

// Exponents (i, j, k) of Cartesian component m of shell l (PySCF / libcint order: i descending, then j).
LDFT_HD inline void cart_powers(int l, int m, int& i, int& j, int& k) {
  int ii = l;
  while (m > l - ii) {
    m -= l - ii + 1;
    --ii;
  }
  i = ii;
  j = l - ii - m;
  k = m;
}

// 1-D Rys vertical recurrence for G(e, 0), G(e, 1) = d/dC G(e, 0), and optionally G(e, 2) = d^2/dC^2 G(e, 0),
// followed by horizontal transfer to I(a, b, f) = sum_k binom(b, k) (A - B)^(b - k) G(a + k, f).
// Derived from differentiating exp(-s^2 (x - C)^2) under the Rys Gaussian transform u = s^2 / (p + s^2) = theta x_r:
//   G(e + 1, 0) = C00 G(e, 0) + e B10 G(e - 1, 0),
//   G(e, 1)     = 2 p u (P - C) G(e, 0) + e u G(e - 1, 0),
//   G(e, 2)     = -2 p u G(e, 0) + 2 p u (P - C) G(e, 1) + e u G(e - 1, 1).
template <int kMaxF>
__device__ __forceinline__ void eval_axis_1d(int la, int lbt, double c00, double b10, double ab, double p, double u,
                                             double pc, double g0, double* I0, double* I1, double* I2) {
  const int E = la + lbt;
  double G0[kMaxE + 1];
  double G1[kMaxF >= 1 ? (kMaxE + 1) : 1];
  double G2[kMaxF >= 2 ? (kMaxE + 1) : 1];

  G0[0] = g0;
  if (E >= 1) G0[1] = c00 * G0[0];
  for (int e = 1; e < E; ++e) G0[e + 1] = c00 * G0[e] + static_cast<double>(e) * b10 * G0[e - 1];

  const double pu2 = 2.0 * p * u;
  const double pu2_pc = pu2 * pc;
  if constexpr (kMaxF >= 1) {
    G1[0] = pu2_pc * G0[0];
    for (int e = 1; e <= E; ++e) G1[e] = pu2_pc * G0[e] + static_cast<double>(e) * u * G0[e - 1];
  }
  if constexpr (kMaxF >= 2) {
    G2[0] = -pu2 * G0[0] + pu2_pc * G1[0];
    for (int e = 1; e <= E; ++e)
      G2[e] = -pu2 * G0[e] + pu2_pc * G1[e] + static_cast<double>(e) * u * G1[e - 1];
  }

  // Head-Gordon-Pople horizontal transfer to b: H(a, b + 1) = H(a + 1, b) + ab * H(a, b)
  const int sb = lbt + 1;
  for (int a = 0; a <= la; ++a) I0[a * sb] = G0[a];
  for (int b = 1; b <= lbt; ++b) {
    for (int a = 0; a <= E - b; ++a) G0[a] = G0[a + 1] + ab * G0[a];
    for (int a = 0; a <= la; ++a) I0[a * sb + b] = G0[a];
  }
  if constexpr (kMaxF >= 1) {
    for (int a = 0; a <= la; ++a) I1[a * sb] = G1[a];
    for (int b = 1; b <= lbt; ++b) {
      for (int a = 0; a <= E - b; ++a) G1[a] = G1[a + 1] + ab * G1[a];
      for (int a = 0; a <= la; ++a) I1[a * sb + b] = G1[a];
    }
  }
  if constexpr (kMaxF >= 2) {
    for (int a = 0; a <= la; ++a) I2[a * sb] = G2[a];
    for (int b = 1; b <= lbt; ++b) {
      for (int a = 0; a <= E - b; ++a) G2[a] = G2[a + 1] + ab * G2[a];
      for (int a = 0; a <= la; ++a) I2[a * sb + b] = G2[a];
    }
  }
}

// Helper: GEMM wrapper (batch = 1, column-major).
inline void dgemm1(const Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                   const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_batched(dev, ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

// Convert symmetric spherical DM (nsph x nsph) -> symmetric Cartesian DM (ncart x ncart): D_cart = C D_sph C^T.
void sph_to_cart_mat(Device& dev, const ExtBasis& orb, const double* d_sph, double* d_cart) {
  ArenaScope sc(dev.arena());
  const int nc = orb.ncart, ns = orb.nsph;
  double* tmp = dev.arena().alloc<double>(static_cast<i64>(nc) * ns);
  dgemm1(dev, 'N', 'N', nc, ns, ns, 1.0, orb.c2s, nc, d_sph, ns, 0.0, tmp, nc);
  dgemm1(dev, 'N', 'T', nc, nc, ns, 1.0, tmp, nc, orb.c2s, nc, 0.0, d_cart, nc);
}

// Convert C row-major Cartesian matrix X_cart (ncart x ncart) -> C row-major spherical X_sph (nsph x nsph).
// Because X_cart stored row-major is X_cart^T column-major, C^T X_cart^T C column-major equals C^T X_cart C row-major.
void cart_to_sph_mat_rm(Device& dev, const ExtBasis& orb, const double* x_cart_rm, double* x_sph_rm) {
  ArenaScope sc(dev.arena());
  const int nc = orb.ncart, ns = orb.nsph;
  double* tmp = dev.arena().alloc<double>(static_cast<i64>(nc) * ns);
  dgemm1(dev, 'N', 'N', nc, ns, nc, 1.0, x_cart_rm, nc, orb.c2s, nc, 0.0, tmp, nc);
  dgemm1(dev, 'T', 'N', ns, ns, nc, 1.0, orb.c2s, nc, tmp, nc, 0.0, x_sph_rm, ns);
}

// 1-D closed-form Gaussian overlap integral I(a, b) = sqrt(q/pi) int (x - A)^a (x - B)^b exp(-q (x - Q)^2) dx
__device__ __forceinline__ void eval_gauss_1d(int la, int lbt, double qa_diff, double ab, double inv_2q, double* I) {
  const int E = la + lbt;
  double G[kMaxE + 1];
  G[0] = 1.0;
  if (E >= 1) G[1] = qa_diff;
  for (int e = 1; e < E; ++e) G[e + 1] = qa_diff * G[e] + static_cast<double>(e) * inv_2q * G[e - 1];
  const int sb = lbt + 1;
  for (int a = 0; a <= la; ++a) I[a * sb] = G[a];
  for (int b = 1; b <= lbt; ++b) {
    for (int a = 0; a <= E - b; ++a) G[a] = G[a + 1] + ab * G[a];
    for (int a = 0; a <= la; ++a) I[a * sb + b] = G[a];
  }
}


// Pauli wall site prefactor for a primitive pair (exponent p, center P): returns false if the site is screened.
// pref = A kab exp(-p beta/q |P - C|^2) (pi/q)^{3/2}, q = p + beta; qd[ax] = Q_ax - A_ax with Q = (p P + beta C)/q.
__device__ __forceinline__ bool pauli_prefactor(double amp, double gam, double p, const double* P, const double* PC,
                                                double pc2, const double* C, const double* Acen, double kab,
                                                double& pref, double& inv_2q, double* qd) {
  const double q = p + gam;
  const double inv_q = 1.0 / q;
  const double ex = -p * gam * inv_q * pc2;
  if (ex < -45.0) return false;
  const double pi_q = kPi * inv_q;
  pref = amp * kab * exp(ex) * pi_q * sqrt(pi_q);
  inv_2q = 0.5 * inv_q;
  for (int ax = 0; ax < 3; ++ax) qd[ax] = (p * P[ax] + gam * C[ax]) * inv_q - Acen[ax];
  return true;
}

// ========================================================================================================
// 1. ext1e_vmat: V_ext[mu, nu] = -sum_a [ q_a <mu| erf(zeta_a r_a)/r_a |nu> + p_a . <mu| grad_{R_a}... |nu> ]
// ========================================================================================================

constexpr int kVmatSmallBlock = 128;

// Fast register path for pairs with la <= 2 && lb <= 2 (max na * nb = 36).
// One block of 128 threads per shell pair; each thread loops over sites s = tid, tid + 128, ...
template <bool kHasDip, bool kHasPauli>
__global__ LDFT_HIP_BOUNDS(kVmatSmallBlock) void ext1e_vmat_small_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const int* pair_a,
    const int* pair_b, int npair, const double* coords, const double* charges, const double* dipoles,
    const double* zetas, const double* amps, const double* betas, int nsites, double* v_cart, int ncart_tot) {
  const int pid = static_cast<int>(blockIdx.x);
  if (pid >= npair) return;
  const int tid = static_cast<int>(threadIdx.x);
  const Shell A = shells[pair_a[pid]], B = shells[pair_b[pid]];
  const int la = A.l, lb = B.l;
  const int na = ncart(la), nb = ncart(lb), nel = na * nb;
  const int nr = (la + lb + (kHasDip ? 1 : 0)) / 2 + 1;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac;

  double acc[36];
  for (int e = 0; e < nel; ++e) acc[e] = 0.0;

  // Small Cartesian power lookup for la <= 2, lb <= 2
  int pa_x[6], pa_y[6], pa_z[6], pb_x[6], pb_y[6], pb_z[6];
  for (int i = 0; i < na; ++i) cart_powers(la, i, pa_x[i], pa_y[i], pa_z[i]);
  for (int j = 0; j < nb; ++j) cart_powers(lb, j, pb_x[j], pb_y[j], pb_z[j]);

  const int sb = lb + 1;
  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_];
    const double ca = coefs[A.prim + ia_];
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double be = exps[B.prim + ib_];
      const double p = al + be;
      const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double inv_p = 1.0 / p;
      const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                           (al * A.center[1] + be * B.center[1]) * inv_p,
                           (al * A.center[2] + be * B.center[2]) * inv_p};
      const double PA[3] = {P[0] - A.center[0], P[1] - A.center[1], P[2] - A.center[2]};
      const double pref0 = (2.0 * kPi * inv_p) * kab;

      for (int s = tid; s < nsites; s += kVmatSmallBlock) {
        const double qa = charges ? charges[s] : 0.0;
        const double px = kHasDip ? dipoles[3 * s + 0] : 0.0;
        const double py = kHasDip ? dipoles[3 * s + 1] : 0.0;
        const double pz = kHasDip ? dipoles[3 * s + 2] : 0.0;
        const bool has_el = !(qa == 0.0 && (!kHasDip || (px == 0.0 && py == 0.0 && pz == 0.0)));
        const double amp = kHasPauli ? amps[s] : 0.0;
        if (!has_el && amp == 0.0) continue;

        const double PC[3] = {P[0] - coords[3 * s + 0], P[1] - coords[3 * s + 1], P[2] - coords[3 * s + 2]};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        if constexpr (kHasPauli) {
          double ppref, inv_2q, qd[3];
          if (amp != 0.0 && pauli_prefactor(amp, betas[s], p, P, PC, pc2, coords + 3 * s, A.center, kab, ppref,
                                            inv_2q, qd)) {
            double G[3][9];
            for (int ax = 0; ax < 3; ++ax) eval_gauss_1d(la, lb, qd[ax], AB[ax], inv_2q, G[ax]);
            int el = 0;
            for (int ia = 0; ia < na; ++ia) {
              const int ix0 = pa_x[ia] * sb, iy0 = pa_y[ia] * sb, iz0 = pa_z[ia] * sb;
              for (int ib = 0; ib < nb; ++ib, ++el)
                acc[el] += ppref * G[0][ix0 + pb_x[ib]] * G[1][iy0 + pb_y[ib]] * G[2][iz0 + pb_z[ib]];
            }
          }
        }
        if (!has_el) continue;
        const double zeta = zetas ? zetas[s] : 0.0;
        double theta = 1.0, pref = pref0;
        if (zeta > 0.0) {
          const double z2 = zeta * zeta;
          theta = z2 / (p + z2);
          pref = pref0 * sqrt(theta);
        }
        const double T = p * theta * pc2;

        for (int r = 0; r < nr; ++r) {
          const double xr = rys_value(rys, nr, T, r);
          const double wr = rys_value(rys, nr, T, nr + r);
          const double u = theta * xr;
          const double b10 = 0.5 * (1.0 - u) * inv_p;
          double I0[3][9], I1[3][9];
          for (int ax = 0; ax < 3; ++ax) {
            const double c00 = PA[ax] - u * PC[ax];
            eval_axis_1d<kHasDip ? 1 : 0>(la, lb, c00, b10, AB[ax], p, u, PC[ax], ax == 0 ? wr * pref : 1.0,
                                          I0[ax], I1[ax], nullptr);
          }
          int el = 0;
          for (int ia = 0; ia < na; ++ia) {
            const int ix0 = pa_x[ia] * sb, iy0 = pa_y[ia] * sb, iz0 = pa_z[ia] * sb;
            for (int ib = 0; ib < nb; ++ib, ++el) {
              const int ox = ix0 + pb_x[ib], oy = iy0 + pb_y[ib], oz = iz0 + pb_z[ib];
              const double v0x = I0[0][ox], v0y = I0[1][oy], v0z = I0[2][oz];
              double val = qa * v0x * v0y * v0z;
              if constexpr (kHasDip) {
                val += px * I1[0][ox] * v0y * v0z + py * v0x * I1[1][oy] * v0z + pz * v0x * v0y * I1[2][oz];
              }
              acc[el] -= val;
            }
          }
        }
      }
    }
  }

  // Block reduction over 128 threads into shared memory (no atomics)
  __shared__ double sh[kVmatSmallBlock];
  const bool mirror = (pair_a[pid] != pair_b[pid]);
  for (int el = 0; el < nel; ++el) {
    sh[tid] = acc[el];
    __syncthreads();
    for (int stride = kVmatSmallBlock / 2; stride > 0; stride >>= 1) {
      if (tid < stride) sh[tid] += sh[tid + stride];
      __syncthreads();
    }
    if (tid == 0) {
      const int ia = el / nb, ib = el % nb;
      const i64 fa = A.cart + ia, fb = B.cart + ib;
      v_cart[fa * ncart_tot + fb] = sh[0];
      if (mirror) v_cart[fb * ncart_tot + fa] = sh[0];
    }
    __syncthreads();
  }
}

// General fallback for arbitrary l <= 6 (up to i-i, nel <= 784).
// 4 warps (128 threads) per block, 1 block per shell pair; each warp processes sites s = wib, wib + 4, ...
constexpr int kVmatGenWarps = 4;
template <bool kHasDip, bool kHasPauli>
__global__ LDFT_HIP_BOUNDS(32 * kVmatGenWarps) void ext1e_vmat_gen_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const int* pair_a,
    const int* pair_b, int npair, const double* coords, const double* charges, const double* dipoles,
    const double* zetas, const double* amps, const double* betas, int nsites, double* v_cart, int ncart_tot) {
  __shared__ double sh_acc[kVmatGenWarps][kMaxPairEl];
  __shared__ double sh_rw[kVmatGenWarps][2 * kRysMaxRoots];
  __shared__ double sh_i0[kVmatGenWarps][3][kMaxI];
  __shared__ double sh_i1[kVmatGenWarps][3][kHasDip ? kMaxI : 1];

  const int pid = static_cast<int>(blockIdx.x);
  if (pid >= npair) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wib = tid / 32, lane = tid % 32;
  const Shell A = shells[pair_a[pid]], B = shells[pair_b[pid]];
  const int la = A.l, lb = B.l;
  const int na = ncart(la), nb = ncart(lb), nel = na * nb;
  const int nr = (la + lb + (kHasDip ? 1 : 0)) / 2 + 1;
  const int sb = lb + 1;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac;

  for (int el = lane; el < nel; el += 32) sh_acc[wib][el] = 0.0;
  sync32();

  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_];
    const double ca = coefs[A.prim + ia_];
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double be = exps[B.prim + ib_];
      const double p = al + be;
      const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double inv_p = 1.0 / p;
      const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                           (al * A.center[1] + be * B.center[1]) * inv_p,
                           (al * A.center[2] + be * B.center[2]) * inv_p};
      const double PA[3] = {P[0] - A.center[0], P[1] - A.center[1], P[2] - A.center[2]};
      const double pref0 = (2.0 * kPi * inv_p) * kab;

      for (int s = wib; s < nsites; s += kVmatGenWarps) {
        const double qa = charges ? charges[s] : 0.0;
        const double px = kHasDip ? dipoles[3 * s + 0] : 0.0;
        const double py = kHasDip ? dipoles[3 * s + 1] : 0.0;
        const double pz = kHasDip ? dipoles[3 * s + 2] : 0.0;
        const bool has_el = !(qa == 0.0 && (!kHasDip || (px == 0.0 && py == 0.0 && pz == 0.0)));
        const double amp = kHasPauli ? amps[s] : 0.0;
        if (!has_el && amp == 0.0) continue;

        const double PC[3] = {P[0] - coords[3 * s + 0], P[1] - coords[3 * s + 1], P[2] - coords[3 * s + 2]};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        if constexpr (kHasPauli) {
          double ppref = 0.0, inv_2q = 0.0, qd[3];
          if (amp != 0.0 && pauli_prefactor(amp, betas[s], p, P, PC, pc2, coords + 3 * s, A.center, kab, ppref,
                                            inv_2q, qd)) {
            sync32();
            if (lane < 3) eval_gauss_1d(la, lb, qd[lane], AB[lane], inv_2q, sh_i0[wib][lane]);
            sync32();
            for (int el = lane; el < nel; el += 32) {
              const int ia = el / nb, ib = el % nb;
              int ax, ay, az, bx, by, bz;
              cart_powers(la, ia, ax, ay, az);
              cart_powers(lb, ib, bx, by, bz);
              const int ox = ax * sb + bx, oy = ay * sb + by, oz = az * sb + bz;
              const double ix = sh_i0[wib][0][ox], iy = sh_i0[wib][1][oy], iz = sh_i0[wib][2][oz];
              sh_acc[wib][el] += ppref * ix * iy * iz;
            }
            sync32();
          }
        }
        if (!has_el) continue;
        const double zeta = zetas ? zetas[s] : 0.0;
        double theta = 1.0, pref = pref0;
        if (zeta > 0.0) {
          const double z2 = zeta * zeta;
          theta = z2 / (p + z2);
          pref = pref0 * sqrt(theta);
        }
        const double T = p * theta * pc2;

        sync32();
        if (lane < 2 * nr) sh_rw[wib][lane] = rys_value(rys, nr, T, lane);
        sync32();

        for (int r = 0; r < nr; ++r) {
          const double u = theta * sh_rw[wib][r];
          const double wr = sh_rw[wib][nr + r];
          const double b10 = 0.5 * (1.0 - u) * inv_p;
          if (lane < 3) {
            const int ax = lane;
            const double c00 = PA[ax] - u * PC[ax];
            eval_axis_1d<kHasDip ? 1 : 0>(la, lb, c00, b10, AB[ax], p, u, PC[ax], ax == 0 ? wr * pref : 1.0,
                                          sh_i0[wib][ax], sh_i1[wib][ax], nullptr);
          }
          sync32();
          for (int el = lane; el < nel; el += 32) {
            const int ia = el / nb, ib = el % nb;
            int ax, ay, az, bx, by, bz;
            cart_powers(la, ia, ax, ay, az);
            cart_powers(lb, ib, bx, by, bz);
            const int ox = ax * sb + bx, oy = ay * sb + by, oz = az * sb + bz;
            const double v0x = sh_i0[wib][0][ox], v0y = sh_i0[wib][1][oy], v0z = sh_i0[wib][2][oz];
            double val = qa * v0x * v0y * v0z;
            if constexpr (kHasDip) {
              val += px * sh_i1[wib][0][ox] * v0y * v0z + py * v0x * sh_i1[wib][1][oy] * v0z +
                     pz * v0x * v0y * sh_i1[wib][2][oz];
            }
            sh_acc[wib][el] -= val;
          }
          sync32();
        }
      }
    }
  }

  __syncthreads();
  const bool mirror = (pair_a[pid] != pair_b[pid]);
  for (int el = tid; el < nel; el += 32 * kVmatGenWarps) {
    double sum = 0.0;
    for (int w = 0; w < kVmatGenWarps; ++w) sum += sh_acc[w][el];
    const int ia = el / nb, ib = el % nb;
    const i64 fa = A.cart + ia, fb = B.cart + ib;
    v_cart[fa * ncart_tot + fb] = sum;
    if (mirror) v_cart[fb * ncart_tot + fa] = sum;
  }
}

// ========================================================================================================
// 2. ext1e_phi_field: potential, E-field (-grad Phi), and optional 3x3 Hessian (d_i d_j Phi)
// ========================================================================================================

// Pairs with la <= 2 && lb <= 2 (site-parallel layout).
// One thread per site, 64 sites per block; blockIdx.y takes a contiguous chunk of pairs, so every thread of a
// wavefront walks the same pair (warp-uniform control flow, broadcast loads of shell and density data) and the
// pair setup and density block are shared by all NW Gaussian widths. Each pair chunk writes its own partial sums
// (no atomics, so results are bitwise reproducible) into part[chunk][w][s][comp], comp = phi, field xyz, Hessian
// (xx, xy, xz, yy, yz, zz) as requested; ext1e_phi_field_multi adds the chunks in a fixed order.
// zw.z[w] <= 0 means a bare 1/r probe. site_zetas (nullable, NW = 1): one width per site instead.
constexpr int kPhiMultiBlock = 64;
constexpr int kPhiMaxWidths = 4;
struct PhiWidths {
  double z[kPhiMaxWidths];
};

template <bool kField, bool kHess, int NW>
__global__ LDFT_HIP_BOUNDS(kPhiMultiBlock) void ext1e_phi_multi_small_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const int* pair_a,
    const int* pair_b, int npair, int chunk, const double* d_cart, int ncart_tot, const double* coords,
    PhiWidths zw, const double* site_zetas, int nsites, double* part, double* phi_out, double* efield_out,
    double* hess_out) {
  const int s = static_cast<int>(blockIdx.x) * kPhiMultiBlock + static_cast<int>(threadIdx.x);
  const int p_begin = static_cast<int>(blockIdx.y) * chunk;
  const int p_end = min(npair, p_begin + chunk);
  if (p_begin >= npair) return;
  const bool active = (s < nsites);
  const double Cx = active ? coords[3 * s + 0] : 0.0;
  const double Cy = active ? coords[3 * s + 1] : 0.0;
  const double Cz = active ? coords[3 * s + 2] : 0.0;
  const double site_zeta = (active && site_zetas) ? site_zetas[s] : 0.0;

  double acc_phi[NW];
  double acc_e[NW][3];
  double acc_h[NW][kHess ? 6 : 1];
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    acc_phi[w] = 0.0;
    acc_e[w][0] = acc_e[w][1] = acc_e[w][2] = 0.0;
    if constexpr (kHess) {
      for (int k = 0; k < 6; ++k) acc_h[w][k] = 0.0;
    }
  }

  constexpr int kMaxF = kHess ? 2 : (kField ? 1 : 0);

  for (int pid = p_begin; pid < p_end; ++pid) {
    const int sa_idx = pair_a[pid], sb_idx = pair_b[pid];
    const Shell A = shells[sa_idx], B = shells[sb_idx];
    const int la = A.l, lb = B.l;
    const int na = ncart(la), nb = ncart(lb);
    const int nr = (la + lb + kMaxF) / 2 + 1;
    const int sb = lb + 1;
    const double sym_wt = (sa_idx == sb_idx) ? 1.0 : 2.0;
    const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
    const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    const double fac = A.fac * B.fac;

    double d_loc[36];
    double dmax = 0.0;
    for (int ia = 0; ia < na; ++ia) {
      const i64 row = static_cast<i64>(A.cart + ia) * ncart_tot + B.cart;
      for (int ib = 0; ib < nb; ++ib) {
        const double dv = sym_wt * d_cart[row + ib];
        d_loc[ia * nb + ib] = dv;
        dmax = fmax(dmax, fabs(dv));
      }
    }
    if (dmax < 1e-18) continue;

    int pa_x[6], pa_y[6], pa_z[6], pb_x[6], pb_y[6], pb_z[6];
    for (int i = 0; i < na; ++i) cart_powers(la, i, pa_x[i], pa_y[i], pa_z[i]);
    for (int j = 0; j < nb; ++j) cart_powers(lb, j, pb_x[j], pb_y[j], pb_z[j]);

    for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
      const double al = exps[A.prim + ia_];
      const double ca = coefs[A.prim + ia_];
      for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
        const double be = exps[B.prim + ib_];
        const double p = al + be;
        const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
        if (fabs(kab) * dmax < kPairScreenCut * 1e-2) continue;
        const double inv_p = 1.0 / p;
        const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                             (al * A.center[1] + be * B.center[1]) * inv_p,
                             (al * A.center[2] + be * B.center[2]) * inv_p};
        const double PA[3] = {P[0] - A.center[0], P[1] - A.center[1], P[2] - A.center[2]};
        const double PC[3] = {P[0] - Cx, P[1] - Cy, P[2] - Cz};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        const double pref0 = (2.0 * kPi * inv_p) * kab;

#pragma unroll
        for (int w = 0; w < NW; ++w) {
          const double zeta = site_zetas ? site_zeta : zw.z[w];
          double theta = 1.0, pref = pref0;
          if (zeta > 0.0) {
            const double z2 = zeta * zeta;
            theta = z2 / (p + z2);
            pref *= sqrt(theta);
          }
          const double T = p * theta * pc2;

          for (int r = 0; r < nr; ++r) {
            const double u = theta * rys_value(rys, nr, T, r);
            const double wr = rys_value(rys, nr, T, nr + r);
            const double b10 = 0.5 * (1.0 - u) * inv_p;
            double I0[3][9];
            double I1[3][kMaxF >= 1 ? 9 : 1];
            double I2[3][kMaxF >= 2 ? 9 : 1];
            for (int ax = 0; ax < 3; ++ax) {
              const double c00 = PA[ax] - u * PC[ax];
              eval_axis_1d<kMaxF>(la, lb, c00, b10, AB[ax], p, u, PC[ax], ax == 0 ? wr * pref : 1.0, I0[ax],
                                  I1[ax], I2[ax]);
            }
            for (int ia = 0; ia < na; ++ia) {
              const int ix0 = pa_x[ia] * sb, iy0 = pa_y[ia] * sb, iz0 = pa_z[ia] * sb;
              for (int ib = 0; ib < nb; ++ib) {
                const double dw = d_loc[ia * nb + ib];
                if (dw == 0.0) continue;
                const int ox = ix0 + pb_x[ib], oy = iy0 + pb_y[ib], oz = iz0 + pb_z[ib];
                const double v0x = I0[0][ox], v0y = I0[1][oy], v0z = I0[2][oz];
                acc_phi[w] -= dw * (v0x * v0y * v0z);
                if constexpr (kField || kHess) {
                  const double v1x = I1[0][ox], v1y = I1[1][oy], v1z = I1[2][oz];
                  if constexpr (kField) {
                    acc_e[w][0] += dw * (v1x * v0y * v0z);
                    acc_e[w][1] += dw * (v0x * v1y * v0z);
                    acc_e[w][2] += dw * (v0x * v0y * v1z);
                  }
                  if constexpr (kHess) {
                    acc_h[w][0] -= dw * (I2[0][ox] * v0y * v0z);
                    acc_h[w][1] -= dw * (v1x * v1y * v0z);
                    acc_h[w][2] -= dw * (v1x * v0y * v1z);
                    acc_h[w][3] -= dw * (v0x * I2[1][oy] * v0z);
                    acc_h[w][4] -= dw * (v0x * v1y * v1z);
                    acc_h[w][5] -= dw * (v0x * v0y * I2[2][oz]);
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  if (!active) return;
  // A single pair chunk owns every output for its site. No scratch or reduction required.
  if (!part) {
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const i64 o = static_cast<i64>(w) * nsites + s;
      if (phi_out) phi_out[o] = acc_phi[w];
      if constexpr (kField)
        for (int i = 0; i < 3; ++i) efield_out[3 * o + i] = acc_e[w][i];
      if constexpr (kHess)
        for (int i = 0; i < 6; ++i) hess_out[6 * o + i] = acc_h[w][i];
    }
    return;
  }
  constexpr int kComp = 1 + (kField ? 3 : 0) + (kHess ? 6 : 0);
  double* out = part + static_cast<i64>(blockIdx.y) * NW * nsites * kComp;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    double* o = out + (static_cast<i64>(w) * nsites + s) * kComp;
    int c = 0;
    o[c++] = acc_phi[w];
    if constexpr (kField) {
      for (int i = 0; i < 3; ++i) o[c++] = acc_e[w][i];
    }
    if constexpr (kHess) {
      for (int k = 0; k < 6; ++k) o[c++] = acc_h[w][k];
    }
  }
}

// General fallback for pairs with la > 2 || lb > 2 (adds onto existing phi_out / efield_out / hess_out).
// 4 warps (128 threads) per block, 1 block per site; each warp processes high-L pairs pid = wib, wib + 4, ...
constexpr int kPhiGenWarps = 4;
template <bool kField, bool kHess>
__global__ LDFT_HIP_BOUNDS(32 * kPhiGenWarps) void ext1e_phi_gen_add_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const int* pair_a,
    const int* pair_b, int npair, const double* d_cart, int ncart_tot, const double* coords, const double* zetas,
    double uniform_zeta, int nsites, double* phi_out, double* efield_out, double* hess_out) {
  constexpr int kMaxF = kHess ? 2 : (kField ? 1 : 0);
  __shared__ double sh_rw[kPhiGenWarps][2 * kRysMaxRoots];
  __shared__ double sh_i0[kPhiGenWarps][3][kMaxI];
  __shared__ double sh_i1[kPhiGenWarps][3][kMaxF >= 1 ? kMaxI : 1];
  __shared__ double sh_i2[kPhiGenWarps][3][kMaxF >= 2 ? kMaxI : 1];

  const int s = static_cast<int>(blockIdx.x);
  if (s >= nsites) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wib = tid / 32, lane = tid % 32;
  const double Cx = coords[3 * s + 0], Cy = coords[3 * s + 1], Cz = coords[3 * s + 2];
  const double zeta = zetas ? zetas[s] : uniform_zeta;
  const double z2 = zeta * zeta;

  double acc_phi = 0.0;
  double acc_e[3] = {0.0, 0.0, 0.0};
  double acc_h[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  for (int pid = wib; pid < npair; pid += kPhiGenWarps) {
    const int sa_idx = pair_a[pid], sb_idx = pair_b[pid];
    const Shell A = shells[sa_idx], B = shells[sb_idx];
    const int la = A.l, lb = B.l;
    const int na = ncart(la), nb = ncart(lb), nel = na * nb;
    const int nr = (la + lb + kMaxF) / 2 + 1;
    const int sb = lb + 1;
    const double sym_wt = (sa_idx == sb_idx) ? 1.0 : 2.0;
    const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
    const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    const double fac = A.fac * B.fac;

    for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
      const double al = exps[A.prim + ia_];
      const double ca = coefs[A.prim + ia_];
      for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
        const double be = exps[B.prim + ib_];
        const double p = al + be;
        const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
        if (fabs(kab) < kPairScreenCut) continue;
        const double inv_p = 1.0 / p;
        const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                             (al * A.center[1] + be * B.center[1]) * inv_p,
                             (al * A.center[2] + be * B.center[2]) * inv_p};
        const double PA[3] = {P[0] - A.center[0], P[1] - A.center[1], P[2] - A.center[2]};
        const double PC[3] = {P[0] - Cx, P[1] - Cy, P[2] - Cz};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];

        double theta = 1.0, pref = (2.0 * kPi * inv_p) * kab;
        if (zeta > 0.0) {
          theta = z2 / (p + z2);
          pref *= sqrt(theta);
        }
        const double T = p * theta * pc2;

        sync32();
        if (lane < 2 * nr) sh_rw[wib][lane] = rys_value(rys, nr, T, lane);
        sync32();

        for (int r = 0; r < nr; ++r) {
          const double u = theta * sh_rw[wib][r];
          const double wr = sh_rw[wib][nr + r];
          const double b10 = 0.5 * (1.0 - u) * inv_p;
          if (lane < 3) {
            const int ax = lane;
            const double c00 = PA[ax] - u * PC[ax];
            eval_axis_1d<kMaxF>(la, lb, c00, b10, AB[ax], p, u, PC[ax], ax == 0 ? wr * pref : 1.0,
                                sh_i0[wib][ax], sh_i1[wib][ax], sh_i2[wib][ax]);
          }
          sync32();
          for (int el = lane; el < nel; el += 32) {
            const int ia = el / nb, ib = el % nb;
            const double w = sym_wt * d_cart[static_cast<i64>(A.cart + ia) * ncart_tot + (B.cart + ib)];
            if (w == 0.0) continue;
            int ax, ay, az, bx, by, bz;
            cart_powers(la, ia, ax, ay, az);
            cart_powers(lb, ib, bx, by, bz);
            const int ox = ax * sb + bx, oy = ay * sb + by, oz = az * sb + bz;
            const double v0x = sh_i0[wib][0][ox], v0y = sh_i0[wib][1][oy], v0z = sh_i0[wib][2][oz];
            acc_phi -= w * (v0x * v0y * v0z);
            if constexpr (kField || kHess) {
              const double v1x = sh_i1[wib][0][ox], v1y = sh_i1[wib][1][oy], v1z = sh_i1[wib][2][oz];
              if constexpr (kField) {
                acc_e[0] += w * (v1x * v0y * v0z);
                acc_e[1] += w * (v0x * v1y * v0z);
                acc_e[2] += w * (v0x * v0y * v1z);
              }
              if constexpr (kHess) {
                acc_h[0] -= w * (sh_i2[wib][0][ox] * v0y * v0z);
                acc_h[1] -= w * (v1x * v1y * v0z);
                acc_h[2] -= w * (v1x * v0y * v1z);
                acc_h[3] -= w * (v0x * sh_i2[wib][1][oy] * v0z);
                acc_h[4] -= w * (v0x * v1y * v1z);
                acc_h[5] -= w * (v0x * v0y * sh_i2[wib][2][oz]);
              }
            }
          }
          sync32();
        }
      }
    }
  }

  constexpr int kComp = 1 + (kField ? 3 : 0) + (kHess ? 6 : 0);
  __shared__ double sh[kComp][32 * kPhiGenWarps];
  int c = 0;
  sh[c++][tid] = acc_phi;
  if constexpr (kField) {
    sh[c++][tid] = acc_e[0];
    sh[c++][tid] = acc_e[1];
    sh[c++][tid] = acc_e[2];
  }
  if constexpr (kHess) {
    for (int k = 0; k < 6; ++k) sh[c++][tid] = acc_h[k];
  }
  __syncthreads();
  for (int stride = (32 * kPhiGenWarps) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < kComp; ++k) sh[k][tid] += sh[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    int k = 0;
    if (phi_out) phi_out[s] += sh[k][0];
    ++k;
    if constexpr (kField) {
      if (efield_out) {
        efield_out[3 * s + 0] += sh[k + 0][0];
        efield_out[3 * s + 1] += sh[k + 1][0];
        efield_out[3 * s + 2] += sh[k + 2][0];
      }
      k += 3;
    }
    if constexpr (kHess) {
      if (hess_out) {
        for (int h = 0; h < 6; ++h) hess_out[6 * s + h] += sh[k + h][0];
      }
    }
  }
}

// ========================================================================================================
// 3. ext1e_giao_h1: H1[x, mu, nu] = +1/2 [(R_mu - R_nu) x <mu| r V_ext(r) |nu>]_x
// ========================================================================================================

// Fast register path for la <= 2 && lb <= 2, sites over the threads of the block as in ext1e_vmat_small_kernel.
template <bool kHasDip, bool kHasPauli>
__global__ LDFT_HIP_BOUNDS(kVmatSmallBlock) void ext1e_giao_small_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const int* pair_a,
    const int* pair_b, int npair, const double* coords, const double* charges, const double* dipoles,
    const double* zetas, const double* amps, const double* betas, int nsites, double* h1_cart, int ncart_tot) {
  const int pid = static_cast<int>(blockIdx.x);
  if (pid >= npair) return;
  const int tid = static_cast<int>(threadIdx.x);
  const Shell A = shells[pair_a[pid]], B = shells[pair_b[pid]];
  const int la = A.l, lb = B.l, lbt = lb + 1;
  const int na = ncart(la), nb = ncart(lb), nel = na * nb;
  const int nr = (la + lbt + (kHasDip ? 1 : 0)) / 2 + 1;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  if (ab2 < 1e-24) return;
  const double fac = A.fac * B.fac;

  double acc[3][36];  // <mu| r V |nu>
  for (int e = 0; e < nel; ++e) acc[0][e] = acc[1][e] = acc[2][e] = 0.0;

  // Small Cartesian power lookup for la <= 2, lb <= 2
  int pa_x[6], pa_y[6], pa_z[6], pb_x[6], pb_y[6], pb_z[6];
  for (int i = 0; i < na; ++i) cart_powers(la, i, pa_x[i], pa_y[i], pa_z[i]);
  for (int j = 0; j < nb; ++j) cart_powers(lb, j, pb_x[j], pb_y[j], pb_z[j]);

  const int sb = lbt + 1;
  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_];
    const double ca = coefs[A.prim + ia_];
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double be = exps[B.prim + ib_];
      const double p = al + be;
      const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double inv_p = 1.0 / p;
      const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                           (al * A.center[1] + be * B.center[1]) * inv_p,
                           (al * A.center[2] + be * B.center[2]) * inv_p};
      const double PA[3] = {P[0] - A.center[0], P[1] - A.center[1], P[2] - A.center[2]};
      const double pref0 = (2.0 * kPi * inv_p) * kab;

      for (int s = tid; s < nsites; s += kVmatSmallBlock) {
        const double qa = charges ? charges[s] : 0.0;
        const double px = kHasDip ? dipoles[3 * s + 0] : 0.0;
        const double py = kHasDip ? dipoles[3 * s + 1] : 0.0;
        const double pz = kHasDip ? dipoles[3 * s + 2] : 0.0;
        const bool has_el = !(qa == 0.0 && (!kHasDip || (px == 0.0 && py == 0.0 && pz == 0.0)));
        const double amp = kHasPauli ? amps[s] : 0.0;
        if (!has_el && amp == 0.0) continue;

        const double PC[3] = {P[0] - coords[3 * s + 0], P[1] - coords[3 * s + 1], P[2] - coords[3 * s + 2]};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        if constexpr (kHasPauli) {
          double ppref, inv_2q, qd[3];
          if (amp != 0.0 && pauli_prefactor(amp, betas[s], p, P, PC, pc2, coords + 3 * s, A.center, kab, ppref,
                                            inv_2q, qd)) {
            double G[3][12];
            for (int ax = 0; ax < 3; ++ax) eval_gauss_1d(la, lbt, qd[ax], AB[ax], inv_2q, G[ax]);
            int el = 0;
            for (int ia = 0; ia < na; ++ia) {
              const int ix0 = pa_x[ia] * sb, iy0 = pa_y[ia] * sb, iz0 = pa_z[ia] * sb;
              for (int ib = 0; ib < nb; ++ib, ++el) {
                const double *gx = G[0] + ix0 + pb_x[ib], *gy = G[1] + iy0 + pb_y[ib], *gz = G[2] + iz0 + pb_z[ib];
                acc[0][el] += ppref * (gx[1] + B.center[0] * gx[0]) * gy[0] * gz[0];
                acc[1][el] += ppref * gx[0] * (gy[1] + B.center[1] * gy[0]) * gz[0];
                acc[2][el] += ppref * gx[0] * gy[0] * (gz[1] + B.center[2] * gz[0]);
              }
            }
          }
        }
        if (!has_el) continue;
        const double zeta = zetas ? zetas[s] : 0.0;
        double theta = 1.0, pref = pref0;
        if (zeta > 0.0) {
          const double z2 = zeta * zeta;
          theta = z2 / (p + z2);
          pref = pref0 * sqrt(theta);
        }
        const double T = p * theta * pc2;

        for (int r = 0; r < nr; ++r) {
          const double xr = rys_value(rys, nr, T, r);
          const double wr = rys_value(rys, nr, T, nr + r);
          const double u = theta * xr;
          const double b10 = 0.5 * (1.0 - u) * inv_p;
          double I0[3][12], I1[3][12];
          for (int ax = 0; ax < 3; ++ax) {
            const double c00 = PA[ax] - u * PC[ax];
            eval_axis_1d<kHasDip ? 1 : 0>(la, lbt, c00, b10, AB[ax], p, u, PC[ax], ax == 0 ? wr * pref : 1.0,
                                          I0[ax], I1[ax], nullptr);
          }
          int el = 0;
          for (int ia = 0; ia < na; ++ia) {
            const int ix0 = pa_x[ia] * sb, iy0 = pa_y[ia] * sb, iz0 = pa_z[ia] * sb;
            for (int ib = 0; ib < nb; ++ib, ++el) {
              const int ox = ix0 + pb_x[ib], oy = iy0 + pb_y[ib], oz = iz0 + pb_z[ib];
              // f: the axis factor, g: times the coordinate (r = (r - B) + B), d / e: their dipole derivatives
              const double fx = I0[0][ox], fy = I0[1][oy], fz = I0[2][oz];
              const double gx = I0[0][ox + 1] + B.center[0] * fx, gy = I0[1][oy + 1] + B.center[1] * fy,
                           gz = I0[2][oz + 1] + B.center[2] * fz;
              double mx = qa * gx * fy * fz, my = qa * fx * gy * fz, mz = qa * fx * fy * gz;
              if constexpr (kHasDip) {
                const double dx = I1[0][ox], dy = I1[1][oy], dz = I1[2][oz];
                const double ex = I1[0][ox + 1] + B.center[0] * dx, ey = I1[1][oy + 1] + B.center[1] * dy,
                             ez = I1[2][oz + 1] + B.center[2] * dz;
                mx += px * ex * fy * fz + py * gx * dy * fz + pz * gx * fy * dz;
                my += px * dx * gy * fz + py * fx * ey * fz + pz * fx * gy * dz;
                mz += px * dx * fy * gz + py * fx * dy * gz + pz * fx * fy * ez;
              }
              acc[0][el] -= mx;
              acc[1][el] -= my;
              acc[2][el] -= mz;
            }
          }
        }
      }
    }
  }

  __shared__ double sh[3][kVmatSmallBlock];
  const i64 stride_c = static_cast<i64>(ncart_tot) * ncart_tot;
  for (int el = 0; el < nel; ++el) {
    for (int c = 0; c < 3; ++c) sh[c][tid] = acc[c][el];
    __syncthreads();
    for (int stride = kVmatSmallBlock / 2; stride > 0; stride >>= 1) {
      if (tid < stride)
        for (int c = 0; c < 3; ++c) sh[c][tid] += sh[c][tid + stride];
      __syncthreads();
    }
    if (tid == 0) {
      const i64 fa = A.cart + el / nb, fb = B.cart + el % nb;
      for (int c = 0; c < 3; ++c) {
        const int c1 = (c + 1) % 3, c2 = (c + 2) % 3;
        const double h = 0.5 * (AB[c1] * sh[c2][0] - AB[c2] * sh[c1][0]);
        h1_cart[c * stride_c + fa * ncart_tot + fb] = h;
        h1_cart[c * stride_c + fb * ncart_tot + fa] = -h;
      }
    }
    __syncthreads();
  }
}

// General path, l <= 6.
constexpr int kGiaoWarps = 2;  // 64 threads/block, keeps shared memory <= 42 KB even for (i, i)

template <bool kHasDip, bool kHasPauli>
__global__ LDFT_HIP_BOUNDS(32 * kGiaoWarps) void ext1e_giao_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const int* pair_a,
    const int* pair_b, int npair, const double* coords, const double* charges, const double* dipoles,
    const double* zetas, const double* amps, const double* betas, int nsites, double* h1_cart, int ncart_tot) {
  // 2 warps x 3 components x 784 = 4704 doubles = 37.6 KB
  __shared__ double sh_m[kGiaoWarps][3][kMaxPairEl];
  __shared__ double sh_rw[kGiaoWarps][2 * kRysMaxRoots];
  __shared__ double sh_i0[kGiaoWarps][3][kMaxI];
  __shared__ double sh_i1[kGiaoWarps][3][kHasDip ? kMaxI : 1];

  const int pid = static_cast<int>(blockIdx.x);
  if (pid >= npair) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wib = tid / 32, lane = tid % 32;
  const Shell A = shells[pair_a[pid]], B = shells[pair_b[pid]];
  const int la = A.l, lb = B.l, lbt = lb + 1;
  const int na = ncart(la), nb = ncart(lb), nel = na * nb;
  const int nr = (la + lbt + (kHasDip ? 1 : 0)) / 2 + 1;
  const int sb = lbt + 1;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  if (ab2 < 1e-24) return;
  const double fac = A.fac * B.fac;

  for (int el = lane; el < nel; el += 32) {
    sh_m[wib][0][el] = 0.0;
    sh_m[wib][1][el] = 0.0;
    sh_m[wib][2][el] = 0.0;
  }
  sync32();

  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_];
    const double ca = coefs[A.prim + ia_];
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double be = exps[B.prim + ib_];
      const double p = al + be;
      const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double inv_p = 1.0 / p;
      const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                           (al * A.center[1] + be * B.center[1]) * inv_p,
                           (al * A.center[2] + be * B.center[2]) * inv_p};
      const double PA[3] = {P[0] - A.center[0], P[1] - A.center[1], P[2] - A.center[2]};
      const double pref0 = (2.0 * kPi * inv_p) * kab;

      for (int s = wib; s < nsites; s += kGiaoWarps) {
        const double qa = charges ? charges[s] : 0.0;
        const double px = kHasDip ? dipoles[3 * s + 0] : 0.0;
        const double py = kHasDip ? dipoles[3 * s + 1] : 0.0;
        const double pz = kHasDip ? dipoles[3 * s + 2] : 0.0;
        const bool has_el = !(qa == 0.0 && (!kHasDip || (px == 0.0 && py == 0.0 && pz == 0.0)));
        const double amp = kHasPauli ? amps[s] : 0.0;
        if (!has_el && amp == 0.0) continue;

        const double PC[3] = {P[0] - coords[3 * s + 0], P[1] - coords[3 * s + 1], P[2] - coords[3 * s + 2]};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        if constexpr (kHasPauli) {
          double ppref = 0.0, inv_2q = 0.0, qd[3];
          if (amp != 0.0 && pauli_prefactor(amp, betas[s], p, P, PC, pc2, coords + 3 * s, A.center, kab, ppref,
                                            inv_2q, qd)) {
            sync32();
            if (lane < 3) eval_gauss_1d(la, lbt, qd[lane], AB[lane], inv_2q, sh_i0[wib][lane]);
            sync32();
            for (int el = lane; el < nel; el += 32) {
              const int ia = el / nb, ib = el % nb;
              int ax, ay, az, bx, by, bz;
              cart_powers(la, ia, ax, ay, az);
              cart_powers(lb, ib, bx, by, bz);
              const int ox = ax * sb + bx, oy = ay * sb + by, oz = az * sb + bz;
              const double ix = sh_i0[wib][0][ox], iy = sh_i0[wib][1][oy], iz = sh_i0[wib][2][oz];
              const double v0 = ppref * ix * iy * iz;
              sh_m[wib][0][el] += ppref * sh_i0[wib][0][ox + 1] * iy * iz + B.center[0] * v0;
              sh_m[wib][1][el] += ppref * ix * sh_i0[wib][1][oy + 1] * iz + B.center[1] * v0;
              sh_m[wib][2][el] += ppref * ix * iy * sh_i0[wib][2][oz + 1] + B.center[2] * v0;
            }
            sync32();
          }
        }
        if (!has_el) continue;
        const double zeta = zetas ? zetas[s] : 0.0;
        double theta = 1.0, pref = pref0;
        if (zeta > 0.0) {
          const double z2 = zeta * zeta;
          theta = z2 / (p + z2);
          pref = pref0 * sqrt(theta);
        }
        const double T = p * theta * pc2;

        sync32();
        if (lane < 2 * nr) sh_rw[wib][lane] = rys_value(rys, nr, T, lane);
        sync32();

        for (int r = 0; r < nr; ++r) {
          const double u = theta * sh_rw[wib][r];
          const double wr = sh_rw[wib][nr + r];
          const double b10 = 0.5 * (1.0 - u) * inv_p;
          if (lane < 3) {
            const int ax = lane;
            const double c00 = PA[ax] - u * PC[ax];
            eval_axis_1d<kHasDip ? 1 : 0>(la, lbt, c00, b10, AB[ax], p, u, PC[ax], ax == 0 ? wr * pref : 1.0,
                                          sh_i0[wib][ax], sh_i1[wib][ax], nullptr);
          }
          sync32();
          for (int el = lane; el < nel; el += 32) {
            const int ia = el / nb, ib = el % nb;
            int ax, ay, az, bx, by, bz;
            cart_powers(la, ia, ax, ay, az);
            cart_powers(lb, ib, bx, by, bz);
            const int ox = ax * sb + bx, oy = ay * sb + by, oz = az * sb + bz;
            const double v0x = sh_i0[wib][0][ox], v0y = sh_i0[wib][1][oy], v0z = sh_i0[wib][2][oz];
            const double v0x1 = sh_i0[wib][0][ox + 1], v0y1 = sh_i0[wib][1][oy + 1], v0z1 = sh_i0[wib][2][oz + 1];

            double v0 = qa * v0x * v0y * v0z;
            double rx = qa * v0x1 * v0y * v0z;
            double ry = qa * v0x * v0y1 * v0z;
            double rz = qa * v0x * v0y * v0z1;

            if constexpr (kHasDip) {
              const double d1x = sh_i1[wib][0][ox], d1y = sh_i1[wib][1][oy], d1z = sh_i1[wib][2][oz];
              const double d1x1 = sh_i1[wib][0][ox + 1], d1y1 = sh_i1[wib][1][oy + 1], d1z1 = sh_i1[wib][2][oz + 1];
              v0 += px * d1x * v0y * v0z + py * v0x * d1y * v0z + pz * v0x * v0y * d1z;
              rx += px * d1x1 * v0y * v0z + py * v0x1 * d1y * v0z + pz * v0x1 * v0y * d1z;
              ry += px * d1x * v0y1 * v0z + py * v0x * d1y1 * v0z + pz * v0x * v0y1 * d1z;
              rz += px * d1x * v0y * v0z1 + py * v0x * d1y * v0z1 + pz * v0x * v0y * d1z1;
            }
            sh_m[wib][0][el] -= (rx + B.center[0] * v0);
            sh_m[wib][1][el] -= (ry + B.center[1] * v0);
            sh_m[wib][2][el] -= (rz + B.center[2] * v0);
          }
          sync32();
        }
      }
    }
  }

  __syncthreads();
  const i64 stride = static_cast<i64>(ncart_tot) * ncart_tot;
  for (int el = tid; el < nel; el += 32 * kGiaoWarps) {
    const double mx = sh_m[0][0][el] + sh_m[1][0][el];
    const double my = sh_m[0][1][el] + sh_m[1][1][el];
    const double mz = sh_m[0][2][el] + sh_m[1][2][el];
    const double hx = 0.5 * (AB[1] * mz - AB[2] * my);
    const double hy = 0.5 * (AB[2] * mx - AB[0] * mz);
    const double hz = 0.5 * (AB[0] * my - AB[1] * mx);
    const int ia = el / nb, ib = el % nb;
    const i64 fa = A.cart + ia, fb = B.cart + ib;
    const i64 idx_ab = fa * ncart_tot + fb;
    const i64 idx_ba = fb * ncart_tot + fa;
    h1_cart[0 * stride + idx_ab] = hx;
    h1_cart[0 * stride + idx_ba] = -hx;
    h1_cart[1 * stride + idx_ab] = hy;
    h1_cart[1 * stride + idx_ba] = -hy;
    h1_cart[2 * stride + idx_ab] = hz;
    h1_cart[2 * stride + idx_ba] = -hz;
  }
}

// ========================================================================================================
// 4. ext1e_grad_qm: exact QM Pulay nuclear gradient d/dR_I Tr[D V_ext] (zero atomics!)
// ========================================================================================================

constexpr int kGradWarps = 4;

template <bool kHasDip, bool kHasPauli>
__global__ LDFT_HIP_BOUNDS(32 * kGradWarps) void ext1e_grad_qm_pair_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const int* pair_a,
    const int* pair_b, int npair, const double* d_cart, int ncart_tot, const double* coords, const double* charges,
    const double* dipoles, const double* zetas, const double* amps, const double* betas, int nsites,
    double* pair_grad) {
  __shared__ double sh_rw[kGradWarps][2 * kRysMaxRoots];
  __shared__ double sh_i0[kGradWarps][3][kMaxI];
  __shared__ double sh_i1[kGradWarps][3][kHasDip ? kMaxI : 1];

  const int pid = static_cast<int>(blockIdx.x);
  if (pid >= npair) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wib = tid / 32, lane = tid % 32;
  const int sa_idx = pair_a[pid], sb_idx = pair_b[pid];
  const Shell A = shells[sa_idx], B = shells[sb_idx];
  const int la = A.l, lb = B.l, lbt = lb + 1;
  const int na = ncart(la), nb = ncart(lb), nel = na * nb;
  const int nr = (la + lbt + (kHasDip ? 1 : 0)) / 2 + 1;
  const int sb = lbt + 1;
  const double sym_wt = (sa_idx == sb_idx) ? 1.0 : 2.0;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac;

  double gA[3] = {0.0, 0.0, 0.0};
  double gB[3] = {0.0, 0.0, 0.0};

  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_];
    const double al2 = 2.0 * al;
    const double ca = coefs[A.prim + ia_];
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double be = exps[B.prim + ib_];
      const double be2 = 2.0 * be;
      const double p = al + be;
      const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double inv_p = 1.0 / p;
      const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                           (al * A.center[1] + be * B.center[1]) * inv_p,
                           (al * A.center[2] + be * B.center[2]) * inv_p};
      const double PA[3] = {P[0] - A.center[0], P[1] - A.center[1], P[2] - A.center[2]};
      const double pref0 = (2.0 * kPi * inv_p) * kab;

      for (int s = wib; s < nsites; s += kGradWarps) {
        const double qa = charges ? charges[s] : 0.0;
        const double px = kHasDip ? dipoles[3 * s + 0] : 0.0;
        const double py = kHasDip ? dipoles[3 * s + 1] : 0.0;
        const double pz = kHasDip ? dipoles[3 * s + 2] : 0.0;
        const bool has_el = !(qa == 0.0 && (!kHasDip || (px == 0.0 && py == 0.0 && pz == 0.0)));
        const double amp = kHasPauli ? amps[s] : 0.0;
        if (!has_el && amp == 0.0) continue;

        const double PC[3] = {P[0] - coords[3 * s + 0], P[1] - coords[3 * s + 1], P[2] - coords[3 * s + 2]};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        if constexpr (kHasPauli) {
          double ppref = 0.0, inv_2q = 0.0, qd[3];
          if (amp != 0.0 && pauli_prefactor(amp, betas[s], p, P, PC, pc2, coords + 3 * s, A.center, kab, ppref,
                                            inv_2q, qd)) {
            sync32();
            if (lane < 3) eval_gauss_1d(la, lbt, qd[lane], AB[lane], inv_2q, sh_i0[wib][lane]);
            sync32();
            for (int el = lane; el < nel; el += 32) {
              const int ia = el / nb, ib = el % nb;
              const double w = sym_wt * ppref * d_cart[static_cast<i64>(A.cart + ia) * ncart_tot + (B.cart + ib)];
              if (w == 0.0) continue;
              int a[3], b[3];
              cart_powers(la, ia, a[0], a[1], a[2]);
              cart_powers(lb, ib, b[0], b[1], b[2]);
              const int o[3] = {a[0] * sb + b[0], a[1] * sb + b[1], a[2] * sb + b[2]};
              const double i0[3] = {sh_i0[wib][0][o[0]], sh_i0[wib][1][o[1]], sh_i0[wib][2][o[2]]};
              for (int d = 0; d < 3; ++d) {
                const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
                const double* t0 = sh_i0[wib][d];
                const double v_p1 = t0[o[d] + 1];
                const double v_am = a[d] > 0 ? static_cast<double>(a[d]) * t0[o[d] - sb] : 0.0;
                const double v_bm = b[d] > 0 ? static_cast<double>(b[d]) * t0[o[d] - 1] : 0.0;
                gA[d] += w * (al2 * (v_p1 - AB[d] * i0[d]) - v_am) * i0[d1] * i0[d2];
                gB[d] += w * (be2 * v_p1 - v_bm) * i0[d1] * i0[d2];
              }
            }
            sync32();
          }
        }
        if (!has_el) continue;
        const double zeta = zetas ? zetas[s] : 0.0;
        double theta = 1.0, pref = pref0;
        if (zeta > 0.0) {
          const double z2 = zeta * zeta;
          theta = z2 / (p + z2);
          pref = pref0 * sqrt(theta);
        }
        const double T = p * theta * pc2;

        sync32();
        if (lane < 2 * nr) sh_rw[wib][lane] = rys_value(rys, nr, T, lane);
        sync32();

        for (int r = 0; r < nr; ++r) {
          const double u = theta * sh_rw[wib][r];
          const double wr = sh_rw[wib][nr + r];
          const double b10 = 0.5 * (1.0 - u) * inv_p;
          if (lane < 3) {
            const int ax = lane;
            const double c00 = PA[ax] - u * PC[ax];
            eval_axis_1d<kHasDip ? 1 : 0>(la, lbt, c00, b10, AB[ax], p, u, PC[ax], ax == 0 ? wr * pref : 1.0,
                                          sh_i0[wib][ax], sh_i1[wib][ax], nullptr);
          }
          sync32();
          for (int el = lane; el < nel; el += 32) {
            const int ia = el / nb, ib = el % nb;
            const double w = sym_wt * d_cart[static_cast<i64>(A.cart + ia) * ncart_tot + (B.cart + ib)];
            if (w == 0.0) continue;
            int a[3], b[3];
            cart_powers(la, ia, a[0], a[1], a[2]);
            cart_powers(lb, ib, b[0], b[1], b[2]);
            const int o[3] = {a[0] * sb + b[0], a[1] * sb + b[1], a[2] * sb + b[2]};
            const double i0[3] = {sh_i0[wib][0][o[0]], sh_i0[wib][1][o[1]], sh_i0[wib][2][o[2]]};
            double i1[3] = {0.0, 0.0, 0.0};
            if constexpr (kHasDip) {
              i1[0] = sh_i1[wib][0][o[0]];
              i1[1] = sh_i1[wib][1][o[1]];
              i1[2] = sh_i1[wib][2][o[2]];
            }
            const double pp[3] = {px, py, pz};

            for (int d = 0; d < 3; ++d) {
              const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
              const double* t0 = sh_i0[wib][d];
              const double v_p1 = t0[o[d] + 1];
              const double v_am = a[d] > 0 ? static_cast<double>(a[d]) * t0[o[d] - sb] : 0.0;
              const double v_bm = b[d] > 0 ? static_cast<double>(b[d]) * t0[o[d] - 1] : 0.0;
              const double dA0 = al2 * (v_p1 - AB[d] * i0[d]) - v_am;
              const double dB0 = be2 * v_p1 - v_bm;

              double contribA = qa * dA0 * i0[d1] * i0[d2];
              double contribB = qa * dB0 * i0[d1] * i0[d2];
              if constexpr (kHasDip) {
                const double* t1 = sh_i1[wib][d];
                const double v1_p1 = t1[o[d] + 1];
                const double v1_am = a[d] > 0 ? static_cast<double>(a[d]) * t1[o[d] - sb] : 0.0;
                const double v1_bm = b[d] > 0 ? static_cast<double>(b[d]) * t1[o[d] - 1] : 0.0;
                const double dA1 = al2 * (v1_p1 - AB[d] * i1[d]) - v1_am;
                const double dB1 = be2 * v1_p1 - v1_bm;
                contribA += pp[d] * dA1 * i0[d1] * i0[d2] + pp[d1] * dA0 * i1[d1] * i0[d2] +
                            pp[d2] * dA0 * i0[d1] * i1[d2];
                contribB += pp[d] * dB1 * i0[d1] * i0[d2] + pp[d1] * dB0 * i1[d1] * i0[d2] +
                            pp[d2] * dB0 * i0[d1] * i1[d2];
              }
              gA[d] -= w * contribA;
              gB[d] -= w * contribB;
            }
          }
          sync32();
        }
      }
    }
  }

  __shared__ double sh_g[6][32 * kGradWarps];
  for (int d = 0; d < 3; ++d) {
    sh_g[d][tid] = gA[d];
    sh_g[3 + d][tid] = gB[d];
  }
  __syncthreads();
  for (int stride = (32 * kGradWarps) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < 6; ++k) sh_g[k][tid] += sh_g[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int k = 0; k < 6; ++k) pair_grad[6 * pid + k] = sh_g[k][0];
  }
}

// ========================================================================================================
// 5. Single-center auxiliary Gaussian integrals (Lagrange RI far-field)
// ========================================================================================================

constexpr int kAuxBlock = 128;

// 1-D single-center Rys vertical recurrence (lb = 0, PA = 0, no horizontal transfer).
template <int kMaxF>
__device__ __forceinline__ void eval_aux_axis_1d(int l, double p, double u, double ac, double g0, double* G0,
                                                 double* G1, double* G2) {
  const double c00 = -u * ac;
  const double b10 = 0.5 * (1.0 - u) / p;
  G0[0] = g0;
  if (l >= 1) G0[1] = c00 * G0[0];
  for (int e = 1; e < l; ++e) G0[e + 1] = c00 * G0[e] + static_cast<double>(e) * b10 * G0[e - 1];

  const double pu2 = 2.0 * p * u;
  const double pu2_ac = pu2 * ac;
  if constexpr (kMaxF >= 1) {
    G1[0] = pu2_ac * G0[0];
    for (int e = 1; e <= l; ++e) G1[e] = pu2_ac * G0[e] + static_cast<double>(e) * u * G0[e - 1];
  }
  if constexpr (kMaxF >= 2) {
    G2[0] = -pu2 * G0[0] + pu2_ac * G1[0];
    for (int e = 1; e <= l; ++e)
      G2[e] = -pu2 * G0[e] + pu2_ac * G1[e] + static_cast<double>(e) * u * G1[e - 1];
  }
}

// Computes Cartesian aux vector v_aux_cart[c] = sum_a [q_a <c|erf/r> + p_a . <c|grad_C erf/r>] (1 block per aux shell).
template <bool kHasDip>
__global__ LDFT_HIP_BOUNDS(kAuxBlock) void aux_v_from_sites_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, int nshell, const double* coords,
    const double* charges, const double* dipoles, const double* zetas, int nsites, double* v_cart) {
  const int sh_id = static_cast<int>(blockIdx.x);
  if (sh_id >= nshell) return;
  const int tid = static_cast<int>(threadIdx.x);
  const Shell A = shells[sh_id];
  const int l = A.l, na = ncart(l);
  const int nr = (l + (kHasDip ? 1 : 0)) / 2 + 1;

  double acc[kMaxCart1];
  for (int i = 0; i < na; ++i) acc[i] = 0.0;

  int pa_x[kMaxCart1], pa_y[kMaxCart1], pa_z[kMaxCart1];
  for (int i = 0; i < na; ++i) cart_powers(l, i, pa_x[i], pa_y[i], pa_z[i]);

  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_];
    const double inv_al = 1.0 / al;
    const double pref0 = (2.0 * kPi * inv_al) * coefs[A.prim + ia_] * A.fac;
    if (fabs(pref0) < kPairScreenCut) continue;

    for (int s = tid; s < nsites; s += kAuxBlock) {
      const double qa = charges ? charges[s] : 0.0;
      const double px = kHasDip ? dipoles[3 * s + 0] : 0.0;
      const double py = kHasDip ? dipoles[3 * s + 1] : 0.0;
      const double pz = kHasDip ? dipoles[3 * s + 2] : 0.0;
      if (qa == 0.0 && (!kHasDip || (px == 0.0 && py == 0.0 && pz == 0.0))) continue;

      const double AC[3] = {A.center[0] - coords[3 * s + 0], A.center[1] - coords[3 * s + 1],
                            A.center[2] - coords[3 * s + 2]};
      const double ac2 = AC[0] * AC[0] + AC[1] * AC[1] + AC[2] * AC[2];
      const double zeta = zetas ? zetas[s] : 0.0;
      double theta = 1.0, pref = pref0;
      if (zeta > 0.0) {
        const double z2 = zeta * zeta;
        theta = z2 / (al + z2);
        pref = pref0 * sqrt(theta);
      }
      const double T = al * theta * ac2;

      for (int r = 0; r < nr; ++r) {
        const double u = theta * rys_value(rys, nr, T, r);
        const double wr = rys_value(rys, nr, T, nr + r);
        double G0[3][kExtMaxL + 1];
        double G1[3][kHasDip ? (kExtMaxL + 1) : 1];
        for (int ax = 0; ax < 3; ++ax) {
          eval_aux_axis_1d<kHasDip ? 1 : 0>(l, al, u, AC[ax], ax == 0 ? wr * pref : 1.0, G0[ax], G1[ax], nullptr);
        }
        for (int i = 0; i < na; ++i) {
          const int ix = pa_x[i], iy = pa_y[i], iz = pa_z[i];
          const double v0x = G0[0][ix], v0y = G0[1][iy], v0z = G0[2][iz];
          double val = qa * v0x * v0y * v0z;
          if constexpr (kHasDip) {
            val += px * G1[0][ix] * v0y * v0z + py * v0x * G1[1][iy] * v0z + pz * v0x * v0y * G1[2][iz];
          }
          acc[i] += val;
        }
      }
    }
  }

  __shared__ double sh[kAuxBlock];
  for (int i = 0; i < na; ++i) {
    sh[tid] = acc[i];
    __syncthreads();
    for (int stride = kAuxBlock / 2; stride > 0; stride >>= 1) {
      if (tid < stride) sh[tid] += sh[tid + stride];
      __syncthreads();
    }
    if (tid == 0) v_cart[A.cart + i] = sh[0];
    __syncthreads();
  }
}

// Given Cartesian aux coefficients c_cart, evaluates potential, field (-grad Phi), and optional Hessian at sites.
template <bool kField, bool kHess>
__global__ LDFT_HIP_BOUNDS(kAuxBlock) void aux_phi_field_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, int nshell, const double* c_cart,
    const double* coords, const double* zetas, int nsites, double* phi_out, double* efield_out, double* hess_out) {
  const int s = static_cast<int>(blockIdx.x);
  if (s >= nsites) return;
  const int tid = static_cast<int>(threadIdx.x);
  const double Cx = coords[3 * s + 0], Cy = coords[3 * s + 1], Cz = coords[3 * s + 2];
  const double zeta = zetas ? zetas[s] : 0.0;
  const double z2 = zeta * zeta;

  constexpr int kMaxF = kHess ? 2 : (kField ? 1 : 0);
  double acc_phi = 0.0;
  double acc_e[3] = {0.0, 0.0, 0.0};
  double acc_h[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  for (int sh_id = tid; sh_id < nshell; sh_id += kAuxBlock) {
    const Shell A = shells[sh_id];
    const int l = A.l, na = ncart(l);
    const int nr = (l + kMaxF) / 2 + 1;

    double c_loc[kMaxCart1];
    double cmax = 0.0;
    for (int i = 0; i < na; ++i) {
      c_loc[i] = c_cart[A.cart + i];
      const double ac = fabs(c_loc[i]);
      if (ac > cmax) cmax = ac;
    }
    if (cmax < 1e-18) continue;

    int pa_x[kMaxCart1], pa_y[kMaxCart1], pa_z[kMaxCart1];
    for (int i = 0; i < na; ++i) cart_powers(l, i, pa_x[i], pa_y[i], pa_z[i]);

    const double AC[3] = {A.center[0] - Cx, A.center[1] - Cy, A.center[2] - Cz};
    const double ac2 = AC[0] * AC[0] + AC[1] * AC[1] + AC[2] * AC[2];

    for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
      const double al = exps[A.prim + ia_];
      const double pref0 = (2.0 * kPi / al) * coefs[A.prim + ia_] * A.fac;
      if (fabs(pref0) * cmax < kPairScreenCut * 1e-2) continue;

      double theta = 1.0, pref = pref0;
      if (zeta > 0.0) {
        theta = z2 / (al + z2);
        pref = pref0 * sqrt(theta);
      }
      const double T = al * theta * ac2;

      for (int r = 0; r < nr; ++r) {
        const double u = theta * rys_value(rys, nr, T, r);
        const double wr = rys_value(rys, nr, T, nr + r);
        double G0[3][kExtMaxL + 1];
        double G1[3][kMaxF >= 1 ? (kExtMaxL + 1) : 1];
        double G2[3][kMaxF >= 2 ? (kExtMaxL + 1) : 1];
        for (int ax = 0; ax < 3; ++ax) {
          eval_aux_axis_1d<kMaxF>(l, al, u, AC[ax], ax == 0 ? wr * pref : 1.0, G0[ax], G1[ax], G2[ax]);
        }
        for (int i = 0; i < na; ++i) {
          const double w = c_loc[i];
          if (w == 0.0) continue;
          const int ix = pa_x[i], iy = pa_y[i], iz = pa_z[i];
          const double v0x = G0[0][ix], v0y = G0[1][iy], v0z = G0[2][iz];
          acc_phi -= w * (v0x * v0y * v0z);
          if constexpr (kField || kHess) {
            const double v1x = G1[0][ix], v1y = G1[1][iy], v1z = G1[2][iz];
            if constexpr (kField) {
              acc_e[0] += w * (v1x * v0y * v0z);
              acc_e[1] += w * (v0x * v1y * v0z);
              acc_e[2] += w * (v0x * v0y * v1z);
            }
            if constexpr (kHess) {
              acc_h[0] -= w * (G2[0][ix] * v0y * v0z);
              acc_h[1] -= w * (v1x * v1y * v0z);
              acc_h[2] -= w * (v1x * v0y * v1z);
              acc_h[3] -= w * (v0x * G2[1][iy] * v0z);
              acc_h[4] -= w * (v0x * v1y * v1z);
              acc_h[5] -= w * (v0x * v0y * G2[2][iz]);
            }
          }
        }
      }
    }
  }

  constexpr int kComp = 1 + (kField ? 3 : 0) + (kHess ? 6 : 0);
  __shared__ double sh[kComp][kAuxBlock];
  int c = 0;
  sh[c++][tid] = acc_phi;
  if constexpr (kField) {
    sh[c++][tid] = acc_e[0];
    sh[c++][tid] = acc_e[1];
    sh[c++][tid] = acc_e[2];
  }
  if constexpr (kHess) {
    for (int k = 0; k < 6; ++k) sh[c++][tid] = acc_h[k];
  }
  __syncthreads();
  for (int stride = kAuxBlock / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < kComp; ++k) sh[k][tid] += sh[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    int k = 0;
    if (phi_out) phi_out[s] = sh[k][0];
    ++k;
    if constexpr (kField) {
      if (efield_out) {
        efield_out[3 * s + 0] = sh[k + 0][0];
        efield_out[3 * s + 1] = sh[k + 1][0];
        efield_out[3 * s + 2] = sh[k + 2][0];
      }
      k += 3;
    }
    if constexpr (kHess) {
      if (hess_out) {
        for (int h = 0; h < 6; ++h) hess_out[6 * s + h] = sh[k + h][0];
      }
    }
  }
}

// Per-aux-shell nuclear gradient of E = -sum_P c_P sum_a [q_a <P|erf/r> + p_a . grad_C <P|erf/r>].
// By single-center translational invariance: grad_A <P|f(r-C)> = -grad_C <P|f(r-C)>, so
//   grad_A (-c_P (q_a <P|f> + p_a . grad_C <P|f>)) = +c_P (q_a grad_C <P|f> + H_C <P|f> p_a).
template <bool kHasDip>
__global__ LDFT_HIP_BOUNDS(kAuxBlock) void aux_grad_shell_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, int nshell, const double* c_cart,
    const double* coords, const double* charges, const double* dipoles, const double* zetas, int nsites,
    double* shell_grad) {
  const int sh_id = static_cast<int>(blockIdx.x);
  if (sh_id >= nshell) return;
  const int tid = static_cast<int>(threadIdx.x);
  const Shell A = shells[sh_id];
  const int l = A.l, na = ncart(l);
  constexpr int kMaxF = kHasDip ? 2 : 1;
  const int nr = (l + kMaxF) / 2 + 1;

  double c_loc[kMaxCart1];
  double cmax = 0.0;
  for (int i = 0; i < na; ++i) {
    c_loc[i] = c_cart[A.cart + i];
    const double ac = fabs(c_loc[i]);
    if (ac > cmax) cmax = ac;
  }

  double g[3] = {0.0, 0.0, 0.0};
  if (cmax >= 1e-18) {
    int pa_x[kMaxCart1], pa_y[kMaxCart1], pa_z[kMaxCart1];
    for (int i = 0; i < na; ++i) cart_powers(l, i, pa_x[i], pa_y[i], pa_z[i]);

    for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
      const double al = exps[A.prim + ia_];
      const double pref0 = (2.0 * kPi / al) * coefs[A.prim + ia_] * A.fac;
      if (fabs(pref0) * cmax < kPairScreenCut * 1e-2) continue;

      for (int s = tid; s < nsites; s += kAuxBlock) {
        const double qa = charges ? charges[s] : 0.0;
        const double px = kHasDip ? dipoles[3 * s + 0] : 0.0;
        const double py = kHasDip ? dipoles[3 * s + 1] : 0.0;
        const double pz = kHasDip ? dipoles[3 * s + 2] : 0.0;
        if (qa == 0.0 && (!kHasDip || (px == 0.0 && py == 0.0 && pz == 0.0))) continue;

        const double AC[3] = {A.center[0] - coords[3 * s + 0], A.center[1] - coords[3 * s + 1],
                              A.center[2] - coords[3 * s + 2]};
        const double ac2 = AC[0] * AC[0] + AC[1] * AC[1] + AC[2] * AC[2];
        const double zeta = zetas ? zetas[s] : 0.0;
        double theta = 1.0, pref = pref0;
        if (zeta > 0.0) {
          const double z2 = zeta * zeta;
          theta = z2 / (al + z2);
          pref = pref0 * sqrt(theta);
        }
        const double T = al * theta * ac2;

        for (int r = 0; r < nr; ++r) {
          const double u = theta * rys_value(rys, nr, T, r);
          const double wr = rys_value(rys, nr, T, nr + r);
          double G0[3][kExtMaxL + 1];
          double G1[3][kExtMaxL + 1];
          double G2[3][kHasDip ? (kExtMaxL + 1) : 1];
          for (int ax = 0; ax < 3; ++ax) {
            eval_aux_axis_1d<kMaxF>(l, al, u, AC[ax], ax == 0 ? wr * pref : 1.0, G0[ax], G1[ax], G2[ax]);
          }
          for (int i = 0; i < na; ++i) {
            const double w = c_loc[i];
            if (w == 0.0) continue;
            const int ix = pa_x[i], iy = pa_y[i], iz = pa_z[i];
            const double v0x = G0[0][ix], v0y = G0[1][iy], v0z = G0[2][iz];
            const double v1x = G1[0][ix], v1y = G1[1][iy], v1z = G1[2][iz];
            g[0] += w * qa * (v1x * v0y * v0z);
            g[1] += w * qa * (v0x * v1y * v0z);
            g[2] += w * qa * (v0x * v0y * v1z);
            if constexpr (kHasDip) {
              const double hxx = G2[0][ix] * v0y * v0z;
              const double hxy = v1x * v1y * v0z;
              const double hxz = v1x * v0y * v1z;
              const double hyy = v0x * G2[1][iy] * v0z;
              const double hyz = v0x * v1y * v1z;
              const double hzz = v0x * v0y * G2[2][iz];
              g[0] += w * (hxx * px + hxy * py + hxz * pz);
              g[1] += w * (hxy * px + hyy * py + hyz * pz);
              g[2] += w * (hxz * px + hyz * py + hzz * pz);
            }
          }
        }
      }
    }
  }

  __shared__ double sh[3][kAuxBlock];
  for (int d = 0; d < 3; ++d) sh[d][tid] = g[d];
  __syncthreads();
  for (int stride = kAuxBlock / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int d = 0; d < 3; ++d) sh[d][tid] += sh[d][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int d = 0; d < 3; ++d) shell_grad[3 * sh_id + d] = sh[d][0];
  }
}

// ========================================================================================================
// 6. Local Gaussian Pauli repulsive wall: V_pauli(r) = sum_a A_a exp(-beta_a |r - R_a|^2)
// ========================================================================================================

constexpr int kPauliWarps = 1;  // 1 warp per block keeps shared memory <= 27 KB even for (i, i) with V+H1

template <bool kNeedV, bool kNeedH1>
__global__ LDFT_HIP_BOUNDS(32 * kPauliWarps) void ext1e_pauli_vmat_giao_kernel(
    const Shell* shells, const double* exps, const double* coefs, const int* pair_a, const int* pair_b, int npair,
    const double* coords, const double* amps, const double* betas, int nsites, double* v_cart, double* h1_cart,
    int ncart_tot) {
  __shared__ double sh_v[kPauliWarps][kNeedV ? kMaxPairEl : 1];
  __shared__ double sh_m[kPauliWarps][kNeedH1 ? 3 : 1][kNeedH1 ? kMaxPairEl : 1];
  __shared__ double sh_i[kPauliWarps][3][kMaxI];

  const int pid = static_cast<int>(blockIdx.x);
  if (pid >= npair) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wib = tid / 32, lane = tid % 32;
  const int sa_idx = pair_a[pid], sb_idx = pair_b[pid];
  const Shell A = shells[sa_idx], B = shells[sb_idx];
  const int la = A.l, lb = B.l, lbt = lb + (kNeedH1 ? 1 : 0);
  const int na = ncart(la), nb = ncart(lb), nel = na * nb;
  const int sb = lbt + 1;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const bool two_center = (ab2 >= 1e-24);
  if (!kNeedV && !two_center) return;
  const double fac = A.fac * B.fac;

  for (int el = lane; el < nel; el += 32) {
    if constexpr (kNeedV) sh_v[wib][el] = 0.0;
    if constexpr (kNeedH1) {
      sh_m[wib][0][el] = 0.0;
      sh_m[wib][1][el] = 0.0;
      sh_m[wib][2][el] = 0.0;
    }
  }
  sync32();

  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_];
    const double ca = coefs[A.prim + ia_];
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double be = exps[B.prim + ib_];
      const double p = al + be;
      const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double inv_p = 1.0 / p;
      const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                           (al * A.center[1] + be * B.center[1]) * inv_p,
                           (al * A.center[2] + be * B.center[2]) * inv_p};

      for (int s = wib; s < nsites; s += kPauliWarps) {
        const double amp = amps[s];
        const double gam = betas[s];
        if (amp == 0.0) continue;
        const double q = p + gam;
        const double inv_q = 1.0 / q;
        const double PC[3] = {P[0] - coords[3 * s + 0], P[1] - coords[3 * s + 1], P[2] - coords[3 * s + 2]};
        const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        const double ex = -p * gam * inv_q * pc2;
        if (ex < -45.0) continue;
        const double pi_q = kPi * inv_q;
        const double pref = amp * kab * exp(ex) * pi_q * sqrt(pi_q);

        if (lane < 3) {
          const int ax = lane;
          const double Qx = (p * P[ax] + gam * coords[3 * s + ax]) * inv_q;
          eval_gauss_1d(la, lbt, Qx - A.center[ax], AB[ax], 0.5 * inv_q, sh_i[wib][ax]);
        }
        sync32();
        for (int el = lane; el < nel; el += 32) {
          const int ia = el / nb, ib = el % nb;
          int ax, ay, az, bx, by, bz;
          cart_powers(la, ia, ax, ay, az);
          cart_powers(lb, ib, bx, by, bz);
          const int ox = ax * sb + bx, oy = ay * sb + by, oz = az * sb + bz;
          const double ix = sh_i[wib][0][ox], iy = sh_i[wib][1][oy], iz = sh_i[wib][2][oz];
          const double v0 = pref * ix * iy * iz;
          if constexpr (kNeedV) sh_v[wib][el] += v0;
          if constexpr (kNeedH1) {
            if (two_center) {
              sh_m[wib][0][el] += pref * sh_i[wib][0][ox + 1] * iy * iz + B.center[0] * v0;
              sh_m[wib][1][el] += pref * ix * sh_i[wib][1][oy + 1] * iz + B.center[1] * v0;
              sh_m[wib][2][el] += pref * ix * iy * sh_i[wib][2][oz + 1] + B.center[2] * v0;
            }
          }
        }
        sync32();
      }
    }
  }

  __syncthreads();
  const bool mirror = (sa_idx != sb_idx);
  const i64 stride = static_cast<i64>(ncart_tot) * ncart_tot;
  for (int el = tid; el < nel; el += 32 * kPauliWarps) {
    const int ia = el / nb, ib = el % nb;
    const i64 fa = A.cart + ia, fb = B.cart + ib;
    const i64 idx_ab = fa * ncart_tot + fb;
    const i64 idx_ba = fb * ncart_tot + fa;
    if constexpr (kNeedV) {
      double v = 0.0;
      for (int w = 0; w < kPauliWarps; ++w) v += sh_v[w][el];
      v_cart[idx_ab] = v;
      if (mirror) v_cart[idx_ba] = v;
    }
    if constexpr (kNeedH1) {
      if (two_center) {
        double mx = 0.0, my = 0.0, mz = 0.0;
        for (int w = 0; w < kPauliWarps; ++w) {
          mx += sh_m[w][0][el];
          my += sh_m[w][1][el];
          mz += sh_m[w][2][el];
        }
        const double hx = 0.5 * (AB[1] * mz - AB[2] * my);
        const double hy = 0.5 * (AB[2] * mx - AB[0] * mz);
        const double hz = 0.5 * (AB[0] * my - AB[1] * mx);
        h1_cart[0 * stride + idx_ab] = hx;
        h1_cart[0 * stride + idx_ba] = -hx;
        h1_cart[1 * stride + idx_ab] = hy;
        h1_cart[1 * stride + idx_ba] = -hy;
        h1_cart[2 * stride + idx_ab] = hz;
        h1_cart[2 * stride + idx_ba] = -hz;
      }
    }
  }
}

__global__ LDFT_HIP_BOUNDS(32 * kGradWarps) void ext1e_pauli_grad_qm_kernel(
    const Shell* shells, const double* exps, const double* coefs, const int* pair_a, const int* pair_b, int npair,
    const double* d_cart, int ncart_tot, const double* coords, const double* amps, const double* betas, int nsites,
    double* pair_grad) {
  __shared__ double sh_i[kGradWarps][3][kMaxI];
  const int pid = static_cast<int>(blockIdx.x);
  if (pid >= npair) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wib = tid / 32, lane = tid % 32;
  const int sa_idx = pair_a[pid], sb_idx = pair_b[pid];
  const Shell A = shells[sa_idx], B = shells[sb_idx];
  const int la = A.l, lb = B.l, lbt = lb + 1;
  const int na = ncart(la), nb = ncart(lb), nel = na * nb;
  const int sb = lbt + 1;
  const double sym_wt = (sa_idx == sb_idx) ? 1.0 : 2.0;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac;

  double gA[3] = {0.0, 0.0, 0.0}, gB[3] = {0.0, 0.0, 0.0};

  for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
    const double al = exps[A.prim + ia_], al2 = 2.0 * al, ca = coefs[A.prim + ia_];
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double be = exps[B.prim + ib_], be2 = 2.0 * be, p = al + be;
      const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double inv_p = 1.0 / p;
      const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                           (al * A.center[1] + be * B.center[1]) * inv_p,
                           (al * A.center[2] + be * B.center[2]) * inv_p};

      for (int s = wib; s < nsites; s += kGradWarps) {
        const double amp = amps[s], gam = betas[s];
        if (amp == 0.0) continue;
        const double q = p + gam, inv_q = 1.0 / q;
        const double PC[3] = {P[0] - coords[3 * s + 0], P[1] - coords[3 * s + 1], P[2] - coords[3 * s + 2]};
        const double ex = -p * gam * inv_q * (PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2]);
        if (ex < -45.0) continue;
        const double pi_q = kPi * inv_q;
        const double pref = amp * kab * exp(ex) * pi_q * sqrt(pi_q);

        if (lane < 3) {
          const int ax = lane;
          const double Qx = (p * P[ax] + gam * coords[3 * s + ax]) * inv_q;
          eval_gauss_1d(la, lbt, Qx - A.center[ax], AB[ax], 0.5 * inv_q, sh_i[wib][ax]);
        }
        sync32();
        for (int el = lane; el < nel; el += 32) {
          const int ia = el / nb, ib = el % nb;
          const double w = sym_wt * pref * d_cart[static_cast<i64>(A.cart + ia) * ncart_tot + (B.cart + ib)];
          if (w == 0.0) continue;
          int a[3], b[3];
          cart_powers(la, ia, a[0], a[1], a[2]);
          cart_powers(lb, ib, b[0], b[1], b[2]);
          const int o[3] = {a[0] * sb + b[0], a[1] * sb + b[1], a[2] * sb + b[2]};
          const double i0[3] = {sh_i[wib][0][o[0]], sh_i[wib][1][o[1]], sh_i[wib][2][o[2]]};
          for (int d = 0; d < 3; ++d) {
            const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
            const double* t0 = sh_i[wib][d];
            const double v_p1 = t0[o[d] + 1];
            const double v_am = a[d] > 0 ? static_cast<double>(a[d]) * t0[o[d] - sb] : 0.0;
            const double v_bm = b[d] > 0 ? static_cast<double>(b[d]) * t0[o[d] - 1] : 0.0;
            const double dA = al2 * (v_p1 - AB[d] * i0[d]) - v_am;
            const double dB = be2 * v_p1 - v_bm;
            gA[d] += w * dA * i0[d1] * i0[d2];
            gB[d] += w * dB * i0[d1] * i0[d2];
          }
        }
        sync32();
      }
    }
  }

  __shared__ double sh_g[6][32 * kGradWarps];
  for (int d = 0; d < 3; ++d) {
    sh_g[d][tid] = gA[d];
    sh_g[3 + d][tid] = gB[d];
  }
  __syncthreads();
  for (int stride = (32 * kGradWarps) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < 6; ++k) sh_g[k][tid] += sh_g[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int k = 0; k < 6; ++k) pair_grad[6 * pid + k] = sh_g[k][0];
  }
}

__global__ LDFT_HIP_BOUNDS(32 * kGradWarps) void ext1e_pauli_grad_mm_kernel(
    const Shell* shells, const double* exps, const double* coefs, const int* pair_a, const int* pair_b, int npair,
    const double* d_cart, int ncart_tot, const double* coords, const double* amps, const double* betas, int nsites,
    double* grad_mm) {
  __shared__ double sh_i[kGradWarps][3][kMaxI];
  const int s = static_cast<int>(blockIdx.x);
  if (s >= nsites) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wib = tid / 32, lane = tid % 32;
  const double Cx = coords[3 * s + 0], Cy = coords[3 * s + 1], Cz = coords[3 * s + 2];
  const double amp = amps[s], gam = betas[s], gam2 = 2.0 * gam;

  double gC[3] = {0.0, 0.0, 0.0};
  if (amp != 0.0) {
    for (int pid = wib; pid < npair; pid += kGradWarps) {
      const int sa_idx = pair_a[pid], sb_idx = pair_b[pid];
      const Shell A = shells[sa_idx], B = shells[sb_idx];
      const int la = A.l, lb = B.l, lbt = lb + 1;
      const int na = ncart(la), nb = ncart(lb), nel = na * nb;
      const int sb = lbt + 1;
      const double sym_wt = (sa_idx == sb_idx) ? 1.0 : 2.0;
      const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
      const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
      const double BC[3] = {B.center[0] - Cx, B.center[1] - Cy, B.center[2] - Cz};
      const double fac = A.fac * B.fac;

      for (int ia_ = 0; ia_ < A.nprim; ++ia_) {
        const double al = exps[A.prim + ia_], ca = coefs[A.prim + ia_];
        for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
          const double be = exps[B.prim + ib_], p = al + be;
          const double kab = exp(-al * be / p * ab2) * ca * coefs[B.prim + ib_] * fac;
          if (fabs(kab) < kPairScreenCut) continue;
          const double inv_p = 1.0 / p;
          const double P[3] = {(al * A.center[0] + be * B.center[0]) * inv_p,
                               (al * A.center[1] + be * B.center[1]) * inv_p,
                               (al * A.center[2] + be * B.center[2]) * inv_p};
          const double q = p + gam, inv_q = 1.0 / q;
          const double PC[3] = {P[0] - Cx, P[1] - Cy, P[2] - Cz};
          const double ex = -p * gam * inv_q * (PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2]);
          if (ex < -45.0) continue;
          const double pi_q = kPi * inv_q;
          const double pref = amp * kab * exp(ex) * pi_q * sqrt(pi_q);

          if (lane < 3) {
            const int ax = lane;
            const double c_ax = (ax == 0) ? Cx : ((ax == 1) ? Cy : Cz);
            const double Qx = (p * P[ax] + gam * c_ax) * inv_q;
            eval_gauss_1d(la, lbt, Qx - A.center[ax], AB[ax], 0.5 * inv_q, sh_i[wib][ax]);
          }
          sync32();
          for (int el = lane; el < nel; el += 32) {
            const int ia = el / nb, ib = el % nb;
            const double w = sym_wt * pref * d_cart[static_cast<i64>(A.cart + ia) * ncart_tot + (B.cart + ib)];
            if (w == 0.0) continue;
            int a[3], b[3];
            cart_powers(la, ia, a[0], a[1], a[2]);
            cart_powers(lb, ib, b[0], b[1], b[2]);
            const int o[3] = {a[0] * sb + b[0], a[1] * sb + b[1], a[2] * sb + b[2]};
            const double i0[3] = {sh_i[wib][0][o[0]], sh_i[wib][1][o[1]], sh_i[wib][2][o[2]]};
            for (int d = 0; d < 3; ++d) {
              const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
              const double dC = gam2 * (sh_i[wib][d][o[d] + 1] + BC[d] * i0[d]);
              gC[d] += w * dC * i0[d1] * i0[d2];
            }
          }
          sync32();
        }
      }
    }
  }

  __shared__ double sh_g[3][32 * kGradWarps];
  for (int d = 0; d < 3; ++d) sh_g[d][tid] = gC[d];
  __syncthreads();
  for (int stride = (32 * kGradWarps) / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int d = 0; d < 3; ++d) sh_g[d][tid] += sh_g[d][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int d = 0; d < 3; ++d) grad_mm[3 * s + d] = sh_g[d][0];
  }
}

// Helper: deterministic zero-atomic reduction of pair_grad (npair x 6) -> grad_out (natm x 3).
void reduce_pair_grad_to_atoms(Device& dev, const int* shell_atom, const int* pair_a, const int* pair_b, int npair,
                               const double* pair_grad, int natm, double* grad_out) {
  reduce_rows_k<3>(
      dev, natm, npair,
      [=] __device__(i64 atm, i64 pid, double* acc) {
        const int a_atm = shell_atom[pair_a[pid]];
        const int b_atm = shell_atom[pair_b[pid]];
        if (a_atm == atm) {
          acc[0] += pair_grad[6 * pid + 0];
          acc[1] += pair_grad[6 * pid + 1];
          acc[2] += pair_grad[6 * pid + 2];
        }
        if (b_atm == atm) {
          acc[0] += pair_grad[6 * pid + 3];
          acc[1] += pair_grad[6 * pid + 4];
          acc[2] += pair_grad[6 * pid + 5];
        }
      },
      grad_out);
}

// ========================================================================================================
// 7. Rectangular overlap, first moments and bra-center derivative between two bases (frozen-orbital projector)
// ========================================================================================================

template <CrossWhat kWhat>
__global__ LDFT_HIP_BOUNDS(32) void ext1e_cross_kernel(const Shell* bra, const double* bexps, const double* bcoefs,
                                                       int nbra, const Shell* ket, const double* kexps,
                                                       const double* kcoefs, int nket, int cart0, int nco, i64 stride,
                                                       double* out) {
  constexpr int kComp = kWhat == CrossWhat::Overlap ? 1 : 3;
  __shared__ double sh_v[kComp][kMaxPairEl];
  __shared__ double sh_i[3][kMaxI];

  const i64 pid = blockIdx.x;
  if (pid >= static_cast<i64>(nbra) * nket) return;
  const int lane = static_cast<int>(threadIdx.x);
  const Shell A = bra[pid % nbra], B = ket[pid / nbra];
  const int la = A.l, lb = B.l;
  const int lat = la + (kWhat == CrossWhat::GradBra ? 1 : 0), lbt = lb + (kWhat == CrossWhat::Moment ? 1 : 0);
  const int na = ncart(la), nb = ncart(lb), nel = na * nb, sb = lbt + 1;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac;
  for (int el = lane; el < nel; el += 32)
    for (int c = 0; c < kComp; ++c) sh_v[c][el] = 0.0;
  __syncthreads();

  for (int i = 0; i < A.nprim; ++i) {
    const double al = bexps[A.prim + i];
    for (int j = 0; j < B.nprim; ++j) {
      const double be = kexps[B.prim + j], p = al + be, inv_p = 1.0 / p;
      const double kab = exp(-al * be * inv_p * ab2) * bcoefs[A.prim + i] * kcoefs[B.prim + j] * fac;
      if (fabs(kab) < kPairScreenCut) continue;
      const double pi_p = kPi * inv_p, pref = kab * pi_p * sqrt(pi_p);
      if (lane < 3) eval_gauss_1d(lat, lbt, -be * inv_p * AB[lane], AB[lane], 0.5 * inv_p, sh_i[lane]);
      __syncthreads();
      for (int el = lane; el < nel; el += 32) {
        int a[3], b[3];
        cart_powers(la, el / nb, a[0], a[1], a[2]);
        cart_powers(lb, el % nb, b[0], b[1], b[2]);
        double s[3];
        for (int x = 0; x < 3; ++x) s[x] = sh_i[x][a[x] * sb + b[x]];
        if constexpr (kWhat == CrossWhat::Overlap) {
          sh_v[0][el] += pref * s[0] * s[1] * s[2];
        } else {
          for (int x = 0; x < 3; ++x) {
            double t;
            if constexpr (kWhat == CrossWhat::Moment) {
              t = sh_i[x][a[x] * sb + b[x] + 1] + B.center[x] * s[x];
            } else {
              t = 2.0 * al * sh_i[x][(a[x] + 1) * sb + b[x]];
              if (a[x] > 0) t -= a[x] * sh_i[x][(a[x] - 1) * sb + b[x]];
            }
            sh_v[x][el] += pref * t * s[(x + 1) % 3] * s[(x + 2) % 3];
          }
        }
      }
      __syncthreads();
    }
  }
  for (int el = lane; el < nel; el += 32) {
    const i64 at = A.cart + el / nb + static_cast<i64>(B.cart - cart0 + el % nb) * nco;
    for (int c = 0; c < kComp; ++c) out[c * stride + at] = sh_v[c][el];
  }
}

}  // namespace

void ext1e_cross(Device& dev, const ExtBasis& orb, const Shell* ket_shells, const double* ket_exps,
                 const double* ket_coefs, int nket_shell, int ncart_ket, CrossWhat what, double* out) {
  if (nket_shell <= 0) return;
  Shell first;
  dev.download(&first, ket_shells, sizeof(Shell));
  const i64 stride = static_cast<i64>(orb.ncart) * ncart_ket;
  const i64 npair = static_cast<i64>(orb.nshell) * nket_shell;
  LDFT_REQUIRE(npair < (i64(1) << 31), "ext1e_cross: too many shell pairs");
  const auto run = [&](auto w) {
    ext1e_cross_kernel<decltype(w)::value><<<static_cast<unsigned>(npair), 32, 0, dev.stream()>>>(
        orb.shells, orb.exps, orb.coefs, orb.nshell, ket_shells, ket_exps, ket_coefs, nket_shell, first.cart,
        orb.ncart, stride, out);
  };
  if (what == CrossWhat::Overlap) run(std::integral_constant<CrossWhat, CrossWhat::Overlap>{});
  else if (what == CrossWhat::Moment) run(std::integral_constant<CrossWhat, CrossWhat::Moment>{});
  else run(std::integral_constant<CrossWhat, CrossWhat::GradBra>{});
  LDFT_CUDA(gpuGetLastError());
}

int build_ext_pairs(const std::vector<Shell>& shells, const std::vector<double>& exps,
                    const std::vector<double>& coefs, bool two_center_only, std::vector<int>& out_a,
                    std::vector<int>& out_b) {
  out_a.clear();
  out_b.clear();
  std::vector<int> big_a, big_b;
  const int nsh = static_cast<int>(shells.size());
  for (int a = 0; a < nsh; ++a) {
    LDFT_REQUIRE(shells[a].l <= kExtMaxL, "gto_ext1e: shell angular momentum " << shells[a].l << " > " << kExtMaxL);
    for (int b = 0; b <= a; ++b) {
      const double dx = shells[a].center[0] - shells[b].center[0];
      const double dy = shells[a].center[1] - shells[b].center[1];
      const double dz = shells[a].center[2] - shells[b].center[2];
      const double ab2 = dx * dx + dy * dy + dz * dz;
      if (two_center_only && ab2 < 1e-24) continue;
      const double fac = std::fabs(shells[a].fac * shells[b].fac);
      bool keep = false;
      for (int i = 0; i < shells[a].nprim && !keep; ++i) {
        const double al = exps[shells[a].prim + i], ca = coefs[shells[a].prim + i];
        for (int j = 0; j < shells[b].nprim; ++j) {
          const double be = exps[shells[b].prim + j], p = al + be;
          const double kab = std::exp(-al * be / p * ab2) * std::fabs(ca * coefs[shells[b].prim + j]) * fac;
          if (kab >= kPairScreenCut) {
            keep = true;
            break;
          }
        }
      }
      if (!keep) continue;
      if (shells[a].l <= kExtFastMaxL && shells[b].l <= kExtFastMaxL) {
        out_a.push_back(a);
        out_b.push_back(b);
      } else {
        big_a.push_back(a);
        big_b.push_back(b);
      }
    }
  }
  const int nsmall = static_cast<int>(out_a.size());
  out_a.insert(out_a.end(), big_a.begin(), big_a.end());
  out_b.insert(out_b.end(), big_b.begin(), big_b.end());
  return nsmall;
}

template <class F>
void dispatch2(bool b1, bool b2, F&& f) {
  using T = std::true_type;
  using N = std::false_type;
  if (b1 && b2) f(T{}, T{});
  else if (b1) f(T{}, N{});
  else if (b2) f(N{}, T{});
  else f(N{}, N{});
}

void ext1e_vmat(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* coords,
                const double* charges, const double* dipoles, const double* zetas, int nsites, double* v_out,
                const double* pauli_amps, const double* pauli_betas) {
  const i64 nn = static_cast<i64>(orb.nsph) * orb.nsph;
  const bool has_pauli = (pauli_amps != nullptr && pauli_betas != nullptr);
  if (nsites <= 0 || pairs.npair <= 0 || (!charges && !dipoles && !has_pauli)) {
    dev.zero(v_out, static_cast<std::size_t>(nn) * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  const int nc = orb.ncart;
  double* v_cart = dev.arena().alloc_zero<double>(static_cast<i64>(nc) * nc);
  const bool has_dip = (dipoles != nullptr);
  dispatch2(has_dip, has_pauli, [&](auto dip, auto pau) {
    constexpr bool kD = decltype(dip)::value, kP = decltype(pau)::value;
    if (pairs.nsmall > 0) {
      ext1e_vmat_small_kernel<kD, kP><<<pairs.nsmall, kVmatSmallBlock, 0, dev.stream()>>>(
          orb.shells, orb.exps, orb.coefs, rys, pairs.a, pairs.b, pairs.nsmall, coords, charges, dipoles, zetas,
          pauli_amps, pauli_betas, nsites, v_cart, nc);
      LDFT_CUDA(gpuGetLastError());
    }
    const int nbig = pairs.npair - pairs.nsmall;
    if (nbig > 0) {
      ext1e_vmat_gen_kernel<kD, kP><<<nbig, 32 * kVmatGenWarps, 0, dev.stream()>>>(
          orb.shells, orb.exps, orb.coefs, rys, pairs.a + pairs.nsmall, pairs.b + pairs.nsmall, nbig, coords, charges,
          dipoles, zetas, pauli_amps, pauli_betas, nsites, v_cart, nc);
      LDFT_CUDA(gpuGetLastError());
    }
  });
  cart_to_sph_mat_rm(dev, orb, v_cart, v_out);
}

namespace {
int multiprocessor_count(const Device& dev) {
  static std::mutex mu;
  static std::map<int, int> cache;
  const std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev.id());
  if (it != cache.end()) return it->second;
  gpuDeviceProp prop{};
  int n = 80;
  if (gpuGetDeviceProperties(&prop, dev.id()) == gpuSuccess && prop.multiProcessorCount > 0) n = prop.multiProcessorCount;
  cache[dev.id()] = n;
  return n;
}

void phi_field_impl(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys,
                    const double* dm_sph, const double* coords, const double* widths_zeta, const double* site_zetas,
                    int nwidths, int nsites, double* phi_out, double* efield_out, double* hess_out) {
  LDFT_REQUIRE(nwidths >= 1 && nwidths <= kPhiMaxWidths,
               "ext1e_phi_field_multi: 1.." << kPhiMaxWidths << " widths supported, got " << nwidths);
  if (nsites <= 0) return;
  if (!phi_out && !efield_out && !hess_out) return;
  const i64 nw_n = static_cast<i64>(nwidths) * nsites;
  if (!pairs.nsmall) {
    if (phi_out) dev.zero(phi_out, static_cast<std::size_t>(nw_n) * sizeof(double));
    if (efield_out) dev.zero(efield_out, static_cast<std::size_t>(nw_n) * 3 * sizeof(double));
    if (hess_out) dev.zero(hess_out, static_cast<std::size_t>(nw_n) * 6 * sizeof(double));
  }
  if (pairs.npair <= 0) return;

  ArenaScope sc(dev.arena());
  const int nc = orb.ncart;
  double* d_cart = dev.arena().alloc<double>(static_cast<i64>(nc) * nc);
  sph_to_cart_mat(dev, orb, dm_sph, d_cart);
  const bool need_e = (efield_out != nullptr);
  const bool need_h = (hess_out != nullptr);

  PhiWidths zw{};
  for (int w = 0; w < nwidths; ++w) zw.z[w] = widths_zeta ? widths_zeta[w] : 0.0;

  if (pairs.nsmall > 0) {
    // Enough blocks to fill the GPU: site tiles x pair chunks (each chunk >= 8 pairs).
    const int tiles = (nsites + kPhiMultiBlock - 1) / kPhiMultiBlock;
    const int want = std::max(1, (8 * multiprocessor_count(dev)) / tiles);
    const int ncomp = 1 + (need_e ? 3 : 0) + (need_h ? 6 : 0);
    const i64 chunk_stride = nw_n * ncomp;
    auto& ar = dev.arena();
    const std::size_t start = (ar.used() + 255) & ~std::size_t(255);
    const std::size_t room = ar.capacity() > start ? ar.capacity() - start : 0;
    const int limit = std::min<std::size_t>(want, room / (sizeof(double) * chunk_stride));
    const int nchunk = std::max(1, std::min(limit, (pairs.nsmall + 7) / 8));
    const int chunk = (pairs.nsmall + nchunk - 1) / nchunk;
    const int nch = (pairs.nsmall + chunk - 1) / chunk;
    const dim3 grid(tiles, nch);
    double* part = nch > 1 ? ar.alloc<double>(nch * chunk_stride) : nullptr;
    auto launch = [&](auto fld, auto hes, auto nwc) {
      constexpr bool kF = decltype(fld)::value, kH = decltype(hes)::value;
      constexpr int kNW = decltype(nwc)::value;
      ext1e_phi_multi_small_kernel<kF, kH, kNW><<<grid, kPhiMultiBlock, 0, dev.stream()>>>(
          orb.shells, orb.exps, orb.coefs, rys, pairs.a, pairs.b, pairs.nsmall, chunk, d_cart, nc, coords, zw,
          site_zetas, nsites, part, phi_out, efield_out, hess_out);
    };
    auto by_width = [&](auto fld, auto hes) {
      switch (nwidths) {
        case 1: launch(fld, hes, std::integral_constant<int, 1>{}); break;
        case 2: launch(fld, hes, std::integral_constant<int, 2>{}); break;
        case 3: launch(fld, hes, std::integral_constant<int, 3>{}); break;
        default: launch(fld, hes, std::integral_constant<int, 4>{}); break;
      }
    };
    // kHess implies the first derivatives are computed anyway; only the field flag can be dropped.
    dispatch2(need_e, need_h, by_width);
    LDFT_CUDA(gpuGetLastError());

    // Fixed-order sum over pair chunks into the (width-major) outputs.
    double* ph = phi_out;
    double* ef = efield_out;
    double* hs = hess_out;
    const bool e_on = need_e, h_on = need_h;
    if (part) parallel_for(dev, nw_n, [=] __device__(i64 o) {
      double acc[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (int k = 0; k < nch; ++k) {
        const double* src = part + k * chunk_stride + o * ncomp;
        for (int c = 0; c < ncomp; ++c) acc[c] += src[c];
      }
      int c = 0;
      if (ph) ph[o] = acc[0];
      ++c;
      if (e_on) {
        if (ef) {
          for (int i = 0; i < 3; ++i) ef[3 * o + i] = acc[c + i];
        }
        c += 3;
      }
      if (h_on && hs) {
        for (int i = 0; i < 6; ++i) hs[6 * o + i] = acc[c + i];
      }
    });
  }

  const int nbig = pairs.npair - pairs.nsmall;
  if (nbig > 0) {
    for (int w = 0; w < nwidths; ++w) {
      const i64 o = static_cast<i64>(w) * nsites;
      double* ph = phi_out ? phi_out + o : nullptr;
      double* ef = efield_out ? efield_out + 3 * o : nullptr;
      double* hs = hess_out ? hess_out + 6 * o : nullptr;
      dispatch2(need_e, need_h, [&](auto fld, auto hes) {
        constexpr bool kF = decltype(fld)::value, kH = decltype(hes)::value;
        ext1e_phi_gen_add_kernel<kF, kH><<<nsites, 32 * kPhiGenWarps, 0, dev.stream()>>>(
            orb.shells, orb.exps, orb.coefs, rys, pairs.a + pairs.nsmall, pairs.b + pairs.nsmall, nbig, d_cart, nc,
            coords, site_zetas, zw.z[w], nsites, ph, ef, hs);
      });
      LDFT_CUDA(gpuGetLastError());
    }
  }
}
}  // namespace

void ext1e_phi_field(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* dm_sph,
                     const double* coords, const double* zetas, int nsites, double* phi_out, double* efield_out,
                     double* hess_out) {
  phi_field_impl(dev, orb, pairs, rys, dm_sph, coords, nullptr, zetas, 1, nsites, phi_out, efield_out, hess_out);
}

void ext1e_phi_field_multi(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys,
                           const double* dm_sph, const double* coords, const double* widths_zeta, int nwidths,
                           int nsites, double* phi_out, double* efield_out, double* hess_out) {
  phi_field_impl(dev, orb, pairs, rys, dm_sph, coords, widths_zeta, nullptr, nwidths, nsites, phi_out, efield_out,
                 hess_out);
}

void ext1e_giao_h1(Device& dev, const ExtBasis& orb, const ExtPairs& pairs_2c, const double* rys, const double* coords,
                   const double* charges, const double* dipoles, const double* zetas, int nsites, double* h1_out,
                   const double* pauli_amps, const double* pauli_betas) {
  const i64 nn = static_cast<i64>(orb.nsph) * orb.nsph;
  const bool has_pauli = (pauli_amps != nullptr && pauli_betas != nullptr);
  if (nsites <= 0 || pairs_2c.npair <= 0 || (!charges && !dipoles && !has_pauli)) {
    dev.zero(h1_out, static_cast<std::size_t>(3 * nn) * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  const int nc = orb.ncart;
  const i64 ncc = static_cast<i64>(nc) * nc;
  double* h1_cart = dev.arena().alloc_zero<double>(3 * ncc);
  dispatch2(dipoles != nullptr, has_pauli, [&](auto dip, auto pau) {
    constexpr bool kD = decltype(dip)::value, kP = decltype(pau)::value;
    const int nsmall = pairs_2c.nsmall, nbig = pairs_2c.npair - nsmall;
    if (nsmall > 0)
      ext1e_giao_small_kernel<kD, kP><<<nsmall, kVmatSmallBlock, 0, dev.stream()>>>(
          orb.shells, orb.exps, orb.coefs, rys, pairs_2c.a, pairs_2c.b, nsmall, coords, charges, dipoles, zetas,
          pauli_amps, pauli_betas, nsites, h1_cart, nc);
    LDFT_CUDA(gpuGetLastError());
    if (nbig > 0)
      ext1e_giao_kernel<kD, kP><<<nbig, 32 * kGiaoWarps, 0, dev.stream()>>>(
          orb.shells, orb.exps, orb.coefs, rys, pairs_2c.a + nsmall, pairs_2c.b + nsmall, nbig, coords, charges,
          dipoles, zetas, pauli_amps, pauli_betas, nsites, h1_cart, nc);
  });
  LDFT_CUDA(gpuGetLastError());
  for (int x = 0; x < 3; ++x) {
    cart_to_sph_mat_rm(dev, orb, h1_cart + x * ncc, h1_out + x * nn);
  }
}

void ext1e_grad_qm(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* rys, const double* dm_sph,
                   const double* coords, const double* charges, const double* dipoles, const double* zetas, int nsites,
                   int natm, double* grad_out, const double* pauli_amps, const double* pauli_betas) {
  LDFT_REQUIRE(orb.shell_atom != nullptr, "ext1e_grad_qm: orb.shell_atom is required");
  if (natm <= 0) return;
  const bool has_pauli = (pauli_amps != nullptr && pauli_betas != nullptr);
  if (nsites <= 0 || pairs.npair <= 0 || (!charges && !dipoles && !has_pauli)) {
    dev.zero(grad_out, static_cast<std::size_t>(natm) * 3 * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  const int nc = orb.ncart;
  double* d_cart = dev.arena().alloc<double>(static_cast<i64>(nc) * nc);
  sph_to_cart_mat(dev, orb, dm_sph, d_cart);

  double* pair_grad = dev.arena().alloc<double>(static_cast<i64>(pairs.npair) * 6);
  dispatch2(dipoles != nullptr, has_pauli, [&](auto dip, auto pau) {
    constexpr bool kD = decltype(dip)::value, kP = decltype(pau)::value;
    ext1e_grad_qm_pair_kernel<kD, kP><<<pairs.npair, 32 * kGradWarps, 0, dev.stream()>>>(
        orb.shells, orb.exps, orb.coefs, rys, pairs.a, pairs.b, pairs.npair, d_cart, nc, coords, charges, dipoles,
        zetas, pauli_amps, pauli_betas, nsites, pair_grad);
  });
  LDFT_CUDA(gpuGetLastError());
  reduce_pair_grad_to_atoms(dev, orb.shell_atom, pairs.a, pairs.b, pairs.npair, pair_grad, natm, grad_out);
}

void aux_v_from_sites(Device& dev, const ExtBasis& aux, const double* rys, const double* coords, const double* charges,
                      const double* dipoles, const double* zetas, int nsites, double* v_aux_out) {
  if (aux.nsph <= 0) return;
  if (nsites <= 0 || aux.nshell <= 0 || (!charges && !dipoles)) {
    dev.zero(v_aux_out, static_cast<std::size_t>(aux.nsph) * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  double* v_cart = dev.arena().alloc_zero<double>(aux.ncart);
  if (dipoles != nullptr) {
    aux_v_from_sites_kernel<true><<<aux.nshell, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, coords, charges, dipoles, zetas, nsites, v_cart);
  } else {
    aux_v_from_sites_kernel<false><<<aux.nshell, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, coords, charges, dipoles, zetas, nsites, v_cart);
  }
  LDFT_CUDA(gpuGetLastError());
  dgemm1(dev, 'T', 'N', aux.nsph, 1, aux.ncart, 1.0, aux.c2s, aux.ncart, v_cart, aux.ncart, 0.0, v_aux_out, aux.nsph);
}

void aux_eval_phi_field(Device& dev, const ExtBasis& aux, const double* rys, const double* c_aux, const double* coords,
                        const double* zetas, int nsites, double* phi_out, double* efield_out, double* hess_out) {
  if (nsites <= 0) return;
  if (!phi_out && !efield_out && !hess_out) return;
  if (aux.nshell <= 0 || aux.nsph <= 0) {
    if (phi_out) dev.zero(phi_out, static_cast<std::size_t>(nsites) * sizeof(double));
    if (efield_out) dev.zero(efield_out, static_cast<std::size_t>(nsites) * 3 * sizeof(double));
    if (hess_out) dev.zero(hess_out, static_cast<std::size_t>(nsites) * 6 * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  double* c_cart = dev.arena().alloc<double>(aux.ncart);
  dgemm1(dev, 'N', 'N', aux.ncart, 1, aux.nsph, 1.0, aux.c2s, aux.ncart, c_aux, aux.nsph, 0.0, c_cart, aux.ncart);

  const bool need_e = (efield_out != nullptr);
  const bool need_h = (hess_out != nullptr);
  if (need_h && need_e) {
    aux_phi_field_kernel<true, true><<<nsites, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, c_cart, coords, zetas, nsites, phi_out, efield_out,
        hess_out);
  } else if (need_h) {
    aux_phi_field_kernel<false, true><<<nsites, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, c_cart, coords, zetas, nsites, phi_out, efield_out,
        hess_out);
  } else if (need_e) {
    aux_phi_field_kernel<true, false><<<nsites, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, c_cart, coords, zetas, nsites, phi_out, efield_out,
        hess_out);
  } else {
    aux_phi_field_kernel<false, false><<<nsites, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, c_cart, coords, zetas, nsites, phi_out, efield_out,
        hess_out);
  }
  LDFT_CUDA(gpuGetLastError());
}

void aux_grad_qm_from_sites(Device& dev, const ExtBasis& aux, const double* rys, const double* c_aux,
                            const double* coords, const double* charges, const double* dipoles, const double* zetas,
                            int nsites, int natm, double* grad_out) {
  LDFT_REQUIRE(aux.shell_atom != nullptr, "aux_grad_qm_from_sites: aux.shell_atom is required");
  if (natm <= 0) return;
  if (nsites <= 0 || aux.nshell <= 0 || (!charges && !dipoles)) {
    dev.zero(grad_out, static_cast<std::size_t>(natm) * 3 * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  double* c_cart = dev.arena().alloc<double>(aux.ncart);
  dgemm1(dev, 'N', 'N', aux.ncart, 1, aux.nsph, 1.0, aux.c2s, aux.ncart, c_aux, aux.nsph, 0.0, c_cart, aux.ncart);
  double* sh_grad = dev.arena().alloc<double>(static_cast<i64>(aux.nshell) * 3);
  if (dipoles != nullptr) {
    aux_grad_shell_kernel<true><<<aux.nshell, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, c_cart, coords, charges, dipoles, zetas, nsites, sh_grad);
  } else {
    aux_grad_shell_kernel<false><<<aux.nshell, kAuxBlock, 0, dev.stream()>>>(
        aux.shells, aux.exps, aux.coefs, rys, aux.nshell, c_cart, coords, charges, dipoles, zetas, nsites, sh_grad);
  }
  LDFT_CUDA(gpuGetLastError());
  const int* sat = aux.shell_atom;
  reduce_rows_k<3>(
      dev, natm, aux.nshell,
      [=] __device__(i64 atm, i64 sh, double* acc) {
        if (sat[sh] == atm) {
          acc[0] += sh_grad[3 * sh + 0];
          acc[1] += sh_grad[3 * sh + 1];
          acc[2] += sh_grad[3 * sh + 2];
        }
      },
      grad_out);
}

void ext1e_pauli_vmat_giao(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* coords,
                           const double* amps, const double* betas, int nsites, double* v_out, double* h1_out) {
  const i64 nn = static_cast<i64>(orb.nsph) * orb.nsph;
  if (!v_out && !h1_out) return;
  if (nsites <= 0 || pairs.npair <= 0) {
    if (v_out) dev.zero(v_out, static_cast<std::size_t>(nn) * sizeof(double));
    if (h1_out) dev.zero(h1_out, static_cast<std::size_t>(3 * nn) * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  const int nc = orb.ncart;
  const i64 ncc = static_cast<i64>(nc) * nc;
  double* v_cart = v_out ? dev.arena().alloc_zero<double>(ncc) : nullptr;
  double* h1_cart = h1_out ? dev.arena().alloc_zero<double>(3 * ncc) : nullptr;
  if (v_out && h1_out) {
    ext1e_pauli_vmat_giao_kernel<true, true><<<pairs.npair, 32 * kPauliWarps, 0, dev.stream()>>>(
        orb.shells, orb.exps, orb.coefs, pairs.a, pairs.b, pairs.npair, coords, amps, betas, nsites, v_cart, h1_cart,
        nc);
  } else if (v_out) {
    ext1e_pauli_vmat_giao_kernel<true, false><<<pairs.npair, 32 * kPauliWarps, 0, dev.stream()>>>(
        orb.shells, orb.exps, orb.coefs, pairs.a, pairs.b, pairs.npair, coords, amps, betas, nsites, v_cart, h1_cart,
        nc);
  } else {
    ext1e_pauli_vmat_giao_kernel<false, true><<<pairs.npair, 32 * kPauliWarps, 0, dev.stream()>>>(
        orb.shells, orb.exps, orb.coefs, pairs.a, pairs.b, pairs.npair, coords, amps, betas, nsites, v_cart, h1_cart,
        nc);
  }
  LDFT_CUDA(gpuGetLastError());
  if (v_out) cart_to_sph_mat_rm(dev, orb, v_cart, v_out);
  if (h1_out) {
    for (int x = 0; x < 3; ++x) cart_to_sph_mat_rm(dev, orb, h1_cart + x * ncc, h1_out + x * nn);
  }
}

void ext1e_pauli_grad(Device& dev, const ExtBasis& orb, const ExtPairs& pairs, const double* dm_sph,
                      const double* coords, const double* amps, const double* betas, int nsites, int natm,
                      double* grad_qm_out, double* grad_mm_out) {
  if (!grad_qm_out && !grad_mm_out) return;
  if (nsites <= 0 || pairs.npair <= 0) {
    if (grad_qm_out && natm > 0) dev.zero(grad_qm_out, static_cast<std::size_t>(natm) * 3 * sizeof(double));
    if (grad_mm_out && nsites > 0) dev.zero(grad_mm_out, static_cast<std::size_t>(nsites) * 3 * sizeof(double));
    return;
  }
  ArenaScope sc(dev.arena());
  const int nc = orb.ncart;
  double* d_cart = dev.arena().alloc<double>(static_cast<i64>(nc) * nc);
  sph_to_cart_mat(dev, orb, dm_sph, d_cart);

  if (grad_qm_out && natm > 0) {
    LDFT_REQUIRE(orb.shell_atom != nullptr, "ext1e_pauli_grad: orb.shell_atom is required");
    double* pair_grad = dev.arena().alloc<double>(static_cast<i64>(pairs.npair) * 6);
    ext1e_pauli_grad_qm_kernel<<<pairs.npair, 32 * kGradWarps, 0, dev.stream()>>>(
        orb.shells, orb.exps, orb.coefs, pairs.a, pairs.b, pairs.npair, d_cart, nc, coords, amps, betas, nsites,
        pair_grad);
    LDFT_CUDA(gpuGetLastError());
    reduce_pair_grad_to_atoms(dev, orb.shell_atom, pairs.a, pairs.b, pairs.npair, pair_grad, natm, grad_qm_out);
  }
  if (grad_mm_out) {
    ext1e_pauli_grad_mm_kernel<<<nsites, 32 * kGradWarps, 0, dev.stream()>>>(
        orb.shells, orb.exps, orb.coefs, pairs.a, pairs.b, pairs.npair, d_cart, nc, coords, amps, betas, nsites,
        grad_mm_out);
    LDFT_CUDA(gpuGetLastError());
  }
}

}  // namespace ldft::gto
