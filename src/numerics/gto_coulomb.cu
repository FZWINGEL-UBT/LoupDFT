// Layer 1 (numerics): Coulomb integrals by Rys quadrature (gto_coulomb.hpp).
//
// For primitives a (alpha, A), b (beta, B), c (gamma, C): p = alpha + beta, P = (alpha A + beta B) / p,
// q = gamma, rho = p q / (p + q), T = rho |P - C|^2,
//   (ab|c) = 2 pi^(5/2) / (p q sqrt(p + q)) exp(-alpha beta / p |A - B|^2) sum_r w_r Ix(r) Iy(r) Iz(r),
// the 1-D factors from the vertical recurrences in u = x_r (Rys, Dupuis and King, JCP 65, 111 (1976)):
//   G(e+1, 0) = C00 G(e, 0) + e B10 G(e-1, 0),
//   G(e, f+1) = C00' G(e, f) + f B01 G(e, f-1) + e B00 G(e-1, f),
//   C00 = (P - A) - (rho / p) u (P - C), C00' = (rho / q) u (P - C), B00 = u / (2 (p + q)),
//   B10 = (1 - rho u / p) / (2 p), B01 = (1 - rho u / q) / (2 q),
// and the transfer to b in closed form: I(a, b) = sum_k binom(b, k) (A - B)^(b - k) G(a + k, f).
// One warp per shell triple: the lanes evaluate the 2n Rys values of a primitive triple together, then each
// lane accumulates its own Cartesian components (chunks of 32 x kPerLane).
#include "numerics/gto_coulomb.hpp"

#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "numerics/gto_rys.cuh"

namespace ldft::gto {
namespace {

constexpr int kPerLane = 8;
constexpr int kWarps = 4;  // per block

LDFT_HD inline int ncart(int l) { return (l + 1) * (l + 2) / 2; }

// Exponents (i, j, k) of Cartesian component m of shell l (i descending, then j).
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

__device__ double axis_integral(int a, int b, int c, double ab, double c00, double c00p, double b00, double b10,
                                double b01) {
  const int E = a + b;
  double prev[kMaxLPair + 1], cur[kMaxLPair + 1];
  cur[0] = 1.0;
  if (E >= 1) cur[1] = c00;
  for (int e = 1; e < E; ++e) cur[e + 1] = c00 * cur[e] + e * b10 * cur[e - 1];
  for (int f = 0; f < c; ++f) {
    double nxt[kMaxLPair + 1];
    for (int e = 0; e <= E; ++e) {
      double v = c00p * cur[e];
      if (f) v += f * b01 * prev[e];
      if (e) v += e * b00 * cur[e - 1];
      nxt[e] = v;
    }
    for (int e = 0; e <= E; ++e) {
      prev[e] = cur[e];
      cur[e] = nxt[e];
    }
  }
  // transfer to b
  double s = 0.0, binom = 1.0, pw = 1.0;
  for (int k = b; k >= 0; --k) {  // term k: binom(b, k) ab^(b - k) cur[a + k]
    s += binom * pw * cur[a + k];
    binom = binom * k / (b - k + 1);
    pw *= ab;
  }
  return s;
}

__global__ __launch_bounds__(32 * kWarps) void coulomb_3c_kernel(const Shell* shells, const double* exps,
                                                                 const double* coefs, const double* rys,
                                                                 const Triple* triples, int ntriples, double* out,
                                                                 i64 ldb, i64 ldc) {
  __shared__ double roots[kWarps][2 * kRysMaxRoots];
  const int wib = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int t = blockIdx.x * kWarps + wib;
  if (t >= ntriples) return;
  const Triple tr = triples[t];
  const Shell A = shells[tr.a], B = shells[tr.b], C = shells[tr.c];
  const int na = ncart(A.l), nb = ncart(B.l), nc = ncart(C.l), nel = na * nb * nc;
  const int nr = (A.l + B.l + C.l) / 2 + 1;
  double* rw = roots[wib];
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac * C.fac;
  for (int e0 = 0; e0 < nel; e0 += 32 * kPerLane) {
    double acc[kPerLane];
    int pw[kPerLane][9];
    for (int s = 0; s < kPerLane; ++s) {
      acc[s] = 0.0;
      const int e = e0 + lane + 32 * s;
      if (e >= nel) continue;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      cart_powers(A.l, ia, pw[s][0], pw[s][1], pw[s][2]);
      cart_powers(B.l, ib, pw[s][3], pw[s][4], pw[s][5]);
      cart_powers(C.l, ic, pw[s][6], pw[s][7], pw[s][8]);
    }
    for (int pa = 0; pa < A.nprim; ++pa)
      for (int pb = 0; pb < B.nprim; ++pb) {
        const double al = exps[A.prim + pa], be = exps[B.prim + pb], p = al + be;
        const double kab = exp(-al * be / p * ab2) * coefs[A.prim + pa] * coefs[B.prim + pb];
        double P[3], PA[3];
        for (int x = 0; x < 3; ++x) {
          P[x] = (al * A.center[x] + be * B.center[x]) / p;
          PA[x] = P[x] - A.center[x];
        }
        for (int pc = 0; pc < C.nprim; ++pc) {
          const double q = exps[C.prim + pc];
          double PC[3], pc2 = 0.0;
          for (int x = 0; x < 3; ++x) {
            PC[x] = P[x] - C.center[x];
            pc2 += PC[x] * PC[x];
          }
          const double rho = p * q / (p + q), T = rho * pc2;
          const double pref = 2.0 * 17.493418327624862 / (p * q * sqrt(p + q)) * kab * coefs[C.prim + pc] * fac;
          __syncwarp();
          if (lane < 2 * nr) rw[lane] = rys_value(rys, nr, T, lane);
          __syncwarp();
          for (int r = 0; r < nr; ++r) {
            const double u = rw[r], w = rw[nr + r] * pref;
            const double b00 = 0.5 * u / (p + q), b10 = 0.5 * (1.0 - rho * u / p) / p,
                         b01 = 0.5 * (1.0 - rho * u / q) / q;
            double c00[3], c00p[3];
            for (int x = 0; x < 3; ++x) {
              c00[x] = PA[x] - rho / p * u * PC[x];
              c00p[x] = rho / q * u * PC[x];
            }
            for (int s = 0; s < kPerLane; ++s) {
              if (e0 + lane + 32 * s >= nel) break;
              double v = w;
              for (int x = 0; x < 3; ++x)
                v *= axis_integral(pw[s][x], pw[s][3 + x], pw[s][6 + x], AB[x], c00[x], c00p[x], b00, b10, b01);
              acc[s] += v;
            }
          }
        }
      }
    for (int s = 0; s < kPerLane; ++s) {
      const int e = e0 + lane + 32 * s;
      if (e >= nel) break;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      out[(static_cast<i64>(A.cart + ia) * ldb + (B.cart + ib)) * ldc + (C.cart + ic)] = acc[s];
    }
  }
}

}  // namespace

void coulomb_3c(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                const Triple* triples, int ntriples, double* out, i64 ldb, i64 ldc) {
  if (ntriples <= 0) return;
  const int blocks = (ntriples + kWarps - 1) / kWarps;
  coulomb_3c_kernel<<<blocks, 32 * kWarps, 0, dev.stream()>>>(shells, exps, coefs, rys, triples, ntriples, out, ldb,
                                                              ldc);
  LDFT_CUDA(gpuGetLastError());
}

}  // namespace ldft::gto
