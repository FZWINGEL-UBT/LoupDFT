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
// One warp per shell triple. Per primitive triple the lanes evaluate the 2n Rys values; per root, lanes 0-2
// run the vertical recurrence of one axis each into shared G(e, f) (the x table carries the weight), all
// lanes transfer to I(a, b, f) = sum_k binom(b, k) (A - B)^(b - k) G(a + k, f), and each lane accumulates its
// Cartesian elements as Ix Iy Iz (three shared loads).
#include "numerics/gto_coulomb.hpp"

#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "numerics/gto_rys.cuh"

namespace ldft::gto {
namespace {

constexpr int kPerLane = 16;
constexpr int kWarps = 2;  // per block
constexpr int kG = (kMaxLPair + 1) * (kMaxLAux + 1);  // G(e, f) of one axis
constexpr int kI = 49 * (kMaxLAux + 1);               // I(a, b, f) of one axis: (la + 1)(lb + 1) <= 49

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

__global__ __launch_bounds__(32 * kWarps) void coulomb_3c_kernel(const Shell* shells, const double* exps,
                                                                 const double* coefs, const double* rys,
                                                                 const Triple* triples, int ntriples, double* out,
                                                                 i64 sa, i64 sb, i64 sc, bool mirror) {
  __shared__ double sh_rw[kWarps][2 * kRysMaxRoots];
  __shared__ double sh_g[kWarps][3][kG];
  __shared__ double sh_i[kWarps][3][kI];
  const int wib = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int t = blockIdx.x * kWarps + wib;
  if (t >= ntriples) return;
  const Triple tr = triples[t];
  const Shell A = shells[tr.a], B = shells[tr.b], C = shells[tr.c];
  const int la = A.l, lb = B.l, lc = C.l;
  const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nel = na * nb * nc;
  const int nr = (la + lb + lc) / 2 + 1;
  const int E = la + lb, ldg = E + 1;              // G[e + ldg f]
  const int sa1 = la + 1, sab = sa1 * (lb + 1);    // I[a + sa1 b + sab f]
  const int ni = sab * (lc + 1);
  double* rw = sh_rw[wib];
  double(*G)[kG] = sh_g[wib];
  double(*I)[kI] = sh_i[wib];
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac * C.fac;
  for (int e0 = 0; e0 < nel; e0 += 32 * kPerLane) {
    double acc[kPerLane];
    int off[kPerLane];  // three 10-bit table offsets
    for (int s = 0; s < kPerLane; ++s) {
      acc[s] = 0.0;
      off[s] = 0;
      const int e = e0 + lane + 32 * s;
      if (e >= nel) continue;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      int pa[3], pb[3], pc[3];
      cart_powers(la, ia, pa[0], pa[1], pa[2]);
      cart_powers(lb, ib, pb[0], pb[1], pb[2]);
      cart_powers(lc, ic, pc[0], pc[1], pc[2]);
      for (int x = 0; x < 3; ++x) off[s] |= (pa[x] + sa1 * pb[x] + sab * pc[x]) << (10 * x);
    }
    for (int ia_ = 0; ia_ < A.nprim; ++ia_)
      for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
        const double al = exps[A.prim + ia_], be = exps[B.prim + ib_], p = al + be;
        const double kab = exp(-al * be / p * ab2) * coefs[A.prim + ia_] * coefs[B.prim + ib_];
        double P[3], PA[3];
        for (int x = 0; x < 3; ++x) {
          P[x] = (al * A.center[x] + be * B.center[x]) / p;
          PA[x] = P[x] - A.center[x];
        }
        for (int ic_ = 0; ic_ < C.nprim; ++ic_) {
          const double q = exps[C.prim + ic_];
          double PC[3], pc2 = 0.0;
          for (int x = 0; x < 3; ++x) {
            PC[x] = P[x] - C.center[x];
            pc2 += PC[x] * PC[x];
          }
          const double rho = p * q / (p + q), T = rho * pc2;
          const double pref = 2.0 * 17.493418327624862 / (p * q * sqrt(p + q)) * kab * coefs[C.prim + ic_] * fac;
          __syncwarp();
          if (lane < 2 * nr) rw[lane] = rys_value(rys, nr, T, lane);
          __syncwarp();
          for (int r = 0; r < nr; ++r) {
            const double u = rw[r];
            if (lane < 3) {  // vertical recurrence of axis `lane`
              const int x = lane;
              const double b00 = 0.5 * u / (p + q), b10 = 0.5 * (1.0 - rho * u / p) / p,
                           b01 = 0.5 * (1.0 - rho * u / q) / q;
              const double c00 = PA[x] - rho / p * u * PC[x], c00p = rho / q * u * PC[x];
              double* g = G[x];
              g[0] = x == 0 ? rw[nr + r] * pref : 1.0;
              if (E >= 1) g[1] = c00 * g[0];
              for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + e * b10 * g[e - 1];
              for (int f = 0; f < lc; ++f) {
                const double* cur = g + ldg * f;
                const double* prv = g + ldg * (f - 1);
                double* nxt = g + ldg * (f + 1);
                for (int e = 0; e <= E; ++e) {
                  double v = c00p * cur[e];
                  if (f) v += f * b01 * prv[e];
                  if (e) v += e * b00 * cur[e - 1];
                  nxt[e] = v;
                }
              }
            }
            __syncwarp();
            for (int k = lane; k < 3 * ni; k += 32) {  // transfer to b
              const int x = k / ni, j = k % ni;
              const int a = j % sa1, b = (j / sa1) % (lb + 1), f = j / sab;
              const double* g = G[x] + ldg * f + a;
              const double d = AB[x];
              double s = 0.0, binom = 1.0, pw = 1.0;
              for (int kk = b; kk >= 0; --kk) {
                s += binom * pw * g[kk];
                binom = binom * kk / (b - kk + 1);
                pw *= d;
              }
              I[x][j] = s;
            }
            __syncwarp();
            for (int s = 0; s < kPerLane; ++s) {
              if (e0 + lane + 32 * s >= nel) break;
              const int o = off[s];
              acc[s] += I[0][o & 1023] * I[1][(o >> 10) & 1023] * I[2][o >> 20];
            }
            __syncwarp();
          }
        }
      }
    for (int s = 0; s < kPerLane; ++s) {
      const int e = e0 + lane + 32 * s;
      if (e >= nel) break;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      const i64 fa = A.cart + ia, fb = B.cart + ib, fc = C.cart + ic;
      out[fa * sa + fb * sb + fc * sc] = acc[s];
      if (mirror) out[fb * sa + fa * sb + fc * sc] = acc[s];
    }
  }
}

}  // namespace

void coulomb_3c(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                const Triple* triples, int ntriples, double* out, i64 sa, i64 sb, i64 sc, bool mirror_ab) {
  if (ntriples <= 0) return;
  const int blocks = (ntriples + kWarps - 1) / kWarps;
  coulomb_3c_kernel<<<blocks, 32 * kWarps, 0, dev.stream()>>>(shells, exps, coefs, rys, triples, ntriples, out, sa, sb,
                                                              sc, mirror_ab);
  LDFT_CUDA(gpuGetLastError());
}

}  // namespace ldft::gto
