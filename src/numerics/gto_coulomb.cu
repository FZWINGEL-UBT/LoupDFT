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

#include <algorithm>

#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "numerics/gto_rys.cuh"

namespace ldft::gto {
namespace {

constexpr int kPerLane = 16;  // the dipole kernel: 8
constexpr double kPairCut = 1e-15;  // primitive pairs with |K_ab c_a c_b fac| below this are skipped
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

// The largest ncart(la) ncart(lb) ncart(lc) with la + lb + lc <= L (the small kernel's accumulators).
LDFT_HD constexpr int small_max_elements(int L) {
  int m = 1;
  for (int a = 0; a <= L; ++a)
    for (int b = 0; a + b <= L; ++b)
      for (int c = 0; a + b + c <= L; ++c) {
        const int n = (a + 1) * (a + 2) / 2 * ((b + 1) * (b + 2) / 2) * ((c + 1) * (c + 2) / 2);
        if (n > m) m = n;
      }
  return m;
}

struct Outs {
  double* p[4];
};

// kMode: 0 = full 1/r, 1 = long-range erf(omega r)/r, 2 = short-range erfc(|omega| r)/r = 1/r - erf(|omega| r)/r.
template <bool kR, int kMode>
__global__ __launch_bounds__(32 * kWarps) void coulomb_3c_kernel(const Shell* shells, const double* exps,
                                                                 const double* coefs, const double* rys,
                                                                 const Triple* triples, int ntriples, Outs outs,
                                                                 i64 sa, i64 sb, i64 sc, bool mirror, double omega2) {
  constexpr int kPL = kR ? 8 : kPerLane;
  constexpr int kNo = kR ? 4 : 1;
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
  const int lbt = lb + (kR ? 1 : 0);              // b tables up to lbt
  const int nr = (la + lbt + lc) / 2 + 1;
  const int E = la + lbt, ldg = E + 1;             // G[e + ldg f]
  const int sa1 = la + 1, sab = sa1 * (lbt + 1);   // I[a + sa1 b + sab f]
  const int ni = sab * (lc + 1);
  double* rw = sh_rw[wib];
  double(*G)[kG] = sh_g[wib];
  double(*I)[kI] = sh_i[wib];
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac * C.fac;
  for (int e0 = 0; e0 < nel; e0 += 32 * kPL) {
    double acc[kNo][kPL];
    int off[kPL];  // three 10-bit table offsets
    for (int s = 0; s < kPL; ++s) {
      for (int o = 0; o < kNo; ++o) acc[o][s] = 0.0;
      off[s] = 0;
      const int e = e0 + lane + 32 * s;
      if (e >= nel) continue;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      int pa[3], pb[3], pc[3];  // b's powers of the unraised shell
      cart_powers(la, ia, pa[0], pa[1], pa[2]);
      cart_powers(lb, ib, pb[0], pb[1], pb[2]);
      cart_powers(lc, ic, pc[0], pc[1], pc[2]);
      for (int x = 0; x < 3; ++x) off[s] |= (pa[x] + sa1 * pb[x] + sab * pc[x]) << (10 * x);
    }
    for (int ia_ = 0; ia_ < A.nprim; ++ia_)
      for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
        const double al = exps[A.prim + ia_], be = exps[B.prim + ib_], p = al + be;
        const double kab = exp(-al * be / p * ab2) * coefs[A.prim + ia_] * coefs[B.prim + ib_];
        if (fabs(kab * fac) < kPairCut) continue;  // the same on every lane: no divergence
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
          const double rho = p * q / (p + q);
          const double pref0 = 2.0 * 17.493418327624862 / (p * q * sqrt(p + q)) * kab * coefs[C.prim + ic_] * fac;
          for (int pass = 0; pass < (kMode == 2 ? 2 : 1); ++pass) {
            const bool use_erf = (kMode == 1) || (kMode == 2 && pass == 1);
            const double theta = use_erf ? (omega2 / (rho + omega2)) : 1.0;
            const double T = (use_erf ? (rho * theta) : rho) * pc2;
            const double pref = use_erf ? (pref0 * (kMode == 2 ? -sqrt(theta) : sqrt(theta))) : pref0;
            sync32();
            if (lane < 2 * nr) rw[lane] = rys_value(rys, nr, T, lane);
            sync32();
            for (int r = 0; r < nr; ++r) {
              const double u = use_erf ? (rw[r] * theta) : rw[r];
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
            sync32();
            for (int k = lane; k < 3 * ni; k += 32) {  // transfer to b
              const int x = k / ni, j = k % ni;
              const int a = j % sa1, b = (j / sa1) % (lbt + 1), f = j / sab;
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
            sync32();
            for (int s = 0; s < kPL; ++s) {
              if (e0 + lane + 32 * s >= nel) break;
              const int o = off[s];
              const double ix = I[0][o & 1023], iy = I[1][(o >> 10) & 1023], iz = I[2][o >> 20];
              acc[0][s] += ix * iy * iz;
              if (kR) {  // b raised by one along d: index + sa1 in that axis' table
                acc[kNo > 1 ? 1 : 0][s] += I[0][(o & 1023) + sa1] * iy * iz;
                acc[kNo > 2 ? 2 : 0][s] += ix * I[1][((o >> 10) & 1023) + sa1] * iz;
                acc[kNo > 3 ? 3 : 0][s] += ix * iy * I[2][(o >> 20) + sa1];
              }
            }
            sync32();
          }
          }
        }
      }
    for (int s = 0; s < kPL; ++s) {
      const int e = e0 + lane + 32 * s;
      if (e >= nel) break;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      const i64 fa = A.cart + ia, fb = B.cart + ib, fc = C.cart + ic;
      for (int o = 0; o < kNo; ++o) {
        const double v = o == 0 ? acc[0][s] : acc[o][s] + B.center[o - 1] * acc[0][s];
        if (kR && o == 0 && !outs.p[0]) continue;  // plain integrals not wanted
        outs.p[o][fa * sa + fb * sb + fc * sc] = v;
        if (mirror) outs.p[o][fb * sa + fa * sb + fc * sc] = v;
      }
    }
  }
}

// One thread per triple for l_a + l_b + l_c <= kSmallL (kSmallL 3: at most 27 functions, three roots with b raised):
// the same quadrature, with every table in registers / local memory.
template <bool kR, int kL, int kMode>
__global__ __launch_bounds__(128) void coulomb_3c_small_kernel(const Shell* shells, const double* exps,
                                                               const double* coefs, const double* rys,
                                                               const Triple* triples, int ntriples, Outs outs,
                                                               i64 sa, i64 sb, i64 sc, bool mirror, double omega2) {
  constexpr int kNo = kR ? 4 : 1;
  constexpr int kE = kL + 2;          // e up to la + lbt <= kL + 1
  constexpr int kF = kL + 1;          // f up to lc <= kL
  constexpr int kMaxEl = small_max_elements(kL);  // largest ncart(la) ncart(lb) ncart(lc), sum <= kL
  constexpr int kRoots = (kL + 1) / 2 + 1;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ntriples) return;
  const Triple tr = triples[t];
  const Shell A = shells[tr.a], B = shells[tr.b], C = shells[tr.c];
  const int la = A.l, lb = B.l, lc = C.l;
  const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nel = na * nb * nc;
  const int lbt = lb + (kR ? 1 : 0);
  const int nr = (la + lbt + lc) / 2 + 1;
  const int E = la + lbt;
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac * C.fac;
  double acc[kNo][kMaxEl];
#pragma unroll
  for (int o = 0; o < kNo; ++o)
#pragma unroll
    for (int e = 0; e < kMaxEl; ++e) acc[o][e] = 0.0;
  double G[3][kE * kF];
  for (int ia_ = 0; ia_ < A.nprim; ++ia_)
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double al = exps[A.prim + ia_], be = exps[B.prim + ib_], p = al + be;
      const double kab = exp(-al * be / p * ab2) * coefs[A.prim + ia_] * coefs[B.prim + ib_];
      if (fabs(kab * fac) < kPairCut) continue;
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
        const double rho = p * q / (p + q);
        const double pref0 = 2.0 * 17.493418327624862 / (p * q * sqrt(p + q)) * kab * coefs[C.prim + ic_] * fac;
        for (int pass = 0; pass < (kMode == 2 ? 2 : 1); ++pass) {
          const bool use_erf = (kMode == 1) || (kMode == 2 && pass == 1);
          const double theta = use_erf ? (omega2 / (rho + omega2)) : 1.0;
          const double T = (use_erf ? (rho * theta) : rho) * pc2;
          const double pref = use_erf ? (pref0 * (kMode == 2 ? -sqrt(theta) : sqrt(theta))) : pref0;
          for (int r = 0; r < kRoots; ++r) {
            if (r >= nr) break;
            const double u = use_erf ? (rys_value(rys, nr, T, r) * theta) : rys_value(rys, nr, T, r);
            const double w = rys_value(rys, nr, T, nr + r);
            const double b00 = 0.5 * u / (p + q), b10 = 0.5 * (1.0 - rho * u / p) / p,
                       b01 = 0.5 * (1.0 - rho * u / q) / q;
          for (int x = 0; x < 3; ++x) {
            const double c00 = PA[x] - rho / p * u * PC[x], c00p = rho / q * u * PC[x];
            double* g = G[x];
            g[0] = x == 0 ? w * pref : 1.0;
            if (E >= 1) g[1] = c00 * g[0];
            for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + e * b10 * g[e - 1];
            for (int f = 0; f < lc; ++f)
              for (int e = 0; e <= E; ++e) {
                double v = c00p * g[e + kE * f];
                if (f) v += f * b01 * g[e + kE * (f - 1)];
                if (e) v += e * b00 * g[e - 1 + kE * f];
                g[e + kE * (f + 1)] = v;
              }
          }
#pragma unroll
          for (int el = 0; el < kMaxEl; ++el) {
            if (el >= nel) break;
            const int ic = el % nc, ib = (el / nc) % nb, ia = el / (nc * nb);
            int pa[3], pb[3], pc[3];
            cart_powers(la, ia, pa[0], pa[1], pa[2]);
            cart_powers(lb, ib, pb[0], pb[1], pb[2]);
            cart_powers(lc, ic, pc[0], pc[1], pc[2]);
            double v[3], vr[3];  // I(a, b, f) and I(a, b + 1, f) per axis
            for (int x = 0; x < 3; ++x) {
              const double* g = G[x] + kE * pc[x] + pa[x];
              const double d = AB[x];
              // I(a, b) = sum_k binom(b, k) d^(b - k) G(a + k); I(a, b + 1) = I(a + 1, b) + d I(a, b)
              double s = 0.0, s1 = 0.0, binom = 1.0, pw = 1.0;
              for (int kk = pb[x]; kk >= 0; --kk) {
                s += binom * pw * g[kk];
                if (kR) s1 += binom * pw * g[kk + 1];
                binom = binom * kk / (pb[x] - kk + 1);
                pw *= d;
              }
              v[x] = s;
              vr[x] = s1 + d * s;
            }
            acc[0][el] += v[0] * v[1] * v[2];
            if (kR) {
              acc[kNo > 1 ? 1 : 0][el] += vr[0] * v[1] * v[2];
              acc[kNo > 2 ? 2 : 0][el] += v[0] * vr[1] * v[2];
              acc[kNo > 3 ? 3 : 0][el] += v[0] * v[1] * vr[2];
            }
          }
        }
        }
      }
    }
#pragma unroll
  for (int el = 0; el < kMaxEl; ++el) {
    if (el >= nel) break;
    const int ic = el % nc, ib = (el / nc) % nb, ia = el / (nc * nb);
    const i64 fa = A.cart + ia, fb = B.cart + ib, fc = C.cart + ic;
#pragma unroll
    for (int o = 0; o < kNo; ++o) {
      const double v = o == 0 ? acc[0][el] : acc[o][el] + B.center[o - 1] * acc[0][el];
      if (kR && o == 0 && !outs.p[0]) continue;
      outs.p[o][fa * sa + fb * sb + fc * sc] = v;
      if (mirror) outs.p[o][fb * sa + fa * sb + fc * sc] = v;
    }
  }
}

}  // namespace

int order_small_first(std::vector<Triple>& triples, const std::vector<Shell>& shells, int lmax) {
  auto small = [&](const Triple& t) { return shells[t.a].l + shells[t.b].l + shells[t.c].l <= lmax; };
  const auto it = std::stable_partition(triples.begin(), triples.end(), small);
  return static_cast<int>(it - triples.begin());
}

void coulomb_3c(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                const Triple* triples, int ntriples, double* out, i64 sa, i64 sb, i64 sc, bool mirror_ab,
                int nsmall, double omega) {
  if (ntriples <= 0) return;
  Outs o{{out, nullptr, nullptr, nullptr}};
  const double omega2 = omega * omega;
  if (nsmall > 0) {
    const int nb = (nsmall + 127) / 128;
    if (omega > 0.0)
      coulomb_3c_small_kernel<false, kSmallL, 1><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, omega2);
    else if (omega < 0.0)
      coulomb_3c_small_kernel<false, kSmallL, 2><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, omega2);
    else
      coulomb_3c_small_kernel<false, kSmallL, 0><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, 0.0);
    LDFT_CUDA(gpuGetLastError());
  }
  const int rest = ntriples - nsmall;
  if (rest <= 0) return;
  const int blocks = (rest + kWarps - 1) / kWarps;
  if (omega > 0.0)
    coulomb_3c_kernel<false, 1><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else if (omega < 0.0)
    coulomb_3c_kernel<false, 2><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else
    coulomb_3c_kernel<false, 0><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, 0.0);
  LDFT_CUDA(gpuGetLastError());
}

void coulomb_3c_r(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                  const Triple* triples, int ntriples, double* const out[4], i64 sa, i64 sb, i64 sc, bool mirror_ab,
                  int nsmall, double omega) {
  if (ntriples <= 0) return;
  Outs o{{out[0], out[1], out[2], out[3]}};
  const double omega2 = omega * omega;
  if (nsmall > 0) {
    const int nb = (nsmall + 127) / 128;
    if (omega > 0.0)
      coulomb_3c_small_kernel<true, kSmallLR, 1><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, omega2);
    else if (omega < 0.0)
      coulomb_3c_small_kernel<true, kSmallLR, 2><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, omega2);
    else
      coulomb_3c_small_kernel<true, kSmallLR, 0><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, 0.0);
    LDFT_CUDA(gpuGetLastError());
  }
  const int rest = ntriples - nsmall;
  if (rest <= 0) return;
  const int blocks = (rest + kWarps - 1) / kWarps;
  if (omega > 0.0)
    coulomb_3c_kernel<true, 1><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else if (omega < 0.0)
    coulomb_3c_kernel<true, 2><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else
    coulomb_3c_kernel<true, 0><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, 0.0);
  LDFT_CUDA(gpuGetLastError());
}

}  // namespace ldft::gto
