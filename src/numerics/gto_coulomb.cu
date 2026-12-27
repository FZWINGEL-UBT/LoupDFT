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
// One warp per shell triple. Per primitive triple the lanes evaluate the 2n Rys values; lanes (root,axis)
// run the vertical recurrence into shared G(e, f) (the x table carries the weight), then all
// lanes transfer to I(a, b, f) = sum_k binom(b, k) (A - B)^(b - k) G(a + k, f), and each lane accumulates its
// Cartesian elements as Ix Iy Iz (three shared loads).
#include "numerics/gto_coulomb.hpp"

#include <algorithm>
#include <type_traits>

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

LDFT_HD constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }

// Exponents (i, j, k) of Cartesian component m of shell l (i descending, then j).
LDFT_HD constexpr void cart_powers(int l, int m, int& i, int& j, int& k) {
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

// The largest (la + 1)(lb + 2)(lc + 1) with la + lb + lc <= L (1-D I table per axis in small_ip).
LDFT_HD constexpr int small_max_i(int L) {
  int m = 1;
  for (int a = 0; a <= L; ++a)
    for (int b = 0; a + b <= L; ++b)
      for (int c = 0; a + b + c <= L; ++c) {
        const int n = (a + 1) * (b + 2) * (c + 1);
        if (n > m) m = n;
      }
  return m;
}

struct Outs {
  double* p[3];
  int first = 0;
  double* scalar = nullptr;
  i64 pair_off = 0;
};

struct CachedOuts : Outs {
  const int* offsets;
  const GaussianProduct* values;
};

__device__ inline const GaussianProduct* product_run(const Outs&, Triple) { return nullptr; }
__device__ inline const GaussianProduct* product_run(const CachedOuts& out, Triple tr) {
  return out.values + out.offsets[tr.a * (tr.a + 1) / 2 + tr.b];
}

// The screen includes C.fac, so even a cached pair must be tested for
// each triple. Do not fetch or compute the centre for a rejected pair.
template <bool Small>
__device__ inline bool primitive_product(const Shell& a, const Shell& b, int ia, int ib, const double* exps,
                                         const double* coefs, double ab2, double fac, const GaussianProduct* products,
                                         double& p, double& kab, double* center) {
  if (products) {
    const auto& prod = products[ia * b.nprim + ib];
    p = prod.p;
    kab = prod.kab;
    if (fabs(kab * fac) < kPairCut) return false;
    for (int x = 0; x < 3; ++x) center[x] = prod.center[x];
  } else {
    const double al = exps[a.prim + ia], be = exps[b.prim + ib];
    p = al + be;
    kab = exp(-al * be / p * ab2) * coefs[a.prim + ia] * coefs[b.prim + ib];
    if (fabs(kab * fac) < kPairCut) return false;
    // Keep the original FMA order even when the cache doesn't fit.
    for (int x = 0; x < 3; ++x)
      center[x] = (Small ? fma(be, b.center[x], al * a.center[x]) : fma(al, a.center[x], be * b.center[x])) / p;
  }
  return true;
}

template <bool kR, int N, typename Real = double>
__device__ inline void store_3c(Outs out, i64 a, i64 b, i64 c, i64 sa, i64 sb, i64 sc, bool mirror,
                                const Shell& B, const Real acc[][N], int i) {
  if constexpr (kR) {
    // The London recurrence already accumulated the zeroth moment. Keep
    // both halves of a diagonal shell for the scalar spherical transform.
    const double a0 = static_cast<double>(acc[0][i]);
    if (out.scalar) out.scalar[a + sb * (b + sb * (c - out.first))] = a0;
    if (a < b) return;  // within a diagonal shell
    const i64 pair = a + b * sb - b * (b + 1) / 2 - out.pair_off;
#pragma unroll
    for (int d = 0; d < 3; ++d)
      out.p[d][pair + (c - out.first) * sc] = static_cast<double>(acc[d + 1][i]) + B.center[d] * a0;
  } else {
    const double a0 = static_cast<double>(acc[0][i]);
    out.p[0][a * sa + b * sb + c * sc] = a0;
    if (mirror) out.p[0][b * sa + a * sb + c * sc] = a0;
  }
}

// The low-L kernel traverses identical Cartesian powers for every root
// and contraction. Six bits per axis: four for the vertical-table offset
// at b=0, two for the number of transfers. Grouped triples share a lookup.
struct SmallPowers {
  static constexpr int limit = 3, width = small_max_elements(limit);
  int code[4][4][4][width];

  static constexpr SmallPowers make(int raise) {
    SmallPowers tab{};
    for (int a = 0; a <= limit; ++a)
      for (int b = 0; b + a <= limit; ++b)
        for (int c = 0; c + b + a <= limit; ++c) {
          int el = 0;
          for (int ia = 0; ia < ncart(a); ++ia)
            for (int ib = 0; ib < ncart(b); ++ib)
              for (int ic = 0; ic < ncart(c); ++ic) {
                int pa[3], pb[3], pc[3];
                cart_powers(a, ia, pa[0], pa[1], pa[2]);
                cart_powers(b, ib, pb[0], pb[1], pb[2]);
                cart_powers(c, ic, pc[0], pc[1], pc[2]);
                int packed = 0;
                for (int x = 0; x < 3; ++x)
                  packed |= (pa[x] + (a + b + raise + 1) * pc[x] + 16 * pb[x]) << (6 * x);
                tab.code[a][b][c][el++] = packed;
              }
        }
    return tab;
  }
};
__device__ __constant__ SmallPowers small_powers[2] = {SmallPowers::make(0), SmallPowers::make(1)};

// Same descending-k transfer as the general loop. With b <= 4 (including the dipole raise),
// the coefficients of d^3 and d^4 are just {1, 4} and {1}; no binomial divisions are needed.
template <typename Real = double>
LDFT_HD inline Real compact_hrr(const Real* g, int b, Real d) {
  static_assert(kCompactLOrb + 1 <= 4);
  Real s = g[b];
  if (b == 0) return s;
  s += Real(b) * d * g[b - 1];
  if (b == 1) return s;
  const Real d2 = d * d;
  s += Real(0.5 * (b * (b - 1))) * d2 * g[b - 2];
  if (b == 2) return s;
  const Real d3 = d2 * d;
  s += Real(b == 3 ? 1.0 : 4.0) * d3 * g[b - 3];
  if (b == 4) s += d3 * d * g[0];
  return s;
}

// kMode: 0 = full 1/r, 1 = long-range erf(omega r)/r, 2 = short-range erfc(|omega| r)/r = 1/r - erf(|omega| r)/r.
template <bool kR, int kMode, int kCompactSlots = 0, bool kMetric = false, class Output = Outs, typename Real = double>
__global__ __launch_bounds__(32 * (std::is_same_v<Real, float> ? 4 : kWarps)) void coulomb_3c_kernel(
    const Shell* shells, const double* exps, const double* coefs, const double* rys, const Triple* triples,
    int ntriples, Output outs, i64 sa, i64 sb, i64 sc, bool mirror, double omega2) {
  // Each element tile repeats the primitive and root recurrences. Seven
  // slots cover d-p-f and d-d-d in one pass on slow-FP64 devices. On
  // fast-FP64 devices four slots leave more warps to hide table latency.
  constexpr int kW = std::is_same_v<Real, float> ? 4 : kWarps;
  constexpr bool kCompact = kCompactSlots != 0;
  static_assert(!kMetric || (!kCompact && !kR));
  constexpr int kPL = kMetric ? 4 : kCompact ? kCompactSlots : (kR ? 8 : kPerLane);
  constexpr int kNo = kR ? 4 : 1;
  constexpr int kPair = 2 * kCompactLOrb + int(kR);
  constexpr int kRoots = kCompact ? (kPair + kCompactLAux) / 2 + 1 : kRysMaxRoots;
  constexpr int kGSize = kCompact ? (kPair + 1) * (kCompactLAux + 1) : kG;
  constexpr int kISize = kMetric ? kG : kCompact ? (kCompactLOrb + 1) * (kCompactLOrb + 1 + int(kR)) * (kCompactLAux + 1) : kI;
  __shared__ Real sh_rw[kW][2 * kRoots];
  // Budget the same shared storage as one general G/I table, but let
  // triples with smaller I tables use the slack for concurrent roots.
  constexpr int kWorkspace = kCompact ? kRoots * (kGSize | 1) + kISize : kMetric ? kG : kG + kI;
  static_assert(!kCompact || 3 * kRoots <= 32);
  __shared__ Real work[kW][3 * kWorkspace];
  const int wib = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int t = blockIdx.x * kW + wib;
  if (t >= ntriples) return;
  const Triple tr = triples[t];
  const Shell A = shells[tr.a], B = shells[tr.b], C = shells[tr.c];
  const int la = A.l, lb = kMetric ? 0 : B.l, lc = C.l;
  const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nel = na * nb * nc;
  const int lbt = lb + (kR ? 1 : 0);              // b tables up to lbt
  const int nr = (la + lbt + lc) / 2 + 1;
  const int E = la + lbt, ldg = E + 1;             // G[e + ldg f]
  const int sa1 = la + 1, sab = sa1 * (lbt + 1);   // I[a + sa1 b + sab f]
  const int ni = sab * (lc + 1);
  Real* rw = sh_rw[wib];
  // An odd pitch spreads simultaneous writes over banks.
  const int gp = kCompact ? (kGSize | 1) : kMetric ? kG : (ldg * (lc + 1) | 1);
  const int ip = kCompact || kMetric ? kISize : ni;
  const bool concurrent = kCompact || (!kMetric && 3 * nr <= 32 && nr * gp + ip <= kWorkspace);
  Real* G = work[wib];
  // The auxiliary metric has a constant s shell at B, so I[a,0,f] is
  // G[a,f], including its pitch. Read it before the next root reuses it.
  Real* I = G + 3 * (kWorkspace - ip);
  const double ABd[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const Real AB[3] = {static_cast<Real>(ABd[0]), static_cast<Real>(ABd[1]), static_cast<Real>(ABd[2])};
  const double ab2 = ABd[0] * ABd[0] + ABd[1] * ABd[1] + ABd[2] * ABd[2];
  const double fac = A.fac * B.fac * C.fac;
  const auto* products = product_run(outs, tr);
  for (int e0 = 0; e0 < nel; e0 += 32 * kPL) {
    Real acc[kNo][kPL];
    int off[kPL];  // three 10-bit table offsets
    for (int s = 0; s < kPL; ++s) {
      for (int o = 0; o < kNo; ++o) acc[o][s] = Real(0);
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
        double p_d, kab, P[3];
        if (!primitive_product<false>(A, B, ia_, ib_, exps, coefs, ab2, fac, products, p_d, kab, P)) continue;
        const Real p = static_cast<Real>(p_d);
        const Real inv_p = std::is_same_v<Real, float> ? (Real(1) / p) : Real(0);
        const Real PA[3] = {static_cast<Real>(P[0] - A.center[0]),
                            static_cast<Real>(P[1] - A.center[1]),
                            static_cast<Real>(P[2] - A.center[2])};
        for (int ic_ = 0; ic_ < C.nprim; ++ic_) {
          const double q_d = exps[C.prim + ic_];
          const Real q = static_cast<Real>(q_d);
          const Real inv_q = std::is_same_v<Real, float> ? (Real(1) / q) : Real(0);
          const Real PC[3] = {static_cast<Real>(P[0] - C.center[0]),
                              static_cast<Real>(P[1] - C.center[1]),
                              static_cast<Real>(P[2] - C.center[2])};
          const Real pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
          const Real inv_pq = std::is_same_v<Real, float> ? (Real(1) / (p + q)) : Real(0);
          const Real rho = std::is_same_v<Real, float> ? (p * q * inv_pq) : (p * q / (p + q));
          if constexpr (kMode == 2) {
            const double rho_d = p_d * q_d / (p_d + q_d);
            const double theta_sr = omega2 / (rho_d + omega2);
            if (rho_d * theta_sr * static_cast<double>(pc2) > 50.0) continue;
          }
          Real pref0;
          if constexpr (std::is_same_v<Real, float>) {
            pref0 = (34.986836655249724f * inv_p * inv_q * rsqrtf(p + q)) *
                    static_cast<float>(kab * coefs[C.prim + ic_] * fac);
          } else {
            pref0 = 2.0 * 17.493418327624862 / (p_d * q_d * sqrt(p_d + q_d)) * kab * coefs[C.prim + ic_] * fac;
          }
          for (int pass = 0; pass < (kMode == 2 ? 2 : 1); ++pass) {
            const bool use_erf = (kMode == 1) || (kMode == 2 && pass == 1);
            const Real theta = use_erf ? static_cast<Real>(omega2 / (static_cast<double>(rho) + omega2)) : Real(1);
            const Real T = (use_erf ? (rho * theta) : rho) * pc2;
            const Real pref = use_erf ? (pref0 * static_cast<Real>(kMode == 2 ? -sqrt(static_cast<double>(theta)) : sqrt(static_cast<double>(theta)))) : pref0;
            sync32();
            if (lane < 2 * nr) {
              if constexpr (std::is_same_v<Real, float>) rw[lane] = rys_value_d2f(rys, nr, T, lane);
              else rw[lane] = rys_value(rys, nr, T, lane);
            }
            sync32();
            for (int r = 0; r < nr; ++r) {
              if ((!concurrent || r == 0) && lane < (concurrent ? 3 * nr : 3)) {
                const int root = concurrent ? lane / 3 : r, x = lane % 3;
                const Real u = use_erf ? (rw[root] * theta) : rw[root];
                Real b00, b10, b01, c00, c00p;
                if constexpr (std::is_same_v<Real, float>) {
                  b00 = Real(0.5) * u * inv_pq;
                  b10 = Real(0.5) * (Real(1) - rho * u * inv_p) * inv_p;
                  b01 = Real(0.5) * (Real(1) - rho * u * inv_q) * inv_q;
                  c00 = PA[x] - rho * inv_p * u * PC[x];
                  c00p = rho * inv_q * u * PC[x];
                } else {
                  b00 = 0.5 * u / (p + q);
                  b10 = 0.5 * (1.0 - rho * u / p) / p;
                  b01 = 0.5 * (1.0 - rho * u / q) / q;
                  c00 = PA[x] - rho / p * u * PC[x];
                  c00p = rho / q * u * PC[x];
                }
                Real* g = G + lane * gp;
                g[0] = x == 0 ? rw[nr + root] * pref : Real(1);
                if (E >= 1) g[1] = c00 * g[0];
                for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + Real(e) * b10 * g[e - 1];
                for (int f = 0; f < lc; ++f) {
                  const Real* cur = g + ldg * f;
                  const Real* prv = g + ldg * (f - 1);
                  Real* nxt = g + ldg * (f + 1);
                  for (int e = 0; e <= E; ++e) {
                    Real v = c00p * cur[e];
                    if (f) v += Real(f) * b01 * prv[e];
                    if (e) v += Real(e) * b00 * cur[e - 1];
                    nxt[e] = v;
                  }
                }
              }
            sync32();
            for (int k = lane; !kMetric && k < 3 * ni; k += 32) {  // transfer to b
              const int x = k % 3, j = k / 3;
              const int a = j % sa1, b = (j / sa1) % (lbt + 1), f = j / sab;
              const Real* g = G + ((concurrent ? 3 * r : 0) + x) * gp + ldg * f + a;
              const Real d = AB[x];
              if (kCompact || b <= 4) {
                I[x * ip + j] = compact_hrr<Real>(g, b, d);
                continue;
              }
              Real s = Real(0), binom = Real(1), pw = Real(1);
              for (int kk = b; kk >= 0; --kk) {
                s += binom * pw * g[kk];
                binom = binom * Real(kk) / Real(b - kk + 1);
                pw *= d;
              }
              I[x * ip + j] = s;
            }
            if constexpr (!kMetric) sync32();
            for (int s = 0; s < kPL; ++s) {
              if (e0 + lane + 32 * s >= nel) break;
              const int o = off[s];
              const int x = o & 1023, y = ip + ((o >> 10) & 1023), z = 2 * ip + (o >> 20);
              const Real ix = I[x], iy = I[y], iz = I[z];
              acc[0][s] += ix * iy * iz;
              if (kR) {  // b raised by one along d: index + sa1 in that axis' table
                acc[kNo > 1 ? 1 : 0][s] += I[x + sa1] * iy * iz;
                acc[kNo > 2 ? 2 : 0][s] += ix * I[y + sa1] * iz;
                acc[kNo > 3 ? 3 : 0][s] += ix * iy * I[z + sa1];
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
      store_3c<kR, kPL, Real>(outs, fa, fb, fc, sa, sb, sc, mirror, B, acc, s);
    }
  }
}

// One thread per triple for l_a + l_b + l_c <= kSmallL (kSmallL 3: at most 27 functions, three roots with b raised):
// the same quadrature, with every table in registers / local memory.
template <bool kR, int kL, int kMode, class Output, typename Real = double>
__global__ __launch_bounds__(128) void coulomb_3c_small_kernel(const Shell* shells, const double* exps,
                                                               const double* coefs, const double* rys,
                                                               const Triple* triples, int ntriples, Output outs,
                                                               i64 sa, i64 sb, i64 sc, bool mirror, double omega2) {
  constexpr int kNo = kR ? 4 : 1;
  // (E + 1) + (lc + 1) <= kL + int(kR) + 2; their product is largest when balanced.
  constexpr int kSum = kL + int(kR) + 2;
  constexpr int kGSize = kSum * kSum / 4;
  constexpr int kMaxEl = small_max_elements(kL);  // largest ncart(la) ncart(lb) ncart(lc), sum <= kL
  constexpr int kRoots = (kL + int(kR)) / 2 + 1;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ntriples) return;
  const Triple tr = triples[t];
  const Shell A = shells[tr.a], B = shells[tr.b], C = shells[tr.c];
  const int la = A.l, lb = B.l, lc = C.l;
  const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nel = na * nb * nc;
  const int lbt = lb + (kR ? 1 : 0);
  const int nr = (la + lbt + lc) / 2 + 1;
  const int E = la + lbt;
  const double ABd[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const Real AB[3] = {static_cast<Real>(ABd[0]), static_cast<Real>(ABd[1]), static_cast<Real>(ABd[2])};
  const double ab2 = ABd[0] * ABd[0] + ABd[1] * ABd[1] + ABd[2] * ABd[2];
  const double fac = A.fac * B.fac * C.fac;
  Real acc[kNo][kMaxEl];
  for (int el = 0; el < nel; ++el)
#pragma unroll
    for (int o = 0; o < kNo; ++o) acc[o][el] = Real(0);
  const int ldg = E + 1;
  static_assert(kL <= SmallPowers::limit && kGSize <= 16);
  const int* offsets = small_powers[int(kR)].code[la][lb][lc];
  const auto* products = product_run(outs, tr);
  Real G[3][kGSize];
  for (int ia_ = 0; ia_ < A.nprim; ++ia_)
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      double p_d, kab, P[3];
      if (!primitive_product<true>(A, B, ia_, ib_, exps, coefs, ab2, fac, products, p_d, kab, P)) continue;
      const Real p = static_cast<Real>(p_d);
      const Real inv_p = std::is_same_v<Real, float> ? (Real(1) / p) : Real(0);
      const Real PA[3] = {static_cast<Real>(P[0] - A.center[0]),
                          static_cast<Real>(P[1] - A.center[1]),
                          static_cast<Real>(P[2] - A.center[2])};
      for (int ic_ = 0; ic_ < C.nprim; ++ic_) {
        const double q_d = exps[C.prim + ic_];
        const Real q = static_cast<Real>(q_d);
        const Real inv_q = std::is_same_v<Real, float> ? (Real(1) / q) : Real(0);
        const Real PC[3] = {static_cast<Real>(P[0] - C.center[0]),
                            static_cast<Real>(P[1] - C.center[1]),
                            static_cast<Real>(P[2] - C.center[2])};
        const Real pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
        const Real inv_pq = std::is_same_v<Real, float> ? (Real(1) / (p + q)) : Real(0);
        const Real rho = std::is_same_v<Real, float> ? (p * q * inv_pq) : (p * q / (p + q));
        if constexpr (kMode == 2) {
          const double rho_d = p_d * q_d / (p_d + q_d);
          const double theta_sr = omega2 / (rho_d + omega2);
          if (rho_d * theta_sr * static_cast<double>(pc2) > 50.0) continue;
        }
        Real pref0;
        if constexpr (std::is_same_v<Real, float>) {
          pref0 = (34.986836655249724f * inv_p * inv_q * rsqrtf(p + q)) *
                  static_cast<float>(kab * coefs[C.prim + ic_] * fac);
        } else {
          pref0 = 2.0 * 17.493418327624862 / (p_d * q_d * sqrt(p_d + q_d)) * kab * coefs[C.prim + ic_] * fac;
        }
        for (int pass = 0; pass < (kMode == 2 ? 2 : 1); ++pass) {
          const bool use_erf = (kMode == 1) || (kMode == 2 && pass == 1);
          const Real theta = use_erf ? static_cast<Real>(omega2 / (static_cast<double>(rho) + omega2)) : Real(1);
          const Real T = (use_erf ? (rho * theta) : rho) * pc2;
          const Real pref = use_erf ? (pref0 * static_cast<Real>(kMode == 2 ? -sqrt(static_cast<double>(theta)) : sqrt(static_cast<double>(theta)))) : pref0;
          for (int r = 0; r < kRoots; ++r) {
            if (r >= nr) break;
            Real u, w;
            if constexpr (std::is_same_v<Real, float>) {
              u = use_erf ? (rys_value_d2f(rys, nr, T, r) * theta) : rys_value_d2f(rys, nr, T, r);
              w = rys_value_d2f(rys, nr, T, nr + r);
            } else {
              u = use_erf ? (rys_value(rys, nr, T, r) * theta) : rys_value(rys, nr, T, r);
              w = rys_value(rys, nr, T, nr + r);
            }
            Real b00, b10, b01;
            if constexpr (std::is_same_v<Real, float>) {
              b00 = Real(0.5) * u * inv_pq;
              b10 = Real(0.5) * (Real(1) - rho * u * inv_p) * inv_p;
              b01 = Real(0.5) * (Real(1) - rho * u * inv_q) * inv_q;
            } else {
              b00 = 0.5 * u / (p + q);
              b10 = 0.5 * (1.0 - rho * u / p) / p;
              b01 = 0.5 * (1.0 - rho * u / q) / q;
            }
          for (int x = 0; x < 3; ++x) {
            const Real c00 = std::is_same_v<Real, float> ? (PA[x] - rho * inv_p * u * PC[x]) : (PA[x] - rho / p * u * PC[x]);
            const Real c00p = std::is_same_v<Real, float> ? (rho * inv_q * u * PC[x]) : (rho / q * u * PC[x]);
            Real* g = G[x];
            g[0] = x == 0 ? w * pref : Real(1);
            if (E >= 1) g[1] = c00 * g[0];
            for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + Real(e) * b10 * g[e - 1];
            for (int f = 0; f < lc; ++f)
              for (int e = 0; e <= E; ++e) {
                Real v = c00p * g[e + ldg * f];
                if (f) v += Real(f) * b01 * g[e + ldg * (f - 1)];
                if (e) v += Real(e) * b00 * g[e - 1 + ldg * f];
                g[e + ldg * (f + 1)] = v;
              }
          }
          for (int el = 0; el < nel; ++el) {
            const int packed = offsets[el];
            Real v[3], vr[3];
#pragma unroll
            for (int x = 0; x < 3; ++x) {
              const int code = packed >> (6 * x), b = (code >> 4) & 3;
              const Real* g = G[x] + (code & 15);
              v[x] = compact_hrr<Real>(g, b, AB[x]);
              if constexpr (kR) vr[x] = compact_hrr<Real>(g + 1, b, AB[x]) + AB[x] * v[x];
            }
            acc[0][el] += v[0] * v[1] * v[2];
            if constexpr (kR) {
              acc[1][el] += vr[0] * v[1] * v[2];
              acc[2][el] += v[0] * vr[1] * v[2];
              acc[3][el] += v[0] * v[1] * vr[2];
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
    store_3c<kR, kMaxEl, Real>(outs, fa, fb, fc, sa, sb, sc, mirror, B, acc, el);
  }
}

// Nuclear derivatives (gto_coulomb.hpp: coulomb_3c_ip): the warp kernel's quadrature with the b tables to
// l_b + 1; per root and primitive pair, for each axis x of an element (a, b, f):
//   dA_x = 2 alpha (I(a, b + 1) - (A - B)_x I(a, b)) - a_x I(a - 1, b),  dB_x = 2 beta I(a, b + 1) - b_x I(a, b - 1),
// times the other two axes' I(a, b).
constexpr int kIpPerLane = 8;

// kMode: 0 = full 1/r_12, 1 = erf(omega*r_12)/r_12, 2 = erfc(|omega|*r_12)/r_12
// (Gill & Adamson, CPL 261, 105 (1996); Ahlrichs, PCCP 8, 3072 (2006)).
template <int kMode>
__global__ __launch_bounds__(32 * kWarps) void coulomb_3c_ip_kernel(const Shell* shells, const double* exps,
                                                                    const double* coefs, const double* rys,
                                                                    const Triple* triples, int ntriples, Outs outs,
                                                                    i64 sa, i64 sb, i64 sc, bool with_b,
                                                                    double omega2) {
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
  const int lbt = lb + 1;
  const int nr = (la + lbt + lc) / 2 + 1;
  const int E = la + lbt, ldg = E + 1;
  const int sa1 = la + 1, sab = sa1 * (lbt + 1);
  const int ni = sab * (lc + 1);
  double* rw = sh_rw[wib];
  double(*G)[kG] = sh_g[wib];
  double(*I)[kI] = sh_i[wib];
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac * C.fac;
  for (int e0 = 0; e0 < nel; e0 += 32 * kIpPerLane) {
    double acc[6][kIpPerLane];
    int off[kIpPerLane];  // three 10-bit table offsets
    int pw[kIpPerLane];   // powers of a (bits 0-11) and b (12-23), 4 bits per axis
    for (int s = 0; s < kIpPerLane; ++s) {
      for (int o = 0; o < 6; ++o) acc[o][s] = 0.0;
      off[s] = 0;
      pw[s] = 0;
      const int e = e0 + lane + 32 * s;
      if (e >= nel) continue;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      int pa[3], pb[3], pc[3];
      cart_powers(la, ia, pa[0], pa[1], pa[2]);
      cart_powers(lb, ib, pb[0], pb[1], pb[2]);
      cart_powers(lc, ic, pc[0], pc[1], pc[2]);
      for (int x = 0; x < 3; ++x) {
        off[s] |= (pa[x] + sa1 * pb[x] + sab * pc[x]) << (10 * x);
        pw[s] |= (pa[x] << (4 * x)) | (pb[x] << (12 + 4 * x));
      }
    }
    for (int ia_ = 0; ia_ < A.nprim; ++ia_)
      for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
        const double al = exps[A.prim + ia_], be = exps[B.prim + ib_], p = al + be;
        const double kab = exp(-al * be / p * ab2) * coefs[A.prim + ia_] * coefs[B.prim + ib_];
        if (fabs(kab * fac) < kPairCut) continue;  // as the energy kernels: the same screening
        const double al2 = 2.0 * al, be2 = 2.0 * be;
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
          if constexpr (kMode == 2) {
            const double theta_sr = omega2 / (rho + omega2);
            if (rho * theta_sr * pc2 > 50.0) continue;
          }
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
              if (lane < 3) {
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
              for (int k = lane; k < 3 * ni; k += 32) {
                const int x = k / ni, j = k % ni;
                const int a = j % sa1, b = (j / sa1) % (lbt + 1), f = j / sab;
                const double* g = G[x] + ldg * f + a;
                const double d = AB[x];
                double s = 0.0, binom = 1.0, pwr = 1.0;
                for (int kk = b; kk >= 0; --kk) {
                  s += binom * pwr * g[kk];
                  binom = binom * kk / (b - kk + 1);
                  pwr *= d;
                }
                I[x][j] = s;
              }
              sync32();
              for (int s = 0; s < kIpPerLane; ++s) {
                if (e0 + lane + 32 * s >= nel) break;
                const int o = off[s], q = pw[s];
                double v[3], da[3], db[3];
                for (int x = 0; x < 3; ++x) {
                  const double* T = I[x];
                  const int i0 = (o >> (10 * x)) & 1023;
                  const int pa = (q >> (4 * x)) & 15, pb = (q >> (12 + 4 * x)) & 15;
                  const double val = T[i0], up = T[i0 + sa1];
                  v[x] = val;
                  da[x] = al2 * (up - AB[x] * val) - (pa ? pa * T[i0 - 1] : 0.0);
                  db[x] = be2 * up - (pb ? pb * T[i0 - sa1] : 0.0);
                }
                acc[0][s] += da[0] * v[1] * v[2];
                acc[1][s] += v[0] * da[1] * v[2];
                acc[2][s] += v[0] * v[1] * da[2];
                acc[3][s] += db[0] * v[1] * v[2];
                acc[4][s] += v[0] * db[1] * v[2];
                acc[5][s] += v[0] * v[1] * db[2];
              }
              sync32();
            }
          }
        }
      }
    for (int s = 0; s < kIpPerLane; ++s) {
      const int e = e0 + lane + 32 * s;
      if (e >= nel) break;
      const int ic = e % nc, ib = (e / nc) % nb, ia = e / (nc * nb);
      const i64 fa = A.cart + ia, fb = B.cart + ib, fc = C.cart + ic;
      for (int o = 0; o < 3; ++o) {
        outs.p[o][fa * sa + fb * sb + fc * sc] = acc[o][s];
        if (with_b) outs.p[o][fb * sa + fa * sb + fc * sc] = acc[3 + o][s];
      }
    }
  }
}

LDFT_HD inline double rys_eval(const double* tab, int n, double T, int v) { return rys_value(tab, n, T, v); }
LDFT_HD inline float rys_eval(const float* tab, int n, float T, int v) { return rys_value_f32(tab, n, T, v); }

LDFT_HD inline double exp_t(double x) { return exp(x); }
LDFT_HD inline float exp_t(float x) { return expf(x); }
LDFT_HD inline double sqrt_t(double x) { return sqrt(x); }
LDFT_HD inline float sqrt_t(float x) { return sqrtf(x); }
LDFT_HD inline double fabs_t(double x) { return fabs(x); }
LDFT_HD inline float fabs_t(float x) { return fabsf(x); }

constexpr int kSmallLJ = 4;        // one thread per triple for l_a + l_b + l_c <= kSmallLJ
constexpr int kSmallLBuildAB = 3;  // and l_a + l_b <= 3 (nab <= 18) in j_build_small

// One thread per orbital pair (within a block per aux shell) for l_a + l_b + l_c <= kSmallLJ.
// Zero sync32() barriers; accumulates into register sv_t[nc] (nc <= 15) and block-reduces once.
template <class Real>
__global__ __launch_bounds__(128) void coulomb_3c_j_fit_pairs_small_kernel(
    const Shell* __restrict__ shells, int norb_sh, const double* __restrict__ exps, const double* __restrict__ coefs,
    const Real* __restrict__ rys, const int* __restrict__ jp_a, const int* __restrict__ jp_b,
    const double* __restrict__ q_pair, const double* __restrict__ dmax, int njp, int chunk_sz,
    const double* __restrict__ q_aux, const double* __restrict__ d_cart, int nco, double* __restrict__ v_cart,
    double u_lo, double u_hi) {
  const int c_idx = blockIdx.y;
  const Shell C = shells[norb_sh + c_idx];
  const int lc = C.l;
  if (lc > kSmallLJ) return;
  const int k0 = blockIdx.x * chunk_sz;
  if (k0 >= njp) return;
  const int k1 = k0 + chunk_sz < njp ? k0 + chunk_sz : njp;
  const int nc = ncart(lc);
  const double qc = q_aux[c_idx];
  const int tid = threadIdx.x;

  double sv_t[15];
#pragma unroll
  for (int ic = 0; ic < 15; ++ic) sv_t[ic] = 0.0;

  Real g[9];
  Real I[3][12];
  bool any_work = false;

  for (int k = k0 + tid; k < k1; k += 128) {
    const int sa_idx = jp_a[k], sb_idx = jp_b[k];
    const double mult = (sa_idx == sb_idx) ? 1.0 : 2.0;
    const double u = q_pair[k] * dmax[k] * qc * mult;
    if (u < u_lo || u >= u_hi) continue;
    const Shell A = shells[sa_idx], B = shells[sb_idx];
    const int la = A.l, lb = B.l;
    if (la + lb + lc > kSmallLJ) continue;
    any_work = true;
    const int E = la + lb, ldg = E + 1;
    const int nr = (E + lc) / 2 + 1;
    const int sa1 = la + 1, sab = sa1 * (lb + 1);
    const Real AB[3] = {static_cast<Real>(A.center[0] - B.center[0]),
                        static_cast<Real>(A.center[1] - B.center[1]),
                        static_cast<Real>(A.center[2] - B.center[2])};
    const Real ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    const Real fac = static_cast<Real>(A.fac * B.fac * C.fac);

    Real acc_c[15];
    for (int ic = 0; ic < nc; ++ic) acc_c[ic] = static_cast<Real>(0);

    for (int ia_ = 0; ia_ < A.nprim; ++ia_)
      for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
        const Real al = static_cast<Real>(exps[A.prim + ia_]), be = static_cast<Real>(exps[B.prim + ib_]);
        const Real p = al + be, inv_p = static_cast<Real>(1) / p;
        const Real ex = al * be * inv_p * ab2;
        if (ex > static_cast<Real>(80)) continue;
        const Real kab = exp_t(-ex) * static_cast<Real>(coefs[A.prim + ia_]) * static_cast<Real>(coefs[B.prim + ib_]);
        if (fabs_t(kab * fac) < static_cast<Real>(kPairCut)) continue;
        Real P[3], PA[3];
        for (int x = 0; x < 3; ++x) {
          P[x] = (al * static_cast<Real>(A.center[x]) + be * static_cast<Real>(B.center[x])) * inv_p;
          PA[x] = P[x] - static_cast<Real>(A.center[x]);
        }
        for (int ic_ = 0; ic_ < C.nprim; ++ic_) {
          const Real q = static_cast<Real>(exps[C.prim + ic_]), inv_q = static_cast<Real>(1) / q;
          const Real pq = p + q, inv_pq = static_cast<Real>(1) / pq;
          Real PC[3], pc2 = static_cast<Real>(0);
          for (int x = 0; x < 3; ++x) {
            PC[x] = P[x] - static_cast<Real>(C.center[x]);
            pc2 += PC[x] * PC[x];
          }
          const Real rho = p * q * inv_pq, T = rho * pc2;
          const Real pref = static_cast<Real>(2.0 * 17.493418327624862) * inv_p * inv_q / sqrt_t(pq) * kab *
                            static_cast<Real>(coefs[C.prim + ic_]) * fac;
          for (int r = 0; r < nr; ++r) {
            const Real u_r = rys_eval(rys, nr, T, r), w_r = rys_eval(rys, nr, T, nr + r);
            const Real b00 = static_cast<Real>(0.5) * u_r * inv_pq;
            const Real b10 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_p) * inv_p;
            const Real b01 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_q) * inv_q;
            for (int x = 0; x < 3; ++x) {
              const Real c00 = PA[x] - rho * inv_p * u_r * PC[x], c00p = rho * inv_q * u_r * PC[x];
              g[0] = x == 0 ? w_r * pref : static_cast<Real>(1);
              if (E >= 1) g[1] = c00 * g[0];
              for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + static_cast<Real>(e) * b10 * g[e - 1];
              for (int f = 0; f < lc; ++f) {
                const Real* cur = g + ldg * f;
                const Real* prv = g + ldg * (f - 1);
                Real* nxt = g + ldg * (f + 1);
                for (int e = 0; e <= E; ++e) {
                  Real v = c00p * cur[e];
                  if (f) v += static_cast<Real>(f) * b01 * prv[e];
                  if (e) v += static_cast<Real>(e) * b00 * cur[e - 1];
                  nxt[e] = v;
                }
              }
              const Real d = AB[x];
              for (int f = 0; f <= lc; ++f) {
                Real* tf = g + ldg * f;
                for (int a = 0; a <= la; ++a) I[x][a + sab * f] = tf[a];
                for (int b = 1; b <= lb; ++b) {
                  for (int a = 0; a <= E - b; ++a) tf[a] = tf[a + 1] + d * tf[a];
                  for (int a = 0; a <= la; ++a) I[x][a + sa1 * b + sab * f] = tf[a];
                }
              }
            }
            if (E == 0) {
              int ic = 0;
              for (int ic_i = lc; ic_i >= 0; --ic_i)
                for (int ic_j = lc - ic_i; ic_j >= 0; --ic_j, ++ic)
                  acc_c[ic] += I[0][ic_i] * I[1][ic_j] * I[2][lc - ic_i - ic_j];
            } else {
              int ia = 0;
              for (int ia_i = la; ia_i >= 0; --ia_i)
                for (int ia_j = la - ia_i; ia_j >= 0; --ia_j, ++ia) {
                  const int pa2 = la - ia_i - ia_j;
                  int ib = 0;
                  for (int ib_i = lb; ib_i >= 0; --ib_i)
                    for (int ib_j = lb - ib_i; ib_j >= 0; --ib_j, ++ib) {
                      const Real dv =
                          static_cast<Real>(d_cart[(A.cart + ia) + static_cast<i64>(B.cart + ib) * nco] * mult);
                      const int b0 = ia_i + sa1 * ib_i, b1 = ia_j + sa1 * ib_j,
                                b2 = pa2 + sa1 * (lb - ib_i - ib_j);
                      int ic = 0;
                      for (int ic_i = lc; ic_i >= 0; --ic_i)
                        for (int ic_j = lc - ic_i; ic_j >= 0; --ic_j, ++ic)
                          acc_c[ic] +=
                              dv * I[0][b0 + sab * ic_i] * I[1][b1 + sab * ic_j] * I[2][b2 + sab * (lc - ic_i - ic_j)];
                    }
                }
            }
          }
        }
      }
    if (E == 0) {
      const double d0 = d_cart[A.cart + static_cast<i64>(B.cart) * nco] * mult;
      for (int ic = 0; ic < nc; ++ic) sv_t[ic] += static_cast<double>(acc_c[ic]) * d0;
    } else {
      for (int ic = 0; ic < nc; ++ic) sv_t[ic] += static_cast<double>(acc_c[ic]);
    }
  }

  __shared__ double sh_red[4][15];
  const int wib = tid / 32, lane = tid % 32;
  for (int ic = 0; ic < nc; ++ic) {
    double v = any_work ? sv_t[ic] : 0.0;
    for (int m = 16; m > 0; m >>= 1) v += shfl_xor32(v, m);
    if (lane == 0) sh_red[wib][ic] = v;
  }
  __syncthreads();
  if (tid < nc) {
    const double sum = sh_red[0][tid] + sh_red[1][tid] + sh_red[2][tid] + sh_red[3][tid];
    if (sum != 0.0) atomicAdd(&v_cart[C.cart + tid], sum);
  }
}

// One thread per orbital pair k for l_a + l_b <= kSmallLBuildAB and l_a + l_b + l_c <= kSmallLJ.
// Accumulates j_cart[fa, fb] in registers (nab <= 18) with zero sync32() and zero atomics.
template <class Real>
__global__ __launch_bounds__(128) void coulomb_3c_j_build_pairs_small_kernel(
    const Shell* __restrict__ shells, int norb_sh, int naux_sh, const double* __restrict__ exps,
    const double* __restrict__ coefs, const Real* __restrict__ rys, const int* __restrict__ jp_a,
    const int* __restrict__ jp_b, const double* __restrict__ q_pair, int njp, const double* __restrict__ cmax,
    double cmax_max, const double* __restrict__ c_cart, int nco, double* __restrict__ j_cart, double u_lo,
    double u_hi) {
  const int k = blockIdx.x * 128 + threadIdx.x;
  if (k >= njp) return;
  const double qp = q_pair[k];
  if (qp * cmax_max < u_lo) return;
  const Shell A = shells[jp_a[k]], B = shells[jp_b[k]];
  const int la = A.l, lb = B.l;
  if (la + lb > kSmallLBuildAB) return;
  const int na = ncart(la), nb = ncart(lb), nab = na * nb;
  const int E = la + lb, ldg = E + 1;
  const int sa1 = la + 1, sab = sa1 * (lb + 1);
  const Real AB[3] = {static_cast<Real>(A.center[0] - B.center[0]),
                      static_cast<Real>(A.center[1] - B.center[1]),
                      static_cast<Real>(A.center[2] - B.center[2])};
  const Real ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const Real fac_ab = static_cast<Real>(A.fac * B.fac);

  double acc[18];
  for (int ab = 0; ab < nab; ++ab) acc[ab] = 0.0;
  Real g[9];
  Real I[3][12];
  Real cloc[15];
  bool any_c = false;

  for (int c_idx = 0; c_idx < naux_sh; ++c_idx) {
    const double u = qp * cmax[c_idx];
    if (u < u_lo || u >= u_hi) continue;
    const Shell C = shells[norb_sh + c_idx];
    const int lc = C.l;
    if (E + lc > kSmallLJ) continue;
    any_c = true;
    const int nc = ncart(lc);
    const int nr = (E + lc) / 2 + 1;
    const Real fac = fac_ab * static_cast<Real>(C.fac);
    for (int ic = 0; ic < nc; ++ic) cloc[ic] = static_cast<Real>(c_cart[C.cart + ic]);

    for (int ia_ = 0; ia_ < A.nprim; ++ia_)
      for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
        const Real al = static_cast<Real>(exps[A.prim + ia_]), be = static_cast<Real>(exps[B.prim + ib_]);
        const Real p = al + be, inv_p = static_cast<Real>(1) / p;
        const Real ex = al * be * inv_p * ab2;
        if (ex > static_cast<Real>(80)) continue;
        const Real kab = exp_t(-ex) * static_cast<Real>(coefs[A.prim + ia_]) * static_cast<Real>(coefs[B.prim + ib_]);
        if (fabs_t(kab * fac) < static_cast<Real>(kPairCut)) continue;
        Real P[3], PA[3];
        for (int x = 0; x < 3; ++x) {
          P[x] = (al * static_cast<Real>(A.center[x]) + be * static_cast<Real>(B.center[x])) * inv_p;
          PA[x] = P[x] - static_cast<Real>(A.center[x]);
        }
        for (int ic_ = 0; ic_ < C.nprim; ++ic_) {
          const Real q = static_cast<Real>(exps[C.prim + ic_]), inv_q = static_cast<Real>(1) / q;
          const Real pq = p + q, inv_pq = static_cast<Real>(1) / pq;
          Real PC[3], pc2 = static_cast<Real>(0);
          for (int x = 0; x < 3; ++x) {
            PC[x] = P[x] - static_cast<Real>(C.center[x]);
            pc2 += PC[x] * PC[x];
          }
          const Real rho = p * q * inv_pq, T = rho * pc2;
          const Real pref = static_cast<Real>(2.0 * 17.493418327624862) * inv_p * inv_q / sqrt_t(pq) * kab *
                            static_cast<Real>(coefs[C.prim + ic_]) * fac;
          for (int r = 0; r < nr; ++r) {
            const Real u_r = rys_eval(rys, nr, T, r), w_r = rys_eval(rys, nr, T, nr + r);
            const Real b00 = static_cast<Real>(0.5) * u_r * inv_pq;
            const Real b10 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_p) * inv_p;
            const Real b01 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_q) * inv_q;
            for (int x = 0; x < 3; ++x) {
              const Real c00 = PA[x] - rho * inv_p * u_r * PC[x], c00p = rho * inv_q * u_r * PC[x];
              g[0] = x == 0 ? w_r * pref : static_cast<Real>(1);
              if (E >= 1) g[1] = c00 * g[0];
              for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + static_cast<Real>(e) * b10 * g[e - 1];
              for (int f = 0; f < lc; ++f) {
                const Real* cur = g + ldg * f;
                const Real* prv = g + ldg * (f - 1);
                Real* nxt = g + ldg * (f + 1);
                for (int e = 0; e <= E; ++e) {
                  Real v = c00p * cur[e];
                  if (f) v += static_cast<Real>(f) * b01 * prv[e];
                  if (e) v += static_cast<Real>(e) * b00 * cur[e - 1];
                  nxt[e] = v;
                }
              }
              const Real d = AB[x];
              for (int f = 0; f <= lc; ++f) {
                Real* tf = g + ldg * f;
                for (int a = 0; a <= la; ++a) I[x][a + sab * f] = tf[a];
                for (int b = 1; b <= lb; ++b) {
                  for (int a = 0; a <= E - b; ++a) tf[a] = tf[a + 1] + d * tf[a];
                  for (int a = 0; a <= la; ++a) I[x][a + sa1 * b + sab * f] = tf[a];
                }
              }
            }
            int ab = 0;
            for (int ia_i = la; ia_i >= 0; --ia_i)
              for (int ia_j = la - ia_i; ia_j >= 0; --ia_j) {
                const int pa2 = la - ia_i - ia_j;
                for (int ib_i = lb; ib_i >= 0; --ib_i)
                  for (int ib_j = lb - ib_i; ib_j >= 0; --ib_j, ++ab) {
                    const int b0 = ia_i + sa1 * ib_i, b1 = ia_j + sa1 * ib_j,
                              b2 = pa2 + sa1 * (lb - ib_i - ib_j);
                    Real sum = static_cast<Real>(0);
                    int ic = 0;
                    for (int ic_i = lc; ic_i >= 0; --ic_i)
                      for (int ic_j = lc - ic_i; ic_j >= 0; --ic_j, ++ic)
                        sum += cloc[ic] * I[0][b0 + sab * ic_i] * I[1][b1 + sab * ic_j] *
                               I[2][b2 + sab * (lc - ic_i - ic_j)];
                    acc[ab] += static_cast<double>(sum);
                  }
              }
          }
        }
      }
  }
  if (any_c) {
    for (int ab = 0; ab < nab; ++ab) {
      const int ia = ab / nb, ib = ab % nb;
      j_cart[(A.cart + ia) + static_cast<i64>(B.cart + ib) * nco] += acc[ab];
    }
  }
}

// GPU-screened j_fit: one warp per (chunk of orbital pairs, aux shell c), warp-reduces into shared sh_v[nc]
// across the whole chunk and executes a single atomicAdd per ic at the end of the chunk. Pure Real arithmetic.
template <class Real>
__global__ __launch_bounds__(32 * kWarps) void coulomb_3c_j_fit_pairs_kernel(
    const Shell* __restrict__ shells, int norb_sh, const double* __restrict__ exps, const double* __restrict__ coefs,
    const Real* __restrict__ rys, const int* __restrict__ jp_a, const int* __restrict__ jp_b,
    const double* __restrict__ q_pair, const double* __restrict__ dmax, int njp, int chunk_sz,
    const double* __restrict__ q_aux, const double* __restrict__ d_cart, int nco, double* __restrict__ v_cart,
    double u_lo, double u_hi) {
  constexpr int kPL = kPerLane;
  __shared__ Real sh_rw[kWarps][2 * kRysMaxRoots];
  __shared__ Real sh_g[kWarps][3][kG];
  __shared__ Real sh_i[kWarps][3][kI];
  __shared__ double sh_v[kWarps][45];
  const int wib = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int chunk_id = blockIdx.x * kWarps + wib;
  const int k0 = chunk_id * chunk_sz;
  if (k0 >= njp) return;
  const int k1 = k0 + chunk_sz < njp ? k0 + chunk_sz : njp;
  const int c_idx = blockIdx.y;
  const Shell C = shells[norb_sh + c_idx];
  const int lc = C.l, nc = ncart(lc);
  const double qc = q_aux[c_idx];
  double* sv = sh_v[wib];
  for (int ic = lane; ic < nc; ic += 32) sv[ic] = 0.0;
  sync32();

  Real* rw = sh_rw[wib];
  Real(*G)[kG] = sh_g[wib];
  Real(*I)[kI] = sh_i[wib];
  bool any_work = false;

  for (int k = k0; k < k1; ++k) {
    const int sa_idx = jp_a[k], sb_idx = jp_b[k];
    const double mult = (sa_idx == sb_idx) ? 1.0 : 2.0;
    const double u = q_pair[k] * dmax[k] * qc * mult;
    if (u < u_lo || u >= u_hi) continue;
    const Shell A = shells[sa_idx], B = shells[sb_idx];
    const int la = A.l, lb = B.l;
    if (la + lb + lc <= kSmallLJ) continue;
    any_work = true;
    const int na = ncart(la), nb = ncart(lb), nel = na * nb * nc;
    const int nr = (la + lb + lc) / 2 + 1;
    const int E = la + lb, ldg = E + 1;
    const int sa1 = la + 1, sab = sa1 * (lb + 1);
    const int ni = sab * (lc + 1);
    const Real AB[3] = {static_cast<Real>(A.center[0] - B.center[0]),
                        static_cast<Real>(A.center[1] - B.center[1]),
                        static_cast<Real>(A.center[2] - B.center[2])};
    const Real ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    const Real fac = static_cast<Real>(A.fac * B.fac * C.fac);

    for (int e0 = 0; e0 < nel; e0 += 32 * kPL) {
      Real acc[kPL];
      int off[kPL];
      for (int s = 0; s < kPL; ++s) {
        acc[s] = static_cast<Real>(0);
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
          const Real al = static_cast<Real>(exps[A.prim + ia_]), be = static_cast<Real>(exps[B.prim + ib_]);
          const Real p = al + be, inv_p = static_cast<Real>(1) / p;
          const Real ex = al * be * inv_p * ab2;
          if (ex > static_cast<Real>(80)) continue;
          const Real kab = exp_t(-ex) * static_cast<Real>(coefs[A.prim + ia_]) * static_cast<Real>(coefs[B.prim + ib_]);
          if (fabs_t(kab * fac) < static_cast<Real>(kPairCut)) continue;
          Real P[3], PA[3];
          for (int x = 0; x < 3; ++x) {
            P[x] = (al * static_cast<Real>(A.center[x]) + be * static_cast<Real>(B.center[x])) * inv_p;
            PA[x] = P[x] - static_cast<Real>(A.center[x]);
          }
          for (int ic_ = 0; ic_ < C.nprim; ++ic_) {
            const Real q = static_cast<Real>(exps[C.prim + ic_]), inv_q = static_cast<Real>(1) / q;
            const Real pq = p + q, inv_pq = static_cast<Real>(1) / pq;
            Real PC[3], pc2 = static_cast<Real>(0);
            for (int x = 0; x < 3; ++x) {
              PC[x] = P[x] - static_cast<Real>(C.center[x]);
              pc2 += PC[x] * PC[x];
            }
            const Real rho = p * q * inv_pq, T = rho * pc2;
            const Real pref = static_cast<Real>(2.0 * 17.493418327624862) * inv_p * inv_q / sqrt_t(pq) * kab *
                              static_cast<Real>(coefs[C.prim + ic_]) * fac;
            sync32();
            if (lane < 2 * nr) rw[lane] = rys_eval(rys, nr, T, lane);
            sync32();
            for (int r = 0; r < nr; ++r) {
              const Real u_r = rw[r];
              if (lane < 3) {
                const int x = lane;
                const Real b00 = static_cast<Real>(0.5) * u_r * inv_pq;
                const Real b10 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_p) * inv_p;
                const Real b01 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_q) * inv_q;
                const Real c00 = PA[x] - rho * inv_p * u_r * PC[x], c00p = rho * inv_q * u_r * PC[x];
                Real* g = G[x];
                g[0] = x == 0 ? rw[nr + r] * pref : static_cast<Real>(1);
                if (E >= 1) g[1] = c00 * g[0];
                for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + static_cast<Real>(e) * b10 * g[e - 1];
                for (int f = 0; f < lc; ++f) {
                  const Real* cur = g + ldg * f;
                  const Real* prv = g + ldg * (f - 1);
                  Real* nxt = g + ldg * (f + 1);
                  for (int e = 0; e <= E; ++e) {
                    Real v = c00p * cur[e];
                    if (f) v += static_cast<Real>(f) * b01 * prv[e];
                    if (e) v += static_cast<Real>(e) * b00 * cur[e - 1];
                    nxt[e] = v;
                  }
                }
              }
              sync32();
              for (int m = lane; m < 3 * ni; m += 32) {
                const int x = m / ni, j = m % ni;
                const int a = j % sa1, b = (j / sa1) % (lb + 1), f = j / sab;
                const Real* g = G[x] + ldg * f + a;
                const Real d = AB[x];
                Real s = static_cast<Real>(0), binom = static_cast<Real>(1), pw = static_cast<Real>(1);
                for (int kk = b; kk >= 0; --kk) {
                  s += binom * pw * g[kk];
                  binom = binom * static_cast<Real>(kk) / static_cast<Real>(b - kk + 1);
                  pw *= d;
                }
                I[x][j] = s;
              }
              sync32();
              for (int s = 0; s < kPL; ++s) {
                if (e0 + lane + 32 * s >= nel) break;
                const int o = off[s];
                acc[s] += I[0][o & 1023] * I[1][(o >> 10) & 1023] * I[2][o >> 20];
              }
              sync32();
            }
          }
        }
      for (int s = 0; s < kPL; ++s) {
        const int e = e0 + lane + 32 * s;
        if (e < nel) {
          const int ib = (e / nc) % nb, ia = e / (nc * nb);
          acc[s] = static_cast<Real>(static_cast<double>(acc[s]) *
                                     d_cart[(A.cart + ia) + static_cast<i64>(B.cart + ib) * nco] * mult);
        }
      }
      for (int ic_t = 0; ic_t < nc; ++ic_t) {
        double sum = 0.0;
        for (int s = 0; s < kPL; ++s) {
          const int e = e0 + lane + 32 * s;
          if (e < nel && (e % nc) == ic_t) sum += static_cast<double>(acc[s]);
        }
        for (int m = 16; m > 0; m >>= 1) sum += shfl_xor32(sum, m);
        if (lane == 0) sv[ic_t] += sum;
      }
      sync32();
    }
  }
  if (any_work) {
    sync32();
    for (int ic = lane; ic < nc; ic += 32)
      if (sv[ic] != 0.0) atomicAdd(&v_cart[C.cart + ic], sv[ic]);
  }
}

// GPU-screened j_build: one warp per orbital shell pair k, hoists (ia_, ib_) pair loop outside c,
// accumulates j_cart[fa, fb] in registers with ZERO atomics. Pure Real arithmetic.
template <class Real>
__global__ __launch_bounds__(32 * kWarps) void coulomb_3c_j_build_pairs_kernel(
    const Shell* __restrict__ shells, int norb_sh, int naux_sh, const double* __restrict__ exps,
    const double* __restrict__ coefs, const Real* __restrict__ rys, const int* __restrict__ jp_a,
    const int* __restrict__ jp_b, const double* __restrict__ q_pair, int njp, const double* __restrict__ cmax,
    double cmax_max, const double* __restrict__ c_cart, int nco, double* __restrict__ j_cart, double u_lo,
    double u_hi) {
  constexpr int kPL = 8;
  __shared__ Real sh_rw[kWarps][2 * kRysMaxRoots];
  __shared__ Real sh_g[kWarps][3][kG];
  __shared__ Real sh_i[kWarps][3][kI];
  __shared__ Real sh_c[kWarps][45];
  __shared__ int sh_pc[kWarps][45];
  const int wib = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int k = blockIdx.x * kWarps + wib;
  if (k >= njp) return;
  const double qp = q_pair[k];
  if (qp * cmax_max < u_lo) return;

  const Shell A = shells[jp_a[k]], B = shells[jp_b[k]];
  const int la = A.l, lb = B.l;
  const int na = ncart(la), nb = ncart(lb), nab = na * nb;
  const int E = la + lb, ldg = E + 1;
  const int sa1 = la + 1, sab = sa1 * (lb + 1);
  const Real AB[3] = {static_cast<Real>(A.center[0] - B.center[0]),
                      static_cast<Real>(A.center[1] - B.center[1]),
                      static_cast<Real>(A.center[2] - B.center[2])};
  const Real ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const Real fac_ab = static_cast<Real>(A.fac * B.fac);

  Real* rw = sh_rw[wib];
  Real(*G)[kG] = sh_g[wib];
  Real(*I)[kI] = sh_i[wib];
  Real* cloc = sh_c[wib];
  int* pc_off = sh_pc[wib];

  for (int ab0 = 0; ab0 < nab; ab0 += 32 * kPL) {
    double acc[kPL];
    int ab_off[kPL];
    for (int s = 0; s < kPL; ++s) {
      acc[s] = 0.0;
      ab_off[s] = 0;
      const int ab = ab0 + lane + 32 * s;
      if (ab >= nab) continue;
      const int ia = ab / nb, ib = ab % nb;
      int pa[3], pb[3];
      cart_powers(la, ia, pa[0], pa[1], pa[2]);
      cart_powers(lb, ib, pb[0], pb[1], pb[2]);
      for (int x = 0; x < 3; ++x) ab_off[s] |= (pa[x] + sa1 * pb[x]) << (10 * x);
    }
    bool any_c = false;
    for (int c_idx = 0; c_idx < naux_sh; ++c_idx) {
      const double u = qp * cmax[c_idx];
      if (u < u_lo || u >= u_hi) continue;
      const Shell C = shells[norb_sh + c_idx];
      const int lc = C.l, nc = ncart(lc);
      if (la + lb <= kSmallLBuildAB && la + lb + lc <= kSmallLJ) continue;
      any_c = true;
      const int nr = (la + lb + lc) / 2 + 1;
      const int ni = sab * (lc + 1);
      const Real fac = fac_ab * static_cast<Real>(C.fac);
      sync32();
      for (int ic = lane; ic < nc; ic += 32) {
        cloc[ic] = static_cast<Real>(c_cart[C.cart + ic]);
        int pc[3];
        cart_powers(lc, ic, pc[0], pc[1], pc[2]);
        pc_off[ic] = (sab * pc[0]) | ((sab * pc[1]) << 10) | ((sab * pc[2]) << 20);
      }
      sync32();
      for (int ia_ = 0; ia_ < A.nprim; ++ia_)
        for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
          const Real al = static_cast<Real>(exps[A.prim + ia_]), be = static_cast<Real>(exps[B.prim + ib_]);
          const Real p = al + be, inv_p = static_cast<Real>(1) / p;
          const Real ex = al * be * inv_p * ab2;
          if (ex > static_cast<Real>(80)) continue;
          const Real kab = exp_t(-ex) * static_cast<Real>(coefs[A.prim + ia_]) * static_cast<Real>(coefs[B.prim + ib_]);
          if (fabs_t(kab * fac) < static_cast<Real>(kPairCut)) continue;
          Real P[3], PA[3];
          for (int x = 0; x < 3; ++x) {
            P[x] = (al * static_cast<Real>(A.center[x]) + be * static_cast<Real>(B.center[x])) * inv_p;
            PA[x] = P[x] - static_cast<Real>(A.center[x]);
          }
          for (int ic_ = 0; ic_ < C.nprim; ++ic_) {
            const Real q = static_cast<Real>(exps[C.prim + ic_]), inv_q = static_cast<Real>(1) / q;
            const Real pq = p + q, inv_pq = static_cast<Real>(1) / pq;
            Real PC[3], pc2 = static_cast<Real>(0);
            for (int x = 0; x < 3; ++x) {
              PC[x] = P[x] - static_cast<Real>(C.center[x]);
              pc2 += PC[x] * PC[x];
            }
            const Real rho = p * q * inv_pq, T = rho * pc2;
            const Real pref = static_cast<Real>(2.0 * 17.493418327624862) * inv_p * inv_q / sqrt_t(pq) * kab *
                              static_cast<Real>(coefs[C.prim + ic_]) * fac;
            sync32();
            if (lane < 2 * nr) rw[lane] = rys_eval(rys, nr, T, lane);
            sync32();
            for (int r = 0; r < nr; ++r) {
              const Real u_r = rw[r];
              if (lane < 3) {
                const int x = lane;
                const Real b00 = static_cast<Real>(0.5) * u_r * inv_pq;
                const Real b10 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_p) * inv_p;
                const Real b01 = static_cast<Real>(0.5) * (static_cast<Real>(1) - rho * u_r * inv_q) * inv_q;
                const Real c00 = PA[x] - rho * inv_p * u_r * PC[x], c00p = rho * inv_q * u_r * PC[x];
                Real* g = G[x];
                g[0] = x == 0 ? rw[nr + r] * pref : static_cast<Real>(1);
                if (E >= 1) g[1] = c00 * g[0];
                for (int e = 1; e < E; ++e) g[e + 1] = c00 * g[e] + static_cast<Real>(e) * b10 * g[e - 1];
                for (int f = 0; f < lc; ++f) {
                  const Real* cur = g + ldg * f;
                  const Real* prv = g + ldg * (f - 1);
                  Real* nxt = g + ldg * (f + 1);
                  for (int e = 0; e <= E; ++e) {
                    Real v = c00p * cur[e];
                    if (f) v += static_cast<Real>(f) * b01 * prv[e];
                    if (e) v += static_cast<Real>(e) * b00 * cur[e - 1];
                    nxt[e] = v;
                  }
                }
              }
              sync32();
              for (int m = lane; m < 3 * ni; m += 32) {
                const int x = m / ni, j = m % ni;
                const int a = j % sa1, b = (j / sa1) % (lb + 1), f = j / sab;
                const Real* g = G[x] + ldg * f + a;
                const Real d = AB[x];
                Real s = static_cast<Real>(0), binom = static_cast<Real>(1), pw = static_cast<Real>(1);
                for (int kk = b; kk >= 0; --kk) {
                  s += binom * pw * g[kk];
                  binom = binom * static_cast<Real>(kk) / static_cast<Real>(b - kk + 1);
                  pw *= d;
                }
                I[x][j] = s;
              }
              sync32();
              for (int s = 0; s < kPL; ++s) {
                if (ab0 + lane + 32 * s >= nab) break;
                const int o = ab_off[s];
                const int ox = o & 1023, oy = (o >> 10) & 1023, oz = o >> 20;
                Real sum = static_cast<Real>(0);
                for (int ic = 0; ic < nc; ++ic) {
                  const int co = pc_off[ic];
                  sum += cloc[ic] * I[0][ox + (co & 1023)] * I[1][oy + ((co >> 10) & 1023)] * I[2][oz + (co >> 20)];
                }
                acc[s] += static_cast<double>(sum);
              }
              sync32();
            }
          }
        }
    }
    if (any_c) {
      for (int s = 0; s < kPL; ++s) {
        const int ab = ab0 + lane + 32 * s;
        if (ab >= nab) break;
        const int ia = ab / nb, ib = ab % nb;
        j_cart[(A.cart + ia) + static_cast<i64>(B.cart + ib) * nco] += acc[s];
      }
    }
  }
}

// One thread per triple for l_a + l_b + l_c <= kL (kSmallLIp = 4: at most 54 elements, 18 I entries/axis).
// kMode: 0 = full 1/r_12, 1 = erf(omega*r_12)/r_12, 2 = erfc(|omega|*r_12)/r_12.
template <bool kWithB, int kL, int kMode>
__global__ __launch_bounds__(128) void coulomb_3c_ip_small_kernel(const Shell* shells, const double* exps,
                                                                  const double* coefs, const double* rys,
                                                                  const Triple* triples, int ntriples, Outs outs,
                                                                  i64 sa, i64 sb, i64 sc, double omega2) {
  constexpr int kE = kL + 2;  // e up to la + lb + 1 <= kL + 1
  constexpr int kF = kL + 1;  // f up to lc <= kL
  constexpr int kMaxEl = small_max_elements(kL);
  constexpr int kMaxI = small_max_i(kL);
  constexpr int kRoots = (kL + 1) / 2 + 1;
  constexpr int kNo = kWithB ? 6 : 3;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ntriples) return;
  const Triple tr = triples[t];
  const Shell A = shells[tr.a], B = shells[tr.b], C = shells[tr.c];
  const int la = A.l, lb = B.l, lc = C.l;
  const int na = ncart(la), nb = ncart(lb), nc = ncart(lc);
  const int lbt = lb + 1, E = la + lbt, nr = (E + lc) / 2 + 1;
  const int sa1 = la + 1, sab = sa1 * (lbt + 1);
  const double AB[3] = {A.center[0] - B.center[0], A.center[1] - B.center[1], A.center[2] - B.center[2]};
  const double ab2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const double fac = A.fac * B.fac * C.fac;
  double acc[kNo][kMaxEl];
#pragma unroll
  for (int o = 0; o < kNo; ++o)
#pragma unroll
    for (int e = 0; e < kMaxEl; ++e) acc[o][e] = 0.0;
  double I[3][kMaxI];
  double g[kE * kF];
  for (int ia_ = 0; ia_ < A.nprim; ++ia_)
    for (int ib_ = 0; ib_ < B.nprim; ++ib_) {
      const double al = exps[A.prim + ia_], be = exps[B.prim + ib_], p = al + be;
      const double kab = exp(-al * be / p * ab2) * coefs[A.prim + ia_] * coefs[B.prim + ib_];
      if (fabs(kab * fac) < kPairCut) continue;
      const double al2 = 2.0 * al, be2 = 2.0 * be;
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
        if constexpr (kMode == 2) {
          const double theta_sr = omega2 / (rho + omega2);
          if (rho * theta_sr * pc2 > 50.0) continue;
        }
        const double pref0 = 2.0 * 17.493418327624862 / (p * q * sqrt(p + q)) * kab * coefs[C.prim + ic_] * fac;
        for (int pass = 0; pass < (kMode == 2 ? 2 : 1); ++pass) {
          const bool use_erf = (kMode == 1) || (kMode == 2 && pass == 1);
          const double theta = use_erf ? (omega2 / (rho + omega2)) : 1.0;
          const double T = (use_erf ? (rho * theta) : rho) * pc2;
          const double pref = use_erf ? (pref0 * (kMode == 2 ? -sqrt(theta) : sqrt(theta))) : pref0;
          for (int r = 0; r < kRoots; ++r) {
            if (r >= nr) break;
            const double u_raw = rys_value(rys, nr, T, r), w = rys_value(rys, nr, T, nr + r);
            const double u = use_erf ? (u_raw * theta) : u_raw;
            const double b00 = 0.5 * u / (p + q), b10 = 0.5 * (1.0 - rho * u / p) / p,
                         b01 = 0.5 * (1.0 - rho * u / q) / q;
            for (int x = 0; x < 3; ++x) {
              const double c00 = PA[x] - rho / p * u * PC[x], c00p = rho / q * u * PC[x];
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
              const double d = AB[x];
              for (int f = 0; f <= lc; ++f) {
                double* tf = g + kE * f;
                for (int a = 0; a <= la; ++a) I[x][a + sab * f] = tf[a];
                for (int b = 1; b <= lbt; ++b) {
                  for (int a = 0; a <= E - b; ++a) tf[a] = tf[a + 1] + d * tf[a];
                  for (int a = 0; a <= la; ++a) I[x][a + sa1 * b + sab * f] = tf[a];
                }
              }
            }
            int el = 0;
            for (int ia_i = la; ia_i >= 0; --ia_i)
              for (int ia_j = la - ia_i; ia_j >= 0; --ia_j) {
                const int pa[3] = {ia_i, ia_j, la - ia_i - ia_j};
                for (int ib_i = lb; ib_i >= 0; --ib_i)
                  for (int ib_j = lb - ib_i; ib_j >= 0; --ib_j) {
                    const int pb[3] = {ib_i, ib_j, lb - ib_i - ib_j};
                    for (int ic_i = lc; ic_i >= 0; --ic_i)
                      for (int ic_j = lc - ic_i; ic_j >= 0; --ic_j, ++el) {
                        const int pc[3] = {ic_i, ic_j, lc - ic_i - ic_j};
                        double v[3], da[3], db[3];
                        for (int x = 0; x < 3; ++x) {
                          const double* Tx = I[x];
                          const int i0 = pa[x] + sa1 * pb[x] + sab * pc[x];
                          const double val = Tx[i0], up = Tx[i0 + sa1];
                          v[x] = val;
                          da[x] = al2 * (up - AB[x] * val) - (pa[x] ? pa[x] * Tx[i0 - 1] : 0.0);
                          if (kWithB) db[x] = be2 * up - (pb[x] ? pb[x] * Tx[i0 - sa1] : 0.0);
                        }
                        acc[0][el] += da[0] * v[1] * v[2];
                        acc[1][el] += v[0] * da[1] * v[2];
                        acc[2][el] += v[0] * v[1] * da[2];
                        if (kWithB) {
                          acc[kNo > 3 ? 3 : 0][el] += db[0] * v[1] * v[2];
                          acc[kNo > 4 ? 4 : 0][el] += v[0] * db[1] * v[2];
                          acc[kNo > 5 ? 5 : 0][el] += v[0] * v[1] * db[2];
                        }
                      }
                  }
              }
          }
        }
      }
    }
  int el = 0;
  for (int ia = 0; ia < na; ++ia)
    for (int ib = 0; ib < nb; ++ib)
      for (int ic = 0; ic < nc; ++ic, ++el) {
        const i64 fa = A.cart + ia, fb = B.cart + ib, fc = C.cart + ic;
        for (int o = 0; o < 3; ++o) {
          outs.p[o][fa * sa + fb * sb + fc * sc] = acc[o][el];
          if (kWithB) outs.p[o][fb * sa + fa * sb + fc * sc] = acc[kNo > 3 ? 3 + o : 0][el];
        }
      }
}

template <int kMode>
void launch_coulomb_3c_ip(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                          const Triple* triples, int ntriples, Outs o, i64 sa, i64 sb, i64 sc, bool with_b, int nsmall,
                          double omega2) {
  if (nsmall > 0) {
    if (with_b)
      coulomb_3c_ip_small_kernel<true, kSmallLIp, kMode><<<(nsmall + 127) / 128, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, omega2);
    else
      coulomb_3c_ip_small_kernel<false, kSmallLIp, kMode><<<(nsmall + 127) / 128, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, omega2);
    LDFT_CUDA(gpuGetLastError());
  }
  const int rest = ntriples - nsmall;
  if (rest <= 0) return;
  const int blocks = (rest + kWarps - 1) / kWarps;
  coulomb_3c_ip_kernel<kMode><<<blocks, 32 * kWarps, 0, dev.stream()>>>(shells, exps, coefs, rys, triples + nsmall,
                                                                        rest, o, sa, sb, sc, with_b, omega2);
  LDFT_CUDA(gpuGetLastError());
}

}  // namespace

void coulomb_3c_ip(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                   const Triple* triples, int ntriples, double* const out[3], i64 sa, i64 sb, i64 sc, bool with_b,
                   int nsmall, double omega) {
  if (ntriples <= 0) return;
  Outs o{{out[0], out[1], out[2]}};
  const double omega2 = omega * omega;
  if (omega == 0.0)
    launch_coulomb_3c_ip<0>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, with_b, nsmall, 0.0);
  else if (omega > 0.0)
    launch_coulomb_3c_ip<1>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, with_b, nsmall, omega2);
  else
    launch_coulomb_3c_ip<2>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, with_b, nsmall, omega2);
}

int order_small_first(std::vector<Triple>& triples, const std::vector<Shell>& shells, int lmax) {
  auto small = [&](const Triple& t) { return shells[t.a].l + shells[t.b].l + shells[t.c].l <= lmax; };
  const auto it = std::stable_partition(triples.begin(), triples.end(), small);
  return static_cast<int>(it - triples.begin());
}

template <int kMode, typename Real = double>
static void launch_coulomb_3c_mode(Device& dev, const Shell* shells, const double* exps, const double* coefs,
                                   const double* rys, const Triple* triples, int ntriples, const Outs& o, i64 sa,
                                   i64 sb, i64 sc, bool mirror_ab, int nsmall, double omega2, bool compact,
                                   ProductCache cache) {
  if (nsmall > 0) {
    const int nb = (nsmall + 127) / 128;
    if (cache.offsets)
      coulomb_3c_small_kernel<false, kSmallL, kMode, CachedOuts, Real><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, CachedOuts{o, cache.offsets, cache.small}, sa, sb, sc, mirror_ab,
          omega2);
    else
      coulomb_3c_small_kernel<false, kSmallL, kMode, Outs, Real><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, omega2);
    LDFT_CUDA(gpuGetLastError());
  }
  const int rest = ntriples - nsmall;
  if (rest <= 0) return;
  constexpr int kW = std::is_same_v<Real, float> ? 4 : kWarps;
  const int blocks = (rest + kW - 1) / kW;
  if constexpr (kMode == 0 && std::is_same_v<Real, double>) {
    if (!sb && !mirror_ab) {  // zero B stride: one component, as in (P 1 | Q) — always FP64!
      coulomb_3c_kernel<false, 0, 0, true, Outs, double><<<blocks, 32 * kW, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, false, 0.0);
      LDFT_CUDA(gpuGetLastError());
      return;
    }
  }
  if (cache.offsets && compact)
    coulomb_3c_kernel<false, kMode, 7, false, CachedOuts, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, CachedOuts{o, cache.offsets, cache.warp}, sa, sb, sc,
        mirror_ab, omega2);
  else if (kMode == 0 && cache.offsets)
    coulomb_3c_kernel<false, kMode, 0, false, CachedOuts, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, CachedOuts{o, cache.offsets, cache.warp}, sa, sb, sc,
        mirror_ab, omega2);
  else if (compact && dev.fp64_ratio() >= 16)
    coulomb_3c_kernel<false, kMode, 7, false, Outs, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else if (compact)
    coulomb_3c_kernel<false, kMode, 4, false, Outs, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else
    coulomb_3c_kernel<false, kMode, 0, false, Outs, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  LDFT_CUDA(gpuGetLastError());
}

void coulomb_3c(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                const Triple* triples, int ntriples, double* out, i64 sa, i64 sb, i64 sc, bool mirror_ab,
                int nsmall, double omega, bool compact, ProductCache cache, bool f32) {
  if (ntriples <= 0) return;
  Outs o{{out, nullptr, nullptr}};
  const double omega2 = omega * omega;
  if (omega > 0.0)
    launch_coulomb_3c_mode<1>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, mirror_ab, nsmall,
                              omega2, compact, cache);
  else if (omega < 0.0)
    launch_coulomb_3c_mode<2>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, mirror_ab, nsmall,
                              omega2, compact, cache);
  else if (f32 && (sb != 0 || mirror_ab))
    launch_coulomb_3c_mode<0, float>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, mirror_ab,
                                     nsmall, 0.0, compact, cache);
  else
    launch_coulomb_3c_mode<0, double>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, mirror_ab,
                                      nsmall, 0.0, compact, cache);
}

template <int kMode, typename Real = double>
static void launch_coulomb_3c_r_mode(Device& dev, const Shell* shells, const double* exps, const double* coefs,
                                     const double* rys, const Triple* triples, int ntriples, const Outs& o, i64 sa,
                                     i64 sb, i64 sc, int nsmall, double omega2, bool compact, ProductCache cache) {
  constexpr bool mirror_ab = false;
  if (nsmall > 0) {
    const int nb = (nsmall + 127) / 128;
    if (cache.offsets)
      coulomb_3c_small_kernel<true, kSmallLR, kMode, CachedOuts, Real><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, CachedOuts{o, cache.offsets, cache.small}, sa, sb, sc, mirror_ab,
          omega2);
    else
      coulomb_3c_small_kernel<true, kSmallLR, kMode, Outs, Real><<<nb, 128, 0, dev.stream()>>>(
          shells, exps, coefs, rys, triples, nsmall, o, sa, sb, sc, mirror_ab, omega2);
    LDFT_CUDA(gpuGetLastError());
  }
  const int rest = ntriples - nsmall;
  if (rest <= 0) return;
  constexpr int kW = std::is_same_v<Real, float> ? 4 : kWarps;
  const int blocks = (rest + kW - 1) / kW;
  if (cache.offsets && compact)
    coulomb_3c_kernel<true, kMode, 7, false, CachedOuts, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, CachedOuts{o, cache.offsets, cache.warp}, sa, sb, sc,
        mirror_ab, omega2);
  else if (kMode == 0 && cache.offsets)
    coulomb_3c_kernel<true, kMode, 0, false, CachedOuts, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, CachedOuts{o, cache.offsets, cache.warp}, sa, sb, sc,
        mirror_ab, omega2);
  else if (compact && dev.fp64_ratio() >= 16)
    coulomb_3c_kernel<true, kMode, 7, false, Outs, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else if (compact)
    coulomb_3c_kernel<true, kMode, 4, false, Outs, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  else
    coulomb_3c_kernel<true, kMode, 0, false, Outs, Real><<<blocks, 32 * kW, 0, dev.stream()>>>(
        shells, exps, coefs, rys, triples + nsmall, rest, o, sa, sb, sc, mirror_ab, omega2);
  LDFT_CUDA(gpuGetLastError());
}

void coulomb_3c_r(Device& dev, const Shell* shells, const double* exps, const double* coefs, const double* rys,
                  const Triple* triples, int ntriples, double* out, int nc, int c0, i64 component_stride,
                  int nsmall, double omega, bool compact, double* scalar, ProductCache cache, i64 pair_off,
                  i64 pair_stride, bool f32) {
  if (ntriples <= 0) return;
  Outs o{{out, out + component_stride, out + 2 * component_stride}, c0, scalar, pair_off};
  const i64 sa = 1, sb = nc, sc = (pair_stride > 0) ? pair_stride : cart_pairs(nc);
  const double omega2 = omega * omega;
  if (omega > 0.0)
    launch_coulomb_3c_r_mode<1>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, nsmall, omega2,
                                compact, cache);
  else if (omega < 0.0)
    launch_coulomb_3c_r_mode<2>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, nsmall, omega2,
                                compact, cache);
  else if (f32)
    launch_coulomb_3c_r_mode<0, float>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, nsmall, 0.0,
                                       compact, cache);
  else
    launch_coulomb_3c_r_mode<0, double>(dev, shells, exps, coefs, rys, triples, ntriples, o, sa, sb, sc, nsmall, 0.0,
                                        compact, cache);
}

void coulomb_3c_j_fit_pairs(Device& dev, const Shell* shells, int norb_sh, int naux_sh, const double* exps,
                            const double* coefs, const double* rys, const float* rys_f32, const int* jp_a,
                            const int* jp_b, const double* q_pair, const double* dmax, int njp, const double* q_aux,
                            const double* d_cart, int nco, double* v_cart, double u_lo, double u_hi, bool f32) {
  if (njp <= 0 || naux_sh <= 0) return;
  const int sm_target = std::max(1, (4096 + naux_sh - 1) / naux_sh);
  const int sm_chunk = std::max(128, (njp + sm_target - 1) / sm_target);
  const int sm_bx = (njp + sm_chunk - 1) / sm_chunk;
  const int target_chunks = std::max(1, (8192 + naux_sh - 1) / naux_sh);
  const int chunk_sz = std::max(1, (njp + target_chunks - 1) / target_chunks);
  const int nchunks = (njp + chunk_sz - 1) / chunk_sz;
  const int bx = (nchunks + kWarps - 1) / kWarps;
  if (f32) {
    coulomb_3c_j_fit_pairs_small_kernel<float><<<dim3(sm_bx, naux_sh), 128, 0, dev.stream()>>>(
        shells, norb_sh, exps, coefs, rys_f32, jp_a, jp_b, q_pair, dmax, njp, sm_chunk, q_aux, d_cart, nco, v_cart,
        u_lo, u_hi);
    coulomb_3c_j_fit_pairs_kernel<float><<<dim3(bx, naux_sh), 32 * kWarps, 0, dev.stream()>>>(
        shells, norb_sh, exps, coefs, rys_f32, jp_a, jp_b, q_pair, dmax, njp, chunk_sz, q_aux, d_cart, nco, v_cart,
        u_lo, u_hi);
  } else {
    coulomb_3c_j_fit_pairs_small_kernel<double><<<dim3(sm_bx, naux_sh), 128, 0, dev.stream()>>>(
        shells, norb_sh, exps, coefs, rys, jp_a, jp_b, q_pair, dmax, njp, sm_chunk, q_aux, d_cart, nco, v_cart, u_lo,
        u_hi);
    coulomb_3c_j_fit_pairs_kernel<double><<<dim3(bx, naux_sh), 32 * kWarps, 0, dev.stream()>>>(
        shells, norb_sh, exps, coefs, rys, jp_a, jp_b, q_pair, dmax, njp, chunk_sz, q_aux, d_cart, nco, v_cart, u_lo,
        u_hi);
  }
  LDFT_CUDA(gpuGetLastError());
}

void coulomb_3c_j_build_pairs(Device& dev, const Shell* shells, int norb_sh, int naux_sh, const double* exps,
                              const double* coefs, const double* rys, const float* rys_f32, const int* jp_a,
                              const int* jp_b, const double* q_pair, int njp, const double* cmax, double cmax_max,
                              const double* c_cart, int nco, double* j_cart, double u_lo, double u_hi, bool f32) {
  if (njp <= 0 || naux_sh <= 0) return;
  const int sm_blocks = (njp + 127) / 128;
  const int blocks = (njp + kWarps - 1) / kWarps;
  if (f32) {
    coulomb_3c_j_build_pairs_small_kernel<float><<<sm_blocks, 128, 0, dev.stream()>>>(
        shells, norb_sh, naux_sh, exps, coefs, rys_f32, jp_a, jp_b, q_pair, njp, cmax, cmax_max, c_cart, nco, j_cart,
        u_lo, u_hi);
    coulomb_3c_j_build_pairs_kernel<float><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, norb_sh, naux_sh, exps, coefs, rys_f32, jp_a, jp_b, q_pair, njp, cmax, cmax_max, c_cart, nco, j_cart,
        u_lo, u_hi);
  } else {
    coulomb_3c_j_build_pairs_small_kernel<double><<<sm_blocks, 128, 0, dev.stream()>>>(
        shells, norb_sh, naux_sh, exps, coefs, rys, jp_a, jp_b, q_pair, njp, cmax, cmax_max, c_cart, nco, j_cart, u_lo,
        u_hi);
    coulomb_3c_j_build_pairs_kernel<double><<<blocks, 32 * kWarps, 0, dev.stream()>>>(
        shells, norb_sh, naux_sh, exps, coefs, rys, jp_a, jp_b, q_pair, njp, cmax, cmax_max, c_cart, nco, j_cart, u_lo,
        u_hi);
  }
  LDFT_CUDA(gpuGetLastError());
}

}  // namespace ldft::gto
