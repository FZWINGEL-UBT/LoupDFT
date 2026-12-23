// Layer 3 (operators): field integrals and direct contraction of nuclear derivatives in GIAO shielding.
// Ditchfield, Mol. Phys. 27, 789 (1974); Rys, Dupuis & King, JCP 65, 111 (1976).
// Operator conventions: libcint scripts/auto_intor.cl, int1e_{prinvxp,a01gp,giao_a11part}.
#include "operators/gto_magnetic.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/gto_rys.cuh"
#include "operators/gto_ldf.hpp"

namespace ldft::gto {
namespace {

// Expand each density once, not the 21 integral components for each nucleus. The
// spherical columns for a shell are contiguous even for general contractions.
struct Span { int start, count; };

void to_cart(Device& dev, const GtoDf::DevBasis& orb, double* buf, const NuclearShielding& task, double* cart) {
  ArenaScope sc(dev.arena());
  const i64 n = orb.nsph, nc = orb.ncart;
  Span* span = dev.arena().alloc<Span>(nc);
  const int* first = orb.sph_start;
  const int* count = orb.sph_cnt;
  const double* t = orb.c2s;
  parallel_for(dev, n, [=] __device__(i64 j) {
    if (j && first[j - 1] == first[j]) return;
    int k = j + 1;
    while (k < n && first[k] == first[j]) ++k;
    for (int i = 0; i < count[j]; ++i) span[first[j] + i] = {int(j), int(k - j)};
  });
  if (task.factors) {
    // Transform occupied columns, not square densities. Stack Co and all
    // A = 2 Cv U - Co S1_oo in row-major order for a single product.
    const int occ = task.nocc;
    const i64 block = nc * occ;
    const double* factors = task.factors;
    double* x = 4 * block <= n * n ? buf : dev.arena().alloc<double>(4 * block);
    parallel_for(dev, 4 * block, [=] __device__(i64 idx) {
      const i64 f = idx / block, o = idx % occ;
      const i64 u = (idx % block) / occ;
      const Span s = span[u];
      double a = 0;
      for (int i = s.start; i < s.start + s.count; ++i) {
        const i64 j = f ? (f * n + i) * occ + o : o * n + i;
        a += factors[j] * t[u + nc * i];
      }
      x[idx] = a;
    });
    // Column-major output is the transpose of the row-major density.
    // The kernel takes the difference of the two triangles, so 2 A Co^T
    // gives exactly the contraction of D1 = A Co^T - Co A^T.
    gemm_batched(dev, 'T', 'N', nc, 4 * nc, occ, 2.0, x, occ, 0, x, occ, 0, 0.0, cart, nc, 0, 1);
    return;
  }
  double* tmp = dev.arena().alloc<double>(n * nc);
  for (int f = 0; f < 4; ++f) {
    dev.upload(buf, f ? task.d1 + (f - 1) * n * n : task.dm, n * n * sizeof(double));
    parallel_for(dev, n * nc, [=] __device__(i64 idx) {
      const i64 v = idx / nc, u = idx % nc;
      const Span s = span[u];
      double a = 0;
      for (int i = s.start; i < s.start + s.count; ++i) a += buf[v * n + i] * t[u + nc * i];
      tmp[idx] = a;
    });
    parallel_for(dev, nc * nc, [=] __device__(i64 idx) {
      const i64 v = idx / nc, u = idx % nc;
      const Span s = span[v];
      double a = 0;
      for (int i = s.start; i < s.start + s.count; ++i) a += tmp[i * nc + u] * t[v + nc * i];
      cart[f * nc * nc + idx] = a;
    });
  }
}

// One axis at one root. I(a,b) = <(r-A)^a (r-B)^b>, for a normal with
// mean P-u(P-C), variance (1-u)/(2p). Upper powers include the operator's raises.
__device__ inline void moments(double* g, int stride, int la, int max_b, double ma, double mb, double var) {
  const int row = stride * (max_b + 1);
  g[0] = 1;
  g[stride] = mb;
  for (int b = 1; b < max_b; ++b)
    g[(b + 1) * stride] = mb * g[b * stride] + b * var * g[(b - 1) * stride];
  for (int a = 0; a < la; ++a) {
    for (int b = 0; b <= max_b; ++b) {
      const int i = a * row + b * stride;
      double t = ma * g[i];
      if (a) t += a * var * g[i - row];
      if (b) t += b * var * g[i - stride];
      g[i + row] = t;
    }
  }
}

struct Axis {
  double s, r;  // ab and (r-B)ab
  double d, dr; // derivatives of those products
  double k, rk; // a db/dr and (r-B)a db/dr
};

__device__ inline Axis axis(const double* g, int stride, int lb, int a, int b, double u, double pc2p, double beta2) {
  const int row = (lb + 3) * stride;
  g += a * row + b * stride;
  const double s = g[0], r = g[stride];
  const double down = b ? b * g[-stride] : 0;
  // Gaussian integration by parts gives <d(F exp(-p(r-P)^2))> =
  // u (2p(P-C)<F> + <F'>). Avoid subtracting the two large orbital derivatives.
  const double d = u * (pc2p * s + (a ? a * g[-row] : 0) + down);
  const double dr = u * (pc2p * r + (a ? a * g[stride - row] : 0) + (b + 1) * s);
  return {s, r, d, dr, down - beta2 * r, b * s - beta2 * g[2 * stride]};
}

// One column of each tensor. The angular momentum operator is (grad a x grad b)_k;
// replacing grad a by the total derivative in this cross product cancels the ket-ket term.
// Q is its first position moment, including the derivative of r on a differentiated axis.
// The London phase gives (A-B) x Q / 2. Combine with the trace-subtracted mixed term
// *before* using bra/ket symmetry: separately the two contributions need both triangles.
template <int k>
__device__ inline void column(const Axis* g, const double* ab, const double* b, double w, const double* den,
                               double* acc) {
  constexpr int i = (k + 1) % 3, j = (k + 2) % 3;
  const Axis &x = g[i], &y = g[j], &z = g[k];
  const double cross = x.d * y.k - y.d * x.k;
  const double p = cross * z.s;
  const double qi = (x.dr * y.k - x.rk * y.d) * z.s + b[i] * p;
  const double qj = (x.d * y.rk - x.k * y.dr) * z.s + b[j] * p;
  const double qk = cross * z.r + b[k] * p;
  const double h = 0.5 * w * den[0];
  acc[3 * i + k] += h * (ab[j] * qk - ab[k] * qj - x.d * y.s * z.r);
  acc[3 * j + k] += h * (ab[k] * qi - ab[i] * qk - x.s * y.d * z.r);
  acc[3 * k + k] += h * (ab[i] * qj - ab[j] * qi + (x.dr * y.s + x.s * y.dr) * z.s);
  #pragma unroll
  for (int f = 0; f < 3; ++f) acc[9 + 3 * f + k] += w * p * den[1 + f];
}

__device__ inline void powers(int l, int m, int* a) {
  int t = 0;
  while (m > t) m -= ++t;
  a[0] = l - t;
  a[1] = t - m;
  a[2] = m;
}

constexpr int kWarps = 2;
constexpr int kComponents = 18;
static_assert(3 * ((kMaxLPair + 3) / 2 + 1) <= 32);

// One warp walks a stripe of the shell triangle for one nucleus. Lanes build
// (axis,root) tables in parallel, then consume (Cartesian pair,root) products.
__global__ void magnetic_kernel(GtoDf::DevBasis orb, const double* rys, const double* centres, double uniform_zeta,
                                const double* zetas, const double* density, const i64* list, i64 listed, int pitch,
                                double* partial) {
  extern __shared__ double shared[];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int stripe = kWarps * blockIdx.x + warp, stripes = kWarps * gridDim.x;
  const int atom = blockIdx.y;
  const double* c = centres + 3 * atom;
  const double zeta = zetas ? zetas[atom] : uniform_zeta;
  double* rw = shared + warp * pitch;
  const i64 nc = orb.ncart, nn = nc * nc;
  double acc[kComponents] = {};
  for (i64 at = stripe; at < listed; at += stripes) {
    const i64 pair = list[at];
    const int ia = int(sqrt(2.0 * pair + 0.25) - 0.5), ib = pair - i64(ia) * (ia + 1) / 2;
    const Shell a = orb.shells[ia], b = orb.shells[ib];
    const int na = (a.l + 1) * (a.l + 2) / 2, nb = (b.l + 1) * (b.l + 2) / 2;
    const int nr = (a.l + b.l + 3) / 2 + 1, stride = 3 * nr;
    double* g = rw + 2 * nr;
    double ab[3], ab2 = 0;
    #pragma unroll
    for (int x = 0; x < 3; ++x) {
      ab[x] = a.center[x] - b.center[x];
      ab2 += ab[x] * ab[x];
    }
    for (int m = a.prim; m < a.prim + a.nprim; ++m)
      for (int n = b.prim; n < b.prim + b.nprim; ++n) {
        const double alpha = orb.exps[m], beta = orb.exps[n], p = alpha + beta;
        const double theta = zeta == 0 ? 1 : zeta / (p + zeta);
        const double pref = 6.283185307179586 * a.fac * b.fac * orb.coefs[m] * orb.coefs[n] *
                            exp(-alpha * beta / p * ab2) * sqrt(theta) / p;
        if (pref == 0) continue;
        double pc[3], pc2 = 0;
        #pragma unroll
        for (int x = 0; x < 3; ++x) {
          pc[x] = (b.center[x] - c[x]) + (alpha / p) * ab[x];
          pc2 += pc[x] * pc[x];
        }
        sync32();
        if (lane < 2 * nr) rw[lane] = rys_value(rys, nr, p * theta * pc2, lane) * (lane < nr ? theta : pref);
        sync32();
        if (lane < stride) {
          const int x = lane % 3;
          // Keep the two triples in registers, not lane-indexed local memory.
          const double delta = x == 0 ? ab[0] : x == 1 ? ab[1] : ab[2];
          const double u = rw[lane / 3], shift = u * (x == 0 ? pc[0] : x == 1 ? pc[1] : pc[2]);
          moments(g + lane, stride, a.l, b.l + 2, -beta / p * delta - shift, alpha / p * delta - shift,
                  (1 - u) / (2 * p));
        }
        sync32();
        for (int e = lane; e < nr * na * nb; e += 32) {
          const int r = e % nr, mu = (e / nr) / nb, nu = (e / nr) % nb;
          const int u = a.cart + mu, v = b.cart + nu;
          if (u < v) continue;
          int pa[3], pb[3];
          powers(a.l, mu, pa);
          powers(b.l, nu, pb);
          Axis ax[3];
          #pragma unroll
          for (int x = 0; x < 3; ++x)
            ax[x] = axis(g + 3 * r + x, stride, b.l, pa[x], pb[x], rw[r], 2 * p * pc[x], 2 * beta);
          // Trace(H D): mixed operator symmetric, momentum operator antisymmetric.
          double den[4];
          den[0] = density[v * nc + u] + (u == v ? 0 : density[u * nc + v]);
          #pragma unroll
          for (int f = 1; f < 4; ++f) den[f] = density[f * nn + v * nc + u] - density[f * nn + u * nc + v];
          const double w = rw[nr + r];
          column<0>(ax, ab, b.center, w, den, acc);
          column<1>(ax, ab, b.center, w, den, acc);
          column<2>(ax, ab, b.center, w, den, acc);
        }
      }
  }
  #pragma unroll
  for (int t = 0; t < kComponents; ++t) {
    double sum = acc[t];
    #pragma unroll
    for (int mask = 16; mask; mask /= 2) sum += shfl_xor32(sum, mask);
    if (lane == 0) partial[(atom * kComponents + t) * stripes + stripe] = sum;
  }
}

// One warp per shell pair. In the expensive nuclear sum, process several nuclei
// together: one lane per Rys value, then one per (axis,root), then one per
// Cartesian pair. Small shells split the root sum among copies of the pair.
constexpr int kNodes = 8;
constexpr int kTiles = 4;
static_assert(kCompactLOrb == 3 && 10 * 10 <= 32 * kTiles);
constexpr int kAxisPitch = ((kCompactLOrb + 1) * (kCompactLOrb + 2)) | 1;
constexpr int kCorePitch = kNodes * (2 + 3 * kAxisPitch);
static_assert(kCorePitch >= 4 * 100 + 3 * (kCompactLOrb + 2) * (kCompactLOrb + 3));

__device__ inline double pair_factor(const GtoDf::DevBasis& orb, const Shell& a, const Shell& b,
                                     int m, int n, double ab2) {
  const double alpha = orb.exps[m], beta = orb.exps[n];
  const double e = alpha * beta / (alpha + beta) * ab2;
  // Even the highest (f,f) polynomial here multiplies an exp(-100) tail.
  if (e > 100) return 0;
  return a.fac * b.fac * orb.coefs[m] * orb.coefs[n] * exp(-e);
}

// V and its three moments about B. Carry the absolute origin only in the final
// phase; neither the product-centre differences nor the quadrature uses it.
__device__ inline void core_nuclear(const GtoDf::DevBasis& orb, const Shell& a, const Shell& b,
                                    const double* ab, double ab2, int nel, int nb, const double* rys,
                                    const double* xyz, const double* charges, int natm, double* work) {
  const int lane = threadIdx.x % 32;
  const int nr = (a.l + b.l + 1) / 2 + 1;
  const int batch = kNodes / nr, nodes = batch * nr;
  const int width = nel <= 4 ? 4 : nel <= 8 ? 8 : nel <= 16 ? 16 : 32;
  const int pitch = ((a.l + 1) * (b.l + 2)) | 1;
  double* rw = work;
  double* g = rw + 2 * nodes;
  int off[kTiles][3];
  double acc[kTiles][4] = {};
  #pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    const int e = lane % width + 32 * t;
    if (e >= nel) continue;
    int pa[3], pb[3];
    powers(a.l, e / nb, pa);
    powers(b.l, e % nb, pb);
    #pragma unroll
    for (int x = 0; x < 3; ++x) off[t][x] = x * nodes * pitch + pa[x] * (b.l + 2) + pb[x];
  }
  for (int m = a.prim; m < a.prim + a.nprim; ++m)
    for (int n = b.prim; n < b.prim + b.nprim; ++n) {
      const double fac = pair_factor(orb, a, b, m, n, ab2);
      if (fac == 0) continue;
      const double alpha = orb.exps[m], beta = orb.exps[n], p = alpha + beta;
      const double fa = -beta / p, fb = alpha / p, pref = -6.283185307179586 * fac / p;
      for (int first = 0; first < natm; first += batch) {
        const int atom = first + lane % batch;
        double pc[3], pc2 = 0;
        #pragma unroll
        for (int x = 0; x < 3; ++x) {
          const double c = atom < natm ? xyz[3 * atom + x] : 0;
          pc[x] = alpha > beta ? (a.center[x] - c) + fa * ab[x] : (b.center[x] - c) + fb * ab[x];
          pc2 += pc[x] * pc[x];
        }
        sync32();
        if (lane < 2 * nodes) {
          double v = atom < natm ? rys_value(rys, nr, p * pc2, lane / batch) : 0;
          if (lane >= nodes && atom < natm) v *= pref * charges[atom];
          rw[lane] = v;
        }
        sync32();
        if (lane < 3 * nodes) {
          const int x = lane / nodes;
          const double delta = x == 0 ? ab[0] : x == 1 ? ab[1] : ab[2];
          const double u = rw[lane % nodes], shift = u * (x == 0 ? pc[0] : x == 1 ? pc[1] : pc[2]);
          moments(g + lane * pitch, 1, a.l, b.l + 1, fa * delta - shift, fb * delta - shift, (1 - u) / (2 * p));
        }
        sync32();
        for (int r = lane / width; r < nodes; r += 32 / width) {
          const double* root = g + r * pitch;
          const double w = rw[nodes + r];
          #pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            if (lane % width + 32 * t >= nel) continue;
            const double *x = root + off[t][0], *y = root + off[t][1], *z = root + off[t][2];
            const double xy = w * x[0] * y[0];
            acc[t][0] += xy * z[0];
            acc[t][1] += w * x[1] * y[0] * z[0];
            acc[t][2] += w * x[0] * y[1] * z[0];
            acc[t][3] += xy * z[1];
          }
        }
      }
    }
  sync32();
  // Reuse the root tables for the contracted moments during the kinetic pass.
  #pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    const int e = lane + 32 * t;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      double v = acc[t][j];
      if (t == 0)
        for (int d = 16; d >= width; d /= 2) v += shfl_xor32(v, d);
      if (e < nel) work[j * nel + e] = v;
    }
  }
  sync32();
}

struct FreeAxis {
  double s, ra, rb;  // ab, (r-A)ab, (r-B)ab
  double da, db;     // polynomial derivatives only (radial part has zero angular momentum)
  double k, rk;      // (grad a)(grad b)/2 and its moment about B
};

__device__ inline FreeAxis free_axis(const double* g, int row, int a, int b, double alpha, double beta) {
  g += a * row + b;
  const double da = a ? a * g[-row] : 0, db = b ? b * g[-1] : 0;
  double k[2];
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    double v = 2 * alpha * beta * g[row + 1 + j];
    if (a) v -= a * beta * g[-row + 1 + j];
    if (b) v -= b * alpha * g[row - 1 + j];
    if (a && b) v += 0.5 * a * b * g[-row - 1 + j];
    k[j] = v;
  }
  return {g[0], g[row], g[1], da, db, k[0], k[1]};
}

// libcint src/autocode/intor1.c: -igO = (A-B) x <a|r O|b>/2 for O=1,T,V;
// -giao_irjxp/2 = -<a|(r-B) x grad b>/2. Integrate T by parts *including*
// the derivative of r. Its extra (A-B) x <a|grad b>/4 combines with irjxp
// to give (J_a-J_b)/4, J_i the angular derivative about its own centre.
// This avoids both a large ket Laplacian and a cancellation of radial terms.
__device__ inline void core_free(const FreeAxis* f, double w, double* s, double* h, double* angular) {
  s[0] += w * f[0].s * f[1].s * f[2].s;
  #pragma unroll
  for (int k = 0; k < 3; ++k) {
    const FreeAxis &x = f[(k + 1) % 3], &y = f[(k + 2) % 3], &z = f[k];
    const double xy = x.s * y.s;
    s[k + 1] += w * xy * z.rb;
    h[0] += w * xy * z.k;
    h[k + 1] += w * (xy * z.rk + (x.k * y.s + x.s * y.k) * z.rb);
    angular[k] += 0.25 * w * z.s * ((x.ra * y.da - y.ra * x.da) - (x.rb * y.db - y.rb * x.db));
  }
}

__global__ void core_kernel(GtoDf::DevBasis orb, const double* rys, const double* xyz, const double* charges,
                            int natm, int begin, int end, int cbase, i64 plane, double* cart) {
  extern __shared__ double shared[];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const i64 pair = i64(blockIdx.x) * kWarps + warp;
  const int row = begin + pair / orb.nshell, col = pair % orb.nshell;
  if (row >= end || (col > row && col < end)) return;
  // Canonical orientation even across rank boundaries. Mirror only within
  // this rank; the other owner computes the same pair in the same order.
  const Shell a = orb.shells[row >= col ? row : col], b = orb.shells[row >= col ? col : row];
  const int na = (a.l + 1) * (a.l + 2) / 2, nb = (b.l + 1) * (b.l + 2) / 2, nel = na * nb;
  double ab[3], ab2 = 0;
  #pragma unroll
  for (int x = 0; x < 3; ++x) {
    ab[x] = a.center[x] - b.center[x];
    ab2 += ab[x] * ab[x];
  }
  double* v = shared + warp * kCorePitch;
  core_nuclear(orb, a, b, ab, ab2, nel, nb, rys, xyz, charges, natm, v);
  double* g = v + 4 * nel;
  const int stride = b.l + 3, pitch = (a.l + 2) * stride;
  for (int base = 0; base < nel; base += 32) {
    const int e = base + lane;
    int pa[3], pb[3];
    powers(a.l, e / nb, pa);
    powers(b.l, e % nb, pb);
    double s[4] = {}, h[4] = {}, angular[3] = {};
    for (int m = a.prim; m < a.prim + a.nprim; ++m)
      for (int n = b.prim; n < b.prim + b.nprim; ++n) {
        const double fac = pair_factor(orb, a, b, m, n, ab2);
        if (fac == 0) continue;
        const double alpha = orb.exps[m], beta = orb.exps[n], p = alpha + beta;
        sync32();
        if (lane < 3) {
          const double d = lane == 0 ? ab[0] : lane == 1 ? ab[1] : ab[2];
          moments(g + lane * pitch, 1, a.l + 1, b.l + 2, -beta / p * d, alpha / p * d, 0.5 / p);
        }
        sync32();
        if (e < nel) {
          FreeAxis f[3];
          #pragma unroll
          for (int x = 0; x < 3; ++x)
            f[x] = free_axis(g + x * pitch, stride, pa[x], pb[x], alpha, beta);
          core_free(f, 5.568327996831708 * fac / (p * sqrt(p)), s, h, angular);
        }
      }
    const int u = a.cart + e / nb, w = b.cart + e % nb;
    if (e >= nel || u < w) continue;
    #pragma unroll
    for (int j = 0; j < 4; ++j) h[j] += v[j * nel + e];
    double val[8];
    val[0] = s[0];
    val[1] = h[0];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int i = (k + 1) % 3, j = (k + 2) % 3;
      // Compensate the origin term when the two centres lie far along the same ray.
      const double prod = ab[j] * b.center[i];
      const double phase = fma(ab[i], b.center[j], -prod) - fma(ab[j], b.center[i], -prod);
      val[2 + k] = 0.5 * (phase * s[0] + (ab[i] * s[1 + j] - ab[j] * s[1 + i]));
      val[5 + k] = 0.5 * (phase * h[0] + (ab[i] * h[1 + j] - ab[j] * h[1 + i])) + angular[k];
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (col < end) cart[j * plane + i64(u - cbase) * orb.ncart + w] = u == w && j >= 2 ? 0 : val[j];
      if (col >= begin && u != w) cart[j * plane + i64(w - cbase) * orb.ncart + u] = j < 2 ? val[j] : -val[j];
    }
  }
}

}  // namespace

void CoreGiao::integrate(Device& dev, const GtoDf::DevBasis& orb, const double* rys, int rank, int size) const {
  LDFT_REQUIRE(lmax <= kCompactLOrb, "GIAO core integrals require orbital shells through f");
  const int begin = i64(orb.nshell) * rank / size, end = i64(orb.nshell) * (rank + 1) / size;
  if (begin == end) return;
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  const i64 nc = orb.ncart, n = orb.nsph;
  // Shell cuts to Cartesian and output rows. No host copy of the basis or of
  // any other rank's matrix, including in the two sparse basis transforms.
  int cuts[4] = {0, 0, orb.ncart, orb.nsph};
  if (size > 1) {
    int* bounds = ar.alloc<int>(4);
    parallel_for(dev, 2, [=] __device__(i64 i) {
      const int sh = i ? end : begin;
      const int c = sh == orb.nshell ? orb.ncart : orb.shells[sh].cart;
      int lo = 0, hi = orb.nsph;
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (orb.sph_start[mid] < c) lo = mid + 1;
        else hi = mid;
      }
      bounds[2 * i] = c;
      bounds[2 * i + 1] = lo;
    });
    dev.download(cuts, bounds, sizeof(cuts));
  }
  const i64 plane = (cuts[2] - cuts[0]) * nc;
  const int rows = cuts[3] - cuts[1];
  double* cart = ar.alloc<double>(8 * plane);
  double* xyz = ar.alloc<double>(4LL * natm);
  double* z = xyz + 3 * natm;
  dev.upload(xyz, centres, 3 * natm * sizeof(double));
  dev.upload(z, charges, natm * sizeof(double));
  const i64 pairs = i64(end - begin) * orb.nshell;
  const int blocks = (pairs + kWarps - 1) / kWarps;
  core_kernel<<<blocks, 32 * kWarps, kWarps * kCorePitch * sizeof(double), dev.stream()>>>(
      orb, rys, xyz, z, natm, begin, end, cuts[0], plane, cart);
  LDFT_CUDA(gpuGetLastError());
  double* tmp = ar.alloc<double>(rows * nc);
  double* ao = ar.alloc<double>(rows * n);
  for (int j = 0; j < 8; ++j) {
    sph_axis(dev, orb, cuts[1], rows, cuts[0], nc, 1, cart + j * plane, tmp);
    sph_axis(dev, orb, 0, n, 0, 1, rows, tmp, ao);
    dev.download(out + (j * n + cuts[1]) * n, ao, rows * n * sizeof(double));
  }
}

void NuclearShielding::contract(Device& dev, const GtoDf::DevBasis& orb, const double* rys, double* d_mat,
                               int begin, int end) const {
  if (begin == end) return;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  double* cart = ar.alloc<double>(4LL * orb.ncart * orb.ncart);
  to_cart(dev, orb, d_mat, *this, cart);
  const int nr = (2 * lmax + 3) / 2 + 1;
  const int pitch = nr * (2 + 3 * (lmax + 1) * (lmax + 3));
  const int batch = std::min(128, end - begin);
  // Shell pairs that can contribute: largest density element times the Gaussian product, with a margin for the
  // derivative and moment factors. Distant pairs dominate the triangle of a large system.
  const i64 pairs = i64(orb.nshell) * (orb.nshell + 1) / 2;
  i64* list = ar.alloc<i64>(pairs);
  i64 listed = 0;
  {
    unsigned char* keep = ar.alloc<unsigned char>(pairs);
    const i64 nc = orb.ncart;
    const GtoDf::DevBasis basis = orb;
    parallel_for(dev, pairs, [=] __device__(i64 pair) {
      const int ia = int(sqrt(2.0 * pair + 0.25) - 0.5), ib = pair - i64(ia) * (ia + 1) / 2;
      const Shell a = basis.shells[ia], b = basis.shells[ib];
      double ab2 = 0, bound = 0, largest = 0;
      for (int x = 0; x < 3; ++x) ab2 += (a.center[x] - b.center[x]) * (a.center[x] - b.center[x]);
      for (int m = a.prim; m < a.prim + a.nprim; ++m)
        for (int n = b.prim; n < b.prim + b.nprim; ++n) {
          const double p = basis.exps[m] + basis.exps[n];
          bound += fabs(a.fac * b.fac * basis.coefs[m] * basis.coefs[n]) *
                   exp(-basis.exps[m] * basis.exps[n] / p * ab2) * (2 * p + 1 / p);
        }
      bound *= 6.283185307179586 * (1 + ab2);
      for (int u = a.cart; u < a.cart + (a.l + 1) * (a.l + 2) / 2; ++u)
        for (int v = b.cart; v < b.cart + (b.l + 1) * (b.l + 2) / 2; ++v)
          for (int f = 0; f < 4; ++f)
            largest = fmax(largest, fmax(fabs(cart[(f * nc + v) * nc + u]), fabs(cart[(f * nc + u) * nc + v])));
      keep[pair] = bound * largest > 1e-13;
    });
    std::vector<unsigned char> host(pairs);
    dev.download(host.data(), keep, pairs);
    std::vector<i64> kept;
    for (i64 q = 0; q < pairs; ++q)
      if (host[q]) kept.push_back(q);
    listed = static_cast<i64>(kept.size());
    if (listed) dev.upload(list, kept.data(), listed * sizeof(i64));
  }
  const int blocks = std::max<i64>(1, std::min<i64>((listed + kWarps - 1) / kWarps, std::min(2048, 16384 / batch)));
  const int stripes = kWarps * blocks;
  double* partial = ar.alloc<double>(kComponents * batch * stripes);
  double* result = ar.alloc<double>(kComponents * batch);
  double* xyz = ar.alloc<double>((zetas ? 4 : 3) * batch);
  double* widths = zetas ? xyz + 3 * batch : nullptr;
  for (int a = begin; a < end; a += batch) {
    const int count = std::min(batch, end - a);
    dev.upload(xyz, centres + 3 * a, 3 * count * sizeof(double));
    if (widths) dev.upload(widths, zetas + a, count * sizeof(double));
    // The synchronous upload already waits for the density. Only the owner
    // of atom zero records the boundary, even when some ranks have no atoms.
    if (a == 0 && contraction_start) *contraction_start = std::chrono::steady_clock::now();
    magnetic_kernel<<<dim3(blocks, count), 32 * kWarps, kWarps * pitch * sizeof(double), dev.stream()>>>(
        orb, rys, xyz, zeta, widths, cart, list, listed, pitch, partial);
    LDFT_CUDA(gpuGetLastError());
    reduce_rows(dev, kComponents * count, stripes,
                [=] __device__(i64 row, i64 col) { return partial[row * stripes + col]; }, result);
    dev.download(out + kComponents * a, result, kComponents * count * sizeof(double));
  }
}

void GtoDf::giao_nuclei(const NuclearShielding& task, double* d_mat) {
  task.contract(dev_, orb_, rys_, d_mat, 0, task.natm);
}

void GtoLdf::giao_nuclei(const NuclearShielding& task, double* d_mat) {
  task.contract(dev_, orb_, rys_, d_mat, 0, task.natm);
}

namespace {

// curl(mu x r/r^3) convolved with G_a = Hessian(erf(sqrt(a) r)/r) + 4 pi G_a I.
// The distributional contact gives T_a(0)=8 pi G_a(0) I/3. Store u I + v r r^T.
// For a remote compensated pair subtract the common dipole analytically, not in FP64.
constexpr double kInvSqrtPi = 0.56418958354775628695;
struct Field { double u, v; };

Field dipole(double a, double rr, bool tail) {
  const double t = a * rr, w = 4 * kInvSqrtPi * a * std::sqrt(a);
  if (t < 1.e-3) {
    return {w * (2./3 + t * (-4./5 + t * (3./7 + t * (-4./27 + t * 5./132)))),
            w * a * (2./5 + t * (-2./7 + t * (1./9 - t/33)))};
  }
  const double s = std::sqrt(t), e = std::exp(-t);
  const double g = w * e;
  const double f = ((tail ? -std::erfc(s) : std::erf(s)) - 2 * kInvSqrtPi * s * e) / (rr * std::sqrt(rr));
  return {g - f, (3 * f - g) / rr};
}

double effective(double a, double zeta) {
  if (zeta == 0) return a;
  const double lo = std::min(a, zeta);
  return lo / (1 + lo / std::max(a, zeta));
}

// Broad probes or close exponents: integrate dT/da instead of subtracting
// near-equal fields. Two Gauss points have O((da/a)^4) relative truncation.
Field narrow_difference(double a, double da, double rr) {
  Field result{};
  for (int sign : {-1, 1}) {
    const double x = a + da * (.5 + sign * .28867513459481288225);
    const double w = 2 * kInvSqrtPi * da * std::sqrt(x) * std::exp(-x * rr);
    result.u += w * (1 - x * rr);
    result.v += w * x;
  }
  return result;
}

void add_field(double* out, int stride, const double* map, int count, const double* r, Field field) {
  for (int x = 0; x < 3; ++x) {
    const double* col = map + x * count;
    for (int j = 0; j < count; ++j) {
      const double dot = field.v * (r[0] * col[j] + r[1] * col[3 * count + j] + r[2] * col[6 * count + j]);
      for (int y = 0; y < 3; ++y)
        out[(3 * x + y) * stride + j] += field.u * col[3 * y * count + j] + r[y] * dot;
    }
  }
}

}  // namespace

void magnetic_contract(int n, const double* sites, int m, const double* probes, const double* zeta,
                       double p, double q, double ppm, int nc, const double* c, int nd, const double* d,
                       double* out, bool combine) {
  LDFT_REQUIRE(n > 0 && m > 0 && sites && probes && zeta && out && p > q && q > 0 && std::isfinite(p),
               "invalid magnetic contraction sites or widths");
  LDFT_REQUIRE(nc >= 0 && nd >= 0 && (!nc || c) && (!nd || d) && (!combine || (nc <= 1 && nd <= 1)),
               "invalid magnetic map dimensions");
  const int stride = combine ? 1 : nc + nd;
  std::fill_n(out, 9LL * m * stride, 0.);
  if (!nc && !nd) return;
  for (int i = 0; i < m; ++i) {
    const double z = zeta[i];
    LDFT_REQUIRE(z >= 0 && std::isfinite(z), "invalid observation exponent");
    const double aq = effective(q, z), ap = nc ? effective(p, z) : 0.;
    const double da = z == 0 ? p - q : (p - q) * (ap / p) * (aq / q);
    const bool narrow = nc && da < 1.e-4 * aq;
    double* dest = out + 9LL * i * stride;
    for (int a = 0; a < n; ++a) {
      double r[3], rr = 0;
      for (int k = 0; k < 3; ++k) {
        r[k] = probes[3 * i + k] - sites[3 * a + k];
        rr += r[k] * r[k];
      }
      const bool tail = nc && !narrow && aq * rr > 1.;
      Field low{};
      if (nd || !narrow) low = dipole(aq, rr, tail);
      if (nc) {
        Field diff;
        if (narrow) diff = narrow_difference(aq, da, rr);
        else {
          const Field high = dipole(ap, rr, tail);
          diff = {high.u - low.u, high.v - low.v};
        }
        add_field(dest, stride, c + 9LL * a * nc, nc, r, diff);
      }
      if (nd) {
        if (tail) {
          const double inv3 = 1 / (rr * std::sqrt(rr));
          low.u -= inv3;
          low.v += 3 * inv3 / rr;
        }
        add_field(dest + (combine ? 0 : nc), stride, d + 9LL * a * nd, nd, r, low);
      }
    }
    for (int k = 0; k < 9 * stride; ++k) dest[k] *= ppm;
  }
}

void magnetic_readout(int n, const double* sites, const double* z, int m, const double* probes,
                      const double* zeta, double p, double q, double ppm, const double* weights,
                      const double* point, const double* high, const double* low, double* out, double* chi) {
  LDFT_REQUIRE(n > 0 && sites && z && weights && chi && p > q && q > 0 && std::isfinite(p),
               "invalid magnetic readout inputs");
  bool active[2] = {};
  for (int k = 0; k < 12; ++k) {
    LDFT_REQUIRE(std::isfinite(weights[k]), "nonfinite magnetic coefficient");
    if (weights[k]) active[k / 6] = true;
  }
  const bool angular = weights[3] || weights[9];
  const bool environment = angular || weights[2] || weights[8];
  const bool use_point = weights[4] || weights[10], current = weights[5] || weights[11];
  LDFT_REQUIRE((!use_point || point) && (!current || (high && low)), "missing magnetic source observations");
  // Factor p^(3/2)-q^(3/2) before rounding. Normalize maps to unit on-site response.
  const double sp = std::sqrt(p), sq = std::sqrt(q);
  const double scale = ppm * (8./3 * kInvSqrtPi) * (p - q) * ((p + sp * sq + q) / (sp + sq));
  LDFT_REQUIRE(!(use_point || current) || (scale > 0 && std::isfinite(scale)), "invalid magnetic normalization");
  std::vector<double> c(active[0] ? 9LL * n : 0), d(active[1] ? 9LL * n : 0);
  std::fill_n(chi, 9, 0.);
  for (int i = 0; i < n; ++i) {
    double coord = 0., quad[9] = {};
    if (environment) {
      for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        double r[3], rr = 0.;
        for (int k = 0; k < 3; ++k) {
          r[k] = (sites[3 * i + k] - sites[3 * j + k]) / 3;
          rr += r[k] * r[k];
        }
        const double w = std::exp(-rr) * (z[j] / (1 + z[j]));
        coord += w;
        if (angular)
          for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x) quad[3 * y + x] += w * r[y] * r[x];
      }
      const double trace = (quad[0] + quad[4] + quad[8]) / 3;
      for (int k = 0; k < 9; k += 4) quad[k] -= trace;
    }
    for (int mode = 0; mode < 2; ++mode) {
      if (!active[mode]) continue;
      const double* w = weights + 6 * mode;
      double* map = (mode ? d.data() : c.data()) + 9LL * i;
      const double iso = w[0] + w[1] * (z[i] / (1 + z[i])) + w[2] * (coord / (1 + coord));
      for (int k = 0; k < 9; ++k) {
        const int row = 9 * i + (k % 3) * 3 + k / 3;  // [B,mu] -> [mu,B]
        double v = (k % 4 == 0 ? iso : 0.) + w[3] * (quad[k] / (1 + coord));
        if (w[4]) v += w[4] * (point[row] / scale);
        if (w[5]) v += w[5] * ((high[row] - low[row]) / scale);
        LDFT_REQUIRE(std::isfinite(v), "nonfinite magnetic response map");
        map[k] = v;
      }
      if (mode) {
        for (int y = 0; y < 3; ++y)
          for (int x = 0; x < y; ++x)
            map[3 * y + x] = map[3 * x + y] = .5 * (map[3 * x + y] + map[3 * y + x]);
        for (int k = 0; k < 9; ++k) chi[k] -= map[k];
      }
    }
  }
  magnetic_contract(n, sites, m, probes, zeta, p, q, ppm, active[0], c.data(), active[1], d.data(), out, true);
}

}  // namespace ldft::gto
