// Layer 3 (operators): direct contraction of the nuclear derivatives in GIAO shielding.
// Ditchfield, Mol. Phys. 27, 789 (1974); Rys, Dupuis & King, JCP 65, 111 (1976).
// Operator conventions: libcint scripts/auto_intor.cl, int1e_{prinvxp,a01gp,giao_a11part}.
#include "operators/gto_magnetic.hpp"

#include <algorithm>
#include <cmath>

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
// mean P-u(P-C), variance (1-u)/(2p). Keep the ket raised by two for r d/dr.
__device__ inline void moments(double* g, int stride, int la, int lb, double ma, double mb, double var) {
  const int row = stride * (lb + 3);
  g[0] = 1;
  g[stride] = mb;
  for (int b = 1; b <= lb + 1; ++b)
    g[(b + 1) * stride] = mb * g[b * stride] + b * var * g[(b - 1) * stride];
  for (int a = 0; a < la; ++a) {
    for (int b = 0; b <= lb + 2; ++b) {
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
__global__ void magnetic_kernel(GtoDf::DevBasis orb, const double* rys, const double* centres, double zeta,
                                const double* density, int pitch, double* partial) {
  extern __shared__ double shared[];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int stripe = kWarps * blockIdx.x + warp, stripes = kWarps * gridDim.x;
  const int atom = blockIdx.y;
  const double* c = centres + 3 * atom;
  double* rw = shared + warp * pitch;
  const i64 nc = orb.ncart, nn = nc * nc;
  const i64 pairs = i64(orb.nshell) * (orb.nshell + 1) / 2;
  double acc[kComponents] = {};
  for (i64 pair = stripe; pair < pairs; pair += stripes) {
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
          moments(g + lane, stride, a.l, b.l, -beta / p * delta - shift, alpha / p * delta - shift,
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

}  // namespace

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
  const i64 pairs = i64(orb.nshell) * (orb.nshell + 1) / 2;
  const int blocks = std::min<i64>((pairs + kWarps - 1) / kWarps, std::min(2048, 16384 / batch));
  const int stripes = kWarps * blocks;
  double* partial = ar.alloc<double>(kComponents * batch * stripes);
  double* result = ar.alloc<double>(kComponents * batch);
  double* xyz = ar.alloc<double>(3 * batch);
  for (int a = begin; a < end; a += batch) {
    const int count = std::min(batch, end - a);
    dev.upload(xyz, centres + 3 * a, 3 * count * sizeof(double));
    // The synchronous upload already waits for the density. Only the owner
    // of atom zero records the boundary, even when some ranks have no atoms.
    if (a == 0 && contraction_start) *contraction_start = std::chrono::steady_clock::now();
    magnetic_kernel<<<dim3(blocks, count), 32 * kWarps, kWarps * pitch * sizeof(double), dev.stream()>>>(
        orb, rys, xyz, zeta, cart, pitch, partial);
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

}  // namespace ldft::gto
