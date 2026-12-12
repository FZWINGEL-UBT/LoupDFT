// Layer 3 (operators): multi-GPU coordination for the native molecular Gaussian engine (gto_mgpu.hpp).
#include "operators/gto_mgpu.hpp"
#include "operators/gto_magnetic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/gto_coulomb.hpp"
#include "numerics/gto_rys.hpp"
#include "numerics/ozaki.hpp"

namespace ldft::gto {
namespace {

constexpr bool kGiaoF32Default = true;
constexpr double kUnpackBytes = 1024.0 * 1024.0 * 1024.0;

inline int ncart_of(int l) { return (l + 1) * (l + 2) / 2; }

__host__ __device__ inline i64 pair_index(i64 m, i64 n, i64 ns) {
  if (m < n) {
    const i64 t = m;
    m = n;
    n = t;
  }
  return n * ns - n * (n - 1) / 2 + (m - n);
}

void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b,
          int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <class T>
__global__ void mgpu_unpack_tiles(const double* __restrict__ b, i64 np, int ns, int pb, int ntile, T* __restrict__ u) {
  __shared__ double tile[32][33];
  const int tm = blockIdx.x % ntile, tn = blockIdx.x / ntile;
  if (tm < tn) return;
  const int p = blockIdx.y, m0 = 32 * tm, n0 = 32 * tn, tx = threadIdx.x;
  const double* bp = b + static_cast<i64>(p) * np;
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int n = n0 + j, m = m0 + tx;
    if (m < ns && n < ns && m >= n) {
      const double v = bp[pair_index(m, n, ns)];
      tile[j][tx] = v;
      u[m + static_cast<i64>(ns) * (p + static_cast<i64>(pb) * n)] = static_cast<T>(v);
    }
  }
  __syncthreads();
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int m = m0 + j, n = n0 + tx;
    if (m < ns && n < ns && m > n)
      u[n + static_cast<i64>(ns) * (p + static_cast<i64>(pb) * m)] = static_cast<T>(tile[tx][j]);
  }
}

template <class T>
void unpack_launch(Device& dev, const double* b, i64 np, int ns, int pb, T* u) {
  if (pb <= 0) return;
  const int nt = (ns + 31) / 32;
  mgpu_unpack_tiles<T><<<dim3(nt * nt, pb), dim3(32, 8), 0, dev.stream()>>>(b, np, ns, pb, nt, u);
  LDFT_CUDA(gpuGetLastError());
}

void sph_axis_run(Device& dev, const GtoDf::DevBasis& b, int j0, int nj, int cbase, i64 na, i64 nouter,
                  const double* in, i64 is_j, i64 is_o, double* out, i64 os_j, i64 os_o) {
  const int* st = b.sph_start;
  const int* cn = b.sph_cnt;
  const double* t = b.c2s;
  const i64 ldc = b.ncart;
  parallel_for(dev, na * nj * nouter, [=] __device__(i64 i) {
    const i64 a = i % na, j = (i / na) % nj, o = i / (na * nj);
    const i64 jj = j0 + j;
    const int s = st[jj], n = cn[jj];
    const double* col = t + jj * ldc + s;
    const double* src = in + a + (s - cbase) * is_j + o * is_o;
    double acc = 0.0;
    for (int k = 0; k < n; ++k) acc += col[k] * src[k * is_j];
    out[a + j * os_j + o * os_o] = acc;
  });
}

void orb_to_sph_run(Device& dev, const GtoDf::DevBasis& orb, const double* cart, double* tmp, double* out, int cb) {
  const i64 nco = orb.ncart, ns = orb.nsph;
  sph_axis_run(dev, orb, 0, static_cast<int>(ns), 0, nco, cb, cart, nco, nco * nco, tmp, nco, nco * ns);
  sph_axis_run(dev, orb, 0, static_cast<int>(ns), 0, 1, ns * cb, tmp, 1, nco, out, 1, ns);
}

void pack_block_into(Device& dev, const double* full, int ns, i64 np, int pb, double* out) {
  const i64 nn = static_cast<i64>(ns) * ns;
  parallel_for(dev, nn * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, n = (i / ns) % ns, p = i / nn;
    if (m < n) return;
    out[p * np + pair_index(m, n, ns)] = full[i];
  });
}

void pack_sym_d(Device& dev, const double* d, int ns, double* dp) {
  const i64 n = ns;
  parallel_for(dev, n * n, [=] __device__(i64 i) {
    const i64 m = i % n, k = i / n;
    if (m < k) return;
    dp[pair_index(m, k, n)] = m == k ? d[i] : d[i] + d[k + m * n];
  });
}

void unpack_sym_j(Device& dev, const double* jp, int ns, double* j) {
  const i64 n = ns;
  parallel_for(dev, n * n, [=] __device__(i64 i) { j[i] = jp[pair_index(i % n, i / n, n)]; });
}

void cast_d2f(Device& dev, i64 n, const double* src, float* dst) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] = static_cast<float>(src[i]); });
}

void add_f2d(Device& dev, i64 n, const float* src, double* dst) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] += static_cast<double>(src[i]); });
}

enum class SkewInput { Raw, Projected };

// The orbital screen is independent of the auxiliary shell. Upload its survivors once per
// phase and expand each block on the rank stream. Prefixes retain the Rys kernels' stable
// small-first order without materialising or transferring a cubic host list.
struct TripleBlocks {
  struct Pair { int a, b; };
  Pair* pairs;
  int np;
  std::vector<i64> prefix;
  i64* offsets;

  TripleBlocks(Device& dev, const HostBasis& orb, const HostBasis& aux,
               const std::vector<std::pair<int, int>>& sorted, int lmax, bool skip_one_center) {
    std::vector<Pair> kept;
    kept.reserve(sorted.size());
    std::vector<int> counts(lmax + 1);
    for (auto [i, j] : sorted) {
      const Shell &a = orb.shells[i], &b = orb.shells[j];
      if (skip_one_center && a.center[0] == b.center[0] && a.center[1] == b.center[1] && a.center[2] == b.center[2])
        continue;
      kept.push_back({i, j});
      if (a.l + b.l <= lmax) ++counts[a.l + b.l];
    }
    std::partial_sum(counts.begin(), counts.end(), counts.begin());
    prefix.reserve(aux.shells.size() + 1);
    prefix.push_back(0);
    for (const Shell& c : aux.shells)
      prefix.push_back(prefix.back() + (c.l <= lmax ? counts[lmax - c.l] : 0));
    np = static_cast<int>(kept.size());
    pairs = dev.arena().alloc<Pair>(np);
    if (np) dev.upload(pairs, kept.data(), np * sizeof(Pair));
    offsets = dev.arena().alloc<i64>(prefix.size());
    dev.upload(offsets, prefix.data(), prefix.size() * sizeof(i64));
  }

  std::pair<int, int> expand(Device& dev, int norb, int s0, int s1, Triple* tr) const {
    LDFT_REQUIRE(static_cast<i64>(np) * (s1 - s0) <= std::numeric_limits<int>::max(),
                 "gto mgpu: too many shell triples for one integral block");
    const int total = np * (s1 - s0), small = static_cast<int>(prefix[s1] - prefix[s0]);
    const int stride = np;
    const Pair* ab = pairs;
    const i64* off = offsets;
    parallel_for(dev, total, [=] __device__(i64 t) {
      const int i = t % stride, c = s0 + t / stride;
      const i64 pos = i < off[c + 1] - off[c] ? off[c] - off[s0] + i : small + t - (off[c + 1] - off[s0]);
      tr[pos] = {ab[i].a, ab[i].b, norb + c};
    });
    return {total, small};
  }
};

void giao_perm_bco(Device& dev, int ns, int nocc, int pb, const double* bcb, double* dst) {
  const i64 sbc = static_cast<i64>(ns) * nocc, rows = static_cast<i64>(ns) * pb;
  parallel_for(dev, sbc * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, o = (i / ns) % nocc, p = i / sbc;
    dst[i] = bcb[m + p * ns + o * rows];
  });
}

void giao_form_g(Device& dev, int ns, int cb, const double* ry, const double* rz, const double* rn, int y, int zc,
                 double* gg) {
  const i64 nn = static_cast<i64>(ns) * ns;
  parallel_for(dev, nn * cb, [=] __device__(i64 i) {
    const i64 j = i % nn, mu = j % ns, nu = j / ns;
    const double dy = rn[3 * mu + y] - rn[3 * nu + y], dz = rn[3 * mu + zc] - rn[3 * nu + zc];
    gg[i] = -0.5 * (dy * rz[i] - dz * ry[i]);
  });
}

template <class Real>
void giao_neg_perm(Device& dev, int ns, int nocc, int pb, const Real* gt, Real* gc) {
  const i64 sbc = static_cast<i64>(ns) * nocc, rows = static_cast<i64>(ns) * pb;
  parallel_for(dev, sbc * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, o = (i / ns) % nocc, q = i / sbc;
    gc[i] = -gt[m + q * ns + o * rows];
  });
}

// Conservative shell extent (same criterion as GtoGrid / GtoSnK) for cost-balanced spatial chunk partitioning.
double shell_extent(const Shell& s, const std::vector<double>& exps, const std::vector<double>& coefs) {
  double r = 0.0;
  for (int i = 0; i < s.nprim; ++i) {
    const double al = exps[s.prim + i];
    const double c = std::fabs(coefs[s.prim + i] * s.fac);
    if (al <= 0.0 || c <= 0.0) continue;
    const double rhs = std::log(std::max(1.0, c * 1e15)) / al;
    if (rhs > 0.0) {
      double x = std::sqrt(rhs);
      for (int it = 0; it < 4; ++it) {
        const double bonus = s.l > 0 ? s.l * std::log(std::max(1.0, x)) / al : 0.0;
        x = std::sqrt(std::max(0.0, rhs + bonus));
      }
      r = std::max(r, x);
    }
  }
  return r;
}

// Partition points (npoints x 4) into G spatially compact subsets balanced by chunk cost (n * na^p).
void partition_points(const std::vector<double>& points, const HostBasis& orb, int ngpu, int target_block,
                      bool quadratic_ao, std::vector<std::vector<double>>& out_pts,
                      std::vector<std::vector<int>>& out_idx) {
  const int npoints = static_cast<int>(points.size() / 4);
  out_pts.assign(ngpu, {});
  out_idx.assign(ngpu, {});
  if (npoints == 0) return;

  const int target = std::max(1, std::min(target_block, std::max(1, npoints / (2 * ngpu))));
  std::vector<int> idx(npoints);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<std::pair<int, int>> ranges;
  std::vector<std::pair<int, int>> stack{{0, npoints}};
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

  const int nsh = static_cast<int>(orb.shells.size());
  std::vector<double> ext(nsh);
  std::vector<int> nsp(nsh);
  int ncart_tot = 0;
  for (const Shell& s : orb.shells) ncart_tot += ncart_of(s.l);
  const bool cart = (orb.nsph == ncart_tot);
  for (int s = 0; s < nsh; ++s) {
    ext[s] = shell_extent(orb.shells[s], orb.exps, orb.coefs);
    nsp[s] = cart ? ncart_of(orb.shells[s].l) : 2 * orb.shells[s].l + 1;
  }

  struct WeightedRange {
    int b, e;
    double weight;
  };
  std::vector<WeightedRange> wr;
  wr.reserve(ranges.size());
  for (auto [b, e] : ranges) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = b; i < e; ++i)
      for (int x = 0; x < 3; ++x) {
        lo[x] = std::min(lo[x], points[4LL * idx[i] + x]);
        hi[x] = std::max(hi[x], points[4LL * idx[i] + x]);
      }
    int na = 0;
    for (int s = 0; s < nsh; ++s) {
      double d2 = 0.0;
      for (int x = 0; x < 3; ++x) {
        const double c = orb.shells[s].center[x];
        const double d = c < lo[x] ? lo[x] - c : (c > hi[x] ? c - hi[x] : 0.0);
        d2 += d * d;
      }
      if (d2 <= ext[s] * ext[s]) na += nsp[s];
    }
    const double a = static_cast<double>(std::max(1, na));
    const double w = static_cast<double>(e - b) * (quadratic_ao ? a * a : a);
    wr.push_back({b, e, w});
  }
  // LPT scheduling: assign heaviest spatial chunks first to least-loaded rank.
  std::stable_sort(wr.begin(), wr.end(), [](const WeightedRange& x, const WeightedRange& y) { return x.weight > y.weight; });
  std::vector<double> load(ngpu, 0.0);
  for (const auto& c : wr) {
    const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
    load[r] += c.weight;
    for (int i = c.b; i < c.e; ++i) {
      const int orig = idx[i];
      out_idx[r].push_back(orig);
      for (int k = 0; k < 4; ++k) out_pts[r].push_back(points[4LL * orig + k]);
    }
  }
}

GtoDf::DevBasis upload_basis(Device& dev, HostBasis& h) {
  GtoDf::DevBasis d;
  d.nshell = static_cast<int>(h.shells.size());
  d.ncart = 0;
  for (Shell& s : h.shells) {
    s.cart = d.ncart;
    d.ncart += ncart_of(s.l);
  }
  d.nsph = h.nsph;
  LDFT_REQUIRE(static_cast<i64>(h.c2s.size()) == static_cast<i64>(d.ncart) * d.nsph,
               "gto mgpu: cart2sph of " << h.c2s.size() << " for " << d.ncart << " x " << d.nsph);
  std::vector<double> cm(h.c2s.size());
  for (int i = 0; i < d.ncart; ++i)
    for (int j = 0; j < d.nsph; ++j) cm[static_cast<i64>(j) * d.ncart + i] = h.c2s[static_cast<i64>(i) * d.nsph + j];
  auto& ar = dev.arena();
  d.c2s = ar.alloc<double>(cm.size());
  dev.upload(d.c2s, cm.data(), cm.size() * sizeof(double));
  const bool cart = d.nsph == d.ncart;
  std::vector<int> st, cn;
  for (const Shell& s : h.shells) {
    const int np = cart ? ncart_of(s.l) : 2 * s.l + 1;
    for (int j = 0; j < np; ++j) {
      st.push_back(s.cart);
      cn.push_back(ncart_of(s.l));
    }
  }
  LDFT_REQUIRE(static_cast<int>(st.size()) == d.nsph,
               "gto mgpu: " << st.size() << " spherical functions in shells, " << d.nsph << " in cart2sph");
  d.sph_start = ar.alloc<int>(d.nsph);
  d.sph_cnt = ar.alloc<int>(d.nsph);
  dev.upload(d.sph_start, st.data(), st.size() * sizeof(int));
  dev.upload(d.sph_cnt, cn.data(), cn.size() * sizeof(int));
  return d;
}

}  // namespace

struct GtoMgpuRank {
  int rank = 0;
  int ngpu = 1;
  bool distinct_gpus = true;
  Comm* comm = nullptr;
  std::unique_ptr<Device> dev;

  HostBasis orb_h, aux_h;
  GtoDf::DevBasis orb, aux;
  Shell* unit = nullptr;
  double* rys = nullptr;
  std::vector<std::pair<int, int>> pairs;

  // Distributed DF state: this rank holds columns p_cols[0 .. nloc - 1] of B (npair x nloc).
  int npair = 0, nloc = 0, pblk = 1;
  std::vector<int> p_cols;
  double* b = nullptr;      // arena: npair x nloc
  double* w_sub = nullptr;  // arena: naux x nloc (column-major: columns p_cols of W^T)
  bool w_lower = false;

  // Lazy FP32 unpacked B cache (own gpuMalloc outside arena)
  float* b32 = nullptr;
  bool b32_tried = false;
  std::vector<char> b32_ok;

  // CPHF / incremental-K right-factor cache B_r Y (persistent arena: nao x nloc x by_cols)
  double* by = nullptr;
  int by_cols = 0, by_cap = 0;

  // Persistent nao x nao buffers
  double* d_mat = nullptr;
  double* d_out = nullptr;

  // Distributed XC grid & COSX instances on this rank's point slice
  std::unique_ptr<GtoGrid> grid;
  std::unique_ptr<GtoSnK> snk;
  int cosx_points = 0;

  ~GtoMgpuRank() {
    if (!dev) return;
    // A throwing GtoMgpu constructor does not run ~GtoMgpu. Completed ranks unwind here on the caller.
    int prev = 0;
    (void)gpuGetDevice(&prev);
    (void)gpuSetDevice(dev->id());
    release_gpu();
    (void)gpuSetDevice(prev);
  }

  void release_gpu() noexcept {
    if (b32) {
      (void)gpuFree(b32);
      b32 = nullptr;
    }
    grid.reset();
    snk.reset();
    dev.reset();
  }

  void init_basis(const HostBasis& o, const HostBasis& a) {
    orb_h = o;
    aux_h = a;
    for (const Shell& s : orb_h.shells) LDFT_REQUIRE(2 * s.l + 1 <= kMaxLPair, "gto mgpu: orbital l " << s.l);
    for (const Shell& s : aux_h.shells) LDFT_REQUIRE(s.l <= kMaxLAux, "gto mgpu: auxiliary l " << s.l);
    orb = upload_basis(*dev, orb_h);
    aux = upload_basis(*dev, aux_h);

    std::vector<Shell> all = orb_h.shells;
    const int np_orb = static_cast<int>(orb_h.exps.size());
    for (Shell s : aux_h.shells) {
      s.prim += np_orb;
      all.push_back(s);
    }
    std::vector<double> e = orb_h.exps, c = orb_h.coefs;
    e.insert(e.end(), aux_h.exps.begin(), aux_h.exps.end());
    c.insert(c.end(), aux_h.coefs.begin(), aux_h.coefs.end());
    Shell u{};
    u.fac = 1.0;
    u.l = 0;
    u.nprim = 1;
    u.prim = static_cast<int>(e.size());
    u.cart = 0;
    all.push_back(u);
    e.push_back(0.0);
    c.push_back(1.0);

    auto& ar = dev->arena();
    Shell* d_all = ar.alloc<Shell>(all.size());
    dev->upload(d_all, all.data(), all.size() * sizeof(Shell));
    double* d_e = ar.alloc<double>(e.size());
    double* d_c = ar.alloc<double>(c.size());
    dev->upload(d_e, e.data(), e.size() * sizeof(double));
    dev->upload(d_c, c.data(), c.size() * sizeof(double));
    orb.shells = d_all;
    aux.shells = d_all + orb.nshell;
    unit = d_all + orb.nshell + aux.nshell;
    orb.exps = aux.exps = d_e;
    orb.coefs = aux.coefs = d_c;

    double cfac = 0.0;
    for (const Shell& s : aux_h.shells) cfac = std::max(cfac, std::fabs(s.fac));
    for (int ia = 0; ia < static_cast<int>(orb_h.shells.size()); ++ia)
      for (int ib = 0; ib <= ia; ++ib) {
        const Shell &A = orb_h.shells[ia], &B = orb_h.shells[ib];
        double ab2 = 0.0;
        for (int x = 0; x < 3; ++x) ab2 += (A.center[x] - B.center[x]) * (A.center[x] - B.center[x]);
        double mx = 0.0;
        for (int i = 0; i < A.nprim; ++i)
          for (int j = 0; j < B.nprim; ++j) {
            const double al = orb_h.exps[A.prim + i], be = orb_h.exps[B.prim + j];
            mx = std::max(mx, std::fabs(std::exp(-al * be / (al + be) * ab2) * orb_h.coefs[A.prim + i] *
                                        orb_h.coefs[B.prim + j] * A.fac * B.fac));
          }
        if (mx * cfac >= 1e-15 * 0.5) pairs.push_back({ia, ib});
      }
    auto lsum = [&](const std::pair<int, int>& ab) { return orb_h.shells[ab.first].l + orb_h.shells[ab.second].l; };
    std::stable_sort(pairs.begin(), pairs.end(), [&](const auto& x, const auto& y) { return lsum(x) < lsum(y); });

    const auto& tab = rys_table();
    rys = ar.alloc<double>(tab.size());
    dev->upload(rys, tab.data(), tab.size() * sizeof(double));

    const i64 nn = static_cast<i64>(orb.nsph) * orb.nsph;
    // Keep both matrices 256-byte aligned, but let response reductions reuse them as a single buffer.
    const i64 stride = (nn + 31) / 32 * 32;
    d_mat = ar.alloc<double>(stride + nn);
    d_out = d_mat + stride;
    npair = orb.nsph * (orb.nsph + 1) / 2;

    // Cyclic block assignment of auxiliary columns P for triangular W load balance.
    const int nau = aux.nsph;
    const int cyc = std::max(1, std::min(64, std::max(1, nau / (2 * ngpu))));
    for (int p = 0; p < nau; ++p)
      if ((p / cyc) % ngpu == rank) p_cols.push_back(p);
    nloc = static_cast<int>(p_cols.size());
  }

  // W[P,Q] is zero for P < Q only with a triangular fit. p_cols is sorted even for cyclic placement.
  int first_fitted(int q) const {
    if (!w_lower) return 0;
    return static_cast<int>(std::lower_bound(p_cols.begin(), p_cols.end(), q) - p_cols.begin());
  }

  const double* factor(const double* src, i64 count, GtoMgpu::Memory mem) {
    if (mem == GtoMgpu::Memory::Root) {
      // broadcast_device is in-place; the root's input is not modified.
      double* ptr = rank == 0 ? const_cast<double*>(src) : dev->arena().alloc<double>(count);
      comm->broadcast_device(ptr, count);
      return ptr;
    }
    double* ptr = dev->arena().alloc<double>(count);
    dev->upload(ptr, src, count * sizeof(double));
    return ptr;
  }

  void result(double* dest, const double* src, i64 count, GtoMgpu::Memory mem) {
    if (rank != 0) return;
    if (mem == GtoMgpu::Memory::Root) dev->copy(dest, src, count * sizeof(double));
    else dev->download(dest, src, count * sizeof(double));
  }

  // Grid XC and projected COSX produce exactly symmetric local matrices. Reuse the idle density buffer.
  void reduce_symmetric_output() {
    pack_block_into(*dev, d_out, orb.nsph, npair, 1, d_mat);
    comm->reduce_device(d_mat, npair);
    if (rank == 0) unpack_sym_j(*dev, d_mat, orb.nsph, d_out);
  }

  // DF and GIAO K need sum_r (M_r - M_r^T); COSX and GIAO XC already projected each local matrix.
  // Four strict triangles fit in the two idle AO matrices, so all three fields use one collective.
  void reduce_antisymmetric(double* full, int nset, SkewInput input) {
    const i64 n = orb.nsph, nn = n * n, np = n * (n - 1) / 2;
    double* packed = d_mat;
    for (int first = 0; first < nset; first += 4) {
      const int count = std::min(4, nset - first);
      double* a = full + first * nn;
      parallel_for(*dev, count * nn, [=] __device__(i64 i) {
        const i64 b = i / nn, j = i % nn, r = j % n, c = j / n;
        if (r <= c) return;
        // The strict lower triangle is the inclusive triangle of order n-1 after dropping row zero.
        packed[b * np + pair_index(r - 1, c, n - 1)] =
            input == SkewInput::Raw ? a[i] - a[b * nn + c + r * n] : a[i];
      });
      comm->reduce_device(packed, count * np);
      if (rank == 0) {
        parallel_for(*dev, count * nn, [=] __device__(i64 i) {
          const i64 b = i / nn, j = i % nn, r = j % n, c = j / n;
          if (r < c) return;
          if (r == c) {
            a[i] = 0.0;
            return;
          }
          const double v = packed[b * np + pair_index(r - 1, c, n - 1)];
          a[i] = v;
          a[b * nn + c + r * n] = -v;
        });
      }
    }
  }

  const float* ublock32(int p0, int pb, float* scratch) {
    if (!b32_tried) {
      b32_tried = true;
      const char* env = std::getenv("LOUPDFT_GTO_B32CACHE");
      const bool off = env && std::string(env) == "0";
      if (!off && distinct_gpus && nloc > 0) {
        const std::size_t need = static_cast<std::size_t>(orb.nsph) * orb.nsph * nloc * sizeof(float);
        std::size_t free_b = 0, total_b = 0;
        if (gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
          const double room = static_cast<double>(free_b) - std::max(static_cast<double>(1ULL << 30), 0.1 * total_b);
          if (static_cast<double>(need) <= room && gpuMalloc(reinterpret_cast<void**>(&b32), need) == gpuSuccess) {
            b32_ok.assign((nloc + pblk - 1) / pblk, 0);
          } else {
            b32 = nullptr;
            (void)gpuGetLastError();
          }
        }
      }
    }
    if (!b32) {
      unpack_launch(*dev, b + static_cast<i64>(p0) * npair, npair, orb.nsph, pb, scratch);
      return scratch;
    }
    const int bi = p0 / pblk;
    float* dst = b32 + static_cast<i64>(p0) * orb.nsph * orb.nsph;
    if (!b32_ok[bi]) {
      unpack_launch(*dev, b + static_cast<i64>(p0) * npair, npair, orb.nsph, pb, dst);
      b32_ok[bi] = 1;
    }
    return dst;
  }
};

GtoMgpu::GtoMgpu(std::vector<int> gpus, HostBasis orb, HostBasis aux, double arena_gib)
    : gpus_(std::move(gpus)), orb_h_(std::move(orb)), aux_h_(std::move(aux)) {
  const int g = static_cast<int>(gpus_.size());
  LDFT_REQUIRE(g >= 2, "GtoMgpu requires at least 2 GPUs");
  LDFT_REQUIRE(aux_h_.nsph >= g, "gto mgpu: fewer auxiliary columns than ranks");
  LDFT_REQUIRE(static_cast<i64>(orb_h_.nsph) * orb_h_.nsph <= std::numeric_limits<int>::max(),
               "gto mgpu: nao^2 exceeds the BLAS integer range");
  LDFT_REQUIRE(std::isfinite(arena_gib) && arena_gib > 0 && arena_gib < (1ULL << 34),
               "gto mgpu: invalid arena size");
  {
    std::vector<int> sorted = gpus_;
    std::sort(sorted.begin(), sorted.end());
    distinct_gpus_ = std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
  }
  // Precompute spherical offsets and shell partition per rank (balanced by Cartesian aux count).
  const int nash = static_cast<int>(aux_h_.shells.size());
  int aux_ncart = 0;
  for (const Shell& s : aux_h_.shells) aux_ncart += ncart_of(s.l);
  const bool aux_cart = (aux_h_.nsph == aux_ncart);
  aux_sph_off_.assign(nash + 1, 0);
  std::vector<int> aux_cart_off(nash + 1, 0);
  for (int s = 0; s < nash; ++s) {
    aux_h_.shells[s].cart = aux_cart_off[s];
    const int nc = ncart_of(aux_h_.shells[s].l);
    aux_cart_off[s + 1] = aux_cart_off[s] + nc;
    aux_sph_off_[s + 1] = aux_sph_off_[s] + (aux_cart ? nc : 2 * aux_h_.shells[s].l + 1);
  }
  s_first_.assign(g, 0);
  s_last_.assign(g, 0);
  q_first_.assign(g, 0);
  q_last_.assign(g, 0);
  int cur = 0;
  for (int r = 0; r < g; ++r) {
    s_first_[r] = cur;
    const int target_c = static_cast<int>(static_cast<i64>(aux_ncart) * (r + 1) / g);
    while (cur < nash && aux_cart_off[cur] < target_c) ++cur;
    s_last_[r] = cur;
    q_first_[r] = aux_sph_off_[s_first_[r]];
    q_last_[r] = aux_sph_off_[s_last_[r]];
  }

  comms_ = Comm::group(g);
  std::vector<Comm*> cp;
  cp.reserve(g);
  for (auto& c : comms_) cp.push_back(c.get());
  ranks_.resize(g);
  for (int r = 0; r < g; ++r) {
    ranks_[r] = std::make_unique<GtoMgpuRank>();
    ranks_[r]->rank = r;
    ranks_[r]->ngpu = g;
    ranks_[r]->distinct_gpus = distinct_gpus_;
    ranks_[r]->comm = comms_[r].get();
  }
  threads_ = std::make_unique<RankThreads>(gpus_, cp);
  const std::size_t arena_bytes = static_cast<std::size_t>(arena_gib * (1ULL << 30));
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    rk.dev = std::make_unique<Device>(arena_bytes);
    if (const char* emu = std::getenv("LOUPDFT_GTO_GEMM_EMU")) {
      int mode = 0, bits = 0;
      std::sscanf(emu, "%d,%d", &mode, &bits);
      rk.dev->set_gemm_emulation(mode, bits);
      if (mode == 3) rk.dev->calibrate_gemm_emulation();
    }
    rk.comm->attach(*rk.dev);
    rk.comm->setup_device();
    rk.init_basis(orb_h_, aux_h_);
  });
}

GtoMgpu::~GtoMgpu() {
  if (threads_) {
    try {
      threads_->run([this](int r) {
        auto& rk = *ranks_[r];
        if (gpuStreamSynchronize(rk.dev->stream()) != gpuSuccess)
          rk.comm->abort("GTO rank stream failed during teardown");
        rk.release_gpu();
      });
    } catch (...) {
    }
  }
  ranks_.clear();
  threads_.reset();
  comms_.clear();
}

std::string GtoMgpu::backend() const { return comms_.empty() ? "none" : comms_[0]->backend(); }

void GtoMgpu::rank_layout(int r, int* gpu, int* fitted, int* raw, int* grid, int* cosx) const {
  LDFT_REQUIRE(r >= 0 && r < ngpu(), "gto mgpu: rank out of range");
  *gpu = ranks_[r]->dev->id();
  *fitted = ranks_[r]->nloc;
  *raw = q_last_[r] - q_first_[r];
  *grid = grid_pt_idx_.empty() ? 0 : static_cast<int>(grid_pt_idx_[r].size());
  *cosx = ranks_[r]->cosx_points;
}

void GtoMgpu::metric(double* out) {
  threads_->run([&](int r) {
    if (r != 0) return;
    GtoMgpuRank& rk = *ranks_[0];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    const int nc = rk.aux.ncart, ns = rk.aux.nsph, na = rk.aux.nshell, iu = rk.orb.nshell + na;
    std::vector<Triple> tr;
    LDFT_REQUIRE(static_cast<i64>(na) * na <= std::numeric_limits<int>::max(), "gto mgpu: too many metric pairs");
    tr.reserve(static_cast<std::size_t>(na) * na);
    for (int p = 0; p < na; ++p)
      for (int q = 0; q < na; ++q) tr.push_back({rk.orb.nshell + p, iu, rk.orb.nshell + q});
    Triple* d_tr = dev.arena().alloc<Triple>(tr.size());
    dev.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    double* m = dev.arena().alloc<double>(static_cast<i64>(nc) * nc);
    coulomb_3c(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, static_cast<int>(tr.size()), m, nc, 0, 1);
    double* y = dev.arena().alloc<double>(static_cast<i64>(nc) * ns);
    double* z = dev.arena().alloc<double>(static_cast<i64>(ns) * ns);
    gemm(dev, 'N', 'N', nc, ns, nc, 1.0, m, nc, rk.aux.c2s, nc, 0.0, y, nc);
    gemm(dev, 'T', 'N', ns, ns, nc, 1.0, rk.aux.c2s, nc, y, nc, 0.0, z, ns);
    dev.download(out, z, static_cast<std::size_t>(ns) * ns * sizeof(double));
  });
}

void GtoMgpu::build(const double* w) {
  const int nau = aux_h_.nsph, ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns, np = npair();
  bool w_lower = true;
  for (int i = 0; i < nau && w_lower; ++i)
    for (int j = i + 1; j < nau; ++j)
      if (w[static_cast<i64>(i) * nau + j] != 0.0) {
        w_lower = false;
        break;
      }

  by_cols_ = 0;
  // Common cmax across all ranks so raw integral rounds stay in lockstep.
  const int g = ngpu();
  std::vector<std::size_t> rooms(g, 0);
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    auto& ar = rk.dev->arena();
    rk.w_lower = w_lower;
    rk.by_cols = 0;
    std::fill(rk.b32_ok.begin(), rk.b32_ok.end(), 0);
    const char* ub_env = std::getenv("LOUPDFT_GTO_UNPACK_MB");
    const double ubytes = ub_env ? std::atof(ub_env) * 1024.0 * 1024.0 : kUnpackBytes;
    if (!rk.b)
      rk.pblk = static_cast<int>(std::clamp(ubytes / (8.0 * nn), 1.0, double(std::min(rk.nloc, 65535))));
    if (!rk.b && rk.nloc > 0) rk.b = ar.alloc<double>(np * rk.nloc);
    if (!rk.w_sub && rk.nloc > 0) rk.w_sub = ar.alloc<double>(static_cast<i64>(nau) * rk.nloc);
    if (rk.nloc > 0) {
      std::vector<double> ws(static_cast<std::size_t>(nau) * rk.nloc);
      for (int j = 0; j < rk.nloc; ++j) {
        const int p = rk.p_cols[j];
        std::copy_n(w + static_cast<std::size_t>(p) * nau, nau, ws.begin() + static_cast<std::size_t>(j) * nau);
      }
      rk.dev->upload(rk.w_sub, ws.data(), ws.size() * sizeof(double));
    }
    rooms[r] = ar.capacity() - ar.used();
  });

  const std::size_t min_room = *std::min_element(rooms.begin(), rooms.end());
  const int nco = ranks_[0]->orb.ncart;
  const double per_c = 8.0 * (static_cast<double>(nco) * nco + static_cast<double>(nco) * ns + nn + 2.0 * np) +
                       sizeof(Triple) * static_cast<double>(ranks_[0]->pairs.size());
  int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.40 * static_cast<double>(min_room) / per_c)));
  if (const char* e = std::getenv("LOUPDFT_GTO_RAW_CMAX")) cmax = std::max(1, std::min(cmax, std::atoi(e)));

  struct RawBlock {
    int s0, s1, c0, cb, q0, qb;
    i64 offset = 0;
  };
  std::vector<std::vector<RawBlock>> sched(g);
  int max_cb = 1, max_qb = 1, max_shells = 1;
  std::size_t nrounds = 0;
  for (int r = 0; r < g; ++r) {
    int s0 = s_first_[r];
    while (s0 < s_last_[r]) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0;
      while (s1 < s_last_[r] && cb + ncart_of(aux_h_.shells[s1].l) <= cmax) cb += ncart_of(aux_h_.shells[s1++].l);
      LDFT_REQUIRE(s1 > s0, "gto mgpu: arena too small for one auxiliary shell");
      const int q0 = aux_sph_off_[s0], qb = aux_sph_off_[s1] - q0;
      sched[r].push_back({s0, s1, c0, cb, q0, qb});
      max_cb = std::max(max_cb, cb);
      max_qb = std::max(max_qb, qb);
      max_shells = std::max(max_shells, s1 - s0);
      s0 = s1;
    }
    nrounds = std::max(nrounds, sched[r].size());
  }

  // Transform x -> y -> x -> y, then pack into the now idle x. Gather a round in one collective
  // within the former Cartesian + spherical + two packed buffers. For wider groups that exceed this
  // bound keep streaming one source at a time; scratch never grows with the number of ranks.
  const i64 sxc = static_cast<i64>(nco) * nco, slot = np * max_qb;
  const i64 limit = (sxc + nn) * max_cb + 2 * slot;
  i64 x_count = sxc * max_cb;
  std::vector<std::vector<Comm::Segment>> segments(nrounds);
  for (std::size_t round = 0; round < nrounds; ++round) {
    i64 count = 0;
    for (int src = 0; src < g; ++src) {
      if (round >= sched[src].size()) continue;
      RawBlock& blk = sched[src][round];
      blk.offset = count;
      segments[round].push_back({count * sizeof(double), np * blk.qb * sizeof(double), src});
      count += np * blk.qb;
    }
    if (count > limit) segments[round].clear();
    x_count = std::max(x_count, count > limit ? 2 * slot : count);
  }

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* x = ar.alloc<double>(x_count);
    double* y = ar.alloc<double>(static_cast<i64>(nco) * ns * max_cb);
    TripleBlocks triples(dev, rk.orb_h, rk.aux_h, rk.pairs, kSmallL, false);
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_shells);
    const bool need_zero = rk.pairs.size() < static_cast<std::size_t>(rk.orb.nshell) * (rk.orb.nshell + 1) / 2;

    for (std::size_t round = 0; round < nrounds; ++round) {
      const bool gather = !segments[round].empty();
      // Phase 1: all ranks evaluate their own 3c Rys block in parallel.
      if (round < sched[r].size()) {
        const RawBlock& blk = sched[r][round];
        const auto [nt, nsmall] = triples.expand(dev, rk.orb.nshell, blk.s0, blk.s1, d_tr);
        if (need_zero) dev.zero(x, static_cast<std::size_t>(sxc) * blk.cb * sizeof(double));
        coulomb_3c(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt,
                   x - blk.c0 * sxc, 1, nco, sxc, true, nsmall);
        orb_to_sph_run(dev, rk.orb, x, y, x, blk.cb);
        sph_axis_run(dev, rk.aux, blk.q0, blk.qb, blk.c0, nn, 1, x, nn, 0, y, nn, 0);
        pack_block_into(dev, y, ns, np, blk.qb, x + (gather ? blk.offset : 0));
      }
      // Phase 2: even ranks with no raw block take part. Accumulate B_r in the original source order.
      if (gather) rk.comm->allgather_device(x, segments[round]);
      for (int src = 0; src < g; ++src) {
        if (round >= sched[src].size()) continue;
        const RawBlock& blk = sched[src][round];
        double* ptr = x + (gather ? blk.offset : (r == src ? 0 : slot));
        if (!gather) rk.comm->broadcast_device(ptr, np * blk.qb, src);
        const int j0 = rk.first_fitted(blk.q0);
        if (j0 < rk.nloc) {
          // The first raw block covers all fitted columns, even for triangular W.
          // Initialize B with that product rather than zeroing and rereading it.
          gemm(dev, 'N', 'N', static_cast<int>(np), rk.nloc - j0, blk.qb, 1.0, ptr, static_cast<int>(np),
               rk.w_sub + blk.q0 + static_cast<i64>(j0) * nau, nau, blk.q0 == 0 ? 0.0 : 1.0,
               rk.b + static_cast<i64>(j0) * np, static_cast<int>(np));
        }
      }
    }
    dev.sync();
  });
}

void GtoMgpu::set_exchange_single(bool on) {
  if (single_ == on) return;
  single_ = on;
  threads_->run([&](int r) {
    if (ranks_[r]->snk) ranks_[r]->snk->set_single(on);
  });
}

void GtoMgpu::set_xc_mode(int mode) { xc_mode_ = mode; }

void GtoMgpu::eigh(int n, const double* f, const double* s, double* w, double* c) {
  threads_->run([&](int r) {
    if (r != 0) return;
    Device& dev = *ranks_[0]->dev;
    ArenaScope sc(dev.arena());
    auto& ar = dev.arena();
    const i64 nn = static_cast<i64>(n) * n;
    double* a = ar.alloc<double>(nn);
    double* b = ar.alloc<double>(nn);
    double* dw = ar.alloc<double>(n);
    int* info = ar.alloc<int>(1);
    dev.upload(a, f, nn * sizeof(double));
    dev.upload(b, s, nn * sizeof(double));
    const int lwork = dense_solver::sygvd_lower_lwork(dev, n, a, b, dw);
    double* work = ar.alloc<double>(lwork);
    dense_solver::sygvd_lower(dev, n, a, b, dw, work, lwork, info);
    int status = 0;
    dev.download(&status, info, sizeof(int));
    LDFT_REQUIRE(status == 0, "gto mgpu: generalized eigensolve failed: " << status);
    dev.download(w, dw, n * sizeof(double));
    dev.download(c, a, nn * sizeof(double));
  });
}

void GtoMgpu::scf_residual(const double* f, const double* s, const double* co, int nocc, double* err) {
  const int n = nao();
  LDFT_REQUIRE(nocc > 0 && nocc <= n, "gto mgpu: invalid occupied column count");
  threads_->run([&](int r) {
    if (r != 0) return;
    auto& rk = *ranks_[0];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope scope(ar);
    const i64 no = static_cast<i64>(n) * nocc, nn = static_cast<i64>(n) * n;
    double* c = ar.alloc<double>(no);
    double* sc = ar.alloc<double>(no);
    double* fc = ar.alloc<double>(no);
    // F and S arrive row-major. Use the two idle rank buffers, keeping F and F^T distinct
    // even for small asymmetries from incremental exchange or an external XC potential.
    dev.upload(c, co, no * sizeof(double));
    dev.upload(rk.d_out, s, nn * sizeof(double));
    gemm(dev, 'T', 'N', n, nocc, n, 1.0, rk.d_out, n, c, n, 0.0, sc, n);
    dev.upload(rk.d_mat, f, nn * sizeof(double));
    gemm(dev, 'T', 'N', n, nocc, n, 1.0, rk.d_mat, n, c, n, 0.0, fc, n);
    gemm(dev, 'N', 'T', n, n, nocc, 2.0, fc, n, sc, n, 0.0, rk.d_out, n);
    gemm(dev, 'N', 'N', n, nocc, n, 1.0, rk.d_mat, n, c, n, 0.0, fc, n);
    gemm(dev, 'N', 'T', n, n, nocc, -2.0, sc, n, fc, n, 1.0, rk.d_out, n);
    dev.download(err, rk.d_out, nn * sizeof(double));
  });
}

Device& GtoMgpu::root_device() { return *ranks_[0]->dev; }

void GtoMgpu::coulomb(const double* d, double* j, Memory mem) {
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns, np = npair();
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dp = dev.arena().alloc<double>(np);
    double* jp = dev.arena().alloc<double>(np);
    if (mem == Memory::Root) {
      if (r == 0) pack_sym_d(dev, d, ns, dp);
      rk.comm->broadcast_device(dp, np);
    } else {
      dev.upload(rk.d_mat, d, nn * sizeof(double));
      pack_sym_d(dev, rk.d_mat, ns, dp);
    }
    if (rk.nloc > 0) {
      double* c = dev.arena().alloc<double>(rk.nloc);
      gemm(dev, 'T', 'N', rk.nloc, 1, static_cast<int>(np), 1.0, rk.b, static_cast<int>(np), dp,
           static_cast<int>(np), 0.0, c, rk.nloc);
      gemm(dev, 'N', 'N', static_cast<int>(np), 1, rk.nloc, 1.0, rk.b, static_cast<int>(np), c, rk.nloc, 0.0, jp,
           static_cast<int>(np));
    } else {
      dev.zero(jp, np * sizeof(double));
    }
    // J = sum_r B_r (B_r^T d); only rank zero unpacks the result.
    rk.comm->reduce_device(jp, np);
    if (r == 0) {
      unpack_sym_j(dev, jp, ns, mem == Memory::Root ? j : rk.d_out);
      if (mem == Memory::Host) dev.download(j, rk.d_out, nn * sizeof(double));
    }
  });
}

void GtoMgpu::exchange(const double* x, const double* y, int ncol, double* k, Memory mem) {
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool same = (x == y);
  const bool f32 = single_;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    dev.zero(rk.d_out, nn * sizeof(double));
    const i64 nx = static_cast<i64>(ns) * ncol;
    const double* dx = rk.factor(x, nx, mem);
    const double* dy = same ? dx : rk.factor(y, nx, mem);
    if (rk.nloc > 0 && ncol > 0) {
      const i64 ub = static_cast<i64>(ns) * rk.pblk;
      if (f32) {
        float* u = ar.alloc<float>(ub * ns);
        float* xf = ar.alloc<float>(static_cast<i64>(ns) * ncol);
        float* yf = same ? xf : ar.alloc<float>(static_cast<i64>(ns) * ncol);
        float* kf = ar.alloc<float>(nn);
        cast_d2f(dev, static_cast<i64>(ns) * ncol, dx, xf);
        if (!same) cast_d2f(dev, static_cast<i64>(ns) * ncol, dy, yf);
        const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 4 - 1024;
        const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, room / (2 * ub))));
        float* bx = ar.alloc<float>(ub * cc);
        float* by = same ? bx : ar.alloc<float>(ub * cc);
        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
          const float* uu = rk.ublock32(p0, pb, u);
          for (int i0 = 0; i0 < ncol; i0 += cc) {
            const int nc = std::min(cc, ncol - i0);
            gemm_batched(dev, 'N', 'N', rows, nc, ns, 1.0f, uu, rows, 0, xf + static_cast<i64>(i0) * ns, ns, 0, 0.0f,
                         bx, rows, 0, 1);
            if (!same)
              gemm_batched(dev, 'N', 'N', rows, nc, ns, 1.0f, uu, rows, 0, yf + static_cast<i64>(i0) * ns, ns, 0, 0.0f,
                           by, rows, 0, 1);
            gemm_batched(dev, 'N', 'T', ns, ns, pb * nc, 1.0f, bx, ns, 0, by, ns, 0, 0.0f, kf, ns, 0, 1);
            add_f2d(dev, nn, kf, rk.d_out);
          }
        }
      } else {
        double* u = ar.alloc<double>(ub * ns);
        const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
        const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, room / (4 * ub))));
        double* bx = ar.alloc<double>(ub * cc);
        double* by = same ? bx : ar.alloc<double>(ub * cc);
        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
          unpack_launch(dev, rk.b + static_cast<i64>(p0) * rk.npair, rk.npair, ns, pb, u);
          for (int i0 = 0; i0 < ncol; i0 += cc) {
            const int nc = std::min(cc, ncol - i0);
            gemm(dev, 'N', 'N', rows, nc, ns, 1.0, u, rows, dx + static_cast<i64>(i0) * ns, ns, 0.0, bx, rows);
            if (!same)
              gemm(dev, 'N', 'N', rows, nc, ns, 1.0, u, rows, dy + static_cast<i64>(i0) * ns, ns, 0.0, by, rows);
            gemm(dev, 'N', 'T', ns, ns, pb * nc, 1.0, bx, ns, by, ns, 1.0, rk.d_out, ns);
          }
        }
      }
    }
    rk.comm->reduce_device(rk.d_out, nn);
    rk.result(k, rk.d_out, nn, mem);
  });
}

void GtoMgpu::set_exchange_right(const double* y, int ncol, Memory mem) {
  const int ns = orb_h_.nsph;
  by_cols_ = 0;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    rk.by_cols = ncol;
    if (ncol == 0) return;
    if (rk.nloc > 0 && !rk.by) {
      rk.by = dev.arena().alloc<double>(static_cast<i64>(ns) * rk.nloc * ncol);
      rk.by_cap = ncol;
    }
    ArenaScope sc(dev.arena());
    const double* dy = rk.factor(y, static_cast<i64>(ns) * ncol, mem);
    if (!rk.nloc) return;
    LDFT_REQUIRE(ncol <= rk.by_cap, "gto mgpu: first set_k_right fixes the maximum column count");
    double* u = dev.arena().alloc<double>(static_cast<i64>(ns) * rk.pblk * ns);
    for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
      const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
      unpack_launch(dev, rk.b + static_cast<i64>(p0) * rk.npair, rk.npair, ns, pb, u);
      gemm(dev, 'N', 'N', rows, ncol, ns, 1.0, u, rows, dy, ns, 0.0, rk.by + static_cast<i64>(p0) * ns * ncol, rows);
    }
    dev.sync();
  });
  // Keep the key, not another copy of B Y. A caller can mutate or reuse the input address.
  if (mem == Memory::Host && ncol > 0) right_y_.assign(y, y + static_cast<i64>(ns) * ncol);
  else right_y_.clear();
  by_cols_ = ncol;
}

void GtoMgpu::exchange_right(const double* x, int nset, RightOp op, double* k, Memory mem) {
  LDFT_REQUIRE(by_cols_ > 0, "gto mgpu: exchange_right without set_exchange_right");
  const int ns = orb_h_.nsph, nc = by_cols_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool delta = op == RightOp::ScfDelta;
  LDFT_REQUIRE(!delta || nset == 1, "gto mgpu: expected a single SCF update");
  const bool f32 = single_ || delta;
  const bool reuse = op == RightOp::Reference || (mem == Memory::Host && !f32 && nset == 1 &&
                     !right_y_.empty() && std::equal(right_y_.begin(), right_y_.end(), x));
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dk = mem == Memory::Root && r == 0 && !delta ? k : ar.alloc<double>(nset * nn);
    dev.zero(dk, static_cast<std::size_t>(nset) * nn * sizeof(double));
    const i64 nx = static_cast<i64>(ns) * nc * nset;
    const double* dx = reuse ? nullptr : rk.factor(x, nx, mem);
    if (reuse) {
      // The reference Fock build asks for K(Y,Y) immediately after caching B Y.
      for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
        const int pb = std::min(rk.pblk, rk.nloc - p0);
        const double* by = rk.by + static_cast<i64>(p0) * ns * nc;
        gemm(dev, 'N', 'T', ns, ns, pb * nc, 1.0, by, ns, by, ns, 1.0, dk, ns);
      }
    } else if (rk.nloc > 0 && nset > 0) {
      const i64 ub = static_cast<i64>(ns) * rk.pblk;
      if (f32) {
        float* u = ar.alloc<float>(ub * ns);
        float* xf = ar.alloc<float>(nx);
        float* kf = ar.alloc<float>(nn);
        float* byb = ar.alloc<float>(ub * nc);
        if (delta) dev.zero(rk.d_mat, nn * sizeof(double));
        cast_d2f(dev, nx, dx, xf);
        const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 4 - 1024;
        const int sb = static_cast<int>(std::min<i64>(nset, std::max<i64>(1, room / (ub * nc))));
        float* bx = ar.alloc<float>(ub * nc * sb);
        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
          const float* uu = rk.ublock32(p0, pb, u);
          cast_d2f(dev, static_cast<i64>(rows) * nc, rk.by + static_cast<i64>(p0) * ns * nc, byb);
          for (int s0 = 0; s0 < nset; s0 += sb) {
            const int m = std::min(sb, nset - s0);
            gemm_batched(dev, 'N', 'N', rows, nc * m, ns, 1.0f, uu, rows, 0, xf + static_cast<i64>(s0) * nc * ns, ns,
                         0, 0.0f, bx, rows, 0, 1);
            for (int s = 0; s < m; ++s) {
              gemm_batched(dev, 'N', 'T', ns, ns, pb * nc, 1.0f, bx + s * static_cast<i64>(rows) * nc, ns, 0, byb, ns,
                           0, 0.0f, kf, ns, 0, 1);
              add_f2d(dev, nn, kf, dk + (s0 + s) * nn);
              if (delta) {
                // Both terms need B Delta. Preserve the two FP32 products and separate
                // FP64 sums, but unpack/transform only once and reduce a single matrix.
                gemm_batched(dev, 'N', 'T', ns, ns, pb * nc, 1.0f, bx, ns, 0, bx, ns, 0, 0.0f, kf, ns, 0, 1);
                add_f2d(dev, nn, kf, rk.d_mat);
              }
            }
          }
        }
        if (delta) {
          double* sum = rk.d_mat;
          parallel_for(dev, nn, [=] __device__(i64 i) { sum[i] += dk[i] + dk[i % ns * ns + i / ns]; });
          dk = sum;
        }
      } else {
        double* u = ar.alloc<double>(ub * ns);
        const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
        const int sb = static_cast<int>(std::min<i64>(nset, std::max<i64>(1, room / (2 * ub * nc))));
        double* bx = ar.alloc<double>(ub * nc * sb);
        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
          unpack_launch(dev, rk.b + static_cast<i64>(p0) * rk.npair, rk.npair, ns, pb, u);
          const double* byb = rk.by + static_cast<i64>(p0) * ns * nc;
          for (int s0 = 0; s0 < nset; s0 += sb) {
            const int m = std::min(sb, nset - s0);
            gemm(dev, 'N', 'N', rows, nc * m, ns, 1.0, u, rows, dx + static_cast<i64>(s0) * nc * ns, ns, 0.0, bx,
                 rows);
            for (int s = 0; s < m; ++s)
              gemm(dev, 'N', 'T', ns, ns, pb * nc, 1.0, bx + s * static_cast<i64>(rows) * nc, ns, byb, ns, 1.0,
                   dk + (s0 + s) * nn, ns);
          }
        }
      }
    }
    if (op == RightOp::Antisymmetric) rk.reduce_antisymmetric(dk, nset, SkewInput::Raw);
    else rk.comm->reduce_device(dk, nset * nn);
    if (dk != k) rk.result(k, dk, nset * nn, mem);
  });
}

void GtoMgpu::giao_nuclei(const NuclearShielding& task) {
  const int g = ngpu();
  threads_->run([&](int r) {
    auto& rk = *ranks_[r];
    task.contract(*rk.dev, rk.orb, rk.rys, rk.d_mat, i64(task.natm) * r / g, i64(task.natm) * (r + 1) / g);
  });
}

void GtoMgpu::giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                      double* vk) {
  const int ns = orb_h_.nsph, nau = aux_h_.nsph, g = ngpu();
  const i64 nn = static_cast<i64>(ns) * ns, np = npair(), sbc = static_cast<i64>(ns) * nocc;
  LDFT_REQUIRE(nocc > 0 && nocc <= ns, "gto mgpu: invalid occupied column count");
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const char* f32e = std::getenv("LOUPDFT_GIAO_F32");
  const bool f32 = f32e ? std::atoi(f32e) != 0 : kGiaoF32Default;
  const bool reuse_by = by_cols_ == nocc && !right_y_.empty() && std::equal(right_y_.begin(), right_y_.end(), co);
  int max_nraw = 1;
  for (int r = 0; r < g; ++r) max_nraw = std::max(max_nraw, q_last_[r] - q_first_[r]);

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    const int nco = rk.orb.ncart;
    double* dco = ar.alloc<double>(sbc);
    dev.upload(dco, co, sbc * sizeof(double));
    dev.upload(rk.d_mat, d, nn * sizeof(double));

    // 1. Global c_fit = W^T (B^T d) = sum_r w_sub_r * (B_r^T d).
    double* cfit = ar.alloc<double>(nau);
    {
      ArenaScope s1(ar);
      double* dp = ar.alloc<double>(np);
      pack_sym_d(dev, rk.d_mat, ns, dp);
      if (rk.nloc > 0) {
        double* cloc = ar.alloc<double>(rk.nloc);
        gemm(dev, 'T', 'N', rk.nloc, 1, static_cast<int>(np), 1.0, rk.b, static_cast<int>(np), dp,
             static_cast<int>(np), 0.0, cloc, rk.nloc);
        gemm(dev, 'N', 'N', nau, 1, rk.nloc, 1.0, rk.w_sub, nau, cloc, rk.nloc, 0.0, cfit, nau);
      } else {
        dev.zero(cfit, nau * sizeof(double));
      }
      rk.comm->allreduce_device(cfit, nau);
    }

    // 2. Local BC' slice for this rank's raw auxiliary shells [q_first_[r], q_last_[r]) (1/G VRAM!).
    const int my_q0 = q_first_[r], my_nraw = q_last_[r] - my_q0;
    double* bcp_mine = my_nraw > 0 ? ar.alloc<double>(sbc * my_nraw) : nullptr;
    {
      ArenaScope s2(ar);
      double* bt_co = rk.nloc > 0 ? ar.alloc<double>(sbc * rk.nloc) : nullptr;
      if (rk.nloc > 0) {
        ArenaScope s2u(ar);
        double* u = reuse_by ? nullptr : ar.alloc<double>(static_cast<i64>(ns) * rk.pblk * ns);
        double* bcb = reuse_by ? nullptr : ar.alloc<double>(sbc * rk.pblk);
        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
          const i64 off = static_cast<i64>(p0) * sbc;
          if (!reuse_by) {
            unpack_launch(dev, rk.b + static_cast<i64>(p0) * np, np, ns, pb, u);
            gemm(dev, 'N', 'N', rows, nocc, ns, 1.0, u, rows, dco, ns, 0.0, bcb, rows);
          }
          giao_perm_bco(dev, ns, nocc, pb, reuse_by ? rk.by + off : bcb, bt_co + off);
        }
      }
      // Stream the destination slice in unpack-sized panels. Bound both the arena and peer staging.
      const int panel = std::min(max_nraw, std::max(1, static_cast<int>((64LL << 20) / (8 * sbc))));
      double* bcp_tmp = ar.alloc<double>(sbc * panel);
      for (int dest = 0; dest < g; ++dest) {
        const int q0 = q_first_[dest], nq = q_last_[dest] - q0;
        for (int j = 0; j < nq; j += panel) {
          const int width = std::min(panel, nq - j);
          // Only the owner contracts this panel. Form its contribution in the final slice directly.
          double* dst = r == dest ? bcp_mine + sbc * j : bcp_tmp;
          const int k0 = rk.first_fitted(q0 + j);
          if (k0 < rk.nloc) {
            gemm(dev, 'N', 'T', static_cast<int>(sbc), width, rk.nloc - k0, 1.0, bt_co + sbc * k0,
                 static_cast<int>(sbc), rk.w_sub + q0 + j + static_cast<i64>(k0) * nau, nau, 0.0, dst,
                 static_cast<int>(sbc));
          } else {
            dev.zero(dst, sbc * width * sizeof(double));
          }
          rk.comm->reduce_device(dst, sbc * width, dest);
        }
      }
    }

    // 3. 3-centre GIAO Rys integrals & contractions on this rank's 1/G auxiliary shells [s_first_[r], s_last_[r]).
    double* dvj = ar.alloc_zero<double>(3 * nn);
    double* dvk = ar.alloc_zero<double>(3 * nn);
    if (s_first_[r] < s_last_[r]) {
      ArenaScope s3(ar);
      double* rn = ar.alloc<double>(3LL * ns);
      dev.upload(rn, centres.data(), 3LL * ns * sizeof(double));
      const std::size_t room = ar.capacity() - ar.used();
      const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn + 2.5 * sbc) +
                           sizeof(Triple) * static_cast<double>(rk.pairs.size());
      const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * static_cast<double>(room) / per_c)));
      double* x = ar.alloc<double>(3LL * nco * nco * cmax);
      double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
      double* rr = ar.alloc<double>(3 * nn * cmax);
      double* gg = ar.alloc<double>(nn * cmax);
      double* gs = ar.alloc<double>(nn * cmax);
      double* gc = ar.alloc<double>(sbc * cmax);
      double* gt = ar.alloc<double>(sbc * cmax);
      float* cof = f32 ? ar.alloc<float>(sbc) : nullptr;
      float* bpf = f32 ? ar.alloc<float>(sbc * cmax) : nullptr;
      float* vkf = f32 ? ar.alloc<float>(nn) : nullptr;
      if (f32) cast_d2f(dev, sbc, dco, cof);

      int max_sh = 1;
      for (int a0 = s_first_[r]; a0 < s_last_[r];) {
        int a1 = a0, cb = 0;
        while (a1 < s_last_[r] && cb + ncart_of(aux_h_.shells[a1].l) <= cmax) cb += ncart_of(aux_h_.shells[a1++].l);
        a1 = std::max(a1, a0 + 1);
        max_sh = std::max(max_sh, a1 - a0);
        a0 = a1;
      }
      TripleBlocks triples(dev, rk.orb_h, rk.aux_h, rk.pairs, kSmallLR, giao_skip);
      Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_sh);
      const int nraw = rk.orb.nshell;
      const bool need_zero = giao_skip || rk.pairs.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2;
      int s0 = s_first_[r];
      while (s0 < s_last_[r]) {
        const int c0 = aux_h_.shells[s0].cart;
        int s1 = s0, cb = 0;
        while (s1 < s_last_[r] && cb + ncart_of(aux_h_.shells[s1].l) <= cmax) cb += ncart_of(aux_h_.shells[s1++].l);
        LDFT_REQUIRE(s1 > s0, "gto mgpu: arena too small for one auxiliary shell (GIAO)");
        const i64 sxc = static_cast<i64>(nco) * nco, sblk = sxc * cmax;
        const auto [nt, nsmall] = triples.expand(dev, nraw, s0, s1, d_tr);
        if (need_zero)
          for (int o = 0; o < 3; ++o) dev.zero(x + o * sblk, static_cast<std::size_t>(sxc) * cb * sizeof(double));
        double* const outs[4] = {nullptr, x - c0 * sxc, x + sblk - c0 * sxc, x + 2 * sblk - c0 * sxc};
        coulomb_3c_r(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt, outs, 1,
                     nco, sxc, true, nsmall);
        for (int dd = 0; dd < 3; ++dd) orb_to_sph_run(dev, rk.orb, x + dd * sblk, t, rr + static_cast<i64>(dd) * nn * cmax, cb);
        const int p0 = aux_sph_off_[s0], pb = aux_sph_off_[s1] - p0;
        const double* bblk = bcp_mine + static_cast<i64>(p0 - my_q0) * sbc;
        if (f32) cast_d2f(dev, sbc * pb, bblk, bpf);
        for (int xx = 0; xx < 3; ++xx) {
          const int y = (xx + 1) % 3, zc = (xx + 2) % 3;
          giao_form_g(dev, ns, cb, rr + static_cast<i64>(y) * nn * cmax, rr + static_cast<i64>(zc) * nn * cmax, rn, y,
                      zc, gg);
          sph_axis_run(dev, rk.aux, p0, pb, c0, nn, 1, gg, nn, 0, gs, nn, 0);
          gemm(dev, 'N', 'N', static_cast<int>(nn), 1, pb, 1.0, gs, static_cast<int>(nn), cfit + p0, pb, 1.0,
               dvj + static_cast<i64>(xx) * nn, static_cast<int>(nn));
          const i64 rows = static_cast<i64>(ns) * pb;
          if (f32) {
            float* gsf = reinterpret_cast<float*>(gg);
            float* gtf = reinterpret_cast<float*>(gt);
            float* gcf = reinterpret_cast<float*>(gc);
            cast_d2f(dev, nn * pb, gs, gsf);
            gemm_batched(dev, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0f, gsf, ns, 0, cof, ns, 0, 0.0f, gtf,
                         static_cast<int>(rows), 0, 1);
            giao_neg_perm(dev, ns, nocc, pb, gtf, gcf);
            gemm_batched(dev, 'N', 'T', ns, ns, nocc * pb, 2.0f, gcf, ns, 0, bpf, ns, 0, 0.0f, vkf, ns, 0, 1);
            add_f2d(dev, nn, vkf, dvk + static_cast<i64>(xx) * nn);
          } else {
            gemm(dev, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0, gs, ns, dco, ns, 0.0, gt,
                 static_cast<int>(rows));
            giao_neg_perm(dev, ns, nocc, pb, gt, gc);
            gemm(dev, 'N', 'T', ns, ns, nocc * pb, 2.0, gc, ns, bblk, ns, 1.0, dvk + static_cast<i64>(xx) * nn, ns);
          }
        }
        s0 = s1;
      }
    }

    rk.comm->reduce_device(dvj, 3 * nn);
    rk.reduce_antisymmetric(dvk, 3, SkewInput::Raw);
    if (r == 0) {
      dev.download(vj, dvj, 3 * nn * sizeof(double));
      dev.download(vk, dvk, 3 * nn * sizeof(double));
    }
  });
}

// --------------------------------------------------------------------------------------- Distributed XC grid

void GtoMgpu::set_grid(const std::vector<double>& points, const std::vector<double>& centres, int block) {
  LDFT_REQUIRE(!points.empty(), "gto mgpu: empty XC grid");
  grid_npoints_ = static_cast<int>(points.size() / 4);
  std::vector<std::vector<double>> rpts;
  partition_points(points, orb_h_, ngpu(), block > 0 ? block : 4096, true, rpts, grid_pt_idx_);
  const int nao = orb_h_.nsph;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    rk.grid.reset();
    if (!rpts[r].empty()) {
      rk.grid = std::make_unique<GtoGrid>(*rk.dev, orb_h_.shells, orb_h_.exps, orb_h_.coefs, orb_h_.c2s, nao, centres,
                                          rpts[r], block);
    }
  });
}

std::pair<double, double> GtoMgpu::vxc(const GtoXc& xc, const double* x, const double* y, int ncol, double* v,
                                       double* device_en) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool same = (x == y);
  double out_exc = 0.0, out_nel = 0.0;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double en[2] = {0.0, 0.0};
    const Memory mem = device_en ? Memory::Root : Memory::Host;
    const i64 nx = static_cast<i64>(ns) * ncol;
    const double* dx = rk.factor(x, nx, mem);
    const double* dy = same ? dx : rk.factor(y, nx, mem);
    double* de = device_en && r != 0 ? dev.arena().alloc<double>(2) : device_en;
    if (rk.grid) {
      rk.grid->set_single(single_);
      rk.grid->set_mode(xc_mode_);
      const auto res = rk.grid->vxc(xc, dx, dy, ncol, rk.d_out, nullptr, de);
      en[0] = res.first;
      en[1] = res.second;
    } else {
      dev.zero(rk.d_out, nn * sizeof(double));
      if (de) dev.zero(de, 2 * sizeof(double));
    }
    rk.reduce_symmetric_output();
    rk.result(v, rk.d_out, nn, mem);
    if (de) rk.comm->reduce_device(de, 2);
    else {
      rk.comm->allreduce(en, 2);
      if (r == 0) {
        out_exc = en[0];
        out_nel = en[1];
      }
    }
  });
  return {out_exc, out_nel};
}

void GtoMgpu::vxc_giao(const GtoXc& xc, const double* x, const double* y, int ncol, double* v) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool same = (x == y);
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dv = dev.arena().alloc<double>(3 * nn);
    if (rk.grid) {
      double* dx = dev.arena().alloc<double>(static_cast<i64>(ns) * ncol);
      double* dy = same ? dx : dev.arena().alloc<double>(static_cast<i64>(ns) * ncol);
      dev.upload(dx, x, static_cast<i64>(ns) * ncol * sizeof(double));
      if (!same) dev.upload(dy, y, static_cast<i64>(ns) * ncol * sizeof(double));
      rk.grid->vxc_giao(xc, dx, dy, ncol, dv);
    } else {
      dev.zero(dv, 3 * nn * sizeof(double));
    }
    rk.reduce_antisymmetric(dv, 3, SkewInput::Projected);
    if (r == 0) dev.download(v, dv, 3 * nn * sizeof(double));
  });
}

double GtoMgpu::xc_grad(const GtoXc& xc, const double* x, int ncol, int natm, const std::vector<double>& atoms,
                        const std::vector<int>& ao_atom, const std::vector<int>& owner, const std::vector<double>& vol,
                        const std::vector<double>& radii_a, double* grad) {
  const int ns = orb_h_.nsph;
  double out_exc = 0.0;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    std::vector<double> g_loc(3 * static_cast<std::size_t>(natm), 0.0);
    double e_loc = 0.0;
    if (rk.grid) {
      const auto& pidx = grid_pt_idx_[r];
      std::vector<int> ow_loc(pidx.size());
      std::vector<double> vo_loc(pidx.size());
      for (std::size_t i = 0; i < pidx.size(); ++i) {
        ow_loc[i] = owner[pidx[i]];
        vo_loc[i] = vol[pidx[i]];
      }
      double* dx = dev.arena().alloc<double>(static_cast<i64>(ns) * ncol);
      dev.upload(dx, x, static_cast<i64>(ns) * ncol * sizeof(double));
      e_loc = rk.grid->xc_grad(xc, dx, ncol, natm, atoms, ao_atom, ow_loc, vo_loc, radii_a, g_loc.data());
    }
    rk.comm->allreduce(g_loc);
    e_loc = rk.comm->allreduce(e_loc);
    if (r == 0) {
      std::copy(g_loc.begin(), g_loc.end(), grad);
      out_exc = e_loc;
    }
  });
  return out_exc;
}

// --------------------------------------------------------------------------------------- Distributed COSX

std::vector<double> GtoMgpu::snk_set_grid(const std::vector<double>& points, int block) {
  LDFT_REQUIRE(!points.empty(), "gto mgpu: empty COSX grid");
  snk_right_cols_ = 0;
  std::vector<std::vector<double>> rpts;
  std::vector<std::vector<int>> ridx;
  partition_points(points, orb_h_, ngpu(), block > 0 ? block : 1024, false, rpts, ridx);
  const int ns = orb_h_.nsph;
  std::vector<std::vector<double>> overlap(ngpu());
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    rk.snk.reset();
    rk.cosx_points = static_cast<int>(rpts[r].size() / 4);
    if (!rpts[r].empty()) {
      rk.snk = std::make_unique<GtoSnK>(*rk.dev, orb_h_.shells, orb_h_.exps, orb_h_.coefs, orb_h_.c2s, ns, rpts[r],
                                        block);
      rk.snk->set_single(single_);
      overlap[r] = rk.snk->numerical_overlap();
    }
  });
  // The host builds Q once. Rank zero always owns the first chunk; skip empty ranks.
  for (int r = 1; r < ngpu(); ++r)
    for (std::size_t i = 0; i < overlap[r].size(); ++i) overlap[0][i] += overlap[r][i];
  return std::move(overlap[0]);
}

void GtoMgpu::snk_set_q(const std::vector<double>& q) {
  LDFT_REQUIRE(ranks_[0]->snk, "gto mgpu: no COSX grid");
  threads_->run([&](int r) {
    if (ranks_[r]->snk) ranks_[r]->snk->set_q(q);
  });
}

void GtoMgpu::snk_exchange(const double* x, const double* y, int ncol, double* k, bool update, Memory mem) {
  LDFT_REQUIRE(ranks_[0]->snk, "gto mgpu: no COSX grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool same = (x == y);
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    const i64 nx = static_cast<i64>(ns) * ncol;
    const double* dx = rk.factor(x, nx, mem);
    const double* dy = same ? dx : rk.factor(y, nx, mem);
    if (rk.snk) {
      rk.snk->set_single(single_);
      rk.snk->exchange(dx, dy, ncol, rk.d_out, update);
    } else {
      dev.zero(rk.d_out, nn * sizeof(double));
    }
    if (same || update) rk.reduce_symmetric_output();
    else rk.comm->reduce_device(rk.d_out, nn);
    rk.result(k, rk.d_out, nn, mem);
  });
}

void GtoMgpu::snk_set_right(const double* y, int ncol) {
  LDFT_REQUIRE(ranks_[0]->snk, "gto mgpu: no COSX grid");
  const int ns = orb_h_.nsph;
  snk_right_cols_ = ncol;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    if (!rk.snk) return;
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dy = dev.arena().alloc<double>(static_cast<i64>(ns) * ncol);
    dev.upload(dy, y, static_cast<i64>(ns) * ncol * sizeof(double));
    rk.snk->set_right(dy, ncol);
  });
}

void GtoMgpu::snk_exchange_right(const double* x, int nset, bool anti, double* k, Memory mem) {
  LDFT_REQUIRE(snk_right_cols_ > 0, "gto mgpu: snk_exchange_right without snk_set_right");
  const int ns = orb_h_.nsph, rc = snk_right_cols_;
  const i64 nn = static_cast<i64>(ns) * ns;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dk = mem == Memory::Root && r == 0 ? k : dev.arena().alloc<double>(nset * nn);
    const double* dx = rk.factor(x, static_cast<i64>(ns) * rc * nset, mem);
    if (rk.snk) {
      rk.snk->set_single(single_);
      rk.snk->exchange_right(dx, nset, dk, anti);
    } else {
      dev.zero(dk, static_cast<std::size_t>(nset) * nn * sizeof(double));
    }
    if (anti) rk.reduce_antisymmetric(dk, nset, SkewInput::Projected);
    else rk.comm->reduce_device(dk, nset * nn);
    if (dk != k) rk.result(k, dk, nset * nn, mem);
  });
}

}  // namespace ldft::gto
