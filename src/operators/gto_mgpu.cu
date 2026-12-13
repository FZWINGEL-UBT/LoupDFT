// Layer 3 (operators): multi-GPU coordination for the native molecular Gaussian engine (gto_mgpu.hpp).
#include "operators/gto_mgpu.hpp"
#include "operators/gto_exchange.cuh"
#include "operators/gto_magnetic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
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

__device__ inline int fit_row(const int* index, int pair) {
  return index ? index[pair] - 1 : pair;
}

template <class T>
__global__ void mgpu_unpack_tiles(const double* __restrict__ b, i64 np, int ns, int pb, int ntile, T* __restrict__ u,
                                  const int* __restrict__ index) {
  __shared__ double tile[32][33];
  const int tm = blockIdx.x % ntile, tn = blockIdx.x / ntile;
  if (tm < tn) return;
  const int p = blockIdx.y, m0 = 32 * tm, n0 = 32 * tn, tx = threadIdx.x;
  const double* bp = b + static_cast<i64>(p) * np;
  for (int j = threadIdx.y; j < 32; j += 8) {
    const int n = n0 + j, m = m0 + tx;
    if (m < ns && n < ns && m >= n) {
      const int pair = pair_index(m, n, ns);
      const int row = fit_row(index, pair);
      const double v = row < 0 ? 0.0 : bp[row];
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

void pack_block_into(Device& dev, const double* full, int ns, i64 np, int pb, double* out) {
  const i64 nn = static_cast<i64>(ns) * ns;
  parallel_for(dev, nn * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, n = (i / ns) % ns, p = i / nn;
    if (m < n) return;
    out[p * np + pair_index(m, n, ns)] = full[i];
  });
}

void pack_sym_d(Device& dev, const double* d, int ns, double* dp, const int* index) {
  const i64 n = ns;
  parallel_for(dev, n * n, [=] __device__(i64 i) {
    const i64 m = i % n, k = i / n;
    if (m < k) return;
    const int pair = pair_index(m, k, n);
    const int row = fit_row(index, pair);
    if (row >= 0) dp[row] = m == k ? d[i] : d[i] + d[k + m * n];
  });
}

void unpack_sym_j(Device& dev, const double* jp, int ns, double* j, const int* index = nullptr) {
  const i64 n = ns;
  parallel_for(dev, n * n, [=] __device__(i64 i) {
    const int pair = pair_index(i % n, i / n, n);
    const int row = fit_row(index, pair);
    j[i] = row < 0 ? 0.0 : jp[row];
  });
}

void cast_d2f(Device& dev, i64 n, const double* src, float* dst) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] = static_cast<float>(src[i]); });
}

void add_f2d(Device& dev, i64 n, const float* src, double* dst) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] += static_cast<double>(src[i]); });
}

enum class SkewInput { Raw, Projected };

void giao_perm_bco(Device& dev, int ns, int nocc, int pb, const double* bcb, double* dst) {
  const i64 sbc = static_cast<i64>(ns) * nocc, rows = static_cast<i64>(ns) * pb;
  parallel_for(dev, sbc * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, o = (i / ns) % nocc, p = i / sbc;
    dst[i] = bcb[m + p * ns + o * rows];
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

// The orbital transform stays within a shell pair and W only acts along
// the auxiliary axis. Thus rows omitted by screened_pairs remain exactly
// zero through fitting. Keep the surviving rows in lower-column order.
std::vector<int> fit_rows(const HostBasis& orb, const std::vector<std::pair<int, int>>& pairs,
                          int ncart, int min_cols) {
  const int nsh = static_cast<int>(orb.shells.size()), ns = orb.nsph;
  if (pairs.empty() || pairs.size() == std::size_t(nsh) * (nsh + 1) / 2) return {};
  std::vector<int> start(nsh + 1);
  for (int a = 0; a < nsh; ++a) {
    const int l = orb.shells[a].l;
    start[a + 1] = start[a] + (ns == ncart ? ncart_of(l) : 2 * l + 1);
  }
  std::size_t count = 0;
  for (auto [a, b] : pairs) {
    const int m = start[a + 1] - start[a], n = start[b + 1] - start[b];
    count += a == b ? m * (m + 1) / 2 : m * n;
  }
  // Skip nearly dense molecules. Even the smallest shard must recover
  // both the persistent inverse map and the temporary list from B.
  const std::size_t np = std::size_t(ns) * (ns + 1) / 2;
  if (count * 5 > np * 4 || (np - count) * min_cols * sizeof(double) < (np + count) * sizeof(int) + 512)
    return {};
  std::vector<std::vector<int>> partners(nsh);
  for (auto [a, b] : pairs) partners[b].push_back(a);
  std::vector<int> rows;
  rows.reserve(count);
  for (int b = 0; b < nsh; ++b) {
    std::sort(partners[b].begin(), partners[b].end());
    for (int j = start[b]; j < start[b + 1]; ++j)
      for (int a : partners[b])
        for (int i = std::max(j, start[a]); i < start[a + 1]; ++i) rows.push_back(i + ns * j);
  }
  return rows;
}

// Partition points (npoints x 4) into G spatially compact subsets balanced by chunk cost (n * na^p).
void partition_points(std::span<const double> points, const HostBasis& orb, int ngpu, int target_block,
                      bool quadratic_ao, std::vector<std::vector<int>>& out_idx,
                      std::vector<std::vector<std::pair<int, int>>>* chunks = nullptr, const int* order = nullptr) {
  const int npoints = static_cast<int>(points.size() / 4);
  out_idx.assign(ngpu, {});
  if (chunks) chunks->assign(ngpu, {});
  if (npoints == 0) return;

  std::vector<int> local;
  if (!order) local.resize(npoints);
  const auto ranges = grid_chunks(npoints, ngpu, target_block, order ? nullptr : points.data(), local.data());
  const int* idx = order ? order : local.data();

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
    int rank = 0;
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
  std::vector<int> sizes(ngpu, 0);
  for (auto& c : wr) {
    const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
    c.rank = r;
    load[r] += c.weight;
    const int b = sizes[r];
    sizes[r] += c.e - c.b;
    if (chunks) (*chunks)[r].emplace_back(b, sizes[r]);
  }
  for (int r = 0; r < ngpu; ++r) out_idx[r].reserve(sizes[r]);
  for (const auto& c : wr) {
    auto& ids = out_idx[c.rank];
    ids.insert(ids.end(), idx + c.b, idx + c.e);
  }
}

// Pack on the owning rank's worker, once and in the same order used for gradients.
std::vector<double> rank_points(std::span<const double> points, const std::vector<int>& ids) {
  std::vector<double> result;
  result.reserve(4 * ids.size());
  for (int id : ids) {
    const double* p = points.data() + 4LL * id;
    result.insert(result.end(), p, p + 4);
  }
  return result;
}

}  // namespace

struct GtoMgpuRank {
  int rank = 0;
  int ngpu = 1;
  bool distinct_gpus = true;
  Comm* comm = nullptr;
  std::unique_ptr<Device, Device::ReleaseTransient> dev;

  GtoDf::DevBasis orb, aux;
  Shell* unit = nullptr;
  double* rys = nullptr;

  // Local column j is global column rank + j * ngpu in both B and W^T.
  int npair = 0, nloc = 0, pblk = 1;
  int nrow = 0;
  int* row_index = nullptr;  // triangular AO pair -> B row + 1; zero denotes a screened pair
  double* b = nullptr;      // arena: nrow x nloc; only B, D and J use screened rows
  double* w_sub = nullptr;  // arena: naux x nloc (column-major)
  bool w_lower = false;

  // Uncontracted Cartesian dipoles belong to raw shells, not fitted columns.
  double* dipoles = nullptr;
  int cart_first = 0;
  i64 component_stride = 0;

  void release_dipoles() noexcept {
    if (dipoles) (void)gpuFree(dipoles);
    dipoles = nullptr;
  }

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
    release_dipoles();
    if (b32) {
      (void)gpuFree(b32);
      b32 = nullptr;
    }
    grid.reset();
    snk.reset();
    dev.reset();
  }

  void init_basis(const HostBasis& orb_h, const HostBasis& aux_h) {
    for (const Shell& s : orb_h.shells) LDFT_REQUIRE(2 * s.l + 1 <= kMaxLPair, "gto mgpu: orbital l " << s.l);
    for (const Shell& s : aux_h.shells) LDFT_REQUIRE(s.l <= kMaxLAux, "gto mgpu: auxiliary l " << s.l);
    orb = upload_basis(*dev, orb_h);
    // Metric and three-centre integrals use only the sparse auxiliary map.
    aux = upload_basis(*dev, aux_h, false);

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

    const auto& tab = rys_table();
    rys = ar.alloc<double>(tab.size());
    dev->upload(rys, tab.data(), tab.size() * sizeof(double));

    const i64 nn = static_cast<i64>(orb.nsph) * orb.nsph;
    // Keep both matrices 256-byte aligned, but let response reductions reuse them as a single buffer.
    const i64 stride = (nn + 31) / 32 * 32;
    d_mat = ar.alloc<double>(stride + nn);
    d_out = d_mat + stride;
    npair = orb.nsph * (orb.nsph + 1) / 2;

    // Cyclic by column: every suffix of a triangular fit differs by at most one
    // column per rank, and the per-rank exchange operands are still contiguous.
    nloc = local_count(aux.nsph);
  }

  int local_count(int end) const { return end / ngpu + (rank < end % ngpu); }

  // W[P,Q] is zero for P < Q only with a triangular fit.
  int first_fitted(int q) const { return w_lower ? local_count(q) : 0; }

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

  // Contract before summation: the occupied factor is common to all ranks.
  // Only nset * nao * nocc values cross the interconnect or reach the host.
  void project_right(const double* fields, int nset, const double* co, int occ, double* out, double scale = 1.0) {
    const int n = orb.nsph;
    const i64 no = i64(n) * occ, nn = i64(n) * n;
    double* local = dev->arena().alloc<double>(nset * no);
    if (fields) {
      gemm_batched(*dev, 'N', 'N', n, occ, n, scale, fields, n, nn, co, n, 0, 0.0, local, n, no, nset);
    } else {
      dev->zero(local, nset * no * sizeof(double));
    }
    comm->reduce_device(local, nset * no);
    if (rank == 0) dev->download(out, local, nset * no * sizeof(double));
  }

  // Grid XC and projected COSX produce exactly symmetric local matrices. Reuse the idle density buffer.
  // The aligned full matrix has room for two trailing XC scalars even for n=1 or 2.
  void reduce_symmetric_output(double* root, int extra = 0) {
    pack_block_into(*dev, d_out, orb.nsph, npair, 1, d_mat);
    comm->reduce_device(d_mat, npair + extra);
    if (rank == 0) unpack_sym_j(*dev, d_mat, orb.nsph, root);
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

  template <class T>
  void unpack(int p0, int pb, T* out) const {
    const int ns = orb.nsph, nt = (ns + 31) / 32;
    mgpu_unpack_tiles<T><<<dim3(nt * nt, pb), dim3(32, 8), 0, dev->stream()>>>(
        b + i64(p0) * nrow, nrow, ns, pb, nt, out, row_index);
    LDFT_CUDA(gpuGetLastError());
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
      unpack(p0, pb, scratch);
      return scratch;
    }
    const int bi = p0 / pblk;
    float* dst = b32 + static_cast<i64>(p0) * orb.nsph * orb.nsph;
    if (!b32_ok[bi]) {
      unpack(p0, pb, dst);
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
  pairs_ = screened_pairs(orb_h_, aux_h_);
  // Precompute spherical offsets and shell partition per rank (balanced by Cartesian aux count).
  const int nash = static_cast<int>(aux_h_.shells.size());
  int aux_ncart = 0;
  for (const Shell& s : aux_h_.shells) aux_ncart += ncart_of(s.l);
  const bool aux_cart = (aux_h_.nsph == aux_ncart);
  aux_sph_off_.assign(nash + 1, 0);
  std::vector<int> aux_cart_off(nash + 1, 0);
  for (int s = 0; s < nash; ++s) {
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
    rk.dev.reset(Device::acquire(arena_bytes, true));
    if (const char* emu = std::getenv("LOUPDFT_GTO_GEMM_EMU")) {
      int mode = 0, bits = 0;
      std::sscanf(emu, "%d,%d", &mode, &bits);
      rk.dev->set_gemm_emulation(mode, bits);
      if (mode == 3) rk.dev->calibrate_gemm_emulation();
    }
    rk.comm->attach(*rk.dev);
    // The basis upload, metric, host factorization and first raw integral block
    // need no collective. Only the first gather needs the vendor handles.
    rk.comm->setup_device(true);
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
      comms_.front()->retire_device_group();
    } catch (...) {
    }
  }
  ranks_.clear();
  threads_.reset();
  comms_.clear();
}

std::string GtoMgpu::backend() const { return comms_.empty() ? "none" : comms_[0]->backend(); }

std::size_t GtoMgpu::stored_fit_bytes() const {
  std::size_t bytes = 0;
  for (const auto& rk : ranks_) {
    bytes += sizeof(double) * rk->nrow * rk->nloc;
    if (rk->row_index) bytes += sizeof(int) * rk->npair;
  }
  return bytes;
}

void GtoMgpu::rank_layout(int r, int* gpu, int* fitted, int* raw, int* grid, int* cosx) const {
  LDFT_REQUIRE(r >= 0 && r < ngpu(), "gto mgpu: rank out of range");
  *gpu = ranks_[r]->dev->id();
  *fitted = ranks_[r]->nloc;
  *raw = q_last_[r] - q_first_[r];
  *grid = grid_pt_idx_.empty() ? 0 : static_cast<int>(grid_pt_idx_[r].size());
  *cosx = ranks_[r]->cosx_points;
}

bool GtoMgpu::metric(double* out, double* w, double lindep) {
  bool accepted = false;
  threads_->run([&](int r) {
    if (r != 0) return;
    auto& rk = *ranks_[0];
    accepted = auxiliary_metric(*rk.dev, rk.orb, rk.aux, rk.rys, 0.0, out, w, lindep);
  });
  return accepted;
}

// For a shielding solve, integrate (ab|Q) and (a r b|Q) in one Rys pass.
// Keep the normal arena, an unpacked FP32 exchange cache, and at least as
// much headroom for grid/solver work as the dipoles themselves. Never use a
// mixed quadrature policy across shards if a card has insufficient memory.
bool GtoMgpu::reserve_dipoles() {
  const int g = ngpu();
  std::vector<int> ready(g, 1);
  threads_->run([&](int r) {
    if (s_first_[r] == s_last_[r]) return;
    auto& rk = *ranks_[r];
    rk.cart_first = aux_h_.shells[s_first_[r]].cart;
    const int last = s_last_[r] == rk.aux.nshell ? rk.aux.ncart : aux_h_.shells[s_last_[r]].cart;
    rk.component_stride = cart_pairs(rk.orb.ncart) * (last - rk.cart_first);
    const std::size_t bytes = 3 * sizeof(double) * rk.component_stride;
    const std::size_t cache = sizeof(float) * rk.orb.nsph * rk.orb.nsph * rk.nloc;
    std::size_t free = 0, total = 0;
    LDFT_CUDA(gpuMemGetInfo(&free, &total));
    const auto reserve = std::max(std::size_t(1) << 30, total / 10) + cache;
    const auto copies = std::count(gpus_.begin(), gpus_.end(), gpus_[r]);
    if (free <= reserve || bytes > (free - reserve) / (2 * copies)) {
      ready[r] = 0;
      return;
    }
    const auto status = gpuMalloc(reinterpret_cast<void**>(&rk.dipoles), bytes);
    if (status == gpuErrorMemoryAllocation) {
      (void)gpuGetLastError();
      rk.dipoles = nullptr;
      ready[r] = 0;
    } else {
      LDFT_CUDA(status);
    }
  });
  if (std::find(ready.begin(), ready.end(), 0) == ready.end()) return true;
  threads_->run([&](int r) { ranks_[r]->release_dipoles(); });
  return false;
}

bool GtoMgpu::build_cholesky(double* out, double lindep, int* prepared, const CoreGiao* core) {
  const int n = naux(), g = ngpu();
  auto& root = *ranks_[0];
  Device& dev = *root.dev;
  LDFT_REQUIRE(!root.w_sub, "gto mgpu: Cholesky build requires a fresh fit");
  root.w_sub = dev.arena().alloc<double>(i64(n) * root.nloc);
  {
    ArenaScope scope(dev.arena());
    double* w = dev.arena().alloc<double>(i64(n) * n);
    // The metric needs only the root. Give the other devices disjoint
    // core rows; even a rejected factorization leaves all eight matrices valid.
    bool accepted = false;
    threads_->run([&](int r) {
      auto& rk = *ranks_[r];
      if (!r) {
        accepted = auxiliary_metric(dev, root.orb, root.aux, root.rys, 0.0, out, nullptr, lindep, w);
      } else {
        rk.w_sub = rk.dev->arena().alloc<double>(i64(n) * rk.nloc);
        if (core) core->integrate(*rk.dev, rk.orb, rk.rys, r - 1, g - 1);
      }
    });
    if (!accepted) return false;

    // Scatter interleaved rows of W before the first collective. One root
    // stream orders packing and peer copies, so NCCL can still start in
    // parallel and the staging panel need only fit the largest remote shard.
    double* stage = nullptr;
    for (int r = 0; r < g; ++r) {
      auto& rk = *ranks_[r];
      const i64 count = i64(n) * rk.nloc;
      const bool local = rk.dev->id() == dev.id();
      if (!local && !stage) stage = dev.arena().alloc<double>(count);
      double* dst = local ? rk.w_sub : stage;
      parallel_for(dev, count, [=] __device__(i64 i) {
        dst[i] = w[(i / n * g + r) * n + i % n];
      });
      if (!local)
        LDFT_CUDA(gpuMemcpyPeerAsync(rk.w_sub, rk.dev->id(), stage, dev.id(), count * sizeof(double), dev.stream()));
    }
    dev.sync();
  }
  if (prepared) *prepared = reserve_dipoles();
  build(nullptr);
  return true;
}

void GtoMgpu::build(const double* w) {
  const int nau = aux_h_.nsph, ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns, np = npair();
  bool w_lower = true;
  for (int i = 0; w && i < nau && w_lower; ++i)
    for (int j = i + 1; j < nau; ++j)
      if (w[static_cast<i64>(i) * nau + j] != 0.0) {
        w_lower = false;
        break;
      }

  by_cols_ = 0;
  // Common cmax across all ranks so raw integral rounds stay in lockstep.
  const int g = ngpu(), nco = ranks_[0]->orb.ncart;
  const auto rows = fit_rows(orb_h_, pairs_, nco, nau / g);
  const i64 nr = rows.empty() ? np : static_cast<i64>(rows.size());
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
    if (!rk.b && rk.nloc > 0) {
      rk.nrow = static_cast<int>(nr);
      rk.b = ar.alloc<double>(nr * rk.nloc);
      if (!rows.empty()) rk.row_index = ar.alloc_zero<int>(np);
    }
    if (!rk.w_sub && rk.nloc > 0) rk.w_sub = ar.alloc<double>(static_cast<i64>(nau) * rk.nloc);
    if (w && rk.nloc > 0) {
      std::vector<double> ws(static_cast<std::size_t>(nau) * rk.nloc);
      for (int j = 0; j < rk.nloc; ++j) {
        const int p = r + j * g;
        std::copy_n(w + static_cast<std::size_t>(p) * nau, nau, ws.begin() + static_cast<std::size_t>(j) * nau);
      }
      rk.dev->upload(rk.w_sub, ws.data(), ws.size() * sizeof(double));
    }
    rooms[r] = ar.capacity() - ar.used();
  });

  const auto min_room = *std::min_element(rooms.begin(), rooms.end());
  LDFT_REQUIRE(min_room >= rows.size() * sizeof(int), "gto mgpu: arena too small for fitting rows");
  const auto room = min_room - rows.size() * sizeof(int);
  // Cartesian input and packed output coexist; no full spherical panels.
  const i64 cart = static_cast<i64>(nco) * nco;
  const i64 gathered = std::min(g * nr, cart + nn + 2 * nr);
  const double per_c = 8.0 * (cart + gathered) + sizeof(Triple) * static_cast<double>(pairs_.size());
  int cmax = static_cast<int>(std::clamp(0.80 * room / per_c, 1.0, 2048.0));
  if (const char* e = std::getenv("LOUPDFT_GTO_RAW_CMAX")) cmax = std::max(1, std::min(cmax, std::atoi(e)));

  struct RawBlock {
    int s0, s1, c0, cb, q0, qb;
    i64 offset = 0, padding = 0;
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

  // Write into each rank's gather segment. Wide groups stream one
  // source at a time so scratch stays bounded independently of rank count.
  const i64 sxc = cart, slot = nr * max_qb;
  const i64 limit = (sxc + nn) * max_cb + 2 * slot;
  i64 packed_count = 0;
  const bool vendor_gather = comms_[0]->has_uniform_gather();
  std::vector<std::vector<Comm::Segment>> segments(nrounds);
  for (std::size_t round = 0; round < nrounds; ++round) {
    i64 count = 0, widest = 0;
    for (const auto& blocks : sched) {
      if (round >= blocks.size()) continue;
      const i64 length = nr * blocks[round].qb;
      count += length;
      widest = std::max(widest, length);
    }
    if (count > limit) {
      packed_count = std::max(packed_count, 2 * slot);
      continue;
    }
    // Whole-shell cuts are rarely equal. Spend at most 10% extra bandwidth
    // to replace G broadcasts with one in-place all-gather. Keep the actual
    // matrix widths and accumulation order, including for the tail.
    const bool uniform = vendor_gather && widest * g <= std::min(limit, count + count / 10) &&
                         std::all_of(sched.begin(), sched.end(), [round](const auto& v) { return round < v.size(); });
    i64 offset = 0;
    for (int src = 0; src < g; ++src) {
      if (round >= sched[src].size()) continue;
      RawBlock& blk = sched[src][round];
      const i64 length = uniform ? widest : nr * blk.qb;
      blk.offset = offset;
      blk.padding = length - nr * blk.qb;
      segments[round].push_back({offset * sizeof(double), length * sizeof(double), src});
      offset += length;
    }
    packed_count = std::max(packed_count, offset);
  }

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    int* active = nullptr;
    if (!rows.empty()) {
      active = ar.alloc<int>(nr);
      dev.upload(active, rows.data(), nr * sizeof(int));
      int* index = rk.row_index;
      parallel_for(dev, nr, [=] __device__(i64 i) {
        const int mn = active[i];
        index[pair_index(mn % ns, mn / ns, ns)] = i + 1;
      });
    }
    double* cartesian = ar.alloc<double>(sxc * max_cb);
    double* packed = ar.alloc<double>(packed_count);
    TripleBlocks triples(dev, orb_h_, aux_h_, pairs_, rk.dipoles ? kSmallLR : kSmallL, false);
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_shells);
    const bool need_zero = pairs_.size() < static_cast<std::size_t>(rk.orb.nshell) * (rk.orb.nshell + 1) / 2;

    auto evaluate = [&](std::size_t round) {
      if (round >= sched[r].size()) return;
      const RawBlock& blk = sched[r][round];
      const auto [nt, nsmall] = triples.expand(dev, rk.orb.nshell, blk.s0, blk.s1, d_tr);
      if (need_zero && !active) dev.zero(cartesian, static_cast<std::size_t>(sxc) * blk.cb * sizeof(double));
      if (rk.dipoles) {
        const i64 stride = rk.component_stride, np_cart = cart_pairs(nco);
        double* x = rk.dipoles + (blk.c0 - rk.cart_first) * np_cart;
        if (need_zero)
          for (int d = 0; d < 3; ++d) dev.zero(x + d * stride, np_cart * blk.cb * sizeof(double));
        coulomb_3c_r(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt, x, nco, blk.c0,
                     stride, nsmall, 0.0, triples.compact, cartesian);
        return;
      }
      // pack_3c reads only lower shell pairs; do not scatter their transposes.
      coulomb_3c(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt,
                 cartesian - blk.c0 * sxc, 1, nco, sxc, false, nsmall, 0.0, triples.compact);
    };
    for (std::size_t round = 0; round < nrounds; ++round) {
      const bool gather = !segments[round].empty();
      // Once packed, the Cartesian slab and triple list are free. Produce
      // the next slab during this transfer, without another packed buffer
      // or any change to block boundaries and summation order.
      if (!round || segments[round - 1].empty()) evaluate(round);
      if (round < sched[r].size()) {
        const RawBlock& blk = sched[r][round];
        pack_3c(dev, rk.orb, rk.aux, blk.q0, blk.qb, blk.c0, cartesian, packed + blk.offset, active, nr);
        if (blk.padding) dev.zero(packed + blk.offset + nr * blk.qb, blk.padding * sizeof(double));
      }
      if (gather) {
        if (round + 1 < nrounds)
          rk.comm->allgather_device(packed, segments[round], [&] { evaluate(round + 1); });
        else
          rk.comm->allgather_device(packed, segments[round]);
      }
      for (int src = 0; src < g; ++src) {
        if (round >= sched[src].size()) continue;
        const RawBlock& blk = sched[src][round];
        double* ptr = packed + (gather ? blk.offset : (r == src ? 0 : slot));
        if (!gather) rk.comm->broadcast_device(ptr, nr * blk.qb, src);
        const int j0 = rk.first_fitted(blk.q0);
        if (j0 < rk.nloc) {
          // The first raw block covers all fitted columns, even for triangular W.
          // Initialize B with that product rather than zeroing and rereading it.
          gemm(dev, 'N', 'N', static_cast<int>(nr), rk.nloc - j0, blk.qb, 1.0, ptr, static_cast<int>(nr),
               rk.w_sub + blk.q0 + static_cast<i64>(j0) * nau, nau, blk.q0 == 0 ? 0.0 : 1.0,
               rk.b + static_cast<i64>(j0) * nr, static_cast<int>(nr));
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
  const i64 nn = static_cast<i64>(ns) * ns, np = ranks_[0]->nrow;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dp = dev.arena().alloc<double>(np);
    double* jp = dev.arena().alloc<double>(np);
    if (mem == Memory::Root) {
      if (r == 0) pack_sym_d(dev, d, ns, dp, rk.row_index);
      rk.comm->broadcast_device(dp, np);
    } else {
      dev.upload(rk.d_mat, d, nn * sizeof(double));
      pack_sym_d(dev, rk.d_mat, ns, dp, rk.row_index);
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
      unpack_sym_j(dev, jp, ns, mem == Memory::Root ? j : rk.d_out, rk.row_index);
      if (mem == Memory::Host) dev.download(j, rk.d_out, nn * sizeof(double));
    }
  });
}

void GtoMgpu::exchange(const double* x, const double* y, int ncol, double* k, Memory mem, bool tf32) {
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
            gemm_product32(dev, 'N', rows, nc, ns, uu, rows, xf + i64(i0) * ns, ns, bx, rows, tf32);
            if (!same) gemm_product32(dev, 'N', rows, nc, ns, uu, rows, yf + i64(i0) * ns, ns, by, rows, tf32);
            exchange_product32(dev, ns, pb * nc, bx, by, kf, rk.d_out, nullptr, tf32);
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
          rk.unpack(p0, pb, u);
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
    if (same && mem == Memory::Root) {
      rk.reduce_symmetric_output(k);
    } else {
      rk.comm->reduce_device(rk.d_out, nn);
      rk.result(k, rk.d_out, nn, mem);
    }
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
      rk.unpack(p0, pb, u);
      gemm(dev, 'N', 'N', rows, ncol, ns, 1.0, u, rows, dy, ns, 0.0, rk.by + static_cast<i64>(p0) * ns * ncol, rows);
    }
    dev.sync();
  });
  // Keep the key, not another copy of B Y. A caller can mutate or reuse the input address.
  if (mem == Memory::Host && ncol > 0) right_y_.assign(y, y + static_cast<i64>(ns) * ncol);
  else right_y_.clear();
  by_cols_ = ncol;
}

void GtoMgpu::exchange_right(const double* x, int nset, RightOp op, double* k, Memory mem, bool tf32, const double* co) {
  LDFT_REQUIRE(by_cols_ > 0, "gto mgpu: exchange_right without set_exchange_right");
  const int ns = orb_h_.nsph, nc = by_cols_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool delta = op == RightOp::ScfDelta;
  const bool symmetric = delta || op == RightOp::Reference;
  LDFT_REQUIRE(!co || (op == RightOp::Product && mem == Memory::Host), "gto: expected host product for projection");
  LDFT_REQUIRE(!symmetric || nset == 1, "gto mgpu: expected one symmetric SCF matrix");
  const bool f32 = single_ || delta;
  const bool reuse = op == RightOp::Reference || (mem == Memory::Host && !f32 && nset == 1 &&
                     !right_y_.empty() && std::equal(right_y_.begin(), right_y_.end(), x));
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dk = symmetric ? rk.d_out : (mem == Memory::Root && r == 0 ? k : ar.alloc<double>(nset * nn));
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
      ArenaScope products(ar);
      const i64 ub = static_cast<i64>(ns) * rk.pblk;
      if (f32) {
        float* u = ar.alloc<float>(ub * ns);
        float* xf = ar.alloc<float>(nx);
        float* kf = ar.alloc<float>(nn);
        float* byb = ar.alloc<float>(ub * nc);
        cast_d2f(dev, nx, dx, xf);
        const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 4 - 1024;
        const int sb = static_cast<int>(std::min<i64>(nset, std::max<i64>(1, room / (ub * nc))));
        float* bx = ar.alloc<float>(ub * nc * sb);
        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
          const float* uu = rk.ublock32(p0, pb, u);
          const double* src = rk.by + static_cast<i64>(p0) * ns * nc;
          if (!delta) cast_d2f(dev, static_cast<i64>(rows) * nc, src, byb);
          for (int s0 = 0; s0 < nset; s0 += sb) {
            const int m = std::min(sb, nset - s0);
            gemm_product32(dev, 'N', rows, nc * m, ns, uu, rows, xf + i64(s0) * nc * ns, ns, bx, rows, tf32);
            if (delta) exchange_midpoint32(dev, static_cast<i64>(rows) * nc, src, bx, byb);
            for (int s = 0; s < m; ++s)
              exchange_product32(dev, ns, pb * nc, bx + s * i64(rows) * nc, byb, kf, dk + (s0 + s) * nn, nullptr, tf32);
          }
        }
      } else {
        double* u = ar.alloc<double>(ub * ns);
        const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
        const int sb = static_cast<int>(std::min<i64>(nset, std::max<i64>(1, room / (2 * ub * nc))));
        double* bx = ar.alloc<double>(ub * nc * sb);
        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
          rk.unpack(p0, pb, u);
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
    if (symmetric) {
      if (delta) add_exchange_transpose(dev, ns, dk);
      rk.reduce_symmetric_output(mem == Memory::Root ? k : dk);
      if (mem == Memory::Host) rk.result(k, dk, nn, mem);
      return;
    }
    if (co) return rk.project_right(dk, nset, rk.factor(co, i64(ns) * nc, mem), nc, k);
    if (op == RightOp::Antisymmetric) rk.reduce_antisymmetric(dk, nset, SkewInput::Raw);
    else rk.comm->reduce_device(dk, nset * nn);
    if (dk != k) rk.result(k, dk, nset * nn, mem);
  });
}

void GtoMgpu::giao_occupied(const double* co, const double* rotation, double* out) {
  const i64 count = 3LL * nao() * by_cols_;
  threads_->run([&](int r) {
    auto& rk = *ranks_[r];
    ArenaScope scope(rk.dev->arena());
    double* local = rk.dev->arena().alloc<double>(count);
    if (rk.nloc) occupied_field(*rk.dev, nao(), by_cols_, rk.nloc, rk.pblk, rk.by, co, rotation, local);
    else rk.dev->zero(local, count * sizeof(double));
    rk.comm->reduce_device(local, count);
    rk.result(out, local, count, Memory::Host);
  });
}

void GtoMgpu::core_giao(const CoreGiao& task) {
  threads_->run([&](int r) {
    const auto& rk = *ranks_[r];
    task.integrate(*rk.dev, rk.orb, rk.rys, r, rk.ngpu);
  });
}

void GtoMgpu::giao_nuclei(const NuclearShielding& task) {
  const int g = ngpu();
  threads_->run([&](int r) {
    auto& rk = *ranks_[r];
    ArenaScope sc(rk.dev->arena());
    auto local = task;
    // Even ranks without nuclei must participate in the factor broadcast.
    if (task.factors) local.factors = rk.factor(task.factors, 4LL * nao() * task.nocc, Memory::Root);
    local.contract(*rk.dev, rk.orb, rk.rys, rk.d_mat, i64(task.natm) * r / g, i64(task.natm) * (r + 1) / g);
  });
}

void GtoMgpu::giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                      double* vk, std::optional<double> hybrid) {
  const int ns = orb_h_.nsph, nau = aux_h_.nsph, g = ngpu();
  const i64 nn = static_cast<i64>(ns) * ns, np = ranks_[0]->nrow, sbc = static_cast<i64>(ns) * nocc;
  LDFT_REQUIRE(nocc > 0 && nocc <= ns, "gto mgpu: invalid occupied column count");
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const char* f32e = std::getenv("LOUPDFT_GIAO_F32");
  const bool f32 = f32e ? std::atoi(f32e) != 0 : kGiaoF32Default;
  const bool reuse_by = by_cols_ == nocc && !right_y_.empty() && std::equal(right_y_.begin(), right_y_.end(), co);
  int max_nraw = 1;
  for (int r = 0; r < g; ++r) max_nraw = std::max(max_nraw, q_last_[r] - q_first_[r]);

  // Reduce one panel per owner simultaneously. All ranks must agree on
  // its width, even if a raw shell partition is empty. Limit the whole
  // staging area to 256 MiB, and use the original one-owner stream if
  // the existing arena cannot hold one column per destination.
  const i64 column = sbc * sizeof(double);
  const int panel = std::min<i64>(max_nraw, std::max<i64>(1, (64LL << 20) / column));
  i64 staging = 256LL << 20;
  for (int r = 0; r < g; ++r) {
    const auto& ar = ranks_[r]->dev->arena();
    const i64 available = ar.capacity() - ar.used();
    const i64 live = column * (1LL + q_last_[r] - q_first_[r] + ranks_[r]->nloc) + nau * sizeof(double);
    staging = std::min(staging, available - live - 4096);
  }
  // On non-direct peer links the transport stages two rank-sized
  // slices outside the arena. Preserve mgpu_arena_gib's one-panel cap.
  const int cap = comms_[0]->backend() == "peer" ? panel / g : panel;
  const int stripe = std::min<i64>(cap, std::max<i64>(0, staging) / (g * column));

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    const int nco = rk.orb.ncart;
    double* dco = ar.alloc<double>(sbc);
    dev.upload(dco, co, sbc * sizeof(double));
    if (d) dev.upload(rk.d_mat, d, nn * sizeof(double));
    else gemm_batched(dev, 'N', 'T', ns, ns, nocc, 2.0, dco, ns, 0, dco, ns, 0, 0.0, rk.d_mat, ns, 0, 1);

    // 1. Global c_fit = W^T (B^T d) = sum_r w_sub_r * (B_r^T d).
    double* cfit = ar.alloc<double>(nau);
    {
      ArenaScope s1(ar);
      double* dp = ar.alloc<double>(np);
      pack_sym_d(dev, rk.d_mat, ns, dp, rk.row_index);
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
            rk.unpack(p0, pb, u);
            gemm(dev, 'N', 'N', rows, nocc, ns, 1.0, u, rows, dco, ns, 0.0, bcb, rows);
          }
          giao_perm_bco(dev, ns, nocc, pb, reuse_by ? rk.by + off : bcb, bt_co + off);
        }
      }
      const int step = stripe ? stripe : panel;
      double* tmp = ar.alloc<double>(sbc * step * (stripe ? g : 1));
      for (int j = 0; j < max_nraw; j += step) {
        const int width = std::min(step, max_nraw - j);
        const i64 count = sbc * width;
        for (int dest = 0; dest < g; ++dest) {
          const int q = q_first_[dest] + j;
          const int cols = std::clamp(q_last_[dest] - q, 0, width);
          if (!stripe && !cols) continue;
          double* dst = stripe ? tmp + dest * count : (r == dest ? bcp_mine + sbc * j : tmp);
          const int k0 = cols ? rk.first_fitted(q) : rk.nloc;
          if (k0 < rk.nloc) {
            gemm(dev, 'N', 'T', static_cast<int>(sbc), cols, rk.nloc - k0, 1.0, bt_co + sbc * k0,
                 static_cast<int>(sbc), rk.w_sub + q + static_cast<i64>(k0) * nau, nau, 0.0, dst,
                 static_cast<int>(sbc));
          }
          const int written = k0 < rk.nloc ? cols : 0;
          const int length = stripe ? width : cols;
          if (written < length) dev.zero(dst + sbc * written, sbc * (length - written) * sizeof(double));
          if (!stripe) rk.comm->reduce_device(dst, sbc * cols, dest);
        }
        if (stripe) {
          rk.comm->reduce_scatter_device(tmp, count);
          if (j < my_nraw)
            dev.copy(bcp_mine + sbc * j, tmp + r * count, sbc * std::min(width, my_nraw - j) * sizeof(double));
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
      const i64 sxc = cart_pairs(nco);
      const double per_c = 8.0 * (3.0 * sxc + 4.0 * nn + 2.5 * sbc) +
                           sizeof(Triple) * static_cast<double>(pairs_.size());
      const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * static_cast<double>(room) / per_c)));
      double* x = rk.dipoles ? nullptr : ar.alloc<double>(3 * sxc * cmax);
      double* fields = ar.alloc<double>(f32 ? (3 * nn * cmax + 1) / 2 : 3 * nn * cmax);
      double* gc = ar.alloc<double>(sbc * cmax);
      double* gt = ar.alloc<double>(sbc * cmax);
      float* cof = f32 ? ar.alloc<float>(sbc) : nullptr;
      float* bpf = f32 ? ar.alloc<float>(sbc * cmax) : nullptr;
      float* vkf = f32 ? ar.alloc<float>(nn) : nullptr;
      if (f32) cast_d2f(dev, sbc, dco, cof);

      std::optional<TripleBlocks> triples;
      Triple* d_tr = nullptr;
      if (!rk.dipoles) {
        int max_sh = 1;
        for (int a0 = s_first_[r]; a0 < s_last_[r];) {
          int a1 = a0, cb = 0;
          while (a1 < s_last_[r] && cb + ncart_of(aux_h_.shells[a1].l) <= cmax) cb += ncart_of(aux_h_.shells[a1++].l);
          a1 = std::max(a1, a0 + 1);
          max_sh = std::max(max_sh, a1 - a0);
          a0 = a1;
        }
        triples.emplace(dev, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip);
        d_tr = ar.alloc<Triple>(static_cast<i64>(triples->np) * max_sh);
      }
      const int nraw = rk.orb.nshell;
      const bool need_zero = giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2;
      int s0 = s_first_[r];
      while (s0 < s_last_[r]) {
        const int c0 = aux_h_.shells[s0].cart;
        int s1 = s0, cb = 0;
        while (s1 < s_last_[r] && cb + ncart_of(aux_h_.shells[s1].l) <= cmax) cb += ncart_of(aux_h_.shells[s1++].l);
        LDFT_REQUIRE(s1 > s0, "gto mgpu: arena too small for one auxiliary shell (GIAO)");
        const i64 sblk = rk.dipoles ? rk.component_stride : sxc * cmax;
        if (rk.dipoles) {
          x = rk.dipoles + (c0 - rk.cart_first) * sxc;
        } else {
          const auto [nt, nsmall] = triples->expand(dev, nraw, s0, s1, d_tr);
          if (need_zero)
            for (int o = 0; o < 3; ++o) dev.zero(x + o * sblk, static_cast<std::size_t>(sxc) * cb * sizeof(double));
          coulomb_3c_r(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt, x, nco, c0,
                       sblk, nsmall, 0.0, triples->compact);
        }
        const int p0 = aux_sph_off_[s0], pb = aux_sph_off_[s1] - p0;
        const double* bblk = bcp_mine + static_cast<i64>(p0 - my_q0) * sbc;
        if (f32) cast_d2f(dev, sbc * pb, bblk, bpf);
        giao_fields(dev, rk.orb, rk.aux, p0, pb, c0, x, sblk, rn, cfit, dvj, fields, f32);
        for (int xx = 0; xx < 3; ++xx) {
          const i64 offset = xx * nn * pb;
          const i64 rows = static_cast<i64>(ns) * pb;
          if (f32) {
            float* gtf = reinterpret_cast<float*>(gt);
            float* gcf = reinterpret_cast<float*>(gc);
            const float* gsf = reinterpret_cast<const float*>(fields) + offset;
            gemm_batched(dev, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0f, gsf, ns, 0, cof, ns, 0, 0.0f, gtf,
                         static_cast<int>(rows), 0, 1);
            giao_neg_perm(dev, ns, nocc, pb, gtf, gcf);
            gemm_batched(dev, 'N', 'T', ns, ns, nocc * pb, 2.0f, gcf, ns, 0, bpf, ns, 0, 0.0f, vkf, ns, 0, 1);
            add_f2d(dev, nn, vkf, dvk + static_cast<i64>(xx) * nn);
          } else {
            gemm(dev, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0, fields + offset, ns, dco, ns, 0.0, gt,
                 static_cast<int>(rows));
            giao_neg_perm(dev, ns, nocc, pb, gt, gc);
            gemm(dev, 'N', 'T', ns, ns, nocc * pb, 2.0, gc, ns, bblk, ns, 1.0, dvk + static_cast<i64>(xx) * nn, ns);
          }
        }
        s0 = s1;
      }
    }

    if (hybrid) {
      giao_potential(dev, ns, *hybrid, dvj, dvk);
      rk.project_right(dvj, 3, dco, nocc, vj);
    } else {
      rk.reduce_antisymmetric(dvj, 3, SkewInput::Projected);
      rk.reduce_antisymmetric(dvk, 3, SkewInput::Raw);
      if (r == 0) {
        dev.download(vj, dvj, 3 * nn * sizeof(double));
        dev.download(vk, dvk, 3 * nn * sizeof(double));
      }
    }
    rk.release_dipoles();
  });
}

// --------------------------------------------------------------------------------------- Distributed XC grid

void GtoMgpu::grid_weights(int natm, const double* atoms, const double* radii, int n,
                           const double* points, const int* owner, double* weights) {
  const int g = ngpu();
  threads_->run([&](int r) {
    const i64 begin = i64(n) * r / g, end = i64(n) * (r + 1) / g;
    becke_weights(*ranks_[r]->dev, natm, atoms, radii, static_cast<int>(end - begin),
                  points + 4 * begin, owner + begin, weights + begin);
  });
}

void GtoMgpu::set_grid(std::span<const double> points, const std::vector<double>& centres, int block,
                       const int* order) {
  grid_npoints_ = static_cast<int>(points.size() / 4);
  std::vector<std::vector<std::pair<int, int>>> chunks;
  partition_points(points, orb_h_, ngpu(), block, true, grid_pt_idx_, &chunks, order);
  const int nao = orb_h_.nsph;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    rk.grid.reset();
    if (!grid_pt_idx_[r].empty()) {
      const auto shard = rank_points(points, grid_pt_idx_[r]);
      rk.grid = std::make_unique<GtoGrid>(*rk.dev, orb_h_.shells, orb_h_.exps, orb_h_.coefs, rk.orb.c2s, nao, centres,
                                          shard, block, &chunks[r]);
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
    // Append E_xc and N to the packed potential for one root reduction.
    double* de = device_en ? rk.d_mat + rk.npair : nullptr;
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
    if (de) {
      rk.reduce_symmetric_output(v, 2);
      if (r == 0) dev.copy(device_en, de, 2 * sizeof(double));
    } else {
      rk.reduce_symmetric_output(rk.d_out);
      rk.result(v, rk.d_out, nn, mem);
      rk.comm->allreduce(en, 2);
      if (r == 0) {
        out_exc = en[0];
        out_nel = en[1];
      }
    }
  });
  return {out_exc, out_nel};
}

void GtoMgpu::vxc_giao(const GtoXc& xc, const double* x, const double* y, int ncol, double* v, bool project) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool same = (x == y);
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dv = dev.arena().alloc<double>(3 * nn);
    double* dx = nullptr;
    if (rk.grid) {
      dx = dev.arena().alloc<double>(static_cast<i64>(ns) * ncol);
      double* dy = same ? dx : dev.arena().alloc<double>(static_cast<i64>(ns) * ncol);
      dev.upload(dx, x, static_cast<i64>(ns) * ncol * sizeof(double));
      if (!same) dev.upload(dy, y, static_cast<i64>(ns) * ncol * sizeof(double));
      rk.grid->vxc_giao(xc, dx, dy, ncol, dv);
    }
    if (project) {
      // The closed-shell XC density factor is sqrt(2) Co.
      rk.project_right(rk.grid ? dv : nullptr, 3, dx, ncol, v, 1.0 / std::sqrt(2.0));
    } else {
      if (!rk.grid) dev.zero(dv, 3 * nn * sizeof(double));
      rk.reduce_antisymmetric(dv, 3, SkewInput::Projected);
      if (r == 0) dev.download(v, dv, 3 * nn * sizeof(double));
    }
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

std::vector<double> GtoMgpu::snk_set_grid(std::span<const double> points, int block) {
  snk_right_cols_ = 0;
  std::vector<std::vector<int>> ridx;
  partition_points(points, orb_h_, ngpu(), block > 0 ? block : 1024, false, ridx);
  const int ns = orb_h_.nsph;
  std::vector<std::vector<double>> overlap(ngpu());
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    rk.snk.reset();
    rk.cosx_points = static_cast<int>(ridx[r].size());
    if (rk.cosx_points) {
      const auto shard = rank_points(points, ridx[r]);
      rk.snk = std::make_unique<GtoSnK>(*rk.dev, orb_h_.shells, orb_h_.exps, orb_h_.coefs, rk.orb.c2s, ns, shard,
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
    if (same || update) rk.reduce_symmetric_output(rk.d_out);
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
