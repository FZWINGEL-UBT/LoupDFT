// Layer 3 (operators): multi-GPU coordination for the native molecular Gaussian engine (gto_mgpu.hpp).
#include "operators/gto_mgpu.hpp"
#include "operators/gto_exchange.cuh"
#include "operators/gto_fit.cuh"
#include "operators/gto_magnetic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <future>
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

constexpr double kUnpackBytes = 1024.0 * 1024.0 * 1024.0;

inline int ncart_of(int l) { return (l + 1) * (l + 2) / 2; }

void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b,
          int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// Cyclic rows of the row-major inverse factor, adjacent in each shard.
void pack_factor(Device& dev, const double* w, int n, int g, int r, i64 count, double* dst) {
  parallel_for(dev, count, [=] __device__(i64 i) {
    dst[i] = w[(i / n * g + r) * n + i % n];
  });
}

void pack_block_into(Device& dev, const double* full, int ns, i64 np, int pb, double* out) {
  const i64 nn = static_cast<i64>(ns) * ns;
  parallel_for(dev, nn * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, n = (i / ns) % ns, p = i / nn;
    if (m < n) return;
    out[p * np + pair_index(m, n, ns)] = full[i];
  });
}

enum class SkewInput { Raw, Projected };

void giao_perm_bco(Device& dev, int ns, int nocc, int pb, const double* bcb, double* dst) {
  const i64 sbc = static_cast<i64>(ns) * nocc, rows = static_cast<i64>(ns) * pb;
  parallel_for(dev, sbc * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, o = (i / ns) % nocc, p = i / sbc;
    dst[i] = bcb[m + p * ns + o * rows];
  });
}

struct ScopedMgpuEmu {
  Device& dev;
  int prev_mode = 0;
  int prev_bits = 0;
  bool active = false;
  explicit ScopedMgpuEmu(Device& d) : dev(d) {
#if LDFT_GEMM_EMULATION
    const char* env = std::getenv("LOUPDFT_NMR_EMU");
    const bool allow = !(env && *env == '0');
    if (allow && dev.fp64_ratio() >= 16) {
      prev_mode = dev.gemm_emulation_mode();
      prev_bits = dev.gemm_emulation_bits();
      if (prev_mode == 0) dev.set_gemm_emulation(1, 53);
      active = true;
    }
#endif
  }
  ~ScopedMgpuEmu() {
#if LDFT_GEMM_EMULATION
    if (active && prev_mode == 0) dev.set_gemm_emulation(prev_mode, prev_bits);
#endif
  }
};

void nmr_mgpu_gemm(Device& dev, bool use_direct, char ta, char tb, int m, int n, int k, double alpha, const double* a,
                   int lda, const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (use_direct || dev.fp64_ratio() < 16) {
    gemm_batched(dev, ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
    return;
  }
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// Skew-fill upper triangle of (ns x ns) panels from strict lower triangle (HIP & CUDA portable).
__global__ void giao_skew_mgpu_k(double* fields, int n, int nblocks) {
  const int b0 = 32 * (blockIdx.x % nblocks), a0 = 32 * (blockIdx.x / nblocks);
  if (a0 < b0) return;
  __shared__ double tile[32][33];
  double* g = fields + static_cast<i64>(blockIdx.y) * n * n;
  const int x = threadIdx.x;
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int a = a0 + x, b = b0 + y;
    if (a < n && a > b) tile[y][x] = g[a + static_cast<i64>(n) * b];
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int a = a0 + y, b = b0 + x;
    if (a < n && a > b) g[b + static_cast<i64>(n) * a] = -tile[x][y];
  }
}

// Assemble spherical GIAO fields G^x_{mu nu, P} = -1/2 [(R_mu - R_nu) x (mu r nu | P)]_x on one GPU rank.
void giao_fields_mgpu(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, int p0, int pb, int c0,
                      const double* cart, i64 component_stride, const double* centres, double* fields,
                      const int* row_index) {
  const int ns = orb.nsph, nc = orb.ncart;
  const int *ao = orb.sph_off, *ar = orb.sph_row;
  const double* av = orb.sph_val;
  const int *off = aux.sph_off + p0, *row = aux.sph_row;
  const double* val = aux.sph_val;
  const i64 nn = static_cast<i64>(ns) * ns, field = nn * pb;
  const i64 np = cart_pairs(nc);
  parallel_for(dev, nn, [=] __device__(i64 i) {
    const int a = static_cast<int>(i % ns), b = static_cast<int>(i / ns), m = 3 * a, n = 3 * b;
    if (a < b) return;
    const int a0 = ao[a], a1 = ao[a + 1], b0 = ao[b], b1 = ao[b + 1];
    const double dx = centres[m] - centres[n], dy = centres[m + 1] - centres[n + 1],
                 dz = centres[m + 2] - centres[n + 2];
    const bool active = (dx != 0 || dy != 0 || dz != 0) && (!row_index || row_index[pair_index(a, b, ns)]);
    for (int p = 0; p < pb; ++p) {
      double gx = 0.0, gy = 0.0, gz = 0.0;
      const int end = active ? off[p + 1] : off[p];
      for (int k = off[p]; k < end; ++k) {
        const double* base = cart + np * (row[k] - c0);
        double rx = 0.0, ry = 0.0, rz = 0.0;
        for (int j = a0; j < a1; ++j) {
          double tx = 0.0, ty = 0.0, tz = 0.0;
          for (int l = b0; l < b1; ++l) {
            const i64 col = ar[l];
            const double* u = base + (ar[j] + col * nc - col * (col + 1) / 2);
            tx += av[l] * u[0];
            ty += av[l] * u[component_stride];
            tz += av[l] * u[2 * component_stride];
          }
          rx += av[j] * tx;
          ry += av[j] * ty;
          rz += av[j] * tz;
        }
        const double w = -0.5 * val[k];
        gx += w * (dy * rz - dz * ry);
        gy += w * (dz * rx - dx * rz);
        gz += w * (dx * ry - dy * rx);
      }
      const i64 q = i + p * nn;
      fields[q] = gx;
      fields[field + q] = gy;
      fields[2 * field + q] = gz;
    }
  });
  const int nt = (ns + 31) / 32;
  giao_skew_mgpu_k<<<dim3(nt * nt, 3 * pb), dim3(32, 8), 0, dev.stream()>>>(fields, ns, nt);
  LDFT_CUDA(gpuGetLastError());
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
void partition_points(std::span<const double> points, const HostBasis& orb, RankThreads& threads, int target_block,
                      bool quadratic_ao, std::vector<std::vector<int>>& out_idx,
                      std::vector<std::vector<std::pair<int, int>>>* chunks = nullptr, const int* order = nullptr) {
  const int ngpu = threads.size(), npoints = static_cast<int>(points.size() / 4);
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
  auto weight = [&](int b, int e) {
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
    return static_cast<double>(e - b) * (quadratic_ao ? a * a : a);
  };
  // Each worker scores a contiguous slice of the spatial order. Keep the
  // original positions for stable ties, independent of which worker finishes first.
  std::vector<WeightedRange> wr(ranges.size());
  threads.run([&](int r) {
    const auto end = ranges.size() * (r + 1) / ngpu;
    for (auto k = ranges.size() * r / ngpu; k < end; ++k) {
      const auto [b, e] = ranges[k];
      wr[k] = {b, e, weight(b, e)};
    }
  });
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
  int w_sub_cap = 0;        // allocated nloc capacity of w_sub
  bool w_lower = false;

  // Uncontracted Cartesian dipoles belong to raw shells, not fitted columns.
  double* dipoles = nullptr;
  int cart_first = 0;
  i64 component_stride = 0;

  void release_dipoles() noexcept {
    if (dipoles) (void)gpuFree(dipoles);
    dipoles = nullptr;
  }

  ExchangeCache32 b32;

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
    b32.release();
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
    unpack_launch(*dev, b + i64(p0) * nrow, nrow, orb.nsph, pb, out, row_index);
  }

  const float* ublock32(int p0, int pb, float* scratch) {
    return b32.block(*dev, orb.nsph, nloc, pblk, p0, scratch, distinct_gpus,
                     [&](float* dst) { unpack(p0, pb, dst); });
  }
};

GtoMgpu::GtoMgpu(std::vector<int> gpus, HostBasis orb, HostBasis aux, double arena_gib, double omega)
    : gpus_(std::move(gpus)), orb_h_(std::move(orb)), aux_h_(std::move(aux)), omega_(omega), naux_eff_(aux_h_.nsph) {
  const int g = static_cast<int>(gpus_.size());
  LDFT_REQUIRE(g >= 2, "GtoMgpu requires at least 2 GPUs");
  LDFT_REQUIRE(aux_h_.nsph >= 1, "gto mgpu: empty auxiliary basis");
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
    accepted = auxiliary_metric(*rk.dev, rk.orb, rk.aux, rk.rys, omega_, out, w, lindep);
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

std::vector<int> GtoMgpu::prepare_fit_rows() {
  if (pairs_.empty()) pairs_ = screened_pairs(orb_h_, aux_h_);
  return fit_rows(orb_h_, pairs_, ranks_[0]->orb.ncart, std::max(1, naux_eff_ / ngpu()));
}

bool GtoMgpu::build_cholesky(double* out, double lindep, int* prepared, const CoreGiao* core) {
  const int n = aux_h_.nsph, g = ngpu();
  naux_eff_ = n;
  auto& root = *ranks_[0];
  Device& dev = *root.dev;
  LDFT_REQUIRE(!root.w_sub, "gto mgpu: Cholesky build requires a fresh fit");
  root.nloc = root.local_count(n);
  if (root.nloc > 0 && root.nloc > root.w_sub_cap) {
    root.w_sub = dev.arena().alloc<double>(i64(n) * root.nloc);
    root.w_sub_cap = root.nloc;
  }
  // Neither metric nor core integrals read the orbital pair list. Hide
  // screening and row ordering under those calls, not under a rank barrier.
  // The local future joins before any fallback or exception leaves the fit.
  std::future<std::vector<int>> rows;
  if (orb_h_.shells.size() >= 128)
    rows = std::async(std::launch::async | std::launch::deferred, [this] { return prepare_fit_rows(); });
  {
    ArenaScope scope(dev.arena());
    double* w = dev.arena().alloc<double>(i64(n) * n);
    // The metric needs only the root. Give the other devices disjoint
    // core rows; even a rejected factorization leaves all eight matrices valid.
    bool accepted = false;
    threads_->run([&](int r) {
      auto& rk = *ranks_[r];
      rk.nloc = rk.local_count(n);
      if (!r) {
        accepted = auxiliary_metric(dev, root.orb, root.aux, root.rys, omega_, out, nullptr, lindep, w);
      } else {
        if (rk.nloc > 0 && rk.nloc > rk.w_sub_cap) {
          rk.w_sub = rk.dev->arena().alloc<double>(i64(n) * rk.nloc);
          rk.w_sub_cap = rk.nloc;
        }
        if (core) core->integrate(*rk.dev, rk.orb, rk.rys, r - 1, g - 1);
      }
    });
    if (!accepted) return false;

    // A vendor communicator can move W without enabling peer mappings
    // for the process. A raw peer copy can otherwise stage through host
    // memory even on NVLink. All ranks have the same arena and basis;
    // rank zero already fits W beside the largest permanent shard.
    if (root.comm->vendor_ready()) {
      threads_->run([&](int r) {
        auto& rk = *ranks_[r];
        ArenaScope tmp(rk.dev->arena());
        double* src = r ? rk.dev->arena().alloc<double>(i64(n) * n) : w;
        rk.comm->broadcast_device(src, i64(n) * n);
        if (rk.nloc > 0) pack_factor(*rk.dev, src, n, g, r, i64(n) * rk.nloc, rk.w_sub);
      });
    } else {
      // Don't wait for cold communicator startup. The root stream
      // owns the staging panel until every peer copy completes.
      double* stage = nullptr;
      for (int r = 0; r < g; ++r) {
        auto& rk = *ranks_[r];
        if (!rk.nloc) continue;
        const i64 count = i64(n) * rk.nloc;
        const bool local = rk.dev->id() == dev.id();
        if (!local && !stage) stage = dev.arena().alloc<double>(count);
        pack_factor(dev, w, n, g, r, count, local ? rk.w_sub : stage);
        if (!local)
          LDFT_CUDA(gpuMemcpyPeerAsync(rk.w_sub, rk.dev->id(), stage, dev.id(), count * sizeof(double), dev.stream()));
      }
      dev.sync();
    }
  }
  if (prepared) *prepared = (omega_ == 0.0) ? reserve_dipoles() : 0;
  build_fit(nullptr, rows.valid() ? rows.get() : prepare_fit_rows(), n);
  return true;
}

void GtoMgpu::build(const double* w) { build(w, aux_h_.nsph); }

void GtoMgpu::build(const double* w, int naux_eff) { build_fit(w, prepare_fit_rows(), naux_eff); }

void GtoMgpu::build_fit(const double* w, const std::vector<int>& rows, int naux_eff) {
  const int nau = aux_h_.nsph, ns = orb_h_.nsph;
  LDFT_REQUIRE(naux_eff >= 0 && naux_eff <= nau, "gto mgpu: invalid naux_eff " << naux_eff);
  naux_eff_ = naux_eff;
  const i64 nn = static_cast<i64>(ns) * ns, np = npair();
  bool w_lower = (naux_eff == nau);
  for (int i = 0; w && w_lower && i < nau; ++i)
    for (int j = i + 1; j < nau; ++j)
      if (w[static_cast<i64>(i) * nau + j] != 0.0) {
        w_lower = false;
        break;
      }

  by_cols_ = 0;
  right_y_.clear();
  if (naux_eff == 0) {
    threads_->run([&](int r) {
      auto& rk = *ranks_[r];
      rk.nloc = 0;
      rk.w_lower = false;
      rk.by_cols = 0;
      rk.b32.release();
    });
    return;
  }
  // Common cmax across all ranks so raw integral rounds stay in lockstep.
  const int g = ngpu(), nco = ranks_[0]->orb.ncart;
  const i64 nr = rows.empty() ? np : static_cast<i64>(rows.size());
  std::vector<std::size_t> rooms(g, 0);
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    auto& ar = rk.dev->arena();
    const int new_nloc = rk.local_count(naux_eff_);
    LDFT_REQUIRE(!rk.b || rk.nloc == new_nloc, "gto mgpu: rebuild with changed naux_eff is unsupported");
    rk.nloc = new_nloc;
    rk.w_lower = w_lower;
    rk.by_cols = 0;
    rk.b32.release();
    const char* ub_env = std::getenv("LOUPDFT_GTO_UNPACK_MB");
    const double ubytes = ub_env ? std::atof(ub_env) * 1024.0 * 1024.0 : kUnpackBytes;
    if (!rk.b)
      rk.pblk = rk.nloc > 0 ? static_cast<int>(std::clamp(ubytes / (8.0 * nn), 1.0, double(std::min(rk.nloc, 65535))))
                            : 1;
    if (!rk.b && rk.nloc > 0) {
      rk.nrow = static_cast<int>(nr);
      rk.b = ar.alloc<double>(nr * rk.nloc);
      if (!rows.empty()) rk.row_index = ar.alloc_zero<int>(np);
    }
    if (rk.nloc > rk.w_sub_cap) {
      rk.w_sub = ar.alloc<double>(static_cast<i64>(nau) * rk.nloc);
      rk.w_sub_cap = rk.nloc;
    }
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
    i64 offset = 0, padding = 0, shift = 0;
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

  // The final gather has no next integral slab to hide it. If the short
  // last round fits in the Cartesian buffer, gather there while applying
  // the preceding packed panel. Decide for the whole team, including any
  // idle sources. Both rounds must be gathers (no nested broadcasts).
  const i64 slab = sxc * max_cb;
  bool overlap_tail = vendor_gather && nrounds >= 2 && !segments.back().empty() && !segments[nrounds - 2].empty();
  if (overlap_tail) {
    for (auto& blocks : sched) {
      if (blocks.size() < nrounds) continue;
      RawBlock& blk = blocks.back();
      const i64 used = sxc * blk.cb, length = nr * blk.qb;
      // Pack past the last live input. The subsequent copy back to the
      // gather slot must be disjoint; its padding is written last.
      if (blk.offset < used) blk.shift = std::max(used - blk.offset, length);
      if (blk.offset + length + std::max(blk.shift, blk.padding) > slab) overlap_tail = false;
    }
  }

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    const int* active = upload_fit_rows(dev, ns, rows, rk.row_index);
    double* cartesian = ar.alloc<double>(slab);
    double* packed = ar.alloc<double>(packed_count);
    TripleBlocks triples(dev, orb_h_, aux_h_, pairs_, rk.dipoles ? kSmallLR : kSmallL, false);
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_shells);
    const auto cache = omega_ == 0.0 ? triples.products(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs) : ProductCache{};
    const bool need_zero = !active && pairs_.size() < static_cast<std::size_t>(rk.orb.nshell) * (rk.orb.nshell + 1) / 2;

    auto evaluate = [&](std::size_t round) {
      if (round >= sched[r].size()) return;
      const RawBlock& blk = sched[r][round];
      const auto [nt, nsmall] = triples.expand(dev, rk.orb.nshell, blk.s0, blk.s1, d_tr);
      if (need_zero) dev.zero(cartesian, static_cast<std::size_t>(sxc) * blk.cb * sizeof(double));
      if (rk.dipoles) {
        const i64 stride = rk.component_stride, np_cart = cart_pairs(nco);
        double* x = rk.dipoles + (blk.c0 - rk.cart_first) * np_cart;
        if (need_zero)
          for (int d = 0; d < 3; ++d) dev.zero(x + d * stride, np_cart * blk.cb * sizeof(double));
        coulomb_3c_r(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt, x, nco, blk.c0,
                     stride, nsmall, omega_, triples.compact, cartesian, cache);
        return;
      }
      // pack_3c reads only lower shell pairs; do not scatter their transposes.
      coulomb_3c(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt,
                   cartesian - blk.c0 * sxc, 1, nco, sxc, false, nsmall, omega_, triples.compact, cache);
    };
    auto pack = [&](std::size_t round, double* buffer) {
      if (round >= sched[r].size()) return;
      const RawBlock& blk = sched[r][round];
      double* dest = buffer + blk.offset;
      const i64 shift = buffer == cartesian ? blk.shift : 0;
      pack_3c(dev, rk.orb, rk.aux, blk.q0, blk.qb, blk.c0, cartesian, dest + shift, active, nr);
      if (shift) dev.copy(dest, dest + shift, nr * blk.qb * sizeof(double));
      if (blk.padding) dev.zero(dest + nr * blk.qb, blk.padding * sizeof(double));
    };
    auto apply = [&](std::size_t round, double* buffer) {
      const bool gather = !segments[round].empty();
      for (int src = 0; src < g; ++src) {
        if (round >= sched[src].size()) continue;
        const RawBlock& blk = sched[src][round];
        double* ptr = buffer + (gather ? blk.offset : (r == src ? 0 : slot));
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
    };
    for (std::size_t round = 0; round < nrounds; ++round) {
      if (!round || segments[round - 1].empty()) evaluate(round);
      pack(round, packed);
      if (!segments[round].empty()) {
        // Once packed, reuse the Cartesian slab and triple list immediately.
        if (round + 1 < nrounds)
          rk.comm->allgather_device(packed, segments[round], [&] { evaluate(round + 1); });
        else
          rk.comm->allgather_device(packed, segments[round]);
      }
      if (overlap_tail && round + 2 == nrounds) {
        pack(round + 1, cartesian);
        rk.comm->allgather_device(cartesian, segments.back(), [&] { apply(round, packed); });
        apply(round + 1, cartesian);
        break;
      }
      apply(round, packed);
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
                      double* vk, std::optional<double> hybrid, const double* c_ext_far) {
  const int ns = orb_h_.nsph, nau = aux_h_.nsph, g = ngpu();
  const i64 nn = static_cast<i64>(ns) * ns, np = ranks_[0]->nrow;
  const bool do_j = (vj != nullptr);
  // Projected fields need K internally but return only the combined result in vj.
  const bool do_k = (vk || hybrid.has_value()) && co && nocc > 0;
  LDFT_REQUIRE(!hybrid || (do_j && do_k), "gto mgpu: projected GIAO field requires occupied orbitals and an output");
  if (!do_j && !do_k) return;
  if (do_k) LDFT_REQUIRE(nocc > 0 && nocc <= ns, "gto mgpu: invalid occupied column count");
  if (naux_eff_ == 0 && !c_ext_far) {
    if (do_j) std::fill_n(vj, hybrid ? 3LL * ns * nocc : 3LL * nn, 0.0);
    if (do_k && !hybrid) std::fill_n(vk, 3LL * nn, 0.0);
    return;
  }
  const i64 sbc = do_k ? static_cast<i64>(ns) * nocc : 0;
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const bool reuse_by =
      do_k && by_cols_ == nocc && !right_y_.empty() && std::equal(right_y_.begin(), right_y_.end(), co);
  int max_nraw = 1;
  for (int r = 0; r < g; ++r) max_nraw = std::max(max_nraw, q_last_[r] - q_first_[r]);

  int panel = 1, stripe = 0;
  bool pipeline = false;
  if (do_k) {
    // Reduce one panel per owner simultaneously. All ranks must agree on
    // its width, even if a raw shell partition is empty. Limit one set
    // of panels to 256 MiB, and use the original one-owner stream if
    // the existing arena cannot hold one column per destination.
    const i64 column = sbc * sizeof(double);
    panel = std::min<i64>(max_nraw, std::max<i64>(1, (64LL << 20) / column));
    constexpr i64 kStripeBytes = 256LL << 20;
    i64 headroom = 2 * kStripeBytes, unpack = headroom;
    for (int r = 0; r < g; ++r) {
      const auto& rk = *ranks_[r];
      const auto& ar = rk.dev->arena();
      const i64 available = ar.capacity() - ar.used();
      const i64 live = column * (1LL + q_last_[r] - q_first_[r] + rk.nloc) + nau * sizeof(double);
      headroom = std::min(headroom, available - live - 4096);
      unpack = std::min<i64>(unpack, rk.nloc ? 8 * (nn + sbc) * rk.pblk : 0);
    }
    // On non-direct peer links the transport stages two rank-sized
    // slices outside the arena. Preserve mgpu_arena_gib's one-panel cap.
    const bool peer = comms_[0]->backend() == "peer";
    const int cap = peer ? panel / g : panel;
    const i64 staging = std::clamp<i64>(headroom, 0, kStripeBytes);
    stripe = std::min<i64>(cap, staging / (g * column));
    pipeline = !peer && stripe && stripe < max_nraw && 2 * column * stripe * g <= std::min(headroom, unpack);
  }

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    const int nco = rk.orb.ncart;
    double* dco = do_k ? ar.alloc<double>(sbc) : nullptr;
    if (do_k) dev.upload(dco, co, sbc * sizeof(double));

    // 1. Global c_fit = W^T (B^T d) - c_ext_far (raw spherical aux basis).
    double* cfit = do_j ? ar.alloc<double>(nau) : nullptr;
    if (do_j) {
      if (naux_eff_ > 0 && (d || do_k)) {
        if (d) dev.upload(rk.d_mat, d, nn * sizeof(double));
        else gemm_batched(dev, 'N', 'T', ns, ns, nocc, 2.0, dco, ns, 0, dco, ns, 0, 0.0, rk.d_mat, ns, 0, 1);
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
      } else {
        dev.zero(cfit, nau * sizeof(double));
      }
      if (c_ext_far) {
        ArenaScope s1e(ar);
        double* dce = ar.alloc<double>(nau);
        dev.upload(dce, c_ext_far, static_cast<std::size_t>(nau) * sizeof(double));
        double* cf = cfit;
        const double* ce = dce;
        parallel_for(dev, nau, [=] __device__(i64 i) { cf[i] -= ce[i]; });
      }
    }

    // 2. Local BC' slice for this rank's raw auxiliary shells [q_first_[r], q_last_[r]) (1/G VRAM!).
    const int my_q0 = q_first_[r], my_nraw = q_last_[r] - my_q0;
    double* bcp_mine = (do_k && my_nraw > 0) ? ar.alloc<double>(sbc * my_nraw) : nullptr;
    if (do_k) {
      if (naux_eff_ == 0) {
        if (bcp_mine) dev.zero(bcp_mine, sbc * my_nraw * sizeof(double));
      } else {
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
        const i64 elements = sbc * step * (stripe ? g : 1);
        double* tmp = ar.alloc<double>(elements * (pipeline ? 2 : 1));
        double* next = pipeline ? tmp + elements : nullptr;
        auto project = [&](int j, double* buffer) {
          const int width = std::min(step, max_nraw - j);
          const i64 count = sbc * width;
          for (int dest = 0; dest < g; ++dest) {
            const int q = q_first_[dest] + j;
            const int cols = std::clamp(q_last_[dest] - q, 0, width);
            if (!stripe && !cols) continue;
            double* dst = stripe ? buffer + dest * count : (r == dest ? bcp_mine + sbc * j : buffer);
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
        };
        if (pipeline) project(0, tmp);
        for (int j = 0; j < max_nraw; j += step) {
          if (!pipeline) project(j, tmp);
          if (!stripe) continue;
          const int width = std::min(step, max_nraw - j);
          const i64 count = sbc * width;
          if (pipeline && j + step < max_nraw)
            rk.comm->reduce_scatter_device(tmp, count, [&] { project(j + step, next); });
          else
            rk.comm->reduce_scatter_device(tmp, count);
          if (j < my_nraw)
            dev.copy(bcp_mine + sbc * j, tmp + r * count, sbc * std::min(width, my_nraw - j) * sizeof(double));
          if (pipeline) std::swap(tmp, next);
        }
      }
    }

    // 3. 3-centre GIAO Rys integrals & contractions on this rank's 1/G auxiliary shells [s_first_[r], s_last_[r]).
    double* dvj = do_j ? ar.alloc_zero<double>(3 * nn) : nullptr;
    double* dvk = do_k ? ar.alloc_zero<double>(3 * nn) : nullptr;
    if (s_first_[r] < s_last_[r]) {
      ArenaScope s3(ar);
      double* rn = ar.alloc<double>(3LL * ns);
      dev.upload(rn, centres.data(), 3LL * ns * sizeof(double));
      const std::size_t room = ar.capacity() - ar.used();
      const i64 sxc = cart_pairs(nco);
      const double per_c = 8.0 * (3.0 * sxc + (do_k ? 4.0 * nn : 0.0) + 2.5 * sbc) +
                           sizeof(Triple) * static_cast<double>(pairs_.size());
      const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * static_cast<double>(room) / per_c)));
      double* x = rk.dipoles ? nullptr : ar.alloc<double>(3 * sxc * cmax);
      GiaoPanel panel_g(dev, rk.orb, rk.aux, cmax, do_k ? dco : nullptr, do_k ? nocc : 0, rn, do_j ? cfit : nullptr,
                        rk.row_index);

      std::optional<TripleBlocks> triples;
      Triple* d_tr = nullptr;
      ProductCache cache;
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
        cache = omega_ == 0.0 ? triples->products(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs) : ProductCache{};
      }
      const int nraw = rk.orb.nshell;
      const bool need_zero = !rk.row_index &&
                             (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2);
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
                       sblk, nsmall, omega_, triples->compact, nullptr, cache);
        }
        const int p0 = aux_sph_off_[s0], pb = aux_sph_off_[s1] - p0;
        const double* bblk = do_k ? (bcp_mine + static_cast<i64>(p0 - my_q0) * sbc) : nullptr;
        panel_g.add(p0, pb, c0, x, sblk, bblk, dvj, dvk);
        s0 = s1;
      }
    }

    if (hybrid) {
      giao_potential(dev, ns, *hybrid, dvj, dvk);
      rk.project_right(dvj, 3, dco, nocc, vj);
    } else {
      if (do_j) {
        rk.reduce_antisymmetric(dvj, 3, SkewInput::Projected);
        if (r == 0) dev.download(vj, dvj, 3 * nn * sizeof(double));
      }
      if (do_k) {
        rk.reduce_antisymmetric(dvk, 3, SkewInput::Raw);
        if (r == 0) dev.download(vk, dvk, 3 * nn * sizeof(double));
      }
    }
    rk.release_dipoles();
  });
}

// --------------------------------------------------------------------------------------- Distributed MO / NMR DF ops

void GtoMgpu::mo_ov_tensor(const double* cl, int nL, const double* cr, int nR, double* out) {
  const int ns = orb_h_.nsph, neff = naux_eff_, g = ngpu();
  if (nL <= 0 || nR <= 0 || neff == 0) return;
  const i64 nlr = static_cast<i64>(nL) * nR;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    if (rk.nloc <= 0) return;
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dcl = ar.alloc<double>(static_cast<i64>(ns) * nL);
    double* dcr = ar.alloc<double>(static_cast<i64>(ns) * nR);
    dev.upload(dcl, cl, static_cast<std::size_t>(ns) * nL * sizeof(double));
    dev.upload(dcr, cr, static_cast<std::size_t>(ns) * nR * sizeof(double));
    double* d_loc = ar.alloc<double>(static_cast<i64>(rk.nloc) * nlr);

    const i64 ub = static_cast<i64>(ns) * rk.pblk;
    double* u = ar.alloc<double>(ub * ns);
    const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
    const i64 per_l = static_cast<i64>(ns + nR) * rk.pblk;
    const int cc = static_cast<int>(std::min<i64>(nL, std::max<i64>(1, room / (2 * std::max<i64>(1, per_l)))));
    double* bx = ar.alloc<double>(ub * cc);
    double* z = ar.alloc<double>(static_cast<i64>(nR) * rk.pblk * cc);

    for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
      const int pb = std::min(rk.pblk, rk.nloc - p0);
      const int rows = ns * pb;
      rk.unpack(p0, pb, u);
      for (int i0 = 0; i0 < nL; i0 += cc) {
        const int nc = std::min(cc, nL - i0);
        gemm(dev, 'N', 'N', rows, nc, ns, 1.0, u, rows, dcl + static_cast<i64>(i0) * ns, ns, 0.0, bx, rows);
        gemm(dev, 'T', 'N', nR, pb * nc, ns, 1.0, dcr, ns, bx, ns, 0.0, z, nR);
        const i64 tot = static_cast<i64>(nR) * pb * nc;
        const int nloc_r = rk.nloc;
        const double* zp = z;
        double* dst = d_loc;
        parallel_for(dev, tot, [=] __device__(i64 idx) {
          const i64 a = idx % nR;
          const i64 q = idx / nR;
          const i64 p = q % pb;
          const i64 i = q / pb;
          dst[(p0 + p) + static_cast<i64>(nloc_r) * (a + static_cast<i64>(nR) * (i0 + i))] = zp[idx];
        });
      }
    }
    std::vector<double> h_loc(static_cast<std::size_t>(rk.nloc) * nlr);
    dev.download(h_loc.data(), d_loc, h_loc.size() * sizeof(double));
    // Scatter disjoint cyclic columns P = r + j * g directly into caller's host buffer out (zero lock!)
    for (i64 lr = 0; lr < nlr; ++lr) {
      const double* src = h_loc.data() + lr * rk.nloc;
      double* dst = out + lr * neff;
      for (int j = 0; j < rk.nloc; ++j) dst[r + j * g] = src[j];
    }
  });
}

namespace {

template <typename T>
void scatter_mo_tile_to_root(Device& dev, int nR, int pb, int nc, int p0, int g, int neff, int i_base,
                             const double* zp, T* d_out) {
  const i64 tot = static_cast<i64>(nR) * pb * nc;
  const i64 nR64 = nR, neff64 = neff, g64 = g, p064 = p0, ib64 = i_base;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 a = idx % nR64;
    const i64 q = idx / nR64;
    const i64 p = q % pb;
    const i64 i = q / pb;
    d_out[(p064 + p) * g64 + neff64 * (a + nR64 * (ib64 + i))] = static_cast<T>(zp[idx]);
  });
}

template <typename T>
void scatter_mo_tile_to_loc(Device& dev, int nR, int pb, int nc, int p0, int nloc_r, int i_off, const double* zp,
                            T* d_loc) {
  const i64 tot = static_cast<i64>(nR) * pb * nc;
  const i64 nR64 = nR, nloc64 = nloc_r, p064 = p0, io64 = i_off;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 a = idx % nR64;
    const i64 q = idx / nR64;
    const i64 p = q % pb;
    const i64 i = q / pb;
    d_loc[(p064 + p) + nloc64 * (a + nR64 * (io64 + i))] = static_cast<T>(zp[idx]);
  });
}

template <typename T>
void unscatter_peer_mo_chunk(Device& dev, int src_rank, int g, int neff, int nloc_s, i64 nc_lr, i64 lr_off,
                             const T* d_stage, T* d_out) {
  const i64 tot = static_cast<i64>(nloc_s) * nc_lr;
  const i64 nloc64 = nloc_s, neff64 = neff, g64 = g, src64 = src_rank;
  parallel_for(dev, tot, [=] __device__(i64 idx) {
    const i64 j = idx % nloc64;
    const i64 c = idx / nloc64;
    d_out[(src64 + j * g64) + neff64 * (lr_off + c)] = d_stage[idx];
  });
}

// Device-resident distributed MO (P|L R) builder directly into root GPU buffer d_out (double or float).
// Broadcasts d_cl / d_cr on-device, casts each rank's shard to T on-device (eliminating host round-trip
// and single-threaded CPU FP64->FP32 casting), and gathers peer shards via gpuMemcpyPeerAsync into a
// bounded staging buffer on root before cyclic scatter into d_out.
template <typename T>
void mo_ov_tensor_dev_impl(int ns, int neff, int g, RankThreads& threads,
                           const std::vector<std::unique_ptr<GtoMgpuRank>>& ranks, const double* d_cl, int nL,
                           const double* d_cr, int nR, T* d_out) {
  if (nL <= 0 || nR <= 0 || neff <= 0) return;

  std::vector<T*> peer_ptrs(g, nullptr);
  std::vector<int> peer_nloc(g, 0);
  std::vector<int> peer_gpu(g, 0);

  threads.run([&](int r) {
    GtoMgpuRank& rk = *ranks[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);

    peer_nloc[r] = rk.nloc;
    peer_gpu[r] = dev.id();

    // Broadcast MO factors directly on-device from root GPU to all ranks.
    const double* dcl = rk.factor(d_cl, static_cast<i64>(ns) * nL, GtoMgpu::Memory::Root);
    const double* dcr = rk.factor(d_cr, static_cast<i64>(ns) * nR, GtoMgpu::Memory::Root);

    // Choose a common outer L-chunk bi_comm across ranks so every remote GPU's d_loc fits in its arena.
    i64 my_bi = nL;
    if (r > 0 && rk.nloc > 0) {
      const std::size_t u_bytes = static_cast<std::size_t>(ns) * rk.pblk * ns * sizeof(double);
      const std::size_t min_bz =
          static_cast<std::size_t>(ns + nR) * rk.pblk * std::min(nL, 16) * sizeof(double) + (4ULL << 20);
      const std::size_t avail_r = ar.capacity() - ar.used();
      const std::size_t work_res = u_bytes + min_bz;
      const std::size_t loc_budget =
          (avail_r > work_res + (1ULL << 20)) ? (avail_r - work_res)
                                              : (avail_r > u_bytes ? (avail_r - u_bytes) / 2 : 0);
      const std::size_t per_i_loc = static_cast<std::size_t>(rk.nloc) * nR * sizeof(T);
      my_bi = static_cast<i64>(
          std::min<std::size_t>(nL, std::max<std::size_t>(1, loc_budget / std::max<std::size_t>(1, per_i_loc))));
    }
    const int bi_comm = static_cast<int>(rk.comm->allreduce(my_bi, Comm::Op::Min));

    // Allocate persistent per-round local T shard only on remote ranks (rank 0 scatters directly into d_out!).
    T* d_loc = nullptr;
    if (r > 0 && rk.nloc > 0) {
      d_loc = ar.alloc<T>(static_cast<i64>(rk.nloc) * bi_comm * nR);
    }
    peer_ptrs[r] = d_loc;

    for (int i_blk = 0; i_blk < nL; i_blk += bi_comm) {
      const int bi = std::min(bi_comm, nL - i_blk);
      const i64 nlr_blk = static_cast<i64>(bi) * nR;

      // Phase 1: Every rank computes its cyclic P-shard in FP64 and casts to T on-device.
      if (rk.nloc > 0) {
        ArenaScope sc_comp(ar);
        const i64 ub = static_cast<i64>(ns) * rk.pblk;
        double* u = ar.alloc<double>(ub * ns);
        const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
        const i64 per_l = static_cast<i64>(ns + nR) * rk.pblk;
        const int cc = static_cast<int>(std::min<i64>(bi, std::max<i64>(1, room / (2 * std::max<i64>(1, per_l)))));
        double* bx = ar.alloc<double>(ub * cc);
        double* z = ar.alloc<double>(static_cast<i64>(nR) * rk.pblk * cc);

        for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
          const int pb = std::min(rk.pblk, rk.nloc - p0);
          const int rows = ns * pb;
          rk.unpack(p0, pb, u);
          for (int i0 = 0; i0 < bi; i0 += cc) {
            const int nc = std::min(cc, bi - i0);
            gemm(dev, 'N', 'N', rows, nc, ns, 1.0, u, rows, dcl + static_cast<i64>(i_blk + i0) * ns, ns, 0.0, bx, rows);
            gemm(dev, 'T', 'N', nR, pb * nc, ns, 1.0, dcr, ns, bx, ns, 0.0, z, nR);
            if (r == 0) {
              scatter_mo_tile_to_root(dev, nR, pb, nc, p0, g, neff, i_blk + i0, z, d_out);
            } else {
              scatter_mo_tile_to_loc(dev, nR, pb, nc, p0, rk.nloc, i0, z, d_loc);
            }
          }
        }
      }

      // Phase 2: Synchronize all ranks before root pulls peer shards via gpuMemcpyPeerAsync.
      dev.sync();
      rk.comm->barrier();

      if (r == 0) {
        int max_rem_nloc = 0;
        for (int src = 1; src < g; ++src) max_rem_nloc = std::max(max_rem_nloc, peer_nloc[src]);
        if (max_rem_nloc > 0) {
          ArenaScope sc_gather(ar);
          const std::size_t free_root = ar.capacity() - ar.used();
          const std::size_t stage_cap = std::min<std::size_t>(free_root / 2, 64ULL << 20);
          const std::size_t col_bytes = static_cast<std::size_t>(max_rem_nloc) * sizeof(T);
          const i64 lr_chunk = static_cast<i64>(
              std::min<std::size_t>(static_cast<std::size_t>(nlr_blk),
                                    std::max<std::size_t>(1, stage_cap / std::max<std::size_t>(1, col_bytes))));
          T* d_stage = ar.alloc<T>(static_cast<i64>(max_rem_nloc) * lr_chunk);
          const int root_gpu = peer_gpu[0];
          for (int src = 1; src < g; ++src) {
            const int nloc_s = peer_nloc[src];
            if (nloc_s <= 0) continue;
            const T* src_ptr = peer_ptrs[src];
            const int src_gpu = peer_gpu[src];
            for (i64 lr0 = 0; lr0 < nlr_blk; lr0 += lr_chunk) {
              const i64 nc_lr = std::min(lr_chunk, nlr_blk - lr0);
              const std::size_t bytes = static_cast<std::size_t>(nloc_s) * nc_lr * sizeof(T);
              if (src_gpu == root_gpu) {
                LDFT_CUDA(gpuMemcpyAsync(d_stage, src_ptr + lr0 * nloc_s, bytes, gpuMemcpyDeviceToDevice,
                                         dev.stream()));
              } else {
                LDFT_CUDA(gpuMemcpyPeerAsync(d_stage, root_gpu, src_ptr + lr0 * nloc_s, src_gpu, bytes, dev.stream()));
              }
              unscatter_peer_mo_chunk(dev, src, g, neff, nloc_s, nc_lr, static_cast<i64>(i_blk) * nR + lr0, d_stage,
                                      d_out);
            }
          }
          dev.sync();
        }
      }

      // Hold peer_ptrs[1..g-1] alive until root completes all peer copies for this i_blk!
      rk.comm->barrier();
    }
  });
}

}  // namespace

void GtoMgpu::mo_ov_tensor_dev(const double* d_cl, int nL, const double* d_cr, int nR, double* d_out) {
  mo_ov_tensor_dev_impl<double>(orb_h_.nsph, naux_eff_, ngpu(), *threads_, ranks_, d_cl, nL, d_cr, nR, d_out);
}

void GtoMgpu::mo_ov_tensor_dev_f32(const double* d_cl, int nL, const double* d_cr, int nR, float* d_out) {
  mo_ov_tensor_dev_impl<float>(orb_h_.nsph, naux_eff_, ngpu(), *threads_, ranks_, d_cl, nL, d_cr, nR, d_out);
}

void GtoMgpu::giao_mo_tensor(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                             double* g_out) {
  const int ns = orb_h_.nsph, nau = aux_h_.nsph, neff = naux_eff_, g = ngpu();
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 nlr = static_cast<i64>(nL) * nR;
  const i64 out_x = static_cast<i64>(neff) * nlr;
  if (out_x > 0) std::fill_n(g_out, 3 * out_x, 0.0);
  if (nL <= 0 || nR <= 0 || neff == 0) return;

  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const int nco = ranks_[0]->orb.ncart;
  const i64 sxc = cart_pairs(nco);

  // Choose common cmax across ranks so raw GIAO rounds stay in lockstep for broadcast_device!
  std::size_t min_room = std::numeric_limits<std::size_t>::max();
  for (int r = 0; r < g; ++r) {
    const auto& rk = *ranks_[r];
    const auto& ar = rk.dev->arena();
    const std::size_t live = (static_cast<std::size_t>(3 * rk.nloc) * nlr + static_cast<std::size_t>(ns) * (nL + nR + 3)) *
                             sizeof(double);
    const std::size_t avail = ar.capacity() - ar.used();
    LDFT_REQUIRE(avail > live + (8ULL << 20), "gto mgpu: arena too small for giao_mo_tensor");
    min_room = std::min(min_room, avail - live);
  }
  const double per_c = 8.0 * (3.0 * sxc + 3.0 * nn + static_cast<double>(nL) * ns + 5.0 * static_cast<double>(nlr)) +
                       sizeof(Triple) * static_cast<double>(pairs_.size());
  const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * static_cast<double>(min_room) / per_c)));

  struct RawBlock {
    int s0, s1, c0, cb, q0, qb;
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
      LDFT_REQUIRE(s1 > s0, "gto mgpu: arena too small for one auxiliary shell (giao_mo_tensor)");
      const int q0 = aux_sph_off_[s0], qb = aux_sph_off_[s1] - q0;
      sched[r].push_back({s0, s1, c0, cb, q0, qb});
      max_cb = std::max(max_cb, cb);
      max_qb = std::max(max_qb, qb);
      max_shells = std::max(max_shells, s1 - s0);
      s0 = s1;
    }
    nrounds = std::max(nrounds, sched[r].size());
  }

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    ScopedMgpuEmu emu(dev);
    const bool use_direct = emu.active;

    double* dcl = ar.alloc<double>(static_cast<i64>(ns) * nL);
    double* dcr = ar.alloc<double>(static_cast<i64>(ns) * nR);
    double* rn = ar.alloc<double>(3LL * ns);
    dev.upload(dcl, cl, static_cast<std::size_t>(ns) * nL * sizeof(double));
    dev.upload(dcr, cr, static_cast<std::size_t>(ns) * nR * sizeof(double));
    dev.upload(rn, centres.data(), 3LL * ns * sizeof(double));

    const i64 loc_x = static_cast<i64>(rk.nloc) * nlr;
    double* d_gloc = rk.nloc > 0 ? ar.alloc_zero<double>(3 * loc_x) : nullptr;
    double* x = ar.alloc<double>(3 * sxc * max_cb);
    double* fields = ar.alloc<double>(3 * nn * max_qb);
    double* t1 = ar.alloc<double>(static_cast<i64>(nL) * ns * max_qb);
    double* t2 = ar.alloc<double>(nlr * max_qb);
    double* t2p_mine = ar.alloc<double>(3 * nlr * max_qb);
    double* t2p_bcast = ar.alloc<double>(3 * nlr * max_qb);

    TripleBlocks triples(dev, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip);
    Triple* d_tr = ar.alloc<Triple>(std::max<i64>(1, static_cast<i64>(triples.np) * max_shells));
    const auto cache = omega_ == 0.0 ? triples.products(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs) : ProductCache{};
    const int nraw = rk.orb.nshell;
    const bool need_zero = !rk.row_index && (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2);

    for (std::size_t round = 0; round < nrounds; ++round) {
      if (round < sched[r].size()) {
        const RawBlock& blk = sched[r][round];
        const auto [nt, nsmall] = triples.expand(dev, nraw, blk.s0, blk.s1, d_tr);
        const i64 sblk = sxc * max_cb;
        if (need_zero)
          for (int o = 0; o < 3; ++o) dev.zero(x + o * sblk, static_cast<std::size_t>(sxc) * blk.cb * sizeof(double));
        coulomb_3c_r(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt, x, nco, blk.c0, sblk, nsmall,
                     omega_, triples.compact, nullptr, cache);
        giao_fields_mgpu(dev, rk.orb, rk.aux, blk.q0, blk.qb, blk.c0, x, sblk, rn, fields, rk.row_index);
        for (int xx = 0; xx < 3; ++xx) {
          const i64 offset = static_cast<i64>(xx) * nn * blk.qb;
          nmr_mgpu_gemm(dev, use_direct, 'T', 'N', nL, ns * blk.qb, ns, -1.0, dcl, ns, fields + offset, ns, 0.0, t1, nL);
          gemm_batched(dev, 'N', 'N', nL, nR, ns, 1.0, t1, nL, static_cast<i64>(nL) * ns, dcr, ns, 0, 0.0, t2, nL, nlr,
                       blk.qb);
          const double* s2 = t2;
          double* d2 = t2p_mine + xx * nlr * blk.qb;
          parallel_for(dev, nlr * blk.qb, [=] __device__(i64 idx) {
            const i64 p = idx / nlr;
            const i64 lr = idx % nlr;
            const i64 r_i = lr % nR;
            const i64 l_i = lr / nR;
            d2[idx] = s2[l_i + r_i * nL + p * nlr];
          });
        }
      }
      for (int src = 0; src < g; ++src) {
        if (round >= sched[src].size()) continue;
        const RawBlock& sblk = sched[src][round];
        const i64 cnt = 3 * nlr * sblk.qb;
        double* ptr = (r == src) ? t2p_mine : t2p_bcast;
        rk.comm->broadcast_device(ptr, cnt, src);
        if (rk.nloc > 0) {
          for (int xx = 0; xx < 3; ++xx) {
            nmr_mgpu_gemm(dev, use_direct, 'T', 'T', rk.nloc, static_cast<int>(nlr), sblk.qb, 1.0, rk.w_sub + sblk.q0,
                          nau, ptr + xx * nlr * sblk.qb, static_cast<int>(nlr), 1.0, d_gloc + xx * loc_x, rk.nloc);
          }
        }
      }
    }

    if (rk.nloc > 0) {
      std::vector<double> h_loc(static_cast<std::size_t>(3 * loc_x));
      dev.download(h_loc.data(), d_gloc, h_loc.size() * sizeof(double));
      for (int xx = 0; xx < 3; ++xx) {
        const double* sx = h_loc.data() + xx * loc_x;
        double* dx = g_out + xx * out_x;
        for (i64 lr = 0; lr < nlr; ++lr) {
          const double* src = sx + lr * rk.nloc;
          double* dst = dx + lr * neff;
          for (int j = 0; j < rk.nloc; ++j) dst[r + j * g] = src[j];
        }
      }
    }
  });
}

void GtoMgpu::giao_k_mat(const double* dm, const std::vector<double>& centres, double* vk) {
  const int ns = orb_h_.nsph, nau = aux_h_.nsph, g = ngpu();
  const i64 nn = static_cast<i64>(ns) * ns;
  std::fill_n(vk, 3 * nn, 0.0);
  if (ns == 0 || naux_eff_ == 0 || !dm) return;

  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const int nco = ranks_[0]->orb.ncart;
  const i64 sxc = cart_pairs(nco);
  int max_nraw = 1;
  for (int r = 0; r < g; ++r) max_nraw = std::max(max_nraw, q_last_[r] - q_first_[r]);

  // Choose common column chunk nc of M so BM' [ns, nc, my_nraw] leaves ample room for Phase 1 & Phase 2.
  int nc = ns;
  for (int r = 0; r < g; ++r) {
    const auto& rk = *ranks_[r];
    const auto& ar = rk.dev->arena();
    const std::size_t avail = ar.capacity() - ar.used();
    const double per_col = 8.0 * static_cast<double>(ns) * std::max(1, max_nraw + rk.nloc);
    const std::size_t reserve = static_cast<std::size_t>(8.0 * (3.0 * sxc + 8.0 * nn)) + (128ULL << 20);
    const double usable = avail > reserve ? static_cast<double>(avail - reserve) : 0.4 * static_cast<double>(avail);
    const int nc_r = static_cast<int>(std::min<double>(ns, std::max(1.0, 0.5 * usable / per_col)));
    nc = std::min(nc, nc_r);
  }

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    ScopedMgpuEmu emu(dev);
    const bool use_direct = emu.active;

    double* d_dm = ar.alloc<double>(nn);
    double* rn = ar.alloc<double>(3LL * ns);
    double* dvk = ar.alloc_zero<double>(3 * nn);
    dev.upload(d_dm, dm, static_cast<std::size_t>(nn) * sizeof(double));
    dev.upload(rn, centres.data(), 3LL * ns * sizeof(double));

    const int my_q0 = q_first_[r], my_nraw = q_last_[r] - my_q0;
    double* bcp_mine = my_nraw > 0 ? ar.alloc<double>(static_cast<i64>(ns) * nc * my_nraw) : nullptr;

    TripleBlocks triples(dev, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip);
    const auto cache = omega_ == 0.0 ? triples.products(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs) : ProductCache{};
    const int nraw = rk.orb.nshell;
    const bool need_zero = !rk.row_index && (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2);

    for (int c0_col = 0; c0_col < ns; c0_col += nc) {
      const int len = std::min(nc, ns - c0_col);
      const i64 sbc = static_cast<i64>(ns) * len;

      // Phase 1: Sharded BM'[nu, dc, q] for rank r's raw slice [my_q0, my_q0 + my_nraw)
      {
        ArenaScope s1(ar);
        double* bt_m = rk.nloc > 0 ? ar.alloc<double>(sbc * rk.nloc) : nullptr;
        if (rk.nloc > 0) {
          ArenaScope s1u(ar);
          double* u = ar.alloc<double>(static_cast<i64>(ns) * rk.pblk * ns);
          double* bcb = ar.alloc<double>(sbc * rk.pblk);
          for (int p0 = 0; p0 < rk.nloc; p0 += rk.pblk) {
            const int pb = std::min(rk.pblk, rk.nloc - p0), rows = ns * pb;
            rk.unpack(p0, pb, u);
            nmr_mgpu_gemm(dev, use_direct, 'N', 'N', rows, len, ns, 1.0, u, rows, d_dm + static_cast<i64>(c0_col) * ns,
                          ns, 0.0, bcb, rows);
            giao_perm_bco(dev, ns, len, pb, bcb, bt_m + static_cast<i64>(p0) * sbc);
          }
        }
        const int panel = std::min<int>(max_nraw, std::max<int>(1, static_cast<int>((64LL << 20) / std::max<i64>(1, sbc * 8))));
        double* tmp = ar.alloc<double>(sbc * panel);
        for (int j = 0; j < max_nraw; j += panel) {
          const int width = std::min(panel, max_nraw - j);
          for (int dest = 0; dest < g; ++dest) {
            const int q = q_first_[dest] + j;
            const int cols = std::clamp(q_last_[dest] - q, 0, width);
            if (!cols) continue;
            double* dst = (r == dest) ? (bcp_mine + sbc * j) : tmp;
            const int k0 = rk.first_fitted(q);
            if (k0 < rk.nloc) {
              nmr_mgpu_gemm(dev, use_direct, 'N', 'T', static_cast<int>(sbc), cols, rk.nloc - k0, 1.0, bt_m + sbc * k0,
                            static_cast<int>(sbc), rk.w_sub + q + static_cast<i64>(k0) * nau, nau, 0.0, dst,
                            static_cast<int>(sbc));
            } else {
              dev.zero(dst, static_cast<std::size_t>(sbc) * cols * sizeof(double));
            }
            rk.comm->reduce_device(dst, sbc * cols, dest);
          }
        }
      }

      // Phase 2: 3c GIAO Rys integrals on rank r's raw shells [s_first_[r], s_last_[r])
      if (s_first_[r] < s_last_[r]) {
        ArenaScope s2(ar);
        const std::size_t room = ar.capacity() - ar.used();
        const double per_c = 8.0 * (3.0 * sxc + 3.0 * nn + (len < ns ? static_cast<double>(ns) * len : 0.0));
        const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * static_cast<double>(room) / per_c)));
        int max_sh = 1;
        for (int a0 = s_first_[r]; a0 < s_last_[r];) {
          int a1 = a0, cb = 0;
          while (a1 < s_last_[r] && cb + ncart_of(aux_h_.shells[a1].l) <= cmax) cb += ncart_of(aux_h_.shells[a1++].l);
          a1 = std::max(a1, a0 + 1);
          max_sh = std::max(max_sh, a1 - a0);
          a0 = a1;
        }
        double* x = ar.alloc<double>(3 * sxc * cmax);
        double* fields = ar.alloc<double>(3 * nn * cmax);
        double* gs_sub = (len < ns) ? ar.alloc<double>(sbc * cmax) : nullptr;
        Triple* d_tr = ar.alloc<Triple>(std::max<i64>(1, static_cast<i64>(triples.np) * max_sh));

        int s0 = s_first_[r];
        while (s0 < s_last_[r]) {
          const int c0 = aux_h_.shells[s0].cart;
          int s1 = s0, cb = 0;
          while (s1 < s_last_[r] && cb + ncart_of(aux_h_.shells[s1].l) <= cmax) cb += ncart_of(aux_h_.shells[s1++].l);
          LDFT_REQUIRE(s1 > s0, "gto mgpu: arena too small for one auxiliary shell (giao_k_mat)");
          const auto [nt, nsmall] = triples.expand(dev, nraw, s0, s1, d_tr);
          const i64 sblk = sxc * cmax;
          if (need_zero)
            for (int o = 0; o < 3; ++o) dev.zero(x + o * sblk, static_cast<std::size_t>(sxc) * cb * sizeof(double));
          coulomb_3c_r(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt, x, nco, c0, sblk, nsmall,
                       omega_, triples.compact, nullptr, cache);
          const int p0 = aux_sph_off_[s0], pb = aux_sph_off_[s1] - p0;
          const double* bblk = bcp_mine + static_cast<i64>(p0 - my_q0) * sbc;
          giao_fields_mgpu(dev, rk.orb, rk.aux, p0, pb, c0, x, sblk, rn, fields, rk.row_index);
          for (int xx = 0; xx < 3; ++xx) {
            const double* gsd = fields + static_cast<i64>(xx) * nn * pb;
            const double* g_use = gsd;
            if (len < ns) {
              double* gss = gs_sub;
              parallel_for(dev, sbc * pb, [=] __device__(i64 i) {
                const i64 mu = i % ns;
                const i64 dc = (i / ns) % len;
                const i64 q = i / sbc;
                gss[i] = gsd[mu + (c0_col + dc) * ns + q * nn];
              });
              g_use = gs_sub;
            }
            nmr_mgpu_gemm(dev, use_direct, 'N', 'T', ns, ns, len * pb, 1.0, g_use, ns, bblk, ns, 1.0,
                          dvk + static_cast<i64>(xx) * nn, ns);
          }
          s0 = s1;
        }
      }
    }

    rk.reduce_antisymmetric(dvk, 3, SkewInput::Raw);
    if (r == 0) dev.download(vk, dvk, 3 * nn * sizeof(double));
  });
}

void GtoMgpu::gamma_lagrangian_nmr(const double* co, int nocc, const double* co_act, int noc, const double* c_core,
                                   int ncore, const double* cv, int nv, const double* c1, const double* gam0,
                                   const double* gam1, const std::vector<double>& centres, double* l0_ai, double* l1_ai,
                                   double* l0_ic, double* l1_ic, bool need_mag) {
  const int ns = orb_h_.nsph, nau = aux_h_.nsph, neff = naux_eff_, g = ngpu();
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 n_ai = static_cast<i64>(nocc) * nv;
  const i64 n_ic = static_cast<i64>(ncore) * noc;
  if (n_ai > 0) {
    std::fill_n(l0_ai, n_ai, 0.0);
    if (need_mag && l1_ai) std::fill_n(l1_ai, 3 * n_ai, 0.0);
  }
  if (n_ic > 0) {
    std::fill_n(l0_ic, n_ic, 0.0);
    if (need_mag && l1_ic) std::fill_n(l1_ic, 3 * n_ic, 0.0);
  }
  if (neff == 0 || noc <= 0 || nv <= 0 || nocc <= 0) return;

  const i64 n_gam_full = static_cast<i64>(neff) * noc * nv;
  const i64 n_h = static_cast<i64>(ns) * noc;
  const i64 nov = static_cast<i64>(noc) * nv;
  int max_nraw = 1;
  for (int r = 0; r < g; ++r) max_nraw = std::max(max_nraw, q_last_[r] - q_first_[r]);

  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    ScopedMgpuEmu emu(dev);
    const bool use_direct = emu.active;

    // Upload MO factors (small)
    double* d_co = ar.alloc<double>(static_cast<i64>(ns) * nocc);
    double* d_co_act = ar.alloc<double>(static_cast<i64>(ns) * noc);
    double* d_cv = ar.alloc<double>(static_cast<i64>(ns) * nv);
    double* d_c_core = (ncore > 0) ? ar.alloc<double>(static_cast<i64>(ns) * ncore) : nullptr;
    double* d_c1 = need_mag ? ar.alloc<double>(3 * nn) : nullptr;
    dev.upload(d_co, co, static_cast<std::size_t>(ns) * nocc * sizeof(double));
    dev.upload(d_co_act, co_act, static_cast<std::size_t>(ns) * noc * sizeof(double));
    dev.upload(d_cv, cv, static_cast<std::size_t>(ns) * nv * sizeof(double));
    if (ncore > 0) dev.upload(d_c_core, c_core, static_cast<std::size_t>(ns) * ncore * sizeof(double));
    if (need_mag) dev.upload(d_c1, c1, static_cast<std::size_t>(3 * nn) * sizeof(double));

    auto c1_o = [&](int x) { return d_c1 + static_cast<i64>(x) * nn; };
    auto c1_c = [&](int x) { return d_c1 + static_cast<i64>(x) * nn; };
    auto c1_act = [&](int x) { return d_c1 + static_cast<i64>(x) * nn + static_cast<i64>(ncore) * ns; };
    auto c1_v = [&](int x) { return d_c1 + static_cast<i64>(x) * nn + static_cast<i64>(nocc) * ns; };

    // Gather ONLY rank r's cyclic slices P = r + j * g of gam0 (and gam1) -> 1/G VRAM!
    const i64 n_gam_loc = static_cast<i64>(rk.nloc) * nov;
    double* d_gam0_loc = rk.nloc > 0 ? ar.alloc<double>(n_gam_loc) : nullptr;
    double* d_gam1_loc = (need_mag && rk.nloc > 0) ? ar.alloc<double>(3 * n_gam_loc) : nullptr;
    if (rk.nloc > 0) {
      std::vector<double> hg(static_cast<std::size_t>(n_gam_loc));
      for (int j = 0; j < rk.nloc; ++j) {
        const int p = r + j * g;
        std::copy_n(gam0 + static_cast<i64>(p) * nov, nov, hg.begin() + static_cast<i64>(j) * nov);
      }
      dev.upload(d_gam0_loc, hg.data(), hg.size() * sizeof(double));
      if (need_mag) {
        for (int x = 0; x < 3; ++x) {
          for (int j = 0; j < rk.nloc; ++j) {
            const int p = r + j * g;
            std::copy_n(gam1 + x * n_gam_full + static_cast<i64>(p) * nov, nov, hg.begin() + static_cast<i64>(j) * nov);
          }
          dev.upload(d_gam1_loc + x * n_gam_loc, hg.data(), hg.size() * sizeof(double));
        }
      }
    }

    double* d_h_all = ar.alloc_zero<double>((need_mag ? 4 : 1) * n_h);
    double* d_h1_giao = need_mag ? ar.alloc_zero<double>(3 * n_h) : nullptr;
    double* d_l0_ai = ar.alloc_zero<double>(n_ai);
    double* d_l1_ai = need_mag ? ar.alloc_zero<double>(3 * n_ai) : nullptr;

    const int my_q0 = q_first_[r], my_nraw = q_last_[r] - my_q0;
    double* d_gam0_raw_mine = (need_mag && my_nraw > 0) ? ar.alloc<double>(nov * my_nraw) : nullptr;

    // ---- Phase 1: Sharded Q0/Q1, optional gam0_raw_mine projection, and ONE unpack pass over rk.b ----
    {
      ArenaScope sc1(ar);
      if (need_mag) {
        const int panel = std::min<int>(max_nraw, std::max<int>(1, static_cast<int>((64LL << 20) / std::max<i64>(1, nov * 8))));
        double* tmp = ar.alloc<double>(nov * panel);
        for (int j = 0; j < max_nraw; j += panel) {
          const int width = std::min(panel, max_nraw - j);
          for (int dest = 0; dest < g; ++dest) {
            const int q = q_first_[dest] + j;
            const int cols = std::clamp(q_last_[dest] - q, 0, width);
            if (!cols) continue;
            double* dst = (r == dest) ? (d_gam0_raw_mine + nov * j) : tmp;
            const int k0 = rk.first_fitted(q);
            if (k0 < rk.nloc) {
              nmr_mgpu_gemm(dev, use_direct, 'N', 'T', static_cast<int>(nov), cols, rk.nloc - k0, 1.0,
                            d_gam0_loc + nov * k0, static_cast<int>(nov), rk.w_sub + q + static_cast<i64>(k0) * nau,
                            nau, 0.0, dst, static_cast<int>(nov));
            } else {
              dev.zero(dst, static_cast<std::size_t>(nov) * cols * sizeof(double));
            }
            rk.comm->reduce_device(dst, nov * cols, dest);
          }
        }
      }

      if (rk.nloc > 0) {
        const i64 n_q = static_cast<i64>(ns) * noc * rk.nloc;
        double* q0 = ar.alloc<double>(n_q);
        double* q1 = need_mag ? ar.alloc<double>(3 * n_q) : nullptr;
        nmr_mgpu_gemm(dev, use_direct, 'N', 'N', ns, noc * rk.nloc, nv, 1.0, d_cv, ns, d_gam0_loc, nv, 0.0, q0, ns);
        if (need_mag) {
          for (int x = 0; x < 3; ++x) {
            nmr_mgpu_gemm(dev, use_direct, 'N', 'N', ns, noc * rk.nloc, nv, 1.0, c1_v(x), ns, d_gam0_loc, nv, 0.0,
                          q1 + x * n_q, ns);
            nmr_mgpu_gemm(dev, use_direct, 'N', 'N', ns, noc * rk.nloc, nv, -1.0, d_cv, ns, d_gam1_loc + x * n_gam_loc,
                          nv, 1.0, q1 + x * n_q, ns);
          }
        }
        const std::size_t r1 = ar.capacity() - ar.used();
        const std::size_t per_p = static_cast<std::size_t>(
            2LL * nn + static_cast<i64>(ns) * ((need_mag ? 4 : 1) * noc + (need_mag ? 2 : 1) * nocc) +
            static_cast<i64>(noc) * nocc * (need_mag ? 5 : 2)) *
            sizeof(double);
        const int pstep = std::min(rk.pblk, std::max(1, static_cast<int>((r1 / 2) / std::max<std::size_t>(per_p, 1))));
        const i64 ub = static_cast<i64>(ns) * pstep;
        const int ns_h = need_mag ? 4 : 1;
        double* u = ar.alloc<double>(ub * ns);
        double* u_mnp = ar.alloc<double>(nn * pstep);
        double* q_blk = ar.alloc<double>(static_cast<i64>(ns) * pstep * ns_h * noc);
        double* bx_o = ar.alloc<double>(ub * nocc);
        double* bx_c1o = need_mag ? ar.alloc<double>(ub * nocc) : nullptr;
        double* z_oo = ar.alloc<double>(static_cast<i64>(noc) * pstep * nocc);
        double* b0_blk = ar.alloc<double>(static_cast<i64>(noc) * pstep * nocc);
        double* b1_blk = need_mag ? ar.alloc<double>(static_cast<i64>(noc) * pstep * nocc) : nullptr;

        for (int p0 = 0; p0 < rk.nloc; p0 += pstep) {
          const int pb = std::min(pstep, rk.nloc - p0);
          const int rows = ns * pb;
          rk.unpack(p0, pb, u);
          const double* uu = u;
          double* um = u_mnp;
          parallel_for(dev, nn * pb, [=] __device__(i64 idx) {
            const i64 p = idx / nn;
            const i64 mn = idx - p * nn;
            const i64 m = mn % ns;
            const i64 n = mn / ns;
            um[idx] = uu[m + p * ns + n * rows];
          });
          const i64 r_blk = static_cast<i64>(ns) * pb;
          const double* q0p = q0;
          const double* q1p = q1;
          double* qb = q_blk;
          parallel_for(dev, r_blk * ns_h * noc, [=] __device__(i64 idx) {
            const i64 col = idx / r_blk;
            const i64 r_i = idx - col * r_blk;
            const i64 nu = r_i % ns;
            const i64 p = r_i / ns;
            const i64 i = col % noc;
            const i64 s = col / noc;
            const double* src = (s == 0) ? q0p : (q1p + (s - 1) * n_q);
            qb[idx] = src[nu + static_cast<i64>(ns) * (i + static_cast<i64>(noc) * (p0 + p))];
          });
          nmr_mgpu_gemm(dev, use_direct, 'N', 'N', ns, ns_h * noc, static_cast<int>(r_blk), 1.0, u_mnp, ns, q_blk,
                        static_cast<int>(r_blk), 1.0, d_h_all, ns);

          // Term 1 block contraction directly into d_l0_ai (and orbital-rotation part of d_l1_ai)!
          nmr_mgpu_gemm(dev, use_direct, 'N', 'N', rows, nocc, ns, 1.0, u, rows, d_co, ns, 0.0, bx_o, rows);
          nmr_mgpu_gemm(dev, use_direct, 'T', 'N', noc, pb * nocc, ns, 1.0, d_co_act, ns, bx_o, ns, 0.0, z_oo, noc);
          const i64 n_pb_noc = static_cast<i64>(noc) * pb;
          {
            const double* zp = z_oo;
            double* dst = b0_blk;
            parallel_for(dev, n_pb_noc * nocc, [=] __device__(i64 idx) {
              const i64 j = idx % noc;
              const i64 rem = idx / noc;
              const i64 p = rem % pb;
              const i64 I = rem / pb;
              dst[(j + static_cast<i64>(noc) * p) + n_pb_noc * I] = zp[idx];
            });
          }
          const double* g0_pb = d_gam0_loc + static_cast<i64>(p0) * nov;
          nmr_mgpu_gemm(dev, use_direct, 'T', 'T', nocc, nv, static_cast<int>(n_pb_noc), -1.0, b0_blk,
                        static_cast<int>(n_pb_noc), g0_pb, nv, 1.0, d_l0_ai, nocc);
          if (need_mag) {
            for (int x = 0; x < 3; ++x) {
              nmr_mgpu_gemm(dev, use_direct, 'T', 'N', noc, pb * nocc, ns, -1.0, c1_act(x), ns, bx_o, ns, 0.0, z_oo,
                            noc);
              nmr_mgpu_gemm(dev, use_direct, 'N', 'N', rows, nocc, ns, 1.0, u, rows, c1_o(x), ns, 0.0, bx_c1o, rows);
              nmr_mgpu_gemm(dev, use_direct, 'T', 'N', noc, pb * nocc, ns, 1.0, d_co_act, ns, bx_c1o, ns, 1.0, z_oo,
                            noc);
              const double* zp = z_oo;
              double* dst = b1_blk;
              parallel_for(dev, n_pb_noc * nocc, [=] __device__(i64 idx) {
                const i64 j = idx % noc;
                const i64 rem = idx / noc;
                const i64 p = rem % pb;
                const i64 I = rem / pb;
                dst[(j + static_cast<i64>(noc) * p) + n_pb_noc * I] = zp[idx];
              });
              const double* g1_pb = d_gam1_loc + x * n_gam_loc + static_cast<i64>(p0) * nov;
              nmr_mgpu_gemm(dev, use_direct, 'T', 'T', nocc, nv, static_cast<int>(n_pb_noc), -1.0, b1_blk,
                            static_cast<int>(n_pb_noc), g0_pb, nv, 1.0, d_l1_ai + x * n_ai, nocc);
              nmr_mgpu_gemm(dev, use_direct, 'T', 'T', nocc, nv, static_cast<int>(n_pb_noc), +1.0, b0_blk,
                            static_cast<int>(n_pb_noc), g1_pb, nv, 1.0, d_l1_ai + x * n_ai, nocc);
            }
          }
        }
      }
    }

    // ---- Phase 2 (only if need_mag): Sharded single 3c GIAO integral pass over [s_first_[r], s_last_[r]) ----
    if (need_mag && s_first_[r] < s_last_[r]) {
      ArenaScope sc2(ar);
      const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
      const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
      const int nco = rk.orb.ncart;
      const i64 sxc = cart_pairs(nco);
      const i64 nlr = static_cast<i64>(noc) * nocc;

      // Local q0_raw_mine[(nu + ns*j), q] = cv @ gam0_raw_mine
      double* d_q0_raw_mine = ar.alloc<double>(n_h * my_nraw);
      nmr_mgpu_gemm(dev, use_direct, 'N', 'N', ns, noc * my_nraw, nv, 1.0, d_cv, ns, d_gam0_raw_mine, nv, 0.0,
                    d_q0_raw_mine, ns);
      double* rn = ar.alloc<double>(3LL * ns);
      dev.upload(rn, centres.data(), 3LL * ns * sizeof(double));

      const std::size_t room = ar.capacity() - ar.used();
      const double per_c = 8.0 * (3.0 * sxc + 3.0 * nn + 2.0 * static_cast<double>(noc) * ns + 2.0 * nlr);
      const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * static_cast<double>(room) / per_c)));
      int max_sh = 1;
      for (int a0 = s_first_[r]; a0 < s_last_[r];) {
        int a1 = a0, cb = 0;
        while (a1 < s_last_[r] && cb + ncart_of(aux_h_.shells[a1].l) <= cmax) cb += ncart_of(aux_h_.shells[a1++].l);
        a1 = std::max(a1, a0 + 1);
        max_sh = std::max(max_sh, a1 - a0);
        a0 = a1;
      }
      double* x = ar.alloc<double>(3 * sxc * cmax);
      double* fields = ar.alloc<double>(3 * nn * cmax);
      double* q_blk = ar.alloc<double>(static_cast<i64>(ns) * noc * cmax);
      double* t1 = ar.alloc<double>(static_cast<i64>(noc) * ns * cmax);
      double* t2 = ar.alloc<double>(nlr * cmax);
      double* t2_jpi = ar.alloc<double>(nlr * cmax);

      TripleBlocks triples(dev, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip);
      Triple* d_tr = ar.alloc<Triple>(std::max<i64>(1, static_cast<i64>(triples.np) * max_sh));
      const auto cache = omega_ == 0.0 ? triples.products(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs) : ProductCache{};
      const int nraw = rk.orb.nshell;
      const bool need_zero = !rk.row_index && (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2);

      int s0 = s_first_[r];
      while (s0 < s_last_[r]) {
        const int c0 = aux_h_.shells[s0].cart;
        int s1 = s0, cb = 0;
        while (s1 < s_last_[r] && cb + ncart_of(aux_h_.shells[s1].l) <= cmax) cb += ncart_of(aux_h_.shells[s1++].l);
        LDFT_REQUIRE(s1 > s0, "gto mgpu: arena too small for one auxiliary shell (gamma_lagrangian_nmr)");
        const auto [nt, nsmall] = triples.expand(dev, nraw, s0, s1, d_tr);
        const i64 sblk = sxc * cmax;
        if (need_zero)
          for (int o = 0; o < 3; ++o) dev.zero(x + o * sblk, static_cast<std::size_t>(sxc) * cb * sizeof(double));
        coulomb_3c_r(dev, rk.orb.shells, rk.orb.exps, rk.orb.coefs, rk.rys, d_tr, nt, x, nco, c0, sblk, nsmall, omega_,
                     triples.compact, nullptr, cache);
        const int p0 = aux_sph_off_[s0], pb = aux_sph_off_[s1] - p0;
        const int loc_p0 = p0 - my_q0;
        const i64 r_blk = static_cast<i64>(ns) * pb;
        {
          const double* qrp = d_q0_raw_mine;
          double* qb = q_blk;
          parallel_for(dev, r_blk * noc, [=] __device__(i64 idx) {
            const i64 i = idx / r_blk;
            const i64 rem = idx - i * r_blk;
            const i64 nu = rem % ns;
            const i64 p = rem / ns;
            qb[idx] = qrp[(nu + static_cast<i64>(ns) * i) + n_h * (loc_p0 + p)];
          });
        }
        giao_fields_mgpu(dev, rk.orb, rk.aux, p0, pb, c0, x, sblk, rn, fields, rk.row_index);
        const double* gr_pb = d_gam0_raw_mine + static_cast<i64>(loc_p0) * nov;
        const i64 n_pb_noc = static_cast<i64>(noc) * pb;
        for (int xx = 0; xx < 3; ++xx) {
          const double* gs = fields + static_cast<i64>(xx) * nn * pb;
          // H1_giao[xx] += (+G^xx) @ q_blk
          nmr_mgpu_gemm(dev, use_direct, 'N', 'N', ns, noc, static_cast<int>(r_blk), -1.0, gs, ns, q_blk,
                        static_cast<int>(r_blk), 1.0, d_h1_giao + xx * n_h, ns);
          // Term 1 GIAO: l1_ai[xx, I, a] -= sum_{p, j} (+G^xx)_{p, j, I} * gam0_raw[a, j, p]
          nmr_mgpu_gemm(dev, use_direct, 'T', 'N', noc, ns * pb, ns, -1.0, d_co_act, ns, gs, ns, 0.0, t1, noc);
          gemm_batched(dev, 'N', 'N', noc, nocc, ns, 1.0, t1, noc, static_cast<i64>(noc) * ns, d_co, ns, 0, 0.0, t2, noc,
                       nlr, pb);
          const double* s2 = t2;
          double* d2 = t2_jpi;
          parallel_for(dev, nlr * pb, [=] __device__(i64 idx) {
            const i64 p = idx / nlr;
            const i64 lr = idx - p * nlr;
            const i64 j = lr % noc;
            const i64 I = lr / noc;
            d2[(j + static_cast<i64>(noc) * p) + n_pb_noc * I] = s2[idx];
          });
          nmr_mgpu_gemm(dev, use_direct, 'T', 'T', nocc, nv, static_cast<int>(n_pb_noc), -1.0, t2_jpi,
                        static_cast<int>(n_pb_noc), gr_pb, nv, 1.0, d_l1_ai + xx * n_ai, nocc);
        }
        s0 = s1;
      }
    }

    // ---- Phase 3: Reduce tiny H and L matrices to rank 0 and finalize MO contractions ----
    if (need_mag) {
      double* hp = d_h_all + n_h;
      const double* hg = d_h1_giao;
      parallel_for(dev, 3 * n_h, [=] __device__(i64 i) { hp[i] += hg[i]; });
    }
    rk.comm->reduce_device(d_h_all, (need_mag ? 4 : 1) * n_h);
    rk.comm->reduce_device(d_l0_ai, n_ai);
    if (need_mag) rk.comm->reduce_device(d_l1_ai, 3 * n_ai);

    if (r == 0) {
      const double* h0 = d_h_all;
      nmr_mgpu_gemm(dev, use_direct, 'T', 'N', noc, nv, ns, 1.0, h0, ns, d_cv, ns, 1.0, d_l0_ai + ncore, nocc);
      dev.download(l0_ai, d_l0_ai, static_cast<std::size_t>(n_ai) * sizeof(double));
      double* d_l0_ic = (ncore > 0) ? ar.alloc<double>(n_ic) : nullptr;
      if (ncore > 0) {
        nmr_mgpu_gemm(dev, use_direct, 'T', 'N', ncore, noc, ns, -1.0, d_c_core, ns, h0, ns, 0.0, d_l0_ic, ncore);
        dev.download(l0_ic, d_l0_ic, static_cast<std::size_t>(n_ic) * sizeof(double));
      }
      if (need_mag) {
        double* d_l1_ic = (ncore > 0) ? ar.alloc<double>(3 * n_ic) : nullptr;
        for (int x = 0; x < 3; ++x) {
          const double* h1x = d_h_all + (1 + x) * n_h;
          double* l1a = d_l1_ai + x * n_ai;
          nmr_mgpu_gemm(dev, use_direct, 'T', 'N', noc, nv, ns, +1.0, h1x, ns, d_cv, ns, 1.0, l1a + ncore, nocc);
          nmr_mgpu_gemm(dev, use_direct, 'T', 'N', noc, nv, ns, -1.0, h0, ns, c1_v(x), ns, 1.0, l1a + ncore, nocc);
          if (ncore > 0) {
            double* l1c = d_l1_ic + x * n_ic;
            nmr_mgpu_gemm(dev, use_direct, 'T', 'N', ncore, noc, ns, +1.0, d_c_core, ns, h1x, ns, 0.0, l1c, ncore);
            nmr_mgpu_gemm(dev, use_direct, 'T', 'N', ncore, noc, ns, -1.0, c1_c(x), ns, h0, ns, 1.0, l1c, ncore);
          }
        }
        dev.download(l1_ai, d_l1_ai, static_cast<std::size_t>(3 * n_ai) * sizeof(double));
        if (ncore > 0) dev.download(l1_ic, d_l1_ic, static_cast<std::size_t>(3 * n_ic) * sizeof(double));
      }
    }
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
  partition_points(points, orb_h_, *threads_, block, true, grid_pt_idx_, &chunks, order);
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
      const auto floor = de ? rk.b32.scf_floor(dev.arena(), ns, ncol, rk.nloc, rk.pblk, rk.by != nullptr) : 0;
      const auto res = rk.grid->vxc(xc, dx, dy, ncol, rk.d_out, nullptr, de, floor);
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

void GtoMgpu::vxc_giao_current_rhs(const GtoXc& xc, const double* x, int ncol, const double* l_oo, double* v_curr) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dv = dev.arena().alloc<double>(3 * nn);
    if (rk.grid) {
      double* dx = (ncol > 0 && x) ? dev.arena().alloc<double>(static_cast<i64>(ns) * ncol) : nullptr;
      double* dloo = (ncol > 0 && l_oo) ? dev.arena().alloc<double>(3LL * ns * ncol) : nullptr;
      if (dx) dev.upload(dx, x, static_cast<i64>(ns) * ncol * sizeof(double));
      if (dloo) dev.upload(dloo, l_oo, 3LL * ns * ncol * sizeof(double));
      rk.grid->vxc_giao_current_rhs(xc, dx, ncol, dloo, dv);
    } else {
      dev.zero(dv, 3 * nn * sizeof(double));
    }
    rk.reduce_antisymmetric(dv, 3, SkewInput::Projected);
    if (r == 0) dev.download(v_curr, dv, 3 * nn * sizeof(double));
  });
}

void GtoMgpu::vxc_current_kernel(int spin, const double* x, int ncol, const double* l_pert, double* v_curr) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  LDFT_REQUIRE(spin >= 0 && spin <= 2, "gto mgpu: invalid current kernel spin " << spin);
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dv = dev.arena().alloc<double>(3 * nn);
    if (rk.grid) {
      double* dx = (ncol > 0 && x) ? dev.arena().alloc<double>(static_cast<i64>(ns) * ncol) : nullptr;
      double* dl = (ncol > 0 && l_pert) ? dev.arena().alloc<double>(3LL * ns * ncol) : nullptr;
      if (dx) dev.upload(dx, x, static_cast<i64>(ns) * ncol * sizeof(double));
      if (dl) dev.upload(dl, l_pert, 3LL * ns * ncol * sizeof(double));
      rk.grid->vxc_current_kernel(spin, dx, ncol, dl, dv);
    } else {
      dev.zero(dv, 3 * nn * sizeof(double));
    }
    rk.reduce_antisymmetric(dv, 3, SkewInput::Projected);
    if (r == 0) dev.download(v_curr, dv, 3 * nn * sizeof(double));
  });
}

std::pair<double, double> GtoMgpu::vxc_uks(const GtoXc& xc, const double* xa, const double* ya, int ncola,
                                           const double* xb, const double* yb, int ncolb, double* va, double* vb) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  double out_exc = 0.0, out_nel = 0.0;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dva = ar.alloc<double>(nn);
    double* dvb = ar.alloc<double>(nn);
    double en[2] = {0.0, 0.0};
    if (rk.grid) {
      rk.grid->set_single(single_);
      rk.grid->set_mode(xc_mode_);
      double* dxa = (ncola > 0 && xa) ? ar.alloc<double>(static_cast<i64>(ns) * ncola) : nullptr;
      double* dya = (ncola > 0 && ya && ya != xa) ? ar.alloc<double>(static_cast<i64>(ns) * ncola) : dxa;
      double* dxb = (ncolb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(ns) * ncolb) : nullptr;
      double* dyb = (ncolb > 0 && yb && yb != xb) ? ar.alloc<double>(static_cast<i64>(ns) * ncolb) : dxb;
      if (dxa) dev.upload(dxa, xa, static_cast<std::size_t>(ns) * ncola * sizeof(double));
      if (dya && dya != dxa) dev.upload(dya, ya, static_cast<std::size_t>(ns) * ncola * sizeof(double));
      if (dxb) dev.upload(dxb, xb, static_cast<std::size_t>(ns) * ncolb * sizeof(double));
      if (dyb && dyb != dxb) dev.upload(dyb, yb, static_cast<std::size_t>(ns) * ncolb * sizeof(double));
      const auto res = rk.grid->vxc_uks(xc, dxa, dya, ncola, dxb, dyb, ncolb, dva, dvb);
      en[0] = res.first;
      en[1] = res.second;
    } else {
      dev.zero(dva, nn * sizeof(double));
      dev.zero(dvb, nn * sizeof(double));
    }
    dev.copy(rk.d_out, dva, nn * sizeof(double));
    rk.reduce_symmetric_output(dva);
    dev.copy(rk.d_out, dvb, nn * sizeof(double));
    rk.reduce_symmetric_output(dvb);
    rk.comm->allreduce(en, 2);
    if (r == 0) {
      dev.download(va, dva, nn * sizeof(double));
      dev.download(vb, dvb, nn * sizeof(double));
      out_exc = en[0];
      out_nel = en[1];
    }
  });
  return {out_exc, out_nel};
}

std::array<double, 3> GtoMgpu::vxc_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ,
                                       double* va, double* vb) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  std::array<double, 3> out{0.0, 0.0, 0.0};
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dva = ar.alloc<double>(nn);
    double* dvb = ar.alloc<double>(nn);
    double en[3] = {0.0, 0.0, 0.0};
    if (rk.grid) {
      rk.grid->set_single(single_);
      rk.grid->set_mode(xc_mode_);
      double* dxa = (na_occ > 0 && xa) ? ar.alloc<double>(static_cast<i64>(ns) * na_occ) : nullptr;
      double* dxb = (nb_occ > 0 && xb) ? ar.alloc<double>(static_cast<i64>(ns) * nb_occ) : nullptr;
      if (dxa) dev.upload(dxa, xa, static_cast<std::size_t>(ns) * na_occ * sizeof(double));
      if (dxb) dev.upload(dxb, xb, static_cast<std::size_t>(ns) * nb_occ * sizeof(double));
      const auto res = rk.grid->vxc_uks(xc, dxa, na_occ, dxb, nb_occ, dva, dvb);
      en[0] = res[0];
      en[1] = res[1];
      en[2] = res[2];
    } else {
      dev.zero(dva, nn * sizeof(double));
      dev.zero(dvb, nn * sizeof(double));
    }
    dev.copy(rk.d_out, dva, nn * sizeof(double));
    rk.reduce_symmetric_output(dva);
    dev.copy(rk.d_out, dvb, nn * sizeof(double));
    rk.reduce_symmetric_output(dvb);
    rk.comm->allreduce(en, 3);
    if (r == 0) {
      dev.download(va, dva, nn * sizeof(double));
      dev.download(vb, dvb, nn * sizeof(double));
      out = {en[0], en[1], en[2]};
    }
  });
  return out;
}

void GtoMgpu::vxc_giao_uks(const GtoXc& xc, const double* xa, int na_occ, const double* xb, int nb_occ, double* va,
                           double* vb) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dva = ar.alloc<double>(3 * nn);
    double* dvb = ar.alloc<double>(3 * nn);
    if (rk.grid) {
      double* dxa = (na_occ > 0 && xa) ? ar.alloc<double>(static_cast<i64>(ns) * na_occ) : nullptr;
      double* dxb = (nb_occ > 0 && xb) ? ar.alloc<double>(static_cast<i64>(ns) * nb_occ) : nullptr;
      if (dxa) dev.upload(dxa, xa, static_cast<std::size_t>(ns) * na_occ * sizeof(double));
      if (dxb) dev.upload(dxb, xb, static_cast<std::size_t>(ns) * nb_occ * sizeof(double));
      rk.grid->vxc_giao_uks(xc, dxa, na_occ, dxb, nb_occ, dva, dvb);
    } else {
      dev.zero(dva, 3 * nn * sizeof(double));
      dev.zero(dvb, 3 * nn * sizeof(double));
    }
    rk.reduce_antisymmetric(dva, 3, SkewInput::Projected);
    rk.reduce_antisymmetric(dvb, 3, SkewInput::Projected);
    if (r == 0) {
      dev.download(va, dva, 3 * nn * sizeof(double));
      dev.download(vb, dvb, 3 * nn * sizeof(double));
    }
  });
}

void GtoMgpu::vxc_giao_current_rhs_uks(const GtoXc& xc, const double* xa, int na_occ, const double* l_oo_a,
                                       const double* xb, int nb_occ, const double* l_oo_b, double* va_curr,
                                       double* vb_curr) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dva = ar.alloc<double>(3 * nn);
    double* dvb = ar.alloc<double>(3 * nn);
    if (rk.grid) {
      double* dxa = (na_occ > 0 && xa) ? ar.alloc<double>(static_cast<i64>(ns) * na_occ) : nullptr;
      double* dla = (na_occ > 0 && l_oo_a) ? ar.alloc<double>(3LL * ns * na_occ) : nullptr;
      double* dxb = (nb_occ > 0 && xb) ? ar.alloc<double>(static_cast<i64>(ns) * nb_occ) : nullptr;
      double* dlb = (nb_occ > 0 && l_oo_b) ? ar.alloc<double>(3LL * ns * nb_occ) : nullptr;
      if (dxa) dev.upload(dxa, xa, static_cast<std::size_t>(ns) * na_occ * sizeof(double));
      if (dla) dev.upload(dla, l_oo_a, static_cast<std::size_t>(3LL * ns * na_occ) * sizeof(double));
      if (dxb) dev.upload(dxb, xb, static_cast<std::size_t>(ns) * nb_occ * sizeof(double));
      if (dlb) dev.upload(dlb, l_oo_b, static_cast<std::size_t>(3LL * ns * nb_occ) * sizeof(double));
      rk.grid->vxc_giao_current_rhs_uks(xc, dxa, na_occ, dla, dxb, nb_occ, dlb, dva, dvb);
    } else {
      dev.zero(dva, 3 * nn * sizeof(double));
      dev.zero(dvb, 3 * nn * sizeof(double));
    }
    rk.reduce_antisymmetric(dva, 3, SkewInput::Projected);
    rk.reduce_antisymmetric(dvb, 3, SkewInput::Projected);
    if (r == 0) {
      dev.download(va_curr, dva, 3 * nn * sizeof(double));
      dev.download(vb_curr, dvb, 3 * nn * sizeof(double));
    }
  });
}

void GtoMgpu::fxc_set_ref(const double* x0, int ncol0) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    if (!rk.grid) return;
    Device& dev = *rk.dev;
    ArenaScope sc(dev.arena());
    double* dx = (ncol0 > 0 && x0) ? dev.arena().alloc<double>(static_cast<i64>(ns) * ncol0) : nullptr;
    if (dx) dev.upload(dx, x0, static_cast<std::size_t>(ns) * ncol0 * sizeof(double));
    rk.grid->fxc_set_ref(dx, ncol0);
  });
}

void GtoMgpu::fxc_apply(const GtoXc& xc, const double* dx, const double* dy, int ncol_d, double h, double* v,
                        bool proj_right) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 out_n = proj_right ? static_cast<i64>(ns) * ncol_d : nn;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dv = proj_right ? ar.alloc<double>(out_n) : rk.d_out;
    if (rk.grid) {
      double* ddx = nullptr;
      double* ddy = nullptr;
      if (ncol_d > 0) {
        ddx = ar.alloc<double>(static_cast<i64>(ns) * ncol_d);
        ddy = ar.alloc<double>(static_cast<i64>(ns) * ncol_d);
        dev.upload(ddx, dx, static_cast<std::size_t>(ns) * ncol_d * sizeof(double));
        dev.upload(ddy, dy, static_cast<std::size_t>(ns) * ncol_d * sizeof(double));
      } else if (dx) {
        ddx = ar.alloc<double>(nn);
        dev.upload(ddx, dx, static_cast<std::size_t>(nn) * sizeof(double));
      }
      rk.grid->fxc_apply(xc, ddx, ddy, ncol_d, h, dv, proj_right);
    } else {
      dev.zero(dv, static_cast<std::size_t>(out_n) * sizeof(double));
    }
    if (proj_right) {
      rk.comm->reduce_device(dv, out_n);
      if (r == 0) dev.download(v, dv, static_cast<std::size_t>(out_n) * sizeof(double));
    } else {
      rk.reduce_symmetric_output(rk.d_out);
      if (r == 0) dev.download(v, rk.d_out, static_cast<std::size_t>(nn) * sizeof(double));
    }
  });
}

void GtoMgpu::fxc_giao(const GtoXc& xc, const double* dm_delta, double h, double* v) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dv = ar.alloc<double>(3 * nn);
    if (rk.grid && dm_delta) {
      double* dm = ar.alloc<double>(nn);
      dev.upload(dm, dm_delta, static_cast<std::size_t>(nn) * sizeof(double));
      rk.grid->fxc_giao(xc, dm, h, dv);
    } else {
      dev.zero(dv, 3 * nn * sizeof(double));
    }
    rk.reduce_antisymmetric(dv, 3, SkewInput::Projected);
    if (r == 0) dev.download(v, dv, 3 * nn * sizeof(double));
  });
}

void GtoMgpu::fxc_set_ref_uks(const double* xa0, int na0, const double* xb0, int nb0) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    if (!rk.grid) return;
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dxa = (na0 > 0 && xa0) ? ar.alloc<double>(static_cast<i64>(ns) * na0) : nullptr;
    double* dxb = (nb0 > 0 && xb0) ? ar.alloc<double>(static_cast<i64>(ns) * nb0) : nullptr;
    if (dxa) dev.upload(dxa, xa0, static_cast<std::size_t>(ns) * na0 * sizeof(double));
    if (dxb) dev.upload(dxb, xb0, static_cast<std::size_t>(ns) * nb0 * sizeof(double));
    rk.grid->fxc_set_ref_uks(dxa, na0, dxb, nb0);
  });
}

void GtoMgpu::fxc_apply_uks(const GtoXc& xc, const double* dxa, const double* dya, int na_d, const double* dxb,
                            const double* dyb, int nb_d, double h, double* va, double* vb, bool proj_right) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 out_a = proj_right ? static_cast<i64>(ns) * na_d : nn;
  const i64 out_b = proj_right ? static_cast<i64>(ns) * nb_d : nn;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dva = out_a > 0 ? ar.alloc<double>(out_a) : nullptr;
    double* dvb = out_b > 0 ? ar.alloc<double>(out_b) : nullptr;
    if (rk.grid) {
      double* ddxa = nullptr;
      double* ddya = nullptr;
      double* ddxb = nullptr;
      double* ddyb = nullptr;
      if (na_d > 0) {
        ddxa = ar.alloc<double>(static_cast<i64>(ns) * na_d);
        ddya = ar.alloc<double>(static_cast<i64>(ns) * na_d);
        dev.upload(ddxa, dxa, static_cast<std::size_t>(ns) * na_d * sizeof(double));
        dev.upload(ddya, dya, static_cast<std::size_t>(ns) * na_d * sizeof(double));
      } else if (dxa) {
        ddxa = ar.alloc<double>(nn);
        dev.upload(ddxa, dxa, static_cast<std::size_t>(nn) * sizeof(double));
      }
      if (nb_d > 0) {
        ddxb = ar.alloc<double>(static_cast<i64>(ns) * nb_d);
        ddyb = ar.alloc<double>(static_cast<i64>(ns) * nb_d);
        dev.upload(ddxb, dxb, static_cast<std::size_t>(ns) * nb_d * sizeof(double));
        dev.upload(ddyb, dyb, static_cast<std::size_t>(ns) * nb_d * sizeof(double));
      } else if (dxb) {
        ddxb = ar.alloc<double>(nn);
        dev.upload(ddxb, dxb, static_cast<std::size_t>(nn) * sizeof(double));
      }
      rk.grid->fxc_apply_uks(xc, ddxa, ddya, na_d, ddxb, ddyb, nb_d, h, dva, dvb, proj_right);
    } else {
      if (dva) dev.zero(dva, static_cast<std::size_t>(out_a) * sizeof(double));
      if (dvb) dev.zero(dvb, static_cast<std::size_t>(out_b) * sizeof(double));
    }
    if (proj_right) {
      if (dva) {
        rk.comm->reduce_device(dva, out_a);
        if (r == 0 && va) dev.download(va, dva, static_cast<std::size_t>(out_a) * sizeof(double));
      }
      if (dvb) {
        rk.comm->reduce_device(dvb, out_b);
        if (r == 0 && vb) dev.download(vb, dvb, static_cast<std::size_t>(out_b) * sizeof(double));
      }
    } else {
      dev.copy(rk.d_out, dva, static_cast<std::size_t>(nn) * sizeof(double));
      rk.reduce_symmetric_output(dva);
      dev.copy(rk.d_out, dvb, static_cast<std::size_t>(nn) * sizeof(double));
      rk.reduce_symmetric_output(dvb);
      if (r == 0) {
        if (va) dev.download(va, dva, static_cast<std::size_t>(nn) * sizeof(double));
        if (vb) dev.download(vb, dvb, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }
  });
}

void GtoMgpu::fxc_giao_uks(const GtoXc& xc, const double* dma_delta, const double* dmb_delta, double h, double* va,
                           double* vb) {
  LDFT_REQUIRE(grid_npoints_, "gto mgpu: no XC grid");
  const int ns = orb_h_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  threads_->run([&](int r) {
    GtoMgpuRank& rk = *ranks_[r];
    Device& dev = *rk.dev;
    auto& ar = dev.arena();
    ArenaScope sc(ar);
    double* dva = ar.alloc<double>(3 * nn);
    double* dvb = ar.alloc<double>(3 * nn);
    if (rk.grid && (dma_delta || dmb_delta)) {
      double* dma = dma_delta ? ar.alloc<double>(nn) : nullptr;
      double* dmb = dmb_delta ? ar.alloc<double>(nn) : nullptr;
      if (dma) dev.upload(dma, dma_delta, static_cast<std::size_t>(nn) * sizeof(double));
      if (dmb) dev.upload(dmb, dmb_delta, static_cast<std::size_t>(nn) * sizeof(double));
      rk.grid->fxc_giao_uks(xc, dma, dmb, h, dva, dvb);
    } else {
      dev.zero(dva, 3 * nn * sizeof(double));
      dev.zero(dvb, 3 * nn * sizeof(double));
    }
    rk.reduce_antisymmetric(dva, 3, SkewInput::Projected);
    rk.reduce_antisymmetric(dvb, 3, SkewInput::Projected);
    if (r == 0) {
      if (va) dev.download(va, dva, 3 * nn * sizeof(double));
      if (vb) dev.download(vb, dvb, 3 * nn * sizeof(double));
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
  partition_points(points, orb_h_, *threads_, block > 0 ? block : 1024, false, ridx);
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
