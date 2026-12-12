#include "derived/periodic_gram.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#include "core/constants.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "operators/periodic_exchange.hpp"

namespace ldft {
namespace {

// Adler (Phys. Rev. 126, 413, 1962) and Wiser (Phys. Rev. 129, 62, 1963):
// transition densities are Fourier coefficients at *physical* G+q. For branch
// s = +/-1 the stored virtual point is k' = k + s*q + h, h integer. Therefore
// the periodic pair product must be read at m = s*G - h, conjugating for s=-1.
// A single modulo-N FFT index does not identify a common physical row: folds
// can put different signed Millers at that index for different transitions.
struct Channel {
  int target, sign, fold[3];
  ExchangeBounds support;
};

struct Rows {
  int lo[3], size[3], dims[3], head, count;

  LDFT_HD void miller(int r, int* g) const {
    if (r >= head) ++r;
    for (int d = 2; d >= 0; --d) {
      g[d] = lo[d] + r % size[d];
      r /= size[d];
    }
  }
};

Rows common_rows(const PwBasis& full, const PwBasis& grid, const Vec3& q,
                 const std::vector<int>& plus, const std::vector<int>& minus, std::vector<Channel>& channels) {
  const int nk = full.nk();
  std::vector<ExchangeBounds> bounds;
  bounds.reserve(nk);
  for (int k = 0; k < nk; ++k) bounds.push_back(exchange_support(full.sphere(k)));
  Rows rows{};
  int hi[3]{};
  for (int s : {1, -1}) {
    if (s < 0 && grid.gamma_half()) break;
    for (int k = 0; k < nk; ++k) {
      const int j = (s > 0 ? plus : minus)[k];
      LDFT_REQUIRE(j >= 0 && j < nk, "TenXC: invalid folded k point");
      Channel c{};
      c.target = j;
      c.sign = s;
      for (int d = 0; d < 3; ++d) {
        const double delta = full.kfrac()[j][d] - full.kfrac()[k][d] - s * q[d];
        LDFT_REQUIRE(std::abs(delta - std::round(delta)) <= 1e-9 && std::abs(delta) < 1.e8,
                     "TenXC: inconsistent k +/- q mapping");
        c.fold[d] = static_cast<int>(std::round(delta));
        const int a = bounds[j].lo[d] - bounds[k].hi[d];
        const int b = bounds[j].hi[d] - bounds[k].lo[d];
        rows.dims[d] = grid.fft_dims()[d];
        LDFT_REQUIRE(b - a < rows.dims[d], "TenXC: FFT aliases transition density on axis " << d);
        c.support.lo[d] = a;
        c.support.hi[d] = b;
        const int first = s * ((s > 0 ? a : b) + c.fold[d]);
        const int last = s * ((s > 0 ? b : a) + c.fold[d]);
        rows.lo[d] = channels.empty() ? first : std::min(rows.lo[d], first);
        hi[d] = channels.empty() ? last : std::max(hi[d], last);
      }
      channels.push_back(c);
    }
  }
  // The bounding box may be wider than the FFT in a direction. It is the
  // *individual* pre-fold spans, not this union, that have to fit the grid.
  rows.count = 1;
  for (int d = 0; d < 3; ++d) {
    const int extent = hi[d] - rows.lo[d] + 1;
    LDFT_REQUIRE(rows.count <= std::numeric_limits<int>::max() / extent, "TenXC: transition box too large");
    rows.size[d] = extent;
    rows.count *= extent;
    rows.head = rows.head * extent + (channels.front().fold[d] - rows.lo[d]);
  }
  // For zero transfer, <i|a> vanishes exactly. Omit the row instead of
  // introducing any Coulomb singularity correction or evaluating 1/0.
  if (plus[0] == 0) --rows.count;
  else rows.head = rows.count;
  return rows;
}

// One full-complex forward transform batch is shared by the two interactions.
// At self-inverse q the other branch has the same virtual point: gather both
// signed Miller rows from this batch, not from an assumed time-reversed state.
void gather(Device& dev, const Rows& rows, int start, int ng, Channel c, const c64* fft, i64 nf,
            int count, const c64* gain, c64* dst) {
  parallel_for(dev, ng, [=] __device__(i64 row) {
    int g[3];
    rows.miller(start + row, g);
    i64 idx = 0;
    bool inside = true;
    for (int d = 0; d < 3; ++d) {
      const int m = c.sign * g[d] - c.fold[d];
      inside &= m >= c.support.lo[d] && m <= c.support.hi[d];
      const int r = m % rows.dims[d];
      idx = idx * rows.dims[d] + (r < 0 ? r + rows.dims[d] : r);
    }
    const double scale = gain[row].re;
    for (int b = 0; b < count; ++b) {
      c64 v = inside ? fft[b * nf + idx] * scale : c64{0., 0.};
      dst[static_cast<i64>(b) * ng + row] = c.sign > 0 ? v : conj(v);
    }
  });
}

// At real Gamma the bounding box is centred on the omitted head. Its first
// half contains one member of each {G,-G} pair, including on odd grids.
// Unpack the FFT of two real products and include sqrt(2) in each column:
// the real dot product then includes both signs, with no Nyquist weights.
void gather_gamma(Device& dev, const Rows& rows, int start, int ng, const c64* fft, i64 nf,
                  int count, const c64* gain, c64* dst) {
  parallel_for(dev, ng, [=] __device__(i64 row) {
    int g[3];
    rows.miller(start + row, g);
    i64 idx = 0, opposite = 0;
    for (int d = 0; d < 3; ++d) {
      const int dim = rows.dims[d];
      idx = idx * dim + (g[d] < 0 ? g[d] + dim : g[d]);
      opposite = opposite * dim + (g[d] > 0 ? dim - g[d] : -g[d]);
    }
    const double scale = gain[row].re;
    for (int b = 0; b < count; ++b) {
      const c64* box = fft + (b / 2) * nf;
      dst[static_cast<i64>(b) * ng + row] = gamma_gather(box, idx, opposite, b & 1, false) * scale;
    }
  });
}

// With space, all orbitals are transformed once per q. Otherwise retain a
// moving occupied and virtual window, preferring a complete virtual tile as
// it is visited repeatedly. Never require even one full k-point to fit.
template <class T>
struct Orbitals {
  Device& dev;
  WaveFft& wf;
  const c64* psi;
  int nbands, ncore, no, nv;
  T* data;
  struct Window {
    int capacity = 0, k = -1, first = 0, end = 0;
  } occ, virt;

  const T* get(int k, int i, bool empty, int& count) {
    const i64 nf = wf.nfft();
    const int offset = empty ? no : 0;
    if (!occ.capacity) return data + (static_cast<i64>(k) * (no + nv) + offset + i) * nf;
    Window& w = empty ? virt : occ;
    T* buffer = data + (empty ? occ.capacity * nf : 0);
    if (w.k != k || i < w.first || i >= w.end) {
      w.k = k;
      w.first = i;
      w.end = std::min(empty ? nv : no, i + w.capacity);
      exchange_orbitals(dev, wf, psi, nbands, k, ncore + offset + i, w.end - i, buffer);
    }
    count = std::min(count, w.end - i);
    return buffer + (i - w.first) * nf;
  }
};

template <class T>
void contract(Device& dev, const c64* a, const c64* b, int i, int j, int ni, int nj,
              int ng, int n, bool add, T* out) {
  T* tile = out + i + static_cast<i64>(j) * n;
  const double beta = add ? 1. : 0.;
  if constexpr (std::is_same_v<T, double>) {
    gemm_batched(dev, 'T', 'N', ni, nj, 2 * ng, 1., reinterpret_cast<const double*>(a), 2 * ng, 0,
                 reinterpret_cast<const double*>(b), 2 * ng, 0, beta, tile, n, 0, 1);
  } else {
    gemm_batched(dev, 'C', 'N', ni, nj, ng, {1., 0.}, a, ng, 0, b, ng, 0, {beta, 0.}, tile, n, 0, 1);
  }
}

template <class T>
void build(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands, int nocc, int ncore,
           const Vec3& q, const std::vector<Channel>& channels, const Rows& rows, double omega,
           int n, T* gram, T* lr) {
  auto& arena = dev.arena();
  ArenaScope scope(arena);
  const int no = nocc - ncore, nv = nbands - nocc, nk = full.nk();
  const i64 nf = wf.nfft(), bytes = arena.capacity() - arena.used();
  LDFT_REQUIRE(bytes >= static_cast<i64>(periodic_gram_bytes(wf.basis())),
               "TenXC: insufficient space for transition panels; increase arena_mb");
  const i64 budget = bytes - 5 * 256, orbital_bytes = nf * sizeof(T);
  const i64 elements = (budget - 2 * orbital_bytes) / sizeof(c64);
  const int nrows = std::is_same_v<T, double> ? rows.count / 2 : rows.count;
  const int block = static_cast<int>(std::min<i64>(nrows, elements / 3));
  const i64 slots = elements / block - 1;
  const bool resident = slots >= n;
  const int tile = resident ? n : static_cast<int>(slots / 2);
  const i64 panel_slots = resident ? n : 2LL * tile;
  const i64 space = (budget - (1 + panel_slots) * block * sizeof(c64)) / orbital_bytes;
  const i64 all = static_cast<i64>(nk) * (no + nv);
  const i64 norb = space >= all ? all : std::min<i64>(space, no + nv);
  T* data = arena.alloc<T>(norb * nf);
  Orbitals<T> orbitals{dev, wf, psi, nbands, ncore, no, nv, data, {}, {}};
  if (norb == all) {
    for (int k = 0; k < nk; ++k)
      exchange_orbitals(dev, wf, psi, nbands, k, ncore, no + nv, data + static_cast<i64>(k) * (no + nv) * nf);
  } else {
    orbitals.occ.capacity = std::max(1, static_cast<int>(norb) - nv);
    orbitals.virt.capacity = static_cast<int>(norb) - orbitals.occ.capacity;
  }
  c64* gain = arena.alloc<c64>(block);
  c64* a = arena.alloc<c64>(panel_slots * block);
  c64* b = resident ? nullptr : a + static_cast<i64>(tile) * block;
  const Mat3 reciprocal = full.lattice().b();
  const double scale = std::sqrt(kFourPi / full.lattice().volume() / nk) / nf;
  const int per_k = no * nv;
  const int nt = nk * per_k;
  for (int start = 0; start < nrows;) {
    const int ng = std::min(nrows - start, block);
    parallel_for(dev, ng, [=] __device__(i64 r) {
      int g[3];
      rows.miller(start + r, g);
      const Vec3 p = vecmat({{g[0] + q[0], g[1] + q[1], g[2] + q[2]}}, reciprocal);
      const double p2 = dot(p, p);
      gain[r] = {scale / sqrt(p2), omega == 0. ? 0. : exp(-.125 * p2 / omega / omega)};
    });
    auto fill = [&](int first, int width, c64* out) {
      for (int t = first; t < first + width;) {
        const int channel = t / per_k, k = channel % nk;
        const auto& c = channels[channel];
        const int i = t % per_k / nv, v = t % nv;
        const bool shared = resident && n > nt && channels[k].target == channels[k + nk].target;
        if (shared && channel >= nk) {
          t += per_k;
          continue;
        }
        int one = 1, count = std::min({wf.batch(), nv - v, first + width - t});
        const T* left = orbitals.get(k, i, false, one);
        const T* right = orbitals.get(c.target, v, true, count);
        exchange_products(dev, wf, left, right, count, false);
        c64* dst = out + static_cast<i64>(t - first) * ng;
        if constexpr (std::is_same_v<T, double>) {
          gather_gamma(dev, rows, start, ng, wf.buffer(), nf, count, gain, dst);
        } else {
          gather(dev, rows, start, ng, c, wf.buffer(), nf, count, gain, dst);
          if (shared)
            gather(dev, rows, start, ng, channels[k + nk], wf.buffer(), nf, count, gain,
                   dst + static_cast<i64>(nt) * ng);
        }
        t += count;
      }
    };
    // Full product first. A resident panel can then be attenuated on both
    // sides in place. In streamed mode keep A and apply the whole exp to B.
    for (int i = 0; i < n;) {
      const int ni = std::min(n - i, tile);
      fill(i, ni, a);
      for (int j = i; j < n;) {
        const int nj = std::min(n - j, tile);
        if (i != j) fill(j, nj, b);
        const c64* right = i == j ? a : b;
        contract(dev, a, right, i, j, ni, nj, ng, n, start != 0, gram);
        c64* attenuated = resident ? a : b;
        parallel_for(dev, static_cast<i64>(ng) * nj, [=] __device__(i64 r) {
          const double f = gain[r % ng].im;
          attenuated[r] = right[r] * (resident ? f : f * f);
        });
        contract(dev, a, attenuated, i, j, ni, nj, ng, n, start != 0, lr);
        j += nj;
      }
      i += ni;
    }
    start += ng;
  }
}

}  // namespace

template <class T>
int periodic_gram(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands, int nocc,
                  int ncore, const Vec3& q, const std::vector<int>& kplus, const std::vector<int>& kminus,
                  double omega, T* gram, T* lr) {
  const int nk = full.nk();
  constexpr bool real = std::is_same_v<T, double>;
  LDFT_REQUIRE(real == wf.basis().gamma_half(), "TenXC: incompatible transition storage");
  LDFT_REQUIRE(ncore >= 0 && ncore < nocc && nocc < nbands && nk > 0 &&
               static_cast<int>(kplus.size()) == nk && static_cast<int>(kminus.size()) == nk,
               "TenXC: invalid transition dimensions");
  const i64 per_k = static_cast<i64>(nocc - ncore) * (nbands - nocc);
  LDFT_REQUIRE(per_k <= std::numeric_limits<int>::max() / nk / (real ? 1 : 2),
               "TenXC: transition space exceeds BLAS dimensions");
  const int n = static_cast<int>(per_k * nk * (real ? 1 : 2));
  std::vector<Channel> channels;
  channels.reserve(real ? nk : 2 * nk);
  const Rows rows = common_rows(full, wf.basis(), q, kplus, kminus, channels);
  if (rows.count)
    build(dev, wf, full, psi, nbands, nocc, ncore, q, channels, rows, omega, n, gram, lr);
  return rows.count;
}

template int periodic_gram(Device&, WaveFft&, const PwBasis&, const c64*, int, int, int, const Vec3&,
                           const std::vector<int>&, const std::vector<int>&, double, double*, double*);
template int periodic_gram(Device&, WaveFft&, const PwBasis&, const c64*, int, int, int, const Vec3&,
                           const std::vector<int>&, const std::vector<int>&, double, c64*, c64*);

}  // namespace ldft
