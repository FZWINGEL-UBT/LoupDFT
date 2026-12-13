// Layer 3 (operators): density-fitted J and K over a Gaussian basis (gto_df.hpp).
#include <string>
#include <stdexcept>
#include "operators/gto_df.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <tuple>

#include "core/arena.hpp"
#include "core/phase_timer.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/gto_rys.hpp"

namespace ldft::gto {
namespace {

constexpr bool kGiaoF32Default = true;  // LOUPDFT_GIAO_F32=0 for FP64 (caffeine: 3e-5 ppm apart)

int ncart(int l) { return (l + 1) * (l + 2) / 2; }

// double-precision products: INT8 Ozaki scheme on cards with a weak FP64 unit (numerics/ozaki.hpp)
void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
          const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// bytes of one unpacked block of B (nao^2 pblk doubles)
constexpr double kUnpackBytes = 1024.0 * 1024 * 1024;

__host__ __device__ inline i64 pair_index(i64 m, i64 n, i64 ns) {
  if (m < n) {
    const i64 t = m;
    m = n;
    n = t;
  }
  return n * ns - n * (n - 1) / 2 + (m - n);
}

// localized exchange: ug[a + nm (p + pb b)] = u[mi[a] + ns (p + pb ni[b])]
template <class T>
__global__ void local_gather_k(const T* __restrict__ u, int ns, int pb, const int* __restrict__ mi, int nm,
                               const int* __restrict__ ni, int nb, T* __restrict__ ug) {
  const i64 tot = static_cast<i64>(nm) * pb * nb;
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < tot;
       i += static_cast<i64>(gridDim.x) * blockDim.x) {
    const i64 a = i % nm, p = (i / nm) % pb, b = i / (static_cast<i64>(nm) * pb);
    ug[i] = u[mi[a] + static_cast<i64>(ns) * (p + static_cast<i64>(pb) * ni[b])];
  }
}

// lg[b + nb o] = l[ni[b] + ns (o0 + o)]
template <class T>
__global__ void local_lgather_k(const double* __restrict__ l, int ns, int o0, int og, const int* __restrict__ ni,
                                int nb, T* __restrict__ lg) {
  const i64 tot = static_cast<i64>(nb) * og;
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < tot;
       i += static_cast<i64>(gridDim.x) * blockDim.x)
    lg[i] = static_cast<T>(l[ni[i % nb] + static_cast<i64>(ns) * (o0 + i / nb)]);
}

// k[mi[a] + ns mi[b]] += kg[a + nm b]; acc += kgf (FP32 block sums into the FP64 group sum) when kgf
__global__ void local_scatter_k(const double* __restrict__ kg, const int* __restrict__ mi, int nm, int ns,
                                double* __restrict__ k) {
  const i64 tot = static_cast<i64>(nm) * nm;
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < tot;
       i += static_cast<i64>(gridDim.x) * blockDim.x)
    k[mi[i % nm] + static_cast<i64>(ns) * mi[i / nm]] += kg[i];
}

__global__ void local_addf_k(const float* __restrict__ kf, i64 n, double* __restrict__ kg) {
  for (i64 i = blockIdx.x * static_cast<i64>(blockDim.x) + threadIdx.x; i < n; i += static_cast<i64>(gridDim.x) * blockDim.x)
    kg[i] += static_cast<double>(kf[i]);
}

inline int grid_for(i64 n) { return static_cast<int>(std::min<i64>(65535, std::max<i64>(1, (n + 255) / 256))); }

}  // namespace

// u[m + ns (p + pb n)] = B_p(m, n) from the packed lower triangle (column n: rows n .. ns-1 contiguous). One block
// per 32 x 32 tile (m0 >= n0) and p: the lower part is read and written column by column, the mirrored part
// written from the shared tile, so every global access runs along a contiguous index.
template <class T>
__global__ void unpack_tiles(const double* __restrict__ b, i64 np, int ns, int pb, int ntile, T* __restrict__ u) {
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
    const int m = m0 + j, n = n0 + tx;  // B(m, n), m > n, written at (n, m)
    if (m < ns && n < ns && m > n) u[n + static_cast<i64>(ns) * (p + static_cast<i64>(pb) * m)] = static_cast<T>(tile[tx][j]);
  }
}

template <class T>
void unpack_launch(Device& dev, const double* b, i64 np, int ns, int pb, T* u) {
  const int nt = (ns + 31) / 32;
  unpack_tiles<T><<<dim3(nt * nt, pb), dim3(32, 8), 0, dev.stream()>>>(b, np, ns, pb, nt, u);
  LDFT_CUDA(gpuGetLastError());
}

void GtoDf::unpack(int p0, int pb, double* u) const {
  if (p0 < nd_ || !stage_[0]) return unpack_launch(dev_, bcol(p0), npair_, orb_.nsph, pb, u);  // never straddles nd_
  const double* st = stage_block(p0, pb);
  unpack_launch(dev_, st, npair_, orb_.nsph, pb, u);
  j_on_block(p0, pb, st);
  release_block(st);
}

void GtoDf::unpack(int p0, int pb, float* u) const {
  if (p0 < nd_ || !stage_[0]) return unpack_launch(dev_, bcol(p0), npair_, orb_.nsph, pb, u);
  const double* st = stage_block(p0, pb);
  unpack_launch(dev_, st, npair_, orb_.nsph, pb, u);
  j_on_block(p0, pb, st);
  release_block(st);
}

void GtoDf::j_on_block(int p0, int pb, const double* blk) const {
  if (!pj_active_) return;
  const int q = (p0 - nd_) / pblk_;
  if (pj_done_[q]) return;
  pj_done_[q] = 1;
  const int np = static_cast<int>(npair_);
  gemm(dev_, 'T', 'N', pb, 1, np, 1.0, blk, np, pj_dp_, np, 0.0, pj_c_ + p0, pb);
  gemm(dev_, 'N', 'N', np, 1, pb, 1.0, blk, np, pj_c_ + p0, pb, 1.0, pj_jp_, np);
}

bool GtoDf::coulomb_defer(const double* d) {
  if (direct_) {  // c_raw from the next direct pass (exchange), J in coulomb_take
    dev_.copy(dj_d_, d, static_cast<i64>(orb_.nsph) * orb_.nsph * sizeof(double));
    dj_active_ = true;
    dj_have_c_ = false;
    return true;
  }
  if (!stage_[0]) return false;  // not split / no staging: the caller uses coulomb
  const i64 ns = orb_.nsph;
  double* dp = pj_dp_;
  parallel_for(dev_, ns * ns, [=] __device__(i64 i) {
    const i64 m = i % ns, n = i / ns;
    if (m < n) return;
    dp[pair_index(m, n, ns)] = m == n ? d[i] : d[i] + d[n + m * ns];
  });
  dev_.zero(pj_jp_, npair_ * sizeof(double));
  pj_done_.assign((naux_eff_ - nd_ + pblk_ - 1) / pblk_, 0);
  pj_active_ = true;
  return true;
}

void GtoDf::coulomb_take(double* j) {
  if (direct_) {
    LDFT_REQUIRE(dj_active_, "gto: coulomb_take without coulomb_defer");
    ArenaScope sc(dev_.arena());
    if (!dj_have_c_) direct_craw(dj_d_, dj_c_);
    double* c = dev_.arena().alloc<double>(aux_.nsph);
    minv_vec(dj_c_, c);
    dj_active_ = dj_have_c_ = false;
    direct_j(c, j);
    return;
  }
  LDFT_REQUIRE(pj_active_, "gto: coulomb_take without coulomb_defer");
  const int nau = naux_eff_, np = static_cast<int>(npair_);
  const i64 ns = orb_.nsph;
  for (int p0 = nd_; p0 < nau; p0 += pblk_) {  // host blocks the exchange did not stage
    if (pj_done_[(p0 - nd_) / pblk_]) continue;
    const int pb = std::min(pblk_, nau - p0);
    const double* st = stage_block(p0, pb);
    j_on_block(p0, pb, st);
    release_block(st);
  }
  pj_active_ = false;
  if (nd_ > 0) {
    gemm(dev_, 'T', 'N', nd_, 1, np, 1.0, b_, np, pj_dp_, np, 0.0, pj_c_, nd_);
    gemm(dev_, 'N', 'N', np, 1, nd_, 1.0, b_, np, pj_c_, nd_, 1.0, pj_jp_, np);
  }
  const double* jp = pj_jp_;
  parallel_for(dev_, ns * ns, [=] __device__(i64 i) { j[i] = jp[pair_index(i % ns, i / ns, ns)]; });
}

const float* GtoDf::ublock32(int p0, int pb, float* scratch) const {
  const i64 ns = orb_.nsph, nau = naux_eff_;
  if (!b32_tried_) {
    b32_tried_ = true;
    const char* off = std::getenv("LOUPDFT_GTO_B32CACHE");
    std::size_t free_b = 0, total_b = 0;
    const double bytes = 4.0 * ns * ns * nau;
    if (!(off && std::string(off) == "0") && gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
      // leave room for the AO cache's competitors and the libraries: max(1 GiB, 10 %) as the AO cache does
      const double room = static_cast<double>(free_b) - std::max(static_cast<double>(1ULL << 30), 0.1 * total_b);
      if (bytes <= room && gpuMalloc(reinterpret_cast<void**>(&b32_), static_cast<std::size_t>(bytes)) == gpuSuccess) {
        b32_ok_.assign((nau + pblk_ - 1) / pblk_, 0);
      } else {
        b32_ = nullptr;
        (void)gpuGetLastError();
      }
    }
  }
  if (!b32_) {
    unpack(p0, pb, scratch);
    return scratch;
  }
  float* dst = b32_ + static_cast<i64>(p0) * ns * ns;  // blocks start at multiples of pblk_, ns pb ns floats each
  char& ok = b32_ok_[p0 / pblk_];
  if (!ok) {
    unpack(p0, pb, dst);
    ok = 1;
  }
  return dst;
}

void GtoDf::stage_copy(int slot, int p0) const {
  auto cs = static_cast<gpuStream_t>(copy_stream_);
  const int pb = std::min(pblk_, naux_eff_ - p0);
  LDFT_CUDA(gpuStreamWaitEvent(cs, static_cast<gpuEvent_t>(ev_used_[slot]), 0));
  LDFT_CUDA(gpuMemcpyAsync(stage_[slot], bcol(p0), static_cast<std::size_t>(npair_) * pb * sizeof(double),
                           gpuMemcpyHostToDevice, cs));
  LDFT_CUDA(gpuEventRecord(static_cast<gpuEvent_t>(ev_copy_[slot]), cs));
  stage_p_[slot] = p0;
}

const double* GtoDf::stage_block(int p0, int pb) const {
  (void)pb;
  int slot = stage_p_[0] == p0 ? 0 : stage_p_[1] == p0 ? 1 : -1;
  if (slot < 0) {
    slot = stage_next_;
    stage_copy(slot, p0);
  }
  LDFT_CUDA(gpuStreamWaitEvent(dev_.stream(), static_cast<gpuEvent_t>(ev_copy_[slot]), 0));
  // prefetch the next host block into the other slot (after the last one: the first, for the next pass)
  int nx = p0 + pblk_;
  if (nx >= naux_eff_) nx = nd_;
  const int other = 1 - slot;
  if (nx != p0 && stage_p_[other] != nx) stage_copy(other, nx);
  stage_next_ = other;
  return stage_[slot];
}

void GtoDf::release_block(const double* staged) const {
  const int slot = staged == stage_[0] ? 0 : 1;
  LDFT_CUDA(gpuEventRecord(static_cast<gpuEvent_t>(ev_used_[slot]), dev_.stream()));
}

void GtoDf::exchange_single(const double* x, const double* y, int ncol, double* k) {
  if (direct_) return direct_exchange(x, 1, y, ncol, k, true);
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  PhaseTimer pt(dev_, "k32");
  const int ns = orb_.nsph, nau = naux_eff_;
  const i64 ub = static_cast<i64>(ns) * pblk_, nn = static_cast<i64>(ns) * ns;
  float* u = ar.alloc<float>(ub * ns);
  float* xf = ar.alloc<float>(static_cast<i64>(ns) * ncol);
  float* yf = (x == y) ? xf : ar.alloc<float>(static_cast<i64>(ns) * ncol);
  float* kf = ar.alloc<float>(nn);
  parallel_for(dev_, static_cast<i64>(ns) * ncol, [=] __device__(i64 i) {
    xf[i] = static_cast<float>(x[i]);
    if (yf != xf) yf[i] = static_cast<float>(y[i]);
  });
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 4 - 1024;
  const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, room / (2 * ub))));
  float* bx = ar.alloc<float>(ub * cc);
  float* by = (x == y) ? bx : ar.alloc<float>(ub * cc);
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0);
    const int rows = ns * pb;
    pt.mark("other");
    const float* uu = ublock32(p0, pb, u);
    pt.mark("unpack");
    for (int i0 = 0; i0 < ncol; i0 += cc) {
      const int nc = std::min(cc, ncol - i0);
      gemm_batched(dev_, 'N', 'N', rows, nc, ns, 1.0f, uu, rows, 0, xf + static_cast<i64>(i0) * ns, ns, 0, 0.0f, bx,
                   rows, 0, 1);
      if (y != x)
        gemm_batched(dev_, 'N', 'N', rows, nc, ns, 1.0f, uu, rows, 0, yf + static_cast<i64>(i0) * ns, ns, 0, 0.0f, by,
                     rows, 0, 1);
      pt.mark("bx");
      gemm_batched(dev_, 'N', 'T', ns, ns, pb * nc, 1.0f, bx, ns, 0, by, ns, 0, 0.0f, kf, ns, 0, 1);
      pt.mark("bxbx");
      const float* kk = kf;
      parallel_for(dev_, nn, [=] __device__(i64 i) { k[i] += static_cast<double>(kk[i]); });
    }
  }
}

void GtoDf::pack_block(const double* full, int p0, int pb) {
  const i64 ns = orb_.nsph, np = npair_, nn = ns * ns;
  double* bd = b_;
  double* bh = bh_;
  const int nd = nd_;
  parallel_for(dev_, nn * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, n = (i / ns) % ns, p = p0 + i / nn;
    if (m < n) return;
    double* col = p < nd ? bd + p * np : bh + (p - nd) * np;
    col[pair_index(m, n, ns)] = full[i];
  });
}

void GtoDf::pack_block_into(const double* full, int pb, double* out) {
  const i64 ns = orb_.nsph, np = npair_, nn = ns * ns;
  parallel_for(dev_, nn * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, n = (i / ns) % ns, p = i / nn;
    if (m < n) return;
    out[pair_index(m, n, ns) + p * np] = full[i];
  });
}

GtoDf::DevBasis GtoDf::upload(HostBasis& h) {
  DevBasis d;
  d.nshell = static_cast<int>(h.shells.size());
  d.ncart = 0;
  for (Shell& s : h.shells) {
    s.cart = d.ncart;
    d.ncart += ncart(s.l);
  }
  d.nsph = h.nsph;
  LDFT_REQUIRE(static_cast<i64>(h.c2s.size()) == static_cast<i64>(d.ncart) * d.nsph,
               "gto: cart2sph of " << h.c2s.size() << " for " << d.ncart << " x " << d.nsph);
  std::vector<double> cm(h.c2s.size());
  for (int i = 0; i < d.ncart; ++i)
    for (int j = 0; j < d.nsph; ++j) cm[static_cast<i64>(j) * d.ncart + i] = h.c2s[static_cast<i64>(i) * d.nsph + j];
  auto& ar = dev_.arena();
  d.c2s = ar.alloc<double>(cm.size());
  dev_.upload(d.c2s, cm.data(), cm.size() * sizeof(double));
  // shells in function order: 2l + 1 spherical functions each (all Cartesian ones in a Cartesian basis)
  const bool cart = d.nsph == d.ncart;
  std::vector<int> st, cn;
  for (const Shell& s : h.shells) {
    const int np = cart ? ncart(s.l) : 2 * s.l + 1;
    for (int j = 0; j < np; ++j) {
      st.push_back(s.cart);
      cn.push_back(ncart(s.l));
    }
  }
  LDFT_REQUIRE(static_cast<int>(st.size()) == d.nsph,
               "gto: " << st.size() << " spherical functions in the shells, " << d.nsph << " in cart2sph");
  d.sph_start = ar.alloc<int>(d.nsph);
  d.sph_cnt = ar.alloc<int>(d.nsph);
  dev_.upload(d.sph_start, st.data(), st.size() * sizeof(int));
  dev_.upload(d.sph_cnt, cn.data(), cn.size() * sizeof(int));
  return d;
}

void GtoDf::sph_axis(const DevBasis& b, int j0, int nj, int cbase, i64 na, i64 nouter, const double* in, i64 is_j,
                     i64 is_o, double* out, i64 os_j, i64 os_o) {
  const int* st = b.sph_start;
  const int* cn = b.sph_cnt;
  const double* t = b.c2s;
  const i64 ldc = b.ncart;
  parallel_for(dev_, na * nj * nouter, [=] __device__(i64 i) {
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

void GtoDf::orb_to_sph(const double* cart, double* tmp, double* out, int cb) {
  const i64 nco = orb_.ncart, ns = orb_.nsph;
  // columns (second index) first: tmp[mu + nco (n + ns c)], then rows: out[m + ns (n + ns c)]
  sph_axis(orb_, 0, static_cast<int>(ns), 0, nco, cb, cart, nco, nco * nco, tmp, nco, nco * ns);
  sph_axis(orb_, 0, static_cast<int>(ns), 0, 1, ns * cb, tmp, 1, nco, out, 1, ns);
}

GtoDf::GtoDf(Device& dev, HostBasis orb, HostBasis aux, double omega)
    : dev_(dev), orb_h_(std::move(orb)), aux_h_(std::move(aux)), omega_(omega) {
  for (const Shell& s : orb_h_.shells) LDFT_REQUIRE(2 * s.l + 1 <= kMaxLPair, "gto: orbital l " << s.l);
  for (const Shell& s : aux_h_.shells) LDFT_REQUIRE(s.l <= kMaxLAux, "gto: auxiliary l " << s.l);
  orb_ = upload(orb_h_);
  aux_ = upload(aux_h_);
  naux_eff_ = aux_.nsph;
  // one device list: orbital shells, auxiliary shells, the unit shell; primitives likewise
  all_h_ = orb_h_.shells;
  std::vector<Shell>& all = all_h_;
  const int np_orb = static_cast<int>(orb_h_.exps.size());
  for (Shell s : aux_h_.shells) {
    s.prim += np_orb;
    all.push_back(s);
  }
  std::vector<double> e = orb_h_.exps, c = orb_h_.coefs;
  e.insert(e.end(), aux_h_.exps.begin(), aux_h_.exps.end());
  c.insert(c.end(), aux_h_.coefs.begin(), aux_h_.coefs.end());
  Shell unit{};
  unit.fac = 1.0;
  unit.l = 0;
  unit.nprim = 1;
  unit.prim = static_cast<int>(e.size());
  unit.cart = 0;
  all.push_back(unit);
  e.push_back(0.0);
  c.push_back(1.0);
  auto& ar = dev_.arena();
  Shell* d_all = ar.alloc<Shell>(all.size());
  dev_.upload(d_all, all.data(), all.size() * sizeof(Shell));
  double* d_e = ar.alloc<double>(e.size());
  double* d_c = ar.alloc<double>(c.size());
  dev_.upload(d_e, e.data(), e.size() * sizeof(double));
  dev_.upload(d_c, c.data(), c.size() * sizeof(double));
  orb_.shells = d_all;
  aux_.shells = d_all + orb_.nshell;
  unit_ = d_all + orb_.nshell + aux_.nshell;
  orb_.exps = aux_.exps = d_e;
  orb_.coefs = aux_.coefs = d_c;
  // shell pairs: max over primitive pairs of |exp(-al be / p |AB|^2) c_a c_b fac_a fac_b| max_C |fac_C| against
  // the kernel's cut (gto_coulomb.cu, 1e-15): a pair below it contributes exactly nothing there
  double cfac = 0.0;
  for (const Shell& s : aux_h_.shells) cfac = std::max(cfac, std::fabs(s.fac));
  for (int a = 0; a < static_cast<int>(orb_h_.shells.size()); ++a)
    for (int b = 0; b <= a; ++b) {
      const Shell &A = orb_h_.shells[a], &B = orb_h_.shells[b];
      double ab2 = 0.0;
      for (int x = 0; x < 3; ++x) ab2 += (A.center[x] - B.center[x]) * (A.center[x] - B.center[x]);
      double mx = 0.0;
      for (int i = 0; i < A.nprim; ++i)
        for (int j = 0; j < B.nprim; ++j) {
          const double al = orb_h_.exps[A.prim + i], be = orb_h_.exps[B.prim + j];
          mx = std::max(mx, std::fabs(std::exp(-al * be / (al + be) * ab2) * orb_h_.coefs[A.prim + i] *
                                      orb_h_.coefs[B.prim + j] * A.fac * B.fac));
        }
      if (mx * cfac >= 1e-15 * 0.5) pairs_.push_back({a, b});  // half the cut: rounding margin
    }
  auto lsum = [&](const std::pair<int, int>& ab) { return orb_h_.shells[ab.first].l + orb_h_.shells[ab.second].l; };
  // Preserve the small-L prefix for every auxiliary shell. Within a prefix group
  // triples with equal loop bounds so adjacent lanes contract the same number of primitives.
  auto key = [&](const auto& ab) {
    const Shell &a = orb_h_.shells[ab.first], &b = orb_h_.shells[ab.second];
    return std::tuple(a.l + b.l, a.l, a.nprim, b.nprim);
  };
  std::stable_sort(pairs_.begin(), pairs_.end(), [&](const auto& x, const auto& y) { return key(x) < key(y); });
  for (int L = 0; L <= kPairSmallMaxL; ++L)
    pair_upto_[L] = static_cast<int>(std::count_if(pairs_.begin(), pairs_.end(), [&](const auto& ab) {
      return lsum(ab) <= L;
    }));
  const auto& tab = rys_table();
  rys_ = ar.alloc<double>(tab.size());
  dev_.upload(rys_, tab.data(), tab.size() * sizeof(double));
}

std::vector<double> GtoDf::metric() {
  ArenaScope sc(dev_.arena());
  const int nc = aux_.ncart, ns = aux_.nsph, na = aux_.nshell, iu = orb_.nshell + na;
  std::vector<Triple> tr;
  for (int p = 0; p < na; ++p)
    for (int q = 0; q < na; ++q) tr.push_back({orb_.nshell + p, iu, orb_.nshell + q});
  Triple* d_tr = dev_.arena().alloc<Triple>(tr.size());
  dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
  double* m = dev_.arena().alloc<double>(static_cast<i64>(nc) * nc);
  coulomb_3c(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), m, nc, 0, 1, false, 0,
             omega_);
  // spherical: T^T M T (column-major T, M symmetric)
  double* y = dev_.arena().alloc<double>(static_cast<i64>(nc) * ns);
  double* z = dev_.arena().alloc<double>(static_cast<i64>(ns) * ns);
  gemm(dev_, 'N', 'N', nc, ns, nc, 1.0, m, nc, aux_.c2s, nc, 0.0, y, nc);
  gemm(dev_, 'T', 'N', ns, ns, nc, 1.0, aux_.c2s, nc, y, nc, 0.0, z, ns);
  std::vector<double> out(static_cast<std::size_t>(ns) * ns);
  dev_.download(out.data(), z, out.size() * sizeof(double));
  return out;  // symmetric: row-major = column-major
}

GtoDf::~GtoDf() {
  if (b32_) (void)gpuFree(b32_);
  if (copy_stream_) {
    gpuStreamSynchronize(static_cast<gpuStream_t>(copy_stream_));
    gpuStreamDestroy(static_cast<gpuStream_t>(copy_stream_));
  }
  for (int i = 0; i < 2; ++i) {
    if (ev_copy_[i]) gpuEventDestroy(static_cast<gpuEvent_t>(ev_copy_[i]));
    if (ev_used_[i]) gpuEventDestroy(static_cast<gpuEvent_t>(ev_used_[i]));
  }
  if (bh_) gpuFreeHost(bh_);
  if (by_host_ && by_) gpuFreeHost(by_);
  for (void* e : pev_)
    if (e) gpuEventDestroy(static_cast<gpuEvent_t>(e));
}

template <class F>
void GtoDf::raw_pass(const char* what, double scratch_per_c, F&& fn) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, what);
  const int nco = orb_.ncart, ns = orb_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  // auxiliary shells in blocks of at most cmax Cartesian functions
  const std::size_t room = ar.capacity() - ar.used();
  const double spc = scratch_per_c > 0.0 ? scratch_per_c : 0.0;
  const double per_c = 8.0 * (static_cast<double>(nco) * nco + static_cast<double>(nco) * ns + nn) + spc +
                       sizeof(Triple) * static_cast<double>(pairs_.size());
  int cmax = static_cast<int>(std::min<double>(4096.0, std::max(1.0, 0.45 * room / per_c)));
  if (const char* e = std::getenv("LOUPDFT_GTO_RAW_CMAX")) cmax = std::max(1, std::min(cmax, std::atoi(e)));  // tests
  double* x = ar.alloc<double>(static_cast<i64>(nco) * nco * cmax);
  double* y = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
  double* z = ar.alloc<double>(nn * cmax);
  double* scr = scratch_per_c > 0.0 ? ar.alloc<double>(static_cast<i64>(scratch_per_c / 8.0 * cmax) + 1)
                                    : (scratch_per_c < 0.0 ? z : nullptr);
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(pairs_.size()) * max_block_shells(cmax) + 1);
  std::vector<Triple> tr;
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell");
    const int nsmall = block_triples(s0, s1, tr, kSmallL);
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    // x[c][b][a]: column-major nco x nco per auxiliary function c (local index); screened pairs stay zero
    const i64 sxc = static_cast<i64>(nco) * nco;
    if (pairs_.size() < static_cast<std::size_t>(orb_.nshell) * (orb_.nshell + 1) / 2)
      dev_.zero(x, sxc * cb * sizeof(double));
    pt.mark("setup");
    coulomb_3c(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), x - c0 * sxc, 1,
               nco, sxc, true, nsmall, omega_);
    pt.mark("int3c");
    orb_to_sph(x, y, z, cb);
    // spherical auxiliary functions of these shells: columns p0 .. p1 of the auxiliary c2s
    int p0 = 0, p1 = 0;
    for (int s = 0; s < s1; ++s) {
      const int np = 2 * aux_h_.shells[s].l + 1;
      if (s < s0) p0 += np;
      p1 += np;
    }
    if (aux_.nsph == aux_.ncart) {  // Cartesian auxiliary basis: columns = Cartesian functions
      p0 = c0;
      p1 = c0 + cb;
    }
    // spherical auxiliary functions into x as full [m + n nao + p nao^2]
    sph_axis(aux_, p0, p1 - p0, c0, nn, 1, z, nn, 0, x, nn, 0);
    pt.mark("to_sph");
    fn(p0, p1 - p0, static_cast<const double*>(x), scr);
    pt.mark("use");
    s0 = s1;
  }
}

void GtoDf::build(const std::vector<double>& w) { build(w, aux_.nsph); }

void GtoDf::build(const std::vector<double>& w, int naux_eff) {
  const int ns = orb_.nsph, nau_raw = aux_.nsph;
  LDFT_REQUIRE(naux_eff > 0 && naux_eff <= nau_raw, "gto: invalid compressed naux_eff " << naux_eff);
  const int nau = naux_eff;
  const i64 nn = static_cast<i64>(ns) * ns;
  LDFT_REQUIRE(static_cast<i64>(w.size()) == static_cast<i64>(nau) * nau_raw, "gto: fitting matrix size");
  if (nau < nau_raw) LDFT_REQUIRE(!direct_, "gto: compressed auxiliary basis requires stored B (not direct mode)");
  naux_eff_ = nau;
  auto& ar = dev_.arena();
  npair_ = ns * (ns + 1) / 2;
  // LOUPDFT_GTO_UNPACK_MB: the block budget (tests: several blocks on small molecules)
  const char* ub_env = std::getenv("LOUPDFT_GTO_UNPACK_MB");
  const double ubytes = ub_env ? std::atof(ub_env) * 1024 * 1024 : kUnpackBytes;
  pblk_ = static_cast<int>(std::max<double>(1.0, std::min<double>(nau, ubytes / (8.0 * nn))));
  const i64 np = npair_;
  if (direct_) nd_ = 0;
  if (!direct_ && !b_ && !bh_) {
    // device columns: all, or the requested number rounded down to whole unpack blocks
    nd_ = ndev_req_ < 0 || ndev_req_ >= nau ? nau : std::max(0, ndev_req_ / pblk_ * pblk_);
    if (nd_ > 0) b_ = ar.alloc<double>(np * nd_);
    if (nd_ < nau) {
      void* hp = nullptr;
      const std::size_t hb = static_cast<std::size_t>(np) * (nau - nd_) * sizeof(double);
      if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
        throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) +
                                 " GiB of host memory for B (split / host mode)");
      bh_ = static_cast<double*>(hp);
      // two staging blocks and the copy stream (LOUPDFT_GTO_STAGE=0: the GPU reads the host part directly)
      const char* se = std::getenv("LOUPDFT_GTO_STAGE");
      if (!se || std::atoi(se) != 0) {
        for (int i = 0; i < 2; ++i) stage_[i] = ar.alloc<double>(np * pblk_);
        pj_dp_ = ar.alloc<double>(np);
        pj_jp_ = ar.alloc<double>(np);
        pj_c_ = ar.alloc<double>(nau);
        gpuStream_t cs;
        LDFT_CUDA(gpuStreamCreateWithFlags(&cs, gpuStreamNonBlocking));
        copy_stream_ = cs;
        for (int i = 0; i < 2; ++i) {
          gpuEvent_t e1, e2;
          LDFT_CUDA(gpuEventCreateWithFlags(&e1, gpuEventDisableTiming));
          LDFT_CUDA(gpuEventCreateWithFlags(&e2, gpuEventDisableTiming));
          LDFT_CUDA(gpuEventRecord(e2, dev_.stream()));
          ev_copy_[i] = e1;
          ev_used_[i] = e2;
        }
      }
    }
  }
  if (!w_) w_ = ar.alloc<double>(static_cast<i64>(nau) * nau_raw);
  dev_.upload(w_, w.data(), w.size() * sizeof(double));  // row-major W = column-major W^T (nau_raw x nau)
  w_lower_ = (nau == nau_raw);
  for (int i = 0; i < nau && w_lower_; ++i)
    for (int j = i + 1; j < nau_raw; ++j)
      if (w[static_cast<i64>(i) * nau_raw + j] != 0.0) {
        w_lower_ = false;
        break;
      }
  if (direct_) {
    dj_d_ = ar.alloc<double>(nn);
    dj_c_ = ar.alloc<double>(nau_raw);
    return;
  }
  if (nau < nau_raw) {
    // Spectrally compressed build (smooth erf(omega r)/r kernel): accumulate B = B_raw W_r^T directly
    // into the compact npair x nau_eff tensor without ever allocating npair x nau_raw!
    if (nd_ > 0) dev_.zero(b_, static_cast<std::size_t>(np) * nd_ * sizeof(double));
    if (nd_ < nau) std::fill_n(bh_, static_cast<std::size_t>(np) * (nau - nd_), 0.0);
    raw_pass("build", -1.0, [&](int p0, int pb, const double* full, double* bp) {
      pack_block_into(full, pb, bp);
      if (nd_ > 0)
        gemm(dev_, 'N', 'N', static_cast<int>(np), nd_, pb, 1.0, bp, static_cast<int>(np), w_ + p0, nau_raw, 1.0, b_,
             static_cast<int>(np));
      if (nd_ < nau) {
        ArenaScope sc_h(ar);
        double* tmp_h = ar.alloc<double>(np * pblk_);
        for (int q0 = nd_; q0 < nau; q0 += pblk_) {
          const int nq = std::min(pblk_, nau - q0);
          gemm(dev_, 'N', 'N', static_cast<int>(np), nq, pb, 1.0, bp, static_cast<int>(np),
               w_ + p0 + static_cast<i64>(q0) * nau_raw, nau_raw, 0.0, tmp_h, static_cast<int>(np));
          double* dst = bh_ + static_cast<i64>(q0 - nd_) * np;
          const double* src = tmp_h;
          parallel_for(dev_, np * nq, [=] __device__(i64 i) { dst[i] += src[i]; });
        }
      }
    });
    return;
  }
  raw_pass("build", 0.0, [&](int p0, int pb, const double* full, double*) { pack_block(full, p0, pb); });
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "build");
  // B <- B_raw W^T, in chunks of pair rows
  const i64 room2 = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const i64 nr = std::min<i64>(np, std::max<i64>(1, room2 / (4 * static_cast<i64>(nau))));  // room for gemm_f64
  double* t = ar.alloc<double>(nr * nau);
  const int nd = nd_;
  for (i64 r0 = 0; r0 < np; r0 += nr) {
    const i64 m = std::min(nr, np - r0);
    // t = B[rows, :] W^T: the device columns with W^T's first nd rows, the host columns with the rest.
    // Lower W: output columns q0..q1 need only rows 0..q1 of W^T (upper triangular).
    const int qb = w_lower_ ? 512 : nau;
    for (int q0 = 0; q0 < nau; q0 += qb) {
      const int q1 = std::min(nau, q0 + qb), kq = w_lower_ ? q1 : nau, nq = q1 - q0;
      const int kd = std::min(kq, nd);
      double* tq = t + static_cast<i64>(q0) * m;
      const double* wq = w_ + static_cast<i64>(q0) * nau;
      if (kd > 0)
        gemm(dev_, 'N', 'N', static_cast<int>(m), nq, kd, 1.0, b_ + r0, static_cast<int>(np), wq, nau, 0.0, tq,
             static_cast<int>(m));
      if (kq > nd)
        gemm(dev_, 'N', 'N', static_cast<int>(m), nq, kq - nd, 1.0, bh_ + r0, static_cast<int>(np), wq + nd, nau,
             kd > 0 ? 1.0 : 0.0, tq, static_cast<int>(m));
    }
    double* bd = b_ ? b_ + r0 : nullptr;
    double* bh = bh_ ? bh_ + r0 : nullptr;
    const double* tt = t;
    parallel_for(dev_, m * nau, [=] __device__(i64 i) {
      const i64 r = i % m, q = i / m;
      (q < nd ? bd + q * np : bh + (q - nd) * np)[r] = tt[i];
    });
  }
  pt.mark("fit_W");
}

void GtoDf::fit_coeffs(const double* d, double* c) {
  ArenaScope sc(dev_.arena());
  if (direct_) {
    const int nau = aux_.nsph;
    double* craw = dev_.arena().alloc<double>(nau);
    direct_craw(d, craw);
    gemm(dev_, 'T', 'N', nau, 1, nau, 1.0, w_, nau, craw, nau, 0.0, c, nau);  // B^T vec d = W c_raw
    return;
  }
  const i64 ns = orb_.nsph, np = npair_;
  const int nau = naux_eff_;
  double* dp = dev_.arena().alloc<double>(np);
  // dp[pair(m, n)] = d_mn + d_nm (m > n), d_mm; then c = B^T dp
  parallel_for(dev_, ns * ns, [=] __device__(i64 i) {
    const i64 m = i % ns, n = i / ns;
    if (m < n) return;
    dp[pair_index(m, n, ns)] = m == n ? d[i] : d[i] + d[n + m * ns];
  });
  if (nd_ > 0)
    gemm(dev_, 'T', 'N', nd_, 1, static_cast<int>(np), 1.0, b_, static_cast<int>(np), dp, static_cast<int>(np), 0.0, c,
         nd_);
  for (int p0 = nd_; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0);
    const double* blk = stage_[0] ? stage_block(p0, pb) : bcol(p0);
    gemm(dev_, 'T', 'N', pb, 1, static_cast<int>(np), 1.0, blk, static_cast<int>(np), dp, static_cast<int>(np), 0.0,
         c + p0, pb);
    if (stage_[0]) release_block(blk);
  }
}

void GtoDf::fit_coeffs_raw(const double* d, double* c_raw) {
  LDFT_REQUIRE(naux_eff_ == aux_.nsph, "gto: fit_coeffs_raw requires uncompressed DF");
  ArenaScope sc(dev_.arena());
  const int nau = aux_.nsph;
  if (direct_) {
    double* craw = dev_.arena().alloc<double>(nau);
    direct_craw(d, craw);
    minv_vec(craw, c_raw);
    return;
  }
  double* cw = dev_.arena().alloc<double>(nau);
  fit_coeffs(d, cw);
  gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, cw, nau, 0.0, c_raw, nau);
}

void GtoDf::aux_j_from_coeffs(const double* c_raw, const double* c_w, double* j) {
  ArenaScope sc(dev_.arena());
  if (direct_) {
    direct_j(c_raw, j);
    return;
  }
  const i64 ns = orb_.nsph, np = npair_;
  const int nau = naux_eff_;
  double* jp = dev_.arena().alloc<double>(np);
  if (nd_ == nau) {
    gemm(dev_, 'N', 'N', static_cast<int>(np), 1, nau, 1.0, b_, static_cast<int>(np), c_w, nau, 0.0, jp,
         static_cast<int>(np));
  } else {
    if (nd_ > 0) {
      gemm(dev_, 'N', 'N', static_cast<int>(np), 1, nd_, 1.0, b_, static_cast<int>(np), c_w, nd_, 0.0, jp,
           static_cast<int>(np));
    } else {
      dev_.zero(jp, static_cast<std::size_t>(np) * sizeof(double));
    }
    for (int p0 = nd_; p0 < nau; p0 += pblk_) {
      const int pb = std::min(pblk_, nau - p0);
      const double* blk = stage_[0] ? stage_block(p0, pb) : bcol(p0);
      gemm(dev_, 'N', 'N', static_cast<int>(np), 1, pb, 1.0, blk, static_cast<int>(np), c_w + p0, pb, 1.0, jp,
           static_cast<int>(np));
      if (stage_[0]) release_block(blk);
    }
  }
  parallel_for(dev_, ns * ns, [=] __device__(i64 i) { j[i] = jp[pair_index(i % ns, i / ns, ns)]; });
}

void GtoDf::coulomb(const double* d, double* j) {
  ArenaScope sc(dev_.arena());
  if (direct_) {
    double* craw = dev_.arena().alloc<double>(aux_.nsph);
    double* c = dev_.arena().alloc<double>(aux_.nsph);
    direct_craw(d, craw);
    minv_vec(craw, c);
    direct_j(c, j);
    return;
  }
  const i64 ns = orb_.nsph, np = npair_;
  const int nau = naux_eff_;
  double* c = dev_.arena().alloc<double>(nau);
  double* jp = dev_.arena().alloc<double>(np);
  if (nd_ == nau) {
    fit_coeffs(d, c);
    gemm(dev_, 'N', 'N', static_cast<int>(np), 1, nau, 1.0, b_, static_cast<int>(np), c, nau, 0.0, jp,
         static_cast<int>(np));
  } else {
    // one pass over each host block: c_P = B_P^T dp, J += B_P c_P (the fit is per auxiliary function)
    double* dp = dev_.arena().alloc<double>(np);
    parallel_for(dev_, ns * ns, [=] __device__(i64 i) {
      const i64 m = i % ns, n = i / ns;
      if (m < n) return;
      dp[pair_index(m, n, ns)] = m == n ? d[i] : d[i] + d[n + m * ns];
    });
    if (nd_ > 0) {
      gemm(dev_, 'T', 'N', nd_, 1, static_cast<int>(np), 1.0, b_, static_cast<int>(np), dp, static_cast<int>(np),
           0.0, c, nd_);
      gemm(dev_, 'N', 'N', static_cast<int>(np), 1, nd_, 1.0, b_, static_cast<int>(np), c, nd_, 0.0, jp,
           static_cast<int>(np));
    }
    for (int p0 = nd_; p0 < nau; p0 += pblk_) {
      const int pb = std::min(pblk_, nau - p0);
      const double* blk = stage_[0] ? stage_block(p0, pb) : bcol(p0);
      gemm(dev_, 'T', 'N', pb, 1, static_cast<int>(np), 1.0, blk, static_cast<int>(np), dp, static_cast<int>(np),
           0.0, c + p0, pb);
      gemm(dev_, 'N', 'N', static_cast<int>(np), 1, pb, 1.0, blk, static_cast<int>(np), c + p0, pb,
           p0 == 0 ? 0.0 : 1.0, jp, static_cast<int>(np));
      if (stage_[0]) release_block(blk);
    }
  }
  parallel_for(dev_, ns * ns, [=] __device__(i64 i) { j[i] = jp[pair_index(i % ns, i / ns, ns)]; });
}

void GtoDf::exchange(const double* x, const double* y, int ncol, double* k) {
  if (direct_) return direct_exchange(x, 1, y, ncol, k, true);
  if (k_single_) return exchange_single(x, y, ncol, k);
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = naux_eff_;
  const i64 ub = static_cast<i64>(ns) * pblk_;  // rows of one unpacked block: (m, p)
  double* u = ar.alloc<double>(ub * ns);
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, room / (4 * ub))));  // half: gemm_f64 work
  double* bx = ar.alloc<double>(ub * cc);
  double* by = (x == y) ? bx : ar.alloc<double>(ub * cc);
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0);
    const int rows = ns * pb;
    unpack(p0, pb, u);
    for (int i0 = 0; i0 < ncol; i0 += cc) {
      const int nc = std::min(cc, ncol - i0);
      // (B X)[m + p nao, i]; as an nao x (pb nc) matrix its columns are (p, i)
      gemm(dev_, 'N', 'N', rows, nc, ns, 1.0, u, rows, x + static_cast<i64>(i0) * ns, ns, 0.0, bx, rows);
      if (y != x) gemm(dev_, 'N', 'N', rows, nc, ns, 1.0, u, rows, y + static_cast<i64>(i0) * ns, ns, 0.0, by, rows);
      gemm(dev_, 'N', 'T', ns, ns, pb * nc, 1.0, bx, ns, by, ns, 1.0, k, ns);
    }
  }
}

void GtoDf::mo_ov_tensor(const double* co, int nocc, const double* cv, int nvirt, double* bia) const {
  LDFT_REQUIRE(!direct_, "gto: mo_ov_tensor requires stored B (not direct mode)");
  if (nocc <= 0 || nvirt <= 0) return;
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = naux_eff_;
  const i64 ub = static_cast<i64>(ns) * pblk_;
  double* u = ar.alloc<double>(ub * ns);
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const i64 per_o = static_cast<i64>(ns + nvirt) * pblk_;
  const int cc = static_cast<int>(std::min<i64>(nocc, std::max<i64>(1, room / (2 * per_o))));
  double* bx = ar.alloc<double>(ub * cc);
  double* z = ar.alloc<double>(static_cast<i64>(nvirt) * pblk_ * cc);
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0);
    const int rows = ns * pb;
    unpack(p0, pb, u);
    for (int i0 = 0; i0 < nocc; i0 += cc) {
      const int nc = std::min(cc, nocc - i0);
      gemm(dev_, 'N', 'N', rows, nc, ns, 1.0, u, rows, co + static_cast<i64>(i0) * ns, ns, 0.0, bx, rows);
      gemm(dev_, 'T', 'N', nvirt, pb * nc, ns, 1.0, cv, ns, bx, ns, 0.0, z, nvirt);
      const i64 tot = static_cast<i64>(nvirt) * pb * nc;
      const double* zp = z;
      double* out = bia;
      parallel_for(dev_, tot, [=] __device__(i64 idx) {
        const i64 a = idx % nvirt;
        const i64 q = idx / nvirt;
        const i64 p = q % pb;
        const i64 i = q / pb;
        out[(p0 + p) + static_cast<i64>(nau) * (a + static_cast<i64>(nvirt) * (i0 + i))] = zp[idx];
      });
    }
  }
}

void GtoDf::mo_ov_tensor_f32(const double* co, int nocc, const double* cv, int nvirt, float* bia) const {
  LDFT_REQUIRE(!direct_, "gto: mo_ov_tensor_f32 requires stored B (not direct mode)");
  if (nocc <= 0 || nvirt <= 0) return;
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = naux_eff_;
  const i64 ub = static_cast<i64>(ns) * pblk_;
  float* u = ar.alloc<float>(ub * ns);
  float* cof = ar.alloc<float>(static_cast<i64>(ns) * nocc);
  float* cvf = ar.alloc<float>(static_cast<i64>(ns) * nvirt);
  parallel_for(dev_, static_cast<i64>(ns) * nocc, [=] __device__(i64 i) { cof[i] = static_cast<float>(co[i]); });
  parallel_for(dev_, static_cast<i64>(ns) * nvirt, [=] __device__(i64 i) { cvf[i] = static_cast<float>(cv[i]); });
  const i64 room = static_cast<i64>((ar.capacity() - ar.used()) / sizeof(float)) - 1024;
  const int cc = static_cast<int>(std::min<i64>(nocc, std::max<i64>(1, room / ub)));
  float* bx = ar.alloc<float>(ub * cc);
  const i64 stride = static_cast<i64>(nau) * nvirt;
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0);
    const int rows = ns * pb;
    const float* uu = ublock32(p0, pb, u);
    for (int i0 = 0; i0 < nocc; i0 += cc) {
      const int nc = std::min(cc, nocc - i0);
      gemm_batched(dev_, 'N', 'N', rows, nc, ns, 1.0f, uu, rows, 0, cof + static_cast<i64>(i0) * ns, ns, 0, 0.0f, bx,
                   rows, 0, 1);
      // Each occupied column of bx is an ns x pb matrix. Form bx_i^T Cv directly in
      // its strided P x a output slice, avoiding both temporary z and a scattered transpose.
      gemm_batched(dev_, 'T', 'N', pb, nvirt, ns, 1.0f, bx, ns, rows, cvf, ns, 0, 0.0f,
                   bia + p0 + stride * i0, nau, stride, nc);
    }
  }
}

void GtoDf::reserve_exchange_right(int ncol) {
  if (by_) return;
  if (direct_) {
    by_ = dev_.arena().alloc<double>(static_cast<i64>(orb_.nsph) * ncol);  // Y itself
  } else if (work_host_) {
    void* hp = nullptr;
    const std::size_t hb = static_cast<std::size_t>(orb_.nsph) * naux_eff_ * ncol * sizeof(double);
    if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
      throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) +
                               " GiB of host memory for the B Y cache");
    by_ = static_cast<double*>(hp);
    by_host_ = true;
  } else {
    by_ = dev_.arena().alloc<double>(static_cast<i64>(orb_.nsph) * naux_eff_ * ncol);
  }
  by_cap_ = ncol;
}

void GtoDf::set_exchange_right(const double* y, int ncol) {
  const int ns = orb_.nsph, nau = naux_eff_;
  const i64 blk = static_cast<i64>(ns) * nau;
  reserve_exchange_right(ncol);
  LDFT_REQUIRE(ncol <= by_cap_, "gto: exchange_right factor of " << ncol << " columns, room for " << by_cap_);
  by_cols_ = ncol;
  (void)blk;
  if (direct_) {
    dev_.copy(by_, y, static_cast<i64>(ns) * ncol * sizeof(double));
    return;
  }
  ArenaScope sc(dev_.arena());
  double* u = dev_.arena().alloc<double>(static_cast<i64>(ns) * pblk_ * ns);
  if (by_host_) {
    // each block into a device slot, then to the host on the copy stream (two slots alternate)
    ensure_pipe();
    auto cs = static_cast<gpuStream_t>(copy_stream_);
    double* sl[2];
    for (int i = 0; i < 2; ++i) {
      sl[i] = dev_.arena().alloc<double>(static_cast<i64>(ns) * pblk_ * ncol);
      LDFT_CUDA(gpuEventRecord(static_cast<gpuEvent_t>(pev_[i]), cs));
    }
    for (int p0 = 0, bi = 0; p0 < nau; p0 += pblk_, ++bi) {
      const int pb = std::min(pblk_, nau - p0), rows = ns * pb, si = bi & 1;
      unpack(p0, pb, u);
      LDFT_CUDA(gpuStreamWaitEvent(dev_.stream(), static_cast<gpuEvent_t>(pev_[si]), 0));
      gemm(dev_, 'N', 'N', rows, ncol, ns, 1.0, u, rows, y, ns, 0.0, sl[si], rows);
      LDFT_CUDA(gpuEventRecord(static_cast<gpuEvent_t>(pev_[2 + si]), dev_.stream()));
      LDFT_CUDA(gpuStreamWaitEvent(cs, static_cast<gpuEvent_t>(pev_[2 + si]), 0));
      LDFT_CUDA(gpuMemcpyAsync(by_ + static_cast<i64>(p0) * ns * ncol, sl[si],
                               static_cast<std::size_t>(rows) * ncol * sizeof(double), gpuMemcpyDeviceToHost, cs));
      LDFT_CUDA(gpuEventRecord(static_cast<gpuEvent_t>(pev_[si]), cs));
    }
    for (int i = 0; i < 2; ++i) LDFT_CUDA(gpuStreamWaitEvent(dev_.stream(), static_cast<gpuEvent_t>(pev_[i]), 0));
    return;
  }
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0), rows = ns * pb;
    unpack(p0, pb, u);
    gemm(dev_, 'N', 'N', rows, ncol, ns, 1.0, u, rows, y, ns, 0.0, by_ + static_cast<i64>(p0) * ns * ncol, rows);
  }
}

void GtoDf::exchange_right_single(const double* x, int nset, double* k) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int ns = orb_.nsph, nau = naux_eff_, nc = by_cols_;
  const i64 ub = static_cast<i64>(ns) * pblk_, nn = static_cast<i64>(ns) * ns;
  float* u = ar.alloc<float>(ub * ns);
  const i64 nx = static_cast<i64>(ns) * nc * nset;
  float* xf = ar.alloc<float>(nx);
  float* kf = ar.alloc<float>(nn);
  float* byb = ar.alloc<float>(ub * nc);  // one block's slice of B Y in FP32
  double* bys[2] = {nullptr, nullptr};
  if (by_host_) {
    ensure_pipe();
    for (int i = 0; i < 2; ++i) {
      bys[i] = ar.alloc<double>(ub * nc);
      by_used(i);
    }
    by_fetch_issue(0, bys[0], 0);
  }
  parallel_for(dev_, nx, [=] __device__(i64 i) { xf[i] = static_cast<float>(x[i]); });
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 4 - 1024;
  const int sb = static_cast<int>(std::min<i64>(nset, std::max<i64>(1, room / (ub * nc))));
  float* bx = ar.alloc<float>(ub * nc * sb);
  dev_.zero(k, nset * nn * sizeof(double));
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0), rows = ns * pb;
    const int bi = p0 / pblk_;
    if (by_host_ && p0 + pblk_ < nau) by_fetch_issue(p0 + pblk_, bys[(bi + 1) & 1], (bi + 1) & 1);
    const float* uu = ublock32(p0, pb, u);
    {
      const double* src = by_host_ ? by_fetch_wait(bys[bi & 1], bi & 1) : by_ + static_cast<i64>(p0) * ns * nc;
      float* dst = byb;
      parallel_for(dev_, static_cast<i64>(rows) * nc, [=] __device__(i64 i) { dst[i] = static_cast<float>(src[i]); });
      if (by_host_) by_used(bi & 1);
    }
    for (int s0 = 0; s0 < nset; s0 += sb) {
      const int m = std::min(sb, nset - s0);
      gemm_batched(dev_, 'N', 'N', rows, nc * m, ns, 1.0f, uu, rows, 0, xf + static_cast<i64>(s0) * nc * ns, ns, 0,
                   0.0f, bx, rows, 0, 1);
      for (int s = 0; s < m; ++s) {
        gemm_batched(dev_, 'N', 'T', ns, ns, pb * nc, 1.0f, bx + s * static_cast<i64>(rows) * nc, ns, 0, byb, ns, 0,
                     0.0f, kf, ns, 0, 1);
        const float* kk = kf;
        double* ks = k + (s0 + s) * nn;
        parallel_for(dev_, nn, [=] __device__(i64 i) { ks[i] += static_cast<double>(kk[i]); });
      }
    }
  }
}

void GtoDf::exchange_right(const double* x, int nset, double* k, bool anti) {
  LDFT_REQUIRE(by_ && by_cols_ > 0, "gto: exchange_right without set_exchange_right");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  if (direct_) {
    direct_exchange(x, nset, by_, by_cols_, k, false);
  } else if (k_single_) {
    exchange_right_single(x, nset, k);
  } else {
  const int ns = orb_.nsph, nau = naux_eff_, nc = by_cols_;
  const i64 ub = static_cast<i64>(ns) * pblk_, nn = static_cast<i64>(ns) * ns;
  double* u = ar.alloc<double>(ub * ns);
  double* bys[2] = {nullptr, nullptr};
  if (by_host_) {
    ensure_pipe();
    for (int i = 0; i < 2; ++i) {
      bys[i] = ar.alloc<double>(ub * nc);
      by_used(i);
    }
    by_fetch_issue(0, bys[0], 0);
  }
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const int sb = static_cast<int>(std::min<i64>(nset, std::max<i64>(1, room / (2 * ub * nc))));  // gemm_f64 work
  double* bx = ar.alloc<double>(ub * nc * sb);
  dev_.zero(k, nset * nn * sizeof(double));
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0), rows = ns * pb;
    const int bi = p0 / pblk_;
    if (by_host_ && p0 + pblk_ < nau) by_fetch_issue(p0 + pblk_, bys[(bi + 1) & 1], (bi + 1) & 1);
    unpack(p0, pb, u);
    const double* byb = by_host_ ? by_fetch_wait(bys[bi & 1], bi & 1) : by_ + static_cast<i64>(p0) * ns * nc;
    for (int s0 = 0; s0 < nset; s0 += sb) {
      const int m = std::min(sb, nset - s0);
      gemm(dev_, 'N', 'N', rows, nc * m, ns, 1.0, u, rows, x + static_cast<i64>(s0) * nc * ns, ns, 0.0, bx, rows);
      for (int s = 0; s < m; ++s)
        gemm(dev_, 'N', 'T', ns, ns, pb * nc, 1.0, bx + s * static_cast<i64>(rows) * nc, ns, byb, ns, 1.0,
             k + (s0 + s) * nn, ns);
    }
    if (by_host_) by_used(bi & 1);
  }
  }
  if (!anti) return;
  const int ns = orb_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  double* kk = k;
  parallel_for(dev_, nset * nn, [=] __device__(i64 i) {
    const i64 b = i / nn, j = i % nn, r = j % ns, q = j / ns;
    if (r >= q) return;
    const i64 t = b * nn + q + r * ns;
    const double a = kk[i], c = kk[t];
    kk[i] = a - c;
    kk[t] = c - a;
  });
  parallel_for(dev_, nset * static_cast<i64>(ns), [=] __device__(i64 i) {
    const i64 b = i / ns, r = i % ns;
    kk[b * nn + r + r * ns] = 0.0;
  });
}

int GtoDf::max_block_shells(int cmax) const {
  int most = 1;
  for (int a0 = 0; a0 < aux_.nshell;) {
    int a1 = a0, cb = 0;
    while (a1 < aux_.nshell && cb + ncart(aux_h_.shells[a1].l) <= cmax) cb += ncart(aux_h_.shells[a1++].l);
    a1 = std::max(a1, a0 + 1);
    most = std::max(most, a1 - a0);
    a0 = a1;
  }
  return most;
}

int GtoDf::block_triples(int s0, int s1, std::vector<Triple>& tr, int lmax, bool two_center_only) const {
  const int np = static_cast<int>(pairs_.size());
  // GIAO: (R_m - R_n) x (m r n|P) vanishes for both shells on one atom, so those pairs are skipped
  auto keep = [&](int i) {
    if (!two_center_only) return true;
    const Shell &A = orb_h_.shells[pairs_[i].first], &B = orb_h_.shells[pairs_[i].second];
    return A.center[0] != B.center[0] || A.center[1] != B.center[1] || A.center[2] != B.center[2];
  };
  auto nsm = [&](int c) {
    const int lc = aux_h_.shells[c].l;
    return lc <= lmax ? pair_upto_[lmax - lc] : 0;
  };
  tr.resize(static_cast<std::size_t>(np) * (s1 - s0));
  std::size_t q = 0;
  for (int c = s0; c < s1; ++c) {
    const int cc = orb_.nshell + c, n = nsm(c);
    for (int i = 0; i < n; ++i)
      if (keep(i)) tr[q++] = {pairs_[i].first, pairs_[i].second, cc};
  }
  const int nsmall = static_cast<int>(q);
  for (int c = s0; c < s1; ++c) {
    const int cc = orb_.nshell + c;
    for (int i = nsm(c); i < np; ++i)
      if (keep(i)) tr[q++] = {pairs_[i].first, pairs_[i].second, cc};
  }
  tr.resize(q);
  return nsmall;
}

void GtoDf::giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                    double* vk, const double* c_ext_far) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "giao_jk");
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph, neff = naux_eff_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const bool do_j = (vj != nullptr);
  const bool do_k = (vk != nullptr && co != nullptr && nocc > 0);
  const i64 sbc = do_k ? static_cast<i64>(ns) * nocc : 0;
  if (vj) dev_.zero(vj, 3 * nn * sizeof(double));
  if (vk) dev_.zero(vk, 3 * nn * sizeof(double));
  if (!do_j && !do_k) return;
  if (neff < nau) LDFT_REQUIRE(!direct_ && !work_host_, "gto: compressed GIAO JK requires stored on-device DF");
  if (neff == 0 && !c_ext_far) return;
  // c_fit = M^-1 (P|D) - c_ext_far (raw spherical aux basis); BC'_P = sum_R W_RP B_R Co
  double* cfit = do_j ? ar.alloc<double>(nau) : nullptr;
  if (do_j) {
    if (d && neff > 0) {
      double* cw = ar.alloc<double>(neff);
      fit_coeffs(d, cw);
      gemm(dev_, 'N', 'N', nau, 1, neff, 1.0, w_, nau, cw, neff, 0.0, cfit, nau);  // w_ = W^T: c_fit = W^T (B^T vec D)
    } else {
      dev_.zero(cfit, nau * sizeof(double));
    }
    if (c_ext_far) {
      double* cf = cfit;
      const double* ce = c_ext_far;
      parallel_for(dev_, nau, [=] __device__(i64 i) { cf[i] -= ce[i]; });
    }
  }
  // BC' [m][o][P]: on the device, or (work_host_) in pinned host memory fetched per auxiliary block below
  struct Pinned {
    Device& dev;
    double* p = nullptr;
    ~Pinned() {
      if (p) {
        gpuStreamSynchronize(dev.stream());
        gpuFreeHost(p);
      }
    }
  } bch{dev_};
  double* bcp = (do_k && !work_host_) ? ar.alloc<double>(sbc * nau) : nullptr;
  if (do_k) {
    if (work_host_) {
      void* hp = nullptr;
      const std::size_t hb = static_cast<std::size_t>(sbc) * nau * sizeof(double);
      if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
        throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) + " GiB of host memory for BC'");
      bch.p = static_cast<double*>(hp);
      // occupied chunks: a = B Co_chunk [m][o][P], a W, to the host as columns o0 .. of [m][o][P]
      const double room = static_cast<double>(ar.capacity() - ar.used());
      int oc = static_cast<int>(std::min<double>(nocc, std::max(1.0, 0.3 * room / (8.0 * ns * nau))));
      if (const char* e = std::getenv("LOUPDFT_GTO_OCHUNK")) oc = std::max(1, std::min(oc, std::atoi(e)));  // tests
      for (int o0 = 0; o0 < nocc; o0 += oc) {
        ArenaScope s2(ar);
        const int oq = std::min(oc, nocc - o0);
        double* a = ar.alloc<double>(static_cast<i64>(ns) * oq * nau);
        co_aux(co + static_cast<i64>(o0) * ns, oq, a);
        mul_w(a, static_cast<i64>(ns) * oq, false);
        LDFT_CUDA(gpuMemcpy2DAsync(bch.p + static_cast<i64>(o0) * ns, sbc * sizeof(double), a,
                                   static_cast<std::size_t>(ns) * oq * sizeof(double),
                                   static_cast<std::size_t>(ns) * oq * sizeof(double), nau, gpuMemcpyDeviceToHost,
                                   dev_.stream()));
      }
    } else if (direct_) {
      ArenaScope s2(ar);
      co_aux(co, nocc, bcp);
      mul_w(bcp, sbc, false);
    } else {
      // per block of R: bcb = (B_R Co)[m, r, o], bwb[m + o ns + r ns nocc] its permutation, BC' += bwb W[R, :]
      if (neff == 0) {
        dev_.zero(bcp, sbc * nau * sizeof(double));
      } else {
        ArenaScope s2(ar);
        double* u = ar.alloc<double>(static_cast<i64>(ns) * pblk_ * ns);
        double* bcb = ar.alloc<double>(sbc * pblk_);
        // bwb gathers whole unpack blocks (up to 1 GiB) for each product with W: few products of large K
        const int kcap = std::min(neff, std::max(pblk_, static_cast<int>(kUnpackBytes / (8.0 * sbc)) / pblk_ * pblk_));
        double* bwb = ar.alloc<double>(sbc * kcap);
        int g0 = 0;  // first auxiliary function gathered in bwb
        for (int p0 = 0; p0 < neff; p0 += pblk_) {
          const int pb = std::min(pblk_, neff - p0), rows = ns * pb;
          unpack(p0, pb, u);
          gemm(dev_, 'N', 'N', rows, nocc, ns, 1.0, u, rows, co, ns, 0.0, bcb, rows);
          const double* bcc = bcb;
          double* bw = bwb + static_cast<i64>(p0 - g0) * sbc;
          const i64 rws = rows;
          parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
            const i64 m = i % ns, o = (i / ns) % nocc, r = i / sbc;
            bw[i] = bcc[m + r * ns + o * rws];
          });
          const int filled = p0 + pb - g0;
          if (p0 + pb == neff || filled + pblk_ > kcap) {
            // rows g0.. of W (= w_^T): op T on w_'s columns g0..
            gemm(dev_, 'N', 'T', static_cast<int>(sbc), nau, filled, 1.0, bwb, static_cast<int>(sbc),
                 w_ + static_cast<i64>(g0) * nau, nau, g0 == 0 ? 0.0 : 1.0, bcp, static_cast<int>(sbc));
            g0 = p0 + pb;
          }
        }
      }
    }
  }
  pt.mark("bcp");
  double* rn = ar.alloc<double>(3LL * ns);
  dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));
  // auxiliary blocks
  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn +
                              (do_k ? (2.5 * sbc + (bch.p ? 1.0 * sbc : 0.0)) : 0.0));  // + the fetched BC' block
  const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
  double* bslot = (do_k && bch.p) ? ar.alloc<double>(sbc * cmax) : nullptr;
  double* x = ar.alloc<double>(3LL * nco * nco * cmax);  // Cartesian (m r_d n|P)
  double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);    // transform temporary
  double* r = ar.alloc<double>(3 * nn * cmax);                        // (m r_d n|P)
  double* g = ar.alloc<double>(nn * cmax);                            // (g_x m n|P), then spherical aux
  double* gs = ar.alloc<double>(nn * cmax);
  double* gc = do_k ? ar.alloc<double>(sbc * cmax) : nullptr;
  double* gt = do_k ? ar.alloc<double>(sbc * cmax) : nullptr;  // -g_P Co: [n + p nao + o nao pb]
  // FP32 contraction (g_P Co and the K product): ~1e-7 relative per product, one-shot (no refinement)
  const char* f32e = std::getenv("LOUPDFT_GIAO_F32");
  const bool f32 = do_k && (f32e ? std::atoi(f32e) != 0 : kGiaoF32Default);
  float* cof = f32 ? ar.alloc<float>(sbc) : nullptr;
  float* bpf = f32 ? ar.alloc<float>(sbc * cmax) : nullptr;  // the block of BC' in FP32
  float* vkf = f32 ? ar.alloc<float>(nn) : nullptr;
  if (f32) {
    const double* cd = co;
    parallel_for(dev_, sbc, [=] __device__(i64 i) { cof[i] = static_cast<float>(cd[i]); });
  }
  const int nraw = orb_.nshell;
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(pairs_.size()) * max_block_shells(cmax) + 1);
  std::vector<Triple> tr;
  auto to_sph = [&](const double* cart, double* out, int cb) { orb_to_sph(cart, t, out, cb); };
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (GIAO)");
    const i64 sxc = static_cast<i64>(nco) * nco;
    const int nsmall = block_triples(s0, s1, tr, kSmallLR, giao_skip);
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    const i64 sblk = sxc * cmax;
    if (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
      for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, sxc * cb * sizeof(double));
    pt.mark("setup");
    double* const outs[4] = {nullptr, x - c0 * sxc, x + sblk - c0 * sxc, x + 2 * sblk - c0 * sxc};
    coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco, sxc,
                 true, nsmall, omega_);
    pt.mark("int3c");
    for (int dd = 0; dd < 3; ++dd) to_sph(x + dd * sblk, r + static_cast<i64>(dd) * nn * cmax, cb);
    int p0 = 0, p1 = 0;
    for (int s = 0; s < s1; ++s) {
      const int np = 2 * aux_h_.shells[s].l + 1;
      if (s < s0) p0 += np;
      p1 += np;
    }
    if (aux_.nsph == aux_.ncart) {
      p0 = c0;
      p1 = c0 + cb;
    }
    const int pb = p1 - p0;
    const double* bblk = nullptr;
    if (do_k) {
      if (bch.p)
        LDFT_CUDA(gpuMemcpyAsync(bslot, bch.p + static_cast<i64>(p0) * sbc,
                                 static_cast<std::size_t>(sbc) * pb * sizeof(double), gpuMemcpyHostToDevice,
                                 dev_.stream()));
      bblk = bch.p ? bslot : bcp + static_cast<i64>(p0) * sbc;
      if (f32) {
        const double* bsrc = bblk;
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) { bpf[i] = static_cast<float>(bsrc[i]); });
      }
    }
    pt.mark("r_to_sph");
    for (int xx = 0; xx < 3; ++xx) {
      const int y = (xx + 1) % 3, zc = (xx + 2) % 3;
      const double* ry = r + static_cast<i64>(y) * nn * cmax;
      const double* rz = r + static_cast<i64>(zc) * nn * cmax;
      const double* R = rn;
      double* gg = g;
      parallel_for(dev_, nn * cb, [=] __device__(i64 i) {
        const i64 j = i % nn, mu = j % ns, nu = j / ns;
        const double dy = R[3 * mu + y] - R[3 * nu + y], dz = R[3 * mu + zc] - R[3 * nu + zc];
        gg[i] = -0.5 * (dy * rz[i] - dz * ry[i]);
      });
      pt.mark("c_g");
      sph_axis(aux_, p0, pb, c0, nn, 1, g, nn, 0, gs, nn, 0);
      pt.mark("c_sph");
      if (do_j) {
        gemm(dev_, 'N', 'N', static_cast<int>(nn), 1, pb, 1.0, gs, static_cast<int>(nn), cfit + p0, pb, 1.0,
             vj + static_cast<i64>(xx) * nn, static_cast<int>(nn));
        pt.mark("c_vj");
      }
      if (!do_k) continue;
      // g_P is antisymmetric in (m, n): g_P^T Co = -g_P Co, all P of the block in one tall product
      // (rows (n, p)): gt[n + p nao + o nao pb]
      const i64 rows = static_cast<i64>(ns) * pb;
      if (f32) {
        // g (free after sph_axis) holds g_P in FP32, gt the product, gc the permuted operand (all as float)
        float* gsf = reinterpret_cast<float*>(g);
        float* gtf = reinterpret_cast<float*>(gt);
        float* gcf = reinterpret_cast<float*>(gc);
        const double* gsd = gs;
        parallel_for(dev_, nn * pb, [=] __device__(i64 i) { gsf[i] = static_cast<float>(gsd[i]); });
        gemm_batched(dev_, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0f, gsf, ns, 0, cof, ns, 0, 0.0f, gtf,
                     static_cast<int>(rows), 0, 1);
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
          const i64 m = i % ns, o = (i / ns) % nocc, q = i / sbc;
          gcf[i] = -gtf[m + q * ns + o * rows];
        });
        pt.mark("c_gc");
        gemm_batched(dev_, 'N', 'T', ns, ns, nocc * pb, 2.0f, gcf, ns, 0, bpf, ns, 0, 0.0f, vkf, ns, 0, 1);
        double* vkx = vk + static_cast<i64>(xx) * nn;
        parallel_for(dev_, nn, [=] __device__(i64 i) { vkx[i] += static_cast<double>(vkf[i]); });
        pt.mark("c_vk");
      } else {
        gemm(dev_, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0, gs, ns, co, ns, 0.0, gt, static_cast<int>(rows));
        {
          const double* tt = gt;
          double* cc = gc;
          parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {  // i = m + o ns + p ns nocc
            const i64 m = i % ns, o = (i / ns) % nocc, q = i / sbc;
            cc[i] = -tt[m + q * ns + o * rows];
          });
        }
        pt.mark("c_gc");
        gemm(dev_, 'N', 'T', ns, ns, nocc * pb, 2.0, gc, ns, bblk, ns, 1.0,
             vk + static_cast<i64>(xx) * nn, ns);
        pt.mark("c_vk");
      }
    }
    pt.mark("contract");
    s0 = s1;
  }
  if (do_k) {
    // vk - vk^T
    double* tmp = ar.alloc<double>(3 * nn);
    dev_.copy(tmp, vk, 3 * nn * sizeof(double));
    const double* tp = tmp;
    parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
      const i64 k = i / nn, j = i % nn, a = j % ns, b = j / ns;
      vk[i] = tp[i] - tp[k * nn + a * ns + b];
    });
  }
}

void GtoDf::giao_mo_tensor(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                           double* g_out) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "giao_mo_tensor");
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph, neff = naux_eff_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 nlr = static_cast<i64>(nL) * nR;
  const i64 out_x = static_cast<i64>(neff) * nlr;
  if (out_x > 0) dev_.zero(g_out, 3 * out_x * sizeof(double));
  if (nL <= 0 || nR <= 0 || neff == 0) return;
  LDFT_REQUIRE(!direct_, "gto: giao_mo_tensor requires stored DF (not direct mode)");
  LDFT_REQUIRE(w_ != nullptr, "gto: giao_mo_tensor requires built fitting matrix W");
  double* rn = ar.alloc<double>(3LL * ns);
  dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));
  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn +
                              static_cast<double>(nL) * ns + 2.0 * static_cast<double>(nlr));
  const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
  double* x = ar.alloc<double>(3LL * nco * nco * cmax);
  double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
  double* r = ar.alloc<double>(3 * nn * cmax);
  double* g = ar.alloc<double>(nn * cmax);
  double* gs = ar.alloc<double>(nn * cmax);
  double* t1 = ar.alloc<double>(static_cast<i64>(nL) * ns * cmax);
  double* t2 = ar.alloc<double>(nlr * cmax);
  double* t2p = ar.alloc<double>(nlr * cmax);
  const int nraw = orb_.nshell;
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(pairs_.size()) * max_block_shells(cmax) + 1);
  std::vector<Triple> tr;
  auto to_sph = [&](const double* cart, double* out, int cb) { orb_to_sph(cart, t, out, cb); };
  int s0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (GIAO MO)");
    const i64 sxc = static_cast<i64>(nco) * nco;
    const int nsmall = block_triples(s0, s1, tr, kSmallLR, giao_skip);
    dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
    const i64 sblk = sxc * cmax;
    if (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
      for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, sxc * cb * sizeof(double));
    double* const outs[4] = {nullptr, x - c0 * sxc, x + sblk - c0 * sxc, x + 2 * sblk - c0 * sxc};
    coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco, sxc,
                 true, nsmall, omega_);
    for (int dd = 0; dd < 3; ++dd) to_sph(x + dd * sblk, r + static_cast<i64>(dd) * nn * cmax, cb);
    int p0 = 0, p1 = 0;
    for (int s = 0; s < s1; ++s) {
      const int np = 2 * aux_h_.shells[s].l + 1;
      if (s < s0) p0 += np;
      p1 += np;
    }
    if (aux_.nsph == aux_.ncart) {
      p0 = c0;
      p1 = c0 + cb;
    }
    const int pb = p1 - p0;
    for (int xx = 0; xx < 3; ++xx) {
      const int y = (xx + 1) % 3, zc = (xx + 2) % 3;
      const double* ry = r + static_cast<i64>(y) * nn * cmax;
      const double* rz = r + static_cast<i64>(zc) * nn * cmax;
      const double* R = rn;
      double* gg = g;
      // +1/2 [(R_mu - R_nu) x (mu r nu | P)]_x matches omega_mu^* omega_nu = chi_mu chi_nu + i B_x g_x
      parallel_for(dev_, nn * cb, [=] __device__(i64 i) {
        const i64 j = i % nn, mu = j % ns, nu = j / ns;
        const double dy = R[3 * mu + y] - R[3 * nu + y], dz = R[3 * mu + zc] - R[3 * nu + zc];
        gg[i] = 0.5 * (dy * rz[i] - dz * ry[i]);
      });
      sph_axis(aux_, p0, pb, c0, nn, 1, g, nn, 0, gs, nn, 0);
      // t1[l + nu * nL + p * (nL * ns)] = sum_mu cl[mu, l] * gs[mu, nu, p]
      gemm(dev_, 'T', 'N', nL, ns * pb, ns, 1.0, cl, ns, gs, ns, 0.0, t1, nL);
      // t2[l + r * nL + p * nlr] = sum_nu t1[l, nu, p] * cr[nu, r]
      gemm_batched(dev_, 'N', 'N', nL, nR, ns, 1.0, t1, nL, static_cast<i64>(nL) * ns, cr, ns, 0, 0.0, t2, nL, nlr, pb);
      // t2p[(r + l * nR) + p * nlr] = t2[l + r * nL + p * nlr]
      const double* s2 = t2;
      double* d2 = t2p;
      parallel_for(dev_, nlr * pb, [=] __device__(i64 idx) {
        const i64 p = idx / nlr;
        const i64 lr = idx % nlr;
        const i64 r_i = lr % nR;
        const i64 l_i = lr / nR;
        d2[idx] = s2[l_i + r_i * nL + p * nlr];
      });
      // g_out_x[R + neff * (r + l * nR)] += sum_p W[R, p0 + p] * t2p[(r + l * nR) + p * nlr]
      // w_ stores W^T column-major (nau x neff), so (w_ + p0)^T is W[:, p0:p0+pb] (neff x pb, lda = nau).
      gemm(dev_, 'T', 'T', neff, static_cast<int>(nlr), pb, 1.0, w_ + p0, nau, t2p, static_cast<int>(nlr), 1.0,
           g_out + static_cast<i64>(xx) * out_x, neff);
    }
    s0 = s1;
  }
}

// ---- copy-stream pipeline for the host B Y cache ----

void GtoDf::ensure_pipe() {
  if (!copy_stream_) {
    gpuStream_t cs;
    LDFT_CUDA(gpuStreamCreateWithFlags(&cs, gpuStreamNonBlocking));
    copy_stream_ = cs;
  }
  for (void*& e : pev_)
    if (!e) {
      gpuEvent_t ev;
      LDFT_CUDA(gpuEventCreateWithFlags(&ev, gpuEventDisableTiming));
      e = ev;
    }
}

void GtoDf::by_fetch_issue(int p0, double* slot, int s) {
  auto cs = static_cast<gpuStream_t>(copy_stream_);
  const int pb = std::min(pblk_, naux_eff_ - p0);
  const std::size_t bytes = static_cast<std::size_t>(orb_.nsph) * pb * by_cols_ * sizeof(double);
  LDFT_CUDA(gpuStreamWaitEvent(cs, static_cast<gpuEvent_t>(pev_[2 + s]), 0));
  LDFT_CUDA(gpuMemcpyAsync(slot, by_ + static_cast<i64>(p0) * orb_.nsph * by_cols_, bytes, gpuMemcpyHostToDevice, cs));
  LDFT_CUDA(gpuEventRecord(static_cast<gpuEvent_t>(pev_[s]), cs));
}

const double* GtoDf::by_fetch_wait(double* slot, int s) {
  LDFT_CUDA(gpuStreamWaitEvent(dev_.stream(), static_cast<gpuEvent_t>(pev_[s]), 0));
  return slot;
}

void GtoDf::by_used(int s) { LDFT_CUDA(gpuEventRecord(static_cast<gpuEvent_t>(pev_[2 + s]), dev_.stream())); }

// ---- M^-1 and half-transformed integrals (host BC', direct mode) ----

void GtoDf::copy_rows(const double* tmp, i64 m, double* a, i64 lda, int ncols) {
  parallel_for(dev_, m * ncols, [=] __device__(i64 i) { a[i % m + (i / m) * lda] = tmp[i]; });
}

void GtoDf::mul_w(double* a, i64 rows, bool wt) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int nau = aux_.nsph;
  const double room = static_cast<double>(ar.capacity() - ar.used());
  // a row chunk and its product (gemm_f64 work: about the same again plus W's slices)
  const i64 rc = std::min<i64>(rows, std::max<i64>(16, static_cast<i64>(std::min(2.68e8, 0.3 * room) / (8.0 * nau))));
  double* tmp = ar.alloc<double>(rc * nau);
  for (i64 r0 = 0; r0 < rows; r0 += rc) {
    const i64 m = std::min(rc, rows - r0);
    // w_ is W^T column-major: op N gives W^T, op T gives W
    gemm(dev_, 'N', wt ? 'N' : 'T', static_cast<int>(m), nau, nau, 1.0, a + r0, static_cast<int>(rows), w_, nau, 0.0,
         tmp, static_cast<int>(m));
    copy_rows(tmp, m, a + r0, rows, nau);
  }
}

void GtoDf::perm_block(const double* t, double* a, int p0, int pb, int oc) {
  const i64 ns = orb_.nsph, pbl = pb, ocl = oc, q0 = p0;
  parallel_for(dev_, ns * pbl * ocl, [=] __device__(i64 i) {
    const i64 m = i % ns, p = (i / ns) % pbl, o = i / (ns * pbl);
    a[m + o * ns + (q0 + p) * ns * ocl] = t[i];
  });
}

void GtoDf::co_aux(const double* co, int oc, double* a) {
  const int ns = orb_.nsph, nau = direct_ ? aux_.nsph : naux_eff_;
  if (direct_) {
    // (P|mn) co_no via the symmetry of (P|mn) in m, n: full^T co with rows (m, p)
    raw_pass("direct", 8.0 * ns * oc, [&](int p0, int pb, const double* full, double* t) {
      gemm(dev_, 'T', 'N', ns * pb, oc, ns, 1.0, full, ns, co, ns, 0.0, t, ns * pb);
      perm_block(t, a, p0, pb, oc);
    });
    mul_w(a, static_cast<i64>(ns) * oc, true);  // B co = W (P|mn) co
    return;
  }
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  double* u = ar.alloc<double>(static_cast<i64>(ns) * pblk_ * ns);
  double* t = ar.alloc<double>(static_cast<i64>(ns) * pblk_ * oc);
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0), rows = ns * pb;
    unpack(p0, pb, u);
    gemm(dev_, 'N', 'N', rows, oc, ns, 1.0, u, rows, co, ns, 0.0, t, rows);
    perm_block(t, a, p0, pb, oc);
  }
}

void GtoDf::direct_craw(const double* d, double* craw) {
  const int nn = orb_.nsph * orb_.nsph;
  raw_pass("direct", 0.0, [&](int p0, int pb, const double* full, double*) {
    gemm(dev_, 'T', 'N', pb, 1, nn, 1.0, full, nn, d, nn, 0.0, craw + p0, pb);
  });
}

void GtoDf::minv_vec(const double* craw, double* c) {
  ArenaScope sc(dev_.arena());
  const int nau = aux_.nsph;
  double* v = dev_.arena().alloc<double>(nau);
  gemm(dev_, 'T', 'N', nau, 1, nau, 1.0, w_, nau, craw, nau, 0.0, v, nau);  // W c_raw
  gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, w_, nau, v, nau, 0.0, c, nau);     // W^T (W c_raw)
}

void GtoDf::direct_j(const double* c, double* j) {
  const int nn = orb_.nsph * orb_.nsph;
  dev_.zero(j, static_cast<std::size_t>(nn) * sizeof(double));
  raw_pass("direct", 0.0, [&](int p0, int pb, const double* full, double*) {
    gemm(dev_, 'N', 'N', nn, 1, pb, 1.0, full, nn, c + p0, pb, 1.0, j, nn);
  });
}

void GtoDf::direct_exchange(const double* x, int nset, const double* y, int ncol, double* k, bool add) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "direct_k");
  const int ns = orb_.nsph, nau = aux_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  if (!add) dev_.zero(k, nset * nn * sizeof(double));
  const bool sym = nset == 1 && x == y;
  const int narr = sym ? 1 : nset + 1;
  // the half-transformed arrays (narr x nao oc naux); the rest for the integral pass and gemm_f64 work
  const double room = static_cast<double>(ar.capacity() - ar.used());
  int oc = static_cast<int>(std::min<double>(ncol, std::max(1.0, 0.4 * room / (8.0 * ns * nau * narr))));
  if (const char* e = std::getenv("LOUPDFT_GTO_OCHUNK")) oc = std::max(1, std::min(oc, std::atoi(e)));  // tests
  std::vector<double*> arr(narr);
  for (auto& q : arr) q = ar.alloc<double>(static_cast<i64>(ns) * oc * nau);
  for (int o0 = 0; o0 < ncol; o0 += oc) {
    const int oq = std::min(oc, ncol - o0);
    const bool want_c = dj_active_ && !dj_have_c_;
    pt.mark("other");
    raw_pass("direct", 8.0 * ns * oq, [&](int p0, int pb, const double* full, double* t) {
      const int rows = ns * pb;
      for (int q = 0; q < narr; ++q) {
        const double* src = (sym || q == nset) ? y + static_cast<i64>(o0) * ns
                                               : x + (static_cast<i64>(q) * ncol + o0) * ns;
        gemm(dev_, 'T', 'N', rows, oq, ns, 1.0, full, ns, src, ns, 0.0, t, rows);
        perm_block(t, arr[q], p0, pb, oq);
      }
      if (want_c)
        gemm(dev_, 'T', 'N', pb, 1, static_cast<int>(nn), 1.0, full, static_cast<int>(nn), dj_d_,
             static_cast<int>(nn), 0.0, dj_c_ + p0, pb);
    });
    if (want_c) dj_have_c_ = true;
    pt.mark("pass");
    const i64 rows = static_cast<i64>(ns) * oq;
    double* z = arr[sym ? 0 : nset];
    mul_w(z, rows, true);              // B Y (sym: B X)
    if (!sym) mul_w(z, rows, false);   // M^-1 applied: W^T B Y in the auxiliary index
    pt.mark("mul_w");
    // k_s += A_s Z^T over (o, P), P in chunks (gemm_f64 work ~ one operand)
    const int pc = static_cast<int>(std::max<i64>(1, std::min<i64>(nau, static_cast<i64>(2.68e8 / (8.0 * rows)))));
    for (int q0 = 0; q0 < nau; q0 += pc) {
      const int nq = std::min(pc, nau - q0);
      for (int s = 0; s < nset; ++s)
        gemm(dev_, 'N', 'T', ns, ns, oq * nq, 1.0, arr[sym ? 0 : s] + q0 * rows, ns, z + q0 * rows, ns, 1.0,
             k + s * nn, ns);
    }
    pt.mark("k");
  }
}

// ---- exchange with localized occupied orbitals ----

void GtoDf::exchange_local(const double* l, int nocc, const std::vector<int>& noff, const std::vector<int>& nidx,
                           const std::vector<int>& ooff, double* k) {
  LDFT_REQUIRE(!direct_ && nd_ == naux_eff_, "gto: localized exchange needs B stored on the device");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "klocal");
  const int ns = orb_.nsph, nau = naux_eff_, ng = static_cast<int>(ooff.size()) - 1;
  const i64 nn = static_cast<i64>(ns) * ns;
  if (ng <= 0 || nocc <= 0) {
    dev_.zero(k, nn * sizeof(double));
    return;
  }
  // AO -> shell, shell -> AO range, shell pair partners (the screened pair list)
  const bool cart = orb_.nsph == orb_.ncart;
  std::vector<int> sh_first(orb_h_.shells.size() + 1, 0), ao_shell(ns);
  for (std::size_t q = 0; q < orb_h_.shells.size(); ++q) {
    const int l_ = orb_h_.shells[q].l;
    sh_first[q + 1] = sh_first[q] + (cart ? ncart(l_) : 2 * l_ + 1);
    for (int m = sh_first[q]; m < sh_first[q + 1]; ++m) ao_shell[m] = static_cast<int>(q);
  }
  std::vector<std::vector<int>> partner(orb_h_.shells.size());
  for (const auto& ab : pairs_) {
    partner[ab.first].push_back(ab.second);
    if (ab.first != ab.second) partner[ab.second].push_back(ab.first);
  }
  // per group: M_g = AOs of the shells paired with the domain's shells
  std::vector<int> moff(1, 0), midx;
  int mmax = 1, nmax = 1, omax = 1;
  std::vector<char> mark(orb_h_.shells.size());
  for (int g = 0; g < ng; ++g) {
    std::fill(mark.begin(), mark.end(), 0);
    for (int j = noff[g]; j < noff[g + 1]; ++j)
      for (int t : partner[ao_shell[nidx[j]]]) mark[t] = 1;
    for (std::size_t q = 0; q < mark.size(); ++q)
      if (mark[q])
        for (int m = sh_first[q]; m < sh_first[q + 1]; ++m) midx.push_back(m);
    moff.push_back(static_cast<int>(midx.size()));
    mmax = std::max(mmax, moff[g + 1] - moff[g]);
    nmax = std::max(nmax, noff[g + 1] - noff[g]);
    omax = std::max(omax, ooff[g + 1] - ooff[g]);
  }
  int* d_m = ar.alloc<int>(midx.size() + 1);
  int* d_n = ar.alloc<int>(nidx.size() + 1);
  if (!midx.empty()) dev_.upload(d_m, midx.data(), midx.size() * sizeof(int));
  if (!nidx.empty()) dev_.upload(d_n, nidx.data(), nidx.size() * sizeof(int));
  std::vector<i64> kgoff(ng + 1, 0), lgoff(ng + 1, 0);
  for (int g = 0; g < ng; ++g) {
    const i64 nm = moff[g + 1] - moff[g];
    kgoff[g + 1] = kgoff[g] + nm * nm;
    lgoff[g + 1] = lgoff[g] + static_cast<i64>(noff[g + 1] - noff[g]) * (ooff[g + 1] - ooff[g]);
  }
  double* kg = ar.alloc<double>(kgoff[ng]);
  dev_.zero(kg, kgoff[ng] * sizeof(double));
  const bool f32 = k_single_;
  const i64 ub = static_cast<i64>(ns) * pblk_;
  double* lgd = f32 ? nullptr : ar.alloc<double>(lgoff[ng]);
  float* lgf = f32 ? ar.alloc<float>(lgoff[ng]) : nullptr;
  for (int g = 0; g < ng; ++g) {
    const int nb = noff[g + 1] - noff[g], og = ooff[g + 1] - ooff[g];
    const i64 n = static_cast<i64>(nb) * og;
    if (n == 0) continue;
    if (f32)
      local_lgather_k<float><<<grid_for(n), 256, 0, dev_.stream()>>>(l, ns, ooff[g], og, d_n + noff[g], nb, lgf + lgoff[g]);
    else
      local_lgather_k<double><<<grid_for(n), 256, 0, dev_.stream()>>>(l, ns, ooff[g], og, d_n + noff[g], nb, lgd + lgoff[g]);
    LDFT_CUDA(gpuGetLastError());
  }
  const i64 ugn = static_cast<i64>(mmax) * pblk_ * nmax, tn = static_cast<i64>(mmax) * pblk_ * omax;
  double* u = f32 ? nullptr : ar.alloc<double>(ub * ns);
  float* uf = f32 ? ar.alloc<float>(ub * ns) : nullptr;
  double* ugd = f32 ? nullptr : ar.alloc<double>(ugn);
  float* ugf = f32 ? ar.alloc<float>(ugn) : nullptr;
  double* td = f32 ? nullptr : ar.alloc<double>(tn);
  float* tf = f32 ? ar.alloc<float>(tn) : nullptr;
  float* kf = f32 ? ar.alloc<float>(static_cast<i64>(mmax) * mmax) : nullptr;
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0);
    pt.mark("other");
    const float* uu = nullptr;
    if (f32) uu = ublock32(p0, pb, uf);
    else unpack(p0, pb, u);
    pt.mark("unpack");
    for (int g = 0; g < ng; ++g) {
      const int nm = moff[g + 1] - moff[g], nb = noff[g + 1] - noff[g], og = ooff[g + 1] - ooff[g];
      if (nm == 0 || nb == 0 || og == 0) continue;
      const i64 rows = static_cast<i64>(nm) * pb, n = rows * nb;
      if (f32) {
        local_gather_k<float><<<grid_for(n), 256, 0, dev_.stream()>>>(uu, ns, pb, d_m + moff[g], nm, d_n + noff[g], nb, ugf);
        LDFT_CUDA(gpuGetLastError());
        gemm_batched(dev_, 'N', 'N', static_cast<int>(rows), og, nb, 1.0f, ugf, static_cast<int>(rows), 0,
                     lgf + lgoff[g], nb, 0, 0.0f, tf, static_cast<int>(rows), 0, 1);
        gemm_batched(dev_, 'N', 'T', nm, nm, pb * og, 1.0f, tf, nm, 0, tf, nm, 0, 0.0f, kf, nm, 0, 1);
        local_addf_k<<<grid_for(static_cast<i64>(nm) * nm), 256, 0, dev_.stream()>>>(kf, static_cast<i64>(nm) * nm,
                                                                                    kg + kgoff[g]);
        LDFT_CUDA(gpuGetLastError());
      } else {
        local_gather_k<double><<<grid_for(n), 256, 0, dev_.stream()>>>(u, ns, pb, d_m + moff[g], nm, d_n + noff[g], nb, ugd);
        LDFT_CUDA(gpuGetLastError());
        gemm(dev_, 'N', 'N', static_cast<int>(rows), og, nb, 1.0, ugd, static_cast<int>(rows), lgd + lgoff[g], nb, 0.0,
             td, static_cast<int>(rows));
        gemm(dev_, 'N', 'T', nm, nm, pb * og, 1.0, td, nm, td, nm, 1.0, kg + kgoff[g], nm);
      }
    }
    pt.mark("groups");
  }
  dev_.zero(k, nn * sizeof(double));
  for (int g = 0; g < ng; ++g) {
    const int nm = moff[g + 1] - moff[g];
    if (nm == 0) continue;
    local_scatter_k<<<grid_for(static_cast<i64>(nm) * nm), 256, 0, dev_.stream()>>>(kg + kgoff[g], d_m + moff[g], nm, ns, k);
    LDFT_CUDA(gpuGetLastError());
  }
  (void)nocc;
}

namespace {
struct ScopedDfEmu {
  Device& dev;
  int prev_mode = 0;
  int prev_bits = 0;
  bool active = false;
  explicit ScopedDfEmu(Device& d) : dev(d) {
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
  ~ScopedDfEmu() {
#if LDFT_GEMM_EMULATION
    if (active && prev_mode == 0) dev.set_gemm_emulation(prev_mode, prev_bits);
#endif
  }
};

void nmr_df_gemm(Device& dev, bool use_direct, char ta, char tb, int m, int n, int k, double alpha, const double* a,
                 int lda, const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (use_direct || dev.fp64_ratio() < 16) {
    gemm_batched(dev, ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
    return;
  }
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
}  // namespace

void GtoDf::giao_k_mat(const double* dm, const std::vector<double>& centres, double* vk) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "giao_k_mat");
  ScopedDfEmu emu(dev_);
  const bool use_direct = emu.active;
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph, neff = naux_eff_;
  const i64 nn = static_cast<i64>(ns) * ns;
  dev_.zero(vk, 3 * nn * sizeof(double));
  if (ns == 0 || neff == 0 || !dm) return;
  LDFT_REQUIRE(!direct_ && !work_host_, "gto: giao_k_mat requires stored on-device DF");
  LDFT_REQUIRE(w_ != nullptr, "gto: giao_k_mat requires built fitting matrix W");

  double* rn = ar.alloc<double>(3LL * ns);
  dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));

  // Choose column chunk nc of M so BM' [nu, dc, P] leaves ample room for Phase 1 (B unpack) & Phase 2 (GIAO 3c).
  const std::size_t avail = ar.capacity() - ar.used();
  const double per_col_bm = 8.0 * static_cast<double>(ns) * nau;
  int nc = static_cast<int>(std::min<double>(ns, std::max(1.0, (0.55 * static_cast<double>(avail)) / per_col_bm)));
  const int max_l_cart = ncart(aux_h_.shells.empty() ? 0 : std::max_element(
      aux_h_.shells.begin(), aux_h_.shells.end(), [](const Shell& a, const Shell& b) { return a.l < b.l; })->l);
  const std::size_t min_giao_bytes = static_cast<std::size_t>(
      max_l_cart * 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 6.0 * nn)) + (384ULL << 20);
  if (avail > min_giao_bytes) {
    const int nc_safe = static_cast<int>(std::min<double>(
        ns, std::max(1.0, static_cast<double>(avail - min_giao_bytes) / per_col_bm)));
    nc = std::min(nc, nc_safe);
  }
  double* bcp = ar.alloc<double>(static_cast<i64>(ns) * nc * nau);

  const int nraw = orb_.nshell;
  std::vector<Triple> tr;

  for (int c0_col = 0; c0_col < ns; c0_col += nc) {
    const int len = std::min(nc, ns - c0_col);
    const i64 sbc = static_cast<i64>(ns) * len;
    // Phase 1: Build BM'[nu, dc, P] = sum_R W[R, P] (B_R M[:, c0_col:c0_col+len])[nu, dc] in its own ArenaScope.
    {
      ArenaScope s2(ar);
      const std::size_t r2 = ar.capacity() - ar.used();
      const std::size_t per_p = static_cast<std::size_t>(nn + 2LL * sbc) * sizeof(double);
      const int pstep = (nd_ >= neff)
                            ? std::min(pblk_, std::max(1, static_cast<int>((r2 / 3) / std::max<std::size_t>(per_p, 1))))
                            : pblk_;
      double* u = ar.alloc<double>(static_cast<i64>(ns) * pstep * ns);
      double* bcb = ar.alloc<double>(sbc * pstep);
      const std::size_t r3 = ar.capacity() - ar.used();
      int kcap = std::max(pstep, static_cast<int>(std::min<double>(kUnpackBytes, 0.35 * r3) / (8.0 * sbc)) / pstep * pstep);
      kcap = std::min(neff, std::max(pstep, kcap));
      double* bwb = ar.alloc<double>(sbc * kcap);
      int g0 = 0;
      for (int p0 = 0; p0 < neff; p0 += pstep) {
        const int pb = std::min(pstep, neff - p0), rows = ns * pb;
        unpack(p0, pb, u);
        nmr_df_gemm(dev_, use_direct, 'N', 'N', rows, len, ns, 1.0, u, rows, dm + static_cast<i64>(c0_col) * ns, ns,
                    0.0, bcb, rows);
        const double* bcc = bcb;
        double* bw = bwb + static_cast<i64>(p0 - g0) * sbc;
        const i64 rws = rows;
        parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
          const i64 m = i % ns, o = (i / ns) % len, q = i / sbc;
          bw[i] = bcc[m + q * ns + o * rws];
        });
        const int filled = p0 + pb - g0;
        if (p0 + pb == neff || filled + pstep > kcap) {
          nmr_df_gemm(dev_, use_direct, 'N', 'T', static_cast<int>(sbc), nau, filled, 1.0, bwb, static_cast<int>(sbc),
                      w_ + static_cast<i64>(g0) * nau, nau, g0 == 0 ? 0.0 : 1.0, bcp, static_cast<int>(sbc));
          g0 = p0 + pb;
        }
      }
    }
    // Phase 2: Single coulomb_3c_r pass in its own ArenaScope (u, bcb, bwb already freed).
    {
      ArenaScope s3(ar);
      const std::size_t room = ar.capacity() - ar.used();
      const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn +
                                  (len < ns ? static_cast<double>(ns) * len : 0.0));
      const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
      double* x = ar.alloc<double>(3LL * nco * nco * cmax);
      double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
      double* r = ar.alloc<double>(3 * nn * cmax);
      double* g = ar.alloc<double>(nn * cmax);
      double* gs = ar.alloc<double>(nn * cmax);
      double* gs_sub = (len < ns) ? ar.alloc<double>(sbc * cmax) : nullptr;
      Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(pairs_.size()) * max_block_shells(cmax) + 1);
      auto to_sph = [&](const double* cart, double* out, int cb) { orb_to_sph(cart, t, out, cb); };

      int s0 = 0;
      while (s0 < aux_.nshell) {
        const int c0 = aux_h_.shells[s0].cart;
        int s1 = s0, cb = 0;
        while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
        LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (giao_k_mat)");
        const i64 sxc = static_cast<i64>(nco) * nco;
        const int nsmall = block_triples(s0, s1, tr, kSmallLR, giao_skip);
        dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
        const i64 sblk = sxc * cmax;
        if (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
          for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, sxc * cb * sizeof(double));
        double* const outs[4] = {nullptr, x - c0 * sxc, x + sblk - c0 * sxc, x + 2 * sblk - c0 * sxc};
        coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco, sxc,
                     true, nsmall, omega_);
        for (int dd = 0; dd < 3; ++dd) to_sph(x + dd * sblk, r + static_cast<i64>(dd) * nn * cmax, cb);
        int p0 = 0, p1 = 0;
        for (int s = 0; s < s1; ++s) {
          const int np = 2 * aux_h_.shells[s].l + 1;
          if (s < s0) p0 += np;
          p1 += np;
        }
        if (aux_.nsph == aux_.ncart) {
          p0 = c0;
          p1 = c0 + cb;
        }
        const int pb = p1 - p0;
        const double* bblk = bcp + static_cast<i64>(p0) * sbc;
        for (int xx = 0; xx < 3; ++xx) {
          const int y = (xx + 1) % 3, zc = (xx + 2) % 3;
          const double* ry = r + static_cast<i64>(y) * nn * cmax;
          const double* rz = r + static_cast<i64>(zc) * nn * cmax;
          const double* R = rn;
          double* gg = g;
          parallel_for(dev_, nn * cb, [=] __device__(i64 i) {
            const i64 j = i % nn, mu = j % ns, nu = j / ns;
            const double dy = R[3 * mu + y] - R[3 * nu + y], dz = R[3 * mu + zc] - R[3 * nu + zc];
            gg[i] = -0.5 * (dy * rz[i] - dz * ry[i]);
          });
          sph_axis(aux_, p0, pb, c0, nn, 1, g, nn, 0, gs, nn, 0);
          const double* g_use = gs;
          if (len < ns) {
            const double* gsd = gs;
            double* gss = gs_sub;
            parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
              const i64 mu = i % ns;
              const i64 dc = (i / ns) % len;
              const i64 q = i / sbc;
              gss[i] = gsd[mu + (c0_col + dc) * ns + q * nn];
            });
            g_use = gs_sub;
          }
          // vk_xx[mu, nu] += sum_{dc, p} gs[mu, c0_col+dc, p] * BM'[nu, dc, p0+p]
          nmr_df_gemm(dev_, use_direct, 'N', 'T', ns, ns, len * pb, 1.0, g_use, ns, bblk, ns, 1.0,
                      vk + static_cast<i64>(xx) * nn, ns);
        }
        s0 = s1;
      }
    }
  }
  // Antisymmetrize vk <- vk - vk^T
  double* tmp = ar.alloc<double>(3 * nn);
  dev_.copy(tmp, vk, 3 * nn * sizeof(double));
  const double* tp = tmp;
  parallel_for(dev_, 3 * nn, [=] __device__(i64 i) {
    const i64 k = i / nn, j = i % nn, a = j % ns, b = j / ns;
    vk[i] = tp[i] - tp[k * nn + a * ns + b];
  });
}

void GtoDf::gamma_lagrangian_nmr(const double* co, int nocc, const double* co_act, int noc, const double* c_core,
                                 int ncore, const double* cv, int nv, const double* c1, const double* gam0,
                                 const double* gam1, const std::vector<double>& centres, double* l0_ai, double* l1_ai,
                                 double* l0_ic, double* l1_ic) {
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph, neff = naux_eff_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 n_ai = static_cast<i64>(nocc) * nv;
  const i64 n_ic = static_cast<i64>(ncore) * noc;
  if (n_ai > 0) {
    dev_.zero(l0_ai, static_cast<std::size_t>(n_ai) * sizeof(double));
    dev_.zero(l1_ai, static_cast<std::size_t>(3 * n_ai) * sizeof(double));
  }
  if (n_ic > 0) {
    dev_.zero(l0_ic, static_cast<std::size_t>(n_ic) * sizeof(double));
    dev_.zero(l1_ic, static_cast<std::size_t>(3 * n_ic) * sizeof(double));
  }
  if (neff == 0 || noc <= 0 || nv <= 0 || nocc <= 0) return;
  LDFT_REQUIRE(!direct_ && !work_host_, "gto: gamma_lagrangian_nmr requires stored on-device DF");
  LDFT_REQUIRE(w_ != nullptr, "gto: gamma_lagrangian_nmr requires built fitting matrix W");

  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "gamma_lagrangian_nmr");
  ScopedDfEmu emu(dev_);
  const bool use_direct = emu.active;

  const i64 n_gam = static_cast<i64>(neff) * noc * nv;
  const i64 n_q = static_cast<i64>(ns) * noc * neff;
  const i64 n_qraw = static_cast<i64>(ns) * noc * nau;
  const i64 n_boo = static_cast<i64>(noc) * neff * nocc;
  const i64 n_h = static_cast<i64>(ns) * noc;

  // Persistent results across Phase 1 (B unpack) and Phase 2 (single GIAO 3c integral pass)
  double* h_all = ar.alloc_zero<double>(4 * n_h);      // [H0, H1_B[0], H1_B[1], H1_B[2]] each ns x noc
  double* h1_giao = ar.alloc_zero<double>(3 * n_h);    // [H1_giao[0..2]] each ns x noc
  double* b0_oo = ar.alloc_zero<double>(n_boo);        // (noc * neff) x nocc col-major
  double* b1_oo = ar.alloc_zero<double>(3 * n_boo);    // 3 x ((noc * neff) x nocc) col-major
  double* q0_raw = ar.alloc<double>(n_qraw);           // (ns * noc) x nau col-major

  auto c1_o = [&](int x) { return c1 + static_cast<i64>(x) * nn; };
  auto c1_c = [&](int x) { return c1 + static_cast<i64>(x) * nn; };
  auto c1_act = [&](int x) { return c1 + static_cast<i64>(x) * nn + static_cast<i64>(ncore) * ns; };
  auto c1_v = [&](int x) { return c1 + static_cast<i64>(x) * nn + static_cast<i64>(nocc) * ns; };

  // Helper: Q = C (ns x nv) @ gam (nv x (noc * neff)) (chunked only on Ozaki fallback).
  auto q_gemm = [&](const double* mat_c, const double* gam, double alpha_g, double beta_g, double* q_dst) {
    if (use_direct || dev_.fp64_ratio() < 16) {
      nmr_df_gemm(dev_, use_direct, 'N', 'N', ns, noc * neff, nv, alpha_g, mat_c, ns, gam, nv, beta_g, q_dst, ns);
      return;
    }
    const int p_chunk = std::max(1, 8192 / std::max(noc, 1));
    for (int p0 = 0; p0 < neff; p0 += p_chunk) {
      const int pc = std::min(p_chunk, neff - p0);
      gemm(dev_, 'N', 'N', ns, noc * pc, nv, alpha_g, mat_c, ns, gam + static_cast<i64>(p0) * noc * nv, nv, beta_g,
           q_dst + static_cast<i64>(p0) * ns * noc, ns);
    }
  };

  // ---- Phase 1: Form Q0, Q1[0..2], transform Q0 -> Q0_raw, and do ONE unpack pass over B ----
  {
    ArenaScope sc1(ar);
    double* q0 = ar.alloc<double>(n_q);
    double* q1 = ar.alloc<double>(3 * n_q);
    q_gemm(cv, gam0, 1.0, 0.0, q0);
    for (int x = 0; x < 3; ++x) {
      q_gemm(c1_v(x), gam0, 1.0, 0.0, q1 + x * n_q);
      q_gemm(cv, gam1 + x * n_gam, -1.0, 1.0, q1 + x * n_q);
    }
    // Q0_raw[(nu + ns*i), Q_raw] = sum_P Q0[(nu + ns*i), P] * W[P, Q_raw] = Q0 @ w_^T
    nmr_df_gemm(dev_, use_direct, 'N', 'T', static_cast<int>(n_h), nau, neff, 1.0, q0, static_cast<int>(n_h), w_, nau,
                0.0, q0_raw, static_cast<int>(n_h));

    const std::size_t r1 = ar.capacity() - ar.used();
    const std::size_t per_p = static_cast<std::size_t>(2LL * nn + static_cast<i64>(ns) * (4 * noc + 2 * nocc) +
                                                       static_cast<i64>(noc) * nocc) *
                              sizeof(double);
    const int pstep = (nd_ >= neff)
                          ? std::min(pblk_, std::max(1, static_cast<int>((r1 / 2) / std::max<std::size_t>(per_p, 1))))
                          : pblk_;
    const i64 ub = static_cast<i64>(ns) * pstep;
    double* u = ar.alloc<double>(ub * ns);
    double* u_mnp = ar.alloc<double>(nn * pstep);
    double* q_blk = ar.alloc<double>(static_cast<i64>(ns) * pstep * 4 * noc);
    double* bx_o = ar.alloc<double>(ub * nocc);
    double* bx_c1o = ar.alloc<double>(ub * nocc);
    double* z_oo = ar.alloc<double>(static_cast<i64>(noc) * pstep * nocc);
    const i64 n_p_noc = static_cast<i64>(noc) * neff;

    for (int p0 = 0; p0 < neff; p0 += pstep) {
      const int pb = std::min(pstep, neff - p0);
      const int rows = ns * pb;
      unpack(p0, pb, u);
      // Transpose u[m + p*ns + n*ns*pb] -> u_mnp[m + n*ns + p*nn]
      const double* uu = u;
      double* um = u_mnp;
      parallel_for(dev_, nn * pb, [=] __device__(i64 idx) {
        const i64 p = idx / nn;
        const i64 mn = idx - p * nn;
        const i64 m = mn % ns;
        const i64 n = mn / ns;
        um[idx] = uu[m + p * ns + n * rows];
      });
      // Pack Q0 and Q1[0..2] for p in [p0, p0+pb) into q_blk[(nu + p*ns) + (ns*pb)*(i + noc*s)]
      const double* q0p = q0;
      const double* q1p = q1;
      double* qb = q_blk;
      const i64 r_blk = static_cast<i64>(ns) * pb;
      parallel_for(dev_, r_blk * 4 * noc, [=] __device__(i64 idx) {
        const i64 col = idx / r_blk;
        const i64 r = idx - col * r_blk;
        const i64 nu = r % ns;
        const i64 p = r / ns;
        const i64 i = col % noc;
        const i64 s = col / noc;
        const double* src = (s == 0) ? q0p : (q1p + (s - 1) * n_q);
        qb[idx] = src[nu + static_cast<i64>(ns) * (i + static_cast<i64>(noc) * (p0 + p))];
      });
      nmr_df_gemm(dev_, use_direct, 'N', 'N', ns, 4 * noc, static_cast<int>(r_blk), 1.0, u_mnp, ns, q_blk,
                  static_cast<int>(r_blk), 1.0, h_all, ns);

      // Term 1 B0_oo and orbital-rotation part of B1_oo reusing unpacked u
      nmr_df_gemm(dev_, use_direct, 'N', 'N', rows, nocc, ns, 1.0, u, rows, co, ns, 0.0, bx_o, rows);
      nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, pb * nocc, ns, 1.0, co_act, ns, bx_o, ns, 0.0, z_oo, noc);
      {
        const double* zp = z_oo;
        double* dst = b0_oo;
        parallel_for(dev_, static_cast<i64>(noc) * pb * nocc, [=] __device__(i64 idx) {
          const i64 j = idx % noc;
          const i64 r = idx / noc;
          const i64 p = r % pb;
          const i64 I = r / pb;
          dst[(j + static_cast<i64>(noc) * (p0 + p)) + n_p_noc * I] = zp[idx];
        });
      }
      for (int x = 0; x < 3; ++x) {
        nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, pb * nocc, ns, -1.0, c1_act(x), ns, bx_o, ns, 0.0, z_oo, noc);
        nmr_df_gemm(dev_, use_direct, 'N', 'N', rows, nocc, ns, 1.0, u, rows, c1_o(x), ns, 0.0, bx_c1o, rows);
        nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, pb * nocc, ns, 1.0, co_act, ns, bx_c1o, ns, 1.0, z_oo, noc);
        const double* zp = z_oo;
        double* dst = b1_oo + x * n_boo;
        parallel_for(dev_, static_cast<i64>(noc) * pb * nocc, [=] __device__(i64 idx) {
          const i64 j = idx % noc;
          const i64 r = idx / noc;
          const i64 p = r % pb;
          const i64 I = r / pb;
          dst[(j + static_cast<i64>(noc) * (p0 + p)) + n_p_noc * I] = zp[idx];
        });
      }
    }
  }  // Q0, Q1, u, u_mnp, q_blk freed before GIAO pass!

  // ---- Phase 2: ONE single coulomb_3c_r pass for BOTH H1_giao[0..2] AND G^x_{P, j I} ----
  {
    ArenaScope sc2(ar);
    const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
    const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
    const i64 nlr = static_cast<i64>(noc) * nocc;
    const i64 g1_stride = static_cast<i64>(neff) * nlr;
    double* g1_oo = ar.alloc_zero<double>(3 * g1_stride);
    double* rn = ar.alloc<double>(3LL * ns);
    dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));

    const std::size_t room = ar.capacity() - ar.used();
    const double per_c = 8.0 * (3.0 * nco * nco + static_cast<double>(nco) * ns + 5.0 * nn +
                                2.0 * static_cast<double>(noc) * ns + 2.0 * static_cast<double>(nlr));
    const int cmax = static_cast<int>(std::min<double>(2048.0, std::max(1.0, 0.45 * room / per_c)));
    double* x = ar.alloc<double>(3LL * nco * nco * cmax);
    double* t = ar.alloc<double>(static_cast<i64>(nco) * ns * cmax);
    double* r = ar.alloc<double>(3 * nn * cmax);
    double* g = ar.alloc<double>(nn * cmax);
    double* gs = ar.alloc<double>(nn * cmax);
    double* q_blk = ar.alloc<double>(static_cast<i64>(ns) * noc * cmax);
    double* t1 = ar.alloc<double>(static_cast<i64>(noc) * ns * cmax);
    double* t2 = ar.alloc<double>(nlr * cmax);
    double* t2p = ar.alloc<double>(nlr * cmax);
    const int nraw = orb_.nshell;
    Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(pairs_.size()) * max_block_shells(cmax) + 1);
    std::vector<Triple> tr;
    auto to_sph = [&](const double* cart, double* out, int cb) { orb_to_sph(cart, t, out, cb); };

    int s0 = 0;
    while (s0 < aux_.nshell) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0;
      while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
      LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell (gamma_lagrangian_nmr)");
      const i64 sxc = static_cast<i64>(nco) * nco;
      const int nsmall = block_triples(s0, s1, tr, kSmallLR, giao_skip);
      dev_.upload(d_tr, tr.data(), tr.size() * sizeof(Triple));
      const i64 sblk = sxc * cmax;
      if (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2)
        for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, sxc * cb * sizeof(double));
      double* const outs[4] = {nullptr, x - c0 * sxc, x + sblk - c0 * sxc, x + 2 * sblk - c0 * sxc};
      coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, static_cast<int>(tr.size()), outs, 1, nco, sxc,
                   true, nsmall, omega_);
      for (int dd = 0; dd < 3; ++dd) to_sph(x + dd * sblk, r + static_cast<i64>(dd) * nn * cmax, cb);
      int p0 = 0, p1 = 0;
      for (int s = 0; s < s1; ++s) {
        const int np = 2 * aux_h_.shells[s].l + 1;
        if (s < s0) p0 += np;
        p1 += np;
      }
      if (aux_.nsph == aux_.ncart) {
        p0 = c0;
        p1 = c0 + cb;
      }
      const int pb = p1 - p0;
      // Pack q0_raw[:, p0:p1] into q_blk[(nu + p*ns) + (ns*pb)*i] once for all 3 directions xx
      const i64 r_blk = static_cast<i64>(ns) * pb;
      {
        const double* qrp = q0_raw;
        double* qb = q_blk;
        parallel_for(dev_, r_blk * noc, [=] __device__(i64 idx) {
          const i64 i = idx / r_blk;
          const i64 rem = idx - i * r_blk;
          const i64 nu = rem % ns;
          const i64 p = rem / ns;
          qb[idx] = qrp[(nu + static_cast<i64>(ns) * i) + n_h * (p0 + p)];
        });
      }
      for (int xx = 0; xx < 3; ++xx) {
        const int y = (xx + 1) % 3, zc = (xx + 2) % 3;
        const double* ry = r + static_cast<i64>(y) * nn * cmax;
        const double* rz = r + static_cast<i64>(zc) * nn * cmax;
        const double* R = rn;
        double* gg = g;
        // +0.5 [(R_mu - R_nu) x (mu r nu | P)]_x matches giao_mo_tensor sign convention
        parallel_for(dev_, nn * cb, [=] __device__(i64 i) {
          const i64 j = i % nn, mu = j % ns, nu = j / ns;
          const double dy = R[3 * mu + y] - R[3 * nu + y], dz = R[3 * mu + zc] - R[3 * nu + zc];
          gg[i] = 0.5 * (dy * rz[i] - dz * ry[i]);
        });
        sph_axis(aux_, p0, pb, c0, nn, 1, g, nn, 0, gs, nn, 0);
        // Term 2+3: H1_giao[xx] += gs (ns x (ns*pb)) @ q_blk ((ns*pb) x noc)
        nmr_df_gemm(dev_, use_direct, 'N', 'N', ns, noc, static_cast<int>(r_blk), 1.0, gs, ns, q_blk,
                    static_cast<int>(r_blk), 1.0, h1_giao + xx * n_h, ns);
        // Term 1: G^xx_{P, j I}
        nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, ns * pb, ns, 1.0, co_act, ns, gs, ns, 0.0, t1, noc);
        gemm_batched(dev_, 'N', 'N', noc, nocc, ns, 1.0, t1, noc, static_cast<i64>(noc) * ns, co, ns, 0, 0.0, t2, noc,
                     nlr, pb);
        const double* s2 = t2;
        double* d2 = t2p;
        parallel_for(dev_, nlr * pb, [=] __device__(i64 idx) {
          const i64 p = idx / nlr;
          const i64 lr = idx - p * nlr;
          const i64 I = lr % nocc;
          const i64 j = lr / nocc;
          d2[idx] = s2[j + I * noc + p * nlr];
        });
        nmr_df_gemm(dev_, use_direct, 'T', 'T', neff, static_cast<int>(nlr), pb, 1.0, w_ + p0, nau, t2p,
                    static_cast<int>(nlr), 1.0, g1_oo + xx * g1_stride, neff);
      }
      s0 = s1;
    }

    // Add g1_oo[xx, P + neff*(I + nocc*j)] into b1_oo[xx, (j + noc*P) + (noc*neff)*I]
    const i64 n_p_noc = static_cast<i64>(noc) * neff;
    for (int xx = 0; xx < 3; ++xx) {
      const double* g1p = g1_oo + xx * g1_stride;
      double* b1p = b1_oo + xx * n_boo;
      parallel_for(dev_, n_boo, [=] __device__(i64 idx) {
        const i64 I = idx / n_p_noc;
        const i64 rem = idx - I * n_p_noc;
        const i64 j = rem % noc;
        const i64 P = rem / noc;
        b1p[idx] += g1p[P + static_cast<i64>(neff) * (I + static_cast<i64>(nocc) * j)];
      });
    }
  }

  // ---- Phase 3: Final MO contractions into l0_ai, l1_ai, l0_ic, l1_ic ----
  const double* h0 = h_all;
  double* h1_plus = h_all + n_h;  // h1_plus[x] <- H1_B[x] + H1_giao[x] in place
  parallel_for(dev_, 3 * n_h, [=] __device__(i64 i) { h1_plus[i] += h1_giao[i]; });

  const int n_p_noc_i = noc * neff;
  // 0th order: l0_ai (nocc x nv col-major) = -b0_oo^T @ gam0^T; l0_ai[ncore:nocc, :] += h0^T @ cv
  nmr_df_gemm(dev_, use_direct, 'T', 'T', nocc, nv, n_p_noc_i, -1.0, b0_oo, n_p_noc_i, gam0, nv, 0.0, l0_ai, nocc);
  nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, nv, ns, 1.0, h0, ns, cv, ns, 1.0, l0_ai + ncore, nocc);
  if (ncore > 0) {
    nmr_df_gemm(dev_, use_direct, 'T', 'N', ncore, noc, ns, -1.0, c_core, ns, h0, ns, 0.0, l0_ic, ncore);
  }
  // 1st order
  for (int x = 0; x < 3; ++x) {
    double* l1a = l1_ai + x * n_ai;
    const double* b1x = b1_oo + x * n_boo;
    const double* g1x = gam1 + x * n_gam;
    const double* h1x = h1_plus + x * n_h;
    nmr_df_gemm(dev_, use_direct, 'T', 'T', nocc, nv, n_p_noc_i, -1.0, b1x, n_p_noc_i, gam0, nv, 0.0, l1a, nocc);
    nmr_df_gemm(dev_, use_direct, 'T', 'T', nocc, nv, n_p_noc_i, +1.0, b0_oo, n_p_noc_i, g1x, nv, 1.0, l1a, nocc);
    nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, nv, ns, +1.0, h1x, ns, cv, ns, 1.0, l1a + ncore, nocc);
    nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, nv, ns, -1.0, h0, ns, c1_v(x), ns, 1.0, l1a + ncore, nocc);
    if (ncore > 0) {
      double* l1c = l1_ic + x * n_ic;
      nmr_df_gemm(dev_, use_direct, 'T', 'N', ncore, noc, ns, +1.0, c_core, ns, h1x, ns, 0.0, l1c, ncore);
      nmr_df_gemm(dev_, use_direct, 'T', 'N', ncore, noc, ns, -1.0, c1_c(x), ns, h0, ns, 1.0, l1c, ncore);
    }
  }
}

}  // namespace ldft::gto
