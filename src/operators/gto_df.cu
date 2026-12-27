// Layer 3 (operators): density-fitted J and K over a Gaussian basis (gto_df.hpp).
#include <string>
#include <stdexcept>
#include "operators/gto_df.hpp"
#include "operators/gto_exchange.cuh"
#include "operators/gto_fit.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>

#include "core/arena.hpp"
#include "core/phase_timer.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/ozaki_digits.cuh"
#include "numerics/gto_rys.hpp"
#include "operators/gto_df_adjoint.cuh"

namespace ldft::gto {
namespace {

bool nmr_f32_enabled() {
  const char* mode = std::getenv("LOUPDFT_V7_NMR_F32");
  return mode && std::atoi(mode) != 0;
}

bool df_gemm_f32(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc) {
  const i64 ra = (ta == 'N') ? m : k, ca = (ta == 'N') ? k : m;
  const i64 rb = (tb == 'N') ? k : n, cb = (tb == 'N') ? n : k;
  const i64 na = ra * ca, nb = rb * cb, nc = static_cast<i64>(m) * n;
  auto& ar = dev.arena();
  const std::size_t need = static_cast<std::size_t>(na + nb + nc) * sizeof(float) + (2ULL << 20);
  if (ar.used() + need > ar.capacity()) return false;
  ArenaScope sc(ar);
  float* fa = ar.alloc<float>(na);
  float* fb = ar.alloc<float>(nb);
  float* fc = ar.alloc<float>(nc);
  const i64 lda64 = lda, ldb64 = ldb, ldc64 = ldc, m64 = m;
  parallel_for(dev, na, [=] __device__(i64 idx) { fa[idx] = static_cast<float>(a[(idx % ra) + (idx / ra) * lda64]); });
  parallel_for(dev, nb, [=] __device__(i64 idx) { fb[idx] = static_cast<float>(b[(idx % rb) + (idx / rb) * ldb64]); });
  gemm_batched(dev, ta, tb, m, n, k, static_cast<float>(alpha), fa, static_cast<int>(ra), 0,
               fb, static_cast<int>(rb), 0, 0.0f, fc, m, 0, 1);
  if (beta == 0.0) {
    parallel_for(dev, nc, [=] __device__(i64 idx) { c[(idx % m64) + (idx / m64) * ldc64] = static_cast<double>(fc[idx]); });
  } else if (beta == 1.0) {
    parallel_for(dev, nc, [=] __device__(i64 idx) { c[(idx % m64) + (idx / m64) * ldc64] += static_cast<double>(fc[idx]); });
  } else {
    parallel_for(dev, nc, [=] __device__(i64 idx) {
      double& dst = c[(idx % m64) + (idx / m64) * ldc64];
      dst = beta * dst + static_cast<double>(fc[idx]);
    });
  }
  return true;
}

bool df_gemm_batched_f32(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                         i64 stride_a, const double* b, int ldb, i64 stride_b, double beta, double* c, int ldc,
                         i64 stride_c, int batch) {
  if (batch <= 0 || m <= 0 || n <= 0 || k <= 0) return true;
  const i64 ra = (ta == 'N') ? m : k, ca = (ta == 'N') ? k : m;
  const i64 rb = (tb == 'N') ? k : n, cb = (tb == 'N') ? n : k;
  const i64 sa = ra * ca, sb = rb * cb, sc_el = static_cast<i64>(m) * n;
  const i64 na = stride_a ? sa * batch : sa;
  const i64 nb = stride_b ? sb * batch : sb;
  const i64 nc = sc_el * batch;
  auto& ar = dev.arena();
  const std::size_t need = static_cast<std::size_t>(na + nb + nc) * sizeof(float) + (2ULL << 20);
  if (ar.used() + need > ar.capacity()) return false;
  ArenaScope sc(ar);
  float* fa = ar.alloc<float>(na);
  float* fb = ar.alloc<float>(nb);
  float* fc = ar.alloc<float>(nc);
  const i64 lda64 = lda, ldb64 = ldb, ldc64 = ldc, m64 = m;
  parallel_for(dev, na, [=] __device__(i64 idx) {
    const i64 bi = stride_a ? (idx / sa) : 0, loc = idx - bi * sa;
    fa[idx] = static_cast<float>(a[bi * stride_a + (loc % ra) + (loc / ra) * lda64]);
  });
  parallel_for(dev, nb, [=] __device__(i64 idx) {
    const i64 bi = stride_b ? (idx / sb) : 0, loc = idx - bi * sb;
    fb[idx] = static_cast<float>(b[bi * stride_b + (loc % rb) + (loc / rb) * ldb64]);
  });
  gemm_batched(dev, ta, tb, m, n, k, static_cast<float>(alpha), fa, static_cast<int>(ra), stride_a ? sa : 0,
               fb, static_cast<int>(rb), stride_b ? sb : 0, 0.0f, fc, m, sc_el, batch);
  parallel_for(dev, nc, [=] __device__(i64 idx) {
    const i64 bi = idx / sc_el, loc = idx - bi * sc_el;
    double& dst = c[bi * stride_c + (loc % m64) + (loc / m64) * ldc64];
    dst = (beta == 0.0 ? 0.0 : beta * dst) + static_cast<double>(fc[idx]);
  });
  return true;
}

void corr_gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
               const double* b, int ldb, double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (nmr_f32_enabled() && df_gemm_f32(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) return;
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void corr_gemm_batched(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
                       i64 stride_a, const double* b, int ldb, i64 stride_b, double beta, double* c, int ldc,
                       i64 stride_c, int batch) {
  if (m <= 0 || n <= 0 || k <= 0 || batch <= 0) return;
  if (nmr_f32_enabled() &&
      df_gemm_batched_f32(dev, ta, tb, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch))
    return;
  gemm_batched(dev, ta, tb, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, batch);
}

bool single_giao() {
  const char* mode = std::getenv("LOUPDFT_GIAO_F32");
  return !mode || std::atoi(mode) != 0;
}

int ncart(int l) { return (l + 1) * (l + 2) / 2; }

// double-precision products: INT8 Ozaki scheme on cards with a weak FP64 unit (numerics/ozaki.hpp)
void gemm(Device& dev, char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda,
          const double* b, int ldb, double beta, double* c, int ldc) {
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// bytes of one unpacked block of B (nao^2 pblk doubles)
constexpr double kUnpackBytes = 1024.0 * 1024 * 1024;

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

void GtoDf::unpack(int p0, int pb, double* u) const {
  if (p0 < nd_ || !stage_[0])
    return unpack_launch(dev_, bcol(p0), npair_, orb_.nsph, pb, u, row_index_, window_scale_ ? window_scale_ + p0 : nullptr);
  const double* st = stage_block(p0, pb);
  unpack_launch(dev_, st, npair_, orb_.nsph, pb, u, row_index_);
  j_on_block(p0, pb, st);
  release_block(st);
}

void GtoDf::unpack(int p0, int pb, float* u) const {
  if (b_f32_)
    return unpack_launch<float, float>(dev_, b_f32_ + static_cast<i64>(p0) * npair_, npair_, orb_.nsph, pb, u,
                                       row_index_);
  if (p0 < nd_ || !stage_[0])
    return unpack_launch(dev_, bcol(p0), npair_, orb_.nsph, pb, u, row_index_, window_scale_ ? window_scale_ + p0 : nullptr);
  const double* st = stage_block(p0, pb);
  unpack_launch(dev_, st, npair_, orb_.nsph, pb, u, row_index_);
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
  pack_sym_d(dev_, d, orb_.nsph, pj_dp_, row_index_);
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
  unpack_sym_j(dev_, pj_jp_, ns, j, row_index_);
}

void ExchangeCache32::reserve(Device& dev, int n, int naux, int width, bool allow_external) {
  const char* off = std::getenv("LOUPDFT_GTO_B32CACHE");
  tail_ = {};
  disabled_ = true;
  if (off && std::string(off) == "0") return;
  const bool force_ext = (off && std::string(off) == "1");
  const std::size_t bytes = sizeof(float) * n * n * naux;
  // All users submit the unpack and its products on dev.stream() after
  // allocating their working panels. Later phases may reclaim the tail.
  tail_ = dev.arena().borrow_tail(bytes);
  if (!tail_.data) {
    if (!allow_external) return;
    // Avoid blowing up peak VRAM with multi-GiB external FP32 B copies when a large arena is already
    // resident (e.g. fit_x on Caffeine 0.78 GiB / Cr(CO)6 2.59 GiB); on-the-fly pblk unpack costs < 0.2 s.
    if (!force_ext && bytes > (512ULL << 20) && dev.arena().capacity() >= (1ULL << 30)) return;
    std::size_t free_b = 0, total_b = 0;
    if (gpuMemGetInfo(&free_b, &total_b) != gpuSuccess) return;
    const auto reserve = std::max<std::size_t>(1ULL << 30, (total_b + 9) / 10);
    if (free_b < reserve || bytes > free_b - reserve) return;
    if (gpuMalloc(reinterpret_cast<void**>(&owned_), bytes) != gpuSuccess) {
      owned_ = nullptr;
      (void)gpuGetLastError();
      return;
    }
  }
  ready_.assign((naux + width - 1) / width, 0);
  disabled_ = false;
}

void ExchangeCache32::release() noexcept {
  if (owned_) (void)gpuFree(owned_);
  owned_ = nullptr;
  tail_ = {};
  disabled_ = false;
}

const float* GtoDf::ublock32(int p0, int pb, float* scratch) const {
  return b32_.block(dev_, orb_.nsph, naux_eff_, pblk_, p0, scratch, true,
                    [&](float* dst) { unpack(p0, pb, dst); });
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

void GtoDf::exchange_single(const double* x, const double* y, int ncol, double* k, bool tf32) {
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
      gemm_product32(dev_, 'N', rows, nc, ns, uu, rows, xf + i64(i0) * ns, ns, bx, rows, tf32);
      if (y != x) gemm_product32(dev_, 'N', rows, nc, ns, uu, rows, yf + i64(i0) * ns, ns, by, rows, tf32);
      pt.mark("bx");
      exchange_product32(dev_, ns, pb * nc, bx, by, kf, k, &pt, tf32);
    }
  }
}

void pack_3c(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, int p0, int pb, int c0,
             const double* cart, double* out, const int* rows, int nrows) {
  const int ns = orb.nsph, nc = orb.ncart;
  const i64 nn = i64(ns) * ns, np = rows ? nrows : (nn + ns) / 2;
  const int *ao = orb.sph_off, *ar = orb.sph_row, *off = aux.sph_off + p0, *row = aux.sph_row;
  const double *av = orb.sph_val, *val = aux.sph_val;
  // A pair shares its sparse orbital columns across the whole auxiliary panel.
  // m >= n needs only lower shell pairs: each transform column stays
  // inside its shell, and diagonal shell blocks contain both directions.
  parallel_for(dev, rows ? nrows : nn, [=] __device__(i64 i) {
    const i64 mn = rows ? rows[i] : i;
    const int m = mn % ns, n = mn / ns;
    if (m < n) return;
    const int a0 = ao[m], a1 = ao[m + 1], b0 = ao[n], b1 = ao[n + 1];
    const i64 index = rows ? i : pair_index(m, n, ns);
    for (int p = 0; p < pb; ++p) {
      double v = 0;
      for (int k = off[p]; k < off[p + 1]; ++k) {
        const double* base = cart + i64(nc) * nc * (row[k] - c0);
        double z = 0;
        for (int a = a0; a < a1; ++a) {
          double col = 0;
          for (int b = b0; b < b1; ++b) col += av[b] * base[ar[a] + i64(nc) * ar[b]];
          z += av[a] * col;
        }
        v += val[k] * z;
      }
      out[p * np + index] = v;
    }
  });
}

// Capture only nonzeros within a shell. The C API accepts either the full
// matrix or one reusable block per angular momentum, in increasing l.
void HostBasis::set_transform(const double* c2s, int n, bool angular_blocks) {
  nsph = n;
  int total = 0;
  for (Shell& s : shells) {
    s.cart = total;
    total += ncart(s.l);
  }
  LDFT_REQUIRE(c2s || (angular_blocks && n == total), "gto: missing spherical transform");
  const bool cartesian = angular_blocks ? !c2s : n == total;
  meta.reserve(4LL * n + 1);
  meta.resize(3LL * n + 1);
  val.reserve(n);
  int j = 0;
  for (const Shell& s : shells) {
    const int nc = ncart(s.l), np = cartesian ? nc : 2 * s.l + 1;
    LDFT_REQUIRE(j + np <= n, "gto: more spherical functions in the shells than in cart2sph");
    const int first = j;
    int offset = 0;
    if (angular_blocks && c2s)
      for (int l = 0; l < s.l; ++l) offset += ncart(l) * (2 * l + 1);
    for (; j < first + np; ++j) {
      meta[j] = s.cart;
      meta[n + j] = nc;
      for (int c = s.cart; c < s.cart + nc; ++c) {
        const i64 index = angular_blocks ? offset + (c - s.cart) * np + j - first : i64(c) * n + j;
        const double t = c2s ? c2s[index] : double(c - s.cart == j - first);
        if (t == 0.0) continue;
        meta.push_back(c);
        val.push_back(t);
      }
      meta[2 * n + j + 1] = static_cast<int>(val.size());
    }
  }
  LDFT_REQUIRE(j == n, "gto: " << j << " spherical functions in the shells, " << n << " in cart2sph");
}

GtoDf::DevBasis upload_basis(Device& dev, const HostBasis& h, bool dense) {
  GtoDf::DevBasis d;
  d.nshell = static_cast<int>(h.shells.size());
  if (d.nshell) d.ncart = h.shells.back().cart + ncart(h.shells.back().l);
  d.nsph = h.nsph;
  const i64 n = d.nsph;
  auto& ar = dev.arena();
  if (dense) d.c2s = ar.alloc_zero<double>(n * d.ncart);
  d.sph_start = ar.alloc<int>(h.meta.size());
  d.sph_cnt = d.sph_start + n;
  d.sph_off = d.sph_cnt + n;
  d.sph_row = d.sph_off + n + 1;
  d.sph_val = ar.alloc<double>(h.val.size());
  dev.upload(d.sph_start, h.meta.data(), h.meta.size() * sizeof(int));
  dev.upload(d.sph_val, h.val.data(), h.val.size() * sizeof(double));
  if (!dense) return d;
  const int *off = d.sph_off, *row = d.sph_row;
  const double* v = d.sph_val;
  double* t = d.c2s;
  const int nc = d.ncart;
  parallel_for(dev, n, [=] __device__(i64 col) {
    for (int k = off[col]; k < off[col + 1]; ++k) t[col * nc + row[k]] = v[k];
  });
  return d;
}

void sph_axis(Device& dev, const GtoDf::DevBasis& b, int j0, int nj, int cbase, i64 stride, i64 outer,
              const double* in, double* out) {
  const int *off = b.sph_off + j0, *row = b.sph_row;
  const double* val = b.sph_val;
  const i64 plane = stride * nj, src_plane = stride * b.ncart;
  parallel_for(dev, plane * outer, [=] __device__(i64 i) {
    const i64 o = outer == 1 ? 0 : i / plane;
    const i64 u = i - o * plane;
    const int j = static_cast<int>(u / stride);
    const double* src = in + o * src_plane + u % stride;
    double acc = 0.0;
    for (int k = off[j], end = off[j + 1]; k < end; ++k)
      acc += val[k] * src[(row[k] - cbase) * stride];
    out[i] = acc;
  });
}

void orb_to_sph(Device& dev, const GtoDf::DevBasis& orb, const double* cart, double* tmp, double* out, int cb) {
  const int ns = orb.nsph;
  // Columns first: tmp[mu + nco (n + ns c)], then rows: out[m + ns (n + ns c)].
  sph_axis(dev, orb, 0, ns, 0, orb.ncart, cb, cart, tmp);
  sph_axis(dev, orb, 0, ns, 0, 1, static_cast<i64>(ns) * cb, tmp, out);
}

// Complete g^T = -g in place. A separate tiled transpose keeps both the
// transform's stores and the mirrored stores contiguous, including edge tiles.
template <class T, bool Restore = false>
__global__ void mirror_fields(T* fields, int n, int nt, const double* packed = nullptr, int p0 = 0, int pb = 0,
                              int stride = 0) {
  const int a0 = 32 * (blockIdx.x % nt), b0 = 32 * (blockIdx.x / nt);
  if (a0 < b0) return;
  __shared__ T tile[32][33];
  T* g = fields + i64(blockIdx.y) * n * n;
  const int x = threadIdx.x;
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int a = a0 + x, b = b0 + y;
    if constexpr (Restore) {
      // Read the lower triangle once and emit both partners in coalesced tiles.
      if (a < n && a >= b) {
        const int axis = blockIdx.y / pb, p = p0 + blockIdx.y % pb + axis * stride;
        const i64 off = i64(p) * n * (n + 1) / 2 + i64(b) * n - i64(b) * (b + 1) / 2 + a;
        const double value = packed[off];
        tile[y][x] = value;
        g[a + i64(n) * b] = value;
      }
    } else if (a < n && a > b) {
      tile[y][x] = g[a + i64(n) * b];
    }
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int a = a0 + y, b = b0 + x;
    if (a < n && a > b) g[b + i64(n) * a] = -tile[x][y];
  }
}

static void mirror_giao_fields(Device& dev, int ns, int pb, double* fields, bool f32) {
  if (!fields || pb <= 0) return;
  const int nt = (ns + 31) / 32;
  const dim3 grid(nt * nt, 3 * pb), block(32, 8);
  if (f32) mirror_fields<<<grid, block, 0, dev.stream()>>>(reinterpret_cast<float*>(fields), ns, nt);
  else mirror_fields<<<grid, block, 0, dev.stream()>>>(fields, ns, nt);
  LDFT_CUDA(gpuGetLastError());
}

static void restore_fields(Device& dev, int ns, int stride, int p0, int pb, const double* packed, double* fields) {
  const int nt = (ns + 31) / 32;
  const dim3 grid(nt * nt, 3 * pb), block(32, 8);
  mirror_fields<double, true><<<grid, block, 0, dev.stream()>>>(fields, ns, nt, packed, p0, pb, stride);
  LDFT_CUDA(gpuGetLastError());
}

template<bool Save = false>
static void giao_fields(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, int p0, int pb, int c0,
                        const double* cart, i64 component_stride, const double* centres, const double* cfit,
                        double* vj, double* fields, bool f32, const int* row_index,
                        int b_sph0 = 0, int b_sph1 = -1, i64 pair_off = 0, i64 pair_stride = 0,
                        bool do_mirror = true, double* packed = nullptr, int columns = 0) {
  const int ns = orb.nsph, nc = orb.ncart;
  if (b_sph1 < 0) b_sph1 = ns;
  const int nb = b_sph1 - b_sph0;
  if (nb <= 0 || pb <= 0) return;
  const int *ao = orb.sph_off, *ar = orb.sph_row;
  const double* av = orb.sph_val;
  const int *off = aux.sph_off + p0, *row = aux.sph_row;
  const double* val = aux.sph_val;
  const i64 nn = i64(ns) * ns, field = nn * pb;
  const i64 np = (pair_stride > 0) ? pair_stride : cart_pairs(nc);
  // Different centres imply different shells, so every Cartesian entry
  // needed by a lower spherical pair is itself in the stored triangle.
  parallel_for(dev, i64(ns) * nb, [=] __device__(i64 idx) {
    const int a = static_cast<int>(idx % ns);
    const int b = b_sph0 + static_cast<int>(idx / ns);
    if (a < b) return;
    const i64 i = i64(a) + i64(b) * ns;
    const int m = 3 * a, n = 3 * b;
    const int a0 = ao[a], a1 = ao[a + 1], b0 = ao[b], b1 = ao[b + 1];
    const double dx = centres[m] - centres[n], dy = centres[m + 1] - centres[n + 1],
                 dz = centres[m + 2] - centres[n + 2];
    // Dipoles and the fit share the shell-pair screen. The Cartesian
    // to spherical transform stays within each surviving shell pair.
    const bool active = (dx != 0 || dy != 0 || dz != 0) && (!row_index || row_index[pair_index(a, b, ns)]);
    double jx = 0, jy = 0, jz = 0;
    for (int p = 0; p < pb; ++p) {
      double gx = 0, gy = 0, gz = 0;
      const int end = active ? off[p + 1] : off[p];
      for (int k = off[p]; k < end; ++k) {
        const double* base = cart + np * (row[k] - c0);
        double rx = 0, ry = 0, rz = 0;
        for (int j = a0; j < a1; ++j) {
          double tx = 0, ty = 0, tz = 0;
          for (int l = b0; l < b1; ++l) {
            const i64 col = ar[l];
            const double* u = base + (ar[j] + col * nc - col * (col + 1) / 2 - pair_off);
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
      if (vj) {
        const double c = cfit[p0 + p];
        jx += c * gx;
        jy += c * gy;
        jz += c * gz;
      }
      if (Save && p0 + p < columns) {
        // Before the optional FP32 GIAO-JK cast: subsequent London
        // projections always consume the original double moments.
        const i64 tri = i64(ns) * (ns + 1) / 2;
        double* dst = packed + (p0 + p) * tri + pair_index(a, b, ns);
        dst[0] = gx;
        dst[columns * tri] = gy;
        dst[2 * columns * tri] = gz;
      }
      if (!fields) continue;
      const i64 q = i + p * nn;
      if (f32) {
        float* out = reinterpret_cast<float*>(fields);
        out[q] = static_cast<float>(gx);
        out[field + q] = static_cast<float>(gy);
        out[2 * field + q] = static_cast<float>(gz);
      } else {
        fields[q] = gx;
        fields[field + q] = gy;
        fields[2 * field + q] = gz;
      }
    }
    if (vj && a != b) {
      const i64 t = b + i64(ns) * a;
      vj[i] += jx;
      vj[nn + i] += jy;
      vj[2 * nn + i] += jz;
      vj[t] -= jx;
      vj[nn + t] -= jy;
      vj[2 * nn + t] -= jz;
    }
  });
  if (fields && do_mirror) mirror_giao_fields(dev, ns, pb, fields, f32);
}

struct GiaoBChunk {
  int b_sh0 = 0, b_sh1 = 0;
  int b_sph0 = 0, b_sph1 = 0;
  i64 pair_off = 0;
  i64 sxc = 0;
};

struct GiaoStreamPlan {
  std::vector<GiaoBChunk> bchunks;
  i64 sxc_alloc = 0;
  int cmax_x = 1;
  int pmax = 1;
};

// Bounded-VRAM AO-pair-blocked GIAO stream planner: guarantees total GIAO scratch stays <= 384 MiB
// (and <= 50% of remaining arena) for ANY auxiliary angular momentum l_max (g/h/i/k) and ANY nao by
// partitioning orbital column shells [b_sh0, b_sh1) into contiguous lower-triangle slabs and sub-blocking
// spherical auxiliary functions [p0 + q0, p0 + q0 + qb). Keeps single-chunk fast path whenever room suffices.
static GiaoStreamPlan make_giao_stream_plan(const HostBasis& orb_h, const GtoDf::DevBasis& orb,
                                            const HostBasis& aux_h, const GtoDf::DevBasis& aux,
                                            std::size_t room_bytes, double per_p_bytes) {
  GiaoStreamPlan plan;
  const int nraw = orb.nshell, nco = orb.ncart, ns = orb.nsph;
  const i64 sxc_full = cart_pairs(nco);
  int max_aux_ncart = 1;
  for (const Shell& sh : aux_h.shells) max_aux_ncart = std::max(max_aux_ncart, ncart(sh.l));

  std::size_t cap_mb = 384;
  if (const char* e = std::getenv("LOUPDFT_GIAO_SCRATCH_MB")) {
    const int v = std::atoi(e);
    if (v > 0) cap_mb = static_cast<std::size_t>(v);
  }
  const std::size_t cap_bytes = cap_mb << 20;
  const std::size_t room_half = static_cast<std::size_t>(0.50 * static_cast<double>(room_bytes));
  const std::size_t total_budget = std::max<std::size_t>(1ULL << 20, std::min(cap_bytes, room_half));

  int force_chunks = 0;
  if (const char* e = std::getenv("LOUPDFT_GIAO_FORCE_CHUNK")) force_chunks = std::atoi(e);
  int force_pmax = 0;
  if (const char* e = std::getenv("LOUPDFT_GIAO_FORCE_PMAX")) force_pmax = std::atoi(e);

  const bool need_p = (per_p_bytes > 0.0);
  const double x_one_shell_bytes = 24.0 * static_cast<double>(sxc_full) * static_cast<double>(max_aux_ncart);
  const double min_p_bytes = need_p ? per_p_bytes : 0.0;
  const double max_x_for_single =
      need_p ? std::max<double>(0.0, std::min<double>(0.65 * static_cast<double>(total_budget),
                                                      static_cast<double>(total_budget) - min_p_bytes))
             : static_cast<double>(total_budget);

  if (force_chunks <= 1 && x_one_shell_bytes <= max_x_for_single) {
    plan.bchunks.push_back({0, nraw, 0, ns, 0, sxc_full});
    plan.sxc_alloc = sxc_full;
    if (!need_p) {
      plan.cmax_x = std::min(aux.ncart, std::min(2048, std::max(max_aux_ncart,
          static_cast<int>(static_cast<double>(total_budget) / std::max(1.0, 24.0 * static_cast<double>(sxc_full))))));
      plan.pmax = std::min(aux.nsph, 2048);
    } else {
      const double denom = 24.0 * static_cast<double>(sxc_full) + per_p_bytes;
      int c_joint = static_cast<int>(static_cast<double>(total_budget) / std::max(1.0, denom));
      c_joint = std::max(max_aux_ncart, std::min(aux.ncart, std::min(2048, c_joint)));
      if (24.0 * static_cast<double>(sxc_full) * c_joint > max_x_for_single) c_joint = max_aux_ncart;
      plan.cmax_x = c_joint;
      const double p_rem = std::max(per_p_bytes,
          static_cast<double>(total_budget) - 24.0 * static_cast<double>(sxc_full) * plan.cmax_x);
      plan.pmax = std::max(1, std::min(aux.nsph, std::min(2048, static_cast<int>(p_rem / per_p_bytes))));
    }
  } else {
    const double budget_x = need_p ? std::max<double>(1.0, 0.50 * static_cast<double>(total_budget))
                                   : static_cast<double>(total_budget);
    i64 target_sxc = std::max<i64>(1, static_cast<i64>(budget_x / std::max(1.0, 24.0 * max_aux_ncart)));
    if (force_chunks > 1) {
      target_sxc = std::min(target_sxc, std::max<i64>(1, sxc_full / force_chunks));
    }
    const bool orb_cart = (orb.nsph == orb.ncart);
    int sh0 = 0, sph0 = 0;
    while (sh0 < nraw) {
      const i64 col0 = orb_h.shells[sh0].cart;
      const i64 off0 = col0 * nco - col0 * (col0 - 1) / 2;
      int sh1 = sh0, sph1 = sph0;
      i64 cur_sxc = 0;
      while (sh1 < nraw) {
        const int l = orb_h.shells[sh1].l;
        const i64 next_col1 = (sh1 + 1 < nraw) ? orb_h.shells[sh1 + 1].cart : nco;
        const i64 next_off1 = next_col1 * nco - next_col1 * (next_col1 - 1) / 2;
        const i64 next_sxc = next_off1 - off0;
        if (sh1 > sh0 && next_sxc > target_sxc) break;
        cur_sxc = next_sxc;
        sph1 += orb_cart ? ncart(l) : (2 * l + 1);
        ++sh1;
      }
      plan.bchunks.push_back({sh0, sh1, sph0, sph1, off0, cur_sxc});
      plan.sxc_alloc = std::max(plan.sxc_alloc, cur_sxc);
      sh0 = sh1;
      sph0 = sph1;
    }
    plan.cmax_x = std::min(aux.ncart, std::min(2048, std::max(max_aux_ncart,
        static_cast<int>(budget_x / std::max(1.0, 24.0 * static_cast<double>(plan.sxc_alloc))))));
    if (!need_p) {
      plan.pmax = std::min(aux.nsph, 2048);
    } else {
      const double x_bytes = 24.0 * static_cast<double>(plan.sxc_alloc) * plan.cmax_x;
      const double p_rem = std::max(per_p_bytes, static_cast<double>(total_budget) - x_bytes);
      plan.pmax = std::max(1, std::min(aux.nsph, std::min(2048, static_cast<int>(p_rem / per_p_bytes))));
    }
  }
  if (force_pmax > 0) plan.pmax = std::max(1, std::min(plan.pmax, force_pmax));
  return plan;
}

GtoDf::GtoDf(Device& dev, HostBasis orb, HostBasis aux, double omega)
    : dev_(dev), orb_h_(std::move(orb)), aux_h_(std::move(aux)), omega_(omega) {
  for (const Shell& s : orb_h_.shells) LDFT_REQUIRE(2 * s.l + 1 <= kMaxLPair, "gto: orbital l " << s.l);
  for (const Shell& s : aux_h_.shells) LDFT_REQUIRE(s.l <= kMaxLAux, "gto: auxiliary l " << s.l);
  orb_ = upload_basis(dev_, orb_h_);
  aux_ = upload_basis(dev_, aux_h_);
  naux_eff_ = aux_.nsph;
  // one device list: orbital shells, auxiliary shells, the unit shell; primitives likewise
  std::vector<Shell> all = orb_h_.shells;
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
  pairs_ = screened_pairs(orb_h_, aux_h_);
  const auto& tab = rys_table();
  rys_ = ar.alloc<double>(tab.size());
  dev_.upload(rys_, tab.data(), tab.size() * sizeof(double));
}

std::vector<std::pair<int, int>> screened_pairs(const HostBasis& orb, const HostBasis& aux) {
  // A pair survives if any primitive could reach the 3c kernel's cut
  // (1e-15, with a factor of two margin for rounding).
  double cfac = 0.0;
  for (const Shell& s : aux.shells) cfac = std::max(cfac, std::fabs(s.fac));
  auto keep = [&](const Shell& a, const Shell& b) {
    double ab2 = 0.0;
    for (int x = 0; x < 3; ++x) ab2 += (a.center[x] - b.center[x]) * (a.center[x] - b.center[x]);
    // PySCF normally puts the diffuse primitives last. Try them first;
    // a single surviving primitive is enough, regardless of input order.
    for (int i = a.prim + a.nprim - 1; i >= a.prim; --i)
      for (int j = b.prim + b.nprim - 1; j >= b.prim; --j) {
        const double al = orb.exps[i], be = orb.exps[j];
        const double v = std::exp(-al * be / (al + be) * ab2) * orb.coefs[i] * orb.coefs[j] * a.fac * b.fac;
        if (std::fabs(v) * cfac >= 0.5e-15) return true;
      }
    return false;
  };
  // Group only the shells. Emit the small-L prefix and equal loop bounds
  // in (la + lb, la, nprim_a, nprim_b) order, with (a,b) breaking ties.
  std::map<std::pair<int, int>, std::vector<int>> groups;
  for (int i = 0; i < static_cast<int>(orb.shells.size()); ++i) {
    const auto& s = orb.shells[i];
    groups[{s.l, s.nprim}].push_back(i);
  }
  std::vector<std::pair<int, int>> pairs;
  for (int l = 0; l <= kMaxLPair; ++l) {
    for (const auto& [key, left] : groups) {
      const int lb = l - key.first;
      if (lb < 0) break;
      for (auto it = groups.lower_bound({lb, 0}); it != groups.end() && it->first.first == lb; ++it) {
        for (int a : left) {
          for (int b : it->second) {
            if (b > a) break;
            if (keep(orb.shells[a], orb.shells[b])) pairs.emplace_back(a, b);
          }
        }
      }
    }
  }
  return pairs;
}

TripleBlocks::TripleBlocks(Device& dev, const HostBasis& orb, const HostBasis& aux,
                           const std::vector<std::pair<int, int>>& sorted, int lmax, bool skip_one_center,
                           double omega)
    : lmax_(lmax) {
  orb_l_.reserve(orb.shells.size());
  for (const Shell& s : orb.shells) orb_l_.push_back(s.l);
  aux_l_.reserve(aux.shells.size());
  for (const Shell& s : aux.shells) aux_l_.push_back(s.l);
  std::vector<Pair> kept;
  kept.reserve(sorted.size());
  std::vector<int> counts(lmax + 1);
  for (const Shell& s : orb.shells)
    if (s.l > kCompactLOrb) compact = false;
  for (auto [i, j] : sorted) {
    const Shell &a = orb.shells[i], &b = orb.shells[j];
    // The London prefactor (R_a - R_b) vanishes for equal centres.
    if (skip_one_center && a.center[0] == b.center[0] && a.center[1] == b.center[1] && a.center[2] == b.center[2])
      continue;
    kept.push_back({i, j});
    if (a.l + b.l <= lmax) ++counts[a.l + b.l];
  }
  std::partial_sum(counts.begin(), counts.end(), counts.begin());
  prefix.reserve(aux.shells.size() + 1);
  prefix.push_back(0);
  for (const Shell& c : aux.shells) {
    if (c.l > kCompactLAux) compact = false;
    prefix.push_back(prefix.back() + (c.l <= lmax ? counts[lmax - c.l] : 0));
  }
  np = static_cast<int>(kept.size());
  // For short-range erfc(|omega| r)/r (omega < 0), pre-screen shell triples (a,b,c) using the exact
  // geometric lower bound on T_erfc = rho * (omega^2 / (rho + omega^2)) * |P - C|^2 > 52.0
  // (Henderson, Izmaylov, Scuseria & Savin, J. Chem. Phys. 128, 194105 (2008)).
  if (omega < 0.0 && np > 0 && !aux.shells.empty()) {
    erfc_screened_ = true;
    const double om2 = omega * omega;
    std::vector<double> orb_amin(orb.shells.size(), 1e300);
    for (std::size_t s = 0; s < orb.shells.size(); ++s) {
      const Shell& sh = orb.shells[s];
      double amin = 1e300;
      for (int p = 0; p < sh.nprim; ++p) amin = std::min(amin, orb.exps[sh.prim + p]);
      orb_amin[s] = amin;
    }
    struct PairBound {
      double mx, my, mz, rad, pmin;
      int lab;
    };
    std::vector<PairBound> pbounds(np);
    for (int k = 0; k < np; ++k) {
      const Shell &a = orb.shells[kept[k].a], &b = orb.shells[kept[k].b];
      const double dx = a.center[0] - b.center[0];
      const double dy = a.center[1] - b.center[1];
      const double dz = a.center[2] - b.center[2];
      pbounds[k] = {0.5 * (a.center[0] + b.center[0]),
                    0.5 * (a.center[1] + b.center[1]),
                    0.5 * (a.center[2] + b.center[2]),
                    0.5 * std::sqrt(dx * dx + dy * dy + dz * dz),
                    orb_amin[kept[k].a] + orb_amin[kept[k].b],
                    a.l + b.l};
    }
    const std::size_t naux_sh = aux.shells.size();
    erfc_small_.resize(naux_sh);
    erfc_large_.resize(naux_sh);
    for (std::size_t ci = 0; ci < naux_sh; ++ci) {
      const Shell& c = aux.shells[ci];
      double qmin = 1e300;
      for (int p = 0; p < c.nprim; ++p) qmin = std::min(qmin, aux.exps[c.prim + p]);
      auto& sm = erfc_small_[ci];
      auto& lg = erfc_large_[ci];
      for (int k = 0; k < np; ++k) {
        const auto& pb = pbounds[k];
        const double dcx = pb.mx - c.center[0];
        const double dcy = pb.my - c.center[1];
        const double dcz = pb.mz - c.center[2];
        const double dmin = std::max(0.0, std::sqrt(dcx * dcx + dcy * dcy + dcz * dcz) - pb.rad);
        const double rmin = (pb.pmin * qmin) / (pb.pmin + qmin);
        const double aeff = (rmin * om2) / (rmin + om2);
        if (aeff * dmin * dmin > 52.0) continue;
        if (pb.lab + c.l <= lmax) sm.push_back(kept[k]);
        else lg.push_back(kept[k]);
      }
    }
  }
  // Don't build a quadratic map for a sparse, very large shell list.
  // The maximum size also bounds the triangular index to signed int.
  constexpr i64 cap = 64LL << 20;
  pair_slots = cart_pairs(orb.shells.size());
  const i64 fixed = (pair_slots + np) * sizeof(int);
  const i64 limit = (cap - fixed) / (2 * i64(sizeof(GaussianProduct)));
  // On fast FP64 GPUs rereading the products costs more than recomputing
  // them. Keep those devices on the original kernels without a lookup.
  // The cache indexes primitive pairs, independent of the recurrence
  // workspace. A high-L orbital or auxiliary does not invalidate it.
  if ((compact || omega == 0.0) && dev.fp64_ratio() >= 16 && lmax == kSmallL &&
      aux.shells.size() >= 32 && np > 0 && np <= limit) {
    starts.reserve(np + 1);
    starts.push_back(0);
    for (auto [a, b] : kept) {
      const i64 end = starts.back() + i64(orb.shells[a].nprim) * orb.shells[b].nprim;
      if (end > limit) {
        starts.clear();
        break;
      }
      starts.push_back(static_cast<int>(end));
    }
  }
  pairs = dev.arena().alloc<Pair>(np);
  if (np) dev.upload(pairs, kept.data(), np * sizeof(Pair));
  kept_h_ = std::move(kept);
  offsets = dev.arena().alloc<i64>(prefix.size());
  dev.upload(offsets, prefix.data(), prefix.size() * sizeof(i64));
}

ProductCache TripleBlocks::products(Device& dev, const Shell* shells, const double* exps, const double* coefs) const {
  if (starts.empty()) return {};
  const int count = starts.back();
  auto& ar = dev.arena();
  const auto bytes = (pair_slots + np) * sizeof(int) + 2 * count * sizeof(GaussianProduct);
  if (bytes + 3 * 256 > (ar.capacity() - ar.used()) / 8) return {};

  int* index = ar.alloc<int>(pair_slots);
  auto* warp = ar.alloc<GaussianProduct>(2 * count);
  auto* small = warp + count;
  ArenaScope temp(ar);
  int* first = ar.alloc<int>(np);
  dev.upload(first, starts.data(), np * sizeof(int));
  const Pair* ab = pairs;
  parallel_for(dev, np, [=] __device__(i64 i) {
    const auto [a, b] = ab[i];
    const Shell A = shells[a], B = shells[b];
    const int base = first[i];
    index[a * (a + 1) / 2 + b] = base;
    const double x = A.center[0] - B.center[0], y = A.center[1] - B.center[1], z = A.center[2] - B.center[2];
    // Match the two original rounding orders: small shells reuse each
    // squared displacement in HRR; the warp kernel contracts the norm.
    const double r2 = fma(z, z, fma(x, x, y * y));
    const double r2_small = __dmul_rn(x, x) + __dmul_rn(y, y) + __dmul_rn(z, z);
    for (int ia = 0; ia < A.nprim; ++ia)
      for (int ib = 0; ib < B.nprim; ++ib) {
        const double al = exps[A.prim + ia], be = exps[B.prim + ib], p = al + be;
        const int j = base + ia * B.nprim + ib;
        warp[j].p = small[j].p = p;
        // The auxiliary-dependent screen remains inside the integral kernel.
        warp[j].kab = exp(-al * be / p * r2) * coefs[A.prim + ia] * coefs[B.prim + ib];
        small[j].kab = exp(-al * be / p * r2_small) * coefs[A.prim + ia] * coefs[B.prim + ib];
        for (int d = 0; d < 3; ++d) {
          warp[j].center[d] = fma(al, A.center[d], be * B.center[d]) / p;
          small[j].center[d] = fma(be, B.center[d], al * A.center[d]) / p;
        }
      }
  });
  return {index, warp, small};
}

std::pair<int, int> TripleBlocks::expand(Device& dev, int norb, int s0, int s1, Triple* tr) const {
  if (!np) return {0, 0};
  if (erfc_screened_) {
    std::vector<Triple> host_tr;
    int small = 0;
    for (int c = s0; c < s1; ++c) small += static_cast<int>(erfc_small_[c].size());
    int total = small;
    for (int c = s0; c < s1; ++c) total += static_cast<int>(erfc_large_[c].size());
    if (total == 0) return {0, 0};
    host_tr.reserve(total);
    for (int c = s0; c < s1; ++c) {
      for (const Pair& p : erfc_small_[c]) host_tr.push_back({p.a, p.b, norb + c});
    }
    for (int c = s0; c < s1; ++c) {
      for (const Pair& p : erfc_large_[c]) host_tr.push_back({p.a, p.b, norb + c});
    }
    dev.upload(tr, host_tr.data(), host_tr.size() * sizeof(Triple));
    return {total, small};
  }
  LDFT_REQUIRE(static_cast<i64>(np) * (s1 - s0) <= std::numeric_limits<int>::max(),
               "gto: too many shell triples for one integral block");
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

int TripleBlocks::count_bchunk_pairs(int b_sh0, int b_sh1) const {
  int cnt = 0;
  for (const Pair& p : kept_h_) {
    if (p.b >= b_sh0 && p.b < b_sh1) ++cnt;
  }
  return cnt;
}

std::pair<int, int> TripleBlocks::expand_bchunk(Device& dev, int norb, int s0, int s1, int b_sh0, int b_sh1,
                                                Triple* tr) const {
  if (!np) return {0, 0};
  if (b_sh0 == 0 && b_sh1 == static_cast<int>(orb_l_.size())) return expand(dev, norb, s0, s1, tr);
  std::vector<Triple> host_sm, host_lg;
  if (erfc_screened_) {
    for (int c = s0; c < s1; ++c) {
      for (const Pair& p : erfc_small_[c])
        if (p.b >= b_sh0 && p.b < b_sh1) host_sm.push_back({p.a, p.b, norb + c});
      for (const Pair& p : erfc_large_[c])
        if (p.b >= b_sh0 && p.b < b_sh1) host_lg.push_back({p.a, p.b, norb + c});
    }
  } else {
    for (int c = s0; c < s1; ++c) {
      const int lc = aux_l_[c];
      for (const Pair& p : kept_h_) {
        if (p.b < b_sh0 || p.b >= b_sh1) continue;
        if (orb_l_[p.a] + orb_l_[p.b] + lc <= lmax_)
          host_sm.push_back({p.a, p.b, norb + c});
        else
          host_lg.push_back({p.a, p.b, norb + c});
      }
    }
  }
  const int small = static_cast<int>(host_sm.size());
  const int total = small + static_cast<int>(host_lg.size());
  if (total == 0) return {0, 0};
  host_sm.insert(host_sm.end(), host_lg.begin(), host_lg.end());
  dev.upload(tr, host_sm.data(), host_sm.size() * sizeof(Triple));
  return {total, small};
}

void fill_auxiliary_metric(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, const double* rys,
                           double omega, double* z, bool lower) {
  auto& ar = dev.arena();
  const int nc = aux.ncart, ns = aux.nsph, na = aux.nshell, first = orb.nshell;
  // potrf consumes the row-major lower triangle. Both Cartesian-to-
  // spherical axes are shell local: retain whole diagonal shell blocks
  // and integrate off-diagonal blocks only in the original lower order.
  const i64 nn = i64(ns) * ns, nt = lower ? cart_pairs(na) : i64(na) * na;
  LDFT_REQUIRE(nt <= std::numeric_limits<int>::max(), "gto: too many metric pairs");
  {
    ArenaScope work(ar);
    Triple* tr = ar.alloc<Triple>(nt);
    parallel_for(dev, nt, [=] __device__(i64 i) {
      const int a = lower ? int(sqrt(2.0 * i + 0.25) - 0.5) : int(i / na);
      const int c = lower ? int(i - i64(a) * (a + 1) / 2) : int(i % na);
      tr[i] = {first + a, first + na, first + c};
    });
    double* m = ar.alloc<double>(i64(nc) * nc);
    coulomb_3c(dev, orb.shells, orb.exps, orb.coefs, rys, tr, static_cast<int>(nt), m, nc, 0, 1, false, 0, omega);
    // Each spherical column touches just one shell. Contract both axes
    // in orb_to_sph order without storing the nc x ns half transform.
    // For potrf, q <= p only reads the complete shell blocks integrated above.
    const int *off = aux.sph_off, *row = aux.sph_row;
    const double* val = aux.sph_val;
    parallel_for(dev, nn, [=] __device__(i64 i) {
      const int p = i / ns, q = i % ns;
      if (lower && q > p) return;
      double acc = 0.0;
      for (int b = off[q]; b < off[q + 1]; ++b) {
        double col = 0.0;
        for (int a = off[p]; a < off[p + 1]; ++a)
          col += val[a] * m[i64(row[a]) * nc + row[b]];
        acc += val[b] * col;
      }
      z[i] = acc;
    });
  }
}

bool auxiliary_metric(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, const double* rys,
                      double omega, double* out, double* w, double lindep, double* device_w) {
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const int ns = aux.nsph;
  const i64 nn = i64(ns) * ns;
  double* z = device_w ? device_w : ar.alloc<double>(nn);
  fill_auxiliary_metric(dev, orb, aux, rys, omega, z, !out && device_w);
  if (out) dev.download(out, z, nn * sizeof(double));
  if (!w && !device_w) return false;

  // The pivot test only needs the original diagonal. For device-only
  // builds save it before potrf overwrites the upper triangle.
  std::vector<double> diag(ns);
  auto diagonal = [&] {
    ArenaScope work(ar);
    double* piv = ar.alloc<double>(ns);
    parallel_for(dev, ns, [=] __device__(i64 i) { piv[i] = z[i * (ns + 1)]; });
    dev.download(diag.data(), piv, ns * sizeof(double));
  };
  if (!out) diagonal();
  double scale = 1.0;
  for (int i = 0; i < ns; ++i)
    scale = std::max(scale, out ? out[i64(i) * (ns + 1)] : diag[i]);

  // Column-major upper = row-major lower.
  const int info = dense_solver::potrf_real(dev, z, ns);
  LDFT_REQUIRE(info >= 0, "gto: invalid auxiliary potrf argument " << -info);
  if (info) return false;
  diagonal();
  for (double d : diag)
    if (!(d * d > 1e3 * lindep * scale)) return false;
  dense_solver::trtri_real(dev, z, ns);
  parallel_for(dev, nn, [=] __device__(i64 i) {
    if (i % ns > i / ns) z[i] = 0.0;
  });
  if (w) dev.download(w, z, nn * sizeof(double));
  return true;
}

bool GtoDf::build_cholesky(double* out, double lindep) {
  LDFT_REQUIRE(!w_, "gto: Cholesky build requires a fresh fit");
  const int n = aux_.nsph;
  w_ = dev_.arena().alloc<double>(i64(n) * n);
  // On rejection build() overwrites the same allocation with the spectral factor.
  if (!auxiliary_metric(dev_, orb_, aux_, rys_, omega_, out, nullptr, lindep, w_)) return false;
  build(nullptr, n);
  return true;
}

bool GtoDf::metric(double* out, double* w, double lindep) {
  return auxiliary_metric(dev_, orb_, aux_, rys_, omega_, out, w, lindep);
}

// Only the immutable fit, range and screening enter the Cartesian dipoles.
// Use the base arena (never a temporary override), below the exchange cache.
// Fill and consume on the same stream before any scratch allocation. In
// particular, contractions between projection panels can revoke the loan.
template <class Fill>
std::pair<const double*, i64> GtoDf::london_cartesian(double omega, bool skip, double* scratch, i64 pairs,
                                                       int c0, int cb, bool one_panel, Fill&& fill) {
  auto& ar = dev_.base_arena();
  if (one_panel && ar.valid(london_.tail) && london_.omega == omega && london_.skip == skip)
    return {static_cast<const double*>(london_.tail.data) + c0 * pairs, pairs * aux_.ncart};
  const i64 stride = pairs * cb;
  Arena::Tail loan;
  if (one_panel && cb == aux_.ncart && stride <= (128LL << 20) / (3 * sizeof(double)))
    loan = ar.borrow_tail(3 * stride * sizeof(double), Arena::Priority::Secondary);
  auto* dst = loan.data ? static_cast<double*>(loan.data) : scratch;
  fill(dst, stride);
  if (loan.data) london_ = {loan, omega, skip};
  return {dst, stride};
}

GtoDf::~GtoDf() {
  b32_.release();
  if (copy_stream_) {
    gpuStreamSynchronize(static_cast<gpuStream_t>(copy_stream_));
    gpuStreamDestroy(static_cast<gpuStream_t>(copy_stream_));
  }
  for (int i = 0; i < 2; ++i) {
    if (ev_copy_[i]) gpuEventDestroy(static_cast<gpuEvent_t>(ev_copy_[i]));
    if (ev_used_[i]) gpuEventDestroy(static_cast<gpuEvent_t>(ev_used_[i]));
  }
  if (bh_) {
    if (bh_pinned_) gpuFreeHost(bh_);
    else delete[] bh_;
  }
  if (by_host_ && by_) gpuFreeHost(by_);
  for (void* e : pev_)
    if (e) gpuEventDestroy(static_cast<gpuEvent_t>(e));
}

template <class F>
void GtoDf::cartesian_blocks(const char* what, i64 workspace, F&& fn) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, what);
  const int nco = orb_.ncart;
  const std::size_t room = ar.capacity() - ar.used();
  const double per_c = 8.0 * (i64(nco) * nco + workspace) + sizeof(Triple) * static_cast<double>(pairs_.size());
  int min_shell_c = 1;
  for (const auto& sh : aux_h_.shells) min_shell_c = std::max(min_shell_c, ncart(sh.l));
  int cmax = static_cast<int>(std::min<double>(4096.0, std::max(1.0, 0.45 * room / per_c)));
  if (cmax < min_shell_c) {
    // Allow up to 78% of free arena so high-L aux shells (e.g. g-shells on C72) fit cleanly without OOM.
    cmax = static_cast<int>(std::min<double>(4096.0, std::max(1.0, 0.78 * room / per_c)));
  }
  if (const char* e = std::getenv("LOUPDFT_GTO_RAW_CMAX")) cmax = std::max(1, std::min(cmax, std::atoi(e)));  // tests
  double* x = ar.alloc<double>(static_cast<i64>(nco) * nco * cmax);
  double* scr = workspace ? ar.alloc<double>(workspace * cmax) : nullptr;
  TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallL, false, omega_);
  Triple* d_tr = ar.alloc<Triple>(static_cast<i64>(triples.np) * max_block_shells(cmax));
  const auto cache = !direct_ ? triples.products(dev_, orb_.shells, orb_.exps, orb_.coefs)
                              : ProductCache{};
  int s0 = 0, p0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0;
    while (s1 < aux_.nshell && cb + ncart(aux_h_.shells[s1].l) <= cmax) cb += ncart(aux_h_.shells[s1++].l);
    LDFT_REQUIRE(s1 > s0, "gto: arena too small for one auxiliary shell");
    const auto [nt, nsmall] = triples.expand(dev_, orb_.nshell, s0, s1, d_tr);
    // Only full-triangle, direct, and erfc-screened transforms read holes left by screened pairs/triples.
    const i64 sxc = static_cast<i64>(nco) * nco;
    if (omega_ < 0.0 || (!row_index_ && pairs_.size() < static_cast<std::size_t>(orb_.nshell) * (orb_.nshell + 1) / 2))
      dev_.zero(x, sxc * cb * sizeof(double));
    pt.mark("setup");
    // Only the direct path transforms the full square. Stored fits use pack_3c.
    coulomb_3c(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, x - c0 * sxc, 1, nco, sxc,
               direct_, nsmall, omega_, triples.compact, cache, f32_int3c_ && single_giao());
    pt.mark("int3c");
    int pb = 0;
    for (int s = s0; s < s1; ++s) pb += 2 * aux_h_.shells[s].l + 1;
    if (aux_.nsph == aux_.ncart) pb = cb;
    fn(p0, pb, c0, cb, x, scr);
    pt.mark("transform_use");
    p0 += pb;
    s0 = s1;
  }
}

template <class F>
void GtoDf::raw_pass(i64 workspace, F&& fn) {
  const i64 tmp = i64(orb_.ncart) * orb_.nsph, nn = i64(orb_.nsph) * orb_.nsph;
  cartesian_blocks("direct", tmp + nn + workspace, [&](int p0, int pb, int c0, int cb, double* x, double* t) {
    double* z = t + tmp * cb;
    orb_to_sph(dev_, orb_, x, t, z, cb);
    sph_axis(dev_, aux_, p0, pb, c0, nn, 1, z, x);
    fn(p0, pb, static_cast<const double*>(x), z + nn * cb);
  });
}

void GtoDf::pack_exchange_raw(double* out) {
  ArenaScope sc(dev_.arena());
  const auto rows = fit_rows(orb_h_, pairs_, orb_.ncart, aux_.nsph);
  npair_ = rows.empty() ? npair() : static_cast<int>(rows.size());
  const int* active = upload_fit_rows(dev_, nao(), rows, row_index_);
  cartesian_blocks("exchange_raw", 0, [&](int p0, int pb, int c0, int, const double* x, double*) {
    pack_3c(dev_, orb_, aux_, p0, pb, c0, x, out + i64(p0) * npair_, active, npair_);
  });
}

// Simultaneous diagonalization of the projected two kernels. In column-major
// notation W below is W_J^T; V is Coulomb and W^T V W = I.  Diagonalizing
// M=(a-delta)I+W^T[(1-a)Vx+delta Vf]W=Q diag(l) Q^T before packing gives
// J=(CWQ)(CWQ)^T, K=(CWQ) diag(l) (CWQ)^T. The auxiliary bases carry no
// London phase: exactly the same maps act on the magnetic derivative of C.
void GtoDf::build_window(double a, double delta, double omega_x, double omega_f, double* w, double* scale) {
  const int n = naux_raw();
  const i64 nn = i64(n) * n;
  if (a == 0.0 && delta == 0.0 && omega_x == 0.0 && omega_f == 0.0) {
    // Reuse a precomputed (W_win, scale) from a sibling level with the identical auxiliary basis.
    LDFT_REQUIRE(omega_ == 0. && !b_ && !direct_ && w && scale, "gto: invalid cached Coulomb window");
    build(w, n);
    return;
  }
  LDFT_REQUIRE(omega_ == 0. && !b_ && !direct_ && a > 0. && a < 1. && delta < 0.
               && omega_x > 0. && omega_f > omega_x, "gto: invalid Coulomb window");
  {
    auto& ar = dev_.arena();
    ArenaScope scope(ar);
    auto* wt = ar.alloc<double>(nn);
    auto* v = ar.alloc<double>(nn);
    auto* tmp = ar.alloc<double>(nn);
    auto* q = ar.alloc<double>(nn);
    auto* eig = ar.alloc<double>(n);
    dev_.upload(wt, w, nn * sizeof(double));
    fill_auxiliary_metric(dev_, orb_, aux_, rys_, omega_x, v, false);
    fill_auxiliary_metric(dev_, orb_, aux_, rys_, omega_f, tmp, false);
    parallel_for(dev_, nn, [=] __device__(i64 i) { v[i] = (1. - a) * v[i] + delta * tmp[i]; });
    gemm(dev_, 'N', 'N', n, n, n, 1., v, n, wt, n, 0., tmp, n);
    gemm(dev_, 'T', 'N', n, n, n, 1., wt, n, tmp, n, 0., q, n);
    parallel_for(dev_, nn, [=] __device__(i64 i) {
      const int r = i % n, c = i / n;
      if (r == c) q[i] += a - delta;
      else if (r < c) q[i] = .5 * (q[i] + q[c + i64(r) * n]);
    });
    dense_solver::syevd_real(dev_, q, n, eig);
    gemm(dev_, 'N', 'N', n, n, n, 1., wt, n, q, n, 0., tmp, n);
    dev_.download(w, tmp, nn * sizeof(double));
    dev_.download(scale, eig, n * sizeof(double));
    for (int i = 0; i < n; ++i) {
      LDFT_REQUIRE(std::isfinite(scale[i]) && scale[i] > 0., "gto: nonpositive window weight");
      scale[i] = std::sqrt(scale[i]);
    }
  }
  build(w, n);
}

void GtoDf::window_view(GtoDf& j, const double* scale) {
  const int n = naux_raw();
  LDFT_REQUIRE(!w_ && !b_ && !direct_ && !work_host_ && omega_ == 0. && j.omega_ == 0.
               && j.exchange_in_core() && j.naux_raw() == n && j.naux() == n && j.nao() == nao()
               && !j.window_scale_ && !j.combined_exchange(), "gto: window requires matching resident J");
  // Distinct handles have independent streams; finish the only producer.
  j.dev_.sync();
  auto& ar = dev_.arena();
  const auto mark = ar.mark();
  double *s, *dst;
  try {
    s = ar.alloc<double>(n);
    dst = ar.alloc<double>(i64(n) * n);
    dev_.upload(s, scale, n * sizeof(double));
    // A scaled unpack supplies one sqrt(l); this map supplies the other in
    // raw London contractions, including the correlated projected K action.
    const auto* src = j.w_;
    parallel_for(dev_, i64(n) * n, [=] __device__(i64 i) { dst[i] = src[i] * s[i / n]; });
  } catch (...) {
    ar.release(mark);
    throw;
  }
  // The caller retains J only on success. Publish no alias before that point.
  window_scale_ = s;
  w_ = dst;
  b_ = j.b_;
  wj_ = j.w_;  // Borrow the Coulomb map for the unweighted J London leg.
  npair_ = j.npair_;
  row_index_ = j.row_index_;
  nd_ = naux_eff_ = n;
  pblk_ = j.pblk_;
}

GtoDf::WindowFields::~WindowFields() {
  if (packed) gpuFree(packed);
}

int GtoDf::window_fields(GtoDf& j, int no, std::size_t zbytes) {
  const i64 n = nao(), p = naux_raw();
  LDFT_REQUIRE(window_scale_ && no >= 0 && no < n, "gto: invalid London field lease");
  if (!no) {
    const int paths = fields_ ? fields_->paths : 0;
    if (fields_ == j.fields_) j.fields_.reset();
    fields_.reset();
    return paths;
  }
  if (fields_ || j.fields_) return 0;
  constexpr std::size_t gib = 1ULL << 30;
  const char* off = std::getenv("LOUPDFT_GTO_AOCACHE");
  const char* cap = std::getenv("LOUPDFT_GTO_AOCACHE_GIB");
  if ((off && std::string(off) == "0") || (cap && *cap)) return 0;
  const i64 tri = n * (n + 1) / 2;
  const auto column = 3 * sizeof(double) * tri;
  // Leave the common-window chart, the independent real-Z cache,
  // PostScfArenaGuard and the ordinary B unpack their original budgets.
  const i64 nv = n - no, m = nv * no;
  const auto chart = std::min<std::size_t>(gib, sizeof(float) * (p * m + m * (no + 1) * nv / 2));
  const auto post = 22 * sizeof(double) * p * (m + p) + gib;
  const auto extra = sizeof(float) * n * n * p + (64ULL << 20);
  std::size_t free, total;
  LDFT_CUDA(gpuMemGetInfo(&free, &total));
  // The chart rechecks free memory after the AO loan. Do not spend
  // that guard's last page on packed fields: device allocations are
  // rounded up, and the first JK launch may open another workspace.
  const auto reserve = (64ULL << 20) + std::max<std::size_t>(2 * (chart + zbytes),
                            chart + std::max(post, zbytes) + extra + std::max(total / 10, gib));
  if (reserve >= free) return 0;
  // The JK, transition and K tiles need not coincide. Save a prefix and
  // consume only wholly covered panels; an uncovered tile is recomputed.
  const std::size_t capacity = std::min<std::size_t>(free - reserve, 4 * gib);
  const auto orbital_bytes = 3 * sizeof(double) * n * no * p;
  const auto minimum = std::min<i64>(p, 128);
  const bool save = n >= 192 && orbital_bytes + minimum * column <= capacity && !single_giao();
  const auto budget = capacity - (save ? orbital_bytes : 0);
  // Reserve only full slabs on the partial path. A short unused
  // prefix cannot pay for a restore in the large London panels.
  const int columns = budget / column >= std::size_t(p) ? int(p) : int(budget / column / 64) * 64;
  if (columns < minimum) return 0;
  auto lease = std::make_shared<WindowFields>();
  lease->columns = columns;
  const auto bytes = columns * column;
  auto alloc = gpuMalloc(reinterpret_cast<void**>(&lease->packed), bytes + (save ? orbital_bytes : 0));
  if (alloc == gpuErrorMemoryAllocation) {
    (void)gpuGetLastError();
    return 0;
  }
  LDFT_CUDA(alloc);
  if (save) {
    lease->raw = lease->packed + bytes / sizeof(double);
    lease->no = no;
  }
  fields_ = j.fields_ = std::move(lease);
  return columns;
}

bool GtoDf::saved_orbitals(const std::vector<double>& centres, const double* coeff, int count) const {
  // A C caller may change occupied orbitals without changing the shape.
  // Compare the active tail on the host before using any raw moment.
  if (!coeff || !projected_fields(centres, true) || fields_->coeff.empty() || count > fields_->no) return false;
  const auto& saved = fields_->coeff;
  return std::equal(saved.end() - i64(nao()) * count, saved.end(), coeff);
}

const double* GtoDf::projected_fields(const std::vector<double>& centres, bool partial) const {
  if (!fields_ || (!partial && fields_->columns < naux_raw()) ||
      fields_->centres.empty() || fields_->centres != centres) return nullptr;
  const char* env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  return fields_->skip == !(env && std::string(env) == "0") ? fields_->packed : nullptr;
}

void GtoDf::build(const double* w, int naux_eff) {
  const int ns = orb_.nsph, nau_raw = aux_.nsph;
  LDFT_REQUIRE(naux_eff > 0 && naux_eff <= nau_raw, "gto: invalid compressed naux_eff " << naux_eff);
  const int nau = naux_eff;
  const i64 nn = static_cast<i64>(ns) * ns;
  if (nau < nau_raw) LDFT_REQUIRE(!direct_, "gto: compressed auxiliary basis requires stored B (not direct mode)");
  naux_eff_ = nau;
  b32_.release();
  london_ = {};
  auto& ar = dev_.arena();
  // Enable screened AO-pair row compaction for ALL stored dense fits (both resident and host-spilled):
  // cuts device B, pinned host B, staging blocks, and PCIe traffic by 3x-5x on extended molecules.
  const auto rows = !direct_ ? fit_rows(orb_h_, pairs_, orb_.ncart, nau) : std::vector<int>{};
  npair_ = rows.empty() ? npair() : static_cast<int>(rows.size());
  // LOUPDFT_GTO_UNPACK_MB: the block budget (tests: several blocks on small molecules)
  const char* ub_env = std::getenv("LOUPDFT_GTO_UNPACK_MB");
  const double ubytes = ub_env ? std::atof(ub_env) * 1024 * 1024 : kUnpackBytes;
  pblk_ = static_cast<int>(std::max<double>(1.0, std::min<double>(nau, ubytes / (8.0 * nn))));
  const i64 np = npair_;
  if (direct_) nd_ = 0;
  if (!direct_ && !b_ && !b_f32_ && !bh_) {
    // Optional mixed-precision resident storage for spectrally compressed fits (LOUPDFT_GTO_STORE_B_F32=1):
    // keep an FP32 copy of B resident on GPU (halving VRAM and doubling unpack bandwidth during FP32 SCF)
    // while storing exact FP64 B in pinned host RAM (bh_, streamed overlapped during final FP64 SCF polish).
    const char* sf = std::getenv("LOUPDFT_GTO_STORE_B_F32");
    const bool store_f32 = (sf && sf[0] == '1' && nau < nau_raw && ndev_req_ != 0);
    if (store_f32) {
      nd_ = 0;
      b_f32_ = ar.alloc<float>(np * nau);
    } else {
      // device columns: all, or the requested number rounded down to whole unpack blocks
      nd_ = ndev_req_ < 0 || ndev_req_ >= nau ? nau : std::max(0, ndev_req_ / pblk_ * pblk_);
      if (nd_ > 0) b_ = ar.alloc<double>(np * nd_);
    }
    if (!rows.empty()) row_index_ = ar.alloc_zero<int>(npair());
    if (nd_ < nau) {
      const std::size_t h_elems = static_cast<std::size_t>(np) * (nau - nd_);
      if (store_f32) {
        // Pageable host backup for single final FP64 SCF polish avoids 1.5-4.0 s Linux gpuMallocHost pinning.
        bh_ = new (std::nothrow) double[h_elems];
        if (!bh_)
          throw std::runtime_error("gto: cannot allocate " + std::to_string((h_elems * sizeof(double)) / 1073741824.0) +
                                   " GiB of host memory for FP64 B backup");
        bh_pinned_ = false;
      } else {
        void* hp = nullptr;
        const std::size_t hb = h_elems * sizeof(double);
        if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
          throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) +
                                   " GiB of host memory for B (split / host mode)");
        bh_ = static_cast<double*>(hp);
        bh_pinned_ = true;
      }
      // two staging blocks and the copy stream (LOUPDFT_GTO_STAGE=0: GPU reads pinned host part directly;
      // pageable bh_ from store_f32 must always stage through device buffers).
      const char* se = std::getenv("LOUPDFT_GTO_STAGE");
      if (!bh_pinned_ || !se || std::atoi(se) != 0) {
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
  if (w) dev_.upload(w_, w, static_cast<std::size_t>(nau) * nau_raw * sizeof(double));  // column-major W^T
  w_lower_ = (nau == nau_raw);
  for (int i = 0; w && i < nau && w_lower_; ++i)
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
    // Spectrally compressed build (smooth erf(omega r)/r kernel): B = B_raw W_r^T (np x nau).
    if (np == 0) return;
    if (nd_ == nau) {
      // Entire compressed B fits on device: buffer packed 3-center columns into k_buf-wide panels
      // so gemm engages Ozaki INT8 Tensor Cores (k >= 16) instead of falling back to native FP64
      // on small cartesian_blocks chunks and thrashing HBM on b_.
      ArenaScope packing(ar);
      const int* active = upload_fit_rows(dev_, ns, rows, row_index_);
      const std::size_t room_p = ar.capacity() - ar.used();
      const i64 col_b = std::max<i64>(np * static_cast<i64>(sizeof(double)), 1LL);
      const int k_buf = static_cast<int>(
          std::min<i64>({static_cast<i64>(nau_raw), 512LL, static_cast<i64>((room_p * 30 / 100) / col_b)}));
      if (k_buf >= 32) {
        double* bp_buf = ar.alloc<double>(np * k_buf);
        int acc_p0 = 0, acc_cols = 0;
        bool b_init = false;
        auto flush_acc = [&]() {
          if (acc_cols <= 0) return;
          gemm(dev_, 'N', 'N', static_cast<int>(np), nd_, acc_cols, 1.0, bp_buf, static_cast<int>(np),
               w_ + acc_p0, nau_raw, b_init ? 1.0 : 0.0, b_, static_cast<int>(np));
          b_init = true;
          acc_p0 += acc_cols;
          acc_cols = 0;
        };
        cartesian_blocks("build", 0, [&](int p0, int pb, int c0, int, const double* x, double*) {
          if (pb > k_buf) {
            flush_acc();
            ArenaScope sc_one(ar);
            double* bp_tmp = ar.alloc<double>(np * pb);
            pack_3c(dev_, orb_, aux_, p0, pb, c0, x, bp_tmp, active, npair_);
            gemm(dev_, 'N', 'N', static_cast<int>(np), nd_, pb, 1.0, bp_tmp, static_cast<int>(np),
                 w_ + p0, nau_raw, b_init ? 1.0 : 0.0, b_, static_cast<int>(np));
            b_init = true;
            acc_p0 = p0 + pb;
            return;
          }
          if (acc_cols + pb > k_buf) flush_acc();
          pack_3c(dev_, orb_, aux_, p0, pb, c0, x, bp_buf + static_cast<i64>(acc_cols) * np, active, npair_);
          acc_cols += pb;
        });
        flush_acc();
        if (!b_init) dev_.zero(b_, static_cast<std::size_t>(np) * nd_ * sizeof(double));
        return;
      }
      dev_.zero(b_, static_cast<std::size_t>(np) * nd_ * sizeof(double));
      cartesian_blocks("build", np, [&](int p0, int pb, int c0, int, const double* x, double* bp) {
        pack_3c(dev_, orb_, aux_, p0, pb, c0, x, bp, active, npair_);
        gemm(dev_, 'N', 'N', static_cast<int>(np), nd_, pb, 1.0, bp, static_cast<int>(np), w_ + p0, nau_raw, 1.0, b_,
             static_cast<int>(np));
      });
      return;
    }

    // Host-spilled compressed build (nd_ < nau): instead of downloading np x (nau - nd_) on every
    // cartesian_blocks chunk (O(nblocks) PCIe passes + tiny-k GEMMs), stream raw B_raw once into a
    // temporary host super-block (up to all nau_raw columns in 1 pass) and contract B <- B_raw W_r^T
    // in contiguous row panels with large-k GPU GEMMs (single write-only PCIe pass into bh_!).
    const int nh = nau - nd_;
    auto host_mem_avail = []() -> std::size_t {
      std::ifstream in("/proc/meminfo");
      std::string key;
      std::size_t kb = 0;
      while (in >> key >> kb) {
        if (key == "MemAvailable:") return kb * 1024ULL;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      }
      return 0;
    };
    const std::size_t col_bytes = static_cast<std::size_t>(np) * sizeof(double);
    int p_super = nau_raw;
    if (const char* ce = std::getenv("LOUPDFT_GTO_COMP_RAW_COLS"); ce && *ce) {
      p_super = std::clamp(std::atoi(ce), 1, nau_raw);
    } else {
      std::size_t cap_b = std::size_t(32) << 30;  // 32 GiB default -> 1-pass on workstations
      if (const char* me = std::getenv("LOUPDFT_GTO_COMP_RAW_MB"); me && *me) {
        cap_b = std::max<std::size_t>(1, std::strtoull(me, nullptr, 10)) << 20;
      } else if (const std::size_t avail = host_mem_avail(); avail > 0) {
        cap_b = std::min(cap_b, static_cast<std::size_t>(0.55 * static_cast<double>(avail)));
      }
      p_super = static_cast<int>(std::clamp<std::size_t>(cap_b / std::max<std::size_t>(col_bytes, 1ULL), 1, nau_raw));
    }
    // Uninitialized allocation (default-init, no single-thread zero-fill): parallel first-touch in memcpy!
    std::unique_ptr<double[]> bh_raw;
    while (p_super >= 1) {
      bh_raw.reset(new (std::nothrow) double[static_cast<std::size_t>(np) * p_super]);
      if (bh_raw) break;
      p_super /= 2;
    }
    LDFT_REQUIRE(bh_raw != nullptr, "gto: failed to allocate host buffer for compressed B_raw");

    // Reusable pinned host staging buffer (<= 256 MiB, sized down for small molecules).
    const i64 pin_min = std::max<i64>(nau_raw, nau);
    const i64 pin_want =
        std::max<i64>(pin_min, std::min<i64>(i64(32) << 20, np * static_cast<i64>(std::max(p_super, nau))));
    double* h_pin_raw = nullptr;
    std::vector<double> h_pin_vec;
    double* h_pin = nullptr;
    i64 pin_doubles = 0;
    for (i64 try_d : {pin_want, std::min(pin_want, i64(8) << 20), std::min(pin_want, i64(2) << 20), pin_min}) {
      if (try_d <= 0) continue;
      void* sp = nullptr;
      if (gpuMallocHost(&sp, static_cast<std::size_t>(try_d) * sizeof(double)) == gpuSuccess && sp) {
        h_pin_raw = static_cast<double*>(sp);
        h_pin = h_pin_raw;
        pin_doubles = try_d;
        break;
      }
    }
    if (!h_pin) {
      h_pin_vec.resize(static_cast<std::size_t>(pin_want));
      h_pin = h_pin_vec.data();
      pin_doubles = pin_want;
    }
    struct PinGuard {
      double* p;
      ~PinGuard() {
        if (p) gpuFreeHost(p);
      }
    } pin_guard{h_pin_raw};

    bool first_flush = true;
    auto flush_raw = [&](int buf_p0, int buf_cols) {
      if (buf_cols <= 0) return;
      ArenaScope sc_f(ar);
      const std::size_t room_b = ar.capacity() - ar.used();
      // Keep >= 55% of free GPU arena available for Ozaki INT8 gemm_f64 workspace.
      const i64 max_kb = std::max<i64>(
          16, static_cast<i64>(0.25 * static_cast<double>(room_b) / std::max<double>(8.0 * static_cast<double>(nau), 1.0)));
      const int kb = static_cast<int>(std::min<i64>({static_cast<i64>(buf_cols), 16384LL, max_kb, pin_doubles}));
      const bool can_pipe =
          (h_pin_raw != nullptr) && (kb == buf_cols) && (np > 1) && (pin_doubles >= 2 * (static_cast<i64>(kb) + nh));

      if (can_pipe) {
        // Double-buffered pinned row-panel pipeline overlapping CPU pack/scatter, H2D, GPU GEMM, and D2H.
        ensure_pipe();
        auto cs = static_cast<gpuStream_t>(copy_stream_);
        const i64 half_pin = pin_doubles / 2;
        const i64 gpu_cap_d = std::min<i64>(i64(64) << 20, static_cast<i64>((0.35 * static_cast<double>(room_b)) / 8.0));
        const i64 nr_gpu = gpu_cap_d / std::max<i64>(1, 2 * (static_cast<i64>(kb) + nau));
        const i64 nr_pin = half_pin / std::max<i64>(1, static_cast<i64>(kb) + nh);
        const i64 nr = std::min<i64>({np, nr_gpu, nr_pin});
        if (nr >= 1 && (np > nr)) {
          double* d_in_s[2] = {ar.alloc<double>(nr * kb), ar.alloc<double>(nr * kb)};
          double* d_out_s[2] = {ar.alloc<double>(nr * nau), ar.alloc<double>(nr * nau)};
          double* h_in_s[2] = {h_pin, h_pin + half_pin};
          double* h_out_s[2] = {h_pin + nr * kb, h_pin + half_pin + nr * kb};
          gpuEvent_t ev_h2d[2] = {nullptr, nullptr};
          gpuEvent_t ev_gemm[2] = {nullptr, nullptr};
          gpuEvent_t ev_d2h[2] = {nullptr, nullptr};
          for (int s = 0; s < 2; ++s) {
            LDFT_CUDA(gpuEventCreateWithFlags(&ev_h2d[s], gpuEventDisableTiming));
            LDFT_CUDA(gpuEventCreateWithFlags(&ev_gemm[s], gpuEventDisableTiming));
            LDFT_CUDA(gpuEventCreateWithFlags(&ev_d2h[s], gpuEventDisableTiming));
          }
          struct EvGuard {
            gpuEvent_t* a;
            gpuEvent_t* b;
            gpuEvent_t* c;
            ~EvGuard() {
              for (int s = 0; s < 2; ++s) {
                if (a[s]) gpuEventDestroy(a[s]);
                if (b[s]) gpuEventDestroy(b[s]);
                if (c[s]) gpuEventDestroy(c[s]);
              }
            }
          } eg{ev_h2d, ev_gemm, ev_d2h};

          struct Pending {
            bool active = false;
            i64 r0 = 0;
            i64 m = 0;
          } pend[2];

          auto finish_slot = [&](int s) {
            if (!pend[s].active) return;
            LDFT_CUDA(gpuEventSynchronize(ev_d2h[s]));
            const double* src_pin = h_out_s[s];
            const i64 r0_p = pend[s].r0;
            const i64 m_p = pend[s].m;
            if (first_flush) {
#pragma omp parallel for schedule(static)
              for (int q = 0; q < nh; ++q)
                std::memcpy(bh_ + static_cast<i64>(q) * np + r0_p, src_pin + static_cast<i64>(q) * m_p,
                            static_cast<std::size_t>(m_p) * sizeof(double));
            } else {
#pragma omp parallel for schedule(static)
              for (int q = 0; q < nh; ++q) {
                double* dst = bh_ + static_cast<i64>(q) * np + r0_p;
                const double* src = src_pin + static_cast<i64>(q) * m_p;
                for (i64 r = 0; r < m_p; ++r) dst[r] += src[r];
              }
            }
            pend[s].active = false;
          };

          int slot_idx = 0;
          for (i64 r0 = 0; r0 < np; r0 += nr, ++slot_idx) {
            const int s = slot_idx & 1;
            finish_slot(s);
            const i64 m = std::min(nr, np - r0);
            const double* src_base = bh_raw.get() + r0;
            double* dst_pin = h_in_s[s];
#pragma omp parallel for schedule(static)
            for (int c = 0; c < buf_cols; ++c)
              std::memcpy(dst_pin + static_cast<i64>(c) * m, src_base + static_cast<i64>(c) * np,
                          static_cast<std::size_t>(m) * sizeof(double));
            LDFT_CUDA(gpuMemcpyAsync(d_in_s[s], h_in_s[s], static_cast<std::size_t>(m) * buf_cols * sizeof(double),
                                     gpuMemcpyHostToDevice, cs));
            LDFT_CUDA(gpuEventRecord(ev_h2d[s], cs));
            LDFT_CUDA(gpuStreamWaitEvent(dev_.stream(), ev_h2d[s], 0));
            gemm(dev_, 'N', 'N', static_cast<int>(m), nau, buf_cols, 1.0, d_in_s[s], static_cast<int>(m), w_ + buf_p0,
                 nau_raw, 0.0, d_out_s[s], static_cast<int>(m));
            if (nd_ > 0) {
              double* bd = b_ + r0;
              const double* tt = d_out_s[s];
              const i64 ld_b = np;
              const bool overwrite = first_flush;
              parallel_for(dev_, m * nd_, [bd, tt, m, ld_b, overwrite] __device__(i64 i) {
                const i64 r = i % m, q = i / m;
                double* dst = bd + q * ld_b + r;
                *dst = overwrite ? tt[i] : (*dst + tt[i]);
              });
            }
            if (b_f32_) {
              float* bf = b_f32_ + r0;
              const double* tt = d_out_s[s];
              const i64 ld_b = np;
              const bool overwrite = first_flush;
              parallel_for(dev_, m * nau, [bf, tt, m, ld_b, overwrite] __device__(i64 i) {
                const i64 r = i % m, q = i / m;
                float* dst = bf + q * ld_b + r;
                *dst = overwrite ? static_cast<float>(tt[i]) : static_cast<float>(static_cast<double>(*dst) + tt[i]);
              });
            }
            LDFT_CUDA(gpuEventRecord(ev_gemm[s], dev_.stream()));
            LDFT_CUDA(gpuStreamWaitEvent(cs, ev_gemm[s], 0));
            LDFT_CUDA(gpuMemcpyAsync(h_out_s[s], d_out_s[s] + static_cast<i64>(nd_) * m,
                                     static_cast<std::size_t>(m) * nh * sizeof(double), gpuMemcpyDeviceToHost, cs));
            LDFT_CUDA(gpuEventRecord(ev_d2h[s], cs));
            pend[s] = Pending{true, r0, m};
          }
          finish_slot(0);
          finish_slot(1);
          dev_.sync();
          first_flush = false;
          return;
        }
      }

      const i64 gpu_cap_d = std::min<i64>(i64(64) << 20, static_cast<i64>((0.35 * static_cast<double>(room_b)) / 8.0));
      const i64 nr_gpu = std::max<i64>(1, gpu_cap_d / std::max<i64>(1, static_cast<i64>(kb) + nau));
      const i64 nr_pin = std::max<i64>(1, pin_doubles / std::max<i64>(1, std::max(kb, nh)));
      const i64 nr = std::min<i64>({np, nr_gpu, nr_pin});
      double* d_in = ar.alloc<double>(nr * kb);
      double* d_out = ar.alloc<double>(nr * nau);

      for (i64 r0 = 0; r0 < np; r0 += nr) {
        const i64 m = std::min(nr, np - r0);
        for (int k0 = 0; k0 < buf_cols; k0 += kb) {
          const int kc = std::min(kb, buf_cols - k0);
          const double* src_base = bh_raw.get() + static_cast<i64>(k0) * np + r0;
          double* dst_pin = h_pin;
#pragma omp parallel for schedule(static)
          for (int c = 0; c < kc; ++c)
            std::memcpy(dst_pin + static_cast<i64>(c) * m, src_base + static_cast<i64>(c) * np,
                        static_cast<std::size_t>(m) * sizeof(double));
          dev_.upload(d_in, h_pin, static_cast<std::size_t>(m) * kc * sizeof(double));
          gemm(dev_, 'N', 'N', static_cast<int>(m), nau, kc, 1.0, d_in, static_cast<int>(m), w_ + buf_p0 + k0, nau_raw,
               k0 == 0 ? 0.0 : 1.0, d_out, static_cast<int>(m));
        }
        if (nd_ > 0) {
          double* bd = b_ + r0;
          const double* tt = d_out;
          const i64 ld_b = np;
          const bool overwrite = first_flush;
          parallel_for(dev_, m * nd_, [bd, tt, m, ld_b, overwrite] __device__(i64 i) {
            const i64 r = i % m, q = i / m;
            double* dst = bd + q * ld_b + r;
            *dst = overwrite ? tt[i] : (*dst + tt[i]);
          });
        }
        if (b_f32_) {
          float* bf = b_f32_ + r0;
          const double* tt = d_out;
          const i64 ld_b = np;
          const bool overwrite = first_flush;
          parallel_for(dev_, m * nau, [bf, tt, m, ld_b, overwrite] __device__(i64 i) {
            const i64 r = i % m, q = i / m;
            float* dst = bf + q * ld_b + r;
            *dst = overwrite ? static_cast<float>(tt[i]) : static_cast<float>(static_cast<double>(*dst) + tt[i]);
          });
        }
        dev_.download(h_pin, d_out + static_cast<i64>(nd_) * m, static_cast<std::size_t>(m) * nh * sizeof(double));
        const double* src_pin = h_pin;
        if (first_flush) {
#pragma omp parallel for schedule(static)
          for (int q = 0; q < nh; ++q)
            std::memcpy(bh_ + static_cast<i64>(q) * np + r0, src_pin + static_cast<i64>(q) * m,
                        static_cast<std::size_t>(m) * sizeof(double));
        } else {
#pragma omp parallel for schedule(static)
          for (int q = 0; q < nh; ++q) {
            double* dst = bh_ + static_cast<i64>(q) * np + r0;
            const double* src = src_pin + static_cast<i64>(q) * m;
            for (i64 r = 0; r < m; ++r) dst[r] += src[r];
          }
        }
      }
      first_flush = false;
    };

    int buf_p0 = 0;
    int buf_cols = 0;
    {
      ArenaScope packing(ar);
      const int* active = upload_fit_rows(dev_, ns, rows, row_index_);
      cartesian_blocks("build", np, [&](int p0, int pb, int c0, int, const double* x, double* bp) {
        pack_3c(dev_, orb_, aux_, p0, pb, c0, x, bp, active, npair_);
        int off = 0;
        while (off < pb) {
          if (buf_cols == p_super) {
            flush_raw(buf_p0, buf_cols);
            buf_p0 += buf_cols;
            buf_cols = 0;
          }
          const int nc = std::min(pb - off, p_super - buf_cols);
          const i64 n_el = np * nc;
          double* dst_raw = bh_raw.get() + static_cast<i64>(buf_cols) * np;
          const double* src_bp = bp + static_cast<i64>(off) * np;
          for (i64 e0 = 0; e0 < n_el; e0 += pin_doubles) {
            const i64 ne = std::min(pin_doubles, n_el - e0);
            dev_.download(h_pin, src_bp + e0, static_cast<std::size_t>(ne) * sizeof(double));
            constexpr i64 kStripe = i64(1) << 20;  // 8 MiB stripes for parallel first-touch
            const i64 nst = (ne + kStripe - 1) / kStripe;
#pragma omp parallel for schedule(static)
            for (i64 s = 0; s < nst; ++s) {
              const i64 a = s * kStripe;
              const i64 len = std::min(kStripe, ne - a);
              std::memcpy(dst_raw + e0 + a, h_pin + a, static_cast<std::size_t>(len) * sizeof(double));
            }
          }
          buf_cols += nc;
          off += nc;
        }
      });
    }
    if (buf_cols > 0) {
      PhaseTimer pt(dev_, "build");
      flush_raw(buf_p0, buf_cols);
      pt.mark("fit_W_comp");
    }
    return;
  }
  {
    ArenaScope packing(ar);
    const int* active = upload_fit_rows(dev_, ns, rows, row_index_);
    cartesian_blocks("build", 0, [&](int p0, int pb, int c0, int, const double* x, double*) {
      const int device = std::clamp(nd_ - p0, 0, pb);
      if (device) pack_3c(dev_, orb_, aux_, p0, device, c0, x, b_ + p0 * np, active, npair_);
      if (device < pb)
        pack_3c(dev_, orb_, aux_, p0 + device, pb - device, c0, x, bh_ + (p0 + device - nd_) * np, active, npair_);
    });
  }
  ArenaScope sc(ar);
  PhaseTimer pt(dev_, "build");
  // B <- B_raw W^T, in chunks of pair rows. When split to host (nd < nau), stage each row chunk
  // of bh_ onto device once (avoiding repeated zero-copy PCIe GEMM reads and uncoalesced PCIe stores).
  const int nd = nd_;
  const int nh = nau - nd;
  const i64 room2 = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  const i64 per_row_words = 4 * static_cast<i64>(nau) + (nh > 0 ? static_cast<i64>(nh) : 0);
  const i64 nr = std::min<i64>(np, std::max<i64>(1, room2 / std::max<i64>(per_row_words, 1)));
  double* t = ar.alloc<double>(nr * nau);
  double* d_bh = (nh > 0) ? ar.alloc<double>(nr * nh) : nullptr;
  for (i64 r0 = 0; r0 < np; r0 += nr) {
    const i64 m = std::min(nr, np - r0);
    if (nh > 0) {
      LDFT_CUDA(gpuMemcpy2DAsync(d_bh, static_cast<std::size_t>(m) * sizeof(double), bh_ + r0,
                                 static_cast<std::size_t>(np) * sizeof(double),
                                 static_cast<std::size_t>(m) * sizeof(double), nh, gpuMemcpyHostToDevice,
                                 dev_.stream()));
    }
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
        gemm(dev_, 'N', 'N', static_cast<int>(m), nq, kq - nd, 1.0, d_bh, static_cast<int>(m), wq + nd, nau,
             kd > 0 ? 1.0 : 0.0, tq, static_cast<int>(m));
    }
    if (nd > 0) {
      double* bd = b_ + r0;
      const double* tt = t;
      parallel_for(dev_, m * nd, [=] __device__(i64 i) {
        const i64 r = i % m, q = i / m;
        bd[q * np + r] = tt[i];
      });
    }
    if (nh > 0) {
      LDFT_CUDA(gpuMemcpy2DAsync(bh_ + r0, static_cast<std::size_t>(np) * sizeof(double),
                                 t + static_cast<i64>(nd) * m, static_cast<std::size_t>(m) * sizeof(double),
                                 static_cast<std::size_t>(m) * sizeof(double), nh, gpuMemcpyDeviceToHost,
                                 dev_.stream()));
    }
  }
  if (nh > 0) dev_.sync();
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
  pack_sym_d(dev_, d, ns, dp, row_index_);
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
  gemm(dev_, 'N', 'N', nau, 1, nau, 1.0, window_scale_ ? wj_ : w_, nau, cw, nau, 0.0, c_raw, nau);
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
  unpack_sym_j(dev_, jp, ns, j, row_index_);
}

void GtoDf::coulomb(const double* d, double* j) {
  LDFT_REQUIRE(!window_scale_, "gto: K-only shared window view cannot supply J");
  LDFT_REQUIRE(!combined_exchange(), "gto: weighted exchange is K-only; use the Coulomb fit for J");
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
    pack_sym_d(dev_, d, ns, dp, row_index_);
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
  unpack_sym_j(dev_, jp, ns, j, row_index_);
}

void GtoDf::exchange(const double* x, const double* y, int ncol, double* k) {
  if (direct_) return direct_exchange(x, 1, y, ncol, k, true);
  if (k_single_) {
    const char* tf = std::getenv("LOUPDFT_GTO_K_TF32");
    return exchange_single(x, y, ncol, k, tf && tf[0] == '1');
  }
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = naux_eff_;
  const i64 ub = static_cast<i64>(ns) * pblk_;  // rows of one unpacked block: (m, p)
  const bool sym_tri = (x == y && ns > 512);
  double* k_acc = sym_tri ? ar.alloc_zero<double>(static_cast<i64>(ns) * ns) : nullptr;
  double* u = ar.alloc<double>(ub * ns);
  const i64 room = static_cast<i64>(ar.capacity() - ar.used()) / 8 - 1024;
  // Leave >= 50% of remaining arena free for Ozaki-I INT8 slices in gemm_f64 on weak-FP64 GPUs.
  const i64 denom = (x == y) ? (3 * ub) : (5 * ub);
  const int cc = static_cast<int>(std::min<i64>(ncol, std::max<i64>(1, room / std::max<i64>(denom, 1))));
  double* bx = ar.alloc<double>(ub * cc);
  double* by = (x == y) ? bx : ar.alloc<double>(ub * cc);
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0);
    const int rows = ns * pb;
    unpack(p0, pb, u);
    for (int i0 = 0; i0 < ncol; i0 += cc) {
      const int nc = std::min(cc, ncol - i0);
      // (B X)[m + p nao, i]; as an nao x (pb nc) matrix its columns are (p, i)
      gemm_f64(dev_, 'N', 'N', rows, nc, ns, 1.0, u, rows, x + static_cast<i64>(i0) * ns, ns, 0.0, bx, rows);
      if (y != x) gemm_f64(dev_, 'N', 'N', rows, nc, ns, 1.0, u, rows, y + static_cast<i64>(i0) * ns, ns, 0.0, by, rows);
      if (sym_tri) {
        // Symmetric K[X, X]: accumulate lower triangle only via 384-col strips (~1.9x fewer Ozaki FLOPs).
        constexpr int kPanel = 384;
        for (int j = 0; j < ns;) {
          const int rj = ns - j;
          const int wj = (rj > kPanel + 64) ? kPanel : rj;
          gemm_f64(dev_, 'N', 'T', rj, wj, pb * nc, 1.0, bx + j, ns, bx + j, ns, 1.0,
                   k_acc + static_cast<i64>(j) * (ns + 1), ns);
          j += wj;
        }
      } else {
        gemm_f64(dev_, 'N', 'T', ns, ns, pb * nc, 1.0, bx, ns, by, ns, 1.0, k, ns);
      }
    }
  }
  if (sym_tri) {
    const i64 n64 = ns;
    parallel_for(dev_, n64 * n64, [=] __device__(i64 idx) {
      const i64 r = idx % n64, c = idx / n64;
      const i64 lo = (r >= c) ? (r + c * n64) : (c + r * n64);
      k[idx] += k_acc[lo];
    });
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

void GtoDf::nmr_transitions(const double* co, int nocc, int ncore, const double* cv, int nv,
                            const double* c1, const double* london, double* b0, double* b1, Arena::Tail moments) const {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int ns = nao(), nau = naux(), no = nocc - ncore;
  const i64 nn = i64(ns) * ns, nod = i64(no) * nv, nbuf = nod * nau;
  const i64 ub = i64(ns) * pblk_;
  double* u = ar.alloc<double>(ub * ns);
  const i64 room = i64(ar.capacity() - ar.used()) / 8 - 1024;
  const i64 per_o = i64(2 * ns + nv) * pblk_;
  const int cc = static_cast<int>(std::min<i64>(no, std::max<i64>(1, room / (2 * per_o))));
  double* bx = ar.alloc<double>(ub * cc);
  double* dx = ar.alloc<double>(ub * cc);
  double* z = ar.alloc<double>(i64(nv) * pblk_ * cc);
  const i64 oo = i64(nau) * no * nocc;
  double* saved = static_cast<double*>(moments.data);
  if (ar.valid(moments)) {
    // At entry only, B0 holds -C_act^T G_x Co in raw auxiliary order.
    // Fit all three directions in one product before overwriting B0/B1.
    corr_gemm(dev_, 'T', 'T', nau, 3 * no * nocc, nau, 1., w_, nau, b0, 3 * no * nocc, 0., b1, nau);
    if (ar.valid(moments)) {
      parallel_for(dev_, 3 * oo, [=] __device__(i64 k) {
        const i64 p = k % nau, j = (k / nau) % no, ix = k / (i64(nau) * no);
        saved[oo + j + no * (p + nau * ix)] = b1[k];
      });
    }
  }
  for (int p0 = 0; p0 < nau; p0 += pblk_) {
    const int pb = std::min(pblk_, nau - p0), rows = ns * pb;
    unpack(p0, pb, u);
    for (int i0 = 0; i0 < no; i0 += cc) {
      const int nc = std::min(cc, no - i0);
      const i64 off = i64(i0 + ncore) * ns;
      auto left = [&](const double* o, double* out) {
        corr_gemm(dev_, 'N', 'N', rows, nc, ns, 1., u, rows, o + off, ns, 0., out, rows);
      };
      auto right = [&](const double* v, const double* tmp, int x, int sign) {
        corr_gemm(dev_, 'T', 'N', nv, pb * nc, ns, 1., v, ns, tmp, ns, 0., z, nv);
        parallel_for(dev_, i64(nv) * pb * nc, [=] __device__(i64 k) {
          const i64 p = p0 + (k / nv) % pb;
          const i64 ia = (i0 + k / (i64(nv) * pb)) * nv + k % nv;
          const i64 r = x * nbuf + p * nod + ia;
          if (!sign) b0[r] = z[k];
          else if (sign < 0) b1[r] = london[x * nbuf + ia * nau + p] - z[k];
          else b1[r] += z[k];
        });
      };
      // The occupied right contractions share both B_P Co and B_P C1_o
      // with the ordinary transitions. Keep [I,P,j], including core I.
      auto store = [&](int set) {
        if (!ar.valid(moments)) return;
        parallel_for(dev_, i64(nocc) * pb * nc, [=] __device__(i64 k) {
          const i64 I = k % nocc, p = (k / nocc) % pb, j = i0 + k / (i64(nocc) * pb);
          double& dst = saved[set * oo + j + no * (p0 + p + i64(nau) * I)];
          if (set) dst += z[k];
          else dst = z[k];
        });
      };
      left(co, bx);
      right(cv, bx, 0, 0);
      if (ar.valid(moments)) {
        corr_gemm(dev_, 'T', 'N', nocc, pb * nc, ns, 1., co, ns, bx, ns, 0., z, nocc);
        store(0);
      }
      for (int x = 0; x < 3; ++x) {
        left(c1 + x * nn, dx);
        right(cv, dx, x, -1);
        right(c1 + x * nn + i64(nocc) * ns, bx, x, 1);
        if (ar.valid(moments)) {
          corr_gemm(dev_, 'T', 'N', nocc, pb * nc, ns, 1., c1 + x * nn, ns, bx, ns, 0., z, nocc);
          corr_gemm(dev_, 'T', 'N', nocc, pb * nc, ns, -1., co, ns, dx, ns, 1., z, nocc);
          store(1 + x);
        }
      }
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

void GtoDf::mo_ov_tensor_f32_to_host(const double* co, int nocc, const double* cv, int nvirt, float* h_bia) const {
  LDFT_REQUIRE(!direct_, "gto: mo_ov_tensor_f32_to_host requires stored B (not direct mode)");
  if (nocc <= 0 || nvirt <= 0) return;
  ArenaScope sc(dev_.arena());
  auto& ar = dev_.arena();
  const int ns = orb_.nsph, nau = naux_eff_;
  const i64 ub = static_cast<i64>(ns) * pblk_;
  const i64 nov = static_cast<i64>(nocc) * nvirt;
  float* u = ar.alloc<float>(ub * ns);
  float* cof = ar.alloc<float>(static_cast<i64>(ns) * nocc);
  float* cvf = ar.alloc<float>(static_cast<i64>(ns) * nvirt);
  parallel_for(dev_, static_cast<i64>(ns) * nocc, [=] __device__(i64 i) { cof[i] = static_cast<float>(co[i]); });
  parallel_for(dev_, static_cast<i64>(ns) * nvirt, [=] __device__(i64 i) { cvf[i] = static_cast<float>(cv[i]); });

  const std::size_t free_f = (ar.capacity() > ar.used()) ? ((ar.capacity() - ar.used()) / sizeof(float)) : 0;
  // Reserve enough for bx (all nocc cols at once when possible) and a <=256 MiB output slab.
  const std::size_t slab_cap_f = std::min<std::size_t>(std::size_t(64) << 20, free_f / 2);
  int p_slab = static_cast<int>(std::max<std::size_t>(1, slab_cap_f / std::max<std::size_t>(static_cast<std::size_t>(nov), 1)));
  if (p_slab >= pblk_) p_slab = (p_slab / pblk_) * pblk_;
  p_slab = std::clamp(p_slab, 1, nau);
  const int pb_step = std::min(pblk_, p_slab);
  float* d_slab = ar.alloc<float>(static_cast<i64>(p_slab) * nov);
  const i64 room = static_cast<i64>((ar.capacity() - ar.used()) / sizeof(float)) - 1024;
  const int cc = static_cast<int>(std::min<i64>(nocc, std::max<i64>(1, room / std::max<i64>(static_cast<i64>(ns) * pb_step, 1))));
  float* bx = ar.alloc<float>(static_cast<i64>(ns) * pb_step * cc);

  void* hp = nullptr;
  const std::size_t slab_bytes = static_cast<std::size_t>(p_slab) * static_cast<std::size_t>(nov) * sizeof(float);
  std::vector<float> h_vec;
  float* h_slab = nullptr;
  if (gpuMallocHost(&hp, slab_bytes) == gpuSuccess && hp) {
    h_slab = static_cast<float*>(hp);
  } else {
    h_vec.resize(static_cast<std::size_t>(p_slab) * static_cast<std::size_t>(nov));
    h_slab = h_vec.data();
  }
  struct PinSlabGuard {
    void* p;
    ~PinSlabGuard() {
      if (p) gpuFreeHost(p);
    }
  } pin_guard{hp};

  for (int ps0 = 0; ps0 < nau; ps0 += p_slab) {
    const int ps_cur = std::min(p_slab, nau - ps0);
    const i64 slab_stride = static_cast<i64>(ps_cur) * nvirt;
    for (int p0 = ps0; p0 < ps0 + ps_cur; p0 += pb_step) {
      const int pb = std::min(pb_step, ps0 + ps_cur - p0);
      const int rows = ns * pb;
      const float* uu = ublock32(p0, pb, u);
      for (int i0 = 0; i0 < nocc; i0 += cc) {
        const int nc = std::min(cc, nocc - i0);
        gemm_batched(dev_, 'N', 'N', rows, nc, ns, 1.0f, uu, rows, 0, cof + static_cast<i64>(i0) * ns, ns, 0, 0.0f, bx,
                     rows, 0, 1);
        gemm_batched(dev_, 'T', 'N', pb, nvirt, ns, 1.0f, bx, ns, rows, cvf, ns, 0, 0.0f,
                     d_slab + (p0 - ps0) + slab_stride * i0, ps_cur, slab_stride, nc);
      }
    }
    dev_.download(h_slab, d_slab, static_cast<std::size_t>(ps_cur) * static_cast<std::size_t>(nov) * sizeof(float));
#pragma omp parallel for schedule(static)
    for (i64 ia = 0; ia < nov; ++ia) {
      std::memcpy(h_bia + ps0 + ia * nau, h_slab + ia * ps_cur, static_cast<std::size_t>(ps_cur) * sizeof(float));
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

void GtoDf::giao_occupied(const double* co, const double* rotation, double* out) {
  LDFT_REQUIRE(exchange_in_core() && by_, "gto: occupied field requires cached in-core B Co");
  ArenaScope scope(dev_.arena());
  const i64 count = 3LL * orb_.nsph * by_cols_;
  double* result = dev_.arena().alloc<double>(count);
  occupied_field(dev_, orb_.nsph, by_cols_, naux_eff_, pblk_, by_, co, rotation, result);
  dev_.download(out, result, count * sizeof(double));
}

void GtoDf::exchange_reference(const double* x, int ncol, double* k) {
  LDFT_REQUIRE(!direct_ && ncol > 0, "gto: exchange_reference requires stored DF and a nonempty factor");
  set_exchange_right(x, ncol);
  const int ns = orb_.nsph;
  if (by_host_) {  // the B X just cached in host memory, one block ahead on the copy stream
    ArenaScope sc(dev_.arena());
    double* slot[2];
    for (int i = 0; i < 2; ++i) {
      slot[i] = dev_.arena().alloc<double>(static_cast<i64>(ns) * pblk_ * ncol);
      by_used(i);
    }
    by_fetch_issue(0, slot[0], 0);
    for (int p0 = 0, b = 0; p0 < naux_eff_; p0 += pblk_, ++b) {
      const int pb = std::min(pblk_, naux_eff_ - p0), at = b & 1;
      if (p0 + pblk_ < naux_eff_) by_fetch_issue(p0 + pblk_, slot[!at], !at);
      const double* bx = by_fetch_wait(slot[at], at);
      gemm(dev_, 'N', 'T', ns, ns, pb * ncol, 1.0, bx, ns, bx, ns, p0 == 0 ? 0.0 : 1.0, k, ns);
      by_used(at);
    }
    return;
  }
  for (int p0 = 0; p0 < naux_eff_; p0 += pblk_) {
    const int pb = std::min(pblk_, naux_eff_ - p0);
    const double* bx = by_ + static_cast<i64>(p0) * ns * ncol;
    gemm(dev_, 'N', 'T', ns, ns, pb * ncol, 1.0, bx, ns, bx, ns, p0 == 0 ? 0.0 : 1.0, k, ns);
  }
}

void GtoDf::exchange_delta(const double* x, double* k) {
  LDFT_REQUIRE(!direct_ && by_ && by_cols_ > 0, "gto: exchange_delta requires a stored reference");
  exchange_right_single(x, 1, k, true, false);
  add_exchange_transpose(dev_, orb_.nsph, k);
}

void GtoDf::exchange_right_single(const double* x, int nset, double* k, bool delta, bool tf32) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const int ns = orb_.nsph, nau = naux_eff_, nc = by_cols_;
  const i64 ub = static_cast<i64>(ns) * pblk_, nn = static_cast<i64>(ns) * ns;
  float* u = b32_.owns_storage() ? nullptr : ar.alloc<float>(ub * ns);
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
    const double* src = by_host_ ? by_fetch_wait(bys[bi & 1], bi & 1) : by_ + static_cast<i64>(p0) * ns * nc;
    if (!delta) {
      parallel_for(dev_, static_cast<i64>(rows) * nc, [=] __device__(i64 i) { byb[i] = static_cast<float>(src[i]); });
      if (by_host_) by_used(bi & 1);
    }
    for (int s0 = 0; s0 < nset; s0 += sb) {
      const int m = std::min(sb, nset - s0);
      gemm_product32(dev_, 'N', rows, nc * m, ns, uu, rows, xf + i64(s0) * nc * ns, ns, bx, rows, tf32);
      if (delta) {
        exchange_midpoint32(dev_, static_cast<i64>(rows) * nc, src, bx, byb);
        if (by_host_) by_used(bi & 1);
      }
      for (int s = 0; s < m; ++s)
        exchange_product32(dev_, ns, pb * nc, bx + s * i64(rows) * nc, byb, kf, k + (s0 + s) * nn, nullptr, tf32);
    }
  }
}

#if !defined(LDFT_HIP)
namespace {
struct WindowDigitRows {
  const double* column;
  const double* scale;
  const int* index;
  i64 pairs;
  int n, first;
};

template <int MaxK>
__global__ void window_digits(WindowDigitRows panel, int offset, int rows, int pitch, int8_t* out, int* exp) {
  // Eight adjacent B rows per CTA, then a warp per exponent. Use the
  // same scaled FP64 values, signed digits and row maximum as unpack().
  __shared__ double tile[8][MaxK + 5];
  const int lane = threadIdx.x % 32, w = threadIdx.x / 32, i = threadIdx.x % 8;
  const int base = blockIdx.x * 8, n = panel.n, row = panel.first + offset + base + i;
  const int m = row % n, p = row / n;
  for (int j = threadIdx.x / 8; j < pitch; j += 32) {
    double value = 0.;
    if (base + i < rows && j < n) {
      const int id = fit_row(panel.index, pair_index(m, j, n));
      if (id >= 0) value = panel.column[p * panel.pairs + id] * panel.scale[p];
    }
    tile[i][j] = value;
  }
  __syncthreads();
  const int local = base + w;
  if (local >= rows) return;
  double a[MaxK / 32], mx = 0.;
#pragma unroll
  for (int j = 0; j < MaxK / 32; ++j) {
    const int t = j * 32 + lane;
    a[j] = t < pitch ? tile[w][t] : 0.;
    mx = fmax(mx, fabs(a[j]));
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) mx = fmax(mx, __shfl_xor_sync(0xffffffffu, mx, i));
  int e = 0;
  if (mx > 0) frexp(mx, &e);
  if (!lane) exp[local] = e;
#pragma unroll
  for (int j = 0; j < MaxK / 32; ++j) {
    const int t = j * 32 + lane;
    if (t < pitch) ozaki_store_digits<8>(a[j], e, 8, out + i64(local) * pitch * 8 + t, pitch);
  }
}

void window_generate(Device& dev, const void* opaque, int first, int rows, int pitch, int slices, int8_t* out, int* ex) {
  const auto& panel = *static_cast<const WindowDigitRows*>(opaque);
  LDFT_REQUIRE(slices == 8 && pitch <= 640, "gto: unsupported window digit panel");
  auto run = [&]<int K>() {
    window_digits<K><<<(rows + 7) / 8, 256, 0, dev.stream()>>>(panel, first, rows, pitch, out, ex);
  };
  if (pitch <= 320) run.template operator()<320>();
  else if (pitch <= 512) run.template operator()<512>();
  else run.template operator()<640>();
  LDFT_CUDA(gpuGetLastError());
}
}  // namespace
#endif

void GtoDf::exchange_right(const double* x, int nset, double* k, bool anti, bool tf32) {
  LDFT_REQUIRE(by_ && by_cols_ > 0, "gto: exchange_right without set_exchange_right");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  if (direct_) {
    direct_exchange(x, nset, by_, by_cols_, k, false);
  } else if (k_single_) {
    exchange_right_single(x, nset, k, false, tf32);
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
    bool complete = false;
#if !defined(LDFT_HIP)
    if (fields_ && window_scale_ && !by_host_ && ns >= 192 && ns <= 640 && sb == nset &&
        nc * nset >= 16 && nc * nset <= 128 && !dev_.gemm_emulation_mode() &&
        !std::getenv("LOUPDFT_OZAKI") && !std::getenv("LOUPDFT_OZAKI_SLICES") && ozaki_enabled(dev_)) {
      const int width = nc * nset, step = ((1 << 20) / width) & ~127;
      WindowDigitRows data{bcol(p0), window_scale_ + p0, row_index_, npair_, ns, 0};
      for (; data.first < rows; data.first += step) {
        const int length = std::min(step, rows - data.first);
        if (!ozaki_generated_left(dev_, length, width, ns, window_generate, &data, x, ns,
                                  0., bx + data.first, rows, 8)) break;
      }
      complete = data.first >= rows;
    }
#endif
    if (!complete) unpack(p0, pb, u);
    const double* byb = by_host_ ? by_fetch_wait(bys[bi & 1], bi & 1) : by_ + static_cast<i64>(p0) * ns * nc;
    for (int s0 = 0; s0 < nset; s0 += sb) {
      const int m = std::min(sb, nset - s0);
      if (!complete)
        gemm(dev_, 'N', 'N', rows, nc * m, ns, 1.0, u, rows, x + static_cast<i64>(s0) * nc * ns, ns, 0.0, bx, rows);
      for (int s = 0; s < m; ++s)
        gemm(dev_, 'N', 'T', ns, ns, pb * nc, 1.0, bx + s * static_cast<i64>(rows) * nc, ns, byb, ns, 1.0,
             k + (s0 + s) * nn, ns);
    }
    if (by_host_) by_used(bi & 1);
  }
  }
  if (anti) antisymmetrize_exchange(dev_, orb_.nsph, nset, k);
}

void antisymmetrize_exchange(Device& dev, int n, int nset, double* k) {
  const i64 nn = i64(n) * n;
  parallel_for(dev, nset * nn, [=] __device__(i64 i) {
    const i64 j = i % nn, r = j % n, c = j / n;
    if (r > c) return;
    if (r == c) {
      k[i] = 0.0;
      return;
    }
    const i64 t = i - j + c + r * n;
    const double v = k[i] - k[t];
    k[i] = v;
    k[t] = -v;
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

void giao_potential(Device& dev, int n, double hybrid, double* j, const double* raw_k) {
  const i64 nn = i64(n) * n;
  const double scale = 0.5 * hybrid;
  parallel_for(dev, 3 * nn, [=] __device__(i64 i) {
    const i64 block = i / nn, p = i % nn;
    j[i] -= scale * (raw_k[i] - raw_k[block * nn + p / n + p % n * n]);
  });
}

GiaoPanel::GiaoPanel(Device& dev, const GtoDf::DevBasis& orb, const GtoDf::DevBasis& aux, int cmax,
                     const double* co, int nocc, const double* centres, const double* cfit, const int* row_index)
    : dev_(dev), orb_(orb), aux_(aux), co_(co), centres_(centres), cfit_(cfit), row_index_(row_index), nocc_(nocc) {
  if (!nocc) return;  // A J-only response needs no occupied factors or field storage.
  auto& ar = dev.arena();
  const i64 nn = i64(orb.nsph) * orb.nsph, no = i64(orb.nsph) * nocc;
  const bool f32 = single_giao();
  const auto words = [f32](i64 elements) { return f32 ? (elements + 1) / 2 : elements; };
  fields_ = ar.alloc<double>(words(3 * nn * cmax));
  gt_ = ar.alloc<double>(words(no * cmax));
  // Once the first G^T Co has launched, its input slice can hold every
  // permuted product on the same stream. Never touch the two later axes.
  // Unprojected callers can pass more factors than there are orbitals.
  gc_ = no <= nn ? fields_ : ar.alloc<double>(words(no * cmax));
  if (f32) {
    cof_ = ar.alloc<float>(no);
    bpf_ = ar.alloc<float>(no * cmax);
    vkf_ = ar.alloc<float>(nn);
    cast_d2f(dev, no, co, cof_);
  }
}

// G_P is skew: G_P^T Co = -G_P Co. Keep occupied columns contiguous
// within each P for the K reduction; regrouping by orbital shifts FP32 sums.
template <class T>
void giao_factor(Device& dev, int ns, int nocc, int pb, const T* gt, T* gc, double* raw = nullptr) {
  const i64 no = i64(ns) * nocc, rows = i64(ns) * pb;
  parallel_for(dev, no * pb, [=] __device__(i64 i) {
    const i64 m = i % ns, o = (i / ns) % nocc, p = i / no;
    const T value = gt[m + p * ns + o * rows];
    gc[i] = -value;
    if (raw) raw[i + 2 * p * no] = value;
  });
}

void GiaoPanel::accumulate_fields(int p0, int pb, int c0, const double* cart, i64 component_stride, double* vj,
                                  int b_sph0, int b_sph1, i64 pair_off, i64 pair_stride, bool do_mirror) const {
  if (packed_)
    return giao_fields<true>(dev_, orb_, aux_, p0, pb, c0, cart, component_stride, centres_, cfit_, vj, fields_,
                             cof_ != nullptr, row_index_, b_sph0, b_sph1, pair_off, pair_stride, do_mirror, packed_, columns_);
  giao_fields(dev_, orb_, aux_, p0, pb, c0, cart, component_stride, centres_, cfit_, vj, fields_, cof_ != nullptr,
              row_index_, b_sph0, b_sph1, pair_off, pair_stride, do_mirror);
}

void GiaoPanel::finish_k(int pb, const double* bco, double* vk, bool need_mirror, PhaseTimer* timer, int p0) const {
  const int ns = orb_.nsph, nocc = nocc_;
  if (!nocc) return;
  if (need_mirror) mirror_giao_fields(dev_, ns, pb, fields_, cof_ != nullptr);
  const i64 nn = i64(ns) * ns, rows = i64(ns) * pb;
  if (cof_) cast_d2f(dev_, rows * nocc, bco, bpf_);
  if (timer) timer->mark("bcp_panel");
  for (int axis = 0; axis < 3; ++axis) {
    const i64 offset = axis * nn * pb;
    double* out = vk + axis * nn;
    if (cof_) {
      const float* gs = reinterpret_cast<const float*>(fields_) + offset;
      float* gt = reinterpret_cast<float*>(gt_);
      float* gc = reinterpret_cast<float*>(gc_);
      gemm_batched(dev_, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0f, gs, ns, 0, cof_, ns, 0, 0.0f, gt,
                   static_cast<int>(rows), 0, 1);
      giao_factor(dev_, ns, nocc, pb, gt, gc);
      if (timer) timer->mark("c_gc");
      float* k = vkf_;
      gemm_batched(dev_, 'N', 'T', ns, ns, nocc * pb, 2.0f, gc, ns, 0, bpf_, ns, 0, 0.0f, k, ns, 0, 1);
      parallel_for(dev_, nn, [=] __device__(i64 i) { out[i] += static_cast<double>(k[i]); });
      if (timer) timer->mark("c_vk");
    } else {
      gemm(dev_, 'T', 'N', static_cast<int>(rows), nocc, ns, 1.0, fields_ + offset, ns, co_, ns, 0.0, gt_,
           static_cast<int>(rows));
      double* raw = raw_ ? raw_ + (3LL * p0 + axis) * ns * nocc : nullptr;
      giao_factor(dev_, ns, nocc, pb, gt_, gc_, raw);
      if (timer) timer->mark("c_gc");
      gemm(dev_, 'N', 'T', ns, ns, nocc * pb, 2.0, gc_, ns, bco, ns, 1.0, out, ns);
      if (timer) timer->mark("c_vk");
    }
  }
}

void GiaoPanel::add(int p0, int pb, int c0, const double* cart, i64 component_stride, const double* bco,
                    double* vj, double* vk, PhaseTimer* timer) const {
  accumulate_fields(p0, pb, c0, cart, component_stride, vj, 0, orb_.nsph, 0, 0, true);
  if (timer) timer->mark("fields_j");
  finish_k(pb, bco, vk, false, timer, p0);
}

void GtoDf::giao_jk(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                    double* vk, bool reuse_right, std::optional<double> hybrid, const double* c_ext_far,
                    const double* host_co) {
  LDFT_REQUIRE(!combined_exchange() || (!vj && vk && !reuse_right && !hybrid),
               "gto: combined exchange is K-only; use the Coulomb fit for J");
  giao_jk_pass(co, nocc, d, centres, vj, vk, reuse_right, hybrid, c_ext_far, w_, omega_, host_co);
  if (!combined_exchange()) return;
  ArenaScope sc(dev_.arena());
  const i64 size = 3LL * nao() * nao();
  double* full = dev_.arena().alloc<double>(size);
  giao_jk_pass(co, nocc, nullptr, centres, nullptr, full, false, std::nullopt, nullptr, wj_, 0.0);
  parallel_for(dev_, size, [=] __device__(i64 i) { vk[i] += full[i]; });
}

void GtoDf::giao_jk_pass(const double* co, int nocc, const double* d, const std::vector<double>& centres, double* vj,
                         double* vk, bool reuse_right, std::optional<double> hybrid, const double* c_ext_far,
                         const double* w_, double omega_, const double* host_co) {
  LDFT_REQUIRE(!reuse_right || (exchange_in_core() && naux_eff_ == aux_.nsph && by_ && by_cols_ == nocc &&
                                nocc > 0 && nocc <= orb_.nsph),
               "gto: GIAO reuse requires uncompressed in-core DF and cached B Co with nocc columns");
  LDFT_REQUIRE(!hybrid || vj, "gto: combined GIAO field requires a J output");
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
      if (neff == nau) {
        fit_coeffs_raw(d, cfit);
      } else {
        double* cw = ar.alloc<double>(neff);
        fit_coeffs(d, cw);
        gemm(dev_, 'N', 'N', nau, 1, neff, 1.0, w_, nau, cw, neff, 0.0, cfit, nau);  // w_ = W^T: c_fit = W^T (B^T vec D)
      }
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
    void* p = nullptr;
    ~Pinned() {
      if (p) {
        gpuStreamSynchronize(dev.stream());
        gpuFreeHost(p);
      }
    }
  } bch{dev_};
  double* bcp = (do_k && !work_host_) ? ar.alloc<double>(sbc * nau) : nullptr;
  // The K products below use BC' in FP32 by default: keep the host copy in that precision (half the pinned memory).
  const char* host_f32_env = std::getenv("LOUPDFT_GIAO_F32");
  const bool host_f32 = host_f32_env ? std::atoi(host_f32_env) != 0 : kGiaoF32Default;
  if (do_k) {
    if (work_host_) {
      void* hp = nullptr;
      const std::size_t word = host_f32 ? sizeof(float) : sizeof(double);
      const std::size_t hb = static_cast<std::size_t>(sbc) * nau * word;
      if (gpuMallocHost(&hp, hb) != gpuSuccess || !hp)
        throw std::runtime_error("gto: cannot pin " + std::to_string(hb / 1073741824.0) + " GiB of host memory for BC'");
      bch.p = hp;
      pt.mark("bcp_pin");
      // The host cache of B Y from the SCF has the room for B Co: one pass over B instead of one per occupied chunk.
      const bool from_cache = !direct_ && by_ && by_host_ && nocc <= by_cap_ && neff == nau;
      if (from_cache) {
        set_exchange_right(co, nocc);
        LDFT_CUDA(gpuStreamSynchronize(dev_.stream()));
      }
      // occupied chunks: a = B Co_chunk [m][o][P], a W, to the host as columns o0 .. of [m][o][P]
      const double room = static_cast<double>(ar.capacity() - ar.used());
      int oc = static_cast<int>(std::min<double>(nocc, std::max(1.0, 0.25 * room / (8.0 * ns * nau))));
      if (const char* e = std::getenv("LOUPDFT_GTO_OCHUNK")) oc = std::max(1, std::min(oc, std::atoi(e)));  // tests
      for (int o0 = 0; o0 < nocc; o0 += oc) {
        ArenaScope s2(ar);
        const int oq = std::min(oc, nocc - o0);
        double* a = ar.alloc<double>(static_cast<i64>(ns) * oq * nau);
        if (from_cache) {
          ArenaScope s3(ar);
          double* t = ar.alloc<double>(static_cast<i64>(ns) * pblk_ * oq);
          for (int p0 = 0; p0 < nau; p0 += pblk_) {
            const int pb = std::min(pblk_, nau - p0);
            const i64 rows = static_cast<i64>(ns) * pb;
            LDFT_CUDA(gpuMemcpyAsync(t, by_ + static_cast<i64>(p0) * sbc + rows * o0,
                                     static_cast<std::size_t>(rows) * oq * sizeof(double), gpuMemcpyHostToDevice,
                                     dev_.stream()));
            perm_block(t, a, p0, pb, oq);
          }
        } else {
          co_aux(co + static_cast<i64>(o0) * ns, oq, a);
        }
        pt.mark("bcp_bc");
        mul_w(a, static_cast<i64>(ns) * oq, false);
        pt.mark("bcp_w");
        const std::size_t width = static_cast<std::size_t>(ns) * oq * word;
        const void* src = a;
        if (host_f32) {
          float* af = ar.alloc<float>(static_cast<i64>(ns) * oq * nau);
          cast_d2f(dev_, static_cast<i64>(ns) * oq * nau, a, af);
          src = af;
        }
        LDFT_CUDA(gpuMemcpy2DAsync(static_cast<char*>(bch.p) + static_cast<i64>(o0) * ns * word, sbc * word, src, width,
                                   width, nau, gpuMemcpyDeviceToHost, dev_.stream()));
      }
    } else if (direct_) {
      ArenaScope s2(ar);
      co_aux(co, nocc, bcp);
      mul_w(bcp, sbc, false);
    } else {
      // B Co is FP64 even when the later g_P Co and K products use FP32.
      if (neff == 0) {
        dev_.zero(bcp, sbc * nau * sizeof(double));
      } else {
        ArenaScope s2(ar);
        double* u = reuse_right ? nullptr : ar.alloc<double>(static_cast<i64>(ns) * pblk_ * ns);
        double* bcb = reuse_right ? nullptr : ar.alloc<double>(sbc * pblk_);
        // Gather whole unpack blocks up to 1 GiB for each product with W.
        const int cols = static_cast<int>(kUnpackBytes / (8.0 * sbc));
        const int kcap = std::min(neff, std::max(pblk_, cols / pblk_ * pblk_));
        double* bwb = ar.alloc<double>(sbc * kcap);
        int g0 = 0;  // first auxiliary function gathered in bwb
        for (int p0 = 0; p0 < neff; p0 += pblk_) {
          const int pb = std::min(pblk_, neff - p0), rows = ns * pb;
          if (!reuse_right) {
            unpack(p0, pb, u);
            gemm(dev_, 'N', 'N', rows, nocc, ns, 1.0, u, rows, co, ns, 0.0, bcb, rows);
          }
          const double* bcc = reuse_right ? by_ + static_cast<i64>(p0) * sbc : bcb;
          double* bw = bwb + static_cast<i64>(p0 - g0) * sbc;
          const i64 rws = rows;
          parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
            const i64 m = i % ns, o = (i / ns) % nocc, r = i / sbc;
            bw[i] = bcc[m + r * ns + o * rws];
          });
          const int filled = p0 + pb - g0;
          if (p0 + pb == neff || filled + pblk_ > kcap) {
            // Rows [g0,g0+filled) of a lower W contribute to a prefix only.
            // Initialize the untouched suffix once before accumulating into it.
            const int nq = (w_lower_ && neff == nau) ? g0 + filled : nau;
            const int ld = static_cast<int>(sbc);
            gemm(dev_, 'N', 'T', ld, nq, filled, 1.0, bwb, ld, w_ + static_cast<i64>(g0) * nau,
                 nau, g0 == 0 ? 0.0 : 1.0, bcp, ld);
            if (!g0 && nq < nau) dev_.zero(bcp + sbc * nq, sbc * (nau - nq) * sizeof(double));
            g0 = p0 + pb;
          }
        }
      }
    }
  }
  pt.mark("bcp");
  double* rn = ar.alloc<double>(3LL * ns);
  dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));
  // auxiliary blocks (AO-pair-blocked GIAO stream capped <= 384 MiB for any l_max / nao)
  const std::size_t room = ar.capacity() - ar.used();
  const bool giao_f32 = single_giao();
  const double per_p = do_k ? ((giao_f32 ? 4.0 : 8.0) * (3.0 * nn + (nocc <= ns ? 1.0 : 2.0) * sbc) +
                               (giao_f32 ? 4.0 * sbc : 0.0) + (bch.p ? (host_f32 ? 12.0 : 8.0) * sbc : 0.0))
                            : 0.0;
  const GiaoStreamPlan plan = make_giao_stream_plan(orb_h_, orb_, aux_h_, aux_, room, per_p);
  const bool chunked = (plan.bchunks.size() > 1);
  double* bslot = (do_k && bch.p) ? ar.alloc<double>(sbc * plan.pmax) : nullptr;
  float* fslot = (do_k && bch.p && host_f32) ? ar.alloc<float>(sbc * plan.pmax) : nullptr;
  double* x = ar.alloc<double>(3 * plan.sxc_alloc * plan.cmax_x);
  GiaoPanel panel(dev_, orb_, aux_, plan.pmax, co, do_k ? nocc : 0, rn, cfit, row_index_);
  const bool save = fields_ && window_scale_ && do_k && fields_->centres.empty();
  if (save) panel.save_fields(fields_->packed, fields_->columns);
  const bool orbitals = save && host_co && nocc == fields_->no && panel.save_orbitals(fields_->raw);
  const int nraw = orb_.nshell;
  TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip, omega_);
  int max_bc_pairs = triples.np;
  if (chunked) {
    max_bc_pairs = 0;
    for (const auto& bc : plan.bchunks)
      max_bc_pairs = std::max(max_bc_pairs, triples.count_bchunk_pairs(bc.b_sh0, bc.b_sh1));
  }
  Triple* d_tr = ar.alloc<Triple>(std::max<i64>(1, static_cast<i64>(max_bc_pairs) * max_block_shells(plan.cmax_x)));
  const auto cache = triples.products(dev_, orb_.shells, orb_.exps, orb_.coefs);
  const bool need_zero_x = omega_ < 0.0 ||
      (!row_index_ && (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2));
  const bool aux_cart = (aux_.nsph == aux_.ncart);
  int s0 = 0, p0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0, pb = 0;
    while (s1 < aux_.nshell) {
      const int l = aux_h_.shells[s1].l;
      const int nc_s = ncart(l), np_s = aux_cart ? nc_s : (2 * l + 1);
      if (s1 > s0 && (cb + nc_s > plan.cmax_x || (chunked && do_k && pb + np_s > plan.pmax))) break;
      cb += nc_s;
      pb += np_s;
      ++s1;
    }
    auto get_bblk = [&](int p_sub0, int qb) -> const double* {
      if (!do_k) return nullptr;
      if (bch.p) {
        const std::size_t word = fslot ? sizeof(float) : sizeof(double);
        LDFT_CUDA(gpuMemcpyAsync(fslot ? static_cast<void*>(fslot) : bslot,
                                 static_cast<char*>(bch.p) + static_cast<i64>(p_sub0) * sbc * word,
                                 static_cast<std::size_t>(sbc) * qb * word, gpuMemcpyHostToDevice, dev_.stream()));
        if (fslot) {
          const float* f = fslot;
          double* b = bslot;
          parallel_for(dev_, sbc * qb, [=] __device__(i64 i) { b[i] = f[i]; });
        }
        return bslot;
      }
      return bcp + static_cast<i64>(p_sub0) * sbc;
    };
    if (!chunked) {
      const auto& bc = plan.bchunks[0];
      const auto [raw, stride] = london_cartesian(omega_, giao_skip, x, bc.sxc, c0, cb, pb <= plan.pmax,
                                                  [&](double* dst, i64 sblk) {
        const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
        if (need_zero_x) dev_.zero(dst, 3 * sblk * sizeof(double));
        pt.mark("setup");
        coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, dst, nco, c0, sblk,
                     nsmall, omega_, triples.compact, nullptr, cache, 0, bc.sxc, f32_int3c_ && single_giao());
      });
      pt.mark("int3c");
      for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
        const int qb = std::min(plan.pmax, pb - q0);
        panel.accumulate_fields(p0 + q0, qb, c0, raw, stride, vj, 0, ns, 0, bc.sxc, true);
        pt.mark("fields_j");
        panel.finish_k(qb, get_bblk(p0 + q0, qb), vk, false, &pt, p0 + q0);
        pt.mark("contract");
      }
    } else {
      for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
        const int qb = std::min(plan.pmax, pb - q0);
        for (const auto& bc : plan.bchunks) {
          const auto [nt, nsmall] = triples.expand_bchunk(dev_, nraw, s0, s1, bc.b_sh0, bc.b_sh1, d_tr);
          const i64 sblk = bc.sxc * cb;
          if (need_zero_x)
            for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, bc.sxc * cb * sizeof(double));
          pt.mark("setup");
          coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, x, nco, c0, sblk,
                       nsmall, omega_, triples.compact, nullptr, cache, bc.pair_off, bc.sxc,
                       f32_int3c_ && single_giao());
          pt.mark("int3c");
          panel.accumulate_fields(p0 + q0, qb, c0, x, sblk, vj, bc.b_sph0, bc.b_sph1, bc.pair_off, bc.sxc, false);
          pt.mark("fields_j");
        }
        panel.finish_k(qb, get_bblk(p0 + q0, qb), vk, true, &pt, p0 + q0);
        pt.mark("contract");
      }
    }
    s0 = s1;
    p0 += pb;
  }
  if (save) {
    // The J handle has an independent stream. Publish only after the
    // last write, never a partial triangle on an exceptional return.
    dev_.sync();
    if (orbitals) fields_->coeff.assign(host_co, host_co + i64(ns) * nocc);
    fields_->centres = centres;
    fields_->skip = giao_skip;
  }
  if (!do_k) return;
  if (hybrid) return giao_potential(dev_, ns, *hybrid, vj, vk);
  antisymmetrize_exchange(dev_, ns, 3, vk);
}

void GtoDf::giao_mo_tensor(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                           double* g_out, Arena::Tail saved, const OccupiedLondon* occupied, const double* host_cl) {
  if (nL <= 0 || nR <= 0 || naux_eff_ == 0) return;
  dev_.zero(g_out, 3LL * naux_eff_ * nL * nR * sizeof(double));
  giao_mo_pass(cl, nL, cr, nR, centres, g_out, w_, omega_, saved, occupied, host_cl);
  if (combined_exchange()) giao_mo_pass(cl, nL, cr, nR, centres, g_out, wj_, 0.0);
}

template <class F>
void GtoDf::giao_panels(const std::vector<double>& centres, double omega_, i64 workspace, F&& fn) {
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
  const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
  const int nco = orb_.ncart, ns = orb_.nsph;
  const i64 nn = static_cast<i64>(ns) * ns;
  double* rn = ar.alloc<double>(3LL * ns);
  dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));
  const std::size_t room = ar.capacity() - ar.used();
  const double per_p = 8.0 * (3.0 * nn + workspace);
  if (const auto* full = projected_fields(centres);
      full && !std::getenv("LOUPDFT_GIAO_FORCE_CHUNK") && !std::getenv("LOUPDFT_GIAO_FORCE_PMAX") &&
      !std::getenv("LOUPDFT_GIAO_SCRATCH_MB")) {
    // All columns are present. No Cartesian plan, triple arrays, or
    // primitive product scratch are needed for this stream.
    const auto budget = std::min<std::size_t>(room / 2, 384ULL << 20);
    const int block = std::min({128, aux_.nsph, int(budget / per_p)});
    if (block > 0) {
      auto* raw = ar.alloc<double>(3 * nn * block);
      auto* scratch = ar.alloc<double>(workspace * block);
      for (int p0 = 0; p0 < aux_.nsph; p0 += block) {
        const int pb = std::min(block, aux_.nsph - p0);
        restore_fields(dev_, ns, aux_.nsph, p0, pb, full, raw);
        fn(p0, pb, raw, scratch);
      }
      mark_field_path(Projected);
      return;
    }
  }
  const GiaoStreamPlan plan = make_giao_stream_plan(orb_h_, orb_, aux_h_, aux_, room, per_p);
  const bool chunked = (plan.bchunks.size() > 1);
  double* x = ar.alloc<double>(3 * plan.sxc_alloc * plan.cmax_x);
  double* fields = ar.alloc<double>(3 * nn * plan.pmax);
  double* scratch = ar.alloc<double>(workspace * plan.pmax);
  const auto* packed = projected_fields(centres, true);
  const int nraw = orb_.nshell;
  TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip, omega_);
  int max_bc_pairs = triples.np;
  if (chunked) {
    max_bc_pairs = 0;
    for (const auto& bc : plan.bchunks)
      max_bc_pairs = std::max(max_bc_pairs, triples.count_bchunk_pairs(bc.b_sh0, bc.b_sh1));
  }
  Triple* d_tr = ar.alloc<Triple>(std::max<i64>(1, static_cast<i64>(max_bc_pairs) * max_block_shells(plan.cmax_x)));
  const auto cache = triples.products(dev_, orb_.shells, orb_.exps, orb_.coefs);
  const bool need_zero_x = omega_ < 0.0 ||
      (!row_index_ && (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2));
  const bool aux_cart = (aux_.nsph == aux_.ncart);
  int s0 = 0, p0 = 0;
  while (s0 < aux_.nshell) {
    const int c0 = aux_h_.shells[s0].cart;
    int s1 = s0, cb = 0, pb = 0;
    while (s1 < aux_.nshell) {
      const int l = aux_h_.shells[s1].l;
      const int nc_s = ncart(l), np_s = aux_cart ? nc_s : (2 * l + 1);
      if (s1 > s0 && (cb + nc_s > plan.cmax_x || (chunked && pb + np_s > plan.pmax))) break;
      cb += nc_s;
      pb += np_s;
      ++s1;
    }
    if (packed && p0 + pb <= fields_->columns) {
      mark_field_path(Projected);
      for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
        const int qb = std::min(plan.pmax, pb - q0);
        restore_fields(dev_, ns, fields_->columns, p0 + q0, qb, packed, fields);
        fn(p0 + q0, qb, fields, scratch);
      }
    } else if (!chunked) {
      const auto& bc = plan.bchunks[0];
      const auto [raw, stride] = london_cartesian(omega_, giao_skip, x, bc.sxc, c0, cb, pb <= plan.pmax,
                                                  [&](double* dst, i64 sblk) {
        const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
        if (need_zero_x) dev_.zero(dst, 3 * sblk * sizeof(double));
        coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, dst, nco, c0, sblk,
                     nsmall, omega_, triples.compact, nullptr, cache, 0, bc.sxc, f32_int3c_ && single_giao());
      });
      for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
        const int qb = std::min(plan.pmax, pb - q0);
        // giao_fields computes -1/2 [(R_mu - R_nu) x (mu r nu | P)]_x; fn handles the sign.
        giao_fields(dev_, orb_, aux_, p0 + q0, qb, c0, raw, stride, rn, nullptr, nullptr, fields, false, row_index_,
                    0, ns, 0, bc.sxc, true);
        fn(p0 + q0, qb, fields, scratch);
      }
    } else {
      for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
        const int qb = std::min(plan.pmax, pb - q0);
        for (const auto& bc : plan.bchunks) {
          const auto [nt, nsmall] = triples.expand_bchunk(dev_, nraw, s0, s1, bc.b_sh0, bc.b_sh1, d_tr);
          const i64 sblk = bc.sxc * cb;
          if (need_zero_x)
            for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, bc.sxc * cb * sizeof(double));
          coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, x, nco, c0, sblk,
                       nsmall, omega_, triples.compact, nullptr, cache, bc.pair_off, bc.sxc,
                       f32_int3c_ && single_giao());
          giao_fields(dev_, orb_, aux_, p0 + q0, qb, c0, x, sblk, rn, nullptr, nullptr, fields, false, row_index_,
                      bc.b_sph0, bc.b_sph1, bc.pair_off, bc.sxc, false);
        }
        mirror_giao_fields(dev_, ns, qb, fields, false);
        fn(p0 + q0, qb, fields, scratch);
      }
    }
    s0 = s1;
    p0 += pb;
  }
}

void GtoDf::giao_mo_pass(const double* cl, int nL, const double* cr, int nR, const std::vector<double>& centres,
                         double* g_out, const double* w_, double omega_, Arena::Tail saved, const OccupiedLondon* occupied,
                         const double* host_cl) {
  PhaseTimer pt(dev_, "giao_mo_tensor");
  const int ns = orb_.nsph, nau = aux_.nsph, neff = naux_eff_;
  const i64 nn = static_cast<i64>(ns) * ns, nl = static_cast<i64>(nL) * ns;
  const i64 nlr = static_cast<i64>(nL) * nR, out_x = static_cast<i64>(neff) * nlr;
  LDFT_REQUIRE(!direct_, "gto: giao_mo_tensor requires stored DF (not direct mode)");
  LDFT_REQUIRE(w_ != nullptr, "gto: giao_mo_tensor requires built fitting matrix W");
  // The JK stream already formed F_P^T C_o. Multiply its occupied tail
  // directly by C_v^T, in the transposed order consumed by W. Whiten
  // once per large slab without reconstructing the London triangle.
  auto& ar = dev_.arena();
  const int block = std::min<i64>(nau, (ar.capacity() - ar.used()) / (4 * sizeof(double) * nlr));
  if (block > 0 && !ar.valid(saved) && saved_orbitals(centres, host_cl, nL)) {
    ArenaScope scope(ar);
    auto* projected = ar.alloc<double>(nlr * block);
    const int no = fields_->no;
    const i64 stride = 3LL * no * ns;
    for (int p = 0; p < nau; p += block) {
      const int pb = std::min(block, nau - p);
      for (int x = 0; x < 3; ++x) {
        const double* gc = fields_->raw + ((3LL * p + x) * no + no - nL) * ns;
        if (occupied) {
          const i64 size = i64(nL) * occupied->nocc;
          corr_gemm_batched(dev_, 'T', 'N', nL, occupied->nocc, ns, -1., gc, ns, stride, occupied->co, ns, 0,
                            0., occupied->raw + (3LL * p + x) * size, nL, 3 * size, pb);
        }
        corr_gemm_batched(dev_, 'T', 'N', nR, nL, ns, -1., cr, ns, 0, gc, ns, stride,
                          0., projected, nR, nlr, pb);
        corr_gemm(dev_, 'T', 'T', neff, static_cast<int>(nlr), pb, 1., w_ + p, nau, projected, static_cast<int>(nlr),
                  1., g_out + x * out_x, neff);
      }
    }
    mark_field_path(OrbitalMO);
    return;
  }
  giao_panels(centres, omega_, nl + 2 * nlr, [&](int p_sub0, int qb, const double* fields, double* t1) {
    if (dev_.arena().valid(saved)) {
      // Only a call-local loan. Pack the defined triangle in auxiliary
      // order; the adjoint can have different panel boundaries.
      auto* packed = static_cast<double*>(saved.data);
      const i64 np = i64(ns) * (ns + 1) / 2;
      parallel_for(dev_, 3 * nn * qb, [=] __device__(i64 k) {
        const i64 a = k % ns, b = (k / ns) % ns;
        if (a < b) return;
        const i64 p = p_sub0 + (k / nn) % qb + (k / (nn * qb)) * nau;
        packed[p * np + b * ns - b * (b + 1) / 2 + a] = fields[k];
      });
    }
    double* t2 = t1 + nl * qb;
    double* t2p = t2 + nlr * qb;
    for (int xx = 0; xx < 3; ++xx) {
      const i64 offset = static_cast<i64>(xx) * nn * qb;
      corr_gemm(dev_, 'T', 'N', nL, ns * qb, ns, -1.0, cl, ns, fields + offset, ns, 0.0, t1, nL);
      if (occupied) {
        const i64 no = i64(nL) * occupied->nocc;
        corr_gemm_batched(dev_, 'N', 'N', nL, occupied->nocc, ns, 1., t1, nL, nl, occupied->co, ns, 0, 0.,
                          occupied->raw + (3LL * p_sub0 + xx) * no, nL, 3 * no, qb);
      }
      corr_gemm_batched(dev_, 'N', 'N', nL, nR, ns, 1.0, t1, nL, nl, cr, ns, 0, 0.0, t2, nL, nlr, qb);
      parallel_for(dev_, nlr * qb, [=] __device__(i64 idx) {
        const i64 p = idx / nlr, lr = idx % nlr;
        t2p[idx] = t2[lr / nR + (lr % nR) * nL + p * nlr];
      });
      // w_ stores W^T column-major (nau x neff); output R + neff * (r + nR * l).
      corr_gemm(dev_, 'T', 'T', neff, static_cast<int>(nlr), qb, 1.0, w_ + p_sub0, nau, t2p, static_cast<int>(nlr), 1.0,
                g_out + static_cast<i64>(xx) * out_x, neff);
    }
  });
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
    raw_pass(i64(ns) * oc, [&](int p0, int pb, const double* full, double* t) {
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
  raw_pass(0, [&](int p0, int pb, const double* full, double*) {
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
  raw_pass(0, [&](int p0, int pb, const double* full, double*) {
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
    raw_pass(i64(ns) * oq, [&](int p0, int pb, const double* full, double* t) {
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
                 int lda, const double* b, int ldb, double beta, double* c, int ldc, int oz_slices = 0) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (nmr_f32_enabled() && df_gemm_f32(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) return;
  if (use_direct || dev.fp64_ratio() < 16) {
    gemm_batched(dev, ta, tb, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
    return;
  }
  if (oz_slices >= 2 && oz_slices <= 9 && ozaki_enabled(dev) && m >= 16 && n >= 16 && k >= 16) {
    if (dgemm_ozaki(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, oz_slices)) return;
  }
  gemm_f64(dev, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
}  // namespace

// Correlated GIAO orbital gradient (Gauss, JCP 99, 3629 (1993)). For real symmetric
// B_P, M0 and imaginary coefficients G_P, M1, project BEFORE multiplying by M:
//   D_P = B_P Co (cached), Q_P = M0 D_P, Y0 = sum_P B_P Q_P,
//   Yx = sum_P G_P Q_P + B_P [M1_x D_P + M0 (G_P Co + B_P Co1_x)].
// No diagonalization or square AO exchange, and no derivative of a real, field-independent
// auxiliary metric. Both London legs must use the SAME rectangular map as the stored B.
void GtoDf::exchange_projected(const double* m0, const double* m1, const double* co, const double* co1,
                               const std::vector<double>& centres, double* out, double* j1, const double* host_co) {
  const bool mag = m1 != nullptr;
  const int n = nao(), occ = by_cols_, nr = naux_raw(), np = naux();
  const i64 nn = i64(n) * n, no = i64(n) * occ;
  LDFT_REQUIRE(by_ && occ > 0 && !direct_ && !work_host_ && !by_host_,
               "gto: projected exchange requires stored DF with cached device B Co");
  LDFT_REQUIRE(!mag || (co && co1 && w_), "gto: missing projected London inputs");
  LDFT_REQUIRE(!j1 || (mag && !combined_exchange()), "gto: projected J requires a Coulomb fit and field inputs");
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  dev_.zero(out, (mag ? 4 : 1) * no * sizeof(double));
  if (np == 0) {
    if (j1) dev_.zero(j1, 3 * no * sizeof(double));
    return;
  }
  double* cfit = j1 ? ar.alloc<double>(nr) : nullptr;
  if (j1) {
    ArenaScope tmp(ar);
    double* cw = ar.alloc<double>(np);
    fit_coeffs(m0, cw);  // packed columns always carry the unit Coulomb weights
    gemm(dev_, 'N', 'N', nr, 1, np, 1., window_scale_ ? wj_ : w_, nr, cw, np, 0., cfit, nr);
  }
  ScopedDfEmu emu(dev_);
  // cuBLAS often leaves rectangular occupied products on weak FP64 units.
  // Use ordinary RI-K's eight-slice path for the magnetic projection only:
  // rounding in the earlier real-Z source propagates into both response legs.
  const bool magnetic_ozaki = mag && n >= 64 && occ >= 16 && emu.prev_mode == 0 &&
                              !std::getenv("LOUPDFT_NMR_EMU") && !std::getenv("LOUPDFT_GTO_GEMM_EMU") &&
                              !std::getenv("LOUPDFT_OZAKI") && !std::getenv("LOUPDFT_OZAKI_SLICES");
  const bool direct = emu.active && !magnetic_ozaki;
  const int branches = combined_exchange() ? 2 : 1;
  const double* maps[] = {w_, wj_};  // column-major W^T, nr x np
  const i64 room = static_cast<i64>(ar.capacity() - ar.used());
  // Keep the entire occupied space where possible. If the post-SCF arena is capped,
  // tile occupied columns, not AO columns. The London stream needs no n^2 * nr buffer.
  const i64 per_occ = sizeof(double) * i64(n) * (np + (3 * branches + 1LL) * nr);
  const i64 reserve = std::min<i64>(room / 2, 256LL << 20);
  int tile = mag ? static_cast<int>(std::min<i64>(occ, (room - reserve) / per_occ)) : occ;
  if (const char* e = std::getenv("LOUPDFT_GTO_OCHUNK")) tile = std::min(tile, std::atoi(e));
  tile = std::max(1, tile);
  const bool whole = mag && window_scale_ && fields_ && fields_->no == occ &&
                     (tile == occ || (!std::getenv("LOUPDFT_GTO_OCHUNK") &&
                      i64(sizeof(double)) * no * (np + nr) <= room - reserve)) &&
                     saved_orbitals(centres, host_co, occ);
  if (whole) {
    tile = occ;
    mark_field_path(OrbitalK);
  }
  for (int i0 = 0; i0 < occ; i0 += tile) {
    ArenaScope scope(ar);
    const int o = std::min(tile, occ - i0), s = n * o;
    const i64 off = i64(i0) * n;
    double* y = out + off;
    // The persistent cache is blocked [mu,p,i] within each pblk_ slab.
    auto cached = [&](int p0, int pb) { return by_ + no * p0 + off * pb; };
    double* q = mag ? ar.alloc<double>(i64(s) * np) : nullptr;
    double* go = whole ? fields_->raw : mag ? ar.alloc<double>(3LL * s * nr * branches) : nullptr;
    if (mag) {
      ArenaScope london(ar);
      {
        ArenaScope tmp(ar);
        double* z = ar.alloc<double>(i64(s) * pblk_);
        for (int p0 = 0; p0 < np; p0 += pblk_) {
          const int pb = std::min(pblk_, np - p0);
          nmr_df_gemm(dev_, direct, 'N', 'N', n, o * pb, n, 1., m0, n, cached(p0, pb), n, 0., z, n);
          parallel_for(dev_, i64(s) * pb, [=] __device__(i64 j) {
            q[i64(s) * p0 + j] = z[j % n + i64(n) * (j / s + ((j / n) % o) * pb)];
          });
        }
      }
      double* qr = ar.alloc<double>(i64(s) * nr);
      for (int b = 0; b < branches; ++b) {
        nmr_df_gemm(dev_, direct, 'N', 'T', s, nr, np, 1., q, s, maps[b], nr, 0., qr, s);
        double* gb = go + 3LL * s * nr * b;
        giao_panels(centres, b ? 0.0 : omega_, 3LL * s, [&](int r0, int rb, const double* fields, double* z) {
          const int rows = n * rb;
          // fields = -G. Its transpose gives +G Co for all fields in one GEMM.
          if (!whole) {
            nmr_df_gemm(dev_, direct, 'T', 'N', 3 * rows, o, n, 1., fields, n, co + off, n, 0., z, 3 * rows);
            parallel_for(dev_, 3LL * s * rb, [=] __device__(i64 j) {
              const i64 r = j / (3LL * s), x = (j / s) % 3, i = (j / n) % o;
              gb[3LL * s * r0 + j] = z[j % n + r * n + (x + 3 * i) * rows];
            });
          }
          // Raw London times W^T Q: single raw integral traversal for both legs.
          parallel_for(dev_, i64(s) * rb, [=] __device__(i64 j) {
            z[j] = qr[j % n + (j / rows) * n + (r0 + (j / n) % rb) * s];
          });
          for (int x = 0; x < 3; ++x)
            nmr_df_gemm(dev_, direct, 'N', 'N', n, o, rows, -1., fields + x * nn * rb, n, z, rows, 1.,
                        y + (x + 1) * no, n);
        });
      }
      // J^(1)[M0] Co = sum_R (G_R Co) cfit_R. The other density leg is
      // zero by skew symmetry. Contract all three directions without a second
      // Coulomb integral pass. The ground J[M0] Co1 remains in the caller.
      if (j1) {
        if (o == occ) {
          gemm(dev_, 'N', 'N', 3 * s, 1, nr, 1., go, 3 * s, cfit, nr, 0., j1, 3 * s);
        } else {
          for (int x = 0; x < 3; ++x)
            gemm(dev_, 'N', 'N', s, 1, nr, 1., go + x * s, 3 * s, cfit, nr, 0., j1 + off + x * no, s);
        }
      }
    }

    // One B unpack shared by Y0, all three densities and moving right orbitals.
    // Unpack stores U[(mu,p),nu] = B_P(mu,nu); U^T sums over P as B is symmetric.
    const i64 per_p = (nn + (mag ? 10LL : 2LL) * s) * sizeof(double);
    const i64 free = static_cast<i64>(ar.capacity() - ar.used());
    const int step = static_cast<int>(std::clamp<i64>(free / (2 * per_p), 1, pblk_));
    double* u = ar.alloc<double>(nn * step);
    double* z = ar.alloc<double>((mag ? 4LL : 1LL) * s * step);
    double* e = mag ? ar.alloc<double>(3LL * s * step) : nullptr;
    double* tmp = ar.alloc<double>((mag ? 3LL : 1LL) * s * step);
    for (int base = 0; base < np; base += pblk_) {
      const int count = std::min(pblk_, np - base);
      for (int p0 = base; p0 < base + count; p0 += step) {
        const int pb = std::min(step, base + count - p0), rows = n * pb;
        const i64 size = i64(s) * pb;
        const double* d = cached(base, count) + i64(p0 - base) * n;
        unpack(p0, pb, u);
        if (mag) {
          // Whiten raw G Co for all directions together; for combined exchange both
          // maps contribute to the SAME factor (including all kept residual modes).
          for (int b = 0; b < branches; ++b)
            nmr_df_gemm(dev_, direct, 'N', 'N', 3 * s, pb, nr, 1., go + 3LL * s * nr * b, 3 * s,
                        maps[b] + i64(p0) * nr, nr, b ? 1. : 0., tmp, 3 * s);
          if (o == occ) {
            nmr_df_gemm(dev_, direct, 'N', 'N', rows, 3 * o, n, 1., u, rows, co1, n, 0., e, rows);
          } else {
            for (int x = 0; x < 3; ++x)
              nmr_df_gemm(dev_, direct, 'N', 'N', rows, o, n, 1., u, rows, co1 + off + x * no, n, 0.,
                          e + x * size, rows);
          }
          parallel_for(dev_, size, [=] __device__(i64 j) {
            const i64 p = (j / n) % pb, k = j % n + n * (j / rows);
            z[j] = q[k + (p0 + p) * s];
            for (int x = 0; x < 3; ++x) e[j + x * size] += tmp[k + (x + 3 * p) * s];
          });
          nmr_df_gemm(dev_, direct, 'N', 'N', n, 3 * o * pb, n, 1., m0, n, e, n, 0., z + size, n);
        }
        if (pb != count) {
          // A sub-block of the cached B Co has a larger stride between occupied columns.
          parallel_for(dev_, size, [=] __device__(i64 j) {
            tmp[j] = d[j % rows + i64(n) * count * (j / rows)];
          });
          d = tmp;
        }
        if (!mag) {
          nmr_df_gemm(dev_, direct, 'N', 'N', n, o * pb, n, 1., m0, n, d, n, 0., z, n);
        } else {
          for (int x = 0; x < 3; ++x)
            nmr_df_gemm(dev_, direct, 'N', 'N', n, o * pb, n, 1., m1 + x * nn, n, d, n, 1.,
                        z + (x + 1) * size, n);
        }
        const int sets = mag ? 4 : 1;
        if (o == occ) {
          nmr_df_gemm(dev_, direct, 'T', 'N', n, sets * o, rows, 1., u, rows, z, rows, 1., y, n);
        } else {
          for (int x = 0; x < sets; ++x)
            nmr_df_gemm(dev_, direct, 'T', 'N', n, o, rows, 1., u, rows, z + x * size, rows, 1., y + x * no, n);
        }
      }
    }
  }
}

void GtoDf::giao_k_mat(const double* dm, const std::vector<double>& centres, double* vk) {
  giao_k_mat_pass(dm, centres, vk, w_, omega_);
  if (!combined_exchange()) return;
  ArenaScope sc(dev_.arena());
  const i64 size = 3LL * nao() * nao();
  double* full = dev_.arena().alloc<double>(size);
  giao_k_mat_pass(dm, centres, full, wj_, 0.0);
  parallel_for(dev_, size, [=] __device__(i64 i) { vk[i] += full[i]; });
}

void GtoDf::giao_k_mat_pass(const double* dm, const std::vector<double>& centres, double* vk, const double* w_,
                            double omega_) {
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
  // AO-pair-blocked GIAO stream caps Phase 2 scratch at <= 384 MiB (+ Ozaki margin = 512 MiB) for any l_max / nao.
  // When full BM' (nn * nau) does not fit on GPU (nc < ns) and <= 8 GiB, stage BM' once on host RAM so Phase 2
  // executes coulomb_3c_r + giao_fields EXACTLY ONCE instead of repeating ceil(ns/nc) redundant 3c GIAO passes!
  const std::size_t avail = ar.capacity() - ar.used();
  const double per_col_bm = 8.0 * static_cast<double>(ns) * nau;
  int nc = static_cast<int>(std::min<double>(ns, std::max(1.0, (0.55 * static_cast<double>(avail)) / per_col_bm)));
  const std::size_t min_giao_bytes = 512ULL << 20;
  if (avail > min_giao_bytes) {
    const int nc_safe = static_cast<int>(std::min<double>(
        ns, std::max(1.0, static_cast<double>(avail - min_giao_bytes) / per_col_bm)));
    nc = std::min(nc, nc_safe);
  }

  const int nraw = orb_.nshell;
  TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip, omega_);
  const auto cache = triples.products(dev_, orb_.shells, orb_.exps, orb_.coefs);

  // Magnetic-response Ozaki slices for giao_k_mat (default 6 -> ~1e-11 relative, < 1e-8 ppm; 1.71x faster than 8).
  int gk_oz = 6;
  if (const char* env_oz = std::getenv("LOUPDFT_NMR_MAG_OZ"); env_oz && *env_oz) {
    gk_oz = std::atoi(env_oz);
  }
  if (gk_oz < 2 || gk_oz > 9) gk_oz = 0;

  auto run_phase1_chunk = [&](int c0_col, int len, double* bcp_dst) {
    const i64 sbc = static_cast<i64>(ns) * len;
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
    // Row-tile bwb @ W^T so dgemm_ozaki's M x N int32 accumulator stays <= 64 MiB and never falls back to FP64 SIMT!
    const i64 m_tile = std::max<i64>(512, std::min<i64>(sbc, (64LL << 20) / std::max<i64>(4LL * nau, 1)));
    int g0 = 0;
    for (int p0 = 0; p0 < neff; p0 += pstep) {
      const int pb = std::min(pstep, neff - p0), rows = ns * pb;
      unpack(p0, pb, u);
      nmr_df_gemm(dev_, use_direct, 'N', 'N', rows, len, ns, 1.0, u, rows, dm + static_cast<i64>(c0_col) * ns, ns,
                  0.0, bcb, rows, gk_oz);
      const double* bcc = bcb;
      double* bw = bwb + static_cast<i64>(p0 - g0) * sbc;
      const i64 rws = rows;
      parallel_for(dev_, sbc * pb, [=] __device__(i64 i) {
        const i64 m = i % ns, o = (i / ns) % len, q = i / sbc;
        bw[i] = bcc[m + q * ns + o * rws];
      });
      const int filled = p0 + pb - g0;
      if (p0 + pb == neff || filled + pstep > kcap) {
        const int nq = (w_lower_ && neff == nau) ? g0 + filled : nau;
        for (i64 m0 = 0; m0 < sbc; m0 += m_tile) {
          const int mb = static_cast<int>(std::min(m_tile, sbc - m0));
          nmr_df_gemm(dev_, use_direct, 'N', 'T', mb, nq, filled, 1.0, bwb + m0, static_cast<int>(sbc),
                      w_ + static_cast<i64>(g0) * nau, nau, g0 == 0 ? 0.0 : 1.0, bcp_dst + m0, static_cast<int>(sbc),
                      gk_oz);
        }
        if (!g0 && nq < nau) dev_.zero(bcp_dst + sbc * nq, sbc * (nau - nq) * sizeof(double));
        g0 = p0 + pb;
      }
    }
  };

  auto run_phase2 = [&](int c0_col, int len, const double* bcp_dev, const double* h_bcp_full) {
    const i64 sbc = static_cast<i64>(ns) * len;
    ArenaScope s3(ar);
    const std::size_t room = ar.capacity() - ar.used();
    const double per_p = 8.0 * (3.0 * nn + (h_bcp_full ? static_cast<double>(nn) : 0.0) +
                                (len < ns ? static_cast<double>(ns) * len : 0.0));
    const GiaoStreamPlan plan = make_giao_stream_plan(orb_h_, orb_, aux_h_, aux_, room, per_p);
    const bool chunked = (plan.bchunks.size() > 1);
    double* x = ar.alloc<double>(3 * plan.sxc_alloc * plan.cmax_x);
    double* fields = ar.alloc<double>(3 * nn * plan.pmax);
    double* bslot = h_bcp_full ? ar.alloc<double>(nn * plan.pmax) : nullptr;
    double* gs_sub = (len < ns) ? ar.alloc<double>(sbc * plan.pmax) : nullptr;
    int max_bc_pairs = triples.np;
    if (chunked) {
      max_bc_pairs = 0;
      for (const auto& bc : plan.bchunks)
        max_bc_pairs = std::max(max_bc_pairs, triples.count_bchunk_pairs(bc.b_sh0, bc.b_sh1));
    }
    Triple* d_tr = ar.alloc<Triple>(std::max<i64>(1, static_cast<i64>(max_bc_pairs) * max_block_shells(plan.cmax_x)));
    const bool need_zero_x = omega_ < 0.0 ||
        (!row_index_ && (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2));
    const bool aux_cart = (aux_.nsph == aux_.ncart);

    auto contract_sub = [&](int p_sub0, int qb) {
      const double* bblk = nullptr;
      if (h_bcp_full) {
        LDFT_CUDA(gpuMemcpyAsync(bslot, h_bcp_full + static_cast<std::size_t>(p_sub0) * nn,
                                 static_cast<std::size_t>(nn) * qb * sizeof(double), gpuMemcpyHostToDevice,
                                 dev_.stream()));
        bblk = bslot;
      } else {
        bblk = bcp_dev + static_cast<i64>(p_sub0) * sbc;
      }
      for (int xx = 0; xx < 3; ++xx) {
        const double* gsd = fields + static_cast<i64>(xx) * nn * qb;
        const double* g_use = gsd;
        if (len < ns) {
          double* gss = gs_sub;
          parallel_for(dev_, sbc * qb, [=] __device__(i64 i) {
            const i64 mu = i % ns;
            const i64 dc = (i / ns) % len;
            const i64 q = i / sbc;
            gss[i] = gsd[mu + (c0_col + dc) * ns + q * nn];
          });
          g_use = gs_sub;
        }
        // vk_xx[mu, nu] += sum_{dc, p} gs[mu, c0_col+dc, p] * BM'[nu, dc, p_sub0+p]
        nmr_df_gemm(dev_, use_direct, 'N', 'T', ns, ns, len * qb, 1.0, g_use, ns, bblk, ns, 1.0,
                    vk + static_cast<i64>(xx) * nn, ns, gk_oz);
      }
    };

    int s0 = 0, p0 = 0;
    while (s0 < aux_.nshell) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0, pb = 0;
      while (s1 < aux_.nshell) {
        const int l = aux_h_.shells[s1].l;
        const int nc_s = ncart(l), np_s = aux_cart ? nc_s : (2 * l + 1);
        if (s1 > s0 && (cb + nc_s > plan.cmax_x || (chunked && pb + np_s > plan.pmax))) break;
        cb += nc_s;
        pb += np_s;
        ++s1;
      }
      if (!chunked) {
        const auto& bc = plan.bchunks[0];
        const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
        const i64 sblk = bc.sxc * cb;
        if (need_zero_x)
          for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, bc.sxc * cb * sizeof(double));
        coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, x, nco, c0, sblk,
                     nsmall, omega_, triples.compact, nullptr, cache, 0, bc.sxc, f32_int3c_ && single_giao());
        for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
          const int qb = std::min(plan.pmax, pb - q0);
          // giao_fields computes -0.5 [(R_mu - R_nu) x (mu r nu | P)]_x matching giao_k_mat sign.
          giao_fields(dev_, orb_, aux_, p0 + q0, qb, c0, x, sblk, rn, nullptr, nullptr, fields, false, row_index_,
                      0, ns, 0, bc.sxc, true);
          contract_sub(p0 + q0, qb);
        }
      } else {
        for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
          const int qb = std::min(plan.pmax, pb - q0);
          for (const auto& bc : plan.bchunks) {
            const auto [nt, nsmall] = triples.expand_bchunk(dev_, nraw, s0, s1, bc.b_sh0, bc.b_sh1, d_tr);
            const i64 sblk = bc.sxc * cb;
            if (need_zero_x)
              for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, bc.sxc * cb * sizeof(double));
            coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, x, nco, c0, sblk,
                         nsmall, omega_, triples.compact, nullptr, cache, bc.pair_off, bc.sxc,
                         f32_int3c_ && single_giao());
            giao_fields(dev_, orb_, aux_, p0 + q0, qb, c0, x, sblk, rn, nullptr, nullptr, fields, false, row_index_,
                        bc.b_sph0, bc.b_sph1, bc.pair_off, bc.sxc, false);
          }
          mirror_giao_fields(dev_, ns, qb, fields, false);
          contract_sub(p0 + q0, qb);
        }
      }
      s0 = s1;
      p0 += pb;
    }
    if (h_bcp_full) dev_.sync();
  };

  auto host_mem_avail = []() -> std::size_t {
    std::ifstream in("/proc/meminfo");
    std::string key;
    std::size_t kb = 0;
    while (in >> key >> kb) {
      if (key == "MemAvailable:") return kb * 1024ULL;
      in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
  };
  std::vector<double> h_bcp;
  bool use_host_stage = false;
  const std::size_t full_bm_bytes = static_cast<std::size_t>(nn) * static_cast<std::size_t>(nau) * sizeof(double);
  std::size_t host_cap = 8ULL << 30;
  if (const std::size_t avail_ram = host_mem_avail(); avail_ram > 0) {
    host_cap = std::min(host_cap, static_cast<std::size_t>(0.50 * static_cast<double>(avail_ram)));
  }
  if (nc < ns && full_bm_bytes <= host_cap) {
    try {
      h_bcp.resize(static_cast<std::size_t>(nn) * static_cast<std::size_t>(nau));
      use_host_stage = true;
    } catch (const std::bad_alloc&) {
      h_bcp.clear();
      use_host_stage = false;
    }
  }

  if (use_host_stage) {
    // Phase 1: build BM' column chunks on GPU and 2D-download directly into host h_bcp[nu + col*ns + P*nn]
    // (zero extra host staging buffer), then free GPU bcp before Phase 2!
    {
      ArenaScope s_p1(ar);
      double* bcp = ar.alloc<double>(static_cast<i64>(ns) * nc * nau);
      for (int c0_col = 0; c0_col < ns; c0_col += nc) {
        const int len = std::min(nc, ns - c0_col);
        const std::size_t sbc = static_cast<std::size_t>(ns) * static_cast<std::size_t>(len);
        run_phase1_chunk(c0_col, len, bcp);
        LDFT_CUDA(gpuMemcpy2DAsync(h_bcp.data() + static_cast<std::size_t>(c0_col) * ns,
                                   static_cast<std::size_t>(nn) * sizeof(double), bcp, sbc * sizeof(double),
                                   sbc * sizeof(double), static_cast<std::size_t>(nau), gpuMemcpyDeviceToHost,
                                   dev_.stream()));
        dev_.sync();
      }
    }
    // Phase 2: SINGLE coulomb_3c_r + giao_fields pass streaming bslot from host h_bcp!
    run_phase2(0, ns, nullptr, h_bcp.data());
  } else {
    double* bcp = ar.alloc<double>(static_cast<i64>(ns) * nc * nau);
    for (int c0_col = 0; c0_col < ns; c0_col += nc) {
      const int len = std::min(nc, ns - c0_col);
      run_phase1_chunk(c0_col, len, bcp);
      run_phase2(c0_col, len, bcp, nullptr);
    }
  }
  antisymmetrize_exchange(dev_, ns, 3, vk);
}

void GtoDf::gamma_lagrangian_nmr(const double* co, int nocc, const double* co_act, int noc, const double* c_core,
                                 int ncore, const double* cv, int nv, const double* c1, const double* gam0,
                                 const double* gam1, const std::vector<double>& centres, double* l0_ai, double* l1_ai,
                                 double* l0_ic, double* l1_ic, bool need_mag, Arena::Tail saved, Arena::Tail moments) {
  const int nco = orb_.ncart, ns = orb_.nsph, nau = aux_.nsph, neff = naux_eff_;
  const i64 nn = static_cast<i64>(ns) * ns;
  const i64 n_ai = static_cast<i64>(nocc) * nv;
  const i64 n_ic = static_cast<i64>(ncore) * noc;
  if (n_ai > 0) {
    dev_.zero(l0_ai, static_cast<std::size_t>(n_ai) * sizeof(double));
    if (need_mag && l1_ai) dev_.zero(l1_ai, static_cast<std::size_t>(3 * n_ai) * sizeof(double));
  }
  if (n_ic > 0) {
    dev_.zero(l0_ic, static_cast<std::size_t>(n_ic) * sizeof(double));
    if (need_mag && l1_ic) dev_.zero(l1_ic, static_cast<std::size_t>(3 * n_ic) * sizeof(double));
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
  const int n_sets = need_mag ? 4 : 1;

  // Persistent results across Phase 1 (B unpack) and Phase 2 (single GIAO 3c integral pass)
  double* h_all = ar.alloc_zero<double>(n_sets * n_h);                 // [H0(, H1_B[0..2])] each ns x noc
  double* h1_giao = need_mag ? ar.alloc_zero<double>(3 * n_h) : nullptr;
  double* b0_oo = ar.alloc<double>(n_boo);                             // (noc * neff) x nocc col-major
  double* b1_oo = need_mag ? ar.alloc<double>(3 * n_boo) : nullptr;
  double* q0_raw = need_mag ? ar.alloc<double>(n_qraw) : nullptr;      // (ns * noc) x nau col-major

  // Copy on the owning stream before Q or GEMM scratch can evict
  // the loan. A discarded loan follows the original two-pass route.
  const bool reuse = ar.valid(moments);
  if (reuse) {
    mark_field_path(Moments);
    const auto* src = static_cast<const double*>(moments.data);
    dev_.copy(b0_oo, src, n_boo * sizeof(double));
    dev_.copy(b1_oo, src + n_boo, 3 * n_boo * sizeof(double));
  } else if (need_mag) {
    dev_.zero(b1_oo, 3 * n_boo * sizeof(double));
  }
  auto c1_o = [&](int x) { return c1 + static_cast<i64>(x) * nn; };
  auto c1_c = [&](int x) { return c1 + static_cast<i64>(x) * nn; };
  auto c1_act = [&](int x) { return c1 + static_cast<i64>(x) * nn + static_cast<i64>(ncore) * ns; };
  auto c1_v = [&](int x) { return c1 + static_cast<i64>(x) * nn + static_cast<i64>(nocc) * ns; };

  // The sm86 auto path leaves these rectangular products on weak FP64
  // units. Use the existing eight-slice RI path, chunking only free columns.
  const bool q_direct = use_direct && !reuse;
  auto q_gemm = [&](const double* mat_c, const double* gam, double alpha_g, double beta_g, double* q_dst) {
    if (nmr_f32_enabled() || q_direct || dev_.fp64_ratio() < 16) {
      nmr_df_gemm(dev_, q_direct, 'N', 'N', ns, noc * neff, nv, alpha_g, mat_c, ns, gam, nv, beta_g, q_dst, ns);
      return;
    }
    const int p_chunk = std::max(1, 8192 / std::max(noc, 1));
    for (int p0 = 0; p0 < neff; p0 += p_chunk) {
      const int pc = std::min(p_chunk, neff - p0);
      gemm(dev_, 'N', 'N', ns, noc * pc, nv, alpha_g, mat_c, ns, gam + static_cast<i64>(p0) * noc * nv, nv, beta_g,
           q_dst + static_cast<i64>(p0) * ns * noc, ns);
    }
  };

  // ---- Form Q0(, Q1[0..2], Q0_raw) ----
  const auto q_mark = ar.mark();
  double* q0 = ar.alloc<double>(n_q);
  double* q1 = need_mag ? ar.alloc<double>(3 * n_q) : nullptr;
  q_gemm(cv, gam0, 1.0, 0.0, q0);
  if (need_mag) {
    for (int x = 0; x < 3; ++x) {
      q_gemm(c1_v(x), gam0, 1.0, 0.0, q1 + x * n_q);
      q_gemm(cv, gam1 + x * n_gam, -1.0, 1.0, q1 + x * n_q);
    }
    // Q0_raw[(nu + ns*i), Q_raw] = sum_P Q0[(nu + ns*i), P] * W[P, Q_raw] = Q0 @ w_^T
    nmr_df_gemm(dev_, q_direct, 'N', 'T', static_cast<int>(n_h), nau, neff, 1.0, q0, static_cast<int>(n_h), w_,
                nau, 0.0, q0_raw, static_cast<int>(n_h));
  }

  // B and London contributions are independent. If the forward London
  // panels survived Part A, consume them before the large B unpack can
  // evict them. Otherwise release Q0 and Q1 before the GIAO integral pass.
  const bool london_first = ar.valid(saved);
  auto ordinary = [&] {
    ArenaScope sc1(ar);

    std::size_t r1 = ar.capacity() - ar.used();
    // A temporary Part A arena can be larger than the normal adjoint
    // workspace. Keep the resident fit's B-block reduction order whenever
    // it has room for the adjoint, independent of the London loan's status.
    if (saved.data && &ar != &dev_.base_arena()) {
      const auto& base = dev_.base_arena();
      const auto room = base.capacity() - base.used();
      const std::size_t used = ar.used() + i64(ns) * nocc * sizeof(double);
      if (room >= used + (512ULL << 20)) r1 = std::min(r1, room - used);
    }
    const std::size_t per_p = static_cast<std::size_t>(2LL * nn + static_cast<i64>(ns) * (n_sets * noc + (need_mag ? 2 : 1) * nocc) +
                                                       static_cast<i64>(noc) * nocc) *
                              sizeof(double);
    const int pstep = (nd_ >= neff)
                          ? std::min(pblk_, std::max(1, static_cast<int>((r1 / 2) / std::max<std::size_t>(per_p, 1))))
                          : pblk_;
    const i64 ub = static_cast<i64>(ns) * pstep;
    double* u = ar.alloc<double>(ub * ns);
    double* u_mnp = reuse ? nullptr : ar.alloc<double>(nn * pstep);
    double* q_blk = ar.alloc<double>(static_cast<i64>(ns) * pstep * n_sets * noc);
    double* bx_o = reuse ? nullptr : ar.alloc<double>(ub * nocc);
    double* bx_c1o = need_mag && !reuse ? ar.alloc<double>(ub * nocc) : nullptr;
    double* z_oo = reuse ? nullptr : ar.alloc<double>(static_cast<i64>(noc) * pstep * nocc);
    const i64 n_p_noc = static_cast<i64>(noc) * neff;

    for (int p0 = 0; p0 < neff; p0 += pstep) {
      const int pb = std::min(pstep, neff - p0);
      const int rows = ns * pb;
      unpack(p0, pb, u);
      if (!reuse) {
        // Transpose u[m + p*ns + n*ns*pb] -> u_mnp[m + n*ns + p*nn]
        parallel_for(dev_, nn * pb, [=] __device__(i64 idx) {
          const i64 p = idx / nn;
          const i64 mn = idx - p * nn;
          const i64 m = mn % ns;
          const i64 n = mn / ns;
          u_mnp[idx] = u[m + p * ns + n * rows];
        });
      }
      // Pack Q0 (and Q1[0..2] when need_mag) for p in [p0, p0+pb) into q_blk[(nu + p*ns) + (ns*pb)*(i + noc*s)]
      const double* q0p = q0;
      const double* q1p = q1;
      double* qb = q_blk;
      const i64 r_blk = static_cast<i64>(ns) * pb;
      parallel_for(dev_, r_blk * n_sets * noc, [=] __device__(i64 idx) {
        const i64 col = idx / r_blk;
        const i64 r = idx - col * r_blk;
        const i64 nu = r % ns;
        const i64 p = r / ns;
        const i64 i = col % noc;
        const i64 s = col / noc;
        const double* src = (s == 0) ? q0p : (q1p + (s - 1) * n_q);
        qb[idx] = src[nu + static_cast<i64>(ns) * (i + static_cast<i64>(noc) * (p0 + p))];
      });
      if (reuse) {
        if (nmr_f32_enabled() || !panel_adjoint(dev_, ns, n_sets * noc, pb, u, false, q_blk, h_all))
          nmr_df_gemm(dev_, use_direct, 'T', 'N', ns, n_sets * noc, rows, 1., u, rows, q_blk, rows, 1., h_all, ns);
        continue;
      }
      nmr_df_gemm(dev_, use_direct, 'N', 'N', ns, n_sets * noc, static_cast<int>(r_blk), 1.0, u_mnp, ns, q_blk,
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
      if (need_mag) {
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
            dst[(j + static_cast<i64>(noc) * (p0 + p)) + n_p_noc * I] += zp[idx];
          });
        }
      }
    }
  };
  if (!london_first) {
    ordinary();
    ar.release(q_mark);
  }

  // ---- Phase 2: ONE single coulomb_3c_r pass for BOTH H1_giao[0..2] AND G^x_{P, j I} ----
  if (need_mag) {
    ArenaScope sc2(ar);
    const char* gs_env = std::getenv("LOUPDFT_GIAO_SKIP_ONE_CENTER");
    const bool giao_skip = !(gs_env && std::string(gs_env) == "0");
    const i64 nlr = static_cast<i64>(noc) * nocc;
    const i64 g1_stride = static_cast<i64>(neff) * nlr;
    const auto* shared = projected_fields(centres, true);
    double* g1_oo = reuse ? nullptr : ar.alloc_zero<double>(3 * g1_stride);
    double* rn = ar.alloc<double>(3LL * ns);
    dev_.upload(rn, centres.data(), 3LL * ns * sizeof(double));

    const std::size_t room = ar.capacity() - ar.used();
    const double per_p = 8.0 * (3.0 * nn + 2.0 * static_cast<double>(noc) * ns + 2.0 * static_cast<double>(nlr));
    const GiaoStreamPlan plan = make_giao_stream_plan(orb_h_, orb_, aux_h_, aux_, room, per_p);
    const bool chunked = (plan.bchunks.size() > 1);
    double* x = ar.alloc<double>(3 * plan.sxc_alloc * plan.cmax_x);
    double* fields = ar.alloc<double>(3 * nn * plan.pmax);
    double* q_blk = ar.alloc<double>(static_cast<i64>(ns) * noc * plan.pmax);
    double* t1 = reuse ? nullptr : ar.alloc<double>(static_cast<i64>(noc) * ns * plan.pmax);
    double* t2 = reuse ? nullptr : ar.alloc<double>(nlr * plan.pmax);
    double* t2p = reuse ? nullptr : ar.alloc<double>(nlr * plan.pmax);
    const int nraw = orb_.nshell;
    TripleBlocks triples(dev_, orb_h_, aux_h_, pairs_, kSmallLR, giao_skip, omega_);
    int max_bc_pairs = triples.np;
    if (chunked) {
      max_bc_pairs = 0;
      for (const auto& bc : plan.bchunks)
        max_bc_pairs = std::max(max_bc_pairs, triples.count_bchunk_pairs(bc.b_sh0, bc.b_sh1));
    }
    Triple* d_tr = ar.alloc<Triple>(std::max<i64>(1, static_cast<i64>(max_bc_pairs) * max_block_shells(plan.cmax_x)));
    const auto cache = triples.products(dev_, orb_.shells, orb_.exps, orb_.coefs);
    const bool need_zero_x = omega_ < 0.0 ||
        (!row_index_ && (giao_skip || pairs_.size() < static_cast<std::size_t>(nraw) * (nraw + 1) / 2));
    const bool aux_cart = (aux_.nsph == aux_.ncart);

    auto contract_sub = [&](int p_sub0, int qb) {
      // Pack q0_raw[:, p_sub0:p_sub0+qb] into q_blk[(nu + p*ns) + (ns*qb)*i] once for all 3 directions xx
      const i64 r_blk = static_cast<i64>(ns) * qb;
      {
        const double* qrp = q0_raw;
        double* qbp = q_blk;
        parallel_for(dev_, r_blk * noc, [=] __device__(i64 idx) {
          const i64 i = idx / r_blk;
          const i64 rem = idx - i * r_blk;
          const i64 nu = rem % ns;
          const i64 p = rem / ns;
          qbp[idx] = qrp[(nu + static_cast<i64>(ns) * i) + n_h * (p_sub0 + p)];
        });
      }
      for (int xx = 0; xx < 3; ++xx) {
        const double* gs = fields + static_cast<i64>(xx) * nn * qb;
        if (!nmr_f32_enabled() && reuse && panel_adjoint(dev_, ns, noc, qb, gs, true, q_blk, h1_giao + xx * n_h)) continue;
        // Term 2+3: H1_giao[xx] += (+G^xx) (ns x (ns*qb)) @ q_blk ((ns*qb) x noc)
        nmr_df_gemm(dev_, use_direct, 'N', 'N', ns, noc, static_cast<int>(r_blk), -1.0, gs, ns, q_blk,
                    static_cast<int>(r_blk), 1.0, h1_giao + xx * n_h, ns);
        if (reuse) continue;
        // Term 1: G^xx_{P, j I}
        nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, ns * qb, ns, -1.0, co_act, ns, gs, ns, 0.0, t1, noc);
        corr_gemm_batched(dev_, 'N', 'N', noc, nocc, ns, 1.0, t1, noc, static_cast<i64>(noc) * ns, co, ns, 0, 0.0, t2,
                          noc, nlr, qb);
        const double* s2 = t2;
        double* d2 = t2p;
        parallel_for(dev_, nlr * qb, [=] __device__(i64 idx) {
          const i64 p = idx / nlr;
          const i64 lr = idx - p * nlr;
          const i64 I = lr % nocc;
          const i64 j = lr / nocc;
          d2[idx] = s2[j + I * noc + p * nlr];
        });
        nmr_df_gemm(dev_, use_direct, 'T', 'T', neff, static_cast<int>(nlr), qb, 1.0, w_ + p_sub0, nau, t2p,
                    static_cast<int>(nlr), 1.0, g1_oo + xx * g1_stride, neff);
      }
    };

    int s0 = 0, p0 = 0;
    while (s0 < aux_.nshell) {
      const int c0 = aux_h_.shells[s0].cart;
      int s1 = s0, cb = 0, pb = 0;
      while (s1 < aux_.nshell) {
        const int l = aux_h_.shells[s1].l;
        const int nc_s = ncart(l), np_s = aux_cart ? nc_s : (2 * l + 1);
        if (s1 > s0 && (cb + nc_s > plan.cmax_x || (chunked && pb + np_s > plan.pmax))) break;
        cb += nc_s;
        pb += np_s;
        ++s1;
      }
      const bool cached = shared && p0 + pb <= fields_->columns;
      if (cached) mark_field_path(Adjoint);
      if (cached || (pb <= plan.pmax && ar.valid(saved))) {
        const auto* packed = cached ? shared : static_cast<const double*>(saved.data);
        const int stride = cached ? fields_->columns : nau;
        for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
          const int qb = std::min(plan.pmax, pb - q0);
          restore_fields(dev_, ns, stride, p0 + q0, qb, packed, fields);
          contract_sub(p0 + q0, qb);
        }
      } else if (!chunked) {
        const auto& bc = plan.bchunks[0];
        const auto [raw, stride] = london_cartesian(omega_, giao_skip, x, bc.sxc, c0, cb, pb <= plan.pmax,
                                                    [&](double* dst, i64 sblk) {
          const auto [nt, nsmall] = triples.expand(dev_, nraw, s0, s1, d_tr);
          if (need_zero_x) dev_.zero(dst, 3 * sblk * sizeof(double));
          coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, dst, nco, c0, sblk,
                       nsmall, omega_, triples.compact, nullptr, cache, 0, bc.sxc, f32_int3c_ && single_giao());
        });
        for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
          const int qb = std::min(plan.pmax, pb - q0);
          // giao_fields computes -0.5 [(R_mu - R_nu) x (mu r nu | P)]_x; negated in contract_sub.
          giao_fields(dev_, orb_, aux_, p0 + q0, qb, c0, raw, stride, rn, nullptr, nullptr, fields, false, row_index_,
                      0, ns, 0, bc.sxc, true);
          contract_sub(p0 + q0, qb);
        }
      } else {
        for (int q0 = 0; q0 < pb; q0 += plan.pmax) {
          const int qb = std::min(plan.pmax, pb - q0);
          for (const auto& bc : plan.bchunks) {
            const auto [nt, nsmall] = triples.expand_bchunk(dev_, nraw, s0, s1, bc.b_sh0, bc.b_sh1, d_tr);
            const i64 sblk = bc.sxc * cb;
            if (need_zero_x)
              for (int o = 0; o < 3; ++o) dev_.zero(x + o * sblk, bc.sxc * cb * sizeof(double));
            coulomb_3c_r(dev_, orb_.shells, orb_.exps, orb_.coefs, rys_, d_tr, nt, x, nco, c0, sblk,
                         nsmall, omega_, triples.compact, nullptr, cache, bc.pair_off, bc.sxc,
                         f32_int3c_ && single_giao());
            giao_fields(dev_, orb_, aux_, p0 + q0, qb, c0, x, sblk, rn, nullptr, nullptr, fields, false, row_index_,
                        bc.b_sph0, bc.b_sph1, bc.pair_off, bc.sxc, false);
          }
          mirror_giao_fields(dev_, ns, qb, fields, false);
          contract_sub(p0 + q0, qb);
        }
      }
      s0 = s1;
      p0 += pb;
    }

    // Add g1_oo[xx, P + neff*(I + nocc*j)] into b1_oo[xx, (j + noc*P) + (noc*neff)*I]
    const i64 n_p_noc = static_cast<i64>(noc) * neff;
    for (int xx = 0; !reuse && xx < 3; ++xx) {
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

  if (london_first) {
    ordinary();
    ar.release(q_mark);
  }

  // ---- Phase 3: Final MO contractions into l0_ai, l1_ai, l0_ic, l1_ic ----
  const double* h0 = h_all;
  const int n_p_noc_i = noc * neff;
  // 0th order: l0_ai (nocc x nv col-major) = -b0_oo^T @ gam0^T; l0_ai[ncore:nocc, :] += h0^T @ cv
  nmr_df_gemm(dev_, use_direct, 'T', 'T', nocc, nv, n_p_noc_i, -1.0, b0_oo, n_p_noc_i, gam0, nv, 0.0, l0_ai, nocc);
  nmr_df_gemm(dev_, use_direct, 'T', 'N', noc, nv, ns, 1.0, h0, ns, cv, ns, 1.0, l0_ai + ncore, nocc);
  if (ncore > 0) {
    nmr_df_gemm(dev_, use_direct, 'T', 'N', ncore, noc, ns, -1.0, c_core, ns, h0, ns, 0.0, l0_ic, ncore);
  }
  if (!need_mag) return;
  double* h1_plus = h_all + n_h;  // h1_plus[x] <- H1_B[x] + H1_giao[x] in place
  parallel_for(dev_, 3 * n_h, [=] __device__(i64 i) { h1_plus[i] += h1_giao[i]; });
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
