#include "solvers/lobpcg.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <type_traits>
#include <utility>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

WaveBlocks::WaveBlocks(Device& dev, i64 elements) : n_(elements) {
  for (int i = 0; i < kCount; ++i) b_[i] = dev.arena().alloc_zero<c64>(elements);
}

template <class R>
Lobpcg<R>::~Lobpcg() = default;

template <class R>
Lobpcg<R>::Lobpcg(Device& dev, Hamiltonian& ham, int nband, WaveBlocks& blocks)
    : dev_(dev), ham_(ham), blocks_(blocks), nb_(nband), nks_(ham.nks()), npw_(ham.basis().npw_pad()) {
  LDFT_REQUIRE(nband > 0, "LOBPCG: nband must be positive");
  for (int ik = 0; ik < ham.basis().nk(); ++ik)
    LDFT_REQUIRE(3 * nband <= ham.basis().ndim(ik),
                 "LOBPCG: " << nband << " bands need at least " << 3 * nband << " plane waves, k-point " << ik
                            << " has " << ham.basis().ndim(ik));
  LDFT_REQUIRE(blocks.elements() >= static_cast<i64>(nks_) * nb_ * npw_, "LOBPCG: work blocks are too small");
  C** roles[WaveBlocks::kCount] = {&x_, &hx_, &w_, &hw_, &p_, &hp_, &t1_, &t2_, &t3_, &t4_};
  for (int i = 0; i < WaveBlocks::kCount; ++i) *roles[i] = static_cast<C*>(blocks.block(i));
  d_eps_ = dev.arena().alloc_zero<double>(static_cast<i64>(nks_) * nb_);
  eps_.assign(static_cast<std::size_t>(nks_) * nb_, 0.0);
  if (ham.has_overlap()) {
    const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
    C** extra[5] = {&sx_, &sw_, &sp_, &t5_, &t6_};
    for (C** e : extra) *e = dev.arena().alloc_zero<C>(n);
  }
}

template <class R>
void Lobpcg<R>::randomize(unsigned seed) {
  random_start(dev_, ham_.basis(), nks_, nb_, seed, x_, -1, this->kslice_);
}

template <class R>
template <class S>
void Lobpcg<R>::adopt(const Cplx<S>* src) {
  // convert into a block that does not hold the source, then hand out the remaining blocks
  const i64 n = static_cast<i64>(nks_) * nb_ * npw_;
  int dst = 0;
  while (blocks_.block(dst) == static_cast<const void*>(src)) ++dst;
  C* d = static_cast<C*>(blocks_.block(dst));
  convert_complex(dev_, src, d, n);
  C** roles[WaveBlocks::kCount - 1] = {&hx_, &w_, &hw_, &p_, &hp_, &t1_, &t2_, &t3_, &t4_};
  x_ = d;
  int r = 0;
  for (int i = 0; i < WaveBlocks::kCount; ++i)
    if (i != dst) *roles[r++] = static_cast<C*>(blocks_.block(i));
}

LobpcgSearch::LobpcgSearch(const EigenOptions& opt, int nks, int nb, int nconv, bool allow_shrink, int first)
    : opt_(opt), nks_(nks), nb_(nb), nconv_(nconv), first_(first) {
  if (allow_shrink && opt.shrink && opt.weights) wanted_.resize(static_cast<std::size_t>(nks) * nb);
}

double LobpcgSearch::measure(const std::vector<double>& norms, const double* lengths) {
  auto length = [&](std::size_t v) { return lengths ? lengths[v] : std::sqrt(norms[v]); };
  double rmax = 0.0;
  if (wanted_.empty()) {
    if (opt_.weights) {
      for (std::size_t v = 0; v < norms.size(); ++v) rmax = std::max(rmax, (*opt_.weights)[v] * length(v));
    } else {
      for (int ks = 0; ks < nks_; ++ks)
        for (int b = first_; b < nconv_; ++b) rmax = std::max(rmax, length(static_cast<std::size_t>(ks) * nb_ + b));
    }
    return opt_.comm ? opt_.comm->allreduce(rmax, Comm::Op::Max) : rmax;
  }

  widest_ = 0;
  for (int ks = 0; ks < nks_; ++ks) {
    int count = 0;
    for (int b = 0; b < nb_; ++b) {
      const std::size_t v = static_cast<std::size_t>(ks) * nb_ + b;
      const double r = (*opt_.weights)[v] * length(v);
      rmax = std::max(rmax, r);
      wanted_[v] = (b >= nconv_ && b < nconv_ + 2) || r > 0.2 * opt_.tol;
      count += wanted_[v];
    }
    widest_ = std::max(widest_, count);
  }
  if (opt_.comm) {
    // One rendezvous even when the worst residual and the widest channel belong to
    // different ranks. Band counts are ints and are represented exactly in double.
    double maxima[] = {rmax, static_cast<double>(widest_)};
    opt_.comm->allreduce(maxima, 2, Comm::Op::Max);
    rmax = maxima[0];
    widest_ = static_cast<int>(maxima[1]);
  }
  return rmax;
}

int LobpcgSearch::select(const std::vector<double>& norms, std::vector<i32>& selected) {
  const int width = std::min(nb_, (widest_ + 3) / 4 * 4);
  if (widest_ == 0 || width >= nb_) return nb_;
  selected.resize(static_cast<std::size_t>(nks_) * width);
  for (int ks = 0; ks < nks_; ++ks) {
    const std::size_t v0 = static_cast<std::size_t>(ks) * nb_;
    others_.clear();
    int count = 0;
    for (int b = 0; b < nb_; ++b) {
      if (wanted_[v0 + b]) ++count;
      else others_.push_back(b);
    }
    if (count < width) {
      std::stable_sort(others_.begin(), others_.end(), [&](int a, int b) { return norms[v0 + a] > norms[v0 + b]; });
      for (int j = 0; j < width - count; ++j) wanted_[v0 + others_[j]] = 1;
    }
    i32* out = &selected[static_cast<std::size_t>(ks) * width];
    for (int b = 0; b < nb_; ++b)
      if (wanted_[v0 + b]) *out++ = b;
  }
  return width;
}

namespace {

// One block v[nks][m][npw] (and hv alike) made orthonormal; see orthonormalize_search_blocks.
// diag_limit: Cholesky QR is used if the factor's smallest diagonal entry stays above it (columns have at
// most unit length); tau: Gram eigenvalues below it are removed in the second tier.
template <class R>
void ortho_block(Device& dev, Cplx<R>*& v, Cplx<R>*& hv, int nks, int m, int npw, Cplx<R>*& scratch, double* alive,
                 double diag_limit, double tau, bool real, Cplx<R>* sv) {
  using C = Cplx<R>;
  const i64 sx = static_cast<i64>(m) * npw, sm = static_cast<i64>(m) * m;
  const C one{1, 0}, zero{0, 0};
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  C* gr = ar.alloc<C>(nks * sm);
  c64* g = ar.alloc<c64>(nks * sm);
  c64* g_keep = ar.alloc<c64>(nks * sm);
  double* d_min = ar.alloc<double>(nks);
  std::vector<double> rmin(nks);

  wave_gemm(dev, real, 'C', 'N', m, m, npw, one, v, npw, sx, sv ? sv : v, npw, sx, zero, gr, m, sm, nks);
  convert_complex(dev, gr, g, nks * sm);
  dev.copy(g_keep, g, static_cast<std::size_t>(nks) * sm * sizeof(c64));
  c64* inv = ar.alloc<c64>(nks * sm);
  int bad;
  {
    ScopedTimer timer(dev, "search block: Cholesky and inverse");
    bad = cholesky_inverse(dev, g, m, nks, real, inv);
  }
  bool well = bad == 0;
  if (well) {
    parallel_for(dev, nks, [=] __device__(i64 ks) {
      const c64* a = g + ks * sm;
      double mn = 1e300;
      for (int i = 0; i < m; ++i) mn = a[i * m + i].re < mn ? a[i * m + i].re : mn;
      d_min[ks] = mn;
    });
    dev.download(rmin.data(), d_min, nks * sizeof(double));
    for (double x : rmin) well = well && x > diag_limit;
  }
  if (well) {
    // V <- V U^-1 for the factor U in g: the small inverse (in double precision) applied to the blocks by
    // matrix products. A triangular solve on a block of npw rows is the slow way on a GPU; the second pass
    // repairs what the explicit inverse loses. The products go into the scratch block, which then takes
    // the block's place (the caller's pointers rotate): no copy of a block.
    C* t = ar.alloc<C>(nks * sm);
    const std::size_t bytes = static_cast<std::size_t>(nks) * sx * sizeof(C);
    auto apply_inverse = [&] {
      parallel_for(dev, nks * sm, [=] __device__(i64 idx) {
        t[idx] = C{static_cast<R>(inv[idx].re), static_cast<R>(inv[idx].im)};
      });
      ScopedTimer timer(dev, "search block: products with the inverse");
      for (C** block : {&v, &hv}) {
        wave_gemm(dev, real, 'N', 'N', npw, m, m, one, *block, npw, sx, t, m, sm, zero, scratch, npw, sx, nks);
        std::swap(*block, scratch);
      }
      if (sv) {  // the S images are this solver's own arrays, not shared blocks: copied back
        wave_gemm(dev, real, 'N', 'N', npw, m, m, one, sv, npw, sx, t, m, sm, zero, scratch, npw, sx, nks);
        dev.copy(sv, scratch, bytes);
      }
    };
    apply_inverse();
    wave_gemm(dev, real, 'C', 'N', m, m, npw, one, v, npw, sx, sv ? sv : v, npw, sx, zero, gr, m, sm, nks);
    convert_complex(dev, gr, g, nks * sm);
    {
      ScopedTimer timer(dev, "search block: Cholesky and inverse");
      bad = cholesky_inverse(dev, g, m, nks, real, inv);
    }
    LDFT_REQUIRE(bad == 0, "search block: the second Cholesky pass failed in " << bad << " channels");
    apply_inverse();
    parallel_for(dev, static_cast<i64>(nks) * m, [=] __device__(i64 i) { alive[i] = 1.0; });
    return;
  }
  // tier 2: G = U diag(lambda) U^H; new columns v U_j / sqrt(lambda_j), or zero where lambda_j is too small
  double* lam = ar.alloc<double>(static_cast<i64>(nks) * m);
  heev_batched(dev, g_keep, m, lam, nks, real);
  C* t = ar.alloc<C>(nks * sm);
  parallel_for(dev, nks * sm, [=] __device__(i64 idx) {
    const i64 ks = idx / sm;
    const int col = static_cast<int>((idx % sm) / m);
    const double l = lam[ks * m + col];
    const double sc = l > tau ? 1.0 / sqrt(l) : 0.0;
    const c64 u = g_keep[idx];
    t[idx] = C{static_cast<R>(u.re * sc), static_cast<R>(u.im * sc)};
  });
  parallel_for(dev, static_cast<i64>(nks) * m, [=] __device__(i64 i) { alive[i] = lam[i] > tau ? 1.0 : 0.0; });
  const std::size_t bytes = static_cast<std::size_t>(nks) * sx * sizeof(C);
  wave_gemm(dev, real, 'N', 'N', npw, m, m, one, v, npw, sx, t, m, sm, zero, scratch, npw, sx, nks);
  dev.copy(v, scratch, bytes);
  wave_gemm(dev, real, 'N', 'N', npw, m, m, one, hv, npw, sx, t, m, sm, zero, scratch, npw, sx, nks);
  dev.copy(hv, scratch, bytes);
  if (sv) {
    wave_gemm(dev, real, 'N', 'N', npw, m, m, one, sv, npw, sx, t, m, sm, zero, scratch, npw, sx, nks);
    dev.copy(sv, scratch, bytes);
  }
}

// The coefficient map U[nks][d][d] with (V U)^H (V U) = 1 for the search vectors V = [W, P] (d = na or
// 2 na columns), from the Cholesky factor of their Gram matrix scaled to a unit diagonal (P shrinks towards
// convergence: the scaling keeps it in the problem). False, and nothing is set, when the scaled matrix has
// no factor or one with a diagonal entry below 0.07: the caller then makes the tall blocks orthonormal.
template <class R>
bool search_metric(Device& dev, bool real, int nks, int na, int npw, bool have_p, const Cplx<R>* w, const Cplx<R>* p,
                   Cplx<R>* u, double* alive) {
  using C = Cplx<R>;
  ScopedTimer timer(dev, "search metric (Gram, small Cholesky)");
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  const int d = have_p ? 2 * na : na;
  const i64 s = static_cast<i64>(d) * d, sa = static_cast<i64>(na) * npw, len = s * nks;
  C* sg = ar.alloc<C>(len);
  c64* g = ar.alloc<c64>(len);
  c64* inv = ar.alloc<c64>(len);
  double* scale = ar.alloc<double>(static_cast<i64>(nks) * d);
  const C one{1, 0}, zero{0, 0};
  const C* v[2] = {w, p};
  for (int i = 0; i < d / na; ++i)
    for (int j = i; j < d / na; ++j)
      wave_gemm(dev, real, 'C', 'N', na, na, npw, one, v[i], npw, sa, v[j], npw, sa, zero,
                sg + i * na + static_cast<i64>(j) * na * d, d, s, nks);
  parallel_for(dev, static_cast<i64>(nks) * d, [=] __device__(i64 i) {
    const double x = sg[(i / d) * s + (i % d) * static_cast<i64>(d + 1)].re;
    scale[i] = x > 1e-50 ? 1.0 / sqrt(x) : 0.0;
  });
  parallel_for(dev, len, [=] __device__(i64 i) {
    const i64 k = i / s;
    const int r = static_cast<int>(i % d), c = static_cast<int>((i % s) / d);
    C a = sg[i];
    if (c < r) {  // the lower triangle from the upper one
      const C t = sg[k * s + static_cast<i64>(r) * d + c];
      a = C{t.re, -t.im};
    }
    const double f = scale[k * d + r] * scale[k * d + c];
    g[i] = c64{a.re * f, a.im * f};
  });
  if (cholesky_inverse(dev, g, d, nks, real, inv) != 0) return false;
  double* dmin = ar.alloc<double>(nks);
  parallel_for(dev, nks, [=] __device__(i64 k) {
    double mn = 1.0;
    for (int j = 0; j < d; ++j) mn = fmin(mn, g[k * s + j * static_cast<i64>(d + 1)].re);
    dmin[k] = mn;
  });
  std::vector<double> host(nks);
  dev.download(host.data(), dmin, sizeof(double) * nks);
  for (double x : host)
    if (!(x >= 0.07)) return false;
  parallel_for(dev, len, [=] __device__(i64 i) {
    const double f = scale[(i / s) * d + i % d];
    const c64 a = inv[i];
    u[i] = C{static_cast<R>(a.re * f), static_cast<R>(a.im * f)};
  });
  parallel_for(dev, static_cast<i64>(d) * nks, [=] __device__(i64 i) { alive[i] = 1.0; });
  dev.sync();  // scale and inv are scratch
  return true;
}

// The Rayleigh-Ritz matrix a[nks][m][m] (m = nb + d, upper triangle) of [X, V] for the orthonormal V U:
// the cross block X^H H V becomes (X^H H V) U and the search block U^H (V^H H V) U; the corner of X stays.
template <class R>
void whiten_ritz(Device& dev, bool real, int nks, int nb, int d, Cplx<R>* a, const Cplx<R>* u) {
  using C = Cplx<R>;
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  const int m = nb + d;
  const i64 s = static_cast<i64>(d) * d, sc = static_cast<i64>(nb) * d, sm = static_cast<i64>(m) * m;
  C* k = ar.alloc<C>(s * nks);
  C* tmp = ar.alloc<C>(s * nks);
  C* cross = ar.alloc<C>(sc * nks);
  C* out = ar.alloc<C>(sc * nks);
  const C one{1, 0}, zero{0, 0};
  parallel_for(dev, s * nks, [=] __device__(i64 i) {
    const int c = static_cast<int>((i % s) / d), r = static_cast<int>(i % d);
    const i64 b = (i / s) * sm;
    if (c >= r) {
      k[i] = a[b + static_cast<i64>(nb + c) * m + nb + r];
    } else {
      const C t = a[b + static_cast<i64>(nb + r) * m + nb + c];
      k[i] = C{t.re, -t.im};
    }
  });
  parallel_for(dev, sc * nks, [=] __device__(i64 i) {
    cross[i] = a[(i / sc) * sm + (nb + (i % sc) / nb) * static_cast<i64>(m) + i % nb];
  });
  wave_gemm(dev, real, 'N', 'N', nb, d, d, one, cross, nb, sc, u, d, s, zero, out, nb, sc, nks);
  wave_gemm(dev, real, 'N', 'N', d, d, d, one, k, d, s, u, d, s, zero, tmp, d, s, nks);
  wave_gemm(dev, real, 'C', 'N', d, d, d, one, u, d, s, tmp, d, s, zero, k, d, s, nks);
  parallel_for(dev, s * nks, [=] __device__(i64 i) {
    const int c = static_cast<int>((i % s) / d), r = static_cast<int>(i % d);
    if (r <= c) a[(i / s) * sm + static_cast<i64>(nb + c) * m + nb + r] = k[i];
  });
  parallel_for(dev, sc * nks, [=] __device__(i64 i) {
    a[(i / sc) * sm + (nb + (i % sc) / nb) * static_cast<i64>(m) + i % nb] = out[i];
  });
  dev.sync();  // the small blocks are scratch
}

// The search rows coef[d][nb] (leading dimension ldc) of the Ritz vectors of the whitened problem back to
// coefficients of V: coef <- U coef.
template <class R>
void unwhiten_coefficients(Device& dev, bool real, int nks, int nb, int d, Cplx<R>* coef, int ldc, i64 stride,
                           const Cplx<R>* u) {
  using C = Cplx<R>;
  ArenaScope scope(dev.arena());
  const i64 s = static_cast<i64>(d) * d, sc = static_cast<i64>(nb) * d;
  C* tmp = dev.arena().alloc<C>(sc * nks);
  const C one{1, 0}, zero{0, 0};
  wave_gemm(dev, real, 'N', 'N', d, nb, d, one, u, d, s, coef, ldc, stride, zero, tmp, d, sc, nks);
  parallel_for(dev, sc * nks, [=] __device__(i64 i) {
    coef[(i / sc) * stride + ((i % sc) / d) * static_cast<i64>(ldc) + i % d] = tmp[i];
  });
  dev.sync();  // tmp is scratch
}

}  // namespace

bool mixed_search_metric(Device& dev, bool real, int nks, int na, int npw, bool have_p, const c32* w, const c32* p,
                         c32* u, double* alive) {
  return search_metric(dev, real, nks, na, npw, have_p, w, p, u, alive);
}

void mixed_whiten_ritz(Device& dev, bool real, int nks, int nb, int d, c64* a, const c32* u) {
  ArenaScope scope(dev.arena());
  const int m = nb + d;
  const i64 sm = static_cast<i64>(m) * m, n = sm * nks;
  c32* s = dev.arena().alloc<c32>(n);
  convert_complex(dev, a, s, n);
  whiten_ritz(dev, real, nks, nb, d, s, u);
  // the search rows and columns came from single-precision products; the corner of X stays as it was
  parallel_for(dev, n, [=] __device__(i64 i) {
    if ((i % sm) / m >= nb) a[i] = c64{s[i].re, s[i].im};
  });
  dev.sync();  // s is scratch
}

void mixed_unwhiten_coefficients(Device& dev, bool real, int nks, int nb, int d, c32* coef, const c32* u) {
  unwhiten_coefficients(dev, real, nks, nb, d, coef, d, static_cast<i64>(d) * nb, u);
}

template <class R>
void orthonormalize_search_blocks(Device& dev, Cplx<R>*& w, Cplx<R>*& hw, Cplx<R>*& p, Cplx<R>*& hp, int nks, int nband,
                                  int npw, bool with_p, Cplx<R>*& scratch, double* alive_w, double* alive_p,
                                  bool real, Cplx<R>* sw, Cplx<R>* sp) {
  using C = Cplx<R>;
  ScopedTimer timer(dev, std::is_same_v<R, double> ? "orthonormalise" : "orthonormalise (single)");
  const int nb = nband;
  const bool dbl = std::is_same_v<R, double>;
  // W: Cholesky QR twice is safe up to a condition number of about 1 / sqrt(eps); Gram eigenvalues below
  // the second number are rounding noise of the Gram matrix or directions already in the span.
  ortho_block(dev, w, hw, nks, nb, npw, scratch, alive_w, dbl ? 1e-6 : 3e-3, dbl ? 1e-12 : 1e-4, real, sw);
  if (!with_p) return;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  const C one{1, 0}, zero{0, 0}, minus{-1, 0};
  ArenaScope scope(dev.arena());
  {
    // unit columns for P (and the same scaling for H P): thresholds then measure directions, not step sizes
    const i64 nvec = static_cast<i64>(nks) * nb;
    double* d_n = dev.arena().alloc<double>(nvec);
    reduce_rows(dev, nvec, npw, [=] __device__(i64 v, i64 gg) {
      const double re = p[v * npw + gg].re, im = p[v * npw + gg].im;
      return re * re + im * im;
    }, d_n);
    parallel_for(dev, nvec * npw, [=] __device__(i64 i) {
      const double n2 = d_n[i / npw];
      const R s = static_cast<R>(n2 > 0.0 ? 1.0 / sqrt(n2) : 0.0);
      p[i] = p[i] * s;
      hp[i] = hp[i] * s;
      if (sp) sp[i] = sp[i] * s;
    });
  }
  // P <- P - W (W^H P), H P <- H P - H W (W^H P), twice
  C* c = dev.arena().alloc<C>(nks * sg);
  for (int pass = 0; pass < 2; ++pass) {
    wave_gemm(dev, real, 'C', 'N', nb, nb, npw, one, sw ? sw : w, npw, sx, p, npw, sx, zero, c, nb, sg, nks);
    wave_gemm(dev, real, 'N', 'N', npw, nb, nb, minus, w, npw, sx, c, nb, sg, one, p, npw, sx, nks);
    // The second Gram needs all of P, but neither image. Keep H P and S P local until pass two.
    const int next_k = pass == 0 ? nb : 0;
    wave_rotate_term(dev, real, npw, nb, nb, minus, hw, c, nb, sg, one, hp, nks, next_k);
    if (sp) wave_rotate_term(dev, real, npw, nb, nb, minus, sw, c, nb, sg, one, sp, nks, next_k);
  }
  // P: stricter. What is left of a unit column of P after the projection against W is scaled back to unit
  // length, and with it the rounding of P and H P; a remainder below 3e-2 (1e-4 in double precision) is
  // removed. These are the limits at which the whole conjugate block used to be dropped, a rule that came
  // from a fixed-potential solve whose residual grew to 1e87 with an ill-conditioned [W, P].
  ortho_block(dev, p, hp, nks, nb, npw, scratch, alive_p, dbl ? 1e-4 : 3e-2, dbl ? 1e-8 : 1e-3, real, sp);
}

template <class R>
EigenResult Lobpcg<R>::solve(const EigenOptions& opt) {
  if (opt.rmm > 0 && !ham_.has_overlap()) return solve_rmm(opt);
  return solve_impl<false>(opt, nullptr);
}

template <class R>
EigenResult Lobpcg<R>::solve_with_extra(const EigenOptions& opt, const ExtraAction& add, int locked) {
  LDFT_REQUIRE(opt.rmm == 0 && add, "LOBPCG: extra action requires a callable and the block solver");
  LDFT_REQUIRE(!locked || (locked > 0 && locked < nb_ && !ham_.has_overlap() && !opt.weights && opt.nconv == 0),
               "LOBPCG: locked prefix requires an unweighted norm-conserving solve of the remaining bands");
  return solve_impl<true>(opt, &add, locked);
}

template <class R>
template <bool WithExtra>
EigenResult Lobpcg<R>::solve_impl(const EigenOptions& opt, const ExtraAction* add, int locked) {
  const int nb = nb_, nks = nks_, npw = npw_, nk = ham_.basis().nk();
  const bool real = ham_.basis().gamma_half();  // real functions on the half sphere: real block algebra
  const int nconv = opt.nconv > 0 ? std::min(opt.nconv, nb) : nb;
  const i64 sx = static_cast<i64>(nb) * npw, sg = static_cast<i64>(nb) * nb;
  const i64 nvec = static_cast<i64>(nks) * nb;
  const double* kin = ham_.basis().d_kin();
  const C one{1, 0}, zero{0, 0}, minus{-1, 0};
  EigenResult res;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* d_norm = ar.alloc<double>(nvec);
  double* d_ekin = ar.alloc_zero<double>(nvec);
  // search directions from the Hamiltonian's diagonal, also with an overlap: the kinetic and mean-field
  // terms alone (adding the projector diagonals of D and q, Quantum ESPRESSO's h_diag - e s_diag, changed
  // the steps by one either way on Si2 and Si8 PAW), against the kinetic one 26 -> 20 and 31 -> 22 steps
  const double eta = opt.precond_eta;
  const double* av = eta > 0.0 && ham_.veff() ? ham_.field_means() : nullptr;
  const int mmax = 3 * nb;
  C* hs = ar.alloc<C>(static_cast<i64>(nks) * mmax * mmax);
  C* cc = ar.alloc<C>(nks * sg);
  double* d_w = ar.alloc<double>(static_cast<i64>(nks) * mmax);
  double* d_alive = ar.alloc<double>(2 * nvec);  // columns of W, then of P, that the orthonormalisation kept
  std::vector<double> norms(nvec);
  i32* d_sel = ar.alloc<i32>(nvec);  // the bands searched along (EigenOptions::shrink)
  std::vector<i32> selected;
  // Unlike occupancy-based shrinking, a hard lock never rounds the search width
  // up to four by reintroducing invariant columns. The suffix map is fixed.
  const int first = WithExtra ? locked : 0;
  if (first) {
    const int width = nb - first;
    parallel_for(dev_, static_cast<i64>(nks) * width, [=] __device__(i64 i) { d_sel[i] = first + i % width; });
  }

  // Hermitian eigenproblem of small matrices a[nks][m][m] in the working precision, solved in double
  auto small_eig = [&](C* a, int m, double* w) {
    // Real wavefunctions in the single-precision solver: the real symmetric problem in single precision
    // (third external review: 6% of a Si64 SCF, with the same step counts). Small problems stay in double.
    if constexpr (std::is_same_v<R, float>) {
      if (real && m > 32 && fp32_ritz_) {
        syev_single_batched(dev_, a, m, w, nks);
        return;
      }
    }
    ArenaScope inner(dev_.arena());
    const i64 n = static_cast<i64>(nks) * m * m;
    c64* a64 = promoted(dev_, a, n);
    heev_batched(dev_, a64, m, w, nks, real);
    demote(dev_, a64, a, n);
  };

  // start: orthonormal X (S-orthonormal with an overlap operator), H X, Rayleigh-Ritz within the block
  const bool ov = ham_.has_overlap();
  LDFT_REQUIRE(!ov || sx_ != nullptr, "LOBPCG: the overlap operator was set after the solver was built");
  LobpcgSearch search(opt, nks, nb, nconv, !ov && !first, first);
  if (ov) {
    ham_.apply_s(x_, sx_, nb);
    orthonormalize_s(dev_, x_, sx_, nks, nb, npw, real);
  } else {
    orthonormalize(dev_, x_, nks, nb, npw, real);
  }
  ham_.apply(x_, hx_, nb);
  if constexpr (WithExtra) (*add)(x_, hx_, nb);
  wave_gemm(dev_, real, 'C', 'N', nb, nb, npw, one, x_, npw, sx, hx_, npw, sx, zero, cc, nb, sg, nks);
  small_eig(cc, nb, d_eps_);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, x_, npw, sx, cc, nb, sg, zero, t1_, npw, sx, nks);
  wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, hx_, npw, sx, cc, nb, sg, zero, t2_, npw, sx, nks);
  if (ov) wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, one, sx_, npw, sx, cc, nb, sg, zero, t5_, npw, sx, nks);
  std::swap(x_, t1_);
  std::swap(hx_, t2_);
  if (ov) std::swap(sx_, t5_);
  bool have_p = false;
  double r_last = 0.0, r_best = 1e300;  // the residual of the iteration before, the smallest so far

  for (int it = 0;; ++it) {
    C *x = x_, *hx = hx_, *w = w_;
    const C* sxr = ov ? sx_ : x_;  // the residual H x - eps S x
    double* eps = d_eps_;
    parallel_for(dev_, nvec * npw, [=] __device__(i64 i) { w[i] = hx[i] - sxr[i] * static_cast<R>(eps[i / npw]); });
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) {
      const double re = w[v * npw + g].re, im = w[v * npw + g].im;
      return re * re + im * im;
    }, d_norm);
    dev_.download(norms.data(), d_norm, nvec * sizeof(double));
    res_norms_.resize(static_cast<std::size_t>(nvec));
    for (i64 v = 0; v < nvec; ++v) {
      res_norms_[v] = std::sqrt(norms[v]);
      if constexpr (WithExtra)
        LDFT_REQUIRE(std::isfinite(res_norms_[v]), "LOBPCG: nonfinite residual with additional operator");
    }
    const double rmax = search.measure(norms, res_norms_.data());
    res.max_residual = rmax;
    res.iterations = it;
    if (rmax <= opt.tol) {
      res.converged = true;
      break;
    }
    if (it >= opt.max_iter) break;
    // A residual that turns up by half after the second iteration has reached what this precision resolves
    // (or a search space gone bad): further iterations made it worse every time it was seen. The caller
    // gets the residual it has and decides.
    // With an overlap the residual is not monotone: it doubles now and then on its way down (JTH Si PAW), and
    // the rule above ended every solve of that SCF after three iterations, 45 steps where 26 do. There a
    // solve ends when the residual has risen to ten times its smallest: the overlap of such a data set is
    // indefinite in the plane-wave basis (one eigenvalue near -4e-3 per atom), and from a residual near 1e-10
    // the search space loses its S-orthonormal basis and the vectors collapse (0.5 within 30 iterations).
    // A fixed extra operator can leave a cluster straddling the last requested band.
    // The Ritz trace still descends while its largest residual grows transiently;
    // restarting here repeatedly discards the conjugate directions that resolve the
    // cluster. Keep the same divergence safeguard as for the overlap problem.
    if (it >= 2 && ((ov || WithExtra) ? rmax > 10.0 * r_best : rmax > 1.5 * r_last)) break;
    r_last = rmax;
    r_best = std::min(r_best, rmax);

    // W: preconditioned residuals, columns normalised: Teter, Payne and Allan's function of the kinetic
    // energy, or the Hamiltonian's diagonal (EigenOptions::precond_eta)
    if (!av) reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 g) {
      const int ik = static_cast<int>((v / nb) % nk);
      const double t = kin[static_cast<i64>(ik) * npw + g];
      const double re = x[v * npw + g].re, im = x[v * npw + g].im;
      return t < 1e29 ? t * (re * re + im * im) : 0.0;
    }, d_ekin);
    // the search block: all bands, or those with something to gain (never with an overlap: S W, S P)
    const int na = first ? nb - first : search.select(norms, selected);
    const i32* sel = na < nb ? d_sel : nullptr;
    if (sel && !first) dev_.upload(d_sel, selected.data(), selected.size() * sizeof(i32));
    const i64 nsearch = static_cast<i64>(nks) * na, sa = static_cast<i64>(na) * npw, nw = nsearch * npw;
    const i64 sga = static_cast<i64>(nb) * na;
    {
      // the searched bands' residuals, preconditioned, packed into a free block
      C* wp = sel ? t1_ : w;
      parallel_for(dev_, nw, [=] __device__(i64 i) {
        const i64 col = i / npw, ks = col / na;
        const i64 v = ks * nb + (sel ? sel[col] : col % na);
        const int g = static_cast<int>(i % npw);
        const int ik = static_cast<int>(ks % nk);
        const double ek = d_ekin[v] > 1e-12 ? d_ekin[v] : 1.0;
        const double xk = kin[static_cast<i64>(ik) * npw + g] / (1.5 * ek);
        const double pp = 27.0 + xk * (18.0 + xk * (12.0 + 8.0 * xk));
        double pre = xk < 1e20 ? pp / (pp + 16.0 * xk * xk * xk * xk) : 0.0;
        if (av) {
          const i64 spin = ks / nk;
          const double t = kin[static_cast<i64>(ik) * npw + g];
          const double d = t * (1.0 + av[2 * spin + 1]) + av[2 * spin] - eps[v];
          pre = t < 1e29 ? 1.0 / (eta + 0.5 * (d + hypot(d, eta))) : 0.0;
        }
        const double nrm = d_norm[v] > 0.0 ? 1.0 / sqrt(d_norm[v]) : 0.0;
        wp[i] = w[v * npw + g] * static_cast<R>(pre * nrm);
      });
      if (sel) {
        std::swap(w_, t1_);
        if (have_p) {
          // the conjugate directions of the searched bands, packed alike (the last step holds all bands')
          const C *p = p_, *hp = hp_;
          C *tp = t3_, *thp = t4_;
          parallel_for(dev_, nw, [=] __device__(i64 i) {
            const i64 col = i / npw;
            const i64 src = ((col / na) * nb + sel[col]) * npw + i % npw;
            tp[i] = p[src];
            thp[i] = hp[src];
          });
          std::swap(p_, t3_);
          std::swap(hp_, t4_);
        }
      }
    }
    w = w_;
    project_out(dev_, x_, nb, w_, na, nks, npw, real, ov ? sx_ : nullptr);
    project_out(dev_, x_, nb, w_, na, nks, npw, real, ov ? sx_ : nullptr);
    // unit columns again after the projection
    reduce_rows(dev_, nsearch, npw, [=] __device__(i64 v, i64 g) {
      const double re = w[v * npw + g].re, im = w[v * npw + g].im;
      return re * re + im * im;
    }, d_norm);
    parallel_for(dev_, nw, [=] __device__(i64 i) {
      const double n2 = d_norm[i / npw];
      w[i] = w[i] * static_cast<R>(n2 > 0.0 ? 1.0 / sqrt(n2) : 0.0);
    });
    ham_.apply(w_, hw_, na);
    if constexpr (WithExtra) (*add)(w_, hw_, na);
    if (ov) ham_.apply_s(w_, sw_, nb);
    if (have_p) {
      // P <- P - X (X^H S P), and H P, S P alike
      ScopedTimer timer(dev_, std::is_same_v<R, double> ? "project out (GEMM)" : "project out (GEMM, single)");
      wave_gemm(dev_, real, 'C', 'N', nb, na, npw, one, ov ? sx_ : x_, npw, sx, p_, npw, sa, zero, cc, nb, sga, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, na, nb, minus, x_, npw, sx, cc, nb, sga, one, p_, npw, sa, nks);
      wave_gemm(dev_, real, 'N', 'N', npw, na, nb, minus, hx_, npw, sx, cc, nb, sga, one, hp_, npw, sa, nks);
      if (ov) wave_gemm(dev_, real, 'N', 'N', npw, nb, nb, minus, sx_, npw, sx, cc, nb, sg, one, sp_, npw, sx, nks);
    }
    // The search vectors: orthonormal in the small problem (set_search_metric), or as tall blocks
    ArenaScope metric_scope(dev_.arena());
    const bool metric = search_metric_ != 0 && !ov && std::is_same_v<R, float>;
    const int ntrial = have_p ? 2 * na : na;
    C* wu = nullptr;
    bool white = false;
    if (metric) {
      wu = ar.alloc<C>(static_cast<i64>(nks) * ntrial * ntrial);
      white = search_metric(dev_, real, nks, na, npw, have_p, w_, p_, wu, d_alive);
    }
    if (!white)
      orthonormalize_search_blocks(dev_, w_, hw_, p_, hp_, nks, na, npw, have_p, t1_, d_alive, d_alive + nsearch, real,
                                   ov ? sw_ : nullptr, ov ? sp_ : nullptr);

    // Rayleigh-Ritz in span[X, W, P]: X with all bands, W and P with the searched ones
    const int nblk = have_p ? 3 : 2;
    const int m = nb + (nblk - 1) * na;
    const i64 sm = static_cast<i64>(m) * m;
    {
      ScopedTimer rr_timer(dev_, std::is_same_v<R, double> ? "Rayleigh-Ritz (GEMM + eig)"
                                                             : "Rayleigh-Ritz (GEMM + eig, single)");
      const C* v[3] = {x_, w_, p_};
      const C* hv[3] = {hx_, hw_, hp_};
      const C* sv[3] = {sx_, sw_, sp_};
      const int wd[3] = {nb, na, na}, off[3] = {0, nb, nb + na};
      const i64 st[3] = {sx, sa, sa};
      dev_.zero(hs, static_cast<std::size_t>(nks) * sm * sizeof(C));
      // At a fixed Hamiltonian X^H H X is the diagonal of the Ritz values X came with, and X^H H P vanishes
      // for the conjugate directions as projected against X (before any mixing with W): not multiplied out.
      const bool known = metric && search_metric_ >= 2;
      for (int a = 0; a < nblk; ++a)
        for (int b = a; b < nblk; ++b) {
          if (known && a == 0 && b == 0) {
            parallel_for(dev_, nvec, [=] __device__(i64 i) {
              hs[(i / nb) * sm + (i % nb) * static_cast<i64>(m + 1)] = C{static_cast<R>(eps[i]), 0};
            });
            continue;
          }
          if (known && white && a == 0 && b == 2) continue;
          wave_gemm(dev_, real, 'C', 'N', wd[a], wd[b], npw, one, v[a], npw, st[a], hv[b], npw, st[b], zero,
                       hs + static_cast<i64>(off[b]) * m + off[a], m, sm, nks);
        }
      // a column the orthonormalisation removed is zero: keep its (decoupled) Ritz value out of the way
      parallel_for(dev_, static_cast<i64>(nks) * (m - nb), [=] __device__(i64 i) {
        const i64 ks = i / (m - nb);
        const int j = static_cast<int>(i % (m - nb));
        if (d_alive[(j / na) * nsearch + ks * na + j % na] < 0.5) {
          const i64 d = ks * sm + static_cast<i64>(nb + j) * m + nb + j;
          hs[d] = C{static_cast<R>(kDeadColumnEnergy), 0};
        }
      });
      if (white) whiten_ritz(dev_, real, nks, nb, ntrial, hs, wu);
      small_eig(hs, m, d_w);
      if (white) unwhiten_coefficients(dev_, real, nks, nb, ntrial, hs + nb, m, sm, wu);
      // new X and H X from all blocks; new P and H P from W and P only. With conj_reuse_ the new X is
      // X c_x + P_new (P_new = W c_w + P c_p is formed anyway): the products of W and P with the X rows are
      // not done twice (astra's Si216 review, 29 Nov 2026).
      const bool reuse = conj_reuse_;
      for (int a = 0; a < nblk; ++a) {
        // Every target has the same output-column owners throughout the sum. Gather only its last
        // term; with reuse X c_x is already complete before the separate addition of P_new below.
        const int next_k = a + 1 < nblk ? wd[a + 1] : 0;
        auto rotate = [&](C* dst, C* hdst, C* sdst, C beta, int next) {
          const C* coeff = hs + off[a];
          wave_rotate_term(dev_, real, npw, nb, wd[a], one, v[a], coeff, m, sm, beta, dst, nks, next);
          wave_rotate_term(dev_, real, npw, nb, wd[a], one, hv[a], coeff, m, sm, beta, hdst, nks, next);
          if (ov) wave_rotate_term(dev_, real, npw, nb, wd[a], one, sv[a], coeff, m, sm, beta, sdst, nks, next);
        };
        if (a == 0 || !reuse) rotate(t1_, t2_, t5_, a == 0 ? zero : one, reuse ? 0 : next_k);
        if (a >= 1) rotate(t3_, t4_, t6_, a == 1 ? zero : one, next_k);
      }
      if (reuse) {
        C *x1 = t1_, *x2 = t2_, *x5 = t5_;
        const C *p1 = t3_, *p2 = t4_, *p5 = t6_;
        parallel_for(dev_, nks * sx, [=] __device__(i64 i) {
          x1[i] = x1[i] + p1[i];
          x2[i] = x2[i] + p2[i];
          if (ov) x5[i] = x5[i] + p5[i];
        });
      }
      parallel_for(dev_, nvec, [=] __device__(i64 vv) { eps[vv] = d_w[(vv / nb) * m + vv % nb]; });
    }
    std::swap(x_, t1_);
    std::swap(hx_, t2_);
    std::swap(p_, t3_);
    std::swap(hp_, t4_);
    if (ov) {
      std::swap(sx_, t5_);
      std::swap(sp_, t6_);
    }
    have_p = true;
  }
  dev_.download(eps_.data(), d_eps_, eps_.size() * sizeof(double));
  return res;
}

template class Lobpcg<double>;
template class Lobpcg<float>;
template void orthonormalize_search_blocks<double>(Device&, c64*&, c64*&, c64*&, c64*&, int, int, int, bool, c64*&,
                                                   double*, double*, bool, c64*, c64*);
template void orthonormalize_search_blocks<float>(Device&, c32*&, c32*&, c32*&, c32*&, int, int, int, bool, c32*&,
                                                  double*, double*, bool, c32*, c32*);
template void Lobpcg<double>::adopt<float>(const c32*);
template void Lobpcg<float>::adopt<double>(const c64*);

}  // namespace ldft
