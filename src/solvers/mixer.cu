#include "solvers/mixer.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "core/parallel_for.cuh"

namespace ldft {
namespace {

// Solve the regularized Anderson normal equations; an empty result signals a history restart.
std::vector<double> solve_history(std::vector<double> a, const std::vector<double>& b) {
  const int m = static_cast<int>(b.size());
  double dmax = 0.0, dmin = 1e300;
  for (int i = 0; i < m; ++i) {
    dmax = std::max(dmax, a[i * m + i]);
    dmin = std::min(dmin, a[i * m + i]);
  }
  for (int i = 0; i < m; ++i) a[i * m + i] += 1e-12 * dmax;  // Tikhonov
  if (!(dmax > 0.0 && dmin > 1e-14 * dmax)) return {};
  std::vector<double>& l = a;
  for (int j = 0; j < m; ++j) {
    double d = l[j * m + j];
    for (int k = 0; k < j; ++k) d -= l[j * m + k] * l[j * m + k];
    if (!(d > 1e-13 * dmax)) return {};
    l[j * m + j] = std::sqrt(d);
    for (int i = j + 1; i < m; ++i) {
      double v = l[i * m + j];
      for (int k = 0; k < j; ++k) v -= l[i * m + k] * l[j * m + k];
      l[i * m + j] = v / l[j * m + j];
    }
  }
  std::vector<double> gamma(m, 0.0);
  std::vector<double> y(m);
  for (int i = 0; i < m; ++i) {
    double v = b[i];
    for (int k = 0; k < i; ++k) v -= l[i * m + k] * y[k];
    y[i] = v / l[i * m + i];
  }
  for (int i = m - 1; i >= 0; --i) {
    double v = y[i];
    for (int k = i + 1; k < m; ++k) v -= l[k * m + i] * gamma[k];
    gamma[i] = v / l[i * m + i];
  }
  return gamma;
}

}  // namespace

MixerOptions resolve_mixer(const MixerOptions& opt, double gmin, bool fixed_occupations, double vacuum) {
  MixerOptions o = opt;
  if (o.kerker_q0 < 0)
    o.kerker_q0 = fixed_occupations && gmin < o.kerker_gmin && vacuum < o.vacuum_fraction ? o.kerker_auto_q0 : 0.0;
  if (o.alpha < 0) o.alpha = o.kerker_q0 > 0 ? 0.9 : 0.6;
  return o;
}

Mixer::Mixer(Device& dev, const PwBasis& basis, int ncomp, const MixerOptions& opt)
    : dev_(dev), basis_(basis), ncomp_(ncomp), ng_(basis.ng()), opt_(opt), len_(static_cast<i64>(ncomp) * basis.ng()) {
  LDFT_REQUIRE(opt.history >= 1, "mixer history must be at least 1");
  // automatic values not resolved by the caller (resolve_mixer): no filter
  if (opt_.kerker_q0 < 0) opt_.kerker_q0 = 0.0;
  if (opt_.alpha < 0) opt_.alpha = opt_.kerker_q0 > 0 ? 0.9 : 0.6;
  LDFT_REQUIRE(opt.fcc_repeats >= 0, "mix_fcc_repeats must be nonnegative");
  Arena& ar = dev.arena();
  hist_x_ = ar.alloc_zero<c64>(opt.history * len_);
  hist_r_ = ar.alloc_zero<c64>(opt.history * len_);
  last_x_ = ar.alloc_zero<c64>(len_);
  last_r_ = ar.alloc_zero<c64>(len_);
  res_ = ar.alloc_zero<c64>(len_);
  if (ncomp == 1 && opt.fcc_repeats > 0) {
    const int repeats = opt.fcc_repeats;
    const auto& miller = basis.rho_sphere().miller;
    std::vector<unsigned char> mask(ng_);
    for (int g = 0; g < ng_; ++g) {
      const auto* hkl = miller.data() + 3 * static_cast<std::size_t>(g);
      // Conventional FCC reciprocal indices are either all even or all odd.
      const int h = hkl[0], k = hkl[1], l = hkl[2];
      mask[g] = h % repeats == 0 && k % repeats == 0 && l % repeats == 0 &&
                ((h / repeats) & 1) == ((k / repeats) & 1) && ((k / repeats) & 1) == ((l / repeats) & 1);
    }
    const auto members = std::count(mask.begin(), mask.end(), 1);
    if (members > 1 && members < ng_) {  // G=0 alone cannot supply a charge-conserving history.
      fcc_group_ = ar.alloc<unsigned char>(ng_);
      dev_.upload(fcc_group_, mask.data(), mask.size());
      dev_.sync();
    }
  }
}

double Mixer::dot(const c64* a, const c64* b) const {
  const double* g2v = basis_.d_rho_g2();
  const int ng = ng_;
  const double q1sq = opt_.metric_q1 * opt_.metric_q1;
  // weight of the G = 0 component: that of the shortest non-zero G (index 1 in the sorted sphere)
  const auto s = reduce_sum<1>(dev_, len_, [=] __device__(i64 i, double* acc) {
    const int g = static_cast<int>(i % ng);
    const double g2 = g2v[g > 0 ? g : (ng > 1 ? 1 : 0)];
    const double w = g2 > 1e-14 ? (g2 + q1sq) / g2 : 1.0;
    acc[0] += w * (a[i].re * b[i].re + a[i].im * b[i].im);
  });
  return s[0];
}

int Mixer::ldos_solve(const c64* b, c64* y, double tol, int max_iter) {
  LDFT_REQUIRE(grid_ && ldos_r_, "LDOS preconditioner: no local density of states set");
  const int ng = ng_;
  const i64 n = grid_->nfft();
  const double* g2v = basis_.d_rho_g2();
  const double* dloc = ldos_r_;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* vr = ar.alloc<double>(n);
  c64* vg = ar.alloc<c64>(ng);
  c64* w = ar.alloc<c64>(ng);
  const int m = max_iter;
  c64* basis = ar.alloc<c64>(static_cast<i64>(m + 1) * ng);
  const auto dsum = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) { acc[0] += dloc[r]; });
  const double dtot = dsum[0];
  // Right preconditioner of the Krylov solve: the operator of a homogeneous metal with the cell's mean
  // density of states, whose inverse is the Kerker filter G^2 / (G^2 + 4 pi <D>). Without it the iteration
  // count grows with the cell's longest dimension (condition number 1 + 4 pi D / G_min^2).
  const double q2 = 4.0 * 3.14159265358979323846 * dtot / static_cast<double>(n);
  c64* z = ar.alloc<c64>(ng);
  auto precondition = [&](const c64* in, c64* out) {
    parallel_for(dev_, ng, [=] __device__(i64 g) {
      const double g2 = g2v[g];
      out[g] = g2 > 1e-14 ? in[g] * (g2 / (g2 + q2)) : in[g];
    });
  };
  auto rdot = [&](const c64* a, const c64* c) {
    const auto t = reduce_sum<1>(dev_, ng, [=] __device__(i64 g, double* acc) { acc[0] += a[g].re * c[g].re + a[g].im * c[g].im; });
    return t[0];
  };
  // out = (1 - chi0 v_c) in = in + D (v - <D v> / <D>), v = v_c in
  auto apply = [&](const c64* in, c64* out) {
    parallel_for(dev_, ng, [=] __device__(i64 g) {
      const double g2 = g2v[g];
      vg[g] = g2 > 1e-14 ? in[g] * (4.0 * 3.14159265358979323846 / g2) : c64{0.0, 0.0};
    });
    grid_->g_to_r(vg, vr);
    double mean = 0.0;
    if (dtot > 0.0) {
      const auto t = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) { acc[0] += dloc[r] * vr[r]; });
      mean = t[0] / dtot;
    }
    parallel_for(dev_, n, [=] __device__(i64 r) { vr[r] = dloc[r] * (vr[r] - mean); });
    grid_->r_to_g(vr, out);
    parallel_for(dev_, ng, [=] __device__(i64 g) { out[g] += in[g]; });
  };
  const double bnorm = std::sqrt(rdot(b, b));
  dev_.zero(y, static_cast<std::size_t>(ng) * sizeof(c64));
  if (!(bnorm > 0.0) || !(dtot > 0.0)) {
    // no metal anywhere (or nothing to solve): the operator is the identity
    dev_.copy(y, b, static_cast<std::size_t>(ng) * sizeof(c64));
    return 0;
  }
  // GMRES from y = 0 with modified Gram-Schmidt; the small least-squares problem on the host
  std::vector<double> h(static_cast<std::size_t>(m + 1) * m, 0.0), cs(m), sn(m), gvec(m + 1, 0.0);
  {
    c64* v0 = basis;
    const double inv = 1.0 / bnorm;
    parallel_for(dev_, ng, [=] __device__(i64 g) { v0[g] = b[g] * inv; });
  }
  gvec[0] = bnorm;
  int k = 0;
  for (; k < m; ++k) {
    c64* vk = basis + static_cast<i64>(k) * ng;
    precondition(vk, z);
    apply(z, w);
    for (int j = 0; j <= k; ++j) {
      const c64* vj = basis + static_cast<i64>(j) * ng;
      const double hjk = rdot(vj, w);
      h[j * m + k] = hjk;
      parallel_for(dev_, ng, [=] __device__(i64 g) { w[g] -= vj[g] * hjk; });
    }
    const double hn = std::sqrt(rdot(w, w));
    h[(k + 1) * m + k] = hn;
    if (hn > 0.0) {
      c64* vn = basis + static_cast<i64>(k + 1) * ng;
      const double inv = 1.0 / hn;
      parallel_for(dev_, ng, [=] __device__(i64 g) { vn[g] = w[g] * inv; });
    }
    // Givens rotations on column k
    for (int j = 0; j < k; ++j) {
      const double a = h[j * m + k], c = h[(j + 1) * m + k];
      h[j * m + k] = cs[j] * a + sn[j] * c;
      h[(j + 1) * m + k] = -sn[j] * a + cs[j] * c;
    }
    const double a = h[k * m + k], c = h[(k + 1) * m + k];
    const double rr = std::hypot(a, c);
    cs[k] = rr > 0.0 ? a / rr : 1.0;
    sn[k] = rr > 0.0 ? c / rr : 0.0;
    h[k * m + k] = rr;
    h[(k + 1) * m + k] = 0.0;
    gvec[k + 1] = -sn[k] * gvec[k];
    gvec[k] = cs[k] * gvec[k];
    if (std::fabs(gvec[k + 1]) <= tol * bnorm || hn == 0.0) {
      ++k;
      break;
    }
  }
  // back substitution, y = M^-1 sum_j c_j v_j
  std::vector<double> coef(k, 0.0);
  for (int i = k - 1; i >= 0; --i) {
    double t = gvec[i];
    for (int j = i + 1; j < k; ++j) t -= h[i * m + j] * coef[j];
    coef[i] = t / h[i * m + i];
  }
  for (int j = 0; j < k; ++j) {
    const c64* vj = basis + static_cast<i64>(j) * ng;
    const double cj = coef[j];
    parallel_for(dev_, ng, [=] __device__(i64 g) { w[g] = (j == 0 ? c64{0.0, 0.0} : w[g]) + vj[g] * cj; });
  }
  if (k > 0) precondition(w, y);
  dev_.sync();
  return k;
}

namespace {

constexpr int kFuse = 16;  // products of one reduction, history slots of one update pass

struct DotSet {
  const c64* a[kFuse];
  const c64* b[kFuse];
  int k;
};

template <int K, bool Partitioned>
void weighted_dots(const Device& dev, i64 len, int ng, const double* g2v, double q1sq, const DotSet& set,
                   double* out, const unsigned char* mask, int group) {
  // the weight and the products exactly as in Mixer::dot (the same sums: reduce_sum adds every component alike)
  const auto s = reduce_sum<K>(dev, len, [=] __device__(i64 i, double* acc) {
    const int g = static_cast<int>(i % ng);
    if (Partitioned && mask[g] != group) return;
    const double g2 = g2v[g > 0 ? g : (ng > 1 ? 1 : 0)];
    const double w = g2 > 1e-14 ? (g2 + q1sq) / g2 : 1.0;
#pragma unroll
    for (int c = 0; c < K; ++c)
      if (c < set.k) acc[c] += w * (set.a[c][i].re * set.b[c][i].re + set.a[c][i].im * set.b[c][i].im);
  });
  for (int c = 0; c < set.k; ++c) out[c] = s[c];
}

template <bool Partitioned>
struct Combination {
  const c64* hx[kFuse];
  const c64* hr[kFuse];
  double g[kFuse];
  double fcc[Partitioned ? kFuse : 1];
  int m;
};

}  // namespace

template <bool Partitioned>
void Mixer::dots(const c64* const* a, const c64* const* b, int k, double* out, int group) const {
  const double q1sq = opt_.metric_q1 * opt_.metric_q1;
  for (int c0 = 0; c0 < k; c0 += kFuse) {
    DotSet set{};
    set.k = std::min(kFuse, k - c0);
    for (int c = 0; c < set.k; ++c) {
      set.a[c] = a[c0 + c];
      set.b[c] = b[c0 + c];
    }
    if (set.k <= 4) weighted_dots<4, Partitioned>(dev_, len_, ng_, basis_.d_rho_g2(), q1sq, set, out + c0, fcc_group_, group);
    else if (set.k <= 8) weighted_dots<8, Partitioned>(dev_, len_, ng_, basis_.d_rho_g2(), q1sq, set, out + c0, fcc_group_, group);
    else weighted_dots<16, Partitioned>(dev_, len_, ng_, basis_.d_rho_g2(), q1sq, set, out + c0, fcc_group_, group);
  }
}

template <bool Partitioned>
void Mixer::combine(const c64* x_from, c64* x_next, const double* gamma, int m, bool step, double q0sq,
                    const double* gamma_fcc) const {
  const i64 len = len_;
  const int ng = ng_;
  c64* res = res_;
  const double* g2v = basis_.d_rho_g2();
  const double alpha = opt_.alpha, alpha_mag = opt_.alpha_mag;
  const unsigned char* groups = fcc_group_;
  int j0 = 0;
  do {
    Combination<Partitioned> c{};
    c.m = std::min(kFuse, m - j0);
    for (int t = 0; t < c.m; ++t) {
      c.hx[t] = hist_x_ + (j0 + t) * len;
      c.hr[t] = hist_r_ + (j0 + t) * len;
      c.g[t] = gamma[j0 + t];
      if constexpr (Partitioned) c.fcc[t] = gamma_fcc[j0 + t];
    }
    const c64* from = j0 == 0 ? x_from : x_next;
    const bool last = j0 + c.m >= m, with_step = step && last;
    parallel_for(dev_, len, [=] __device__(i64 i) {
      c64 x = from[i], r = res[i];
      for (int t = 0; t < kFuse; ++t)
        if (t < c.m) {
          double weight = c.g[t];
          if (Partitioned && groups[i]) weight = c.fcc[t];
          x -= c.hx[t][i] * weight;
          r -= c.hr[t][i] * weight;
        }
      if (with_step) {
        double p = alpha_mag;
        if (i < ng) {
          const double g2 = g2v[i];
          p = (q0sq > 0.0 && g2 > 1e-14) ? alpha * g2 / (g2 + q0sq) : alpha;
        }
        x += r * p;
      }
      x_next[i] = x;
      res[i] = r;
    });
    j0 += c.m;
  } while (j0 < m);
}

double Mixer::mix(const c64* x_in, const c64* x_out, c64* x_next, const std::vector<double>* aux_in,
                  const std::vector<double>* aux_out, std::vector<double>* aux_next) {
  const i64 len = len_;
  const int ng = ng_, hist = opt_.history;
  c64 *res = res_, *last_x = last_x_, *last_r = last_r_;
  if (gram_.empty()) gram_.assign(static_cast<std::size_t>(hist) * hist, 0.0);
  // auxiliary quantities: residual and inner product on the host
  const bool aux = aux_in != nullptr;
  const bool split = fcc_group_ && !aux && !ldos_r_;
  if (split != split_was_active_ && have_last_) {
    // The cached rows describe a different partition of the reciprocal sphere.
    reset();
    have_last_ = false;
  }
  split_was_active_ = split;
  LDFT_REQUIRE(!aux || (aux_out && aux_next && aux_in->size() == aux_out->size()), "mixer: auxiliary vectors do not fit");
  const std::size_t na = aux ? aux_in->size() : 0;
  const double vol = basis_.lattice().volume();
  const double aw = opt_.aux_weight / (vol * vol);
  auto adot = [&](const std::vector<double>& a, const std::vector<double>& b) {
    double t = 0.0;
    for (std::size_t i = 0; i < na; ++i) t += a[i] * b[i];
    return aw * t;
  };
  std::vector<double> ares(na);
  for (std::size_t i = 0; i < na; ++i) ares[i] = (*aux_out)[i] - (*aux_in)[i];
  if (aux && hist_ax_.empty()) {
    hist_ax_.assign(hist, std::vector<double>(na, 0.0));
    hist_ar_.assign(hist, std::vector<double>(na, 0.0));
  }

  // the residual, the newest differences (into slot head_) and the previous values, in one pass
  const bool write = have_last_;
  const int newest = head_;
  c64* hx = hist_x_ + newest * len;
  c64* hr = hist_r_ + newest * len;
  parallel_for(dev_, len, [=] __device__(i64 i) {
    const c64 x = x_in[i], r = x_out[i] - x;
    res[i] = r;
    if (write) {
      hx[i] = x - last_x[i];
      hr[i] = r - last_r[i];
    }
    last_x[i] = x;
    last_r[i] = r;
  });
  if (write) {
    for (std::size_t i = 0; i < na; ++i) {
      hist_ax_[newest][i] = (*aux_in)[i] - last_ax_[i];
      hist_ar_[newest][i] = ares[i] - last_ar_[i];
    }
    head_ = (head_ + 1) % hist;
    count_ = std::min(count_ + 1, hist);
  }
  have_last_ = true;
  if (aux) {
    last_ax_ = *aux_in;
    last_ar_ = ares;
  }

  // products: |R|^2, b_i = dR_i . R, and the newest slot's row of the Gram matrix dR_newest . dR_j
  int m = count_;
  std::vector<const c64*> pa{res}, pb{res};
  for (int i = 0; i < m; ++i) {
    pa.push_back(hist_r_ + i * len);
    pb.push_back(res);
  }
  if (write)
    for (int j = 0; j < m; ++j) {
      pa.push_back(hist_r_ + newest * len);
      pb.push_back(hist_r_ + j * len);
    }
  std::vector<double> prod(pa.size());
  std::vector<double> prod_fcc;
  if (split) {
    if (gram_fcc_.empty()) gram_fcc_.resize(gram_.size());
    prod_fcc.resize(pa.size());
    dots<true>(pa.data(), pb.data(), static_cast<int>(pa.size()), prod.data(), 0);
    dots<true>(pa.data(), pb.data(), static_cast<int>(pa.size()), prod_fcc.data(), 1);
  } else {
    dots<false>(pa.data(), pb.data(), static_cast<int>(pa.size()), prod.data());
  }
  const double rnorm = std::sqrt(std::max(0.0, prod[0] + (split ? prod_fcc[0] : 0.0) + (aux ? adot(ares, ares) : 0.0)));
  if (write) {
    for (int j = 0; j < m; ++j) {
      const double extra = aux ? adot(hist_ar_[newest], hist_ar_[j]) : 0.0;
      gram_[newest * hist + j] = gram_[j * hist + newest] = prod[1 + m + j] + extra;
      if (split) gram_fcc_[newest * hist + j] = gram_fcc_[j * hist + newest] = prod_fcc[1 + m + j];
    }
  }

  std::vector<double> gamma, gamma_fcc;
  if (m > 0) {
    auto fit = [&](const std::vector<double>& gram, const std::vector<double>& rhs, bool joint) {
      std::vector<double> a(static_cast<std::size_t>(m) * m), b(m);
      for (int i = 0; i < m; ++i) {
        b[i] = rhs[1 + i] + (aux ? adot(hist_ar_[i], ares) : 0.0);
        if (joint) b[i] += prod_fcc[1 + i];
        for (int j = 0; j < m; ++j) {
          a[i * m + j] = gram[i * hist + j];
          if (joint) a[i * m + j] += gram_fcc_[i * hist + j];
        }
      }
      return solve_history(std::move(a), b);
    };
    gamma = fit(gram_, prod, false);
    if (split) {
      gamma_fcc = fit(gram_fcc_, prod_fcc, false);
      if (gamma.empty() || gamma_fcc.empty()) {
        gamma_fcc.clear();
        gamma = fit(gram_, prod, true);
      }
    }
    if (gamma.empty()) {
      reset();
      m = 0;
    }
  }

  // x_bar = x - sum gamma dx, r_bar = R - sum gamma dR, next = x_bar + P r_bar
  last_ldos_it_ = 0;
  if (ldos_r_) {
    // the charge residual becomes the screened one; the plain step alpha follows
    combine<false>(x_in, x_next, gamma.data(), m, false, 0.0);
    ArenaScope scope(dev_.arena());
    c64* y = dev_.arena().alloc<c64>(ng);
    last_ldos_it_ = ldos_solve(res, y);
    dev_.copy(res, y, static_cast<std::size_t>(ng) * sizeof(c64));
    dev_.sync();
    combine<false>(x_next, x_next, nullptr, 0, true, 0.0);
  } else {
    const double q0sq = opt_.kerker_q0 * opt_.kerker_q0;
    if (gamma_fcc.empty()) combine<false>(x_in, x_next, gamma.data(), m, true, q0sq);
    else combine<true>(x_in, x_next, gamma.data(), m, true, q0sq, gamma_fcc.data());
  }
  if (aux) {
    std::vector<double> next = *aux_in;
    for (int j = 0; j < m; ++j)
      for (std::size_t i = 0; i < na; ++i) {
        next[i] -= gamma[j] * hist_ax_[j][i];
        ares[i] -= gamma[j] * hist_ar_[j][i];
      }
    for (std::size_t i = 0; i < na; ++i) next[i] += opt_.alpha * ares[i];
    *aux_next = std::move(next);
  }
  return rnorm;
}

}  // namespace ldft
