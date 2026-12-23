// Layer 3: variational two-kernel RI-K. See Weigend, PCCP 4, 4285 (2002) for RI-K.
// This decomposition uses *orthogonal* charts in the two whitened metric spaces;
// it never subtracts two almost equal four-centre matrices. All matrices here
// are column-major, AO pairs on the leading axis. The J fit is never modified.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "operators/gto_arena_guard.hpp"
#include "operators/gto_fit.cuh"

namespace ldft::gto {
namespace {
// FP64 throughout setup and spectral pullbacks, independent of SCF predictors.
void mm(Device& dev, int m, int n, int k, const double* x, const double* y, double* out,
        double alpha = 1, double beta = 0, char tx = 'N', char ty = 'N', int ldx = 0, int ldo = 0) {
  gemm_batched(dev, tx, ty, m, n, k, alpha, x, ldx ? ldx : (tx == 'N' ? m : k), 0,
               y, ty == 'N' ? k : n, 0, beta, out, ldo ? ldo : m, 0, 1);
}

// svec(A) has sqrt(2) on off-diagonal rows. This makes the residual norm
// the full AO-pair Frobenius norm (including both orientations of a pair).
double* pair_weights(Device& dev, int ns, int np, const int* index) {
  double* s = dev.arena().alloc<double>(np);
  parallel_for(dev, np, [=] __device__(i64 i) { s[i] = 1.4142135623730950488; });
  parallel_for(dev, ns, [=] __device__(i64 i) {
    const int row = fit_row(index, pair_index(i, i, ns));
    if (row >= 0) s[row] = 1;
  });
  return s;
}

void add_identity_inverse(Device& dev, double* m, int n) {
  parallel_for(dev, n, [=] __device__(i64 i) { m[i * (n + 1)] += 1; });
  LDFT_REQUIRE(dense_solver::cholesky_upper_inv_real(dev, m, n) == 0,
               "gto: non-positive weighted exchange chart");
}
}  // namespace

void GtoDf::build_exchange(GtoDf& j, double a, double cutoff, double tol, double* stats) {
  const int n = naux_raw(), ns = nao();
  LDFT_REQUIRE(a > 0 && a < 1 && tol >= 0 && tol <= 1 && cutoff > 0 && omega_ > 0,
               "gto: invalid weighted exchange parameters");
  LDFT_REQUIRE(!w_ && !direct_ && !work_host_ && ndev_req_ < 0 && j.exchange_in_core() &&
               j.omega_ == 0 && j.nao() == ns && j.naux_raw() == n && j.naux() == n && j.pairs_ == pairs_,
               "gto: weighted exchange requires resident dense fits with a common auxiliary basis");
  auto same_basis = [](const HostBasis& x, const HostBasis& y) {
    return x.meta == y.meta && x.val == y.val && x.exps == y.exps && x.coefs == y.coefs &&
           std::equal(x.shells.begin(), x.shells.end(), y.shells.begin(), y.shells.end(),
                      [](const Shell& l, const Shell& r) {
      return l.l == r.l && l.nprim == r.nprim && l.prim == r.prim && l.fac == r.fac &&
             std::equal(l.center, l.center + 3, r.center);
    });
  };
  LDFT_REQUIRE(same_basis(orb_h_, j.orb_h_) && same_basis(aux_h_, j.aux_h_),
               "gto: weighted exchange requires identical orbital and auxiliary bases");
  j.dev_.sync();
  auto& ar = dev_.arena();
  const i64 nn = i64(n) * n;
  // The uncompressed spectral fit pads removed modes with zero columns of W^T.
  if (!j.w_lower_) {
    std::vector<double> last(n);
    dev_.download(last.data(), j.w_ + nn - n, n * sizeof(double));
    LDFT_REQUIRE(std::any_of(last.begin(), last.end(), [](double v) { return v != 0; }),
                 "gto: weighted exchange needs linearly independent Coulomb auxiliaries");
  }
  double* e = lr_vectors_ = ar.alloc<double>(nn);
  double* ev = lr_values_ = ar.alloc<double>(n);
  fill_auxiliary_metric(dev_, orb_, aux_, rys_, omega_, e, true);
  dense_solver::syevd_real(dev_, e, n, ev);
  std::vector<double> vals(n);
  dev_.download(vals.data(), ev, n * sizeof(double));
  const int off = static_cast<int>(std::upper_bound(vals.begin(), vals.end(), cutoff) - vals.begin());
  const int q = lr_rank_ = n - off;
  LDFT_REQUIRE(q > 0, "gto: no LR modes survive the requested metric cutoff");
  const double b = 1 - a;
  const int p = npair_ = j.npair_;
  const i64 pn = i64(p) * n, nq = i64(n) * q;
  if (j.row_index_) row_index_ = ar.alloc_zero<int>(npair());
  w_ = ar.alloc<double>(nn + nq);
  wj_ = ar.alloc<double>(nn + nq);
  res_values_ = ar.alloc<double>(q);
  b_ = ar.alloc<double>(pn + i64(p) * q);
  pack_exchange_raw(b_);
  const int* index = row_index_;
  const char* env = std::getenv("LOUPDFT_GTO_UNPACK_MB");
  const double budget = env ? std::atof(env) * (1 << 20) : (1 << 30);
  int drop = 0;
  {
    ArenaScope scope(ar);
    // Let W^T be the full inverse Cholesky (or spectral) factor, and E,l
    // the retained LR eigenpairs. In whitened J coordinates the common
    // coefficient graph is [I; T^T], T=sqrt(b/a) W E sqrt(l).
    // Its orthogonal complement [-T; I] completes the weighted square:
    // Gram(primary)+Gram(residual) = a J0 + b J1, also for rectangular LR.
    double* t = ar.alloc<double>(nq);
    double* wx = ar.alloc<double>(nq);
    const double* er = e + i64(off) * n;
    mm(dev_, n, q, n, j.w_, er, t, 1, 0, 'T');
    parallel_for(dev_, nq, [=] __device__(i64 i) {
      const double l = ev[off + i / n];
      t[i] *= sqrt(b * l / a);
      wx[i] = er[i] * sqrt(b / l);
    });
    double* u = ar.alloc<double>(nn);
    double* v = ar.alloc<double>(i64(q) * q);
    mm(dev_, n, n, q, t, t, u, 1, 0, 'N', 'T');
    mm(dev_, q, q, n, t, t, v, 1, 0, 'T');
    add_identity_inverse(dev_, u, n);
    add_identity_inverse(dev_, v, q);
    // LR raw map for each chart. Full-kernel maps act first on already
    // whitened J; fold in W^T after packing for the two London passes.
    double* tmp = ar.alloc<double>(nn);
    mm(dev_, n, n, q, wx, t, tmp, 1, 0, 'N', 'T');
    mm(dev_, n, n, n, tmp, u, w_);
    mm(dev_, n, q, q, wx, v, w_ + nn);
    mm(dev_, n, q, q, t, v, wj_ + nn, -std::sqrt(a));
    double* residual = b_ + pn;
    mm(dev_, p, q, n, b_, w_ + nn, residual);
    mm(dev_, p, q, n, j.b_, wj_ + nn, residual, 1, 1);
    const int tile = std::min(p, std::max(1, (64 << 20) / (8 * n)));
    double* panel = ar.alloc<double>(i64(tile) * n);
    const double* s = pair_weights(dev_, ns, p, index);
    // Project on the real symmetrized AO-pair Gram. London derivatives are
    // imaginary antisymmetric, so its first field derivative vanishes (not
    // true for a nuclear displacement, handled explicitly below).
    double* eig = ar.alloc<double>(i64(q) * q);
    for (int i = 0; i < p; i += tile) {
      const int m = std::min(tile, p - i);
      mm(dev_, m, n, n, b_ + i, w_, panel, 1, 0, 'N', 'N', p);
      mm(dev_, m, n, n, j.b_ + i, u, b_ + i, std::sqrt(a), 0, 'N', 'N', p, p);
      double* dst = b_ + i;
      parallel_for(dev_, i64(m) * n, [=] __device__(i64 k) { dst[k % m + p * (k / m)] += panel[k]; });
      parallel_for(dev_, i64(m) * q, [=] __device__(i64 k) {
        panel[k] = residual[i + k % m + p * (k / m)] * s[i + k % m];
      });
      mm(dev_, q, q, m, panel, panel, eig, 1, i ? 1 : 0, 'T');
    }
    mm(dev_, n, n, n, j.w_, u, wj_, std::sqrt(a));
    double* lam = res_values_;
    dense_solver::syevd_real(dev_, eig, q, lam);
    vals.resize(q);
    dev_.download(vals.data(), lam, q * sizeof(double));
    double trace = 0, lost = 0, frob2 = 0;
    for (double& z : vals) {
      LDFT_REQUIRE(std::isfinite(z), "gto: non-finite exchange residual");
      z = std::max(z, 0.0);
      trace += z;
    }
    if (tol > 0) {
      while (drop < q && lost + vals[drop] <= tol * trace) lost += vals[drop++];
      // Do not split multiplets: keep the complete unresolved cluster.
      while (drop && drop < q && vals[drop] - vals[drop - 1] <= 1e-11 * vals.back()) --drop;
    }
    lost = 0;
    for (int i = 0; i < drop; ++i) {
      lost += vals[i];
      frob2 += vals[i] * vals[i];
    }
    stats[0] = n;
    stats[1] = q - drop;
    stats[2] = q;
    stats[3] = trace > 0 ? lost / trace : 0;
    stats[4] = trace;
    stats[5] = lost;
    stats[6] = drop ? vals[drop - 1] : 0;
    stats[7] = std::sqrt(frob2);
    // Descending eigenvalues, so the omitted factors are a single tail.
    parallel_for(dev_, i64(q) * q, [=] __device__(i64 i) {
      tmp[i] = eig[i % q + (q - 1 - i / q) * q];
    });
    for (int i = 0; i < p; i += tile) {
      const int m = std::min(tile, p - i);
      mm(dev_, m, q, q, residual + i, tmp, panel, 1, 0, 'N', 'N', p);
      parallel_for(dev_, i64(m) * q, [=] __device__(i64 k) {
        residual[i + k % m + p * (k / m)] = panel[k];
      });
    }
    // Keep only small derivative maps for the discarded modes. The full-
    // kernel discarded map acts on J's stored, already whitened factors.
    mm(dev_, n, q, q, w_ + nn, tmp, wx);
    mm(dev_, n, q, q, wj_ + nn, tmp, t);
    double* xr = w_ + nn;
    double* jr = wj_ + nn;
    parallel_for(dev_, nq, [=] __device__(i64 i) { xr[i] = wx[i]; jr[i] = t[i]; });
    if (q > drop) mm(dev_, n, q - drop, n, j.w_, t, jr);
  }
  naux_eff_ = nd_ = n + q - drop;
  pblk_ = std::clamp(int(budget / (8.0 * ns * ns)), 1, nd_);
  exchange_a_ = a;
  exchange_j_ = &j;
  // Reclaim the discarded suffix for subsequent arena scratch. Checked
  // arenas use separate allocations and keep their original physical size.
  if (!ar.checked()) ar.release(ar.mark() - i64(drop) * p * sizeof(double));
  stats[8] = double(i64(p) * nd_ * sizeof(double));
  stats[9] = double((3 * nn + 2 * nq + n + q) * sizeof(double));
}

// Pair-space derivative H of -Tr[D K[D+2Pc]]/4, applied to columns in
// orthonormal svec coordinates. The full pair x pair matrix is never formed.
namespace {
void apply_h(Device& dev, int ns, int p, int count, const int* index, const double* d, const double* dk,
             const double* in, double* out) {
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 nn = i64(ns) * ns;
  const int block = std::min(count, int(std::max<i64>(1, (16LL << 20) / nn)));
  double* a = ar.alloc<double>(nn * block);
  double* tmp = ar.alloc<double>(nn * block);
  for (int j = 0; j < count; j += block) {
    const int k = std::min(count - j, block);
    parallel_for(dev, nn * k, [=] __device__(i64 i) {
      const int m = i % ns, n = i / ns % ns;
      const int row = fit_row(index, pair_index(m, n, ns));
      a[i] = row < 0 ? 0 : in[row + p * (j + i / nn)] * (m == n ? 1 : 0.7071067811865475244);
    });
    mm(dev, ns, ns * k, ns, d, a, tmp);
    gemm_batched(dev, 'N', 'N', ns, ns, ns, -0.125, tmp, ns, nn, dk, ns, 0, 0., a, ns, nn, k);
    parallel_for(dev, nn * k, [=] __device__(i64 i) {
      const int m = i % ns, n = i / ns % ns;
      if (m < n) return;
      const int row = fit_row(index, pair_index(m, n, ns));
      if (row >= 0)
        out[row + p * (j + i / nn)] =
            (a[i] + a[n + ns * m + nn * (i / nn)]) * (m == n ? 1 : 1.4142135623730950488);
    });
  }
}
}  // namespace

void GtoDf::grad_exchange(const double* x, int ncol, const double* pc, double* ho, double* ha) {
  const int ns = nao(), n = naux_raw(), p = npair_, q = lr_rank_, r = naux_eff_ - n;
  const int drop = q - r, off = n - q;
  const i64 nn = i64(n) * n, pn = i64(p) * n, na2 = i64(ns) * ns;
  const double a = exchange_a_, b = 1 - a;
  const double* e = lr_vectors_;
  const double* v = lr_values_;
  const double* lam = res_values_;
  const double* js = exchange_j_->b_;
  const double* jw = exchange_j_->w_;
  const int* index = row_index_;
  PostScfArenaGuard guard(*this, sizeof(double) * (8 * pn + 15 * nn + 4 * na2) + (384ULL << 20));
  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  dev_.zero(ho, 3LL * ns * sizeof(double));
  dev_.zero(ha, 3LL * n * sizeof(double));
  double* d = ar.alloc<double>(na2);
  mm(dev_, ns, ns, ncol, x, x, d, 1, 0, 'N', 'T');
  double* dk = d;
  if (pc) {
    dk = ar.alloc<double>(na2);
    parallel_for(dev_, na2, [=] __device__(i64 i) { dk[i] = d[i] + 2 * pc[i]; });
  }
  const double* s = pair_weights(dev_, ns, p, index);
  double* raw = ar.alloc<double>(pn);
  pack_exchange_raw(raw);
  auto h = [&](int count, const double* in, double* out) {
    apply_h(dev_, ns, p, count, index, d, dk, in, out);
  };
  // R = a J0 + b J1 - C, C the primary Gram. Differentiate the spectral
  // function R -> R_kept by the Daleckii-Krein divided differences. For
  // retained orthonormal pair eigenvectors U and discarded *factors* F,
  // H_R = U Z^T + Z U^T - U(U^T H U)U^T,
  // Z = H U + F [(F^T H U)_ij / (lambda_j - lambda_i)].
  // This includes the null complement without dividing by small discarded
  // eigenvalues. The rank decision is discrete; the derivative is local.
  double *u = nullptr, *z = nullptr;
  if (r && drop) {
    const i64 pr = i64(p) * r;
    u = ar.alloc<double>(pr);
    z = ar.alloc<double>(pr);
    const double* kept = b_ + pn;
    parallel_for(dev_, pr, [=] __device__(i64 i) {
      u[i] = s[i % p] * kept[i] / sqrt(lam[q - 1 - i / p]);
    });
    h(r, u, z);
    ArenaScope tmp(ar);
    double* f = ar.alloc<double>(i64(p) * drop);
    double* cross = ar.alloc<double>(i64(r) * std::max(r, drop));
    mm(dev_, p, drop, n, raw, w_ + i64(n) * (n + r), f);
    mm(dev_, p, drop, n, js, wj_ + i64(n) * (n + r), f, 1, 1);
    parallel_for(dev_, i64(p) * drop, [=] __device__(i64 i) { f[i] *= s[i % p]; });
    mm(dev_, drop, r, p, f, z, cross, 1, 0, 'T');
    parallel_for(dev_, i64(drop) * r, [=] __device__(i64 i) {
      cross[i] /= lam[q - 1 - i / drop] - lam[drop - 1 - i % drop];
    });
    mm(dev_, p, r, drop, f, cross, z, 1, 1);
    // Fold half the retained-retained subtraction into each Z.
    mm(dev_, r, r, p, u, z, cross, 1, 0, 'T');
    mm(dev_, p, r, r, u, cross, z, -0.5, 1);
  }
  auto hr = [&](const double* in, double* out) {
    if (!drop) return h(n, in, out);
    if (!r) return dev_.zero(out, pn * sizeof(double));
    ArenaScope tmp(ar);
    double* t = ar.alloc<double>(i64(n) * r);
    mm(dev_, r, n, p, u, in, t, 1, 0, 'T');
    mm(dev_, p, n, r, z, t, out);
    mm(dev_, r, n, p, z, in, t, 1, 0, 'T');
    mm(dev_, p, n, r, u, t, out, 1, 1);
  };
  // Pull C back through the weighted normal equation. M = (H-H_R) Cbar
  // and N = Cbar^T M are the common linear and metric sensitivities.
  double* m = ar.alloc<double>(pn);
  double* metric = ar.alloc<double>(nn);
  double* y = ar.alloc<double>(pn);
  double* hy = ar.alloc<double>(pn);
  double* g = ar.alloc<double>(pn);
  double* l = ar.alloc<double>(nn);
  if (drop) {
    mm(dev_, p, n, n, b_, wj_, y, 1 / a, 0, 'N', 'T');
    parallel_for(dev_, pn, [=] __device__(i64 i) { y[i] *= s[i % p]; });
    h(n, y, m);
    hr(y, hy);
    parallel_for(dev_, pn, [=] __device__(i64 i) { m[i] -= hy[i]; });
    mm(dev_, n, n, p, y, m, metric, 1, 0, 'T');
  } else {
    dev_.zero(m, pn * sizeof(double));
    dev_.zero(metric, nn * sizeof(double));
  }
  mm(dev_, p, n, n, js, jw, y, 1, 0, 'N', 'T');
  parallel_for(dev_, pn, [=] __device__(i64 i) { y[i] *= s[i % p]; });
  hr(y, hy);
  mm(dev_, n, n, p, y, hy, l, 1, 0, 'T');
  parallel_for(dev_, nn, [=] __device__(i64 i) { l[i] = 2 * a * (l[i] + metric[i]); });
  parallel_for(dev_, pn, [=] __device__(i64 i) { g[i] = 2 * a * (hy[i] + m[i]); });
  grad_exchange_contract(g, l, 0, ho, ha);

  // The range fit uses f(V)=P/V, with P the retained LR spectral support.
  // The primary normal equation uses B1 P and V P. Differentiate all three
  // functions, including directions crossing the LR cutoff, in its eigenbasis.
  mm(dev_, p, n, n, raw, e, y);
  parallel_for(dev_, pn, [=] __device__(i64 i) { y[i] *= s[i % p]; });
  hr(y, hy);
  mm(dev_, p, n, n, m, e, raw);
  double* tmp = ar.alloc<double>(nn);
  double* mixed = ar.alloc<double>(nn);
  mm(dev_, n, n, n, metric, e, tmp);
  mm(dev_, n, n, n, e, tmp, metric, 1, 0, 'T');
  mm(dev_, n, n, p, y, raw, mixed, 1, 0, 'T');
  mm(dev_, n, n, p, y, hy, tmp, 1, 0, 'T');
  parallel_for(dev_, nn, [=] __device__(i64 i) {
    const int k = i % n, j = i / n;
    const bool sk = k >= off, sj = j >= off;
    const i64 it = j + i64(k) * n;
    double df = 0, dp = 0, dvp = 0;
    if (sk && sj) {
      df = -1 / (v[k] * v[j]);
      dvp = 1;
    } else if (sk != sj) {
      const int active = sk ? k : j, other = sk ? j : k;
      dp = 1 / (v[active] - v[other]);
      df = dp / v[active];
      dvp = dp * v[active];
    }
    l[i] = -b * (df * (tmp[i] + tmp[it]) + 2 * dp * (mixed[i] + mixed[it])
                 - dvp * (metric[i] + metric[it]));
  });
  mm(dev_, n, n, n, e, l, tmp);
  mm(dev_, n, n, n, tmp, e, l, 1, 0, 'N', 'T');
  parallel_for(dev_, pn, [=] __device__(i64 i) {
    const int k = i / p;
    hy[i] = k >= off ? 2 * b * (hy[i] / v[k] + raw[i]) : 0;
  });
  mm(dev_, p, n, n, hy, e, g, 1, 0, 'N', 'T');
  grad_exchange_contract(g, l, omega_, ho, ha);
}

}  // namespace ldft::gto
