#include "derived/nmr.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <map>
#include <memory>

#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "crystal/gipaw.hpp"
#include "crystal/pw_basis.hpp"
#include "numerics/blas.hpp"
#include "numerics/radial_table.hpp"
#include "numerics/simpson.hpp"
#include "numerics/special.hpp"
#include "operators/nonlocal.hpp"
#include "solvers/lobpcg.hpp"
#include "solvers/lobpcg_mixed.hpp"

namespace ldft {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kC = kSpeedOfLight;
const c64 kOne{1.0, 0.0}, kZero{0.0, 0.0}, kMinusOne{-1.0, 0.0};

int levi(int a, int b, int c) {
  if (a == b || b == c || a == c) return 0;
  return ((b - a + 3) % 3 == 1) ? 1 : -1;
}

// The GIPAW projectors of all species as radial tables on the device (the views a NonlocalProjectors reads).
struct GipawTables {
  std::vector<GipawSpecies> sets;
  std::vector<RadialTable> host;
  BetaView* d_views = nullptr;
  std::vector<std::vector<ProjectorChannel>> channels;

  GipawTables(Device& dev, const std::vector<Species>& species, const NmrOptions& opt, double qmax) {
    const double dq = 0.01;
    const int nq = static_cast<int>(std::ceil(qmax / dq)) + 8;
    channels.resize(species.size());
    for (std::size_t s = 0; s < species.size(); ++s) {
      sets.emplace_back(species[s], opt.projector, opt.rs_ratio);
      const GipawSpecies& g = sets.back();
      const Species& sp = species[s];
      for (int i = 0; i < g.norb(); ++i) {
        std::vector<double> v(nq), aux(g.npt);
#pragma omp parallel for firstprivate(aux)
        for (int iq = 0; iq < nq; ++iq) {
          const double q = iq * dq;
          for (int j = 0; j < g.npt; ++j) aux[j] = sp.r[j] * g.rp[i][j] * sph_bessel(g.l[i], q * sp.r[j]);
          v[iq] = simpson(g.npt, aux.data(), sp.rab.data());
        }
        channels[s].push_back({static_cast<int>(host.size()), g.l[i]});
        host.emplace_back(dq, std::move(v), g.l[i] % 2 == 0 ? 1 : -1);
      }
    }
    Arena& ar = dev.arena();
    std::vector<BetaView> views;
    for (const RadialTable& t : host) {
      double* d = ar.alloc<double>(t.size());
      dev.upload(d, t.values().data(), t.size() * sizeof(double));
      RadialTableView v = t.view();
      v.v = d;
      views.push_back({v, 0});
    }
    int c = 0;
    for (auto& ch : channels)
      for (auto& p : ch) views[c++].l = p.l;
    d_views = ar.alloc<BetaView>(std::max<std::size_t>(views.size(), 1));
    if (!views.empty()) dev.upload(d_views, views.data(), views.size() * sizeof(BetaView));
  }
};

// Batched complex dot products: out[v] = sum_g conj(a[v][g]) b[v][g] (vectors of length npw, strides sa, sb).
void dots(const Device& dev, i64 nvec, int npw, const c64* a, i64 sa, const c64* b, i64 sb, double* re, double* im) {
  reduce_rows(dev, nvec, npw, [=] __device__(i64 v, i64 g) {
    const c64 x = a[v * sa + g], y = b[v * sb + g];
    return x.re * y.re + x.im * y.im;
  }, re);
  if (im)
    reduce_rows(dev, nvec, npw, [=] __device__(i64 v, i64 g) {
      const c64 x = a[v * sa + g], y = b[v * sb + g];
      return x.re * y.im - x.im * y.re;
    }, im);
}

// Preconditioned CG, per vector, on Q^H (H - eps_v S) Q x = rhs with Q = 1 - P (S P)^H (P: the occupied states at
// k + q, [nkc][stride pqs] of npw, S-orthonormal; sp = S P, the same pointer without an overlap), for the
// nkc * nv vectors [nkc][nv][npw]: x stays S-orthogonal to P, the residuals in the dual space (1 - S P P^H).
// On entry r = Q^H (rhs - (H - eps S) x); x and r are updated. Stops when every residual norm is at most tol, or after max_it steps; returns the steps and
// the largest residual norm in rmax. In precision R: single precision for the corrections of an iterative
// refinement, whose residuals are recomputed in double.
template <class R>
int projected_pcg(Device& dev, Hamiltonian& hq, int nkc, int nv, int nocc, int npw, const Cplx<R>* pq,
                  const Cplx<R>* sp, i64 pqs, const double* d_shift, const double* d_prec, const double* kin, const i32* fidx, Cplx<R>* x,
                  Cplx<R>* r, Cplx<R>* z, Cplx<R>* p, Cplx<R>* ap, Cplx<R>* cbuf, double* d_a, double* d_b,
                  double tol, int max_it, double& rmax) {
  using C = Cplx<R>;
  const i64 vs = static_cast<i64>(nv) * npw, nvec = static_cast<i64>(nkc) * nv, n = nkc * vs;
  const C one{1, 0}, zero{0, 0}, mone{-1, 0};
  ArenaScope scope(dev.arena());
  const bool ovl = sp != pq;
  // v -= a (b^H v): solutions (a, b) = (P, S P), residuals (S P, P)
  auto project2 = [&](const C* a, const C* b, C* v) {
    ScopedTimer tm(dev, "NMR CG: project (GEMM)");
    wave_gemm(dev, false, 'C', 'N', nocc, nv, npw, one, b, npw, pqs, v, npw, vs, zero, cbuf, nocc,
              static_cast<i64>(nocc) * nv, nkc);
    wave_gemm(dev, false, 'N', 'N', npw, nv, nocc, mone, a, npw, pqs, cbuf, nocc, static_cast<i64>(nocc) * nv, one,
              v, npw, vs, nkc);
  };
  auto project = [&](C* v) { project2(pq, sp, v); };
  auto project_res = [&](C* v) { project2(sp, pq, v); };
  C* sbuf = ovl ? dev.arena().alloc<C>(n) : nullptr;
  auto precondition = [&](const C* in, C* out) {
    ScopedTimer tm(dev, "NMR CG: precondition");
    parallel_for(dev, n, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const int g = static_cast<int>(i % npw);
      const int j = static_cast<int>(v / nv);
      if (fidx[static_cast<i64>(j) * npw + g] < 0) {
        out[i] = C{0, 0};
        return;
      }
      const double t = kin[static_cast<i64>(j) * npw + g] * d_prec[v];
      out[i] = in[i] * static_cast<R>(1.0 / (t > 1.0 ? t : 1.0));
    });
  };
  auto apply_a = [&](const C* in, C* out) {
    hq.apply(in, out, nv);
    const C* si = in;
    if (ovl) {
      hq.apply_s(in, sbuf, nv);
      si = sbuf;
    }
    ScopedTimer tm(dev, "NMR CG: shift");
    parallel_for(dev, n, [=] __device__(i64 i) { out[i] = out[i] - si[i] * static_cast<R>(d_shift[i / npw]); });
    project_res(out);
  };
  // per-vector dot products Re <a|b> into a device array
  auto dot = [&](const C* a, const C* b, double* out) {
    ScopedTimer tm(dev, "NMR CG: dots");
    reduce_rows(dev, nvec, npw, [=] __device__(i64 v, i64 g) {
      const C xa = a[v * npw + g], xb = b[v * npw + g];
      return static_cast<double>(xa.re) * xb.re + static_cast<double>(xa.im) * xb.im;
    }, out);
  };
  // the step lengths and the conjugation coefficients stay on the device; the host reads only the residual
  // norms, once per step, for the stopping test
  double* rz = dev.arena().alloc<double>(nvec);
  double* rzn = dev.arena().alloc<double>(nvec);
  double* rr = dev.arena().alloc<double>(nvec);
  double* pap = dev.arena().alloc<double>(nvec);
  std::vector<double> rr_host(nvec);
  auto residual_max = [&] {
    dev.download(rr_host.data(), rr, nvec * sizeof(double));
    double m = 0.0;
    for (double v : rr_host) m = std::max(m, v);
    return std::sqrt(m);
  };
  (void)d_a;
  (void)d_b;
  precondition(r, z);
  project(z);
  dev.copy(p, z, n * sizeof(C));
  dot(r, z, rz);
  dot(r, r, rr);
  rmax = residual_max();
  int it = 0;
  for (; it < max_it && rmax > tol; ++it) {
    apply_a(p, ap);
    dot(p, ap, pap);
    parallel_for(dev, n, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const double al = (pap[v] > 0.0 && rr[v] > 0.0) ? rz[v] / pap[v] : 0.0;
      const R a = static_cast<R>(al);
      x[i] = x[i] + p[i] * a;
      r[i] = r[i] - ap[i] * a;
    });
    precondition(r, z);
    project(z);
    dot(r, z, rzn);
    dot(r, r, rr);
    parallel_for(dev, n, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const double be = rz[v] != 0.0 ? rzn[v] / rz[v] : 0.0;
      p[i] = z[i] + p[i] * static_cast<R>(be);
    });
    std::swap(rz, rzn);
    rmax = residual_max();
  }
  return it;
}

}  // namespace

NmrResult nmr_shielding(Device& dev, Hamiltonian& ham, WaveFft& wfft, Fft3d& fft, const double* veff,
                        const SpeciesTables& tables, const std::vector<Species>& species, const AtomList& atoms,
                        const c64* psi, int nbands, const std::vector<double>& eps, int nocc,
                        const NmrOptions& opt) {
  const PwBasis& basis = ham.basis();
  const NonlocalProjectors& nl = ham.nonlocal();
  LDFT_REQUIRE(!basis.gamma_half() && ham.nspin() == 1 && !ham.has_tau(),
               "NMR: complex wavefunctions, one spin, no meta-GGA");
  // ultrasoft data sets (Yates, Pickard and Mauri, PRB 76, 024401 (2007); restated in Speelman et al.,
  // arXiv:2504.17380): S in the eigenproblems at k + q and in the Sternheimer equations, the velocity
  // d/dk (V_nl - eps_o Q), the occupied-space part -P_occ(k+q) d/dk Q u of the first-order states (para_oo)
  // and the response to the one-centre L_R Q_R term at q = 0 (para_lq); the screened couplings D of the SCF
  const bool us = ham.has_overlap();
  LDFT_REQUIRE(nocc > 0 && nocc <= nbands, "NMR: " << nocc << " occupied bands of " << nbands);
  const Lattice& lat = basis.lattice();
  const int nk = basis.nk(), nat = atoms.natoms(), npw_k = basis.npw_pad();
  auto t_last = std::chrono::steady_clock::now();
  auto mark = [&](double& slot) {
    dev.sync();
    const auto now = std::chrono::steady_clock::now();
    slot += std::chrono::duration<double>(now - t_last).count();
    t_last = now;
  };
  const double vol = lat.volume(), q = opt.q;
  const i64 nfft = basis.nfft();
  Arena& ar = dev.arena();
  ArenaScope top(ar);

  NmrResult res;
  res.bare.assign(9 * nat, 0.0);
  res.para.assign(9 * nat, 0.0);
  res.para_oo.assign(9 * nat, 0.0);
  res.para_lq.assign(9 * nat, 0.0);
  res.dia.assign(9 * nat, 0.0);
  res.total.assign(9 * nat, 0.0);
  res.core.assign(nat, 0.0);

  const double qmax = std::sqrt(2.0 * basis.ecut()) * 1.1 + 2.0 * q;
  GipawTables gt(dev, species, opt, qmax);
  for (int a = 0; a < nat; ++a) res.core[a] = gt.sets[atoms.species()[a]].core_sigma;
  // per atom: offset and count of its GIPAW projector functions
  std::vector<int> g_off(nat), g_n(nat);
  int ngp = 0;
  for (int a = 0; a < nat; ++a) {
    g_off[a] = ngp;
    g_n[a] = gt.sets[atoms.species()[a]].nproj();
    ngp += g_n[a];
  }
  const NonlocalProjectors gk(dev, basis, gt.d_views, gt.channels, atoms, 1);
  const int nproj = nl.nproj();
  std::vector<double> dmat_host;
  double* d_lq = nullptr;  // [3][natoms][nmax][nmax]: imaginary part of q_ij <l m|L_a|l m'> (same l)
  if (us) {
    dmat_host.resize(static_cast<std::size_t>(nat) * nl.nmax() * nl.nmax());
    dev.download(dmat_host.data(), nl.d_dmat(), dmat_host.size() * sizeof(double));
    const int nm = nl.nmax();
    const std::vector<double>& qm = nl.qmat();
    std::vector<double> lq(3 * dmat_host.size(), 0.0);
    for (int a = 0; a < nat; ++a) {
      const Species& sp = species[atoms.species()[a]];
      std::vector<int> pl, pm, pstart;  // l, m + l and the first function of the beta of each projector function
      for (int b = 0; b < sp.nbeta(); ++b) {
        const int st = static_cast<int>(pl.size());
        for (int m = 0; m <= 2 * sp.betas[b].l; ++m) {
          pl.push_back(sp.betas[b].l);
          pm.push_back(m);
          pstart.push_back(st);
        }
      }
      const int np_ = static_cast<int>(pl.size());
      for (int i = 0; i < np_; ++i)
        for (int j = 0; j < np_; ++j) {
          if (pl[i] != pl[j] || pl[i] == 0) continue;
          const int l = pl[i], n = 2 * l + 1;
          const std::vector<double> L = angular_l_im(l);
          // q_{beta_i beta_j}: the overlap matrix is diagonal in m, read it at (i, (beta_j, m_i))
          const double qij = qm[(static_cast<std::size_t>(a) * nm + i) * nm + pstart[j] + pm[i]];
          for (int c = 0; c < 3; ++c)
            lq[((static_cast<std::size_t>(c) * nat + a) * nm + i) * nm + j] = qij * L[(c * n + pm[i]) * n + pm[j]];
        }
    }
    d_lq = ar.alloc<double>(lq.size());
    dev.upload(d_lq, lq.data(), lq.size() * sizeof(double));
  }
  // the KB projectors' gradients at k (all k-points)
  c64* dbk = nproj ? ar.alloc<c64>(3 * static_cast<i64>(nk) * nproj * npw_k) : nullptr;
  if (nproj) nl.gradient_table(atoms, dbk);
  const i64 tsk = static_cast<i64>(nproj) * npw_k;  // table stride per k
  const i64 psk = static_cast<i64>(nbands) * npw_k;  // psi stride per k

  // GIPAW projections of the occupied states at k: pk[ik][o][ngp]; the diamagnetic term from them
  std::vector<c64> pk_host(static_cast<std::size_t>(nk) * nocc * ngp);
  if (ngp) {
    ArenaScope s(ar);
    c64* p = ar.alloc<c64>(static_cast<i64>(nk) * nocc * ngp);
    wave_gemm(dev, false, 'C', 'N', ngp, nocc, npw_k, kOne, gk.d_table(), npw_k, gk.table_stride(), psi, npw_k, psk,
              kZero, p, ngp, static_cast<i64>(nocc) * ngp, nk);
    dev.download(pk_host.data(), p, pk_host.size() * sizeof(c64));
  }
  const std::vector<double>& wk = basis.kweight();
  for (int a = 0; a < nat; ++a) {
    const GipawSpecies& g = gt.sets[atoms.species()[a]];
    const int n = g_n[a];
    for (int ik = 0; ik < nk; ++ik)
      for (int o = 0; o < nocc; ++o) {
        const c64* p = &pk_host[(static_cast<std::size_t>(ik) * nocc + o) * ngp + g_off[a]];
        for (int x = 0; x < 3; ++x)
          for (int y = 0; y < 3; ++y) {
            double s = 0.0;
            for (int i = 0; i < n; ++i)
              for (int j = 0; j < n; ++j) {
                const double e = g.dia[x][y][i * n + j];
                if (e != 0.0) s += e * (p[i].re * p[j].re + p[i].im * p[j].im);
              }
            res.dia[9 * a + 3 * x + y] += 1e6 * wk[ik] * 2.0 * s / (2.0 * kC * kC);
          }
      }
  }

  // accumulators
  double Q[3][9] = {}, Qv[3][9] = {};   // chi's Q(s q), s = -1, 0, 1 at index s + 1
  double* jf = ar.alloc_zero<double>(9 * nfft);  // [b][a][r]
  std::vector<double> para(9 * nat, 0.0), para_oo(9 * nat, 0.0), para_lq(9 * nat, 0.0);
  const std::vector<Vec3>& cart = atoms.cart();

  const int nbq = std::min(nbands, nocc + opt.extra_bands) > nocc ? std::min(nbands, nocc + opt.extra_bands) : nocc + 1;
  const int nv = 3 * nocc;
  // per k-point of a pass: the eigensolver's blocks (~8 nbq vectors), nine first-order blocks of 3 nocc vectors and
  // five in single precision, the k+q projector tables and gradients; fixed: the current's boxes and a margin
  const double npw_est = 1.1 * npw_k + 64;
  const double per_k = 1.2 * 16.0 * npw_est * (8.5 * nbq + 35.0 * nocc + 4.0 * nproj + ngp + 8.0);
  const double fixed = 8.0 * 4 * nfft * 16.0 + 64.0 * (1 << 20);
  // the first-order states of the q = 0 pass, kept as start vectors for the shifted passes when the arena
  // still holds a pass of min(nk, 4) k-points beside them: u_k+q ~ u_k + q du/dk with du/dk_i = y_i, and y
  // at k + q ~ y at k (same plane waves, same layout)
  c64* y0 = nullptr;
  // and H_k y0, from the q = 0 pass's last double-precision residual: on the same plane waves H_k+q - H_k is the
  // kinetic difference (diagonal) and that of the nonlocal projectors, so the shifted passes' first residual
  // H_k+q y0 needs no double-precision transforms
  c64* hy0 = nullptr;
  {
    const double bytes = 16.0 * nk * nv * static_cast<double>(npw_k);
    const double psif_bytes = 8.0 * nk * nbands * static_cast<double>(npw_k);  // allocated below
    const double room = static_cast<double>(ar.capacity() - ar.used()) - fixed - psif_bytes;
    if (opt.mixed && room - 2.0 * bytes > per_k * std::min(nk, 4)) {  // (captured in the refinement rounds)
      y0 = ar.alloc<c64>(static_cast<i64>(nk) * nv * npw_k);
      hy0 = ar.alloc<c64>(static_cast<i64>(nk) * nv * npw_k);
    } else if (room - bytes > per_k * std::min(nk, 4)) {
      y0 = ar.alloc<c64>(static_cast<i64>(nk) * nv * npw_k);
    }
  }
  // the ground-state wavefunctions in single precision, for the current's transforms
  c32* psif = ar.alloc<c32>(static_cast<i64>(nk) * nbands * npw_k);
  parallel_for(dev, static_cast<i64>(nk) * nbands * npw_k, [=] __device__(i64 i) {
    psif[i] = c32{static_cast<float>(psi[i].re), static_cast<float>(psi[i].im)};
  });
  int kchunk = opt.k_chunk > 0 ? std::min(opt.k_chunk, nk) : nk;
  if (opt.k_chunk <= 0) {
    const double avail = static_cast<double>(ar.capacity() - ar.used()) - fixed;
    kchunk = std::max(1, std::min(nk, static_cast<int>(avail / per_k)));
  }
  res.warm_start = y0 != nullptr;
  res.k_chunk = kchunk;

  // time reversal: every k has its -k (modulo the reciprocal lattice) with the same weight
  // (several GPUs: on all k-points of the calculation)
  bool tr = opt.time_reversal;
  const std::vector<Vec3>& kf_all = opt.comm ? *opt.kfrac_all : basis.kfrac();
  const std::vector<double>& wk_all = opt.comm ? *opt.kweight_all : wk;
  const int nk_all = static_cast<int>(kf_all.size());
  for (int a = 0; a < nk_all && tr; ++a) {
    bool found = false;
    for (int b = 0; b < nk_all && !found; ++b) {
      bool same = std::abs(wk_all[a] - wk_all[b]) <= 1e-12 * std::max(1.0, std::abs(wk_all[a]));
      for (int c = 0; c < 3 && same; ++c) {
        const double d = kf_all[a][c] + kf_all[b][c];
        same = std::abs(d - std::round(d)) < 1e-8;
      }
      found = same;
    }
    tr = found;
  }
  res.time_reversal = tr;
  const double trw = tr ? 2.0 : 1.0;  // the +q passes stand for both signs

  struct Shift { int i, s; };
  // the occupied states at k + q e_i of the +q pass, for the start of the -q pass that follows it (without the
  // time-reversal shortcut): u(k - q) = u(k + q) - 2 q du/dk + O(q^3) in the gauge of the start vectors
  // (with an overlap also S U, at ukq + nk nocc npw: the overlap matrix is (S U)^H x_+)
  c64* ukq = nullptr;
  if (y0 && !tr) {
    const double bytes = (us ? 32.0 : 16.0) * nk * nocc * static_cast<double>(npw_k);
    if (static_cast<double>(ar.capacity() - ar.used()) - fixed - bytes > per_k * kchunk)
      ukq = ar.alloc<c64>((us ? 2 : 1) * static_cast<i64>(nk) * nocc * npw_k);
  }
  const i64 ukq_s = static_cast<i64>(nk) * nocc * npw_k;  // offset of S U
  const Shift shifts[7] = {{0, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {2, 1}, {2, -1}};
  for (const Shift sh : shifts) {
    if (tr && sh.s < 0) continue;
    Vec3 qc{{0.0, 0.0, 0.0}};
    qc[sh.i] = sh.s * q;
    // q in fractional coordinates of the reciprocal lattice: q_frac = q_cart A^T / 2 pi
    Vec3 qf;
    for (int j = 0; j < 3; ++j)
      qf[j] = (qc[0] * lat.a().m[j][0] + qc[1] * lat.a().m[j][1] + qc[2] * lat.a().m[j][2]) / (2.0 * kPi);
    for (int k0 = 0; k0 < nk; k0 += kchunk) {
      const int nkc = std::min(kchunk, nk - k0);
      ArenaScope pass(ar);
      mark(res.t_current);
      std::vector<Vec3> kq(nkc);
      std::vector<double> wq(nkc);
      for (int j = 0; j < nkc; ++j) {
        for (int c = 0; c < 3; ++c) kq[j][c] = basis.kfrac()[k0 + j][c] + qf[c];
        wq[j] = wk[k0 + j];
      }
      // the plane waves of k at k + q: smooth in q (a sphere about k + q would trade plane waves at its edge,
      // steps that the second difference of chi divides by q^2). wq holds the true weights.
      PwBasis bq(basis, PwBasis::Shifted{k0, kq});
      bq.upload(dev);
      const int npw_q = bq.npw_pad();
      LDFT_REQUIRE(npw_q == npw_k, "NMR: the shifted basis keeps the padded length of k");
      // positions of the k-spheres' plane waves in the k+q spheres (-1: missing)
      std::vector<i32> map(static_cast<std::size_t>(nkc) * npw_k, -1);
      for (int j = 0; j < nkc; ++j) {
        const GSphere& sq = bq.sphere(j);
        const GSphere& sk = basis.sphere(k0 + j);
        if (sq.miller == sk.miller) {
          for (int g = 0; g < sk.n(); ++g) map[static_cast<std::size_t>(j) * npw_k + g] = g;
          continue;
        }
        std::map<std::array<i32, 3>, i32> pos;
        for (int g = 0; g < sq.n(); ++g) pos[{sq.miller[3 * g], sq.miller[3 * g + 1], sq.miller[3 * g + 2]}] = g;
        for (int g = 0; g < sk.n(); ++g) {
          const auto it = pos.find({sk.miller[3 * g], sk.miller[3 * g + 1], sk.miller[3 * g + 2]});
          if (it != pos.end()) map[static_cast<std::size_t>(j) * npw_k + g] = it->second;
        }
      }
      i32* d_map = ar.alloc<i32>(map.size());
      dev.upload(d_map, map.data(), map.size() * sizeof(i32));
      WaveFft wq_fft(dev, bq, fft, wfft.batch(), wfft.buffer());
      NonlocalProjectors nlq(dev, bq, tables, species, atoms, true);
      if (us) {
        nlq.set_dmat(dmat_host);
        nlq.set_qmat(nl.qmat());  // before the eigensolver is built
      }
      NonlocalProjectors gq(dev, bq, gt.d_views, gt.channels, atoms, 1);
      // the chunk's projectors at k on its own plane waves (the H_k y0 residual)
      std::unique_ptr<PwBasis> bk;
      std::unique_ptr<NonlocalProjectors> nlk;
      if (hy0 && sh.s != 0) {
        std::vector<Vec3> kk(basis.kfrac().begin() + k0, basis.kfrac().begin() + k0 + nkc);
        bk = std::make_unique<PwBasis>(basis, PwBasis::Shifted{k0, kk});
        bk->upload(dev);
        nlk = std::make_unique<NonlocalProjectors>(dev, *bk, tables, species, atoms);
        if (us) nlk->set_dmat(dmat_host);  // the SCF's screened D, as at k + q
      }
      Hamiltonian hq(dev, wq_fft, nlq, 1);
      hq.set_potential(veff);
      c64* dbq = nproj ? ar.alloc<c64>(3 * static_cast<i64>(nkc) * nproj * npw_q) : nullptr;
      if (nproj) nlq.gradient_table(atoms, dbq);
      const i64 tsq = static_cast<i64>(nproj) * npw_q;
      const c64* psi_c = psi + static_cast<i64>(k0) * psk;                  // the chunk's states at k
      const double* kpg_k = basis.d_kpg() + static_cast<i64>(k0) * npw_k * 3;
      const double* kpg_q = bq.d_kpg();
      const i32* fidx_q = bq.d_fft_index();

      mark(res.t_other);
      // ---- occupied states at k + q: an eigensolve from those at k ----
      WaveBlocks blocks(dev, static_cast<i64>(nkc) * nbq * npw_q);
      // double-precision vectors, single-precision search directions (opt.mixed)
      std::unique_ptr<EigensolverT<double>> solver_p;
      if (opt.mixed) solver_p = std::make_unique<LobpcgMixed>(dev, hq, nbq, blocks);
      else solver_p = std::make_unique<Lobpcg<double>>(dev, hq, nbq, blocks);
      EigensolverT<double>& solver = *solver_p;
      {
        c64* x = solver.psi();
        const int nbk = nbands;
        parallel_for(dev, static_cast<i64>(nkc) * nbq * npw_q, [=] __device__(i64 i) { x[i] = c64{0.0, 0.0}; });
        parallel_for(dev, static_cast<i64>(nkc) * nbq * npw_k, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw_k);
          const int b = static_cast<int>((i / npw_k) % nbq);
          const int j = static_cast<int>(i / (static_cast<i64>(npw_k) * nbq));
          const i32 to = d_map[static_cast<i64>(j) * npw_k + g];
          if (to >= 0 && b < nbk) x[(static_cast<i64>(j) * nbq + b) * npw_q + to] = psi_c[(static_cast<i64>(j) * nbk + b) * npw_k + g];
        });
        if (y0 && sh.s != 0) {
          // first order in q: the occupied ones moved along du/dk_i (npw_q == npw_k, identical layout)
          const c64* yk = y0 + static_cast<i64>(k0) * nv * npw_k;
          const double dq = sh.s * q;
          const int ii = sh.i;
          parallel_for(dev, static_cast<i64>(nkc) * nocc * npw_k, [=] __device__(i64 t) {
            const int g = static_cast<int>(t % npw_k);
            const int b = static_cast<int>((t / npw_k) % nocc);
            const int j = static_cast<int>(t / (static_cast<i64>(npw_k) * nocc));
            const i64 at = (static_cast<i64>(j) * nbq + b) * npw_q + g;
            x[at] = x[at] + yk[(static_cast<i64>(j) * nv + static_cast<i64>(ii) * nocc + b) * npw_k + g] * dq;
          });
          if (ukq && sh.s < 0) {
            // x_+ = u_k + q y_i (the +q pass's start); W = the unitary nearest to M = U^H x_+ (one Newton-Schulz
            // step, M is unitary up to O(q^2)); x = U W - 2 q y_i
            ArenaScope sc(ar);
            const bool ovl = us;
            const i64 no2 = static_cast<i64>(nocc) * nocc;
            const i64 us = static_cast<i64>(nocc) * npw_k;
            c64* xp = ar.alloc<c64>(static_cast<i64>(nkc) * us);
            c64* M = ar.alloc<c64>(nkc * no2);
            c64* A = ar.alloc<c64>(nkc * no2);
            c64* W = ar.alloc<c64>(nkc * no2);
            const c64* U = ukq + static_cast<i64>(k0) * us;
            const double tq = 2.0 * q;
            parallel_for(dev, static_cast<i64>(nkc) * us, [=] __device__(i64 t) {
              const int g = static_cast<int>(t % npw_k);
              const int b = static_cast<int>((t / npw_k) % nocc);
              const int j = static_cast<int>(t / us);
              xp[t] = x[(static_cast<i64>(j) * nbq + b) * npw_q + g] +
                      yk[(static_cast<i64>(j) * nv + static_cast<i64>(ii) * nocc + b) * npw_k + g] * tq;
            });
            const c64* SU = ovl ? U + ukq_s : U;
            wave_gemm(dev, false, 'C', 'N', nocc, nocc, npw_k, kOne, SU, npw_k, us, xp, npw_k, us, kZero, M, nocc, no2, nkc);
            wave_gemm(dev, false, 'C', 'N', nocc, nocc, nocc, kOne, M, nocc, no2, M, nocc, no2, kZero, A, nocc, no2, nkc);
            dev.copy(W, M, nkc * no2 * sizeof(c64));
            const c64 m15{1.5, 0.0}, m05{-0.5, 0.0};
            wave_gemm(dev, false, 'N', 'N', nocc, nocc, nocc, m05, M, nocc, no2, A, nocc, no2, m15, W, nocc, no2, nkc);
            // x_occ = U W - 2 q y_i
            wave_gemm(dev, false, 'N', 'N', npw_k, nocc, nocc, kOne, U, npw_k, us, W, nocc, no2, kZero, xp, npw_k, us, nkc);
            parallel_for(dev, static_cast<i64>(nkc) * us, [=] __device__(i64 t) {
              const int g = static_cast<int>(t % npw_k);
              const int b = static_cast<int>((t / npw_k) % nocc);
              const int j = static_cast<int>(t / us);
              x[(static_cast<i64>(j) * nbq + b) * npw_q + g] =
                  xp[t] - yk[(static_cast<i64>(j) * nv + static_cast<i64>(ii) * nocc + b) * npw_k + g] * tq;
            });
          }
        }
        // q = 0: the states of k are those of the converged ground state already
        if (sh.s != 0) {
          // only the occupied bands must converge; with the weights the empty ones cost no H applications
          std::vector<double> wts(static_cast<std::size_t>(nkc) * nbq, 0.0);
          for (int j = 0; j < nkc; ++j)
            for (int b = 0; b < nocc; ++b) wts[static_cast<std::size_t>(j) * nbq + b] = 1.0;
          EigenOptions eo;
          eo.tol = opt.eig_tol;
          eo.max_iter = opt.eig_max_iter;
          eo.weights = &wts;
          eo.shrink = true;
          const EigenResult er = solver.solve(eo);
          res.eig_residual = std::max(res.eig_residual, er.max_residual);
          res.eig_iterations = std::max(res.eig_iterations, er.iterations);
        }
      }
      const c64* pq = solver.psi();  // [nkc][nbq][npw_q], the first nocc occupied
      const c64* spq = pq;            // S pq
      if (us) {
        c64* t = ar.alloc<c64>(static_cast<i64>(nkc) * nbq * npw_q);
        hq.apply_s(pq, t, nbq);
        spq = t;
      }
      if (ukq && sh.s > 0) {
        c64* dst = ukq + static_cast<i64>(k0) * nocc * npw_k;
        c64* dsts = us ? dst + ukq_s : nullptr;
        const c64* sp = spq;
        const int nbq_ = nbq;
        parallel_for(dev, static_cast<i64>(nkc) * nocc * npw_k, [=] __device__(i64 t) {
          const int g = static_cast<int>(t % npw_k);
          const int b = static_cast<int>((t / npw_k) % nocc);
          const int j = static_cast<int>(t / (static_cast<i64>(npw_k) * nocc));
          const i64 from = (static_cast<i64>(j) * nbq_ + b) * npw_k + g;
          dst[t] = pq[from];
          if (dsts) dsts[t] = sp[from];
        });
      }
      const i64 pqs = static_cast<i64>(nbq) * npw_q;

      mark(res.t_eig);
      // ---- right-hand sides v_d u_o: b[j][d nocc + o][g], local part kept apart ----
      const i64 vs = static_cast<i64>(nv) * npw_q;  // stride per k of the first-order blocks
      c64* bloc = ar.alloc_zero<c64>(nkc * vs);
      c64* bnl = ar.alloc_zero<c64>(nkc * vs);
      c64* utl = ar.alloc_zero<c64>(static_cast<i64>(nkc) * nocc * npw_q);  // u_k on the k+q sphere
      {
        const int nbk = nbands;
        parallel_for(dev, static_cast<i64>(nkc) * nocc * npw_k, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw_k);
          const int o = static_cast<int>((i / npw_k) % nocc);
          const int j = static_cast<int>(i / (static_cast<i64>(npw_k) * nocc));
          const i32 to = d_map[static_cast<i64>(j) * npw_k + g];
          if (to < 0) return;
          const c64 u = psi_c[(static_cast<i64>(j) * nbk + o) * npw_k + g];
          const double* kp = kpg_k + (static_cast<i64>(j) * npw_k + g) * 3;
          utl[(static_cast<i64>(j) * nocc + o) * npw_q + to] = u;
          for (int d = 0; d < 3; ++d) bloc[static_cast<i64>(j) * nv * npw_q + (static_cast<i64>(d) * nocc + o) * npw_q + to] = u * kp[d];
        });
      }
      const i64 ps = static_cast<i64>(nocc) * nproj;
      c64 *P = nullptr, *QP = nullptr;
      double* d_eo = ar.alloc<double>(static_cast<i64>(nkc) * nocc);
      {
        std::vector<double> eo(static_cast<std::size_t>(nkc) * nocc);
        for (int j = 0; j < nkc; ++j)
          for (int o = 0; o < nocc; ++o) eo[static_cast<std::size_t>(j) * nocc + o] = eps[(static_cast<i64>(k0) + j) * nbands + o];
        dev.upload(d_eo, eo.data(), eo.size() * sizeof(double));
      }
      if (nproj) {
        // P = B_k^H u, dP_d = dB_k,d^H u, times exp(i q.r_a); then b_nl,d = dB_q,d D P + B_q D dP_d
        // (ultrasoft: D - eps_o q)
        P = ar.alloc<c64>(4 * nkc * ps);  // [4][nkc][nocc][nproj]: P, dP_x, dP_y, dP_z
        c64* DP = ar.alloc<c64>(4 * nkc * ps);
        wave_gemm(dev, false, 'C', 'N', nproj, nocc, npw_k, kOne, nl.d_table() + static_cast<i64>(k0) * tsk, npw_k, tsk,
                  psi_c, npw_k, psk, kZero, P, nproj, ps, nkc);
        for (int d = 0; d < 3; ++d)
          wave_gemm(dev, false, 'C', 'N', nproj, nocc, npw_k, kOne,
                    dbk + (static_cast<i64>(d) * nk + k0) * tsk, npw_k, tsk, psi_c, npw_k, psk, kZero,
                    P + (d + 1) * nkc * ps, nproj, ps, nkc);
        const i32* patom = nl.d_proj_atom_list();
        const double* dc = atoms.d_cart();
        const double qx = qc[0], qy = qc[1], qz = qc[2];
        parallel_for(dev, 4 * nkc * ps, [=] __device__(i64 i) {
          const int a = patom[i % nproj];
          double sn, cs;
          sincos(qx * dc[3 * a] + qy * dc[3 * a + 1] + qz * dc[3 * a + 2], &sn, &cs);
          P[i] = P[i] * c64{cs, sn};
        });
        nlq.apply_d(P, DP, 4 * static_cast<i64>(nkc) * nocc, nocc);
        if (us) {
          QP = ar.alloc<c64>(4 * nkc * ps);
          nlq.apply_q(P, QP, 4 * static_cast<i64>(nkc) * nocc, nocc);
          const int no_ = nocc, nkc_ = nkc, npj = nproj;
          const double* eo = d_eo;
          parallel_for(dev, 4 * nkc * ps, [=] __device__(i64 i) {
            const i64 w = i / npj;
            const int o = static_cast<int>(w % no_), j = static_cast<int>((w / no_) % nkc_);
            DP[i] = DP[i] - QP[i] * eo[static_cast<i64>(j) * no_ + o];
          });
        }
        for (int d = 0; d < 3; ++d) {
          c64* out = bnl + static_cast<i64>(d) * nocc * npw_q;
          wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, dbq + static_cast<i64>(d) * nkc * tsq, npw_q, tsq,
                    DP, nproj, ps, kZero, out, npw_q, vs, nkc);
          wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, nlq.d_table(), npw_q, tsq,
                    DP + (d + 1) * nkc * ps, nproj, ps, kOne, out, npw_q, vs, nkc);
        }
      }

      mark(res.t_other);
      // ---- Sternheimer: (H - eps_o) y = -Q (bloc + bnl), y in Q-space ----
      c64* y = ar.alloc_zero<c64>(nkc * vs);
      c64* r = ar.alloc<c64>(nkc * vs);
      c64* z = ar.alloc<c64>(nkc * vs);
      c64* p = ar.alloc<c64>(nkc * vs);
      c64* ap = ar.alloc<c64>(nkc * vs);
      c64* cbuf = ar.alloc<c64>(static_cast<i64>(nkc) * nocc * nv);
      const i64 nvec = static_cast<i64>(nkc) * nv;
      double* d_shift = ar.alloc<double>(nvec);
      double* d_prec = ar.alloc<double>(nvec);  // 1 / eprec
      double* d_a = ar.alloc<double>(nvec);
      double* d_b = ar.alloc<double>(nvec);
      {
        std::vector<double> sh_host(nvec);
        for (int j = 0; j < nkc; ++j)
          for (int d = 0; d < 3; ++d)
            for (int o = 0; o < nocc; ++o) sh_host[static_cast<i64>(j) * nv + d * nocc + o] = eps[(static_cast<i64>(k0) + j) * nbands + o];
        dev.upload(d_shift, sh_host.data(), nvec * sizeof(double));
        // eprec = 1.35 <u_o|T|u_o> (Teter-like preconditioner 1 / max(1, T_g / eprec))
        const double* kin = bq.d_kin();
        double* ek = ar.alloc<double>(static_cast<i64>(nkc) * nocc);
        reduce_rows(dev, static_cast<i64>(nkc) * nocc, npw_q, [=] __device__(i64 v, i64 g) {
          const int j = static_cast<int>(v / nocc);
          const c64 x = pq[(static_cast<i64>(j) * nbq + v % nocc) * npw_q + g];
          return kin[static_cast<i64>(j) * npw_q + g] * (x.re * x.re + x.im * x.im);
        }, ek);
        parallel_for(dev, nvec, [=] __device__(i64 v) {
          const int j = static_cast<int>(v / nv);
          d_prec[v] = 1.0 / (1.35 * ek[static_cast<i64>(j) * nocc + (v % nv) % nocc]);
        });
      }
      auto project2 = [&](const c64* a, const c64* b, c64* x) {  // x -= a (b^H x) over the occupied states at k+q
        wave_gemm(dev, false, 'C', 'N', nocc, nv, npw_q, kOne, b, npw_q, pqs, x, npw_q, vs, kZero, cbuf, nocc,
                  static_cast<i64>(nocc) * nv, nkc);
        wave_gemm(dev, false, 'N', 'N', npw_q, nv, nocc, kMinusOne, a, npw_q, pqs, cbuf, nocc,
                  static_cast<i64>(nocc) * nv, kOne, x, npw_q, vs, nkc);
      };
      auto project = [&](c64* x) { project2(pq, spq, x); };      // solutions: S-orthogonal to the occupied
      auto project_res = [&](c64* x) { project2(spq, pq, x); };  // residuals
      const double* kin_q = bq.d_kin();
      // y = Q y_k of the q = 0 pass when it is kept (else 0); then rounds of: the residual
      // r = -Q b - Q (H - eps) y in double precision, a correction from PCG in single precision to a
      // 1e-6 reduction (iterative refinement; opt.mixed: one round for a shifted pass from H_k y0), else PCG in
      // double to cg_tol.
      const bool warm = y0 && sh.s != 0;
      if (warm) {
        dev.copy(y, y0 + static_cast<i64>(k0) * nv * npw_k, nkc * vs * sizeof(c64));
        project(y);
      }
      c32 *pqf = nullptr, *spqf = nullptr, *rf = nullptr, *zf = nullptr, *pf = nullptr, *apf = nullptr, *ef = nullptr,
          *cbf = nullptr;
      if (opt.mixed) {
        pqf = ar.alloc<c32>(static_cast<i64>(nkc) * pqs);
        spqf = pqf;
        if (us) {
          c32* t = ar.alloc<c32>(static_cast<i64>(nkc) * pqs);
          const c64* sq = spq;
          parallel_for(dev, static_cast<i64>(nkc) * pqs, [=] __device__(i64 i) {
            t[i] = c32{static_cast<float>(sq[i].re), static_cast<float>(sq[i].im)};
          });
          spqf = t;
        }
        rf = ar.alloc<c32>(nkc * vs);
        zf = ar.alloc<c32>(nkc * vs);
        pf = ar.alloc<c32>(nkc * vs);
        apf = ar.alloc<c32>(nkc * vs);
        ef = ar.alloc<c32>(nkc * vs);
        cbf = ar.alloc<c32>(static_cast<i64>(nkc) * nocc * nv);
        parallel_for(dev, static_cast<i64>(nkc) * pqs, [=] __device__(i64 i) {
          pqf[i] = c32{static_cast<float>(pq[i].re), static_cast<float>(pq[i].im)};
        });
      }
      int it = 0;
      double rmax = 0.0;
      for (int round = 0;; ++round) {
        const bool have_y = warm || round > 0;
        if (have_y && warm && round == 0 && hy0) {
          // Q (H_k+q - eps) Q y0 = Q (H_k+q - eps) y0 up to the k+q states' residual times their overlap with
          // y0 (O(q)); H_k+q y0 = H_k y0 + (T_k+q - T_k) y0 + (V_nl,k+q - V_nl,k) y0; with an overlap the
          // eps S_k+q y0 part from the k+q projections (no transforms either)
          ScopedTimer tm(dev, "NMR CG: residual from H_k y0");
          const c64* y0c = y0 + static_cast<i64>(k0) * nv * npw_k;
          const c64* hy0c = hy0 + static_cast<i64>(k0) * nv * npw_k;
          const double* kin_k = basis.d_kin() + static_cast<i64>(k0) * npw_k;
          const double* kq_ = kin_q;
          const double* shf = d_shift;
          const int npq = npw_q, nvv = nv;
          parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
            const i64 v = i / npq;
            const int g = static_cast<int>(i % npq);
            const int j = static_cast<int>(v / nvv);
            const double dt = kq_[static_cast<i64>(j) * npq + g] - kin_k[static_cast<i64>(j) * npq + g];
            ap[i] = hy0c[i] + y0c[i] * (us ? dt : dt - shf[v]);
            z[i] = y0c[i] * -1.0;
          });
          hq.add_projectors(nlq, y0c, ap, nv);
          hq.add_projectors(*nlk, z, ap, nv);
          if (us) {
            hq.apply_s(y0c, z, nv);
            const c64* sy = z;
            parallel_for(dev, nkc * vs, [=] __device__(i64 i) { ap[i] = ap[i] - sy[i] * shf[i / npq]; });
            project_res(ap);
          } else {
            project(ap);
          }
        } else if (have_y) {
          ScopedTimer tm(dev, "NMR CG: double residual");
          hq.apply(y, ap, nv);
          if (hy0 && sh.s == 0) dev.copy(hy0 + static_cast<i64>(k0) * nv * npw_k, ap, nkc * vs * sizeof(c64));
          const double* shf = d_shift;
          const c64* yy = y;
          if (us) {
            hq.apply_s(y, z, nv);
            yy = z;
          }
          const int npq = npw_q;
          parallel_for(dev, nkc * vs, [=] __device__(i64 i) { ap[i] = ap[i] - yy[i] * shf[i / npq]; });
          project_res(ap);
        }
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          r[i] = (bloc[i] + bnl[i]) * -1.0 - (have_y ? ap[i] : c64{0.0, 0.0});
        });
        project_res(r);
        if (!opt.mixed) {
          it += projected_pcg<double>(dev, hq, nkc, nv, nocc, npw_q, pq, spq, pqs, d_shift, d_prec, kin_q, fidx_q, y, r,
                                      z, p, ap, cbuf, d_a, d_b, opt.cg_tol, opt.cg_max_iter, rmax);
          break;
        }
        dots(dev, nvec, npw_q, r, npw_q, r, npw_q, d_a, nullptr);
        {
          std::vector<double> rr(nvec);
          dev.download(rr.data(), d_a, nvec * sizeof(double));
          rmax = 0.0;
          for (double v : rr) rmax = std::max(rmax, std::sqrt(v));
        }
        if (rmax <= opt.cg_tol || it >= opt.cg_max_iter) break;
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          rf[i] = c32{static_cast<float>(r[i].re), static_cast<float>(r[i].im)};
          ef[i] = c32{0.0f, 0.0f};
        });
        double rin = 0.0;
        it += projected_pcg<float>(dev, hq, nkc, nv, nocc, npw_q, pqf, spqf, pqs, d_shift, d_prec, kin_q, fidx_q, ef, rf,
                                   zf, pf, apf, cbf, d_a, d_b, std::max(0.5 * opt.cg_tol, 1e-6 * rmax),
                                   std::min(80, opt.cg_max_iter - it), rin);
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          y[i] = y[i] + c64{static_cast<double>(ef[i].re), static_cast<double>(ef[i].im)};
        });
        project(y);
        ++res.cg_rounds;
        // the single-precision recurrence residual rin stands for the true one when the correction was small:
        // its rounding, ~1e-6 |A e| ~ 1e-6 rmax, is then below the tolerance (the shifted passes from the
        // q = 0 response); else one more double-precision residual decides
        if (rin <= 0.5 * opt.cg_tol && 1e-6 * rmax <= 0.25 * opt.cg_tol && !(hy0 && sh.s == 0)) {
          rmax = rin + 1e-6 * rmax;
          break;
        }
      }
      res.cg_iterations = std::max(res.cg_iterations, it);
      if (y0 && sh.s == 0) dev.copy(y0 + static_cast<i64>(k0) * nv * npw_k, y, nkc * vs * sizeof(c64));
      res.cg_residual = std::max(res.cg_residual, rmax);

      mark(res.t_cg);
      // ---- f-sum rule and susceptibility: per k, M[c][d] = sum_o Re <left_c u_o | y_d,o> ----
      // left = the local velocity (k + G) u (pGv), or v_{k,k+q}^dagger u = (k + q + G) u + the nonlocal part (vGv)
      c64* vleft = ar.alloc<c64>(nkc * vs);
      {
        const i64 us = static_cast<i64>(nocc) * npw_q;
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw_q);
          const i64 v = i / npw_q;
          const int j = static_cast<int>(v / nv);
          const int d = static_cast<int>((v % nv) / nocc), o = static_cast<int>((v % nv) % nocc);
          const double kq = fidx_q[static_cast<i64>(j) * npw_q + g] >= 0 ? kpg_q[(static_cast<i64>(j) * npw_q + g) * 3 + d] : 0.0;
          vleft[i] = bnl[i] + utl[j * us + static_cast<i64>(o) * npw_q + g] * kq;
        });
      }
      std::vector<double> mloc(static_cast<std::size_t>(nkc) * 9), mv(static_cast<std::size_t>(nkc) * 9);
      {
        double* dd = ar.alloc<double>(static_cast<i64>(nkc) * nocc);
        std::vector<double> h(static_cast<std::size_t>(nkc) * nocc);
        for (int c = 0; c < 3; ++c)
          for (int d = 0; d < 3; ++d)
            for (int which = 0; which < 2; ++which) {
              const c64* left = (which == 0 ? bloc : vleft) + static_cast<i64>(c) * nocc * npw_q;
              const c64* right = y + static_cast<i64>(d) * nocc * npw_q;
              // vectors (j, o): left[j][c nocc + o], right[j][d nocc + o]
              reduce_rows(dev, static_cast<i64>(nkc) * nocc, npw_q, [=] __device__(i64 v, i64 g) {
                const i64 off = (v / nocc) * vs + (v % nocc) * npw_q + g;
                const c64 a = left[off], b = right[off];
                return a.re * b.re + a.im * b.im;
              }, dd);
              dev.download(h.data(), dd, h.size() * sizeof(double));
              for (int j = 0; j < nkc; ++j) {
                double s = 0.0;
                for (int o = 0; o < nocc; ++o) s += h[static_cast<std::size_t>(j) * nocc + o];
                (which == 0 ? mloc : mv)[static_cast<std::size_t>(j) * 9 + 3 * c + d] = s;
              }
            }
      }
      for (int j = 0; j < nkc; ++j) {
        const double w = wq[j];
        const double* ml = &mloc[static_cast<std::size_t>(j) * 9];
        const double* mvv = &mv[static_cast<std::size_t>(j) * 9];
        if (sh.s == 0)
          for (int x = 0; x < 9; ++x) res.fsum[x] += w * 4.0 * ml[x];
        for (int ii = 0; ii < 3; ++ii) {
          if (sh.s != 0 && ii != sh.i) continue;
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
              double acc = 0.0, accv = 0.0;
              for (int c = 0; c < 3; ++c)
                for (int d = 0; d < 3; ++d) {
                  const int f = levi(a, ii, c) * levi(b, ii, d);
                  if (!f) continue;
                  acc += f * ml[3 * c + d];
                  accv += f * mvv[3 * c + d];
                }
              Q[sh.s + 1][3 * a + b] -= w * acc / (kC * kC * vol);
              Qv[sh.s + 1][3 * a + b] -= w * accv / (kC * kC * vol);
            }
        }
      }
      // the bare current of first-order states x[j][f nocc + o] for the fields b of fl (f = 0, 1, 2), each with
      // pref_f: j_a += pref_f Re[c <u|J^p_a|x_f>] / Omega, c = -i (the q-differences) or 1 (q = 0)
      auto add_current = [&](const c64* xs, const int* fb, const double* pref_f, int nf, bool minus_i) {
        const int batch = std::max(1, std::min({wfft.batch(), nocc, 8}));
        ArenaScope sc(ar);
        c32* ubox = ar.alloc<c32>(4 * batch * nfft);   // u, (k+G)_a u
        c32* xbox = ar.alloc<c32>(4 * batch * nfft);   // X, (k+q+G)_a X
        c32* yf = ar.alloc<c32>(nkc * vs);
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          yf[i] = c32{static_cast<float>(xs[i].re), static_cast<float>(xs[i].im)};
        });
        const c32* box = wfft.box<float>();
        for (int j = 0; j < nkc; ++j) {
          for (int o0 = 0; o0 < nocc; o0 += batch) {
            const int nb = std::min(batch, nocc - o0);
            const i64 wk0 = static_cast<i64>(k0 + j) * nbands + o0;
            wfft.to_real(psif, wk0, nb, nbands);
            dev.copy(ubox, box, nb * nfft * sizeof(c32));
            for (int a = 0; a < 3; ++a) {
              wfft.to_real_grad(psif, wk0, nb, nbands, a);
              dev.copy(ubox + (a + 1) * batch * nfft, box, nb * nfft * sizeof(c32));
            }
            for (int f = 0; f < nf; ++f) {
              const int b = fb[2 * f], d = fb[2 * f + 1];
              const double pref = pref_f[f] * wq[j] / vol;
              const i64 wq0 = static_cast<i64>(j) * nv + static_cast<i64>(d) * nocc + o0;
              wq_fft.to_real(yf, wq0, nb, nv);
              dev.copy(xbox, box, nb * nfft * sizeof(c32));
              for (int a = 0; a < 3; ++a) {
                wq_fft.to_real_grad(yf, wq0, nb, nv, a);
                dev.copy(xbox + (a + 1) * batch * nfft, box, nb * nfft * sizeof(c32));
              }
              double* jb = jf + static_cast<i64>(b) * 3 * nfft;
              const i64 bs = static_cast<i64>(batch) * nfft;
              const bool mi = minus_i;
              parallel_for(dev, nfft, [=] __device__(i64 rr) {
                double acc[3] = {0.0, 0.0, 0.0};
                for (int t = 0; t < nb; ++t) {
                  const c32 u = ubox[t * nfft + rr], x = xbox[t * nfft + rr];
                  for (int a = 0; a < 3; ++a) {
                    const c32 pu = ubox[(a + 1) * bs + t * nfft + rr], px = xbox[(a + 1) * bs + t * nfft + rr];
                    // <u|J^p_a|X> = -(1/2) [conj(pu) x + conj(u) px];  Re[-i z] = Im z
                    const double v = mi ? (double(pu.re) * x.im - double(pu.im) * x.re) +
                                              (double(u.re) * px.im - double(u.im) * px.re)
                                        : (double(pu.re) * x.re + double(pu.im) * x.im) +
                                              (double(u.re) * px.re + double(u.im) * px.im);
                    acc[a] += -0.5 * v;
                  }
                }
                for (int a = 0; a < 3; ++a) jb[a * nfft + rr] += pref * acc[a];
              });
            }
          }
        }
      };
      // the on-site paramagnetic field of first-order states xs (layout of y) for the fields b of fl, its
      // operator -f_a / c: out[at][a][b] += pref_f Re[c <P_k u|-f_a|e^{-i q.r} P_q x_f>], c = -i or 1
      auto add_onsite = [&](const c64* xs, const int* fb, const double* pref_f, int nf, bool minus_i,
                            std::vector<double>& out) {
        if (!ngp) return;
        std::vector<c64> p1(static_cast<std::size_t>(nkc) * nv * ngp);
        {
          ArenaScope sc(ar);
          c64* d1 = ar.alloc<c64>(static_cast<i64>(nkc) * nv * ngp);
          wave_gemm(dev, false, 'C', 'N', ngp, nv, npw_q, kOne, gq.d_table(), npw_q, gq.table_stride(), xs, npw_q, vs,
                    kZero, d1, ngp, static_cast<i64>(nv) * ngp, nkc);
          dev.download(p1.data(), d1, p1.size() * sizeof(c64));
        }
        for (int f = 0; f < nf; ++f) {
          const int b = fb[2 * f], d = fb[2 * f + 1];
          for (int at = 0; at < nat; ++at) {
            const GipawSpecies& g = gt.sets[atoms.species()[at]];
            const int n = g_n[at];
            const double ph = -(qc[0] * cart[at][0] + qc[1] * cart[at][1] + qc[2] * cart[at][2]);
            const c64 e{std::cos(ph), std::sin(ph)};
            for (int j = 0; j < nkc; ++j) {
              const double pref = pref_f[f] * wq[j] / kC;
              for (int o = 0; o < nocc; ++o) {
                const c64* pa = &pk_host[(static_cast<std::size_t>(k0 + j) * nocc + o) * ngp + g_off[at]];
                const c64* pb = &p1[(static_cast<std::size_t>(j) * nv + d * nocc + o) * ngp + g_off[at]];
                for (int a = 0; a < 3; ++a) {
                  c64 val{0.0, 0.0};
                  for (int ni = 0; ni < n; ++ni)
                    for (int mi = 0; mi < n; ++mi) {
                      const double fi = g.para_im[a][ni * n + mi];
                      if (fi == 0.0) continue;
                      const c64 pbm = e * pb[mi];
                      const c64 cp{pa[ni].re, -pa[ni].im};
                      val = val + cp * pbm * c64{0.0, -fi};
                    }
                  out[9 * at + 3 * a + b] += pref * (minus_i ? val.im : val.re);
                }
              }
            }
          }
        }
      };

      if (sh.s == 0) {
        if (us) {
          // ---- the one-centre L_R Q_R term: (H_k - eps_o S) x_b = -P^H B (q L_b) B^H u, then 2 (spin) 2 Re of
          // the current and the on-site field of x_b / (2c) (q = 0: no phase, no position difference) ----
          ArenaScope sc(ar);
          c64* lqp = ar.alloc<c64>(3 * nkc * ps);  // [b][nkc][nocc][nproj]
          const i32* patom = nl.d_proj_atom_list();
          const i32* ploc = nl.d_proj_local_list();
          const i32* aoff = nl.d_atom_offset();
          const i32* acnt = nl.d_atom_count();
          const int npj = nproj, nm = nl.nmax(), na = nat;
          const c64* P0 = P;
          const double* lq = d_lq;
          parallel_for(dev, 3 * nkc * ps, [=] __device__(i64 i) {
            const int pidx = static_cast<int>(i % npj);
            const i64 w = (i / npj) % (static_cast<i64>(nkc) * (ps / npj));
            const int b = static_cast<int>(i / (static_cast<i64>(nkc) * ps));
            const int a = patom[pidx], pl = ploc[pidx], o0 = aoff[a], cnt = acnt[a];
            const double* row = lq + ((static_cast<i64>(b) * na + a) * nm + pl) * nm;
            c64 acc{0.0, 0.0};
            for (int jl = 0; jl < cnt; ++jl) acc = acc + P0[w * npj + o0 + jl] * row[jl];
            lqp[i] = c64{-acc.im, acc.re};  // times i (the matrix is i times row)
          });
          c64* ylq = ar.alloc_zero<c64>(nkc * vs);
          for (int b = 0; b < 3; ++b)
            wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, nlq.d_table(), npw_q, tsq, lqp + b * nkc * ps, nproj,
                      ps, kZero, r + static_cast<i64>(b) * nocc * npw_q, npw_q, vs, nkc);
          parallel_for(dev, nkc * vs, [=] __device__(i64 i) { r[i] = r[i] * -1.0; });
          project_res(r);
          double rl = 0.0;
          it += projected_pcg<double>(dev, hq, nkc, nv, nocc, npw_q, pq, spq, pqs, d_shift, d_prec, kin_q, fidx_q, ylq, r,
                                      z, p, ap, cbuf, d_a, d_b, opt.cg_tol, opt.cg_max_iter, rl);
          res.cg_residual = std::max(res.cg_residual, rl);
          const int fb[6] = {0, 0, 1, 1, 2, 2};
          const double pf[3] = {2.0 / kC, 2.0 / kC, 2.0 / kC};
          add_onsite(ylq, fb, pf, 3, false, para_lq);
          add_current(ylq, fb, pf, 3, false);
        }
        continue;
      }

      // ---- the occupied part of the first-order states (ultrasoft): -P_occ(k+q) d/dk Q u ----
      c64* xoo = nullptr;
      if (us) {
        xoo = ar.alloc<c64>(nkc * vs);
        for (int d = 0; d < 3; ++d) {
          c64* out = xoo + static_cast<i64>(d) * nocc * npw_q;
          wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, dbq + static_cast<i64>(d) * nkc * tsq, npw_q, tsq,
                    QP, nproj, ps, kZero, out, npw_q, vs, nkc);
          wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, nlq.d_table(), npw_q, tsq, QP + (d + 1) * nkc * ps,
                    nproj, ps, kOne, out, npw_q, vs, nkc);
        }
        wave_gemm(dev, false, 'C', 'N', nocc, nv, npw_q, kOne, pq, npw_q, pqs, xoo, npw_q, vs, kZero, cbuf, nocc,
                  static_cast<i64>(nocc) * nv, nkc);
        wave_gemm(dev, false, 'N', 'N', npw_q, nv, nocc, kMinusOne, pq, npw_q, pqs, cbuf, nocc, static_cast<i64>(nocc) * nv,
                  kZero, xoo, npw_q, vs, nkc);
      }

      // ---- on-site paramagnetic field: P1 = Bg_q^H y_d times exp(-i q.r_a), contracted with f ----
      if (ngp) {
        if (us) {
          int fb[6], nf = 0;
          double pf[3];
          for (int b = 0; b < 3; ++b)
            for (int dd = 0; dd < 3; ++dd)
              if (levi(b, sh.i, dd)) {
                fb[2 * nf] = b;
                fb[2 * nf + 1] = dd;
                pf[nf++] = trw * sh.s / (2.0 * q) * (2.0 / kC) * levi(b, sh.i, dd);
              }
          add_onsite(xoo, fb, pf, nf, true, para_oo);
        }
        std::vector<c64> p1(static_cast<std::size_t>(nkc) * nv * ngp);
        {
          ArenaScope s(ar);
          c64* d1 = ar.alloc<c64>(static_cast<i64>(nkc) * nv * ngp);
          wave_gemm(dev, false, 'C', 'N', ngp, nv, npw_q, kOne, gq.d_table(), npw_q, gq.table_stride(), y, npw_q, vs, kZero,
                    d1, ngp, static_cast<i64>(nv) * ngp, nkc);
          dev.download(p1.data(), d1, p1.size() * sizeof(c64));
        }
        for (int b = 0; b < 3; ++b) {
          int d = -1, sgn = 0;
          for (int dd = 0; dd < 3; ++dd)
            if (levi(b, sh.i, dd)) {
              d = dd;
              sgn = levi(b, sh.i, dd);
            }
          if (d < 0) continue;
          for (int at = 0; at < nat; ++at) {
            const GipawSpecies& g = gt.sets[atoms.species()[at]];
            const int n = g_n[at];
            const double ph = -(qc[0] * cart[at][0] + qc[1] * cart[at][1] + qc[2] * cart[at][2]);
            const c64 e{std::cos(ph), std::sin(ph)};
            for (int j = 0; j < nkc; ++j) {
              const double pref = trw * sh.s / (2.0 * q) * (2.0 / kC) * wq[j] / kC * sgn;
              for (int o = 0; o < nocc; ++o) {
                const c64* pa = &pk_host[(static_cast<std::size_t>(k0 + j) * nocc + o) * ngp + g_off[at]];
                const c64* pb = &p1[(static_cast<std::size_t>(j) * nv + d * nocc + o) * ngp + g_off[at]];
                for (int a = 0; a < 3; ++a) {
                  // val = sum_nm conj(pa_n) (-f_a)_nm (e pb_m), f_a = i para_im
                  c64 val{0.0, 0.0};
                  for (int ni = 0; ni < n; ++ni)
                    for (int mi = 0; mi < n; ++mi) {
                      const double fi = g.para_im[a][ni * n + mi];
                      if (fi == 0.0) continue;
                      const c64 pbm = e * pb[mi];
                      const c64 cp{pa[ni].re, -pa[ni].im};
                      val = val + cp * pbm * c64{0.0, -fi};
                    }
                  // Re[-i val]
                  para[9 * at + 3 * a + b] += pref * val.im;
                }
              }
            }
          }
        }
      }

      mark(res.t_other);
      if (us) {
        const c64* xo = xoo;
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) { y[i] = y[i] + xo[i]; });  // xoo holds -P_occ s u
      }
      // ---- bare current: j_a^(b)(r) += s/(2q) (2/c) w Re[-i <u|J^p_a(r)|X_b>] / Omega, X_b = levi(b,i,d) y_d ----
      // Transforms in single precision (their rounding, ~1e-7 relative, is far below the 1e-3 ppm the current
      // is needed to; products and sums in double); u and its gradients once for both fields b.
      {
        const int batch = std::max(1, std::min({wfft.batch(), nocc, 8}));
        c32* ubox = ar.alloc<c32>(4 * batch * nfft);   // u, (k+G)_a u
        c32* xbox = ar.alloc<c32>(4 * batch * nfft);   // X, (k+q+G)_a X
        c32* yf = ar.alloc<c32>(nkc * vs);
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          yf[i] = c32{static_cast<float>(y[i].re), static_cast<float>(y[i].im)};
        });
        const c32* box = wfft.box<float>();
        int bd[3], bsg[3], nbf = 0;  // the fields b with X_b != 0: X_b = sgn y_d
        for (int b = 0; b < 3; ++b)
          for (int dd = 0; dd < 3; ++dd)
            if (levi(b, sh.i, dd)) {
              bd[nbf] = b * 3 + dd;
              bsg[nbf++] = levi(b, sh.i, dd);
            }
        for (int j = 0; j < nkc; ++j) {
          for (int o0 = 0; o0 < nocc; o0 += batch) {
            const int nb = std::min(batch, nocc - o0);
            const i64 wk0 = static_cast<i64>(k0 + j) * nbands + o0;
            wfft.to_real(psif, wk0, nb, nbands);
            dev.copy(ubox, box, nb * nfft * sizeof(c32));
            for (int a = 0; a < 3; ++a) {
              wfft.to_real_grad(psif, wk0, nb, nbands, a);
              dev.copy(ubox + (a + 1) * batch * nfft, box, nb * nfft * sizeof(c32));
            }
            for (int f = 0; f < nbf; ++f) {
              const int b = bd[f] / 3, d = bd[f] % 3;
              const double pref = trw * sh.s / (2.0 * q) * (2.0 / kC) * wq[j] * bsg[f] / vol;
              const i64 wq0 = static_cast<i64>(j) * nv + static_cast<i64>(d) * nocc + o0;
              wq_fft.to_real(yf, wq0, nb, nv);
              dev.copy(xbox, box, nb * nfft * sizeof(c32));
              for (int a = 0; a < 3; ++a) {
                wq_fft.to_real_grad(yf, wq0, nb, nv, a);
                dev.copy(xbox + (a + 1) * batch * nfft, box, nb * nfft * sizeof(c32));
              }
              double* jb = jf + static_cast<i64>(b) * 3 * nfft;
              const i64 bs = static_cast<i64>(batch) * nfft;
              parallel_for(dev, nfft, [=] __device__(i64 rr) {
                double acc[3] = {0.0, 0.0, 0.0};
                for (int t = 0; t < nb; ++t) {
                  const c32 u = ubox[t * nfft + rr], x = xbox[t * nfft + rr];
                  for (int a = 0; a < 3; ++a) {
                    const c32 pu = ubox[(a + 1) * bs + t * nfft + rr], px = xbox[(a + 1) * bs + t * nfft + rr];
                    // <u|J^p_a|X> = -(1/2) [conj(pu) x + conj(u) px];  Re[-i z] = Im z
                    const double im = (double(pu.re) * x.im - double(pu.im) * x.re) +
                                      (double(u.re) * px.im - double(u.im) * px.re);
                    acc[a] += -0.5 * im;
                  }
                }
                for (int a = 0; a < 3; ++a) jb[a * nfft + rr] += pref * acc[a];
              });
            }
          }
        }
      }
    }
  }

  mark(res.t_current);
  if (opt.comm) {
    // several GPUs: batch host sums and maxima to minimise barrier rounds
    Comm& c = *opt.comm;
    c.allreduce_device(jf, 9 * nfft);
    const std::size_t n9 = static_cast<std::size_t>(9) * nat;
    std::vector<double> dsum;
    dsum.reserve(9 + 27 + 27 + 4 * n9);
    dsum.insert(dsum.end(), res.fsum, res.fsum + 9);
    dsum.insert(dsum.end(), &Q[0][0], &Q[0][0] + 27);
    dsum.insert(dsum.end(), &Qv[0][0], &Qv[0][0] + 27);
    dsum.insert(dsum.end(), para.begin(), para.end());
    dsum.insert(dsum.end(), para_oo.begin(), para_oo.end());
    dsum.insert(dsum.end(), para_lq.begin(), para_lq.end());
    dsum.insert(dsum.end(), res.dia.begin(), res.dia.end());
    c.allreduce(dsum);
    std::size_t off = 0;
    auto take = [&](double* dst, std::size_t cnt) {
      std::copy(dsum.begin() + off, dsum.begin() + off + cnt, dst);
      off += cnt;
    };
    take(res.fsum, 9);
    take(&Q[0][0], 27);
    take(&Qv[0][0], 27);
    take(para.data(), n9);
    take(para_oo.data(), n9);
    take(para_lq.data(), n9);
    take(res.dia.data(), n9);
    double dmax[2] = {res.cg_residual, res.eig_residual};
    c.allreduce(dmax, 2, Comm::Op::Max);
    res.cg_residual = dmax[0];
    res.eig_residual = dmax[1];
    i64 imax[2] = {static_cast<i64>(res.cg_iterations), static_cast<i64>(res.eig_iterations)};
    c.allreduce(imax, 2, Comm::Op::Max);
    res.cg_iterations = static_cast<int>(imax[0]);
    res.eig_iterations = static_cast<int>(imax[1]);
    res.cg_rounds = static_cast<int>(c.allreduce(static_cast<i64>(res.cg_rounds)));
    if (c.rank() != 0) {
      mark(res.t_other);
      return res;
    }
  }
  // ---- susceptibility, Biot-Savart, totals (rank 0 only) ----
  double chi[9], chiv[9];
  if (tr)
    for (int x = 0; x < 9; ++x) {
      Q[0][x] = Q[2][x];
      Qv[0][x] = Qv[2][x];
    }
  for (int x = 0; x < 9; ++x) {
    const double f = (x % 4 == 0) ? 1.0 : 2.0;  // (2 - delta_ab)
    chi[x] = f * (Q[2][x] - 2.0 * Q[1][x] + Q[0][x]) / (q * q);
    chiv[x] = f * (Qv[2][x] - 2.0 * Qv[1][x] + Qv[0][x]) / (q * q);
    res.chi_pgv[x] = chi[x];
    res.chi_vgv[x] = chiv[x];
    res.shape[x] = -1e6 * 8.0 * kPi / 3.0 * chi[x];
  }
  {
    // Biot-Savart on the GPU: B(G) = (4 pi / c) i G x j(G) / G^2, sigma_ab = -B_a(R)
    const auto& dims = basis.fft_dims();
    const int d0 = dims[0], d1 = dims[1], d2 = dims[2];
    const Mat3 B = lat.b();
    ArenaScope bs_scope(ar);
    c64* jg = ar.alloc<c64>(3 * nfft);
    c64* bg = ar.alloc<c64>(3 * nfft);
    double* d_frac = ar.alloc<double>(3 * static_cast<i64>(nat));
    std::vector<double> h_frac(3 * static_cast<std::size_t>(nat));
    for (int at = 0; at < nat; ++at)
      for (int c = 0; c < 3; ++c) h_frac[3 * at + c] = atoms.frac()[at][c];
    dev.upload(d_frac, h_frac.data(), h_frac.size() * sizeof(double));
    double* d_bare = ar.alloc<double>(3 * static_cast<i64>(nat));
    std::vector<double> h_bare(3 * static_cast<std::size_t>(nat));
    const double inv_n = 1.0 / static_cast<double>(nfft);
    const double bs_fac = 4.0 * kPi / kC;
    for (int b = 0; b < 3; ++b) {
      const double* jb = jf + static_cast<i64>(b) * 3 * nfft;
      parallel_for(dev, 3 * nfft, [=] __device__(i64 i) { jg[i] = c64{jb[i], 0.0}; });
      for (int a = 0; a < 3; ++a) fft.forward(jg + a * nfft, 1);
      parallel_for(dev, nfft, [=] __device__(i64 idx) {
        if (idx == 0) {
          bg[0] = bg[nfft] = bg[2 * nfft] = c64{0.0, 0.0};
          return;
        }
        const int i3 = static_cast<int>(idx % d2);
        const int i2 = static_cast<int>((idx / d2) % d1);
        const int i1 = static_cast<int>(idx / (static_cast<i64>(d1) * d2));
        const int m0 = i1 <= d0 / 2 ? i1 : i1 - d0;
        const int m1 = i2 <= d1 / 2 ? i2 : i2 - d1;
        const int m2 = i3 <= d2 / 2 ? i3 : i3 - d2;
        const double g0 = m0 * B.m[0][0] + m1 * B.m[1][0] + m2 * B.m[2][0];
        const double g1 = m0 * B.m[0][1] + m1 * B.m[1][1] + m2 * B.m[2][1];
        const double g2 = m0 * B.m[0][2] + m1 * B.m[1][2] + m2 * B.m[2][2];
        const double fac = bs_fac / (g0 * g0 + g1 * g1 + g2 * g2);
        const c64 j0 = jg[idx] * inv_n, j1 = jg[nfft + idx] * inv_n, j2 = jg[2 * nfft + idx] * inv_n;
        const c64 cr0 = j2 * g1 - j1 * g2;
        const c64 cr1 = j0 * g2 - j2 * g0;
        const c64 cr2 = j1 * g0 - j0 * g1;
        bg[idx] = c64{-cr0.im, cr0.re} * fac;
        bg[nfft + idx] = c64{-cr1.im, cr1.re} * fac;
        bg[2 * nfft + idx] = c64{-cr2.im, cr2.re} * fac;
      });
      reduce_rows_tiled_k<3>(dev, nat, nfft, [=] __device__(i64 at, i64 idx, double* acc) {
        if (idx == 0) return;
        const int i3 = static_cast<int>(idx % d2);
        const int i2 = static_cast<int>((idx / d2) % d1);
        const int i1 = static_cast<int>(idx / (static_cast<i64>(d1) * d2));
        const int m0 = i1 <= d0 / 2 ? i1 : i1 - d0;
        const int m1 = i2 <= d1 / 2 ? i2 : i2 - d1;
        const int m2 = i3 <= d2 / 2 ? i3 : i3 - d2;
        const double ph = 2.0 * kPi * (m0 * d_frac[3 * at] + m1 * d_frac[3 * at + 1] + m2 * d_frac[3 * at + 2]);
        double sn, cs;
        sincos(ph, &sn, &cs);
        for (int c = 0; c < 3; ++c) {
          const c64 v = bg[c * nfft + idx];
          acc[c] += v.re * cs - v.im * sn;
        }
      }, d_bare);
      dev.download(h_bare.data(), d_bare, h_bare.size() * sizeof(double));
      for (int at = 0; at < nat; ++at)
        for (int c = 0; c < 3; ++c) res.bare[9 * at + 3 * c + b] -= 1e6 * h_bare[3 * at + c];
    }
  }
  for (int x = 0; x < 9 * nat; ++x) {
    res.para[x] = -1e6 * para[x];
    res.para_oo[x] = -1e6 * para_oo[x];
    res.para_lq[x] = -1e6 * para_lq[x];
  }
  // reported as QE-GIPAW prints them: [atom][b][a] = -B_in,a for B = e_b (the transpose of the field-first form)
  for (std::vector<double>* t : {&res.bare, &res.para, &res.dia, &res.para_oo, &res.para_lq})
    for (int at = 0; at < nat; ++at)
      for (int a = 0; a < 3; ++a)
        for (int b = a + 1; b < 3; ++b) std::swap((*t)[9 * at + 3 * a + b], (*t)[9 * at + 3 * b + a]);
  for (int at = 0; at < nat; ++at)
    for (int x = 0; x < 9; ++x)
      res.total[9 * at + x] = res.bare[9 * at + x] + res.para[9 * at + x] + res.para_oo[9 * at + x] +
                              res.para_lq[9 * at + x] + res.dia[9 * at + x] + res.shape[x] +
                              (x % 4 == 0 ? res.core[at] : 0.0);
  mark(res.t_other);
  return res;
}

}  // namespace ldft
