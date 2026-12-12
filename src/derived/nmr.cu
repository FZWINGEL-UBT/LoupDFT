#include "derived/nmr.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <memory>

#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "crystal/gipaw.hpp"
#include "crystal/pw_basis.hpp"
#include "derived/nmr_current.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "numerics/radial_table.hpp"
#include "operators/nonlocal.hpp"
#include "solvers/lobpcg.hpp"
#include "solvers/lobpcg_mixed.hpp"
#include "solvers/subspace.hpp"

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
  BetaView* d_views = nullptr;
  std::vector<std::vector<ProjectorChannel>> channels;

  GipawTables(Device& dev, const GipawData& data) : channels(data.sets.size()) {
    Arena& ar = dev.arena();
    std::vector<BetaView> views;
    views.reserve(data.radial.size());
    for (std::size_t s = 0; s < data.sets.size(); ++s) {
      for (int l : data.sets[s].l) {
        const RadialTable& t = data.radial[views.size()];
        double* d = ar.alloc<double>(t.size());
        dev.upload(d, t.values().data(), t.size() * sizeof(double));
        RadialTableView v = t.view();
        v.v = d;
        channels[s].push_back({static_cast<int>(views.size()), l});
        views.push_back({v, l});
      }
    }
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
                  Cplx<R>* r, Cplx<R>* z, Cplx<R>* p, Cplx<R>* ap, Cplx<R>* cbuf, double* pap,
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
  auto precondition = [=] __device__(i64 i, C residual) {
    const i64 v = i / npw, kg = v / nv * npw + i % npw;
    if (fidx[kg] < 0) return C{0, 0};
    const double t = kin[kg] * d_prec[v];
    return residual * static_cast<R>(1.0 / (t > 1.0 ? t : 1.0));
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
  std::vector<double> rr_host(nvec);
  auto residual_max = [&] {
    dev.download(rr_host.data(), rr, nvec * sizeof(double));
    double m = 0.0;
    for (double v : rr_host) m = std::max(m, v);
    return std::sqrt(m);
  };
  dot(r, r, rr);
  rmax = residual_max();
  if (rmax <= tol) return 0;
  parallel_for(dev, n, [=] __device__(i64 i) { p[i] = precondition(i, r[i]); });
  project(p);
  dot(r, p, rz);
  int it = 0;
  while (it < max_it && rmax > tol) {
    apply_a(p, ap);
    dot(p, ap, pap);
    parallel_for(dev, n, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const double al = (pap[v] > 0.0 && rr[v] > 0.0) ? rz[v] / pap[v] : 0.0;
      const R a = static_cast<R>(al);
      x[i] = x[i] + p[i] * a;
      const C ri = r[i] - ap[i] * a;
      r[i] = ri;
      z[i] = precondition(i, ri);
    });
    ++it;
    dot(r, r, rr);
    rmax = residual_max();
    if (rmax <= tol || it == max_it) break;
    project(z);
    dot(r, z, rzn);
    parallel_for(dev, n, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const double be = rz[v] != 0.0 ? rzn[v] / rz[v] : 0.0;
      p[i] = z[i] + p[i] * static_cast<R>(be);
    });
    std::swap(rz, rzn);
  }
  return it;
}

// Lay out the three shifts' correction columns consecutively and cut that
// list into G equal slices, starting at rank 1 (rank 0 owns the q=0 terms).
// For G >= 3 a slice touches at most two shifts. The owner of a shift's
// first column prepares its Ritz packet and finishes the response.
struct EigenSlice {
  Comm* team;
  int nocc;
  int ranks() const { return team ? team->size() : 1; }
  int slot() const { return team ? (team->rank() + ranks() - 1) % ranks() : 0; }
  int owner(int axis) const { return (1 + axis * ranks() / 3) % ranks(); }
  int edge(int i) const { return static_cast<int>(3LL * nocc * i / ranks()); }
  int axis() const { return (3 * (slot() + 1) - 1) / ranks(); }
  bool spans_two() const { return team && edge(slot()) < axis() * nocc; }
};

// One-k warm start. In the Ritz gauge the tangent-space Newton equation for
// the occupied subspace separates by column (Edelman, Arias & Smith, SIAM
// J. Matrix Anal. Appl. 20, 303 (1998)). Q = 1 - X (S X)^H:
// Q^H (H - e_i S) Q dx_i = -(H x_i - e_i S x_i).
// One block of independent single-precision solves replaces repeated dense
// Rayleigh-Ritz solves on [X,W,P]. Acceptance always uses a fresh double H X.
// The three owners form their Ritz packets concurrently. One grouped gather
// shares the same gauge even for degenerate bands. The second gather joins
// corrections. Only the owners run the final checks and any further steps.
bool shifted_newton(Device& dev, Hamiltonian& h, Hamiltonian* preceding, const EigenSlice& slice,
                    int nb, c64* trial, const NmrOptions& opt, int& steps, double& error, i64& rhs) {
  Arena& ar = dev.arena();
  ArenaScope scope(ar);
  const bool us = h.has_overlap(), lead = trial != nullptr;
  const int npw = h.basis().npw_pad(), nocc = slice.nocc;
  const i64 n = static_cast<i64>(nocc) * npw;
  c64* x = lead ? ar.alloc<c64>(n) : nullptr;
  c64* sx = us && lead ? ar.alloc<c64>(n) : x;
  c64* r = lead ? ar.alloc<c64>(n) : nullptr;
  double* e = lead ? ar.alloc<double>(nocc) : nullptr;
  double previous = 1e300;
  for (int round = 0;; ++round) {
    if (lead) {
      ArenaScope rr(ar);
      // Include the original spare bands on entry to resolve the occupied
      // edge. Later steps only need the corrected occupied subspace.
      const int m = round ? nocc : nb;
      const i64 width = static_cast<i64>(m) * npw, mm = static_cast<i64>(m) * m;
      c64* u = ar.alloc<c64>(width);
      c64* su = us ? ar.alloc<c64>(width) : u;
      c64* hu = ar.alloc<c64>(width);
      c64* rot = ar.alloc<c64>(mm);
      double* eig = ar.alloc<double>(m);
      dev.copy(u, round ? x : trial, width * sizeof(c64));
      if (us) {
        h.apply_s(u, su, m);
        orthonormalize_s(dev, u, su, 1, m, npw);
      } else {
        orthonormalize(dev, u, 1, m, npw);
      }
      h.apply(u, hu, m);
      wave_gemm(dev, false, 'C', 'N', m, m, npw, kOne, u, npw, width, hu, npw, width, kZero, rot, m, mm, 1);
      heev_batched(dev, rot, m, eig, 1);
      dev.copy(e, eig, nocc * sizeof(double));
      auto rotate = [&](const c64* a, c64* b) {
        wave_gemm(dev, false, 'N', 'N', npw, nocc, m, kOne, a, npw, width, rot, m, mm, kZero, b, npw, n, 1);
      };
      rotate(u, x);
      if (us) rotate(su, sx);
      rotate(hu, r);
      double* norms = ar.alloc<double>(nocc);
      reduce_rows(dev, nocc, npw, [=] __device__(i64 v, i64 g) {
        const i64 i = v * npw + g;
        const c64 z = sx[i] * e[v] - r[i];
        r[i] = z;
        return z.re * z.re + z.im * z.im;
      }, norms);
      std::vector<double> host(nocc);
      dev.download(host.data(), norms, nocc * sizeof(double));
      error = 0.0;
      for (double v : host) error = std::isfinite(v) ? std::max(error, std::sqrt(v)) : INFINITY;
    }
    Comm* team = round == 0 ? slice.team : nullptr;
    if (!team) {
      if (error <= opt.eig_tol) {
        dev.copy(trial, x, n * sizeof(c64));
        return true;
      }
      // Outside the local convergence basin, retry from the untouched
      // start using the original extra-band LOBPCG solver.
      if (!(error < previous) || round == 2 || steps >= opt.eig_max_iter) return false;
    }
    previous = error;
    ArenaScope correction(ar);
    const int axes = team ? 3 : 1, axis = team ? slice.axis() : 0;
    // [X, (S X), negative residual] at the inner solve's precision, then
    // double eigenvalues and inverse kinetic scales. One c32 per double.
    const i64 stride = (us ? 3 : 2) * n + 2 * nocc;
    c32* packets = ar.alloc<c32>(axes * stride);
    double norms[3] = {};
    if (lead) {
      c32* packet = packets + axis * stride;
      convert_complex(dev, x, packet, n);
      if (us) convert_complex(dev, sx, packet + n, n);
      convert_complex(dev, r, packet + stride - 2 * nocc - n, n);
      double* vals = reinterpret_cast<double*>(packet + stride - 2 * nocc);
      dev.copy(vals, e, nocc * sizeof(double));
      double* prec = vals + nocc;
      const double* kin = h.basis().d_kin();
      reduce_rows(dev, nocc, npw, [=] __device__(i64 v, i64 g) {
        const c64 z = x[v * npw + g];
        return kin[g] * (z.re * z.re + z.im * z.im);
      }, prec);
      parallel_for(dev, nocc, [=] __device__(i64 v) { prec[v] = 1.0 / (1.35 * prec[v]); });
      norms[axis] = error;
    }
    if (team) {
      const std::size_t bytes = sizeof(c32) * stride;
      team->allgather_device(packets, {{0, bytes, slice.owner(0)}, {bytes, bytes, slice.owner(1)},
                                       {2 * bytes, bytes, slice.owner(2)}});
      team->allreduce(norms, 3, Comm::Op::Max);
    }
    c32* dx = ar.alloc<c32>(axes * n);
    const int begin = team ? slice.edge(slice.slot()) : 0;
    const int end = team ? slice.edge(slice.slot() + 1) : nocc;
    const i64 offset = static_cast<i64>(begin) * npw;
    if (end > begin) dev.zero(dx + offset, static_cast<i64>(end - begin) * npw * sizeof(c32));
    double stats[6] = {};
    for (int j = preceding && team ? axis - 1 : axis; j <= axis; ++j) {
      const int first = std::max(begin - j * nocc, 0), cols = std::min(end - j * nocc, nocc) - first;
      if (!cols || norms[j] <= opt.eig_tol || !std::isfinite(norms[j])) continue;
      ArenaScope inner(ar);
      Hamiltonian& op = j == axis ? h : *preceding;
      const i64 count = static_cast<i64>(cols) * npw, off = static_cast<i64>(first) * npw;
      c32* xf = packets + j * stride;
      c32* sxf = us ? xf + n : xf;
      c32* rf = sxf + n;
      const double* vals = reinterpret_cast<double*>(rf + n);
      c32* tmp = ar.alloc<c32>(3 * count);
      c32* coef = ar.alloc<c32>(static_cast<i64>(cols) * nocc);
      double* pap = ar.alloc<double>(cols);
      const double tol = std::max(0.25 * opt.eig_tol, 1e-6 * norms[j]);
      double residual = 0;
      stats[2 * j] = projected_pcg<float>(dev, op, 1, cols, nocc, npw, xf, sxf, n, vals + first,
                                          vals + nocc + first, op.basis().d_kin(), op.basis().d_fft_index(),
                                          dx + j * n + off, rf + off, tmp, tmp + count, tmp + 2 * count,
                                          coef, pap, tol, std::min(64, opt.eig_max_iter - steps), residual);
      stats[2 * j + 1] = !(residual <= tol);
      rhs += cols;
    }
    if (team) {
      const std::size_t bytes = sizeof(c32) * npw;
      std::vector<Comm::Segment> parts;
      for (int g = 0; g < slice.ranks(); ++g) {
        const int lo = slice.edge(g), hi = slice.edge(g + 1);
        if (hi > lo) parts.push_back({lo * bytes, (hi - lo) * bytes, (g + 1) % slice.ranks()});
      }
      team->allgather_device(dx, parts);
      team->allreduce(stats, 6, Comm::Op::Max);
      if (!lead) return false;
    }
    steps += static_cast<int>(stats[2 * axis]);
    if (stats[2 * axis + 1] || !std::isfinite(error)) return false;
    const c32* step = dx + axis * n;
    parallel_for(dev, n, [=] __device__(i64 i) {
      x[i] = x[i] + c64{static_cast<double>(step[i].re), static_cast<double>(step[i].im)};
    });
  }
}

}  // namespace

NmrResult nmr_shielding(Device& dev, const NonlocalProjectors& nl, const double* screened_d, WaveFft& wfft, const double* veff,
                        const SpeciesTables& tables, const GipawData& gipaw, const std::vector<Species>& species, const AtomList& atoms,
                        const c64* psi, int nbands, const std::vector<double>& eps, int nocc,
                        const NmrOptions& opt) {
  const PwBasis& basis = wfft.basis();
  Fft3d& fft = wfft.fft();
  // For one k-point the band-split SCF leaves a complete copy on every rank.
  // Distinguish that case from a k-point pool whose *local* slice happens to be one.
  Comm* shifts_comm = opt.comm && opt.kfrac_all->size() == 1 ? opt.comm : nullptr;
  const int ranks = shifts_comm ? shifts_comm->size() : 1;
  const int rank = shifts_comm ? shifts_comm->rank() : 0;
  // ultrasoft data sets (Yates, Pickard and Mauri, PRB 76, 024401 (2007); restated in Speelman et al.,
  // arXiv:2504.17380): S in the eigenproblems at k + q and in the Sternheimer equations, the velocity
  // d/dk (V_nl - eps_o Q), the occupied-space part -P_occ(k+q) d/dk Q u of the first-order states (para_oo)
  // and the response to the one-centre L_R Q_R term at q = 0 (para_lq); the screened couplings D of the SCF
  const bool us = nl.has_overlap();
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

  GipawTables gt(dev, gipaw);
  for (int a = 0; a < nat; ++a) res.core[a] = gipaw.sets[atoms.species()[a]].core_sigma;
  // per atom: offset and count of its GIPAW projector functions
  std::vector<int> g_off(nat), g_n(nat);
  int ngp = 0;
  for (int a = 0; a < nat; ++a) {
    g_off[a] = ngp;
    g_n[a] = gipaw.sets[atoms.species()[a]].nproj();
    ngp += g_n[a];
  }
  const NonlocalProjectors gk(dev, basis, gt.d_views, gt.channels, atoms, 1);
  const int nproj = nl.nproj();
  std::vector<double> dmat_host;
  double* d_lq = nullptr;  // [3][natoms][nmax][nmax]: imaginary part of q_ij <l m|L_a|l m'> (same l)
  if (us) {
    dmat_host.resize(static_cast<std::size_t>(nat) * nl.nmax() * nl.nmax());
    dev.download(dmat_host.data(), screened_d, dmat_host.size() * sizeof(double));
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
          const auto& L = angular_l_im(l);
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
  // The unperturbed diamagnetic term counts once per k-point.
  for (int a = 0; rank == 0 && a < nat; ++a) {
    const GipawSpecies& g = gipaw.sets[atoms.species()[a]];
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
  const int nv0 = 3 * nocc;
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
    const double bytes = 16.0 * nk * nv0 * static_cast<double>(npw_k);
    const double psif_bytes = 8.0 * nk * nbands * static_cast<double>(npw_k);  // allocated below
    const double room = static_cast<double>(ar.capacity() - ar.used()) - fixed - psif_bytes;
    if (opt.mixed && room - 2.0 * bytes > per_k * std::min(nk, 4)) {  // (captured in the refinement rounds)
      y0 = ar.alloc<c64>(static_cast<i64>(nk) * nv0 * npw_k);
      hy0 = ar.alloc<c64>(static_cast<i64>(nk) * nv0 * npw_k);
    } else if (room - bytes > per_k * std::min(nk, 4)) {
      y0 = ar.alloc<c64>(static_cast<i64>(nk) * nv0 * npw_k);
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
  // A rank keeping H_k y0 needs a final double residual. All owners of
  // the q=0 columns must make the same number of refinement calls, even
  // if only some have room for this cache.
  const bool save_hy = shifts_comm ? shifts_comm->any(hy0 != nullptr) : hy0 != nullptr;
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
  // Keep +/- together where balanced, so the negative shift uses the
  // positive shift's eigenvectors. Rank zero also handles the q=0 terms.
  auto owner = [=](Shift sh) {
    const int pass = tr ? sh.i : 2 * sh.i + (sh.s < 0);
    return (1 + pass * ranks / (tr ? 3 : 6)) % ranks;
  };
  // the occupied states at k + q e_i of the +q pass, for the start of the -q pass that follows it (without the
  // time-reversal shortcut): u(k - q) = u(k + q) - 2 q du/dk + O(q^3) in the gauge of the start vectors
  // (with an overlap also S U, at ukq + nk nocc npw: the overlap matrix is (S U)^H x_+)
  c64* ukq = nullptr;
  auto paired = [&](int i) { return !tr && owner({i, 1}) == rank && owner({i, -1}) == rank; };
  if (y0 && (paired(0) || paired(1) || paired(2))) {
    const double bytes = (us ? 32.0 : 16.0) * nk * nocc * static_cast<double>(npw_k);
    if (static_cast<double>(ar.capacity() - ar.used()) - fixed - bytes > per_k * kchunk)
      ukq = ar.alloc<c64>((us ? 2 : 1) * static_cast<i64>(nk) * nocc * npw_k);
  }
  const i64 ukq_s = static_cast<i64>(nk) * nocc * npw_k;  // offset of S U
  // At >=3 ranks with time reversal each rank owns at most one shifted
  // result. First distribute the occupied columns, then check independent
  // corrected subspaces and form each response on its owner. No collective
  // can be hidden behind a rank-local memory or convergence decision.
  const bool newton = nk_all == 1 && opt.mixed && opt.eig_method != 0 && y0;
  bool share = tr && ranks >= 3 && opt.eig_method == 2;
  if (share) share = !shifts_comm->any(!newton || ar.capacity() - ar.used() < fixed + per_k);
  const EigenSlice slice{share ? shifts_comm : nullptr, nocc};
  const Shift shifts[7] = {{0, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {2, 1}, {2, -1}};
  for (const Shift sh : shifts) {
    if (tr && sh.s < 0) continue;
    if (sh.s != 0 && (share ? slice.axis() != sh.i : owner(sh) != rank)) continue;
    const bool assist = sh.s != 0 && owner(sh) != rank;
    const bool keep_pair = ukq && paired(sh.i);
    // Pickard & Mauri, PRB 63, 245101 (2001), Eqs. 45, 52, 64-65: at nonzero q along i
    // every response enters with epsilon(b,i,d), and chi also with epsilon(a,i,c).
    // Solve only the transverse directions, in Cartesian order skipping i. At q=0 the
    // f-sum and the starts for all three shifted eigensolves need all three directions.
    const int skip = sh.s == 0 ? 3 : sh.i;
    const int nd = sh.s == 0 ? 3 : 2;
    const int nv = nd * nocc;
    Vec3 qc{{0.0, 0.0, 0.0}};
    qc[sh.i] = sh.s * q;
    // q in fractional coordinates of the reciprocal lattice: q_frac = q_cart A^T / 2 pi
    Vec3 qf;
    for (int j = 0; j < 3; ++j)
      qf[j] = (qc[0] * lat.a().m[j][0] + qc[1] * lat.a().m[j][1] + qc[2] * lat.a().m[j][2]) / (2.0 * kPi);
    for (int k0 = 0; k0 < nk; k0 += kchunk) {
      const int nkc = std::min(kchunk, nk - k0);
      ArenaScope pass(ar);
      mark(sh.s == 0 && k0 == 0 ? res.t_other : res.t_current);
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
      WaveFft wq_fft(dev, bq, fft, wfft.batch(), wfft.buffer());
      NonlocalProjectors nlq(dev, bq, tables, species, atoms, true);
      if (us) {
        nlq.set_dmat(dmat_host);
        nlq.set_qmat(nl.qmat());  // before the eigensolver is built
      }
      // the chunk's projectors at k on its own plane waves (the H_k y0 residual)
      std::unique_ptr<PwBasis> bk;
      std::unique_ptr<NonlocalProjectors> nlk;
      if (!assist && hy0 && sh.s != 0 && (nkc != nk || (us && screened_d != nl.d_dmat()))) {
        std::vector<Vec3> kk(basis.kfrac().begin() + k0, basis.kfrac().begin() + k0 + nkc);
        bk = std::make_unique<PwBasis>(basis, PwBasis::Shifted{k0, kk});
        bk->upload(dev);
        nlk = std::make_unique<NonlocalProjectors>(dev, *bk, tables, species, atoms);
        if (us) nlk->set_dmat(dmat_host);  // the SCF's screened D, as at k + q
      }
      Hamiltonian hq(dev, wq_fft, nlq, 1);
      hq.set_potential(veff);
      const i64 tsq = static_cast<i64>(nproj) * npw_q;
      const c64* psi_c = psi + static_cast<i64>(k0) * psk;                  // the chunk's states at k
      const double* kpg_k = basis.d_kpg() + static_cast<i64>(k0) * npw_k * 3;
      const double* kpg_q = bq.d_kpg();
      const i32* fidx_q = bq.d_fft_index();

      mark(res.t_other);
      // ---- occupied states at k + q: an eigensolve from those at k ----
      const i64 trial_size = static_cast<i64>(nkc) * nbq * npw_q;
      // The unshifted pass needs no eigensolver. Where the original bands
      // are already tightly packed we can also use them in place.
      const bool direct = sh.s == 0 && (nkc == 1 || nbands == nbq);
      c64* x = !direct && !assist ? ar.alloc<c64>(trial_size) : nullptr;
      if (x) {
        const int nbk = nbands;
        // PwBasis::Shifted preserves both the Miller order and padding.
        const i64 width = static_cast<i64>(nbq) * npw_k;
        if (nbk == nbq) dev.copy(x, psi_c, nkc * width * sizeof(c64));
        else
          parallel_for(dev, nkc * width, [=] __device__(i64 i) {
            x[i] = psi_c[(i / width) * psk + i % width];
          });
        if (y0 && sh.s != 0) {
          // first order in q: the occupied ones moved along du/dk_i (npw_q == npw_k, identical layout)
          const c64* yk = y0 + static_cast<i64>(k0) * nv0 * npw_k;
          const double dq = sh.s * q;
          const int ii = sh.i;
          parallel_for(dev, static_cast<i64>(nkc) * nocc * npw_k, [=] __device__(i64 t) {
            const int g = static_cast<int>(t % npw_k);
            const int b = static_cast<int>((t / npw_k) % nocc);
            const int j = static_cast<int>(t / (static_cast<i64>(npw_k) * nocc));
            const i64 at = (static_cast<i64>(j) * nbq + b) * npw_q + g;
            x[at] = x[at] + yk[(static_cast<i64>(j) * nv0 + static_cast<i64>(ii) * nocc + b) * npw_k + g] * dq;
          });
          if (keep_pair && sh.s < 0) {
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
                      yk[(static_cast<i64>(j) * nv0 + static_cast<i64>(ii) * nocc + b) * npw_k + g] * tq;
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
                  xp[t] - yk[(static_cast<i64>(j) * nv0 + static_cast<i64>(ii) * nocc + b) * npw_k + g] * tq;
            });
          }
        }
      }
      // Only the occupied result remains live during the response.
      if (sh.s != 0) {
        int steps = 0;
        double err = 0;
        auto correct = [&] {
          if (!slice.spans_two())
            return shifted_newton(dev, hq, nullptr, slice, nbq, x, opt, steps, err, res.eig_rhs);
          // A slice crossing an axis boundary also solves a suffix of the
          // preceding shift, on its own Hamiltonian but the same FFT grid.
          ArenaScope side(ar);
          Vec3 k = basis.kfrac()[0];
          for (int j = 0; j < 3; ++j) k[j] += q * lat.a().m[j][sh.i - 1] / (2.0 * kPi);
          PwBasis bs(basis, PwBasis::Shifted{0, {k}});
          bs.upload(dev);
          WaveFft wf(dev, bs, fft, wfft.batch(), wfft.buffer());
          NonlocalProjectors proj(dev, bs, tables, species, atoms, true);
          if (us) {
            proj.set_dmat(dmat_host);
            proj.set_qmat(nl.qmat());
          }
          Hamiltonian side_h(dev, wf, proj, 1);
          side_h.set_potential(veff);
          return shifted_newton(dev, hq, &side_h, slice, nbq, x, opt, steps, err, res.eig_rhs);
        };
        const bool accepted = newton && correct();
        if (assist) {
          mark(res.t_eig);
          continue;
        }
        if (accepted) {
          ++res.eig_newton;
          res.eig_residual = std::max(res.eig_residual, err);
          res.eig_iterations = std::max(res.eig_iterations, steps);
        } else {
          ArenaScope eig(ar);
          WaveBlocks blocks(dev, trial_size);
          std::unique_ptr<EigensolverT<double>> solver;
          if (opt.mixed) solver = std::make_unique<LobpcgMixed>(dev, hq, nbq, blocks);
          else solver = std::make_unique<Lobpcg<double>>(dev, hq, nbq, blocks);
          dev.copy(solver->psi(), x, trial_size * sizeof(c64));
          // only the occupied bands must converge; with the weights the empty ones cost no H applications
          std::vector<double> wts(static_cast<std::size_t>(nkc) * nbq, 0.0);
          for (int j = 0; j < nkc; ++j)
            for (int b = 0; b < nocc; ++b) wts[static_cast<std::size_t>(j) * nbq + b] = 1.0;
          EigenOptions eo;
          eo.tol = opt.eig_tol;
          eo.max_iter = opt.eig_max_iter;
          eo.weights = &wts;
          eo.shrink = true;
          const EigenResult er = solver->solve(eo);
          dev.copy(x, solver->psi(), trial_size * sizeof(c64));
          res.eig_residual = std::max(res.eig_residual, er.max_residual);
          res.eig_iterations = std::max(res.eig_iterations, er.iterations);
        }
        res.shifted_k += nkc;
      }
      const c64* pq = direct ? psi_c : x;  // [nkc][nbq][npw_q], the first nocc occupied
      const c64* spq = pq;            // S pq
      if (us) {
        c64* t = ar.alloc<c64>(static_cast<i64>(nkc) * nbq * npw_q);
        hq.apply_s(pq, t, nbq);
        spq = t;
      }
      if (keep_pair && sh.s > 0) {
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
      NonlocalProjectors gq(dev, bq, gt.d_views, gt.channels, atoms, 1);
      c64* dbq = nproj ? ar.alloc<c64>(3 * static_cast<i64>(nkc) * nproj * npw_q) : nullptr;
      if (nproj) nlq.gradient_table(atoms, dbq);
      // ---- right-hand sides v_d u_o: b[j][d nocc + o][g], local part kept apart ----
      const i64 vs = static_cast<i64>(nv) * npw_q;  // stride per k of the first-order blocks
      c64* bloc = ar.alloc<c64>(nkc * vs);
      c64* bnl = nproj ? ar.alloc<c64>(nkc * vs) : ar.alloc_zero<c64>(nkc * vs);
      {
        const int nbk = nbands;
        parallel_for(dev, static_cast<i64>(nkc) * nocc * npw_k, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw_k);
          const int o = static_cast<int>((i / npw_k) % nocc);
          const int j = static_cast<int>(i / (static_cast<i64>(npw_k) * nocc));
          const c64 u = psi_c[(static_cast<i64>(j) * nbk + o) * npw_k + g];
          const double* kp = kpg_k + (static_cast<i64>(j) * npw_k + g) * 3;
          for (int d = 0; d < nd; ++d)
            bloc[(static_cast<i64>(j) * nv + d * nocc + o) * npw_q + g] = u * kp[d + (d >= skip)];
        });
      }
      const i64 ps = static_cast<i64>(nocc) * nproj;
      c64 *P = nullptr, *QP = nullptr;
      const i64 nvec = static_cast<i64>(nkc) * nv;
      double* d_shift = ar.alloc<double>(nvec);
      {
        std::vector<double> sh_host(nvec);
        for (int j = 0; j < nkc; ++j)
          for (int d = 0; d < nd; ++d)
            std::copy_n(eps.data() + static_cast<i64>(k0 + j) * nbands, nocc, sh_host.data() + static_cast<i64>(j) * nv + d * nocc);
        dev.upload(d_shift, sh_host.data(), nvec * sizeof(double));
      }
      if (nproj) {
        // P = B_k^H u and its nd projector derivatives, times exp(i q.r_a);
        // b_nl,d = dB_q,d D P + B_q D dP_d (ultrasoft: D - eps_o q).
        const i64 nP = (1 + nd) * nkc * ps;
        P = ar.alloc<c64>(nP);
        c64* DP = ar.alloc<c64>(nP);
        wave_gemm(dev, false, 'C', 'N', nproj, nocc, npw_k, kOne, nl.d_table() + static_cast<i64>(k0) * tsk, npw_k, tsk,
                  psi_c, npw_k, psk, kZero, P, nproj, ps, nkc);
        for (int d = 0; d < nd; ++d)
          wave_gemm(dev, false, 'C', 'N', nproj, nocc, npw_k, kOne,
                    dbk + (static_cast<i64>(d + (d >= skip)) * nk + k0) * tsk, npw_k, tsk, psi_c, npw_k, psk, kZero,
                    P + (d + 1) * nkc * ps, nproj, ps, nkc);
        const i32* patom = nl.d_proj_atom_list();
        const double* dc = atoms.d_cart();
        const double qx = qc[0], qy = qc[1], qz = qc[2];
        parallel_for(dev, nP, [=] __device__(i64 i) {
          const int a = patom[i % nproj];
          double sn, cs;
          sincos(qx * dc[3 * a] + qy * dc[3 * a + 1] + qz * dc[3 * a + 2], &sn, &cs);
          P[i] = P[i] * c64{cs, sn};
        });
        nlq.apply_d(P, DP, (1 + nd) * static_cast<i64>(nkc) * nocc, nocc);
        if (us) {
          QP = ar.alloc<c64>(nP);
          nlq.apply_q(P, QP, (1 + nd) * static_cast<i64>(nkc) * nocc, nocc);
          const int no_ = nocc, nkc_ = nkc, npj = nproj;
          parallel_for(dev, nP, [=] __device__(i64 i) {
            const i64 w = i / npj;
            const int o = static_cast<int>(w % no_), j = static_cast<int>((w / no_) % nkc_);
            DP[i] = DP[i] - QP[i] * d_shift[static_cast<i64>(j) * nv + o];
          });
        }
        for (int d = 0; d < nd; ++d) {
          c64* out = bnl + static_cast<i64>(d) * nocc * npw_q;
          const c64* grad = dbq + static_cast<i64>(d + (d >= skip)) * nkc * tsq;
          wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, grad, npw_q, tsq,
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
      double* d_prec = ar.alloc<double>(nvec);  // 1 / eprec
      double* d_a = ar.alloc<double>(nvec);
      {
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
        // Gather the transverse blocks from the full q=0 cache. Keep the unprojected
        // state in r until the first residual, and its H_k image in ap.
        const i64 width = static_cast<i64>(nocc) * npw_k;
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          const i64 block = i / width;
          const i64 src = i + (3LL * k0 + block / 2 + (block % 2 >= skip)) * width;
          y[i] = y0[src];
          if (hy0) {
            r[i] = y[i];
            ap[i] = hy0[src];
          }
        });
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
      // Only at a replicated k and q=0: PCG columns are independent,
      // with the same occupied projector. Exchange the correction once
      // per refinement, never inside PCG. Every shift then has all three
      // warm-start directions. L_R Q_R uses the same partition.
      Comm* team = sh.s == 0 ? shifts_comm : nullptr;
      auto start = [&](int g) { return static_cast<i64>(nv) * g / ranks; };
      const int first = team ? static_cast<int>(start(rank)) : 0;
      const int cols = team ? static_cast<int>(start(rank + 1)) - first : nv;
      if (sh.s == 0) res.zero_rhs += static_cast<i64>(nkc) * cols;
      auto solve = [&]<class R>(const Cplx<R>* occ, const Cplx<R>* socc, Cplx<R>* x, Cplx<R>* rhs,
                                Cplx<R>* zz, Cplx<R>* pp, Cplx<R>* aa, Cplx<R>* coef,
                                double tol, int limit, double& residual) {
        const i64 off = static_cast<i64>(first) * npw_q;
        int steps = 0;
        if (cols)
          steps = projected_pcg<R>(dev, hq, nkc, cols, nocc, npw_q, occ, socc, pqs, d_shift + first,
                                   d_prec + first, kin_q, fidx_q, x + off, rhs + off, zz, pp, aa, coef,
                                   d_a, tol, limit, residual);
        if (team) {
          const std::size_t bytes = npw_q * sizeof(Cplx<R>);
          std::vector<Comm::Segment> parts;
          parts.reserve(ranks);
          for (int g = 0; g < ranks; ++g)
            if (start(g + 1) != start(g))
              parts.push_back({start(g) * bytes, (start(g + 1) - start(g)) * bytes, g});
          team->allgather_device(x, parts);
          double maxima[] = {double(steps), residual};
          team->allreduce(maxima, 2, Comm::Op::Max);
          steps = static_cast<int>(maxima[0]);
          residual = maxima[1];
        }
        return steps;
      };
      // The unshifted response both seeds all three occupied subspaces
      // and enters the susceptibility with coefficient -2/q². At a single
      // k there is no averaging: stopping the three directions separately
      // at 1e-7 moved the shape term by 0.00135 ppm at q=0.01.
      const double cg_tol = nk_all == 1 && sh.s == 0 ? std::min(opt.cg_tol, std::max(1e-10, 1e-4 * q * q))
                                                    : opt.cg_tol;
      int it = 0;
      double rmax = 0.0;
      for (int round = 0;; ++round) {
        const bool have_y = warm || round > 0;
        if (have_y && warm && round == 0 && hy0) {
          // Q (H_k+q - eps) Q y0 = Q (H_k+q - eps) y0 up to the k+q states' residual times their overlap with
          // y0 (O(q)); H_k+q y0 = H_k y0 + (T_k+q - T_k) y0 + (V_nl,k+q - V_nl,k) y0; with an overlap the
          // eps S_k+q y0 part from the k+q projections (no transforms either)
          ScopedTimer tm(dev, "NMR CG: residual from H_k y0");
          const c64* y0c = r;
          const double* kin_k = basis.d_kin() + static_cast<i64>(k0) * npw_k;
          const double* kq_ = kin_q;
          const double* shf = d_shift;
          const int npq = npw_q, nvv = nv;
          parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
            const i64 v = i / npq;
            const int g = static_cast<int>(i % npq);
            const int j = static_cast<int>(v / nvv);
            const double dt = kq_[static_cast<i64>(j) * npq + g] - kin_k[static_cast<i64>(j) * npq + g];
            ap[i] = ap[i] + y0c[i] * (us ? dt : dt - shf[v]);
            z[i] = y0c[i] * -1.0;
          });
          hq.add_projectors(nlq, y0c, ap, nv);
          hq.add_projectors(nlk ? *nlk : nl, z, ap, nv);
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
          it += solve(pq, spq, y, r, z, p, ap, cbuf, cg_tol, opt.cg_max_iter, rmax);
          break;
        }
        dots(dev, nvec, npw_q, r, npw_q, r, npw_q, d_a, nullptr);
        {
          std::vector<double> rr(nvec);
          dev.download(rr.data(), d_a, nvec * sizeof(double));
          rmax = 0.0;
          for (double v : rr) rmax = std::max(rmax, std::sqrt(v));
        }
        if (team) rmax = team->allreduce(rmax, Comm::Op::Max);
        if (rmax <= cg_tol || it >= opt.cg_max_iter) break;
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          rf[i] = c32{static_cast<float>(r[i].re), static_cast<float>(r[i].im)};
          ef[i] = c32{0.0f, 0.0f};
        });
        double rin = 0.0;
        it += solve(pqf, spqf, ef, rf, zf, pf, apf, cbf, std::max(0.5 * cg_tol, 1e-6 * rmax),
                    std::min(80, opt.cg_max_iter - it), rin);
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          y[i] = y[i] + c64{static_cast<double>(ef[i].re), static_cast<double>(ef[i].im)};
        });
        project(y);
        if (!team || rank == 0) ++res.cg_rounds;
        // the single-precision recurrence residual rin stands for the true one when the correction was small:
        // its rounding, ~1e-6 |A e| ~ 1e-6 rmax, is then below the tolerance (the shifted passes from the
        // q = 0 response); else one more double-precision residual decides
        if (rin <= 0.5 * cg_tol && 1e-6 * rmax <= 0.25 * cg_tol && !(save_hy && sh.s == 0)) {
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
      if (!team || rank == 0) {
        ArenaScope susceptibility(ar);
        c64* vleft = ar.alloc<c64>(nkc * vs);
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) {
          const int g = static_cast<int>(i % npw_q);
          const i64 v = i / npw_q;
          const int j = static_cast<int>(v / nv);
          const int d = static_cast<int>((v % nv) / nocc), o = static_cast<int>((v % nv) % nocc);
          const double kq = fidx_q[static_cast<i64>(j) * npw_q + g] >= 0 ?
              kpg_q[(static_cast<i64>(j) * npw_q + g) * 3 + d + (d >= skip)] : 0.0;
          vleft[i] = bnl[i] + psi_c[j * psk + static_cast<i64>(o) * npw_k + g] * kq;
        });
        // Both left operators and all direction pairs in one download.
        const i64 rows = static_cast<i64>(nkc) * nd * nd * nocc;
        double* dd = ar.alloc<double>(2 * rows);
        reduce_rows_k<2>(dev, rows, npw_q, [=] __device__(i64 row, i64 g, double* acc) {
          const i64 pair = row / nocc;
          const i64 start = (pair / (nd * nd)) * vs + (row % nocc) * npw_q + g;
          const i64 left = start + (pair / nd % nd) * nocc * npw_q;
          const c64 a = bloc[left], v = vleft[left], b = y[start + (pair % nd) * nocc * npw_q];
          acc[0] += a.re * b.re + a.im * b.im;
          acc[1] += v.re * b.re + v.im * b.im;
        }, dd);
        std::vector<double> h(2 * rows);
        dev.download(h.data(), dd, h.size() * sizeof(double));
        for (int j = 0; j < nkc; ++j) {
          const double w = wq[j];
          double ml[9]{}, mvv[9]{};
          for (int c = 0; c < nd; ++c)
            for (int d = 0; d < nd; ++d) {
              const int cd = 3 * (c + (c >= skip)) + d + (d >= skip);
              const double* pair = h.data() + 2 * ((static_cast<i64>(j) * nd + c) * nd + d) * nocc;
              for (int o = 0; o < nocc; ++o) {
                ml[cd] += pair[2 * o];
                mvv[cd] += pair[2 * o + 1];
              }
            }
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
        for (int j = 0; j < nkc; ++j) {
          for (int o0 = 0; o0 < nocc; o0 += batch) {
            const int nb = std::min(batch, nocc - o0);
            const i64 wk0 = static_cast<i64>(k0 + j) * nbands + o0;
            nmr_current_boxes(dev, wfft, psif, wk0, nb, nbands, batch, ubox);
            for (int f = 0; f < nf; ++f) {
              const int b = fb[2 * f], d = fb[2 * f + 1];
              const double pref = pref_f[f] * wq[j] / vol;
              const i64 wq0 = static_cast<i64>(j) * nv + static_cast<i64>(d) * nocc + o0;
              nmr_current_boxes(dev, wq_fft, yf, wq0, nb, nv, batch, xbox);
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
            const GipawSpecies& g = gipaw.sets[atoms.species()[at]];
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
          const int lq_steps = solve(pq, spq, ylq, r, z, p, ap, cbuf, opt.cg_tol, opt.cg_max_iter, rl);
          res.cg_iterations = std::max(res.cg_iterations, lq_steps);
          res.cg_residual = std::max(res.cg_residual, rl);
          if (rank != 0) continue;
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
        for (int d = 0; d < nd; ++d) {
          c64* out = xoo + static_cast<i64>(d) * nocc * npw_q;
          const c64* grad = dbq + static_cast<i64>(d + (d >= skip)) * nkc * tsq;
          wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, grad, npw_q, tsq,
                    QP, nproj, ps, kZero, out, npw_q, vs, nkc);
          wave_gemm(dev, false, 'N', 'N', npw_q, nocc, nproj, kOne, nlq.d_table(), npw_q, tsq, QP + (d + 1) * nkc * ps,
                    nproj, ps, kOne, out, npw_q, vs, nkc);
        }
        wave_gemm(dev, false, 'C', 'N', nocc, nv, npw_q, kOne, pq, npw_q, pqs, xoo, npw_q, vs, kZero, cbuf, nocc,
                  static_cast<i64>(nocc) * nv, nkc);
        wave_gemm(dev, false, 'N', 'N', npw_q, nv, nocc, kMinusOne, pq, npw_q, pqs, cbuf, nocc, static_cast<i64>(nocc) * nv,
                  kZero, xoo, npw_q, vs, nkc);
      }

      // Each transverse response contributes to one field b. The tables index the
      // packed direction d, while epsilon is evaluated on the physical axis.
      int fb[4];
      double pref[2];
      for (int d = 0; d < nd; ++d) {
        const int axis = d + (d >= skip);
        const int b = 3 - sh.i - axis;
        fb[2 * d] = b;
        fb[2 * d + 1] = d;
        pref[d] = trw * sh.s / (2.0 * q) * (2.0 / kC) * levi(b, sh.i, axis);
      }
      if (us) add_onsite(xoo, fb, pref, nd, true, para_oo);
      add_onsite(y, fb, pref, nd, true, para);

      mark(res.t_other);
      if (us) {
        const c64* xo = xoo;
        parallel_for(dev, nkc * vs, [=] __device__(i64 i) { y[i] = y[i] + xo[i]; });  // xoo holds -P_occ s u
      }
      add_current(y, fb, pref, nd, true);
    }
  }

  mark(res.t_current);
  if (res.shifted_k || (us && rank == 0)) {
    // Biot-Savart on the GPU: B(G) = (4 pi / c) i G x j(G) / G^2, sigma_ab = -B_a(R).
    // Linear in the current: transform each rank's partial current locally, then
    // sum nine doubles per atom rather than nine per FFT point. G=0 stays zero
    // here; the sample-shape term uses the global susceptibility on rank zero.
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
      fft.forward(jg, 3);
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
  mark(res.t_other);
  if (opt.comm) {
    Comm& c = *opt.comm;
    const std::size_t n9 = static_cast<std::size_t>(9) * nat;
    std::vector<double> dsum;
    dsum.reserve(9 + 27 + 27 + 5 * n9 + 1);
    dsum.insert(dsum.end(), res.fsum, res.fsum + 9);
    for (auto& row : Q) dsum.insert(dsum.end(), row, row + 9);
    for (auto& row : Qv) dsum.insert(dsum.end(), row, row + 9);
    for (const auto* t : {&para, &para_oo, &para_lq, &res.dia, &res.bare})
      dsum.insert(dsum.end(), t->begin(), t->end());
    // Counts fit exactly in a double. Combine all the sums, then all the maxima.
    dsum.push_back(res.cg_rounds);
    c.allreduce(dsum);
    double maxima[] = {res.cg_residual, res.eig_residual, double(res.cg_iterations), double(res.eig_iterations)};
    c.allreduce(maxima, 4, Comm::Op::Max);
    if (c.rank() != 0) return res;
    auto it = dsum.begin();
    auto take = [&](double* dst, std::size_t cnt) {
      std::copy_n(it, cnt, dst);
      it += cnt;
    };
    take(res.fsum, 9);
    for (auto& row : Q) take(row, 9);
    for (auto& row : Qv) take(row, 9);
    for (auto* t : {&para, &para_oo, &para_lq, &res.dia, &res.bare}) take(t->data(), n9);
    res.cg_rounds = static_cast<int>(*it);
    res.cg_residual = maxima[0];
    res.eig_residual = maxima[1];
    res.cg_iterations = static_cast<int>(maxima[2]);
    res.eig_iterations = static_cast<int>(maxima[3]);
  }

  // ---- susceptibility and totals (rank 0 only) ----
  if (tr)
    for (int x = 0; x < 9; ++x) {
      Q[0][x] = Q[2][x];
      Qv[0][x] = Qv[2][x];
    }
  for (int x = 0; x < 9; ++x) {
    const double f = (x % 4 == 0) ? 1.0 : 2.0;  // (2 - delta_ab)
    res.chi_pgv[x] = f * (Q[2][x] - 2.0 * Q[1][x] + Q[0][x]) / (q * q);
    res.chi_vgv[x] = f * (Qv[2][x] - 2.0 * Qv[1][x] + Qv[0][x]) / (q * q);
    res.shape[x] = -1e6 * 8.0 * kPi / 3.0 * res.chi_pgv[x];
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
  return res;
}

}  // namespace ldft
