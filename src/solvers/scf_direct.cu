// Layer 4 (solvers): direct minimisation of the Kohn-Sham energy over the occupied subspace (blueprint,
// Track 4: the Grassmann fallback for what density mixing does not converge). ScfOptions::direct_min.
//
// The variables are the occupied bands X of every channel (k-point and spin) with fixed weights
// w = w_k f. E(X) = sum w <x|T + V_nl|x> + E_loc + E_H + E_xc + E_Ewald with the density, tau and the
// potential of X itself: no input density and nothing mixed. Its gradient on the Grassmann manifold is
// G = H X - X (X^H H X), H the Hamiltonian of X's own potential; dE/dX* = w G.
//   - search direction: preconditioned conjugate gradients (Teter, Payne and Allan's function of the band's
//     kinetic energy; Polak-Ribiere with restarts), projected out of span X;
//   - X(l) = orth(X + l D), Cholesky QR of the ladder (column order: the span of the first j columns is
//     kept, which leaves the unoccupied columns of a channel with fewer occupied bands behind the others);
//   - the step from a parabola through E(0), dE/dl(0) = 2 Re sum w <D|G> and one trial E(l_t).
// Channels of a spin-polarised cell may hold different numbers of occupied bands: the block has the
// largest number, and the columns beyond a channel's own are masked (weight zero, no gradient, no step).
// DFT+U (norm-conserving): the occupation matrices n are those of X at every evaluation, E gains E_U(n) and
// H the Hubbard potential of n (dE_U / dX* = w V_U[n] X for projectors that do not depend on X).
// After the minimisation one eigensolve at the final potential makes the vectors eigenvectors again and
// gives the empty bands; the SCF's state (density, tau, potential, weights) is that of the result.
#include "solvers/scf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

void ScfDriver::direct_minimize(const ScfOptions& opt, ScfResult& res) {
  ScopedTimer timer(dev_, "direct minimisation");
  LDFT_REQUIRE(!aug_ && opt.smearing == Smearing::None,
               "direct minimisation: norm-conserving data sets with fixed occupations only");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nspin = nspin_;
  const int nks = ham_.nks(), nk = ham_.basis().nk(), nb = davidson_.nband();
  const int npw = ham_.basis().npw_pad();
  const bool real = ham_.basis().gamma_half();
  const double vol = grid_.basis().lattice().volume();
  const double dvol = vol / static_cast<double>(n);
  const int natoms = atoms_.natoms();
  const bool mgga = tau_out_ != nullptr;
  const double* kin = ham_.basis().d_kin();

  // the occupations of the last step, fixed: per channel the leading bands with nonzero weight
  std::vector<double> wt(static_cast<std::size_t>(nks) * nb);
  dev_.download(wt.data(), d_weight_, wt.size() * sizeof(double));
  std::vector<int> nocc(nks, 0);
  for (int ks = 0; ks < nks; ++ks)
    for (int b = 0; b < nb; ++b)
      if (wt[static_cast<std::size_t>(ks) * nb + b] != 0.0) nocc[ks] = b + 1;
  const int m = *std::max_element(nocc.begin(), nocc.end());
  if (m == 0) return;
  const i64 sx = static_cast<i64>(m) * npw, len = nks * sx, sg = static_cast<i64>(m) * m, nvec = static_cast<i64>(nks) * m;

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  c64* x = ar.alloc<c64>(len);   // the current vectors
  c64* g = ar.alloc<c64>(len);   // H X, then the gradient G
  c64* kg = ar.alloc<c64>(len);  // the preconditioned gradient (of the last iteration until replaced)
  c64* d = ar.alloc<c64>(len);   // the search direction
  c64* xt = ar.alloc<c64>(len);  // a trial point
  c64* gram = ar.alloc<c64>(nks * sg);
  double* dw = ar.alloc<double>(nvec);    // weights w_k f of the block's columns (0 where masked)
  double* dmask = ar.alloc<double>(nvec);  // 1 for the occupied columns
  double* dek = ar.alloc<double>(nvec);    // the columns' kinetic energies (preconditioner)
  double* dg2 = ar.alloc<double>(nvec);    // |G| per column
  c64* comp = ar.alloc<c64>(static_cast<i64>(nspin) * ng);
  double* tmp = ar.alloc<double>(2 * n);
  {
    std::vector<double> w(nvec, 0.0), mask(nvec, 0.0);
    for (int ks = 0; ks < nks; ++ks)
      for (int b = 0; b < nocc[ks]; ++b) {
        w[static_cast<std::size_t>(ks) * m + b] = wt[static_cast<std::size_t>(ks) * nb + b];
        mask[static_cast<std::size_t>(ks) * m + b] = 1.0;
      }
    dev_.upload(dw, w.data(), w.size() * sizeof(double));
    dev_.upload(dmask, mask.data(), mask.size() * sizeof(double));
  }
  const c64* psi = davidson_.psi();
  const i64 sp = static_cast<i64>(nb) * npw;
  parallel_for(dev_, len, [=] __device__(i64 i) { x[i] = psi[(i / sx) * sp + i % sx]; });
  orthonormalize(dev_, x, nks, m, npw, real);

  const bool symmetrize = symmetrizer_ && !symmetrizer_->trivial();
  // a density (or tau) of the irreducible channels completed by the crystal's operations
  auto symmetrize_field = [&](double* f) {
    if (nspin == 1) {
      grid_.r_to_g(f, comp);
      symmetrizer_->apply(comp, 1);
      grid_.g_to_r(comp, f);
      return;
    }
    parallel_for(dev_, n, [=] __device__(i64 i) {
      tmp[i] = f[i] + f[n + i];
      tmp[n + i] = f[i] - f[n + i];
    });
    grid_.r_to_g(tmp, comp);
    grid_.r_to_g(tmp + n, comp + ng);
    symmetrizer_->apply(comp, 2);
    grid_.g_to_r(comp, tmp);
    grid_.g_to_r(comp + ng, tmp + n);
    parallel_for(dev_, n, [=] __device__(i64 i) {
      f[i] = 0.5 * (tmp[i] + tmp[n + i]);
      f[n + i] = 0.5 * (tmp[i] - tmp[n + i]);
    });
  };
  // the density and tau of vectors y into rho_out_ / tau_out_, and their Hubbard occupations into ns
  std::vector<double> ns;
  auto density_of = [&](const c64* y) {
    density_.build(y, dw, m, rho_out_, tau_out_, -1);
    if (hubbard_) {
      hubbard_->occupations(y, dw, m, ns);
      hubbard_->symmetrize(ns);
    }
    if (symmetrize) {
      symmetrize_field(rho_out_);
      if (mgga) symmetrize_field(tau_out_);
    }
  };
  // E(y) from its density (rho_out_, tau_out_ built): sum w <y|T + V_nl|y> + the density's terms
  PotentialEnergies en_last;
  auto energy_of = [&](const c64* y, const PotentialEnergies& en) {
    return ham_.kinetic_nonlocal_energy(y, dw, m) + en.local + en.hartree + en.xc + en.dipole + en.environment + res.e_ewald +
           (hubbard_ ? hubbard_->energy(ns) : 0.0);
  };
  // sum_ks sum_b w Re <a_b|c_b> (with mask: the masked columns' weights are zero)
  auto wdot = [&](const c64* a, const c64* c, const double* weight) {
    wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, a, npw, sx, c, npw, sx, c64{0, 0}, gram, m, sg, nks);
    const c64* gm = gram;
    const i64 mm = m;
    return reduce_sum<1>(dev_, nvec, [=] __device__(i64 v, double* acc) {
      const i64 ks = v / mm, b = v % mm;
      acc[0] += weight[v] * gm[ks * mm * mm + b * mm + b].re;
    })[0];
  };
  // out <- out - X (X^H out) with the rows of the occupied columns only, and the masked columns zeroed
  auto project = [&](c64* out) {
    wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, x, npw, sx, out, npw, sx, c64{0, 0}, gram, m, sg, nks);
    c64* gm = gram;
    const double* mk = dmask;
    const i64 mm = m;
    parallel_for(dev_, nks * sg, [=] __device__(i64 i) {
      const i64 ks = i / (mm * mm), r = i % mm;  // column-major: row r
      gm[i] = gm[i] * mk[ks * mm + r];
    });
    wave_gemm(dev_, real, 'N', 'N', npw, m, m, c64{-1, 0}, x, npw, sx, gram, m, sg, c64{1, 0}, out, npw, sx, nks);
    parallel_for(dev_, len, [=] __device__(i64 i) { out[i] = out[i] * mk[i / npw]; });
  };
  // at X: density, potential, H X, the gradient G = H X - X (X^H H X) (occupied block) and its norms;
  // returns E(X)
  auto evaluate = [&]() {
    density_of(x);
    en_last = potential_.compute(rho_out_, veff_, mgga ? tau_out_ : nullptr, mgga ? vtau_ : nullptr);
    ham_.set_potential(veff_, vtau_);
    if (hubbard_) hubbard_->set_potential(ns);
    const double e = energy_of(x, en_last);
    ham_.apply(x, g, m);
    project(g);
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 q) {
      const double re = g[v * npw + q].re, im = g[v * npw + q].im;
      return re * re + im * im;
    }, dg2);
    return e;
  };
  auto max_residual = [&]() {
    std::vector<double> h(nvec);
    dev_.download(h.data(), dg2, nvec * sizeof(double));
    double r = 0.0;
    for (double v : h) r = std::max(r, std::sqrt(v));
    return r;
  };
  // kg = K G (Teter, Payne and Allan), out of span X
  auto precondition = [&]() {
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 q) {
      const int ik = static_cast<int>((v / m) % nk);
      const double t = kin[static_cast<i64>(ik) * npw + q];
      const double re = x[v * npw + q].re, im = x[v * npw + q].im;
      return t < 1e29 ? t * (re * re + im * im) : 0.0;
    }, dek);
    const double* ek = dek;
    parallel_for(dev_, len, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const int q = static_cast<int>(i % npw);
      const int ik = static_cast<int>((v / m) % nk);
      const double e0 = ek[v] > 1e-12 ? ek[v] : 1.0;
      const double t = kin[static_cast<i64>(ik) * npw + q];
      const double xk = t / (1.5 * e0);
      const double pp = 27.0 + xk * (18.0 + xk * (12.0 + 8.0 * xk));
      const double pre = t < 1e29 ? pp / (pp + 16.0 * xk * xk * xk * xk) : 0.0;
      kg[i] = g[i] * pre;
    });
    project(kg);
  };
  // y = orth(X + l D)
  auto step_to = [&](double l, c64* y) {
    parallel_for(dev_, len, [=] __device__(i64 i) { y[i] = x[i] + d[i] * l; });
    orthonormalize(dev_, y, nks, m, npw, real);
  };

  const double eig_needed = std::max(opt.eig_tol_floor, std::min(0.1 * std::sqrt(opt.etol), opt.rtol));
  // The gradient the minimisation runs to. The density error of a gradient G is about |G| / gap; the
  // self-consistency test after the minimisation measures it.
  const double g_tol = std::max(opt.eig_tol_floor, 0.01 * opt.rtol);
  const double e_round = 1e-13;  // energy changes below this times |E| are taken as rounding
  double e = evaluate();
  double rmax = max_residual();
  double gkg_old = 0.0, lambda = 0.5, de = 0.0;
  bool have_d = false;
  int it = 0, done = 0;  // done: the iterations completed (one energy each in energy_history)
  for (it = 1; it <= opt.direct_min_iter; ++it) {
    // the direction: -K G + beta D (Polak-Ribiere, restarted every 20 iterations and when it is no descent)
    const double g_kgold = have_d ? wdot(g, kg, dw) : 0.0;
    precondition();
    const double gkg = wdot(g, kg, dw);
    double beta = have_d && gkg_old > 0.0 && it % 20 != 1 ? std::max(0.0, (gkg - g_kgold) / gkg_old) : 0.0;
    auto steepest = [&]() {
      const c64* kk = kg;
      c64* dd = d;
      parallel_for(dev_, len, [=] __device__(i64 i) { dd[i] = kk[i] * -1.0; });
    };
    if (beta > 0.0) {
      project(d);  // the last direction moved into the tangent space at X
      const double bb = beta;
      const c64* kk = kg;
      c64* dd = d;
      parallel_for(dev_, len, [=] __device__(i64 i) { dd[i] = dd[i] * bb - kk[i]; });
    } else {
      steepest();
    }
    double slope = 2.0 * wdot(d, g, dw);
    if (!(slope < 0.0) && beta > 0.0) {
      steepest();
      slope = 2.0 * wdot(d, g, dw);
      beta = 0.0;
    }
    if (!(slope < 0.0)) break;  // (no descent left: the gradient is the rounding's)
    gkg_old = gkg;
    have_d = true;
    // The trial point, with its gradient. The step is the secant's zero of the directional derivative
    // dE/dl = 2 Re sum w <D|G(l)>: gradients keep their digits where the energy's changes are rounding
    // (|G| 1e-8 changes E by 1e-16 relative; an energy parabola stalled there).
    const double e_prev = e;
    const double lt = lambda;
    step_to(lt, xt);
    std::swap(x, xt);  // x = X(lt), xt = this iteration's start
    const double et = evaluate();
    const double slope_t = 2.0 * wdot(d, g, dw);
    const double curv = (slope_t - slope) / lt;
    double ls = curv > 0.0 ? -slope / curv : 4.0 * lt;
    ls = std::min(ls, 4.0 * lt);
    e = et;
    if (std::fabs(ls - lt) >= 0.1 * lt) {
      std::swap(x, xt);  // back to the start
      step_to(ls, xt);
      std::swap(x, xt);
      e = evaluate();
      if (e > et + e_round * std::fabs(et)) {
        // the secant's step came out higher than the trial point: take that one
        std::swap(x, xt);
        step_to(lt, xt);
        std::swap(x, xt);
        e = evaluate();
        ls = lt;
      }
    }
    // neither lowered the energy (a direction far from the parabola's range): shorter steps from the start,
    // then the next direction a steepest-descent one
    for (int back = 0; back < 4 && e > e_prev + e_round * std::fabs(e_prev); ++back) {
      std::swap(x, xt);  // x = this iteration's start
      ls *= 0.25;
      step_to(ls, xt);
      std::swap(x, xt);
      e = evaluate();
    }
    if (e > e_prev + e_round * std::fabs(e_prev)) have_d = false;
    lambda = std::clamp(ls, 0.05, 20.0);
    rmax = max_residual();
    res.energy_history.push_back(e);
    ++done;
    de = e - e_prev;
    if (opt.verbose)
      std::printf("dmin %3d  E = %.12f  dE = %9.2e  |G| = %8.2e  step %.3f (trial %.3f)  beta %.2f\n", it, e, de, rmax, ls,
                  lt, beta);
    if (std::fabs(de) < opt.etol * natoms && rmax < g_tol) break;
  }
  res.direct_iterations = done;
  res.iterations += res.direct_iterations;

  // back into the solver's vectors, then one eigensolve at the final potential: eigenvectors, eigenvalues
  // and the empty bands (the occupied span is kept: the solver's start orthonormalises in column order)
  // (rho_in_ / tau_in_: the density and tau of X, whose potential the eigensolve takes)
  dev_.copy(rho_in_, rho_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  if (mgga) dev_.copy(tau_in_, tau_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  c64* pw = davidson_.psi();
  const c64* xs = x;
  parallel_for(dev_, len, [=] __device__(i64 i) { pw[(i / sx) * sp + i % sx] = xs[i]; });
  // A solver that carries H psi between solves must drop it; the empty columns are no longer orthogonal
  // to the new occupied ones (Cholesky QR in column order keeps the occupied spans). Without this a
  // second SCF on the same system, whose steps ran in double precision, ended its eigensolve at a
  // residual of 5e-3 (Si8).
  if (!davidson_.vectors_changed()) orthonormalize(dev_, pw, nks, nb, npw, real);
  EigenOptions dopt;
  dopt.max_iter = 40;
  dopt.tol = eig_needed;
  // (the occupied bands and the lowest empty one of every channel: the gap)
  std::vector<double> eig_weight(static_cast<std::size_t>(nks) * nb, 0.0);
  for (int ks = 0; ks < nks; ++ks)
    for (int b = 0; b < std::min(nb, nocc[ks] + 1); ++b) eig_weight[static_cast<std::size_t>(ks) * nb + b] = 1.0;
  dopt.weights = &eig_weight;
  const EigenResult dres = davidson_.solve(dopt);
  const std::vector<double>& eps = davidson_.eigenvalues();
  // the state the forces and stress take: the density, tau and potential of the final vectors
  density_.build(davidson_.psi(), d_weight_, nb, rho_out_, tau_out_, -1);
  double e_u = 0.0;
  if (hubbard_) {
    // the occupations of the eigenvectors: the Hubbard potential the forces and stress take
    std::vector<double> ns_x = ns;
    hubbard_->occupations(davidson_.psi(), d_weight_, nb, ns);
    hubbard_->symmetrize(ns);
    e_u = hubbard_->energy(ns);
    double err = 0.0;
    for (std::size_t i = 0; i < ns.size(); ++i) err = std::max(err, std::fabs(ns[i] - ns_x[i]));
    res.hubbard_err = err;
    res.hubbard_ns = ns;
    res.e_hubbard = e_u;
    hubbard_->set_potential(ns);
  }
  if (symmetrize) {
    symmetrize_field(rho_out_);
    if (mgga) symmetrize_field(tau_out_);
  }
  // the SCF's residual: int |rho_out - rho_in| / N with rho_out from the eigenvectors of rho_in's
  // potential (and tau's, relative)
  {
    const double* ri = rho_in_;
    const double* ro = rho_out_;
    const double* ti = tau_in_;
    const double* to = tau_out_;
    const auto sums = reduce_sum<3>(dev_, nspin * n, [=] __device__(i64 i, double* acc) {
      acc[0] += fabs(ro[i] - ri[i]);
      if (mgga) {
        acc[1] += fabs(to[i] - ti[i]);
        acc[2] += to[i];
      }
    });
    res.rho_err = sums[0] * dvol / nelec_;
    res.tau_err = mgga && sums[2] > 0.0 ? sums[1] / sums[2] : 0.0;
  }
  const PotentialEnergies en = potential_.compute(rho_out_, veff_, mgga ? tau_out_ : nullptr, mgga ? vtau_ : nullptr);
  ham_.set_potential(veff_, vtau_);
  dev_.copy(rho_in_, rho_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  if (mgga) dev_.copy(tau_in_, tau_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  const double e_one = ham_.kinetic_nonlocal_energy(davidson_.psi(), d_weight_, nb) + en.local;
  res.e_one = e_one;
  res.e_hartree = en.hartree;
  res.e_xc = en.xc;
  res.e_local = en.local;
  res.e_dipole = en.dipole;
  res.energy = e_one + en.hartree + en.xc + en.dipole + en.environment + res.e_ewald + e_u;
  res.de = std::fabs(res.energy - e) > std::fabs(de) ? res.energy - e : de;
  res.e_band = 0.0;
  for (int ks = 0; ks < nks; ++ks)
    for (int b = 0; b < nb; ++b) res.e_band += wt[static_cast<std::size_t>(ks) * nb + b] * eps[static_cast<std::size_t>(ks) * nb + b];
  res.eigenvalues = eps;
  {
    const Occupations occ_f =
        compute_occupations(eps, ham_.basis().kweight(), nspin, nb, nelec_, opt.smearing, opt.width, opt.fixed_moment);
    res.fermi = occ_f.fermi;
    res.fermi_spin = occ_f.fermi_spin;
  }
  res.eig_residual = dres.max_residual;
  if (done > 0) res.energy_history.back() = res.energy;  // (one entry per iteration, the last the final state's)
  // converged by the SCF's own tests: the energy change, the density's residual, tau's
  res.converged = std::fabs(res.de) < opt.etol * natoms && res.rho_err < opt.rtol &&
                  (!mgga || !opt.mix_tau || res.tau_err < 10.0 * opt.rtol);
  if (nspin == 2) {
    const double* r = rho_out_;
    const auto ms = reduce_sum<2>(dev_, n, [=] __device__(i64 i, double* acc) {
      acc[0] += r[i] - r[n + i];
      acc[1] += fabs(r[i] - r[n + i]);
    });
    res.magnetization = ms[0] * dvol;
    res.abs_magnetization = ms[1] * dvol;
  }
  finalize_slab_outputs(rho_out_, res);
  if (opt.verbose)
    std::printf("dmin done: %s after %d iterations, E = %.12f, drho = %.2e, final eigensolve residual %.2e\n",
                res.converged ? "converged" : "not converged", res.direct_iterations, res.energy, res.rho_err,
                dres.max_residual);
}

}  // namespace ldft
