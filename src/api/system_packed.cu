// Several frames of one system solved as one: the blueprint's homogeneous-bucket packing.
//
// The frames share the cell, the atoms' species and order, the cutoff, the k-points and the bands, so they
// share the plane-wave basis, the grids and their transforms. Each frame is a channel of one Hamiltonian
// (as the spins of a polarised calculation are): channel f holds frame f's potential, and the projector
// table holds a block of k-points per frame (NonlocalProjectors::set_channels), so that one strided batched
// product applies every frame's projectors, one batch of transforms every frame's local potential, one
// LOBPCG solve all frames' bands and one pass all frames' densities. What is a frame's own is small and
// stays per frame: its ionic fields, its exchange-correlation and Hartree potential, its occupations (its
// own Fermi level), its mixer, its energy and forces.
//
// Norm-conserving data sets, one spin, complex wavefunctions (real_gamma = 0 at Gamma), no symmetry, no
// Hubbard term; double precision. The SCF follows ScfDriver's rules in their plain form: atomic starting
// densities, Anderson mixing per frame with the automatic Kerker choice, eigensolver tolerances from the
// density error; tau is taken from the previous step's wavefunctions (not mixed).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

#include "api/system.hpp"
#include "core/parallel_for.cuh"
#include "derived/forces.hpp"
#include "solvers/lobpcg.hpp"

namespace ldft {

std::vector<PackedLabel> System::label_packed(const std::vector<std::vector<Vec3>>& frames, bool want_forces) {
  LDFT_REQUIRE(committed(), "label_packed: commit the system first");
  LDFT_REQUIRE(!comm, "label_packed: one GPU");
  LDFT_REQUIRE(!gamma_real && ham && nonlocal && density, "label_packed: complex wavefunctions (real_gamma = 0)");
  LDFT_REQUIRE(!ultrasoft && !hubbard && params.nspin == 1, "label_packed: norm-conserving, one spin, no Hubbard term");
  LDFT_REQUIRE(symmetry.nops() <= 1, "label_packed: without symmetry (symmetry = False)");
  LDFT_REQUIRE(resident_waves(), "label_packed: not with k-point windows or streamed wavefunctions");
  LDFT_REQUIRE(params.coulomb_truncation == "none" && params.dipole_correction == 0 && params.dipole_eamp == 0.0,
               "label_packed: not implemented with slab electrostatics (dipole_correction, dipole_eamp, or "
               "coulomb_truncation='2d')");
  const int F = static_cast<int>(frames.size());
  LDFT_REQUIRE(F >= 1, "label_packed: no frames");
  for (const auto& fr : frames) LDFT_REQUIRE(static_cast<int>(fr.size()) == natoms(), "label_packed: a frame has other atoms");
  const ScfOptions& opt = params.scf;
  const Smearing smear = smearing_from_name(params.smearing);
  const PwBasis& wb = nonlocal->basis();
  const int nk = wb.nk(), nb = nbands, npw = wb.npw_pad();
  const i64 n = grid->nfft();
  const int ng = grid->ng();
  const double dvol = lat.volume() / static_cast<double>(n);
  const bool mgga = potential->xc().needs_tau();

  ArenaScope scope(dev->arena());
  Arena& ar = dev->arena();
  // per frame: atoms, ionic fields, potential, mixer
  std::vector<std::unique_ptr<AtomList>> at(F);
  std::vector<std::unique_ptr<IonicFields>> io(F);
  std::vector<std::unique_ptr<EffectivePotential>> po(F);
  std::vector<std::unique_ptr<Mixer>> mx(F);
  std::vector<const AtomList*> views(F);
  std::vector<double> ewald(F);
  MixerOptions mix_opt = opt.mixer;
  mix_opt.diel_eps = 0.0;
  {
    const auto& q2 = grid->basis().rho_sphere().q2;
    const double gmin = q2.size() > 1 ? std::sqrt(q2[1]) : 1e300;
    mix_opt = resolve_mixer(mix_opt, gmin, smear == Smearing::None, 0.0);
  }
  for (int f = 0; f < F; ++f) {
    at[f] = std::make_unique<AtomList>(*dev, lat, atom_species, frames[f]);
    views[f] = at[f].get();
    io[f] = std::make_unique<IonicFields>(*dev, *grid, *tables);
    io[f]->set_core_tau(params.mgga_core_tau != 0);
    io[f]->update(*at[f]);
    po[f] = std::make_unique<EffectivePotential>(*dev, *grid, *io[f], xc_id, 1);
    po[f]->xc().set_vtau_floor(params.mgga_vtau_floor < -1e10 ? -1e300 : params.mgga_vtau_floor);
    po[f]->xc().set_alpha_reg(params.mgga_alpha_reg > 0);
    mx[f] = std::make_unique<Mixer>(*dev, grid->basis(), 1, mix_opt);
    ewald[f] = io[f]->ewald(*at[f]).energy;
  }
  // the packed operators
  NonlocalProjectors nlp(*dev, wb, *tables, species, *at[0], false, 1);
  nlp.set_channels(F);
  nlp.update_channels(views);
  Hamiltonian hp(*dev, *wfft, nlp, F);
  hp.set_tau_form(params.tau_gradient_form == 0);
  DensityBuilder dp(*dev, *wfft, F);
  dp.set_tau_form(params.tau_gradient_form == 0);
  WaveBlocks blocks(*dev, static_cast<i64>(F) * nk * nb * npw);
  Lobpcg<double> solver(*dev, hp, nb, blocks);

  double* rho_in = ar.alloc<double>(F * n);
  double* rho_out = ar.alloc<double>(F * n);
  double* veff = ar.alloc<double>(F * n);
  double* tau_out = mgga ? ar.alloc_zero<double>(F * n) : nullptr;
  double* vtau = mgga ? ar.alloc_zero<double>(F * n) : nullptr;
  double* tau_in = mgga ? ar.alloc_zero<double>(F * n) : nullptr;  // the tau behind vtau (the last output)
  bool have_tau = false;
  c64* xin = ar.alloc<c64>(ng);
  c64* xout = ar.alloc<c64>(ng);
  double* d_w = ar.alloc<double>(static_cast<i64>(F) * nk * nb);
  // starting densities: the atomic superpositions, scaled to the electron count
  for (int f = 0; f < F; ++f) {
    double* r = rho_in + f * n;
    grid->g_to_r(io[f]->rho_atom_g(), r);
    const auto s = reduce_sum<1>(*dev, n, [=] __device__(i64 i, double* acc) {
      r[i] = r[i] > 0.0 ? r[i] : 0.0;
      acc[0] += r[i];
    });
    const double scale = nelec / (s[0] * dvol);
    parallel_for(*dev, n, [=] __device__(i64 i) { r[i] *= scale; });
    po[f]->compute(r, veff + f * n, nullptr, mgga ? vtau + f * n : nullptr);
  }
  solver.randomize(opt.seed);

  std::vector<PackedLabel> out(F);
  std::vector<double> e_prev(F, 1e300), err(F, 1.0), w(static_cast<std::size_t>(F) * nk * nb);
  std::vector<double> eig_weight;
  std::vector<Occupations> occ(F);
  int it = 0, repeats = 0;
  bool all = false;
  // A frame that has converged is done: its potential stays, its bands weigh nothing in the eigensolver's
  // tests and leave its search block (shrink), and its energy is not evaluated again.
  std::vector<char> done(F, 0);
  bool any_done = false;
  bool fractional = false;  // a partly filled band in a frame still running (ScfDriver: no shrink then)
  auto worst_active = [&]() {
    double v = 0.0;
    for (int f = 0; f < F; ++f)
      if (!done[f]) v = std::max(v, err[f]);
    return v;
  };
  for (it = 1; it <= opt.max_iter && !all; ++it) {
    hp.set_potential(veff, vtau);
    EigenOptions eo;
    eo.max_iter = it == 1 ? 2 * opt.eig_iter : opt.eig_iter;
    const double worst = worst_active();
    // (ScfDriver's rule: the narrower search block with integer occupations; and for the frames done)
    eo.shrink = !eig_weight.empty() && (any_done || (!fractional && opt.shrink == 1) || opt.shrink == 2);
    eo.tol = it == 1 ? 1e-2 : std::min(1e-2, std::max(opt.eig_tol_floor, opt.eig_tol_factor * worst));
    if (!eig_weight.empty()) eo.weights = &eig_weight;
    if (opt.precond != 0 && (smear == Smearing::None || opt.precond == 2)) eo.precond_eta = opt.precond_eta;
    EigenResult er;
    for (int more = 0; more < 7; ++more) {  // (a first solve far from the eigenvectors: as ScfDriver)
      er = solver.solve(eo);
      if (it > 1 || er.max_residual <= 0.1) break;
    }
    // the forces are first order in the eigenvectors' error: their residual must come down too (ScfDriver)
    const double eig_needed = std::max(opt.eig_tol_floor, std::min(0.1 * std::sqrt(opt.etol), opt.rtol));
    const std::vector<double>& eps = solver.eigenvalues();
    eig_weight.assign(static_cast<std::size_t>(F) * nk * nb, 0.0);
    fractional = false;
    for (int f = 0; f < F; ++f) {
      const std::vector<double> ef(eps.begin() + static_cast<i64>(f) * nk * nb, eps.begin() + static_cast<i64>(f + 1) * nk * nb);
      occ[f] = compute_occupations(ef, kweight, 1, nb, nelec, smear, opt.width);
      for (int k = 0; k < nk; ++k)
        for (int b = 0; b < nb; ++b) {
          const std::size_t i = static_cast<std::size_t>(f) * nk * nb + static_cast<std::size_t>(k) * nb + b;
          w[i] = kweight[k] * occ[f].occ[static_cast<std::size_t>(k) * nb + b];
          const double o = occ[f].occ[static_cast<std::size_t>(k) * nb + b];
          eig_weight[i] = done[f] ? 0.0 : std::min(1.0, std::fabs(o) / 2.0);
          if (!done[f] && o > 1e-12 && o < 2.0 - 1e-12) fractional = true;
        }
    }
    dev->upload(d_w, w.data(), w.size() * sizeof(double));
    dp.build(solver.psi(), d_w, nb, rho_out, tau_out);
    all = true;
    for (int f = 0; f < F; ++f) {
      if (done[f]) continue;
      const double* ri = rho_in + f * n;
      const double* ro = rho_out + f * n;
      const double* vf = veff + f * n;
      const double* to = mgga ? tau_out + f * n : nullptr;
      const double* vt = mgga ? vtau + f * n : nullptr;
      const double* ti = have_tau ? tau_in + f * n : nullptr;
      const auto s = reduce_sum<4>(*dev, n, [=] __device__(i64 i, double* acc) {
        acc[0] += vf[i] * ro[i] + (vt ? vt[i] * to[i] : 0.0);
        acc[1] += fabs(ro[i] - ri[i]);
        acc[2] += ti ? fabs(to[i] - ti[i]) : 0.0;
        acc[3] += to ? fabs(to[i]) : 0.0;
      });
      err[f] = s[1] * dvol / nelec;
      // meta-GGAs: the wavefunctions' tau must also be that behind vtau (as ScfDriver's tau test)
      const double tau_err = !mgga ? 0.0 : (have_tau && s[3] > 0.0 ? s[2] / s[3] : 1.0);
      const PotentialEnergies en = po[f]->energies(ro, to);
      const double e = occ[f].band_energy - s[0] * dvol + en.local + en.hartree + en.xc + ewald[f] + occ[f].smearing_term;
      double eig_f = 0.0;  // this frame's weighted residual
      {
        const std::vector<double>& rn = solver.residual_norms();
        const std::size_t off = static_cast<std::size_t>(f) * nk * nb;
        for (std::size_t i = off; i < off + static_cast<std::size_t>(nk) * nb && i < rn.size(); ++i)
          eig_f = std::max(eig_f, eig_weight[i] * rn[i]);
        if (rn.size() < static_cast<std::size_t>(F) * nk * nb) eig_f = er.max_residual;
      }
      const bool conv = it > 1 && eig_f < eig_needed && err[f] < opt.rtol && tau_err < 10.0 * opt.rtol && std::fabs(e - e_prev[f]) < opt.etol * natoms();
      if (opt.verbose)
        std::printf("packed it %3d frame %2d  E = %.12f  drho = %8.2e  dtau = %8.2e  eig = %8.2e\n", it, f, e, err[f], tau_err,
                    eig_f);
      out[f].energy = e;
      out[f].rho_err = err[f];
      out[f].converged = conv;
      out[f].iterations = it;
      e_prev[f] = e;
      done[f] = conv ? 1 : 0;
      any_done = any_done || conv;
      all = all && conv;
    }
    if (all) break;
    if (mgga) {
      dev->copy(tau_in, tau_out, static_cast<std::size_t>(F) * n * sizeof(double));
      have_tau = true;
    }
    // the density error is the eigenvectors': solve further at this potential before anything is mixed
    // (ScfDriver's repeated steps, at most three in a row)
    const double worst_now = worst_active();
    const bool repeat = opt.eig_noise_ratio > 0.0 && repeats < 3 && er.max_residual > opt.eig_tol_floor &&
                        er.max_residual > opt.eig_noise_ratio * worst_now;
    repeats = repeat ? repeats + 1 : 0;
    for (int f = 0; f < F; ++f) {  // the next input densities and potentials
      if (done[f]) continue;
      double* ri = rho_in + f * n;
      if (!repeat) {
        grid->r_to_g(ri, xin);
        grid->r_to_g(rho_out + f * n, xout);
        mx[f]->mix(xin, xout, xin);
        grid->g_to_r(xin, ri);
      } else if (!mgga) {
        continue;
      }
      po[f]->compute(ri, veff + f * n, mgga ? tau_in + f * n : nullptr, mgga ? vtau + f * n : nullptr);
    }
  }
  last_packed_h_ = hp.napply();
  if (!want_forces) return out;
  // forces per frame, one at a time: one projector set moved from frame to frame, one Hamiltonian
  const c64* psi = solver.psi();
  NonlocalProjectors nl_f(*dev, wb, *tables, species, *at[0], false, 1);
  Hamiltonian h_f(*dev, *wfft, nl_f, 1);
  h_f.set_tau_form(params.tau_gradient_form == 0);
  for (int f = 0; f < F; ++f) {
    if (!out[f].converged) continue;
    ArenaScope fs(dev->arena());
    nl_f.update(*at[f]);
    h_f.set_potential(veff + f * n, mgga ? vtau + f * n : nullptr);
    Forces fo(*dev, *grid, *io[f], *po[f], h_f, *at[f], *tables);
    const ForceTerms t = fo.compute(psi + static_cast<i64>(f) * nk * nb * npw, d_w + static_cast<i64>(f) * nk * nb, nb,
                                    rho_out + f * n, mgga ? tau_out + f * n : nullptr);
    out[f].forces = t.total;
  }
  return out;
}

}  // namespace ldft
