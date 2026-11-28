#include "solvers/scf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "core/parallel_for.cuh"
#include "operators/ewald.hpp"

namespace ldft {

ScfDriver::ScfDriver(Device& dev, RhoGrid& grid, IonicFields& ions, EffectivePotential& potential, Hamiltonian& ham,
                     DensityBuilder& density, Eigensolver& davidson, const AtomList& atoms, const SpeciesTables& tables,
                     double nelec, DensitySymmetrizer* symmetrizer, EigensolverT<float>* solver32,
                     std::function<void()> promote, HubbardU* hubbard)
    : dev_(dev),
      grid_(grid),
      ions_(ions),
      potential_(potential),
      ham_(ham),
      density_(density),
      davidson_(davidson),
      atoms_(atoms),
      tables_(tables),
      nelec_(nelec),
      symmetrizer_(symmetrizer),
      solver32_(solver32),
      promote_(std::move(promote)),
      hubbard_(hubbard),
      nspin_(potential.nspin()) {
  Arena& ar = dev.arena();
  const i64 n = grid.nfft();
  rho_in_ = ar.alloc_zero<double>(nspin_ * n);
  rho_out_ = ar.alloc_zero<double>(nspin_ * n);
  veff_ = ar.alloc_zero<double>(nspin_ * n);
  d_weight_ = ar.alloc_zero<double>(static_cast<i64>(ham.nks()) * davidson.nband());
  if (potential.xc().needs_tau()) {
    tau_in_ = ar.alloc_zero<double>(nspin_ * n);
    tau_out_ = ar.alloc_zero<double>(nspin_ * n);
    vtau_ = ar.alloc_zero<double>(nspin_ * n);
  }
}

void ScfDriver::starting_density(const ScfOptions& opt) {
  // superposition of atomic densities, split between the spin channels by the species' starting
  // magnetisation and scaled to the electron count
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nsp = tables_.nspecies(), nspin = nspin_;
  ArenaScope scope(dev_.arena());
  c64* g = dev_.arena().alloc<c64>(ng);
  double total = 0.0;
  for (int s = 0; s < nspin; ++s) {
    std::vector<double> w(nsp, 1.0);
    if (nspin == 2)
      for (int i = 0; i < nsp; ++i) {
        const double m = i < static_cast<int>(opt.start_mag.size()) ? opt.start_mag[i] : 0.0;
        w[i] = 0.5 * (1.0 + (s == 0 ? m : -m));
      }
    ions_.atomic_density(atoms_, w, g);
    double* r = rho_in_ + s * n;
    grid_.g_to_r(g, r);
    // atomic tables can ring slightly negative on coarse grids
    const auto sum = reduce_sum<1>(dev_, n, [=] __device__(i64 i, double* acc) {
      if (r[i] < 0.0) r[i] = 0.0;
      acc[0] += r[i];
    });
    total += sum[0];
  }
  const double dvol = grid_.basis().lattice().volume() / static_cast<double>(n);
  LDFT_REQUIRE(total > 0.0, "starting density is empty");
  const double scale = nelec_ / (total * dvol);
  double* rho = rho_in_;
  parallel_for(dev_, nspin * n, [=] __device__(i64 i) { rho[i] *= scale; });
}

ScfResult ScfDriver::run(const ScfOptions& opt) {
  ScopedTimer total_timer(dev_, "SCF total");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nspin = nspin_;
  const int nks = ham_.nks(), nk = ham_.basis().nk(), nb = davidson_.nband();
  const double vol = grid_.basis().lattice().volume();
  const double dvol = vol / static_cast<double>(n);
  const int natoms = atoms_.natoms();
  ScfResult res;

  std::vector<double> z(natoms);
  for (int a = 0; a < natoms; ++a) z[a] = tables_.zval(atoms_.species()[a]);
  res.e_ewald = Ewald::compute(grid_.basis().lattice(), atoms_.cart(), z).energy;

  starting_density(opt);
  // Precision schedule: single-precision wavefunctions while the density is far from self-consistent,
  // double precision for the rest. Convergence is only ever declared in double precision.
  bool single = solver32_ != nullptr && opt.mixed_precision;
  if (!have_waves_) {
    if (single) solver32_->randomize(opt.seed);
    else davidson_.randomize(opt.seed);
    have_waves_ = true;
    waves_single_ = single;
  } else if (single && !waves_single_) {
    single = false;  // vectors of an earlier run are already in double precision
  }

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  Mixer mixer(dev_, grid_.basis(), nspin, opt.mixer);
  c64* x_in = ar.alloc<c64>(static_cast<i64>(nspin) * ng);
  c64* x_out = ar.alloc<c64>(static_cast<i64>(nspin) * ng);
  double* tmp = ar.alloc<double>(2 * n);
  double *rho_in = rho_in_, *rho_out = rho_out_, *veff = veff_;
  const bool mgga = tau_out_ != nullptr;
  double *tau_in = tau_in_, *tau_out = tau_out_, *vtau = vtau_;
  c64* x_tau = mgga ? ar.alloc<c64>(static_cast<i64>(nspin) * ng) : nullptr;
  bool have_tau = false;  // tau_in holds the kinetic energy density of wavefunctions
  // LDOS preconditioning of the mixing: the local density of states at the Fermi level, every step
  bool ldos = opt.mixer.ldos == 1;
  if (opt.mixer.ldos < 0) {
    // automatic: only cells with long wavelengths can slosh (the sphere is sorted: entry 1 is the shortest G)
    const std::vector<double>& q2 = grid_.basis().rho_sphere().q2;
    ldos = q2.size() > 1 && std::sqrt(q2[1]) < opt.mixer.ldos_gmin;
  }
  ldos = ldos && opt.smearing != Smearing::None;
  double* ldos_spin = ldos ? ar.alloc<double>(static_cast<i64>(nspin) * n) : nullptr;
  double* d_wdos = ldos ? ar.alloc<double>(static_cast<i64>(nks) * nb) : nullptr;
  std::vector<double> wdos(ldos ? static_cast<std::size_t>(nks) * nb : 0);
  // DFT+U: the occupations the Hubbard potential is made from, and those of the output wavefunctions
  std::vector<double> ns_in, ns_out;
  if (hubbard_) ns_in = hubbard_->starting_occupations(opt.start_mag);

  // (charge, magnetisation) on the sphere from spin densities on the grid, and back
  auto to_components = [&](const double* rho, c64* x) {
    if (nspin == 1) {
      grid_.r_to_g(rho, x);
      return;
    }
    parallel_for(dev_, n, [=] __device__(i64 i) {
      tmp[i] = rho[i] + rho[n + i];
      tmp[n + i] = rho[i] - rho[n + i];
    });
    grid_.r_to_g(tmp, x);
    grid_.r_to_g(tmp + n, x + ng);
  };
  auto from_components = [&](const c64* x, double* rho) {
    if (nspin == 1) {
      grid_.g_to_r(x, rho);
      return;
    }
    grid_.g_to_r(x, tmp);
    grid_.g_to_r(x + ng, tmp + n);
    parallel_for(dev_, n, [=] __device__(i64 i) {
      rho[i] = 0.5 * (tmp[i] + tmp[n + i]);
      rho[n + i] = 0.5 * (tmp[i] - tmp[n + i]);
    });
  };

  const double g = 2.0 / nspin;
  // convergence weights of the eigensolver: the bands' occupations (relative), once they are known
  int nconv = std::min(nb, static_cast<int>(std::ceil(nelec_ / 2.0)) + 1);
  std::vector<double> eig_weight;
  double e_prev = 0.0, rho_err = 1.0, rho_err_prev = 1.0, rho_err_prev2 = 1.0;
  std::vector<double> weights(static_cast<std::size_t>(nks) * nb);
  const i64 napply0 = ham_.napply();

  for (int it = 1; it <= opt.max_iter; ++it) {
    potential_.compute(rho_in, veff, have_tau ? tau_in : nullptr, vtau);
    ham_.set_potential(veff, vtau);
    if (hubbard_) hubbard_->set_potential(ns_in);

    EigenOptions dopt;
    dopt.nconv = nconv;
    if (!eig_weight.empty()) dopt.weights = &eig_weight;
    dopt.max_iter = it == 1 ? 2 * opt.eig_iter : opt.eig_iter;
    dopt.tol = it == 1 ? 1e-2 : std::min(1e-2, std::max(opt.eig_tol_floor, opt.eig_tol_factor * rho_err));
    if (single) dopt.tol = std::max(dopt.tol, opt.fp32_eig_floor);
    const EigenResult dres = single ? solver32_->solve(dopt) : davidson_.solve(dopt);
    const std::vector<double>& eps = single ? solver32_->eigenvalues() : davidson_.eigenvalues();

    const Occupations occ =
        compute_occupations(eps, ham_.basis().kweight(), nspin, nb, nelec_, opt.smearing, opt.width);
    int top = 0;
    eig_weight.assign(static_cast<std::size_t>(nks) * nb, 0.0);
    for (int ks = 0; ks < nks; ++ks)
      for (int b = 0; b < nb; ++b) {
        weights[static_cast<std::size_t>(ks) * nb + b] = ham_.basis().kweight()[ks % nk] * occ.occ[ks * nb + b];
        // a band enters the density with its occupation: its residual counts in that proportion
        eig_weight[static_cast<std::size_t>(ks) * nb + b] = std::min(1.0, std::fabs(occ.occ[ks * nb + b]) / g);
        if (occ.occ[ks * nb + b] > 1e-9 * g) top = std::max(top, b + 1);
      }
    nconv = top;
    res.top_occupation = 0.0;
    for (int ks = 0; ks < nks; ++ks)  // Methfessel-Paxton tails are negative: the size counts
      res.top_occupation = std::max(res.top_occupation, std::fabs(occ.occ[ks * nb + nb - 1]) / g);
    dev_.upload(d_weight_, weights.data(), weights.size() * sizeof(double));
    if (single) density_.build(solver32_->psi(), d_weight_, nb, rho_out, tau_out);
    else density_.build(davidson_.psi(), d_weight_, nb, rho_out, tau_out);
    if (ldos) {
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nb; ++b)
          wdos[static_cast<std::size_t>(ks) * nb + b] = ham_.basis().kweight()[ks % nk] * occ.dos_weight[ks * nb + b];
      dev_.upload(d_wdos, wdos.data(), wdos.size() * sizeof(double));
      if (single) density_.build(solver32_->psi(), d_wdos, nb, ldos_spin);
      else density_.build(davidson_.psi(), d_wdos, nb, ldos_spin);
      if (nspin == 2) parallel_for(dev_, n, [=] __device__(i64 r) { ldos_spin[r] += ldos_spin[n + r]; });
      if (opt.mixer.ldos_model == 2) {
        const auto tot = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) { acc[0] += ldos_spin[r]; });
        const double mean = tot[0] / static_cast<double>(n);
        parallel_for(dev_, n, [=] __device__(i64 r) { ldos_spin[r] = mean; });
      }
      mixer.set_ldos(&grid_, ldos_spin);
    }
    double e_u = 0.0, vu_n = 0.0, ns_err = 0.0;
    if (hubbard_) {
      if (single) hubbard_->occupations(solver32_->psi(), d_weight_, nb, ns_out);
      else hubbard_->occupations(davidson_.psi(), d_weight_, nb, ns_out);
      hubbard_->symmetrize(ns_out);
      e_u = hubbard_->energy(ns_out);
      vu_n = hubbard_->potential_dot(ns_in, ns_out);
      for (std::size_t i = 0; i < ns_out.size(); ++i) ns_err = std::max(ns_err, std::fabs(ns_out[i] - ns_in[i]));
    }
    const bool symmetrize = symmetrizer_ && !symmetrizer_->trivial();
    if (symmetrize) {
      // the density of the irreducible k-points is completed by the crystal's operations
      to_components(rho_out, x_out);
      symmetrizer_->apply(x_out, nspin);
      from_components(x_out, rho_out);
      if (mgga) {
        to_components(tau_out, x_tau);
        symmetrizer_->apply(x_tau, nspin);
        from_components(x_tau, tau_out);
      }
    }

    const PotentialEnergies en = potential_.compute(rho_out, nullptr, tau_out, nullptr);
    const auto sums = reduce_sum<3>(dev_, nspin * n, [=] __device__(i64 i, double* acc) {
      acc[0] += veff[i] * rho_out[i];
      acc[1] += fabs(rho_out[i] - rho_in[i]);
      if (mgga) acc[2] += vtau[i] * tau_out[i];
    });
    const double vin_rho_out = (sums[0] + sums[2]) * dvol;
    rho_err_prev2 = rho_err_prev;
    rho_err_prev = rho_err;
    rho_err = sums[1] * dvol / nelec_;

    res.e_band = occ.band_energy;
    res.e_hartree = en.hartree;
    res.e_xc = en.xc;
    res.e_local = en.local;
    res.e_one = occ.band_energy - vin_rho_out - vu_n + en.local;
    res.smearing_term = occ.smearing_term;
    res.e_hubbard = e_u;
    res.hubbard_err = ns_err;
    res.hubbard_ns = ns_out;
    res.energy = res.e_one + en.hartree + en.xc + res.e_ewald + occ.smearing_term + e_u;
    res.fermi = occ.fermi;
    res.rho_err = rho_err;
    res.de = it > 1 ? res.energy - e_prev : 0.0;
    res.eig_residual = dres.max_residual;
    res.iterations = it;
    res.eigenvalues = eps;
    res.occupations = occ.occ;
    res.energy_history.push_back(res.energy);
    if (single) ++res.fp32_iterations;
    if (nspin == 2) {
      const auto ms = reduce_sum<2>(dev_, n, [=] __device__(i64 i, double* acc) {
        acc[0] += rho_out[i] - rho_out[n + i];
        acc[1] += fabs(rho_out[i] - rho_out[n + i]);
      });
      res.magnetization = ms[0] * dvol;
      res.abs_magnetization = ms[1] * dvol;
    }
    if (opt.verbose)
      std::printf("scf %3d  F = %.12f  dE = %9.2e  drho = %8.2e  eig = %8.2e (%d it)  nconv = %d  %s\n", it, res.energy,
                  res.de, rho_err, dres.max_residual, dres.iterations, nconv, single ? "single" : "double");

    // The energy is second order in the eigenvector error, the density and the forces first order: the
    // residual must come down with the density tolerance, not only with the energy tolerance.
    const double eig_needed = std::max(opt.eig_tol_floor, std::min(0.1 * std::sqrt(opt.etol), opt.rtol));
    if (!single && it > 1 && std::fabs(res.de) < opt.etol * natoms && rho_err < opt.rtol &&
        ns_err < 10.0 * opt.rtol && dres.max_residual < eig_needed) {
      res.converged = true;
      break;
    }
    e_prev = res.energy;

    to_components(rho_in, x_in);
    if (!symmetrize) to_components(rho_out, x_out);
    {
      ScopedTimer mix_timer(dev_, "mixing");
      if (hubbard_) mixer.mix(x_in, x_out, x_in, &ns_in, &ns_out, &ns_in);
      else mixer.mix(x_in, x_out, x_in);
    }
    if (opt.verbose && ldos) {
      double dos = 0.0;
      for (double v : wdos) dos += v;
      std::printf("         LDOS preconditioner: %d GMRES iterations, density of states at the Fermi level %.3f / Ha\n",
                  mixer.last_ldos_iterations(), dos);
    }
    from_components(x_in, rho_in);
    if (mgga) {
      dev_.copy(tau_in, tau_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
      have_tau = true;
    }

    if (single) {
      // leave single precision once the density error is in the range of its rounding, or when it
      // stops improving there
      const bool stalled = it >= 4 && rho_err > 0.7 * rho_err_prev2;
      if (rho_err < opt.fp32_until || stalled || it == opt.max_iter) {
        promote_();
        single = false;
        waves_single_ = false;
      }
    }
  }
  if (single) {
    promote_();
    waves_single_ = false;
  }
  res.h_applications = ham_.napply() - napply0;
  ham_.set_potential(veff_, vtau_);
  LDFT_REQUIRE(opt.smearing == Smearing::None || res.top_occupation <= opt.max_top_occupation,
               "too few bands: the highest of " << nb << " bands is filled to " << res.top_occupation
                   << " of its capacity at a k-point, so states above it would hold electrons as well and the "
                      "energy is wrong. Set nbands higher (or max_top_occupation, to accept it).");
  // forces and stress take the Hubbard potential of the output occupations (the derivative of E_U)
  if (hubbard_) hubbard_->set_potential(ns_out);
  return res;
}

}  // namespace ldft
