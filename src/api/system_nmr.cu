// System::nmr: NMR shielding tensors of the last SCF state (derived/nmr.hpp).
#include <algorithm>
#include <chrono>
#include <cmath>

#include "api/system.hpp"
#include "core/arena.hpp"
#include "core/error.hpp"

namespace ldft {

void System::nmr(const NmrOptions& opt) {
  const auto start = std::chrono::steady_clock::now();
  LDFT_REQUIRE(committed() && last_scf.iterations > 0, "run the SCF before asking for NMR shieldings");
  LDFT_REQUIRE(!kwindows && davidson, "NMR: wavefunctions of all k-points on the device");
  LDFT_REQUIRE(params.nspin == 1, "NMR: one spin");
  // The shifted Hamiltonians must describe the same operator as the ground state.
  LDFT_REQUIRE(scf_ham().hubbard() == nullptr, "NMR: DFT+U is not implemented");
  LDFT_REQUIRE(!scf_ham().has_tau() && !rs_proj, "NMR: no meta-GGA or real-space projectors");
  LDFT_REQUIRE(params.coulomb_truncation == "none" && params.dipole_correction == 0 && params.dipole_eamp == 0.0,
               "NMR: not implemented with slab electrostatics (dipole_correction, dipole_eamp, or "
               "coulomb_truncation='2d')");
  for (std::size_t is = 0; is < species.size(); ++is)
    LDFT_REQUIRE(species[is].has_gipaw, "NMR: species " << is << " has no GIPAW reconstruction in its data set");
  const int nocc = static_cast<int>(std::lround(nelec / 2.0));
  LDFT_REQUIRE(nocc > 0 && std::fabs(nelec - 2.0 * nocc) < 1e-8 && nocc < nbands,
               "NMR: a closed-shell insulator with empty bands above (" << nelec << " electrons, " << nbands
                                                                        << " bands)");
  // an insulator: the highest occupied band below the lowest empty one at every k-point (the projector on the
  // occupied states and the Sternheimer equations need the gap)
  {
    const int nkp = static_cast<int>(last_scf.eigenvalues.size()) / nbands;
    double homo = -1e300, lumo = 1e300;
    for (int k = 0; k < nkp; ++k) {
      homo = std::max(homo, last_scf.eigenvalues[static_cast<std::size_t>(k) * nbands + nocc - 1]);
      lumo = std::min(lumo, last_scf.eigenvalues[static_cast<std::size_t>(k) * nbands + nocc]);
    }
    LDFT_REQUIRE(lumo - homo > 1e-3, "NMR: no band gap (highest occupied " << homo << " Ha, lowest empty " << lumo
                                                                           << " Ha): insulators only");
  }
  // Species and cutoff are fixed at commit. Only the reconstruction options
  // and radial extent can change; rank threads share one immutable host table.
  LDFT_REQUIRE(opt.q > 0.0 && std::isfinite(opt.q), "NMR: q must be finite and positive");
  const double qmax = std::sqrt(2.0 * basis->ecut()) * 1.1 + 2.0 * opt.q;
  std::unique_ptr<GipawData> scratch;
  auto& data = params.table_cache ? gipaw_cache : scratch;
  if (!data || data->projector != opt.projector || data->rs_ratio != opt.rs_ratio || data->qmax < qmax)
    data = std::make_unique<GipawData>(species, opt.projector, opt.rs_ratio, qmax);
  on_ranks([&](System& s) {
    // Independent perturbations must not enter SCF row collectives.
    // on_ranks restores the split, including on failure.
    if (s.band_split) s.dev->pause_row_split(true);
    s.nmr_rank(opt, *data, nocc);
  });

  // Report the stages of the rank with the longest pre-reduction span.
  // Rank zero may have no shifted solves. Setup and the final sum are "other".
  auto elapsed = [](const NmrResult& r) { return r.t_eig + r.t_cg + r.t_current + r.t_other; };
  const NmrResult* slow = &last_nmr;
  for (const auto& peer : peers)
    if (elapsed(peer->last_nmr) > elapsed(*slow)) slow = &peer->last_nmr;
  last_nmr.t_eig = slow->t_eig;
  last_nmr.t_cg = slow->t_cg;
  last_nmr.t_current = slow->t_current;
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  last_nmr.t_other = wall - last_nmr.t_eig - last_nmr.t_cg - last_nmr.t_current;
}

void System::nmr_rank(const NmrOptions& opt, const GipawData& gipaw, int nocc) {
  // With symmetry the k-points are an irreducible wedge (stars with time reversal): the passes run on it and
  // every tensor is symmetrised, the shieldings with the atoms' images (quartz: equal to the full mesh's to
  // 1e-3 ppm; Si: 1e-4). All seven passes run there: time reversal pairs the -q pass at k with the +q pass
  // at -k, which the wedge does not hold (with or without the inversion: quartz chi +9 instead of -68.5, Si
  // sigma 2037 instead of 177).
  NmrOptions o = opt;
  o.eig_method = params.nmr_eig;
  if (comm) {
    o.comm = comm;
    o.kfrac_all = &kfrac_all;
    o.kweight_all = &kweight_all;
  }
  const std::vector<double> eps = own_channels(last_scf.eigenvalues, nbands);
  const bool sym = symmetry.nops() > 1;
  if (sym) o.time_reversal = false;
  // Real Gamma stores half a sphere. Expand it once, not once per shift. The
  // projector table must be full too, but the screened D is the SCF's, not
  // the bare coupling of the diagnostic Hamiltonian built by ensure_full().
  if (gamma_real) ensure_full();
  ArenaScope sc(dev->arena());
  const c64* psi = davidson->psi();
  if (gamma_real) psi = expand_gamma(psi, nbands);
  const double* v = scf_driver->veff();
  WaveFft* wave = wfft.get();
  std::unique_ptr<PwBasis> full;
  std::unique_ptr<WaveFft> dual;
  if (ham_w && params.nmr_dual != 0) {
    double* vs = dev->arena().alloc<double>(grid_w->nfft());
    grid_w->spectral_transfer(*grid, v, vs, 1);
    v = vs;
    wave = wfft_w.get();
    if (gamma_real) {
      const Lattice ref(have_basis_cell ? basis_cell : lat.a());
      full = std::make_unique<PwBasis>(lat, params.ecut, kfrac, kweight, basis_w->fft_dims(), &ref);
      LDFT_REQUIRE(full->sphere(0).miller == basis->sphere(0).miller, "NMR: inconsistent Gamma dual basis");
      full->upload(*dev);
      dual = std::make_unique<WaveFft>(*dev, *full, *fft_w, wave->batch(), wave->buffer());
      wave = dual.get();
    }
  }
  last_nmr = nmr_shielding(*dev, *nonlocal, scf_nonlocal().d_dmat(), *wave, v, *tables, gipaw, species, *atoms, psi,
                           nbands, eps, nocc, o);
  if (!sym || (comm && comm->rank() != 0)) return;
  NmrResult& r = last_nmr;
  auto global = [&](double* t) {
    Mat3 m;
    for (int i = 0; i < 9; ++i) m.m[i / 3][i % 3] = t[i];
    symmetry.symmetrize_tensor(lat, m);
    for (int i = 0; i < 9; ++i) t[i] = m.m[i / 3][i % 3];
  };
  global(r.fsum);
  global(r.chi_pgv);
  global(r.chi_vgv);
  global(r.shape);
  // per atom: sigma_a = (1/n) sum_s R_s^T sigma_{image(s, a)} R_s (as the forces)
  auto per_atom = [&](std::vector<double>& t) {
    const int n = natoms();
    std::vector<double> out(t.size(), 0.0);
    for (int s = 0; s < symmetry.nops(); ++s) {
      const Mat3 rot = symmetry.rotation(lat, s);
      for (int a = 0; a < n; ++a) {
        const double* x = &t[9 * symmetry.image(s, a)];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) {
            double v = 0.0;
            for (int k = 0; k < 3; ++k)
              for (int l = 0; l < 3; ++l) v += rot.m[k][i] * x[3 * k + l] * rot.m[l][j];
            out[9 * a + 3 * i + j] += v / symmetry.nops();
          }
      }
    }
    t.swap(out);
  };
  per_atom(r.bare);
  per_atom(r.para);
  per_atom(r.dia);
  if (!r.para_oo.empty()) per_atom(r.para_oo);
  if (!r.para_lq.empty()) per_atom(r.para_lq);
  per_atom(r.total);
}

}  // namespace ldft
