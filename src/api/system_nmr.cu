// System::nmr: NMR shielding tensors of the last SCF state (derived/nmr.hpp).
#include <algorithm>
#include <cmath>

#include "api/system.hpp"
#include "core/arena.hpp"
#include "core/error.hpp"

namespace ldft {

void System::nmr_rank(const NmrOptions& opt) {
  LDFT_REQUIRE(committed() && last_scf.iterations > 0, "run the SCF before asking for NMR shieldings");
  LDFT_REQUIRE(!kwindows && davidson, "NMR: wavefunctions of all k-points on the device");
  LDFT_REQUIRE(params.nspin == 1, "NMR: one spin");
  // The shifted Hamiltonians must describe the same operator as the ground state.
  LDFT_REQUIRE(scf_ham().hubbard() == nullptr, "NMR: DFT+U is not implemented");
  LDFT_REQUIRE(!scf_ham().has_tau() && !rs_proj, "NMR: no meta-GGA or real-space projectors");
  for (std::size_t is = 0; is < species.size(); ++is)
    LDFT_REQUIRE(species[is].has_gipaw, "NMR: species " << is << " has no GIPAW reconstruction in its data set");
  const int nocc = static_cast<int>(std::lround(nelec / 2.0));
  LDFT_REQUIRE(std::fabs(nelec - 2.0 * nocc) < 1e-8 && nocc < nbands,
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
  // With symmetry the k-points are an irreducible wedge (stars with time reversal): the passes run on it and
  // every tensor is symmetrised, the shieldings with the atoms' images (quartz: equal to the full mesh's to
  // 1e-3 ppm; Si: 1e-4). All seven passes run there: time reversal pairs the -q pass at k with the +q pass
  // at -k, which the wedge does not hold (with or without the inversion: quartz chi +9 instead of -68.5, Si
  // sigma 2037 instead of 177).
  NmrOptions o = opt;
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
  last_nmr = nmr_shielding(*dev, *nonlocal, scf_nonlocal().d_dmat(), *wave, v, *tables, species, *atoms, psi,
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
