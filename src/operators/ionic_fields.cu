#include "operators/ionic_fields.hpp"

#include <cmath>

#include "core/constants.hpp"
#include "core/parallel_for.cuh"

namespace ldft {

IonicFields::IonicFields(Device& dev, RhoGrid& grid, const SpeciesTables& tables, const Coulomb2D* coulomb_2d)
    : dev_(dev), grid_(grid), tables_(tables), coulomb_2d_(coulomb_2d) {
  Arena& ar = dev.arena();
  vloc_g_ = ar.alloc_zero<c64>(grid.ng());
  rho_core_g_ = ar.alloc_zero<c64>(grid.ng());
  rho_atom_g_ = ar.alloc_zero<c64>(grid.ng());
  rho_core_r_ = ar.alloc_zero<double>(grid.nfft());
  tau_core_g_ = ar.alloc_zero<c64>(grid.ng());
  tau_core_r_ = ar.alloc_zero<double>(grid.nfft());
}

const EwaldResult& IonicFields::ewald(const AtomList& atoms, double eta_scale) const {
  if (!have_ewald_ || eta_scale != ewald_eta_scale_) {
    ScopedTimer timer(dev_, "Ewald (host)");
    std::vector<double> z(atoms.natoms());
    for (int a = 0; a < atoms.natoms(); ++a) z[a] = tables_.zval(atoms.species()[a]);
    ewald_ = coulomb_2d_ ? Ewald::compute_2d(grid_.basis().lattice(), atoms.cart(), z, eta_scale)
                         : Ewald::compute(grid_.basis().lattice(), atoms.cart(), z, eta_scale);
    ewald_eta_scale_ = eta_scale;
    have_ewald_ = true;
  }
  return ewald_;
}

void IonicFields::update(const AtomList& atoms) {
  have_ewald_ = false;
  const PwBasis& basis = grid_.basis();
  const double* gv = basis.d_rho_g();
  const double* g2v = basis.d_rho_g2();
  const double* f2d = coulomb_2d_ ? coulomb_2d_->f2d() : nullptr;
  const double* cart = atoms.d_cart();
  const i32* spec = atoms.d_species();
  const SpeciesView* sv = tables_.d_species();
  const int nat = atoms.natoms();
  const int nsp = tables_.nspecies();
  const double vol = basis.lattice().volume();
  c64* vloc = vloc_g_;
  c64* core = rho_core_g_;
  c64* atom = rho_atom_g_;
  c64* ctau = tau_core_g_;
  parallel_for(dev_, grid_.ng(), [=] __device__(i64 g) {
    double sre[kMaxSpecies], sim[kMaxSpecies];
    for (int s = 0; s < nsp; ++s) sre[s] = sim[s] = 0.0;
    const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
    for (int a = 0; a < nat; ++a) {
      const double ph = gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2];
      double sn, cs;
      sincos(ph, &sn, &cs);
      sre[spec[a]] += cs;
      sim[spec[a]] -= sn;  // exp(-i G.r)
    }
    const double g2 = g2v[g];
    const double q = sqrt(g2);
    c64 v{0.0, 0.0}, c{0.0, 0.0}, r{0.0, 0.0}, t{0.0, 0.0};
    for (int s = 0; s < nsp; ++s) {
      const SpeciesView& sp = sv[s];
      double fv;
      // Under 2D Coulomb truncation (Sohier et al., PRB 96, 075448, 2017; QE upflib/vloc_mod.f90:154):
      // omit the 3D long-range erf part at G = 0 (keeping vloc_sr(0) = vloc_g0 - Z/4) and multiply
      // the long-range Gaussian-screened Coulomb term at G != 0 by f_2D(G).
      if (g2 < 1e-14) fv = f2d ? table_eval(sp.vloc_sr, 0.0) : sp.vloc_g0;
      else fv = table_eval(sp.vloc_sr, q) - sp.zval * exp(-0.25 * g2) / g2 * (f2d ? f2d[g] : 1.0);
      const double fc = sp.nlcc ? table_eval(sp.rho_core, q) : 0.0;
      const double fa = table_eval(sp.rho_atom, q);
      const double ft = sp.nlcc ? table_eval(sp.tau_core, q) : 0.0;
      t.re += ft * sre[s]; t.im += ft * sim[s];
      v.re += fv * sre[s]; v.im += fv * sim[s];
      c.re += fc * sre[s]; c.im += fc * sim[s];
      r.re += fa * sre[s]; r.im += fa * sim[s];
    }
    const double four_pi_v = 4.0 * 3.14159265358979323846 / vol;
    vloc[g] = v * four_pi_v;
    core[g] = c * four_pi_v;
    ctau[g] = t * four_pi_v;
    atom[g] = r * (1.0 / vol);
  });
  grid_.g_to_r(rho_core_g_, rho_core_r_);
  grid_.g_to_r(tau_core_g_, tau_core_r_);
  has_core_ = false;
  for (int a = 0; a < nat; ++a) has_core_ = has_core_ || tables_.nlcc(atoms.species()[a]);
}

void IonicFields::atomic_density(const AtomList& atoms, const std::vector<double>& weight, c64* out) const {
  const PwBasis& basis = grid_.basis();
  const int nsp = tables_.nspecies();
  LDFT_REQUIRE(static_cast<int>(weight.size()) == nsp, "atomic_density: one weight per species is needed");
  ArenaScope scope(dev_.arena());
  double* d_w = dev_.arena().alloc<double>(nsp);
  dev_.upload(d_w, weight.data(), nsp * sizeof(double));
  const double* gv = basis.d_rho_g();
  const double* g2v = basis.d_rho_g2();
  const double* cart = atoms.d_cart();
  const i32* spec = atoms.d_species();
  const SpeciesView* sv = tables_.d_species();
  const int nat = atoms.natoms();
  const double inv_vol = 1.0 / basis.lattice().volume();
  parallel_for(dev_, grid_.ng(), [=] __device__(i64 g) {
    double sre[kMaxSpecies], sim[kMaxSpecies];
    for (int s = 0; s < nsp; ++s) sre[s] = sim[s] = 0.0;
    const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
    for (int a = 0; a < nat; ++a) {
      const double ph = gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2];
      double sn, cs;
      sincos(ph, &sn, &cs);
      sre[spec[a]] += cs;
      sim[spec[a]] -= sn;
    }
    const double q = sqrt(g2v[g]);
    c64 r{0.0, 0.0};
    for (int s = 0; s < nsp; ++s) {
      const double fa = d_w[s] * table_eval(sv[s].rho_atom, q);
      r.re += fa * sre[s];
      r.im += fa * sim[s];
    }
    out[g] = r * inv_vol;
  });
  dev_.sync();  // d_w is scratch
}

}  // namespace ldft
