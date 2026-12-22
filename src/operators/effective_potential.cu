#include "operators/effective_potential.hpp"

#include "core/parallel_for.cuh"

namespace ldft {
namespace {

void add_planar_potential(Device& dev, i64 nfft, double* potential, const double* planes, int nz) {
  parallel_for(dev, nfft, [=] __device__(i64 r) { potential[r] += planes[r % nz]; });
}

}  // namespace

EffectivePotential::EffectivePotential(Device& dev, RhoGrid& grid, const IonicFields& ions, int xc_id, int nspin,
                                       const Coulomb2D* coulomb_2d, const DipoleCorrection* dipole,
                                       const PlanarEnvironment* environment)
    : dev_(dev),
      grid_(grid),
      ions_(ions),
      xc_(dev, grid, xc_id, nspin),
      nspin_(nspin),
      coulomb_2d_(coulomb_2d),
      dipole_(dipole),
      environment_(environment) {}

void EffectivePotential::slab(const double* rtot, double* potential, PotentialEnergies& en) const {
  if (!dipole_ && !environment_) return;
  std::vector<double> density;
  if (dipole_)
    en.dipole = dipole_->add_potential(rtot, potential, environment_ ? &density : nullptr).e_dipole;
  if (!environment_) return;
  if (!dipole_) DipoleCorrection::planar_average_z(dev_, grid_, rtot, 1, true, density);
  std::vector<double> v;
  const PlanarState st = environment_->evaluate(density, potential ? &v : nullptr);
  en.environment = st.countercharge + st.solvation;
  if (potential) {
    ArenaScope scope(dev_.arena());
    const int nz = grid_.basis().fft_dims()[2];
    double* d_v = dev_.arena().alloc<double>(nz);
    dev_.upload(d_v, v.data(), nz * sizeof(double));
    add_planar_potential(dev_, grid_.nfft(), potential, d_v, nz);
  }
}

double EffectivePotential::hartree(const c64* rho_g, c64* vh_g) {
  const double* g2v = grid_.basis().d_rho_g2();
  const double* f2d = coulomb_2d_ ? coulomb_2d_->f2d() : nullptr;
  const double vol = grid_.basis().lattice().volume();
  const bool write = vh_g != nullptr;
  const auto s = reduce_sum<1>(dev_, grid_.ng(), [=] __device__(i64 g, double* acc) {
    const double g2 = g2v[g];
    if (g2 < 1e-14) {
      if (write) vh_g[g] = c64{0.0, 0.0};
      return;
    }
    const double k = 4.0 * 3.14159265358979323846 / g2 * (f2d ? f2d[g] : 1.0);
    if (write) vh_g[g] = rho_g[g] * k;
    acc[0] += k * norm2(rho_g[g]);
  });
  return 0.5 * vol * s[0];
}

PotentialEnergies EffectivePotential::energies(const double* rho, const double* tau) {
  ScopedTimer timer(dev_, "energies of the output density");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng();
  const int nspin = nspin_;
  const double vol = grid_.basis().lattice().volume();
  PotentialEnergies en;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* rtot = ar.alloc<double>(n);
  parallel_for(dev_, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? rho[r] : rho[r] + rho[n + r]; });
  c64* rho_g = ar.alloc<c64>(ng);
  grid_.r_to_g(rtot, rho_g);
  // Hartree and local energies in one pass over the sphere
  const double* g2v = grid_.basis().d_rho_g2();
  const double* f2d = coulomb_2d_ ? coulomb_2d_->f2d() : nullptr;
  const c64* vloc = ions_.vloc_g();
  const auto s = reduce_sum<2>(dev_, ng, [=] __device__(i64 g, double* acc) {
    const double g2 = g2v[g];
    if (g2 >= 1e-14) acc[0] += 4.0 * 3.14159265358979323846 / g2 * (f2d ? f2d[g] : 1.0) * norm2(rho_g[g]);
    acc[1] += rho_g[g].re * vloc[g].re + rho_g[g].im * vloc[g].im;
  });
  en.hartree = 0.5 * vol * s[0];
  en.local = vol * s[1];
  slab(rtot, nullptr, en);
  en.xc = xc_.evaluate(rho, ions_.has_core() ? ions_.rho_core_r() : nullptr, nullptr, tau, nullptr,
                       ions_.tau_core_r());
  return en;
}

PotentialEnergies EffectivePotential::compute(const double* rho, double* veff, const double* tau, double* vtau) {
  ScopedTimer timer(dev_, "potential (Hartree, XC)");
  const i64 n = grid_.nfft();
  const int ng = grid_.ng();
  const int nspin = nspin_;
  const double vol = grid_.basis().lattice().volume();
  PotentialEnergies en;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();

  // total valence density on the sphere
  double* rtot = ar.alloc<double>(n);
  parallel_for(dev_, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? rho[r] : rho[r] + rho[n + r]; });
  c64* rho_g = ar.alloc<c64>(ng);
  grid_.r_to_g(rtot, rho_g);

  // Hartree + local, summed on the sphere and transformed once
  c64* vhl_g = ar.alloc<c64>(ng);
  en.hartree = hartree(rho_g, vhl_g);
  const c64* vloc = ions_.vloc_g();
  const auto el = reduce_sum<1>(dev_, ng, [=] __device__(i64 g, double* acc) {
    acc[0] += rho_g[g].re * vloc[g].re + rho_g[g].im * vloc[g].im;
    vhl_g[g] += vloc[g];
  });
  en.local = vol * el[0];

  double* vhl_r = ar.alloc<double>(n);
  grid_.g_to_r(vhl_g, vhl_r);
  // Add self-consistent sawtooth / external-field potential to vhl_r (added to all spin channels and en.veff_rho).
  slab(rtot, vhl_r, en);

  double* v = veff ? veff : ar.alloc<double>(nspin * n);
  en.xc = xc_.evaluate(rho, ions_.has_core() ? ions_.rho_core_r() : nullptr, v, tau, vtau, ions_.tau_core_r());
  const double dvol = vol / static_cast<double>(n);
  const auto vr = reduce_sum<1>(dev_, nspin * n, [=] __device__(i64 i, double* acc) {
    v[i] += vhl_r[i % n];
    acc[0] += v[i] * rho[i];
  });
  en.veff_rho = vr[0] * dvol;
  return en;
}

void EffectivePotential::electrostatic_potential(const double* rho, double* v_elstat) {
  const i64 n = grid_.nfft();
  const int ng = grid_.ng();
  const int nspin = nspin_;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* rtot = ar.alloc<double>(n);
  parallel_for(dev_, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? rho[r] : rho[r] + rho[n + r]; });
  c64* rho_g = ar.alloc<c64>(ng);
  grid_.r_to_g(rtot, rho_g);
  c64* vhl_g = ar.alloc<c64>(ng);
  hartree(rho_g, vhl_g);
  const c64* vloc = ions_.vloc_g();
  parallel_for(dev_, ng, [=] __device__(i64 g) { vhl_g[g] += vloc[g]; });
  grid_.g_to_r(vhl_g, v_elstat);
  PotentialEnergies en;
  slab(rtot, v_elstat, en);
}

}  // namespace ldft
