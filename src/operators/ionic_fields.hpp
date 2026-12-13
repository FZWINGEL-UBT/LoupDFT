// Layer 3 (operators): fields of the ions on the density sphere, for one set of atomic positions:
// the local pseudopotential, the core charge of the non-linear core correction, and the superposition
// of atomic valence densities (the starting density).
//
//   V_loc(G)    = 4 pi / Omega sum_s S_s(G) [ vloc_sr_s(|G|) - Z_s exp(-G^2/4) / G^2 ]     (G != 0)
//   V_loc(0)    = 4 pi / Omega sum_s N_s vloc_g0_s
//   rho_core(G) = 4 pi / Omega sum_s S_s(G) rho_core_s(|G|)
//   tau_core(G) = 4 pi / Omega sum_s S_s(G) tau_core_s(|G|)   (meta-GGAs: the core's kinetic energy density)
//   rho_atom(G) = 1 / Omega sum_s S_s(G) rho_atom_s(|G|)
// with the structure factor S_s(G) = sum_{a in s} exp(-i G.r_a).
#pragma once
#include <vector>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/coulomb_2d.hpp"
#include "operators/ewald.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

class IonicFields {
 public:
  IonicFields(Device& dev, RhoGrid& grid, const SpeciesTables& tables, const Coulomb2D* coulomb_2d = nullptr);

  // Recompute for these positions.
  void update(const AtomList& atoms);

  // out(G) = 1 / Omega sum_s weight[s] S_s(G) rho_atom_s(|G|): a superposition of atomic densities with
  // one weight per species (host array), e.g. the spin-up and spin-down fractions of a starting density.
  void atomic_density(const AtomList& atoms, const std::vector<double>& weight, c64* out) const;

  const Coulomb2D* coulomb_2d() const { return coulomb_2d_; }
  const c64* vloc_g() const { return vloc_g_; }          // [ng]
  const c64* rho_core_g() const { return rho_core_g_; }  // [ng]
  const c64* rho_atom_g() const { return rho_atom_g_; }  // [ng]
  const double* rho_core_r() const { return rho_core_r_; }  // [nfft]
  // The core's kinetic energy density for meta-GGAs (FormFactors::tau_core): null without a core charge or
  // when the convention is switched off (set_core_tau(false): the core enters rho and its gradient only).
  const double* tau_core_r() const { return has_core_ && core_tau_ ? tau_core_r_ : nullptr; }
  void set_core_tau(bool on) { core_tau_ = on; }
  bool core_tau() const { return has_core_ && core_tau_; }
  bool has_core() const { return has_core_; }

  // The Ewald sum of the positions of the last update() (host, O(N^2)): computed on first use and kept
  // until the atoms move, for the energy of the SCF, the forces and the stress.
  const EwaldResult& ewald(const AtomList& atoms, double eta_scale = 1.0) const;

 private:
  Device& dev_;
  RhoGrid& grid_;
  const SpeciesTables& tables_;
  const Coulomb2D* coulomb_2d_ = nullptr;
  c64* vloc_g_;
  c64* rho_core_g_;
  c64* rho_atom_g_;
  double* rho_core_r_;
  c64* tau_core_g_;
  double* tau_core_r_;
  bool core_tau_ = true;
  bool has_core_ = false;
  mutable EwaldResult ewald_;
  mutable double ewald_eta_scale_ = 1.0;
  mutable bool have_ewald_ = false;
};

}  // namespace ldft
