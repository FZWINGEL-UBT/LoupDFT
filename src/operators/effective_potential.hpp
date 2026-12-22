// Layer 3 (operators): the local Kohn-Sham potential of a density and its energies.
//
//   V_eff,s(r) = V_loc(r) + V_H[rho](r) + V_xc,s[rho + rho_core](r)
//   E_H   = 2 pi Omega sum_{G != 0} |rho(G)|^2 / G^2
//   E_loc = Omega sum_G Re[conj(rho(G)) V_loc(G)]        (includes the G = 0 "alpha Z" term)
//   E_xc  = integral of e_xc
#pragma once
#include "core/device.hpp"
#include "operators/coulomb_2d.hpp"
#include "operators/dipole.hpp"
#include "operators/ionic_fields.hpp"
#include "operators/planar_environment.hpp"
#include "operators/rho_grid.hpp"
#include "operators/xc_grid.hpp"

namespace ldft {

struct PotentialEnergies {
  double hartree = 0.0, xc = 0.0, local = 0.0, dipole = 0.0;
  double environment = 0.0;  // sheet Coulomb and dielectric terms, not the sawtooth
  double veff_rho = 0.0;  // integral of sum_s V_eff,s rho_s for the density passed in
};

class EffectivePotential {
 public:
  EffectivePotential(Device& dev, RhoGrid& grid, const IonicFields& ions, int xc_id, int nspin,
                     const Coulomb2D* coulomb_2d = nullptr, const DipoleCorrection* dipole = nullptr,
                     const PlanarEnvironment* environment = nullptr);

  int nspin() const { return nspin_; }
  XcGrid& xc() { return xc_; }
  const Coulomb2D* coulomb_2d() const { return coulomb_2d_; }
  const DipoleCorrection* dipole() const { return dipole_; }
  const PlanarEnvironment* environment() const { return environment_; }

  // rho: [nspin][nfft] valence spin densities. Writes veff[nspin][nfft] (if not null).
  // Meta-GGA functionals: tau[nspin][nfft] in, vtau[nspin][nfft] out (see XcGrid::evaluate).
  PotentialEnergies compute(const double* rho, double* veff, const double* tau = nullptr, double* vtau = nullptr);
  // The Hartree, local, dipole and exchange-correlation energies of a density alone (veff_rho is not set):
  // the sums on the sphere and the energy density on the grid, without the potential's transforms back and
  // the divergence of the gradient correction. What the SCF needs of its output density.
  PotentialEnergies energies(const double* rho, const double* tau = nullptr);

  // Hartree potential V_H(G) = 4 pi f(G) rho(G) / G^2 on the sphere (zero at G = 0; f = f_2D when active);
  // returns E_H.
  double hartree(const c64* rho_g, c64* vh_g);

  // Electrostatic potential V_es(r) = V_loc(r) + V_H[rho](r) + V_saw[rho](r) on [nfft],
  // strictly excluding V_xc (for planar averages, vacuum levels and work functions).
  void electrostatic_potential(const double* rho, double* v_elstat);

 private:
  Device& dev_;
  RhoGrid& grid_;
  const IonicFields& ions_;
  XcGrid xc_;
  int nspin_;
  const Coulomb2D* coulomb_2d_ = nullptr;
  const DipoleCorrection* dipole_ = nullptr;
  const PlanarEnvironment* environment_;
  void slab(const double* rtot, double* potential, PotentialEnergies& en) const;
};

}  // namespace ldft
