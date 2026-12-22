// Layer 3 (operators): self-consistent z-dipole correction, external sawtooth field,
// planar-averaged electrostatic potential, and vacuum-level / work-function extraction.
//
// References:
//   J. Neugebauer and M. Scheffler, Phys. Rev. B 46, 16067 (1992).
//   L. Bengtsson, Phys. Rev. B 59, 12301 (1999).
//   T. Sohier, M. Calandra, and F. Mauri, Phys. Rev. B 96, 075448 (2017) (2D vacuum plateaus).
//   Quantum ESPRESSO 7.6: PW/src/extfield.f90, compute_dip.f90, add_efield.f90, printpot.f90.
//
// In Hartree atomic units (e^2 = 1), with u(r) = saw(emaxpos, eopreg, s_3(r)) * d_perp:
//   mu_ion = sum_I Z_I u(R_I),    mu_el = -int rho_tot(r) u(r) d^3r,    mu = mu_ion + mu_el
//   E_dip_field = (4*pi / Omega) * mu          (if dipfield; else 0)
//   V_saw(r)    = (eamp - E_dip_field) * u(r)
//   E_efield    = -eamp * mu + (2*pi / Omega) * mu^2 * (dipfield ? 1 : 0)
//   F_I^field   = +(eamp - E_dip_field) * Z_I * n_hat
//   sigma_ab    = +(2*pi * mu^2 / Omega^2) * (delta_ab - 2 n_a n_b) * (dipfield ? 1 : 0)
//                 +(eamp * mu / Omega) * n_a n_b
#pragma once
#include <array>
#include <cstddef>
#include <limits>
#include <vector>

#include "core/device.hpp"
#include "core/mat3.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/lattice.hpp"
#include "crystal/species.hpp"
#include "operators/rho_grid.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

struct DipoleOptions {
  bool dipfield = false;
  double emaxpos = -1.0;  // fractional start of jump in [0, 1), or < 0 for auto-placement
  double eopreg = 0.1;    // fractional width of jump in (0, 1)
  double eamp = 0.0;      // external uniform z-field, Ha/Bohr
  double counter_dipole = 0.0;  // -q u(z_sheet), with a fixed sheet carrying -q
};

struct DipoleState {
  double e_dipole = 0.0;
  double dipole = 0.0;
  double dipole_el = 0.0;
  double dipole_ion = 0.0;
  double dipole_countercharge = 0.0;
  double dipole_field = 0.0;
  double emaxpos_used = 0.0;
  double jump_charge = 0.0;
};

struct VacuumLevels {
  double v_vac_low = std::numeric_limits<double>::quiet_NaN();
  double v_vac_high = std::numeric_limits<double>::quiet_NaN();
  double work_function_low = std::numeric_limits<double>::quiet_NaN();
  double work_function_high = std::numeric_limits<double>::quiet_NaN();
  double vacuum_slope = std::numeric_limits<double>::quiet_NaN();
};

class DipoleCorrection {
 public:
  // Optional `species`: if provided, caches per-species USPP/PAW augmentation radii so update_ions()
  // also enforces that no augmentation sphere overlaps the sawtooth jump slab.
  DipoleCorrection(Device& dev, const RhoGrid& grid, const AtomList& atoms, const SpeciesTables& tables,
                   DipoleOptions opt, const std::vector<Species>* species = nullptr);

  // Device arena memory required by DipoleCorrection (bytes, aligned with padding).
  static std::size_t arena_bytes(const RhoGrid& grid);

  // Sawtooth function on fractional coordinate s (QE PW/src/extfield.f90:67-89).
  static double saw(double emaxpos, double eopreg, double s);

  // Places jump midpoint (emaxpos + eopreg/2) at the center of the largest periodic atomic gap in frac[:, 2].
  static double find_auto_emaxpos(const AtomList& atoms, double eopreg);

  // Exclusion radius for an external plane or a dielectric boundary, in Bohr.
  static double augmentation_radius(const Species& sp);

  // Re-validates atom & augmentation clearance against the frozen jump region and refreshes ion_dipole_.
  void update_ions(const AtomList& atoms, const SpeciesTables& tables, const std::vector<Species>* species = nullptr);

  // Exact 1D planar average [n3] along i3 of a real-space field [nspin][nfft] on device.
  // If nspin == 2: sums spins when sum_spins == true (density), averages spins when false (potential).
  static void planar_average_z(Device& dev, const RhoGrid& grid, const double* field_r, int nspin, bool sum_spins,
                               std::vector<double>& out_n3);

  // Evaluates dipole moments, field, energy, and jump-region charge from total density rtot[nfft].
  DipoleState evaluate(const double* rtot, std::vector<double>* rho_planar = nullptr) const;

  // Evaluates DipoleState and adds V_saw(r) = (eamp - dipole_field) * u(r) onto vhl_r[nfft].
  DipoleState add_potential(const double* rtot, double* vhl_r, std::vector<double>* rho_planar = nullptr) const;

  // Hellmann-Feynman ionic forces F_I = (eamp - dipole_field) * Z_I * n_hat (Ha/Bohr).
  std::vector<Vec3> forces(const AtomList& atoms, const SpeciesTables& tables, const DipoleState& st) const;

  // Analytic dipole and external-field stress tensor sigma_ab = -(1/Omega) dE/d eps_ab (Ha/Bohr^3).
  Mat3 stress(const DipoleState& st) const;

  // Extracts flat vacuum levels and work functions outside the sawtooth jump [emaxpos, emaxpos + eopreg].
  // Returns all NaN when |eamp| > 1e-15 (sloped vacuum).
  static VacuumLevels extract_vacuum_dipole(const Lattice& lat, double emaxpos, double eopreg, double eamp,
                                            double fermi, const std::vector<double>& v_elstat_planar,
                                            const std::vector<double>& rho_planar);

  // Extracts flat vacuum levels and work functions under 2D Coulomb truncation at s_c +/- 0.25 mod 1
  // (strictly avoiding the turnaround ramp centered at s_c +/- 0.5; Sohier et al., PRB 96, 075448, 2017).
  // Returns all NaN when |eamp| > 1e-15.
  static VacuumLevels extract_vacuum_2d(const Lattice& lat, const AtomList& atoms, double eamp, double fermi,
                                        const std::vector<double>& v_elstat_planar,
                                        const std::vector<double>& rho_planar);

  // Computes ionic, electronic, and total z-dipole wrapped around the circular slab center s_c for 2D slabs.
  static DipoleState compute_2d_dipole(const Lattice& lat, const AtomList& atoms, const SpeciesTables& tables,
                                       const std::vector<double>& rho_planar, double sheet = 0.0, double charge = 0.0);

  const DipoleOptions& options() const { return opt_; }
  double emaxpos_used() const { return emaxpos_used_; }
  double d_perp() const { return d_perp_; }
  double ion_dipole() const { return ion_dipole_; }
  const double* d_u() const { return d_u_; }

 private:
  Device& dev_;
  DipoleOptions opt_;
  double emaxpos_used_ = 0.0;
  double d_perp_ = 0.0;
  double vol_ = 0.0;
  Vec3 n_hat_{{0.0, 0.0, 1.0}};
  std::array<int, 3> dims_{{0, 0, 0}};
  i64 nfft_ = 0;
  double ion_dipole_ = 0.0;
  std::vector<double> u_saw_;       // [n3] on host, Bohr
  std::vector<double> aug_radius_;  // [nspecies] USPP/PAW augmentation radius, Bohr (0 for NC)
  double* d_u_ = nullptr;           // [n3] on device
  double* d_planar_ = nullptr;      // [n3] scratch on device
};

}  // namespace ldft
