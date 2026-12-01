// Layer 2 (crystal): radial Fourier transforms of one species' pseudopotential data, tabulated in q.
//
// All tables are free of the cell volume; the factors 4 pi / Omega etc. are applied where they are used.
//   vloc_sr(q)  = int (r V(r) + Z erf(r)) sin(q r)/q dr          (short-range part of the local potential)
//                 V_loc(q) = 4 pi / Omega [ vloc_sr(q) - Z exp(-q^2/4) / q^2 ],  q > 0
//   vloc_g0     = int r (r V(r) + Z) dr                            (the "alpha Z" term at q = 0)
//   rho_core(q) = int r^2 rho_c(r) j0(q r) dr                      (times 4 pi / Omega)
//   tau_core(q) = int r^2 tau_c(r) j0(q r) dr                      (times 4 pi / Omega)
//                 tau_c = rho_c'^2 / (8 rho_c): the von Weizsaecker kinetic energy density of the
//                 model core, which meta-GGAs add to tau wherever the core adds to rho (PLAN.md 5)
//   rho_atom(q) = int [4 pi r^2 rho(r)] j0(q r) dr                 (times 1 / Omega)
//   beta_i(q)   = int r^2 beta_i(r) j_l(q r) dr                    (times 4 pi / sqrt(Omega))
//   chi_i(q)    = int r^2 chi_i(r) j_l(q r) dr                     (atomic wavefunctions, same factor)
//   qaug_c(q)   = int [r^2 Q^L_ij(r)] j_L(q r) dr                  (augmentation functions; times 4 pi / Omega)
// Integrals are Simpson sums over the same mesh ranges Quantum ESPRESSO uses.
#pragma once
#include <vector>

#include "crystal/species.hpp"
#include "numerics/radial_table.hpp"

namespace ldft {

class FormFactors {
 public:
  FormFactors() = default;
  // qmax_rho: largest |G| of the density sphere; qmax_wfc: largest |k+G| of the wavefunction spheres.
  FormFactors(const Species& sp, double qmax_rho, double qmax_wfc, double dq = 0.01);
  // The same tables, taken from those an earlier system of this process built for the same radial data
  // when there are any: the tables do not depend on the cell, so a new system of known species (another
  // geometry or cell, a displaced copy) need not integrate them again (seventh external review, 28 Nov
  // 2026: the constructor of LiF8 34 -> 13 ms, of an ultrasoft Au cell 47 -> 13 ms). A table built to a
  // larger q serves a smaller one by its leading nodes, which are the same numbers. The key is the
  // radial data itself (mesh, weights, potentials, densities, projectors, orbitals, augmentation
  // functions, compared bit for bit), not the file's name. At most 16 species and 32 MiB are kept, the
  // least recently used ones dropped; safe to call from several threads.
  static FormFactors cached(const Species& sp, double qmax_rho, double qmax_wfc, double dq = 0.01);

  RadialTable vloc_sr, rho_core, rho_atom, tau_core;
  std::vector<RadialTable> beta;
  std::vector<RadialTable> wfc;  // one per atomic wavefunction of the species
  std::vector<RadialTable> qaug; // one per augmentation function of the species (Species::qfunc), to qmax_rho
  double vloc_g0 = 0.0;

  // Direct quadrature at one q (the tables' definition; used to build them and by tests).
  static double vloc_sr_at(const Species& sp, double q);
  static double rho_core_at(const Species& sp, double q);
  static double tau_core_at(const Species& sp, double q);
  // tau_c(r) on the species' radial mesh (zero without a core charge): Species::core_tau, else model_core_tau
  static std::vector<double> core_tau_radial(const Species& sp);
  // The model core's kinetic energy density: the von Weizsaecker form of the model core charge, convolved with
  // a normalised Gaussian of width kCoreTauSmoothing (Bohr). The bare von Weizsaecker form rings below zero on
  // the density grid at ordinary cutoffs (F needs ecut_rho 116 Ha), and where the ringing meets the tau floor
  // the SCF stalled: LiF with r2SCAN at 18 Ha (with U, real wavefunctions) sat at a density error of 3e-6
  // after 300 steps, and 25 steps with the Gaussian (1 Dec 2026). A Gaussian keeps the function positive and
  // makes its Fourier tail fall as exp(-q^2 sigma^2 / 2); its width does not depend on the cutoff, so the
  // convention is the same at every cutoff. Norm-conserving species only: ultrasoft and PAW species keep the
  // bare form, which their cells converge with (PAW Si2 at 60 Ha), and which keeps tau_c >= tau_W(rho_c) near
  // the nucleus. Smoothed, the PAW spheres' pseudo part fell below tau_W there, r2SCAN's regularised alpha < 0
  // gave the potential more angular structure than its harmonics carry, and D1 came out 1e-3 off the energy's
  // derivative (Si JTH; finite differences converged in the step).
  static std::vector<double> model_core_tau(const Species& sp);
  // a radial function f(r) convolved in three dimensions with a normalised Gaussian of width sigma
  static std::vector<double> gaussian_smooth_radial(const std::vector<double>& f, const std::vector<double>& r,
                                                    const std::vector<double>& rab, int n, double sigma);
  // rho'^2 / (8 rho) of a radial density (true density units) on the first n points of a mesh with dr/di =
  // rab, by central differences in the index; zero where rho is below 1e-12 of its largest value
  static constexpr double kCoreTauSmoothing = 0.3;
  static std::vector<double> von_weizsaecker(const std::vector<double>& rho, const std::vector<double>& rab, int n);
  static double rho_atom_at(const Species& sp, double q);
  static double beta_at(const Species& sp, int ibeta, double q);
  static double wfc_at(const Species& sp, int iwfc, double q);
  static double qaug_at(const Species& sp, int iq, double q);
};

}  // namespace ldft
