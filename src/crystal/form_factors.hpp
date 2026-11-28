// Layer 2 (crystal): radial Fourier transforms of one species' pseudopotential data, tabulated in q.
//
// All tables are free of the cell volume; the factors 4 pi / Omega etc. are applied where they are used.
//   vloc_sr(q)  = int (r V(r) + Z erf(r)) sin(q r)/q dr          (short-range part of the local potential)
//                 V_loc(q) = 4 pi / Omega [ vloc_sr(q) - Z exp(-q^2/4) / q^2 ],  q > 0
//   vloc_g0     = int r (r V(r) + Z) dr                            (the "alpha Z" term at q = 0)
//   rho_core(q) = int r^2 rho_c(r) j0(q r) dr                      (times 4 pi / Omega)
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

  RadialTable vloc_sr, rho_core, rho_atom;
  std::vector<RadialTable> beta;
  std::vector<RadialTable> wfc;  // one per atomic wavefunction of the species
  std::vector<RadialTable> qaug; // one per augmentation function of the species (Species::qfunc), to qmax_rho
  double vloc_g0 = 0.0;

  // Direct quadrature at one q (the tables' definition; used to build them and by tests).
  static double vloc_sr_at(const Species& sp, double q);
  static double rho_core_at(const Species& sp, double q);
  static double rho_atom_at(const Species& sp, double q);
  static double beta_at(const Species& sp, int ibeta, double q);
  static double wfc_at(const Species& sp, int iwfc, double q);
  static double qaug_at(const Species& sp, int iq, double q);
};

}  // namespace ldft
