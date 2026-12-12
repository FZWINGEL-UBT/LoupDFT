// Layer 3 (operators): 2D Coulomb truncation along z (a_2) for slabs and 2D materials.
//
// Reference:
//   T. Sohier, M. Calandra, and F. Mauri, Phys. Rev. B 96, 075448 (2017).
//   Quantum ESPRESSO 7.6: PW/src/Coul_cut_2D.f90.
//
// Replaces the 3D Coulomb kernel 4*pi / G^2 with (4*pi / G^2) * f_2D(G), where l_z = L_z / 2 and
//   f_2D(0) = 0,
//   f_2D(G) = 1 - (-1)^{m_3} exp(-G_par l_z)       (G != 0, G_par = sqrt(G_x^2 + G_y^2)),
// using the exact integer Miller index m_3 so cos(G_z l_z) = (-1)^{m_3} has zero trigonometric drift.
// For 2D stress (Sohier Eq. 61), precomputes the singularity-free product
//   f_2D(G) * beta(G) = (G^2 l_z / (2 G_par)) * (1 - f_2D(G))   (G_par >= 1e-8; 0 otherwise).
#pragma once
#include <cstddef>

#include "core/device.hpp"
#include "crystal/atom_list.hpp"
#include "crystal/lattice.hpp"
#include "crystal/pw_basis.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

class Coulomb2D {
 public:
  Coulomb2D(Device& dev, const PwBasis& basis);

  // Device arena memory required by Coulomb2D (bytes, aligned with padding).
  static std::size_t arena_bytes(const PwBasis& basis);

  // Minimum-arc periodic span of atomic z coordinates along a_2, in Bohr.
  static double min_ion_span_z(const Lattice& lat, const AtomList& atoms);

  // Validates that atomic z-span < l_z = L_z / 2 (required for exact 2D Coulomb truncation).
  void validate_atoms(const AtomList& atoms, const SpeciesTables& tables) const;

  const double* f2d() const { return d_f2d_; }            // [ng] on device
  const double* f2d_beta() const { return d_f2d_beta_; }  // [ng] on device: f2d(G) * beta(G)
  double lz() const { return lz_; }                       // L_z / 2, Bohr
  double Lz() const { return Lz_; }                       // L_z, Bohr
  double area() const { return area_; }                   // |a_0 x a_1|, Bohr^2
  int ng() const { return ng_; }

 private:
  Lattice lat_;
  double Lz_ = 0.0;
  double lz_ = 0.0;
  double area_ = 0.0;
  int ng_ = 0;
  double* d_f2d_ = nullptr;
  double* d_f2d_beta_ = nullptr;
};

}  // namespace ldft
