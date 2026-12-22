// Layer 5 (derived): periodic valence stockholder analysis of a host FFT density.
#pragma once
#include <array>
#include <vector>

#include "crystal/lattice.hpp"
#include "crystal/species.hpp"

namespace ldft {

// rho is [nspin][n1][n2][n3] in e/Bohr^3. Returns [natoms][2]: net charge and spin moment.
std::vector<double> hirshfeld(const Lattice& lat, const std::array<int, 3>& dims,
                              const std::vector<int>& atom_species, const std::vector<Vec3>& atom_frac,
                              const std::vector<Species>& species, int nspin, const double* rho);

}  // namespace ldft
