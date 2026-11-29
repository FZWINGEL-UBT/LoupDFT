#pragma once
#include <vector>
#include "numerics/direct_gaussian.hpp"
namespace ldft::molecular {
struct GaussianMolecule {
  int nsph=0, nocc=0;
  double nuclear_repulsion=0;
  std::vector<Nucleus> nuclei;
  std::vector<Gaussian> orbitals;
  std::vector<Primitive> primitives;
  std::vector<int> ao_to_atom, grid_owner;
  std::vector<double> transform, points_xyzw;
};
GaussianMolecule prepare_def2(const std::vector<Nucleus>& atoms,int charge=0,int radial_order=75);
}
