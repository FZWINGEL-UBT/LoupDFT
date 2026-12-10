#pragma once
#include <vector>
#include <utility>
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
std::pair<const double*,int> angular_shell(int ir,int nr);
std::pair<double,double> radial_shell(int ir,int nr);
void build_device_grid(GaussianMolecule&,int radial_order);
void build_device_seed_grid(GaussianMolecule&,int radial_order);
GaussianMolecule prepare_def2(const std::vector<Nucleus>& atoms,int charge,int radial_order,bool device_grid);
GaussianMolecule prepare_def2(const std::vector<Nucleus>& atoms,int charge=0,int radial_order=75);
}
