#pragma once
#include "core/device.hpp"
#include "numerics/quartet_list.hpp"
#include "numerics/direct_gaussian.hpp"

namespace ldft::molecular {
// Device arrays. The ncart by nsph Cartesian-to-spherical transform is column major.
// The caller generates atom-centred quadrature in Bohr and volumes in Bohr cubed.
struct GridTiles;
struct MoleculeView {
  const Gaussian* basis;
  const Primitive* primitives;
  const Nucleus* atoms;
  const double* cart_to_sph;
  const double* points_xyzw;
  int ncart, nsph, natoms, npoints, nocc;
  double nuclear_repulsion;
  const GridTiles* tiles=nullptr;
  const int* tile_indices=nullptr;
};
struct MolecularScfResult { bool converged; int iterations; double energy, density_rms; };
// Writes the last orbital density and energy-weighted density in the Cartesian basis.
// Energy includes nuclear repulsion. Dispersion is a geometry-only correction applied separately.
MolecularScfResult molecular_scf(Device& dev,const MoleculeView& m,double* density,double* weighted,
                                 const QuartetList& quartets,int max_iter=120,double density_tol=1e-9,double energy_tol=1e-10);
struct GaussianMolecule;
std::vector<double> nested_pbe_guess(const GaussianMolecule& target,bool extra_radial=false);
class MolecularFit;
MolecularScfResult molecular_seed_pbe_scf(Device&,const MoleculeView&,double*,double*,MolecularFit&,
                                          double* occupied,const std::vector<int>& parent);
MolecularScfResult molecular_df_scf(Device&,const MoleculeView&,double* density,double* weighted,
                                    MolecularFit&,double* occupied,const double* initial=nullptr);
}
