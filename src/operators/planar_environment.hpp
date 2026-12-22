// Layer 3: fixed planar counterelectrode and the longitudinal (G_parallel=0) response
// of an ion-free dielectric interval. All energies in Hartree and lengths in Bohr.
#pragma once

#include "operators/dipole.hpp"

namespace ldft {

struct PlanarOptions {
  double charge = 0.0;  // +q removes q electrons; counterplane carries -q
  double sheet = -1.0;  // fractional z; negative when absent
  double epsilon = 1.0, zmin = -1.0, zmax = -1.0;
  bool active() const { return sheet >= 0.0 || epsilon > 1.0; }
};

struct PlanarState {
  double countercharge = 0.0, solvation = 0.0;
  double reference = 0.0;  // partial dE/dq excluding the sawtooth, at fixed rho
};

class PlanarEnvironment {
 public:
  PlanarEnvironment(const PlanarOptions& opt, const RhoGrid& grid, const SpeciesTables& tables,
                    const AtomList& atoms, const std::vector<Species>& species, const DipoleCorrection* dipole,
                    bool truncated);
  void validate(const AtomList& atoms) const;
  void update(const AtomList& atoms);
  int side() const { return side_; }
  double sheet() const { return opt_.sheet; }
  double charge() const { return opt_.charge; }
  // rho is the sum of valence spin densities averaged in xy. Optional outputs are
  // dE/d(rho dV) and the additional Hellmann-Feynman forces (added to the input).
  PlanarState evaluate(const std::vector<double>& rho, std::vector<double>* v = nullptr,
                       std::vector<Vec3>* forces = nullptr) const;
  VacuumLevels vacuum(double fermi, const std::vector<double>& v, const std::vector<double>& rho) const;

 private:
  struct Slice {
    int last;  // include electronic planes 0..last in order from the sawtooth jump
    double coefficient, ion, z;
    bool include_sheet;
  };
  double branch(double z) const;
  double kernel(double dz) const;
  double kernel_derivative(double dz) const;
  void bounds(const AtomList& atoms, double& low, double& high) const;
  PlanarOptions opt_;
  const SpeciesTables& tables_;
  const DipoleCorrection* dipole_;
  bool truncated_;
  double length_, area_, cut_, center_, low_, high_, solvent_low_, solvent_high_;
  double ion_sheet_ = 0.0;
  int nz_, first_, side_ = 0;
  std::vector<double> sheet_kernel_, ion_z_, ion_valence_, aug_radius_;
  std::vector<Slice> slices_;
};

}  // namespace ldft
