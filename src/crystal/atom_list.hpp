// Layer 2 (crystal): the atoms of the cell, on the host and on the device.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "core/mat3.hpp"
#include "crystal/lattice.hpp"

namespace ldft {

class AtomList {
 public:
  AtomList(Device& dev, const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac);

  int natoms() const { return static_cast<int>(species_.size()); }
  const std::vector<int>& species() const { return species_; }
  const std::vector<Vec3>& frac() const { return frac_; }
  const std::vector<Vec3>& cart() const { return cart_; }
  // atoms of species s
  int count(int s) const;
  // New fractional positions of the same atoms (host and device).
  void set_positions(Device& dev, const Lattice& lat, const std::vector<Vec3>& frac);

  const double* d_cart() const { return d_cart_; }    // [natoms][3], Bohr
  const i32* d_species() const { return d_species_; }  // [natoms]

 private:
  std::vector<int> species_;
  std::vector<Vec3> frac_, cart_;
  double* d_cart_ = nullptr;
  i32* d_species_ = nullptr;
};

}  // namespace ldft
