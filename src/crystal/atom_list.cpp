#include "crystal/atom_list.hpp"

#include "core/error.hpp"

namespace ldft {

AtomList::AtomList(Device& dev, const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac)
    : species_(species), frac_(frac) {
  LDFT_REQUIRE(!species.empty() && species.size() == frac.size(), "atom list: species and positions do not match");
  std::vector<double> flat;
  std::vector<i32> sp;
  for (std::size_t a = 0; a < frac.size(); ++a) {
    cart_.push_back(lat.frac_to_cart(frac[a]));
    for (int c = 0; c < 3; ++c) flat.push_back(cart_.back()[c]);
    sp.push_back(species[a]);
  }
  d_cart_ = dev.arena().alloc<double>(flat.size());
  d_species_ = dev.arena().alloc<i32>(sp.size());
  dev.upload(d_cart_, flat.data(), flat.size() * sizeof(double));
  dev.upload(d_species_, sp.data(), sp.size() * sizeof(i32));
}

void AtomList::set_positions(Device& dev, const Lattice& lat, const std::vector<Vec3>& frac) {
  LDFT_REQUIRE(frac.size() == species_.size(), "atom list: the number of atoms cannot change");
  frac_ = frac;
  std::vector<double> flat;
  for (std::size_t a = 0; a < frac.size(); ++a) {
    cart_[a] = lat.frac_to_cart(frac[a]);
    for (int c = 0; c < 3; ++c) flat.push_back(cart_[a][c]);
  }
  dev.upload(d_cart_, flat.data(), flat.size() * sizeof(double));
}

int AtomList::count(int s) const {
  int n = 0;
  for (int x : species_) n += (x == s);
  return n;
}

}  // namespace ldft
