// Layer 2 (crystal): the Bravais lattice and its reciprocal.
#pragma once
#include "core/mat3.hpp"

namespace ldft {

class Lattice {
 public:
  Lattice() = default;
  // rows of `a` are the lattice vectors in Bohr
  explicit Lattice(const Mat3& a);

  const Mat3& a() const { return a_; }
  // rows are the reciprocal vectors b_i, a_i . b_j = 2 pi delta_ij
  const Mat3& b() const { return b_; }
  double volume() const { return vol_; }

  Vec3 frac_to_cart(const Vec3& x) const { return vecmat(x, a_); }
  // Cartesian wave vector of reciprocal coordinates m (m B)
  Vec3 recip_to_cart(const Vec3& m) const { return vecmat(m, b_); }
  double a_len(int i) const { return norm(Vec3{{a_.m[i][0], a_.m[i][1], a_.m[i][2]}}); }

 private:
  Mat3 a_{}, b_{};
  double vol_ = 0.0;
};

}  // namespace ldft
