// Layer 3 (operators): Ewald sum of point charges Z_a in a neutralising background (Hartree units).
//
//   E = 1/2 sum_{a,b} Z_a Z_b sum'_R erfc(sqrt(eta) d)/d            d = |r_a - r_b + R|
//     + 2 pi / Omega sum_{G != 0} exp(-G^2 / 4 eta) / G^2 |S(G)|^2  S(G) = sum_a Z_a exp(i G.r_a)
//     - sqrt(eta / pi) sum_a Z_a^2  -  pi (sum_a Z_a)^2 / (2 Omega eta)
//
// Both sums are carried to erfc(7) ~ 4e-23, so the result does not depend on eta to rounding.
// Evaluated on the host (OpenMP): once per geometry, O(N^2) with a small prefactor.
#pragma once
#include <vector>

#include "core/mat3.hpp"
#include "crystal/lattice.hpp"

namespace ldft {

struct EwaldResult {
  double energy = 0.0;
  std::vector<Vec3> forces;  // -dE/dr_a, Ha/Bohr
  Mat3 stress{};             // -(1/Omega) dE/d eps, Ha/Bohr^3
};

class Ewald {
 public:
  // eta_scale multiplies the default splitting parameter (tests of the invariance).
  static EwaldResult compute(const Lattice& lat, const std::vector<Vec3>& cart, const std::vector<double>& z,
                             double eta_scale = 1.0);
};

}  // namespace ldft
