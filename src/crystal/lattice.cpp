#include "crystal/lattice.hpp"

#include <cmath>

#include "core/constants.hpp"
#include "core/error.hpp"

namespace ldft {

Lattice::Lattice(const Mat3& a) : a_(a) {
  const double d = det(a);
  LDFT_REQUIRE(std::fabs(d) > 1e-10, "lattice vectors are linearly dependent");
  vol_ = std::fabs(d);
  // B = 2 pi inv(A)^T
  Mat3 inv_t = transpose(inverse(a));
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) b_.m[i][j] = kTwoPi * inv_t.m[i][j];
}

}  // namespace ldft
