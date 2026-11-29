// Layer 2 (crystal): plane waves inside a cutoff sphere and the FFT grid that holds them.
#pragma once
#include <array>
#include <vector>

#include "core/mat3.hpp"
#include "core/types.hpp"
#include "crystal/lattice.hpp"

namespace ldft {

struct GSphere {
  std::vector<i32> miller;     // [n][3] integer reciprocal coordinates m
  std::vector<double> q2;      // |(k + m) B|^2
  std::vector<double> q;       // [n][3] Cartesian (k + m) B
  std::vector<i32> fft_index;  // position in the FFT box, filled by assign_fft_index
  int n() const { return static_cast<int>(q2.size()); }
};

// All integer m with |(k + m) B|^2 <= q2max, sorted by |q|^2, ties by Miller index.
GSphere enumerate_sphere(const Lattice& lat, const Vec3& kfrac, double q2max);

// Recompute q and q2 of the same Miller indices in another lattice (the plane-wave set is kept).
void recompute_cartesian(GSphere& sphere, const Lattice& lat, const Vec3& kfrac);

// Smallest n >= `n` whose prime factors are 2, 3 and 5.
int good_fft_order(int n);

// Grid that holds every G of the sphere without wrap-around: 2 max|m_i| + 1, rounded up by good_fft_order.
std::array<int, 3> fft_dims_for(const GSphere& sphere);
// The same for the sphere enumerate_sphere(lat, 0, q2max) would give, without building it.
std::array<int, 3> fft_dims_for(const Lattice& lat, double q2max);

// fft_index = ((m1 mod n1) n2 + (m2 mod n2)) n3 + (m3 mod n3); fails if the sphere does not fit.
void assign_fft_index(GSphere& sphere, const std::array<int, 3>& dims);

}  // namespace ldft
