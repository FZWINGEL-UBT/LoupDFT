// Layer 0 (core): 3-vectors and 3x3 matrices (host and device).
#pragma once
#include <cmath>

#include "core/types.hpp"

namespace ldft {

struct Vec3 {
  double v[3];
  LDFT_HD double& operator[](int i) { return v[i]; }
  LDFT_HD double operator[](int i) const { return v[i]; }
};

// Row-major 3x3 matrix. For a lattice the rows are the lattice vectors.
struct Mat3 {
  double m[3][3];
};

LDFT_HD inline double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
LDFT_HD inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
LDFT_HD inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}

LDFT_HD inline double det(const Mat3& a) {
  return a.m[0][0] * (a.m[1][1] * a.m[2][2] - a.m[1][2] * a.m[2][1]) -
         a.m[0][1] * (a.m[1][0] * a.m[2][2] - a.m[1][2] * a.m[2][0]) +
         a.m[0][2] * (a.m[1][0] * a.m[2][1] - a.m[1][1] * a.m[2][0]);
}

LDFT_HD inline Mat3 transpose(const Mat3& a) {
  Mat3 t;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) t.m[i][j] = a.m[j][i];
  return t;
}

LDFT_HD inline Mat3 inverse(const Mat3& a) {
  const double d = det(a);
  Mat3 r;
  r.m[0][0] = (a.m[1][1] * a.m[2][2] - a.m[1][2] * a.m[2][1]) / d;
  r.m[0][1] = (a.m[0][2] * a.m[2][1] - a.m[0][1] * a.m[2][2]) / d;
  r.m[0][2] = (a.m[0][1] * a.m[1][2] - a.m[0][2] * a.m[1][1]) / d;
  r.m[1][0] = (a.m[1][2] * a.m[2][0] - a.m[1][0] * a.m[2][2]) / d;
  r.m[1][1] = (a.m[0][0] * a.m[2][2] - a.m[0][2] * a.m[2][0]) / d;
  r.m[1][2] = (a.m[0][2] * a.m[1][0] - a.m[0][0] * a.m[1][2]) / d;
  r.m[2][0] = (a.m[1][0] * a.m[2][1] - a.m[1][1] * a.m[2][0]) / d;
  r.m[2][1] = (a.m[0][1] * a.m[2][0] - a.m[0][0] * a.m[2][1]) / d;
  r.m[2][2] = (a.m[0][0] * a.m[1][1] - a.m[0][1] * a.m[1][0]) / d;
  return r;
}

LDFT_HD inline Mat3 matmul(const Mat3& a, const Mat3& b) {
  Mat3 r;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
  return r;
}

// Row vector times matrix: (x M)_j = sum_i x_i M_ij. Fractional -> Cartesian with M = lattice rows.
LDFT_HD inline Vec3 vecmat(const Vec3& x, const Mat3& a) {
  return {{x[0] * a.m[0][0] + x[1] * a.m[1][0] + x[2] * a.m[2][0], x[0] * a.m[0][1] + x[1] * a.m[1][1] + x[2] * a.m[2][1],
           x[0] * a.m[0][2] + x[1] * a.m[1][2] + x[2] * a.m[2][2]}};
}

}  // namespace ldft
