#include "operators/coulomb_2d.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/error.hpp"
#include "core/mat3.hpp"

namespace ldft {

std::size_t Coulomb2D::arena_bytes(const PwBasis& basis) {
  const std::size_t raw = static_cast<std::size_t>(basis.ng()) * sizeof(double);
  const std::size_t aligned = (raw + 255) & ~std::size_t(255);
  return 2 * aligned + 512;
}

Coulomb2D::Coulomb2D(Device& dev, const PwBasis& basis) : lat_(basis.lattice()), ng_(basis.ng()) {
  const Mat3& A = lat_.a();
  const double a0 = lat_.a_len(0);
  const double a1 = lat_.a_len(1);
  const double a2 = lat_.a_len(2);
  LDFT_REQUIRE(a0 > 0.0 && a1 > 0.0 && a2 > 0.0, "coulomb_truncation='2d': degenerate lattice");
  LDFT_REQUIRE(std::fabs(A.m[0][2]) <= 1e-8 * a0 && std::fabs(A.m[1][2]) <= 1e-8 * a1 &&
                   std::fabs(A.m[2][0]) <= 1e-8 * a2 && std::fabs(A.m[2][1]) <= 1e-8 * a2 && A.m[2][2] > 0.0,
               "coulomb_truncation='2d' requires a0, a1 in the xy-plane and a2 = (0, 0, L_z) with L_z > 0");

  Lz_ = A.m[2][2];
  lz_ = 0.5 * Lz_;
  area_ = norm(cross(Vec3{{A.m[0][0], A.m[0][1], A.m[0][2]}}, Vec3{{A.m[1][0], A.m[1][1], A.m[1][2]}}));
  LDFT_REQUIRE(area_ > 0.0, "coulomb_truncation='2d': zero in-plane area");

  // Sohier, Calandra & Mauri, PRB 96, 075448 (2017), Eqs. (24) and (61):
  //   f_2D(G) = 1 - cos(G_z l_z) exp(-G_par l_z) = 1 - (-1)^{m_3} exp(-G_par l_z),
  //   f_2D(G) * beta(G) = (G^2 l_z / (2 G_par)) * (1 - f_2D(G))  (G_par >= 1e-8; 0 otherwise).
  const GSphere& sph = basis.rho_sphere();
  std::vector<double> f2d(ng_, 0.0);
  std::vector<double> f2d_beta(ng_, 0.0);
  for (int g = 0; g < ng_; ++g) {
    const double g2 = sph.q2[g];
    if (g2 < 1e-14) {
      f2d[g] = 0.0;
      f2d_beta[g] = 0.0;
      continue;
    }
    const double gx = sph.q[3 * g];
    const double gy = sph.q[3 * g + 1];
    const double gpar = std::hypot(gx, gy);
    const i32 m3 = sph.miller[3 * g + 2];
    const double c = (m3 & 1) ? -1.0 : 1.0;
    const double ce = c * std::exp(-gpar * lz_);
    f2d[g] = 1.0 - ce;
    f2d_beta[g] = (gpar >= 1e-8) ? (0.5 * g2 * lz_ / gpar) * ce : 0.0;
  }

  Arena& ar = dev.arena();
  d_f2d_ = ar.alloc<double>(ng_);
  d_f2d_beta_ = ar.alloc<double>(ng_);
  dev.upload(d_f2d_, f2d.data(), static_cast<std::size_t>(ng_) * sizeof(double));
  dev.upload(d_f2d_beta_, f2d_beta.data(), static_cast<std::size_t>(ng_) * sizeof(double));
}

double Coulomb2D::min_ion_span_z(const Lattice& lat, const AtomList& atoms) {
  const int nat = atoms.natoms();
  if (nat <= 1) return 0.0;
  std::vector<double> s(nat);
  for (int a = 0; a < nat; ++a) {
    double x = atoms.frac()[a][2];
    x -= std::floor(x);
    if (x >= 1.0) x = 0.0;
    s[a] = x;
  }
  std::sort(s.begin(), s.end());
  double max_gap = 1.0 + s.front() - s.back();
  for (int i = 0; i + 1 < nat; ++i) max_gap = std::max(max_gap, s[i + 1] - s[i]);
  const double span_frac = std::max(0.0, 1.0 - max_gap);
  const Mat3& A = lat.a();
  const double area = norm(cross(Vec3{{A.m[0][0], A.m[0][1], A.m[0][2]}}, Vec3{{A.m[1][0], A.m[1][1], A.m[1][2]}}));
  const double d_perp = area > 0.0 ? lat.volume() / area : lat.a_len(2);
  return span_frac * d_perp;
}

void Coulomb2D::validate_atoms(const AtomList& atoms, const SpeciesTables& tables) const {
  (void)tables;
  const double span = min_ion_span_z(lat_, atoms);
  LDFT_REQUIRE(span < lz_, "coulomb_truncation='2d': atomic z-span ("
                               << span << " Bohr) must be strictly less than L_z/2 (" << lz_
                               << " Bohr); increase cell vacuum along z");
}

}  // namespace ldft
