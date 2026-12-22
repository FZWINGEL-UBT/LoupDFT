// F. L. Hirshfeld, Theor. Chim. Acta 44, 129-138 (1977), doi:10.1007/BF00549096.
// Periodic pseudo-valence variant: all images of each UPF proatom share one atomic label.
#include "derived/hirshfeld.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "core/error.hpp"

namespace ldft {
namespace {

// PP_RHOATOM tabulates 4 pi r^2 rho. Interpolate the true density, including the finite
// r -> 0 limit; clip negative proatom noise, never the signed SCF density. A coarse index
// into the original radial mesh avoids a binary search at every grid point.
struct Proatom {
  const std::vector<double>& r;
  std::vector<double> density;
  std::vector<int> index;
  double radius;

  explicit Proatom(const Species& s) : r(s.r), density(s.mesh()) {
    int last = -1;
    for (int j = 0; j < s.mesh(); ++j) {
      LDFT_REQUIRE(r[j] >= 0 && (!j || r[j] > r[j-1]), "Hirshfeld needs an increasing UPF mesh: " << s.path);
      LDFT_REQUIRE(std::isfinite(s.rho_atom[j]), "non-finite PP_RHOATOM: " << s.path);
      if (r[j] == 0) continue;
      density[j] = std::max(0.0, s.rho_atom[j]) / (4 * std::numbers::pi * r[j] * r[j]);
      if (density[j] > 1e-20) last = j;
    }
    LDFT_REQUIRE(last > 0, "Hirshfeld needs a nonempty PP_RHOATOM: " << s.path);
    if (r[0] == 0) density[0] = density[1];
    radius = r[std::min(last + 1, s.mesh() - 1)];
    int j = 0;
    for (int k = 0; k <= 64 * radius; ++k) {
      while (r[j + 1] < k / 64.0) ++j;
      index.push_back(j);
    }
  }

  double operator()(double d) const {
    if (d <= r[0]) return density[0];
    int j = index[static_cast<int>(64 * d)];
    while (r[j + 1] < d) ++j;
    return density[j] + (density[j + 1] - density[j]) * ((d - r[j]) / (r[j + 1] - r[j]));
  }
};

int wrap(int i, int n) { return (i % n + n) % n; }

// In far vacuum some short UPF meshes end before *any* proatom reaches a point. Only
// for that undefined 0/0 use a Voronoi partition, sharing ties to preserve symmetry.
// Nearest fractional rounding alone would be incorrect on a nonorthogonal lattice.
void vacuum_weights(const Lattice& lat, const Vec3& extent, const Vec3& p,
                    const std::vector<Vec3>& sites, std::vector<double>& dist) {
  double best = 1e300;
  for (size_t a = 0; a < sites.size(); ++a) {
    Vec3 d;
    for (int l = 0; l < 3; ++l) d[l] = std::remainder(p[l] - sites[a][l], 1.0);
    const double bound = std::min(best, norm(lat.frac_to_cart(d))) + 1e-12;
    double nearest = 1e300;
    for (int i = std::ceil(d[0] - extent[0] * bound); i <= d[0] + extent[0] * bound; ++i)
      for (int j = std::ceil(d[1] - extent[1] * bound); j <= d[1] + extent[1] * bound; ++j)
        for (int k = std::ceil(d[2] - extent[2] * bound); k <= d[2] + extent[2] * bound; ++k)
          nearest = std::min(nearest, norm(lat.frac_to_cart({{d[0] - i, d[1] - j, d[2] - k}})));
    dist[a] = nearest;
    best = std::min(best, nearest);
  }
  int count = 0;
  for (double d : dist) count += d <= best + 1e-12;
  for (double& d : dist) d = d <= best + 1e-12 ? 1.0 / count : 0.0;
}

}  // namespace

std::vector<double> hirshfeld(const Lattice& lat, const std::array<int, 3>& dims,
                              const std::vector<int>& atom_species, const std::vector<Vec3>& atom_frac,
                              const std::vector<Species>& species, int nspin, const double* rho) {
  const auto [nx, ny, nz] = dims;
  const int na = static_cast<int>(atom_species.size());
  const size_t plane = static_cast<size_t>(ny) * nz, nfft = plane * nx;
  const double dv = lat.volume() / nfft;
  std::vector<Proatom> tables;
  for (const auto& s : species) tables.emplace_back(s);
  // |delta s_i| <= R |b_i| / (2 pi) bounds every intersecting grid point, even when
  // the radial support contains more than one complete cell in a lattice direction.
  Vec3 extent;
  for (int l = 0; l < 3; ++l) {
    const auto& b = lat.b().m[l];
    extent[l] = norm({{b[0], b[1], b[2]}}) / (2 * std::numbers::pi);
  }
  std::vector<double> partial(static_cast<size_t>(nx) * 2 * na);
#pragma omp parallel
  {
    std::vector<double> promol(plane), weights(na);
#pragma omp for schedule(static)
    for (int x = 0; x < nx; ++x) {
      double* sum = partial.data() + static_cast<size_t>(x) * 2 * na;
      const double* up = rho + x * plane;
      const double* down = nspin == 2 ? up + nfft : nullptr;
      std::fill(promol.begin(), promol.end(), 0.0);
      // Stream atom stencils twice, not a [natoms,nfft] weight array: first sum the
      // proatoms, then integrate each image's share directly into its owner's moments.
      auto visit = [&](auto add) {
        for (int a = 0; a < na; ++a) {
          const auto& t = tables[atom_species[a]];
          const auto& f = atom_frac[a];
          const double sx = static_cast<double>(x) / nx - f[0], r = t.radius;
          const int y0 = std::ceil(ny * (f[1] - r * extent[1])), y1 = std::floor(ny * (f[1] + r * extent[1]));
          const int z0 = std::ceil(nz * (f[2] - r * extent[2])), z1 = std::floor(nz * (f[2] + r * extent[2]));
          for (int i = std::ceil(sx - r * extent[0]); i <= sx + r * extent[0]; ++i)
            for (int y = y0; y <= y1; ++y) {
              const size_t row = static_cast<size_t>(wrap(y, ny)) * nz;
              const double sy = static_cast<double>(y) / ny - f[1];
              for (int z = z0; z <= z1; ++z) {
                const Vec3 v = lat.frac_to_cart({{sx - i, sy, static_cast<double>(z) / nz - f[2]}});
                const double r2 = dot(v, v);
                if (r2 <= r * r) add(a, row + wrap(z, nz), t(std::sqrt(r2)));
              }
            }
        }
      };
      visit([&](int, size_t j, double value) { promol[j] += value; });
      auto accumulate = [&](int a, size_t j, double w) {
        const double dn = down ? down[j] : 0;
        sum[2 * a] += w * (up[j] + dn);
        if (down) sum[2 * a + 1] += w * (up[j] - dn);
      };
      visit([&](int a, size_t j, double value) {
        if (value > 0) accumulate(a, j, value / promol[j]);
      });
      for (size_t j = 0; j < plane; ++j) {
        if (promol[j] > 0) continue;
        const Vec3 p{{double(x) / nx, double(j / nz) / ny, double(j % nz) / nz}};
        vacuum_weights(lat, extent, p, atom_frac, weights);
        for (int a = 0; a < na; ++a) accumulate(a, j, weights[a]);
      }
    }
  }
  std::vector<double> labels(2 * na);
  for (int x = 0; x < nx; ++x)
    for (int j = 0; j < 2 * na; ++j) labels[j] += dv * partial[static_cast<size_t>(x) * 2 * na + j];
  for (int a = 0; a < na; ++a) labels[2 * a] = species[atom_species[a]].zval - labels[2 * a];
  return labels;
}

}  // namespace ldft
