#include "crystal/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <limits>
#include <unordered_map>

#include "core/constants.hpp"

#include "core/error.hpp"

namespace ldft {
namespace {

int det3i(const int w[3][3]) {
  return w[0][0] * (w[1][1] * w[2][2] - w[1][2] * w[2][1]) - w[0][1] * (w[1][0] * w[2][2] - w[1][2] * w[2][0]) +
         w[0][2] * (w[1][0] * w[2][1] - w[1][1] * w[2][0]);
}

// The Cartesian test below remains the definition of a match. For any fractional
// minimum-image displacement d that passes it, |d_i| <= tol |b_i| / (2 pi).
// Insert a boundary atom into every bin its tolerance neighborhood intersects.
// Each query then visits one bucket. Insertion order preserves first-atom ties.
class AtomBins {
 public:
  AtomBins(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac, double tol) {
    if (frac.size() < 24 || !(tol > 0.0) || !std::isfinite(tol)) return;
    for (const Vec3& p : frac)
      for (double x : p.v)
        if (!(std::fabs(x) <= kCoordinateBound)) return;
    double scale = 0.0;
    for (int i = 0; i < 3; ++i) scale += lat.a_len(i);
    const double eps = std::numeric_limits<double>::epsilon();
    const int target = std::min(256, static_cast<int>(2 * std::cbrt(frac.size())) + 1);
    double radius[3];
    for (int i = 0; i < 3; ++i) {
      const double* b = lat.b().m[i];
      const double dual = std::sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2]) / kTwoPi;
      if (!(scale * dual < 1e6)) return;
      radius[i] = (tol + 16 * eps * scale) * dual * (1.0 + 1e-8) + 32 * eps * kCoordinateBound;
      dims_[i] = std::max(1, static_cast<int>(std::min(double(target), 0.49 / radius[i])));
    }
    buckets_.reserve(frac.size() * 2);
    for (int j = 0; j < static_cast<int>(frac.size()); ++j) {
      int bins[3][3], counts[3];
      for (int a = 0; a < 3; ++a) {
        const int n = dims_[a];
        const double u = frac[j][a] - std::floor(frac[j][a]);
        const int lo = n == 1 ? 0 : static_cast<int>(std::floor((u - radius[a])*n));
        const int hi = n == 1 ? 0 : static_cast<int>(std::floor((u + radius[a])*n));
        counts[a] = 0;
        for (int k = lo; k <= hi; ++k) bins[a][counts[a]++] = (k+n)%n;
      }
      for (int a = 0; a < counts[0]; ++a)
        for (int b = 0; b < counts[1]; ++b)
          for (int c = 0; c < counts[2]; ++c)
            buckets_[key(species[j], bins[0][a], bins[1][b], bins[2][c])].push_back(j);
    }
  }

  // nullptr selects the original exhaustive algorithm. An empty bucket has no candidates.
  const std::vector<int>* candidates(const double x[3], int species) const {
    if (buckets_.empty()) return nullptr;
    int e[3];
    for (int a = 0; a < 3; ++a) {
      if (!(std::fabs(x[a]) <= kCoordinateBound)) return nullptr;
      const int n = dims_[a];
      const int j = static_cast<int>((x[a] - std::floor(x[a])) * n);
      e[a] = j == n ? 0 : j;
    }
    const auto it = buckets_.find(key(species, e[0], e[1], e[2]));
    return it == buckets_.end() ? &empty_ : &it->second;
  }

 private:
  static constexpr double kCoordinateBound = 65536.0;
  int dims_[3]{1,1,1};
  std::unordered_map<std::uint64_t,std::vector<int>> buckets_;
  const std::vector<int> empty_;

  std::uint64_t key(int species, int a, int b, int c) const {
    return (std::uint64_t(static_cast<std::uint32_t>(species)) << 32) |
           static_cast<std::uint32_t>((a*dims_[1]+b)*dims_[2]+c);
  }
};


// For each atom a its image under (w, t), or an empty vector if the atoms do not map onto themselves.
std::vector<int> map_atoms(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac,
                           const int w[3][3], const double t[3], double tol, const AtomBins& bins) {
  const int n = static_cast<int>(frac.size());
  std::vector<int> img(n, -1);
  for (int a = 0; a < n; ++a) {
    double x[3];
    for (int i = 0; i < 3; ++i) x[i] = w[i][0] * frac[a][0] + w[i][1] * frac[a][1] + w[i][2] * frac[a][2] + t[i];
    auto matches = [&](int b) {
      Vec3 d{{x[0] - frac[b][0], x[1] - frac[b][1], x[2] - frac[b][2]}};
      for (int i = 0; i < 3; ++i) d[i] -= std::round(d[i]);
      return norm(lat.frac_to_cart(d)) < tol;
    };
    if (const auto* candidates = bins.candidates(x, species[a])) {
      for (int b : *candidates) {
        if (matches(b)) { img[a] = b; break; }
      }
    } else {
      for (int b = 0; b < n; ++b) {
        if (species[b] == species[a] && matches(b)) { img[a] = b; break; }
      }
    }
    if (img[a] < 0) return {};
  }
  return img;
}

}  // namespace

Symmetry::Symmetry() {
  SymOp e{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {0.0, 0.0, 0.0}};
  ops_.push_back(e);
  // the identity's atom map is filled by the users that know the atom count (image() is only called
  // for symmetrisation, which is skipped for a single operation)
}

Symmetry Symmetry::from_ops(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac,
                            std::vector<SymOp> ops, double tol) {
  Symmetry s;
  const AtomBins bins(lat, species, frac, tol);
  s.ops_ = std::move(ops);
  s.map_.clear();
  for (const SymOp& o : s.ops_) {
    std::vector<int> img = map_atoms(lat, species, frac, o.w, o.t, tol, bins);
    LDFT_REQUIRE(!img.empty(), "a symmetry operation does not map the atoms onto themselves");
    s.map_.push_back(std::move(img));
  }
  return s;
}

bool Symmetry::remap(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac, double tol) {
  const AtomBins bins(lat, species, frac, tol);
  std::vector<std::vector<int>> map;
  for (const SymOp& o : ops_) {
    std::vector<int> img = map_atoms(lat, species, frac, o.w, o.t, tol, bins);
    if (img.empty()) return false;
    map.push_back(std::move(img));
  }
  map_ = std::move(map);
  return true;
}

Symmetry Symmetry::find(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac,
                        double tol) {
  const AtomBins bins(lat, species, frac, tol);
  const Mat3& A = lat.a();
  double g[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) g[i][j] = A.m[i][0] * A.m[j][0] + A.m[i][1] * A.m[j][1] + A.m[i][2] * A.m[j][2];
  // images of the basis vectors: integer vectors of the same length (column j of W)
  const int range = 3;
  std::vector<std::array<int, 3>> cand[3];
  for (int j = 0; j < 3; ++j)
    for (int a = -range; a <= range; ++a)
      for (int b = -range; b <= range; ++b)
        for (int c = -range; c <= range; ++c) {
          const int v[3] = {a, b, c};
          double l2 = 0.0;
          for (int p = 0; p < 3; ++p)
            for (int q = 0; q < 3; ++q) l2 += v[p] * g[p][q] * v[q];
          if (std::fabs(l2 - g[j][j]) < 2.0 * tol * std::sqrt(g[j][j]) + tol * tol) cand[j].push_back({a, b, c});
        }
  auto dotg = [&](const std::array<int, 3>& u, const std::array<int, 3>& v) {
    double s = 0.0;
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q < 3; ++q) s += u[p] * g[p][q] * v[q];
    return s;
  };
  const double mtol = [&] {
    double m = 0.0;
    for (int i = 0; i < 3; ++i) m = std::max(m, g[i][i]);
    return 2.0 * tol * std::sqrt(m) + tol * tol;
  }();

  // the least populated species fixes the candidate translations
  std::map<int, int> count;
  for (int s : species) ++count[s];
  int ref_species = species[0];
  for (const auto& kv : count)
    if (kv.second < count[ref_species]) ref_species = kv.first;
  int a0 = 0;
  while (species[a0] != ref_species) ++a0;

  Symmetry out;
  out.ops_.clear();
  out.map_.clear();
  for (const auto& c0 : cand[0])
    for (const auto& c1 : cand[1]) {
      if (std::fabs(dotg(c0, c1) - g[0][1]) > mtol) continue;
      for (const auto& c2 : cand[2]) {
        if (std::fabs(dotg(c0, c2) - g[0][2]) > mtol || std::fabs(dotg(c1, c2) - g[1][2]) > mtol) continue;
        SymOp o{};
        for (int i = 0; i < 3; ++i) {
          o.w[i][0] = c0[i];
          o.w[i][1] = c1[i];
          o.w[i][2] = c2[i];
        }
        if (std::abs(det3i(o.w)) != 1) continue;
        for (std::size_t b = 0; b < frac.size(); ++b) {
          if (species[b] != ref_species) continue;
          for (int i = 0; i < 3; ++i) {
            const double wx = o.w[i][0] * frac[a0][0] + o.w[i][1] * frac[a0][1] + o.w[i][2] * frac[a0][2];
            o.t[i] = frac[b][i] - wx;
            o.t[i] -= std::floor(o.t[i] + 1e-9);
            if (o.t[i] > 1.0 - 1e-9) o.t[i] = 0.0;
          }
          std::vector<int> img = map_atoms(lat, species, frac, o.w, o.t, tol, bins);
          if (!img.empty()) {
            out.ops_.push_back(o);
            out.map_.push_back(std::move(img));
          }
        }
      }
    }
  LDFT_REQUIRE(!out.ops_.empty(), "symmetry search found no operation (not even the identity)");
  // identity first
  for (std::size_t s = 0; s < out.ops_.size(); ++s) {
    const SymOp& o = out.ops_[s];
    const bool id = o.w[0][0] == 1 && o.w[1][1] == 1 && o.w[2][2] == 1 && o.w[0][1] == 0 && o.w[0][2] == 0 &&
                    o.w[1][0] == 0 && o.w[1][2] == 0 && o.w[2][0] == 0 && o.w[2][1] == 0 &&
                    std::fabs(o.t[0]) + std::fabs(o.t[1]) + std::fabs(o.t[2]) < 1e-8;
    if (id) {
      std::swap(out.ops_[0], out.ops_[s]);
      std::swap(out.map_[0], out.map_[s]);
      break;
    }
  }
  return out;
}

Symmetry Symmetry::grid_compatible(const std::array<int, 3>& d) const {
  Symmetry out;
  out.ops_.clear();
  out.map_.clear();
  for (std::size_t s = 0; s < ops_.size(); ++s) {
    const SymOp& o = ops_[s];
    bool ok = true;
    for (int i = 0; i < 3 && ok; ++i) {
      // the grid point j / n_j along axis j goes to W_ij / n_j along axis i: must be a multiple of 1 / n_i
      for (int j = 0; j < 3; ++j)
        if ((o.w[i][j] * d[i]) % d[j] != 0) ok = false;
      const double x = o.t[i] * d[i];
      if (std::fabs(x - std::round(x)) > 1e-5) ok = false;
    }
    if (ok) {
      out.ops_.push_back(o);
      if (s < map_.size()) out.map_.push_back(map_[s]);
    }
  }
  LDFT_REQUIRE(!out.ops_.empty(), "no symmetry operation is compatible with the FFT grid (the identity is missing)");
  return out;
}

Symmetry Symmetry::dipole_compatible(int axis) const {
  LDFT_REQUIRE(axis >= 0 && axis < 3, "dipole_compatible: axis must be 0, 1 or 2");
  Symmetry out;
  out.ops_.clear();
  out.map_.clear();
  for (std::size_t s = 0; s < ops_.size(); ++s) {
    const SymOp& o = ops_[s];
    bool ok = std::fabs(o.t[axis] - std::round(o.t[axis])) < 1e-6;
    for (int j = 0; j < 3 && ok; ++j) {
      const int want = (j == axis) ? 1 : 0;
      if (o.w[axis][j] != want || o.w[j][axis] != want) ok = false;
    }
    if (ok) {
      out.ops_.push_back(o);
      if (s < map_.size()) out.map_.push_back(map_[s]);
    }
  }
  LDFT_REQUIRE(!out.ops_.empty(), "no symmetry operation is compatible with the dipole axis (the identity is missing)");
  return out;
}

Symmetry Symmetry::coulomb_2d_compatible(int axis) const {
  LDFT_REQUIRE(axis >= 0 && axis < 3, "coulomb_2d_compatible: axis must be 0, 1 or 2");
  Symmetry out;
  out.ops_.clear();
  out.map_.clear();
  for (std::size_t s = 0; s < ops_.size(); ++s) {
    const SymOp& o = ops_[s];
    bool ok = (o.w[axis][axis] == 1 || o.w[axis][axis] == -1);
    for (int j = 0; j < 3 && ok; ++j) {
      if (j != axis && (o.w[axis][j] != 0 || o.w[j][axis] != 0)) ok = false;
    }
    if (ok) {
      out.ops_.push_back(o);
      if (s < map_.size()) out.map_.push_back(map_[s]);
    }
  }
  LDFT_REQUIRE(!out.ops_.empty(),
               "no symmetry operation is compatible with 2D Coulomb truncation (the identity is missing)");
  return out;
}

Mat3 Symmetry::rotation(const Lattice& lat, int s) const {
  // R = A^T W A^-T
  Mat3 w;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) w.m[i][j] = ops_[s].w[i][j];
  const Mat3 at = transpose(lat.a());
  return matmul(matmul(at, w), inverse(at));
}

std::array<std::array<int, 3>, 3> Symmetry::recip(int s) const {
  // inverse transpose of an integer matrix with determinant +-1: cofactors times det
  const auto& w = ops_[s].w;
  const int d = det3i(w);
  std::array<std::array<int, 3>, 3> r{};
  r[0][0] = d * (w[1][1] * w[2][2] - w[1][2] * w[2][1]);
  r[0][1] = d * (w[1][2] * w[2][0] - w[1][0] * w[2][2]);
  r[0][2] = d * (w[1][0] * w[2][1] - w[1][1] * w[2][0]);
  r[1][0] = d * (w[0][2] * w[2][1] - w[0][1] * w[2][2]);
  r[1][1] = d * (w[0][0] * w[2][2] - w[0][2] * w[2][0]);
  r[1][2] = d * (w[0][1] * w[2][0] - w[0][0] * w[2][1]);
  r[2][0] = d * (w[0][1] * w[1][2] - w[0][2] * w[1][1]);
  r[2][1] = d * (w[0][2] * w[1][0] - w[0][0] * w[1][2]);
  r[2][2] = d * (w[0][0] * w[1][1] - w[0][1] * w[1][0]);
  return r;
}

void Symmetry::symmetrize_forces(const Lattice& lat, std::vector<Vec3>& f) const {
  if (nops() == 1) return;
  const int n = static_cast<int>(f.size());
  std::vector<Vec3> out(n, Vec3{{0.0, 0.0, 0.0}});
  for (int s = 0; s < nops(); ++s) {
    const Mat3 r = rotation(lat, s);
    for (int a = 0; a < n; ++a) {
      const Vec3& fi = f[map_[s][a]];
      for (int i = 0; i < 3; ++i) out[a][i] += r.m[0][i] * fi[0] + r.m[1][i] * fi[1] + r.m[2][i] * fi[2];  // R^T f
    }
  }
  for (int a = 0; a < n; ++a)
    for (int i = 0; i < 3; ++i) f[a][i] = out[a][i] / nops();
}

void Symmetry::symmetrize_tensor(const Lattice& lat, Mat3& m) const {
  if (nops() == 1) return;
  Mat3 out{};
  for (int s = 0; s < nops(); ++s) {
    const Mat3 r = rotation(lat, s);
    const Mat3 x = matmul(matmul(transpose(r), m), r);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) out.m[i][j] += x.m[i][j];
  }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) m.m[i][j] = out.m[i][j] / nops();
}

Symmetry Symmetry::mesh_compatible(const std::array<int, 3>& n, const std::array<int, 3>& shift,
                                   bool time_reversal) const {
  const int total = n[0] * n[1] * n[2];
  auto on_mesh = [&](const double k[3]) {
    for (int a = 0; a < 3; ++a) {
      const double x = k[a] * n[a] - 0.5 * shift[a];
      if (std::fabs(x - std::round(x)) > 1e-6) return false;
    }
    return true;
  };
  Symmetry out;
  out.ops_.clear();
  out.map_.clear();
  for (std::size_t s = 0; s < ops_.size(); ++s) {
    const auto r = recip(static_cast<int>(s));
    bool ok = true;
    for (int idx = 0; idx < total && ok; ++idx) {
      const int i[3] = {idx / (n[1] * n[2]), (idx / n[2]) % n[1], idx % n[2]};
      double k[3], kr[3], km[3];
      for (int a = 0; a < 3; ++a) k[a] = (i[a] + 0.5 * shift[a]) / n[a];
      for (int a = 0; a < 3; ++a) {
        kr[a] = r[a][0] * k[0] + r[a][1] * k[1] + r[a][2] * k[2];
        km[a] = -kr[a];
      }
      // the image, or with time reversal its negative, must be a mesh point
      ok = on_mesh(kr) || (time_reversal && on_mesh(km));
    }
    if (ok) {
      out.ops_.push_back(ops_[s]);
      if (s < map_.size()) out.map_.push_back(map_[s]);
    }
  }
  LDFT_REQUIRE(!out.ops_.empty(), "no symmetry operation keeps the k-mesh (the identity is missing)");
  return out;
}

KMesh monkhorst_pack(const std::array<int, 3>& n, const std::array<int, 3>& shift, const Symmetry* sym,
                     bool time_reversal) {
  LDFT_REQUIRE(n[0] > 0 && n[1] > 0 && n[2] > 0, "k-mesh divisions must be positive");
  const int total = n[0] * n[1] * n[2];
  auto frac_of = [&](int idx, double k[3]) {
    const int i[3] = {idx / (n[1] * n[2]), (idx / n[2]) % n[1], idx % n[2]};
    for (int a = 0; a < 3; ++a) k[a] = (i[a] + 0.5 * shift[a]) / n[a];
  };
  // index of a fractional point on the mesh, or -1
  auto index_of = [&](const double k[3]) {
    int i[3];
    for (int a = 0; a < 3; ++a) {
      const double x = k[a] * n[a] - 0.5 * shift[a];
      const double r = std::round(x);
      if (std::fabs(x - r) > 1e-6) return -1;
      i[a] = ((static_cast<int>(r) % n[a]) + n[a]) % n[a];
    }
    return (i[0] * n[1] + i[1]) * n[2] + i[2];
  };
  // operations (as W^-T) that keep the mesh
  std::vector<std::array<std::array<int, 3>, 3>> ops;
  if (sym) {
    for (int s = 0; s < sym->nops(); ++s) {
      const auto r = sym->recip(s);
      bool ok = true;
      for (int idx = 0; idx < total && ok; ++idx) {
        double k[3], kr[3];
        frac_of(idx, k);
        for (int a = 0; a < 3; ++a) kr[a] = r[a][0] * k[0] + r[a][1] * k[1] + r[a][2] * k[2];
        ok = index_of(kr) >= 0;
      }
      if (ok) ops.push_back(r);
    }
  }
  if (ops.empty()) ops.push_back({{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}});
  std::vector<int> rep(total, -1), mult(total, 0);
  for (int idx = 0; idx < total; ++idx) {
    if (rep[idx] >= 0) continue;
    double k[3];
    frac_of(idx, k);
    for (const auto& r : ops) {
      double kr[3];
      for (int a = 0; a < 3; ++a) kr[a] = r[a][0] * k[0] + r[a][1] * k[1] + r[a][2] * k[2];
      for (int sign = 0; sign < (time_reversal ? 2 : 1); ++sign) {
        if (sign == 1)
          for (int a = 0; a < 3; ++a) kr[a] = -kr[a];
        const int j = index_of(kr);
        if (j >= 0 && rep[j] < 0) rep[j] = idx;
      }
    }
    LDFT_REQUIRE(rep[idx] == idx, "k-mesh reduction: a point is not its own representative");
  }
  for (int idx = 0; idx < total; ++idx) ++mult[rep[idx]];
  KMesh mesh;
  for (int idx = 0; idx < total; ++idx) {
    if (rep[idx] != idx) continue;
    double k[3];
    frac_of(idx, k);
    for (int a = 0; a < 3; ++a) k[a] -= std::round(k[a]);  // fold into (-1/2, 1/2]
    mesh.k.push_back({{k[0], k[1], k[2]}});
    mesh.w.push_back(static_cast<double>(mult[idx]) / total);
  }
  return mesh;
}

}  // namespace ldft
