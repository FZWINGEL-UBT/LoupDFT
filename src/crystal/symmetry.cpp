#include "crystal/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "core/error.hpp"

namespace ldft {
namespace {

int det3i(const int w[3][3]) {
  return w[0][0] * (w[1][1] * w[2][2] - w[1][2] * w[2][1]) - w[0][1] * (w[1][0] * w[2][2] - w[1][2] * w[2][0]) +
         w[0][2] * (w[1][0] * w[2][1] - w[1][1] * w[2][0]);
}

// For each atom a its image under (w, t), or an empty vector if the atoms do not map onto themselves.
std::vector<int> map_atoms(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac,
                           const int w[3][3], const double t[3], double tol) {
  const int n = static_cast<int>(frac.size());
  std::vector<int> img(n, -1);
  for (int a = 0; a < n; ++a) {
    double x[3];
    for (int i = 0; i < 3; ++i) x[i] = w[i][0] * frac[a][0] + w[i][1] * frac[a][1] + w[i][2] * frac[a][2] + t[i];
    for (int b = 0; b < n && img[a] < 0; ++b) {
      if (species[b] != species[a]) continue;
      Vec3 d{{x[0] - frac[b][0], x[1] - frac[b][1], x[2] - frac[b][2]}};
      for (int i = 0; i < 3; ++i) d[i] -= std::round(d[i]);
      if (norm(lat.frac_to_cart(d)) < tol) img[a] = b;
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
  s.ops_ = std::move(ops);
  s.map_.clear();
  for (const SymOp& o : s.ops_) {
    std::vector<int> img = map_atoms(lat, species, frac, o.w, o.t, tol);
    LDFT_REQUIRE(!img.empty(), "a symmetry operation does not map the atoms onto themselves");
    s.map_.push_back(std::move(img));
  }
  return s;
}

bool Symmetry::remap(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac, double tol) {
  std::vector<std::vector<int>> map;
  for (const SymOp& o : ops_) {
    std::vector<int> img = map_atoms(lat, species, frac, o.w, o.t, tol);
    if (img.empty()) return false;
    map.push_back(std::move(img));
  }
  map_ = std::move(map);
  return true;
}

Symmetry Symmetry::find(const Lattice& lat, const std::vector<int>& species, const std::vector<Vec3>& frac,
                        double tol) {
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
          std::vector<int> img = map_atoms(lat, species, frac, o.w, o.t, tol);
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
