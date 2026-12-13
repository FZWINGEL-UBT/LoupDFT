#include "crystal/gipaw.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

#include "core/error.hpp"
#include "numerics/simpson.hpp"
#include "numerics/special.hpp"

namespace ldft {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Gauss-Legendre nodes and weights on [-1, 1] (Newton on the Legendre polynomial).
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(n, 0.0);
  w.assign(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), dp = 1.0;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0, p1 = z;
      for (int k = 2; k <= n; ++k) {
        const double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      dp = n * (z * p1 - p0) / (z * z - 1.0);
      const double dz = p1 / dp;
      z -= dz;
      if (std::fabs(dz) < 1e-16) break;
    }
    x[i] = z;
    w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
  }
}

// Directions and weights of a product rule exact for polynomials of degree < 2 n on the sphere.
struct SphereRule {
  std::vector<double> v, w;  // v[3 i + a]
};

const SphereRule& sphere_rule() {
  static const SphereRule rule = [] {
    SphereRule r;
    const int n = 16;
    std::vector<double> x, wx;
    gauss_legendre(n, x, wx);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < 2 * n; ++j) {
        const double ct = x[i], st = std::sqrt(std::max(0.0, 1.0 - ct * ct)), ph = 2.0 * kPi * j / (2 * n);
        r.v.insert(r.v.end(), {st * std::cos(ph), st * std::sin(ph), ct});
        r.w.push_back(wx[i] * 2.0 * kPi / (2 * n));
      }
    return r;
  }();
  return rule;
}

std::array<double, 2 * kLMax + 1> ylm_l(int l, const double* v) {
  double y[(kLMax + 1) * (kLMax + 1)];
  real_ylm(l, v[0], v[1], v[2], y);
  std::array<double, 2 * kLMax + 1> out{};
  std::copy_n(y + lm_index(l, -l), 2 * l + 1, out.begin());
  return out;
}

// 1 below rs, 0 beyond rc, a cubic step between
double smooth_cut(double r, double rc, double rs) {
  if (r <= rs) return 1.0;
  if (r >= rc) return 0.0;
  const double x = (r - rs) / std::max(rc - rs, 1e-12);
  return 1.0 - x * x * (3.0 - 2.0 * x);
}

// Inverse of a small dense matrix (Gauss-Jordan with partial pivoting).
std::vector<double> invert_small(std::vector<double> a, int n) {
  std::vector<double> inv(n * n, 0.0);
  for (int i = 0; i < n; ++i) inv[i * n + i] = 1.0;
  for (int c = 0; c < n; ++c) {
    int piv = c;
    for (int r = c + 1; r < n; ++r)
      if (std::fabs(a[r * n + c]) > std::fabs(a[piv * n + c])) piv = r;
    LDFT_REQUIRE(std::fabs(a[piv * n + c]) > 1e-300, "GIPAW: singular overlap of the pseudo partial waves");
    for (int k = 0; k < n; ++k) {
      std::swap(a[c * n + k], a[piv * n + k]);
      std::swap(inv[c * n + k], inv[piv * n + k]);
    }
    const double d = a[c * n + c];
    for (int k = 0; k < n; ++k) {
      a[c * n + k] /= d;
      inv[c * n + k] /= d;
    }
    for (int r = 0; r < n; ++r) {
      if (r == c) continue;
      const double f = a[r * n + c];
      for (int k = 0; k < n; ++k) {
        a[r * n + k] -= f * a[c * n + k];
        inv[r * n + k] -= f * inv[c * n + k];
      }
    }
  }
  return inv;
}

std::vector<double> make_l_im(int l) {
  const SphereRule& R = sphere_rule();
  const int n = 2 * l + 1;
  const double eps = 1e-5;
  std::vector<double> out(3 * n * n, 0.0);
  for (std::size_t p = 0; p < R.w.size(); ++p) {
    const double* v = &R.v[3 * p];
    const auto y = ylm_l(l, v);
    for (int a = 0; a < 3; ++a) {
      // (r x grad)_a Y = d/de Y(r + e (e_a x r))
      double t[3] = {0.0, 0.0, 0.0};
      if (a == 0) { t[1] = -v[2]; t[2] = v[1]; }
      if (a == 1) { t[0] = v[2]; t[2] = -v[0]; }
      if (a == 2) { t[0] = -v[1]; t[1] = v[0]; }
      double vp[3], vm[3];
      for (int c = 0; c < 3; ++c) {
        vp[c] = v[c] + eps * t[c];
        vm[c] = v[c] - eps * t[c];
      }
      const auto yp = ylm_l(l, vp), ym = ylm_l(l, vm);
      // <Y_m|L_a|Y_m'> = -i int Y_m d Y_m' : imaginary part -int Y_m dY_m'
      for (int m = 0; m < n; ++m)
        for (int m2 = 0; m2 < n; ++m2)
          out[(a * n + m) * n + m2] -= R.w[p] * y[m] * (yp[m2] - ym[m2]) / (2.0 * eps);
    }
  }
  return out;
}

std::vector<double> make_dia(int l1, int l2) {
  const SphereRule& R = sphere_rule();
  const int n1 = 2 * l1 + 1, n2 = 2 * l2 + 1;
  std::vector<double> out(9 * n1 * n2, 0.0);
  for (std::size_t p = 0; p < R.w.size(); ++p) {
    const double* v = &R.v[3 * p];
    const auto y1 = ylm_l(l1, v), y2 = ylm_l(l2, v);
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        const double k = (a == b ? 1.0 : 0.0) - v[a] * v[b];
        for (int m = 0; m < n1; ++m)
          for (int m2 = 0; m2 < n2; ++m2) out[((a * 3 + b) * n1 + m) * n2 + m2] += R.w[p] * k * y1[m] * y2[m2];
      }
  }
  return out;
}

}  // namespace

// Only angular momenta used by the UPFs need quadrature. Each block
// covers all m pairs and is shared by all atoms, species and ranks.
const std::vector<double>& angular_l_im(int l) {
  static std::array<std::once_flag, kLMax + 1> once;
  static std::array<std::vector<double>, kLMax + 1> m;
  std::call_once(once.at(l), [l] { m[l] = make_l_im(l); });
  return m[l];
}

const std::vector<double>& angular_dia(int l1, int l2) {
  static std::array<std::array<std::once_flag, kLMax + 1>, kLMax + 1> once;
  static std::array<std::array<std::vector<double>, kLMax + 1>, kLMax + 1> m;
  std::call_once(once.at(l1).at(l2), [l1, l2] { m[l1][l2] = make_dia(l1, l2); });
  return m[l1][l2];
}

int GipawSpecies::nproj() const {
  int n = 0;
  for (int x : l) n += 2 * x + 1;
  return n;
}

GipawSpecies::GipawSpecies(const Species& sp, const std::string& projector, double rs_ratio) {
  LDFT_REQUIRE(!sp.gipaw_orbitals.empty(), "species " << sp.element << " (" << sp.path
                                                       << ") carries no GIPAW orbitals (PP_GIPAW_ORBITALS)");
  LDFT_REQUIRE(projector == "smooth" || projector == "step" || projector == "single",
               "GIPAW projector shape 'smooth', 'step' or 'single'");
  const auto& orbs = sp.gipaw_orbitals;
  const int no = static_cast<int>(orbs.size()), mesh = sp.mesh();
  for (const auto& o : orbs) {
    LDFT_REQUIRE(o.l >= 0 && o.l <= kLMax, "GIPAW orbital with l = " << o.l);
    l.push_back(o.l);
  }
  // the reconstruction radius: the ultrasoft one where the data set has it (the PS orbitals of ultrasoft sets
  // differ from the AE ones up to rc_us; quartz O with rrkjus: projectors and integrals up to rc put the on-site
  // terms 0.1-6 ppm from QE-GIPAW, up to rc_us within 0.15); rc_us = rc for norm-conserving sets
  auto rcut = [](const auto& o) { return std::max(o.rc, o.rc_us); };
  double rcmax = 0.0;
  for (const auto& o : orbs) rcmax = std::max(rcmax, rcut(o));
  npt = static_cast<int>(std::upper_bound(sp.r.begin(), sp.r.end(), rcmax) - sp.r.begin());
  npt = std::max(npt, 3);
  if (npt % 2 == 0) ++npt;
  npt = std::min(npt, mesh);
  rp.assign(no, std::vector<double>(npt, 0.0));
  std::vector<double> f(npt), g(npt);
  for (int lv = 0; lv <= kLMax; ++lv) {
    std::vector<int> idx;
    for (int i = 0; i < no; ++i)
      if (l[i] == lv) idx.push_back(i);
    if (idx.empty()) continue;
    double rc = 0.0;
    for (int i : idx) rc = std::max(rc, rcut(orbs[i]));
    for (int j = 0; j < npt; ++j)
      f[j] = projector == "step" ? (sp.r[j] <= rc ? 1.0 : 0.0) : smooth_cut(sp.r[j], rc, rc / rs_ratio);
    // "single": one projector per channel, from the first (bound) partial wave; the others get none
    if (projector == "single") idx.resize(1);
    const int m = static_cast<int>(idx.size());
    std::vector<double> O(m * m);
    for (int a = 0; a < m; ++a)
      for (int b = 0; b < m; ++b) {
        for (int j = 0; j < npt; ++j) g[j] = orbs[idx[a]].ps[j] * f[j] * orbs[idx[b]].ps[j];
        O[a * m + b] = simpson(npt, g.data(), sp.rab.data());
      }
    // p~_a = sum_b (O^-1)_{ab} f phi~_b
    const std::vector<double> Oi = invert_small(O, m);
    for (int a = 0; a < m; ++a)
      for (int j = 0; j < npt; ++j) {
        double s = 0.0;
        for (int b = 0; b < m; ++b) s += Oi[a * m + b] * f[j] * orbs[idx[b]].ps[j];
        rp[idx[a]][j] = s;
      }
  }
  // one-centre radial integrals up to rc (the projectors' range, rc_us for ultrasoft sets): the AE and PS partial waves of unbound
  // states differ slightly beyond it, and their near-dependent pairs amplify any tail (quartz O dia +0.9 ppm
  // over the whole mesh; QE-GIPAW 7.5 agrees with the integrals up to rc)
  r3.assign(no * no, 0.0);
  r1.assign(no * no, 0.0);
  std::vector<double> h(mesh);
  for (int a = 0; a < no; ++a)
    for (int b = 0; b < no; ++b) {
      for (int j = 0; j < mesh; ++j) {
        const double r = sp.r[j];
        const double d = orbs[a].ae[j] * orbs[b].ae[j] - orbs[a].ps[j] * orbs[b].ps[j];
        h[j] = r > 0.0 ? d / r : 0.0;
      }
      r1[a * no + b] = simpson(npt, h.data(), sp.rab.data());
      if (l[a] == l[b] && l[a] > 0) {
        for (int j = 0; j < mesh; ++j) {
          const double r = sp.r[j];
          h[j] = r > 0.0 ? h[j] / (r * r) : 0.0;
        }
        r3[a * no + b] = simpson(npt, h.data(), sp.rab.data());
      }
    }
  double s = 0.0;
  for (const auto& c : sp.gipaw_core) {
    for (int j = 0; j < mesh; ++j) h[j] = sp.r[j] > 0.0 ? c.u[j] * c.u[j] / sp.r[j] : 0.0;
    s += 2.0 * (2 * c.l + 1) * simpson(mesh, h.data(), sp.rab.data());
  }
  core_sigma = 1e6 * s / (3.0 * kSpeedOfLight * kSpeedOfLight);

  for (int i = 0; i < no; ++i)
    for (int m = -l[i]; m <= l[i]; ++m) {
      proj_orb.push_back(i);
      proj_m.push_back(m);
    }
  const int np = nproj();
  for (auto& v : para_im) v.assign(np * np, 0.0);
  for (auto& row : dia)
    for (auto& v : row) v.assign(np * np, 0.0);
  for (int p = 0; p < np; ++p)
    for (int q = 0; q < np; ++q) {
      const int a = proj_orb[p], b = proj_orb[q], la = l[a], lb = l[b];
      const int ma = proj_m[p] + la, mb = proj_m[q] + lb;
      if (la == lb && la > 0) {
        const int n = 2 * la + 1;
        const auto& L = angular_l_im(la);
        for (int c = 0; c < 3; ++c) para_im[c][p * np + q] = r3[a * no + b] * L[(c * n + ma) * n + mb];
      }
      if ((la - lb) % 2 == 0 && std::abs(la - lb) <= 2) {
        const auto& ad = angular_dia(la, lb);
        const int n1 = 2 * la + 1, n2 = 2 * lb + 1;
        for (int x = 0; x < 3; ++x)
          for (int y = 0; y < 3; ++y) dia[x][y][p * np + q] = r1[a * no + b] * ad[((x * 3 + y) * n1 + ma) * n2 + mb];
      }
    }
}

GipawData::GipawData(const std::vector<Species>& species, const std::string& shape, double ratio, double limit)
    : projector(shape), rs_ratio(ratio), qmax(limit) {
  constexpr double dq = 0.01;
  LDFT_REQUIRE(qmax / dq <= std::numeric_limits<int>::max() - 8, "NMR: q exceeds the radial grid range");
  const int nq = static_cast<int>(std::ceil(qmax / dq)) + 8;
  sets.reserve(species.size());
  for (const Species& sp : species) {
    const GipawSpecies& g = sets.emplace_back(sp, projector, rs_ratio);
    // As in FormFactors, channels of one l share j_l(qr). Keep the
    // quadrature order and the device tables in the UPF's orbital order.
    std::array<std::vector<int>, kLMax + 1> by_l;
    std::vector<std::vector<double>> v(g.norb());
    for (int i = 0; i < g.norb(); ++i) {
      v[i].resize(nq);
      by_l[g.l[i]].push_back(i);
    }
#pragma omp parallel
    {
      std::vector<double> jl(g.npt), aux(g.npt);
#pragma omp for schedule(static)
      for (int iq = 0; iq < nq; ++iq) {
        const double q = iq * dq;
        for (int l = 0; l <= kLMax; ++l) {
          if (by_l[l].empty()) continue;
          for (int j = 0; j < g.npt; ++j) jl[j] = sph_bessel(l, q * sp.r[j]);
          for (int i : by_l[l]) {
            for (int j = 0; j < g.npt; ++j) aux[j] = sp.r[j] * g.rp[i][j] * jl[j];
            v[i][iq] = simpson(g.npt, aux.data(), sp.rab.data());
          }
        }
      }
    }
    for (int i = 0; i < g.norb(); ++i) radial.emplace_back(dq, std::move(v[i]), g.l[i] % 2 == 0 ? 1 : -1);
  }
}

}  // namespace ldft
