#include "operators/ewald.hpp"

#include <cmath>

#include "core/constants.hpp"
#include "core/error.hpp"

#include <array>
#include <utility>

#include <omp.h>

namespace ldft {

namespace {

// One thread's share of a lattice sum: energy, strain derivative, forces.
struct Partial {
  double e = 0.0, s[3][3] = {};
  std::vector<double> f;
  void keep(double e_loc, const double (&s_loc)[3][3], std::vector<double>&& f_loc) {
    e = e_loc;
    for (int c = 0; c < 3; ++c)
      for (int d = 0; d < 3; ++d) s[c][d] = s_loc[c][d];
    f = std::move(f_loc);
  }
  void add_to(double& e_sum, double (&s_sum)[3][3], std::vector<double>& f_sum) const {
    e_sum += e;
    for (int c = 0; c < 3; ++c)
      for (int d = 0; d < 3; ++d) s_sum[c][d] += s[c][d];
    for (std::size_t i = 0; i < f.size(); ++i) f_sum[i] += f[i];
  }
};

}  // namespace

EwaldResult Ewald::compute(const Lattice& lat, const std::vector<Vec3>& cart, const std::vector<double>& z,
                           double eta_scale) {
  const int n = static_cast<int>(cart.size());
  LDFT_REQUIRE(n > 0 && z.size() == cart.size(), "Ewald: positions and charges do not match");
  const double vol = lat.volume();
  const double eta = eta_scale * kPi * std::cbrt(static_cast<double>(n)) / std::pow(vol, 2.0 / 3.0);
  const double seta = std::sqrt(eta);
  const double xmax = 7.0;
  const double rcut = xmax / seta;        // erfc(sqrt(eta) r) negligible beyond
  const double gcut = 2.0 * seta * xmax;  // exp(-G^2 / 4 eta) negligible beyond

  const Mat3& A = lat.a();
  const Mat3& B = lat.b();
  int nr[3], ng[3];
  for (int i = 0; i < 3; ++i) {
    const double blen = norm(Vec3{{B.m[i][0], B.m[i][1], B.m[i][2]}});
    nr[i] = static_cast<int>(std::ceil(rcut * blen / kTwoPi)) + 1;  // |n_i| <= d |b_i| / 2 pi, plus the offset
    ng[i] = static_cast<int>(std::ceil(gcut * lat.a_len(i) / kTwoPi));
  }

  // The lattice translations that can bring a minimum-image separation inside the cutoff: those within
  // rcut plus the longest minimum-image vector (half a cell diagonal). Every pair runs over this list
  // instead of the box of (2 nr + 1)^3 translations (fourth external review, 28 Nov 2026: with the pair
  // and half-G sums below, 3 to 4 times on 64 to 512 atoms).
  double radius = 0.0;
  for (int i : {-1, 1})
    for (int j : {-1, 1})
      for (int k : {-1, 1}) radius = std::max(radius, norm(lat.frac_to_cart(Vec3{{0.5 * i, 0.5 * j, 0.5 * k}})));
  std::vector<Vec3> images;
  for (int i = -nr[0]; i <= nr[0]; ++i)
    for (int j = -nr[1]; j <= nr[1]; ++j)
      for (int k = -nr[2]; k <= nr[2]; ++k) {
        const Vec3 v = lat.frac_to_cart(Vec3{{static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)}});
        if (norm(v) <= rcut + radius + 1e-12) images.push_back(v);
      }
  EwaldResult res;
  res.forces.assign(n, Vec3{{0.0, 0.0, 0.0}});
  double ztot = 0.0, z2 = 0.0;
  for (double q : z) {
    ztot += q;
    z2 += q * q;
  }

  // ---- real-space sum ----
  double e_real = 0.0;
  double s_real[3][3] = {};
  std::vector<double> fr(3 * n, 0.0);
  const double two_seta_pi = 2.0 * seta / std::sqrt(kPi);
  // The threads' partial sums are added in thread order after the loops, and the loops are scheduled
  // statically (round robin, which balances the triangle of pairs): the same positions give the same bits
  // (blueprint, silent failure 10). With a dynamic schedule and the partial sums added in a critical
  // section as the threads finished, the forces of two identical runs differed by 1e-17 (tools/sanitize.sh
  // --repeat, 29 Nov 2026).
  const int nt = omp_get_max_threads();
  std::vector<Partial> part(nt);
#pragma omp parallel num_threads(nt)
  {
    double e_loc = 0.0, s_loc[3][3] = {};
    std::vector<double> f_loc(3 * n, 0.0);
#pragma omp for schedule(static, 1) nowait
    for (int a = 0; a < n; ++a) {
      // each unordered pair once, with equal and opposite forces; an atom with its own images at half weight
      for (int b = a; b < n; ++b) {
        const double zz = z[a] * z[b];
        const double ew = (a == b ? 0.5 : 1.0) * zz;
        // minimum-image separation, so the image range nr covers the cutoff sphere for any input positions
        double d0[3] = {cart[a][0] - cart[b][0], cart[a][1] - cart[b][1], cart[a][2] - cart[b][2]};
        for (int i = 0; i < 3; ++i) {
          const double fi = (d0[0] * B.m[i][0] + d0[1] * B.m[i][1] + d0[2] * B.m[i][2]) / kTwoPi;
          const double shift = std::round(fi);
          for (int c = 0; c < 3; ++c) d0[c] -= shift * A.m[i][c];
        }
        for (const Vec3& shift : images) {
          const double d[3] = {d0[0] + shift[0], d0[1] + shift[1], d0[2] + shift[2]};
          const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
          if (a == b && r2 == 0.0) continue;  // the atom itself
          if (r2 > rcut * rcut) continue;
          const double r = std::sqrt(r2);
          const double erfc_r = std::erfc(seta * r);
          e_loc += ew * erfc_r / r;
          // d/dr [erfc(sqrt(eta) r) / r]
          const double dphi = -erfc_r / r2 - two_seta_pi * std::exp(-eta * r2) / r;
          for (int c = 0; c < 3; ++c) {
            if (a != b) {
              const double f = zz * dphi * d[c] / r;
              f_loc[3 * a + c] -= f;
              f_loc[3 * b + c] += f;
            }
            for (int e = 0; e < 3; ++e) s_loc[c][e] += ew * dphi * d[c] * d[e] / r;
          }
        }
      }
    }
    part[omp_get_thread_num()].keep(e_loc, s_loc, std::move(f_loc));
  }
  for (const Partial& q : part) q.add_to(e_real, s_real, fr);

  // ---- reciprocal-space sum ----
  // exp(i G.R) = exp(i m1 b1.R) exp(i m2 b2.R) exp(i m3 b3.R): the factors are tabulated per axis, Miller
  // index and atom, and a vector's phases are two complex products per atom instead of a cosine and a
  // sine (eighth external review, 28 Nov 2026: energy, forces and stress of 512 atoms 15.8 -> 5.8 ms).
  // (Half of the vectors are enumerated, m1 >= 0, but m2 and m3 take both signs.)
  std::array<std::vector<double>, 3> phases;
  for (int h = 0; h < 3; ++h) {
    phases[h].resize(static_cast<std::size_t>(2 * ng[h] + 1) * n * 2);
    for (int m = -ng[h]; m <= ng[h]; ++m) {
      double* row = phases[h].data() + static_cast<std::size_t>(m + ng[h]) * n * 2;
      for (int a = 0; a < n; ++a) {
        const double phase = m * (B.m[h][0] * cart[a][0] + B.m[h][1] * cart[a][1] + B.m[h][2] * cart[a][2]);
        row[2 * a] = std::cos(phase);
        row[2 * a + 1] = std::sin(phase);
      }
    }
  }
  double e_rec = 0.0;
  double s_rec[3][3] = {};
  std::vector<double> fg(3 * n, 0.0);
  for (Partial& q : part) q = Partial{};
#pragma omp parallel num_threads(nt)
  {
    double e_loc = 0.0, s_loc[3][3] = {};
    std::vector<double> f_loc(3 * n, 0.0), cs(n), sn(n);
#pragma omp for collapse(2) schedule(static, 1) nowait
    for (int m1 = 0; m1 <= ng[0]; ++m1) {
      for (int m2 = -ng[1]; m2 <= ng[1]; ++m2)
        for (int m3 = -ng[2]; m3 <= ng[2]; ++m3) {
          // one of each pair G, -G (they contribute equally), hence the factor 2 below; G = 0 is left out
          if (m1 == 0 && (m2 < 0 || (m2 == 0 && m3 <= 0))) continue;
          double g[3];
          for (int c = 0; c < 3; ++c) g[c] = m1 * B.m[0][c] + m2 * B.m[1][c] + m3 * B.m[2][c];
          const double g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
          if (g2 > gcut * gcut) continue;
          double sre = 0.0, sim = 0.0;
          const double* p0 = phases[0].data() + static_cast<std::size_t>(m1 + ng[0]) * n * 2;
          const double* p1 = phases[1].data() + static_cast<std::size_t>(m2 + ng[1]) * n * 2;
          const double* p2 = phases[2].data() + static_cast<std::size_t>(m3 + ng[2]) * n * 2;
          for (int a = 0; a < n; ++a) {
            const int i = 2 * a;
            const double re = p0[i] * p1[i] - p0[i + 1] * p1[i + 1];
            const double im = p0[i] * p1[i + 1] + p0[i + 1] * p1[i];
            cs[a] = re * p2[i] - im * p2[i + 1];
            sn[a] = re * p2[i + 1] + im * p2[i];
            sre += z[a] * cs[a];
            sim += z[a] * sn[a];
          }
          const double f = 2.0 * std::exp(-g2 / (4.0 * eta)) / g2;
          const double s2 = sre * sre + sim * sim;
          e_loc += f * s2;
          // Im[conj(S) exp(i G.r_a)] = sre * sin - sim * cos
          for (int a = 0; a < n; ++a) {
            const double im = sre * sn[a] - sim * cs[a];
            for (int c = 0; c < 3; ++c) f_loc[3 * a + c] += z[a] * f * g[c] * im;
          }
          const double w = 2.0 * (1.0 / (4.0 * eta) + 1.0 / g2);
          for (int c = 0; c < 3; ++c)
            for (int e = 0; e < 3; ++e) s_loc[c][e] += f * s2 * (w * g[c] * g[e] - (c == e ? 1.0 : 0.0));
        }
    }
    part[omp_get_thread_num()].keep(e_loc, s_loc, std::move(f_loc));
  }
  for (const Partial& q : part) q.add_to(e_rec, s_rec, fg);
  const double pref = kTwoPi / vol;
  const double e_self = -seta / std::sqrt(kPi) * z2;
  const double e_bg = -kPi * ztot * ztot / (2.0 * vol * eta);
  res.energy = e_real + pref * e_rec + e_self + e_bg;
  for (int a = 0; a < n; ++a)
    for (int c = 0; c < 3; ++c) res.forces[a][c] = fr[3 * a + c] + 2.0 * pref * fg[3 * a + c];
  for (int c = 0; c < 3; ++c)
    for (int e = 0; e < 3; ++e) {
      // dE/d eps: real part + reciprocal part + background (-E_bg delta, since E_bg ~ 1/Omega)
      const double de = s_real[c][e] + pref * s_rec[c][e] + (c == e ? -e_bg : 0.0);
      res.stress.m[c][e] = -de / vol;
    }
  return res;
}

}  // namespace ldft
