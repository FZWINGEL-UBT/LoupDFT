#include "operators/ewald.hpp"

#include <cmath>

#include "core/constants.hpp"
#include "core/error.hpp"

namespace ldft {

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
#pragma omp parallel
  {
    double e_loc = 0.0, s_loc[3][3] = {};
    std::vector<double> f_loc(3 * n, 0.0);
#pragma omp for schedule(dynamic, 1) nowait
    for (int a = 0; a < n; ++a) {
      for (int b = 0; b < n; ++b) {
        const double zz = z[a] * z[b];
        // minimum-image separation, so the image range nr covers the cutoff sphere for any input positions
        double d0[3] = {cart[a][0] - cart[b][0], cart[a][1] - cart[b][1], cart[a][2] - cart[b][2]};
        for (int i = 0; i < 3; ++i) {
          const double fi = (d0[0] * B.m[i][0] + d0[1] * B.m[i][1] + d0[2] * B.m[i][2]) / kTwoPi;
          const double shift = std::round(fi);
          for (int c = 0; c < 3; ++c) d0[c] -= shift * A.m[i][c];
        }
        for (int i1 = -nr[0]; i1 <= nr[0]; ++i1)
          for (int i2 = -nr[1]; i2 <= nr[1]; ++i2)
            for (int i3 = -nr[2]; i3 <= nr[2]; ++i3) {
              if (a == b && i1 == 0 && i2 == 0 && i3 == 0) continue;
              double d[3];
              for (int c = 0; c < 3; ++c) d[c] = d0[c] + i1 * A.m[0][c] + i2 * A.m[1][c] + i3 * A.m[2][c];
              const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
              if (r2 > rcut * rcut) continue;
              const double r = std::sqrt(r2);
              const double erfc_r = std::erfc(seta * r);
              e_loc += 0.5 * zz * erfc_r / r;
              // d/dr [erfc(sqrt(eta) r) / r]
              const double dphi = -erfc_r / r2 - two_seta_pi * std::exp(-eta * r2) / r;
              for (int c = 0; c < 3; ++c) {
                f_loc[3 * a + c] -= zz * dphi * d[c] / r;
                for (int e = 0; e < 3; ++e) s_loc[c][e] += 0.5 * zz * dphi * d[c] * d[e] / r;
              }
            }
      }
    }
#pragma omp critical
    {
      e_real += e_loc;
      for (int i = 0; i < 3 * n; ++i) fr[i] += f_loc[i];
      for (int c = 0; c < 3; ++c)
        for (int e = 0; e < 3; ++e) s_real[c][e] += s_loc[c][e];
    }
  }

  // ---- reciprocal-space sum ----
  double e_rec = 0.0;
  double s_rec[3][3] = {};
  std::vector<double> fg(3 * n, 0.0);
#pragma omp parallel
  {
    double e_loc = 0.0, s_loc[3][3] = {};
    std::vector<double> f_loc(3 * n, 0.0), cs(n), sn(n);
#pragma omp for schedule(static) nowait
    for (int m1 = -ng[0]; m1 <= ng[0]; ++m1) {
      for (int m2 = -ng[1]; m2 <= ng[1]; ++m2)
        for (int m3 = -ng[2]; m3 <= ng[2]; ++m3) {
          if (m1 == 0 && m2 == 0 && m3 == 0) continue;
          double g[3];
          for (int c = 0; c < 3; ++c) g[c] = m1 * B.m[0][c] + m2 * B.m[1][c] + m3 * B.m[2][c];
          const double g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
          if (g2 > gcut * gcut) continue;
          double sre = 0.0, sim = 0.0;
          for (int a = 0; a < n; ++a) {
            const double ph = g[0] * cart[a][0] + g[1] * cart[a][1] + g[2] * cart[a][2];
            cs[a] = std::cos(ph);
            sn[a] = std::sin(ph);
            sre += z[a] * cs[a];
            sim += z[a] * sn[a];
          }
          const double f = std::exp(-g2 / (4.0 * eta)) / g2;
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
#pragma omp critical
    {
      e_rec += e_loc;
      for (int i = 0; i < 3 * n; ++i) fg[i] += f_loc[i];
      for (int c = 0; c < 3; ++c)
        for (int e = 0; e < 3; ++e) s_rec[c][e] += s_loc[c][e];
    }
  }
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
