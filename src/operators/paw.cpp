#include "operators/paw.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <optional>
#include <thread>

#include "core/error.hpp"
#include "crystal/form_factors.hpp"
#include "numerics/gaunt.hpp"
#include "numerics/special.hpp"
#include "operators/paw_xc_device.hpp"
#include "operators/paw_xc_point.hpp"
#include "operators/xc_functional.hpp"

namespace ldft {
namespace {

constexpr double kPi = 3.14159265358979323846;

// index of the beta pair n <= m
int beta_pair(int n, int m, int nbeta) {
  if (n > m) std::swap(n, m);
  return n * nbeta - n * (n - 1) / 2 + (m - n);
}

int isqrt(int lm) {
  int l = 0;
  while ((l + 1) * (l + 1) <= lm) ++l;
  return l;
}

// QE's Simpson rule (upflib/simpsn.f90, numerics/simpson.hpp) as weights: S_n[f] = sum_k w_k f_k
std::vector<double> simpson_weights(int n, const std::vector<double>& rab) {
  LDFT_REQUIRE(n >= 4 && n <= static_cast<int>(rab.size()), "PAW: radial range too short");
  std::vector<double> w(rab.size(), 0.0);
  for (int i = 1; i < n - 1; ++i) w[i] = (i + 1) % 2 == 0 ? 4.0 : 2.0;
  w[0] = 1.0;
  if (n % 2 == 1) {
    w[n - 1] = 1.0;
  } else {
    w[n - 3] -= 0.25;
    w[n - 2] += 1.0;
    w[n - 1] = 1.25;
  }
  for (int i = 0; i < n; ++i) w[i] *= rab[i] / 3.0;
  return w;
}

// Gauss-Legendre nodes (ascending) and weights on [-1, 1], as QE's gauss_weights (Numerical Recipes)
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(n, 0.0);
  w.assign(n, 0.0);
  const int m = (n + 1) / 2;
  for (int i = 1; i <= m; ++i) {
    double z = std::cos(kPi * (i - 0.25) / (n + 0.5)), z1 = 2.0, pp = 1.0;
    for (int it = 0; it < 100 && std::fabs(z - z1) > 1e-12; ++it) {
      double p1 = 1.0, p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1.0);
      z1 = z;
      z = z1 - p1 / pp;
    }
    x[i - 1] = -z;
    x[n - i] = z;
    w[i - 1] = w[n - i] = 2.0 / ((1.0 - z * z) * pp * pp);
  }
}

// QE's radial_gradient with iflag = 0 (Modules/radial_gradients.f90)
void radial_gradient(int n, const double* f, const double* r, double* g) {
  for (int i = 1; i < n - 1; ++i) {
    const double a = r[i + 1] - r[i], b = r[i - 1] - r[i];
    g[i] = (a * a * (f[i - 1] - f[i]) - b * b * (f[i + 1] - f[i])) / (a * b * (r[i + 1] - r[i - 1]));
  }
  g[n - 1] = 0.0;
  g[0] = g[1] + (g[2] - g[1]) * (r[0] - r[1]) / (r[2] - r[1]);
}

// cubic through four points (QE's series, divided differences)
void series(const double* f, const double* r, double* b) {
  const double dr21 = r[1] - r[0], dr31 = r[2] - r[0], dr32 = r[2] - r[1], dr41 = r[3] - r[0], dr42 = r[3] - r[1],
               dr43 = r[3] - r[2];
  const double df21 = (f[1] - f[0]) / dr21, df32 = (f[2] - f[1]) / dr32, df43 = (f[3] - f[2]) / dr43;
  const double ddf42 = (df43 - df32) / dr42, ddf31 = (df32 - df21) / dr31;
  b[3] = (ddf42 - ddf31) / dr41;
  b[2] = ddf31 - b[3] * (r[0] + r[1] + r[2]);
  b[1] = df21 - b[2] * (r[1] + r[0]) - b[3] * (r[0] * r[0] + r[1] * r[1] + r[0] * r[1]);
  b[0] = f[0] - r[0] * (b[1] + r[0] * (b[2] + r[0] * b[3]));
}

// QE's radial_grids::hartree: the potential of the multipole k of the charge f (f = 4 pi / (2k + 1) r^2 n_k)
// by Numerov's method in y = sqrt(r) V on the logarithmic mesh; nst = 2k + 2 is the leading power of f at
// r -> 0. Ported in QE's 1-based indexing (the arrays below have a dummy entry 0).
void hartree(int k, int nst, const PawOneCentre::SpeciesData& P, const double* fin, double* vout) {
  const int mesh = P.mesh;
  std::vector<double> d(mesh + 2, 0.0), e(mesh + 2, 0.0), vh(mesh + 2, 0.0);
  auto R = [&](int i) { return P.r[i - 1]; };
  auto R2 = [&](int i) { return P.r2[i - 1]; };
  auto SQR = [&](int i) { return P.sqr[i - 1]; };
  auto F = [&](int i) { return fin[i - 1]; };
  const int k21 = 2 * k + 1, nk1 = nst - k - 1;
  LDFT_REQUIRE(nk1 > 0, "PAW Hartree: wrong leading power");
  double c2 = 0.0, c3 = 0.0;
  if (nk1 < 3) {
    double dd[4], rr[4], b[4];
    for (int i = 1; i <= 4; ++i) {
      dd[i - 1] = -k21 * F(i) / std::pow(R(i), nst);
      rr[i - 1] = R(i);
    }
    series(dd, rr, b);
    double ee[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // e(1) = 0, e(nk1 .. nk1 + 3) = b
    for (int j = 0; j < 4; ++j) ee[nk1 + j] = b[j];
    c2 = ee[1] / (4.0 * k + 6.0);
    c3 = ee[2] / (6.0 * k + 12.0);
  }
  const double ch = P.dx * P.dx / 12.0, xkh2 = ch * (k + 0.5) * (k + 0.5);
  const double ei = 1.0 - xkh2, di = -(2.0 + 10.0 * xkh2);
  for (int i = 2; i <= mesh; ++i) {
    d[i] = -di;
    e[i] = -ei;
    vh[i] = k21 * ch * SQR(i) * F(i);
  }
  const double f1 = std::pow(SQR(1) / SQR(2), k21);
  d[2] -= ei * f1;
  const double fn = std::pow(SQR(mesh - 1) / SQR(mesh), k21);
  d[mesh - 1] -= ei * fn;
  double vhim1 = k21 * ch * SQR(1) * F(1);
  for (int i = 2; i <= mesh - 1; ++i) {
    const double vhi = vh[i];
    vh[i] = vhim1 + 10.0 * vhi + vh[i + 1];
    vhim1 = vhi;
  }
  const double r1 = R(1), r2 = R(2);
  vh[2] -= ei * std::pow(SQR(1), k21) * (c2 * (R2(2) - R2(1)) + c3 * (r2 * r2 * r2 - r1 * r1 * r1));
  // the symmetric positive definite tridiagonal system for i = 2 .. mesh - 1 (QE: dptsv), by elimination
  const int n = mesh - 2;
  std::vector<double> a(n), rhs(n);
  for (int t = 0; t < n; ++t) {
    a[t] = d[t + 2];
    rhs[t] = vh[t + 2];
  }
  for (int t = 1; t < n; ++t) {
    const double off = e[t + 1], w = off / a[t - 1];
    a[t] -= w * off;
    rhs[t] -= w * rhs[t - 1];
  }
  vh[n + 1] = rhs[n - 1] / a[n - 1];
  for (int t = n - 2; t >= 0; --t) vh[t + 2] = (rhs[t] - e[t + 2] * vh[t + 3]) / a[t];
  const double c0 = vh[2] / std::pow(SQR(2), k21) - c2 * R2(2) - c3 * R(2) * R2(2);
  vh[1] = std::pow(SQR(1), k21) * (c0 + c2 * R2(1) + c3 * r1 * r1 * r1);
  vh[mesh] = vh[mesh - 1] * fn;
  for (int i = 1; i <= mesh; ++i) vout[i - 1] = vh[i] / SQR(i);
}

int lda_part(int xc) {
  switch (xc) {
    case kXcPbe: return kXcLdaPw;
    case kXcPbeQe: return kXcLdaPwQe;
    default: return xc;
  }
}

// Y_m(R^T x) = sum_m' D_m'm Y_m'(x) for the harmonics of degree l (least squares on fixed directions; as
// HubbardU::set_symmetry)
std::vector<double> harmonic_rotation(int l, const Mat3& r) {
  const int deg = 2 * l + 1, off = l * l, npts = 24;
  std::vector<double> ata(deg * deg, 0.0), atb(deg * deg, 0.0);
  for (int i = 0; i < npts; ++i) {
    const double z = -1.0 + 2.0 * (i + 0.5) / npts, phi = 2.399963229728653 * i;
    const double rho = std::sqrt(1.0 - z * z);
    const double x[3] = {rho * std::cos(phi), rho * std::sin(phi), z};
    double y[16], yr[16], xr[3];
    solid_harmonics(l, x[0], x[1], x[2], y);
    for (int c = 0; c < 3; ++c) xr[c] = r.m[0][c] * x[0] + r.m[1][c] * x[1] + r.m[2][c] * x[2];
    solid_harmonics(l, xr[0], xr[1], xr[2], yr);
    for (int p = 0; p < deg; ++p)
      for (int q = 0; q < deg; ++q) {
        ata[p * deg + q] += y[off + p] * y[off + q];
        atb[p * deg + q] += y[off + p] * yr[off + q];
      }
  }
  std::vector<double> d(atb);
  for (int c = 0; c < deg; ++c) {
    const double piv = ata[c * deg + c];
    LDFT_REQUIRE(std::fabs(piv) > 1e-10, "PAW: rotation matrices of the harmonics could not be fitted");
    for (int q = 0; q < deg; ++q) {
      ata[c * deg + q] /= piv;
      d[c * deg + q] /= piv;
    }
    for (int rr = 0; rr < deg; ++rr) {
      if (rr == c) continue;
      const double fac = ata[rr * deg + c];
      for (int q = 0; q < deg; ++q) {
        ata[rr * deg + q] -= fac * ata[c * deg + q];
        d[rr * deg + q] -= fac * d[c * deg + q];
      }
    }
  }
  return d;
}

// A host thread's time for a part's exchange-correlation points over the device's (RTX 4000 Ada beside
// murphy's 36 threads, Si64 split 58 : 70: 0.67 ms a part on the device, 33.5 ms on one of 35 busy host
// threads; 29 Nov 2026). The automatic split of PawOneCentre::set_device is built on it.
constexpr double kHostRatio = 50.0;

// f(t) for t in [0, n) in parallel (on that many threads, or all); the first exception is rethrown afterwards
template <class F>
void parallel_tasks(int n, F f, int threads = 0) {
  std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads > 0 ? threads : omp_get_max_threads())
  for (int t = 0; t < n; ++t) {
    try {
      f(t);
    } catch (...) {
#pragma omp critical(paw_failure)
      if (!failure) failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
}

}  // namespace

PawOneCentre::PawOneCentre(const std::vector<Species>& species, const AtomList& atoms, int nmax, int nspin, int xc,
                           bool core_tau)
    : nspin_(nspin), natoms_(atoms.natoms()), nmax_(nmax), xc_(xc), xc_lda_(lda_part(xc)), atom_species_(atoms.species()) {
  gga_ = xc_is_gga(xc);
  mgga_ = xc_is_mgga(xc);
  const Gaunt gaunt(kLMax);
  data_.resize(species.size());
  for (std::size_t s = 0; s < species.size(); ++s) {
    const Species& sp = species[s];
    SpeciesData& P = data_[s];
    if (!sp.paw || atoms.count(static_cast<int>(s)) == 0) continue;
    LDFT_REQUIRE(sp.ae_core.size() == sp.r.size() && static_cast<int>(sp.ae_wfc.size()) == sp.nbeta(),
                 "PAW: incomplete data set " << sp.path);
    P.paw = true;
    active_ = true;
    P.mesh = sp.mesh();
    P.kkbeta = sp.kkbeta();
    P.nbeta = sp.nbeta();
    P.dx = sp.dx > 0.0 ? sp.dx : sp.rab[0] / sp.r[0];
    P.r = sp.r;
    P.rab = sp.rab;
    P.r2.resize(P.mesh);
    P.sqr.resize(P.mesh);
    for (int k = 0; k < P.mesh; ++k) {
      P.r2[k] = P.r[k] * P.r[k];
      P.sqr[k] = std::sqrt(P.r[k]);
    }
    P.sw_mesh = simpson_weights(P.mesh, P.rab);
    P.sw_kk = simpson_weights(P.kkbeta, P.rab);
    int lmax = 0;
    for (int b = 0; b < P.nbeta; ++b) {
      const int l = sp.betas[b].l;
      lmax = std::max(lmax, l);
      for (int m = -l; m <= l; ++m) {
        P.proj_beta.push_back(b);
        P.proj_l.push_back(l);
        P.proj_lm.push_back(lm_index(l, m));
        P.proj_occ.push_back(sp.paw_occ.empty() ? 0.0 : sp.paw_occ[b] / (2.0 * l + 1.0));
      }
    }
    P.nh = static_cast<int>(P.proj_beta.size());
    LDFT_REQUIRE(P.nh <= nmax, "PAW: projector count mismatch");
    P.lmax_rho = 2 * lmax;
    P.l1 = lm_count(P.lmax_rho);
    // radial pair functions, zero beyond the augmentation's cutoff
    const int nbp = P.nbeta * (P.nbeta + 1) / 2, M = P.mesh, nL = P.lmax_rho + 1;
    P.pfunc.assign(static_cast<std::size_t>(nbp) * M, 0.0);
    P.ptfunc.assign(static_cast<std::size_t>(nbp) * M, 0.0);
    P.qfunc.assign(static_cast<std::size_t>(nbp) * nL * M, 0.0);
    for (int n = 0; n < P.nbeta; ++n)
      for (int m = n; m < P.nbeta; ++m) {
        const int p = beta_pair(n, m, P.nbeta);
        for (int k = 0; k < std::min(sp.iraug, M); ++k) {
          P.pfunc[static_cast<std::size_t>(p) * M + k] = sp.ae_wfc[n][k] * sp.ae_wfc[m][k];
          P.ptfunc[static_cast<std::size_t>(p) * M + k] = sp.ps_wfc[n][k] * sp.ps_wfc[m][k];
        }
      }
    for (const AugmentationFunction& f : sp.qfunc) {
      if (f.L > P.lmax_rho) continue;
      const int p = beta_pair(f.ib, f.jb, P.nbeta);
      std::copy(f.q.begin(), f.q.end(), P.qfunc.begin() + (static_cast<std::size_t>(p) * nL + f.L) * M);
    }
    P.core_ae = sp.ae_core;
    P.core_ps = sp.nlcc ? sp.rho_core : std::vector<double>(M, 0.0);
    if (mgga_) {
      // R = u / r and r R' = u' - u / r of every partial wave, zero beyond the augmentation's cutoff
      auto radial = [&](const std::vector<double>& u, std::vector<double>& R, std::vector<double>& rdR) {
        R.assign(M, 0.0);
        rdR.assign(M, 0.0);
        std::vector<double> du(M);
        radial_gradient(M, u.data(), P.r.data(), du.data());
        for (int k = 0; k < std::min(sp.iraug, M); ++k) {
          R[k] = u[k] / P.r[k];
          rdR[k] = du[k] - R[k];
        }
      };
      std::vector<std::vector<double>> Ra(P.nbeta), Da(P.nbeta), Rp(P.nbeta), Dp(P.nbeta);
      for (int n = 0; n < P.nbeta; ++n) {
        radial(sp.ae_wfc[n], Ra[n], Da[n]);
        radial(sp.ps_wfc[n], Rp[n], Dp[n]);
      }
      P.kfunc.assign(static_cast<std::size_t>(nbp) * M, 0.0);
      P.ktfunc.assign(P.kfunc.size(), 0.0);
      P.rfunc.assign(P.kfunc.size(), 0.0);
      P.rtfunc.assign(P.kfunc.size(), 0.0);
      for (int n = 0; n < P.nbeta; ++n)
        for (int m = n; m < P.nbeta; ++m) {
          const std::size_t o = static_cast<std::size_t>(beta_pair(n, m, P.nbeta)) * M;
          for (int k = 0; k < M; ++k) {
            P.kfunc[o + k] = Da[n][k] * Da[m][k];
            P.ktfunc[o + k] = Dp[n][k] * Dp[m][k];
            P.rfunc[o + k] = Ra[n][k] * Ra[m][k];
            P.rtfunc[o + k] = Rp[n][k] * Rp[m][k];
          }
        }
      // the cores' tau: the all-electron core's from its orbitals, the pseudo core's as the grid's
      P.core_tau_ps.assign(M, 0.0);
      const std::vector<double> tps = FormFactors::core_tau_radial(sp);
      std::copy(tps.begin(), tps.begin() + std::min<std::size_t>(tps.size(), M), P.core_tau_ps.begin());
      if (static_cast<int>(sp.ae_core_tau.size()) == M) {
        P.core_tau_ae = sp.ae_core_tau;
      } else {
        P.core_tau_ae = FormFactors::von_weizsaecker(P.core_ae, P.rab, M);
      }
      if (!core_tau) {
        P.core_tau_ps.assign(M, 0.0);
        P.core_tau_ae.assign(M, 0.0);
      }
    }
    // the pair densities' harmonics
    for (int i = 0; i < P.nh; ++i)
      for (int j = i; j < P.nh; ++j)
        for (int LM = 0; LM < P.l1; ++LM) {
          const double ap = gaunt(LM, P.proj_lm[i], P.proj_lm[j]);
          const int L = isqrt(LM), li = P.proj_l[i], lj = P.proj_l[j];
          const double kap = 0.5 * (li * (li + 1) + lj * (lj + 1) - L * (L + 1));
          if (std::fabs(ap) > 1e-12)
            P.terms.push_back({i, j, beta_pair(P.proj_beta[i], P.proj_beta[j], P.nbeta), LM, ap, kap});
        }
    // the directions (QE's PAW_rad_init with lmax = 3 lmax_rho (+ 2 for gradients))
    const int ladd = P.lmax_rho == 0 || !gga_ ? 0 : 2;
    const int lq = P.lmax_rho == 0 ? 0 : 3 * P.lmax_rho + ladd;
    const int nphi = lq + 1 + lq % 2, nth = (lq + 2) / 2;
    const int ly = P.lmax_rho + ladd;
    P.l2 = lm_count(ly);
    P.nx = nth * nphi;
    std::vector<double> gx, gw;
    gauss_legendre(nth, gx, gw);
    P.ww.resize(P.nx);
    P.cos_th.resize(P.nx);
    P.sin_th.resize(P.nx);
    P.ylm.assign(static_cast<std::size_t>(P.nx) * P.l2, 0.0);
    P.dylmt.assign(P.ylm.size(), 0.0);
    P.dylmp.assign(P.ylm.size(), 0.0);
    std::vector<double> y(P.l2), yp(P.l2), ym(P.l2), ypp(P.l2), ymm(P.l2);
    const double h = 1e-3;
    for (int i = 0; i < nth; ++i)
      for (int m = 0; m < nphi; ++m) {
        const int ix = i * nphi + m;
        const double ct = gx[i], st = std::sqrt(1.0 - ct * ct), phi = 2.0 * kPi * m / nphi, th = std::acos(ct);
        P.ww[ix] = gw[i] * 2.0 * kPi / nphi;
        P.cos_th[ix] = ct;
        P.sin_th[ix] = st;
        const double cp = std::cos(phi), sp_ = std::sin(phi);
        real_ylm(ly, st * cp, st * sp_, ct, y.data());
        auto at = [&](double t, double* out) { real_ylm(ly, std::sin(t) * cp, std::sin(t) * sp_, std::cos(t), out); };
        at(th + h, yp.data());
        at(th - h, ym.data());
        at(th + 2.0 * h, ypp.data());
        at(th - 2.0 * h, ymm.data());
        double* yo = P.ylm.data() + static_cast<std::size_t>(ix) * P.l2;
        double* dt = P.dylmt.data() + static_cast<std::size_t>(ix) * P.l2;
        double* dp = P.dylmp.data() + static_cast<std::size_t>(ix) * P.l2;
        for (int lm = 0; lm < P.l2; ++lm) {
          yo[lm] = y[lm];
          dt[lm] = (-ypp[lm] + 8.0 * yp[lm] - 8.0 * ym[lm] + ymm[lm]) / (12.0 * h);  // d Y / d theta
        }
        // (1 / sin theta) d Y / d phi: cos(m phi) -> -m sin(m phi), sin(m phi) -> m cos(m phi)
        for (int l = 1; l <= ly; ++l)
          for (int mm = 1; mm <= l; ++mm) {
            dp[lm_index(l, mm)] = -mm * y[lm_index(l, -mm)] / st;
            dp[lm_index(l, -mm)] = mm * y[lm_index(l, mm)] / st;
          }
      }
  }
  // The points beyond the valence data (SpeciesData::xc_end): evaluated once, with the cores alone
  for (SpeciesData& P : data_) {
    if (!P.paw) continue;
    const int M = P.mesh;
    int last = -1;  // the last point where a pair or augmentation function is nonzero
    for (std::size_t i = 0; i < P.pfunc.size(); ++i)
      if (P.pfunc[i] != 0.0 || P.ptfunc[i] != 0.0) last = std::max(last, static_cast<int>(i % M));
    for (std::size_t i = 0; i < P.qfunc.size(); ++i)
      if (P.qfunc[i] != 0.0) last = std::max(last, static_cast<int>(i % M));
    P.xc_end = std::min(M, std::max(P.kkbeta + 1, last + 2));
    const std::vector<double> none(static_cast<std::size_t>(nspin_) * P.l1 * M, 0.0);
    std::vector<double> unused;
    const double* tnone = mgga_ ? none.data() : nullptr;
    P.tail_ae = xc_points(P, none.data(), P.core_ae, unused, false, P.xc_end, M, tnone, &P.core_tau_ae);
    P.tail_ps = xc_points(P, none.data(), P.core_ps, unused, false, P.xc_end, M, tnone, &P.core_tau_ps);
  }
}

double PawOneCentre::xc_part(const SpeciesData& P, bool ae, const std::vector<double>& rho, std::vector<double>& vxc,
                             bool want_v, const double* tau, std::vector<double>* vtau) const {
  const double e = xc_points(P, rho.data(), ae ? P.core_ae : P.core_ps, vxc, want_v, 0, P.xc_end, tau,
                             ae ? &P.core_tau_ae : &P.core_tau_ps, vtau);
  if (want_v)
    for (std::size_t o = 0; o < vxc.size(); o += P.mesh) {
      std::fill(vxc.begin() + o + P.kkbeta, vxc.begin() + o + P.mesh, 0.0);
      if (vtau && !vtau->empty()) std::fill(vtau->begin() + o + P.kkbeta, vtau->begin() + o + P.mesh, 0.0);
    }
  return e + (ae ? P.tail_ae : P.tail_ps);
}

double PawOneCentre::xc_points(const SpeciesData& P, const double* rho, const std::vector<double>& core,
                               std::vector<double>& vxc, bool want_v, int kbeg, int kend, const double* tau,
                               const std::vector<double>* core_tau, std::vector<double>* vtau) const {
  const std::size_t n = static_cast<std::size_t>(nspin_) * P.l1 * P.mesh;
  std::vector<double> eix(P.nx, 0.0), h0, divs;
  if (want_v) {
    vxc.assign(n, 0.0);
    if (gga_) {
      h0.assign(n, 0.0);
      divs.assign(n, 0.0);
    }
  } else {
    vxc.clear();
  }
  const bool mg = mgga_ && tau;
  if (vtau) {
    if (want_v && mg) vtau->assign(n, 0.0);
    else vtau->clear();
  }
  xc_range(P, rho, core, want_v, kbeg, kend, eix.data(), want_v ? vxc.data() : nullptr, h0.data(), divs.data(),
           mg ? tau : nullptr, mg && core_tau ? core_tau->data() : nullptr,
           want_v && mg && vtau ? vtau->data() : nullptr);
  double energy = 0.0;
  for (int ix = 0; ix < P.nx; ++ix) energy += P.ww[ix] * eix[ix];
  if (gga_ && want_v) xc_divergence(P, vxc.data(), h0.data(), divs.data());
  return energy;
}

void PawOneCentre::xc_divergence(const SpeciesData& P, double* vxc, const double* h0, const double* divs) const {
  const int M = P.mesh;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(P.l1) * M;
  std::vector<double> gr(M);
  for (int s = 0; s < nspin_; ++s)
    for (int LM = 0; LM < P.l1; ++LM) {
      double* o = vxc + s * sl1 + LM * sM;
      const double* dv = divs + s * sl1 + LM * sM;
      radial_gradient(M, h0 + s * sl1 + LM * sM, P.r.data(), gr.data());
      for (int k = 0; k < M; ++k) o[k] -= dv[k] / (P.r2[k] * P.r[k]) + gr[k] / P.r2[k];
    }
}

void PawOneCentre::xc_range(const SpeciesData& P, const double* rho, const std::vector<double>& core, bool want_v,
                            int kbeg, int kend, double* eix, double* vxc, double* h0, double* divs,
                            const double* tau, const double* core_tau, double* vtau) const {
  // The radial mesh in blocks of kBlock points: every array of the directions (densities, gradients, the
  // functional's derivatives, the projected h) is a block's, so that they stay in the core's cache (whole-mesh
  // arrays streamed some 190 MB per atom and part through memory for JTH Si with PBE; 29 Nov 2026). Only the
  // radial derivative of the projected h needs the whole mesh and comes at the end. Every sum is taken in the
  // order of the whole-mesh version, so the results are the same to the last bit. Without want_v the
  // potential's projections are left out (the energy of the output becsum). The densities are read on the
  // whole mesh (the stencil reaches kend); h's projections are zero from kend on.
  constexpr int kBlock = 64;
  const int M = P.mesh, nx = P.nx, l1 = P.l1, l2 = P.l2, ns = nspin_;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(l1) * M;
  constexpr int kHalo = kBlock + 4;  // the densities of a block and its neighbours (the radial stencil)
  std::vector<double> rad(static_cast<std::size_t>(ns) * nx * kHalo), a(kHalo);
  std::vector<double> grad, hv, h12, ang;
  std::vector<double> v1(static_cast<std::size_t>(ns) * nx * kBlock);
  const bool mg = mgga_ && tau != nullptr;
  std::vector<double> trad, vt;  // meta-GGA: tau in the directions, d e / d tau
  if (mg) {
    trad.resize(static_cast<std::size_t>(ns) * nx * kBlock);
    vt.resize(trad.size());
  }
  if (gga_) {
    grad.resize(static_cast<std::size_t>(ns) * 3 * nx * kBlock);
    hv.resize(static_cast<std::size_t>(ns) * 3 * nx * kBlock);
    h12.resize(static_cast<std::size_t>(2) * l2 * kBlock);
    ang.resize(static_cast<std::size_t>(nx) * kBlock);
  }
  // (h0: the radial part of h projected; divs: the angular divergence projected)
  for (int k0 = kbeg; k0 < kend; k0 += kBlock) {
    const int k1 = std::min(kend, k0 + kBlock), nk = k1 - k0;
    // the densities in the directions over [lo, hi): rad[s][ix][k - lo] = sum_LM Y_LM(ix) rho_LM(k)
    const int lo = std::max(0, k0 - 1);
    const int hi = k0 == 0 ? std::min(M, std::max(k1 + 1, 4)) : std::min(M, k1 + 1);
    for (int s = 0; s < ns; ++s)
      for (int ix = 0; ix < nx; ++ix) {
        double* o = rad.data() + (static_cast<std::size_t>(s) * nx + ix) * kHalo;
        std::fill(o, o + (hi - lo), 0.0);
        const double* y = P.ylm.data() + static_cast<std::size_t>(ix) * l2;
        for (int LM = 0; LM < l1; ++LM) {
          const double c = y[LM];
          const double* rl = rho + s * sl1 + LM * sM;
          for (int k = lo; k < hi; ++k) o[k - lo] += c * rl[k];
        }
      }
    // gradients (r, phi, theta) of each spin's density with its share of the core
    if (gga_) {
      std::fill(grad.begin(), grad.end(), 0.0);
      for (int s = 0; s < ns; ++s)
        for (int ix = 0; ix < nx; ++ix) {
          const double* ra = rad.data() + (static_cast<std::size_t>(s) * nx + ix) * kHalo;
          double* gr = grad.data() + ((static_cast<std::size_t>(s) * 3 + 0) * nx + ix) * kBlock;
          double* gp = grad.data() + ((static_cast<std::size_t>(s) * 3 + 1) * nx + ix) * kBlock;
          double* gt = grad.data() + ((static_cast<std::size_t>(s) * 3 + 2) * nx + ix) * kBlock;
          for (int k = lo; k < hi; ++k) a[k - lo] = ra[k - lo] / P.r2[k] + core[k] / ns;
          // QE's radial_gradient (iflag = 0) at the block's points
          auto stencil = [&](int i) {
            const double* r = P.r.data();
            const double ap = r[i + 1] - r[i], bm = r[i - 1] - r[i];
            const double fm = a[i - 1 - lo], f0 = a[i - lo], fp = a[i + 1 - lo];
            return (ap * ap * (fm - f0) - bm * bm * (fp - f0)) / (ap * bm * (r[i + 1] - r[i - 1]));
          };
          for (int k = k0; k < k1; ++k) {
            double g;
            if (k == M - 1) {
              g = 0.0;
            } else if (k == 0) {
              const double g1 = stencil(1), g2 = stencil(2);
              g = g1 + (g2 - g1) * (P.r[0] - P.r[1]) / (P.r[2] - P.r[1]);
            } else {
              g = stencil(k);
            }
            gr[k - k0] = g;
          }
          const double* dp = P.dylmp.data() + static_cast<std::size_t>(ix) * l2;
          const double* dt = P.dylmt.data() + static_cast<std::size_t>(ix) * l2;
          for (int LM = 1; LM < l1; ++LM) {
            const double* rl = rho + s * sl1 + LM * sM;
            for (int k = k0; k < k1; ++k) {
              gp[k - k0] += dp[LM] * rl[k];
              gt[k - k0] += dt[LM] * rl[k];
            }
          }
          for (int k = k0; k < k1; ++k) {
            const double ir3 = 1.0 / (P.r2[k] * P.r[k]);
            gp[k - k0] *= ir3;
            gt[k - k0] *= ir3;
          }
        }
    }
    // meta-GGA: tau in the directions with the core's share
    if (mg)
      for (int s = 0; s < ns; ++s)
        for (int ix = 0; ix < nx; ++ix) {
          double* o = trad.data() + (static_cast<std::size_t>(s) * nx + ix) * kBlock;
          const double* y = P.ylm.data() + static_cast<std::size_t>(ix) * l2;
          for (int kk = 0; kk < nk; ++kk) o[kk] = 0.0;
          for (int LM = 0; LM < l1; ++LM) {
            const double c = y[LM];
            const double* tl = tau + s * sl1 + LM * sM;
            for (int k = k0; k < k1; ++k) o[k - k0] += c * tl[k];
          }
          for (int k = k0; k < k1; ++k)
            o[k - k0] = o[k - k0] / P.r2[k] + (core_tau ? (ns == 1 ? core_tau[k] : 0.5 * core_tau[k]) : 0.0);
        }
    // the functional at every point: energy, v1 = d e / d n and h = (d e / d grad n) r^2 (theta part / sin theta)
    for (int ix = 0; ix < nx; ++ix) {
      double& e_ix = eix[ix];  // summed point by point, as over the whole mesh
      const double ist = 1.0 / P.sin_th[ix];
      for (int k = k0; k < k1; ++k) {
        const int kk = k - k0;
        double n[2] = {0.0, 0.0}, g[6], v[2], h[6];
        for (int s = 0; s < ns; ++s) {
          n[s] = rad[(static_cast<std::size_t>(s) * nx + ix) * kHalo + (k - lo)] / P.r2[k] +
                 (ns == 1 ? core[k] : 0.5 * core[k]);
          if (gga_)
            for (int c = 0; c < 3; ++c) g[3 * s + c] = grad[((static_cast<std::size_t>(s) * 3 + c) * nx + ix) * kBlock + kk];
        }
        double e;
        if (mg) {
          double t[2], w[2];
          for (int s = 0; s < ns; ++s) t[s] = trad[(static_cast<std::size_t>(s) * nx + ix) * kBlock + kk];
          e = paw_mgga_point(ns, xc_, n, g, t, P.r2[k], ist, v, h, w);
          for (int s = 0; s < ns; ++s) vt[(static_cast<std::size_t>(s) * nx + ix) * kBlock + kk] = w[s];
        } else {
          e = paw_xc_point(ns, gga_, xc_, xc_lda_, n, g, P.r2[k], ist, v, h);
        }
        for (int s = 0; s < ns; ++s) {
          v1[(static_cast<std::size_t>(s) * nx + ix) * kBlock + kk] = v[s];
          if (gga_)
            for (int c = 0; c < 3; ++c) hv[((static_cast<std::size_t>(s) * 3 + c) * nx + ix) * kBlock + kk] = h[3 * s + c];
        }
        e_ix += P.sw_mesh[k] * e * P.r2[k];
      }
    }
    if (!want_v) continue;
    if (mg && vtau)
      for (int s = 0; s < ns; ++s)
        for (int ix = 0; ix < nx; ++ix) {
          const double* vi = vt.data() + (static_cast<std::size_t>(s) * nx + ix) * kBlock;
          const double* y = P.ylm.data() + static_cast<std::size_t>(ix) * l2;
          for (int LM = 0; LM < l1; ++LM) {
            const double c = P.ww[ix] * y[LM];
            double* o = vtau + s * sl1 + LM * sM + k0;
            for (int kk = 0; kk < nk; ++kk) o[kk] += c * vi[kk];
          }
        }
    // potentials projected onto the harmonics: v_LM = sum_ix w Y_LM v1 - div h
    for (int s = 0; s < ns; ++s)
      for (int ix = 0; ix < nx; ++ix) {
        const double* vi = v1.data() + (static_cast<std::size_t>(s) * nx + ix) * kBlock;
        const double* y = P.ylm.data() + static_cast<std::size_t>(ix) * l2;
        for (int LM = 0; LM < l1; ++LM) {
          const double c = P.ww[ix] * y[LM];
          double* o = vxc + s * sl1 + LM * sM + k0;
          for (int kk = 0; kk < nk; ++kk) o[kk] += c * vi[kk];
        }
      }
    if (gga_) {
      for (int s = 0; s < ns; ++s) {
        // h projected: the radial part (LM < l1, whole mesh) and the angular ones of this block
        std::fill(h12.begin(), h12.end(), 0.0);
        for (int c = 0; c < 3; ++c)
          for (int ix = 0; ix < nx; ++ix) {
            const double* hi_ = hv.data() + ((static_cast<std::size_t>(s) * 3 + c) * nx + ix) * kBlock;
            const double* y = P.ylm.data() + static_cast<std::size_t>(ix) * l2;
            const int nlm = c == 0 ? l1 : l2;
            for (int LM = 0; LM < nlm; ++LM) {
              const double w = P.ww[ix] * y[LM];
              double* o = c == 0 ? h0 + s * sl1 + LM * sM + k0
                                 : h12.data() + (static_cast<std::size_t>(c - 1) * l2 + LM) * kBlock;
              for (int kk = 0; kk < nk; ++kk) o[kk] += w * hi_[kk];
            }
          }
        // angular divergence in the directions: sum_LM dY/dphi / sin H_phi + H_theta (dY/dtheta sin + 2 Y cos)
        std::fill(ang.begin(), ang.end(), 0.0);
        for (int ix = 0; ix < nx; ++ix) {
          double* ai = ang.data() + static_cast<std::size_t>(ix) * kBlock;
          const double* y = P.ylm.data() + static_cast<std::size_t>(ix) * l2;
          const double* dp = P.dylmp.data() + static_cast<std::size_t>(ix) * l2;
          const double* dt = P.dylmt.data() + static_cast<std::size_t>(ix) * l2;
          for (int LM = 0; LM < l2; ++LM) {
            const double cp = dp[LM], ct = dt[LM] * P.sin_th[ix] + 2.0 * y[LM] * P.cos_th[ix];
            const double* hp = h12.data() + static_cast<std::size_t>(LM) * kBlock;
            const double* ht = h12.data() + (static_cast<std::size_t>(l2) + LM) * kBlock;
            for (int kk = 0; kk < nk; ++kk) ai[kk] += cp * hp[kk] + ct * ht[kk];
          }
        }
        for (int LM = 0; LM < l1; ++LM) {
          double* dv = divs + s * sl1 + LM * sM + k0;
          for (int ix = 0; ix < nx; ++ix) {
            const double w = P.ww[ix] * P.ylm[static_cast<std::size_t>(ix) * l2 + LM];
            const double* ai = ang.data() + static_cast<std::size_t>(ix) * kBlock;
            for (int kk = 0; kk < nk; ++kk) dv[kk] += w * ai[kk];
          }
        }
      }
    }
  }
}

void PawOneCentre::pack_becsum(int a, const std::vector<double>& bec, std::vector<double>& bp) const {
  // QE's packed becsum: off-diagonal pairs twice
  const int nh = data_[atom_species_[a]].nh, nm = nmax_;
  bp.assign(static_cast<std::size_t>(nspin_) * nh * nh, 0.0);
  for (int s = 0; s < nspin_; ++s)
    for (int i = 0; i < nh; ++i)
      for (int j = i; j < nh; ++j)
        bp[(static_cast<std::size_t>(s) * nh + i) * nh + j] =
            (i == j ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms_ + a) * nm + i) * nm + j];
}

void PawOneCentre::part_density(const SpeciesData& P, const double* bpack, bool ae, double* rho) const {
  const int M = P.mesh, l1 = P.l1, ns = nspin_, nL = P.lmax_rho + 1, nh = P.nh;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(l1) * M;
  const std::vector<double>& func = ae ? P.pfunc : P.ptfunc;
  // rho_LM(k) = sum_ij B_ij c(LM; i, j) (p_ij(k) [+ Q^L_ij(k)]), r^2 included, without the core
  for (int s = 0; s < ns; ++s)
    for (const Term& t : P.terms) {
      const double b = bpack[(static_cast<std::size_t>(s) * nh + t.i) * nh + t.j];
      if (std::fabs(b) < 1e-12) continue;
      const double c = b * t.ap;
      double* o = rho + s * sl1 + t.LM * sM;
      const double* f = func.data() + static_cast<std::size_t>(t.nmb) * M;
      for (int k = 0; k < M; ++k) o[k] += c * f[k];
      if (!ae) {
        const double* q = P.qfunc.data() + (static_cast<std::size_t>(t.nmb) * nL + isqrt(t.LM)) * M;
        for (int k = 0; k < M; ++k) o[k] += c * q[k];
      }
    }
}

void PawOneCentre::part_tau(const SpeciesData& P, const double* bpack, bool ae, double* tau) const {
  const int M = P.mesh, l1 = P.l1, ns = nspin_, nh = P.nh;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(l1) * M;
  const std::vector<double>& kf = ae ? P.kfunc : P.ktfunc;
  const std::vector<double>& rf = ae ? P.rfunc : P.rtfunc;
  for (int s = 0; s < ns; ++s)
    for (const Term& t : P.terms) {
      const double b = bpack[(static_cast<std::size_t>(s) * nh + t.i) * nh + t.j];
      if (std::fabs(b) < 1e-12) continue;
      const double c = 0.5 * b * t.ap;
      double* o = tau + s * sl1 + t.LM * sM;
      const double* k_ = kf.data() + static_cast<std::size_t>(t.nmb) * M;
      const double* r_ = rf.data() + static_cast<std::size_t>(t.nmb) * M;
      for (int k = 0; k < M; ++k) o[k] += c * (k_[k] + t.kap * r_[k]);
    }
}

void PawOneCentre::add_d1_tau(int a, const SpeciesData& P, bool ae, const double* vtau, std::vector<double>& d) const {
  const int nm = nmax_, M = P.mesh, K = P.kkbeta;
  const std::vector<double>& wk = P.sw_kk;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(P.l1) * M;
  const double sgn = ae ? 1.0 : -1.0;
  const std::vector<double>& kf = ae ? P.kfunc : P.ktfunc;
  const std::vector<double>& rf = ae ? P.rfunc : P.rtfunc;
  for (int s = 0; s < nspin_; ++s)
    for (const Term& t : P.terms) {
      const double* vl = vtau + s * sl1 + t.LM * sM;
      const double* k_ = kf.data() + static_cast<std::size_t>(t.nmb) * M;
      const double* r_ = rf.data() + static_cast<std::size_t>(t.nmb) * M;
      double integral = 0.0;
      for (int k = 0; k < K; ++k) integral += wk[k] * (k_[k] + t.kap * r_[k]) * vl[k];
      const double add = sgn * 0.5 * t.ap * integral;
      double* dd = d.data() + (static_cast<std::size_t>(s) * natoms_ + a) * nm * nm;
      dd[t.i * nm + t.j] += add;
      if (t.j != t.i) dd[t.j * nm + t.i] += add;
    }
}

double PawOneCentre::part_hartree(const SpeciesData& P, const double* rho, std::vector<double>& vh) const {
  // v_LM of the total charge, E_H = 1/2 sum_LM S_M[v_LM rho_LM]
  const int M = P.mesh, l1 = P.l1, ns = nspin_;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(l1) * M;
  vh.assign(static_cast<std::size_t>(l1) * M, 0.0);
  std::vector<double> f(M), tot(M);
  double e_h = 0.0;
  for (int LM = 0; LM < l1; ++LM) {
    const int L = isqrt(LM);
    for (int k = 0; k < M; ++k) {
      double t = 0.0;
      for (int s = 0; s < ns; ++s) t += rho[s * sl1 + LM * sM + k];
      tot[k] = t;
      f[k] = 4.0 * kPi / (2.0 * L + 1.0) * t;
    }
    double* vo = vh.data() + LM * sM;
    hartree(L, 2 * L + 2, P, f.data(), vo);
    for (int k = 0; k < M; ++k) e_h += 0.5 * P.sw_mesh[k] * vo[k] * tot[k];
  }
  return e_h;
}

void PawOneCentre::add_d1(int a, const SpeciesData& P, bool ae, const double* vxc, const double* vh,
                          std::vector<double>& d) const {
  // D1_ij += sgn sum_LM c(LM; i, j) S_kkbeta[(p_ij [+ Q^L_ij]) v_LM], v = vxc + vh
  const int nm = nmax_, M = P.mesh, K = P.kkbeta, nL = P.lmax_rho + 1;
  const std::vector<double>& wk = P.sw_kk;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(P.l1) * M;
  const double sgn = ae ? 1.0 : -1.0;
  const std::vector<double>& func = ae ? P.pfunc : P.ptfunc;
  for (int s = 0; s < nspin_; ++s)
    for (const Term& t : P.terms) {
      const double* vl = vxc + s * sl1 + t.LM * sM;
      const double* hl = vh + t.LM * sM;
      const double* fu = func.data() + static_cast<std::size_t>(t.nmb) * M;
      double integral = 0.0;
      if (ae) {
        for (int k = 0; k < K; ++k) integral += wk[k] * fu[k] * (vl[k] + hl[k]);
      } else {
        const double* q = P.qfunc.data() + (static_cast<std::size_t>(t.nmb) * nL + isqrt(t.LM)) * M;
        for (int k = 0; k < K; ++k) integral += wk[k] * (fu[k] + q[k]) * (vl[k] + hl[k]);
      }
      const double add = sgn * t.ap * integral;
      double* dd = d.data() + (static_cast<std::size_t>(s) * natoms_ + a) * nm * nm;
      dd[t.i * nm + t.j] += add;
      if (t.j != t.i) dd[t.j * nm + t.i] += add;
    }
}

PawEnergy PawOneCentre::evaluate(const std::vector<double>& bec, std::vector<double>* d, bool single) const {
  LDFT_REQUIRE(bec.size() == size(), "PAW: becsum has the wrong size");
  if (d) d->assign(size(), 0.0);
  if (gpu_) return evaluate_device(bec, d, single && single_ok());
  // The atoms are independent: in parallel, each into its own energies and its own block of D, summed in
  // the atoms' order afterwards (the same sums at any thread count).
  std::vector<PawEnergy> per(natoms_);
  parallel_tasks(natoms_, [&](int a) { per[a] = atom_terms(a, bec, d); });
  PawEnergy E;
  for (const PawEnergy& p : per) {
    E.hartree_ae += p.hartree_ae;
    E.hartree_ps += p.hartree_ps;
    E.xc_ae += p.xc_ae;
    E.xc_ps += p.xc_ps;
  }
  E.total = E.hartree_ae + E.xc_ae - E.hartree_ps - E.xc_ps;
  return E;
}

PawEnergy PawOneCentre::atom_terms(int a, const std::vector<double>& bec, std::vector<double>* d) const {
  PawEnergy E;
  const SpeciesData& P = data_[atom_species_[a]];
  if (!P.paw) return E;
  std::vector<double> bp, rho(static_cast<std::size_t>(nspin_) * P.l1 * P.mesh), vh, vxc, tau, vtau;
  pack_becsum(a, bec, bp);
  if (mgga_) tau.resize(rho.size());
  for (int part = 0; part < 2; ++part) {
    const bool ae = part == 0;
    std::fill(rho.begin(), rho.end(), 0.0);
    part_density(P, bp.data(), ae, rho.data());
    if (mgga_) {
      std::fill(tau.begin(), tau.end(), 0.0);
      part_tau(P, bp.data(), ae, tau.data());
    }
    const double eh = part_hartree(P, rho.data(), vh);
    const double exc = xc_part(P, ae, rho, vxc, d != nullptr, mgga_ ? tau.data() : nullptr, &vtau);
    (ae ? E.hartree_ae : E.hartree_ps) += eh;
    (ae ? E.xc_ae : E.xc_ps) += exc;
    if (d) add_d1(a, P, ae, vxc.data(), vh.data(), *d);
    if (d && mgga_) add_d1_tau(a, P, ae, vtau.data(), *d);
  }
  return E;
}

PawEnergy PawOneCentre::evaluate_device(const std::vector<double>& bec, std::vector<double>* d, bool single) const {
  // The parts (an atom's all-electron or pseudo terms) in groups of one species and kind: densities and
  // Hartree terms on the host in parallel, exchange and correlation of each group in one go on the device,
  // D1 on the host again, atom by atom (each its own block of D). Sums in the atoms' order, as on the host.
  // The groups and their buffers are the object's (groups_), built at the first call.
  const Device& dev = gpu_->device();
  std::optional<ScopedTimer> tm;
  tm.emplace(dev, "PAW one-centre: set-up (host)");
  std::vector<Group>& groups = groups_;
  if (groups.empty()) {
    slot_ae_.assign(natoms_, -1);
    slot_ps_.assign(natoms_, -1);
    const int nsp = static_cast<int>(data_.size());
    for (int sp = 0; sp < nsp; ++sp) {
      if (!data_[sp].paw) continue;
      std::vector<int> members;
      for (int a = 0; a < natoms_; ++a)
        if (atom_species_[a] == sp) members.push_back(a);
      if (members.empty()) continue;
      for (int part = 0; part < 2; ++part) {
        Group g{sp, part == 0, members, {}, {}, {}, {}, {}};
        const std::size_t n = static_cast<std::size_t>(nspin_) * data_[sp].l1 * data_[sp].mesh, nc = members.size();
        g.rho.resize(nc * n);
        g.vh.resize(nc);
        for (std::size_t j = 0; j < nc; ++j)
          (part == 0 ? slot_ae_ : slot_ps_)[members[j]] = static_cast<int>(groups.size()) * natoms_ + static_cast<int>(j);
        groups.push_back(std::move(g));
      }
    }
  }
  const std::vector<int>& slot_ae = slot_ae_;
  const std::vector<int>& slot_ps = slot_ps_;
  for (Group& g : groups) {
    const std::size_t nc = g.atoms.size();
    g.exc.assign(nc, 0.0);
    g.eh.assign(nc, 0.0);
    // (every value of vxc is written: the device's parts in full, the host's by copy)
    if (d && g.vxc.size() != g.rho.size()) g.vxc.resize(g.rho.size());
  }
  std::vector<std::pair<int, int>> tasks;
  for (std::size_t g = 0; g < groups.size(); ++g)
    for (std::size_t j = 0; j < groups[g].atoms.size(); ++j) tasks.emplace_back(static_cast<int>(g), static_cast<int>(j));
  tm.reset();
  tm.emplace(dev, "PAW one-centre: densities and Hartree (host)");
  parallel_tasks(static_cast<int>(tasks.size()), [&](int t) {
    Group& G = groups[tasks[t].first];
    const int j = tasks[t].second;
    const SpeciesData& P = data_[G.sp];
    const std::size_t n = static_cast<std::size_t>(nspin_) * P.l1 * P.mesh;
    std::vector<double> bp;
    pack_becsum(G.atoms[j], bec, bp);
    double* rho = G.rho.data() + j * n;
    std::fill(rho, rho + n, 0.0);
    part_density(P, bp.data(), G.ae, rho);
    G.eh[j] = part_hartree(P, rho, G.vh[j]);
  });
  tm.reset();
  // Exchange and correlation: the first ndev[g] members of every group on the device (queued from a thread of
  // its own), the others on the host's threads meanwhile (one core left to the device's thread). A fixed
  // share puts share_ of every group's members on the device. The automatic one (share_ < 0) weighs a part
  // by its points times directions, a host thread taking kHostRatio times the device's time for it: the
  // host takes the parts from the end of the list, each as two half-range tasks, as many as make the
  // evaluation shortest (Si64 on 35 threads: about 50 of 128; two Si atoms: none). Which part goes where
  // depends only on the data, the share and the thread count, so results repeat.
  const int nthreads = std::max(1, omp_get_max_threads() - 1);
  std::vector<int> ndev(groups.size());
  for (std::size_t g = 0; g < groups.size(); ++g) {
    const int nc = static_cast<int>(groups[g].atoms.size());
    ndev[g] = share_ >= 0.0 && !single ? std::min(nc, std::max(0, static_cast<int>(std::lround(share_ * nc)))) : nc;
  }
  // (single precision: every part on the device, which is then far faster than the host's threads)
  if (share_ < 0.0 && !single) {
    std::vector<double> cost;  // per part, in the list's order
    for (const Group& G : groups)
      cost.insert(cost.end(), G.atoms.size(), static_cast<double>(data_[G.sp].nx) * data_[G.sp].xc_end);
    const int nparts = static_cast<int>(cost.size());
    double total = 0.0;
    for (const double c : cost) total += c;
    // (the host's parts go to its threads as halves of their radial range: rounds of half parts)
    int best_h = 0;
    double best = total;
    double sum = 0.0, top = 0.0;
    for (int h = 1; h <= nparts; ++h) {
      sum += cost[nparts - h];
      top = std::max(top, cost[nparts - h]);
      const double rounds = std::ceil(2.0 * h / nthreads);
      const double t = std::max(total - sum, kHostRatio * std::max(sum / nthreads, 0.5 * rounds * top));
      if (t < best) {
        best = t;
        best_h = h;
      }
    }
    for (int g = static_cast<int>(groups.size()) - 1; g >= 0 && best_h > 0; --g) {
      const int take = std::min(ndev[g], best_h);
      ndev[g] -= take;
      best_h -= take;
    }
  }
  std::vector<std::pair<int, int>> host_tasks;
  for (std::size_t g = 0; g < groups.size(); ++g)
    for (int j = ndev[g]; j < static_cast<int>(groups[g].atoms.size()); ++j) host_tasks.emplace_back(static_cast<int>(g), j);
  std::exception_ptr dev_error;
  auto device_part = [&] {
    try {
      dev.make_current();
      for (std::size_t g = 0; g < groups.size(); ++g) {
        Group& G = groups[g];
        if (ndev[g] > 0) gpu_->run(G.sp, G.ae, ndev[g], G.rho.data(), G.exc.data(), d ? G.vxc.data() : nullptr, single);
      }
    } catch (...) {
      dev_error = std::current_exception();
    }
  };
  if (host_tasks.empty()) {
    device_part();
  } else {
    std::thread device_thread(device_part);
    std::exception_ptr host_error;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      // Each host part in two tasks, the halves of its radial range split on a block boundary (xc_range), so
      // that the threads' last round is half as long; then per part the energy from both halves' sums by
      // direction, and the divergence's radial part on the whole mesh. The potential is the whole range's
      // bit for bit; the energy's sum is split in two.
      const bool want_v = d != nullptr;
      const int nh = static_cast<int>(host_tasks.size());
      std::vector<std::size_t> off(nh + 1, 0);  // each part's scratch in host_scratch_: eix of both halves, h0, divs
      for (int t = 0; t < nh; ++t) {
        const SpeciesData& P = data_[groups[host_tasks[t].first].sp];
        const std::size_t n = static_cast<std::size_t>(nspin_) * P.l1 * P.mesh;
        off[t + 1] = off[t] + 2 * static_cast<std::size_t>(P.nx) + (want_v && gga_ ? 2 * n : 0);
      }
      if (host_scratch_.size() < off[nh]) host_scratch_.resize(off[nh]);
      auto part_of = [&](int t, const SpeciesData*& P, double*& rho, double*& vxc, std::size_t& n) {
        Group& G = groups[host_tasks[t].first];
        const int j = host_tasks[t].second;
        P = &data_[G.sp];
        n = static_cast<std::size_t>(nspin_) * P->l1 * P->mesh;
        rho = G.rho.data() + j * n;
        vxc = want_v ? G.vxc.data() + j * n : nullptr;
      };
      parallel_tasks(nh, [&](int t) {
        const SpeciesData* P;
        double *rho, *vxc;
        std::size_t n;
        part_of(t, P, rho, vxc, n);
        std::fill(host_scratch_.begin() + off[t], host_scratch_.begin() + off[t + 1], 0.0);
        if (vxc) std::fill(vxc, vxc + n, 0.0);
      }, nthreads);
      parallel_tasks(2 * nh, [&](int task) {
        const int t = task / 2, half = task % 2;
        const SpeciesData* P;
        double *rho, *vxc;
        std::size_t n;
        part_of(t, P, rho, vxc, n);
        const bool ae = groups[host_tasks[t].first].ae;
        const int mid = std::min(P->xc_end, 64 * ((P->xc_end + 127) / 128));
        double* s = host_scratch_.data() + off[t];
        double* h0 = want_v && gga_ ? s + 2 * P->nx : nullptr;
        xc_range(*P, rho, ae ? P->core_ae : P->core_ps, want_v, half ? mid : 0, half ? P->xc_end : mid,
                 s + half * P->nx, vxc, h0, h0 ? h0 + n : nullptr);
      }, nthreads);
      parallel_tasks(nh, [&](int t) {
        const SpeciesData* P;
        double *rho, *vxc;
        std::size_t n;
        part_of(t, P, rho, vxc, n);
        Group& G = groups[host_tasks[t].first];
        const double* s = host_scratch_.data() + off[t];
        double e = 0.0;
        for (int ix = 0; ix < P->nx; ++ix) e += P->ww[ix] * (s[ix] + s[P->nx + ix]);
        G.exc[host_tasks[t].second] = e + (G.ae ? P->tail_ae : P->tail_ps);
        if (!vxc) return;
        if (gga_) xc_divergence(*P, vxc, s + 2 * P->nx, s + 2 * P->nx + n);
        for (std::size_t o = 0; o < n; o += P->mesh) std::fill(vxc + o + P->kkbeta, vxc + o + P->mesh, 0.0);
      }, nthreads);
    } catch (...) {
      host_error = std::current_exception();
    }
    const double t_host = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    device_thread.join();
    if (host_error) std::rethrow_exception(host_error);
    if (dev.profiler().enabled) dev.profiler().add("PAW XC (host share): points", t_host);
  }
  if (dev_error) std::rethrow_exception(dev_error);
  if (d) {
    tm.emplace(dev, "PAW one-centre: D1 integrals (host)");
    parallel_tasks(natoms_, [&](int a) {
      if (slot_ae[a] < 0) return;
      for (const int slot : {slot_ae[a], slot_ps[a]}) {
        const Group& G = groups[slot / natoms_];
        const int j = slot % natoms_;
        const SpeciesData& P = data_[G.sp];
        const std::size_t n = static_cast<std::size_t>(nspin_) * P.l1 * P.mesh;
        add_d1(a, P, G.ae, G.vxc.data() + j * n, G.vh[j].data(), *d);
      }
    });
  }
  PawEnergy E;
  for (int a = 0; a < natoms_; ++a) {
    if (slot_ae[a] < 0) continue;
    const Group& ga = groups[slot_ae[a] / natoms_];
    const Group& gp = groups[slot_ps[a] / natoms_];
    const int ja = slot_ae[a] % natoms_, jp = slot_ps[a] % natoms_;
    E.hartree_ae += ga.eh[ja];
    E.hartree_ps += gp.eh[jp];
    E.xc_ae += ga.exc[ja];
    E.xc_ps += gp.exc[jp];
  }
  E.total = E.hartree_ae + E.xc_ae - E.hartree_ps - E.xc_ps;
  return E;
}

void PawOneCentre::set_device(Device* dev, double share) {
  gpu_.reset();
  share_ = 1.0;
  // (meta-GGAs: the one-centre terms stay on the host's threads; the device kernels have no tau)
  if (!dev || !active_ || mgga_) return;
  gpu_ = std::make_unique<PawXcDevice>(*dev, data_, nspin_, xc_, xc_lda_);
  const bool fast = dev->fp64_ratio() > 0 && dev->fp64_ratio() <= 4;
  slow_fp64_ = !fast;
  share_ = share >= 0.0 ? std::min(share, 1.0) : (fast ? 1.0 : -1.0);
}

PawOneCentre::~PawOneCentre() = default;

std::vector<double> PawOneCentre::starting_becsum(const std::vector<double>& start_mag) const {
  std::vector<double> b(size(), 0.0);
  const int nm = nmax_;
  for (int a = 0; a < natoms_; ++a) {
    const int sp = atom_species_[a];
    const SpeciesData& P = data_[sp];
    if (!P.paw) continue;
    const double mag = nspin_ == 2 && sp < static_cast<int>(start_mag.size()) ? start_mag[sp] : 0.0;
    for (int s = 0; s < nspin_; ++s) {
      const double share = nspin_ == 1 ? 1.0 : 0.5 * (s == 0 ? 1.0 + mag : 1.0 - mag);
      for (int i = 0; i < P.nh; ++i)
        b[((static_cast<std::size_t>(s) * natoms_ + a) * nm + i) * nm + i] = share * P.proj_occ[i];
    }
  }
  symmetrize(b);
  return b;
}

void PawOneCentre::set_symmetry(const Symmetry& sym, const Lattice& lat) {
  sym_image_.clear();
  sym_d_.clear();
  if (sym.nops() <= 1 || !active_) return;
  const int nm = nmax_;
  for (int op = 0; op < sym.nops(); ++op) {
    const Mat3 r = sym.rotation(lat, op);
    std::vector<double> dl[kLMax + 1];
    for (int l = 0; l <= kLMax; ++l) dl[l] = harmonic_rotation(l, r);
    std::vector<int> image(natoms_);
    std::vector<double> dall(static_cast<std::size_t>(natoms_) * nm * nm, 0.0);
    for (int a = 0; a < natoms_; ++a) {
      image[a] = sym.image(op, a);
      const SpeciesData& P = data_[atom_species_[a]];
      if (!P.paw) continue;
      double* d = dall.data() + static_cast<std::size_t>(a) * nm * nm;
      // block-diagonal over the projectors' (beta, l) blocks
      for (int i0 = 0; i0 < P.nh;) {
        const int l = P.proj_l[i0], deg = 2 * l + 1;
        for (int p = 0; p < deg; ++p)
          for (int q = 0; q < deg; ++q) d[(i0 + p) * nm + i0 + q] = dl[l][p * deg + q];
        i0 += deg;
      }
    }
    sym_image_.push_back(std::move(image));
    sym_d_.push_back(std::move(dall));
  }
}

void PawOneCentre::symmetrize(std::vector<double>& m) const {
  if (sym_image_.empty()) return;
  LDFT_REQUIRE(m.size() == size(), "PAW: array of the wrong size to symmetrise");
  const int nm = nmax_, nops = static_cast<int>(sym_image_.size());
  std::vector<double> out(m.size(), 0.0), tmp(static_cast<std::size_t>(nm) * nm);
  for (int s = 0; s < nspin_; ++s)
    for (int op = 0; op < nops; ++op)
      for (int a = 0; a < natoms_; ++a) {
        const SpeciesData& P = data_[atom_species_[a]];
        if (!P.paw) continue;
        const int deg = P.nh, b = sym_image_[op][a];
        const double* n = m.data() + (static_cast<std::size_t>(s) * natoms_ + a) * nm * nm;
        const double* d = sym_d_[op].data() + static_cast<std::size_t>(a) * nm * nm;
        double* o = out.data() + (static_cast<std::size_t>(s) * natoms_ + b) * nm * nm;
        for (int p = 0; p < deg; ++p)
          for (int q = 0; q < deg; ++q) {
            double t = 0.0;
            for (int k = 0; k < deg; ++k) t += d[p * nm + k] * n[k * nm + q];
            tmp[p * nm + q] = t;
          }
        for (int p = 0; p < deg; ++p)
          for (int q = 0; q < deg; ++q) {
            double t = 0.0;
            for (int k = 0; k < deg; ++k) t += tmp[p * nm + k] * d[q * nm + k];
            o[p * nm + q] += t / nops;
          }
      }
  for (std::size_t blk = 0; blk < out.size() / (static_cast<std::size_t>(nm) * nm); ++blk) {
    double* b = out.data() + blk * nm * nm;
    for (int i = 0; i < nm; ++i)
      for (int j = i; j < nm; ++j) b[i * nm + j] = b[j * nm + i] = 0.5 * (b[i * nm + j] + b[j * nm + i]);
  }
  // atoms without PAW data keep their entries
  for (int s = 0; s < nspin_; ++s)
    for (int a = 0; a < natoms_; ++a)
      if (!data_[atom_species_[a]].paw)
        std::copy_n(m.data() + (static_cast<std::size_t>(s) * natoms_ + a) * nm * nm, static_cast<std::size_t>(nm) * nm,
                    out.data() + (static_cast<std::size_t>(s) * natoms_ + a) * nm * nm);
  m = std::move(out);
}

double PawOneCentre::dot(const std::vector<double>& a, const std::vector<double>& b) const {
  LDFT_REQUIRE(a.size() == size() && b.size() == size(), "PAW: arrays of the wrong size");
  double t = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) t += a[i] * b[i];
  return t;
}

}  // namespace ldft
