#include "operators/paw.hpp"

#include <algorithm>
#include <cmath>
#include <exception>

#include "core/error.hpp"
#include "numerics/gaunt.hpp"
#include "numerics/special.hpp"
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

}  // namespace

PawOneCentre::PawOneCentre(const std::vector<Species>& species, const AtomList& atoms, int nmax, int nspin, int xc)
    : nspin_(nspin), natoms_(atoms.natoms()), nmax_(nmax), xc_(xc), xc_lda_(lda_part(xc)), atom_species_(atoms.species()) {
  gga_ = xc_is_gga(xc);
  const Gaunt gaunt(kLMax);
  data_.resize(species.size());
  for (std::size_t s = 0; s < species.size(); ++s) {
    const Species& sp = species[s];
    SpeciesData& P = data_[s];
    if (!sp.paw || atoms.count(static_cast<int>(s)) == 0) continue;
    LDFT_REQUIRE(!xc_is_mgga(xc), "PAW data sets with meta-GGA functionals are not built");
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
    // the pair densities' harmonics
    for (int i = 0; i < P.nh; ++i)
      for (int j = i; j < P.nh; ++j)
        for (int LM = 0; LM < P.l1; ++LM) {
          const double ap = gaunt(LM, P.proj_lm[i], P.proj_lm[j]);
          if (std::fabs(ap) > 1e-12) P.terms.push_back({i, j, beta_pair(P.proj_beta[i], P.proj_beta[j], P.nbeta), LM, ap});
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
}

double PawOneCentre::xc_part(const SpeciesData& P, const std::vector<double>& rho, const std::vector<double>& core,
                             std::vector<double>& vxc, bool want_v) const {
  // The radial mesh in blocks of kBlock points: every array of the directions (densities, gradients, the
  // functional's derivatives, the projected h) is a block's, so that they stay in the core's cache (whole-mesh
  // arrays streamed some 190 MB per atom and part through memory for JTH Si with PBE; 29 Nov 2026). Only the
  // radial derivative of the projected h needs the whole mesh and comes at the end. Every sum is taken in the
  // order of the whole-mesh version, so the results are the same to the last bit. Without want_v the
  // potential's projections are left out (the energy of the output becsum).
  constexpr int kBlock = 64;
  const int M = P.mesh, nx = P.nx, l1 = P.l1, l2 = P.l2, ns = nspin_;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(l1) * M;
  constexpr int kHalo = kBlock + 4;  // the densities of a block and its neighbours (the radial stencil)
  std::vector<double> rad(static_cast<std::size_t>(ns) * nx * kHalo), a(kHalo);
  std::vector<double> grad, hv, h12, ang, h0, divs;
  std::vector<double> v1(static_cast<std::size_t>(ns) * nx * kBlock);
  if (gga_) {
    grad.resize(static_cast<std::size_t>(ns) * 3 * nx * kBlock);
    hv.resize(static_cast<std::size_t>(ns) * 3 * nx * kBlock);
    h12.resize(static_cast<std::size_t>(2) * l2 * kBlock);
    ang.resize(static_cast<std::size_t>(nx) * kBlock);
    if (want_v) {
      h0.assign(static_cast<std::size_t>(ns) * l1 * M, 0.0);    // the radial part of h projected, whole mesh
      divs.assign(static_cast<std::size_t>(ns) * l1 * M, 0.0);  // the angular divergence projected, whole mesh
    }
  }
  std::vector<double> eix(nx, 0.0);
  if (want_v) vxc.assign(static_cast<std::size_t>(ns) * l1 * M, 0.0);
  else vxc.clear();
  for (int k0 = 0; k0 < M; k0 += kBlock) {
    const int k1 = std::min(M, k0 + kBlock), nk = k1 - k0;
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
          const double* rl = rho.data() + s * sl1 + LM * sM;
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
            const double* rl = rho.data() + s * sl1 + LM * sM;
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
      std::fill(hv.begin(), hv.end(), 0.0);
    }
    // the functional at every point: energy, v1 = d e / d n and h = (d e / d grad n) r^2 (theta part / sin theta)
    std::fill(v1.begin(), v1.end(), 0.0);
    for (int ix = 0; ix < nx; ++ix) {
      double& e_ix = eix[ix];  // summed point by point, as over the whole mesh
      const double ist = 1.0 / P.sin_th[ix];
      for (int k = k0; k < k1; ++k) {
        const int kk = k - k0;
        double e = 0.0;
        if (ns == 1) {
          const std::size_t o = static_cast<std::size_t>(ix) * kBlock + kk;
          const double n = rad[static_cast<std::size_t>(ix) * kHalo + (k - lo)] / P.r2[k] + core[k], an = std::fabs(n);
          // Quantum ESPRESSO's conventions: the functional of |n|, the LDA energy with the sign of n, the
          // gradient correction only above n = 1e-6 and |grad n|^2 = 1e-10, nothing at |n| <= 1e-10
          if (an <= 1e-10) continue;
          double sigma = 0.0, g[3] = {0.0, 0.0, 0.0};
          if (gga_) {
            for (int c = 0; c < 3; ++c) g[c] = grad[(static_cast<std::size_t>(c) * nx + ix) * kBlock + kk];
            sigma = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
          }
          if (!gga_ || an <= 1e-6 || sigma <= 1e-10) {
            const XcPoint p = xc_point_unpolarised(xc_lda_, an, 0.0);
            e = n < 0.0 ? -p.e : p.e;
            v1[o] = p.vra;
          } else {
            const XcPoint p = xc_point_unpolarised(xc_, an, sigma);
            e = p.e;
            if (n < 0.0) e -= 2.0 * xc_point_unpolarised(xc_lda_, an, 0.0).e;
            v1[o] = p.vra;
            const double v2 = (p.vsaa + 0.5 * p.vsab) * P.r2[k];
            hv[(0 * static_cast<std::size_t>(nx) + ix) * kBlock + kk] = v2 * g[0];
            hv[(1 * static_cast<std::size_t>(nx) + ix) * kBlock + kk] = v2 * g[1];
            hv[(2 * static_cast<std::size_t>(nx) + ix) * kBlock + kk] = v2 * g[2] * ist;
          }
        } else {
          // Quantum ESPRESSO's spin conventions (xc_lsda, gcx_spin, gcc_spin), which differ from the plane-wave
          // part's where a spin density is negative (pseudo densities with compensation charges) or small:
          // - the LDA of |n| (n = n_up + n_dn with the core) and zeta = m / |n| kept within [-1, 1], its energy
          //   with the sign of n, nothing at |n| <= 1e-10;
          // - exchange gradient corrections per spin, none for a spin at or below 1e-10 or with |grad| <= 1e-10;
          // - the correlation gradient correction of (n, zeta, |grad n|), none at n <= 1e-6, |grad n| <= 1e-6
          //   or |zeta| > 1, with zeta kept within 1 - 1e-6.
          // The corrections are the full GGA kernels less their LDA parts.
          const std::size_t ou = static_cast<std::size_t>(ix) * kBlock + kk;
          const std::size_t od = (static_cast<std::size_t>(nx) + ix) * kBlock + kk;
          const double na = rad[static_cast<std::size_t>(ix) * kHalo + (k - lo)] / P.r2[k] + 0.5 * core[k];
          const double nb = rad[(static_cast<std::size_t>(nx) + ix) * kHalo + (k - lo)] / P.r2[k] + 0.5 * core[k];
          const double n = na + nb, an = std::fabs(n);
          if (an <= 1e-10) continue;
          const double z = std::clamp((na - nb) / an, -1.0, 1.0);
          const XcPoint pl = xc_point(xc_lda_, 0.5 * (1.0 + z) * an, 0.5 * (1.0 - z) * an, 0.0, 0.0, 0.0);
          e = n < 0.0 ? -pl.e : pl.e;
          double va = pl.vra, vb = pl.vrb;
          if (gga_) {
            double ga[3], gb[3], ha[3] = {0.0, 0.0, 0.0}, hb[3] = {0.0, 0.0, 0.0};  // h_s = d e / d grad n_s
            for (int c = 0; c < 3; ++c) {
              ga[c] = grad[((0 * 3 + static_cast<std::size_t>(c)) * nx + ix) * kBlock + kk];
              gb[c] = grad[((1 * 3 + static_cast<std::size_t>(c)) * nx + ix) * kBlock + kk];
            }
            const double saa = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
            const double sbb = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
            if (n > 1e-10) {
              const double rs[2] = {na, nb}, ss[2] = {saa, sbb};
              double* vs[2] = {&va, &vb};
              double* hs[2] = {ha, hb};
              const double* gs[2] = {ga, gb};
              for (int s = 0; s < 2; ++s) {
                if (rs[s] <= 1e-10 || std::sqrt(ss[s]) <= 1e-10) continue;
                // E_x[n_s] = E_x[2 n_s] / 2
                double ep, dp, sp, el, dl;
                xcg_gga_x_pbe(2.0 * rs[s], 4.0 * ss[s], ep, dp, sp);
                xcg_lda_x(2.0 * rs[s], el, dl);
                e += 0.5 * (ep - el);
                *vs[s] += dp - dl;
                for (int c = 0; c < 3; ++c) hs[s][c] += 4.0 * sp * gs[s][c];
              }
            }
            if (n > 1e-6) {
              double zc = (na - nb) / n;
              const double gt[3] = {ga[0] + gb[0], ga[1] + gb[1], ga[2] + gb[2]};
              const double st = gt[0] * gt[0] + gt[1] * gt[1] + gt[2] * gt[2];
              if (std::fabs(zc) <= 1.0 && std::sqrt(st) > 1e-6) {
                zc = std::clamp(zc, -(1.0 - 1e-6), 1.0 - 1e-6);
                const double ca = 0.5 * (1.0 + zc) * n, cb = 0.5 * (1.0 - zc) * n;
                double ep, da, db, ds, el, la, lb;
                if (xc_ == kXcPbe) {
                  xcg_gga_c_pbe(ca, cb, st, ep, da, db, ds);
                  xcg_lda_c_pw(ca, cb, el, la, lb);
                } else {
                  xcg_gga_c_pbeqe(ca, cb, st, ep, da, db, ds);
                  xcg_lda_c_pwqe(ca, cb, el, la, lb);
                }
                e += ep - el;
                va += da - la;
                vb += db - lb;
                for (int c = 0; c < 3; ++c) {
                  ha[c] += 2.0 * ds * gt[c];
                  hb[c] += 2.0 * ds * gt[c];
                }
              }
            }
            for (int c = 0; c < 3; ++c) {
              const double f = (c == 2 ? ist : 1.0) * P.r2[k];
              hv[((0 * 3 + static_cast<std::size_t>(c)) * nx + ix) * kBlock + kk] = ha[c] * f;
              hv[((1 * 3 + static_cast<std::size_t>(c)) * nx + ix) * kBlock + kk] = hb[c] * f;
            }
          }
          v1[ou] = va;
          v1[od] = vb;
        }
        e_ix += P.sw_mesh[k] * e * P.r2[k];
      }
    }
    if (!want_v) continue;
    // potentials projected onto the harmonics: v_LM = sum_ix w Y_LM v1 - div h
    for (int s = 0; s < ns; ++s)
      for (int ix = 0; ix < nx; ++ix) {
        const double* vi = v1.data() + (static_cast<std::size_t>(s) * nx + ix) * kBlock;
        const double* y = P.ylm.data() + static_cast<std::size_t>(ix) * l2;
        for (int LM = 0; LM < l1; ++LM) {
          const double c = P.ww[ix] * y[LM];
          double* o = vxc.data() + s * sl1 + LM * sM + k0;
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
              double* o = c == 0 ? h0.data() + s * sl1 + LM * sM + k0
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
          double* dv = divs.data() + s * sl1 + LM * sM + k0;
          for (int ix = 0; ix < nx; ++ix) {
            const double w = P.ww[ix] * P.ylm[static_cast<std::size_t>(ix) * l2 + LM];
            const double* ai = ang.data() + static_cast<std::size_t>(ix) * kBlock;
            for (int kk = 0; kk < nk; ++kk) dv[kk] += w * ai[kk];
          }
        }
      }
    }
  }
  double energy = 0.0;
  for (int ix = 0; ix < nx; ++ix) energy += P.ww[ix] * eix[ix];
  if (gga_ && want_v) {
    std::vector<double> gr(M);
    for (int s = 0; s < ns; ++s)
      for (int LM = 0; LM < l1; ++LM) {
        double* o = vxc.data() + s * sl1 + LM * sM;
        const double* dv = divs.data() + s * sl1 + LM * sM;
        radial_gradient(M, h0.data() + s * sl1 + LM * sM, P.r.data(), gr.data());
        for (int k = 0; k < M; ++k) o[k] -= dv[k] / (P.r2[k] * P.r[k]) + gr[k] / P.r2[k];
      }
  }
  return energy;
}

double PawOneCentre::one_part(const SpeciesData& P, const double* bpack, bool ae, std::vector<double>* v, double* eh,
                              double* exc) const {
  const int M = P.mesh, l1 = P.l1, ns = nspin_, nL = P.lmax_rho + 1, nh = P.nh;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(l1) * M;
  const std::vector<double>& func = ae ? P.pfunc : P.ptfunc;
  // rho_LM(k) = sum_ij B_ij c(LM; i, j) (p_ij(k) [+ Q^L_ij(k)]), r^2 included, without the core
  std::vector<double> rho(static_cast<std::size_t>(ns) * l1 * M, 0.0);
  for (int s = 0; s < ns; ++s)
    for (const Term& t : P.terms) {
      const double b = bpack[(static_cast<std::size_t>(s) * nh + t.i) * nh + t.j];
      if (std::fabs(b) < 1e-12) continue;
      const double c = b * t.ap;
      double* o = rho.data() + s * sl1 + t.LM * sM;
      const double* f = func.data() + static_cast<std::size_t>(t.nmb) * M;
      for (int k = 0; k < M; ++k) o[k] += c * f[k];
      if (!ae) {
        const double* q = P.qfunc.data() + (static_cast<std::size_t>(t.nmb) * nL + isqrt(t.LM)) * M;
        for (int k = 0; k < M; ++k) o[k] += c * q[k];
      }
    }
  // Hartree: v_LM of the total charge, E_H = 1/2 sum_LM S_M[v_LM rho_LM]
  std::vector<double> vh(static_cast<std::size_t>(l1) * M), f(M), tot(M);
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
  std::vector<double> vxc;
  const double e_xc = xc_part(P, rho, ae ? P.core_ae : P.core_ps, vxc, v != nullptr);
  *eh = e_h;
  *exc = e_xc;
  if (v) {
    v->assign(vxc.size(), 0.0);
    for (int s = 0; s < ns; ++s)
      for (std::size_t i = 0; i < sl1; ++i) (*v)[s * sl1 + i] = vxc[s * sl1 + i] + vh[i];
  }
  return e_h + e_xc;
}

PawEnergy PawOneCentre::evaluate(const std::vector<double>& bec, std::vector<double>* d) const {
  LDFT_REQUIRE(bec.size() == size(), "PAW: becsum has the wrong size");
  if (d) d->assign(size(), 0.0);
  // The atoms are independent: in parallel, each into its own energies and its own block of D, summed in
  // the atoms' order afterwards (the same sums at any thread count).
  std::vector<PawEnergy> per(natoms_);
  std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
  for (int a = 0; a < natoms_; ++a) {
    try {
      per[a] = atom_terms(a, bec, d);
    } catch (...) {
#pragma omp critical(paw_failure)
      if (!failure) failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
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
  const int nm = nmax_;
  const int nh = P.nh, M = P.mesh, K = P.kkbeta, nL = P.lmax_rho + 1;
  const std::vector<double>& wk = P.sw_kk;
  const std::size_t sM = M, sl1 = static_cast<std::size_t>(P.l1) * M;
  // QE's packed becsum: off-diagonal pairs twice
  std::vector<double> bp(static_cast<std::size_t>(nspin_) * nh * nh, 0.0);
  for (int s = 0; s < nspin_; ++s)
    for (int i = 0; i < nh; ++i)
      for (int j = i; j < nh; ++j)
        bp[(static_cast<std::size_t>(s) * nh + i) * nh + j] =
            (i == j ? 1.0 : 2.0) * bec[((static_cast<std::size_t>(s) * natoms_ + a) * nm + i) * nm + j];
  for (int part = 0; part < 2; ++part) {
    const bool ae = part == 0;
    std::vector<double> v;
    double eh = 0.0, exc = 0.0;
    one_part(P, bp.data(), ae, d ? &v : nullptr, &eh, &exc);
    (ae ? E.hartree_ae : E.hartree_ps) += eh;
    (ae ? E.xc_ae : E.xc_ps) += exc;
    if (!d) continue;
    // D1_ij += sgn sum_LM c(LM; i, j) S_kkbeta[(p_ij [+ Q^L_ij]) v_LM]
    const double sgn = ae ? 1.0 : -1.0;
    const std::vector<double>& func = ae ? P.pfunc : P.ptfunc;
    for (int s = 0; s < nspin_; ++s)
      for (const Term& t : P.terms) {
        const double* vl = v.data() + s * sl1 + t.LM * sM;
        const double* fu = func.data() + static_cast<std::size_t>(t.nmb) * M;
        double integral = 0.0;
        if (ae) {
          for (int k = 0; k < K; ++k) integral += wk[k] * fu[k] * vl[k];
        } else {
          const double* q = P.qfunc.data() + (static_cast<std::size_t>(t.nmb) * nL + isqrt(t.LM)) * M;
          for (int k = 0; k < K; ++k) integral += wk[k] * (fu[k] + q[k]) * vl[k];
        }
        const double add = sgn * t.ap * integral;
        double* dd = d->data() + (static_cast<std::size_t>(s) * natoms_ + a) * nm * nm;
        dd[t.i * nm + t.j] += add;
        if (t.j != t.i) dd[t.j * nm + t.i] += add;
      }
  }
  return E;
}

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
