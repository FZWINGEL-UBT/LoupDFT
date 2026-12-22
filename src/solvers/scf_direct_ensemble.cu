// Layer 4 (solvers): direct minimisation of the free energy with a smearing (ensemble DFT; ScfOptions::direct_min
// with a smearing). The scheme of Freysoldt, Boeck and Neugebauer (PRB 79, 241103, 2009):
//
// The variables are all nb bands X of every channel (orthonormal) and a Hermitian matrix eta per channel, the
// auxiliary subspace Hamiltonian. eta = U diag(e) U^H gives the occupations o_i = w_k g theta((mu - e_i) / width)
// (mu fixes the electron count; with a fixed moment, one mu per spin) of the rotated bands Y = X U, and
//   F(X, eta) = sum o_i <y_i|T + V_nl|y_i> + E_loc + E_H + E_xc [+ E_U] + E_Ewald - T S(o).
// At a minimum eta is the subspace Hamiltonian Hs = X^H H X and the bands are eigenvectors: the SCF's state.
//   - the bands' gradient dF/dX* = (1 - X X^H) H Y diag(o) U^H; the direction -K of it (Teter, Payne and Allan's
//     preconditioner, Polak-Ribiere conjugation of the band part);
//   - eta's direction Hs - eta (in eta's eigenbasis: Hs - diag e), a descent direction;
//   - one line search on (X + l D, eta + l (Hs - eta)), the step the secant's zero of the directional derivative,
//     which is exact in both parts: 2 Re sum <D|dF/dX*> plus, in eta's eigenbasis with Delta the step of eta,
//       sum_{i != j} o_i 2 Re[Hs_ij Delta_ji] / (e_i - e_j)    (the rotation; o_i' at degenerate pairs)
//       + sum_i o_i' (Hs_ii - e_i - <Hs - e>) Delta_ii,       <a> = sum o' a / sum o' (the Fermi level's move)
//     with o' = d o / d e.
// Norm-conserving data sets (DFT+U included as in direct_minimize), and ultrasoft and PAW ones (without U):
// the bands S-orthonormal, the gradient (H Y - S Y Hs) diag(o) U^H, directions with X^H S D = 0, the
// augmentation density and becsum of Y, D = D0 + int V Q (+ D1 of the symmetrised becsum), and
// F = sum o <y|T|y> + D0 . B + E_loc + E_H + E_xc + E_PAW(B) + E_Ewald - TS (the SCF's energy). Fixed
// occupations take this path too with an overlap (o' = 0: eta only rotates the filled and empty bands). The end is the same: one eigensolve at the
// final potential, the occupations of its eigenvalues, the state the forces and stress take.
#include "solvers/scf.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "numerics/dense_batched.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

namespace {

using cd = std::complex<double>;

// c = a b (m x m, column-major), op: 'N' or 'C' for each of a and b
void mat_mul(int m, const cd* a, char opa, const cd* b, char opb, cd* c) {
  auto at = [&](const cd* x, char op, int i, int j) {
    return op == 'N' ? x[i + static_cast<std::size_t>(j) * m] : std::conj(x[j + static_cast<std::size_t>(i) * m]);
  };
  for (int j = 0; j < m; ++j)
    for (int i = 0; i < m; ++i) {
      cd s = 0.0;
      for (int l = 0; l < m; ++l) s += at(a, opa, i, l) * at(b, opb, l, j);
      c[i + static_cast<std::size_t>(j) * m] = s;
    }
}

}  // namespace

void ScfDriver::direct_minimize_ensemble(const ScfOptions& opt, ScfResult& res, std::vector<double>& pb_out) {
  ScopedTimer timer(dev_, "direct minimisation (ensemble)");
  LDFT_REQUIRE(!(aug_ && hubbard_), "direct minimisation: DFT+U with ultrasoft or PAW data sets is not built");
  const bool smeared = opt.smearing != Smearing::None;
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nspin = nspin_;
  const int nks = ham_.nks(), nk = ham_.basis().nk(), m = davidson_.nband();
  const int npw = ham_.basis().npw_pad();
  const bool real = ham_.basis().gamma_half();
  const double vol = grid_.basis().lattice().volume();
  const double dvol = vol / static_cast<double>(n);
  const int natoms = atoms_.natoms();
  const bool mgga = tau_out_ != nullptr;
  const double* kin = ham_.basis().d_kin();
  const double gdeg = 2.0 / nspin;
  const std::vector<double>& kweight = ham_.basis().kweight();
  const bool split_spins = nspin == 2 && !std::isnan(opt.fixed_moment);
  const i64 sx = static_cast<i64>(m) * npw, len = nks * sx, sg = static_cast<i64>(m) * m, nvec = static_cast<i64>(nks) * m;

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  c64* x = ar.alloc<c64>(len);   // the bands
  c64* y = ar.alloc<c64>(len);   // X U, then H Y
  c64* hy = ar.alloc<c64>(len);  // H Y, then the projected H Y diag(o / (w g))
  c64* g = ar.alloc<c64>(len);   // the band gradient in X's basis (without the factors w_k g)
  c64* kg = ar.alloc<c64>(len);
  c64* gd = ar.alloc<c64>(len);  // the gradient the direction is made of: the residual without the fillings
  c64* d = ar.alloc<c64>(len);
  c64* xt = ar.alloc<c64>(len);
  c64* sxv = aug_ ? ar.alloc<c64>(len) : nullptr;  // S X (overlap)
  c64* sy = aug_ ? ar.alloc<c64>(len) : nullptr;   // S Y
  c64* gram = ar.alloc<c64>(nks * sg);
  c64* du = ar.alloc<c64>(nks * sg);  // U on the device
  double* dw = ar.alloc<double>(nvec);    // o: the rotated bands' weights in the density
  double* dfr = ar.alloc<double>(nvec);   // o / (w_k g): fillings 0 .. 1
  double* dkw = ar.alloc<double>(nvec);   // w_k g per column (the derivative's factor)
  double* dek = ar.alloc<double>(nvec);
  double* dg2 = ar.alloc<double>(nvec);
  double* dval = ar.alloc<double>(nvec);
  c64* comp = ar.alloc<c64>(static_cast<i64>(nspin) * ng);
  double* tmp = ar.alloc<double>(2 * n);
  {
    std::vector<double> kw(nvec);
    for (int ks = 0; ks < nks; ++ks)
      for (int b = 0; b < m; ++b) kw[static_cast<std::size_t>(ks) * m + b] = kweight[ks % nk] * gdeg;
    dev_.upload(dkw, kw.data(), kw.size() * sizeof(double));
  }

  // the start: the solver's vectors and eigenvalues
  // x orthonormal (in S's metric with an overlap; sxv = S x then)
  auto orth = [&]() {
    if (aug_) {
      ham_.apply_s(x, sxv, m);
      orthonormalize_s(dev_, x, sxv, nks, m, npw, real);
    } else {
      orthonormalize(dev_, x, nks, m, npw, real);
    }
  };
  const c64* psi = davidson_.psi();
  dev_.copy(x, psi, static_cast<std::size_t>(len) * sizeof(c64));
  orth();
  // with an overlap: D0 per spin (the energy's non-local term), the PAW becsum and D1
  std::vector<double> d0s;
  if (aug_) {
    const std::vector<double>& d0 = aug_->d0();
    for (int s = 0; s < nspin; ++s) d0s.insert(d0s.end(), d0.begin(), d0.end());
  }
  std::vector<double> pb, pd1;
  PawEnergy pe;
  // eta's start: X^H H X at the SCF's last potential (the solver's eigenvalues are stale after the hand-over
  // from the single-precision solver: the first free energy came out 0.6 Ha above the SCF's on Au2, 5 Ha on
  // Fe2)
  std::vector<cd> eta(static_cast<std::size_t>(nks) * sg, 0.0);
  {
    ham_.apply(x, hy, m);
    wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, x, npw, sx, hy, npw, sx, c64{0, 0}, gram, m, sg, nks);
    std::vector<c64> h0(static_cast<std::size_t>(nks) * sg);
    dev_.download(h0.data(), gram, h0.size() * sizeof(c64));
    for (std::size_t i = 0; i < h0.size(); ++i) eta[i] = cd(h0[i].re, h0[i].im);
    for (int ks = 0; ks < nks; ++ks)  // (Hermitian to the last digit)
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < i; ++j) {
          cd& a = eta[static_cast<std::size_t>(ks) * sg + i + static_cast<std::size_t>(j) * m];
          cd& b = eta[static_cast<std::size_t>(ks) * sg + j + static_cast<std::size_t>(i) * m];
          const cd s = 0.5 * (a + std::conj(b));
          a = s;
          b = std::conj(s);
        }
  }

  const bool symmetrize = symmetrizer_ && !symmetrizer_->trivial();
  auto symmetrize_field = [&](double* f) {
    if (nspin == 1) {
      grid_.r_to_g(f, comp);
      symmetrizer_->apply(comp, 1);
      grid_.g_to_r(comp, f);
      return;
    }
    parallel_for(dev_, n, [=] __device__(i64 i) {
      tmp[i] = f[i] + f[n + i];
      tmp[n + i] = f[i] - f[n + i];
    });
    grid_.r_to_g(tmp, comp);
    grid_.r_to_g(tmp + n, comp + ng);
    symmetrizer_->apply(comp, 2);
    grid_.g_to_r(comp, tmp);
    grid_.g_to_r(comp + ng, tmp + n);
    parallel_for(dev_, n, [=] __device__(i64 i) {
      f[i] = 0.5 * (tmp[i] + tmp[n + i]);
      f[n + i] = 0.5 * (tmp[i] - tmp[n + i]);
    });
  };

  // The state at a point (X, eta): eta's eigen-decomposition, the occupations, Hs in eta's eigenbasis
  struct Point {
    std::vector<double> e, o, od;  // eigenvalues, occupations (with w_k), d o / d e
    std::vector<cd> u, hs;         // U, Hs = Y^H H Y [nks][m][m]
    std::vector<double> mu_avg;    // <Hs - e> per Fermi level group
    double ts = 0.0, fermi = 0.0;
    std::vector<double> fermi_spin;
  };
  Point cur, trial;
  std::vector<double> ns;
  std::vector<cd> hs_host(static_cast<std::size_t>(nks) * sg);
  std::vector<cd> ucd(static_cast<std::size_t>(nks) * sg);
  std::vector<double> evals(nvec);

  auto group_of = [&](int ks) { return split_spins ? ks / nk : 0; };
  // F(X, eta) with everything at the point; the gradient g (band part, projected, without w_k g)
  auto evaluate = [&](const std::vector<cd>& et, Point& p) {
    // eta = U diag(e) U^H on the device
    for (std::size_t i = 0; i < ucd.size(); ++i) ucd[i] = et[i];
    dev_.upload(du, ucd.data(), ucd.size() * sizeof(c64));
    double* dev_e = dval;
    heev_batched(dev_, du, m, dev_e, nks, real);
    dev_.download(evals.data(), dev_e, nvec * sizeof(double));
    p.e = evals;
    p.u.resize(ucd.size());
    dev_.download(p.u.data(), du, ucd.size() * sizeof(c64));
    const Occupations occ = compute_occupations(p.e, kweight, nspin, m, nelec_, opt.smearing, opt.width, opt.fixed_moment);
    p.o.assign(nvec, 0.0);
    p.od.assign(nvec, 0.0);
    std::vector<double> fr(nvec);
    for (int ks = 0; ks < nks; ++ks) {
      const double mu = split_spins ? occ.fermi_spin[ks / nk] : occ.fermi;
      for (int b = 0; b < m; ++b) {
        const std::size_t i = static_cast<std::size_t>(ks) * m + b;
        p.o[i] = kweight[ks % nk] * occ.occ[i];
        fr[i] = occ.occ[i] / gdeg;
        if (smeared) {
          const double xx = (mu - p.e[i]) / opt.width;
          p.od[i] = -kweight[ks % nk] * gdeg * smearing_theta_derivative(opt.smearing, xx) / opt.width;
        }
      }
    }
    p.ts = occ.smearing_term;
    p.fermi = occ.fermi;
    p.fermi_spin = occ.fermi_spin;
    dev_.upload(dw, p.o.data(), nvec * sizeof(double));
    dev_.upload(dfr, fr.data(), nvec * sizeof(double));
    // Y = X U, its density and potential
    wave_gemm(dev_, real, 'N', 'N', npw, m, m, c64{1, 0}, x, npw, sx, du, m, sg, c64{0, 0}, y, npw, sx, nks);
    density_.build(y, dw, m, rho_out_, tau_out_, -1);
    if (hubbard_) {
      hubbard_->occupations(y, dw, m, ns);
      hubbard_->symmetrize(ns);
    }
    if (aug_) {
      aug_->becsum(y, dw, m, bec_);
      aug_->add_density(bec_, rho_out_);
      if (paw_) {
        pb = bec_;
        paw_->symmetrize(pb);
        pe = paw_->evaluate(pb, &pd1);
        paw_->symmetrize(pd1);
      }
    }
    if (symmetrize) {
      symmetrize_field(rho_out_);
      if (mgga) symmetrize_field(tau_out_);
    }
    const PotentialEnergies en =
        potential_.compute(rho_out_, veff_, mgga ? tau_out_ : nullptr, mgga ? vtau_ : nullptr);
    ham_.set_potential(veff_, vtau_);
    if (hubbard_) hubbard_->set_potential(ns);
    double kn = 0.0;
    if (aug_) {
      // <T> + D0 . B with D0 alone, then the full D = D0 + int V Q (+ D1) for H
      nonlocal_->set_dmat(d0s);
      kn = ham_.kinetic_nonlocal_energy(y, dw, m);
      aug_->screened_d(veff_, dmat_);
      if (paw_)
        for (std::size_t i = 0; i < dmat_.size(); ++i) dmat_[i] += pd1[i];
      nonlocal_->set_dmat(dmat_);
    } else {
      kn = ham_.kinetic_nonlocal_energy(y, dw, m);
    }
    const double f = kn + en.local + en.hartree + en.xc + en.dipole + en.environment + res.e_ewald + (hubbard_ ? hubbard_->energy(ns) : 0.0) +
                     (paw_ ? pe.total : 0.0) + p.ts;
    // Hs = Y^H H Y, and the band gradient (1 - Y Y^H) H Y diag(fill) U^H
    ham_.apply(y, hy, m);
    wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, y, npw, sx, hy, npw, sx, c64{0, 0}, gram, m, sg, nks);
    p.hs.resize(ucd.size());
    dev_.download(p.hs.data(), gram, ucd.size() * sizeof(c64));
    if (aug_) wave_gemm(dev_, real, 'N', 'N', npw, m, m, c64{1, 0}, sxv, npw, sx, du, m, sg, c64{0, 0}, sy, npw, sx, nks);
    wave_gemm(dev_, real, 'N', 'N', npw, m, m, c64{-1, 0}, aug_ ? sy : y, npw, sx, gram, m, sg, c64{1, 0}, hy, npw, sx,
              nks);
    // g = R diag(fill) U^H (the exact gradient: the slope, Polak-Ribiere's products), gd = R U^H (the
    // direction's, preconditioned by diag(1 / fill) in Y's basis). With the fillings in the direction the bands
    // about the Fermi level barely moved (fcc Al4 stalled at a band gradient of 2e-5); fillings floored at 0.1
    // instead converged Si2 (PAW) and Au2 (ultrasoft) less far in 200 iterations (1 Dec 2026).
    wave_gemm(dev_, real, 'N', 'C', npw, m, m, c64{1, 0}, hy, npw, sx, du, m, sg, c64{0, 0}, gd, npw, sx, nks);
    const double* fl = dfr;
    parallel_for(dev_, len, [=] __device__(i64 i) { hy[i] = hy[i] * fl[i / npw]; });
    wave_gemm(dev_, real, 'N', 'C', npw, m, m, c64{1, 0}, hy, npw, sx, du, m, sg, c64{0, 0}, g, npw, sx, nks);
    // <Hs - e> per Fermi level
    const int ngr = split_spins ? 2 : 1;
    std::vector<double> num(ngr, 0.0), den(ngr, 0.0);
    for (int ks = 0; ks < nks; ++ks)
      for (int b = 0; b < m; ++b) {
        const std::size_t i = static_cast<std::size_t>(ks) * m + b;
        num[group_of(ks)] += p.od[i] * (p.hs[static_cast<std::size_t>(ks) * sg + b * (m + 1)].real() - p.e[i]);
        den[group_of(ks)] += p.od[i];
      }
    p.mu_avg.assign(ngr, 0.0);
    for (int q = 0; q < ngr; ++q) p.mu_avg[q] = den[q] != 0.0 ? num[q] / den[q] : 0.0;
    return f;
  };
  // eta's step in X's basis: U (Hs - diag e) U^H
  auto eta_direction = [&](const Point& p, std::vector<cd>& out) {
    out.assign(static_cast<std::size_t>(nks) * sg, 0.0);
    std::vector<cd> dl(sg), t1(sg);
    for (int ks = 0; ks < nks; ++ks) {
      const cd* hs = p.hs.data() + static_cast<std::size_t>(ks) * sg;
      for (i64 i = 0; i < sg; ++i) dl[i] = hs[i];
      for (int b = 0; b < m; ++b) dl[b * (m + 1)] -= p.e[static_cast<std::size_t>(ks) * m + b];
      const cd* u = p.u.data() + static_cast<std::size_t>(ks) * sg;
      mat_mul(m, u, 'N', dl.data(), 'N', t1.data());
      mat_mul(m, t1.data(), 'N', u, 'C', out.data() + static_cast<std::size_t>(ks) * sg);
    }
  };
  // dF along eta's step deta (X's basis) at point p
  auto eta_slope = [&](const Point& p, const std::vector<cd>& deta) {
    std::vector<cd> t1(sg), dl(sg);
    double s = 0.0;
    for (int ks = 0; ks < nks; ++ks) {
      const cd* u = p.u.data() + static_cast<std::size_t>(ks) * sg;
      mat_mul(m, u, 'C', deta.data() + static_cast<std::size_t>(ks) * sg, 'N', t1.data());
      mat_mul(m, t1.data(), 'N', u, 'N', dl.data());  // Delta in eta's eigenbasis
      const cd* hs = p.hs.data() + static_cast<std::size_t>(ks) * sg;
      const std::size_t o0 = static_cast<std::size_t>(ks) * m;
      for (int i = 0; i < m; ++i) {
        const double ei = p.e[o0 + i], oi = p.o[o0 + i];
        for (int j = 0; j < m; ++j) {
          if (j == i) continue;
          const double ej = p.e[o0 + j];
          // (o_i - o_j) / (e_i - e_j) Re[Hs_ij Delta_ji] over ordered pairs (o' at degenerate ones)
          const double gap = ei - ej;
          const double q = std::fabs(gap) > 1e-8 ? (oi - p.o[o0 + j]) / gap : 0.5 * (p.od[o0 + i] + p.od[o0 + j]);
          s += q * (hs[i + static_cast<std::size_t>(j) * m] * dl[j + static_cast<std::size_t>(i) * m]).real();
        }
        const double a = hs[i * (m + 1)].real() - ei - p.mu_avg[group_of(ks)];
        s += p.od[o0 + i] * a * dl[i * (m + 1)].real();
      }
    }
    return s;
  };
  // 2 Re sum w_k g <a|c> over all columns
  auto wdot = [&](const c64* a, const c64* c) {
    wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, a, npw, sx, c, npw, sx, c64{0, 0}, gram, m, sg, nks);
    const c64* gm = gram;
    const double* kw = dkw;
    const i64 mm = m;
    return reduce_sum<1>(dev_, nvec, [=] __device__(i64 v, double* acc) {
      const i64 ks = v / mm, b = v % mm;
      acc[0] += kw[v] * gm[ks * mm * mm + b * mm + b].re;
    })[0];
  };
  auto project = [&](c64* out) {  // out - X (S X)^H out: X^H S out = 0
    wave_gemm(dev_, real, 'C', 'N', m, m, npw, c64{1, 0}, aug_ ? sxv : x, npw, sx, out, npw, sx, c64{0, 0}, gram, m, sg,
              nks);
    wave_gemm(dev_, real, 'N', 'N', npw, m, m, c64{-1, 0}, x, npw, sx, gram, m, sg, c64{1, 0}, out, npw, sx, nks);
  };
  auto precondition = [&]() {
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 q) {
      const int ik = static_cast<int>((v / m) % nk);
      const double t = kin[static_cast<i64>(ik) * npw + q];
      const double re = x[v * npw + q].re, im = x[v * npw + q].im;
      return t < 1e29 ? t * (re * re + im * im) : 0.0;
    }, dek);
    const double* ek = dek;
    parallel_for(dev_, len, [=] __device__(i64 i) {
      const i64 v = i / npw;
      const int q = static_cast<int>(i % npw);
      const int ik = static_cast<int>((v / m) % nk);
      const double e0 = ek[v] > 1e-12 ? ek[v] : 1.0;
      const double t = kin[static_cast<i64>(ik) * npw + q];
      const double xk = t / (1.5 * e0);
      const double pp = 27.0 + xk * (18.0 + xk * (12.0 + 8.0 * xk));
      const double pre = t < 1e29 ? pp / (pp + 16.0 * xk * xk * xk * xk) : 0.0;
      kg[i] = gd[i] * pre;
    });
    project(kg);
  };
  auto residuals = [&](const Point& p) {
    // the largest band gradient and the largest |Hs - diag e| element
    reduce_rows(dev_, nvec, npw, [=] __device__(i64 v, i64 q) {
      const double re = g[v * npw + q].re, im = g[v * npw + q].im;
      return re * re + im * im;
    }, dg2);
    std::vector<double> h(nvec);
    dev_.download(h.data(), dg2, nvec * sizeof(double));
    double r = 0.0;
    for (double v : h) r = std::max(r, std::sqrt(v));
    double s = 0.0;
    for (int ks = 0; ks < nks; ++ks)
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
          cd v = p.hs[static_cast<std::size_t>(ks) * sg + i + static_cast<std::size_t>(j) * m];
          if (i == j) v -= p.e[static_cast<std::size_t>(ks) * m + i];
          // (weighted by the bands' fillings: empty bands' subspace errors do not matter)
          const double wf = std::max(std::fabs(p.o[static_cast<std::size_t>(ks) * m + i]),
                                     std::fabs(p.o[static_cast<std::size_t>(ks) * m + j])) / (kweight[ks % nk] * gdeg);
          s = std::max(s, std::abs(v) * std::min(1.0, wf));
        }
    return std::make_pair(r, s);
  };

  const double eig_needed = std::max(opt.eig_tol_floor, std::min(0.1 * std::sqrt(opt.etol), opt.rtol));
  const double g_tol = std::max(opt.eig_tol_floor, 0.01 * opt.rtol);
  const double e_round = 1e-13;
  double e = evaluate(eta, cur);
  auto [rmax, smax] = residuals(cur);
  double gkg_old = 0.0, lambda = 0.5, lambda_eta = 1.0, de = 0.0;
  bool have_d = false;
  int it = 0, done = 0, plain_steps = 0;  // (plain_steps: iterations on the unpreconditioned gradient)
  std::vector<cd> deta, eta_t(eta.size()), deta_raw_old, deta_dir_old;
  double gge_old = 0.0;
  for (it = 1; it <= opt.direct_min_iter; ++it) {
    const double g_kgold = have_d ? wdot(g, kg) : 0.0;
    precondition();
    const double gkg = wdot(g, kg);
    double beta = have_d && gkg_old > 0.0 && it % 20 != 1 ? std::max(0.0, (gkg - g_kgold) / gkg_old) : 0.0;
    auto steepest = [&]() {
      const c64* kk = kg;
      c64* dd = d;
      parallel_for(dev_, len, [=] __device__(i64 i) { dd[i] = kk[i] * -1.0; });
    };
    if (beta > 0.0) {
      project(d);
      const double bb = beta;
      const c64* kk = kg;
      c64* dd = d;
      parallel_for(dev_, len, [=] __device__(i64 i) { dd[i] = dd[i] * bb - kk[i]; });
    } else {
      steepest();
    }
    eta_direction(cur, deta);
    // eta's part conjugated as well (Polak-Ribiere in the metric eta_slope defines: deta = -M grad, so
    // <grad, M grad> = -eta_slope(deta) and <grad, M grad_old> = -eta_slope(deta_old)), with its own beta as
    // it has its own step. On steepest descent alone eta's and the bands' steps alternated (0.06, 0.22, ...)
    // and the Polak-Ribiere beta of the bands with them (10 to 50): spin-polarised PAW Fe2, whose moment
    // moves through eta, was left at a density error of 3.5e-5 after 400 iterations; conjugated, it
    // converges in 171 (1 Dec 2026).
    const double gge = -eta_slope(cur, deta);
    double beta_e = 0.0;
    if (have_d && gge_old > 0.0 && it % 20 != 1 && deta_raw_old.size() == deta.size())
      beta_e = std::max(0.0, (gge + eta_slope(cur, deta_raw_old)) / gge_old);
    deta_raw_old = deta;
    gge_old = gge;
    if (beta_e > 0.0)
      for (std::size_t i = 0; i < deta.size(); ++i) deta[i] += beta_e * deta_dir_old[i];
    double slope = 2.0 * wdot(d, g) + eta_slope(cur, deta);
    if (!(slope < 0.0) && (beta > 0.0 || beta_e > 0.0)) {
      steepest();
      deta = deta_raw_old;
      slope = 2.0 * wdot(d, g) + eta_slope(cur, deta);
      beta = 0.0;
      beta_e = 0.0;
    }
    if (!(slope < 0.0)) {
      // The preconditioner acts on gd = R U^H and the slope is g's (R diag(fill) U^H): in X's basis <K gd, g>
      // need not be positive, and eta's part can rise too. Then the plain gradient, which descends, and eta's
      // step only where it descends. (r2SCAN on PAW Si2 with an unresolved core tau ended here after 35 to 50
      // iterations, with steps of 1.9 and F still falling by 1e-6; 1 Dec 2026.)
      const c64* gg = g;
      c64* dd = d;
      parallel_for(dev_, len, [=] __device__(i64 i) { dd[i] = gg[i] * -1.0; });
      double se = eta_slope(cur, deta);
      if (!(se < 0.0)) {
        std::fill(deta.begin(), deta.end(), cd(0.0, 0.0));
        se = 0.0;
      }
      slope = 2.0 * wdot(d, g) + se;
      beta = 0.0;
      ++plain_steps;
    }
    if (!(slope < 0.0)) break;
    gkg_old = gkg;
    deta_dir_old = deta;
    have_d = true;
    const double e_prev = e;
    const std::vector<cd> eta0 = eta;
    // Two step lengths from one trial point: the bands' and eta's parts of the slope are each known exactly
    // at both points, and each part takes its own secant step. (One step for both zigzagged between 0.65 and
    // 1.7 on fcc Al4: eta's part wants about 1, the bands' less, and the band gradient fell by 1% a step.)
    // xt: this iteration's start; move(lx, le): x = orth(start + lx D), eta = eta0 + le deta
    {
      const c64* xs = x;
      c64* xo = xt;
      parallel_for(dev_, len, [=] __device__(i64 i) { xo[i] = xs[i]; });
    }
    auto move = [&](double lx, double le) {
      const c64* xs = xt;
      const c64* dd = d;
      c64* xo = x;
      parallel_for(dev_, len, [=] __device__(i64 i) { xo[i] = xs[i] + dd[i] * lx; });
      orth();
      for (std::size_t i = 0; i < eta.size(); ++i) eta[i] = eta0[i] + le * deta[i];
    };
    const double sx0 = 2.0 * wdot(d, g), se0 = slope - sx0;
    const double lt = lambda, lte = lambda_eta;
    move(lt, lte);
    const double et = evaluate(eta, trial);
    const double sxt = 2.0 * wdot(d, g), set = eta_slope(trial, deta);
    auto secant = [](double s0, double st, double l) {
      if (!(s0 < 0.0)) return 0.0;  // (no descent along this part)
      const double c = (st - s0) / l;
      return std::min(c > 0.0 ? -s0 / c : 4.0 * l, 4.0 * l);
    };
    double lx = secant(sx0, sxt, lt), le = secant(se0, set, lte);
    e = et;
    Point* now = &trial;
    Point other;
    if (std::fabs(lx - lt) >= 0.1 * lt || std::fabs(le - lte) >= 0.1 * lte) {
      move(lx, le);
      e = evaluate(eta, other);
      now = &other;
      if (e > et + e_round * std::fabs(et)) {
        move(lt, lte);
        e = evaluate(eta, other);
        lx = lt;
        le = lte;
      }
    }
    for (int back = 0; back < 4 && e > e_prev + e_round * std::fabs(e_prev); ++back) {
      lx *= 0.25;
      le *= 0.25;
      move(lx, le);
      e = evaluate(eta, other);
      now = &other;
    }
    if (e > e_prev + e_round * std::fabs(e_prev)) have_d = false;
    cur = *now;
    const double ls = lx;
    if (lx > 0.0) lambda = std::clamp(lx, 1e-3, 20.0);
    if (le > 0.0) lambda_eta = std::clamp(le, 1e-3, 4.0);
    std::tie(rmax, smax) = residuals(cur);
    res.energy_history.push_back(e);
    ++done;
    de = e - e_prev;
    if (opt.verbose)
      std::printf("edmin %3d  F = %.12f  dF = %9.2e  |G| = %8.2e  |Hs - eta| = %8.2e  steps %.3f %.3f (trial %.3f %.3f)"
                  "  beta %.2f %.2f\n", it, e, de, rmax, smax, ls, le, lt, lte, beta, beta_e);
    if (std::fabs(de) < opt.etol * natoms && rmax < g_tol && smax < g_tol) break;
  }
  res.direct_iterations = done;
  res.iterations += res.direct_iterations;

  // the rotated bands Y = X U into the solver, one eigensolve at the final potential, the occupations of its
  // eigenvalues (as an SCF step's)
  dev_.copy(rho_in_, rho_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  if (mgga) dev_.copy(tau_in_, tau_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  {
    dev_.upload(du, cur.u.data(), cur.u.size() * sizeof(c64));
    wave_gemm(dev_, real, 'N', 'N', npw, m, m, c64{1, 0}, x, npw, sx, du, m, sg, c64{0, 0}, y, npw, sx, nks);
  }
  c64* pw = davidson_.psi();
  dev_.copy(pw, y, static_cast<std::size_t>(len) * sizeof(c64));
  if (!davidson_.vectors_changed()) orthonormalize(dev_, pw, nks, m, npw, real);
  EigenOptions dopt;
  dopt.max_iter = 40;
  dopt.tol = eig_needed;
  std::vector<double> eig_weight(static_cast<std::size_t>(nvec), 0.0);
  for (int ks = 0; ks < nks; ++ks)
    for (int b = 0; b < m; ++b)
      eig_weight[static_cast<std::size_t>(ks) * m + b] =
          std::min(1.0, std::fabs(cur.o[static_cast<std::size_t>(ks) * m + b]) / (kweight[ks % nk] * gdeg) + 1e-3);
  dopt.weights = &eig_weight;
  const EigenResult dres = davidson_.solve(dopt);
  const std::vector<double>& eps = davidson_.eigenvalues();
  const Occupations occ = compute_occupations(eps, kweight, nspin, m, nelec_, opt.smearing, opt.width, opt.fixed_moment);
  std::vector<double> wt(static_cast<std::size_t>(nvec));
  for (int ks = 0; ks < nks; ++ks)
    for (int b = 0; b < m; ++b)
      wt[static_cast<std::size_t>(ks) * m + b] = kweight[ks % nk] * occ.occ[static_cast<std::size_t>(ks) * m + b];
  dev_.upload(d_weight_, wt.data(), wt.size() * sizeof(double));
  density_.build(davidson_.psi(), d_weight_, m, rho_out_, tau_out_, -1);
  if (aug_) {
    aug_->becsum(davidson_.psi(), d_weight_, m, bec_);
    aug_->add_density(bec_, rho_out_);
    res.aug_charge = aug_->charge(bec_);
    if (paw_) {
      pb = bec_;
      paw_->symmetrize(pb);
      pe = paw_->evaluate(pb, &pd1);
      paw_->symmetrize(pd1);
      res.e_paw = pe.total;
      res.paw = pe;
    }
    pb_out = pb;
  }
  double e_u = 0.0;
  if (hubbard_) {
    std::vector<double> ns_x = ns;
    hubbard_->occupations(davidson_.psi(), d_weight_, m, ns);
    hubbard_->symmetrize(ns);
    e_u = hubbard_->energy(ns);
    double err = 0.0;
    for (std::size_t i = 0; i < ns.size(); ++i) err = std::max(err, std::fabs(ns[i] - ns_x[i]));
    res.hubbard_err = err;
    res.hubbard_ns = ns;
    res.e_hubbard = e_u;
    hubbard_->set_potential(ns);
  }
  if (symmetrize) {
    symmetrize_field(rho_out_);
    if (mgga) symmetrize_field(tau_out_);
  }
  {
    const double* ri = rho_in_;
    const double* ro = rho_out_;
    const double* ti = tau_in_;
    const double* to = tau_out_;
    const auto sums = reduce_sum<3>(dev_, nspin * n, [=] __device__(i64 i, double* acc) {
      acc[0] += fabs(ro[i] - ri[i]);
      if (mgga) {
        acc[1] += fabs(to[i] - ti[i]);
        acc[2] += to[i];
      }
    });
    res.rho_err = sums[0] * dvol / nelec_;
    res.tau_err = mgga && sums[2] > 0.0 ? sums[1] / sums[2] : 0.0;
  }
  const PotentialEnergies en = potential_.compute(rho_out_, veff_, mgga ? tau_out_ : nullptr, mgga ? vtau_ : nullptr);
  ham_.set_potential(veff_, vtau_);
  dev_.copy(rho_in_, rho_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  if (mgga) dev_.copy(tau_in_, tau_out_, static_cast<std::size_t>(nspin) * n * sizeof(double));
  double e_one = 0.0;
  if (aug_) {
    nonlocal_->set_dmat(d0s);
    e_one = ham_.kinetic_nonlocal_energy(davidson_.psi(), d_weight_, m) + en.local;
    aug_->screened_d(veff_, dmat_);
    if (paw_)
      for (std::size_t i = 0; i < dmat_.size(); ++i) dmat_[i] += pd1[i];
    nonlocal_->set_dmat(dmat_);
  } else {
    e_one = ham_.kinetic_nonlocal_energy(davidson_.psi(), d_weight_, m) + en.local;
  }
  res.e_one = e_one;
  res.e_hartree = en.hartree;
  res.e_xc = en.xc;
  res.e_local = en.local;
  res.e_dipole = en.dipole;
  res.smearing_term = occ.smearing_term;
  res.fermi = occ.fermi;
  res.fermi_spin = occ.fermi_spin;
  res.occupations = occ.occ;
  res.energy = e_one + en.hartree + en.xc + en.dipole + en.environment + res.e_ewald + e_u + occ.smearing_term + (paw_ ? pe.total : 0.0);
  res.top_occupation = 0.0;
  for (int ks = 0; ks < nks; ++ks)
    res.top_occupation = std::max(res.top_occupation, std::fabs(occ.occ[static_cast<std::size_t>(ks) * m + m - 1]) / gdeg);
  res.de = std::fabs(res.energy - e) > std::fabs(de) ? res.energy - e : de;
  res.e_band = occ.band_energy;
  res.eigenvalues = eps;
  res.eig_residual = dres.max_residual;
  if (done > 0) res.energy_history.back() = res.energy;
  res.converged = std::fabs(res.de) < opt.etol * natoms && res.rho_err < opt.rtol &&
                  (!mgga || !opt.mix_tau || res.tau_err < 10.0 * opt.rtol);
  if (nspin == 2) {
    const double* r = rho_out_;
    const auto ms = reduce_sum<2>(dev_, n, [=] __device__(i64 i, double* acc) {
      acc[0] += r[i] - r[n + i];
      acc[1] += fabs(r[i] - r[n + i]);
    });
    res.magnetization = ms[0] * dvol;
    res.abs_magnetization = ms[1] * dvol;
  }
  finalize_slab_outputs(rho_out_, res);
  if (opt.verbose)
    std::printf("edmin done: %s after %d iterations (%d on the plain gradient), F = %.12f, drho = %.2e, final "
                "eigensolve residual %.2e\n",
                res.converged ? "converged" : "not converged", res.direct_iterations, plain_steps, res.energy,
                res.rho_err, dres.max_residual);
}

}  // namespace ldft
