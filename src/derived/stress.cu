#include "derived/stress.hpp"

#include <cmath>
#include <vector>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "operators/ewald.hpp"

namespace ldft {
namespace {

// components (xx, yy, zz, yz, xz, xy)
const int kA[6] = {0, 1, 2, 1, 0, 0};
const int kB[6] = {0, 1, 2, 2, 2, 1};

Mat3 from6(const double* v, double scale) {
  Mat3 m{};
  for (int c = 0; c < 6; ++c) m.m[kA[c]][kB[c]] = m.m[kB[c]][kA[c]] = v[c] * scale;
  return m;
}

}  // namespace

Stress::Stress(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential,
               const Hamiltonian& ham, const AtomList& atoms, const SpeciesTables& tables,
               const DipoleCorrection* dipole)
    : dev_(dev),
      grid_(grid),
      ions_(ions),
      potential_(potential),
      ham_(ham),
      atoms_(atoms),
      tables_(tables),
      dipole_(dipole ? dipole : potential.dipole()) {}

StressTerms Stress::compute(const c64* psi, const double* weight, int nband, const double* rho, const double* tau,
                            DerivativeShare* share, const UltrasoftState* us) {
  ScopedTimer timer(dev_, "stress");
  const PwBasis& basis = grid_.basis();
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nspin = potential_.nspin(), natoms = atoms_.natoms();
  // the wavefunctions' own basis: the half sphere for real wavefunctions, whose scaled coefficients give
  // the full-sphere sums of the kinetic and projector terms directly
  const PwBasis& wb = ham_.basis();
  const bool real = wb.gamma_half();
  const int nk = wb.nk(), npw = wb.npw_pad(), nks = ham_.nks();
  const i64 nvec = static_cast<i64>(nks) * nband;
  const double vol = basis.lattice().volume();
  StressTerms out;
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();

  // ---- Ewald ----
  out.ewald = ions_.ewald(atoms_).stress;

  // ---- kinetic ----
  {
    const double* kpg = wb.d_kpg();
    const auto s = reduce_sum<6>(dev_, nvec * npw, [=] __device__(i64 i, double* acc) {
      const int g = static_cast<int>(i % npw);
      const i64 w = i / npw;
      const int ik = static_cast<int>((w / nband) % nk);
      const double* q = kpg + (static_cast<i64>(ik) * npw + g) * 3;
      const double c2 = weight[w] * norm2(psi[i]);
      acc[0] += c2 * q[0] * q[0];
      acc[1] += c2 * q[1] * q[1];
      acc[2] += c2 * q[2] * q[2];
      acc[3] += c2 * q[1] * q[2];
      acc[4] += c2 * q[0] * q[2];
      acc[5] += c2 * q[0] * q[1];
    });
    out.kinetic = from6(s.data(), 1.0 / vol);
  }

  // ---- Hartree, local and core terms on the density sphere ----
  c64* rho_g = share ? share->rho_g : ar.alloc<c64>(ng);
  c64* vxc_g = share ? share->vxc_g : ar.alloc<c64>(ng);
  c64* vtau_g = share ? share->vtau_g : ar.alloc<c64>(ng);
  if (!share || !share->have_fields) {
    density_sphere_fields(dev_, grid_, ions_, potential_, rho, tau, rho_g, vxc_g, vtau_g);
    if (share) share->have_fields = true;
  }
  const bool core = ions_.has_core();
  {
    const double* gv = basis.d_rho_g();
    const double* g2v = basis.d_rho_g2();
    const double* f2d = ions_.coulomb_2d() ? ions_.coulomb_2d()->f2d() : nullptr;
    const double* f2d_beta = ions_.coulomb_2d() ? ions_.coulomb_2d()->f2d_beta() : nullptr;
    const double* cart = atoms_.d_cart();
    const i32* spec = atoms_.d_species();
    const SpeciesView* sv = tables_.d_species();
    const int nsp = tables_.nspecies();
    const c64* vloc = ions_.vloc_g();
    // acc: 0..5 Hartree anisotropic, 6..11 local anisotropic, 12 E_H / (Omega/2), 13 E_loc / Omega ... core 14, 15 unused
    // (the core term is reduced separately below to stay within 16 accumulators)
    // Under 2D Coulomb truncation (Sohier, Calandra & Mauri, PRB 96, 075448, 2017, Eq. 61; QE Coul_cut_2D.f90):
    // in-plane components c in {0 (xx), 1 (yy), 5 (xy)} carry chi_ab = 1 (- f2d_beta[g]), while out-of-plane
    // components c in {2 (zz), 3 (yz), 4 (xz)} carry chi_ab = 0 (fixed l_z).
    const auto s = reduce_sum<14>(dev_, ng, [=] __device__(i64 g, double* acc) {
      const double g2 = g2v[g];
      acc[13] += rho_g[g].re * vloc[g].re + rho_g[g].im * vloc[g].im;
      if (g2 < 1e-14) return;
      const double q = sqrt(g2);
      const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
      const double gg[6] = {gx * gx, gy * gy, gz * gz, gy * gz, gx * gz, gx * gy};
      const double r2 = norm2(rho_g[g]);
      const double fourpi = 4.0 * 3.14159265358979323846;
      const double f = f2d ? f2d[g] : 1.0;
      const double fb = f2d_beta ? f2d_beta[g] : 0.0;
      acc[12] += fourpi * r2 / g2 * f;
      const double h_out = -fourpi * r2 / (g2 * g2) * f;
      const double h_in = -fourpi * r2 / (g2 * g2) * (f - fb);
      // structure factors per species
      double sre[kMaxSpecies], sim[kMaxSpecies];
      for (int t = 0; t < nsp; ++t) sre[t] = sim[t] = 0.0;
      for (int a = 0; a < natoms; ++a) {
        double sn, cs;
        sincos(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2], &sn, &cs);
        sre[spec[a]] += cs;
        sim[spec[a]] -= sn;
      }
      double loc_out = 0.0;
      double loc_in = 0.0;
      const double exp_g = exp(-0.25 * g2);
      const double c_out = 2.0 * exp_g / (g2 * g2) * (1.0 + 0.25 * g2) * f;
      const double c_in = 2.0 * exp_g / (g2 * g2) * ((1.0 + 0.25 * g2) * f - fb);
      for (int t = 0; t < nsp; ++t) {
        double dv;
        table_eval(sv[t].vloc_sr, q, &dv);
        const double rs = rho_g[g].re * sre[t] + rho_g[g].im * sim[t];
        const double sr = fourpi * (dv / q);
        loc_out += (sr + fourpi * sv[t].zval * c_out) * rs;
        loc_in += (sr + fourpi * sv[t].zval * c_in) * rs;
      }
      for (int c = 0; c < 6; ++c) {
        const bool in_plane = (c == 0 || c == 1 || c == 5);
        acc[c] += (in_plane ? h_in : h_out) * gg[c];
        acc[6 + c] += (in_plane ? loc_in : loc_out) * gg[c];
      }
    });
    const double e_h = 0.5 * vol * s[12];
    const double e_loc = vol * s[13];
    double hart[6], loc[6];
    for (int c = 0; c < 6; ++c) {
      hart[c] = s[c] + (kA[c] == kB[c] ? e_h / vol : 0.0);
      loc[c] = s[6 + c] / vol + (kA[c] == kB[c] ? e_loc / vol : 0.0);
    }
    out.hartree = from6(hart, 1.0);
    out.local = from6(loc, 1.0);

    if (core) {
      const auto sc = reduce_sum<6>(dev_, ng, [=] __device__(i64 g, double* acc) {
        const double g2 = g2v[g];
        if (g2 < 1e-14) return;
        const double q = sqrt(g2);
        const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
        const double gg[6] = {gx * gx, gy * gy, gz * gz, gy * gz, gx * gz, gx * gy};
        double sre[kMaxSpecies], sim[kMaxSpecies];
        for (int t = 0; t < nsp; ++t) sre[t] = sim[t] = 0.0;
        for (int a = 0; a < natoms; ++a) {
          double sn, cs;
          sincos(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2], &sn, &cs);
          sre[spec[a]] += cs;
          sim[spec[a]] -= sn;
        }
        double val = 0.0;
        for (int t = 0; t < nsp; ++t) {
          if (!sv[t].nlcc) continue;
          double dc;
          table_eval(sv[t].rho_core, q, &dc);
          val += 4.0 * 3.14159265358979323846 * dc * (vxc_g[g].re * sre[t] + vxc_g[g].im * sim[t]);
          // (the core's tau of a meta-GGA; vtau_g is zero without it)
          table_eval(sv[t].tau_core, q, &dc);
          val += 4.0 * 3.14159265358979323846 * dc * (vtau_g[g].re * sre[t] + vtau_g[g].im * sim[t]);
        }
        val /= q;
        for (int c = 0; c < 6; ++c) acc[c] += val * gg[c];
      });
      out.core = from6(sc.data(), 1.0 / vol);
    }
  }

  // ---- exchange-correlation ----
  {
    double d6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (!waves_only_)
      potential_.xc().strain_derivative(rho, core ? ions_.rho_core_r() : nullptr, d6, tau, ions_.tau_core_r());
    if (ham_.has_tau()) {
      // the kinetic energy density under strain: d tau / d eps_ab = -delta_ab tau - T_ab
      double t6[6];
      ham_.tau_strain(psi, weight, nband, t6);
      for (int c = 0; c < 6; ++c) d6[c] -= t6[c];
    }
    out.xc = from6(d6, -1.0 / vol);
  }

  // ---- non-local, and the Hubbard term of DFT+U (the same formula over another projector set) ----
  const NonlocalProjectors* sets[2] = {&ham_.nonlocal(), ham_.hubbard()};
  Mat3* targets[2] = {&out.nonlocal, &out.hubbard};
  for (int iset = 0; iset < 2; ++iset) {
    if (!sets[iset] || sets[iset]->nproj() == 0) continue;
    const NonlocalProjectors& nl = *sets[iset];
    const int nproj = nl.nproj();
    ArenaScope set_scope(dev_.arena());
    // Y = sum_n w f psi_n conj((D P)_n), as in the forces: 2 sum w f Re[conj(dP) (D P)] = 2 Re sum_G dB conj(Y)
    const i64 st = static_cast<i64>(nproj) * npw;
    // (with an overlap operator: (D - eps_n q) P, as in the forces, and not shared)
    const bool overlap = us && iset == 0 && nl.has_overlap();
    // Hubbard projectors S phi (ultrasoft, PAW): phi and the pseudopotential's B, each with its adjoint (the
    // radial functions of contract_strain are phi's, not S phi's)
    // (orthogonalised projectors: all atomic wavefunctions Phi and B, with the adjoints of OrthoAtomic)
    const OrthoAtomic* ortho = iset == 1 ? ham_.hubbard_ortho() : nullptr;
    const NonlocalProjectors* dress = iset == 1 ? (ortho ? ortho->overlap_set() : nl.overlap_set()) : nullptr;
    const NonlocalProjectors& yset = ortho ? ortho->atomic() : nl;
    const bool shared = share && share->y[iset] && !overlap;
    c64* y = shared ? share->y[iset] : ar.alloc<c64>(static_cast<i64>(nks) * yset.nproj() * npw);
    c64* yb = nullptr;
    if (dress)
      yb = shared ? share->y_hub_beta : ar.alloc<c64>(static_cast<i64>(nks) * dress->nproj() * npw);
    if (!shared || !share->have_y[iset]) {
      if (ortho) {
        ArenaScope yt_scope(dev_.arena());
        c64* yt = ar.alloc<c64>(static_cast<i64>(nks) * st);
        projector_adjoint(dev_, ham_, nl, psi, weight, nband, nspin, nullptr, yt);
        ortho->adjoints(yt, nspin, y, yb);
      } else if (dress) {
        hubbard_overlap_adjoints(dev_, ham_, nl, psi, weight, nband, nspin, y, yb);
      } else {
        projector_adjoint(dev_, ham_, nl, psi, weight, nband, nspin, overlap ? us->d_eps : nullptr, y);
      }
      if (shared) share->have_y[iset] = true;
    }
    double v6[6];
    yset.contract_strain(atoms_, y, nspin, v6);
    if (dress) {
      double b6[6];
      dress->contract_strain(atoms_, yb, nspin, b6);
      for (int c = 0; c < 6; ++c) v6[c] += b6[c];
    }
    *targets[iset] = from6(v6, -1.0 / vol);
  }

  if (us && !waves_only_) us->aug->add_stress(us->veff, *us->bec, out.augmentation);
  if (!waves_only_ && dipole_ != nullptr) {
    ArenaScope dip_scope(dev_.arena());
    const double* rtot = rho;
    if (nspin == 2) {
      double* rtot_buf = ar.alloc<double>(n);
      parallel_for(dev_, n, [=] __device__(i64 r) { rtot_buf[r] = rho[r] + rho[n + r]; });
      rtot = rtot_buf;
    }
    const DipoleState ds = dipole_->evaluate(rtot);
    out.dipole = dipole_->stress(ds);
  }
  if (waves_only_) out.hartree = out.local = out.core = out.ewald = out.dipole = Mat3{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      out.total.m[i][j] = out.kinetic.m[i][j] + out.hartree.m[i][j] + out.local.m[i][j] + out.xc.m[i][j] +
                          out.core.m[i][j] + out.nonlocal.m[i][j] + out.hubbard.m[i][j] +
                          out.augmentation.m[i][j] + out.ewald.m[i][j] + out.dipole.m[i][j];
  return out;
}

}  // namespace ldft
