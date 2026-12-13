#include "derived/forces.hpp"

#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "operators/ewald.hpp"

namespace ldft {
namespace {

// target[atom of q] -= 2 sum_k sum_G (k+G) Im[B_q conj(Y_q)]: the forces of a projector set's table B
// (the set's d_table(), or the plain one of dressed Hubbard projectors) contracted with an adjoint y
void add_set_forces(Device& dev, const PwBasis& wb, int nks, const NonlocalProjectors& nl, const c64* table,
                    const c64* y, std::vector<Vec3>& target) {
  const int nk = wb.nk(), npw = wb.npw_pad(), nproj = nl.nproj();
  ArenaScope scope(dev.arena());
  double* d_g = dev.arena().alloc<double>(static_cast<i64>(nproj) * 3);
  const double* kpg = wb.d_kpg();
  reduce_rows_tiled_k<3>(dev, nproj, static_cast<i64>(nks) * npw, [=] __device__(i64 q, i64 col, double* acc) {
    const i64 ks = col / npw;
    const int g = static_cast<int>(col % npw);
    const int ik = static_cast<int>(ks % nk);
    const c64 bq = table[(static_cast<i64>(ik) * nproj + q) * npw + g];
    const c64 yv = y[(ks * nproj + q) * npw + g];
    // Re[ B (-i (k+G)) conj(Y) ] = (k+G) Im[B conj(Y)]
    const double zi = bq.im * yv.re - bq.re * yv.im;
    const i64 kg = (static_cast<i64>(ik) * npw + g) * 3;
    acc[0] += kpg[kg] * zi;
    acc[1] += kpg[kg + 1] * zi;
    acc[2] += kpg[kg + 2] * zi;
  }, d_g);
  std::vector<double> gh(static_cast<std::size_t>(nproj) * 3, 0.0);
  dev.download(gh.data(), d_g, gh.size() * sizeof(double));
  for (int q = 0; q < nproj; ++q)
    for (int c = 0; c < 3; ++c) target[nl.proj_atom()[q]][c] -= 2.0 * gh[3 * q + c];
}

}  // namespace

Forces::Forces(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential,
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

ForceTerms Forces::compute(const c64* psi, const double* weight, int nband, const double* rho, const double* tau,
                           const UltrasoftState* us, DerivativeShare* share) {
  ScopedTimer timer(dev_, "forces");
  const PwBasis& basis = grid_.basis();
  const i64 n = grid_.nfft();
  const int ng = grid_.ng(), nspin = potential_.nspin(), natoms = atoms_.natoms();
  const double vol = basis.lattice().volume();
  ForceTerms out;
  const Vec3 zero{{0.0, 0.0, 0.0}};
  out.local.assign(natoms, zero);
  out.core.assign(natoms, zero);
  out.nonlocal.assign(natoms, zero);
  out.hubbard.assign(natoms, zero);
  out.augmentation.assign(natoms, zero);
  out.dipole.assign(natoms, zero);
  out.total.assign(natoms, zero);

  // ---- Ewald ----
  {
    ScopedTimer t(dev_, "forces: Ewald");
    out.ewald = ions_.ewald(atoms_).forces;
  }

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();

  // ---- local and core terms: one sum over the density sphere per atom ----
  {
    ScopedTimer t(dev_, "forces: local and core");
    c64* rho_g = share ? share->rho_g : ar.alloc<c64>(ng);
    c64* vxc_g = share ? share->vxc_g : ar.alloc<c64>(ng);  // (only needed with a core charge)
    c64* vtau_g = share ? share->vtau_g : ar.alloc<c64>(ng);  // (and with the core's tau of a meta-GGA)
    if (!share || !share->have_fields) {
      density_sphere_fields(dev_, grid_, ions_, potential_, rho, tau, rho_g, vxc_g, vtau_g);
      if (share) share->have_fields = true;
    }
    const bool core = ions_.has_core();
    const double* gv = basis.d_rho_g();
    const double* g2v = basis.d_rho_g2();
    const double* f2d = ions_.coulomb_2d() ? ions_.coulomb_2d()->f2d() : nullptr;
    const double* cart = atoms_.d_cart();
    const i32* spec = atoms_.d_species();
    const SpeciesView* sv = tables_.d_species();
    double* d_f = ar.alloc<double>(static_cast<i64>(natoms) * 6);
    // The species' form factors times the fields, once per G instead of once per atom and G (Si64: 5.5 ms
    // of the forces' 20.5): fv[s][g] = V_s(G) rho(G), fc[s][g] = rho_core,s(G) v_xc(G), complex.
    const int nsp = tables_.nspecies();
    c64* fv = ar.alloc<c64>(static_cast<i64>(nsp) * ng);
    c64* fc = core ? ar.alloc<c64>(static_cast<i64>(nsp) * ng) : nullptr;
    parallel_for(dev_, static_cast<i64>(nsp) * ng, [=] __device__(i64 i) {
      const int s = static_cast<int>(i / ng);
      const i64 g = i % ng;
      const double g2 = g2v[g];
      const SpeciesView& sp = sv[s];
      if (g2 < 1e-14) {
        fv[i] = c64{0.0, 0.0};
        if (fc) fc[i] = c64{0.0, 0.0};
        return;
      }
      const double q = sqrt(g2);
      // Under 2D Coulomb truncation (Sohier et al., PRB 96, 075448, 2017; QE cutoff_force_lc):
      // multiply the long-range Gaussian-screened Coulomb tail by f_2D(G).
      const double lr = sp.zval * exp(-0.25 * g2) / g2 * (f2d ? f2d[g] : 1.0);
      const double vl = 4.0 * 3.14159265358979323846 * (table_eval(sp.vloc_sr, q) - lr);
      fv[i] = c64{vl * rho_g[g].re, vl * rho_g[g].im};
      if (fc) {
        const double vc = sp.nlcc ? 4.0 * 3.14159265358979323846 * table_eval(sp.rho_core, q) : 0.0;
        // the core's tau moves with the atom as its charge does: int v_tau d tau_c / dR
        const double vt = sp.nlcc ? 4.0 * 3.14159265358979323846 * table_eval(sp.tau_core, q) : 0.0;
        fc[i] = c64{vc * vxc_g[g].re + vt * vtau_g[g].re, vc * vxc_g[g].im + vt * vtau_g[g].im};
      }
    });
    reduce_rows_tiled_k<6>(dev_, natoms, ng, [=] __device__(i64 a, i64 g, double* acc) {
      const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
      const double ph = -(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      const i64 sg = static_cast<i64>(spec[a]) * ng + g;
      // Im[conj(f) exp(i ph)] = f.re * sn - f.im * cs
      const double il = fv[sg].re * sn - fv[sg].im * cs;
      acc[0] -= il * gx;
      acc[1] -= il * gy;
      acc[2] -= il * gz;
      if (fc) {
        const double ic = fc[sg].re * sn - fc[sg].im * cs;
        acc[3] -= ic * gx;
        acc[4] -= ic * gy;
        acc[5] -= ic * gz;
      }
    }, d_f);
    std::vector<double> h(static_cast<std::size_t>(natoms) * 6);
    dev_.download(h.data(), d_f, h.size() * sizeof(double));
    for (int a = 0; a < natoms; ++a)
      for (int c = 0; c < 3; ++c) {
        out.local[a][c] = h[6 * a + c];
        out.core[a][c] = h[6 * a + 3 + c];
      }
  }

  // ---- non-local term, and the Hubbard term of DFT+U (the same formula over another projector set) ----
  const NonlocalProjectors* sets[2] = {&ham_.nonlocal(), ham_.hubbard()};
  std::vector<Vec3>* targets[2] = {&out.nonlocal, &out.hubbard};
  for (int iset = 0; iset < 2; ++iset) {
    if (!sets[iset] || sets[iset]->nproj() == 0) continue;
    const NonlocalProjectors& nl = *sets[iset];
    const int nproj = nl.nproj();
    ArenaScope set_scope(dev_.arena());
    // the wavefunctions' own basis (the half sphere for real wavefunctions)
    const PwBasis& wb = ham_.basis();
    const int npw = wb.npw_pad(), nks = ham_.nks();
    const i64 st = static_cast<i64>(nproj) * npw;
    // Y = sum_n w f psi_n conj((D P)_n); with an overlap operator (D - eps_n q) P, which the stress does
    // not share
    const bool overlap = us && iset == 0 && nl.has_overlap();
    // Hubbard projectors S phi (ultrasoft, PAW): phi and the pseudopotential's B move, each with its adjoint.
    // Orthogonalised ones S Phi X E: all atomic wavefunctions Phi and B, with the adjoints of OrthoAtomic.
    const OrthoAtomic* ortho = iset == 1 ? ham_.hubbard_ortho() : nullptr;
    const NonlocalProjectors* dress = iset == 1 ? (ortho ? ortho->overlap_set() : nl.overlap_set()) : nullptr;
    const NonlocalProjectors& yset = ortho ? ortho->atomic() : nl;  // the set whose table y belongs to
    const bool shared = share && share->y[iset] && !overlap;
    c64* y = shared ? share->y[iset] : ar.alloc<c64>(static_cast<i64>(nks) * yset.nproj() * npw);
    c64* yb = nullptr;
    if (dress)
      yb = shared ? share->y_hub_beta : ar.alloc<c64>(static_cast<i64>(nks) * dress->nproj() * npw);
    if (!shared || !share->have_y[iset]) {
      ScopedTimer t(dev_, "forces: projector adjoints");
      if (ortho) {
        ArenaScope yt_scope(dev_.arena());
        c64* yt = ar.alloc<c64>(static_cast<i64>(nks) * st);
        projector_adjoint(dev_, ham_, nl, psi, weight, nband, nspin, nullptr, yt);
        ortho->adjoints(yt, nspin, y, yb);
      } else if (dress) {
        hubbard_overlap_adjoints(dev_, ham_, nl, psi, weight, nband, nspin, y, yb);
      } else {
        projector_adjoint(dev_, ham_, nl, psi, weight, nband, nspin, overlap ? us->d_eps : nullptr, y,
                          single_adjoints_ && iset == 0 && !us);
      }
      if (shared) share->have_y[iset] = true;
    }
    ScopedTimer t(dev_, "forces: projector sums");
    add_set_forces(dev_, wb, nks, yset, ortho ? yset.d_table() : nl.d_plain_table(), y, *targets[iset]);
    if (dress) add_set_forces(dev_, wb, nks, *dress, dress->d_table(), yb, *targets[iset]);
  }

  if (us && !waves_only_) us->aug->add_forces(us->veff, *us->bec, out.augmentation);
  if (!waves_only_ && dipole_ != nullptr) {
    ScopedTimer t(dev_, "forces: dipole");
    ArenaScope dip_scope(dev_.arena());
    const double* rtot = rho;
    if (nspin == 2) {
      double* rtot_buf = ar.alloc<double>(n);
      parallel_for(dev_, n, [=] __device__(i64 r) { rtot_buf[r] = rho[r] + rho[n + r]; });
      rtot = rtot_buf;
    }
    const DipoleState ds = dipole_->evaluate(rtot);
    out.dipole = dipole_->forces(atoms_, tables_, ds);
  }
  if (waves_only_)
    for (auto* f : {&out.ewald, &out.local, &out.core, &out.dipole}) f->assign(natoms, zero);
  for (int a = 0; a < natoms; ++a)
    for (int c = 0; c < 3; ++c)
      out.total[a][c] = out.ewald[a][c] + out.local[a][c] + out.core[a][c] + out.nonlocal[a][c] + out.hubbard[a][c] +
                        out.augmentation[a][c] + out.dipole[a][c];
  (void)vol;
  return out;
}

}  // namespace ldft
