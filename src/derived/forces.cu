#include "derived/forces.hpp"

#include <cmath>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#include "operators/ewald.hpp"

namespace ldft {

Forces::Forces(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential,
               const Hamiltonian& ham, const AtomList& atoms, const SpeciesTables& tables)
    : dev_(dev), grid_(grid), ions_(ions), potential_(potential), ham_(ham), atoms_(atoms), tables_(tables) {}

ForceTerms Forces::compute(const c64* psi, const double* weight, int nband, const double* rho, const double* tau,
                           const UltrasoftForce* us) {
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
  out.total.assign(natoms, zero);

  // ---- Ewald ----
  std::vector<double> z(natoms);
  for (int a = 0; a < natoms; ++a) z[a] = tables_.zval(atoms_.species()[a]);
  out.ewald = Ewald::compute(basis.lattice(), atoms_.cart(), z).forces;

  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();

  // ---- local and core terms: one sum over the density sphere per atom ----
  {
    double* rtot = ar.alloc<double>(n);
    parallel_for(dev_, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? rho[r] : rho[r] + rho[n + r]; });
    c64* rho_g = ar.alloc<c64>(ng);
    grid_.r_to_g(rtot, rho_g);
    // spin-averaged v_xc on the sphere (only needed with a core charge)
    c64* vxc_g = ar.alloc_zero<c64>(ng);
    const bool core = ions_.has_core();
    if (core) {
      double* vxc = ar.alloc<double>(nspin * n);
      potential_.xc().evaluate(rho, ions_.rho_core_r(), vxc, tau);
      parallel_for(dev_, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? vxc[r] : 0.5 * (vxc[r] + vxc[n + r]); });
      grid_.r_to_g(rtot, vxc_g);
    }
    const double* gv = basis.d_rho_g();
    const double* g2v = basis.d_rho_g2();
    const double* cart = atoms_.d_cart();
    const i32* spec = atoms_.d_species();
    const SpeciesView* sv = tables_.d_species();
    double* d_f = ar.alloc<double>(static_cast<i64>(natoms) * 6);
    reduce_rows_k<6>(dev_, natoms, ng, [=] __device__(i64 a, i64 g, double* acc) {
      const double g2 = g2v[g];
      if (g2 < 1e-14) return;
      const double q = sqrt(g2);
      const double gx = gv[3 * g], gy = gv[3 * g + 1], gz = gv[3 * g + 2];
      const double ph = -(gx * cart[3 * a] + gy * cart[3 * a + 1] + gz * cart[3 * a + 2]);
      double sn, cs;
      sincos(ph, &sn, &cs);
      const SpeciesView& sp = sv[spec[a]];
      // Im[conj(f) exp(i ph)] = f.re * sn - f.im * cs
      const double vl = 4.0 * 3.14159265358979323846 * (table_eval(sp.vloc_sr, q) - sp.zval * exp(-0.25 * g2) / g2);
      const double il = vl * (rho_g[g].re * sn - rho_g[g].im * cs);
      acc[0] -= il * gx;
      acc[1] -= il * gy;
      acc[2] -= il * gz;
      if (core && sp.nlcc) {
        const double vc = 4.0 * 3.14159265358979323846 * table_eval(sp.rho_core, q);
        const double ic = vc * (vxc_g[g].re * sn - vxc_g[g].im * cs);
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
    const bool real = wb.gamma_half();
    const int nk = wb.nk(), npw = wb.npw_pad(), nks = ham_.nks();
    const i64 nvec = static_cast<i64>(nks) * nband;
    const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
    const i64 st = static_cast<i64>(nproj) * npw;
    c64* p = ar.alloc<c64>(nvec * nproj);
    c64* dp = ar.alloc<c64>(nvec * nproj);
    c64* dpt = ar.alloc<c64>(nvec * nproj);
    c64* y = ar.alloc<c64>(static_cast<i64>(nks) * st);
    double* d_g = ar.alloc<double>(static_cast<i64>(nproj) * 3);
    for (int s = 0; s < nspin; ++s)
      wave_gemm(dev_, real, 'C', 'N', nproj, nband, npw, c64{1.0, 0.0}, nl.d_table(), npw, nl.table_stride(),
                psi + s * nk * sx, npw, sx, c64{0.0, 0.0}, p + s * nk * sp, nproj, sp, nk);
    nl.apply_d(p, dp, nvec, nband);
    if (us && iset == 0 && nl.has_overlap()) {
      // (D - eps_n q) P: the term of the overlap operator moving with the atoms
      c64* qp = ar.alloc<c64>(nvec * nproj);
      nl.apply_q(p, qp, nvec, nband);
      const double* eps = us->d_eps;
      parallel_for(dev_, nvec * nproj, [=] __device__(i64 i) { dp[i] = dp[i] - qp[i] * eps[i / nproj]; });
    }
    // dpt[ks] (nband x nproj, column-major): element (b, q) = w f conj((D P)[ks, b][q])
    parallel_for(dev_, nvec * nproj, [=] __device__(i64 i) {
      const i64 ks = i / sp;
      const int q = static_cast<int>((i % sp) / nband), bnd = static_cast<int>((i % sp) % nband);
      const i64 w = ks * nband + bnd;
      const c64 v = dp[w * nproj + q];
      dpt[i] = c64{weight[w] * v.re, -weight[w] * v.im};
    });
    // Y[ks] (npw x nproj) = psi[ks] dpt[ks]
    for (int s = 0; s < nspin; ++s)
      wave_gemm(dev_, real, 'N', 'N', npw, nproj, nband, c64{1.0, 0.0}, psi + s * nk * sx, npw, sx,
                dpt + s * nk * sp, nband, sp, c64{0.0, 0.0}, y + s * nk * st, npw, st, nk);
    const c64* table = nl.d_table();
    const double* kpg = wb.d_kpg();
    reduce_rows_k<3>(dev_, nproj, static_cast<i64>(nks) * npw, [=] __device__(i64 q, i64 col, double* acc) {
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
    dev_.download(gh.data(), d_g, gh.size() * sizeof(double));
    for (int q = 0; q < nproj; ++q)
      for (int c = 0; c < 3; ++c) (*targets[iset])[nl.proj_atom()[q]][c] -= 2.0 * gh[3 * q + c];
  }

  if (us) us->aug->add_forces(us->veff, *us->bec, out.augmentation);
  for (int a = 0; a < natoms; ++a)
    for (int c = 0; c < 3; ++c)
      out.total[a][c] = out.ewald[a][c] + out.local[a][c] + out.core[a][c] + out.nonlocal[a][c] + out.hubbard[a][c] +
                        out.augmentation[a][c];
  (void)vol;
  return out;
}

}  // namespace ldft
