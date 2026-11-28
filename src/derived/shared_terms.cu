#include "derived/shared_terms.hpp"

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft {

DerivativeShare DerivativeShare::allocate(Device& dev, const RhoGrid& grid, const Hamiltonian& ham) {
  DerivativeShare s;
  Arena& ar = dev.arena();
  s.rho_g = ar.alloc<c64>(grid.ng());
  s.vxc_g = ar.alloc<c64>(grid.ng());
  const NonlocalProjectors* sets[2] = {&ham.nonlocal(), ham.hubbard()};
  for (int iset = 0; iset < 2; ++iset)
    if (sets[iset] && sets[iset]->nproj() > 0)
      s.y[iset] = ar.alloc<c64>(static_cast<i64>(ham.nks()) * sets[iset]->nproj() * ham.basis().npw_pad());
  return s;
}

void density_sphere_fields(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential,
                           const double* rho, const double* tau, c64* rho_g, c64* vxc_g) {
  const i64 n = grid.nfft();
  const int nspin = potential.nspin();
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  double* rtot = ar.alloc<double>(n);
  parallel_for(dev, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? rho[r] : rho[r] + rho[n + r]; });
  grid.r_to_g(rtot, rho_g);
  if (ions.has_core()) {
    double* vxc = ar.alloc<double>(nspin * n);
    potential.xc().evaluate(rho, ions.rho_core_r(), vxc, tau);
    parallel_for(dev, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? vxc[r] : 0.5 * (vxc[r] + vxc[n + r]); });
    grid.r_to_g(rtot, vxc_g);
  } else {
    dev.zero(vxc_g, static_cast<std::size_t>(grid.ng()) * sizeof(c64));
  }
}

void projector_adjoint(Device& dev, const Hamiltonian& ham, const NonlocalProjectors& nl, const c64* psi,
                       const double* weight, int nband, int nspin, const double* d_eps, c64* y) {
  const PwBasis& wb = ham.basis();
  const bool real = wb.gamma_half();
  const int nk = wb.nk(), npw = wb.npw_pad(), nks = ham.nks(), nproj = nl.nproj();
  const i64 nvec = static_cast<i64>(nks) * nband;
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  const i64 st = static_cast<i64>(nproj) * npw;
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  c64* p = ar.alloc<c64>(nvec * nproj);
  c64* dp = ar.alloc<c64>(nvec * nproj);
  c64* dpt = ar.alloc<c64>(nvec * nproj);
  for (int s = 0; s < nspin; ++s)
    wave_gemm(dev, real, 'C', 'N', nproj, nband, npw, c64{1.0, 0.0}, nl.d_table(), npw, nl.table_stride(),
              psi + s * nk * sx, npw, sx, c64{0.0, 0.0}, p + s * nk * sp, nproj, sp, nk);
  nl.apply_d(p, dp, nvec, nband);
  if (d_eps) {
    // (D - eps_n q) P: the term of the overlap operator moving with the atoms
    c64* qp = ar.alloc<c64>(nvec * nproj);
    nl.apply_q(p, qp, nvec, nband);
    parallel_for(dev, nvec * nproj, [=] __device__(i64 i) { dp[i] = dp[i] - qp[i] * d_eps[i / nproj]; });
  }
  // dpt[ks] (nband x nproj, column-major): element (b, q) = w f conj((D P)[ks, b][q])
  parallel_for(dev, nvec * nproj, [=] __device__(i64 i) {
    const i64 ks = i / sp;
    const int q = static_cast<int>((i % sp) / nband), bnd = static_cast<int>((i % sp) % nband);
    const i64 w = ks * nband + bnd;
    const c64 v = dp[w * nproj + q];
    dpt[i] = c64{weight[w] * v.re, -weight[w] * v.im};
  });
  // Y[ks] (npw x nproj) = psi[ks] dpt[ks]
  for (int s = 0; s < nspin; ++s)
    wave_gemm(dev, real, 'N', 'N', npw, nproj, nband, c64{1.0, 0.0}, psi + s * nk * sx, npw, sx, dpt + s * nk * sp,
              nband, sp, c64{0.0, 0.0}, y + s * nk * st, npw, st, nk);
}

}  // namespace ldft
