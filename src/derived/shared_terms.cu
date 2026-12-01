#include "derived/shared_terms.hpp"

#include <vector>

#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft {

DerivativeShare DerivativeShare::allocate(Device& dev, const RhoGrid& grid, const Hamiltonian& ham) {
  DerivativeShare s;
  Arena& ar = dev.arena();
  s.rho_g = ar.alloc<c64>(grid.ng());
  s.vxc_g = ar.alloc<c64>(grid.ng());
  s.vtau_g = ar.alloc<c64>(grid.ng());
  const NonlocalProjectors* sets[2] = {&ham.nonlocal(), ham.hubbard()};
  // (orthogonalised Hubbard projectors: the adjoints belong to all atomic wavefunctions and to B)
  const OrthoAtomic* ortho = ham.hubbard_ortho();
  if (sets[1] && ortho) sets[1] = &ortho->atomic();
  for (int iset = 0; iset < 2; ++iset)
    if (sets[iset] && sets[iset]->nproj() > 0)
      s.y[iset] = ar.alloc<c64>(static_cast<i64>(ham.nks()) * sets[iset]->nproj() * ham.basis().npw_pad());
  const NonlocalProjectors* dress = !s.y[1] ? nullptr : ortho ? ortho->overlap_set() : sets[1]->overlap_set();
  if (dress) s.y_hub_beta = ar.alloc<c64>(static_cast<i64>(ham.nks()) * dress->nproj() * ham.basis().npw_pad());
  return s;
}

void density_sphere_fields(Device& dev, RhoGrid& grid, const IonicFields& ions, EffectivePotential& potential,
                           const double* rho, const double* tau, c64* rho_g, c64* vxc_g, c64* vtau_g) {
  const i64 n = grid.nfft();
  const int nspin = potential.nspin();
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  double* rtot = ar.alloc<double>(n);
  parallel_for(dev, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? rho[r] : rho[r] + rho[n + r]; });
  grid.r_to_g(rtot, rho_g);
  if (ions.has_core()) {
    double* vxc = ar.alloc<double>(nspin * n);
    const bool ctau = tau && ions.tau_core_r() && potential.xc().needs_tau();
    double* vtau = ctau ? ar.alloc<double>(nspin * n) : nullptr;
    potential.xc().evaluate(rho, ions.rho_core_r(), vxc, tau, vtau, ions.tau_core_r());
    parallel_for(dev, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? vxc[r] : 0.5 * (vxc[r] + vxc[n + r]); });
    grid.r_to_g(rtot, vxc_g);
    if (ctau) {
      parallel_for(dev, n, [=] __device__(i64 r) { rtot[r] = nspin == 1 ? vtau[r] : 0.5 * (vtau[r] + vtau[n + r]); });
      grid.r_to_g(rtot, vtau_g);
    } else {
      dev.zero(vtau_g, static_cast<std::size_t>(grid.ng()) * sizeof(c64));
    }
  } else {
    dev.zero(vxc_g, static_cast<std::size_t>(grid.ng()) * sizeof(c64));
    dev.zero(vtau_g, static_cast<std::size_t>(grid.ng()) * sizeof(c64));
  }
}

namespace {

// the leading bands that carry weight (of any k-point and spin): the empty bands of an insulator have
// none, and the products below need not run over them (Si64: 128 of 153 bands)
int weighted_bands(Device& dev, const double* weight, i64 nks, int nband) {
  std::vector<double> w(static_cast<std::size_t>(nks) * nband);
  dev.download(w.data(), weight, w.size() * sizeof(double));
  int m = 0;
  for (i64 ks = 0; ks < nks; ++ks)
    for (int b = nband - 1; b >= m; --b)
      if (w[ks * nband + b] != 0.0) {
        m = b + 1;
        break;
      }
  return m;
}

}  // namespace

void projector_adjoint(Device& dev, const Hamiltonian& ham, const NonlocalProjectors& nl, const c64* psi,
                       const double* weight, int nband, int nspin, const double* d_eps, c64* y, bool single) {
  const PwBasis& wb = ham.basis();
  const bool real = wb.gamma_half();
  const int nk = wb.nk(), npw = wb.npw_pad(), nks = ham.nks(), nproj = nl.nproj();
  const i64 nvec = static_cast<i64>(nks) * nband;
  const i64 sx = static_cast<i64>(nband) * npw, sp = static_cast<i64>(nband) * nproj;
  const i64 st = static_cast<i64>(nproj) * npw;
  const int nuse = weighted_bands(dev, weight, nks, nband);
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  if (single && !d_eps && nl.table<float>()) {
    // both products in single precision (the coupling D P in double): Si64 on an RTX 4000 Ada, whose double
    // precision is slow, 11.9 ms in double
    c32* ps = ar.alloc<c32>(nvec * npw);
    convert_complex(dev, psi, ps, nvec * npw);
    c32* p32 = ar.alloc_zero<c32>(nvec * nproj);
    for (int s = 0; s < nspin; ++s)
      wave_gemm(dev, real, 'C', 'N', nproj, nuse, npw, c32{1.0f, 0.0f}, nl.table<float>(), npw, nl.table_stride(),
                ps + s * nk * sx, npw, sx, c32{0.0f, 0.0f}, p32 + s * nk * sp, nproj, sp, nk);
    c64* p = ar.alloc<c64>(nvec * nproj);
    c64* dp = ar.alloc<c64>(nvec * nproj);
    convert_complex(dev, p32, p, nvec * nproj);
    nl.apply_d(p, dp, nvec, nband);
    c32* dpt = p32;  // (p32 is free again)
    parallel_for(dev, nvec * nproj, [=] __device__(i64 i) {
      const i64 ks = i / sp;
      const int q = static_cast<int>((i % sp) / nband), bnd = static_cast<int>((i % sp) % nband);
      const i64 w = ks * nband + bnd;
      const c64 v = dp[w * nproj + q];
      dpt[i] = c32{static_cast<float>(weight[w] * v.re), static_cast<float>(-weight[w] * v.im)};
    });
    c32* y32 = ar.alloc<c32>(static_cast<i64>(nks) * st);
    for (int s = 0; s < nspin; ++s)
      wave_gemm(dev, real, 'N', 'N', npw, nproj, nuse, c32{1.0f, 0.0f}, ps + s * nk * sx, npw, sx, dpt + s * nk * sp,
                nband, sp, c32{0.0f, 0.0f}, y32 + s * nk * st, npw, st, nk);
    convert_complex(dev, y32, y, static_cast<i64>(nks) * st);
    return;
  }
  c64* p = ar.alloc_zero<c64>(nvec * nproj);  // (the columns of bands without weight stay zero)
  c64* dp = ar.alloc<c64>(nvec * nproj);
  c64* dpt = ar.alloc<c64>(nvec * nproj);
  for (int s = 0; s < nspin; ++s)
    wave_gemm(dev, real, 'C', 'N', nproj, nuse, npw, c64{1.0, 0.0}, nl.d_table(), npw, nl.table_stride(),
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
    wave_gemm(dev, real, 'N', 'N', npw, nproj, nuse, c64{1.0, 0.0}, psi + s * nk * sx, npw, sx, dpt + s * nk * sp,
              nband, sp, c64{0.0, 0.0}, y + s * nk * st, npw, st, nk);
}

void hubbard_overlap_adjoints(Device& dev, const Hamiltonian& ham, const NonlocalProjectors& hub, const c64* psi,
                              const double* weight, int nband, int nspin, c64* y_phi, c64* y_beta) {
  LDFT_REQUIRE(hub.overlap_set() != nullptr, "the Hubbard projectors are not dressed with an overlap");
  const NonlocalProjectors& bset = *hub.overlap_set();
  const PwBasis& wb = ham.basis();
  const bool real = wb.gamma_half();
  const int nk = wb.nk(), npw = wb.npw_pad(), nks = ham.nks(), nh = hub.nproj(), nb = bset.nproj();
  const i64 nvec = static_cast<i64>(nks) * nband;
  const i64 sx = static_cast<i64>(nband) * npw, sph = static_cast<i64>(nband) * nh, spb = static_cast<i64>(nband) * nb;
  const i64 sm = static_cast<i64>(nb) * nh, sth = static_cast<i64>(nh) * npw, stb = static_cast<i64>(nb) * npw;
  const c64 one{1.0, 0.0}, zero{0.0, 0.0};
  ArenaScope scope(dev.arena());
  Arena& ar = dev.arena();
  c64* p = ar.alloc<c64>(nvec * nh);    // <S phi|psi>, then
  c64* c = ar.alloc<c64>(nvec * nh);    // c = V_U p
  c64* cw = ar.alloc<c64>(nvec * nh);   // [ks] nband x nh: w f conj(c)
  c64* bec = ar.alloc<c64>(nvec * nb);  // B^H psi
  c64* t = ar.alloc<c64>(nks * sm);     // [ks] nb x nh: (B^H psi) cw, then M = q t
  c64* m = ar.alloc<c64>(nks * sm);
  c64* u = ar.alloc<c64>(nvec * nb);    // (B^H phi) c, then e = q u
  c64* e = ar.alloc<c64>(nvec * nb);
  c64* ew = ar.alloc<c64>(nvec * nb);   // [ks] nband x nb: w f conj(e)
  c64* mh = ar.alloc<c64>(nks * sm);    // [ks] nh x nb: M^H
  for (int s = 0; s < nspin; ++s) {
    wave_gemm(dev, real, 'C', 'N', nh, nband, npw, one, hub.d_table(), npw, hub.table_stride(), psi + s * nk * sx, npw,
              sx, zero, p + s * nk * sph, nh, sph, nk);
    wave_gemm(dev, real, 'C', 'N', nb, nband, npw, one, bset.d_table(), npw, bset.table_stride(), psi + s * nk * sx,
              npw, sx, zero, bec + s * nk * spb, nb, spb, nk);
  }
  hub.apply_d(p, c, nvec, nband);
  parallel_for(dev, nvec * nh, [=] __device__(i64 i) {
    const i64 ks = i / sph;
    const int q = static_cast<int>((i % sph) / nband), bnd = static_cast<int>((i % sph) % nband);
    const i64 w = ks * nband + bnd;
    const c64 v = c[w * nh + q];
    cw[i] = c64{weight[w] * v.re, -weight[w] * v.im};
  });
  // M = q (B^H psi) cw; y_phi = psi cw + B M
  gemm_batched(dev, 'N', 'N', nb, nh, nband, one, bec, nb, spb, cw, nband, sph, zero, t, nb, sm, nks);
  bset.apply_q(t, m, static_cast<i64>(nks) * nh, nh);
  for (int s = 0; s < nspin; ++s) {
    wave_gemm(dev, real, 'N', 'N', npw, nh, nband, one, psi + s * nk * sx, npw, sx, cw + s * nk * sph, nband, sph, zero,
              y_phi + s * nk * sth, npw, sth, nk);
    wave_gemm(dev, real, 'N', 'N', npw, nh, nb, one, bset.d_table(), npw, bset.table_stride(), m + s * nk * sm, nb, sm,
              one, y_phi + s * nk * sth, npw, sth, nk);
    // u = (B^H phi) c
    gemm_batched(dev, 'N', 'N', nb, nband, nh, one, hub.d_bphi(), nb, sm, c + s * nk * sph, nh, sph, zero,
                 u + s * nk * spb, nb, spb, nk);
  }
  // e = q u; y_beta = psi (w f conj(e)) + phi M^H
  bset.apply_q(u, e, nvec, nband);
  parallel_for(dev, nvec * nb, [=] __device__(i64 i) {
    const i64 ks = i / spb;
    const int q = static_cast<int>((i % spb) / nband), bnd = static_cast<int>((i % spb) % nband);
    const i64 w = ks * nband + bnd;
    const c64 v = e[w * nb + q];
    ew[i] = c64{weight[w] * v.re, -weight[w] * v.im};
  });
  parallel_for(dev, static_cast<i64>(nks) * sm, [=] __device__(i64 i) {
    const i64 ks = i / sm, r = i % sm;
    const i64 q = r % nh, j = r / nh;  // element (q, j) of M^H = conj of element (j, q) of M
    const c64 v = m[ks * sm + q * nb + j];
    mh[i] = c64{v.re, -v.im};
  });
  for (int s = 0; s < nspin; ++s) {
    wave_gemm(dev, real, 'N', 'N', npw, nb, nband, one, psi + s * nk * sx, npw, sx, ew + s * nk * spb, nband, spb, zero,
              y_beta + s * nk * stb, npw, stb, nk);
    wave_gemm(dev, real, 'N', 'N', npw, nb, nh, one, hub.d_plain_table(), npw, hub.table_stride(), mh + s * nk * sm, nh,
              sm, one, y_beta + s * nk * stb, npw, stb, nk);
  }
}

}  // namespace ldft
