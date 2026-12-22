// Layer 5 (api): operator-level test entry of a system (System::test_op).
#include <cstring>

#include "api/system.hpp"
#include "api/system_tenxc.hpp"
#include "api/tenxc_local.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "solvers/subspace.hpp"

namespace ldft {

void System::test_op(const std::string& op, const void* in, i64 in_bytes, void* out, i64 out_bytes) {
  LDFT_REQUIRE(committed(), "system not committed");
  // the operators below act on full-sphere complex wavefunctions; a system of real wavefunctions builds
  // its full-sphere Hamiltonian for them now (the eigensolver and *_gamma entries use the half sphere)
  const bool tenxc_op = op == "tenxc_local" || op == "tenxc_local_target";
  // These adapters pack every (spin,k) in one array. A streamed Hamiltonian addresses just one,
  // while grid-only operators (including planar electrostatics) still see the full density.
  if (channels) {
    const bool wave_op = op.starts_with("apply_") || op.starts_with("density") || op.starts_with("hubbard_") ||
                         op == "eigensolve" || op == "random_start" || op == "exchange_trials" || tenxc_op;
    LDFT_REQUIRE(!wave_op, "test op '" << op << "' requires resident wavefunctions, not the streamed solver");
  }
  if (gamma_real && op != "gamma_psi" && op != "exchange_trials" && !tenxc_op) ensure_full();
  // (and the Hubbard object of the full sphere: the name hubbard below)
  HubbardU* const hubbard = gamma_real ? hubbard_full.get() : this->hubbard.get();
  Device& d = *dev;
  ArenaScope scope(d.arena());
  Arena& ar = d.arena();
  const i64 n = basis->nfft();
  const i64 ng = basis->ng();
  const int nspin = params.nspin;
  auto need = [&](i64 want_in, i64 want_out) {
    LDFT_REQUIRE(in_bytes == want_in && out_bytes == want_out,
                 "test op '" << op << "' expects " << want_in << " input and " << want_out << " output bytes, got "
                             << in_bytes << " and " << out_bytes);
  };
  auto up = [&](i64 bytes) {
    void* p = ar.alloc_bytes(static_cast<std::size_t>(bytes));
    d.upload(p, in, static_cast<std::size_t>(bytes));
    return p;
  };

  if (op == "gamma_psi") {
    LDFT_REQUIRE(gamma_real && davidson && last_scf.converged && !comm && !kwindows,
                 "gamma_psi requires converged real Gamma orbitals on one GPU");
    const i64 bytes = static_cast<i64>(nspin) * nbands * basis->npw_pad() * sizeof(c64);
    need(0, bytes);
    d.download(out, expand_gamma(davidson->psi(), nbands), bytes);
  } else if (op == "exchange_trials") {
    // Full-sphere psi[nk,nbands,npw_pad], then v and initial hv[nk,width,npw_pad].
    // No SCF: exercise only the signed nonzero LR modes, not the solver's -chi P_occ.
    const int nocc = static_cast<int>(nelec / 2.);
    const i64 stride = static_cast<i64>(basis->nk()) * basis->npw_pad() * sizeof(c64);
    LDFT_REQUIRE(nspin == 1 && !comm && !kwindows && nocc > 0 && nocc <= nbands &&
                     out_bytes > 0 && out_bytes <= stride * nbands && out_bytes % stride == 0,
                 "exchange_trials: need a single GPU, paired orbitals and valid trial width");
    const int width = static_cast<int>(out_bytes / stride);
    need(stride * nbands + 2 * out_bytes, out_bytes);
    auto* psi = static_cast<c64*>(up(in_bytes));
    if (gamma_real) psi = contract_gamma(psi, nbands + 2 * width);
    auto& wf = exchange_waves(*this);
    const i64 count = static_cast<i64>(basis->nk()) * wf.basis().npw_pad();
    auto* v = psi + count * nbands;
    auto* hv = v + count * width;
    add_exchange_trials(d, wf, *basis, psi, nbands, nocc, v, width, .42, params.rho_real_fft != 0, hv);
    d.download(out, gamma_real ? expand_gamma(hv, width) : hv, out_bytes);
  } else if (tenxc_op) {
    // Full-sphere input and output as for apply_h_gamma. Append the five local energy components.
    const auto state = require_tenxc_state(*this);
    const i64 nv = static_cast<i64>(basis->nk()) * nbands;
    const i64 bytes = nv * basis->npw_pad() * sizeof(c64);
    need(bytes, bytes + 5 * sizeof(double));
    const auto* x = static_cast<const c64*>(up(bytes));
    if (gamma_real) x = contract_gamma(x, nbands);
    c64* hx = ar.alloc<c64>(nv * scf_ham().basis().npw_pad());
    TenXcLocalOperator local(*this);
    const auto e = local.apply(x, nbands, state.nocc, op == "tenxc_local_target", hx);
    const double components[] = {e.e_one, e.e_hartree, e.e_ewald, e.e_x_sr_semilocal, e.e_c_sr_semilocal};
    d.download(out, gamma_real ? expand_gamma(hx, nbands) : hx, bytes);
    std::memcpy(static_cast<char*>(out) + bytes, components, sizeof(components));
  } else if (op == "g_to_r") {
    need(ng * 16, n * 8);
    auto* fg = static_cast<c64*>(up(in_bytes));
    double* fr = ar.alloc<double>(n);
    grid->g_to_r(fg, fr);
    d.download(out, fr, n * 8);
  } else if (op == "r_to_g") {
    need(n * 8, ng * 16);
    auto* fr = static_cast<double*>(up(in_bytes));
    c64* fg = ar.alloc<c64>(ng);
    grid->r_to_g(fr, fg);
    d.download(out, fg, ng * 16);
  } else if (op == "grad") {
    need(ng * 16, 3 * n * 8);
    auto* fg = static_cast<c64*>(up(in_bytes));
    double* gr = ar.alloc<double>(3 * n);
    grid->grad_g_to_r(fg, gr);
    d.download(out, gr, 3 * n * 8);
  } else if (op == "div") {
    need(3 * n * 8, ng * 16);
    auto* h = static_cast<double*>(up(in_bytes));
    c64* fg = ar.alloc<c64>(ng);
    grid->div_r_to_g(h, fg);
    d.download(out, fg, ng * 16);
  } else if (op == "symmetrize") {
    // in and out: fields x[ncomp][ng] on the density sphere
    LDFT_REQUIRE(in_bytes % (ng * 16) == 0, "symmetrize: input size does not fit");
    need(in_bytes, in_bytes);
    auto* x = static_cast<c64*>(up(in_bytes));
    symmetrizer->apply(x, static_cast<int>(in_bytes / (ng * 16)));
    d.download(out, x, in_bytes);
  } else if (op == "hartree") {
    // out: V_H(G) [ng] complex, then E_H
    need(ng * 16, ng * 16 + 8);
    auto* rg = static_cast<c64*>(up(in_bytes));
    c64* vh = ar.alloc<c64>(ng);
    const double eh = potential->hartree(rg, vh);
    d.download(out, vh, ng * 16);
    std::memcpy(static_cast<char*>(out) + ng * 16, &eh, 8);
  } else if (op == "potential") {
    // in: rho[nspin][nfft]; out: veff[nspin][nfft], then E_H, E_xc, E_loc, integral of veff rho
    need(nspin * n * 8, nspin * n * 8 + 32);
    auto* rho = static_cast<double*>(up(in_bytes));
    double* veff = ar.alloc<double>(nspin * n);
    const PotentialEnergies en = potential->compute(rho, veff);
    d.download(out, veff, nspin * n * 8);
    const double e[4] = {en.hartree, en.xc, en.local, en.veff_rho};
    std::memcpy(static_cast<char*>(out) + nspin * n * 8, e, 32);
  } else if (op == "potential_tau") {
    // in: rho[nspin][nfft], tau[nspin][nfft]; out: veff, vtau [nspin][nfft] each, then E_H, E_xc, E_loc,
    // integral of veff rho
    need(2 * nspin * n * 8, 2 * nspin * n * 8 + 32);
    auto* rho = static_cast<double*>(up(in_bytes));
    double* v = ar.alloc<double>(2 * nspin * n);
    const PotentialEnergies en = potential->compute(rho, v, rho + nspin * n, v + nspin * n);
    d.download(out, v, 2 * nspin * n * 8);
    const double e[4] = {en.hartree, en.xc, en.local, en.veff_rho};
    std::memcpy(static_cast<char*>(out) + 2 * nspin * n * 8, e, 32);
  } else if (op == "apply_h_tau") {
    // in: veff[nspin][nfft], vtau[nspin][nfft] doubles, then x[nks][nb][npw_pad] complex; out: H x (local part)
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    const i64 xbytes = in_bytes - 2 * nspin * n * 8;
    LDFT_REQUIRE(xbytes > 0 && xbytes % (nks * np * 16) == 0, "apply_h_tau: input size does not fit");
    const int nb = static_cast<int>(xbytes / (nks * np * 16));
    need(2 * nspin * n * 8 + nks * nb * np * 16, nks * nb * np * 16);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* veff = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + 2 * nspin * n * 8);
    c64* hx = ar.alloc<c64>(nks * nb * np);
    ham->set_potential(veff, veff + nspin * n);
    ham->apply_local(x, hx, nb);
    d.download(out, hx, nks * nb * np * 16);
    ham->set_potential(nullptr);
  } else if (op == "apply_h_local32") {
    // in: veff[nspin][nfft] doubles, then x[nks][nb][npw_pad] complex; out: complex64, the local H x applied
    // in single precision
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    const i64 xbytes = in_bytes - nspin * n * 8;
    LDFT_REQUIRE(xbytes > 0 && xbytes % (nks * np * 16) == 0, "apply_h_local32: input size does not fit");
    const int nb = static_cast<int>(xbytes / (nks * np * 16));
    need(nspin * n * 8 + nks * nb * np * 16, nks * nb * np * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* veff = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + nspin * n * 8);
    c32* xs = ar.alloc<c32>(nks * nb * np);
    c32* hx = ar.alloc<c32>(nks * nb * np);
    convert_complex(d, x, xs, nks * nb * np);
    ham->set_potential(veff);
    ham->apply_local(xs, hx, nb);
    d.download(out, hx, nks * nb * np * 8);
    ham->set_potential(nullptr);
  } else if (op == "apply_h_tau32") {
    // as apply_h_tau, applied in single precision; out: complex64
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    const i64 xbytes = in_bytes - 2 * nspin * n * 8;
    LDFT_REQUIRE(xbytes > 0 && xbytes % (nks * np * 16) == 0, "apply_h_tau32: input size does not fit");
    const int nb = static_cast<int>(xbytes / (nks * np * 16));
    need(2 * nspin * n * 8 + nks * nb * np * 16, nks * nb * np * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* veff = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + 2 * nspin * n * 8);
    c32* xs = ar.alloc<c32>(nks * nb * np);
    c32* hx = ar.alloc<c32>(nks * nb * np);
    convert_complex(d, x, xs, nks * nb * np);
    ham->set_potential(veff, veff + nspin * n);
    ham->apply_local(xs, hx, nb);
    d.download(out, hx, nks * nb * np * 8);
    ham->set_potential(nullptr);
  } else if (op == "apply_dh_tau32") {
    // in: veff, vtau, then veff', vtau' (each [nspin][nfft] doubles), then x complex; out: complex64, the
    // change of the local H x from the first pair of fields to the second, applied in single precision
    // from the fields' differences (what the mixed solver adds to its H X between SCF steps)
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    const i64 nv = static_cast<i64>(nspin) * n;
    const i64 xbytes = in_bytes - 4 * nv * 8;
    LDFT_REQUIRE(xbytes > 0 && xbytes % (nks * np * 16) == 0, "apply_dh_tau32: input size does not fit");
    const int nb = static_cast<int>(xbytes / (nks * np * 16));
    need(4 * nv * 8 + nks * nb * np * 16, nks * nb * np * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* f = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + 4 * nv * 8);
    c32* xs = ar.alloc<c32>(nks * nb * np);
    c32* hx = ar.alloc<c32>(nks * nb * np);
    double* a0 = ar.alloc<double>(nv);
    double* da = ar.alloc<double>(nv);
    double* dt = ar.alloc<double>(nv);
    convert_complex(d, x, xs, nks * nb * np);
    ham->set_potential(f, f + nv);
    d.copy(a0, ham->local_field(), nv * 8);
    ham->set_potential(f + 2 * nv, f + 3 * nv);
    const double* a1 = ham->local_field();
    const double* t0 = f + nv;
    const double* t1 = f + 3 * nv;
    parallel_for(d, nv, [=] __device__(i64 i) {
      da[i] = a1[i] - a0[i];
      dt[i] = t1[i] - t0[i];
    });
    ham->apply_potential(xs, hx, nb, da, dt);
    d.download(out, hx, nks * nb * np * 8);
    ham->set_potential(nullptr);
  } else if (op == "density_tau" || op == "density_tau32") {
    // in: weight[nks][nb] doubles, then x[nks][nb][npw_pad] complex; out: rho[nspin][nfft], tau[nspin][nfft]
    // (density_tau32: from the wavefunctions rounded to single precision)
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes % (nks * (8 + np * 16)) == 0, "density_tau: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nks * (8 + np * 16)));
    need(nks * nb * (8 + np * 16), 2 * nspin * n * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* w = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + nks * nb * 8);
    double* rho = ar.alloc<double>(2 * nspin * n);
    if (op == "density_tau") {
      density->build(x, w, nb, rho, rho + nspin * n);
    } else {
      c32* xs = ar.alloc<c32>(nks * nb * np);
      convert_complex(d, x, xs, nks * nb * np);
      density->build(xs, w, nb, rho, rho + nspin * n);
    }
    d.download(out, rho, 2 * nspin * n * 8);
  } else if (op == "ldos_solve") {
    // in: D(r) [nfft] doubles, then b(G) [ng] complex; out: y = (1 - chi0 v_c)^-1 b [ng] complex, then the
    // number of GMRES iterations (as one complex)
    need(n * 8 + ng * 16, ng * 16 + 16);
    double* dloc = ar.alloc<double>(n);
    c64* b = ar.alloc<c64>(ng);
    c64* y = ar.alloc<c64>(ng);
    d.upload(dloc, in, n * 8);
    d.upload(b, static_cast<const char*>(in) + n * 8, ng * 16);
    MixerOptions mo = params.scf.mixer;
    mo.diel_eps = 0.0;
    mo.kerker_q0 = 0.0;
    Mixer mixer(d, *basis, 1, mo);
    if (coulomb_2d) mixer.set_coulomb_2d(coulomb_2d->f2d());
    mixer.set_ldos(grid.get(), dloc);
    const int its = mixer.screening_solve(b, y, 1e-10, 60);
    d.download(out, y, ng * 16);
    const double tail[2] = {static_cast<double>(its), 0.0};
    std::memcpy(static_cast<char*>(out) + ng * 16, tail, 16);
  } else if (op == "screening_solve") {
    // in: D(r) [nfft], L(r) [nfft] doubles (a negative first L value: L = 1 everywhere; all D zero: no LDOS
    // term), then b(G) [ng] complex; out: y = (1 - chi0 v_c)^-1 b with the LDOS and the dielectric terms
    // (mix_diel_eps, mix_diel_ktf), then the GMRES iterations; then the diagonal step's y for L = 1 without
    // an LDOS (the mixer's alpha = 1 step of a zero history), [ng] complex
    need(2 * n * 8 + ng * 16, 2 * ng * 16 + 16);
    double* dloc = ar.alloc<double>(n);
    double* lloc = ar.alloc<double>(n);
    c64* b = ar.alloc<c64>(ng);
    c64* y = ar.alloc<c64>(ng);
    d.upload(dloc, in, n * 8);
    d.upload(lloc, static_cast<const char*>(in) + n * 8, n * 8);
    d.upload(b, static_cast<const char*>(in) + 2 * n * 8, ng * 16);
    const auto* hin = static_cast<const double*>(in);
    bool any_d = false;
    for (i64 r = 0; r < n && !any_d; ++r) any_d = hin[r] != 0.0;
    const bool uniform = hin[n] < 0.0;
    MixerOptions mo = params.scf.mixer;
    mo.kerker_q0 = 0.0;
    mo.alpha = 1.0;
    LDFT_REQUIRE(mo.diel_eps > 1.0, "screening_solve: set mix_diel_eps > 1");
    {
      Mixer mixer(d, *basis, 1, mo);
      if (coulomb_2d) mixer.set_coulomb_2d(coulomb_2d->f2d());
      if (any_d) mixer.set_ldos(grid.get(), dloc);
      mixer.set_dielectric(grid.get(), uniform ? nullptr : lloc);
      const int its = mixer.screening_solve(b, y, 1e-10, 60);
      d.download(out, y, ng * 16);
      const double tail[2] = {static_cast<double>(its), 0.0};
      std::memcpy(static_cast<char*>(out) + ng * 16, tail, 16);
    }
    {
      // the diagonal step: x_in = 0, x_out = b, first mix: x_next = alpha P b
      Mixer mixer(d, *basis, 1, mo);
      c64* x0 = ar.alloc_zero<c64>(ng);
      mixer.mix(x0, b, y);
      d.download(static_cast<char*>(out) + ng * 16 + 16, y, ng * 16);
    }
  } else if (op == "hubbard_ns") {
    // in: weight[nks][nb] doubles, then x[nks][nb][npw_pad] complex; out: occupations [nspin][natoms][nm][nm]
    LDFT_REQUIRE(hubbard != nullptr, "no Hubbard shells in this system");
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes % (nks * (8 + np * 16)) == 0, "hubbard_ns: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nks * (8 + np * 16)));
    need(nks * nb * (8 + np * 16), static_cast<i64>(hubbard->size()) * 8);
    // separate device arrays: the wavefunctions go through cuBLAS, which needs them aligned to 16 bytes
    // (an offset of nks * nb * 8 bytes into one buffer is not, for odd nks * nb)
    double* w = ar.alloc<double>(nks * nb);
    c64* x = ar.alloc<c64>(nks * nb * np);
    d.upload(w, in, nks * nb * 8);
    d.upload(x, static_cast<const char*>(in) + nks * nb * 8, nks * nb * np * 16);
    std::vector<double> ns;
    hubbard->occupations(x, w, nb, ns);
    std::memcpy(out, ns.data(), ns.size() * 8);
  } else if (op == "hubbard_apply") {
    // in: occupations [nspin][natoms][nm][nm] doubles, then x; out: V_U[ns] x, then E_U[ns] (as one complex)
    LDFT_REQUIRE(hubbard != nullptr, "no Hubbard shells in this system");
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    const i64 nsb = static_cast<i64>(hubbard->size()) * 8;
    const i64 xbytes = in_bytes - nsb;
    LDFT_REQUIRE(xbytes > 0 && xbytes % (nks * np * 16) == 0, "hubbard_apply: input size does not fit");
    const int nb = static_cast<int>(xbytes / (nks * np * 16));
    need(nsb + nks * nb * np * 16, nks * nb * np * 16 + 16);
    std::vector<double> ns(hubbard->size());
    std::memcpy(ns.data(), in, nsb);
    c64* x = ar.alloc<c64>(nks * nb * np);
    d.upload(x, static_cast<const char*>(in) + nsb, nks * nb * np * 16);
    c64* hx = ar.alloc_zero<c64>(nks * nb * np);
    hubbard->set_potential(ns);
    ham->add_projectors(hubbard->projectors(), x, hx, nb);
    d.download(out, hx, nks * nb * np * 16);
    const double tail[2] = {hubbard->energy(ns), 0.0};
    std::memcpy(static_cast<char*>(out) + nks * nb * np * 16, tail, 16);
  } else if (op == "apply_h" || op == "apply_h_local") {
    // in: veff[nspin][nfft] doubles, then x[nks][nb][npw_pad] complex; out: H x
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    const i64 xbytes = in_bytes - nspin * n * 8;
    LDFT_REQUIRE(xbytes > 0 && xbytes % (nks * np * 16) == 0, "apply_h: input size does not fit");
    const int nb = static_cast<int>(xbytes / (nks * np * 16));
    need(nspin * n * 8 + nks * nb * np * 16, nks * nb * np * 16);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* veff = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + nspin * n * 8);
    c64* hx = ar.alloc<c64>(nks * nb * np);
    ham->set_potential(veff);
    if (op == "apply_h") ham->apply(x, hx, nb);
    else ham->apply_local(x, hx, nb);
    d.download(out, hx, nks * nb * np * 16);
    ham->set_potential(nullptr);
  } else if (op == "apply_s") {
    // ultrasoft and PAW: in: x[nks][nb][npw_pad] complex; out: S x = x + sum_ij |beta_i> q_ij <beta_j|x>
    LDFT_REQUIRE(ham->has_overlap(), "apply_s: this system has no overlap operator");
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes > 0 && in_bytes % (nks * np * 16) == 0, "apply_s: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nks * np * 16));
    need(in_bytes, in_bytes);
    auto* x = static_cast<c64*>(up(in_bytes));
    c64* sx = ar.alloc<c64>(nks * nb * np);
    ham->apply_s(x, sx, nb);
    d.download(out, sx, in_bytes);
  } else if (op == "apply_s_inv") {
    // the Woodbury inverse of S (systems with eigensolver = chefsi): in: x[nks][nb][npw_pad]; out: S^-1 x
    LDFT_REQUIRE(ham->has_overlap(), "apply_s_inv: this system has no overlap operator");
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes > 0 && in_bytes % (nks * np * 16) == 0, "apply_s_inv: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nks * np * 16));
    need(in_bytes, in_bytes);
    auto* x = static_cast<c64*>(up(in_bytes));
    c64* y = ar.alloc<c64>(nks * nb * np);
    ham->apply_s_inv(x, y, nb);
    d.download(out, y, in_bytes);
  } else if (op == "density" || op == "density32") {
    // in: weight[nks][nb] doubles, then x[nks][nb][npw_pad] complex; out: rho[nspin][nfft]
    // (density32: from the wavefunctions rounded to single precision)
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes % (nks * (8 + np * 16)) == 0, "density: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nks * (8 + np * 16)));
    need(nks * nb * (8 + np * 16), nspin * n * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* w = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + nks * nb * 8);
    double* rho = ar.alloc<double>(nspin * n);
    if (op == "density") {
      density->build(x, w, nb, rho);
    } else {
      c32* xs = ar.alloc<c32>(nks * nb * np);
      convert_complex(d, x, xs, nks * nb * np);
      density->build(xs, w, nb, rho);
    }
    d.download(out, rho, nspin * n * 8);
  } else if (op == "half_basis_check") {
    // out: 1 when the half sphere built from the full basis (PwBasis::HalfOf) equals the one the constructor
    // enumerates with gamma_half = true: plane waves, order, wave vectors, box positions, positions of +-G
    need(8, 8);
    LDFT_REQUIRE(gamma_real, "half_basis_check needs a system of real wavefunctions");
    Lattice blat;
    if (have_basis_cell) blat = Lattice(basis_cell);
    const PwBasis ref(basis->lattice(), basis->ecut(), basis->kfrac(), basis->kweight(), basis->fft_dims(),
                      have_basis_cell ? &blat : nullptr, true, basis->ecut_rho());
    const GSphere &a = basis_g->sphere(0), &b = ref.sphere(0);
    bool same = a.miller == b.miller && a.q == b.q && a.q2 == b.q2 && a.fft_index == b.fft_index &&
                basis_g->npw_pad() == ref.npw_pad() && basis_g->ng() == ref.ng() &&
                basis_g->rho_sphere().miller == ref.rho_sphere().miller;
    for (bool neg : {false, true}) same = same && basis_g->positions_in(*basis, neg) == ref.positions_in(*basis, neg);
    const double flag = same ? 1.0 : 0.0;
    std::memcpy(out, &flag, 8);
  } else if (op == "random_start") {
    // in: seed, bands, single precision (0/1), where (0 the host, 1 the GPU) as doubles; out: the starting
    // vectors x[nks][bands][npw_pad] of the solver's basis (the half sphere for real wavefunctions), complex
    double par[4];
    LDFT_REQUIRE(in_bytes == 32, "random_start: four parameters");
    std::memcpy(par, in, 32);
    Hamiltonian& hs = scf_ham();
    const PwBasis& b = hs.basis();
    const int nks = hs.nks(), bands = static_cast<int>(par[1]);
    const i64 cnt = static_cast<i64>(nks) * bands * b.npw_pad();
    need(32, cnt * 16);
    const auto seed = static_cast<unsigned>(par[0]);
    const int where = static_cast<int>(par[3]);
    c64* y = ar.alloc<c64>(cnt);
    if (par[2] != 0.0) {
      c32* x = ar.alloc<c32>(cnt);
      random_start(d, b, nks, bands, seed, x, where);
      parallel_for(d, cnt, [=] __device__(i64 i) { y[i] = c64{x[i].re, x[i].im}; });
    } else {
      random_start(d, b, nks, bands, seed, y, where);
    }
    d.download(out, y, cnt * 16);
  } else if (op == "eigensolve") {
    // in: veff[nspin][nfft], then tol, max_iter, seed, nconv (doubles); out: eps[nks][nbands], then iterations,
    // largest residual, orthonormality error of the vectors
    const i64 nks = static_cast<i64>(nspin) * basis->nk();
    need(nspin * n * 8 + 32, nks * nbands * 8 + 24);
    double par[4];
    std::memcpy(par, static_cast<const char*>(in) + nspin * n * 8, 32);
    auto* veff = static_cast<double*>(up(nspin * n * 8));
    Hamiltonian& hs = scf_ham();  // the solver's Hamiltonian (half sphere for real wavefunctions)
    hs.set_potential(veff);
    davidson->randomize(static_cast<unsigned>(par[2]));
    EigenOptions o;
    o.tol = par[0];
    o.max_iter = static_cast<int>(par[1]);
    o.nconv = static_cast<int>(par[3]);
    const EigenResult r = davidson->solve(o);
    const double tail[3] = {static_cast<double>(r.iterations), r.max_residual,
                            orthonormality_error(d, davidson->psi(), static_cast<int>(nks), nbands,
                                                 hs.basis().npw_pad(), gamma_real)};
    std::memcpy(out, davidson->eigenvalues().data(), nks * nbands * 8);
    std::memcpy(static_cast<char*>(out) + nks * nbands * 8, tail, 24);
    hs.set_potential(nullptr);
  } else if (op == "apply_h_gamma" || op == "apply_h_gamma32") {
    // real wavefunctions: in: veff[nspin][nfft], vtau[nspin][nfft] (all zero: none), then x[nspin][nb][npw_pad]
    // complex on the full sphere with c(-G) = conj(c(G)); out: H x on the full sphere, applied on the half
    // sphere in double (or single) precision
    LDFT_REQUIRE(gamma_real, "apply_h_gamma needs a system of real wavefunctions");
    const i64 np = basis->npw_pad(), nph = basis_g->npw_pad();
    const i64 xbytes = in_bytes - 2 * nspin * n * 8;
    LDFT_REQUIRE(xbytes > 0 && xbytes % (nspin * np * 16) == 0, "apply_h_gamma: input size does not fit");
    const int nb = static_cast<int>(xbytes / (nspin * np * 16));
    need(2 * nspin * n * 8 + nspin * nb * np * 16, nspin * nb * np * 16);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* veff = reinterpret_cast<double*>(buf);
    const double* vtau = veff + nspin * n;
    const auto any = reduce_sum<1>(d, nspin * n, [=] __device__(i64 i, double* acc) { acc[0] += fabs(vtau[i]); });
    auto* x = reinterpret_cast<c64*>(buf + 2 * nspin * n * 8);
    c64* xh = contract_gamma(x, nb);
    c64* hxh = ar.alloc<c64>(nspin * nb * nph);
    ham_g->set_potential(veff, any[0] > 0.0 ? vtau : nullptr);
    if (op == "apply_h_gamma") {
      ham_g->apply(xh, hxh, nb);
    } else {
      c32* xs = ar.alloc<c32>(nspin * nb * nph);
      c32* hs32 = ar.alloc<c32>(nspin * nb * nph);
      convert_complex(d, xh, xs, nspin * nb * nph);
      ham_g->apply(xs, hs32, nb);
      convert_complex(d, hs32, hxh, nspin * nb * nph);
    }
    const c64* hx = expand_gamma(hxh, nb);
    d.download(out, hx, nspin * nb * np * 16);
    ham_g->set_potential(nullptr);
  } else if (op == "density_gamma" || op == "density_gamma32") {
    // real wavefunctions: in: weight[nspin][nb] doubles, then x on the full sphere (as apply_h_gamma);
    // out: rho[nspin][nfft], tau[nspin][nfft], then rho alone once more (built without tau: in pairs)
    // (density_gamma32: from the half-sphere coefficients rounded to single precision)
    LDFT_REQUIRE(gamma_real, "density_gamma needs a system of real wavefunctions");
    const i64 np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes % (nspin * (8 + np * 16)) == 0, "density_gamma: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nspin * (8 + np * 16)));
    need(nspin * nb * (8 + np * 16), 3 * nspin * n * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* w = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + nspin * nb * 8);
    c64* xh = contract_gamma(x, nb);
    double* rho = ar.alloc<double>(3 * nspin * n);
    if (op == "density_gamma") {
      density_g->build(xh, w, nb, rho, rho + nspin * n);
      density_g->build(xh, w, nb, rho + 2 * nspin * n);
    } else {
      const i64 nh = static_cast<i64>(nspin) * nb * basis_g->npw_pad();
      c32* xs = ar.alloc<c32>(nh);
      convert_complex(d, xh, xs, nh);
      density_g->build(xs, w, nb, rho, rho + nspin * n);
      density_g->build(xs, w, nb, rho + 2 * nspin * n);
    }
    d.download(out, rho, 3 * nspin * n * 8);
  } else if (op == "paw_info") {
    // out: nmax, natoms, nspin (as doubles); the becsum arrays below are [nspin][natoms][nmax][nmax]
    LDFT_REQUIRE(paw != nullptr, "no PAW data sets in this system");
    need(0, 24);
    const double info[3] = {static_cast<double>(paw->nmax()), static_cast<double>(natoms()),
                            static_cast<double>(nspin)};
    std::memcpy(out, info, 24);
  } else if (op == "paw_onecentre" || op == "paw_onecentre32") {
    // in: becsum; out: E_PAW, E_H(AE), E_H(PS), E_xc(AE), E_xc(PS), then D1 = dE_PAW / dB (unsymmetrised)
    // (paw_onecentre32: as a single-precision SCF step evaluates it, PawOneCentre::set_single)
    LDFT_REQUIRE(paw != nullptr, "no PAW data sets in this system");
    const i64 nb = static_cast<i64>(paw->size()) * 8;
    need(nb, 40 + nb);
    std::vector<double> bec(paw->size()), d1;
    std::memcpy(bec.data(), in, nb);
    const PawEnergy e = paw->evaluate(bec, &d1, op == "paw_onecentre32");
    const double head[5] = {e.total, e.hartree_ae, e.hartree_ps, e.xc_ae, e.xc_ps};
    std::memcpy(out, head, 40);
    std::memcpy(static_cast<char*>(out) + 40, d1.data(), nb);
  } else if (op == "paw_starting_becsum") {
    // in: the starting magnetisation per species (none: zero); out: the starting becsum
    LDFT_REQUIRE(paw != nullptr, "no PAW data sets in this system");
    LDFT_REQUIRE(in_bytes % 8 == 0, "paw_starting_becsum: input size does not fit");
    need(in_bytes, static_cast<i64>(paw->size()) * 8);
    std::vector<double> mag(static_cast<std::size_t>(in_bytes / 8));
    if (in_bytes > 0) std::memcpy(mag.data(), in, in_bytes);
    const std::vector<double> b = paw->starting_becsum(mag);
    std::memcpy(out, b.data(), b.size() * 8);
  } else if (op == "paw_symmetrize") {
    // in and out: a becsum (or D) array, symmetrised by the system's operations
    LDFT_REQUIRE(paw != nullptr, "no PAW data sets in this system");
    const i64 nb = static_cast<i64>(paw->size()) * 8;
    need(nb, nb);
    std::vector<double> m(paw->size());
    std::memcpy(m.data(), in, nb);
    paw->symmetrize(m);
    std::memcpy(out, m.data(), nb);
  } else if (op == "dipole") {
    // in: rho[nspin][nfft]; out: flat float64[nfft + 3*nat + 15]:
    //   [0 : nfft]                        = v_saw[nfft] (Ha)
    //   [nfft : nfft + 3*nat]             = forces_dipole[nat][3] (C-order, Ha/Bohr)
    //   [nfft + 3*nat : nfft + 3*nat + 9] = stress_dipole[3][3] (C-order, Ha/Bohr^3)
    //   [+9 : +15]                        = [e_dipole, dipole, dipole_el, dipole_ion, dipole_field, jump_charge]
    LDFT_REQUIRE(dipole != nullptr, "test op 'dipole' requires dipole_correction=1 or dipole_eamp != 0");
    const i64 nat = natoms();
    need(nspin * n * 8, (n + 3 * nat + 15) * 8);
    auto* rho = static_cast<double*>(up(in_bytes));
    const double* rtot = rho;
    if (nspin == 2) {
      double* rtot_buf = ar.alloc<double>(n);
      parallel_for(d, n, [=] __device__(i64 r) { rtot_buf[r] = rho[r] + rho[n + r]; });
      rtot = rtot_buf;
    }
    double* v_saw = ar.alloc_zero<double>(n);
    const DipoleState ds = dipole->add_potential(rtot, v_saw);
    const std::vector<Vec3> fdip = dipole->forces(*atoms, *tables, ds);
    const Mat3 sdip = dipole->stress(ds);
    auto* dst = static_cast<char*>(out);
    d.download(dst, v_saw, static_cast<std::size_t>(n) * 8);
    dst += n * 8;
    std::memcpy(dst, fdip.data(), static_cast<std::size_t>(3 * nat) * 8);
    dst += 3 * nat * 8;
    std::memcpy(dst, sdip.m, 9 * 8);
    dst += 9 * 8;
    const double scalars[6] = {ds.e_dipole, ds.dipole, ds.dipole_el, ds.dipole_ion, ds.dipole_field, ds.jump_charge};
    std::memcpy(dst, scalars, 6 * 8);
  } else if (op == "elstat_planar") {
    // in: rho[nspin][nfft]; out: flat float64[2 * n3]: [0 : n3] = v_elstat_planar (no v_xc), [n3 : 2*n3] = rho_planar
    const i64 n3 = basis->fft_dims()[2];
    need(nspin * n * 8, 2 * n3 * 8);
    auto* rho = static_cast<double*>(up(in_bytes));
    double* v_elstat = ar.alloc<double>(n);
    potential->electrostatic_potential(rho, v_elstat);
    std::vector<double> vp, rp;
    DipoleCorrection::planar_average_z(d, *grid, v_elstat, 1, false, vp);
    DipoleCorrection::planar_average_z(d, *grid, rho, nspin, true, rp);
    auto* dst = static_cast<char*>(out);
    std::memcpy(dst, vp.data(), static_cast<std::size_t>(n3) * 8);
    std::memcpy(dst + n3 * 8, rp.data(), static_cast<std::size_t>(n3) * 8);
  } else {
    LDFT_FAIL("unknown test op '" << op << "'");
  }
}

}  // namespace ldft
