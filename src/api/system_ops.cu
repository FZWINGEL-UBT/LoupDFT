// Layer 5 (api): operator-level test entry of a system (System::test_op).
#include <cstring>

#include "api/system.hpp"
#include "core/error.hpp"
#include "solvers/subspace.hpp"

namespace ldft {

void System::test_op(const std::string& op, const void* in, i64 in_bytes, void* out, i64 out_bytes) {
  LDFT_REQUIRE(committed(), "system not committed");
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

  if (op == "g_to_r") {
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
  } else if (op == "density_tau") {
    // in: weight[nks][nb] doubles, then x[nks][nb][npw_pad] complex; out: rho[nspin][nfft], tau[nspin][nfft]
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes % (nks * (8 + np * 16)) == 0, "density_tau: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nks * (8 + np * 16)));
    need(nks * nb * (8 + np * 16), 2 * nspin * n * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* w = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + nks * nb * 8);
    double* rho = ar.alloc<double>(2 * nspin * n);
    density->build(x, w, nb, rho, rho + nspin * n);
    d.download(out, rho, 2 * nspin * n * 8);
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
  } else if (op == "density") {
    // in: weight[nks][nb] doubles, then x[nks][nb][npw_pad] complex; out: rho[nspin][nfft]
    const i64 nks = static_cast<i64>(nspin) * basis->nk(), np = basis->npw_pad();
    LDFT_REQUIRE(in_bytes % (nks * (8 + np * 16)) == 0, "density: input size does not fit");
    const int nb = static_cast<int>(in_bytes / (nks * (8 + np * 16)));
    need(nks * nb * (8 + np * 16), nspin * n * 8);
    auto* buf = static_cast<char*>(up(in_bytes));
    auto* w = reinterpret_cast<double*>(buf);
    auto* x = reinterpret_cast<c64*>(buf + nks * nb * 8);
    double* rho = ar.alloc<double>(nspin * n);
    density->build(x, w, nb, rho);
    d.download(out, rho, nspin * n * 8);
  } else if (op == "eigensolve") {
    // in: veff[nspin][nfft], then tol, max_iter, seed, nconv (doubles); out: eps[nks][nbands], then iterations,
    // largest residual, orthonormality error of the vectors
    const i64 nks = static_cast<i64>(nspin) * basis->nk();
    need(nspin * n * 8 + 32, nks * nbands * 8 + 24);
    double par[4];
    std::memcpy(par, static_cast<const char*>(in) + nspin * n * 8, 32);
    auto* veff = static_cast<double*>(up(nspin * n * 8));
    ham->set_potential(veff);
    davidson->randomize(static_cast<unsigned>(par[2]));
    EigenOptions o;
    o.tol = par[0];
    o.max_iter = static_cast<int>(par[1]);
    o.nconv = static_cast<int>(par[3]);
    const EigenResult r = davidson->solve(o);
    const double tail[3] = {static_cast<double>(r.iterations), r.max_residual,
                            orthonormality_error(d, davidson->psi(), static_cast<int>(nks), nbands, basis->npw_pad())};
    std::memcpy(out, davidson->eigenvalues().data(), nks * nbands * 8);
    std::memcpy(static_cast<char*>(out) + nks * nbands * 8, tail, 24);
    ham->set_potential(nullptr);
  } else {
    LDFT_FAIL("unknown test op '" << op << "'");
  }
}

}  // namespace ldft
