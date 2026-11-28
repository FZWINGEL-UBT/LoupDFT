// Layer 5 (api): operator-level test entry of a system (System::test_op).
#include <cstring>

#include "api/system.hpp"
#include "core/error.hpp"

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
  } else {
    LDFT_FAIL("unknown test op '" << op << "'");
  }
}

}  // namespace ldft
