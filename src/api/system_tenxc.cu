#include "api/system_tenxc.hpp"

#include <cmath>

#include "api/periodic_gks.hpp"
#include "api/periodic_gks_pw.hpp"
#include "api/system.hpp"
#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "derived/periodic_response.hpp"
#include "operators/xc_functional.hpp"
#include "operators/xc_sr.hpp"

namespace ldft {

namespace {
constexpr double mu = .42;  // Bohr^-1, plans/tenxc-v3.md section 2

void require_model(const System& s) {
  LDFT_REQUIRE(s.committed() && s.xc_id == kXcR2scan, "TenXC requires periodic r2SCAN orbitals");
  LDFT_REQUIRE(!s.hubbard, "TenXC does not support Hubbard U");
  LDFT_REQUIRE(!s.ions->has_core(), "TenXC does not support NLCC");
}
}  // namespace

ExchangeState require_tenxc_state(const System& s) {
  require_model(s);
  LDFT_REQUIRE(!s.rs_proj, "TenXC requires reciprocal-space projectors");
  return require_exchange_state(s);
}

TenXcResult periodic_tenxc(System& s, bool bands, int ncore, int max_iter, double etol, double gtol) {
  LDFT_REQUIRE(max_iter > 0 && std::isfinite(etol) && etol > 0. && std::isfinite(gtol) && gtol > 0.,
               "TenXC: max_iter and finite etol, gtol must be positive");
  const auto ref = require_tenxc_state(s);
  LDFT_REQUIRE(ncore >= 0 && ncore < ref.nocc, "TenXC: ncore must leave at least one active occupied band");

  // Keep the accepted r2SCAN state intact. The solve and response share only these
  // canonical columns, in the parent's (possibly real Gamma) wave layout.
  Device& dev = *s.dev;
  WaveFft& wave = exchange_waves(s);
  const auto& pw = wave.basis();
  const int nk = pw.nk(), nb = s.nbands;
  Arena& a = dev.arena();
  ArenaScope scope(a);
  const i64 columns = static_cast<i64>(nk) * nb;
  LDFT_REQUIRE(columns <= static_cast<i64>((a.capacity() - a.used()) / sizeof(c64) / pw.npw_pad()),
               "TenXC: insufficient arena for the orbital copy; increase arena_mb");
  c64* psi = a.alloc<c64>(columns * pw.npw_pad());
  require_response_size(dev, pw, nb, ref.nocc, ncore);
  const auto solve = bands ? periodic_gks : periodic_gks_pw;
  const auto g = solve(s, psi, ref.mesh, ref.nocc, max_iter, etol, gtol);
  const auto r = periodic_response(dev, wave, *s.basis, psi, g.energies.data(), nb, ref.nocc, ncore, mu, ref.mesh);

  // The target singles use the entire occupied block. Only the two response
  // terms freeze ncore. Subtract the LR square, not the LR amplitude: retain
  // the short-/long-range OS cross term of the unscreened section 2 model.
  const double sr_os = .5 * (r.os_full - r.os_lr);
  const double total = g.e_base + g.e_c_rse + r.drpa + sr_os;
  TenXcResult result{{g.e_one, g.e_hartree, g.e_ewald, g.e_x_lr, g.e_x_sr,
                      g.e_x_sr_semilocal, g.e_c_sr_semilocal, g.e_scf, g.e_base, g.e_c_rse,
                      r.drpa, r.os_full, r.os_lr, sr_os, total, g.gap, g.last_de, g.residual,
                      g.outside_residual, g.full_residual, g.virtual_residual},
                     {g.iterations, nk, nb, ref.nocc, ncore, r.ntrans, r.nq, r.ngmax}};
  for (double v : result.values) LDFT_REQUIRE(std::isfinite(v), "TenXC: nonfinite energy or diagnostic");
  return result;
}

TenXcBase periodic_tenxc_base(System& s) {
  require_model(s);

  // periodic_exx validates the current converged, spin-paired, gapped NC state. No second solve,
  // exchange pass or cache: the occupied waves and the SCF energy all belong to this same state.
  const auto exx = periodic_exx(s, mu);
  const double* rho = s.scf_driver->rho();
  const double* tau = s.scf_driver->tau();
  // Both outputs live on the density grid, including at real Gamma and with a smaller orbital grid.
  // Use the same reciprocal sphere and gradient as XcGrid, without altering any potential.
  Device& dev = *s.dev;
  ArenaScope scope(dev.arena());
  RhoGrid& grid = *s.grid;
  const i64 n = grid.nfft();
  double* grad = dev.arena().alloc<double>(3 * n);
  c64* rg = dev.arena().alloc<c64>(grid.ng());
  grid.r_to_g(rho, rg);
  grid.grad_g_to_r(rg, grad);

  // HJS hole attenuation (Henderson et al., JCP 128, 194105 (2008)) applied to r2SCAN
  // (Furness et al., JPCL 11, 8208 (2020)); correlation uses the same fitted UEG factor
  // and PW92 Table I (PRB 45, 13244 (1992)) as the molecular target, not a periodic RPA solve.
  const auto sr = reduce_sum<2>(dev, n, [=] __device__(i64 i, double* acc) {
    const double x = grad[i], y = grad[n + i], z = grad[2 * n + i];
    const double sigma = x * x + y * y + z * z;
    double ex, ec, dr, ds, dt;
    gto::xcg_sr_r2scan_x(rho[i], sigma, tau[i], mu, ex, dr, ds, dt);
    gto::xcg_sr_r2scan_c(rho[i], sigma, tau[i], mu, 1., ec, dr, ds, dt);
    acc[0] += ex;
    acc[1] += ec;
  });
  const double dv = s.lat.volume() / static_cast<double>(n);
  const double x = sr[0] * dv, c = sr[1] * dv;
  const double base = s.last_scf.energy - s.last_scf.e_xc + exx.e_x_lr + .5 * (exx.e_x_sr + x + c);
  LDFT_REQUIRE(std::isfinite(base), "TenXC base: nonfinite energy");
  return {exx, x, c, base};
}

}  // namespace ldft
