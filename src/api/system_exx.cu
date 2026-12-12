#include "api/system_exx.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "api/system.hpp"
#include "core/error.hpp"

namespace ldft {
namespace {

// A list, like a generated Monkhorst-Pack grid, must be one translated, complete
// Cartesian mesh modulo reciprocal lattice vectors. A wedge's multiplicities do
// not reconstruct the pair products, even when all weights happen to be equal.
std::array<int, 3> mesh_shape(const System& s) {
  const auto& points = s.basis->kfrac();
  const int nk = s.basis->nk();
  if (s.have_kmesh) {
    LDFT_REQUIRE(static_cast<i64>(s.kmesh[0]) * s.kmesh[1] * s.kmesh[2] == nk,
                 "EXX: need the full k-mesh, not a symmetry-reduced wedge (use symmetry=False)");
    return s.kmesh;
  }
  constexpr double tol = 1e-10;
  std::array<int, 3> shape{};
  std::vector<double> x(nk);
  std::vector<i64> index(nk);
  i64 size = 1;
  for (int a = 0; a < 3; ++a) {
    for (int i = 0; i < nk; ++i) {
      const double d = points[i][a] - points[0][a];
      x[i] = d - std::floor(d + tol);
    }
    std::sort(x.begin(), x.end());
    int n = 1;
    for (int i = 1; i < nk; ++i)
      if (x[i] - x[i - 1] > tol) ++n;
    shape[a] = n;
    size *= n;
    LDFT_REQUIRE(size <= nk, "EXX: incomplete Cartesian k-mesh");
    for (int i = 0; i < nk; ++i) {
      const double u = (points[i][a] - points[0][a]) * n;
      LDFT_REQUIRE(std::abs(u - std::round(u)) <= tol, "EXX: nonuniform k-mesh spacing");
      index[i] = index[i] * n + (std::llround(u) % n + n) % n;
    }
  }
  std::sort(index.begin(), index.end());
  for (int i = 0; i < nk; ++i) {
    LDFT_REQUIRE(index[i] == i, "EXX: duplicate points or incomplete k-mesh");
    LDFT_REQUIRE(std::abs(s.basis->kweight()[i] * nk - 1.) <= tol, "EXX: nonuniform k-mesh weights");
  }
  return shape;
}

}  // namespace

std::array<int, 3> uniform_kmesh_shape(const System& s) {
  return mesh_shape(s);
}

ExchangeState require_exchange_state(const System& s) {
  const ScfResult& r = s.last_scf;
  LDFT_REQUIRE(s.committed() && r.converged && !r.xl_accepted && std::isfinite(r.energy),
               "EXX: need a converged SCF at the current positions");
  LDFT_REQUIRE(!s.comm && !s.kwindows && s.davidson, "EXX: all wavefunctions must be resident on one GPU");
  LDFT_REQUIRE(!s.ultrasoft && !s.paw, "EXX: norm-conserving pseudopotentials only");
  LDFT_REQUIRE(s.params.nspin == 1, "EXX: one spin channel required");
  LDFT_REQUIRE(s.params.scf.smearing == Smearing::None, "EXX: fixed occupations only (no smearing)");
  const int nocc = static_cast<int>(std::lround(s.nelec / 2.));
  LDFT_REQUIRE(nocc > 0 && nocc < s.nbands, "EXX: require occupied and empty bands to determine a gap");
  const auto mesh = mesh_shape(s);
  LDFT_REQUIRE(r.eigenvalues.size() == static_cast<std::size_t>(s.basis->nk()) * s.nbands &&
                   r.occupations.size() == r.eigenvalues.size(),
               "EXX: need all bands and occupations at every k-point");
  double homo = -std::numeric_limits<double>::infinity(), lumo = -homo;
  for (std::size_t i = 0; i < r.eigenvalues.size(); ++i) {
    const bool occupied = i % s.nbands < static_cast<std::size_t>(nocc);
    LDFT_REQUIRE(r.occupations[i] == (occupied ? 2. : 0.), "EXX: need closed-shell fixed occupations");
    const double e = r.eigenvalues[i];
    LDFT_REQUIRE(std::isfinite(e), "EXX: nonfinite band energy");
    if (occupied) homo = std::max(homo, e);
    else lumo = std::min(lumo, e);
  }
  const double gap = lumo - homo;
  // Resolve the gap against the SCF residual and roundoff, not a material-dependent threshold.
  const double residual = std::isfinite(r.final_residual) ? r.final_residual : r.eig_residual;
  const double roundoff = std::numeric_limits<double>::epsilon() * std::max(std::abs(homo), std::abs(lumo));
  LDFT_REQUIRE(std::isfinite(gap) && gap > std::max(residual, roundoff),
               "EXX: no resolved positive indirect gap (" << gap << " Ha, residual " << residual << " Ha)");
  return {mesh, nocc, gap};
}

WaveFft& exchange_waves(System& s) {
  return s.wfft_w ? *s.wfft_w : (s.gamma_real ? *s.wfft_g : *s.wfft);
}

ExxResult periodic_exx(System& s, double omega) {
  LDFT_REQUIRE(std::isfinite(omega) && omega >= 0., "EXX: omega must be finite and nonnegative (1/Bohr)");
  const auto ref = require_exchange_state(s);
  return exchange_energy(*s.dev, exchange_waves(s), *s.basis, s.davidson->psi(), s.nbands, ref.nocc,
                         ref.mesh, omega, ref.gap, s.params.rho_real_fft != 0);
}

}  // namespace ldft
