#include "solvers/occupations.hpp"

#include <algorithm>
#include <cmath>

#include "core/constants.hpp"
#include "core/error.hpp"

namespace ldft {
namespace {

const double kSqrtPi = std::sqrt(kPi);

double theta(Smearing s, double x) {
  switch (s) {
    case Smearing::Gaussian: return 0.5 * std::erfc(-x);
    case Smearing::FermiDirac:
      if (x > 200.0) return 1.0;
      if (x < -200.0) return 0.0;
      return 1.0 / (1.0 + std::exp(-x));
    case Smearing::MethfesselPaxton: return 0.5 * std::erfc(-x) + x * std::exp(-std::min(200.0, x * x)) / (2.0 * kSqrtPi);
    case Smearing::MarzariVanderbilt: {
      const double xp = x - 1.0 / std::sqrt(2.0);
      return 0.5 * std::erf(xp) + std::exp(-std::min(200.0, xp * xp)) / std::sqrt(kTwoPi) + 0.5;
    }
    default: return x >= 0.0 ? 1.0 : 0.0;
  }
}

double entropy_term(Smearing s, double x) {
  switch (s) {
    case Smearing::Gaussian: return -std::exp(-std::min(200.0, x * x)) / (2.0 * kSqrtPi);
    case Smearing::FermiDirac: {
      if (std::fabs(x) > 36.0) return 0.0;
      const double f = 1.0 / (1.0 + std::exp(-x));
      return f * std::log(f) + (1.0 - f) * std::log(1.0 - f);
    }
    case Smearing::MethfesselPaxton: return (x * x - 0.5) * std::exp(-std::min(200.0, x * x)) / (2.0 * kSqrtPi);
    case Smearing::MarzariVanderbilt: {
      const double xp = x - 1.0 / std::sqrt(2.0);
      return xp * std::exp(-std::min(200.0, xp * xp)) / std::sqrt(kTwoPi);
    }
    default: return 0.0;
  }
}

}  // namespace

double smearing_theta_derivative(Smearing s, double x) {
  const double h = 1e-5;
  return (theta(s, x + h) - theta(s, x - h)) / (2.0 * h);
}

Smearing smearing_from_name(const std::string& n) {
  if (n == "none" || n == "fixed" || n.empty()) return Smearing::None;
  if (n == "gaussian" || n == "gauss") return Smearing::Gaussian;
  if (n == "fermi-dirac" || n == "fd" || n == "f-d") return Smearing::FermiDirac;
  if (n == "methfessel-paxton" || n == "mp" || n == "m-p") return Smearing::MethfesselPaxton;
  if (n == "marzari-vanderbilt" || n == "mv" || n == "m-v" || n == "cold") return Smearing::MarzariVanderbilt;
  LDFT_FAIL("unknown smearing '" << n << "'");
}

Occupations compute_occupations(const std::vector<double>& eps, const std::vector<double>& kweight, int nspin,
                                int nband, double nelec, Smearing smearing, double width, double moment) {
  const int nk = static_cast<int>(kweight.size());
  const int nks = nspin * nk;
  LDFT_REQUIRE(static_cast<int>(eps.size()) == nks * nband, "occupations: eigenvalue array has the wrong size");
  const double g = 2.0 / nspin;
  LDFT_REQUIRE(nelec <= g * nband * nspin + 1e-9, "not enough bands (" << nband << ") for " << nelec << " electrons");
  const bool fixed_moment = nspin == 2 && std::isfinite(moment);
  LDFT_REQUIRE(smearing != Smearing::None || nspin == 1 || fixed_moment,
               "fixed occupations with nspin = 2 need a fixed total moment (fixed_moment), or use a smearing");
  Occupations o;
  o.occ.assign(eps.size(), 0.0);
  o.dos_weight.assign(eps.size(), 0.0);
  o.nspin_electrons.assign(nspin, 0.0);
  if (smearing != Smearing::None) LDFT_REQUIRE(width > 0.0, "smearing width must be positive");

  // The channels [ks0, ks1) filled with ne electrons; returns their Fermi level.
  auto fill = [&](int ks0, int ks1, double ne) {
    if (smearing == Smearing::None) {
      const double nfill = ne / g;
      const int nocc = static_cast<int>(std::lround(nfill));
      LDFT_REQUIRE(std::fabs(nfill - nocc) < 1e-8 && nocc >= 0,
                   (fixed_moment ? "fixed occupations need a whole number of electrons in each spin channel ("
                                 : "fixed occupations need an even number of electrons (")
                       << (fixed_moment ? ne : nelec) << ")");
      LDFT_REQUIRE(nocc <= nband, "not enough bands for the occupied states");
      double top = -1e300, bottom = 1e300;
      for (int ks = ks0; ks < ks1; ++ks) {
        for (int b = 0; b < nocc; ++b) {
          o.occ[ks * nband + b] = g;
          top = std::max(top, eps[ks * nband + b]);
        }
        if (nocc < nband) bottom = std::min(bottom, eps[ks * nband + nocc]);
      }
      if (nocc == 0) return bottom;
      return nocc < nband ? 0.5 * (top + bottom) : top;
    }
    auto count_with = [&](Smearing sm, double mu) {
      double n = 0.0;
      for (int ks = ks0; ks < ks1; ++ks)
        for (int b = 0; b < nband; ++b) n += kweight[ks % nk] * g * theta(sm, (mu - eps[ks * nband + b]) / width);
      return n;
    };
    auto bisect = [&](Smearing sm, double lo, double hi) {
      for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (count_with(sm, mid) < ne) lo = mid;
        else hi = mid;
        if (hi - lo < 1e-15 * std::max(1.0, std::fabs(mid))) break;
      }
      return 0.5 * (lo + hi);
    };
    const auto lo_it = std::min_element(eps.begin() + static_cast<std::ptrdiff_t>(ks0) * nband,
                                        eps.begin() + static_cast<std::ptrdiff_t>(ks1) * nband);
    const auto hi_it = std::max_element(eps.begin() + static_cast<std::ptrdiff_t>(ks0) * nband,
                                        eps.begin() + static_cast<std::ptrdiff_t>(ks1) * nband);
    const double emin = *lo_it - 10.0 * width;
    const double emax = *hi_it + 10.0 * width;
    // A monotone smearing has one Fermi level. The electron count of the Methfessel-Paxton and cold
    // smearings is not monotone in mu and can have several roots; a bisection over the whole spectrum then
    // lands on one that depends on where empty levels happen to lie (review of 28 Nov 2026; dos Santos and
    // Marzari 2023). Take the root nearest to the Gaussian Fermi level of the same width instead.
    const bool monotone = smearing == Smearing::Gaussian || smearing == Smearing::FermiDirac;
    const Smearing first = monotone ? smearing : Smearing::Gaussian;
    LDFT_REQUIRE(count_with(first, emin) <= ne && count_with(first, emax) >= ne,
                 "Fermi level not bracketed: add bands");
    double mu = bisect(first, emin, emax);
    if (!monotone) {
      const double f0 = count_with(smearing, mu) - ne;
      if (f0 != 0.0) {
        // step outwards from the Gaussian level until the count crosses the electron number
        const double step = 0.125 * width;
        bool found = false;
        for (int i = 1; i <= 4000 && !found; ++i)
          for (int side = 0; side < 2 && !found; ++side) {
            const double x = mu + (side == 0 ? -1.0 : 1.0) * i * step;
            const double fx = count_with(smearing, x) - ne;
            if ((fx > 0.0) != (f0 > 0.0) || fx == 0.0) {
              // the crossing lies in the last step on this side
              const double inner = x - (side == 0 ? -1.0 : 1.0) * step;
              const double lo = fx < 0.0 ? x : inner, hi = fx < 0.0 ? inner : x;
              double a = lo, b = hi;
              for (int it = 0; it < 200; ++it) {
                const double mid = 0.5 * (a + b);
                if (count_with(smearing, mid) < ne) a = mid;
                else b = mid;
                if (std::fabs(b - a) < 1e-15 * std::max(1.0, std::fabs(mid))) break;
              }
              mu = 0.5 * (a + b);
              found = true;
            }
          }
        LDFT_REQUIRE(found, "Fermi level not found near the Gaussian estimate: add bands");
      }
    }
    for (int ks = ks0; ks < ks1; ++ks)
      for (int b = 0; b < nband; ++b) {
        const double x = (mu - eps[ks * nband + b]) / width;
        o.occ[ks * nband + b] = g * theta(smearing, x);
        o.dos_weight[ks * nband + b] = g * std::exp(-std::min(200.0, x * x)) / (width * kSqrtPi);
        o.smearing_term += kweight[ks % nk] * g * width * entropy_term(smearing, x);
      }
    return mu;
  };

  if (fixed_moment) {
    // each spin channel with its own electron count and Fermi level (QE: tot_magnetization)
    const double nup = 0.5 * (nelec + moment), ndn = 0.5 * (nelec - moment);
    LDFT_REQUIRE(nup >= -1e-9 && ndn >= -1e-9, "fixed_moment " << moment << " exceeds the " << nelec << " electrons");
    o.fermi_spin = {fill(0, nk, std::max(0.0, nup)), fill(nk, nks, std::max(0.0, ndn))};
    o.fermi = 0.5 * (o.fermi_spin[0] + o.fermi_spin[1]);
  } else {
    o.fermi = fill(0, nks, nelec);
  }
  for (int ks = 0; ks < nks; ++ks)
    for (int b = 0; b < nband; ++b) {
      const double w = kweight[ks % nk] * o.occ[ks * nband + b];
      o.band_energy += w * eps[ks * nband + b];
      o.nspin_electrons[ks / nk] += w;
    }
  return o;
}

}  // namespace ldft
