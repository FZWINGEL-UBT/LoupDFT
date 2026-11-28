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

Smearing smearing_from_name(const std::string& n) {
  if (n == "none" || n == "fixed" || n.empty()) return Smearing::None;
  if (n == "gaussian" || n == "gauss") return Smearing::Gaussian;
  if (n == "fermi-dirac" || n == "fd" || n == "f-d") return Smearing::FermiDirac;
  if (n == "methfessel-paxton" || n == "mp" || n == "m-p") return Smearing::MethfesselPaxton;
  if (n == "marzari-vanderbilt" || n == "mv" || n == "m-v" || n == "cold") return Smearing::MarzariVanderbilt;
  LDFT_FAIL("unknown smearing '" << n << "'");
}

Occupations compute_occupations(const std::vector<double>& eps, const std::vector<double>& kweight, int nspin,
                                int nband, double nelec, Smearing smearing, double width) {
  const int nk = static_cast<int>(kweight.size());
  const int nks = nspin * nk;
  LDFT_REQUIRE(static_cast<int>(eps.size()) == nks * nband, "occupations: eigenvalue array has the wrong size");
  const double g = 2.0 / nspin;
  LDFT_REQUIRE(nelec <= g * nband * nspin + 1e-9, "not enough bands (" << nband << ") for " << nelec << " electrons");
  Occupations o;
  o.occ.assign(eps.size(), 0.0);
  o.dos_weight.assign(eps.size(), 0.0);
  o.nspin_electrons.assign(nspin, 0.0);

  if (smearing == Smearing::None) {
    LDFT_REQUIRE(nspin == 1, "fixed occupations with nspin = 2 are not supported: use a smearing");
    const double nfill = nelec / g;
    const int nocc = static_cast<int>(std::lround(nfill));
    LDFT_REQUIRE(std::fabs(nfill - nocc) < 1e-8, "fixed occupations need an even number of electrons (" << nelec << ")");
    LDFT_REQUIRE(nocc <= nband, "not enough bands for the occupied states");
    double top = -1e300, bottom = 1e300;
    for (int ks = 0; ks < nks; ++ks) {
      for (int b = 0; b < nocc; ++b) {
        o.occ[ks * nband + b] = g;
        top = std::max(top, eps[ks * nband + b]);
      }
      if (nocc < nband) bottom = std::min(bottom, eps[ks * nband + nocc]);
    }
    o.fermi = nocc < nband ? 0.5 * (top + bottom) : top;
  } else {
    LDFT_REQUIRE(width > 0.0, "smearing width must be positive");
    auto count = [&](double mu) {
      double n = 0.0;
      for (int ks = 0; ks < nks; ++ks)
        for (int b = 0; b < nband; ++b) n += kweight[ks % nk] * g * theta(smearing, (mu - eps[ks * nband + b]) / width);
      return n;
    };
    double lo = *std::min_element(eps.begin(), eps.end()) - 10.0 * width;
    double hi = *std::max_element(eps.begin(), eps.end()) + 10.0 * width;
    LDFT_REQUIRE(count(lo) <= nelec && count(hi) >= nelec, "Fermi level not bracketed: add bands");
    // bisection on the bracket: safe for the non-monotonic Methfessel-Paxton and cold smearings
    for (int it = 0; it < 200; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (count(mid) < nelec) lo = mid;
      else hi = mid;
      if (hi - lo < 1e-15 * std::max(1.0, std::fabs(mid))) break;
    }
    o.fermi = 0.5 * (lo + hi);
    for (int ks = 0; ks < nks; ++ks)
      for (int b = 0; b < nband; ++b) {
        const double x = (o.fermi - eps[ks * nband + b]) / width;
        o.occ[ks * nband + b] = g * theta(smearing, x);
        o.dos_weight[ks * nband + b] = g * std::exp(-std::min(200.0, x * x)) / (width * kSqrtPi);
        o.smearing_term += kweight[ks % nk] * g * width * entropy_term(smearing, x);
      }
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
