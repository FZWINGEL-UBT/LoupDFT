#include "numerics/gaunt.hpp"

#include <cmath>

#include "core/error.hpp"
#include "numerics/special.hpp"

namespace ldft {

Gaunt::Gaunt(int lmax) : lmax_(lmax), nlm_((lmax + 1) * (lmax + 1)), nLM_((2 * lmax + 1) * (2 * lmax + 1)) {
  LDFT_REQUIRE(lmax >= 0 && 2 * lmax <= kLMaxAug, "Gaunt coefficients: lmax out of range");
  c_.assign(static_cast<std::size_t>(nLM_) * nlm_ * nlm_, 0.0);
  // Product quadrature, exact for the polynomials involved (degree <= 4 lmax <= 12): Gauss-Legendre in
  // cos(theta), equally spaced points in phi.
  const int nt = 16, np = 32;
  const double pi = 3.14159265358979323846;
  std::vector<double> xs(nt), ws(nt);
  for (int i = 0; i < nt; ++i) {
    double x = std::cos(pi * (i + 0.75) / (nt + 0.5)), dp = 1.0;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0, p1 = x;
      for (int k = 2; k <= nt; ++k) {
        const double pk = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
        p0 = p1;
        p1 = pk;
      }
      dp = nt * (x * p1 - p0) / (x * x - 1.0);
      const double dx = p1 / dp;
      x -= dx;
      if (std::fabs(dx) < 1e-15) break;
    }
    xs[i] = x;
    ws[i] = 2.0 / ((1.0 - x * x) * dp * dp);
  }
  std::vector<double> y(lm_count(2 * lmax));
  for (int i = 0; i < nt; ++i) {
    const double st = std::sqrt(1.0 - xs[i] * xs[i]);
    for (int j = 0; j < np; ++j) {
      const double phi = 2.0 * pi * j / np;
      real_ylm(2 * lmax, st * std::cos(phi), st * std::sin(phi), xs[i], y.data());
      const double w = ws[i] * 2.0 * pi / np;
      for (int LM = 0; LM < nLM_; ++LM)
        for (int a = 0; a < nlm_; ++a)
          for (int b = a; b < nlm_; ++b) c_[(static_cast<std::size_t>(LM) * nlm_ + a) * nlm_ + b] += w * y[LM] * y[a] * y[b];
    }
  }
  // the coefficients are symmetric in the two factors: the other triangle is a copy (exactly symmetric)
  for (int LM = 0; LM < nLM_; ++LM)
    for (int a = 0; a < nlm_; ++a)
      for (int b = a; b < nlm_; ++b) {
        double& v = c_[(static_cast<std::size_t>(LM) * nlm_ + a) * nlm_ + b];
        if (std::fabs(v) < 1e-14) v = 0.0;
        c_[(static_cast<std::size_t>(LM) * nlm_ + b) * nlm_ + a] = v;
      }
}

}  // namespace ldft
