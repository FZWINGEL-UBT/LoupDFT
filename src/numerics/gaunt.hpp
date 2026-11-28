// Layer 1 (numerics): Gaunt coefficients of the real spherical harmonics,
//   c(LM; lm1, lm2) = int Y_LM Y_lm1 Y_lm2 dOmega,   so that   Y_lm1 Y_lm2 = sum_LM c(LM; lm1, lm2) Y_LM.
// Used for augmentation charges (products of two projector channels, l1, l2 <= 3, hence L <= 6).
#pragma once
#include <vector>

namespace ldft {

class Gaunt {
 public:
  // l1, l2 <= lmax; L <= 2 lmax (at most 6).
  explicit Gaunt(int lmax);

  int lmax() const { return lmax_; }
  int nlm() const { return nlm_; }      // (lmax + 1)^2
  int nLM() const { return nLM_; }      // (2 lmax + 1)^2
  // indices are lm_index values
  double operator()(int LM, int lm1, int lm2) const { return c_[(static_cast<std::size_t>(LM) * nlm_ + lm1) * nlm_ + lm2]; }
  const std::vector<double>& table() const { return c_; }  // [nLM][nlm][nlm]

 private:
  int lmax_, nlm_, nLM_;
  std::vector<double> c_;
};

}  // namespace ldft
