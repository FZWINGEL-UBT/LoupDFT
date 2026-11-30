// Layer 4 (solvers): Chebyshev-filtered subspace iteration, batched over the (k, spin) channels.
//
// One iteration filters the block with a degree-m Chebyshev polynomial of H that damps the spectrum above
// the wanted bands (scaled three-term recurrence of Zhou and Saad), orthonormalises it once and does one
// nband x nband Rayleigh-Ritz step. The polynomial sweep is back-to-back H applications with no
// factorisation or host round trip in between. Bounds per channel: the upper end of the spectrum from a
// few Lanczos steps, the lower filter edge from the highest Ritz value of the block.
// Degree 0: adaptive. Each iteration takes the degree that would bring the slowest wanted band still above
// the tolerance down to it: a band at t = (eps - c) / e (|t| > 1 below the damped interval) gains
// |t| + sqrt(t^2 - 1) a degree against the interval, so it needs log(residual / tol) / log of that
// (Zhou and Saad; ChASE takes the same estimate per vector). Between kMinDegree and kMaxDegree.
// With an overlap operator (ultrasoft and PAW data sets) the filter is a polynomial of S^-1 H, which is
// self-adjoint in the S inner product (S^-1 by Woodbury, Hamiltonian::apply_s_inv); the Rayleigh-Ritz step
// orthonormalises plainly first (the filtered block is ill-conditioned), then in the S metric, and the
// Lanczos bounds run in the S inner product. One more block (S x).
// Real wavefunctions at Gamma (a Hamiltonian on the half sphere): the block products are real GEMMs
// (wave_gemm) and the Rayleigh-Ritz problem is real symmetric.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

class Chefsi : public Eigensolver {
 public:
  Chefsi(Device& dev, Hamiltonian& ham, int nband, int degree);

  int nband() const override { return nb_; }
  c64* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;

  static constexpr int kMinDegree = 4, kMaxDegree = 40;
  int degree() const { return degree_; }  // 0: adaptive
  int last_degree() const { return last_degree_; }  // of the last filter applied
  // Upper bounds of the spectrum per channel from `steps` Lanczos iterations (public: device lambdas).
  std::vector<double> upper_bounds(int steps, unsigned seed);

 private:
  Device& dev_;
  Hamiltonian& ham_;
  int nb_, nks_, npw_, degree_;
  int last_degree_ = 0;
  c64 *x_, *y_, *z_, *hx_;
  c64* sx_ = nullptr;  // S x, with an overlap operator
  bool ov_ = false;
  bool real_ = false;  // real wavefunctions at Gamma (the Hamiltonian's basis is a half sphere)
  double* d_eps_;
  std::vector<double> eps_;
  bool have_ritz_ = false;
};

}  // namespace ldft
