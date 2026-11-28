// Layer 4 (solvers): batched block-Davidson eigensolver for the lowest nband states of every (k, spin)
// channel at once.
//
// Each iteration expands the Ritz vectors X by one block of preconditioned residuals W (orthonormalised
// against X) and solves the 2 nband x 2 nband Rayleigh-Ritz problem of span[X, W]. All channels take the
// same steps with the same shapes, so every product is a strided batched GEMM and every dense
// factorisation a batched one; there is no locking of converged bands.
#pragma once
#include <vector>

#include "core/device.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

using DavidsonOptions = EigenOptions;
using DavidsonResult = EigenResult;

class Davidson : public Eigensolver {
 public:
  Davidson(Device& dev, Hamiltonian& ham, int nband);

  int nband() const override { return nb_; }
  c64* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  // Random starting vectors (deterministic for a seed), damped at high kinetic energy.
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;

 private:
  void rayleigh_ritz_x();  // orthonormal x_, hx_ = H x_ -> Ritz vectors, hx_, eps (no device lambdas inside)
  Device& dev_;
  Hamiltonian& ham_;
  int nb_, nks_, npw_;
  c64 *x_, *hx_, *w_, *hw_, *t1_, *t2_;
  double* d_eps_;  // [nks][nband] on the device
  std::vector<double> eps_;
};

}  // namespace ldft
