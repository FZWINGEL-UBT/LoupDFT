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

namespace ldft {

struct DavidsonOptions {
  int max_iter = 40;
  double tol = 1e-9;  // residual norm |H x - eps x| per band
  int nconv = 0;      // bands (lowest per channel) that must converge; 0: all
};

struct DavidsonResult {
  int iterations = 0;
  double max_residual = 0.0;  // over the nconv lowest bands of every channel
  bool converged = false;
};

class Davidson {
 public:
  Davidson(Device& dev, Hamiltonian& ham, int nband);

  int nband() const { return nb_; }
  // The current vectors x[nks][nband][npw_pad] (device). Fill them before the first solve.
  c64* psi() { return x_; }
  const c64* psi() const { return x_; }
  // Eigenvalues of the last solve, eps[nks][nband] on the host.
  const std::vector<double>& eigenvalues() const { return eps_; }

  // Random starting vectors (deterministic for a seed), damped at high kinetic energy.
  void randomize(unsigned seed);

  // Improve psi() towards the lowest eigenvectors of the Hamiltonian's current potential.
  DavidsonResult solve(const DavidsonOptions& opt);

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
