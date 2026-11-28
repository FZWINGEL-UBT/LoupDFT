// Layer 4 (solvers): what the SCF loop needs from an iterative eigensolver, in single or double precision.
#pragma once
#include <vector>

#include "core/types.hpp"

namespace ldft {

struct EigenOptions {
  int max_iter = 40;
  double tol = 1e-9;  // residual norm |H x - eps x| per band
  int nconv = 0;      // bands (lowest per channel) that must converge; 0: all
  // Optional weights [nks][nband] in [0, 1] for the convergence test (they replace nconv): the test is
  // max(weight * residual) <= tol. The SCF loop passes the bands' occupations, so that empty bands, which
  // do not enter the density, never hold up a step.
  const std::vector<double>* weights = nullptr;
};

struct EigenResult {
  int iterations = 0;
  double max_residual = 0.0;  // over the nconv lowest bands of every channel
  bool converged = false;
};

template <class R>
class EigensolverT {
 public:
  virtual ~EigensolverT() = default;
  virtual int nband() const = 0;
  // The current vectors x[nks][nband][npw_pad] on the device.
  virtual Cplx<R>* psi() = 0;
  // Eigenvalues of the last solve, eps[nks][nband] on the host (always double).
  virtual const std::vector<double>& eigenvalues() const = 0;
  // Random starting vectors (deterministic for a seed).
  virtual void randomize(unsigned seed) = 0;
  // Improve psi() towards the lowest eigenvectors of the Hamiltonian's current potential.
  virtual EigenResult solve(const EigenOptions& opt) = 0;
  // The Hamiltonian changed in more than its local fields (the atoms moved: other projectors): a solver
  // that carries H psi from one solve to the next must recompute it.
  virtual void hamiltonian_changed() {}
};

using Eigensolver = EigensolverT<double>;

}  // namespace ldft
