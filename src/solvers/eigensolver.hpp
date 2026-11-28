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
  // Search directions (the LOBPCG solvers). 0: the residuals are preconditioned with the kinetic energy
  // alone (Teter, Payne and Allan: a function of T / T_band). eta > 0: with the diagonal of the current
  // Hamiltonian between plane waves, d = T (1 + <v_tau>) + <veff> - eps_band, as
  // 1 / [eta + (d + hypot(d, eta)) / 2]: 1 / d far above the band, bounded by 1 / eta near and below it.
  // It follows the zero of energy and the meta-GGA's response to the orbitals' gradients, which the
  // kinetic form does not know (seventh external review, 28 Nov 2026: a quarter fewer H applications on
  // LiF, 13% on Si64). Only the search direction changes; the residual and the stopping tests do not.
  double precond_eta = 0.0;
  // The regulariser follows the band: eta_band = min(precond_eta, precond_ekin * <T>_band) (not below
  // 0.02 Ha); 0: precond_eta for every band. Teter, Payne and Allan's form damps a residual above the
  // band's own kinetic energy, which is what nearly free electrons want: a fixed 0.3 Ha is three times the
  // kinetic energy of a band of lithium and leaves its residuals almost unpreconditioned.
  double precond_ekin = 0.0;
  // The search block of an iteration (the LOBPCG solvers, with weights): false: a preconditioned residual
  // and a conjugate direction for every band. true: only for the bands that still have something to gain,
  // those whose weighted residual is above a fifth of the target and the first two above the occupied
  // ones (directions for a level about to come down); every band stays in the Ritz block and is rotated
  // with it, and any band comes back when its residual does. The empty bands of an insulator then cost no
  // applications of H, no orthonormalisation and no rows of the projected problem (fourth external review,
  // 28 Nov 2026: 13% fewer applications on Si64 and LiF64 at the same step counts; a metal took a step
  // more, so the SCF asks for it with integer occupations only).
  bool shrink = false;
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
