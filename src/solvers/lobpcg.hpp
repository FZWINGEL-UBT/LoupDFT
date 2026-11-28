// Layer 4 (solvers): batched locally optimal block preconditioned conjugate gradient eigensolver
// (three blocks: Ritz vectors X, preconditioned residuals W, conjugate directions P).
//
// Compared with the two-block Davidson step it adds the direction of the previous update, which turns
// steepest-descent convergence into conjugate-gradient convergence where the gap above the block is small.
// H P is kept consistent by applying to it every linear operation applied to P, so an iteration still costs
// one Hamiltonian application per band. If [W, P] becomes numerically dependent the conjugate block is
// dropped for that iteration. All channels take the same steps (batched GEMMs and factorisations).
#pragma once
#include <vector>

#include "core/device.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

class Lobpcg : public Eigensolver {
 public:
  Lobpcg(Device& dev, Hamiltonian& ham, int nband);

  int nband() const override { return nb_; }
  c64* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  void randomize(unsigned seed) override;
  EigenResult solve(const EigenOptions& opt) override;

  // Orthonormalise [W, P] (or W alone) with the same transformation applied to [HW, HP]; false if the
  // block is numerically rank deficient (nothing is changed then). Public: device lambdas.
  bool orthonormalize_wp(bool with_p);

 private:
  Device& dev_;
  Hamiltonian& ham_;
  int nb_, nks_, npw_;
  c64 *x_, *hx_, *w_, *hw_, *p_, *hp_, *t1_, *t2_, *t3_, *t4_;
  double* d_eps_;
  std::vector<double> eps_;
};

}  // namespace ldft
