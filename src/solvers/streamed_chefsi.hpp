// Layer 4: a single (k, spin) channel of a host-backed, full-complex NC calculation.
// The caller selects the basis window, potential and projector couplings before each solve.
// Only X persists in the arena. There is no Ritz or Hamiltonian-image cache across channels.
#pragma once
#include <cstddef>
#include <vector>

#include "core/device.hpp"
#include "operators/hamiltonian.hpp"
#include "solvers/eigensolver.hpp"

namespace ldft {

class StreamedChefsi final : public Eigensolver {
 public:
  // degree 0: adaptive. Even fixed degrees are limited when a single sweep would lose rank.
  StreamedChefsi(Device& dev, Hamiltonian& ham, int nband, int band_tile = 64, int degree = 0);
  // X and peak solver scratch, including the dense eigensolve. Add Hamiltonian/FFT scratch separately;
  // backend-managed storage (e.g. the rocBLAS handle's own pool) is outside the arena.
  static std::size_t arena_bytes(int npw_pad, int nband, int band_tile);

  int nband() const override { return nb_; }
  c64* psi() override { return x_; }
  const std::vector<double>& eigenvalues() const override { return eps_; }
  // The caller supplies a rank-independent seed for this global (k, spin) channel.
  void randomize(unsigned seed) override;
  bool vectors_changed() override;
  // In-place Cholesky QR with reorthogonalisation. For the output residual check, also report
  // max |(X^H X - I)_ij| before the first pass, without forming a second Gram matrix.
  void orthonormalize(double* initial_error = nullptr);
  EigenResult solve(const EigenOptions& opt) override;

 private:
  Device& dev_;
  Hamiltonian& ham_;
  int nb_, npw_, tile_, degree_;
  c64* x_;
  std::vector<double> eps_;
};

}  // namespace ldft
