// Layer 3 (operators): Pulay mixing for molecular SCF on one device.
#pragma once
#include <cstddef>

#include "core/device.hpp"

namespace ldft::gto {

class ScfDiis {
 public:
  // The storage scope must outlive the history. n = nao, history >= 1.
  ScfDiis(Device& dev, Arena& storage, int n, int history);
  // Persistent storage including alignment. The tiled Gram reduction uses
  // up to 64 doubles per history slot plus alignment in dev.arena().
  static std::size_t bytes(int n, int history);

  // Full device matrices. Restart forgets the subspace but not the damping
  // reference. Accumulate pairs even before extrapolation is enabled.
  void mix(double* f, const double* residual, bool restart, bool extrapolate, double damping);

 private:
  Device& dev_;
  i64 nn_;
  int history_, count_ = 0, next_ = 0;
  double *focks_, *errors_ = nullptr, *gram_ = nullptr, *work_ = nullptr;
};

}  // namespace ldft::gto
