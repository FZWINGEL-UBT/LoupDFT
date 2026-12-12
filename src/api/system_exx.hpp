// Layer 5: validate the orbital source without performing an exchange pass.
#pragma once
#include <array>

#include "operators/periodic_exchange.hpp"

namespace ldft {
class System;
struct ExchangeState {
  std::array<int, 3> mesh;
  int nocc;
  double gap;
};
ExchangeState require_exchange_state(const System& sys);
std::array<int, 3> uniform_kmesh_shape(const System& sys);
WaveFft& exchange_waves(System& sys);
ExxResult periodic_exx(System& sys, double omega);
}  // namespace ldft
