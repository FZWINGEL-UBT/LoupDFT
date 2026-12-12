// Layer 5: frozen r2SCAN diagnostic and independent periodic TenXC calculation.
#pragma once
#include "api/system_exx.hpp"

namespace ldft {

struct TenXcBase {
  ExxResult exx;
  double e_x_sr_semilocal, e_c_sr_semilocal;  // unscaled, Ha per input cell
  double e_base;                             // includes half of each SR term
};

TenXcBase periodic_tenxc_base(System& sys);

ExchangeState require_tenxc_state(const System& sys);
struct TenXcResult {
  // Public order in loupdft.h. Publish both arrays only after every energy term succeeds.
  std::array<double, 21> values;
  std::array<int, 8> counts;
};
TenXcResult periodic_tenxc(System& sys, bool bands, int ncore, int max_iter, double etol, double gtol);

}  // namespace ldft
