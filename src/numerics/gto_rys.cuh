// Layer 1 (numerics): device evaluation of the tabulated Rys rule (gto_rys.hpp).
#pragma once

#include "core/types.hpp"
#include "numerics/gto_rys.hpp"

namespace ldft::gto {

// Value v of the order-n rule at T: v < n the node x_v, else the weight w_(v - n).
LDFT_HD inline double rys_value(const double* tab, int n, double T, int v) {
  const double* blk = tab + rys_offset(n);
  constexpr int nd = kRysDegree + 1;
  if (T < kRysTMax) {
    int iv = static_cast<int>(T * (1.0 / kRysWidth));
    if (iv >= kRysIntervals) iv = kRysIntervals - 1;
    const double s = 2.0 * (T - kRysWidth * iv) / kRysWidth - 1.0;
    const double* c = blk + (static_cast<long>(iv) * 2 * n + v) * nd;
    // Clenshaw
    double b1 = 0.0, b2 = 0.0;
    for (int k = nd - 1; k >= 1; --k) {
      const double b0 = 2.0 * s * b1 - b2 + c[k];
      b2 = b1;
      b1 = b0;
    }
    return s * b1 - b2 + c[0];
  }
  const double a = blk[static_cast<long>(kRysIntervals) * 2 * n * nd + v];
  return v < n ? a / T : a / sqrt(T);
}

}  // namespace ldft::gto
