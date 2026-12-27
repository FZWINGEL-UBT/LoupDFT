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

// Single-precision evaluation from a float copy of the Rys table (for screened / early-SCF 3c J).
LDFT_HD inline float rys_value_f32(const float* tab, int n, float T, int v) {
  const float* blk = tab + rys_offset(n);
  constexpr int nd = kRysDegree + 1;
  if (T < static_cast<float>(kRysTMax)) {
    int iv = static_cast<int>(T * (1.0f / static_cast<float>(kRysWidth)));
    if (iv >= kRysIntervals) iv = kRysIntervals - 1;
    const float s = 2.0f * (T - static_cast<float>(kRysWidth) * iv) * (1.0f / static_cast<float>(kRysWidth)) - 1.0f;
    const float* c = blk + (static_cast<long>(iv) * 2 * n + v) * nd;
    float b1 = 0.0f, b2 = 0.0f;
    for (int k = nd - 1; k >= 1; --k) {
      const float b0 = 2.0f * s * b1 - b2 + c[k];
      b2 = b1;
      b1 = b0;
    }
    return s * b1 - b2 + c[0];
  }
  const float a = blk[static_cast<long>(kRysIntervals) * 2 * n * nd + v];
  return v < n ? a / T : a / sqrtf(T);
}

// Single-precision Clenshaw evaluation reading directly from the existing FP64 Rys table (no extra table).
LDFT_HD inline float rys_value_d2f(const double* tab, int n, float T, int v) {
  const double* blk = tab + rys_offset(n);
  constexpr int nd = kRysDegree + 1;
  if (T < static_cast<float>(kRysTMax)) {
    int iv = static_cast<int>(T * (1.0f / static_cast<float>(kRysWidth)));
    if (iv >= kRysIntervals) iv = kRysIntervals - 1;
    const float s = 2.0f * (T - static_cast<float>(kRysWidth) * iv) * (1.0f / static_cast<float>(kRysWidth)) - 1.0f;
    const double* c = blk + (static_cast<long>(iv) * 2 * n + v) * nd;
    float b1 = 0.0f, b2 = 0.0f;
    for (int k = nd - 1; k >= 1; --k) {
      const float b0 = fmaf(2.0f * s, b1, static_cast<float>(c[k]) - b2);
      b2 = b1;
      b1 = b0;
    }
    return fmaf(s, b1, static_cast<float>(c[0]) - b2);
  }
  const float a = static_cast<float>(blk[static_cast<long>(kRysIntervals) * 2 * n * nd + v]);
  return v < n ? a / T : a * rsqrtf(T);
}

}  // namespace ldft::gto
