// Layer 1 (numerics): signed base-128 digit packing shared by dense and grid products.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/gpu_api.hpp"
#include "core/types.hpp"

namespace ldft {

// Pass a fixed S for common slice counts, or S=0 for runtime s (2..9).
template <int S>
__device__ inline void ozaki_store_digits(double v, int scale, int s, int8_t* o, i64 stride) {
  const int ns = S ? S : s;
  const auto raw = static_cast<uint64_t>(__double_as_longlong(v));
  const int ex = (raw >> 52) & 2047;
  // An infinite maximum can also leave finite entries outside the normalized
  // range. Preserve the original device conversions for those entries and NaNs.
  if (ex == 2047 || (ex && ex - 1023 >= scale)) {
    double x = ldexp(v, -scale);
    for (int t = 0; t < ns; ++t) {
      x *= 128.0;
      const int d = static_cast<int>(x);
      x -= d;
      o[t * stride] = static_cast<int8_t>(d);
    }
    return;
  }
  // Successive signed truncations in base 128 are the digits of
  // floor(abs(v) * 2^(7*ns-scale)), with the original sign on each digit.
  // Binary64: v = +/- significand * 2^(max(ex,1)-1075); subnormals have
  // no implicit bit. At most 63 bits survive. A shift right by 53+ is zero.
  const uint64_t significand = (raw & ((1ULL << 52) - 1)) | (ex ? (1ULL << 52) : 0ULL);
  const int shift = 7 * ns + max(ex, 1) - 1075 - scale;
  const uint64_t digits = shift < 0 ? (significand >> min(63, -shift)) : (significand << shift);
  for (int t = 0; t < ns; ++t) {
    const int d = (digits >> (7 * (ns - 1 - t))) & 127;
    o[t * stride] = static_cast<int8_t>(raw >> 63 ? -d : d);
  }
}

}  // namespace ldft
