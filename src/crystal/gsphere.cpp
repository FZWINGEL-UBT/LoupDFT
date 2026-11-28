#include "crystal/gsphere.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "core/constants.hpp"
#include "core/error.hpp"

namespace ldft {

GSphere enumerate_sphere(const Lattice& lat, const Vec3& k, double q2max) {
  LDFT_REQUIRE(q2max > 0.0, "sphere cutoff must be positive");
  const double qmax = std::sqrt(q2max);
  int lo[3], hi[3];
  for (int i = 0; i < 3; ++i) {
    // (k + m) B . a_i = 2 pi (k_i + m_i), so |k_i + m_i| <= qmax |a_i| / 2 pi
    const double bound = qmax * lat.a_len(i) / kTwoPi;
    lo[i] = static_cast<int>(std::ceil(-bound - k[i] - 1e-9));
    hi[i] = static_cast<int>(std::floor(bound - k[i] + 1e-9));
  }
  struct Item {
    double q2;
    i32 m[3];
    double q[3];
  };
  std::vector<Item> items;
  for (int m1 = lo[0]; m1 <= hi[0]; ++m1)
    for (int m2 = lo[1]; m2 <= hi[1]; ++m2)
      for (int m3 = lo[2]; m3 <= hi[2]; ++m3) {
        const Vec3 q = lat.recip_to_cart({{k[0] + m1, k[1] + m2, k[2] + m3}});
        const double q2 = dot(q, q);
        if (q2 <= q2max) items.push_back({q2, {m1, m2, m3}, {q[0], q[1], q[2]}});
      }
  std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
    if (a.q2 != b.q2) return a.q2 < b.q2;
    if (a.m[0] != b.m[0]) return a.m[0] < b.m[0];
    if (a.m[1] != b.m[1]) return a.m[1] < b.m[1];
    return a.m[2] < b.m[2];
  });
  GSphere s;
  s.miller.reserve(items.size() * 3);
  s.q.reserve(items.size() * 3);
  s.q2.reserve(items.size());
  for (const Item& it : items) {
    s.q2.push_back(it.q2);
    for (int a = 0; a < 3; ++a) {
      s.miller.push_back(it.m[a]);
      s.q.push_back(it.q[a]);
    }
  }
  return s;
}

void recompute_cartesian(GSphere& s, const Lattice& lat, const Vec3& k) {
  for (int i = 0; i < s.n(); ++i) {
    const Vec3 q = lat.recip_to_cart({{k[0] + s.miller[3 * i], k[1] + s.miller[3 * i + 1], k[2] + s.miller[3 * i + 2]}});
    for (int a = 0; a < 3; ++a) s.q[3 * i + a] = q[a];
    s.q2[i] = dot(q, q);
  }
}

int good_fft_order(int n) {
  for (int m = std::max(n, 1);; ++m) {
    int r = m;
    for (int p : {2, 3, 5})
      while (r % p == 0) r /= p;
    if (r == 1) return m;
  }
}

std::array<int, 3> fft_dims_for(const GSphere& s) {
  int mx[3] = {0, 0, 0};
  for (int i = 0; i < s.n(); ++i)
    for (int a = 0; a < 3; ++a) mx[a] = std::max(mx[a], std::abs(s.miller[3 * i + a]));
  return {good_fft_order(2 * mx[0] + 1), good_fft_order(2 * mx[1] + 1), good_fft_order(2 * mx[2] + 1)};
}

void assign_fft_index(GSphere& s, const std::array<int, 3>& d) {
  s.fft_index.resize(s.n());
  for (int i = 0; i < s.n(); ++i) {
    int idx[3];
    for (int a = 0; a < 3; ++a) {
      const int m = s.miller[3 * i + a];
      LDFT_REQUIRE(2 * std::abs(m) < d[a] + (d[a] % 2), "FFT grid " << d[0] << "x" << d[1] << "x" << d[2]
                                                                    << " is too small for the plane-wave sphere");
      idx[a] = ((m % d[a]) + d[a]) % d[a];
    }
    s.fft_index[i] = (idx[0] * d[1] + idx[1]) * d[2] + idx[2];
  }
}

}  // namespace ldft
