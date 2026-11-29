#include "crystal/gsphere.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "core/constants.hpp"
#include "core/error.hpp"

namespace ldft {

namespace {

// The box of integer m around the sphere |(k + m) B|^2 <= q2max: (k + m) B . a_i = 2 pi (k_i + m_i), so
// |k_i + m_i| <= qmax |a_i| / 2 pi.
void sphere_box(const Lattice& lat, const Vec3& k, double q2max, int lo[3], int hi[3]) {
  const double qmax = std::sqrt(q2max);
  for (int i = 0; i < 3; ++i) {
    const double bound = qmax * lat.a_len(i) / kTwoPi;
    lo[i] = static_cast<int>(std::ceil(-bound - k[i] - 1e-9));
    hi[i] = static_cast<int>(std::floor(bound - k[i] + 1e-9));
  }
}

// Miller indices packed so that the integer order is the lexicographic order of (m1, m2, m3).
constexpr int kPackBits = 21;
constexpr i64 kPackOffset = i64(1) << (kPackBits - 1);
inline i64 pack_miller(int m1, int m2, int m3) {
  return ((m1 + kPackOffset) << (2 * kPackBits)) | ((m2 + kPackOffset) << kPackBits) | (m3 + kPackOffset);
}
inline int unpack_miller(i64 key, int axis) {
  const int shift = (2 - axis) * kPackBits;
  return static_cast<int>(((key >> shift) & ((i64(1) << kPackBits) - 1)) - kPackOffset);
}

}  // namespace

GSphere enumerate_sphere(const Lattice& lat, const Vec3& k, double q2max) {
  LDFT_REQUIRE(q2max > 0.0, "sphere cutoff must be positive");
  int lo[3], hi[3];
  sphere_box(lat, k, q2max, lo, hi);
  for (int i = 0; i < 3; ++i)
    LDFT_REQUIRE(lo[i] > -kPackOffset && hi[i] < kPackOffset, "plane-wave sphere too large");
  // (|q|^2, packed Miller index), sixteen bytes a plane wave; q is recomputed afterwards, as the same product.
  // The loops make the packed indices in increasing order, so a stable sort by |q|^2 gives the order of
  // sorting the pairs: by |q|^2, ties by (m1, m2, m3).
  using Item = std::pair<double, i64>;
  std::vector<Item> found;
  found.reserve(static_cast<std::size_t>(0.55 * (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)) + 16);
  for (int m1 = lo[0]; m1 <= hi[0]; ++m1)
    for (int m2 = lo[1]; m2 <= hi[1]; ++m2)
      for (int m3 = lo[2]; m3 <= hi[2]; ++m3) {
        const Vec3 q = lat.recip_to_cart({{k[0] + m1, k[1] + m2, k[2] + m3}});
        const double q2 = dot(q, q);
        if (q2 <= q2max) found.emplace_back(q2, pack_miller(m1, m2, m3));
      }
  // Counting sort into about one bucket a plane wave by t = |q|^3, which a sphere fills uniformly (t is a
  // non-decreasing function of |q|^2 in floating point: sqrt and the product are correctly rounded), then the
  // few in each bucket by insertion. The full sort of the pairs took most of the time of building the density
  // sphere (5.5 of 6 ms for 78 000 plane waves).
  const std::size_t n = found.size();
  std::vector<Item> items(n);
  if (n > 0) {
    const double tmax = q2max * std::sqrt(q2max);
    const std::size_t nb = n;
    auto bucket = [&](double q2) {
      const double f = q2 * std::sqrt(q2) / tmax * static_cast<double>(nb);
      return std::min(nb - 1, static_cast<std::size_t>(f));
    };
    std::vector<std::size_t> start(nb + 1, 0);
    for (const Item& it : found) ++start[bucket(it.first) + 1];
    for (std::size_t b = 0; b < nb; ++b) start[b + 1] += start[b];
    std::vector<std::size_t> fill(start.begin(), start.end() - 1);
    for (const Item& it : found) items[fill[bucket(it.first)]++] = it;
    for (std::size_t b = 0; b < nb; ++b) {
      Item* first = items.data() + start[b];
      Item* last = items.data() + start[b + 1];
      if (last - first > 32) {
        std::sort(first, last);
        continue;
      }
      for (Item* i = first + 1; i < last; ++i) {
        const Item v = *i;
        Item* j = i;
        for (; j > first && v < *(j - 1); --j) *j = *(j - 1);
        *j = v;
      }
    }
  }
  GSphere s;
  s.miller.resize(n * 3);
  s.q.resize(n * 3);
  s.q2.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const int m[3] = {unpack_miller(items[i].second, 0), unpack_miller(items[i].second, 1),
                      unpack_miller(items[i].second, 2)};
    const Vec3 q = lat.recip_to_cart({{k[0] + m[0], k[1] + m[1], k[2] + m[2]}});
    s.q2[i] = items[i].first;
    for (int a = 0; a < 3; ++a) {
      s.miller[3 * i + a] = m[a];
      s.q[3 * i + a] = q[a];
    }
  }
  return s;
}

std::array<int, 3> fft_dims_for(const Lattice& lat, double q2max) {
  LDFT_REQUIRE(q2max > 0.0, "sphere cutoff must be positive");
  int lo[3], hi[3];
  sphere_box(lat, {{0.0, 0.0, 0.0}}, q2max, lo, hi);
  int mx[3] = {0, 0, 0};
  for (int m1 = lo[0]; m1 <= hi[0]; ++m1)
    for (int m2 = lo[1]; m2 <= hi[1]; ++m2)
      for (int m3 = lo[2]; m3 <= hi[2]; ++m3) {
        const Vec3 q = lat.recip_to_cart({{static_cast<double>(m1), static_cast<double>(m2), static_cast<double>(m3)}});
        if (dot(q, q) <= q2max) {
          mx[0] = std::max(mx[0], std::abs(m1));
          mx[1] = std::max(mx[1], std::abs(m2));
          mx[2] = std::max(mx[2], std::abs(m3));
        }
      }
  return {good_fft_order(2 * mx[0] + 1), good_fft_order(2 * mx[1] + 1), good_fft_order(2 * mx[2] + 1)};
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
      idx[a] = m < 0 ? m + d[a] : m;
    }
    s.fft_index[i] = (idx[0] * d[1] + idx[1]) * d[2] + idx[2];
  }
}

}  // namespace ldft
