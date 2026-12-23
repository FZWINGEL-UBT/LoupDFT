// Exercise the internal packer without adding a test entry point to libloupdft.
#include "numerics/ozaki.cu"

#include <cassert>
#include <limits>
#include <random>
#include <vector>

namespace oracle {
using namespace ldft;

// Original signed base-128 recurrence. Keep exceptional conversions on device.
__global__ void recurrence(const double* x, int sr, int sl, int n, int k, int kp, const int* e,
                           int s, bool rev, int8_t* out) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n * kp) return;
  const int r = p / kp, l = p % kp;
  double v = ldexp(l < k ? x[r * sr + l * sl] : 0., -e[r]);
  for (int t = 0; t < s; ++t) {
    v *= 128.;
    const int d = static_cast<int>(v);
    v -= d;
    out[(r * s + (rev ? s - 1 - t : t)) * kp + l] = static_cast<int8_t>(d);
  }
}

void digits(Device& dev, int k, bool transposed) {
  constexpr int n = 67;
  const int sr = transposed ? k + 5 : 1, sl = transposed ? 1 : n + 3, kp = (k + 15) / 16 * 16;
  using D = std::numeric_limits<double>;
  std::mt19937_64 rng(773);
  std::vector<double> x(n * sr + k * sl, D::quiet_NaN());
  for (int r = 0; r < n; ++r) for (int j = 0; j < k; ++j) {
    double v = std::uniform_real_distribution<double>(-1, 1)(rng);
    const double sign = j % 2 ? -1. : 1.;
    switch (r) {
      case 0: v = sign * 0.; break;
      case 1: v = sign * (j + 1) * D::denorm_min(); break;
      case 2: v = sign * (j % 3 ? D::denorm_min() : D::max()); break;
      case 3: v = j < 2 ? sign * D::infinity() : v * 1e20; break;
      case 4: v = j % 3 ? D::quiet_NaN() : v; break;
      case 5: v = j ? -std::ldexp(0.5 + (j % 127), -7 * (1 + j % 9)) : 0.75; break;
      default:
        if (r < 16) {
          const double p = std::ldexp(1., (r - 11) * 200);
          v = sign * (j % 3 == 0 ? p : std::nextafter(p, j % 3 == 1 ? 0. : D::infinity()));
        } else v = std::ldexp(v, static_cast<int>(rng() % 2098) - 1074);
    }
    x[r * sr + j * sl] = v;
  }
  auto& ar = dev.arena();
  ArenaScope scope(ar);
  auto a = ar.alloc<double>(x.size());
  dev.upload(a, x.data(), x.size() * sizeof(double));
  int *e = ar.alloc<int>(n), *old = ar.alloc<int>(n);
  row_exponents(dev, a, sr, sl, n, k, e);
  if (transposed) row_exp_warp<<<(n + 7) / 8, 256, 0, dev.stream()>>>(a, sr, n, k, old);
  else row_exp_thread<<<1, 128, 0, dev.stream()>>>(a, sl, n, k, old);
  std::vector<int> ex(n), ref(n);
  dev.download(ex.data(), e, n * sizeof(int));
  dev.download(ref.data(), old, n * sizeof(int));
  assert(ex == ref);
  auto got = ar.alloc<int8_t>(n * kp * 9), want = ar.alloc<int8_t>(n * kp * 9);
  for (int s = 2; s <= 9; ++s) for (bool rev : {false, true}) {
    slices_of(dev, a, sr, sl, n, k, kp, e, s, rev, got);
    recurrence<<<(n * kp + 255) / 256, 256, 0, dev.stream()>>>(a, sr, sl, n, k, kp, old, s, rev, want);
    std::vector<int8_t> u(n * kp * s), v(u.size());
    dev.download(u.data(), got, u.size());
    dev.download(v.data(), want, v.size());
    assert(u == v);
  }
}

// Independent integer oracle for partial tiles, including K tails. Every
// packed row has exponent zero. Check all output and untouched ldc padding.
void product(Device& dev, int rows, int cols, int width, int slices) {
  auto& ar = dev.arena();
  ArenaScope scope(ar);
  std::mt19937_64 rng(8831);
  const int ldc = rows + 3;
  std::vector<double> x((rows + cols) * width);
  std::vector<int8_t> digits(x.size() * slices);
  for (int r = 0; r < rows + cols; ++r) {
    for (int l = 0; l < width; ++l) {
      const int i = r * width + l;
      // The first dot has all +127 digits through slice six. At width
      // 2049, rounding just once after six terms gives the wrong answer.
      double v = l == 0 ? 0.875 : std::uniform_real_distribution<double>(-1, 1)(rng);
      if (r == 0 || r == rows) v = std::nextafter(1., 0.);
      if (r == 1) v = -std::nextafter(1., 0.);
      x[i] = v;
      for (int p = 0; p < slices; ++p) {
        v *= 128.;
        const int d = static_cast<int>(v);
        digits[(r * slices + p) * width + l] = static_cast<int8_t>(d);
        v -= d;
      }
    }
  }
  std::vector<double> got(ldc * cols, 3.);
  auto a = ar.alloc<double>(x.size()), out = ar.alloc<double>(got.size());
  dev.upload(a, x.data(), x.size() * sizeof(double));
  dev.upload(out, got.data(), got.size() * sizeof(double));
  assert(dgemm_ozaki(dev, 'T', 'N', rows, cols, width, -0.5, a, width, a + rows * width, width, 0.25, out, ldc, slices));
  dev.download(got.data(), out, got.size() * sizeof(double));
  for (int j = 0; j < cols; ++j) {
    for (int i = 0; i < rows; ++i) {
      double value = 0.;
      for (int d = 0; d < slices; ++d) {
        int dot = 0;
        for (int p = 0; p <= d; ++p) {
          const auto* left = &digits[(i * slices + p) * width];
          const auto* right = &digits[((j + rows) * slices + d - p) * width];
          for (int l = 0; l < width; ++l) dot += left[l] * right[l];
        }
        value += std::ldexp(double(dot), -7 * (d + 2));
      }
      assert(got[j * ldc + i] == -0.5 * value + 0.75);
    }
    for (int i = rows; i < ldc; ++i) assert(got[j * ldc + i] == 3.);
  }
}

constexpr int m = 257, n = 256, k = 257, ld = m + 3;
void generate(Device& dev, const void* context, int start, int rows, int kp, int s, int8_t* out, int* e) {
  auto a = static_cast<const double*>(context) + start;
  row_exp_thread<<<(rows + 127) / 128, 128, 0, dev.stream()>>>(a, ld, rows, k, e);
  recurrence<<<(rows * kp + 255) / 256, 256, 0, dev.stream()>>>(a, 1, ld, rows, k, kp, e, s, false, out);
}
}  // namespace oracle

int main() {
  using namespace oracle;
  ldft::Device dev(32 << 20);
  for (int s : {6, 7, 8}) product(dev, 129, 131, 193, s);
  product(dev, 129, 131, 769, 7);  // partial long-dot tiles, including K
  for (int width : {2016, 2048, 2049}) product(dev, 193, 3, width, 6);
  for (int s : {7, 8}) {
    product(dev, 67, 35, 65, s);
    product(dev, 35, 21, 1537, s);
  }
  for (int width : {255, 256, 257, 449}) for (bool t : {false, true}) digits(dev, width, t);
  std::vector<double> x(ld * k), material(m * n), generated(m * n);
  for (int i = 0; i < ld * k; ++i) x[i] = std::sin(i + 0.25);
  auto a = dev.arena().alloc<double>(x.size()), out = dev.arena().alloc<double>(m * n);
  dev.upload(a, x.data(), x.size() * sizeof(double));
  for (int s = 2; s <= 9; ++s) {
    assert(ldft::dgemm_ozaki(dev, 'N', 'N', m, n, k, 1., a, ld, a, ld, 0., out, m, s));
    dev.download(material.data(), out, m * n * sizeof(double));
    dev.zero(out, m * n * sizeof(double));
    assert(ldft::ozaki_generated_left(dev, m, n, k, generate, a, a, ld, 0., out, m, s));
    dev.download(generated.data(), out, m * n * sizeof(double));
    assert(material == generated && material[0] != 0.);
    if (s == 7 || s == 8) {
      // Force partial row chunks, including streaming reconstruction on
      // the generated path (272-byte padded K cannot use the fused tile).
      auto& arena = dev.arena();
      ldft::ArenaScope pressure(arena);
      arena.alloc<int8_t>(arena.capacity() - arena.used() - (1 << 20));
      dev.zero(out, m * n * sizeof(double));
      assert(ldft::dgemm_ozaki(dev, 'N', 'N', m, n, k, 1., a, ld, a, ld, 0., out, m, s));
      dev.download(generated.data(), out, m * n * sizeof(double));
      assert(material == generated);
      dev.zero(out, m * n * sizeof(double));
      assert(ldft::ozaki_generated_left(dev, m, n, k, generate, a, a, ld, 0., out, m, s));
      dev.download(generated.data(), out, m * n * sizeof(double));
      assert(material == generated);
    }
  }
}
