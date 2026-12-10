#include "numerics/sketch.hpp"

#include "core/gpu_api.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "core/error.hpp"
#include "core/parallel_for.cuh"

namespace ldft {

template <class R>
void srtt_sketch(Device& dev, const Cplx<R>* x, int m, int n, int batch, int c, bool real_rows, void* y) {
  LDFT_REQUIRE(m > 0 && n > 0 && c > 0 && c <= m, "sketch: needs 0 < c <= m (" << c << ", " << m << ")");
  if (batch == 0) return;
  ScopedTimer timer(dev, "orthonormalise: randomised sketch");
  ArenaScope scope(dev.arena());
  // the random signs and rows (fixed seed, the shape mixed in)
  std::mt19937_64 rng(0x4d52435152ull ^ (static_cast<unsigned long long>(m) << 20) ^ static_cast<unsigned long long>(n));
  std::vector<double> sign(m);
  for (int i = 0; i < m; ++i) sign[i] = (rng() >> 63) ? 1.0 : -1.0;
  std::vector<int> pick(m);
  std::iota(pick.begin(), pick.end(), 0);
  for (int i = 0; i < c; ++i) {
    std::uniform_int_distribution<int> u(i, m - 1);
    std::swap(pick[i], pick[u(rng)]);
  }
  std::sort(pick.begin(), pick.begin() + c);
  double* dsign = dev.arena().alloc<double>(m);
  int* drow = dev.arena().alloc<int>(c);
  dev.upload(dsign, sign.data(), m * sizeof(double));
  dev.upload(drow, pick.data(), c * sizeof(int));

  const i64 ncol = static_cast<i64>(batch) * n;
  const int chunk = static_cast<int>(std::min<i64>(64, ncol));
  c64* t = dev.arena().alloc<c64>(static_cast<i64>(chunk) * m);
  gpufftHandle plan;
  LDFT_LIB("cuFFT", gpufftCreate(&plan));
  LDFT_LIB("cuFFT", gpufftSetAutoAllocation(plan, 0));
  std::size_t work = 0;
  int len[1] = {m};
  int status = gpufftMakePlanMany(plan, 1, len, nullptr, 1, m, nullptr, 1, m, GPUFFT_Z2Z, chunk, &work);
  void* area = status == GPUFFT_SUCCESS ? dev.arena().alloc_bytes(std::max<std::size_t>(work, 256)) : nullptr;
  if (status == GPUFFT_SUCCESS) status = gpufftSetWorkArea(plan, area);
  if (status == GPUFFT_SUCCESS) status = gpufftSetStream(plan, dev.stream());
  const double scale = 1.0 / std::sqrt(static_cast<double>(c));
  for (i64 c0 = 0; c0 < ncol && status == GPUFFT_SUCCESS; c0 += chunk) {
    const i64 nc = std::min<i64>(chunk, ncol - c0);
    const Cplx<R>* src = x + c0 * m;
    const i64 cm = static_cast<i64>(chunk) * m;
    // D x, in double precision (the columns beyond the last are zero)
    parallel_for(dev, cm, [=] __device__(i64 i) {
      const i64 col = i / m;
      if (col < nc) {
        const Cplx<R> v = src[i];
        const double s = dsign[i % m];
        t[i] = c64{s * static_cast<double>(v.re), s * static_cast<double>(v.im)};
      } else {
        t[i] = c64{0.0, 0.0};
      }
    });
    status = gpufftExecZ2Z(plan, reinterpret_cast<gpufftDoubleComplex*>(t), reinterpret_cast<gpufftDoubleComplex*>(t),
                          GPUFFT_FORWARD);
    if (status != GPUFFT_SUCCESS) break;
    // P: the chosen rows, scaled
    if (real_rows) {
      double* out = static_cast<double*>(y) + c0 * 2 * c;
      parallel_for(dev, nc * c, [=] __device__(i64 i) {
        const i64 col = i / c, k = i % c;
        const c64 v = t[col * m + drow[k]];
        out[col * 2 * c + 2 * k] = scale * v.re;
        out[col * 2 * c + 2 * k + 1] = scale * v.im;
      });
    } else {
      c64* out = static_cast<c64*>(y) + c0 * c;
      parallel_for(dev, nc * c, [=] __device__(i64 i) {
        const i64 col = i / c, k = i % c;
        const c64 v = t[col * m + drow[k]];
        out[col * c + k] = c64{scale * v.re, scale * v.im};
      });
    }
  }
  dev.sync();  // the plan and its work area go away with this scope
  gpufftDestroy(plan);
  LDFT_REQUIRE(status == GPUFFT_SUCCESS, "sketch: cuFFT status " << status);
}

template void srtt_sketch<double>(Device&, const c64*, int, int, int, int, bool, void*);
template void srtt_sketch<float>(Device&, const c32*, int, int, int, int, bool, void*);

}  // namespace ldft
