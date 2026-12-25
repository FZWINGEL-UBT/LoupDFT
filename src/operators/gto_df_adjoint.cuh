#pragma once
#if !defined(LDFT_HIP)
#include "numerics/ozaki_digits.cuh"
#include "numerics/ozaki_imma.cuh"
#endif

namespace ldft::gto {
namespace {
#if defined(LDFT_OZAKI_IMMA)
// Pack a contiguous AO vector in one warp; use independent scales for
// each (auxiliary,orbital) pair. B and Q have no shared normalization.
template <int MaxK, bool Reverse>
__global__ void panel_rows(const double* x, int k, int kp, int n, int row, int panel, int8_t* d, int* e) {
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32, r = blockIdx.x * 4 + w;
  if (r >= n) return;
  const i64 idx = i64(blockIdx.y) * n + r;
  const double* src = x + i64(blockIdx.y) * panel + i64(r) * row;
  double v[MaxK / 32], mx = 0.;
#pragma unroll
  for (int j = 0; j < MaxK / 32; ++j) {
    const int l = lane + 32 * j;
    v[j] = l < k ? src[l] : 0.;
    mx = fmax(mx, fabs(v[j]));
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) mx = fmax(mx, shfl_xor32(mx, i));
  int power = 0;
  if (mx > 0) frexp(mx, &power);
  if (!lane) e[idx] = power;
  int8_t* dst = d + (idx * 8 + (Reverse ? 7 : 0)) * kp + lane;
#pragma unroll
  for (int j = 0; j < MaxK / 32; ++j)
    if (32 * j < kp) ozaki_store_digits<8>(v[j], power, 8, dst + j * 32, Reverse ? -kp : kp);
}

#endif

// H += sum_P A_P^T Q_P. Both B_P^T = B_P and G_P^T = -G_P give
// exactly the required signs. Use the existing eight-slice register
// kernel on independent P, then fold those partials in order in FP64.
// Even 8 * 768 * 128^2 fits int32. Never extend the arena for this path.
bool panel_adjoint(Device& dev, int n, int o, int np, const double* a, bool giao, const double* q, double* h) {
#if defined(LDFT_OZAKI_IMMA)
  if (n > 768 || n < 128 || np > 65535) return false;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const int kp = (n + 31) / 32 * 32;
  const i64 mn = i64(n) * o, count = i64(n + o) * np;
  const std::size_t need = count * (8LL * kp + 4) + 8 * mn * np + 1536;
  if (need > ar.capacity() - ar.used()) return false;
  auto* digits = ar.alloc<int8_t>(count * 8 * kp);
  auto* e = ar.alloc<int>(count);
  auto* b = digits + i64(n) * np * 8 * kp;
  auto* f = e + i64(n) * np;
  auto* z = ar.alloc<double>(mn * np);
  auto pack = [&]<int K>() {
    panel_rows<K, false><<<dim3((n + 3) / 4, np), 128, 0, dev.stream()>>>(
        a, n, kp, n, giao ? n : n * np, giao ? n * n : n, digits, e);
    panel_rows<K, true><<<dim3((o + 3) / 4, np), 128, 0, dev.stream()>>>(q, n, kp, o, n * np, n, b, f);
  };
  if (n <= 512) pack.template operator()<512>();
  else pack.template operator()<768>();
  LDFT_CUDA(gpuGetLastError());
  const dim3 tiles((n + 31) / 32, (o + 31) / 32, np);
  ozaki_short<8, true><<<tiles, 128, 0, dev.stream()>>>(n, o, kp, digits, b, e, f, 1., 0., z, n);
  LDFT_CUDA(gpuGetLastError());
  parallel_for(dev, mn, [=] __device__(i64 i) {
    double x = h[i];
    for (int p = 0; p < np; ++p) x += z[i + mn * p];
    h[i] = x;
  });
  return true;
#else
  return false;
#endif
}
}  // namespace
}  // namespace ldft::gto
