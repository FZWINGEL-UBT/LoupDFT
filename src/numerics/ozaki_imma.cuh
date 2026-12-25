// Layer 1: CUDA INT8 products on the signed, oppositely ordered panels of ozaki.cu.
#pragma once

#include <cstdint>

#include "core/gpu_api.hpp"
#include "core/types.hpp"

namespace ldft {
namespace {

__device__ inline void ozaki_store(double x, int power, double alpha, double beta, double& out) {
  const double scaled = power >= -1022 && power <= 1023
                            ? x * __longlong_as_double(static_cast<long long>(1023 + power) << 52)
                            : ldexp(x, power);
  out = beta == 0.0 ? alpha * scaled : alpha * scaled + beta * out;
}

// Fold exact base-128 prefixes before the first binary64 rounding. Even
// INT32_MAX on every diagonal fits in 53 bits through four terms. The fifth
// is also exact for kp <= 2016: its magnitude in units of 2^-42 is bounded
// by kp * 128^6 * (128/127)^2 (allowing -128). Round when adding the
// next term, not later. Only form the six-term integer when it fits i64.
template <int S, class Digit>
__device__ inline double ozaki_fold(Digit dot, bool exact_five) {
  static_assert(S >= 6);
  const i64 prefix = i64(dot(0)) * (1 << 28) + i64(dot(1)) * (1 << 21) +
                     i64(dot(2)) * (1 << 14) + i64(dot(3)) * 128 + dot(4);
  double x = exact_five ? __ll2double_rn(prefix * 128 + dot(5)) * 0x1p-49
                        : __ll2double_rn(prefix) * 0x1p-42 + double(dot(5)) * 0x1p-49;
  double weight = 0x1p-56;
#pragma unroll
  for (int p = 6; p < S; ++p) {
    x += double(dot(p)) * weight;
    weight *= 0x1p-7;
  }
  return x;
}

// nvcc lists targets in ascending order. Keep the vendor path for binaries
// that also have to run on pre-Ampere devices, including forward-JIT PTX.
#define LDFT_FIRST_ARCH_IMPL(first, ...) first
#define LDFT_FIRST_ARCH(...) LDFT_FIRST_ARCH_IMPL(__VA_ARGS__)
#if defined(__CUDA_ARCH_LIST__) && LDFT_FIRST_ARCH(__CUDA_ARCH_LIST__) >= 800
#define LDFT_OZAKI_IMMA 1

// NVIDIA PTX ISA, matrix fragments for mma.m16n8k32 (integer) and ldmatrix.
// Form C^T so consecutive lanes can store pairs along the unit stride of C.
__device__ inline void copy16(unsigned dst, const int8_t* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ inline int4 load_fragment(unsigned addr) {
  int4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

__device__ inline void mma8(int4& v, int4 x, int lo, int hi) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(lo), "r"(hi));
}

// XOR 16-byte segments to give each of eight rows distinct shared banks.
__device__ inline int panel_offset(int row, int k) { return row * 64 + (k ^ ((row / 2 & 3) * 16)); }

// One grid for all slice diagonals. Schedule longest dots first so shorter
// ones can fill the last wave. A partition covers a contiguous subrange of
// the same concatenated, overflow-bounded INT32 dot as the cuBLAS path.
template <int Parts, bool Wide = (Parts == 1), bool Half = false, bool Lower = false>
__global__ void ozaki_planes(int m, int n, int kp, int ld, const int8_t* a, const int8_t* b, int* sum, int lds) {
  static_assert(!Half || Wide);
  if constexpr (Lower) {
    if (blockIdx.x < blockIdx.y) return;
  }
  constexpr int tile = Half ? 64 : Wide ? 128 : 32;
  constexpr int rows = Half ? 32 : Wide ? 64 : 16, cols = Wide ? 32 : 16;
  constexpr int threads = 32 * (tile / rows) * (tile / cols);
  constexpr int bytes = 2 * tile * 64;
  __shared__ __align__(128) int8_t stages[3][bytes];
  const unsigned base = __cvta_generic_to_shared(stages);
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int i0 = blockIdx.x * tile, j0 = blockIdx.y * tile;
  const int i = warp % (tile / cols) * cols, j = warp / (tile / cols) * rows;
  const int digit = blockIdx.z / Parts, part = blockIdx.z % Parts;
  const int count = gridDim.z / Parts - digit, len = count * (kp / Parts);
  a += i0 * ld + part * len;
  b += j0 * ld + digit * kp + part * len;
  sum += ((count - 1) * Parts + part) * lds * ((n + 3) & ~3) + i0 + j0 * lds;

  auto fetch = [&](int stage, int offset) {
#pragma unroll
    for (int u = 0; u < bytes / (threads * 16); ++u) {
      const int r = t / 4 + u * (threads / 4), q = t % 4 * 16;
      const bool left = r >= tile;
      const int row = r % tile;
      const bool valid = (left ? i0 + row < m : j0 + row < n) && offset + q < len;
      // Keep the address independent of the predicate. Zero-byte cp.async
      // fills the destination without reading the out-of-panel address.
      const uintptr_t src = reinterpret_cast<uintptr_t>(left ? a : b) + row * ld + q + offset;
      copy16(base + stage * bytes + panel_offset(r, q), reinterpret_cast<const int8_t*>(src), valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int4 acc[rows / 16][cols / 16][2] = {};
  fetch(0, 0);
  fetch(1, 64);
  int rd = 0, wr = 2;
  for (int k = 0; k < len; k += 64) {
    // The barrier also retires all reads of the stage about to be reused.
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    const unsigned src = base + rd * bytes;
#pragma unroll
    for (int h = 0; h < 64; h += 32) {
      const int q = h + lane / 16 * 16;
      int4 x[rows / 16], y[cols / 16];
#pragma unroll
      for (int u = 0; u < rows / 16; ++u) x[u] = load_fragment(src + panel_offset(j + 16 * u + lane % 16, q));
#pragma unroll
      for (int v = 0; v < cols / 16; ++v) y[v] = load_fragment(src + panel_offset(tile + i + 16 * v + lane % 16, q));
      if (h == 0) fetch(wr, k + 128);
#pragma unroll
      for (int u = 0; u < rows / 16; ++u) {
#pragma unroll
        for (int v = 0; v < cols / 16; ++v) {
          mma8(acc[u][v][0], x[u], y[v].x, y[v].z);
          mma8(acc[u][v][1], x[u], y[v].y, y[v].w);
        }
      }
    }
    rd = rd == 2 ? 0 : rd + 1;
    wr = wr == 2 ? 0 : wr + 1;
  }
  // lds is padded to 16. The unused half of the last pair is never read.
#pragma unroll
  for (int u = 0; u < rows / 16; ++u) {
#pragma unroll
    for (int v = 0; v < cols / 16; ++v) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = i + v * 16 + h * 8 + 2 * (lane % 4), c = j + u * 16 + lane / 4;
        const int4 z = acc[u][v][h];
        if (i0 + r < m && j0 + c < n) *reinterpret_cast<int2*>(sum + r + c * lds) = make_int2(z.x, z.y);
        if (i0 + r < m && j0 + c + 8 < n) *reinterpret_cast<int2*>(sum + r + (c + 8) * lds) = make_int2(z.z, z.w);
      }
    }
  }
}

// Short dots are dominated by output traffic. One warp owns 16 x 16
// outputs, keeps all diagonals in registers, and reuses each 32-wide
// fragment across all digit pairs. Never materialize the INT32 planes.
template <int S, bool Batch = false>
__global__ void ozaki_short(int m, int n, int kp, const int8_t* a, const int8_t* b, const int* e, const int* f,
                            double alpha, double beta, double* c, i64 ldc) {
  if constexpr (Batch) {
    const i64 p = blockIdx.z;
    a += p * m * S * kp;
    b += p * n * S * kp;
    e += p * m;
    f += p * n;
    c += p * ldc * n;
  }
  // Four warps: each pair of lanes loads one 32-byte row per digit.
  constexpr int bytes = 64 * S * 32;
  __shared__ __align__(128) int8_t stages[2][bytes];
  const unsigned base = __cvta_generic_to_shared(stages);
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int i0 = blockIdx.x * 32, j0 = blockIdx.y * 32;
  const int i = warp % 2 * 16, j = warp / 2 * 16;
  const bool left = t >= 64;
  const int row = (left ? i0 : j0) + t / 2 % 32, q = 16 * (t % 2);
  auto fetch = [&](int stage, int k) {
    const bool valid = row < (left ? m : n) && k < kp;
#pragma unroll
    for (int d = 0; d < S; ++d) {
      const i64 offset = (i64(row) * S + d) * kp + k + q;
      copy16(base + stage * bytes + d * 2048 + t * 16, (left ? a : b) + (valid ? offset : 0), valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  fetch(0, 0);
  int4 acc[S][2] = {};
  for (int k = 0; k < kp; k += 32) {
    const int stage = k / 32 & 1;
    fetch(1 - stage, k + 32);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    const unsigned src = base + stage * bytes + 32 * (lane % 16) + lane / 16 * 16;
    int4 x[S];
#pragma unroll
    for (int d = 0; d < S; ++d) x[d] = load_fragment(src + 32 * ((S - 1 - d) * 64 + j));
#pragma unroll
    for (int d = 0; d < S; ++d) {
      const int4 y = load_fragment(src + 32 * (d * 64 + 32 + i));
#pragma unroll
      for (int q = 0; q < S - d; ++q) {
        mma8(acc[q + d][0], x[q], y.x, y.z);
        mma8(acc[q + d][1], x[q], y.y, y.w);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int r = i0 + i + h * 8 + 2 * (lane % 4) + l % 2, col = j0 + j + lane / 4 + l / 2 * 8;
      if (r >= m || col >= n) continue;
      const double value = ozaki_fold<S>([&](int p) {
        const int4 v = acc[p][h];
        return l == 0 ? v.x : l == 1 ? v.y : l == 2 ? v.z : v.w;
      }, true);
      ozaki_store(value, e[r] + f[col], alpha, beta, c[r + col * ldc]);
    }
  }
}
#endif
#undef LDFT_FIRST_ARCH
#undef LDFT_FIRST_ARCH_IMPL

}  // namespace
}  // namespace ldft
