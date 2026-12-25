// Layer 1 (numerics): double-precision GEMM from exact INT8 tensor-core products (ozaki.hpp).
#include "numerics/ozaki.hpp"
#include "numerics/ozaki_digits.cuh"

#include <cstdio>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"
#if !defined(LDFT_HIP)
#include "numerics/ozaki_imma.cuh"
#endif

namespace ldft {
namespace {

constexpr int kTile = 32;

#if !defined(LDFT_HIP)
constexpr int kParts = 16;

// The integer products have a padded leading dimension. Use 2-D indexing
// rather than dividing a flat 64-bit index for every diagonal. The last
// diagonal can go directly to C, bypassing one FP64 workspace round trip.
template <bool Last, int Parts, int Diagonals = 1>
__global__ void add_diagonal(int m, int n, int kp, const int32_t* sum, i64 lds, double scale, bool first,
                             double* acc, const int* e, const int* f, double alpha, double beta, double* c, i64 ldc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  for (i64 j = blockIdx.y * blockDim.y + threadIdx.y; j < n; j += gridDim.y * blockDim.y) {
    // Each partition is a subset of the same overflow-bounded INT32 dot.
    // Combine before conversion so the FP64 diagonal order stays identical.
    const i64 plane = lds * ((n + 3) & ~3);
    auto dot = [&](int diagonal) {
      const int32_t* src = sum + i + j * lds + diagonal * Parts * plane;
      int value = src[0];
#pragma unroll
      for (int p = 1; p < Parts; ++p) value += src[p * plane];
      return value;
    };
    double x;
    if constexpr (Diagonals > 1) {
      x = ozaki_fold<Diagonals>(dot, kp <= 2016);
    } else {
      const double v = dot(0) * scale;
      x = first ? v : acc[i + j * m] + v;
    }
    if constexpr (Last) {
      ozaki_store(x, e[i] + f[j], alpha, beta, c[i + j * ldc]);
    } else {
      acc[i + j * m] = x;
    }
  }
}

#if defined(LDFT_OZAKI_IMMA)
// sm_86, seven signed digits, kp <= 2016. Sixteen warps own a square
// of 64, four by four 16x16 register tiles. Keep all seven diagonals
// live; no integer planes. NVIDIA PTX ISA: mma.m16n8k32 and cp.async,
// as in ozaki_imma.cuh. XOR row bit 2 into byte bit 4 for ldmatrix.
constexpr int transport_stage = 7 * 128 * 32;
__global__ __launch_bounds__(512) void transport_product(int m, int n, int kp, const int8_t* a, const int8_t* b,
                                                         const int* e, const int* f, double* c, int ldc) {
  extern __shared__ __align__(128) int8_t stage[];
  const unsigned base = __cvta_generic_to_shared(stage);
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  // Interleave four column tiles: adjacent blocks share a tall left
  // panel, while the four square fragments fit the sm_86 L2 together.
  const int first = int(blockIdx.y / 4) * 4;
  const int width = min(4, int(gridDim.y) - first);
  const int index = blockIdx.x + gridDim.x * (blockIdx.y - first);
  const int i0 = index / width * 64, j0 = (first + index % width) * 64;
  const int i = warp % 4 * 16, j = warp / 4 * 16;
  const int r = t / 2 % 128, q = (t % 2) * 16;
  const bool left = r >= 64;
  const int row = (left ? i0 : j0) + r % 64;
  auto fetch = [&](int w, int k) {
    const bool valid = row < (left ? m : n) && k < kp;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int d = u * 2 + t / 256;
      if (d < 7) {
        const i64 offset = (i64(row) * 7 + d) * kp + k + q;
        copy16(base + w * transport_stage + (d * 128 + r) * 32 + (q ^ ((r & 4) * 4)),
               (left ? a : b) + (valid ? offset : 0), valid);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int4 acc[7][2] = {};
  fetch(0, 0);
  fetch(1, 32);
  int w = 0;
  for (int k = 0; k < kp; k += 32) {
    // All reads of the previous stage retire before it is refilled.
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    fetch(w == 0 ? 2 : w - 1, k + 64);
    const unsigned src = base + w * transport_stage + 32 * (lane % 16) + ((lane / 16 * 16) ^ ((lane & 4) * 4));
    int4 x[7];
#pragma unroll
    for (int d = 0; d < 7; ++d) x[d] = load_fragment(src + 32 * ((6 - d) * 128 + j));
#pragma unroll
    for (int d = 0; d < 7; ++d) {
      const int4 y = load_fragment(src + 32 * (d * 128 + 64 + i));
#pragma unroll
      for (int u = 0; u < 7 - d; ++u) {
        mma8(acc[u + d][0], x[u], y.x, y.z);
        mma8(acc[u + d][1], x[u], y.y, y.w);
      }
    }
    w = w == 2 ? 0 : w + 1;
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int row = i0 + i + h * 8 + 2 * (lane % 4) + l % 2, col = j0 + j + lane / 4 + l / 2 * 8;
      if (row >= m || col >= n) continue;
      const double v = ozaki_fold<7>([&](int p) {
        const int4 s = acc[p][h];
        return l == 0 ? s.x : l == 1 ? s.y : l == 2 ? s.z : s.w;
      }, true);
      ozaki_store(v, e[row] + f[col], 1., 0., c[row + col * ldc]);
    }
  }
}
#endif

// Two warps per 16 x 16 tile, four outputs per lane. The short, unsplit FP64 dot products run in
// ascending k order. Results normally match DGEMM exactly, but vendor reductions and epilogues
// can use a different rounding order; bitwise equality is not guaranteed.
template <bool TA, bool TB>
__global__ void small_product(int m, int n, int k, double alpha, const double* a, i64 lda, const double* b,
                              i64 ldb, double beta, double* c, i64 ldc) {
  __shared__ double sa[8][17], sb[8][17];
  const int ix = threadIdx.x % 8, iy = threadIdx.x / 8;
  const int i0 = 16 * blockIdx.x, j0 = 16 * blockIdx.y;
  double x00 = 0., x10 = 0., x01 = 0., x11 = 0.;
  for (int base = 0; base < k; base += 8) {
    // Read each panel along its unit stride, then put the contracted index first in shared memory.
    double aa[2], bb[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int lane = threadIdx.x + 64 * z;
      const int i = i0 + (TA ? lane / 8 : lane % 16), ka = base + (TA ? lane % 8 : lane / 16);
      const int j = j0 + (TB ? lane % 16 : lane / 8), kb = base + (TB ? lane / 16 : lane % 8);
      aa[z] = i < m && ka < k ? a[TA ? ka + i * lda : i + ka * lda] : 0.;
      bb[z] = j < n && kb < k ? b[TB ? j + kb * ldb : kb + j * ldb] : 0.;
    }
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int lane = threadIdx.x + 64 * z;
      sa[TA ? lane % 8 : lane / 16][TA ? lane / 8 : lane % 16] = aa[z];
      sb[TB ? lane / 16 : lane % 8][TB ? lane % 16 : lane / 8] = bb[z];
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const double a0 = sa[t][ix], a1 = sa[t][ix + 8], b0 = sb[t][iy], b1 = sb[t][iy + 8];
      x00 += a0 * b0;
      x10 += a1 * b0;
      x01 += a0 * b1;
      x11 += a1 * b1;
    }
  }
  auto put = [&](int i, int j, double value) {
    if (i < m && j < n) {
      double& out = c[i + j * ldc];
      out = beta == 0. ? alpha * value : alpha * value + beta * out;
    }
  };
  put(i0 + ix, j0 + iy, x00);
  put(i0 + ix + 8, j0 + iy, x10);
  put(i0 + ix, j0 + iy + 8, x01);
  put(i0 + ix + 8, j0 + iy + 8, x11);
}
#endif

// e[r] with max_l |x(r, l)| < 2^e[r] (0 for a zero row); x(r, l) = src[r sr + l sl]. One thread per row (sr = 1:
// neighbouring threads read neighbouring rows) or one warp per row (sl = 1).
__global__ void row_exp_thread(const double* src, i64 sl, int nr, int nl, int* e) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nr) return;
  double m = 0.0;
  for (int l = 0; l < nl; ++l) m = fmax(m, fabs(src[r + l * sl]));
  int ex = 0;
  if (m > 0.0) frexp(m, &ex);
  e[r] = ex;
}

// A long contraction with few strided rows otherwise launches only one
// thread per row. Keep four adjacent doubles together and split K 32 ways.
__global__ void row_exp_segmented(const double* src, i64 sl, int nr, int nl, int* e) {
  __shared__ double maxima[128];
  const int t = threadIdx.x;
  const int r = 4 * blockIdx.x + t % 4;
  double m = 0.0;
  if (r < nr)
    for (int l = t / 4; l < nl; l += 32) m = fmax(m, fabs(src[r + l * sl]));
  maxima[t] = m;
  for (int stride = 64; stride >= 4; stride /= 2) {
    __syncthreads();
    if (t < stride) maxima[t] = fmax(maxima[t], maxima[t + stride]);
  }
  if (t < 4 && r < nr) {
    int ex = 0;
    if (maxima[t] > 0.0) frexp(maxima[t], &ex);
    e[r] = ex;
  }
}

// One block per row for a few very long contiguous dots (e.g. occupied
// NMR densities). Only the maximum exponent is reduced, never a sum.
__global__ void row_exp_long(const double* src, i64 sr, int nl, int* e) {
  __shared__ double partial[8];
  const int t = threadIdx.x, r = blockIdx.x;
  double m = 0.;
  for (int l = t; l < nl; l += 256) m = fmax(m, fabs(src[r * sr + l]));
  for (int o = 16; o > 0; o /= 2) m = fmax(m, shfl_xor32(m, o));
  if (t % 32 == 0) partial[t / 32] = m;
  __syncthreads();
  if (t < 32) {
    m = t < 8 ? partial[t] : 0.;
    for (int o = 4; o > 0; o /= 2) m = fmax(m, shfl_xor32(m, o));
    if (t == 0) {
      int ex = 0;
      if (m > 0.) frexp(m, &ex);
      e[r] = ex;
    }
  }
}

__global__ void row_exp_warp(const double* src, i64 sr, int nr, int nl, int* e) {
  const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= nr) return;
  double m = 0.0;
  for (int l = lane; l < nl; l += 32) m = fmax(m, fabs(src[r * sr + l]));
  for (int o = 16; o > 0; o /= 2) m = fmax(m, shfl_xor32(m, o));
  if (lane == 0) {
    int ex = 0;
    if (m > 0.0) frexp(m, &ex);
    e[r] = ex;
  }
}

// digits of x(r, l) 2^-e[r]: out[(blk(t) kp + l) + r s kp] for l < kp (zeros beyond nl), blk(t) = t or s - 1 - t
template <int S>
__global__ void slice_kernel(const double* src, i64 sr, i64 sl, int nr, int nl, int kp, const int* e, int s, int rev,
                             int8_t* out) {
  __shared__ double tile[kTile][kTile + 1];  // [r - r0][l - l0]
  const int r0 = blockIdx.y * kTile, l0 = blockIdx.x * kTile, tx = threadIdx.x, ty = threadIdx.y;
  for (int y = ty; y < kTile; y += blockDim.y) {
    int r, l;
    if (sr == 1) {
      r = r0 + tx;
      l = l0 + y;
    } else {
      l = l0 + tx;
      r = r0 + y;
    }
    const double v = (r < nr && l < nl) ? src[r * sr + l * sl] : 0.0;
    if (sr == 1)
      tile[tx][y] = v;
    else
      tile[y][tx] = v;
  }
  __syncthreads();
  for (int y = ty; y < kTile; y += blockDim.y) {
    const int r = r0 + y, l = l0 + tx;
    if (r >= nr || l >= kp) continue;
    const int ns = S ? S : s;
    int8_t* o = out + (static_cast<i64>(r) * ns + (rev ? ns - 1 : 0)) * kp + l;
    const i64 stride = rev ? -kp : kp;
    const double v = tile[y][tx];
    ozaki_store_digits<S>(v, e[r], s, o, stride);
  }
}

// AO panels are tall, with the AO index strided. Read each double once,
// transposing each 8-row panel so one warp owns its complete exponent
// and all its signed digits. Shared padding avoids transpose conflicts.
template <int MaxK>
__global__ void panel_digits(const double* src, i64 sl, int nr, int k, int kp, int* e, int8_t* out) {
  __shared__ double tile[8][MaxK + 5];
  const int t = threadIdx.x, r0 = blockIdx.x * 8;
  for (int l = t / 8; l < kp; l += 32) {
    const int r = r0 + t % 8;
    tile[t % 8][l] = r < nr && l < k ? src[r + l * sl] : 0.;
  }
  __syncthreads();
  const int w = t / 32, lane = t % 32, r = r0 + w;
  if (r >= nr) return;
  double a[MaxK / 32], mx = 0.;
#pragma unroll
  for (int j = 0; j < MaxK / 32; ++j) {
    a[j] = 32 * j < kp ? tile[w][32 * j + lane] : 0.;
    mx = fmax(mx, fabs(a[j]));
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) mx = fmax(mx, shfl_xor32(mx, i));
  int ex = 0;
  if (mx > 0) frexp(mx, &ex);
  if (!lane) e[r] = ex;
  int8_t* dst = out + i64(r) * 8 * kp + lane;
#pragma unroll
  for (int j = 0; j < MaxK / 32; ++j)
    if (32 * j < kp) ozaki_store_digits<8>(a[j], ex, 8, dst + j * 32, kp);
}

void row_exponents(const Device& dev, const double* src, i64 sr, i64 sl, int nr, int nl, int* e) {
  if (sr == 1 && nr <= 2048 && nl >= 256) {
    row_exp_segmented<<<(nr + 3) / 4, 128, 0, dev.stream()>>>(src, sl, nr, nl, e);
  } else if (sr == 1) {
    row_exp_thread<<<(nr + 127) / 128, 128, 0, dev.stream()>>>(src, sl, nr, nl, e);
  } else {
    LDFT_REQUIRE(sl == 1, "ozaki: one of the strides must be 1");
    if (nr <= 128 && nl >= 1536)
      row_exp_long<<<nr, 256, 0, dev.stream()>>>(src, sr, nl, e);
    else
      row_exp_warp<<<(nr + 7) / 8, 256, 0, dev.stream()>>>(src, sr, nr, nl, e);
  }
  LDFT_CUDA(gpuGetLastError());
}

void slices_of(const Device& dev, const double* src, i64 sr, i64 sl, int nr, int nl, int kp, const int* e, int s,
               bool rev, int8_t* out) {
  const dim3 grid((kp + kTile - 1) / kTile, (nr + kTile - 1) / kTile), block(kTile, 8);
  if (s == 6) slice_kernel<6><<<grid, block, 0, dev.stream()>>>(src, sr, sl, nr, nl, kp, e, s, rev, out);
  else if (s == 7) slice_kernel<7><<<grid, block, 0, dev.stream()>>>(src, sr, sl, nr, nl, kp, e, s, rev, out);
  else if (s == 8) slice_kernel<8><<<grid, block, 0, dev.stream()>>>(src, sr, sl, nr, nl, kp, e, s, rev, out);
  else slice_kernel<0><<<grid, block, 0, dev.stream()>>>(src, sr, sl, nr, nl, kp, e, s, rev, out);
  LDFT_CUDA(gpuGetLastError());
}

int env_int(const char* name, int dflt) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : dflt;
}

}  // namespace

bool ozaki_enabled(const Device& dev) {
#if defined(LDFT_HIP)
  (void)dev;
  return false;
#else
  const int force = env_int("LOUPDFT_OZAKI", -1);
  if (force >= 0) return force > 0;
  return dev.fp64_ratio() >= 16;
#endif
}

static bool ozaki_product(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                          const double* b, int ldb, double beta, double* c, int ldc, int slices,
                          OzakiRowGenerator generate, const void* context) {
#if defined(LDFT_HIP)
  (void)dev, (void)op_a, (void)op_b, (void)m, (void)n, (void)k, (void)alpha, (void)a, (void)lda, (void)b, (void)ldb,
      (void)beta, (void)c, (void)ldc, (void)slices, (void)generate, (void)context;
  return false;
#else
  const int s = slices;
  if (s < 2 || s > 9 || m <= 0 || n <= 0 || k <= 0) return false;
  // Align every diagonal's B offset with the 32-byte INT8 load. Generated
  // panels have their own packing contract; leave their padding unchanged.
  int kp = generate ? (k + 15) / 16 * 16 : (k + 31) / 32 * 32;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const std::size_t room = ar.capacity() - ar.used();
  const int n4 = (n + 3) / 4 * 4;  // INT8 products want n % 4 == 0 too (cuBLAS 13.4 on sm_89): zero columns
  // Small outputs launch very few CTAs for a long dot. Partition each
  // diagonal over K, keeping the original layout and a 32-byte stride.
  // Use only spare arena space; otherwise keep the row-chunked product.
  bool split = false;
  if (!generate && m <= 192 && n <= 192 && k >= 1536 && k <= 12288) {
    constexpr int align = 32 * kParts;
    const int padded = (k + align - 1) / align * align, m16 = (m + 15) & ~15;
    const std::size_t need = s * padded * (m16 + n4) + (4 * kParts + 8) * m16 * n4 + 4 * (m + n) + 4096;
    if (room >= need) {
      kp = padded;
      split = true;
    }
  }
#if defined(LDFT_OZAKI_IMMA)
  // Mid-size London moments: keep all six signed diagonals live, each
  // split into four contiguous INT8 products. Each piece begins on a
  // 16-byte boundary. Fall back unchanged if the arena cannot hold them.
  bool field = false;
  if (!generate && s == 6 && op_a == 'T' && op_b == 'N' && m > 128 && n > 128 && m <= 512 && n <= 512 &&
      k >= 1536 && k <= 16384) {
    const int padded = (k + 63) & ~63, m16 = (m + 15) & ~15;
    const std::size_t need = s * padded * (m16 + n4) + 4 * s * sizeof(int32_t) * m16 * n4 + 4 * (m + n) + 4096;
    if (room >= need) {
      kp = padded;
      field = true;
      split = false;
    }
  }
#else
  constexpr bool field = false;
#endif
  // every diagonal sum stays exact in int32: (s) kp 127^2 < 2^31
  if (static_cast<double>(s) * kp * 127.0 * 127.0 >= 2147483647.0) return false;
  const i64 skp = static_cast<i64>(s) * kp;
  const std::size_t fixed = static_cast<std::size_t>(skp * n4 + 4LL * n + 4096);
  if (room < fixed) return false;
#if defined(LDFT_OZAKI_IMMA)
  // The register tile trades operand reuse for eliminating the integer
  // planes. Keep the wide tile for long dots and large working sets.
  // One occupied tile (B_P C_occ) or one value/gradient AO panel
  // (Phi D and Phi C) can exceed the area limit solely through height.
  const bool panel = !generate && op_a == 'N' && op_b == 'N' &&
                     (n <= 32 || (kp <= 512 && n <= k && m <= 16384)) &&
                     0.9 * double(room - fixed) >= 32 * (skp + 4 * n4 + 8 * n + 68);
  const bool fused = s >= 6 && s <= 8 && kp % 32 == 0 && m >= 64 && n >= 16 && n <= 65535 * 32 &&
                     (kp <= 192 || (kp <= 768 && (panel || i64(m) * n <= (1 << 20))));
  const bool group_split = split && m <= 64 && n <= 64 && (s == 7 || s == 8);
#else
  constexpr bool fused = false, group_split = false;
#endif
  // Short fused products need only the packed row and its exponent.
  const double per_row = static_cast<double>(skp) + (fused ? 0.0 : 4.0 * n4 + 8.0 * n) + 4.0 + 64.0;
  i64 mc = split ? m : static_cast<i64>(0.9 * static_cast<double>(room - fixed) / per_row);
  mc = std::min<i64>(mc, m);
  if (mc < std::min(m, 32)) return false;
#if defined(LDFT_OZAKI_IMMA)
  // Rotate a tall block by a square metric (e.g. the shared Coulomb
  // columns). Chunk only free rows to fit a stack of exact dot planes:
  // one FP64 reconstruction per output instead of s accumulator trips.
  if (!fused && !generate && op_a == 'N' && op_b == 'N' && k == n && n >= 256 && n <= 2048 &&
      s >= 6 && s <= 8 && mc * n4 > (1 << 21)) {
    const i64 per = skp + sizeof(int) + i64(s) * n4 * sizeof(int32_t);
    const i64 cap = std::min<i64>((1 << 21) / n4, (room - fixed) / per) / 128 * 128;
    if (cap >= 1024) mc = std::min(mc, cap);
  }
#endif
  if (mc < m) mc = std::max<i64>(32, mc / 32 * 32);
  const i64 mcp = fused ? mc : (mc + 15) / 16 * 16;

  // op(A)(i, l) = a[i sr + l sl]; op(B)(l, j) = b[j sr + l sl] (as rows j of op(B)^T)
  const i64 a_sr = op_a == 'N' ? 1 : lda, a_sl = op_a == 'N' ? lda : 1;
  const i64 b_sr = op_b == 'N' ? ldb : 1, b_sl = op_b == 'N' ? 1 : ldb;
  int8_t* bs = ar.alloc<int8_t>(skp * n4);
  if (n4 > n) dev.zero(bs + skp * n, static_cast<std::size_t>(skp * (n4 - n)));
  int* f = ar.alloc<int>(n);
  row_exponents(dev, b, b_sr, b_sl, n, k, f);
  slices_of(dev, b, b_sr, b_sl, n, k, kp, f, s, true, bs);

  int8_t* as = ar.alloc<int8_t>(skp * mcp);  // rows mi .. mcp: padding (INT8 products: m % 16 == 0)
  int* e = ar.alloc<int>(mc);
  // For moderate products, keep the integer planes and reconstruct once in
  // registers instead of streaming an FP64 accumulator after every GEMM.
  // Cap the stack at 64 MiB.
  const i64 plane = mcp * n4;
  const i64 dots = plane * (field ? 4 : split ? kParts : 1);
  const bool staged = !fused && (!split || group_split) && s >= 6 && s <= 8 && dots <= (1LL << 21) &&
                      s * dots * sizeof(int32_t) + 256 <= ar.capacity() - ar.used();
  int32_t* sum = fused ? nullptr : ar.alloc<int32_t>(dots * (staged ? s : 1));
  double* acc = fused || staged ? nullptr : ar.alloc<double>(mc * n);
  const int32_t one = 1, zero = 0;
  for (i64 i0 = 0; i0 < m; i0 += mc) {
    const int mi = static_cast<int>(std::min<i64>(mc, m - i0));
    if (generate) {
      generate(dev, context, static_cast<int>(i0), mi, kp, s, as, e);
    } else if (s == 8 && a_sr == 1 && mi >= 1024 && kp <= 512) {
      auto pack = [&]<int MaxK>() {
        panel_digits<MaxK><<<(mi + 7) / 8, 256, 0, dev.stream()>>>(a + i0, a_sl, mi, k, kp, e, as);
      };
      if (kp <= 128) pack.template operator()<128>();
      else if (kp <= 256) pack.template operator()<256>();
      else if (kp <= 384) pack.template operator()<384>();
      else pack.template operator()<512>();
      LDFT_CUDA(gpuGetLastError());
    } else {
      const double* ai = a + i0 * a_sr;
      row_exponents(dev, ai, a_sr, a_sl, mi, k, e);
      slices_of(dev, ai, a_sr, a_sl, mi, k, kp, e, s, false, as);
    }
    const int mi4 = (mi + 15) / 16 * 16;  // padded rows (sums never read): cuBLAS 13.4 on sm_89 refuses some m % 16 != 0
    const dim3 block(64, 4), grid((mi + 63) / 64, std::min((n + 3) / 4, 65535));
#if defined(LDFT_OZAKI_IMMA)
    if (fused) {
      const dim3 tiles((mi + 31) / 32, (n + 31) / 32);
      auto launch = [&]<int S>() {
        ozaki_short<S><<<tiles, 128, 0, dev.stream()>>>(mi, n, kp, as, bs, e, f, alpha, beta, c + i0, ldc);
      };
      if (s == 6) launch.template operator()<6>();
      else if (s == 7) launch.template operator()<7>();
      else launch.template operator()<8>();
      LDFT_CUDA(gpuGetLastError());
      continue;
    }
    // A single grid amortizes the partially filled wave at the end of
    // each diagonal. Leave long, already saturated products to cuBLAS.
    const bool grouped = staged && (field || split || (mi >= 128 && n >= 128 && kp >= 192 && kp <= 2048));
    if (grouped) {
      if (field) {
        const dim3 tiles((mi + 127) / 128, (n + 127) / 128, 4 * s);
        ozaki_planes<4, true><<<tiles, 256, 0, dev.stream()>>>(mi, n, kp, skp, as, bs, sum, mcp);
      } else if (split) {
        const dim3 tiles((mi + 31) / 32, (n + 31) / 32, s * kParts);
        ozaki_planes<kParts><<<tiles, 128, 0, dev.stream()>>>(mi, n, kp, skp, as, bs, sum, mcp);
      } else {
        const dim3 tiles((mi + 127) / 128, (n + 127) / 128, s);
        ozaki_planes<1><<<tiles, 256, 0, dev.stream()>>>(mi, n, kp, skp, as, bs, sum, mcp);
      }
      LDFT_CUDA(gpuGetLastError());
    }
#else
    constexpr bool grouped = false;
#endif
    for (int d = 2; !grouped && d <= s + 1; ++d) {
      const int kk = (d - 1) * kp;
      {
        const int8_t* bd = bs + static_cast<i64>(s - d + 1) * kp;
        cublasStatus_t st;
        if (split) {
          const int len = kk / kParts;
          st = cublasGemmStridedBatchedEx(dev.blas(), CUBLAS_OP_T, CUBLAS_OP_N, mi4, n4, len, &one, as, CUDA_R_8I,
                                         skp, len, bd, CUDA_R_8I, skp, len, &zero, sum, CUDA_R_32I, mcp, mcp * n4,
                                         kParts, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
          if (st == CUBLAS_STATUS_NOT_SUPPORTED) split = false;
        }
        if (!split)
          st = cublasGemmEx(dev.blas(), CUBLAS_OP_T, CUBLAS_OP_N, mi4, n4, kk, &one, as, CUDA_R_8I, skp, bd,
                            CUDA_R_8I, skp, &zero, sum + (staged ? (d - 2) * plane : 0), CUDA_R_32I, mcp,
                            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        // a shape the INT8 kernels refuse before anything reached C: the caller takes DGEMM
        if (st == CUBLAS_STATUS_NOT_SUPPORTED && i0 == 0 && d == 2) {
          if (std::getenv("LOUPDFT_OZAKI_DEBUG"))
            std::fprintf(stderr, "ozaki: INT8 product refused (m %d n %d k %d mi4 %d kk %d ldab %lld ldc %lld)\n", m, n,
                         k, mi4, kk, static_cast<long long>(skp), static_cast<long long>(mcp));
          return false;
        }
        LDFT_REQUIRE(st == CUBLAS_STATUS_SUCCESS, "ozaki: cuBLAS INT8 product status " << st << " (m " << m << " n " << n
                                                    << " k " << k << " mi4 " << mi4 << " kk " << kk << ")");
      }
      if (staged) continue;
      auto add = [&]<int Parts>() {
        const double scale = std::ldexp(1.0, -7 * d);
        if (d == s + 1)
          add_diagonal<true, Parts><<<grid, block, 0, dev.stream()>>>(
              mi, n, kp, sum, mcp, scale, false, acc, e, f, alpha, beta, c + i0, ldc);
        else
          add_diagonal<false, Parts><<<grid, block, 0, dev.stream()>>>(
              mi, n, kp, sum, mcp, scale, d == 2, acc, e, f, alpha, beta, c + i0, ldc);
      };
      if (split) add.template operator()<kParts>();
      else add.template operator()<1>();
      LDFT_CUDA(gpuGetLastError());
    }
    if (staged) {
      auto fold = [&]<int Parts, int Count>() {
        add_diagonal<true, Parts, Count><<<grid, block, 0, dev.stream()>>>(
            mi, n, kp, sum, mcp, 0x1p-14, true, nullptr, e, f, alpha, beta, c + i0, ldc);
      };
      if (field) fold.template operator()<4, 6>();
      else if (split) {
        if (s == 7) fold.template operator()<kParts, 7>();
        else fold.template operator()<kParts, 8>();
      } else if (s == 6) fold.template operator()<1, 6>();
      else if (s == 7) fold.template operator()<1, 7>();
      else fold.template operator()<1, 8>();
      LDFT_CUDA(gpuGetLastError());
    }
  }
  return true;
#endif
}

bool dgemm_ozaki(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc, int slices) {
  return ozaki_product(dev, op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, slices, nullptr, nullptr);
}

bool OzakiTransport::prepare(Device& dev, int rows, int cols, int slab, const double* a, double* workspace) {
#if defined(LDFT_OZAKI_IMMA)
  // Replace only the existing grouped path, including the last slab.
  // Preserve its stride, zero padding and FP64 fold.
  if ((dev.compute_capability() != 86 && dev.compute_capability() != 89) ||
      cols <= 768 || cols > 1182 || slab < 128 || slab % 128 ||
      rows <= slab || (rows - 1) % slab + 1 < 128 || !ozaki_enabled(dev)) return false;
  const int kp = (cols + 31) & ~31, n4 = (cols + 3) & ~3;
  const i64 stride = 7 * kp, plane = i64(slab) * n4;
  if (plane > (1 << 21)) return false;
  const i64 packed = stride * (rows + n4) + sizeof(int) * (rows + cols);
  if (packed > i64(rows) * cols * i64(sizeof(double))) return false;
  // Either a replacement left slab or a replacement right square,
  // never both. Check against the original full two-panel requirement.
  auto& ar = dev.arena();
  const i64 need = (stride + sizeof(int)) * (slab + n4) + 7 * plane * sizeof(int32_t) + 4096;
  if (i64(ar.capacity() - ar.used()) < need) return false;
  LDFT_CUDA(cudaFuncSetAttribute(transport_product, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * transport_stage));
  m_ = rows;
  n_ = cols;
  slab_ = slab;
  a_ = a;
  as_ = reinterpret_cast<int8_t*>(workspace);
  bs_ = as_ + stride * rows;
  e_ = reinterpret_cast<int*>(bs_ + stride * n4);
  f_ = e_ + rows;
  row_exp_segmented<<<(rows + 3) / 4, 128, 0, dev.stream()>>>(a, rows, rows, cols, e_);
  LDFT_CUDA(gpuGetLastError());
  slices_of(dev, a, 1, rows, rows, cols, kp, e_, 7, false, as_);
  return true;
#else
  return false;
#endif
}

void OzakiTransport::apply(Device& dev, const double* left, char op_b, const double* right, double* dst) {
#if defined(LDFT_OZAKI_IMMA)
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const int kp = (n_ + 31) & ~31, n4 = (n_ + 3) & ~3, stride = 7 * kp;
  const bool fixed = left == a_, trans = op_b == 'T';
  if (fixed && !trans) w_ = right;
  LDFT_REQUIRE(fixed || (!trans && w_ == right), "ozaki: unsupported transport product");
  int8_t* bs = trans ? ar.alloc<int8_t>(stride * n4) : bs_;
  int* f = trans ? ar.alloc<int>(n_) : f_;
  if (fixed) {
    // W is invariant across directions; V^T is invariant across rows.
    const int sr = trans ? 1 : n_, sl = trans ? n_ : 1;
    if (n4 > n_) dev.zero(bs + stride * n_, stride * (n4 - n_));
    row_exponents(dev, right, sr, sl, n_, n_, f);
    slices_of(dev, right, sr, sl, n_, n_, kp, f, 7, true, bs);
  }
  int8_t* tmp = fixed ? nullptr : ar.alloc<int8_t>(i64(stride) * slab_);
  int* ex = fixed ? nullptr : ar.alloc<int>(slab_);
  // The resident left factor can launch the entire rectangle at once.
  const int block = fixed ? m_ : slab_;
  for (int p = 0; p < m_; p += block) {
    const int mi = std::min(block, m_ - p);
    const int8_t* as = fixed ? as_ : tmp;
    const int* e = fixed ? e_ : ex;
    if (!fixed) {
      row_exponents(dev, left + p, 1, m_, mi, n_, ex);
      slices_of(dev, left + p, 1, m_, mi, n_, kp, ex, 7, false, tmp);
    }
    const dim3 tiles((mi + 63) / 64, (n_ + 63) / 64);
    transport_product<<<tiles, 512, 3 * transport_stage, dev.stream()>>>(mi, n_, kp, as, bs, e, f, dst + p, m_);
    LDFT_CUDA(gpuGetLastError());
  }
#else
  LDFT_REQUIRE(false, "ozaki: transport requires Ampere IMMA");
#endif
}

static int default_ozaki_slices() {
  static const int slices = env_int("LOUPDFT_OZAKI_SLICES", 8);
  return slices;
}

bool ozaki_generated_left(Device& dev, int m, int n, int k, OzakiRowGenerator generate, const void* context,
                          const double* b, int ldb, double beta, double* c, int ldc, int slices) {
  if (m < 16 || n < 16 || k < 16 || k > 12288 || static_cast<i64>(m) * n * k < (1LL << 24) ||
      !ozaki_enabled(dev)) return false;
  if (slices < 2 || slices > 9) slices = default_ozaki_slices();
  return ozaki_product(dev, 'N', 'N', m, n, k, 1.0, nullptr, m, b, ldb, beta, c, ldc, slices, generate, context);
}

void gemm_small_f64(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                    const double* b, int ldb, double beta, double* c, int ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0 || alpha == 0.) {
    if (beta != 1.) {
      parallel_for(dev, static_cast<i64>(m) * n, [=] __device__(i64 q) {
        double& out = c[q % m + q / m * ldc];
        out = beta == 0. ? 0. : beta * out;
      });
    }
    return;
  }
#if !defined(LDFT_HIP)
  // Measured on weak-FP64 GPUs: a 64 x 32 vendor grid leaves SMs idle for a single auxiliary
  // square (229 x 229: 32 CTAs vs 225). Keep the vendor's split-K path for long contractions
  // and narrow outputs, where it can fill the device from the contracted dimension instead.
  const bool supported = (op_a == 'N' && (op_b == 'N' || op_b == 'T')) || (op_a == 'T' && op_b == 'N');
  if (supported && dev.fp64_ratio() >= 32 && m >= 16 && n >= 16 && k >= 16 && m <= 512 && n <= 512 && k <= 512 &&
      k <= 2 * m && k <= 2 * n) {
    int sms;
    LDFT_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.id()));
    if (((m + 63) / 64) * ((n + 31) / 32) < sms) {
      const dim3 grid((m + 15) / 16, (n + 15) / 16);
      if (op_a == 'T')
        small_product<true, false><<<grid, 64, 0, dev.stream()>>>(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      else if (op_b == 'T')
        small_product<false, true><<<grid, 64, 0, dev.stream()>>>(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      else
        small_product<false, false><<<grid, 64, 0, dev.stream()>>>(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
      LDFT_CUDA(gpuGetLastError());
      return;
    }
  }
#endif
  gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

void gemm_f64(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
              const double* b, int ldb, double beta, double* c, int ldc) {
  const int slices = default_ozaki_slices();
  const double work = static_cast<double>(m) * n * k;
  if (work >= 16777216.0 && m >= 16 && n >= 16 && k >= 16 && ozaki_enabled(dev)) {
    // the int32 sums bound the contracted length: chunks of at most kmax, accumulated in C
    constexpr int kmax = 12288;
    const int nchunk = (k + kmax - 1) / kmax, kc = (k + nchunk - 1) / nchunk;
    bool done = true;
    for (int l0 = 0; l0 < k && done; l0 += kc) {
      const int kl = std::min(kc, k - l0);
      const double* al = a + (op_a == 'N' ? static_cast<i64>(l0) * lda : l0);
      const double* bl = b + (op_b == 'N' ? l0 : static_cast<i64>(l0) * ldb);
      done = dgemm_ozaki(dev, op_a, op_b, m, n, kl, alpha, al, lda, bl, ldb, l0 == 0 ? beta : 1.0, c, ldc, slices);
      LDFT_REQUIRE(done || l0 == 0, "ozaki: no room for a later chunk of the contracted dimension");
    }
    if (done) return;
  }
  gemm_batched(dev, op_a, op_b, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
}

}  // namespace ldft
