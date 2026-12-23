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

void row_exponents(const Device& dev, const double* src, i64 sr, i64 sl, int nr, int nl, int* e) {
  if (sr == 1 && nr <= 2048 && nl >= 256) {
    row_exp_segmented<<<(nr + 3) / 4, 128, 0, dev.stream()>>>(src, sl, nr, nl, e);
  } else if (sr == 1) {
    row_exp_thread<<<(nr + 127) / 128, 128, 0, dev.stream()>>>(src, sl, nr, nl, e);
  } else {
    LDFT_REQUIRE(sl == 1, "ozaki: one of the strides must be 1");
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
  // every diagonal sum stays exact in int32: (s) kp 127^2 < 2^31
  if (static_cast<double>(s) * kp * 127.0 * 127.0 >= 2147483647.0) return false;
  const i64 skp = static_cast<i64>(s) * kp;
  const std::size_t fixed = static_cast<std::size_t>(skp * n4 + 4LL * n + 4096);
  if (room < fixed) return false;
#if defined(LDFT_OZAKI_IMMA)
  // The register tile trades operand reuse for eliminating the integer
  // planes. Keep the wide tile for long dots and large working sets.
  const bool fused = s >= 6 && s <= 8 && kp % 32 == 0 && m >= 64 && n >= 16 && n <= 65535 * 32 &&
                     (kp <= 192 || (kp <= 768 && i64(m) * n <= (1 << 20)));
  const bool group_split = split && m <= 64 && n <= 64 && (s == 7 || s == 8);
#else
  constexpr bool fused = false, group_split = false;
#endif
  // Short fused products need only the packed row and its exponent.
  const double per_row = static_cast<double>(skp) + (fused ? 0.0 : 4.0 * n4 + 8.0 * n) + 4.0 + 64.0;
  i64 mc = split ? m : static_cast<i64>(0.9 * static_cast<double>(room - fixed) / per_row);
  mc = std::min<i64>(mc, m);
  if (mc < std::min(m, 32)) return false;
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
  // Cap the stack at 64 MiB. Never shrink a row chunk to make it fit.
  const i64 plane = mcp * n4;
  const i64 dots = plane * (split ? kParts : 1);
  const bool staged = !fused && (!split || group_split) && s >= 6 && s <= 8 && dots <= (1LL << 21) &&
                      s * dots * sizeof(int32_t) + 256 <= ar.capacity() - ar.used();
  int32_t* sum = fused ? nullptr : ar.alloc<int32_t>(dots * (staged ? s : 1));
  double* acc = fused || staged ? nullptr : ar.alloc<double>(mc * n);
  const int32_t one = 1, zero = 0;
  for (i64 i0 = 0; i0 < m; i0 += mc) {
    const int mi = static_cast<int>(std::min<i64>(mc, m - i0));
    if (generate) {
      generate(dev, context, static_cast<int>(i0), mi, kp, s, as, e);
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
    const bool grouped = staged && (split || (mi >= 128 && n >= 128 && kp >= 192 && kp <= 2048));
    if (grouped) {
      if (split) {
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
      if (split) {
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
