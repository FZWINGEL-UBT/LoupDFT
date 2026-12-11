// Layer 1 (numerics): double-precision GEMM from exact INT8 tensor-core products (ozaki.hpp).
#include "numerics/ozaki.hpp"

#include <cstdio>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft {
namespace {

constexpr int kTile = 32;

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

__global__ void row_exp_warp(const double* src, i64 sr, int nr, int nl, int* e) {
  const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= nr) return;
  double m = 0.0;
  for (int l = lane; l < nl; l += 32) m = fmax(m, fabs(src[r * sr + l]));
  for (int o = 16; o > 0; o /= 2) m = fmax(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) {
    int ex = 0;
    if (m > 0.0) frexp(m, &ex);
    e[r] = ex;
  }
}

// digits of x(r, l) 2^-e[r]: out[(blk(t) kp + l) + r s kp] for l < kp (zeros beyond nl), blk(t) = t or s - 1 - t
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
    double x = ldexp(tile[y][tx], -e[r]);
    int8_t* o = out + static_cast<i64>(r) * s * kp + l;
    for (int t = 0; t < s; ++t) {
      x *= 128.0;
      const int d = static_cast<int>(x);  // |x| < 128: |d| <= 127
      x -= d;
      o[static_cast<i64>(rev ? s - 1 - t : t) * kp] = static_cast<int8_t>(d);
    }
  }
}

void row_exponents(const Device& dev, const double* src, i64 sr, i64 sl, int nr, int nl, int* e) {
  if (sr == 1) {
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
  slice_kernel<<<grid, block, 0, dev.stream()>>>(src, sr, sl, nr, nl, kp, e, s, rev ? 1 : 0, out);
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
  static int ratio = -1;  // one device kind per process in practice
  if (ratio < 0) {
    int id = 0;
    LDFT_CUDA(cudaGetDevice(&id));
    LDFT_CUDA(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, id));
  }
  (void)dev;
  return ratio >= 16;
#endif
}

bool dgemm_ozaki(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc, int slices) {
#if defined(LDFT_HIP)
  (void)dev, (void)op_a, (void)op_b, (void)m, (void)n, (void)k, (void)alpha, (void)a, (void)lda, (void)b, (void)ldb,
      (void)beta, (void)c, (void)ldc, (void)slices;
  return false;
#else
  const int s = slices;
  if (s < 2 || s > 9 || m <= 0 || n <= 0 || k <= 0) return false;
  const int kp = (k + 15) / 16 * 16;
  // every diagonal sum stays exact in int32: (s) kp 127^2 < 2^31
  if (static_cast<double>(s) * kp * 127.0 * 127.0 >= 2147483647.0) return false;
  auto& ar = dev.arena();
  ArenaScope sc(ar);
  const i64 skp = static_cast<i64>(s) * kp;
  const int n4 = (n + 3) / 4 * 4;  // INT8 products want n % 4 == 0 too (cuBLAS 13.4 on sm_89): zero columns
  const std::size_t fixed = static_cast<std::size_t>(skp * n4 + 4LL * n + 4096);
  const std::size_t room = ar.capacity() - ar.used();
  if (room < fixed) return false;
  // per row of a chunk of C: its slices, int32 sums, the FP64 accumulator, the exponent
  const double per_row = static_cast<double>(skp) + 4.0 * n4 + 8.0 * n + 4.0 + 64.0;
  i64 mc = static_cast<i64>(0.9 * static_cast<double>(room - fixed) / per_row);
  mc = std::min<i64>(mc, m);
  if (mc < std::min(m, 32)) return false;
  if (mc < m) mc = std::max<i64>(32, mc / 32 * 32);
  const i64 mcp = (mc + 15) / 16 * 16;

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
  int32_t* sum = ar.alloc<int32_t>(mcp * n4);
  double* acc = ar.alloc<double>(mc * n);
  const int32_t one = 1, zero = 0;
  for (i64 i0 = 0; i0 < m; i0 += mc) {
    const int mi = static_cast<int>(std::min<i64>(mc, m - i0));
    const double* ai = a + i0 * a_sr;
    row_exponents(dev, ai, a_sr, a_sl, mi, k, e);
    slices_of(dev, ai, a_sr, a_sl, mi, k, kp, e, s, false, as);
    const int mi4 = (mi + 15) / 16 * 16;  // padded rows (sums never read): cuBLAS 13.4 on sm_89 refuses some m % 16 != 0
    for (int d = 2; d <= s + 1; ++d) {
      const int kk = (d - 1) * kp;
      {
        const cublasStatus_t st =
            cublasGemmEx(dev.blas(), CUBLAS_OP_T, CUBLAS_OP_N, mi4, n4, kk, &one, as, CUDA_R_8I, static_cast<int>(skp),
                         bs + static_cast<i64>(s - d + 1) * kp, CUDA_R_8I, static_cast<int>(skp), &zero, sum,
                         CUDA_R_32I, static_cast<int>(mcp), CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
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
      const double scale = std::ldexp(1.0, -7 * d);
      const bool first = d == 2;
      const i64 ldsum = mcp, mm = mi;
      const int32_t* sp = sum;
      double* ap = acc;
      parallel_for(dev, mm * n, [=] __device__(i64 q) {
        const i64 i = q % mm, j = q / mm;
        const double v = static_cast<double>(sp[i + j * ldsum]) * scale;
        ap[q] = first ? v : ap[q] + v;
      });
    }
    const int* ep = e;
    const int* fp = f;
    const double* ap = acc;
    double* cp = c + i0;
    const i64 mm = mi, ldcc = ldc;
    parallel_for(dev, mm * n, [=] __device__(i64 q) {
      const i64 i = q % mm, j = q / mm;
      const double v = alpha * ldexp(ap[q], ep[i] + fp[j]);
      double* out = cp + i + j * ldcc;
      *out = beta == 0.0 ? v : v + beta * *out;
    });
  }
  return true;
#endif
}

void gemm_f64(Device& dev, char op_a, char op_b, int m, int n, int k, double alpha, const double* a, int lda,
              const double* b, int ldb, double beta, double* c, int ldc) {
  static const int slices = env_int("LOUPDFT_OZAKI_SLICES", 8);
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
