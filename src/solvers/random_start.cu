// Layer 3 (solvers): random starting wavefunctions, on the GPU or on the host, from the same stream.
//
// The host draws std::normal_distribution<double>(0, 1) from std::mt19937_64(seed): libstdc++'s polar method
// takes two canonical numbers (one 64-bit output each, u / 2^64) per attempt, x = 2u - 1 first, y second,
// accepts 0 < x^2 + y^2 <= 1 and returns y * m, then x * m from the same pair, m = sqrt(-2 ln r2 / r2). A
// coefficient takes both, (re, im) = (y m, x m) of one accepted pair, in the order (channel, band, G).
//
// The GPU reproduces that stream (cpu-sync review of a4616a5; 49 -> 4 ms on Si64, 73 -> 5 ms on LiF64, where
// the host also uploaded 14 and 21 MB). A twist of the generator renews its 312 words, which are its next
// 312 outputs, 156 attempts. One block computes the generator state every kTwists twists (a snapshot);
// then every block replays its kTwists twists from its snapshot, counts its accepted attempts, and after a
// scan over the blocks writes each accepted pair to the coefficient its rank in the stream belongs to.
// Same numbers to the last bit in single precision; in double the logarithm may differ in the last place.
#include <algorithm>
#include <random>
#include <vector>

#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "solvers/lobpcg.hpp"

namespace ldft {
namespace {

using Word = unsigned long long;
constexpr int kState = 312, kHalf = 156, kThreads = 160, kTwists = 16;
constexpr int kAttemptsPerBlock = kTwists * kHalf;

bool g_gpu_start = true;

__device__ Word mix_words(Word upper, Word lower) {
  const Word v = (upper & 0xffffffff80000000ull) | (lower & 0x7fffffffull);
  return (v >> 1) ^ ((lower & 1ull) ? 0xb5026f5aa96619e9ull : 0ull);
}

// src -> dst, one twist of mt19937_64 (libstdc++'s _M_gen_rand), threads 0..155 of the block
__device__ void twist(const Word* src, Word* dst) {
  const int j = threadIdx.x;
  if (j < kHalf) dst[j] = src[j + kHalf] ^ mix_words(src[j], src[j + 1]);
  __syncthreads();
  if (j < kHalf) dst[j + kHalf] = dst[j] ^ mix_words(src[j + kHalf], j + 1 == kHalf ? dst[0] : src[j + kHalf + 1]);
  __syncthreads();
}

// tempered output -> 2 * generate_canonical<double, 53>() - 1
__device__ double uniform_pm1(Word x) {
  x ^= (x >> 29) & 0x5555555555555555ull;
  x ^= (x << 17) & 0x71d67fffeda60000ull;
  x ^= (x << 37) & 0xfff7eee000000000ull;
  x ^= x >> 43;
  const double u = fmin(__dmul_rn(__ull2double_rn(x), 0x1p-64), 0x1.fffffffffffffp-1);
  return __dsub_rn(__dmul_rn(2.0, u), 1.0);
}

__global__ void snapshots(unsigned seed, int nblocks, Word* out) {
  __shared__ Word st[2][kState];
  if (threadIdx.x == 0) {
    Word x = seed;
    st[0][0] = x;
    for (int i = 1; i < kState; ++i) st[0][i] = x = 6364136223846793005ull * (x ^ (x >> 62)) + static_cast<Word>(i);
  }
  __syncthreads();
  for (int c = 0; c < nblocks; ++c) {
    for (int i = threadIdx.x; i < kState; i += blockDim.x) out[static_cast<i64>(c) * kState + i] = st[0][i];
    if (c + 1 == nblocks) break;
    for (int t = 0; t < kTwists; t += 2) {  // an even count: the state ends in st[0] again
      twist(st[0], st[1]);
      twist(st[1], st[0]);
    }
  }
}

// exclusive scan of count[0..n) in place, total in count[n]; one block
__global__ void scan_counts(int n, int* count) {
  __shared__ int part[1024];
  const int t = threadIdx.x, per = (n + 1023) / 1024;
  const int lo = min(n, t * per), hi = min(n, lo + per);
  int s = 0;
  for (int i = lo; i < hi; ++i) s += count[i];
  part[t] = s;
  __syncthreads();
  if (t == 0) {
    int run = 0;
    for (int i = 0; i < 1024; ++i) {
      const int v = part[i];
      part[i] = run;
      run += v;
    }
    count[n] = run;
  }
  __syncthreads();
  int run = part[t];
  for (int i = lo; i < hi; ++i) {
    const int v = count[i];
    count[i] = run;
    run += v;
  }
}

// emit = false: count[block] = accepted attempts of the block. emit = true: count[block] is the rank of the
// block's first accepted attempt; each accepted pair becomes coefficient `rank` of the stream.
template <bool emit, class R>
__global__ void draw(const Word* snap, int* count, const i64* ends, int nks, int nk, int nband, int npw_pad,
                     bool gamma_half, const double* kin, Cplx<R>* x, const int* map) {
  __shared__ Word st[2][kState];
  __shared__ int warp_count[kThreads / 32];
  const int j = threadIdx.x, lane = j % 32, warp = j / 32;
  for (int i = j; i < kState; i += kThreads) st[0][i] = snap[static_cast<i64>(blockIdx.x) * kState + i];
  __syncthreads();
  i64 first = emit ? count[blockIdx.x] : 0;
  const i64 total = ends[nks - 1];
  for (int t = 0; t < kTwists; ++t) {
    const Word* cur = st[(t + 1) % 2];
    twist(st[t % 2], st[(t + 1) % 2]);
    double a = 0.0, b = 0.0, r2 = 2.0;
    if (j < kHalf) {
      a = uniform_pm1(cur[2 * j]);
      b = uniform_pm1(cur[2 * j + 1]);
      r2 = __dadd_rn(__dmul_rn(a, a), __dmul_rn(b, b));
    }
    const bool ok = r2 <= 1.0 && r2 != 0.0;
    const unsigned mask = ballot32(ok);
    if (lane == 0) warp_count[warp] = __popc(mask);
    __syncthreads();
    if constexpr (emit) {
      i64 rank = first + __popc(mask & ((1u << lane) - 1u));
      for (int w = 0; w < warp; ++w) rank += warp_count[w];
      if (ok && rank < total) {
        int lo = 0, hi = nks - 1;  // the channel: first ends[ks] > rank
        while (lo < hi) {
          const int mid = (lo + hi) / 2;
          if (ends[mid] > rank) hi = mid;
          else lo = mid + 1;
        }
        // (several GPUs: the stream runs over all channels, map takes this rank's to its own, -1 the others)
        const int ks = map ? map[lo] : lo;
        const i64 begin = lo == 0 ? 0 : ends[lo - 1];
        const i64 n = (ends[lo] - begin) / nband;
        const i64 band = (rank - begin) / n, g = (rank - begin) % n;
        if (ks >= 0) {
          const double damp = 1.0 / (1.0 + kin[static_cast<i64>(ks % nk) * npw_pad + g]);
          const double m = sqrt(-2.0 * log(r2) / r2);
          const double re = __dmul_rn(__dmul_rn(b, m), damp), im = __dmul_rn(__dmul_rn(a, m), damp);
          x[(static_cast<i64>(ks) * nband + band) * npw_pad + g] =
              Cplx<R>{static_cast<R>(re), gamma_half && g == 0 ? R(0) : static_cast<R>(im)};
        }
      }
    }
    for (int w = 0; w < kThreads / 32; ++w) first += warp_count[w];
    __syncthreads();
  }
  if (!emit && j == 0) count[blockIdx.x] = static_cast<int>(first);
}

template <class R>
bool gpu_start(Device& dev, const PwBasis& basis, int nks, int nband, unsigned seed, Cplx<R>* x,
               const KSlice* slice) {
  // the stream's channels: this device's, or (several GPUs) all of them, with the map to this one's
  const int nk = basis.nk(), nspin = nks / nk;
  const int nchan = slice ? nspin * slice->nk_all : nks;
  std::vector<i64> ends(nchan);
  std::vector<int> map;
  i64 n = 0;
  if (slice) {
    for (int c = 0; c < nchan; ++c) {
      const int kg = c % slice->nk_all, k = kg - slice->k_first;
      ends[c] = n += static_cast<i64>(nband) * slice->npw_all[kg];
      map.push_back(k >= 0 && k < nk ? (c / slice->nk_all) * nk + k : -1);
    }
  } else {
    for (int ks = 0; ks < nks; ++ks) ends[ks] = n += static_cast<i64>(nband) * basis.sphere(ks % nk).n();
  }
  if (n == 0 || n > 1500000000) return false;  // ranks and counts of blocks are int
  // acceptance pi / 4: 4/3 n attempts and a block leave a margin of many standard deviations; if not, the host
  const i64 blocks = (n * 4 / 3 + 2 * kAttemptsPerBlock + kAttemptsPerBlock - 1) / kAttemptsPerBlock;
  if (blocks > (1 << 30)) return false;
  Arena& ar = dev.arena();
  const std::size_t need = static_cast<std::size_t>(blocks) * kState * sizeof(Word) + (blocks + 1) * sizeof(int) +
                           nchan * (sizeof(i64) + sizeof(int)) + 4096;
  if (ar.capacity() - ar.used() < need) return false;
  ArenaScope scope(ar);
  Word* snap = ar.alloc<Word>(blocks * kState);
  int* count = ar.alloc<int>(blocks + 1);
  i64* d_ends = ar.alloc<i64>(nchan);
  dev.upload(d_ends, ends.data(), ends.size() * sizeof(i64));
  int* d_map = nullptr;
  if (slice) {
    d_map = ar.alloc<int>(nchan);
    dev.upload(d_map, map.data(), map.size() * sizeof(int));
  }
  const int nb = static_cast<int>(blocks);
  snapshots<<<1, kThreads, 0, dev.stream()>>>(seed, nb, snap);
  draw<false, R><<<nb, kThreads, 0, dev.stream()>>>(snap, count, d_ends, nchan, basis.nk(), nband, basis.npw_pad(),
                                                    basis.gamma_half(), basis.d_kin(), x, d_map);
  scan_counts<<<1, 1024, 0, dev.stream()>>>(nb, count);
  LDFT_CUDA(gpuGetLastError());
  int accepted = 0;
  dev.download(&accepted, count + nb, sizeof(int));
  if (accepted < n) return false;
  dev.zero(x, static_cast<std::size_t>(nks) * nband * basis.npw_pad() * sizeof(Cplx<R>));
  draw<true, R><<<nb, kThreads, 0, dev.stream()>>>(snap, count, d_ends, nchan, basis.nk(), nband, basis.npw_pad(),
                                                   basis.gamma_half(), basis.d_kin(), x, d_map);
  LDFT_CUDA(gpuGetLastError());
  dev.sync();  // the snapshots are scratch
  return true;
}

template <class R>
void host_start(Device& dev, const PwBasis& basis, int nks, int nband, unsigned seed, Cplx<R>* x,
                const KSlice* slice) {
  using C = Cplx<R>;
  const int nk = basis.nk(), npw = basis.npw_pad();
  std::vector<C> h(static_cast<std::size_t>(nks) * nband * npw, C{0, 0});
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  const int nchan = slice ? (nks / nk) * slice->nk_all : nks;
  for (int c = 0; c < nchan; ++c) {
    // (several GPUs: the other ranks' channels are drawn and dropped, as the one-GPU run draws them)
    int ks = c;
    if (slice) {
      const int kg = c % slice->nk_all, k = kg - slice->k_first;
      if (k < 0 || k >= nk) {
        for (long long i = 0; i < 2LL * nband * slice->npw_all[kg]; ++i) (void)dist(gen);
        continue;
      }
      ks = (c / slice->nk_all) * nk + k;
    }
    const GSphere& s = basis.sphere(ks % nk);
    for (int b = 0; b < nband; ++b)
      for (int g = 0; g < s.n(); ++g) {
        const double damp = 1.0 / (1.0 + 0.5 * s.q2[g]);
        h[(static_cast<std::size_t>(ks) * nband + b) * npw + g] =
            C{static_cast<R>(dist(gen) * damp), static_cast<R>(dist(gen) * damp)};
      }
    // real functions on the half sphere: the coefficient of G = 0 (first) is real
    if (basis.gamma_half())
      for (int b = 0; b < nband; ++b) h[(static_cast<std::size_t>(ks) * nband + b) * npw].im = 0;
  }
  dev.upload(x, h.data(), h.size() * sizeof(C));
}

}  // namespace

void set_random_start_gpu(bool on) { g_gpu_start = on; }

template <class R>
void random_start(Device& dev, const PwBasis& basis, int nks, int nband, unsigned seed, Cplx<R>* x, int where,
                  const KSlice* slice) {
  const bool gpu = where < 0 ? g_gpu_start : where != 0;
  if (gpu && gpu_start(dev, basis, nks, nband, seed, x, slice)) return;
  host_start(dev, basis, nks, nband, seed, x, slice);
}

template void random_start<double>(Device&, const PwBasis&, int, int, unsigned, c64*, int, const KSlice*);
template void random_start<float>(Device&, const PwBasis&, int, int, unsigned, c32*, int, const KSlice*);

}  // namespace ldft
