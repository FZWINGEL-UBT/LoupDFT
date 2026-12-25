#pragma once
#include <algorithm>
#include <cstdlib>
#include <string>
#include "operators/gto_df.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "numerics/blas.hpp"

namespace ldft::gto {

// Closed-shell Coulomb and exchange in the occupied-virtual orbital chart.
// The magnetic block has no Coulomb term and the opposite sign on the
// crossed exchange leg. This is a correction operator, never the
// operator used to certify a CPHF/Z solution. RI orbital integrals as in
// Weigend et al., Chem. Phys. Lett. 294, 143 (1998).
class WindowResponse {
  float* blocks_ = nullptr;
  int size_ = 0, occ_ = 0;

 public:
  WindowResponse() = default;
  WindowResponse(const WindowResponse&) = delete;
  WindowResponse& operator=(const WindowResponse&) = delete;
  ~WindowResponse() { if (blocks_) gpuFree(blocks_); }

  bool prepare(GtoDf& df, int no, int nv, const double* co, const double* cv, std::size_t zbytes) {
    Device& dev = df.device();
    auto& ar = dev.arena();
    const auto* scale = df.window_scale();
    LDFT_REQUIRE(scale && co && cv && no > 0 && nv > 0 && no + nv == df.nao(),
                 "gto: invalid occupied-virtual exchange chart");
    const int p = df.naux(), n = no + nv;
    const i64 m = i64(no) * nv;
    constexpr std::size_t gib = 1ULL << 30;
    // Pack the lower occupied triangle with full virtual blocks. Row i
    // stores (K-_{ai,bj})^T as an (i+1)*nv by nv column-major panel.
    // The transposed upper half is implicit; never form m*m in scratch.
    constexpr i64 words = gib / sizeof(float);
    if (m > 2 * words / m) return false;
    const i64 oo = i64(no) * no, vv = i64(nv) * nv;
    const i64 packed = i64(no) * (no + 1) / 2 * vv;
    if (packed + p * m > words) return false;
    const std::size_t bytes = (packed + p * m) * sizeof(float);
    const char* off = std::getenv("LOUPDFT_GTO_AOCACHE");
    if (off && std::string(off) == "0") return false;
    const char* cap = std::getenv("LOUPDFT_GTO_AOCACHE_GIB");
    if (cap && *cap) {
      const double limit = std::atof(cap) * gib;
      // Give priority to an independently affordable real-Z cache. If
      // it cannot run even alone, the chart may still serve both fields.
      if (!(bytes <= limit) || (zbytes <= limit && bytes + zbytes > limit)) return false;
    }
    const i64 unpack = i64(df.unpack_columns()) * n * (n + 1);
    const i64 transform = unpack + 2LL * n * n;
    // Allow alignment and a complete unpack with at least one RHS.
    const i64 room = i64((ar.capacity() - ar.used()) / sizeof(float)) - 2LL * n * n - (1 << 18);
    if (room < p * m + std::max(transform, m * nv)) return false;
    // One virtual slice of B_{P,ab}, overlapped with either transform
    // scratch or the largest direct-product panel (i=no-1).
    const i64 spare = room - p * oo;
    if (spare < p * i64(nv) + std::max(transform, m)) return false;
    const int largest = int(std::min({i64(nv), (spare - transform) / (p * i64(nv)), spare / (p * i64(nv) + m)}));
    // Equalize the widths of a split chart. The final partial slice
    // otherwise strands most of the scratch needed to group direct
    // contractions without saving a single pass over the auxiliaries.
    const int passes = (nv + largest - 1) / largest;
    const int balanced = (nv + passes - 1) / passes;
    const int pairs = int(oo + no) / 2;
    const i64 spare_packed = spare - p * i64(pairs);
    const int group = int(std::clamp<i64>(spare_packed / (i64(nv) * balanced) - p, 0, std::min(128, pairs)));
    const bool pack = group >= std::max(no, 16) && no >= 8 && nv >= 64 &&
                      spare_packed >= transform + p * i64(nv) * balanced;
    const int tile = pack ? balanced : largest;
    std::size_t free, total;
    LDFT_CUDA(gpuMemGetInfo(&free, &total));
    // Both existing arenas are resident. Part A (PostScfArenaGuard,
    // unfrozen upper bound) and real-Z never overlap, but each overlaps
    // this chart. Leave one whole FP32 unpack cache plus allocator slack.
    const auto post = 22 * sizeof(double) * p * (m + p) + gib;
    const auto extra = sizeof(float) * n * n * p + (64ULL << 20);
    if (bytes + zbytes > std::min(free / 2, total / 3) ||
        bytes + std::max<std::size_t>(post, zbytes) + extra + std::max(total / 10, gib) > free) return false;
    auto alloc = gpuMalloc(reinterpret_cast<void**>(&blocks_), bytes);
    if (alloc == gpuErrorMemoryAllocation) {
      (void)gpuGetLastError();
      return false;
    }
    LDFT_CUDA(alloc);
    size_ = int(m);
    occ_ = no;
    ArenaScope all(ar);
    auto* o = ar.alloc<double>(i64(n) * no);
    auto* v = ar.alloc<double>(i64(n) * nv);
    dev.upload(o, co, i64(n) * no * sizeof(double));
    dev.upload(v, cv, i64(n) * nv * sizeof(double));
    auto* dst = blocks_;
    auto* b = dst + packed;
    {
      ArenaScope scratch(ar);
      auto* bo = ar.alloc<float>(p * m);
      df.mo_ov_tensor_f32(o, no, v, nv, bo);
      parallel_for(dev, p * m, [=] __device__(i64 k) { b[k] = bo[k / m + p * (k % m)]; });
      auto* cross = ar.alloc<float>(m * nv);
      // K-_{ai,bj} = (ab|ij) - (aj|bi). First form the crossed leg
      // as [b,a,j] for fixed i, then reorder to the panel's [b,j,a].
      for (int i = 0; i < no; ++i) {
        const int rows = (i + 1) * nv;
        gemm_batched(dev, 'T', 'N', nv, rows, p, -1.f, bo + i64(i) * nv * p, p, 0,
                     bo, p, 0, 0.f, cross, nv, 0, 1);
        auto* panel = dst + i64(i) * (i + 1) / 2 * vv;
        parallel_for(dev, i64(rows) * nv, [=] __device__(i64 k) {
          const int a = k / rows, j = (k % rows) / nv;
          panel[k] = cross[k % nv + nv * a + vv * j];
        });
      }
    }
    auto* bo = ar.alloc<float>(p * oo);
    df.mo_ov_tensor_f32(o, no, o, no, bo);
    // Each occupied pair uses the same long B_ab contraction. Pack the
    // triangular right sides once and contract adjacent panels together
    // so the same B_ab slab does not have to be streamed for every i.
    float* packed_bo = pack ? ar.alloc<float>(i64(p) * pairs) : nullptr;
    if (pack) {
      df.mark_field_path(GtoDf::GroupedChart);
      parallel_for(dev, i64(p) * pairs, [=] __device__(i64 k) {
        const int ij = k / p;
        const int i = int((sqrt(8. * ij + 1.) - 1.) * .5), j = ij - i * (i + 1) / 2;
        packed_bo[k] = bo[k % p + i64(p) * (i * no + j)];
      });
    }
    auto* bv = ar.alloc<float>(i64(p) * nv * tile);
    for (int first = 0; first < nv; first += tile) {
      const int cols = std::min(tile, nv - first);
      df.mo_ov_tensor_f32(v + i64(first) * n, cols, v, nv, bv);
      ArenaScope scratch(ar);
      if (pack) {
        const int height = nv * cols;
        auto* direct = ar.alloc<float>(i64(height) * group);
        for (int pair = 0; pair < pairs; pair += group) {
          const int count = std::min(group, pairs - pair);
          gemm_batched(dev, 'T', 'N', height, count, p, 1.f, bv, p, 0, packed_bo + i64(pair) * p, p, 0,
                       0.f, direct, height, 0, 1);
          parallel_for(dev, i64(height) * count, [=] __device__(i64 k) {
            const int ij = pair + k / height;
            const int i = int((sqrt(8. * ij + 1.) - 1.) * .5), j = ij - i * (i + 1) / 2;
            const int b = k % nv, a = first + k % height / nv;
            dst[i64(i) * (i + 1) / 2 * vv + b + nv * (j + i64(i + 1) * a)] += direct[k];
          });
        }
        continue;
      }
      auto* direct = ar.alloc<float>(m * cols);
      for (int i = 0; i < no; ++i) {
        const int rows = (i + 1) * nv;
        gemm_batched(dev, 'T', 'N', nv * cols, i + 1, p, 1.f, bv, p, 0, bo + i64(i) * no * p, p, 0,
                     0.f, direct, nv * cols, 0, 1);
        auto* panel = dst + i64(i) * (i + 1) / 2 * vv + i64(rows) * first;
        parallel_for(dev, i64(rows) * cols, [=] __device__(i64 k) {
          const int a = k / rows, j = (k % rows) / nv;
          panel[k] += direct[k % nv + nv * (a + cols * j)];
        });
      }
    }
    return true;
  }

  void apply(GtoDf& df, int m, int count, bool real, const float* input, float* output) const {
    LDFT_REQUIRE(blocks_ && m == size_ && count == (real ? 1 : 3) && input && output,
                 "gto: invalid exchange response product");
    auto& dev = df.device();
    auto& ar = dev.arena();
    ArenaScope scope(ar);
    const auto len = i64(m) * count;
    auto* x = ar.alloc<float>(len);
    auto* y = ar.alloc<float>(len);
    dev.upload(x, input, len * sizeof(float));
    const int no = occ_, nv = m / no;
    const float* b = blocks_;
    for (int i = 0; i < no; ++i) {
      const int done = i * nv, rows = done + nv;
      // Assign the whole lower row, then accumulate the strict upper
      // part into already assigned rows. All work uses the same stream.
      gemm_batched(dev, 'T', 'N', nv, count, rows, 1.f, b, rows, 0, x, m, 0, 0.f, y + done, m, 0, 1);
      if (done) gemm_batched(dev, 'N', 'N', done, count, nv, 1.f, b, rows, 0, x + done, m, 0,
                             1.f, y, m, 0, 1);
      b += i64(rows) * nv;
    }
    if (real) {
      // R_P = B_P^T U. (K+ - 4J)U = K-U + 2 sum_P B_P
      // (R_P^T - 2 tr(R_P) I / lambda_P), B_P = sqrt(lambda_P) B^J_P.
      const int p = df.naux(), oo = no * no;
      const auto* scale = df.window_scale();
      auto* r = ar.alloc<float>(i64(oo) * p);
      gemm_batched(dev, 'T', 'N', no, no, nv, 1.f, b, nv, m, x, nv, 0, 0.f, r, no, oo, p);
      parallel_for(dev, p, [=] __device__(i64 q) {
        float* d = r + oo * q;
        float trace = 0.f;
        for (int i = 0; i < no; ++i) trace += d[(no + 1) * i];
        const float shift = float(2. * trace / (scale[q] * scale[q]));
        for (int i = 0; i < no; ++i) d[(no + 1) * i] -= shift;
      });
      gemm_batched(dev, 'N', 'T', nv, no, no * p, 2.f, b, nv, 0, r, no, 0, 1.f, y, nv, 0, 1);
    }
    dev.download(output, y, len * sizeof(float));
  }
};
}  // namespace ldft::gto
