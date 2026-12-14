// Layer 3 (operators): AO-level fixed-Becke-grid Least-Squares Tensor Hypercontraction (LS-THC) operator (gto_thc.hpp).
//
// References:
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012) (LS-THC).
//   - Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 138, 194107 (2013) (discrete Becke-grid LS-THC).
//   - Song & Martinez, J. Chem. Phys. 147, 161723 (2017) (smooth analytic LS-THC gradients).
#include "operators/gto_thc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/arena.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "core/parallel_for.cuh"
#include "core/phase_timer.hpp"
#include "numerics/blas.hpp"
#include "numerics/dense_solver.hpp"
#include "numerics/ozaki.hpp"
#include "operators/gto_snk.hpp"

namespace ldft::gto {
namespace {

constexpr int kThcChunkPts = 256;          // grid points per spatial chunk for AO-sparse E and pullback
constexpr double kThcAoActiveCut = 1e-14;  // per-chunk active AO screening threshold on |X_{alpha, g}|
constexpr double kThcDenseRatio = 0.85;    // skip AO gather of unpacked B when >= 85% of AOs are active
constexpr double kThcUnpackCap = 256.0 * 1024.0 * 1024.0;

template <class T>
T* gpu_alloc(i64 count) {
  if (count <= 0) return nullptr;
  T* ptr = nullptr;
  LDFT_CUDA(gpuMalloc(reinterpret_cast<void**>(&ptr), static_cast<std::size_t>(count) * sizeof(T)));
  return ptr;
}

void cast_d2f_buf(Device& dev, i64 n, const double* src, float* dst) {
  parallel_for(dev, n, [=] __device__(i64 i) { dst[i] = static_cast<float>(src[i]); });
}

void symmetrize_inplace(Device& dev, int n, double* mat) {
  const i64 ni = n;
  parallel_for(dev, ni * ni, [=] __device__(i64 idx) {
    const i64 r = idx % ni, c = idx / ni;
    if (r < c) {
      const i64 t = c + r * ni;
      const double v = 0.5 * (mat[idx] + mat[t]);
      mat[idx] = v;
      mat[t] = v;
    }
  });
}

void symmetrize_copy(Device& dev, int n, const double* src, double* dst) {
  const i64 ni = n;
  parallel_for(dev, ni * ni, [=] __device__(i64 idx) {
    const i64 r = idx % ni, c = idx / ni;
    dst[idx] = 0.5 * (src[idx] + src[c + r * ni]);
  });
}

void square_and_tikhonov(Device& dev, int n, double lambda, double* mat) {
  const i64 ni = n;
  parallel_for(dev, ni * ni, [=] __device__(i64 idx) {
    const i64 r = idx % ni, c = idx / ni;
    const double p = mat[idx];
    mat[idx] = p * p + (r == c ? lambda : 0.0);
  });
}

void scale_evec_inv_sqrt(Device& dev, int n, const double* evals, double floor_w, double* v) {
  const i64 ni = n;
  parallel_for(dev, ni * ni, [=] __device__(i64 idx) {
    const i64 col = idx / ni;
    const double w = evals[col];
    const double w_eff = w > floor_w ? w : floor_w;
    v[idx] *= rsqrt(w_eff);
  });
}

void build_x_mag_ao(Device& dev, int nao, int nmu, const double* d_x_ao, const double* d_ao_centers,
                    const double* d_pts, double* d_x_mag) {
  const i64 na = nao;
  const i64 nm = na * nmu;
  parallel_for(dev, nm, [=] __device__(i64 idx) {
    const i64 alpha = idx % na;
    const i64 g = idx / na;
    const double xag = d_x_ao[idx];
    const double rx = d_pts[4LL * g + 0];
    const double ry = d_pts[4LL * g + 1];
    const double rz = d_pts[4LL * g + 2];
    const double Rx = d_ao_centers[3LL * alpha + 0];
    const double Ry = d_ao_centers[3LL * alpha + 1];
    const double Rz = d_ao_centers[3LL * alpha + 2];
    d_x_mag[idx] = 0.5 * (Ry * rz - Rz * ry) * xag;
    d_x_mag[nm + idx] = 0.5 * (Rz * rx - Rx * rz) * xag;
    d_x_mag[2 * nm + idx] = 0.5 * (Rx * ry - Ry * rx) * xag;
  });
}

// Compute per-chunk max_{g in chunk} |X_{alpha, g}| for active AO screening.
void compute_chunk_ao_max(Device& dev, int nao, int nchunks, const double* d_x_ao, const int* d_pts_perm,
                          const int* d_p0, const int* d_pn, double* d_ao_max) {
  const i64 na = nao;
  parallel_for(dev, static_cast<i64>(nchunks) * na, [=] __device__(i64 idx) {
    const i64 alpha = idx % na;
    const int c = static_cast<int>(idx / na);
    const int p0 = d_p0[c];
    const int pn = d_pn[c];
    double mx = 0.0;
    for (int k = 0; k < pn; ++k) {
      const int g = d_pts_perm[p0 + k];
      const double v = fabs(d_x_ao[alpha + na * g]);
      if (v > mx) mx = v;
    }
    d_ao_max[idx] = mx;
  });
}

void gather_x_chunk(Device& dev, int nao, int na, int kb, bool dense, const double* d_x_ao, const int* d_act,
                    const int* d_pts, double* d_x_sub) {
  const i64 na_i = na, nao_i = nao;
  parallel_for(dev, na_i * kb, [=] __device__(i64 idx) {
    const i64 a = idx % na_i;
    const i64 k = idx / na_i;
    const int alpha = dense ? static_cast<int>(a) : d_act[a];
    const int g = d_pts[k];
    d_x_sub[idx] = d_x_ao[alpha + nao_i * g];
  });
}

void gather_u_sub(Device& dev, int nao, int na, int pb, const double* d_u, const int* d_act, double* d_u_sub) {
  const i64 na_i = na, nao_i = nao, pb_i = pb;
  parallel_for(dev, na_i * pb_i * na_i, [=] __device__(i64 idx) {
    const i64 a = idx % na_i;
    const i64 q = idx / na_i;
    const i64 p = q % pb_i;
    const i64 b = q / pb_i;
    d_u_sub[idx] = d_u[d_act[a] + nao_i * (p + pb_i * d_act[b])];
  });
}

void gather_u_cols_active(Device& dev, int nao, int na, int pb, const double* d_u, const int* d_act,
                          double* d_u_act) {
  const i64 nao_i = nao, pb_i = pb;
  parallel_for(dev, nao_i * pb_i * na, [=] __device__(i64 idx) {
    const i64 alpha = idx % nao_i;
    const i64 q = idx / nao_i;
    const i64 p = q % pb_i;
    const i64 b = q / pb_i;
    d_u_act[idx] = d_u[alpha + nao_i * (p + pb_i * d_act[b])];
  });
}

void zero_e_cols(Device& dev, int p0, int pb, int naux, int kb, const int* d_pts, double* d_e) {
  const i64 pb_i = pb, naux_i = naux;
  parallel_for(dev, pb_i * kb, [=] __device__(i64 idx) {
    const i64 p = idx % pb_i;
    const i64 k = idx / pb_i;
    d_e[(p0 + p) + naux_i * d_pts[k]] = 0.0;
  });
}

// Coalesced 32-lane dot product: E[p0 + p, pts[k]] = sum_{a=0}^{na-1} x_sub[a, k] * t_buf[a + na * (p + pb * k)].
// Portable across CUDA (warp=32) and AMD ROCm (wave32/wave64 via shfl_xor32 in core/gpu_api.hpp).
__global__ LDFT_HIP_BOUNDS(128) void contract_e_chunk_kernel(
    const double* __restrict__ x_sub, const double* __restrict__ t_buf, const int* __restrict__ pts, int na, int pb,
    int kb, int p0, int naux, double* __restrict__ e_out) {
  const i64 group = static_cast<i64>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const i64 total = static_cast<i64>(pb) * kb;
  if (group >= total) return;
  const int p = static_cast<int>(group % pb);
  const int k = static_cast<int>(group / pb);
  const double* xk = x_sub + static_cast<i64>(k) * na;
  const double* tpk = t_buf + (static_cast<i64>(k) * pb + p) * na;
  double acc = 0.0;
  for (int a = lane; a < na; a += 32) acc += xk[a] * tpk[a];
  acc += shfl_xor32(acc, 16);
  acc += shfl_xor32(acc, 8);
  acc += shfl_xor32(acc, 4);
  acc += shfl_xor32(acc, 2);
  acc += shfl_xor32(acc, 1);
  if (lane == 0) {
    const int g = pts[k];
    e_out[(p0 + p) + static_cast<i64>(naux) * g] = acc;
  }
}

void launch_contract_e_chunk(Device& dev, const double* x_sub, const double* t_buf, const int* pts, int na, int pb,
                             int kb, int p0, int naux, double* e_out) {
  const i64 total = static_cast<i64>(pb) * kb;
  if (total <= 0) return;
  const i64 blocks = (total + 3) / 4;
  LDFT_REQUIRE(blocks < (i64(1) << 31), "GtoThc: contract_e_chunk grid too large");
  contract_e_chunk_kernel<<<static_cast<unsigned>(blocks), 128, 0, dev.stream()>>>(
      x_sub, t_buf, pts, na, pb, kb, p0, naux, e_out);
  LDFT_CUDA(gpuGetLastError());
}

void build_q_pullback(Device& dev, int nao, int naux, int p0, int pb, int na, int kb, bool dense,
                      const double* e_bar, const double* x_ao, const int* act, const int* pts, double* q_buf) {
  const i64 K = static_cast<i64>(pb) * na;
  const i64 nao_i = nao, naux_i = naux;
  parallel_for(dev, K * kb, [=] __device__(i64 idx) {
    const i64 row = idx % K;
    const i64 k = idx / K;
    const int p = static_cast<int>(row % pb);
    const int b = static_cast<int>(row / pb);
    const int beta = dense ? b : act[b];
    const int g = pts[k];
    q_buf[idx] = e_bar[(p0 + p) + naux_i * g] * x_ao[beta + nao_i * g];
  });
}

void scatter_add_x_bar(Device& dev, int nao, int kb, const double* x_chunk, const int* pts, double* x_bar) {
  const i64 nao_i = nao;
  parallel_for(dev, nao_i * kb, [=] __device__(i64 idx) {
    const i64 alpha = idx % nao_i;
    const i64 k = idx / nao_i;
    const int g = pts[k];
    x_bar[alpha + nao_i * g] += x_chunk[idx];
  });
}

void compute_gp_from_m_and_p(Device& dev, int n, const double* m_buf, double* gp_buf) {
  // G_S = -(M + M^T), G_P = 2 * G_S o P (gp_buf enters holding P = X^T X and exits holding G_P).
  const i64 ni = n;
  parallel_for(dev, ni * ni, [=] __device__(i64 idx) {
    const i64 r = idx % ni, c = idx / ni;
    const double gs = -(m_buf[r + c * ni] + m_buf[c + r * ni]);
    gp_buf[idx] = 2.0 * gs * gp_buf[idx];
  });
}

// Match GtoDf::build's pblk_ formula for split host/device staging when nd_ < naux.
int df_host_pblk(int nao, int naux) {
  const char* ub_env = std::getenv("LOUPDFT_GTO_UNPACK_MB");
  const double ubytes = ub_env ? std::atof(ub_env) * 1024.0 * 1024.0 : 1024.0 * 1024.0 * 1024.0;
  const double nn = static_cast<double>(nao) * nao;
  return static_cast<int>(std::max<double>(1.0, std::min<double>(naux, ubytes / (8.0 * std::max(nn, 1.0)))));
}

// 3D spatial cell hash key for O(N) short-range Z_sr neighbor search (handles arbitrarily separated fragments).
struct CellKey {
  i64 x, y, z;
  bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

struct CellKeyHash {
  std::size_t operator()(const CellKey& k) const noexcept {
    std::uint64_t h = static_cast<std::uint64_t>(k.x) * 73856093ULL;
    h ^= static_cast<std::uint64_t>(k.y) * 19349663ULL;
    h ^= static_cast<std::uint64_t>(k.z) * 83492791ULL;
    return static_cast<std::size_t>(h);
  }
};

__device__ inline void sift_down_sr(SrThcPair* arr, int root, int limit) {
  while (true) {
    int child = 2 * root + 1;
    if (child >= limit) break;
    if (child + 1 < limit && arr[child].h < arr[child + 1].h) ++child;
    if (arr[root].h < arr[child].h) {
      const SrThcPair tmp = arr[root];
      arr[root] = arr[child];
      arr[child] = tmp;
      root = child;
    } else {
      break;
    }
  }
}

__device__ inline void sort_sr_pairs_by_h(SrThcPair* arr, int n) {
  for (int i = n / 2 - 1; i >= 0; --i) sift_down_sr(arr, i, n);
  for (int end = n - 1; end > 0; --end) {
    const SrThcPair tmp = arr[0];
    arr[0] = arr[end];
    arr[end] = tmp;
    sift_down_sr(arr, 0, end);
  }
}

void count_sr_pairs_gpu(Device& dev, int nmu, const double* d_pts_xyz, const int* d_cell_of_pt,
                        const int* d_cell_off, const int* d_cell_pts, const int* d_nbr_off, const int* d_nbrs,
                        const double* d_z_full, const double* d_z_lr, double rcut2, double thr, int* d_row_cnt) {
  const i64 nm = nmu;
  parallel_for(dev, nm, [=] __device__(i64 g_i) {
    const int g = static_cast<int>(g_i);
    const double gx = d_pts_xyz[3LL * g + 0];
    const double gy = d_pts_xyz[3LL * g + 1];
    const double gz = d_pts_xyz[3LL * g + 2];
    const int cid = d_cell_of_pt[g];
    int cnt = 0;
    for (int ni = d_nbr_off[cid], nend = d_nbr_off[cid + 1]; ni < nend; ++ni) {
      const int ncid = d_nbrs[ni];
      for (int pi = d_cell_off[ncid], pend = d_cell_off[ncid + 1]; pi < pend; ++pi) {
        const int h = d_cell_pts[pi];
        const double dx = gx - d_pts_xyz[3LL * h + 0];
        const double dy = gy - d_pts_xyz[3LL * h + 1];
        const double dz = gz - d_pts_xyz[3LL * h + 2];
        if (dx * dx + dy * dy + dz * dz > rcut2) continue;
        const double z_sr = d_z_full[g + nm * h] - d_z_lr[g + nm * h];
        if (fabs(z_sr) > thr) ++cnt;
      }
    }
    d_row_cnt[g] = cnt;
  });
}

void fill_sr_pairs_gpu(Device& dev, int nmu, const double* d_pts_xyz, const int* d_cell_of_pt,
                       const int* d_cell_off, const int* d_cell_pts, const int* d_nbr_off, const int* d_nbrs,
                       const double* d_z_full, const double* d_z_lr, double rcut2, double thr,
                       const int* d_row_off, SrThcPair* d_out) {
  const i64 nm = nmu;
  parallel_for(dev, nm, [=] __device__(i64 g_i) {
    const int g = static_cast<int>(g_i);
    const int beg = d_row_off[g];
    const int expected = d_row_off[g + 1] - beg;
    if (expected <= 0) return;
    const double gx = d_pts_xyz[3LL * g + 0];
    const double gy = d_pts_xyz[3LL * g + 1];
    const double gz = d_pts_xyz[3LL * g + 2];
    const int cid = d_cell_of_pt[g];
    SrThcPair* row = d_out + beg;
    int pos = 0;
    for (int ni = d_nbr_off[cid], nend = d_nbr_off[cid + 1]; ni < nend; ++ni) {
      const int ncid = d_nbrs[ni];
      for (int pi = d_cell_off[ncid], pend = d_cell_off[ncid + 1]; pi < pend; ++pi) {
        const int h = d_cell_pts[pi];
        const double dx = gx - d_pts_xyz[3LL * h + 0];
        const double dy = gy - d_pts_xyz[3LL * h + 1];
        const double dz = gz - d_pts_xyz[3LL * h + 2];
        if (dx * dx + dy * dy + dz * dz > rcut2) continue;
        const double z_sr = d_z_full[g + nm * h] - d_z_lr[g + nm * h];
        if (fabs(z_sr) > thr) {
          row[pos++] = SrThcPair{g, h, z_sr};
        }
      }
    }
    if (pos > 1) sort_sr_pairs_by_h(row, pos);
  });
}

struct ChunkDesc {
  int p0, n, a0, na;
  bool dense;
};

// Synchronizes cross-stream accesses to arena buffer `d_u` when df.device() is a distinct Device
// (different stream on the same physical GPU) from `dev`. Portable across CUDA & ROCm/HIP.
struct CrossStreamSync {
  gpuStream_t dev_stream = nullptr;
  gpuStream_t df_stream = nullptr;
  gpuEvent_t to_df = nullptr;
  gpuEvent_t from_df = nullptr;
  bool active = false;

  CrossStreamSync(Device& dev, const GtoDf& df) {
    Device& df_dev = const_cast<GtoDf&>(df).device();
    LDFT_REQUIRE(df_dev.id() == dev.id(),
                 "GtoThc: df device (" << df_dev.id() << ") != target device (" << dev.id() << ")");
    if (&df_dev != &dev && df_dev.stream() != dev.stream()) {
      dev_stream = dev.stream();
      df_stream = df_dev.stream();
      LDFT_CUDA(gpuEventCreateWithFlags(&to_df, gpuEventDisableTiming));
      gpuError_t e = gpuEventCreateWithFlags(&from_df, gpuEventDisableTiming);
      if (e != gpuSuccess) {
        (void)gpuEventDestroy(to_df);
        to_df = nullptr;
        LDFT_CUDA(e);
      }
      active = true;
    }
  }
  ~CrossStreamSync() {
    if (to_df) (void)gpuEventDestroy(to_df);
    if (from_df) (void)gpuEventDestroy(from_df);
  }
  CrossStreamSync(const CrossStreamSync&) = delete;
  CrossStreamSync& operator=(const CrossStreamSync&) = delete;

  void before_df() const {
    if (!active) return;
    LDFT_CUDA(gpuEventRecord(to_df, dev_stream));
    LDFT_CUDA(gpuStreamWaitEvent(df_stream, to_df, 0));
  }
  void after_df() const {
    if (!active) return;
    LDFT_CUDA(gpuEventRecord(from_df, df_stream));
    LDFT_CUDA(gpuStreamWaitEvent(dev_stream, from_df, 0));
  }
};

// Build E_{P, g} = sum_{alpha, beta} B_{P, alpha beta} X_{alpha, g} X_{beta, g} (naux x nmu, col-major)
// by streaming unpacked auxiliary blocks of `df` against spatially chunked active AOs (O(N^3) worst-case,
// O(N^2) asymptotically; never stores unpacked B_{P, alpha beta} for all P simultaneously).
void build_e_matrix(Device& dev, const GtoDf& df, int nao, const double* d_x_ao,
                    const std::vector<ChunkDesc>& chunks, const int* d_chunk_pts, const int* d_chunk_act,
                    int max_chunk_n, int max_chunk_na, int max_sparse_na, bool any_sparse, double* d_e) {
  CrossStreamSync sync(dev, df);
  const int naux = df.naux();
  const int nd = std::clamp(df.b_device_cols(), 0, naux);
  const int pblk_host = (nd < naux) ? df_host_pblk(nao, naux) : 0;

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  const std::size_t avail = ar.capacity() - ar.used();
  const i64 nn = static_cast<i64>(nao) * nao;
  const i64 na2 = any_sparse ? static_cast<i64>(max_sparse_na) * max_sparse_na : 0;
  const std::size_t per_p = static_cast<std::size_t>(nn + na2 + static_cast<i64>(max_chunk_na) * max_chunk_n) *
                            sizeof(double);
  const double budget = std::min<double>(kThcUnpackCap, 0.35 * static_cast<double>(avail));
  int pstep_dev = 1;
  if (nd > 0) {
    pstep_dev = static_cast<int>(std::clamp<double>(budget / std::max<double>(static_cast<double>(per_p), 1.0), 1.0,
                                                    static_cast<double>(nd)));
  }
  const int max_pb = (nd < naux) ? std::max(pstep_dev, pblk_host) : pstep_dev;

  double* d_u = ar.alloc<double>(nn * max_pb);
  double* d_u_sub = any_sparse ? ar.alloc<double>(static_cast<i64>(max_sparse_na) * max_sparse_na * max_pb) : nullptr;
  const std::size_t rem_bytes = ar.capacity() - ar.used();
  const i64 t_per_k = static_cast<i64>(max_chunk_na) * (max_pb + 1);
  const int kb_cap = static_cast<int>(std::clamp<i64>(
      static_cast<i64>((0.40 * static_cast<double>(rem_bytes)) / (static_cast<double>(std::max<i64>(t_per_k, 1)) * 8.0)),
      1, std::max(max_chunk_n, 1)));
  double* d_x_sub = ar.alloc<double>(static_cast<i64>(max_chunk_na) * kb_cap);
  double* d_t = ar.alloc<double>(static_cast<i64>(max_chunk_na) * max_pb * kb_cap);

  auto process_aux_block = [&](int p0, int pb) {
    sync.before_df();
    df.unpack(p0, pb, d_u);
    sync.after_df();
    for (const ChunkDesc& ch : chunks) {
      if (ch.n <= 0) continue;
      if (ch.na <= 0) {
        zero_e_cols(dev, p0, pb, naux, ch.n, d_chunk_pts + ch.p0, d_e);
        continue;
      }
      const double* u_use = d_u;
      if (!ch.dense) {
        gather_u_sub(dev, nao, ch.na, pb, d_u, d_chunk_act + ch.a0, d_u_sub);
        u_use = d_u_sub;
      }
      for (int k0 = 0; k0 < ch.n; k0 += kb_cap) {
        const int kb = std::min(kb_cap, ch.n - k0);
        const int* pts_k = d_chunk_pts + ch.p0 + k0;
        gather_x_chunk(dev, nao, ch.na, kb, ch.dense, d_x_ao, ch.dense ? nullptr : (d_chunk_act + ch.a0), pts_k,
                       d_x_sub);
        // T[(a + na * p), k] = sum_b B_{p0+p, act[a], act[b]} * X_{act[b], pts[k]}
        gemm_f64(dev, 'N', 'N', ch.na * pb, kb, ch.na, 1.0, u_use, ch.na * pb, d_x_sub, ch.na, 0.0, d_t, ch.na * pb);
        // E[p0 + p, pts[k]] = sum_a X_{act[a], pts[k]} * T[(a + na * p), k]
        launch_contract_e_chunk(dev, d_x_sub, d_t, pts_k, ch.na, pb, kb, p0, naux, d_e);
      }
    }
  };

  for (int p0 = 0; p0 < nd; p0 += pstep_dev) {
    process_aux_block(p0, std::min(pstep_dev, nd - p0));
  }
  for (int p0 = nd; p0 < naux; p0 += pblk_host) {
    process_aux_block(p0, std::min(pblk_host, naux - p0));
  }
}

}  // namespace

GtoThc::GtoThc(Device& dev, const GtoDf& df_lr, const std::vector<double>& points,
               const double* ao_centers, const GtoDf* df_full, ThcOptions opt)
    : dev_(dev), df_lr_(df_lr), opt_(opt) {
  LDFT_REQUIRE(points.size() % 4 == 0, "GtoThc: points length must be a multiple of 4 [x, y, z, w]");
  nao_ = df_lr.nao();
  nmu_ = static_cast<int>(points.size() / 4);
  naux_lr_ = df_lr.naux();
  naux_full_ = df_full ? df_full->naux() : 0;
  LDFT_REQUIRE(nao_ > 0 && nmu_ > 0 && naux_lr_ > 0,
               "GtoThc: empty orbital basis, THC grid, or LR auxiliary fit");
  LDFT_REQUIRE(const_cast<GtoDf&>(df_lr).device().id() == dev_.id(), "GtoThc: df_lr device mismatch");
  LDFT_REQUIRE(!df_lr.direct(), "GtoThc: df_lr must use stored B (not direct mode)");
  LDFT_REQUIRE(opt_.tikhonov > 0.0, "GtoThc: ThcOptions::tikhonov must be strictly positive");
  if (df_full) {
    LDFT_REQUIRE(const_cast<GtoDf*>(df_full)->device().id() == dev_.id(), "GtoThc: df_full device mismatch");
    LDFT_REQUIRE(df_full->nao() == nao_, "GtoThc: df_full nao (" << df_full->nao() << ") != df_lr nao (" << nao_ << ")");
    LDFT_REQUIRE(naux_full_ > 0, "GtoThc: df_full has zero auxiliary functions");
    LDFT_REQUIRE(!df_full->direct(), "GtoThc: df_full must use stored B (not direct mode)");
  }
  if (opt_.build_mag) {
    LDFT_REQUIRE(ao_centers != nullptr, "GtoThc: build_mag=true requires ao_centers[nao * 3]");
  }

  dev_.make_current();
  PhaseTimer pt(dev_, "gto_thc_build");

  try {
    const i64 n_x = static_cast<i64>(nao_) * nmu_;
    const i64 n_zz = static_cast<i64>(nmu_) * nmu_;
    const i64 n_tlr = static_cast<i64>(naux_lr_) * nmu_;

    // 1. AO collocation matrix X_{alpha, g} = w_g^{1/4} chi_alpha(r_g) (Parrish et al., JCP 137, 224106 (2012)).
    d_x_ao_ = gpu_alloc<double>(n_x);
    d_x_ao_f32_ = gpu_alloc<float>(n_x);
    eval_ao_on_points(dev_, df_lr_, points, d_x_ao_, /*weight_quarter_root=*/true);
    cast_d2f_buf(dev_, n_x, d_x_ao_, d_x_ao_f32_);

    if (opt_.build_mag) {
      d_x_mag_ = gpu_alloc<double>(3 * n_x);
      ArenaScope sc_mag(dev_.arena());
      double* d_ao_c = dev_.arena().alloc<double>(static_cast<i64>(nao_) * 3);
      double* d_pts = dev_.arena().alloc<double>(static_cast<i64>(nmu_) * 4);
      dev_.upload(d_ao_c, ao_centers, static_cast<std::size_t>(nao_) * 3 * sizeof(double));
      dev_.upload(d_pts, points.data(), static_cast<std::size_t>(nmu_) * 4 * sizeof(double));
      build_x_mag_ao(dev_, nao_, nmu_, d_x_ao_, d_ao_c, d_pts, d_x_mag_);
    }
    pt.mark("x_ao");

    // 2. Spatial bisection of THC grid points and active AO lists from |X_{alpha, g}| for O(N^2)-O(N^3) E build.
    std::vector<int> perm(nmu_);
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<std::pair<int, int>> ranges;
    std::vector<std::pair<int, int>> stack{{0, nmu_}};
    while (!stack.empty()) {
      auto [b, e] = stack.back();
      stack.pop_back();
      if (e - b <= kThcChunkPts) {
        if (e > b) ranges.push_back({b, e});
        continue;
      }
      double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
      for (int i = b; i < e; ++i) {
        const i64 src = 4LL * perm[i];
        for (int ax = 0; ax < 3; ++ax) {
          lo[ax] = std::min(lo[ax], points[src + ax]);
          hi[ax] = std::max(hi[ax], points[src + ax]);
        }
      }
      int split_ax = 0;
      for (int ax = 1; ax < 3; ++ax) {
        if (hi[ax] - lo[ax] > hi[split_ax] - lo[split_ax]) split_ax = ax;
      }
      const int mid = b + (e - b) / 2;
      std::nth_element(perm.begin() + b, perm.begin() + mid, perm.begin() + e,
                       [&](int i, int j) { return points[4LL * i + split_ax] < points[4LL * j + split_ax]; });
      stack.push_back({mid, e});
      stack.push_back({b, mid});
    }
    d_chunk_pts_ = gpu_alloc<int>(nmu_);
    dev_.upload(d_chunk_pts_, perm.data(), static_cast<std::size_t>(nmu_) * sizeof(int));

    const int nchunks = static_cast<int>(ranges.size());
    std::vector<int> h_p0(nchunks), h_pn(nchunks);
    for (int c = 0; c < nchunks; ++c) {
      h_p0[c] = ranges[c].first;
      h_pn[c] = ranges[c].second - ranges[c].first;
    }
    std::vector<double> h_ao_max(static_cast<std::size_t>(nchunks) * nao_);
    {
      ArenaScope sc_ch(dev_.arena());
      int* d_p0 = dev_.arena().alloc<int>(nchunks);
      int* d_pn = dev_.arena().alloc<int>(nchunks);
      double* d_ao_max = dev_.arena().alloc<double>(static_cast<i64>(nchunks) * nao_);
      dev_.upload(d_p0, h_p0.data(), static_cast<std::size_t>(nchunks) * sizeof(int));
      dev_.upload(d_pn, h_pn.data(), static_cast<std::size_t>(nchunks) * sizeof(int));
      compute_chunk_ao_max(dev_, nao_, nchunks, d_x_ao_, d_chunk_pts_, d_p0, d_pn, d_ao_max);
      dev_.download(h_ao_max.data(), d_ao_max, static_cast<std::size_t>(nchunks) * nao_ * sizeof(double));
    }

    std::vector<int> h_act;
    chunks_.reserve(nchunks);
    std::vector<ChunkDesc> cdescs;
    cdescs.reserve(nchunks);
    for (int c = 0; c < nchunks; ++c) {
      SpatialChunk ch{};
      ch.p0 = h_p0[c];
      ch.n = h_pn[c];
      int cnt = 0;
      const double* row = h_ao_max.data() + static_cast<std::size_t>(c) * nao_;
      for (int a = 0; a < nao_; ++a) {
        if (row[a] > kThcAoActiveCut) ++cnt;
      }
      if (cnt == 0) {
        ch.na = 0;
        ch.dense = false;
      } else if (nao_ <= 64 || static_cast<double>(cnt) >= kThcDenseRatio * nao_) {
        ch.na = nao_;
        ch.dense = true;
      } else {
        ch.a0 = static_cast<int>(h_act.size());
        ch.na = cnt;
        ch.dense = false;
        any_sparse_chunk_ = true;
        max_sparse_na_ = std::max(max_sparse_na_, cnt);
        for (int a = 0; a < nao_; ++a) {
          if (row[a] > kThcAoActiveCut) h_act.push_back(a);
        }
      }
      max_chunk_n_ = std::max(max_chunk_n_, ch.n);
      max_chunk_na_ = std::max(max_chunk_na_, ch.na);
      chunks_.push_back(ch);
      cdescs.push_back(ChunkDesc{ch.p0, ch.n, ch.a0, ch.na, ch.dense});
    }
    if (!h_act.empty()) {
      d_chunk_act_ = gpu_alloc<int>(static_cast<i64>(h_act.size()));
      dev_.upload(d_chunk_act_, h_act.data(), h_act.size() * sizeof(int));
    }

    // 3. Smooth C^inf Tikhonov inverse S^-1 = (S_thc + lambda I)^-1, S_thc = (X^T X) o (X^T X)
    //    (Song & Martinez, JCP 147, 161723 (2017)).
    d_sinv_ = gpu_alloc<double>(n_zz);
    {
      ArenaScope sc_s(dev_.arena());
      double* d_s = dev_.arena().alloc<double>(n_zz);
      gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_s, nmu_);
      square_and_tikhonov(dev_, nmu_, opt_.tikhonov, d_s);
      const int info = dense_solver::cholesky_upper_inv_real(dev_, d_s, nmu_);
      if (info == 0) {
        gemm_f64(dev_, 'N', 'T', nmu_, nmu_, nmu_, 1.0, d_s, nmu_, d_s, nmu_, 0.0, d_sinv_, nmu_);
      } else {
        // Fallback for extreme condition numbers: exact spectral inverse of (S_thc + lambda I).
        gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_s, nmu_);
        square_and_tikhonov(dev_, nmu_, opt_.tikhonov, d_s);
        double* d_evals = dev_.arena().alloc<double>(nmu_);
        dense_solver::syevd_real(dev_, d_s, nmu_, d_evals);
        scale_evec_inv_sqrt(dev_, nmu_, d_evals, opt_.tikhonov, d_s);
        gemm_f64(dev_, 'N', 'T', nmu_, nmu_, nmu_, 1.0, d_s, nmu_, d_s, nmu_, 0.0, d_sinv_, nmu_);
      }
      symmetrize_inplace(dev_, nmu_, d_sinv_);
    }
    pt.mark("sinv");

    // 4. Long-range LS-THC factors Theta_lr = E_lr S^-1 and symmetric PSD Z_lr = Theta_lr^T Theta_lr.
    d_theta_lr_ = gpu_alloc<double>(n_tlr);
    d_theta_lr_f32_ = gpu_alloc<float>(n_tlr);
    d_z_lr_ = gpu_alloc<double>(n_zz);
    d_z_lr_f32_ = gpu_alloc<float>(n_zz);
    {
      ArenaScope sc_lr(dev_.arena());
      double* d_e_lr = dev_.arena().alloc<double>(n_tlr);
      build_e_matrix(dev_, df_lr_, nao_, d_x_ao_, cdescs, d_chunk_pts_, d_chunk_act_, max_chunk_n_,
                     max_chunk_na_, max_sparse_na_, any_sparse_chunk_, d_e_lr);
      gemm_f64(dev_, 'N', 'N', naux_lr_, nmu_, nmu_, 1.0, d_e_lr, naux_lr_, d_sinv_, nmu_, 0.0, d_theta_lr_,
               naux_lr_);
    }
    cast_d2f_buf(dev_, n_tlr, d_theta_lr_, d_theta_lr_f32_);
    gemm_f64(dev_, 'T', 'N', nmu_, nmu_, naux_lr_, 1.0, d_theta_lr_, naux_lr_, d_theta_lr_, naux_lr_, 0.0, d_z_lr_,
             nmu_);
    symmetrize_inplace(dev_, nmu_, d_z_lr_);
    cast_d2f_buf(dev_, n_zz, d_z_lr_, d_z_lr_f32_);
    pt.mark("z_lr");

    // 5. Optional full-Coulomb LS-THC factors Theta_full, Z_full and O(N)-sparse Z_sr = Z_full - Z_lr.
    if (df_full) {
      const i64 n_tfull = static_cast<i64>(naux_full_) * nmu_;
      d_theta_full_ = gpu_alloc<double>(n_tfull);
      d_theta_full_f32_ = gpu_alloc<float>(n_tfull);
      d_z_full_ = gpu_alloc<double>(n_zz);
      d_z_full_f32_ = gpu_alloc<float>(n_zz);
      {
        ArenaScope sc_full(dev_.arena());
        double* d_e_full = dev_.arena().alloc<double>(n_tfull);
        build_e_matrix(dev_, *df_full, nao_, d_x_ao_, cdescs, d_chunk_pts_, d_chunk_act_, max_chunk_n_,
                       max_chunk_na_, max_sparse_na_, any_sparse_chunk_, d_e_full);
        gemm_f64(dev_, 'N', 'N', naux_full_, nmu_, nmu_, 1.0, d_e_full, naux_full_, d_sinv_, nmu_, 0.0, d_theta_full_,
                 naux_full_);
      }
      cast_d2f_buf(dev_, n_tfull, d_theta_full_, d_theta_full_f32_);
      gemm_f64(dev_, 'T', 'N', nmu_, nmu_, naux_full_, 1.0, d_theta_full_, naux_full_, d_theta_full_, naux_full_, 0.0,
               d_z_full_, nmu_);
      symmetrize_inplace(dev_, nmu_, d_z_full_);
      cast_d2f_buf(dev_, n_zz, d_z_full_, d_z_full_f32_);
      pt.mark("z_full");

      if (opt_.sr_omega > 0.0) {
        const double rcut = (opt_.sr_rcut_mult > 0.0) ? (opt_.sr_rcut_mult / opt_.sr_omega) : 0.0;
        const double rcut2 = rcut * rcut;
        // Pad cell width slightly above rcut so floating-point rounding never skips a boundary neighbor.
        const double cell_h = std::max(rcut * (1.0 + 1.0e-9), 1.0e-6);
        const double inv_h = 1.0 / cell_h;

        double rmin[3] = {points[0], points[1], points[2]};
        std::vector<double> h_xyz(static_cast<std::size_t>(nmu_) * 3);
        for (int g = 0; g < nmu_; ++g) {
          const double x = points[4LL * g + 0];
          const double y = points[4LL * g + 1];
          const double z = points[4LL * g + 2];
          h_xyz[3LL * g + 0] = x;
          h_xyz[3LL * g + 1] = y;
          h_xyz[3LL * g + 2] = z;
          rmin[0] = std::min(rmin[0], x);
          rmin[1] = std::min(rmin[1], y);
          rmin[2] = std::min(rmin[2], z);
        }

        std::unordered_map<CellKey, int, CellKeyHash> cell_map;
        cell_map.reserve(static_cast<std::size_t>(nmu_) / 4 + 16);
        std::vector<CellKey> cell_keys;
        std::vector<std::vector<int>> cell_buckets;
        std::vector<int> h_cell_of_pt(nmu_);
        for (int g = 0; g < nmu_; ++g) {
          const CellKey key{
              static_cast<i64>(std::floor((h_xyz[3LL * g + 0] - rmin[0]) * inv_h)),
              static_cast<i64>(std::floor((h_xyz[3LL * g + 1] - rmin[1]) * inv_h)),
              static_cast<i64>(std::floor((h_xyz[3LL * g + 2] - rmin[2]) * inv_h)),
          };
          auto [it, inserted] = cell_map.emplace(key, static_cast<int>(cell_keys.size()));
          if (inserted) {
            cell_keys.push_back(key);
            cell_buckets.emplace_back();
          }
          const int cid = it->second;
          h_cell_of_pt[g] = cid;
          cell_buckets[cid].push_back(g);
        }

        const int ncells = static_cast<int>(cell_keys.size());
        std::vector<int> h_cell_off(ncells + 1, 0);
        std::vector<int> h_cell_pts;
        h_cell_pts.reserve(nmu_);
        for (int c = 0; c < ncells; ++c) {
          h_cell_off[c] = static_cast<int>(h_cell_pts.size());
          h_cell_pts.insert(h_cell_pts.end(), cell_buckets[c].begin(), cell_buckets[c].end());
        }
        h_cell_off[ncells] = static_cast<int>(h_cell_pts.size());

        std::vector<int> h_nbr_off(ncells + 1, 0);
        std::vector<int> h_nbrs;
        h_nbrs.reserve(static_cast<std::size_t>(ncells) * 27);
        for (int c = 0; c < ncells; ++c) {
          h_nbr_off[c] = static_cast<int>(h_nbrs.size());
          const CellKey& k = cell_keys[c];
          for (i64 dx = -1; dx <= 1; ++dx) {
            for (i64 dy = -1; dy <= 1; ++dy) {
              for (i64 dz = -1; dz <= 1; ++dz) {
                auto it = cell_map.find(CellKey{k.x + dx, k.y + dy, k.z + dz});
                if (it != cell_map.end()) h_nbrs.push_back(it->second);
              }
            }
          }
        }
        h_nbr_off[ncells] = static_cast<int>(h_nbrs.size());

        ArenaScope sc_sr(dev_.arena());
        auto& ar = dev_.arena();
        double* d_xyz = ar.alloc<double>(static_cast<i64>(nmu_) * 3);
        int* d_cell_of_pt = ar.alloc<int>(nmu_);
        int* d_cell_off = ar.alloc<int>(ncells + 1);
        int* d_cell_pts = ar.alloc<int>(nmu_);
        int* d_nbr_off = ar.alloc<int>(ncells + 1);
        int* d_nbrs = ar.alloc<int>(std::max<i64>(1, static_cast<i64>(h_nbrs.size())));
        int* d_row_cnt = ar.alloc<int>(nmu_);
        int* d_row_off = ar.alloc<int>(nmu_ + 1);

        dev_.upload(d_xyz, h_xyz.data(), h_xyz.size() * sizeof(double));
        dev_.upload(d_cell_of_pt, h_cell_of_pt.data(), h_cell_of_pt.size() * sizeof(int));
        dev_.upload(d_cell_off, h_cell_off.data(), h_cell_off.size() * sizeof(int));
        dev_.upload(d_cell_pts, h_cell_pts.data(), h_cell_pts.size() * sizeof(int));
        dev_.upload(d_nbr_off, h_nbr_off.data(), h_nbr_off.size() * sizeof(int));
        if (!h_nbrs.empty()) dev_.upload(d_nbrs, h_nbrs.data(), h_nbrs.size() * sizeof(int));

        count_sr_pairs_gpu(dev_, nmu_, d_xyz, d_cell_of_pt, d_cell_off, d_cell_pts, d_nbr_off, d_nbrs, d_z_full_,
                           d_z_lr_, rcut2, opt_.sr_pair_thr, d_row_cnt);
        std::vector<int> h_row_cnt(nmu_);
        dev_.download(h_row_cnt.data(), d_row_cnt, static_cast<std::size_t>(nmu_) * sizeof(int));

        std::vector<int> h_row_off(nmu_ + 1, 0);
        i64 total_pairs = 0;
        for (int g = 0; g < nmu_; ++g) {
          h_row_off[g] = static_cast<int>(total_pairs);
          total_pairs += h_row_cnt[g];
          LDFT_REQUIRE(total_pairs <= std::numeric_limits<int>::max(),
                       "GtoThc: sr_npairs overflowed 32-bit int (" << total_pairs << ")");
        }
        h_row_off[nmu_] = static_cast<int>(total_pairs);
        sr_npairs_ = static_cast<int>(total_pairs);

        if (sr_npairs_ > 0) {
          d_sr_pairs_ = gpu_alloc<SrThcPair>(sr_npairs_);
          dev_.upload(d_row_off, h_row_off.data(), h_row_off.size() * sizeof(int));
          fill_sr_pairs_gpu(dev_, nmu_, d_xyz, d_cell_of_pt, d_cell_off, d_cell_pts, d_nbr_off, d_nbrs, d_z_full_,
                            d_z_lr_, rcut2, opt_.sr_pair_thr, d_row_off, d_sr_pairs_);
        }
        pt.mark("z_sr");
      }
    }
  } catch (...) {
    release_all();
    throw;
  }
}

void GtoThc::release_all() noexcept {
  int prev_dev = -1;
  (void)gpuGetDevice(&prev_dev);
  if (prev_dev != dev_.id()) (void)gpuSetDevice(dev_.id());
  auto free_p = [](auto*& p) {
    if (p) {
      (void)gpuFree(p);
      p = nullptr;
    }
  };
  free_p(d_x_ao_);
  free_p(d_x_ao_f32_);
  free_p(d_sinv_);
  free_p(d_theta_lr_);
  free_p(d_theta_lr_f32_);
  free_p(d_z_lr_);
  free_p(d_z_lr_f32_);
  free_p(d_theta_full_);
  free_p(d_theta_full_f32_);
  free_p(d_z_full_);
  free_p(d_z_full_f32_);
  free_p(d_sr_pairs_);
  free_p(d_x_mag_);
  free_p(d_chunk_pts_);
  free_p(d_chunk_act_);
  sr_npairs_ = 0;
  if (prev_dev >= 0 && prev_dev != dev_.id()) (void)gpuSetDevice(prev_dev);
}

GtoThc::~GtoThc() { release_all(); }

void GtoThc::eval_mo(const double* d_c, int ncol, double* d_x_mo) const {
  if (ncol <= 0 || nmu_ <= 0) return;
  LDFT_REQUIRE(d_c != nullptr && d_x_mo != nullptr, "GtoThc::eval_mo: null pointer");
  gemm_f64(dev_, 'T', 'N', ncol, nmu_, nao_, 1.0, d_c, nao_, d_x_ao_, nao_, 0.0, d_x_mo, ncol);
}

void GtoThc::eval_mo_f32(const double* d_c, int ncol, float* d_x_mo_f32) const {
  if (ncol <= 0 || nmu_ <= 0) return;
  LDFT_REQUIRE(d_c != nullptr && d_x_mo_f32 != nullptr, "GtoThc::eval_mo_f32: null pointer");
  ArenaScope sc(dev_.arena());
  float* d_cf = dev_.arena().alloc<float>(static_cast<i64>(nao_) * ncol);
  cast_d2f_buf(dev_, static_cast<i64>(nao_) * ncol, d_c, d_cf);
  gemm_batched(dev_, 'T', 'N', ncol, nmu_, nao_, 1.0f, d_cf, nao_, 0, d_x_ao_f32_, nao_, 0, 0.0f, d_x_mo_f32, ncol, 0,
               1);
}

void GtoThc::eval_mo_mag(const double* d_c, int ncol, double* d_x_mag_mo) const {
  LDFT_REQUIRE(d_x_mag_ != nullptr, "GtoThc::eval_mo_mag: built without ThcOptions::build_mag=true");
  if (ncol <= 0 || nmu_ <= 0) return;
  LDFT_REQUIRE(d_c != nullptr && d_x_mag_mo != nullptr, "GtoThc::eval_mo_mag: null pointer");
  const i64 nm_ao = static_cast<i64>(nao_) * nmu_;
  const i64 nm_mo = static_cast<i64>(ncol) * nmu_;
  for (int dir = 0; dir < 3; ++dir) {
    gemm_f64(dev_, 'T', 'N', ncol, nmu_, nao_, 1.0, d_c, nao_, d_x_mag_ + dir * nm_ao, nao_, 0.0,
             d_x_mag_mo + dir * nm_mo, ncol);
  }
}

void GtoThc::grad_pullback_lr(const double* d_dz_lr, double* d_e_bar, double* d_x_bar) const {
  if (!d_e_bar && !d_x_bar) return;
  LDFT_REQUIRE(d_dz_lr != nullptr, "GtoThc::grad_pullback_lr: null d_dz_lr");
  dev_.make_current();

  // Smooth C^inf pullback of Z = Theta^T Theta, Theta = E S^-1, S = (X^T X) o (X^T X) + lambda I
  // (Song & Martinez, JCP 147, 161723 (2017)):
  //   W       = G_Z^sym S^-1                                      (nmu x nmu)
  //   E_bar   = dE/dE_mat = 2 * Theta_lr * W                      (naux_lr x nmu)
  //   G_S     = dE/dS_thc = -(Z_lr * W + (Z_lr * W)^T)            (nmu x nmu, symmetric)
  //   X_bar^S = 4 * X * (G_S o (X^T X))                           (nao x nmu)
  //   X_bar^E = 2 * sum_{P, beta} B_{P, alpha beta} X_{beta g} E_bar_{P g}   (nao x nmu).
  ArenaScope sc_outer(dev_.arena());
  auto& ar = dev_.arena();
  const i64 n_zz = static_cast<i64>(nmu_) * nmu_;
  const i64 n_tlr = static_cast<i64>(naux_lr_) * nmu_;
  double* e_bar_buf = d_e_bar ? d_e_bar : ar.alloc<double>(n_tlr);

  // Phase 1: E_bar and X_bar^S (freed before unpacking df_lr_ for X_bar^E).
  {
    ArenaScope sc1(ar);
    double* d_gz = ar.alloc<double>(n_zz);
    double* d_w = ar.alloc<double>(n_zz);
    symmetrize_copy(dev_, nmu_, d_dz_lr, d_gz);
    gemm_f64(dev_, 'N', 'N', nmu_, nmu_, nmu_, 1.0, d_gz, nmu_, d_sinv_, nmu_, 0.0, d_w, nmu_);
    gemm_f64(dev_, 'N', 'N', naux_lr_, nmu_, nmu_, 2.0, d_theta_lr_, naux_lr_, d_w, nmu_, 0.0, e_bar_buf, naux_lr_);
    if (!d_x_bar) return;

    // M = Z_lr * W (reuses d_gz), P = X^T X (reuses d_w), G_P = 2 * G_S o P in place in d_w.
    gemm_f64(dev_, 'N', 'N', nmu_, nmu_, nmu_, 1.0, d_z_lr_, nmu_, d_w, nmu_, 0.0, d_gz, nmu_);
    gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_w, nmu_);
    compute_gp_from_m_and_p(dev_, nmu_, d_gz, d_w);
    gemm_f64(dev_, 'N', 'N', nao_, nmu_, nmu_, 2.0, d_x_ao_, nao_, d_w, nmu_, 0.0, d_x_bar, nao_);
  }

  // Phase 2: Accumulate X_bar^E[alpha, g] += 2 * sum_{P, beta} B_{P, alpha beta} X_{beta, g} E_bar_{P, g}.
  {
    CrossStreamSync sync(dev_, df_lr_);
    ArenaScope sc2(ar);
    const int nd = std::clamp(df_lr_.b_device_cols(), 0, naux_lr_);
    const int pblk_host = (nd < naux_lr_) ? df_host_pblk(nao_, naux_lr_) : 0;

    const std::size_t avail = ar.capacity() - ar.used();
    const i64 nn = static_cast<i64>(nao_) * nao_;
    const i64 u_act_per_p = any_sparse_chunk_ ? static_cast<i64>(nao_) * max_sparse_na_ : 0;
    const std::size_t per_p = static_cast<std::size_t>(nn + u_act_per_p + static_cast<i64>(max_chunk_na_) * max_chunk_n_) *
                              sizeof(double);
    const double budget = std::min<double>(kThcUnpackCap, 0.35 * static_cast<double>(avail));
    int pstep_dev = 1;
    if (nd > 0) {
      pstep_dev = static_cast<int>(std::clamp<double>(budget / std::max<double>(static_cast<double>(per_p), 1.0), 1.0,
                                                      static_cast<double>(nd)));
    }
    const int max_pb = (nd < naux_lr_) ? std::max(pstep_dev, pblk_host) : pstep_dev;

    double* d_u = ar.alloc<double>(nn * max_pb);
    double* d_u_act = any_sparse_chunk_ ? ar.alloc<double>(static_cast<i64>(nao_) * max_sparse_na_ * max_pb) : nullptr;
    const std::size_t rem_bytes = ar.capacity() - ar.used();
    const i64 per_k = static_cast<i64>(max_chunk_na_) * max_pb + nao_;
    const int kb_cap = static_cast<int>(std::clamp<i64>(
        static_cast<i64>((0.40 * static_cast<double>(rem_bytes)) / (static_cast<double>(std::max<i64>(per_k, 1)) * 8.0)),
        1, std::max(max_chunk_n_, 1)));
    double* d_q = ar.alloc<double>(static_cast<i64>(max_chunk_na_) * max_pb * kb_cap);
    double* d_x_chunk = ar.alloc<double>(static_cast<i64>(nao_) * kb_cap);

    auto process_aux_block = [&](int p0, int pb) {
      sync.before_df();
      df_lr_.unpack(p0, pb, d_u);
      sync.after_df();
      for (const SpatialChunk& ch : chunks_) {
        if (ch.n <= 0 || ch.na <= 0) continue;
        const double* u_use = d_u;
        if (!ch.dense) {
          gather_u_cols_active(dev_, nao_, ch.na, pb, d_u, d_chunk_act_ + ch.a0, d_u_act);
          u_use = d_u_act;
        }
        const int K = pb * ch.na;
        for (int k0 = 0; k0 < ch.n; k0 += kb_cap) {
          const int kb = std::min(kb_cap, ch.n - k0);
          const int* pts_k = d_chunk_pts_ + ch.p0 + k0;
          build_q_pullback(dev_, nao_, naux_lr_, p0, pb, ch.na, kb, ch.dense, e_bar_buf, d_x_ao_,
                           ch.dense ? nullptr : (d_chunk_act_ + ch.a0), pts_k, d_q);
          // d_x_chunk[alpha, k] = 2 * sum_{p, b} B_{p0+p, alpha, act[b]} * E_bar_{p0+p, g} * X_{act[b], g}
          gemm_f64(dev_, 'N', 'N', nao_, kb, K, 2.0, u_use, nao_, d_q, K, 0.0, d_x_chunk, nao_);
          scatter_add_x_bar(dev_, nao_, kb, d_x_chunk, pts_k, d_x_bar);
        }
      }
    };

    for (int p0 = 0; p0 < nd; p0 += pstep_dev) {
      process_aux_block(p0, std::min(pstep_dev, nd - p0));
    }
    for (int p0 = nd; p0 < naux_lr_; p0 += pblk_host) {
      process_aux_block(p0, std::min(pblk_host, naux_lr_ - p0));
    }
  }
}

}  // namespace ldft::gto
