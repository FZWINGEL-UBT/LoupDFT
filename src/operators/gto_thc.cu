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
#include <cstring>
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
#include "numerics/host_lapack.hpp"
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

// In-place right-side upper-triangular solve:
//   transa == 'N': solves X U   = B -> B overwritten by B U^-1
//   transa == 'T': solves X U^T = B -> B overwritten by B U^-T
// Uses blocked right-looking TRSM with Ozaki INT8 gemm_f64 on weak-FP64 GPUs (zero extra m x n buffer!)
// and native cuBLAS/hipBLAS trsm_real on fast-FP64 GPUs or small matrices.
void blocked_trsm_right_upper(Device& dev, char transa, int m, int n, const double* u, int ldu, double* b, int ldb) {
  if (m <= 0 || n <= 0) return;
  constexpr int kNb = 512;
  if (!ozaki_enabled(dev) || n <= kNb) {
    trsm_real(dev, 'R', 'U', transa, 'N', m, n, 1.0, u, ldu, b, ldb);
    return;
  }
  if (transa == 'N') {
    for (int c0 = 0; c0 < n; c0 += kNb) {
      const int nc = std::min(kNb, n - c0);
      if (c0 > 0) {
        gemm_f64(dev, 'N', 'N', m, nc, c0, -1.0, b, ldb, u + static_cast<i64>(c0) * ldu, ldu, 1.0,
                 b + static_cast<i64>(c0) * ldb, ldb);
      }
      trsm_real(dev, 'R', 'U', 'N', 'N', m, nc, 1.0, u + c0 + static_cast<i64>(c0) * ldu, ldu,
                b + static_cast<i64>(c0) * ldb, ldb);
    }
  } else {
    const int nblk = (n + kNb - 1) / kNb;
    for (int blk = nblk - 1; blk >= 0; --blk) {
      const int c0 = blk * kNb;
      const int nc = std::min(kNb, n - c0);
      const int c1 = c0 + nc;
      const int nt = n - c1;
      if (nt > 0) {
        gemm_f64(dev, 'N', 'T', m, nc, nt, -1.0, b + static_cast<i64>(c1) * ldb, ldb,
                 u + c0 + static_cast<i64>(c1) * ldu, ldu, 1.0, b + static_cast<i64>(c0) * ldb, ldb);
      }
      trsm_real(dev, 'R', 'U', 'T', 'N', m, nc, 1.0, u + c0 + static_cast<i64>(c0) * ldu, ldu,
                b + static_cast<i64>(c0) * ldb, ldb);
    }
  }
}

// Factor S = U^T U (upper triangle in d_s). Uses multi-threaded host LAPACK dpotrf on weak-FP64 GPUs
// for large n >= 2048 (~4-5x faster than 1:64 FP64 GPU potrf), else native GPU potrf_real.
int factor_s_cholesky_upper(Device& dev, double* d_s, int n) {
  if (ozaki_enabled(dev) && host_lapack::available() && n >= 2048) {
    const std::size_t nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    std::vector<double> h_s(nn);
    dev.download(h_s.data(), d_s, nn * sizeof(double));
    const int info = host_lapack::potrf_upper(n, h_s.data());
    if (info == 0) {
      dev.upload(d_s, h_s.data(), nn * sizeof(double));
      return 0;
    }
    if (info > 0) return info;
  }
  return dense_solver::potrf_real(dev, d_s, n);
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

// ============================================================================
// GPU Energy-Weighted OV-LS-THC + Blocked Integral-Driven B-OMP Grid Compression
// ============================================================================
// References:
//   - Parrish, Hohenstein, Martinez & Sherrill, JCP 138, 194107 (2013) (OV-LS-THC).
//   - Matthews, JCTC 16, 1382 (2020) (pivoted-Cholesky / QRCP grid pruning in LS-THC).
//   - Lee, Lin & Head-Gordon, JCTC 16, 243 (2020) (O(N^4) ISDF/THC exchange correlation).

bool thc_prune_env_enabled() {
  const char* v = std::getenv("LOUPDFT_THC_PRUNE");
  if (!v || !*v) return true;
  return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
           std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0);
}

double env_double_or(const char* name, double fallback) {
  const char* v = std::getenv(name);
  if (!v || !*v) return fallback;
  char* end = nullptr;
  const double x = std::strtod(v, &end);
  return (end && end != v && std::isfinite(x) && x > 0.0) ? x : fallback;
}

std::uint64_t fnv1a_mix(std::uint64_t h, const void* data, std::size_t nbytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

std::uint64_t hash_ov_orbitals(int nspin, int nao, const double* const* h_co, const int* nocc,
                               const double* const* h_cv, const int* nvirt, const double* const* h_eo,
                               const double* const* h_ev, bool want_full, bool use_f32) {
  std::uint64_t h = 14695981039346656037ULL;
  const int hdr[4] = {nspin, nao, want_full ? 1 : 0, use_f32 ? 1 : 0};
  h = fnv1a_mix(h, hdr, sizeof(hdr));
  for (int s = 0; s < nspin; ++s) {
    const int dims[2] = {nocc[s], nvirt[s]};
    h = fnv1a_mix(h, dims, sizeof(dims));
    if (nocc[s] > 0 && nvirt[s] > 0) {
      h = fnv1a_mix(h, h_co[s], static_cast<std::size_t>(nao) * nocc[s] * sizeof(double));
      h = fnv1a_mix(h, h_cv[s], static_cast<std::size_t>(nao) * nvirt[s] * sizeof(double));
      h = fnv1a_mix(h, h_eo[s], static_cast<std::size_t>(nocc[s]) * sizeof(double));
      h = fnv1a_mix(h, h_ev[s], static_cast<std::size_t>(nvirt[s]) * sizeof(double));
    }
  }
  return h == 0 ? 1ULL : h;
}

// Coalesced 32-lane dot product for OV E build (templated on T = double or float, FP64 accumulation):
//   E[p0 + p, g0 + k] += spin_scale * sum_{i=0}^{nocc-1} x_o[i + nocc * (g0 + k)] * t_buf[i + nocc * (p + pb * k)].
// Portable across CUDA and AMD ROCm/HIP via shfl_xor32 in core/gpu_api.hpp.
template <class T>
__global__ LDFT_HIP_BOUNDS(128) void contract_e_ov_kernel(
    const T* __restrict__ x_o, const T* __restrict__ t_buf, int nocc, int pb, int gc, int g0, int p0,
    int naux, double spin_scale, double* __restrict__ e_out) {
  const i64 group = static_cast<i64>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const i64 total = static_cast<i64>(pb) * gc;
  if (group >= total) return;
  const int p = static_cast<int>(group % pb);
  const int k = static_cast<int>(group / pb);
  const i64 g = static_cast<i64>(g0) + k;
  const T* xk = x_o + g * nocc;
  const T* tpk = t_buf + (static_cast<i64>(k) * pb + p) * nocc;
  double acc = 0.0;
  for (int i = lane; i < nocc; i += 32) acc += static_cast<double>(xk[i]) * static_cast<double>(tpk[i]);
  acc += shfl_xor32(acc, 16);
  acc += shfl_xor32(acc, 8);
  acc += shfl_xor32(acc, 4);
  acc += shfl_xor32(acc, 2);
  acc += shfl_xor32(acc, 1);
  if (lane == 0) {
    e_out[(p0 + p) + static_cast<i64>(naux) * g] += spin_scale * acc;
  }
}

template <class T>
void launch_contract_e_ov(Device& dev, const T* x_o, const T* t_buf, int nocc, int pb, int gc, int g0,
                          int p0, int naux, double spin_scale, double* e_out) {
  const i64 total = static_cast<i64>(pb) * gc;
  if (total <= 0) return;
  const i64 blocks = (total + 3) / 4;
  LDFT_REQUIRE(blocks < (i64(1) << 31), "GtoThc: contract_e_ov grid too large");
  contract_e_ov_kernel<T><<<static_cast<unsigned>(blocks), 128, 0, dev.stream()>>>(
      x_o, t_buf, nocc, pb, gc, g0, p0, naux, spin_scale, e_out);
  LDFT_CUDA(gpuGetLastError());
}

// Build energy-weighted OV projection E^{ew}_{P, g} += spin_scale * sum_{i, a} w_o[i]^2 w_v[a]^2 B_{P, ia} X_o[i, g] X_v[a, g]
// strictly in O(N^2) VRAM by contracting B_P with C_o first (zero B_{P, ia} materialized!).
// When use_f32 == true, executes the B*C_o and H*X_v_tilde GEMMs in native 24-bit FP32 SIMT (~8x faster on
// sm_86/sm_89 while retaining < 1e-7 relative accuracy) and accumulates E_ew in FP64.
// Optionally accumulates exact ||B^{(w)}||_F^2 into *b_frob2_accum for B-OMP stopping.
void build_e_ov_matrix(Device& dev, const GtoDf& df, int nao, int nocc, int nvirt, int nmu, const double* d_co,
                       const double* d_cv, const double* d_wo, const double* d_wv, const double* d_xo,
                       const double* d_xv, double spin_scale, bool use_f32, double* d_e_accum,
                       double* b_frob2_accum) {
  if (nocc <= 0 || nvirt <= 0 || nmu <= 0) return;
  CrossStreamSync sync(dev, df);
  const int naux = df.naux();
  const int nd = std::clamp(df.b_device_cols(), 0, naux);
  const int pblk_host = (nd < naux) ? df_host_pblk(nao, naux) : 0;

  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  const i64 nao64 = nao, no64 = nocc, nv64 = nvirt;

  // Precompute weighted orbital factors in FP64 (all O(N^2), < 5 ms):
  double* d_co_w2 = ar.alloc<double>(nao64 * nocc);
  double* d_xv_tilde = ar.alloc<double>(nao64 * nmu);
  double* d_cv_w1 = b_frob2_accum ? ar.alloc<double>(nao64 * nvirt) : nullptr;
  parallel_for(dev, nao64 * nocc, [=] __device__(i64 idx) {
    const int i = static_cast<int>(idx / nao64);
    const double w = d_wo[i];
    d_co_w2[idx] = d_co[idx] * (w * w);
  });
  if (d_cv_w1) {
    parallel_for(dev, nao64 * nvirt, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx / nao64);
      d_cv_w1[idx] = d_cv[idx] * d_wv[a];
    });
  }
  {
    ArenaScope xsc(ar);
    double* d_xv_w2 = ar.alloc<double>(nv64 * nmu);
    parallel_for(dev, nv64 * nmu, [=] __device__(i64 idx) {
      const int a = static_cast<int>(idx % nv64);
      const double w = d_wv[a];
      d_xv_w2[idx] = d_xv[idx] * (w * w);
    });
    // X_v_tilde[beta, g] = sum_a C_v[beta, a] * w_v[a]^2 * X_v[a, g]  (nao x nmu)
    if (use_f32) {
      float* d_cv_f = ar.alloc<float>(nao64 * nvirt);
      float* d_xvw2_f = ar.alloc<float>(nv64 * nmu);
      float* d_xvt_f = ar.alloc<float>(nao64 * nmu);
      cast_d2f_buf(dev, nao64 * nvirt, d_cv, d_cv_f);
      cast_d2f_buf(dev, nv64 * nmu, d_xv_w2, d_xvw2_f);
      gemm_batched(dev, 'N', 'N', nao, nmu, nvirt, 1.0f, d_cv_f, nao, 0, d_xvw2_f, nvirt, 0, 0.0f, d_xvt_f, nao, 0, 1);
      parallel_for(dev, nao64 * nmu, [=] __device__(i64 idx) { d_xv_tilde[idx] = static_cast<double>(d_xvt_f[idx]); });
    } else {
      gemm_f64(dev, 'N', 'N', nao, nmu, nvirt, 1.0, d_cv, nao, d_xv_w2, nvirt, 0.0, d_xv_tilde, nao);
    }
  }

  if (use_f32) {
    float* d_co_w2_f = ar.alloc<float>(nao64 * nocc);
    float* d_xv_tilde_f = ar.alloc<float>(nao64 * nmu);
    float* d_xo_f = ar.alloc<float>(no64 * nmu);
    float* d_wo_f = b_frob2_accum ? ar.alloc<float>(nocc) : nullptr;
    float* d_cv_w1_f = b_frob2_accum ? ar.alloc<float>(nao64 * nvirt) : nullptr;
    cast_d2f_buf(dev, nao64 * nocc, d_co_w2, d_co_w2_f);
    cast_d2f_buf(dev, nao64 * nmu, d_xv_tilde, d_xv_tilde_f);
    cast_d2f_buf(dev, no64 * nmu, d_xo, d_xo_f);
    if (d_wo_f) cast_d2f_buf(dev, nocc, d_wo, d_wo_f);
    if (d_cv_w1_f) cast_d2f_buf(dev, nao64 * nvirt, d_cv_w1, d_cv_w1_f);

    const std::size_t avail = ar.capacity() - ar.used();
    const i64 nn = nao64 * nao64;
    const std::size_t per_p =
        static_cast<std::size_t>(nn) * (sizeof(double) + sizeof(float)) +
        static_cast<std::size_t>(no64 * nao64) * sizeof(float);
    const double budget = std::min<double>(kThcUnpackCap, 0.35 * static_cast<double>(avail));
    int pstep_dev = 1;
    if (nd > 0) {
      pstep_dev = static_cast<int>(
          std::clamp<double>(budget / std::max<double>(static_cast<double>(per_p), 1.0), 1.0, static_cast<double>(nd)));
    }
    const int max_pb = (nd < naux) ? std::max(pstep_dev, pblk_host) : pstep_dev;

    double* d_u = ar.alloc<double>(nn * max_pb);
    float* d_u_f = ar.alloc<float>(nn * max_pb);
    float* d_h_f = ar.alloc<float>(no64 * max_pb * nao64);

    const std::size_t rem_bytes = ar.capacity() - ar.used();
    const i64 per_g = no64 * max_pb;
    const int g_blk_raw = static_cast<int>(std::clamp<i64>(
        static_cast<i64>((0.40 * static_cast<double>(rem_bytes)) / (static_cast<double>(std::max<i64>(per_g, 1)) * 4.0)),
        1, std::max(nmu, 1)));
    float* d_t_f = ar.alloc<float>(per_g * g_blk_raw);

    auto process_aux_block = [&](int p0, int pb) {
      sync.before_df();
      df.unpack(p0, pb, d_u);
      sync.after_df();
      cast_d2f_buf(dev, nn * pb, d_u, d_u_f);
      // H[i, p, beta] = sum_alpha C_o_w2[alpha, i] * B[p0+p, alpha, beta]  -> col-major (nocc*pb) x nao in FP32 SIMT!
      gemm_batched(dev, 'T', 'N', nocc, pb * nao, nao, 1.0f, d_co_w2_f, nao, 0, d_u_f, nao, 0, 0.0f, d_h_f, nocc, 0, 1);
      const int nocc_pb = nocc * pb;
      for (int g0 = 0; g0 < nmu; g0 += g_blk_raw) {
        const int gc = std::min(g_blk_raw, nmu - g0);
        gemm_batched(dev, 'N', 'N', nocc_pb, gc, nao, 1.0f, d_h_f, nocc_pb, 0,
                     d_xv_tilde_f + static_cast<i64>(g0) * nao, nao, 0, 0.0f, d_t_f, nocc_pb, 0, 1);
        launch_contract_e_ov<float>(dev, d_xo_f, d_t_f, nocc, pb, gc, g0, p0, naux, spin_scale, d_e_accum);
      }
      if (b_frob2_accum) {
        const i64 h_tot = static_cast<i64>(nocc_pb) * nao;
        parallel_for(dev, h_tot, [=] __device__(i64 idx) {
          const int i = static_cast<int>(idx % no64);
          d_h_f[idx] /= d_wo_f[i];
        });
        for (int a0 = 0; a0 < nvirt; a0 += g_blk_raw) {
          const int ac = std::min(g_blk_raw, nvirt - a0);
          gemm_batched(dev, 'N', 'N', nocc_pb, ac, nao, 1.0f, d_h_f, nocc_pb, 0,
                       d_cv_w1_f + static_cast<i64>(a0) * nao, nao, 0, 0.0f, d_t_f, nocc_pb, 0, 1);
          const i64 hv_tot = static_cast<i64>(nocc_pb) * ac;
          const auto s = reduce_sum<1>(dev, hv_tot, [=] __device__(i64 q, double* acc) {
            const double v = static_cast<double>(d_t_f[q]);
            acc[0] += v * v;
          });
          *b_frob2_accum += spin_scale * s[0];
        }
      }
    };

    for (int p0 = 0; p0 < nd; p0 += pstep_dev) {
      process_aux_block(p0, std::min(pstep_dev, nd - p0));
    }
    for (int p0 = nd; p0 < naux; p0 += pblk_host) {
      process_aux_block(p0, std::min(pblk_host, naux - p0));
    }
    return;
  }

  const std::size_t avail = ar.capacity() - ar.used();
  const i64 nn = nao64 * nao64;
  const std::size_t per_p = static_cast<std::size_t>(nn + no64 * nao64) * sizeof(double);
  const double budget = std::min<double>(kThcUnpackCap, 0.35 * static_cast<double>(avail));
  int pstep_dev = 1;
  if (nd > 0) {
    pstep_dev = static_cast<int>(
        std::clamp<double>(budget / std::max<double>(static_cast<double>(per_p), 1.0), 1.0, static_cast<double>(nd)));
  }
  const int max_pb = (nd < naux) ? std::max(pstep_dev, pblk_host) : pstep_dev;

  double* d_u = ar.alloc<double>(nn * max_pb);
  double* d_h = ar.alloc<double>(no64 * max_pb * nao64);

  const std::size_t rem_bytes = ar.capacity() - ar.used();
  const i64 per_g = no64 * max_pb;
  const int g_blk_raw = static_cast<int>(std::clamp<i64>(
      static_cast<i64>((0.40 * static_cast<double>(rem_bytes)) / (static_cast<double>(std::max<i64>(per_g, 1)) * 8.0)),
      1, std::max(nmu, 1)));
  double* d_t = ar.alloc<double>(per_g * g_blk_raw);

  auto process_aux_block = [&](int p0, int pb) {
    sync.before_df();
    df.unpack(p0, pb, d_u);
    sync.after_df();
    // H[i, p, beta] = sum_alpha C_o_w2[alpha, i] * B[p0+p, alpha, beta]  -> exact col-major (nocc*pb) x nao!
    gemm_f64(dev, 'T', 'N', nocc, pb * nao, nao, 1.0, d_co_w2, nao, d_u, nao, 0.0, d_h, nocc);
    const int nocc_pb = nocc * pb;
    for (int g0 = 0; g0 < nmu; g0 += g_blk_raw) {
      const int gc = std::min(g_blk_raw, nmu - g0);
      // T[(i + nocc * p), k] = sum_beta H[(i + nocc * p), beta] * X_v_tilde[beta, g0 + k]
      gemm_f64(dev, 'N', 'N', nocc_pb, gc, nao, 1.0, d_h, nocc_pb, d_xv_tilde + static_cast<i64>(g0) * nao, nao, 0.0,
               d_t, nocc_pb);
      launch_contract_e_ov<double>(dev, d_xo, d_t, nocc, pb, gc, g0, p0, naux, spin_scale, d_e_accum);
    }
    if (b_frob2_accum) {
      // Scale H rows by 1 / wo[i] in-place so H now holds wo[i]^1, then contract with C_v_w1 for exact ||B^{(w)}||_F^2!
      const i64 h_tot = static_cast<i64>(nocc_pb) * nao;
      parallel_for(dev, h_tot, [=] __device__(i64 idx) {
        const int i = static_cast<int>(idx % no64);
        d_h[idx] /= d_wo[i];
      });
      for (int a0 = 0; a0 < nvirt; a0 += g_blk_raw) {
        const int ac = std::min(g_blk_raw, nvirt - a0);
        gemm_f64(dev, 'N', 'N', nocc_pb, ac, nao, 1.0, d_h, nocc_pb, d_cv_w1 + static_cast<i64>(a0) * nao, nao, 0.0,
                 d_t, nocc_pb);
        const i64 hv_tot = static_cast<i64>(nocc_pb) * ac;
        const auto s = reduce_sum<1>(dev, hv_tot, [=] __device__(i64 q, double* acc) {
          const double v = d_t[q];
          acc[0] += v * v;
        });
        *b_frob2_accum += spin_scale * s[0];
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

struct BompBest {
  int idx;
  float score;
  float dp;
};

// Coalesced per-column squared norm: en2[g] = sum_{p=0}^{m-1} E[p + m * g]^2 (1 block of 128 threads per col g).
__global__ LDFT_HIP_BOUNDS(128) void bomp_col_norm2_kernel(
    int m, int nmu, const float* __restrict__ e_mat, float* __restrict__ en2) {
  __shared__ float smem[128];
  const int g = static_cast<int>(blockIdx.x);
  if (g >= nmu) return;
  const float* col = e_mat + static_cast<i64>(g) * m;
  float acc = 0.0f;
  for (int p = threadIdx.x; p < m; p += 128) {
    const float v = col[p];
    acc += v * v;
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) en2[g] = smem[0];
}

// Single-block 256-thread deterministic argmax over g in [0, nmu): maximizes en2[g] / ds[g] for !used[g] && ds[g] > s_floor.
__global__ LDFT_HIP_BOUNDS(256) void bomp_argmax_kernel(
    int nmu, const float* __restrict__ en2, const float* __restrict__ ds, const int* __restrict__ used, float s_floor,
    BompBest* __restrict__ out) {
  __shared__ float s_sc[256];
  __shared__ float s_dp[256];
  __shared__ int s_ix[256];

  float best_sc = -1.0f;
  float best_dp = 0.0f;
  int best_ix = -1;
  for (int g = threadIdx.x; g < nmu; g += 256) {
    if (used[g] == 0) {
      const float d = ds[g];
      if (d > s_floor) {
        const float sc = en2[g] / d;
        if (sc > best_sc || (sc == best_sc && (best_ix < 0 || g < best_ix))) {
          best_sc = sc;
          best_dp = d;
          best_ix = g;
        }
      }
    }
  }
  s_sc[threadIdx.x] = best_sc;
  s_dp[threadIdx.x] = best_dp;
  s_ix[threadIdx.x] = best_ix;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      const float osc = s_sc[threadIdx.x + stride];
      const int oix = s_ix[threadIdx.x + stride];
      const float csc = s_sc[threadIdx.x];
      const int cix = s_ix[threadIdx.x];
      if (oix >= 0 && (cix < 0 || osc > csc || (osc == csc && oix < cix))) {
        s_sc[threadIdx.x] = osc;
        s_dp[threadIdx.x] = s_dp[threadIdx.x + stride];
        s_ix[threadIdx.x] = oix;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out->idx = s_ix[0];
    out->score = s_sc[0];
    out->dp = s_dp[0];
  }
}

// GPU blocked FP32 integral-driven Schur-complement Column Subset Selection (B-OMP):
// picks g = argmax_g ||E_res[:, g]||_2^2 / d_S[g] (exact greedy reduction of ||B^{(w)} - B^{(w)} P_I||_F^2),
// using BLAS-3 trailing updates every B = 64 pivots and exact norm refresh to eliminate drift.
std::vector<int> bomp_select_gpu(Device& dev, int nmu, int m_rows, const double* d_s_ew, const double* d_e_ew,
                                 double b_frob2, int k_min, int k_max, double rel_tol) {
  k_max = std::min(nmu, std::max(1, k_max));
  k_min = std::min(k_max, std::max(1, k_min));
  if (k_max >= nmu) {
    std::vector<int> all(nmu);
    std::iota(all.begin(), all.end(), 0);
    return all;
  }

  constexpr int kBlk = 64;
  ArenaScope sc(dev.arena());
  auto& ar = dev.arena();
  const i64 nmu64 = nmu;
  const i64 m64 = m_rows;
  const std::size_t need_bytes =
      static_cast<std::size_t>(nmu64 * nmu64 + m64 * nmu64 + nmu64 * k_max + m64 * kBlk + 4 * nmu64 + k_max + kBlk) *
          sizeof(float) +
      (16ULL << 20);
  if (ar.capacity() <= ar.used() || (ar.capacity() - ar.used()) < need_bytes) {
    std::vector<int> all(nmu);
    std::iota(all.begin(), all.end(), 0);
    return all;
  }

  float* d_s_f = ar.alloc<float>(nmu64 * nmu64);
  float* d_e_f = ar.alloc<float>(m64 * nmu64);
  float* d_l_all = ar.alloc<float>(nmu64 * k_max);
  float* d_c_blk = ar.alloc<float>(m64 * kBlk);
  float* d_ds = ar.alloc<float>(nmu);
  float* d_en2 = ar.alloc<float>(nmu);
  int* d_used = ar.alloc_zero<int>(nmu);
  float* d_tmp_v = ar.alloc<float>(k_max);
  float* d_tmp_ct = ar.alloc<float>(nmu);
  float* d_tmp_j = ar.alloc<float>(kBlk);
  BompBest* d_best = ar.alloc<BompBest>(1);

  cast_d2f_buf(dev, nmu64 * nmu64, d_s_ew, d_s_f);
  cast_d2f_buf(dev, m64 * nmu64, d_e_ew, d_e_f);
  parallel_for(dev, nmu, [=] __device__(i64 g) { d_ds[g] = d_s_f[g + nmu64 * g]; });
  bomp_col_norm2_kernel<<<static_cast<unsigned>(nmu), 128, 0, dev.stream()>>>(m_rows, nmu, d_e_f, d_en2);
  LDFT_CUDA(gpuGetLastError());

  // Compute max_d0 on host (tiny nmu vector) for relative Schur floor.
  std::vector<float> h_ds(nmu);
  dev.download(h_ds.data(), d_ds, static_cast<std::size_t>(nmu) * sizeof(float));
  float max_d0 = 0.0f;
  for (float v : h_ds) max_d0 = std::max(max_d0, v);
  if (!(max_d0 > 0.0f)) {
    std::vector<int> all(nmu);
    std::iota(all.begin(), all.end(), 0);
    return all;
  }
  const float s_floor = 1.0e-7f * max_d0;

  std::vector<int> piv;
  piv.reserve(static_cast<std::size_t>(k_max));
  double captured = 0.0;
  bool done = false;

  for (int k0 = 0; k0 < k_max && !done; k0 += kBlk) {
    int j_used = 0;
    for (int j = 0; j < kBlk && k0 + j < k_max; ++j) {
      const int k = k0 + j;
      bomp_argmax_kernel<<<1, 256, 0, dev.stream()>>>(nmu, d_en2, d_ds, d_used, s_floor, d_best);
      LDFT_CUDA(gpuGetLastError());
      BompBest best{};
      dev.download(&best, d_best, sizeof(BompBest));
      if (best.idx < 0 || !(best.score > 0.0f) || !(best.dp > s_floor)) {
        done = true;
        break;
      }
      const int p = best.idx;
      piv.push_back(p);
      captured += static_cast<double>(best.score);
      const float inv_sqrt_dp = 1.0f / std::sqrt(best.dp);

      // 1. Extract row p of d_l_all[:, :k] into d_tmp_v[:k]
      if (k > 0) {
        parallel_for(dev, k, [=] __device__(i64 r) { d_tmp_v[r] = d_l_all[p + nmu64 * r]; });
      }
      // 2. l_k = (S[:, p] - L[:, :k] @ L[p, :k]^T) / sqrt(dp)
      float* d_lk = d_l_all + static_cast<i64>(k) * nmu64;
      dev.copy(d_lk, d_s_f + static_cast<i64>(p) * nmu64, static_cast<std::size_t>(nmu) * sizeof(float));
      if (k > 0) {
        gemm_batched(dev, 'N', 'N', nmu, 1, k, -1.0f, d_l_all, nmu, 0, d_tmp_v, k, 0, 1.0f, d_lk, nmu, 0, 1);
      }
      parallel_for(dev, nmu, [=] __device__(i64 g) {
        const float v = d_lk[g] * inv_sqrt_dp;
        d_lk[g] = v;
        const float rem = d_ds[g] - v * v;
        d_ds[g] = rem > 0.0f ? rem : 0.0f;
        if (static_cast<int>(g) == p) d_used[p] = 1;
      });

      // 3. c_j = (E_res_blk[:, p] - C_blk[:, :j] @ L[p, k0:k0+j]^T) / sqrt(dp)
      float* d_cj = d_c_blk + static_cast<i64>(j) * m64;
      dev.copy(d_cj, d_e_f + static_cast<i64>(p) * m64, static_cast<std::size_t>(m_rows) * sizeof(float));
      if (j > 0) {
        gemm_batched(dev, 'N', 'N', m_rows, 1, j, -1.0f, d_c_blk, m_rows, 0, d_tmp_v + k0, j, 0, 1.0f, d_cj, m_rows,
                     0, 1);
      }
      parallel_for(dev, m_rows, [=] __device__(i64 row) { d_cj[row] *= inv_sqrt_dp; });

      // 4. Incremental exact column norm2 update:
      //    ct_e = (E_res^{(j)})^T @ c_j = E_blk^T @ c_j - L_blk[:, :j] @ (C_blk[:, :j]^T @ c_j)
      gemm_batched(dev, 'T', 'N', nmu, 1, m_rows, 1.0f, d_e_f, m_rows, 0, d_cj, m_rows, 0, 0.0f, d_tmp_ct, nmu, 0, 1);
      if (j > 0) {
        gemm_batched(dev, 'T', 'N', j, 1, m_rows, 1.0f, d_c_blk, m_rows, 0, d_cj, m_rows, 0, 0.0f, d_tmp_j, j, 0, 1);
        gemm_batched(dev, 'N', 'N', nmu, 1, j, -1.0f, d_l_all + static_cast<i64>(k0) * nmu64, nmu, 0, d_tmp_j, j, 0,
                     1.0f, d_tmp_ct, nmu, 0, 1);
      }
      const float ck_n2 = best.score;  // Exact: ||c_j||_2^2 == ||E_res[:, p]||_2^2 / dp == best.score!
      parallel_for(dev, nmu, [=] __device__(i64 g) {
        const float lv = d_lk[g];
        const float nv = d_en2[g] + (-2.0f * d_tmp_ct[g] + ck_n2 * lv) * lv;
        d_en2[g] = nv > 0.0f ? nv : 0.0f;
      });

      ++j_used;
      if (k + 1 >= k_min && b_frob2 > 0.0 && (1.0 - captured / b_frob2) <= rel_tol) {
        done = true;
        break;
      }
    }

    if (j_used > 0 && !done && k0 + j_used < k_max) {
      // BLAS-3 trailing update: E_f -= C_blk[:, :j_used] @ L_blk[:, :j_used]^T, then refresh exact column norm2.
      gemm_batched(dev, 'N', 'T', m_rows, nmu, j_used, -1.0f, d_c_blk, m_rows, 0,
                   d_l_all + static_cast<i64>(k0) * nmu64, nmu, 0, 1.0f, d_e_f, m_rows, 0, 1);
      bomp_col_norm2_kernel<<<static_cast<unsigned>(nmu), 128, 0, dev.stream()>>>(m_rows, nmu, d_e_f, d_en2);
      LDFT_CUDA(gpuGetLastError());
    }
  }

  return piv;
}

void fill_probe_vectors(Device& dev, int nmu, double* d_v) {
  const double inv_sm = 1.0 / std::sqrt(static_cast<double>(nmu));
  const i64 nm64 = nmu;
  parallel_for(dev, nm64, [=] __device__(i64 g) {
    d_v[g] = inv_sm;
    d_v[nm64 + g] = ((g & 1LL) == 0LL ? inv_sm : -inv_sm);
  });
}

void extract_matrix_diag(Device& dev, int nmu, const double* d_s, double* d_diag) {
  const i64 nm64 = nmu;
  parallel_for(dev, nm64, [=] __device__(i64 g) { d_diag[g] = d_s[g + nm64 * g]; });
}

void zero_strict_lower(Device& dev, int nmu, double* d_s) {
  const i64 nm64 = nmu;
  const i64 n_zz = nm64 * nm64;
  parallel_for(dev, n_zz, [=] __device__(i64 idx) {
    if (idx % nm64 > idx / nm64) d_s[idx] = 0.0;
  });
}

}  // namespace

GtoThc::GtoThc(Device& dev, const GtoDf& df_lr, const std::vector<double>& points,
               const double* ao_centers, const GtoDf* df_full, ThcOptions opt)
    : dev_(dev), df_lr_(df_lr), df_full_(df_full), opt_(opt), points_(points) {
  LDFT_REQUIRE(points.size() % 4 == 0, "GtoThc: points length must be a multiple of 4 [x, y, z, w]");
  nao_ = df_lr.nao();
  nmu_ = static_cast<int>(points.size() / 4);
  naux_lr_ = df_lr.naux();
  naux_full_ = df_full ? df_full->naux() : 0;
  prune_enabled_ = (!opt_.build_mag) && thc_prune_env_enabled();
  LDFT_REQUIRE(nao_ > 0 && nmu_ > 0 && naux_lr_ > 0,
               "GtoThc: empty orbital basis, THC grid, or LR auxiliary fit");
  LDFT_REQUIRE(const_cast<GtoDf&>(df_lr).device().id() == dev_.id(), "GtoThc: df_lr device mismatch");
  LDFT_REQUIRE(!df_lr.direct(), "GtoThc: df_lr must use stored B (not direct mode)");
  LDFT_REQUIRE(opt_.tikhonov > 0.0, "GtoThc: ThcOptions::tikhonov must be strictly positive");
  if (opt_.theta_only) {
    LDFT_REQUIRE(!opt_.build_mag && opt_.sr_omega == 0.0 && df_full == nullptr,
                 "GtoThc: theta_only mode is for v7 LR energy-only (incompatible with build_mag, sr_omega, df_full)");
  }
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

    // 1. AO collocation matrix X_{alpha, g} = w_g^{1/4} chi_alpha(r_g) (Parrish et al., JCP 137, 224106 (2012)).
    d_x_ao_ = gpu_alloc<double>(n_x);
    d_x_ao_f32_ = gpu_alloc<float>(n_x);
    eval_ao_on_points(dev_, df_lr_, points_, d_x_ao_, /*weight_quarter_root=*/true);
    cast_d2f_buf(dev_, n_x, d_x_ao_, d_x_ao_f32_);

    if (opt_.build_mag) {
      d_x_mag_ = gpu_alloc<double>(3 * n_x);
      ArenaScope sc_mag(dev_.arena());
      double* d_ao_c = dev_.arena().alloc<double>(static_cast<i64>(nao_) * 3);
      double* d_pts = dev_.arena().alloc<double>(static_cast<i64>(nmu_) * 4);
      dev_.upload(d_ao_c, ao_centers, static_cast<std::size_t>(nao_) * 3 * sizeof(double));
      dev_.upload(d_pts, points_.data(), static_cast<std::size_t>(nmu_) * 4 * sizeof(double));
      build_x_mag_ao(dev_, nao_, nmu_, d_x_ao_, d_ao_c, d_pts, d_x_mag_);
    }
    pt.mark("x_ao");

    // Eagerly build AO-level S^-1/Theta/Z only when smooth fixed-AO mode, build_mag, or sparse Z_sr is requested;
    // ground-state energy runs with LOUPDFT_THC_PRUNE=1 build compact GPU OV-BOMP factors on demand in O(N^2) VRAM.
    if (!prune_enabled_ || opt_.sr_omega > 0.0) {
      ensure_ao_built();
    }
  } catch (...) {
    release_all();
    throw;
  }
}

void GtoThc::ensure_ao_built() const {
  if (ao_built_) return;
  dev_.make_current();
  PhaseTimer pt(dev_, "gto_thc_ao_build");
  const i64 n_zz = static_cast<i64>(nmu_) * nmu_;
  const i64 n_tlr = static_cast<i64>(naux_lr_) * nmu_;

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
        lo[ax] = std::min(lo[ax], points_[src + ax]);
        hi[ax] = std::max(hi[ax], points_[src + ax]);
      }
    }
    int split_ax = 0;
    for (int ax = 1; ax < 3; ++ax) {
      if (hi[ax] - lo[ax] > hi[split_ax] - lo[split_ax]) split_ax = ax;
    }
    const int mid = b + (e - b) / 2;
    std::nth_element(perm.begin() + b, perm.begin() + mid, perm.begin() + e,
                     [&](int i, int j) { return points_[4LL * i + split_ax] < points_[4LL * j + split_ax]; });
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
  chunks_.clear();
  chunks_.reserve(nchunks);
  std::vector<ChunkDesc> cdescs;
  cdescs.reserve(nchunks);
  max_chunk_n_ = 0;
  max_chunk_na_ = 0;
  max_sparse_na_ = 0;
  any_sparse_chunk_ = false;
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

  if (opt_.theta_only) {
    // 3-4 (v7 energy-only Theta-only path): solve Theta_lr * (S_thc + lambda I) = E_lr in place via
    // factored Cholesky S = U^T U + blocked TRSM (conditioning & 2-vector residual checked, with
    // syevd_real fallback). Never allocates persistent S^-1 (8m^2) or Z_lr / Z_lr_f32 (12m^2) nor
    // separate E_lr scratch during build (saves 20m^2 persistent + 8*ne*m build peak).
    // Ref: Parrish et al., JCP 137, 224106 (2012); Song & Martinez, JCP 147, 161723 (2017).
    d_theta_lr_ = gpu_alloc<double>(n_tlr);
    build_e_matrix(dev_, df_lr_, nao_, d_x_ao_, cdescs, d_chunk_pts_, d_chunk_act_, max_chunk_n_, max_chunk_na_,
                   max_sparse_na_, any_sparse_chunk_, d_theta_lr_);
    pt.mark("e_lr");

    const char* force_ev = std::getenv("LOUPDFT_THC_FORCE_SYEVD");
    const bool force_syevd = (force_ev && std::strcmp(force_ev, "1") == 0);

    bool factored_ok = false;
    double solve_res = 0.0;
    {
      ArenaScope sc_s(dev_.arena());
      double* d_s = dev_.arena().alloc<double>(n_zz);
      gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_s, nmu_);
      square_and_tikhonov(dev_, nmu_, opt_.tikhonov, d_s);

      // Build 2 deterministic probe vectors V (nmu x 2) and capture E_lr @ V before in-place TRSM.
      double* d_v = dev_.arena().alloc<double>(2LL * nmu_);
      double* d_ev = dev_.arena().alloc<double>(2LL * naux_lr_);
      fill_probe_vectors(dev_, nmu_, d_v);
      gemm_f64(dev_, 'N', 'N', naux_lr_, 2, nmu_, 1.0, d_theta_lr_, naux_lr_, d_v, nmu_, 0.0, d_ev, naux_lr_);
      std::vector<double> h_ev(static_cast<std::size_t>(2LL * naux_lr_));
      dev_.download(h_ev.data(), d_ev, h_ev.size() * sizeof(double));

      const int info = force_syevd ? 1 : factor_s_cholesky_upper(dev_, d_s, nmu_);
      if (info == 0) {
        double* d_diag = dev_.arena().alloc<double>(nmu_);
        extract_matrix_diag(dev_, nmu_, d_s, d_diag);
        std::vector<double> h_diag(nmu_);
        dev_.download(h_diag.data(), d_diag, static_cast<std::size_t>(nmu_) * sizeof(double));
        double u_min = std::numeric_limits<double>::infinity();
        double u_max = 0.0;
        bool diag_ok = true;
        for (double u : h_diag) {
          if (!std::isfinite(u) || u <= 0.0) {
            diag_ok = false;
            break;
          }
          u_min = std::min(u_min, u);
          u_max = std::max(u_max, u);
        }
        const double u_floor = 0.25 * std::sqrt(opt_.tikhonov);
        if (diag_ok && u_min >= u_floor && std::isfinite(u_max)) {
          blocked_trsm_right_upper(dev_, 'N', naux_lr_, nmu_, d_s, nmu_, d_theta_lr_, naux_lr_);
          blocked_trsm_right_upper(dev_, 'T', naux_lr_, nmu_, d_s, nmu_, d_theta_lr_, naux_lr_);

          // Zero strict lower triangle of U so d_s is exact upper-triangular U, then verify
          // ||Theta (U^T U V) - E V||_2 / ||E V||_2 <= 1e-6 on the 2 deterministic probe vectors.
          zero_strict_lower(dev_, nmu_, d_s);
          double* d_uv = dev_.arena().alloc<double>(2LL * nmu_);
          double* d_sv = dev_.arena().alloc<double>(2LL * nmu_);
          double* d_tsv = dev_.arena().alloc<double>(2LL * naux_lr_);
          gemm_f64(dev_, 'N', 'N', nmu_, 2, nmu_, 1.0, d_s, nmu_, d_v, nmu_, 0.0, d_uv, nmu_);
          gemm_f64(dev_, 'T', 'N', nmu_, 2, nmu_, 1.0, d_s, nmu_, d_uv, nmu_, 0.0, d_sv, nmu_);
          gemm_f64(dev_, 'N', 'N', naux_lr_, 2, nmu_, 1.0, d_theta_lr_, naux_lr_, d_sv, nmu_, 0.0, d_tsv, naux_lr_);
          std::vector<double> h_tsv(h_ev.size());
          dev_.download(h_tsv.data(), d_tsv, h_tsv.size() * sizeof(double));
          double diff2 = 0.0, ref2 = 0.0;
          bool res_finite = true;
          for (std::size_t q = 0; q < h_ev.size(); ++q) {
            if (!std::isfinite(h_tsv[q])) {
              res_finite = false;
              break;
            }
            const double d = h_tsv[q] - h_ev[q];
            diff2 += d * d;
            ref2 += h_ev[q] * h_ev[q];
          }
          solve_res = res_finite ? std::sqrt(diff2 / std::max(ref2, 1.0e-30)) : std::numeric_limits<double>::infinity();
          if (res_finite && solve_res <= 1.0e-6) {
            factored_ok = true;
          }
        }
      }

      if (!factored_ok) {
        // Stable eigensolver fallback: S = V diag(w) V^T, V_s = V diag(1/sqrt(max(w, lam))),
        // Theta_lr = (E_lr V_s) V_s^T without ever storing dense S^-1 (8m^2) or Z_lr (12m^2).
        gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_s, nmu_);
        square_and_tikhonov(dev_, nmu_, opt_.tikhonov, d_s);
        double* d_evals = dev_.arena().alloc<double>(nmu_);
        dense_solver::syevd_real(dev_, d_s, nmu_, d_evals);
        scale_evec_inv_sqrt(dev_, nmu_, d_evals, opt_.tikhonov, d_s);
        build_e_matrix(dev_, df_lr_, nao_, d_x_ao_, cdescs, d_chunk_pts_, d_chunk_act_, max_chunk_n_, max_chunk_na_,
                       max_sparse_na_, any_sparse_chunk_, d_theta_lr_);
        double* d_y = dev_.arena().alloc<double>(n_tlr);
        gemm_f64(dev_, 'N', 'N', naux_lr_, nmu_, nmu_, 1.0, d_theta_lr_, naux_lr_, d_s, nmu_, 0.0, d_y, naux_lr_);
        gemm_f64(dev_, 'N', 'T', naux_lr_, nmu_, nmu_, 1.0, d_y, naux_lr_, d_s, nmu_, 0.0, d_theta_lr_, naux_lr_);
        ao_solver_mode_ = 3;
      } else {
        ao_solver_mode_ = 1;
      }
      ao_solve_residual_ = solve_res;
    }  // d_s (8m^2) released immediately!
    pt.mark("theta_solve");

    d_theta_lr_f32_ = gpu_alloc<float>(n_tlr);
    cast_d2f_buf(dev_, n_tlr, d_theta_lr_, d_theta_lr_f32_);
    pt.mark("theta_f32");
    ao_built_ = true;
    return;
  }

  // 3. Backward-stable smooth C^inf Tikhonov Cholesky factor U^T U = S_thc + lambda I,
  //    S_thc = (X^T X) o (X^T X) (Song & Martinez, JCP 147, 161723 (2017)).
  //    Store U directly and apply S^-1 via two right-side TRSM solves (potrs_right_real) rather than
  //    forming explicit S^-1 = U^-1 U^-T, eliminating O(cond(S)) rounding amplification at lambda = 1e-10.
  {
    ArenaScope sc_s(dev_.arena());
    double* d_s = dev_.arena().alloc<double>(n_zz);
    gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_s, nmu_);
    square_and_tikhonov(dev_, nmu_, opt_.tikhonov, d_s);
    const int info = dense_solver::potrf_real(dev_, d_s, nmu_);
    if (info == 0) {
      d_chol_u_ = gpu_alloc<double>(n_zz);
      dev_.copy(d_chol_u_, d_s, static_cast<std::size_t>(n_zz) * sizeof(double));
      ao_solver_mode_ = 2;
    } else {
      d_sinv_ = gpu_alloc<double>(n_zz);
      gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_s, nmu_);
      square_and_tikhonov(dev_, nmu_, opt_.tikhonov, d_s);
      double* d_evals = dev_.arena().alloc<double>(nmu_);
      dense_solver::syevd_real(dev_, d_s, nmu_, d_evals);
      scale_evec_inv_sqrt(dev_, nmu_, d_evals, opt_.tikhonov, d_s);
      gemm_f64(dev_, 'N', 'T', nmu_, nmu_, nmu_, 1.0, d_s, nmu_, d_s, nmu_, 0.0, d_sinv_, nmu_);
      symmetrize_inplace(dev_, nmu_, d_sinv_);
      ao_solver_mode_ = 3;
    }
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
    apply_sinv_right(d_e_lr, naux_lr_, d_theta_lr_);
  }
  cast_d2f_buf(dev_, n_tlr, d_theta_lr_, d_theta_lr_f32_);
  gemm_f64(dev_, 'T', 'N', nmu_, nmu_, naux_lr_, 1.0, d_theta_lr_, naux_lr_, d_theta_lr_, naux_lr_, 0.0, d_z_lr_,
           nmu_);
  symmetrize_inplace(dev_, nmu_, d_z_lr_);
  cast_d2f_buf(dev_, n_zz, d_z_lr_, d_z_lr_f32_);
  pt.mark("z_lr");

  // 5. Optional full-Coulomb LS-THC factors Theta_full, Z_full and O(N)-sparse Z_sr = Z_full - Z_lr.
  if (df_full_) {
    const i64 n_tfull = static_cast<i64>(naux_full_) * nmu_;
    d_theta_full_ = gpu_alloc<double>(n_tfull);
    d_theta_full_f32_ = gpu_alloc<float>(n_tfull);
    d_z_full_ = gpu_alloc<double>(n_zz);
    d_z_full_f32_ = gpu_alloc<float>(n_zz);
    {
      ArenaScope sc_full(dev_.arena());
      double* d_e_full = dev_.arena().alloc<double>(n_tfull);
      build_e_matrix(dev_, *df_full_, nao_, d_x_ao_, cdescs, d_chunk_pts_, d_chunk_act_, max_chunk_n_,
                     max_chunk_na_, max_sparse_na_, any_sparse_chunk_, d_e_full);
      apply_sinv_right(d_e_full, naux_full_, d_theta_full_);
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
      const double cell_h = std::max(rcut * (1.0 + 1.0e-9), 1.0e-6);
      const double inv_h = 1.0 / cell_h;

      double rmin[3] = {points_[0], points_[1], points_[2]};
      std::vector<double> h_xyz(static_cast<std::size_t>(nmu_) * 3);
      for (int g = 0; g < nmu_; ++g) {
        const double x = points_[4LL * g + 0];
        const double y = points_[4LL * g + 1];
        const double z = points_[4LL * g + 2];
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
  ao_built_ = true;
}

void GtoThc::release_ov_slot(OvThcData& slot) const noexcept {
  int prev_dev = -1;
  (void)gpuGetDevice(&prev_dev);
  if (prev_dev != dev_.id()) (void)gpuSetDevice(dev_.id());
  auto free_p = [](auto*& p) {
    if (p) {
      (void)gpuFree(p);
      p = nullptr;
    }
  };
  for (int s = 0; s < 2; ++s) {
    free_p(slot.d_xo[s]);
    free_p(slot.d_xo_f32[s]);
    free_p(slot.d_xv[s]);
    free_p(slot.d_xv_f32[s]);
    slot.nocc[s] = 0;
    slot.nvirt[s] = 0;
  }
  free_p(slot.d_theta_lr);
  free_p(slot.d_theta_lr_f32);
  free_p(slot.d_z_lr);
  free_p(slot.d_z_lr_f32);
  free_p(slot.d_theta_full);
  free_p(slot.d_theta_full_f32);
  free_p(slot.d_z_full);
  free_p(slot.d_z_full_f32);
  slot.nmu = 0;
  slot.naux_lr = 0;
  slot.naux_full = 0;
  slot.nspin = 0;
  slot.has_full = false;
  if (prev_dev >= 0 && prev_dev != dev_.id()) (void)gpuSetDevice(prev_dev);
}

const OvThcData& GtoThc::build_or_get_ov_thc(int nspin, const double* const* h_co, const int* nocc,
                                             const double* const* h_cv, const int* nvirt,
                                             const double* const* h_eo, const double* const* h_ev,
                                             bool want_full, bool use_f32) const {
  LDFT_REQUIRE(nspin >= 1 && nspin <= 2, "GtoThc::build_or_get_ov_thc: invalid nspin " << nspin);
  if (want_full) LDFT_REQUIRE(df_full_ != nullptr, "GtoThc::build_or_get_ov_thc: df_full is required");

  const std::uint64_t key = hash_ov_orbitals(nspin, nao_, h_co, nocc, h_cv, nvirt, h_eo, h_ev, want_full, use_f32);
  OvThcData& slot = want_full ? ov_full_ : ov_lr_;
  std::uint64_t& slot_key = want_full ? ov_key_full_ : ov_key_lr_;
  if (slot_key == key && slot.nmu > 0) return slot;

  dev_.make_current();
  PhaseTimer pt(dev_, want_full ? "gto_thc_ov_full" : "gto_thc_ov_lr");

  release_ov_slot(slot);
  slot_key = 0;

  int n_act = 0;
  for (int s = 0; s < nspin; ++s) {
    if (nocc[s] > 0 && nvirt[s] > 0) ++n_act;
  }
  LDFT_REQUIRE(n_act > 0, "GtoThc::build_or_get_ov_thc: no active spin channels");
  const double spin_avg = 1.0 / static_cast<double>(n_act);

  auto& ar = dev_.arena();
  ArenaScope sc(ar);
  const i64 nmu_raw64 = nmu_;
  const i64 n_zz_raw = nmu_raw64 * nmu_raw64;

  // 1. Upload MOs, compute soft denominator weights w_o, w_v, and evaluate raw MO collocations.
  double* d_co[2] = {nullptr, nullptr};
  double* d_cv[2] = {nullptr, nullptr};
  double* d_wo[2] = {nullptr, nullptr};
  double* d_wv[2] = {nullptr, nullptr};
  double* d_xo_raw[2] = {nullptr, nullptr};
  double* d_xv_raw[2] = {nullptr, nullptr};

  for (int s = 0; s < nspin; ++s) {
    if (nocc[s] <= 0 || nvirt[s] <= 0) continue;
    const int no = nocc[s], nv = nvirt[s];
    double eo_max = h_eo[s][0], ev_min = h_ev[s][0];
    for (int i = 1; i < no; ++i) eo_max = std::max(eo_max, h_eo[s][i]);
    for (int a = 1; a < nv; ++a) ev_min = std::min(ev_min, h_ev[s][a]);
    const double mu_f = 0.5 * (eo_max + ev_min);

    std::vector<double> h_wo(no), h_wv(nv);
    for (int i = 0; i < no; ++i) h_wo[i] = 1.0 / std::sqrt(std::max(mu_f - h_eo[s][i], 0.05) + 0.15);
    for (int a = 0; a < nv; ++a) h_wv[a] = 1.0 / std::sqrt(std::max(h_ev[s][a] - mu_f, 0.05) + 0.15);

    d_co[s] = ar.alloc<double>(static_cast<i64>(nao_) * no);
    d_cv[s] = ar.alloc<double>(static_cast<i64>(nao_) * nv);
    d_wo[s] = ar.alloc<double>(no);
    d_wv[s] = ar.alloc<double>(nv);
    d_xo_raw[s] = ar.alloc<double>(static_cast<i64>(no) * nmu_);
    d_xv_raw[s] = ar.alloc<double>(static_cast<i64>(nv) * nmu_);
    dev_.upload(d_co[s], h_co[s], static_cast<std::size_t>(nao_) * no * sizeof(double));
    dev_.upload(d_cv[s], h_cv[s], static_cast<std::size_t>(nao_) * nv * sizeof(double));
    dev_.upload(d_wo[s], h_wo.data(), static_cast<std::size_t>(no) * sizeof(double));
    dev_.upload(d_wv[s], h_wv.data(), static_cast<std::size_t>(nv) * sizeof(double));
    eval_mo(d_co[s], no, d_xo_raw[s]);
    eval_mo(d_cv[s], nv, d_xv_raw[s]);
  }

  // 2. Build energy-weighted OV pair Gram matrix S_ew = spin_avg * sum_s (X_oe^T X_oe) o (X_ve^T X_ve).
  double* d_s_ew = ar.alloc_zero<double>(n_zz_raw);
  {
    ArenaScope s_sc(ar);
    double* d_po = ar.alloc<double>(n_zz_raw);
    double* d_pv = ar.alloc<double>(n_zz_raw);
    for (int s = 0; s < nspin; ++s) {
      if (!d_xo_raw[s]) continue;
      const int no = nocc[s], nv = nvirt[s];
      ArenaScope w_sc(ar);
      double* d_xoe = ar.alloc<double>(static_cast<i64>(no) * nmu_);
      double* d_xve = ar.alloc<double>(static_cast<i64>(nv) * nmu_);
      const double* xo_s = d_xo_raw[s];
      const double* xv_s = d_xv_raw[s];
      const double* wo_s = d_wo[s];
      const double* wv_s = d_wv[s];
      const i64 no64 = no, nv64 = nv;
      parallel_for(dev_, no64 * nmu_, [=] __device__(i64 idx) { d_xoe[idx] = xo_s[idx] * wo_s[idx % no64]; });
      parallel_for(dev_, nv64 * nmu_, [=] __device__(i64 idx) { d_xve[idx] = xv_s[idx] * wv_s[idx % nv64]; });
      gemm_f64(dev_, 'T', 'N', nmu_, nmu_, no, 1.0, d_xoe, no, d_xoe, no, 0.0, d_po, nmu_);
      gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nv, 1.0, d_xve, nv, d_xve, nv, 0.0, d_pv, nmu_);
      parallel_for(dev_, n_zz_raw, [=] __device__(i64 idx) { d_s_ew[idx] += spin_avg * d_po[idx] * d_pv[idx]; });
    }
  }
  pt.mark("ov_s_ew");

  // 3. Determine whether GPU blocked B-OMP pruning should run (skip for already-compact grids).
  const GtoDf& df_tgt = want_full ? *df_full_ : df_lr_;
  const int m_tgt = want_full ? naux_full_ : naux_lr_;
  const double rel_tol = want_full ? env_double_or("LOUPDFT_THC_BOMP_TOL_FULL", 1.0e-4)
                                   : env_double_or("LOUPDFT_THC_BOMP_TOL_LR", 1.8e-4);
  const int k_min = std::min(nmu_, std::max(nao_ + 1, static_cast<int>(std::round((want_full ? 1.15 : 1.35) * m_tgt))));
  const int k_max = std::min(nmu_, std::max(k_min, static_cast<int>(std::round((want_full ? 1.65 : 2.75) * m_tgt))));
  const bool do_bomp = (nmu_ > 1024) && (k_max < nmu_);

  // 4 & 5. Select compact grid subset via GPU blocked B-OMP (or filter dead far-tail points on small systems).
  // When use_f32 == true && do_bomp, Phase 1 uses fast 24-bit FP32 SIMT E_ew on all nmu_raw columns ONLY for
  // B-OMP pivot selection, and Phase 2 builds exact FP64 equilibrated E_sub on the k_sel selected columns so
  // S_eq^-1 NEVER amplifies FP32 nullspace noise on any system or conditioning!
  std::vector<int> piv;
  double* d_e_tgt_f64 = nullptr;
  if (do_bomp) {
    if (use_f32) {
      ArenaScope e1_sc(ar);
      double* d_e_f32pass = ar.alloc_zero<double>(static_cast<i64>(m_tgt) * nmu_);
      double b_tgt_frob2 = 0.0;
      for (int s = 0; s < nspin; ++s) {
        if (!d_xo_raw[s]) continue;
        build_e_ov_matrix(dev_, df_tgt, nao_, nocc[s], nvirt[s], nmu_, d_co[s], d_cv[s], d_wo[s], d_wv[s],
                          d_xo_raw[s], d_xv_raw[s], spin_avg, /*use_f32=*/true, d_e_f32pass, &b_tgt_frob2);
      }
      pt.mark("ov_e_ew");
      piv = bomp_select_gpu(dev_, nmu_, m_tgt, d_s_ew, d_e_f32pass, b_tgt_frob2, k_min, k_max, rel_tol);
    } else {
      d_e_tgt_f64 = ar.alloc_zero<double>(static_cast<i64>(m_tgt) * nmu_);
      double b_tgt_frob2 = 0.0;
      for (int s = 0; s < nspin; ++s) {
        if (!d_xo_raw[s]) continue;
        build_e_ov_matrix(dev_, df_tgt, nao_, nocc[s], nvirt[s], nmu_, d_co[s], d_cv[s], d_wo[s], d_wv[s],
                          d_xo_raw[s], d_xv_raw[s], spin_avg, /*use_f32=*/false, d_e_tgt_f64, &b_tgt_frob2);
      }
      pt.mark("ov_e_ew");
      piv = bomp_select_gpu(dev_, nmu_, m_tgt, d_s_ew, d_e_tgt_f64, b_tgt_frob2, k_min, k_max, rel_tol);
    }
    if (static_cast<int>(piv.size()) < std::min(nmu_, std::max(nao_, 1))) {
      piv.clear();
    }
  }
  if (piv.empty()) {
    // Filter out dead far-tail points (diag <= 1e-10 * max_d0) before diagonal equilibration so tiny
    // tail roundoff is never amplified up to O(1) on small unpruned grids!
    ArenaScope dsc(ar);
    double* d_diag = ar.alloc<double>(nmu_);
    parallel_for(dev_, nmu_, [=] __device__(i64 g) { d_diag[g] = d_s_ew[g + nmu_raw64 * g]; });
    std::vector<double> h_diag(nmu_);
    dev_.download(h_diag.data(), d_diag, static_cast<std::size_t>(nmu_) * sizeof(double));
    double max_d0 = 0.0;
    for (double v : h_diag) max_d0 = std::max(max_d0, v);
    const double d_cut = 1.0e-10 * max_d0;
    piv.reserve(static_cast<std::size_t>(nmu_));
    for (int g = 0; g < nmu_; ++g) {
      if (h_diag[g] > d_cut) piv.push_back(g);
    }
    if (piv.empty()) {
      piv.resize(nmu_);
      std::iota(piv.begin(), piv.end(), 0);
    }
  }
  const int k_sel = static_cast<int>(piv.size());
  const i64 k64 = k_sel;
  const i64 kk = k64 * k64;
  pt.mark("ov_bomp");

  // 6. Exact equilibrated FP64 LS-THC fit on selected k_sel points (unit diagonal S_eq -> minimal condition number
  //    and O(1) entries in X_o_eq, X_v_eq, Theta_eq, Z_eq for near-zero FP32 cancellation!).
  try {
    int* d_sel = ar.alloc<int>(k_sel);
    dev_.upload(d_sel, piv.data(), static_cast<std::size_t>(k_sel) * sizeof(int));

    double* d_inv_ds = ar.alloc<double>(k_sel);
    double* d_inv_d14 = ar.alloc<double>(k_sel);
    parallel_for(dev_, k_sel, [=] __device__(i64 g) {
      const i64 p = d_sel[g];
      const double diag = d_s_ew[p + nmu_raw64 * p];
      const double ds = sqrt(diag > 1.0e-30 ? diag : 1.0e-30);
      d_inv_ds[g] = 1.0 / ds;
      d_inv_d14[g] = rsqrt(ds);
    });

    const double lam_eq = std::min(opt_.tikhonov, 1.0e-11);
    double* d_sinv = ar.alloc<double>(kk);
    {
      ArenaScope inv_sc(ar);
      double* d_seq = ar.alloc<double>(kk);
      parallel_for(dev_, kk, [=] __device__(i64 idx) {
        const i64 r = idx % k64;
        const i64 c = idx / k64;
        const i64 pr = d_sel[r];
        const i64 pc = d_sel[c];
        const double val = d_s_ew[pr + nmu_raw64 * pc] * d_inv_ds[r] * d_inv_ds[c];
        d_seq[idx] = val + (r == c ? lam_eq : 0.0);
      });
      const int info = dense_solver::cholesky_upper_inv_real(dev_, d_seq, k_sel);
      if (info == 0) {
        gemm_f64(dev_, 'N', 'T', k_sel, k_sel, k_sel, 1.0, d_seq, k_sel, d_seq, k_sel, 0.0, d_sinv, k_sel);
      } else {
        parallel_for(dev_, kk, [=] __device__(i64 idx) {
          const i64 r = idx % k64;
          const i64 c = idx / k64;
          const i64 pr = d_sel[r];
          const i64 pc = d_sel[c];
          const double val = d_s_ew[pr + nmu_raw64 * pc] * d_inv_ds[r] * d_inv_ds[c];
          d_seq[idx] = val + (r == c ? lam_eq : 0.0);
        });
        double* d_evals = ar.alloc<double>(k_sel);
        dense_solver::syevd_real(dev_, d_seq, k_sel, d_evals);
        scale_evec_inv_sqrt(dev_, k_sel, d_evals, lam_eq, d_seq);
        gemm_f64(dev_, 'N', 'T', k_sel, k_sel, k_sel, 1.0, d_seq, k_sel, d_seq, k_sel, 0.0, d_sinv, k_sel);
      }
      symmetrize_inplace(dev_, k_sel, d_sinv);
    }

    // Populate persistent O(N^2) OvThcData slot.
    slot.nmu = k_sel;
    slot.naux_lr = want_full ? 0 : naux_lr_;
    slot.naux_full = want_full ? naux_full_ : 0;
    slot.nspin = nspin;
    slot.has_full = want_full;

    for (int s = 0; s < nspin; ++s) {
      slot.nocc[s] = nocc[s];
      slot.nvirt[s] = nvirt[s];
      if (!d_xo_raw[s]) continue;
      const int no = nocc[s], nv = nvirt[s];
      const i64 no64 = no, nv64 = nv;
      const i64 n_xo = no64 * k64;
      const i64 n_xv = nv64 * k64;
      slot.d_xo[s] = gpu_alloc<double>(n_xo);
      slot.d_xo_f32[s] = gpu_alloc<float>(n_xo);
      slot.d_xv[s] = gpu_alloc<double>(n_xv);
      slot.d_xv_f32[s] = gpu_alloc<float>(n_xv);
      const double* xo_src = d_xo_raw[s];
      const double* xv_src = d_xv_raw[s];
      double* xo_dst = slot.d_xo[s];
      double* xv_dst = slot.d_xv[s];
      parallel_for(dev_, n_xo, [=] __device__(i64 idx) {
        const i64 i = idx % no64;
        const i64 g = idx / no64;
        xo_dst[idx] = xo_src[i + no64 * d_sel[g]] * d_inv_d14[g];
      });
      parallel_for(dev_, n_xv, [=] __device__(i64 idx) {
        const i64 a = idx % nv64;
        const i64 g = idx / nv64;
        xv_dst[idx] = xv_src[a + nv64 * d_sel[g]] * d_inv_d14[g];
      });
      cast_d2f_buf(dev_, n_xo, slot.d_xo[s], slot.d_xo_f32[s]);
      cast_d2f_buf(dev_, n_xv, slot.d_xv[s], slot.d_xv_f32[s]);
    }

    // Theta_eq = E_sub_eq @ S_eq^-1 in exact FP64, Z_eq = Theta_eq^T @ Theta_eq.
    // Note: slot.d_xo[s] and slot.d_xv[s] already include d_inv_d14[g], so build_e_ov_matrix on them
    // directly yields the exact equilibrated E_sub_eq[P, g] = E_tgt[P, sel[g]] * d_inv_ds[g] in FP64!
    const i64 n_th = static_cast<i64>(m_tgt) * k64;
    double* d_theta = gpu_alloc<double>(n_th);
    float* d_theta_f32 = gpu_alloc<float>(n_th);
    double* d_z = gpu_alloc<double>(kk);
    float* d_z_f32 = gpu_alloc<float>(kk);
    if (want_full) {
      slot.d_theta_full = d_theta;
      slot.d_theta_full_f32 = d_theta_f32;
      slot.d_z_full = d_z;
      slot.d_z_full_f32 = d_z_f32;
    } else {
      slot.d_theta_lr = d_theta;
      slot.d_theta_lr_f32 = d_theta_f32;
      slot.d_z_lr = d_z;
      slot.d_z_lr_f32 = d_z_f32;
    }
    {
      ArenaScope esc(ar);
      double* d_e_sub = ar.alloc_zero<double>(n_th);
      if (d_e_tgt_f64) {
        const i64 na64 = m_tgt;
        parallel_for(dev_, n_th, [=] __device__(i64 idx) {
          const i64 p = idx % na64;
          const i64 g = idx / na64;
          d_e_sub[idx] = d_e_tgt_f64[p + na64 * d_sel[g]] * d_inv_ds[g];
        });
      } else {
        for (int s = 0; s < nspin; ++s) {
          if (!slot.d_xo[s]) continue;
          build_e_ov_matrix(dev_, df_tgt, nao_, nocc[s], nvirt[s], k_sel, d_co[s], d_cv[s], d_wo[s], d_wv[s],
                            slot.d_xo[s], slot.d_xv[s], spin_avg, /*use_f32=*/false, d_e_sub, nullptr);
        }
      }
      gemm_f64(dev_, 'N', 'N', m_tgt, k_sel, k_sel, 1.0, d_e_sub, m_tgt, d_sinv, k_sel, 0.0, d_theta, m_tgt);
    }
    cast_d2f_buf(dev_, n_th, d_theta, d_theta_f32);
    gemm_f64(dev_, 'T', 'N', k_sel, k_sel, m_tgt, 1.0, d_theta, m_tgt, d_theta, m_tgt, 0.0, d_z, k_sel);
    symmetrize_inplace(dev_, k_sel, d_z);
    cast_d2f_buf(dev_, kk, d_z, d_z_f32);

    slot_key = key;
    pt.mark("ov_fit");
    return slot;
  } catch (...) {
    release_ov_slot(slot);
    slot_key = 0;
    throw;
  }
}

void GtoThc::release_all() noexcept {
  release_ov_slot(ov_lr_);
  ov_key_lr_ = 0;
  release_ov_slot(ov_full_);
  ov_key_full_ = 0;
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
  free_p(d_chol_u_);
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
  ao_built_ = false;
  ao_solver_mode_ = 0;
  ao_solve_residual_ = 0.0;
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

const double* GtoThc::d_sinv() const {
  LDFT_REQUIRE(!opt_.theta_only, "GtoThc::d_sinv() unavailable in theta_only mode");
  ensure_ao_built();
  if (!d_sinv_ && d_chol_u_) {
    const i64 n_zz = static_cast<i64>(nmu_) * nmu_;
    ArenaScope sc(dev_.arena());
    double* d_uinv = dev_.arena().alloc<double>(n_zz);
    dev_.copy(d_uinv, d_chol_u_, static_cast<std::size_t>(n_zz) * sizeof(double));
    dense_solver::trtri_real(dev_, d_uinv, nmu_);
    const i64 n64 = nmu_;
    parallel_for(dev_, n_zz, [=] __device__(i64 i) {
      if (i % n64 > i / n64) d_uinv[i] = 0.0;
    });
    d_sinv_ = gpu_alloc<double>(n_zz);
    gemm_f64(dev_, 'N', 'T', nmu_, nmu_, nmu_, 1.0, d_uinv, nmu_, d_uinv, nmu_, 0.0, d_sinv_, nmu_);
    symmetrize_inplace(dev_, nmu_, d_sinv_);
  }
  return d_sinv_;
}

void GtoThc::apply_sinv_right(const double* d_a, int m, double* d_out) const {
  if (m <= 0 || nmu_ <= 0) return;
  if (d_chol_u_) {
    if (d_out != d_a) dev_.copy(d_out, d_a, static_cast<std::size_t>(m) * nmu_ * sizeof(double));
    dense_solver::potrs_right_real(dev_, d_chol_u_, nmu_, m, d_out);
  } else {
    LDFT_REQUIRE(d_sinv_ != nullptr, "GtoThc::apply_sinv_right: neither Cholesky U nor S^-1 initialized");
    gemm_f64(dev_, 'N', 'N', m, nmu_, nmu_, 1.0, d_a, m, d_sinv_, nmu_, 0.0, d_out, m);
  }
}

void GtoThc::grad_pullback_x_from_ebar(const double* d_e_bar, double* d_x_bar) const {
  auto& ar = dev_.arena();
  CrossStreamSync sync(dev_, df_lr_);
  ArenaScope sc2(ar);
  const int nd = std::clamp(df_lr_.b_device_cols(), 0, naux_lr_);
  const int pblk_host = (nd < naux_lr_) ? df_host_pblk(nao_, naux_lr_) : 0;

  const std::size_t avail = ar.capacity() - ar.used();
  const i64 nn = static_cast<i64>(nao_) * nao_;
  const i64 u_act_per_p = any_sparse_chunk_ ? static_cast<i64>(nao_) * max_sparse_na_ : 0;
  const std::size_t per_p =
      static_cast<std::size_t>(nn + u_act_per_p + static_cast<i64>(max_chunk_na_) * max_chunk_n_) * sizeof(double);
  const double budget = std::min<double>(kThcUnpackCap, 0.35 * static_cast<double>(avail));
  int pstep_dev = 1;
  if (nd > 0) {
    pstep_dev = static_cast<int>(
        std::clamp<double>(budget / std::max<double>(static_cast<double>(per_p), 1.0), 1.0, static_cast<double>(nd)));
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
        build_q_pullback(dev_, nao_, naux_lr_, p0, pb, ch.na, kb, ch.dense, d_e_bar, d_x_ao_,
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

void GtoThc::grad_pullback_lr(const double* d_dz_lr, double* d_e_bar, double* d_x_bar) const {
  if (!d_e_bar && !d_x_bar) return;
  LDFT_REQUIRE(!opt_.theta_only, "GtoThc::grad_pullback_lr requires full THC (theta_only=false)");
  LDFT_REQUIRE(d_dz_lr != nullptr, "GtoThc::grad_pullback_lr: null d_dz_lr");
  ensure_ao_built();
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
    apply_sinv_right(d_gz, nmu_, d_w);
    gemm_f64(dev_, 'N', 'N', naux_lr_, nmu_, nmu_, 2.0, d_theta_lr_, naux_lr_, d_w, nmu_, 0.0, e_bar_buf, naux_lr_);
    if (!d_x_bar) return;

    // M = Z_lr * W (reuses d_gz), P = X^T X (reuses d_w), G_P = 2 * G_S o P in place in d_w.
    gemm_f64(dev_, 'N', 'N', nmu_, nmu_, nmu_, 1.0, d_z_lr_, nmu_, d_w, nmu_, 0.0, d_gz, nmu_);
    gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_w, nmu_);
    compute_gp_from_m_and_p(dev_, nmu_, d_gz, d_w);
    gemm_f64(dev_, 'N', 'N', nao_, nmu_, nmu_, 2.0, d_x_ao_, nao_, d_w, nmu_, 0.0, d_x_bar, nao_);
  }

  // Phase 2: Accumulate X_bar^E[alpha, g] += 2 * sum_{P, beta} B_{P, alpha beta} X_{beta, g} E_bar_{P, g}.
  grad_pullback_x_from_ebar(e_bar_buf, d_x_bar);
}

void GtoThc::grad_pullback_theta(const double* d_dtheta_lr, double* d_e_bar, double* d_x_bar) const {
  if (!d_e_bar && !d_x_bar) return;
  LDFT_REQUIRE(d_dtheta_lr != nullptr, "GtoThc::grad_pullback_theta: null d_dtheta_lr");
  ensure_ao_built();
  dev_.make_current();

  // General smooth C^inf pullback of Theta = E S^-1, S = (X^T X) o (X^T X) + lambda I
  // (Song & Martinez, JCP 147, 161723 (2017)):
  //   E_bar   = dE/dE_mat = (dE/dTheta) * S^-1                    (naux_lr x nmu)
  //   M       = 0.5 * Theta^T * E_bar                             (nmu x nmu)
  //   G_S     = -(M + M^T) = -0.5 * (Theta^T E_bar + E_bar^T Theta)
  //   X_bar^S = 4 * X * (G_S o (X^T X))                           (nao x nmu)
  //   X_bar^E = 2 * sum_{P, beta} B_{P, alpha beta} X_{beta g} E_bar_{P g}.
  ArenaScope sc_outer(dev_.arena());
  auto& ar = dev_.arena();
  const i64 n_zz = static_cast<i64>(nmu_) * nmu_;
  const i64 n_tlr = static_cast<i64>(naux_lr_) * nmu_;
  double* e_bar_buf = d_e_bar ? d_e_bar : ar.alloc<double>(n_tlr);

  {
    ArenaScope sc1(ar);
    apply_sinv_right(d_dtheta_lr, naux_lr_, e_bar_buf);
    if (!d_x_bar) return;

    double* d_m = ar.alloc<double>(n_zz);
    double* d_p = ar.alloc<double>(n_zz);
    gemm_f64(dev_, 'T', 'N', nmu_, nmu_, naux_lr_, 0.5, d_theta_lr_, naux_lr_, e_bar_buf, naux_lr_, 0.0, d_m, nmu_);
    gemm_f64(dev_, 'T', 'N', nmu_, nmu_, nao_, 1.0, d_x_ao_, nao_, d_x_ao_, nao_, 0.0, d_p, nmu_);
    compute_gp_from_m_and_p(dev_, nmu_, d_m, d_p);
    gemm_f64(dev_, 'N', 'N', nao_, nmu_, nmu_, 2.0, d_x_ao_, nao_, d_p, nmu_, 0.0, d_x_bar, nao_);
  }

  grad_pullback_x_from_ebar(e_bar_buf, d_x_bar);
}

}  // namespace ldft::gto
