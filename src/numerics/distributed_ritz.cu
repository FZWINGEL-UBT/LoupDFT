#include "numerics/distributed_ritz.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "core/comm.hpp"
#include "core/device.hpp"
#include "core/error.hpp"
#include "core/parallel_for.cuh"
#include "numerics/host_lapack.hpp"

#if !defined(LDFT_HIP) && __has_include(<cusolverMg.h>)
// Optional, single-process API. Do not make a deprecated CUDA component
// a link or load dependency of the general CUDA/HIP library.
#define DISABLE_CUSOLVERMG_DEPRECATED
#include <cusolverMg.h>
#include <dlfcn.h>
#define LDFT_HAVE_MG
#endif

namespace ldft {
bool DistributedRitz::enabled(int n) const {
  const char* text = std::getenv("LOUPDFT_MG_RITZ_MIN");
  if (!text || !*text) return false;
  int cutoff = 0;
  const char* end = text + std::strlen(text);
  const auto result = std::from_chars(text, end, cutoff);
  LDFT_REQUIRE(result.ec == std::errc{} && result.ptr == end && cutoff >= 0,
               "LOUPDFT_MG_RITZ_MIN must be a nonnegative matrix order");
  return cutoff && n >= cutoff;
}

#ifdef LDFT_HAVE_MG
namespace {
// NVIDIA cuSOLVER manual §3.5.1 and CUDALibrarySamples/cuSOLVER/MgSyevd:
// one host issuer, 1 x G device grid, packed column tiles, lower triangle,
// one lwork-element buffer per device. The spectrum is returned on host.
struct Mg {
  void* lib;
  template <class T>
  T symbol(const char* name) {
    auto f = reinterpret_cast<T>(dlsym(lib, name));
    LDFT_REQUIRE(f, "cuSOLVERMg missing " << name);
    return f;
  }
#define MG_FN(name) decltype(&cusolverMg##name) name = symbol<decltype(&cusolverMg##name)>("cusolverMg" #name)
  MG_FN(Create);
  MG_FN(Destroy);
  MG_FN(DeviceSelect);
  MG_FN(CreateDeviceGrid);
  MG_FN(DestroyGrid);
  MG_FN(CreateMatrixDesc);
  MG_FN(DestroyMatrixDesc);
  MG_FN(Syevd_bufferSize);
  MG_FN(Syevd);
#undef MG_FN
};

const Mg& library() {
  static const Mg api = [] {
    const auto name = "libcusolverMg.so." + std::to_string(CUSOLVER_VER_MAJOR);
    void* lib = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
    LDFT_REQUIRE(lib, "LOUPDFT_MG_RITZ_MIN requires " << name << ": " << dlerror());
    return Mg{lib};
  }();
  return api;
}

struct CurrentDevice {
  int saved;
  CurrentDevice() { LDFT_CUDA(cudaGetDevice(&saved)); }
  ~CurrentDevice() { (void)cudaSetDevice(saved); }
};

struct Matrix {
  const Mg* api = nullptr;
  cudaLibMgMatrixDesc_t desc = nullptr;
  ~Matrix() { if (desc) api->DestroyMatrixDesc(desc); }
};

template <class T, class R>
__device__ T lower(Cplx<R> z, bool diagonal) {
  if constexpr (std::is_same_v<T, c64>) return {double(z.re), diagonal ? 0.0 : -double(z.im)};
  else return T(z.re);
}

template <class R>
__device__ Cplx<R> narrow(c64 z) { return {R(z.re), R(z.im)}; }
template <class R>
__device__ R narrow(double x) { return R(x); }

template <class R>
__device__ Cplx<R> coefficient(Cplx<R> z) { return z; }
template <class R>
__device__ Cplx<R> coefficient(R x) { return {x, 0}; }

// Columns of [0,end) stored at rank r in the packed cyclic distribution.
int columns(int end, int tile, int g, int r) {
  const int round = tile * g;
  return end / round * tile + std::clamp(end % round - r * tile, 0, tile);
}
}  // namespace

struct DistributedRitz::Context {
  const Mg& api = library();
  cusolverMgHandle_t handle = nullptr;
  cudaLibMgGrid_t grid = nullptr;
  std::vector<void*> matrices;

  void init(std::vector<int> ids) {
    const int g = static_cast<int>(ids.size());
    LDFT_LIB("cuSOLVERMg", api.Create(&handle));
    LDFT_LIB("cuSOLVERMg", api.DeviceSelect(handle, g, ids.data()));
    for (int id : ids) {
      LDFT_CUDA(cudaSetDevice(id));
      for (int other : ids) {
        if (other == id) continue;
        int access = 0;
        LDFT_CUDA(cudaDeviceCanAccessPeer(&access, id, other));
        LDFT_REQUIRE(access, "distributed Ritz requires full peer access");
        const auto status = cudaDeviceEnablePeerAccess(other, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else LDFT_CUDA(status);
      }
    }
    LDFT_LIB("cuSOLVERMg", api.CreateDeviceGrid(&grid, 1, g, ids.data(), CUDALIBMG_GRID_MAPPING_COL_MAJOR));
  }

  ~Context() {
    int saved = 0;
    (void)cudaGetDevice(&saved);
    if (grid) api.DestroyGrid(grid);
    if (handle) api.Destroy(handle);
    (void)cudaSetDevice(saved);
  }

  template <class T, class R>
  static void run(std::unique_ptr<Context>& ctx, Device& dev, Cplx<R>* a, int n, double* w, int keep) {
    constexpr bool complex = std::is_same_v<T, c64>;
    constexpr bool single = std::is_same_v<T, float>;
    using Value = std::conditional_t<single, float, double>;
    constexpr auto scalar = single ? CUDA_R_32F : CUDA_R_64F;
    constexpr auto type = complex ? CUDA_C_64F : scalar;
    auto& team = *dev.row_split();
    const int g = team.size(), rank = team.rank();
    const int tile = std::min(256, n / g);
    const i64 slots = i64(n) * tile * ((n + tile * g - 1) / (tile * g));
    ArenaScope scope(dev.arena());
    T* panel = dev.arena().alloc<T>(slots);
    // The projected problem is already replicated. Extract directly
    // from its upper triangle; no scatter and no read of stale lower data.
    parallel_for(dev, i64(n) * columns(n, tile, g, rank), [=] __device__(i64 i) {
      const int row = i % n, local = i / n;
      const int col = (local / tile * g + rank) * tile + local % tile;
      if (row < col) return;
      const auto z = a[i64(row) * n + col];
      panel[i] = lower<T>(z, row == col);
    });
    dev.sync();  // Mg uses private streams.
    std::vector<Value> values(rank == 0 ? n : (w ? keep : 0));
    Matrix m;
    int64_t lwork = 0;
    team.on_primary(panel, [&](const std::vector<void*>& tiles, const std::vector<int>& ids) {
      CurrentDevice restore;
      if (!ctx) {
        for (int i = 0; i < g; ++i)
          LDFT_REQUIRE(std::find(ids.begin(), ids.begin() + i, ids[i]) == ids.begin() + i,
                       "distributed Ritz requires distinct GPUs");
        auto next = std::make_unique<Context>();
        next->init(ids);
        ctx = std::move(next);
      }
      ctx->matrices = tiles;
      const Mg& api = ctx->api;
      m.api = &api;
      LDFT_LIB("cuSOLVERMg", api.CreateMatrixDesc(&m.desc, n, n, n, tile, type, ctx->grid));
      LDFT_LIB("cuSOLVERMg", api.Syevd_bufferSize(ctx->handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
               n, ctx->matrices.data(), 1, 1, m.desc, values.data(), scalar, type, &lwork));
    });
    team.broadcast(&lwork, sizeof(lwork));
    {
      ArenaScope scratch(dev.arena());
      T* work = dev.arena().alloc<T>(lwork);
      team.on_primary(work, [&](std::vector<void*>& buffers, const std::vector<int>&) {
        CurrentDevice restore;
        int info = 0;
        LDFT_LIB("cuSOLVERMg", ctx->api.Syevd(ctx->handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                 n, ctx->matrices.data(), 1, 1, m.desc, values.data(), scalar, type, buffers.data(), lwork, &info));
        LDFT_REQUIRE(info == 0, "cuSOLVERMg eigensolve failed, info=" << info);
      });
      LDFT_CUDA(cudaDeviceSynchronize());
    }
    if (w) {
      team.broadcast(values.data(), keep * sizeof(Value));
      if constexpr (single) {
        std::vector<double> wide(values.begin(), values.begin() + keep);
        dev.upload(w, wide.data(), keep * sizeof(double));
      } else dev.upload(w, values.data(), keep * sizeof(double));
    }
    // First keep eigenvectors only. No padding on the wire, including
    // an incomplete last tile or ranks owning no retained columns.
    using Packet = std::conditional_t<complex, Cplx<R>, R>;
    Packet* packets = dev.arena().alloc<Packet>(i64(keep) * n);
    std::vector<Comm::Segment> parts;
    parts.reserve(g);
    i64 start = 0;
    for (int r = 0; r < g; ++r) {
      const i64 count = i64(n) * columns(keep, tile, g, r);
      if (count) {
        parts.push_back({start * sizeof(Packet), count * sizeof(Packet), r});
        if (rank == r) {
          if constexpr (std::is_same_v<T, Packet>) dev.copy(packets + start, panel, count * sizeof(T));
          else parallel_for(dev, count, [=] __device__(i64 i) {
            packets[start + i] = narrow<R>(panel[i]);
          });
        }
      }
      start += count;
    }
    team.allgather_device(packets, parts);
    parallel_for(dev, i64(keep) * n, [=] __device__(i64 i) {
      const int j = i / n, owner = j / tile % g, round = g * tile;
      const int before = keep / round * tile * owner + min(keep % round, owner * tile);
      const auto v = packets[i64(before + j / round * tile + j % tile) * n + i % n];
      a[i] = coefficient(v);
    });
  }
};
#else
struct DistributedRitz::Context {};
#endif

DistributedRitz::DistributedRitz() = default;
DistributedRitz::~DistributedRitz() = default;

template <class R>
void DistributedRitz::solve(Device& dev, Cplx<R>* a, int n, double* w, bool real, int keep, bool fp32) {
#ifdef LDFT_HAVE_MG
  ScopedTimer timer(dev, "Ritz: distributed dense");
  if (!real) return Context::run<c64>(context_, dev, a, n, w, keep);
  // syev_single_batched promotes small host LAPACK solves to double.
  // Distribution must not reduce the predictor precision for those orders.
  if (fp32 && !host_lapack::use(n, 1)) return Context::run<float>(context_, dev, a, n, w, keep);
  Context::run<double>(context_, dev, a, n, w, keep);
#else
  LDFT_FAIL("LOUPDFT_MG_RITZ_MIN requires a CUDA build with cusolverMg.h");
#endif
}
template void DistributedRitz::solve(Device&, c32*, int, double*, bool, int, bool);
template void DistributedRitz::solve(Device&, c64*, int, double*, bool, int, bool);
}  // namespace ldft
