#include "core/device.hpp"

#include "core/gpu_api.hpp"
#if defined(LDFT_HIP)
#include <rocblas/rocblas.h>  // rocSOLVER works on rocBLAS handles
#else
#include <cusolverDn.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "core/parallel_for.cuh"

namespace ldft {

namespace {

void release_handles(GpuStream stream, GpuBlasHandle blas, GpuSolverHandle solver, char* bounce) noexcept {
  if (bounce) gpuFreeHost(bounce);
#if defined(LDFT_HIP)
  if (solver) rocblas_destroy_handle(solver);
#else
  if (solver) cusolverDnDestroy(solver);
#endif
  if (blas) gpublasDestroy(blas);
  if (stream) gpuStreamDestroy(stream);
}

}  // namespace

Device::Device(std::size_t arena_bytes) : arena_(arena_bytes) {
  int dev = 0;
  gpuDeviceProp prop;
  LDFT_CUDA(gpuGetDevice(&dev));
  LDFT_CUDA(gpuGetDeviceProperties(&prop, dev));
  cc_ = prop.major * 10 + prop.minor;
  LDFT_CUDA(gpu_fp64_ratio(dev, &fp64_ratio_));
  id_ = dev;
  try {
    LDFT_CUDA(gpuStreamCreate(&stream_));
    arena_.set_stream(stream_);
    LDFT_LIB("cuBLAS", gpublasCreate(&blas_));
    LDFT_LIB("cuBLAS", gpublasSetStream(blas_, stream_));
#if defined(LDFT_HIP)
    LDFT_LIB("rocBLAS", rocblas_create_handle(&solver_));
    LDFT_LIB("rocBLAS", rocblas_set_stream(solver_, stream_));
#else
    LDFT_LIB("cuSOLVER", cusolverDnCreate(&solver_));
    LDFT_LIB("cuSOLVER", cusolverDnSetStream(solver_, stream_));
#endif
    reduce_buf_ = arena_.alloc<double>(static_cast<i64>(kReduceBlocks) * kReduceMaxK);
    LDFT_CUDA(gpuMallocHost(reinterpret_cast<void**>(&bounce_), kBounceBytes));
    base_mark_ = arena_.mark();
  } catch (...) {
    release_handles(stream_, blas_, solver_, bounce_);
    throw;
  }
}

namespace {

struct DevicePool {
  std::mutex mutex;
  std::vector<Device*> free;
  std::size_t bytes = 0;
};

// Never destroyed: the devices it still holds at exit go with the CUDA context.
DevicePool& device_pool() {
  static DevicePool* p = new DevicePool;
  return *p;
}

}  // namespace

bool Device::pool_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("LOUPDFT_DEVICE_POOL");
    return !(v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

namespace {

std::size_t gpu_memory(int id) {
  static std::mutex m;
  static std::map<int, std::size_t> known;
  const std::lock_guard<std::mutex> lock(m);
  auto it = known.find(id);
  if (it != known.end()) return it->second;
  gpuDeviceProp prop;
  const std::size_t total = gpuGetDeviceProperties(&prop, id) == gpuSuccess ? prop.totalGlobalMem : 0;
  known[id] = total;
  return total;
}

}  // namespace

Device* Device::acquire(std::size_t arena_bytes, bool transient) {
  if (pool_enabled()) {
    int id = 0;
    LDFT_CUDA(gpuGetDevice(&id));
    const std::size_t upper = std::max(2 * arena_bytes, arena_bytes + (std::size_t(64) << 20));
    DevicePool& p = device_pool();
    Device* d = nullptr;
    {
      const std::lock_guard<std::mutex> lock(p.mutex);
      auto best = p.free.end();
      for (auto it = p.free.begin(); it != p.free.end(); ++it) {
        const std::size_t cap = (*it)->arena_.capacity();
        if ((*it)->id_ != id || (transient ? cap != 0 : (cap < arena_bytes || cap > upper))) continue;
        if (best == p.free.end() || cap < (*best)->arena_.capacity()) best = it;
      }
      if (best != p.free.end()) {
        d = *best;
        p.free.erase(best);
        p.bytes -= d->pooled_bytes_;
      }
    }
    if (d) {
      std::unique_ptr<Device> owner(d);
      if (transient) {
        d->arena_.reserve(arena_bytes);
        d->reduce_buf_ = d->arena_.alloc<double>(static_cast<i64>(kReduceBlocks) * kReduceMaxK);
        d->base_mark_ = d->arena_.mark();
      }
      d->recycle();
      return owner.release();
    }
  }
  return new Device(arena_bytes);
}

void Device::release(Device* d, bool transient) {
  if (!d) return;
  // (a pooled device goes to another system: no row split of this one's group, PLAN.md section 15)
  d->set_row_split(nullptr, 0, 0.0);
  d->pause_row_split(false);
  if (pool_enabled()) {
    std::size_t own = 0;
    {
      const std::lock_guard<std::mutex> lock(d->fft_lock_);
      own = d->fft_own_bytes_;
    }
    // Do not hand on a failed stream, or a stale pointer into a released arena.
    bool clean = gpuStreamSynchronize(d->stream_) == gpuSuccess;
    if (clean && transient) {
      clean = d->arena_.discard();
      d->reduce_buf_ = nullptr;
      d->base_mark_ = 0;
    }
    const std::size_t total = gpu_memory(d->id_), cap = d->arena_.capacity() + own;
    if (clean && total > 0 && cap <= total / 16) {
      DevicePool& p = device_pool();
      const std::lock_guard<std::mutex> lock(p.mutex);
      if (p.free.size() < 8 && p.bytes + cap <= total / 8) {
        p.free.push_back(d);
        d->pooled_bytes_ = cap;
        p.bytes += cap;
        return;
      }
    }
  }
  delete d;
}

int Device::drain_pool() {
  DevicePool& p = device_pool();
  std::vector<Device*> all;
  {
    const std::lock_guard<std::mutex> lock(p.mutex);
    all.swap(p.free);
    p.bytes = 0;
  }
  if (!all.empty()) {
    int prev = 0;
    (void)gpuGetDevice(&prev);
    for (Device* d : all) {
      (void)gpuSetDevice(d->id());
      delete d;
    }
    (void)gpuSetDevice(prev);
  }
  return static_cast<int>(all.size());
}

int Device::pooled() {
  DevicePool& p = device_pool();
  const std::lock_guard<std::mutex> lock(p.mutex);
  return static_cast<int>(p.free.size());
}

void Device::recycle() {
  sync();
  arena_.reset_to(base_mark_);
  set_gemm_emulation(0, 0);
  emu_min_work_ = 1e300;
  prof_.reset();
  prof_.enabled = false;
}

void Device::destroy_fft_plan(FftPlan& p) noexcept {
  gpufftDestroy(p.handle);
  if (p.own_area) gpuFree(p.own_area);
  p.own_area = nullptr;
}

bool Device::take_fft_plan(const FftPlanKey& key, FftPlan& plan) {
  const std::lock_guard<std::mutex> lock(fft_lock_);
  for (auto it = fft_plans_.rbegin(); it != fft_plans_.rend(); ++it) {
    if (it->first != key) continue;
    plan = it->second;
    if (plan.own_area) fft_own_bytes_ -= plan.work;
    fft_plans_.erase(std::next(it).base());
    return true;
  }
  return false;
}

void Device::keep_fft_plan(const FftPlanKey& key, FftPlan plan) noexcept {
  try {
    const std::lock_guard<std::mutex> lock(fft_lock_);
    if (plan.own_area && fft_own_bytes_ + plan.work > kFftOwnBytes) {
      gpuFree(plan.own_area);
      plan.own_area = nullptr;
    }
    if (plan.own_area) fft_own_bytes_ += plan.work;
    fft_plans_.emplace_back(key, plan);
    while (fft_plans_.size() > kFftPlans) {
      FftPlan& old = fft_plans_.front().second;
      if (old.own_area) fft_own_bytes_ -= old.work;
      destroy_fft_plan(old);
      fft_plans_.erase(fft_plans_.begin());
    }
  } catch (...) {
    destroy_fft_plan(plan);
  }
}

int Device::cached_fft_plans() const {
  const std::lock_guard<std::mutex> lock(fft_lock_);
  return static_cast<int>(fft_plans_.size());
}

void Device::make_current() const { LDFT_CUDA(gpuSetDevice(id_)); }

Device::~Device() {
  if (stream_) gpuStreamSynchronize(stream_);
  for (auto& kv : fft_plans_) destroy_fft_plan(kv.second);
  fft_plans_.clear();
  release_handles(stream_, blas_, solver_, bounce_);
}

void Device::set_gemm_emulation(int mode, int mantissa_bits) {
  LDFT_REQUIRE(mode >= 0 && mode <= 3, "GEMM emulation mode must be 0, 1, 2 or 3");
  emu_mode_ = mode;
  emu_bits_ = mantissa_bits;
#if !LDFT_GEMM_EMULATION
  return;  // native FP64 only (core/gpu_api.hpp)
#else
  if (mode == 0) {
    LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_DEFAULT_MATH));
    return;
  }
  // mode 3 switches the math mode per product (begin_gemm); the strategy and the mantissa are set here
  LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, mode == 3 ? CUBLAS_DEFAULT_MATH : CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  LDFT_LIB("cuBLAS", cublasSetEmulationStrategy(
                         blas_, mode == 1 ? CUBLAS_EMULATION_STRATEGY_PERFORMANT : CUBLAS_EMULATION_STRATEGY_EAGER));
  if (mantissa_bits > 0) {
    LDFT_LIB("cuBLAS", cublasSetFixedPointEmulationMantissaControl(blas_, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
    LDFT_LIB("cuBLAS", cublasSetFixedPointEmulationMaxMantissaBitCount(blas_, mantissa_bits));
  } else {
    LDFT_LIB("cuBLAS", cublasSetFixedPointEmulationMantissaControl(blas_, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
  }
#endif
}

bool Device::begin_gemm(double work) const {
#if !LDFT_GEMM_EMULATION
  (void)work;
  return false;
#else
  if (emu_mode_ != 3 || work < emu_min_work_) return false;
  LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  return true;
#endif
}

void Device::end_gemm() const {
#if LDFT_GEMM_EMULATION
  LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_DEFAULT_MATH));
#endif
}

double Device::calibrate_gemm_emulation() {
  LDFT_REQUIRE(emu_mode_ == 3, "the calibration belongs to GEMM emulation mode 3");
#if !LDFT_GEMM_EMULATION
  return emu_min_work_ = 1e300;  // no emulated GEMMs on this platform
#else
  static std::mutex mutex;
  static std::map<std::pair<int, int>, double> known;  // (device, mantissa bits) -> crossover
  int id = 0;
  LDFT_CUDA(gpuGetDevice(&id));
  const std::lock_guard<std::mutex> lock(mutex);
  const auto hit = known.find({id, emu_bits_});
  if (hit != known.end()) return emu_min_work_ = hit->second;

  // Gram-shaped products A^T A of the solvers' kind at two sizes: 128 columns of 16384 rows (2.7e8
  // multiplications) and 256 of 32768 (2.1e9). Memory of their own: the arena belongs to the system.
  const int n1 = 128, k1 = 16384, n2 = 256, k2 = 32768;
  double *a = nullptr, *c = nullptr;
  LDFT_CUDA(gpuMalloc(&a, sizeof(double) * n2 * k2));
  LDFT_CUDA(gpuMalloc(&c, sizeof(double) * n2 * n2));
  parallel_for(*this, static_cast<i64>(n2) * k2, [=] __device__(i64 i) {
    unsigned x = static_cast<unsigned>(i) * 2654435761u;
    x ^= x >> 15;
    a[i] = x * 2.3283064365386963e-10 - 0.5;
  });
  const double one = 1.0, zero = 0.0;
  auto seconds = [&](bool emulated, int n, int k) {
    LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, emulated ? CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH : CUBLAS_DEFAULT_MATH));
    double best = 1e300;
    for (int rep = 0; rep < 4; ++rep) {  // the first run warms the library up
      sync();
      const auto t0 = std::chrono::steady_clock::now();
      LDFT_LIB("cuBLAS", gpublasDgemm(blas_, GPUBLAS_OP_T, GPUBLAS_OP_N, n, n, k, &one, a, k, a, k, &zero, c, n));
      sync();
      const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (rep > 0) best = std::min(best, t);
    }
    return best;
  };
  const double w1 = static_cast<double>(n1) * n1 * k1, w2 = static_cast<double>(n2) * n2 * k2;
  const double tn2 = seconds(false, n2, k2);
  const double te1 = seconds(true, n1, k1), te2 = seconds(true, n2, k2);
  LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_DEFAULT_MATH));
  sync();
  LDFT_CUDA(gpuFree(a));
  LDFT_CUDA(gpuFree(c));
  // native: t = W / rn; emulated: t = t0 + W / re. Emulated from a third above the crossover on.
  const double rn = w2 / tn2;
  double work = 1e300;
  if (te2 > te1) {
    const double re = (w2 - w1) / (te2 - te1), t0 = std::max(0.0, te1 - w1 / re);
    if (re > 1.2 * rn) work = std::max(1e6, 1.3 * t0 / (1.0 / rn - 1.0 / re));
  } else if (te2 < tn2) {
    work = w1;  // no growth measured between the sizes: emulated from the smaller one on
  }
  known[{id, emu_bits_}] = work;
  return emu_min_work_ = work;
#endif
}

void Device::sync() const {
  if (capturing_) return;
  LDFT_CUDA(gpuStreamSynchronize(stream_));
}

void Device::upload(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
  if (bytes <= kBounceBytes) {
    const std::lock_guard<std::mutex> lock(bounce_lock_);
    std::memcpy(bounce_, src, bytes);
    LDFT_CUDA(gpuMemcpyAsync(dst, bounce_, bytes, gpuMemcpyHostToDevice, stream_));
    sync();
    return;
  }
  LDFT_CUDA(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyHostToDevice, stream_));
  sync();
}
void Device::download(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
  if (bytes <= kBounceBytes) {
    const std::lock_guard<std::mutex> lock(bounce_lock_);
    LDFT_CUDA(gpuMemcpyAsync(bounce_, src, bytes, gpuMemcpyDeviceToHost, stream_));
    sync();
    std::memcpy(dst, bounce_, bytes);
    return;
  }
  LDFT_CUDA(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToHost, stream_));
  sync();
}
void Device::copy(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
  LDFT_CUDA(gpuMemcpyAsync(dst, src, bytes, gpuMemcpyDeviceToDevice, stream_));
}
void Device::zero(void* dst, std::size_t bytes) const {
  if (!bytes) return;
  LDFT_CUDA(gpuMemsetAsync(dst, 0, bytes, stream_));
}

}  // namespace ldft
