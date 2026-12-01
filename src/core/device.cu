#include "core/device.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "core/parallel_for.cuh"

namespace ldft {

Device::Device(std::size_t arena_bytes) : arena_(arena_bytes) {
  LDFT_CUDA(cudaStreamCreate(&stream_));
  arena_.set_stream(stream_);
  LDFT_LIB("cuBLAS", cublasCreate(&blas_));
  LDFT_LIB("cuBLAS", cublasSetStream(blas_, stream_));
  LDFT_LIB("cuSOLVER", cusolverDnCreate(&solver_));
  LDFT_LIB("cuSOLVER", cusolverDnSetStream(solver_, stream_));
  reduce_buf_ = arena_.alloc<double>(static_cast<i64>(kReduceBlocks) * kReduceMaxK);
  LDFT_CUDA(cudaMallocHost(reinterpret_cast<void**>(&bounce_), kBounceBytes));
  int dev = 0;
  cudaDeviceProp prop;
  LDFT_CUDA(cudaGetDevice(&dev));
  LDFT_CUDA(cudaGetDeviceProperties(&prop, dev));
  cc_ = prop.major * 10 + prop.minor;
  LDFT_CUDA(cudaDeviceGetAttribute(&fp64_ratio_, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev));
  id_ = dev;
  base_mark_ = arena_.mark();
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

bool pool_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("LOUPDFT_DEVICE_POOL");
    return !(v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

std::size_t gpu_memory(int id) {
  static std::mutex m;
  static std::map<int, std::size_t> known;
  const std::lock_guard<std::mutex> lock(m);
  auto it = known.find(id);
  if (it != known.end()) return it->second;
  cudaDeviceProp prop;
  const std::size_t total = cudaGetDeviceProperties(&prop, id) == cudaSuccess ? prop.totalGlobalMem : 0;
  known[id] = total;
  return total;
}

}  // namespace

Device* Device::acquire(std::size_t arena_bytes) {
  if (pool_enabled()) {
    int id = 0;
    LDFT_CUDA(cudaGetDevice(&id));
    const std::size_t upper = std::max(2 * arena_bytes, arena_bytes + (std::size_t(64) << 20));
    DevicePool& p = device_pool();
    Device* d = nullptr;
    {
      const std::lock_guard<std::mutex> lock(p.mutex);
      auto best = p.free.end();
      for (auto it = p.free.begin(); it != p.free.end(); ++it) {
        const std::size_t cap = (*it)->arena_.capacity();
        if ((*it)->id_ != id || cap < arena_bytes || cap > upper) continue;
        if (best == p.free.end() || cap < (*best)->arena_.capacity()) best = it;
      }
      if (best != p.free.end()) {
        d = *best;
        p.free.erase(best);
        p.bytes -= d->pooled_bytes_;
      }
    }
    if (d) {
      d->recycle();
      return d;
    }
  }
  return new Device(arena_bytes);
}

void Device::release(Device* d) {
  if (!d) return;
  if (pool_enabled()) {
    std::size_t own = 0;
    {
      const std::lock_guard<std::mutex> lock(d->fft_lock_);
      own = d->fft_own_bytes_;
    }
    const std::size_t total = gpu_memory(d->id_), cap = d->arena_.capacity() + own;
    // only a device whose stream finished cleanly is handed on
    const bool clean = cudaStreamSynchronize(d->stream_) == cudaSuccess;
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
  for (Device* d : all) delete d;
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
  cufftDestroy(p.handle);
  if (p.own_area) cudaFree(p.own_area);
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
      cudaFree(plan.own_area);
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

void Device::make_current() const { LDFT_CUDA(cudaSetDevice(id_)); }

Device::~Device() {
  if (stream_) cudaStreamSynchronize(stream_);
  for (auto& kv : fft_plans_) destroy_fft_plan(kv.second);
  fft_plans_.clear();
  if (bounce_) cudaFreeHost(bounce_);
  if (solver_) cusolverDnDestroy(solver_);
  if (blas_) cublasDestroy(blas_);
  if (stream_) cudaStreamDestroy(stream_);
}

void Device::set_gemm_emulation(int mode, int mantissa_bits) {
  LDFT_REQUIRE(mode >= 0 && mode <= 3, "GEMM emulation mode must be 0, 1, 2 or 3");
  emu_mode_ = mode;
  emu_bits_ = mantissa_bits;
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
}

bool Device::begin_gemm(double work) const {
  if (emu_mode_ != 3 || work < emu_min_work_) return false;
  LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  return true;
}

void Device::end_gemm() const { LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_DEFAULT_MATH)); }

double Device::calibrate_gemm_emulation() {
  LDFT_REQUIRE(emu_mode_ == 3, "the calibration belongs to GEMM emulation mode 3");
  static std::mutex mutex;
  static std::map<std::pair<int, int>, double> known;  // (device, mantissa bits) -> crossover
  int id = 0;
  LDFT_CUDA(cudaGetDevice(&id));
  const std::lock_guard<std::mutex> lock(mutex);
  const auto hit = known.find({id, emu_bits_});
  if (hit != known.end()) return emu_min_work_ = hit->second;

  // Gram-shaped products A^T A of the solvers' kind at two sizes: 128 columns of 16384 rows (2.7e8
  // multiplications) and 256 of 32768 (2.1e9). Memory of their own: the arena belongs to the system.
  const int n1 = 128, k1 = 16384, n2 = 256, k2 = 32768;
  double *a = nullptr, *c = nullptr;
  LDFT_CUDA(cudaMalloc(&a, sizeof(double) * n2 * k2));
  LDFT_CUDA(cudaMalloc(&c, sizeof(double) * n2 * n2));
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
      LDFT_LIB("cuBLAS", cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, n, k, &one, a, k, a, k, &zero, c, n));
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
  LDFT_CUDA(cudaFree(a));
  LDFT_CUDA(cudaFree(c));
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
}

void Device::sync() const {
  if (capturing_) return;
  LDFT_CUDA(cudaStreamSynchronize(stream_));
}

void Device::upload(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
  if (bytes <= kBounceBytes) {
    const std::lock_guard<std::mutex> lock(bounce_lock_);
    std::memcpy(bounce_, src, bytes);
    LDFT_CUDA(cudaMemcpyAsync(dst, bounce_, bytes, cudaMemcpyHostToDevice, stream_));
    sync();
    return;
  }
  LDFT_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
  sync();
}
void Device::download(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
  if (bytes <= kBounceBytes) {
    const std::lock_guard<std::mutex> lock(bounce_lock_);
    LDFT_CUDA(cudaMemcpyAsync(bounce_, src, bytes, cudaMemcpyDeviceToHost, stream_));
    sync();
    std::memcpy(dst, bounce_, bytes);
    return;
  }
  LDFT_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_));
  sync();
}
void Device::copy(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
  LDFT_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream_));
}
void Device::zero(void* dst, std::size_t bytes) const {
  if (!bytes) return;
  LDFT_CUDA(cudaMemsetAsync(dst, 0, bytes, stream_));
}

}  // namespace ldft
