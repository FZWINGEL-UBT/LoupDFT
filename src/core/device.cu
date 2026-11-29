#include "core/device.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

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
}

void Device::make_current() const { LDFT_CUDA(cudaSetDevice(id_)); }

Device::~Device() {
  if (stream_) cudaStreamSynchronize(stream_);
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

void Device::sync() const { LDFT_CUDA(cudaStreamSynchronize(stream_)); }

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
