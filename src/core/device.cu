#include "core/device.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

namespace ldft {

Device::Device(std::size_t arena_bytes) : arena_(arena_bytes) {
  LDFT_CUDA(cudaStreamCreate(&stream_));
  LDFT_LIB("cuBLAS", cublasCreate(&blas_));
  LDFT_LIB("cuBLAS", cublasSetStream(blas_, stream_));
  LDFT_LIB("cuSOLVER", cusolverDnCreate(&solver_));
  LDFT_LIB("cuSOLVER", cusolverDnSetStream(solver_, stream_));
  reduce_buf_ = arena_.alloc<double>(static_cast<i64>(kReduceBlocks) * kReduceMaxK);
  int dev = 0;
  cudaDeviceProp prop;
  LDFT_CUDA(cudaGetDevice(&dev));
  LDFT_CUDA(cudaGetDeviceProperties(&prop, dev));
  cc_ = prop.major * 10 + prop.minor;
}

Device::~Device() {
  if (stream_) cudaStreamSynchronize(stream_);
  if (solver_) cusolverDnDestroy(solver_);
  if (blas_) cublasDestroy(blas_);
  if (stream_) cudaStreamDestroy(stream_);
}

void Device::set_gemm_emulation(int mode, int mantissa_bits) {
  LDFT_REQUIRE(mode >= 0 && mode <= 2, "GEMM emulation mode must be 0, 1 or 2");
  if (mode == 0) {
    LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_DEFAULT_MATH));
    return;
  }
  LDFT_LIB("cuBLAS", cublasSetMathMode(blas_, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  LDFT_LIB("cuBLAS", cublasSetEmulationStrategy(
                         blas_, mode == 2 ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_PERFORMANT));
  if (mantissa_bits > 0) {
    LDFT_LIB("cuBLAS", cublasSetFixedPointEmulationMantissaControl(blas_, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
    LDFT_LIB("cuBLAS", cublasSetFixedPointEmulationMaxMantissaBitCount(blas_, mantissa_bits));
  } else {
    LDFT_LIB("cuBLAS", cublasSetFixedPointEmulationMantissaControl(blas_, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
  }
}

void Device::sync() const { LDFT_CUDA(cudaStreamSynchronize(stream_)); }

void Device::upload(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
  LDFT_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
  sync();
}
void Device::download(void* dst, const void* src, std::size_t bytes) const {
  if (!bytes) return;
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
