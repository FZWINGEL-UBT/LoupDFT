// Layer 0 (core): the GPU library handle types as opaque names, for headers that host-only translation
// units include (Device, Fft3d). The full vendor mapping is core/gpu_api.hpp (PLAN.md section 13).
//
// LDFT_HIP (set by the HIP build: tools/build_hip.sh, Makefile GPU=hip) selects AMD ROCm: hipBLAS, hipFFT and
// rocSOLVER. Without it the build is the CUDA one: cuBLAS, cuFFT and cuSOLVER.
#pragma once

#if defined(LDFT_HIP)
struct ihipStream_t;
struct _rocblas_handle;
struct hipfftHandle_t;
namespace ldft {
using GpuStream = ihipStream_t*;
using GpuBlasHandle = void*;  // hipblasHandle_t
using GpuSolverHandle = _rocblas_handle*;  // rocblas_handle (rocSOLVER takes rocBLAS handles)
using GpuFftHandle = hipfftHandle_t*;  // hipfftHandle
}  // namespace ldft
#else
struct CUstream_st;
struct cublasContext;
struct cusolverDnContext;
namespace ldft {
using GpuStream = CUstream_st*;  // cudaStream_t
using GpuBlasHandle = cublasContext*;  // cublasHandle_t
using GpuSolverHandle = cusolverDnContext*;  // cusolverDnHandle_t
using GpuFftHandle = int;  // cufftHandle
}  // namespace ldft
#endif
