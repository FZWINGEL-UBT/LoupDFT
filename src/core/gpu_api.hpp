// Layer 0 (core): one name for each GPU runtime, BLAS and FFT entry point the engine uses, mapped to CUDA
// (cudart, cuBLAS, cuFFT) or, with LDFT_HIP, to AMD ROCm (HIP runtime, hipBLAS, hipFFT). The engine calls
// only the gpu* / GPU* names below; this header is the one place that names a vendor library (besides the
// dense-solver backends numerics/dense_solver_{cuda,rocm}.cu, whose APIs differ too much for a rename:
// PLAN.md section 13).
//
// The mapping is by macro, as the vendors' own porting headers do, so that the CUDA build compiles exactly
// the calls it compiled before (same overloads, same templates, same inlining).
//
// Lanes: the kernels exchange data inside groups of 32 consecutive threads ("warps" in the comments).
// On NVIDIA that is the warp. On AMD CDNA (wave64) a 32-lane group is half a wavefront and on RDNA
// (wave32) a wavefront; shfl_xor32 and ballot32 below confine every exchange to the 32-lane group, so the
// same kernels are correct for both wave sizes. Code must not assume more than that (no 0xffffffff masks
// or __shfl*_sync / __syncwarp outside this header, no lane counts from warpSize).
#pragma once

#include "core/gpu_handles.hpp"

#if defined(LDFT_HIP)
// ---------------------------------------------------------------------------------------------- AMD ROCm
#ifndef HIPBLAS_V2
#define HIPBLAS_V2  // hipBLAS complex types are hipFloatComplex / hipDoubleComplex (ROCm >= 6.0)
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipfft/hipfft.h>

#define LDFT_GPU_VENDOR "HIP"

// runtime
using gpuError_t = hipError_t;
using gpuStream_t = hipStream_t;
using gpuDeviceProp = hipDeviceProp_t;
using gpuGraph_t = hipGraph_t;
using gpuGraphExec_t = hipGraphExec_t;
#define gpuSuccess hipSuccess
#define gpuErrorInvalidValue hipErrorInvalidValue
#define gpuErrorMemoryAllocation hipErrorOutOfMemory
#define gpuErrorUnknown hipErrorUnknown
#define gpuErrorInvalidResourceHandle hipErrorInvalidResourceHandle
#define gpuGetLastError hipGetLastError
#define gpuGetErrorString hipGetErrorString
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMallocHost(ptr, bytes) hipHostMalloc(ptr, bytes, hipHostMallocDefault)
#define gpuFreeHost hipHostFree
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemcpy2DAsync hipMemcpy2DAsync
#define gpuMemsetAsync hipMemsetAsync
#define gpuMemGetInfo hipMemGetInfo
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuStreamCreate hipStreamCreate
using gpuEvent_t = hipEvent_t;
#define gpuEventCreateWithFlags hipEventCreateWithFlags
#define gpuEventDisableTiming hipEventDisableTiming
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventElapsedTime hipEventElapsedTime
#define gpuEventDestroy hipEventDestroy
#define gpuStreamWaitEvent hipStreamWaitEvent
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuStreamGetId hipStreamGetId
#define gpuGetDevice hipGetDevice
#define gpuSetDevice hipSetDevice
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuMemcpyPeerAsync hipMemcpyPeerAsync
#define gpuDeviceCanAccessPeer hipDeviceCanAccessPeer
#define gpuDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define gpuErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuDeviceGetAttribute hipDeviceGetAttribute
#define gpuDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define gpuFuncSetAttribute hipFuncSetAttribute
#define gpuFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define gpuStreamBeginCapture hipStreamBeginCapture
#define gpuStreamEndCapture hipStreamEndCapture
#define gpuStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define gpuGraphInstantiate(exec, graph, flags) hipGraphInstantiateWithFlags(exec, graph, flags)
#define gpuGraphLaunch hipGraphLaunch
#define gpuGraphDestroy hipGraphDestroy
#define gpuGraphExecDestroy hipGraphExecDestroy

// BLAS (hipBLAS: the cuBLAS-shaped interface over rocBLAS)
using gpublasHandle_t = hipblasHandle_t;
using gpublasStatus_t = hipblasStatus_t;
using gpublasOperation_t = hipblasOperation_t;
using gpublasComputeType_t = hipblasComputeType_t;
using gpublasGemmAlgo_t = hipblasGemmAlgo_t;
using gpuDataType = hipDataType;
using gpuDoubleComplex = hipDoubleComplex;
using gpuFloatComplex = hipFloatComplex;
using gpuBf16 = hip_bfloat16;
using gpuFp16 = __half;
#define GPUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define GPUBLAS_STATUS_NOT_SUPPORTED HIPBLAS_STATUS_NOT_SUPPORTED
#define GPUBLAS_OP_N HIPBLAS_OP_N
#define GPUBLAS_OP_T HIPBLAS_OP_T
#define GPUBLAS_OP_C HIPBLAS_OP_C
#define GPUBLAS_SIDE_LEFT HIPBLAS_SIDE_LEFT
#define GPUBLAS_SIDE_RIGHT HIPBLAS_SIDE_RIGHT
#define GPUBLAS_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#define GPUBLAS_FILL_MODE_LOWER HIPBLAS_FILL_MODE_LOWER
#define GPUBLAS_DIAG_NON_UNIT HIPBLAS_DIAG_NON_UNIT
#define GPUBLAS_DIAG_UNIT HIPBLAS_DIAG_UNIT
#define GPU_R_32F HIP_R_32F
#define GPU_R_16BF HIP_R_16BF
#define GPU_R_16F HIP_R_16F
#define GPU_C_32F HIP_C_32F
#define GPU_R_64F HIP_R_64F
#define GPU_C_64F HIP_C_64F
#define GPUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
// ROCm/hipBLAS has no TF32 compute mode on CDNA (gfx90a/gfx942); maps safely to FP32 compute.
#define GPUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define GPUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define gpublasCreate hipblasCreate
#define gpublasDestroy hipblasDestroy
#define gpublasSetStream hipblasSetStream
#define gpublasGetStream hipblasGetStream
#define gpublasDgemm hipblasDgemm
#define gpublasDgemmStridedBatched hipblasDgemmStridedBatched
#define gpublasSgemmStridedBatched hipblasSgemmStridedBatched
#define gpublasZgemmStridedBatched hipblasZgemmStridedBatched
#define gpublasCgemmStridedBatched hipblasCgemmStridedBatched
#define gpublasDtrsm hipblasDtrsm
#define gpublasStrsm hipblasStrsm
#define gpublasSsyrk hipblasSsyrk
#define gpublasZtrsmBatched hipblasZtrsmBatched
#define gpublasCtrsmBatched hipblasCtrsmBatched
#define gpublasGemmEx hipblasGemmEx
#define gpublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
// cuBLAS's FP64 fixed-point emulation (CUDA 13) has no ROCm counterpart: Device keeps native FP64 there.
#define LDFT_GEMM_EMULATION 0
#define LDFT_HAS_TF32 0

// FFT (hipFFT over rocFFT)
using gpufftHandle = hipfftHandle;
using gpufftComplex = hipfftComplex;
using gpufftDoubleComplex = hipfftDoubleComplex;
using gpufftDoubleReal = hipfftDoubleReal;
#define GPUFFT_SUCCESS HIPFFT_SUCCESS
#define GPUFFT_FORWARD HIPFFT_FORWARD
#define GPUFFT_INVERSE HIPFFT_BACKWARD
#define GPUFFT_Z2Z HIPFFT_Z2Z
#define GPUFFT_C2C HIPFFT_C2C
#define GPUFFT_D2Z HIPFFT_D2Z
#define GPUFFT_Z2D HIPFFT_Z2D
#define gpufftCreate hipfftCreate
#define gpufftDestroy hipfftDestroy
#define gpufftSetAutoAllocation hipfftSetAutoAllocation
#define gpufftMakePlanMany hipfftMakePlanMany
#define gpufftSetWorkArea hipfftSetWorkArea
#define gpufftSetStream hipfftSetStream
#define gpufftExecZ2Z hipfftExecZ2Z
#define gpufftExecC2C hipfftExecC2C
#define gpufftExecD2Z hipfftExecD2Z
#define gpufftExecZ2D hipfftExecZ2D

#else
// ------------------------------------------------------------------------------------------------- CUDA
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cufft.h>

#define LDFT_GPU_VENDOR "CUDA"

using gpuError_t = cudaError_t;
using gpuStream_t = cudaStream_t;
using gpuDeviceProp = cudaDeviceProp;
using gpuGraph_t = cudaGraph_t;
using gpuGraphExec_t = cudaGraphExec_t;
#define gpuSuccess cudaSuccess
#define gpuErrorInvalidValue cudaErrorInvalidValue
#define gpuErrorMemoryAllocation cudaErrorMemoryAllocation
#define gpuErrorUnknown cudaErrorUnknown
#define gpuErrorInvalidResourceHandle cudaErrorInvalidResourceHandle
#define gpuGetLastError cudaGetLastError
#define gpuGetErrorString cudaGetErrorString
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMallocHost cudaMallocHost
#define gpuFreeHost cudaFreeHost
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemcpy2DAsync cudaMemcpy2DAsync
#define gpuMemsetAsync cudaMemsetAsync
#define gpuMemGetInfo cudaMemGetInfo
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuStreamCreate cudaStreamCreate
using gpuEvent_t = cudaEvent_t;
#define gpuEventCreateWithFlags cudaEventCreateWithFlags
#define gpuEventDisableTiming cudaEventDisableTiming
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventElapsedTime cudaEventElapsedTime
#define gpuEventDestroy cudaEventDestroy
#define gpuStreamWaitEvent cudaStreamWaitEvent
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuStreamDestroy cudaStreamDestroy
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuStreamGetId cudaStreamGetId
#define gpuGetDevice cudaGetDevice
#define gpuSetDevice cudaSetDevice
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuMemcpyPeerAsync cudaMemcpyPeerAsync
#define gpuDeviceCanAccessPeer cudaDeviceCanAccessPeer
#define gpuDeviceEnablePeerAccess cudaDeviceEnablePeerAccess
#define gpuErrorPeerAccessAlreadyEnabled cudaErrorPeerAccessAlreadyEnabled
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuDeviceGetAttribute cudaDeviceGetAttribute
#define gpuDevAttrMaxSharedMemoryPerBlockOptin cudaDevAttrMaxSharedMemoryPerBlockOptin
#define gpuFuncSetAttribute cudaFuncSetAttribute
#define gpuFuncAttributeMaxDynamicSharedMemorySize cudaFuncAttributeMaxDynamicSharedMemorySize
#define gpuStreamBeginCapture cudaStreamBeginCapture
#define gpuStreamEndCapture cudaStreamEndCapture
#define gpuStreamCaptureModeThreadLocal cudaStreamCaptureModeThreadLocal
#define gpuGraphInstantiate cudaGraphInstantiate
#define gpuGraphLaunch cudaGraphLaunch
#define gpuGraphDestroy cudaGraphDestroy
#define gpuGraphExecDestroy cudaGraphExecDestroy

using gpublasHandle_t = cublasHandle_t;
using gpublasStatus_t = cublasStatus_t;
using gpublasOperation_t = cublasOperation_t;
using gpublasComputeType_t = cublasComputeType_t;
using gpublasGemmAlgo_t = cublasGemmAlgo_t;
using gpuDataType = cudaDataType;
using gpuDoubleComplex = cuDoubleComplex;
using gpuFloatComplex = cuComplex;
using gpuBf16 = __nv_bfloat16;
using gpuFp16 = __half;
#define GPUBLAS_STATUS_SUCCESS CUBLAS_STATUS_SUCCESS
#define GPUBLAS_STATUS_NOT_SUPPORTED CUBLAS_STATUS_NOT_SUPPORTED
#define GPUBLAS_OP_N CUBLAS_OP_N
#define GPUBLAS_OP_T CUBLAS_OP_T
#define GPUBLAS_OP_C CUBLAS_OP_C
#define GPUBLAS_SIDE_LEFT CUBLAS_SIDE_LEFT
#define GPUBLAS_SIDE_RIGHT CUBLAS_SIDE_RIGHT
#define GPUBLAS_FILL_MODE_UPPER CUBLAS_FILL_MODE_UPPER
#define GPUBLAS_FILL_MODE_LOWER CUBLAS_FILL_MODE_LOWER
#define GPUBLAS_DIAG_NON_UNIT CUBLAS_DIAG_NON_UNIT
#define GPUBLAS_DIAG_UNIT CUBLAS_DIAG_UNIT
#define GPU_R_32F CUDA_R_32F
#define GPU_R_16BF CUDA_R_16BF
#define GPU_R_16F CUDA_R_16F
#define GPU_C_32F CUDA_C_32F
#define GPU_R_64F CUDA_R_64F
#define GPU_C_64F CUDA_C_64F
#define GPUBLAS_COMPUTE_32F CUBLAS_COMPUTE_32F
#define GPUBLAS_COMPUTE_32F_FAST_TF32 CUBLAS_COMPUTE_32F_FAST_TF32
#define GPUBLAS_GEMM_DEFAULT CUBLAS_GEMM_DEFAULT
#define gpublasCreate cublasCreate
#define gpublasDestroy cublasDestroy
#define gpublasSetStream cublasSetStream
#define gpublasGetStream cublasGetStream
#define gpublasDgemm cublasDgemm
#define gpublasDgemmStridedBatched cublasDgemmStridedBatched
#define gpublasSgemmStridedBatched cublasSgemmStridedBatched
#define gpublasZgemmStridedBatched cublasZgemmStridedBatched
#define gpublasCgemmStridedBatched cublasCgemmStridedBatched
#define gpublasDtrsm cublasDtrsm
#define gpublasStrsm cublasStrsm
#define gpublasSsyrk cublasSsyrk
#define gpublasZtrsmBatched cublasZtrsmBatched
#define gpublasCtrsmBatched cublasCtrsmBatched
#define gpublasGemmEx cublasGemmEx
#define gpublasGemmStridedBatchedEx cublasGemmStridedBatchedEx
#define LDFT_GEMM_EMULATION 1  // cublasSetEmulationStrategy & co. (CUDA 13)
#define LDFT_HAS_TF32 1

using gpufftHandle = cufftHandle;
using gpufftComplex = cufftComplex;
using gpufftDoubleComplex = cufftDoubleComplex;
using gpufftDoubleReal = cufftDoubleReal;
#define GPUFFT_SUCCESS CUFFT_SUCCESS
#define GPUFFT_FORWARD CUFFT_FORWARD
#define GPUFFT_INVERSE CUFFT_INVERSE
#define GPUFFT_Z2Z CUFFT_Z2Z
#define GPUFFT_C2C CUFFT_C2C
#define GPUFFT_D2Z CUFFT_D2Z
#define GPUFFT_Z2D CUFFT_Z2D
#define gpufftCreate cufftCreate
#define gpufftDestroy cufftDestroy
#define gpufftSetAutoAllocation cufftSetAutoAllocation
#define gpufftMakePlanMany cufftMakePlanMany
#define gpufftSetWorkArea cufftSetWorkArea
#define gpufftSetStream cufftSetStream
#define gpufftExecZ2Z cufftExecZ2Z
#define gpufftExecC2C cufftExecC2C
#define gpufftExecD2Z cufftExecD2Z
#define gpufftExecZ2D cufftExecZ2D
#endif

#include <cstdint>
#include <string>

namespace ldft {

// Single- over double-precision throughput of the device (0 when unknown). CUDA reports it; HIP does not
// (the attribute is CUDA-only there), so it comes from the architecture name: CDNA parts run FP64 at the
// FP32 vector rate (MI100, MI200) or half of it (MI300), RDNA parts at a sixteenth to a thirty-second.
inline gpuError_t gpu_fp64_ratio(int device, int* ratio) {
#if defined(LDFT_HIP)
  hipDeviceProp_t prop;
  const gpuError_t e = hipGetDeviceProperties(&prop, device);
  if (e != hipSuccess) return e;
  const std::string arch = prop.gcnArchName;
  if (arch.rfind("gfx90a", 0) == 0) *ratio = 1;  // MI210, MI250(X)
  else if (arch.rfind("gfx908", 0) == 0 || arch.rfind("gfx94", 0) == 0 || arch.rfind("gfx95", 0) == 0) *ratio = 2;
  else if (arch.rfind("gfx10", 0) == 0) *ratio = 16;
  else if (arch.rfind("gfx11", 0) == 0 || arch.rfind("gfx12", 0) == 0) *ratio = 32;
  else *ratio = 0;
  return hipSuccess;
#else
  return cudaDeviceGetAttribute(ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device);
#endif
}

// ------------------------------------------------------------------------------------ launch bounds
// LDFT_HIP_BOUNDS(n): the block size a kernel is always launched with, for HIP only. HIP-Clang compiles a
// kernel without bounds for 1024-thread blocks, which caps CDNA at 128 VGPRs per lane: 302 of the 318
// kernels of operators/fused_x.cu spilled on gfx942 (up to 5 KB of scratch per lane, 10 Dec 2026). The
// CUDA build keeps its unbounded kernels (nvcc allows 255 registers at any block size), so its register
// allocation does not change.
#if defined(LDFT_HIP)
#define LDFT_HIP_BOUNDS(n) __launch_bounds__(n)
#else
#define LDFT_HIP_BOUNDS(n)
#endif

// ----------------------------------------------------------------------------------- 32-lane exchanges
#if defined(__CUDACC__) || defined(__HIPCC__)
// v of the lane (lane ^ mask) of the same 32-lane group; mask < 32. Every lane of the group must call it.
template <class T>
__device__ __forceinline__ T shfl_xor32(T v, int mask) {
#if defined(LDFT_HIP)
  return __shfl_xor(v, mask, 32);
#else
  return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}

// Orders the shared-memory accesses of the caller's 32-lane group (__syncwarp): writes before it are visible
// to the group's lanes after it. On AMD the group runs inside one wavefront, so a wavefront barrier with
// workgroup-scope fences does it (as HIP's own __syncwarp). Lanes that have returned do not take part.
__device__ __forceinline__ void sync32() {
#if defined(LDFT_HIP)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#else
  __syncwarp();
#endif
}

// Bit l set when pred holds on lane l of the caller's 32-lane group. Every lane of the group must call it.
__device__ __forceinline__ unsigned ballot32(bool pred) {
#if defined(LDFT_HIP)
  // wave64: the upper 32 bits belong to lanes 32-63; wave32: they are zero and __lane_id() < 32
  return static_cast<unsigned>(__ballot(pred) >> (__lane_id() & 32));
#else
  return __ballot_sync(0xffffffffu, pred);
#endif
}

// ----------------------------------------------------------------------------------- 16-bit conversions
__device__ __forceinline__ gpuBf16 float_to_bf16(float x) {
#if defined(LDFT_HIP)
  return hip_bfloat16(x);
#else
  return __float2bfloat16(x);
#endif
}

__device__ __forceinline__ float bf16_to_float(gpuBf16 x) {
#if defined(LDFT_HIP)
  return static_cast<float>(x);
#else
  return __bfloat162float(x);
#endif
}

__device__ __forceinline__ gpuFp16 float_to_fp16(float x) { return __float2half(x); }

__device__ __forceinline__ float fp16_to_float(gpuFp16 x) { return __half2float(x); }
#endif

}  // namespace ldft
