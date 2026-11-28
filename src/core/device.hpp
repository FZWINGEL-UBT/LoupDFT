// Layer 0 (core): one GPU context: the arena, the stream and the library handles.
#pragma once
#include <cstddef>

#include <chrono>

#include "core/arena.hpp"
#include "core/profiler.hpp"
#include "core/types.hpp"

// Opaque CUDA library types, so that host-only translation units can hold a Device.
struct CUstream_st;
struct cublasContext;
struct cusolverDnContext;

namespace ldft {

class Device {
 public:
  static constexpr int kReduceBlocks = 1024;  // blocks of a device reduction (fixed: deterministic sums)
  static constexpr int kReduceMaxK = 16;      // components a reduction can return

  explicit Device(std::size_t arena_bytes);
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  Arena& arena() { return arena_; }
  CUstream_st* stream() const { return stream_; }
  cublasContext* blas() const { return blas_; }
  cusolverDnContext* solver() const { return solver_; }
  double* reduce_buf() const { return reduce_buf_; }

  Profiler& profiler() const { return prof_; }

  // Fixed-point emulation of double-precision GEMMs on the tensor cores (cuBLAS, CUDA 13).
  // mode: 0 native FP64, 1 where cuBLAS expects a gain ("performant"), 2 wherever possible ("eager").
  // mantissa_bits: 0 lets cuBLAS choose per call (dynamic), otherwise a fixed number of mantissa bits.
  void set_gemm_emulation(int mode, int mantissa_bits);

  // Compute capability, e.g. 120 for sm_120.
  int compute_capability() const { return cc_; }
  // Wait for everything queued on the stream.
  void sync() const;

  // Host <-> device copies on the stream (synchronous).
  void upload(void* dst, const void* src, std::size_t bytes) const;
  void download(void* dst, const void* src, std::size_t bytes) const;
  void copy(void* dst, const void* src, std::size_t bytes) const;
  void zero(void* dst, std::size_t bytes) const;

 private:
  Arena arena_;
  CUstream_st* stream_ = nullptr;
  cublasContext* blas_ = nullptr;
  cusolverDnContext* solver_ = nullptr;
  double* reduce_buf_ = nullptr;
  int cc_ = 0;
  mutable Profiler prof_;
};

// Adds the wall time of its scope to the device's profiler under `name` (only when profiling is on).
class ScopedTimer {
 public:
  ScopedTimer(const Device& dev, const char* name) : dev_(dev), name_(name), on_(dev.profiler().enabled) {
    if (on_) {
      dev_.sync();
      t0_ = std::chrono::steady_clock::now();
    }
  }
  ~ScopedTimer() {
    if (on_) {
      dev_.sync();
      dev_.profiler().add(name_, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());
    }
  }
  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;

 private:
  const Device& dev_;
  const char* name_;
  bool on_;
  std::chrono::steady_clock::time_point t0_;
};

}  // namespace ldft
