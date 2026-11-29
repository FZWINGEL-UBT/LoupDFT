// Layer 0 (core): one GPU context: the arena, the stream and the library handles.
#pragma once
#include <cstddef>

#include <chrono>
#include <mutex>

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
  // mode: 0 native FP64, 1 where cuBLAS expects a gain ("performant"), 2 wherever possible ("eager"),
  // 3 per product: emulated from a number of multiplications on at which it wins on this device
  // (calibrate_gemm_emulation; the wrappers of numerics/blas bracket each product by begin_gemm and
  // end_gemm, so that nothing else runs in the emulated mode).
  // mantissa_bits: 0 lets cuBLAS choose per call (dynamic), otherwise a fixed number of mantissa bits.
  // On a card whose double-precision rate is a thirty-fifth of its single-precision rate (RTX 4000 Ada)
  // an emulated product costs about 5 ms and then runs five times as fast as a native one: slower for 64
  // atoms, 59 -> 37 s of SCF for 216 (28 Nov 2026).
  void set_gemm_emulation(int mode, int mantissa_bits);
  // Mode 3: times native and emulated products of two sizes (0.1 s, once per process and mantissa) and
  // sets the crossover: the real multiplications of one product (m n k, four times that for complex
  // factors) from which it is emulated; 1e300 where emulation does not win. Returns it.
  double calibrate_gemm_emulation();
  double gemm_emulation_work() const { return emu_min_work_; }
  void set_gemm_emulation_work(double work) { emu_min_work_ = work; }
  // Around a double-precision product of `work` real multiplications (mode 3; nothing otherwise).
  bool begin_gemm(double work) const;
  void end_gemm() const;

  // Compute capability, e.g. 120 for sm_120.
  int compute_capability() const { return cc_; }
  // Single- over double-precision throughput (2 on an A100 or H100, 64 on Ada and Blackwell desktop parts).
  int fp64_ratio() const { return fp64_ratio_; }
  // Make this the calling thread's current device (for work queued from another host thread).
  void make_current() const;
  // Wait for everything queued on the stream.
  void sync() const;

  // Host <-> device copies on the stream (synchronous). Up to kBounceBytes they pass through a page-locked
  // buffer of the device: a copy from pageable memory goes through the driver's staging buffer, which
  // systems running side by side in one process share, and takes longer for the small transfers of the
  // SCF's reductions.
  static constexpr std::size_t kBounceBytes = std::size_t(1) << 20;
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
  char* bounce_ = nullptr;          // page-locked, kBounceBytes
  mutable std::mutex bounce_lock_;  // host threads of one system (the PAW host share) may copy at once
  int cc_ = 0;
  int fp64_ratio_ = 0;
  int id_ = 0;
  int emu_mode_ = 0;
  int emu_bits_ = 0;
  double emu_min_work_ = 1e300;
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
