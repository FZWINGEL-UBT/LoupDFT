// Layer 0 (core): one GPU context: the arena, the stream and the library handles.
#pragma once
#include <cstddef>

#include "core/arena.hpp"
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
};

}  // namespace ldft
