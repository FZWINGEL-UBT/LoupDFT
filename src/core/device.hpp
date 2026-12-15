// Layer 0 (core): one GPU context: the arena, the stream and the library handles.
#pragma once
#include <cstddef>

#include <array>
#include <chrono>
#include <mutex>
#include <utility>
#include <vector>

#include "core/arena.hpp"
#include "core/profiler.hpp"
#include "core/types.hpp"

#include "core/gpu_handles.hpp"  // opaque handle types, so that host-only translation units can hold a Device

namespace ldft {

class Comm;

class Device {
 public:
  static constexpr int kReduceBlocks = 1024;  // blocks of a device reduction (fixed: deterministic sums)
  static constexpr int kReduceMaxK = 16;      // components a reduction can return

  explicit Device(std::size_t arena_bytes);
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  // A process-wide pool of devices, for the many small systems of a training set: a released device keeps
  // its stream, library handles, arena, page-locked buffer and cuFFT plans (below), and the next acquire of a
  // similar size on the same GPU takes it instead of creating them (cudaMalloc, cudaFree and cudaMallocHost
  // wait for the whole GPU, other systems' streams included; the handles take milliseconds, a plan 0.3 ms).
  // acquire: a pooled device whose arena holds arena_bytes and is at most twice as large (or 64 MiB larger),
  // emptied, its GEMM emulation off and its profile empty, or a new one. release: into the pool if its arena
  // and its plans' own work areas are at most a sixteenth of the GPU's memory and the pool then holds at
  // most eight devices and an eighth of the memory; destroyed otherwise. LOUPDFT_DEVICE_POOL=0 in the
  // environment turns the pool off. Small cells on leto (RTX 4000 Ada): building a system 11.9 -> 3.1 ms
  // (Si2, 4x4x4 k), 14.9 -> 6.3 ms (water, 12 Bohr box), freeing it 1.2 -> 0.02 ms; labels of 24 small cells
  // from four host threads 13.9 -> 16.4 cells/s (29 Nov 2026, with the bucket-sorted spheres of gsphere).
  static bool pool_enabled();
  // Transient fits share the same bounded pool, but always return their
  // entire arena to the driver. Only reuse their handles on that GPU.
  static Device* acquire(std::size_t arena_bytes, bool transient = false);
  static void release(Device* d, bool transient = false);
  // Destroys every pooled device (frees their memory); returns how many there were.
  static int drain_pool();
  static int pooled();
  struct Release {
    void operator()(Device* d) const { release(d); }
  };
  struct ReleaseTransient {
    void operator()(Device* d) const { release(d, true); }
  };

  // cuFFT plans that freed transforms left on this device, for the next transform of the same shape (Fft3d;
  // the device's pool keeps them with it): the handle, bound to this device's stream, the size of the work
  // area it needs and the work area of its own it holds, if any. take: the most recently kept plan of that
  // shape, removed from the cache; false if there is none. keep: into the cache; the oldest plans are
  // destroyed beyond kFftPlans, and own work areas freed beyond kFftOwnBytes.
  struct FftPlan {
    GpuFftHandle handle{};
    std::size_t work = 0;
    void* own_area = nullptr;
  };
  using FftPlanKey = std::array<long long, 8>;
  static constexpr std::size_t kFftPlans = 64;
  static constexpr std::size_t kFftOwnBytes = std::size_t(256) << 20;
  bool take_fft_plan(const FftPlanKey& key, FftPlan& plan);
  void keep_fft_plan(const FftPlanKey& key, FftPlan plan) noexcept;
  int cached_fft_plans() const;

  Arena& arena() { return arena_override_ ? *arena_override_ : arena_; }
  Arena& base_arena() { return arena_; }

  // Temporarily redirect dev.arena() scratch allocations to an external Arena (e.g., a post-SCF correlation arena
  // allocated after fit_x is freed while read-only persistent tensors stay in base_arena()).
  class ScopedArenaOverride {
   public:
    ScopedArenaOverride(Device& dev, Arena& tmp) : dev_(dev), prev_(dev.arena_override_) {
      tmp.set_stream(dev.stream());
      dev_.arena_override_ = &tmp;
    }
    ~ScopedArenaOverride() {
      dev_.sync();
      dev_.arena_override_ = prev_;
    }
    ScopedArenaOverride(const ScopedArenaOverride&) = delete;
    ScopedArenaOverride& operator=(const ScopedArenaOverride&) = delete;

   private:
    Device& dev_;
    Arena* prev_;
  };
  GpuStream stream() const { return stream_; }
  GpuBlasHandle blas() const { return blas_; }
  // cuSOLVER handle (CUDA) or rocBLAS handle for rocSOLVER (HIP); used by numerics/dense_solver_*.cu only
  GpuSolverHandle solver() const { return solver_; }
  double* reduce_buf() const { return reduce_buf_; }

  Profiler& profiler() const { return prof_; }

  // Only for the dynamic extent of a loose cold-start solve. Never
  // change the math mode of a recycled handle or a captured graph.
  class Predictor {
   public:
    explicit Predictor(Device& dev) : dev_(dev), previous_(dev.predictor_) { dev_.predictor_ = true; }
    ~Predictor() { dev_.predictor_ = previous_; }
    Predictor(const Predictor&) = delete;
    Predictor& operator=(const Predictor&) = delete;
   private:
    Device& dev_;
    bool previous_;
  };
  bool predictor() const { return predictor_; }

  // Fixed-point emulation of double-precision GEMMs on the tensor cores (cuBLAS, CUDA 13).
  // ROCm has none: there every mode runs native FP64 (begin_gemm never switches, the calibration returns 1e300).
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
  int gemm_emulation_mode() const { return emu_mode_; }
 private:
  Comm* row_split_ = nullptr;
  long long row_split_rows_ = 0;
  double row_split_min_ = 0.0;
  bool row_split_paused_ = false;
  bool predictor_ = false;

 public:
  int gemm_emulation_bits() const { return emu_bits_; }
  // Around a double-precision product of `work` real multiplications (mode 3; nothing otherwise).
  bool begin_gemm(double work) const;
  void end_gemm() const;

  // Compute capability, e.g. 120 for sm_120 (HIP: major * 10 + minor of the gfx target, e.g. 94 for gfx942).
  int compute_capability() const { return cc_; }
  // The GPU's ordinal (the device that was current when this Device was made).
  int id() const { return id_; }
  // Several GPUs holding the same wavefunctions (PLAN.md section 15, stage B): wave_gemm's products
  // A^H B over the `rows` plane-wave coefficients take this rank's share of the rows and sum the result
  // over the group. Every rank must then make the same such calls; pause_row_split while ranks run
  // different work (a band-split product). Null: off.
  // (min_work: products with fewer m n k batch multiply-adds stay whole on every rank)
  void set_row_split(Comm* c, long long rows, double min_work) {
    row_split_ = c;
    row_split_rows_ = rows;
    row_split_min_ = min_work;
  }
  double row_split_min() const { return row_split_min_; }
  Comm* row_split() const { return row_split_paused_ ? nullptr : row_split_; }
  long long row_split_rows() const { return row_split_rows_; }
  bool pause_row_split(bool p) {
    const bool was = row_split_paused_;
    row_split_paused_ = p;
    return was;
  }
  // Single- over double-precision throughput (2 on an A100 or H100, 64 on Ada and Blackwell desktop parts).
  int fp64_ratio() const { return fp64_ratio_; }
  // Make this the calling thread's current device (for work queued from another host thread).
  void make_current() const;
  // Wait for everything queued on the stream (nothing while the stream is being captured into a graph:
  // the work recorded so far has not run, and the stream keeps it in order).
  void sync() const;
  void set_capturing(bool on) const { capturing_ = on; }
  bool capturing() const { return capturing_; }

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
  void recycle();  // the state of a new device (pool reuse)
  static void destroy_fft_plan(FftPlan& p) noexcept;
  Arena arena_;
  Arena* arena_override_ = nullptr;
  mutable std::mutex fft_lock_;
  std::vector<std::pair<FftPlanKey, FftPlan>> fft_plans_;  // oldest first
  std::size_t fft_own_bytes_ = 0;                          // their own work areas
  std::size_t pooled_bytes_ = 0;                           // what the pool counted for this device
  Arena::Mark base_mark_ = 0;  // the arena after the device's own buffers
  GpuStream stream_ = nullptr;
  GpuBlasHandle blas_ = nullptr;
  GpuSolverHandle solver_ = nullptr;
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
  mutable bool capturing_ = false;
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
