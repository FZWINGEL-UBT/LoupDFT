// Layer 0 (core): the static device-memory arena.
//
// One cudaMalloc at construction; every device buffer of the engine is carved from it.
// Persistent buffers are allocated once at set-up. Scratch follows stack discipline:
// take a Mark, allocate, release the Mark (ArenaScope does it on scope exit).
//
// Checked mode (environment LOUPDFT_ARENA_CHECK=1, for compute-sanitizer runs, tools/sanitize.sh): every
// allocation is a cudaMalloc of its own, freed when its mark is released, so memcheck sees a read or write
// past the end of a buffer and initcheck a read of scratch that this use did not write (in the one block a
// scratch region holds whatever its previous user left). The offsets and the accounting are unchanged.
#pragma once
#include <cstddef>
#include <utility>
#include <vector>

#include "core/error.hpp"
#include "core/types.hpp"

#include "core/gpu_handles.hpp"

namespace ldft {

class Arena {
 public:
  using Mark = std::size_t;

  explicit Arena(std::size_t bytes);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // The stream that alloc_zero's zeroing is queued on (the owning Device's). Before this call, and with
  // null, the legacy default stream, which waits for every other blocking stream of the process: systems
  // running side by side in one process would wait for each other at every alloc_zero.
  void set_stream(GpuStream s) { stream_ = s; }

  // Raw allocation, aligned to `align` bytes (a power of two, at least 256).
  void* alloc_bytes(std::size_t bytes, std::size_t align = 256);

  template <class T>
  T* alloc(i64 count, std::size_t align = 256) {
    LDFT_REQUIRE(count >= 0, "negative allocation count");
    return static_cast<T*>(alloc_bytes(static_cast<std::size_t>(count) * sizeof(T), align));
  }
  // Allocate and set to zero.
  template <class T>
  T* alloc_zero(i64 count, std::size_t align = 256) {
    T* p = alloc<T>(count, align);
    zero(p, static_cast<std::size_t>(count) * sizeof(T));
    return p;
  }

  // Disposable caches grow down from the end, secondary below primary.
  // Scratch always wins. Take all scratch before checking a loan and
  // consume it on the owning stream before making another allocation.
  enum class Priority { Primary, Secondary };
  struct Tail {
    void* data = nullptr;
    std::size_t generation = 0;
    Priority priority = Priority::Primary;
  };
  // A floor leaves room for known upcoming scratch. It reserves no bytes.
  Tail borrow_tail(std::size_t bytes, Priority priority = Priority::Primary, Mark floor = 0);
  bool valid(Tail t) const {
    return t.data && t.generation == (t.priority == Priority::Primary ? primary_ : secondary_).generation;
  }

  Mark mark() const { return top_; }
  void release(Mark m);

  std::size_t capacity() const { return cap_; }
  std::size_t used() const { return top_; }
  std::size_t high_water() const { return high_; }
  void reset_high_water() { high_ = top_; }
  void restore_high_water(std::size_t h) {
    if (h > high_) high_ = h;
  }
  bool checked() const { return checked_; }
  // Back to mark m with the high-water mark there as well (a pooled device handed to its next user).
  void reset_to(Mark m) {
    release(m);
    high_ = m;
    invalidate_tail();
  }

 private:
  friend class Device;
  void reserve(std::size_t bytes);
  bool discard() noexcept;
  void zero(void* p, std::size_t bytes);
  GpuStream stream_ = nullptr;
  char* base_ = nullptr;
  std::size_t cap_ = 0, top_ = 0, high_ = 0;
  struct Region {
    std::size_t start = ~std::size_t(0), generation = 0;
    void invalidate() {
      start = ~std::size_t(0);
      ++generation;
    }
  } primary_, secondary_;
  void invalidate_tail() {
    primary_.invalidate();
    secondary_.invalidate();
  }
  bool checked_ = false;
  std::vector<std::pair<std::size_t, void*>> own_;  // checked mode: (offset, allocation), in offset order
  void* empty_ = nullptr;                             // checked mode: the stand-in for empty buffers
};

class ArenaScope {
 public:
  explicit ArenaScope(Arena& a) : a_(a), m_(a.mark()) {}
  ~ArenaScope() { a_.release(m_); }
  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;

 private:
  Arena& a_;
  Arena::Mark m_;
};

}  // namespace ldft
