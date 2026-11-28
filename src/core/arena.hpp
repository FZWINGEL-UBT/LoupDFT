// Layer 0 (core): the static device-memory arena.
//
// One cudaMalloc at construction; every device buffer of the engine is carved from it.
// Persistent buffers are allocated once at set-up. Scratch follows stack discipline:
// take a Mark, allocate, release the Mark (ArenaScope does it on scope exit).
#pragma once
#include <cstddef>

#include "core/error.hpp"
#include "core/types.hpp"

namespace ldft {

class Arena {
 public:
  using Mark = std::size_t;

  explicit Arena(std::size_t bytes);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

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

  Mark mark() const { return top_; }
  void release(Mark m);

  std::size_t capacity() const { return cap_; }
  std::size_t used() const { return top_; }
  std::size_t high_water() const { return high_; }

 private:
  void zero(void* p, std::size_t bytes);
  char* base_ = nullptr;
  std::size_t cap_ = 0, top_ = 0, high_ = 0;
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
