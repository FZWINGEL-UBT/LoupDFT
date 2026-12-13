#include "core/arena.hpp"

#include "core/gpu_api.hpp"

#include <cstdlib>

namespace ldft {

Arena::Arena(std::size_t bytes) { reserve(bytes); }

void Arena::reserve(std::size_t bytes) {
  cap_ = bytes;
  LDFT_REQUIRE(bytes > 0, "arena of zero bytes");
  const char* chk = std::getenv("LOUPDFT_ARENA_CHECK");
  checked_ = chk && chk[0] && chk[0] != '0';
  std::size_t free_b = 0, total_b = 0;
  LDFT_CUDA(gpuMemGetInfo(&free_b, &total_b));
  // Under WSL 2 an allocation beyond the free memory succeeds and pages the card out to
  // system memory; refuse it here the way a native driver would.
  LDFT_REQUIRE(bytes <= free_b,
               "arena of " << (bytes >> 20) << " MiB exceeds the free device memory (" << (free_b >> 20) << " MiB)");
  if (checked_) return;  // allocations of their own
  void* p = nullptr;
  LDFT_CUDA(gpuMalloc(&p, bytes));
  base_ = static_cast<char*>(p);
}

// After synchronization. A device retained for its handles must never hold
// the fit's workspace. Checked allocations keep their normal teardown path.
bool Arena::discard() noexcept {
  if (checked_) return false;
  const auto status = gpuFree(base_);
  base_ = nullptr;
  cap_ = top_ = high_ = 0;
  invalidate_tail();
  return status == gpuSuccess;
}

Arena::~Arena() {
  for (auto& a : own_) gpuFree(a.second);
  if (empty_) gpuFree(empty_);
  if (base_) gpuFree(base_);
}

Arena::Tail Arena::borrow_tail(std::size_t bytes, Priority priority, Mark floor) {
  const bool primary = priority == Priority::Primary;
  const auto end = !primary && primary_.start < cap_ ? primary_.start : cap_;
  if (checked_ || !bytes || bytes > end) return {};
  const std::size_t start = (end - bytes) & ~std::size_t(255);
  if (start < top_ || start < floor) return {};
  if (primary && start < primary_.start) secondary_.invalidate();
  auto& region = primary ? primary_ : secondary_;
  region.start = start;
  return {base_ + start, ++region.generation, priority};
}

void* Arena::alloc_bytes(std::size_t bytes, std::size_t align) {
  LDFT_REQUIRE(align >= 256 && (align & (align - 1)) == 0, "arena alignment must be a power of two >= 256");
  std::size_t start = (top_ + align - 1) & ~(align - 1);
  LDFT_REQUIRE(start + bytes <= cap_, "device arena exhausted: need " << ((start + bytes) >> 20) << " MiB of "
                                                                      << (cap_ >> 20) << " MiB (a request of "
                                                                      << bytes << " bytes)");
  top_ = start + bytes;
  if (top_ > secondary_.start) secondary_.invalidate();
  if (top_ > primary_.start) primary_.invalidate();
  if (top_ > high_) high_ = top_;
  if (!checked_) return base_ + start;
  // gpuMalloc aligns to 256 bytes; a larger alignment is not asked for in the engine
  LDFT_REQUIRE(align == 256, "checked arena: alignment " << align << " not supported");
  // (an empty buffer gets a shared stand-in: it is never read, and a list entry of its own could sit at
  // the offset of a later mark)
  if (bytes == 0) {
    if (!empty_) LDFT_CUDA(gpuMalloc(&empty_, 256));
    return empty_;
  }
  void* p = nullptr;
  LDFT_CUDA(gpuMalloc(&p, bytes));
  own_.emplace_back(start, p);
  return p;
}

void Arena::release(Mark m) {
  LDFT_REQUIRE(m <= top_, "arena marks released out of order");
  top_ = m;
  while (!own_.empty() && own_.back().first >= m) {
    // (gpuFree waits for the device: queued kernels that still read the buffer finish first)
    LDFT_CUDA(gpuFree(own_.back().second));
    own_.pop_back();
  }
}

void Arena::zero(void* p, std::size_t bytes) {
  if (bytes) LDFT_CUDA(gpuMemsetAsync(p, 0, bytes, stream_));
}

}  // namespace ldft
