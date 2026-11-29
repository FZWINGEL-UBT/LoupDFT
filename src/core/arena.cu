#include "core/arena.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace ldft {

Arena::Arena(std::size_t bytes) : cap_(bytes) {
  LDFT_REQUIRE(bytes > 0, "arena of zero bytes");
  const char* chk = std::getenv("LOUPDFT_ARENA_CHECK");
  checked_ = chk && chk[0] && chk[0] != '0';
  std::size_t free_b = 0, total_b = 0;
  LDFT_CUDA(cudaMemGetInfo(&free_b, &total_b));
  // Under WSL 2 an allocation beyond the free memory succeeds and pages the card out to
  // system memory; refuse it here the way a native driver would.
  LDFT_REQUIRE(bytes <= free_b,
               "arena of " << (bytes >> 20) << " MiB exceeds the free device memory (" << (free_b >> 20) << " MiB)");
  if (checked_) return;  // allocations of their own
  void* p = nullptr;
  LDFT_CUDA(cudaMalloc(&p, bytes));
  base_ = static_cast<char*>(p);
}

Arena::~Arena() {
  for (auto& a : own_) cudaFree(a.second);
  if (empty_) cudaFree(empty_);
  if (base_) cudaFree(base_);
}

void* Arena::alloc_bytes(std::size_t bytes, std::size_t align) {
  LDFT_REQUIRE(align >= 256 && (align & (align - 1)) == 0, "arena alignment must be a power of two >= 256");
  std::size_t start = (top_ + align - 1) & ~(align - 1);
  LDFT_REQUIRE(start + bytes <= cap_, "device arena exhausted: need " << ((start + bytes) >> 20) << " MiB of "
                                                                      << (cap_ >> 20) << " MiB (a request of "
                                                                      << bytes << " bytes)");
  top_ = start + bytes;
  if (top_ > high_) high_ = top_;
  if (!checked_) return base_ + start;
  // cudaMalloc aligns to 256 bytes; a larger alignment is not asked for in the engine
  LDFT_REQUIRE(align == 256, "checked arena: alignment " << align << " not supported");
  // (an empty buffer gets a shared stand-in: it is never read, and a list entry of its own could sit at
  // the offset of a later mark)
  if (bytes == 0) {
    if (!empty_) LDFT_CUDA(cudaMalloc(&empty_, 256));
    return empty_;
  }
  void* p = nullptr;
  LDFT_CUDA(cudaMalloc(&p, bytes));
  own_.emplace_back(start, p);
  return p;
}

void Arena::release(Mark m) {
  LDFT_REQUIRE(m <= top_, "arena marks released out of order");
  top_ = m;
  while (!own_.empty() && own_.back().first >= m) {
    // (cudaFree waits for the device: queued kernels that still read the buffer finish first)
    LDFT_CUDA(cudaFree(own_.back().second));
    own_.pop_back();
  }
}

void Arena::zero(void* p, std::size_t bytes) {
  if (bytes) LDFT_CUDA(cudaMemsetAsync(p, 0, bytes, stream_));
}

}  // namespace ldft
