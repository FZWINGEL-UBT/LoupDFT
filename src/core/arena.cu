#include "core/arena.hpp"

#include <cuda_runtime.h>

namespace ldft {

Arena::Arena(std::size_t bytes) : cap_(bytes) {
  LDFT_REQUIRE(bytes > 0, "arena of zero bytes");
  std::size_t free_b = 0, total_b = 0;
  LDFT_CUDA(cudaMemGetInfo(&free_b, &total_b));
  // Under WSL 2 an allocation beyond the free memory succeeds and pages the card out to
  // system memory; refuse it here the way a native driver would.
  LDFT_REQUIRE(bytes <= free_b,
               "arena of " << (bytes >> 20) << " MiB exceeds the free device memory (" << (free_b >> 20) << " MiB)");
  void* p = nullptr;
  LDFT_CUDA(cudaMalloc(&p, bytes));
  base_ = static_cast<char*>(p);
}

Arena::~Arena() {
  if (base_) cudaFree(base_);
}

void* Arena::alloc_bytes(std::size_t bytes, std::size_t align) {
  LDFT_REQUIRE(align >= 256 && (align & (align - 1)) == 0, "arena alignment must be a power of two >= 256");
  std::size_t start = (top_ + align - 1) & ~(align - 1);
  LDFT_REQUIRE(start + bytes <= cap_, "device arena exhausted: need " << ((start + bytes) >> 20) << " MiB of "
                                                                      << (cap_ >> 20) << " MiB");
  top_ = start + bytes;
  if (top_ > high_) high_ = top_;
  return base_ + start;
}

void Arena::release(Mark m) {
  LDFT_REQUIRE(m <= top_, "arena marks released out of order");
  top_ = m;
}

void Arena::zero(void* p, std::size_t bytes) {
  if (bytes) LDFT_CUDA(cudaMemsetAsync(p, 0, bytes, stream_));
}

}  // namespace ldft
