// Layer 3 (operators): temporary arena for the stages after an SCF (correlation energy, NMR / gradient response).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <memory>

#include "core/arena.hpp"
#include "core/device.hpp"
#include "core/gpu_api.hpp"
#include "operators/gto_df.hpp"

namespace ldft::gto {

// Decoupled post-SCF temporary Arena guard: when fit_j's permanent arena was sized tightly for SCF only
// (and fit_x was released before post-SCF correlation), allocates a temporary post-SCF Arena out of the
// reclaimed GPU memory so PGG + single-pass ri_tiled + bmax=16 Dyson never inflate SCF peak VRAM!
struct PostScfArenaGuard {
  const GtoDf& df;
  Device& dev;
  std::unique_ptr<Arena> corr_arena;
  std::unique_ptr<Device::ScopedArenaOverride> ov;
  std::size_t base_used = 0;

  PostScfArenaGuard(const GtoDf& d, std::size_t want_bytes) : df(d), dev(const_cast<GtoDf&>(d).device()) {
    base_used = dev.base_arena().used();
    const std::size_t base_free = dev.base_arena().capacity() - base_used;
    const char* env = std::getenv("LOUPDFT_V7_DECOUPLE_CORR_ARENA");
    if (env && env[0] == '0') return;
    if (base_free >= want_bytes) return;
    std::size_t free_gpu = 0, total_gpu = 0;
    if (gpuMemGetInfo(&free_gpu, &total_gpu) != gpuSuccess) return;
    const std::size_t headroom = std::max<std::size_t>(512ULL << 20, total_gpu / 20);
    if (free_gpu <= headroom) return;
    const std::size_t avail = free_gpu - headroom;
    if (avail <= base_free + (256ULL << 20)) return;
    std::size_t alloc_b = std::min(want_bytes, avail);
    dev.sync();
    df.release_b32_cache();
    // Resilient allocation against shared-GPU memory races between gpuMemGetInfo and gpuMalloc.
    while (alloc_b > base_free + (256ULL << 20)) {
      try {
        corr_arena = std::make_unique<Arena>(alloc_b);
        ov = std::make_unique<Device::ScopedArenaOverride>(dev, *corr_arena);
        break;
      } catch (...) {
        corr_arena.reset();
        alloc_b = (alloc_b * 7) / 8;
      }
    }
  }
  ~PostScfArenaGuard() {
    if (ov) {
      dev.sync();
      df.release_b32_cache();
      ov.reset();
      corr_arena.reset();
    }
  }
  std::size_t total_hw() const {
    return ov ? (base_used + dev.arena().high_water()) : dev.arena().high_water();
  }
};

}  // namespace ldft::gto
