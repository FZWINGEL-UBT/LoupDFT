// Layer 5 (api): test hooks of gate G0 (core and numerics).
#include "api/guard.hpp"
#include "core/parallel_for.cuh"
#include "loupdft.h"
#include "numerics/fft3d.hpp"

using namespace ldft;

extern "C" {

int ldft_test_fft3d(int n1, int n2, int n3, int batch, int direction, int single, const void* in, void* out) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    Fft3d fft(dev, n1, n2, n3, batch);
    const i64 count = fft.size() * batch;
    const std::size_t bytes = static_cast<std::size_t>(count) * (single ? sizeof(c32) : sizeof(c64));
    void* d = dev.arena().alloc_bytes(bytes);
    dev.upload(d, in, bytes);
    if (single) {
      if (direction > 0) fft.inverse(static_cast<c32*>(d), batch);
      else fft.forward(static_cast<c32*>(d), batch);
    } else {
      if (direction > 0) fft.inverse(static_cast<c64*>(d), batch);
      else fft.forward(static_cast<c64*>(d), batch);
    }
    dev.download(out, d, bytes);
  });
}

int ldft_test_reduce_dot(int64_t n, const double* x, const double* y, double* result) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    double* dx = dev.arena().alloc<double>(n);
    double* dy = dev.arena().alloc<double>(n);
    dev.upload(dx, x, n * sizeof(double));
    dev.upload(dy, y, n * sizeof(double));
    // also exercise parallel_for: scale x by 2, then halve the sum
    parallel_for(dev, n, [=] __device__(i64 i) { dx[i] *= 2.0; });
    auto s = reduce_sum<1>(dev, n, [=] __device__(i64 i, double* acc) { acc[0] += dx[i] * dy[i]; });
    *result = 0.5 * s[0];
  });
}

}  // extern "C"
