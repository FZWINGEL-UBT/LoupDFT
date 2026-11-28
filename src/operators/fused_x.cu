#include "operators/fused_x.hpp"

#include "core/error.hpp"
#include <cstdlib>
#include <optional>
#include "operators/fused_x_generated.cuh"
#include "operators/fused_x_108.cuh"
#include "operators/block_fft108.cuh"
#include "operators/plane_fft108.cuh"

namespace ldft {

bool try_plane_fft108(const Device& dev, c32* box, int nbox, int mx, bool inverse) {
  const char* mode = std::getenv("LDFT_FFT108_COOP");
  if (!mode || std::atoi(mode) < 3)
    return false;
  LDFT_REQUIRE(nbox > 0 && mx >= 0 && mx < 54, "pruned transform: bad arguments");
  // More than the default block limit: some supported architectures need the library fallback.
  constexpr int bytes = 108 * 109 * sizeof(c32);
  // Function attributes belong to a CUDA context. The stream ID stays unique even
  // after a host destroys a context and creates another on the same device.
  unsigned long long stream_id;
  LDFT_CUDA(cudaStreamGetId(dev.stream(), &stream_id));
  static thread_local std::optional<unsigned long long> configured;
  static thread_local bool available = false;
  if (configured != stream_id) {
    int device, shmax;
    LDFT_CUDA(cudaGetDevice(&device));
    LDFT_CUDA(cudaDeviceGetAttribute(&shmax, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    available = shmax >= bytes;
    if (available) {
      LDFT_CUDA(
          cudaFuncSetAttribute(fusedx::plane108<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      LDFT_CUDA(cudaFuncSetAttribute(fusedx::plane108<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     bytes));
    }
    configured = stream_id;
  }
  if (!available)
    return false;
  const int count = (2 * mx + 1) * nbox, positives = (mx + 1) * nbox, gap = (108 - 2 * mx - 1) * nbox;
  if (inverse)
    fusedx::plane108<true><<<count, 448, bytes, dev.stream()>>>(box, positives, gap);
  else
    fusedx::plane108<false><<<count, 448, bytes, dev.stream()>>>(box, positives, gap);
  LDFT_CUDA(cudaGetLastError());
  return true;
}

bool fused_x_supported(int nx) {
  for (int n : fusedx::kLengths)
    if (n == nx) return true;
  return false;
}

template <class R>
void fused_x_local(const Device& dev, int nx, Cplx<R>* box, int nbox, i64 yz, int mx, const Cplx<R>* field, i64 n,
                   i64 first, i64 per_field, bool paired) {
  LDFT_REQUIRE(nbox > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && per_field > 0, "fused x transform: bad arguments");
  const char* mode = std::getenv("LDFT_FFT108_COOP");
  if (nx == 108 && mode && std::atoi(mode) != 0) {
    if (sizeof(R) == 8 && std::atoi(mode) >= 2) {
      fusedx::block108<16><<<(static_cast<i64>(nbox) * yz + 15) / 16, 288, 0, dev.stream()>>>(
          box, nbox, yz, mx, field, n, first, per_field, paired);
      LDFT_CUDA(cudaGetLastError());
    } else {
      fusedx::launch108(dev, box, nbox, yz, mx, field, n, first, per_field, paired);
    }
    return;
  }
  fusedx::launch(dev, nx, box, nbox, yz, mx, field, n, first, per_field, paired);
}

template <class R>
void fused_x_pair(const Device& dev, int nx, Cplx<R>* box, int nb, i64 yz, int mx, const Cplx<R>* field, i64 n,
                  i64 first, i64 per_field) {
  LDFT_REQUIRE(nb > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && per_field > 0, "fused x transform: bad arguments");
  fusedx::launch_pair(dev, nx, box, nb, yz, mx, field, n, first, per_field);
}

template void fused_x_local<float>(const Device&, int, c32*, int, i64, int, const c32*, i64, i64, i64, bool);
template void fused_x_local<double>(const Device&, int, c64*, int, i64, int, const c64*, i64, i64, i64, bool);
template void fused_x_pair<float>(const Device&, int, c32*, int, i64, int, const c32*, i64, i64, i64);
template void fused_x_pair<double>(const Device&, int, c64*, int, i64, int, const c64*, i64, i64, i64);

}  // namespace ldft
