#include "operators/fused_x.hpp"

#include "core/error.hpp"
#include "core/gpu_api.hpp"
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
  // AMD: 64 KiB of LDS per block on MI200 / MI300, so the library fallback there (160 KiB on gfx950).
  unsigned long long stream_id;
  LDFT_CUDA(gpuStreamGetId(dev.stream(), &stream_id));
  static thread_local std::optional<unsigned long long> configured;
  static thread_local bool available = false;
  if (configured != stream_id) {
    int device, shmax;
    LDFT_CUDA(gpuGetDevice(&device));
    LDFT_CUDA(gpuDeviceGetAttribute(&shmax, gpuDevAttrMaxSharedMemoryPerBlockOptin, device));
    available = shmax >= bytes;
    if (available) {
      LDFT_CUDA(
          gpuFuncSetAttribute(reinterpret_cast<const void*>(&fusedx::plane108<true>), gpuFuncAttributeMaxDynamicSharedMemorySize, bytes));
      LDFT_CUDA(gpuFuncSetAttribute(reinterpret_cast<const void*>(&fusedx::plane108<false>), gpuFuncAttributeMaxDynamicSharedMemorySize,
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
  LDFT_CUDA(gpuGetLastError());
  return true;
}

bool fused_x_supported(int nx) {
  for (int n : fusedx::kLengths)
    if (n == nx) return true;
  return false;
}

bool fused_x_coop_supported(int nx) {
  for (int n : fusedx::kCoopLengths)
    if (n == nx) return true;
  return false;
}

template <class R>
void fused_x_local(const Device& dev, int nx, Cplx<R>* box, int nbox, i64 yz, int mx, const Cplx<R>* field, i64 n,
                   i64 first, i64 per_field, bool paired, bool coop) {
  LDFT_REQUIRE(nbox > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && per_field > 0, "fused x transform: bad arguments");
  const char* mode = std::getenv("LDFT_FFT108_COOP");
  if (nx == 108 && mode && std::atoi(mode) != 0) {
    if (sizeof(R) == 8 && std::atoi(mode) >= 2) {
      fusedx::block108<16><<<(static_cast<i64>(nbox) * yz + 15) / 16, 288, 0, dev.stream()>>>(
          box, nbox, yz, mx, field, n, first, per_field, paired);
      LDFT_CUDA(gpuGetLastError());
    } else {
      fusedx::launch108(dev, box, nbox, yz, mx, field, n, first, per_field, paired);
    }
    return;
  }
  if (coop) fusedx::launch_coop(dev, nx, box, nbox, yz, mx, field, n, first, per_field, paired);
  else fusedx::launch(dev, nx, box, nbox, yz, mx, field, n, first, per_field, paired);
}

template <class R>
void fused_x_pair(const Device& dev, int nx, Cplx<R>* box, int nb, i64 yz, int mx, const Cplx<R>* field, i64 n,
                  i64 first, i64 per_field) {
  LDFT_REQUIRE(nb > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && per_field > 0, "fused x transform: bad arguments");
  fusedx::launch_pair(dev, nx, box, nb, yz, mx, field, n, first, per_field);
}

template <class R>
void fused_x_density(const Device& dev, int nx, const Cplx<R>* box, int nbox, i64 yz, int mx, double* rho,
                     double* part, int ngroup, const double* w, bool coop) {
  LDFT_REQUIRE(nbox > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && ngroup >= 1 && (ngroup == 1 || part),
               "fused x density: bad arguments");
  fusedx::launch_density(dev, nx, box, nbox, yz, mx, rho, part, ngroup, nx * yz, w, coop);
}

template <class R>
void fused_x_density_pair(const Device& dev, int nx, const Cplx<R>* box, int nb, i64 yz, int mx, double* rho,
                          double* rpart, double* tau, double* tpart, int ngroup, const double* w) {
  LDFT_REQUIRE(nb > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && ngroup >= 1 && (ngroup == 1 || (rpart && tpart)),
               "fused x density: bad arguments");
  fusedx::launch_density_pair(dev, nx, box, nb, yz, mx, rho, rpart, tau, tpart, ngroup, nx * yz, w);
}

template <class R>
void fused_x_density_gamma(const Device& dev, int nx, const Cplx<R>* box, int nbox, i64 yz, int mx, double* rho,
                           double* part, double* tau, double* tpart, int ngroup, const double* w, bool coop) {
  LDFT_REQUIRE(nbox > 0 && yz > 0 && mx >= 0 && 2 * mx + 1 <= nx && ngroup >= 1 &&
                   (ngroup == 1 || (part && (!tau || tpart))),
               "fused x density: bad arguments");
  fusedx::launch_density_gamma(dev, nx, box, nbox, yz, mx, rho, part, tau, tpart, ngroup, nx * yz, w, coop);
}

template void fused_x_density_gamma<float>(const Device&, int, const c32*, int, i64, int, double*, double*, double*,
                                           double*, int, const double*, bool);
template void fused_x_density_gamma<double>(const Device&, int, const c64*, int, i64, int, double*, double*,
                                            double*, double*, int, const double*, bool);
template void fused_x_density_pair<float>(const Device&, int, const c32*, int, i64, int, double*, double*, double*,
                                          double*, int, const double*);
template void fused_x_density_pair<double>(const Device&, int, const c64*, int, i64, int, double*, double*, double*,
                                           double*, int, const double*);
template void fused_x_density<float>(const Device&, int, const c32*, int, i64, int, double*, double*, int,
                                     const double*, bool);
template void fused_x_density<double>(const Device&, int, const c64*, int, i64, int, double*, double*, int,
                                      const double*, bool);
template void fused_x_local<float>(const Device&, int, c32*, int, i64, int, const c32*, i64, i64, i64, bool, bool);
template void fused_x_local<double>(const Device&, int, c64*, int, i64, int, const c64*, i64, i64, i64, bool, bool);
template void fused_x_pair<float>(const Device&, int, c32*, int, i64, int, const c32*, i64, i64, i64);
template void fused_x_pair<double>(const Device&, int, c64*, int, i64, int, const c64*, i64, i64, i64);

}  // namespace ldft
