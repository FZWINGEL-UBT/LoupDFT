#include "numerics/fft3d.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include "core/error.hpp"

namespace ldft {

Fft3d::Fft3d(Device& dev, int n1, int n2, int n3) : dev_(dev), n_{n1, n2, n3} {
  LDFT_REQUIRE(n1 > 0 && n2 > 0 && n3 > 0, "FFT grid dimensions must be positive");
}

Fft3d::~Fft3d() {
  for (auto& kv : plans_) cufftDestroy(kv.second);
}

int Fft3d::plan(int batch, bool single) {
  LDFT_REQUIRE(batch > 0, "FFT batch must be positive");
  auto key = std::make_pair(batch, single);
  auto it = plans_.find(key);
  if (it != plans_.end()) return it->second;
  cufftHandle h;
  LDFT_LIB("cuFFT", cufftCreate(&h));
  LDFT_LIB("cuFFT", cufftSetAutoAllocation(h, 0));
  std::size_t work = 0;
  int n[3] = {n_[0], n_[1], n_[2]};
  LDFT_LIB("cuFFT", cufftMakePlanMany(h, 3, n, nullptr, 1, 0, nullptr, 1, 0, single ? CUFFT_C2C : CUFFT_Z2Z, batch,
                                      &work));
  void* area = dev_.arena().alloc_bytes(work > 0 ? work : 256);
  LDFT_LIB("cuFFT", cufftSetWorkArea(h, area));
  LDFT_LIB("cuFFT", cufftSetStream(h, dev_.stream()));
  plans_[key] = h;
  return h;
}

void Fft3d::prepare(int batch, bool single) { plan(batch, single); }

void Fft3d::inverse(c64* d, int batch) {
  auto* p = reinterpret_cast<cufftDoubleComplex*>(d);
  LDFT_LIB("cuFFT", cufftExecZ2Z(plan(batch, false), p, p, CUFFT_INVERSE));
}
void Fft3d::forward(c64* d, int batch) {
  auto* p = reinterpret_cast<cufftDoubleComplex*>(d);
  LDFT_LIB("cuFFT", cufftExecZ2Z(plan(batch, false), p, p, CUFFT_FORWARD));
}
void Fft3d::inverse(c32* d, int batch) {
  auto* p = reinterpret_cast<cufftComplex*>(d);
  LDFT_LIB("cuFFT", cufftExecC2C(plan(batch, true), p, p, CUFFT_INVERSE));
}
void Fft3d::forward(c32* d, int batch) {
  auto* p = reinterpret_cast<cufftComplex*>(d);
  LDFT_LIB("cuFFT", cufftExecC2C(plan(batch, true), p, p, CUFFT_FORWARD));
}

}  // namespace ldft
