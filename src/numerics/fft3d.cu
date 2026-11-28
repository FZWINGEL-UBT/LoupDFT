#include "numerics/fft3d.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include "core/error.hpp"

namespace ldft {

Fft3d::Fft3d(Device& dev, int n1, int n2, int n3, int max_batch) : dev_(dev), n_{n1, n2, n3}, max_batch_(max_batch) {
  LDFT_REQUIRE(n1 > 0 && n2 > 0 && n3 > 0, "FFT grid dimensions must be positive");
  LDFT_REQUIRE(max_batch > 0, "FFT batch must be positive");
  // the double-precision plan of the largest batch needs the largest work area
  std::size_t work = 0;
  int n[3] = {n1, n2, n3};
  LDFT_LIB("cuFFT", cufftEstimateMany(3, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_Z2Z, max_batch, &work));
  cufftHandle h;
  LDFT_LIB("cuFFT", cufftCreate(&h));
  LDFT_LIB("cuFFT", cufftSetAutoAllocation(h, 0));
  LDFT_LIB("cuFFT", cufftMakePlanMany(h, 3, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_Z2Z, max_batch, &work));
  work_bytes_ = work > 0 ? work : 256;
  work_ = dev_.arena().alloc_bytes(work_bytes_);
  LDFT_LIB("cuFFT", cufftSetWorkArea(h, work_));
  LDFT_LIB("cuFFT", cufftSetStream(h, dev_.stream()));
  plans_[std::make_pair(max_batch, false)] = h;
}

Fft3d::~Fft3d() {
  for (auto& kv : plans_) cufftDestroy(kv.second);
  for (auto& kv : slab_plans_) cufftDestroy(kv.second);
  for (auto& kv : real_plans_) cufftDestroy(kv.second);
  for (void* p : extra_work_) cudaFree(p);
}

int Fft3d::slab_plan(int batch, bool single, bool x_axis) {
  const auto key = std::make_tuple(batch, single, x_axis);
  const auto it = slab_plans_.find(key);
  if (it != slab_plans_.end()) return it->second;
  cufftHandle h;
  LDFT_LIB("cuFFT", cufftCreate(&h));
  LDFT_LIB("cuFFT", cufftSetAutoAllocation(h, 0));
  const auto kind = single ? CUFFT_C2C : CUFFT_Z2Z;
  std::size_t work = 0;
  int yz[2] = {n_[1], n_[2]}, x[1] = {n_[0]};
  if (x_axis) {
    // `batch` lines along x, one per (box, y, z): stride batch between the samples of a line
    LDFT_LIB("cuFFT", cufftMakePlanMany(h, 1, x, x, batch, 1, x, batch, 1, kind, batch, &work));
  } else {
    LDFT_LIB("cuFFT", cufftMakePlanMany(h, 2, yz, nullptr, 1, 0, nullptr, 1, 0, kind, batch, &work));
  }
  void* area = work_;
  if (work > work_bytes_) {
    LDFT_CUDA(cudaMalloc(&area, work));
    extra_work_.push_back(area);
  }
  LDFT_LIB("cuFFT", cufftSetWorkArea(h, area));
  LDFT_LIB("cuFFT", cufftSetStream(h, dev_.stream()));
  slab_plans_[key] = h;
  return h;
}

template <class R>
void Fft3d::slab(Cplx<R>* data, int nbox, int mx, bool inverse, bool yz_only) {
  LDFT_REQUIRE(nbox > 0 && mx >= 0 && 2 * mx + 1 <= n_[0], "pruned transform: bad arguments");
  const bool single = sizeof(R) == sizeof(float);
  const int dir = inverse ? CUFFT_INVERSE : CUFFT_FORWARD;
  auto run = [&](int h, Cplx<R>* p) {
    if (single) {
      auto* q = reinterpret_cast<cufftComplex*>(p);
      LDFT_LIB("cuFFT", cufftExecC2C(h, q, q, dir));
    } else {
      auto* q = reinterpret_cast<cufftDoubleComplex*>(p);
      LDFT_LIB("cuFFT", cufftExecZ2Z(h, q, q, dir));
    }
  };
  const i64 slab = static_cast<i64>(nbox) * n_[1] * n_[2];
  auto yz = [&] {
    // x = 0 .. mx, and x = n1 - mx .. n1 - 1
    run(slab_plan((mx + 1) * nbox, single, false), data);
    if (mx > 0) run(slab_plan(mx * nbox, single, false), data + (n_[0] - mx) * slab);
  };
  if (inverse) yz();
  if (!yz_only) run(slab_plan(static_cast<int>(slab), single, true), data);
  if (!inverse) yz();
}

template void Fft3d::slab<float>(c32*, int, int, bool, bool);
template void Fft3d::slab<double>(c64*, int, int, bool, bool);

int Fft3d::plan(int batch, bool single) {
  LDFT_REQUIRE(batch > 0 && batch <= max_batch_, "FFT batch " << batch << " exceeds the planned maximum " << max_batch_);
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
  LDFT_REQUIRE(work <= work_bytes_, "cuFFT plan for batch " << batch << " needs " << work
                                                             << " bytes of work area, more than the shared "
                                                             << work_bytes_);
  LDFT_LIB("cuFFT", cufftSetWorkArea(h, work_));
  LDFT_LIB("cuFFT", cufftSetStream(h, dev_.stream()));
  plans_[key] = h;
  return h;
}

int Fft3d::real_plan(int batch, bool forward) {
  const auto key = std::make_pair(batch, forward);
  const auto it = real_plans_.find(key);
  if (it != real_plans_.end()) return it->second;
  cufftHandle h;
  LDFT_LIB("cuFFT", cufftCreate(&h));
  LDFT_LIB("cuFFT", cufftSetAutoAllocation(h, 0));
  std::size_t work = 0;
  int n[3] = {n_[0], n_[1], n_[2]};
  LDFT_LIB("cuFFT", cufftMakePlanMany(h, 3, n, nullptr, 1, 0, nullptr, 1, 0, forward ? CUFFT_D2Z : CUFFT_Z2D, batch,
                                      &work));
  void* area = work_;
  if (work > work_bytes_) {
    LDFT_CUDA(cudaMalloc(&area, work));
    extra_work_.push_back(area);
  }
  LDFT_LIB("cuFFT", cufftSetWorkArea(h, area));
  LDFT_LIB("cuFFT", cufftSetStream(h, dev_.stream()));
  real_plans_[key] = h;
  return h;
}

void Fft3d::forward_real(const double* r, c64* g, int batch) {
  LDFT_LIB("cuFFT", cufftExecD2Z(real_plan(batch, true), const_cast<double*>(r), reinterpret_cast<cufftDoubleComplex*>(g)));
}

void Fft3d::inverse_real(c64* g, double* r, int batch) {
  LDFT_LIB("cuFFT", cufftExecZ2D(real_plan(batch, false), reinterpret_cast<cufftDoubleComplex*>(g), r));
}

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
