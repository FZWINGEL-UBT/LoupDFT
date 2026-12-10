#include "numerics/fft3d.hpp"

#include "core/gpu_api.hpp"

#include "core/error.hpp"

namespace ldft {

namespace {

// The shape a plan is made for: rank, transform type, lengths, batch, layout (1: the x lines of the pruned
// transform, stride batch between the samples of a line; 0: contiguous).
Device::FftPlanKey plan_key(int rank, int type, int a, int b, int c, int batch, int layout) {
  return {rank, type, a, b, c, batch, layout, 0};
}

GpuFftHandle new_handle() {
  gpufftHandle h;
  LDFT_LIB("cuFFT", gpufftCreate(&h));
  LDFT_LIB("cuFFT", gpufftSetAutoAllocation(h, 0));
  return h;
}

}  // namespace

Fft3d::Fft3d(Device& dev, int n1, int n2, int n3, int max_batch) : dev_(dev), n_{n1, n2, n3}, max_batch_(max_batch) {
  LDFT_REQUIRE(n1 > 0 && n2 > 0 && n3 > 0, "FFT grid dimensions must be positive");
  LDFT_REQUIRE(max_batch > 0, "FFT batch must be positive");
  // the double-precision plan of the largest batch needs the largest work area
  const auto key = plan_key(3, GPUFFT_Z2Z, n1, n2, n3, max_batch, 0);
  Device::FftPlan p;
  if (!dev_.take_fft_plan(key, p)) {
    p.handle = new_handle();
    held_.push_back({key, p});
    std::size_t work = 0;
    int n[3] = {n1, n2, n3};
    LDFT_LIB("cuFFT", gpufftMakePlanMany(p.handle, 3, n, nullptr, 1, 0, nullptr, 1, 0, GPUFFT_Z2Z, max_batch, &work));
    p.work = work;
    held_.back().second = p;
  } else {
    held_.push_back({key, p});
  }
  work_bytes_ = p.work > 0 ? p.work : 256;
  work_ = dev_.arena().alloc_bytes(work_bytes_);
  bind(held_.size() - 1, false);
  plans_[std::make_pair(max_batch, false)] = p.handle;
}

Fft3d::~Fft3d() {
  // the plans stay on the device for the next transform of the same shape
  for (const auto& kv : held_) dev_.keep_fft_plan(kv.first, kv.second);
}

GpuFftHandle Fft3d::bind(std::size_t i, bool may_own) {
  Device::FftPlan& p = held_[i].second;
  void* area = work_;
  if (p.own_area) {
    area = p.own_area;
  } else if (p.work > work_bytes_) {
    LDFT_REQUIRE(may_own, "cuFFT plan needs " << p.work << " bytes of work area, more than the shared " << work_bytes_);
    LDFT_CUDA(gpuMalloc(&p.own_area, p.work));
    area = p.own_area;
  }
  LDFT_LIB("cuFFT", gpufftSetWorkArea(p.handle, area));
  LDFT_LIB("cuFFT", gpufftSetStream(p.handle, dev_.stream()));
  return p.handle;
}

GpuFftHandle Fft3d::slab_plan(int batch, bool single, bool x_axis) {
  const auto skey = std::make_tuple(batch, single, x_axis);
  const auto it = slab_plans_.find(skey);
  if (it != slab_plans_.end()) return it->second;
  const auto kind = single ? GPUFFT_C2C : GPUFFT_Z2Z;
  const auto key = x_axis ? plan_key(1, kind, n_[0], 0, 0, batch, 1) : plan_key(2, kind, n_[1], n_[2], 0, batch, 0);
  Device::FftPlan p;
  if (!dev_.take_fft_plan(key, p)) {
    p.handle = new_handle();
    held_.push_back({key, p});
    std::size_t work = 0;
    int yz[2] = {n_[1], n_[2]}, x[1] = {n_[0]};
    if (x_axis) {
      // `batch` lines along x, one per (box, y, z): stride batch between the samples of a line
      LDFT_LIB("cuFFT", gpufftMakePlanMany(p.handle, 1, x, x, batch, 1, x, batch, 1, kind, batch, &work));
    } else {
      LDFT_LIB("cuFFT", gpufftMakePlanMany(p.handle, 2, yz, nullptr, 1, 0, nullptr, 1, 0, kind, batch, &work));
    }
    held_.back().second.work = work;
  } else {
    held_.push_back({key, p});
  }
  const GpuFftHandle h = bind(held_.size() - 1, true);
  slab_plans_[skey] = h;
  return h;
}

template <class R>
void Fft3d::slab(Cplx<R>* data, int nbox, int mx, bool inverse, bool yz_only) {
  LDFT_REQUIRE(nbox > 0 && mx >= 0 && 2 * mx + 1 <= n_[0], "pruned transform: bad arguments");
  const bool single = sizeof(R) == sizeof(float);
  const int dir = inverse ? GPUFFT_INVERSE : GPUFFT_FORWARD;
  auto run = [&](GpuFftHandle h, Cplx<R>* p) {
    if (single) {
      auto* q = reinterpret_cast<gpufftComplex*>(p);
      LDFT_LIB("cuFFT", gpufftExecC2C(h, q, q, dir));
    } else {
      auto* q = reinterpret_cast<gpufftDoubleComplex*>(p);
      LDFT_LIB("cuFFT", gpufftExecZ2Z(h, q, q, dir));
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

GpuFftHandle Fft3d::plan(int batch, bool single) {
  LDFT_REQUIRE(batch > 0 && batch <= max_batch_, "FFT batch " << batch << " exceeds the planned maximum " << max_batch_);
  const auto pkey = std::make_pair(batch, single);
  const auto it = plans_.find(pkey);
  if (it != plans_.end()) return it->second;
  const auto kind = single ? GPUFFT_C2C : GPUFFT_Z2Z;
  const auto key = plan_key(3, kind, n_[0], n_[1], n_[2], batch, 0);
  Device::FftPlan p;
  if (!dev_.take_fft_plan(key, p)) {
    p.handle = new_handle();
    held_.push_back({key, p});
    std::size_t work = 0;
    int n[3] = {n_[0], n_[1], n_[2]};
    LDFT_LIB("cuFFT", gpufftMakePlanMany(p.handle, 3, n, nullptr, 1, 0, nullptr, 1, 0, kind, batch, &work));
    held_.back().second.work = work;
  } else {
    held_.push_back({key, p});
  }
  const GpuFftHandle h = bind(held_.size() - 1, false);
  plans_[pkey] = h;
  return h;
}

GpuFftHandle Fft3d::real_plan(int batch, bool forward) {
  const auto rkey = std::make_pair(batch, forward);
  const auto it = real_plans_.find(rkey);
  if (it != real_plans_.end()) return it->second;
  const auto kind = forward ? GPUFFT_D2Z : GPUFFT_Z2D;
  const auto key = plan_key(3, kind, n_[0], n_[1], n_[2], batch, 0);
  Device::FftPlan p;
  if (!dev_.take_fft_plan(key, p)) {
    p.handle = new_handle();
    held_.push_back({key, p});
    std::size_t work = 0;
    int n[3] = {n_[0], n_[1], n_[2]};
    LDFT_LIB("cuFFT", gpufftMakePlanMany(p.handle, 3, n, nullptr, 1, 0, nullptr, 1, 0, kind, batch, &work));
    held_.back().second.work = work;
  } else {
    held_.push_back({key, p});
  }
  const GpuFftHandle h = bind(held_.size() - 1, true);
  real_plans_[rkey] = h;
  return h;
}

void Fft3d::forward_real(const double* r, c64* g, int batch) {
  LDFT_LIB("cuFFT", gpufftExecD2Z(real_plan(batch, true), const_cast<double*>(r), reinterpret_cast<gpufftDoubleComplex*>(g)));
}

void Fft3d::inverse_real(c64* g, double* r, int batch) {
  LDFT_LIB("cuFFT", gpufftExecZ2D(real_plan(batch, false), reinterpret_cast<gpufftDoubleComplex*>(g), r));
}

void Fft3d::inverse(c64* d, int batch) {
  auto* p = reinterpret_cast<gpufftDoubleComplex*>(d);
  LDFT_LIB("cuFFT", gpufftExecZ2Z(plan(batch, false), p, p, GPUFFT_INVERSE));
}
void Fft3d::forward(c64* d, int batch) {
  auto* p = reinterpret_cast<gpufftDoubleComplex*>(d);
  LDFT_LIB("cuFFT", gpufftExecZ2Z(plan(batch, false), p, p, GPUFFT_FORWARD));
}
void Fft3d::inverse(c32* d, int batch) {
  auto* p = reinterpret_cast<gpufftComplex*>(d);
  LDFT_LIB("cuFFT", gpufftExecC2C(plan(batch, true), p, p, GPUFFT_INVERSE));
}
void Fft3d::forward(c32* d, int batch) {
  auto* p = reinterpret_cast<gpufftComplex*>(d);
  LDFT_LIB("cuFFT", gpufftExecC2C(plan(batch, true), p, p, GPUFFT_FORWARD));
}

}  // namespace ldft
