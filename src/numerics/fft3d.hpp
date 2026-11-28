// Layer 1 (numerics): batched dense 3D complex FFTs on one grid (cuFFT, plan work areas in the arena).
//
// Conventions: data is [batch][n1][n2][n3] with the last index fastest. Both directions are
// unnormalised: inverse(x)[r] = sum_G x[G] exp(+2 pi i G.r/N), forward(y)[G] = sum_r y[r] exp(-2 pi i G.r/N).
#pragma once
#include <map>
#include <utility>

#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

class Fft3d {
 public:
  // Plans for `max_batch` grids at a time are made on first use and kept.
  Fft3d(Device& dev, int n1, int n2, int n3);
  ~Fft3d();
  Fft3d(const Fft3d&) = delete;
  Fft3d& operator=(const Fft3d&) = delete;

  int n1() const { return n_[0]; }
  int n2() const { return n_[1]; }
  int n3() const { return n_[2]; }
  i64 size() const { return static_cast<i64>(n_[0]) * n_[1] * n_[2]; }

  void inverse(c64* data, int batch);
  void forward(c64* data, int batch);
  void inverse(c32* data, int batch);
  void forward(c32* data, int batch);

  // Make the plan for this batch size now (persistent arena allocation of its work area).
  void prepare(int batch, bool single);

 private:
  int plan(int batch, bool single);
  Device& dev_;
  int n_[3];
  std::map<std::pair<int, bool>, int> plans_;  // (batch, single) -> cufftHandle
};

}  // namespace ldft
