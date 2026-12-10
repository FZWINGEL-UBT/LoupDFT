// Layer 1 (numerics): batched dense 3D complex FFTs on one grid (cuFFT).
//
// Conventions: data is [batch][n1][n2][n3] with the last index fastest. Both directions are
// unnormalised: inverse(x)[r] = sum_G x[G] exp(+2 pi i G.r/N), forward(y)[G] = sum_r y[r] exp(-2 pi i G.r/N).
//
// All plans of one object share a single work area in the arena, allocated at construction for
// `max_batch` grids. Plans for smaller batches are made on first use and allocate nothing, so
// a transform may run inside an arena scratch scope.
//
// Pruned transforms (slab). A field whose Fourier coefficients vanish for |m_x| > mx (wavefunctions: half
// of the grid's range) needs the two-dimensional y-z transforms only on the 2 mx + 1 occupied x slabs; the
// one-dimensional x transforms run on every line. The data is laid out with x outermost, [x][box][ny][nz],
// so that the occupied slabs of all boxes are two contiguous ranges. About a third of the work of the full
// transform is saved (second and third external reviews, 28 Nov 2026). These plans take their work areas
// from the shared one when it is large enough and from the device's allocator otherwise.
//
// Plans outlive the object: on destruction they are left on the device (Device::keep_fft_plan), and the next
// transform of the same shape there takes them instead of planning again (about 0.3 ms a plan; a system of
// a few atoms makes nine to fifteen, 3-5 ms of its 100, 29 Nov 2026).
#pragma once
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

class Fft3d {
 public:
  Fft3d(Device& dev, int n1, int n2, int n3, int max_batch);
  ~Fft3d();
  Fft3d(const Fft3d&) = delete;
  Fft3d& operator=(const Fft3d&) = delete;

  int n1() const { return n_[0]; }
  int n2() const { return n_[1]; }
  int n3() const { return n_[2]; }
  i64 size() const { return static_cast<i64>(n_[0]) * n_[1] * n_[2]; }
  int max_batch() const { return max_batch_; }

  // Pruned transform of nbox grids laid out [x][box][ny][nz], in place: inverse (coefficients on the slabs
  // |m_x| <= mx, zeros elsewhere, to all grid points) or forward (to the coefficients on those slabs; the
  // other slabs are left partially transformed and must not be read).
  template <class R>
  // yz_only: the y-z transforms of the occupied slabs alone (the caller transforms along x: fused_x_local);
  // the other slabs are then not touched at all.
  void slab(Cplx<R>* data, int nbox, int mx, bool inverse, bool yz_only = false);

  void inverse(c64* data, int batch);
  void forward(c64* data, int batch);
  // Real fields. forward_real: r[batch][n1][n2][n3] to the half spectra g[batch][n1][n2][n3/2 + 1]
  // (unnormalised; a coefficient with m3 < 0 is the conjugate of the one kept at -m). inverse_real: back
  // from half spectra that are Hermitian where they hold both members of a pair (m3 = 0, and the Nyquist
  // plane of an even n3); it overwrites its input. Half the work and memory traffic of the complex
  // transforms of a real field.
  i64 half_size() const { return static_cast<i64>(n_[0]) * n_[1] * (n_[2] / 2 + 1); }
  void forward_real(const double* r, c64* g, int batch);
  void inverse_real(c64* g, double* r, int batch);
  void inverse(c32* data, int batch);
  void forward(c32* data, int batch);

 private:
  GpuFftHandle plan(int batch, bool single);
  GpuFftHandle slab_plan(int batch, bool single, bool x_axis);
  GpuFftHandle real_plan(int batch, bool forward);
  // points plan i of held_ at its work area (its own, else the shared one if large enough, else a new own
  // one where may_own) and the stream; returns its handle
  GpuFftHandle bind(std::size_t i, bool may_own);
  std::map<std::pair<int, bool>, GpuFftHandle> real_plans_;
  std::map<std::tuple<int, bool, bool>, GpuFftHandle> slab_plans_;
  std::vector<std::pair<Device::FftPlanKey, Device::FftPlan>> held_;  // every plan of this object
  Device& dev_;
  int n_[3];
  int max_batch_;
  void* work_ = nullptr;
  std::size_t work_bytes_ = 0;
  std::map<std::pair<int, bool>, GpuFftHandle> plans_;  // (batch, single) -> gpufftHandle
};

}  // namespace ldft
