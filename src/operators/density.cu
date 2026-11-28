#include "operators/density.hpp"

#include <algorithm>

#include "core/parallel_for.cuh"

namespace ldft {

DensityBuilder::DensityBuilder(Device& dev, WaveFft& wfft, int nspin)
    : dev_(dev), basis_(wfft.basis()), wfft_(wfft), nspin_(nspin) {}

void DensityBuilder::build(const c64* x, const double* weight, int nband, double* rho) {
  ScopedTimer timer(dev_, "density");
  const int nk = basis_.nk();
  const i64 n = basis_.nfft();
  c64* box = wfft_.box();
  const int batch = wfft_.batch();
  const double inv_vol = 1.0 / basis_.lattice().volume();
  dev_.zero(rho, static_cast<std::size_t>(nspin_) * n * sizeof(double));
  // chunks never straddle a spin boundary, so each chunk adds into one spin channel
  const i64 per_spin = static_cast<i64>(nk) * nband;
  for (int s = 0; s < nspin_; ++s) {
    double* rho_s = rho + s * n;
    for (i64 w0 = s * per_spin; w0 < (s + 1) * per_spin; w0 += batch) {
      const int nb = static_cast<int>(std::min<i64>(batch, (s + 1) * per_spin - w0));
      wfft_.to_real(x, w0, nb, nband);
      parallel_for(dev_, n, [=] __device__(i64 r) {
        double acc = 0.0;
        for (int j = 0; j < nb; ++j) acc += weight[w0 + j] * norm2(box[j * n + r]);
        rho_s[r] += acc * inv_vol;
      });
    }
  }
}

}  // namespace ldft
