// Layer 5 (api): test hooks of the numerics behind augmentation charges.
#include <cstring>

#include "api/guard.hpp"
#include "core/parallel_for.cuh"
#include "loupdft.h"
#include "numerics/gaunt.hpp"
#include "numerics/special.hpp"
#include "solvers/occupations.hpp"

using namespace ldft;

extern "C" {

int ldft_test_special6(int64_t n, const double* xyz, const double* x, double* ylm, double* jl) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    const int nlm = lm_count(kLMaxAug), nl = kLMaxAug + 1;
    double* d_xyz = dev.arena().alloc<double>(3 * n);
    double* d_x = dev.arena().alloc<double>(n);
    double* d_y = dev.arena().alloc<double>(nlm * n);
    double* d_j = dev.arena().alloc<double>(nl * n);
    dev.upload(d_xyz, xyz, 3 * n * sizeof(double));
    dev.upload(d_x, x, n * sizeof(double));
    parallel_for(dev, n, [=] __device__(i64 i) {
      real_ylm(kLMaxAug, d_xyz[3 * i], d_xyz[3 * i + 1], d_xyz[3 * i + 2], d_y + nlm * i);
      for (int l = 0; l < nl; ++l) d_j[nl * i + l] = sph_bessel(l, d_x[i]);
    });
    dev.download(ylm, d_y, nlm * n * sizeof(double));
    dev.download(jl, d_j, nl * n * sizeof(double));
  });
}

int ldft_test_gaunt(int lmax, double* out) {
  return guarded([&] {
    const Gaunt g(lmax);
    std::memcpy(out, g.table().data(), g.table().size() * sizeof(double));
  });
}

int ldft_test_occupations(int nk, int nband, int nspin, const double* eps, const double* kweight, double nelec,
                          const char* smearing, double width, double* occ, double* fermi) {
  return guarded([&] {
    const std::vector<double> e(eps, eps + static_cast<std::size_t>(nspin) * nk * nband), w(kweight, kweight + nk);
    const Occupations o = compute_occupations(e, w, nspin, nband, nelec, smearing_from_name(smearing), width);
    std::memcpy(occ, o.occ.data(), o.occ.size() * sizeof(double));
    *fermi = o.fermi;
  });
}

}  // extern "C"
