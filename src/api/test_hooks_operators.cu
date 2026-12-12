// Layer 5 (api): test hooks of the operator layer.
#include <vector>

#include "api/guard.hpp"
#include "api/system.hpp"
#include "loupdft.h"
#include "core/parallel_for.cuh"
#include "operators/ewald.hpp"
#include "operators/xc_functional.hpp"

using namespace ldft;

struct ldft_system {
  System sys;
};

extern "C" {

int ldft_test_ewald(const double* cell, int natoms, const double* frac, const double* z, double eta_scale,
                    double* energy, double* forces, double* stress) {
  return guarded([&] {
    Mat3 a;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) a.m[i][j] = cell[3 * i + j];
    Lattice lat(a);
    std::vector<Vec3> cart(natoms);
    std::vector<double> zz(z, z + natoms);
    for (int i = 0; i < natoms; ++i) cart[i] = lat.frac_to_cart({{frac[3 * i], frac[3 * i + 1], frac[3 * i + 2]}});
    const EwaldResult r = Ewald::compute(lat, cart, zz, eta_scale);
    *energy = r.energy;
    for (int i = 0; i < natoms; ++i)
      for (int c = 0; c < 3; ++c) forces[3 * i + c] = r.forces[i][c];
    for (int c = 0; c < 3; ++c)
      for (int e = 0; e < 3; ++e) stress[3 * c + e] = r.stress.m[c][e];
  });
}

int ldft_test_ewald_2d(const double* cell, int natoms, const double* frac, const double* z, double eta_scale,
                       double* energy, double* forces, double* stress) {
  return guarded([&] {
    Mat3 a;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) a.m[i][j] = cell[3 * i + j];
    Lattice lat(a);
    std::vector<Vec3> cart(natoms);
    std::vector<double> zz(z, z + natoms);
    for (int i = 0; i < natoms; ++i) cart[i] = lat.frac_to_cart({{frac[3 * i], frac[3 * i + 1], frac[3 * i + 2]}});
    const EwaldResult r = Ewald::compute_2d(lat, cart, zz, eta_scale);
    *energy = r.energy;
    for (int i = 0; i < natoms; ++i)
      for (int c = 0; c < 3; ++c) forces[3 * i + c] = r.forces[i][c];
    for (int c = 0; c < 3; ++c)
      for (int e = 0; e < 3; ++e) stress[3 * c + e] = r.stress.m[c][e];
  });
}

int ldft_test_xc_points(int functional, int64_t n, const double* in, double* out) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    double* d_in = dev.arena().alloc<double>(5 * n);
    double* d_out = dev.arena().alloc<double>(6 * n);
    dev.upload(d_in, in, 5 * n * sizeof(double));
    parallel_for(dev, n, [=] __device__(i64 i) {
      const double* a = d_in + 5 * i;
      const XcPoint p = xc_point(functional, a[0], a[1], a[2], a[3], a[4]);
      double* o = d_out + 6 * i;
      o[0] = p.e; o[1] = p.vra; o[2] = p.vrb; o[3] = p.vsaa; o[4] = p.vsab; o[5] = p.vsbb;
    });
    dev.download(out, d_out, 6 * n * sizeof(double));
  });
}

int ldft_test_xc_points_tau(int functional, int64_t n, const double* in, double* out, int alpha_reg) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    double* d_in = dev.arena().alloc<double>(7 * n);
    double* d_out = dev.arena().alloc<double>(8 * n);
    dev.upload(d_in, in, 7 * n * sizeof(double));
    parallel_for(dev, n, [=] __device__(i64 i) {
      const double* a = d_in + 7 * i;
      const XcPoint p = xc_point(functional, a[0], a[1], a[2], a[3], a[4], a[5], a[6], alpha_reg != 0);
      double* o = d_out + 8 * i;
      o[0] = p.e; o[1] = p.vra; o[2] = p.vrb; o[3] = p.vsaa; o[4] = p.vsab; o[5] = p.vsbb; o[6] = p.vta; o[7] = p.vtb;
    });
    dev.download(out, d_out, 8 * n * sizeof(double));
  });
}

int ldft_test_xc_points_unpolarised(int functional, int64_t n, const double* in, double* out, int alpha_reg) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    double* d_in = dev.arena().alloc<double>(3 * n);
    double* d_out = dev.arena().alloc<double>(8 * n);
    dev.upload(d_in, in, 3 * n * sizeof(double));
    parallel_for(dev, n, [=] __device__(i64 i) {
      const double* a = d_in + 3 * i;
      const XcPoint p = xc_point_unpolarised(functional, a[0], a[1], a[2], alpha_reg != 0);
      double* o = d_out + 8 * i;
      o[0] = p.e; o[1] = p.vra; o[2] = p.vrb; o[3] = p.vsaa; o[4] = p.vsab; o[5] = p.vsbb; o[6] = p.vta; o[7] = p.vtb;
    });
    dev.download(out, d_out, 8 * n * sizeof(double));
  });
}

}  // extern "C"
