// Layer 5 (api): test hooks of the numerics helpers and the crystal layer.
#include <string>
#include <vector>

#include "api/guard.hpp"
#include "api/system.hpp"
#include "core/parallel_for.cuh"
#include "loupdft.h"
#include "numerics/radial_table.hpp"
#include "numerics/special.hpp"

using namespace ldft;

struct ldft_system {
  System sys;
};

extern "C" {

int ldft_test_special(int64_t n, const double* xyz, const double* x, double* ylm, double* dylm, double* jl) {
  return guarded([&] {
    Device& dev = test_device();
    ArenaScope scope(dev.arena());
    Arena& ar = dev.arena();
    double* d_xyz = ar.alloc<double>(3 * n);
    double* d_x = ar.alloc<double>(n);
    double* d_y = ar.alloc<double>(16 * n);
    double* d_dy = ar.alloc<double>(48 * n);
    double* d_j = ar.alloc<double>(4 * n);
    dev.upload(d_xyz, xyz, 3 * n * sizeof(double));
    dev.upload(d_x, x, n * sizeof(double));
    parallel_for(dev, n, [=] __device__(i64 i) {
      solid_harmonics(3, d_xyz[3 * i], d_xyz[3 * i + 1], d_xyz[3 * i + 2], d_y + 16 * i);
      solid_harmonics_grad(3, d_xyz[3 * i], d_xyz[3 * i + 1], d_xyz[3 * i + 2], d_dy + 48 * i);
      for (int l = 0; l < 4; ++l) d_j[4 * i + l] = sph_bessel(l, d_x[i]);
    });
    dev.download(ylm, d_y, 16 * n * sizeof(double));
    dev.download(dylm, d_dy, 48 * n * sizeof(double));
    dev.download(jl, d_j, 4 * n * sizeof(double));
  });
}

static const RadialTable& pick_table(const System& sys, int species, const std::string& kind, int ibeta) {
  const FormFactors& f = sys.ff.at(species);
  if (kind == "vloc_sr") return f.vloc_sr;
  if (kind == "rho_core") return f.rho_core;
  if (kind == "rho_atom") return f.rho_atom;
  if (kind == "beta") return f.beta.at(ibeta);
  LDFT_FAIL("unknown table kind '" << kind << "'");
}

int ldft_test_table_eval(const ldft_system* s, int species, const char* kind, int ibeta, int64_t n, const double* q,
                         double* val, double* deriv) {
  return guarded([&] {
    const System& sys = s->sys;
    LDFT_REQUIRE(sys.committed(), "system not committed");
    const RadialTable& t = pick_table(sys, species, kind, ibeta);
    Device& dev = *sys.dev;
    ArenaScope scope(dev.arena());
    Arena& ar = dev.arena();
    double* d_t = ar.alloc<double>(t.size());
    double* d_q = ar.alloc<double>(n);
    double* d_v = ar.alloc<double>(n);
    double* d_d = ar.alloc<double>(n);
    dev.upload(d_t, t.values().data(), t.size() * sizeof(double));
    dev.upload(d_q, q, n * sizeof(double));
    const RadialTableView view{d_t, 1.0 / t.dq(), t.size(), t.parity()};
    parallel_for(dev, n, [=] __device__(i64 i) { d_v[i] = table_eval(view, d_q[i], d_d + i); });
    dev.download(val, d_v, n * sizeof(double));
    dev.download(deriv, d_d, n * sizeof(double));
  });
}

}  // extern "C"
