// Layer 5 (api): the C interface of the system object.
#include <algorithm>
#include "api/guard.hpp"
#include "api/streamed_memory.hpp"
#include "api/system.hpp"
#include "api/system_tenxc.hpp"
#include "api/periodic_tenxc_v4.hpp"
#include "core/gpu_api.hpp"
#include "operators/periodic_rvv10.hpp"
#include "loupdft.h"

using namespace ldft;

struct ldft_system {
  System sys;
};

namespace {

void export_exchange(const ExxResult& r, double* values, int* counts) {
  values[0] = r.e_x;
  values[1] = r.e_x_lr;
  values[2] = r.e_x_sr;
  values[3] = r.chi;
  values[4] = r.chi_lr;
  values[5] = r.chi_sr;
  values[6] = r.gap;
  counts[0] = r.nocc;
  counts[1] = r.nk;
  counts[2] = r.fft_batch;
}

// A system bound to a GPU (its params.gpus; several GPUs: rank 0's) runs every call with that GPU current,
// and leaves the caller's current device as it was. Without a GPU list nothing is touched.
class OnHomeGpu {
 public:
  explicit OnHomeGpu(const System& sys) {
    if (sys.params.gpus.empty()) return;
    const int home = sys.home_gpu();
    if (home < 0) return;
    LDFT_CUDA(gpuGetDevice(&prev_));
    if (prev_ == home) return;
    int count;
    LDFT_CUDA(gpuGetDeviceCount(&count));
    LDFT_REQUIRE(home < count, "gpus: invalid GPU ordinal " << home);
    LDFT_CUDA(gpuSetDevice(home));
    set_ = true;
  }
  ~OnHomeGpu() {
    if (set_) (void)gpuSetDevice(prev_);
  }
  OnHomeGpu(const OnHomeGpu&) = delete;
  OnHomeGpu& operator=(const OnHomeGpu&) = delete;

 private:
  int prev_ = 0;
  bool set_ = false;
};

template <class F>
int guarded_on(ldft_system* s, F&& f, bool committing = false) noexcept {
  // Before commit all setters are host-only, even those following gpus/ngpu.
  if (!committing && !s->sys.committed()) return guarded(f);
  return guarded([&] {
    OnHomeGpu on(s->sys);
    f();
  });
}

template <class F>
int guarded_on(const ldft_system* s, F&& f) noexcept {
  return guarded([&] {
    OnHomeGpu on(s->sys);
    f();
  });
}

}  // namespace

extern "C" {

ldft_system* ldft_system_new(void) {
  ldft_system* s = nullptr;
  guarded([&] { s = new ldft_system(); });
  return s;
}

void ldft_system_free(ldft_system* s) {
  if (!s) return;
  if (!s->sys.dev) {
    delete s;
    return;
  }
  int prev = 0;
  const bool restore = !s->sys.params.gpus.empty() && gpuGetDevice(&prev) == gpuSuccess &&
                       prev != s->sys.dev->id() && gpuSetDevice(s->sys.dev->id()) == gpuSuccess;
  delete s;
  if (restore) (void)gpuSetDevice(prev);
}

int ldft_system_set_cell(ldft_system* s, const double* cell) {
  return guarded_on(s, [&] {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) s->sys.cell.m[i][j] = cell[3 * i + j];
    s->sys.have_cell = true;
  });
}

int ldft_system_add_species(ldft_system* s, const char* upf_path) {
  return guarded_on(s, [&] { s->sys.species.push_back(Species::from_upf(upf_path)); });
}

int ldft_system_set_atoms(ldft_system* s, int natoms, const int* species, const double* frac) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(natoms > 0, "natoms must be positive");
    s->sys.atom_species.assign(species, species + natoms);
    s->sys.atom_frac.resize(natoms);
    for (int a = 0; a < natoms; ++a) s->sys.atom_frac[a] = {{frac[3 * a], frac[3 * a + 1], frac[3 * a + 2]}};
  });
}

int ldft_system_set_kpoints(ldft_system* s, int nk, const double* kfrac, const double* weights) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(nk > 0, "nk must be positive");
    s->sys.kfrac.resize(nk);
    for (int k = 0; k < nk; ++k) s->sys.kfrac[k] = {{kfrac[3 * k], kfrac[3 * k + 1], kfrac[3 * k + 2]}};
    s->sys.kweight.assign(weights, weights + nk);
  });
}

int ldft_system_set_d(ldft_system* s, const char* key, double v) {
  return guarded_on(s, [&] { s->sys.set_d(key, v); });
}
int ldft_system_set_i(ldft_system* s, const char* key, int v) {
  return guarded_on(s, [&] { s->sys.set_i(key, v); });
}
int ldft_system_set_s(ldft_system* s, const char* key, const char* v) {
  return guarded_on(s, [&] { s->sys.set_s(key, v); });
}
int ldft_system_streamed_memory(const ldft_system* s, int rank, ldft_streamed_plan* plan) {
  return guarded([&] {
    LDFT_REQUIRE(s && plan && !s->sys.committed(), "preflight requires an uncommitted system and an output");
    LDFT_REQUIRE(s->sys.params.eigensolver == "streamed", "preflight requires eigensolver='streamed'");
    const auto gpus = parse_gpu_list(s->sys.params.gpus);
    const int nranks = gpus.empty() ? 1 : static_cast<int>(gpus.size());
    LDFT_REQUIRE(rank >= 0 && rank < nranks, "invalid preflight rank");
    System local;
    local.copy_inputs(s->sys);
    local.prepare_basis(rank, nranks);
    *plan = streamed_memory_plan(local);
    plan->ngpu = nranks;
    plan->gpu = gpus.empty() ? -1 : gpus[rank];
  });
}
int ldft_streamed_memory_for_shape(const ldft_streamed_shape* shape, const int* atom_species,
                                   const int* projectors, const int* hubbard, ldft_streamed_plan* plan) {
  return guarded([&] {
    LDFT_REQUIRE(shape && atom_species && projectors && hubbard && plan, "missing streamed memory inputs");
    *plan = streamed_memory_plan(*shape, atom_species, projectors, hubbard);
  });
}
int ldft_system_commit(ldft_system* s) {
  return guarded_on(s, [&] { s->sys.commit(); }, true);
}
int ldft_system_get_i(const ldft_system* s, const char* key, int64_t* v) {
  return guarded_on(s, [&] { *v = s->sys.get_i(key); });
}
int ldft_system_get_d(const ldft_system* s, const char* key, double* v) {
  return guarded_on(s, [&] { *v = s->sys.get_d(key); });
}
int ldft_system_get_array(const ldft_system* s, const char* name, int index, void* buf, int64_t bytes) {
  return guarded_on(s, [&] { s->sys.get_array(name, index, buf, bytes); });
}

}  // extern "C"

extern "C" int ldft_system_set_basis_cell(ldft_system* s, const double* cell) {
  return guarded_on(s, [&] {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) s->sys.basis_cell.m[i][j] = cell[3 * i + j];
    s->sys.have_basis_cell = true;
  });
}

extern "C" int ldft_system_set_kmesh(ldft_system* s, const int* n, const int* shift, int use_symmetry) {
  return guarded_on(s, [&] {
    for (int i = 0; i < 3; ++i) {
      s->sys.kmesh[i] = n[i];
      s->sys.kshift[i] = shift ? shift[i] : 0;
    }
    s->sys.have_kmesh = true;
    s->sys.use_symmetry = use_symmetry != 0;
  });
}

extern "C" const char* ldft_system_profile(ldft_system* s) {
  const char* text = "";
  guarded_on(s, [&] { text = s->sys.profile_report().c_str(); });
  return text;
}

extern "C" int ldft_system_exx(ldft_system* s, double omega, double* values, int* counts) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(values && counts, "EXX: missing output buffers");
    export_exchange(periodic_exx(s->sys, omega), values, counts);
  });
}

extern "C" int ldft_system_tenxc_base(ldft_system* s, double* values, int* counts) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(values && counts, "TenXC base: missing output buffers");
    const auto r = periodic_tenxc_base(s->sys);
    export_exchange(r.exx, values, counts);
    values[7] = r.e_x_sr_semilocal;
    values[8] = r.e_c_sr_semilocal;
    values[9] = r.e_base;
  });
}

extern "C" int ldft_system_tenxc(ldft_system* s, int orbital_space, int ncore, int max_iter,
                                 double etol, double gtol, double* values, int* counts) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(values && counts, "TenXC: missing output buffers");
    LDFT_REQUIRE(orbital_space == 0 || orbital_space == 1, "TenXC: orbital_space must be 0 (pw) or 1 (bands)");
    const auto r = periodic_tenxc(s->sys, orbital_space == 1, ncore, max_iter, etol, gtol);
    std::copy(r.values.begin(), r.values.end(), values);
    std::copy(r.counts.begin(), r.counts.end(), counts);
  });
}

extern "C" int ldft_system_rvv10(ldft_system* s, double b, double c, double* energy) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(energy != nullptr, "rVV10: missing output buffer");
    const auto& sys = s->sys;
    LDFT_REQUIRE(sys.committed() && sys.last_scf.converged && std::isfinite(sys.last_scf.energy),
                 "rVV10: need a converged SCF density");
    LDFT_REQUIRE(!sys.comm && !sys.kwindows, "rVV10: single GPU required");
    *energy = periodic_rvv10_energy(*sys.dev, *sys.grid, sys.scf_driver->rho(), sys.params.nspin, b, c, nullptr);
  });
}

extern "C" int ldft_system_tenxc_v4(ldft_system* s, int orbital_space, int ncore, int max_iter,
                                    double etol, double gtol, double omega, int sr_x, int sr_c,
                                    double a_lr_scf, double a_sr_scf, double a_sr, double c_sr_c, double vtau_floor,
                                    double vv10_scale, double vv10_b, double vv10_c,
                                    int nomega, double pcut_sigma, int ddh_max_iter, double ddh_init_alpha, int flags,
                                    double* values, int* counts) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(values && counts, "TenXC v4: missing output buffers");
    TenXcV4Options opt{};
    opt.orbital_space = orbital_space;
    opt.ncore = ncore;
    opt.max_iter = max_iter;
    opt.etol = etol;
    opt.gtol = gtol;
    opt.omega = omega;
    opt.sr_x = sr_x;
    opt.sr_c = sr_c;
    opt.a_lr_scf = a_lr_scf;
    opt.a_sr_scf = a_sr_scf;
    opt.a_sr = a_sr;
    opt.c_sr_c = c_sr_c;
    opt.vtau_floor = vtau_floor;
    opt.vv10_scale = vv10_scale;
    opt.vv10_b = vv10_b;
    opt.vv10_c = vv10_c;
    opt.nomega = nomega;
    opt.pcut_sigma = pcut_sigma;
    opt.ddh_max_iter = ddh_max_iter;
    opt.ddh_init_alpha = ddh_init_alpha;
    opt.include_head_wings = (flags & 1) != 0;
    opt.include_exx_velocity = (flags & 2) != 0;
    opt.include_exx_quadrupole = (flags & 4) != 0;
    opt.ddh_escape_false_metal = (flags & 8) != 0;
    const auto r = periodic_tenxc_v4(s->sys, opt);
    std::copy(r.values.begin(), r.values.end(), values);
    std::copy(r.counts.begin(), r.counts.end(), counts);
  });
}

extern "C" int ldft_system_tenxc_v6(ldft_system* s, int orbital_space, int ncore, int max_iter,
                                    double etol, double gtol, double omega, int sr_x, int sr_c,
                                    double a_lr_scf, double a_sr_scf, double a_sr, double c_sr_c, double vtau_floor,
                                    double vv10_scale, double vv10_b, double vv10_c,
                                    int nomega, double pcut_sigma, int ddh_max_iter, double ddh_init_alpha, int flags,
                                    int xring_mode, int nomega_xring, double xring_lr_tol, int rse_mode, int xring_flags,
                                    int n_response_gpus, const int* response_gpus,
                                    double* values, int* counts) {
  return guarded_on(s, [&] {
    LDFT_REQUIRE(values && counts, "TenXC v6: missing output buffers");
    LDFT_REQUIRE(n_response_gpus >= 0 && (n_response_gpus == 0 || response_gpus != nullptr),
                 "TenXC v6: invalid response_gpus buffer");
    TenXcV4Options opt{};
    opt.orbital_space = orbital_space;
    opt.ncore = ncore;
    opt.max_iter = max_iter;
    opt.etol = etol;
    opt.gtol = gtol;
    opt.omega = omega;
    opt.sr_x = sr_x;
    opt.sr_c = sr_c;
    opt.a_lr_scf = a_lr_scf;
    opt.a_sr_scf = a_sr_scf;
    opt.a_sr = a_sr;
    opt.c_sr_c = c_sr_c;
    opt.vtau_floor = vtau_floor;
    opt.vv10_scale = vv10_scale;
    opt.vv10_b = vv10_b;
    opt.vv10_c = vv10_c;
    opt.nomega = nomega;
    opt.pcut_sigma = pcut_sigma;
    opt.ddh_max_iter = ddh_max_iter;
    opt.ddh_init_alpha = ddh_init_alpha;
    opt.include_head_wings = (flags & 1) != 0;
    opt.include_exx_velocity = (flags & 2) != 0;
    opt.include_exx_quadrupole = (flags & 4) != 0;
    opt.ddh_escape_false_metal = (flags & 8) != 0;
    opt.xring_mode = xring_mode;
    opt.nomega_xring = nomega_xring;
    opt.xring_lr_tol = xring_lr_tol;
    opt.rse_mode = rse_mode;
    opt.xring_use_ibz = (xring_flags & 1) != 0;
    opt.xring_fp64 = (xring_flags & 2) != 0;
    opt.xring_order = (xring_flags >> 2) & 3;
    if (n_response_gpus > 0) opt.response_gpus.assign(response_gpus, response_gpus + n_response_gpus);
    const auto r = periodic_tenxc_v6(s->sys, opt);
    std::copy(r.values.begin(), r.values.end(), values);
    std::copy(r.counts.begin(), r.counts.end(), counts);
  });
}

extern "C" int ldft_system_forces(ldft_system* s) {
  return guarded_on(s, [&] { s->sys.forces_and_stress(); });
}

extern "C" int ldft_system_derivatives(ldft_system* s, int forces, int stress) {
  return guarded_on(s, [&] { s->sys.derivatives(forces != 0, stress != 0); });
}

extern "C" int ldft_system_nmr(ldft_system* s, double q, const char* projector, double cg_tol, int time_reversal,
                               double eig_tol) {
  return guarded_on(s, [&] {
    ldft::NmrOptions o;
    o.q = q;
    o.projector = projector;
    o.cg_tol = cg_tol;
    o.time_reversal = time_reversal != 0;
    if (eig_tol > 0.0) o.eig_tol = eig_tol;
    s->sys.nmr(o);
  });
}

extern "C" int ldft_system_set_positions(ldft_system* s, const double* frac) {
  return guarded_on(s, [&] {
    std::vector<ldft::Vec3> f(s->sys.natoms());
    for (std::size_t a = 0; a < f.size(); ++a) f[a] = {{frac[3 * a], frac[3 * a + 1], frac[3 * a + 2]}};
    s->sys.set_positions(f);
  });
}

extern "C" int ldft_system_adopt(ldft_system* s, ldft_system* source) {
  return guarded_on(s, [&] { s->sys.adopt(source->sys); });
}

extern "C" int ldft_system_label_packed(ldft_system* s, int nframes, const double* frac, int want_forces,
                                         double* energy, double* forces, int* converged, int* iterations) {
  return guarded_on(s, [&] {
    const int nat = s->sys.natoms();
    std::vector<std::vector<ldft::Vec3>> fr(nframes, std::vector<ldft::Vec3>(nat));
    for (int f = 0; f < nframes; ++f)
      for (int a = 0; a < nat; ++a) {
        const double* x = frac + (static_cast<std::size_t>(f) * nat + a) * 3;
        fr[f][a] = {{x[0], x[1], x[2]}};
      }
    const auto out = s->sys.label_packed(fr, want_forces != 0);
    for (int f = 0; f < nframes; ++f) {
      energy[f] = out[f].energy;
      converged[f] = out[f].converged ? 1 : 0;
      iterations[f] = out[f].iterations;
      if (forces && want_forces)
        for (int a = 0; a < nat; ++a)
          for (int d = 0; d < 3; ++d)
            forces[(static_cast<std::size_t>(f) * nat + a) * 3 + d] = out[f].forces.empty() ? 0.0 : out[f].forces[a][d];
    }
  });
}

extern "C" int ldft_system_scf(ldft_system* s) {
  return guarded_on(s, [&] { s->sys.scf(); });
}

extern "C" int ldft_system_test_op(ldft_system* s, const char* op, const void* in, int64_t in_bytes, void* out,
                                   int64_t out_bytes) {
  return guarded_on(s, [&] { s->sys.test_op(op, in, in_bytes, out, out_bytes); });
}
