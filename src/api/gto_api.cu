// Layer 5 (api): the native Gaussian-basis engine's C interface (PLAN.md section 14; include/loupdft_gto.h).
#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <vector>

#include "core/gpu_api.hpp"
#include "api/guard.hpp"
#include "core/device.hpp"
#include "loupdft_gto.h"
#include "operators/gto_arena_guard.hpp"
#include "operators/gto_df.hpp"
#include "operators/gto_window_response.cuh"
#include "operators/gto_ldf.hpp"
#include "operators/gto_grid.hpp"
#include "operators/xc_sr_v7.hpp"
#include "operators/gto_snk.hpp"
#include "operators/gto_rpa.hpp"
#include "operators/gto_dyson_rpa.hpp"
#include "operators/gto_v7_nmr.hpp"
#include "operators/gto_thc.hpp"
#include "operators/gto_rpa_thc.hpp"
#include "operators/gto_rpa_nmr.hpp"
#include "operators/gto_rpa_grad.hpp"
#include "operators/gto_mgpu.hpp"
#include "operators/gto_scf.hpp"
#include "operators/gto_cphf.hpp"
#include "operators/gto_magnetic.hpp"
#include "numerics/blas.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/dense_solver.hpp"
#include "core/arena.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>

using namespace ldft;

struct ldft_gto {
  // A window K borrows the entire immutable Coulomb pack and its device arena.
  // Keep the owner alive even when a caller explicitly closes J before K.
  std::atomic<int> references{1};
  ldft_gto* window_owner = nullptr;
  bool window_source = false;
  int ordinal = -1;
  int grid_points = 0, cosx_points = 0;
  std::unique_ptr<Device, Device::ReleaseTransient> dev;
  std::unique_ptr<gto::GtoDf> df;
  std::unique_ptr<gto::WindowResponse> window_response;
  std::unique_ptr<gto::GtoLdf> ldf;
  std::unique_ptr<gto::GtoGrid> grid;
  std::unique_ptr<gto::GtoSnK> snk;
  std::unique_ptr<gto::GtoMgpu> mgpu;
  std::unique_ptr<gto::GtoScf> scf;
  gto::GtoScf::Operators operators() const { return {mgpu.get(), df.get(), grid, snk}; }
  bool single = false;  // early SCF cycles: K and the XC product in FP32
  int xc_mode = 0;      // GtoGrid::set_mode
  double v72_x_sr2_scale = 0.0;  // TenXC v7.2 Design A: two-scale SR exchange delta
  double v72_omega_x2 = 0.0;     // TenXC v7.2 Design A: two-scale SR exchange omega_f
  int v72_mr_mode_xc = 0;        // TenXC v7.2/v8: 0=legacy v7 signed omega_hi, 3=ring_diff, 4=log_rpa
  double v72_mr_beta = 1.0;      // TenXC v8: universal Log-RPA screening parameter mr_beta > 0
  double v72_mr_eta = 0.0;       // TenXC v9: per-fit quartic coupling, including all response calls
  bool nmr_f32_int3c = false;    // optional FP32 3-center Coulomb / GIAO integrals
  bool nmr_f32_giao_xc = false;  // optional FP32 SGEMM contractions in vxc_giao / fxc_giao
  double nmr_v_rank_thr = 0.0;   // optional exact V_lo/V_hi eigenvalue rank cutoff (0 = full rank)
  gto::GtoXc xc_v7(double x, double c, double omega_x, double lo, double hi, double mr) const {
    LDFT_REQUIRE(v72_mr_mode_xc != gto::kV9MrLogRpa || (lo == 0.45 && hi == 2.60),
                 "gto_v9_xc: mr_eta requires omega_lo=0.45 and omega_hi=2.60");
    return {gto::kGtoSrR2ScanItyhV7, x, c, omega_x, lo, hi, mr, v72_x_sr2_scale, v72_omega_x2,
            v72_mr_mode_xc, v72_mr_beta, v72_mr_eta, window_source, nmr_f32_giao_xc};
  }
  gto::HostBasis orb;  // Cartesian offsets set
  double* d_mat = nullptr;  // nao x nao scratch (persistent)
  double* d_out = nullptr;
  gto::DysonV7Result last_v7{};
};

struct ldft_gto_thc {
  int ordinal = -1;
  std::unique_ptr<gto::GtoThc> thc;
};

namespace {

struct OnGpu {
  int prev = -1;
  explicit OnGpu(int gpu) {
    if (gpu < 0) return;
    int current;
    LDFT_CUDA(gpuGetDevice(&current));
    if (current == gpu) return;
    int count;
    LDFT_CUDA(gpuGetDeviceCount(&count));
    LDFT_REQUIRE(gpu < count, "gto: invalid GPU ordinal " << gpu);
    LDFT_CUDA(gpuSetDevice(gpu));
    prev = current;
  }
  ~OnGpu() {
    if (prev >= 0) (void)gpuSetDevice(prev);
  }
};

template <bool allow_window = false, class F>
int guarded_on(ldft_gto* g, F&& f) noexcept {
  return ldft::guarded([&] {
    LDFT_REQUIRE(g, "gto: handle is closed");
    if constexpr (!allow_window)
      LDFT_REQUIRE(!g->window_owner, "gto: K-only shared window view does not support this operation");
    OnGpu bind(g->ordinal);
    f();
  });
}

// A window source owns the shared pack and rotated map, even between K views.
template <class F>
int guarded_fit_build(ldft_gto* g, F&& f) noexcept {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->window_source, "gto: cannot rebuild an immutable window source");
    f();
  });
}

template <class F>
int guarded_thc(ldft_gto_thc* t, F&& f) noexcept {
  return ldft::guarded([&] {
    LDFT_REQUIRE(t && t->thc, "gto_thc: null THC handle");
    OnGpu bind(t->ordinal);
    f();
  });
}

struct LocalRpaDist {
  std::vector<int> layout;
  std::vector<double> compute;
  gto::RpaDistribution dist{};
  const gto::RpaDistribution* ptr = nullptr;

  void init(int dev_id, int nranks, const int* gpus, const char* tag) {
    LDFT_REQUIRE(nranks >= 0, tag << ": negative nranks");
    if (nranks == 0 || !gpus) {
      LDFT_REQUIRE(nranks == 0, tag << ": nranks > 0 requires non-null gpus array");
      return;
    }
    if (nranks == 1) {
      LDFT_REQUIRE(gpus[0] == dev_id, tag << ": dist root must match handle GPU");
      return;
    }
    layout.resize(static_cast<std::size_t>(4) * nranks, 0);
    compute.resize(static_cast<std::size_t>(nranks), 0.0);
    dist = gto::RpaDistribution{nranks, gpus, layout.data(), compute.data()};
    ptr = &dist;
  }
};

gto::HostBasis host_basis(int nshell, const int* si, const double* sd, const double* exps, const double* coefs,
                          const double* c2s, int nsph, bool angular_blocks = false) {
  gto::HostBasis h;
  h.shells.reserve(nshell);
  int np = 0;
  for (int s = 0; s < nshell; ++s) {
    gto::Shell x{};
    x.l = si[3 * s];
    x.nprim = si[3 * s + 1];
    x.prim = si[3 * s + 2];
    for (int k = 0; k < 3; ++k) x.center[k] = sd[4 * s + k];
    x.fac = sd[4 * s + 3];
    np = std::max(np, x.prim + x.nprim);
    h.shells.push_back(x);
  }
  h.exps.assign(exps, exps + np);
  h.coefs.assign(coefs, coefs + np);
  h.set_transform(c2s, nsph, angular_blocks);
  return h;
}

ldft_gto* create_fit(gto::HostBasis orb, gto::HostBasis aux, std::vector<int> ids, double arena_gib,
                     double omega, bool local = false, double rdom = 0, double pair_cut = 0, double lindep = 0) {
  OnGpu bind(ids.size() == 1 ? ids.front() : -1);
  auto g = std::make_unique<ldft_gto>();
  g->orb = std::move(orb);
  if (ids.size() > 1) {
    LDFT_REQUIRE(!local, "gto: multi-GPU requires dense DF");
    g->mgpu = std::make_unique<gto::GtoMgpu>(std::move(ids), g->orb, std::move(aux), arena_gib, omega);
    g->ordinal = g->mgpu->root_device().id();
    return g.release();
  }
  g->dev.reset(Device::acquire(static_cast<std::size_t>(arena_gib * (1ULL << 30)), true));
  g->ordinal = g->dev->id();
  if (const char* emu = std::getenv("LOUPDFT_GTO_GEMM_EMU")) {
    int mode = 0, bits = 0;
    std::sscanf(emu, "%d,%d", &mode, &bits);
    g->dev->set_gemm_emulation(mode, bits);
    if (mode == 3) g->dev->calibrate_gemm_emulation();
  }
  if (local) {
    LDFT_REQUIRE(omega == 0.0, "gto: local DF requires full Coulomb");
    g->ldf = std::make_unique<gto::GtoLdf>(*g->dev, g->orb, std::move(aux),
        rdom > 0 ? rdom : gto::GtoLdf::kDefaultRdomBohr, pair_cut > 0 ? pair_cut : gto::GtoLdf::kDefaultPairCut,
        lindep > 0 ? lindep : gto::GtoLdf::kDefaultLindep);
  } else {
    g->df = std::make_unique<gto::GtoDf>(*g->dev, g->orb, std::move(aux), omega);
  }
  const i64 nn = i64(g->orb.nsph) * g->orb.nsph;
  g->d_mat = g->dev->arena().alloc<double>(nn);
  g->d_out = g->dev->arena().alloc<double>(nn);
  return g.release();
}

}  // namespace

extern "C" {

int ldft_gto_create_blocks(int nshell, const int* si, const double* sd, const double* e, const double* c,
                           const double* blocks, int nao, int nauxshell, const int* ai, const double* ad,
                           const double* ae, const double* ac, const double* aux_blocks, int naux,
                           const char* gpus, double arena_gib, double omega, int local, double rdom_bohr,
                           double pair_cut, double lindep, ldft_gto** out) {
  return ldft::guarded([&] {
    *out = create_fit(host_basis(nshell, si, sd, e, c, blocks, nao, true),
                      host_basis(nauxshell, ai, ad, ae, ac, aux_blocks, naux, true),
                      parse_gpu_list(gpus ? gpus : ""), arena_gib, omega, local != 0, rdom_bohr, pair_cut, lindep);
  });
}

int ldft_gto_create_rs(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                       const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                       const double* aux_dbl, const double* aux_exps, const double* aux_coefs, const double* aux_c2s,
                       int naux, double omega, double arena_gib, ldft_gto** out) {
  return ldft_gto_create_rs_on(-1, nshell, shell_int, shell_dbl, exps, coefs, c2s, nao, nauxshell, aux_int, aux_dbl,
                               aux_exps, aux_coefs, aux_c2s, naux, omega, arena_gib, out);
}

int ldft_gto_create_rs_on(int gpu, int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                          const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                          const double* aux_dbl, const double* aux_exps, const double* aux_coefs, const double* aux_c2s,
                          int naux, double omega, double arena_gib, ldft_gto** out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(gpu >= -1, "gto: invalid GPU ordinal");
    *out = create_fit(host_basis(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao),
                      host_basis(nauxshell, aux_int, aux_dbl, aux_exps, aux_coefs, aux_c2s, naux),
                      {gpu}, arena_gib, omega);
  });
}

int ldft_gto_create_local(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                          const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                          const double* aux_dbl, const double* aux_exps, const double* aux_coefs,
                          const double* aux_c2s, int naux, double arena_gib, double rdom_bohr, double pair_cut,
                          double lindep, ldft_gto** out) {
  return ldft::guarded([&] {
    *out = create_fit(host_basis(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao),
                      host_basis(nauxshell, aux_int, aux_dbl, aux_exps, aux_coefs, aux_c2s, naux),
                      {}, arena_gib, 0.0, true, rdom_bohr, pair_cut, lindep);
  });
}

int ldft_gto_create(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                    const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                    const double* aux_dbl, const double* aux_exps, const double* aux_coefs, const double* aux_c2s,
                    int naux, double arena_gib, ldft_gto** out) {
  return ldft_gto_create_rs(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao, nauxshell, aux_int, aux_dbl, aux_exps,
                            aux_coefs, aux_c2s, naux, 0.0, arena_gib, out);
}

int ldft_gto_create_mgpu(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                         const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                         const double* aux_dbl, const double* aux_exps, const double* aux_coefs,
                         const double* aux_c2s, int naux, double arena_gib, const char* gpus, ldft_gto** out) {
  return ldft::guarded([&] {
    auto ids = parse_gpu_list(gpus ? gpus : "");
    LDFT_REQUIRE(ids.size() >= 2, "GtoMgpu requires at least 2 GPUs");
    *out = create_fit(host_basis(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao),
                      host_basis(nauxshell, aux_int, aux_dbl, aux_exps, aux_coefs, aux_c2s, naux),
                      std::move(ids), arena_gib, 0.0);
  });
}

int ldft_gto_mgpu_backend(ldft_gto* g, char* buf, int n) {
  return guarded_on(g, [&] {
    const std::string s = g->mgpu ? g->mgpu->backend() : "single";
    if (buf && n > 0) std::snprintf(buf, static_cast<std::size_t>(n), "%s", s.c_str());
  });
}

int ldft_gto_create_on(int gpu, int local, int nshell, const int* shell_int, const double* shell_dbl,
                       const double* exps, const double* coefs, const double* c2s, int nao, int nauxshell,
                       const int* aux_int, const double* aux_dbl, const double* aux_exps, const double* aux_coefs,
                       const double* aux_c2s, int naux, double arena_gib, double rdom_bohr, double pair_cut,
                       double lindep, ldft_gto** out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(gpu >= 0, "gto: invalid GPU ordinal");
    OnGpu bind(gpu);
    const int rc = local
        ? ldft_gto_create_local(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao, nauxshell, aux_int, aux_dbl,
                                aux_exps, aux_coefs, aux_c2s, naux, arena_gib, rdom_bohr, pair_cut, lindep, out)
        : ldft_gto_create(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao, nauxshell, aux_int, aux_dbl,
                          aux_exps, aux_coefs, aux_c2s, naux, arena_gib, out);
    if (rc) throw std::runtime_error(last_error());
  });
}

int ldft_gto_rank_layout(ldft_gto* g, int rank, int* gpu, int* fitted, int* raw, int* grid, int* cosx) {
  return ldft::guarded([&] {
    if (g->mgpu) return g->mgpu->rank_layout(rank, gpu, fitted, raw, grid, cosx);
    LDFT_REQUIRE(rank == 0, "gto: rank out of range");
    *gpu = g->dev->id();
    *fitted = g->df ? g->df->b_device_cols() : 0;
    *raw = g->df ? g->df->naux_raw() : g->ldf->naux();
    *grid = g->grid_points;
    *cosx = g->cosx_points;
  });
}

void ldft_gto_free(ldft_gto* g) {
  if (g) guarded_on<true>(g, [&] {
    if (--g->references != 0) return;
    auto* owner = g->window_owner;
    auto drop_owner = [](ldft_gto* j) { if (--j->references == 0) delete j; };
    std::unique_ptr<ldft_gto, decltype(drop_owner)> keep(owner, drop_owner);
    std::unique_ptr<ldft_gto> view(g);
    if (owner) {
      // A raw API client can close K before explicitly dropping its lease.
      // Detach only this view's fields; a sibling may still be using J.
      g->df->window_fields(*owner->df, 0, 0);
      g->dev->sync();
    }
  });
}

int ldft_gto_metric(ldft_gto* g, double* out) {
  return guarded_on(g, [&] {
    if (g->mgpu) g->mgpu->metric(out);
    else if (g->df) g->df->metric(out);
    else {
      const std::vector<double> m = g->ldf->metric();
      std::copy(m.begin(), m.end(), out);
    }
  });
}

int ldft_gto_metric_cholesky(ldft_gto* g, double* out, double* w, double lindep, int* accepted) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->mgpu || g->df, "gto: device metric factorization requires dense DF");
    *accepted = g->mgpu ? g->mgpu->metric(out, w, lindep) : g->df->metric(out, w, lindep);
  });
}

int ldft_gto_build_cholesky(ldft_gto* g, double* out, double lindep, int* accepted) {
  return guarded_fit_build(g, [&] {
    LDFT_REQUIRE(g->mgpu || g->df, "gto: Cholesky build requires dense DF");
    *accepted = g->mgpu ? g->mgpu->build_cholesky(out, lindep) : g->df->build_cholesky(out, lindep);
  });
}

int ldft_gto_build_cholesky_giao(ldft_gto* g, double* out, double lindep, int* accepted, int* prepared) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->mgpu, "gto: fused GIAO fit requires distributed DF");
    *prepared = 0;
    *accepted = g->mgpu->build_cholesky(out, lindep, prepared);
  });
}

int ldft_gto_build_df(ldft_gto* g, const double* w) {
  return guarded_fit_build(g, [&] {
    LDFT_REQUIRE(w, "gto: missing fitting matrix");
    if (g->mgpu) return g->mgpu->build(w);
    LDFT_REQUIRE(g->df, "gto: ldft_gto_build_df called on local DF handle");
    g->df->build(w, g->df->naux_raw());
  });
}

int ldft_gto_build_ldf(ldft_gto* g, const double* w, const double* m) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->ldf, "gto: ldft_gto_build_ldf called on dense DF handle");
    const int n = g->ldf->naux();
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    g->ldf->build(std::vector<double>(w, w + nn), std::vector<double>(m, m + nn));
  });
}

int ldft_gto_fit_bytes(ldft_gto* g, unsigned long long* sparse_bytes, unsigned long long* dense_bytes) {
  return guarded_on<true>(g, [&] {
    if (g->mgpu) {
      *dense_bytes = static_cast<unsigned long long>(g->mgpu->npair()) * g->mgpu->naux() * sizeof(double);
      *sparse_bytes = g->mgpu->stored_fit_bytes();
    } else if (g->ldf) {
      *sparse_bytes = static_cast<unsigned long long>(g->ldf->sparse_bytes());
      *dense_bytes = static_cast<unsigned long long>(g->ldf->dense_bytes());
    } else {
      *dense_bytes = static_cast<unsigned long long>(g->df->npair()) * g->df->naux() * sizeof(double);
      *sparse_bytes = g->df->stored_fit_bytes();
    }
  });
}

int ldft_gto_arena_stats(ldft_gto* g, unsigned long long* used, unsigned long long* high_water,
                         unsigned long long* capacity) {
  return guarded_on<true>(g, [&] {
    const Arena& ar = g->mgpu ? g->mgpu->root_device().arena() : g->dev->arena();
    if (used) *used = static_cast<unsigned long long>(ar.used());
    if (high_water) *high_water = static_cast<unsigned long long>(ar.high_water());
    if (capacity) *capacity = static_cast<unsigned long long>(ar.capacity());
  });
}

int ldft_gto_arena_reset_high_water(ldft_gto* g) {
  return guarded_on<true>(g, [&] {
    Arena& ar = g->mgpu ? g->mgpu->root_device().arena() : g->dev->arena();
    ar.reset_high_water();
  });
}

int ldft_gto_build_exchange(ldft_gto* x, ldft_gto* j, double a, double cutoff, double tol, double* stats) {
  return guarded_fit_build(x, [&] {
    LDFT_REQUIRE(j && j->df && !j->window_owner && x->df && x->ordinal == j->ordinal && stats,
                 "gto: combined exchange requires two dense fits on the same GPU");
    x->df->build_exchange(*j->df, a, cutoff, tol, stats);
  });
}

int ldft_gto_build_window(ldft_gto* j, double a, double delta, double omega_x, double omega_f, double* w, double* scale) {
  return guarded_fit_build(j, [&] {
    LDFT_REQUIRE(j->df && !j->mgpu && w && scale, "gto: window requires a single dense Coulomb fit");
    j->df->build_window(a, delta, omega_x, omega_f, w, scale);
    j->window_source = true;
  });
}

int ldft_gto_window_view(ldft_gto* x, ldft_gto* j, const double* scale) {
  return guarded_fit_build(x, [&] {
    LDFT_REQUIRE(j && j != x && j->window_source && x->df && x->ordinal == j->ordinal && scale,
                 "gto: window exchange requires a window Coulomb fit on the same GPU");
    x->df->window_view(*j->df, scale);
    ++j->references;
    x->window_owner = j;
  });
}

int ldft_gto_window_fields(ldft_gto* x, int no, int* result) {
  return guarded_on<true>(x, [&] {
    LDFT_REQUIRE(x->window_owner && result && no >= 0 && no < x->df->nao(),
                 "gto: London fields require a common-window K view and valid occupation");
    auto& j = *x->window_owner;
    *result = x->df->window_fields(*j.df, no, no && j.grid ? j.grid->fxc_inner_bytes(no) : 0);
  });
}

int ldft_gto_window_response(ldft_gto* x, int no, int nv, const double* co, const double* cv, int* ready) {
  return guarded_on<true>(x, [&] {
    LDFT_REQUIRE(x->window_owner && ready, "gto: correction blocks require a common-window K view");
    x->window_response.reset();
    *ready = 0;
    if (!no) return;
    auto cache = std::make_unique<gto::WindowResponse>();
    const auto& grid = x->window_owner->grid;
    if (cache->prepare(*x->df, no, nv, co, cv, grid ? grid->fxc_inner_bytes(no) : 0)) {
      x->window_response = std::move(cache);
      *ready = 1;
    }
  });
}

int ldft_gto_window_product(ldft_gto* x, int nvo, int nset, int real, const float* u, float* out) {
  return guarded_on<true>(x, [&] {
    LDFT_REQUIRE(x->window_response, "gto: exchange response not prepared");
    x->window_response->apply(*x->df, nvo, nset, real != 0, u, out);
  });
}

int ldft_gto_build_df_compressed(ldft_gto* g, const double* w, int naux_eff) {
  return guarded_fit_build(g, [&] {
    if (g->mgpu) {
      LDFT_REQUIRE(naux_eff > 0 && naux_eff <= g->mgpu->naux_raw(), "gto: invalid compressed naux_eff " << naux_eff);
      g->mgpu->build(w, naux_eff);
      return;
    }
    LDFT_REQUIRE(g->df, "gto: compressed fitting requires dense DF");
    const int nr = g->df->naux_raw();
    LDFT_REQUIRE(naux_eff > 0 && naux_eff <= nr, "gto: invalid compressed naux_eff " << naux_eff);
    g->df->build(w, naux_eff);
  });
}

int ldft_gto_eigh(ldft_gto* g, int n, const double* f, const double* s, double* w, double* c) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->eigh(n, f, s, w, c);
      return;
    }
    Device& dev = *g->dev;
    ArenaScope sc(dev.arena());
    auto& ar = dev.arena();
    const i64 nn = static_cast<i64>(n) * n;
    double* a = ar.alloc<double>(nn);
    double* b = ar.alloc<double>(nn);
    double* dw = ar.alloc<double>(n);
    int* info = ar.alloc<int>(1);
    dev.upload(a, f, nn * sizeof(double));  // symmetric: row- and column-major alike
    dev.upload(b, s, nn * sizeof(double));
    const int lwork = dense_solver::sygvd_lower_lwork(dev, n, a, b, dw);
    double* work = ar.alloc<double>(lwork);
    dense_solver::sygvd_lower(dev, n, a, b, dw, work, lwork, info);
    int status = 0;
    dev.download(&status, info, sizeof(int));
    LDFT_REQUIRE(status == 0, "gto: generalized eigensolve failed: " << status);
    dev.download(w, dw, n * sizeof(double));
    dev.download(c, a, nn * sizeof(double));  // column-major eigenvectors
  });
}

int ldft_gto_scf_residual(ldft_gto* g, const double* f, const double* s, const double* co, int nocc, double* err) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->mgpu, "gto: rank-zero SCF residual requires multi-GPU DF");
    g->mgpu->scf_residual(f, s, co, nocc, err);
  });
}

int ldft_gto_scf_fits(ldft_gto* g, int nocc, int history, int exchange, int xc, int* fits) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(fits && (g->mgpu || g->df), "gto: SCF workspace query requires a dense fit");
    *fits = gto::GtoScf::fits(g->operators(), nocc, history, exchange != 0, xc != 0);
  });
}

int ldft_gto_scf_begin(ldft_gto* g, int nocc, int history, int xc, double xs, double cs, double hybrid, int cosx,
                       double enuc, const double* tolerances, const double* h, const double* s,
                       const double* guess, int ninit, int single) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->scf && (g->mgpu || (g->df && !g->df->direct())),
                 "gto: resident SCF requires an idle stored DF fit");
    LDFT_REQUIRE(g->mgpu || ((xc < 0 || g->grid) && (!cosx || g->snk)), "gto: SCF grid not initialized");
    LDFT_REQUIRE(xc >= -1 && xc <= gto::kGtoXcKindMax, "gto: invalid SCF functional");
    const gto::GtoScf::Thresholds tol{tolerances[0], tolerances[1], tolerances[2], tolerances[3]};
    auto state = std::make_unique<gto::GtoScf>(g->operators(), nocc, history, gto::GtoXc{xc, xs, cs}, hybrid,
                                                cosx != 0, enuc, tol, h, s);
    try {
      state->guess(guess, ninit, single != 0);
    } catch (...) {
      g->operators().set_single(false);
      throw;
    }
    g->scf = std::move(state);
  });
}

int ldft_gto_scf_evaluate(ldft_gto* g, int mode, int coarse, double* out) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->scf && mode >= 0 && mode <= 3, "gto: invalid SCF evaluation");
    g->scf->evaluate(static_cast<gto::GtoScf::Mode>(mode), coarse != 0, out);
  });
}

int ldft_gto_scf_advance(ldft_gto* g, int restart, int extrapolate, double damping, double shift) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->scf, "gto: SCF advance without an active solve");
    g->scf->advance(restart != 0, extrapolate != 0, damping, shift);
  });
}

int ldft_gto_scf_set_core(ldft_gto* g, const double* h) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->scf && h, "gto: SCF core update without an active solve");
    g->scf->set_core(h);
  });
}

int ldft_gto_scf_occupied(ldft_gto* g, double* c) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->scf && c, "gto: SCF orbitals without an active solve");
    g->scf->occupied(c);
  });
}

int ldft_gto_scf_canonicalize(ldft_gto* g) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->scf, "gto: SCF canonicalization without an active solve");
    g->scf->canonicalize();
  });
}

int ldft_gto_scf_occupied_fock(ldft_gto* g, double* fc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->scf && fc, "gto: SCF Fock matrix without an active solve");
    g->scf->occupied_fock(fc);
  });
}

int ldft_gto_scf_end(ldft_gto* g, double* eps, double* c, double* k_time) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->scf, "gto: SCF end without an active solve");
    auto state = std::move(g->scf);
    g->operators().set_xc_mode(0);
    g->operators().set_single(false);
    if (eps) state->finish(eps, c, k_time);
  });
}

int ldft_gto_coulomb_defer(ldft_gto* g, const double* d, int* deferred) {
  return guarded_on(g, [&] {
    *deferred = 0;
    if (g->ldf || g->mgpu) return;
    const i64 nn = static_cast<i64>(g->df->nao()) * g->df->nao();
    if (g->df->b_device_cols() >= g->df->naux()) return;
    g->dev->upload(g->d_mat, d, nn * sizeof(double));
    *deferred = g->df->coulomb_defer(g->d_mat) ? 1 : 0;
  });
}

int ldft_gto_coulomb_take(ldft_gto* g, double* j) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: coulomb_take not supported in local DF");
    const i64 nn = static_cast<i64>(g->df->nao()) * g->df->nao();
    g->df->coulomb_take(g->d_out);
    g->dev->download(j, g->d_out, nn * sizeof(double));
  });
}

int ldft_gto_coulomb(ldft_gto* g, const double* d, double* j) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->coulomb(d, j);
      return;
    }
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    g->dev->upload(g->d_mat, d, nn * sizeof(double));
    if (g->ldf) g->ldf->coulomb(g->d_mat, g->d_out);
    else g->df->coulomb(g->d_mat, g->d_out);
    g->dev->download(j, g->d_out, nn * sizeof(double));
  });
}

int ldft_gto_fit_coeffs(ldft_gto* g, const double* d, double* c_raw) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: fit_coeffs requires a single GPU");
    LDFT_REQUIRE(!g->df || !g->df->combined_exchange(), "gto: use the Coulomb fit for fitting coefficients");
    LDFT_REQUIRE(!g->df || g->df->naux() == g->df->naux_raw(), "gto: fit_coeffs requires uncompressed DF");
    const int n = g->orb.nsph;
    const int nau = g->ldf ? g->ldf->naux() : g->df->naux_raw();
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dc = g->dev->arena().alloc<double>(nau);
    g->dev->upload(g->d_mat, d, nn * sizeof(double));
    if (g->ldf) g->ldf->coulomb_fit_vec(g->d_mat, dc);
    else g->df->fit_coeffs_raw(g->d_mat, dc);
    g->dev->download(c_raw, dc, static_cast<std::size_t>(nau) * sizeof(double));
  });
}

int ldft_gto_aux_j_from_coeffs(ldft_gto* g, const double* c_raw, const double* c_w, double* j) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: aux_j_from_coeffs requires a single GPU");
    LDFT_REQUIRE(!g->df || !g->df->combined_exchange(), "gto: use the Coulomb fit for external coefficients");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    const int nau_raw = g->ldf ? g->ldf->naux() : g->df->naux_raw();
    const int nau_eff = g->ldf ? g->ldf->naux() : g->df->naux();
    ArenaScope sc(g->dev->arena());
    double* dcr = g->dev->arena().alloc<double>(nau_raw);
    g->dev->upload(dcr, c_raw, static_cast<std::size_t>(nau_raw) * sizeof(double));
    if (g->ldf) {
      g->ldf->coulomb_build_vec(dcr, g->d_out, 0.0, 1e-13);
    } else {
      double* dcw = nullptr;
      if (!g->df->direct()) {
        LDFT_REQUIRE(c_w != nullptr, "gto: aux_j_from_coeffs requires c_w for stored dense DF");
        dcw = g->dev->arena().alloc<double>(nau_eff);
        g->dev->upload(dcw, c_w, static_cast<std::size_t>(nau_eff) * sizeof(double));
      }
      g->df->aux_j_from_coeffs(dcr, dcw, g->d_out);
    }
    g->dev->download(j, g->d_out, nn * sizeof(double));
  });
}

int ldft_gto_set_b_device_cols(ldft_gto* g, int ndev) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto mgpu: B placement is fixed by the auxiliary partition");
    if (g->df) g->df->set_b_device_cols(ndev);
  });
}

int ldft_gto_exchange_local(ldft_gto* g, const double* l, int nocc, int ngroup, const int* noff, const int* nidx,
                            const int* ooff, double* k) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: localized exchange requires dense DF");
    const int n = g->df->nao();
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dl = g->dev->arena().alloc<double>(static_cast<i64>(n) * nocc);
    if (nocc > 0) g->dev->upload(dl, l, static_cast<i64>(n) * nocc * sizeof(double));
    std::vector<int> no(noff, noff + ngroup + 1), oo(ooff, ooff + ngroup + 1), ni(nidx, nidx + noff[ngroup]);
    g->df->exchange_local(dl, nocc, no, ni, oo, g->d_out);
    g->dev->download(k, g->d_out, nn * sizeof(double));
  });
}

int ldft_gto_set_work_host(ldft_gto* g, int on) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto mgpu: host work arrays are unsupported");
    if (g->ldf) g->ldf->set_work_host(on != 0);
    else g->df->set_work_host(on != 0);
  });
}

int ldft_gto_set_direct(ldft_gto* g, int on) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto mgpu: direct mode is unsupported");
    if (g->df) g->df->set_direct(on != 0);
  });
}

int ldft_gto_b_device_cols(ldft_gto* g, int* ndev) {
  return guarded_on<true>(g, [&] { *ndev = g->mgpu ? g->mgpu->naux() : (g->df ? g->df->b_device_cols() : 0); });
}

int ldft_gpu_mem_info(double* free_gib, double* total_gib) {
  return ldft_gpu_mem_info_on(-1, free_gib, total_gib);
}

int ldft_gpu_mem_info_on(int gpu, double* free_gib, double* total_gib) {
  return ldft::guarded([&] {
    OnGpu bind(gpu);
    std::size_t f = 0, t = 0;
    LDFT_CUDA(gpuMemGetInfo(&f, &t));
    *free_gib = f / 1073741824.0;
    *total_gib = t / 1073741824.0;
  });
}

int ldft_gto_set_exchange_single(ldft_gto* g, int on) {
  return guarded_on<true>(g, [&] {
    g->single = on != 0;
    if (g->mgpu) {
      g->mgpu->set_exchange_single(on != 0);
      return;
    }
    if (g->ldf) g->ldf->set_exchange_single(on != 0);
    else g->df->set_exchange_single(on != 0);
    if (g->snk) g->snk->set_single(on != 0);
  });
}

int ldft_gto_test_gemm(ldft_gto* g, int ta, int tb, int m, int n, int k, const double* a, int lda, const double* b,
                       int ldb, double* c, int ldc, int mode, int slices) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto mgpu: test_gemm requires a single GPU");
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    const i64 na = static_cast<i64>(lda) * (ta ? m : k), nb = static_cast<i64>(ldb) * (tb ? k : n),
              nc = static_cast<i64>(ldc) * n;
    double* da = ar.alloc<double>(na);
    double* db = ar.alloc<double>(nb);
    double* dc = ar.alloc<double>(nc);
    g->dev->upload(da, a, na * sizeof(double));
    g->dev->upload(db, b, nb * sizeof(double));
    g->dev->upload(dc, c, nc * sizeof(double));
    const char oa = ta ? 'T' : 'N', ob = tb ? 'T' : 'N';
    if (mode == 0) {
      gemm_batched(*g->dev, oa, ob, m, n, k, 1.0, da, lda, 0, db, ldb, 0, 0.5, dc, ldc, 0, 1);
    } else if (mode == 2) {
      gemm_f64(*g->dev, oa, ob, m, n, k, 1.0, da, lda, db, ldb, 0.5, dc, ldc);
    } else if (mode == 3 || mode == 4) {
      gemm_small_f64(*g->dev, oa, ob, m, n, k, -1.25, da, lda, db, ldb, mode == 3 ? 0.5 : 0.0, dc, ldc);
    } else {
      LDFT_REQUIRE(dgemm_ozaki(*g->dev, oa, ob, m, n, k, 1.0, da, lda, db, ldb, 0.5, dc, ldc, slices),
                   "ozaki product not done");
    }
    g->dev->download(c, dc, nc * sizeof(double));
  });
}

int ldft_gto_set_xc_mode(ldft_gto* g, int mode) {
  return guarded_on(g, [&] {
    g->xc_mode = mode;
    if (g->mgpu) g->mgpu->set_xc_mode(mode);
  });
}

int ldft_gto_set_j_mode(ldft_gto* g, int mode) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->ldf || mode == 0, "gto: incremental J requires local DF");
    if (g->ldf) g->ldf->set_j_mode(mode);
  });
}

int ldft_gto_set_exchange_right(ldft_gto* g, const double* y, int ncol) {
  return guarded_on<true>(g, [&] {
    if (g->mgpu) {
      g->mgpu->set_exchange_right(y, ncol);
      return;
    }
    const int n = g->orb.nsph;
    if (g->ldf) g->ldf->reserve_exchange_right(ncol);
    else g->df->reserve_exchange_right(ncol);
    ArenaScope sc(g->dev->arena());
    double* dy = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    if (g->ldf) g->ldf->set_exchange_right(dy, ncol);
    else g->df->set_exchange_right(dy, ncol);
  });
}

int ldft_gto_exchange_delta(ldft_gto* g, const double* x, double* k) {
  return guarded_on<true>(g, [&] {
    if (g->mgpu) {
      g->mgpu->exchange_right(x, 1, ldft::gto::GtoMgpu::RightOp::ScfDelta, k);
      return;
    }
    LDFT_REQUIRE(g->df && !g->df->direct() && g->df->exchange_right_cols() > 0,
                 "gto: exchange update requires a stored dense reference");
    const i64 n = g->orb.nsph, count = n * g->df->exchange_right_cols();
    ArenaScope sc(g->dev->arena());
    double* dx = g->dev->arena().alloc<double>(count);
    g->dev->upload(dx, x, count * sizeof(double));
    g->df->exchange_delta(dx, g->d_out);
    g->dev->download(k, g->d_out, n * n * sizeof(double));
  });
}

int ldft_gto_exchange_right(ldft_gto* g, const double* x, int nset, int anti, double* k) {
  return guarded_on<true>(g, [&] {
    if (g->mgpu) {
      using Op = ldft::gto::GtoMgpu::RightOp;
      g->mgpu->exchange_right(x, nset, anti ? Op::Antisymmetric : Op::Product, k);
      return;
    }
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    const int rcols = g->ldf ? g->ldf->exchange_right_cols() : g->df->exchange_right_cols();
    ArenaScope sc(g->dev->arena());
    const i64 nx = static_cast<i64>(n) * rcols * nset;
    double* dx = g->dev->arena().alloc<double>(nx);
    double* dk = g->dev->arena().alloc<double>(nn * nset);
    g->dev->upload(dx, x, nx * sizeof(double));
    if (g->ldf) g->ldf->exchange_right(dx, nset, dk, anti != 0);
    else g->df->exchange_right(dx, nset, dk, anti != 0);
    g->dev->download(k, dk, nn * nset * sizeof(double));
  });
}

int ldft_gto_exchange(ldft_gto* g, const double* x, const double* y, int ncol, double* k) {
  return guarded_on<true>(g, [&] {
    if (g->mgpu) {
      g->mgpu->exchange(x, y, ncol, k);
      return;
    }
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dx = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    double* dy = (x == y) ? dx : g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dy != dx) g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    g->dev->zero(g->d_out, nn * sizeof(double));
    if (g->ldf) g->ldf->exchange(dx, dy, ncol, g->d_out);
    else g->df->exchange(dx, dy, ncol, g->d_out);
    g->dev->download(k, g->d_out, nn * sizeof(double));
  });
}

int ldft_gto_grid_order(int npoints, const double* points, int ranks, int block, int* order) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(npoints > 0 && ranks > 0 && points && order, "gto: invalid grid order request");
    gto::grid_chunks(npoints, ranks, block, points, order);
  });
}

int ldft_gto_grid_weights(ldft_gto* g, int natm, const double* atoms, const double* radii, int npoints,
                          const double* points, const int* owner, double* weights) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(npoints > 0, "gto: empty Becke grid");
    if (g->mgpu) g->mgpu->grid_weights(natm, atoms, radii, npoints, points, owner, weights);
    else gto::becke_weights(*g->dev, natm, atoms, radii, npoints, points, owner, weights);
  });
}

int ldft_gto_set_grid(ldft_gto* g, int npoints, const double* points, const double* centres, int block) {
  return ldft_gto_set_grid_ordered(g, npoints, points, centres, block, nullptr);
}

int ldft_gto_set_grid_ordered(ldft_gto* g, int npoints, const double* points, const double* centres, int block,
                              const int* order) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(npoints > 0 && points && centres, "gto: invalid XC grid");
    const std::span<const double> pts(points, 4LL * npoints);
    if (order) {
      std::vector<char> seen(npoints);
      for (int i = 0; i < npoints; ++i) {
        const int j = order[i];
        LDFT_REQUIRE(j >= 0 && j < npoints && !seen[j], "gto: invalid grid permutation");
        seen[j] = 1;
      }
    }
    if (g->mgpu) {
      const int nao = g->orb.nsph;
      g->mgpu->set_grid(pts, std::vector<double>(centres, centres + 3LL * nao), block, order);
      return;
    }
    const int nao = g->orb.nsph;
    g->grid_points = npoints;
    g->grid.reset();
    const double* c2s = g->df ? g->df->orbital_c2s() : g->ldf->orbital_c2s();
    g->grid = std::make_unique<gto::GtoGrid>(*g->dev, g->orb.shells, g->orb.exps, g->orb.coefs, c2s, nao,
                                             std::vector<double>(centres, centres + 3LL * nao),
                                             pts, block, nullptr, order);
  });
}

static void require_screened_fit(const ldft_gto* g, double omega) {
  LDFT_REQUIRE(!g->mgpu && g->df && !g->df->direct() && !g->snk,
               "TenXC.screened requires single-GPU stored dense DF without COSX");
  LDFT_REQUIRE(g->df->omega() == omega && g->df->naux() == g->df->naux_raw(),
               "TenXC.screened requires the matching uncompressed range-separated fit");
}

static int vxc_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                  const double* y, int ncol, double* v, double* exc, double* nelec, double* screened_ueg) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: unknown XC kind " << kind);
    if (screened_ueg) require_screened_fit(g, 0.0);
    if (g->mgpu) {
      const auto r = g->mgpu->vxc({kind, x_scale, c_scale, omega}, x, y, ncol, v);
      *exc = r.first;
      *nelec = r.second;
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dx = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    double* dy = (y == x) ? dx : g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dy != dx) g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    g->grid->set_single(g->single);
    g->grid->set_mode(g->xc_mode);
    const auto r = g->grid->vxc({kind, x_scale, c_scale, omega}, dx, dy, ncol, g->d_out, screened_ueg);
    g->dev->download(v, g->d_out, nn * sizeof(double));
    *exc = r.first;
    *nelec = r.second;
  });
}

int ldft_gto_vxc_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                    const double* y, int ncol, double* v, double* exc, double* nelec) {
  return vxc_rs(g, kind, x_scale, c_scale, omega, x, y, ncol, v, exc, nelec, nullptr);
}

int ldft_gto_vxc_uks_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                        const double* ya, int ncola, const double* xb, const double* yb, int ncolb, double* va,
                        double* vb, double* exc, double* nelec) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: unknown XC kind " << kind);
    if (g->mgpu) {
      LDFT_REQUIRE(ncola >= 0 && ncolb >= 0, "gto: invalid UKS factor columns");
      g->mgpu->set_exchange_single(g->single);
      g->mgpu->set_xc_mode(g->xc_mode);
      const auto r = g->mgpu->vxc_uks({kind, x_scale, c_scale, omega}, xa, ya, ncola, xb, yb, ncolb, va, vb);
      *exc = r.first;
      *nelec = r.second;
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    LDFT_REQUIRE(ncola >= 0 && ncolb >= 0, "gto: invalid UKS factor columns");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dxa = ncola > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncola) : nullptr;
    double* dya = (ncola > 0 && ya != xa) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncola) : dxa;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * ncola * sizeof(double));
    if (dya && dya != dxa) g->dev->upload(dya, ya, static_cast<i64>(n) * ncola * sizeof(double));
    double* dxb = ncolb > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncolb) : nullptr;
    double* dyb = (ncolb > 0 && yb != xb) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncolb) : dxb;
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * ncolb * sizeof(double));
    if (dyb && dyb != dxb) g->dev->upload(dyb, yb, static_cast<i64>(n) * ncolb * sizeof(double));
    double* dvb = g->dev->arena().alloc<double>(nn);
    g->grid->set_single(g->single);
    g->grid->set_mode(g->xc_mode);
    const auto r = g->grid->vxc_uks({kind, x_scale, c_scale, omega}, dxa, dya, ncola, dxb, dyb, ncolb, g->d_out, dvb);
    g->dev->download(va, g->d_out, nn * sizeof(double));
    g->dev->download(vb, dvb, nn * sizeof(double));
    *exc = r.first;
    *nelec = r.second;
  });
}

int ldft_gto_vv10(ldft_gto* g, double b, double c, const double* x, const double* y, int ncol,
                  double* v, double* ec_nl, double* nelec) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: VV10 requires single-GPU dense DF");
    LDFT_REQUIRE(g->grid, "gto: no grid");
    LDFT_REQUIRE(b > 0.0 && c > 0.0 && ncol >= 0, "gto: invalid VV10 arguments");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dx = ncol > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dy = (ncol > 0 && y != x) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol) : dx;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dy && dy != dx) g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    const auto r = g->grid->vv10(b, c, dx, dy, ncol, g->d_out);
    g->dev->download(v, g->d_out, nn * sizeof(double));
    *ec_nl = r.first;
    *nelec = r.second;
  });
}

int ldft_gto_screened_target(ldft_gto* g, const double* x, int ncol, double* v, double* exc, double* nelec,
                             double* ueg) {
  if (!ueg) return guarded_on(g, [&] { LDFT_REQUIRE(ueg, "TenXC.screened requires a UEG output"); });
  return vxc_rs(g, gto::kGtoSrR2ScanDrpa, 0.5, 0.5, 0.42, x, x, ncol, v, exc, nelec, ueg);
}

int ldft_gto_vxc(ldft_gto* g, int kind, double x_scale, double c_scale, const double* x, const double* y, int ncol,
                 double* v, double* exc, double* nelec) {
  return ldft_gto_vxc_rs(g, kind, x_scale, c_scale, 0.0, x, y, ncol, v, exc, nelec);
}

static int rpa(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
               const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
               int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
               double* timings, const gto::RpaDistribution* dist, double* ec_ss_mp2 = nullptr,
               gto::RpaReg reg = {}) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df || g->mgpu, "gto: RPA requires dense DF");
    LDFT_REQUIRE(!g->df || !g->df->direct(), "gto: RPA requires stored B (not direct mode)");
    if (xring_mode == 5 || xring_mode == 6) require_screened_fit(g, xring_mode == 5 ? 0.42 : -0.42);
    const auto r = g->mgpu
        ? gto::ri_drpa(*g->mgpu, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor,
                       xring_mode, ozaki_slices, dist, reg)
        : gto::ri_drpa(*g->df, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor,
                       xring_mode, ozaki_slices, dist, reg);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
    if (ec_ss_mp2) *ec_ss_mp2 = r.ec_ss_mp2;
    if (timings) {
      timings[0] = r.t_bia;
      timings[1] = r.t_scale;
      timings[2] = r.t_gemm;
      timings[3] = r.t_chol;
      timings[4] = r.t_xring;
    }
  });
}

static int rpa_uks(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta, const double* eps_oa,
                   const double* eps_va, const double* co_b, int noccb, const double* cv_b, int nvirtb,
                   const double* eps_ob, const double* eps_vb, const double* omegas, const double* weights, int nomega,
                   int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
                   double* ec_ss_mp2, double* timings, const gto::RpaDistribution* dist, gto::RpaReg reg) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df || g->mgpu, "gto: UKS RPA requires dense DF");
    LDFT_REQUIRE(!g->df || !g->df->direct(), "gto: UKS RPA requires stored B (not direct mode)");
    const auto r = g->mgpu
        ? gto::ri_drpa_uks(*g->mgpu, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb,
                           eps_ob, eps_vb, omegas, weights, nomega, xring_mode, ozaki_slices, dist, reg)
        : gto::ri_drpa_uks(*g->df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb,
                           eps_ob, eps_vb, omegas, weights, nomega, xring_mode, ozaki_slices, dist, reg);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
    if (ec_ss_mp2) *ec_ss_mp2 = r.ec_ss_mp2;
    if (timings) {
      timings[0] = r.t_bia;
      timings[1] = r.t_scale;
      timings[2] = r.t_gemm;
      timings[3] = r.t_chol;
      timings[4] = r.t_xring;
    }
  });
}

int ldft_gto_rpa_ex(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                    const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                    int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
                    double* timings) {
  return rpa(g, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor, xring_mode, ozaki_slices,
             ec_drpa, ec_xring, ec_os_mp2, timings, nullptr);
}

int ldft_gto_rpa_ex2(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                     const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                     int xring_mode, int ozaki_slices, int reg_kind, double reg_param, double* ec_drpa,
                     double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2, double* timings) {
  return rpa(g, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor, xring_mode, ozaki_slices,
             ec_drpa, ec_xring, ec_os_mp2, timings, nullptr, ec_ss_mp2, {reg_kind, reg_param});
}

int ldft_gto_rpa_on2(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                     const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                     int xring_mode, int ozaki_slices, int reg_kind, double reg_param, double* ec_drpa,
                     double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2, double* timings, int nranks,
                     const int* gpus, int* layout, double* compute) {
  const gto::RpaDistribution dist{nranks, gpus, layout, compute};
  return rpa(g, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor, xring_mode, ozaki_slices,
             ec_drpa, ec_xring, ec_os_mp2, timings, &dist, ec_ss_mp2, {reg_kind, reg_param});
}

int ldft_gto_rpa_uks(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta, const double* eps_oa,
                     const double* eps_va, const double* co_b, int noccb, const double* cv_b, int nvirtb,
                     const double* eps_ob, const double* eps_vb, const double* omegas, const double* weights,
                     int nomega, int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring,
                     double* ec_os_mp2, double* timings) {
  return rpa_uks(g, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb, eps_ob, eps_vb, omegas,
                 weights, nomega, xring_mode, ozaki_slices, ec_drpa, ec_xring, ec_os_mp2, nullptr, timings, nullptr,
                 {});
}

int ldft_gto_rpa_uks_ex2(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta,
                         const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                         int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                         const double* weights, int nomega, int xring_mode, int ozaki_slices, int reg_kind,
                         double reg_param, double* ec_drpa, double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2,
                         double* timings) {
  return rpa_uks(g, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb, eps_ob, eps_vb, omegas,
                 weights, nomega, xring_mode, ozaki_slices, ec_drpa, ec_xring, ec_os_mp2, ec_ss_mp2, timings, nullptr,
                 {reg_kind, reg_param});
}

int ldft_gto_rpa_uks_on2(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta,
                         const double* eps_oa, const double* eps_va, const double* co_b, int noccb, const double* cv_b,
                         int nvirtb, const double* eps_ob, const double* eps_vb, const double* omegas,
                         const double* weights, int nomega, int xring_mode, int ozaki_slices, int reg_kind,
                         double reg_param, double* ec_drpa, double* ec_xring, double* ec_os_mp2, double* ec_ss_mp2,
                         double* timings, int nranks, const int* gpus, int* layout, double* compute) {
  const gto::RpaDistribution dist{nranks, gpus, layout, compute};
  return rpa_uks(g, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb, eps_ob, eps_vb, omegas,
                 weights, nomega, xring_mode, ozaki_slices, ec_drpa, ec_xring, ec_os_mp2, ec_ss_mp2, timings, &dist,
                 {reg_kind, reg_param});
}

int ldft_gto_rpa_on(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                    const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                    int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
                    double* timings, int nranks, const int* gpus, int* layout, double* compute) {
  const gto::RpaDistribution dist{nranks, gpus, layout, compute};
  return rpa(g, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor, xring_mode, ozaki_slices,
             ec_drpa, ec_xring, ec_os_mp2, timings, &dist);
}

int ldft_gto_rpa(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt, const double* eps_o,
                 const double* eps_v, const double* omegas, const double* weights, int nomega, double spin_factor,
                 int xring_mode, double* ec_drpa, double* ec_xring, double* timings) {
  return ldft_gto_rpa_ex(g, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor, xring_mode, 0,
                         ec_drpa, ec_xring, nullptr, timings);
}

static int vxc_giao(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                    const double* y, int ncol, double* v, bool project) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: unknown GIAO XC kind " << kind);
    LDFT_REQUIRE(!project || (ncol > 0 && ncol <= g->orb.nsph), "gto: invalid XC projection dimensions");
    if (g->mgpu) {
      g->mgpu->vxc_giao({kind, x_scale, c_scale, omega}, x, y, ncol, v, project);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dv = g->dev->arena().alloc<double>(3 * nn);
    double* dx = ncol > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dy = (ncol > 0 && y != x) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol) : dx;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dy && dy != dx) g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    g->grid->vxc_giao({kind, x_scale, c_scale, omega}, dx, dy, ncol, dv);
    if (project) {
      const i64 no = i64(n) * ncol;
      double* vo = g->dev->arena().alloc<double>(3 * no);
      gemm_batched(*g->dev, 'N', 'N', n, ncol, n, 1.0 / std::sqrt(2.0), dv, n, nn, dx, n, 0, 0.0, vo, n, no, 3);
      g->dev->download(v, vo, 3 * no * sizeof(double));
    } else {
      g->dev->download(v, dv, 3 * nn * sizeof(double));
    }
  });
}

int ldft_gto_vxc_giao_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                         const double* y, int ncol, double* v) {
  return vxc_giao(g, kind, x_scale, c_scale, omega, x, y, ncol, v, false);
}

int ldft_gto_set_frozen_density(ldft_gto* g, const double* rho) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto: a frozen density needs a grid on one GPU");
    g->grid->set_frozen_density(rho);
  });
}

int ldft_gto_set_frozen_orbitals(ldft_gto* g, ldft_gto* source, const double* x, int ncol) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(source && !g->mgpu && !source->mgpu && g->grid && source->grid,
                 "gto: frozen orbitals need two grids on one GPU");
    g->grid->set_frozen_orbitals(*source->grid, x, ncol);
  });
}

int ldft_gto_pbe_points(ldft_gto* g, long long n, const double* rho, double* v) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: point potentials need one GPU");
    ArenaScope sc(g->dev->arena());
    double* r = g->dev->arena().alloc<double>(4 * n);
    double* p = g->dev->arena().alloc<double>(4 * n);
    g->dev->upload(r, rho, 4 * n * sizeof(double));
    gto::pbe_points(*g->dev, n, r, p);
    g->dev->download(v, p, 4 * n * sizeof(double));
  });
}

int ldft_gto_density_values(ldft_gto* g, const double* x, int ncol, double* rho) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid && ncol > 0, "gto: density values need a grid on one GPU and orbitals");
    ArenaScope sc(g->dev->arena());
    const i64 count = static_cast<i64>(g->grid->nao()) * ncol;
    double* d = g->dev->arena().alloc<double>(count);
    g->dev->upload(d, x, count * sizeof(double));
    g->grid->density_values(d, ncol, rho);
  });
}

int ldft_gto_vxc_giao(ldft_gto* g, int kind, double x_scale, double c_scale, const double* x, const double* y,
                      int ncol, double* v) {
  return vxc_giao(g, kind, x_scale, c_scale, 0.0, x, y, ncol, v, false);
}

int ldft_gto_vxc_giao_project(ldft_gto* g, int kind, double xs, double cs, const double* x, int nocc, double* out) {
  return vxc_giao(g, kind, xs, cs, 0.0, x, x, nocc, out, true);
}

int ldft_gto_vxc_uks(ldft_gto* g, int kind, double x_scale, double c_scale, const double* xa, int na,
                     const double* xb, int nb, double* va, double* vb, double* exc, double* nelec_a, double* nelec_b) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      LDFT_REQUIRE(kind == gto::kGtoLda || kind == gto::kGtoPbe, "gto: UKS XC supports only LDA and PBE");
      g->mgpu->set_exchange_single(g->single);
      const auto r = g->mgpu->vxc_uks({kind, x_scale, c_scale}, xa, na, xb, nb, va, vb);
      if (exc) *exc = r[0];
      if (nelec_a) *nelec_a = r[1];
      if (nelec_b) *nelec_b = r[2];
      return;
    }
    LDFT_REQUIRE(kind == gto::kGtoLda || kind == gto::kGtoPbe, "gto: UKS XC supports only LDA and PBE");
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    double* dva = ar.alloc<double>(nn);
    double* dvb = ar.alloc<double>(nn);
    g->grid->set_single(g->single);
    const auto r = g->grid->vxc_uks({kind, x_scale, c_scale}, dxa, na, dxb, nb, dva, dvb);
    g->dev->download(va, dva, nn * sizeof(double));
    g->dev->download(vb, dvb, nn * sizeof(double));
    if (exc) *exc = r[0];
    if (nelec_a) *nelec_a = r[1];
    if (nelec_b) *nelec_b = r[2];
  });
}

int ldft_gto_vxc_giao_uks_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                             int na, const double* xb, int nb, double* va, double* vb) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: unknown UKS GIAO XC kind " << kind);
    if (g->mgpu) {
      g->mgpu->vxc_giao_uks({kind, x_scale, c_scale, omega}, xa, na, xb, nb, va, vb);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    double* dva = ar.alloc<double>(3 * nn);
    double* dvb = ar.alloc<double>(3 * nn);
    g->grid->vxc_giao_uks({kind, x_scale, c_scale, omega}, dxa, na, dxb, nb, dva, dvb);
    g->dev->download(va, dva, 3 * nn * sizeof(double));
    g->dev->download(vb, dvb, 3 * nn * sizeof(double));
  });
}

int ldft_gto_vxc_giao_uks(ldft_gto* g, int kind, double x_scale, double c_scale, const double* xa, int na,
                          const double* xb, int nb, double* va, double* vb) {
  return ldft_gto_vxc_giao_uks_rs(g, kind, x_scale, c_scale, 0.0, xa, na, xb, nb, va, vb);
}

int ldft_gto_vxc_giao_current_rhs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                                  int ncol, const double* l_oo, double* v_curr) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: unknown current XC kind " << kind);
    if (g->mgpu) {
      g->mgpu->vxc_giao_current_rhs({kind, x_scale, c_scale, omega}, x, ncol, l_oo, v_curr);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dloo = (ncol > 0 && l_oo) ? ar.alloc<double>(3LL * n * ncol) : nullptr;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dloo) g->dev->upload(dloo, l_oo, 3LL * n * ncol * sizeof(double));
    double* dv = ar.alloc<double>(3 * nn);
    g->grid->vxc_giao_current_rhs({kind, x_scale, c_scale, omega}, dx, ncol, dloo, dv);
    g->dev->download(v_curr, dv, 3 * nn * sizeof(double));
  });
}

int ldft_gto_vxc_giao_current_rhs_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega,
                                      const double* xa, int na, const double* l_oo_a, const double* xb, int nb,
                                      const double* l_oo_b, double* va_curr, double* vb_curr) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: unknown current XC kind " << kind);
    if (g->mgpu) {
      g->mgpu->vxc_giao_current_rhs_uks({kind, x_scale, c_scale, omega}, xa, na, l_oo_a, xb, nb, l_oo_b, va_curr,
                                        vb_curr);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    double* dla = (na > 0 && l_oo_a) ? ar.alloc<double>(3LL * n * na) : nullptr;
    double* dlb = (nb > 0 && l_oo_b) ? ar.alloc<double>(3LL * n * nb) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    if (dla) g->dev->upload(dla, l_oo_a, 3LL * n * na * sizeof(double));
    if (dlb) g->dev->upload(dlb, l_oo_b, 3LL * n * nb * sizeof(double));
    double* dva = ar.alloc<double>(3 * nn);
    double* dvb = ar.alloc<double>(3 * nn);
    g->grid->vxc_giao_current_rhs_uks({kind, x_scale, c_scale, omega}, dxa, na, dla, dxb, nb, dlb, dva, dvb);
    g->dev->download(va_curr, dva, 3 * nn * sizeof(double));
    g->dev->download(vb_curr, dvb, 3 * nn * sizeof(double));
  });
}

int ldft_gto_vxc_current_kernel(ldft_gto* g, int spin, const double* x, int ncol, const double* l_pert,
                                double* v_curr) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->vxc_current_kernel(spin, x, ncol, l_pert, v_curr);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dl = (ncol > 0 && l_pert) ? ar.alloc<double>(3LL * n * ncol) : nullptr;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dl) g->dev->upload(dl, l_pert, 3LL * n * ncol * sizeof(double));
    double* dv = ar.alloc<double>(3 * nn);
    g->grid->vxc_current_kernel(spin, dx, ncol, dl, dv);
    g->dev->download(v_curr, dv, 3 * nn * sizeof(double));
  });
}

static gto::CoreGiao core_task(ldft_gto* g, int natm, const double* centres, const double* charges, double* out) {
  LDFT_REQUIRE(g && natm > 0 && centres && charges && out, "gto: invalid GIAO core arguments");
  LDFT_REQUIRE(g->mgpu || g->df, "gto: GIAO core requires dense DF");
  for (int a = 0; a < natm; ++a) {
    const double z = charges[a];
    LDFT_REQUIRE(std::isfinite(z) && z > 0 && z == std::trunc(z), "gto: invalid nuclear charge at atom " << a);
    for (int k = 0; k < 3; ++k)
      LDFT_REQUIRE(std::isfinite(centres[3LL * a + k]), "gto: invalid nuclear centre at atom " << a);
  }
  gto::CoreGiao task{natm, 0, centres, charges, out};
  for (const auto& s : g->orb.shells) task.lmax = std::max(task.lmax, s.l);
  LDFT_REQUIRE(task.lmax <= 3, "gto: GIAO core supports orbital l <= 3");
  return task;
}

int ldft_gto_build_cholesky_core(ldft_gto* g, double* out, double lindep, int* accepted, int* prepared,
                                int natm, const double* centres, const double* charges, double* core) {
  return ldft::guarded([&] {
    const auto task = core_task(g, natm, centres, charges, core);
    LDFT_REQUIRE(g->mgpu && accepted, "gto: concurrent core and metric require distributed DF");
    OnGpu bind(g->ordinal);
    if (prepared) *prepared = 0;
    *accepted = g->mgpu->build_cholesky(out, lindep, prepared, &task);
  });
}

int ldft_gto_core_giao(ldft_gto* g, int natm, const double* centres, const double* charges, double* out) {
  return ldft::guarded([&] {
    const auto task = core_task(g, natm, centres, charges, out);
    OnGpu bind(g->ordinal);
    if (g->mgpu) g->mgpu->core_giao(task);
    else task.integrate(*g->dev, g->df->orbital_basis(), g->df->rys(), 0, 1);
  });
}

int ldft_gto_magnetic_design(int n, const double* sites, int m, const double* probes, const double* zeta,
                             double p, double q, double ppm, int nc, const double* c, int nd, const double* d,
                             double* out) {
  return guarded([&] {
    gto::magnetic_contract(n, sites, m, probes, zeta, p, q, ppm, nc, c, nd, d, out, false);
  });
}

int ldft_gto_magnetic_readout(int n, const double* sites, const double* z, int m, const double* probes,
                              const double* zeta, double p, double q, double ppm, const double* weights,
                              const double* point, const double* high, const double* low, double* out, double* chi) {
  return guarded([&] {
    gto::magnetic_readout(n, sites, z, m, probes, zeta, p, q, ppm, weights, point, high, low, out, chi);
  });
}

static void giao_nuclei(ldft_gto* g, gto::NuclearShielding task) {
  LDFT_REQUIRE(task.natm > 0 && task.zeta >= 0, "gto: invalid GIAO nuclear probes");
  if (task.zetas)
    for (int i = 0; i < task.natm; ++i)
      LDFT_REQUIRE(task.zetas[i] >= 0 && std::isfinite(task.zetas[i]), "gto: invalid magnetic probe exponent");
  for (const auto& s : g->orb.shells) task.lmax = std::max(task.lmax, s.l);
  if (g->mgpu) g->mgpu->giao_nuclei(task);
  else if (g->ldf) g->ldf->giao_nuclei(task, g->d_mat);
  else g->df->giao_nuclei(task, g->d_mat);
}

int ldft_gto_giao_nuclei(ldft_gto* g, int natm, const double* centres, double zeta, const double* dm,
                         const double* d1, double* out) {
  return guarded_on(g, [&] { giao_nuclei(g, {natm, 0, zeta, centres, dm, d1, out}); });
}

int ldft_gto_giao_probes(ldft_gto* g, int nprobe, const double* centres, const double* zetas, const double* dm,
                         const double* d1, double* out) {
  gto::NuclearShielding task{nprobe, 0, 0., centres, dm, d1, out};
  task.zetas = zetas;
  return guarded_on(g, [&] { giao_nuclei(g, task); });
}

static int giao_jk(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres, double* vj,
                   double* vk, bool cache, std::optional<double> hybrid = std::nullopt,
                   const double* c_ext_far = nullptr) {
  return guarded_on<true>(g, [&] {
    const int n = g->orb.nsph;
    LDFT_REQUIRE(!g->window_owner || (vk && !hybrid && !c_ext_far),
                 "gto: shared window requires London K without external density");
    LDFT_REQUIRE(!cache || !g->df || g->df->naux() == g->df->naux_raw(),
                 "gto: GIAO JK cache requires uncompressed DF");
    LDFT_REQUIRE(!hybrid || (nocc > 0 && nocc <= n), "gto: invalid GIAO projection dimensions");
    const std::vector<double> xyz(centres, centres + 3LL * n);
    if (g->mgpu) {
      LDFT_REQUIRE(!cache || (co && nocc > 0 && g->mgpu->naux() == g->mgpu->naux_raw()),
                   "gto mgpu: GIAO JK cache requires uncompressed DF and occupied orbitals");
      if (cache) g->mgpu->set_exchange_right(co, nocc);
      g->mgpu->giao_jk(co, co ? nocc : 0, d, xyz, vj, vk, hybrid, c_ext_far);
      return;
    }
    const i64 nn = static_cast<i64>(n) * n;
    if (cache) {
      LDFT_REQUIRE(g->df && !g->df->direct() && !g->df->work_host() && g->df->b_device_cols() == g->df->naux(),
                   "gto: shared GIAO/CPHF cache requires in-core DF");
      g->df->reserve_exchange_right(nocc);
    }
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    const int nau = g->ldf ? g->ldf->naux() : g->df->naux_raw();
    double* dco = (co && nocc > 0 && (vk || cache)) ? ar.alloc<double>(i64(n) * nocc) : nullptr;
    double* dd = vj && (d || cache) ? g->d_mat : nullptr;
    double* dce = c_ext_far && vj ? ar.alloc<double>(nau) : nullptr;
    double* dvj = vj ? ar.alloc<double>(3 * nn) : nullptr;
    double* dvk = vk || hybrid ? ar.alloc<double>(3 * nn) : nullptr;
    if (dco) g->dev->upload(dco, co, i64(n) * nocc * sizeof(double));
    if (dd && d) g->dev->upload(dd, d, nn * sizeof(double));
    else if (dd) gemm_batched(*g->dev, 'N', 'T', n, n, nocc, 2.0, dco, n, 0, dco, n, 0, 0.0, dd, n, 0, 1);
    if (dce) g->dev->upload(dce, c_ext_far, static_cast<std::size_t>(nau) * sizeof(double));
    if (cache) g->df->set_exchange_right(dco, nocc);
    if (g->ldf) g->ldf->giao_jk(dco, dco ? nocc : 0, dd, xyz, dvj, dvk, dce);
    else g->df->giao_jk(dco, dco ? nocc : 0, dd, xyz, dvj, dvk, cache, hybrid, dce, co);
    if (hybrid) {
      const i64 no = i64(n) * nocc;
      gemm_batched(*g->dev, 'N', 'N', n, nocc, n, 1.0, dvj, n, nn, dco, n, 0, 0.0, dvk, n, no, 3);
      g->dev->download(vj, dvk, 3 * no * sizeof(double));
    } else {
      if (vj) g->dev->download(vj, dvj, 3 * nn * sizeof(double));
      if (vk) g->dev->download(vk, dvk, 3 * nn * sizeof(double));
    }
  });
}

int ldft_gto_giao_jk(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres, double* vj,
                     double* vk) {
  return giao_jk(g, co, nocc, d, centres, vj, vk, false);
}

int ldft_gto_giao_jk_ext(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres,
                         const double* c_ext_far, double* vj, double* vk) {
  return giao_jk(g, co, nocc, d, centres, vj, vk, false, std::nullopt, c_ext_far);
}

int ldft_gto_giao_jk_cache(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres,
                           double* vj, double* vk) {
  return giao_jk(g, co, nocc, d, centres, vj, vk, true);
}

int ldft_gto_giao_jk_project(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres,
                             double hybrid, const double* c_ext_far, double* out) {
  return giao_jk(g, co, nocc, d, centres, out, nullptr, true, hybrid, c_ext_far);
}

int ldft_gto_exchange_right_project(ldft_gto* g, const double* x, int nset, const double* co, int nocc, double* out) {
  return guarded_on(g, [&] {
    const int n = g->orb.nsph;
    const int cols = g->mgpu ? g->mgpu->exchange_right_cols() : (g->df ? g->df->exchange_right_cols() : 0);
    LDFT_REQUIRE(nset > 0 && nocc > 0 && nocc <= n && cols == nocc, "gto: invalid exchange projection dimensions");
    if (g->mgpu) {
      using Group = gto::GtoMgpu;
      g->mgpu->exchange_right(x, nset, Group::RightOp::Product, out, Group::Memory::Host, false, co);
      return;
    }
    const i64 nn = i64(n) * n, no = i64(n) * nocc;
    Device& dev = *g->dev;
    ArenaScope scope(dev.arena());
    double* dx = dev.arena().alloc<double>(nset * no);
    double* dk = dev.arena().alloc<double>(nset * nn);
    dev.upload(dx, x, nset * no * sizeof(double));
    g->df->exchange_right(dx, nset, dk, false);
    dev.upload(g->d_mat, co, no * sizeof(double));
    gemm_batched(dev, 'N', 'N', n, nocc, n, 1.0, dk, n, nn, g->d_mat, n, 0, 0.0, dx, n, no, nset);
    dev.download(out, dx, nset * no * sizeof(double));
  });
}

int ldft_gto_giao_occupied(ldft_gto* g, const double* co, int nocc, const double* rotation, double* out) {
  return guarded_on(g, [&] {
    const int cols = g->mgpu ? g->mgpu->exchange_right_cols() : (g->df ? g->df->exchange_right_cols() : 0);
    LDFT_REQUIRE(nocc > 0 && nocc <= g->orb.nsph && cols == nocc, "gto: occupied field requires cached B Co");
    if (g->mgpu) g->mgpu->giao_occupied(co, rotation, out);
    else g->df->giao_occupied(co, rotation, out);
  });
}

static int cphf(ldft_gto* g, int nocc, const double* c, const double* energy, const double* rhs,
                double hybrid, double tol, int max_cycle, int single, int cosx, double* u,
                int* iterations, double* relative, const double* left, gto::NuclearShielding* nuclei,
                double* timings, const ldft_gto_loop* loops = nullptr) {
  return guarded_on(g, [&] {
    using Group = gto::GtoMgpu;
    const int n = g->orb.nsph;
    LDFT_REQUIRE(nocc > 0 && nocc < n && (g->mgpu || g->df), "gto: invalid CPHF dimensions or fit");
    LDFT_REQUIRE(!cosx || g->mgpu || g->snk, "gto: missing CPHF COSX grid");
    const int cached = g->mgpu ? (cosx ? g->mgpu->snk_right_cols() : g->mgpu->exchange_right_cols())
                               : (cosx ? g->snk->right_cols() : g->df->exchange_right_cols());
    LDFT_REQUIRE(!hybrid || cached == nocc, "gto: CPHF requires a cached occupied right factor");
    Device& dev = g->mgpu ? g->mgpu->root_device() : *g->dev;
    auto& ar = dev.arena();
    ArenaScope scope(ar);
    const i64 nn = i64(n) * n, count = 3LL * (n - nocc) * nocc;
    // After CG reuse the RHS allocation for the four occupied factors.
    const i64 no = i64(n) * nocc;
    double* dr = ar.alloc<double>(nuclei ? 4 * no : count);
    const auto scratch = ar.mark();
    double* dc = g->mgpu ? ar.alloc<double>(nn) : g->d_mat;
    double* de = ar.alloc<double>(n);
    double* du = ar.alloc<double>(count);
    dev.upload(dc, c, nn * sizeof(double));
    dev.upload(de, energy, n * sizeof(double));
    dev.upload(dr, rhs, count * sizeof(double));
    using Precision = gto::CphfProduct;
    Precision predictor = Precision::Single;
#if !defined(LDFT_HIP)
    const char* tc = std::getenv("LOUPDFT_CPHF_TF32");
    if (!cosx && dev.compute_capability() >= 80 && (tc ? std::atoi(tc) != 0 : single && n >= 512))
      predictor = Precision::Tf32;
#endif
    // Replacing the residual once in FP64 avoids amplified AO roundoff
    // in the virtual projection. Don't impose that cost on slow FP64.
    const bool fast_fp64 = dev.fp64_ratio() > 0 && dev.fp64_ratio() <= 4;
    if (loops) predictor = Precision::Double;
    const bool wide = loops || !single || (predictor == Precision::Tf32 && fast_fp64);
    auto exchange = [&](const double* x, double* k, Precision precision) {
      const bool fp32 = precision != Precision::Double;
      const bool tf32 = precision == Precision::Tf32;
      if (g->mgpu) {
        g->mgpu->set_exchange_single(fp32);
        if (cosx) g->mgpu->snk_exchange_right(x, 3, true, k, Group::Memory::Root);
        else g->mgpu->exchange_right(x, 3, Group::RightOp::Antisymmetric, k, Group::Memory::Root, tf32);
      } else if (cosx) {
        g->snk->set_single(fp32);
        g->snk->exchange_right(x, 3, k, true);
      } else {
        g->df->set_exchange_single(fp32);
        g->df->exchange_right(x, 3, k, true, tf32);
      }
    };
    try {
      *iterations = gto::cphf_solve(dev, n, nocc, dc, de, dr, hybrid, tol, max_cycle, predictor,
                                    wide ? Precision::Double : Precision::Single, exchange, du, relative, loops, left);
    } catch (...) {
      g->operators().set_single(g->single);
      throw;
    }
    g->operators().set_single(g->single);
    if (!nuclei) {
      dev.download(u, du, count * sizeof(double));
      return;
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    Clock::time_point contraction;
    // Preserve Co and form A^T = 2 U^T Cv^T + left^T in the host's
    // row-major layout. Neither U nor any AO density has to cross the bus.
    dev.upload(dr + no, left, 3 * no * sizeof(double));
    dev.copy(dr, dc, no * sizeof(double));
    gemm_batched(dev, 'T', 'T', nocc, n, n - nocc, 2.0, du, n - nocc, count / 3, dc + no, n, 0,
                 1.0, dr + no, nocc, no, 3);
    ar.release(scratch);
    nuclei->factors = dr;
    if (timings) nuclei->contraction_start = &contraction;
    giao_nuclei(g, *nuclei);
    if (timings) {
      timings[0] = std::chrono::duration<double>(contraction - start).count();
      timings[1] = std::chrono::duration<double>(Clock::now() - contraction).count();
    }
  });
}

int ldft_gto_cphf(ldft_gto* g, int nocc, const double* c, const double* energy, const double* rhs,
                  double hybrid, double tol, int max_cycle, int single, int cosx, double* u,
                  int* iterations, double* relative) {
  return cphf(g, nocc, c, energy, rhs, hybrid, tol, max_cycle, single, cosx, u, iterations, relative,
              nullptr, nullptr, nullptr);
}

int ldft_gto_cphf_nuclei(ldft_gto* g, int nocc, const double* c, const double* energy, const double* rhs,
                         double hybrid, double tol, int max_cycle, int single, int cosx, const double* left,
                         int natm, const double* centres, double zeta, double* out, int* iterations,
                         double* relative, double* timings) {
  gto::NuclearShielding nuclei{natm, 0, zeta, centres, nullptr, nullptr, out, nocc};
  return cphf(g, nocc, c, energy, rhs, hybrid, tol, max_cycle, single, cosx, nullptr, iterations, relative,
              left, &nuclei, timings);
}

int ldft_gto_cphf_probes(ldft_gto* g, int nocc, const double* c, const double* energy, const double* rhs,
                         double hybrid, double tol, int max_cycle, int single, int cosx, const double* left,
                         int nprobe, const double* centres, const double* zetas, double* out, int* iterations,
                         double* relative, double* timings, const ldft_gto_loop* loops) {
  gto::NuclearShielding nuclei{nprobe, 0, 0., centres, nullptr, nullptr, out, nocc};
  nuclei.zetas = zetas;
  return cphf(g, nocc, c, energy, rhs, hybrid, tol, max_cycle, single, cosx, nullptr, iterations, relative,
              left, &nuclei, timings, loops);
}

int ldft_gto_mo_ov_tensor(ldft_gto* g, const double* cl, int nL, const double* cr, int nR, double* out) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      if (nL > 0 && nR > 0 && g->mgpu->naux() > 0) g->mgpu->mo_ov_tensor(cl, nL, cr, nR, out);
      return;
    }
    LDFT_REQUIRE(g->df, "gto: mo_ov_tensor requires dense DF");
    if (nL <= 0 || nR <= 0 || g->df->naux() == 0) return;
    const int n = g->df->nao();
    const i64 ntot = static_cast<i64>(g->df->naux()) * nL * nR;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dcl = ar.alloc<double>(static_cast<i64>(n) * nL);
    double* dcr = ar.alloc<double>(static_cast<i64>(n) * nR);
    double* dout = ar.alloc<double>(ntot);
    g->dev->upload(dcl, cl, static_cast<i64>(n) * nL * sizeof(double));
    g->dev->upload(dcr, cr, static_cast<i64>(n) * nR * sizeof(double));
    g->df->mo_ov_tensor(dcl, nL, dcr, nR, dout);
    g->dev->download(out, dout, static_cast<std::size_t>(ntot) * sizeof(double));
  });
}

int ldft_gto_giao_mo_tensor(ldft_gto* g, const double* cl, int nL, const double* cr, int nR, const double* centres,
                            double* out) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      if (nL > 0 && nR > 0 && g->mgpu->naux() > 0) {
        const std::vector<double> cen(centres, centres + 3LL * g->orb.nsph);
        g->mgpu->giao_mo_tensor(cl, nL, cr, nR, cen, out);
      }
      return;
    }
    LDFT_REQUIRE(g->df, "gto: giao_mo_tensor requires dense DF");
    if (nL <= 0 || nR <= 0 || g->df->naux() == 0) return;
    const int n = g->df->nao();
    const i64 ntot = 3LL * g->df->naux() * nL * nR;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dcl = ar.alloc<double>(static_cast<i64>(n) * nL);
    double* dcr = ar.alloc<double>(static_cast<i64>(n) * nR);
    double* dout = ar.alloc<double>(ntot);
    g->dev->upload(dcl, cl, static_cast<i64>(n) * nL * sizeof(double));
    g->dev->upload(dcr, cr, static_cast<i64>(n) * nR * sizeof(double));
    const std::vector<double> cen(centres, centres + 3LL * n);
    g->df->giao_mo_tensor(dcl, nL, dcr, nR, cen, dout);
    g->dev->download(out, dout, static_cast<std::size_t>(ntot) * sizeof(double));
  });
}

int ldft_gto_grad_jk(ldft_gto* g, const double* x, int ncol, double hyb, double* h_ao, double* h_aux) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: grad_jk requires single-GPU dense DF");
    LDFT_REQUIRE(!g->df->combined_exchange() && g->df->naux() == g->df->naux_raw(),
                 "gto: grad_jk requires uncompressed DF");
    const int n = g->df->nao(), na = g->df->naux();
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dx = ar.alloc<double>(static_cast<i64>(n) * ncol);
    double* ho = ar.alloc<double>(3LL * n);
    double* ha = ar.alloc<double>(3LL * na);
    g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    g->df->grad_jk(dx, ncol, hyb, ho, ha);
    g->dev->download(h_ao, ho, 3LL * n * sizeof(double));
    g->dev->download(h_aux, ha, 3LL * na * sizeof(double));
  });
}

int ldft_gto_grad_jk_uks(ldft_gto* g, const double* dm_tot, const double* ca, int na, const double* cb, int nb,
                         double hyb, double* h_ao, double* h_aux) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: grad_jk_uks requires single-GPU dense DF");
    LDFT_REQUIRE(!g->df->combined_exchange() && g->df->naux() == g->df->naux_raw(),
                 "gto: grad_jk_uks requires uncompressed DF");
    const int n = g->df->nao(), nau = g->df->naux();
    const i64 nn = static_cast<i64>(n) * n;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* ddm = dm_tot ? g->d_mat : nullptr;
    double* dca = (na > 0 && ca) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dcb = (nb > 0 && cb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    double* ho = ar.alloc<double>(3LL * n);
    double* ha = ar.alloc<double>(3LL * nau);
    if (ddm) g->dev->upload(ddm, dm_tot, nn * sizeof(double));
    if (dca) g->dev->upload(dca, ca, static_cast<i64>(n) * na * sizeof(double));
    if (dcb) g->dev->upload(dcb, cb, static_cast<i64>(n) * nb * sizeof(double));
    g->df->grad_jk_uks(ddm, dca, dca ? na : 0, dcb, dcb ? nb : 0, hyb, ho, ha);
    g->dev->download(h_ao, ho, 3LL * n * sizeof(double));
    g->dev->download(h_aux, ha, 3LL * nau * sizeof(double));
  });
}

int ldft_gto_xc_grad(ldft_gto* g, int kind, double x_scale, double c_scale, const double* x, int ncol, int natm,
                     const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                     const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: invalid XC gradient kind " << kind);
    if (g->mgpu) {
      const int n = g->orb.nsph, np = g->mgpu->grid_npoints();
      LDFT_REQUIRE(np > 0, "gto mgpu: no grid");
      *exc = g->mgpu->xc_grad({kind, x_scale, c_scale}, x, ncol, natm, std::vector<double>(atoms, atoms + 3LL * natm),
                              std::vector<int>(ao_atom, ao_atom + n), std::vector<int>(owner, owner + np),
                              std::vector<double>(vol, vol + np),
                              std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dx = ar.alloc<double>(static_cast<i64>(n) * ncol);
    g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    *exc = g->grid->xc_grad({kind, x_scale, c_scale}, dx, ncol, natm, std::vector<double>(atoms, atoms + 3LL * natm),
                            std::vector<int>(ao_atom, ao_atom + n), std::vector<int>(owner, owner + np),
                            std::vector<double>(vol, vol + np),
                            std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
  });
}

int ldft_gto_xc_grad_uks(ldft_gto* g, int kind, double x_scale, double c_scale, const double* xa, int na,
                         const double* xb, int nb, int natm, const double* atoms, const int* ao_atom,
                         const int* owner, const double* vol, const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: UKS XC gradient requires a single GPU");
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: invalid UKS XC gradient kind " << kind);
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    const double e = g->grid->xc_grad_uks(
        {kind, x_scale, c_scale}, dxa, dxa ? na : 0, dxb, dxb ? nb : 0, natm,
        std::vector<double>(atoms, atoms + 3LL * natm), std::vector<int>(ao_atom, ao_atom + n),
        std::vector<int>(owner, owner + np), std::vector<double>(vol, vol + np),
        std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_snk_set_grid(ldft_gto* g, int npoints, const double* points, int block, double* s_num) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      LDFT_REQUIRE(npoints > 0 && points, "gto: invalid COSX grid");
      const auto sn = g->mgpu->snk_set_grid(std::span<const double>(points, 4LL * npoints), block);
      if (s_num) std::copy(sn.begin(), sn.end(), s_num);
      return;
    }
    const int nao = g->orb.nsph;
    g->cosx_points = npoints;
    g->snk.reset();
    const double* c2s = g->df ? g->df->orbital_c2s() : g->ldf->orbital_c2s();
    g->snk = std::make_unique<gto::GtoSnK>(*g->dev, g->orb.shells, g->orb.exps, g->orb.coefs, c2s, nao,
                                           std::vector<double>(points, points + 4LL * npoints), block);
    g->snk->set_single(g->single);
    const std::vector<double> sn = g->snk->numerical_overlap();
    if (s_num) std::copy(sn.begin(), sn.end(), s_num);
  });
}

int ldft_gto_snk_set_q(ldft_gto* g, const double* q) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      const i64 nn = static_cast<i64>(g->orb.nsph) * g->orb.nsph;
      g->mgpu->snk_set_q(std::vector<double>(q, q + nn));
      return;
    }
    LDFT_REQUIRE(g->snk, "gto: no COSX grid");
    const i64 nn = static_cast<i64>(g->orb.nsph) * g->orb.nsph;
    g->snk->set_q(std::vector<double>(q, q + nn));
  });
}

static int snk_exchange(ldft_gto* g, const double* x, const double* y, int ncol, double* k, bool update) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->snk_exchange(x, y, ncol, k, update);
      return;
    }
    LDFT_REQUIRE(g->snk, "gto: no COSX grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dx = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    double* dy = (x == y) ? dx : g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dy != dx) g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    g->snk->set_single(g->single);
    g->snk->exchange(dx, dy, ncol, g->d_out, update);
    g->dev->download(k, g->d_out, nn * sizeof(double));
  });
}

int ldft_gto_snk_exchange(ldft_gto* g, const double* x, const double* y, int ncol, double* k) {
  return snk_exchange(g, x, y, ncol, k, false);
}

int ldft_gto_snk_update(ldft_gto* g, const double* x, const double* y, int ncol, double* k) {
  return snk_exchange(g, x, y, ncol, k, true);
}

int ldft_gto_snk_set_right(ldft_gto* g, const double* y, int ncol) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->snk_set_right(y, ncol);
      return;
    }
    LDFT_REQUIRE(g->snk, "gto: no COSX grid");
    const int n = g->orb.nsph;
    ArenaScope sc(g->dev->arena());
    double* dy = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    g->snk->set_right(dy, ncol);
  });
}

int ldft_gto_snk_exchange_right(ldft_gto* g, const double* x, int nset, int anti, double* k) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->snk_exchange_right(x, nset, anti != 0, k);
      return;
    }
    LDFT_REQUIRE(g->snk, "gto: no COSX grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    const i64 nx = static_cast<i64>(n) * g->snk->right_cols() * nset;
    double* dx = g->dev->arena().alloc<double>(nx);
    double* dk = g->dev->arena().alloc<double>(nn * nset);
    g->dev->upload(dx, x, nx * sizeof(double));
    g->snk->set_single(g->single);
    g->snk->exchange_right(dx, nset, dk, anti != 0);
    g->dev->download(k, dk, nn * nset * sizeof(double));
  });
}

int ldft_gto_drpa_nmr_response(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                               const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                               const double* omegas, const double* weights, int nomega, double* p0_oo, double* p0_vv,
                               double* gam0, double* p1_oo, double* p1_vv, double* gam1) {
  return guarded_on(g, [&] {
    Device& dev = g->mgpu ? g->mgpu->root_device() : *g->dev;
    gto::drpa_nmr_response(dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights, nomega,
                           p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1);
  });
}

int ldft_gto_mp2_nmr_response(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                              const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                              double c_os, double c_ss, int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0,
                              double* p1_oo, double* p1_vv, double* gam1) {
  return guarded_on(g, [&] {
    Device& dev = g->mgpu ? g->mgpu->root_device() : *g->dev;
    gto::mp2_nmr_response(dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, p0_oo, p0_vv,
                          gam0, p1_oo, p1_vv, gam1, max_tile_mb);
  });
}

int ldft_gto_exchange_projected(ldft_gto* g, int nocc, const double* m0, const double* m1, const double* co,
                                const double* co1, const double* centres, double* out, double* j1) {
  return guarded_on<true>(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu && m0 && out && nocc > 0 && nocc == g->df->exchange_right_cols(),
                 "gto: projected exchange requires single-GPU DF and a matching cached right factor");
    const bool mag = m1 != nullptr;
    LDFT_REQUIRE(mag ? (co && co1 && centres) : (!co && !co1 && !centres),
                 "gto: incomplete projected exchange field inputs");
    const int n = g->df->nao();
    const i64 nn = i64(n) * n, no = i64(n) * nocc;
    const i64 size = (mag ? 4 : 1) * no;
    // Leave room for both the raw panel stream and an unpack block. The operator
    // tiles occupied columns when this optional temporary arena cannot be obtained.
    const i64 panels = no * (g->df->naux() + (g->df->combined_exchange() ? 7LL : 4LL) * g->df->naux_raw());
    const std::size_t want = mag ? (panels + 3 * nn + (j1 ? 11 : 8) * no + g->df->naux_raw()) * sizeof(double)
                                      + (256ULL << 20) + 4096 : 0;
    const gto::PostScfArenaGuard guard(*g->df, want);
    auto& ar = g->dev->arena();
    ArenaScope scope(ar);
    auto upload = [&](const double* src, i64 count) -> double* {
      if (!src) return nullptr;
      double* dst = ar.alloc<double>(count);
      g->dev->upload(dst, src, count * sizeof(double));
      return dst;
    };
    g->dev->upload(g->d_mat, m0, nn * sizeof(double));
    const double* dm1 = upload(m1, 3 * nn);
    const double* dco = upload(co, no);
    const double* dco1 = upload(co1, 3 * no);
    double* result = ar.alloc<double>(size);
    std::vector<double> cen;
    if (mag) cen.assign(centres, centres + 3LL * n);
    double* dj = j1 ? ar.alloc<double>(3 * no) : nullptr;
    g->df->exchange_projected(g->d_mat, dm1, dco, dco1, cen, result, dj, co);
    g->dev->download(out, result, size * sizeof(double));
    if (dj) g->dev->download(j1, dj, 3 * no * sizeof(double));
  });
}

int ldft_gto_giao_k_mat(ldft_gto* g, const double* dm, const double* centres, double* vk) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      const std::vector<double> cen(centres, centres + 3LL * g->orb.nsph);
      g->mgpu->giao_k_mat(dm, cen, vk);
      return;
    }
    LDFT_REQUIRE(g->df, "gto: giao_k_mat requires dense DF");
    const int n = g->df->nao();
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dvk = g->dev->arena().alloc<double>(3 * nn);
    g->dev->upload(g->d_mat, dm, nn * sizeof(double));
    const std::vector<double> cen(centres, centres + 3LL * n);
    g->df->giao_k_mat(g->d_mat, cen, dvk);
    g->dev->download(vk, dvk, 3 * nn * sizeof(double));
  });
}

int ldft_gto_gamma_lagrangian_nmr_ex(ldft_gto* g, const double* co, int nocc, const double* co_act, int noc,
                                     const double* c_core, int ncore, const double* cv, int nv, const double* c1,
                                     const double* gam0, const double* gam1, const double* centres, int need_mag,
                                     double* l0_ai, double* l1_ai, double* l0_ic, double* l1_ic) {
  return guarded_on(g, [&] {
    const bool mag = (need_mag != 0);
    if (g->mgpu) {
      const std::vector<double> cen(centres, centres + 3LL * g->orb.nsph);
      g->mgpu->gamma_lagrangian_nmr(co, nocc, co_act, noc, c_core, ncore, cv, nv, mag ? c1 : nullptr, gam0,
                                    mag ? gam1 : nullptr, cen, l0_ai, mag ? l1_ai : nullptr, l0_ic,
                                    mag ? l1_ic : nullptr, mag);
      return;
    }
    LDFT_REQUIRE(g->df, "gto: gamma_lagrangian_nmr requires dense DF");
    const int n = g->df->nao();
    const int neff = g->df->naux();
    const i64 nn = static_cast<i64>(n) * n;
    const i64 n_gam = static_cast<i64>(neff) * noc * nv;
    const i64 n_ai = static_cast<i64>(nocc) * nv;
    const i64 n_ic = static_cast<i64>(ncore) * noc;
    // Gamma, its half-transformed products (ns noc neff each) and the occupied B blocks, plus integral scratch.
    const i64 want = 4 * n_gam + (8LL * n + 5LL * nocc) * noc * g->df->naux_raw();
    const gto::PostScfArenaGuard guard(*g->df, static_cast<std::size_t>(want) * sizeof(double) + (1ULL << 30));
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dco = (nocc > 0) ? ar.alloc<double>(static_cast<i64>(n) * nocc) : nullptr;
    double* dco_act = (noc > 0) ? ar.alloc<double>(static_cast<i64>(n) * noc) : nullptr;
    double* dc_core = (ncore > 0) ? ar.alloc<double>(static_cast<i64>(n) * ncore) : nullptr;
    double* dcv = (nv > 0) ? ar.alloc<double>(static_cast<i64>(n) * nv) : nullptr;
    double* dc1 = mag ? ar.alloc<double>(3 * nn) : nullptr;
    double* dgam0 = (n_gam > 0) ? ar.alloc<double>(n_gam) : nullptr;
    double* dgam1 = (mag && n_gam > 0) ? ar.alloc<double>(3 * n_gam) : nullptr;
    double* dl0_ai = (n_ai > 0) ? ar.alloc<double>(n_ai) : nullptr;
    double* dl1_ai = (mag && n_ai > 0) ? ar.alloc<double>(3 * n_ai) : nullptr;
    double* dl0_ic = (n_ic > 0) ? ar.alloc<double>(n_ic) : nullptr;
    double* dl1_ic = (mag && n_ic > 0) ? ar.alloc<double>(3 * n_ic) : nullptr;
    if (dco) g->dev->upload(dco, co, static_cast<std::size_t>(n) * nocc * sizeof(double));
    if (dco_act) g->dev->upload(dco_act, co_act, static_cast<std::size_t>(n) * noc * sizeof(double));
    if (dc_core) g->dev->upload(dc_core, c_core, static_cast<std::size_t>(n) * ncore * sizeof(double));
    if (dcv) g->dev->upload(dcv, cv, static_cast<std::size_t>(n) * nv * sizeof(double));
    if (dc1) g->dev->upload(dc1, c1, static_cast<std::size_t>(3 * nn) * sizeof(double));
    if (dgam0) g->dev->upload(dgam0, gam0, static_cast<std::size_t>(n_gam) * sizeof(double));
    if (dgam1) g->dev->upload(dgam1, gam1, static_cast<std::size_t>(3 * n_gam) * sizeof(double));
    const std::vector<double> cen(centres, centres + 3LL * n);
    g->df->gamma_lagrangian_nmr(dco, nocc, dco_act, noc, dc_core, ncore, dcv, nv, dc1, dgam0, dgam1, cen, dl0_ai,
                                dl1_ai, dl0_ic, dl1_ic, mag);
    if (dl0_ai) g->dev->download(l0_ai, dl0_ai, static_cast<std::size_t>(n_ai) * sizeof(double));
    if (dl1_ai) g->dev->download(l1_ai, dl1_ai, static_cast<std::size_t>(3 * n_ai) * sizeof(double));
    if (dl0_ic) g->dev->download(l0_ic, dl0_ic, static_cast<std::size_t>(n_ic) * sizeof(double));
    if (dl1_ic) g->dev->download(l1_ic, dl1_ic, static_cast<std::size_t>(3 * n_ic) * sizeof(double));
  });
}

int ldft_gto_gamma_lagrangian_nmr(ldft_gto* g, const double* co, int nocc, const double* co_act, int noc,
                                  const double* c_core, int ncore, const double* cv, int nv, const double* c1,
                                  const double* gam0, const double* gam1, const double* centres, double* l0_ai,
                                  double* l1_ai, double* l0_ic, double* l1_ic) {
  return ldft_gto_gamma_lagrangian_nmr_ex(g, co, nocc, co_act, noc, c_core, ncore, cv, nv, c1, gam0, gam1, centres, 1,
                                          l0_ai, l1_ai, l0_ic, l1_ic);
}

int ldft_gto_fxc_set_ref(ldft_gto* g, const double* x0, int ncol0) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->fxc_set_ref(x0, ncol0);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    ArenaScope sc(g->dev->arena());
    double* dx0 = (ncol0 > 0 && x0) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol0) : nullptr;
    if (dx0) g->dev->upload(dx0, x0, static_cast<std::size_t>(n) * ncol0 * sizeof(double));
    g->grid->fxc_set_ref(dx0, ncol0);
  });
}

int ldft_gto_fxc_apply(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dx,
                       const double* dy, int ncol_d, double h, int proj_right, double* v) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->set_exchange_single(g->single);
      g->mgpu->fxc_apply({kind, x_scale, c_scale, omega}, dx, dy, ncol_d, h, v, proj_right != 0);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    g->grid->set_single(g->single);
    if (ncol_d <= 0) {
      LDFT_REQUIRE(proj_right == 0, "gto: fxc_apply(proj_right) requires ncol_d > 0");
      g->dev->upload(g->d_mat, dx, static_cast<std::size_t>(nn) * sizeof(double));
      g->grid->fxc_apply({kind, x_scale, c_scale, omega}, g->d_mat, nullptr, 0, h, g->d_out, false);
      g->dev->download(v, g->d_out, static_cast<std::size_t>(nn) * sizeof(double));
    } else {
      double* ddx = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol_d);
      double* ddy = (dy == dx) ? ddx : g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol_d);
      g->dev->upload(ddx, dx, static_cast<std::size_t>(n) * ncol_d * sizeof(double));
      if (ddy != ddx) g->dev->upload(ddy, dy, static_cast<std::size_t>(n) * ncol_d * sizeof(double));
      if (proj_right != 0) {
        double* dv = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol_d);
        g->grid->fxc_apply({kind, x_scale, c_scale, omega}, ddx, ddy, ncol_d, h, dv, true);
        g->dev->download(v, dv, static_cast<std::size_t>(n) * ncol_d * sizeof(double));
      } else {
        g->grid->fxc_apply({kind, x_scale, c_scale, omega}, ddx, ddy, ncol_d, h, g->d_out, false);
        g->dev->download(v, g->d_out, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }
  });
}

int ldft_gto_fxc_giao(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dm_delta,
                      double h, double* v) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->fxc_giao({kind, x_scale, c_scale, omega}, dm_delta, h, v);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dv = g->dev->arena().alloc<double>(3 * nn);
    g->dev->upload(g->d_mat, dm_delta, static_cast<std::size_t>(nn) * sizeof(double));
    g->grid->fxc_giao({kind, x_scale, c_scale, omega}, g->d_mat, h, dv);
    g->dev->download(v, dv, static_cast<std::size_t>(3 * nn) * sizeof(double));
  });
}

int ldft_gto_grad_jk_ex(ldft_gto* g, const double* x, int ncol, double hyb, double j_scale, const double* p_corr,
                        double* h_ao, double* h_aux) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: grad_jk requires single-GPU dense DF");
    const bool combined = g->df->combined_exchange();
    LDFT_REQUIRE(combined || g->df->naux() == g->df->naux_raw(), "gto: grad_jk requires uncompressed DF");
    const int n = g->df->nao(), na = g->df->naux_raw();
    const i64 nn = static_cast<i64>(n) * n;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dpc = p_corr ? ar.alloc<double>(nn) : nullptr;
    double* ho = ar.alloc<double>(3LL * n);
    double* ha = ar.alloc<double>(3LL * na);
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dpc) g->dev->upload(dpc, p_corr, static_cast<std::size_t>(nn) * sizeof(double));
    if (combined) {
      LDFT_REQUIRE(dx && j_scale == 0 && hyb == 1, "gto: combined exchange needs occupied factors and unit K only");
      g->df->grad_exchange(dx, ncol, dpc, ho, ha);
    } else {
      g->df->grad_jk(dx, dx ? ncol : 0, hyb, ho, ha, j_scale, dpc);
    }
    g->dev->download(h_ao, ho, 3LL * n * sizeof(double));
    g->dev->download(h_aux, ha, 3LL * na * sizeof(double));
  });
}

int ldft_gto_grad_jk_uks_ex(ldft_gto* g, const double* dm_tot, const double* ca, int na, const double* cb, int nb,
                            double hyb, double j_scale, const double* pa_corr, const double* pb_corr,
                            double* h_ao, double* h_aux) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: grad_jk_uks requires single-GPU dense DF");
    LDFT_REQUIRE(!g->df->combined_exchange() && g->df->naux() == g->df->naux_raw(),
                 "gto: grad_jk_uks requires uncompressed DF");
    const int n = g->df->nao(), nau = g->df->naux();
    const i64 nn = static_cast<i64>(n) * n;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* ddm = dm_tot ? g->d_mat : nullptr;
    double* dca = (na > 0 && ca) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dcb = (nb > 0 && cb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    double* dpa = pa_corr ? ar.alloc<double>(nn) : nullptr;
    double* dpb = pb_corr ? ar.alloc<double>(nn) : nullptr;
    double* ho = ar.alloc<double>(3LL * n);
    double* ha = ar.alloc<double>(3LL * nau);
    if (ddm) g->dev->upload(ddm, dm_tot, static_cast<std::size_t>(nn) * sizeof(double));
    if (dca) g->dev->upload(dca, ca, static_cast<i64>(n) * na * sizeof(double));
    if (dcb) g->dev->upload(dcb, cb, static_cast<i64>(n) * nb * sizeof(double));
    if (dpa) g->dev->upload(dpa, pa_corr, static_cast<std::size_t>(nn) * sizeof(double));
    if (dpb) g->dev->upload(dpb, pb_corr, static_cast<std::size_t>(nn) * sizeof(double));
    g->df->grad_jk_uks(ddm, dca, dca ? na : 0, dcb, dcb ? nb : 0, hyb, ho, ha, j_scale, dpa, dpb);
    g->dev->download(h_ao, ho, 3LL * n * sizeof(double));
    g->dev->download(h_aux, ha, 3LL * nau * sizeof(double));
  });
}

int ldft_gto_grad_corr_uks(ldft_gto* g, const double* co_a, int noc_a, const double* cv_a, int nv_a,
                           const double* b0_a, const double* gam0_a, const double* co_b, int noc_b, const double* cv_b,
                           int nv_b, const double* b0_b, const double* gam0_b, double* h_ao, double* h_aux) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: grad_corr requires single-GPU dense DF");
    LDFT_REQUIRE(g->df->naux() == g->df->naux_raw(), "gto: grad_corr requires uncompressed DF");
    const int n = g->df->nao(), nau = g->df->naux();
    const bool has_a = (noc_a > 0 && nv_a > 0 && co_a && cv_a && b0_a && gam0_a);
    const bool has_b = (noc_b > 0 && nv_b > 0 && co_b && cv_b && b0_b && gam0_b);
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dcoa = has_a ? ar.alloc<double>(static_cast<i64>(n) * noc_a) : nullptr;
    double* dcva = has_a ? ar.alloc<double>(static_cast<i64>(n) * nv_a) : nullptr;
    double* db0a = has_a ? ar.alloc<double>(static_cast<i64>(nau) * noc_a * nv_a) : nullptr;
    double* dg0a = has_a ? ar.alloc<double>(static_cast<i64>(nau) * noc_a * nv_a) : nullptr;
    double* dcob = has_b ? ar.alloc<double>(static_cast<i64>(n) * noc_b) : nullptr;
    double* dcvb = has_b ? ar.alloc<double>(static_cast<i64>(n) * nv_b) : nullptr;
    double* db0b = has_b ? ar.alloc<double>(static_cast<i64>(nau) * noc_b * nv_b) : nullptr;
    double* dg0b = has_b ? ar.alloc<double>(static_cast<i64>(nau) * noc_b * nv_b) : nullptr;
    double* ho = ar.alloc<double>(3LL * n);
    double* ha = ar.alloc<double>(3LL * nau);
    if (has_a) {
      g->dev->upload(dcoa, co_a, static_cast<std::size_t>(n) * noc_a * sizeof(double));
      g->dev->upload(dcva, cv_a, static_cast<std::size_t>(n) * nv_a * sizeof(double));
      g->dev->upload(db0a, b0_a, static_cast<std::size_t>(nau) * noc_a * nv_a * sizeof(double));
      g->dev->upload(dg0a, gam0_a, static_cast<std::size_t>(nau) * noc_a * nv_a * sizeof(double));
    }
    if (has_b) {
      g->dev->upload(dcob, co_b, static_cast<std::size_t>(n) * noc_b * sizeof(double));
      g->dev->upload(dcvb, cv_b, static_cast<std::size_t>(n) * nv_b * sizeof(double));
      g->dev->upload(db0b, b0_b, static_cast<std::size_t>(nau) * noc_b * nv_b * sizeof(double));
      g->dev->upload(dg0b, gam0_b, static_cast<std::size_t>(nau) * noc_b * nv_b * sizeof(double));
    }
    g->df->grad_corr_uks(dcoa, has_a ? noc_a : 0, dcva, has_a ? nv_a : 0, db0a, dg0a,
                         dcob, has_b ? noc_b : 0, dcvb, has_b ? nv_b : 0, db0b, dg0b, ho, ha);
    g->dev->download(h_ao, ho, 3LL * n * sizeof(double));
    g->dev->download(h_aux, ha, 3LL * nau * sizeof(double));
  });
}

int ldft_gto_grad_corr(ldft_gto* g, const double* co_act, int noc, const double* cv, int nv, const double* b0_ia,
                       const double* gam0, double* h_ao, double* h_aux) {
  return ldft_gto_grad_corr_uks(g, co_act, noc, cv, nv, b0_ia, gam0, nullptr, 0, nullptr, 0, nullptr, nullptr,
                                h_ao, h_aux);
}

int ldft_gto_xc_grad_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x, int ncol,
                        int natm, const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                        const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: invalid XC gradient kind " << kind);
    if (g->mgpu) {
      const int n = g->orb.nsph, np = g->mgpu->grid_npoints();
      LDFT_REQUIRE(np > 0, "gto mgpu: no grid");
      const double e = g->mgpu->xc_grad({kind, x_scale, c_scale, omega}, x, ncol, natm,
                                        std::vector<double>(atoms, atoms + 3LL * natm),
                                        std::vector<int>(ao_atom, ao_atom + n), std::vector<int>(owner, owner + np),
                                        std::vector<double>(vol, vol + np),
                                        std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
      if (exc) *exc = e;
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    const double e = g->grid->xc_grad({kind, x_scale, c_scale, omega}, dx, dx ? ncol : 0, natm,
                                      std::vector<double>(atoms, atoms + 3LL * natm),
                                      std::vector<int>(ao_atom, ao_atom + n), std::vector<int>(owner, owner + np),
                                      std::vector<double>(vol, vol + np),
                                      std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_xc_grad_uks_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                            int na, const double* xb, int nb, int natm, const double* atoms, const int* ao_atom,
                            const int* owner, const double* vol, const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: UKS XC gradient requires a single GPU");
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: invalid UKS XC gradient kind " << kind);
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    const double e = g->grid->xc_grad_uks({kind, x_scale, c_scale, omega}, dxa, dxa ? na : 0, dxb, dxb ? nb : 0, natm,
                                          std::vector<double>(atoms, atoms + 3LL * natm),
                                          std::vector<int>(ao_atom, ao_atom + n), std::vector<int>(owner, owner + np),
                                          std::vector<double>(vol, vol + np),
                                          std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_xc_grad_relaxed(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                             int ncol, const double* p_corr, double h, int natm, const double* atoms,
                             const int* ao_atom, const int* owner, const double* vol, const double* radii_a,
                             double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: xc_grad_relaxed requires a single GPU");
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: invalid XC gradient kind " << kind);
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    const i64 nn = static_cast<i64>(n) * n;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dpc = p_corr ? ar.alloc<double>(nn) : nullptr;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dpc) g->dev->upload(dpc, p_corr, static_cast<std::size_t>(nn) * sizeof(double));
    const double e = g->grid->xc_grad_relaxed({kind, x_scale, c_scale, omega}, dx, dx ? ncol : 0, dpc, h, natm,
                                              std::vector<double>(atoms, atoms + 3LL * natm),
                                              std::vector<int>(ao_atom, ao_atom + n),
                                              std::vector<int>(owner, owner + np), std::vector<double>(vol, vol + np),
                                              std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm),
                                              grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_xc_grad_relaxed_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* xa,
                                 int na, const double* xb, int nb, const double* pa_corr, const double* pb_corr,
                                 double h, int natm, const double* atoms, const int* ao_atom, const int* owner,
                                 const double* vol, const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: xc_grad_relaxed_uks requires a single GPU");
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoXcKindMax, "gto: invalid UKS XC gradient kind " << kind);
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    const i64 nn = static_cast<i64>(n) * n;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    double* dpa = pa_corr ? ar.alloc<double>(nn) : nullptr;
    double* dpb = pb_corr ? ar.alloc<double>(nn) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    if (dpa) g->dev->upload(dpa, pa_corr, static_cast<std::size_t>(nn) * sizeof(double));
    if (dpb) g->dev->upload(dpb, pb_corr, static_cast<std::size_t>(nn) * sizeof(double));
    const double e = g->grid->xc_grad_relaxed_uks(
        {kind, x_scale, c_scale, omega}, dxa, dxa ? na : 0, dxb, dxb ? nb : 0, dpa, dpb, h, natm,
        std::vector<double>(atoms, atoms + 3LL * natm), std::vector<int>(ao_atom, ao_atom + n),
        std::vector<int>(owner, owner + np), std::vector<double>(vol, vol + np),
        std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_drpa_grad_density(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                               const double* ev, const double* omegas, const double* weights, int nomega,
                               double* p0_oo, double* p0_vv, double* gam0) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->dev, "gto: drpa_grad_density requires a single-GPU handle");
    gto::drpa_grad_density(*g->dev, naux, noc, nv, b0_ia, eo_act, ev, omegas, weights, nomega, p0_oo, p0_vv, gam0);
  });
}

int ldft_gto_drpa_grad_density_uks(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                                   const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                                   const double* ev_b, const double* omegas, const double* weights, int nomega,
                                   double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b,
                                   double* gam0_b) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->dev, "gto: drpa_grad_density_uks requires a single-GPU handle");
    gto::drpa_grad_density_uks(*g->dev, naux, noc_a, nv_a, b0_a, eo_a, ev_a, noc_b, nv_b, b0_b, eo_b, ev_b, omegas,
                               weights, nomega, p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b);
  });
}

int ldft_gto_mp2_grad_density(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* eo_act,
                              const double* ev, double c_os, double c_ss, int reg_mode, double reg_param,
                              int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->dev, "gto: mp2_grad_density requires a single-GPU handle");
    gto::mp2_grad_density(*g->dev, naux, noc, nv, b0_ia, eo_act, ev, c_os, c_ss, reg_mode, reg_param, p0_oo, p0_vv,
                          gam0, max_tile_mb);
  });
}

int ldft_gto_mp2_os_ab_grad_density(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* eo_a,
                                    const double* ev_a, int noc_b, int nv_b, const double* b0_b, const double* eo_b,
                                    const double* ev_b, double c_os, int reg_mode, double reg_param, int max_tile_mb,
                                    double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b, double* p0_vv_b,
                                    double* gam0_b) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->dev, "gto: mp2_os_ab_grad_density requires a single-GPU handle");
    gto::mp2_os_ab_grad_density(*g->dev, naux, noc_a, nv_a, b0_a, eo_a, ev_a, noc_b, nv_b, b0_b, eo_b, ev_b, c_os,
                                reg_mode, reg_param, p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b, max_tile_mb);
  });
}

int ldft_gto_drpa_nmr_response_ex(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                                  const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                                  const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                                  int xring_mode, int need_mag, int max_tile_mb, int nranks, const int* gpus,
                                  int* layout, double* compute, double* p0_oo, double* p0_vv, double* gam0,
                                  double* p1_oo, double* p1_vv, double* gam1) {
  return guarded_on(g, [&] {
    Device& dev = g->mgpu ? g->mgpu->root_device() : *g->dev;
    const gto::RpaDistribution dist{nranks, gpus, layout, compute};
    gto::drpa_nmr_response_ex(dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights, nomega,
                              complex_rpa_mode, xring_mode, need_mag != 0, max_tile_mb, p0_oo, p0_vv, gam0, p1_oo,
                              p1_vv, gam1, (nranks > 1 && gpus) ? &dist : nullptr);
  });
}

int ldft_gto_drpa_nmr_response_uks(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                                   const double* eo_a, const double* ev_a, const double* f1_oo_a, const double* f1_vv_a,
                                   int noc_b, int nv_b, const double* b0_b, const double* b1_b, const double* eo_b,
                                   const double* ev_b, const double* f1_oo_b, const double* f1_vv_b,
                                   const double* omegas, const double* weights, int nomega, int complex_rpa_mode,
                                   int xring_mode, int need_mag, int max_tile_mb, int nranks, const int* gpus,
                                   int* layout, double* compute, double* p0_oo_a, double* p0_vv_a, double* gam0_a,
                                   double* p0_oo_b, double* p0_vv_b, double* gam0_b, double* p1_oo_a, double* p1_vv_a,
                                   double* gam1_a, double* p1_oo_b, double* p1_vv_b, double* gam1_b) {
  return guarded_on(g, [&] {
    Device& dev = g->mgpu ? g->mgpu->root_device() : *g->dev;
    const gto::RpaDistribution dist{nranks, gpus, layout, compute};
    gto::drpa_nmr_response_uks(dev, naux, noc_a, nv_a, b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a, noc_b, nv_b, b0_b,
                               b1_b, eo_b, ev_b, f1_oo_b, f1_vv_b, omegas, weights, nomega, complex_rpa_mode,
                               xring_mode, need_mag != 0, max_tile_mb, p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b,
                               gam0_b, p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
                               (nranks > 1 && gpus) ? &dist : nullptr);
  });
}

int ldft_gto_mp2_nmr_response_ex(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                                 const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                                 double c_os, double c_ss, int reg_mode, double reg_param, int need_mag,
                                 int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo,
                                 double* p1_vv, double* gam1) {
  return guarded_on(g, [&] {
    Device& dev = g->mgpu ? g->mgpu->root_device() : *g->dev;
    gto::mp2_nmr_response_ex(dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, reg_mode,
                             reg_param, need_mag != 0, max_tile_mb, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1);
  });
}

int ldft_gto_mp2_os_ab_nmr_response(ldft_gto* g, int naux, int noc_a, int nv_a, const double* b0_a, const double* b1_a,
                                    const double* eo_a, const double* ev_a, const double* f1_oo_a,
                                    const double* f1_vv_a, int noc_b, int nv_b, const double* b0_b, const double* b1_b,
                                    const double* eo_b, const double* ev_b, const double* f1_oo_b,
                                    const double* f1_vv_b, double c_os, int reg_mode, double reg_param, int need_mag,
                                    int max_tile_mb, double* p0_oo_a, double* p0_vv_a, double* gam0_a, double* p0_oo_b,
                                    double* p0_vv_b, double* gam0_b, double* p1_oo_a, double* p1_vv_a, double* gam1_a,
                                    double* p1_oo_b, double* p1_vv_b, double* gam1_b) {
  return guarded_on(g, [&] {
    Device& dev = g->mgpu ? g->mgpu->root_device() : *g->dev;
    gto::mp2_os_ab_nmr_response(dev, naux, noc_a, nv_a, b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a, noc_b, nv_b, b0_b,
                                b1_b, eo_b, ev_b, f1_oo_b, f1_vv_b, c_os, reg_mode, reg_param, need_mag != 0,
                                max_tile_mb, p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b, p1_oo_a, p1_vv_a,
                                gam1_a, p1_oo_b, p1_vv_b, gam1_b);
  });
}

int ldft_gto_fxc_set_ref_uks(ldft_gto* g, const double* xa0, int na0, const double* xb0, int nb0) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->fxc_set_ref_uks(xa0, na0, xb0, nb0);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    ArenaScope sc(g->dev->arena());
    double* dxa = (na0 > 0 && xa0) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * na0) : nullptr;
    double* dxb = (nb0 > 0 && xb0) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * nb0) : nullptr;
    if (dxa) g->dev->upload(dxa, xa0, static_cast<std::size_t>(n) * na0 * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb0, static_cast<std::size_t>(n) * nb0 * sizeof(double));
    g->grid->fxc_set_ref_uks(dxa, na0, dxb, nb0);
  });
}

int ldft_gto_fxc_apply_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dxa,
                           const double* dya, int na_d, const double* dxb, const double* dyb, int nb_d, double h,
                           int proj_right, double* va, double* vb) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->set_exchange_single(g->single);
      g->mgpu->fxc_apply_uks({kind, x_scale, c_scale, omega}, dxa, dya, na_d, dxb, dyb, nb_d, h, va, vb,
                             proj_right != 0);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    g->grid->set_single(g->single);
    if (na_d < 0 && nb_d < 0) {
      LDFT_REQUIRE(proj_right == 0, "gto: fxc_apply_uks(proj_right) requires factor mode");
      double* dma = dxa ? ar.alloc<double>(nn) : nullptr;
      double* dmb = dxb ? ar.alloc<double>(nn) : nullptr;
      if (dma) g->dev->upload(dma, dxa, static_cast<std::size_t>(nn) * sizeof(double));
      if (dmb) g->dev->upload(dmb, dxb, static_cast<std::size_t>(nn) * sizeof(double));
      double* dva = ar.alloc<double>(nn);
      double* dvb = ar.alloc<double>(nn);
      g->grid->fxc_apply_uks({kind, x_scale, c_scale, omega}, dma, nullptr, -1, dmb, nullptr, -1, h, dva, dvb, false);
      g->dev->download(va, dva, static_cast<std::size_t>(nn) * sizeof(double));
      g->dev->download(vb, dvb, static_cast<std::size_t>(nn) * sizeof(double));
    } else {
      double* ddxa = (na_d > 0 && dxa) ? ar.alloc<double>(static_cast<i64>(n) * na_d) : nullptr;
      double* ddya = (na_d > 0 && dya) ? ((dya == dxa) ? ddxa : ar.alloc<double>(static_cast<i64>(n) * na_d)) : nullptr;
      double* ddxb = (nb_d > 0 && dxb) ? ar.alloc<double>(static_cast<i64>(n) * nb_d) : nullptr;
      double* ddyb = (nb_d > 0 && dyb) ? ((dyb == dxb) ? ddxb : ar.alloc<double>(static_cast<i64>(n) * nb_d)) : nullptr;
      if (ddxa) g->dev->upload(ddxa, dxa, static_cast<std::size_t>(n) * na_d * sizeof(double));
      if (ddya && ddya != ddxa) g->dev->upload(ddya, dya, static_cast<std::size_t>(n) * na_d * sizeof(double));
      if (ddxb) g->dev->upload(ddxb, dxb, static_cast<std::size_t>(n) * nb_d * sizeof(double));
      if (ddyb && ddyb != ddxb) g->dev->upload(ddyb, dyb, static_cast<std::size_t>(n) * nb_d * sizeof(double));
      const i64 out_a = (proj_right != 0) ? (static_cast<i64>(n) * na_d) : nn;
      const i64 out_b = (proj_right != 0) ? (static_cast<i64>(n) * nb_d) : nn;
      double* dva = (out_a > 0) ? ar.alloc<double>(out_a) : nullptr;
      double* dvb = (out_b > 0) ? ar.alloc<double>(out_b) : nullptr;
      g->grid->fxc_apply_uks({kind, x_scale, c_scale, omega}, ddxa, ddya, na_d, ddxb, ddyb, nb_d, h, dva, dvb,
                             proj_right != 0);
      if (dva) g->dev->download(va, dva, static_cast<std::size_t>(out_a) * sizeof(double));
      if (dvb) g->dev->download(vb, dvb, static_cast<std::size_t>(out_b) * sizeof(double));
    }
  });
}

int ldft_gto_fxc_giao_uks(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* dma_delta,
                          const double* dmb_delta, double h, double* va, double* vb) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->fxc_giao_uks({kind, x_scale, c_scale, omega}, dma_delta, dmb_delta, h, va, vb);
      return;
    }
    LDFT_REQUIRE(g->grid, "gto: no grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dma = dma_delta ? ar.alloc<double>(nn) : nullptr;
    double* dmb = dmb_delta ? ar.alloc<double>(nn) : nullptr;
    if (dma) g->dev->upload(dma, dma_delta, static_cast<std::size_t>(nn) * sizeof(double));
    if (dmb) g->dev->upload(dmb, dmb_delta, static_cast<std::size_t>(nn) * sizeof(double));
    double* dva = ar.alloc<double>(3 * nn);
    double* dvb = ar.alloc<double>(3 * nn);
    g->grid->fxc_giao_uks({kind, x_scale, c_scale, omega}, dma, dmb, h, dva, dvb);
    g->dev->download(va, dva, static_cast<std::size_t>(3 * nn) * sizeof(double));
    g->dev->download(vb, dvb, static_cast<std::size_t>(3 * nn) * sizeof(double));
  });
}

int ldft_gto_thc_new_ex(ldft_gto* g_lr, int nmu, const double* points, const double* ao_centers, ldft_gto* g_full,
                        double tikhonov, double sr_omega, double sr_pair_thr, double sr_rcut_mult, int build_mag,
                        int theta_only, ldft_gto_thc** out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(out != nullptr, "gto_thc: null output handle pointer");
    *out = nullptr;
    LDFT_REQUIRE(g_lr && g_lr->df && !g_lr->mgpu, "gto_thc: g_lr must be a single-GPU stored dense DF handle");
    LDFT_REQUIRE(!g_lr->df->direct(), "gto_thc: g_lr must use stored B (not direct mode)");
    LDFT_REQUIRE(nmu > 0 && points != nullptr, "gto_thc: invalid THC grid points");
    if (g_full) {
      LDFT_REQUIRE(g_full->df && !g_full->mgpu, "gto_thc: g_full must be a single-GPU stored dense DF handle");
      LDFT_REQUIRE(!g_full->df->direct(), "gto_thc: g_full must use stored B (not direct mode)");
      LDFT_REQUIRE(g_full->dev->id() == g_lr->dev->id(), "gto_thc: g_full and g_lr must reside on the same GPU");
    }
    const int dev_id = g_lr->dev->id();
    OnGpu bind(dev_id);
    gto::ThcOptions opt{};
    if (tikhonov > 0.0) opt.tikhonov = tikhonov;
    opt.sr_omega = sr_omega;
    if (sr_pair_thr >= 0.0) opt.sr_pair_thr = sr_pair_thr;
    if (sr_rcut_mult > 0.0) opt.sr_rcut_mult = sr_rcut_mult;
    opt.build_mag = (build_mag != 0);
    opt.theta_only = (theta_only != 0);
    std::vector<double> pts(points, points + 4LL * nmu);
    auto h = std::make_unique<ldft_gto_thc>();
    h->ordinal = dev_id;
    h->thc = std::make_unique<gto::GtoThc>(*g_lr->dev, *g_lr->df, pts, ao_centers,
                                           g_full ? g_full->df.get() : nullptr, opt);
    *out = h.release();
  });
}

int ldft_gto_thc_new(ldft_gto* g_lr, int nmu, const double* points, const double* ao_centers, ldft_gto* g_full,
                     double tikhonov, double sr_omega, double sr_pair_thr, double sr_rcut_mult, int build_mag,
                     ldft_gto_thc** out) {
  return ldft_gto_thc_new_ex(g_lr, nmu, points, ao_centers, g_full, tikhonov, sr_omega, sr_pair_thr, sr_rcut_mult,
                             build_mag, 0, out);
}

void ldft_gto_thc_free(ldft_gto_thc* t) {
  if (t) {
    (void)ldft::guarded([&] {
      OnGpu bind(t->ordinal);
      delete t;
    });
  }
}

int ldft_gto_thc_info(ldft_gto_thc* t, int* nmu, int* sr_npairs) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(t && t->thc, "gto_thc: null THC handle");
    if (nmu) *nmu = t->thc->nmu();
    if (sr_npairs) *sr_npairs = t->thc->sr_npairs();
  });
}

int ldft_gto_thc_info_ex(ldft_gto_thc* t, int* nmu, int* sr_npairs, int* solver_mode, double* solve_residual) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(t && t->thc, "gto_thc: null THC handle");
    if (nmu) *nmu = t->thc->nmu();
    if (sr_npairs) *sr_npairs = t->thc->sr_npairs();
    if (solver_mode) *solver_mode = t->thc->ao_solver_mode();
    if (solve_residual) *solve_residual = t->thc->ao_solve_residual();
  });
}

int ldft_gto_df_sigma2_os_mp2(ldft_gto* g, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, int reg_kind, double reg_param, int use_f32,
                              int nranks, const int* gpus, double* ec_os) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(g && g->df && !g->mgpu, "gto: df_sigma2_os_mp2 requires single-GPU stored dense DF");
    LDFT_REQUIRE(!g->df->direct(), "gto: df_sigma2_os_mp2 requires stored B (not direct mode)");
    OnGpu bind(g->ordinal);
    LocalRpaDist d;
    d.init(g->dev->id(), nranks, gpus, "df_sigma2_os_mp2");
    const double val = gto::df_sigma2_os_mp2(*g->df, co, nocc, cv, nvirt, eps_o, eps_v,
                                             gto::RpaReg{reg_kind, reg_param}, use_f32 != 0, d.ptr);
    if (ec_os) *ec_os = val;
  });
}

int ldft_gto_df_sigma2_os_mp2_uks(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  int reg_kind, double reg_param, int use_f32, int nranks, const int* gpus,
                                  double* ec_os) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(g && g->df && !g->mgpu, "gto: df_sigma2_os_mp2_uks requires single-GPU stored dense DF");
    LDFT_REQUIRE(!g->df->direct(), "gto: df_sigma2_os_mp2_uks requires stored B (not direct mode)");
    OnGpu bind(g->ordinal);
    LocalRpaDist d;
    d.init(g->dev->id(), nranks, gpus, "df_sigma2_os_mp2_uks");
    const double val = gto::df_sigma2_os_mp2_uks(*g->df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b,
                                                 nvirtb, eps_ob, eps_vb, gto::RpaReg{reg_kind, reg_param}, use_f32 != 0,
                                                 d.ptr);
    if (ec_os) *ec_os = val;
  });
}

static void write_rpa_timings(const gto::RpaResult& r, double* timings) {
  if (!timings) return;
  timings[0] = r.t_bia;
  timings[1] = r.t_scale;
  timings[2] = r.t_gemm;
  timings[3] = r.t_chol;
  timings[4] = r.t_xring;
}

int ldft_gto_thc_lr_rpa_xring(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, const double* omegas, const double* weights,
                              int nomega, double spin_factor, int xring_mode, int use_f32, int nranks, const int* gpus,
                              double* ec_drpa, double* ec_xring, double* ec_os_mp2, double* timings) {
  return guarded_thc(t, [&] {
    LocalRpaDist d;
    d.init(t->thc->dev().id(), nranks, gpus, "thc_lr_rpa_xring");
    const auto r = gto::thc_lr_rpa_xring(*t->thc, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega,
                                         spin_factor, xring_mode, use_f32 != 0, d.ptr);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
    write_rpa_timings(r, timings);
  });
}

int ldft_gto_thc_lr_rpa_xring_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  const double* omegas, const double* weights, int nomega, int xring_mode, int use_f32,
                                  int nranks, const int* gpus, double* ec_drpa, double* ec_xring, double* ec_os_mp2,
                                  double* timings) {
  return guarded_thc(t, [&] {
    LocalRpaDist d;
    d.init(t->thc->dev().id(), nranks, gpus, "thc_lr_rpa_xring_uks");
    const auto r = gto::thc_lr_rpa_xring_uks(*t->thc, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b,
                                             nvirtb, eps_ob, eps_vb, omegas, weights, nomega, xring_mode, use_f32 != 0,
                                             d.ptr);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
    write_rpa_timings(r, timings);
  });
}

int ldft_gto_thc_sr_cross_mp2(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, int reg_kind, double reg_param,
                              double spin_factor, int use_f32, int nranks, const int* gpus, double* ec_os_mp2,
                              double* ec_ss_mp2, double* timings) {
  return guarded_thc(t, [&] {
    LocalRpaDist d;
    d.init(t->thc->dev().id(), nranks, gpus, "thc_sr_cross_mp2");
    const auto r = gto::thc_sr_cross_mp2(*t->thc, co, nocc, cv, nvirt, eps_o, eps_v, gto::RpaReg{reg_kind, reg_param},
                                         spin_factor, use_f32 != 0, d.ptr);
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
    if (ec_ss_mp2) *ec_ss_mp2 = r.ec_ss_mp2;
    write_rpa_timings(r, timings);
  });
}

int ldft_gto_thc_sr_cross_mp2_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  int reg_kind, double reg_param, int use_f32, int nranks, const int* gpus,
                                  double* ec_os_mp2, double* ec_ss_mp2, double* timings) {
  return guarded_thc(t, [&] {
    LocalRpaDist d;
    d.init(t->thc->dev().id(), nranks, gpus, "thc_sr_cross_mp2_uks");
    const auto r = gto::thc_sr_cross_mp2_uks(*t->thc, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b,
                                             nvirtb, eps_ob, eps_vb, gto::RpaReg{reg_kind, reg_param}, use_f32 != 0,
                                             d.ptr);
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
    if (ec_ss_mp2) *ec_ss_mp2 = r.ec_ss_mp2;
    write_rpa_timings(r, timings);
  });
}

int ldft_gto_thc_drpa_grad_dz(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, const double* omegas, const double* weights,
                              int nomega, double spin_factor, int xring_mode, double* p0_oo, double* p0_vv,
                              double* ec_drpa, double* ec_xring) {
  return guarded_thc(t, [&] {
    const auto r = gto::thc_drpa_grad_dz(*t->thc, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega,
                                         spin_factor, xring_mode, nullptr, p0_oo, p0_vv, nullptr);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
  });
}

int ldft_gto_thc_drpa_grad_dz_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  const double* omegas, const double* weights, int nomega, int xring_mode,
                                  double* p0_oo_a, double* p0_vv_a, double* p0_oo_b, double* p0_vv_b,
                                  double* ec_drpa, double* ec_xring) {
  return guarded_thc(t, [&] {
    const auto r = gto::thc_drpa_grad_dz_uks(*t->thc, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b,
                                             nvirtb, eps_ob, eps_vb, omegas, weights, nomega, xring_mode, nullptr,
                                             p0_oo_a, p0_vv_a, p0_oo_b, p0_vv_b, nullptr);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
  });
}

int ldft_gto_thc_nmr_response(ldft_gto_thc* t, const double* co, int nocc, const double* cv, int nvirt,
                              const double* eps_o, const double* eps_v, const double* c1_o, const double* c1_v,
                              const double* f1_oo, const double* f1_vv, const double* omegas, const double* weights,
                              int nomega, double spin_factor, int need_mag, double* p0_oo, double* p0_vv,
                              double* p1_oo, double* p1_vv) {
  return guarded_thc(t, [&] {
    gto::thc_nmr_response(*t->thc, co, nocc, cv, nvirt, eps_o, eps_v, c1_o, c1_v, f1_oo, f1_vv, omegas, weights, nomega,
                          spin_factor, need_mag != 0, p0_oo, p0_vv, p1_oo, p1_vv);
  });
}

int ldft_gto_thc_nmr_response_uks(ldft_gto_thc* t, const double* co_a, int nocca, const double* cv_a, int nvirta,
                                  const double* eps_oa, const double* eps_va, const double* c1_oa, const double* c1_va,
                                  const double* f1_ooa, const double* f1_vva, const double* co_b, int noccb,
                                  const double* cv_b, int nvirtb, const double* eps_ob, const double* eps_vb,
                                  const double* c1_ob, const double* c1_vb, const double* f1_oob, const double* f1_vvb,
                                  const double* omegas, const double* weights, int nomega, int need_mag,
                                  double* p0_oo_a, double* p0_vv_a, double* p0_oo_b, double* p0_vv_b,
                                  double* p1_oo_a, double* p1_vv_a, double* p1_oo_b, double* p1_vv_b) {
  return guarded_thc(t, [&] {
    gto::thc_nmr_response_uks(*t->thc, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, c1_oa, c1_va, f1_ooa, f1_vva, co_b,
                              noccb, cv_b, nvirtb, eps_ob, eps_vb, c1_ob, c1_vb, f1_oob, f1_vvb, omegas, weights,
                              nomega, need_mag != 0, p0_oo_a, p0_vv_a, p0_oo_b, p0_vv_b, p1_oo_a, p1_vv_a, p1_oo_b,
                              p1_vv_b);
  });
}

int ldft_gto_vxc_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo, double omega_c_hi,
                    double c_mr_os, const double* x, const double* y, int ncol, double* v, double* exc, double* nelec) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: requires single-GPU grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dx = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    double* dy = (y == x) ? dx : g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dy != dx) g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    g->grid->set_single(g->single);
    g->grid->set_mode(g->xc_mode);
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    const auto r = g->grid->vxc(xc, dx, dy, ncol, g->d_out, nullptr);
    g->dev->download(v, g->d_out, nn * sizeof(double));
    *exc = r.first;
    *nelec = r.second;
  });
}

int ldft_gto_vxc_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                        double omega_c_hi, double c_mr_os, const double* xa, const double* ya, int ncola,
                        const double* xb, const double* yb, int ncolb, double* va, double* vb, double* exc,
                        double* nelec) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: requires single-GPU grid");
    LDFT_REQUIRE(ncola >= 0 && ncolb >= 0, "gto_v7: invalid UKS factor columns");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dxa = ncola > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncola) : nullptr;
    double* dya = (ncola > 0 && ya != xa) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncola) : dxa;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * ncola * sizeof(double));
    if (dya && dya != dxa) g->dev->upload(dya, ya, static_cast<i64>(n) * ncola * sizeof(double));
    double* dxb = ncolb > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncolb) : nullptr;
    double* dyb = (ncolb > 0 && yb != xb) ? g->dev->arena().alloc<double>(static_cast<i64>(n) * ncolb) : dxb;
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * ncolb * sizeof(double));
    if (dyb && dyb != dxb) g->dev->upload(dyb, yb, static_cast<i64>(n) * ncolb * sizeof(double));
    double* dvb = g->dev->arena().alloc<double>(nn);
    g->grid->set_single(g->single);
    g->grid->set_mode(g->xc_mode);
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    const auto r = g->grid->vxc_uks(xc, dxa, dya, ncola, dxb, dyb, ncolb, g->d_out, dvb);
    g->dev->download(va, g->d_out, nn * sizeof(double));
    g->dev->download(vb, dvb, nn * sizeof(double));
    *exc = r.first;
    *nelec = r.second;
  });
}

int ldft_gto_vxc_giao_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                         double omega_c_hi, double c_mr_os, const double* x, const double* y, int ncol, double* v) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: GIAO requires single-GPU grid");
    const int n = g->orb.nsph;
    const i64 n3 = 3LL * n * n;
    ArenaScope sc(g->dev->arena());
    double* dx = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    double* dy = (y == x) ? dx : g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol);
    double* dv = g->dev->arena().alloc<double>(n3);
    g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dy != dx) g->dev->upload(dy, y, static_cast<i64>(n) * ncol * sizeof(double));
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    g->grid->vxc_giao(xc, dx, dy, ncol, dv);
    g->dev->download(v, dv, n3 * sizeof(double));
  });
}

int ldft_gto_vxc_giao_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                             double omega_c_hi, double c_mr_os, const double* xa, int na, const double* xb, int nb,
                             double* va, double* vb) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: UKS GIAO requires single-GPU grid");
    const int n = g->orb.nsph;
    const i64 n3 = 3LL * n * n;
    ArenaScope sc(g->dev->arena());
    double* dxa = na > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = nb > 0 ? g->dev->arena().alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    double* dva = g->dev->arena().alloc<double>(n3);
    double* dvb = g->dev->arena().alloc<double>(n3);
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    g->grid->vxc_giao_uks(xc, dxa, na, dxb, nb, dva, dvb);
    g->dev->download(va, dva, n3 * sizeof(double));
    g->dev->download(vb, dvb, n3 * sizeof(double));
  });
}

int ldft_gto_vxc_giao_current_rhs_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                                     double omega_c_hi, double c_mr_os, const double* x, int ncol, const double* l_oo,
                                     double* v_curr) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: current_rhs requires single-GPU grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dloo = (ncol > 0 && l_oo) ? ar.alloc<double>(3LL * n * ncol) : nullptr;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dloo) g->dev->upload(dloo, l_oo, 3LL * n * ncol * sizeof(double));
    double* dv = ar.alloc<double>(3 * nn);
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    g->grid->vxc_giao_current_rhs(xc, dx, ncol, dloo, dv);
    g->dev->download(v_curr, dv, 3 * nn * sizeof(double));
  });
}

int ldft_gto_fxc_apply_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                          double omega_c_hi, double c_mr_os, const double* dx, const double* dy, int ncol_d, double h,
                          int proj_right, double* v) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: fxc_apply requires single-GPU grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    g->grid->set_single(g->single);
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    if (ncol_d <= 0) {
      LDFT_REQUIRE(proj_right == 0, "gto_v7: fxc_apply(proj_right) requires ncol_d > 0");
      g->dev->upload(g->d_mat, dx, static_cast<std::size_t>(nn) * sizeof(double));
      g->grid->fxc_apply(xc, g->d_mat, nullptr, 0, h, g->d_out, false);
      g->dev->download(v, g->d_out, static_cast<std::size_t>(nn) * sizeof(double));
    } else {
      double* ddx = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol_d);
      double* ddy = (dy == dx) ? ddx : g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol_d);
      g->dev->upload(ddx, dx, static_cast<std::size_t>(n) * ncol_d * sizeof(double));
      if (ddy != ddx) g->dev->upload(ddy, dy, static_cast<std::size_t>(n) * ncol_d * sizeof(double));
      if (proj_right != 0) {
        double* dv = g->dev->arena().alloc<double>(static_cast<i64>(n) * ncol_d);
        g->grid->fxc_apply(xc, ddx, ddy, ncol_d, h, dv, true);
        g->dev->download(v, dv, static_cast<std::size_t>(n) * ncol_d * sizeof(double));
      } else {
        g->grid->fxc_apply(xc, ddx, ddy, ncol_d, h, g->d_out, false);
        g->dev->download(v, g->d_out, static_cast<std::size_t>(nn) * sizeof(double));
      }
    }
  });
}

int ldft_gto_fxc_giao_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                         double omega_c_hi, double c_mr_os, const double* dm_delta, double h, double* v) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: fxc_giao requires single-GPU grid");
    const int n = g->orb.nsph;
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    double* dv = g->dev->arena().alloc<double>(3 * nn);
    g->dev->upload(g->d_mat, dm_delta, static_cast<std::size_t>(nn) * sizeof(double));
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    g->grid->fxc_giao(xc, g->d_mat, h, dv);
    g->dev->download(v, dv, static_cast<std::size_t>(3 * nn) * sizeof(double));
  });
}

int ldft_gto_fxc_inner_v8(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                          double omega_c_hi, double c_mr_os, const double* co, int occ, int* ready) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid && ready, "gto_v8: fxc_inner requires single-GPU grid and status");
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    *ready = g->grid->fxc_inner_configure(xc, co, (g->window_source || xc.x_sr2_scale == 0.) ? occ : 0);
  });
}

int ldft_gto_fxc_inner_apply_v8(ldft_gto* g, const double* dx, int occ, double* v) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v8: fxc_inner_apply requires single-GPU grid");
    g->grid->fxc_inner_apply(dx, occ, v);
  });
}

int ldft_gto_fxc_project_v8(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                            double omega_c_hi, double c_mr_os, const double* dm, const double* right, int occ,
                            int magnetic, double h, double* v, int* ready) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid && ready, "gto_v8: fxc_project requires single-GPU grid and status");
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    *ready = g->grid->fxc_project(xc, dm, right, occ, magnetic != 0, h, v);
  });
}

int ldft_gto_fxc_project_v10(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                             double omega_c_hi, double c_mr_os, const double* dm_or_cx, const double* right, int occ,
                             int magnetic, double h, double* v, int* ready, double* points, int npts, double ratio) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->window_source && g->grid && ready && points, "gto_v10: missing shared-window grid");
    *ready = 0;
    auto& ar = g->dev->arena();
    const auto bytes = 5LL * npts * sizeof(double);
    if (npts <= 0 || npts != g->grid->npoints() || bytes + 256 > ar.capacity() - ar.used()) return;
    ArenaScope scope(ar);
    auto* delta = ar.alloc<double>(5LL * npts);
    if (magnetic) g->dev->upload(delta, points, bytes);
    else g->dev->zero(delta, bytes);  // Chunks without active AOs have identically zero response.
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    *ready = g->grid->fxc_project(xc, dm_or_cx, right, occ, magnetic != 0, h, v, delta, ratio);
    if (*ready && !magnetic) g->dev->download(points, delta, bytes);
  });
}

int ldft_gto_xc_grad_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                        double omega_c_hi, double c_mr_os, const double* x, int ncol, int natm, const double* atoms,
                        const int* ao_atom, const int* owner, const double* vol, const double* radii_a, double* grad,
                        double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: xc_grad requires single-GPU grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    const double e = g->grid->xc_grad(xc, dx, dx ? ncol : 0, natm, std::vector<double>(atoms, atoms + 3LL * natm),
                                      std::vector<int>(ao_atom, ao_atom + n), std::vector<int>(owner, owner + np),
                                      std::vector<double>(vol, vol + np),
                                      std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_xc_grad_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                            double omega_c_hi, double c_mr_os, const double* xa, int na, const double* xb, int nb,
                            int natm, const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                            const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: xc_grad_uks requires single-GPU grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    const double e = g->grid->xc_grad_uks(xc, dxa, dxa ? na : 0, dxb, dxb ? nb : 0, natm,
                                          std::vector<double>(atoms, atoms + 3LL * natm),
                                          std::vector<int>(ao_atom, ao_atom + n), std::vector<int>(owner, owner + np),
                                          std::vector<double>(vol, vol + np),
                                          std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_xc_grad_relaxed_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                                double omega_c_hi, double c_mr_os, const double* x, int ncol, const double* p_corr,
                                double h, int natm, const double* atoms, const int* ao_atom, const int* owner,
                                const double* vol, const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: xc_grad_relaxed requires single-GPU grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    const i64 nn = static_cast<i64>(n) * n;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dx = (ncol > 0 && x) ? ar.alloc<double>(static_cast<i64>(n) * ncol) : nullptr;
    double* dpc = p_corr ? ar.alloc<double>(nn) : nullptr;
    if (dx) g->dev->upload(dx, x, static_cast<i64>(n) * ncol * sizeof(double));
    if (dpc) g->dev->upload(dpc, p_corr, static_cast<std::size_t>(nn) * sizeof(double));
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    const double e = g->grid->xc_grad_relaxed(xc, dx, dx ? ncol : 0, dpc, h, natm,
                                              std::vector<double>(atoms, atoms + 3LL * natm),
                                              std::vector<int>(ao_atom, ao_atom + n),
                                              std::vector<int>(owner, owner + np), std::vector<double>(vol, vol + np),
                                              std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm),
                                              grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_xc_grad_relaxed_uks_v7(ldft_gto* g, double x_scale, double c_scale, double omega_x, double omega_c_lo,
                                    double omega_c_hi, double c_mr_os, const double* xa, int na, const double* xb,
                                    int nb, const double* pa_corr, const double* pb_corr, double h, int natm,
                                    const double* atoms, const int* ao_atom, const int* owner, const double* vol,
                                    const double* radii_a, double* grad, double* exc) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->grid, "gto_v7: xc_grad_relaxed_uks requires single-GPU grid");
    const int n = g->orb.nsph, np = g->grid->npoints();
    const i64 nn = static_cast<i64>(n) * n;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dxa = (na > 0 && xa) ? ar.alloc<double>(static_cast<i64>(n) * na) : nullptr;
    double* dxb = (nb > 0 && xb) ? ar.alloc<double>(static_cast<i64>(n) * nb) : nullptr;
    double* dpa = pa_corr ? ar.alloc<double>(nn) : nullptr;
    double* dpb = pb_corr ? ar.alloc<double>(nn) : nullptr;
    if (dxa) g->dev->upload(dxa, xa, static_cast<i64>(n) * na * sizeof(double));
    if (dxb) g->dev->upload(dxb, xb, static_cast<i64>(n) * nb * sizeof(double));
    if (dpa) g->dev->upload(dpa, pa_corr, static_cast<std::size_t>(nn) * sizeof(double));
    if (dpb) g->dev->upload(dpb, pb_corr, static_cast<std::size_t>(nn) * sizeof(double));
    const auto xc = g->xc_v7(x_scale, c_scale, omega_x, omega_c_lo, omega_c_hi, c_mr_os);
    const double e = g->grid->xc_grad_relaxed_uks(
        xc, dxa, dxa ? na : 0, dxb, dxb ? nb : 0, dpa, dpb, h, natm,
        std::vector<double>(atoms, atoms + 3LL * natm), std::vector<int>(ao_atom, ao_atom + n),
        std::vector<int>(owner, owner + np), std::vector<double>(vol, vol + np),
        std::vector<double>(radii_a, radii_a + static_cast<i64>(natm) * natm), grad);
    if (exc) *exc = e;
  });
}

int ldft_gto_v7_corr_ex(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                        const double* eps_o_act, const double* eps_v, const double* points, int npoints,
                        double omega_lo, double omega_hi, double sigma2, const double* omegas, const double* weights,
                        int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut, double* out_e, double* out_t) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v7_corr: requires single-GPU dense DF fit_j");
    const auto r = gto::ri_v7_corr(*g->df, co_full, nocc_full, ncore, cv, nvirt, eps_o_act, eps_v, points, npoints,
                                   omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, fxc_mode,
                                   pgg_rho_cut);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_v7_corr(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                     const double* eps_o_act, const double* eps_v, const double* points, int npoints, double omega_lo,
                     double omega_hi, double sigma2, const double* omegas, const double* weights, int nomega,
                     int ozaki_slices, double* out_e, double* out_t) {
  return ldft_gto_v7_corr_ex(g, co_full, nocc_full, ncore, cv, nvirt, eps_o_act, eps_v, points, npoints, omega_lo,
                             omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, gto::kDysonIsoPgg, 1e-6, out_e,
                             out_t);
}

int ldft_gto_v7_corr_uks_ex(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                            int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                            int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                            const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                            double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                            int fxc_mode, double pgg_rho_cut, double* out_e, double* out_t) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v7_corr_uks: requires single-GPU dense DF fit_j");
    const auto r = gto::ri_v7_corr_uks(*g->df, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act, eps_va,
                                       co_b_full, noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb, points,
                                       npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices,
                                       fxc_mode, pgg_rho_cut);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_v7_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         double* out_e, double* out_t) {
  return ldft_gto_v7_corr_uks_ex(g, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act, eps_va, co_b_full,
                                 noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb, points, npoints, omega_lo,
                                 omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, gto::kDysonIsoPgg, 1e-6,
                                 out_e, out_t);
}

int ldft_gto_thc_v7_corr(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                         const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                         const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                         double pgg_rho_cut, double* out_e, double* out_t) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_thc_v7_corr: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(thc && thc->thc, "gto_thc_v7_corr: null THC handle");
    LDFT_REQUIRE(thc->ordinal == g->ordinal, "gto_thc_v7_corr: fit_j and thc must reside on the same GPU");
    const auto r = gto::thc_v7_corr(*g->df, *thc->thc, co_full, nocc_full, ncore, cv, nvirt, eps_o_act, eps_v, points,
                                    npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices,
                                    fxc_mode, pgg_rho_cut);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_thc_v7_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             double* out_e, double* out_t) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_thc_v7_corr_uks: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(thc && thc->thc, "gto_thc_v7_corr_uks: null THC handle");
    LDFT_REQUIRE(thc->ordinal == g->ordinal, "gto_thc_v7_corr_uks: fit_j and thc must reside on the same GPU");
    const auto r = gto::thc_v7_corr_uks(*g->df, *thc->thc, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act,
                                        eps_va, co_b_full, noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb,
                                        points, npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega,
                                        ozaki_slices, fxc_mode, pgg_rho_cut);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_v7_last_stats(ldft_gto* g, double* timings_d, int nt_d, int* counts_i, int nc_i,
                           unsigned long long* arena_hw, int nhw) {
  return guarded_on(g, [&] {
    const auto& r = g->last_v7;
    if (timings_d && nt_d > 0) {
      const double tv[14] = {r.t_grid,     r.t_bia,          r.t_dyson,     r.t_mros,       r.t_thc_ao_build,
                             r.t_vfac,     r.t_pi0,          r.t_pi0_factor, r.t_x_build,   r.t_syevd,
                             r.t_trace,    r.t_drpa,         r.t_pgg_setup, r.t_pgg_eval};
      const int n = std::min(nt_d, 14);
      for (int i = 0; i < n; ++i) timings_d[i] = tv[i];
    }
    if (counts_i && nc_i > 0) {
      const int cv[12] = {r.nbatches,   r.bmax,      r.ntau,        r.ri_panels,
                          r.ri_passes,  r.pgg_method, r.pgg_n_act,  r.pgg_r_used,
                          r.pgg_r_cap,  r.thc_nmu,   r.thc_solver_mode, r.tiled_ri};
      const int n = std::min(nc_i, 12);
      for (int i = 0; i < n; ++i) counts_i[i] = cv[i];
    }
    if (arena_hw && nhw > 0) {
      const unsigned long long hv[5] = {static_cast<unsigned long long>(r.arena_hw_start),
                                        static_cast<unsigned long long>(r.arena_hw_grid),
                                        static_cast<unsigned long long>(r.arena_hw_bia),
                                        static_cast<unsigned long long>(r.arena_hw_dyson),
                                        static_cast<unsigned long long>(r.arena_hw_mros)};
      const int n = std::min(nhw, 5);
      for (int i = 0; i < n; ++i) arena_hw[i] = hv[i];
    }
  });
}

int ldft_gto_v7_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, double* p0_oo,
                             double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1, double* m_v_lo,
                             double* m_v_hi, double* out_e) {
  return ldft_gto_v72_nmr_response(g, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, b0_ia, b1_ia, f1_oo_act, f1_vv,
                                  points, npoints, omegas, weights, nomega, omega_lo, omega_hi, c_mr_os, sigma2,
                                  fxc_mode, pgg_rho_cut, ralda_mode, include_dyson, include_mros, need_mag,
                                  ozaki_slices, gto::kMrLegacy, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, m_v_lo, m_v_hi,
                                  nullptr, out_e);
}

int ldft_gto_set_v72_xc(ldft_gto* g, double x_sr2_scale, double omega_x2, int mr_mode_xc) {
  return ldft_gto_set_v8_xc(g, x_sr2_scale, omega_x2, mr_mode_xc, 1.0);
}

int ldft_gto_set_v8_xc(ldft_gto* g, double x_sr2_scale, double omega_x2, int mr_mode_xc, double mr_beta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(mr_mode_xc == gto::kMrLegacy || mr_mode_xc == gto::kMrRingDiff || mr_mode_xc == gto::kMrLogRpa,
                 "gto_v8_xc: invalid mr_mode_xc " << mr_mode_xc);
    if (mr_mode_xc == gto::kMrLogRpa) {
      LDFT_REQUIRE(mr_beta > 0.0, "gto_v8_xc: mr_mode_xc=kMrLogRpa requires mr_beta > 0");
    }
    g->v72_x_sr2_scale = x_sr2_scale;
    g->v72_omega_x2 = omega_x2;
    g->v72_mr_mode_xc = mr_mode_xc;
    g->v72_mr_beta = (mr_beta > 0.0) ? mr_beta : 1.0;
    g->v72_mr_eta = 0.0;
  });
}

int ldft_gto_set_v9_xc(ldft_gto* g, double x_sr2_scale, double omega_x2, double mr_eta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(std::abs(mr_eta) < 9.0 / 32.0, "gto_v9_xc: requires |mr_eta| < 9/32");
    g->v72_x_sr2_scale = x_sr2_scale;
    g->v72_omega_x2 = omega_x2;
    g->v72_mr_mode_xc = mr_eta == 0.0 ? gto::kV72MrLogRpa : gto::kV9MrLogRpa;
    g->v72_mr_beta = 0.85;
    g->v72_mr_eta = mr_eta;
  });
}

int ldft_test_v9_ueg(double ra, double rb, double sigma, double tau, double mr_eta, double* out) {
  return guarded([&] {
    const double n = ra + rb;
    LDFT_REQUIRE(out && n > 0.0 && ra >= 0.0 && rb >= 0.0, "v9_ueg: invalid density or output");
    const double rs = 0.62035049089940001667 / std::cbrt(n);
    gto::ueg_v9_increment(rs, (ra - rb) / n, out[0], out[1], out[2]);
    gto::xcg_sr_r2scan_c_v7_uks(ra, rb, sigma, tau, 0.45, 2.60, 1.0, out[3], out[4], out[5], out[6],
                                 out[7], mr_eta == 0.0 ? gto::kV72MrLogRpa : gto::kV9MrLogRpa, 0.85, mr_eta);
  });
}

int ldft_gto_v72_corr(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                     const double* eps_o_act, const double* eps_v, const double* points, int npoints, double omega_lo,
                     double omega_hi, double sigma2, const double* omegas, const double* weights, int nomega,
                     int ozaki_slices, int fxc_mode, double pgg_rho_cut, int mr_mode, double* out_e, double* out_t) {
  return ldft_gto_v9_corr(g, co_full, nocc_full, ncore, cv, nvirt, eps_o_act, eps_v, points, npoints, omega_lo,
                          omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, fxc_mode, pgg_rho_cut, mr_mode,
                          out_e, out_t, 0.0);
}

int ldft_gto_v9_corr(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                     const double* eps_o_act, const double* eps_v, const double* points, int npoints, double omega_lo,
                     double omega_hi, double sigma2, const double* omegas, const double* weights, int nomega,
                     int ozaki_slices, int fxc_mode, double pgg_rho_cut, int mr_mode, double* out_e, double* out_t, double mr_eta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v9_corr: requires single-GPU dense DF fit_j");
    const auto r = gto::ri_v7_corr(*g->df, co_full, nocc_full, ncore, cv, nvirt, eps_o_act, eps_v, points, npoints,
                                   omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, fxc_mode,
                                   pgg_rho_cut, mr_mode, mr_eta);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_v72_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         int fxc_mode, double pgg_rho_cut, int mr_mode, double* out_e, double* out_t) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v72_corr_uks: requires single-GPU dense DF fit_j");
    const auto r = gto::ri_v7_corr_uks(*g->df, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act, eps_va,
                                       co_b_full, noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb, points,
                                       npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices,
                                       fxc_mode, pgg_rho_cut, mr_mode);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_v8_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         int fxc_mode, double pgg_rho_cut, int mr_mode, const double* s_ao, int sosex_mode,
                         double* out_e, double* out_t) {
  return ldft_gto_v9_corr_uks(g, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act, eps_va, co_b_full,
                              noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb, points, npoints, omega_lo,
                              omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, fxc_mode, pgg_rho_cut,
                              mr_mode, s_ao, sosex_mode, out_e, out_t, 0.0);
}

int ldft_gto_v9_corr_uks(ldft_gto* g, const double* co_a_full, int nocca_full, int ncore_a, const double* cv_a,
                         int nvirta, const double* eps_oa_act, const double* eps_va, const double* co_b_full,
                         int noccb_full, int ncore_b, const double* cv_b, int nvirtb, const double* eps_ob_act,
                         const double* eps_vb, const double* points, int npoints, double omega_lo, double omega_hi,
                         double sigma2, const double* omegas, const double* weights, int nomega, int ozaki_slices,
                         int fxc_mode, double pgg_rho_cut, int mr_mode, const double* s_ao, int sosex_mode,
                         double* out_e, double* out_t, double mr_eta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v9_corr_uks: requires single-GPU dense DF fit_j");
    const auto r = gto::ri_v7_corr_uks(*g->df, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act, eps_va,
                                       co_b_full, noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb, points,
                                       npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices,
                                       fxc_mode, pgg_rho_cut, mr_mode, s_ao, sosex_mode, mr_eta);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
      out_e[6] = r.ec_sosex;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_thc_v72_corr(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                         const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                         const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                         double pgg_rho_cut, int mr_mode, double* out_e, double* out_t) {
  return ldft_gto_thc_v9_corr(g, thc, co_full, nocc_full, ncore, cv, nvirt, eps_o_act, eps_v, points, npoints,
                              omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, fxc_mode,
                              pgg_rho_cut, mr_mode, out_e, out_t, 0.0);
}

int ldft_gto_thc_v9_corr(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                         const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                         const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                         const double* omegas, const double* weights, int nomega, int ozaki_slices, int fxc_mode,
                         double pgg_rho_cut, int mr_mode, double* out_e, double* out_t, double mr_eta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_thc_v9_corr: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(thc && thc->thc, "gto_thc_v9_corr: null THC handle");
    LDFT_REQUIRE(thc->ordinal == g->ordinal, "gto_thc_v9_corr: fit_j and thc must reside on the same GPU");
    const auto r = gto::thc_v7_corr(*g->df, *thc->thc, co_full, nocc_full, ncore, cv, nvirt, eps_o_act, eps_v, points,
                                    npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices,
                                    fxc_mode, pgg_rho_cut, mr_mode, mr_eta);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_thc_v72_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             int mr_mode, double* out_e, double* out_t) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_thc_v72_corr_uks: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(thc && thc->thc, "gto_thc_v72_corr_uks: null THC handle");
    LDFT_REQUIRE(thc->ordinal == g->ordinal, "gto_thc_v72_corr_uks: fit_j and thc must reside on the same GPU");
    const auto r = gto::thc_v7_corr_uks(*g->df, *thc->thc, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act,
                                        eps_va, co_b_full, noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb,
                                        points, npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega,
                                        ozaki_slices, fxc_mode, pgg_rho_cut, mr_mode);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_thc_v8_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             int mr_mode, const double* s_ao, int sosex_mode, double* out_e, double* out_t) {
  return ldft_gto_thc_v9_corr_uks(g, thc, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act, eps_va,
                                  co_b_full, noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb, points, npoints,
                                  omega_lo, omega_hi, sigma2, omegas, weights, nomega, ozaki_slices, fxc_mode,
                                  pgg_rho_cut, mr_mode, s_ao, sosex_mode, out_e, out_t, 0.0);
}

int ldft_gto_thc_v9_corr_uks(ldft_gto* g, ldft_gto_thc* thc, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices, int fxc_mode, double pgg_rho_cut,
                             int mr_mode, const double* s_ao, int sosex_mode, double* out_e, double* out_t, double mr_eta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_thc_v9_corr_uks: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(thc && thc->thc, "gto_thc_v9_corr_uks: null THC handle");
    LDFT_REQUIRE(thc->ordinal == g->ordinal, "gto_thc_v9_corr_uks: fit_j and thc must reside on the same GPU");
    const auto r = gto::thc_v7_corr_uks(*g->df, *thc->thc, co_a_full, nocca_full, ncore_a, cv_a, nvirta, eps_oa_act,
                                        eps_va, co_b_full, noccb_full, ncore_b, cv_b, nvirtb, eps_ob_act, eps_vb,
                                        points, npoints, omega_lo, omega_hi, sigma2, omegas, weights, nomega,
                                        ozaki_slices, fxc_mode, pgg_rho_cut, mr_mode, s_ao, sosex_mode, mr_eta);
    g->last_v7 = r;
    if (out_e) {
      out_e[0] = r.ec_drpa;
      out_e[1] = r.ec_dyson;
      out_e[2] = r.ec_mr_os;
      out_e[3] = r.ec_os_hi;
      out_e[4] = r.ec_os_lo;
      out_e[5] = r.x_min;
      out_e[6] = r.ec_sosex;
    }
    if (out_t) {
      out_t[0] = r.t_grid;
      out_t[1] = r.t_bia;
      out_t[2] = r.t_dyson;
      out_t[3] = r.t_mros;
    }
  });
}

int ldft_gto_v72_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, int mr_mode,
                             double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                             double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v72_nmr_response: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(mr_mode == gto::kMrLegacy || mr_mode == gto::kMrRingDiff || mr_mode == gto::kMrLogRpa,
                 "gto_v72_nmr_response: invalid mr_mode " << mr_mode);
    gto::V7NmrOpts opts;
    opts.omega_lo = omega_lo;
    opts.omega_hi = omega_hi;
    opts.c_mr_os = c_mr_os;
    opts.sigma2 = sigma2;
    opts.fxc_mode = fxc_mode;
    opts.pgg_rho_cut = pgg_rho_cut;
    opts.ralda_mode = ralda_mode;
    opts.include_dyson = (include_dyson != 0);
    opts.include_mros = (include_mros != 0);
    opts.need_mag = (need_mag != 0);
    opts.ozaki_slices = ozaki_slices;
    opts.mr_mode = mr_mode;
    opts.common_window = g->window_source;
    gto::v7_nmr_response_rks(*g->df, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, b0_ia, b1_ia, f1_oo_act, f1_vv,
                             points, npoints, omegas, weights, nomega, opts, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1,
                             m_v_lo, m_v_hi, out_e, m_k_aux);
  });
}

int ldft_gto_v7_nmr_response_ex(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv,
                                int nvirt, const double* eo_act, const double* ev, const double* b0_ia,
                                const double* b1_ia, const double* f1_oo_act, const double* f1_vv, const double* points,
                                int npoints, const double* omegas, const double* weights, int nomega, double omega_lo,
                                double omega_hi, double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut,
                                int ralda_mode, int include_dyson, int include_mros, int need_mag, int ozaki_slices,
                                double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                                double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v7_nmr_response_ex: requires single-GPU dense DF fit_j");
    gto::V7NmrOpts opts;
    opts.omega_lo = omega_lo;
    opts.omega_hi = omega_hi;
    opts.c_mr_os = c_mr_os;
    opts.sigma2 = sigma2;
    opts.fxc_mode = fxc_mode;
    opts.pgg_rho_cut = pgg_rho_cut;
    opts.ralda_mode = ralda_mode;
    opts.include_dyson = (include_dyson != 0);
    opts.include_mros = (include_mros != 0);
    opts.need_mag = (need_mag != 0);
    opts.ozaki_slices = ozaki_slices;
    gto::v7_nmr_response_rks(*g->df, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, b0_ia, b1_ia, f1_oo_act, f1_vv,
                             points, npoints, omegas, weights, nomega, opts, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1,
                             m_v_lo, m_v_hi, out_e, m_k_aux);
  });
}

int ldft_gto_v7_pgg_grad_rks(ldft_gto* g, const double* co_full, int nocc_full, const double* points, int npoints,
                             const int* owner, const double* vol, int natm, const double* atoms, const int* ao_atom,
                             const int* aux_atom, const double* radii_a, double omega_lo, int fxc_mode,
                             double pgg_rho_cut, const double* g_k_aux, double* v_pgg_ao, double* grad_atoms) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v7_pgg_grad_rks: requires single-GPU dense DF fit_j");
    gto::pgg_grad_rks(*g->df, co_full, nocc_full, points, npoints, owner, vol, natm, atoms, ao_atom, aux_atom, radii_a,
                      omega_lo, fxc_mode, pgg_rho_cut, g_k_aux, v_pgg_ao, grad_atoms);
  });
}

int ldft_gto_v7_pgg_nmr_rks(ldft_gto* g, const double* co_full, int nocc_full, const double* c1_o,
                            const double* ao_centers, const double* points, int npoints, double omega_lo, int fxc_mode,
                            double pgg_rho_cut, int current_mgga, const double* g_k_aux, double* v_pgg_0,
                            double* v_pgg_1) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v7_pgg_nmr_rks: requires single-GPU dense DF fit_j");
    gto::pgg_nmr_rks(*g->df, co_full, nocc_full, c1_o, ao_centers, points, npoints, omega_lo, fxc_mode, pgg_rho_cut,
                     current_mgga != 0, g_k_aux, v_pgg_0, v_pgg_1);
  });
}

int ldft_gto_thc_v7_response_rks(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                                 const double* cv, int nvirt, const double* eo_act, const double* ev,
                                 const double* c1_full, const double* f1_oo_act, const double* f1_vv,
                                 const double* points, int npoints, const double* omegas, const double* weights,
                                 int nomega, double omega_lo, double omega_hi, double c_mr_os, double sigma2,
                                 int fxc_mode, double pgg_rho_cut, int ralda_mode, int include_dyson, int include_mros,
                                 int need_mag, int ozaki_slices, int mr_mode, const int* thc_owner,
                                 const double* thc_vol, int natm,
                                 const double* atoms, const int* ao_atom, double* p0_oo, double* p0_vv, double* l0_ai,
                                 double* l0_ic, double* x_oo_act, double* y_ov, double* y_vv, double* p1_oo,
                                 double* p1_vv, double* l1_ai, double* l1_ic, double* m_v_lo, double* m_v_hi,
                                 double* m_k_aux, double* l_j_aux, double* grad_df_ao, double* grad_df_aux,
                                 double* grad_thc_atoms, double* out_e) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_thc_v7_response_rks: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(thc && thc->thc, "gto_thc_v7_response_rks: null THC handle");
    LDFT_REQUIRE(thc->ordinal == g->ordinal, "gto_thc_v7_response_rks: fit_j and thc must reside on the same GPU");
    LDFT_REQUIRE(mr_mode == gto::kMrLegacy || mr_mode == gto::kMrRingDiff || mr_mode == gto::kMrLogRpa,
                 "gto_thc_v7_response_rks: unsupported mr_mode (expected 0=legacy, 3=ring_diff, or 4=log_rpa)");
    gto::V7NmrOpts opts;
    opts.omega_lo = omega_lo;
    opts.omega_hi = omega_hi;
    opts.c_mr_os = c_mr_os;
    opts.sigma2 = sigma2;
    opts.fxc_mode = fxc_mode;
    opts.pgg_rho_cut = pgg_rho_cut;
    opts.ralda_mode = ralda_mode;
    opts.include_dyson = (include_dyson != 0);
    opts.include_mros = (include_mros != 0);
    opts.need_mag = (need_mag != 0);
    opts.ozaki_slices = ozaki_slices;
    opts.mr_mode = mr_mode;
    gto::thc_v7_response_rks(*g->df, *thc->thc, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, c1_full, f1_oo_act,
                             f1_vv, points, npoints, omegas, weights, nomega, opts, thc_owner, thc_vol, natm, atoms,
                             ao_atom, p0_oo, p0_vv, l0_ai, l0_ic, x_oo_act, y_ov, y_vv, p1_oo, p1_vv, l1_ai, l1_ic,
                             m_v_lo, m_v_hi, m_k_aux, l_j_aux, grad_df_ao, grad_df_aux, grad_thc_atoms, out_e);
  });
}

int ldft_gto_v10_nmr_projected(ldft_gto* g, const double* co, int nocc, int ncore, const double* cv, int nv,
                              const double* eo, const double* ev, const double* c1, const double* centres,
                              const double* f1_oo, const double* f1_vv, const double* om, const double* wt, int nq,
                              double lo, double hi, double c_mr, double beta, int ralda, int oz,
                              double* p0_oo, double* p0_vv, double* p1_oo, double* p1_vv,
                              double* l0_ai, double* l1_ai, double* l0_ic, double* l1_ic,
                              double* energy, double* e_omega, double* de_dw) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu && g->window_source && nocc + nv == g->df->nao() &&
                 nocc > ncore && ncore >= 0 && nv > 0 && nq > 0 && hi > lo && lo > 0.,
                 "gto_v10_nmr_projected: requires an active common-window J fit");
    LDFT_REQUIRE(co && cv && eo && ev && c1 && centres && om && wt && l0_ai && l1_ai &&
                 (!ncore || (l0_ic && l1_ic)), "gto_v10_nmr_projected: missing projection buffers");
    gto::V10NmrProjection projection{c1, centres, l0_ai, l1_ai, l0_ic, l1_ic};
    gto::V7NmrOpts opts;
    opts.omega_lo = lo;
    opts.omega_hi = hi;
    opts.c_mr_os = c_mr;
    opts.sigma2 = beta;
    opts.fxc_mode = gto::kDysonDrpa;
    opts.ralda_mode = ralda;
    opts.ozaki_slices = oz;
    opts.mr_mode = gto::kMrLogRpa;
    opts.common_window = true;
    opts.projection = &projection;
    opts.v_rank_thr = g->nmr_v_rank_thr;
    gto::v7_nmr_response_rks(*g->df, co, nocc, ncore, cv, nv, eo, ev, nullptr, nullptr, f1_oo, f1_vv,
                             nullptr, 0, om, wt, nq, opts, p0_oo, p0_vv, nullptr, p1_oo, p1_vv, nullptr,
                             nullptr, nullptr, energy, nullptr, e_omega, de_dw);
  });
}

int ldft_gto_v8_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, int mr_mode,
                             double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                             double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e, double* out_e_omega,
                             double* out_de_dw) {
  return ldft_gto_v9_nmr_response(g, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, b0_ia, b1_ia, f1_oo_act,
                                  f1_vv, points, npoints, omegas, weights, nomega, omega_lo, omega_hi, c_mr_os,
                                  sigma2, fxc_mode, pgg_rho_cut, ralda_mode, include_dyson, include_mros, need_mag,
                                  ozaki_slices, mr_mode, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, m_v_lo, m_v_hi,
                                  m_k_aux, out_e, out_e_omega, out_de_dw, 0.0);
}

int ldft_gto_v9_nmr_response(ldft_gto* g, const double* co_full, int nocc_full, int ncore, const double* cv, int nvirt,
                             const double* eo_act, const double* ev, const double* b0_ia, const double* b1_ia,
                             const double* f1_oo_act, const double* f1_vv, const double* points, int npoints,
                             const double* omegas, const double* weights, int nomega, double omega_lo, double omega_hi,
                             double c_mr_os, double sigma2, int fxc_mode, double pgg_rho_cut, int ralda_mode,
                             int include_dyson, int include_mros, int need_mag, int ozaki_slices, int mr_mode,
                             double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv, double* gam1,
                             double* m_v_lo, double* m_v_hi, double* m_k_aux, double* out_e, double* out_e_omega,
                             double* out_de_dw, double mr_eta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v9_nmr_response: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(mr_mode == gto::kMrLegacy || mr_mode == gto::kMrRingDiff || mr_mode == gto::kMrLogRpa,
                 "gto_v9_nmr_response: invalid mr_mode " << mr_mode);
    gto::V7NmrOpts opts;
    opts.omega_lo = omega_lo;
    opts.omega_hi = omega_hi;
    opts.c_mr_os = c_mr_os;
    opts.sigma2 = sigma2;
    opts.fxc_mode = fxc_mode;
    opts.pgg_rho_cut = pgg_rho_cut;
    opts.ralda_mode = ralda_mode;
    opts.include_dyson = (include_dyson != 0);
    opts.include_mros = (include_mros != 0);
    opts.need_mag = (need_mag != 0);
    opts.ozaki_slices = ozaki_slices;
    opts.mr_mode = mr_mode;
    opts.mr_eta = mr_eta;
    opts.common_window = g->window_source;
    opts.v_rank_thr = g->nmr_v_rank_thr;
    gto::v7_nmr_response_rks(*g->df, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, b0_ia, b1_ia, f1_oo_act, f1_vv,
                             points, npoints, omegas, weights, nomega, opts, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1,
                             m_v_lo, m_v_hi, out_e, m_k_aux, out_e_omega, out_de_dw);
  });
}

int ldft_gto_set_nmr_fast_opts(ldft_gto* g, int f32_int3c, int f32_giao_xc, double v_rank_thr) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(v_rank_thr >= 0.0 && v_rank_thr < 1.0, "gto_set_nmr_fast_opts: v_rank_thr must be in [0, 1)");
    g->nmr_f32_int3c = (f32_int3c != 0);
    g->nmr_f32_giao_xc = (f32_giao_xc != 0);
    g->nmr_v_rank_thr = v_rank_thr;
    if (g->df) g->df->set_f32_int3c(g->nmr_f32_int3c);
  });
}

int ldft_gto_v8_thc_response_rks(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                                 const double* cv, int nvirt, const double* eo_act, const double* ev,
                                 const double* c1_full, const double* f1_oo_act, const double* f1_vv,
                                 const double* points, int npoints, const double* omegas, const double* weights,
                                 int nomega, double omega_lo, double omega_hi, double c_mr_os, double sigma2,
                                 int fxc_mode, double pgg_rho_cut, int ralda_mode, int include_dyson, int include_mros,
                                 int need_mag, int ozaki_slices, int mr_mode, const int* thc_owner,
                                 const double* thc_vol, int natm, const double* atoms, const int* ao_atom,
                                 double* p0_oo, double* p0_vv, double* l0_ai, double* l0_ic, double* x_oo_act,
                                 double* y_ov, double* y_vv, double* p1_oo, double* p1_vv, double* l1_ai,
                                 double* l1_ic, double* m_v_lo, double* m_v_hi, double* m_k_aux, double* l_j_aux,
                                 double* grad_df_ao, double* grad_df_aux, double* grad_thc_atoms, double* out_e,
                                 double* out_e_omega, double* out_de_dw) {
  return ldft_gto_v9_thc_response_rks(g, thc, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, c1_full, f1_oo_act,
                                      f1_vv, points, npoints, omegas, weights, nomega, omega_lo, omega_hi, c_mr_os,
                                      sigma2, fxc_mode, pgg_rho_cut, ralda_mode, include_dyson, include_mros,
                                      need_mag, ozaki_slices, mr_mode, thc_owner, thc_vol, natm, atoms, ao_atom,
                                      p0_oo, p0_vv, l0_ai, l0_ic, x_oo_act, y_ov, y_vv, p1_oo, p1_vv, l1_ai, l1_ic,
                                      m_v_lo, m_v_hi, m_k_aux, l_j_aux, grad_df_ao, grad_df_aux, grad_thc_atoms,
                                      out_e, out_e_omega, out_de_dw, 0.0);
}

int ldft_gto_v9_thc_response_rks(ldft_gto* g, ldft_gto_thc* thc, const double* co_full, int nocc_full, int ncore,
                                 const double* cv, int nvirt, const double* eo_act, const double* ev,
                                 const double* c1_full, const double* f1_oo_act, const double* f1_vv,
                                 const double* points, int npoints, const double* omegas, const double* weights,
                                 int nomega, double omega_lo, double omega_hi, double c_mr_os, double sigma2,
                                 int fxc_mode, double pgg_rho_cut, int ralda_mode, int include_dyson, int include_mros,
                                 int need_mag, int ozaki_slices, int mr_mode, const int* thc_owner,
                                 const double* thc_vol, int natm, const double* atoms, const int* ao_atom,
                                 double* p0_oo, double* p0_vv, double* l0_ai, double* l0_ic, double* x_oo_act,
                                 double* y_ov, double* y_vv, double* p1_oo, double* p1_vv, double* l1_ai,
                                 double* l1_ic, double* m_v_lo, double* m_v_hi, double* m_k_aux, double* l_j_aux,
                                 double* grad_df_ao, double* grad_df_aux, double* grad_thc_atoms, double* out_e,
                                 double* out_e_omega, double* out_de_dw, double mr_eta) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df && !g->mgpu, "gto_v9_thc_response_rks: requires single-GPU dense DF fit_j");
    LDFT_REQUIRE(thc && thc->thc, "gto_v9_thc_response_rks: null THC handle");
    LDFT_REQUIRE(thc->ordinal == g->ordinal, "gto_v9_thc_response_rks: fit_j and thc must reside on the same GPU");
    LDFT_REQUIRE(mr_mode == gto::kMrLegacy || mr_mode == gto::kMrRingDiff || mr_mode == gto::kMrLogRpa,
                 "gto_v9_thc_response_rks: unsupported mr_mode " << mr_mode);
    gto::V7NmrOpts opts;
    opts.omega_lo = omega_lo;
    opts.omega_hi = omega_hi;
    opts.c_mr_os = c_mr_os;
    opts.sigma2 = sigma2;
    opts.fxc_mode = fxc_mode;
    opts.pgg_rho_cut = pgg_rho_cut;
    opts.ralda_mode = ralda_mode;
    opts.include_dyson = (include_dyson != 0);
    opts.include_mros = (include_mros != 0);
    opts.need_mag = (need_mag != 0);
    opts.ozaki_slices = ozaki_slices;
    opts.mr_mode = mr_mode;
    opts.mr_eta = mr_eta;
    gto::thc_v7_response_rks(*g->df, *thc->thc, co_full, nocc_full, ncore, cv, nvirt, eo_act, ev, c1_full, f1_oo_act,
                             f1_vv, points, npoints, omegas, weights, nomega, opts, thc_owner, thc_vol, natm, atoms,
                             ao_atom, p0_oo, p0_vv, l0_ai, l0_ic, x_oo_act, y_ov, y_vv, p1_oo, p1_vv, l1_ai, l1_ic,
                             m_v_lo, m_v_hi, m_k_aux, l_j_aux, grad_df_ao, grad_df_aux, grad_thc_atoms, out_e,
                             out_e_omega, out_de_dw);
  });
}

}  // extern "C"
