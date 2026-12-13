// Layer 5 (api): the native Gaussian-basis engine's C interface (PLAN.md section 14; include/loupdft_gto.h).
#include <memory>
#include <vector>

#include "core/gpu_api.hpp"
#include "api/guard.hpp"
#include "core/device.hpp"
#include "loupdft_gto.h"
#include "operators/gto_df.hpp"
#include "operators/gto_ldf.hpp"
#include "operators/gto_grid.hpp"
#include "operators/gto_snk.hpp"
#include "operators/gto_rpa.hpp"
#include "operators/gto_rpa_nmr.hpp"
#include "operators/gto_mgpu.hpp"
#include "numerics/blas.hpp"
#include "numerics/ozaki.hpp"
#include "numerics/dense_solver.hpp"
#include "core/arena.hpp"

#include <cstdio>
#include <cstdlib>

using namespace ldft;

struct ldft_gto {
  int ordinal = -1;
  int grid_points = 0, cosx_points = 0;
  std::unique_ptr<Device> dev;
  std::unique_ptr<gto::GtoDf> df;
  std::unique_ptr<gto::GtoLdf> ldf;
  std::unique_ptr<gto::GtoGrid> grid;
  std::unique_ptr<gto::GtoSnK> snk;
  std::unique_ptr<gto::GtoMgpu> mgpu;
  bool single = false;  // early SCF cycles: K and the XC product in FP32
  int xc_mode = 0;      // GtoGrid::set_mode
  gto::HostBasis orb;  // Cartesian offsets set
  double* d_mat = nullptr;  // nao x nao scratch (persistent)
  double* d_out = nullptr;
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

template <class F>
int guarded_on(ldft_gto* g, F&& f) noexcept {
  return ldft::guarded([&] {
    OnGpu bind(g->ordinal);
    f();
  });
}

gto::HostBasis host_basis(int nshell, const int* si, const double* sd, const double* exps, const double* coefs,
                          const double* c2s, int nsph) {
  gto::HostBasis h;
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
  int nc = 0;
  for (const auto& x : h.shells) nc += (x.l + 1) * (x.l + 2) / 2;
  h.c2s.assign(c2s, c2s + static_cast<std::size_t>(nc) * nsph);
  h.nsph = nsph;
  return h;
}

}  // namespace

extern "C" {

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
    OnGpu bind(gpu);
    auto g = std::make_unique<ldft_gto>();
    g->dev = std::make_unique<Device>(static_cast<std::size_t>(arena_gib * (1ULL << 30)));
    g->ordinal = g->dev->id();
    if (const char* emu = std::getenv("LOUPDFT_GTO_GEMM_EMU")) {
      int mode = 0, bits = 0;
      std::sscanf(emu, "%d,%d", &mode, &bits);
      g->dev->set_gemm_emulation(mode, bits);
      if (mode == 3) g->dev->calibrate_gemm_emulation();
    }
    g->orb = host_basis(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao);
    int nc = 0;
    for (auto& x : g->orb.shells) {
      x.cart = nc;
      nc += (x.l + 1) * (x.l + 2) / 2;
    }
    g->df = std::make_unique<gto::GtoDf>(*g->dev, g->orb,
                                         host_basis(nauxshell, aux_int, aux_dbl, aux_exps, aux_coefs, aux_c2s, naux),
                                         omega);
    const i64 nn = static_cast<i64>(nao) * nao;
    g->d_mat = g->dev->arena().alloc<double>(nn);
    g->d_out = g->dev->arena().alloc<double>(nn);
    *out = g.release();
  });
}

int ldft_gto_create_local(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                          const double* coefs, const double* c2s, int nao, int nauxshell, const int* aux_int,
                          const double* aux_dbl, const double* aux_exps, const double* aux_coefs,
                          const double* aux_c2s, int naux, double arena_gib, double rdom_bohr, double pair_cut,
                          double lindep, ldft_gto** out) {
  return ldft::guarded([&] {
    auto g = std::make_unique<ldft_gto>();
    g->dev = std::make_unique<Device>(static_cast<std::size_t>(arena_gib * (1ULL << 30)));
    g->ordinal = g->dev->id();
    if (const char* emu = std::getenv("LOUPDFT_GTO_GEMM_EMU")) {
      int mode = 0, bits = 0;
      std::sscanf(emu, "%d,%d", &mode, &bits);
      g->dev->set_gemm_emulation(mode, bits);
      if (mode == 3) g->dev->calibrate_gemm_emulation();
    }
    g->orb = host_basis(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao);
    int nc = 0;
    for (auto& x : g->orb.shells) {
      x.cart = nc;
      nc += (x.l + 1) * (x.l + 2) / 2;
    }
    const double rd = rdom_bohr > 0.0 ? rdom_bohr : gto::GtoLdf::kDefaultRdomBohr;
    const double pc = pair_cut > 0.0 ? pair_cut : gto::GtoLdf::kDefaultPairCut;
    const double ld = lindep > 0.0 ? lindep : gto::GtoLdf::kDefaultLindep;
    g->ldf = std::make_unique<gto::GtoLdf>(*g->dev, g->orb,
                                           host_basis(nauxshell, aux_int, aux_dbl, aux_exps, aux_coefs, aux_c2s, naux),
                                           rd, pc, ld);
    const i64 nn = static_cast<i64>(nao) * nao;
    g->d_mat = g->dev->arena().alloc<double>(nn);
    g->d_out = g->dev->arena().alloc<double>(nn);
    *out = g.release();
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
    auto g = std::make_unique<ldft_gto>();
    g->orb = host_basis(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao);
    int nc = 0;
    for (auto& x : g->orb.shells) {
      x.cart = nc;
      nc += (x.l + 1) * (x.l + 2) / 2;
    }
    std::vector<int> ids = parse_gpu_list(gpus ? gpus : "");
    g->mgpu = std::make_unique<gto::GtoMgpu>(
        std::move(ids), g->orb, host_basis(nauxshell, aux_int, aux_dbl, aux_exps, aux_coefs, aux_c2s, naux), arena_gib);
    *out = g.release();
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
  if (g) guarded_on(g, [&] { delete g; });
}

int ldft_gto_metric(ldft_gto* g, double* out) {
  return guarded_on(g, [&] {
    const std::vector<double> m = g->mgpu ? g->mgpu->metric() : (g->ldf ? g->ldf->metric() : g->df->metric());
    std::copy(m.begin(), m.end(), out);
  });
}

int ldft_gto_build_df(ldft_gto* g, const double* w) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      const int n = g->mgpu->naux();
      g->mgpu->build(std::vector<double>(w, w + static_cast<std::size_t>(n) * n));
      return;
    }
    LDFT_REQUIRE(g->df, "gto: ldft_gto_build_df called on local DF handle");
    const int n = g->df->naux_raw();
    g->df->build(std::vector<double>(w, w + static_cast<std::size_t>(n) * n));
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
  return guarded_on(g, [&] {
    if (g->mgpu) {
      const unsigned long long db =
          static_cast<unsigned long long>(g->mgpu->npair()) * g->mgpu->naux() * sizeof(double);
      *dense_bytes = db;
      *sparse_bytes = db;
    } else if (g->ldf) {
      *sparse_bytes = static_cast<unsigned long long>(g->ldf->sparse_bytes());
      *dense_bytes = static_cast<unsigned long long>(g->ldf->dense_bytes());
    } else {
      const unsigned long long db =
          static_cast<unsigned long long>(g->df->npair()) * g->df->naux() * sizeof(double);
      *dense_bytes = db;
      *sparse_bytes = g->df->direct() ? 0ULL : db;
    }
  });
}

int ldft_gto_build_df_compressed(ldft_gto* g, const double* w, int naux_eff) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: compressed fitting requires single-GPU dense DF");
    const int nr = g->df->naux_raw();
    LDFT_REQUIRE(naux_eff > 0 && naux_eff <= nr, "gto: invalid compressed naux_eff " << naux_eff);
    g->df->build(std::vector<double>(w, w + static_cast<std::size_t>(naux_eff) * nr), naux_eff);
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
  return guarded_on(g, [&] { *ndev = g->mgpu ? g->mgpu->naux() : (g->df ? g->df->b_device_cols() : 0); });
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
  return guarded_on(g, [&] {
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
  return guarded_on(g, [&] {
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

int ldft_gto_exchange_right(ldft_gto* g, const double* x, int nset, int anti, double* k) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      g->mgpu->exchange_right(x, nset, anti != 0, k);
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
  return guarded_on(g, [&] {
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

int ldft_gto_set_grid(ldft_gto* g, int npoints, const double* points, const double* centres, int block) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      const int nao = g->orb.nsph;
      g->mgpu->set_grid(std::vector<double>(points, points + 4LL * npoints),
                        std::vector<double>(centres, centres + 3LL * nao), block);
      return;
    }
    const int nao = g->orb.nsph;
    g->grid_points = npoints;
    g->grid.reset();
    g->grid = std::make_unique<gto::GtoGrid>(*g->dev, g->orb.shells, g->orb.exps, g->orb.coefs, g->orb.c2s, nao,
                                             std::vector<double>(centres, centres + 3LL * nao),
                                             std::vector<double>(points, points + 4LL * npoints), block);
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
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoSrR2ScanItyh, "gto: unknown XC kind " << kind);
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
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoSrR2ScanItyh, "gto: unknown XC kind " << kind);
    LDFT_REQUIRE(!g->mgpu, "gto: UKS XC currently requires single-GPU dense DF");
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
               double* timings, const gto::RpaDistribution* dist) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: RPA requires single-GPU dense DF");
    LDFT_REQUIRE(!g->df->direct(), "gto: RPA requires stored B (not direct mode)");
    if (xring_mode == 5 || xring_mode == 6) require_screened_fit(g, xring_mode == 5 ? 0.42 : -0.42);
    const auto r = gto::ri_drpa(*g->df, co, nocc, cv, nvirt, eps_o, eps_v, omegas, weights, nomega, spin_factor,
                                xring_mode, ozaki_slices, dist);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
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

int ldft_gto_rpa_uks(ldft_gto* g, const double* co_a, int nocca, const double* cv_a, int nvirta, const double* eps_oa,
                     const double* eps_va, const double* co_b, int noccb, const double* cv_b, int nvirtb,
                     const double* eps_ob, const double* eps_vb, const double* omegas, const double* weights,
                     int nomega, int xring_mode, int ozaki_slices, double* ec_drpa, double* ec_xring,
                     double* ec_os_mp2, double* timings) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: UKS RPA requires single-GPU dense DF");
    LDFT_REQUIRE(!g->df->direct(), "gto: UKS RPA requires stored B (not direct mode)");
    const auto r = gto::ri_drpa_uks(*g->df, co_a, nocca, cv_a, nvirta, eps_oa, eps_va, co_b, noccb, cv_b, nvirtb,
                                    eps_ob, eps_vb, omegas, weights, nomega, xring_mode, ozaki_slices);
    if (ec_drpa) *ec_drpa = r.ec_drpa;
    if (ec_xring) *ec_xring = r.ec_xring;
    if (ec_os_mp2) *ec_os_mp2 = r.ec_os_mp2;
    if (timings) {
      timings[0] = r.t_bia;
      timings[1] = r.t_scale;
      timings[2] = r.t_gemm;
      timings[3] = r.t_chol;
      timings[4] = r.t_xring;
    }
  });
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

int ldft_gto_vxc_giao_rs(ldft_gto* g, int kind, double x_scale, double c_scale, double omega, const double* x,
                         const double* y, int ncol, double* v) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoSrR2ScanItyh, "gto: unknown GIAO XC kind " << kind);
    if (g->mgpu) {
      LDFT_REQUIRE(omega == 0.0, "gto mgpu: range-separated GIAO XC requires a single GPU");
      g->mgpu->vxc_giao({kind, x_scale, c_scale, omega}, x, y, ncol, v);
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
    g->dev->download(v, dv, 3 * nn * sizeof(double));
  });
}

int ldft_gto_vxc_giao(ldft_gto* g, int kind, double x_scale, double c_scale, const double* x, const double* y,
                      int ncol, double* v) {
  return ldft_gto_vxc_giao_rs(g, kind, x_scale, c_scale, 0.0, x, y, ncol, v);
}

int ldft_gto_vxc_uks(ldft_gto* g, int kind, double x_scale, double c_scale, const double* xa, int na,
                     const double* xb, int nb, double* va, double* vb, double* exc, double* nelec_a, double* nelec_b) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: UKS XC requires a single GPU");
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
    LDFT_REQUIRE(!g->mgpu, "gto: UKS GIAO XC requires a single GPU");
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoSrR2ScanItyh, "gto: unknown UKS GIAO XC kind " << kind);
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
    LDFT_REQUIRE(!g->mgpu, "gto: Dobson c-mGGA current response requires a single GPU");
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoSrR2ScanItyh, "gto: unknown current XC kind " << kind);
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
    LDFT_REQUIRE(!g->mgpu, "gto: UKS Dobson c-mGGA current response requires a single GPU");
    LDFT_REQUIRE(kind >= gto::kGtoLda && kind <= gto::kGtoSrR2ScanItyh, "gto: unknown current XC kind " << kind);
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
    LDFT_REQUIRE(!g->mgpu, "gto: Dobson c-mGGA current kernel requires a single GPU");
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

int ldft_gto_giao_jk_ext(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres,
                         const double* c_ext_far, double* vj, double* vk) {
  return guarded_on(g, [&] {
    if (g->mgpu) {
      LDFT_REQUIRE(c_ext_far == nullptr && vj != nullptr && vk != nullptr && co != nullptr && d != nullptr && nocc > 0,
                   "gto mgpu: extended GIAO JK options require a single GPU");
      const int n = g->orb.nsph;
      g->mgpu->giao_jk(co, nocc, d, std::vector<double>(centres, centres + 3LL * n), vj, vk);
      return;
    }
    const int n = g->orb.nsph;
    const int nau = g->ldf ? g->ldf->naux() : g->df->naux_raw();
    const i64 nn = static_cast<i64>(n) * n;
    ArenaScope sc(g->dev->arena());
    auto& ar = g->dev->arena();
    double* dco = (co && nocc > 0 && vk) ? ar.alloc<double>(static_cast<i64>(n) * nocc) : nullptr;
    double* dd = (d && vj) ? g->d_mat : nullptr;
    double* dce = (c_ext_far && vj) ? ar.alloc<double>(nau) : nullptr;
    double* dvj = vj ? ar.alloc<double>(3 * nn) : nullptr;
    double* dvk = vk ? ar.alloc<double>(3 * nn) : nullptr;
    if (dco) g->dev->upload(dco, co, static_cast<i64>(n) * nocc * sizeof(double));
    if (dd) g->dev->upload(dd, d, nn * sizeof(double));
    if (dce) g->dev->upload(dce, c_ext_far, static_cast<std::size_t>(nau) * sizeof(double));
    const std::vector<double> cen(centres, centres + 3LL * n);
    if (g->ldf) g->ldf->giao_jk(dco, dco ? nocc : 0, dd, cen, dvj, dvk, dce);
    else g->df->giao_jk(dco, dco ? nocc : 0, dd, cen, dvj, dvk, dce);
    if (vj) g->dev->download(vj, dvj, 3 * nn * sizeof(double));
    if (vk) g->dev->download(vk, dvk, 3 * nn * sizeof(double));
  });
}

int ldft_gto_giao_jk(ldft_gto* g, const double* co, int nocc, const double* d, const double* centres, double* vj,
                     double* vk) {
  return ldft_gto_giao_jk_ext(g, co, nocc, d, centres, nullptr, vj, vk);
}

int ldft_gto_mo_ov_tensor(ldft_gto* g, const double* cl, int nL, const double* cr, int nR, double* out) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: mo_ov_tensor requires single-GPU dense DF");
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
    LDFT_REQUIRE(g->df, "gto: giao_mo_tensor requires single-GPU dense DF");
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
    // The derivative integrals are full Coulomb and the auxiliary gradient has one row per raw function.
    LDFT_REQUIRE(g->df->omega() == 0.0, "gto: grad_jk does not support range-separated DF");
    LDFT_REQUIRE(g->df->naux() == g->df->naux_raw(), "gto: grad_jk requires uncompressed DF");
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
    LDFT_REQUIRE(g->df->omega() == 0.0, "gto: grad_jk_uks does not support range-separated DF");
    LDFT_REQUIRE(g->df->naux() == g->df->naux_raw(), "gto: grad_jk_uks requires uncompressed DF");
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
    LDFT_REQUIRE(kind == gto::kGtoLda || kind == gto::kGtoPbe, "gto: XC gradient supports only LDA and PBE");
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
    LDFT_REQUIRE(kind == gto::kGtoLda || kind == gto::kGtoPbe, "gto: UKS XC gradient supports only LDA and PBE");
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
      const std::vector<double> sn =
          g->mgpu->snk_set_grid(std::vector<double>(points, points + 4LL * npoints), block);
      if (s_num) std::copy(sn.begin(), sn.end(), s_num);
      return;
    }
    const int nao = g->orb.nsph;
    g->cosx_points = npoints;
    g->snk.reset();
    g->snk = std::make_unique<gto::GtoSnK>(*g->dev, g->orb.shells, g->orb.exps, g->orb.coefs, g->orb.c2s, nao,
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
    LDFT_REQUIRE(!g->mgpu && g->dev, "gto: drpa_nmr_response requires a single-GPU handle");
    gto::drpa_nmr_response(*g->dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights, nomega,
                           p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1);
  });
}

int ldft_gto_mp2_nmr_response(ldft_gto* g, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                              const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                              double c_os, double c_ss, int max_tile_mb, double* p0_oo, double* p0_vv, double* gam0,
                              double* p1_oo, double* p1_vv, double* gam1) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu && g->dev, "gto: mp2_nmr_response requires a single-GPU handle");
    gto::mp2_nmr_response(*g->dev, naux, noc, nv, b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, p0_oo, p0_vv,
                          gam0, p1_oo, p1_vv, gam1, max_tile_mb);
  });
}

int ldft_gto_giao_k_mat(ldft_gto* g, const double* dm, const double* centres, double* vk) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: giao_k_mat requires single-GPU dense DF");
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

int ldft_gto_gamma_lagrangian_nmr(ldft_gto* g, const double* co, int nocc, const double* co_act, int noc,
                                  const double* c_core, int ncore, const double* cv, int nv, const double* c1,
                                  const double* gam0, const double* gam1, const double* centres, double* l0_ai,
                                  double* l1_ai, double* l0_ic, double* l1_ic) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(g->df, "gto: gamma_lagrangian_nmr requires single-GPU dense DF");
    const int n = g->df->nao();
    const int neff = g->df->naux();
    const i64 nn = static_cast<i64>(n) * n;
    const i64 n_gam = static_cast<i64>(neff) * noc * nv;
    const i64 n_ai = static_cast<i64>(nocc) * nv;
    const i64 n_ic = static_cast<i64>(ncore) * noc;
    auto& ar = g->dev->arena();
    ArenaScope sc(ar);
    double* dco = (nocc > 0) ? ar.alloc<double>(static_cast<i64>(n) * nocc) : nullptr;
    double* dco_act = (noc > 0) ? ar.alloc<double>(static_cast<i64>(n) * noc) : nullptr;
    double* dc_core = (ncore > 0) ? ar.alloc<double>(static_cast<i64>(n) * ncore) : nullptr;
    double* dcv = (nv > 0) ? ar.alloc<double>(static_cast<i64>(n) * nv) : nullptr;
    double* dc1 = ar.alloc<double>(3 * nn);
    double* dgam0 = (n_gam > 0) ? ar.alloc<double>(n_gam) : nullptr;
    double* dgam1 = (n_gam > 0) ? ar.alloc<double>(3 * n_gam) : nullptr;
    double* dl0_ai = (n_ai > 0) ? ar.alloc<double>(n_ai) : nullptr;
    double* dl1_ai = (n_ai > 0) ? ar.alloc<double>(3 * n_ai) : nullptr;
    double* dl0_ic = (n_ic > 0) ? ar.alloc<double>(n_ic) : nullptr;
    double* dl1_ic = (n_ic > 0) ? ar.alloc<double>(3 * n_ic) : nullptr;
    if (dco) g->dev->upload(dco, co, static_cast<std::size_t>(n) * nocc * sizeof(double));
    if (dco_act) g->dev->upload(dco_act, co_act, static_cast<std::size_t>(n) * noc * sizeof(double));
    if (dc_core) g->dev->upload(dc_core, c_core, static_cast<std::size_t>(n) * ncore * sizeof(double));
    if (dcv) g->dev->upload(dcv, cv, static_cast<std::size_t>(n) * nv * sizeof(double));
    g->dev->upload(dc1, c1, static_cast<std::size_t>(3 * nn) * sizeof(double));
    if (dgam0) g->dev->upload(dgam0, gam0, static_cast<std::size_t>(n_gam) * sizeof(double));
    if (dgam1) g->dev->upload(dgam1, gam1, static_cast<std::size_t>(3 * n_gam) * sizeof(double));
    const std::vector<double> cen(centres, centres + 3LL * n);
    g->df->gamma_lagrangian_nmr(dco, nocc, dco_act, noc, dc_core, ncore, dcv, nv, dc1, dgam0, dgam1, cen, dl0_ai,
                                dl1_ai, dl0_ic, dl1_ic);
    if (dl0_ai) g->dev->download(l0_ai, dl0_ai, static_cast<std::size_t>(n_ai) * sizeof(double));
    if (dl1_ai) g->dev->download(l1_ai, dl1_ai, static_cast<std::size_t>(3 * n_ai) * sizeof(double));
    if (dl0_ic) g->dev->download(l0_ic, dl0_ic, static_cast<std::size_t>(n_ic) * sizeof(double));
    if (dl1_ic) g->dev->download(l1_ic, dl1_ic, static_cast<std::size_t>(3 * n_ic) * sizeof(double));
  });
}

int ldft_gto_fxc_set_ref(ldft_gto* g, const double* x0, int ncol0) {
  return guarded_on(g, [&] {
    LDFT_REQUIRE(!g->mgpu, "gto: fxc_set_ref requires a single GPU");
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
    LDFT_REQUIRE(!g->mgpu, "gto: fxc_apply requires a single GPU");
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
    LDFT_REQUIRE(!g->mgpu, "gto: fxc_giao requires a single GPU");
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

}  // extern "C"
