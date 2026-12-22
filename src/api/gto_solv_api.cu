// Layer 5 (api): C interface for the GPU external-potential, implicit solvation, and PE engine (loupdft_solv.h).
#include "loupdft_solv.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "api/guard.hpp"
#include "core/arena.hpp"
#include "core/device.hpp"
#include "core/error.hpp"
#include "core/gpu_api.hpp"
#include "numerics/gto_ext1e.hpp"
#include "numerics/gto_rys.hpp"
#include "operators/gto_df.hpp"
#include "operators/gto_solvation.hpp"

using namespace ldft;

struct ldft_solv {
  std::unique_ptr<Device, Device::Release> dev;
  gto::GtoExtBasis orb;
  gto::GtoExtBasis aux;
  bool has_aux = false;
  double* d_rys = nullptr;
  double* d_ao_centers = nullptr;  // nao x 3
  std::unique_ptr<gto::GtoPcm> pcm;
  std::unique_ptr<gto::GtoDdCosmo> ddcosmo;
  std::unique_ptr<gto::GtoPe> pe;
  std::unique_ptr<gto::GtoProjector> proj;

  ~ldft_solv() {
    if (dev) dev->sync();
    proj.reset();
    pe.reset();
    ddcosmo.reset();
    pcm.reset();
    aux.release();
    orb.release();
    if (d_rys) (void)gpuFree(d_rys);
    if (d_ao_centers) (void)gpuFree(d_ao_centers);
  }
};

namespace {

gto::HostBasis pack_host_basis(int nshell, const int* si, const double* sd, const double* exps, const double* coefs,
                               const double* c2s, int nsph) {
  gto::HostBasis h;
  int np = 0;
  for (int s = 0; s < nshell; ++s) {
    gto::Shell x{};
    x.l = si[3 * s + 0];
    x.nprim = si[3 * s + 1];
    x.prim = si[3 * s + 2];
    for (int k = 0; k < 3; ++k) x.center[k] = sd[4 * s + k];
    x.fac = sd[4 * s + 3];
    np = std::max(np, x.prim + x.nprim);
    h.shells.push_back(x);
  }
  h.exps.assign(exps, exps + np);
  h.coefs.assign(coefs, coefs + np);
  h.set_transform(c2s, nsph, false);
  return h;
}

double* arena_upload(Device& dev, const double* host, i64 count) {
  if (!host || count <= 0) return nullptr;
  double* d = dev.arena().alloc<double>(count);
  dev.upload(d, host, static_cast<std::size_t>(count) * sizeof(double));
  return d;
}


// External sites on the device. With zval (per-site valence charge, nullable) every site is expanded into a bare
// point nucleus +zval (no smearing, no dipole, no wall) and a Gaussian cloud q - zval of width zetas carrying the
// dipole and the Pauli wall, so one kernel launch covers both parts.
struct DevSites {
  const double* c = nullptr;
  const double* q = nullptr;
  const double* p = nullptr;
  const double* z = nullptr;
  const double* a = nullptr;
  const double* b = nullptr;
  int n = 0;
};

DevSites upload_sites(Device& dev, int nsites, const double* coords, const double* charges, const double* dipoles,
                      const double* zetas, const double* zval, const double* amps, const double* betas) {
  LDFT_REQUIRE((amps == nullptr) == (betas == nullptr), "external sites: give both Pauli amps and betas, or neither");
  DevSites d;
  if (zval == nullptr || nsites <= 0) {
    d.n = nsites;
    d.c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    d.q = arena_upload(dev, charges, nsites);
    d.p = arena_upload(dev, dipoles, static_cast<i64>(nsites) * 3);
    d.z = arena_upload(dev, zetas, nsites);
    d.a = arena_upload(dev, amps, nsites);
    d.b = arena_upload(dev, betas, nsites);
    return d;
  }
  const int n = nsites, n2 = 2 * nsites;
  std::vector<double> c(3 * static_cast<std::size_t>(n2)), q(n2), z(n2, 0.0);
  std::vector<double> pp, aa, bb;
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) c[3 * i + k] = c[3 * (n + i) + k] = coords[3 * i + k];
    q[i] = (charges ? charges[i] : 0.0) - zval[i];
    q[n + i] = zval[i];
    z[i] = zetas ? zetas[i] : 0.0;
  }
  if (dipoles) {
    pp.assign(3 * static_cast<std::size_t>(n2), 0.0);
    std::copy(dipoles, dipoles + 3 * static_cast<std::size_t>(n), pp.begin());
  }
  if (amps) {
    aa.assign(n2, 0.0);
    bb.assign(n2, 1.0);
    std::copy(amps, amps + n, aa.begin());
    std::copy(betas, betas + n, bb.begin());
  }
  d.n = n2;
  d.c = arena_upload(dev, c.data(), static_cast<i64>(n2) * 3);
  d.q = arena_upload(dev, q.data(), n2);
  d.p = dipoles ? arena_upload(dev, pp.data(), static_cast<i64>(n2) * 3) : nullptr;
  d.z = arena_upload(dev, z.data(), n2);
  d.a = amps ? arena_upload(dev, aa.data(), n2) : nullptr;
  d.b = amps ? arena_upload(dev, bb.data(), n2) : nullptr;
  return d;
}

}  // namespace

extern "C" {

int ldft_solv_create(int nshell, const int* shell_int, const double* shell_dbl, const double* exps,
                     const double* coefs, const double* c2s, const int* shell_atom, int nao, const double* ao_centers,
                     int nauxshell, const int* aux_int, const double* aux_dbl, const double* aux_exps,
                     const double* aux_coefs, const double* aux_c2s, const int* aux_shell_atom, int naux,
                     double arena_mib, ldft_solv** out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(nshell > 0 && nao > 0 && out != nullptr, "ldft_solv_create: invalid orbital basis");
    const double mib = (arena_mib > 0.0) ? arena_mib : 256.0;
    const std::size_t bytes = static_cast<std::size_t>(mib * (1ULL << 20));
    auto h = std::make_unique<ldft_solv>();
    h->dev.reset(Device::acquire(bytes));

    const auto orb_hb = pack_host_basis(nshell, shell_int, shell_dbl, exps, coefs, c2s, nao);
    std::vector<int> sa;
    if (shell_atom) sa.assign(shell_atom, shell_atom + nshell);
    h->orb.init(*h->dev, orb_hb, sa, true);

    if (nauxshell > 0 && naux > 0) {
      const auto aux_hb = pack_host_basis(nauxshell, aux_int, aux_dbl, aux_exps, aux_coefs, aux_c2s, naux);
      std::vector<int> asa;
      if (aux_shell_atom) asa.assign(aux_shell_atom, aux_shell_atom + nauxshell);
      h->aux.init(*h->dev, aux_hb, asa, false);
      h->has_aux = true;
    }

    const auto& rtab = gto::rys_table();
    LDFT_CUDA(gpuMalloc(&h->d_rys, rtab.size() * sizeof(double)));
    h->dev->upload(h->d_rys, rtab.data(), rtab.size() * sizeof(double));

    if (ao_centers) {
      LDFT_CUDA(gpuMalloc(&h->d_ao_centers, static_cast<std::size_t>(nao) * 3 * sizeof(double)));
      h->dev->upload(h->d_ao_centers, ao_centers, static_cast<std::size_t>(nao) * 3 * sizeof(double));
    }

    *out = h.release();
  });
}

void ldft_solv_free(ldft_solv* h) { delete h; }

int ldft_solv_ext_vmat(ldft_solv* h, int nsites, const double* coords, const double* charges, const double* dipoles,
                       const double* zetas, double* v_out) {
  return ldft_solv_ext_vmat_pauli(h, nsites, coords, charges, dipoles, zetas, nullptr, nullptr, v_out);
}

int ldft_solv_ext_phi_field(ldft_solv* h, const double* dm, int nsites, const double* coords, const double* zetas,
                            double* phi_out, double* efield_out, double* hess_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && dm, "ldft_solv_ext_phi_field: null handle or dm");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_dm = arena_upload(dev, dm, nn);
    double* d_c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    double* d_z = arena_upload(dev, zetas, nsites);
    double* d_phi = phi_out ? dev.arena().alloc<double>(nsites) : nullptr;
    double* d_ef = efield_out ? dev.arena().alloc<double>(static_cast<i64>(nsites) * 3) : nullptr;
    double* d_h = hess_out ? dev.arena().alloc<double>(static_cast<i64>(nsites) * 6) : nullptr;
    gto::ext1e_phi_field(dev, h->orb.view(), h->orb.pairs(), h->d_rys, d_dm, d_c, d_z, nsites, d_phi, d_ef, d_h);
    if (phi_out && nsites > 0) dev.download(phi_out, d_phi, static_cast<std::size_t>(nsites) * sizeof(double));
    if (efield_out && nsites > 0)
      dev.download(efield_out, d_ef, static_cast<std::size_t>(nsites) * 3 * sizeof(double));
    if (hess_out && nsites > 0) dev.download(hess_out, d_h, static_cast<std::size_t>(nsites) * 6 * sizeof(double));
  });
}

int ldft_solv_ext_phi_field_multi(ldft_solv* h, const double* dm, int nsites, const double* coords, int nwidths,
                                  const double* widths_zeta, double* phi_out, double* efield_out, double* hess_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && dm && widths_zeta, "ldft_solv_ext_phi_field_multi: null argument");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    const i64 nw_n = static_cast<i64>(nwidths) * nsites;
    double* d_dm = arena_upload(dev, dm, nn);
    double* d_c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    double* d_p = phi_out ? dev.arena().alloc<double>(nw_n) : nullptr;
    double* d_e = efield_out ? dev.arena().alloc<double>(nw_n * 3) : nullptr;
    double* d_h = hess_out ? dev.arena().alloc<double>(nw_n * 6) : nullptr;
    gto::ext1e_phi_field_multi(dev, h->orb.view(), h->orb.pairs(), h->d_rys, d_dm, d_c, widths_zeta, nwidths, nsites,
                               d_p, d_e, d_h);
    if (phi_out && nw_n > 0) dev.download(phi_out, d_p, static_cast<std::size_t>(nw_n) * sizeof(double));
    if (efield_out && nw_n > 0) dev.download(efield_out, d_e, static_cast<std::size_t>(nw_n) * 3 * sizeof(double));
    if (hess_out && nw_n > 0) dev.download(hess_out, d_h, static_cast<std::size_t>(nw_n) * 6 * sizeof(double));
  });
}

int ldft_solv_ext_giao_h1(ldft_solv* h, int nsites, const double* coords, const double* charges, const double* dipoles,
                          const double* zetas, double* h1_out) {
  return ldft_solv_ext_giao_h1_pauli(h, nsites, coords, charges, dipoles, zetas, nullptr, nullptr, h1_out);
}

int ldft_solv_ext_grad_qm(ldft_solv* h, const double* dm, int nsites, const double* coords, const double* charges,
                          const double* dipoles, const double* zetas, int natm, double* grad_out) {
  return ldft_solv_ext_grad_qm_pauli(h, dm, nsites, coords, charges, dipoles, zetas, nullptr, nullptr, natm, grad_out);
}

int ldft_solv_ext_vmat_pauli(ldft_solv* h, int nsites, const double* coords, const double* charges,
                             const double* dipoles, const double* zetas, const double* amps, const double* betas,
                             double* v_out) {
  return ldft_solv_ext_vmat_sites(h, nsites, coords, charges, dipoles, zetas, nullptr, amps, betas, v_out);
}

int ldft_solv_ext_vmat_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                             const double* dipoles, const double* zetas, const double* zval, const double* amps,
                             const double* betas, double* v_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && v_out, "ldft_solv_ext_vmat: null handle or output");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    const DevSites d = upload_sites(dev, nsites, coords, charges, dipoles, zetas, zval, amps, betas);
    double* d_v = dev.arena().alloc<double>(nn);
    gto::ext1e_vmat(dev, h->orb.view(), h->orb.pairs(), h->d_rys, d.c, d.q, d.p, d.z, d.n, d_v, d.a, d.b);
    dev.download(v_out, d_v, static_cast<std::size_t>(nn) * sizeof(double));
  });
}

int ldft_solv_ext_giao_h1_pauli(ldft_solv* h, int nsites, const double* coords, const double* charges,
                                const double* dipoles, const double* zetas, const double* amps, const double* betas,
                                double* h1_out) {
  return ldft_solv_ext_giao_h1_sites(h, nsites, coords, charges, dipoles, zetas, nullptr, amps, betas, h1_out);
}

int ldft_solv_ext_giao_h1_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                                const double* dipoles, const double* zetas, const double* zval, const double* amps,
                                const double* betas, double* h1_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h1_out, "ldft_solv_ext_giao_h1: null handle or output");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    const DevSites d = upload_sites(dev, nsites, coords, charges, dipoles, zetas, zval, amps, betas);
    double* d_h1 = dev.arena().alloc<double>(3 * nn);
    gto::ext1e_giao_h1(dev, h->orb.view(), h->orb.pairs_2c(), h->d_rys, d.c, d.q, d.p, d.z, d.n, d_h1, d.a, d.b);
    dev.download(h1_out, d_h1, static_cast<std::size_t>(3 * nn) * sizeof(double));
  });
}

int ldft_solv_ext_grad_qm_pauli(ldft_solv* h, const double* dm, int nsites, const double* coords,
                                const double* charges, const double* dipoles, const double* zetas, const double* amps,
                                const double* betas, int natm, double* grad_out) {
  return ldft_solv_ext_grad_qm_sites(h, dm, nsites, coords, charges, dipoles, zetas, nullptr, amps, betas, natm,
                                     grad_out);
}

int ldft_solv_ext_grad_qm_sites(ldft_solv* h, const double* dm, int nsites, const double* coords,
                                const double* charges, const double* dipoles, const double* zetas, const double* zval,
                                const double* amps, const double* betas, int natm, double* grad_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && dm && grad_out, "ldft_solv_ext_grad_qm: null argument");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_dm = arena_upload(dev, dm, nn);
    const DevSites d = upload_sites(dev, nsites, coords, charges, dipoles, zetas, zval, amps, betas);
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(natm) * 3);
    gto::ext1e_grad_qm(dev, h->orb.view(), h->orb.pairs(), h->d_rys, d_dm, d.c, d.q, d.p, d.z, d.n, natm, d_g, d.a,
                       d.b);
    dev.download(grad_out, d_g, static_cast<std::size_t>(natm) * 3 * sizeof(double));
  });
}

int ldft_solv_aux_v_from_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                               const double* dipoles, const double* zetas, double* v_aux_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->has_aux && v_aux_out, "ldft_solv_aux_v_from_sites: aux basis not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    double* d_c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    double* d_q = arena_upload(dev, charges, nsites);
    double* d_p = arena_upload(dev, dipoles, static_cast<i64>(nsites) * 3);
    double* d_z = arena_upload(dev, zetas, nsites);
    double* d_va = dev.arena().alloc<double>(h->aux.nao());
    gto::aux_v_from_sites(dev, h->aux.view(), h->d_rys, d_c, d_q, d_p, d_z, nsites, d_va);
    dev.download(v_aux_out, d_va, static_cast<std::size_t>(h->aux.nao()) * sizeof(double));
  });
}

int ldft_solv_aux_phi_field(ldft_solv* h, const double* c_aux, int nsites, const double* coords, const double* zetas,
                            double* phi_out, double* efield_out, double* hess_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->has_aux && c_aux, "ldft_solv_aux_phi_field: aux basis not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    double* d_ca = arena_upload(dev, c_aux, h->aux.nao());
    double* d_c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    double* d_z = arena_upload(dev, zetas, nsites);
    double* d_phi = phi_out ? dev.arena().alloc<double>(nsites) : nullptr;
    double* d_ef = efield_out ? dev.arena().alloc<double>(static_cast<i64>(nsites) * 3) : nullptr;
    double* d_h = hess_out ? dev.arena().alloc<double>(static_cast<i64>(nsites) * 6) : nullptr;
    gto::aux_eval_phi_field(dev, h->aux.view(), h->d_rys, d_ca, d_c, d_z, nsites, d_phi, d_ef, d_h);
    if (phi_out && nsites > 0) dev.download(phi_out, d_phi, static_cast<std::size_t>(nsites) * sizeof(double));
    if (efield_out && nsites > 0)
      dev.download(efield_out, d_ef, static_cast<std::size_t>(nsites) * 3 * sizeof(double));
    if (hess_out && nsites > 0) dev.download(hess_out, d_h, static_cast<std::size_t>(nsites) * 6 * sizeof(double));
  });
}

int ldft_solv_aux_grad_qm(ldft_solv* h, const double* c_aux, int nsites, const double* coords, const double* charges,
                          const double* dipoles, const double* zetas, int natm, double* grad_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->has_aux && c_aux && grad_out, "ldft_solv_aux_grad_qm: aux basis not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    double* d_ca = arena_upload(dev, c_aux, h->aux.nao());
    double* d_c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    double* d_q = arena_upload(dev, charges, nsites);
    double* d_p = arena_upload(dev, dipoles, static_cast<i64>(nsites) * 3);
    double* d_z = arena_upload(dev, zetas, nsites);
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(natm) * 3);
    gto::aux_grad_qm_from_sites(dev, h->aux.view(), h->d_rys, d_ca, d_c, d_q, d_p, d_z, nsites, natm, d_g);
    dev.download(grad_out, d_g, static_cast<std::size_t>(natm) * 3 * sizeof(double));
  });
}

int ldft_solv_pauli_vmat_giao(ldft_solv* h, int nsites, const double* coords, const double* amps, const double* betas,
                              double* v_out, double* h1_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h, "ldft_solv_pauli_vmat_giao: null handle");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    double* d_a = arena_upload(dev, amps, nsites);
    double* d_b = arena_upload(dev, betas, nsites);
    double* d_v = v_out ? dev.arena().alloc<double>(nn) : nullptr;
    double* d_h1 = h1_out ? dev.arena().alloc<double>(3 * nn) : nullptr;
    const auto& pairs = v_out ? h->orb.pairs() : h->orb.pairs_2c();
    gto::ext1e_pauli_vmat_giao(dev, h->orb.view(), pairs, d_c, d_a, d_b, nsites, d_v, d_h1);
    if (v_out) dev.download(v_out, d_v, static_cast<std::size_t>(nn) * sizeof(double));
    if (h1_out) dev.download(h1_out, d_h1, static_cast<std::size_t>(3 * nn) * sizeof(double));
  });
}

int ldft_solv_pauli_grad(ldft_solv* h, const double* dm, int nsites, const double* coords, const double* amps,
                         const double* betas, int natm, double* grad_qm_out, double* grad_mm_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && dm, "ldft_solv_pauli_grad: null handle or dm");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_dm = arena_upload(dev, dm, nn);
    double* d_c = arena_upload(dev, coords, static_cast<i64>(nsites) * 3);
    double* d_a = arena_upload(dev, amps, nsites);
    double* d_b = arena_upload(dev, betas, nsites);
    double* d_gq = grad_qm_out ? dev.arena().alloc<double>(static_cast<i64>(natm) * 3) : nullptr;
    double* d_gm = grad_mm_out ? dev.arena().alloc<double>(static_cast<i64>(nsites) * 3) : nullptr;
    gto::ext1e_pauli_grad(dev, h->orb.view(), h->orb.pairs(), d_dm, d_c, d_a, d_b, nsites, natm, d_gq, d_gm);
    if (grad_qm_out && natm > 0) dev.download(grad_qm_out, d_gq, static_cast<std::size_t>(natm) * 3 * sizeof(double));
    if (grad_mm_out && nsites > 0)
      dev.download(grad_mm_out, d_gm, static_cast<std::size_t>(nsites) * 3 * sizeof(double));
  });
}

int ldft_solv_pcm_setup(ldft_solv* h, int natm, const double* atom_coords, const double* atom_charges,
                        const double* atom_radii, int nleb, const double* leb_xyz, const double* leb_w, double xi_leb,
                        int method, double eps, int swig_mode, int* npts_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h, "ldft_solv_pcm_setup: null handle");
    LDFT_REQUIRE(method >= 0 && method <= 3, "ldft_solv_pcm_setup: invalid method " << method);
    if (!h->pcm) h->pcm = std::make_unique<gto::GtoPcm>(*h->dev);
    h->pcm->setup(natm, atom_coords, atom_charges, atom_radii, nleb, leb_xyz, leb_w, xi_leb,
                  static_cast<gto::PcmMethod>(method), eps, swig_mode);
    if (npts_out) *npts_out = h->pcm->npoints();
  });
}

int ldft_solv_pcm_set_sites(ldft_solv* h, int nsites, const double* coords, const double* charges,
                            const double* dipoles, const double* zetas) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->pcm, "ldft_solv_pcm_set_sites: PCM not initialized");
    LDFT_REQUIRE(nsites <= 0 || coords, "ldft_solv_pcm_set_sites: null coordinates");
    h->pcm->set_sites(nsites, coords, charges, dipoles, zetas);
  });
}

int ldft_solv_pcm_solve(ldft_solv* h, const double* dm, double tol, int max_iter, double* e_out, double* v_out,
                        int* iters_out, double* res_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->pcm && dm, "ldft_solv_pcm_solve: PCM not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_dm = arena_upload(dev, dm, nn);
    double* d_v = v_out ? dev.arena().alloc<double>(nn) : nullptr;
    const double e = h->pcm->solve(h->orb.view(), h->orb.pairs(), h->d_rys, d_dm, d_v, tol, max_iter);
    if (e_out) *e_out = e;
    if (v_out) dev.download(v_out, d_v, static_cast<std::size_t>(nn) * sizeof(double));
    if (iters_out) *iters_out = h->pcm->last_iters();
    if (res_out) *res_out = h->pcm->last_residual();
  });
}

int ldft_solv_pcm_giao_h1(ldft_solv* h, double* h1_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->pcm && h1_out, "ldft_solv_pcm_giao_h1: PCM not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_h1 = dev.arena().alloc<double>(3 * nn);
    h->pcm->giao_h1(h->orb.view(), h->orb.pairs_2c(), h->d_rys, d_h1);
    dev.download(h1_out, d_h1, static_cast<std::size_t>(3 * nn) * sizeof(double));
  });
}

int ldft_solv_pcm_grad(ldft_solv* h, const double* dm, double* grad_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->pcm && dm && grad_out, "ldft_solv_pcm_grad: PCM not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_dm = arena_upload(dev, dm, nn);
    const int na = h->pcm->natm();
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(na) * 3);
    h->pcm->grad(h->orb.view(), h->orb.pairs(), h->d_rys, d_dm, d_g);
    dev.download(grad_out, d_g, static_cast<std::size_t>(na) * 3 * sizeof(double));
  });
}

int ldft_solv_pcm_get_state(ldft_solv* h, double* q_sym_out, double* coords_out, double* area_out, double* phi_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->pcm, "ldft_solv_pcm_get_state: PCM not initialized");
    const int n = h->pcm->npoints();
    if (q_sym_out && n > 0) h->dev->download(q_sym_out, h->pcm->d_q_sym(), static_cast<std::size_t>(n) * sizeof(double));
    if (coords_out && n > 0)
      h->dev->download(coords_out, h->pcm->d_coords(), static_cast<std::size_t>(n) * 3 * sizeof(double));
    if (area_out && n > 0) h->dev->download(area_out, h->pcm->d_area(), static_cast<std::size_t>(n) * sizeof(double));
    if (phi_out && n > 0) h->dev->download(phi_out, h->pcm->d_phi(), static_cast<std::size_t>(n) * sizeof(double));
  });
}

int ldft_solv_ddcosmo_setup(ldft_solv* h, int natm, const double* atom_coords, const double* atom_charges,
                            const double* atom_radii, int nleb, const double* leb_xyz, const double* leb_w, int lmax,
                            double eta, double eps, int is_ddpcm, int* nexp_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h, "ldft_solv_ddcosmo_setup: null handle");
    if (!h->ddcosmo) h->ddcosmo = std::make_unique<gto::GtoDdCosmo>(*h->dev);
    h->ddcosmo->setup(natm, atom_coords, atom_charges, atom_radii, nleb, leb_xyz, leb_w, lmax, eta, eps,
                      is_ddpcm != 0);
    if (nexp_out) *nexp_out = h->ddcosmo->nexposed();
  });
}

int ldft_solv_ddcosmo_set_grid(ldft_solv* h, int ngrid, const double* grid_coords, const double* grid_weights,
                               const int* grid_owner, const double* grid_vol, const double* becke_radii_a) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->ddcosmo, "ldft_solv_ddcosmo_set_grid: ddCOSMO not initialized");
    h->ddcosmo->set_vol_grid(ngrid, grid_coords, grid_weights, grid_owner, grid_vol, becke_radii_a);
  });
}

int ldft_solv_ddcosmo_solve(ldft_solv* h, const double* dm, double tol, int max_iter, double* e_out, double* v_out,
                            int* iters_out, double* res_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->ddcosmo && dm, "ldft_solv_ddcosmo_solve: ddCOSMO not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_dm = arena_upload(dev, dm, nn);
    double* d_v = v_out ? dev.arena().alloc<double>(nn) : nullptr;
    const double e = h->ddcosmo->solve(h->orb.view(), h->orb.pairs(), h->d_rys, d_dm, d_v, tol, max_iter);
    if (e_out) *e_out = e;
    if (v_out) dev.download(v_out, d_v, static_cast<std::size_t>(nn) * sizeof(double));
    if (iters_out) *iters_out = h->ddcosmo->last_iters();
    if (res_out) *res_out = h->ddcosmo->last_residual();
  });
}

int ldft_solv_ddcosmo_giao_h1(ldft_solv* h, double* h1_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->ddcosmo && h1_out, "ldft_solv_ddcosmo_giao_h1: ddCOSMO not initialized");
    LDFT_REQUIRE(h->d_ao_centers != nullptr, "ldft_solv_ddcosmo_giao_h1: ao_centers required in ldft_solv_create");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_h1 = dev.arena().alloc<double>(3 * nn);
    h->ddcosmo->giao_h1(h->orb.view(), h->orb.pairs_2c(), h->d_rys, h->d_ao_centers, d_h1);
    dev.download(h1_out, d_h1, static_cast<std::size_t>(3 * nn) * sizeof(double));
  });
}

int ldft_solv_ddcosmo_grad(ldft_solv* h, const double* dm, double* grad_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->ddcosmo && dm && grad_out, "ldft_solv_ddcosmo_grad: ddCOSMO not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 nn = static_cast<i64>(h->orb.nao()) * h->orb.nao();
    double* d_dm = arena_upload(dev, dm, nn);
    const int na = h->ddcosmo->natm();
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(na) * 3);
    h->ddcosmo->grad(h->orb.view(), h->orb.pairs(), h->d_rys, d_dm, d_g);
    dev.download(grad_out, d_g, static_cast<std::size_t>(na) * 3 * sizeof(double));
  });
}

int ldft_solv_pe_setup(ldft_solv* h, int nsites, const double* coords, const double* charges,
                       const double* perm_dipoles, const double* alphas_pol, int aniso, double thole_a,
                       const int* mol_ids, int damp_perm) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && coords && alphas_pol, "ldft_solv_pe_setup: null argument");
    if (!h->pe) h->pe = std::make_unique<gto::GtoPe>(*h->dev);
    h->pe->setup(nsites, coords, charges, perm_dipoles, alphas_pol, aniso != 0, thole_a, mol_ids, damp_perm != 0);
  });
}

int ldft_solv_pe_solve(ldft_solv* h, const double* e_qm, double tol, int max_iter, double* e_ind_out,
                       double* mu_ind_out, int* iters_out, double* res_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->pe, "ldft_solv_pe_solve: PE not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const int n = h->pe->nsites();
    double* d_eqm = arena_upload(dev, e_qm, static_cast<i64>(n) * 3);
    double* d_mu = mu_ind_out ? dev.arena().alloc<double>(static_cast<i64>(n) * 3) : nullptr;
    const double e = h->pe->solve(d_eqm, d_mu, tol, max_iter);
    if (e_ind_out) *e_ind_out = e;
    if (mu_ind_out && n > 0) dev.download(mu_ind_out, d_mu, static_cast<std::size_t>(n) * 3 * sizeof(double));
    if (iters_out) *iters_out = h->pe->last_iters();
    if (res_out) *res_out = h->pe->last_residual();
  });
}

int ldft_solv_pe_grad(ldft_solv* h, const double* e_qm, const double* hess_qm, double* grad_mm_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->pe && grad_mm_out, "ldft_solv_pe_grad: PE not initialized");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const int n = h->pe->nsites();
    double* d_eqm = arena_upload(dev, e_qm, static_cast<i64>(n) * 3);
    double* d_hqm = arena_upload(dev, hess_qm, static_cast<i64>(n) * 6);
    double* d_g = dev.arena().alloc<double>(static_cast<i64>(n) * 3);
    h->pe->grad_mm(d_eqm, d_hqm, d_g);
    dev.download(grad_mm_out, d_g, static_cast<std::size_t>(n) * 3 * sizeof(double));
  });
}

int ldft_solv_proj_setup(ldft_solv* h, int nmol, int nsh_mol, const int* shell_int, const double* shell_dbl,
                         const double* exps, const double* coefs, int nocc, const double* c_cart,
                         const double* weights, const double* centers) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && shell_int && shell_dbl && exps && coefs && c_cart && weights && centers,
                 "ldft_solv_proj_setup: null argument");
    std::vector<gto::Shell> shells(static_cast<std::size_t>(nmol) * nsh_mol);
    int nprim = 0;
    for (std::size_t s = 0; s < shells.size(); ++s) {
      gto::Shell& x = shells[s];
      x.l = shell_int[3 * s];
      x.nprim = shell_int[3 * s + 1];
      x.prim = shell_int[3 * s + 2];
      for (int k = 0; k < 3; ++k) x.center[k] = shell_dbl[4 * s + k];
      x.fac = shell_dbl[4 * s + 3];
      nprim = std::max(nprim, x.prim + x.nprim);
    }
    if (!h->proj) h->proj = std::make_unique<gto::GtoProjector>(*h->dev);
    h->proj->setup(h->orb.view(), nmol, nsh_mol, std::move(shells), exps, coefs, nprim, nocc, c_cart, weights,
                   centers);
  });
}

int ldft_solv_proj_eval(ldft_solv* h, const double* dm, double* v_out, double* h1_out, double* e_out,
                        double* grad_ao_out) {
  return ldft::guarded([&] {
    LDFT_REQUIRE(h && h->proj, "ldft_solv_proj_eval: projector not set up");
    LDFT_REQUIRE(dm || (!e_out && !grad_ao_out), "ldft_solv_proj_eval: energies and gradient need a density");
    LDFT_REQUIRE(!h1_out || h->d_ao_centers, "ldft_solv_proj_eval: ao_centers required in ldft_solv_create");
    Device& dev = *h->dev;
    ArenaScope sc(dev.arena());
    const i64 n = h->orb.nao(), nn = n * n;
    const auto emit = [&](double* host, i64 count, auto&& f) {
      if (!host) return;
      ArenaScope inner(dev.arena());
      double* d = dev.arena().alloc<double>(count);
      f(d);
      dev.download(host, d, static_cast<std::size_t>(count) * sizeof(double));
    };
    const double* d_dm = (e_out || grad_ao_out) ? arena_upload(dev, dm, nn) : nullptr;
    emit(v_out, nn, [&](double* d) { h->proj->vmat(d); });
    emit(h1_out, 3 * nn, [&](double* d) { h->proj->giao_h1(h->orb.view(), h->d_ao_centers, d); });
    emit(e_out, h->proj->norb(), [&](double* d) { h->proj->energies(d_dm, d); });
    emit(grad_ao_out, 3 * n, [&](double* d) { h->proj->grad_ao(h->orb.view(), d_dm, d); });
  });
}

}  // extern "C"
