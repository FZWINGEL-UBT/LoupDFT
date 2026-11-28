#include "operators/xc_grid.hpp"

#include "core/parallel_for.cuh"
#include "operators/xc_functional.hpp"

namespace ldft {

XcGrid::XcGrid(Device& dev, RhoGrid& grid, int xc_id, int nspin) : dev_(dev), grid_(grid), xc_id_(xc_id), nspin_(nspin) {
  LDFT_REQUIRE(nspin == 1 || nspin == 2, "nspin must be 1 or 2");
}

bool XcGrid::needs_tau() const { return xc_is_mgga(xc_id_); }

double XcGrid::evaluate(const double* rho, const double* rho_core, double* vxc, const double* tau, double* vtau) {
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  const int id = xc_id_;
  const bool gga = xc_is_gga(id);
  const bool mgga = xc_is_mgga(id);
  const bool have_tau = tau != nullptr, want_vtau = vtau != nullptr;
  const bool have_core = rho_core != nullptr;
  const bool want_v = vxc != nullptr;
  const double vtau_floor = vtau_floor_;
  const double dvol = grid_.basis().lattice().volume() / static_cast<double>(n);
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();

  // total spin densities (valence + core / nspin)
  double* rt = ar.alloc<double>(nspin * n);
  parallel_for(dev_, nspin * n, [=] __device__(i64 i) {
    const i64 r = i % n;
    rt[i] = rho[i] + (have_core ? rho_core[r] / nspin : 0.0);
  });

  double* grad = nullptr;  // [nspin][3][nfft]
  if (gga) {
    grad = ar.alloc<double>(nspin * 3 * n);
    c64* rg = ar.alloc<c64>(grid_.ng());
    for (int s = 0; s < nspin; ++s) {
      grid_.r_to_g(rt + s * n, rg);
      grid_.grad_g_to_r(rg, grad + s * 3 * n);
    }
  }

  // pointwise kernel: energy density, d e / d rho_s into v, and the vector h_s whose divergence is subtracted
  // (neither is stored when only the energy is asked for)
  double* v = want_v ? vxc : nullptr;
  double* h = gga && want_v ? ar.alloc<double>(nspin * 3 * n) : nullptr;
  const auto sum = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) {
    double ra, rb, ga[3] = {0.0, 0.0, 0.0}, gb[3] = {0.0, 0.0, 0.0};
    if (nspin == 1) {
      ra = rb = 0.5 * rt[r];
      if (gga)
        for (int a = 0; a < 3; ++a) ga[a] = gb[a] = 0.5 * grad[a * n + r];
    } else {
      ra = rt[r];
      rb = rt[n + r];
      if (gga)
        for (int a = 0; a < 3; ++a) {
          ga[a] = grad[a * n + r];
          gb[a] = grad[(3 + a) * n + r];
        }
    }
    const double saa = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
    const double sab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
    const double sbb = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
    double ta = 0.0, tb = 0.0;
    if (mgga) {
      if (have_tau) {
        ta = nspin == 1 ? 0.5 * tau[r] : tau[r];
        tb = nspin == 1 ? ta : tau[n + r];
      } else {
        ta = ra > 0.0 ? 0.5 * xc_tau_unif(2.0 * ra) + saa / (8.0 * ra) : 0.0;
        tb = rb > 0.0 ? 0.5 * xc_tau_unif(2.0 * rb) + sbb / (8.0 * rb) : 0.0;
      }
    }
    const XcPoint p = nspin == 1 ? xc_point_unpolarised(id, ra + rb, 4.0 * saa, ta + tb)
                                 : xc_point(id, ra, rb, saa, sab, sbb, ta, tb);
    acc[0] += p.e;
    if (want_v) {
      v[r] = p.vra;
      if (nspin == 2) v[n + r] = p.vrb;
    }
    if (want_vtau) {
      vtau[r] = p.vta > vtau_floor ? p.vta : vtau_floor;
      if (nspin == 2) vtau[n + r] = p.vtb > vtau_floor ? p.vtb : vtau_floor;
    }
    if (gga && want_v) {
      for (int a = 0; a < 3; ++a) {
        const double ha = 2.0 * p.vsaa * ga[a] + p.vsab * gb[a];
        h[a * n + r] = ha;
        if (nspin == 2) h[(3 + a) * n + r] = 2.0 * p.vsbb * gb[a] + p.vsab * ga[a];
      }
    }
  });
  const double exc = sum[0] * dvol;

  if (gga && want_v) {
    c64* dg = ar.alloc<c64>(grid_.ng());
    double* dr = ar.alloc<double>(n);
    for (int s = 0; s < nspin; ++s) {
      grid_.div_r_to_g(h + s * 3 * n, dg);
      grid_.g_to_r(dg, dr);
      double* vs = v + s * n;
      parallel_for(dev_, n, [=] __device__(i64 r) { vs[r] -= dr[r]; });
    }
  }
  return exc;
}

void XcGrid::strain_derivative(const double* rho, const double* rho_core, double* out6, const double* tau) {
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  const int id = xc_id_;
  const bool gga = xc_is_gga(id);
  const bool mgga = xc_is_mgga(id);
  LDFT_REQUIRE(!mgga || tau != nullptr, "the stress of a meta-GGA functional needs the kinetic energy density");
  const bool have_core = rho_core != nullptr;
  const double vtau_floor = vtau_floor_;
  const double dvol = grid_.basis().lattice().volume() / static_cast<double>(n);
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  double* rt = ar.alloc<double>(nspin * n);
  parallel_for(dev_, nspin * n, [=] __device__(i64 i) {
    rt[i] = rho[i] + (have_core ? rho_core[i % n] / nspin : 0.0);
  });
  double* grad = nullptr;
  if (gga) {
    grad = ar.alloc<double>(nspin * 3 * n);
    c64* rg = ar.alloc<c64>(grid_.ng());
    for (int s = 0; s < nspin; ++s) {
      grid_.r_to_g(rt + s * n, rg);
      grid_.grad_g_to_r(rg, grad + s * 3 * n);
    }
  }
  const auto sum = reduce_sum<6>(dev_, n, [=] __device__(i64 r, double* acc) {
    double ra, rb, ga[3] = {0.0, 0.0, 0.0}, gb[3] = {0.0, 0.0, 0.0};
    if (nspin == 1) {
      ra = rb = 0.5 * rt[r];
      if (gga)
        for (int a = 0; a < 3; ++a) ga[a] = gb[a] = 0.5 * grad[a * n + r];
    } else {
      ra = rt[r];
      rb = rt[n + r];
      if (gga)
        for (int a = 0; a < 3; ++a) {
          ga[a] = grad[a * n + r];
          gb[a] = grad[(3 + a) * n + r];
        }
    }
    const double saa = ga[0] * ga[0] + ga[1] * ga[1] + ga[2] * ga[2];
    const double sab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
    const double sbb = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
    double ta = 0.0, tb = 0.0;
    if (mgga) {
      ta = nspin == 1 ? 0.5 * tau[r] : tau[r];
      tb = nspin == 1 ? ta : tau[n + r];
    }
    const XcPoint p = nspin == 1 ? xc_point_unpolarised(id, ra + rb, 4.0 * saa, ta + tb)
                                 : xc_point(id, ra, rb, saa, sab, sbb, ta, tb);
    // (the v_tau the Hamiltonian applied: bounded below)
    const double vta = p.vta > vtau_floor ? p.vta : vtau_floor, vtb = p.vtb > vtau_floor ? p.vtb : vtau_floor;
    const double iso = p.e - p.vra * ra - p.vrb * rb - 2.0 * (p.vsaa * saa + p.vsab * sab + p.vsbb * sbb) -
                       vta * ta - vtb * tb;
    const int ia[6] = {0, 1, 2, 1, 0, 0}, ib[6] = {0, 1, 2, 2, 2, 1};
    for (int c = 0; c < 6; ++c) {
      const int a = ia[c], b = ib[c];
      const double aniso = p.vsaa * ga[a] * ga[b] + 0.5 * p.vsab * (ga[a] * gb[b] + ga[b] * gb[a]) + p.vsbb * gb[a] * gb[b];
      acc[c] += (a == b ? iso : 0.0) - 2.0 * aniso;
    }
  });
  for (int c = 0; c < 6; ++c) out6[c] = sum[c] * dvol;
}

}  // namespace ldft
