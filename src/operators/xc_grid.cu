#include "operators/xc_grid.hpp"

#include "core/parallel_for.cuh"
#include "operators/xc_functional.hpp"

namespace ldft {

XcGrid::XcGrid(Device& dev, RhoGrid& grid, int xc_id, int nspin) : dev_(dev), grid_(grid), xc_id_(xc_id), nspin_(nspin) {
  LDFT_REQUIRE(nspin == 1 || nspin == 2, "nspin must be 1 or 2");
}

bool XcGrid::needs_tau() const { return xc_is_mgga(xc_id_); }

namespace {

// The arguments of the point kernels at grid point r: spin densities, their gradients and tau.
struct XcArgs {
  double ra, rb, ga[3], gb[3], saa, sab, sbb, ta, tb;
};

LDFT_HD inline XcArgs xc_args(i64 r, i64 n, int nspin, bool gga, bool mgga, const double* rt, const double* grad,
                              const double* tau) {
  XcArgs x{0.0, 0.0, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (nspin == 1) {
    x.ra = x.rb = 0.5 * rt[r];
    if (gga)
      for (int a = 0; a < 3; ++a) x.ga[a] = x.gb[a] = 0.5 * grad[a * n + r];
  } else {
    x.ra = rt[r];
    x.rb = rt[n + r];
    if (gga)
      for (int a = 0; a < 3; ++a) {
        x.ga[a] = grad[a * n + r];
        x.gb[a] = grad[(3 + a) * n + r];
      }
  }
  x.saa = x.ga[0] * x.ga[0] + x.ga[1] * x.ga[1] + x.ga[2] * x.ga[2];
  x.sab = x.ga[0] * x.gb[0] + x.ga[1] * x.gb[1] + x.ga[2] * x.gb[2];
  x.sbb = x.gb[0] * x.gb[0] + x.gb[1] * x.gb[1] + x.gb[2] * x.gb[2];
  if (mgga) {
    if (tau) {
      x.ta = nspin == 1 ? 0.5 * tau[r] : tau[r];
      x.tb = nspin == 1 ? x.ta : tau[n + r];
    } else {
      x.ta = x.ra > 0.0 ? 0.5 * xc_tau_unif(2.0 * x.ra) + x.saa / (8.0 * x.ra) : 0.0;
      x.tb = x.rb > 0.0 ? 0.5 * xc_tau_unif(2.0 * x.rb) + x.sbb / (8.0 * x.rb) : 0.0;
    }
  }
  return x;
}

// tau + tau_core / nspin per spin (tau of one spin channel holds the total for nspin = 1), in the arena
const double* with_core_tau(Device& dev, int nspin, i64 n, const double* tau, const double* tau_core) {
  if (!tau || !tau_core) return tau;
  double* t = dev.arena().alloc<double>(nspin * n);
  const double f = nspin == 1 ? 1.0 : 0.5;
  parallel_for(dev, nspin * n, [=] __device__(i64 i) { t[i] = tau[i] + f * tau_core[i % n]; });
  return t;
}

}  // namespace

double XcGrid::evaluate(const double* rho, const double* rho_core, double* vxc, const double* tau, double* vtau,
                        const double* tau_core) {
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  const int id = xc_id_;
  const bool gga = xc_is_gga(id);
  const bool mgga = xc_is_mgga(id);
  const bool have_tau = tau != nullptr, want_vtau = vtau != nullptr;
  const bool have_core = rho_core != nullptr;
  const bool want_v = vxc != nullptr;
  const double vtau_floor = vtau_floor_;
  const bool areg = alpha_reg_;
  const double dvol = grid_.basis().lattice().volume() / static_cast<double>(n);
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  if (mgga) tau = with_core_tau(dev_, nspin, n, tau, tau_core);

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

  if (!want_v && !want_vtau) {
    // The energy alone (the output density's, every SCF step): a kernel of its own, in which the point
    // kernels' derivatives have no user and their arithmetic is dropped by the compiler.
    const auto esum = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) {
      const XcArgs x = xc_args(r, n, nspin, gga, mgga, rt, grad, have_tau ? tau : nullptr);
      acc[0] += nspin == 1 ? xc_point_unpolarised(id, x.ra + x.rb, 4.0 * x.saa, x.ta + x.tb, areg).e
                           : xc_point(id, x.ra, x.rb, x.saa, x.sab, x.sbb, x.ta, x.tb, areg).e;
    });
    return esum[0] * dvol;
  }

  // pointwise kernel: energy density, d e / d rho_s into v, and the vector h_s whose divergence is subtracted
  double* v = want_v ? vxc : nullptr;
  double* h = gga && want_v ? ar.alloc<double>(nspin * 3 * n) : nullptr;
  const auto sum = reduce_sum<1>(dev_, n, [=] __device__(i64 r, double* acc) {
    const XcArgs x = xc_args(r, n, nspin, gga, mgga, rt, grad, have_tau ? tau : nullptr);
    const double* ga = x.ga;
    const double* gb = x.gb;
    const XcPoint p = nspin == 1 ? xc_point_unpolarised(id, x.ra + x.rb, 4.0 * x.saa, x.ta + x.tb, areg)
                                 : xc_point(id, x.ra, x.rb, x.saa, x.sab, x.sbb, x.ta, x.tb, areg);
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

void XcGrid::strain_derivative(const double* rho, const double* rho_core, double* out6, const double* tau,
                               const double* tau_core) {
  const i64 n = grid_.nfft();
  const int nspin = nspin_;
  const int id = xc_id_;
  const bool gga = xc_is_gga(id);
  const bool mgga = xc_is_mgga(id);
  LDFT_REQUIRE(!mgga || tau != nullptr, "the stress of a meta-GGA functional needs the kinetic energy density");
  const bool have_core = rho_core != nullptr;
  const double vtau_floor = vtau_floor_;
  const bool areg = alpha_reg_;
  const double dvol = grid_.basis().lattice().volume() / static_cast<double>(n);
  ArenaScope scope(dev_.arena());
  Arena& ar = dev_.arena();
  if (mgga) tau = with_core_tau(dev_, nspin, n, tau, tau_core);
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
    const XcPoint p = nspin == 1 ? xc_point_unpolarised(id, ra + rb, 4.0 * saa, ta + tb, areg)
                                 : xc_point(id, ra, rb, saa, sab, sbb, ta, tb, areg);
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
