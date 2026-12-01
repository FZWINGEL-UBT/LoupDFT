#include "operators/xc_grid.hpp"

#include <cmath>
#include <vector>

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

LDFT_HD inline XcPoint xc_at(int id, int nspin, const XcArgs& x, bool areg) {
  return nspin == 1 ? xc_point_unpolarised(id, x.ra + x.rb, 4.0 * x.saa, x.ta + x.tb, areg)
                    : xc_point(id, x.ra, x.rb, x.saa, x.sab, x.sbb, x.ta, x.tb, areg);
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

void XcGrid::set_orbits(const Symmetry& sym) {
  LDFT_REQUIRE(norb_ == 0 && !d_orbit_of_, "set_orbits: once, at set-up");
  const auto& dims = grid_.basis().fft_dims();
  const Symmetry g = sym.grid_compatible(dims);
  if (g.nops() <= 1) return;
  const int n1 = dims[0], n2 = dims[1], n3 = dims[2];
  const i64 n = grid_.nfft();
  LDFT_REQUIRE(n == static_cast<i64>(n1) * n2 * n3, "set_orbits: grid size");
  // integer maps of the operations on grid indices: i'_a = sum_b W_ab i_b N_a / N_b + t_a N_a (mod N_a)
  struct GridOp {
    long long m[3][3], t[3];
  };
  std::vector<GridOp> ops;
  const int nd[3] = {n1, n2, n3};
  for (int s = 0; s < g.nops(); ++s) {
    const SymOp& o = g.op(s);
    GridOp q{};
    bool ok = true;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        const long long num = static_cast<long long>(o.w[a][b]) * nd[a];
        ok = ok && num % nd[b] == 0;
        q.m[a][b] = num / nd[b];
      }
      const double tt = o.t[a] * nd[a];
      q.t[a] = static_cast<long long>(std::llround(tt));
      ok = ok && std::fabs(tt - static_cast<double>(q.t[a])) < 1e-6;
    }
    if (ok) ops.push_back(q);
  }
  if (ops.size() <= 1) return;
  // (index r = (i1 * n2 + i2) * n3 + i3, the row-major box of the grid's transforms)
  std::vector<i32> orbit_of(static_cast<std::size_t>(n), -1), rep;
  std::vector<double> count;
  for (i64 r = 0; r < n; ++r) {
    if (orbit_of[r] >= 0) continue;
    const i32 o = static_cast<i32>(rep.size());
    rep.push_back(static_cast<i32>(r));
    const long long i[3] = {r / (static_cast<long long>(n2) * n3), (r / n3) % n2, r % n3};
    double c = 0.0;
    for (const GridOp& q : ops) {
      long long j[3];
      for (int a = 0; a < 3; ++a) {
        long long v = q.t[a];
        for (int b = 0; b < 3; ++b) v += q.m[a][b] * i[b];
        v %= nd[a];
        j[a] = v < 0 ? v + nd[a] : v;
      }
      const i64 rr = (j[0] * n2 + j[1]) * n3 + j[2];
      if (orbit_of[rr] < 0) {
        orbit_of[rr] = o;
        c += 1.0;
      }
    }
    LDFT_REQUIRE(orbit_of[r] == o, "set_orbits: the operations are not a group on the grid");
    count.push_back(c);
  }
  if (static_cast<double>(rep.size()) > 0.8 * static_cast<double>(n)) return;
  norb_ = static_cast<int>(rep.size());
  Arena& ar = dev_.arena();
  d_orbit_of_ = ar.alloc<i32>(n);
  d_rep_ = ar.alloc<i32>(norb_);
  d_count_ = ar.alloc<double>(norb_);
  dev_.upload(d_orbit_of_, orbit_of.data(), orbit_of.size() * sizeof(i32));
  dev_.upload(d_rep_, rep.data(), rep.size() * sizeof(i32));
  dev_.upload(d_count_, count.data(), count.size() * sizeof(double));
}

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

  if (norb_ > 0) {  // once per orbit (set_orbits)
    const i64 norb = norb_;
    const i32* rep = d_rep_;
    const i32* orbit_of = d_orbit_of_;
    const double* cnt = d_count_;
    const double* tz = have_tau ? tau : nullptr;
    if (!want_v && !want_vtau) {
      const auto esum = reduce_sum<1>(dev_, norb, [=] __device__(i64 o, double* acc) {
        acc[0] += cnt[o] * xc_at(id, nspin, xc_args(rep[o], n, nspin, gga, mgga, rt, grad, tz), areg).e;
      });
      return esum[0] * dvol;
    }
    double* q = ar.alloc<double>(7 * norb);  // vra, vrb, vta, vtb, vsaa, vsab, vsbb per orbit
    const auto sum = reduce_sum<1>(dev_, norb, [=] __device__(i64 o, double* acc) {
      const XcPoint p = xc_at(id, nspin, xc_args(rep[o], n, nspin, gga, mgga, rt, grad, tz), areg);
      acc[0] += cnt[o] * p.e;
      q[o] = p.vra;
      q[norb + o] = p.vrb;
      q[2 * norb + o] = p.vta;
      q[3 * norb + o] = p.vtb;
      q[4 * norb + o] = p.vsaa;
      q[5 * norb + o] = p.vsab;
      q[6 * norb + o] = p.vsbb;
    });
    double* v = want_v ? vxc : nullptr;
    double* h = gga && want_v ? ar.alloc<double>(nspin * 3 * n) : nullptr;
    parallel_for(dev_, n, [=] __device__(i64 r) {
      const i64 o = orbit_of[r];
      if (want_v) {
        v[r] = q[o];
        if (nspin == 2) v[n + r] = q[norb + o];
      }
      if (want_vtau) {
        const double ta = q[2 * norb + o], tb = q[3 * norb + o];
        vtau[r] = ta > vtau_floor ? ta : vtau_floor;
        if (nspin == 2) vtau[n + r] = tb > vtau_floor ? tb : vtau_floor;
      }
      if (h) {
        const XcArgs x = xc_args(r, n, nspin, gga, false, rt, grad, nullptr);
        const double vsaa = q[4 * norb + o], vsab = q[5 * norb + o], vsbb = q[6 * norb + o];
        for (int a = 0; a < 3; ++a) {
          h[a * n + r] = 2.0 * vsaa * x.ga[a] + vsab * x.gb[a];
          if (nspin == 2) h[(3 + a) * n + r] = 2.0 * vsbb * x.gb[a] + vsab * x.ga[a];
        }
      }
    });
    if (h) {
      c64* dg = ar.alloc<c64>(grid_.ng());
      double* dr = ar.alloc<double>(n);
      for (int s = 0; s < nspin; ++s) {
        grid_.div_r_to_g(h + s * 3 * n, dg);
        grid_.g_to_r(dg, dr);
        double* vs = v + s * n;
        parallel_for(dev_, n, [=] __device__(i64 r) { vs[r] -= dr[r]; });
      }
    }
    return sum[0] * dvol;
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
