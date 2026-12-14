#include "api/tenxc_local.hpp"

#include <cmath>

#include "api/system.hpp"
#include "core/parallel_for.cuh"
#include "operators/xc_sr.hpp"

namespace ldft {

TenXcLocalOperator::TenXcLocalOperator(System& s)
    : s_(s), wf_(s.wfft_w ? *s.wfft_w : (s.gamma_real ? *s.wfft_g : *s.wfft)),
      nspin_(s.params.nspin),
      ham_(*s.dev, wf_, s.scf_nonlocal(), nspin_),
      veff_(s.dev->arena().alloc<double>(static_cast<i64>(nspin_) * wf_.nfft())),
      vtau_(s.dev->arena().alloc<double>(static_cast<i64>(nspin_) * wf_.nfft())) {
  ham_.set_tau_form(s.scf_ham().tau_paired());
}

TenXcLocal TenXcLocalOperator::apply(const c64* psi, int nbands, int nocc, bool target, c64* hpsi) {
  TenXcLocalOptions opt{};
  opt.omega = 0.42;
  opt.ax = target ? 0.5 : 1.0;
  opt.ac = 0.5;
  opt.use_ityh = false;
  opt.vtau_floor = -1.0e30;
  return apply_general(psi, nbands, s_.scf_driver->d_weights(), nocc, opt, hpsi);
}

TenXcLocal TenXcLocalOperator::apply_general(const c64* psi, int nbands, const double* d_weights, int nused,
                                             const TenXcLocalOptions& opt, c64* hpsi) {
  System& s = s_;
  LDFT_REQUIRE(nbands == s.nbands, "TenXC: the local operator requires the reference band stride");
  Device& dev = *s.dev;
  Arena& ar = dev.arena();
  ArenaScope scope(ar);
  RhoGrid& fine = *s.grid;
  const int nspin = nspin_;
  const i64 n = fine.nfft(), ng = fine.ng();
  const double dv = s.lat.volume() / static_cast<double>(n);

  // Build valence density and kinetic energy density on wave grid into veff_/vtau_ scratch.
  DensityBuilder density(dev, wf_, nspin);
  density.set_tau_form(ham_.tau_paired());
  density.build(psi, d_weights, nbands, veff_, vtau_, nused);

  TenXcLocal e{};
  double xc_trace = 0.0;
  {
    ArenaScope fields(ar);
    double* rho_val = veff_;
    double* tau_val = vtau_;
    if (s.grid_w) {
      rho_val = ar.alloc<double>(nspin * n);
      tau_val = ar.alloc<double>(nspin * n);
      fine.spectral_transfer(*s.grid_w, veff_, rho_val, nspin);
      fine.spectral_transfer(*s.grid_w, vtau_, tau_val, nspin);
    }

    // Total valence density for Hartree potential (NLCC core does NOT enter Hartree)
    double* rtot_val = ar.alloc<double>(n);
    parallel_for(dev, n, [=] __device__(i64 i) {
      rtot_val[i] = (nspin == 1) ? rho_val[i] : (rho_val[i] + rho_val[n + i]);
    });
    c64* rg = ar.alloc<c64>(ng);
    c64* vh = ar.alloc<c64>(ng);
    fine.r_to_g(rtot_val, rg);
    e.e_hartree = s.potential->hartree(rg, vh);

    // Prepare valence gradients (for exact xc_trace with NLCC) and total (val + core) density/grad/tau for XC.
    const bool has_core = s.ions->has_core();
    const double* rho_core = has_core ? s.ions->rho_core_r() : nullptr;
    const double* tau_core = has_core ? s.ions->tau_core_r() : nullptr;

    double* grad_val = ar.alloc<double>(nspin * 3 * n);
    if (nspin == 1) {
      fine.grad_g_to_r(rg, grad_val);
    } else {
      for (int sp = 0; sp < 2; ++sp) {
        fine.r_to_g(rho_val + sp * n, rg);
        fine.grad_g_to_r(rg, grad_val + sp * 3 * n);
      }
    }

    double* grad_core = nullptr;
    if (has_core) {
      grad_core = ar.alloc<double>(3 * n);
      fine.r_to_g(rho_core, rg);
      fine.grad_g_to_r(rg, grad_core);
    }

    // Output buffers for v_rho[nspin][n], v_tau[nspin][n], and h_vec[nspin][3][n]
    double* vr_out = ar.alloc<double>(nspin * n);
    double* vt_out = ar.alloc<double>(nspin * n);
    double* h_out = ar.alloc<double>(nspin * 3 * n);

    const double mu = opt.omega;
    const double ax = opt.ax;
    const double ax_lr_sl = opt.ax_lr_sl;
    const double ac = opt.ac;
    const bool use_ityh = opt.use_ityh;
    const int sr_c = opt.sr_c;
    const double vt_floor = opt.vtau_floor;

    if (nspin == 1) {
      const auto sr = reduce_sum<4>(dev, n, [=] __device__(i64 i, double* acc) {
        const double rv = rho_val[i], tv = tau_val[i];
        const double gvx = grad_val[i], gvy = grad_val[n + i], gvz = grad_val[2 * n + i];
        const double rt = rv + (rho_core ? rho_core[i] : 0.0);
        const double tt = tv + (tau_core ? tau_core[i] : 0.0);
        const double gx = gvx + (grad_core ? grad_core[i] : 0.0);
        const double gy = gvy + (grad_core ? grad_core[n + i] : 0.0);
        const double gz = gvz + (grad_core ? grad_core[2 * n + i] : 0.0);
        const double sigma = gx * gx + gy * gy + gz * gz;

        double ex = 0.0, xr = 0.0, xs = 0.0, xt = 0.0;
        double ex_lr = 0.0, xlr_r = 0.0, xlr_s = 0.0, xlr_t = 0.0;
        double ec = 0.0, cr = 0.0, cs = 0.0, ct = 0.0;
        if (use_ityh) gto::xcg_sr_r2scan_x_ityh(rt, sigma, tt, mu, ex, xr, xs, xt);
        else gto::xcg_sr_r2scan_x(rt, sigma, tt, mu, ex, xr, xs, xt);
        if (ax_lr_sl != 0.0) {
          double exf = 0.0, xfr = 0.0, xfs = 0.0, xft = 0.0;
          gto::xcg_sr_r2scan_x_ityh(rt, sigma, tt, 0.0, exf, xfr, xfs, xft);
          ex_lr = exf - ex;
          xlr_r = xfr - xr;
          xlr_s = xfs - xs;
          xlr_t = xft - xt;
        }
        if (sr_c == 1) {
          if (rt > 1e-20) gto::xcg_sr_pbe_c(rt, sigma, mu, 1.0, ec, cr, cs);
          ct = 0.0;
        } else if (sr_c == 6) {
          if (rt > 1e-20) gto::xcg_sr_pbe_c(rt, sigma, mu, 0.0, ec, cr, cs);
          ct = 0.0;
        } else if (sr_c >= 2 && sr_c <= 5) {
          gto::xcg_sr_r2scan_c_v6(rt, sigma, tt, mu, static_cast<gto::SrCorrMode>(sr_c - 1), ec, cr, cs, ct);
        } else {
          gto::xcg_sr_r2scan_c(rt, sigma, tt, mu, 1.0, ec, cr, cs, ct);
        }

        const double vr = ax * xr + ax_lr_sl * xlr_r + ac * cr;
        const double vs2 = 2.0 * (ax * xs + ax_lr_sl * xlr_s + ac * cs);
        double vt = ax * xt + ax_lr_sl * xlr_t + ac * ct;
        if (vt < vt_floor) vt = vt_floor;

        const double hx = vs2 * gx, hy = vs2 * gy, hz = vs2 * gz;
        acc[0] += ex;
        acc[1] += ec;
        // Exact valence trace matching Hamiltonian::apply(veff, vtau_clamped):
        // Tr(P_val V_xc) = int(rho_val * vr + grad_val . h + tau_val * vt_clamped) d^3r
        acc[2] += rv * vr + (gvx * hx + gvy * hy + gvz * hz) + tv * vt;
        acc[3] += ex_lr;

        vr_out[i] = vr;
        vt_out[i] = vt;
        h_out[i] = hx;
        h_out[n + i] = hy;
        h_out[2 * n + i] = hz;
      });
      e.e_x_sr_semilocal = sr[0] * dv;
      e.e_c_sr_semilocal = sr[1] * dv;
      xc_trace = sr[2] * dv;
      e.e_x_lr_semilocal = sr[3] * dv;
    } else {
      const auto sr = reduce_sum<4>(dev, n, [=] __device__(i64 i, double* acc) {
        const double ra_v = rho_val[i], rb_v = rho_val[n + i];
        const double ta_v = tau_val[i], tb_v = tau_val[n + i];
        const double gax_v = grad_val[i], gay_v = grad_val[n + i], gaz_v = grad_val[2 * n + i];
        const double gbx_v = grad_val[3 * n + i], gby_v = grad_val[4 * n + i], gbz_v = grad_val[5 * n + i];

        const double rc_half = rho_core ? 0.5 * rho_core[i] : 0.0;
        const double tc_half = tau_core ? 0.5 * tau_core[i] : 0.0;
        const double gcx_h = grad_core ? 0.5 * grad_core[i] : 0.0;
        const double gcy_h = grad_core ? 0.5 * grad_core[n + i] : 0.0;
        const double gcz_h = grad_core ? 0.5 * grad_core[2 * n + i] : 0.0;

        const double ra = ra_v + rc_half, rb = rb_v + rc_half;
        const double ta = ta_v + tc_half, tb = tb_v + tc_half;
        const double gax = gax_v + gcx_h, gay = gay_v + gcy_h, gaz = gaz_v + gcz_h;
        const double gbx = gbx_v + gcx_h, gby = gby_v + gcy_h, gbz = gbz_v + gcz_h;

        const double saa = gax * gax + gay * gay + gaz * gaz;
        const double sbb = gbx * gbx + gby * gby + gbz * gbz;
        const double gtx = gax + gbx, gty = gay + gby, gtz = gaz + gbz;
        const double stot = gtx * gtx + gty * gty + gtz * gtz;

        // Exact spin scaling for SR exchange: e_x(ra, rb) = 0.5 * [e_x(2*ra) + e_x(2*rb)]
        double exa = 0.0, xra = 0.0, xsa = 0.0, xta = 0.0;
        double exb = 0.0, xrb = 0.0, xsb = 0.0, xtb = 0.0;
        if (use_ityh) {
          gto::xcg_sr_r2scan_x_ityh(2.0 * ra, 4.0 * saa, 2.0 * ta, mu, exa, xra, xsa, xta);
          gto::xcg_sr_r2scan_x_ityh(2.0 * rb, 4.0 * sbb, 2.0 * tb, mu, exb, xrb, xsb, xtb);
        } else {
          gto::xcg_sr_r2scan_x(2.0 * ra, 4.0 * saa, 2.0 * ta, mu, exa, xra, xsa, xta);
          gto::xcg_sr_r2scan_x(2.0 * rb, 4.0 * sbb, 2.0 * tb, mu, exb, xrb, xsb, xtb);
        }
        const double ex = 0.5 * (exa + exb);

        double ex_lr = 0.0, xlr_ra = 0.0, xlr_sa = 0.0, xlr_ta = 0.0;
        double xlr_rb = 0.0, xlr_sb = 0.0, xlr_tb = 0.0;
        if (ax_lr_sl != 0.0) {
          double exfa = 0.0, xfra = 0.0, xfsa = 0.0, xfta = 0.0;
          double exfb = 0.0, xfrb = 0.0, xfsb = 0.0, xftb = 0.0;
          gto::xcg_sr_r2scan_x_ityh(2.0 * ra, 4.0 * saa, 2.0 * ta, 0.0, exfa, xfra, xfsa, xfta);
          gto::xcg_sr_r2scan_x_ityh(2.0 * rb, 4.0 * sbb, 2.0 * tb, 0.0, exfb, xfrb, xfsb, xftb);
          ex_lr = 0.5 * (exfa + exfb) - ex;
          xlr_ra = xfra - xra; xlr_sa = xfsa - xsa; xlr_ta = xfta - xta;
          xlr_rb = xfrb - xrb; xlr_sb = xfsb - xsb; xlr_tb = xftb - xtb;
        }

        // Spin-polarized SR correlation
        double ec = 0.0, cra = 0.0, crb = 0.0, cs_tot = 0.0, ct_tot = 0.0;
        if (sr_c == 1) {
          gto::xcg_sr_pbe_c_uks(ra, rb, stot, mu, 1.0, ec, cra, crb, cs_tot);
          ct_tot = 0.0;
        } else if (sr_c == 6) {
          gto::xcg_sr_pbe_c_uks(ra, rb, stot, mu, 0.0, ec, cra, crb, cs_tot);
          ct_tot = 0.0;
        } else if (sr_c >= 2 && sr_c <= 5) {
          gto::xcg_sr_r2scan_c_v6_uks(ra, rb, stot, ta + tb, mu, static_cast<gto::SrCorrMode>(sr_c - 1),
                                      ec, cra, crb, cs_tot, ct_tot);
        } else {
          gto::xcg_sr_r2scan_c_uks(ra, rb, stot, ta + tb, mu, 1.0, ec, cra, crb, cs_tot, ct_tot);
        }

        const double vra = ax * xra + ax_lr_sl * xlr_ra + ac * cra;
        const double vrb = ax * xrb + ax_lr_sl * xlr_rb + ac * crb;
        double vta = ax * xta + ax_lr_sl * xlr_ta + ac * ct_tot;
        double vtb = ax * xtb + ax_lr_sl * xlr_tb + ac * ct_tot;
        if (vta < vt_floor) vta = vt_floor;
        if (vtb < vt_floor) vtb = vt_floor;

        // d(0.5*ex(2*ra, 4*saa))/d(grad_a) = 4 * xsa * grad_a; d(ec(stot))/d(grad_a) = 2 * cs_tot * grad_tot
        const double c_xa = 4.0 * (ax * xsa + ax_lr_sl * xlr_sa);
        const double c_xb = 4.0 * (ax * xsb + ax_lr_sl * xlr_sb);
        const double c_c = 2.0 * ac * cs_tot;
        const double hax = c_xa * gax + c_c * gtx;
        const double hay = c_xa * gay + c_c * gty;
        const double haz = c_xa * gaz + c_c * gtz;
        const double hbx = c_xb * gbx + c_c * gtx;
        const double hby = c_xb * gby + c_c * gty;
        const double hbz = c_xb * gbz + c_c * gtz;

        acc[0] += ex;
        acc[1] += ec;
        acc[2] += ra_v * vra + rb_v * vrb +
                  (gax_v * hax + gay_v * hay + gaz_v * haz) +
                  (gbx_v * hbx + gby_v * hby + gbz_v * hbz) +
                  ta_v * vta + tb_v * vtb;
        acc[3] += ex_lr;

        vr_out[i] = vra;
        vr_out[n + i] = vrb;
        vt_out[i] = vta;
        vt_out[n + i] = vtb;
        h_out[i] = hax;
        h_out[n + i] = hay;
        h_out[2 * n + i] = haz;
        h_out[3 * n + i] = hbx;
        h_out[4 * n + i] = hby;
        h_out[5 * n + i] = hbz;
      });
      e.e_x_sr_semilocal = sr[0] * dv;
      e.e_c_sr_semilocal = sr[1] * dv;
      xc_trace = sr[2] * dv;
      e.e_x_lr_semilocal = sr[3] * dv;
    }

    // Add V_ion + V_H - div(h_s) into vr_out[sp]
    const c64* vi = s.ions->vloc_g();
    double* tmp_r = ar.alloc<double>(n);
    for (int sp = 0; sp < nspin; ++sp) {
      fine.div_r_to_g(h_out + sp * 3 * n, rg);
      parallel_for(dev, ng, [=] __device__(i64 g) { rg[g] = vi[g] + vh[g] - rg[g]; });
      fine.g_to_r(rg, tmp_r);
      double* vs = vr_out + sp * n;
      parallel_for(dev, n, [=] __device__(i64 i) { vs[i] += tmp_r[i]; });
    }

    if (s.grid_w) {
      s.grid_w->spectral_transfer(fine, vr_out, veff_, nspin);
      s.grid_w->spectral_transfer(fine, vt_out, vtau_, nspin);
    } else {
      dev.copy(veff_, vr_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
      dev.copy(vtau_, vt_out, static_cast<std::size_t>(nspin) * n * sizeof(double));
    }
  }

  ham_.set_potential(veff_, vtau_);
  ham_.apply(psi, hpsi, nbands);

  // Recover T + V_ion + V_nl without a second projector pass.
  const i64 npw = wf_.basis().npw_pad();
  const i64 nks = static_cast<i64>(nspin) * wf_.basis().nk();
  const i64 total_w = nks * nbands;
  const auto trace = reduce_sum<1>(dev, total_w * npw, [=] __device__(i64 i, double* acc) {
    const double w = d_weights[i / npw];
    if (w != 0.0) acc[0] += w * conj_mul(psi[i], hpsi[i]).re;
  });
  e.e_one = trace[0] - 2.0 * e.e_hartree - xc_trace;
  e.e_ewald = s.last_scf.e_ewald;
  LDFT_REQUIRE(std::isfinite(e.e_one) && std::isfinite(e.e_x_sr_semilocal) && std::isfinite(e.e_c_sr_semilocal),
               "TenXC: nonfinite local energy");
  return e;
}

}  // namespace ldft
