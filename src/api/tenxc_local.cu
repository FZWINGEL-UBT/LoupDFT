#include "api/tenxc_local.hpp"

#include <cmath>

#include "api/system.hpp"
#include "core/parallel_for.cuh"
#include "operators/xc_sr.hpp"

namespace ldft {

TenXcLocalOperator::TenXcLocalOperator(System& s)
    : s_(s), wf_(s.wfft_w ? *s.wfft_w : (s.gamma_real ? *s.wfft_g : *s.wfft)),
      ham_(*s.dev, wf_, s.scf_nonlocal(), 1),
      veff_(s.dev->arena().alloc<double>(wf_.nfft())), vtau_(s.dev->arena().alloc<double>(wf_.nfft())) {
  ham_.set_tau_form(s.scf_ham().tau_paired());
}

TenXcLocal TenXcLocalOperator::apply(const c64* psi, int nbands, int nocc, bool target, c64* hpsi) {
  System& s = s_;
  LDFT_REQUIRE(nbands == s.nbands, "TenXC: the local operator requires the reference band stride");
  Device& dev = *s.dev;
  Arena& ar = dev.arena();
  ArenaScope scope(ar);
  RhoGrid& fine = *s.grid;
  const i64 n = fine.nfft(), ng = fine.ng();
  const double dv = s.lat.volume() / static_cast<double>(n);
  const double* weight = s.scf_driver->d_weights();  // validated fixed occupations, including w_k

  // Reuse the two wave-grid density buffers for the potentials. On dual grids the Fourier transfer
  // back to the wave grid is the adjoint of the transfer to the fine grid in the dV-weighted metric.
  DensityBuilder density(dev, wf_, 1);
  density.set_tau_form(ham_.tau_paired());
  density.build(psi, weight, nbands, veff_, vtau_, nocc);
  TenXcLocal e{};
  double xc_trace;
  {
    ArenaScope fields(ar);
    double* rho = veff_;
    double* tau = vtau_;
    if (s.grid_w) {
      rho = ar.alloc<double>(n);
      tau = ar.alloc<double>(n);
      fine.spectral_transfer(*s.grid_w, veff_, rho, 1);
      fine.spectral_transfer(*s.grid_w, vtau_, tau, 1);
    }
    c64* rg = ar.alloc<c64>(ng);
    c64* vh = ar.alloc<c64>(ng);
    double* grad = ar.alloc<double>(3 * n);
    fine.r_to_g(rho, rg);
    e.e_hartree = s.potential->hartree(rg, vh);
    fine.grad_g_to_r(rg, grad);

    // TenXC §2: r2SCAN (Furness et al., JPCL 11, 8208 (2020)), HJS exchange attenuation
    // (JCP 128, 194105 (2008)) and the fitted correlation complement used by the molecular model.
    // Keep the exact partial derivatives, including the chain rule at tau_W: no SCF v_tau floor.
    const double ax = target ? .5 : 1.;
    const auto sr = reduce_sum<3>(dev, n, [=] __device__(i64 i, double* acc) {
      const double x = grad[i], y = grad[n + i], z = grad[2 * n + i];
      const double sigma = x * x + y * y + z * z;
      double ex, xr, xs, xt, ec, cr, cs, ct;
      gto::xcg_sr_r2scan_x(rho[i], sigma, tau[i], .42, ex, xr, xs, xt);
      gto::xcg_sr_r2scan_c(rho[i], sigma, tau[i], .42, 1., ec, cr, cs, ct);
      const double vr = ax * xr + .5 * cr, vs2 = 2. * ax * xs + cs, vt = ax * xt + .5 * ct;
      acc[0] += ex;
      acc[1] += ec;
      acc[2] += rho[i] * vr + sigma * vs2 + tau[i] * vt;
      rho[i] = vr;
      tau[i] = vt;
      grad[i] = vs2 * x;
      grad[n + i] = vs2 * y;
      grad[2 * n + i] = vs2 * z;
    });
    e.e_x_sr_semilocal = sr[0] * dv;
    e.e_c_sr_semilocal = sr[1] * dv;
    xc_trace = sr[2] * dv;
    // -div is the adjoint of the spectral gradient. Combine all reciprocal terms before the IFFT.
    fine.div_r_to_g(grad, rg);
    const c64* vi = s.ions->vloc_g();
    parallel_for(dev, ng, [=] __device__(i64 g) { rg[g] = vi[g] + vh[g] - rg[g]; });
    fine.g_to_r(rg, grad);
    parallel_for(dev, n, [=] __device__(i64 i) { rho[i] += grad[i]; });
    if (s.grid_w) {
      s.grid_w->spectral_transfer(fine, rho, veff_, 1);
      s.grid_w->spectral_transfer(fine, tau, vtau_, 1);
    }
  }

  ham_.set_potential(veff_, vtau_);
  ham_.apply(psi, hpsi, nbands);

  // Recover T + ionic + nonlocal without a second projector pass. Periodic integration by parts
  // gives Tr(v_xc P) = int(rho v_rho + 2 sigma v_sigma + tau v_tau); Tr(J P) = 2 E_H.
  // In scaled Gamma storage the real part of this dot product is already the full-sphere trace.
  const i64 npw = wf_.basis().npw_pad(), occupied = npw * nocc;
  const auto trace = reduce_sum<1>(dev, wf_.basis().nk() * occupied, [=] __device__(i64 i, double* acc) {
    const i64 j = i + (i / occupied) * (nbands - nocc) * npw;
    acc[0] += weight[j / npw] * conj_mul(psi[j], hpsi[j]).re;
  });
  e.e_one = trace[0] - 2. * e.e_hartree - xc_trace;
  e.e_ewald = s.last_scf.e_ewald;
  LDFT_REQUIRE(std::isfinite(e.e_one) && std::isfinite(e.e_x_sr_semilocal) && std::isfinite(e.e_c_sr_semilocal),
               "TenXC: nonfinite local energy");
  return e;
}

}  // namespace ldft
