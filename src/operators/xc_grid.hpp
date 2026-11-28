// Layer 3 (operators): exchange-correlation energy and potential on the real-space grid.
//
// The density enters as [nspin][nfft] valence spin densities plus an optional core density (shared equally
// by the spin channels). For gradient-corrected functionals the gradient is taken spectrally on the
// density sphere and the potential is v_s = d e / d rho_s - div (2 v_ss grad rho_s + v_ss' grad rho_s').
#pragma once
#include "core/device.hpp"
#include "operators/rho_grid.hpp"

namespace ldft {

class XcGrid {
 public:
  XcGrid(Device& dev, RhoGrid& grid, int xc_id, int nspin);

  int xc_id() const { return xc_id_; }
  // Writes vxc[nspin][nfft] (if not null) and returns E_xc (Ha). rho_core may be null.
  double evaluate(const double* rho, const double* rho_core, double* vxc);

  // dE_xc / d eps_ab for strain at fixed plane-wave coefficients of the total density (valence + core),
  // as six components (xx, yy, zz, yz, xz, xy) in Ha:
  //   delta_ab int (e - sum_s v_s rho_s - 2 sum v_ss' sigma_ss') - 2 int sum v_ss' d_a rho_s d_b rho_s'
  // The explicit strain dependence of the core charge is a separate term (Stress).
  void strain_derivative(const double* rho, const double* rho_core, double* out6);

 private:
  Device& dev_;
  RhoGrid& grid_;
  int xc_id_, nspin_;
};

}  // namespace ldft
