// Layer 3 (operators): exchange-correlation energy and potential on the real-space grid.
//
// The density enters as [nspin][nfft] valence spin densities plus an optional core density (shared equally
// by the spin channels). For gradient-corrected functionals the gradient is taken spectrally on the
// density sphere and the potential is v_s = d e / d rho_s - div (2 v_ss grad rho_s + v_ss' grad rho_s').
// Meta-GGA functionals also take the kinetic energy densities tau[nspin][nfft] of the valence electrons and
// return v_tau,s = d e / d tau_s, which the Hamiltonian applies as -(1/2) div (v_tau grad).
//
// The lower bound on v_tau. With the kinetic energy the meta-GGA term makes the operator
// -(1/2) div ((1 + v_tau) grad), which is positive only while 1 + v_tau >= 0 on the grid. r2SCAN's v_tau is
// positive wherever the density matters, but at points of low density where the density gradient vanishes
// and one orbital dominates (alpha near 0, e.g. midway between the periodic images of a molecule) its
// correlation part behaves like -0.2 rho^(-1/3) and falls far below -1: measured -34 for H2 in a 16 Bohr
// box at rho = 1e-9. The Hamiltonian is then unbounded below on a fine grid, and the eigensolver follows:
// SCF energies of +40 Ha between steps, no convergence. The v_tau handed out is therefore max(v_tau, floor)
// with floor = -0.9 by default; the same value enters the stress. Where it acts the kinetic energy density
// is of the order 1e-9 and smaller, so the energy functional the forces derive from is changed by less
// than they are converged to (tests/test_mgga.py).
#pragma once
#include "core/device.hpp"
#include "crystal/symmetry.hpp"
#include "operators/rho_grid.hpp"

namespace ldft {

class XcGrid {
 public:
  XcGrid(Device& dev, RhoGrid& grid, int xc_id, int nspin);

  int xc_id() const { return xc_id_; }
  void set_vtau_floor(double floor) { vtau_floor_ = floor; }
  // r2SCAN's alpha regularised below 0 (xc_tau_alpha_reg): on for ultrasoft and PAW data sets, whose grid tau
  // carries no augmentation
  void set_alpha_reg(bool on) { alpha_reg_ = on; }
  bool alpha_reg() const { return alpha_reg_; }
  double vtau_floor() const { return vtau_floor_; }
  // Evaluate the functional once per orbit of grid points under the operations of sym that map the grid
  // onto itself (the speed list's "r2SCAN once per symmetry orbit": the eighth review measured the point
  // kernel at 3.7% of a whole calculation at twelve times the cutoff, 1.5% at four times). The inputs are
  // symmetric (a symmetrised density and tau, a symmetric core), so the energy density and the scalar
  // derivatives d e / d rho, d e / d sigma, d e / d tau are equal on an orbit; the vectors whose
  // divergence enters the potential take each point's own gradient. Persistent arena memory (call at
  // set-up, once); used where the orbits number less than 0.8 of the points. Not for the stress.
  void set_orbits(const Symmetry& sym);
  int norbits() const { return norb_; }  // 0: every point evaluated
  bool needs_tau() const;
  // Writes vxc[nspin][nfft] and vtau[nspin][nfft] (each if not null) and returns E_xc (Ha). rho_core may
  // be null. A meta-GGA functional called without tau uses the estimate tau_unif + tau_W of each spin
  // density (a starting potential before any wavefunctions exist; its vxc is not a functional derivative).
  // tau_core (meta-GGAs, may be null): the core's kinetic energy density, added to tau as rho_core is to
  // rho (shared equally by the spins); used only together with tau.
  double evaluate(const double* rho, const double* rho_core, double* vxc, const double* tau = nullptr,
                  double* vtau = nullptr, const double* tau_core = nullptr);

  // dE_xc / d eps_ab for strain at fixed plane-wave coefficients of the total density (valence + core),
  // as six components (xx, yy, zz, yz, xz, xy) in Ha:
  //   delta_ab int (e - sum_s v_s rho_s - 2 sum v_ss' sigma_ss' - sum_s v_tau,s tau_s)
  //     - 2 int sum v_ss' d_a rho_s d_b rho_s'
  // The explicit strain dependence of the core charge is a separate term (Stress), and so is the
  // anisotropic part of the kinetic energy density's (Hamiltonian::tau_strain).
  // (with tau_core: the core's tau taken, like the total density, at fixed coefficients; its explicit strain
  // dependence is the core term of Stress)
  void strain_derivative(const double* rho, const double* rho_core, double* out6, const double* tau = nullptr,
                         const double* tau_core = nullptr);

 private:
  Device& dev_;
  RhoGrid& grid_;
  int xc_id_, nspin_;
  double vtau_floor_ = -0.9;
  bool alpha_reg_ = false;
  int norb_ = 0;
  i32* d_orbit_of_ = nullptr;  // [nfft]
  i32* d_rep_ = nullptr;       // [norb]: a point of each orbit
  double* d_count_ = nullptr;  // [norb]: its points
};

}  // namespace ldft
