// Layer 5: periodic TenXC's one-body, electrostatic and semilocal terms, in Hartree per cell.
#pragma once
#include "operators/hamiltonian.hpp"

namespace ldft {
class System;

struct TenXcLocal {
  double e_one, e_hartree, e_ewald;  // e_one includes T, V_ion and V_nl
  double e_x_sr_semilocal, e_c_sr_semilocal;  // unscaled
  double e_x_lr_semilocal = 0.0;  // unscaled (E_x^full_r2SCAN - E_x^sr), nonzero when ax_lr_sl != 0
};

struct TenXcLocalOptions {
  double omega = 0.42;
  double ax = 1.0;        // weight of semilocal SR exchange in V_eff
  double ax_lr_sl = 0.0;  // weight of semilocal LR exchange (X_full - X_sr) in V_eff (DDH: 1 - a_lr_scf)
  double ac = 0.5;        // weight of semilocal SR correlation in V_eff
  bool use_ityh = false;  // false: legacy HJS ratio; true: exact-constraint ITYH r2SCAN
  int sr_c = 0;           // 0: sr_r2scan_drpa; 1: sr_pbe_drpa; 2: sr_r2scan (pure); 3: sr_r2scan_sosex;
                          // 4: sr_r2scan_axk; 5: sr_r2scan_drpa_damp; 6: sr_pbe (pure)
  double vtau_floor = -1.0e30;  // coercive v_tau lower bound (e.g. -0.9 for 3d-TM stability)
};

// Supports nspin=1 and nspin=2, fractional occupations, NLCC (rho_core/tau_core),
// ITYH/HJS SR r2SCAN exchange, and coercive v_tau flooring.
// Device psi and hpsi are distinct [nspin][nk][nbands][npw_pad] in solver storage.
class TenXcLocalOperator {
 public:
  // Construct inside the caller's ArenaScope. The fields live on the wave grid (the smaller
  // grid for dual-grid runs), and stay bound after apply() for a fixed-field orbital solve.
  explicit TenXcLocalOperator(System& s);

  // Legacy closed-shell fixed-occupation interface (100% backward compatible).
  TenXcLocal apply(const c64* psi, int nbands, int nocc, bool target, c64* hpsi);

  // Generalized interface supporting nspin=1/2, fractional occupations d_weights[nks*nbands] (= w_k * occ),
  // NLCC, ITYH SR exchange, and configurable v_tau floor.
  TenXcLocal apply_general(const c64* psi, int nbands, const double* d_weights, int nused,
                           const TenXcLocalOptions& opt, c64* hpsi);

  Hamiltonian& ham() { return ham_; }
  const double* veff() const { return veff_; }
  const double* vtau() const { return vtau_; }

 private:
  System& s_;
  WaveFft& wf_;
  int nspin_;
  Hamiltonian ham_;
  double *veff_, *vtau_;
};

}  // namespace ldft
