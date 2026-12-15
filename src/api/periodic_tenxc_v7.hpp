// Layer 5 (api): Native GPU Periodic Plane-Wave TenXC v7.1 driver fusing:
//   1. Pillar 1: Static Self-Interaction-Free Screened Exchange SEX-1shot (W_0 = W[r2SCAN], zero outer DDH loop;
//                also supports frozen r2SCAN and iterated SEX-SCF for A/B diagnostics),
//   2. Pillar 2: Exact resummed metallic singles rSE(inf) via von Neumann trace inequality,
//   3. Pillar 3: Pure LR-only LR-ph-Dyson (zero-parameter Bloch-ISDF Full-PGG at omega_lo=0.45 default,
//                plus exact-FFT PGG+UEG(c_s=1.0), Iso-PGG, and dRPA controls) with neutral-X(iw) rALDA
//                floor max(x, 0) enforced uniformly in BOTH nspin=1 and nspin=2 and q=0 ISDF G=0 projection,
//   4. Pillar 4: Optional Periodic MR-OS-Ring (zero sigma^2, strictly O(N_k N_mu^3)) paired with exact
//                UEG SR-r2SCAN correlation (eta = 1 - g_lr for pure LR-only, or eta_mr_os_ring when active).
//
// NOTE: Unresummed sigma^2=4.0 OS-MP2_diff (v7-s4) is intentionally excluded from periodic solids.
#pragma once

#include <array>
#include <vector>

namespace ldft {
class System;

struct TenXcV7Options {
  int sex_mode = 1;            // 0 = frozen r2SCAN, 1 = SEX-1shot (W_0=W[r2SCAN], default), 2 = iterated SEX-SCF
  int lr_mode = 1;             // 0 = dRPA, 1 = Full-PGG (default), 2 = PGG+UEG (exact-FFT), 3 = Iso-PGG
  int mr_mode = 0;             // 0 = none (pure LR-only, default), 1 = MR-OS-Ring (zero sigma^2)
  int rse_mode = 1;            // 1 = exact resummed rSE(inf) (default), 2 = semicanonical PT2
  int ncore = 0;               // frozen lowest bands per (spin, k) in LR/MR response
  int max_sex_iter = 1;        // SEX iterations (1 = exact SEX-1shot; >1 = subspace Pulay SEX SCF)
  double etol = 1.0e-7;        // SEX SCF energy convergence tolerance (Ha/cell)
  double gtol = 1.0e-5;        // SEX SCF commutator tolerance (Ha)
  double omega_x = 0.40;       // range-separation parameter for SEX screened exchange W_0 (Bohr^-1)
  double omega_lo = 0.45;      // range-separation parameter for LR-ph-Dyson & target SR-r2SCAN (Bohr^-1)
  double omega_hi = 2.20;      // upper range-separation parameter for MR-OS-Ring when mr_mode == 1 (Bohr^-1)
  double a_sr = 0.0;           // SR exact exchange fraction in SEX and target base (0.0 default in v8; 0.25 explicit control)
  double alpha_mr = 1.0;       // MR-OS-Ring coupling strength when mr_mode == 1
  double c_s = 1.0;            // gradient-tail damper 1/(1 + c_s s^2)^2 for PGG+UEG and static W_0
  double vtau_floor = -0.9;    // coercive v_tau lower bound
  int nomega = 16;             // Gauss-Legendre imaginary-frequency nodes
  double pcut_sigma = 9.0;     // LR G-sphere cutoff in units of omega
  int n_mu = 0;                // Bloch-ISDF interpolating points (0 = auto: max(140, min(6*nb, 560)))
  int use_isdf_pi = -1;        // -1 = auto (ISDF for Full-PGG & SEX W_0; exact-FFT for PGG+UEG/Iso-PGG/dRPA),
                               //  0 = exact-FFT, 1 = Bloch-ISDF
  bool include_head_wings = true;
  bool include_exx_velocity = false;
  bool include_exx_quadrupole = true;
  bool polish_bands = false;  // polish all nb KS bands (incl. empty bands) to strict eigenstate convergence
  std::vector<int> fixed_isdf_idx;  // optional pinned ISDF grid indices for smooth fixed-rank trajectories/FD
};

struct TenXcV7Result {
  // Public C-API output order (37 doubles):
  //  0: e_one               1: e_hartree           2: e_ewald
  //  3: e_x_lr              4: e_x_sr              5: e_x_sr_semilocal    6: e_c_sr_semilocal
  //  7: e_smearing          8: e_base              9: e_c_rse
  // 10: e_c_drpa_body      11: e_c_drpa_hw        12: e_c_drpa
  // 13: e_c_dyson_body     14: e_c_dyson_hw       15: e_c_dyson
  // 16: e_c_mr_ring        17: e_tot
  // 18: gap_r2scan         19: gap_sex_1shot      20: gap
  // 21: eps_inf_rpa_x      22: eps_inf_rpa_y      23: eps_inf_rpa_z
  // 24: eps_inf_px_x       25: eps_inf_px_y       26: eps_inf_px_z
  // 27: omega_p2_x         28: omega_p2_y         29: omega_p2_z
  // 30: w_lr_00_ratio      31: e_x_lr_quad        32: k_tf2               33: mag_sex
  // 34: commutator_norm    35: delta_e            36: isdf_rank_rel_err
  std::array<double, 37> values;

  // Public C-API integer counts (14 ints):
  //  0: sex_iterations   1: nk       2: nbands   3: nspin   4: ncore
  //  5: nq               6: ng_lr_max  7: nomega  8: n_mu
  //  9: flags_used (bit0=is_metal, bit1=used_isdf_pi, bit2=parent_converged)
  // 10: n_w_updates     11: sex_status (0=disabled, 1=oneshot_complete, 2=converged, 3=max_iter_reached)
  // 12: sex_stop_reason (0=disabled, 1=oneshot_complete, 2=tolerance_met, 3=max_iter_reached)
  // 13: isdf_rank_status (0=unchecked, 1=passed, 2=escalated_passed, -1=above_tol)
  std::array<int, 14> counts;
  std::vector<int> isdf_idx;  // chosen Bloch-ISDF grid anchor indices (empty when ISDF not built)
};

TenXcV7Result periodic_tenxc_v7(System& s, const TenXcV7Options& opt);

}  // namespace ldft
