// Layer 5 (api): Periodic TenXC v4 driver — supports collinear spin (nspin=1,2),
// metallic smearing, NLCC, ITYH SR-r2SCAN exchange, rank-revealing ACE PW GKS,
// tiny G-space LR-dRPA with exact q -> 0 optical head/wings + metallic Drude term,
// and O(N log N) periodic rVV10 nonlocal dispersion.
#pragma once

#include <array>
#include <vector>

namespace ldft {
class System;

struct TenXcV4Options {
  int orbital_space = 0;       // 0 = "pw", 1 = "bands", 2 = "frozen"
  int ncore = 0;               // frozen lowest bands per (spin, k) in LR-dRPA
  int max_iter = 60;           // GKS iterations (ignored if orbital_space == 2)
  double etol = 1.0e-8;        // energy convergence tolerance (Ha/cell)
  double gtol = 1.0e-6;        // residual convergence tolerance (Ha)
  double omega = 0.42;         // range-separation parameter (Bohr^-1)
  int sr_x = 1;                // 0 = legacy HJS ratio, 1 = exact-constraint ITYH r2SCAN
  int sr_c = 0;                // 0 = sr_r2scan_drpa, 1 = sr_pbe_drpa, 2 = sr_r2scan (pure), 3 = sr_r2scan_sosex,
                               // 4 = sr_r2scan_axk, 5 = sr_r2scan_drpa_damp, 6 = sr_pbe (pure)
  double a_lr_scf = 1.0;       // >= 0: fixed LR EXX in GKS SCF; -1: auto DDH (1/eps_inf); -2: global DDH
  double a_sr_scf = 0.0;       // SR exact exchange fraction in GKS orbital solve
  double a_sr = 0.0;           // SR exact exchange fraction in target energy
  double c_sr_c = 1.0;         // SR semilocal correlation fraction in target energy
  double vtau_floor = -0.9;    // coercive v_tau lower bound
  double vv10_scale = 0.0;     // rVV10 weight added into e_tot (e_c_rvv10 is always reported unscaled)
  double vv10_b = 10.0;        // rVV10 b parameter
  double vv10_c = 0.0093;      // rVV10 C parameter
  int nomega = 28;             // Gauss-Legendre imaginary-frequency nodes for LR-dRPA
  double pcut_sigma = 9.0;     // LR G-sphere cutoff in units of omega
  int ddh_max_iter = 3;        // max self-consistent DDH dielectric outer updates (when a_lr_scf < 0)
  double ddh_init_alpha = -1.0;        // < 0: auto iter-0 probe (<= -1.5 enables false-metal escape); >= 0: seed alpha
  bool ddh_escape_false_metal = false; // trial a_seed=0.20 once when iter-0 probe gives 0 on an insulator candidate
  bool include_head_wings = true;
  bool include_exx_velocity = true;
  bool include_exx_quadrupole = false;  // add analytical O(1/V_super) EXX q -> 0 quadrupole finite-size correction
  // --- TenXC v6 extensions (defaults preserve 100% backward compatibility for v4/v5) ---
  int xring_mode = 0;            // 0 = none (v4/v5), 1 = LR-AC-SOSEX, 2 = LR-AXK
  int nomega_xring = 16;         // Gauss-Legendre imaginary-frequency nodes for Delta M_x(i*omega)
  double xring_lr_tol = 1.0e-7;  // low-rank cutoff on Delta M_x (<= 0: exact full-rank)
  int rse_mode = 0;              // 0 = legacy v4/v5, 1 = exact resummed rSE(inf), 2 = occ-detected semicanonical PT2
  bool xring_use_ibz = true;     // fold q-points via System::invariant_operations() (eigenvalue-guarded)
  bool xring_fp64 = false;       // false: c32 body + FP64 accum; true: exact c64 ZGEMM
  int xring_order = 0;           // 0 = auto (Order A vs B), 1 = force Order A, 2 = force Order B
  std::vector<int> response_gpus;  // optional multi-GPU ordinals for xring
};

struct TenXcV4Result {
  // Public output order in loupdft.h:
  //  0: e_one            1: e_hartree        2: e_ewald
  //  3: e_x_lr           4: e_x_sr           5: e_x_sr_semilocal   6: e_c_sr_semilocal
  //  7: e_scf            8: e_base           9: e_c_rse
  // 10: e_c_drpa_body   11: e_c_drpa_hw     12: e_c_drpa
  // 13: e_c_rvv10       14: e_smearing      15: e_tot
  // 16: gap             17: last_de         18: residual
  // 19: eps_inf_x       20: eps_inf_y       21: eps_inf_z
  // 22: omega_p2_x      23: omega_p2_y      24: omega_p2_z
  // 25: a_lr_scf_used   26: e_x_lr_quad
  std::array<double, 27> values;
  //  0: iterations  1: nk  2: nbands  3: nspin  4: ncore  5: nq  6: ng_lr_max  7: nomega
  std::array<int, 8> counts;
};

TenXcV4Result periodic_tenxc_v4(System& s, const TenXcV4Options& opt);

struct TenXcV6Result {
  //  0..26: exact same order as TenXcV4Result (e_tot includes e_c_xring!)
  // 27: e_c_xring_ex2  28: e_c_xring_ho  29: e_c_xring
  std::array<double, 30> values;
  //  0..7: exact same order as TenXcV4Result
  //  8: nq_xring  9: xring_avg_rank  10: xring_flags_used (bit0=ibz, bit1=handoff, bit2=streaming)
  std::array<int, 11> counts;
};

TenXcV6Result periodic_tenxc_v6(System& s, const TenXcV4Options& opt);

}  // namespace ldft
