// Layer 5 (derived): Exact periodic G-space long-range exchange-ring correlation
// (AC-SOSEX: Jansen, Liu & Angyan, JCP 133, 174106 (2010); Gruneis et al., JCP 131, 154115 (2009);
//  AXK: Bates & Furche, JCP 139, 171103 (2013)) with:
//   - Analytic EX2 + low-rank Delta M_x = 1/2 I - M_x(Q) factorization (zero omega-loop for EX2),
//   - Collinear spin polarization (nspin = 1, 2) and metallic fractional occupations,
//   - Exact q -> 0 13-direction Lebedev head/wings via Schur/Cauchy coupling-constant perturbation
//     E_d = Delta M_x(Q_d) - diag(0, Delta M_x(Q_body)) (1 eigensolve/freq, zero 13x d_Qd OOM,
//     1x body K_body & DW_body reuse across all 13 directions; preserves exact 1-electron
//     self-correlation cancellation E_dRPA + E_SOSEX == 0),
//   - Exact real-Gamma half-sphere unitary basis (diag(-i I_3, U_body): 4x fewer FLOPs, 2x less VRAM,
//     pure real SGEMM/DGEMM and syevd_real without expand_gamma),
//   - Exact p -> 0 bare-exchange dipole-dipole head (1/3 isotropic weight on insulators),
//   - Time-reversal pair folding (k1, k2) <-> (-k2, -k1) and runtime-verified IBZ q-folding,
//   - Auto-selected dual contraction order (Order A ij-tiled vs Order B virtual-first),
//   - Optional zero-PW Mode-1 handoff from LrBandExchange::d_T and (q, p) streaming fallback,
//   - Multi-GPU response_gpus sharding across q-orbits, (k1,k2) pairs, AND nk == 1 Gamma
//     frequencies/tiles via RankThreads + Comm::barrier + gpuMemcpyPeerAsync (HIP-portable).
#pragma once

#include <array>
#include <vector>

#include "core/types.hpp"

namespace ldft {
class System;
struct PeriodicRpaResult;

// Optional zero-PW Mode-1 handoff from LrBandExchange::d_T (built once on parent Q basis):
//   T_{a,b}(sp, pair(ka <= kb), g) = sqrt(v_LR(G_g + kb - ka) / vol) * <u^parent_{ka,a} | e^{-i G_g . r} | u^parent_{kb,b}>.
// With psi_k = Q_k * U_k, M^{(+)}_{o,v}(sp, ka -> kb; g) = (1 / sqrt(nk)) * (U_{ka,o}^H * T(ka,kb;g) * U_{kb,v}).
struct LrBandTensorHandoff {
  struct PairView {
    int ka = 0, kb = 0, ng = 0;
    i64 offset = 0;
    const int* miller = nullptr;  // [3 * ng]
  };
  double omega = 0.0;
  double pcut = 0.0;
  int nspin = 0, nk = 0, nb = 0;
  i64 total_ng = 0;
  const c64* d_T = nullptr;  // [nspin][total_ng][nb][nb], column-major nb x nb
  const c64* d_U = nullptr;  // [nspin][nk][nb][nb], column-major nb x nb
  std::vector<PairView> pairs;
};

struct PeriodicXringOptions {
  int mode = 1;                    // 1 = AC-SOSEX (exact 1e cancellation), 2 = AXK (Bates-Furche 2013)
  double omega = 0.25;             // range-separation parameter (Bohr^-1)
  int ncore = 0;                   // lowest frozen bands per (spin, k)
  int nomega = 16;                 // Gauss-Legendre imaginary-frequency nodes for Delta M_x(i*omega)
  double pcut_sigma = 9.0;         // LR G-sphere cutoff in units of omega
  double lr_tol = 1.0e-7;          // low-rank eigenvalue cutoff on Delta M_x = 1/2 I - M_x (<= 0: exact full-rank)
  bool use_ibz = true;             // fold q-points via System::invariant_operations() (runtime eigenvalue-guarded)
  bool include_head_wings = true;  // exact q -> 0 13-dir Lebedev head/wings + p -> 0 dipole head (insulators)
  bool fp64_body = false;          // false: c32 M_ov + CGEMM + FP64 accum (<1e-6 Ha); true: exact c64 ZGEMM
  int contraction_order = 0;       // 0 = auto (Order A vs B), 1 = force Order A (ij-tiled), 2 = force Order B (vir-first)
  const std::vector<c64>* precomputed_vel = nullptr;  // [3][nks][nb][nb] velocity matrices from periodic_rpa_gspace
  const LrBandTensorHandoff* band_handoff = nullptr;  // optional Mode-1 zero-PW M_ov handoff
  std::vector<int> response_gpus;  // optional multi-GPU ordinals (empty or size <= 1: single GPU)
  // --- Single-pass fused dRPA + exchange-ring fields (default off for standalone callers) ---
  bool compute_drpa = false;          // compute exact dRPA (body + head/wings + eps_inf + omega_p_sq + qmetric) in same pass
  int nomega_drpa = 0;                // requested dRPA frequency count (0 -> use nomega)
  bool include_exx_velocity = true;   // include i[K_LR, r] commutator when computing velocity internally
  double exx_velocity_scale = 0.0;    // LR exact-exchange fraction scaling i[K_LR, r]
  bool vtau_on_wave_grid = true;      // true if vtau lives on wave grid (grid_w when dual); false if on fine grid
  const double* vtau = nullptr;       // optional device [nspin][nfft] meta-GGA v_tau for internal velocity computation
  PeriodicRpaResult* fused_rpa_out = nullptr;  // optional output sink populated when compute_drpa == true
};

struct PeriodicXringResult {
  double xring_ex2 = 0.0;    // analytic 2nd-order exchange-ring term (1/2 I part, Ha/cell)
  double xring_ho = 0.0;     // higher-order screening correction (-Delta M_x part, Ha/cell)
  double xring_total = 0.0;  // xring_ex2 + xring_ho (Ha/cell)
  int nq_eval = 0;           // number of unique q-points evaluated (after TR/IBZ folding)
  int ng_lr_max = 0;
  int avg_rank = 0;          // mean low-rank truncation rank across (q, omega)
  bool used_ibz = false;
  bool used_handoff = false;
  bool used_streaming = false;
};

// psi: device [nspin][nk][nbands][npw_pad] in solver storage (gamma_half if s.gamma_real).
// energies: host [nspin * nk * nbands] in Ha.
// occ: host [nspin * nk * nbands], electrons per band (0..2 for nspin=1, 0..1 for nspin=2).
// dos_weight: optional host [nspin * nk * nbands], -df/de (including g_s = 2/nspin) for metals.
// mesh: full uniform k-mesh dimensions.
PeriodicXringResult periodic_xring_gspace(System& s, const c64* psi, const double* energies,
                                          const double* occ, const double* dos_weight,
                                          const std::array<int, 3>& mesh,
                                          const PeriodicXringOptions& opt);

// Shared fast GKS velocity matrix and Marzari-Vanderbilt/Resta quantum metric builders
// (used by both exact G-space and Bloch-ISDF fused dRPA + exchange-ring paths).
std::vector<c64> periodic_xring_compute_velocity(System& s, const c64* psi_solver, const double* occ,
                                                 const double* dos_weight, const double* vtau,
                                                 bool vtau_on_wave_grid, double omega, double pcut,
                                                 bool include_exx_velocity, double exx_velocity_scale);

void periodic_xring_compute_qmetric(System& s, const c64* psi, const double* occ,
                                    const std::array<int, 3>& mesh, bool is_metal,
                                    double qmetric_out[3][3]);

}  // namespace ldft
