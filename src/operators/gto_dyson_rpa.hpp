// Layer 3 (operators): TenXC v7 GPU O(N^3)/O(N^4) Analytic-Nlam=0 Dyson LR-RPA + F_xc
// and VarPro Laplace sigma^2-regularized MR,OS-MP2 correlation engine.
//
// References:
// - Analytic-Nlam=0 Dyson formula: E_c^{Dyson} = -(1/2pi) int dw Tr[M_0(iw) * (I - ln(I + X(iw)) X(iw)^{-1})],
//   where M_0 = Pi_0^{1/2} V_LR Pi_0^{1/2} and X = Pi_0^{1/2} (V_LR + F_xc) Pi_0^{1/2}.
// - Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel).
// - Olsen & Thygesen, Phys. Rev. B 86, 081103(R) (2012) (rALDA pole-free kernel floor).
// - Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021) (sigma^2-MP2).
// - Dunlap, Connolly & Sabin, J. Chem. Phys. 71, 3396 (1979) (Coulomb-metric RI projection).
#pragma once

#include <cmath>

#include "operators/gto_df.hpp"
#include "operators/gto_thc.hpp"

namespace ldft::gto {

enum DysonFxcMode : int {
  kDysonDrpa = -1,          // Pure LR-dRPA (K = V_LR, zero PGG grid work)
  kDysonIsoPgg = 0,         // Pure Iso-Orbital PGG (default; zero 1-pt f_xc^{LR-UEG}, exact 1e & 2e)
  kDysonFullPgg = 1,        // Pure Full-PGG (w_iso := 1, zero 1-pt f_xc^{LR-UEG})
  kDysonIsoPggUeg = 2,      // Legacy Rev 2.0 Iso-PGG + raw 1-pt f_xc^{LR-UEG}
  kDysonIsoPggUegCs1 = 3,   // Iso-PGG + gradient-damped f_xc^{LR-UEG} / (1 + s^2)^2
};

enum MrCorrMode : int {
  kMrLegacy = 0,     // Legacy signed-sigma2 dispatch (>0: sigma^2-OS-MP2 diff, <0: R_OS(alpha*(V_hi - V_lo)), 0: none)
  kMrRingDiff = 3,   // TenXC v7.2 Design B: R_OS(V_hi) - R_OS(V_lo) reusing Pi_a, Pi_b and LR total-spin dRPA(V_lo)
  kMrLogRpa = 4,     // TenXC v8: strictly-concave cross-spin Log-RPA OS-MR diff (sigma2 carries mr_beta > 0)
};

// t = beta*x/2 (x = total RKS eigenvalue or twice the UKS singular value).
// Return the dimensionless integrand; multiply by 2/beta^2 after summation.
inline double mr_log_integrand(double t, double eta) {
  if (t <= 0.0) return 0.0;
  const double base = t < 1.e-4 ? -t * t * (0.5 - t * (1.0 / 3.0 - t * (0.25 - 0.2 * t)))
                               : std::log1p(t) - t;
  const double q = t / (1.0 + t);
  return base + (2.0 * eta * t) * q * q * q;
}

// TenXC v8 open-shell unpaired-spin LR-AC-SOSEX modes (exact 0.0 on RKS, 1e, and He2+; strictly O(N^3)).
enum SosexV8Mode : int {
  kSosexNone = 0,     // Off (legacy v7 / v7.2)
  kSosexVhResW2 = 1,  // Symmetric virtual-hole LR-AC-SOSEX with Iso-PGG residual K_{ss}^{res} = V_LR + F_{x,s}^{Iso-PGG}
};

// Unified C^inf shifted-SiLU rALDA positive-part smoother shared identically by energy (dyson_f_scalar)
// and analytic nuclear-gradient / NMR response (ralda_mode == 2):
//   p_sh(x) = x / (1 + exp(-(x + kDysonSmoothShift) / kDysonSmoothEps))
// Properties:
//   - p_sh(0) == 0 identically (exact 1-electron energy = 0 Ha);
//   - For all x >= 0: (x + shift)/eps >= 42 -> exp(-42) ~ 5.7e-19 < eps_mach -> p_sh(x) == x to full FP64
//     precision (exact 2-electron He/H2 parity < 1e-15 Ha);
//   - For all x <= -2*shift: p_sh(x) == 0 to full FP64 precision (preserves Olsen-Thygesen rALDA negative-mode floor);
//   - Globally C^inf, strictly pole-free (min p_sh > -shift >> -1), and O(1) benign derivatives around x = 0.
constexpr double kDysonSmoothEps = 2.0e-5;
constexpr double kDysonSmoothShift = 42.0 * kDysonSmoothEps;

struct DysonV7Result {
  double ec_drpa = 0.0;    // Long-range dRPA correlation energy at omega_lo (Eh)
  double ec_dyson = 0.0;   // Analytic-Nlam=0 Dyson LR-RPA + F_xc correlation energy at omega_lo (Eh)
  double ec_mr_os = 0.0;   // Mid-range opposite-spin term: sigma^2-OS-MP2, MR-OS-Ring, ring_diff, or Log-RPA (Eh)
  double ec_os_hi = 0.0;   // OS(omega_hi) term (Eh)
  double ec_os_lo = 0.0;   // OS(omega_lo) term (Eh)
  double ec_sosex = 0.0;   // TenXC v8 unpaired-spin virtual-hole LR-AC-SOSEX energy (Eh; exact 0 on RKS)
  double x_min = 0.0;      // Minimum eigenvalue of X(iw) before rALDA floor / Stoner guard
  double t_grid = 0.0;     // Wall time (s) building auxiliary-projected F_xc kernel on GPU
  double t_bia = 0.0;      // Wall time (s) forming B^J_{P, ia} MO-pair tensor (or THC X_o/X_v)
  double t_dyson = 0.0;    // Wall time (s) in Dyson frequency loop
  double t_mros = 0.0;     // Wall time (s) in contour-shifted Laplace sigma^2-OS-MP2 loop
  // Detailed v7.2 phase & resource telemetry:
  double t_thc_ao_build = 0.0;  // Lazy THC AO-factor build (ensure_ao_built)
  double t_vfac = 0.0;          // V_lo / V_mr spectral factorizations
  double t_pi0 = 0.0;           // Pi_0(iw) formation (RI chunks, tiled RI panels, or THC space-time)
  double t_pi0_factor = 0.0;    // Pi_0(iw) = L L^T Cholesky / sqrt factorization
  double t_x_build = 0.0;       // X(iw) = L^T K L assembly
  double t_syevd = 0.0;         // X(iw) eigensolve (CPU OpenMP or GPU syevd)
  double t_trace = 0.0;         // Dyson trace contraction Tr[M_0 f(X)]
  double t_drpa = 0.0;          // dRPA Cholesky diagnostic
  double t_pgg_setup = 0.0;     // Grid upload + spin-grid + V_lo/V_hi build before PGG contraction
  double t_pgg_eval = 0.0;      // PGG + F_loc auxiliary contraction
  int nbatches = 0;             // Number of Dyson frequency batches
  int bmax = 0;                 // Max frequencies per Dyson batch
  int ntau = 0;                 // THC minimax imaginary-time points (0 for RI / direct small-occ)
  int ri_panels = 0;            // Max occupied panels per pass in tiled RI (0 for in-core RI / THC)
  int ri_passes = 0;            // Total B_j -> B_{P,panel} passes in tiled RI
  int pgg_method = 0;           // 0=none/algebraic, 1=Tile-LR Path A, 2=Cached Path B, 3=Slab Path B
  int pgg_n_act = 0;            // Active grid points after screening/compaction
  int pgg_r_used = 0;           // Total Tile-LR rank used (Path A)
  int pgg_r_cap = 0;            // Tile-LR rank capacity allocated (Path A)
  int thc_nmu = 0;              // THC grid size n_mu (0 for RI)
  int thc_solver_mode = 0;      // GtoThc::ao_solver_mode() (0=unset, 1=syevd, 2=cholesky+trsm)
  int tiled_ri = 0;             // 1 if tiled/panelled RI middle tier engaged, else 0
  std::size_t arena_hw_start = 0;
  std::size_t arena_hw_grid = 0;
  std::size_t arena_hw_bia = 0;
  std::size_t arena_hw_dyson = 0;
  std::size_t arena_hw_mros = 0;
};

// Reusable Layer-3 builders shared between ri_v7_corr and native GPU NMR/gradient response kernels:
//   - build_v7_v_aux: exact analytical 2-center V_aux(omega) = W^T V_2c(omega) W (or I if omega >= 1e5).
//   - build_v7_dyson_kernel_rks: exact RI-DF auxiliary-projected LR Dyson kernel K_aux = V_lo + F_xc.
void build_v7_v_aux(Device& dev, const GtoDf& df_j, double omega, double* d_v_aux);
void build_v7_dyson_kernel_rks(const GtoDf& df_j, const double* d_co_full, int nocc_full, const double* points,
                               int npoints, double omega_lo, int fxc_mode, double pgg_rho_cut, int ozaki_slices,
                               const double* d_v_lo, double* d_k_aux);

// Exact analytic derivatives of L_PGG = Tr[G_K @ F_x^PGG(R, C_o)] = Tr[(W G_K W^T) @ F_{x,raw}^PGG(R, C_o)]
// (at fixed fitting metric W = J_2c^{-1/2}) for closed-shell RKS Iso-PGG / Full-PGG (Petersilka, Gossmann &
// Gross, PRL 76, 1212 (1996); Becke, JCP 88, 2547 (1988); Johnson, Gill & Pople, JCP 98, 5612 (1993)):
//   - v_pgg_ao   : optional host (nao x nocc_full, col-major) exact dL_PGG / dC_o (all occupied orbitals)
//   - grad_atoms : optional host (natm x 3, row-major) exact explicit dL_PGG / dR at fixed C_o & W
//                  (aux centers, moving grid points in aux/v_LR/AO, AO centers, and Becke weight derivatives).
// When fxc_mode == kDysonDrpa or nocc_full <= 1 (exact algebraic K = 0.5 V_lo), writes zeros.
void pgg_grad_rks(const GtoDf& df_j, const double* co_full, int nocc_full, const double* points, int npoints,
                  const int* owner, const double* vol, int natm, const double* atoms, const int* ao_atom,
                  const int* aux_atom, const double* radii_a, double omega_lo, int fxc_mode, double pgg_rho_cut,
                  const double* g_k_aux, double* v_pgg_ao, double* grad_atoms);

// Exact gauge-invariant GIAO 0th- and 1st-order magnetic orbital derivatives of L_PGG = Tr[G_K @ F_x^PGG(B, C_o)]
// for closed-shell RKS Iso-PGG / Full-PGG (Petersilka, Gossmann & Gross, PRL 76, 1212 (1996); Dobson, JCP 98,
// 8870 (1993) when current_mgga == true):
//   - co_full    : host (nao x nocc_full, col-major) ground-state occupied MOs C_o^(0)
//   - c1_o       : host (3 x nao x nocc_full, each slice nao x nocc_full col-major) 1st-order imaginary MOs C_o^(1B,x)
//   - ao_centers : host (nao x 3, row-major) atomic centers R_mu in Bohr for each AO basis function
//   - g_k_aux    : host (naux x naux, symmetric) dE_dyson / dK_aux
//   - v_pgg_0    : optional host (nao x nocc_full, col-major) exact dL_PGG / dC_o at B = 0
//   - v_pgg_1    : optional host (3 x nao x nocc_full, each slice col-major) exact Im[d/dB_x (dL_PGG / dC_o^*)]
// When fxc_mode == kDysonDrpa or nocc_full <= 1, writes zeros.
void pgg_nmr_rks(const GtoDf& df_j, const double* co_full, int nocc_full, const double* c1_o, const double* ao_centers,
                 const double* points, int npoints, double omega_lo, int fxc_mode, double pgg_rho_cut,
                 bool current_mgga, const double* g_k_aux, double* v_pgg_0, double* v_pgg_1);

// Exact nuclear gradient of L_X = Tr[X_bar_tot^T X_ao] for smooth fixed-Becke-grid AO-LS-THC
// (Song & Martinez, JCP 147, 161723 (2017)), combining AO-center (-t), moving THC grid-point (+t),
// and unadjusted original Becke partition weight (radii_a = 0) derivatives.
// d_x_bar_tot: device (nao x nmu col-major); grad_atoms: host (natm x 3, overwritten).
void eval_thc_x_grad_atoms(const GtoDf& df_j, const GtoThc& thc_j, const double* d_x_bar_tot, const int* owner,
                           const double* vol, int natm, const double* atoms, const int* ao_atom, double* grad_atoms);

// Closed-shell RKS fused TenXC v7 post-SCF correlation using the existing Coulomb-metric fit_j (omega == 0):
//   - Computes exact RI-DF auxiliary-projected Dyson LR-RPA + F_xc at omega_lo (Rep D, neutral-X rALDA floor)
//   - Computes exact O(N^4) 28-node contour-shifted Laplace sigma^2-MR,OS-MP2 = OS(omega_hi) - OS(omega_lo)
//     reusing the SAME B^J_{P, ia} tensor and exact analytical 2-center V^{omega} matrices (zero fit_hi build!).
//
// co_full: host nao x nocc_full column-major (ALL occupied orbitals for exact ground-state rho, w_iso, gamma).
// ncore: frozen-core occupied count (0 <= ncore <= nocc_full); active occupied slice is co_full[:, ncore:].
// cv: host nao x nvirt column-major; eps_o_act: length (nocc_full - ncore); eps_v: length nvirt.
// points: host npoints x 4 [x, y, z, w] in Bohr (signed Becke weights supported!).
// omega_lo > 0: LR Dyson cutoff; omega_hi > omega_lo (or <= 0 to skip MR,OS);
// sigma2 > 0: 28-node contour-shifted Laplace sigma^2-MR,OS-MP2 diff (default 4.0);
// sigma2 < 0: zero-sigma^2 MR-OS-Ring with alpha = -sigma2 reusing Pi_0(iw) (V_mr = V(omega_hi) - V(omega_lo));
// sigma2 == 0: skip MR,OS (pure LR-only).
// ozaki_slices: -1 = FP32 TC B^J / Pi0 / Laplace GEMMs (FP64 kernels/eig/reduction); 0 = FP64; 2..9 = Ozaki.
// fxc_mode: DysonFxcMode (-1=dRPA, 0=Iso-PGG [default], 1=Full-PGG, 2=Iso-PGG+UEG, 3=Iso-PGG+UEG_cs1).
// pgg_rho_cut: smooth vacuum-tail density guard s_vac = rho^2/(rho^2 + rho_cut^2) against diffuse-aux leakage.
DysonV7Result ri_v7_corr(const GtoDf& df_j, const double* co_full, int nocc_full, int ncore, const double* cv,
                         int nvirt, const double* eps_o_act, const double* eps_v, const double* points, int npoints,
                         double omega_lo, double omega_hi, double sigma2, const double* omegas, const double* weights,
                         int nomega, int ozaki_slices = -1, int fxc_mode = kDysonIsoPgg, double pgg_rho_cut = 1e-6,
                         int mr_mode = kMrLegacy, double mr_eta = 0.0);

// Unrestricted spin-polarized UKS fused TenXC v7 post-SCF correlation (either spin channel may have 0 occupieds,
// e.g. 1-electron H / H2+ has noccb_full == 0 and gives exact 0.0 for both ec_dyson and ec_mr_os).
DysonV7Result ri_v7_corr_uks(const GtoDf& df_j, const double* co_a_full, int nocca_full, int ncore_a,
                             const double* cv_a, int nvirta, const double* eps_oa_act, const double* eps_va,
                             const double* co_b_full, int noccb_full, int ncore_b, const double* cv_b, int nvirtb,
                             const double* eps_ob_act, const double* eps_vb, const double* points, int npoints,
                             double omega_lo, double omega_hi, double sigma2, const double* omegas,
                             const double* weights, int nomega, int ozaki_slices = -1, int fxc_mode = kDysonIsoPgg,
                             double pgg_rho_cut = 1e-6, int mr_mode = kMrLegacy, const double* s_ao = nullptr,
                             int sosex_mode = kSosexNone, double mr_eta = 0.0);

// Strict O(N^3), O(N^2)-VRAM AO-LS-THC TenXC v7 post-SCF correlation (RKS & UKS) reusing thc_j built on fit_j:
//   - Never allocates the O(N^3) B^J_{P, ia} tensor.
//   - Computes 28-node contour-shifted sigma^2-MR,OS-MP2 = OS(omega_hi) - OS(omega_lo) in O(N_t N_mu^2 (N_o + N_v + N_mu)).
//   - Forms Pi_0(i*omega) via minimax imaginary-time cosine transform in O(N_tau N_mu^2 (N_o + N_v + N_mu)) (with exact
//     direct-frequency FP64 path for small nocc_tot <= 4) and evaluates the exact neutral-X Dyson trace.
DysonV7Result thc_v7_corr(const GtoDf& df_j, const GtoThc& thc_j, const double* co_full, int nocc_full, int ncore,
                          const double* cv, int nvirt, const double* eps_o_act, const double* eps_v,
                          const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                          const double* omegas, const double* weights, int nomega, int ozaki_slices = -1,
                          int fxc_mode = kDysonIsoPgg, double pgg_rho_cut = 1e-6, int mr_mode = kMrLegacy, double mr_eta = 0.0);

DysonV7Result thc_v7_corr_uks(const GtoDf& df_j, const GtoThc& thc_j, const double* co_a_full, int nocca_full,
                              int ncore_a, const double* cv_a, int nvirta, const double* eps_oa_act,
                              const double* eps_va, const double* co_b_full, int noccb_full, int ncore_b,
                              const double* cv_b, int nvirtb, const double* eps_ob_act, const double* eps_vb,
                              const double* points, int npoints, double omega_lo, double omega_hi, double sigma2,
                              const double* omegas, const double* weights, int nomega, int ozaki_slices = -1,
                              int fxc_mode = kDysonIsoPgg, double pgg_rho_cut = 1e-6, int mr_mode = kMrLegacy,
                              const double* s_ao = nullptr, int sosex_mode = kSosexNone, double mr_eta = 0.0);

}  // namespace ldft::gto
