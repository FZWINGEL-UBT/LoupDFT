// Layer 5 (derived): G-space long-range direct RPA correlation energy with exact q -> 0
// optical head & wings (Adler-Wiser / Harl & Kresse, PRB 77, 045136 (2008);
// PRB 81, 115126 (2010); Gajdos et al., PRB 73, 045112 (2006)), collinear spin polarization
// (nspin = 1, 2), fractional occupations / metallic intraband Drude response,
// exact real-Gamma half-sphere real-GEMM reduction, Ozaki-I FP64 tensor-core acceleration
// (Ozaki et al., BIT Numer. Math. 52, 131 (2012)), arena-bounded Parseval tiling, and
// eigenvalue + subspace-density guarded crystal IBZ q-folding.
//
// Evaluates chi_0^LR(q, i*omega)_{G,G'} on the tiny LR cutoff sphere |G + q| <= pcut_sigma * omega
// (typically 150-600 G-vectors independent of nbands and nk), eliminating the O((nk * no * nv)^3)
// transition-Gram bottleneck while restoring 100% of the macroscopic q -> 0 polarizability.
#pragma once

#include <array>
#include <vector>

#include "core/types.hpp"

namespace ldft {
class System;

struct PeriodicRpaOptions {
  double omega = 0.42;           // range-separation parameter (Bohr^-1)
  int ncore = 0;                 // lowest frozen bands per (spin, k)
  int nomega = 28;               // Gauss-Legendre imaginary-frequency quadrature points
  double pcut_sigma = 9.0;       // LR G-sphere cutoff in units of omega (e^{-pcut_sigma^2 / 4})
  bool include_head_wings = true;  // exact q -> 0 optical head + wings + metallic Drude term
  bool include_exx_velocity = true;  // include i[K_LR, r] commutator in GKS q -> 0 velocity operator
  double exx_velocity_scale = 1.0;   // LR exact-exchange fraction a_lr_scf scaling i[K_LR, r]
  bool vtau_on_wave_grid = true;   // true if vtau lives on wave grid (grid_w when dual); false if on fine grid
  bool static_only = false;        // fast probe: evaluate ONLY q=0 static eps_inf & metallic omega_p_sq
  bool use_ibz = true;             // eigenvalue + G-space subspace-density guarded crystal IBZ q-folding
  const std::vector<c64>* precomputed_vel = nullptr;  // optional precomputed velocity matrices (reuse across converged DDH probe)
  std::vector<c64>* save_vel = nullptr;               // optional output sink to capture computed velocity matrices
};

struct PeriodicRpaResult {
  double drpa_body = 0.0;        // body-only LR-dRPA (Ha/cell; matches legacy periodic_response drpa)
  double drpa_head_wings = 0.0;  // q -> 0 optical head + wings + metallic Drude contribution (Ha/cell)
  double drpa_total = 0.0;       // drpa_body + drpa_head_wings (Ha/cell)
  double eps_inf[3] = {1.0, 1.0, 1.0};  // static macroscopic RPA dielectric diagonal (insulators)
  double omega_p_sq[3] = {0.0, 0.0, 0.0};  // intraband Drude plasma frequency squared (Ha^2, metals)
  double qmetric[3][3] = {};     // gauge-invariant Marzari-Vanderbilt quantum metric tensor Omega_ab (Bohr^2/cell)
  int nq = 0;
  int ng_lr_max = 0;
  int nomega = 0;
  bool used_ibz = false;         // true if crystal point-group IBZ q-folding reduced nq beyond TR (q <-> -q)
};

// psi: device [nspin][nk][nbands][npw_pad] in solver storage (gamma_half if s.gamma_real).
// energies: host [nspin * nk * nbands] in Ha.
// occ: host [nspin * nk * nbands], electrons per band (0..2 for nspin=1, 0..1 for nspin=2).
// dos_weight: optional host [nspin * nk * nbands], -df/de (already including g_s = 2/nspin) for metals.
// vtau: optional device [nspin][wf.nfft()] meta-GGA v_tau potential on wave grid (for exact mGGA velocity).
// mesh: full uniform k-mesh dimensions.
PeriodicRpaResult periodic_rpa_gspace(System& s, const c64* psi, const double* energies,
                                      const double* occ, const double* dos_weight,
                                      const double* vtau, const std::array<int, 3>& mesh,
                                      const PeriodicRpaOptions& opt);

}  // namespace ldft
