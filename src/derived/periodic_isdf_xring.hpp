// Layer 5 (derived): Periodic Bloch-ISDF + 3D k-Space FFT Convolution Engine for long-range
// exchange-ring correlation (AC-SOSEX / AXK):
//   - O(N_k N_omega N^3) space-time minimax screening Q(q, i*omega_m) + exact q -> 0 head/wings,
//   - O(N_k^2 N_omega N^4) AC-SOSEX / AXK Piece 2 (HO) and Piece 1 (EX2) via 3D k-space FFT
//     convolution with real-Gamma pure real (float/double) fast path (zero k-FFT),
//   - Exact (q = 0, p = 0) 13-direction Lebedev optical head+wings + p = 0 bare dipole head
//     preserving exact 1-electron self-correlation cancellation E_c^{dRPA} + E_c^{AC-SOSEX} == 0,
//   - Collinear spin polarization (nspin = 1, 2), metallic Fermi-Dirac fractional occupations,
//     runtime-verified crystal IBZ q-folding, and multi-GPU response_gpus sharding.
//
// References:
//   - Hu, Lin & Yang, J. Chem. Theory Comput. 13, 5420 (2017) (ISDF separable normal equations)
//   - Hummel, Tsatsoulis & Gruneis, J. Chem. Phys. 146, 124105 (2017) (low-rank / THC-like exchange)
//   - Kaltak & Kresse, Phys. Rev. B 101, 205145 (2020) (space-time minimax (tau, i*omega) grids)
//   - Yeh & Morales, J. Chem. Theory Comput. 19, 6197 (2023) (Bloch-ISDF + k-mesh FFT convolution)
//   - Jansen, Liu & Angyan, J. Chem. Phys. 133, 174106 (2010) (AC-SOSEX)
//   - Bates & Furche, J. Chem. Phys. 139, 171103 (2013) (AXK)
#pragma once

#include <array>

#include "core/types.hpp"
#include "derived/periodic_xring_gspace.hpp"

namespace ldft {
class System;

// Combined Periodic Bloch-ISDF exchange-ring + fused LR-dRPA output.
// Allows periodic_tenxc_v4.cu to skip the separate periodic_rpa_gspace call when ISDF engages,
// reusing the exact same space-time minimax polarizability Q(q, i*omega_m) and q -> 0 head/wings.
struct PeriodicIsdfXringResult {
  PeriodicXringResult xring{};
  double drpa_body = 0.0;        // body-only LR-dRPA (Ha/cell)
  double drpa_head_wings = 0.0;  // q -> 0 13-direction Lebedev head & wings (Ha/cell)
  double drpa_total = 0.0;       // drpa_body + drpa_head_wings (Ha/cell)
  double eps_inf[3] = {1.0, 1.0, 1.0};
  double omega_p_sq[3] = {0.0, 0.0, 0.0};
  bool has_drpa = false;
};

// Auto-dispatch decision for the Periodic Bloch-ISDF + 3D k-FFT exchange-ring engine.
// Respects LOUPDFT_TENXC_PERIODIC_ISDF = "auto" (default), "0"/"off", "1"/"on".
// When occ == nullptr, estimates active occupied/virtual counts from s.last_scf.occupations / s.nelec.
bool periodic_isdf_should_engage(const System& s, const PeriodicXringOptions& opt,
                                 const double* occ = nullptr,
                                 const std::array<int, 3>* mesh = nullptr);

// Periodic Bloch-ISDF + 3D k-FFT exchange-ring + fused LR-dRPA correlation engine.
PeriodicIsdfXringResult periodic_isdf_xring_and_drpa(System& s, const c64* psi, const double* energies,
                                                     const double* occ, const double* dos_weight,
                                                     const std::array<int, 3>& mesh,
                                                     const PeriodicXringOptions& opt);

// Periodic Bloch-ISDF + 3D k-FFT exchange-ring correlation engine matching periodic_xring_gspace.
// psi: device [nspin][nk][nbands][npw_pad] in solver storage (gamma_half if s.gamma_real).
// energies: host [nspin * nk * nbands] in Ha.
// occ: host [nspin * nk * nbands], electrons per band (0..2 for nspin=1, 0..1 for nspin=2).
// dos_weight: optional host [nspin * nk * nbands], -df/de (including g_s = 2/nspin) for metals.
// mesh: full uniform k-mesh dimensions.
PeriodicXringResult periodic_isdf_xring_gspace(System& s, const c64* psi, const double* energies,
                                               const double* occ, const double* dos_weight,
                                               const std::array<int, 3>& mesh,
                                               const PeriodicXringOptions& opt);

// Convenience overload using s.last_scf converged orbitals/eigenvalues/occupations.
PeriodicXringResult periodic_isdf_xring_gspace(System& s, const PeriodicXringOptions& opt);

}  // namespace ldft
