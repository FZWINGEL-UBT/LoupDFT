// Layer 3: spin-paired valence exchange per periodic input cell (Hartree).
#pragma once
#include <array>

#include "operators/wave_fft.hpp"

namespace ldft {

struct ExxResult {
  double e_x, e_x_lr, e_x_sr;
  double chi, chi_lr, chi_sr;  // zero-mode weights in the Born-von Karman cell
  double gap;
  int nocc, nk, fft_batch;
};

// Full, uniform mesh. full is the unreduced plane-wave basis (also at real
// Gamma); wf uses the solver's sphere/storage and the smallest available grid
// holding all orbital products. psi[nk][nbands][npw_pad] is orthonormal with
// the occupied bands first; Gamma-half coefficients include their sqrt(2).
ExxResult exchange_energy(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                          int nocc, const std::array<int, 3>& mesh, double omega, double gap, bool real_fft);

// Add signed (K_LR + sr_fraction K_SR) psi to the matching full plane-wave
// columns of hpsi, including virtual bands. Return both unscaled exchange
// energies from those same products. hpsi must not alias psi.
ExxResult add_exchange(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                       int nocc, const std::array<int, 3>& mesh, double omega, double sr_fraction,
                       bool real_fft, c64* hpsi, int n_action = -1, bool lr_only = false);

// Frozen LR exchange, nonzero Fourier modes only. Increment hv by the signed
// action on arbitrary v (both [nk][width][npw_pad]), using the first nocc
// columns of psi[nk][nbands][npw_pad]. The solver adds -chi_lr P_occ v once;
// trials need not be orthogonal to the occupied subspace.
void add_exchange_trials(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                         int nocc, const c64* v, int width, double omega, bool real_fft, c64* hv);

// Generalized single-spin-channel exchange supporting fractional occupations occ_k[nk * nbands] in [0, 1]
// and spin degeneracy spin_weight (2.0 for nspin=1, 1.0 per spin channel for nspin=2).
// psi and optional hpsi (null for energy only) are [nk][nbands][npw_pad] for ONE spin channel.
ExxResult add_exchange_occ(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                           const double* occ_k, const std::array<int, 3>& mesh, double omega,
                           double sr_fraction, double spin_weight, bool real_fft, c64* hpsi,
                           int n_action = -1, bool lr_only = false);

void add_exchange_trials_occ(Device& dev, WaveFft& wf, const PwBasis& full, const c64* psi, int nbands,
                             const double* occ_k, const c64* v, int width, double omega, bool real_fft, c64* hv);

// Also used for occupied-virtual transitions. Use the *full* sphere when
// computing Miller bounds; the wavefunction basis may store only one sign.
struct ExchangeBounds {
  int lo[3], hi[3];
};
ExchangeBounds exchange_support(const GSphere& sphere);

// Zero-mode Broqvist-Alkauskas-Pasquarello chi_lr(omega) on the Born-von Karman supercell
// (PRB 80, 085114 (2009), Eqs. 11-25).
double exchange_zero_mode_lr(const Lattice& cell, const std::array<int, 3>& mesh, double omega);

// Exact anisotropic O(1/V_super) LR-EXX q -> 0 quadrupole finite-size tensor on the
// Born-von Karman supercell (Carrier, Rohra & Gorling, PRB 75, 205126 (2007);
// Spencer & Alavi, PRB 77, 193110 (2008); Sundararaman & Arias, PRB 87, 165122 (2013)):
//   chi_quad[a][b](omega) = (4 / (3 * sqrt(pi))) * omega^3 * delta_ab
//                         - (4pi / V_super) * sum_{Q != 0} (Q_a Q_b / Q^2) * exp(-Q^2 / (4 * omega^2)),
// evaluated via exact absolutely-convergent Ewald splitting (valid for any cell shape and omega > 0).
std::array<std::array<double, 3>, 3> exchange_quadrupole_zero_mode(
    const Lattice& cell, const std::array<int, 3>& mesh, double omega);

// Periodic parts, multiplied by sqrt(cell volume). out[count][wf.nfft()]:
// double for packed real Gamma, c64 otherwise. count may exceed wf.batch().
template <class T>
void exchange_orbitals(Device& dev, WaveFft& wf, const c64* psi, int nbands, int k, int first, int count, T* out);

// Unnormalised FFTs of conj(left[0]) * right[0:count], count <= wf.batch().
// Complex orbitals: one product per box. Real Gamma: two real products per
// complex box (gamma_gather), or one real half-spectrum for count=1 if half.
template <class T>
void exchange_products(Device& dev, WaveFft& wf, const T* left, const T* right, int count, bool half);

}  // namespace ldft
