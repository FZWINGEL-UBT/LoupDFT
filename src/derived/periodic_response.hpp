// Layer 5: finite-band, spin-paired TenXC correlation in Hartree per periodic cell.
#pragma once

#include <array>

#include "operators/wave_fft.hpp"

namespace ldft {

struct PeriodicResponseResult {
  double drpa, os_lr, os_full;  // unscaled; the phase 2 complement is (os_full - os_lr) / 2
  int ntrans, nq, ngmax;        // one transfer's forward dimension, full q count, largest product support
};

// Check the finite active space and available arena before starting GKS. Use the actual wavefunction basis.
void require_response_size(Device& dev, const PwBasis& basis, int nbands, int nocc, int ncore);

// psi: device [nk][nbands][npw_pad] in wave.basis(); energies: host [nk][nbands] in Ha,
// canonical GKS orbitals before the target Fock rotation. The full basis has both signs at Gamma.
// mesh: full uniform equal-weight mesh in any order, with a common (possibly non-TR) twist.
PeriodicResponseResult periodic_response(Device& dev, WaveFft& wave, const PwBasis& full, const c64* psi,
                                         const double* energies, int nbands, int nocc, int ncore, double omega,
                                         const std::array<int, 3>& mesh);

}  // namespace ldft
