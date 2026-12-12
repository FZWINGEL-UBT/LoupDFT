// Layer 3 (operators): periodic rVV10 nonlocal van der Waals correlation energy
// (Sabatini, Gorni & de Gironcoli, Phys. Rev. B 87, 041108(R), 2013;
//  Vydrov & Van Voorhis, J. Chem. Phys. 133, 244103, 2010).
//
// Evaluates the exact rVV10 nonlocal correlation energy per unit cell in O(N log N)
// on the density FFT grid using cubic spline interpolation in q0 = omega0 / kappa
// and the exact analytical 3D Fourier transform of the rVV10 kernel.
#pragma once

#include "core/device.hpp"
#include "operators/rho_grid.hpp"

namespace ldft {

// rho: device [nspin][grid.nfft()] valence density (bohr^-3).
// rho_core: optional device [grid.nfft()] NLCC core density (null for valence-only, matching QE/VASP rVV10).
// b, c: rVV10 parameters (e.g. b=6.3, c=0.0093 for rVV10; b=11.95 for r2SCAN+rVV10; b=15.7 for SCAN+rVV10).
// Returns E_c^{nl} in Hartree per input unit cell.
double periodic_rvv10_energy(Device& dev, RhoGrid& grid, const double* rho, int nspin,
                             double b, double c = 0.0093, const double* rho_core = nullptr);

}  // namespace ldft
