// Layer 5 (api): Exact analytic nuclear forces and Cauchy stress tensor for Periodic Plane-Wave
// TenXC v7 on closed-shell insulating periodic cells via reverse-mode adjoint differentiation
// and Kohn-Sham Sternheimer DFPT Z-vector relaxation.
//
// References:
//   - Baroni, de Gironcoli, Dal Corso & Giannozzi, Rev. Mod. Phys. 73, 515 (2001) (DFPT / Sternheimer)
//   - Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RPA analytic gradients)
//   - Broqvist, Alkauskas & Pasquarello, Phys. Rev. B 80, 085114 (2009) (EXX zero-mode strain)
//   - Carrier, Rohra & Gorling, PRB 75, 205126 (2007); Sundararaman & Arias, PRB 87, 165122 (2013)
//   - Gajdos et al., PRB 73, 045112 (2006); Harl & Kresse, PRB 81, 115126 (2010) (q->0 optical response)
#pragma once

#include <vector>

#include "api/periodic_tenxc_v7.hpp"
#include "core/mat3.hpp"

namespace ldft {
class System;

struct TenXcV7GradResult {
  TenXcV7Result energy{};
  std::vector<Vec3> forces;  // [natoms], Ha/Bohr, F = -dE_tot / dR
  Mat3 stress{};             // [3][3], Ha/Bohr^3, sigma = -(1/Omega) dE_tot / d eps (fixed basis_cell)
  int sternheimer_iters = 0;
  double sternheimer_res = 0.0;
  int dfpt_iters = 0;
  double dfpt_res = 0.0;
};

// Compute exact analytic nuclear forces and/or Cauchy stress tensor for Periodic TenXC v7
// on a converged closed-shell insulating periodic System (norm-conserving, reciprocal projectors,
// nspin == 1, integer occupations, smearing == none, symmetry == false, pure FP64).
// Scope (PLAN.md §5.5): closed-shell dense insulating cells (sex_mode == 0, mr_mode == 0,
// lr_mode in {0 (drpa), 2 (pgg_ueg), 3 (iso_pgg)}, rse_mode in {1 (resum), 2 (pt2)},
// with optional q->0 head/wings and LR-EXX quadrupole, any norm-conserving parent XC including
// LDA/PBE/r2SCAN and NLCC).
TenXcV7GradResult periodic_tenxc_v7_derivatives(System& s, const TenXcV7Options& opt,
                                                bool want_forces = true, bool want_stress = true,
                                                double cg_tol = 1.0e-11, int max_cg_iter = 200);

}  // namespace ldft
