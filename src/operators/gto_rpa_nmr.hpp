// Layer 3 (operators): GPU analytic correlated GIAO-TenXC NMR response kernels (RI-dRPA and SCS-RI-MP2).
//
// References:
// - Non-canonical symmetric-gauge GIAO-MP2 magnetic response:
//   J. Gauss, J. Chem. Phys. 99, 3629 (1993).
// - RI/DF GIAO-MP2 response:
//   S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012).
// - Analytic RI-dRPA relaxed density and 3-index response (Sylvester / frequency integration):
//   A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014).
// - GIAO double-hybrid DFT nuclear magnetic shielding:
//   G. L. Stoychev, A. A. Auer & F. Neese, J. Chem. Theory Comput. 14, 4756 (2018).
#pragma once

#include "core/device.hpp"

namespace ldft::gto {

// Exact pure-real FP64 GPU RI-dRPA ground-state and first-order magnetic response (Burow et al., JCTC 10, 180 (2014)).
//
// All pointer arguments are host buffers in C-contiguous layout matching loupdft/tenxc_nmr.py:
//   b0_ia   : (naux, noc, nv)
//   b1_ia   : (3, naux, noc, nv)
//   eo_act  : (noc,)
//   ev      : (nv,)
//   f1_oo   : (3, noc, noc)
//   f1_vv   : (3, nv, nv)
//   omegas  : (nomega,), weights : (nomega,)
// Outputs (overwritten):
//   p0_oo   : (noc, noc)
//   p0_vv   : (nv, nv)
//   gam0    : (naux, noc, nv)
//   p1_oo   : (3, noc, noc)
//   p1_vv   : (3, nv, nv)
//   gam1    : (3, naux, noc, nv)
void drpa_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                       const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv,
                       const double* omegas, const double* weights, int nomega, double* p0_oo, double* p0_vv,
                       double* gam0, double* p1_oo, double* p1_vv, double* gam1);

// Exact memory-bounded tiled GPU SCS-RI-MP2 ground-state and first-order magnetic response
// (Gauss, JCP 99, 3629 (1993); Loibl & Schutz, JCP 137, 084107 (2012)).
//
// Uses the complex Hylleraas functional with opposite-spin weight c_os and same-spin weight c_ss:
//   t_tilde_{ij}^{ab} = (c_os + c_ss) t_{ij}^{ab} - c_ss t_{ij}^{ba}.
// All pointer arguments are host buffers in C-contiguous layout matching loupdft/tenxc_nmr.py.
// max_tile_mb: optional cap on tile-buffer arena usage in MiB (<= 0: automatic from free arena).
void mp2_nmr_response(Device& dev, int naux, int noc, int nv, const double* b0_ia, const double* b1_ia,
                      const double* eo_act, const double* ev, const double* f1_oo, const double* f1_vv, double c_os,
                      double c_ss, double* p0_oo, double* p0_vv, double* gam0, double* p1_oo, double* p1_vv,
                      double* gam1, int max_tile_mb = 0);

}  // namespace ldft::gto
