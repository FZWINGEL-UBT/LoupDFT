// Layer 3 (operators): the x transforms of the pruned Gamma path in registers, fused with the local product.
//
// The pruned transform of real wavefunctions (Fft3d::slab) runs the y-z transforms on the occupied x slabs
// and then a transform along x over the whole grid, the local potential is applied in a second pass over
// the grid, and a third pass transforms back along x. Here one thread owns a line along x: it loads the
// coefficients of the occupied slabs, transforms them to real space on local variables, multiplies by the
// field and transforms back, so the grid is read and written once and only on its occupied slabs (third
// external review, 28 Nov 2026). The kernels are generated per line length by tools/fftgen/gen_fused_x.py.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

// Whether a generated kernel exists for lines of length nx.
bool fused_x_supported(int nx);

// nbox grids laid out [x][box][ny nz] whose y-z transforms are done, so that along x they hold the
// coefficients on the slabs |m_x| <= mx (the other slabs are neither read nor written). In place: inverse
// transform along x, product with the prepared field (a, t)[x][ny nz] at every grid point, forward transform
// (unnormalised: the field carries the 1 / N of the pair).
//   paired: the sample is psi + i T psi  ->  (a psi + t T psi) + i t psi   (meta-GGA, t = v_tau / 2)
//   otherwise: the sample is psi_a + i psi_b  ->  a (psi_a + i psi_b)
template <class R>
void fused_x_local(const Device& dev, int nx, Cplx<R>* box, int nbox, i64 yz, int mx, const Cplx<R>* field,
                   bool paired);

}  // namespace ldft
