// Layer 1 (numerics): the randomised sketch of the orthonormalisation ladder's MRCQR tier (blueprint, Track 4):
// a subsampled randomised trigonometric transform.
//
// y[b] = S x[b] for m x n column-major complex matrices x[b] (leading dimension m, m * n elements apart), with
// S = c^(-1/2) P F D: D random signs on the m rows, F the (unnormalised) discrete Fourier transform along the
// rows, P a choice of c of the m rows. E[S^H S] = 1, so the sketch keeps the matrices' column geometry
// (Gram matrix) to a relative accuracy of O(sqrt(n / c)) and a QR factor of the small sketch preconditions
// the tall matrix. Signs and rows come from a fixed seed: the same input gives the same bits.
//
// real_rows: the matrices' inner product is the real part of the complex one (real wavefunctions on the half
// sphere): y[b] is then a real 2c x n matrix, the real and imaginary parts of the c complex rows interleaved
// (F maps R^2m isometrically onto C^m read as R^2m). Otherwise y[b] is a complex c x n matrix.
// y holds batch * n * c complex (or 2c real) elements. The transform runs in double precision in chunks of
// 64 columns.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

template <class R>
void srtt_sketch(Device& dev, const Cplx<R>* x, int m, int n, int batch, int c, bool real_rows, void* y);

}  // namespace ldft
