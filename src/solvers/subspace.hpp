// Layer 4 (solvers): block operations on wavefunction sets, batched over the (k, spin) channels.
//
// A set is x[nks][nband][npw]: per channel a column-major npw x nband matrix.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {

// Orthonormalise the columns of every channel in place (Cholesky QR, twice). If a Gram matrix is not
// numerically positive definite, a shifted pass is done first. Returns the tier used:
// 0 plain CholeskyQR2, 1 shifted CholeskyQR3. Fails if the shifted pass breaks down as well.
int orthonormalize(Device& dev, c64* x, int nks, int nband, int npw);

// w <- w - x (x^H w) for orthonormal x[nks][nbx][npw] and w[nks][nbw][npw].
void project_out(Device& dev, const c64* x, int nbx, c64* w, int nbw, int nks, int npw);

// Largest deviation |(x^H x - 1)_ij| over all channels (a check; synchronises).
double orthonormality_error(Device& dev, const c64* x, int nks, int nband, int npw);

}  // namespace ldft
