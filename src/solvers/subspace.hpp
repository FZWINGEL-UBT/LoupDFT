// Layer 4 (solvers): block operations on wavefunction sets, batched over the (k, spin) channels,
// in single or double precision (R = float or double).
//
// A set is x[nks][nband][npw]: per channel a column-major npw x nband matrix. The small Gram matrices are
// always factorised in double precision; for single-precision sets they are promoted first.
// real: the columns are real functions on the half sphere (PwBasis, gamma_half): products are real GEMMs
// (wave_gemm) and the small matrices are real-valued.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"

namespace ldft {
class DistributedRitz;

// Orthonormalise the columns of every channel in place, by the tier of the ladder the set's condition
// estimate calls for. Returns the tier used: 0 Cholesky QR twice (condition estimate up to 1e6, single
// precision 1e2), 1 MRCQR (a randomised sketch's QR factor as preconditioner, then Cholesky QR; checked to
// 1e-12, single precision 1e-5), 2 shifted Cholesky QR three times (nearly dependent vectors). Fails if the
// shifted pass breaks down as well.
template <class R>
int orthonormalize(Device& dev, Cplx<R>* x, int nks, int nband, int npw, bool real = false);

// With an overlap operator S: make the columns S-orthonormal, x^H S x = 1, given sx = S x (transformed
// alike). Cholesky QR twice; fails if the Gram matrix x^H S x is not positive definite.
template <class R>
void orthonormalize_s(Device& dev, Cplx<R>* x, Cplx<R>* sx, int nks, int nband, int npw, bool real = false);

// Largest deviation |(x^H S x - 1)_ij| over all channels (a check; synchronises). Null sx means S = I.
template <class R>
double orthonormality_error(Device& dev, const Cplx<R>* x, int nks, int nband, int npw, bool real = false,
                            const Cplx<R>* sx = nullptr);

// Lowest keep Ritz pairs per channel. Only the first keep columns of a
// and first keep entries of w (stride n) are outputs. Null w: vectors only.
// Disjoint k-point slices solve locally. Ranks sharing the same bands can
// solve one copy per spin and exchange just the retained coefficients.
template <class R>
void ritz_pairs(Device& dev, DistributedRitz& distributed, Cplx<R>* a, int n, double* w, int batch,
                bool real, int keep, bool fp32 = false, int method = 0);

// A double-precision view of a small complex array: the array itself for R = double, a converted copy in
// the arena's scratch for R = float (valid until the enclosing ArenaScope ends).
template <class R>
c64* promoted(Device& dev, Cplx<R>* a, i64 n);
// Write a double-precision array back into precision R (no-op when dst aliases src).
template <class R>
void demote(Device& dev, const c64* src, Cplx<R>* dst, i64 n);

}  // namespace ldft
