// Layer 1 (numerics): Rys quadrature for Coulomb integrals over Gaussians.
//
// The Rys rule of order n for T >= 0 has nodes x_r in [0, 1] and weights w_r with
//   sum_r w_r x_r^k = F_k(T) = int_0^1 t^(2k) exp(-T t^2) dt,  k = 0 .. 2n - 1.
// Built here, from the papers' definition only: below T = 100 by the discretised Stieltjes procedure (the
// measure exp(-T t^2) dt on [0, 1] sampled by a 160-point Gauss-Legendre rule, the recurrence in x = t^2,
// the Jacobi matrix's eigenvalues and first eigenvector components; moments to 1e-13 for n <= 12), tabulated as
// Chebyshev series of degree 18 on intervals of width 4 (3.5e-14 relative); above T = 100 the asymptotic rule
// (generalised Laguerre, alpha = -1/2, scaled: x_r = l_r / T, w_r = W_r / (2 sqrt T)), exact to exp(-T).
#pragma once

#include <vector>

#include "core/types.hpp"

namespace ldft::gto {

constexpr int kRysMaxRoots = 12;     // total angular momentum to 22
constexpr int kRysIntervals = 25;    // [0, 100) in steps of 4
constexpr int kRysDegree = 18;
constexpr double kRysWidth = 4.0;
constexpr double kRysTMax = 100.0;

// Doubles per order n: Chebyshev block [interval][value 0..2n-1][coefficient 0..degree] and the 2n
// asymptotic constants (l_r, then W_r / 2).
LDFT_HD constexpr long rys_block(int n) { return 2L * n * (kRysIntervals * (kRysDegree + 1) + 1); }
LDFT_HD constexpr long rys_offset(int n) { return static_cast<long>(n) * (n - 1) * (kRysIntervals * (kRysDegree + 1) + 1); }
LDFT_HD constexpr long rys_table_size() { return rys_offset(kRysMaxRoots + 1); }

// Immutable host coefficients, orders 1 .. kRysMaxRoots, independent of basis and range.
const std::vector<double>& rys_table();

// Reference rule (the Stieltjes procedure or the asymptotic one, no table): x[n], w[n].
void rys_rule(int n, double T, double* x, double* w);

}  // namespace ldft::gto
