// Layer 3: restricted molecular magnetic-field response on the root device.
#pragma once

#include <functional>

#include "core/device.hpp"

namespace ldft::gto {

enum class CphfProduct { Initial, Single, Double };

// Device arrays, column-major: coeff = [Co Cv] (n x n), energy[n], rhs and u
// each three consecutive (n-occ) x occ blocks. exchange(X, K, precision) takes
// three n x occ factors and returns three n x n K[X Co^T - Co X^T] on the
// same stream. Call from outside any rank group: exchange may dispatch one.
// Returns total CG iterations; *relative (host) is the worst relative residual.
int cphf_solve(Device& dev, int n, int occ, const double* coeff, const double* energy, const double* rhs,
               double hybrid, double tol, int max_cycle, bool all_single,
               const std::function<void(const double*, double*, CphfProduct)>& exchange, double* u, double* relative);

}  // namespace ldft::gto
