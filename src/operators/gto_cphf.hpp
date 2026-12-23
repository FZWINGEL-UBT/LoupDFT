// Layer 3: restricted molecular magnetic-field response on the root device.
#pragma once

#include <functional>

#include "core/device.hpp"

struct ldft_gto_loop;

namespace ldft::gto {

enum class CphfProduct { Tf32, Single, Double };

// Device arrays, column-major: coeff = [Co Cv] (n x n), energy[n], rhs and u
// each three consecutive (n-occ) x occ blocks. exchange(X, K, precision) takes
// three n x occ factors and returns three n x n K[X Co^T - Co X^T] on the
// same stream. Call from outside any rank group: exchange may dispatch one.
// Replace the predictor residual in FP32 or FP64. After FP64 replacement
// a TF32 predictor also permits small late correction products in TF32.
// With host loop collocation, add the field source to the device rhs in place.
// left is then required: host row-major [3,n,occ] = -Co S1_oo.
// Returns total CG iterations; *relative (host) is the worst relative residual.
int cphf_solve(Device& dev, int n, int occ, const double* coeff, const double* energy, double* rhs,
               double hybrid, double tol, int max_cycle, CphfProduct predictor, CphfProduct replacement,
               const std::function<void(const double*, double*, CphfProduct)>& exchange, double* u, double* relative,
               const ldft_gto_loop* loops = nullptr, const double* left = nullptr);

}  // namespace ldft::gto
