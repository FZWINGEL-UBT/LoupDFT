// Layer 1 (numerics): Simpson quadrature on a radial mesh with weights rab = dr/di, in the form
// Quantum ESPRESSO uses (simpsn.f90), so radial integrals agree with the oracle to rounding.
// An even number of points drops the last one, as there.
#pragma once

namespace ldft {

inline double simpson(int mesh, const double* func, const double* rab) {
  double asum = 0.0;
  const double r12 = 1.0 / 3.0;
  if (mesh < 3) return 0.0;
  double f3 = func[0] * rab[0] * r12;
  for (int i = 1; i + 1 < mesh; i += 2) {
    const double f1 = f3;
    const double f2 = func[i] * rab[i] * r12;
    f3 = func[i + 1] * rab[i + 1] * r12;
    asum += f1 + 4.0 * f2 + f3;
  }
  return asum;
}

}  // namespace ldft
