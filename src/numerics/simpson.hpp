// Layer 1 (numerics): Simpson quadrature on a radial mesh with weights rab = dr/di, in the form
// Quantum ESPRESSO 7.x and DFTK use (upflib/simpsn.f90), so radial integrals agree with those oracles
// to rounding. Weights are 1/3, 4/3, 2/3, ..., 4/3, 1/3 for an odd number of points; an even number
// ends with ..., 2/3, 15/12, 1, 5/12 instead of dropping the last point.
#pragma once

namespace ldft {

inline double simpson(int mesh, const double* func, const double* rab) {
  if (mesh < 4) {
    // too short for the end correction: trapezoid
    double s = 0.0;
    for (int i = 0; i + 1 < mesh; ++i) s += 0.5 * (func[i] * rab[i] + func[i + 1] * rab[i + 1]);
    return s;
  }
  double asum = 0.0;
  // interior points 2 .. mesh-1 (1-based): weight 4 for even, 2 for odd indices
  for (int i = 1; i < mesh - 1; ++i) asum += ((i + 1) % 2 == 0 ? 4.0 : 2.0) * func[i] * rab[i];
  if (mesh % 2 == 1) {
    asum += func[0] * rab[0] + func[mesh - 1] * rab[mesh - 1];
  } else {
    asum += func[0] * rab[0] - 0.25 * func[mesh - 3] * rab[mesh - 3] + func[mesh - 2] * rab[mesh - 2] +
            1.25 * func[mesh - 1] * rab[mesh - 1];
  }
  return asum / 3.0;
}

}  // namespace ldft
