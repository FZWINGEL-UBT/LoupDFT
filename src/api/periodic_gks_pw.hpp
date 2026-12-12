// Layer 5: full plane-wave orbital refinement for periodic TenXC.
#pragma once
#include "api/periodic_gks.hpp"

namespace ldft {

// Same parent and caller-owned output as periodic_gks. The parent's orbitals are only a start:
// both occupied and retained empty subspaces must converge in the full plane-wave basis.
GksResult periodic_gks_pw(System& s, c64* psi, const std::array<int, 3>& mesh, int nocc, int max_iter,
                          double etol, double gtol);

}  // namespace ldft
