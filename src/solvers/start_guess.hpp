// Layer 4 (solvers): starting wavefunctions of a cold SCF, built once the first potential is set.
//
// The default start is damped random numbers. The alternatives (fifth external review, 28 Nov 2026):
//   Kinetic  each band starts in one of the lowest plane waves of its k-point (cosine and sine partners
//            for real wavefunctions) plus a small dense perturbation: the states of a simple metal
//            (Li54: 20 or 21 SCF steps to 14).
//   Atomic   atom-centred functions at the atoms' positions: the pseudopotential file's atomic orbitals
//            (s and p Gaussians for a species without them), the remaining bands in plane waves as above.
//            With more functions than bands the first Hamiltonian chooses: the lowest Ritz vectors of the
//            trial space are the start.
//   Mixed    the atomic functions and as many plane waves again as there are bands (at most two trial
//            functions per band), and the Ritz step chooses.
// Which is best depends on the material (the kinetic start slowed ferromagnetic Fe), so it is the
// caller's choice.
#pragma once
#include "core/device.hpp"
#include "core/types.hpp"
#include "crystal/atom_list.hpp"
#include "operators/hamiltonian.hpp"
#include "operators/species_tables.hpp"

namespace ldft {

enum class StartGuess { Random = 0, Kinetic = 1, Atomic = 2, Mixed = 3 };

// Writes x[nks][nb][npw_pad] in single precision; the Hamiltonian's potential must be set (the Ritz step
// applies it once to the trial functions). Returns the start it built, which is a simpler one when the
// request cannot be served: Kinetic when the trial space would exceed two functions per band or the
// arena, Random (x untouched) with an overlap operator or a basis too small for the plane-wave trials.
StartGuess start_guess(Device& dev, Hamiltonian& ham, const AtomList& atoms, const SpeciesTables& tables, int nb,
                       unsigned seed, StartGuess mode, c32* x);

}  // namespace ldft
