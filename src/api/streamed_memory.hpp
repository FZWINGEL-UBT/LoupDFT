// Layer 5 (api): host-only sizing of the streamed SCF and analytic force calculation.
#pragma once

#include "loupdft.h"

namespace ldft {

class System;

// One rank, after System::prepare_basis and before any Device allocation.
ldft_streamed_plan streamed_memory_plan(const System& system);
ldft_streamed_plan streamed_memory_plan(const ldft_streamed_shape& shape, const int* atom_species,
                                        const int* projectors, const int* hubbard);

}  // namespace ldft
