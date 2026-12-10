// System::nmr: NMR shielding tensors of the last SCF state (derived/nmr.hpp).
#include <cmath>

#include "api/system.hpp"
#include "core/error.hpp"

namespace ldft {

void System::nmr(const NmrOptions& opt) {
  LDFT_REQUIRE(committed() && last_scf.iterations > 0, "run the SCF before asking for NMR shieldings");
  LDFT_REQUIRE(!kwindows && !gamma_real && davidson, "NMR: complex wavefunctions of all k-points on the device");
  LDFT_REQUIRE(params.nspin == 1 && !augmentation, "NMR: one spin and norm-conserving data sets");
  LDFT_REQUIRE(symmetry.nops() == 1, "NMR: a full k-mesh without symmetry (use_symmetry = 0)");
  for (std::size_t is = 0; is < species.size(); ++is)
    LDFT_REQUIRE(species[is].has_gipaw, "NMR: species " << is << " has no GIPAW reconstruction in its data set");
  const int nocc = static_cast<int>(std::lround(nelec / 2.0));
  LDFT_REQUIRE(std::fabs(nelec - 2.0 * nocc) < 1e-8 && nocc < nbands,
               "NMR: a closed-shell insulator with empty bands above (" << nelec << " electrons, " << nbands
                                                                        << " bands)");
  last_nmr = nmr_shielding(*dev, *ham, *wfft, *fft, scf_driver->veff(), *tables, species, *atoms, davidson->psi(),
                           nbands, last_scf.eigenvalues, nocc, opt);
}

}  // namespace ldft
