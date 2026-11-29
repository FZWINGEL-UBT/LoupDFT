import numpy as np
import pytest

from loupdft.system import System

import util


def test_fcc_mixing_retains_displaced_silicon_fixed_point():
    # Conventional diamond, with its FCC translations weakly broken.
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    frac = np.concatenate([fcc, fcc + .25])
    frac[1, 0] += .012
    results = []
    for repeats in (0, 1):
        with System(cell=np.eye(3) * 10.2, frac=frac, atom_species=[0] * 8, species=[util.upf("Si")],
                    ecut=12.0, xc="r2scan", symmetry=False, precision="mixed") as system:
            if repeats == 0:
                for invalid in (-1, 2**32):
                    with pytest.raises(ValueError, match="mix_fcc_repeats"):
                        system.set(mix_fcc_repeats=invalid)
            scf = system.scf(mix_fcc_repeats=repeats, mix_alpha=.9, mix_kerker_q0=.65,
                             scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=100)
            assert scf["converged"]
            history = system.array("energy_history", np.float64, (scf["iterations"],))
            results.append((scf["energy"], system.forces_and_stress(), history[:6]))
    (e0, f0, h0), (e1, f1, h1) = results
    # The split fit must produce a different SCF path on the distorted lattice.
    common = min(len(h0), len(h1))
    assert np.max(np.abs(h0[:common] - h1[:common])) > 1e-6  # Ha per cell
    assert abs(e0 - e1) < 1e-9  # Ha per cell
    np.testing.assert_allclose(f0["forces"], f1["forces"], rtol=0, atol=2e-8)  # Ha/Bohr
    np.testing.assert_allclose(f0["stress"], f1["stress"], rtol=0, atol=1e-10)  # Ha/Bohr^3
