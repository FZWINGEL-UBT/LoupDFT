"""Gate G5, part 2: converged SCF free energies against Quantum ESPRESSO 7.5 (pw.x).

Both codes run the same cell, pseudopotential files, cutoff, FFT grid, k-points and band count, without
symmetry. Bound of the gate: 1e-7 Ha per atom. For oracle runs the engine uses the functional variants
that carry QE's constants (the 1992 Perdew-Wang amplitudes: "pbe_qe", "lda_pw_qe").
QE prints energies to 1e-8 Ry, so differences near 5e-9 Ha are its print resolution.
"""

import numpy as np
import pytest

from loupdft import qe

import util
from qe_compare import both, report

pytestmark = [pytest.mark.qe, pytest.mark.skipif(not qe.available(), reason="pw.x not found")]

GATE = 1e-7  # Ha per atom


def li2o():
    return dict(cell=util.fcc_primitive(8.7), species=[util.upf("O"), util.upf("Li")], atom_species=[0, 1, 1],
                frac=np.array([[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]))


def sif2():
    return dict(cell=util.fcc_primitive(9.0), species=[util.upf("Si"), util.upf("F")], atom_species=[0, 1, 1],
                frac=np.array([[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]))


CASES = {
    # name: (structure, engine xc, QE xc, bands, cutoff / Ha, k-mesh)
    "si_pbe": (lambda: util.silicon(), "pbe_qe", "pbe", 8, 10.0, (2, 2, 2)),
    "si_lda_pz": (lambda: util.silicon(), "lda_pz", "lda_pz", 8, 10.0, (2, 2, 2)),
    "si_lda_pw": (lambda: util.silicon(), "lda_pw_qe", "lda_pw", 8, 10.0, (2, 2, 2)),
    "si_displaced_pbe": (lambda: util.silicon(displace=0.03), "pbe_qe", "pbe", 8, 10.0, (2, 2, 2)),
    "lif_pbe_nlcc": (lambda: util.lif(), "pbe_qe", "pbe", 10, 20.0, (2, 2, 2)),
    "lif_lda_nlcc": (lambda: util.lif(displace=0.02), "lda_pz", "lda_pz", 10, 20.0, (2, 2, 2)),
    "li2o_lda": (li2o, "lda_pz", "lda_pz", 10, 20.0, (2, 2, 2)),
    "sif2_lda_nlcc": (sif2, "lda_pz", "lda_pz", 14, 20.0, (2, 2, 2)),
    "triclinic_sio_pbe": (lambda: util.triclinic_sio(), "pbe_qe", "pbe", 14, 12.0, (2, 2, 1)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_scf_free_energy_matches_quantum_espresso(name):
    make, xc, qe_xc, nb, ecut, mesh = CASES[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    mine, ref = both(st, ecut, k, w, xc, nb, qe_xc=qe_xc)
    print(report(mine, ref))
    assert mine["converged"] and ref["converged"]
    assert tuple(mine["fft"]) == tuple(ref["fft"])
    nat = mine["natoms"]
    assert abs(mine["energy"] - ref["energy"]) < GATE * nat, report(mine, ref)
    assert abs(mine["e_ewald"] - ref["e_ewald"]) < GATE * nat
    # The other terms are not stationary one by one: the two codes split the same total differently at
    # the 1e-6 level (QE evaluates them on its last input density). They are checked loosely.
    for key in ("e_one", "e_hartree", "e_xc"):
        assert abs(mine[key] - ref[key]) < 1e-5 * nat, (key, report(mine, ref))
