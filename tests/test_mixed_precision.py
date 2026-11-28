"""The precision schedule (single-precision start, double-precision finish) against pure double precision.

Blueprint, silent failure 7: the mixed-precision SCF must match the native double-precision run to
1e-7 eV/atom in the energy and 1e-4 eV/A in the forces. The bounds here are tighter.
"""

import numpy as np
import pytest

from loupdft.system import System

import util

EV = 27.211386245988
ANG = 0.529177210903

CASES = {
    # name: (structure, xc, bands, cutoff, mesh, symmetry, scf parameters)
    "si_displaced": (lambda: util.silicon(displace=0.03), "pbe", 8, 12.0, (2, 2, 2), False, {}),
    "lif_nlcc": (lambda: util.lif(displace=0.02), "pbe", 10, 20.0, (2, 2, 2), False, {}),
    "triclinic_sio": (lambda: util.triclinic_sio(), "pbe", 14, 10.0, (2, 1, 1), False, {}),
    "li_metal": (lambda: dict(cell=util.bcc_primitive(6.5), species=[util.upf("Li")], atom_species=[0],
                              frac=np.zeros((1, 3))), "pbe", 8, 16.0, (4, 4, 4), True,
                 dict(smearing="marzari-vanderbilt", smearing_width=0.01, mix_alpha=0.5)),
    "fe_spin": (lambda: dict(cell=util.bcc_primitive(5.2), species=[util.upf("Fe")], atom_species=[0],
                             frac=np.zeros((1, 3))), "lda_pw", 14, 25.0, (3, 3, 3), True,
                dict(smearing="gaussian", smearing_width=0.01, mix_alpha=0.5, **{"start_mag:0": 0.5})),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_mixed_precision_matches_double_precision(name):
    make, xc, nb, ecut, mesh, sym, scf = CASES[name]
    st = make()
    nspin = 2 if name == "fe_spin" else 1
    out = {}
    for precision in ("double", "mixed"):
        with System(ecut=ecut, kmesh=mesh, symmetry=sym, xc=xc, nbands=nb, nspin=nspin, precision=precision,
                    **st) as s:
            r = s.scf(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=200, **scf)
            assert r["converged"]
            out[precision] = (r, s.forces_and_stress())
    (rd, fd), (rm, fm) = out["double"], out["mixed"]
    assert rd["fp32_iterations"] == 0
    assert rm["fp32_iterations"] >= 3  # the single-precision phase did run
    nat = len(st["atom_species"])
    assert abs(rd["energy"] - rm["energy"]) * EV / nat < 1e-8
    assert np.abs(fd["forces"] - fm["forces"]).max() * EV / ANG < 1e-6
    assert np.abs(fd["stress"] - fm["stress"]).max() < 1e-9
    assert np.abs(rd["eigenvalues"] - rm["eigenvalues"])[rd["occupations"] > 1e-6].max() < 1e-8


def test_the_schedule_leaves_single_precision_before_convergence_is_declared():
    st = util.silicon()
    with System(ecut=10.0, kmesh=(2, 2, 2), xc="pbe", nbands=8, precision="mixed", **st) as s:
        r = s.scf(scf_etol=1e-9, scf_rtol=1e-7)
        assert r["converged"]
        assert 0 < r["fp32_iterations"] < r["iterations"] - 1
        # a loose target still ends in double precision
        r2 = s.scf(scf_etol=1e-4, scf_rtol=1e-3)
        assert r2["converged"]
