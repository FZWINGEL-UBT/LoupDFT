"""Projector columns rewritten only for the atoms that moved (NonlocalProjectors::update): a displaced atom
gives the energy and forces of a system built at the new positions, and the count of written columns
follows the atoms that moved."""

import numpy as np
import pytest

from loupdft.system import System

import test_paw
import util

def supercell(st, reps):
    shifts = np.array([[i, j, k] for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])])
    frac = np.concatenate([(np.asarray(st["frac"]) + t) / np.asarray(reps) for t in shifts])
    return {**st, "cell": np.asarray(st["cell"]) * np.asarray(reps)[:, None], "frac": frac,
            "atom_species": list(st["atom_species"]) * len(shifts)}


TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)


def cases():
    return {
        "si16_nc": (supercell(util.silicon(), (2, 2, 2)), dict(ecut=12.0, xc="pbe", kmesh=(2, 2, 2))),
        "si2_paw": (test_paw.si2(), dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2))),
        "lif_u": (util.lif(displace=0.03), dict(ecut=18.0, xc="pbe", kmesh=(2, 2, 2), nbands=10,
                                                **{"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"})),
    }


@pytest.mark.parametrize("name", sorted(cases()))
def test_one_displaced_atom(name):
    st, build = cases()[name]
    nat = len(st["atom_species"])
    frac = np.array(st["frac"], dtype=float)
    moved = frac.copy()
    moved[1] += np.array([0.004, -0.003, 0.002])
    with System(**build, symmetry=False, **st) as s:
        s.scf(**TIGHT)
        c0 = s.get_i("projector_columns")
        assert c0 == nat  # the first table: every atom
        s.set_positions(moved)
        assert s.get_i("projector_columns") == c0 + 1
        r = s.scf(**TIGHT)
        f = s.forces()["forces"]
        s.set_positions(moved)  # nothing moved: nothing written
        assert s.get_i("projector_columns") == c0 + 1
        s.set_positions(moved + 0.001)  # all of them
        assert s.get_i("projector_columns") == c0 + 1 + nat
    with System(**build, symmetry=False, **{**st, "frac": moved}) as s:
        r_ref = s.scf(**TIGHT)
        f_ref = s.forces()["forces"]
    assert abs(r["energy"] - r_ref["energy"]) < 1e-9, (r["energy"], r_ref["energy"])
    assert np.abs(f - f_ref).max() < 1e-6
