"""Force constants by finite differences (loupdft/phonons.py): the calculation reduced by the crystal's
operations equals the one that displaces every atom along every axis in both directions."""

import numpy as np
import pytest

from loupdft import phonons
from loupdft.system import System

import util

SCF = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)


def cases():
    return {
        # primitive diamond on a 2x2x2 mesh: all twelve displacements are one class up to the sign
        "si2_mesh": (util.silicon(), dict(ecut=8.0, xc="pbe", kmesh=(2, 2, 2), nbands=8), [28.0855, 28.0855]),
        # rock salt at Gamma with a meta-GGA: real wavefunctions, two species
        # (mgga_core_tau=0: F's core tau needs some 30 Ha; below that the unresolved core tau sits under the tau
        # floor in places and the SCF slows; the case tests other things; 1 Dec 2026)
        "lif_gamma_r2scan": (util.lif(), dict(ecut=14.0, xc="r2scan", nbands=8, mgga_core_tau=0), [6.94, 18.998]),
    }


@pytest.mark.parametrize("name", sorted(cases()))
def test_force_constants_from_inequivalent_displacements_equal_all_displacements(name):
    st, kw, masses = cases()[name]
    out = {}
    for sym in (True, False):
        with System(symmetry=False, **kw, **st) as s:
            frac0 = np.array(s.frac)
            out[sym] = phonons.force_constants(s, delta=0.02, symmetry=sym, **SCF)
            assert np.array_equal(np.array(s.frac), frac0)  # left at the reference
            if sym:
                rot, trans, images = s.invariant_operations
                assert len(rot) == out[sym]["operations"] > 1 and images.shape == (len(rot), 2)
    red, full = out[True], out[False]
    assert full["calculations"] == full["displacements"] == 12
    assert red["calculations"] <= 2 and red["operations"] >= 12  # (one class with the inversion on the grid)
    scale = np.abs(full["force_constants"]).max()
    assert scale > 0.05
    assert np.abs(red["raw"] - full["raw"]).max() < 2e-7, np.abs(red["raw"] - full["raw"]).max()
    assert np.abs(red["forces0"]).max() < 1e-6
    nu = phonons.frequencies(red["force_constants"], masses)
    assert np.abs(nu - phonons.frequencies(full["force_constants"], masses)).max() < 0.05
    if name == "si2_mesh":
        # the modes of the cell: three translations near zero and three equal optical ones. (LiF at this
        # cutoff is a test of the bookkeeping only: the grid's egg-box effect on a fluorine atom is as
        # large as its force constants.)
        assert red["asymmetry"] < 0.02 * scale, (red["asymmetry"], scale)
        assert np.abs(nu[:3]).max() < 60.0 and nu[3] > 150.0 and nu[5] - nu[3] < 0.5, nu


def test_displacement_classes_without_symmetry_are_all_displacements():
    st = util.triclinic_sio()
    nat = len(st["atom_species"])
    classes = phonons.displacement_classes(st["cell"], np.eye(3, dtype=int)[None], np.arange(nat)[None])
    assert len(classes) == 6 * nat and all(key == rep for key, (rep, _, _) in classes.items())


def test_the_invariant_operations_follow_the_grid_and_the_mesh():
    st = util.silicon()
    # at Gamma all operations of the grid; with a mesh those of the mesh; an explicit k-point: the identity
    with System(ecut=8.0, nbands=8, **st) as s:
        n_gamma = len(s.invariant_operations[0])
        assert s.get_i("nsym") == 1 and n_gamma >= 24
    with System(ecut=8.0, nbands=8, kmesh=(4, 1, 1), symmetry=False, **st) as s:
        assert 1 < len(s.invariant_operations[0]) < n_gamma
    with System(ecut=8.0, nbands=8, kpts=np.array([[0.1, 0.2, 0.3]]), weights=np.array([1.0]), **st) as s:
        assert len(s.invariant_operations[0]) == 1
    with System(ecut=8.0, nbands=8, kmesh=(2, 2, 2), symmetry=True, **st) as s:
        with pytest.raises(ValueError):
            phonons.force_constants(s)
