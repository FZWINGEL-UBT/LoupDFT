"""A cell that repeats a smaller one is calculated as the smaller one (loupdft/folding.py): the motif is
found from the positions alone, and energy, forces and stress equal the calculation of the cell as given on
the grid the folding is exact for."""

import numpy as np
import pytest

from loupdft import folding
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)


def repeat(st, reps, shuffle_seed=3):
    """The structure repeated reps = (m1, m2, m3) times, its atoms in a shuffled order."""
    reps = np.asarray(reps)
    frac, species = [], []
    for i in range(reps[0]):
        for j in range(reps[1]):
            for k in range(reps[2]):
                frac.extend((np.asarray(st["frac"]) + [i, j, k]) / reps)
                species.extend(st["atom_species"])
    order = np.random.default_rng(shuffle_seed).permutation(len(frac))
    return dict(cell=np.asarray(st["cell"]) * reps[:, None], species=st["species"],
                atom_species=np.array(species, dtype=np.int32)[order], frac=np.array(frac)[order])


def test_the_motif_is_found_from_the_positions_alone():
    motif = util.triclinic_sio()
    big = repeat(motif, (2, 1, 3))
    f = folding.find(big)
    assert f is not None and f.copies == 6 and len(f.motif["frac"]) == 4
    assert abs(abs(np.linalg.det(f.motif["cell"])) * 6 - abs(np.linalg.det(big["cell"]))) < 1e-9
    assert np.array_equal(np.abs(np.linalg.det(f.supercell_matrix)).round(), 6.0) or abs(np.linalg.det(f.supercell_matrix)) == 6
    # every atom is a copy of a motif atom of its species, each motif atom six times
    assert np.array_equal(np.bincount(f.atom_map), [6, 6, 6, 6])
    assert np.array_equal(f.motif["atom_species"][f.atom_map], big["atom_species"])
    # one atom moved by 1e-6 Bohr: no repeat any more; a species changed: none either
    moved = dict(big, frac=big["frac"].copy())
    moved["frac"][5] += np.array([1e-6, 0, 0]) @ np.linalg.inv(big["cell"])
    assert folding.find(moved) is None
    assert folding.find(motif) is None
    other = dict(big, atom_species=big["atom_species"].copy())
    other["atom_species"][0] = 1 - other["atom_species"][0]
    assert folding.find(other) is None
    # a repeat along one axis only is still found
    half = dict(big, frac=big["frac"].copy())
    sel = half["frac"][:, 0] < 0.5
    half["frac"][sel] += np.array([0.0, 0.003, 0.0])
    g = folding.find(half)
    assert g is not None and g.copies == 3


def test_folded_k_points_carry_the_weight_of_the_cells_mesh():
    big = repeat(util.silicon(), (2, 2, 1))
    f = folding.find(big)
    k, w = f.kpoints()  # Gamma of the cell: four k-points of the motif, k and -k merged
    assert abs(w.sum() - 1.0) < 1e-12 and 2 <= len(k) <= 4
    k2, w2 = f.kpoints(kmesh=(2, 2, 2), kshift=(1, 1, 1))
    assert abs(w2.sum() - 1.0) < 1e-12 and len(k2) == 16  # 32 points, in +-k pairs


@pytest.mark.parametrize("name", ["si_gamma_r2scan", "lif_mesh", "sio_one_axis"])
def test_the_folded_calculation_equals_the_cell_as_given(name):
    scf = dict(TIGHT)
    if name == "si_gamma_r2scan":
        # At this displacement and cutoff the bands of the eight folded k-points overlap: with a smearing
        # the motif's k-points share one Fermi level, as the states of the cell as given do. (Without one
        # the motif fills four bands at each k-point and the cell its 32 lowest states, which is the same
        # thing only for an insulator; this cell does not even converge that way.)
        motif, reps = util.silicon(displace=0.03), (2, 2, 2)
        params = dict(ecut=10.0, xc="r2scan", nbands=64, smearing="gaussian")
        scf["smearing_width"] = 0.005
    elif name == "lif_mesh":
        motif, reps = util.lif(displace=0.02), (2, 1, 2)
        params = dict(ecut=16.0, xc="pbe", nbands=24, kmesh=(1, 2, 1), kshift=(0, 1, 0))
    else:
        motif, reps, params = util.triclinic_sio(), (1, 2, 1), dict(ecut=10.0, xc="pbe", nbands=24)
    big = repeat(motif, reps)
    out = folding.calculate(big, params, **scf)
    assert out["converged"] and out["copies"] == int(np.prod(reps))
    fft = out["supercell_fft"]
    # the cell as given, on the grid the folded calculation is exact for
    with System(fft1=fft[0], fft2=fft[1], fft3=fft[2], symmetry=False, **params, **big) as s:
        r = s.scf(**scf)
        assert r["converged"]
        d = s.forces_and_stress()
    nat = len(big["frac"])
    assert abs(out["energy"] - r["energy"]) < 2e-9 * nat, out["energy"] - r["energy"]
    assert np.abs(out["forces"] - d["forces"]).max() < 5e-7
    assert np.abs(out["stress"] - d["stress"]).max() < 5e-8


def test_a_cell_without_repeats_is_calculated_as_it_is():
    st = util.triclinic_sio()
    out = folding.calculate(st, dict(ecut=10.0, xc="pbe", nbands=12), **TIGHT)
    assert out["copies"] == 1 and out["forces"].shape == (4, 3)
