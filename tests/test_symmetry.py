"""Crystal symmetry: the space-group finder and k-mesh reduction against spglib, and the invariance gate of
the blueprint: a calculation with symmetry equals the same calculation without it (energy, forces, stress)."""

import numpy as np
import pytest
import spglib

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)


def silicon_111(d=0.02):
    st = util.silicon()
    st["frac"] = st["frac"].copy()
    st["frac"][1] += d  # along the body diagonal: C3v remains
    return st


def lif_tetragonal():
    st = util.lif()
    # conventional rock-salt cell strained along z (4 formula units would be large: use the 2-atom
    # body-centred tetragonal cell)
    a, c = 7.6 / np.sqrt(2), 7.6 * 1.06
    st["cell"] = np.array([[a, 0, 0], [0, a, 0], [0.5 * a, 0.5 * a, 0.5 * c]])
    st["frac"] = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    return st


def hexagonal_si2():
    a, c = 7.2, 11.8
    cell = np.array([[a, 0, 0], [-0.5 * a, np.sqrt(3) / 2 * a, 0], [0, 0, c]])
    frac = np.array([[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.5]])
    return dict(cell=cell, species=[util.upf("Si")], atom_species=[0, 0], frac=frac)


STRUCTURES = {
    "silicon": util.silicon,
    "silicon_111": silicon_111,
    "lif": util.lif,
    "lif_tetragonal": lif_tetragonal,
    "hexagonal_si2": hexagonal_si2,
    "triclinic_sio": util.triclinic_sio,
    "li_bcc": lambda: dict(cell=util.bcc_primitive(6.5), species=[util.upf("Li")], atom_species=[0],
                           frac=np.zeros((1, 3))),
}


def op_set(rot, trans):
    return {(tuple(np.asarray(r).ravel().tolist()), tuple(np.round(np.asarray(t) % 1.0, 6) % 1.0)) for r, t in zip(rot, trans)}


@pytest.mark.parametrize("name", sorted(STRUCTURES))
def test_space_group_operations_match_spglib(name):
    st = STRUCTURES[name]()
    # every operation of the crystal, including translations that are not vectors of the FFT grid
    # (a mesh that the operations reduce: for an unreduced mesh the engine drops them)
    with System(ecut=4.0, kmesh=(2, 2, 2), symmetry=True, symmetry_all_translations=1, **st) as s:
        rot, trans = s.symmetry_ops
    ref = spglib.get_symmetry((st["cell"], st["frac"], list(st["atom_species"])), symprec=1e-5)
    assert len(rot) == len(ref["rotations"]), (len(rot), len(ref["rotations"]))
    assert op_set(rot, trans) == op_set(ref["rotations"], ref["translations"])
    assert np.array_equal(rot[0], np.eye(3, dtype=int)) and np.abs(trans[0]).max() < 1e-9


@pytest.mark.parametrize("name,mesh,shift", [("silicon", (4, 4, 4), (0, 0, 0)), ("silicon", (4, 4, 4), (1, 1, 1)),
                                             ("lif_tetragonal", (3, 3, 2), (0, 0, 0)),
                                             ("hexagonal_si2", (4, 4, 2), (0, 0, 1)),
                                             ("triclinic_sio", (3, 2, 2), (0, 0, 0)),
                                             ("silicon_111", (3, 3, 3), (0, 0, 0))])
def test_irreducible_k_mesh_matches_spglib(name, mesh, shift):
    st = STRUCTURES[name]()
    with System(ecut=4.0, kmesh=mesh, kshift=shift, symmetry=True, symmetry_all_translations=1, **st) as s:
        k, w = s.kpoints
    mapping, grid = spglib.get_ir_reciprocal_mesh(mesh, (st["cell"], st["frac"], list(st["atom_species"])),
                                                  is_shift=shift, symprec=1e-5)
    uniq, counts = np.unique(mapping, return_counts=True)
    assert len(k) == len(uniq)
    assert abs(w.sum() - 1.0) < 1e-12
    assert sorted(np.round(w * len(mapping)).astype(int).tolist()) == sorted(counts.tolist())
    # without symmetry: the full mesh with equal weights
    with System(ecut=4.0, kmesh=mesh, kshift=shift, symmetry=False, **st) as s:
        kf, wf = s.kpoints
    assert len(kf) == np.prod(mesh) and np.allclose(wf, 1.0 / np.prod(mesh))


CASES = {
    # name: (structure, xc, bands, cutoff, mesh, shift, extra)
    "silicon_pbe": ("silicon", "pbe", 8, 10.0, (3, 3, 3), (0, 0, 0), {}),
    "silicon_111_pbe": ("silicon_111", "pbe", 8, 10.0, (3, 3, 3), (0, 0, 0), {}),
    "silicon_shifted_mesh": ("silicon_111", "lda_pw", 8, 9.0, (2, 2, 2), (1, 1, 1), {}),
    "lif_tetragonal_pbe_nlcc": ("lif_tetragonal", "pbe", 10, 16.0, (2, 2, 2), (0, 0, 0), {}),
    "hexagonal_metal": ("hexagonal_si2", "pbe", 10, 8.0, (3, 3, 2), (0, 0, 0),
                        dict(smearing="marzari-vanderbilt", smearing_width=0.02, mix_alpha=0.4)),
}


def test_operations_off_the_fft_grid_are_not_used_by_default():
    # displaced diamond: the inversion centre between the two atoms has the translation (0.27, 0.27, 0.27),
    # which is not a vector of the 24^3 grid; only the six operations of C3v remain
    st = silicon_111()
    with System(ecut=10.0, kmesh=(2, 2, 2), symmetry=True, symmetry_all_translations=1, **st) as s:
        assert s.get_i("nsym") == 12
    with System(ecut=10.0, kmesh=(2, 2, 2), symmetry=True, **st) as s:
        rot, trans = s.symmetry_ops
        assert s.get_i("nsym") == 6
        n = np.array(s.fft_dims)
        assert np.abs(trans * n - np.round(trans * n)).max() < 1e-6


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_calculation_with_symmetry_equals_the_one_without(name):
    sname, xc, nb, ecut, mesh, shift, extra = CASES[name]
    st = STRUCTURES[sname]()
    res = {}
    for sym in (False, True):
        with System(ecut=ecut, kmesh=mesh, kshift=shift, symmetry=sym, xc=xc, nbands=nb, **st) as s:
            r = s.scf(**TIGHT, **extra)
            assert r["converged"]
            res[sym] = (r, s.forces_and_stress(), s.nk, s.get_i("nsym"))
    (r0, f0, nk0, _), (r1, f1, nk1, nsym) = res[False], res[True]
    assert nsym > 1 and nk1 < nk0
    nat = len(st["atom_species"])
    assert abs(r0["energy"] - r1["energy"]) < 1e-8 * nat, r0["energy"] - r1["energy"]
    assert abs(r0["fermi"] - r1["fermi"]) < 1e-7
    assert np.abs(f0["forces"] - f1["forces"]).max() < 1e-7
    assert np.abs(f0["stress"] - f1["stress"]).max() < 1e-8
    for key in f0:
        assert np.abs(f0[key] - f1[key]).max() < 1e-6, key


def silicon_conventional(shift=(0.0, 0.0, 0.0)):
    """The 8-atom cubic cell of diamond: 192 operations (48 rotations, four translations)."""
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    frac = np.concatenate([base, base + 0.25]) + np.asarray(shift)
    return dict(cell=10.2 * np.eye(3), species=[util.upf("Si")], atom_species=[0] * 8, frac=frac % 1.0)


ORBIT_CASES = {
    "silicon": (util.silicon, {}),
    "silicon_111_off_grid": (silicon_111, dict(symmetry_all_translations=1)),
    "lif_tetragonal": (lif_tetragonal, {}),
    "hexagonal_si2": (hexagonal_si2, {}),
    "li_bcc": (STRUCTURES["li_bcc"], {}),
    "silicon_conventional_on_grid": (silicon_conventional, {}),  # the operations of the grid only
    "silicon_conventional": (silicon_conventional, dict(symmetry_all_translations=1)),
    # the whole crystal moved by a vector that is on no grid: every operation's translation is off it
    "silicon_conventional_moved": (lambda: silicon_conventional((0.137, 0.291, 0.058)), dict(symmetry_all_translations=1)),
}


@pytest.mark.parametrize("name", sorted(ORBIT_CASES))
def test_the_orbit_projection_equals_the_group_sum(name):
    # the density's symmetrisation: one mean per orbit of the sphere against the sum over all operations,
    # on random complex fields (phases of nonsymmorphic operations, systematic extinctions, translations
    # off the grid, the sphere's edge)
    make, extra = ORBIT_CASES[name]
    st = make()
    out = {}
    for orbits in (1, 0):
        with System(ecut=9.0, kmesh=(2, 2, 2), symmetry=True, sym_orbits=orbits, **extra, **st) as s:
            nsym = s.get_i("nsym")
            assert nsym > 1
            assert (s.get_i("sym_orbits") > 0) == bool(orbits)
            rng = np.random.default_rng(5)
            x = rng.standard_normal((2, s.ng)) + 1j * rng.standard_normal((2, s.ng))
            y = s.op("symmetrize", x, np.complex128, x.shape)
            again = s.op("symmetrize", y, np.complex128, x.shape)
            assert np.abs(again - y).max() < 1e-13  # a projection
            out[orbits] = (y, s.get_i("sym_orbits"), nsym)
    (y1, norb, nsym), (y0, _, _) = out[1], out[0]
    assert np.abs(y1 - y0).max() < 2e-13, np.abs(y1 - y0).max()
    # the field is not trivial, and the orbits are fewer than the vectors
    assert np.abs(y0).max() > 0.05 and norb < y0.shape[1]
    if extra and name.startswith("silicon_conventional"):
        assert nsym == 192
        assert (np.abs(y0).max(axis=0) < 1e-13).sum() > y0.shape[1] // 2  # extinctions of the face-centred lattice
