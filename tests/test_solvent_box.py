"""Solvent boxes: composition, density, contacts, ions, proton reassignment."""
import numpy as np
import pytest

from loupdft.solvent_box import (AVOGADRO_A3, Component, broken_molecules, build_solvent_box, formula, ion_pair,
                                 reassign_protons, solvent_charges)

SOLUTE = (["O", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]))


@pytest.mark.parametrize("name", ["acetonitrile", "cdcl3", "dcm", "dmso"])
def test_pure_liquid(name):
    c = Component.named(name)
    atoms, mol = build_solvent_box(*SOLUTE, [c], 22.0, seed=2)
    n = mol.max()
    liquid = n * c.mass / AVOGADRO_A3 / (atoms.get_volume() - 0.73 * 18.015 / AVOGADRO_A3)
    assert abs(liquid / c.density - 1) < 1e-3 and abs(atoms.cell.lengths()[0] - 22.0) < 0.5
    d = atoms.get_all_distances(mic=True)
    assert d[mol[:, None] != mol[None]].min() > 1.4
    assert broken_molecules(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array, mol,
                            [formula(c.symbols)]) == 0


def test_mixture_and_dilute_acid():
    parts = [Component.named("water", fraction=0.7), Component.named("acetonitrile", fraction=0.3)]
    atoms, mol = build_solvent_box(*SOLUTE, parts, 20.0)
    kinds = [formula(np.array(atoms.get_chemical_symbols())[mol == m]) for m in range(1, mol.max() + 1)]
    assert abs(kinds.count("H2O") / len(kinds) - 0.7) < 0.01
    acid = ion_pair("H3O", "ClO4", 0.1)
    assert solvent_charges(acid) == {"H3O": 1, "ClO4": -1}
    atoms, mol = build_solvent_box(*SOLUTE, [Component.named("water")] + acid, 31.0)
    sym = np.array(atoms.get_chemical_symbols())
    kinds = [formula(sym[mol == m]) for m in range(1, mol.max() + 1)]
    assert kinds.count("H3O") == kinds.count("ClO4") == 2
    with pytest.raises(ValueError, match="less than one molecule"):
        build_solvent_box(*SOLUTE, [Component.named("water")] + acid, 15.0)
    with pytest.raises(ValueError, match="net charge"):
        build_solvent_box(*SOLUTE, [Component.named("water")], 15.0, charge=1)

    # move one proton of a hydronium onto the water nearest to it
    x, m = atoms.positions.copy(), kinds.index("H3O") + 1
    h = np.flatnonzero((mol == m) & (sym == "H"))[0]
    waters = [k + 1 for k, f in enumerate(kinds) if f == "H2O"]
    x[h] = x[np.flatnonzero((mol == waters[0]) & (sym == "O"))[0]] + [0.0, 0.0, 1.0]
    new = reassign_protons(sym, x, atoms.cell.array, mol, 3)
    assert new[h] == waters[0] and formula(sym[new == m]) == "H2O" and formula(sym[new == waters[0]]) == "H3O"
    assert np.array_equal(np.delete(new, h), np.delete(mol, h))


def test_no_empty_shell_around_the_solute():
    """Waters touch a solute that fills an awkward share of the grid (they used to start 6 A away)."""
    x = np.stack(np.meshgrid(*[np.arange(4) * 3.0] * 3, indexing="ij"), -1).reshape(-1, 3)
    for edge in (30.0, 33.0, 36.0):
        box, _ = build_solvent_box(["C"] * len(x), x, [Component.named("water")], edge, seed=1)
        p, size = box.get_positions(), box.cell.lengths()[0]
        d = p[len(x)::3][:, None] - p[None, :len(x)]
        near = np.linalg.norm(d - size * np.round(d / size), axis=-1).min(1)
        assert 1.5 < near.min() < 3.5 and (near < 5.0).sum() > 60
