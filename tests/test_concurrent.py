"""Several systems at once from host threads (loupdft.concurrent): every System has its own stream, handles and
memory, so the results are those of one-after-another runs, in the order of the inputs, and an error in one
cell reaches the caller."""

import numpy as np
import pytest

from loupdft import concurrent
from loupdft._lib import LoupDFTError

import util


def cells():
    rng = np.random.default_rng(5)
    fcc = lambda a: 0.5 * a * np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])  # noqa: E731
    out = []
    for i in range(6):
        out.append(dict(cell=fcc(10.2 + 0.05 * i), species=[util.upf("Si")], atom_species=[0, 0],
                        frac=np.array([[0, 0, 0], [0.25, 0.25, 0.25]]) + rng.normal(0, 0.01, (2, 3)),
                        kmesh=(2, 2, 2), xc="pbe" if i % 2 else "lda_pz"))
    out.append(dict(cell=fcc(10.0), species=[util.upf("Ar")], atom_species=[0], frac=np.zeros((1, 3)),
                    kmesh=(2, 2, 2), xc="pbe", ecut=12.0))
    return out


def test_systems_side_by_side_give_the_results_of_one_after_another():
    st = cells()
    seq = concurrent.label(st, workers=1, ecut=8.0, scf_etol=1e-10, scf_rtol=1e-8)
    par = concurrent.label(st, workers=4, ecut=8.0, scf_etol=1e-10, scf_rtol=1e-8)
    assert len(par) == len(st)
    for a, b in zip(seq, par):
        assert a["converged"] and b["converged"]
        assert abs(a["energy"] - b["energy"]) < 1e-10
        assert np.abs(a["forces"] - b["forces"]).max() < 1e-8
        assert np.abs(a["stress"] - b["stress"]).max() < 1e-9
    # in the order of the inputs: the cells differ (lattice constant, functional)
    e = [r["energy"] for r in seq]
    assert len(set(np.round(e, 6))) == len(e)
    # the structure's own entries win over the common ones (the Ar cell's cutoff)
    assert par[-1]["forces"].shape == (1, 3)


def test_an_error_in_one_cell_reaches_the_caller():
    st = cells()[:3]
    st[1] = dict(st[1], species=["/nonexistent.upf"])
    with pytest.raises(LoupDFTError, match="nonexistent"):
        concurrent.label(st, workers=3, ecut=8.0, forces=False, stress=False)
