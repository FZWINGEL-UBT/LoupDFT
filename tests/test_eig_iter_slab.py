"""ScfOptions::eig_iter_slab: more eigensolver iterations per step for smeared cells with vacuum whose
material spans the cell (slabs), and nothing else changes for a bulk metal."""

import numpy as np

from loupdft.system import System

import util

SMEAR = dict(smearing="gaussian", smearing_width=0.01)


def al_slab(layers=4, vacuum=24.0, a=7.63):  # (14 Bohr: the tail leaves under 2% of the grid empty)
    b, d = a / np.sqrt(2.0), a / 2.0
    c = (layers - 1) * d + vacuum
    frac = [[0.5 * (j % 2), 0.5 * (j % 2), (0.5 * vacuum + j * d) / c] for j in range(layers)]
    return dict(cell=np.diag([b, b, c]), species=[util.upf("Al")], atom_species=[0] * layers, frac=np.array(frac))


def al_bulk():
    frac = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) + 0.01
    return dict(cell=7.65 * np.eye(3), species=[util.upf("Al")], atom_species=[0] * 4, frac=frac)


def run(st, kmesh, nbands, **extra):
    with System(ecut=10.0, xc="pbe", kmesh=kmesh, nbands=nbands, **SMEAR, **st) as s:
        return s.scf(scf_max_iter=60, **extra)


def test_slab_takes_more_iterations():
    st = al_slab()
    r0 = run(st, (4, 4, 1), 12)
    r1 = run(st, (4, 4, 1), 12, eig_iter_slab=6)
    assert r0["converged"] and r1["converged"]
    assert r0["eig_iter_used"] == 4 and r1["eig_iter_used"] == 6  # engaged on the slab
    assert abs(r1["energy"] - r0["energy"]) < 1e-6


def test_bulk_unchanged():
    st = al_bulk()
    r0 = run(st, (2, 2, 2), 12)
    r1 = run(st, (2, 2, 2), 12, eig_iter_slab=6)
    assert r0["eig_iter_used"] == 4 and r1["eig_iter_used"] == 4  # not on bulk
    assert r0["iterations"] == r1["iterations"] and r0["h_applications"] == r1["h_applications"]
    assert r0["energy"] == r1["energy"]
