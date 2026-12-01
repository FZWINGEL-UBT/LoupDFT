"""Real-space projectors (RealSpaceProjectors, rs_projectors = radius factor): King-Smith's masked projectors
reproduce the reciprocal ones to their truncation (measured 1 Dec 2026 on water in a 12 Bohr box at 35 Ha,
mask 2: 1.3e-5 Ha/atom at 2 times the cutoff radius, 4e-6 at 2.5; forces 7e-5 Ha/Bohr), and follow the atoms."""

import numpy as np

from loupdft.system import System

import util


def water(box=12.0):
    r, th = 1.809, np.deg2rad(104.5)
    pos = np.array([[0, 0, 0], [r, 0, 0], [r * np.cos(th), r * np.sin(th), 0]])
    pos = pos - pos.mean(axis=0) + 0.5 * box
    return dict(cell=box * np.eye(3), species=[util.dojo("O"), util.dojo("H")], atom_species=[0, 1, 1],
                frac=pos / box)


TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=100)
BUILD = dict(ecut=35.0, xc="pbe")


def solve(st, **extra):
    with System(**BUILD, **extra, **st) as s:
        r = s.scf(**TIGHT)
        assert r["converged"]
        return r["energy"], s.forces()["forces"], s.get_i("rs_points")


def test_masked_projectors_follow_the_reciprocal_ones():
    st = water()
    e0, f0, n0 = solve(st)
    assert n0 == 0
    errs = []
    for factor in (2.0, 2.5):
        e, f, n = solve(st, rs_projectors=factor)
        assert n > 0
        errs.append(abs(e - e0) / 3)
        assert np.abs(f - f0).max() < 5e-4
    assert errs[0] < 5e-5 and errs[1] < 2e-5, errs
    assert errs[1] < errs[0]


def test_real_space_projectors_follow_a_moved_atom():
    st = water()
    moved = np.array(st["frac"], dtype=float)
    moved[0] += [0.003, -0.002, 0.004]
    with System(**BUILD, rs_projectors=2.5, **st) as s:
        s.scf(**TIGHT)
        s.set_positions(moved)
        e = s.scf(**TIGHT)["energy"]
    e_ref, _, _ = solve({**st, "frac": moved}, rs_projectors=2.5)
    assert abs(e - e_ref) < 1e-8, (e, e_ref)
