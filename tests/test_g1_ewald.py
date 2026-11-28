"""Gate G1: Ewald energy, forces and stress."""

import numpy as np
import pytest

from loupdft import hooks
from loupdft.pyref import ewald as re

import util

RANDOM_CELL = np.array([[7.1, 0.3, -0.2], [0.9, 6.4, 0.5], [-0.4, 1.1, 8.3]])
RANDOM_FRAC = np.array([[0.02, 0.05, 0.01], [0.51, 0.47, 0.55], [0.27, 0.71, 0.22], [0.76, 0.24, 0.79], [1.4, -0.3, 0.6]])
RANDOM_Z = np.array([4.0, 4.0, 6.0, 6.0, 1.0])


def madelung(cell, frac, z, r0):
    """Madelung constant of a neutral ionic crystal: E per formula unit = -M z^2 / r0."""
    e, _, _ = hooks.ewald(cell, frac, z)
    return -e * r0


def test_madelung_constants_of_rocksalt_caesium_chloride_and_zincblende():
    a = 2.0
    m = madelung(util.fcc_primitive(a), [[0, 0, 0], [0.5, 0.5, 0.5]], [1.0, -1.0], a / 2)
    assert abs(m - 1.7475645946331822) < 1e-12
    m = madelung(a * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [1.0, -1.0], a * np.sqrt(3) / 2)
    assert abs(m - 1.7626747730709) < 1e-11
    m = madelung(util.fcc_primitive(a), [[0, 0, 0], [0.25, 0.25, 0.25]], [1.0, -1.0], a * np.sqrt(3) / 4)
    assert abs(m - 1.6380550533888) < 1e-11


def test_the_energy_matches_the_reference_and_does_not_depend_on_the_splitting():
    ref = re.ewald_energy(RANDOM_CELL, RANDOM_FRAC, RANDOM_Z)
    ref2 = re.ewald_energy(RANDOM_CELL, RANDOM_FRAC, RANDOM_Z, eta=0.31)
    assert abs(ref - ref2) < 1e-12 * abs(ref)
    vals = [hooks.ewald(RANDOM_CELL, RANDOM_FRAC, RANDOM_Z, s) for s in (0.5, 1.0, 2.0)]
    for e, f, s in vals:
        assert abs(e - ref) < 1e-12 * abs(ref)
        assert np.abs(f - vals[1][1]).max() < 1e-12
        assert np.abs(s - vals[1][2]).max() < 1e-12


def test_forces_match_finite_differences_of_the_energy():
    _, f, _ = hooks.ewald(RANDOM_CELL, RANDOM_FRAC, RANDOM_Z)
    assert np.abs(f.sum(0)).max() < 1e-11
    h = 1e-4
    inv = np.linalg.inv(RANDOM_CELL)
    for a in range(len(RANDOM_Z)):
        for c in range(3):
            d = np.zeros(3)
            d[c] = h
            fp, fm = RANDOM_FRAC.copy(), RANDOM_FRAC.copy()
            fp[a] += d @ inv
            fm[a] -= d @ inv
            fd = -(hooks.ewald(RANDOM_CELL, fp, RANDOM_Z)[0] - hooks.ewald(RANDOM_CELL, fm, RANDOM_Z)[0]) / (2 * h)
            assert abs(fd - f[a, c]) < 2e-8


def test_the_stress_matches_finite_differences_of_the_energy_under_strain():
    _, _, s = hooks.ewald(RANDOM_CELL, RANDOM_FRAC, RANDOM_Z)
    assert np.abs(s - s.T).max() < 1e-13
    vol = abs(np.linalg.det(RANDOM_CELL))
    h = 1e-4
    for c in range(3):
        for e in range(c, 3):
            eps = np.zeros((3, 3))
            eps[c, e] += 0.5 * h
            eps[e, c] += 0.5 * h
            ep = hooks.ewald(re.strained(RANDOM_CELL, eps), RANDOM_FRAC, RANDOM_Z)[0]
            em = hooks.ewald(re.strained(RANDOM_CELL, -eps), RANDOM_FRAC, RANDOM_Z)[0]
            fd = -(ep - em) / (2 * h) / vol
            assert abs(fd - s[c, e]) < 2e-9, (c, e)
