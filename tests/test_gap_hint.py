"""The band gap in the SCF result (fixed occupations) and the hint when an SCF with a closed gap fails.

Measured (29 Nov 2026): Si8 at Gamma with every coordinate displaced by 0.12 Bohr (numpy seed 703) has
its 16th and 17th bands 0.05 eV apart; with fixed occupations no mixer converged it in 100 steps, with a
Gaussian smearing of 0.002 Ha it converges in 23."""

import warnings

import numpy as np
import pytest

from loupdft.system import System, band_gap

import util


def test_band_gap_of_fixed_occupations_and_none_with_a_smearing():
    e = np.array([[-1.0, 0.0, 0.5, 1.0], [-0.9, 0.1, 0.4, 1.2]])
    fixed = np.array([[2.0, 2.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]]) * 0.5  # k weights carried in the occupations
    assert band_gap(e, fixed) == pytest.approx(0.3)
    smeared = fixed.copy()
    smeared[0, 2] = 0.01
    assert np.isnan(band_gap(e, smeared))
    assert np.isnan(band_gap(e, np.ones_like(e)))  # no empty band


def test_an_scf_that_fails_with_a_closed_gap_says_to_use_a_smearing():
    a = 10.2
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    frac = np.concatenate([base, base + 0.25]) + np.random.default_rng(703).normal(0.0, 0.12, (8, 3)) / a
    st = dict(cell=a * np.eye(3), species=[util.upf("Si")], atom_species=[0] * 8, frac=frac)
    with System(ecut=15.0, xc="pbe", symmetry=False, nbands=24, **st) as s:
        with pytest.warns(RuntimeWarning, match="use a smearing"):
            r = s.scf(scf_max_iter=20)
        assert not r["converged"] and r["gap"] < 0.1 / 27.211386245988
    with System(ecut=15.0, xc="pbe", symmetry=False, nbands=24, smearing="gaussian", **st) as s:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = s.scf(smearing_width=0.002)
        assert r["converged"] and np.isnan(r["gap"])
