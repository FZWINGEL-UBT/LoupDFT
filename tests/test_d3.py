"""DFT-D3(BJ) through simple-dftd3: the wrapper's conventions (forces, stress sign and normalisation)
against central finite differences of its energy, and the ASE calculator's `d3` switch."""

import numpy as np
import pytest
from ase.build import bulk
from ase.units import Bohr, Hartree

from loupdft import dispersion
from loupdft.pyref.ewald import strained

import util

pytestmark = pytest.mark.skipif(not dispersion.available(), reason="the dftd3 package is not installed")

CELL = np.array([[7.1, 0.3, -0.2], [0.9, 6.4, 0.5], [-0.4, 1.1, 8.3]])
FRAC = np.array([[0.02, 0.05, 0.01], [0.51, 0.47, 0.55], [0.27, 0.71, 0.22], [0.76, 0.24, 0.79]])
NUMBERS = [14, 14, 8, 8]


@pytest.mark.parametrize("xc", ["pbe", "r2scan"])
def test_d3_forces_and_stress_are_the_derivatives_of_its_energy(xc):
    res = dispersion.d3(CELL, NUMBERS, FRAC, xc)
    assert res["energy"] < 0
    assert np.abs(res["forces"].sum(0)).max() < 1e-12
    rng = np.random.default_rng(7)
    inv = np.linalg.inv(CELL)
    h = 1e-4
    for _ in range(3):
        d = rng.standard_normal((4, 3))
        de = (dispersion.d3(CELL, NUMBERS, FRAC + h * d @ inv, xc)["energy"] -
              dispersion.d3(CELL, NUMBERS, FRAC - h * d @ inv, xc)["energy"]) / (2 * h)
        assert abs(de + (res["forces"] * d).sum()) < 1e-9
    vol = abs(np.linalg.det(CELL))
    assert np.abs(res["stress"] - res["stress"].T).max() < 1e-15
    # The engine's convention: sigma = -(1/Omega) dE/d eps. The library's energy is not smooth in the strain
    # (neighbours cross its summation spheres, see loupdft/dispersion.py), so a difference quotient meets
    # the virial only to a few 1e-3 (measured: 7e-4 to 4e-3, changing with the step). The bound checks the
    # sign, the volume and the symmetrisation; a wrong convention would be off by a factor.
    for _ in range(3):
        e = rng.standard_normal((3, 3))
        e = 0.5 * (e + e.T)
        quotients = []
        for step in (1e-3, 3e-4, 1e-4):
            quotients.append((dispersion.d3(strained(CELL, step * e), NUMBERS, FRAC, xc)["energy"] -
                              dispersion.d3(strained(CELL, -step * e), NUMBERS, FRAC, xc)["energy"]) / (2 * step))
        de = float(np.mean(quotients))
        assert abs(de / vol + (res["stress"] * e).sum()) < 1e-2 * abs(de / vol), (quotients, (res["stress"] * e).sum())


def test_d3_is_refused_for_functionals_without_parameters():
    with pytest.raises(ValueError):
        dispersion.d3(CELL, NUMBERS, FRAC, "lda_pw")


def test_the_ase_calculator_adds_the_correction():
    from loupdft.calculator import LoupDFT
    pp = {"Si": util.upf("Si")}
    out = {}
    for d3 in (False, True):
        atoms = bulk("Si", "diamond", a=10.2 * Bohr)
        atoms.positions[1] += [0.05, 0.02, -0.03]
        atoms.calc = LoupDFT(pseudopotentials=pp, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe", nbands=8, d3=d3,
                             symmetry=False, remove_net_force=False, scf=dict(scf_etol=1e-11, scf_rtol=1e-9))
        out[d3] = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(), atoms)
    atoms = out[True][3]
    ref = dispersion.d3(np.asarray(atoms.cell) / Bohr, atoms.get_atomic_numbers(), atoms.get_scaled_positions(), "pbe")
    assert abs((out[True][0] - out[False][0]) - ref["energy"] * Hartree) < 1e-7
    assert np.abs((out[True][1] - out[False][1]) - ref["forces"] * Hartree / Bohr).max() < 1e-6
    sig = -ref["stress"] * Hartree / Bohr ** 3
    voigt = np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[1, 2], sig[0, 2], sig[0, 1]])
    assert np.abs((out[True][2] - out[False][2]) - voigt).max() < 1e-8
    assert abs(atoms.calc.last["e_dispersion"] - ref["energy"]) < 1e-14


def test_an_energy_alone_asks_for_no_gradients_and_a_later_force_request_gets_them():
    full = dispersion.d3(CELL, NUMBERS, FRAC, "pbe")
    only = dispersion.d3(CELL, NUMBERS, FRAC, "pbe", gradients=False)
    assert set(only) == {"energy"} and abs(only["energy"] - full["energy"]) < 1e-14
    from loupdft.calculator import LoupDFT
    atoms = bulk("Si", "diamond", a=10.2 * Bohr)
    atoms.positions[1] += [0.05, 0.02, -0.03]
    atoms.calc = LoupDFT(pseudopotentials={"Si": util.upf("Si")}, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe",
                         nbands=8, d3=True, symmetry=False)
    e = atoms.get_potential_energy()
    assert set(atoms.calc._disp) == {"energy"}       # an energy-only request: the energy of the correction
    f = atoms.get_forces()
    assert "forces" in atoms.calc._disp and "stress" in atoms.calc._disp
    assert atoms.get_potential_energy() == e and f.shape == (2, 3)
    atoms.calc.close()
