"""The ASE calculator: units, conventions and a small equation of state."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.units import Bohr, Hartree

from loupdft.calculator import LoupDFT
from loupdft.system import System

import util

PP = {el: util.upf(el) for el in ("Si", "Li", "F", "Fe")}


def test_energy_forces_and_stress_agree_with_the_engine_in_ase_units():
    atoms = bulk("Si", "diamond", a=10.2 * Bohr)
    atoms.positions[1] += [0.05, 0.02, -0.03]
    atoms.calc = LoupDFT(pseudopotentials=PP, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe", nbands=8,
                         symmetry=False, remove_net_force=False, scf=dict(scf_etol=1e-11, scf_rtol=1e-9))
    e, f, s = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    k, w = util.monkhorst_pack(2, 2, 2)
    with System(cell=np.asarray(atoms.cell) / Bohr, species=[PP["Si"]], atom_species=[0, 0],
                frac=atoms.get_scaled_positions(), ecut=10.0, kpts=k, weights=w, xc="pbe", nbands=8) as sysm:
        r = sysm.scf(scf_etol=1e-11, scf_rtol=1e-9)
        fs = sysm.forces_and_stress()
    assert abs(e - r["energy"] * Hartree) < 1e-7
    assert np.abs(f - fs["forces"] * Hartree / Bohr).max() < 1e-6
    sig = -fs["stress"] * Hartree / Bohr ** 3
    assert np.abs(s - np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[1, 2], sig[0, 2], sig[0, 1]])).max() < 1e-8


def test_the_stress_sign_follows_ase_and_the_equation_of_state_has_its_minimum_where_the_pressure_vanishes():
    # ASE: stress = (1/V) dE/d eps, negative under compression
    a0 = 10.2 * Bohr
    energies, pressures, volumes = [], [], []
    for scale in (0.94, 0.97, 1.0, 1.03, 1.06):
        atoms = bulk("Si", "diamond", a=a0 * scale)
        atoms.calc = LoupDFT(pseudopotentials=PP, ecut=14.0 * Hartree, kpts=(3, 3, 3), xc="pbe", nbands=8)
        energies.append(atoms.get_potential_energy())
        pressures.append(-atoms.get_stress()[:3].mean())
        volumes.append(atoms.get_volume())
    assert pressures[0] > 0 > pressures[-1]  # compressed: positive pressure
    # p = -dE/dV: compare with the derivative of a quartic fit of E(V) at the middle point
    coef = np.polyfit(volumes, energies, 4)
    p_fit = -np.polyval(np.polyder(coef), volumes[2])
    # the analytic stress is the derivative at a constant number of plane waves; E(V) at a constant
    # cutoff differs by the Pulay stress, small at this cutoff for Si
    assert abs(p_fit - pressures[2]) < 2e-3  # eV / A^3


def test_a_spin_polarised_metal_through_ase_reports_its_moment():
    atoms = bulk("Fe", "bcc", a=5.2 * Bohr)
    atoms.set_initial_magnetic_moments([2.5])
    atoms.calc = LoupDFT(pseudopotentials=PP, ecut=25.0 * Hartree, kpts=(3, 3, 3), xc="lda_pw", nbands=14,
                         smearing=("marzari-vanderbilt", 0.01 * Hartree), scf=dict(mix_alpha=0.5))
    atoms.get_potential_energy()
    assert 1.5 < atoms.calc.results["magmom"] < 3.5
    assert atoms.calc.last["nsym"] == 48 and atoms.calc.last["nk"] < 27
    assert np.abs(atoms.get_forces()).max() < 1e-8


def test_non_periodic_atoms_are_refused():
    atoms = Atoms("Si2", positions=[[0, 0, 0], [0, 0, 2.3]], cell=[8, 8, 8], pbc=False)
    atoms.calc = LoupDFT(pseudopotentials=PP, ecut=200.0)
    with pytest.raises(ValueError):
        atoms.get_potential_energy()
