"""Electrochemical labels, the ASE cache, and the derivative at fixed electron potential."""

import itertools

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.units import Bohr, Hartree

from loupdft import folding
from loupdft.calculator import LoupDFT
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_dipole import al111_slab
from test_folding import repeat


TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=200)


def _al(**kwargs):
    st = al111_slab(layers=2, adsorbate=None, lz=40.0)
    atoms = Atoms('Al2', cell=st['cell'] * Bohr, scaled_positions=st['frac'], pbc=True)
    settings = dict(pseudopotentials={'Al': st['species'][0]}, ecut=12 * Hartree, kpts=(2, 2, 1),
                    smearing=('gaussian', 0.02 * Hartree), dipole_correction=True,
                    dipole_emaxpos=0.95, countercharge_z=0.77, scf=TIGHT, nbands=10)
    atoms.calc = LoupDFT(**{**settings, **kwargs})
    return atoms


def test_ase_charge_cache_and_explicit_zero():
    atoms = _al()
    calc = atoms.calc
    atoms.info['charge'] = 0.03
    ep = atoms.get_potential_energy()
    fp = atoms.get_forces()
    assert calc.results['nelec'] == pytest.approx(5.97)
    assert atoms.get_charges().sum() == pytest.approx(0.03, abs=1e-7)
    np.testing.assert_array_equal(atoms.get_magnetic_moments(), np.zeros(2))
    np.testing.assert_array_equal(atoms.get_forces(), fp)
    assert atoms.get_potential_energy() == ep
    assert calc.counts['scf'] == calc.counts['forces'] == 1
    atoms.info['charge'] = -0.02
    assert abs(atoms.get_potential_energy() - ep) > 1e-5
    assert calc.results['nelec'] == pytest.approx(6.02)
    assert atoms.get_charges().sum() == pytest.approx(-0.02, abs=1e-7)
    assert calc.counts['restarts'] == 0
    calc.set(charge=0)
    with pytest.raises(RuntimeError, match='no converged'):
        calc.get_work_functions()
    e0 = atoms.get_potential_energy()
    assert calc.results['nelec'] == 6.0
    atoms.info['charge'] = 0.07
    assert atoms.get_potential_energy() == e0
    assert calc.counts['scf'] == 3
    calc.set(charge=None)
    atoms.info['charge'] = np.nan
    with pytest.raises(ValueError, match='charge'):
        atoms.get_potential_energy()


def test_hirshfeld_skew_periodic_images_spin():
    # Independent reference: explicitly sum every image of chemically different tabulated atoms.
    st = util.triclinic_sio()
    st['frac'][1] += [2, -1, 0]
    pps = [read_upf(path) for path in st['species']]
    settings = dict(ecut=10.0, xc='pbe', nspin=2, fixed_moment=1, empty_bands=4,
                    tot_charge=0.2, smearing='gaussian')
    run = dict(**TIGHT, smearing_width=0.02)
    with System(**st, **settings) as s:
        res = s.scf(**run)
        assert res['converged']
        assert res['eigenvalues'].shape[1] == 15  # ceil((19.8 + 1)/2) + 4
        rho = s.array('rho', np.float64, (2, s.nfft))
        q, m = s.hirshfeld().T
        dims = s.fft_dims
    xyz = np.indices(dims).reshape(3, -1).T / dims
    weights = np.zeros((len(st['frac']), len(xyz)))
    for i, site in enumerate(st['frac'] % 1):
        pp = pps[st['atom_species'][i]]
        r = pp.r[pp.r > 0]
        dens = np.maximum(0, pp.rho_atom[pp.r > 0]) / (4 * np.pi * r**2)
        rcut = r[np.flatnonzero(dens > 1e-20)[-1]] + 0.2
        span = np.ceil(rcut * np.linalg.norm(np.linalg.inv(st['cell']), axis=0)).astype(int)
        for shift in itertools.product(*(range(-n, n + 1) for n in span)):
            distance = np.linalg.norm((xyz - site - shift) @ st['cell'], axis=1)
            weights[i] += np.interp(distance, r, dens, right=0)
    weights /= weights.sum(axis=0)
    pop = weights @ rho.T * abs(np.linalg.det(st['cell'])) / len(xyz)
    valence = np.array([pps[j].zval for j in st['atom_species']])
    np.testing.assert_allclose(q, valence - pop.sum(axis=1), atol=1e-8)
    np.testing.assert_allclose(m, pop[:, 0] - pop[:, 1], atol=1e-8)


def test_folding_preserves_charge_and_spin():
    st = util.silicon(displace=0.017)
    big = repeat(st, (2, 1, 1))
    atoms = Atoms('Si4', cell=big['cell'] * Bohr, scaled_positions=big['frac'], pbc=True)
    atoms.calc = LoupDFT(pseudopotentials={'Si': st['species'][0]}, ecut=10 * Hartree, fold=True,
                         smearing=('gaussian', 0.02 * Hartree), charge=0.4, empty_bands=8,
                         fixed_moment=2, scf=TIGHT)
    assert atoms.get_charges().sum() == pytest.approx(0.4, abs=1e-7)
    assert atoms.get_magnetic_moments().sum() == pytest.approx(2, abs=1e-7)
    assert atoms.calc.last['copies'] == 2
    assert atoms.calc.results['nelec'] == pytest.approx(15.6)
    assert atoms.calc.counts['scf'] == 1
    atoms.calc.close()
    out = folding.calculate(big, dict(ecut=10.0, xc='pbe', nspin=2, fixed_moment=2, empty_bands=8,
                                     tot_charge=0.4, smearing='gaussian'), **TIGHT, smearing_width=0.02)
    assert out['nelec'] == pytest.approx(15.6)
    assert out['magnetization'] == pytest.approx(2)
    assert out['energy'] * Hartree == pytest.approx(atoms.get_potential_energy(), abs=1e-6)


@pytest.mark.parametrize('side,z', [('low', 0.23), ('high', 0.77)])
def test_gate_reference_on_selected_side_and_legendre_transform(side, z):
    spin = dict(spinpol=True, fixed_moment=1) if side == 'high' else {}
    atoms = _al(charge=0.025, countercharge_z=z, **spin)
    e = atoms.get_potential_energy()
    calc = atoms.calc
    mu = calc.results['electron_mu']
    assert mu == pytest.approx(-calc.last[f'work_function_{side}'] * Hartree, abs=0.02)
    assert calc.results['charge_per_area'] == pytest.approx(0.025 / atoms.cell.area(2))
    target = {'target_work_function': -mu} if side == 'high' else {'target_fermi': mu}
    calc.set(charge=None, charge_bounds=(-0.01, 0.05), potential_tol=2e-6, **target)
    omega = atoms.get_potential_energy()
    assert calc.results['work_function'] == pytest.approx(-mu, abs=2e-6)
    assert calc.results['charge'] == pytest.approx(0.025, abs=5e-7)
    assert omega == pytest.approx(e - mu * 5.975, abs=1e-6)
    assert omega == calc.results['grand_potential'] == atoms.get_potential_energy(force_consistent=True)
    assert calc.results['helmholtz_free_energy'] == pytest.approx(e, abs=5e-6)
    if spin:
        assert atoms.get_magnetic_moments().sum() == pytest.approx(1, abs=1e-7)
        assert atoms.get_charges().sum() == pytest.approx(calc.results['charge'], abs=1e-7)
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()


def test_grand_potential_force_including_net_force_on_a_charged_slab():
    atoms = _al(charge=0.05, dipole_emaxpos='auto')
    atoms.get_potential_energy()
    calc = atoms.calc
    calc.set(charge=None, target_fermi=calc.results['electron_mu'], charge_bounds=(0.02, 0.08),
             potential_tol=2e-6)
    fz = atoms.get_forces()[:, 2].sum()
    assert abs(fz) > 1e-3  # the counterelectrode is anchored; mean-force subtraction is unphysical
    z0 = atoms.positions[:, 2].copy()
    h = 0.0005
    energies = []
    for d in (-h, h):
        atoms.positions[:, 2] = z0 + d
        energies.append(atoms.get_potential_energy())
        assert calc.last['dipole_emaxpos'] == pytest.approx(0.95)
    assert fz == pytest.approx((energies[0] - energies[1]) / (2 * h), abs=3e-4)


def test_screened_slab_free_energy_is_lower():
    atoms = _al(charge=0.03)
    vacuum = atoms.get_potential_energy()
    atoms.calc.set(solvent_epsilon=3, solvent_zmin=0.68, solvent_zmax=0.73)
    assert atoms.get_potential_energy() < vacuum
    assert atoms.calc.last['e_solvation'] < 0


def test_reject_target_without_space_for_a_vacuum_sample():
    atoms = _al(charge=0.02, countercharge_z=0.949)
    atoms.get_potential_energy()
    atoms.calc.set(charge=None, target_fermi=atoms.calc.results['electron_mu'], charge_bounds=(0.02, 0.04))
    with pytest.raises(RuntimeError, match='vacuum'):
        atoms.get_potential_energy()


def test_failed_target_cannot_publish_trial_state():
    atoms = _al(target_work_function=1000, charge_bounds=(-0.01, 0.01))
    with pytest.raises(RuntimeError, match='bracket'):
        atoms.get_potential_energy()
    assert not atoms.calc.results
    with pytest.raises(RuntimeError, match='no converged'):
        atoms.calc.get_planar_potential()


@pytest.mark.parametrize('options,match', [
    (dict(target_fermi=-4, charge=0), 'charge'),
    (dict(target_fermi=-4, target_work_function=4), 'target'),
    (dict(target_work_function=4, dipole_eamp=0.1), 'field'),
    (dict(target_fermi=-4, dipole_correction=False), 'dipole'),
    (dict(target_fermi=-4, countercharge_z=None), 'countercharge_z'),
    (dict(target_fermi=-4, smearing=None), 'smearing'),
    (dict(target_fermi=-4, charge_bounds=(1, 0)), 'charge_bounds'),
    (dict(target_work_function=np.inf), 'target'),
    (dict(target_fermi=-4, potential_tol=0), 'potential_tol'),
    (dict(target_fermi=-4, potential_maxiter=1.5), 'potential_maxiter'),
    (dict(nbands=0, empty_bands=-1), 'empty_bands'),
    (dict(nbands=10, empty_bands=0), 'empty_bands'),
])
def test_invalid_electrode_inputs(options, match):
    with pytest.raises(ValueError, match=match):
        _al(**options).get_potential_energy()


def test_induced_charge_interval_sign_and_reference_checks():
    zero = _al(countercharge_z=None)
    zero.get_potential_energy()
    zero.calc.close()
    field = _al(dipole_eamp=0.02, countercharge_z=None)
    field.get_potential_energy()
    profile = field.calc.get_planar_potential()
    z = profile['z']
    a, b = 3, len(z) // 2
    delta = (zero.calc.get_planar_potential()['rho'] - profile['rho'])[a:b+1]
    expected = 0.5 * (delta[:-1] + delta[1:]).sum() * z[1] * field.cell.area(2)
    assert abs(expected) > 1e-7
    assert field.calc.get_induced_charge(zero.calc, z[a], z[b]) == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match='zmin'):
        field.calc.get_induced_charge(zero.calc, z[b], z[a])
    field.positions[0, 2] += 0.05
    field.get_potential_energy()
    with pytest.raises(ValueError, match='geometry'):
        field.calc.get_induced_charge(zero.calc, 0, 5)
    with pytest.raises(ValueError, match='zero'):
        field.calc.get_induced_charge(field.calc, 0, 5)
    field.positions[:] = zero.positions
    field.calc.set(dipole_emaxpos=0.94)
    field.get_potential_energy()
    with pytest.raises(ValueError, match='slab boundary'):
        field.calc.get_induced_charge(zero.calc, 0, 5)
