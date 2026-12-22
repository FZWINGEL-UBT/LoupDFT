"""Finite-difference gates for external counterplanes and the planar dielectric (atomic units)."""

import numpy as np
import pytest

from loupdft._lib import LoupDFTError
from loupdft.system import System

import util


DIPOLE = dict(dipole_correction=True, countercharge_z=0.78, dipole_emaxpos=0.95)
CUTOFF = dict(coulomb_truncation="2d", countercharge_z=0.72)
SOLVENT = dict(DIPOLE, solvent_epsilon=3.0, solvent_zmin=0.55, solvent_zmax=0.71)


def hydrogen(**kw):
    return System(cell=np.diag([8., 8., 32.]), species=[util.dojo("H")], atom_species=[0, 0],
                  frac=[[.5, .5, .48], [.5, .5, .525]], ecut=10., precision="double", **kw)


@pytest.mark.parametrize("charge", [1, -1], ids=["hydronium", "perchlorate"])
def test_periodic_ions_and_background(charge):
    if charge > 0:
        elements, expected = ["O", "H"], 8
        # The threefold axis along [111] makes the molecule's C3v operations
        # exact symmetries of both the cubic cell and the real-space grid.
        ligands = 2.17 * np.eye(3) - .42
    else:
        elements, expected = ["Cl", "O"], 32
        ligands = 1.6 * np.array([[1, 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1]])
    frac = .5 + np.vstack(([0., 0., 0.], ligands)) / 15.
    with System(cell=15. * np.eye(3), species=[util.dojo(e) for e in elements],
                atom_species=[0] + [1] * len(ligands), frac=frac, ecut=18.,
                tot_charge=charge, smearing="none", empty_bands=4) as s:
        ne = s.get_d("nelec")
        assert ne == pytest.approx(expected)
        assert s.get_d("zval:0") + len(ligands) * s.get_d("zval:1") - ne == pytest.approx(charge)
        assert s.get_i("countercharge_side") == 0
        result = s.scf(scf_etol=1e-10, scf_rtol=1e-8, mix_alpha=.4, scf_max_iter=150)
        assert result["converged"] and np.isfinite(result["energy"])
        with pytest.raises(LoupDFTError, match="stress.*net charge"):
            s.tenxc_v7_forces_and_stress()
        bands = np.arange(s.get_i("nbands"))[None, :]
        np.testing.assert_array_equal(result["occupations"], 2. * (bands < expected // 2))
        density = s.array("rho", np.float64, s.fft_dims)
        assert density.mean() * s.get_d("volume") == pytest.approx(expected, abs=1e-7)
        # Compare unsymmetrised forces: permutation of the cubic axes for H3O+,
        # and a common radial force on the four equivalent oxygens for ClO4-.
        f = s.forces()["forces"]
        assert np.isfinite(f).all() and np.linalg.norm(f[1]) > 1e-6
        if charge > 0:
            np.testing.assert_allclose(f[0], f[0, 0], atol=3e-6)
            for i in range(3):
                np.testing.assert_allclose(f[i + 1], np.roll(f[1], i), atol=3e-6)
            assert f[1, 1] == pytest.approx(f[1, 2], abs=3e-6)
        else:
            np.testing.assert_allclose(f[0], 0., atol=3e-6)
            np.testing.assert_allclose(f[1:] * np.sign(ligands), f[1, 0], atol=3e-6)
        # A uniform compensator only changes G=0; verify that neither V_H nor E_H sees it.
        rho = np.zeros(s.ng, dtype=complex)
        rho[1] = .0002
        raw = s.op("hartree", rho, np.float64, (2 * s.ng + 1,))
        rho[0] = charge / s.get_d("volume")
        np.testing.assert_array_equal(s.op("hartree", rho, np.float64, raw.shape), raw)


@pytest.mark.parametrize("bc", [{}, DIPOLE, CUTOFF, SOLVENT], ids=["periodic", "sheet", "2d", "dielectric"])
def test_charge_and_force_derivatives(bc):
    # Fractional holes in both channels away from a band edge. dF/dN at fixed moment
    # uses both spin chemical potentials, not just the more populated spin.
    opts = dict(bc, empty_bands=4, smearing="mv", smearing_width=.018, nspin=2, fixed_moment=.07)
    q = .30
    tight = dict(scf_etol=1e-12, scf_rtol=2e-10, scf_max_iter=180, mix_alpha=.35)

    def solve(s):
        r = s.scf(**tight)
        assert r["converged"]
        return r["energy"]

    with hydrogen(**opts, tot_charge=q) as s:
        solve(s)
        assert s.get_d("nelec") == pytest.approx(2 - q)
        assert s.get_d("magnetization") == pytest.approx(.07, abs=1e-8)
        assert s.get_i("nbands") == 5
        rho = s.array("rho", np.float64, (2, *s.fft_dims))
        np.testing.assert_allclose(rho.mean(axis=(1, 2, 3)) * s.get_d("volume"), [.885, .815], atol=1e-8)
        mu = s.get_d("electron_mu")
        if bc:
            assert s.get_d("countercharge_z") == bc["countercharge_z"]
            mu_spin = .5 * (s.get_d("fermi_up") + s.get_d("fermi_down"))
            assert mu == pytest.approx(mu_spin - s.get_d("v_reference"))
            if "solvent_epsilon" in bc:
                assert s.get_d("e_solvation") < 0
        f = s.forces()["forces"]
        with pytest.raises((LoupDFTError, ValueError), match="stress"):
            s.stress()
        # Translating the charged slab relative to a fixed high sheet is NOT a symmetry.
        if bc and "solvent_epsilon" not in bc:
            assert f[:, 2].sum() == pytest.approx(2 * np.pi * q**2 / 64., abs=3e-5)
        initial = s.frac.copy()
        dz = .001
        energies = []
        for step in (-dz, dz):
            frac = initial.copy()
            frac[1, 2] += step / 32.
            s.set_positions(frac)
            energies.append(solve(s))
        assert f[1, 2] == pytest.approx((energies[0] - energies[1]) / (2 * dz), abs=4e-6)

    dq = 2e-4
    energies = []
    for charge in (q - dq, q + dq):
        with hydrogen(**opts, tot_charge=charge) as s:
            energies.append(solve(s))
    assert mu == pytest.approx((energies[0] - energies[1]) / (2 * dq), abs=5e-6)


def test_negative_charge_and_sheet_self_energy():
    # Moving the plane farther away adds the energy of the extra vacuum capacitor gap.
    q = -.03
    energies = []
    for z in (.74, .79):
        # Half-filled 1s rather than a full molecular shell plus an unbound electron.
        with System(cell=np.diag([8., 8., 32.]), species=[util.dojo("H")], atom_species=[0],
                    frac=[[.5, .5, .5]], ecut=10., precision="double", tot_charge=q,
                    dipole_correction=True, countercharge_z=z, smearing="fd",
                    smearing_width=.005, empty_bands=5) as s:
            r = s.scf(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=180)
            assert r["converged"]
            assert s.get_d("nelec") == pytest.approx(1.03)
            energies.append(r["energy"])
    assert energies[1] - energies[0] == pytest.approx(2 * np.pi * q**2 / 64. * 32. * .05, abs=1e-5)


@pytest.mark.parametrize("sheet", [.19, .81])
def test_longitudinal_dielectric_voltage_drop(sheet):
    # Frozen compact density: the sheet and remaining slab charge form a
    # capacitor. The change in electron potential across the dielectric is
    # 4*pi*q/A * (1/epsilon - 1) * thickness, with the sign set by the side.
    q = .25
    lo, hi = (.23, .29) if sheet < .5 else (.71, .77)
    voltages = []
    for eps in (1., 4.):
        with hydrogen(tot_charge=q, dipole_correction=True, countercharge_z=sheet,
                      solvent_epsilon=eps, solvent_zmin=lo, solvent_zmax=hi) as s:
            sign = 1 if sheet > .5 else -1
            assert s.get_i("countercharge_side") == sign
            nz = s.fft_dims[-1]
            rho = np.zeros(s.fft_dims)
            rho[:, :, nz // 2] = (2. - q) * nz / s.get_d("volume")
            v = s.op("elstat_planar", rho, np.float64, (2, nz))[0]
            voltages.append(v[int(.84 * nz)] - v[int(.16 * nz)])
    expected = sign * 4 * np.pi * q / 64. * (1 / 4. - 1.) * (hi - lo) * 32.
    assert voltages[1] - voltages[0] == pytest.approx(expected, abs=1e-10)


def test_counterplane_respects_paw_augmentation_radius():
    # The Au JTH augmentation radius is 2.5 Bohr, larger than the minimum NC clearance.
    with pytest.raises(LoupDFTError, match="augmentation sphere"):
        System(cell=np.diag([8., 8., 24.]), species=[util.jth("Au")], atom_species=[0],
               frac=[[.5, .5, .5]], ecut=8., ecut_rho=40., dipole_correction=True,
               countercharge_z=.5 + 2.1 / 24., tot_charge=.15, smearing="mv")


@pytest.mark.parametrize("params,match", [
    (dict(tot_charge=2.), "electron"), (dict(tot_charge=float("nan")), "tot_charge"),
    (dict(empty_bands=3, nbands=5), "empty_bands"), (dict(empty_bands=-1), "empty_bands"),
    (dict(countercharge_z=.7), "countercharge_z"),
    (dict(DIPOLE, countercharge_z=.50), "countercharge_z"),
    (dict(DIPOLE, countercharge_z=.98), "jump"),
    (dict(CUTOFF, countercharge_z=.005), "span"),
    (dict(SOLVENT, solvent_zmin=.51), "solvent"),
    (dict(solvent_epsilon=4.), "solvent"),
])
def test_charge_contracts(params, match):
    with pytest.raises((LoupDFTError, ValueError), match=match):
        hydrogen(**params)
