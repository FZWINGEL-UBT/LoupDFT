"""Channel-streamed FP64 SCF and analytic forces against resident LOBPCG.

Use real UPFs, including Fe PP_CHI 3D, and the same two-rank override as test_multi_gpu.
The default two ranks share a device; this checks redistribution, not physical GPU scaling.
"""

import numpy as np
import pytest
from ase.units import Bohr, Hartree

from loupdft import dispersion
from loupdft._lib import LoupDFTError
from loupdft.calculator import LoupDFT
from loupdft.pyref.upf import read_upf
from loupdft.system import System

import util
from test_dipole import al111_slab
from test_electrode_combinations import G2, TIGHT, _ase
from test_g5_eigensolver import KPTS, WEIGHTS
from test_hubbard import HUB, U, fe2
from test_kwindows import check_forces
from test_planar_charge import DIPOLE, hydrogen


def _snapshot(s, r):
    assert r["converged"], (r["iterations"], r["rho_err"], r["hubbard_err"])
    rho = s.array("rho", np.float64, (s.get_i("nspin"), s.nfft))
    # The global occupations (spin-major) and the independently accumulated real-space
    # density must give the same number of electrons in *each* spin channel.
    _, weights = s.kpoints
    counts = r["occupations"].sum(axis=1).reshape(-1, s.nk) @ weights
    np.testing.assert_allclose(rho.mean(axis=1) * s.get_d("volume"), counts, atol=1e-8, rtol=0)
    assert abs(counts.sum() - r["nelec"]) < 1e-8
    if len(counts) == 2:
        assert abs(counts[0] - counts[1] - r["magnetization"]) < 1e-8
    return r, rho, s.forces()


def _compare(actual, reference):
    r, rho, forces = actual
    ref, density, expected = reference
    assert r["fp32_iterations"] == 0
    assert 0.0 < r["final_residual"] < 1e-6
    assert r["final_orthonormality"] < 1e-9
    assert abs(r["energy"] - ref["energy"]) < 1e-9
    for key in ("e_band", "e_one", "e_local", "e_hartree", "e_xc", "e_ewald", "e_hubbard",
                "e_dipole", "e_countercharge", "smearing_term", "magnetization", "abs_magnetization"):
        assert abs(r[key] - ref[key]) < 1e-7, key
    occupied = ref["occupations"] > 1e-6  # do not require convergence of unoccupied buffer states
    np.testing.assert_allclose(r["eigenvalues"][occupied], ref["eigenvalues"][occupied], atol=1e-7, rtol=0)
    np.testing.assert_allclose(r["occupations"], ref["occupations"], atol=1e-7, rtol=0)
    assert np.abs(rho - density).sum() < 1e-8 * density.sum()
    check_forces(forces, expected)  # total and each separate contribution, in Ha/Bohr


def _check_stream(s, counts):
    assert s.get_i("streamed") and s.get_i("host_wave_bytes") > 0
    layout = s.gpu_layout
    assert layout["split"] == "k"
    assert sorted(rank["count"] for rank in layout["ranks"]) == counts
    if len(counts) > 1:
        assert layout["backend"] not in ("", "single", "none")


def test_uneven_k_shards_share_one_fermi_level_and_spin_hubbard_matrices():
    # Three inequivalent k-points with unequal weights; two spins, no fixed moment.
    # 13 + 13 + 3 bands, and just over one atom's worth of beta columns per tile.
    fe = util.dojo("Fe")
    upf = read_upf(fe)
    assert upf.wfc_l[upf.wfc_label.index("3D")] == 2
    build = dict(fe2(), species=[fe], ecut=20.0, kpts=KPTS, weights=WEIGHTS, nspin=2, nbands=29,
                 xc="pbe", precision="double", smearing="gaussian", hubbard_projectors="atomic", **HUB)
    run = dict(TIGHT, smearing_width=0.05, mix_alpha=0.5, eig_iter=6, **{"start_mag:0": 0.5})
    with System(**build) as s:
        ref = _snapshot(s, s.scf(**run))
        expected = s.hubbard_occupations()
    assert abs(ref[0]["magnetization"]) > 0.1
    assert np.abs(ref[2]["forces_hubbard"]).max() > 1e-5
    assert np.abs(ref[2]["forces_nonlocal"]).max() > 1e-5
    for placement, counts in [({}, [3]), (dict(gpus=G2), [1, 2])]:
        with System(**build, eigensolver="streamed", band_tile=13, projector_tile=upf.nproj + 1,
                    **placement) as s:
            actual = _snapshot(s, s.scf(**run))
            _check_stream(s, counts)
            _compare(actual, ref)
            r = actual[0]
            assert abs(r["fermi"] - ref[0]["fermi"]) < 1e-8
            ns = s.hubbard_occupations()
            assert ns.shape == (2, 2, 5, 5)
            np.testing.assert_allclose(ns, expected, atol=1e-8, rtol=0)
            # Dudarev et al., PRB 57, 1505 (1998): square *after* summing over k/ranks.
            eu = 0.5 * U * np.trace(ns - ns @ ns, axis1=-2, axis2=-1).sum()
            assert abs(eu - r["e_hubbard"]) < 1e-10
            for request in (s.stress, s.forces_and_stress):
                with pytest.raises(LoupDFTError, match="stress|streamed"):
                    request()
            check_forces(s.forces(), actual[2])


def test_charged_sheet_warm_moves_and_force_derivative():
    # Fractional occupation, fixed external plane. Alternate Gamma and the zone
    # boundary on one rank so a warm move also exercises the host-backed channel.
    build = dict(DIPOLE, tot_charge=0.30, smearing="mv", smearing_width=0.018, nbands=9, kmesh=(2, 1, 1))
    run = dict(TIGHT, mix_alpha=0.35)
    with hydrogen(**build) as s:
        ref = _snapshot(s, s.scf(**run))
    with hydrogen(**build, eigensolver="streamed", band_tile=4) as s:
        center = _snapshot(s, s.scf(**run))
        _check_stream(s, [2])
        _compare(center, ref)
        with pytest.raises(LoupDFTError, match="resident wavefunctions"):
            s.tenxc_v7_forces_and_stress(want_stress=False)
        assert abs(center[0]["nelec"] - 1.7) < 1e-10
        assert center[0]["countercharge_side"] == 1
        assert abs(center[0]["electron_mu"] - ref[0]["electron_mu"]) < 1e-8
        # Move relative to the same fixed jump and sheet, then return to the start.
        frac = s.frac.copy()
        dz = 1e-3  # Bohr
        energies = []
        for step in (-dz, dz, 0.0):
            moved = frac.copy()
            moved[1, 2] += step / s.cell[2, 2]
            s.set_positions(moved)
            r = s.scf(**run)
            assert r["converged"] and r["restarted"]
            energies.append(r["energy"])
        assert abs((energies[0] - energies[1]) / (2 * dz) - center[2]["forces"][1, 2]) < 4e-6
        _compare(_snapshot(s, r), center)


@pytest.mark.skipif(not dispersion.available(), reason="the dftd3 package is not installed")
def test_shifted_metal_slab_with_dipole_and_ase_d3():
    # Same small metallic Al(111)+O slab and shifted mesh as test_kwindows. A fixed
    # odd moment gives the two spins different, nonintegral populations (6.5, 5.5).
    st = al111_slab(layers=2, adsorbate="O", lz=28.0)
    atoms = _ase(st, ["Al", "Al", "O"])
    pp = dict(zip(("Al", "O"), st["species"]))
    scf = dict(TIGHT, precision="double", eig_iter=8, mix_alpha=0.3, mix_alpha_mag=0.15,
               mix_ldos=0, mix_kerker_q0=0.5)
    build = dict(pseudopotentials=pp, ecut=12.0 * Hartree, kpts=(2, 2, 1), kshift=(1, 1, 0),
                 symmetry=True, xc="pbe", spinpol=True, fixed_moment=1.0, nbands=17,
                 smearing=("marzari-vanderbilt", 0.015 * Hartree), dipole_correction=True,
                 remove_net_force=False)
    atoms.calc = LoupDFT(**build, scf=scf)
    try:
        e0, f0 = atoms.get_potential_energy(), atoms.get_forces()
        ref = _snapshot(atoms.calc._system, atoms.calc.last)
        assert np.abs(ref[2]["forces_dipole"]).max() > 1e-7
        assert abs(ref[0]["magnetization"] - 1.0) < 1e-8
    finally:
        atoms.calc.close()
    d3 = dispersion.d3(st["cell"], atoms.numbers, st["frac"], "pbe")
    tile = max(read_upf(path).nproj for path in pp.values()) + 1
    atoms.calc = LoupDFT(**build, d3=True, scf=dict(scf, eigensolver="streamed", gpus=G2,
                                                    band_tile=6, projector_tile=tile))
    try:
        energy, forces = atoms.get_potential_energy(), atoms.get_forces()
        s = atoms.calc._system
        _check_stream(s, [1, 1])
        _compare(_snapshot(s, atoms.calc.last), ref)
        for key in ("fermi_up", "fermi_down", "dipole"):
            assert abs(atoms.calc.last[key] - ref[0][key]) < 1e-7, key
        assert abs((energy - e0) / Hartree - d3["energy"]) < 1e-9
        np.testing.assert_allclose((forces - f0) * Bohr / Hartree, d3["forces"], atol=1e-7, rtol=0)
    finally:
        atoms.calc.close()


@pytest.mark.parametrize("options,match", [
    (dict(precision="mixed"), "precision|double"),
    (dict(real_gamma=1), "real_gamma|Gamma"),
    (dict(kmesh=(2, 1, 1), k_window=1), "k_window"),
    (dict(gpus=G2, gpu_split="bands"), "band|k-point"),
    (dict(xc="r2scan"), "meta-GGA|r2scan|PBE"),
    (dict(ecut_rho=48.0), "ecut_rho|density cutoff"),
    (dict(projector_tile=1), "projector_tile"),
    (dict(direct_min=1), "direct_min"),
    (dict(restart_waves=1), "restart_waves"),
])
def test_incompatible_inputs_cannot_silently_run_resident(options, match):
    with pytest.raises((LoupDFTError, ValueError), match=match):
        System(**util.silicon(), ecut=8.0, eigensolver="streamed", **options)


def test_streamed_refuses_paw_and_orthogonalised_hubbard():
    with pytest.raises(LoupDFTError, match="norm-conserving|PAW"):
        System(**dict(util.silicon(), species=[util.jth("Si")]), ecut=12.0, eigensolver="streamed")
    with pytest.raises(LoupDFTError, match="atomic|Hubbard"):
        System(**dict(fe2(), species=[util.dojo("Fe")]), ecut=20.0, eigensolver="streamed",
               hubbard_projectors="ortho-atomic", **HUB)
