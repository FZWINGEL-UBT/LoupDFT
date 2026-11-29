"""Ultrasoft data sets: augmentation charges, the overlap operator and the screened coupling matrices,
against Quantum ESPRESSO with the same file (Au.pz-rrkjus_aewfc.UPF, shipped with QE: LDA, 11 electrons,
one p and two d projectors, augmentation functions given on the mesh)."""

import numpy as np
import pytest

from loupdft import qe
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def gold(a=7.67, displace=0.0):
    st = dict(cell=util.fcc_primitive(a), species=[util.upf("Au_us")], atom_species=[0], frac=np.zeros((1, 3)))
    if displace:
        st["frac"] = st["frac"] + displace
    return st


def test_the_augmentation_charge_completes_the_electron_count():
    st = gold()
    k, w = util.monkhorst_pack(2, 2, 2)
    with System(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=10, smearing="marzari-vanderbilt",
                **st) as s:
        assert s.get_i("ultrasoft") == 1 and s.get_i("real_gamma") == 0
        r = s.scf(smearing_width=0.02, **TIGHT)
        assert r["converged"]
        rho = s.array("rho", np.float64, (s.nfft,))
        nelec = rho.sum() * s.get_d("volume") / s.nfft
        # the wavefunctions are S-orthonormal: soft charge plus augmentation charge is the electron count
        assert abs(nelec - 11.0) < 1e-9
        assert 0.5 < s.get_d("aug_charge") < 11.0
        # one atom on a site of full symmetry: no force, and an isotropic stress
        f = s.forces()
        assert np.abs(f["forces"]).max() < 1e-7 and np.abs(f["forces_augmentation"]).max() < 1e-7
        sig = s.stress()
        assert np.abs(sig["stress"] - sig["stress"][0, 0] * np.eye(3)).max() < 1e-8
        assert abs(sig["stress_augmentation"][0, 0]) > 1e-4


@pytest.mark.parametrize("precision", ["mixed", "double"])
def test_real_wavefunctions_at_gamma_equal_complex_ones(precision):
    # Au2 at Gamma (29 Nov 2026: energy 1e-14 Ha, forces 1.5e-9 Ha/Bohr, stress 6e-12 Ha/Bohr^3)
    st = dict(cell=5.7525 * np.eye(3), species=[util.upf("Au_us")], atom_species=[0, 0],
              frac=np.array([[0, 0, 0], [0.52, 0.47, 0.5]]))
    k, w = util.monkhorst_pack(1, 1, 1)
    out = {}
    for rg in (1, 0):
        with System(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=18, symmetry=False,
                    smearing="marzari-vanderbilt", real_gamma=rg, precision=precision, **st) as s:
            assert s.get_i("real_gamma") == rg
            r = s.scf(smearing_width=0.02, **TIGHT)
            assert r["converged"]
            out[rg] = (r, s.forces_and_stress())
    (r1, d1), (r0, d0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 1e-10
    assert np.abs(d0["forces"]).max() > 1e-3
    assert np.abs(d1["forces"] - d0["forces"]).max() < 1e-8
    assert np.abs(d1["stress"] - d0["stress"]).max() < 1e-9


@pytest.mark.parametrize("name", ["fcc", "fcc_double"])
def test_ultrasoft_gold_matches_quantum_espresso(name):
    st = gold()
    k, w = util.monkhorst_pack(2, 2, 2)
    ecut, ecut_rho, nb, width = 12.5, 150.0, 10, 0.02
    extra = dict(precision="double") if name.endswith("double") else {}
    with System(ecut=ecut, ecut_rho=ecut_rho, kpts=k, weights=w, xc="lda_pz", nbands=nb,
                smearing="marzari-vanderbilt", **extra, **st) as s:
        fft = s.fft_dims
        r = s.scf(smearing_width=width, **TIGHT)
        assert r["converged"]
        sig = s.stress()["stress"]
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                 ecut_rho=ecut_rho, kpts=k, weights=w, xc="lda_pz", nbnd=nb, fft=fft, forces=True,
                 smearing="marzari-vanderbilt", width=width)
    assert tuple(ref["fft"]) == tuple(fft)
    assert abs(r["energy"] - ref["energy"]) < 1e-7, (r["energy"], ref["energy"], r["energy"] - ref["energy"])
    # QE prints the stress to 1e-8 Ry/Bohr^3
    assert np.abs(ref["stress"]).max() > 1e-5
    assert np.abs(sig - ref["stress"]).max() < 2e-7, (sig, ref["stress"])


def gold_pair(shift=(0.02, 0.03, -0.01)):
    """Two Au atoms in the fcc primitive cell doubled along its first vector, the second one displaced."""
    cell = util.fcc_primitive(7.67)
    cell[0] *= 2.0
    frac = np.array([[0.0, 0.0, 0.0], [0.5 + shift[0], shift[1], shift[2]]])
    return dict(cell=cell, species=[util.upf("Au_us")], atom_species=[0, 0], frac=frac)


def test_ultrasoft_forces_match_quantum_espresso_and_the_energy():
    st = gold_pair()
    k, w = util.monkhorst_pack(1, 2, 2)
    ecut, ecut_rho, nb, width = 12.5, 100.0, 18, 0.02
    build = dict(ecut=ecut, ecut_rho=ecut_rho, kpts=k, weights=w, xc="lda_pz", nbands=nb,
                 smearing="marzari-vanderbilt")

    def run(structure, forces=True, **more):
        with System(**build, **more, **structure) as s:
            r = s.scf(smearing_width=width, **TIGHT)
            assert r["converged"]
            return r, (s.forces_and_stress() if forces else None), s.fft_dims

    r, f, fft = run(st)
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                 ecut_rho=ecut_rho, kpts=k, weights=w, xc="lda_pz", nbnd=nb, fft=fft, forces=True,
                 smearing="marzari-vanderbilt", width=width)
    assert abs(r["energy"] - ref["energy"]) < 2e-7, r["energy"] - ref["energy"]
    mine = f["forces"] - f["forces"].mean(0)
    assert np.abs(ref["forces"]).max() > 1e-3
    assert np.abs(mine - ref["forces"]).max() < 2e-6, np.abs(mine - ref["forces"]).max()
    # every term is there: the augmentation charges carry a force of their own
    assert np.abs(f["forces_augmentation"]).max() > 1e-3
    # and the force is the derivative of the free energy (central difference, error of order h^2)
    h = 0.01
    direction = np.array([0.6, -0.5, 0.62])
    direction /= np.linalg.norm(direction)
    e = []
    for sign in (1, -1):
        moved = gold_pair()
        moved["frac"] = moved["frac"].copy()
        moved["frac"][1] += sign * h * direction @ np.linalg.inv(moved["cell"])
        e.append(run(moved, forces=False)[0]["energy"])
    fd = -(e[0] - e[1]) / (2 * h)
    assert abs(f["forces"][1] @ direction - fd) < 3e-5, (f["forces"][1] @ direction, fd)
    # the stress against QE, and as the derivative of the free energy at a constant set of plane waves
    sig = f["stress"]
    assert np.abs(sig - sig.T).max() < 1e-12
    assert np.abs(sig - ref["stress"]).max() < 2e-7, (sig, ref["stress"])
    assert np.abs(f["stress_augmentation"]).max() > 1e-4
    from loupdft.pyref.ewald import strained
    vol = abs(np.linalg.det(st["cell"]))
    step = 1e-3
    for e in (np.eye(3), np.array([[0.3, 0.5, -0.2], [0.5, -0.4, 0.1], [-0.2, 0.1, 0.6]])):
        energies = []
        for sign in (1, -1):
            moved = dict(st)
            moved["cell"] = strained(st["cell"], sign * step * e)
            energies.append(run(moved, forces=False, basis_cell=st["cell"])[0]["energy"])
        de = (energies[0] - energies[1]) / (2 * step)
        # dE/dh = -Omega sum_ab sigma_ab e_ab
        assert abs(de / vol + (sig * e).sum()) < 2e-6, (de / vol, -(sig * e).sum())


AU_U = {"hubbard_u:0": 0.15, "hubbard_shell:0": "5D"}


@pytest.mark.parametrize("projectors", ["atomic", "ortho-atomic"])
def test_ultrasoft_dft_u_matches_quantum_espresso_and_the_energy(projectors):
    # the Hubbard projectors are S phi (QE's "atomic" ones with the overlap), or S Phi O^{-1/2} with
    # O = Phi^H S Phi over all atomic wavefunctions ("ortho-atomic"); their forces and stress carry the
    # derivative of S (and of O^{-1/2}). 29 Nov 2026, atomic: energy 4e-8 Ha, forces 3e-8 Ha/Bohr, stress
    # 1.3e-8 Ha/Bohr^3, the force against the central difference 1.3e-5 (h = 0.01 Bohr)
    st = gold_pair()
    k, w = util.monkhorst_pack(1, 2, 2)
    build = dict(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=18,
                 smearing="marzari-vanderbilt", hubbard_projectors=projectors, **AU_U)
    extra = {} if projectors == "atomic" else dict(hubbard_projectors=projectors)

    def run(structure, forces=True):
        with System(**build, **structure) as s:
            r = s.scf(smearing_width=0.02, **TIGHT)
            assert r["converged"]
            return r, (s.forces_and_stress() if forces else None), s.fft_dims

    r, f, fft = run(st)
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=12.5,
                 ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbnd=18, fft=fft, forces=True,
                 smearing="marzari-vanderbilt", width=0.02, hubbard={0: ("5d", AU_U["hubbard_u:0"])}, **extra)
    assert abs(r["energy"] - ref["energy"]) < 2e-7, r["energy"] - ref["energy"]
    assert r["e_hubbard"] > 1e-3 and abs(r["e_hubbard"] - ref["e_hubbard"]) < 2e-8
    mine = f["forces"] - f["forces"].mean(0)
    assert np.abs(mine - ref["forces"]).max() < 2e-7, np.abs(mine - ref["forces"]).max()
    assert np.abs(f["stress"] - ref["stress"]).max() < 2e-7, (f["stress"], ref["stress"])
    # the terms of S are there: without them the Hubbard force and stress would be those of phi alone
    assert np.abs(f["forces_hubbard"]).max() > 1e-3 and np.abs(f["stress_hubbard"]).max() > 1e-3
    h = 0.01
    direction = np.array([0.6, -0.5, 0.62])
    direction /= np.linalg.norm(direction)
    e = []
    for sign in (1, -1):
        moved = gold_pair()
        moved["frac"] = moved["frac"].copy()
        moved["frac"][1] += sign * h * direction @ np.linalg.inv(moved["cell"])
        e.append(run(moved, forces=False)[0]["energy"])
    fd = -(e[0] - e[1]) / (2 * h)
    assert abs(f["forces"][1] @ direction - fd) < 3e-5, (f["forces"][1] @ direction, fd)


def test_ultrasoft_dft_u_real_wavefunctions_and_mixed_precision_equal_the_reference():
    # Au2 at Gamma with U: real wavefunctions in mixed precision against complex ones in double precision
    st = dict(cell=5.7525 * np.eye(3), species=[util.upf("Au_us")], atom_species=[0, 0],
              frac=np.array([[0, 0, 0], [0.52, 0.47, 0.5]]))
    k, w = util.monkhorst_pack(1, 1, 1)
    out = {}
    for rg, precision in ((1, "mixed"), (0, "double")):
        with System(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=18, symmetry=False,
                    smearing="marzari-vanderbilt", real_gamma=rg, precision=precision, **AU_U, **st) as s:
            assert s.get_i("real_gamma") == rg
            r = s.scf(smearing_width=0.02, **TIGHT)
            assert r["converged"]
            out[rg] = (r, s.forces_and_stress(), s.hubbard_occupations())
    (r1, d1, n1), (r0, d0, n0) = out[1], out[0]
    assert r1["fp32_iterations"] >= 3 and r0["fp32_iterations"] == 0
    assert abs(r1["energy"] - r0["energy"]) < 1e-9 and abs(r1["e_hubbard"] - r0["e_hubbard"]) < 1e-10
    assert np.abs(n1 - n0).max() < 1e-9
    assert np.abs(d0["forces_hubbard"]).max() > 1e-3
    assert np.abs(d1["forces"] - d0["forces"]).max() < 1e-7
    assert np.abs(d1["stress"] - d0["stress"]).max() < 1e-9


def test_ultrasoft_mixed_precision_tail_matches_double_precision():
    # the mixed tail with the overlap operator against the double-precision solver throughout (a metal: the
    # residuals are weighted by the occupations)
    st = gold_pair()
    k, w = util.monkhorst_pack(1, 2, 2)
    out = {}
    for precision in ("double", "mixed"):
        with System(ecut=12.5, ecut_rho=100.0, kpts=k, weights=w, xc="lda_pz", nbands=18,
                    smearing="marzari-vanderbilt", precision=precision, profile=1, **st) as s:
            r = s.scf(smearing_width=0.02, **TIGHT)
            assert r["converged"]
            out[precision] = (r, s.forces_and_stress(), s.profile())
    (d, fd, pd), (m, fm, pm) = out["double"], out["mixed"]
    assert d["fp32_iterations"] == 0 and m["fp32_iterations"] >= 3
    assert "tail: direct Gram and update" in pm and "tail: direct" not in pd
    assert abs(d["energy"] - m["energy"]) < 1e-9, d["energy"] - m["energy"]
    assert np.abs(fd["forces"]).max() > 1e-3
    assert np.abs(fd["forces"] - fm["forces"]).max() < 1e-7
    assert np.abs(fd["stress"] - fm["stress"]).max() < 1e-9


@pytest.mark.parametrize("name", ["fcc", "pair", "pair_u"])
def test_ultrasoft_with_symmetry_reduced_k_points_equals_the_full_mesh(name):
    # becsum comes from the irreducible wavefunctions; the density, the forces and the stress made from it
    # are completed by the crystal's operations (with U: and the Hubbard occupations)
    st = gold() if name == "fcc" else gold_pair(shift=(0.02, 0.0, 0.0))
    mesh = (4, 4, 4) if name == "fcc" else (2, 4, 4)
    build = dict(ecut=12.5, ecut_rho=100.0, kmesh=mesh, xc="lda_pz", nbands=10 if name == "fcc" else 18,
                 smearing="marzari-vanderbilt", **(AU_U if name.endswith("_u") else {}))
    out = {}
    for sym in (True, False):
        with System(symmetry=sym, **build, **st) as s:
            r = s.scf(smearing_width=0.02, **TIGHT)
            assert r["converged"]
            out[sym] = (r, s.forces_and_stress(), s.nk, s.get_i("nsym"), s.get_d("aug_charge"))
    (r1, f1, nk1, nsym, q1), (r0, f0, nk0, _, q0) = out[True], out[False]
    assert nsym > 1 and nk1 < nk0
    assert abs(r1["energy"] - r0["energy"]) < 5e-9, r1["energy"] - r0["energy"]
    assert abs(q1 - q0) < 1e-7 and q0 > 0.5
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-7
    assert np.abs(f1["stress"] - f0["stress"]).max() < 5e-8
    assert np.abs(f1["stress_augmentation"] - f0["stress_augmentation"]).max() < 5e-8
    if name.startswith("pair"):
        assert np.abs(f0["forces"]).max() > 1e-3
    if name.endswith("_u"):
        assert r0["e_hubbard"] > 1e-3 and abs(r1["e_hubbard"] - r0["e_hubbard"]) < 5e-9
