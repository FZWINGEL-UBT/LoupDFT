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
        # one atom on a site of full symmetry: no force; the stress is not built yet
        f = s.forces()
        assert np.abs(f["forces"]).max() < 1e-7 and np.abs(f["forces_augmentation"]).max() < 1e-7
        with pytest.raises(RuntimeError, match="not built yet"):
            s.stress()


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
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                 ecut_rho=ecut_rho, kpts=k, weights=w, xc="lda_pz", nbnd=nb, fft=fft, forces=False,
                 smearing="marzari-vanderbilt", width=width)
    assert tuple(ref["fft"]) == tuple(fft)
    assert abs(r["energy"] - ref["energy"]) < 1e-7, (r["energy"], ref["energy"], r["energy"] - ref["energy"])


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

    def run(structure, forces=True):
        with System(**build, **structure) as s:
            r = s.scf(smearing_width=width, **TIGHT)
            assert r["converged"]
            return r, (s.forces() if forces else None), s.fft_dims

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
