"""Gate G6: analytic forces and stress against central finite differences of the SCF free energy
(bound 1e-6 Ha/Bohr and 1e-6 Ha/Bohr^3) and against Quantum ESPRESSO.

Stress is the derivative at a constant set of plane waves, so the finite-difference cells keep the basis of
the unstrained cell (basis_cell).
"""

import numpy as np
import pytest

from loupdft import qe
from loupdft.pyref.ewald import strained
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-13, scf_rtol=1e-10, scf_max_iter=200)


def li2o(displace=0.0):
    frac = np.array([[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]], dtype=float)
    frac[1] += displace * np.array([1.0, -0.5, 0.3])
    return dict(cell=util.fcc_primitive(8.7), species=[util.upf("O"), util.upf("Li")], atom_species=[0, 1, 1], frac=frac)


CASES = {
    # name: (structure, xc, bands, cutoff, k-mesh, extra)
    "si_lda": (lambda: util.silicon(displace=0.03), "lda_pz", 8, 10.0, (2, 2, 2), {}),
    "si_pbe": (lambda: util.silicon(displace=0.03), "pbe_qe", 8, 10.0, (2, 2, 2), {}),
    "lif_pbe_nlcc": (lambda: util.lif(displace=0.03), "pbe_qe", 10, 18.0, (2, 2, 2), {}),
    # PW92, not PZ81: the PZ81 parametrisation jumps by 3e-5 Ha per electron at rs = 1, so the energy of a
    # system with density near 0.24 (Li 1s here) is not differentiable on the grid (measured: steps of
    # 9e-8 Ha as grid points cross rs = 1; see PLAN.md, section 8)
    "li2o_lda": (lambda: li2o(0.02), "lda_pw_qe", 10, 18.0, (2, 2, 2), {}),
    "triclinic_sio_pbe": (lambda: util.triclinic_sio(), "pbe_qe", 14, 10.0, (2, 1, 1), {}),
    "li_metal_smearing": (lambda: dict(cell=util.bcc_primitive(6.5) @ np.array([[1.0, 0.03, 0.0], [0.0, 1.0, 0.02],
                                                                               [0.0, 0.0, 1.04]]),
                                       species=[util.upf("Li")], atom_species=[0], frac=np.zeros((1, 3))),
                          "pbe_qe", 8, 16.0, (3, 3, 3), dict(smearing="gaussian", smearing_width=0.02, mix_alpha=0.5)),
}


def energy(st, xc, nb, ecut, mesh, extra, basis_cell=None):
    k, w = util.monkhorst_pack(*mesh)
    with System(ecut=ecut, kpts=k, weights=w, xc=xc, nbands=nb, basis_cell=basis_cell, **st) as s:
        r = s.scf(**TIGHT, **extra)
        assert r["converged"]
        return r["energy"]


def ground_state(st, xc, nb, ecut, mesh, extra):
    k, w = util.monkhorst_pack(*mesh)
    with System(ecut=ecut, kpts=k, weights=w, xc=xc, nbands=nb, **st) as s:
        r = s.scf(**TIGHT, **extra)
        assert r["converged"]
        fs = s.forces_and_stress()
        fs["volume"] = s.get_d("volume")
        return r, fs


@pytest.mark.parametrize("name", ["si_lda", "si_pbe", "lif_pbe_nlcc", "li2o_lda", "triclinic_sio_pbe"])
def test_forces_match_finite_differences(name):
    make, xc, nb, ecut, mesh, extra = CASES[name]
    st = make()
    _, fs = ground_state(st, xc, nb, ecut, mesh, extra)
    f = fs["forces"]
    rng = np.random.default_rng(3)
    inv = np.linalg.inv(st["cell"])
    h = 2e-3
    for _ in range(2):
        d = rng.standard_normal(f.shape)
        d /= np.abs(d).max()
        plus, minus = dict(st), dict(st)
        plus["frac"] = st["frac"] + h * d @ inv
        minus["frac"] = st["frac"] - h * d @ inv
        de = (energy(plus, xc, nb, ecut, mesh, extra) - energy(minus, xc, nb, ecut, mesh, extra)) / (2 * h)
        assert abs(de + (f * d).sum()) < 1e-6 * np.sqrt(d.size), (de, -(f * d).sum())


@pytest.mark.parametrize("name", ["si_lda", "si_pbe", "lif_pbe_nlcc", "triclinic_sio_pbe", "li_metal_smearing"])
def test_stress_matches_finite_differences_at_constant_basis(name):
    make, xc, nb, ecut, mesh, extra = CASES[name]
    st = make()
    _, fs = ground_state(st, xc, nb, ecut, mesh, extra)
    sig, vol = fs["stress"], fs["volume"]
    assert np.abs(sig - sig.T).max() < 1e-12
    rng = np.random.default_rng(5)
    h = 1e-3
    dirs = [np.eye(3)]
    for _ in range(2):
        e = rng.standard_normal((3, 3))
        dirs.append(0.5 * (e + e.T) / np.abs(e).max())
    for e in dirs:
        plus, minus = dict(st), dict(st)
        plus["cell"] = strained(st["cell"], h * e)
        minus["cell"] = strained(st["cell"], -h * e)
        de = (energy(plus, xc, nb, ecut, mesh, extra, basis_cell=st["cell"]) -
              energy(minus, xc, nb, ecut, mesh, extra, basis_cell=st["cell"])) / (2 * h)
        # dE/dh = sum_ab (dE/d eps_ab) e_ab = -Omega sum_ab sigma_ab e_ab
        assert abs(de / vol + (sig * e).sum()) < 1e-6, (de / vol, -(sig * e).sum())


@pytest.mark.qe
@pytest.mark.skipif(not qe.available(), reason="pw.x not found")
@pytest.mark.parametrize("name", sorted(CASES))
def test_forces_and_stress_match_quantum_espresso(name):
    make, xc, nb, ecut, mesh, extra = CASES[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    r, fs = ground_state(st, xc, nb, ecut, mesh, extra)
    with System(ecut=ecut, kpts=k, weights=w, xc=xc, nbands=nb, **st) as s:
        fft = s.fft_dims
    qe_xc = {"pbe_qe": "pbe", "lda_pw_qe": "lda_pw"}.get(xc, xc)
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                 kpts=k, weights=w, xc=qe_xc, nbnd=nb, fft=fft, forces=True,
                 smearing=extra.get("smearing", "none"), width=extra.get("smearing_width", 0.0))
    nat = len(st["atom_species"])
    assert abs(r["energy"] - ref["energy"]) < 1e-7 * nat
    # QE prints forces to 1e-8 Ry/Bohr and stresses to 1e-8 Ry/Bohr^3. It removes the net force (the grid's
    # egg-box error of the XC term, which the raw analytic derivative carries), so the mean is removed here.
    mine = fs["forces"] - fs["forces"].mean(0)
    assert np.abs(mine - ref["forces"]).max() < 1e-6, np.abs(mine - ref["forces"]).max()
    assert np.abs(fs["stress"] - ref["stress"]).max() < 1e-6, np.abs(fs["stress"] - ref["stress"]).max()


@pytest.mark.parametrize("name", ["lif_k_core", "sio_gamma_r2scan", "lif_hubbard"])
def test_one_request_for_forces_and_stress_equals_two(name):
    # asked for together, the two share the density-sphere fields and the bands' adjoint of each projector set
    lif = util.lif(displace=0.03)
    cases = {
        "lif_k_core": (lif, dict(ecut=18.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe", nbands=10)),
        "sio_gamma_r2scan": (util.triclinic_sio(), dict(ecut=12.0, xc="r2scan", nbands=12)),
        "lif_hubbard": (lif, {"ecut": 18.0, "kmesh": (2, 2, 2), "symmetry": False, "xc": "pbe", "nbands": 10,
                              "hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}),
    }
    st, build = cases[name]
    with System(**build, **st) as s:
        assert s.scf(scf_etol=1e-10, scf_rtol=1e-8)["converged"]
        both = s.forces_and_stress()
        apart = {**s.forces(), **s.stress()}
        assert set(both) == set(apart)
        for key in both:
            assert np.abs(both[key] - apart[key]).max() < 1e-13, key
        assert np.abs(both["forces_nonlocal"]).max() > 1e-4 and np.abs(both["stress_nonlocal"]).max() > 1e-5
        if name == "lif_hubbard":
            assert np.abs(both["forces_hubbard"]).max() > 1e-6
