"""A density cutoff of its own (ecut_rho > 4 ecut): the finer density grid ultrasoft and PAW data sets need,
checked with norm-conserving potentials against Quantum ESPRESSO at the same ecutrho."""

import numpy as np
import pytest

from loupdft import qe
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def test_the_default_density_cutoff_is_four_times_the_wavefunction_cutoff_and_less_is_refused():
    st = util.silicon(displace=0.02)
    k, w = util.monkhorst_pack(2, 2, 2)
    out = []
    for extra in ({}, dict(ecut_rho=40.0)):
        with System(ecut=10.0, kpts=k, weights=w, xc="pbe", nbands=8, **extra, **st) as s:
            assert s.get_d("ecut_rho") == 40.0
            out.append((s.fft_dims, s.ng, s.scf(**TIGHT)["energy"]))
    assert out[0][:2] == out[1][:2] and abs(out[0][2] - out[1][2]) < 1e-12
    with pytest.raises(RuntimeError, match="below four times"):
        System(ecut=10.0, ecut_rho=30.0, kpts=k, weights=w, xc="pbe", nbands=8, **st)


CASES = {
    # name: structure, xc, bands, ecut, ecut_rho, mesh, smearing
    "si_pbe_dual10": (lambda: util.silicon(displace=0.03), "pbe_qe", 8, 10.0, 100.0, (2, 2, 2), {}),
    "lif_pbe_core_dual8": (lambda: util.lif(displace=0.03), "pbe_qe", 8, 18.0, 144.0, (2, 2, 2), {}),
    "si_r2scan_free": (lambda: util.silicon(displace=0.03), "r2scan", 8, 10.0, 80.0, (2, 2, 2), {}),
}


@pytest.mark.parametrize("name", ["si_pbe_dual10", "lif_pbe_core_dual8"])
def test_a_finer_density_grid_matches_quantum_espresso(name):
    make, xc, nb, ecut, ecut_rho, mesh, extra = CASES[name]
    st = make()
    k, w = util.monkhorst_pack(*mesh)
    with System(ecut=ecut, ecut_rho=ecut_rho, kpts=k, weights=w, xc=xc, nbands=nb, **st) as s:
        fft = s.fft_dims
        r = s.scf(**TIGHT, **extra)
        assert r["converged"]
        fs = s.forces_and_stress()
    with System(ecut=ecut, kpts=k, weights=w, xc=xc, nbands=nb, **st) as s:
        coarse = s.fft_dims
        r4 = s.scf(**TIGHT, **extra)
    assert all(a > b for a, b in zip(fft, coarse))
    ref = qe.run(cell=st["cell"], species=st["species"], atom_species=st["atom_species"], frac=st["frac"], ecut=ecut,
                 ecut_rho=ecut_rho, kpts=k, weights=w, xc={"pbe_qe": "pbe"}.get(xc, xc), nbnd=nb, fft=fft, forces=True)
    nat = len(st["atom_species"])
    assert tuple(ref["fft"]) == tuple(fft)
    assert abs(r["energy"] - ref["energy"]) < 2e-8 * nat, (r["energy"], ref["energy"])
    mine = fs["forces"] - fs["forces"].mean(0)
    assert np.abs(mine - ref["forces"]).max() < 1e-6
    assert np.abs(fs["stress"] - ref["stress"]).max() < 1e-6
    # the finer grid changes the energy (the XC quadrature): 2e-4 Ha for Si, 6e-3 Ha with the F core charge
    assert 1e-9 < abs(r["energy"] - r4["energy"]) < 2e-2


def test_a_finer_density_grid_with_r2scan_real_wavefunctions_and_restart():
    # no QE reference here (the local build has no Libxc): the forms that rely on the density sphere holding
    # every product of two wavefunctions must still agree with each other on a finer grid
    st = util.triclinic_sio()
    out = {}
    for key, extra in (("real", {}), ("complex", dict(real_gamma=0)), ("gradient", dict(tau_gradient_form=1))):
        with System(ecut=10.0, ecut_rho=70.0, xc="r2scan", nbands=12, **extra, **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"], key
            out[key] = (r["energy"], s.forces_and_stress())
    for key in ("complex", "gradient"):
        assert abs(out[key][0] - out["real"][0]) < 2e-9, key
        assert np.abs(out[key][1]["forces"] - out["real"][1]["forces"]).max() < 2e-7, key
        assert np.abs(out[key][1]["stress"] - out["real"][1]["stress"]).max() < 2e-8, key


def dual_cases():
    box = 10.0
    o2 = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    k, w = util.monkhorst_pack(2, 2, 2, shift=(1, 1, 1))
    return {
        # complex wavefunctions on a shifted mesh; real ones at Gamma with a meta-GGA; two spins
        "si_k_pbe": (util.silicon(displace=0.03), dict(ecut=10.0, ecut_rho=80.0, kpts=k, weights=w, xc="pbe",
                                                       nbands=8), {}),
        "si_k_r2scan": (util.silicon(displace=0.03), dict(ecut=10.0, ecut_rho=120.0, kpts=k, weights=w, xc="r2scan",
                                                          nbands=8), {}),
        "sio_gamma_r2scan": (util.triclinic_sio(), dict(ecut=10.0, ecut_rho=80.0, xc="r2scan", nbands=12), {}),
        "o2_spin": (o2, dict(ecut=16.0, ecut_rho=128.0, xc="pbe", nspin=2, smearing="gaussian", nbands=10),
                    {"smearing_width": 0.005, "start_mag:0": 0.5}),
    }


@pytest.mark.parametrize("name", sorted(dual_cases()))
def test_a_grid_of_their_own_for_the_wavefunctions_leaves_the_calculation_unchanged(name):
    # with a density cutoff above four times the wavefunction cutoff the Hamiltonian's local part and the
    # density of the wavefunctions run on the grid of four times the cutoff (dual_grid, the default)
    st, build, run = dual_cases()[name]
    out = {}
    for dual in (1, 0):
        with System(dual_grid=dual, **build, **st) as s:
            assert s.get_i("dual_grid") == dual
            assert (s.get_i("fft1_wave") < s.get_i("fft1")) == bool(dual)
            r = s.scf(**TIGHT, **run)
            assert r["converged"], (name, dual)
            out[dual] = (r, s.forces_and_stress())
    (r1, f1), (r0, f0) = out[1], out[0]
    assert abs(r1["energy"] - r0["energy"]) < 2e-9, name
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-7, name
    assert np.abs(f1["stress"] - f0["stress"]).max() < 2e-8, name
    assert abs(r1["magnetization"] - r0["magnetization"]) < 1e-6


def test_the_default_cutoff_needs_no_second_grid():
    with System(ecut=10.0, xc="pbe", nbands=12, **util.triclinic_sio()) as s:
        assert s.get_i("dual_grid") == 0 and s.get_i("fft1_wave") == s.get_i("fft1")
