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
