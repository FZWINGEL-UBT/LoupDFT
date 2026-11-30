"""Direct minimisation of the Kohn-Sham energy over the occupied subspace (ScfOptions::direct_min, the
Grassmann fallback of blueprint Track 4): the same ground state as the density-mixing SCF, after a few SCF
steps (direct_min = 2) and after an SCF that ran out of steps (direct_min = 1); refused where it does not
apply."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)

# (build parameters, structure): complex vectors over k-points; real ones at Gamma (the half sphere) with a
# core correction; a meta-GGA (tau from the vectors) in a low-symmetry cell
CASES = {
    "silicon_k222": (dict(ecut=10.0, kmesh=(2, 2, 2)), lambda: util.silicon(displace=0.05)),
    "lif_gamma_pbe": (dict(ecut=14.0, xc="pbe"), lambda: util.lif(displace=0.03)),
    "sio_gamma_r2scan": (dict(ecut=10.0, xc="r2scan", nbands=12), util.triclinic_sio),
    # DFT+U (F 2p): the occupation matrices and E_U of the vectors themselves; real vectors and k-points
    "lif_gamma_pbe_u": (dict(ecut=14.0, xc="pbe", **{"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}),
                        lambda: util.lif(displace=0.03)),
    "lif_k222_pbe_u": (dict(ecut=14.0, xc="pbe", kmesh=(2, 2, 2), **{"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}),
                       lambda: util.lif(displace=0.03)),
}


def ground_state(build, st, **run):
    with System(**build, **st) as s:
        r = s.scf(**{**TIGHT, **run})
        r["energy_history"] = s.array("energy_history", np.float64, (r["iterations"],))
        f = s.forces_and_stress()
    return r, f


@pytest.mark.parametrize("name", list(CASES))
def test_direct_minimisation_reaches_the_scf_ground_state(name):
    build, make = CASES[name]
    st = make()
    r0, f0 = ground_state(build, st)
    assert r0["converged"] and r0["direct_iterations"] == 0
    r1, f1 = ground_state({**build, "direct_min": 2}, st, direct_min=2)
    assert r1["converged"], name
    assert r1["direct_iterations"] > 0 and r1["iterations"] == r1["direct_iterations"] + 4
    assert abs(r1["energy"] - r0["energy"]) < 2e-9 * len(st["frac"])
    assert np.abs(f1["forces"] - f0["forces"]).max() < 2e-6
    assert np.abs(f1["stress"] - f0["stress"]).max() < 2e-7
    nocc = {"silicon_k222": 4, "lif_gamma_pbe": 5, "sio_gamma_r2scan": 10, "lif_gamma_pbe_u": 5, "lif_k222_pbe_u": 5}[name]
    if name.endswith("_u"):
        assert abs(r0["e_hubbard"]) > 1e-4 and abs(r1["e_hubbard"] - r0["e_hubbard"]) < 1e-8
    assert np.abs(r1["eigenvalues"][:, :nocc] - r0["eigenvalues"][:, :nocc]).max() < 1e-6
    # the energy goes down along the minimisation
    hist = r1["energy_history"][-r1["direct_iterations"]:]
    assert np.all(np.diff(hist) < 1e-10)


def test_direct_minimisation_takes_over_an_scf_that_ran_out_of_steps():
    build, make = CASES["silicon_k222"]
    st = make()
    r0, _ = ground_state(build, st)
    r1, _ = ground_state({**build, "direct_min": 1}, st, direct_min=1, scf_max_iter=3)
    assert r1["converged"] and r1["direct_iterations"] > 0
    assert abs(r1["energy"] - r0["energy"]) < 4e-9
    # an SCF that converges does not start it
    r2, _ = ground_state({**build, "direct_min": 1}, st, direct_min=1)
    assert r2["converged"] and r2["direct_iterations"] == 0
    assert abs(r2["energy"] - r0["energy"]) < 2e-10


def test_direct_minimisation_runs_again_on_the_same_system():
    # the second SCF restarts from the first's state and runs its steps in double precision; the solver's
    # own state must not outlive the vectors the minimisation wrote (a residual of 5e-3 before the fix)
    build, make = CASES["silicon_k222"]
    st = make()
    r0, _ = ground_state(build, st)
    with System(**build, direct_min=2, **st) as s:
        for _ in range(2):
            r = s.scf(**TIGHT, direct_min=2)
            assert r["converged"] and r["direct_iterations"] > 0
            assert abs(r["energy"] - r0["energy"]) < 4e-9
            assert r["eig_residual"] < 1e-6


def test_direct_minimisation_is_refused_with_smearing():
    st = util.silicon()
    with System(ecut=8.0, kmesh=(2, 2, 2), smearing="gaussian", direct_min=2, **st) as s:
        with pytest.raises(RuntimeError, match="direct_min = 2"):
            s.scf(direct_min=2, smearing_width=0.01)
    # direct_min = 1 leaves such a run to the SCF
    with System(ecut=8.0, kmesh=(2, 2, 2), smearing="gaussian", direct_min=1, **st) as s:
        r = s.scf(direct_min=1, smearing_width=0.01, **TIGHT)
        assert r["converged"] and r["direct_iterations"] == 0
