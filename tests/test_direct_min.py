"""Direct minimisation of the Kohn-Sham energy over the occupied subspace (ScfOptions::direct_min, the
Grassmann fallback of blueprint Track 4): the same ground state as the density-mixing SCF, after a few SCF
steps (direct_min = 2) and after an SCF that ran out of steps (direct_min = 1); refused where it does not
apply."""

import numpy as np
import pytest

from loupdft.system import System

import test_paw
import test_paw_mgga
import test_ultrasoft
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


def aluminium4(displace=0.04):
    """Conventional fcc aluminium (4 atoms), one atom displaced: a metal with forces and a full stress."""
    a = 7.63
    frac = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], float)
    frac[1] += [displace, -0.5 * displace, 0.3 * displace]
    cell = np.diag([a, a * 1.02, a * 0.99])
    return dict(cell=cell, species=[util.dojo("Al")], atom_species=[0, 0, 0, 0], frac=frac)


SMEARED = {"gaussian": 0.02, "marzari-vanderbilt": 0.02, "fermi-dirac": 0.01}
ENSEMBLE = dict(scf_rtol=1e-7)


@pytest.mark.parametrize("smearing", list(SMEARED))
def test_ensemble_direct_minimisation_reaches_the_scf_free_energy(smearing):
    """With a smearing the minimisation runs over the bands and an auxiliary subspace Hamiltonian (Freysoldt,
    Boeck and Neugebauer): the SCF's free energy, forces, stress and Fermi level."""
    st = aluminium4()
    build = dict(ecut=10.0, kmesh=(2, 2, 2), smearing=smearing, nbands=12)
    run = dict(smearing_width=SMEARED[smearing])
    r0, f0 = ground_state(build, st, **run)
    assert r0["converged"] and r0["direct_iterations"] == 0
    # (to a density error of 1e-7: the band gradient levels off at about 2e-7, which leaves 1e-8; 1 Dec 2026)
    r1, f1 = ground_state({**build, "direct_min": 2}, st, direct_min=2, **run, **ENSEMBLE)
    assert r1["converged"], smearing
    assert r1["direct_iterations"] > 0
    assert abs(r1["energy"] - r0["energy"]) < 2e-9 * len(st["frac"])
    assert abs(r1["fermi"] - r0["fermi"]) < 1e-6
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-5
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-6
    hist = r1["energy_history"][-r1["direct_iterations"]:]
    assert np.all(np.diff(hist[:-1]) < 1e-10)


def test_ensemble_direct_minimisation_spin_polarised_fixed_moment():
    st = aluminium4()
    build = dict(ecut=10.0, kmesh=(2, 2, 2), smearing="gaussian", nbands=12, nspin=2, fixed_moment=1.0)
    run = dict(smearing_width=0.02, fixed_moment=1.0)
    r0, f0 = ground_state(build, st, **run)
    assert r0["converged"]
    r1, f1 = ground_state({**build, "direct_min": 2}, st, direct_min=2, **run, **ENSEMBLE)
    assert r1["converged"] and r1["direct_iterations"] > 0
    assert abs(r1["energy"] - r0["energy"]) < 1e-8
    assert abs(r1["magnetization"] - 1.0) < 1e-6
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-5


# Ultrasoft and PAW data sets (the ensemble path, S-orthonormal bands): fixed occupations on PAW Si2 with PBE
# (slow: |G| falls tenfold per 100 iterations) and with r2SCAN, a smearing on the ultrasoft gold pair. r2SCAN on
# PAW needs alpha regularised below 0 (xc_tau_alpha_reg: the grid's rho carries the compensation charge, its tau
# does not); without it the minimisation stalled at |G| = 2e-4 and the SCF diverged (1 Dec 2026). The r2SCAN case
# keeps the cores' tau (the default; 280 iterations, Si's core tau unresolved at 60 Ha). Without it the
# minimisation takes 156 iterations, but the reference SCF is fragile: 68 steps on the PC, LOBPCG lost the
# rank of its block on murphy. (Spin-polarised PAW Fe2 with a Gaussian of 0.05 Ha is not here: the bands' steps
# stay at 0.001 to 0.08, the spin response of the d states unpreconditioned, and 400 iterations leave a density
# error of 3.5e-5; 1 Dec 2026.)
OVERLAP = {
    "si2_paw_pbe": (lambda: test_paw.si2(),
                    dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2), xc="pbe"), dict(direct_min_iter=500)),
    "si2_paw_r2scan": (lambda: test_paw.si2(),
                       dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2), xc="r2scan"),
                       dict(direct_min_iter=800)),
    "au2_us_mv": (lambda: test_ultrasoft.gold_pair(),
                  dict(ecut=12.5, ecut_rho=100.0, nbands=18, smearing="marzari-vanderbilt", kmesh=(1, 2, 2)),
                  dict(smearing_width=0.02, mix_alpha=0.5)),
    # spin-polarised PAW: the moment moves through eta (400 iterations left 3.5e-5 before eta's part was
    # conjugated, 171 to converge after; 1 Dec 2026)
    "fe2_paw_spin": (test_paw_mgga.fe2,
                     dict(ecut=15.0, ecut_rho=60.0, nbands=24, nspin=2, smearing="gaussian", kmesh=(2, 2, 2)),
                     dict(smearing_width=0.05, mix_alpha=0.5, direct_min_iter=400, **{"start_mag:0": 0.5})),
}


@pytest.mark.parametrize("name", list(OVERLAP))
def test_direct_minimisation_with_an_overlap_reaches_the_scf_ground_state(name):
    make, build, run = OVERLAP[name]
    st = make()
    r0, f0 = ground_state(build, st, **run)
    assert r0["converged"] and r0["direct_iterations"] == 0
    r1, f1 = ground_state({**build, "direct_min": 2}, st, direct_min=2, **run, **ENSEMBLE)
    assert r1["converged"], name
    assert r1["direct_iterations"] > 0
    assert abs(r1["energy"] - r0["energy"]) < 1e-8 * len(st["frac"])
    assert np.abs(f1["forces"] - f0["forces"]).max() < 1e-5
    assert np.abs(f1["stress"] - f0["stress"]).max() < 1e-6
    if "nspin" in build:
        assert abs(r1["magnetization"] - r0["magnetization"]) < 1e-5
    hist = r1["energy_history"][-r1["direct_iterations"]:]
    assert np.all(np.diff(hist[:-1]) < 1e-9)
