"""Extended-Lagrangian propagation of the density along a path of geometries (restart_xl, restart_xl_steps):
the dissipative XL-BOMD of Niklasson et al. (2009) in ScfDriver::before_move / after_move."""

import numpy as np
import pytest
from ase.units import Hartree

from loupdft import LoupDFTError
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def case(name):
    """(structure, build parameters, SCF parameters)"""
    if name == "si_k":
        return util.silicon(displace=0.02), dict(ecut=10.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe", nbands=8), {}
    if name == "sio_gamma":  # real wavefunctions on the half sphere
        return util.triclinic_sio(), dict(ecut=10.0, xc="pbe", nbands=12), {}
    from test_restart import li_fe_cases
    return li_fe_cases()["fe2_spin"]  # two spins and a smearing


def path(st, t):
    # a smooth motion with a period of about 60 frames: a dynamics of 1 to 2 fs steps
    rng = np.random.default_rng(5)
    d = rng.normal(0.0, 1.0, st["frac"].shape)
    d /= np.abs(d).max()
    return st["frac"] + 0.01 * np.sin(0.1 * t) * d + 0.004 * np.sin(0.23 * t + 0.3) * d[::-1]


def along(st, build, nframe, run=None, **scf):
    scf = {**(run or {}), **scf}
    rows = []
    with System(**build, **st) as s:
        for t in range(nframe):
            if t:
                s.set_positions(path(st, t))
            r = s.scf(**scf)
            rows.append(dict(energy=r["energy"], forces=s.forces()["forces"], iterations=r["iterations"],
                             propagated=r["xl_propagated"], accepted=r["xl_accepted"], converged=r["converged"],
                             reset=r["xl_reset"], first=r["rho_err_first"], waves=r["waves_extrapolated"],
                             magnetization=r["magnetization"]))
    return rows


@pytest.mark.parametrize("name", ["si_k", "sio_gamma", "fe2_spin"])
def test_a_propagated_start_reaches_the_same_states(name):
    st, build, run = case(name)
    ref = along(st, build, 9, run, **TIGHT)
    xl = along(st, build, 9, run, restart_xl=3, **TIGHT)
    # the first K + 1 = 4 geometries fill the history; the later ones start from the propagated density
    assert [r["propagated"] for r in xl] == [False] * 4 + [True] * 5
    for a, b in zip(ref, xl):
        assert b["converged"] and not b["accepted"]
        assert abs(a["energy"] - b["energy"]) < 5e-9 and abs(a["magnetization"] - b["magnetization"]) < 1e-5
        assert np.abs(a["forces"] - b["forces"]).max() < 2e-6


@pytest.mark.filterwarnings("ignore:the SCF did not converge")  # (the capped comparison runs)
@pytest.mark.parametrize("name, steps, de_max, df_max, vs_cap",
                         [("si_k", 2, 5e-8, 1e-4, 0.05), ("sio_gamma", 4, 2e-8, 5e-4, None)])
def test_a_step_budget_follows_the_tight_states(name, steps, de_max, df_max, vs_cap):
    # The SiO cell takes 10 to 12 steps to the tight tolerances from a restart (Si2 8 to 9): with two
    # steps a geometry its forces were 2e-3 Ha/Bohr off (stable, not growing), with four 1e-4.
    st, build, _ = case(name)
    n = 20
    ref = along(st, build, n, **TIGHT)
    xl = along(st, build, n, restart_xl=5, restart_xl_steps=steps, **TIGHT)
    cap = along(st, build, n, scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=steps)
    tail = range(6, n)  # propagated, `steps` steps each
    assert all(xl[t]["propagated"] and xl[t]["accepted"] and xl[t]["iterations"] == steps for t in tail)
    assert not any(r["reset"] for r in xl)
    # with a step budget the wavefunctions are extrapolated too (restart_waves=-1), from the third geometry
    assert [r["waves"] for r in xl] == [False] * 2 + [True] * (n - 2)
    assert not any(r["waves"] for r in ref)
    de = max(abs(xl[t]["energy"] - ref[t]["energy"]) for t in tail)
    df = max(np.abs(xl[t]["forces"] - ref[t]["forces"]).max() for t in tail)
    de_cap = max(abs(cap[t]["energy"] - ref[t]["energy"]) for t in tail)
    # the energy is second order in the density's error (Si2: 2e-9 Ha, forces 2e-5 Ha/Bohr); two steps from
    # the extrapolated start, without the propagation, leave 3e-4 Ha (four on the SiO cell 4e-9: there the
    # difference shows along a trajectory, as drift, not in a prescribed path's single frames)
    assert de < de_max and df < df_max, (de, df)
    if vs_cap:
        assert de < vs_cap * de_cap, (de, de_cap)
    # no growth along the path
    late = max(abs(xl[t]["energy"] - ref[t]["energy"]) for t in range(n - 5, n))
    assert late < 3 * max(abs(xl[t]["energy"] - ref[t]["energy"]) for t in range(6, n - 5)) + 1e-10


def test_one_step_a_geometry_stays_stable():
    # the propagation takes the mixed density of the step (the raw output of one solve over-responds)
    st, build, _ = case("si_k")
    n = 16
    ref = along(st, build, n, **TIGHT)
    xl = along(st, build, n, restart_xl=5, restart_xl_steps=1, **TIGHT)
    assert all(xl[t]["iterations"] == 1 and xl[t]["accepted"] for t in range(6, n))
    assert max(abs(xl[t]["energy"] - ref[t]["energy"]) for t in range(6, n)) < 1e-7


def test_single_precision_steps_of_a_budget():
    # restart_xl_fp32 = 1: the steps before the last in single precision, the last in double (as accurate as
    # all in double: Si2 2e-10 Ha with three steps); 2: all in single precision, the state promoted after
    # it (the energy of single-precision eigenvectors, 4e-7 Ha off; the forces as accurate)
    st, build, _ = case("si_k")
    n = 14
    ref = along(st, build, n, **TIGHT)
    tail = range(6, n)
    for fp, de_max in ((1, 2e-9), (2, 2e-6)):
        xl = along(st, build, n, restart_xl=5, restart_xl_steps=3, restart_xl_fp32=fp, **TIGHT)
        assert all(xl[t]["accepted"] and xl[t]["iterations"] == 3 for t in tail)
        assert all(xl[t]["waves"] == (fp == 1) for t in tail)  # (not with all steps in single precision)
        de = max(abs(xl[t]["energy"] - ref[t]["energy"]) for t in tail)
        df = max(np.abs(xl[t]["forces"] - ref[t]["forces"]).max() for t in tail)
        assert de < de_max and df < 2e-5, (fp, de, df)


@pytest.mark.parametrize("name, steps", [("si_k", 3), ("sio_gamma", 4)])
def test_rmm_diis_steps_of_a_budget(name, steps):
    # restart_xl_rmm: the single-precision steps before the last by RMM-DIIS instead of LOBPCG; the last step
    # in double precision makes the state as accurate (complex wavefunctions on Si2, real ones on SiO)
    st, build, _ = case(name)
    n = 14
    ref = along(st, build, n, **TIGHT)
    tail = range(6, n)
    xl = along(st, build, n, restart_xl=5, restart_xl_steps=steps, restart_xl_fp32=1, restart_xl_rmm=3, **TIGHT)
    lob = along(st, build, n, restart_xl=5, restart_xl_steps=steps, restart_xl_fp32=1, restart_xl_rmm=0, **TIGHT)
    assert all(xl[t]["accepted"] and xl[t]["iterations"] == steps for t in tail)
    assert not any(r["reset"] for r in xl)
    de = max(abs(xl[t]["energy"] - ref[t]["energy"]) for t in tail)
    df = max(np.abs(xl[t]["forces"] - ref[t]["forces"]).max() for t in tail)
    de_lob = max(abs(lob[t]["energy"] - ref[t]["energy"]) for t in tail)
    df_lob = max(np.abs(lob[t]["forces"] - ref[t]["forces"]).max() for t in tail)
    assert de < max(2e-9, 3 * de_lob) and df < max(5e-5, 3 * df_lob), (de, df, de_lob, df_lob)


def test_rmm_diis_is_not_used_without_a_double_precision_last_step():
    # restart_xl_fp32 = 2: no extrapolated wavefunctions and no double-precision step to search along the
    # empty bands (RMM-DIIS in every step heated Si64 NVE to 5700 K), so the budget stays LOBPCG
    st, build, _ = case("si_k")
    n = 9
    rmm = along(st, build, n, restart_xl=5, restart_xl_steps=3, restart_xl_fp32=2, restart_xl_rmm=2, **TIGHT)
    lob = along(st, build, n, restart_xl=5, restart_xl_steps=3, restart_xl_fp32=2, restart_xl_rmm=0, **TIGHT)
    assert rmm[-1]["accepted"]
    # (the same run twice differs by up to 4e-15 Ha)
    assert max(abs(a["energy"] - b["energy"]) for a, b in zip(rmm, lob)) < 1e-12


def test_a_budget_evaluates_the_energy_of_its_last_step_only():
    # the single-precision steps before the last have no convergence test: their output density's energy
    # terms are not evaluated (NaN in the history); the last step's is the state's energy
    st, build, _ = case("si_k")
    with System(**build, **st) as s:
        for t in range(9):
            if t:
                s.set_positions(path(st, t))
            r = s.scf(restart_xl=5, restart_xl_steps=3, restart_xl_fp32=1, **TIGHT)
        h = s.array("energy_history", np.float64, (r["iterations"],))
    assert r["xl_propagated"] and r["xl_accepted"] and r["iterations"] == 3
    assert np.isnan(h[:2]).all() and h[2] == r["energy"] and np.isfinite(r["energy"])


@pytest.mark.parametrize("name", ["si_k", "sio_gamma"])
def test_the_forces_of_an_accepted_state_take_single_precision_projector_products(name):
    # restart_xl_forces_fp32 (-1: on with single-precision budget steps): the non-local term's products in
    # single precision, a millionth of the term; the budgeted state itself is 1e-5 Ha/Bohr off
    st, build, _ = case(name)
    with System(**build, **st) as s:
        for t in range(9):
            if t:
                s.set_positions(path(st, t))
            r = s.scf(restart_xl=5, restart_xl_steps=3, restart_xl_fp32=1, **TIGHT)
        f1 = s.forces()
        s.set(restart_xl_forces_fp32=0)
        f0 = s.forces()
    assert r["xl_accepted"]
    d = np.abs(f1["forces_nonlocal"] - f0["forces_nonlocal"]).max()
    assert 0.0 < d < 1e-6 * max(1.0, np.abs(f0["forces_nonlocal"]).max()), d
    assert np.array_equal(f1["forces_local"], f0["forces_local"])


@pytest.mark.parametrize("name, fp", [("si_k", 1), ("sio_gamma", 1), ("si_k", 0)])
def test_a_budget_applies_h_to_the_moved_wavefunctions_in_single_precision(name, fp):
    # restart_xl_h_fp32 = 1: the full H X at the start of a budget's double-precision steps in single
    # precision (with restart_xl_fp32 = 0 the first step's, after the move); its rounding, about 1e-7 |H x|,
    # is far below the error of the accepted state
    st, build, _ = case(name)
    n = 14
    ref = along(st, build, n, **TIGHT)
    tail = range(6, n)
    runs, err = {}, {}
    for h in (0, 1):
        xl = along(st, build, n, restart_xl=5, restart_xl_steps=3, restart_xl_fp32=fp, restart_xl_h_fp32=h, **TIGHT)
        assert all(xl[t]["accepted"] and xl[t]["iterations"] == 3 for t in tail)
        runs[h] = xl
        err[h] = (max(abs(xl[t]["energy"] - ref[t]["energy"]) for t in tail),
                  max(np.abs(xl[t]["forces"] - ref[t]["forces"]).max() for t in tail))
    assert any(abs(a["energy"] - b["energy"]) > 1e-13 for a, b in zip(runs[0][6:], runs[1][6:]))  # (it is used)
    assert err[1][0] < max(2e-9, 3 * err[0][0]) and err[1][1] < max(2e-5, 3 * err[0][1]), err


def test_a_start_too_far_off_converges_and_starts_the_history_again():
    # restart_xl_reset below every propagated start's first density error: each propagated geometry
    # converges instead, and the next K start from the extrapolation while the history fills again
    st, build, _ = case("si_k")
    n = 13
    ref = along(st, build, n, **TIGHT)
    xl = along(st, build, n, restart_xl=3, restart_xl_steps=2, restart_xl_reset=1e-12, **TIGHT)
    pattern = [False] * 4 + [True, False, False, False] * 2 + [True]
    assert [r["propagated"] for r in xl] == pattern and [r["reset"] for r in xl] == pattern
    for a, b in zip(ref, xl):
        assert b["converged"] and not b["accepted"]
        assert abs(a["energy"] - b["energy"]) < 5e-9 and np.abs(a["forces"] - b["forces"]).max() < 2e-6
    # the default threshold is far above a propagated start's first density error
    xl = along(st, build, n, restart_xl=3, restart_xl_steps=2, **TIGHT)
    # (Si2: the propagated starts' first density errors 4e-5 to 3e-4; 1.2e-3 the most on the gated cells)
    assert not any(r["reset"] for r in xl) and max(r["first"] for r in xl[4:]) < 1e-3


def test_the_order_is_checked():
    st, build, _ = case("si_k")
    with System(**build, **st) as s:
        for bad in (1, 2, 8):
            with pytest.raises(LoupDFTError, match="restart_xl"):
                s.set(restart_xl=bad)
        s.set(restart_xl=0)
        s.set(restart_xl=7)
        with pytest.raises(LoupDFTError, match="restart_xl_fp32"):
            s.set(restart_xl_fp32=3)
        s.set(restart_xl_fp32=2)
        for key, bad, good in (("restart_xl_rmm", 5, 4), ("restart_xl_forces_fp32", 2, -1), ("restart_xl_eig", -1, 2),
                               ("restart_xl_eig_last", -1, 0), ("restart_xl_h_fp32", 2, -1)):
            with pytest.raises(LoupDFTError, match=key):
                s.set(**{key: bad})
            s.set(**{key: good})


def test_the_ase_calculator_accepts_the_budgeted_states():
    from ase import Atoms
    from loupdft.calculator import LoupDFT

    st, _, _ = case("si_k")
    calc = LoupDFT(pseudopotentials={"Si": util.upf("Si")}, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe", nbands=8,
                   symmetry=False, scf=dict(restart_xl=3, restart_xl_steps=2))
    atoms = Atoms("Si2", cell=st["cell"] * 0.529177210903, scaled_positions=st["frac"], pbc=True, calculator=calc)
    for t in range(1, 8):
        atoms.set_scaled_positions(path(st, t))
        atoms.get_potential_energy()
        atoms.get_forces()
    # the first geometry is the system's cold start; the K + 1 = 4 after it fill the history
    assert calc.counts["systems"] == 1 and calc.counts["scf"] == 7 and calc.counts["restarts"] == 6
    assert calc.last["xl_propagated"] and (calc.last["xl_accepted"] or calc.last["converged"])
