"""A change of the atoms' positions in a fixed cell keeps the system: the next SCF starts from the previous
wavefunctions and density and must end in the state a new system finds. And the ASE calculator's use of it:
warm starts along a path, forces and stress only on request."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.units import Bohr, Hartree

from loupdft.calculator import LoupDFT
from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=150)


def cold(build, st, frac, run):
    with System(**build, **{**st, "frac": frac}) as s:
        r = s.scf(**run)
        assert r["converged"] and not r["restarted"]
        return r, s.forces_and_stress()


def li_fe_cases():
    si = util.silicon(displace=0.03)
    lif = util.lif(displace=0.03)
    fe2 = dict(cell=5.3 * np.eye(3), species=[util.upf("Fe")], atom_species=[0, 0],
               frac=np.array([[0.0, 0.0, 0.0], [0.52, 0.5, 0.49]]))
    return {
        "si_pbe_k": (si, dict(ecut=10.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe", nbands=8), {}),
        "si_pbe_double": (si, dict(ecut=10.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe", nbands=8,
                                   precision="double"), {}),
        "si_r2scan": (si, dict(ecut=10.0, kmesh=(2, 2, 2), symmetry=False, xc="r2scan", nbands=8), {}),
        "lif_hubbard": (lif, {"ecut": 18.0, "kmesh": (2, 2, 2), "symmetry": False, "xc": "pbe", "nbands": 10,
                              "hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}, {}),
        "fe2_spin": (fe2, dict(ecut=22.0, kmesh=(2, 2, 2), symmetry=False, xc="lda_pw", nbands=20, nspin=2,
                               smearing="marzari-vanderbilt"),
                     {"smearing_width": 0.02, "start_mag:0": 0.4, "mix_alpha": 0.4}),
    }


@pytest.mark.parametrize("name", ["si_pbe_k", "si_pbe_double", "si_r2scan", "lif_hubbard", "fe2_spin"])
def test_moved_atoms_restart_into_the_state_of_a_new_system(name):
    st, build, run = li_fe_cases()[name]
    run = {**TIGHT, **run}
    rng = np.random.default_rng(3)
    frac0 = st["frac"]
    frac1 = frac0 + rng.uniform(-0.012, 0.012, frac0.shape)
    frac2 = frac1 + rng.uniform(-0.012, 0.012, frac0.shape)
    with System(**build, **st) as s:
        r0 = s.scf(**run)
        assert r0["converged"] and not r0["restarted"]
        for frac in (frac1, frac2):
            s.set_positions(frac)
            # derivatives of the old state are not handed out for the new positions
            with pytest.raises(RuntimeError, match="run the SCF"):
                s.forces()
            r = s.scf(**run)
            assert r["converged"] and r["restarted"]
            fs = s.forces_and_stress()
            rc, fc = cold(build, st, frac, run)
            assert abs(r["energy"] - rc["energy"]) < 5e-9, name
            assert np.abs(fs["forces"] - fc["forces"]).max() < 2e-6, name
            assert np.abs(fs["stress"] - fc["stress"]).max() < 5e-8, name
            assert abs(r["magnetization"] - rc["magnetization"]) < 1e-5
            # the warm start needs no more steps than the cold one after these large random moves (fewer
            # along a path: the next tests); it begins in single precision as well
            assert r["iterations"] <= rc["iterations"], (name, r["iterations"], rc["iterations"])
            assert (r["fp32_iterations"] > 0) == (rc["fp32_iterations"] > 0)
        # moving back restarts as well and returns to the first energy. The fit of the steps reproduces the
        # stored density (and kinetic energy density) of those positions, so the first step's density error
        # is that of the wavefunctions alone: such steps are repeated at the same potential and not mixed
        # (23 and 32 steps for the silicon cases before that, 4 since)
        s.set_positions(frac0)
        rb = s.scf(**run)
        assert rb["restarted"] and abs(rb["energy"] - r0["energy"]) < 5e-9
        assert rb["repeated_steps"] >= 1 and rb["iterations"] <= r0["iterations"] - 4, (name, rb["iterations"])


def dimer(u):
    """Two Si atoms on the fourfold axis of a tetragonal cell, 2 u c apart: u is free under every operation."""
    return dict(cell=np.diag([7.0, 7.0, 9.0]), species=[util.upf("Si")], atom_species=[0, 0],
                frac=np.array([[0.0, 0.0, 0.5 - u], [0.0, 0.0, 0.5 + u]]))


def test_positions_that_break_a_symmetry_operation_in_use_are_refused():
    st = dimer(0.24)
    build = dict(ecut=10.0, kmesh=(2, 2, 2), symmetry=True, xc="pbe", nbands=8, smearing="gaussian")
    run = dict(smearing_width=0.01, **TIGHT)
    with System(**build, **st) as s:
        r0 = s.scf(**run)
        f0 = s.forces()["forces"]
        nsym = s.get_i("nsym")
        assert nsym == 16 and s.nk < 8
        # off the axis: operations are lost, the call is refused and nothing changes
        with pytest.raises(RuntimeError, match="symmetry operations in use"):
            s.set_positions(st["frac"] + np.array([[0.0, 0.0, 0.0], [0.013, 0.0, 0.0]]))
        assert np.abs(s.forces()["forces"] - f0).max() < 1e-12  # (the state is the old one)
        # along the axis every operation stays: the system is kept, with its reduced k-points
        moved = dimer(0.25)
        s.set_positions(moved["frac"])
        r1 = s.scf(**run)
        assert r1["converged"] and r1["restarted"] and s.get_i("nsym") == nsym
        f1 = s.forces_and_stress()
    rc, fc = cold(build, moved, moved["frac"], run)
    assert abs(r1["energy"] - rc["energy"]) < 5e-9 and abs(r1["energy"] - r0["energy"]) > 1e-4
    assert np.abs(f1["forces"] - fc["forces"]).max() < 2e-6
    assert np.abs(f1["stress"] - fc["stress"]).max() < 5e-8
    with pytest.raises(ValueError, match="positions for"):
        with System(ecut=8.0, xc="pbe", nbands=8, **util.silicon()) as s:
            s.set_positions(np.zeros((3, 3)))


def test_the_restart_density_is_extrapolated_along_a_uniform_motion():
    # equal steps: the density beyond the atoms' superposition continues linearly, and the first density
    # error of the SCF falls from step to step until the extrapolation has its three geometries
    st = util.silicon(displace=0.03)
    build = dict(ecut=10.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe", nbands=8)
    step = np.array([[0.004, -0.002, 0.003], [-0.003, 0.004, 0.001]])
    with System(**build, **st) as s:
        s.scf(**TIGHT)
        iterations, first = [], []
        for n in range(1, 5):
            s.set_positions(st["frac"] + n * step)
            r = s.scf(**TIGHT)
            assert r["converged"]
            first.append(r["rho_err_first"])
            iterations.append(r["iterations"])
            a, b = s.get_d("move_a"), s.get_d("move_b")
        # the third and fourth moves have two earlier steps that are parallel: the fit uses one of them
        assert abs(a - 1.0) < 1e-9 and abs(b) < 1e-9
        # carried along (first move), then extrapolated: the starting error drops by more than ten
        assert first[1] < 0.2 * first[0] and first[3] < 0.1 * first[0], first
        rc, _ = cold(build, st, st["frac"] + 4 * step, TIGHT)
        assert abs(r["energy"] - rc["energy"]) < 5e-9
        assert iterations[-1] <= rc["iterations"] - 2, (iterations, rc["iterations"])
        # the same path in double precision throughout: no more steps than with the single-precision start
        # by more than one (10 against 11)
        # restart_history limits what the prediction uses: 1 carries the last density along with the atoms
        s.set_positions(st["frac"] + 5 * step)
        assert abs(s.get_d("move_a") - 1.0) < 1e-9
        s.set(restart_history=1)
        s.set_positions(st["frac"] + 5 * step)
        assert s.get_d("move_a") == 0.0 and s.get_d("move_b") == 0.0
        r1 = s.scf(**TIGHT)
        assert r1["converged"] and r1["restarted"] and r1["rho_err_first"] > 3 * first[3]
        # a long step against the motion is fitted as well (here: back to the start, five steps away)
        s.set(restart_history=3)
        s.set_positions(st["frac"])
        rb = s.scf(**TIGHT)
        assert rb["converged"] and rb["restarted"]


def test_the_ase_calculator_restarts_along_a_path_and_computes_derivatives_on_request():
    pp = {"Si": util.upf("Si")}
    kw = dict(pseudopotentials=pp, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe", nbands=8, symmetry=False,
              scf=dict(scf_etol=1e-11, scf_rtol=1e-9))
    atoms = bulk("Si", "diamond", a=10.2 * Bohr)
    atoms.positions[1] += [0.05, 0.02, -0.03]
    calc = LoupDFT(**kw)
    atoms.calc = calc
    # an energy alone costs no derivatives
    e0 = atoms.get_potential_energy()
    assert calc.counts == dict(systems=1, scf=1, restarts=0, forces=0, stress=0)
    # forces of the same geometry come from the kept state: no new SCF, no stress
    f0 = atoms.get_forces()
    assert calc.counts == dict(systems=1, scf=1, restarts=0, forces=1, stress=0)
    atoms.get_forces()
    atoms.get_stress()
    assert calc.counts == dict(systems=1, scf=1, restarts=0, forces=1, stress=1)
    cold_iterations = calc.last["iterations"]

    # along a path only the positions change: one system, warm starts (a slowly turning motion, as in
    # dynamics or a relaxation: the density is extrapolated from the second step on)
    path = []
    rng = np.random.default_rng(5)
    velocity = rng.uniform(-0.01, 0.01, atoms.positions.shape)
    for n in range(3):
        velocity += 0.1 * rng.uniform(-0.01, 0.01, atoms.positions.shape)
        atoms.positions += velocity
        path.append((atoms.copy(), atoms.get_potential_energy(), atoms.get_forces()))
        assert calc.last["restarted"]
        if n > 0:
            assert calc.last["iterations"] < cold_iterations and calc.last["rho_err_first"] < 2e-3
    assert calc.counts["systems"] == 1 and calc.counts["scf"] == 4 and calc.counts["restarts"] == 3
    assert calc.counts["stress"] == 1  # none of the steps asked for it
    for snapshot, e, f in path:
        snapshot.calc = LoupDFT(reuse=False, **kw)
        assert abs(snapshot.get_potential_energy() - e) < 2e-7
        assert np.abs(snapshot.get_forces() - f).max() < 1e-4
        snapshot.calc.close()

    # another cell is a new system; so is a change of a parameter
    atoms.set_cell(atoms.cell * 1.01, scale_atoms=True)
    atoms.get_potential_energy()
    assert calc.counts["systems"] == 2 and not calc.last["restarted"]
    calc.set(nbands=10)
    atoms.get_potential_energy()
    assert calc.counts["systems"] == 3
    # closing frees the system and keeps the results; the next change builds one again
    calc.close()
    assert atoms.get_potential_energy() == calc.results["energy"]
    assert calc.counts["systems"] == 3
    atoms.positions[0] += 0.01
    atoms.get_potential_energy()
    assert calc.counts["systems"] == 4
    calc.close()
    assert e0 != calc.results["energy"] and f0.shape == (2, 3)


def test_the_ase_calculator_builds_a_new_system_when_the_first_step_breaks_the_symmetry():
    pp = {"Si": util.upf("Si")}
    atoms = bulk("Si", "diamond", a=10.2 * Bohr)
    calc = LoupDFT(pseudopotentials=pp, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe", nbands=8,
                   scf=dict(scf_etol=1e-10, scf_rtol=1e-8))
    atoms.calc = calc
    atoms.get_potential_energy()
    assert calc.last["nsym"] > 1
    atoms.positions[1] += [0.04, 0.0, 0.02]
    e1 = atoms.get_potential_energy()
    assert calc.counts["systems"] == 2 and calc.last["nsym"] < 48 and not calc.last["restarted"]
    atoms.positions[1] += [0.01, 0.0, 0.005]  # along the same line: the remaining operations stay
    e2 = atoms.get_potential_energy()
    assert calc.counts["systems"] == 2 and calc.last["restarted"]
    ref = atoms.copy()
    ref.calc = LoupDFT(pseudopotentials=pp, ecut=10.0 * Hartree, kpts=(2, 2, 2), xc="pbe", nbands=8, reuse=False,
                       scf=dict(scf_etol=1e-10, scf_rtol=1e-8))
    assert abs(ref.get_potential_energy() - e2) < 1e-6 and e1 != e2
    ref.calc.close()
    calc.close()
