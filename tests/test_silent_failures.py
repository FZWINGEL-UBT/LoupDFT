"""The blueprint's silent failure modes (Track 7) that the gates G0 to G6 do not already trap: a rigid
translation of all atoms (6), forces at a high smearing with non-monotonic occupation functions (5), an SCF
under heavy damping (9), and calculations repeated bit for bit (10; the compute-sanitizer half is
tools/sanitize.sh). The orthogonality of the Cholesky-QR ladder (8) is tests/test_g0_ladder.py, PAW stress at
high pressure (3) tests/test_paw.py."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=200)

CELLS = {
    "si_k": (lambda: util.silicon(displace=0.03), dict(ecut=10.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe", nbands=8)),
    "sio_gamma": (lambda: util.triclinic_sio(), dict(ecut=10.0, xc="pbe", nbands=12)),
    "lif_nlcc": (lambda: util.lif(displace=0.03), dict(ecut=18.0, kmesh=(2, 2, 2), symmetry=False, xc="pbe",
                                                      nbands=10)),
}


def solve(st, build, scf=None):
    with System(**build, **st) as s:
        r = s.scf(**TIGHT, **(scf or {}))
        assert r["converged"]
        fs = s.forces_and_stress()
        return r, np.asarray(fs["forces"]), np.asarray(fs["stress"]), s.fft_dims


def shifted(st, steps, dims):
    return {**st, "frac": st["frac"] + np.asarray(steps, dtype=float) / np.asarray(dims)}


@pytest.mark.parametrize("name", sorted(CELLS))
def test_a_shift_by_whole_grid_steps_changes_nothing(name):
    # the discretisation is invariant under translations by a grid step: what changes points at a structure
    # factor's phase or the grid map (measured 30 Nov 2026: energies 2e-14 Ha, forces 4e-10 Ha/Bohr)
    make, build = CELLS[name]
    st = make()
    r0, f0, s0, dims = solve(st, build)
    r1, f1, s1, _ = solve(shifted(st, (1.0, 1.0, 1.0), dims), build)
    assert abs(r1["energy"] - r0["energy"]) < 1e-11
    assert np.abs(f1 - f0).max() < 1e-8
    assert np.abs(s1 - s0).max() < 1e-10


@pytest.mark.parametrize("name", sorted(CELLS))
def test_the_egg_box_effect_of_a_fractional_shift_stays_small(name):
    # a shift by (0.13, 0.27, 0.41) grid steps (the blueprint's): the grid's egg-box effect alone (measured
    # 30 Nov 2026: 5e-7 to 4.3e-6 Ha/atom, forces 1.8e-6 to 3.8e-4 Ha/Bohr, the largest with LiF's core
    # correction at 18 Ha)
    make, build = CELLS[name]
    st = make()
    nat = len(st["atom_species"])
    r0, f0, s0, dims = solve(st, build)
    r1, f1, s1, _ = solve(shifted(st, (0.13, 0.27, 0.41), dims), build)
    assert abs(r1["energy"] - r0["energy"]) < 1e-5 * nat
    assert np.abs(f1 - f0).max() < 1e-3
    assert np.abs(s1 - s0).max() < 1e-5


def aluminium():
    """Displaced fcc Al in its cubic cell (4 atoms, 12 electrons)."""
    frac = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=float)
    frac[1] += [0.02, -0.01, 0.015]
    frac[3] += [-0.01, 0.02, 0.0]
    return dict(cell=7.65 * np.eye(3), species=[util.upf("Al")], atom_species=[0] * 4, frac=frac)


@pytest.mark.parametrize("smearing, nb", [("methfessel-paxton", 14), ("marzari-vanderbilt", 14), ("gaussian", 14),
                                          ("fermi-dirac", 24)])
def test_at_a_high_smearing_the_forces_are_the_derivative_of_the_free_energy(smearing, nb):
    # 0.05 Ha: the Methfessel-Paxton and cold occupation functions are far from monotonic, a Fermi level at a
    # spurious root or a free energy without its -TS term would show here (measured 30 Nov 2026: 4e-9 to 9e-9)
    st = aluminium()
    k, w = util.monkhorst_pack(2, 2, 2)
    build = dict(ecut=10.0, kpts=k, weights=w, symmetry=False, xc="pbe", nbands=nb, smearing=smearing)
    scf = {"smearing_width": 0.05}
    r, f, _, _ = solve(st, build, scf)
    ne = float((r["occupations"] * w[:, None]).sum())
    assert min(abs(ne - 12.0), abs(2.0 * ne - 12.0)) < 1e-9, ne
    rng = np.random.default_rng(3)
    d = rng.standard_normal(st["frac"].shape)
    d /= np.abs(d).max()
    inv = np.linalg.inv(st["cell"])
    h = 2e-3
    ep = solve({**st, "frac": st["frac"] + h * d @ inv}, build, scf)[0]["energy"]
    em = solve({**st, "frac": st["frac"] - h * d @ inv}, build, scf)[0]["energy"]
    de = (ep - em) / (2 * h)
    assert abs(de + (f * d).sum()) < 1e-7, (de, -(f * d).sum())


def test_heavy_damping_does_not_end_the_scf_early():
    # Silent failure 9: plain mixing at alpha = 0.05 moves the density by a twentieth of its residual a
    # step, so the energy changes by less than its tolerance long before the density is self-consistent.
    # The convergence test asks for the residual itself (int |rho_out - rho_in| / N below scf_rtol). Measured
    # 30 Nov 2026 on displaced Al: the energy criterion alone stopped after 19 steps with the density
    # 2.1e-4 off and the forces 2.7e-5 Ha/Bohr off; with the residual, 43 steps, forces 2.4e-7 off.
    st = aluminium()
    k, w = util.monkhorst_pack(2, 2, 2)
    build = dict(ecut=10.0, kpts=k, weights=w, symmetry=False, xc="pbe", nbands=14, smearing="marzari-vanderbilt")
    base = {"smearing_width": 0.02}
    r0, f0, _, _ = solve(st, build, base)
    damped = dict(base, mix_alpha=0.05, mix_history=1, scf_etol=1e-8, scf_max_iter=200)

    def run(rtol):
        with System(**build, **st) as s:
            r = s.scf(**damped, scf_rtol=rtol)
            assert r["converged"]
            return r, np.asarray(s.forces_and_stress()["forces"])

    r, f = run(1e-6)
    assert abs(r["energy"] - r0["energy"]) < 1e-10 and np.abs(f - f0).max() < 1e-6, np.abs(f - f0).max()
    # the case does exercise the trap: without the residual, the same run stops short
    r_e, f_e = run(1e3)
    assert r_e["iterations"] < r["iterations"] and r_e["rho_err"] > 1e-5 and np.abs(f_e - f0).max() > 5e-6


@pytest.mark.parametrize("name", ["si_k", "sio_gamma"])
def test_five_runs_give_the_same_bits(name):
    # (the host's Ewald sums once added the threads' shares in the order they finished: forces 1e-17 apart)
    make, build = CELLS[name]
    st = make()
    runs = [solve(st, build) for _ in range(5)]
    for r, f, s, _ in runs[1:]:
        assert r["energy"] == runs[0][0]["energy"]
        assert np.array_equal(f, runs[0][1]) and np.array_equal(s, runs[0][2])
