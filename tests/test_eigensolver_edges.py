"""Edge cases for the three eigensolvers (lobpcg, davidson, chefsi) in both precisions: exact degeneracies,
a basis barely larger than the search block, a single band, one iteration, an unreachable tolerance, and
SCF agreement on a metal and a spin-polarised molecule."""

import numpy as np
import pytest

from loupdft.pyref import hamiltonian as rh
from loupdft.pyref.upf import read_upf
from loupdft._lib import LoupDFTError
from loupdft.system import System

import util
from test_g2_fields import model_density
from test_g5_eigensolver import eigensolve

SOLVERS = [("lobpcg", "mixed"), ("lobpcg", "double"), ("davidson", "double"), ("chefsi", "mixed"),
           ("chefsi", "double")]
IDS = [f"{a}-{b}" for a, b in SOLVERS]
GAMMA = np.zeros((1, 3))
ONE = np.ones(1)


def dense_reference(s, st, veff, ik=0, kpt=GAMMA[0], spin=0):
    upfs = [read_upf(p) for p in st["species"]]
    m = s.array("sphere_miller", np.int32, (s.npw(ik), 3), ik).astype(int)
    h = rh.dense_h(st["cell"], kpt, m, s.fft_dims, veff[spin], upfs, st["atom_species"], st["frac"])
    return np.linalg.eigvalsh(h)


def potential(s, st, nspin=1, seed=41):
    _, rho = model_density(s, st, np.random.default_rng(seed), nspin)
    return s.potential(rho)[0]


@pytest.mark.parametrize("solver, precision", SOLVERS, ids=IDS)
def test_exact_degeneracies_at_gamma(solver, precision):
    # undistorted diamond Si at Gamma: the valence 2-4 and conduction 5-7 levels are triply degenerate
    st = util.silicon()
    nb, nconv = 10, 8
    with System(ecut=8.0, kpts=GAMMA, weights=ONE, nbands=nb, xc="pbe", eigensolver=solver, precision=precision,
                **st) as s:
        veff = potential(s, st)
        eps, iters, resid, ortho = eigensolve(s, veff, nb, tol=1e-9, max_iter=200, nconv=nconv)
        ref = dense_reference(s, st, veff)[:nb]
        assert resid < 1e-9 and ortho < 1e-11, (iters, resid, ortho)
        assert np.abs(eps[0, :nconv] - ref[:nconv]).max() < 1e-9
        assert np.all(np.isfinite(eps))


@pytest.mark.parametrize("solver, precision", SOLVERS, ids=IDS)
def test_basis_barely_larger_than_the_search_block(solver, precision):
    # LOBPCG holds 3 nb vectors, Davidson 2 nb: ask for nb with 3 nb > npw > nb
    st = util.silicon()
    with System(ecut=2.0, kpts=GAMMA, weights=ONE, nbands=4, xc="pbe", **st) as probe:
        npw = probe.npw(0)
    nb = max(4, npw // 2)
    assert 3 * nb > npw > nb + 2, npw
    # a solver whose block does not fit must refuse at construction with a message, not return garbage
    try:
        s = System(ecut=2.0, kpts=GAMMA, weights=ONE, nbands=nb, xc="pbe", eigensolver=solver, precision=precision,
                   **st)
    except LoupDFTError as e:
        assert "plane waves" in str(e), str(e)
        pytest.skip(f"refused cleanly: {e}")
    with s:
        veff = potential(s, st)
        eps, iters, resid, ortho = eigensolve(s, veff, nb, tol=1e-9, max_iter=200, nconv=nb - 2)
        ref = dense_reference(s, st, veff)[:nb]
        assert np.all(np.isfinite(eps)), eps
        assert resid < 1e-9 and ortho < 1e-11, (npw, nb, iters, resid, ortho)
        assert np.abs(eps[0, :nb - 2] - ref[:nb - 2]).max() < 1e-9


@pytest.mark.parametrize("solver, precision", SOLVERS, ids=IDS)
def test_a_single_band(solver, precision):
    st = util.silicon()
    with System(ecut=7.0, kpts=GAMMA, weights=ONE, nbands=1, xc="pbe", eigensolver=solver, precision=precision,
                **st) as s:
        veff = potential(s, st)
        eps, iters, resid, ortho = eigensolve(s, veff, 1, tol=1e-9, max_iter=300, nconv=1)
        ref = dense_reference(s, st, veff)[0]
        assert resid < 1e-9 and ortho < 1e-11, (iters, resid)
        assert abs(eps[0, 0] - ref) < 1e-9


@pytest.mark.parametrize("solver, precision", SOLVERS, ids=IDS)
def test_one_iteration_gives_variational_upper_bounds(solver, precision):
    st = util.triclinic_sio()
    nb = 12
    with System(ecut=7.0, kpts=GAMMA, weights=ONE, nbands=nb, xc="pbe", eigensolver=solver, precision=precision,
                **st) as s:
        veff = potential(s, st)
        eps, iters, resid, ortho = eigensolve(s, veff, nb, tol=1e-9, max_iter=1, nconv=0)
        ref = dense_reference(s, st, veff)[:nb]
        assert iters <= 1 and np.all(np.isfinite(eps)) and ortho < 1e-10
        assert np.all(eps[0] - ref > -1e-7), eps[0] - ref  # Ritz values bound the exact ones from above


@pytest.mark.parametrize("solver, precision", SOLVERS, ids=IDS)
def test_an_unreachable_tolerance_stops_cleanly(solver, precision):
    st = util.triclinic_sio()
    nb, nconv = 12, 10
    with System(ecut=7.0, kpts=GAMMA, weights=ONE, nbands=nb, xc="pbe", eigensolver=solver, precision=precision,
                **st) as s:
        veff = potential(s, st)
        eps, iters, resid, ortho = eigensolve(s, veff, nb, tol=1e-17, max_iter=150, nconv=nconv)
        ref = dense_reference(s, st, veff)[:nb]
        assert np.all(np.isfinite(eps)) and np.isfinite(resid) and ortho < 1e-10, (iters, resid, ortho)
        assert iters <= 150
        assert np.abs(eps[0, :nconv] - ref[:nconv]).max() < 1e-9  # stagnation must not degrade the result


def aluminium():
    return dict(cell=7.65 * np.eye(3), species=[util.upf("Al")], atom_species=[0] * 4,
                frac=np.array([[0, 0, 0], [0.02, 0.49, 0.515], [0.5, 0, 0.5], [0.49, 0.52, 0.0]]))


def test_solvers_agree_on_a_metal():
    k, w = util.monkhorst_pack(2, 2, 2)
    st = aluminium()
    energies = {}
    for solver, precision in SOLVERS:
        with System(ecut=10.0, kpts=k, weights=w, nbands=14, xc="pbe", smearing="marzari-vanderbilt",
                    eigensolver=solver, precision=precision, **st) as s:
            r = s.scf(smearing_width=0.02, scf_etol=1e-11, scf_rtol=1e-9)
            assert r["converged"], (solver, precision)
            energies[(solver, precision)] = r["energy"]
    e = np.array(list(energies.values()))
    assert e.max() - e.min() < 1e-8, energies


def test_mixed_tail_matches_double_on_a_metal_with_batched_complex_grams():
    # 16 channels: above the small-batch LAPACK limit, even for this small metallic cell.
    st = aluminium()
    k, w = util.monkhorst_pack(4, 4, 1)
    reference = None
    for options in (dict(precision="double"), dict(tail_gram=1), dict(tail_gram=0), dict(tail_gram=2)):
        with System(ecut=10.0, kpts=k, weights=w, nbands=14, xc="pbe", smearing="marzari-vanderbilt",
                    **options, **st) as s:
            r = s.scf(smearing_width=0.2 / 27.211386, scf_etol=1e-11, scf_rtol=1e-9)
            assert r["converged"] and r["final_orthonormality"] < 1e-9, options
            assert np.isfinite(r["final_residual"]) and r["final_residual"] < 1e-6, options
            state = r["energy"], s.forces()["forces"]
            if reference is None:
                reference = state
            else:
                assert abs(state[0] - reference[0]) < 1e-8, options
                np.testing.assert_allclose(state[1], reference[1], atol=5e-7, rtol=0)


def test_solvers_agree_on_a_spin_polarised_molecule():
    box = 10.0
    st = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    energies, moments = {}, {}
    for solver, precision in SOLVERS:
        with System(ecut=20.0, kpts=GAMMA, weights=ONE, nspin=2, nbands=10, xc="pbe", smearing="gaussian",
                    eigensolver=solver, precision=precision, **st) as s:
            r = s.scf(**{"smearing_width": 0.005, "start_mag:0": 0.5, "scf_etol": 1e-10, "scf_rtol": 1e-8})
            assert r["converged"], (solver, precision)
            energies[(solver, precision)] = r["energy"]
            moments[(solver, precision)] = r.get("magnetization", np.nan)
    e = np.array(list(energies.values()))
    assert e.max() - e.min() < 1e-7, energies


def test_unsupported_combinations_fail_with_a_message():
    st = util.silicon()
    with pytest.raises(LoupDFTError, match="lobpcg or chefsi"):
        System(ecut=7.0, kpts=GAMMA, weights=ONE, nbands=8, xc="pbe", eigensolver="davidson", real_gamma=1, **st)
    with pytest.raises(LoupDFTError, match="unknown eigensolver"):
        System(ecut=7.0, kpts=GAMMA, weights=ONE, nbands=8, xc="pbe", eigensolver="cg", **st)
