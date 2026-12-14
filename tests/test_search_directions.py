"""The eigensolvers' search directions (precond): residuals preconditioned with the kinetic energy alone (0),
or with the diagonal of the current Hamiltonian between plane waves, T (1 + <v_tau>) + <veff> - eps (2:
always; 1, the default: once the occupations are known and none is fractional). Only the path to the
solution may differ: energies, forces and stress agree, and on an ionic crystal the diagonal needs fewer
applications of H."""

import numpy as np
import pytest

from loupdft.system import System

import util

TIGHT = dict(scf_etol=1e-11, scf_rtol=1e-9, eig_tol_floor=1e-10)


def run(st, precond, **kw):
    scf = {k: kw.pop(k) for k in list(kw) if k in ("smearing_width", "start_mag:0")}
    with System(**kw, **st) as s:
        r = s.scf(precond=precond, **TIGHT, **scf)
        assert r["converged"]
        return r, s.forces_and_stress()


def cases():
    box = 12.0
    o2 = dict(cell=box * np.eye(3), species=[util.upf("O")], atom_species=[0, 0],
              frac=(np.array([[0, 0, -1.14], [0, 0, 1.14]]) + box / 2) / box)
    li2 = dict(cell=6.5 * np.eye(3), species=[util.upf("Li")], atom_species=[0, 0],
               frac=np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]]))
    kpts, weights = util.monkhorst_pack(2, 2, 2, shift=(0.5, 0.5, 0.5))
    return {
        "sio_r2scan": (util.triclinic_sio(), dict(ecut=12.0, xc="r2scan", nbands=12)),
        "sio_pbe_double": (util.triclinic_sio(), dict(ecut=12.0, xc="pbe", nbands=12, precision="double")),
        "lif_r2scan_kpoints": (util.lif(displace=0.03), dict(ecut=18.0, xc="r2scan", nbands=9, kpts=kpts, weights=weights)),
        "li2_metal": (li2, dict(ecut=14.0, xc="pbe", smearing="marzari-vanderbilt", smearing_width=0.02)),
        "o2_triplet_r2scan": (o2, dict(ecut=22.0, xc="r2scan", nspin=2, smearing="gaussian", nbands=10,
                                       **{"smearing_width": 0.005, "start_mag:0": 0.5})),
    }


@pytest.mark.parametrize("name", sorted(cases()))
def test_the_search_directions_change_the_path_not_the_result(name):
    st, kw = cases()[name]
    r0, f0 = run(st, 0, **dict(kw))
    for precond in (1, 2):
        r, f = run(st, precond, **dict(kw))
        assert abs(r["energy"] - r0["energy"]) < 5e-9, (precond, r["energy"] - r0["energy"])
        assert np.abs(f["forces"] - f0["forces"]).max() < 5e-7
        assert np.abs(f["stress"] - f0["stress"]).max() < 5e-8
        # a different path, not a worse one
        assert r["iterations"] <= r0["iterations"] + 4, (precond, r["iterations"], r0["iterations"])


def test_loose_products_leave_the_converged_state_unchanged(monkeypatch):
    # A non-symmetric cell and a five-matrix Hermitian batch. Include the
    # derivatives: equal energies alone can hide a poor orbital residual.
    from tools.mgpu_bench import si_cubic

    st = si_cubic(2)
    st["frac"][0, 0] += 0.003
    kpts = [[0, 0, 0], [.25, 0, 0], [0, .25, 0], [0, 0, .25], [.5, .5, .5]]

    def solve(enabled):
        monkeypatch.setenv("LOUPDFT_PW_TF32", str(enabled))
        with System(**st, ecut=8., symmetry=False, kpts=kpts, xc="pbe") as s:
            r = s.scf(**TIGHT)
            assert r["converged"] and r["final_residual"] < 1e-8
            return r, s.forces_and_stress()

    ref, f0 = solve(0)
    r, f = solve(1)
    assert abs(r["energy"] - ref["energy"]) < 1e-10
    occupied = ref["occupations"] > 1e-8
    assert np.abs(r["eigenvalues"][occupied] - ref["eigenvalues"][occupied]).max() < 1e-8
    assert np.abs(f["forces"] - f0["forces"]).max() < 1e-8
    assert np.abs(f["stress"] - f0["stress"]).max() < 1e-9


def test_the_hamiltonian_diagonal_saves_applications_on_an_ionic_crystal():
    st, kw = cases()["lif_r2scan_kpoints"]
    scf = dict(scf_etol=1e-9, scf_rtol=1e-7)
    counts = {}
    for precond in (0, 1):
        with System(**kw, **st) as s:
            r = s.scf(precond=precond, **scf)
            assert r["converged"]
            counts[precond] = r["h_applications"]
    assert counts[1] < counts[0], counts


@pytest.mark.parametrize("name", sorted(cases()))
def test_searching_along_fewer_bands_changes_the_path_not_the_result(name):
    # shrink: 0 a direction for every band, 1 in the tail only for the bands with something to gain (the
    # double-precision solver of precision="double" counts as the tail), 2 in the single-precision phase too.
    # Several k-points and two spins: every channel has its own selection of one common width.
    st, kw = cases()[name]
    out = {}
    for shrink in (0, 1, 2):
        kw_s = dict(kw)
        scf = {k: kw_s.pop(k) for k in list(kw_s) if k in ("smearing_width", "start_mag:0")}
        with System(**kw_s, **st) as s:
            r = s.scf(shrink=shrink, **TIGHT, **scf)
            assert r["converged"]
            out[shrink] = (r, s.forces_and_stress())
    r0, f0 = out[0]
    for shrink in (1, 2):
        r, f = out[shrink]
        assert abs(r["energy"] - r0["energy"]) < 5e-9, (shrink, r["energy"] - r0["energy"])
        assert np.abs(f["forces"] - f0["forces"]).max() < 5e-7
        assert np.abs(f["stress"] - f0["stress"]).max() < 5e-8
        assert r["iterations"] <= r0["iterations"] + 4, (shrink, r["iterations"], r0["iterations"])


def test_empty_bands_beyond_the_first_two_are_not_searched_along():
    # twenty bands for ten occupied ones: with shrink the tail applies H to the occupied bands that are not
    # converged yet and to two empty ones
    st = util.triclinic_sio()
    counts = {}
    for shrink in (0, 1):
        with System(ecut=12.0, xc="pbe", nbands=20, **st) as s:
            r = s.scf(shrink=shrink, **TIGHT)
            assert r["converged"]
            counts[shrink] = (r["h_applications"], r["energy"])
    assert counts[1][0] < 0.95 * counts[0][0], counts
    assert abs(counts[1][1] - counts[0][1]) < 5e-9


@pytest.mark.parametrize("gpus", ["0", "0,0,0"])
def test_compact_ritz_keeps_the_occupied_solution(monkeypatch, gpus):
    # Odd retained width, many empty states. Shrinking W/P must not drop
    # levels from X, or accept an unrotated block at a warm SCF step.
    st = util.triclinic_sio()
    out = []
    for mode in ("0", "1"):
        monkeypatch.setenv("LOUPDFT_PW_COMPACT_RITZ", mode)
        with System(ecut=12.0, xc="pbe", nbands=23, gpus=gpus, gpu_split_rows=2, **st) as s:
            r = s.scf(**TIGHT)
            assert r["converged"] and r["final_orthonormality"] < 1e-9
            assert np.all(np.diff(r["eigenvalues"], axis=-1) >= -1e-9)
            out.append((r, s.forces_and_stress()))
    (ref, f0), (r, f) = out
    assert abs(ref["energy"] - r["energy"]) < 1e-10
    occupied = ref["occupations"] > 1e-8
    assert np.max(np.abs((ref["eigenvalues"] - r["eigenvalues"])[occupied])) < 1e-8
    assert np.max(np.abs(f0["forces"] - f["forces"])) < 1e-8
    assert np.max(np.abs(f0["stress"] - f["stress"])) < 1e-9


@pytest.mark.parametrize("case", ["gamma_real", "one_kpoint", "double"])
def test_large_blocks_factored_one_matrix_at_a_time_give_the_batched_result(case):
    # From 64 columns on, one or two matrices are factored and inverted by cuSOLVER's blocked routines
    # instead of the batched ones (cholesky_inverse): 72 bands reach that path in the search blocks and in
    # the tail. chol_single is a switch of the process: set back whatever happens.
    st = util.triclinic_sio()
    kw = dict(ecut=12.0, xc="pbe", nbands=72)
    if case == "one_kpoint":
        kw.update(kpts=np.array([[0.11, -0.23, 0.31]]), weights=np.array([1.0]))
    if case == "double":
        kw.update(precision="double")
    out = {}
    try:
        for single in (1, 0):
            with System(**kw, **st) as s:
                r = s.scf(chol_single=single, **TIGHT)
                assert r["converged"]
                out[single] = (r, s.forces_and_stress())
    finally:
        with System(ecut=5.0, nbands=12, **st) as s:
            s.set(chol_single=1)
    (r, f), (r0, f0) = out[1], out[0]
    assert abs(r["energy"] - r0["energy"]) < 5e-9
    assert np.abs(f["forces"] - f0["forces"]).max() < 5e-7 and np.abs(f["stress"] - f0["stress"]).max() < 5e-8
    assert abs(r["iterations"] - r0["iterations"]) <= 3


@pytest.mark.parametrize("name", sorted(cases()))
def test_search_vectors_orthonormal_in_the_small_problem_give_the_same_result(name):
    # search_metric (the single-precision solver): 0 the search blocks are made orthonormal as tall blocks,
    # 1 in the Rayleigh-Ritz matrix through the Cholesky factor of their scaled Gram matrix, 2 (default) also
    # with the blocks X^H H X and X^H H P taken from what they are at a fixed Hamiltonian.
    st, kw = cases()[name]
    out = {}
    for mode in (0, 1, 2):
        kw_s = dict(kw)
        scf = {k: kw_s.pop(k) for k in list(kw_s) if k in ("smearing_width", "start_mag:0")}
        with System(search_metric=mode, **kw_s, **st) as s:
            r = s.scf(**TIGHT, **scf)
            assert r["converged"]
            out[mode] = (r, s.forces_and_stress())
    r0, f0 = out[0]
    for mode in (1, 2):
        r, f = out[mode]
        assert abs(r["energy"] - r0["energy"]) < 5e-9, (mode, r["energy"] - r0["energy"])
        assert np.abs(f["forces"] - f0["forces"]).max() < 5e-7
        assert np.abs(f["stress"] - f0["stress"]).max() < 5e-8
        assert r["iterations"] <= r0["iterations"] + 4, (mode, r["iterations"], r0["iterations"])
