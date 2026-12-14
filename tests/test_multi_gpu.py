"""Several GPUs (PLAN.md section 15): the k-points divided among the GPUs of a group, one host thread and one
replica of the density per GPU. A group must give the one-GPU results to rounding: the eigenvalues are
gathered, the densities, becsums and Hubbard occupations summed, the random start is the one-GPU run's
stream, and the eigensolvers exit on the group's largest residual, so the run follows the same steps.

On a single card the group's ranks share it (gpus="0,0"): the collectives then take the peer-copy path.
LOUPDFT_TEST_GPUS2 / LOUPDFT_TEST_GPUS3 name other lists (e.g. "0,1" on a two-GPU node, for NCCL/RCCL)."""

import os

import numpy as np
import pytest

from loupdft._lib import LoupDFTError
from loupdft.system import System

import test_paw
import test_ultrasoft
import util

G2 = os.environ.get("LOUPDFT_TEST_GPUS2", "0,0")
G3 = os.environ.get("LOUPDFT_TEST_GPUS3", "0,0,0")
G4 = os.environ.get("LOUPDFT_TEST_GPUS4", os.environ.get("LOUPDFT_TEST_GPUS3", "0,0,0,0"))
TIGHT = dict(scf_etol=1e-12, scf_rtol=1e-10, scf_max_iter=120)

CASES = {
    # norm-conserving, mixed-precision LOBPCG (the default), symmetry-reduced mesh, forces and stress
    "si_sym": (util.silicon(displace=0.02), dict(ecut=10.0, kmesh=(3, 3, 3), symmetry=True), {}),
    # A rank owning just Gamma must not enter the Gamma-only force path and strand the other rank.
    "si_gamma_shard": (util.silicon(displace=0.02), dict(ecut=10.0, kpts=[[0, 0, 0], [0.5, 0, 0]]), {}),
    # spin, smearing, the LDOS mixing's second density pass
    "si_spin_smeared": (util.silicon(), dict(ecut=10.0, kmesh=(2, 2, 2), nspin=2, smearing="gaussian", nbands=10),
                        {"smearing_width": 0.01, "start_mag:0": 0.3}),
    # DFT+U (the occupations summed over the group)
    "lif_u": (util.lif(displace=0.03), dict(ecut=18.0, xc="pbe", kmesh=(2, 2, 2), nbands=10,
                                            **{"hubbard_u:1": 0.2, "hubbard_shell:1": "2P"}), {}),
    # PAW (becsum summed, one-centre terms on every rank)
    "si2_paw": (test_paw.si2(), dict(ecut=15.0, ecut_rho=60.0, nbands=8, kmesh=(2, 2, 2)), {}),
    # ultrasoft, a smearing and the wavefunctions' own grid
    "au2_us_dual": (test_ultrasoft.gold_pair(),
                    dict(ecut=12.5, ecut_rho=100.0, nbands=18, smearing="marzari-vanderbilt", kmesh=(1, 2, 2)),
                    {"smearing_width": 0.01}),
    # the other eigensolvers
    "si_davidson": (util.silicon(displace=0.02), dict(ecut=10.0, kmesh=(2, 2, 2), eigensolver="davidson",
                                                      precision="double"), {}),
    "si_chefsi": (util.silicon(displace=0.02), dict(ecut=10.0, kmesh=(2, 2, 2), eigensolver="chefsi"), {}),
    # meta-GGA (tau summed; its stress term under strain from the wavefunctions)
    "lif_r2scan": (util.lif(displace=0.02), dict(ecut=18.0, xc="r2scan", kmesh=(2, 2, 2)), {}),
}


def run(geometry, build, scf, gpus=None):
    extra = {} if gpus is None else dict(gpus=gpus)
    with System(**geometry, **build, **extra) as s:
        r = s.scf(**TIGHT, **scf)
        fs = s.forces_and_stress()
        nk = s.nk
    return r, fs, nk


def compare(one, many, etol=1e-10):
    r1, f1, nk1 = one
    r2, f2, nk2 = many
    assert r1["converged"] and r2["converged"]
    assert nk1 == nk2
    assert abs(r1["energy"] - r2["energy"]) < etol
    # the bands that carry weight to 1e-8; the empty buffer bands (zero weight in the eigensolver, converged
    # loosely) only to 1e-3: rounding moves their unconverged part
    de = np.abs(r1["eigenvalues"] - r2["eigenvalues"])
    held = np.asarray(r1["occupations"]) > 1e-8
    assert de[held].max() < 1e-8
    assert de.max() < 1e-3
    assert np.abs(r1["occupations"] - r2["occupations"]).max() < 1e-8
    assert abs(r1["magnetization"] - r2["magnetization"]) < 1e-8
    assert np.abs(f1["forces"] - f2["forces"]).max() < 1e-8
    assert np.abs(f1["stress"] - f2["stress"]).max() < 1e-9
    for key in f1:
        assert np.abs(f1[key] - f2[key]).max() < 1e-8, key
    # the same trajectory: the steps of the one-GPU run (the density summed in another order may move the
    # last step's tests by rounding, hence one step of slack)
    assert abs(r1["iterations"] - r2["iterations"]) <= 1


@pytest.mark.parametrize("name", list(CASES))
def test_a_group_gives_the_one_gpu_results(name):
    geometry, build, scf = CASES[name]
    one = run(geometry, build, scf)
    many = run(geometry, build, scf, gpus=G2 if name != "si_sym" else G3)
    compare(one, many)


def test_one_listed_gpu_is_the_one_gpu_run_bit_for_bit():
    geometry, build, scf = CASES["si_sym"]
    a = run(geometry, build, scf)
    b = run(geometry, build, scf, gpus="0")
    assert a[0]["energy"] == b[0]["energy"]
    assert np.array_equal(a[0]["eigenvalues"], b[0]["eigenvalues"])
    assert np.array_equal(a[1]["forces"], b[1]["forces"])


def test_a_group_follows_moves_of_the_atoms():
    geometry, build, _ = CASES["si_sym"]
    build = dict(build, symmetry=False, kmesh=(2, 2, 2))
    out = []
    for gpus in (None, G2):
        extra = {} if gpus is None else dict(gpus=gpus)
        with System(**geometry, **build, **extra) as s:
            e = [s.scf(**TIGHT)["energy"]]
            for step in range(1, 4):
                frac = geometry["frac"].copy()
                frac[1] += 0.004 * step * np.array([1.0, -0.5, 0.2])
                s.set_positions(frac)
                r = s.scf(**TIGHT)
                assert r["restarted"]
                e.append(r["energy"])
            out.append((np.array(e), s.forces()["forces"]))
    assert np.abs(out[0][0] - out[1][0]).max() < 1e-10
    assert np.abs(out[0][1] - out[1][1]).max() < 1e-8


def test_a_group_reports_all_k_points():
    geometry, build, scf = CASES["si_sym"]
    with System(**geometry, **build) as s:
        nk, k = s.nk, s.array("kpoints", np.float64, (s.nk, 3))
    with System(**geometry, **build, gpus=G3) as s:
        assert s.nk == nk and s.get_i("ngpu") == 3
        layout = s.gpu_layout
        assert layout["backend"] in ("peer", "nccl", "rccl")
        assert [v["gpu"] for v in layout["ranks"]] == list(map(int, G3.split(",")))
        assert sum(v["count"] for v in layout["ranks"]) == nk
        assert np.array_equal(s.array("kpoints", np.float64, (nk, 3)), k)


@pytest.mark.parametrize("ids", ["0foo", "0,,0", "0,", "0,-1", "2147483647"])
def test_invalid_gpu_selection_does_not_fall_back(ids):
    with pytest.raises(LoupDFTError):
        System(**util.silicon(), ecut=8.0, gpus=ids)


def test_group_rejects_unsupported_solver_options():
    with System(**util.silicon(), ecut=8.0, gpus=G2) as s:
        with pytest.raises(LoupDFTError, match="direct_min"):
            s.scf(direct_min=1)
    with pytest.raises(ValueError, match="either"):
        System(**util.silicon(), ecut=8.0, gpus=G2, ngpu=1)


def test_fewer_k_points_than_gpus_is_refused():
    with pytest.raises(LoupDFTError, match="k-points for 3 GPUs"):
        System(**util.silicon(), ecut=8.0, kpts=[[0, 0, 0], [0.5, 0, 0]], gpus=G3)


def test_an_error_on_one_rank_reaches_the_caller_without_a_hang():
    # label_packed is refused on a group: the call fails and returns
    geometry, build, _ = CASES["si_sym"]
    with System(**geometry, **dict(build, symmetry=False, kmesh=(2, 2, 2)), gpus=G2) as s:
        s.scf(**TIGHT)
        with pytest.raises(LoupDFTError):
            s.label_packed([geometry["frac"]])


# ---- crystal GIPAW NMR (stage C): each GPU runs the passes of its k-points, the sums over k are reduced ----

NMR_TERMS = ("total", "bare", "para", "dia", "para_oo", "para_lq", "core", "shape", "chi_pgv", "chi_vgv", "fsum")


def _nmr_si(gpus, sym):
    a = 10.26
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    n = 4 if sym else 3
    kw = (dict(kmesh=(n, n, n), kshift=(0, 0, 0), symmetry=True, symmetry_all_translations=1) if sym
          else dict(kmesh=(n, n, n), kshift=(0, 0, 0)))
    extra = {} if gpus is None else dict(gpus=gpus)
    import test_nmr
    with System(cell, [test_nmr.gipaw_upf("Si")], [0, 0], frac, 15.0, **kw, xc="pbe_qe", nbands=8, nmr=1,
                **extra) as s:
        s.scf(**TIGHT)
        return s.nmr()


def _nmr_close(a, b, ppm=1e-3):
    assert a["time_reversal"] == b["time_reversal"]
    for result in (a, b):
        assert 0 < result["cg_iterations"] <= 400 and result["cg_residual"] <= 1e-7
        assert 0 < result["eig_iterations"] <= 200 and result["eig_residual"] <= 1e-8
        np.testing.assert_allclose(result["shape"], -1e6 * 8 * np.pi / 3 * result["chi_pgv"], atol=1e-9)
    for t in NMR_TERMS:
        # chi to 1e-9 (|chi| ~ 1e-5); the f-sum check (|f| ~ 40, a diagnostic) to 1e-6
        tol = {"chi_pgv": 1e-9, "chi_vgv": 1e-9, "fsum": 1e-6}.get(t, ppm)
        np.testing.assert_allclose(np.asarray(b[t]), np.asarray(a[t]), atol=tol, err_msg=t)


@pytest.mark.parametrize("sym,gpus", [(True, G2), (True, G3), (False, G2)])
def test_nmr_group_matches_one_gpu(sym, gpus):
    """Diamond Si: the symmetry-reduced wedge (all seven passes, symmetrised afterwards) and a full mesh with
    time reversal (the +q passes only; the test is made on the whole k-list, whose -k partners may sit on
    another GPU)."""
    _nmr_close(_nmr_si(None, sym), _nmr_si(gpus, sym))


def test_nmr_transverse_fields_uneven_ranks():
    """Off-axis k pairs split across ranks: all three field axes at nondefault q."""
    import test_nmr
    k = np.array([[0.25, 0, 0], [-0.25, 0, 0], [0, 0.25, 0.25], [0, -0.25, -0.25], [0, 0, 0]])
    out = []
    for gpus in (None, G3):
        extra = {} if gpus is None else dict(gpus=gpus)
        with System(test_nmr.CELL, [test_nmr.gipaw_upf(el) for el in ("Si", "O")], test_nmr.ATOM_SPECIES,
                    test_nmr.FRAC, 12.0, kpts=k, xc="pbe_qe", nbands=28, nmr=1, **extra) as s:
            assert s.scf(**TIGHT)["converged"]
            out.append(s.nmr(q=0.012))
    assert out[1]["time_reversal"]
    assert np.abs(out[0]["bare"][:, 0, 2]).max() > 0.01
    _nmr_close(*out)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["us", "paw"])
def test_nmr_group_ultrasoft_and_paw(kind):
    """Quartz with ultrasoft O and with PAW, two k-points on two GPUs: the occupied-space and L_R Q_R terms."""
    import test_nmr
    k = np.array([[1 / 6, 1 / 6, 1 / 6], [1 / 3, 0.0, 1 / 6]])
    out = []
    for gpus in (None, G2):
        extra = {} if gpus is None else dict(gpus=gpus)
        with System(test_nmr.CELL, test_nmr._quartz_files(kind), test_nmr.ATOM_SPECIES, test_nmr.FRAC, 10.0,
                    kpts=k, xc="pbe_qe", nbands=28, ecut_rho=(10.0 if kind == "us" else 6.0) * 10.0, nmr=1,
                    **extra) as s:
            s.scf(**TIGHT)
            out.append(s.nmr(q=0.01))
    _nmr_close(*out)


@pytest.mark.parametrize("kind,gpus,k,tr", [
    ("nc", G2, [0, 0, 0], True),
    ("nc", G3, [0, 0, 0], False),
    ("nc", G2, [1 / 6, 0, 1 / 6], True),
    ("us", G3, [0, 0, 0], True),
    ("paw", G2, [0, 0, 0], True),
])
def test_nmr_single_k_response_split(kind, gpus, k, tr):
    """Compare every term to full complex SCF. Force row splitting during SCF:
    a stray row collective in an independent perturbation would deadlock or mix axes."""
    import test_nmr
    files = ([test_nmr.gipaw_upf(el) for el in ("Si", "O")] if kind == "nc" else test_nmr._quartz_files(kind))
    out = []
    for extra in (dict(real_gamma=0), dict(gpus=gpus, gpu_split_rows=2, fft_batch=5)):
        with System(test_nmr.CELL, files, test_nmr.ATOM_SPECIES, test_nmr.FRAC, 10.0, kpts=[k], xc="pbe_qe",
                    ecut_rho={"nc": 40., "us": 100., "paw": 60.}[kind], nbands=28, nmr=1, **extra) as s:
            assert s.scf(**TIGHT)["converged"]
            assert s.get_i("real_gamma") == ("gpus" in extra and not any(k))
            out.append(s.nmr(q=0.012, time_reversal=tr))
    _nmr_close(*out)
    many = out[1]
    assert many["time_reversal"] == (tr and not any(k))
    work = many["work"]
    assert len(work) == len(gpus.split(","))
    assert [w["zero_rhs"] for w in work] == [72 // len(work)] * len(work)
    shifts = [w["shifted_k"] for w in work]
    assert sum(shifts) == (3 if many["time_reversal"] else 6)
    assert max(shifts) - min(shifts) <= 1


def test_nmr_independent_axes_shape():
    """When each rank owns one q=0 direction the shape term still has to
    cancel the shifted susceptibility to 1e-3 ppm after division by q²."""
    import test_nmr
    files = [test_nmr.gipaw_upf(el) for el in ("Si", "O")]
    out = []
    for kw in (dict(nmr_eig=0), dict(gpus=G3, nmr_eig=2)):
        with System(test_nmr.CELL, files, test_nmr.ATOM_SPECIES, test_nmr.FRAC, 10.0, kpts=[[0, 0, 0]],
                    xc="pbe_qe", nbands=28, nmr=1, **kw) as s:
            assert s.scf(scf_etol=1e-11, scf_rtol=1e-9, scf_max_iter=120)["converged"]
            out.append(s.nmr())
    _nmr_close(*out)


@pytest.mark.parametrize("kind,gpus", [("nc", G4), ("us", G4), ("paw", G4)])
def test_nmr_shared_eigen_corrections(kind, gpus):
    """The otherwise idle rank must solve actual correction columns. Check the occupied
    subspace indirectly through all shielding terms against independent complex LOBPCG."""
    import test_nmr
    files = ([test_nmr.gipaw_upf(el) for el in ("Si", "O")] if kind == "nc" else test_nmr._quartz_files(kind))
    out = []
    for kw in (dict(nmr_eig=0, real_gamma=0), dict(nmr_eig=2, gpus=gpus, gpu_split_rows=2, fft_batch=5)):
        with System(test_nmr.CELL, files, test_nmr.ATOM_SPECIES, test_nmr.FRAC, 10.0, kpts=[[0, 0, 0]],
                    xc="pbe_qe", ecut_rho={"nc": 40., "us": 100., "paw": 60.}[kind], nbands=28, nmr=1, **kw) as s:
            assert s.scf(**TIGHT)["converged"]
            out.append(s.nmr(q=0.012, eig_tol=2e-9))
    ref, group = out
    _nmr_close(ref, group)
    assert group["eig_residual"] <= 2e-9
    assert ref["work"][0]["eig_rhs"] == 0
    work = group["work"]
    assert sum(w["shifted_k"] for w in work) == sum(w["eig_newton"] for w in work) == 3
    assert all(w["eig_rhs"] >= 72 // len(work) for w in work)
    if len(work) == 4:
        assert work[0]["shifted_k"] == 0 and work[0]["eig_rhs"] == 18


def test_nmr_split_overlap_susceptibility():
    """The q^-2 shape term is sensitive to the shifted solves as well as q=0.
    Compare the split default to a tight, unsplit Sternheimer calculation."""
    import test_nmr
    out = []
    for kw, tol in (({}, 1e-10), (dict(gpus=G4), 1e-7)):
        with System(test_nmr.CELL, test_nmr._quartz_files("us"), test_nmr.ATOM_SPECIES, test_nmr.FRAC,
                    15.0, ecut_rho=150.0, kpts=[[0, 0, 0]], xc="pbe_qe", nbands=28, nmr=1, **kw) as s:
            assert s.scf(**TIGHT)["converged"]
            out.append(s.nmr(cg_tol=tol))
    assert out[0]["cg_residual"] <= 1e-10
    _nmr_close(*out)


@pytest.mark.slow
def test_nmr_small_q_current():
    """A tenfold smaller step amplifies roundoff in the bare current and
    exposes any discontinuity between the Gamma and shifted velocities."""
    import test_nmr
    files = [test_nmr.gipaw_upf(el) for el in ("Si", "O")]
    out = []
    for kw in ({}, dict(gpus=G4)):
        with System(test_nmr.CELL, files, test_nmr.ATOM_SPECIES, test_nmr.FRAC, 25.0,
                    kpts=[[0, 0, 0]], xc="pbe_qe", nbands=28, nmr=1, **kw) as s:
            assert s.scf(scf_etol=1e-10, scf_rtol=1e-8, scf_max_iter=110)["converged"]
            out.append(s.nmr(q=0.001, cg_tol=1e-10))
            if not kw:
                np.testing.assert_allclose(out[0]["shape"], s.nmr(q=0.01, cg_tol=1e-10)["shape"], atol=0.02)
    _nmr_close(*out)


def test_nmr_shared_reconstruction_changes():
    """Changing projector or extending the q grid must not reuse stale reconstruction data."""
    import test_nmr
    files = [test_nmr.gipaw_upf(el) for el in ("Si", "O")]
    options = [("smooth", 0.01), ("smooth", 0.025), ("step", 0.025), ("smooth", 0.01)]
    for cache in (0, 1):
        with System(test_nmr.CELL, files, test_nmr.ATOM_SPECIES, test_nmr.FRAC, 10.0, kpts=[[0, 0, 0]],
                    xc="pbe_qe", nbands=28, nmr=1, gpus=G2, table_cache=cache) as s:
            assert s.scf(**TIGHT)["converged"]
            if not cache:
                reference = [s.nmr(projector=p, q=q) for p, q in options]
                assert np.max(np.abs(reference[1]["dia"] - reference[2]["dia"])) > 1e-3
                continue
            for (p, q), ref in zip(options, reference):
                _nmr_close(ref, s.nmr(projector=p, q=q))
            for q in (0.0, -0.01, np.inf, np.nan, 1e30):
                with pytest.raises(LoupDFTError, match="NMR: q"):
                    s.nmr(q=q)
            _nmr_close(reference[0], s.nmr())


# ---- one k-point, the bands split (stage B): every GPU holds all of it, the transforms are divided ----

def _gamma(case):
    k, w = util.monkhorst_pack(1, 1, 1)
    if case == "au2_us":
        st = dict(cell=5.7525 * np.eye(3), species=[util.upf("Au_us")], atom_species=[0, 0],
                  frac=np.array([[0, 0, 0], [0.52, 0.47, 0.5]]))
        return st, dict(kpts=k, weights=w, symmetry=False, ecut=12.5, ecut_rho=100.0, xc="lda_pz", nbands=18,
                        smearing="marzari-vanderbilt"), {"smearing_width": 0.02}
    return (util.triclinic_sio(), dict(kpts=k, weights=w, symmetry=False, ecut=12.0, xc="pbe", nbands=14), {})


BAND_CASES = {
    # real wavefunctions on the half sphere (two bands to a transform), mixed-precision LOBPCG
    "sio_real": ("sio", dict(gpu_split_rows=2)),
    "sio_real_double": ("sio", dict(precision="double", gpu_split_rows=2)),
    # complex wavefunctions at Gamma
    "sio_complex": ("sio", dict(real_gamma=0, gpu_split_rows=2)),
    # spin: two channels per band range
    "sio_spin": ("sio", dict(nspin=2, smearing="gaussian", gpu_split_rows=2)),
    "sio_davidson": ("sio", dict(real_gamma=0, eigensolver="davidson", precision="double", gpu_split_rows=2)),
    "sio_chefsi": ("sio", dict(eigensolver="chefsi", gpu_split_rows=2)),
    # ultrasoft on a dual grid, smearing
    "au2_us": ("au2_us", dict(gpu_split_rows=2)),
    # the transforms split, the Gram products whole on every rank
    "sio_real_no_rows": ("sio", dict(gpu_split_rows=0)),
}


@pytest.mark.parametrize("name", list(BAND_CASES))
def test_band_split_gives_the_one_gpu_results(name):
    case, extra = BAND_CASES[name]
    geometry, build, scf = _gamma(case)
    build = dict(build, **extra)
    scf = dict(scf, **({"smearing_width": 0.01, "start_mag:0": 0.3} if build.get("nspin") == 2 else {}))
    one = run(geometry, build, scf)
    many = run(geometry, build, scf, gpus=G2 if name != "sio_real" else G3)
    compare(one, many)


@pytest.mark.parametrize("real", [0, 1])
def test_two_spin_ritz_problems_on_three_band_ranks(real):
    # Distinct spin blocks, odd retained width and a rank with no
    # eigensolve of its own. Exercise both real and complex coefficients.
    geometry, build, _ = _gamma("sio")
    build.update(nbands=15, real_gamma=real, nspin=2, smearing="gaussian", gpu_split_rows=2)
    scf = {"smearing_width": 0.01, "start_mag:0": 0.3}
    compare(run(geometry, build, scf), run(geometry, build, scf, gpus=G3))


def test_distributed_ritz_refuses_duplicate_devices(monkeypatch):
    geometry, build, _ = _gamma("sio")
    monkeypatch.setenv("LOUPDFT_MG_RITZ_MIN", "1")
    with pytest.raises(LoupDFTError, match="distinct GPUs|requires a CUDA build"):
        run(geometry, build, {}, gpus="0,0")


@pytest.mark.parametrize("real", [0, 1])
def test_distributed_ritz_odd_width(monkeypatch, real):
    if not os.environ.get("LOUPDFT_TEST_MG_RITZ"):
        pytest.skip("needs distinct peer-connected GPUs and cuSOLVERMg")
    geometry, build, _ = _gamma("sio")
    build.update(nbands=15, real_gamma=real)
    reference = run(geometry, build, {})
    monkeypatch.setenv("LOUPDFT_MG_RITZ_MIN", "1")
    compare(reference, run(geometry, build, {}, gpus=G2))


def test_band_split_is_chosen_for_one_k_point():
    geometry, build, _ = _gamma("sio")
    with System(**geometry, **build, gpus=G2) as s:
        assert s.get_i("ngpu") == 2 and s.nk == 1
        assert s.gpu_layout["split"] == "bands"
        assert [v["count"] for v in s.gpu_layout["ranks"]] == [7, 7]
        s.scf(**TIGHT)
    with pytest.raises(LoupDFTError, match="one k-point only"):
        System(**util.silicon(), ecut=8.0, kpts=[[0, 0, 0], [0.5, 0, 0]], gpus=G2, gpu_split="bands")


def test_band_split_engages_gram_and_rotation_splits():
    geometry, build, _ = _gamma("sio")
    with System(**geometry, **build, gpus=G2, gpu_split_rows=2, profile=1) as s:
        s.scf(**TIGHT)
        prof_on = s.profile()
    assert "wave_gemm: split gram" in prof_on
    assert "wave_gemm: grouped Gram sum" in prof_on
    assert "wave_gemm: split rotate" in prof_on
    assert "wave_gemm: split rotate partial" in prof_on
    assert "wave_gemm: paired gather" in prof_on
    assert "project out: owned columns" in prof_on
    with System(**geometry, **build, gpus=G2, gpu_split_rows=0, profile=1) as s:
        s.scf(**TIGHT)
        prof_off = s.profile()
    assert "wave_gemm: split gram" not in prof_off
    assert "wave_gemm: grouped Gram sum" not in prof_off
    assert "wave_gemm: split rotate" not in prof_off
    assert "wave_gemm: split rotate partial" not in prof_off
    assert "wave_gemm: paired gather" not in prof_off
    assert "project out: owned columns" not in prof_off
