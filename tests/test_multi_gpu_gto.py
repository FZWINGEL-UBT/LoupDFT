"""Multi-GPU molecular GTO engine tests (PLAN.md section 15.1, stage D).

On a single GPU the group's ranks share card 0 (gpus="0,0" and "0,0,0", exercising the peer-copy collective path).
Set LOUPDFT_TEST_GPUS2 / LOUPDFT_TEST_GPUS3 (e.g. "0,1" and "0,1,2") on a multi-GPU node to exercise NCCL/RCCL.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import df, dft, gto  # noqa: E402

from loupdft.gto import DensityFit  # noqa: E402
from loupdft.gto_mgpu import _arena_limit, _partition, parse_gpus  # noqa: E402
from loupdft.gto_scf import NativeRKS  # noqa: E402
from loupdft.molecular_nmr import giao_shielding, shielding  # noqa: E402

G2 = os.environ.get("LOUPDFT_TEST_GPUS2", "0,0")
G3 = os.environ.get("LOUPDFT_TEST_GPUS3", "0,0,0")

H2O_SYM = ["O", "H", "H"]
H2O_POS = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 0.757, 0.586],
    [0.0, -0.757, 0.586],
])

# L-alanine geometry (Angstrom)
ALA_SYM = ["N", "C", "C", "O", "O", "C", "H", "H", "H", "H", "H", "H", "H"]
ALA_POS = np.array([
    [-1.414, 0.241, 0.289],
    [-0.088, 0.017, -0.268],
    [0.955, 0.674, 0.619],
    [0.742, 1.563, 1.415],
    [2.203, 0.165, 0.436],
    [0.140, -1.487, -0.453],
    [-1.630, 1.230, 0.340],
    [-1.491, -0.140, 1.224],
    [0.024, 0.517, -1.238],
    [2.826, 0.653, 0.999],
    [1.132, -1.675, -0.873],
    [-0.606, -1.917, -1.124],
    [0.068, -2.008, 0.506],
])


@pytest.fixture(autouse=True)
def _release_gpu_between_tests():
    yield
    gc.collect()


def test_uneven_memory_budget_with_duplicates():
    gib = 1 << 30
    memory = {2: (12 * gib, 20 * gib), 5: (5 * gib, 10 * gib)}
    assert _arena_limit([2, 2, 5], memory, gib // 4) == 4 * gib - gib // 4
    assert _arena_limit([5, 2, 5], memory, gib // 4) == 2 * gib - gib // 4
    assert _arena_limit([5, 5], {5: (gib, 10 * gib)}, 1) < 0


def test_mgpu_selection_and_guards(monkeypatch):
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS)
    monkeypatch.setenv("LOUPDFT_GTO_GPUS", G2)
    assert parse_gpus(1) == [0]
    assert parse_gpus(None) == list(map(int, G2.split(",")))
    for bad in ("0,", "0,,0", [-1], "0bad", [1.5], -1):
        with pytest.raises(ValueError):
            parse_gpus(bad)
    single = DensityFit(mol, aux, gpus=G2.split(",")[-1])
    assert single.mgpu_backend == "single"
    assert single.gpu_layout["ranks"][0]["gpu"] == int(G2.split(",")[-1])
    with pytest.raises(ValueError, match="k_local"):
        NativeRKS(mol, k_local=1e-5)
    for option in (dict(omega=.42), dict(omega=-.42), dict(compress=1.e-6)):
        with pytest.raises(NotImplementedError, match="multi-GPU"):
            DensityFit(mol, aux, **option)
    with pytest.raises(MemoryError, match="GiB/rank"):
        DensityFit(mol, aux, arena_gib=1e5)
    from loupdft._lib import LoupDFTError
    with pytest.raises(LoupDFTError, match="single-GPU stored dense DF"):
        DensityFit(mol, aux)._screened_target(np.eye(mol.nao, mol.nelectron // 2))
    with pytest.raises(NotImplementedError, match="dense"):
        DensityFit(mol, aux, fit_method="local")
    monkeypatch.setenv("LOUPDFT_GTO_DIRECT", "1")
    with pytest.raises(ValueError, match="placement"):
        DensityFit(mol, aux)


@pytest.mark.parametrize("omega", [.42, -.42])
def test_explicit_ordinal_preserves_signed_metric(omega):
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS, basis="sto-3g")
    fit = DensityFit(mol, aux, gpus=[int(G2.split(",")[-1])], omega=omega, compress=1e-6)
    with aux.with_range_coulomb(omega):
        metric = aux.intor("int2c2e")
    np.testing.assert_allclose(fit.metric, metric, atol=1e-10, rtol=1e-10)
    layout = fit.gpu_layout["ranks"][0]
    assert layout["raw"] == aux.nao
    assert layout["fitted"] == fit.naux == np.count_nonzero(np.linalg.eigvalsh(metric) > 1e-6)


def test_distributed_grid_response_and_unsupported_derivatives():
    from pyscf import scf

    from loupdft._lib import LoupDFTError
    from loupdft.gto_grad import _atom_of, becke_radii_table
    from loupdft.tenxc import imaginary_freq_quadrature

    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS, basis="sto-3g")
    grid = dft.gen_grid.Grids(mol)
    grid.level = 0
    grid.build()
    ref = DensityFit(mol, aux, gpus=[])
    mg = DensityFit(mol, aux, gpus=G2)
    x = np.random.default_rng(108).normal(scale=.2, size=(mol.nao, 3))
    # Preserve the caller's atom/weight order through both the rank split and local spatial sort.
    order = np.random.default_rng(111).permutation(len(grid.weights))
    args = (mol.atom_coords(), _atom_of(mol), grid.atm_idx[order], grid.quadrature_weights[order],
            becke_radii_table(grid))
    for fit in (ref, mg):
        fit.set_grid(grid.coords[order], grid.weights[order], block=256)
    for kind in ("pbe", "r2scan"):
        e, g = ref.xc_grad(x, kind, .75, 1., *args)
        em, gm = mg.xc_grad(x, kind, .75, 1., *args)
        np.testing.assert_allclose(em, e, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(gm, g, atol=1.e-10, rtol=0)
    with pytest.raises(LoupDFTError, match="single-GPU"):
        mg.grad_jk(x, .25)
    # Compare distributed DF storage, not just response-node placement.
    mf = scf.RHF(mol).run()
    assert mf.converged
    nocc = mol.nelectron // 2
    eo, ev = mf.mo_energy[:nocc], mf.mo_energy[nocc:]
    om, wt = imaginary_freq_quadrature(5, ev[0] - eo[-1], ev[-1] - eo[0])
    rpa_args = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:], eo, ev, om, wt
    e_ref = ref.ri_drpa(*rpa_args)[0]
    assert e_ref < 0
    assert abs(mg.ri_drpa(*rpa_args)[0] - e_ref) < 1.e-11
    # A range-separated grid functional is independent of the full-Coulomb DF handle.
    for fit in (ref, mg):
        fit.set_xc_mode(1)
    er, _, vr = ref.vxc(kind="sr_r2scan_drpa", omega=.42, factors=x)
    em, _, vm = mg.vxc(kind="sr_r2scan_drpa", omega=.42, factors=x)
    np.testing.assert_allclose(em, er, atol=1.e-11, rtol=0)
    np.testing.assert_allclose(vm, vr, atol=1.e-10, rtol=0)
    for fit in (ref, mg):
        fit.set_xc_mode(3)
    factors = (.001 * x, 2.001 * x)
    er, _, dr = ref.vxc(kind="sr_r2scan_drpa", omega=.42, factors=factors)
    em, _, dm = mg.vxc(kind="sr_r2scan_drpa", omega=.42, factors=factors)
    np.testing.assert_allclose(em, er, atol=1.e-9, rtol=0)
    np.testing.assert_allclose(vm + dm, vr + dr, atol=1.e-7, rtol=0)


def test_group_setup_failure_releases_devices(monkeypatch):
    from loupdft._lib import LoupDFTError
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS)
    # Fail on rank 0 after every device is attached and the other ranks are waiting.
    with monkeypatch.context() as mp:
        mp.setenv("LOUPDFT_NCCL", "1")
        with pytest.raises(LoupDFTError, match="distinct GPUs"):
            DensityFit(mol, aux, gpus="0,0")
    fit = DensityFit(mol, aux, gpus=G2)
    ref = DensityFit(mol, aux, gpus=[0])
    dm = np.eye(mol.nao)
    np.testing.assert_allclose(fit.get_j(dm), ref.get_j(dm), atol=1e-10, rtol=1e-10)


def test_group_reuse_respects_order_backend_and_live_fits(monkeypatch):
    from loupdft import release_cached_devices

    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS)
    ids = parse_gpus(G2)
    dm = np.eye(mol.nao)
    ref = DensityFit(mol, aux, gpus=[ids[0]]).get_j(dm)

    def verify(fit):
        np.testing.assert_allclose(fit.get_j(dm), ref, atol=1e-10, rtol=1e-10)

    release_cached_devices()
    try:
        # A second live fit must not borrow the first one's handles. Retire
        # the second, then change the rank order without touching the first.
        active = DensityFit(mol, aux, gpus=ids)
        verify(DensityFit(mol, aux, gpus=ids))
        verify(DensityFit(mol, aux, gpus=ids[::-1]))
        verify(DensityFit(mol, aux, gpus=ids))
        with monkeypatch.context() as mp:
            mp.setenv("LOUPDFT_NCCL", "0")
            peer = DensityFit(mol, aux, gpus=ids)
            assert peer.mgpu_backend == "peer"
            verify(peer)
        again = DensityFit(mol, aux, gpus=ids)
        assert again.mgpu_backend == active.mgpu_backend
        verify(again)
        del again
        release_cached_devices()
        verify(active)
        verify(DensityFit(mol, aux, gpus=ids))
        del active
    finally:
        release_cached_devices()


def _mol_and_aux(syms, pos, basis="def2-svp", auxbasis="def2-universal-jkfit"):
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(syms, pos)], basis=basis, unit="Angstrom", verbose=0)
    aux = df.addons.make_auxmol(mol, auxbasis)
    return mol, aux


@pytest.mark.parametrize("gpus", [[0], G3])
@pytest.mark.parametrize("lindep", [1e-9, 1e-3])
def test_device_cholesky_and_spectral_fallback(gpus, lindep, monkeypatch):
    # A small orbital space with a large, ragged auxiliary partition. A large
    # cutoff forces the rejection path to overwrite every partially built shard.
    monkeypatch.setenv("LOUPDFT_GTO_CHOLESKY_W", "1")
    # Reuse the Cartesian slab several times while the previous spherical
    # panel is being gathered. Check both triangular and dense transforms.
    if gpus == G3:
        monkeypatch.setenv("LOUPDFT_GTO_RAW_CMAX", "48")
    mol, aux = _mol_and_aux(ALA_SYM, ALA_POS, basis="sto-3g")
    fit = DensityFit(mol, aux, lindep=lindep, gpus=gpus)
    m = aux.intor_symmetric("int2c2e")
    np.testing.assert_allclose(fit.metric, m, atol=1e-10, rtol=1e-10)
    raw = df.incore.aux_e2(mol, aux).reshape(mol.nao**2, aux.nao)
    x = np.random.default_rng(59).normal(size=(mol.nao, 3))
    dm = x @ x.T
    values, vectors = np.linalg.eigh(m)
    keep = values > lindep
    v = vectors[:, keep]
    weights = v @ ((v.T @ (raw.T @ dm.ravel())) / values[keep])
    expected = (raw @ weights).reshape(dm.shape)
    np.testing.assert_allclose(fit.get_j(dm), expected, atol=1e-8, rtol=1e-9)


@pytest.mark.parametrize("gpus", [[0], G3])
@pytest.mark.parametrize("lindep", [1e-9, 1e-3])
def test_giao_metric_after_response(gpus, lindep, monkeypatch):
    # Keep B and the occupied cache alive during the first public metric query.
    monkeypatch.setenv("LOUPDFT_GTO_CHOLESKY_W", "1")
    monkeypatch.setenv("LOUPDFT_GTO_FUSE_GIAO", "1")
    mol, aux = _mol_and_aux(ALA_SYM, ALA_POS)
    fit = DensityFit(mol, aux, gpus=gpus, grid_gib=0, lindep=lindep,
                     _prepare_giao=True, _prepare_core=gpus == G3)
    co = np.random.default_rng(59).normal(size=(mol.nao, mol.nelectron // 2)) / np.sqrt(mol.nao)
    before = fit.giao_jk(co, cache_right=True)
    np.testing.assert_allclose(fit.metric, aux.intor_symmetric("int2c2e"), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(fit.giao_jk(co, cache_right=True), before, atol=1e-9, rtol=1e-9)
    # Compare against a full square of shell pairs, including for rejected pivots.
    ref = DensityFit(mol, aux, gpus=gpus, grid_gib=0, lindep=lindep)
    dm = co @ co.T
    np.testing.assert_allclose(fit.get_j(dm), ref.get_j(dm), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("lindep", [1e-9, 1e-3])
def test_giao_joint_fit_ragged_and_repeated(lindep, monkeypatch):
    # The fitting and response panels have different shell boundaries.
    # After the first contraction the same fit must work with new orbitals.
    monkeypatch.setenv("LOUPDFT_GTO_CHOLESKY_W", "1")
    monkeypatch.setenv("LOUPDFT_GTO_FUSE_GIAO", "1")
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_GTO_RAW_CMAX", "48")
    mol, aux = _mol_and_aux(ALA_SYM, ALA_POS, basis="sto-3g")
    fit = DensityFit(mol, aux, lindep=lindep, gpus=G3, _prepare_giao=True, _prepare_core=True)
    ref = DensityFit(mol, aux, lindep=lindep, gpus=G3)
    assert fit._fused_giao == (lindep == 1e-9)
    # The metric can reject the Cholesky factor after the other ranks start.
    # Both the overlapping result and a fresh evaluation must cover all eight fields.
    expected = ref._core_giao()
    for _ in range(2):
        np.testing.assert_allclose(fit._core_giao(), expected, atol=1e-11, rtol=1e-11)
    rng = np.random.default_rng(38)
    for _ in range(2):
        co = np.asfortranarray(rng.normal(size=(mol.nao, 4)) / np.sqrt(mol.nao))
        np.testing.assert_allclose(fit.get_j(co @ co.T), ref.get_j(co @ co.T), atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(fit.giao_jk(co, cache_right=True), ref.giao_jk(co, cache_right=True),
                                   atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("gpus", [G2, G3])
@pytest.mark.parametrize("cholesky_w", ["1", "0"])
def test_mgpu_df_operators_h2o(gpus, cholesky_w, monkeypatch):
    monkeypatch.setenv("LOUPDFT_GTO_CHOLESKY_W", cholesky_w)
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS, basis="def2-tzvp")
    rng = np.random.default_rng(42)
    nao = mol.nao
    nocc = mol.nelectron // 2
    co = rng.standard_normal((nao, nocc))
    dm = 2.0 * (co @ co.T)
    xs = [rng.standard_normal((nao, nocc)) for _ in range(3)]

    ref = DensityFit(mol, aux)
    mg = DensityFit(mol, aux, gpus=gpus)

    ranks = mg.gpu_layout["ranks"]
    assert mg.mgpu_backend in ("peer", "nccl", "rccl")
    assert [x["gpu"] for x in ranks] == list(map(int, gpus.split(",")))
    from loupdft.gto import shells_from_mol
    fitted, raw, _ = _partition(mg.naux, len(ranks), shells_from_mol(aux)[0][:, 0].tolist())
    assert [x["fitted"] for x in ranks] == fitted
    assert [x["raw"] for x in ranks] == raw
    assert sum(fitted) == sum(raw) == mg.naux
    assert max(fitted) - min(fitted) <= 1
    np.testing.assert_allclose(mg.get_j(dm), ref.get_j(dm), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.get_k(dm), ref.get_k(dm), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.get_k_factors(co), ref.get_k_factors(co), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.get_k_factors(xs[0], xs[1]), ref.get_k_factors(xs[0], xs[1]), atol=1e-10, rtol=1e-10)

    # exchange_right (FP64, anti=False and anti=True)
    ref.set_k_right(co)
    mg.set_k_right(co)
    np.testing.assert_allclose(mg.get_k_right(xs, anti=False), ref.get_k_right(xs, anti=False), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.get_k_right(xs, anti=True), ref.get_k_right(xs, anti=True), atol=1e-10, rtol=1e-10)

    # FP32 K and exchange_right
    ref.set_k_single(True)
    mg.set_k_single(True)
    np.testing.assert_allclose(mg.get_k_factors(co), ref.get_k_factors(co), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(mg.get_k_right(xs, anti=True), ref.get_k_right(xs, anti=True), atol=1e-5, rtol=1e-5)
    ref.set_k_single(False)
    mg.set_k_single(False)

    # GIAO J and K: exact in FP64 (< 1e-10) and consistent in default FP32
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    vj_r, vk_r = ref.giao_jk(co)
    vj_m, vk_m = mg.giao_jk(co)
    np.testing.assert_allclose(vj_m, vj_r, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(vk_m, vk_r, atol=1e-10, rtol=1e-10)
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "1")
    vj_r32, vk_r32 = ref.giao_jk(co)
    vj_m32, vk_m32 = mg.giao_jk(co)
    np.testing.assert_allclose(vj_m32, vj_r32, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(vk_m32, vk_r32, atol=5e-5, rtol=1e-4)


def test_distributed_grid_preserves_point_order_and_owners():
    from loupdft.gto_scf import _build_distributed_grid

    mol, _ = _mol_and_aux(H2O_SYM, H2O_POS)
    ref, grid = dft.gen_grid.Grids(mol), dft.gen_grid.Grids(mol)
    ref.alignment = grid.alignment = 256
    ref.level = grid.level = 1
    ref.build()
    _build_distributed_grid(grid)
    for name in ("coords", "weights", "atm_idx", "quadrature_weights"):
        np.testing.assert_array_equal(getattr(grid, name), getattr(ref, name))


def test_symmetric_grid_keeps_pyscf_box_ties_byte_exact():
    from loupdft.tenxc_v7 import _build_pyscf_grids

    mol = gto.M(atom="H 0 0 -0.37; H 0 0 0.37", basis="sto-3g", verbose=0)
    ref = dft.gen_grid.Grids(mol)
    ref.level = 1
    ref.build()
    # Many distinct points near either nucleus share a box. An unstable
    # permutation preserves quadrature but changes screening and reductions.
    grid = _build_pyscf_grids(mol, ref.level)
    for name in ("coords", "weights", "atm_idx", "quadrature_weights"):
        actual, expected = getattr(grid, name), getattr(ref, name)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("gpus", [[0], G3])
def test_prepared_grid_becke_weights_and_order(gpus, monkeypatch):
    from loupdft.gto_scf import _build_distributed_grid

    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS)
    fit = DensityFit(mol, aux, gpus=gpus)
    ref, grid = dft.gen_grid.Grids(mol), dft.gen_grid.Grids(mol)
    ref.level = grid.level = 1
    ref.alignment = grid.alignment = 256
    ref.build()
    monkeypatch.setenv("LOUPDFT_GTO_BLOCK", "731")
    plan = _build_distributed_grid(grid, len(fit.gpus))
    if plan is None:
        pytest.skip("PySCF manages the permutation on this version")
    fit._finish_grid(grid, plan, install=True)
    for name in ("coords", "atm_idx", "quadrature_weights"):
        np.testing.assert_array_equal(getattr(grid, name), getattr(ref, name))
    np.testing.assert_allclose(grid.weights, ref.weights, atol=1e-12, rtol=2e-12)
    factor = np.random.default_rng(128).normal(size=(mol.nao, 3)) * .2
    actual = fit.vxc(factor @ factor.T, "pbe", factors=factor)
    fit.set_grid(ref.coords, ref.weights)
    expected = fit.vxc(factor @ factor.T, "pbe", factors=factor)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("natm", [17, 43, 128])
def test_becke_partial_point_tiles(natm):
    from loupdft.gto_scf import _build_distributed_grid

    # Asymmetric radii, no trailing padding, uneven point counts across ranks.
    mol = gto.M(atom=[("O" if i % 3 else "He", (2 * (i % 7), 2 * (i // 7 % 5), 2 * (i // 35)))
                      for i in range(natm)], basis="sto-3g", verbose=0)
    ref, grid = dft.gen_grid.Grids(mol), dft.gen_grid.Grids(mol)
    ref.atom_grid = grid.atom_grid = (4, 14)
    ref.prune = grid.prune = None
    ref.alignment = grid.alignment = 1
    ref.build()
    plan = _build_distributed_grid(grid, 3)
    if plan is None:
        pytest.skip("PySCF manages the permutation on this version")
    fit = DensityFit(mol, mol, gpus=G3)
    fit._finish_grid(grid, plan, install=False)
    np.testing.assert_allclose(grid.weights, ref.weights, atol=1e-12, rtol=2e-12)


@pytest.mark.parametrize("gpus", [[0], G2])
def test_exchange_cache_reclaimed_by_right_factor(gpus, monkeypatch):
    # A full-width right factor overlaps the last cached panels, but its
    # FP64 unpack workspace and the mandatory FP32 panel both still fit.
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.5")
    monkeypatch.setenv("LOUPDFT_GTO_B32CACHE", "1")
    mol, aux = _mol_and_aux(ALA_SYM, ALA_POS)
    n = mol.nao
    ranks = 1 if gpus == [0] else 2
    slab = 4 * n * n * ((aux.nao + ranks - 1) // ranks)
    arena = (3.5 * slab + 8 * aux.nao**2) / 2**30
    fit = DensityFit(mol, aux, gpus=gpus, grid_gib=0, arena_gib=arena)
    rng = np.random.default_rng(625)
    x = rng.normal(size=(n, 6)) / np.sqrt(n)
    y = rng.normal(size=(n, n)) / np.sqrt(n)
    fit.set_k_single(True)
    expected = fit.get_k_factors(x)
    fit.set_k_right(y)
    np.testing.assert_allclose(fit.get_k_factors(x), expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(fit.get_k_right([y])[0], fit.get_k_factors(y), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("gpus", [[0], G2])
@pytest.mark.parametrize("large", [False, True])
def test_grid_cache_survives_exchange_and_wider_projection(gpus, large, monkeypatch):
    # The small grid fits in the arena; the large one can keep only FP32
    # projection panels there. Exchange and wider factors may reclaim either.
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.5")
    monkeypatch.setenv("LOUPDFT_GTO_AOCACHE", "1")
    monkeypatch.setenv("LOUPDFT_GTO_B32CACHE", "1")
    mol, aux = _mol_and_aux(ALA_SYM, ALA_POS)
    fit = DensityFit(mol, aux, gpus=gpus, grid_gib=0, arena_gib=.15)
    rng = np.random.default_rng(923)
    size, block = (50003 * len(fit.gpus), 1024) if large else (1021, 193)
    coords, weights = rng.normal(size=(size, 3)), rng.random(size) / size
    fit.set_grid(coords, weights, block=block)
    x = rng.normal(size=(mol.nao, 4)) / np.sqrt(mol.nao)
    y = rng.normal(size=(mol.nao, mol.nao)) / np.sqrt(mol.nao)
    fit.set_k_single(True)
    ref = fit.vxc(factors=x)
    for a, b in zip(fit.vxc(factors=x), ref):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    k = fit.get_k_factors(x)
    for a, b in zip(fit.vxc(factors=(x, x)), ref):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-6)
    # In the opposite order, the grid can only borrow *below* exchange.
    fit.set_grid(coords, weights, block=block)
    wide = fit.vxc(factors=y)
    np.testing.assert_allclose(fit.get_k_factors(x), k, atol=1e-10, rtol=1e-10)
    fit.set_k_single(False)
    result = fit.vxc(factors=y)
    monkeypatch.setenv("LOUPDFT_GTO_AOCACHE", "0")
    fit.set_grid(coords, weights, block=block)
    for a, b in zip(result, fit.vxc(factors=y)):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    fit.set_k_single(True)
    for a, b in zip(wide, fit.vxc(factors=y)):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)


def test_mgpu_incremental_exchange_and_scf_residual(monkeypatch):
    # Partial auxiliary blocks, a reused right factor and an asymmetric XC hook's Fock.
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.15")
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS)
    fit = DensityFit(mol, aux, gpus=G2)
    rng = np.random.default_rng(42)
    co = rng.normal(size=(mol.nao, mol.nelectron // 2))
    fit.set_k_right(co)
    np.testing.assert_allclose(fit.get_k_right([co])[0], fit.get_k_factors(co), atol=1e-10, rtol=1e-10)
    # Compare against a full FP64 rebuild, not a particular ordering of FP32 products.
    reference = fit.get_k_factors(co)
    change = rng.normal(size=co.shape)
    for delta in (1e-4 * change, change, np.zeros_like(co)):
        expected = fit.get_k_factors(co + delta) - reference
        actual = fit._exchange_delta(delta)
        np.testing.assert_array_equal(actual, actual.T)
        np.testing.assert_allclose(actual, expected, atol=2e-6 * np.abs(expected).max(), rtol=0)
    np.testing.assert_allclose(fit.get_k_right([co])[0], reference, atol=1e-10, rtol=1e-10)
    f = rng.normal(size=(mol.nao, mol.nao))
    s = mol.intor_symmetric("int1e_ovlp")
    dm = 2 * co @ co.T
    np.testing.assert_allclose(fit._scf_residual(f, s, co), f @ dm @ s - s @ dm @ f, atol=1e-10, rtol=1e-10)
    view = f[::-1, :]
    np.testing.assert_allclose(fit.get_j(view), fit.get_j(view.T.copy()), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("gpus", [[0], G3])
def test_projected_giao_fields_with_empty_grid_ranks(monkeypatch, gpus):
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS)
    fit = DensityFit(mol, aux, gpus=gpus)
    fit.set_grid(np.array([[0.8, 0.4, -0.5]]), np.array([0.6]))
    rng = np.random.default_rng(59)
    co = np.asfortranarray(rng.normal(size=(mol.nao, 4)) / np.sqrt(mol.nao))
    left = rng.normal(size=(3, mol.nao, 4))
    xc = fit.vxc_giao(kind="pbe", x_scale=.75, factors=np.sqrt(2.) * co)
    np.testing.assert_allclose(fit._vxc_giao_project(co, "pbe", .75, 1.), xc @ co, atol=1e-12, rtol=1e-11)
    j, k = fit.giao_jk(co)
    for dm in (2. * co @ co.T, None):
        actual = fit._giao_jk_project(co, dm, .25)
        np.testing.assert_allclose(actual, (-j + .125 * k) @ co, atol=1e-10, rtol=1e-10)
    expected = fit.get_k_right(left) @ co
    np.testing.assert_allclose(fit._exchange_right(left, False, False, project=co), expected, atol=1e-11, rtol=1e-11)
    # General rotations expose a transpose or sign mistake that a physical
    # antisymmetric overlap alone can hide.
    rotation = rng.normal(size=(3, co.shape[1], co.shape[1]))
    expected = fit.get_k_right(2 * co @ rotation) @ co
    np.testing.assert_allclose(fit._giao_occupied(co, rotation), expected, atol=1e-11, rtol=1e-11)


def test_giao_reused_right_factor_survives_orbital_change(monkeypatch):
    # Reusing a Fortran buffer for the next field must neither hit the old
    # B Co cache nor overwrite the right factor still needed by CPHF.
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.15")
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS)
    ref = DensityFit(mol, aux, gpus=[])
    mg = DensityFit(mol, aux, gpus=G2)
    co = np.asfortranarray(np.random.default_rng(42).normal(size=(mol.nao, mol.nelectron // 2)))
    for fit in (ref, mg):
        fit.set_k_right(co)
    np.testing.assert_allclose(mg.giao_jk(co), ref.giao_jk(co), atol=1e-10, rtol=1e-10)
    co[:, 0] += .2
    np.testing.assert_allclose(mg.giao_jk(co), ref.giao_jk(co), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.get_k_right([co]), ref.get_k_right([co]), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("gpus,cart", [([0], False), (G2, True), (G3, False)])
def test_core_giao_displaced_molecule(gpus, cart):
    from loupdft.molecular_nmr import _field_integrals

    # Compare each operator before projection; changing both field signs
    # or dropping the raised f-shell component must not cancel in a trace.
    mol = gto.M(atom="O 3.2 -.72 .3; H 3.51 -.33 -.24; H 4.05 -1.02 .1",
                basis="cc-pvtz", cart=cart, verbose=0)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    fit = DensityFit(mol, aux, gpus=gpus, grid_gib=0)
    got = fit._core_giao()
    h1, s1 = _field_integrals(mol)
    np.testing.assert_allclose(got[0], mol.intor_symmetric("int1e_ovlp"), atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(got[1], mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc"),
                               atol=2e-11, rtol=2e-12)
    np.testing.assert_allclose(got[2:5], s1, atol=2e-11, rtol=2e-12)
    np.testing.assert_allclose(got[5:], h1, atol=2e-10, rtol=2e-12)


@pytest.mark.parametrize("gpus,cart,zeta", [([], False, 0.), (G2, True, 0.), (G3, False, 1.7)])
def test_nuclear_shielding_displaced_molecule(gpus, cart, zeta):
    # General contractions, high angular momentum, off-axis origins and more ranks than nuclei.
    from loupdft.molecular_nmr import _atom_terms

    basis = {"H": gto.basis.load("cc-pvtz", "H") + [[3, [.6, 1.]], [5, [.4, 1.]]]}
    mol = gto.M(atom="H 3.2 -.72 .3; H 3.51 -.33 -.24", basis=basis, cart=cart, verbose=0)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    fit = DensityFit(mol, aux, gpus=gpus, grid_gib=0)
    rng = np.random.default_rng(576)
    a = rng.normal(size=(4, mol.nao, mol.nao))
    dm = a[0] + a[0].T
    d1 = a[1:] - a[1:].transpose(0, 2, 1)
    with mol.with_rinv_zeta(zeta):
        dia, op = _atom_terms(mol, dm)
        para = np.einsum("ayuv,xvu->axy", op, d1)
        got = fit.giao_nuclei(dm.T, np.asfortranarray(d1))
    np.testing.assert_allclose(got[0], dia, atol=2e-10, rtol=2e-12)
    np.testing.assert_allclose(got[1], para, atol=2e-10, rtol=2e-12)


@pytest.mark.parametrize("cart", [False, True])
@pytest.mark.parametrize("cholesky", ["0", "1"])
def test_screened_fit_rows(cart, cholesky, monkeypatch):
    # The long separation kills interfragment shell pairs. All fragments
    # retain d shells, including off-diagonal entries within diagonal shells.
    mol, aux = _mol_and_aux(H2O_SYM * 5, np.vstack([H2O_POS + [40. * i, 0., 0.] for i in range(5)]))
    mol.cart = cart
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_GTO_CHOLESKY_W", cholesky)
    monkeypatch.setenv("LOUPDFT_GTO_RAW_CMAX", "32")
    ref = DensityFit(mol, aux, gpus=[], grid_gib=0)
    fit = DensityFit(mol, aux, gpus=G3, grid_gib=0)
    # Host B retains the complete triangle and is independent of the inverse map.
    with monkeypatch.context() as mp:
        mp.setenv("LOUPDFT_GTO_HOST_B", "1")
        dense = DensityFit(mol, aux, gpus=[], grid_gib=0)
    n = mol.nao // 5
    pairs = mol.nao * (mol.nao + 1) // 2
    assert dense.sparse_bytes == dense.dense_bytes == pairs * 8 * aux.nao
    co = np.random.default_rng(59).normal(size=(mol.nao, 4))
    dm = co @ co.T
    j, k, jk = dense.get_j(dm), dense.get_k_factors(co), dense.giao_jk(co)
    for obj, ranks in ((ref, 1), (fit, 3)):
        assert obj.dense_bytes == dense.dense_bytes
        assert obj.sparse_bytes == 5 * n * (n + 1) // 2 * 8 * aux.nao + ranks * pairs * 4
        np.testing.assert_allclose(obj.get_j(dm), j, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(obj.get_k_factors(co), k, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(obj.giao_jk(co), jk, atol=1e-8, rtol=1e-9)
    # Reuse the same workspace with the other one-centre policy. Missing
    # Cartesian dipoles must not leak into either precision's transformed fields.
    with monkeypatch.context() as mp:
        mp.setenv("LOUPDFT_GIAO_SKIP_ONE_CENTER", "0")
        mp.setenv("LOUPDFT_GIAO_F32", "1")
        j32, k32 = dense.giao_jk(co)
        for obj in (ref, fit):
            jj, kk = obj.giao_jk(co)
            np.testing.assert_allclose(jj, j32, atol=1e-8, rtol=1e-9)
            np.testing.assert_allclose(kk, k32, atol=2e-5 * np.abs(k32).max())
    left = np.random.default_rng(60).normal(size=(3, *co.shape))
    rotation = co.T @ left
    for obj in (fit, ref):
        obj.set_k_right(co)
    np.testing.assert_allclose(fit._giao_occupied(co, rotation), ref.get_k_right(2 * co @ rotation) @ co,
                               atol=1e-8, rtol=1e-9)
    for single, tol in ((False, 1e-9), (True, 1e-5)):
        for obj in (fit, ref):
            obj.set_k_single(single)
        np.testing.assert_allclose(fit.get_k_right(left, anti=True), ref.get_k_right(left, anti=True),
                                   atol=tol, rtol=tol)


def test_ragged_raw_rounds_and_empty_giao_owner(monkeypatch):
    # Cartesian shell sizes 1,6,1,1 give raw partitions (s+d), (), (s+s) on three ranks.
    # Split the first rank into two rounds. The last rank's fitted P are below its entire Q slice.
    auxbasis = {"O": [[0, [3., 1.]], [2, [.8, 1.]]], "H": [[0, [1., 1.]]]}
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS, basis="sto-3g", auxbasis=auxbasis)
    monkeypatch.setenv("LOUPDFT_GTO_CHOLESKY_W", "1")
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    ref = DensityFit(mol, aux, gpus=[], grid_gib=0)
    monkeypatch.setenv("LOUPDFT_GTO_RAW_CMAX", "6")
    mg = DensityFit(mol, aux, gpus=G3, grid_gib=0)
    co = np.random.default_rng(59).normal(size=(mol.nao, mol.nelectron // 2))
    dm = 2 * co @ co.T
    np.testing.assert_allclose(mg.get_j(dm), ref.get_j(dm), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.giao_jk(co), ref.giao_jk(co), atol=1e-10, rtol=1e-10)


def test_antisymmetric_response_tail_and_empty_grid_owner():
    # Odd AO count, more than four fields and a final partial batch. Two points leave one rank idle.
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS, basis="sto-3g")
    ref = DensityFit(mol, aux, gpus=[])
    mg = DensityFit(mol, aux, gpus=G3)
    coords = np.array([[.2, -.3, .7], [-.4, .5, .1]])
    weights = np.array([.7, 1.2])
    rng = np.random.default_rng(39)
    co = rng.normal(size=(mol.nao, mol.nelectron // 2))
    xs = rng.normal(size=(5, *co.shape))
    for fit in (ref, mg):
        fit.set_grid(coords, weights)
        fit.set_snk_grid(coords, weights, overlap_fit=False)
        fit.set_k_snk_right(co)
        fit.set_k_right(co)

    raw = ref.get_k_right(xs)
    for result, expected in (
        (mg.get_k_right(xs, anti=True), raw - raw.swapaxes(1, 2)),
        (mg.get_k_snk_right(xs, anti=True), ref.get_k_snk_right(xs, anti=True)),
        (mg.vxc_giao(factors=co), ref.vxc_giao(factors=co)),
    ):
        np.testing.assert_allclose(result, expected, atol=1e-10, rtol=1e-10)
        np.testing.assert_array_equal(result, -result.swapaxes(1, 2))


def test_single_ao_antisymmetric_response():
    # Helium in a minimal basis has no off-diagonal pairs, even for a nonzero raw K.
    mol, aux = _mol_and_aux(["He"], [[0., 0., 0.]], basis="sto-3g", auxbasis={"He": [[0, [2., 1.]], [0, [.5, 1.]]]})
    mg = DensityFit(mol, aux, gpus=G2, grid_gib=0)
    co = np.ones((1, 1))
    mg.set_k_right(co)
    assert mg.get_k_right([co])[0, 0, 0] > 0
    np.testing.assert_array_equal(mg.get_k_right([co], anti=True), np.zeros((1, 1, 1)))


@pytest.mark.parametrize("gpus", [G2, G3])
def test_mgpu_grid_and_cosx_h2o(gpus):
    mol, aux = _mol_and_aux(H2O_SYM, H2O_POS, basis="def2-tzvp")
    rng = np.random.default_rng(7)
    nao = mol.nao
    nocc = mol.nelectron // 2
    co = rng.standard_normal((nao, nocc))
    co2 = co + 0.02 * rng.standard_normal((nao, nocc))
    xs = [rng.standard_normal((nao, nocc)) for _ in range(3)]
    s_exact = mol.intor_symmetric("int1e_ovlp")

    grids = dft.gen_grid.Grids(mol)
    grids.level = 2
    grids.build()

    ref = DensityFit(mol, aux)
    mg = DensityFit(mol, aux, gpus=gpus)

    # XC grid: plain, incremental modes 1/2/3, and GIAO
    ref.set_grid(grids.coords, grids.weights)
    mg.set_grid(grids.coords, grids.weights)
    for kind in ("lda", "pbe"):
        e_r, n_r, v_r = ref.vxc(None, kind, 0.75, 1.0, factors=co)
        e_m, n_m, v_m = mg.vxc(None, kind, 0.75, 1.0, factors=co)
        assert abs(e_m - e_r) < 1e-11
        assert abs(n_m - n_r) < 1e-11
        np.testing.assert_allclose(v_m, v_r, atol=1e-10, rtol=1e-10)

    # Incremental XC mode 1 -> mode 3
    ref.set_xc_mode(1)
    mg.set_xc_mode(1)
    e1_r, _, v1_r = ref.vxc(None, "pbe", 0.75, 1.0, factors=co)
    e1_m, _, v1_m = mg.vxc(None, "pbe", 0.75, 1.0, factors=co)
    assert abs(e1_m - e1_r) < 1e-11
    np.testing.assert_allclose(v1_m, v1_r, atol=1e-10, rtol=1e-10)
    ref.set_xc_mode(3)
    mg.set_xc_mode(3)
    e3_r, _, dv3_r = ref.vxc(None, "pbe", 0.75, 1.0, factors=(co2 - co, co2 + co))
    e3_m, _, dv3_m = mg.vxc(None, "pbe", 0.75, 1.0, factors=(co2 - co, co2 + co))
    ref.set_xc_mode(0)
    mg.set_xc_mode(0)
    assert abs(e3_m - e3_r) < 1e-8
    np.testing.assert_allclose(v1_m + dv3_m, v1_r + dv3_r, atol=1e-6, rtol=1e-6)

    # GIAO V_xc
    vg_r = ref.vxc_giao(None, "pbe", 0.75, 1.0, factors=co)
    vg_m = mg.vxc_giao(None, "pbe", 0.75, 1.0, factors=co)
    np.testing.assert_allclose(vg_m, vg_r, atol=1e-10, rtol=1e-10)

    # COSX (sn-K): S_num, exchange, exchange_right (FP64 & FP32)
    sn_r = ref.set_snk_grid(grids.coords, grids.weights, s_exact=s_exact)
    sn_m = mg.set_snk_grid(grids.coords, grids.weights, s_exact=s_exact)
    np.testing.assert_allclose(sn_m, sn_r, atol=1e-11, rtol=1e-11)
    for key in ("grid", "cosx"):
        sizes = [r[key] for r in mg.gpu_layout["ranks"]]
        assert min(sizes) > 0 and sum(sizes) == len(grids.coords)

    np.testing.assert_allclose(mg.get_k_snk_factors(co), ref.get_k_snk_factors(co), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.get_k_snk_factors(xs[0], xs[1]), ref.get_k_snk_factors(xs[0], xs[1]),
                               atol=1e-10, rtol=1e-10)
    update = mg.get_k_snk_factors(xs[0], xs[1], update=True)
    full = ref.get_k_snk_factors(xs[0] + xs[1]) - ref.get_k_snk_factors(xs[0]) - ref.get_k_snk_factors(xs[1])
    np.testing.assert_allclose(update, full, atol=1e-9, rtol=1e-10)
    ref.set_k_snk_right(co)
    mg.set_k_snk_right(co)
    np.testing.assert_allclose(mg.get_k_snk_right(xs, anti=False), ref.get_k_snk_right(xs, anti=False),
                               atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(mg.get_k_snk_right(xs, anti=True), ref.get_k_snk_right(xs, anti=True),
                               atol=1e-10, rtol=1e-10)

    ref.set_k_single(True)
    mg.set_k_single(True)
    np.testing.assert_allclose(mg.get_k_snk_factors(co), ref.get_k_snk_factors(co), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(mg.get_k_snk_right(xs, anti=True), ref.get_k_snk_right(xs, anti=True),
                               atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("xc,k_method", [("hf", "df"), ("pbe", "df"), ("pbe0", "df"), ("pbe0", "cosx")])
def test_resident_scf_restarts_and_damped_history(monkeypatch, xc, k_method):
    mol, _ = _mol_and_aux(H2O_SYM, H2O_POS)
    opts = dict(xc=xc, gpus=G2, grid_level=2, coarse_grid_level=0, coarse_switch=1e-2, single_switch=1e-4,
                diis_start=4, diis_space=3, damping=.2, damp_cycles=5, level_shift=.12, k_method=k_method,
                conv_tol_grad=1e-7)
    monkeypatch.setenv("LOUPDFT_GTO_GPU_EIGH", "1")
    monkeypatch.setenv("LOUPDFT_GTO_RESIDENT_SCF", "0")
    ref = NativeRKS(mol, **opts)
    ref.kernel()
    monkeypatch.setenv("LOUPDFT_GTO_RESIDENT_SCF", "1")
    mf = NativeRKS(mol, **opts)
    mf.kernel()
    assert ref.converged and mf.converged and mf.resident_scf and not ref.resident_scf
    assert mf.cycles > mf.diis_space and mf.single_cycles > 0
    assert (mf.coarse_cycles > 0) == (xc != "hf")
    np.testing.assert_allclose(mf.e_tot, ref.e_tot, atol=1e-10, rtol=0)
    np.testing.assert_allclose(mf.make_rdm1(), ref.make_rdm1(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(mf.mo_energy, ref.mo_energy, atol=1e-7, rtol=0)
    if xc != "hf":
        assert abs(mf.nelec_grid - ref.nelec_grid) < 1e-7


def test_resident_scf_iteration_limit_and_reuse(monkeypatch):
    # The last orbitals must diagonalize the *unshifted*, unmixed Fock.
    mol, _ = _mol_and_aux(H2O_SYM, H2O_POS)
    opts = dict(gpus=G2, xc="pbe0", grid_level=1, max_cycle=1, level_shift=.6, diis_space=1)
    monkeypatch.setenv("LOUPDFT_GTO_GPU_EIGH", "1")
    monkeypatch.setenv("LOUPDFT_GTO_RESIDENT_SCF", "0")
    ref = NativeRKS(mol, **opts)
    ref.kernel()
    monkeypatch.setenv("LOUPDFT_GTO_RESIDENT_SCF", "1")
    mf = NativeRKS(mol, **opts).build()
    mf.kernel()
    assert not mf.converged and mf.resident_scf and mf.cycles == 1
    np.testing.assert_allclose(mf.e_tot, ref.e_tot, atol=1e-10, rtol=0)
    np.testing.assert_allclose(mf.mo_energy, ref.mo_energy, atol=1e-9, rtol=0)
    dm = mf.make_rdm1()
    mf.max_cycle, mf.diis_space = 60, 6
    mf.kernel(dm0=dm)
    assert mf.converged and mf.e_tot < ref.e_tot
    np.testing.assert_allclose(mf.mo_coeff.T @ mf.s @ mf.mo_coeff, np.eye(mol.nao), atol=1e-10)


@pytest.mark.parametrize("gpus", [[0], G2])
@pytest.mark.parametrize("method,fp32", [("df", "0"), ("df", "1"), ("cosx", "1")])
def test_giao_resident_workflow(monkeypatch, gpus, method, fp32):
    mol, _ = _mol_and_aux(H2O_SYM, H2O_POS)
    opts = dict(gpus=gpus, xc="pbe0", k_method=method, grid_level=2, coarse_grid_level=0,
                coarse_switch=1e-2, single_switch=1e-4, conv_tol_grad=1e-7)
    monkeypatch.setenv("LOUPDFT_CPHF_F32", fp32)
    monkeypatch.setenv("LOUPDFT_GTO_GPU_EIGH", "1")
    monkeypatch.setenv("LOUPDFT_GTO_RESIDENT_SCF", "0")
    monkeypatch.setenv("LOUPDFT_GTO_GPU_CPHF", "0")
    ref = NativeRKS(mol, **opts)
    ref.kernel()
    expected, old = giao_shielding(ref, return_parts=True)
    monkeypatch.delenv("LOUPDFT_GTO_RESIDENT_SCF")
    monkeypatch.delenv("LOUPDFT_GTO_GPU_CPHF")
    mf = NativeRKS(mol, **opts)
    mf.kernel()
    actual, parts = giao_shielding(mf, return_parts=True)
    assert mf.resident_scf and not ref.resident_scf and ref.converged and mf.converged
    assert parts["timings"]["cphf_gpu"] and not old["timings"]["cphf_gpu"]
    assert abs(mf.e_tot - ref.e_tot) < 1e-10
    for term in ("dia", "para"):
        np.testing.assert_allclose(parts[term], old[term], atol=2e-3, rtol=0)
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=0)
    np.testing.assert_allclose(np.trace(actual - expected, axis1=1, axis2=2) / 3, 0, atol=1e-3)


def test_mgpu_hybrid_mixed_probes_loop_model():
    from loupdft.tenxc_v9_loops import LoopConfig
    from loupdft.tenxc_v9_magnetic import MagneticModel, MagneticProbes

    mol, _ = _mol_and_aux(H2O_SYM, H2O_POS, basis="6-31g")
    # Uneven partition of point and finite-width observations, including
    # off-nuclear centres beyond the last atom and model source tensors.
    probes = MagneticProbes(np.vstack((mol.atom_coords(), [.5, -.8, .3], [-.4, .1, 1.2])),
                            [0., .3, 0., 1.2, 0.])
    model = MagneticModel(compensated={"point": .03, "current": .08}, susceptibility={"anisotropy": .02})

    def evaluate(gpus, ranks):
        mf = NativeRKS(mol, gpus=gpus, xc="pbe0", k_method="df", grid_level=1, conv_tol_grad=1e-7)
        mf.kernel()
        assert mf.converged and len(mf.fit.gpus) == ranks
        sigma, parts = giao_shielding(mf, probes=probes, loop=LoopConfig(), magnetic=model,
                                      tol=1e-9, return_parts=True)
        assert parts["hybrid"] and parts["timings"]["cphf_gpu"] and parts["timings"]["loop_triangles"] > 0
        assert sigma.shape == (5, 3, 3) and np.isfinite(sigma).all()
        assert np.linalg.norm(sigma - parts["magnetic"]["base"]) > 1e-4
        return sigma, parts["dia"], parts["para"]

    expected = evaluate([0], 1)
    actual = evaluate(G2, 2)
    for result, reference in zip(actual, expected):
        np.testing.assert_allclose(result, reference, atol=2e-3, rtol=0)


@pytest.mark.parametrize("gpus", [[0], G3])
@pytest.mark.parametrize("tf32", ["0", "1"])
def test_device_cphf_zero_axis_and_refinement_limit(monkeypatch, gpus, tf32):
    # Force ragged P panels, including in the in-core FP32 exchange path.
    monkeypatch.setenv("LOUPDFT_GTO_UNPACK_MB", "0.05")
    monkeypatch.setenv("LOUPDFT_CPHF_TF32", tf32)
    mol, _ = _mol_and_aux(H2O_SYM, H2O_POS)
    mf = NativeRKS(mol, gpus=gpus, xc="hf")
    mf.kernel()
    nocc = mol.nelectron // 2
    co, cv = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    mf.fit.set_k_right(co)
    rhs = np.zeros((3, cv.shape[1], nocc))
    rhs[1:] = np.random.default_rng(42).normal(size=rhs[1:].shape)
    args = (mf.mo_coeff, mf.mo_energy, rhs, mf.hyb, 1e-9)
    with pytest.warns(UserWarning, match="not converged"):
        partial, steps = mf.fit._cphf(*args, 0, False, False)
    assert steps == 0
    np.testing.assert_array_equal(partial, np.zeros_like(rhs))
    u, steps = mf.fit._cphf(*args, 50, False, False)
    assert steps > 0
    np.testing.assert_array_equal(u[0], np.zeros_like(u[0]))
    k = mf.fit.get_k_right(2 * (cv @ u), anti=True)
    gaps = mf.mo_energy[nocc:, None] - mf.mo_energy[None, :nocc]
    residual = gaps * u - 0.5 * (cv.T @ k @ co) - rhs
    assert np.linalg.norm(residual) < 1e-9 * np.linalg.norm(rhs)
    single, _ = mf.fit._cphf(mf.mo_coeff, mf.mo_energy, rhs, mf.hyb, 1e-7, 50, True, False)
    np.testing.assert_array_equal(single[0], np.zeros_like(single[0]))
    k = mf.fit.get_k_right(2 * (cv @ single), anti=True)
    residual = gaps * single - 0.5 * (cv.T @ k @ co) - rhs
    assert np.linalg.norm(residual) < 3e-7 * np.linalg.norm(rhs)


@pytest.mark.parametrize("k_method", ["df", "cosx"])
@pytest.mark.parametrize("gpus", [G2, G3])
def test_mgpu_scf_and_nmr_h2o(k_method, gpus):
    opts_base = dict(k_method=k_method, grid_level=2)
    if k_method == "cosx":
        opts_base["cosx_grid_level"] = 1
    sig1, iso1, mf1 = shielding(H2O_SYM, H2O_POS, xc="pbe0", basis="def2-svp", grid_level=2,
                                device="native", return_mf=True,
                                scf_options={k: v for k, v in opts_base.items() if k != "grid_level"})
    sigm, isom, mfm = shielding(H2O_SYM, H2O_POS, xc="pbe0", basis="def2-svp", grid_level=2,
                                device="native", return_mf=True,
                                scf_options={**{k: v for k, v in opts_base.items() if k != "grid_level"},
                                             "gpus": gpus})
    assert mf1.fit.mgpu_backend == "single" and mfm.fit.mgpu_backend != "single"
    assert abs(mfm.e_tot - mf1.e_tot) < 1e-10
    with pytest.raises(NotImplementedError, match="single-GPU dense DF"):
        mfm.nuc_grad()
    if k_method == "cosx":
        with pytest.raises(NotImplementedError, match="COSX"):
            mf1.nuc_grad()
    np.testing.assert_allclose(isom, iso1, atol=1e-3)
    np.testing.assert_allclose(sigm, sig1, atol=2e-3)


@pytest.mark.parametrize("k_method", ["df", "cosx"])
def test_mgpu_scf_and_nmr_alanine(k_method):
    extra = {"k_method": k_method}
    if k_method == "cosx":
        extra["cosx_grid_level"] = 1
    sig1, iso1, mf1 = shielding(ALA_SYM, ALA_POS, xc="pbe0", basis="def2-svp", grid_level=2,
                                device="native", return_mf=True, scf_options=extra)
    sigm, isom, mfm = shielding(ALA_SYM, ALA_POS, xc="pbe0", basis="def2-svp", grid_level=2,
                                device="native", return_mf=True, scf_options={**extra, "gpus": G2})
    assert mf1.fit.mgpu_backend == "single" and mfm.fit.mgpu_backend != "single"
    assert abs(mfm.e_tot - mf1.e_tot) < 1e-10
    with pytest.raises(NotImplementedError, match="single-GPU dense DF"):
        mfm.nuc_grad()
    if k_method == "cosx":
        with pytest.raises(NotImplementedError, match="COSX"):
            mf1.nuc_grad()
    np.testing.assert_allclose(isom, iso1, atol=1e-3)
    np.testing.assert_allclose(sigm, sig1, atol=2e-3)
