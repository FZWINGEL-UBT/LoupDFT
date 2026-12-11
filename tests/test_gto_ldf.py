"""Local density fitting (sparse 3-centre tensor, O(N^2) memory) tests against dense DF and PySCF."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")

WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47"
ETHANOL = """
C  -0.422  -0.197   0.000
C   1.084  -0.025   0.000
O  -0.988   1.106   0.000
H  -0.752  -0.753   0.885
H  -0.752  -0.753  -0.885
H   1.425   0.525  -0.885
H   1.425   0.525   0.885
H   1.556  -1.012   0.000
H  -1.946   0.996   0.000
"""


def test_ldf_full_domain_matches_dense_exact():
    """With a domain radius covering the whole molecule, local DF matches dense DF to machine precision."""
    from pyscf import df, gto

    from loupdft.gto import DensityFit

    mol = gto.M(atom=ETHANOL, basis="cc-pvdz", verbose=0)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    rng = np.random.default_rng(7)
    x = rng.standard_normal((mol.nao, 8))
    y = rng.standard_normal((mol.nao, 8))
    dm = x @ x.T
    dm_ns = x @ y.T

    dense = DensityFit(mol, aux, fit_method="dense")
    local = DensityFit(mol, aux, fit_method="local", ldf_rdom=50.0, ldf_pcut=1e-15)

    j_ref = dense.get_j(dm)
    j_loc = local.get_j(dm)
    np.testing.assert_allclose(j_loc, j_ref, atol=1e-10 * np.abs(j_ref).max())

    # Incremental J with a small density update matches dense DF as well.
    dm2 = dm + 1e-3 * (y @ y.T)
    j2_ref = dense.get_j(dm2)
    j2_loc = local.get_j(dm2)
    np.testing.assert_allclose(j2_loc, j2_ref, atol=1e-10 * np.abs(j2_ref).max())

    # Non-symmetric density J.
    jns_ref = dense.get_j(dm_ns)
    jns_loc = local.get_j(dm_ns)
    np.testing.assert_allclose(jns_loc, jns_ref, atol=1e-10 * np.abs(jns_ref).max())

    # Symmetric and asymmetric factored K, and full-density get_k.
    for a, b in [(x, None), (x, y)]:
        k_ref = dense.get_k_factors(a, b)
        k_loc = local.get_k_factors(a, b)
        np.testing.assert_allclose(k_loc, k_ref, atol=1e-9 * np.abs(k_ref).max())
    k_dm_ref = dense.get_k(dm)
    k_dm_loc = local.get_k(dm)
    np.testing.assert_allclose(k_dm_loc, k_dm_ref, atol=1e-9 * np.abs(k_dm_ref).max())
    # GIAO J^(1) and K^(1) match dense DF when domain covers whole molecule.
    vj_ref, vk_ref = dense.giao_jk(x)
    vj_loc, vk_loc = local.giao_jk(x)
    np.testing.assert_allclose(vj_loc, vj_ref, atol=1e-10 * np.abs(vj_ref).max())
    np.testing.assert_allclose(vk_loc, vk_ref, atol=1e-4 * np.abs(vk_ref).max())


@pytest.mark.parametrize("work_host", ["0", "1"])
def test_ldf_exchange_right_and_antisymmetric(work_host, monkeypatch):
    """set_k_right / get_k_right (anti=False and anti=True, FP64 and FP32, device and host work) match get_k_factors."""
    from pyscf import df, gto

    from loupdft.gto import DensityFit

    monkeypatch.setenv("LOUPDFT_GTO_HOST_WORK", work_host)
    mol = gto.M(atom=ETHANOL, basis="cc-pvdz", verbose=0)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    fit = DensityFit(mol, aux, fit_method="local")
    rng = np.random.default_rng(11)
    y = rng.standard_normal((mol.nao, 7))
    xs = [rng.standard_normal((mol.nao, 7)) for _ in range(3)]

    fit.set_k_right(y)
    kr = fit.get_k_right(xs, anti=False)
    ka = fit.get_k_right(xs, anti=True)
    for s, x in enumerate(xs):
        ref = fit.get_k_factors(x, y)
        np.testing.assert_allclose(kr[s], ref, atol=1e-11 * np.abs(ref).max())
        np.testing.assert_allclose(ka[s], ref - ref.T, atol=1e-11 * np.abs(ref).max())
        np.testing.assert_allclose(ka[s] + ka[s].T, 0.0, atol=1e-14)

    # Single-precision path (used in early SCF and CPHF CG).
    fit.set_k_single(True)
    try:
        kr32 = fit.get_k_right(xs, anti=False)
        ka32 = fit.get_k_right(xs, anti=True)
        k32 = fit.get_k_factors(xs[0], y)
    finally:
        fit.set_k_single(False)
    for s in range(len(xs)):
        np.testing.assert_allclose(kr32[s], kr[s], atol=2e-5 * np.abs(kr[s]).max())
        np.testing.assert_allclose(ka32[s], ka[s], atol=2e-5 * np.abs(ka[s]).max())
    np.testing.assert_allclose(k32, kr[0], atol=2e-5 * np.abs(kr[0]).max())


def test_ldf_sparse_bytes_and_accuracy_ethanol():
    """Default local DF uses less memory than dense DF and reproduces J, K, SCF energy, and GIAO NMR."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS
    from loupdft.molecular_nmr import giao_shielding

    mol = gto.M(atom=ETHANOL, basis="cc-pvtz", verbose=0)
    ref = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-10, conv_tol_grad=1e-7, single_switch=1e-4)
    e_ref = ref.kernel()
    sig_ref = giao_shielding(ref, tol=1e-7)
    iso_ref = np.trace(sig_ref, axis1=1, axis2=2) / 3.0

    loc = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3,
                    conv_tol=1e-10, conv_tol_grad=1e-7, single_switch=1e-4, fit_method="local")
    e_loc = loc.kernel()
    sig_loc = giao_shielding(loc, tol=1e-7)
    iso_loc = np.trace(sig_loc, axis1=1, axis2=2) / 3.0

    assert ref.fit.fit_method == "dense"
    assert ref.fit.sparse_bytes == ref.fit.dense_bytes
    assert loc.fit.fit_method == "local"
    assert 0 < loc.fit.sparse_bytes < loc.fit.dense_bytes
    assert loc.converged
    assert abs(e_loc - e_ref) / mol.natm < 1e-5
    assert np.abs(iso_loc - iso_ref).max() < 0.05


def test_memory_rescue_requires_actual_device_and_host_peak():
    from loupdft.gto import _GIB, _dense_plan, _rescue_plan

    n, aux, occ = 1200, 2450, 94
    cubic = 8 * n * aux * occ
    # Stage and unpack packing, not just stored B, determine the first direct case.
    dense = _dense_plan(n, aux, occ, 10 * _GIB, None, "auto", "auto", "auto", None, _GIB)
    assert 0 < dense.cols < aux and dense.host_work
    assert dense.host == 4 * n * (n + 1) * (aux - dense.cols) + 2 * cubic
    assert not _dense_plan(n, aux, occ, 10 * _GIB, dense.host, "auto", "auto", "auto", None, _GIB).direct
    assert _dense_plan(n, aux, occ, 10 * _GIB, dense.host - 1, "auto", "auto", "auto", None, _GIB).direct
    assert not _dense_plan(n, aux, occ, 10 * _GIB, dense.host - 1, "auto", "auto", "0", None, _GIB).direct

    def rescue(room, host, purpose="nmr"):
        return _rescue_plan(purpose, n, aux, occ, 1350, 4, _GIB, 5 * _GIB, room, host,
                            lambda: (2 * _GIB, _GIB))

    plan = rescue(16 * _GIB, cubic)
    assert plan.host_work and plan.host == cubic
    peak = plan.arena + 2 * _GIB + 8 * (n + 1350) * occ
    assert rescue(peak, cubic) == plan
    assert rescue(peak - 1, cubic) is None
    assert rescue(peak, cubic - 1) is None
    assert rescue(peak, None) is None
    assert rescue(peak, cubic, None) is None
    assert rescue(7 * _GIB, _GIB, "scf") is not None
    assert rescue(7 * _GIB, _GIB - 1, "scf") is None

    # Stored B exceeds host space, but direct still fits; no reason to change models.
    direct = _dense_plan(n, aux, occ, 10 * _GIB, 0, "auto", "auto", "auto", None, _GIB)
    assert direct.direct and not direct.host_work and direct.fits(10 * _GIB, 0)
    # A tight device budget prevents both stored and direct fits for a smaller basis,
    # whereas a screened local fit with grid exchange fits even at the upper bound.
    direct = _dense_plan(650, 1280, 51, 5 * _GIB, 10 * _GIB, "auto", "auto", "auto", None, _GIB)
    assert direct.direct and not direct.fits(5 * _GIB, 10 * _GIB)
    assert _rescue_plan("nmr", 650, 1280, 51, 720, 4, _GIB, 4 * _GIB, 5 * _GIB, 10 * _GIB,
                        lambda: (_GIB // 2, _GIB)) is not None


def test_stored_before_direct_before_memory_rescue():
    """Finite pcSseg-2 case: only the tightest budget should reach the rescue planner."""
    from loupdft.gto import _GIB, _dense_plan

    def plan(room):
        return _dense_plan(314, 582, 24, room, 8 * _GIB, "auto", "auto", "auto", None, _GIB)

    tight, ample = 3 * _GIB, 4 * _GIB
    assert plan(tight).direct and not plan(tight).fits(tight, 8 * _GIB)
    assert not plan(ample).direct and plan(ample).fits(ample, 8 * _GIB)


def test_ldf_scf_mixed_matches_fp64():
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom=ETHANOL, basis="cc-pvdz", verbose=0)
    opts = dict(fit_method="local", k_method="df", coarse_grid_level=0, coarse_switch=1e-2, conv_tol_grad=1e-7)
    pure = NativeRKS(mol, **opts)
    mixed = NativeRKS(mol, single_switch=1e-4, **opts)
    assert abs(pure.kernel() - mixed.kernel()) < 1e-8
    assert pure.converged and mixed.converged and 0 < mixed.single_cycles < mixed.cycles


def test_incremental_j_does_not_contaminate_exact_calls():
    from pyscf import df, gto
    from loupdft.gto import DensityFit

    mol = gto.M(atom=ETHANOL, basis="cc-pvdz", verbose=0)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    fit = DensityFit(mol, aux, fit_method="local")
    rng = np.random.default_rng(431)
    x = rng.normal(scale=0.15, size=(mol.nao, mol.nelectron // 2))
    d = x @ x.T
    target = d + 1e-5 * rng.normal(size=d.shape)
    ref = fit.get_j(target)
    fit.set_j_mode(3)
    fit.get_j(d)
    fit.set_j_mode(1)
    fit.get_j(d)
    fit.set_j_mode(2)
    for scale in (1e-3, 1e-4, 1e-5):
        fit.get_j(d + scale * rng.normal(size=d.shape))
    inc = fit.get_j(target)
    fit.set_j_mode(0)
    np.testing.assert_allclose(inc, ref, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fit.get_j(target), ref, rtol=0, atol=1e-10)


def test_unrelated_orbital_basis_is_not_a_rescue_candidate():
    from pyscf import gto
    from loupdft.gto import _matches_pcsseg2

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    assert not _matches_pcsseg2(mol)


def test_exact_low_level_and_keyword_precedence(monkeypatch):
    from pyscf import df, gto
    from loupdft.gto import DensityFit
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    aux = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    monkeypatch.setenv("LOUPDFT_GTO_FIT", "local")
    monkeypatch.setenv("LOUPDFT_GTO_K", "cosx")
    assert DensityFit(mol, aux).fit_method == "local"
    assert DensityFit(mol, aux, fit_method="auto").fit_method == "dense"
    assert NativeRKS(mol).cosx_grid_level == 1
    for fm, km in (("dense", "df"), ("AUTO", "auto")):
        mf = NativeRKS(mol, fit_method=fm, k_method=km).build()
        assert mf.fit.fit_method == "dense" and mf.k_method is None
    with pytest.raises(ValueError, match="k_local"):
        NativeRKS(mol, k_local=1e-6)
    with pytest.raises(ValueError, match="exact exchange"):
        NativeRKS(mol, xc="pbe")
    monkeypatch.setenv("LOUPDFT_GTO_DIRECT", "1")
    with pytest.raises(ValueError, match="DIRECT"):
        NativeRKS(mol).build()
    with pytest.raises(ValueError, match="k_local"):
        NativeRKS(mol, k_local=1e-6, fit_method="dense", k_method="df").build()


def test_ldf_env_switch_and_shielding_entry(monkeypatch):
    """LOUPDFT_GTO_FIT=local and molecular_nmr.shielding(scf_options={'fit_method': 'local'}) match dense DF."""
    from loupdft.molecular_nmr import shielding

    syms = ["O", "H", "H"]
    pos = np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]])

    _, iso_ref, mf_ref = shielding(syms, pos, xc="pbe0", basis="cc-pvtz", device="native", return_mf=True)
    assert mf_ref.fit.fit_method == "dense"

    _, iso_opt, mf_opt = shielding(syms, pos, xc="pbe0", basis="cc-pvtz", device="native", return_mf=True,
                                   scf_options={"fit_method": "local"})
    assert mf_opt.fit.fit_method == "local"
    assert abs(mf_opt.e_tot - mf_ref.e_tot) / len(syms) < 1e-5
    assert np.abs(iso_opt - iso_ref).max() < 0.01

    monkeypatch.setenv("LOUPDFT_GTO_FIT", "local")
    _, iso_env, mf_env = shielding(syms, pos, xc="pbe0", basis="cc-pvtz", device="native", return_mf=True)
    assert mf_env.fit.fit_method == "local"
    np.testing.assert_allclose(iso_env, iso_opt, atol=1e-6)
