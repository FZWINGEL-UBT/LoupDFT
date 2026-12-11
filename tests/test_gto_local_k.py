"""Tests for opt-in localized-orbital DF exchange (localize_occ, get_k_local, NativeRKS(k_local=...))."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")

WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0.1 -0.76 -0.47"
ALANINE_SYMS = ["C", "C", "C", "O", "O", "N", "H", "H", "H", "H", "H", "H", "H"]
ALANINE_POS = [
    (-0.485093, 1.337707, -0.054333),
    (-0.323783, -0.164348, -0.247555),
    (1.103151, -0.648963, 0.043992),
    (1.413214, -1.730970, 0.523187),
    (2.065777, 0.199070, -0.368989),
    (-1.279420, -0.857531, 0.639899),
    (-1.521019, 1.650750, -0.225901),
    (-0.197044, 1.644569, 0.957712),
    (0.144527, 1.893533, -0.757632),
    (-0.545342, -0.435035, -1.286063),
    (2.896626, -0.262236, -0.128486),
    (-2.219944, -0.771892, 0.260003),
    (-1.051651, -1.854654, 0.644166),
]
ALANINE = [(s, p) for s, p in zip(ALANINE_SYMS, ALANINE_POS)]


def _alanine_converged():
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom=ALANINE, basis="cc-pvdz", verbose=0)
    mf = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10)
    mf.kernel()
    assert mf.converged
    co = mf.mo_coeff[:, mf.mo_occ > 0] * np.sqrt(mf.mo_occ[mf.mo_occ > 0])
    return mol, mf, co


def test_localize_occ_reproduces_density_full_rank_deficient_and_zero():
    """Cholesky localization reproduces co @ co.T for full-rank, rank-deficient, and zero factors."""
    mol, mf, co = _alanine_converged()
    fit = mf.fit
    n, nocc = co.shape

    # Full-rank occupied factor
    lo, noff, nidx, ooff = fit.localize_occ(co, thr=1e-8)
    assert lo.shape == (n, nocc)
    assert noff[0] == 0 and noff[-1] == len(nidx)
    assert ooff[0] == 0 and ooff[-1] == nocc
    assert len(noff) == len(ooff)
    assert np.all((nidx >= 0) & (nidx < n))
    dm = co @ co.T
    np.testing.assert_allclose(lo @ lo.T, dm, atol=1e-12 * np.abs(dm).max())

    # Rank-deficient factor: append linearly dependent columns so rank < co_def.shape[1]
    extra = np.column_stack([0.6 * co[:, 0] - 0.4 * co[:, 1], co[:, 2] + 0.3 * co[:, 3], np.zeros(n)])
    co_def = np.hstack([co, extra])
    dm_def = co_def @ co_def.T
    lo_def, noff_def, nidx_def, ooff_def = fit.localize_occ(co_def, thr=1e-12)
    assert lo_def.shape == (n, nocc)
    assert ooff_def[-1] == nocc and noff_def[-1] == len(nidx_def)
    np.testing.assert_allclose(lo_def @ lo_def.T, dm_def, atol=1e-12 * np.abs(dm_def).max())

    # Lower-rank subset with duplicated columns (rank = 4 < 7 columns)
    co_sub = np.hstack([co[:, :4], 0.5 * co[:, :3]])
    dm_sub = co_sub @ co_sub.T
    lo_sub, _, _, ooff_sub = fit.localize_occ(co_sub, thr=1e-12)
    assert lo_sub.shape == (n, 4) and ooff_sub[-1] == 4
    np.testing.assert_allclose(lo_sub @ lo_sub.T, dm_sub, atol=1e-12 * np.abs(dm_sub).max())

    # Zero factor (rank == 0) and empty factor (nocc == 0)
    for co_zero in (np.zeros((n, 4)), np.zeros((n, 0))):
        lo0, noff0, nidx0, ooff0 = fit.localize_occ(co_zero, thr=1e-6)
        assert lo0.shape == (n, 0)
        assert noff0.tolist() == [0] and len(nidx0) == 0 and ooff0.tolist() == [0]
        k0 = fit.get_k_local(co_zero, thr=1e-6)
        assert k0.shape == (n, n) and np.all(k0 == 0.0)


def test_get_k_local_matches_dense_fp64_and_fp32():
    """get_k_local matches get_k_factors in FP64 (<1e-11 rel at thr=1e-12), FP32 (<1e-5 rel), and at thr=1e-6."""
    _, mf, co = _alanine_converged()
    fit = mf.fit
    k_ref = fit.get_k_factors(co)
    ref_max = np.abs(k_ref).max()

    # FP64 tight threshold
    k_loc64 = fit.get_k_local(co, thr=1e-12)
    assert np.abs(k_loc64 - k_ref).max() < 1e-11 * ref_max

    # FP32 tight threshold
    fit.set_k_single(True)
    try:
        k_loc32 = fit.get_k_local(co, thr=1e-12)
    finally:
        fit.set_k_single(False)
    assert np.abs(k_loc32 - k_ref).max() < 1e-5 * ref_max

    # Practical threshold thr=1e-6
    k_loc6 = fit.get_k_local(co, thr=1e-6)
    assert np.abs(k_loc6 - k_ref).max() < 5e-4 * ref_max

    # Rank-deficient factor matches get_k_factors
    co_def = np.hstack([co, 0.5 * co[:, :3]])
    k_def_ref = fit.get_k_factors(co_def)
    k_def_loc = fit.get_k_local(co_def, thr=1e-12)
    assert np.abs(k_def_loc - k_def_ref).max() < 1e-11 * np.abs(k_def_ref).max()

    # Plays nicely with defer_j / take_j (as called in NativeRKS._veff_factor)
    dm = co @ co.T
    j_ref = fit.get_j(dm)
    fit.defer_j(dm)
    k_chk = fit.get_k_local(co, thr=1e-12)
    j_got = fit.take_j()
    np.testing.assert_allclose(j_got, j_ref, atol=1e-12 * np.abs(j_ref).max())
    assert np.abs(k_chk - k_ref).max() < 1e-11 * ref_max


@pytest.mark.parametrize("atom,single_switch", [(WATER, None), (ALANINE, None), (ALANINE, 1e-4)],
                         ids=["h2o", "alanine", "alanine_single_switch"])
def test_native_rks_k_local_matches_dense(atom, single_switch, monkeypatch):
    """NativeRKS(..., k_local=1e-8) matches dense NativeRKS on H2O and alanine."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    monkeypatch.delenv("LOUPDFT_GTO_LOCAL_K", raising=False)
    mol = gto.M(atom=atom, basis="cc-pvdz", verbose=0)
    ref = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10)
    e_ref = ref.kernel()
    loc = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10,
                    single_switch=single_switch, k_local=1e-8)
    e_loc = loc.kernel()
    assert ref.converged and loc.converged
    assert abs(e_loc - e_ref) < 1e-6


def test_env_var_engages_local_k_and_default_unchanged(monkeypatch):
    """LOUPDFT_GTO_LOCAL_K engages get_k_local; default (k_local=None, env unset) does not."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)

    # Default: k_local is None and get_k_local is never called
    monkeypatch.delenv("LOUPDFT_GTO_LOCAL_K", raising=False)
    mf_def = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3)
    assert mf_def.k_local is None
    mf_def.build()
    calls_def = 0
    orig_def = mf_def.fit.get_k_local

    def spy_def(*a, **kw):
        nonlocal calls_def
        calls_def += 1
        return orig_def(*a, **kw)

    mf_def.fit.get_k_local = spy_def
    e_def = mf_def.kernel()
    assert mf_def.converged and calls_def == 0

    # Env var set: k_local engaged and get_k_local called
    monkeypatch.setenv("LOUPDFT_GTO_LOCAL_K", "1e-8")
    mf_env = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3)
    assert mf_env.k_local == pytest.approx(1e-8)
    mf_env.build()
    calls_env = 0
    orig_env = mf_env.fit.get_k_local

    def spy_env(*a, **kw):
        nonlocal calls_env
        calls_env += 1
        return orig_env(*a, **kw)

    mf_env.fit.get_k_local = spy_env
    e_env = mf_env.kernel()
    assert mf_env.converged and calls_env > 0
    assert abs(e_env - e_def) < 1e-6

    # Explicit k_local=0.0 overrides env var
    mf_off = NativeRKS(mol, xc="pbe0", auxbasis="def2-universal-jkfit", grid_level=3, k_local=0.0)
    assert mf_off.k_local == 0.0
    mf_off.build()
    calls_off = 0
    orig_off = mf_off.fit.get_k_local

    def spy_off(*a, **kw):
        nonlocal calls_off
        calls_off += 1
        return orig_off(*a, **kw)

    mf_off.fit.get_k_local = spy_off
    e_off = mf_off.kernel()
    assert mf_off.converged and calls_off == 0
    assert abs(e_off - e_def) < 1e-10


def test_shielding_k_local_matches_dense_alanine(monkeypatch):
    """molecular_nmr.shielding(..., scf_options={'k_local': 1e-6}) on alanine matches dense DF closely."""
    from loupdft.molecular_nmr import shielding

    monkeypatch.delenv("LOUPDFT_GTO_LOCAL_K", raising=False)
    kw = dict(xc="pbe0", basis="cc-pvdz", auxbasis="def2-universal-jkfit", grid_level=3, device="native")
    s_ref, iso_ref = shielding(ALANINE_SYMS, ALANINE_POS, **kw)
    s_loc, iso_loc = shielding(ALANINE_SYMS, ALANINE_POS, scf_options={"k_local": 1e-6}, **kw)
    np.testing.assert_allclose(iso_loc, iso_ref, atol=5e-2)
    np.testing.assert_allclose(s_loc, s_ref, atol=1e-1)
