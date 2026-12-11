"""Seminumerical exact exchange (COSX / sn-K) tests against PySCF exact K and native dense DF.

References:
  - Neese, Wennmohs, Hansen, Becker, Chem. Phys. 356, 98 (2009).
  - Izsak & Neese, J. Chem. Phys. 135, 144105 (2011).
  - Helmich-Paris, de Souza, Neese, Izsak, J. Chem. Phys. 155, 104109 (2021).
"""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")

WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0 -0.76 -0.47"
NH3 = "N 0 0 0.11; H 0 0.94 -0.26; H 0.81 -0.47 -0.26; H -0.81 -0.47 -0.26"
CH4 = "C 0 0 0; H 0.63 0.63 0.63; H -0.63 -0.63 0.63; H -0.63 0.63 -0.63; H 0.63 -0.63 -0.63"


def _make_grid(mol, level):
    from pyscf import dft
    g = dft.gen_grid.Grids(mol)
    g.level = level
    g.build()
    return g


@pytest.mark.parametrize("atom,basis,aux", [
    (WATER, "cc-pvdz", "cc-pvdz-jkfit"),
    (WATER, "cc-pvtz", "def2-universal-jkfit"),
    (NH3, "cc-pvdz", "cc-pvdz-jkfit"),
])
def test_snk_matches_exact_k_tight_and_prod(atom, basis, aux):
    """COSX K matches exact 4c PySCF K for symmetric, general, and antisymmetric factored densities."""
    from pyscf import df, gto, scf

    from loupdft.gto import DensityFit

    mol = gto.M(atom=atom, basis=basis, verbose=0)
    auxmol = df.addons.make_auxmol(mol, aux)
    fit = DensityFit(mol, auxmol)

    # Tight grid (level 4)
    g_tight = _make_grid(mol, level=4)
    s_exact = mol.intor_symmetric("int1e_ovlp")
    s_num = fit.set_snk_grid(g_tight.coords, g_tight.weights, s_exact=s_exact)
    np.testing.assert_allclose(s_num, s_exact, atol=5e-4)

    rng = np.random.default_rng(7)
    nao = mol.nao
    nocc = mol.nelectron // 2

    # 1. Symmetric positive semidefinite D = C C^T (SCF density)
    c = rng.standard_normal((nao, nocc))
    dm_sym = c @ c.T
    _, vk_sym_ref = scf.hf.get_jk(mol, dm_sym, with_j=False)
    vk_sym = fit.get_k_snk_factors(c)
    np.testing.assert_allclose(vk_sym, vk_sym.T, atol=1e-13)
    assert np.abs(vk_sym - vk_sym_ref).max() < 2e-4 * np.abs(vk_sym_ref).max()

    # get_k_snk(dm) matches get_k_snk_factors(c)
    vk_dm = fit.get_k_snk(dm_sym)
    np.testing.assert_allclose(vk_dm, vk_sym, atol=1e-12 * np.abs(vk_sym).max())

    # 2. General non-symmetric D = X Y^T
    x = rng.standard_normal((nao, nocc))
    y = rng.standard_normal((nao, nocc))
    dm_gen = x @ y.T
    _, vk_gen_ref = scf.hf.get_jk(mol, dm_gen, with_j=False, hermi=0)
    vk_gen = fit.get_k_snk_factors(x, y)
    assert np.abs(vk_gen - vk_gen_ref).max() < 5e-4 * np.abs(vk_gen_ref).max()

    # 3. Cached right factor: anti=False and anti=True (3 sets, as NMR CPHF)
    xs = [rng.standard_normal((nao, nocc)) for _ in range(3)]
    fit.set_k_snk_right(y)
    k_plain = fit.get_k_snk_right(xs, anti=False)
    k_anti = fit.get_k_snk_right(xs, anti=True)
    for s, xi in enumerate(xs):
        ref_xy = fit.get_k_snk_factors(xi, y)
        np.testing.assert_allclose(k_plain[s], ref_xy, atol=1e-12 * np.abs(ref_xy).max())
        dm_a = xi @ y.T - y @ xi.T
        np.testing.assert_allclose(k_anti[s], fit.get_k_snk(dm_a), rtol=0, atol=1e-10 * np.abs(ref_xy).max())
        np.testing.assert_allclose(k_anti[s], -k_anti[s].T, atol=1e-13)
        _, vk_a_ref = scf.hf.get_jk(mol, dm_a, with_j=False, hermi=2)
        assert np.abs(k_anti[s] - vk_a_ref).max() < 5e-4 * np.abs(vk_a_ref).max()

    # 4. FP32 mode vs FP64 mode (both symmetric and 3-set anti)
    fit.set_k_single(True)
    try:
        vk_sym32 = fit.get_k_snk_factors(c)
        k_anti32 = fit.get_k_snk_right(xs, anti=True)
    finally:
        fit.set_k_single(False)
    assert np.abs(vk_sym32 - vk_sym).max() < 2e-5 * np.abs(vk_sym).max()
    assert np.abs(k_anti32 - k_anti).max() < 2e-5 * np.abs(k_anti).max()

    # 5. Production grid (level 1): documented accuracy, and overlap fitting improves over raw COSX
    g_prod = _make_grid(mol, level=1)
    fit.set_snk_grid(g_prod.coords, g_prod.weights, s_exact=s_exact, overlap_fit=False)
    vk_raw = fit.get_k_snk_factors(c)
    fit.set_snk_grid(g_prod.coords, g_prod.weights, s_exact=s_exact, overlap_fit=True)
    vk_fit = fit.get_k_snk_factors(c)
    err_fit = np.abs(vk_fit - vk_sym_ref).max()
    err_raw = np.abs(vk_raw - vk_sym_ref).max()
    assert err_fit < 3e-3 * np.abs(vk_sym_ref).max()
    assert err_fit < err_raw


@pytest.mark.parametrize("xc,atom,basis", [
    ("pbe0", WATER, "cc-pvtz"),
    ("hf", CH4, "cc-pvdz"),
])
def test_native_rks_cosx_matches_df(xc, atom, basis):
    """NativeRKS with k_method='cosx' converges and matches dense DF energy."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf_df = NativeRKS(mol, xc=xc, auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10)
    e_df = mf_df.kernel()

    mf_cosx_tight = NativeRKS(mol, xc=xc, auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10,
                              k_method="cosx", cosx_grid_level=3)
    e_tight = mf_cosx_tight.kernel()
    assert mf_cosx_tight.converged
    assert abs(e_tight - e_df) < 2e-4

    # With single_switch (FP32 early cycles + incremental double/single refinement)
    mf_cosx_mixed = NativeRKS(mol, xc=xc, auxbasis="def2-universal-jkfit", grid_level=3, conv_tol=1e-10,
                              single_switch=1e-4, k_method="cosx", cosx_grid_level=2)
    e_mixed = mf_cosx_mixed.kernel()
    assert mf_cosx_mixed.converged
    assert abs(e_mixed - e_df) < 5e-4


def test_tuned_cosx_update_matches_full_density_and_scf():
    """Finite-grid one-sided quadrature must see both factors before projection."""
    from pyscf import gto
    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom=NH3, basis="cc-pvtz", verbose=0)
    opts = dict(k_method="cosx", cosx_grid_level="tuned", coarse_grid_level=0, coarse_switch=1e-2,
                conv_tol_grad=1e-7)
    direct = NativeRKS(mol, **opts)
    mixed = NativeRKS(mol, single_switch=1e-4, **opts)
    e0 = direct.kernel()
    e1 = mixed.kernel()
    assert direct.converged and mixed.converged and 0 < mixed.single_cycles < mixed.cycles
    assert abs(e1 - e0) < 1e-8
    np.testing.assert_allclose(mixed.make_rdm1(), direct.make_rdm1(), rtol=0, atol=2e-6)

    fit = mixed.fit
    c = mixed.mo_coeff[:, mixed.mo_occ > 0] * np.sqrt(2.0)
    d = np.random.default_rng(222).normal(scale=1e-4, size=c.shape)
    update = fit.get_k_snk_factors(d, c + 0.5 * d, update=True)
    delta = fit.get_k_snk_factors(c + d) - fit.get_k_snk_factors(c)
    np.testing.assert_allclose(update, delta, atol=1e-9, rtol=0)
    fit.set_k_snk_right(c)
    anti = fit.get_k_snk_right([d], anti=True)[0]
    np.testing.assert_allclose(anti, fit.get_k_snk(d @ c.T - c @ d.T), atol=1e-10, rtol=0)


def test_native_rks_cosx_env_and_default_unchanged(monkeypatch):
    """LOUPDFT_GTO_K=cosx opts in via env; default stays bit-identical to DF without building sn-K."""
    from pyscf import gto

    from loupdft.gto_scf import NativeRKS

    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    mf0 = NativeRKS(mol, xc="pbe0", auxbasis="cc-pvdz-jkfit", grid_level=3, conv_tol=1e-10)
    e0 = mf0.kernel()
    assert mf0.k_method is None
    assert not hasattr(mf0, "cosx_grids")

    monkeypatch.setenv("LOUPDFT_GTO_K", "cosx")
    monkeypatch.setenv("LOUPDFT_GTO_COSX_GRID", "2")
    mf1 = NativeRKS(mol, xc="pbe0", auxbasis="cc-pvdz-jkfit", grid_level=3, conv_tol=1e-10)
    e1 = mf1.kernel()
    assert mf1.k_method == "cosx"
    assert mf1.cosx_grid_level == 2
    assert mf1.converged
    assert abs(e1 - e0) < 5e-4


def test_molecular_nmr_shielding_cosx_matches_df():
    """shielding(device='native', scf_options={'k_method': 'cosx', ...}) matches dense DF on water."""
    from loupdft.molecular_nmr import shielding

    symbols = ["O", "H", "H"]
    pos = [[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]]
    s_df, iso_df = shielding(symbols, pos, xc="pbe0", basis="cc-pvtz", auxbasis="def2-universal-jkfit",
                             grid_level=3, device="native")
    s_cx, iso_cx, mf_cx = shielding(symbols, pos, xc="pbe0", basis="cc-pvtz", auxbasis="def2-universal-jkfit",
                                    grid_level=3, device="native", return_mf=True,
                                    scf_options={"k_method": "cosx", "cosx_grid_level": 2})
    assert mf_cx.k_method == "cosx"
    assert mf_cx.converged
    # O within 0.2 ppm, H within 0.05 ppm
    assert abs(iso_cx[0] - iso_df[0]) < 0.2
    assert np.abs(iso_cx[1:] - iso_df[1:]).max() < 0.05
    np.testing.assert_allclose(s_cx, s_df, atol=0.3)


def test_molecular_nmr_alanine_cosx_matches_df():
    """Alanine (13 atoms, H/C/N/O) PBE0/cc-pVDZ NMR shielding with COSX vs dense DF."""
    symbols = ["C", "C", "O", "O", "C", "N", "H", "H", "H", "H", "H", "H", "H"]
    pos = [
        [0.017, -0.025, 0.014],
        [1.519, -0.008, -0.006],
        [2.164, 0.996, -0.258],
        [2.054, -1.213, 0.278],
        [-0.562, 1.387, 0.088],
        [-0.494, -0.847, 1.119],
        [-0.270, -0.494, -0.935],
        [3.015, -1.163, 0.254],
        [-0.264, 1.981, -0.779],
        [-1.653, 1.351, 0.129],
        [-0.214, 1.894, 0.992],
        [-0.175, -1.805, 1.031],
        [-1.506, -0.858, 1.106],
    ]
    from loupdft.molecular_nmr import shielding

    s_df, iso_df = shielding(symbols, pos, xc="pbe0", basis="cc-pvdz", auxbasis="cc-pvdz-jkfit",
                             grid_level=3, device="native")
    s_cx, iso_cx, mf_cx = shielding(symbols, pos, xc="pbe0", basis="cc-pvdz", auxbasis="cc-pvdz-jkfit",
                                    grid_level=3, device="native", return_mf=True,
                                    scf_options={"k_method": "cosx", "cosx_grid_level": 1})
    assert mf_cx.converged
    assert mf_cx.k_method == "cosx"
    assert np.abs(iso_cx - iso_df).max() < 0.15
    np.testing.assert_allclose(s_cx, s_df, atol=0.25)
