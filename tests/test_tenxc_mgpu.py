"""Verification suite for multi-GPU TenXC v4/v6 SCF, compressed range-separated DF, UKS grid/fxc, and NMR.

Uses single-card 2-rank execution (gpus=[0, 0]) against 1-GPU reference so every test runs on both
single-GPU and multi-GPU machines while exercising the full GtoMgpu distributed code paths:
1. Range-separated & compressed distributed DensityFit(omega=0.42, compress=1e-6, gpus=[0, 0]):
   naux, get_j, get_k_factors, get_k, mo_tensor, giao_jk (J-only, K-only, J+K),
   giao_mo_tensor, giao_k_mat, and gamma_lagrangian_nmr (need_mag=True and False) parity (< 1e-11).
2. Distributed GtoMgpu UKS & fxc grid operators (gpus=[0, 0] vs 1-GPU, < 1e-10):
   vxc_uks_rs, vxc_giao_uks, fxc_set_ref / fxc_apply (proj_right=True/False) / fxc_giao (RKS),
   and fxc_set_ref_uks / fxc_apply_uks (proj_right=True/False) / fxc_giao_uks (UKS).
3. End-to-end TenXC.v4 and TenXC.v6 SCF (< 1e-10 Ha) + correlated GIAO NMR (< 1e-6 ppm) +
   correlated hyperfine (< 1e-6 MHz) parity on H2O (RKS) and CN* (UKS) with gpus=[0, 0].
"""

from __future__ import annotations

import gc
import numpy as np
import pytest

AUX = "def2-universal-jkfit"
H2O_MOL = "O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469"
CN_RAD = "C 0 0 -0.586; N 0 0 0.586"
NO2_RAD = "N 0 0 0.0; O 1.098 0 0.463; O -1.098 0 0.463"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()


# ---------------------------------------------------------------------------
# 1. Range-separated & compressed GtoMgpu DF + correlated-NMR operators
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("omega,compress", [(0.0, 0.0), (0.42, 0.0), (0.42, 1e-6)])
def test_mgpu_range_separated_compressed_fit_operators(omega, compress, monkeypatch):
    """Distributed DensityFit(gpus=[0, 0]) matches single-GPU to < 1e-11 for full, RS, and compressed fits."""
    from pyscf import df, gto
    from loupdft.gto import DensityFit

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")

    mol = gto.M(atom=H2O_MOL, basis="def2-svp", verbose=0)
    auxmol = df.addons.make_auxmol(mol, AUX)
    nao = mol.nao

    fit1 = DensityFit(mol, auxmol, fit_method="dense", omega=omega, compress=compress, grid_gib=0.0, _require_stored=True)
    fit2 = DensityFit(mol, auxmol, fit_method="dense", omega=omega, compress=compress, gpus=[0, 0], grid_gib=0.0, _require_stored=True)
    try:
        assert fit2.naux == fit1.naux
        rng = np.random.default_rng(7)
        co = rng.standard_normal((nao, 5)) * 0.3
        co_act = co[:, 1:5]
        c_core = co[:, :1]
        cv = rng.standard_normal((nao, nao - 5)) * 0.3
        dm = co @ co.T
        sym = rng.standard_normal((nao, nao)) * 0.2
        sym = 0.5 * (sym + sym.T)
        c1 = rng.standard_normal((3, nao, nao)) * 0.1
        gam0 = rng.standard_normal((fit1.naux, 4, nao - 5)) * 0.1
        gam1 = rng.standard_normal((3, fit1.naux, 4, nao - 5)) * 0.1

        # J, K, MO tensor, GIAO JK, GIAO MO tensor, GIAO K(sym), Gamma Lagrangian (need_mag=True/False)
        np.testing.assert_allclose(fit2.get_j(dm), fit1.get_j(dm), atol=1e-11)
        np.testing.assert_allclose(fit2.get_k_factors(co), fit1.get_k_factors(co), atol=1e-11)
        np.testing.assert_allclose(fit2.get_k(sym), fit1.get_k(sym), atol=1e-11)
        np.testing.assert_allclose(fit2.mo_tensor(co_act, cv), fit1.mo_tensor(co_act, cv), atol=1e-11)
        np.testing.assert_allclose(fit2.giao_mo_tensor(co_act, cv), fit1.giao_mo_tensor(co_act, cv), atol=1e-11)
        np.testing.assert_allclose(fit2.giao_k_mat(sym), fit1.giao_k_mat(sym), atol=1e-11)

        vj1, vk1 = fit1.giao_jk(co, dm=dm, need_j=True, need_k=True)
        vj2, vk2 = fit2.giao_jk(co, dm=dm, need_j=True, need_k=True)
        np.testing.assert_allclose(vj2, vj1, atol=1e-11)
        np.testing.assert_allclose(vk2, vk1, atol=1e-11)

        vj1_only, _ = fit1.giao_jk(None, dm=dm, need_j=True, need_k=False)
        vj2_only, _ = fit2.giao_jk(None, dm=dm, need_j=True, need_k=False)
        np.testing.assert_allclose(vj2_only, vj1_only, atol=1e-11)

        _, vk1_only = fit1.giao_jk(co, dm=None, need_j=False, need_k=True)
        _, vk2_only = fit2.giao_jk(co, dm=None, need_j=False, need_k=True)
        np.testing.assert_allclose(vk2_only, vk1_only, atol=1e-11)

        g1_full = fit1.gamma_lagrangian_nmr(co, co_act, c_core, cv, c1, gam0, gam1, need_mag=True)
        g2_full = fit2.gamma_lagrangian_nmr(co, co_act, c_core, cv, c1, gam0, gam1, need_mag=True)
        for a, b in zip(g1_full, g2_full):
            np.testing.assert_allclose(b, a, atol=1e-11)

        g1_0 = fit1.gamma_lagrangian_nmr(co, co_act, c_core, cv, None, gam0, None, need_mag=False)
        g2_0 = fit2.gamma_lagrangian_nmr(co, co_act, c_core, cv, None, gam0, None, need_mag=False)
        np.testing.assert_allclose(g2_0[0], g1_0[0], atol=1e-11)
        np.testing.assert_allclose(g2_0[2], g1_0[2], atol=1e-11)
        assert g2_0[1] is None and g2_0[3] is None
    finally:
        fit2.close()
        fit1.close()


# ---------------------------------------------------------------------------
# 2. Distributed GtoMgpu UKS & fxc grid operators parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xc_kind", ["sr_r2scan_ityh_drpa", "sr_r2scan_ityh_sosex"])
def test_mgpu_uks_grid_and_fxc_operators(xc_kind, monkeypatch):
    """Distributed GtoMgpu UKS vxc, vxc_giao_uks, and RKS/UKS fxc operators match 1-GPU to < 1e-10."""
    from pyscf import df, dft, gto
    from loupdft.gto import DensityFit

    mol = gto.M(atom=NO2_RAD, basis="def2-svp", spin=1, verbose=0)
    auxmol = df.addons.make_auxmol(mol, AUX)
    grids = dft.gen_grid.Grids(mol)
    grids.level = 2
    grids.build()
    nao = mol.nao

    fit1 = DensityFit(mol, auxmol, fit_method="dense", grid_gib=0.5)
    fit2 = DensityFit(mol, auxmol, fit_method="dense", gpus=[0, 0], grid_gib=0.5)
    try:
        fit1.set_grid(grids.coords, grids.weights)
        fit2.set_grid(grids.coords, grids.weights)

        rng = np.random.default_rng(19)
        na, nb = 12, 11
        ca = rng.standard_normal((nao, na)) * 0.25
        cb = rng.standard_normal((nao, nb)) * 0.25
        dma, dmb = ca @ ca.T, cb @ cb.T
        ma = rng.standard_normal((nao, nao)) * 0.05; ma = 0.5 * (ma + ma.T)
        mb = rng.standard_normal((nao, nao)) * 0.05; mb = 0.5 * (mb + mb.T)
        dxa = rng.standard_normal((nao, na)) * 0.05
        dxb = rng.standard_normal((nao, nb)) * 0.05

        # vxc_uks_rs (factors and DM) + vxc_giao_uks
        e1, n1, va1, vb1 = fit1.vxc_uks_rs(None, None, xc_kind, 0.5, 0.5, factors_a=ca, factors_b=cb, omega=0.42)
        e2, n2, va2, vb2 = fit2.vxc_uks_rs(None, None, xc_kind, 0.5, 0.5, factors_a=ca, factors_b=cb, omega=0.42)
        assert abs(e2 - e1) < 1e-11 and abs(n2 - n1) < 1e-11
        np.testing.assert_allclose(va2, va1, atol=1e-10)
        np.testing.assert_allclose(vb2, vb1, atol=1e-10)

        e1d, _, va1d, vb1d = fit1.vxc_uks_rs(dma, dmb, xc_kind, 0.5, 0.5, omega=0.42)
        e2d, _, va2d, vb2d = fit2.vxc_uks_rs(dma, dmb, xc_kind, 0.5, 0.5, omega=0.42)
        assert abs(e2d - e1d) < 1e-11
        np.testing.assert_allclose(va2d, va1d, atol=1e-10)
        np.testing.assert_allclose(vb2d, vb1d, atol=1e-10)

        gva1, gvb1 = fit1.vxc_giao_uks(ca, cb, xc_kind, 0.5, 0.5, omega=0.42)
        gva2, gvb2 = fit2.vxc_giao_uks(ca, cb, xc_kind, 0.5, 0.5, omega=0.42)
        np.testing.assert_allclose(gva2, gva1, atol=1e-10)
        np.testing.assert_allclose(gvb2, gvb1, atol=1e-10)

        # RKS fxc_set_ref / fxc_apply (dm & proj_right) / fxc_giao
        fit1.fxc_set_ref(np.sqrt(2.0) * ca)
        fit2.fxc_set_ref(np.sqrt(2.0) * ca)
        np.testing.assert_allclose(
            fit2.fxc_apply(kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dm_delta=ma, h=1e-6),
            fit1.fxc_apply(kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dm_delta=ma, h=1e-6),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            fit2.fxc_apply(kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dx=dxa, dy=ca, h=1e-6, proj_right=True),
            fit1.fxc_apply(kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dx=dxa, dy=ca, h=1e-6, proj_right=True),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            fit2.fxc_giao(ma, kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, h=1e-6),
            fit1.fxc_giao(ma, kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, h=1e-6),
            atol=1e-10,
        )

        # UKS fxc_set_ref_uks / fxc_apply_uks (dm & proj_right) / fxc_giao_uks
        fit1.fxc_set_ref_uks(ca, cb)
        fit2.fxc_set_ref_uks(ca, cb)
        fa1, fb1 = fit1.fxc_apply_uks(kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dma_delta=ma, dmb_delta=mb, h=1e-6)
        fa2, fb2 = fit2.fxc_apply_uks(kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dma_delta=ma, dmb_delta=mb, h=1e-6)
        np.testing.assert_allclose(fa2, fa1, atol=1e-10)
        np.testing.assert_allclose(fb2, fb1, atol=1e-10)

        pa1, pb1 = fit1.fxc_apply_uks(
            kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dxa=dxa, dya=ca, dxb=dxb, dyb=cb, h=1e-6, proj_right=True,
        )
        pa2, pb2 = fit2.fxc_apply_uks(
            kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, dxa=dxa, dya=ca, dxb=dxb, dyb=cb, h=1e-6, proj_right=True,
        )
        np.testing.assert_allclose(pa2, pa1, atol=1e-10)
        np.testing.assert_allclose(pb2, pb1, atol=1e-10)

        ga1, gb1 = fit1.fxc_giao_uks(ma, mb, kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, h=1e-6)
        ga2, gb2 = fit2.fxc_giao_uks(ma, mb, kind=xc_kind, x_scale=0.5, c_scale=0.5, omega=0.42, h=1e-6)
        np.testing.assert_allclose(ga2, ga1, atol=1e-10)
        np.testing.assert_allclose(gb2, gb1, atol=1e-10)
    finally:
        fit2.close()
        fit1.close()


# ---------------------------------------------------------------------------
# 3. End-to-end TenXC v4 & v6 SCF + correlated GIAO NMR (RKS & UKS, gpus=[0, 0])
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("version,geom,spin", [
    ("v4", H2O_MOL, 0),
    ("v6", H2O_MOL, 0),
    ("v6", CN_RAD, 1),
])
def test_mgpu_tenxc_scf_and_nmr_parity(version, geom, spin, monkeypatch):
    """End-to-end TenXC(gpus=[0, 0]) SCF + correlated GIAO NMR (+ hyperfine for UKS) matches 1-GPU."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=geom, basis="def2-svp", spin=spin, verbose=0)
    ctor = TenXC.v6 if version == "v6" else TenXC.v4
    kw = dict(
        auxbasis=AUX, auxbasis_corr=None, grid_level=3, conv_tol=1e-12, conv_tol_grad=1e-9,
        single_switch=None, rpa_f32=False, nomega=10,
    )
    tx1 = ctor(mol, gpus=None, **kw)
    tx1.kernel()
    tx2 = ctor(mol, gpus=[0, 0], **kw)
    tx2.kernel()
    assert tx1.converged and tx2.converged
    assert abs(tx2.e_tot - tx1.e_tot) < 1e-10

    s1 = tx1.giao_shielding(correlated=True, tol=1e-9)
    s2 = tx2.giao_shielding(correlated=True, tol=1e-9)
    assert float(np.max(np.abs(s2 - s1))) < 1e-6

    if spin != 0:
        from loupdft.tenxc_nmr_uks import correlated_hyperfine_coupling
        hf1 = correlated_hyperfine_coupling(tx1, tol=1e-9)
        hf2 = correlated_hyperfine_coupling(tx2, tol=1e-9)
        assert float(np.max(np.abs(hf2["a_fc_mhz"] - hf1["a_fc_mhz"]))) < 1e-6
        assert float(np.max(np.abs(hf2["a_sd_mhz"] - hf1["a_sd_mhz"]))) < 1e-6
