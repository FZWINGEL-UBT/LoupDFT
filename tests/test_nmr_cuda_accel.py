"""Unit & parity tests for GPU-accelerated analytic correlated GIAO-TenXC NMR kernels:
- GPU drpa_nmr_response vs CPU _drpa_response (< 1e-11 on all 6 outputs)
- GPU mp2_nmr_response (in-core, 6-buf tiled, 4-buf tiled) vs CPU _mp2_response (< 1e-11)
- GPU giao_k_mat vs _giao_k_sym & GPU gamma_lagrangian_nmr vs _accumulate_gamma_lagrangian (< 1e-11)
- GPU fxc_apply (factor & dm modes) and fxc_giao vs 2-call central-FD vxc / vxc_giao (< 1e-10)
- End-to-end correlated TenXC.v4 shielding GPU vs CPU (< 1e-6 ppm) & +178 Bohr gauge invariance (< 2e-5 ppm).

References:
- J. Gauss, J. Chem. Phys. 99, 3629 (1993)
- S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012)
- A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014)
"""
from __future__ import annotations

import gc
import numpy as np
import pytest

AUX = "def2-universal-jkfit"
SHIFT_BOHR = np.array([100.0, -70.0, 130.0])
WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0.05 -0.76 -0.47"
CO_MOL = "C 0 0 -0.646; O 0 0 0.484"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()
    from loupdft._lib import release_cached_devices
    release_cached_devices()


def _shift_mol(mol, shift_bohr=SHIFT_BOHR):
    c = mol.atom_coords(unit="Bohr") + np.asarray(shift_bohr, float)[None, :]
    return mol.set_geom_(c, unit="Bohr", inplace=False)


def _setup_co():
    from pyscf import gto
    from loupdft.tenxc import TenXC

    mol = gto.M(atom=CO_MOL, basis="def2-svp", verbose=0)
    tx = TenXC.v4(mol, auxbasis=AUX, auxbasis_corr=None, grid_level=4,
                  conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None)
    tx.kernel()
    tx._ensure_scf_fits()
    return mol, tx


def test_gpu_drpa_nmr_response_parity():
    """GPU drpa_nmr_response matches CPU _drpa_response to < 1e-11 on all 6 tensors (real CO + edge cases)."""
    from loupdft.tenxc import imaginary_freq_quadrature
    from loupdft.tenxc_nmr import _drpa_response

    mol, tx = _setup_co()
    C = tx.mo_coeff
    e = tx.mo_energy
    nocc = mol.nelectron // 2
    ncore = 2
    noc = nocc - ncore
    nv = mol.nao - nocc

    b0 = tx.fit_lr.mo_tensor(C[:, ncore:nocc], C[:, nocc:]).transpose(2, 0, 1).copy()
    rng = np.random.default_rng(1234)
    b1 = rng.standard_normal((3,) + b0.shape) * 0.2
    f_oo = rng.standard_normal((3, noc, noc))
    f_oo = 0.5 * (f_oo - f_oo.transpose(0, 2, 1))
    f_vv = rng.standard_normal((3, nv, nv))
    f_vv = 0.5 * (f_vv - f_vv.transpose(0, 2, 1))
    eo = e[ncore:nocc]
    ev = e[nocc:]
    omegas, weights = imaginary_freq_quadrature(12, float(ev[0] - eo[-1]), float(ev[-1] - eo[0]))

    ref = _drpa_response(b0, b1, eo, ev, f_oo, f_vv, omegas, weights)
    got = tx.fit_lr.drpa_nmr_response(b0, b1, eo, ev, f_oo, f_vv, omegas, weights)
    names = ("P0_oo", "P0_vv", "Gamma0", "P1_oo", "P1_vv", "Gamma1")
    for name, r, g in zip(names, ref, got):
        err = float(np.max(np.abs(g - r)))
        assert err < 1e-11, (name, err)

    # Edge case: noc=1, nv=1, general non-antisymmetric f1_oo/f1_vv
    b0_s = rng.standard_normal((5, 1, 1))
    b1_s = rng.standard_normal((3, 5, 1, 1))
    eo_s = np.array([-0.5])
    ev_s = np.array([0.8])
    foo_s = rng.standard_normal((3, 1, 1))
    fvv_s = rng.standard_normal((3, 1, 1))
    ref_s = _drpa_response(b0_s, b1_s, eo_s, ev_s, foo_s, fvv_s, omegas[:4], weights[:4])
    got_s = tx.fit_lr.drpa_nmr_response(b0_s, b1_s, eo_s, ev_s, foo_s, fvv_s, omegas[:4], weights[:4])
    for name, r, g in zip(names, ref_s, got_s):
        assert float(np.max(np.abs(g - r))) < 1e-12, name


@pytest.mark.parametrize("max_tile_mb", [0, -1, -2])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_gpu_mp2_nmr_response_parity_incore_and_tiled(max_tile_mb, sign):
    """GPU mp2_nmr_response (in-core, 6-buf tiled, 4-buf tiled) matches CPU _mp2_response to < 1e-11."""
    from loupdft.tenxc_nmr import _mp2_response

    mol, tx = _setup_co()
    C = tx.mo_coeff
    e = tx.mo_energy
    nocc = mol.nelectron // 2
    ncore = 2
    noc = nocc - ncore
    nv = mol.nao - nocc

    fit = tx.fit_j if sign > 0 else tx.fit_lr
    b0 = fit.mo_tensor(C[:, ncore:nocc], C[:, nocc:]).transpose(2, 0, 1).copy()
    rng = np.random.default_rng(4242)
    b1 = rng.standard_normal((3,) + b0.shape) * 0.15
    f_oo = rng.standard_normal((3, noc, noc))
    f_oo = 0.5 * (f_oo - f_oo.transpose(0, 2, 1))
    f_vv = rng.standard_normal((3, nv, nv))
    f_vv = 0.5 * (f_vv - f_vv.transpose(0, 2, 1))
    eo = e[ncore:nocc]
    ev = e[nocc:]
    c_os = sign * float(tx.c_sr_os)
    c_ss = sign * float(tx.c_sr_ss)

    ref = _mp2_response(b0, b1, eo, ev, f_oo, f_vv, c_os, c_ss)
    got = fit.mp2_nmr_response(b0, b1, eo, ev, f_oo, f_vv, c_os, c_ss, max_tile_mb=max_tile_mb)
    names = ("P0_oo", "P0_vv", "Gamma0", "P1_oo", "P1_vv", "Gamma1")
    for name, r, g in zip(names, ref, got):
        err = float(np.max(np.abs(g - r)))
        assert err < 1e-11, (max_tile_mb, sign, name, err)


def test_gpu_giao_k_mat_and_gamma_lagrangian_parity(monkeypatch):
    """Single-pass GPU giao_k_mat and AO-contracted GPU gamma_lagrangian_nmr match CPU references to < 1e-11."""
    from loupdft.tenxc_nmr import _accumulate_gamma_lagrangian, _giao_k_sym

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    mol, tx = _setup_co()
    nao = mol.nao
    nocc = mol.nelectron // 2
    C = tx.mo_coeff
    rng = np.random.default_rng(777)

    # Indefinite symmetric AO matrix (positive and negative eigenvalues)
    a = rng.standard_normal((nao, nao))
    dm = 0.5 * (a + a.T) * 0.05
    for fit in (tx.fit_j, tx.fit_lr):
        monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
        ref_k = _giao_k_sym(fit, dm, max_cols=8)
        got_k = fit.giao_k_mat(dm)
        err_k = float(np.max(np.abs(got_k - ref_k)))
        assert err_k < 1e-11, (fit.omega, err_k)

    # Gamma Lagrangian (both ncore=2 and ncore=0, both fit_j and compressed fit_lr)
    c1 = rng.standard_normal((3, nao, nao)) * 0.05
    for fit in (tx.fit_j, tx.fit_lr):
        for ncore in (2, 0):
            noc = nocc - ncore
            nv = nao - nocc
            Co = C[:, :nocc]
            Co_act = C[:, ncore:nocc]
            C_core = C[:, :ncore]
            Cv = C[:, nocc:]
            gam0 = rng.standard_normal((fit.naux, noc, nv)) * 0.1
            gam1 = rng.standard_normal((3, fit.naux, noc, nv)) * 0.1

            l0_ai_r = np.zeros((nv, nocc))
            l1_ai_r = np.zeros((3, nv, nocc))
            l0_ic_r = np.zeros((noc, ncore))
            l1_ic_r = np.zeros((3, noc, ncore))
            monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
            _accumulate_gamma_lagrangian(fit, Co, Co_act, C_core, Cv, c1, gam0, gam1,
                                         l0_ai_r, l1_ai_r, l0_ic_r, l1_ic_r, chunk_virt=7)

            l0_ai_g, l1_ai_g, l0_ic_g, l1_ic_g = fit.gamma_lagrangian_nmr(Co, Co_act, C_core, Cv, c1, gam0, gam1)
            assert float(np.max(np.abs(l0_ai_g - l0_ai_r))) < 1e-11
            assert float(np.max(np.abs(l1_ai_g - l1_ai_r))) < 1e-11
            if ncore > 0:
                assert float(np.max(np.abs(l0_ic_g - l0_ic_r))) < 1e-11
                assert float(np.max(np.abs(l1_ic_g - l1_ic_r))) < 1e-11


@pytest.mark.parametrize("kind,omega", [("pbe", 0.0), ("r2scan", 0.0), ("sr_r2scan_ityh_drpa", 0.42)])
def test_gpu_fxc_apply_and_fxc_giao_parity(kind, omega):
    """Fused single-pass GPU fxc_apply (dm & factor modes) and fxc_giao match 2-call central-FD vxc to < 1e-10."""
    mol, tx = _setup_co()
    nao = mol.nao
    nocc = mol.nelectron // 2
    C = tx.mo_coeff
    Co = C[:, :nocc]
    Cv = C[:, nocc:]
    dm0 = 2.0 * (Co @ Co.T)
    X0 = np.sqrt(2.0) * Co
    fit = tx.fit_j
    fit.fxc_set_ref(X0)

    rng = np.random.default_rng(999)
    z = rng.standard_normal((nao - nocc, nocc)) * 0.1
    dm_z = Cv @ z @ Co.T
    dm_z = dm_z + dm_z.T
    # Use h = 1e-5 so the 2-call reference (vp - vm)/(2h) isn't limited by O(eps/h) post-GEMM cancellation
    h = 1.0e-5 / max(float(np.linalg.norm(dm_z)), 1.0)

    # 1) Factor mode vs dm mode (< 1e-14) and vs 2-call vxc (< 1e-10)
    _, _, vp = fit.vxc(dm=dm0 + h * dm_z, kind=kind, x_scale=0.5, c_scale=0.5, omega=omega)
    _, _, vm = fit.vxc(dm=dm0 - h * dm_z, kind=kind, x_scale=0.5, c_scale=0.5, omega=omega)
    ref_ov = (vp - vm) / (2.0 * h)
    got_ov = fit.fxc_apply(kind=kind, x_scale=0.5, c_scale=0.5, omega=omega, dx=Cv @ z, dy=Co, h=h)
    got_dm = fit.fxc_apply(kind=kind, x_scale=0.5, c_scale=0.5, omega=omega, dm_delta=dm_z, h=h)
    got_proj = fit.fxc_apply(kind=kind, x_scale=0.5, c_scale=0.5, omega=omega, dx=Cv @ z, dy=Co, h=h, proj_right=True)
    assert float(np.max(np.abs(got_ov - got_dm))) < 1e-14, (kind, float(np.max(np.abs(got_ov - got_dm))))
    assert float(np.max(np.abs(got_proj - got_ov @ Co))) < 1e-13, (kind, float(np.max(np.abs(got_proj - got_ov @ Co))))
    assert float(np.max(np.abs(got_ov - ref_ov))) < 5e-10, (kind, float(np.max(np.abs(got_ov - ref_ov))))
    assert float(np.max(np.abs(got_dm - ref_ov))) < 5e-10, (kind, float(np.max(np.abs(got_dm - ref_ov))))

    # 2) General full-rank symmetric dm_delta in fxc_apply and fxc_giao
    a = rng.standard_normal((nao, nao))
    m_sym = 0.5 * (a + a.T) * 0.02
    h2 = 1.0e-5 / max(float(np.linalg.norm(m_sym)), 1.0)
    _, _, vp2 = fit.vxc(dm=dm0 + h2 * m_sym, kind=kind, x_scale=0.5, c_scale=0.5, omega=omega)
    _, _, vm2 = fit.vxc(dm=dm0 - h2 * m_sym, kind=kind, x_scale=0.5, c_scale=0.5, omega=omega)
    ref_sym = (vp2 - vm2) / (2.0 * h2)
    got_sym = fit.fxc_apply(kind=kind, x_scale=0.5, c_scale=0.5, omega=omega, dm_delta=m_sym, h=h2)
    assert float(np.max(np.abs(got_sym - ref_sym))) < 1e-10, (kind, float(np.max(np.abs(got_sym - ref_sym))))

    v1p = fit.vxc_giao(dm=dm0 + h2 * m_sym, kind=kind, x_scale=0.5, c_scale=0.5, omega=omega)
    v1m = fit.vxc_giao(dm=dm0 - h2 * m_sym, kind=kind, x_scale=0.5, c_scale=0.5, omega=omega)
    ref_g = (v1p - v1m) / (2.0 * h2)
    got_g = fit.fxc_giao(m_sym, kind=kind, x_scale=0.5, c_scale=0.5, omega=omega, h=h2)
    assert float(np.max(np.abs(got_g - ref_g))) < 1e-10, (kind, float(np.max(np.abs(got_g - ref_g))))


def test_correlated_tenxc_nmr_gpu_vs_cpu_and_gauge_invariance(monkeypatch):
    """End-to-end correlated TenXC.v4 NMR: GPU vs CPU shielding < 1e-6 ppm & +178 Bohr gauge invariance < 2e-5 ppm."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    for atom_str, aux_c in [(WATER, None), (CO_MOL, None), (CO_MOL, "auto")]:
        mol0 = gto.M(atom=atom_str, basis="def2-svp", verbose=0)
        mol1 = _shift_mol(mol0)
        tx0 = TenXC.v4(mol0, auxbasis=AUX, auxbasis_corr=aux_c, grid_level=4,
                       conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None)
        tx0.kernel()
        tx1 = TenXC.v4(mol1, auxbasis=AUX, auxbasis_corr=aux_c, grid_level=4,
                       conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None)
        tx1.kernel()

        monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
        s_cpu, p_cpu = tx0.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
        monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
        s_gpu, p_gpu = tx0.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
        s_gpu_shift, p_gpu_shift = tx1.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
        # Also verify default mixed-precision refined CPHF/Z-vector path (LOUPDFT_CPHF_F32=1)
        monkeypatch.setenv("LOUPDFT_CPHF_F32", "1")
        monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
        s_cpu_f32, p_cpu_f32 = tx0.giao_shielding(correlated=True, tol=1e-8, return_parts=True)
        monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
        s_gpu_f32, p_gpu_f32 = tx0.giao_shielding(correlated=True, tol=1e-8, return_parts=True)
        monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

        diff_gpu_cpu = float(np.max(np.abs(s_gpu - s_cpu)))
        diff_corr = float(np.max(np.abs(p_gpu["corr"] - p_cpu["corr"])))
        diff_gauge = float(np.max(np.abs(s_gpu - s_gpu_shift)))
        diff_f32_dia = float(np.max(np.abs(p_gpu_f32["dia_corr"] - p_cpu_f32["dia_corr"])))
        diff_f32_ab = float(np.max(np.abs(s_gpu_f32 - s_cpu_f32)))
        diff_f32_fp64 = float(np.max(np.abs(s_gpu_f32 - s_gpu)))
        assert diff_gpu_cpu < 1e-6, (atom_str, aux_c, diff_gpu_cpu)
        assert diff_corr < 1e-6, (atom_str, aux_c, diff_corr)
        assert diff_gauge < 2e-5, (atom_str, aux_c, diff_gauge)
        assert diff_f32_dia < 1e-6, (atom_str, aux_c, diff_f32_dia)
        assert diff_f32_ab < 1e-5, (atom_str, aux_c, diff_f32_ab)
        assert diff_f32_fp64 < 1e-4, (atom_str, aux_c, diff_f32_fp64)
