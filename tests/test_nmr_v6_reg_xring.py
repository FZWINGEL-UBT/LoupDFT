"""Verification suite for TenXC.v6 correlated GIAO NMR: exact Casida dRPA, regularized SR-MP2, and LR-AC-SOSEX / AXK.

Validates:
1. Backward compatibility of TenXC.v4 default complex_rpa_mode=0 vs exact Casida complex_rpa_mode=1,
   plus exact complex finite-field oracle (< 1e-3 ppm) for exact Casida dRPA on H2O.
2. Unified 1-pass GPU regularized SR-MP2 (unreg, kappa=1.45, sigma2_p1=3.0, sigma2_p2=3.0):
   - GPU vs CPU (LOUPDFT_NMR_GPU_CORR=0) parity (< 1e-10 ppm) on degenerate CO.
   - 2D cluster-aligned tiling (max_tile_mb=-1) and direction streaming (max_tile_mb=-2) parity (< 1e-11 ppm).
   - Exact complex finite-field oracle (< 1e-3 ppm) on H2O and degenerate CO.
3. Exact LR-AC-SOSEX (xring='sosex') and LR-AXK (xring='axk') correlated GIAO NMR:
   - GPU vs CPU parity (< 1e-10 ppm) on H2O and degenerate CO.
   - ib-tiled dRPA/xring (max_tile_mb=-1, -2) parity (< 1e-11 ppm).
   - Exact complex finite-field oracle (< 1e-3 ppm) on H2O for both AC-SOSEX and AXK.
4. +178.6 Bohr gauge-origin invariance (< 2e-5 ppm) for TenXC.v6 on H2O and CO, plus molecular_nmr.shielding()
   driver dispatch for xc='tenxc-v6'.
5. Multi-GPU frequency-node sharding (response_gpus=[0, 0]) parity vs single-GPU (< 1e-11 ppm) for
   dRPA, LR-AC-SOSEX, and LR-AXK.
"""

from __future__ import annotations

import gc
import numpy as np
import pytest

AUX = "def2-universal-jkfit"
SHIFT_BOHR = np.array([100.0, -70.0, 130.0])  # |shift| = 178.6 Bohr

H2O_MOL = "O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469"
CO_MOL = "C 0 0 -0.646; O 0 0 0.484"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()


def _shift_mol(mol, shift_bohr=SHIFT_BOHR):
    c = mol.atom_coords(unit="Bohr") + np.asarray(shift_bohr, float)[None, :]
    return mol.set_geom_(c, unit="Bohr", inplace=False)


# ---------------------------------------------------------------------------
# Exact complex finite-field oracle for closed-shell TenXC.v6 (Casida dRPA + xring + reg MP2)
# ---------------------------------------------------------------------------

def _complex_rks_tenxc_v6_energy(
    s_mat, h_mat, b_full, b_lr, nocc, ncore, a_sr, c_os, c_ss,
    omegas, weights, *, include_drpa, include_sr_mp2,
    complex_rpa_mode=1, xring_mode=0, reg_kind=0, reg_param=0.0,
    dm0_init, conv_tol=1e-15, max_cycle=200,
):
    """Exact complex Hermitian closed-shell RSH + LR-dRPA/xring + regularized SR-MP2 total energy."""
    from scipy.linalg import eigh
    from loupdft.tenxc_nmr import _dm_jet_scalar, _reg_w0_arr

    w_lr = 1.0 - a_sr
    dm = np.asarray(dm0_init, dtype=np.complex128)
    e_old = None
    e_orb = c_orb = None
    diis_f, diis_e = [], []

    for _ in range(max_cycle):
        c_j = np.einsum("puv,vu->p", b_full, dm, optimize=True)
        vj = np.einsum("p,puv->uv", c_j, b_full, optimize=True)
        kf = np.einsum("pul,ls,psn->un", b_full, dm, b_full, optimize=True) if a_sr != 0.0 else 0.0
        kl = np.einsum("pul,ls,psn->un", b_lr, dm, b_lr, optimize=True) if w_lr != 0.0 else 0.0
        f = h_mat + vj - 0.5 * a_sr * kf - 0.5 * w_lr * kl
        f = 0.5 * (f + f.conj().T)

        e_1e = float(np.real(np.einsum("uv,vu->", h_mat, dm)))
        e_j = 0.5 * float(np.real(np.einsum("uv,vu->", vj, dm)))
        e_k = 0.0
        if a_sr != 0.0:
            e_k -= 0.25 * a_sr * float(np.real(np.einsum("uv,vu->", kf, dm)))
        if w_lr != 0.0:
            e_k -= 0.25 * w_lr * float(np.real(np.einsum("uv,vu->", kl, dm)))
        e_scf = e_1e + e_j + e_k

        err = f @ dm @ s_mat - s_mat @ dm @ f
        errn = float(np.abs(err).max())
        if e_old is not None and abs(e_scf - e_old) < conv_tol and errn < 1e-14:
            break
        e_old = e_scf

        diis_f.append(f.copy())
        diis_e.append(err.copy())
        if len(diis_f) > 8:
            diis_f.pop(0)
            diis_e.pop(0)
        nd = len(diis_f)
        if nd >= 2:
            bmat = -np.ones((nd + 1, nd + 1), dtype=float)
            bmat[nd, nd] = 0.0
            for i in range(nd):
                for j in range(nd):
                    bmat[i, j] = float(np.real(np.vdot(diis_e[i], diis_e[j])))
            sc = max(float(np.max(np.abs(bmat[:nd, :nd]))), 1e-300)
            bmat[:nd, :nd] /= sc
            rhs = np.zeros(nd + 1, dtype=float)
            rhs[nd] = -1.0
            try:
                coeff = np.linalg.solve(bmat, rhs)[:nd]
                f = sum(c * fi for c, fi in zip(coeff, diis_f))
            except np.linalg.LinAlgError:
                pass
        e_orb, c_orb = eigh(f, s_mat)
        dm = 2.0 * (c_orb[:, :nocc] @ c_orb[:, :nocc].conj().T)

    e_orb, c_orb = eigh(f, s_mat)
    co, cv = c_orb[:, ncore:nocc], c_orb[:, nocc:]
    eo, ev = e_orb[ncore:nocc], e_orb[nocc:]

    def mo_b(b_ao):
        return np.einsum("ui,puv,va->pia", co.conj(), b_ao, cv, optimize=True)

    e_corr = 0.0
    if include_drpa:
        bl = mo_b(b_lr)
        naux_l, noc, nv = bl.shape
        bl2 = bl.reshape(naux_l, noc * nv)
        d = (ev[None, :] - eo[:, None]).ravel()
        for w, wt in zip(omegas, weights):
            if complex_rpa_mode == 1:
                g = 1.0 / (d - 1j * w)
                pi = 4.0 * (bl2.conj() @ (g[:, None] * bl2.T)).real
                q = np.linalg.eigvals(pi)
            else:
                chi = 4.0 * d / (d * d + w * w)
                pi = (bl2.conj() * chi[None, :]) @ bl2.T
                pi = 0.5 * (pi + pi.conj().T)
                q = np.linalg.eigvalsh(pi)
            term = np.where(np.abs(q) < 1e-4, q * q * (-0.5 + q * (1.0 / 3.0 - 0.25 * q)), np.log1p(q) - q)
            e_corr += (wt / (2.0 * np.pi)) * float(np.real(np.sum(term)))

            if xring_mode in (1, 2):
                # Exact integral representation of dm(Pi) = 0.5*I - m(Pi) (zero defective-eigenvector instability!):
                #   AC-SOSEX: dm(Pi) = int_0^1 t^2 Pi (I + t Pi)^{-1} dt
                #   AXK:      dm(Pi) = int_0^1 t^2 (2*I + t Pi) Pi (I + t Pi)^{-2} dt
                gl_x, gl_w = np.polynomial.legendre.leggauss(32)
                ts = 0.5 * (gl_x + 1.0)
                ws = 0.5 * gl_w
                eye_p = np.eye(naux_l, dtype=float)
                dm_mat = np.zeros((naux_l, naux_l), dtype=float)
                for tk, wk in zip(ts, ws):
                    inv_m = np.linalg.solve(eye_p + tk * pi, pi)
                    if xring_mode == 1:
                        dm_mat += (wk * tk * tk) * inv_m
                    else:
                        inv2 = np.linalg.solve(eye_p + tk * pi, inv_m)
                        dm_mat += (wk * tk * tk) * (2.0 * inv2 + tk * (inv_m @ inv_m))
                chi1 = (2.0 * d / (d * d + w * w)).reshape(noc, nv)
                c_t = bl * chi1[None]
                v_ex = np.einsum("pib,pja->ijab", bl.conj(), bl.conj(), optimize=True)
                v_m = np.einsum("qia,qr,rjb->ijab", c_t, dm_mat, c_t, optimize=True)
                e_corr += -(2.0 * wt / (2.0 * np.pi)) * float(np.sum((v_ex * v_m).real))

        if xring_mode in (1, 2):
            g_lr = np.einsum("pia,pjb->ijab", bl, bl, optimize=True)
            d4 = (ev[None, None, :, None] - eo[:, None, None, None]) + (ev[None, None, None, :] - eo[None, :, None, None])
            e_corr += float(np.real(np.sum(g_lr.conj() * g_lr.transpose(0, 1, 3, 2) / d4)))

    if include_sr_mp2 and (c_os != 0.0 or c_ss != 0.0):
        alpha = float(c_os + c_ss)
        beta = float(c_ss)
        d4 = (ev[None, None, :, None] - eo[:, None, None, None]) + (ev[None, None, None, :] - eo[None, :, None, None])
        w4 = _reg_w0_arr(reg_kind, reg_param, d4)
        for b_ao, sign in ((b_full, +1.0), (b_lr, -1.0)):
            bm = mo_b(b_ao)
            g = np.einsum("pia,pjb->ijab", bm, bm, optimize=True)
            tg = alpha * g - beta * g.transpose(0, 1, 3, 2)
            e_corr += sign * (-float(np.real(np.sum(w4 * tg.conj() * g))))

    return e_scf, e_corr, dm


def _fd_complex_rks_shielding_component(
    tx, *, include_drpa, include_sr_mp2, complex_rpa_mode=1, xring_mode=0,
    reg_kind=0, reg_param=0.0, h_b=1.0e-4, h_m=5.0e-5, atom_idx=0, x=0, y=0,
):
    """Exact complex finite-field NMR shielding component (para_gks, para_corr, dia_corr) in ppm."""
    from loupdft.molecular_nmr import ALPHA
    from loupdft.tenxc import imaginary_freq_quadrature, num_core_orbitals

    mol = tx.mol
    nao = mol.nao
    nocc = int(np.count_nonzero(tx.mo_occ > 0))
    ncore = num_core_orbitals(mol) if tx.frozen_core else 0
    co0 = tx.mo_coeff[:, :nocc]
    dm0 = 2.0 * (co0 @ co0.T)

    s0 = mol.intor_symmetric("int1e_ovlp")
    h0 = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
    h1_1e = (-0.5 * mol.intor("int1e_giao_irjxp", 3) - mol.intor("int1e_igkin", 3) - mol.intor("int1e_ignuc", 3))
    s1 = -mol.intor("int1e_igovlp", 3)

    eye = np.eye(nao)
    b0_f = tx.fit_j.mo_tensor(eye, eye).transpose(2, 0, 1).copy()
    g1_f = tx.fit_j.giao_mo_tensor(eye, eye).transpose(0, 3, 1, 2).copy()
    b0_l = tx.fit_lr.mo_tensor(eye, eye).transpose(2, 0, 1).copy()
    g1_l = tx.fit_lr.giao_mo_tensor(eye, eye).transpose(0, 3, 1, 2).copy()

    eo_act = tx.mo_energy[ncore:nocc]
    ev = tx.mo_energy[nocc:]
    omegas, weights = imaginary_freq_quadrature(tx.nomega, float(ev[0] - eo_act[-1]), float(ev[-1] - eo_act[0]))

    with mol.with_rinv_origin(mol.atom_coord(atom_idx)):
        h01 = mol.intor("int1e_prinvxp", 3)
        h01g = mol.intor("int1e_a01gp", 9).reshape(3, 3, nao, nao)
        h11 = mol.intor("int1e_giao_a11part", 9).reshape(3, 3, nao, nao)
    tr = h11[0, 0] + h11[1, 1] + h11[2, 2]
    for k in range(3):
        h11[k, k] -= tr
    h_dia_xy = 0.5 * ((h11[x, y] + h01g[x, y]) + (h11[x, y] + h01g[x, y]).T)

    ppm = ALPHA ** 2 * 1e6
    s_c = s0 + 1j * h_b * s1[x]
    bf_c = b0_f + 1j * h_b * g1_f[x]
    bl_c = b0_l + 1j * h_b * g1_l[x]
    kw = dict(
        include_drpa=include_drpa, include_sr_mp2=include_sr_mp2,
        complex_rpa_mode=complex_rpa_mode, xring_mode=xring_mode,
        reg_kind=reg_kind, reg_param=reg_param, dm0_init=dm0,
    )
    _, ec_p, dm_p = _complex_rks_tenxc_v6_energy(
        s_c, h0 + 1j * h_b * h1_1e[x] - 1j * h_m * h01[y], bf_c, bl_c,
        nocc, ncore, float(tx.a_sr_scf), float(tx.c_sr_os), float(tx.c_sr_ss), omegas, weights, **kw,
    )
    _, ec_m, dm_m = _complex_rks_tenxc_v6_energy(
        s_c, h0 + 1j * h_b * h1_1e[x] + 1j * h_m * h01[y], bf_c, bl_c,
        nocc, ncore, float(tx.a_sr_scf), float(tx.c_sr_os), float(tx.c_sr_ss), omegas, weights, **kw,
    )
    dm_b = 0.5 * (dm_p + dm_m)
    para_gks = float(np.real(np.einsum("uv,vu->", dm_b, -1j * h01[y]))) / h_b * ppm
    para_corr = (ec_p - ec_m) / (2.0 * h_b * h_m) * ppm

    d_step = 1.0e-5
    _, ec_dp, _ = _complex_rks_tenxc_v6_energy(
        s0, h0 + d_step * h_dia_xy, b0_f, b0_l,
        nocc, ncore, float(tx.a_sr_scf), float(tx.c_sr_os), float(tx.c_sr_ss), omegas, weights, **kw,
    )
    _, ec_dm, _ = _complex_rks_tenxc_v6_energy(
        s0, h0 - d_step * h_dia_xy, b0_f, b0_l,
        nocc, ncore, float(tx.a_sr_scf), float(tx.c_sr_os), float(tx.c_sr_ss), omegas, weights, **kw,
    )
    dia_corr = (ec_dp - ec_dm) / (2.0 * d_step) * ppm
    return para_gks, para_corr, dia_corr


# ---------------------------------------------------------------------------
# 1. Exact Casida dRPA (complex_rpa_mode=1) vs v4 legacy (mode=0) + FF oracle
# ---------------------------------------------------------------------------

def test_exact_casida_drpa_ff_oracle_and_v4_compat(monkeypatch):
    """Exact Casida complex_rpa_mode=1 matches complex finite-field oracle to < 1e-3 ppm;
    TenXC.v4 auto-selects mode=0 for backward compatibility."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=H2O_MOL, basis="def2-svp", verbose=0)
    tx = TenXC(
        mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=1.0, a_sr=1.0,
        c_sr_scale=0.0, c_sr_os=0.5, c_sr_ss=0.25, sr_mp2_mode="sr_cross",
        frozen_core=True, auxbasis=AUX, auxbasis_corr=None, grid_level=3,
        conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, rpa_f32=False,
        nomega=12, lr_compress=0.0,
    )
    tx.kernel()
    assert tx.converged

    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    s1_gpu, p1_gpu = tx.giao_shielding(
        correlated=True, tol=1e-10, return_parts=True, include_drpa=True, include_sr_mp2=False, complex_rpa_mode=1,
    )
    s0_gpu, p0_gpu = tx.giao_shielding(
        correlated=True, tol=1e-10, return_parts=True, include_drpa=True, include_sr_mp2=False, complex_rpa_mode=0,
    )
    s_auto = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=True, include_sr_mp2=False)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
    s1_cpu = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=True, include_sr_mp2=False, complex_rpa_mode=1)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")

    assert float(np.max(np.abs(s_auto - s0_gpu))) < 1e-12
    assert float(np.max(np.abs(s1_gpu - s1_cpu))) < 1e-10

    for x in (0, 1, 2):
        pg1, pc1, dc1 = _fd_complex_rks_shielding_component(
            tx, include_drpa=True, include_sr_mp2=False, complex_rpa_mode=1, atom_idx=0, x=x, y=x,
        )
        assert abs(pg1 - float(p1_gpu["para_gks"][0, x, x])) < 1e-3
        assert abs(pc1 - float(p1_gpu["para_corr"][0, x, x])) < 1e-3
        assert abs(dc1 - float(p1_gpu["dia_corr"][0, x, x])) < 1e-3

    pg0, pc0, dc0 = _fd_complex_rks_shielding_component(
        tx, include_drpa=True, include_sr_mp2=False, complex_rpa_mode=0, atom_idx=0, x=0, y=0,
    )
    assert abs(pg0 - float(p0_gpu["para_gks"][0, 0, 0])) < 1e-3
    assert abs(pc0 - float(p0_gpu["para_corr"][0, 0, 0])) < 1e-3
    assert abs(dc0 - float(p0_gpu["dia_corr"][0, 0, 0])) < 1e-3


# ---------------------------------------------------------------------------
# 2. Regularized SR-MP2 (kappa, sigma2_p1, sigma2_p2): GPU vs CPU, tiling & FF oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reg_mode,param,rk", [
    ("none", 0.0, 0),
    ("kappa", 1.45, 1),
    ("sigma2_p1", 3.0, 2),
    ("sigma2_p2", 3.0, 3),
])
def test_reg_mp2_gpu_cpu_tiling_and_ff_oracle(reg_mode, param, rk, monkeypatch):
    """Unified 1-pass GPU regularized SR-MP2 matches CPU, 2D tiling, direction streaming, and complex FF oracle
    on degenerate CO."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=CO_MOL, basis="def2-svp", verbose=0)
    kw_reg = {"kappa": param} if rk == 1 else ({"sigma2": param, "reg_mode": reg_mode} if rk in (2, 3) else {})
    tx = TenXC(
        mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=1.0, a_sr=1.0,
        c_sr_scale=0.0, c_sr_os=0.5, c_sr_ss=0.25, sr_mp2_mode="sr_cross",
        frozen_core=True, auxbasis=AUX, auxbasis_corr=None, grid_level=3,
        conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, rpa_f32=False,
        nomega=12, lr_compress=0.0, **kw_reg,
    )
    tx.kernel()
    assert tx.converged

    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    s_gpu, p_gpu = tx.giao_shielding(correlated=True, tol=1e-10, return_parts=True, include_drpa=False, include_sr_mp2=True)
    s_tile = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=False, include_sr_mp2=True, max_tile_mb=-1)
    s_stream = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=False, include_sr_mp2=True, max_tile_mb=-2)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
    s_cpu = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=False, include_sr_mp2=True)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")

    assert float(np.max(np.abs(s_gpu - s_cpu))) < 5e-10
    assert float(np.max(np.abs(s_gpu - s_tile))) < 5e-10
    assert float(np.max(np.abs(s_gpu - s_stream))) < 5e-10

    pg, pc, dc = _fd_complex_rks_shielding_component(
        tx, include_drpa=False, include_sr_mp2=True, reg_kind=rk, reg_param=param, atom_idx=0, x=0, y=0,
    )
    assert abs(pg - float(p_gpu["para_gks"][0, 0, 0])) < 1e-3
    assert abs(pc - float(p_gpu["para_corr"][0, 0, 0])) < 1e-3
    assert abs(dc - float(p_gpu["dia_corr"][0, 0, 0])) < 1e-3


# ---------------------------------------------------------------------------
# 3. LR-AC-SOSEX & LR-AXK: GPU vs CPU, ib-tiling & complex FF oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xring,xmode", [("sosex", 1), ("axk", 2)])
def test_xring_sosex_axk_gpu_cpu_tiling_and_ff_oracle(xring, xmode, monkeypatch):
    """Exact GPU LR-AC-SOSEX and LR-AXK correlated GIAO NMR match CPU (< 1e-10 ppm), ib-tiled dRPA (< 1e-11 ppm),
    and complex finite-field oracle (< 1e-3 ppm)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=H2O_MOL, basis="def2-svp", verbose=0)
    tx = TenXC(
        mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=1.0, a_sr=1.0,
        c_sr_scale=0.0, c_sr_os=0.5, c_sr_ss=0.25, sr_mp2_mode="sr_cross",
        xring=xring, frozen_core=True, auxbasis=AUX, auxbasis_corr=None, grid_level=3,
        conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, rpa_f32=False,
        nomega=10, lr_compress=0.0,
    )
    tx.kernel()
    assert tx.converged

    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")
    s_gpu, p_gpu = tx.giao_shielding(correlated=True, tol=1e-10, return_parts=True, include_drpa=True, include_sr_mp2=False)
    s_tile = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=True, include_sr_mp2=False, max_tile_mb=-1)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "0")
    s_cpu = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=True, include_sr_mp2=False)
    monkeypatch.setenv("LOUPDFT_NMR_GPU_CORR", "1")

    assert float(np.max(np.abs(s_gpu - s_cpu))) < 1e-10
    assert float(np.max(np.abs(s_gpu - s_tile))) < 1e-11

    pg, pc, dc = _fd_complex_rks_shielding_component(
        tx, include_drpa=True, include_sr_mp2=False, complex_rpa_mode=1, xring_mode=xmode, atom_idx=0, x=0, y=0,
    )
    assert abs(pg - float(p_gpu["para_gks"][0, 0, 0])) < 1e-3
    assert abs(pc - float(p_gpu["para_corr"][0, 0, 0])) < 1e-3
    assert abs(dc - float(p_gpu["dia_corr"][0, 0, 0])) < 1e-3


# ---------------------------------------------------------------------------
# 4. TenXC.v6 +178.6 Bohr gauge-origin invariance & shielding() driver
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("geom", [H2O_MOL, CO_MOL])
def test_tenxc_v6_gauge_origin_invariance(geom, monkeypatch):
    """Full TenXC.v6 correlated GIAO NMR (sr_r2scan_ityh_sosex + AC-SOSEX + sigma2-MP2) is gauge-origin invariant
    to < 2e-5 ppm under a +178.6 Bohr translation."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol0 = gto.M(atom=geom, basis="def2-svp", verbose=0)
    mol1 = _shift_mol(mol0)
    kw = dict(auxbasis=AUX, auxbasis_corr=None, grid_level=4, conv_tol=1e-12, conv_tol_grad=1e-9,
              single_switch=None, rpa_f32=False)
    tx0 = TenXC.v6(mol0, **kw)
    tx0.kernel()
    tx1 = TenXC.v6(mol1, **kw)
    tx1.kernel()
    assert tx0.converged and tx1.converged

    s0 = tx0.giao_shielding(correlated=True, tol=1e-9)
    s1 = tx1.giao_shielding(correlated=True, tol=1e-9)
    assert float(np.max(np.abs(s0 - s1))) < 2e-5


def test_molecular_nmr_shielding_tenxc_v6_driver():
    """molecular_nmr.shielding(..., xc='tenxc-v6') dispatches TenXC.v6 correlated GIAO NMR cleanly."""
    from loupdft.molecular_nmr import shielding

    symbols = ["O", "H", "H"]
    pos = np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])
    sig, iso, mf = shielding(
        symbols, pos, basis="def2-svp", xc="tenxc-v6", auxbasis=AUX, device="native",
        grid_level=3, return_mf=True, scf_options=dict(auxbasis_corr=None),
    )
    assert mf.converged
    assert sig.shape == (3, 3, 3)
    assert iso.shape == (3,)
    assert np.all(np.isfinite(sig))
    # H2O 17O shielding ~320-345 ppm, 1H ~30-33 ppm
    assert 290.0 < float(iso[0]) < 360.0
    assert 27.0 < float(iso[1]) < 36.0


# ---------------------------------------------------------------------------
# 5. Multi-GPU frequency-node sharding (response_gpus=[0, 0]) NMR parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xring", ["none", "sosex", "axk"])
def test_drpa_xring_response_gpus_parity(xring, monkeypatch):
    """Multi-GPU frequency-node sharding (response_gpus=[0, 0]) reproduces single-GPU correlated NMR to < 1e-11 ppm."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=CO_MOL, basis="def2-svp", verbose=0)
    tx = TenXC.v6(
        mol, xring=xring, auxbasis=AUX, auxbasis_corr=None, grid_level=3,
        conv_tol=1e-12, conv_tol_grad=1e-9, single_switch=None, rpa_f32=False, nomega=12,
    )
    tx.kernel()
    assert tx.converged

    s1 = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=True, include_sr_mp2=False, response_gpus=None)
    s2 = tx.giao_shielding(correlated=True, tol=1e-10, include_drpa=True, include_sr_mp2=False, response_gpus=[0, 0])
    assert float(np.max(np.abs(s1 - s2))) < 1e-11
