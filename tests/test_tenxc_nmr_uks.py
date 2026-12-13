"""Verification suite for open-shell UKS correlated GIAO-TenXC NMR, relaxed 1-RDM, hyperfine, and Curie pNMR.

Validates:
1. Closed-shell UKS == RKS exact parity (< 1e-6 ppm) on CO for TenXC.v4 across LR-dRPA, SR-MP2, and FULL
   with both frozen_core=True and frozen_core=False, plus tiled vs in-core OS/SS-MP2 parity (< 1e-12) and
   exact electron-count conservation Tr(D_corr_s S) == 0.
2. Exact open-shell complex finite-field oracle (< 1e-3 ppm) for correlated UKS GIAO orbital shielding
   sigma_orb on doublet CN* (def2-svp, frozen_core=True & False, LR-dRPA + SR-OS/SS-MP2).
3. Exact open-shell real finite-field oracle (< 1e-4 MHz) for full TenXC.v4 correlated Fermi-contact (A_FC)
   and spin-dipole (A_SD) hyperfine coupling derivatives dE_tot / d(lambda * O) on doublet CN* and BeH*.
4. Exact +178 Bohr gauge-origin invariance (< 2e-5 ppm) on open-shell NO2* (spin=1) and O2 (spin=2) for
   both giao_shielding(correlated=True) and pnmr_shielding(correlated=True), plus exact 1/T Curie scaling,
   isotope independence of sigma_fc/sigma_sd, and anisotropic g-tensor pseudocontact shift.
"""

from __future__ import annotations

import gc
import numpy as np
import pytest

AUX = "def2-universal-jkfit"
SHIFT_BOHR = np.array([100.0, -70.0, 130.0])  # |shift| = 178.6 Bohr

CO_MOL = "C 0 0 -0.646; O 0 0 0.484"
BEH_RAD = "Be 0 0 0.0; H 0 0 1.343"
CN_RAD = "C 0 0 -0.586; N 0 0 0.586"
NO2_RAD = "N 0 0 0.0; O 1.098 0 0.463; O -1.098 0 0.463"
O2_TRIP = "O 0 0 -0.604; O 0 0 0.604"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()


def _shift_mol(mol, shift_bohr=SHIFT_BOHR):
    c = mol.atom_coords(unit="Bohr") + np.asarray(shift_bohr, float)[None, :]
    return mol.set_geom_(c, unit="Bohr", inplace=False)


# ---------------------------------------------------------------------------
# 1. Closed-shell UKS == RKS exact parity (< 1e-6 ppm) + tiled MP2 parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("frozen_core", [True, False])
def test_closed_shell_uks_equals_rks_parity(frozen_core, monkeypatch):
    """TenXC.v4(CO, unrestricted=True).giao_shielding(correlated=True) matches restricted TenXC.v4(CO)
    to < 1e-6 ppm on LR-dRPA, SR-MP2, and FULL, with frozen_core=True and False."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol = gto.M(atom=CO_MOL, basis="def2-svp", verbose=0)
    kw = dict(
        auxbasis=AUX, auxbasis_corr=None, grid_level=4,
        conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, rpa_f32=False,
    )
    tx_r = TenXC.v4(mol, unrestricted=False, **kw)
    tx_r.frozen_core = frozen_core
    tx_r.kernel()
    tx_u = TenXC.v4(mol, unrestricted=True, **kw)
    tx_u.frozen_core = frozen_core
    tx_u.kernel()
    assert tx_r.converged and tx_u.converged
    assert abs(tx_u.e_tot - tx_r.e_tot) < 1e-10

    for label, inc_drpa, inc_mp2 in [
        ("LR-dRPA", True, False),
        ("SR-MP2", False, True),
        ("FULL", True, True),
    ]:
        sr, pr = tx_r.giao_shielding(
            correlated=True, tol=1e-10, return_parts=True,
            include_drpa=inc_drpa, include_sr_mp2=inc_mp2,
        )
        su, pu = tx_u.giao_shielding(
            correlated=True, tol=1e-10, return_parts=True,
            include_drpa=inc_drpa, include_sr_mp2=inc_mp2,
        )
        err_tot = float(np.max(np.abs(su - sr)))
        err_corr = float(np.max(np.abs(pu["corr"] - pr["corr"])))
        assert err_tot < 1e-6, (frozen_core, label, err_tot)
        assert err_corr < 1e-6, (frozen_core, label, err_corr)
        # Closed-shell correlated 1-RDM has zero spin density and zero trace per spin channel
        np.testing.assert_allclose(pu["dm_corr_a"], pu["dm_corr_b"], atol=1e-10)
        assert abs(float(np.einsum("ij,ji->", pu["dm_corr_a"], tx_u.s))) < 1e-11
        assert abs(float(np.einsum("ij,ji->", pu["dm_corr_b"], tx_u.s))) < 1e-11


def test_uks_mp2_tiled_matches_incore():
    """Tiled OS-ab and SS-aa/bb MP2 response paths match in-core BLAS paths to < 1e-12 for noc_a != noc_b."""
    from loupdft.tenxc_nmr_uks import _mp2_os_ab_response, _mp2_ss_response

    rng = np.random.default_rng(123)
    naux, noc_a, noc_b, nv_a, nv_b = 18, 5, 3, 7, 9
    b0_a = rng.standard_normal((naux, noc_a, nv_a)) * 0.2
    b1_a = rng.standard_normal((3, naux, noc_a, nv_a)) * 0.1
    b0_b = rng.standard_normal((naux, noc_b, nv_b)) * 0.2
    b1_b = rng.standard_normal((3, naux, noc_b, nv_b)) * 0.1
    eo_a = np.sort(rng.uniform(-2.0, -0.3, noc_a))
    ev_a = np.sort(rng.uniform(0.2, 2.5, nv_a))
    eo_b = np.sort(rng.uniform(-1.9, -0.25, noc_b))
    ev_b = np.sort(rng.uniform(0.25, 2.6, nv_b))

    def rand_anti(n):
        m = rng.standard_normal((3, n, n)) * 0.1
        return m - m.transpose(0, 2, 1)

    f1_oo_a, f1_vv_a = rand_anti(noc_a), rand_anti(nv_a)
    f1_oo_b, f1_vv_b = rand_anti(noc_b), rand_anti(nv_b)

    res_in = _mp2_os_ab_response(
        b0_a, b1_a, b0_b, b1_b, eo_a, ev_a, eo_b, ev_b,
        f1_oo_a, f1_vv_a, f1_oo_b, f1_vv_b, 0.5, need_mag=True, mem_budget_mb=512,
    )
    res_ti = _mp2_os_ab_response(
        b0_a, b1_a, b0_b, b1_b, eo_a, ev_a, eo_b, ev_b,
        f1_oo_a, f1_vv_a, f1_oo_b, f1_vv_b, 0.5, need_mag=True, mem_budget_mb=0,
    )
    for a_in, a_ti in zip(res_in, res_ti):
        assert np.max(np.abs(a_in - a_ti)) < 1e-12

    ss_in = _mp2_ss_response(b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a, 0.25, need_mag=True, mem_budget_mb=512)
    ss_ti = _mp2_ss_response(b0_a, b1_a, eo_a, ev_a, f1_oo_a, f1_vv_a, 0.25, need_mag=True, mem_budget_mb=0)
    for a_in, a_ti in zip(ss_in, ss_ti):
        assert np.max(np.abs(a_in - a_ti)) < 1e-12


# ---------------------------------------------------------------------------
# 2. Exact open-shell complex finite-field oracle for correlated GIAO sigma_orb
# ---------------------------------------------------------------------------

def _complex_uks_tenxc_energy(
    s_mat, h_mat, b_full, b_lr, na, nb, ncore_a, ncore_b,
    a_sr, c_os, c_ss, omegas, weights, include_drpa, include_sr_mp2,
    dm0_init, conv_tol=1e-15, max_cycle=200,
):
    """Exact complex Hermitian UKS HF/RSH + LR-dRPA + SR-OS/SS-MP2 total energy for finite-field oracle.

    Uses exact complex 3-index DF tensors B_P = B_P^(0) + i B_x G_P^x (Hermitian in AO indices),
    complex Sylvester logdet(I + Pi_a(iw) + Pi_b(iw)), and complex canonical UKS OS+SS MP2.
    """
    from scipy.linalg import eigh

    w_lr = 1.0 - a_sr
    dm_a = np.asarray(dm0_init[0], dtype=np.complex128)
    dm_b = np.asarray(dm0_init[1], dtype=np.complex128)
    e_old = None
    ea = eb = ca = cb = None
    diis_f, diis_e = [], []

    for _ in range(max_cycle):
        dm_tot = dm_a + dm_b
        # Exact complex DF Coulomb J[D_tot] = sum_P B_P Tr(B_P D_tot)
        c_j = np.einsum("puv,vu->p", b_full, dm_tot, optimize=True)
        vj = np.einsum("p,puv->uv", c_j, b_full, optimize=True)
        # Exact complex DF Exchange K[D_s]_{mu,nu} = sum_{P,lam,sig} B_{P,mu,lam} D_{s,lam,sig} B_{P,sig,nu}
        # Note B_P is Hermitian: B_{P,sig,nu} = B_{P,nu,sig}^*
        ka_f = np.einsum("pul,ls,psn->un", b_full, dm_a, b_full, optimize=True) if a_sr != 0.0 else 0.0
        kb_f = np.einsum("pul,ls,psn->un", b_full, dm_b, b_full, optimize=True) if a_sr != 0.0 else 0.0
        ka_l = np.einsum("pul,ls,psn->un", b_lr, dm_a, b_lr, optimize=True) if w_lr != 0.0 else 0.0
        kb_l = np.einsum("pul,ls,psn->un", b_lr, dm_b, b_lr, optimize=True) if w_lr != 0.0 else 0.0

        fa = h_mat + vj - a_sr * ka_f - w_lr * ka_l
        fb = h_mat + vj - a_sr * kb_f - w_lr * kb_l
        fa = 0.5 * (fa + fa.conj().T)
        fb = 0.5 * (fb + fb.conj().T)

        e_1e = float(np.real(np.einsum("uv,vu->", h_mat, dm_tot)))
        e_j = 0.5 * float(np.real(np.einsum("uv,vu->", vj, dm_tot)))
        e_k = 0.0
        if a_sr != 0.0:
            e_k -= 0.5 * a_sr * float(np.real(np.einsum("uv,vu->", ka_f, dm_a) + np.einsum("uv,vu->", kb_f, dm_b)))
        if w_lr != 0.0:
            e_k -= 0.5 * w_lr * float(np.real(np.einsum("uv,vu->", ka_l, dm_a) + np.einsum("uv,vu->", kb_l, dm_b)))
        e_scf = e_1e + e_j + e_k

        erra = fa @ dm_a @ s_mat - s_mat @ dm_a @ fa
        errb = fb @ dm_b @ s_mat - s_mat @ dm_b @ fb
        errn = max(float(np.abs(erra).max()), float(np.abs(errb).max()))
        if e_old is not None and abs(e_scf - e_old) < conv_tol and errn < 1e-14:
            break
        e_old = e_scf

        diis_f.append((fa.copy(), fb.copy()))
        diis_e.append((erra.copy(), errb.copy()))
        if len(diis_f) > 8:
            diis_f.pop(0)
            diis_e.pop(0)
        nd = len(diis_f)
        if nd >= 2:
            bmat = -np.ones((nd + 1, nd + 1), dtype=float)
            bmat[nd, nd] = 0.0
            for i in range(nd):
                for j in range(nd):
                    val = (
                        np.vdot(diis_e[i][0], diis_e[j][0]) + np.vdot(diis_e[i][1], diis_e[j][1])
                    )
                    bmat[i, j] = float(np.real(val))
            # Scale the error block to O(1) so the -1 Lagrange border stays well-conditioned down to errn ~ 1e-14.
            sc = max(float(np.max(np.abs(bmat[:nd, :nd]))), 1e-300)
            bmat[:nd, :nd] /= sc
            rhs = np.zeros(nd + 1, dtype=float)
            rhs[nd] = -1.0
            try:
                coeff = np.linalg.solve(bmat, rhs)[:nd]
                fa = sum(c * f[0] for c, f in zip(coeff, diis_f))
                fb = sum(c * f[1] for c, f in zip(coeff, diis_f))
            except np.linalg.LinAlgError:
                pass

        ea, ca = eigh(fa, s_mat)
        eb, cb = eigh(fb, s_mat)
        dm_a = ca[:, :na] @ ca[:, :na].conj().T
        dm_b = cb[:, :nb] @ cb[:, :nb].conj().T

    # Final canonicalization on converged (fa, fb)
    ea, ca = eigh(fa, s_mat)
    eb, cb = eigh(fb, s_mat)
    co_a, cv_a = ca[:, ncore_a:na], ca[:, na:]
    co_b, cv_b = cb[:, ncore_b:nb], cb[:, nb:]
    eo_a, ev_a = ea[ncore_a:na], ea[na:]
    eo_b, ev_b = eb[ncore_b:nb], eb[nb:]

    def mo_b(b_ao, co, cv):
        # B_{P, i a} = sum_{u,v} C_{u i}^* B_{P, u v} C_{v a}
        return np.einsum("ui,puv,va->pia", co.conj(), b_ao, cv, optimize=True)

    e_corr = 0.0
    if include_drpa:
        bla = mo_b(b_lr, co_a, cv_a)
        blb = mo_b(b_lr, co_b, cv_b)
        naux_l = b_lr.shape[0]
        bla_2d = bla.reshape(naux_l, -1)
        blb_2d = blb.reshape(naux_l, -1)
        da = (ev_a[None, :] - eo_a[:, None]).ravel()
        db = (ev_b[None, :] - eo_b[:, None]).ravel()
        for w, wt in zip(omegas, weights):
            ca_w = 2.0 * da / (da * da + w * w)
            cb_w = 2.0 * db / (db * db + w * w)
            # Complex Hermitian polarizability Pi_{PQ} = sum_{ia} chi_{ia} B_{P,ia}^* B_{Q,ia}
            pi = (bla_2d.conj() * ca_w[None, :]) @ bla_2d.T + (blb_2d.conj() * cb_w[None, :]) @ blb_2d.T
            pi = 0.5 * (pi + pi.conj().T)
            # Diagonalize pi directly (not I + pi) and use Taylor-guarded log1p(q) - q to avoid
            # O(1) shift cancellation in sum(log(1 + q)) - tr(pi) under 2nd-order finite differences.
            q = np.linalg.eigvalsh(pi)
            term = np.where(np.abs(q) < 1e-4, q * q * (-0.5 + q * (1.0 / 3.0 - 0.25 * q)), np.log1p(q) - q)
            e_corr += (wt / (2.0 * np.pi)) * float(np.sum(term))

    def mp2_os_ss(b_ao):
        ba = mo_b(b_ao, co_a, cv_a)
        bb = mo_b(b_ao, co_b, cv_b)
        e_os = 0.0
        if ba.shape[1] > 0 and bb.shape[1] > 0:
            gab = np.einsum("pia,pjb->ijab", ba, bb, optimize=True)
            dab = (ev_a[None, None, :, None] - eo_a[:, None, None, None]) + (
                ev_b[None, None, None, :] - eo_b[None, :, None, None]
            )
            e_os = -float(np.sum((gab.real ** 2 + gab.imag ** 2) / dab))
        e_ss = 0.0
        for b_s, eo_s, ev_s in ((ba, eo_a, ev_a), (bb, eo_b, ev_b)):
            if b_s.shape[1] >= 2:
                g = np.einsum("pia,pjb->ijab", b_s, b_s, optimize=True)
                d = (ev_s[None, None, :, None] - eo_s[:, None, None, None]) + (
                    ev_s[None, None, None, :] - eo_s[None, :, None, None]
                )
                e_ss -= 0.5 * float(np.real(np.sum(g.conj() * (g - g.transpose(0, 1, 3, 2)) / d)))
        return e_os, e_ss

    if include_sr_mp2 and (c_os != 0.0 or c_ss != 0.0):
        os_f, ss_f = mp2_os_ss(b_full)
        os_l, ss_l = mp2_os_ss(b_lr)
        e_corr += c_os * (os_f - os_l) + c_ss * (ss_f - ss_l)

    return e_scf, e_corr, dm_a + dm_b


@pytest.mark.parametrize("frozen_core", [False, True])
def test_open_shell_complex_finite_field_giao_oracle(frozen_core, monkeypatch):
    """Exact open-shell complex finite-field oracle on doublet CN* (def2-svp, spin=1) verifies
    analytic correlated UKS GIAO sigma_orb (LR-dRPA + SR-OS/SS-MP2 + Z-vectors) to < 1e-3 ppm."""
    from pyscf import gto
    from loupdft.molecular_nmr import ALPHA
    from loupdft.tenxc import TenXC, imaginary_freq_quadrature, num_core_orbitals

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    # Use pure-exchange CAM-UHF reference (a_sr_scf=a_sr=1.0, c_sr_scale=0.0) + full LR-dRPA + SR-OS/SS-MP2
    # so the complex Hermitian 3-index DF energy functional has zero grid-XC approximations.
    mol = gto.M(atom=CN_RAD, basis="def2-svp", spin=1, verbose=0)
    tx = TenXC(
        mol, omega=0.42, a_lr_scf=1.0, a_sr_scf=1.0, a_sr=1.0, c_sr_scale=0.0,
        c_sr_os=0.50, c_sr_ss=0.25, sr_mp2_mode="sr_cross", mp2_exact=True,
        frozen_core=frozen_core, lr_compress=1.0e-6, auxbasis=AUX, auxbasis_corr=None,
        grid_level=3, nomega=16, conv_tol=1e-13, conv_tol_grad=1e-10,
        single_switch=None, rpa_f32=False, unrestricted=True,
    )
    tx.kernel()
    assert tx.converged
    sig_an, parts = tx.giao_shielding(correlated=True, tol=1e-11, return_parts=True)

    # Extract exact AO 3-index tensors B^(0) and G^(1) from fit_j and fit_lr
    nao = mol.nao
    eye_ao = np.eye(nao, dtype=float)
    b0_full = tx.fit_j.mo_tensor(eye_ao, eye_ao).transpose(2, 0, 1)
    g1_full = tx.fit_j.giao_mo_tensor(eye_ao, eye_ao).transpose(0, 3, 1, 2)
    b0_lr = tx.fit_lr.mo_tensor(eye_ao, eye_ao).transpose(2, 0, 1)
    g1_lr = tx.fit_lr.giao_mo_tensor(eye_ao, eye_ao).transpose(0, 3, 1, 2)

    s0 = tx.s
    h0 = tx.h
    h1_1e = -0.5 * mol.intor("int1e_giao_irjxp", 3) - mol.intor("int1e_igkin", 3) - mol.intor("int1e_ignuc", 3)
    s1 = -mol.intor("int1e_igovlp", 3)

    na, nb = mol.nelec
    ncore = num_core_orbitals(mol) if frozen_core else 0
    ea, eb = tx.mo_energy
    dmin = min(float(ea[na] - ea[na - 1]), float(eb[nb] - eb[nb - 1]))
    dmax = max(float(ea[-1] - ea[ncore]), float(eb[-1] - eb[ncore]))
    omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
    dm0_init = tx.make_rdm1()

    # Check paramagnetic shielding sigma_para[atom, x, x] via exact complex finite difference:
    # By time-reversal symmetry E(-B, -m) == E(B, m), so only 2 complex SCF solves (+h_b, +-h_m) are needed:
    #   - GKS part via exact Hellmann-Feynman derivative of E_scf: Re Tr[D_tot(+h_b, 0) (-i h01)] / h_b
    #     (avoids -92.5 Ha E_scf floating-point cancellation on the 2nd derivative),
    #   - Correlated part via pure energy finite difference: (E_corr(+h_b, +h_m) - E_corr(+h_b, -h_m)) / (2 h_b h_m).
    ppm = ALPHA ** 2 * 1e6
    h_b = 1.0e-4
    h_m = 5.0e-5
    x, y = 0, 0
    s_c = s0 + 1j * h_b * s1[x]
    bf_c = b0_full + 1j * h_b * g1_full[x]
    bl_c = b0_lr + 1j * h_b * g1_lr[x]
    for atom_idx in (0, 1):
        with mol.with_rinv_origin(mol.atom_coord(atom_idx)):
            h01 = mol.intor("int1e_prinvxp", 3)
        # CN lies along z, so x=0, y=0 gives the large transverse paramagnetic component!
        _, ec_p, dm_p = _complex_uks_tenxc_energy(
            s_c, h0 + 1j * h_b * h1_1e[x] - 1j * h_m * h01[y], bf_c, bl_c,
            na, nb, ncore, ncore, tx.a_sr, tx.c_sr_os, tx.c_sr_ss,
            omegas, weights, True, True, dm0_init,
        )
        _, ec_m, dm_m = _complex_uks_tenxc_energy(
            s_c, h0 + 1j * h_b * h1_1e[x] + 1j * h_m * h01[y], bf_c, bl_c,
            na, nb, ncore, ncore, tx.a_sr, tx.c_sr_os, tx.c_sr_ss,
            omegas, weights, True, True, dm0_init,
        )
        dm_b = 0.5 * (dm_p + dm_m)
        para_gks_fd_ppm = float(np.real(np.einsum("uv,vu->", dm_b, -1j * h01[y]))) / h_b * ppm
        para_corr_fd_ppm = (ec_p - ec_m) / (2.0 * h_b * h_m) * ppm
        para_fd_ppm = para_gks_fd_ppm + para_corr_fd_ppm
        para_an_ppm = float(parts["para"][atom_idx, x, y])
        assert abs(para_gks_fd_ppm - float(parts["para_gks"][atom_idx, x, y])) < 1e-3, (
            f"CN* GKS fc={frozen_core} atom={atom_idx}: FD={para_gks_fd_ppm:.6f} vs AN={parts['para_gks'][atom_idx, x, y]:.6f}"
        )
        assert abs(para_corr_fd_ppm - float(parts["para_corr"][atom_idx, x, y])) < 1e-3, (
            f"CN* CORR fc={frozen_core} atom={atom_idx}: FD={para_corr_fd_ppm:.6f} vs AN={parts['para_corr'][atom_idx, x, y]:.6f}"
        )
        assert abs(para_fd_ppm - para_an_ppm) < 1e-3, (
            f"CN* frozen_core={frozen_core} atom={atom_idx}: FD={para_fd_ppm:.6f} vs AN={para_an_ppm:.6f} ppm"
        )
        # Ensure correlation genuinely contributes (> 5 ppm) so test is non-trivial
        assert abs(float(parts["para_corr"][atom_idx, x, y])) > 5.0


# ---------------------------------------------------------------------------
# 3. Exact open-shell real finite-field oracle for correlated hyperfine (A_FC & A_SD)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("atom_str,frozen_core", [(BEH_RAD, False), (CN_RAD, True)])
def test_open_shell_hyperfine_finite_field_oracle(atom_str, frozen_core):
    """Full TenXC.v4 correlated Fermi-contact A_FC and spin-dipole A_SD match exact spin-dependent
    finite-field energy derivative dE_tot / d(lambda * O_spin) to < 1e-4 MHz!"""
    from pyscf import gto
    from loupdft.molecular_nmr import ALPHA, G_ELECTRON, HARTREE_TO_MHZ, MP_ME_RATIO
    from loupdft.tenxc import TenXC

    mol = gto.M(atom=atom_str, basis="def2-svp", spin=1, verbose=0)
    tx = TenXC.v4(
        mol, auxbasis=AUX, auxbasis_corr=None, grid_level=4,
        conv_tol=1e-14, conv_tol_grad=1e-11, single_switch=None, rpa_f32=False,
    )
    tx.frozen_core = frozen_core
    tx.kernel()
    assert tx.converged

    hf = tx.hyperfine_coupling(correlated=True, tol=1e-11)
    assert hf["correlated"] is True
    assert abs(hf["spin"] - 0.5) < 1e-12
    # Check trace conservation of correlated 1-RDM
    dm_ca, dm_cb = hf["dm_corr"]
    assert abs(float(np.einsum("ij,ji->", dm_ca, tx.s))) < 1e-11
    assert abs(float(np.einsum("ij,ji->", dm_cb, tx.s))) < 1e-11

    # Finite-field oracle: perturb h_a = h0 + lam * O, h_b = h0 - lam * O inside TenXC.v4 UKS!
    # We inject a spin-dependent 1e potential via tx.neural_xc_hook (e_nl = lam * Tr[(D_a - D_b) O],
    # v_nl = (+lam * O, -lam * O)), which enters BOTH SCF and E_base identically without modifying TenXC!
    coords = mol.atom_coords()
    ao_at_nuc = mol.eval_gto("GTOval_sph", coords)
    dm0 = tx.make_rdm1()
    lam = 3.0e-5
    pref = (G_ELECTRON * (ALPHA ** 2) / (4.0 * MP_ME_RATIO * (2.0 * hf["spin"]))) * hf["g_n"] * HARTREE_TO_MHZ

    def eval_pert(op, w):
        hook = lambda dm_pair, _grid, _w=w, _op=op: (
            float(_w * np.einsum("ij,ji->", dm_pair[0] - dm_pair[1], _op)),
            (_w * _op, -_w * _op),
        )
        tx_p = TenXC.v4(
            mol, auxbasis=AUX, auxbasis_corr=None, grid_level=4,
            conv_tol=1e-14, conv_tol_grad=1e-11, single_switch=None, rpa_f32=False,
        )
        tx_p.frozen_core = frozen_core
        tx_p.neural_xc_hook = hook
        tx_p.kernel(dm0=dm0)
        assert tx_p.converged
        return tx_p.e_tot

    for ia in range(mol.natm):
        op_fc = np.outer(ao_at_nuc[ia], ao_at_nuc[ia])
        # 4-point O(h^4) central Richardson FD cancels cubic O(lam^2) contamination on core-heavy atoms (C/N)
        ep1, em1 = eval_pert(op_fc, +lam), eval_pert(op_fc, -lam)
        ep2, em2 = eval_pert(op_fc, +2.0 * lam), eval_pert(op_fc, -2.0 * lam)
        rho_s_fd = (8.0 * (ep1 - em1) - (ep2 - em2)) / (12.0 * lam)
        a_fc_fd_mhz = float(pref[ia] * (8.0 * np.pi / 3.0) * rho_s_fd)
        a_fc_an_mhz = float(hf["a_fc_mhz"][ia])
        assert abs(a_fc_fd_mhz - a_fc_an_mhz) < 1e-4, (
            f"atom {ia} (fc={frozen_core}): FD={a_fc_fd_mhz:.6f} vs AN={a_fc_an_mhz:.6f} MHz"
        )

    # Also verify spin-dipole A_SD[0, 2, 2] on atom 0 via exact finite-field derivative!
    nao = mol.nao
    with mol.with_rinv_origin(coords[0]):
        ipip = mol.intor("int1e_ipiprinv").reshape(3, 3, nao, nao)
        ip_ip = mol.intor("int1e_iprinvip").reshape(3, 3, nao, nao)
    h_mat = ipip + ipip.transpose(0, 1, 3, 2) + ip_ip + ip_ip.transpose(0, 1, 3, 2)
    h_mat = 0.5 * (h_mat + h_mat.transpose(0, 1, 3, 2))
    op_sd_zz = h_mat[2, 2] - (h_mat[0, 0] + h_mat[1, 1] + h_mat[2, 2]) / 3.0
    ep1, em1 = eval_pert(op_sd_zz, +lam), eval_pert(op_sd_zz, -lam)
    t_sd_fd = (ep1 - em1) / (2.0 * lam)
    a_sd_fd_mhz = float(pref[0] * t_sd_fd)
    a_sd_an_mhz = float(hf["a_sd_mhz"][0, 2, 2])
    assert abs(a_sd_fd_mhz - a_sd_an_mhz) < 1e-4, (a_sd_fd_mhz, a_sd_an_mhz)


# ---------------------------------------------------------------------------
# 4. Exact +178 Bohr gauge-origin invariance & Curie pNMR scaling on NO2* & O2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,atom_str,spin,aux_c", [
    ("NO2", NO2_RAD, 1, None),
    ("NO2_rifit", NO2_RAD, 1, "auto"),
    ("O2", O2_TRIP, 2, None),
])
def test_open_shell_gauge_origin_invariance_and_pnmr_curie(name, atom_str, spin, aux_c, monkeypatch):
    """Open-shell NO2* (spin=1) and O2 (spin=2) correlated TenXC.v4 GIAO & pNMR:
    1. +178 Bohr gauge-origin invariance < 2e-5 ppm on sigma_orb, sigma_corr, and sigma_total.
    2. Exact 1/T Curie scaling of sigma_fc and sigma_sd, tracelessness of T_sd, isotope invariance,
       and anisotropic g-tensor pseudocontact shift."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol0 = gto.M(atom=atom_str, basis="def2-svp", spin=spin, verbose=0)
    mol1 = _shift_mol(mol0)
    kw = dict(
        auxbasis=AUX, auxbasis_corr=aux_c, grid_level=4,
        conv_tol=1e-14, conv_tol_grad=1e-11, single_switch=None, rpa_f32=False,
    )
    tx0 = TenXC.v4(mol0, **kw)
    tx0.kernel()
    tx1 = TenXC.v4(mol1, **kw)
    tx1.kernel(dm0=tx0.make_rdm1())
    assert tx0.converged and tx1.converged

    s0, p0 = tx0.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
    s1, p1 = tx1.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
    assert np.max(np.abs(s0 - s1)) < 2e-5, (name, float(np.max(np.abs(s0 - s1))))
    assert np.max(np.abs(p0["corr"] - p1["corr"])) < 2e-5, (name, float(np.max(np.abs(p0["corr"] - p1["corr"]))))

    # Full correlated Curie pNMR shielding + gauge invariance
    pnmr0 = tx0.pnmr_shielding(temperature=298.15, correlated=True, tol=1e-10)
    pnmr1 = tx1.pnmr_shielding(temperature=298.15, correlated=True, tol=1e-10)
    assert pnmr0["correlated"] is True
    assert np.max(np.abs(pnmr0["sigma_orb"] - s0)) < 1e-10
    assert np.max(np.abs(pnmr0["sigma_total"] - pnmr1["sigma_total"])) < 2e-5
    np.testing.assert_allclose(
        pnmr0["sigma_total"], pnmr0["sigma_orb"] + pnmr0["sigma_fc"] + pnmr0["sigma_sd"], atol=1e-12
    )

    # Exact 1/T Curie scaling & hyperfine tensor properties
    pnmr_2t = tx0.pnmr_shielding(temperature=596.30, correlated=True, tol=1e-10)
    np.testing.assert_allclose(pnmr_2t["sigma_fc"], 0.5 * pnmr0["sigma_fc"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pnmr_2t["sigma_sd"], 0.5 * pnmr0["sigma_sd"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pnmr_2t["sigma_orb"], pnmr0["sigma_orb"], rtol=1e-12, atol=1e-12)
    for ia in range(mol0.natm):
        assert abs(float(np.trace(pnmr0["T_sd"][ia]))) < 1e-12
        np.testing.assert_allclose(pnmr0["T_sd"][ia], pnmr0["T_sd"][ia].T, atol=1e-12)

    if name == "NO2":
        # Isotope override flips 14N -> 15N sign in A_FC (MHz) but leaves electronic sigma_fc/sigma_sd invariant!
        p15 = tx0.pnmr_shielding(temperature=298.15, isotopes={"N": "15N"}, correlated=True, tol=1e-10)
        assert p15["a_fc_mhz"][0] * pnmr0["a_fc_mhz"][0] < 0.0
        np.testing.assert_allclose(p15["sigma_fc"], pnmr0["sigma_fc"], atol=1e-12)
        np.testing.assert_allclose(p15["sigma_sd"], pnmr0["sigma_sd"], atol=1e-12)
        # Anisotropic g-tensor produces nonzero isotropic pseudocontact shift iso_sd
        g_aniso = np.diag([2.002, 2.008, 2.020])
        p_aniso = tx0.pnmr_shielding(temperature=298.15, g_tensor=g_aniso, correlated=True, tol=1e-10)
        assert float(np.abs(p_aniso["iso_sd"]).max()) > 1e-2
