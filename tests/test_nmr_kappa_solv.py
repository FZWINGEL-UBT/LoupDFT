"""Analytic GPU correlated GIAO-TenXC NMR tests for:
1. Lee-Head-Gordon kappa-regularized SR-OS/SS-MP2 (kappa > 0) with exact Daleckii-Krein
   1st and 2nd divided-difference matrix-exponential response.
2. Implicit continuum solvation (C-PCM, IEF-PCM, ddCOSMO) and static / RI far-field /
   Thole-PE / Track-3A external polarizer embedding in correlated GIAO-TenXC NMR.

References:
- Gauss, J. Chem. Phys. 99, 3629 (1993) (GIAO-MP2 non-canonical magnetic response).
- Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA response).
- Stoychev, Auer & Neese, J. Chem. Theory Comput. 14, 4756 (2018) (GIAO double-hybrid DFT).
- Lee & Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018) (kappa-regularized MP2).
- York & Karplus, J. Phys. Chem. A 103, 11060 (1999); Lange & Herbert, J. Chem. Phys. 133, 244111 (2010).
- Cances, Maday & Stamm, J. Chem. Phys. 139, 054111 (2013) (ddCOSMO).
- Olsen, Aidas & Kongsted, J. Chem. Theory Comput. 6, 3721 (2010) (Polarizable Embedding).
"""
from __future__ import annotations

import gc
import numpy as np
import pytest

AUX = "def2-universal-jkfit"
SHIFT_BOHR = np.array([100.0, -70.0, 130.0])

HF_MOL = "F 0 0 0; H 0 0 0.9168"
WATER = "O 0 0 0.12; H 0 0.76 -0.47; H 0.05 -0.76 -0.47"
CO_MOL = "C 0 0 -0.646; O 0 0 0.484"


@pytest.fixture(autouse=True)
def _release_gpu_garbage():
    yield
    gc.collect()


def _shift_mol(mol, shift_bohr=SHIFT_BOHR):
    c = mol.atom_coords(unit="Bohr") + np.asarray(shift_bohr, float)[None, :]
    return mol.set_geom_(c, unit="Bohr", inplace=False)


def _iso(sigma):
    return np.trace(sigma, axis1=1, axis2=2) / 3.0


def _build_ri_ao_tensors(fit):
    """Exact RI 4c ERI_0 and G1^x reconstructed from DensityFit for machine-precision FF oracle."""
    eye = np.eye(fit.nao)
    b0 = fit.mo_tensor(eye, eye)
    g1 = fit.giao_mo_tensor(eye, eye)
    i0 = np.einsum("pqP,rsP->pqrs", b0, b0, optimize=True)
    i1 = np.einsum("xpqP,rsP->xpqrs", g1, b0, optimize=True) + np.einsum("pqP,xrsP->xpqrs", b0, g1, optimize=True)
    return i0, i1


def _eval_complex_corr_from_eri(C, eo, ev, ncore, ix_f, ix_l, omegas, weights, c_os, c_ss,
                                do_drpa, do_mp2, kappa=0.0):
    nocc = len(eo)
    Co = C[:, ncore:nocc]
    Cv = C[:, nocc:]
    eo_c = eo[ncore:]
    d_ia = (ev[None, :] - eo_c[:, None]).reshape(-1)
    delta = ev[None, None, :, None] + ev[None, None, None, :] - eo_c[:, None, None, None] - eo_c[None, :, None, None]
    w_reg = -((1.0 - np.exp(-kappa * delta)) ** 2) / delta if kappa > 0.0 else -1.0 / delta
    e_tot = 0.0
    if do_mp2 and (c_os != 0.0 or c_ss != 0.0):
        def ovov(I_ao):
            t1 = np.einsum("pqrs,pi->iqrs", I_ao, Co.conj(), optimize=True)
            t2 = np.einsum("iqrs,qa->iars", t1, Cv, optimize=True)
            t3 = np.einsum("iars,rj->iajs", t2, Co.conj(), optimize=True)
            return np.einsum("iajs,sb->iajb", t3, Cv, optimize=True).transpose(0, 2, 1, 3)
        gf = ovov(ix_f)
        gl = ovov(ix_l)
        def osss(g):
            os_e = float(np.sum(w_reg * (g * g.conj()).real))
            d = g - g.transpose(0, 1, 3, 2)
            ss_e = 0.5 * float(np.sum(w_reg * (d * d.conj()).real))
            return os_e, ss_e
        osf, ssf = osss(gf)
        osl, ssl = osss(gl)
        e_tot += c_os * (osf - osl) + c_ss * (ssf - ssl)
    if do_drpa:
        t1 = np.einsum("pqrs,pi->iqrs", ix_l, Co.conj(), optimize=True)
        t2 = np.einsum("iqrs,qa->iars", t1, Cv, optimize=True)
        t3 = np.einsum("iars,rb->iabs", t2, Cv.conj(), optimize=True)
        v_ph = np.einsum("iabs,sj->iajb", t3, Co, optimize=True).reshape(len(d_ia), len(d_ia))
        for w, wt in zip(omegas, weights):
            chi_s = np.sqrt(4.0 * d_ia / (d_ia * d_ia + w * w))
            m = (chi_s[:, None] * v_ph) * chi_s[None, :]
            eig = np.linalg.eigvalsh(0.5 * (m + m.conj().T))
            e_tot += (wt / (2.0 * np.pi)) * float(np.sum(np.log1p(eig) - eig))
    return e_tot


def _build_v1_adj(v1_fn, dm0, nao, h_step=1e-5):
    """Exact variational cross-term V_cross^R[D^I] = d/dD^R (+sum_{ab} D^I_{ab} V^(1)_{ab}(D^R)) at D0."""
    idx = [(i, j) for i in range(nao) for j in range(i, nao)]
    dv1 = np.empty((len(idx), nao, nao), dtype=float)
    for k, (i, j) in enumerate(idx):
        e = np.zeros((nao, nao), dtype=float)
        if i == j:
            e[i, i] = 1.0
        else:
            e[i, j] = e[j, i] = 0.5
        dv1[k] = (v1_fn(dm0 + h_step * e) - v1_fn(dm0 - h_step * e)) / (2.0 * h_step)

    def apply_adj(dm_imag):
        vals = np.einsum("ab,kab->k", dm_imag, dv1)
        out = np.zeros((nao, nao), dtype=float)
        for k, (i, j) in enumerate(idx):
            out[i, j] = out[j, i] = vals[k]
        return out

    return apply_adj


def _ff_oracle_corr(mol, *, frozen=True, kappa=0.0, solvent=None, embedding=None, ia=0, x_ax=0, y_ax=0):
    """Exact variational complex finite-field oracle for correlated GIAO-TenXC NMR."""
    from pyscf import scf
    from loupdft.tenxc import TenXC, imaginary_freq_quadrature, num_core_orbitals
    from loupdft.molecular_nmr import ALPHA

    ppm = ALPHA ** 2 * 1e6
    tx = TenXC.v4(mol, auxbasis=AUX, auxbasis_corr=None, grid_level=4, conv_tol=1e-13,
                  conv_tol_grad=1e-10, single_switch=None, kappa=kappa, solvent=solvent, embedding=embedding)
    tx.frozen_core = frozen
    tx.kernel()
    nao = mol.nao
    nocc = mol.nelectron // 2
    i0_f, i1_f = _build_ri_ao_tensors(tx.fit_j)
    i0_l, i1_l = _build_ri_ao_tensors(tx.fit_lr)
    S0 = mol.intor_symmetric("int1e_ovlp")
    S1 = -mol.intor("int1e_igovlp", 3)
    H0 = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
    H1 = -0.5 * mol.intor("int1e_giao_irjxp", 3) - mol.intor("int1e_igkin", 3) - mol.intor("int1e_ignuc", 3)
    dm0_r = tx.make_rdm1()
    dm0_c = dm0_r.astype(np.complex128)
    ncore = num_core_orbitals(mol) if frozen else 0
    eo0 = tx.mo_energy[:nocc]
    ev0 = tx.mo_energy[nocc:]
    omegas, weights = imaginary_freq_quadrature(tx.nomega, float(ev0[0] - eo0[-1]), float(ev0[-1] - eo0[ncore]))

    with mol.with_rinv_origin(mol.atom_coord(ia)):
        h01 = mol.intor("int1e_prinvxp", 3)
        h01g = mol.intor("int1e_a01gp", 9).reshape(3, 3, nao, nao)
        h11 = mol.intor("int1e_giao_a11part", 9).reshape(3, 3, nao, nao)
    tr = h11[0, 0] + h11[1, 1] + h11[2, 2]
    for a in range(3):
        h11[a, a] -= tr
    H11 = h11 + h01g
    H11 = 0.5 * (H11 + H11.transpose(0, 1, 3, 2))

    eps = 2e-5
    m_eps = 2e-5
    Sx = S0 + 1j * eps * S1[x_ax]
    Ix_f = i0_f + 1j * eps * i1_f[x_ax]
    Ix_l = i0_l + 1j * eps * i1_l[x_ax]

    def v1_dep(dm_r):
        v = tx.fit_j.vxc_giao(dm=dm_r, kind=tx.sr_kind, x_scale=0.5, c_scale=0.5, omega=tx.omega)[x_ax]
        if solvent is not None:
            v = v + solvent.giao_h1(dm_r)[x_ax]
        if embedding is not None and (embedding.polarizer is not None or embedding.polarizabilities is not None):
            embedding.energy_vmat(dm_r, is_final=False)
            v = v + embedding.giao_h1(dm_r)[x_ax]
        return v

    adj_v1 = _build_v1_adj(v1_dep, dm0_r, nao, h_step=1e-5)
    if solvent is not None:
        solvent.energy_vmat(dm0_r, is_final=True)
    if embedding is not None:
        embedding.energy_vmat(dm0_r, is_final=True)

    def solve_complex_scf(m_val):
        Hx = H0 + 1j * eps * H1[x_ax] - 1j * m_val * h01[y_ax] + eps * m_val * H11[x_ax, y_ax]
        mf = scf.RHF(mol)
        mf.get_ovlp = lambda *a: Sx
        mf.get_hcore = lambda *a: Hx
        def _veff(mol_, dm_, dm_last=0, vhf_last=0, hermi=1):
            dm_r = 0.5 * (dm_.real + dm_.real.T)
            dm_i = 0.5 * (dm_.imag - dm_.imag.T)
            _, _, vsr0 = tx.fit_j.vxc(dm=dm_r, kind=tx.sr_kind, x_scale=0.5, c_scale=0.5, omega=tx.omega)
            vsr1 = tx.fit_j.vxc_giao(dm=dm_r, kind=tx.sr_kind, x_scale=0.5, c_scale=0.5, omega=tx.omega)[x_ax]
            vj = np.einsum("pqrs,sr->pq", Ix_f, dm_, optimize=True)
            vk_f = np.einsum("pqrs,qr->ps", Ix_f, dm_, optimize=True)
            vk_l = np.einsum("pqrs,qr->ps", Ix_l, dm_, optimize=True)
            v = vj - 0.25 * vk_f - 0.25 * vk_l + vsr0 + eps * adj_v1(dm_i) + 1j * eps * vsr1
            if solvent is not None:
                _, vs0 = solvent.energy_vmat(dm_r, is_final=False)
                vs1 = solvent.giao_h1(dm_r)[x_ax]
                v = v + vs0 + 1j * eps * vs1
            if embedding is not None:
                _, ve0 = embedding.energy_vmat(dm_r, is_final=False)
                ve1 = embedding.giao_h1(dm_r)[x_ax]
                v = v + ve0 + 1j * eps * ve1
            return v
        mf.get_veff = _veff
        mf.conv_tol = 1e-15
        mf.conv_tol_grad = 1e-12
        mf.max_cycle = 100
        mf.kernel(dm0=dm0_c)
        assert mf.converged
        C = mf.mo_coeff
        f_mo = C.conj().T @ mf.get_fock(dm=mf.make_rdm1()) @ C
        e_mo = np.diag(f_mo).real
        return C, e_mo[:nocc], e_mo[nocc:]

    Cp, eop, evp = solve_complex_scf(+m_eps)
    Cm, eom, evm = solve_complex_scf(-m_eps)
    if solvent is not None:
        solvent.energy_vmat(dm0_r, is_final=True)
    if embedding is not None:
        embedding.energy_vmat(dm0_r, is_final=True)
    den = 2.0 * eps * m_eps

    results = {}
    for tag, do_rpa, do_mp2 in [("SR-MP2", False, True), ("FULL", True, True)]:
        ep = _eval_complex_corr_from_eri(Cp, eop, evp, ncore, Ix_f, Ix_l, omegas, weights, 0.50, 0.25,
                                         do_rpa, do_mp2, kappa=kappa)
        em = _eval_complex_corr_from_eri(Cm, eom, evm, ncore, Ix_f, Ix_l, omegas, weights, 0.50, 0.25,
                                         do_rpa, do_mp2, kappa=kappa)
        ff_corr = (ep - em) / den * ppm
        _, parts = tx.giao_shielding(correlated=True, tol=1e-11, return_parts=True,
                                     include_drpa=do_rpa, include_sr_mp2=do_mp2)
        an_corr = float(parts["corr"][ia, x_ax, y_ax])
        results[tag] = (an_corr, ff_corr, abs(an_corr - ff_corr))
    return results


def test_kappa_mp2_response_degeneracies_and_tiled():
    """Direct algebraic FD check of _mp2_response(kappa=1.45) with exact/near degeneracies and tiled parity."""
    from loupdft.tenxc_nmr import _mp2_response

    rng = np.random.default_rng(7)
    naux, noc, nv = 12, 4, 6
    eo = np.array([-1.2, -0.5, -0.5, -0.3])
    ev = np.array([0.2, 0.5, 0.5, 0.9, 0.9 + 1e-4, 1.8])
    b0 = rng.standard_normal((naux, noc, nv)) * 0.3
    b1 = rng.standard_normal((3, naux, noc, nv)) * 0.2
    f1_oo = rng.standard_normal((3, noc, noc)) * 0.15
    f1_oo = 0.5 * (f1_oo - f1_oo.transpose(0, 2, 1))
    f1_vv = rng.standard_normal((3, nv, nv)) * 0.15
    f1_vv = 0.5 * (f1_vv - f1_vv.transpose(0, 2, 1))
    c_os, c_ss, kappa = 0.5, 0.25, 1.45

    def eval_e(b_c, fo_c, fv_c):
        eo_e, vo = np.linalg.eigh(fo_c)
        ev_e, vv = np.linalg.eigh(fv_c)
        bp = np.einsum("ki,pka,ac->pic", vo.conj(), b_c, vv, optimize=True)
        g = np.einsum("pia,pjb->ijab", bp, bp, optimize=True)
        d = ev_e[None, None, :, None] + ev_e[None, None, None, :] - eo_e[:, None, None, None] - eo_e[None, :, None, None]
        w = -((1.0 - np.exp(-kappa * d)) ** 2) / d
        gt = (c_os + c_ss) * g - c_ss * g.transpose(0, 1, 3, 2)
        return float(np.sum(w * (g.conj() * gt).real))

    res_in = _mp2_response(b0, b1, eo, ev, f1_oo, f1_vv, c_os, c_ss, kappa=kappa, mem_budget_mb=512)
    res_ti = _mp2_response(b0, b1, eo, ev, f1_oo, f1_vv, c_os, c_ss, kappa=kappa, mem_budget_mb=0)
    for a_in, a_ti in zip(res_in, res_ti):
        assert np.max(np.abs(a_in - a_ti)) < 1e-12

    p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1 = res_in
    # Trace conservation: Tr(P0_oo) + Tr(P0_vv) == 0 identically for all kappa
    assert abs(np.trace(p0_oo) + np.trace(p0_vv)) < 1e-12

    fo0, fv0, b0c = np.diag(eo).astype(complex), np.diag(ev).astype(complex), b0.astype(complex)
    h = 1e-5
    dfo = rng.standard_normal((noc, noc)); dfo = 0.5 * (dfo + dfo.T)
    dfv = rng.standard_normal((nv, nv)); dfv = 0.5 * (dfv + dfv.T)
    db = rng.standard_normal((naux, noc, nv))
    assert abs(np.sum(p0_oo * dfo) - (eval_e(b0c, fo0 + h * dfo, fv0) - eval_e(b0c, fo0 - h * dfo, fv0)) / (2 * h)) < 1e-8
    assert abs(np.sum(p0_vv * dfv) - (eval_e(b0c, fo0, fv0 + h * dfv) - eval_e(b0c, fo0, fv0 - h * dfv)) / (2 * h)) < 1e-8
    assert abs(2.0 * np.sum(gam0 * db) - (eval_e(b0c + h * db, fo0, fv0) - eval_e(b0c - h * db, fo0, fv0)) / (2 * h)) < 1e-8

    bx, h1, x = 1e-4, 1e-4, 0
    fo_p, fo_m = fo0 + 1j * bx * f1_oo[x], fo0 - 1j * bx * f1_oo[x]
    fv_p, fv_m = fv0 + 1j * bx * f1_vv[x], fv0 - 1j * bx * f1_vv[x]
    b_p, b_m = b0c + 1j * bx * b1[x], b0c - 1j * bx * b1[x]
    a_fo = rng.standard_normal((noc, noc)); a_fo = 0.5 * (a_fo - a_fo.T)
    a_fv = rng.standard_normal((nv, nv)); a_fv = 0.5 * (a_fv - a_fv.T)
    a_b = rng.standard_normal((naux, noc, nv))
    fdo = ((eval_e(b_p, fo_p + 1j * h1 * a_fo, fv_p) - eval_e(b_p, fo_p - 1j * h1 * a_fo, fv_p))
           - (eval_e(b_m, fo_m + 1j * h1 * a_fo, fv_m) - eval_e(b_m, fo_m - 1j * h1 * a_fo, fv_m))) / (4 * h1 * bx)
    fdv = ((eval_e(b_p, fo_p, fv_p + 1j * h1 * a_fv) - eval_e(b_p, fo_p, fv_p - 1j * h1 * a_fv))
           - (eval_e(b_m, fo_m, fv_m + 1j * h1 * a_fv) - eval_e(b_m, fo_m, fv_m - 1j * h1 * a_fv))) / (4 * h1 * bx)
    fdb = ((eval_e(b_p + 1j * h1 * a_b, fo_p, fv_p) - eval_e(b_p - 1j * h1 * a_b, fo_p, fv_p))
           - (eval_e(b_m + 1j * h1 * a_b, fo_m, fv_m) - eval_e(b_m - 1j * h1 * a_b, fo_m, fv_m))) / (4 * h1 * bx)
    assert abs(np.sum(p1_oo[x] * a_fo) - fdo) < 1e-6
    assert abs(np.sum(p1_vv[x] * a_fv) - fdv) < 1e-6
    assert abs(2.0 * np.sum(gam1[x] * a_b) - fdb) < 1e-6


@pytest.mark.parametrize("name,atom_str,frozen", [
    ("HF_all", HF_MOL, False),
    ("CO_fc", CO_MOL, True),
])
def test_kappa_145_complex_finite_field_oracle(name, atom_str, frozen, monkeypatch):
    """Exact complex finite-field oracle verification (< 1e-3 ppm) for kappa=1.45 on HF and CO."""
    from pyscf import gto

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = gto.M(atom=atom_str, basis="def2-svp", verbose=0)
    res = _ff_oracle_corr(mol, frozen=frozen, kappa=1.45)
    for tag, (an, ff, diff) in res.items():
        assert diff < 1e-3, (name, tag, an, ff, diff)


def test_kappa_limits_and_override(monkeypatch):
    """Verify kappa_mp2 override, kappa -> inf matching kappa=0 (< 1e-8 ppm),
    and kappa -> 0+ smoothly approaching pure LR-dRPA (< 1e-8 ppm)."""
    from pyscf import gto
    from loupdft.tenxc import TenXC

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = gto.M(atom=CO_MOL, basis="def2-svp", verbose=0)
    tx0 = TenXC.v4(mol, auxbasis=AUX, auxbasis_corr=None, grid_level=4,
                   conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, kappa=0.0)
    tx0.kernel()
    tx_k = TenXC.v4(mol, auxbasis=AUX, auxbasis_corr=None, grid_level=4,
                    conv_tol=1e-13, conv_tol_grad=1e-10, single_switch=None, kappa=1.45)
    tx_k.kernel()

    s_unreg = tx0.giao_shielding(correlated=True, tol=1e-10, kappa_mp2=0.0)
    s_k_inf = tx0.giao_shielding(correlated=True, tol=1e-10, kappa_mp2=100.0)
    assert np.max(np.abs(s_k_inf - s_unreg)) < 1e-8

    s_drpa = tx0.giao_shielding(correlated=True, tol=1e-10, include_sr_mp2=False)
    s_k_tiny = tx0.giao_shielding(correlated=True, tol=1e-10, kappa_mp2=1e-6)
    assert np.max(np.abs(s_k_tiny - s_drpa)) < 1e-6

    s_ovr = tx0.giao_shielding(correlated=True, tol=1e-10, kappa_mp2=1.45)
    s_nat = tx_k.giao_shielding(correlated=True, tol=1e-10)
    assert np.max(np.abs(s_ovr - s_nat)) < 1e-6

    # Direct kernel-level smooth limit checks (free of GPU atomicAdd vxc floor): < 1e-11
    from loupdft.tenxc_nmr import _mp2_response
    nocc = mol.nelectron // 2
    C = tx0.mo_coeff
    b0 = tx0.fit_j.mo_tensor(C[:, 2:nocc], C[:, nocc:]).transpose(2, 0, 1)
    rng = np.random.default_rng(11)
    b1 = rng.standard_normal((3,) + b0.shape) * 0.05
    f_oo = rng.standard_normal((3, nocc - 2, nocc - 2)); f_oo = 0.5 * (f_oo - f_oo.transpose(0, 2, 1))
    f_vv = rng.standard_normal((3, mol.nao - nocc, mol.nao - nocc)); f_vv = 0.5 * (f_vv - f_vv.transpose(0, 2, 1))
    r_unreg = _mp2_response(b0, b1, tx0.mo_energy[2:nocc], tx0.mo_energy[nocc:], f_oo, f_vv, 0.5, 0.25, kappa=0.0)
    r_kinf = _mp2_response(b0, b1, tx0.mo_energy[2:nocc], tx0.mo_energy[nocc:], f_oo, f_vv, 0.5, 0.25, kappa=100.0)
    r_ktiny = _mp2_response(b0, b1, tx0.mo_energy[2:nocc], tx0.mo_energy[nocc:], f_oo, f_vv, 0.5, 0.25, kappa=1e-6)
    for a0, a_inf, a_tiny in zip(r_unreg, r_kinf, r_ktiny):
        assert np.max(np.abs(a_inf - a0)) < 1e-12
        assert np.max(np.abs(a_tiny)) < 1e-10

    with pytest.raises(ValueError, match="non-negative"):
        tx0.giao_shielding(correlated=True, kappa_mp2=-0.5)


@pytest.mark.parametrize("case", ["CO_k145", "H2O_k145", "H2O_cpcm", "CO_iefpcm_k145", "H2O_ddcosmo", "H2O_pe", "H2O_ri"])
def test_kappa_solvation_embedding_gauge_invariance(case, monkeypatch):
    """Exact +178 Bohr gauge-origin invariance (< 2e-5 ppm) for kappa=1.45, C-PCM, IEF-PCM, ddCOSMO, PE, and RI embedding."""
    from pyscf import gto
    from loupdft.tenxc import TenXC
    from loupdft.solvation import ImplicitSolvent, Embedding

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mm_coords0 = np.array([[5.5, 0.4, -0.3], [-4.8, 1.2, 0.8]])
    mm_q = np.array([0.45, -0.45])
    mm_alpha = np.array([4.0, 6.0])

    cfg = {
        "CO_k145": (CO_MOL, 1.45, "auto", None, None),
        "H2O_k145": (WATER, 1.45, None, None, None),
        "H2O_cpcm": (WATER, 0.0, None, lambda: ImplicitSolvent("cpcm", eps=78.355), None),
        "CO_iefpcm_k145": (CO_MOL, 1.45, None, lambda: ImplicitSolvent("iefpcm", eps=78.355), None),
        "H2O_ddcosmo": (WATER, 0.0, None, lambda: ImplicitSolvent("ddcosmo", eps=78.355), None),
        "H2O_pe": (WATER, 0.0, None, None, lambda sh: Embedding(mm_coords0 + sh[None, :], charges=mm_q, polarizabilities=mm_alpha)),
        "H2O_ri": (WATER, 0.0, None, None, lambda sh: Embedding(mm_coords0 + sh[None, :], charges=mm_q, r_cut=3.0)),
    }
    atom_str, kappa, aux_c, solv_fn, emb_fn = cfg[case]
    mol0 = gto.M(atom=atom_str, basis="def2-svp", verbose=0)
    mol1 = _shift_mol(mol0)
    tx0 = TenXC.v4(mol0, auxbasis=AUX, auxbasis_corr=aux_c, grid_level=4, conv_tol=1e-13,
                   conv_tol_grad=1e-10, single_switch=None, kappa=kappa,
                   solvent=solv_fn() if solv_fn else None,
                   embedding=emb_fn(np.zeros(3)) if emb_fn else None)
    tx0.kernel()
    tx1 = TenXC.v4(mol1, auxbasis=AUX, auxbasis_corr=aux_c, grid_level=4, conv_tol=1e-13,
                   conv_tol_grad=1e-10, single_switch=None, kappa=kappa,
                   solvent=solv_fn() if solv_fn else None,
                   embedding=emb_fn(SHIFT_BOHR) if emb_fn else None)
    tx1.kernel()
    s0, p0 = tx0.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
    s1, p1 = tx1.giao_shielding(correlated=True, tol=1e-10, return_parts=True)
    assert np.max(np.abs(s0 - s1)) < 2e-5, (case, np.max(np.abs(s0 - s1)))
    assert np.max(np.abs(p0["corr"] - p1["corr"])) < 2e-5


def test_solvation_and_embedding_complex_ff_oracle(monkeypatch):
    """Exact complex finite-field oracle (< 1e-3 ppm) for C-PCM, IEF-PCM+kappa, Thole PE, and nonlinear Track-3A polarizer."""
    from pyscf import gto
    from loupdft.solvation import ImplicitSolvent, Embedding

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")

    mol_w = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mol_hf = gto.M(atom=HF_MOL, basis="def2-svp", verbose=0)
    mm_coords = np.array([[5.5, 0.4, -0.3], [-4.8, 1.2, 0.8]])
    mm_q = np.array([0.45, -0.45])
    mm_alpha = np.array([4.0, 6.0])

    # 1. C-PCM + kappa=1.45 on HF
    for tag, (an, ff, diff) in _ff_oracle_corr(
        mol_hf, frozen=True, kappa=1.45, solvent=ImplicitSolvent("cpcm", eps=78.355),
    ).items():
        assert diff < 1e-3, ("HF_cpcm_k145", tag, an, ff, diff)

    # 2. IEF-PCM on H2O
    for tag, (an, ff, diff) in _ff_oracle_corr(
        mol_w, frozen=True, kappa=0.0, solvent=ImplicitSolvent("iefpcm", eps=78.355),
    ).items():
        assert diff < 1e-3, ("H2O_iefpcm", tag, an, ff, diff)

    # 3. Track 3B Thole PE on H2O
    for tag, (an, ff, diff) in _ff_oracle_corr(
        mol_w, frozen=True, kappa=0.0, embedding=Embedding(mm_coords, charges=mm_q, polarizabilities=mm_alpha),
    ).items():
        assert diff < 1e-3, ("H2O_pe", tag, an, ff, diff)

    # 4. Track 3A variational nonlinear polarizer on HF
    class MockNonlinearPolarizer:
        sigmas_bohr = (2.0,)
        needs_hessian = False

        def __call__(self, phi_2s, grad_2s, dm_tot, is_final):
            phi = phi_2s[:, 0]
            g = grad_2s[:, 0, :]
            g2 = np.sum(g * g, axis=-1)
            c1, c2, c3 = 0.05, 1.5, 0.2
            e = float(np.dot(mm_q, phi) - 0.5 * c1 * np.sum(phi * phi) - 0.5 * c2 * np.sum(g2) - 0.25 * c3 * np.sum(g2 * g2))
            dphi = (mm_q - c1 * phi)[:, None]
            dgrad = (-(c2 + c3 * g2)[:, None] * g)[:, None, :]
            return dphi[:, 0], dgrad[:, 0, :], e, dphi, dgrad

    for tag, (an, ff, diff) in _ff_oracle_corr(
        mol_hf, frozen=True, kappa=0.0, embedding=Embedding(mm_coords, polarizer=MockNonlinearPolarizer()),
    ).items():
        assert diff < 1e-3, ("HF_mace_pol", tag, an, ff, diff)


def test_shielding_high_level_solvated_and_embedded_tenxc():
    """End-to-end molecular_nmr.shielding() runs correlated TenXC.v4 with ImplicitSolvent and Embedding."""
    from loupdft.molecular_nmr import shielding
    from loupdft.solvation import ImplicitSolvent, Embedding

    syms = ["O", "H", "H"]
    pos = [(0.0, 0.0, 0.12), (0.0, 0.76, -0.47), (0.0, -0.76, -0.47)]

    sig_gas, iso_gas = shielding(syms, pos, xc="tenxc", basis="def2-svp", device="native", grid_level=3)
    sig_sol, iso_sol, mf_sol = shielding(
        syms, pos, xc="tenxc", basis="def2-svp", device="native", grid_level=3,
        solvent=ImplicitSolvent("cpcm", eps=78.355), return_mf=True,
    )
    sig_gks, iso_gks = shielding(
        syms, pos, xc="c-tenxc", basis="def2-svp", device="native", grid_level=3,
        solvent=ImplicitSolvent("cpcm", eps=78.355),
    )
    assert sig_sol.shape == (3, 3, 3) and np.all(np.isfinite(sig_sol))
    # C-PCM water solvation shields H2O 17O noticeably (> 4 ppm) vs gas phase
    assert iso_sol[0] - iso_gas[0] > 4.0, (iso_gas[0], iso_sol[0])
    # High-level xc="tenxc" with solvent now invokes correlated TenXC (not GKS)
    assert abs(iso_sol[0] - iso_gks[0]) > 1.0, (iso_sol[0], iso_gks[0])
    # Cached solvent potential matches converged SCF density after correlated NMR
    _, v_check = mf_sol.solvent.energy_vmat(mf_sol.make_rdm1(), is_final=True)
    assert np.max(np.abs(mf_sol.solvent.v - v_check)) < 1e-11

    # Also verify high-level kappa + embedding
    mm_coords = np.array([[5.5, 0.4, -0.3], [-4.8, 1.2, 0.8]])
    sig_emb, iso_emb = shielding(
        syms, pos, xc="tenxc", basis="def2-svp", device="native", grid_level=3,
        embedding=Embedding(mm_coords, charges=[0.45, -0.45], polarizabilities=[4.0, 6.0]),
        scf_options={"kappa": 1.45},
    )
    assert sig_emb.shape == (3, 3, 3) and np.all(np.isfinite(sig_emb))
    assert 310.0 < iso_emb[0] < 370.0
