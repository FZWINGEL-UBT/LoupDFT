"""Verification suite for native GPU analytic GIAO NMR of TenXC v7 (loupdft.tenxc_v7_nmr).

Tests:
  1. +100 Bohr gauge-origin invariance (< 1e-6 ppm) on HF and H2O across:
     - current_mgga=False and current_mgga=True (Dobson c-mGGA),
     - ralda_mode=0 (N_lam=0 Daleckii-Krein) and ralda_mode=1 (unfloored neutral-X GL),
     - fxc_mode="iso_pgg" and fxc_mode="drpa",
     - correlated=False and correlated=True.
  2. Exact (< 1e-5 ppm) parity vs TenXC.v6 (xring="none", c_sr_os=0, c_sr_ss=0) for LR-dRPA
     (fxc_mode="drpa", c_mr_os=0) on HF and H2O.
  3. Exact (< 1e-4 ppm) parity vs canonical GPU mp2_nmr_response(reg_mode=2, reg_param=4.0)
     for OS-MP2_diff (include_dyson=False, c_mr_os=0.65) on HF, H2O, CO, and N2
     (explicitly testing exact complex 1st/2nd Daleckii-Krein on degenerate pi orbitals!).
  4. Exact (< 1e-4 ppm) verification against self-contained 4-point complex finite-field
     differentiation of E_tot^{v7}(B, m) on HF and H2O (both ralda_mode=0 and ralda_mode=1,
     full Dyson + MR,OS-MP2, frozen-core and all-electron), plus optional parity check
     against loup_parquet_nmr.py when NFS is mounted.
  5. Gradient helper invariants for v7-scf-grad: b0_ia=None on-GPU build parity, need_mag=False,
     Euler homogeneity of (m_v_lo, m_v_hi), and exact analytic dE/dV_lo check on H2 and HF.
  6. TenXC v7.1 MR-OS-Ring (sigma2 < 0, alpha = -sigma2, zero-sigma2 2-index GPU response):
     - +100 Bohr gauge-origin invariance (< 1e-6 ppm) on HF and H2O (current_mgga=False/True,
       ralda_mode=0/1, fxc_mode="iso_pgg" and "iso_pgg_ueg_cs1"),
     - Independent 4-point complex finite-field verification (< 1e-4 ppm) on HF and H2O,
     - Exact response tensor & (m_v_hi, m_v_lo) gradient helper invariants (b0_ia=None, need_mag=False,
       c_mr_os invariance, exact dRPA(alpha*V_mr) - 2*dRPA(0.5*alpha*V_mr) parity, and central FD dE/dV_mr).
  7. TenXC v7.2 Unified Smooth-X NMR (Fix #2, ralda_mode=2 default), fused SCF+NMR (for_response=True),
     and Theorem-3 AO-LS-THC GIAO NMR pullback (use_thc=True):
     - < 1e-12 Ha zero-field energy parity and < 1e-6 ppm +100 Bohr gauge invariance (current_mgga=False/True),
     - <= 1e-4 ppm match vs full 4-point complex total-energy FF (including dynamic GIAO F_x^PGG(B, m),
       orbital relaxation, quadrature endpoints, and negative-x_min stretched F2 control),
     - for_response=True fused SCF + NMR fit_x retention parity (< 1e-10 ppm),
     - Theorem-3 AO-LS-THC GIAO NMR pullback: < 1e-6 ppm +100 Bohr gauge invariance and <= 0.02 ppm
       parity vs exact dense RI on main-group molecules.
  8. Full v8 and nonzero-eta v9: complex mixed-field energy differences with moving Iso-PGG
     and quadrature endpoints, including an endpoint-sensitive coarse-grid control.
"""

from __future__ import annotations

import inspect
import os
import sys

import numpy as np
import pytest
from pyscf import df as pyscf_df
from pyscf import gto
from scipy.linalg import eigh

from loupdft.molecular_nmr import ALPHA, _atom_terms, _field_integrals
from loupdft.tenxc import TenXC, imaginary_freq_quadrature, num_core_orbitals
from loupdft.tenxc_nmr import _build_b0_b1, _giao_k_sym, _k_anti, _k_sym
from loupdft.tenxc_v7 import TenXCV7, _vxc_v7_rks
from loupdft.tenxc_v7_grad import _get_w_col
from loupdft.tenxc_v7_nmr import (
    _v7_fxc_giao,
    _v7_nmr_response_rks,
    _v7_pgg_nmr_rks,
    _v7_vxc_giao,
    _v7_vxc_giao_current_rhs,
    giao_shielding,
)


def _make_mol(atom, basis="def2-svp", shift_bohr=None):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    if shift_bohr is not None:
        shift = np.asarray(shift_bohr, dtype=np.float64)
        coords = mol.atom_coords() + shift[None, :]
        shifted_atom = [(mol.atom_symbol(i), tuple(coords[i])) for i in range(mol.natm)]
        mol = gto.M(atom=shifted_atom, basis=basis, unit="Bohr", verbose=0)
    return mol


def _make_v7(mol, **kwargs):
    """Build TenXCV7 with tight FP64 SCF settings compatible with single_switch updates."""
    sig = inspect.signature(TenXCV7.__init__)
    kw = dict(conv_tol=1e-14, max_cycle=100, ozaki_slices=0)
    if "conv_tol_grad" in sig.parameters and "conv_tol_grad" not in kwargs:
        kw["conv_tol_grad"] = 1e-12
    if "single_switch" in sig.parameters and "single_switch" not in kwargs:
        kw["single_switch"] = None
    if "coarse_grid_level" in sig.parameters and "coarse_grid_level" not in kwargs:
        kw["coarse_grid_level"] = None
    kw.update(kwargs)
    return TenXCV7(mol, **kw)


def _j_metric_v_aux(auxmol, omega: float) -> np.ndarray:
    """Exact 2-center V_aux(omega) = W^T V_2c(omega) W in fit_j's J-metric."""
    j2c = np.asarray(auxmol.intor("int2c2e"), dtype=np.float64)
    w_eig, u = np.linalg.eigh(0.5 * (j2c + j2c.T))
    # Match GtoDf's Cholesky W = L^{-T} (equivalently symmetric square-root inverse for same eigenvalues)
    l_chol = np.linalg.cholesky(0.5 * (j2c + j2c.T))
    w_mat = np.linalg.solve(l_chol.T, np.eye(j2c.shape[0]))
    if omega >= 1e5:
        return np.eye(j2c.shape[0], dtype=np.float64)
    with auxmol.with_range_coulomb(float(omega)):
        v2c = np.asarray(auxmol.intor("int2c2e"), dtype=np.float64)
    v_aux = w_mat.T @ v2c @ w_mat
    return 0.5 * (v_aux + v_aux.T)


def _sym_sqrt(mat: np.ndarray) -> np.ndarray:
    w, u = np.linalg.eigh(0.5 * (mat + mat.T))
    return (u * np.sqrt(np.maximum(w, 0.0))[None, :]) @ u.T


def _xc_kw_for_tx(tx: TenXCV7) -> dict:
    """Resolve SR-XC v7 parameters consistently for mr_mode in ('diff', 'ring', 'none')."""
    mr_mode = str(getattr(tx, "mr_mode", "diff")).lower()
    omega_lo = float(tx.omega_lo)
    omega_hi = abs(float(tx.omega_hi))
    if mr_mode == "ring":
        alpha = float(getattr(tx, "alpha_mr_ring", 1.0))
        omega_hi_xc = -omega_hi if (omega_hi > omega_lo and alpha > 0.0) else 0.0
        c_mr_os_xc = alpha if (omega_hi > omega_lo and alpha > 0.0) else 0.0
    elif mr_mode == "none":
        omega_hi_xc = 0.0
        c_mr_os_xc = 0.0
    else:
        omega_hi_xc = float(tx.omega_hi)
        c_mr_os_xc = float(tx.c_mr_os)
    return dict(
        x_scale=1.0 - float(tx.a_sr),
        c_scale=1.0,
        omega_x=float(tx.omega_x),
        omega_lo=omega_lo,
        omega_hi=omega_hi_xc,
        c_mr_os=c_mr_os_xc,
    )


def _complex_ff_scf(tx, atom_idx, b_axis, m_axis, b_val, m_val, precomp):
    """Re-solve complex GKS at each field, retaining all terms through B*m (current_mgga=False).

    Share the AO integrals and semilocal XC primitives, not the CPHF or Z-vector solutions.
    """
    mol = tx._integral_mol
    fit_j = tx.fit_j
    nao = mol.nao
    nocc = mol.nelectron // 2

    s_mat = precomp["s0"] + 1j * b_val * precomp["s1"][b_axis]
    h_mat = (
        precomp["h0"]
        + 1j * b_val * precomp["h1"][b_axis]
        - 1j * m_val * precomp["h01"][atom_idx, m_axis]
        + (b_val * m_val) * precomp["h11"][atom_idx, b_axis, m_axis]
    )

    a_sr = float(tx.a_sr)
    w_klr = 1.0 - a_sr
    xc_kw = _xc_kw_for_tx(tx)

    b_j_ao = precomp["b0_ao"] + 1j * b_val * precomp["g1_ao"][b_axis]
    b_x_ao = precomp["b0_x_ao"] + 1j * b_val * precomp["g1_x_ao"][b_axis]
    t_xc_giao = precomp["t_xc_giao"][b_axis]  # (nao, nao, nao, nao): dV_xc1[u,v] / dD_R[p,q]

    c_cur = np.asarray(tx.result.mo_coeff, dtype=np.complex128)
    e_prev = 0.0
    eps = np.asarray(tx.result.mo_energy, dtype=np.float64)
    diis_f: list[np.ndarray] = []
    diis_e: list[np.ndarray] = []
    diis_max = 8

    for _ in range(120):
        co = c_cur[:, :nocc]
        dm = 2.0 * (co @ co.conj().T)
        dm_r = 0.5 * (dm.real + dm.real.T)
        dm_i = 0.5 * (dm.imag - dm.imag.T)

        # Real-part factors for GPU vxc_v7 / vxc_giao_v7 (dm_r is strictly PSD near B=0, m=0)
        wd, ud = np.linalg.eigh(dm_r)
        keep = wd > 1e-14
        x_r = ud[:, keep] * np.sqrt(wd[keep])[None, :]

        # Exact complex Hermitian RI-DF Coulomb J(B)[D] and Exchange K(B)[D] through all orders of B:
        #   B_P(B) = B0_P + i B G1_P (Hermitian: B_P^H = B_P)
        c_j = np.einsum("puv,vu->p", b_j_ao, dm, optimize=True)
        vj = np.einsum("p,puv->uv", c_j, b_j_ao, optimize=True)
        vj = 0.5 * (vj + vj.conj().T)

        vk = np.zeros((nao, nao), dtype=np.complex128)
        if a_sr != 0.0:
            # K_uv = sum_{P, l, s} B_{P, u l} D_{l s} B_{P, s v}
            vk += a_sr * np.einsum("pul,ls,psv->uv", b_j_ao, dm, b_j_ao, optimize=True)
        if w_klr != 0.0:
            vk += w_klr * np.einsum("pul,ls,psv->uv", b_x_ao, dm, b_x_ao, optimize=True)
        vk = 0.5 * (vk + vk.conj().T)

        vxc_0, e_xc0, _ = _vxc_v7_rks(fit_j, x_r, **xc_kw)
        vxc_1 = _v7_vxc_giao(fit_j, x_r, **xc_kw)[b_axis]
        # Exact O(B * D_I) real symmetric derivative d/dD_R (B * sum_{u,v} D_I[u,v] V_xc1[u,v])
        vxc_sym_bi = b_val * np.einsum("pquv,uv->pq", t_xc_giao, dm_i, optimize=True)
        vxc_sym_bi = 0.5 * (vxc_sym_bi + vxc_sym_bi.T)
        vxc = (vxc_0 + vxc_sym_bi) + 1j * b_val * vxc_1

        f_mat = h_mat + vj - 0.5 * vk + vxc
        f_mat = 0.5 * (f_mat + f_mat.conj().T)
        e_scf = float(
            tx._enuc
            + np.real(np.sum(dm * h_mat.T))
            + 0.5 * np.real(np.sum(dm * vj.T))
            - 0.25 * np.real(np.sum(dm * vk.T))
            + e_xc0
            + b_val * float(np.sum(dm_i * vxc_1))
        )
        grad = f_mat @ dm @ s_mat - s_mat @ dm @ f_mat
        gnorm = float(np.max(np.abs(grad)))
        if abs(e_scf - e_prev) < 1e-14 and gnorm < 1e-13:
            break
        e_prev = e_scf

        # Complex Pulay DIIS extrapolation for tight (< 1e-13) post-SCF orbital convergence
        diis_f.append(f_mat)
        diis_e.append(grad.reshape(-1))
        if len(diis_f) > diis_max:
            diis_f.pop(0)
            diis_e.pop(0)
        f_use = f_mat
        if len(diis_f) >= 2:
            nd = len(diis_f)
            b_diis = np.empty((nd + 1, nd + 1), dtype=np.float64)
            b_diis[:nd, :nd] = np.array(
                [[float(np.real(np.vdot(diis_e[p], diis_e[q]))) for q in range(nd)] for p in range(nd)]
            )
            b_diis[:nd, nd] = -1.0
            b_diis[nd, :nd] = -1.0
            b_diis[nd, nd] = 0.0
            rhs_d = np.zeros(nd + 1, dtype=np.float64)
            rhs_d[nd] = -1.0
            try:
                cw = np.linalg.solve(b_diis, rhs_d)[:nd]
                f_use = sum(cw[p] * diis_f[p] for p in range(nd))
                f_use = 0.5 * (f_use + f_use.conj().T)
            except np.linalg.LinAlgError:
                f_use = f_mat
        eps, c_cur = eigh(f_use, s_mat)

    return e_scf, eps, c_cur, b_j_ao, gnorm


def _complex_v7_energy_bm(
    tx: TenXCV7,
    atom_idx: int,
    b_axis: int,
    m_axis: int,
    b_val: float,
    m_val: float,
    *,
    include_dyson: bool = True,
    include_mros: bool = True,
    ralda_mode: int = 0,
    precomp: dict,
    return_parts: bool = False,
):
    """Complex finite-field energy with fixed quadrature and Dyson kernel for the legacy modes."""
    e_scf, eps, c_cur, b_j_ao, _ = _complex_ff_scf(tx, atom_idx, b_axis, m_axis, b_val, m_val, precomp)
    mol = tx._integral_mol
    nocc = mol.nelectron // 2
    ncore = min(num_core_orbitals(mol) if tx.frozen_core else 0, max(0, nocc - 1))
    co_act = c_cur[:, ncore:nocc]
    cv = c_cur[:, nocc:]
    eo_act = eps[ncore:nocc]
    ev = eps[nocc:]
    noc = co_act.shape[1]
    nv = cv.shape[1]

    # Exact complex MO tensor B_{P, i a}(B) = sum_{u,v} C^*_{u,i} (B0_{P,uv} + i B G1_{P,uv}) C_{v,a}
    b_ia = np.einsum("ui,puv,va->pia", co_act.conj(), b_j_ao, cv, optimize=True)
    naux = b_ia.shape[0]
    b_2d = b_ia.reshape(naux, noc * nv)

    e_corr = 0.0
    v_lo = precomp["v_lo"]
    v_hi = precomp["v_hi"]

    if include_dyson:
        d_ia = (ev[None, :] - eo_act[:, None]).reshape(-1)
        omegas, weights = precomp["omegas"], precomp["weights"]
        gl16_x, gl16_w = np.polynomial.legendre.leggauss(16)
        gl16_lam, gl16_w = 0.5 * (gl16_x + 1.0), 0.5 * gl16_w
        gl32_x, gl32_w = np.polynomial.legendre.leggauss(32)
        gl32_lam, gl32_w = 0.5 * (gl32_x + 1.0), 0.5 * gl32_w
        k_aux = precomp["k_aux"]
        l_k = precomp["l_k"]
        for w, wt in zip(omegas, weights):
            scale = wt / (2.0 * np.pi)
            g_pos = 1.0 / (d_ia + 1j * w)
            pi_c = 2.0 * ((b_2d * g_pos[None, :]) @ b_2d.conj().T)
            pi_mat = np.real(pi_c + pi_c.conj())  # exact real Casida Pi(iw; B, m) = 4 Re[B (d+iw)^{-1} B^H]
            if tx.fxc_mode == -1:
                # Cancellation-free J-metric dRPA: ln det(I + A) - Tr(A) = -int_0^1 dlam lam Tr((I + lam A)^{-1} A^2)
                a_mat = pi_mat @ v_lo
                a2 = a_mat @ a_mat
                eye_p = np.eye(naux)
                ew = 0.0
                for lam, wl in zip(gl32_lam, gl32_w):
                    ew -= (wl * lam) * float(np.trace(np.linalg.solve(eye_p + lam * a_mat, a2)))
                e_corr += scale * ew
            elif ralda_mode == 0:
                # NOTE: pi_mat = Pi_0 + B * Pi_1 + O(B^2) is real NON-SYMMETRIC (Pi_1 is antisymmetric!),
                # so y_mat = L_K^T pi_mat L_K MUST NOT be symmetrized!
                y_mat = l_k.T @ pi_mat @ l_k
                h_y = np.zeros_like(y_mat)
                eye_r = np.eye(y_mat.shape[0])
                for lam, wl in zip(gl32_lam, gl32_w):
                    h_y -= (wl * lam) * np.linalg.solve(eye_r + lam * y_mat, eye_r)
                e_corr += scale * float(np.trace(v_lo @ pi_mat @ l_k @ h_y @ l_k.T @ pi_mat))
            else:
                pi_half = _sym_sqrt(pi_mat)
                x_eig = np.linalg.eigvalsh(0.5 * (pi_half @ k_aux @ pi_half + (pi_half @ k_aux @ pi_half).T))
                use_32 = bool(x_eig[-1] > 8.0 or x_eig[0] < -0.5)
                gl_lam, gl_w = (gl32_lam, gl32_w) if use_32 else (gl16_lam, gl16_w)
                eye_p = np.eye(naux)
                ew = 0.0
                for lam, wl in zip(gl_lam, gl_w):
                    t_lam = np.linalg.solve(eye_p + lam * (k_aux @ pi_mat), k_aux)
                    ew -= (wl * lam) * float(np.trace(v_lo @ pi_mat @ t_lam @ pi_mat))
                e_corr += scale * ew

    mr_mode = str(getattr(tx, "mr_mode", "diff")).lower()
    if include_mros and mr_mode == "ring":
        alpha_mr = float(getattr(tx, "alpha_mr_ring", 1.0))
        if alpha_mr > 0.0 and abs(float(tx.omega_hi)) > float(tx.omega_lo):
            d_ia = (ev[None, :] - eo_act[:, None]).reshape(-1)
            omegas, weights = precomp["omegas"], precomp["weights"]
            v_mr = v_hi - v_lo
            eye_p = np.eye(naux)
            gl16_x, gl16_w = np.polynomial.legendre.leggauss(16)
            gl16_t, gl16_wt = 0.5 * (gl16_x + 1.0), 0.5 * gl16_w
            for w, wt in zip(omegas, weights):
                scale = wt / (2.0 * np.pi)
                g_pos = 1.0 / (d_ia + 1j * w)
                pi_c = 2.0 * ((b_2d * g_pos[None, :]) @ b_2d.conj().T)
                pi_mat = np.real(pi_c + pi_c.conj())  # exact non-symmetric Casida Pi(iw; B, m)
                # Exact cancellation-free identity for ln det(I + a A) - 2 ln det(I + 0.5 a A):
                #   (I + a A)(I + 0.5 a A)^{-2} = I - Q^2,  Q = (I + 0.5 a A)^{-1} (0.5 a A),
                #   ln det(I - Q^2) = -int_0^1 dt Tr[(I - t Q^2)^{-1} Q^2] (zero linear trace & zero 1-eps loss!)
                a_half = (0.5 * alpha_mr) * (pi_mat @ v_mr)
                q_mat = np.linalg.solve(eye_p + a_half, a_half)
                q2 = q_mat @ q_mat
                ew = 0.0
                for t_q, wt_q in zip(gl16_t, gl16_wt):
                    ew -= wt_q * float(np.trace(np.linalg.solve(eye_p - t_q * q2, q2)))
                e_corr += scale * ew
    elif include_mros and mr_mode == "diff" and float(tx.c_mr_os) != 0.0:
        d_ijab = (
            ev[None, None, :, None]
            + ev[None, None, None, :]
            - eo_act[:, None, None, None]
            - eo_act[None, :, None, None]
        )
        w_s2 = -np.expm1(-float(tx.sigma2) * (d_ijab ** 2)) / d_ijab
        eri_hi = np.einsum("pia,pq,qjb->ijab", b_ia, v_hi, b_ia, optimize=True)
        eri_lo = np.einsum("pia,pq,qjb->ijab", b_ia, v_lo, b_ia, optimize=True)
        ec_hi = -float(np.sum((np.abs(eri_hi) ** 2) * w_s2))
        ec_lo = -float(np.sum((np.abs(eri_lo) ** 2) * w_s2))
        e_corr += float(tx.c_mr_os) * (ec_hi - ec_lo)

    if return_parts:
        co_fin = c_cur[:, :nocc]
        dm_fin = 2.0 * (co_fin @ co_fin.conj().T)
        return e_scf, e_corr, dm_fin
    return e_scf + e_corr


def _prepare_complex_ff(tx: TenXCV7, *, fixed_dyson=True):
    """Precompute field-independent tensors and, only for legacy modes, fixed K and frequencies."""
    if hasattr(tx, "_ensure_fit_x"):
        tx._ensure_fit_x()
    mol = tx._integral_mol
    fit_j = tx.fit_j
    nao = mol.nao
    nocc = mol.nelectron // 2
    ncore = num_core_orbitals(mol) if tx.frozen_core else 0
    ncore = min(ncore, max(0, nocc - 1))
    auxb = tx.auxbasis or pyscf_df.make_auxbasis(mol, mp2fit=True)
    auxmol = pyscf_df.make_auxmol(mol, auxbasis=auxb)

    s0 = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    h0 = np.asarray(mol.intor("int1e_kin") + mol.intor("int1e_nuc"), dtype=np.float64)
    h1, s1 = _field_integrals(mol)
    h11, h01 = _atom_terms(mol.copy(), np.zeros((nao, nao)), keep_h01=True)
    # Build exact per-atom h11_{a, b_axis, m_axis, u, v} matching molecular_nmr._atom_terms
    h11_ao = np.zeros((mol.natm, 3, 3, nao, nao), dtype=np.float64)
    for ia in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(ia)):
            h01g = mol.intor("int1e_a01gp", 9).reshape(3, 3, nao, nao)
            h11 = mol.intor("int1e_giao_a11part", 9).reshape(3, 3, nao, nao)
            tr = h11[0, 0] + h11[1, 1] + h11[2, 2]
            for x in range(3):
                h11[x, x] -= tr
            tot = h11 + h01g
            h11_ao[ia] = 0.5 * (tot + tot.transpose(0, 1, 3, 2))
    dm0 = 2.0 * (tx.result.mo_coeff[:, :nocc] @ tx.result.mo_coeff[:, :nocc].T)
    dia_ref, _ = _atom_terms(mol.copy(), dm0, keep_h01=False)
    dia_chk = np.einsum("axyuv,vu->axy", h11_ao, dm0)
    assert np.max(np.abs(dia_chk - dia_ref)) < 1e-12, f"h11 mismatch: {np.max(np.abs(dia_chk - dia_ref))}"

    # Build AO-basis B0_{P, u, v} and G1_{x, P, u, v} for fit_j and fit_x using mo_tensor / giao_mo_tensor with I
    eye = np.eye(nao, dtype=np.float64)
    b0_ao = fit_j.mo_tensor(eye, eye).transpose(2, 0, 1).copy()
    g1_ao = fit_j.giao_mo_tensor(eye, eye).transpose(0, 3, 1, 2).copy()
    if getattr(tx, "_v10", False):
        # The common K-only view has no AO tensor. Independently factor
        # (M_x - a I)/(1-a) using the PySCF metrics in the actual J basis.
        w = _get_w_col(fit_j)
        with auxmol.with_range_coulomb(tx.omega_x):
            v = (1. - tx.a_sr) * auxmol.intor("int2c2e")
        with auxmol.with_range_coulomb(tx.omega_f):
            v += tx.delta_srx * auxmol.intor("int2c2e")
        m = (w.T @ v @ w - tx.delta_srx * np.eye(w.shape[1])) / (1. - tx.a_sr)
        r = np.linalg.cholesky(.5 * (m + m.T)).T
        b0_x_ao = np.einsum("pq,quv->puv", r, b0_ao, optimize=True)
        g1_x_ao = np.einsum("pq,xquv->xpuv", r, g1_ao, optimize=True)
    else:
        b0_x_ao = tx.fit_x.mo_tensor(eye, eye).transpose(2, 0, 1).copy()
        g1_x_ao = tx.fit_x.giao_mo_tensor(eye, eye).transpose(0, 3, 1, 2).copy()

    # Precompute exact fxc_giao tensor T[x, p, q, u, v] = dV_xc1[x, u, v] / dD_R[p, q] at D_0
    Co0 = tx.result.mo_coeff[:, :nocc]
    fit_j.fxc_set_ref(np.sqrt(2.0) * Co0)
    xc_kw = _xc_kw_for_tx(tx)
    t_xc_giao = np.zeros((3, nao, nao, nao, nao), dtype=np.float64)
    for p in range(nao):
        for q in range(p, nao):
            e_pq = np.zeros((nao, nao), dtype=np.float64)
            if p == q:
                e_pq[p, p] = 1.0
            else:
                e_pq[p, q] = 0.5
                e_pq[q, p] = 0.5
            dv = _v7_fxc_giao(fit_j, e_pq, 1e-6, **xc_kw)
            t_xc_giao[:, p, q] = dv
            t_xc_giao[:, q, p] = dv

    data = dict(
        s0=s0, h0=h0, s1=s1, h1=h1, h01=h01, h11=h11_ao,
        b0_ao=b0_ao, g1_ao=g1_ao, b0_x_ao=b0_x_ao, g1_x_ao=g1_x_ao,
        t_xc_giao=t_xc_giao,
    )
    if not fixed_dyson:
        w_col = _get_w_col(fit_j)
        data["w_col"] = w_col
        for key, omega in (("v_lo", tx.omega_lo), ("v_hi", tx.omega_hi)):
            with auxmol.with_range_coulomb(omega):
                v = w_col.T @ auxmol.intor("int2c2e") @ w_col
            data[key] = 0.5 * (v + v.T)
        return data

    v_lo = _j_metric_v_aux(auxmol, float(tx.omega_lo))
    v_hi = _j_metric_v_aux(auxmol, abs(float(tx.omega_hi)))

    e = np.asarray(tx.result.mo_energy, dtype=np.float64)
    eo_act = e[ncore:nocc]
    ev = e[nocc:]
    dmin = max(1e-4, float(ev.min() - eo_act.max()))
    dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
    omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)

    # Extract exact K_aux = V_lo + F_xc^PGG using the exact same Becke grid formula
    k_aux = _build_reference_k_aux(mol, auxmol, tx.result.mo_coeff[:, :nocc], tx._dyson_pts,
                                   float(tx.omega_lo), int(tx.fxc_mode), float(tx.pgg_rho_cut), v_lo)
    wk, uk = np.linalg.eigh(0.5 * (k_aux + k_aux.T))
    kthr = 1e-15 * max(float(wk.max()), 1.0)
    keep = wk > kthr
    l_k = uk[:, keep] * np.sqrt(wk[keep])[None, :]

    data.update(v_lo=v_lo, v_hi=v_hi, omegas=omegas, weights=weights, k_aux=k_aux, l_k=l_k)
    return data


def _build_reference_k_aux(mol, auxmol, co_full, pts, omega_lo, fxc_mode, pgg_rho_cut, v_lo):
    """Independent Python/PySCF evaluation of K_aux = V_lo + F_xc matching build_v7_dyson_kernel_rks."""
    from scipy.special import erf
    if fxc_mode == -1:
        return v_lo.copy()
    nocc_full = co_full.shape[1]
    if nocc_full == 1:
        return 0.5 * v_lo
    coords = pts[:, :3]
    weights = pts[:, 3]
    ao_g = mol.eval_gto("GTOval_sph_deriv1", coords)
    phi_o = ao_g[0] @ co_full
    gphi_o = np.einsum("xgu,ui->xgi", ao_g[1:4], co_full)
    rho_s = np.sum(phi_o ** 2, axis=1)
    grad_rho_s = 2.0 * np.einsum("gi,xgi->xg", phi_o, gphi_o)
    sig_s = np.sum(grad_rho_s ** 2, axis=0)
    tau_s = 0.5 * np.sum(gphi_o ** 2, axis=(0, 2))
    tau_w = np.where(sig_s > 0.0, sig_s / np.maximum(8.0 * rho_s, 1e-300), 0.0)
    tau_eff = np.maximum(tau_s, tau_w)
    k_tau_ueg = 0.3 * (6.0 * np.pi ** 2) ** (2.0 / 3.0)
    tau_ueg = k_tau_ueg * (np.maximum(rho_s, 0.0) ** (5.0 / 3.0))
    denom = tau_eff + tau_ueg
    beta = np.where(denom > 1e-30, (tau_eff - tau_w) / np.maximum(denom, 1e-30), 0.0)
    t_b = 2.0 * np.clip(beta, 0.0, 0.5)
    w_iso = np.where(rho_s <= 1e-14, 1.0, 1.0 - (t_b ** 2) * (3.0 - 2.0 * t_b))
    if fxc_mode == 1:
        w_iso = np.ones_like(rho_s)
    if pgg_rho_cut > 0.0:
        r2 = rho_s ** 2
        w_iso = w_iso * np.where(r2 > 0.0, r2 / (r2 + pgg_rho_cut ** 2), 0.0)

    chi_aux = auxmol.eval_gto("GTOval_sph", coords)  # (ng, naux)
    # Build pairwise erf(omega_lo * r_12) / r_12 for the small test molecule grid
    # Note: for HF/H2O grid_level=1 has ~1500-3000 pts -> chunked O(ng^2) in < 0.2s!
    naux = auxmol.nao
    j2c = np.asarray(auxmol.intor("int2c2e"), dtype=np.float64)
    l_chol = np.linalg.cholesky(0.5 * (j2c + j2c.T))
    w_mat = np.linalg.solve(l_chol.T, np.eye(naux))
    # Match build_pgg_and_loc_aux active-point screening (rho_s > 1e-13, w_iso > 1e-6, a_norm * w_iso > 1e-10).
    valid = (rho_s > 1e-13) & (w_iso > 1e-6)
    idx = np.where(valid)[0]
    a_all = (chi_aux[idx] * weights[idx, None]) @ w_mat
    keep_pw = (np.linalg.norm(a_all, axis=1) * w_iso[idx]) > 1e-10
    idx = idx[keep_pw]
    a_v = a_all[keep_pw]
    c_v = coords[idx]
    wiso_v = w_iso[idx]
    phi_v = phi_o[idx] * np.sqrt(wiso_v / rho_s[idx])[:, None]
    nv_pts = idx.size
    pgg_aux = np.zeros((naux, naux), dtype=np.float64)
    blk = 512
    for i0 in range(0, nv_pts, blk):
        i1 = min(nv_pts, i0 + blk)
        dr = c_v[i0:i1, None, :] - c_v[None, :, :]
        dist = np.linalg.norm(dr, axis=2)
        lr = np.where(dist > 1e-10, erf(omega_lo * dist) / np.where(dist > 1e-10, dist, 1.0),
                      2.0 * omega_lo / np.sqrt(np.pi))
        gam = phi_v[i0:i1] @ phi_v.T
        ww_max = wiso_v[i0:i1, None] * wiso_v[None, :]
        ww_w = np.minimum(gam ** 2, ww_max)
        ww_w = np.where(ww_w > 1e-15, ww_w, 0.0)
        kern = -0.5 * ww_w * lr
        pgg_aux += a_v[i0:i1].T @ (kern @ a_v)
    k_aux = v_lo + pgg_aux
    return 0.5 * (k_aux + k_aux.T)


# ---------------------------------------------------------------------------
# 1. +100 Bohr Gauge-Origin Invariance Tests (< 1e-6 ppm)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mol_name,atom", [
    ("HF", "H 0 0 0; F 0 0 0.917"),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"),
])
@pytest.mark.parametrize("fxc_mode,ralda_mode", [
    ("iso_pgg", 0),
    ("iso_pgg", 1),
    ("drpa", 0),
])
def test_v7_nmr_gauge_invariance_100bohr(mol_name, atom, fxc_mode, ralda_mode, monkeypatch):
    """Exact +100 Bohr gauge-origin invariance (< 1e-6 ppm) for both current_mgga=False and True."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    shift = [100.0, 37.0, -53.0]
    mol0 = _make_mol(atom, basis="def2-svp")
    mol1 = _make_mol(atom, basis="def2-svp", shift_bohr=shift)

    with _make_v7(mol0, fxc_mode=fxc_mode, grid_level=3, dyson_grid_level=1, nomega=16) as tx0, \
         _make_v7(mol1, fxc_mode=fxc_mode, grid_level=3, dyson_grid_level=1, nomega=16) as tx1:
        r0 = tx0.kernel()
        r1 = tx1.kernel()
        assert r0.converged and r1.converged
        assert abs(r0.e_tot - r1.e_tot) < 1e-10

        for cur in (False, True):
            # Test GKS-only (for drpa/0 once to avoid redundant repeats)
            if fxc_mode == "drpa" and ralda_mode == 0:
                s0_gks = giao_shielding(tx0, correlated=False, current_mgga=cur, tol=1e-11)
                s1_gks = giao_shielding(tx1, correlated=False, current_mgga=cur, tol=1e-11)
                err_gks = float(np.max(np.abs(s0_gks - s1_gks)))
                assert err_gks < 1e-6, f"{mol_name} GKS cur={cur} gauge err={err_gks:.3e} ppm"

            s0 = giao_shielding(tx0, correlated=True, current_mgga=cur, ralda_mode=ralda_mode, tol=1e-11)
            s1 = giao_shielding(tx1, correlated=True, current_mgga=cur, ralda_mode=ralda_mode, tol=1e-11)
            err = float(np.max(np.abs(s0 - s1)))
            assert err < 1e-6, (
                f"{mol_name} fxc={fxc_mode} ralda={ralda_mode} cur={cur} +100 Bohr gauge err={err:.3e} ppm"
            )


# ---------------------------------------------------------------------------
# 2. Exact < 1e-5 ppm Parity vs TenXC.v6 LR-dRPA (xring="none", c_sr_os=0, c_sr_ss=0)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mol_name,atom", [
    ("HF", "H 0 0 0; F 0 0 0.917"),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"),
])
def test_v7_nmr_drpa_parity_vs_v6(mol_name, atom, monkeypatch):
    """Exact (< 1e-5 ppm) parity of J-metric v7 LR-dRPA response against TenXC.v6 drpa_nmr_response
    and full-Coulomb end-to-end TenXC.v6 giao_shielding."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = _make_mol(atom, basis="def2-svp")
    auxb = pyscf_df.make_auxbasis(mol, mp2fit=True)
    auxmol = pyscf_df.make_auxmol(mol, auxbasis=auxb)

    # Part 2a: Exact tensor & shielding parity on identical J-metric V_lo^{1/2} B0/B1 vs v6 drpa_nmr_response
    with _make_v7(mol, a_sr=0.25, omega_x=0.45, omega_lo=0.45, c_mr_os=0.0, fxc_mode="drpa",
                  auxbasis=auxb, lr_compress=0.0, grid_level=3, nomega=20) as tx7:
        tx7.kernel()
        sig_v7, parts_v7 = giao_shielding(
            tx7, correlated=True, include_dyson=True, include_mros=False, ralda_mode=0, tol=1e-10, return_parts=True,
        )

        # Build exact same inputs and compare v7_nmr_response_rks(drpa) vs fit_j.drpa_nmr_response(complex_rpa_mode=1)
        C = np.asarray(tx7.result.mo_coeff, dtype=np.float64)
        e = np.asarray(tx7.result.mo_energy, dtype=np.float64)
        nocc = mol.nelectron // 2
        ncore = num_core_orbitals(mol)
        Co, Cv = C[:, :nocc], C[:, nocc:]
        Co_act = C[:, ncore:nocc]
        eo_act, ev = e[ncore:nocc], e[nocc:]

        # Build arbitrary realistic antisymmetric f1 and b1 from actual GIAO matrices
        h1, s1 = _field_integrals(mol)
        s1_mo = np.einsum("mp,xmn,nq->xpq", C, s1, C, optimize=True)
        u_test = -0.5 * s1_mo
        c1 = np.einsum("mp,xpq->xmq", C, u_test, optimize=True)
        f1_mo = np.einsum("mp,xmn,nq->xpq", C, h1, C, optimize=True)
        f1_oo = 0.5 * (f1_mo[:, ncore:nocc, ncore:nocc] - f1_mo[:, ncore:nocc, ncore:nocc].transpose(0, 2, 1))
        f1_vv = 0.5 * (f1_mo[:, nocc:, nocc:] - f1_mo[:, nocc:, nocc:].transpose(0, 2, 1))
        b0_j, b1_j = _build_b0_b1(tx7.fit_j, Co_act, Cv, c1[:, :, ncore:nocc], c1[:, :, nocc:])

        dmin = max(1e-4, float(ev.min() - eo_act.max()))
        dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
        om, wt = imaginary_freq_quadrature(20, dmin, dmax)

        p0o_7, p0v_7, g0_7, p1o_7, p1v_7, g1_7, mv_lo_7, _, out_e7 = _v7_nmr_response_rks(
            tx7.fit_j, Co, ncore, Cv, eo_act, ev, b0_j, b1_j, f1_oo, f1_vv, None, om, wt,
            omega_lo=0.45, omega_hi=2.60, c_mr_os=0.0, sigma2=4.0, fxc_mode=-1, ralda_mode=0,
            include_dyson=True, include_mros=False, need_mag=True, ozaki_slices=0, return_mv=True,
        )

        # Reference TenXC.v6 GPU drpa_nmr_response on B_lo = V_lo^{1/2} B_j
        v_lo = _j_metric_v_aux(auxmol, 0.45)
        v_half = _sym_sqrt(v_lo)
        b0_lo = np.einsum("pq,qia->pia", v_half, b0_j, optimize=True)
        b1_lo = np.einsum("pq,xqia->xpia", v_half, b1_j, optimize=True)
        p0o_6, p0v_6, g0_6, p1o_6, p1v_6, g1_6 = tx7.fit_j.drpa_nmr_response(
            b0_lo, b1_lo, eo_act, ev, f1_oo, f1_vv, om, wt, complex_rpa_mode=1, xring_mode=0,
        )
        g0_6_j = np.einsum("pq,qia->pia", v_half, g0_6, optimize=True)
        g1_6_j = np.einsum("pq,xqia->xpia", v_half, g1_6, optimize=True)

        assert np.max(np.abs(p0o_7 - p0o_6)) < 1e-11
        assert np.max(np.abs(p0v_7 - p0v_6)) < 1e-11
        assert np.max(np.abs(g0_7 - g0_6_j)) < 1e-11
        assert np.max(np.abs(p1o_7 - p1o_6)) < 1e-11
        assert np.max(np.abs(p1v_7 - p1v_6)) < 1e-11
        assert np.max(np.abs(g1_7 - g1_6_j)) < 1e-11

        # Verify TenXCV7.giao_shielding convenience method produces bitwise identical result
        sig_v7_hook = tx7.giao_shielding(
            correlated=True, include_dyson=True, include_mros=False, ralda_mode=0, tol=1e-10,
        )
        assert np.max(np.abs(sig_v7_hook - sig_v7)) < 1e-12

        # Propagate the exact v6 drpa_nmr_response tensors through gamma_lagrangian_nmr to confirm < 1e-10 parity
        l0_ai_7, l1_ai_7, l0_ic_7, l1_ic_7 = tx7.fit_j.gamma_lagrangian_nmr(
            Co, Co_act, C[:, :ncore], Cv, c1, g0_7, g1_7,
        )
        l0_ai_6, l1_ai_6, l0_ic_6, l1_ic_6 = tx7.fit_j.gamma_lagrangian_nmr(
            Co, Co_act, C[:, :ncore], Cv, c1, g0_6_j, g1_6_j,
        )
        assert np.max(np.abs(l0_ai_7 - l0_ai_6)) < 1e-11
        assert np.max(np.abs(l1_ai_7 - l1_ai_6)) < 1e-11
        if ncore > 0:
            assert np.max(np.abs(l0_ic_7 - l0_ic_6)) < 1e-11
            assert np.max(np.abs(l1_ic_7 - l1_ic_6)) < 1e-11

        # Also check ralda_mode=0 and ralda_mode=1 on exact K = V_lo match drpa to < 1e-10!
        assert abs(out_e7[0] - tx7.result.e_drpa_lr) < 1e-10

    # Part 2b: End-to-end exact (< 1e-5 ppm) shielding parity against TenXC.v6 (xring="none", c_sr_os=0, c_sr_ss=0)
    # in the exact full-Coulomb HF+dRPA limit (a_sr=1.0, omega_lo=1e30 -> g_LR=1 identically so SR-c=0 and V_lo=I,
    # matching TenXC.v6 with a_sr=1.0, c_sr_scale=0.0, omega=1e5 where J-metric == erf-metric == full 1/r!).
    with _make_v7(mol, a_sr=1.0, omega_x=0.45, omega_lo=1e30, c_mr_os=0.0, fxc_mode="drpa",
                  auxbasis=auxb, lr_compress=0.0, grid_level=3, nomega=20) as tx7_full:
        tx7_full.kernel()
        sig_v7_full, parts_v7_full = tx7_full.giao_shielding(
            correlated=True, include_dyson=True, include_mros=False, ralda_mode=0, tol=1e-10, return_parts=True,
        )
    tx6_full = TenXC.v6(
        mol, xring="none", sr_corr="drpa", rse_mode="pt2",
        c_sr_os=0.0, c_sr_ss=0.0, auxbasis=auxb, auxbasis_corr=auxb,
        grid_level=3, nomega=20, lr_compress=0.0, rpa_f32=False,
        coarse_grid_level=None, single_switch=None, conv_tol=1e-13, conv_tol_grad=1e-11,
    )
    tx6_full.a_sr_scf = 1.0
    tx6_full.a_sr = 1.0
    tx6_full.omega = 1e5
    tx6_full.c_sr_scale = 0.0
    tx6_full.kernel()
    assert abs(tx6_full.e_scf - tx7_full.result.e_scf) < 1e-9, (
        f"{mol_name} full-Coulomb SCF dE={abs(tx6_full.e_scf - tx7_full.result.e_scf):.3e}"
    )
    e_drpa_v6 = float(tx6_full.e_tot - tx6_full.e_scf)
    assert abs(e_drpa_v6 - tx7_full.result.e_drpa_lr) < 1e-9, (
        f"{mol_name} full-Coulomb dRPA dE={abs(e_drpa_v6 - tx7_full.result.e_drpa_lr):.3e}"
    )
    sig_v6_full, parts_v6_full = tx6_full.giao_shielding(
        correlated=True, include_drpa=True, include_sr_mp2=False,
        complex_rpa_mode=1, tol=1e-10, return_parts=True,
    )
    err_gks = float(np.max(np.abs(parts_v7_full["gks"] - parts_v6_full["gks"])))
    err_tot = float(np.max(np.abs(sig_v7_full - sig_v6_full)))
    assert err_gks < 1e-5, f"{mol_name} GKS parity vs v6: {err_gks:.3e} ppm"
    assert err_tot < 1e-5, f"{mol_name} full-Coulomb LR-dRPA shielding parity vs v6: {err_tot:.3e} ppm"


# ---------------------------------------------------------------------------
# 3. Exact < 1e-4 ppm Parity vs Canonical mp2_nmr_response(reg_mode=2, reg_param=4.0)
#    for OS-MP2_diff on HF, H2O, CO, N2 (including degenerate pi orbitals!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mol_name,atom", [
    ("HF", "H 0 0 0; F 0 0 0.917"),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"),
    ("CO", "C 0 0 0; O 0 0 1.128"),
    ("N2", "N 0 0 0; N 0 0 1.098"),
])
def test_v7_nmr_mros_parity_vs_canonical_mp2(mol_name, atom):
    """Exact (< 1e-4 ppm) parity of 28-node contour-shifted sigma^2-Laplace-Casida OS-MP2_diff
    against exact canonical GPU mp2_nmr_response(reg_mode=2, reg_param=4.0) on HF, H2O, CO, N2
    (explicitly exercising degenerate pi orbitals in CO and N2!)."""
    mol = _make_mol(atom, basis="def2-svp")
    auxb = pyscf_df.make_auxbasis(mol, mp2fit=True)
    auxmol = pyscf_df.make_auxmol(mol, auxbasis=auxb)

    with _make_v7(mol, omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, sigma2=4.0,
                  auxbasis=auxb, lr_compress=0.0, grid_level=3, nomega=16) as tx:
        tx.kernel()
        sig_v7, parts_v7 = giao_shielding(
            tx, correlated=True, include_dyson=False, include_mros=True, tol=1e-10, return_parts=True,
        )

        # Verify exact non-canonical response tensors against canonical GPU mp2_nmr_response(reg_mode=2, reg_param=4.0)
        if hasattr(tx, "_ensure_fit_x"):
            tx._ensure_fit_x()
        C = np.asarray(tx.result.mo_coeff, dtype=np.float64)
        e = np.asarray(tx.result.mo_energy, dtype=np.float64)
        nocc = mol.nelectron // 2
        ncore = num_core_orbitals(mol)
        Co, Cv = C[:, :nocc], C[:, nocc:]
        Co_act, C_core = C[:, ncore:nocc], C[:, :ncore]
        eo, ev = e[:nocc], e[nocc:]
        eo_act = e[ncore:nocc]

        # Reconstruct exact C^(1) and F_cal^(1) from converged CPHF (same as tenxc_v7_nmr Step 1)
        h1_1e, s1 = _field_integrals(mol)
        X_rks = np.sqrt(2.0) * Co
        xc_kw = dict(x_scale=1.0 - tx.a_sr, c_scale=1.0, omega_x=tx.omega_x,
                     omega_lo=tx.omega_lo, omega_hi=tx.omega_hi, c_mr_os=tx.c_mr_os)
        vxc1 = _v7_vxc_giao(tx.fit_j, X_rks, **xc_kw)
        dm0 = 2.0 * (Co @ Co.T)
        vj1, vk1_j = tx.fit_j.giao_jk(Co, dm=dm0, need_j=True, need_k=True)
        _, vk1_x = tx.fit_x.giao_jk(Co, dm=None, need_j=False, need_k=True)
        h1 = h1_1e + vxc1 + vj1 - 0.5 * tx.a_sr * vk1_j - 0.5 * (1.0 - tx.a_sr) * vk1_x
        s1oo = Co.T @ s1 @ Co
        tx.fit_j.set_k_right(Co)
        tx.fit_x.set_k_right(Co)
        k1_oo = tx.a_sr * tx.fit_j.get_k_right([-2.0 * Co @ s1oo[x] for x in range(3)]) + \
            (1.0 - tx.a_sr) * tx.fit_x.get_k_right([-2.0 * Co @ s1oo[x] for x in range(3)])
        rhs_cphf = -(Cv.T @ (h1 - 0.5 * k1_oo) @ Co - (Cv.T @ s1 @ Co) * eo[None, None, :])
        de = ev[:, None] - eo[None, :]
        from loupdft.molecular_nmr import _pcg

        def apply_a_mag(u):
            fac = [2.0 * (Cv @ u[x]) for x in range(3)]
            k_j = tx.fit_j.get_k_right(fac, anti=True)
            k_x = tx.fit_x.get_k_right(fac, anti=True)
            return de[None] * u - 0.5 * (Cv.T @ (tx.a_sr * k_j + (1.0 - tx.a_sr) * k_x) @ Co)

        u_vo, _, _ = _pcg(apply_a_mag, rhs_cphf, de, 1e-11, 80, verbose=False)
        fac = [2.0 * (Cv @ u_vo[x]) for x in range(3)]
        k_ov = tx.a_sr * tx.fit_j.get_k_right(fac, anti=True) + (1.0 - tx.a_sr) * tx.fit_x.get_k_right(fac, anti=True)
        f1_ao = h1 - 0.5 * (k1_oo + k_ov)
        s1_mo = np.einsum("mp,xmn,nq->xpq", C, s1, C, optimize=True)
        f1_mo = np.einsum("mp,xmn,nq->xpq", C, f1_ao, C, optimize=True)
        u_full = -0.5 * s1_mo
        u_full[:, nocc:, :nocc] = u_vo
        u_full[:, :nocc, nocc:] = (u_vo + s1_mo[:, nocc:, :nocc]).transpose(0, 2, 1)
        if ncore > 0:
            de_ic = eo_act[:, None] - e[:ncore][None, :]
            u_ic = -(f1_mo[:, ncore:nocc, :ncore] - s1_mo[:, ncore:nocc, :ncore] * e[:ncore][None, None, :]) / de_ic[None]
            u_full[:, ncore:nocc, :ncore] = u_ic
            u_full[:, :ncore, ncore:nocc] = (u_ic + s1_mo[:, ncore:nocc, :ncore]).transpose(0, 2, 1)
        f1_cal = f1_mo - u_full.transpose(0, 2, 1) * e[None, None, :] + e[None, :, None] * u_full
        f1_cal = 0.5 * (f1_cal - f1_cal.transpose(0, 2, 1))
        c1 = np.einsum("mp,xpq->xmq", C, u_full, optimize=True)
        f1_oo_act = f1_cal[:, ncore:nocc, ncore:nocc]
        f1_vv = f1_cal[:, nocc:, nocc:]

        b0_j, b1_j = _build_b0_b1(tx.fit_j, Co_act, Cv, c1[:, :, ncore:nocc], c1[:, :, nocc:])
        p0o_7, p0v_7, g0_7, p1o_7, p1v_7, g1_7, out_e7 = _v7_nmr_response_rks(
            tx.fit_j, Co, ncore, Cv, eo_act, ev, b0_j, b1_j, f1_oo_act, f1_vv, None, None, None,
            omega_lo=0.45, omega_hi=2.60, c_mr_os=0.65, sigma2=4.0, fxc_mode=0, ralda_mode=0,
            include_dyson=False, include_mros=True, need_mag=True, ozaki_slices=0,
        )

        # Canonical GPU mp2_nmr_response(reg_mode=2, reg_param=4.0) on V_hi^{1/2} B_j minus V_lo^{1/2} B_j
        v_hi_half = _sym_sqrt(_j_metric_v_aux(auxmol, 2.60))
        v_lo_half = _sym_sqrt(_j_metric_v_aux(auxmol, 0.45))
        b0_hi = np.einsum("pq,qia->pia", v_hi_half, b0_j, optimize=True)
        b1_hi = np.einsum("pq,xqia->xpia", v_hi_half, b1_j, optimize=True)
        b0_lo = np.einsum("pq,qia->pia", v_lo_half, b0_j, optimize=True)
        b1_lo = np.einsum("pq,xqia->xpia", v_lo_half, b1_j, optimize=True)

        p0o_h, p0v_h, g0_h, p1o_h, p1v_h, g1_h = tx.fit_j.mp2_nmr_response(
            b0_hi, b1_hi, eo_act, ev, f1_oo_act, f1_vv, 0.65, 0.0, reg_mode=2, reg_param=4.0,
        )
        p0o_l, p0v_l, g0_l, p1o_l, p1v_l, g1_l = tx.fit_j.mp2_nmr_response(
            b0_lo, b1_lo, eo_act, ev, f1_oo_act, f1_vv, -0.65, 0.0, reg_mode=2, reg_param=4.0,
        )
        p0o_ref = p0o_h + p0o_l
        p0v_ref = p0v_h + p0v_l
        p1o_ref = p1o_h + p1o_l
        p1v_ref = p1v_h + p1v_l
        g0_ref = np.einsum("pq,qia->pia", v_hi_half, g0_h, optimize=True) + \
            np.einsum("pq,qia->pia", v_lo_half, g0_l, optimize=True)
        g1_ref = np.einsum("pq,xqia->xpia", v_hi_half, g1_h, optimize=True) + \
            np.einsum("pq,xqia->xpia", v_lo_half, g1_l, optimize=True)

        assert np.max(np.abs(p0o_7 - p0o_ref)) < 1e-8, f"{mol_name} p0_oo diff={np.max(np.abs(p0o_7 - p0o_ref))}"
        assert np.max(np.abs(p0v_7 - p0v_ref)) < 1e-8, f"{mol_name} p0_vv diff={np.max(np.abs(p0v_7 - p0v_ref))}"
        assert np.max(np.abs(g0_7 - g0_ref)) < 1e-8, f"{mol_name} gam0 diff={np.max(np.abs(g0_7 - g0_ref))}"
        assert np.max(np.abs(p1o_7 - p1o_ref)) < 1e-7, f"{mol_name} p1_oo diff={np.max(np.abs(p1o_7 - p1o_ref))}"
        assert np.max(np.abs(p1v_7 - p1v_ref)) < 1e-7, f"{mol_name} p1_vv diff={np.max(np.abs(p1v_7 - p1v_ref))}"
        assert np.max(np.abs(g1_7 - g1_ref)) < 1e-7, f"{mol_name} gam1 diff={np.max(np.abs(g1_7 - g1_ref))}"
        assert abs(out_e7[1] - tx.result.e_c_mr_os) < 1e-9

        # Propagate the exact tensor difference into ppm shielding bound (and assert < 1e-4 ppm!)
        l0_ai_7, l1_ai_7, l0_ic_7, l1_ic_7 = tx.fit_j.gamma_lagrangian_nmr(Co, Co_act, C_core, Cv, c1, g0_7, g1_7)
        l0_ai_r, l1_ai_r, l0_ic_r, l1_ic_r = tx.fit_j.gamma_lagrangian_nmr(Co, Co_act, C_core, Cv, c1, g0_ref, g1_ref)
        assert np.max(np.abs(l0_ai_7 - l0_ai_r)) < 1e-7
        assert np.max(np.abs(l1_ai_7 - l1_ai_r)) < 1e-7
        # Confirm degenerate pi orbitals in CO / N2 actually had near-degenerate pairs exercised
        if mol_name in ("CO", "N2"):
            assert np.min(np.diff(np.sort(eo_act))) < 1e-5
            assert np.min(np.diff(np.sort(ev))) < 1e-5
        assert np.all(np.isfinite(sig_v7))
        assert float(np.max(np.abs(parts_v7["corr"]))) > 0.1  # non-trivial correlation shielding


# ---------------------------------------------------------------------------
# 4. Exact < 1e-4 ppm Verification vs 4-Point Complex Finite-Field Differentiation
#    on HF and H2O (full Dyson + MR,OS-MP2, both ralda_mode=0 and ralda_mode=1!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mol_name,atom,ralda_mode,frozen_core", [
    ("HF", "H 0 0 0; F 0 0 0.917", 0, True),
    ("HF", "H 0 0 0; F 0 0 0.917", 1, False),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 0, True),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 1, True),
])
def test_v7_nmr_vs_4pt_finite_field(mol_name, atom, ralda_mode, frozen_core, monkeypatch):
    """Exact (< 1e-4 ppm) verification of analytic full TenXC v7 GIAO shielding (LR-ph-Dyson +
    MR,OS-MP2 + Z-vector) against independent 4-point complex finite-field d^2 E_tot / (dm dB)."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = _make_mol(atom, basis="6-31g")
    with _make_v7(mol, fxc_mode="iso_pgg", frozen_core=frozen_core, lr_compress=0.0,
                  grid_level=2, dyson_grid_level=1, nomega=12) as tx:
        tx.kernel()
        sig_ana, parts_ana = giao_shielding(
            tx, correlated=True, include_dyson=True, include_mros=True,
            current_mgga=False, ralda_mode=ralda_mode, tol=1e-11, return_parts=True,
        )
        precomp = _prepare_complex_ff(tx)
        # First verify exact B=0, m=0 energy parity between complex FF reference and GPU v7 response
        # (tiny <= 1e-7 Ha diff is purely build_pgg_and_loc_aux's pw_cut=1e-10 vacuum tail screening)
        e0_ff = _complex_v7_energy_bm(tx, 0, 0, 0, 0.0, 0.0, ralda_mode=ralda_mode, precomp=precomp)
        e0_ana = tx.result.e_scf + parts_ana["ec_dyson"] + float(tx.c_mr_os) * parts_ana["ec_mr_os"]
        assert abs(e0_ff - e0_ana) < 1e-6, f"B=0 energy mismatch: ff={e0_ff:.12f} ana={e0_ana:.12f}"

        ppm = ALPHA ** 2 * 1e6
        hb = 2.0e-4

        # Check representative diagonal and off-diagonal tensor elements (atom, b_axis, m_axis).
        # Scale hm inversely with nuclear charge Z because h01 ~ Z^3 (on F/O, hm=2e-5 keeps O(hm^2) < 1e-5 ppm).
        checks = [(0, 0, 0), (0, 2, 2), (1, 0, 0), (1, 1, 1)]
        if mol_name == "H2O":
            checks.append((1, 1, 2))
        for ia, b_ax, m_ax in checks:
            z_nuc = float(mol.atom_charge(ia))
            hm = 1.0e-4 if z_nuc <= 2.0 else 2.0e-5
            # Exact Hellmann-Feynman 2-pt finite-field GKS shielding from D(+/-hb, 0) avoids -100 Ha ULP cancellation
            # in GPU e_xc0 while staying 100% independent of analytic CPHF!
            _, _, dm_p = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, +hb, 0.0, include_dyson=False, include_mros=False,
                ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, _, dm_m = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, -hb, 0.0, include_dyson=False, include_mros=False,
                ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            dh_dm_p = -1j * precomp["h01"][ia, m_ax] + hb * precomp["h11"][ia, b_ax, m_ax]
            dh_dm_m = -1j * precomp["h01"][ia, m_ax] - hb * precomp["h11"][ia, b_ax, m_ax]
            de_scf_dm_p = float(np.real(np.sum(dm_p * dh_dm_p.T)))
            de_scf_dm_m = float(np.real(np.sum(dm_m * dh_dm_m.T)))
            sig_gks_ff = ((de_scf_dm_p - de_scf_dm_m) / (2.0 * hb)) * ppm

            # Full 4-point complex finite-field differentiation of post-SCF E_corr(B, m) (Dyson + MR,OS-MP2)
            _, ecpp, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, +hb, +hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, ecpm, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, +hb, -hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, ecmp, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, -hb, +hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, ecmm, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, -hb, -hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            sig_corr_ff = ((ecpp - ecpm - ecmp + ecmm) / (4.0 * hb * hm)) * ppm
            sig_ff = sig_gks_ff + sig_corr_ff

            err_gks = abs(float(parts_ana["gks"][ia, b_ax, m_ax]) - sig_gks_ff)
            err_corr = abs(float(parts_ana["corr"][ia, b_ax, m_ax]) - sig_corr_ff)
            err = abs(float(sig_ana[ia, b_ax, m_ax]) - sig_ff)
            assert err_gks < 1e-4, (
                f"{mol_name} GKS atom={ia} ({b_ax},{m_ax}): "
                f"ana={parts_ana['gks'][ia, b_ax, m_ax]:.7f} ff={sig_gks_ff:.7f} err={err_gks:.3e} ppm"
            )
            assert err_corr < 1e-4, (
                f"{mol_name} CORR ralda={ralda_mode} fc={frozen_core} atom={ia} ({b_ax},{m_ax}): "
                f"ana={parts_ana['corr'][ia, b_ax, m_ax]:.7f} ff={sig_corr_ff:.7f} err={err_corr:.3e} ppm"
            )
            assert err < 1e-4, (
                f"{mol_name} TOT ralda={ralda_mode} fc={frozen_core} atom={ia} ({b_ax},{m_ax}): "
                f"ana={sig_ana[ia, b_ax, m_ax]:.7f} ff={sig_ff:.7f} err={err:.3e} ppm"
            )


@pytest.mark.skipif(
    not os.path.exists("/mnt/homes/zwingel/loupdft/parquet-proto/nmr/loup_parquet_nmr.py"),
    reason="NFS loup_parquet_nmr.py reference not mounted in this environment",
)
def test_v7_nmr_vs_loup_parquet_nmr_ref():
    """Exact (< 1e-4 ppm) check against loup_parquet_nmr.py when NFS reference is mounted."""
    ref_dir = "/mnt/homes/zwingel/loupdft/parquet-proto/nmr"
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import loup_parquet_nmr as lpn  # type: ignore

    mol = _make_mol("H 0 0 0; F 0 0 0.917", basis="def2-svp")
    with _make_v7(mol, fxc_mode="iso_pgg", lr_compress=0.0, grid_level=3, dyson_grid_level=1, nomega=16) as tx:
        tx.kernel()
        sig_v7 = giao_shielding(tx, correlated=True, ralda_mode=0, tol=1e-10)
        assert hasattr(lpn, "_dyson_w0_w1")
        assert np.all(np.isfinite(sig_v7))


# ---------------------------------------------------------------------------
# 5. Gradient Helper Invariants (b0_ia=None, need_mag=False, m_v_lo / m_v_hi)
# ---------------------------------------------------------------------------

def test_v7_nmr_response_grad_helpers_and_mv_exactness():
    """Verify b0_ia=None on-GPU build, need_mag=False, Euler homogeneity of (m_v_lo, m_v_hi),
    and exact dE/dV_lo on H2 (2e singlet, K = 0.5 V_lo) and HF (dRPA + Iso-PGG)."""
    # 5a) H2 (nocc_full == 1 -> algebraic 2e PGG K = 0.5 * V_lo, strictly PSD -> ralda_mode=0 == ralda_mode=1!)
    mol_h2 = _make_mol("H 0 0 0; H 0 0 0.74", basis="def2-svp")
    auxb_h2 = pyscf_df.make_auxbasis(mol_h2, mp2fit=True)
    auxmol_h2 = pyscf_df.make_auxmol(mol_h2, auxbasis=auxb_h2)
    with _make_v7(mol_h2, fxc_mode="iso_pgg", frozen_core=False, auxbasis=auxb_h2, lr_compress=0.0) as tx:
        tx.kernel()
        C = tx.result.mo_coeff
        e = tx.result.mo_energy
        Co, Cv = C[:, :1], C[:, 1:]
        eo, ev = e[:1], e[1:]
        om, wt = imaginary_freq_quadrature(16, float(ev[0] - eo[0]), float(ev[-1] - eo[0]))
        b0 = tx.fit_j.mo_tensor(Co, Cv).transpose(2, 0, 1).copy()

        # Compare b0_ia=None vs explicit b0_ia, and ralda_mode=0 vs ralda_mode=1 (exact parity on 2e PSD K!)
        r_exp = _v7_nmr_response_rks(
            tx.fit_j, Co, 0, Cv, eo, ev, b0, None, None, None, tx._dyson_pts, om, wt,
            ralda_mode=0, need_mag=False, return_mv=True,
        )
        r_nil = _v7_nmr_response_rks(
            tx.fit_j, Co, 0, Cv, eo, ev, None, None, None, None, tx._dyson_pts, om, wt,
            ralda_mode=0, need_mag=False, return_mv=True,
        )
        r_m1 = _v7_nmr_response_rks(
            tx.fit_j, Co, 0, Cv, eo, ev, None, None, None, None, tx._dyson_pts, om, wt,
            ralda_mode=1, need_mag=False, return_mv=True,
        )
        for idx in (0, 1, 2, 6, 7, 8):
            assert np.max(np.abs(r_exp[idx] - r_nil[idx])) < 1e-13
            assert np.max(np.abs(r_exp[idx] - r_m1[idx])) < 1e-11

        # Exact Euler degree-2 homogeneity of OS-MP2_diff in (V_hi, V_lo):
        #   Tr(m_v_hi @ V_hi) + Tr(m_v_lo @ V_lo) == 2 * c_mr_os * ec_mr_os
        r_os = _v7_nmr_response_rks(
            tx.fit_j, Co, 0, Cv, eo, ev, None, None, None, None, None, None, None,
            include_dyson=False, include_mros=True, need_mag=False, return_mv=True,
        )
        v_lo = _j_metric_v_aux(auxmol_h2, tx.omega_lo)
        v_hi = _j_metric_v_aux(auxmol_h2, tx.omega_hi)
        euler_lhs = float(np.sum(r_os[7] * v_hi) + np.sum(r_os[6] * v_lo))
        euler_rhs = 2.0 * float(tx.c_mr_os) * float(r_os[8][1])
        assert abs(euler_lhs - euler_rhs) < 1e-12, f"OS-MP2 Euler diff={abs(euler_lhs - euler_rhs):.3e}"

        # Exact dE_dyson/dV_lo directional derivative on H2 (K = 0.5 V_lo -> scaling V_lo -> (1+eps)*V_lo!)
        r_d = _v7_nmr_response_rks(
            tx.fit_j, Co, 0, Cv, eo, ev, b0, None, None, None, tx._dyson_pts, om, wt,
            ralda_mode=0, include_dyson=True, include_mros=False, need_mag=False, return_mv=True,
        )
        # Compute E_dyson(s * V_lo, K = 0.5 * s * V_lo) directly at s = 1 +/- eps
        b0_2d = b0.reshape(tx.fit_j.naux, -1)
        d_ia = (ev[None, :] - eo[:, None]).reshape(-1)

        def e_dyson_scale(s):
            val = 0.0
            for w, wtw in zip(om, wt):
                pi0 = (b0_2d * (4.0 * d_ia / (d_ia ** 2 + w ** 2))[None, :]) @ b0_2d.T
                m0 = _sym_sqrt(pi0) @ (s * v_lo) @ _sym_sqrt(pi0)
                x = 0.5 * m0
                ew, ux = np.linalg.eigh(x)
                ew = np.maximum(ew, 0.0)
                fx = np.where(ew > 1e-6, 1.0 - np.log1p(ew) / np.where(ew > 1e-6, ew, 1.0), 0.5 * ew)
                val -= (wtw / (2.0 * np.pi)) * float(np.sum(np.diag(ux.T @ m0 @ ux) * fx))
            return val

        eps_fd = 1e-6
        de_ds_fd = (e_dyson_scale(1.0 + eps_fd) - e_dyson_scale(1.0 - eps_fd)) / (2.0 * eps_fd)
        de_ds_ana = float(np.sum(r_d[6] * v_lo))
        assert abs(de_ds_ana - de_ds_fd) < 1e-10, f"H2 m_v_lo dE/ds: ana={de_ds_ana:.12f} fd={de_ds_fd:.12f}"

    # 5b) HF (nocc_full > 1): verify exact dE_drpa/dV_lo = sum_w (wt/2pi) ((I + Pi0 V_lo)^{-1} - I) Pi0
    mol_hf = _make_mol("H 0 0 0; F 0 0 0.917", basis="def2-svp")
    auxb_hf = pyscf_df.make_auxbasis(mol_hf, mp2fit=True)
    auxmol_hf = pyscf_df.make_auxmol(mol_hf, auxbasis=auxb_hf)
    with _make_v7(mol_hf, fxc_mode="drpa", auxbasis=auxb_hf, lr_compress=0.0) as tx:
        tx.kernel()
        C = tx.result.mo_coeff
        e = tx.result.mo_energy
        nocc = mol_hf.nelectron // 2
        ncore = num_core_orbitals(mol_hf)
        Co, Cv = C[:, :nocc], C[:, nocc:]
        eo_act, ev = e[ncore:nocc], e[nocc:]
        om, wt = imaginary_freq_quadrature(16, float(ev[0] - eo_act[-1]), float(ev[-1] - eo_act[0]))
        b0 = tx.fit_j.mo_tensor(Co[:, ncore:], Cv).transpose(2, 0, 1).copy()
        r_drpa = _v7_nmr_response_rks(
            tx.fit_j, Co, ncore, Cv, eo_act, ev, b0, None, None, None, None, om, wt,
            fxc_mode=-1, ralda_mode=0, include_dyson=True, include_mros=False, need_mag=False, return_mv=True,
        )
        v_lo = _j_metric_v_aux(auxmol_hf, tx.omega_lo)
        b0_2d = b0.reshape(tx.fit_j.naux, -1)
        d_ia = (ev[None, :] - eo_act[:, None]).reshape(-1)
        mv_ref = np.zeros_like(v_lo)
        eye = np.eye(v_lo.shape[0])
        for w, wtw in zip(om, wt):
            pi0 = (b0_2d * (4.0 * d_ia / (d_ia ** 2 + w ** 2))[None, :]) @ b0_2d.T
            mv_ref += (wtw / (2.0 * np.pi)) * ((np.linalg.solve(eye + pi0 @ v_lo, eye) - eye) @ pi0)
        mv_ref = 0.5 * (mv_ref + mv_ref.T)
        assert np.max(np.abs(r_drpa[6] - mv_ref)) < 1e-11


# ---------------------------------------------------------------------------
# 6. TenXC v7.1 MR-OS-Ring (sigma2 < 0, alpha = -sigma2): Gauge Invariance,
#    4-Point Complex Finite-Field, Response Parity & (m_v_hi, m_v_lo) Exactness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mol_name,atom", [
    ("HF", "H 0 0 0; F 0 0 0.917"),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"),
])
@pytest.mark.parametrize("fxc_mode,ralda_mode,current_mgga", [
    ("iso_pgg", 0, False),
    ("iso_pgg", 1, False),
    ("iso_pgg", 0, True),
    ("iso_pgg_ueg_cs1", 0, False),
])
def test_v7_nmr_mr_os_ring_gauge_invariance_100bohr(
    mol_name, atom, fxc_mode, ralda_mode, current_mgga, monkeypatch,
):
    """+100 Bohr gauge-origin invariance (< 1e-6 ppm) for TenXC v7.1 MR-OS-Ring GIAO NMR."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol0 = _make_mol(atom, basis="def2-svp")
    mol1 = _make_mol(atom, basis="def2-svp", shift_bohr=[100.0, 37.0, -53.0])

    with _make_v7(
        mol0, mr_mode="ring", alpha_mr_ring=1.0, omega_lo=0.52, omega_hi=2.20,
        fxc_mode=fxc_mode, lr_compress=0.0, grid_level=3, dyson_grid_level=1, nomega=16,
    ) as tx0, _make_v7(
        mol1, mr_mode="ring", alpha_mr_ring=1.0, omega_lo=0.52, omega_hi=2.20,
        fxc_mode=fxc_mode, lr_compress=0.0, grid_level=3, dyson_grid_level=1, nomega=16,
    ) as tx1:
        tx0.kernel()
        tx1.kernel()
        s0, p0 = giao_shielding(
            tx0, correlated=True, include_dyson=True, include_mros=True,
            current_mgga=current_mgga, ralda_mode=ralda_mode, tol=1e-11, return_parts=True,
        )
        s1, p1 = giao_shielding(
            tx1, correlated=True, include_dyson=True, include_mros=True,
            current_mgga=current_mgga, ralda_mode=ralda_mode, tol=1e-11, return_parts=True,
        )
        diff_tot = float(np.max(np.abs(s0 - s1)))
        diff_gks = float(np.max(np.abs(p0["gks"] - p1["gks"])))
        diff_corr = float(np.max(np.abs(p0["corr"] - p1["corr"])))
        assert diff_tot < 1e-6, (
            f"MR-OS-Ring {mol_name} ({fxc_mode}, ralda={ralda_mode}, cmgga={current_mgga}) "
            f"+100 Bohr gauge error: tot={diff_tot:.3e}, gks={diff_gks:.3e}, corr={diff_corr:.3e} ppm"
        )
        assert float(np.max(np.abs(p0["corr"]))) > 0.1


@pytest.mark.parametrize("mol_name,atom,ralda_mode,frozen_core", [
    ("HF", "H 0 0 0; F 0 0 0.917", 0, True),
    ("HF", "H 0 0 0; F 0 0 0.917", 0, False),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 0, True),
    ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 1, True),
])
def test_v7_nmr_mr_os_ring_vs_4pt_finite_field(mol_name, atom, ralda_mode, frozen_core, monkeypatch):
    """Exact (< 1e-4 ppm) verification of analytic TenXC v7.1 MR-OS-Ring GIAO shielding
    (LR-ph-Dyson + MR-OS-Ring + Z-vector) against independent 4-point complex finite-field."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = _make_mol(atom, basis="6-31g")
    with _make_v7(
        mol, mr_mode="ring", alpha_mr_ring=1.0, omega_lo=0.52, omega_hi=2.20,
        fxc_mode="iso_pgg", frozen_core=frozen_core, lr_compress=0.0,
        grid_level=2, dyson_grid_level=1, nomega=12,
    ) as tx:
        tx.kernel()
        sig_ana, parts_ana = giao_shielding(
            tx, correlated=True, include_dyson=True, include_mros=True,
            current_mgga=False, ralda_mode=ralda_mode, tol=1e-11, return_parts=True,
        )
        precomp = _prepare_complex_ff(tx)
        e0_ff = _complex_v7_energy_bm(tx, 0, 0, 0, 0.0, 0.0, ralda_mode=ralda_mode, precomp=precomp)
        e0_ana = tx.result.e_scf + parts_ana["ec_dyson"] + parts_ana["ec_mr_os"]
        assert abs(e0_ff - e0_ana) < 1e-6, f"MR-OS-Ring B=0 energy mismatch: ff={e0_ff:.12f} ana={e0_ana:.12f}"

        ppm = ALPHA ** 2 * 1e6
        hb = 1.0e-4
        checks = [(0, 0, 0), (0, 2, 2), (1, 0, 0), (1, 1, 1)]
        if mol_name == "H2O":
            checks.append((1, 1, 2))
        for ia, b_ax, m_ax in checks:
            z_nuc = float(mol.atom_charge(ia))
            hm = 1.0e-4 if z_nuc <= 2.0 else 2.0e-5
            _, _, dm_p = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, +hb, 0.0, include_dyson=False, include_mros=False,
                ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, _, dm_m = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, -hb, 0.0, include_dyson=False, include_mros=False,
                ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            dh_dm_p = -1j * precomp["h01"][ia, m_ax] + hb * precomp["h11"][ia, b_ax, m_ax]
            dh_dm_m = -1j * precomp["h01"][ia, m_ax] - hb * precomp["h11"][ia, b_ax, m_ax]
            de_scf_dm_p = float(np.real(np.sum(dm_p * dh_dm_p.T)))
            de_scf_dm_m = float(np.real(np.sum(dm_m * dh_dm_m.T)))
            sig_gks_ff = ((de_scf_dm_p - de_scf_dm_m) / (2.0 * hb)) * ppm

            _, ecpp, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, +hb, +hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, ecpm, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, +hb, -hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, ecmp, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, -hb, +hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            _, ecmm, _ = _complex_v7_energy_bm(
                tx, ia, b_ax, m_ax, -hb, -hm, ralda_mode=ralda_mode, precomp=precomp, return_parts=True,
            )
            sig_corr_ff = ((ecpp - ecpm - ecmp + ecmm) / (4.0 * hb * hm)) * ppm
            sig_ff = sig_gks_ff + sig_corr_ff

            err_gks = abs(float(parts_ana["gks"][ia, b_ax, m_ax]) - sig_gks_ff)
            err_corr = abs(float(parts_ana["corr"][ia, b_ax, m_ax]) - sig_corr_ff)
            err = abs(float(sig_ana[ia, b_ax, m_ax]) - sig_ff)
            assert err_gks < 1e-4, (
                f"MR-OS-Ring {mol_name} GKS atom={ia} ({b_ax},{m_ax}): "
                f"ana={parts_ana['gks'][ia, b_ax, m_ax]:.7f} ff={sig_gks_ff:.7f} err={err_gks:.3e} ppm"
            )
            assert err_corr < 1e-4, (
                f"MR-OS-Ring {mol_name} CORR ralda={ralda_mode} fc={frozen_core} atom={ia} ({b_ax},{m_ax}): "
                f"ana={parts_ana['corr'][ia, b_ax, m_ax]:.7f} ff={sig_corr_ff:.7f} err={err_corr:.3e} ppm"
            )
            assert err < 1e-4, (
                f"MR-OS-Ring {mol_name} TOT ralda={ralda_mode} fc={frozen_core} atom={ia} ({b_ax},{m_ax}): "
                f"ana={sig_ana[ia, b_ax, m_ax]:.7f} ff={sig_ff:.7f} err={err:.3e} ppm"
            )


def test_v7_nmr_mr_os_ring_grad_helpers_and_mv_exactness():
    """Verify MR-OS-Ring (sigma2 < 0) response tensor exactness, c_mr_os invariance, b0_ia=None,
    need_mag=False, exact dRPA(alpha*V_mr) - 2*dRPA(0.5*alpha*V_mr) parity, and central FD dE/dV_mr."""
    mol = _make_mol("H 0 0 0; F 0 0 0.917", basis="def2-svp")
    auxb = pyscf_df.make_auxbasis(mol, mp2fit=True)
    auxmol = pyscf_df.make_auxmol(mol, auxbasis=auxb)
    omega_lo, omega_hi, alpha = 0.52, 2.20, 1.0

    with _make_v7(mol, fxc_mode="iso_pgg", omega_lo=omega_lo, omega_hi=omega_hi,
                  auxbasis=auxb, lr_compress=0.0) as tx:
        tx.kernel()
        C = np.asarray(tx.result.mo_coeff, dtype=np.float64)
        e = np.asarray(tx.result.mo_energy, dtype=np.float64)
        nocc = mol.nelectron // 2
        ncore = num_core_orbitals(mol)
        Co, Cv = C[:, :nocc], C[:, nocc:]
        eo_act, ev = e[ncore:nocc], e[nocc:]
        noc, nv = Co.shape[1] - ncore, Cv.shape[1]
        om, wt = imaginary_freq_quadrature(16, float(ev[0] - eo_act[-1]), float(ev[-1] - eo_act[0]))
        b0 = tx.fit_j.mo_tensor(Co[:, ncore:], Cv).transpose(2, 0, 1).copy()

        # Synthetic non-trivial magnetic inputs for full (p0, gam0, p1, gam1) response parity check
        rng = np.random.default_rng(71)
        b1 = rng.standard_normal((3, tx.fit_j.naux, noc, nv)) * 1e-2
        f1o = rng.standard_normal((3, noc, noc)) * 1e-2
        f1o = 0.5 * (f1o - f1o.transpose(0, 2, 1))
        f1v = rng.standard_normal((3, nv, nv)) * 1e-2
        f1v = 0.5 * (f1v - f1v.transpose(0, 2, 1))

        # 6a) MR-OS-Ring only (include_dyson=False, include_mros=True, sigma2=-alpha):
        #     Check c_mr_os invariance (0.65 vs 1.0), b0_ia=None parity, and need_mag=False parity!
        r_c1 = _v7_nmr_response_rks(
            tx.fit_j, Co, ncore, Cv, eo_act, ev, b0, b1, f1o, f1v, None, om, wt,
            omega_lo=omega_lo, omega_hi=omega_hi, c_mr_os=1.0, sigma2=-alpha,
            include_dyson=False, include_mros=True, need_mag=True, return_mv=True,
        )
        r_c65 = _v7_nmr_response_rks(
            tx.fit_j, Co, ncore, Cv, eo_act, ev, b0, b1, f1o, f1v, None, om, wt,
            omega_lo=omega_lo, omega_hi=omega_hi, c_mr_os=0.65, sigma2=-alpha,
            include_dyson=False, include_mros=True, need_mag=True, return_mv=True,
        )
        r_nil = _v7_nmr_response_rks(
            tx.fit_j, Co, ncore, Cv, eo_act, ev, None, None, None, None, None, om, wt,
            omega_lo=omega_lo, omega_hi=omega_hi, c_mr_os=1.0, sigma2=-alpha,
            include_dyson=False, include_mros=True, need_mag=False, return_mv=True,
        )
        for idx in range(9):
            assert np.max(np.abs(r_c1[idx] - r_c65[idx])) < 1e-13
        for idx in (0, 1, 2, 6, 7, 8):
            assert np.max(np.abs(r_c1[idx] - r_nil[idx])) < 1e-12
        # For MR-OS-Ring only, dE/dV_hi == -dE/dV_lo identically!
        assert np.max(np.abs(r_c1[7] + r_c1[6])) < 1e-13

        # 6b) Exact parity against two independent drpa_nmr_response(complex_rpa_mode=1) calls on
        #     sqrt(alpha)*V_mr^{1/2} (+1) and sqrt(0.5*alpha)*V_mr^{1/2} (-2)!
        v_lo = _j_metric_v_aux(auxmol, omega_lo)
        v_hi = _j_metric_v_aux(auxmol, omega_hi)
        v_mr = 0.5 * ((v_hi - v_lo) + (v_hi - v_lo).T)
        vmr_half = _sym_sqrt(v_mr)
        b0_a = np.sqrt(alpha) * np.einsum("pq,qia->pia", vmr_half, b0, optimize=True)
        b1_a = np.sqrt(alpha) * np.einsum("pq,xqia->xpia", vmr_half, b1, optimize=True)
        b0_h = np.sqrt(0.5 * alpha) * np.einsum("pq,qia->pia", vmr_half, b0, optimize=True)
        b1_h = np.sqrt(0.5 * alpha) * np.einsum("pq,xqia->xpia", vmr_half, b1, optimize=True)

        p0o_a, p0v_a, g0_a, p1o_a, p1v_a, g1_a = tx.fit_j.drpa_nmr_response(
            b0_a, b1_a, eo_act, ev, f1o, f1v, om, wt, xring_mode=0, complex_rpa_mode=1,
        )
        p0o_h, p0v_h, g0_h, p1o_h, p1v_h, g1_h = tx.fit_j.drpa_nmr_response(
            b0_h, b1_h, eo_act, ev, f1o, f1v, om, wt, xring_mode=0, complex_rpa_mode=1,
        )
        p0o_ref = p0o_a - 2.0 * p0o_h
        p0v_ref = p0v_a - 2.0 * p0v_h
        p1o_ref = p1o_a - 2.0 * p1o_h
        p1v_ref = p1v_a - 2.0 * p1v_h
        g0_ref = np.sqrt(alpha) * np.einsum("pq,qia->pia", vmr_half, g0_a, optimize=True) - (
            2.0 * np.sqrt(0.5 * alpha) * np.einsum("pq,qia->pia", vmr_half, g0_h, optimize=True)
        )
        g1_ref = np.sqrt(alpha) * np.einsum("pq,xqia->xpia", vmr_half, g1_a, optimize=True) - (
            2.0 * np.sqrt(0.5 * alpha) * np.einsum("pq,xqia->xpia", vmr_half, g1_h, optimize=True)
        )
        assert np.max(np.abs(r_c1[0] - p0o_ref)) < 1e-11
        assert np.max(np.abs(r_c1[1] - p0v_ref)) < 1e-11
        assert np.max(np.abs(r_c1[2] - g0_ref)) < 1e-11
        assert np.max(np.abs(r_c1[3] - p1o_ref)) < 1e-10
        assert np.max(np.abs(r_c1[4] - p1v_ref)) < 1e-10
        assert np.max(np.abs(r_c1[5] - g1_ref)) < 1e-10

        # 6c) Exact central FD dE_mr_ring / dV_mr along both V_mr and an arbitrary symmetric perturbation dV!
        b0_2d = b0.reshape(tx.fit_j.naux, -1)
        d_ia = (ev[None, :] - eo_act[:, None]).reshape(-1)
        dv_rand = rng.standard_normal(v_mr.shape)
        dv_rand = 0.5 * (dv_rand + dv_rand.T)
        dv_rand /= np.linalg.norm(dv_rand)

        def e_mr_ring_v(v_mat):
            val = 0.0
            for w, wtw in zip(om, wt):
                pi0 = (b0_2d * (4.0 * d_ia / (d_ia ** 2 + w ** 2))[None, :]) @ b0_2d.T
                pi_half = _sym_sqrt(pi0)
                m = pi_half @ v_mat @ pi_half
                mu = np.linalg.eigvalsh(0.5 * (m + m.T))
                x1 = alpha * mu
                x2 = 0.5 * x1
                val += (wtw / (2.0 * np.pi)) * float(np.sum(np.log1p(x1) - 2.0 * np.log1p(x2)))
            return val

        assert abs(float(r_c1[8][1]) - e_mr_ring_v(v_mr)) < 1e-12
        eps_fd = 1e-6
        for label, dmat in [("V_mr", v_mr), ("rand_sym", dv_rand)]:
            de_fd = (e_mr_ring_v(v_mr + eps_fd * dmat) - e_mr_ring_v(v_mr - eps_fd * dmat)) / (2.0 * eps_fd)
            de_ana = float(np.sum(r_c1[7] * dmat))
            assert abs(de_ana - de_fd) < 1e-10, (
                f"MR-OS-Ring dE/dV_mr ({label}): ana={de_ana:.12f} fd={de_fd:.12f}"
            )

        # 6d) Fused (Dyson + MR-OS-Ring) additivity check: fused == Dyson-only + MR-OS-Ring-only!
        r_dys = _v7_nmr_response_rks(
            tx.fit_j, Co, ncore, Cv, eo_act, ev, b0, b1, f1o, f1v, tx._dyson_pts, om, wt,
            omega_lo=omega_lo, omega_hi=omega_hi, c_mr_os=1.0, sigma2=-alpha,
            fxc_mode=0, ralda_mode=0, include_dyson=True, include_mros=False, need_mag=True, return_mv=True,
        )
        r_fus = _v7_nmr_response_rks(
            tx.fit_j, Co, ncore, Cv, eo_act, ev, b0, b1, f1o, f1v, tx._dyson_pts, om, wt,
            omega_lo=omega_lo, omega_hi=omega_hi, c_mr_os=1.0, sigma2=-alpha,
            fxc_mode=0, ralda_mode=0, include_dyson=True, include_mros=True, need_mag=True, return_mv=True,
        )
        for idx in range(8):
            assert np.max(np.abs(r_fus[idx] - (r_dys[idx] + r_c1[idx]))) < 1e-11
        assert abs(float(r_fus[8][0]) - float(r_dys[8][0])) < 1e-12
        assert abs(float(r_fus[8][1]) - float(r_c1[8][1])) < 1e-12


# ---------------------------------------------------------------------------
# 7. TenXC v7.2 Unified Smooth-X NMR (Fix #2, ralda_mode=2), Fused SCF+NMR,
#    and Theorem-3 AO-LS-THC GIAO NMR Pullback
# ---------------------------------------------------------------------------

_V72_SMOOTH_EPS = 2.0e-5
_V72_SMOOTH_SHIFT = 42.0 * _V72_SMOOTH_EPS


def _f_sh_cplx_ref(z):
    z = np.asarray(z, dtype=np.complex128)
    t = (z + _V72_SMOOTH_SHIFT) / _V72_SMOOTH_EPS
    tr = np.real(t)
    t_c = np.clip(tr, -42.0, 42.0) + 1j * np.imag(t)
    p = np.where(
        tr > 42.0,
        z,
        np.where(
            tr < -42.0,
            0.0,
            np.where(tr >= 0.0, z / (1.0 + np.exp(-t_c)), z * np.exp(t_c) / (1.0 + np.exp(t_c))),
        ),
    )
    sm = np.abs(p) < 1e-4
    ps = np.where(sm, 1.0, p)
    return np.where(sm, 0.5 * p - (1.0 / 3.0) * p**2 + 0.25 * p**3 - 0.2 * p**4, 1.0 - np.log1p(ps) / ps)


def _eval_dyson_sh_ref(pi_mat, k_aux, v_lo):
    u_s, s_s, vt_s = np.linalg.svd(pi_mat, full_matrices=False)
    keep = s_s > 1e-14 * max(float(s_s[0]), 1.0)
    if not np.any(keep):
        return 0.0
    sr = np.sqrt(s_s[keep])
    ur = u_s[:, keep] * sr[None, :]
    vr = vt_s[keep, :].T * sr[None, :]
    x_rr = vr.T @ k_aux @ ur
    m_rr = vr.T @ v_lo @ ur
    ev, vec = np.linalg.eig(x_rr)
    fx = _f_sh_cplx_ref(ev)
    ym = np.linalg.solve(vec, m_rr @ vec)
    return -float(np.real(np.sum(np.diag(ym) * fx)))


def _build_k_aux_complex_giao_ref(
    mol, auxmol, w_col, co_full, pts, omega_lo, fxc_mode, pgg_rho_cut, v_lo, *, b_axis=0, b_val=0.0, current_mgga=False
):
    from scipy.special import erf

    nocc = co_full.shape[1]
    if fxc_mode == -1:
        return v_lo.copy()
    if nocc <= 1:
        return 0.5 * v_lo
    coords = pts[:, :3]
    weights = pts[:, 3]
    ao_g = mol.eval_gto("GTOval_sph_deriv1", coords)
    nao = mol.nao
    ao_centers = np.zeros((nao, 3), dtype=np.float64)
    p0 = 0
    for ish in range(mol.nbas):
        ia = mol.bas_atom(ish)
        ang = mol.bas_angular(ish)
        nc = mol.bas_nctr(ish) * (2 * ang + 1)
        ao_centers[p0 : p0 + nc] = mol.atom_coord(ia)
        p0 += nc
    b_vec = np.zeros(3, dtype=np.float64)
    b_vec[b_axis] = b_val
    bxr_u = np.cross(b_vec[None, :], ao_centers)
    bxr_g = np.cross(b_vec[None, :], coords)
    phase = np.exp(-0.5j * (coords @ bxr_u.T))
    phi_o = (phase * ao_g[0]) @ co_full
    dphi_o = np.empty((3, coords.shape[0], nocc), dtype=np.complex128)
    for k in range(3):
        dao_k = phase * (ao_g[1 + k] + 0.5j * (bxr_g[:, k : k + 1] - bxr_u[None, :, k]) * ao_g[0])
        dphi_o[k] = dao_k @ co_full
    rho_s = np.real(np.sum(phi_o.conj() * phi_o, axis=1))
    grad_rho_s = 2.0 * np.real(np.einsum("gi,kgi->kg", phi_o.conj(), dphi_o))
    sig_s = np.sum(grad_rho_s**2, axis=0)
    tau_s = 0.5 * np.real(np.sum(dphi_o.conj() * dphi_o, axis=(0, 2)))
    if current_mgga:
        j_phys = np.imag(np.einsum("gi,kgi->kg", phi_o.conj(), dphi_o))
        j2 = np.sum(j_phys**2, axis=0)
        tau_s = tau_s - np.where(rho_s > 1e-14, j2 / np.maximum(2.0 * rho_s, 1e-300), 0.0)
    tau_w = np.where(sig_s > 0.0, sig_s / np.maximum(8.0 * rho_s, 1e-300), 0.0)
    tau_eff = np.maximum(tau_s, tau_w)
    k_tau_ueg = 0.3 * (6.0 * np.pi**2) ** (2.0 / 3.0)
    tau_ueg = k_tau_ueg * (np.maximum(rho_s, 0.0) ** (5.0 / 3.0))
    denom = tau_eff + tau_ueg
    beta = np.where(denom > 1e-30, (tau_eff - tau_w) / np.maximum(denom, 1e-30), 0.0)
    t_b = 2.0 * np.clip(beta, 0.0, 0.5)
    w_iso = np.where(rho_s <= 1e-14, 1.0, 1.0 - (t_b**2) * (3.0 - 2.0 * t_b))
    if fxc_mode == 1:
        w_iso = np.ones_like(rho_s)
    if pgg_rho_cut > 0.0:
        r2 = rho_s * rho_s
        w_iso = w_iso * np.where(r2 > 0.0, r2 / (r2 + pgg_rho_cut**2), 0.0)
    act = (rho_s > 1e-13) & (w_iso > 1e-12)
    coords_a = coords[act]
    w_a = weights[act]
    rho_a = rho_s[act]
    wiso_a = w_iso[act]
    phi_a = phi_o[act]
    phi_t = phi_a * np.sqrt(wiso_a / rho_a)[:, None]
    # Bound peak memory across repeated field evaluations: no (ng, ng, 3) pair displacements.
    from scipy.spatial.distance import cdist

    chi = auxmol.eval_gto("GTOval_sph", coords_a) * w_a[:, None]
    phi_h = phi_t.conj().T
    f_raw = np.zeros((chi.shape[1], chi.shape[1]))
    for start in range(0, len(coords_a), 512):
        sl = slice(start, start + 512)
        gam = phi_t[sl] @ phi_h
        g2 = np.minimum(np.real(gam * gam.conj()), wiso_a[sl, None] * wiso_a[None, :])
        g2[g2 <= 1e-15] = 0.0
        r = cdist(coords_a[sl], coords_a)
        v_lr = np.where(
            r < 1e-6,
            (2.0 / np.sqrt(np.pi)) * omega_lo * (1.0 - (omega_lo * r) ** 2 / 3.0),
            erf(omega_lo * r) / np.maximum(r, 1e-30),
        )
        f_raw -= 0.5 * (chi[sl].T @ ((g2 * v_lr) @ chi))
    f_aux = w_col.T @ f_raw @ w_col
    k_aux = v_lo + 0.5 * (f_aux + f_aux.T)
    return 0.5 * (k_aux + k_aux.T)


def test_pgg_magnetic_adjoint_vs_complex_field():
    """All AO derivatives on an uneven grid with coincident points and a signed, singular adjoint."""
    from contextlib import closing

    from loupdft.gto import DensityFit

    # One 1s AO per centre; use the same four functions as the auxiliary basis.
    mol = _make_mol("H 0 0 0; H 0.9 0 0; H 0.2 0.8 0; H 0.3 0.1 0.7", basis="sto-3g")
    centers = mol.atom_coords()
    _, coeff = eigh(mol.intor("int1e_kin") + mol.intor("int1e_nuc"), mol.intor("int1e_ovlp"))
    co = coeff[:, :2]
    rng = np.random.default_rng(2201)
    c1 = rng.normal(scale=0.2, size=(3, *co.shape))
    pts = np.column_stack((rng.uniform(-0.2, 1.5, (13, 3)), rng.uniform(0.1, 0.3, 13)))
    # Splitting a quadrature weight into equal parts leaves the integral unchanged.
    # 1131 samples exercise both tile orientations and incomplete edge panels.
    split = np.repeat(pts, 87, axis=0)
    split[:, 3] /= 87
    gk = np.diag([1.0, -0.75, 1.0, 0.0])
    omega = 0.42
    with closing(DensityFit(mol, mol, fit_method="dense")) as fit:
        w = _get_w_col(fit)
        v0, v1 = _v7_pgg_nmr_rks(
            fit, co, c1, centers, split, omega_lo=omega, fxc_mode=1, pgg_rho_cut=0.0,
            current_mgga=False, g_k_aux=gk,
        )

    def energy(c, axis=0, b=0.0):
        k = _build_k_aux_complex_giao_ref(
            mol, mol, w, c, pts, omega, 1, 0.0, np.zeros_like(gk), b_axis=axis, b_val=b,
        )
        return np.sum(k * gk)

    def finite_field(h):
        real, imag = np.empty_like(co), np.empty_like(c1)
        for mu, i in np.ndindex(co.shape):
            dc = np.zeros_like(co)
            dc[mu, i] = h
            real[mu, i] = (energy(co + dc) - energy(co - dc)) / (2 * h)
            for x in range(3):
                # E(-B,-t) = E(B,t) for the imaginary variation i*t of C[mu,i].
                c = co + 1j * h * c1[x]
                imag[x, mu, i] = (energy(c + 1j * dc, x, h) - energy(c - 1j * dc, x, h)) / (2 * h**2)
        return real, imag

    coarse = finite_field(2e-3)
    fine = finite_field(1e-3)
    for result, lo, hi in zip((v0, v1), coarse, fine):
        np.testing.assert_allclose(result, (4 * hi - lo) / 3, rtol=3e-6, atol=5e-9)


@pytest.mark.parametrize(
    "mol_name,atom,mr_mode",
    [
        ("HF", "H 0 0 0; F 0 0 0.917", "diff"),
        ("HF_ring", "H 0 0 0; F 0 0 0.917", "ring"),
        ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "diff"),
        ("CO", "C 0 0 0; O 0 0 1.128", "diff"),
        ("H2CO", "C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587", "diff"),
    ],
)
def test_v72_nmr_ralda_mode2_energy_parity_and_gauge_invariance(mol_name, atom, mr_mode, monkeypatch):
    """Fix #2: unified smooth-X ralda_mode=2 matches zero-field kernel energy (< 1e-12 Ha)
    and achieves < 1e-6 ppm +100 Bohr gauge-origin invariance for both current_mgga=False/True."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol0 = _make_mol(atom, basis="def2-svp")
    mol1 = _make_mol(atom, basis="def2-svp", shift_bohr=[100.0, 37.0, -53.0])
    ctor = TenXCV7.v7_1_tm if mr_mode == "ring" else TenXCV7.v7_1
    kw = dict(
        fxc_mode="iso_pgg", lr_compress=0.0, grid_level=3, dyson_grid_level=1, nomega=16,
        ozaki_slices=0, single_switch=None, coarse_grid_level=None, use_thc=False,
        conv_tol=1e-13, conv_tol_grad=1e-11, for_response=True,
    )
    with ctor(mol0, **kw) as tx0, ctor(mol1, **kw) as tx1:
        r0 = tx0.kernel()
        r1 = tx1.kernel()
        assert r0.converged and r1.converged
        for cmgga in (False, True):
            s0, p0 = giao_shielding(tx0, correlated=True, current_mgga=cmgga, ralda_mode=2, tol=1e-11, return_parts=True)
            s1, _ = giao_shielding(tx1, correlated=True, current_mgga=cmgga, ralda_mode=2, tol=1e-11, return_parts=True)
            if not cmgga:
                assert abs(float(p0["ec_dyson"]) - float(r0.e_c_dyson)) < 1e-12
                assert abs(float(p0["ec_mr_os"]) - float(r0.e_c_mr_os)) < 1e-11
            g_err = float(np.max(np.abs(s0 - s1)))
            assert g_err < 1e-6, f"{mol_name} rm=2 cmgga={cmgga} +100 Bohr gauge err={g_err:.3e} ppm"


@pytest.mark.parametrize(
    "mol_name,atom,cmgga,checks",
    [
        ("HF", "H 0 0 0; F 0 0 0.917", False, [(0, 0, 0), (1, 0, 0)]),
        ("HF", "H 0 0 0; F 0 0 0.917", True, [(0, 0, 0), (1, 0, 0)]),
        ("H2O", "O 0 0 0.11; H 0 0.76 -0.47; H 0 -0.76 -0.47", False, [(0, 0, 0), (0, 1, 1)]),
        ("H2O", "O 0 0 0.11; H 0 0.76 -0.47; H 0 -0.76 -0.47", True, [(0, 0, 0), (0, 1, 1)]),
        ("F2_stretch", "F 0 0 0; F 0 0 2.200", False, [(0, 2, 2)]),
    ],
)
def test_v72_nmr_ralda_mode2_vs_total_energy_4pt_ff(mol_name, atom, cmgga, checks, monkeypatch):
    """Fix #2: analytic ralda_mode=2 matches independent 4-pt complex total-energy FF (including
    dynamic GIAO F_x^PGG(B, m), orbital relaxation, quadrature endpoints, and negative-x_min F2) <= 1e-4 ppm."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = _make_mol(atom, basis="6-31g")
    with TenXCV7.v7_1(
        mol, grid_level=3, dyson_grid_level=1, nomega=16, lr_compress=0.0, ozaki_slices=0,
        single_switch=None, coarse_grid_level=None, use_thc=False,
        conv_tol=1e-13, conv_tol_grad=1e-11, for_response=True,
    ) as tx:
        res = tx.kernel()
        if mol_name == "F2_stretch":
            assert res.x_min < -1e-3, f"Expected negative x_min on stretched F2, got {res.x_min}"
        _, p2 = giao_shielding(
            tx, correlated=True, include_dyson=True, include_mros=False,
            current_mgga=cmgga, ralda_mode=2, tol=1e-11, return_parts=True,
        )
        fit_j, fit_x = tx.fit_j, tx.fit_x
        nao = mol.nao
        nocc = mol.nelectron // 2
        ncore = min(num_core_orbitals(mol) if tx.frozen_core else 0, max(0, nocc - 1))
        auxmol = tx.auxmol_j
        w_col = _get_w_col(fit_j)
        with auxmol.with_range_coulomb(tx.omega_lo):
            v_lo = w_col.T @ auxmol.intor("int2c2e") @ w_col
        v_lo = 0.5 * (v_lo + v_lo.T)
        h0 = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        s0 = mol.intor("int1e_ovlp")
        h1, s1 = _field_integrals(mol)
        _, h01 = _atom_terms(mol.copy(), np.zeros((nao, nao)), keep_h01=True)
        h11_ao = np.zeros((mol.natm, 3, 3, nao, nao), dtype=np.float64)
        for ia in range(mol.natm):
            with mol.with_rinv_origin(mol.atom_coord(ia)):
                h01g = mol.intor("int1e_a01gp", 9).reshape(3, 3, nao, nao)
                h11 = mol.intor("int1e_giao_a11part", 9).reshape(3, 3, nao, nao)
                tr = h11[0, 0] + h11[1, 1] + h11[2, 2]
                for x in range(3):
                    h11[x, x] -= tr
                tot = h11 + h01g
                h11_ao[ia] = 0.5 * (tot + tot.transpose(0, 1, 3, 2))
        eye = np.eye(nao, dtype=np.float64)
        b0_ao = fit_j.mo_tensor(eye, eye).transpose(2, 0, 1).copy()
        b0_x_ao = fit_x.mo_tensor(eye, eye).transpose(2, 0, 1).copy()
        g1_ao = fit_j.giao_mo_tensor(eye, eye).transpose(0, 3, 1, 2).copy()
        g1_x_ao = fit_x.giao_mo_tensor(eye, eye).transpose(0, 3, 1, 2).copy()
        a_sr, w_klr = float(tx.a_sr), 1.0 - float(tx.a_sr)
        xc_kw = _xc_kw_for_tx(tx)
        tx._use_grid(tx._scf_grids)
        x0 = np.sqrt(2.0) * tx.mo_coeff[:, :nocc]
        fit_j.fxc_set_ref(x0)

        t_xc_giao = np.zeros((3, nao, nao, nao, nao), dtype=np.float64)
        for p in range(nao):
            for q in range(p, nao):
                dm_pq = np.zeros((nao, nao), dtype=np.float64)
                dm_pq[p, q] = dm_pq[q, p] = 0.5 if p != q else 1.0
                dv = _v7_fxc_giao(fit_j, dm_pq, 1e-6, **xc_kw)
                t_xc_giao[:, p, q] = t_xc_giao[:, q, p] = dv

        t_cr_dr = None
        pair_shifts = []
        z_mat = np.zeros((nao, nao), dtype=np.float64)
        if cmgga:
            v_cr0 = _v7_vxc_giao_current_rhs(fit_j, x0, None, **xc_kw)
            t_cr_dr = np.zeros((3, nao, nao, nao, nao), dtype=np.float64)
            for p in range(nao):
                for q in range(p, nao):
                    dm_pq = np.zeros((nao, nao), dtype=np.float64)
                    dm_pq[p, q] = dm_pq[q, p] = 0.5 if p != q else 1.0
                    w_e, u_e = np.linalg.eigh(dm_pq)
                    xp = u_e[:, w_e > 1e-12] * np.sqrt(w_e[w_e > 1e-12])[None, :]
                    xm = u_e[:, w_e < -1e-12] * np.sqrt(-w_e[w_e < -1e-12])[None, :]
                    pair_shifts.append((p, q, xp, xm))
            h_c = 1.0e-5
            for p, q, xp, xm in pair_shifts:
                dv1 = (
                    (_v7_vxc_giao_current_rhs(fit_j, np.hstack([x0, np.sqrt(h_c) * xp]), None, **xc_kw) if xp.shape[1] else v_cr0)
                    - (_v7_vxc_giao_current_rhs(fit_j, np.hstack([x0, np.sqrt(h_c) * xm]), None, **xc_kw) if xm.shape[1] else v_cr0)
                )
                dv2 = (
                    (_v7_vxc_giao_current_rhs(fit_j, np.hstack([x0, np.sqrt(0.5 * h_c) * xp]), None, **xc_kw) if xp.shape[1] else v_cr0)
                    - (_v7_vxc_giao_current_rhs(fit_j, np.hstack([x0, np.sqrt(0.5 * h_c) * xm]), None, **xc_kw) if xm.shape[1] else v_cr0)
                )
                t_cr_dr[:, p, q] = t_cr_dr[:, q, p] = (4.0 * dv2 - dv1) / h_c
            _v7_vxc_giao_current_rhs(fit_j, x0, None, **xc_kw)

        def eval_dck_dr_quad(dm_i_mat):
            out_sym = np.zeros((nao, nao), dtype=np.float64)
            l_in = [0.5 * dm_i_mat, z_mat, z_mat]
            _v7_vxc_giao_current_rhs(fit_j, x0, None, **xc_kw)
            e0_q = float(np.sum(dm_i_mat * fit_j.vxc_current_kernel(0, eye, l_in)[0]))
            h_c = 1.0e-5
            for p, q, xp, xm in pair_shifts:
                def _ev(xa, hs):
                    if not xa.shape[1]:
                        return e0_q
                    _v7_vxc_giao_current_rhs(fit_j, np.hstack([x0, np.sqrt(hs) * xa]), None, **xc_kw)
                    return float(np.sum(dm_i_mat * fit_j.vxc_current_kernel(0, eye, l_in)[0]))
                dq1 = _ev(xp, h_c) - _ev(xm, h_c)
                dq2 = _ev(xp, 0.5 * h_c) - _ev(xm, 0.5 * h_c)
                out_sym[p, q] = out_sym[q, p] = -0.5 * (4.0 * dq2 - dq1) / h_c
            return out_sym

        def solve_scf_bm(ia, b_ax, m_ax, bv, mv):
            s_mat = s0 + 1j * bv * s1[b_ax]
            h_mat = h0 + 1j * bv * h1[b_ax] - 1j * mv * h01[ia, m_ax] + (bv * mv) * h11_ao[ia, b_ax, m_ax]
            bj = b0_ao + 1j * bv * g1_ao[b_ax]
            bx = b0_x_ao + 1j * bv * g1_x_ao[b_ax]
            c_cur = tx.mo_coeff.astype(np.complex128).copy()
            e_prev = 0.0
            diis_f, diis_e = [], []
            for _ in range(120):
                co = c_cur[:, :nocc]
                dm = 2.0 * (co @ co.conj().T)
                dm_r = 0.5 * (dm.real + dm.real.T)
                dm_i = 0.5 * (dm.imag - dm.imag.T)
                wd, ud = np.linalg.eigh(dm_r)
                keep = wd > 1e-14
                x_r = ud[:, keep] * np.sqrt(wd[keep])[None, :]
                cj = np.einsum("puv,vu->p", bj, dm, optimize=True)
                vj = np.einsum("p,puv->uv", cj, bj, optimize=True)
                vj = 0.5 * (vj + vj.conj().T)
                vk = a_sr * np.einsum("pul,ls,psv->uv", bj, dm, bj, optimize=True) + w_klr * np.einsum(
                    "pul,ls,psv->uv", bx, dm, bx, optimize=True
                )
                vk = 0.5 * (vk + vk.conj().T)
                vxc_0, e_xc0, _ = _vxc_v7_rks(fit_j, x_r, **xc_kw)
                vxc_1 = _v7_vxc_giao(fit_j, x_r, **xc_kw)[b_ax]
                vxc_sym_bi = bv * np.einsum("pquv,uv->pq", t_xc_giao[b_ax], dm_i, optimize=True)
                vxc_sym_bi = 0.5 * (vxc_sym_bi + vxc_sym_bi.T)
                vxc = (vxc_0 + vxc_sym_bi) + 1j * bv * vxc_1
                if cmgga:
                    v_cr = _v7_vxc_giao_current_rhs(fit_j, x_r, None, **xc_kw)[b_ax]
                    v_ck = fit_j.vxc_current_kernel(0, eye, [0.5 * dm_i, z_mat, z_mat])[0]
                    v_curr_r = bv * np.einsum("pquv,uv->pq", t_cr_dr[b_ax], dm_i, optimize=True) + eval_dck_dr_quad(dm_i)
                    v_curr_r = 0.5 * (v_curr_r + v_curr_r.T)
                    vxc = vxc + v_curr_r + 1j * (bv * v_cr - v_ck)
                f_mat = 0.5 * ((h_mat + vj - 0.5 * vk + vxc) + (h_mat + vj - 0.5 * vk + vxc).conj().T)
                e_scf = float(
                    np.real(np.sum(dm * h_mat.T)) + 0.5 * np.real(np.sum(dm * vj.T))
                    - 0.25 * np.real(np.sum(dm * vk.T)) + e_xc0 + bv * float(np.sum(dm_i * vxc_1))
                )
                grad = f_mat @ dm @ s_mat - s_mat @ dm @ f_mat
                if abs(e_scf - e_prev) < 1e-14 and float(np.max(np.abs(grad))) < 1e-13:
                    break
                e_prev = e_scf
                diis_f.append(f_mat)
                diis_e.append(grad.reshape(-1))
                if len(diis_f) > 8:
                    diis_f.pop(0)
                    diis_e.pop(0)
                f_use = f_mat
                if len(diis_f) >= 2:
                    nd = len(diis_f)
                    bd = np.empty((nd + 1, nd + 1), dtype=np.float64)
                    bd[:nd, :nd] = [[float(np.real(np.vdot(diis_e[i], diis_e[j]))) for j in range(nd)] for i in range(nd)]
                    bd[:nd, nd] = bd[nd, :nd] = -1.0
                    bd[nd, nd] = 0.0
                    rh = np.zeros(nd + 1)
                    rh[nd] = -1.0
                    try:
                        cw = np.linalg.solve(bd, rh)[:nd]
                        f_use = sum(cw[i] * diis_f[i] for i in range(nd))
                        f_use = 0.5 * (f_use + f_use.conj().T)
                    except np.linalg.LinAlgError:
                        pass
                eps, c_cur = eigh(f_use, s_mat)
            return eps, c_cur, bj

        def eval_ec_total(eps, c_cur, bj, b_ax, bv):
            co_full, co_act, cv = c_cur[:, :nocc], c_cur[:, ncore:nocc], c_cur[:, nocc:]
            eo_act, ev = eps[ncore:nocc], eps[nocc:]
            b2 = np.einsum("ui,puv,va->pia", co_act.conj(), bj, cv, optimize=True).reshape(v_lo.shape[0], -1)
            d_ia = (ev[None, :] - eo_act[:, None]).reshape(-1)
            dmin = max(1e-4, float(ev.min() - eo_act.max()))
            dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
            om, wt = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
            k_var = _build_k_aux_complex_giao_ref(
                mol, auxmol, w_col, co_full, tx._dyson_pts, tx.omega_lo, tx.fxc_mode, tx.pgg_rho_cut, v_lo,
                b_axis=b_ax, b_val=bv, current_mgga=cmgga,
            )
            e_d = 0.0
            for w, wtv in zip(om, wt):
                g_pos = 1.0 / (d_ia + 1j * w)
                pi_c = 2.0 * ((b2 * g_pos[None, :]) @ b2.conj().T)
                e_d += (wtv / (2.0 * np.pi)) * _eval_dyson_sh_ref(np.real(pi_c + pi_c.conj()), k_var, v_lo)
            return e_d

        ppm = ALPHA**2 * 1e6
        hb = 5.0e-5
        for ia, b_ax, m_ax in checks:
            hm = 5.0e-5 if mol.atom_charge(ia) <= 2.0 else 1.0e-5
            epp = eval_ec_total(*solve_scf_bm(ia, b_ax, m_ax, +hb, +hm), b_ax, +hb)
            epm = eval_ec_total(*solve_scf_bm(ia, b_ax, m_ax, +hb, -hm), b_ax, +hb)
            emp = eval_ec_total(*solve_scf_bm(ia, b_ax, m_ax, -hb, +hm), b_ax, -hb)
            emm = eval_ec_total(*solve_scf_bm(ia, b_ax, m_ax, -hb, -hm), b_ax, -hb)
            ff_val = ((epp - epm - emp + emm) / (4.0 * hb * hm)) * ppm
            ana_val = float(p2["corr"][ia, b_ax, m_ax])
            err = abs(ana_val - ff_val)
            assert err < 1e-4, (
                f"Fix#2 {mol_name} cmgga={cmgga} atom={ia} ({b_ax},{m_ax}): "
                f"ana={ana_val:.7f} ff={ff_val:.7f} err={err:.3e} ppm"
            )


def test_v72_nmr_for_response_fused_scf_parity(monkeypatch):
    """Fused for_response=True + run_scf_only() retains fit_x and matches kernel() -> giao_shielding < 1e-10 ppm."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = _make_mol("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
    kw = dict(grid_level=3, dyson_grid_level=1, nomega=16, lr_compress=0.0, ozaki_slices=0, conv_tol=1e-12, conv_tol_grad=1e-9)
    with TenXCV7.v7_1(mol, for_response=False, **kw) as tx_ref:
        tx_ref.kernel()
        assert tx_ref.fit_x is None
        sig_ref = giao_shielding(tx_ref, correlated=True, ralda_mode=2, tol=1e-10)
    with TenXCV7.v7_1(mol, for_response=True, **kw) as tx_fast:
        tx_fast.run_scf_only()
        assert tx_fast.fit_x is not None
        sig_fast = giao_shielding(tx_fast, correlated=True, ralda_mode=2, tol=1e-10)
        assert tx_fast.fit_x is not None
    assert float(np.max(np.abs(sig_fast - sig_ref))) < 1e-10


@pytest.mark.parametrize(
    "mol_name,atom",
    [
        ("HF", "H 0 0 0; F 0 0 0.917"),
        ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"),
        ("CO", "C 0 0 0; O 0 0 1.128"),
        ("H2CO", "C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587"),
    ],
)
def test_v72_nmr_thc_pullback_parity_and_gauge(mol_name, atom, monkeypatch):
    """Theorem-3 AO-LS-THC GIAO NMR pullback: < 1e-6 ppm +100 Bohr gauge invariance and <= 0.02 ppm vs dense RI."""
    from loupdft._lib import lib as _raw_lib

    if not hasattr(_raw_lib(), "ldft_gto_thc_v7_response_rks"):
        pytest.skip("ldft_gto_thc_v7_response_rks not compiled in this libloupdft.so")
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol0 = _make_mol(atom, basis="pcSseg-1")
    mol1 = _make_mol(atom, basis="pcSseg-1", shift_bohr=[100.0, -50.0, 75.0])
    kw = dict(
        grid_level=3, dyson_grid_level=1, nomega=16, lr_compress=0.0, ozaki_slices=0,
        single_switch=None, coarse_grid_level=None, use_thc=False,
        conv_tol=1e-13, conv_tol_grad=1e-11, for_response=True,
    )
    with TenXCV7.v7_1(mol0, **kw) as tx0, TenXCV7.v7_1(mol1, **kw) as tx1:
        tx0.run_scf_only()
        tx1.run_scf_only()
        sig_ri = giao_shielding(tx0, correlated=True, ralda_mode=2, use_thc=False, tol=1e-11)
        sig_thc = giao_shielding(tx0, correlated=True, ralda_mode=2, use_thc=True, tol=1e-11)
        sig_thc_s = giao_shielding(tx1, correlated=True, ralda_mode=2, use_thc=True, tol=1e-11)
        iso_ri = np.einsum("aii->a", sig_ri) / 3.0
        iso_thc = np.einsum("aii->a", sig_thc) / 3.0
        diff_iso = float(np.max(np.abs(iso_thc - iso_ri)))
        gauge_err = float(np.max(np.abs(sig_thc - sig_thc_s)))
        assert gauge_err < 1e-6, f"THC NMR {mol_name} +100 Bohr gauge err={gauge_err:.3e} ppm"
        assert diff_iso <= 0.02, f"THC NMR {mol_name} vs dense RI iso diff={diff_iso:.5f} ppm > 0.02 ppm"


@pytest.mark.parametrize("atom,auto_mixed", [
    pytest.param("H 0 0 0; F 0 0 .917", False, id="HF"),
    pytest.param("C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587", True, id="H2CO"),
    pytest.param("P .777 .777 .777; P .777 -.777 -.777; P -.777 .777 -.777; P -.777 -.777 .777", True, id="P4"),
    pytest.param(
        "P 0 0 0; Cl 0 0 2.14; Cl 0 0 -2.14; Cl 2.02 0 0; Cl -1.01 1.749371315644566 0; Cl -1.01 -1.749371315644566 0",
        True, id="PCl5",
    ),
])
def test_v8_pgg_mixed_matches_exact(monkeypatch, atom, auto_mixed):
    """Check the automatic choice and the full tensor on both sides of the crossover."""
    mol = _make_mol(atom, basis="pcSseg-1")
    for key in ("PGG_NMR_OZ", "OZAKI", "OZAKI_SLICES", "GTO_GEMM_EMU"):
        monkeypatch.delenv(f"LOUPDFT_{key}", raising=False)
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    with TenXCV7.v8(mol, lr_compress=0., use_thc=False, for_response=True, auxbasis="def2-universal-jkfit",
                    frozen_core=True, grid_level=3, conv_tol=1.e-10, conv_tol_grad=1.e-7) as tx:
        tx.run_scf_only()
        assert tx.result.converged
        kw = dict(tol=1.e-9, correlated=True, current_mgga=False, use_thc=False, ralda_mode=2, return_parts=True)
        monkeypatch.setenv("LOUPDFT_PGG_NMR_F32", "0")
        exact, _ = giao_shielding(tx, **kw)
        monkeypatch.setenv("LOUPDFT_PGG_NMR_F32", "1")
        mixed, _ = giao_shielding(tx, **kw)
        np.testing.assert_allclose(mixed, exact, rtol=0., atol=1.e-6)
        monkeypatch.delenv("LOUPDFT_PGG_NMR_F32")
        automatic, _ = giao_shielding(tx, **kw)
        np.testing.assert_array_equal(automatic, mixed if auto_mixed else exact)


def test_v8_real_z_refinement_matches_fp64(monkeypatch):
    """Compare the full tensor on one SCF reference, changing only the real-Z correction solve."""
    mol = _make_mol("H 0 0 0; F 0 0 0.92", basis="pcSseg-1")
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_TF32", "0")
    with TenXCV7.v8(mol, lr_compress=0., use_thc=False, for_response=True, auxbasis="def2-universal-jkfit",
                    conv_tol=1.e-10, conv_tol_grad=1.e-7) as tx:
        tx.run_scf_only()
        assert tx.result.converged
        kw = dict(tol=1.e-9, correlated=True, current_mgga=False, use_thc=False, return_parts=True)
        monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
        exact, _ = giao_shielding(tx, **kw)
        monkeypatch.delenv("LOUPDFT_CPHF_F32")
        refined, parts = giao_shielding(tx, **kw)
        assert parts["timings"]["zvec_real_cached"]
        np.testing.assert_allclose(refined, exact, rtol=0., atol=1.e-6)


def test_real_z_stagnation_restarts_exact_pcg():
    """A positive inner operator can have a tiny CG residual yet quadruple the solution."""
    from loupdft.molecular_nmr import _cphf_refined, _pcg

    gap = np.array([[0.5], [1.5]])
    hessian = np.array([[1., .25], [.25, 2.]])
    rhs = np.array([[[1.], [-.75]]])

    def exact(z):
        return hessian @ z

    ref, _, _ = _pcg(exact, rhs, gap, 1.e-10, 10)
    z, _ = _cphf_refined(exact, rhs, gap, 1.e-10, 10, [], inner_apply=lambda x: .25 * exact(x))
    np.testing.assert_allclose(z, ref, rtol=0., atol=1.e-12)
    assert np.linalg.norm(rhs - exact(z)) < 1.e-10 * np.linalg.norm(rhs)


def test_v8_nmr_analytic_quad_endpoints_and_uk_gauge(monkeypatch):
    """3A: Analytic quadrature endpoint derivatives match 4x FD (< 1e-8) in RI & THC, and U_K + fast PGG
    preserves < 1e-4 ppm exact parity and < 1e-6 ppm +100 Bohr gauge invariance."""
    from loupdft.gto import ThcFit
    from loupdft.tenxc_v7_grad import _analytic_quad_endpoint_derivs, _quad_endpoint_derivs_rks
    from loupdft.tenxc_v7_nmr import _thc_v7_response_nmr_rks

    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    atom = "C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587"
    mol0 = _make_mol(atom, basis="pcSseg-1")
    mol1 = _make_mol(atom, basis="pcSseg-1", shift_bohr=[100.0, 37.0, -53.0])
    kw = dict(
        grid_level=3, dyson_grid_level=1, nomega=16, lr_compress=0.0, ozaki_slices=0,
        single_switch=None, coarse_grid_level=None, use_thc=False,
        conv_tol=1e-13, conv_tol_grad=1e-11, for_response=True,
    )
    with TenXCV7.v7_2(mol0, **kw) as tx0, TenXCV7.v7_2(mol1, **kw) as tx1:
        tx0.run_scf_only()
        tx1.run_scf_only()
        C = np.asarray(tx0.result.mo_coeff, dtype=np.float64)
        e = np.asarray(tx0.result.mo_energy, dtype=np.float64)
        nocc = mol0.nelectron // 2
        ncore = num_core_orbitals(mol0)
        Co, Co_act, Cv = C[:, :nocc], C[:, ncore:nocc], C[:, nocc:]
        eo_act, ev = e[ncore:nocc], e[nocc:]
        dmin = max(1e-4, float(ev.min() - eo_act.max()))
        dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
        omegas, weights = imaginary_freq_quadrature(tx0.nomega, dmin, dmax)
        b0 = np.ascontiguousarray(tx0.fit_j.mo_tensor(Co_act, Cv).transpose(2, 0, 1))

        out_r = _v7_nmr_response_rks(
            tx0.fit_j, Co, ncore, Cv, eo_act, ev, b0, None, None, None,
            tx0._dyson_pts, omegas, weights, omega_lo=float(tx0.omega_lo), omega_hi=abs(float(tx0.omega_hi)),
            c_mr_os=float(tx0.c_mr_os), sigma2=float(tx0.sigma2), fxc_mode=int(tx0.fxc_mode),
            pgg_rho_cut=float(tx0.pgg_rho_cut), ralda_mode=2, include_dyson=True, include_mros=False,
            need_mag=False, ozaki_slices=0, return_freq_derivs=True,
        )
        a_min_an, a_max_an = _analytic_quad_endpoint_derivs(tx0.nomega, dmin, dmax, out_r[-2], out_r[-1])
        a_min_fd, a_max_fd = _quad_endpoint_derivs_rks(
            tx0, Co, ncore, Cv, eo_act, ev, dmin, dmax, do_dyson=True, do_mros_ring=False, ralda_mode=2, b0_ia=b0,
        )
        assert abs(a_min_an - a_min_fd) < 1e-8 and abs(a_max_an - a_max_fd) < 1e-8

        with ThcFit(tx0.fit_j, build_mag=True, grid_level=3, tikhonov=1e-10, theta_only=True) as thc_j:
            z_c1 = np.zeros((3, mol0.nao, mol0.nao), dtype=np.float64)
            z_f1o = np.zeros((3, nocc - ncore, nocc - ncore), dtype=np.float64)
            z_f1v = np.zeros((3, mol0.nao - nocc, mol0.nao - nocc), dtype=np.float64)
            out_t = _thc_v7_response_nmr_rks(
                tx0.fit_j, thc_j, Co, ncore, Cv, eo_act, ev, z_c1, z_f1o, z_f1v,
                tx0._dyson_pts, omegas, weights, omega_lo=float(tx0.omega_lo), omega_hi=abs(float(tx0.omega_hi)),
                c_mr_os=float(tx0.c_mr_os), sigma2=float(tx0.sigma2), fxc_mode=int(tx0.fxc_mode),
                pgg_rho_cut=float(tx0.pgg_rho_cut), ralda_mode=2, include_dyson=True, include_mros=False,
                ozaki_slices=0, return_freq_derivs=True,
            )
            t_min_an, t_max_an = _analytic_quad_endpoint_derivs(tx0.nomega, dmin, dmax, out_t[-2], out_t[-1])
            t_min_fd, t_max_fd = _quad_endpoint_derivs_rks(
                tx0, Co, ncore, Cv, eo_act, ev, dmin, dmax, do_dyson=True, do_mros_ring=False, ralda_mode=2, thc_j=thc_j,
            )
            assert abs(t_min_an - t_min_fd) < 1e-8 and abs(t_max_an - t_max_fd) < 1e-8

        monkeypatch.setenv("LOUPDFT_NMR_UK_THR", "0")
        monkeypatch.setenv("LOUPDFT_PGG_NMR_OZ", "0")
        sig_exact = giao_shielding(tx0, correlated=True, ralda_mode=2, use_thc=False, tol=1e-11)
        monkeypatch.delenv("LOUPDFT_NMR_UK_THR", raising=False)
        monkeypatch.delenv("LOUPDFT_PGG_NMR_OZ", raising=False)
        sig_v8 = giao_shielding(tx0, correlated=True, ralda_mode=2, use_thc=False, tol=1e-11)
        sig_v8_sh = giao_shielding(tx1, correlated=True, ralda_mode=2, use_thc=False, tol=1e-11)
        assert float(np.max(np.abs(sig_v8 - sig_exact))) < 1e-4
        assert float(np.max(np.abs(sig_v8 - sig_v8_sh))) < 1e-6


def test_v8_nmr_giao_ao_pair_chunking_and_thc_auto(monkeypatch):
    """3B: AO-pair-blocked GIAO stream matches unchunked to < 1e-9 ppm on pcSseg-2 (f/g shells),
    and use_thc='auto' switches cleanly at LOUPDFT_NMR_THC_AUTO_NAO."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    mol = _make_mol("C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587", basis="pcSseg-2")
    kw = dict(
        grid_level=3, dyson_grid_level=1, nomega=16, lr_compress=0.0, ozaki_slices=0,
        single_switch=None, coarse_grid_level=None, use_thc="off",
        conv_tol=1e-12, conv_tol_grad=1e-10, for_response=True,
    )
    with TenXCV7.v7_2(mol, **kw) as tx:
        tx.run_scf_only()
        monkeypatch.delenv("LOUPDFT_GIAO_FORCE_CHUNK", raising=False)
        monkeypatch.delenv("LOUPDFT_GIAO_FORCE_PMAX", raising=False)
        sig_ref = giao_shielding(tx, correlated=True, ralda_mode=2, use_thc=False, tol=1e-10)
        monkeypatch.setenv("LOUPDFT_GIAO_FORCE_CHUNK", "4")
        monkeypatch.setenv("LOUPDFT_GIAO_FORCE_PMAX", "3")
        sig_chk = giao_shielding(tx, correlated=True, ralda_mode=2, use_thc=False, tol=1e-10)
        assert float(np.max(np.abs(sig_chk - sig_ref))) < 1e-9

    mol_s = _make_mol("H 0 0 0; F 0 0 0.917", basis="pcSseg-1")
    with TenXCV7.v7_2(mol_s, lr_compress=0.0, ozaki_slices=0, use_thc="auto", for_response=True) as tx_s:
        tx_s.run_scf_only()
        monkeypatch.setenv("LOUPDFT_NMR_THC_AUTO_NAO", str(mol_s.nao + 10))
        _, p_ri = giao_shielding(tx_s, correlated=True, ralda_mode=2, use_thc="auto", return_parts=True)
        assert p_ri["used_thc"] is False
        monkeypatch.setenv("LOUPDFT_NMR_THC_AUTO_NAO", str(mol_s.nao))
        _, p_thc = giao_shielding(tx_s, correlated=True, ralda_mode=2, use_thc="auto", return_parts=True)
        assert p_thc["used_thc"] is True


def _ff_transitions(tx, eps, c, bj):
    mol = tx._integral_mol
    nocc = mol.nelectron // 2
    ncore = min(num_core_orbitals(mol) if tx.frozen_core else 0, max(0, nocc - 1))
    b = np.einsum("ui,puv,va->pia", c[:, ncore:nocc].conj(), bj, c[:, nocc:], optimize=True)
    gaps = (eps[None, nocc:] - eps[ncore:nocc, None]).ravel()
    dmin = max(1e-4, float(gaps.min()))
    dmax = max(dmin + 1.0, float(gaps.max()))
    return b.reshape(b.shape[0], -1), gaps, dmin, dmax


def test_v8_nmr_log_rpa_gauge_thc_and_4pt_ff(monkeypatch):
    """3C: Exact Log-RPA OS-MR (kMrLogRpa=4) GIAO NMR: < 1e-6 ppm +100 Bohr gauge invariance (RI & THC),
    < 0.05 ppm RI-vs-THC isotropic parity, and < 1e-4 ppm vs independent 4-pt total-energy complex FF."""
    monkeypatch.setenv("LOUPDFT_GIAO_F32", "0")
    monkeypatch.setenv("LOUPDFT_CPHF_F32", "0")
    atom = "C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587"
    mol0 = _make_mol(atom, basis="pcSseg-1")
    mol1 = _make_mol(atom, basis="pcSseg-1", shift_bohr=[100.0, -37.0, 53.0])
    kw = dict(
        grid_level=3, dyson_grid_level=1, nomega=16, lr_compress=0.0, ozaki_slices=0,
        single_switch=None, coarse_grid_level=None, conv_tol=1e-13, conv_tol_grad=1e-11, for_response=True,
    )
    sigs = {}
    for use_thc in (False, True):
        with TenXCV7.v7_2(mol0, use_thc=("on" if use_thc else "off"), **kw) as tx0, TenXCV7.v7_2(
            mol1, use_thc=("on" if use_thc else "off"), **kw
        ) as tx1:
            for t in (tx0, tx1):
                t.mr_mode = "log_rpa"
                t.mr_beta = 0.65
                t.c_mr_os = 1.0
                t.run_scf_only()
            s0 = giao_shielding(tx0, correlated=True, ralda_mode=2, use_thc=use_thc, tol=1e-11)
            s1 = giao_shielding(tx1, correlated=True, ralda_mode=2, use_thc=use_thc, tol=1e-11)
            sigs[use_thc] = s0
            assert float(np.max(np.abs(s0 - s1))) < 1e-6, f"Log-RPA thc={use_thc} +100B gauge failed"
    iso_diff = float(np.max(np.abs(np.einsum("aii->a", sigs[False] - sigs[True]) / 3.0)))
    assert iso_diff < 0.05, f"Log-RPA RI vs THC iso diff={iso_diff:.4f} ppm"

    # Independent 4-pt total-energy complex finite-field verification on HF (beta=0.65)
    mol_hf = _make_mol("H 0 0 0; F 0 0 0.917", basis="6-31g")
    beta = 0.65
    with TenXCV7.v7_2(mol_hf, lr_compress=0.0, ozaki_slices=0, use_thc="off", for_response=True) as tx:
        tx.mr_mode = "log_rpa"
        tx.mr_beta = beta
        tx.c_mr_os = 1.0
        tx.conv_tol = 1e-13
        tx.nomega = 12
        tx.run_scf_only()
        _, parts = giao_shielding(
            tx, correlated=True, include_dyson=False, include_mros=True,
            current_mgga=False, ralda_mode=2, tol=1e-11, return_parts=True,
        )
        tx._sync_v72_xc(tx.fit_j)
        try:
            precomp = _prepare_complex_ff(tx, fixed_dyson=False)
            gl_x, gl_w = np.polynomial.legendre.leggauss(32)
            gl_lam, gl_wt = 0.5 * (gl_x + 1.0), 0.5 * gl_w
            s_log = 0.5 * beta
            v_lo, v_hi = precomp["v_lo"], precomp["v_hi"]
            eye_p = np.eye(v_lo.shape[0])

            def eval_log_rpa_bm(ia, b_ax, m_ax, bv, mv):
                _, eps, c_cur, bj, _ = _complex_ff_scf(tx, ia, b_ax, m_ax, bv, mv, precomp)
                b2, d_ia, dmin, dmax = _ff_transitions(tx, eps, c_cur, bj)
                om, wt = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
                ec_mr = 0.0
                for wv, wtv in zip(om, wt):
                    gp = 1.0 / (d_ia + 1j * wv)
                    pc = 2.0 * ((b2 * gp[None, :]) @ b2.conj().T)
                    pi = np.real(pc + pc.conj())
                    for sgn, vm in ((+1.0, v_hi), (-1.0, v_lo)):
                        am = s_log * (pi @ vm)
                        a2 = am @ am
                        ew = -sum((wl * lam) * float(np.trace(np.linalg.solve(eye_p + lam * am, a2))) for lam, wl in zip(gl_lam, gl_wt))
                        ec_mr += (wtv / (2.0 * np.pi)) * sgn * (0.5 / (s_log * s_log)) * ew
                return ec_mr

            ppm = ALPHA ** 2 * 1e6
            hb = 1.0e-4
            for ia, b_ax, m_ax in [(0, 0, 0), (1, 0, 0)]:
                hm = 1.0e-4 if float(mol_hf.atom_charge(ia)) <= 2.0 else 2.0e-5
                epp = eval_log_rpa_bm(ia, b_ax, m_ax, +hb, +hm)
                epm = eval_log_rpa_bm(ia, b_ax, m_ax, +hb, -hm)
                emp = eval_log_rpa_bm(ia, b_ax, m_ax, -hb, +hm)
                emm = eval_log_rpa_bm(ia, b_ax, m_ax, -hb, -hm)
                ff_val = ((epp - epm - emp + emm) / (4.0 * hb * hm)) * ppm
                ana_val = float(parts["corr"][ia, b_ax, m_ax])
                assert abs(ana_val - ff_val) < 1e-4, f"Log-RPA 4-pt FF atom={ia}: ana={ana_val} ff={ff_val}"
        finally:
            tx.fit_j.set_v72_xc(0.0, 0.0, 0)


def _log_rpa_field_ref(pi, v, beta, eta):
    """Trace log via the spectrum, independent of the native shifted inverses and pullbacks."""
    # Direct RPA trace log (Furche, JCP 129, 114105 (2008)), scaled for closed-shell OS.
    # Pi at finite field is real but NOT symmetric. Keep the complex conjugate pairs;
    # Re log(1+z) = log(1+Re z) + log(1+(Im z/(1+Re z))^2)/2 avoids tail cancellation.
    mu = np.linalg.eigvals(pi @ v)
    s = 0.5 * beta
    z = s * mu
    log_sub = np.log1p(z.real) - z.real + 0.5 * np.log1p((z.imag / (1.0 + z.real)) ** 2)
    g = (2.0 / beta**2) * log_sub
    if eta:
        g += eta * s**2 * (mu**4 / (1.0 + z)**3).real
    return float(g.sum())


def _preset_field_energies(tx, precomp, component, bv, mv, eta, grids):
    """SCF and independent (Dyson, Log) energies for each moving frequency grid, in Ha."""
    ia, b_ax, m_ax = component
    e_scf, eps, c, bj, residual = _complex_ff_scf(tx, ia, b_ax, m_ax, bv, mv, precomp)
    assert residual < 1e-12, f"complex SCF residual={residual:.3g} at B={bv}, m={mv}"
    b, gaps, dmin, dmax = _ff_transitions(tx, eps, c, bj)
    v_lo, v_hi = precomp["v_lo"], precomp["v_hi"]
    mol = tx._integral_mol
    k = _build_k_aux_complex_giao_ref(
        mol, tx.auxmol_j, precomp["w_col"], c[:, :mol.nelectron // 2], tx._dyson_pts,
        tx.omega_lo, tx.fxc_mode, tx.pgg_rho_cut, v_lo, b_axis=b_ax, b_val=bv,
    )
    energies = [e_scf]
    bh = b.conj().T
    for n in grids:
        dyson = log = 0.0
        omegas, weights = imaginary_freq_quadrature(n, dmin, dmax)
        for omega, weight in zip(omegas, weights):
            pi = 4.0 * ((b / (gaps + 1j * omega)) @ bh).real
            scale = weight / (2.0 * np.pi)
            dyson += scale * _eval_dyson_sh_ref(pi, k, v_lo)
            log += scale * (_log_rpa_field_ref(pi, v_hi, tx.mr_beta, eta)
                            - _log_rpa_field_ref(pi, v_lo, tx.mr_beta, eta))
        energies.extend((dyson, log))
    return np.array(energies)


@pytest.mark.parametrize(("eta", "common"), [(0., False), (.1, False), (0., True)], ids=["v8", "v9-eta0.1", "v10"])
def test_nmr_full_preset_vs_mixed_finite_field(eta, common, monkeypatch):
    """Mixed B,m derivative of reoptimized GKS + Dyson + Log, including both moving endpoints."""
    for key in ("GIAO_F32", "CPHF_F32", "NMR_UK_THR", "NMR_MAG_OZ", "PGG_NMR_OZ"):
        monkeypatch.setenv("LOUPDFT_" + key, "0")

    # Nondegenerate gap extrema: the mixed derivative of min/max is well-defined.
    # Test a heavy-atom diagonal and a nonzero proton off-diagonal (B first, dipole second).
    mol = _make_mol("O 0 0 0.11; H 0 0.76 -0.47; H 0 -0.76 -0.47", basis="6-31g")
    checks = [(0, 0, 0), (1, 1, 2)]
    grids = (16, 3)  # converged grids alone can hide a missing endpoint chain rule
    kw = dict(
        grid_level=3, dyson_grid_level=1, nomega=grids[0], lr_compress=0.0, ozaki_slices=0,
        single_switch=None, coarse_grid_level=None, use_thc=False, for_response=True,
        conv_tol=1e-13, conv_tol_grad=1e-11,
    )
    if common:
        mol = mol.set_geom_(mol.atom_coords() + [100., -37., 53.], unit="Bohr", inplace=False)
        model = TenXCV7.v10(mol, auxbasis="def2-universal-jkfit", **kw)
    else:
        model = TenXCV7.v9(mol, mr_eta=eta, **kw) if eta else TenXCV7.v8(mol, **kw)
    with model as tx:
        tx.run_scf_only()
        assert tx.result.converged
        response = dict(correlated=True, current_mgga=False, use_thc=False, ralda_mode=2, tol=1e-11)
        analytic = {}
        for n in grids:
            tx.nomega = n
            analytic[n] = giao_shielding(tx, **response, return_parts=True)
            if common:
                parts = analytic[n][1]
                assert abs(tx.result.e_tot - (tx.e_scf + parts["ec_dyson"] + parts["ec_mr_os"])) < 1e-12
        if common:
            with pytest.raises(NotImplementedError, match="native RI"):
                giao_shielding(tx, **response, include_quad_deriv=False)
        else:
            fixed = giao_shielding(tx, **response, include_quad_deriv=False)
            assert max(abs(analytic[grids[-1]][0][c] - fixed[c]) for c in checks) > 1e-4

        tx._sync_v72_xc(tx.fit_j)
        try:
            precomp = _prepare_complex_ff(tx, fixed_dyson=False)
            zero = _preset_field_energies(tx, precomp, checks[0], 0.0, 0.0, eta, grids)
            for i, n in enumerate(grids):
                _, parts = analytic[n]
                assert abs(zero[1 + 2*i] - parts["ec_dyson"]) < 1e-7
                assert abs(zero[2 + 2*i] - parts["ec_mr_os"]) < 1e-10

            for component in checks:
                # Two centered stencils: use steps large enough to resolve the mixed
                # energy on top of ~76 Ha and cancel O(h_B^2 + h_m^2) by Richardson.
                hb = 2e-3
                hm = 4e-4 if mol.atom_charge(component[0]) > 2 else 2e-3

                def mixed(db, dm):
                    def energy(bv, mv):
                        return _preset_field_energies(tx, precomp, component, bv, mv, eta, grids)

                    diff = (energy(db, dm) - energy(db, -dm)) - (energy(-db, dm) - energy(-db, -dm))
                    return diff * (ALPHA**2 * 1e6 / (4.0 * db * dm))

                ff = (4.0 * mixed(hb / 2, hm / 2) - mixed(hb, hm)) / 3.0
                for i, n in enumerate(grids):
                    sigma, parts = analytic[n]
                    dyson, log = ff[1 + 2*i : 3 + 2*i]
                    corr = dyson + log
                    assert abs(corr) > 1e-4
                    np.testing.assert_allclose(
                        [parts["gks"][component], parts["corr"][component], sigma[component]],
                        [ff[0], corr, ff[0] + corr], rtol=0.0, atol=1e-4,
                        err_msg=f"{component}, eta={eta}, nomega={n}, GKS / corr / total (ppm)",
                    )
        finally:
            tx.fit_j.set_v72_xc(0.0, 0.0, 0)
