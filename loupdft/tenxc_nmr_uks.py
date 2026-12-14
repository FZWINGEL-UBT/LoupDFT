"""Analytic GPU open-shell UKS correlated GIAO NMR shielding, relaxed 1-RDM, hyperfine, and Curie pNMR for TenXC.

Computes the exact unrestricted (UKS) relaxed correlated 1-RDM (D_corr_a, D_corr_b), correlated Fermi-contact
and spin-dipole hyperfine tensors, exact analytic correlated GIAO orbital shielding sigma_orb, and total
correlated paramagnetic Curie NMR shielding sigma_total(T) = sigma_orb + sigma_fc(T) + sigma_sd(T) for the
TenXC v4 / v6 energy functional:
    E_tot(B, m) = E_GKS^UKS(B, m) + E_dRPA^LR(B, m) + E_xring^LR(B, m)
                  + c_sr_os (E_OS^full - E_OS^LR) + c_sr_ss (E_SS^full - E_SS^LR),
supporting exact Casida/ACFD dRPA, LR-AC-SOSEX / LR-AXK exchange rings, kappa & sigma^2-regularized
SR-MP2, implicit continuum solvation (C-PCM/IEF-PCM/ddCOSMO/SMD), static/polarizable/ML embedding, and
native GPU / multi-GPU execution.

References:
- Gauss, J. Chem. Phys. 99, 3629 (1993) (GIAO-MP2 non-canonical magnetic response).
- Gauss & Stanton, J. Chem. Phys. 104, 2574 (1996) (GIAO correlated magnetic response).
- Neese, J. Chem. Phys. 118, 3939 (2003); Kossmann & Neese, J. Chem. Theory Comput. 6, 2325 (2010)
  (relaxed correlated 1-RDM and hyperfine couplings in orbital-optimized / double-hybrid DFT).
- Pennanen & Vaara, J. Chem. Phys. 128, 044115 (2008); Kaupp & Kohler, Coord. Chem. Rev. 253, 2376 (2009)
  (Kurland-McGarvey / Curie paramagnetic NMR shielding).
- Loibl & Schutz, J. Chem. Phys. 137, 084107 (2012) (RI/DF GIAO-MP2).
- Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA analytic response & 1-RDM).
- Stoychev, Auer & Neese, J. Chem. Theory Comput. 14, 4756 (2018) (GIAO double-hybrid DFT).
- Lee & Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018) (kappa-MP2); Shee et al., JPCL 12, 12084 (2021) (sigma^2-MP2).
- Henderson & Scuseria, Mol. Phys. 108, 2511 (2010) (AC-SOSEX); Bates & Furche, JCP 139, 171103 (2013) (AXK).
"""

from __future__ import annotations

import os
import time
import warnings
import numpy as np

from .molecular_nmr import (
    ALPHA,
    G_ELECTRON,
    HARTREE_TO_MHZ,
    KB_HA_PER_K,
    MP_ME_RATIO,
    _atom_terms,
    _cphf_refined,
    _resolve_nuclear_g,
)


from .tenxc_nmr import (
    _dm_jet_scalar,
    _fn_accepts_kwarg,
    _giao_k_sym,
    _k_anti,
    _k_sym,
    _mp2_response_reg_cpu,
    _mp2_response_unreg,
    _reg_w0_arr,
    _reg_w1_arr,
    _reg_w2_arr,
    _resolve_complex_rpa_mode,
    _resolve_ncore,
    _resolve_reg_params,
    _resolve_response_gpus,
    _resolve_xring_mode,
    _split_f1_clusters,
    _use_gpu_corr,
    _xring_implicit_dwc,
    _xring_p2_spin_channel,
)


def _psd_split(mat):
    """Split a real symmetric matrix M = U_+ U_+^T - U_- U_-^T into PSD factor matrices (U_+, U_-)."""
    nao = mat.shape[0]
    w, u = np.linalg.eigh(0.5 * (mat + mat.T))
    scale = max(float(np.abs(w).max()), 1e-300)
    pos = w > 1e-14 * scale
    neg = w < -1e-14 * scale
    up = u[:, pos] * np.sqrt(w[pos])[None, :] if np.any(pos) else np.zeros((nao, 0), dtype=float)
    un = u[:, neg] * np.sqrt(-w[neg])[None, :] if np.any(neg) else np.zeros((nao, 0), dtype=float)
    return up, un


def _vxc_giao_uks_deriv(fit_j, co_a, co_b, m_a, m_b, xc_kind, x_scale, c_scale, omega):
    """Exact directional derivative dV_xc^(1),x_UKS / d(D_a, D_b) [M_a, M_b] via PSD split + 2-point Richardson.

    Because GtoGrid::vxc_giao_uks evaluates D_s = X_s X_s^T >= 0, we split M_s = M_s^+ - M_s^- (both PSD)
    so D_0s + t M_s^+- = [C_os, sqrt(t) U_s^+-][...]^T is strictly PSD for all t > 0 with zero eigh mixing,
    and apply the O(h^2)-accurate 2-point Richardson formula:
      DF(D0)[M] = (4 [F(D0 + h M^+) - F(D0 + h M^-)] - [F(D0 + 2h M^+) - F(D0 + 2h M^-)]) / (2 h) + O(h^2).
    """
    nao = co_a.shape[0]
    if x_scale == 0.0 and c_scale == 0.0:
        z = np.zeros((3, nao, nao), dtype=float)
        return z, z.copy()
    norm = max(float(np.linalg.norm(m_a)), float(np.linalg.norm(m_b)))
    if norm < 1e-30:
        z = np.zeros((3, nao, nao), dtype=float)
        return z, z.copy()

    up_a, un_a = _psd_split(m_a)
    up_b, un_b = _psd_split(m_b)
    h = 5.0e-6 / norm
    sh1 = np.sqrt(h)
    sh2 = np.sqrt(2.0 * h)

    def stack(co, u_fac, s_fac):
        if u_fac.shape[1] == 0:
            return co
        if co.shape[1] == 0:
            return s_fac * u_fac
        return np.hstack([co, s_fac * u_fac])

    va_p1, vb_p1 = fit_j.vxc_giao_uks(
        stack(co_a, up_a, sh1), stack(co_b, up_b, sh1), xc_kind, x_scale, c_scale, omega=omega
    )
    va_m1, vb_m1 = fit_j.vxc_giao_uks(
        stack(co_a, un_a, sh1), stack(co_b, un_b, sh1), xc_kind, x_scale, c_scale, omega=omega
    )
    va_p2, vb_p2 = fit_j.vxc_giao_uks(
        stack(co_a, up_a, sh2), stack(co_b, up_b, sh2), xc_kind, x_scale, c_scale, omega=omega
    )
    va_m2, vb_m2 = fit_j.vxc_giao_uks(
        stack(co_a, un_a, sh2), stack(co_b, un_b, sh2), xc_kind, x_scale, c_scale, omega=omega
    )
    dv_a = (4.0 * (va_p1 - va_m1) - (va_p2 - va_m2)) / (2.0 * h)
    dv_b = (4.0 * (vb_p1 - vb_m1) - (vb_p2 - vb_m2)) / (2.0 * h)
    return dv_a, dv_b


def _build_b0_b1(fit, cl, cr, c1l=None, c1r=None):
    """Build B^(0)_{P, l r} (naux, nL, nR) and optional B^(1),x_{P, l r} (3, naux, nL, nR) on GPU.

    Includes both the explicit AO-GIAO derivative G^x_{P, l r} and orbital rotations:
      B^(1),x_{P, l r} = G^x_{P, l r} - B^(0)_P[C^(1),x_l, C^(0)_r] + B^(0)_P[C^(0)_l, C^(1),x_r].
    """
    nL, nR = cl.shape[1], cr.shape[1]
    naux = fit.naux
    if nL == 0 or nR == 0 or naux == 0:
        b0 = np.zeros((naux, nL, nR), dtype=float)
        if c1l is None:
            return b0, None
        return b0, np.zeros((3, naux, nL, nR), dtype=float)
    b0 = fit.mo_tensor(cl, cr).transpose(2, 0, 1).copy()
    if c1l is None:
        return b0, None
    g1 = fit.giao_mo_tensor(cl, cr).transpose(0, 3, 1, 2).copy()
    for x in range(3):
        g1[x] -= fit.mo_tensor(c1l[x], cr).transpose(2, 0, 1)
        g1[x] += fit.mo_tensor(cl, c1r[x]).transpose(2, 0, 1)
    return b0, g1


def _pcg_coupled(apply_a, rhs_a, rhs_b, de_a, de_b, tol, max_cycle, verbose=False):
    """Diagonally preconditioned CG for the spin-coupled symmetric positive-definite UKS real Z-vector system.

    Falls back cleanly to preconditioned GMRES if the Hessian encounters a non-positive curvature direction.
    Returns (z_a, z_b, iterations).
    """
    na_sz = rhs_a.size
    nb_sz = rhs_b.size
    if na_sz == 0 and nb_sz == 0:
        return rhs_a.copy(), rhs_b.copy(), 0
    bn = float(np.sqrt(np.sum(rhs_a * rhs_a) + np.sum(rhs_b * rhs_b)))
    if bn == 0.0:
        return np.zeros_like(rhs_a), np.zeros_like(rhs_b), 0

    ua = np.zeros_like(rhs_a)
    ub = np.zeros_like(rhs_b)
    ra = rhs_a.copy()
    rb = rhs_b.copy()
    za = ra / de_a if na_sz > 0 else ra.copy()
    zb = rb / de_b if nb_sz > 0 else rb.copy()
    pa = za.copy()
    pb = zb.copy()
    rz = float(np.sum(ra * za) + np.sum(rb * zb))
    need_fallback = False
    it = 0
    rel = 1.0
    for it in range(1, max_cycle + 1):
        apa, apb = apply_a(pa, pb)
        pap = float(np.sum(pa * apa) + np.sum(pb * apb))
        if rz <= 0.0 or pap <= 0.0:
            need_fallback = True
            break
        alpha = rz / pap
        ua = ua + alpha * pa
        ub = ub + alpha * pb
        ra = ra - alpha * apa
        rb = rb - alpha * apb
        rel = float(np.sqrt(np.sum(ra * ra) + np.sum(rb * rb))) / bn
        if verbose:
            print(f"  UKS-Z0 CG {it} residual {rel:.2e}", flush=True)
        if rel < tol:
            return ua, ub, it
        za = ra / de_a if na_sz > 0 else ra.copy()
        zb = rb / de_b if nb_sz > 0 else rb.copy()
        rzn = float(np.sum(ra * za) + np.sum(rb * zb))
        beta = rzn / rz
        pa = za + beta * pa
        pb = zb + beta * pb
        rz = rzn

    if need_fallback or rel >= tol:
        from scipy.sparse.linalg import LinearOperator, gmres

        shape_a, shape_b = rhs_a.shape, rhs_b.shape
        ntot = na_sz + nb_sz
        inv_diag = np.concatenate([
            (1.0 / de_a).ravel() if na_sz > 0 else np.empty(0),
            (1.0 / de_b).ravel() if nb_sz > 0 else np.empty(0),
        ])
        b_vec = np.concatenate([rhs_a.ravel(), rhs_b.ravel()])
        x0_vec = np.concatenate([ua.ravel(), ub.ravel()])
        gm_it = [0]

        def matvec(v):
            gm_it[0] += 1
            va = v[:na_sz].reshape(shape_a)
            vb = v[na_sz:].reshape(shape_b)
            oa, ob = apply_a(va, vb)
            return np.concatenate([oa.ravel(), ob.ravel()])

        a_op = LinearOperator((ntot, ntot), matvec=matvec, dtype=float)
        m_op = LinearOperator((ntot, ntot), matvec=lambda v: inv_diag * v, dtype=float)
        sol, info = gmres(a_op, b_vec, x0=x0_vec, M=m_op, rtol=tol, atol=0.0, restart=20, maxiter=max(10, max_cycle // 4))
        if info != 0:
            warnings.warn(f"UKS real Z-vector GMRES did not fully converge (info={info}, tol={tol:.0e})")
        ua = sol[:na_sz].reshape(shape_a).copy()
        ub = sol[na_sz:].reshape(shape_b).copy()
        it += gm_it[0]
    return ua, ub, it


def _mp2_ss_response(
    b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_ss,
    need_mag=True, mem_budget_mb=2048, *, reg_mode=0, reg_param=0.0,
):
    """Exact non-canonical ground-state and magnetic-response same-spin (aa or bb) RI-MP2 densities and Gamma.

    For a single spin channel sigma with weight c_ss (and optional denominator regularization):
      E_SS^sigma = (c_ss / 2) sum_{ijab} (t_{ij}^{ab} - t_{ij}^{ba})^* g_{ij}^{ab},
      t_tilde_{ij}^{ab} = (c_ss / 2) (t_{ij}^{ab} - t_{ij}^{ba}).
    Note: when noc < 2, t_{ii}^{ab} - t_{ii}^{ba} == 0 identically (Pauli exclusion).
    Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1).
    """
    if reg_mode != 0 and float(reg_param) > 0.0:
        return _mp2_response_reg_cpu(
            b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, 0.0, 0.5 * float(c_ss),
            int(reg_mode), float(reg_param), need_mag=need_mag,
        )
    naux, noc, nv = b0_ia.shape
    p0_oo = np.zeros((noc, noc), dtype=float)
    p0_vv = np.zeros((nv, nv), dtype=float)
    gam0 = np.zeros((naux, noc, nv), dtype=float)
    p1_oo = np.zeros((3, noc, noc), dtype=float) if need_mag else None
    p1_vv = np.zeros((3, nv, nv), dtype=float) if need_mag else None
    gam1 = np.zeros((3, naux, noc, nv), dtype=float) if need_mag else None
    w_ss = 0.5 * float(c_ss)
    if noc < 2 or nv == 0 or naux == 0 or w_ss == 0.0:
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    b0_flat = np.ascontiguousarray(b0_ia.reshape(naux, noc * nv))
    b1_flat = [np.ascontiguousarray(b1_ia[x].reshape(naux, noc * nv)) for x in range(3)] if need_mag else None
    ev_sum = ev[:, None] + ev[None, :]
    nv2 = nv * nv
    slice_bytes = max(1, noc * nv2 * 8)
    full_t0_bytes = noc * slice_bytes

    def build_t0_slice(k):
        g0 = (b0_ia[:, k, :].T @ b0_flat).reshape(nv, noc, nv).transpose(1, 0, 2)
        denom = (eo_act[k] + eo_act)[:, None, None] - ev_sum[None, :, :]
        return g0 / denom

    def accum_vv(dst, a_blk, b_blk, scale):
        for idx in range(a_blk.shape[0]):
            am = a_blk[idx].transpose(1, 0, 2).reshape(nv, noc * nv)
            bm = b_blk[idx].transpose(1, 0, 2).reshape(nv, noc * nv)
            dst += scale * (am @ bm.T)

    def accum_oo(dst, a_blk, b_blk, scale):
        for idx in range(a_blk.shape[0]):
            am = a_blk[idx].reshape(noc, nv2)
            bm = b_blk[idx].reshape(noc, nv2)
            dst += scale * (am @ bm.T)

    if full_t0_bytes <= mem_budget_mb * (1 << 20):
        t0 = np.empty((noc, noc, nv, nv), dtype=float)
        for k in range(noc):
            t0[k] = build_t0_slice(k)
        tt0 = w_ss * (t0 - t0.transpose(0, 1, 3, 2))
        accum_vv(p0_vv, tt0, t0, 2.0)
        accum_oo(p0_oo, tt0, t0, -2.0)
        for k in range(noc):
            gam0[:, k, :] = 2.0 * (b0_flat @ tt0[k].transpose(0, 2, 1).reshape(noc * nv, nv))
        if need_mag:
            t0_o_flat = t0.reshape(noc, noc * nv2)
            t0_oo_flat = t0.reshape(noc, noc, nv2)
            for x in range(3):
                f_oo = f1_oo[x]
                f_vv = f1_vv[x]
                rhs = np.matmul(-f_vv, t0)
                rhs += np.matmul(t0, -f_vv.T)
                rhs += (f_oo.T @ t0_o_flat).reshape(noc, noc, nv, nv)
                rhs += np.matmul(f_oo.T, t0_oo_flat).reshape(noc, noc, nv, nv)
                for k in range(noc):
                    g1_k = (
                        (b1_ia[x, :, k, :].T @ b0_flat) + (b0_ia[:, k, :].T @ b1_flat[x])
                    ).reshape(nv, noc, nv).transpose(1, 0, 2)
                    denom = (eo_act[k] + eo_act)[:, None, None] - ev_sum[None, :, :]
                    rhs[k] = (rhs[k] + g1_k) / denom
                t1 = rhs
                tt1 = w_ss * (t1 - t1.transpose(0, 1, 3, 2))
                m_vv = np.zeros((nv, nv), dtype=float)
                accum_vv(m_vv, tt0, t1, 2.0)
                p1_vv[x] = m_vv - m_vv.T
                m_oo = np.zeros((noc, noc), dtype=float)
                accum_oo(m_oo, tt1, t0, -2.0)
                p1_oo[x] = m_oo - m_oo.T
                for k in range(noc):
                    tt1_jba = tt1[k].transpose(0, 2, 1).reshape(noc * nv, nv)
                    tt0_jba = tt0[k].transpose(0, 2, 1).reshape(noc * nv, nv)
                    gam1[x, :, k, :] = 2.0 * (b0_flat @ tt1_jba - b1_flat[x] @ tt0_jba)
    else:
        bk = max(1, int((mem_budget_mb * (1 << 20)) // (4 * slice_bytes)))
        bk = min(bk, noc)
        for k0 in range(0, noc, bk):
            k1 = min(noc, k0 + bk)
            nb = k1 - k0
            t0_blk = np.empty((nb, noc, nv, nv), dtype=float)
            for idx, k in enumerate(range(k0, k1)):
                t0_blk[idx] = build_t0_slice(k)
            tt0_blk = w_ss * (t0_blk - t0_blk.transpose(0, 1, 3, 2))
            accum_vv(p0_vv, tt0_blk, t0_blk, 2.0)
            accum_oo(p0_oo, tt0_blk, t0_blk, -2.0)
            for idx, k in enumerate(range(k0, k1)):
                tt0_jba = tt0_blk[idx].transpose(0, 2, 1).reshape(noc * nv, nv)
                gam0[:, k, :] += 2.0 * (b0_flat @ tt0_jba)
            if not need_mag:
                continue
            rot_k = np.zeros((3, nb, noc * nv2), dtype=float)
            for l0 in range(0, noc, bk):
                l1 = min(noc, l0 + bk)
                if l0 == k0 and l1 == k1:
                    t0_l_flat = t0_blk.reshape(nb, noc * nv2)
                else:
                    t0_l = np.empty((l1 - l0, noc, nv, nv), dtype=float)
                    for idx, l in enumerate(range(l0, l1)):
                        t0_l[idx] = build_t0_slice(l)
                    t0_l_flat = t0_l.reshape(l1 - l0, noc * nv2)
                for x in range(3):
                    rot_k[x] += f1_oo[x, l0:l1, k0:k1].T @ t0_l_flat
            t0_blk_oo = t0_blk.reshape(nb, noc, nv2)
            for x in range(3):
                f_oo = f1_oo[x]
                f_vv = f1_vv[x]
                rhs = rot_k[x].reshape(nb, noc, nv, nv)
                rhs += np.matmul(-f_vv, t0_blk)
                rhs += np.matmul(t0_blk, -f_vv.T)
                rhs += np.matmul(f_oo.T, t0_blk_oo).reshape(nb, noc, nv, nv)
                for idx, k in enumerate(range(k0, k1)):
                    g1_k = (
                        (b1_ia[x, :, k, :].T @ b0_flat) + (b0_ia[:, k, :].T @ b1_flat[x])
                    ).reshape(nv, noc, nv).transpose(1, 0, 2)
                    denom = (eo_act[k] + eo_act)[:, None, None] - ev_sum[None, :, :]
                    rhs[idx] = (rhs[idx] + g1_k) / denom
                t1_blk = rhs
                tt1_blk = w_ss * (t1_blk - t1_blk.transpose(0, 1, 3, 2))
                m_vv = np.zeros((nv, nv), dtype=float)
                accum_vv(m_vv, tt0_blk, t1_blk, 2.0)
                p1_vv[x] += m_vv - m_vv.T
                m_oo = np.zeros((noc, noc), dtype=float)
                accum_oo(m_oo, tt1_blk, t0_blk, -2.0)
                p1_oo[x] += m_oo - m_oo.T
                for idx, k in enumerate(range(k0, k1)):
                    tt1_jba = tt1_blk[idx].transpose(0, 2, 1).reshape(noc * nv, nv)
                    tt0_jba = tt0_blk[idx].transpose(0, 2, 1).reshape(noc * nv, nv)
                    gam1[x, :, k, :] += 2.0 * (b0_flat @ tt1_jba - b1_flat[x] @ tt0_jba)
    return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1


def _mp2_os_ab_response_reg_cpu(
    b0_a, b1_a, b0_b, b1_b, eo_a, ev_a, eo_b, ev_b,
    f1_oo_a, f1_vv_a, f1_oo_b, f1_vv_b, c_os,
    reg_mode, reg_param, need_mag=True, tau_f=1.0e-3,
):
    """Exact CPU reference for regularized opposite-spin (alpha-beta) RI-MP2 NMR response via Universal Ward Identity."""
    naux, noc_a, nv_a = b0_a.shape
    _, noc_b, nv_b = b0_b.shape
    p0_oo_a = np.zeros((noc_a, noc_a), dtype=float)
    p0_vv_a = np.zeros((nv_a, nv_a), dtype=float)
    gam0_a = np.zeros((naux, noc_a, nv_a), dtype=float)
    p0_oo_b = np.zeros((noc_b, noc_b), dtype=float)
    p0_vv_b = np.zeros((nv_b, nv_b), dtype=float)
    gam0_b = np.zeros((naux, noc_b, nv_b), dtype=float)
    p1_oo_a = np.zeros((3, noc_a, noc_a), dtype=float) if need_mag else None
    p1_vv_a = np.zeros((3, nv_a, nv_a), dtype=float) if need_mag else None
    gam1_a = np.zeros((3, naux, noc_a, nv_a), dtype=float) if need_mag else None
    p1_oo_b = np.zeros((3, noc_b, noc_b), dtype=float) if need_mag else None
    p1_vv_b = np.zeros((3, nv_b, nv_b), dtype=float) if need_mag else None
    gam1_b = np.zeros((3, naux, noc_b, nv_b), dtype=float) if need_mag else None

    w_os = float(c_os)
    if noc_a == 0 or noc_b == 0 or nv_a == 0 or nv_b == 0 or naux == 0 or w_os == 0.0:
        return (
            p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
            p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
        )

    b0_a_flat = np.ascontiguousarray(b0_a.reshape(naux, noc_a * nv_a))
    b0_b_flat = np.ascontiguousarray(b0_b.reshape(naux, noc_b * nv_b))
    g0 = (b0_a_flat.T @ b0_b_flat).reshape(noc_a, nv_a, noc_b, nv_b).transpose(0, 2, 1, 3)  # (i, j, a, b)
    D = (
        ev_a[None, None, :, None] + ev_b[None, None, None, :]
        - eo_a[:, None, None, None] - eo_b[None, :, None, None]
    )
    w0 = _reg_w0_arr(reg_mode, reg_param, D)
    t0 = -w0 * g0
    gam0_b_flat = np.zeros((naux, noc_b * nv_b), dtype=float)
    for i in range(noc_a):
        ti = t0[i]
        gam0_a[:, i, :] = w_os * (b0_b_flat @ ti.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a))
        gam0_b_flat += w_os * (b0_a[:, i, :] @ ti.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b))
    gam0_b[:] = gam0_b_flat.reshape(naux, noc_b, nv_b)

    # 0th-order densities: Ward identity (separated) + exact w^[1] (intra-cluster)
    def _ward_p0(gam0, b0, e_vec, is_virt, is_alpha):
        n = len(e_vec)
        if is_virt:
            m = np.einsum("pia,pic->ac", gam0, b0, optimize=True)
        else:
            m = np.einsum("pia,pka->ik", gam0, b0, optimize=True)
        m_as = m - m.T
        de = e_vec[:, None] - e_vec[None, :]
        sep = np.abs(de) > tau_f
        p0 = np.divide(m_as, de, out=np.zeros((n, n), dtype=float), where=sep)
        p_idx, q_idx = np.where((~sep) & np.triu(np.ones((n, n), dtype=bool), k=0))
        sign = -w_os if is_virt else +w_os
        for p, q in zip(p_idx, q_idx):
            if is_virt and is_alpha:
                dp, dq, gp, gq = D[:, :, p, :], D[:, :, q, :], g0[:, :, p, :], g0[:, :, q, :]
            elif is_virt and not is_alpha:
                dp, dq, gp, gq = D[:, :, :, p], D[:, :, :, q], g0[:, :, :, p], g0[:, :, :, q]
            elif not is_virt and is_alpha:
                dp, dq, gp, gq = D[p, :, :, :], D[q, :, :, :], g0[p, :, :, :], g0[q, :, :, :]
            else:
                dp, dq, gp, gq = D[:, p, :, :], D[:, q, :, :], g0[:, p, :, :], g0[:, q, :, :]
            val = float(sign * np.sum(_reg_w1_arr(reg_mode, reg_param, dp, dq) * gp * gq))
            p0[p, q] = val
            p0[q, p] = val
        return p0, de, sep

    p0_vv_a, de_va, sep_va = _ward_p0(gam0_a, b0_a, ev_a, True, True)
    p0_oo_a, de_oa, sep_oa = _ward_p0(gam0_a, b0_a, eo_a, False, True)
    p0_vv_b, de_vb, sep_vb = _ward_p0(gam0_b, b0_b, ev_b, True, False)
    p0_oo_b, de_ob, sep_ob = _ward_p0(gam0_b, b0_b, eo_b, False, False)

    if not need_mag:
        return (
            p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
            None, None, None, None, None, None,
        )

    fhat_oa, fdeg_oa = _split_f1_clusters(eo_a, f1_oo_a, tau_f=tau_f)
    fhat_va, fdeg_va = _split_f1_clusters(ev_a, f1_vv_a, tau_f=tau_f)
    fhat_ob, fdeg_ob = _split_f1_clusters(eo_b, f1_oo_b, tau_f=tau_f)
    fhat_vb, fdeg_vb = _split_f1_clusters(ev_b, f1_vv_b, tau_f=tau_f)
    deg_va = list(zip(*np.where((~sep_va) & np.triu(np.ones((nv_a, nv_a), dtype=bool), k=1))))
    deg_oa = list(zip(*np.where((~sep_oa) & np.triu(np.ones((noc_a, noc_a), dtype=bool), k=1))))
    deg_vb = list(zip(*np.where((~sep_vb) & np.triu(np.ones((nv_b, nv_b), dtype=bool), k=1))))
    deg_ob = list(zip(*np.where((~sep_ob) & np.triu(np.ones((noc_b, noc_b), dtype=bool), k=1))))

    for x in range(3):
        bb1_a = (
            b1_a[x]
            + np.einsum("pia,ac->pic", b0_a, fhat_va[x], optimize=True)
            - np.einsum("ik,pka->pia", fhat_oa[x], b0_a, optimize=True)
        )
        bb1_b = (
            b1_b[x]
            + np.einsum("pjb,bd->pjd", b0_b, fhat_vb[x], optimize=True)
            - np.einsum("jl,plb->pjb", fhat_ob[x], b0_b, optimize=True)
        )
        bb1_a_flat = np.ascontiguousarray(bb1_a.reshape(naux, noc_a * nv_a))
        bb1_b_flat = np.ascontiguousarray(bb1_b.reshape(naux, noc_b * nv_b))
        g1 = (
            (bb1_a_flat.T @ b0_b_flat) + (b0_a_flat.T @ bb1_b_flat)
        ).reshape(noc_a, nv_a, noc_b, nv_b).transpose(0, 2, 1, 3)
        t1 = -w0 * g1

        fd_va, fd_oa, fd_vb, fd_ob = fdeg_va[x], fdeg_oa[x], fdeg_vb[x], fdeg_ob[x]
        nz_va = list(zip(*np.nonzero(fd_va)))
        nz_oa = list(zip(*np.nonzero(fd_oa)))
        nz_vb = list(zip(*np.nonzero(fd_vb)))
        nz_ob = list(zip(*np.nonzero(fd_ob)))
        for cc, aa in nz_va:
            t1[:, :, aa, :] -= float(fd_va[cc, aa]) * _reg_w1_arr(reg_mode, reg_param, D[:, :, aa, :], D[:, :, cc, :]) * g0[:, :, cc, :]
        for dd, bb in nz_vb:
            t1[:, :, :, bb] -= float(fd_vb[dd, bb]) * _reg_w1_arr(reg_mode, reg_param, D[:, :, :, bb], D[:, :, :, dd]) * g0[:, :, :, dd]
        for ii, kk in nz_oa:
            t1[ii, :, :, :] -= float(-fd_oa[ii, kk]) * _reg_w1_arr(reg_mode, reg_param, D[ii, :, :, :], D[kk, :, :, :]) * g0[kk, :, :, :]
        for jj, ll in nz_ob:
            t1[:, jj, :, :] -= float(-fd_ob[jj, ll]) * _reg_w1_arr(reg_mode, reg_param, D[:, jj, :, :], D[:, ll, :, :]) * g0[:, ll, :, :]

        bgam1_a = np.empty_like(gam0_a)
        bgam1_b_flat = np.zeros((naux, noc_b * nv_b), dtype=float)
        for i in range(noc_a):
            ti0, ti1 = t0[i], t1[i]
            bgam1_a[:, i, :] = w_os * (
                b0_b_flat @ ti1.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a)
                - bb1_b_flat @ ti0.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a)
            )
            bgam1_b_flat += w_os * (
                b0_a[:, i, :] @ ti1.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
                - bb1_a[:, i, :] @ ti0.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
            )
        bgam1_b = bgam1_b_flat.reshape(naux, noc_b, nv_b)

        # 1st-order Ward identity (separated) + exact Daleckii-Krein (intra-cluster)
        def _ward_p1_v(b0, bb1, gam0, bgam1, p0_vv, fd_v, de_v, sep_v, deg_pairs, is_alpha):
            n = len(de_v)
            r_vv = np.einsum("pia,pic->ac", b0, bgam1, optimize=True) - np.einsum("pia,pic->ac", bb1, gam0, optimize=True)
            c_vv = p0_vv @ fd_v - fd_v @ p0_vv
            bp1 = np.divide(c_vv - (r_vv + r_vv.T), de_v, out=np.zeros((n, n), dtype=float), where=sep_v)
            for p, q in deg_pairs:
                if is_alpha:
                    dp, dq = D[:, :, p, :], D[:, :, q, :]
                    gp0, gq0, gp1, gq1 = g0[:, :, p, :], g0[:, :, q, :], g1[:, :, p, :], g1[:, :, q, :]
                    val = float(-w_os * np.sum(_reg_w1_arr(reg_mode, reg_param, dp, dq) * (gp0 * gq1 - gp1 * gq0)))
                    s_q = np.zeros_like(dp)
                    s_p = np.zeros_like(dp)
                    for cc, aa in nz_va:
                        fv = float(fd_va[cc, aa])
                        if aa == q:
                            s_q += fv * _reg_w2_arr(reg_mode, reg_param, dp, dq, D[:, :, cc, :]) * g0[:, :, cc, :]
                        if aa == p:
                            s_p += fv * _reg_w2_arr(reg_mode, reg_param, dp, dq, D[:, :, cc, :]) * g0[:, :, cc, :]
                    for dd, bb in nz_vb:
                        fv = float(fd_vb[dd, bb])
                        s_q[:, :, bb] += fv * _reg_w2_arr(reg_mode, reg_param, dp[:, :, bb], dq[:, :, bb], D[:, :, q, dd]) * g0[:, :, q, dd]
                        s_p[:, :, bb] += fv * _reg_w2_arr(reg_mode, reg_param, dp[:, :, bb], dq[:, :, bb], D[:, :, p, dd]) * g0[:, :, p, dd]
                    for ii, kk in nz_oa:
                        fo = float(-fd_oa[ii, kk])
                        s_q[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dp[ii], dq[ii], D[kk, :, q, :]) * g0[kk, :, q, :]
                        s_p[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dp[ii], dq[ii], D[kk, :, p, :]) * g0[kk, :, p, :]
                    for jj, ll in nz_ob:
                        fo = float(-fd_ob[jj, ll])
                        s_q[:, jj] += fo * _reg_w2_arr(reg_mode, reg_param, dp[:, jj], dq[:, jj], D[:, ll, q, :]) * g0[:, ll, q, :]
                        s_p[:, jj] += fo * _reg_w2_arr(reg_mode, reg_param, dp[:, jj], dq[:, jj], D[:, ll, p, :]) * g0[:, ll, p, :]
                    val += float(-w_os * np.sum(gp0 * s_q - gq0 * s_p))
                else:
                    dp, dq = D[:, :, :, p], D[:, :, :, q]
                    gp0, gq0, gp1, gq1 = g0[:, :, :, p], g0[:, :, :, q], g1[:, :, :, p], g1[:, :, :, q]
                    val = float(-w_os * np.sum(_reg_w1_arr(reg_mode, reg_param, dp, dq) * (gp0 * gq1 - gp1 * gq0)))
                    s_q = np.zeros_like(dp)
                    s_p = np.zeros_like(dp)
                    for dd, bb in nz_vb:
                        fv = float(fd_vb[dd, bb])
                        if bb == q:
                            s_q += fv * _reg_w2_arr(reg_mode, reg_param, dp, dq, D[:, :, :, dd]) * g0[:, :, :, dd]
                        if bb == p:
                            s_p += fv * _reg_w2_arr(reg_mode, reg_param, dp, dq, D[:, :, :, dd]) * g0[:, :, :, dd]
                    for cc, aa in nz_va:
                        fv = float(fd_va[cc, aa])
                        s_q[:, :, aa] += fv * _reg_w2_arr(reg_mode, reg_param, dp[:, :, aa], dq[:, :, aa], D[:, :, cc, q]) * g0[:, :, cc, q]
                        s_p[:, :, aa] += fv * _reg_w2_arr(reg_mode, reg_param, dp[:, :, aa], dq[:, :, aa], D[:, :, cc, p]) * g0[:, :, cc, p]
                    for ii, kk in nz_oa:
                        fo = float(-fd_oa[ii, kk])
                        s_q[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dp[ii], dq[ii], D[kk, :, :, q]) * g0[kk, :, :, q]
                        s_p[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dp[ii], dq[ii], D[kk, :, :, p]) * g0[kk, :, :, p]
                    for jj, ll in nz_ob:
                        fo = float(-fd_ob[jj, ll])
                        s_q[:, jj] += fo * _reg_w2_arr(reg_mode, reg_param, dp[:, jj], dq[:, jj], D[:, ll, :, q]) * g0[:, ll, :, q]
                        s_p[:, jj] += fo * _reg_w2_arr(reg_mode, reg_param, dp[:, jj], dq[:, jj], D[:, ll, :, p]) * g0[:, ll, :, p]
                    val += float(-w_os * np.sum(gp0 * s_q - gq0 * s_p))
                bp1[p, q] = val
                bp1[q, p] = -val
            return 0.5 * (bp1 - bp1.T)

        def _ward_p1_o(b0, bb1, gam0, bgam1, p0_oo, fd_o, de_o, sep_o, deg_pairs, is_alpha):
            n = len(de_o)
            r_oo = np.einsum("pia,pka->ik", bgam1, b0, optimize=True) - np.einsum("pia,pka->ik", gam0, bb1, optimize=True)
            c_oo = p0_oo @ fd_o - fd_o @ p0_oo
            bp1 = np.divide(c_oo + (r_oo + r_oo.T), de_o, out=np.zeros((n, n), dtype=float), where=sep_o)
            for p, q in deg_pairs:
                if is_alpha:
                    dp, dq = D[p], D[q]
                    gp0, gq0, gp1, gq1 = g0[p], g0[q], g1[p], g1[q]
                    val = float(w_os * np.sum(_reg_w1_arr(reg_mode, reg_param, dp, dq) * (gp1 * gq0 - gp0 * gq1)))
                    s_p = np.zeros_like(dp)
                    s_q = np.zeros_like(dp)
                    for ii, kk in nz_oa:
                        fo = float(-fd_oa[ii, kk])
                        if ii == p:
                            s_p += fo * _reg_w2_arr(reg_mode, reg_param, dq, dp, D[kk]) * g0[kk]
                        if ii == q:
                            s_q += fo * _reg_w2_arr(reg_mode, reg_param, dq, dp, D[kk]) * g0[kk]
                    for jj, ll in nz_ob:
                        fo = float(-fd_ob[jj, ll])
                        s_p[jj] += fo * _reg_w2_arr(reg_mode, reg_param, dq[jj], dp[jj], D[p, ll]) * g0[p, ll]
                        s_q[jj] += fo * _reg_w2_arr(reg_mode, reg_param, dq[jj], dp[jj], D[q, ll]) * g0[q, ll]
                    for cc, aa in nz_va:
                        fv = float(fd_va[cc, aa])
                        s_p[:, aa, :] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, aa, :], dp[:, aa, :], D[p, :, cc, :]) * g0[p, :, cc, :]
                        s_q[:, aa, :] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, aa, :], dp[:, aa, :], D[q, :, cc, :]) * g0[q, :, cc, :]
                    for dd, bb in nz_vb:
                        fv = float(fd_vb[dd, bb])
                        s_p[:, :, bb] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, :, bb], dp[:, :, bb], D[p, :, :, dd]) * g0[p, :, :, dd]
                        s_q[:, :, bb] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, :, bb], dp[:, :, bb], D[q, :, :, dd]) * g0[q, :, :, dd]
                    val += float(w_os * np.sum(gq0 * s_p - gp0 * s_q))
                else:
                    dp, dq = D[:, p], D[:, q]
                    gp0, gq0, gp1, gq1 = g0[:, p], g0[:, q], g1[:, p], g1[:, q]
                    val = float(w_os * np.sum(_reg_w1_arr(reg_mode, reg_param, dp, dq) * (gp1 * gq0 - gp0 * gq1)))
                    s_p = np.zeros_like(dp)
                    s_q = np.zeros_like(dp)
                    for jj, ll in nz_ob:
                        fo = float(-fd_ob[jj, ll])
                        if jj == p:
                            s_p += fo * _reg_w2_arr(reg_mode, reg_param, dq, dp, D[:, ll]) * g0[:, ll]
                        if jj == q:
                            s_q += fo * _reg_w2_arr(reg_mode, reg_param, dq, dp, D[:, ll]) * g0[:, ll]
                    for ii, kk in nz_oa:
                        fo = float(-fd_oa[ii, kk])
                        s_p[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dq[ii], dp[ii], D[kk, p]) * g0[kk, p]
                        s_q[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dq[ii], dp[ii], D[kk, q]) * g0[kk, q]
                    for cc, aa in nz_va:
                        fv = float(fd_va[cc, aa])
                        s_p[:, aa, :] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, aa, :], dp[:, aa, :], D[:, p, cc, :]) * g0[:, p, cc, :]
                        s_q[:, aa, :] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, aa, :], dp[:, aa, :], D[:, q, cc, :]) * g0[:, q, cc, :]
                    for dd, bb in nz_vb:
                        fv = float(fd_vb[dd, bb])
                        s_p[:, :, bb] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, :, bb], dp[:, :, bb], D[:, p, :, dd]) * g0[:, p, :, dd]
                        s_q[:, :, bb] += fv * _reg_w2_arr(reg_mode, reg_param, dq[:, :, bb], dp[:, :, bb], D[:, q, :, dd]) * g0[:, q, :, dd]
                    val += float(w_os * np.sum(gq0 * s_p - gp0 * s_q))
                bp1[p, q] = val
                bp1[q, p] = -val
            return 0.5 * (bp1 - bp1.T)

        bp1_vv_a = _ward_p1_v(b0_a, bb1_a, gam0_a, bgam1_a, p0_vv_a, fd_va, de_va, sep_va, deg_va, True)
        bp1_oo_a = _ward_p1_o(b0_a, bb1_a, gam0_a, bgam1_a, p0_oo_a, fd_oa, de_oa, sep_oa, deg_oa, True)
        bp1_vv_b = _ward_p1_v(b0_b, bb1_b, gam0_b, bgam1_b, p0_vv_b, fd_vb, de_vb, sep_vb, deg_vb, False)
        bp1_oo_b = _ward_p1_o(b0_b, bb1_b, gam0_b, bgam1_b, p0_oo_b, fd_ob, de_ob, sep_ob, deg_ob, False)

        gam1_a[x] = (
            bgam1_a
            + np.einsum("ik,pka->pia", fhat_oa[x], gam0_a, optimize=True)
            - np.einsum("pia,ac->pic", gam0_a, fhat_va[x], optimize=True)
        )
        gam1_b[x] = (
            bgam1_b
            + np.einsum("jl,plb->pjb", fhat_ob[x], gam0_b, optimize=True)
            - np.einsum("pjb,bd->pjd", gam0_b, fhat_vb[x], optimize=True)
        )
        p1_vv_a[x] = bp1_vv_a + (fhat_va[x] @ p0_vv_a - p0_vv_a @ fhat_va[x])
        p1_oo_a[x] = bp1_oo_a + (fhat_oa[x] @ p0_oo_a - p0_oo_a @ fhat_oa[x])
        p1_vv_b[x] = bp1_vv_b + (fhat_vb[x] @ p0_vv_b - p0_vv_b @ fhat_vb[x])
        p1_oo_b[x] = bp1_oo_b + (fhat_ob[x] @ p0_oo_b - p0_oo_b @ fhat_ob[x])

    return (
        p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
        p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
    )


def _mp2_os_ab_response(
    b0_a, b1_a, b0_b, b1_b, eo_a, ev_a, eo_b, ev_b,
    f1_oo_a, f1_vv_a, f1_oo_b, f1_vv_b, c_os,
    need_mag=True, mem_budget_mb=2048, *, reg_mode=0, reg_param=0.0,
):
    """Exact non-canonical ground-state and magnetic-response opposite-spin (alpha-beta) RI-MP2 densities and Gamma.

    Computes the alpha and beta unrelaxed densities and 3-index Gamma for:
      E_OS = c_os * sum_{i_a, j_b, a_a, b_b} (t_{ij}^{ab})^* (i_a a_a | j_b b_b),
    supporting unregularized (reg_mode=0) and regularized (kappa, sigma^2) denominators.
    Returns (p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
             p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b).
    """
    if reg_mode != 0 and float(reg_param) > 0.0:
        return _mp2_os_ab_response_reg_cpu(
            b0_a, b1_a, b0_b, b1_b, eo_a, ev_a, eo_b, ev_b,
            f1_oo_a, f1_vv_a, f1_oo_b, f1_vv_b, c_os,
            int(reg_mode), float(reg_param), need_mag=need_mag,
        )
    naux, noc_a, nv_a = b0_a.shape
    _, noc_b, nv_b = b0_b.shape
    p0_oo_a = np.zeros((noc_a, noc_a), dtype=float)
    p0_vv_a = np.zeros((nv_a, nv_a), dtype=float)
    gam0_a = np.zeros((naux, noc_a, nv_a), dtype=float)
    p0_oo_b = np.zeros((noc_b, noc_b), dtype=float)
    p0_vv_b = np.zeros((nv_b, nv_b), dtype=float)
    gam0_b = np.zeros((naux, noc_b, nv_b), dtype=float)
    p1_oo_a = np.zeros((3, noc_a, noc_a), dtype=float) if need_mag else None
    p1_vv_a = np.zeros((3, nv_a, nv_a), dtype=float) if need_mag else None
    gam1_a = np.zeros((3, naux, noc_a, nv_a), dtype=float) if need_mag else None
    p1_oo_b = np.zeros((3, noc_b, noc_b), dtype=float) if need_mag else None
    p1_vv_b = np.zeros((3, nv_b, nv_b), dtype=float) if need_mag else None
    gam1_b = np.zeros((3, naux, noc_b, nv_b), dtype=float) if need_mag else None

    w_os = float(c_os)
    if noc_a == 0 or noc_b == 0 or nv_a == 0 or nv_b == 0 or naux == 0 or w_os == 0.0:
        return (
            p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
            p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
        )

    b0_b_flat = np.ascontiguousarray(b0_b.reshape(naux, noc_b * nv_b))
    b1_b_flat = [np.ascontiguousarray(b1_b[x].reshape(naux, noc_b * nv_b)) for x in range(3)] if need_mag else None
    ev_sum = ev_a[:, None] + ev_b[None, :]  # (nv_a, nv_b)
    nvab = nv_a * nv_b
    slice_bytes = max(1, noc_b * nvab * 8)
    full_t0_bytes = noc_a * slice_bytes

    def build_t0_slice(i):
        g0 = (b0_a[:, i, :].T @ b0_b_flat).reshape(nv_a, noc_b, nv_b).transpose(1, 0, 2)
        denom = (eo_a[i] + eo_b)[:, None, None] - ev_sum[None, :, :]
        return g0 / denom

    gam0_b_flat = np.zeros((naux, noc_b * nv_b), dtype=float)

    if full_t0_bytes <= mem_budget_mb * (1 << 20):
        t0 = np.empty((noc_a, noc_b, nv_a, nv_b), dtype=float)
        for i in range(noc_a):
            t0[i] = build_t0_slice(i)
        t0_i_flat = t0.reshape(noc_a, noc_b * nvab)
        p0_oo_a -= w_os * (t0_i_flat @ t0_i_flat.T)
        for i in range(noc_a):
            ti = t0[i]
            am = ti.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
            p0_vv_a += w_os * (am @ am.T)
            bm = ti.reshape(noc_b * nv_a, nv_b)
            p0_vv_b += w_os * (bm.T @ bm)
            jm = ti.reshape(noc_b, nvab)
            p0_oo_b -= w_os * (jm @ jm.T)
            gam0_a[:, i, :] = w_os * (b0_b_flat @ ti.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a))
            gam0_b_flat += w_os * (b0_a[:, i, :] @ am)
        gam0_b[:] = gam0_b_flat.reshape(naux, noc_b, nv_b)

        if need_mag:
            t0_jb_flat = t0.reshape(noc_a, noc_b, nvab)
            for x in range(3):
                f_oo_a = f1_oo_a[x]
                f_vv_a = f1_vv_a[x]
                f_oo_b = f1_oo_b[x]
                f_vv_b = f1_vv_b[x]
                rhs = np.matmul(-f_vv_a, t0)
                rhs += np.matmul(t0, -f_vv_b.T)
                rhs += (f_oo_a.T @ t0_i_flat).reshape(noc_a, noc_b, nv_a, nv_b)
                rhs += np.matmul(f_oo_b.T, t0_jb_flat).reshape(noc_a, noc_b, nv_a, nv_b)
                for i in range(noc_a):
                    g1_i = (
                        (b1_a[x, :, i, :].T @ b0_b_flat) + (b0_a[:, i, :].T @ b1_b_flat[x])
                    ).reshape(nv_a, noc_b, nv_b).transpose(1, 0, 2)
                    denom = (eo_a[i] + eo_b)[:, None, None] - ev_sum[None, :, :]
                    rhs[i] = (rhs[i] + g1_i) / denom
                t1 = rhs
                t1_i_flat = t1.reshape(noc_a, noc_b * nvab)
                m_oo_a = -w_os * (t1_i_flat @ t0_i_flat.T)
                p1_oo_a[x] = m_oo_a - m_oo_a.T
                m_vv_a = np.zeros((nv_a, nv_a), dtype=float)
                m_vv_b = np.zeros((nv_b, nv_b), dtype=float)
                m_oo_b = np.zeros((noc_b, noc_b), dtype=float)
                gam1_b_flat = np.zeros((naux, noc_b * nv_b), dtype=float)
                for i in range(noc_a):
                    ti0, ti1 = t0[i], t1[i]
                    am0 = ti0.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
                    am1 = ti1.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
                    m_vv_a += w_os * (am0 @ am1.T)
                    bm0 = ti0.reshape(noc_b * nv_a, nv_b)
                    bm1 = ti1.reshape(noc_b * nv_a, nv_b)
                    m_vv_b += w_os * (bm0.T @ bm1)
                    jm0 = ti0.reshape(noc_b, nvab)
                    jm1 = ti1.reshape(noc_b, nvab)
                    m_oo_b -= w_os * (jm1 @ jm0.T)
                    t1_jba = ti1.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a)
                    t0_jba = ti0.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a)
                    gam1_a[x, :, i, :] = w_os * (b0_b_flat @ t1_jba - b1_b_flat[x] @ t0_jba)
                    gam1_b_flat += w_os * (b0_a[:, i, :] @ am1 - b1_a[x, :, i, :] @ am0)
                p1_vv_a[x] = m_vv_a - m_vv_a.T
                p1_vv_b[x] = m_vv_b - m_vv_b.T
                p1_oo_b[x] = m_oo_b - m_oo_b.T
                gam1_b[x] = gam1_b_flat.reshape(naux, noc_b, nv_b)
    else:
        # Memory-bounded BLAS tiled path over alpha occupied blocks i0..i1
        bi = max(1, int((mem_budget_mb * (1 << 20)) // (4 * slice_bytes)))
        bi = min(bi, noc_a)
        gam1_b_flat = [np.zeros((naux, noc_b * nv_b), dtype=float) for _ in range(3)] if need_mag else None
        m_oo_a_full = np.zeros((3, noc_a, noc_a), dtype=float) if need_mag else None
        for i0 in range(0, noc_a, bi):
            i1 = min(noc_a, i0 + bi)
            nb = i1 - i0
            t0_blk = np.empty((nb, noc_b, nv_a, nv_b), dtype=float)
            for idx, i in enumerate(range(i0, i1)):
                t0_blk[idx] = build_t0_slice(i)
            t0_blk_flat = t0_blk.reshape(nb, noc_b * nvab)
            for idx, i in enumerate(range(i0, i1)):
                ti = t0_blk[idx]
                am = ti.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
                p0_vv_a += w_os * (am @ am.T)
                bm = ti.reshape(noc_b * nv_a, nv_b)
                p0_vv_b += w_os * (bm.T @ bm)
                jm = ti.reshape(noc_b, nvab)
                p0_oo_b -= w_os * (jm @ jm.T)
                gam0_a[:, i, :] += w_os * (b0_b_flat @ ti.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a))
                gam0_b_flat += w_os * (b0_a[:, i, :] @ am)

            rot_i = np.zeros((3, nb, noc_b * nvab), dtype=float) if need_mag else None
            for l0 in range(0, noc_a, bi):
                l1 = min(noc_a, l0 + bi)
                if l0 == i0 and l1 == i1:
                    t0_l_flat = t0_blk_flat
                else:
                    t0_l = np.empty((l1 - l0, noc_b, nv_a, nv_b), dtype=float)
                    for idx, l in enumerate(range(l0, l1)):
                        t0_l[idx] = build_t0_slice(l)
                    t0_l_flat = t0_l.reshape(l1 - l0, noc_b * nvab)
                p0_oo_a[i0:i1, l0:l1] -= w_os * (t0_blk_flat @ t0_l_flat.T)
                if need_mag:
                    for x in range(3):
                        rot_i[x] += f1_oo_a[x, l0:l1, i0:i1].T @ t0_l_flat

            if not need_mag:
                continue
            t0_blk_jb = t0_blk.reshape(nb, noc_b, nvab)
            t1_blk_all = np.empty((3, nb, noc_b, nv_a, nv_b), dtype=float)
            for x in range(3):
                f_vv_a = f1_vv_a[x]
                f_oo_b = f1_oo_b[x]
                f_vv_b = f1_vv_b[x]
                rhs = rot_i[x].reshape(nb, noc_b, nv_a, nv_b)
                rhs += np.matmul(-f_vv_a, t0_blk)
                rhs += np.matmul(t0_blk, -f_vv_b.T)
                rhs += np.matmul(f_oo_b.T, t0_blk_jb).reshape(nb, noc_b, nv_a, nv_b)
                for idx, i in enumerate(range(i0, i1)):
                    g1_i = (
                        (b1_a[x, :, i, :].T @ b0_b_flat) + (b0_a[:, i, :].T @ b1_b_flat[x])
                    ).reshape(nv_a, noc_b, nv_b).transpose(1, 0, 2)
                    denom = (eo_a[i] + eo_b)[:, None, None] - ev_sum[None, :, :]
                    rhs[idx] = (rhs[idx] + g1_i) / denom
                t1_blk = rhs
                t1_blk_all[x] = t1_blk
                m_vv_a = np.zeros((nv_a, nv_a), dtype=float)
                m_vv_b = np.zeros((nv_b, nv_b), dtype=float)
                m_oo_b = np.zeros((noc_b, noc_b), dtype=float)
                for idx, i in enumerate(range(i0, i1)):
                    ti0, ti1 = t0_blk[idx], t1_blk[idx]
                    am0 = ti0.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
                    am1 = ti1.transpose(1, 0, 2).reshape(nv_a, noc_b * nv_b)
                    m_vv_a += w_os * (am0 @ am1.T)
                    bm0 = ti0.reshape(noc_b * nv_a, nv_b)
                    bm1 = ti1.reshape(noc_b * nv_a, nv_b)
                    m_vv_b += w_os * (bm0.T @ bm1)
                    jm0 = ti0.reshape(noc_b, nvab)
                    jm1 = ti1.reshape(noc_b, nvab)
                    m_oo_b -= w_os * (jm1 @ jm0.T)
                    t1_jba = ti1.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a)
                    t0_jba = ti0.transpose(0, 2, 1).reshape(noc_b * nv_b, nv_a)
                    gam1_a[x, :, i, :] += w_os * (b0_b_flat @ t1_jba - b1_b_flat[x] @ t0_jba)
                    gam1_b_flat[x] += w_os * (b0_a[:, i, :] @ am1 - b1_a[x, :, i, :] @ am0)
                p1_vv_a[x] += m_vv_a - m_vv_a.T
                p1_vv_b[x] += m_vv_b - m_vv_b.T
                p1_oo_b[x] += m_oo_b - m_oo_b.T
            for l0 in range(0, noc_a, bi):
                l1 = min(noc_a, l0 + bi)
                if l0 == i0 and l1 == i1:
                    t0_l_flat = t0_blk_flat
                else:
                    t0_l = np.empty((l1 - l0, noc_b, nv_a, nv_b), dtype=float)
                    for idx, l in enumerate(range(l0, l1)):
                        t0_l[idx] = build_t0_slice(l)
                    t0_l_flat = t0_l.reshape(l1 - l0, noc_b * nvab)
                for x in range(3):
                    m_oo_a_full[x, i0:i1, l0:l1] -= w_os * (t1_blk_all[x].reshape(nb, noc_b * nvab) @ t0_l_flat.T)
        gam0_b[:] = gam0_b_flat.reshape(naux, noc_b, nv_b)
        if need_mag:
            for x in range(3):
                p1_oo_a[x] = m_oo_a_full[x] - m_oo_a_full[x].T
                gam1_b[x] = gam1_b_flat[x].reshape(naux, noc_b, nv_b)

    return (
        p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
        p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
    )


def _drpa_response_uks(
    b0_a, b1_a, b0_b, b1_b, eo_a, ev_a, eo_b, ev_b,
    f1_oo_a, f1_vv_a, f1_oo_b, f1_vv_b, omegas, weights,
    need_mag=True, *, complex_rpa_mode=0, xring_mode=0,
):
    """Exact non-canonical UKS ground-state and magnetic-response RI-dRPA (+ optional AC-SOSEX/AXK) response.

    Total polarizability Pi(iw) = Pi_alpha(iw) + Pi_beta(iw) with spin weight s = 1 per channel (2 * g_r),
    shared screened interaction W_c^(0) = (I + Pi^(0))^-1 - I, and optional LR-AC-SOSEX / LR-AXK exchange rings.
    """
    naux, noc_a, nv_a = b0_a.shape
    _, noc_b, nv_b = b0_b.shape
    p0_oo_a = np.zeros((noc_a, noc_a), dtype=float)
    p0_vv_a = np.zeros((nv_a, nv_a), dtype=float)
    gam0_a = np.zeros((naux, noc_a, nv_a), dtype=float)
    p0_oo_b = np.zeros((noc_b, noc_b), dtype=float)
    p0_vv_b = np.zeros((nv_b, nv_b), dtype=float)
    gam0_b = np.zeros((naux, noc_b, nv_b), dtype=float)
    p1_oo_a = np.zeros((3, noc_a, noc_a), dtype=float) if need_mag else None
    p1_vv_a = np.zeros((3, nv_a, nv_a), dtype=float) if need_mag else None
    gam1_a = np.zeros((3, naux, noc_a, nv_a), dtype=float) if need_mag else None
    p1_oo_b = np.zeros((3, noc_b, noc_b), dtype=float) if need_mag else None
    p1_vv_b = np.zeros((3, nv_b, nv_b), dtype=float) if need_mag else None
    gam1_b = np.zeros((3, naux, noc_b, nv_b), dtype=float) if need_mag else None

    has_a = (noc_a > 0 and nv_a > 0)
    has_b = (noc_b > 0 and nv_b > 0)
    if naux == 0 or (not has_a and not has_b):
        return (
            p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
            p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
        )

    xring_kind = 1 if xring_mode in (1, 11) else (2 if xring_mode in (2, 12) else 0)
    include_p1 = xring_mode in (1, 2)
    if xring_kind != 0 and complex_rpa_mode != 1:
        raise ValueError("xring_mode != 0 requires complex_rpa_mode == 1")

    spins = []
    if has_a:
        nov_a = noc_a * nv_a
        spins.append(dict(
            noc=noc_a, nv=nv_a, nov=nov_a, eo=eo_a, ev=ev_a,
            delta=ev_a[None, :] - eo_a[:, None],
            b0=b0_a, b0_2d=np.ascontiguousarray(b0_a.reshape(naux, nov_a)),
            b1=b1_a, b1_2d=[np.ascontiguousarray(b1_a[x].reshape(naux, nov_a)) for x in range(3)] if need_mag else None,
            f1_oo=f1_oo_a, f1_vv=f1_vv_a,
            p0_oo=p0_oo_a, p0_vv=p0_vv_a, gam0=gam0_a,
            p1_oo=p1_oo_a, p1_vv=p1_vv_a, gam1=gam1_a,
        ))
    if has_b:
        nov_b = noc_b * nv_b
        spins.append(dict(
            noc=noc_b, nv=nv_b, nov=nov_b, eo=eo_b, ev=ev_b,
            delta=ev_b[None, :] - eo_b[:, None],
            b0=b0_b, b0_2d=np.ascontiguousarray(b0_b.reshape(naux, nov_b)),
            b1=b1_b, b1_2d=[np.ascontiguousarray(b1_b[x].reshape(naux, nov_b)) for x in range(3)] if need_mag else None,
            f1_oo=f1_oo_b, f1_vv=f1_vv_b,
            p0_oo=p0_oo_b, p0_vv=p0_vv_b, gam0=gam0_b,
            p1_oo=p1_oo_b, p1_vv=p1_vv_b, gam1=gam1_b,
        ))

    eye_aux = np.eye(naux, dtype=float)
    s_wt = 1.0
    for w, wt in zip(omegas, weights):
        scale = float(wt) / (2.0 * np.pi)
        pi0 = np.zeros((naux, naux), dtype=float)
        st_list = []
        for sp in spins:
            noc, nv, nov = sp["noc"], sp["nv"], sp["nov"]
            delta = sp["delta"]
            denom = delta * delta + w * w
            g_r = delta / denom
            g_i = w / denom
            chi0 = (2.0 * s_wt * g_r).reshape(nov)
            b0_chi = sp["b0_2d"] * chi0[None, :]
            pi0 += b0_chi @ sp["b0_2d"].T
            x_r = sp["b0"] * g_r[None, :, :]
            x_i = sp["b0"] * g_i[None, :, :]
            x_r_2d = x_r.reshape(naux, nov)
            x_i_2d = x_i.reshape(naux, nov)
            x_r_pa_i = x_r.reshape(naux * noc, nv)
            x_i_pa_i = x_i.reshape(naux * noc, nv)
            x_r_i_pa = np.ascontiguousarray(x_r.transpose(1, 0, 2).reshape(noc, naux * nv))
            x_i_i_pa = np.ascontiguousarray(x_i.transpose(1, 0, 2).reshape(noc, naux * nv))
            st_list.append(dict(
                chi0=chi0, g_r=g_r, g_i=g_i, b0_chi=b0_chi,
                x_r_2d=x_r_2d, x_i_2d=x_i_2d,
                x_r_pa_i=x_r_pa_i, x_i_pa_i=x_i_pa_i,
                x_r_i_pa=x_r_i_pa, x_i_i_pa=x_i_i_pa,
                d1_r=[], d1_i=[], chi1_b0=[], psi1=[],
            ))
        pi0 = 0.5 * (pi0 + pi0.T)
        if xring_kind != 0:
            lam, U = np.linalg.eigh(pi0)
            lam = np.maximum(lam, 0.0)
            m0 = (U * (1.0 / (1.0 + lam))[None, :]) @ U.T
            m0 = 0.5 * (m0 + m0.T)
            dm_val = np.array([_dm_jet_scalar(q, xring_kind)[0] for q in lam], dtype=float)
            dM0 = (U * dm_val[None, :]) @ U.T
            dM0 = 0.5 * (dM0 + dM0.T)
        else:
            m0 = np.linalg.inv(eye_aux + pi0)
        wc0 = m0 - eye_aux

        pi1_list = []
        if need_mag:
            for x in range(3):
                pi1 = np.zeros((naux, naux), dtype=float)
                for sp, st in zip(spins, st_list):
                    noc, nv, nov = sp["noc"], sp["nv"], sp["nov"]
                    g_r, g_i = st["g_r"], st["g_i"]
                    f_oo_t = sp["f1_oo"][x].T
                    f_vv_t = sp["f1_vv"][x].T
                    d1_r = (
                        -(st["x_r_pa_i"] @ f_vv_t).reshape(naux, noc, nv)
                        + (f_oo_t @ st["x_r_i_pa"]).reshape(noc, naux, nv).transpose(1, 0, 2)
                    )
                    d1_i = (
                        -(st["x_i_pa_i"] @ f_vv_t).reshape(naux, noc, nv)
                        + (f_oo_t @ st["x_i_i_pa"]).reshape(noc, naux, nv).transpose(1, 0, 2)
                    )
                    chi1_b0 = (-2.0 * s_wt * (g_r[None, :, :] * d1_r - g_i[None, :, :] * d1_i)).reshape(naux, nov)
                    if complex_rpa_mode == 1:
                        psi1 = (g_i[None, :, :] * d1_r + g_r[None, :, :] * d1_i).reshape(naux, nov)
                        t_b1 = sp["b1_2d"][x] @ st["x_i_2d"].T
                        t_psi = sp["b0_2d"] @ psi1.T
                        pi1 += (2.0 * s_wt) * (t_b1 - t_b1.T) + s_wt * (t_psi - t_psi.T)
                        st["psi1"].append(psi1)
                    else:
                        t_b1 = st["b0_chi"] @ sp["b1_2d"][x].T
                        pi1 += (t_b1 - t_b1.T) + (sp["b0_2d"] @ chi1_b0.T)
                    st["d1_r"].append(d1_r)
                    st["d1_i"].append(d1_i)
                    st["chi1_b0"].append(chi1_b0)
                pi1_list.append(0.5 * (pi1 - pi1.T))

        dWc1_list = None
        if xring_kind != 0:
            Z0_tot = np.zeros((naux, naux), dtype=float)
            for sp, st in zip(spins, st_list):
                Z0_tot += _xring_p2_spin_channel(
                    sp["b0"], sp["b1"], sp["b0_2d"], sp["b1_2d"],
                    st["g_r"], st["g_i"], dM0, st["d1_r"], st["d1_i"], st["chi1_b0"],
                    sp["f1_oo"], sp["f1_vv"], s_wt, scale,
                    sp["p0_oo"], sp["p0_vv"], sp["gam0"], sp["p1_oo"], sp["p1_vv"], sp["gam1"],
                    need_mag=need_mag,
                )
            dWc0, dWc1_list = _xring_implicit_dwc(lam, U, Z0_tot, pi1_list, xring_kind, need_mag=need_mag)
            wc0 = wc0 + dWc0

        for sp, st in zip(spins, st_list):
            noc, nv = sp["noc"], sp["nv"]
            chi0 = st["chi0"]
            wc0_b0 = (wc0 @ sp["b0_2d"]).reshape(naux, noc, nv)
            sp["gam0"] += scale * (wc0_b0 * chi0.reshape(1, noc, nv))
            y_r = (wc0 @ st["x_r_2d"]).reshape(naux, noc, nv)
            y_i = (wc0 @ st["x_i_2d"]).reshape(naux, noc, nv)
            y_r_pa_i = y_r.reshape(naux * noc, nv)
            y_i_pa_i = y_i.reshape(naux * noc, nv)
            sp["p0_vv"] += (scale * (-2.0 * s_wt)) * ((y_r_pa_i.T @ st["x_r_pa_i"]) - (y_i_pa_i.T @ st["x_i_pa_i"]))
            y_r_i_pa = np.ascontiguousarray(y_r.transpose(1, 0, 2).reshape(noc, naux * nv))
            y_i_i_pa = np.ascontiguousarray(y_i.transpose(1, 0, 2).reshape(noc, naux * nv))
            sp["p0_oo"] -= (scale * (-2.0 * s_wt)) * ((st["x_r_i_pa"] @ y_r_i_pa.T) - (st["x_i_i_pa"] @ y_i_i_pa.T))

        if not need_mag:
            continue

        for x in range(3):
            wc1 = -(m0 @ pi1_list[x] @ m0)
            wc1 = 0.5 * (wc1 - wc1.T)
            if dWc1_list is not None:
                wc1 = wc1 + dWc1_list[x]
            for sp, st in zip(spins, st_list):
                noc, nv, nov = sp["noc"], sp["nv"], sp["nov"]
                chi0, g_r, g_i = st["chi0"], st["g_r"], st["g_i"]
                if complex_rpa_mode == 1:
                    wb1 = (wc0 @ sp["b1_2d"][x]).reshape(naux, noc, nv)
                    wc1b0 = (wc1 @ sp["b0_2d"]).reshape(naux, noc, nv)
                    wchi1 = (wc0 @ st["chi1_b0"][x]).reshape(naux, noc, nv)
                    wpsi1 = (wc0 @ st["psi1"][x]).reshape(naux, noc, nv)
                    sp["gam1"][x] += scale * (wb1 * chi0.reshape(1, noc, nv) - (2.0 * s_wt * g_i[None, :, :]) * wc1b0 + wchi1)
                    m1_r = g_r[None, :, :] * wb1 - 0.5 * g_i[None, :, :] * wc1b0 + (1.0 / (2.0 * s_wt)) * wchi1
                    m1_i = g_i[None, :, :] * wb1 + 0.5 * g_r[None, :, :] * wc1b0 - wpsi1
                else:
                    g1_term = (wc0 @ sp["b1_2d"][x] - wc1 @ sp["b0_2d"]) * chi0[None, :] + (wc0 @ st["chi1_b0"][x])
                    sp["gam1"][x] += scale * g1_term.reshape(naux, noc, nv)
                    u_r = sp["b1"][x] - st["d1_r"][x]
                    x1_r_2d = (g_r[None, :, :] * u_r + g_i[None, :, :] * st["d1_i"][x]).reshape(naux, nov)
                    x1_i_2d = (g_i[None, :, :] * u_r - g_r[None, :, :] * st["d1_i"][x]).reshape(naux, nov)
                    m1_r = (wc0 @ x1_r_2d - 0.5 * (wc1 @ st["x_r_2d"])).reshape(naux, noc, nv)
                    m1_i = (wc0 @ x1_i_2d - 0.5 * (wc1 @ st["x_i_2d"])).reshape(naux, noc, nv)
                m1_r_pa_i = m1_r.reshape(naux * noc, nv)
                m1_i_pa_i = m1_i.reshape(naux * noc, nv)
                t_vv = (st["x_r_pa_i"].T @ m1_r_pa_i) - (st["x_i_pa_i"].T @ m1_i_pa_i)
                sp["p1_vv"][x] += (scale * (-2.0 * s_wt)) * (t_vv - t_vv.T)
                m1_r_i_pa = m1_r.transpose(1, 0, 2).reshape(noc, naux * nv)
                m1_i_i_pa = m1_i.transpose(1, 0, 2).reshape(noc, naux * nv)
                t_oo = (m1_r_i_pa @ st["x_r_i_pa"].T) - (m1_i_i_pa @ st["x_i_i_pa"].T)
                sp["p1_oo"][x] -= (scale * (-2.0 * s_wt)) * (t_oo - t_oo.T)

    if include_p1:
        for sp in spins:
            r0o, r0v, rg0, r1o, r1v, rg1 = _mp2_response_unreg(
                sp["b0"], sp["b1"], sp["eo"], sp["ev"], sp["f1_oo"], sp["f1_vv"],
                -0.5, 0.5, need_mag=need_mag,
            )
            sp["p0_oo"] += r0o
            sp["p0_vv"] += r0v
            sp["gam0"] += rg0
            if need_mag:
                sp["p1_oo"] += r1o
                sp["p1_vv"] += r1v
                sp["gam1"] += rg1

    return (
        p0_oo_a, p0_vv_a, gam0_a, p0_oo_b, p0_vv_b, gam0_b,
        p1_oo_a, p1_vv_a, gam1_a, p1_oo_b, p1_vv_b, gam1_b,
    )


def _accumulate_gamma_lagrangian(
    fit, co, co_act, c_core, cv, c1, gam0, gam1,
    l0_ai, l1_ai, l0_ic, l1_ic, chunk_virt=128,
):
    """Add 3-index amplitude contraction L^Gamma_{aI} and L^Gamma_{ic} (0th & optional 1st order) for one spin."""
    nocc = co.shape[1]
    ncore = c_core.shape[1]
    noc = co_act.shape[1]
    nv = cv.shape[1]
    naux = fit.naux
    if naux == 0 or noc == 0 or nv == 0:
        return
    need_mag = (c1 is not None and gam1 is not None)
    can_gpu_gam = (
        _use_gpu_corr() and hasattr(fit, "gamma_lagrangian_nmr")
        and getattr(fit, "fit_method", "dense") == "dense"
        and not getattr(fit, "direct", False) and not getattr(fit, "work_host", False)
    )
    if can_gpu_gam:
        if need_mag and c1.shape == (3, fit.nao, fit.nao):
            dl0_ai, dl1_ai, dl0_ic, dl1_ic = fit.gamma_lagrangian_nmr(co, co_act, c_core, cv, c1, gam0, gam1)
            l0_ai += dl0_ai
            l1_ai += dl1_ai
            if ncore > 0:
                l0_ic += dl0_ic
                l1_ic += dl1_ic
            return
        if (not need_mag) and _fn_accepts_kwarg(fit.gamma_lagrangian_nmr, "need_mag"):
            dl0_ai, _, dl0_ic, _ = fit.gamma_lagrangian_nmr(
                co, co_act, c_core, cv, None, gam0, None, need_mag=False,
            )
            l0_ai += dl0_ai
            if ncore > 0:
                l0_ic += dl0_ic
            return
    c1_o = c1[:, :, :nocc] if need_mag else None
    c1_act = c1[:, :, ncore:nocc] if need_mag else None
    c1_c = c1[:, :, :ncore] if need_mag else None
    c1_v = c1[:, :, nocc:] if need_mag else None

    # 1) Y_{aI} = sum_{P, j} B_{P, j I} Gamma^*_{P, j a}  (subtracted from L^Gamma_{aI})
    b0_oo, b1_oo = _build_b0_b1(fit, co_act, co, c1_act, c1_o)
    g0_pj_a = gam0.reshape(naux * noc, nv)
    b0_pj_I = b0_oo.reshape(naux * noc, nocc)
    l0_ai -= g0_pj_a.T @ b0_pj_I
    if need_mag:
        for x in range(3):
            g1_pj_a = gam1[x].reshape(naux * noc, nv)
            b1_pj_I = b1_oo[x].reshape(naux * noc, nocc)
            l1_ai[x] -= (g0_pj_a.T @ b1_pj_I) - (g1_pj_a.T @ b0_pj_I)

    # 2) X_{a i} = sum_{P, b} B_{P, a b} Gamma^*_{P, i b}  (added to L^Gamma_{a, ncore:nocc}; chunked over a)
    g0_i_pb = gam0.transpose(1, 0, 2).reshape(noc, naux * nv)
    g1_i_pb = [gam1[x].transpose(1, 0, 2).reshape(noc, naux * nv) for x in range(3)] if need_mag else None
    for a0 in range(0, nv, chunk_virt):
        a1 = min(nv, a0 + chunk_virt)
        nb = a1 - a0
        b0_ab, b1_ab = _build_b0_b1(
            fit, cv[:, a0:a1], cv,
            c1_v[:, :, a0:a1] if need_mag else None,
            c1_v if need_mag else None,
        )
        b0_a_pb = b0_ab.transpose(1, 0, 2).reshape(nb, naux * nv)
        l0_ai[a0:a1, ncore:nocc] += b0_a_pb @ g0_i_pb.T
        if need_mag:
            for x in range(3):
                b1_a_pb = b1_ab[x].transpose(1, 0, 2).reshape(nb, naux * nv)
                l1_ai[x, a0:a1, ncore:nocc] += (b1_a_pb @ g0_i_pb.T) - (b0_a_pb @ g1_i_pb[x].T)

    # 3) Core-active L^Gamma_{i c} = -sum_{P, b} B^*_{P, c b} Gamma_{P, i b}
    if ncore > 0:
        b0_cb, b1_cb = _build_b0_b1(fit, c_core, cv, c1_c, c1_v)
        b0_c_pb = b0_cb.transpose(1, 0, 2).reshape(ncore, naux * nv)
        l0_ic -= g0_i_pb @ b0_c_pb.T
        if need_mag:
            for x in range(3):
                b1_c_pb = b1_cb[x].transpose(1, 0, 2).reshape(ncore, naux * nv)
                l1_ic[x] -= (g1_i_pb[x] @ b0_c_pb.T) - (g0_i_pb @ b1_c_pb.T)


def _validate_tenxc_uks(tx, *, current_response=False):
    if not hasattr(tx, "mo_coeff"):
        raise RuntimeError("Run TenXC.kernel() before correlated UKS NMR / hyperfine / 1-RDM")
    if getattr(tx, "restricted_open", False):
        raise NotImplementedError("Analytic correlated UKS TenXC requires unrestricted (UKS) orbitals, not ROKS")
    if abs(float(tx.a_lr_scf) - 1.0) > 1e-12:
        raise NotImplementedError("Analytic correlated UKS TenXC requires a_lr_scf == 1.0")
    if abs(float(tx.a_sr) - float(tx.a_sr_scf)) > 1e-12:
        raise NotImplementedError("Analytic correlated UKS TenXC requires a_sr == a_sr_scf")
    if getattr(tx, "corr_orbitals", "scf") != "scf":
        raise NotImplementedError("Analytic correlated UKS TenXC currently requires corr_orbitals == 'scf'")
    _resolve_xring_mode(tx)
    if tx.sr_mp2_mode != "sr_cross":
        raise NotImplementedError("Analytic correlated UKS TenXC currently requires sr_mp2_mode == 'sr_cross'")
    if float(getattr(tx, "vv10_scale", 0.0)) != 0.0:
        raise NotImplementedError("Analytic correlated UKS TenXC does not yet include VV10 response")
    if getattr(tx, "neural_xc_hook", None) is not None:
        raise NotImplementedError("Analytic correlated UKS TenXC does not yet include neural_xc_hook response")
    if current_response:
        raise NotImplementedError(
            "current_response=True is not yet combined with correlated UKS Z-vector response; "
            "use current_response=False (recommended for correlated TenXC) or correlated=False for c-TenXC-GKS"
        )


def _unpack_uks_orbitals(tx, frozen_core=None):
    """Extract canonical alpha/beta orbitals, energies, frozen-core slices, and AO densities from TenXC."""
    mol = tx.mol
    nao = mol.nao
    mc = tx.mo_coeff
    is_pair = (isinstance(mc, (tuple, list)) and len(mc) == 2) or (isinstance(mc, np.ndarray) and mc.ndim == 3)
    if is_pair:
        ca = np.asarray(mc[0], dtype=float)
        cb = np.asarray(mc[1], dtype=float)
        ea = np.asarray(tx.mo_energy[0], dtype=float)
        eb = np.asarray(tx.mo_energy[1], dtype=float)
        occa = np.asarray(tx.mo_occ[0], dtype=float)
        occb = np.asarray(tx.mo_occ[1], dtype=float)
        na = int(np.count_nonzero(occa > 0))
        nb = int(np.count_nonzero(occb > 0))
    else:
        ca = np.asarray(mc, dtype=float)
        cb = ca.copy()
        ea = np.asarray(tx.mo_energy, dtype=float)
        eb = ea.copy()
        occ = np.asarray(tx.mo_occ, dtype=float)
        if mol.nelectron == 1:
            na, nb = 1, 0
        else:
            na = nb = int(np.count_nonzero(occ > 0))

    ncore = _resolve_ncore(tx, frozen_core)
    ncore_a = min(ncore, na)
    ncore_b = min(ncore, nb)
    nmo_a, nmo_b = ca.shape[1], cb.shape[1]
    nv_a, nv_b = nmo_a - na, nmo_b - nb
    noc_a, noc_b = na - ncore_a, nb - ncore_b

    co_a, cv_a = ca[:, :na], ca[:, na:]
    co_b, cv_b = cb[:, :nb], cb[:, nb:]
    dm0_a = co_a @ co_a.T if na > 0 else np.zeros((nao, nao), dtype=float)
    dm0_b = co_b @ co_b.T if nb > 0 else np.zeros((nao, nao), dtype=float)

    return dict(
        nao=nao,
        C=(ca, cb), e=(ea, eb),
        nocc=(na, nb), nv=(nv_a, nv_b), ncore=(ncore_a, ncore_b), noc=(noc_a, noc_b),
        Co=(co_a, co_b), Cv=(cv_a, cv_b),
        Co_act=(ca[:, ncore_a:na], cb[:, ncore_b:nb]),
        C_core=(ca[:, :ncore_a], cb[:, :ncore_b]),
        eo=(ea[:na], eb[:nb]), ev=(ea[na:], eb[nb:]),
        eo_act=(ea[ncore_a:na], eb[ncore_b:nb]),
        e_core=(ea[:ncore_a], eb[:ncore_b]),
        dm0=(dm0_a, dm0_b),
    )


def _solve_uks_correlation_and_real_zvec(
    tx, orb, *, c1_s=None, f1_cal_s=None,
    tol=1e-8, max_cycle=60, verbose=False,
    include_drpa=True, include_sr_mp2=True,
    reg_kind=0, reg_param=0.0, complex_rpa_mode=0, xring_mode=0,
    response_gpus=None, max_tile_mb=0,
    env_state=None, chunk_virt=128,
):
    """Shared UKS post-SCF correlation amplitude/response engine + spin-coupled UKS real Z-vector.

    When c1_s and f1_cal_s are None, evaluates only ground-state quantities (P0, Gamma0, L0, real Z-vector)
    for fast correlated_rdm1_uks / correlated_hyperfine_coupling. When provided, simultaneously builds
    first-order magnetic correlation densities (P1, Gamma1, L1) for giao_shielding_correlated_uks.
    Uses native GPU kernels (drpa_nmr_response_uks, mp2_os_ab_nmr_response, mp2_nmr_response,
    gamma_lagrangian_nmr, fxc_set_ref_uks/fxc_apply_uks) whenever LOUPDFT_NMR_GPU_CORR != 0.
    """
    from .tenxc import imaginary_freq_quadrature, prune_auxmol_lr

    need_mag = (c1_s is not None and f1_cal_s is not None)
    timings = {}
    mol = tx.mol
    nao = orb["nao"]
    fit_j = tx.fit_j
    fit_lr = tx.fit_lr
    omega = float(tx.omega)
    a_sr = float(tx.a_sr_scf)
    w_klr = float(tx.a_lr_scf) - a_sr
    xc_kind = tx.sr_kind
    x_scale = 1.0 - a_sr
    c_scale = 0.0 if mol.nelectron == 1 else float(tx.c_sr_scale)

    na, nb = orb["nocc"]
    nv_a, nv_b = orb["nv"]
    ncore_a, ncore_b = orb["ncore"]
    noc_a, noc_b = orb["noc"]
    Co_a, Co_b = orb["Co"]
    Cv_a, Cv_b = orb["Cv"]
    Co_act_a, Co_act_b = orb["Co_act"]
    C_core_a, C_core_b = orb["C_core"]
    eo_a, eo_b = orb["eo"]
    ev_a, ev_b = orb["ev"]
    eo_act_a, eo_act_b = orb["eo_act"]
    e_core_a, e_core_b = orb["e_core"]
    dm0_a, dm0_b = orb["dm0"]
    dm0_tot = dm0_a + dm0_b
    dm0_norm = max(float(np.linalg.norm(dm0_tot)), 1.0)

    solvent = getattr(tx, "solvent", None)
    embedding = getattr(tx, "embedding", None)
    if solvent is not None and getattr(solvent, "_engine", None) is None:
        solvent.bind(tx)
    if embedding is not None and getattr(embedding, "_engine", None) is None:
        embedding.bind(tx)
    emb_has_polarizer = (embedding is not None and getattr(embedding, "polarizer", None) is not None)
    emb_has_pe = (embedding is not None and not emb_has_polarizer
                  and getattr(embedding, "polarizabilities", None) is not None)
    has_env_resp = (solvent is not None) or emb_has_pe or emb_has_polarizer
    owns_env_restore = (env_state is None) and has_env_resp

    if env_state is not None:
        v_solv_0, v_emb_0 = env_state
    else:
        v_solv_0 = v_emb_0 = None
        if solvent is not None:
            _, v_s0 = solvent.energy_vmat(dm0_tot, is_final=True)
            v_solv_0 = np.asarray(v_s0, dtype=float)
        if embedding is not None:
            _, v_e0 = embedding.energy_vmat(dm0_tot, is_final=True)
            v_emb_0 = np.asarray(v_e0, dtype=float)

    c1_a = c1_s[0] if need_mag else None
    c1_b = c1_s[1] if need_mag else None
    c1_act_a = c1_a[:, :, ncore_a:na] if need_mag else None
    c1_act_b = c1_b[:, :, ncore_b:nb] if need_mag else None
    c1_v_a = c1_a[:, :, na:] if need_mag else None
    c1_v_b = c1_b[:, :, nb:] if need_mag else None
    f1_oo_act_a = f1_cal_s[0][:, ncore_a:na, ncore_a:na] if need_mag else None
    f1_oo_act_b = f1_cal_s[1][:, ncore_b:nb, ncore_b:nb] if need_mag else None
    f1_vv_a = f1_cal_s[0][:, na:, na:] if need_mag else None
    f1_vv_b = f1_cal_s[1][:, nb:, nb:] if need_mag else None

    def _call_os_ab(fit, b0a, b1a, b0b, b1b, w_os):
        if _use_gpu_corr() and hasattr(fit, "mp2_os_ab_nmr_response"):
            return fit.mp2_os_ab_nmr_response(
                b0a, b1a, eo_act_a, ev_a, f1_oo_act_a, f1_vv_a,
                b0b, b1b, eo_act_b, ev_b, f1_oo_act_b, f1_vv_b, w_os,
                reg_mode=reg_kind, reg_param=reg_param, need_mag=need_mag, max_tile_mb=max_tile_mb,
            )
        return _mp2_os_ab_response(
            b0a, b1a, b0b, b1b, eo_act_a, ev_a, eo_act_b, ev_b,
            f1_oo_act_a, f1_vv_a, f1_oo_act_b, f1_vv_b, w_os,
            need_mag=need_mag, reg_mode=reg_kind, reg_param=reg_param,
        )

    def _call_ss(fit, b0s, b1s, eos, evs, f1oo, f1vv, w_ss):
        if (_use_gpu_corr() and hasattr(fit, "mp2_nmr_response")
                and _fn_accepts_kwarg(fit.mp2_nmr_response, "reg_mode")):
            return fit.mp2_nmr_response(
                b0s, b1s, eos, evs, f1oo, f1vv, 0.0, 0.5 * float(w_ss),
                max_tile_mb=max_tile_mb, reg_mode=reg_kind, reg_param=reg_param, need_mag=need_mag,
            )
        return _mp2_ss_response(
            b0s, b1s, eos, evs, f1oo, f1vv, w_ss,
            need_mag=need_mag, reg_mode=reg_kind, reg_param=reg_param,
        )

    try:
        # ---- Correlation densities P^(2)(0/1) & 3-index Gamma^(0/1) ----
        t0 = time.perf_counter()
        p0_oo_a = np.zeros((noc_a, noc_a), dtype=float)
        p0_vv_a = np.zeros((nv_a, nv_a), dtype=float)
        p0_oo_b = np.zeros((noc_b, noc_b), dtype=float)
        p0_vv_b = np.zeros((nv_b, nv_b), dtype=float)
        l0_ai_a = np.zeros((nv_a, na), dtype=float)
        l0_ai_b = np.zeros((nv_b, nb), dtype=float)
        l0_ic_a = np.zeros((noc_a, ncore_a), dtype=float)
        l0_ic_b = np.zeros((noc_b, ncore_b), dtype=float)

        p1_oo_a = np.zeros((3, noc_a, noc_a), dtype=float) if need_mag else None
        p1_vv_a = np.zeros((3, nv_a, nv_a), dtype=float) if need_mag else None
        p1_oo_b = np.zeros((3, noc_b, noc_b), dtype=float) if need_mag else None
        p1_vv_b = np.zeros((3, nv_b, nv_b), dtype=float) if need_mag else None
        l1_ai_a = np.zeros((3, nv_a, na), dtype=float) if need_mag else None
        l1_ai_b = np.zeros((3, nv_b, nb), dtype=float) if need_mag else None
        l1_ic_a = np.zeros((3, noc_a, ncore_a), dtype=float) if need_mag else None
        l1_ic_b = np.zeros((3, noc_b, ncore_b), dtype=float) if need_mag else None

        has_active = (noc_a > 0 and nv_a > 0) or (noc_b > 0 and nv_b > 0)
        c_os = float(tx.c_sr_os) if (include_sr_mp2 and mol.nelectron > 1) else 0.0
        c_ss = float(tx.c_sr_ss) if (include_sr_mp2 and mol.nelectron > 1) else 0.0
        do_os = (c_os != 0.0) and (noc_a > 0 and nv_a > 0 and noc_b > 0 and nv_b > 0)
        do_ss_a = (c_ss != 0.0) and (noc_a >= 2 and nv_a > 0)
        do_ss_b = (c_ss != 0.0) and (noc_b >= 2 and nv_b > 0)
        do_mp2 = do_os or do_ss_a or do_ss_b
        do_drpa = include_drpa and has_active
        df_corr_t = 0.0

        # 2a) Full-range SR-OS/SS-MP2 (+c_os, +c_ss on fit_corr_full)
        if do_mp2:
            fit_corr_full = None
            try:
                if tx.auxmol_corr is not None:
                    from .gto import DensityFit
                    t_cf = time.perf_counter()
                    fit_corr_full = DensityFit(
                        mol, tx.auxmol_corr, fit_method="dense", gpus=tx._fit_gpus,
                        omega=0.0, grid_gib=0.0, _require_stored=True,
                    )
                    df_corr_t += time.perf_counter() - t_cf
                else:
                    fit_corr_full = fit_j
                naux_f = fit_corr_full.naux
                b0_fa, b1_fa = _build_b0_b1(fit_corr_full, Co_act_a, Cv_a, c1_act_a, c1_v_a)
                b0_fb, b1_fb = _build_b0_b1(fit_corr_full, Co_act_b, Cv_b, c1_act_b, c1_v_b)
                g0_fa = np.zeros((naux_f, noc_a, nv_a), dtype=float)
                g0_fb = np.zeros((naux_f, noc_b, nv_b), dtype=float)
                g1_fa = np.zeros((3, naux_f, noc_a, nv_a), dtype=float) if need_mag else None
                g1_fb = np.zeros((3, naux_f, noc_b, nv_b), dtype=float) if need_mag else None

                if do_os:
                    (
                        p0oa, p0va, g0a, p0ob, p0vb, g0b,
                        p1oa, p1va, g1a, p1ob, p1vb, g1b,
                    ) = _call_os_ab(fit_corr_full, b0_fa, b1_fa, b0_fb, b1_fb, c_os)
                    p0_oo_a += p0oa; p0_vv_a += p0va; g0_fa += g0a
                    p0_oo_b += p0ob; p0_vv_b += p0vb; g0_fb += g0b
                    if need_mag:
                        p1_oo_a += p1oa; p1_vv_a += p1va; g1_fa += g1a
                        p1_oo_b += p1ob; p1_vv_b += p1vb; g1_fb += g1b
                if do_ss_a:
                    p0oa, p0va, g0a, p1oa, p1va, g1a = _call_ss(
                        fit_corr_full, b0_fa, b1_fa, eo_act_a, ev_a, f1_oo_act_a, f1_vv_a, c_ss,
                    )
                    p0_oo_a += p0oa; p0_vv_a += p0va; g0_fa += g0a
                    if need_mag:
                        p1_oo_a += p1oa; p1_vv_a += p1va; g1_fa += g1a
                if do_ss_b:
                    p0ob, p0vb, g0b, p1ob, p1vb, g1b = _call_ss(
                        fit_corr_full, b0_fb, b1_fb, eo_act_b, ev_b, f1_oo_act_b, f1_vv_b, c_ss,
                    )
                    p0_oo_b += p0ob; p0_vv_b += p0vb; g0_fb += g0b
                    if need_mag:
                        p1_oo_b += p1ob; p1_vv_b += p1vb; g1_fb += g1b

                _accumulate_gamma_lagrangian(
                    fit_corr_full, Co_a, Co_act_a, C_core_a, Cv_a, c1_a, g0_fa, g1_fa,
                    l0_ai_a, l1_ai_a, l0_ic_a, l1_ic_a, chunk_virt=chunk_virt,
                )
                _accumulate_gamma_lagrangian(
                    fit_corr_full, Co_b, Co_act_b, C_core_b, Cv_b, c1_b, g0_fb, g1_fb,
                    l0_ai_b, l1_ai_b, l0_ic_b, l1_ic_b, chunk_virt=chunk_virt,
                )
                del b0_fa, b1_fa, b0_fb, b1_fb, g0_fa, g0_fb, g1_fa, g1_fb
            finally:
                if tx.auxmol_corr is not None and fit_corr_full is not None:
                    from ._lib import release_cached_devices
                    if hasattr(fit_corr_full, "close"):
                        fit_corr_full.close()
                    del fit_corr_full
                    release_cached_devices()

        # 2b) Long-range dRPA (+ optional AC-SOSEX/AXK) and LR-OS/SS-MP2 (-c_os, -c_ss) on fit_corr_lr
        if do_drpa or do_mp2:
            fit_corr_lr = None
            try:
                if tx.auxmol_corr is not None:
                    from .gto import DensityFit
                    t_cf = time.perf_counter()
                    aux_corr_lr = prune_auxmol_lr(tx.auxmol_corr, omega, tx.lr_prune)
                    fit_corr_lr = DensityFit(
                        mol, aux_corr_lr, fit_method="dense", gpus=tx._fit_gpus,
                        omega=omega, lindep=tx.lindep_lr, grid_gib=0.0,
                        compress=tx.lr_compress, _require_stored=True,
                    )
                    df_corr_t += time.perf_counter() - t_cf
                else:
                    fit_corr_lr = fit_lr
                naux_l = fit_corr_lr.naux
                b0_la, b1_la = _build_b0_b1(fit_corr_lr, Co_act_a, Cv_a, c1_act_a, c1_v_a)
                b0_lb, b1_lb = _build_b0_b1(fit_corr_lr, Co_act_b, Cv_b, c1_act_b, c1_v_b)
                g0_la = np.zeros((naux_l, noc_a, nv_a), dtype=float)
                g0_lb = np.zeros((naux_l, noc_b, nv_b), dtype=float)
                g1_la = np.zeros((3, naux_l, noc_a, nv_a), dtype=float) if need_mag else None
                g1_lb = np.zeros((3, naux_l, noc_b, nv_b), dtype=float) if need_mag else None

                if do_drpa:
                    gaps_min, gaps_max = [], []
                    if noc_a > 0 and nv_a > 0:
                        gaps_min.append(float(ev_a[0] - eo_act_a[-1]))
                        gaps_max.append(float(ev_a[-1] - eo_act_a[0]))
                    if noc_b > 0 and nv_b > 0:
                        gaps_min.append(float(ev_b[0] - eo_act_b[-1]))
                        gaps_max.append(float(ev_b[-1] - eo_act_b[0]))
                    dmin, dmax = min(gaps_min), max(gaps_max)
                    omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
                    if _use_gpu_corr() and hasattr(fit_corr_lr, "drpa_nmr_response_uks"):
                        (
                            p0oa, p0va, g0a, p0ob, p0vb, g0b,
                            p1oa, p1va, g1a, p1ob, p1vb, g1b,
                        ) = fit_corr_lr.drpa_nmr_response_uks(
                            b0_la, b1_la, eo_act_a, ev_a, f1_oo_act_a, f1_vv_a,
                            b0_lb, b1_lb, eo_act_b, ev_b, f1_oo_act_b, f1_vv_b, omegas, weights,
                            complex_rpa_mode=complex_rpa_mode, xring_mode=xring_mode,
                            need_mag=need_mag, max_tile_mb=max_tile_mb, response_gpus=response_gpus,
                        )
                    else:
                        (
                            p0oa, p0va, g0a, p0ob, p0vb, g0b,
                            p1oa, p1va, g1a, p1ob, p1vb, g1b,
                        ) = _drpa_response_uks(
                            b0_la, b1_la, b0_lb, b1_lb, eo_act_a, ev_a, eo_act_b, ev_b,
                            f1_oo_act_a, f1_vv_a, f1_oo_act_b, f1_vv_b, omegas, weights,
                            need_mag=need_mag, complex_rpa_mode=complex_rpa_mode, xring_mode=xring_mode,
                        )
                    p0_oo_a += p0oa; p0_vv_a += p0va; g0_la += g0a
                    p0_oo_b += p0ob; p0_vv_b += p0vb; g0_lb += g0b
                    if need_mag:
                        p1_oo_a += p1oa; p1_vv_a += p1va; g1_la += g1a
                        p1_oo_b += p1ob; p1_vv_b += p1vb; g1_lb += g1b

                if do_os:
                    (
                        p0oa, p0va, g0a, p0ob, p0vb, g0b,
                        p1oa, p1va, g1a, p1ob, p1vb, g1b,
                    ) = _call_os_ab(fit_corr_lr, b0_la, b1_la, b0_lb, b1_lb, -c_os)
                    p0_oo_a += p0oa; p0_vv_a += p0va; g0_la += g0a
                    p0_oo_b += p0ob; p0_vv_b += p0vb; g0_lb += g0b
                    if need_mag:
                        p1_oo_a += p1oa; p1_vv_a += p1va; g1_la += g1a
                        p1_oo_b += p1ob; p1_vv_b += p1vb; g1_lb += g1b
                if do_ss_a:
                    p0oa, p0va, g0a, p1oa, p1va, g1a = _call_ss(
                        fit_corr_lr, b0_la, b1_la, eo_act_a, ev_a, f1_oo_act_a, f1_vv_a, -c_ss,
                    )
                    p0_oo_a += p0oa; p0_vv_a += p0va; g0_la += g0a
                    if need_mag:
                        p1_oo_a += p1oa; p1_vv_a += p1va; g1_la += g1a
                if do_ss_b:
                    p0ob, p0vb, g0b, p1ob, p1vb, g1b = _call_ss(
                        fit_corr_lr, b0_lb, b1_lb, eo_act_b, ev_b, f1_oo_act_b, f1_vv_b, -c_ss,
                    )
                    p0_oo_b += p0ob; p0_vv_b += p0vb; g0_lb += g0b
                    if need_mag:
                        p1_oo_b += p1ob; p1_vv_b += p1vb; g1_lb += g1b

                _accumulate_gamma_lagrangian(
                    fit_corr_lr, Co_a, Co_act_a, C_core_a, Cv_a, c1_a, g0_la, g1_la,
                    l0_ai_a, l1_ai_a, l0_ic_a, l1_ic_a, chunk_virt=chunk_virt,
                )
                _accumulate_gamma_lagrangian(
                    fit_corr_lr, Co_b, Co_act_b, C_core_b, Cv_b, c1_b, g0_lb, g1_lb,
                    l0_ai_b, l1_ai_b, l0_ic_b, l1_ic_b, chunk_virt=chunk_virt,
                )
                del b0_la, b1_la, b0_lb, b1_lb, g0_la, g0_lb, g1_la, g1_lb
            finally:
                if tx.auxmol_corr is not None and fit_corr_lr is not None:
                    from ._lib import release_cached_devices
                    if hasattr(fit_corr_lr, "close"):
                        fit_corr_lr.close()
                    del fit_corr_lr
                    release_cached_devices()

        if tx.auxmol_corr is not None:
            timings["df_corr_build"] = df_corr_t
        timings["corr_amplitudes"] = time.perf_counter() - t0 - df_corr_t

        # ---- Ground-state UKS Spin-Coupled Real Z-Vector (0th-order orbital relaxation) ----
        t0 = time.perf_counter()
        z0_ca_a = -l0_ic_a / (eo_act_a[:, None] - e_core_a[None, :]) if (ncore_a > 0 and noc_a > 0) else np.zeros((noc_a, ncore_a), dtype=float)
        z0_ca_b = -l0_ic_b / (eo_act_b[:, None] - e_core_b[None, :]) if (ncore_b > 0 and noc_b > 0) else np.zeros((noc_b, ncore_b), dtype=float)

        d_unrel_a = (Co_act_a @ p0_oo_a @ Co_act_a.T if noc_a > 0 else 0.0) + (Cv_a @ p0_vv_a @ Cv_a.T if nv_a > 0 else 0.0)
        if not isinstance(d_unrel_a, np.ndarray):
            d_unrel_a = np.zeros((nao, nao), dtype=float)
        if ncore_a > 0 and noc_a > 0:
            d_ca = Co_act_a @ z0_ca_a @ C_core_a.T
            d_unrel_a = d_unrel_a + d_ca + d_ca.T

        d_unrel_b = (Co_act_b @ p0_oo_b @ Co_act_b.T if noc_b > 0 else 0.0) + (Cv_b @ p0_vv_b @ Cv_b.T if nv_b > 0 else 0.0)
        if not isinstance(d_unrel_b, np.ndarray):
            d_unrel_b = np.zeros((nao, nao), dtype=float)
        if ncore_b > 0 and noc_b > 0:
            d_ca = Co_act_b @ z0_ca_b @ C_core_b.T
            d_unrel_b = d_unrel_b + d_ca + d_ca.T

        k_chunk = max(16, min(max(na, nb, 1), 64))
        fit_j.set_k_single(False)
        fit_lr.set_k_single(False)

        use_gpu_fxc_uks = (
            _use_gpu_corr() and hasattr(fit_j, "fxc_set_ref_uks") and hasattr(fit_j, "fxc_apply_uks")
        )
        if use_gpu_fxc_uks and (x_scale != 0.0 or c_scale != 0.0):
            fit_j.fxc_set_ref_uks(Co_a, Co_b)

        def fxc_apply_sym_uks(ma, mb):
            if x_scale == 0.0 and c_scale == 0.0:
                z = np.zeros((nao, nao), dtype=float)
                return z, z.copy()
            norm = max(float(np.linalg.norm(ma)), float(np.linalg.norm(mb)))
            if norm < 1e-30:
                z = np.zeros((nao, nao), dtype=float)
                return z, z.copy()
            if use_gpu_fxc_uks:
                h = 1.0e-6 / norm
                return fit_j.fxc_apply_uks(
                    kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega,
                    dma_delta=ma, dmb_delta=mb, h=h, proj_right=False,
                )

            def _fd(h0):
                h = h0 / norm
                _, _, vap, vbp = fit_j.vxc_uks_rs(dm0_a + h * ma, dm0_b + h * mb, xc_kind, x_scale, c_scale, omega=omega)
                _, _, vam, vbm = fit_j.vxc_uks_rs(dm0_a - h * ma, dm0_b - h * mb, xc_kind, x_scale, c_scale, omega=omega)
                return (vap - vam) / (2.0 * h), (vbp - vbm) / (2.0 * h)

            h0 = 5.0e-6
            va_prev, vb_prev = _fd(h0)
            while h0 > 5.0e-9:
                h_next = 0.25 * h0
                va_cur, vb_cur = _fd(h_next)
                diff = max(float(np.max(np.abs(va_prev - va_cur))), float(np.max(np.abs(vb_prev - vb_cur))))
                if diff <= 1.0e-7:
                    return va_prev, vb_prev
                h0 = h_next
                va_prev, vb_prev = va_cur, vb_cur
            return va_prev, vb_prev

        def fxc_apply_ov_right_uks(cva_z, cvb_z):
            if x_scale == 0.0 and c_scale == 0.0:
                return np.zeros((nao, na), dtype=float), np.zeros((nao, nb), dtype=float)
            dza_raw = cva_z if cva_z is not None else np.zeros((nao, na), dtype=float)
            dzb_raw = cvb_z if cvb_z is not None else np.zeros((nao, nb), dtype=float)
            norm = max(float(np.linalg.norm(dza_raw)), float(np.linalg.norm(dzb_raw)))
            if norm < 1e-30:
                return np.zeros((nao, na), dtype=float), np.zeros((nao, nb), dtype=float)
            if use_gpu_fxc_uks:
                h = 1.0e-6 / norm
                return fit_j.fxc_apply_uks(
                    kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega,
                    dxa=dza_raw, dya=Co_a, dxb=dzb_raw, dyb=Co_b, h=h, proj_right=True,
                )
            h = 5.0e-6 / norm
            dza = h * dza_raw
            dzb = h * dzb_raw
            _, _, vap, vbp = fit_j.vxc_uks_rs(
                None, None, xc_kind, x_scale, c_scale, factors_a=Co_a + dza, factors_b=Co_b + dzb, omega=omega,
            )
            _, _, vam, vbm = fit_j.vxc_uks_rs(
                None, None, xc_kind, x_scale, c_scale, factors_a=Co_a - dza, factors_b=Co_b - dzb, omega=omega,
            )
            return ((vap - vam) / (2.0 * h)) @ Co_a, ((vbp - vbm) / (2.0 * h)) @ Co_b

        def env_apply_sym(mat_tot):
            """Linear response d(V_solv + V_emb)/dD [mat_tot] for a real symmetric total AO density perturbation."""
            if not has_env_resp:
                return 0.0
            norm = float(np.linalg.norm(mat_tot))
            if norm < 1e-18:
                return np.zeros_like(mat_tot)
            out = np.zeros_like(mat_tot)
            if solvent is not None:
                s = dm0_norm / norm
                _, vp = solvent.energy_vmat(dm0_tot + s * mat_tot, is_final=False)
                out += (np.asarray(vp, dtype=float) - v_solv_0) / s
            if emb_has_pe:
                s = dm0_norm / norm
                _, vp = embedding.energy_vmat(dm0_tot + s * mat_tot, is_final=False)
                out += (np.asarray(vp, dtype=float) - v_emb_0) / s
            elif emb_has_polarizer:
                h = 1.0e-6 / max(norm, 1.0)
                _, vp = embedding.energy_vmat(dm0_tot + h * mat_tot, is_final=False)
                _, vm = embedding.energy_vmat(dm0_tot - h * mat_tot, is_final=False)
                out += (np.asarray(vp, dtype=float) - np.asarray(vm, dtype=float)) / (2.0 * h)
            return 0.5 * (out + out.T)

        def h0_sym_uks(ma, mb):
            m_tot = ma + mb
            vj = fit_j.get_j(m_tot) + env_apply_sym(m_tot)
            vxa, vxb = fxc_apply_sym_uks(ma, mb)
            ha = vj + vxa
            hb = vj + vxb
            if a_sr != 0.0:
                ha = ha - a_sr * _k_sym(fit_j, ma, max_cols=k_chunk)
                hb = hb - a_sr * _k_sym(fit_j, mb, max_cols=k_chunk)
            if w_klr != 0.0:
                ha = ha - w_klr * _k_sym(fit_lr, ma, max_cols=k_chunk)
                hb = hb - w_klr * _k_sym(fit_lr, mb, max_cols=k_chunk)
            return 0.5 * (ha + ha.T), 0.5 * (hb + hb.T)

        a0_unrel_a, a0_unrel_b = h0_sym_uks(d_unrel_a, d_unrel_b)
        rhs_z0_a = -(l0_ai_a + (Cv_a.T @ a0_unrel_a @ Co_a)) if (na > 0 and nv_a > 0) else np.zeros((nv_a, na), dtype=float)
        rhs_z0_b = -(l0_ai_b + (Cv_b.T @ a0_unrel_b @ Co_b)) if (nb > 0 and nv_b > 0) else np.zeros((nv_b, nb), dtype=float)
        de_a = ev_a[:, None] - eo_a[None, :]
        de_b = ev_b[:, None] - eo_b[None, :]

        def apply_z0_uks(za, zb):
            if za.size:
                cva_z = Cv_a @ za
                dm_za = cva_z @ Co_a.T
                dm_za = dm_za + dm_za.T
            else:
                cva_z = None
                dm_za = np.zeros((nao, nao), dtype=float)
            if zb.size:
                cvb_z = Cv_b @ zb
                dm_zb = cvb_z @ Co_b.T
                dm_zb = dm_zb + dm_zb.T
            else:
                cvb_z = None
                dm_zb = np.zeros((nao, nao), dtype=float)
            dm_z_tot = dm_za + dm_zb
            vj = fit_j.get_j(dm_z_tot) + env_apply_sym(dm_z_tot)
            vxa_co, vxb_co = fxc_apply_ov_right_uks(cva_z, cvb_z)
            ha_co = vj @ Co_a + vxa_co if na > 0 else np.zeros((nao, 0), dtype=float)
            hb_co = vj @ Co_b + vxb_co if nb > 0 else np.zeros((nao, 0), dtype=float)
            if a_sr != 0.0:
                if cva_z is not None:
                    kza = fit_j.get_k_factors(cva_z, Co_a)
                    ha_co = ha_co - a_sr * ((kza + kza.T) @ Co_a)
                if cvb_z is not None:
                    kzb = fit_j.get_k_factors(cvb_z, Co_b)
                    hb_co = hb_co - a_sr * ((kzb + kzb.T) @ Co_b)
            if w_klr != 0.0:
                if cva_z is not None:
                    kza = fit_lr.get_k_factors(cva_z, Co_a)
                    ha_co = ha_co - w_klr * ((kza + kza.T) @ Co_a)
                if cvb_z is not None:
                    kzb = fit_lr.get_k_factors(cvb_z, Co_b)
                    hb_co = hb_co - w_klr * ((kzb + kzb.T) @ Co_b)
            out_a = (de_a * za + (Cv_a.T @ ha_co)) if za.size else np.zeros_like(za)
            out_b = (de_b * zb + (Cv_b.T @ hb_co)) if zb.size else np.zeros_like(zb)
            return out_a, out_b

        z0_a, z0_b, it_z0 = _pcg_coupled(apply_z0_uks, rhs_z0_a, rhs_z0_b, de_a, de_b, tol, max_cycle, verbose=verbose)
        d_corr_0a = d_unrel_a.copy()
        if z0_a.size:
            dz = Cv_a @ z0_a @ Co_a.T
            d_corr_0a += dz + dz.T
        d_corr_0b = d_unrel_b.copy()
        if z0_b.size:
            dz = Cv_b @ z0_b @ Co_b.T
            d_corr_0b += dz + dz.T
        a0_tot_a, a0_tot_b = h0_sym_uks(d_corr_0a, d_corr_0b) if need_mag else (None, None)
        timings["zvec_real"] = time.perf_counter() - t0
        timings["zvec_real_iterations"] = it_z0
    finally:
        if owns_env_restore:
            if solvent is not None and getattr(solvent, "_engine", None) is not None:
                solvent.energy_vmat(dm0_tot, is_final=True)
            if embedding is not None and (emb_has_pe or emb_has_polarizer) and getattr(embedding, "_engine", None) is not None:
                embedding.energy_vmat(dm0_tot, is_final=True)

    return dict(
        p0_oo=(p0_oo_a, p0_oo_b),
        p0_vv=(p0_vv_a, p0_vv_b),
        p1_oo=(p1_oo_a, p1_oo_b),
        p1_vv=(p1_vv_a, p1_vv_b),
        l0_ai=(l0_ai_a, l0_ai_b),
        l1_ai=(l1_ai_a, l1_ai_b),
        l0_ic=(l0_ic_a, l0_ic_b),
        l1_ic=(l1_ic_a, l1_ic_b),
        z0_ca=(z0_ca_a, z0_ca_b),
        z0=(z0_a, z0_b),
        d_unrel=(d_unrel_a, d_unrel_b),
        d_corr_0=(d_corr_0a, d_corr_0b),
        a0_tot=(a0_tot_a, a0_tot_b),
        use_gpu_fxc_uks=use_gpu_fxc_uks,
        timings=timings,
    )


def correlated_rdm1_uks(
    tx,
    *,
    tol=None,
    max_cycle=60,
    verbose=False,
    return_parts=False,
    include_drpa=True,
    include_sr_mp2=True,
    kappa_mp2: float | None = None,
    sigma2_mp2: float | None = None,
    reg_mode: str | None = None,
    complex_rpa_mode: int | None = None,
    frozen_core=None,
    response_gpus=None,
    max_tile_mb: int = 0,
    chunk_virt=128,
):
    """Exact unrestricted (UKS) relaxed correlated 1-RDM correction (dm_corr_a, dm_corr_b) for TenXC (v4 / v6).

    Solves the spin-coupled UKS real Z-vector equation for LR-dRPA (+ optional AC-SOSEX/AXK) + regularized
    SR-OS/SS-MP2 (Burow et al., JCTC 10, 180 (2014); Kossmann & Neese, JCTC 6, 2325 (2010)) so that for any
    1-electron perturbation h'_alpha, h'_beta:
      dE_tot / d(lambda) = Tr[(D_0a + D_corr_a) h'_alpha] + Tr[(D_0b + D_corr_b) h'_beta].
    Returns (dm_corr_a, dm_corr_b), or ((dm_corr_a, dm_corr_b), parts) when return_parts=True.
    """
    t_all = time.perf_counter()
    _validate_tenxc_uks(tx, current_response=False)
    reg_kind, reg_param = _resolve_reg_params(
        tx, kappa_mp2=kappa_mp2, sigma2_mp2=sigma2_mp2, reg_mode=reg_mode,
    )
    xmode = _resolve_xring_mode(tx)
    crpa_mode = _resolve_complex_rpa_mode(tx, complex_rpa_mode, reg_kind=reg_kind)
    resp_gpus = _resolve_response_gpus(tx, response_gpus)
    tol = float(os.environ.get("LOUPDFT_NMR_TOL", 1e-8)) if tol is None else float(tol)
    tx._ensure_scf_fits()
    orb = _unpack_uks_orbitals(tx, frozen_core=frozen_core)
    res = _solve_uks_correlation_and_real_zvec(
        tx, orb, c1_s=None, f1_cal_s=None,
        tol=tol, max_cycle=max_cycle, verbose=verbose,
        include_drpa=include_drpa, include_sr_mp2=include_sr_mp2,
        reg_kind=reg_kind, reg_param=reg_param, complex_rpa_mode=crpa_mode, xring_mode=xmode,
        response_gpus=resp_gpus, max_tile_mb=max_tile_mb, chunk_virt=chunk_virt,
    )
    res["timings"]["total"] = time.perf_counter() - t_all
    dm_corr = res["d_corr_0"]
    if return_parts:
        return dm_corr, dict(
            dm0=orb["dm0"],
            dm_unrel=res["d_unrel"],
            dm_tot=(orb["dm0"][0] + dm_corr[0], orb["dm0"][1] + dm_corr[1]),
            z0=res["z0"],
            z0_ca=res["z0_ca"],
            timings=res["timings"],
        )
    return dm_corr


def _hyperfine_from_spin_dm(mol, dm_s, spin_s, isotopes=None):
    """Evaluate Fermi-contact (A_FC) and exact analytic spin-dipole (A_SD) hyperfine tensors from AO spin density."""
    natm, nao = mol.natm, mol.nao
    coords = mol.atom_coords()  # Bohr
    ao_at_nuc = mol.eval_gto("GTOval_sph", coords)  # (natm, nao)
    rho_s = np.einsum("ai,ij,aj->a", ao_at_nuc, dm_s, ao_at_nuc)

    # Exact spin-dipole 1e tensor via double integration by parts (traceless field-gradient integral):
    #   H_{ij} = <d_i d_j mu | 1/r | nu> + <mu | 1/r | d_i d_j nu> + <d_i mu | 1/r | d_j nu> + <d_j mu | 1/r | d_i nu>
    t_sd = np.zeros((natm, 3, 3), dtype=float)
    if float(np.abs(dm_s).max()) > 0.0:
        mol_c = mol.copy()
        for a in range(natm):
            with mol_c.with_rinv_origin(coords[a]):
                ipip = mol_c.intor("int1e_ipiprinv").reshape(3, 3, nao, nao)
                ip_ip = mol_c.intor("int1e_iprinvip").reshape(3, 3, nao, nao)
            h_mat = ipip + ipip.transpose(0, 1, 3, 2) + ip_ip + ip_ip.transpose(0, 1, 3, 2)
            t_raw = np.einsum("ijuv,vu->ij", h_mat, dm_s)
            t_raw = 0.5 * (t_raw + t_raw.T)
            tr = float(np.trace(t_raw)) / 3.0
            t_raw[0, 0] -= tr
            t_raw[1, 1] -= tr
            t_raw[2, 2] -= tr
            t_sd[a] = t_raw

    g_n = _resolve_nuclear_g(mol, isotopes=isotopes)
    if abs(spin_s) > 1e-12:
        pref = (G_ELECTRON * (ALPHA ** 2) / (4.0 * MP_ME_RATIO * (2.0 * spin_s))) * g_n
        a_fc_au = pref * (8.0 * np.pi / 3.0) * rho_s
        a_sd_au = pref[:, None, None] * t_sd
    else:
        a_fc_au = np.zeros(natm, dtype=float)
        a_sd_au = np.zeros((natm, 3, 3), dtype=float)

    a_fc_mhz = a_fc_au * HARTREE_TO_MHZ
    a_sd_mhz = a_sd_au * HARTREE_TO_MHZ
    a_total_mhz = a_sd_mhz + a_fc_mhz[:, None, None] * np.eye(3)[None, :, :]
    return dict(
        rho_spin_at_nuc=rho_s,
        T_sd=t_sd,
        a_fc_au=a_fc_au,
        a_sd_au=a_sd_au,
        a_fc_mhz=a_fc_mhz,
        a_sd_mhz=a_sd_mhz,
        a_total_mhz=a_total_mhz,
        g_n=g_n,
        spin=float(spin_s),
    )


def correlated_hyperfine_coupling(
    tx,
    isotopes=None,
    *,
    tol=None,
    max_cycle=60,
    verbose=False,
    include_drpa=True,
    include_sr_mp2=True,
    kappa_mp2: float | None = None,
    sigma2_mp2: float | None = None,
    reg_mode: str | None = None,
    complex_rpa_mode: int | None = None,
    frozen_core=None,
    response_gpus=None,
    max_tile_mb: int = 0,
    chunk_virt=128,
    dm_corr=None,
):
    """Relaxed correlated Fermi-contact (A_FC) and spin-dipole (A_SD) hyperfine coupling tensors for UKS TenXC.

    Uses the exact relaxed correlated spin density:
      D_spin = (D_0a + D_corr_a) - (D_0b + D_corr_b)
    from the spin-coupled UKS real Z-vector (Neese, JCP 118, 3939 (2003); Kossmann & Neese, JCTC 6, 2325 (2010)).
    """
    _validate_tenxc_uks(tx, current_response=False)
    orb = _unpack_uks_orbitals(tx, frozen_core=frozen_core)
    dm0_a, dm0_b = orb["dm0"]
    na, nb = orb["nocc"]
    spin_s = 0.5 * (na - nb)

    if dm_corr is None:
        (dm_corr_a, dm_corr_b), parts = correlated_rdm1_uks(
            tx, tol=tol, max_cycle=max_cycle, verbose=verbose, return_parts=True,
            include_drpa=include_drpa, include_sr_mp2=include_sr_mp2,
            kappa_mp2=kappa_mp2, sigma2_mp2=sigma2_mp2, reg_mode=reg_mode,
            complex_rpa_mode=complex_rpa_mode, frozen_core=frozen_core,
            response_gpus=response_gpus, max_tile_mb=max_tile_mb, chunk_virt=chunk_virt,
        )
        timings = parts["timings"]
    else:
        dm_corr_a, dm_corr_b = np.asarray(dm_corr[0], dtype=float), np.asarray(dm_corr[1], dtype=float)
        timings = {}

    dm_s_gks = dm0_a - dm0_b
    dm_s_tot = (dm0_a + dm_corr_a) - (dm0_b + dm_corr_b)
    hf_tot = _hyperfine_from_spin_dm(tx.mol, dm_s_tot, spin_s, isotopes=isotopes)
    hf_gks = _hyperfine_from_spin_dm(tx.mol, dm_s_gks, spin_s, isotopes=isotopes)
    hf_tot.update(
        rho_spin_gks_at_nuc=hf_gks["rho_spin_at_nuc"],
        rho_spin_corr_at_nuc=hf_tot["rho_spin_at_nuc"] - hf_gks["rho_spin_at_nuc"],
        a_fc_gks_mhz=hf_gks["a_fc_mhz"],
        a_fc_corr_mhz=hf_tot["a_fc_mhz"] - hf_gks["a_fc_mhz"],
        a_sd_gks_mhz=hf_gks["a_sd_mhz"],
        a_sd_corr_mhz=hf_tot["a_sd_mhz"] - hf_gks["a_sd_mhz"],
        dm_corr=(dm_corr_a, dm_corr_b),
        correlated=True,
        timings=timings,
    )
    return hf_tot


def giao_shielding_correlated_uks(
    tx,
    *,
    tol=None,
    max_cycle=60,
    current_response=False,
    verbose=False,
    return_parts=False,
    include_drpa=True,
    include_sr_mp2=True,
    kappa_mp2: float | None = None,
    sigma2_mp2: float | None = None,
    reg_mode: str | None = None,
    complex_rpa_mode: int | None = None,
    frozen_core=None,
    response_gpus=None,
    max_tile_mb: int = 0,
    chunk_virt=128,
):
    """Exact analytic GPU correlated GIAO orbital NMR shielding for unrestricted (UKS) TenXC (v4 / v6).

    Extends the non-canonical symmetric-gauge complex Lagrangian (Gauss 1993; Loibl & Schutz 2012;
    Burow et al. 2014; Stoychev, Auer & Neese 2018) to spin-unrestricted alpha/beta channels with full
    native GPU acceleration, kappa/sigma^2-MP2 regularization, exact Casida/ACFD dRPA + LR-AC-SOSEX /
    LR-AXK, multi-GPU response_gpus, and implicit solvation / embedding.
    """
    t_all = time.perf_counter()
    timings = {}
    _validate_tenxc_uks(tx, current_response=current_response)
    reg_kind, reg_param = _resolve_reg_params(
        tx, kappa_mp2=kappa_mp2, sigma2_mp2=sigma2_mp2, reg_mode=reg_mode,
    )
    xmode = _resolve_xring_mode(tx)
    crpa_mode = _resolve_complex_rpa_mode(tx, complex_rpa_mode, reg_kind=reg_kind)
    resp_gpus = _resolve_response_gpus(tx, response_gpus)

    tol = float(os.environ.get("LOUPDFT_NMR_TOL", 1e-8)) if tol is None else float(tol)
    tx._ensure_scf_fits()
    mol = tx.mol
    orb = _unpack_uks_orbitals(tx, frozen_core=frozen_core)
    nao = orb["nao"]
    C_s = orb["C"]
    e_s = orb["e"]
    nocc_s = orb["nocc"]
    nv_s = orb["nv"]
    ncore_s = orb["ncore"]
    noc_s = orb["noc"]
    Co_s = orb["Co"]
    Cv_s = orb["Cv"]
    eo_s = orb["eo"]
    ev_s = orb["ev"]
    eo_act_s = orb["eo_act"]
    e_core_s = orb["e_core"]
    dm0_a, dm0_b = orb["dm0"]
    dm0_tot = dm0_a + dm0_b
    dm0_norm = max(float(np.linalg.norm(dm0_tot)), 1.0)

    fit_j = tx.fit_j
    fit_lr = tx.fit_lr
    omega = float(tx.omega)
    a_sr = float(tx.a_sr_scf)
    w_klr = float(tx.a_lr_scf) - a_sr
    xc_kind = tx.sr_kind
    x_scale = 1.0 - a_sr
    c_scale = 0.0 if mol.nelectron == 1 else float(tx.c_sr_scale)
    cphf_single = os.environ.get("LOUPDFT_CPHF_F32", "1") != "0"

    solvent = getattr(tx, "solvent", None)
    embedding = getattr(tx, "embedding", None)
    if solvent is not None and getattr(solvent, "_engine", None) is None:
        solvent.bind(tx)
    if embedding is not None and getattr(embedding, "_engine", None) is None:
        embedding.bind(tx)
    emb_has_polarizer = (embedding is not None and getattr(embedding, "polarizer", None) is not None)
    emb_has_pe = (embedding is not None and not emb_has_polarizer
                  and getattr(embedding, "polarizabilities", None) is not None)
    c_ext_far = embedding.far_field_cfit(dm0_tot) if embedding is not None else None
    v_solv_0 = h1_solv_0 = None
    v_emb_0 = h1_emb_0 = None

    try:
        # ---- Step 1: UKS GKS GIAO integrals, magnetic CPHF, and exact first-order orbitals (C1_a, C1_b) ----
        t0 = time.perf_counter()
        h1_1e = (-0.5 * mol.intor("int1e_giao_irjxp", 3) - mol.intor("int1e_igkin", 3) - mol.intor("int1e_ignuc", 3))
        if mol.has_ecp():
            h1_1e = h1_1e - mol.intor_asymmetric("ECPscalar_ignuc", 3)
        if solvent is not None:
            _, v_s0 = solvent.energy_vmat(dm0_tot, is_final=True)
            v_solv_0 = np.asarray(v_s0, dtype=float)
            h1_solv_0 = np.asarray(solvent.giao_h1(dm0_tot), dtype=float)
            h1_1e = h1_1e + h1_solv_0
        if embedding is not None:
            _, v_e0 = embedding.energy_vmat(dm0_tot, is_final=True)
            v_emb_0 = np.asarray(v_e0, dtype=float)
            h1_emb_0 = np.asarray(embedding.giao_h1(dm0_tot), dtype=float)
            h1_1e = h1_1e + h1_emb_0
        s1 = -mol.intor("int1e_igovlp", 3)

        if x_scale != 0.0 or c_scale != 0.0:
            vxc1_a, vxc1_b = fit_j.vxc_giao_uks(Co_s[0], Co_s[1], xc_kind, x_scale, c_scale, omega=omega)
        else:
            vxc1_a = np.zeros((3, nao, nao), dtype=float)
            vxc1_b = np.zeros((3, nao, nao), dtype=float)

        need_ka_j = (a_sr != 0.0) and (nocc_s[0] > 0)
        vj1_tot, vk1_j_a2 = fit_j.giao_jk(
            Co_s[0], dm=dm0_tot, c_ext_far=c_ext_far, need_j=True, need_k=need_ka_j,
        )
        vk1_a = (0.5 * a_sr * vk1_j_a2) if vk1_j_a2 is not None else np.zeros((3, nao, nao), dtype=float)
        if a_sr != 0.0 and nocc_s[1] > 0:
            _, vk1_j_b2 = fit_j.giao_jk(Co_s[1], dm=None, need_j=False, need_k=True)
            vk1_b = 0.5 * a_sr * vk1_j_b2
        else:
            vk1_b = np.zeros((3, nao, nao), dtype=float)
        if w_klr != 0.0:
            if nocc_s[0] > 0:
                _, vk1_lr_a2 = fit_lr.giao_jk(Co_s[0], dm=None, need_j=False, need_k=True)
                vk1_a = vk1_a + 0.5 * w_klr * vk1_lr_a2
            if nocc_s[1] > 0:
                _, vk1_lr_b2 = fit_lr.giao_jk(Co_s[1], dm=None, need_j=False, need_k=True)
                vk1_b = vk1_b + 0.5 * w_klr * vk1_lr_b2

        h1_s = [h1_1e + vxc1_a + vj1_tot - vk1_a, h1_1e + vxc1_b + vj1_tot - vk1_b]

        k_fits = []
        if a_sr != 0.0:
            k_fits.append((fit_j, a_sr))
        if w_klr != 0.0:
            k_fits.append((fit_lr, w_klr))

        # Solve larger occupied space first so GtoDf::reserve_exchange_right allocates sufficient capacity.
        order = (0, 1) if nocc_s[0] >= nocc_s[1] else (1, 0)
        d1_gks_s = [None, None]
        f1_cal_s = [None, None]
        c1_s = [None, None]
        it_cphf = 0

        for s in order:
            Cs, es = C_s[s], e_s[s]
            Co, Cv = Co_s[s], Cv_s[s]
            eo, ev = eo_s[s], ev_s[s]
            nocc, nv, ncore, noc = nocc_s[s], nv_s[s], ncore_s[s], noc_s[s]
            h1 = h1_s[s]

            if nocc > 0:
                s1oo = Co.T @ s1 @ Co
                d1oo = -(Co @ s1oo @ Co.T)
                rhs_cphf = Cv.T @ h1 @ Co - (Cv.T @ s1 @ Co) * eo[None, None, :]
                for fk, wk in k_fits:
                    fk.set_k_right(Co)
                    fk.set_k_single(False)
                    k1_oo = fk.get_k_right([-Co @ s1oo[x] for x in range(3)])
                    rhs_cphf = rhs_cphf + (Cv.T @ ((-wk) * k1_oo) @ Co)
                rhs_cphf = -rhs_cphf
                de = ev[:, None] - eo[None, :]

                def apply_a_mag(u, _Cv=Cv, _Co=Co, _de=de):
                    out = _de[None] * u
                    for fk, wk in k_fits:
                        ku = fk.get_k_right([_Cv @ u[x] for x in range(3)], anti=True)
                        out = out + (-wk) * (_Cv.T @ ku @ _Co)
                    return out

                if k_fits and nv > 0:
                    u_vo, it_s = _cphf_refined(
                        apply_a_mag, rhs_cphf, de, tol, max_cycle, [fk for fk, _ in k_fits],
                        verbose=verbose, all_single=cphf_single,
                    )
                elif nv > 0:
                    u_vo = rhs_cphf / de[None]
                    it_s = 0
                else:
                    u_vo = np.zeros((3, 0, nocc), dtype=float)
                    it_s = 0
                it_cphf += it_s

                d1_ov = Cv @ u_vo @ Co.T
                d1_ov = d1_ov - d1_ov.transpose(0, 2, 1)
                d1_gks_s[s] = d1_ov + d1oo

                # Full AO first-order Fock matrix F^(1),x_AO,sigma (exact FP64)
                f1_ao = h1.copy()
                for fk, wk in k_fits:
                    fk.set_k_single(False)
                    k_oo = fk.get_k_right([-Co @ s1oo[x] for x in range(3)])
                    k_ov = fk.get_k_right([Cv @ u_vo[x] for x in range(3)], anti=True) if nv > 0 else 0.0
                    f1_ao = f1_ao - wk * (k_oo + k_ov)
            else:
                u_vo = np.zeros((3, nv, 0), dtype=float)
                d1_gks_s[s] = np.zeros((3, nao, nao), dtype=float)
                f1_ao = h1.copy()

            # First-order orbital rotation U^x_sigma (non-canonical symmetric gauge in act-act & virt-virt; canonical core-act)
            s1_mo = np.einsum("mp,xmn,nq->xpq", Cs, s1, Cs, optimize=True)
            f1_mo = np.einsum("mp,xmn,nq->xpq", Cs, f1_ao, Cs, optimize=True)
            u_full = -0.5 * s1_mo
            if nocc > 0 and nv > 0:
                u_full[:, nocc:, :nocc] = u_vo
                u_full[:, :nocc, nocc:] = (u_vo + s1_mo[:, nocc:, :nocc]).transpose(0, 2, 1)
            if ncore > 0 and noc > 0:
                de_ic = eo_act_s[s][:, None] - e_core_s[s][None, :]
                u_ic = -(f1_mo[:, ncore:nocc, :ncore] - s1_mo[:, ncore:nocc, :ncore] * e_core_s[s][None, None, :]) / de_ic[None]
                u_full[:, ncore:nocc, :ncore] = u_ic
                u_full[:, :ncore, ncore:nocc] = (u_ic + s1_mo[:, ncore:nocc, :ncore]).transpose(0, 2, 1)

            f1_cal = f1_mo - u_full.transpose(0, 2, 1) * es[None, None, :] + es[None, :, None] * u_full
            f1_cal = 0.5 * (f1_cal - f1_cal.transpose(0, 2, 1))
            f1_cal_s[s] = f1_cal
            c1_s[s] = np.einsum("mp,xpq->xmq", Cs, u_full, optimize=True)

        d1_gks_tot = d1_gks_s[0] + d1_gks_s[1]
        timings["gks_cphf"] = time.perf_counter() - t0
        timings["cphf_iterations"] = it_cphf

        # Per-atom 1e magnetic integrals: GPU NuclearShielding contraction (fit_j.giao_nuclei) when available,
        # falling back to CPU libcint _atom_terms otherwise.
        t0 = time.perf_counter()
        use_gpu_nuclei = hasattr(fit_j, "giao_nuclei")
        if use_gpu_nuclei:
            dia_gks, para_gks = fit_j.giao_nuclei(dm0_tot, d1_gks_tot)
            h01 = None
        else:
            dia_gks, h01 = _atom_terms(mol.copy(), dm0_tot, keep_h01=True)
            para_gks = np.einsum("ayuv,xvu->axy", h01, d1_gks_tot, optimize=True)
        timings["int1e_atom"] = time.perf_counter() - t0

        # ---- Steps 2 & 3: Correlation densities/Gamma + Spin-coupled UKS Real Z-Vector ----
        res = _solve_uks_correlation_and_real_zvec(
            tx, orb, c1_s=c1_s, f1_cal_s=f1_cal_s,
            tol=tol, max_cycle=max_cycle, verbose=verbose,
            include_drpa=include_drpa, include_sr_mp2=include_sr_mp2,
            reg_kind=reg_kind, reg_param=reg_param, complex_rpa_mode=crpa_mode, xring_mode=xmode,
            response_gpus=resp_gpus, max_tile_mb=max_tile_mb,
            env_state=(v_solv_0, v_emb_0), chunk_virt=chunk_virt,
        )
        timings.update(res["timings"])
        d_corr_0a, d_corr_0b = res["d_corr_0"]
        d_corr_0_tot = d_corr_0a + d_corr_0b
        a0_tot_s = res["a0_tot"]

        # ---- Step 4: First-Order UKS Magnetic Imaginary Z-Vector ----
        t0 = time.perf_counter()
        m1_known_s = [np.zeros((3, nao, nao), dtype=float), np.zeros((3, nao, nao), dtype=float)]
        for s in range(2):
            Cs = C_s[s]
            nmo = Cs.shape[1]
            nocc, ncore, noc = nocc_s[s], ncore_s[s], noc_s[s]
            p0_oo, p0_vv = res["p0_oo"][s], res["p0_vv"][s]
            p1_oo, p1_vv = res["p1_oo"][s], res["p1_vv"][s]
            z0 = res["z0"][s]
            z0_ca = res["z0_ca"][s]
            l1_ic = res["l1_ic"][s]
            f1_oo_act = f1_cal_s[s][:, ncore:nocc, ncore:nocc]

            z1_ca = np.zeros((3, noc, ncore), dtype=float)
            if ncore > 0 and noc > 0:
                de_ic = eo_act_s[s][:, None] - e_core_s[s][None, :]
                f1_cc = f1_cal_s[s][:, :ncore, :ncore]
                for x in range(3):
                    rhs_ic = l1_ic[x] + f1_oo_act[x] @ z0_ca - z0_ca @ f1_cc[x]
                    z1_ca[x] = -rhs_ic / de_ic

            p0_mo = np.zeros((nmo, nmo), dtype=float)
            if noc > 0:
                p0_mo[ncore:nocc, ncore:nocc] = p0_oo
            if nv_s[s] > 0:
                p0_mo[nocc:, nocc:] = p0_vv
            if z0.size:
                p0_mo[nocc:, :nocc] = z0
                p0_mo[:nocc, nocc:] = z0.T
            if ncore > 0 and noc > 0:
                p0_mo[ncore:nocc, :ncore] = z0_ca
                p0_mo[:ncore, ncore:nocc] = z0_ca.T

            for x in range(3):
                p1_mo = np.zeros((nmo, nmo), dtype=float)
                if noc > 0:
                    p1_mo[ncore:nocc, ncore:nocc] = p1_oo[x]
                if nv_s[s] > 0:
                    p1_mo[nocc:, nocc:] = p1_vv[x]
                if ncore > 0 and noc > 0:
                    p1_mo[ncore:nocc, :ncore] = z1_ca[x]
                    p1_mo[:ncore, ncore:nocc] = -z1_ca[x].T
                d_rot = c1_s[s][x] @ p0_mo @ Cs.T
                d_rot = d_rot - d_rot.T
                m1_known_s[s][x] = d_rot + Cs @ p1_mo @ Cs.T

        # Explicit GIAO derivative of UKS Fock operator applied to (D_corr_0a, D_corr_0b)
        # + K^(0) response to (M1_known_a, M1_known_b)
        k_chunk = max(16, min(max(nocc_s[0], nocc_s[1], 1), 64))
        giao_chunk = max(8, min(max(nocc_s[0], nocc_s[1], 1), 32))
        vj1_m0, _ = fit_j.giao_jk(None, dm=d_corr_0_tot, need_j=True, need_k=False)
        m0_spin_norm = max(float(np.linalg.norm(d_corr_0a)), float(np.linalg.norm(d_corr_0b)))
        if (x_scale == 0.0 and c_scale == 0.0) or m0_spin_norm < 1e-18:
            dvxc1_a = np.zeros((3, nao, nao), dtype=float)
            dvxc1_b = np.zeros((3, nao, nao), dtype=float)
        elif res.get("use_gpu_fxc_uks") and hasattr(fit_j, "fxc_giao_uks"):
            h_giao = 1.0e-6 / m0_spin_norm
            dvxc1_a, dvxc1_b = fit_j.fxc_giao_uks(
                d_corr_0a, d_corr_0b, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega, h=h_giao,
            )
        else:
            dvxc1_a, dvxc1_b = _vxc_giao_uks_deriv(
                fit_j, Co_s[0], Co_s[1], d_corr_0a, d_corr_0b, xc_kind, x_scale, c_scale, omega,
            )
        a1_env = np.zeros((3, nao, nao), dtype=float)
        m0_tot_norm = float(np.linalg.norm(d_corr_0_tot))
        if m0_tot_norm > 1e-18:
            if solvent is not None:
                s_sc = dm0_norm / m0_tot_norm
                h1_sp = np.asarray(solvent.giao_h1(dm0_tot + s_sc * d_corr_0_tot), dtype=float)
                a1_env += (h1_sp - h1_solv_0) / s_sc
            if emb_has_pe:
                s_sc = dm0_norm / m0_tot_norm
                embedding.energy_vmat(dm0_tot + s_sc * d_corr_0_tot, is_final=False)
                h1_ep = np.asarray(embedding.giao_h1(dm0_tot + s_sc * d_corr_0_tot), dtype=float)
                a1_env += (h1_ep - h1_emb_0) / s_sc
            elif emb_has_polarizer:
                h_env = 1.0e-6 / max(m0_tot_norm, 1.0)
                embedding.energy_vmat(dm0_tot + h_env * d_corr_0_tot, is_final=False)
                h1_ep = np.asarray(embedding.giao_h1(dm0_tot + h_env * d_corr_0_tot), dtype=float)
                embedding.energy_vmat(dm0_tot - h_env * d_corr_0_tot, is_final=False)
                h1_em = np.asarray(embedding.giao_h1(dm0_tot - h_env * d_corr_0_tot), dtype=float)
                a1_env += (h1_ep - h1_em) / (2.0 * h_env)

        a1_known_s = [vj1_m0 + dvxc1_a + a1_env, vj1_m0 + dvxc1_b + a1_env]
        d_corr_0_pair = (d_corr_0a, d_corr_0b)
        for s in range(2):
            if a_sr != 0.0:
                a1_known_s[s] = a1_known_s[s] - a_sr * _giao_k_sym(fit_j, d_corr_0_pair[s], max_cols=giao_chunk)
            if w_klr != 0.0:
                a1_known_s[s] = a1_known_s[s] - w_klr * _giao_k_sym(fit_lr, d_corr_0_pair[s], max_cols=giao_chunk)
            for x in range(3):
                if a_sr != 0.0:
                    a1_known_s[s][x] -= a_sr * _k_anti(fit_j, m1_known_s[s][x], max_cols=k_chunk)
                if w_klr != 0.0:
                    a1_known_s[s][x] -= w_klr * _k_anti(fit_lr, m1_known_s[s][x], max_cols=k_chunk)

        # Solve decoupled magnetic imaginary Z^(1),x_sigma equations (larger occupied channel first!)
        d_corr_1_s = [m1_known_s[0].copy(), m1_known_s[1].copy()]
        it_z1 = 0
        for s in order:
            nocc, nv = nocc_s[s], nv_s[s]
            if nocc == 0 or nv == 0:
                continue
            Co, Cv = Co_s[s], Cv_s[s]
            c1_o = c1_s[s][:, :, :nocc]
            c1_v = c1_s[s][:, :, nocc:]
            f1_oo_all = f1_cal_s[s][:, :nocc, :nocc]
            f1_vv = f1_cal_s[s][:, nocc:, nocc:]
            z0 = res["z0"][s]
            l1_ai = res["l1_ai"][s]
            a0_tot = a0_tot_s[s]
            a1_known = a1_known_s[s]

            rhs_z1 = np.zeros((3, nv, nocc), dtype=float)
            for x in range(3):
                term_f = f1_vv[x] @ z0 - z0 @ f1_oo_all[x]
                term_h = -c1_v[x].T @ a0_tot @ Co + Cv.T @ a0_tot @ c1_o[x] + Cv.T @ a1_known[x] @ Co
                rhs_z1[x] = -(l1_ai[x] + term_f + term_h)

            de = ev_s[s][:, None] - eo_s[s][None, :]
            if k_fits:
                for fk, _ in k_fits:
                    fk.set_k_right(Co)

                def apply_a_mag(u, _Cv=Cv, _Co=Co, _de=de):
                    out = _de[None] * u
                    for fk, wk in k_fits:
                        ku = fk.get_k_right([_Cv @ u[x] for x in range(3)], anti=True)
                        out = out + (-wk) * (_Cv.T @ ku @ _Co)
                    return out

                z1, it_s = _cphf_refined(
                    apply_a_mag, rhs_z1, de, tol, max_cycle, [fk for fk, _ in k_fits],
                    verbose=verbose, all_single=cphf_single,
                )
                it_z1 += it_s
            else:
                z1 = rhs_z1 / de[None]

            for x in range(3):
                dz = Cv @ z1[x] @ Co.T
                d_corr_1_s[s][x] += dz - dz.T

        d_corr_1_tot = d_corr_1_s[0] + d_corr_1_s[1]
        timings["zvec_imag"] = time.perf_counter() - t0
        timings["zvec_imag_iterations"] = it_z1

        # ---- Step 5: Assemble total correlated orbital shielding tensors (ppm) ----
        t0 = time.perf_counter()
        if use_gpu_nuclei:
            d_corr_0_sym = 0.5 * (d_corr_0_tot + d_corr_0_tot.T)
            d_corr_1_anti = 0.5 * (d_corr_1_tot - d_corr_1_tot.transpose(0, 2, 1))
            dia_corr, para_corr = fit_j.giao_nuclei(d_corr_0_sym, d_corr_1_anti)
        else:
            dia_corr, _ = _atom_terms(mol.copy(), d_corr_0_tot, keep_h01=False)
            para_corr = np.einsum("ayuv,xvu->axy", h01, d_corr_1_tot, optimize=True)
        ppm = ALPHA ** 2 * 1e6
        sig_gks = (dia_gks + para_gks) * ppm
        sig_corr = (dia_corr + para_corr) * ppm
        sig_tot = sig_gks + sig_corr
        timings["assemble"] = time.perf_counter() - t0
        timings["total"] = time.perf_counter() - t_all
    finally:
        if solvent is not None and getattr(solvent, "_engine", None) is not None:
            solvent.energy_vmat(dm0_tot, is_final=True)
        if embedding is not None and (emb_has_pe or emb_has_polarizer) and getattr(embedding, "_engine", None) is not None:
            embedding.energy_vmat(dm0_tot, is_final=True)

    if return_parts:
        return sig_tot, dict(
            dia=(dia_gks + dia_corr) * ppm,
            para=(para_gks + para_corr) * ppm,
            gks=sig_gks,
            corr=sig_corr,
            dia_gks=dia_gks * ppm,
            para_gks=para_gks * ppm,
            dia_corr=dia_corr * ppm,
            para_corr=para_corr * ppm,
            dm_corr_a=d_corr_0a,
            dm_corr_b=d_corr_0b,
            timings=timings,
        )
    return sig_tot


def pnmr_shielding_correlated(
    tx,
    temperature=298.15,
    g_tensor=None,
    isotopes=None,
    *,
    current_response=False,
    **giao_kwargs,
):
    """Total correlated paramagnetic Curie NMR shielding (sigma_orb + sigma_fc + sigma_sd) for UKS TenXC.

    Combines exact analytic UKS correlated GIAO orbital shielding sigma_orb with relaxed correlated
    Fermi-contact (sigma_fc) and spin-dipole (sigma_sd) hyperfine shielding in the Kurland-McGarvey /
    Curie approximation (Pennanen & Vaara, JCP 128, 044115 (2008); Kaupp & Kohler, CCR 253, 2376 (2009);
    Kossmann & Neese, JCTC 6, 2325 (2010)), reusing the correlated 1-RDM from the GIAO calculation at
    zero duplicate Z-vector cost.
    """
    T = float(temperature)
    if T <= 0.0:
        raise ValueError(f"temperature must be positive (K), got {temperature}")
    if g_tensor is None:
        g_mat = G_ELECTRON * np.eye(3, dtype=float)
    else:
        g_mat = np.asarray(g_tensor, dtype=float)
        if g_mat.shape == ():
            g_mat = float(g_mat) * np.eye(3, dtype=float)
        elif g_mat.shape != (3, 3):
            raise ValueError(f"g_tensor must be scalar or (3, 3), got {g_mat.shape}")

    kw = dict(giao_kwargs)
    kw.pop("return_parts", None)
    sigma_orb, orb_parts = giao_shielding_correlated_uks(
        tx, current_response=current_response, return_parts=True, **kw,
    )
    hf = correlated_hyperfine_coupling(
        tx, isotopes=isotopes, dm_corr=(orb_parts["dm_corr_a"], orb_parts["dm_corr_b"]),
    )
    spin_s = hf["spin"]
    natm = tx.mol.natm
    if abs(spin_s) > 1e-12:
        curie = -(spin_s * (spin_s + 1.0) / (3.0 * KB_HA_PER_K * T)) * (
            G_ELECTRON * (ALPHA ** 2) / (4.0 * (2.0 * spin_s))
        ) * 1e6
        sigma_fc = (curie * (8.0 * np.pi / 3.0)) * hf["rho_spin_at_nuc"][:, None, None] * g_mat[None, :, :]
        sigma_sd = curie * np.einsum("ik,akj->aij", g_mat, hf["T_sd"])
    else:
        sigma_fc = np.zeros((natm, 3, 3), dtype=float)
        sigma_sd = np.zeros((natm, 3, 3), dtype=float)

    sigma_total = sigma_orb + sigma_fc + sigma_sd
    iso = lambda t: np.trace(t, axis1=1, axis2=2) / 3.0
    return dict(
        sigma_orb=sigma_orb,
        sigma_fc=sigma_fc,
        sigma_sd=sigma_sd,
        sigma_total=sigma_total,
        iso_orb=iso(sigma_orb),
        iso_fc=iso(sigma_fc),
        iso_sd=iso(sigma_sd),
        iso_total=iso(sigma_total),
        sigma_orb_gks=orb_parts["gks"],
        sigma_orb_corr=orb_parts["corr"],
        rho_spin_at_nuc=hf["rho_spin_at_nuc"],
        rho_spin_gks_at_nuc=hf["rho_spin_gks_at_nuc"],
        rho_spin_corr_at_nuc=hf["rho_spin_corr_at_nuc"],
        T_sd=hf["T_sd"],
        a_fc_au=hf["a_fc_au"],
        a_sd_au=hf["a_sd_au"],
        a_fc_mhz=hf["a_fc_mhz"],
        a_sd_mhz=hf["a_sd_mhz"],
        a_fc_gks_mhz=hf["a_fc_gks_mhz"],
        a_fc_corr_mhz=hf["a_fc_corr_mhz"],
        a_total_mhz=hf["a_total_mhz"],
        g_n=hf["g_n"],
        spin=spin_s,
        temperature=T,
        g_tensor=g_mat,
        correlated=True,
        timings=orb_parts["timings"],
    )
