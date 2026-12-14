"""Analytic GPU correlated GIAO NMR shielding for closed-shell TenXC (LR-dRPA + SR-OS/SS-MP2).

Computes the exact second derivative of the total TenXC energy
    E_tot(B, m) = E_GKS(B, m) + E_dRPA^LR(B, m) + c_sr_os (E_OS^full - E_OS^LR) + c_sr_ss (E_SS^full - E_SS^LR)
with respect to the external magnetic field B and nuclear magnetic moments m using the
non-canonical symmetric-gauge complex Lagrangian formulation, supporting Lee-Head-Gordon
kappa-regularized SR-MP2 (kappa >= 0), implicit continuum solvation (C-PCM / COSMO / IEF-PCM /
SS(V)PE / SMD / ddCOSMO / ddPCM), and static / polarizable / ML-polarizer embedding:
  - Gauss, J. Chem. Phys. 99, 3629 (1993) (GIAO-MP2 non-canonical magnetic response)
  - Loibl & Schutz, J. Chem. Phys. 137, 084107 (2012) (RI/DF GIAO-MP2)
  - Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA analytic response)
  - Stoychev, Auer & Neese, J. Chem. Theory Comput. 14, 4756 (2018) (GIAO double-hybrid DFT)
  - Lee & Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018) (kappa-regularized MP2)
  - York & Karplus, J. Phys. Chem. A 103, 11060 (1999); Lange & Herbert, J. Chem. Phys. 133, 244111 (2010) (SwIG PCM)
  - Cances, Maday & Stamm, J. Chem. Phys. 139, 054111 (2013) (ddCOSMO)
  - Olsen, Aidas & Kongsted, J. Chem. Theory Comput. 6, 3721 (2010) (Polarizable Embedding)
"""

from __future__ import annotations

import os
import time
import numpy as np

from .molecular_nmr import (
    ALPHA,
    _MGGA_KINDS,
    _atom_terms,
    _cphf_refined,
    _pcg,
    _solve_cphf_spin,
)


def _use_gpu_corr():
    return os.environ.get("LOUPDFT_NMR_GPU_CORR", "1") != "0"


def _k_sym(fit, mat, max_cols=64):
    """GPU DF exchange K[M] for a general real symmetric AO matrix M."""
    sym = 0.5 * (mat + mat.T)
    if _use_gpu_corr() and getattr(fit, "fit_method", "dense") == "dense" and not getattr(fit, "direct", False):
        k = fit.get_k(sym)
        return 0.5 * (k + k.T)
    w, u = np.linalg.eigh(sym)
    scale = max(float(np.abs(w).max()), 1e-300)
    keep = np.abs(w) > 1e-14 * scale
    if not np.any(keep):
        return np.zeros_like(mat)
    uk = u[:, keep]
    wk = w[keep]
    k = np.zeros_like(mat)
    step = max(1, int(max_cols))
    for c0 in range(0, uk.shape[1], step):
        c1 = min(uk.shape[1], c0 + step)
        k += fit.get_k_factors(uk[:, c0:c1] * wk[None, c0:c1], uk[:, c0:c1])
    return 0.5 * (k + k.T)


def _k_anti(fit, mat, max_cols=64):
    """GPU DF exchange K[M] for a general real antisymmetric AO matrix M."""
    a = 0.5 * (mat - mat.T)
    if float(np.abs(a).max()) < 1e-16:
        return np.zeros_like(mat)
    if _use_gpu_corr() and getattr(fit, "fit_method", "dense") == "dense" and not getattr(fit, "direct", False):
        k = fit.get_k(a)
        return 0.5 * (k - k.T)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    keep = s > 1e-14 * max(float(s[0]), 1e-300)
    if not np.any(keep):
        return np.zeros_like(mat)
    uk = u[:, keep]
    sk = s[keep]
    vk = vt[keep].T
    k = np.zeros_like(mat)
    step = max(1, int(max_cols))
    for c0 in range(0, uk.shape[1], step):
        c1 = min(uk.shape[1], c0 + step)
        k += fit.get_k_factors(uk[:, c0:c1] * sk[None, c0:c1], vk[:, c0:c1])
    return 0.5 * (k - k.T)


def _giao_k_sym(fit, mat, max_cols=32):
    """GPU GIAO K^(1)[M] (3, nao, nao) for a general real symmetric AO matrix M."""
    sym = 0.5 * (mat + mat.T)
    if (_use_gpu_corr() and hasattr(fit, "giao_k_mat") and getattr(fit, "fit_method", "dense") == "dense"
            and not getattr(fit, "direct", False) and not getattr(fit, "work_host", False)):
        return fit.giao_k_mat(sym)
    w, u = np.linalg.eigh(sym)
    scale = max(float(np.abs(w).max()), 1e-300)
    pos = w > 1e-14 * scale
    neg = w < -1e-14 * scale
    out = np.zeros((3, mat.shape[0], mat.shape[0]), dtype=float)
    step = max(1, int(max_cols))
    if np.any(pos):
        up = u[:, pos] * np.sqrt(w[pos])[None, :]
        for c0 in range(0, up.shape[1], step):
            c1 = min(up.shape[1], c0 + step)
            _, vkp = fit.giao_jk(up[:, c0:c1], dm=None, need_j=False, need_k=True)
            out += 0.5 * vkp
    if np.any(neg):
        un = u[:, neg] * np.sqrt(-w[neg])[None, :]
        for c0 in range(0, un.shape[1], step):
            c1 = min(un.shape[1], c0 + step)
            _, vkn = fit.giao_jk(un[:, c0:c1], dm=None, need_j=False, need_k=True)
            out -= 0.5 * vkn
    return out


def _build_b0_b1(fit, cl, cr, c1l, c1r):
    """Build B^(0)_{P, l r} (naux, nL, nR) and B^(1),x_{P, l r} (3, naux, nL, nR) on GPU.

    Includes both the explicit AO-GIAO derivative G^x_{P, l r} and orbital rotations:
      B^(1),x_{P, l r} = G^x_{P, l r} - B^(0)_P[C^(1),x_l, C^(0)_r] + B^(0)_P[C^(0)_l, C^(1),x_r].
    """
    b0 = fit.mo_tensor(cl, cr).transpose(2, 0, 1).copy()
    g1 = fit.giao_mo_tensor(cl, cr).transpose(0, 3, 1, 2).copy()
    for x in range(3):
        g1[x] -= fit.mo_tensor(c1l[x], cr).transpose(2, 0, 1)
        g1[x] += fit.mo_tensor(cl, c1r[x]).transpose(2, 0, 1)
    return b0, g1


def _phi1_neg(z):
    """Evaluate phi_1(z) = (exp(z) - 1) / z accurately for all real z <= 0."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 1.0e-4
    if np.any(small):
        zs = z[small]
        out[small] = 1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs * (1.0 / 24.0 + zs / 120.0)))
    if np.any(~small):
        zb = z[~small]
        out[~small] = np.expm1(zb) / zb
    return out


def _exp_dd1(a, beta):
    """Exact first divided difference D1[p, q] = (exp(beta*a_p) - exp(beta*a_q)) / (a_p - a_q).

    Requires beta * a_p <= 0 for all p (guaranteed by midpoint energy shift) so no overflow occurs.
    """
    u = beta * a
    umax = np.maximum(u[:, None], u[None, :])
    z = -np.abs(u[:, None] - u[None, :])
    return beta * np.exp(umax) * _phi1_neg(z)


def _phi1_derivs_neg(a, max_k=6):
    """Evaluate I_k(a) = phi_1^(k)(a) = int_0^1 t^k exp(t * a) dt for all a <= 0, k = 0..max_k."""
    a = np.asarray(a, dtype=float)
    out = np.empty((max_k + 1,) + a.shape, dtype=float)
    small = np.abs(a) <= 2.0
    if np.any(small):
        as_ = a[small]
        for k in range(max_k + 1):
            acc = np.zeros_like(as_)
            term = np.ones_like(as_)
            for n in range(25):
                acc += term / (n + k + 1)
                term = term * as_ / (n + 1)
            out[k, small] = acc
    if np.any(~small):
        ab = a[~small]
        eb = np.exp(ab)
        out[0, ~small] = np.expm1(ab) / ab
        for k in range(1, max_k + 1):
            out[k, ~small] = (eb - k * out[k - 1, ~small]) / ab
    return out


def _exp_dd2_vec(ap, ar, aq, beta):
    """Exact second divided difference exp_beta^[2](ap, ar, aq) for scalar ap, aq and 1D array ar."""
    up = beta * ap
    uq = beta * aq
    ur = beta * ar
    hi = np.maximum(up, uq)
    lo = np.minimum(up, uq)
    u1 = np.maximum(hi, ur)
    u3 = np.minimum(lo, ur)
    u2 = (up + uq + ur) - u1 - u3
    a = u2 - u1  # <= 0
    b = u3 - u1  # <= a <= 0
    delta = a - b  # >= 0
    psi = np.empty_like(ur)
    sep = delta > 1.0e-2
    if np.any(sep):
        psi[sep] = (_phi1_neg(a[sep]) - _phi1_neg(b[sep])) / delta[sep]
    if np.any(~sep):
        aa = a[~sep]
        dd = delta[~sep]
        ik = _phi1_derivs_neg(aa, max_k=6)
        # psi_2(a, a - d) = (phi_1(a) - phi_1(a - d)) / d = sum_{k=0}^5 (-1)^k / (k+1)! * phi_1^(k+1)(a) * d^k
        psi[~sep] = (
            ik[1]
            - (1.0 / 2.0) * ik[2] * dd
            + (1.0 / 6.0) * ik[3] * (dd ** 2)
            - (1.0 / 24.0) * ik[4] * (dd ** 3)
            + (1.0 / 120.0) * ik[5] * (dd ** 4)
            - (1.0 / 720.0) * ik[6] * (dd ** 5)
        )
    return (beta * beta) * np.exp(u1) * psi


def _exp_frechet_deriv1(a, a1, q0, q1, beta, d1, e1, dp0):
    """Exact first-order magnetic derivative of the self-adjoint Frechet derivative D exp_beta(A(B))[Q(B)].

    For Hermitian A(B) = diag(a) + i B A1 (A1 real antisymmetric) and Q(B) = Q0 + i B Q1
    (Q0 real symmetric, Q1 real antisymmetric), returns real antisymmetric DP1 such that
    D exp_beta(A(B))[Q(B)] = DP0 + i B DP1 + O(B^2), using exact Daleckii-Krein 1st & 2nd divided differences.
    """
    n = len(a)
    dp1 = d1 * q1
    if n <= 1:
        return np.zeros((n, n), dtype=float)
    # Well-separated pairs (|beta*(a_p - a_q)| > 1e-2): exact O(N^3) BLAS reduction
    # sum_r ((d1[p,r] - d1[r,q]) / (a_p - a_q)) * (A1[p,r] Q0[r,q] + Q0[p,r] A1[r,q])
    num = (e1 @ q0 + dp0 @ a1) - (a1 @ dp0 + q0 @ e1)
    da = a[:, None] - a[None, :]
    sep = np.abs(beta * da) > 1.0e-2
    dp1 = np.where(sep, dp1 + np.divide(num, da, out=np.zeros_like(num), where=sep), dp1)
    # Near-degenerate off-diagonal pairs (p < q, |beta*(a_p - a_q)| <= 1e-2): exact smooth psi_2 evaluation
    p_idx, q_idx = np.where((~sep) & np.triu(np.ones((n, n), dtype=bool), k=1))
    for p, q in zip(p_idx, q_idx):
        w2 = _exp_dd2_vec(a[p], a, a[q], beta)
        val = float(np.dot(w2, a1[p] * q0[:, q] + q0[p] * a1[:, q]))
        dp1[p, q] += val
        dp1[q, p] -= val
    return 0.5 * (dp1 - dp1.T)


def _mp2_response_unreg(b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, mem_budget_mb=2048):
    """Exact non-canonical ground-state and magnetic-response unregularized SCS-RI-MP2 densities and 3-index Gamma.

    Uses the complex Hylleraas functional (Gauss 1993) with spin weights c_os, c_ss:
      t_tilde_{ij}^{ab} = (c_os + c_ss) t_{ij}^{ab} - c_ss t_{ij}^{ba}.
    Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1).
    """
    naux, noc, nv = b0_ia.shape
    alpha = float(c_os + c_ss)
    beta = float(c_ss)
    p0_oo = np.zeros((noc, noc), dtype=float)
    p0_vv = np.zeros((nv, nv), dtype=float)
    gam0 = np.zeros((naux, noc, nv), dtype=float)
    p1_oo = np.zeros((3, noc, noc), dtype=float)
    p1_vv = np.zeros((3, nv, nv), dtype=float)
    gam1 = np.zeros((3, naux, noc, nv), dtype=float)
    if noc == 0 or nv == 0 or (alpha == 0.0 and beta == 0.0):
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    b0_flat = np.ascontiguousarray(b0_ia.reshape(naux, noc * nv))
    b1_flat = [np.ascontiguousarray(b1_ia[x].reshape(naux, noc * nv)) for x in range(3)]
    ev_sum = ev[:, None] + ev[None, :]  # (nv, nv)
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
        # Fast in-core BLAS path: build full t0[k, j, a, b] once
        t0 = np.empty((noc, noc, nv, nv), dtype=float)
        for k in range(noc):
            t0[k] = build_t0_slice(k)
        tt0 = alpha * t0 - beta * t0.transpose(0, 1, 3, 2)
        accum_vv(p0_vv, tt0, t0, 2.0)
        accum_oo(p0_oo, tt0, t0, -2.0)
        for k in range(noc):
            gam0[:, k, :] = 2.0 * (b0_flat @ tt0[k].transpose(0, 2, 1).reshape(noc * nv, nv))
        t0_o_flat = t0.reshape(noc, noc * nv2)
        t0_oo_flat = t0.reshape(noc, noc, nv2)
        for x in range(3):
            f_oo = f1_oo[x]
            f_vv = f1_vv[x]
            # Covariant Fock coupling via direct BLAS matmul:
            # -f_vv @ t0[k,j] - t0[k,j] @ f_vv.T + f_oo.T @ t0 + matmul(f_oo.T, t0[k])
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
            tt1 = alpha * t1 - beta * t1.transpose(0, 1, 3, 2)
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
        # Memory-bounded BLAS tiled path for very large molecules
        bk = max(1, int((mem_budget_mb * (1 << 20)) // (4 * slice_bytes)))
        bk = min(bk, noc)
        for k0 in range(0, noc, bk):
            k1 = min(noc, k0 + bk)
            nb = k1 - k0
            t0_blk = np.empty((nb, noc, nv, nv), dtype=float)
            for idx, k in enumerate(range(k0, k1)):
                t0_blk[idx] = build_t0_slice(k)
            tt0_blk = alpha * t0_blk - beta * t0_blk.transpose(0, 1, 3, 2)
            accum_vv(p0_vv, tt0_blk, t0_blk, 2.0)
            accum_oo(p0_oo, tt0_blk, t0_blk, -2.0)
            for idx, k in enumerate(range(k0, k1)):
                tt0_jba = tt0_blk[idx].transpose(0, 2, 1).reshape(noc * nv, nv)
                gam0[:, k, :] += 2.0 * (b0_flat @ tt0_jba)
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
                tt1_blk = alpha * t1_blk - beta * t1_blk.transpose(0, 1, 3, 2)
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


def _mp2_response(
    b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss,
    kappa=0.0, mem_budget_mb=2048, unreg_fn=None,
):
    """Exact non-canonical ground-state and magnetic-response (kappa-regularized) SCS-RI-MP2 response.

    For kappa == 0.0, evaluates standard unregularized SCS-RI-MP2 (Gauss 1993).
    For kappa > 0.0, evaluates the exact Lee-Head-Gordon kappa-regularized MP2 response
    (Lee & Head-Gordon, JCTC 14, 5203 (2018)) via the exact 3-term exponential identity:
      -(1 - exp(-kappa * D))^2 / D = (-1/D) - 2*(-exp(-kappa*D)/D) + (-exp(-2*kappa*D)/D),
    where exp(-s * D(B)) factorizes exactly onto 3-index tensors
      B_P^(s)(B) = exp(+s F_o(B)) B_P(B) exp(-s F_v(B))   (s = m / 2 in {0, kappa/2, kappa}),
    and the chain rule wrt F_o(B), F_v(B) is evaluated to machine precision via exact Daleckii-Krein
    1st and 2nd divided differences of the matrix exponential.
    When unreg_fn is provided (e.g. fit.mp2_nmr_response), all 3 exponential terms execute on GPU.
    Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1).
    """
    kappa = float(kappa)
    if kappa < 0.0:
        raise ValueError(f"kappa must be non-negative, got {kappa}")

    def _call_unreg(b0, b1):
        if unreg_fn is not None:
            return unreg_fn(b0, b1, eo_act, ev, f1_oo, f1_vv, c_os, c_ss)
        return _mp2_response_unreg(b0, b1, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, mem_budget_mb=mem_budget_mb)

    if kappa == 0.0:
        return _call_unreg(b0_ia, b1_ia)

    naux, noc, nv = b0_ia.shape
    p0_oo = np.zeros((noc, noc), dtype=float)
    p0_vv = np.zeros((nv, nv), dtype=float)
    gam0 = np.zeros((naux, noc, nv), dtype=float)
    p1_oo = np.zeros((3, noc, noc), dtype=float)
    p1_vv = np.zeros((3, nv, nv), dtype=float)
    gam1 = np.zeros((3, naux, noc, nv), dtype=float)
    if noc == 0 or nv == 0 or (c_os == 0.0 and c_ss == 0.0):
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    # Shift energy zero to HOMO-LUMO midpoint so +s*a_o < 0 and -s*a_v < 0 (zero overflow for all kappa)
    mu0 = 0.5 * (float(np.max(eo_act)) + float(np.min(ev)))
    a_o = eo_act - mu0
    a_v = ev - mu0

    # Term m = 0 (weight +1): standard unregularized response
    r0_o, r0_v, rg0, r1_o, r1_v, rg1 = _call_unreg(b0_ia, b1_ia)
    p0_oo += r0_o
    p0_vv += r0_v
    gam0 += rg0
    p1_oo += r1_o
    p1_vv += r1_v
    gam1 += rg1

    # Terms m = kappa (weight -2) and m = 2*kappa (weight +1)
    for m_exp, wt in ((kappa, -2.0), (2.0 * kappa, 1.0)):
        s = 0.5 * m_exp
        eo0 = np.exp(s * a_o)       # (noc,) in (0, 1)
        ev0 = np.exp(-s * a_v)      # (nv,)  in (0, 1)
        d1_o = _exp_dd1(a_o, s)     # (noc, noc)
        d1_v = _exp_dd1(a_v, -s)    # (nv, nv)
        eo1 = d1_o[None, :, :] * f1_oo  # (3, noc, noc)
        ev1 = d1_v[None, :, :] * f1_vv  # (3, nv, nv)

        # Build L(B) = E_o(B) B(B), R(B) = B(B) E_v(B), B_hat(B) = E_o(B) B(B) E_v(B)
        l0 = eo0[None, :, None] * b0_ia
        r0 = b0_ia * ev0[None, None, :]
        bh0 = l0 * ev0[None, None, :]
        l1 = np.empty_like(b1_ia)
        r1 = np.empty_like(b1_ia)
        bh1 = np.empty_like(b1_ia)
        for x in range(3):
            l1[x] = eo0[None, :, None] * b1_ia[x] + np.matmul(eo1[x], b0_ia)
            r1[x] = b1_ia[x] * ev0[None, None, :] + np.matmul(b0_ia, ev1[x])
            bh1[x] = l1[x] * ev0[None, None, :] + np.matmul(l0, ev1[x])

        hp0o, hp0v, hgam0, hp1o, hp1v, hgam1 = _call_unreg(bh0, bh1)

        # Chain rule 1: Gamma^(m)(B) = E_o(B) Gamma_hat(B) E_v(B)
        gam0_m = eo0[None, :, None] * hgam0 * ev0[None, None, :]
        gam1_m = np.empty_like(hgam1)
        for x in range(3):
            gam1_m[x] = (
                (eo0[None, :, None] * hgam1[x] + np.matmul(eo1[x], hgam0)) * ev0[None, None, :]
                + np.matmul(eo0[None, :, None] * hgam0, ev1[x])
            )

        # Chain rule 2: Q_o(B) = sum_P (Gamma_hat_P R_P^dag + R_P Gamma_hat_P^dag),
        #               Delta P_oo(B) = D exp_{+s}(F_o(B))[Q_o(B)]
        hg0_o = hgam0.transpose(1, 0, 2).reshape(noc, naux * nv)
        r0_o_m = r0.transpose(1, 0, 2).reshape(noc, naux * nv)
        t0_o = hg0_o @ r0_o_m.T
        q0_o = t0_o + t0_o.T
        dp0_o = d1_o * q0_o
        dp1_o = np.empty((3, noc, noc), dtype=float)
        for x in range(3):
            hg1_o = hgam1[x].transpose(1, 0, 2).reshape(noc, naux * nv)
            r1_o_m = r1[x].transpose(1, 0, 2).reshape(noc, naux * nv)
            t1_o = hg1_o @ r0_o_m.T - hg0_o @ r1_o_m.T
            q1_o = t1_o - t1_o.T
            dp1_o[x] = _exp_frechet_deriv1(a_o, f1_oo[x], q0_o, q1_o, s, d1_o, eo1[x], dp0_o)

        # Chain rule 3: Q_v(B) = sum_P (L_P^dag Gamma_hat_P + Gamma_hat_P^dag L_P),
        #               Delta P_vv(B) = D exp_{-s}(F_v(B))[Q_v(B)]
        hg0_v = hgam0.reshape(naux * noc, nv)
        l0_v = l0.reshape(naux * noc, nv)
        t0_v = l0_v.T @ hg0_v
        q0_v = t0_v + t0_v.T
        dp0_v = d1_v * q0_v
        dp1_v = np.empty((3, nv, nv), dtype=float)
        for x in range(3):
            hg1_v = hgam1[x].reshape(naux * noc, nv)
            l1_v = l1[x].reshape(naux * noc, nv)
            t1_v = l0_v.T @ hg1_v - l1_v.T @ hg0_v
            q1_v = t1_v - t1_v.T
            dp1_v[x] = _exp_frechet_deriv1(a_v, f1_vv[x], q0_v, q1_v, -s, d1_v, ev1[x], dp0_v)

        p0_oo += wt * (hp0o + dp0_o)
        p0_vv += wt * (hp0v + dp0_v)
        gam0 += wt * gam0_m
        p1_oo += wt * (hp1o + dp1_o)
        p1_vv += wt * (hp1v + dp1_v)
        gam1 += wt * gam1_m

    return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1


def _drpa_response(b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights):
    """Exact non-canonical ground-state and magnetic-response RI-dRPA densities and 3-index Gamma.

    Uses the exact Sylvester / frequency-integration formulation (Burow et al., JCTC 10, 180, 2014)
    extended to first-order complex magnetic perturbations with non-canonical symmetric gauge:
      W_c^(0)(iw) = (I + Pi^(0))^-1 - I,   W_c^(1),x(iw) = -M_0 Pi^(1),x M_0,
    in O(N_omega * N_aux^2 * N_occ * N_virt) cost without any 4-index tensors.
    Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1).
    """
    naux, noc, nv = b0_ia.shape
    p0_oo = np.zeros((noc, noc), dtype=float)
    p0_vv = np.zeros((nv, nv), dtype=float)
    gam0 = np.zeros((naux, noc, nv), dtype=float)
    p1_oo = np.zeros((3, noc, noc), dtype=float)
    p1_vv = np.zeros((3, nv, nv), dtype=float)
    gam1 = np.zeros((3, naux, noc, nv), dtype=float)
    if noc == 0 or nv == 0 or naux == 0:
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    nov = noc * nv
    delta = ev[None, :] - eo_act[:, None]  # (noc, nv) > 0
    b0_2d = np.ascontiguousarray(b0_ia.reshape(naux, nov))
    b1_2d = [np.ascontiguousarray(b1_ia[x].reshape(naux, nov)) for x in range(3)]
    eye_aux = np.eye(naux, dtype=float)

    for w, wt in zip(omegas, weights):
        scale = float(wt) / (2.0 * np.pi)
        denom = delta * delta + w * w
        chi0 = (4.0 * delta / denom).reshape(nov)
        # g = 1 / (delta - i w) = g_r + i g_i (pure real BLAS DGEMM avoids complex ZGEMM & einsum)
        g_r = delta / denom  # (noc, nv)
        g_i = w / denom      # (noc, nv)
        # Ground-state Pi0 and screened interaction Wc0
        b0_chi = b0_2d * chi0[None, :]
        pi0 = b0_chi @ b0_2d.T
        pi0 = 0.5 * (pi0 + pi0.T)
        m0 = np.linalg.inv(eye_aux + pi0)
        wc0 = m0 - eye_aux
        wc0_b0 = (wc0 @ b0_2d).reshape(naux, noc, nv)
        gam0 += scale * (wc0_b0 * chi0.reshape(1, noc, nv))

        # Ground-state unrelaxed 1-RDM via X = g B0 = x_r + i x_i, Y = Wc0 X = y_r + i y_i
        x_r = b0_ia * g_r[None, :, :]
        x_i = b0_ia * g_i[None, :, :]
        x_r_2d = x_r.reshape(naux, nov)
        x_i_2d = x_i.reshape(naux, nov)
        y_r = (wc0 @ x_r_2d).reshape(naux, noc, nv)
        y_i = (wc0 @ x_i_2d).reshape(naux, noc, nv)
        x_r_pa_i = x_r.reshape(naux * noc, nv)
        x_i_pa_i = x_i.reshape(naux * noc, nv)
        y_r_pa_i = y_r.reshape(naux * noc, nv)
        y_i_pa_i = y_i.reshape(naux * noc, nv)
        # P0_vv[a, b] = scale * (-4) * Re(sum_{P,i} Y[P,i,a] X[P,i,b])
        p0_vv += (scale * (-4.0)) * ((y_r_pa_i.T @ x_r_pa_i) - (y_i_pa_i.T @ x_i_pa_i))
        # P0_oo[i, j] = -scale * (-4) * Re(sum_{P,a} Y[P,j,a] X[P,i,a])
        x_r_i_pa = np.ascontiguousarray(x_r.transpose(1, 0, 2).reshape(noc, naux * nv))
        x_i_i_pa = np.ascontiguousarray(x_i.transpose(1, 0, 2).reshape(noc, naux * nv))
        y_r_i_pa = np.ascontiguousarray(y_r.transpose(1, 0, 2).reshape(noc, naux * nv))
        y_i_i_pa = np.ascontiguousarray(y_i.transpose(1, 0, 2).reshape(noc, naux * nv))
        p0_oo -= (scale * (-4.0)) * ((x_r_i_pa @ y_r_i_pa.T) - (x_i_i_pa @ y_i_i_pa.T))

        # First-order magnetic response per Cartesian direction (pure real DGEMM)
        for x in range(3):
            # Covariant (D^(1),x X_P)_{ia} = -sum_b X[P, i, b] F1_vv[a, b] + sum_j F1_oo[j, i] X[P, j, a]
            f_oo_t = f1_oo[x].T
            f_vv_t = f1_vv[x].T
            d1_r = (
                -(x_r_pa_i @ f_vv_t).reshape(naux, noc, nv)
                + (f_oo_t @ x_r_i_pa).reshape(noc, naux, nv).transpose(1, 0, 2)
            )
            d1_i = (
                -(x_i_pa_i @ f_vv_t).reshape(naux, noc, nv)
                + (f_oo_t @ x_i_i_pa).reshape(noc, naux, nv).transpose(1, 0, 2)
            )
            chi1_b0 = (-4.0 * (g_r[None, :, :] * d1_r - g_i[None, :, :] * d1_i)).reshape(naux, nov)
            t_b1 = b0_chi @ b1_2d[x].T
            pi1 = (t_b1 - t_b1.T) + (b0_2d @ chi1_b0.T)
            pi1 = 0.5 * (pi1 - pi1.T)
            wc1 = -(m0 @ pi1 @ m0)
            wc1 = 0.5 * (wc1 - wc1.T)

            # Gamma1[x]
            g1_term = (wc0 @ b1_2d[x] - wc1 @ b0_2d) * chi0[None, :] + (wc0 @ chi1_b0)
            gam1[x] += scale * g1_term.reshape(naux, noc, nv)

            # X1 = g (B1 - D^(1) X), M1 = Wc0 X1 - 0.5 Wc1 X
            u_r = b1_ia[x] - d1_r
            x1_r_2d = (g_r[None, :, :] * u_r + g_i[None, :, :] * d1_i).reshape(naux, nov)
            x1_i_2d = (g_i[None, :, :] * u_r - g_r[None, :, :] * d1_i).reshape(naux, nov)
            m1_r = (wc0 @ x1_r_2d - 0.5 * (wc1 @ x_r_2d)).reshape(naux, noc, nv)
            m1_i = (wc0 @ x1_i_2d - 0.5 * (wc1 @ x_i_2d)).reshape(naux, noc, nv)
            m1_r_pa_i = m1_r.reshape(naux * noc, nv)
            m1_i_pa_i = m1_i.reshape(naux * noc, nv)
            # P1_vv[x, a, b] = -4 Re(sum_{P,i} (M1[P,i,b] X[P,i,a] - X[P,i,b] M1[P,i,a]))
            t_vv = (x_r_pa_i.T @ m1_r_pa_i) - (x_i_pa_i.T @ m1_i_pa_i)
            p1_vv[x] += (scale * (-4.0)) * (t_vv - t_vv.T)
            m1_r_i_pa = m1_r.transpose(1, 0, 2).reshape(noc, naux * nv)
            m1_i_i_pa = m1_i.transpose(1, 0, 2).reshape(noc, naux * nv)
            # P1_oo[x, i, j] = +4 Re(sum_{P,a} (M1[P,i,a] X[P,j,a] - X[P,i,a] M1[P,j,a]))
            t_oo = (m1_r_i_pa @ x_r_i_pa.T) - (m1_i_i_pa @ x_i_i_pa.T)
            p1_oo[x] -= (scale * (-4.0)) * (t_oo - t_oo.T)
    return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1


def _accumulate_gamma_lagrangian(fit, co, co_act, c_core, cv, c1, gam0, gam1,
                                 l0_ai, l1_ai, l0_ic, l1_ic, chunk_virt=128):
    """Add 3-index amplitude contraction L^Gamma_{aI} and L^Gamma_{ic} (0th & 1st order) for one DensityFit."""
    nocc = co.shape[1]
    ncore = c_core.shape[1]
    nv = cv.shape[1]
    naux = fit.naux
    if naux == 0 or co_act.shape[1] == 0 or nv == 0:
        return
    if (_use_gpu_corr() and hasattr(fit, "gamma_lagrangian_nmr") and getattr(fit, "fit_method", "dense") == "dense"
            and not getattr(fit, "direct", False) and not getattr(fit, "work_host", False)
            and c1.shape == (3, fit.nao, fit.nao)):
        dl0_ai, dl1_ai, dl0_ic, dl1_ic = fit.gamma_lagrangian_nmr(co, co_act, c_core, cv, c1, gam0, gam1)
        l0_ai += dl0_ai
        l1_ai += dl1_ai
        if ncore > 0:
            l0_ic += dl0_ic
            l1_ic += dl1_ic
        return
    c1_o = c1[:, :, :nocc]
    c1_act = c1[:, :, ncore:nocc]
    c1_c = c1[:, :, :ncore]
    c1_v = c1[:, :, nocc:]

    # 1) Y_{aI} = sum_{P, j} B_{P, j I} Gamma^*_{P, j a}  (subtracted from L^Gamma_{aI})
    b0_oo, b1_oo = _build_b0_b1(fit, co_act, co, c1_act, c1_o)
    g0_pj_a = gam0.reshape(naux * co_act.shape[1], nv)
    b0_pj_I = b0_oo.reshape(naux * co_act.shape[1], nocc)
    l0_ai -= g0_pj_a.T @ b0_pj_I
    for x in range(3):
        g1_pj_a = gam1[x].reshape(naux * co_act.shape[1], nv)
        b1_pj_I = b1_oo[x].reshape(naux * co_act.shape[1], nocc)
        l1_ai[x] -= (g0_pj_a.T @ b1_pj_I) - (g1_pj_a.T @ b0_pj_I)

    # 2) X_{a i} = sum_{P, b} B_{P, a b} Gamma^*_{P, i b}  (added to L^Gamma_{a, ncore:nocc}; chunked over a)
    g0_i_pb = gam0.transpose(1, 0, 2).reshape(co_act.shape[1], naux * nv)
    g1_i_pb = [gam1[x].transpose(1, 0, 2).reshape(co_act.shape[1], naux * nv) for x in range(3)]
    for a0 in range(0, nv, chunk_virt):
        a1 = min(nv, a0 + chunk_virt)
        nb = a1 - a0
        b0_ab, b1_ab = _build_b0_b1(fit, cv[:, a0:a1], cv, c1_v[:, :, a0:a1], c1_v)
        b0_a_pb = b0_ab.transpose(1, 0, 2).reshape(nb, naux * nv)
        l0_ai[a0:a1, ncore:nocc] += b0_a_pb @ g0_i_pb.T
        for x in range(3):
            b1_a_pb = b1_ab[x].transpose(1, 0, 2).reshape(nb, naux * nv)
            l1_ai[x, a0:a1, ncore:nocc] += (b1_a_pb @ g0_i_pb.T) - (b0_a_pb @ g1_i_pb[x].T)

    # 3) Core-active L^Gamma_{i c} = -sum_{P, b} B^*_{P, c b} Gamma_{P, i b}
    if ncore > 0:
        b0_cb, b1_cb = _build_b0_b1(fit, c_core, cv, c1_c, c1_v)
        b0_c_pb = b0_cb.transpose(1, 0, 2).reshape(ncore, naux * nv)
        l0_ic -= g0_i_pb @ b0_c_pb.T
        for x in range(3):
            b1_c_pb = b1_cb[x].transpose(1, 0, 2).reshape(ncore, naux * nv)
            l1_ic[x] -= (g1_i_pb[x] @ b0_c_pb.T) - (g0_i_pb @ b1_c_pb.T)


def giao_shielding_correlated(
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
    chunk_virt=128,
):
    """Exact analytic GPU correlated GIAO NMR shielding for closed-shell TenXC (LR-dRPA + SR-OS/SS-MP2).

    Parameters
    ----------
    tx : TenXC
        Converged closed-shell TenXC instance (e.g. TenXC.v4(mol)), optionally with implicit
        solvation (tx.solvent) and/or static/polarizable/ML embedding (tx.embedding).
    tol : float or None
        CPHF and Z-vector solver relative tolerance (default 1e-8).
    max_cycle : int
        Maximum PCG iterations for CPHF and Z-vector solvers.
    current_response : bool
        Include Dobson c-mGGA paramagnetic current response in the GKS reference (default False:
        post-SCF LR-dRPA + SR-OS/SS-MP2 already provides the many-body orbital current response).
    include_drpa, include_sr_mp2 : bool
        Toggle post-SCF LR-dRPA and SR-OS/SS-MP2 contributions independently (useful for analysis/tests).
    kappa_mp2 : float or None
        Override Lee-Head-Gordon kappa regularization parameter for SR-OS/SS-MP2 (default float(tx.kappa);
        0.0 selects unregularized MP2, kappa > 0 selects -(1 - exp(-kappa * Delta))^2 / Delta).
    chunk_virt : int
        Virtual-orbital block size for B_{P, ab} contractions (bounds peak memory).
    """
    from .tenxc import imaginary_freq_quadrature, num_core_orbitals

    t_all = time.perf_counter()
    timings = {}
    if not hasattr(tx, "mo_coeff"):
        raise RuntimeError("Run TenXC.kernel() before correlated giao_shielding()")
    if tx.unrestricted or tx.mol.spin != 0:
        raise NotImplementedError("Analytic correlated GIAO-TenXC NMR currently supports closed-shell systems only")
    if abs(float(tx.a_lr_scf) - 1.0) > 1e-12:
        raise NotImplementedError("Analytic correlated GIAO-TenXC NMR requires a_lr_scf == 1.0")
    if tx.xring != "none":
        raise NotImplementedError("Analytic correlated GIAO-TenXC NMR currently supports xring='none'")
    kappa_val = float(tx.kappa) if kappa_mp2 is None else float(kappa_mp2)
    if kappa_val < 0.0:
        raise ValueError(f"kappa_mp2 must be non-negative, got {kappa_val}")
    if tx.sr_mp2_mode != "sr_cross":
        raise NotImplementedError("Analytic correlated GIAO-TenXC NMR currently requires sr_mp2_mode == 'sr_cross'")
    if current_response:
        raise NotImplementedError(
            "current_response=True is not yet combined with correlated Z-vector response; "
            "use current_response=False (recommended for correlated TenXC) or correlated=False for c-TenXC-GKS"
        )

    tol = float(os.environ.get("LOUPDFT_NMR_TOL", 1e-8)) if tol is None else float(tol)
    # A nonlinear external polarizer (MACE-POLAR-1) enters the real Z-vector through central differences of
    # V_emb. It runs in FP32 (1e-7 to 1e-6 relative scatter), so an absolute step of ~1e-6 on D leaves the
    # difference at the noise level: the Z-vector then stalls near a 1e-2 residual (ala4 in water, 360
    # iterations). Step relative to ||D0|| (1e-3 puts the noise at 1e-4 to 1e-3 of the environment response,
    # itself ~1e-2 of the Z-vector operator, and the O(h^2) error near 1e-6), and stop the real
    # Z-vector of an FP32 polarizer at a residual that noise allows (1e-5 changes shieldings by far less than
    # 1e-3 ppm).
    polar_fd_rel = float(os.environ.get("LOUPDFT_POLAR_FD_REL", 1e-3))
    polar_zvec_tol = float(os.environ.get("LOUPDFT_POLAR_ZVEC_TOL", 1e-5))
    tx._ensure_scf_fits()
    mol = tx.mol
    nao = mol.nao
    C = np.asarray(tx.mo_coeff, dtype=float)
    occ = np.asarray(tx.mo_occ, dtype=float)
    e = np.asarray(tx.mo_energy, dtype=float)
    nocc = int(np.count_nonzero(occ > 0))
    nv = nao - nocc
    ncore = num_core_orbitals(mol) if tx.frozen_core else 0
    noc = nocc - ncore
    Co = C[:, :nocc]
    Cv = C[:, nocc:]
    Co_act = C[:, ncore:nocc]
    C_core = C[:, :ncore]
    eo = e[:nocc]
    ev = e[nocc:]
    eo_act = e[ncore:nocc]
    e_core = e[:ncore]
    dm0 = 2.0 * (Co @ Co.T)
    dm0_norm = max(float(np.linalg.norm(dm0)), 1.0)

    fit_j = tx.fit_j
    fit_lr = tx.fit_lr
    omega = float(tx.omega)
    a_sr = float(tx.a_sr_scf)
    w_klr = float(tx.a_lr_scf) - a_sr
    xc_kind = tx.sr_kind
    x_scale = 1.0 - a_sr
    c_scale = float(tx.c_sr_scale)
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
    has_env_resp = (solvent is not None) or emb_has_pe or emb_has_polarizer
    c_ext_far = embedding.far_field_cfit(dm0) if embedding is not None else None

    v_solv_0 = h1_solv_0 = None
    v_emb_0 = h1_emb_0 = None

    try:
        # ---- Step 1: GKS GIAO integrals, magnetic CPHF, and exact first-order orbitals C^(1),x ----
        t0 = time.perf_counter()
        h1_1e = (-0.5 * mol.intor("int1e_giao_irjxp", 3) - mol.intor("int1e_igkin", 3) - mol.intor("int1e_ignuc", 3))
        if mol.has_ecp():
            h1_1e = h1_1e - mol.intor_asymmetric("ECPscalar_ignuc", 3)
        if solvent is not None:
            _, v_s0 = solvent.energy_vmat(dm0, is_final=True)
            v_solv_0 = np.asarray(v_s0, dtype=float)
            h1_solv_0 = np.asarray(solvent.giao_h1(dm0), dtype=float)
            h1_1e = h1_1e + h1_solv_0
        if embedding is not None:
            _, v_e0 = embedding.energy_vmat(dm0, is_final=True)
            v_emb_0 = np.asarray(v_e0, dtype=float)
            h1_emb_0 = np.asarray(embedding.giao_h1(dm0), dtype=float)
            h1_1e = h1_1e + h1_emb_0
        s1 = -mol.intor("int1e_igovlp", 3)
        X_rks = np.sqrt(2.0) * Co
        vxc1 = fit_j.vxc_giao(None, xc_kind, x_scale, c_scale, factors=X_rks, omega=omega)
        vj1, vk1_j = fit_j.giao_jk(Co, dm=dm0, c_ext_far=c_ext_far, need_j=True, need_k=(a_sr != 0.0))
        h1 = h1_1e + vxc1 + vj1
        if a_sr != 0.0 and vk1_j is not None:
            h1 = h1 - 0.5 * a_sr * vk1_j
        if w_klr != 0.0:
            _, vk1_lr = fit_lr.giao_jk(Co, dm=None, need_j=False, need_k=True)
            h1 = h1 - 0.5 * w_klr * vk1_lr

        k_fits = []
        if a_sr != 0.0:
            k_fits.append((fit_j, a_sr))
        if w_klr != 0.0:
            k_fits.append((fit_lr, w_klr))

        # Solve magnetic CPHF for U^x_{vo} and D^(1),x_GKS
        # (antisymmetric D^(1) produces zero charge density, so solvent/embedding response vanishes in apply_a_mag)
        s1oo = Co.T @ s1 @ Co
        d1oo = -2.0 * (Co @ s1oo @ Co.T)
        rhs_cphf = Cv.T @ h1 @ Co - (Cv.T @ s1 @ Co) * eo[None, None, :]
        for fk, wk in k_fits:
            fk.set_k_right(Co)
            fk.set_k_single(False)
            k1_oo = fk.get_k_right([-2.0 * Co @ s1oo[x] for x in range(3)])
            rhs_cphf = rhs_cphf + (Cv.T @ ((-0.5 * wk) * k1_oo) @ Co)
        rhs_cphf = -rhs_cphf
        de = ev[:, None] - eo[None, :]

        def apply_a_mag(u):
            out = de[None] * u
            for fk, wk in k_fits:
                ku = fk.get_k_right([2.0 * Cv @ u[x] for x in range(3)], anti=True)
                out = out + (-0.5 * wk) * (Cv.T @ ku @ Co)
            return out

        if k_fits and nv > 0 and nocc > 0:
            u_vo, it_cphf = _cphf_refined(apply_a_mag, rhs_cphf, de, tol, max_cycle, [fk for fk, _ in k_fits],
                                          verbose=verbose, all_single=cphf_single)
        else:
            u_vo = rhs_cphf / de[None]
            it_cphf = 0

        d1_ov = 2.0 * (Cv @ u_vo @ Co.T)
        d1_ov = d1_ov - d1_ov.transpose(0, 2, 1)
        d1_gks = d1_ov + d1oo

        # Full AO first-order Fock matrix F^(1),x_AO (exact FP64)
        f1_ao = h1.copy()
        for fk, wk in k_fits:
            fk.set_k_single(False)
            k_oo = fk.get_k_right([-2.0 * Co @ s1oo[x] for x in range(3)])
            k_ov = fk.get_k_right([2.0 * Cv @ u_vo[x] for x in range(3)], anti=True)
            f1_ao = f1_ao - 0.5 * wk * (k_oo + k_ov)

        # First-order orbital rotation U^x (non-canonical symmetric gauge in act-act & virt-virt; canonical core-act)
        s1_mo = np.einsum("mp,xmn,nq->xpq", C, s1, C, optimize=True)
        f1_mo = np.einsum("mp,xmn,nq->xpq", C, f1_ao, C, optimize=True)
        u_full = -0.5 * s1_mo
        u_full[:, nocc:, :nocc] = u_vo
        u_full[:, :nocc, nocc:] = (u_vo + s1_mo[:, nocc:, :nocc]).transpose(0, 2, 1)
        if ncore > 0 and noc > 0:
            de_ic = eo_act[:, None] - e_core[None, :]
            u_ic = -(f1_mo[:, ncore:nocc, :ncore] - s1_mo[:, ncore:nocc, :ncore] * e_core[None, None, :]) / de_ic[None]
            u_full[:, ncore:nocc, :ncore] = u_ic
            u_full[:, :ncore, ncore:nocc] = (u_ic + s1_mo[:, ncore:nocc, :ncore]).transpose(0, 2, 1)

        # Perturbed MO Fock matrix F_cal^(1),x = F^(1),x_MO - U^(x)T eps + eps U^x (antisymmetric)
        f1_cal = f1_mo - u_full.transpose(0, 2, 1) * e[None, None, :] + e[None, :, None] * u_full
        f1_cal = 0.5 * (f1_cal - f1_cal.transpose(0, 2, 1))
        c1 = np.einsum("mp,xpq->xmq", C, u_full, optimize=True)
        timings["gks_cphf"] = time.perf_counter() - t0
        timings["cphf_iterations"] = it_cphf

        # Per-atom 1e magnetic integrals: GPU NuclearShielding contraction (fit_j.giao_nuclei) when available,
        # falling back to CPU libcint _atom_terms otherwise.
        t0 = time.perf_counter()
        use_gpu_nuclei = hasattr(fit_j, "giao_nuclei")
        if use_gpu_nuclei:
            dia_gks, para_gks = fit_j.giao_nuclei(dm0, d1_gks)
            h01 = None
        else:
            dia_gks, h01 = _atom_terms(mol.copy(), dm0, keep_h01=True)
            para_gks = np.einsum("ayuv,xvu->axy", h01, d1_gks, optimize=True)
        timings["int1e_atom"] = time.perf_counter() - t0

        # ---- Step 2: Correlation densities P^(2)(0/1) & 3-index Gamma^(0/1) on GPU/CPU ----
        # Build auxmol_corr fits sequentially (full then LR) and free immediately to minimize peak VRAM.
        t0 = time.perf_counter()
        p0_oo = np.zeros((noc, noc), dtype=float)
        p0_vv = np.zeros((nv, nv), dtype=float)
        p1_oo = np.zeros((3, noc, noc), dtype=float)
        p1_vv = np.zeros((3, nv, nv), dtype=float)
        l0_ai = np.zeros((nv, nocc), dtype=float)
        l1_ai = np.zeros((3, nv, nocc), dtype=float)
        l0_ic = np.zeros((noc, ncore), dtype=float)
        l1_ic = np.zeros((3, noc, ncore), dtype=float)

        f1_oo_act = f1_cal[:, ncore:nocc, ncore:nocc]
        f1_vv = f1_cal[:, nocc:, nocc:]
        c1_act = c1[:, :, ncore:nocc]
        c1_v = c1[:, :, nocc:]

        c_os = float(tx.c_sr_os) if include_sr_mp2 else 0.0
        c_ss = float(tx.c_sr_ss) if include_sr_mp2 else 0.0
        do_mp2 = include_sr_mp2 and (c_os != 0.0 or c_ss != 0.0) and noc > 0 and nv > 0
        do_drpa = include_drpa and noc > 0 and nv > 0
        df_corr_t = 0.0

        # 2a) Full-range SR-OS/SS-MP2 (+c_os, +c_ss on fit_corr_full)
        if do_mp2:
            fit_corr_full = None
            try:
                if tx.auxmol_corr is not None:
                    from .gto import DensityFit
                    t_cf = time.perf_counter()
                    fit_corr_full = DensityFit(mol, tx.auxmol_corr, fit_method="dense", gpus=tx._fit_gpus,
                                               omega=0.0, grid_gib=0.0, _require_stored=True)
                    df_corr_t += time.perf_counter() - t_cf
                else:
                    fit_corr_full = fit_j
                b0_f, b1_f = _build_b0_b1(fit_corr_full, Co_act, Cv, c1_act, c1_v)
                mp2_fn_f = (
                    fit_corr_full.mp2_nmr_response
                    if (_use_gpu_corr() and hasattr(fit_corr_full, "mp2_nmr_response"))
                    else None
                )
                p0o, p0v, g0_f, p1o, p1v, g1_f = _mp2_response(
                    b0_f, b1_f, eo_act, ev, f1_oo_act, f1_vv, c_os, c_ss,
                    kappa=kappa_val, unreg_fn=mp2_fn_f,
                )
                p0_oo += p0o
                p0_vv += p0v
                p1_oo += p1o
                p1_vv += p1v
                _accumulate_gamma_lagrangian(fit_corr_full, Co, Co_act, C_core, Cv, c1, g0_f, g1_f,
                                             l0_ai, l1_ai, l0_ic, l1_ic, chunk_virt=chunk_virt)
                del b0_f, b1_f, g0_f, g1_f
            finally:
                if tx.auxmol_corr is not None and fit_corr_full is not None:
                    from ._lib import release_cached_devices
                    if hasattr(fit_corr_full, "close"):
                        fit_corr_full.close()
                    del fit_corr_full
                    release_cached_devices()

        # 2b) Long-range dRPA (+1) and LR-OS/SS-MP2 (-c_os, -c_ss) on fit_corr_lr
        if do_drpa or do_mp2:
            fit_corr_lr = None
            try:
                if tx.auxmol_corr is not None:
                    from .gto import DensityFit
                    t_cf = time.perf_counter()
                    fit_corr_lr = DensityFit(mol, tx.auxmol_corr, fit_method="dense", gpus=tx._fit_gpus,
                                             omega=omega, lindep=tx.lindep_lr, grid_gib=0.0,
                                             compress=tx.lr_compress, _require_stored=True)
                    df_corr_t += time.perf_counter() - t_cf
                else:
                    fit_corr_lr = fit_lr
                b0_l, b1_l = _build_b0_b1(fit_corr_lr, Co_act, Cv, c1_act, c1_v)
                naux_l = fit_corr_lr.naux
                g0_l = np.zeros((naux_l, noc, nv), dtype=float)
                g1_l = np.zeros((3, naux_l, noc, nv), dtype=float)
                if do_drpa:
                    dmin = float(ev[0] - eo_act[-1])
                    dmax = float(ev[-1] - eo_act[0])
                    omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
                    if _use_gpu_corr() and hasattr(fit_corr_lr, "drpa_nmr_response"):
                        p0o, p0v, g0_r, p1o, p1v, g1_r = fit_corr_lr.drpa_nmr_response(
                            b0_l, b1_l, eo_act, ev, f1_oo_act, f1_vv, omegas, weights)
                    else:
                        p0o, p0v, g0_r, p1o, p1v, g1_r = _drpa_response(
                            b0_l, b1_l, eo_act, ev, f1_oo_act, f1_vv, omegas, weights)
                    p0_oo += p0o
                    p0_vv += p0v
                    p1_oo += p1o
                    p1_vv += p1v
                    g0_l += g0_r
                    g1_l += g1_r
                if do_mp2:
                    mp2_fn_l = (
                        fit_corr_lr.mp2_nmr_response
                        if (_use_gpu_corr() and hasattr(fit_corr_lr, "mp2_nmr_response"))
                        else None
                    )
                    p0o, p0v, g0_m, p1o, p1v, g1_m = _mp2_response(
                        b0_l, b1_l, eo_act, ev, f1_oo_act, f1_vv, -c_os, -c_ss,
                        kappa=kappa_val, unreg_fn=mp2_fn_l,
                    )
                    p0_oo += p0o
                    p0_vv += p0v
                    p1_oo += p1o
                    p1_vv += p1v
                    g0_l += g0_m
                    g1_l += g1_m
                _accumulate_gamma_lagrangian(fit_corr_lr, Co, Co_act, C_core, Cv, c1, g0_l, g1_l,
                                             l0_ai, l1_ai, l0_ic, l1_ic, chunk_virt=chunk_virt)
                del b0_l, b1_l, g0_l, g1_l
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

        # ---- Step 3: Ground-state Real Z-Vector (0th-order orbital relaxation) ----
        t0 = time.perf_counter()
        z0_ca = np.zeros((noc, ncore), dtype=float)
        if ncore > 0 and noc > 0:
            z0_ca = -l0_ic / (eo_act[:, None] - e_core[None, :])

        d_unrel_0 = Co_act @ p0_oo @ Co_act.T + Cv @ p0_vv @ Cv.T
        if ncore > 0 and noc > 0:
            d_ca_0 = Co_act @ z0_ca @ C_core.T
            d_unrel_0 = d_unrel_0 + d_ca_0 + d_ca_0.T

        use_gpu_fxc = (_use_gpu_corr() and hasattr(fit_j, "fxc_set_ref")
                       and len(getattr(fit_j, "gpus", ())) <= 1)
        if use_gpu_fxc:
            fit_j.fxc_set_ref(X_rks)

        def fxc_apply_sym(mat):
            norm = float(np.linalg.norm(mat))
            if norm < 1e-18:
                return np.zeros_like(mat)
            h = 1.0e-6 / max(norm, 1.0)
            if use_gpu_fxc:
                return fit_j.fxc_apply(kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega, dm_delta=mat, h=h)
            _, _, vp = fit_j.vxc(dm=dm0 + h * mat, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega)
            _, _, vm = fit_j.vxc(dm=dm0 - h * mat, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega)
            return (vp - vm) / (2.0 * h)

        def fxc_apply_ov_right(z_mat, cx):
            # Returns (f_xc[Cv Z Co^T + Co Z^T Cv^T] @ Co) directly on GPU (O(nao * nocc * ngrid))
            norm = float(np.linalg.norm(z_mat))
            if norm < 1e-18:
                return np.zeros((nao, nocc), dtype=float)
            h = 1.0e-6 / max(norm, 1.0)
            if use_gpu_fxc:
                return fit_j.fxc_apply(kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega,
                                       dx=cx, dy=Co, h=h, proj_right=True)
            dz = 0.5 * h * cx
            xp = np.sqrt(2.0) * (Co + dz)
            xm = np.sqrt(2.0) * (Co - dz)
            _, _, vp = fit_j.vxc(None, xc_kind, x_scale, c_scale, factors=xp, omega=omega)
            _, _, vm = fit_j.vxc(None, xc_kind, x_scale, c_scale, factors=xm, omega=omega)
            return ((vp - vm) / (2.0 * h)) @ Co

        def env_apply_sym(mat):
            """Linear response d(V_solv + V_emb)/dD [mat] for a real symmetric AO density perturbation."""
            if not has_env_resp:
                return 0.0
            norm = float(np.linalg.norm(mat))
            if norm < 1e-18:
                return np.zeros_like(mat)
            out = np.zeros_like(mat)
            if solvent is not None:
                # ImplicitSolvent (SwIG PCM/COSMO/IEF-PCM/SS(V)PE/SMD and ddCOSMO/ddPCM) is strictly affine in D.
                # Scaling ||s*mat|| == ||dm0|| avoids both subtraction cancellation and iterative solver noise.
                s = dm0_norm / norm
                _, vp = solvent.energy_vmat(dm0 + s * mat, is_final=False)
                out += (np.asarray(vp, dtype=float) - v_solv_0) / s
            if emb_has_pe:
                # Track 3B variational Thole-damped PE is strictly affine in D.
                s = dm0_norm / norm
                _, vp = embedding.energy_vmat(dm0 + s * mat, is_final=False)
                out += (np.asarray(vp, dtype=float) - v_emb_0) / s
            elif emb_has_polarizer:
                # Track 3A external polarizer (e.g. MACE-POLAR) may be nonlinear in D -> central FD, with a step
                # relative to ||D0|| that stays well above the polarizer's FP32 noise (see polar_fd_rel).
                h = polar_fd_rel * dm0_norm / norm
                _, vp = embedding.energy_vmat(dm0 + h * mat, is_final=False)
                _, vm = embedding.energy_vmat(dm0 - h * mat, is_final=False)
                out += (np.asarray(vp, dtype=float) - np.asarray(vm, dtype=float)) / (2.0 * h)
            return 0.5 * (out + out.T)

        k_chunk = max(16, min(nocc, 64))
        giao_chunk = max(8, min(nocc, 32))

        def h0_sym(mat, return_k=False):
            out = fit_j.get_j(mat) + fxc_apply_sym(mat) + env_apply_sym(mat)
            k_part = np.zeros_like(mat)
            if a_sr != 0.0:
                k_part -= 0.5 * a_sr * _k_sym(fit_j, mat, max_cols=k_chunk)
            if w_klr != 0.0:
                k_part -= 0.5 * w_klr * _k_sym(fit_lr, mat, max_cols=k_chunk)
            out = 0.5 * (out + out.T + k_part + k_part.T)
            if return_k:
                return out, 0.5 * (k_part + k_part.T)
            return out

        a0_unrel, k0_unrel = h0_sym(d_unrel_0, return_k=True)
        # only a polarizer that declares an FP32 noise floor (PolarMacePolarizer.recommended_conv_tol_ha) gets the
        # looser real Z-vector tolerance; an FP64 polarizer keeps tol
        noisy_polarizer = emb_has_polarizer and getattr(embedding.polarizer, "recommended_conv_tol_ha", None) is not None
        tol_z0 = max(tol, polar_zvec_tol) if noisy_polarizer else tol
        rhs_z0 = -(l0_ai + 2.0 * (Cv.T @ a0_unrel @ Co))

        def apply_z0(z_arr):
            z_mat = z_arr[0]
            cx = Cv @ z_mat
            dm_z = cx @ Co.T
            dm_z = dm_z + dm_z.T
            h_z_co = fit_j.get_j(dm_z) @ Co + fxc_apply_ov_right(z_mat, cx)
            if has_env_resp:
                h_z_co = h_z_co + env_apply_sym(dm_z) @ Co
            for fk, wk in k_fits:
                # K[Cv Z Co^T + Co Z^T Cv^T] = K[(Cv Z) Co^T] + K[(Cv Z) Co^T]^T
                kz = fk.get_k_right([cx], anti=False)[0]
                h_z_co -= 0.5 * wk * ((kz + kz.T) @ Co)
            return (de * z_mat + 2.0 * (Cv.T @ h_z_co))[None, :, :]

        for fk, _ in k_fits:
            fk.set_k_single(False)
        fit_j.set_k_single(False)
        if use_gpu_fxc and cphf_single and nv > 0 and nocc > 0:
            # Mixed-precision PCG with exact FP64 outer residual refinement (same contract as gks_cphf & zvec_imag)
            z0_fits = [fit_j] + [fk for fk, _ in k_fits if fk is not fit_j]
            z0_sol, it_z0 = _cphf_refined(apply_z0, rhs_z0[None, :, :], de, tol_z0, max_cycle, z0_fits,
                                          verbose=verbose, all_single=False)
        else:
            z0_sol, it_z0, _ = _pcg(apply_z0, rhs_z0[None, :, :], de, tol_z0, max_cycle, verbose=verbose)
        z0 = z0_sol[0]
        cx_z0 = Cv @ z0
        d_z0_vo = cx_z0 @ Co.T
        d_corr_0 = d_unrel_0 + d_z0_vo + d_z0_vo.T
        # Reuse exact K[d_unrel_0] + low-rank K[d_z0] via get_k_right (saves full-rank get_k on d_corr_0!)
        if _use_gpu_corr() and k_fits:
            k0_tot = k0_unrel.copy()
            for fk, wk in k_fits:
                kz0 = fk.get_k_right([cx_z0], anti=False)[0]
                k0_tot -= 0.5 * wk * (kz0 + kz0.T)
            a0_tot = fit_j.get_j(d_corr_0) + fxc_apply_sym(d_corr_0) + env_apply_sym(d_corr_0) + k0_tot
            a0_tot = 0.5 * (a0_tot + a0_tot.T)
        else:
            a0_tot = h0_sym(d_corr_0)
        timings["zvec_real"] = time.perf_counter() - t0
        timings["zvec_real_iterations"] = it_z0
        timings["zvec_real_tol"] = tol_z0

        # ---- Step 4: First-Order Magnetic Imaginary Z-Vector ----
        t0 = time.perf_counter()
        z1_ca = np.zeros((3, noc, ncore), dtype=float)
        if ncore > 0 and noc > 0:
            de_ic = eo_act[:, None] - e_core[None, :]
            f1_cc = f1_cal[:, :ncore, :ncore]
            for x in range(3):
                rhs_ic = l1_ic[x] + f1_oo_act[x] @ z0_ca - z0_ca @ f1_cc[x]
                z1_ca[x] = -rhs_ic / de_ic

        # Assemble P^(0)_MO (symmetric) and P^(1),unrel+ca_MO (antisymmetric)
        p0_mo = np.zeros((nao, nao), dtype=float)
        p0_mo[ncore:nocc, ncore:nocc] = p0_oo
        p0_mo[nocc:, nocc:] = p0_vv
        p0_mo[nocc:, :nocc] = z0
        p0_mo[:nocc, nocc:] = z0.T
        if ncore > 0 and noc > 0:
            p0_mo[ncore:nocc, :ncore] = z0_ca
            p0_mo[:ncore, ncore:nocc] = z0_ca.T

        m1_known = np.zeros((3, nao, nao), dtype=float)
        for x in range(3):
            p1_mo = np.zeros((nao, nao), dtype=float)
            p1_mo[ncore:nocc, ncore:nocc] = p1_oo[x]
            p1_mo[nocc:, nocc:] = p1_vv[x]
            if ncore > 0 and noc > 0:
                p1_mo[ncore:nocc, :ncore] = z1_ca[x]
                p1_mo[:ncore, ncore:nocc] = -z1_ca[x].T
            d_rot = c1[x] @ p0_mo @ C.T
            d_rot = d_rot - d_rot.T
            m1_known[x] = d_rot + C @ p1_mo @ C.T

        # Explicit GIAO derivative of Fock operator applied to M^(0) = D_corr_0:
        # A^(1),x_giao[M0] = J^(1),x[M0] - 0.5 a_sr K_full^(1),x[M0] - 0.5 w_klr K_lr^(1),x[M0]
        #                  + dV_xc^(1),x/dD [M0] + dV_solv^(1),x/dD [M0] + dV_emb^(1),x/dD [M0]
        vj1_m0, _ = fit_j.giao_jk(None, dm=d_corr_0, need_j=True, need_k=False)
        a1_known = vj1_m0.copy()
        if a_sr != 0.0:
            a1_known -= 0.5 * a_sr * _giao_k_sym(fit_j, d_corr_0, max_cols=giao_chunk)
        if w_klr != 0.0:
            a1_known -= 0.5 * w_klr * _giao_k_sym(fit_lr, d_corr_0, max_cols=giao_chunk)

        # Fused GPU fxc_giao + exact/FD solvent & embedding GIAO derivative along M0
        # (essential for exact gauge-origin invariance!)
        m0_norm = float(np.linalg.norm(d_corr_0))
        if m0_norm > 1e-18:
            h = 1.0e-6 / max(m0_norm, 1.0)
            if use_gpu_fxc:
                a1_known += fit_j.fxc_giao(d_corr_0, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega, h=h)
            else:
                v1p = fit_j.vxc_giao(dm=dm0 + h * d_corr_0, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega)
                v1m = fit_j.vxc_giao(dm=dm0 - h * d_corr_0, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega)
                a1_known += (v1p - v1m) / (2.0 * h)
            if solvent is not None:
                s = dm0_norm / m0_norm
                h1_sp = np.asarray(solvent.giao_h1(dm0 + s * d_corr_0), dtype=float)
                a1_known += (h1_sp - h1_solv_0) / s
            if emb_has_pe:
                s = dm0_norm / m0_norm
                embedding.energy_vmat(dm0 + s * d_corr_0, is_final=False)
                h1_ep = np.asarray(embedding.giao_h1(dm0 + s * d_corr_0), dtype=float)
                a1_known += (h1_ep - h1_emb_0) / s
            elif emb_has_polarizer:
                hp = polar_fd_rel * dm0_norm / m0_norm   # FP32 polarizer: relative step (see polar_fd_rel)
                embedding.energy_vmat(dm0 + hp * d_corr_0, is_final=False)
                h1_ep = np.asarray(embedding.giao_h1(dm0 + hp * d_corr_0), dtype=float)
                embedding.energy_vmat(dm0 - hp * d_corr_0, is_final=False)
                h1_em = np.asarray(embedding.giao_h1(dm0 - hp * d_corr_0), dtype=float)
                a1_known += (h1_ep - h1_em) / (2.0 * hp)

        # Response of K_0 to M1_known[x] (antisymmetric M1 induces zero J, XC, solvent, or embedding response)
        for x in range(3):
            if a_sr != 0.0:
                a1_known[x] -= 0.5 * a_sr * _k_anti(fit_j, m1_known[x], max_cols=k_chunk)
            if w_klr != 0.0:
                a1_known[x] -= 0.5 * w_klr * _k_anti(fit_lr, m1_known[x], max_cols=k_chunk)

        # Assemble RHS for magnetic Z^(1),x_{aI}
        f1_oo_all = f1_cal[:, :nocc, :nocc]
        rhs_z1 = np.zeros((3, nv, nocc), dtype=float)
        for x in range(3):
            term_f = f1_vv[x] @ z0 - z0 @ f1_oo_all[x]
            term_h = 2.0 * (-c1_v[x].T @ a0_tot @ Co + Cv.T @ a0_tot @ c1[x, :, :nocc] + Cv.T @ a1_known[x] @ Co)
            rhs_z1[x] = -(l1_ai[x] + term_f + term_h)

        # Reuse the exact magnetic CPHF operator apply_a_mag for Z^(1),x!
        if k_fits and nv > 0 and nocc > 0:
            z1, it_z1 = _cphf_refined(apply_a_mag, rhs_z1, de, tol, max_cycle, [fk for fk, _ in k_fits],
                                      verbose=verbose, all_single=cphf_single)
        else:
            z1 = rhs_z1 / de[None]
            it_z1 = 0

        d_corr_1 = m1_known.copy()
        for x in range(3):
            dz = Cv @ z1[x] @ Co.T
            d_corr_1[x] += dz - dz.T
        timings["zvec_imag"] = time.perf_counter() - t0
        timings["zvec_imag_iterations"] = it_z1

        # ---- Step 5: Assemble total shielding tensors (ppm) ----
        t0 = time.perf_counter()
        if use_gpu_nuclei:
            d_corr_0_sym = 0.5 * (d_corr_0 + d_corr_0.T)
            d_corr_1_anti = 0.5 * (d_corr_1 - d_corr_1.transpose(0, 2, 1))
            dia_corr, para_corr = fit_j.giao_nuclei(d_corr_0_sym, d_corr_1_anti)
        else:
            dia_corr, _ = _atom_terms(mol.copy(), d_corr_0, keep_h01=False)
            para_corr = np.einsum("ayuv,xvu->axy", h01, d_corr_1, optimize=True)
        ppm = ALPHA ** 2 * 1e6
        sig_gks = (dia_gks + para_gks) * ppm
        sig_corr = (dia_corr + para_corr) * ppm
        sig_tot = sig_gks + sig_corr
        timings["assemble"] = time.perf_counter() - t0
        timings["total"] = time.perf_counter() - t_all
    finally:
        # Restore cached solvent/embedding reaction-field state to converged SCF density dm0
        if solvent is not None and getattr(solvent, "_engine", None) is not None:
            solvent.energy_vmat(dm0, is_final=True)
        if embedding is not None and (emb_has_pe or emb_has_polarizer) and getattr(embedding, "_engine", None) is not None:
            embedding.energy_vmat(dm0, is_final=True)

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
            timings=timings,
        )
    return sig_tot
