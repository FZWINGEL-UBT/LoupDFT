"""Analytic GPU correlated GIAO NMR shielding for closed-shell TenXC (LR-dRPA / AC-SOSEX / AXK + SR-OS/SS-MP2).

Computes the exact second derivative of the total TenXC energy
    E_tot(B, m) = E_GKS(B, m) + E_dRPA^LR(B, m) + E_xring^LR(B, m)
                  + c_sr_os (E_OS^full - E_OS^LR) + c_sr_ss (E_SS^full - E_SS^LR)
with respect to the external magnetic field B and nuclear magnetic moments m using the
non-canonical symmetric-gauge complex Lagrangian formulation, supporting exact Casida/ACFD dRPA,
LR-AC-SOSEX / LR-AXK exchange rings, Lee-Head-Gordon kappa-regularized and Shee-Head-Gordon
sigma^2-regularized SR-MP2, implicit continuum solvation (C-PCM / COSMO / IEF-PCM / SS(V)PE /
SMD / ddCOSMO / ddPCM), static / polarizable / ML-polarizer embedding, and multi-GPU execution:
  - Gauss, J. Chem. Phys. 99, 3629 (1993) (GIAO-MP2 non-canonical magnetic response)
  - Loibl & Schutz, J. Chem. Phys. 137, 084107 (2012) (RI/DF GIAO-MP2)
  - Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA analytic response)
  - Stoychev, Auer & Neese, J. Chem. Theory Comput. 14, 4756 (2018) (GIAO double-hybrid DFT)
  - Lee & Head-Gordon, J. Chem. Theory Comput. 14, 5203 (2018) (kappa-regularized MP2)
  - Shee, Loipersberger, Rettig, Lee & Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021) (sigma^2-MP2)
  - Henderson & Scuseria, Mol. Phys. 108, 2511 (2010); Jansen, Liu & Angyan, J. Chem. Phys. 133, 154106 (2010) (AC-SOSEX)
  - Bates & Furche, J. Chem. Phys. 139, 171103 (2013) (AXK exchange kernel)
  - York & Karplus, J. Phys. Chem. A 103, 11060 (1999); Lange & Herbert, J. Chem. Phys. 133, 244111 (2010) (SwIG PCM)
  - Cances, Maday & Stamm, J. Chem. Phys. 139, 054111 (2013) (ddCOSMO)
  - Olsen, Aidas & Kongsted, J. Chem. Theory Comput. 6, 3721 (2010) (Polarizable Embedding)
"""

from __future__ import annotations

import inspect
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


def _polarizer_fd(embedding, coupled_pcm, dm, direction, h, *, giao=False):
    """A droplet's PCM potential inherits the polarizer's nonlinearity. Differentiate
    both at the same +/- densities, not PCM alone with an order-one affine step."""
    def evaluate(d):
        _, v = embedding.energy_vmat(d, is_final=coupled_pcm is not None)
        if giao:
            v = embedding.giao_h1(d)
        v = np.asarray(v, dtype=float)
        if coupled_pcm is not None:
            vs = coupled_pcm.giao_h1(d) if giao else coupled_pcm.energy_vmat(d, is_final=True)[1]
            v = v + vs
        return v

    delta = h * direction
    return (evaluate(dm + delta) - evaluate(dm - delta)) / (2.0 * h)


def _use_gpu_corr():
    return os.environ.get("LOUPDFT_NMR_GPU_CORR", "1") != "0"


def _resolve_reg_params(tx, kappa_mp2=None, sigma2_mp2=None, reg_mode=None):
    """Resolve MP2 denominator regularization (reg_kind, reg_param).

    Returns (reg_kind, reg_param) where reg_kind is:
      0 = none (1 / D)
      1 = kappa ((1 - exp(-kappa * D))^2 / D)
      2 = sigma2_p1 ((1 - exp(-sigma2 * D^2)) / D)
      3 = sigma2_p2 ((1 - exp(-sigma2 * D^2))^2 / D)
    """
    if kappa_mp2 is None and sigma2_mp2 is None and reg_mode is None:
        rk = int(getattr(tx, "_reg_kind", 0))
        rp = float(getattr(tx, "_reg_param", 0.0))
        if rk == 0 and float(getattr(tx, "kappa", 0.0)) > 0.0:
            rk, rp = 1, float(tx.kappa)
        return rk, rp

    tx_mode = str(getattr(tx, "reg_mode", "auto"))
    if reg_mode is None:
        if kappa_mp2 is not None and sigma2_mp2 is None:
            mode = "auto"
        elif sigma2_mp2 is not None and kappa_mp2 is None:
            mode = tx_mode if tx_mode in ("sigma2_p1", "sigma2_p2") else "auto"
        else:
            mode = tx_mode
    else:
        mode = str(reg_mode)

    if mode not in ("auto", "none", "kappa", "sigma2_p1", "sigma2_p2"):
        raise ValueError(
            f"reg_mode must be one of ('auto', 'none', 'kappa', 'sigma2_p1', 'sigma2_p2'), got {mode!r}"
        )

    if kappa_mp2 is not None and sigma2_mp2 is None:
        kap = float(kappa_mp2)
        sig2 = 0.0
    elif sigma2_mp2 is not None and kappa_mp2 is None:
        kap = 0.0
        sig2 = float(sigma2_mp2)
    else:
        kap = float(getattr(tx, "kappa", 0.0)) if kappa_mp2 is None else float(kappa_mp2)
        sig2 = float(getattr(tx, "sigma2", 0.0)) if sigma2_mp2 is None else float(sigma2_mp2)

    if kap < 0.0 or sig2 < 0.0:
        raise ValueError(f"kappa_mp2 and sigma2_mp2 must be non-negative, got kappa={kap}, sigma2={sig2}")
    if kap > 0.0 and sig2 > 0.0:
        raise ValueError("cannot specify both kappa_mp2 > 0 and sigma2_mp2 > 0 simultaneously")

    if mode == "auto":
        if sig2 > 0.0:
            return 2, sig2
        if kap > 0.0:
            return 1, kap
        return 0, 0.0
    if mode == "none":
        return 0, 0.0
    if mode == "kappa":
        return (1, kap) if kap > 0.0 else (0, 0.0)
    if mode == "sigma2_p1":
        return (2, sig2) if sig2 > 0.0 else (0, 0.0)
    return (3, sig2) if sig2 > 0.0 else (0, 0.0)


def _resolve_xring_mode(tx):
    """Map tx.xring to NmrXringMode: 0='none', 1='sosex', 2='axk'."""
    xring = str(getattr(tx, "xring", "none"))
    if xring == "none":
        return 0
    if xring == "sosex":
        return 1
    if xring == "axk":
        return 2
    raise NotImplementedError(f"Analytic correlated GIAO-TenXC NMR does not support xring={xring!r}")


def _resolve_complex_rpa_mode(tx, complex_rpa_mode=None, *, reg_kind=0):
    """Select complex dRPA response mode: 0 (legacy v4 Hermitized) or 1 (exact Casida/ACFD)."""
    xring = str(getattr(tx, "xring", "none"))
    if complex_rpa_mode is not None:
        mode = int(complex_rpa_mode)
        if mode not in (0, 1):
            raise ValueError(f"complex_rpa_mode must be 0 or 1, got {complex_rpa_mode!r}")
        if xring != "none" and mode != 1:
            raise ValueError(f"xring={xring!r} requires complex_rpa_mode=1 (exact Casida/ACFD)")
        return mode
    explicit = getattr(tx, "complex_rpa_mode", None)
    if explicit is not None:
        mode = int(explicit)
        if xring != "none" and mode != 1:
            raise ValueError(f"xring={xring!r} requires complex_rpa_mode=1 (exact Casida/ACFD)")
        return mode
    if (xring != "none" or reg_kind in (2, 3) or float(getattr(tx, "sigma2", 0.0)) > 0.0
            or getattr(tx, "sr_corr", "drpa") in ("sosex", "axk", "drpa_damp")):
        return 1
    return 0


def _resolve_ncore(tx, frozen_core=None):
    """Resolve frozen-core doubly-occupied orbital count with optional per-call override."""
    from .tenxc import num_core_orbitals

    if frozen_core is None:
        if getattr(tx, "ncore", None) is not None:
            return max(0, int(tx.ncore))
        return num_core_orbitals(tx.mol) if getattr(tx, "frozen_core", False) else 0
    if isinstance(frozen_core, bool):
        return num_core_orbitals(tx.mol) if frozen_core else 0
    if isinstance(frozen_core, str):
        key = frozen_core.strip().lower()
        if key == "auto":
            return num_core_orbitals(tx.mol)
        if key in ("none", "false", "0"):
            return 0
        raise ValueError(f"Invalid frozen_core={frozen_core!r}")
    return max(0, int(frozen_core))


def _resolve_response_gpus(tx, response_gpus=None):
    """Resolve optional multi-GPU frequency-node worker ordinals for correlated NMR."""
    gpus = getattr(tx, "response_gpus", None) if response_gpus is None else response_gpus
    if gpus is None:
        return None
    from .gto_mgpu import parse_gpus

    parsed = tuple(parse_gpus(gpus))
    return parsed if parsed else None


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


def _mp2_response_unreg(b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, mem_budget_mb=2048, need_mag=True):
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
    p1_oo = np.zeros((3, noc, noc), dtype=float) if need_mag else None
    p1_vv = np.zeros((3, nv, nv), dtype=float) if need_mag else None
    gam1 = np.zeros((3, naux, noc, nv), dtype=float) if need_mag else None
    if noc == 0 or nv == 0 or (alpha == 0.0 and beta == 0.0):
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    b0_flat = np.ascontiguousarray(b0_ia.reshape(naux, noc * nv))
    b1_flat = [np.ascontiguousarray(b1_ia[x].reshape(naux, noc * nv)) for x in range(3)] if need_mag else None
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
        if need_mag:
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


def _reg_w_jet_arr(mode, param, x):
    """Vectorized 7-term Taylor jet [w^(k)(x) / k!] for k=0..6 of MP2 denominator regularizer w(x)."""
    x = np.asarray(x, dtype=float)
    inv_x = 1.0 / x
    inv_p = [inv_x]
    for k in range(1, 7):
        inv_p.append(-inv_p[-1] * inv_x)
    if mode == 0 or param <= 0.0:
        return inv_p

    def _jet_exp(a):
        e = [np.exp(a[0])]
        for k in range(1, 7):
            s = np.zeros_like(x)
            for j in range(1, k + 1):
                if a[j] is not None:
                    s = s + (j * a[j]) * e[k - j]
            e.append(s / float(k))
        return e

    def _jet_mul(a, b):
        out = []
        for k in range(7):
            s = np.zeros_like(x)
            for j in range(k + 1):
                s = s + a[j] * b[k - j]
            out.append(s)
        return out

    if mode == 1:
        a = [-param * x, -param, None, None, None, None, None]
        e = _jet_exp(a)
        f = [-np.expm1(a[0])] + [-ek for ek in e[1:]]
        return _jet_mul(_jet_mul(f, f), inv_p)
    # mode 2: (1 - exp(-sigma2 * x^2)) / x; mode 3: (1 - exp(-sigma2 * x^2))^2 / x
    a = [-param * x * x, -2.0 * param * x, -param, None, None, None, None]
    e = _jet_exp(a)
    f = [-np.expm1(a[0])] + [-ek for ek in e[1:]]
    if mode == 2:
        return _jet_mul(f, inv_p)
    return _jet_mul(_jet_mul(f, f), inv_p)


def _reg_w0_arr(mode, param, x):
    x = np.asarray(x, dtype=float)
    if mode == 0 or param <= 0.0:
        return 1.0 / x
    if mode == 1:
        f = -np.expm1(-param * x)
        return (f * f) / x
    f = -np.expm1(-param * x * x)
    return (f / x) if mode == 2 else ((f * f) / x)


def _reg_w1_arr(mode, param, x, y):
    """Exact vectorized 1st divided difference w^[1](x, y) for arbitrary MP2 regularizer."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if mode == 0 or param <= 0.0:
        return -1.0 / (x * y)
    diff = x - y
    thr = 1.0e-2 * np.minimum(np.minimum(x, y), 1.0)
    sep = np.abs(diff) > thr
    out = np.empty_like(x)
    if np.any(sep):
        out[sep] = (_reg_w0_arr(mode, param, x[sep]) - _reg_w0_arr(mode, param, y[sep])) / diff[sep]
    if np.any(~sep):
        x0 = 0.5 * (x[~sep] + y[~sep])
        h = 0.5 * diff[~sep]
        h2 = h * h
        c = _reg_w_jet_arr(mode, param, x0)
        out[~sep] = c[1] + c[3] * h2 + c[5] * (h2 * h2)
    return out


def _reg_w2_arr(mode, param, x, y, z):
    """Exact vectorized 2nd divided difference w^[2](x, y, z) for arbitrary MP2 regularizer."""
    x, y, z = np.broadcast_arrays(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    )
    if mode == 0 or param <= 0.0:
        return 1.0 / (x * y * z)
    u = np.minimum(np.minimum(x, y), z)
    w = np.maximum(np.maximum(x, y), z)
    v = (x + y + z) - u - w
    span = w - u
    thr = 2.0e-2 * np.minimum(u, 1.0)
    close = span <= thr
    out = np.empty_like(x)
    if np.any(close):
        uc, vc, wc = u[close], v[close], w[close]
        x0 = (uc + vc + wc) / 3.0
        al, be, ga = uc - x0, vc - x0, wc - x0
        e2 = al * be + al * ga + be * ga
        e3 = al * be * ga
        c = _reg_w_jet_arr(mode, param, x0)
        out[close] = c[2] - c[4] * e2 + c[5] * e3 + c[6] * (e2 * e2)
    if np.any(~close):
        us, vs, ws = u[~close], v[~close], w[~close]
        out[~close] = (_reg_w1_arr(mode, param, vs, ws) - _reg_w1_arr(mode, param, us, vs)) / (ws - us)
    return out


def _split_f1_clusters(e, f1, tau_f=1.0e-3):
    """Split antisymmetric F1 = F_sep + F_deg with unitary generator F_hat[p, q] = -F1[p, q] / (e_p - e_q)."""
    n = len(e)
    fhat = np.zeros((3, n, n), dtype=float)
    fdeg = np.zeros((3, n, n), dtype=float)
    if n <= 1:
        return fhat, fdeg
    de = e[:, None] - e[None, :]
    sep = np.abs(de) > tau_f
    inv_de = np.divide(-1.0, de, out=np.zeros_like(de), where=sep)
    for x in range(3):
        fhat[x] = np.where(sep, f1[x] * inv_de, 0.0)
        fdeg[x] = np.where(sep, 0.0, f1[x])
    return fhat, fdeg


def _mp2_response_reg_cpu(
    b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss,
    reg_mode, reg_param, need_mag=True, tau_f=1.0e-3,
):
    """Exact CPU reference for arbitrary-regularizer SCS-RI-MP2 NMR response via Universal Ward Identity.

    Supports reg_mode in {0:none, 1:kappa, 2:sigma2_p1, 3:sigma2_p2}, both closed-shell (RKS) and
    single-spin (UKS same-spin / EX2) weights, exact & near-degenerate orbitals, and need_mag=True/False.
    """
    naux, noc, nv = b0_ia.shape
    alpha = float(c_os + c_ss)
    beta = float(c_ss)
    p0_oo = np.zeros((noc, noc), dtype=float)
    p0_vv = np.zeros((nv, nv), dtype=float)
    gam0 = np.zeros((naux, noc, nv), dtype=float)
    p1_oo = np.zeros((3, noc, noc), dtype=float) if need_mag else None
    p1_vv = np.zeros((3, nv, nv), dtype=float) if need_mag else None
    gam1 = np.zeros((3, naux, noc, nv), dtype=float) if need_mag else None
    if noc == 0 or nv == 0 or naux == 0 or (alpha == 0.0 and beta == 0.0):
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1
    if c_os == 0.0 and noc < 2:
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    b0_flat = np.ascontiguousarray(b0_ia.reshape(naux, noc * nv))
    g0 = (b0_flat.T @ b0_flat).reshape(noc, nv, noc, nv).transpose(0, 2, 1, 3)
    tg0 = alpha * g0 - beta * g0.transpose(0, 1, 3, 2)
    D = (
        ev[None, None, :, None] + ev[None, None, None, :]
        - eo_act[:, None, None, None] - eo_act[None, :, None, None]
    )
    w0 = _reg_w0_arr(reg_mode, reg_param, D)
    t0 = -w0 * g0
    tt0 = alpha * t0 - beta * t0.transpose(0, 1, 3, 2)
    for i in range(noc):
        gam0[:, i, :] = 2.0 * (b0_flat @ tt0[i].transpose(0, 2, 1).reshape(noc * nv, nv))

    # 0th-order P0_vv & P0_oo: Universal Ward identity for separated pairs, exact w^[1] inside clusters
    m_vv = np.einsum("pia,pic->ac", gam0, b0_ia, optimize=True)
    m_vv_as = m_vv - m_vv.T
    de_v = ev[:, None] - ev[None, :]
    sep_v = np.abs(de_v) > tau_f
    p0_vv = np.divide(m_vv_as, de_v, out=np.zeros_like(m_vv_as), where=sep_v)
    va_idx, vc_idx = np.where((~sep_v) & np.triu(np.ones((nv, nv), dtype=bool), k=0))
    for a, c in zip(va_idx, vc_idx):
        w1_ac = _reg_w1_arr(reg_mode, reg_param, D[:, :, a, :], D[:, :, c, :])
        val = float(-2.0 * np.sum(w1_ac * tg0[:, :, a, :] * g0[:, :, c, :]))
        p0_vv[a, c] = val
        p0_vv[c, a] = val

    m_oo = np.einsum("pia,pka->ik", gam0, b0_ia, optimize=True)
    m_oo_as = m_oo - m_oo.T
    de_o = eo_act[:, None] - eo_act[None, :]
    sep_o = np.abs(de_o) > tau_f
    p0_oo = np.divide(m_oo_as, de_o, out=np.zeros_like(m_oo_as), where=sep_o)
    oi_idx, ok_idx = np.where((~sep_o) & np.triu(np.ones((noc, noc), dtype=bool), k=0))
    for i, k in zip(oi_idx, ok_idx):
        w1_ik = _reg_w1_arr(reg_mode, reg_param, D[i, :, :, :], D[k, :, :, :])
        val = float(2.0 * np.sum(w1_ik * tg0[i, :, :, :] * g0[k, :, :, :]))
        p0_oo[i, k] = val
        p0_oo[k, i] = val

    if not need_mag:
        return p0_oo, p0_vv, gam0, None, None, None

    fhat_oo, fdeg_oo = _split_f1_clusters(eo_act, f1_oo, tau_f=tau_f)
    fhat_vv, fdeg_vv = _split_f1_clusters(ev, f1_vv, tau_f=tau_f)
    deg_pairs_v = list(zip(*np.where((~sep_v) & np.triu(np.ones((nv, nv), dtype=bool), k=1))))
    deg_pairs_o = list(zip(*np.where((~sep_o) & np.triu(np.ones((noc, noc), dtype=bool), k=1))))

    for x in range(3):
        bb1 = (
            b1_ia[x]
            + np.einsum("pia,ac->pic", b0_ia, fhat_vv[x], optimize=True)
            - np.einsum("ik,pka->pia", fhat_oo[x], b0_ia, optimize=True)
        )
        bb1_flat = np.ascontiguousarray(bb1.reshape(naux, noc * nv))
        g1 = (
            (bb1_flat.T @ b0_flat) + (b0_flat.T @ bb1_flat)
        ).reshape(noc, nv, noc, nv).transpose(0, 2, 1, 3)
        tg1 = alpha * g1 - beta * g1.transpose(0, 1, 3, 2)
        t1 = -w0 * g1

        # Sparse intra-cluster F1_deg couplings on all 4 legs
        fd_v = fdeg_vv[x]
        fd_o = fdeg_oo[x]
        nz_v = list(zip(*np.nonzero(fd_v)))
        nz_o = list(zip(*np.nonzero(fd_o)))
        for c_idx, a_idx in nz_v:
            fval = float(fd_v[c_idx, a_idx])
            t1[:, :, a_idx, :] -= fval * _reg_w1_arr(reg_mode, reg_param, D[:, :, a_idx, :], D[:, :, c_idx, :]) * g0[:, :, c_idx, :]
            t1[:, :, :, a_idx] -= fval * _reg_w1_arr(reg_mode, reg_param, D[:, :, :, a_idx], D[:, :, :, c_idx]) * g0[:, :, :, c_idx]
        for i_idx, k_idx in nz_o:
            fval = float(-fd_o[i_idx, k_idx])
            t1[i_idx, :, :, :] -= fval * _reg_w1_arr(reg_mode, reg_param, D[i_idx, :, :, :], D[k_idx, :, :, :]) * g0[k_idx, :, :, :]
            t1[:, i_idx, :, :] -= fval * _reg_w1_arr(reg_mode, reg_param, D[:, i_idx, :, :], D[:, k_idx, :, :]) * g0[:, k_idx, :, :]

        tt1 = alpha * t1 - beta * t1.transpose(0, 1, 3, 2)
        bgam1 = np.empty_like(gam0)
        for i in range(noc):
            tt1_jba = tt1[i].transpose(0, 2, 1).reshape(noc * nv, nv)
            tt0_jba = tt0[i].transpose(0, 2, 1).reshape(noc * nv, nv)
            bgam1[:, i, :] = 2.0 * (b0_flat @ tt1_jba - bb1_flat @ tt0_jba)

        # 1st-order Ward identity (separated) + exact Daleckii-Krein (intra-cluster)
        r_vv = np.einsum("pia,pic->ac", b0_ia, bgam1, optimize=True) - np.einsum("pia,pic->ac", bb1, gam0, optimize=True)
        c_vv = p0_vv @ fd_v - fd_v @ p0_vv
        bp1_vv = np.divide(c_vv - (r_vv + r_vv.T), de_v, out=np.zeros((nv, nv), dtype=float), where=sep_v)
        for a, c in deg_pairs_v:
            da, dc = D[:, :, a, :], D[:, :, c, :]
            w1_ac = _reg_w1_arr(reg_mode, reg_param, da, dc)
            val = float(-2.0 * np.sum(w1_ac * (tg0[:, :, a, :] * g1[:, :, c, :] - tg1[:, :, a, :] * g0[:, :, c, :])))
            # w^[2] intra-cluster F1_deg couplings (all 4 legs around c and around a)
            s_c = np.zeros_like(da)
            s_a = np.zeros_like(da)
            for cc, aa in nz_v:
                fv = float(fd_v[cc, aa])
                if aa == c:
                    s_c += fv * _reg_w2_arr(reg_mode, reg_param, da, dc, D[:, :, cc, :]) * g0[:, :, cc, :]
                if aa == a:
                    s_a += fv * _reg_w2_arr(reg_mode, reg_param, da, dc, D[:, :, cc, :]) * tg0[:, :, cc, :]
                s_c[:, :, aa] += fv * _reg_w2_arr(reg_mode, reg_param, da[:, :, aa], dc[:, :, aa], D[:, :, c, cc]) * g0[:, :, c, cc]
                s_a[:, :, aa] += fv * _reg_w2_arr(reg_mode, reg_param, da[:, :, aa], dc[:, :, aa], D[:, :, a, cc]) * tg0[:, :, a, cc]
            for ii, kk in nz_o:
                fo = float(-fd_o[ii, kk])
                s_c[ii, :, :] += fo * _reg_w2_arr(reg_mode, reg_param, da[ii], dc[ii], D[kk, :, c, :]) * g0[kk, :, c, :]
                s_c[:, ii, :] += fo * _reg_w2_arr(reg_mode, reg_param, da[:, ii], dc[:, ii], D[:, kk, c, :]) * g0[:, kk, c, :]
                s_a[ii, :, :] += fo * _reg_w2_arr(reg_mode, reg_param, da[ii], dc[ii], D[kk, :, a, :]) * tg0[kk, :, a, :]
                s_a[:, ii, :] += fo * _reg_w2_arr(reg_mode, reg_param, da[:, ii], dc[:, ii], D[:, kk, a, :]) * tg0[:, kk, a, :]
            val += float(-2.0 * np.sum(tg0[:, :, a, :] * s_c - g0[:, :, c, :] * s_a))
            bp1_vv[a, c] = val
            bp1_vv[c, a] = -val
        bp1_vv = 0.5 * (bp1_vv - bp1_vv.T)

        r_oo = np.einsum("pia,pka->ik", bgam1, b0_ia, optimize=True) - np.einsum("pia,pka->ik", gam0, bb1, optimize=True)
        c_oo = p0_oo @ fd_o - fd_o @ p0_oo
        bp1_oo = np.divide(c_oo + (r_oo + r_oo.T), de_o, out=np.zeros((noc, noc), dtype=float), where=sep_o)
        for i, k in deg_pairs_o:
            di, dk = D[i], D[k]
            w1_ik = _reg_w1_arr(reg_mode, reg_param, di, dk)
            val = float(2.0 * np.sum(w1_ik * (tg1[i] * g0[k] - tg0[i] * g1[k])))
            s_i = np.zeros_like(di)
            s_k = np.zeros_like(di)
            for cc, aa in nz_v:
                fv = float(fd_v[cc, aa])
                s_i[:, aa, :] += fv * _reg_w2_arr(reg_mode, reg_param, dk[:, aa, :], di[:, aa, :], D[i, :, cc, :]) * g0[i, :, cc, :]
                s_i[:, :, aa] += fv * _reg_w2_arr(reg_mode, reg_param, dk[:, :, aa], di[:, :, aa], D[i, :, :, cc]) * g0[i, :, :, cc]
                s_k[:, aa, :] += fv * _reg_w2_arr(reg_mode, reg_param, dk[:, aa, :], di[:, aa, :], D[k, :, cc, :]) * tg0[k, :, cc, :]
                s_k[:, :, aa] += fv * _reg_w2_arr(reg_mode, reg_param, dk[:, :, aa], di[:, :, aa], D[k, :, :, cc]) * tg0[k, :, :, cc]
            for ii, kk in nz_o:
                fo = float(-fd_o[ii, kk])
                if ii == i:
                    s_i += fo * _reg_w2_arr(reg_mode, reg_param, dk, di, D[kk]) * g0[kk]
                if ii == k:
                    s_k += fo * _reg_w2_arr(reg_mode, reg_param, dk, di, D[kk]) * tg0[kk]
                s_i[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dk[ii], di[ii], D[i, kk]) * g0[i, kk]
                s_k[ii] += fo * _reg_w2_arr(reg_mode, reg_param, dk[ii], di[ii], D[k, kk]) * tg0[k, kk]
            val += float(2.0 * np.sum(tg0[k] * s_i - g0[i] * s_k))
            bp1_oo[i, k] = val
            bp1_oo[k, i] = -val
        bp1_oo = 0.5 * (bp1_oo - bp1_oo.T)

        gam1[x] = (
            bgam1
            + np.einsum("ik,pka->pia", fhat_oo[x], gam0, optimize=True)
            - np.einsum("pia,ac->pic", gam0, fhat_vv[x], optimize=True)
        )
        p1_vv[x] = bp1_vv + (fhat_vv[x] @ p0_vv - p0_vv @ fhat_vv[x])
        p1_oo[x] = bp1_oo + (fhat_oo[x] @ p0_oo - p0_oo @ fhat_oo[x])

    return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1


def _fn_accepts_kwarg(fn, name):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _mp2_response(
    b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss,
    kappa=0.0, mem_budget_mb=2048, unreg_fn=None,
    *, reg_mode=None, reg_param=None, need_mag=True, max_tile_mb=0,
):
    """Exact non-canonical ground-state and magnetic-response regularized SCS-RI-MP2 response.

    Supports unregularized (reg_mode=0), kappa-regularized (reg_mode=1, Lee & Head-Gordon 2018),
    and sigma^2-regularized (reg_mode=2 p=1, reg_mode=3 p=2, Shee et al. 2021) MP2.
    When unreg_fn supports reg_mode (GPU DensityFit.mp2_nmr_response), all regularizers execute in
    a single unified GPU pass via the Universal Ward Identity + sparse intra-cluster Daleckii-Krein.
    Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1).
    """
    if reg_mode is None:
        kappa = float(kappa)
        if kappa < 0.0:
            raise ValueError(f"kappa must be non-negative, got {kappa}")
        rk = 1 if kappa > 0.0 else 0
        rp = kappa if kappa > 0.0 else 0.0
    else:
        rk = int(reg_mode)
        rp = float(0.0 if reg_param is None else reg_param)
        if rk < 0 or rk > 3:
            raise ValueError(f"reg_mode must be in 0..3, got {rk}")
        if rp < 0.0:
            raise ValueError(f"reg_param must be non-negative, got {rp}")
        if rp == 0.0:
            rk = 0

    if unreg_fn is not None and _fn_accepts_kwarg(unreg_fn, "reg_mode"):
        return unreg_fn(
            b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss,
            max_tile_mb=max_tile_mb, reg_mode=rk, reg_param=rp, need_mag=need_mag,
        )

    def _call_unreg(b0, b1):
        if unreg_fn is not None and need_mag:
            return unreg_fn(b0, b1, eo_act, ev, f1_oo, f1_vv, c_os, c_ss)
        return _mp2_response_unreg(
            b0, b1, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, mem_budget_mb=mem_budget_mb, need_mag=need_mag,
        )

    if rk == 0:
        return _call_unreg(b0_ia, b1_ia)
    if rk in (2, 3) or not need_mag:
        return _mp2_response_reg_cpu(
            b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, c_os, c_ss, rk, rp, need_mag=need_mag,
        )

    # Independent CPU 3-term exponential identity for kappa-MP2 (also used if legacy unreg_fn lacks reg_mode)
    kappa = rp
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


def _dm_jet_arr(x, mode):
    """Vectorized 7-term Taylor jet [dm^(k)(x)/k!] (shape (7, *x.shape)) for AC-SOSEX (mode=1) or AXK (mode=2)."""
    x = np.asarray(x, dtype=float)
    shape = x.shape
    xf = x.ravel()
    m = xf.size
    out = np.zeros((7, m), dtype=float)
    if m == 0:
        return out.reshape((7,) + shape)

    small = xf < 1.0e-2
    if np.any(small):
        xs = xf[small]
        # Power series: dm(x) = sum_{n=1}^{15} coef_n x^n, coef_n = (-1)^(n-1) * (1 or n+1)/(n+2)
        # Since x < 1e-2, truncation at n=15 has remainder < (1e-2)^(16-k) <= 1e-20 for all k <= 6.
        nmax = 16
        ns = np.arange(1, nmax, dtype=float)
        coef = (1.0 if mode == 1 else (ns + 1.0)) / (ns + 2.0)
        coef[1::2] = -coef[1::2]
        xp = np.ones((nmax, xs.size), dtype=float)
        for p in range(1, nmax):
            xp[p] = xp[p - 1] * xs
        for k in range(7):
            n_start = max(1, k)
            idx = np.arange(n_start, nmax)
            binom = np.ones(idx.size, dtype=float)
            for j in range(1, k + 1):
                binom = binom * (idx - j + 1.0) / float(j)
            w = coef[idx - 1] * binom
            out[k, small] = w @ xp[idx - k]

    large = ~small
    if np.any(large):
        xl = xf[large]
        L = np.zeros((7, xl.size), dtype=float)
        L[0] = np.log1p(xl)
        inv_u = 1.0 / (1.0 + xl)
        p = inv_u.copy()
        for k in range(1, 7):
            L[k] = (p / float(k)) * (1.0 if (k & 1) else -1.0)
            p *= inv_u
        invx = 1.0 / xl
        invx2 = np.empty((7, xl.size), dtype=float)
        px = invx * invx
        for k in range(7):
            invx2[k] = ((-1.0) ** k) * float(k + 1) * px
            px *= invx
        if mode == 1:
            num = -L.copy()
            num[0] += xl
            num[1] += 1.0
        else:
            iu = np.empty((7, xl.size), dtype=float)
            pu = inv_u.copy()
            for k in range(7):
                iu[k] = ((-1.0) ** k) * pu
                pu *= inv_u
            num = L + iu
            num[0] -= 1.0
        dm = np.zeros((7, xl.size), dtype=float)
        for k in range(7):
            for j in range(k + 1):
                dm[k] -= num[j] * invx2[k - j]
        dm[0] += 0.5
        out[:, large] = dm

    return out.reshape((7,) + shape)


def _dm_jet_scalar(x, mode):
    """7-term Taylor jet [dm^(k)(x)/k!] for AC-SOSEX (mode=1) or AXK (mode=2) kernel dm(q) = 0.5 - m(q)."""
    return _dm_jet_arr(np.array([float(x)], dtype=float), mode)[:, 0]


def _dm_dd1_scalar(a, b, mode):
    if abs(a - b) > 1.0e-2 * max(min(a, b), 1.0):
        return float((_dm_jet_scalar(a, mode)[0] - _dm_jet_scalar(b, mode)[0]) / (a - b))
    x0 = 0.5 * (a + b)
    h = 0.5 * (a - b)
    c = _dm_jet_scalar(x0, mode)
    return float(c[1] + c[3] * (h * h) + c[5] * (h ** 4))


def _dm_dd2_scalar(a, b, c_val, mode):
    u, v, w = sorted((float(a), float(b), float(c_val)))
    if w - u <= 2.0e-2 * max(u, 1.0):
        x0 = (u + v + w) / 3.0
        al, be, ga = u - x0, v - x0, w - x0
        e2 = al * be + al * ga + be * ga
        e3 = al * be * ga
        c = _dm_jet_scalar(x0, mode)
        return float(c[2] - c[4] * e2 + c[5] * e3 + c[6] * (e2 * e2))
    return (_dm_dd1_scalar(v, w, mode) - _dm_dd1_scalar(u, v, mode)) / (w - u)


def _dm_dd2_batch(ps, qs, lam, dd1, mode):
    """Vectorized 2nd divided difference dd2(lam[p], lam[r], lam[q]) for a batch of (p, q) pairs -> shape (B, naux)."""
    lp = lam[ps][:, None]  # (B, 1)
    lq = lam[qs][:, None]  # (B, 1)
    lr = lam[None, :]      # (1, naux)
    lo = np.minimum(lp, lq)
    hi = np.maximum(lp, lq)
    u = np.minimum(lo, lr)
    w = np.maximum(hi, lr)
    thr = 2.0e-2 * np.maximum(u, 1.0)
    close = (w - u) <= thr
    out = np.empty((ps.size, lam.size), dtype=float)
    if np.any(close):
        lp_c = np.broadcast_to(lp, out.shape)[close]
        lq_c = np.broadcast_to(lq, out.shape)[close]
        lr_c = np.broadcast_to(lr, out.shape)[close]
        x0 = (lp_c + lr_c + lq_c) / 3.0
        al = lp_c - x0
        be = lr_c - x0
        ga = lq_c - x0
        e2 = al * be + al * ga + be * ga
        e3 = al * be * ga
        c = _dm_jet_arr(x0, mode)
        out[close] = c[2] - c[4] * e2 + c[5] * e3 + c[6] * (e2 * e2)
    sep = ~close
    if np.any(sep):
        p_le_q = lp <= lq
        dd1_p = dd1[ps]  # (B, naux)
        dd1_q = dd1[qs]  # (B, naux)
        dd1_pq = dd1[ps, qs][:, None]  # (B, 1)
        dd1_r_lo = np.where(p_le_q, dd1_p, dd1_q)
        dd1_r_hi = np.where(p_le_q, dd1_q, dd1_p)
        below = lr < lo
        num = np.where(below, dd1_pq - dd1_r_lo, dd1_r_hi - dd1_pq)
        den = np.where(below, hi - lr, lr - lo)
        out[sep] = np.divide(num, den, out=np.zeros_like(out), where=sep)[sep]
    return out


def _xring_implicit_dwc(lam, U, Z0, pi1_list, mode, need_mag=True):
    """Exact 1st and 2nd Daleckii-Krein implicit Pi-derivatives dWc0 and dWc1[x] for AC-SOSEX/AXK."""
    naux = len(lam)
    dm_val = _dm_jet_arr(lam, mode)[0]
    dlam = lam[:, None] - lam[None, :]
    thr = 1.0e-2 * np.maximum(np.minimum(lam[:, None], lam[None, :]), 1.0)
    sep = np.abs(dlam) > thr
    dd1 = np.divide(dm_val[:, None] - dm_val[None, :], dlam, out=np.zeros((naux, naux), dtype=float), where=sep)
    p_cl, q_cl = np.where((~sep) & np.triu(np.ones((naux, naux), dtype=bool), k=0))
    if p_cl.size > 0:
        x0 = 0.5 * (lam[p_cl] + lam[q_cl])
        h = 0.5 * (lam[p_cl] - lam[q_cl])
        cj = _dm_jet_arr(x0, mode)
        v_cl = cj[1] + cj[3] * (h * h) + cj[5] * (h ** 4)
        dd1[p_cl, q_cl] = v_cl
        dd1[q_cl, p_cl] = v_cl

    Zt = U.T @ Z0 @ U
    dWc0 = U @ (dd1 * Zt) @ U.T
    dWc0 = 0.5 * (dWc0 + dWc0.T)
    if not need_mag:
        return dWc0, None

    close_mask = (~sep) & np.triu(np.ones((naux, naux), dtype=bool), k=1)
    dd1_Zt = dd1 * Zt
    abs_Zt = np.abs(Zt)
    dWc1_list = []
    for x in range(3):
        Pi1t = U.T @ pi1_list[x] @ U
        Pi1t = 0.5 * (Pi1t - Pi1t.T)
        dd1_Pi1t = dd1 * Pi1t
        num = (dd1_Pi1t @ Zt + dd1_Zt @ Pi1t) - (Pi1t @ dd1_Zt + Zt @ dd1_Pi1t)
        dWc1_t = np.divide(num, dlam, out=np.zeros((naux, naux), dtype=float), where=sep)
        # Skip identically zero nullspace-nullspace close pairs via exact upper bound |Pi1t|@|Zt| + |Zt|@|Pi1t|.
        bnd = np.abs(Pi1t) @ abs_Zt
        bnd = bnd + bnd.T
        p_act, q_act = np.where(close_mask & (bnd > 1.0e-28))
        batch = 256
        for b0 in range(0, p_act.size, batch):
            ps = p_act[b0:b0 + batch]
            qs = q_act[b0:b0 + batch]
            w2 = _dm_dd2_batch(ps, qs, lam, dd1, mode)
            rhs = Pi1t[ps] * Zt[:, qs].T + Zt[ps] * Pi1t[:, qs].T
            vals = np.sum(w2 * rhs, axis=1)
            dWc1_t[ps, qs] = vals
            dWc1_t[qs, ps] = -vals
        dWc1 = U @ dWc1_t @ U.T
        dWc1_list.append(0.5 * (dWc1 - dWc1.T))
    return dWc0, dWc1_list


def _xring_p2_spin_channel(
    b0, b1, b0_2d, b1_2d, gr, gi, dM0, d1_r_list, d1_i_list, chi1_b0_list,
    f1_oo, f1_vv, s_wt, scale, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, need_mag=True,
):
    """Add explicit AC-SOSEX/AXK Piece-2 response for one spin channel and return its symmetric Z0 matrix."""
    naux, noc, nv = b0.shape
    nov = noc * nv
    chi_1 = 2.0 * gr
    C0 = b0 * chi_1[None, :, :]
    C0_2d = C0.reshape(naux, nov)
    dM0_C0_2d = dM0 @ C0_2d

    K0 = np.empty((naux, noc, nv), dtype=float)
    T0_r = np.empty((naux, noc, nv), dtype=float)
    A0_slices = [] if need_mag else None
    W0_slices = [] if need_mag else None
    for i in range(noc):
        A0_i = (b0[:, i, :].T @ b0_2d).reshape(nv, noc, nv).transpose(1, 0, 2).reshape(nov, nv)
        W0_i = (C0[:, i, :].T @ dM0_C0_2d).reshape(nv, noc, nv).transpose(1, 0, 2).reshape(nov, nv)
        gam0[:, i, :] += (-s_wt * scale) * (b0_2d @ W0_i)
        K0[:, i, :] = dM0_C0_2d @ A0_i
        T0_r[:, i, :] = C0_2d @ A0_i
        if need_mag:
            A0_slices.append(A0_i)
            W0_slices.append(W0_i)

    gam0 += (-s_wt * scale) * (chi_1[None, :, :] * K0)
    Z0 = (-s_wt) * (C0_2d @ T0_r.reshape(naux, nov).T)
    Z0 = 0.5 * (Z0 + Z0.T)

    xr = b0 * gr[None, :, :]
    xi = b0 * gi[None, :, :]
    xr_pa, xi_pa = xr.reshape(naux * noc, nv), xi.reshape(naux * noc, nv)
    xr_i = np.ascontiguousarray(xr.transpose(1, 0, 2).reshape(noc, naux * nv))
    xi_i = np.ascontiguousarray(xi.transpose(1, 0, 2).reshape(noc, naux * nv))
    k0_r_pa = (K0 * gr[None, :, :]).reshape(naux * noc, nv)
    k0_i_pa = (K0 * gi[None, :, :]).reshape(naux * noc, nv)
    k0_r_o = np.ascontiguousarray((K0 * gr[None, :, :]).transpose(1, 0, 2).reshape(noc, naux * nv))
    k0_i_o = np.ascontiguousarray((K0 * gi[None, :, :]).transpose(1, 0, 2).reshape(noc, naux * nv))
    tv0 = k0_r_pa.T @ xr_pa - k0_i_pa.T @ xi_pa
    p0_vv += (2.0 * s_wt * scale) * (tv0 + tv0.T)
    to0 = k0_r_o @ xr_i.T - k0_i_o @ xi_i.T
    p0_oo += (-2.0 * s_wt * scale) * (to0 + to0.T)

    if not need_mag:
        return Z0

    for x in range(3):
        C1 = chi_1[None, :, :] * b1[x] + (1.0 / s_wt) * chi1_b0_list[x].reshape(naux, noc, nv)
        dM0_C1_2d = dM0 @ C1.reshape(naux, nov)
        K1 = np.empty((naux, noc, nv), dtype=float)
        for i in range(noc):
            A1_i = (
                (b1[x, :, i, :].T @ b0_2d) + (b0[:, i, :].T @ b1_2d[x])
            ).reshape(nv, noc, nv).transpose(1, 0, 2).reshape(nov, nv)
            W1_i = (
                (C1[:, i, :].T @ dM0_C0_2d) + (C0[:, i, :].T @ dM0_C1_2d)
            ).reshape(nv, noc, nv).transpose(1, 0, 2).reshape(nov, nv)
            gam1[x, :, i, :] += (-s_wt * scale) * (b0_2d @ W1_i - b1_2d[x] @ W0_slices[i])
            K1[:, i, :] = dM0_C0_2d @ A1_i - dM0_C1_2d @ A0_slices[i]

        f_oo_t = f1_oo[x].T
        f_vv_t = f1_vv[x].T
        dk0_r = (
            -(k0_r_pa @ f_vv_t).reshape(naux, noc, nv)
            + (f_oo_t @ k0_r_o).reshape(noc, naux, nv).transpose(1, 0, 2)
        )
        dk0_i = (
            -(k0_i_pa @ f_vv_t).reshape(naux, noc, nv)
            + (f_oo_t @ k0_i_o).reshape(noc, naux, nv).transpose(1, 0, 2)
        )
        chi1_k0 = -2.0 * (gr[None, :, :] * dk0_r - gi[None, :, :] * dk0_i)
        gam1[x] += (-s_wt * scale) * (chi_1[None, :, :] * K1 + chi1_k0)

        u_r = b1[x] - d1_r_list[x]
        x1_r_pa = (gr[None, :, :] * u_r + gi[None, :, :] * d1_i_list[x]).reshape(naux * noc, nv)
        x1_i_pa = (gi[None, :, :] * u_r - gr[None, :, :] * d1_i_list[x]).reshape(naux * noc, nv)
        uk_r = K1 - dk0_r
        xk1_r_pa = (gr[None, :, :] * uk_r + gi[None, :, :] * dk0_i).reshape(naux * noc, nv)
        xk1_i_pa = (gi[None, :, :] * uk_r - gr[None, :, :] * dk0_i).reshape(naux * noc, nv)

        tv1 = (k0_r_pa.T @ x1_r_pa - k0_i_pa.T @ x1_i_pa) - (xk1_r_pa.T @ xr_pa - xk1_i_pa.T @ xi_pa)
        p1_vv[x] += (2.0 * s_wt * scale) * (tv1 - tv1.T)

        x1_r_o = x1_r_pa.reshape(naux, noc, nv).transpose(1, 0, 2).reshape(noc, naux * nv)
        x1_i_o = x1_i_pa.reshape(naux, noc, nv).transpose(1, 0, 2).reshape(noc, naux * nv)
        xk1_r_o = xk1_r_pa.reshape(naux, noc, nv).transpose(1, 0, 2).reshape(noc, naux * nv)
        xk1_i_o = xk1_i_pa.reshape(naux, noc, nv).transpose(1, 0, 2).reshape(noc, naux * nv)
        to1 = (x1_r_o @ k0_r_o.T - x1_i_o @ k0_i_o.T) - (xr_i @ xk1_r_o.T - xi_i @ xk1_i_o.T)
        p1_oo[x] += (-2.0 * s_wt * scale) * (to1 - to1.T)

    return Z0


def _drpa_response(
    b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, omegas, weights,
    *, complex_rpa_mode=0, xring_mode=0, need_mag=True,
):
    """Exact non-canonical ground-state and magnetic-response RI-dRPA (+ optional AC-SOSEX/AXK) response.

    Supports:
      - complex_rpa_mode=0: legacy v4 Hermitized response (for v4 backward compatibility)
      - complex_rpa_mode=1: exact Casida/ACFD response for complex Hermitian magnetic perturbations
      - xring_mode in {0:none, 1:AC-SOSEX, 2:AXK, 11:AC-SOSEX Piece-2 only, 12:AXK Piece-2 only}
    Returns (P0_oo, P0_vv, Gamma0, P1_oo, P1_vv, Gamma1).
    """
    naux, noc, nv = b0_ia.shape
    p0_oo = np.zeros((noc, noc), dtype=float)
    p0_vv = np.zeros((nv, nv), dtype=float)
    gam0 = np.zeros((naux, noc, nv), dtype=float)
    p1_oo = np.zeros((3, noc, noc), dtype=float) if need_mag else None
    p1_vv = np.zeros((3, nv, nv), dtype=float) if need_mag else None
    gam1 = np.zeros((3, naux, noc, nv), dtype=float) if need_mag else None
    if noc == 0 or nv == 0 or naux == 0:
        return p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1

    xring_kind = 1 if xring_mode in (1, 11) else (2 if xring_mode in (2, 12) else 0)
    include_p1 = xring_mode in (1, 2)
    if xring_kind != 0 and complex_rpa_mode != 1:
        raise ValueError("xring_mode != 0 requires complex_rpa_mode == 1")

    nov = noc * nv
    delta = ev[None, :] - eo_act[:, None]  # (noc, nv) > 0
    b0_2d = np.ascontiguousarray(b0_ia.reshape(naux, nov))
    b1_2d = [np.ascontiguousarray(b1_ia[x].reshape(naux, nov)) for x in range(3)] if need_mag else None
    eye_aux = np.eye(naux, dtype=float)
    s_wt = 2.0

    for w, wt in zip(omegas, weights):
        scale = float(wt) / (2.0 * np.pi)
        denom = delta * delta + w * w
        g_r = delta / denom  # (noc, nv)
        g_i = w / denom      # (noc, nv)
        chi0 = (2.0 * s_wt * g_r).reshape(nov)
        b0_chi = b0_2d * chi0[None, :]
        pi0 = b0_chi @ b0_2d.T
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

        x_r = b0_ia * g_r[None, :, :]
        x_i = b0_ia * g_i[None, :, :]
        x_r_2d = x_r.reshape(naux, nov)
        x_i_2d = x_i.reshape(naux, nov)
        x_r_pa_i = x_r.reshape(naux * noc, nv)
        x_i_pa_i = x_i.reshape(naux * noc, nv)
        x_r_i_pa = np.ascontiguousarray(x_r.transpose(1, 0, 2).reshape(noc, naux * nv))
        x_i_i_pa = np.ascontiguousarray(x_i.transpose(1, 0, 2).reshape(noc, naux * nv))

        d1_r_list, d1_i_list, chi1_b0_list, psi1_list, pi1_list = [], [], [], [], []
        if need_mag:
            for x in range(3):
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
                chi1_b0 = (-2.0 * s_wt * (g_r[None, :, :] * d1_r - g_i[None, :, :] * d1_i)).reshape(naux, nov)
                if complex_rpa_mode == 1:
                    psi1 = (g_i[None, :, :] * d1_r + g_r[None, :, :] * d1_i).reshape(naux, nov)
                    t_b1 = b1_2d[x] @ x_i_2d.T
                    t_psi = b0_2d @ psi1.T
                    pi1 = (2.0 * s_wt) * (t_b1 - t_b1.T) + s_wt * (t_psi - t_psi.T)
                    psi1_list.append(psi1)
                else:
                    t_b1 = b0_chi @ b1_2d[x].T
                    pi1 = (t_b1 - t_b1.T) + (b0_2d @ chi1_b0.T)
                pi1 = 0.5 * (pi1 - pi1.T)
                d1_r_list.append(d1_r)
                d1_i_list.append(d1_i)
                chi1_b0_list.append(chi1_b0)
                pi1_list.append(pi1)

        # Optional LR-AC-SOSEX / LR-AXK Piece 2: explicit terms + implicit (dWc0, dWc1) folded into (wc0, wc1)
        dWc1_list = None
        if xring_kind != 0:
            Z0 = _xring_p2_spin_channel(
                b0_ia, b1_ia, b0_2d, b1_2d, g_r, g_i, dM0, d1_r_list, d1_i_list, chi1_b0_list,
                f1_oo, f1_vv, s_wt, scale, p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, need_mag=need_mag,
            )
            dWc0, dWc1_list = _xring_implicit_dwc(lam, U, Z0, pi1_list, xring_kind, need_mag=need_mag)
            wc0 = wc0 + dWc0

        # Ground-state dRPA (+ implicit xring) contractions
        wc0_b0 = (wc0 @ b0_2d).reshape(naux, noc, nv)
        gam0 += scale * (wc0_b0 * chi0.reshape(1, noc, nv))
        y_r = (wc0 @ x_r_2d).reshape(naux, noc, nv)
        y_i = (wc0 @ x_i_2d).reshape(naux, noc, nv)
        y_r_pa_i = y_r.reshape(naux * noc, nv)
        y_i_pa_i = y_i.reshape(naux * noc, nv)
        p0_vv += (scale * (-2.0 * s_wt)) * ((y_r_pa_i.T @ x_r_pa_i) - (y_i_pa_i.T @ x_i_pa_i))
        y_r_i_pa = np.ascontiguousarray(y_r.transpose(1, 0, 2).reshape(noc, naux * nv))
        y_i_i_pa = np.ascontiguousarray(y_i.transpose(1, 0, 2).reshape(noc, naux * nv))
        p0_oo -= (scale * (-2.0 * s_wt)) * ((x_r_i_pa @ y_r_i_pa.T) - (x_i_i_pa @ y_i_i_pa.T))

        if not need_mag:
            continue

        for x in range(3):
            wc1 = -(m0 @ pi1_list[x] @ m0)
            wc1 = 0.5 * (wc1 - wc1.T)
            if dWc1_list is not None:
                wc1 = wc1 + dWc1_list[x]

            if complex_rpa_mode == 1:
                wb1 = (wc0 @ b1_2d[x]).reshape(naux, noc, nv)
                wc1b0 = (wc1 @ b0_2d).reshape(naux, noc, nv)
                wchi1 = (wc0 @ chi1_b0_list[x]).reshape(naux, noc, nv)
                wpsi1 = (wc0 @ psi1_list[x]).reshape(naux, noc, nv)
                gam1[x] += scale * (wb1 * chi0.reshape(1, noc, nv) - (2.0 * s_wt * g_i[None, :, :]) * wc1b0 + wchi1)
                m1_r = g_r[None, :, :] * wb1 - 0.5 * g_i[None, :, :] * wc1b0 + (1.0 / (2.0 * s_wt)) * wchi1
                m1_i = g_i[None, :, :] * wb1 + 0.5 * g_r[None, :, :] * wc1b0 - wpsi1
            else:
                g1_term = (wc0 @ b1_2d[x] - wc1 @ b0_2d) * chi0[None, :] + (wc0 @ chi1_b0_list[x])
                gam1[x] += scale * g1_term.reshape(naux, noc, nv)
                u_r = b1_ia[x] - d1_r_list[x]
                x1_r_2d = (g_r[None, :, :] * u_r + g_i[None, :, :] * d1_i_list[x]).reshape(naux, nov)
                x1_i_2d = (g_i[None, :, :] * u_r - g_r[None, :, :] * d1_i_list[x]).reshape(naux, nov)
                m1_r = (wc0 @ x1_r_2d - 0.5 * (wc1 @ x_r_2d)).reshape(naux, noc, nv)
                m1_i = (wc0 @ x1_i_2d - 0.5 * (wc1 @ x_i_2d)).reshape(naux, noc, nv)

            m1_r_pa_i = m1_r.reshape(naux * noc, nv)
            m1_i_pa_i = m1_i.reshape(naux * noc, nv)
            t_vv = (x_r_pa_i.T @ m1_r_pa_i) - (x_i_pa_i.T @ m1_i_pa_i)
            p1_vv[x] += (scale * (-2.0 * s_wt)) * (t_vv - t_vv.T)
            m1_r_i_pa = m1_r.transpose(1, 0, 2).reshape(noc, naux * nv)
            m1_i_i_pa = m1_i.transpose(1, 0, 2).reshape(noc, naux * nv)
            t_oo = (m1_r_i_pa @ x_r_i_pa.T) - (m1_i_i_pa @ x_i_i_pa.T)
            p1_oo[x] -= (scale * (-2.0 * s_wt)) * (t_oo - t_oo.T)

    if include_p1:
        r0o, r0v, rg0, r1o, r1v, rg1 = _mp2_response_unreg(
            b0_ia, b1_ia, eo_act, ev, f1_oo, f1_vv, -1.0, 1.0, need_mag=need_mag,
        )
        p0_oo += r0o
        p0_vv += r0v
        gam0 += rg0
        if need_mag:
            p1_oo += r1o
            p1_vv += r1v
            gam1 += rg1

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
    sigma2_mp2: float | None = None,
    reg_mode: str | None = None,
    complex_rpa_mode: int | None = None,
    frozen_core=None,
    response_gpus=None,
    max_tile_mb: int = 0,
    chunk_virt=128,
):
    """Exact analytic GPU correlated GIAO NMR shielding for closed-shell TenXC (v4 / v6).

    Parameters
    ----------
    tx : TenXC
        Converged closed-shell TenXC instance (e.g. TenXC.v4(mol) or TenXC.v6(mol)), optionally with
        implicit solvation (tx.solvent) and/or static/polarizable/ML embedding (tx.embedding).
    tol : float or None
        CPHF and Z-vector solver relative tolerance (default 1e-8).
    max_cycle : int
        Maximum PCG iterations for CPHF and Z-vector solvers.
    current_response : bool
        Include Dobson c-mGGA paramagnetic current response in the GKS reference (default False:
        post-SCF LR-dRPA + SR-OS/SS-MP2 already provides the many-body orbital current response).
    include_drpa, include_sr_mp2 : bool
        Toggle post-SCF LR-dRPA (+ xring) and SR-OS/SS-MP2 contributions independently.
    kappa_mp2, sigma2_mp2 : float or None
        Optional overrides for Lee-Head-Gordon kappa or Shee-Head-Gordon sigma^2 SR-MP2 regularization.
    reg_mode : str or None
        Regularization mode override: 'auto', 'none', 'kappa', 'sigma2_p1', or 'sigma2_p2'.
    complex_rpa_mode : int or None
        Complex dRPA magnetic response mode: 0 (legacy v4 Hermitized) or 1 (exact Casida/ACFD).
        Auto-selects 1 for TenXC.v6 (xring/sigma2/v6 sr_corr) and 0 for default TenXC.v4.
    frozen_core : bool, int, str, or None
        Override frozen-core setting (None uses tx.ncore/tx.frozen_core; 'auto'/True uses chemical core;
        int specifies explicit doubly-occupied core count).
    response_gpus : sequence, str, int, or None
        Optional GPU ordinals for multi-GPU frequency-node sharding of dRPA (+ AC-SOSEX/AXK).
    max_tile_mb : int
        Optional VRAM tile budget in MiB for GPU MP2/dRPA kernels (0 = automatic arena sizing).
    chunk_virt : int
        Virtual-orbital block size for CPU fallback B_{P, ab} contractions.
    """
    from .tenxc import imaginary_freq_quadrature, prune_auxmol_lr

    t_all = time.perf_counter()
    timings = {}
    if not hasattr(tx, "mo_coeff"):
        raise RuntimeError("Run TenXC.kernel() before correlated giao_shielding()")
    if tx.unrestricted or tx.mol.spin != 0:
        raise NotImplementedError("Analytic correlated GIAO-TenXC NMR currently supports closed-shell systems only")
    if abs(float(tx.a_lr_scf) - 1.0) > 1e-12:
        raise NotImplementedError("Analytic correlated GIAO-TenXC NMR requires a_lr_scf == 1.0")
    xmode = _resolve_xring_mode(tx)
    reg_kind, reg_param = _resolve_reg_params(
        tx, kappa_mp2=kappa_mp2, sigma2_mp2=sigma2_mp2, reg_mode=reg_mode,
    )
    crpa_mode = _resolve_complex_rpa_mode(tx, complex_rpa_mode, reg_kind=reg_kind)
    resp_gpus = _resolve_response_gpus(tx, response_gpus)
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
    ncore = min(_resolve_ncore(tx, frozen_core), nocc)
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
    coupled_pcm = solvent if emb_has_polarizer and getattr(solvent, "embedding", None) is embedding else None
    c_ext_far = embedding.far_field_cfit(dm0) if embedding is not None else None

    v_solv_0 = h1_solv_0 = None
    v_emb_0 = h1_emb_0 = None

    try:
        # ---- Step 1: GKS GIAO integrals, magnetic CPHF, and exact first-order orbitals C^(1),x ----
        t0 = time.perf_counter()
        h1_1e = (-0.5 * mol.intor("int1e_giao_irjxp", 3) - mol.intor("int1e_igkin", 3) - mol.intor("int1e_ignuc", 3))
        if mol.has_ecp():
            h1_1e = h1_1e - mol.intor_asymmetric("ECPscalar_ignuc", 3)
        if embedding is not None:
            _, v_e0 = embedding.energy_vmat(dm0, is_final=True)
            v_emb_0 = np.asarray(v_e0, dtype=float)
            h1_emb_0 = np.asarray(embedding.giao_h1(dm0), dtype=float)
            h1_1e = h1_1e + h1_emb_0
        if solvent is not None:
            _, v_s0 = solvent.energy_vmat(dm0, is_final=True)
            v_solv_0 = np.asarray(v_s0, dtype=float)
            h1_solv_0 = np.asarray(solvent.giao_h1(dm0), dtype=float)
            h1_1e = h1_1e + h1_solv_0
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
                    unreg_fn=mp2_fn_f, reg_mode=reg_kind, reg_param=reg_param, max_tile_mb=max_tile_mb,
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

        # 2b) Long-range dRPA (+ optional AC-SOSEX/AXK) and LR-OS/SS-MP2 (-c_os, -c_ss) on fit_corr_lr
        if do_drpa or do_mp2:
            fit_corr_lr = None
            try:
                if tx.auxmol_corr is not None:
                    from .gto import DensityFit
                    t_cf = time.perf_counter()
                    aux_corr_lr = prune_auxmol_lr(tx.auxmol_corr, omega, tx.lr_prune)
                    fit_corr_lr = DensityFit(mol, aux_corr_lr, fit_method="dense", gpus=tx._fit_gpus,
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
                        if _fn_accepts_kwarg(fit_corr_lr.drpa_nmr_response, "complex_rpa_mode"):
                            p0o, p0v, g0_r, p1o, p1v, g1_r = fit_corr_lr.drpa_nmr_response(
                                b0_l, b1_l, eo_act, ev, f1_oo_act, f1_vv, omegas, weights,
                                complex_rpa_mode=crpa_mode, xring_mode=xmode,
                                max_tile_mb=max_tile_mb, response_gpus=resp_gpus,
                            )
                        elif crpa_mode == 0 and xmode == 0:
                            p0o, p0v, g0_r, p1o, p1v, g1_r = fit_corr_lr.drpa_nmr_response(
                                b0_l, b1_l, eo_act, ev, f1_oo_act, f1_vv, omegas, weights,
                            )
                        else:
                            p0o, p0v, g0_r, p1o, p1v, g1_r = _drpa_response(
                                b0_l, b1_l, eo_act, ev, f1_oo_act, f1_vv, omegas, weights,
                                complex_rpa_mode=crpa_mode, xring_mode=xmode,
                            )
                    else:
                        p0o, p0v, g0_r, p1o, p1v, g1_r = _drpa_response(
                            b0_l, b1_l, eo_act, ev, f1_oo_act, f1_vv, omegas, weights,
                            complex_rpa_mode=crpa_mode, xring_mode=xmode,
                        )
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
                        unreg_fn=mp2_fn_l, reg_mode=reg_kind, reg_param=reg_param, max_tile_mb=max_tile_mb,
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

        use_gpu_fxc = _use_gpu_corr() and hasattr(fit_j, "fxc_set_ref")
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
            if solvent is not None and coupled_pcm is None:
                # With fixed external sources the continuum potential is affine in D.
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
                out += _polarizer_fd(embedding, coupled_pcm, dm0, mat, h)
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
            if solvent is not None and coupled_pcm is None:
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
                a1_known += _polarizer_fd(embedding, coupled_pcm, dm0, d_corr_0, hp, giao=True)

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
        if embedding is not None and (emb_has_pe or emb_has_polarizer) and getattr(embedding, "_engine", None) is not None:
            embedding.energy_vmat(dm0, is_final=True)
        if solvent is not None and getattr(solvent, "_engine", None) is not None:
            solvent.energy_vmat(dm0, is_final=True)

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
