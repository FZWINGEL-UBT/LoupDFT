"""Native GPU analytic nuclear gradients for molecular TenXC (Tier-1 GKS-SCF and Tier-2 correlated).

Tier-1 (`nuc_grad_scf`):
  Exact nuclear derivative of the TenXC range-separated hybrid GKS-SCF energy (RKS, UKS, ROKS, 1-electron,
  arbitrary `a_sr_scf` and `a_lr_scf`, implicit solvation and embedding) via GPU RSH `GtoDf::grad_jk[_uks]`
  and GPU mGGA/SR `GtoGrid::xc_grad[_uks]`.

Tier-2 (`nuc_grad_correlated`):
  Exact nuclear derivative of the full correlated TenXC energy (closed-shell RKS and open-shell UKS):
      E_tot = E_GKS + E_dRPA^LR + E_xring^LR + c_sr_os (E_OS^full - E_OS^LR) + c_sr_ss (E_SS^full - E_SS^LR)
  supporting pure LR-dRPA (`xring="none"`), LR-AC-SOSEX (`xring="sosex"`), LR-AXK (`xring="axk"`),
  unregularized / Lee-Head-Gordon kappa-regularized / Shee-Head-Gordon sigma^2-regularized SR-MP2,
  frozen core, and decoupled correlation auxiliary bases (`auxbasis_corr`). Uses:
  - GPU 0th-order `drpa_grad_density[_uks]`, `drpa_nmr_response[_uks](..., need_mag=False)` for `xring`,
    and 1-pass Ward-identity `mp2_grad_density` / `mp2_os_ab_grad_density` (`src/operators/gto_rpa_grad.cu`,
    `src/operators/gto_rpa_nmr.cu`)
  - GPU O(N^4) AO-contracted 3-index Lagrangian `GtoDf::gamma_lagrangian_nmr(..., need_mag=False)`
    avoiding the O(N_aux N_v^2) B_{P,ab} virtual-virtual tensor completely
  - Exact Handy-Schaefer real-symmetric Z-vector CPHF (RKS & spin-coupled UKS) reusing GPU `fxc_apply` / `get_j`
    / `get_k_right`
  - Exact 6-block energy-weighted Lagrangian W_corr (verified by W_{aI} == W_{Ia} off-diagonal symmetry)
  - Zero-extra-pass separable DF J+K cross-terms folded into `GtoDf::grad_jk[_uks](..., p_corr=...)`
  - Fused single-pass GPU `GtoGrid::xc_grad_relaxed[_uks]` for d/dR Tr[P_corr V_xc[D_0]]
  - GPU non-separable 3-center + 2-center DF integral derivatives `GtoDf::grad_corr[_uks]`

References:
- Handy & Schaefer, J. Chem. Phys. 81, 5031 (1984) (Z-vector method).
- Gill & Adamson, CPL 261, 105 (1996); Ahlrichs, PCCP 8, 3072 (2006) (range-separated Rys derivatives).
- Weigend & Haeser, Theor. Chem. Acc. 97, 331 (1997) (RI-MP2 analytic gradients).
- Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA analytic gradients).
- Jansen, Liu & Angyan, J. Chem. Phys. 133, 174106 (2010) (AC-SOSEX); Bates & Furche, J. Chem. Phys. 139, 171103 (2013) (AXK).
- Lee & Head-Gordon, JCTC 14, 5203 (2018) (kappa-MP2); Shee et al., JPCL 12, 12084 (2021) (sigma^2-MP2).
"""

from __future__ import annotations

import os
import time
import warnings

import numpy as np

from .gto_grad import _atom_of, _one_electron_and_nuc_grad, becke_radii_table


def _mp2_reg_spec(tx):
    """Map TenXC regularization attributes to (reg_mode, reg_param) matching gto_rpa_grad.hpp & RpaReg."""
    if hasattr(tx, "_reg_kind") and hasattr(tx, "_reg_param"):
        return int(tx._reg_kind), float(tx._reg_param)
    sigma2 = float(getattr(tx, "sigma2", 0.0) or 0.0)
    if sigma2 > 0.0:
        rm = str(getattr(tx, "reg_mode", "auto")).lower()
        power = 2 if (rm == "sigma2_p2" or int(getattr(tx, "sigma2_power", 1) or 1) == 2) else 1
        return (3 if power == 2 else 2), sigma2
    kappa = float(getattr(tx, "kappa", 0.0) or 0.0)
    if kappa > 0.0:
        return 1, kappa
    return 0, 0.0


def _validate_uncompressed(tx):
    if not hasattr(tx, "mo_coeff"):
        raise RuntimeError("Run TenXC.kernel() (or run_scf_only()) before computing nuclear gradients")
    if getattr(tx, "neural_xc_hook", None) is not None:
        raise NotImplementedError("Analytic nuclear gradients do not include neural_xc_hook derivatives")
    if len(tx._fit_gpus) > 1:
        raise NotImplementedError("Analytic nuclear gradients require single-GPU dense DF")
    if float(getattr(tx, "lr_compress", 0.0)) > 0.0 or float(getattr(tx, "lr_prune", 0.0)) > 0.0:
        raise NotImplementedError(
            "Analytic nuclear gradients require uncompressed, unpruned DF (lr_compress=0.0, lr_prune=0.0)"
        )


def run_scf_only(tx, dm0=None):
    """Run only Tier-1 TenXC GKS-SCF (skipping post-SCF correlation) for fast Tier-1 optimization."""
    if not hasattr(tx, "fit_j"):
        tx.build()
    elif not hasattr(tx, "fit_lr"):
        tx._build_lr()
    if tx.mol.nelectron == 1:
        tx._run_scf_one_electron()
    elif tx.unrestricted:
        tx._run_scf_uks(dm0=dm0)
    else:
        tx._run_scf_closed(dm0=dm0)
    tx.e_tot = tx.e_scf
    return tx.e_scf


def nuc_grad_scf(tx, timings=None, return_mm=False):
    """Tier-1 exact analytic nuclear gradient (natm, 3) Ha/Bohr of TenXC GKS-SCF energy `tx.e_scf`.

    Supports closed-shell RKS, unrestricted UKS, Guest-Saunders ROKS, 1-electron systems, arbitrary
    `a_sr_scf` / `a_lr_scf`, and optional implicit solvent / embedding.
    """
    _validate_uncompressed(tx)
    had_fits = getattr(tx, "fit_j", None) is not None and getattr(tx, "fit_lr", None) is not None
    tx._ensure_scf_fits()
    try:
        mol = tx.mol
        nao = mol.nao
        ao_atom = _atom_of(mol)
        aux_j_atom = _atom_of(tx.auxmol_j)
        aux_lr_atom = _atom_of(tx.auxmol_lr)
        a_sr_s = float(tx.a_sr_scf)
        a_lr_s = float(tx.a_lr_scf)
        w_klr_s = (a_lr_s - a_sr_s) if a_sr_s != 0.0 else a_lr_s
        full_kind = "r2scan" if tx.sr_x in ("r2scan", "r2scan_ityh") else "pbe"
        xs_sr_net = a_lr_s - a_sr_s  # (1 - a_sr_s) - (1 - a_lr_s)

        t0 = time.perf_counter()
        g = tx.grids
        tx._use_grid(g)
        coords = mol.atom_coords()
        radii = becke_radii_table(g)

        if mol.nelectron == 1:
            ca = tx.mo_coeff[:, :1]
            cb = np.zeros((nao, 0), dtype=float)
            dm = ca @ ca.T
            dme = (ca * float(tx.mo_energy[0])) @ ca.T
            de = _one_electron_and_nuc_grad(mol, dm, dme)
            t1 = time.perf_counter()
            ho, ha = tx.fit_j.grad_jk_uks(ca, cb, a_sr_s, dm_tot=dm, j_scale=1.0)
            np.add.at(de, ao_atom, ho)
            np.add.at(de, aux_j_atom, ha)
            if w_klr_s != 0.0:
                ho, ha = tx.fit_lr.grad_jk_uks(ca, cb, w_klr_s, dm_tot=None, j_scale=0.0)
                np.add.at(de, ao_atom, ho)
                np.add.at(de, aux_lr_atom, ha)
            t2 = time.perf_counter()
            ca_s2 = ca * np.sqrt(2.0)
            if xs_sr_net != 0.0:
                _, gxc = tx.fit_j.xc_grad(ca_s2, tx.sr_kind, xs_sr_net, 0.0, coords, ao_atom,
                                          g.atm_idx, g.quadrature_weights, radii, omega=tx.omega)
                de += 0.5 * gxc
            if a_lr_s < 1.0:
                _, gxc_f = tx.fit_j.xc_grad(ca_s2, full_kind, 1.0, 0.0, coords, ao_atom,
                                            g.atm_idx, g.quadrature_weights, radii, omega=0.0)
                de += 0.5 * (1.0 - a_lr_s) * gxc_f
            t3 = time.perf_counter()
        elif tx.unrestricted:
            ca_all, cb_all = tx.mo_coeff
            ea_all, eb_all = tx.mo_energy
            occa, occb = tx.mo_occ
            sela, selb = occa > 0, occb > 0
            ca = ca_all[:, sela] * np.sqrt(occa[sela]) if sela.any() else np.zeros((nao, 0), dtype=float)
            cb = cb_all[:, selb] * np.sqrt(occb[selb]) if selb.any() else np.zeros((nao, 0), dtype=float)
            dma = ca @ ca.T if ca.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
            dmb = cb @ cb.T if cb.shape[1] > 0 else np.zeros((nao, nao), dtype=float)
            dm = dma + dmb
            if getattr(tx, "restricted_open", False):
                # Guest-Saunders ROKS: mo_energy holds pseudo-Fock eigenvalues, so form exact
                # W_ROKS = C_oa (C_oa^T F_a C_oa) C_oa^T + C_ob (C_ob^T F_b C_ob) C_ob^T.
                va, vb, _ = tx._veff_uks(ca, cb)
                fa, fb = tx.h + va, tx.h + vb
                dme = np.zeros((nao, nao), dtype=float)
                if ca.shape[1] > 0:
                    dme += ca @ (ca.T @ fa @ ca) @ ca.T
                if cb.shape[1] > 0:
                    dme += cb @ (cb.T @ fb @ cb) @ cb.T
            else:
                dme = np.zeros((nao, nao), dtype=float)
                if sela.any():
                    dme += (ca_all[:, sela] * (occa[sela] * ea_all[sela])) @ ca_all[:, sela].T
                if selb.any():
                    dme += (cb_all[:, selb] * (occb[selb] * eb_all[selb])) @ cb_all[:, selb].T
            de = _one_electron_and_nuc_grad(mol, dm, dme)
            t1 = time.perf_counter()
            ho, ha = tx.fit_j.grad_jk_uks(ca, cb, a_sr_s, dm_tot=dm, j_scale=1.0)
            np.add.at(de, ao_atom, ho)
            np.add.at(de, aux_j_atom, ha)
            if w_klr_s != 0.0:
                ho, ha = tx.fit_lr.grad_jk_uks(ca, cb, w_klr_s, dm_tot=None, j_scale=0.0)
                np.add.at(de, ao_atom, ho)
                np.add.at(de, aux_lr_atom, ha)
            t2 = time.perf_counter()
            if xs_sr_net != 0.0 or tx.c_sr_scale != 0.0:
                _, gxc = tx.fit_j.xc_grad_uks(ca, cb, tx.sr_kind, xs_sr_net, tx.c_sr_scale, coords, ao_atom,
                                              g.atm_idx, g.quadrature_weights, radii, omega=tx.omega)
                de += gxc
            if a_lr_s < 1.0:
                _, gxc_f = tx.fit_j.xc_grad_uks(ca, cb, full_kind, 1.0, 0.0, coords, ao_atom,
                                                g.atm_idx, g.quadrature_weights, radii, omega=0.0)
                de += (1.0 - a_lr_s) * gxc_f
            t3 = time.perf_counter()
        else:
            occ, c, e = tx.mo_occ, tx.mo_coeff, tx.mo_energy
            sel = occ > 0
            x = c[:, sel] * np.sqrt(occ[sel])
            dm = x @ x.T
            dme = (c[:, sel] * (occ[sel] * e[sel])) @ c[:, sel].T
            de = _one_electron_and_nuc_grad(mol, dm, dme)
            t1 = time.perf_counter()
            ho, ha = tx.fit_j.grad_jk(x, a_sr_s, j_scale=1.0)
            np.add.at(de, ao_atom, ho)
            np.add.at(de, aux_j_atom, ha)
            if w_klr_s != 0.0:
                ho, ha = tx.fit_lr.grad_jk(x, w_klr_s, j_scale=0.0)
                np.add.at(de, ao_atom, ho)
                np.add.at(de, aux_lr_atom, ha)
            t2 = time.perf_counter()
            if xs_sr_net != 0.0 or tx.c_sr_scale != 0.0:
                _, gxc = tx.fit_j.xc_grad(x, tx.sr_kind, xs_sr_net, tx.c_sr_scale, coords, ao_atom,
                                          g.atm_idx, g.quadrature_weights, radii, omega=tx.omega)
                de += gxc
            if a_lr_s < 1.0:
                _, gxc_f = tx.fit_j.xc_grad(x, full_kind, 1.0, 0.0, coords, ao_atom,
                                            g.atm_idx, g.quadrature_weights, radii, omega=0.0)
                de += (1.0 - a_lr_s) * gxc_f
            t3 = time.perf_counter()

        g_mm = None
        if getattr(tx, "solvent", None) is not None:
            ts = time.perf_counter()
            if getattr(tx.solvent, "_engine", None) is None:
                tx.solvent.bind(tx)
            g_qm_s, _ = tx.solvent.grad(tx)
            de += np.asarray(g_qm_s, dtype=np.float64)
            if timings is not None:
                timings["grad_solvent"] = time.perf_counter() - ts
        if getattr(tx, "embedding", None) is not None:
            te = time.perf_counter()
            if getattr(tx.embedding, "_engine", None) is None:
                tx.embedding.bind(tx)
            g_qm_e, g_mm = tx.embedding.grad(tx)
            de += np.asarray(g_qm_e, dtype=np.float64)
            tx.grad_mm = g_mm
            if timings is not None:
                timings["grad_embedding"] = time.perf_counter() - te
        t4 = time.perf_counter()
        if timings is not None:
            timings.update(grad_1e=t1 - t0, grad_jk=t2 - t1, grad_xc=t3 - t2, grad=t4 - t0)
        if return_mm:
            return de, g_mm
        return de
    finally:
        if not had_fits:
            tx._release_scf_fits()


# ---- Self-contained real-symmetric PCG solvers for Tier-2 Z-vector CPHF ----

def _pcg_single(apply_a, rhs, diag, tol, max_cycle, verbose=False):
    """Preconditioned CG with GMRES fallback for symmetric positive-definite Z-vector linear system."""
    if rhs.size == 0 or float(np.linalg.norm(rhs)) < 1e-18:
        return np.zeros_like(rhs), 0
    rhs_norm = float(np.linalg.norm(rhs))
    u = np.zeros_like(rhs)
    r = rhs.copy()
    z = r / diag
    p = z.copy()
    rz = float(np.sum(r * z))
    need_gmres = False
    it = 0
    for it in range(1, max_cycle + 1):
        ap = apply_a(p)
        pap = float(np.sum(p * ap))
        if pap <= 0.0 or not np.isfinite(pap):
            need_gmres = True
            break
        alpha = rz / pap
        u += alpha * p
        r -= alpha * ap
        rel = float(np.linalg.norm(r)) / rhs_norm
        if verbose:
            print(f"  TenXC-Grad Z-vec CG {it:3d} rel={rel:.2e}", flush=True)
        if rel < tol:
            return u, it
        z = r / diag
        rzn = float(np.sum(r * z))
        p = z + (rzn / rz) * p
        rz = rzn

    if need_gmres or float(np.linalg.norm(r)) / rhs_norm >= tol:
        from scipy.sparse.linalg import LinearOperator, gmres
        shape = rhs.shape
        n = rhs.size
        inv_d = (1.0 / diag).ravel()
        gm_it = [0]

        def mv(v):
            gm_it[0] += 1
            return apply_a(v.reshape(shape)).ravel()

        sol, info = gmres(
            LinearOperator((n, n), matvec=mv, dtype=float), rhs.ravel(), x0=u.ravel(),
            M=LinearOperator((n, n), matvec=lambda v: inv_d * v, dtype=float),
            rtol=tol, atol=0.0, restart=20, maxiter=max(10, max_cycle // 4),
        )
        if info != 0:
            warnings.warn(f"TenXC-Grad RKS Z-vector GMRES did not fully converge (info={info}, tol={tol:.0e})")
        u = sol.reshape(shape).copy()
        it += gm_it[0]
    return u, it


def _pcg_coupled(apply_a, rhs_a, rhs_b, diag_a, diag_b, tol, max_cycle, verbose=False):
    """Spin-coupled PCG with GMRES fallback for UKS real Z-vector."""
    na_sz, nb_sz = rhs_a.size, rhs_b.size
    rhs_norm = float(np.sqrt(np.sum(rhs_a * rhs_a) + np.sum(rhs_b * rhs_b)))
    if (na_sz + nb_sz) == 0 or rhs_norm < 1e-18:
        return np.zeros_like(rhs_a), np.zeros_like(rhs_b), 0
    ua = np.zeros_like(rhs_a)
    ub = np.zeros_like(rhs_b)
    ra = rhs_a.copy()
    rb = rhs_b.copy()
    za = ra / diag_a if na_sz else ra.copy()
    zb = rb / diag_b if nb_sz else rb.copy()
    pa = za.copy()
    pb = zb.copy()
    rz = float(np.sum(ra * za) + np.sum(rb * zb))
    need_gmres = False
    it = 0
    for it in range(1, max_cycle + 1):
        apa, apb = apply_a(pa, pb)
        pap = float(np.sum(pa * apa) + np.sum(pb * apb))
        if pap <= 0.0 or not np.isfinite(pap):
            need_gmres = True
            break
        alpha = rz / pap
        ua += alpha * pa
        ub += alpha * pb
        ra -= alpha * apa
        rb -= alpha * apb
        rel = float(np.sqrt(np.sum(ra * ra) + np.sum(rb * rb))) / rhs_norm
        if verbose:
            print(f"  TenXC-Grad UKS Z-vec CG {it:3d} rel={rel:.2e}", flush=True)
        if rel < tol:
            return ua, ub, it
        za = ra / diag_a if na_sz else ra.copy()
        zb = rb / diag_b if nb_sz else rb.copy()
        rzn = float(np.sum(ra * za) + np.sum(rb * zb))
        beta = rzn / rz
        pa = za + beta * pa
        pb = zb + beta * pb
        rz = rzn

    if need_gmres or float(np.sqrt(np.sum(ra * ra) + np.sum(rb * rb))) / rhs_norm >= tol:
        from scipy.sparse.linalg import LinearOperator, gmres
        sa, sb = rhs_a.shape, rhs_b.shape
        ntot = na_sz + nb_sz
        inv_d = np.concatenate([(1.0 / diag_a).ravel() if na_sz else np.empty(0),
                                (1.0 / diag_b).ravel() if nb_sz else np.empty(0)])
        b_vec = np.concatenate([rhs_a.ravel(), rhs_b.ravel()])
        x0_vec = np.concatenate([ua.ravel(), ub.ravel()])
        gm_it = [0]

        def mv(v):
            gm_it[0] += 1
            oa, ob = apply_a(v[:na_sz].reshape(sa), v[na_sz:].reshape(sb))
            return np.concatenate([oa.ravel(), ob.ravel()])

        sol, info = gmres(
            LinearOperator((ntot, ntot), matvec=mv, dtype=float), b_vec, x0=x0_vec,
            M=LinearOperator((ntot, ntot), matvec=lambda v: inv_d * v, dtype=float),
            rtol=tol, atol=0.0, restart=20, maxiter=max(10, max_cycle // 4),
        )
        if info != 0:
            warnings.warn(f"TenXC-Grad UKS Z-vector GMRES did not fully converge (info={info}, tol={tol:.0e})")
        ua = sol[:na_sz].reshape(sa).copy()
        ub = sol[na_sz:].reshape(sb).copy()
        it += gm_it[0]
    return ua, ub, it


def _drpa_quad_endpoint_derivs_rks(fit, co_act, cv, eo_act, ev, nomega, dmin, dmax, xring_mode=0):
    """Exact scalar chain-rule derivatives (dE_corr/d(dmin), dE_corr/d(dmax)) for adaptive elliptic quadrature."""
    from .tenxc import imaginary_freq_quadrature
    h_lo = 1.0e-5 * dmin
    h_hi = 1.0e-5 * dmax

    def _eval(lo, hi):
        om, wt = imaginary_freq_quadrature(nomega, lo, hi)
        e_r, e_x, _ = fit.ri_drpa(
            co_act, cv, eo_act, ev, om, wt, spin_factor=2.0, xring_mode=xring_mode, ozaki_slices=0
        )
        return float(e_r) + (float(e_x) if xring_mode != 0 else 0.0)

    return (
        (_eval(dmin + h_lo, dmax) - _eval(dmin - h_lo, dmax)) / (2.0 * h_lo),
        (_eval(dmin, dmax + h_hi) - _eval(dmin, dmax - h_hi)) / (2.0 * h_hi),
    )


def _drpa_quad_endpoint_derivs_uks(fit, co_a, cv_a, eo_a, ev_a, co_b, cv_b, eo_b, ev_b, nomega, dmin, dmax,
                                   xring_mode=0):
    """Exact scalar chain-rule derivatives (dE_corr/d(dmin), dE_corr/d(dmax)) for UKS adaptive quadrature."""
    from .tenxc import imaginary_freq_quadrature
    h_lo = 1.0e-5 * dmin
    h_hi = 1.0e-5 * dmax

    def _eval(lo, hi):
        om, wt = imaginary_freq_quadrature(nomega, lo, hi)
        e_r, e_x, _ = fit.ri_drpa_uks(
            co_a, cv_a, eo_a, ev_a, co_b, cv_b, eo_b, ev_b, om, wt, xring_mode=xring_mode, ozaki_slices=0
        )
        return float(e_r) + (float(e_x) if xring_mode != 0 else 0.0)

    return (
        (_eval(dmin + h_lo, dmax) - _eval(dmin - h_lo, dmax)) / (2.0 * h_lo),
        (_eval(dmin, dmax + h_hi) - _eval(dmin, dmax - h_hi)) / (2.0 * h_hi),
    )


def _accum_fit_lagrangian_spin(fit, Co, Co_act, C_core, Cv, b0, gam0,
                               l0_ai, l0_ic, x_oo_act, y_ov, y_vv, chunk_virt=128):
    """Accumulate L^Gamma_{aI}, L^Gamma_{ic}, X_oo, Y_ov, Y_vv for one spin channel.

    Uses GPU AO-contracted `fit.gamma_lagrangian_nmr(..., need_mag=False)` (pure O(N^4), avoiding the
    O(N_aux N_v^2) virtual-virtual B_{P,ab} tensor) whenever on-device stored dense DF is available.
    """
    naux, noc, nv = gam0.shape
    nocc = Co.shape[1]
    ncore = C_core.shape[1]
    if naux == 0 or noc == 0 or nv == 0:
        return
    # X_oo_act[i, j] = sum_{P, a} B[P, i, a] Gamma[P, j, a]
    b0_i_pa = b0.transpose(1, 0, 2).reshape(noc, naux * nv)
    g0_i_pa = gam0.transpose(1, 0, 2).reshape(noc, naux * nv)
    x_oo_act += b0_i_pa @ g0_i_pa.T
    # Y_vv[a, b] = sum_{P, i} B[P, i, a] Gamma[P, i, b]
    b0_pi_a = b0.reshape(naux * noc, nv)
    g0_pi_a = gam0.reshape(naux * noc, nv)
    y_vv += b0_pi_a.T @ g0_pi_a

    # Y_{aI} = sum_{P, j} B[P, j, I] Gamma[P, j, a] (needed for W_corr OV block: w_ov = eo * z0^T + y_ov)
    b0_oo = fit.mo_tensor(Co_act, Co).transpose(2, 0, 1).reshape(naux * noc, nocc)
    y_ai = g0_pi_a.T @ b0_oo  # (nv, nocc)
    y_ov += y_ai.T

    use_ao_gpu = (
        os.environ.get("LOUPDFT_GRAD_AO_LAG", "1") != "0"
        and hasattr(fit, "gamma_lagrangian_nmr")
        and getattr(fit, "fit_method", "dense") == "dense"
        and not getattr(fit, "direct", False)
        and not getattr(fit, "work_host", False)
    )
    if use_ao_gpu:
        # GPU AO-contracted L^Gamma_{aI} = X_{ai} - Y_{aI} and L^Gamma_{ic} (Weigend & Haeser, TCA 97, 331, 1997)
        dl0_ai, _, dl0_ic, _ = fit.gamma_lagrangian_nmr(
            Co, Co_act, C_core, Cv, None, gam0, None, need_mag=False
        )
        l0_ai += dl0_ai
        if ncore > 0:
            l0_ic += dl0_ic
        return

    # CPU fallback when direct/work_host/local DF or LOUPDFT_GRAD_AO_LAG=0
    l0_ai -= y_ai
    for a0 in range(0, nv, chunk_virt):
        a1 = min(nv, a0 + chunk_virt)
        b0_ab = fit.mo_tensor(Cv[:, a0:a1], Cv).transpose(2, 0, 1)  # (naux, nb, nv)
        b0_a_pb = b0_ab.transpose(1, 0, 2).reshape(a1 - a0, naux * nv)
        l0_ai[a0:a1, ncore:nocc] += b0_a_pb @ g0_i_pa.T

    if ncore > 0:
        b0_cb = fit.mo_tensor(C_core, Cv).transpose(2, 0, 1)  # (naux, ncore, nv)
        b0_c_pb = b0_cb.transpose(1, 0, 2).reshape(ncore, naux * nv)
        l0_ic -= g0_i_pa @ b0_c_pb.T


def _accum_fit_lagrangian_and_grad_rks(fit, auxmol, mol_ao_atom, Co, Co_act, C_core, Cv, b0, gam0,
                                       l0_ai, l0_ic, x_oo_act, y_ov, y_vv, de_corr_df, chunk_virt=128):
    """Accumulate L^Gamma_{aI}, L^Gamma_{ic}, X_oo, Y_ov, Y_vv, and GPU non-separable 3c+2c DF gradient."""
    naux, noc, nv = gam0.shape
    if naux == 0 or noc == 0 or nv == 0:
        return
    _accum_fit_lagrangian_spin(
        fit, Co, Co_act, C_core, Cv, b0, gam0, l0_ai, l0_ic, x_oo_act, y_ov, y_vv, chunk_virt=chunk_virt
    )
    # Non-separable 3-center + 2-center DF integral derivatives on GPU
    ho, ha = fit.grad_corr(Co_act, Cv, b0, gam0)
    np.add.at(de_corr_df, mol_ao_atom, ho)
    np.add.at(de_corr_df, _atom_of(auxmol), ha)


def _accum_fit_lagrangian_uks_spin(fit, Co, Co_act, C_core, Cv, b0, gam0,
                                   l0_ai, l0_ic, x_oo_act, y_ov, y_vv, chunk_virt=128):
    """Accumulate L^Gamma_{aI}, L^Gamma_{ic}, X_oo, Y_ov, Y_vv for one UKS spin channel."""
    _accum_fit_lagrangian_spin(
        fit, Co, Co_act, C_core, Cv, b0, gam0, l0_ai, l0_ic, x_oo_act, y_ov, y_vv, chunk_virt=chunk_virt
    )


def _k_sym_dense(fit, mat):
    """GPU DF exchange K[M] for a general real symmetric AO matrix M."""
    sym = 0.5 * (mat + mat.T)
    k = fit.get_k(sym)
    return 0.5 * (k + k.T)


def _nuc_grad_corr_rks(tx, *, tol, max_cycle, include_drpa, include_sr_mp2, timings, return_parts, verbose, chunk_virt):
    from .gto import DensityFit
    from .tenxc import imaginary_freq_quadrature, num_core_orbitals

    t_all = time.perf_counter()
    mol = tx.mol
    nao = mol.nao
    ao_atom = _atom_of(mol)
    C = np.asarray(tx.mo_coeff, dtype=float)
    occ = np.asarray(tx.mo_occ, dtype=float)
    e = np.asarray(tx.mo_energy, dtype=float)
    nocc = int(np.count_nonzero(occ > 0))
    nv = nao - nocc
    if tx.ncore is not None:
        ncore = min(max(0, int(tx.ncore)), nocc)
    else:
        ncore = min(num_core_orbitals(mol) if tx.frozen_core else 0, nocc)
    noc = nocc - ncore
    if noc == 0 or nv == 0:
        g = nuc_grad_scf(tx, timings=timings)
        return (g, {"g_scf": g, "g_corr": np.zeros_like(g)}) if return_parts else g

    Co = C[:, :nocc]
    Cv = C[:, nocc:]
    Co_act = C[:, ncore:nocc]
    C_core = C[:, :ncore]
    eo = e[:nocc]
    ev = e[nocc:]
    eo_act = e[ncore:nocc]
    e_core = e[:ncore]
    X_rks = np.sqrt(2.0) * Co
    dm0 = X_rks @ X_rks.T
    dme_scf = (Co * (2.0 * eo)) @ Co.T

    a_sr = float(tx.a_sr_scf)
    w_klr = 1.0 - a_sr
    xc_kind = tx.sr_kind
    x_scale = 1.0 - a_sr
    c_scale = float(tx.c_sr_scale)
    omega = float(tx.omega)
    c_os = float(tx.c_sr_os) if include_sr_mp2 else 0.0
    c_ss = float(tx.c_sr_ss) if include_sr_mp2 else 0.0
    do_mp2 = include_sr_mp2 and (c_os != 0.0 or c_ss != 0.0)
    do_drpa = bool(include_drpa)
    xmode = {"none": 0, "sosex": 1, "axk": 2}[str(getattr(tx, "xring", "none"))]
    reg_mode, reg_param = _mp2_reg_spec(tx)

    p0_oo = np.zeros((noc, noc), dtype=float)
    p0_vv = np.zeros((nv, nv), dtype=float)
    l0_ai = np.zeros((nv, nocc), dtype=float)
    l0_ic = np.zeros((noc, ncore), dtype=float)
    x_oo_act = np.zeros((noc, noc), dtype=float)
    y_ov = np.zeros((nocc, nv), dtype=float)
    y_vv = np.zeros((nv, nv), dtype=float)
    de_corr_df = np.zeros((mol.natm, 3), dtype=float)

    # ---- Step 1: 0th-order correlation densities, L^Gamma, and non-separable 3c+2c DF gradients ----
    t0 = time.perf_counter()
    aux_corr = tx.auxmol_corr
    # 1a) Full-range SR-MP2 (+c_os, +c_ss)
    if do_mp2:
        fit_cf = None
        try:
            if aux_corr is not None:
                fit_cf = DensityFit(mol, aux_corr, fit_method="dense", gpus=tx._fit_gpus,
                                    omega=0.0, grid_gib=0.0, _require_stored=True)
                aux_used = aux_corr
            else:
                fit_cf = tx.fit_j
                aux_used = tx.auxmol_j
            b0_f = fit_cf.mo_tensor(Co_act, Cv).transpose(2, 0, 1).copy()
            p0o, p0v, g0_f = fit_cf.mp2_grad_density(b0_f, eo_act, ev, c_os, c_ss, reg_mode, reg_param)
            p0_oo += p0o
            p0_vv += p0v
            _accum_fit_lagrangian_and_grad_rks(fit_cf, aux_used, ao_atom, Co, Co_act, C_core, Cv, b0_f, g0_f,
                                               l0_ai, l0_ic, x_oo_act, y_ov, y_vv, de_corr_df, chunk_virt=chunk_virt)
            del b0_f, g0_f
        finally:
            if aux_corr is not None and fit_cf is not None:
                from ._lib import release_cached_devices
                fit_cf.close()
                del fit_cf
                release_cached_devices()

    # 1b) Long-range dRPA (+1) and LR-MP2 (-c_os, -c_ss)
    if do_drpa or do_mp2:
        fit_cl = None
        try:
            if aux_corr is not None:
                fit_cl = DensityFit(mol, aux_corr, fit_method="dense", gpus=tx._fit_gpus,
                                    omega=omega, lindep=tx.lindep_lr, grid_gib=0.0,
                                    compress=0.0, _require_stored=True)
                aux_used = aux_corr
            else:
                fit_cl = tx.fit_lr
                aux_used = tx.auxmol_lr
            b0_l = fit_cl.mo_tensor(Co_act, Cv).transpose(2, 0, 1).copy()
            g0_l = np.zeros_like(b0_l)
            if do_drpa:
                dmin = float(ev[0] - eo_act[-1])
                dmax = float(ev[-1] - eo_act[0])
                omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
                if xmode == 0:
                    p0o, p0v, g0_r = fit_cl.drpa_grad_density(b0_l, eo_act, ev, omegas, weights)
                else:
                    # Reuse GPU ground-state (need_mag=False) dRPA + AC-SOSEX/AXK (Piece 1 EX2 + Piece 2 Daleckii-Krein)
                    # Jansen, Liu & Angyan, JCP 133, 174106 (2010); Bates & Furche, JCP 139, 171103 (2013).
                    p0o, p0v, g0_r, _, _, _ = fit_cl.drpa_nmr_response(
                        b0_l, None, eo_act, ev, None, None, omegas, weights,
                        complex_rpa_mode=1, xring_mode=xmode, need_mag=False,
                        response_gpus=getattr(tx, "response_gpus", None),
                    )
                p0_oo += p0o
                p0_vv += p0v
                g0_l += g0_r
                # Adaptive quadrature endpoint chain-rule correction (exact FD parity even at moderate nomega)
                a_min, a_max = _drpa_quad_endpoint_derivs_rks(
                    fit_cl, Co_act, Cv, eo_act, ev, tx.nomega, dmin, dmax, xring_mode=xmode
                )
                if abs(a_min) > 1e-13:
                    p0_vv[0, 0] += a_min
                    p0_oo[-1, -1] -= a_min
                if abs(a_max) > 1e-13:
                    p0_vv[-1, -1] += a_max
                    p0_oo[0, 0] -= a_max
            if do_mp2:
                p0o, p0v, g0_m = fit_cl.mp2_grad_density(b0_l, eo_act, ev, -c_os, -c_ss, reg_mode, reg_param)
                p0_oo += p0o
                p0_vv += p0v
                g0_l += g0_m
            _accum_fit_lagrangian_and_grad_rks(fit_cl, aux_used, ao_atom, Co, Co_act, C_core, Cv, b0_l, g0_l,
                                               l0_ai, l0_ic, x_oo_act, y_ov, y_vv, de_corr_df, chunk_virt=chunk_virt)
            del b0_l, g0_l
        finally:
            if aux_corr is not None and fit_cl is not None:
                from ._lib import release_cached_devices
                fit_cl.close()
                del fit_cl
                release_cached_devices()
    t1 = time.perf_counter()

    # ---- Step 2: Real-symmetric Z-vector CPHF ----
    fit_j = tx.fit_j
    fit_lr = tx.fit_lr
    tx._use_grid(tx.grids)
    z0_ca = -l0_ic / (eo_act[:, None] - e_core[None, :]) if (ncore > 0 and noc > 0) else np.zeros((noc, 0))
    d_unrel = Co_act @ p0_oo @ Co_act.T + Cv @ p0_vv @ Cv.T
    if ncore > 0 and noc > 0:
        d_ca = Co_act @ z0_ca @ C_core.T
        d_unrel = d_unrel + d_ca + d_ca.T
    d_unrel = 0.5 * (d_unrel + d_unrel.T)

    use_gpu_fxc = hasattr(fit_j, "fxc_set_ref") and len(getattr(fit_j, "gpus", ())) <= 1
    if use_gpu_fxc and (x_scale != 0.0 or c_scale != 0.0):
        fit_j.fxc_set_ref(X_rks)

    def fxc_apply_sym(mat):
        if x_scale == 0.0 and c_scale == 0.0:
            return np.zeros_like(mat)
        norm = float(np.linalg.norm(mat))
        if norm < 1e-18:
            return np.zeros_like(mat)
        if use_gpu_fxc:
            h = 1.0e-6 / norm
            return fit_j.fxc_apply(kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega, dm_delta=mat, h=h)
        h = 5.0e-6 / norm
        _, _, vp = fit_j.vxc(dm=dm0 + h * mat, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega)
        _, _, vm = fit_j.vxc(dm=dm0 - h * mat, kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega)
        return (vp - vm) / (2.0 * h)

    def fxc_apply_ov_right(z_mat, cx):
        if x_scale == 0.0 and c_scale == 0.0:
            return np.zeros((nao, nocc), dtype=float)
        norm = float(np.linalg.norm(z_mat))
        if norm < 1e-18:
            return np.zeros((nao, nocc), dtype=float)
        if use_gpu_fxc:
            h = 1.0e-6 / norm
            return fit_j.fxc_apply(kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega,
                                   dx=cx, dy=Co, h=h, proj_right=True)
        h = 5.0e-6 / norm
        dz = 0.5 * h * cx
        _, _, vp = fit_j.vxc(None, xc_kind, x_scale, c_scale, factors=np.sqrt(2.0) * (Co + dz), omega=omega)
        _, _, vm = fit_j.vxc(None, xc_kind, x_scale, c_scale, factors=np.sqrt(2.0) * (Co - dz), omega=omega)
        return ((vp - vm) / (2.0 * h)) @ Co

    k_fits = []
    if a_sr != 0.0:
        fit_j.set_k_single(False)
        fit_j.set_k_right(Co)
        k_fits.append((fit_j, a_sr))
    if w_klr != 0.0:
        fit_lr.set_k_single(False)
        fit_lr.set_k_right(Co)
        k_fits.append((fit_lr, w_klr))

    k0_unrel = np.zeros((nao, nao), dtype=float)
    if a_sr != 0.0:
        k0_unrel -= 0.5 * a_sr * _k_sym_dense(fit_j, d_unrel)
    if w_klr != 0.0:
        k0_unrel -= 0.5 * w_klr * _k_sym_dense(fit_lr, d_unrel)
    a0_unrel = fit_j.get_j(d_unrel) + fxc_apply_sym(d_unrel) + k0_unrel
    a0_unrel = 0.5 * (a0_unrel + a0_unrel.T)

    de_vo = ev[:, None] - eo[None, :]
    rhs_z0 = -(l0_ai + 2.0 * (Cv.T @ a0_unrel @ Co))

    def apply_z0(z_mat):
        cx = Cv @ z_mat
        dm_z = cx @ Co.T
        dm_z = dm_z + dm_z.T
        h_z_co = fit_j.get_j(dm_z) @ Co + fxc_apply_ov_right(z_mat, cx)
        for fk, wk in k_fits:
            kz = fk.get_k_right([cx], anti=False)[0]
            h_z_co -= 0.5 * wk * ((kz + kz.T) @ Co)
        return de_vo * z_mat + 2.0 * (Cv.T @ h_z_co)

    z0, it_z0 = _pcg_single(apply_z0, rhs_z0, de_vo, tol, max_cycle, verbose=verbose)
    cx_z0 = Cv @ z0
    d_z0 = cx_z0 @ Co.T
    d_corr = 0.5 * ((d_unrel + d_z0 + d_z0.T) + (d_unrel + d_z0 + d_z0.T).T)

    k0_tot = k0_unrel.copy()
    for fk, wk in k_fits:
        kz0 = fk.get_k_right([cx_z0], anti=False)[0]
        k0_tot -= 0.5 * wk * (kz0 + kz0.T)
    a0_tot = fit_j.get_j(d_corr) + fxc_apply_sym(d_corr) + k0_tot
    a0_tot = 0.5 * (a0_tot + a0_tot.T)
    t2 = time.perf_counter()

    # ---- Step 3: Exact 6-block energy-weighted Lagrangian W_corr ----
    w_mo = np.zeros((nao, nao), dtype=float)
    w_mo[:nocc, :nocc] = 2.0 * (Co.T @ a0_tot @ Co)
    if ncore > 0 and noc > 0:
        w_ic = eo_act[:, None] * z0_ca
        w_mo[ncore:nocc, :ncore] += w_ic
        w_mo[:ncore, ncore:nocc] += w_ic.T
    w_mo[ncore:nocc, ncore:nocc] += 0.5 * (eo_act[:, None] + eo_act[None, :]) * p0_oo + 0.5 * (x_oo_act + x_oo_act.T)
    w_ov = eo[:, None] * z0.T + y_ov
    w_mo[:nocc, nocc:] = w_ov
    w_mo[nocc:, :nocc] = w_ov.T
    w_mo[nocc:, nocc:] = 0.5 * (ev[:, None] + ev[None, :]) * p0_vv + 0.5 * (y_vv + y_vv.T)
    w_corr_ao = C @ w_mo @ C.T
    w_corr_ao = 0.5 * (w_corr_ao + w_corr_ao.T)

    # ---- Step 4: Assemble total nuclear gradient (1e + separable J/K + fused relaxed XC + non-sep DF) ----
    de = _one_electron_and_nuc_grad(mol, dm0 + d_corr, dme_scf + w_corr_ao)
    t3 = time.perf_counter()
    ho_j, ha_j = fit_j.grad_jk(X_rks, a_sr, j_scale=1.0, p_corr=d_corr)
    np.add.at(de, ao_atom, ho_j)
    np.add.at(de, _atom_of(tx.auxmol_j), ha_j)
    if w_klr != 0.0:
        ho_lr, ha_lr = fit_lr.grad_jk(X_rks, w_klr, j_scale=0.0, p_corr=d_corr)
        np.add.at(de, ao_atom, ho_lr)
        np.add.at(de, _atom_of(tx.auxmol_lr), ha_lr)
    t4 = time.perf_counter()
    g = tx.grids
    tx._use_grid(g)
    h_xc = 1.0e-6 / max(float(np.linalg.norm(d_corr)), 1.0e-12)
    _, gxc = fit_j.xc_grad_relaxed(X_rks, d_corr, xc_kind, x_scale, c_scale, mol.atom_coords(), ao_atom,
                                   g.atm_idx, g.quadrature_weights, becke_radii_table(g), omega=omega, h=h_xc)
    de += gxc + de_corr_df
    t5 = time.perf_counter()

    if timings is not None:
        timings.update(
            corr_density_and_df=t1 - t0, zvec_real=t2 - t1, zvec_iterations=it_z0,
            grad_1e=t3 - t2, grad_jk_sep=t4 - t3, grad_xc_relaxed=t5 - t4, grad_total=t5 - t_all,
        )
    if return_parts:
        w_vo_res = float(np.max(np.abs((ev[:, None] * z0 + l0_ai + y_ov.T + 2.0 * (Cv.T @ a0_tot @ Co)) - w_ov.T)))
        return de, dict(d_corr=d_corr, w_corr_ao=w_corr_ao, de_corr_df=de_corr_df, w_symmetry_err=w_vo_res)
    return de


def _nuc_grad_corr_uks(tx, *, tol, max_cycle, include_drpa, include_sr_mp2, timings, return_parts, verbose, chunk_virt):
    from .gto import DensityFit
    from .tenxc import imaginary_freq_quadrature, num_core_orbitals

    t_all = time.perf_counter()
    mol = tx.mol
    nao = mol.nao
    na, nb = mol.nelec
    ao_atom = _atom_of(mol)
    Ca, Cb = np.asarray(tx.mo_coeff[0], dtype=float), np.asarray(tx.mo_coeff[1], dtype=float)
    ea, eb = np.asarray(tx.mo_energy[0], dtype=float), np.asarray(tx.mo_energy[1], dtype=float)
    nva, nvb = nao - na, nao - nb
    if tx.ncore is not None:
        ncore = max(0, int(tx.ncore))
    else:
        ncore = num_core_orbitals(mol) if tx.frozen_core else 0
    ncore_a = min(ncore, na)
    ncore_b = min(ncore, nb)
    noc_a = na - ncore_a
    noc_b = nb - ncore_b
    if (noc_a == 0 or nva == 0) and (noc_b == 0 or nvb == 0):
        g = nuc_grad_scf(tx, timings=timings)
        return (g, {"g_scf": g, "g_corr": np.zeros_like(g)}) if return_parts else g

    Co_a, Cv_a = Ca[:, :na], Ca[:, na:]
    Co_b, Cv_b = Cb[:, :nb], Cb[:, nb:]
    Co_act_a, C_core_a = Ca[:, ncore_a:na], Ca[:, :ncore_a]
    Co_act_b, C_core_b = Cb[:, ncore_b:nb], Cb[:, :ncore_b]
    eo_a, ev_a = ea[:na], ea[na:]
    eo_b, ev_b = eb[:nb], eb[nb:]
    eo_act_a, e_core_a = ea[ncore_a:na], ea[:ncore_a]
    eo_act_b, e_core_b = eb[ncore_b:nb], eb[:ncore_b]

    dm0_a = Co_a @ Co_a.T if na > 0 else np.zeros((nao, nao), dtype=float)
    dm0_b = Co_b @ Co_b.T if nb > 0 else np.zeros((nao, nao), dtype=float)
    dme_scf = ((Co_a * eo_a) @ Co_a.T if na > 0 else 0.0) + ((Co_b * eo_b) @ Co_b.T if nb > 0 else 0.0)
    if np.ndim(dme_scf) == 0:
        dme_scf = np.zeros((nao, nao), dtype=float)

    a_sr = float(tx.a_sr_scf)
    w_klr = 1.0 - a_sr
    xc_kind = tx.sr_kind
    x_scale = 1.0 - a_sr
    c_scale = float(tx.c_sr_scale)
    omega = float(tx.omega)
    c_os = float(tx.c_sr_os) if include_sr_mp2 else 0.0
    c_ss = float(tx.c_sr_ss) if include_sr_mp2 else 0.0
    do_mp2 = include_sr_mp2 and (c_os != 0.0 or c_ss != 0.0)
    do_drpa = bool(include_drpa)
    xmode = {"none": 0, "sosex": 1, "axk": 2}[str(getattr(tx, "xring", "none"))]
    reg_mode, reg_param = _mp2_reg_spec(tx)

    p0_oo_a, p0_vv_a = np.zeros((noc_a, noc_a)), np.zeros((nva, nva))
    p0_oo_b, p0_vv_b = np.zeros((noc_b, noc_b)), np.zeros((nvb, nvb))
    l0_ai_a, l0_ic_a = np.zeros((nva, na)), np.zeros((noc_a, ncore_a))
    l0_ai_b, l0_ic_b = np.zeros((nvb, nb)), np.zeros((noc_b, ncore_b))
    x_oo_a, y_ov_a, y_vv_a = np.zeros((noc_a, noc_a)), np.zeros((na, nva)), np.zeros((nva, nva))
    x_oo_b, y_ov_b, y_vv_b = np.zeros((noc_b, noc_b)), np.zeros((nb, nvb)), np.zeros((nvb, nvb))
    de_corr_df = np.zeros((mol.natm, 3), dtype=float)

    def _run_mp2_fit(fit, b0_a, b0_b, w_os, w_ss):
        ga = np.zeros_like(b0_a)
        gb = np.zeros_like(b0_b)
        poa, pva = np.zeros((noc_a, noc_a)), np.zeros((nva, nva))
        pob, pvb = np.zeros((noc_b, noc_b)), np.zeros((nvb, nvb))
        if w_ss != 0.0:
            if noc_a >= 2 and nva > 0:
                po, pv, g = fit.mp2_grad_density(b0_a, eo_act_a, ev_a, 0.0, 0.5 * w_ss, reg_mode, reg_param)
                poa += po
                pva += pv
                ga += g
            if noc_b >= 2 and nvb > 0:
                po, pv, g = fit.mp2_grad_density(b0_b, eo_act_b, ev_b, 0.0, 0.5 * w_ss, reg_mode, reg_param)
                pob += po
                pvb += pv
                gb += g
        if w_os != 0.0 and noc_a > 0 and nva > 0 and noc_b > 0 and nvb > 0:
            po1, pv1, g1, po2, pv2, g2 = fit.mp2_os_ab_grad_density(
                b0_a, eo_act_a, ev_a, b0_b, eo_act_b, ev_b, w_os, reg_mode, reg_param
            )
            poa += po1
            pva += pv1
            ga += g1
            pob += po2
            pvb += pv2
            gb += g2
        return poa, pva, ga, pob, pvb, gb

    # ---- Step 1: 0th-order correlation densities, L^Gamma, and non-separable 3c+2c DF gradients ----
    t0 = time.perf_counter()
    aux_corr = tx.auxmol_corr
    if do_mp2:
        fit_cf = None
        try:
            if aux_corr is not None:
                fit_cf = DensityFit(mol, aux_corr, fit_method="dense", gpus=tx._fit_gpus,
                                    omega=0.0, grid_gib=0.0, _require_stored=True)
                aux_used = aux_corr
            else:
                fit_cf = tx.fit_j
                aux_used = tx.auxmol_j
            naux_f = fit_cf.naux
            b0_af = fit_cf.mo_tensor(Co_act_a, Cv_a).transpose(2, 0, 1).copy() if (noc_a > 0 and nva > 0) else np.zeros((naux_f, noc_a, nva))
            b0_bf = fit_cf.mo_tensor(Co_act_b, Cv_b).transpose(2, 0, 1).copy() if (noc_b > 0 and nvb > 0) else np.zeros((naux_f, noc_b, nvb))
            poa, pva, g_af, pob, pvb, g_bf = _run_mp2_fit(fit_cf, b0_af, b0_bf, c_os, c_ss)
            p0_oo_a += poa
            p0_vv_a += pva
            p0_oo_b += pob
            p0_vv_b += pvb
            _accum_fit_lagrangian_uks_spin(fit_cf, Co_a, Co_act_a, C_core_a, Cv_a, b0_af, g_af,
                                           l0_ai_a, l0_ic_a, x_oo_a, y_ov_a, y_vv_a, chunk_virt=chunk_virt)
            _accum_fit_lagrangian_uks_spin(fit_cf, Co_b, Co_act_b, C_core_b, Cv_b, b0_bf, g_bf,
                                           l0_ai_b, l0_ic_b, x_oo_b, y_ov_b, y_vv_b, chunk_virt=chunk_virt)
            ho, ha = fit_cf.grad_corr_uks(Co_act_a, Cv_a, b0_af, g_af, Co_act_b, Cv_b, b0_bf, g_bf)
            np.add.at(de_corr_df, ao_atom, ho)
            np.add.at(de_corr_df, _atom_of(aux_used), ha)
            del b0_af, b0_bf, g_af, g_bf
        finally:
            if aux_corr is not None and fit_cf is not None:
                from ._lib import release_cached_devices
                fit_cf.close()
                del fit_cf
                release_cached_devices()

    if do_drpa or do_mp2:
        fit_cl = None
        try:
            if aux_corr is not None:
                fit_cl = DensityFit(mol, aux_corr, fit_method="dense", gpus=tx._fit_gpus,
                                    omega=omega, lindep=tx.lindep_lr, grid_gib=0.0,
                                    compress=0.0, _require_stored=True)
                aux_used = aux_corr
            else:
                fit_cl = tx.fit_lr
                aux_used = tx.auxmol_lr
            naux_l = fit_cl.naux
            b0_al = fit_cl.mo_tensor(Co_act_a, Cv_a).transpose(2, 0, 1).copy() if (noc_a > 0 and nva > 0) else np.zeros((naux_l, noc_a, nva))
            b0_bl = fit_cl.mo_tensor(Co_act_b, Cv_b).transpose(2, 0, 1).copy() if (noc_b > 0 and nvb > 0) else np.zeros((naux_l, noc_b, nvb))
            g_al = np.zeros_like(b0_al)
            g_bl = np.zeros_like(b0_bl)
            if do_drpa:
                gaps_min, gaps_max = [], []
                if noc_a > 0 and nva > 0:
                    gaps_min.append((float(ev_a[0] - eo_act_a[-1]), 0))
                    gaps_max.append((float(ev_a[-1] - eo_act_a[0]), 0))
                if noc_b > 0 and nvb > 0:
                    gaps_min.append((float(ev_b[0] - eo_act_b[-1]), 1))
                    gaps_max.append((float(ev_b[-1] - eo_act_b[0]), 1))
                dmin, sp_min = min(gaps_min, key=lambda x: x[0])
                dmax, sp_max = max(gaps_max, key=lambda x: x[0])
                omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
                if xmode == 0:
                    poa, pva, ga, pob, pvb, gb = fit_cl.drpa_grad_density_uks(
                        b0_al, eo_act_a, ev_a, b0_bl, eo_act_b, ev_b, omegas, weights
                    )
                else:
                    # Reuse GPU ground-state (need_mag=False) UKS dRPA + AC-SOSEX/AXK (Piece 1 EX2 + Piece 2)
                    poa, pva, ga, pob, pvb, gb, _, _, _, _, _, _ = fit_cl.drpa_nmr_response_uks(
                        b0_al, None, eo_act_a, ev_a, None, None,
                        b0_bl, None, eo_act_b, ev_b, None, None,
                        omegas, weights, complex_rpa_mode=1, xring_mode=xmode, need_mag=False,
                        response_gpus=getattr(tx, "response_gpus", None),
                    )
                p0_oo_a += poa
                p0_vv_a += pva
                g_al += ga
                p0_oo_b += pob
                p0_vv_b += pvb
                g_bl += gb
                a_min, a_max = _drpa_quad_endpoint_derivs_uks(
                    fit_cl, Co_act_a, Cv_a, eo_act_a, ev_a, Co_act_b, Cv_b, eo_act_b, ev_b,
                    tx.nomega, dmin, dmax, xring_mode=xmode,
                )
                if abs(a_min) > 1e-13:
                    if sp_min == 0:
                        p0_vv_a[0, 0] += a_min
                        p0_oo_a[-1, -1] -= a_min
                    else:
                        p0_vv_b[0, 0] += a_min
                        p0_oo_b[-1, -1] -= a_min
                if abs(a_max) > 1e-13:
                    if sp_max == 0:
                        p0_vv_a[-1, -1] += a_max
                        p0_oo_a[0, 0] -= a_max
                    else:
                        p0_vv_b[-1, -1] += a_max
                        p0_oo_b[0, 0] -= a_max
            if do_mp2:
                poa, pva, ga, pob, pvb, gb = _run_mp2_fit(fit_cl, b0_al, b0_bl, -c_os, -c_ss)
                p0_oo_a += poa
                p0_vv_a += pva
                g_al += ga
                p0_oo_b += pob
                p0_vv_b += pvb
                g_bl += gb
            _accum_fit_lagrangian_uks_spin(fit_cl, Co_a, Co_act_a, C_core_a, Cv_a, b0_al, g_al,
                                           l0_ai_a, l0_ic_a, x_oo_a, y_ov_a, y_vv_a, chunk_virt=chunk_virt)
            _accum_fit_lagrangian_uks_spin(fit_cl, Co_b, Co_act_b, C_core_b, Cv_b, b0_bl, g_bl,
                                           l0_ai_b, l0_ic_b, x_oo_b, y_ov_b, y_vv_b, chunk_virt=chunk_virt)
            ho, ha = fit_cl.grad_corr_uks(Co_act_a, Cv_a, b0_al, g_al, Co_act_b, Cv_b, b0_bl, g_bl)
            np.add.at(de_corr_df, ao_atom, ho)
            np.add.at(de_corr_df, _atom_of(aux_used), ha)
            del b0_al, b0_bl, g_al, g_bl
        finally:
            if aux_corr is not None and fit_cl is not None:
                from ._lib import release_cached_devices
                fit_cl.close()
                del fit_cl
                release_cached_devices()
    t1 = time.perf_counter()

    # ---- Step 2: Spin-coupled real Z-vector CPHF ----
    fit_j = tx.fit_j
    fit_lr = tx.fit_lr
    tx._use_grid(tx.grids)
    fit_j.set_k_single(False)
    fit_lr.set_k_single(False)

    z0_ca_a = -l0_ic_a / (eo_act_a[:, None] - e_core_a[None, :]) if (ncore_a > 0 and noc_a > 0) else np.zeros((noc_a, 0))
    z0_ca_b = -l0_ic_b / (eo_act_b[:, None] - e_core_b[None, :]) if (ncore_b > 0 and noc_b > 0) else np.zeros((noc_b, 0))

    d_unrel_a = (Co_act_a @ p0_oo_a @ Co_act_a.T if noc_a > 0 else 0.0) + (Cv_a @ p0_vv_a @ Cv_a.T if nva > 0 else 0.0)
    if np.ndim(d_unrel_a) == 0:
        d_unrel_a = np.zeros((nao, nao), dtype=float)
    if ncore_a > 0 and noc_a > 0:
        d_ca = Co_act_a @ z0_ca_a @ C_core_a.T
        d_unrel_a = d_unrel_a + d_ca + d_ca.T
    d_unrel_a = 0.5 * (d_unrel_a + d_unrel_a.T)

    d_unrel_b = (Co_act_b @ p0_oo_b @ Co_act_b.T if noc_b > 0 else 0.0) + (Cv_b @ p0_vv_b @ Cv_b.T if nvb > 0 else 0.0)
    if np.ndim(d_unrel_b) == 0:
        d_unrel_b = np.zeros((nao, nao), dtype=float)
    if ncore_b > 0 and noc_b > 0:
        d_cb = Co_act_b @ z0_ca_b @ C_core_b.T
        d_unrel_b = d_unrel_b + d_cb + d_cb.T
    d_unrel_b = 0.5 * (d_unrel_b + d_unrel_b.T)

    use_gpu_fxc_uks = (
        hasattr(fit_j, "fxc_set_ref_uks")
        and hasattr(fit_j, "fxc_apply_uks")
        and len(getattr(fit_j, "gpus", ())) <= 1
    )
    if use_gpu_fxc_uks and (x_scale != 0.0 or c_scale != 0.0):
        fit_j.fxc_set_ref_uks(Co_a, Co_b)

    def fxc_apply_sym_uks(da, db):
        if x_scale == 0.0 and c_scale == 0.0:
            return np.zeros((nao, nao), dtype=float), np.zeros((nao, nao), dtype=float)
        norm = max(float(np.linalg.norm(da)), float(np.linalg.norm(db)))
        if norm < 1e-18:
            return np.zeros((nao, nao), dtype=float), np.zeros((nao, nao), dtype=float)
        if use_gpu_fxc_uks:
            h = 1.0e-6 / norm
            return fit_j.fxc_apply_uks(
                kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega,
                dma_delta=da, dmb_delta=db, h=h, proj_right=False,
            )
        h = 5.0e-6 / norm
        _, _, vap, vbp = fit_j.vxc_uks_rs(dm0_a + h * da, dm0_b + h * db, xc_kind, x_scale, c_scale, omega=omega)
        _, _, vam, vbm = fit_j.vxc_uks_rs(dm0_a - h * da, dm0_b - h * db, xc_kind, x_scale, c_scale, omega=omega)
        return (vap - vam) / (2.0 * h), (vbp - vbm) / (2.0 * h)

    def fxc_apply_ov_right_uks(cva_z, cvb_z):
        if x_scale == 0.0 and c_scale == 0.0:
            return np.zeros((nao, na), dtype=float), np.zeros((nao, nb), dtype=float)
        dza = cva_z if cva_z is not None else np.zeros((nao, na), dtype=float)
        dzb = cvb_z if cvb_z is not None else np.zeros((nao, nb), dtype=float)
        norm = max(float(np.linalg.norm(dza)), float(np.linalg.norm(dzb)))
        if norm < 1e-18:
            return np.zeros((nao, na), dtype=float), np.zeros((nao, nb), dtype=float)
        if use_gpu_fxc_uks:
            h = 1.0e-6 / norm
            return fit_j.fxc_apply_uks(
                kind=xc_kind, x_scale=x_scale, c_scale=c_scale, omega=omega,
                dxa=dza, dya=Co_a, dxb=dzb, dyb=Co_b, h=h, proj_right=True,
            )
        h = 5.0e-6 / norm
        cpa = Co_a + h * dza if na > 0 else Co_a
        cma = Co_a - h * dza if na > 0 else Co_a
        cpb = Co_b + h * dzb if nb > 0 else Co_b
        cmb = Co_b - h * dzb if nb > 0 else Co_b
        _, _, vap, vbp = fit_j.vxc_uks_rs(None, None, xc_kind, x_scale, c_scale, factors_a=cpa, factors_b=cpb, omega=omega)
        _, _, vam, vbm = fit_j.vxc_uks_rs(None, None, xc_kind, x_scale, c_scale, factors_a=cma, factors_b=cmb, omega=omega)
        return (
            ((vap - vam) / (2.0 * h)) @ Co_a if na > 0 else np.zeros((nao, 0), dtype=float),
            ((vbp - vbm) / (2.0 * h)) @ Co_b if nb > 0 else np.zeros((nao, 0), dtype=float),
        )

    def h0_sym_uks(da, db):
        vj = fit_j.get_j(da + db)
        vxa, vxb = fxc_apply_sym_uks(da, db)
        ha, hb = vj + vxa, vj + vxb
        if a_sr != 0.0:
            ha = ha - a_sr * _k_sym_dense(fit_j, da)
            hb = hb - a_sr * _k_sym_dense(fit_j, db)
        if w_klr != 0.0:
            ha = ha - w_klr * _k_sym_dense(fit_lr, da)
            hb = hb - w_klr * _k_sym_dense(fit_lr, db)
        return 0.5 * (ha + ha.T), 0.5 * (hb + hb.T)

    a0_unrel_a, a0_unrel_b = h0_sym_uks(d_unrel_a, d_unrel_b)
    de_a = (ev_a[:, None] - eo_a[None, :]) if (nva > 0 and na > 0) else np.zeros((nva, na))
    de_b = (ev_b[:, None] - eo_b[None, :]) if (nvb > 0 and nb > 0) else np.zeros((nvb, nb))
    rhs_a = -(l0_ai_a + (Cv_a.T @ a0_unrel_a @ Co_a)) if (nva > 0 and na > 0) else np.zeros((nva, na))
    rhs_b = -(l0_ai_b + (Cv_b.T @ a0_unrel_b @ Co_b)) if (nvb > 0 and nb > 0) else np.zeros((nvb, nb))

    def apply_z0_uks(za, zb):
        cva_z = (Cv_a @ za) if za.size else None
        cvb_z = (Cv_b @ zb) if zb.size else None
        dm_za = (cva_z @ Co_a.T + (cva_z @ Co_a.T).T) if cva_z is not None else np.zeros((nao, nao), dtype=float)
        dm_zb = (cvb_z @ Co_b.T + (cvb_z @ Co_b.T).T) if cvb_z is not None else np.zeros((nao, nao), dtype=float)
        vj = fit_j.get_j(dm_za + dm_zb)
        vxa_co, vxb_co = fxc_apply_ov_right_uks(cva_z, cvb_z)
        ha_co = (vj @ Co_a + vxa_co) if na > 0 else np.zeros((nao, 0), dtype=float)
        hb_co = (vj @ Co_b + vxb_co) if nb > 0 else np.zeros((nao, 0), dtype=float)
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

    z0_a, z0_b, it_z0 = _pcg_coupled(apply_z0_uks, rhs_a, rhs_b, de_a, de_b, tol, max_cycle, verbose=verbose)
    d_corr_a = d_unrel_a.copy()
    if z0_a.size:
        dz = Cv_a @ z0_a @ Co_a.T
        d_corr_a += dz + dz.T
    d_corr_a = 0.5 * (d_corr_a + d_corr_a.T)
    d_corr_b = d_unrel_b.copy()
    if z0_b.size:
        dz = Cv_b @ z0_b @ Co_b.T
        d_corr_b += dz + dz.T
    d_corr_b = 0.5 * (d_corr_b + d_corr_b.T)
    a0_tot_a, a0_tot_b = h0_sym_uks(d_corr_a, d_corr_b)
    t2 = time.perf_counter()

    # ---- Step 3: Exact 6-block energy-weighted Lagrangian W_corr (alpha + beta) ----
    def _build_w_spin(C_s, Co_s, nocc_s, ncore_s, eo_s, eo_act_s, ev_s, p0_oo_s, p0_vv_s, z0_ca_s, z0_s,
                      x_oo_s, y_ov_s, y_vv_s, a0_tot_s):
        w_mo = np.zeros((nao, nao), dtype=float)
        if nocc_s > 0:
            w_mo[:nocc_s, :nocc_s] = Co_s.T @ a0_tot_s @ Co_s
        noc_s = nocc_s - ncore_s
        if ncore_s > 0 and noc_s > 0:
            w_ic = eo_act_s[:, None] * z0_ca_s
            w_mo[ncore_s:nocc_s, :ncore_s] += w_ic
            w_mo[:ncore_s, ncore_s:nocc_s] += w_ic.T
        if noc_s > 0:
            w_mo[ncore_s:nocc_s, ncore_s:nocc_s] += (
                0.5 * (eo_act_s[:, None] + eo_act_s[None, :]) * p0_oo_s + 0.5 * (x_oo_s + x_oo_s.T)
            )
        if nocc_s > 0 and (nao - nocc_s) > 0:
            w_ov = eo_s[:, None] * z0_s.T + y_ov_s
            w_mo[:nocc_s, nocc_s:] = w_ov
            w_mo[nocc_s:, :nocc_s] = w_ov.T
        if (nao - nocc_s) > 0:
            w_mo[nocc_s:, nocc_s:] = 0.5 * (ev_s[:, None] + ev_s[None, :]) * p0_vv_s + 0.5 * (y_vv_s + y_vv_s.T)
        w_ao = C_s @ w_mo @ C_s.T
        return 0.5 * (w_ao + w_ao.T)

    w_corr_ao = (
        _build_w_spin(Ca, Co_a, na, ncore_a, eo_a, eo_act_a, ev_a, p0_oo_a, p0_vv_a, z0_ca_a, z0_a,
                      x_oo_a, y_ov_a, y_vv_a, a0_tot_a)
        + _build_w_spin(Cb, Co_b, nb, ncore_b, eo_b, eo_act_b, ev_b, p0_oo_b, p0_vv_b, z0_ca_b, z0_b,
                        x_oo_b, y_ov_b, y_vv_b, a0_tot_b)
    )

    # ---- Step 4: Assemble total nuclear gradient ----
    de = _one_electron_and_nuc_grad(mol, (dm0_a + dm0_b) + (d_corr_a + d_corr_b), dme_scf + w_corr_ao)
    t3 = time.perf_counter()
    ho_j, ha_j = fit_j.grad_jk_uks(Co_a, Co_b, a_sr, dm_tot=dm0_a + dm0_b, j_scale=1.0,
                                   pa_corr=d_corr_a, pb_corr=d_corr_b)
    np.add.at(de, ao_atom, ho_j)
    np.add.at(de, _atom_of(tx.auxmol_j), ha_j)
    if w_klr != 0.0:
        ho_lr, ha_lr = fit_lr.grad_jk_uks(Co_a, Co_b, w_klr, dm_tot=None, j_scale=0.0,
                                          pa_corr=d_corr_a, pb_corr=d_corr_b)
        np.add.at(de, ao_atom, ho_lr)
        np.add.at(de, _atom_of(tx.auxmol_lr), ha_lr)
    t4 = time.perf_counter()
    g = tx.grids
    tx._use_grid(g)
    h_xc = 1.0e-6 / max(float(np.linalg.norm(d_corr_a)), float(np.linalg.norm(d_corr_b)), 1.0e-12)
    _, gxc = fit_j.xc_grad_relaxed_uks(Co_a, Co_b, d_corr_a, d_corr_b, xc_kind, x_scale, c_scale,
                                       mol.atom_coords(), ao_atom, g.atm_idx, g.quadrature_weights,
                                       becke_radii_table(g), omega=omega, h=h_xc)
    de += gxc + de_corr_df
    t5 = time.perf_counter()

    if timings is not None:
        timings.update(
            corr_density_and_df=t1 - t0, zvec_real=t2 - t1, zvec_iterations=it_z0,
            grad_1e=t3 - t2, grad_jk_sep=t4 - t3, grad_xc_relaxed=t5 - t4, grad_total=t5 - t_all,
        )
    if return_parts:
        return de, dict(d_corr_a=d_corr_a, d_corr_b=d_corr_b, w_corr_ao=w_corr_ao, de_corr_df=de_corr_df)
    return de


def nuc_grad_correlated(
    tx,
    *,
    tol: float = 1e-9,
    max_cycle: int = 80,
    include_drpa: bool = True,
    include_sr_mp2: bool = True,
    timings: dict | None = None,
    return_parts: bool = False,
    verbose: bool = False,
    chunk_virt: int = 128,
):
    """Tier-2 exact analytic nuclear gradient (natm, 3) Ha/Bohr of full correlated TenXC (RKS or UKS)."""
    _validate_uncompressed(tx)
    if getattr(tx, "used_thc", False):
        raise NotImplementedError(
            "Analytic correlated nuclear gradient is not yet implemented for AO-LS-THC correlation "
            "(used_thc=True); re-run with LOUPDFT_TENXC_THC=0 to avoid differentiating a mismatched RI-DF PES"
        )
    if tx.mol.nelectron == 1:
        raise NotImplementedError("Correlated analytic nuclear gradient on 1-electron systems: use nuc_grad_scf() or UKS")
    if abs(float(tx.a_lr_scf) - 1.0) > 1e-12:
        raise NotImplementedError("Analytic correlated TenXC nuclear gradient requires a_lr_scf == 1.0")
    if abs(float(tx.a_sr) - float(tx.a_sr_scf)) > 1e-12:
        raise NotImplementedError("Analytic correlated TenXC nuclear gradient requires a_sr == a_sr_scf (E_rSE == 0)")
    if getattr(tx, "corr_orbitals", "scf") != "scf":
        raise NotImplementedError("Analytic correlated TenXC nuclear gradient requires corr_orbitals == 'scf'")
    if getattr(tx, "sr_mp2_mode", "sr_cross") != "sr_cross":
        raise NotImplementedError("Analytic correlated TenXC nuclear gradient requires sr_mp2_mode == 'sr_cross'")
    if not getattr(tx, "mp2_exact", True):
        raise NotImplementedError("Analytic correlated TenXC nuclear gradient requires mp2_exact == True")
    xring = str(getattr(tx, "xring", "none"))
    if xring not in ("none", "sosex", "axk"):
        raise NotImplementedError(f"Analytic correlated TenXC nuclear gradient does not support xring == {xring!r}")
    if float(getattr(tx, "vv10_scale", 0.0)) != 0.0:
        raise NotImplementedError("Analytic correlated TenXC nuclear gradient does not include VV10 derivatives")
    if getattr(tx, "restricted_open", False):
        raise NotImplementedError("Analytic correlated TenXC nuclear gradient supports RKS and UKS (not ROKS)")
    if getattr(tx, "solvent", None) is not None or getattr(tx, "embedding", None) is not None:
        raise NotImplementedError(
            "Correlated nuclear gradient with solvent/embedding is not yet wired; use nuc_grad_scf() for Tier-1"
        )

    had_fits = getattr(tx, "fit_j", None) is not None and getattr(tx, "fit_lr", None) is not None
    tx._ensure_scf_fits()
    try:
        if tx.unrestricted:
            return _nuc_grad_corr_uks(
                tx, tol=tol, max_cycle=max_cycle, include_drpa=include_drpa, include_sr_mp2=include_sr_mp2,
                timings=timings, return_parts=return_parts, verbose=verbose, chunk_virt=chunk_virt,
            )
        return _nuc_grad_corr_rks(
            tx, tol=tol, max_cycle=max_cycle, include_drpa=include_drpa, include_sr_mp2=include_sr_mp2,
            timings=timings, return_parts=return_parts, verbose=verbose, chunk_virt=chunk_virt,
        )
    finally:
        if not had_fits:
            tx._release_scf_fits()
