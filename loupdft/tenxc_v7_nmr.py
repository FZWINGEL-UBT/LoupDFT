"""Native GPU GIAO NMR shielding for closed-shell molecular TenXC.

TenXC v10 differentiates the signed exchange window and both ring correlation
terms with one Coulomb-metric fit. The original v7 formulation follows.

Computes the exact second derivative of the closed-shell TenXC v7 energy
    E_tot(B, m) = E_GKS^{v7}(B, m)
                + E_c^{LR-Dyson}(omega_lo; F_xc; B, m)
                + c_mr_os * [E_c^{OS-MP2}(omega_hi; sigma^2; B, m) - E_c^{OS-MP2}(omega_lo; sigma^2; B, m)]
with respect to the external magnetic field B and nuclear magnetic moments m using ONLY the
existing SCF Coulomb-metric density fit (fit_j, omega == 0) and range-separated exchange fit (fit_x)
— zero fit_lo or fit_hi construction!

Theory and references:
  - Non-canonical symmetric-gauge GIAO correlated magnetic response:
    J. Gauss, J. Chem. Phys. 99, 3629 (1993);
    S. Loibl & M. Schutz, J. Chem. Phys. 137, 084107 (2012);
    G. L. Stoychev, A. A. Auer & F. Neese, J. Chem. Theory Comput. 14, 4756 (2018).
  - Analytic RI-dRPA & Dyson LR-RPA + F_xc response:
    A. M. Burow, J. E. Bates, F. Furche & H. Eshuis, J. Chem. Theory Comput. 10, 180 (2014);
    M. Petersilka, U. J. Gossmann & E. K. U. Gross, Phys. Rev. Lett. 76, 1212 (1996);
    T. Olsen & K. S. Thygesen, Phys. Rev. B 86, 081103(R) (2012).
  - Contour-shifted sigma^2-Laplace-Casida OS-MP2 response:
    J. Shee, M. Loipersberger, A. Rettig, J. Lee & M. Head-Gordon, J. Phys. Chem. Lett. 12, 12084 (2021);
    Yu. L. Daleckii & S. G. Krein, Usp. Mat. Nauk 11, 13 (1956).
  - Dobson current-dependent meta-GGA (c-mGGA) paramagnetic current response:
    J. F. Dobson, J. Chem. Phys. 98, 8870 (1993);
    J. E. Bates & F. Furche, J. Chem. Phys. 137, 164105 (2012).
  - AO-LS-THC O(N^3) / O(N^2)-VRAM factorization and smooth pullback:
    R. M. Parrish, E. G. Hohenstein, T. J. Martinez & C. D. Sherrill, J. Chem. Phys. 137, 224106 (2012);
    C. Song & T. J. Martinez, J. Chem. Phys. 147, 161723 (2017).
"""

from __future__ import annotations

from contextlib import ExitStack
import ctypes
import os
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tenxc_v9_magnetic import MagneticProbes

import numpy as np

from ._lib import lib as _raw_lib
from .gto import DensityFit, ThcFit, _opt_ptr, _ptr
from .molecular_nmr import ALPHA, _atom_terms, _cphf_refined, _field_integrals, _pcg
from .tenxc import imaginary_freq_quadrature, num_core_orbitals
from .tenxc_nmr import _build_b0_b1, _giao_k_sym, _k_anti, _k_sym, _polarizer_fd, _use_gpu_corr
from .tenxc_v7 import _bind_v7_api, _check_v7, _screened_api, _scoped_env


def _bind_v7_nmr_api(c_lib):
    """Idempotently register the ctypes signature for ldft_gto_v7_nmr_response."""
    _bind_v7_api(c_lib)
    if getattr(c_lib, "_ldft_v7_nmr_api_bound", False):
        return c_lib
    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    dp = ctypes.POINTER(ctypes.c_double)
    fn = c_lib.ldft_gto_v7_nmr_response
    fn.argtypes = [
        vp, dp, ci, ci, dp, ci,
        dp, dp, dp, dp, dp, dp,
        dp, ci, dp, dp, ci,
        cd, cd, cd, cd, ci, cd, ci,
        ci, ci, ci, ci,
        dp, dp, dp, dp, dp, dp, dp, dp, dp,
    ]
    fn.restype = ci
    ip = ctypes.POINTER(ci)
    for name, args in (
        ("ldft_gto_fxc_inner_v8", [vp] + [cd] * 6 + [dp, ci, ip]),
        ("ldft_gto_fxc_inner_apply_v8", [vp, dp, ci, dp]),
        ("ldft_gto_fxc_project_v8", [vp] + [cd] * 6 + [dp, dp, ci, ci, cd, dp, ip]),
    ):
        fn = getattr(c_lib, name)
        fn.argtypes, fn.restype = args, ci
    c_lib._ldft_v7_nmr_api_bound = True
    return c_lib


def _bind_v10_nmr_api(c_lib):
    """Bind the restricted common-window ABI only on the opt-in path."""
    if not getattr(c_lib, "_ldft_v10_nmr_api_bound", False):
        vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        dp, fp = ctypes.POINTER(cd), ctypes.POINTER(ctypes.c_float)
        for name, args in (
            ("ldft_gto_window_fields", [vp, ci, ctypes.POINTER(ci)]),
            ("ldft_gto_fxc_project_v10", [vp] + [cd] * 6 + [dp, dp, ci, ci, cd, dp, ctypes.POINTER(ci), dp, ci, cd]),
            ("ldft_gto_window_response", [vp, ci, ci, dp, dp, ctypes.POINTER(ci)]),
            ("ldft_gto_window_product", [vp, ci, ci, ci, fp, fp]),
            ("ldft_gto_v10_nmr_projected",
             [vp, dp, ci, ci, dp, ci] + [dp] * 8 + [ci] + [cd] * 4 + [ci] * 2 + [dp] * 11),
        ):
            fn = getattr(c_lib, name)
            fn.argtypes, fn.restype = args, ci
        c_lib._ldft_v10_nmr_api_bound = True
    return c_lib


def _v7_vxc_giao(fit: DensityFit, x_col: np.ndarray, *, x_scale: float, c_scale: float, omega_x: float,
                 omega_lo: float, omega_hi: float, c_mr_os: float) -> np.ndarray:
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    xc = np.asfortranarray(x_col, dtype=np.float64)
    v = np.zeros((3, n, n), dtype=np.float64)
    rc = c_lib.ldft_gto_vxc_giao_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _opt_ptr(xc),
        _opt_ptr(xc),
        int(xc.shape[1]),
        _ptr(v),
    )
    _check_v7(rc, c_lib, "ldft_gto_vxc_giao_v7")
    return np.ascontiguousarray(v.transpose(0, 2, 1))


def _v7_vxc_giao_current_rhs(fit: DensityFit, x_col: np.ndarray, l_oo, *, x_scale: float, c_scale: float,
                             omega_x: float, omega_lo: float, omega_hi: float, c_mr_os: float) -> np.ndarray:
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    xf = np.asfortranarray(x_col, dtype=np.float64)
    lf = None
    if l_oo is not None:
        l_list = [np.asarray(a, dtype=np.float64) for a in l_oo]
        if len(l_list) != 3 or any(a.shape != xf.shape for a in l_list):
            raise ValueError("l_oo must be a sequence of 3 arrays matching x_col.shape")
        lf = np.asfortranarray(np.hstack(l_list), dtype=np.float64)
    v = np.zeros((3, n, n), dtype=np.float64)
    rc = c_lib.ldft_gto_vxc_giao_current_rhs_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _opt_ptr(xf),
        int(xf.shape[1]),
        _opt_ptr(lf),
        _ptr(v),
    )
    _check_v7(rc, c_lib, "ldft_gto_vxc_giao_current_rhs_v7")
    return np.ascontiguousarray(v.transpose(0, 2, 1))


def _v7_fxc_apply_sym(fit: DensityFit, dm_delta: np.ndarray, h: float, *, x_scale: float, c_scale: float,
                      omega_x: float, omega_lo: float, omega_hi: float, c_mr_os: float) -> np.ndarray:
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    dm = np.asarray(dm_delta, dtype=np.float64)
    dmf = np.asfortranarray(0.5 * (dm + dm.T), dtype=np.float64)
    v = np.zeros((n, n), dtype=np.float64, order="F")
    rc = c_lib.ldft_gto_fxc_apply_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _ptr(dmf),
        None,
        0,
        float(h),
        0,
        _ptr(v),
    )
    _check_v7(rc, c_lib, "ldft_gto_fxc_apply_v7")
    return np.ascontiguousarray(0.5 * (v + v.T))


def _v7_fxc_apply_ov_right(fit: DensityFit, dx: np.ndarray, dy: np.ndarray, h: float, *, x_scale: float,
                           c_scale: float, omega_x: float, omega_lo: float, omega_hi: float,
                           c_mr_os: float) -> np.ndarray:
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    dxf = np.asfortranarray(dx, dtype=np.float64)
    dyf = np.asfortranarray(dy, dtype=np.float64)
    ncol = dxf.shape[1]
    if dyf.shape != (n, ncol):
        raise ValueError(f"incompatible fxc_apply_v7 shapes: dx={dxf.shape}, dy={dyf.shape}")
    v = np.zeros((n, ncol), dtype=np.float64, order="F")
    rc = c_lib.ldft_gto_fxc_apply_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _opt_ptr(dxf),
        _opt_ptr(dyf),
        int(ncol),
        float(h),
        1,
        _opt_ptr(v),
    )
    _check_v7(rc, c_lib, "ldft_gto_fxc_apply_v7(proj_right)")
    return np.ascontiguousarray(v)


def _v7_fxc_giao(fit: DensityFit, dm_delta: np.ndarray, h: float, *, x_scale: float, c_scale: float, omega_x: float,
                 omega_lo: float, omega_hi: float, c_mr_os: float) -> np.ndarray:
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    dm = np.asarray(dm_delta, dtype=np.float64)
    dmf = np.asfortranarray(0.5 * (dm + dm.T), dtype=np.float64)
    v = np.zeros((3, n, n), dtype=np.float64)
    rc = c_lib.ldft_gto_fxc_giao_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _ptr(dmf),
        float(h),
        _ptr(v),
    )
    _check_v7(rc, c_lib, "ldft_gto_fxc_giao_v7")
    return np.ascontiguousarray(v.transpose(0, 2, 1))


def _v7_nmr_response_rks(
    fit_j: DensityFit,
    co_full: np.ndarray,
    ncore: int,
    cv: np.ndarray,
    eo_act: np.ndarray,
    ev: np.ndarray,
    b0_ia: np.ndarray | None,
    b1_ia: np.ndarray | None,
    f1_oo_act: np.ndarray | None,
    f1_vv: np.ndarray | None,
    points: np.ndarray | None,
    omegas: np.ndarray | None,
    weights: np.ndarray | None,
    *,
    omega_lo: float = 0.45,
    omega_hi: float = 2.60,
    c_mr_os: float = 0.65,
    sigma2: float = 4.0,
    fxc_mode: int = 0,
    pgg_rho_cut: float = 1e-6,
    ralda_mode: int = 2,
    include_dyson: bool = True,
    include_mros: bool = True,
    need_mag: bool = True,
    ozaki_slices: int = 0,
    return_mv: bool = False,
    return_mk: bool = False,
    mr_mode_int: int = 0,
    return_freq_derivs: bool = False,
    mr_eta: float = 0.0,
    projected_c1: np.ndarray | None = None,
):
    """Native RI response. With projected_c1 return (L_ai,L_ic) instead of each Gamma."""
    c_lib = _bind_v7_nmr_api(_raw_lib())
    fn_v8 = (_screened_api(c_lib, "ldft_gto_v8_nmr_response", mr_eta)
             if return_freq_derivs or mr_eta != 0.0 else None)
    fn_ex = getattr(c_lib, "ldft_gto_v7_nmr_response_ex", None)
    use_ex = (fn_ex is not None) and (return_mk or ralda_mode == 2)
    co_f = np.asfortranarray(co_full, dtype=np.float64)
    cv_f = np.asfortranarray(cv, dtype=np.float64)
    nocc_full = int(co_f.shape[1])
    ncore = int(ncore)
    noc = nocc_full - ncore
    nv = int(cv_f.shape[1])
    naux = int(fit_j.naux)

    eo = np.ascontiguousarray(eo_act, dtype=np.float64)
    ev_c = np.ascontiguousarray(ev, dtype=np.float64)
    b0_c = None if b0_ia is None else np.ascontiguousarray(b0_ia, dtype=np.float64)
    b1_c = None if (b1_ia is None or not need_mag) else np.ascontiguousarray(b1_ia, dtype=np.float64)
    f1o_c = None if (f1_oo_act is None or not need_mag) else np.ascontiguousarray(f1_oo_act, dtype=np.float64)
    f1v_c = None if (f1_vv is None or not need_mag) else np.ascontiguousarray(f1_vv, dtype=np.float64)
    pts_c = None if points is None else np.ascontiguousarray(points, dtype=np.float64)
    npoints = 0 if pts_c is None else int(pts_c.shape[0])
    om_c = None if omegas is None else np.ascontiguousarray(omegas, dtype=np.float64)
    wt_c = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    nomega = 0 if om_c is None else int(om_c.size)

    p0_oo = np.zeros((noc, noc), dtype=np.float64)
    p0_vv = np.zeros((nv, nv), dtype=np.float64)
    p1_oo = np.zeros((3, noc, noc), dtype=np.float64) if need_mag else None
    p1_vv = np.zeros((3, nv, nv), dtype=np.float64) if need_mag else None
    if projected_c1 is not None:
        fn = _bind_v10_nmr_api(c_lib).ldft_gto_v10_nmr_projected
        c1_cm = np.ascontiguousarray(projected_c1.transpose(0, 2, 1), dtype=np.float64)
        l0_ai = np.empty((nv, nocc_full))
        l1_ai = np.empty((3, nv, nocc_full))
        l0_ic = np.empty((noc, ncore))
        l1_ic = np.empty((3, noc, ncore))
        out_e, e_omega, de_dw = np.empty(4), np.empty(nomega), np.empty(nomega)
        rc = fn(fit_j._h, _ptr(co_f), nocc_full, ncore, _ptr(cv_f), nv,
                _ptr(eo), _ptr(ev_c), _ptr(c1_cm), _ptr(fit_j.centres()), _ptr(f1o_c), _ptr(f1v_c),
                _ptr(om_c), _ptr(wt_c), nomega, omega_lo, omega_hi, c_mr_os, sigma2, ralda_mode, ozaki_slices,
                _ptr(p0_oo), _ptr(p0_vv), _ptr(p1_oo), _ptr(p1_vv), _ptr(l0_ai), _ptr(l1_ai), _ptr(l0_ic),
                _ptr(l1_ic), _ptr(out_e), _ptr(e_omega), _ptr(de_dw))
        _check_v7(rc, c_lib, "ldft_gto_v10_nmr_projected")
        base_proj = (p0_oo, p0_vv, (l0_ai, l0_ic), p1_oo, p1_vv, (l1_ai, l1_ic), out_e)
        return base_proj + (e_omega, de_dw) if return_freq_derivs else base_proj
    gam0 = np.zeros((naux, noc, nv), dtype=np.float64)
    gam1 = np.zeros((3, naux, noc, nv), dtype=np.float64) if need_mag else None
    m_v_lo = np.zeros((naux, naux), dtype=np.float64) if return_mv else None
    m_v_hi = np.zeros((naux, naux), dtype=np.float64) if return_mv else None
    m_k_aux = np.zeros((naux, naux), dtype=np.float64) if return_mk else None
    out_e = np.zeros(4, dtype=np.float64)
    e_omega = np.zeros(nomega, dtype=np.float64) if (return_freq_derivs and fn_v8 is not None and nomega > 0) else None
    de_dw = np.zeros(nomega, dtype=np.float64) if (return_freq_derivs and fn_v8 is not None and nomega > 0) else None

    if fn_v8 is not None:
        rc = fn_v8(
            fit_j._h,
            _opt_ptr(co_f),
            nocc_full,
            ncore,
            _opt_ptr(cv_f),
            nv,
            _opt_ptr(eo),
            _opt_ptr(ev_c),
            _opt_ptr(b0_c),
            _opt_ptr(b1_c),
            _opt_ptr(f1o_c),
            _opt_ptr(f1v_c),
            _opt_ptr(pts_c),
            npoints,
            _opt_ptr(om_c),
            _opt_ptr(wt_c),
            nomega,
            float(omega_lo),
            float(omega_hi),
            float(c_mr_os),
            float(sigma2),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(ralda_mode),
            1 if include_dyson else 0,
            1 if include_mros else 0,
            1 if need_mag else 0,
            int(ozaki_slices),
            int(mr_mode_int),
            _opt_ptr(p0_oo),
            _opt_ptr(p0_vv),
            _opt_ptr(gam0),
            _opt_ptr(p1_oo),
            _opt_ptr(p1_vv),
            _opt_ptr(gam1),
            _opt_ptr(m_v_lo),
            _opt_ptr(m_v_hi),
            _opt_ptr(m_k_aux),
            _ptr(out_e),
            _opt_ptr(e_omega),
            _opt_ptr(de_dw),
        )
        _check_v7(rc, c_lib, "ldft_gto_v8_nmr_response")
    elif int(mr_mode_int) != 0:
        fn_v72 = getattr(c_lib, "ldft_gto_v72_nmr_response", None)
        if fn_v72 is None:
            raise NotImplementedError("ldft_gto_v72_nmr_response is not compiled in this libloupdft.so")
        rc = fn_v72(
            fit_j._h,
            _opt_ptr(co_f),
            nocc_full,
            ncore,
            _opt_ptr(cv_f),
            nv,
            _opt_ptr(eo),
            _opt_ptr(ev_c),
            _opt_ptr(b0_c),
            _opt_ptr(b1_c),
            _opt_ptr(f1o_c),
            _opt_ptr(f1v_c),
            _opt_ptr(pts_c),
            npoints,
            _opt_ptr(om_c),
            _opt_ptr(wt_c),
            nomega,
            float(omega_lo),
            float(omega_hi),
            float(c_mr_os),
            float(sigma2),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(ralda_mode),
            1 if include_dyson else 0,
            1 if include_mros else 0,
            1 if need_mag else 0,
            int(ozaki_slices),
            int(mr_mode_int),
            _opt_ptr(p0_oo),
            _opt_ptr(p0_vv),
            _opt_ptr(gam0),
            _opt_ptr(p1_oo),
            _opt_ptr(p1_vv),
            _opt_ptr(gam1),
            _opt_ptr(m_v_lo),
            _opt_ptr(m_v_hi),
            _opt_ptr(m_k_aux),
            _ptr(out_e),
        )
        _check_v7(rc, c_lib, "ldft_gto_v72_nmr_response")
    else:
        args = [
            fit_j._h,
            _opt_ptr(co_f),
            nocc_full,
            ncore,
            _opt_ptr(cv_f),
            nv,
            _opt_ptr(eo),
            _opt_ptr(ev_c),
            _opt_ptr(b0_c),
            _opt_ptr(b1_c),
            _opt_ptr(f1o_c),
            _opt_ptr(f1v_c),
            _opt_ptr(pts_c),
            npoints,
            _opt_ptr(om_c),
            _opt_ptr(wt_c),
            nomega,
            float(omega_lo),
            float(omega_hi),
            float(c_mr_os),
            float(sigma2),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(ralda_mode),
            1 if include_dyson else 0,
            1 if include_mros else 0,
            1 if need_mag else 0,
            int(ozaki_slices),
            _opt_ptr(p0_oo),
            _opt_ptr(p0_vv),
            _opt_ptr(gam0),
            _opt_ptr(p1_oo),
            _opt_ptr(p1_vv),
            _opt_ptr(gam1),
            _opt_ptr(m_v_lo),
            _opt_ptr(m_v_hi),
        ]
        if use_ex:
            args.append(_opt_ptr(m_k_aux))
            args.append(_ptr(out_e))
            rc = fn_ex(*args)
            _check_v7(rc, c_lib, "ldft_gto_v7_nmr_response_ex")
        else:
            args.append(_ptr(out_e))
            rc = c_lib.ldft_gto_v7_nmr_response(*args)
            _check_v7(rc, c_lib, "ldft_gto_v7_nmr_response")
    if return_mv and return_mk:
        base_ret = (p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, m_v_lo, m_v_hi, m_k_aux, out_e)
    elif return_mv:
        base_ret = (p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, m_v_lo, m_v_hi, out_e)
    elif return_mk:
        base_ret = (p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, m_k_aux, out_e)
    else:
        base_ret = (p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, out_e)
    return base_ret + (e_omega, de_dw) if return_freq_derivs else base_ret


def _thc_v7_response_nmr_rks(
    fit_j: DensityFit,
    thc_j: ThcFit,
    co_full: np.ndarray,
    ncore: int,
    cv: np.ndarray,
    eo_act: np.ndarray,
    ev: np.ndarray,
    c1_full: np.ndarray,
    f1_oo_act: np.ndarray,
    f1_vv: np.ndarray,
    points: np.ndarray | None,
    omegas: np.ndarray | None,
    weights: np.ndarray | None,
    *,
    omega_lo: float = 0.45,
    omega_hi: float = 2.60,
    c_mr_os: float = 0.65,
    sigma2: float = 4.0,
    fxc_mode: int = 0,
    pgg_rho_cut: float = 1e-6,
    ralda_mode: int = 2,
    include_dyson: bool = True,
    include_mros: bool = True,
    ozaki_slices: int = 0,
    mr_mode_int: int = 0,
    return_mk: bool = False,
    return_freq_derivs: bool = False,
    mr_eta: float = 0.0,
):
    """Strict O(N^3)-time, O(N^2)-VRAM Theorem-3 AO-LS-THC TenXC v7 GIAO NMR pullback."""
    c_lib = _bind_v7_api(_raw_lib())
    fn_v8 = (_screened_api(c_lib, "ldft_gto_v8_thc_response_rks", mr_eta)
             if return_freq_derivs or mr_eta != 0.0 else None)
    fn = fn_v8 if fn_v8 is not None else getattr(c_lib, "ldft_gto_thc_v7_response_rks", None)
    if fn is None:
        raise NotImplementedError(
            "ldft_gto_thc_v7_response_rks is not compiled in this libloupdft.so; rebuild with THC v7 response support"
        )
    co_f = np.asfortranarray(co_full, dtype=np.float64)
    cv_f = np.asfortranarray(cv, dtype=np.float64)
    nocc_full = int(co_f.shape[1])
    ncore = int(ncore)
    noc = nocc_full - ncore
    nv = int(cv_f.shape[1])
    naux = int(fit_j.naux)

    eo = np.ascontiguousarray(eo_act, dtype=np.float64)
    ev_c = np.ascontiguousarray(ev, dtype=np.float64)
    # Pack 3 consecutive col-major (nao, nao) blocks as C-order (3, nao, nao) transposed per slice
    c1_cm = np.ascontiguousarray(np.asarray(c1_full, dtype=np.float64).transpose(0, 2, 1))
    f1o_c = np.ascontiguousarray(f1_oo_act, dtype=np.float64)
    f1v_c = np.ascontiguousarray(f1_vv, dtype=np.float64)
    pts_c = None if points is None else np.ascontiguousarray(points, dtype=np.float64)
    npoints = 0 if pts_c is None else int(pts_c.shape[0])
    om_c = None if omegas is None else np.ascontiguousarray(omegas, dtype=np.float64)
    wt_c = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    nomega = 0 if om_c is None else int(om_c.size)

    p0_oo = np.zeros((noc, noc), dtype=np.float64)
    p0_vv = np.zeros((nv, nv), dtype=np.float64)
    l0_ai = np.zeros((nv, nocc_full), dtype=np.float64)
    l0_ic = np.zeros((noc, ncore), dtype=np.float64) if ncore > 0 else None
    p1_oo = np.zeros((3, noc, noc), dtype=np.float64)
    p1_vv = np.zeros((3, nv, nv), dtype=np.float64)
    l1_ai = np.zeros((3, nv, nocc_full), dtype=np.float64)
    l1_ic = np.zeros((3, noc, ncore), dtype=np.float64) if ncore > 0 else None
    m_k_aux = np.zeros((naux, naux), dtype=np.float64) if return_mk else None
    out_e = np.zeros(4, dtype=np.float64)
    e_omega = np.zeros(nomega, dtype=np.float64) if (return_freq_derivs and fn_v8 is not None and nomega > 0) else None
    de_dw = np.zeros(nomega, dtype=np.float64) if (return_freq_derivs and fn_v8 is not None and nomega > 0) else None

    call_args = [
        fit_j._h,
        thc_j._require_handle(),
        _opt_ptr(co_f),
        nocc_full,
        ncore,
        _opt_ptr(cv_f),
        nv,
        _opt_ptr(eo),
        _opt_ptr(ev_c),
        _opt_ptr(c1_cm),
        _opt_ptr(f1o_c),
        _opt_ptr(f1v_c),
        _opt_ptr(pts_c),
        npoints,
        _opt_ptr(om_c),
        _opt_ptr(wt_c),
        nomega,
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        float(sigma2),
        int(fxc_mode),
        float(pgg_rho_cut),
        int(ralda_mode),
        1 if include_dyson else 0,
        1 if include_mros else 0,
        1,  # need_mag = 1
        int(ozaki_slices),
        int(mr_mode_int),
        None,
        None,
        0,
        None,
        None,
        _opt_ptr(p0_oo),
        _opt_ptr(p0_vv),
        _opt_ptr(l0_ai),
        _opt_ptr(l0_ic),
        None,
        None,
        None,
        _opt_ptr(p1_oo),
        _opt_ptr(p1_vv),
        _opt_ptr(l1_ai),
        _opt_ptr(l1_ic),
        None,
        None,
        _opt_ptr(m_k_aux),
        None,
        None,
        None,
        None,
        _ptr(out_e),
    ]
    if fn_v8 is not None:
        call_args.append(_opt_ptr(e_omega))
        call_args.append(_opt_ptr(de_dw))
    rc = fn(*call_args)
    _check_v7(rc, c_lib, "ldft_gto_v8_thc_response_rks" if fn_v8 is not None else "ldft_gto_thc_v7_response_rks")
    if l0_ic is None:
        l0_ic = np.zeros((noc, 0), dtype=np.float64)
        l1_ic = np.zeros((3, noc, 0), dtype=np.float64)
    base_ret = (p0_oo, p0_vv, p1_oo, p1_vv, l0_ai, l1_ai, l0_ic, l1_ic, m_k_aux, out_e)
    return base_ret + (e_omega, de_dw) if return_freq_derivs else base_ret


def _v7_pgg_nmr_rks(
    fit_j: DensityFit,
    co_full: np.ndarray,
    c1_o: np.ndarray,
    ao_centers: np.ndarray,
    points: np.ndarray,
    *,
    omega_lo: float,
    fxc_mode: int,
    pgg_rho_cut: float,
    current_mgga: bool,
    g_k_aux: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact gauge-invariant GPU GIAO 0th- and 1st-order magnetic orbital derivatives of Tr[G_K F_x^PGG]."""
    c_lib = _bind_v7_api(_raw_lib())
    fn = getattr(c_lib, "ldft_gto_v7_pgg_nmr_rks", None)
    if fn is None:
        raise NotImplementedError(
            "ldft_gto_v7_pgg_nmr_rks is not compiled in this libloupdft.so; rebuild with PGG NMR support"
        )
    co_f = np.asfortranarray(co_full, dtype=np.float64)
    nao, nocc_full = int(co_f.shape[0]), int(co_f.shape[1])
    # Pack 3 consecutive col-major (nao, nocc_full) slices as C-order (3, nocc_full, nao)
    c1_cm = np.ascontiguousarray(np.asarray(c1_o, dtype=np.float64).transpose(0, 2, 1))
    ao_r = np.ascontiguousarray(ao_centers, dtype=np.float64)
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    gk = np.ascontiguousarray(0.5 * (g_k_aux + g_k_aux.T), dtype=np.float64)

    v0 = np.zeros((nao, nocc_full), dtype=np.float64, order="F")
    v1_cm = np.zeros((3, nocc_full, nao), dtype=np.float64)
    rc = fn(
        fit_j._h,
        _opt_ptr(co_f),
        nocc_full,
        _opt_ptr(c1_cm),
        _opt_ptr(ao_r),
        _opt_ptr(pts_c),
        int(pts_c.shape[0]),
        float(omega_lo),
        int(fxc_mode),
        float(pgg_rho_cut),
        1 if current_mgga else 0,
        _opt_ptr(gk),
        _opt_ptr(v0),
        _opt_ptr(v1_cm),
    )
    _check_v7(rc, c_lib, "ldft_gto_v7_pgg_nmr_rks")
    return np.ascontiguousarray(v0), np.ascontiguousarray(v1_cm.transpose(0, 2, 1))


def _one_electron_giao_fields(mol, fit_j: DensityFit):
    """Compute first-order GIAO H^(1) and S^(1) on GPU via fit_j._core_giao() when supported."""
    can_gpu = (
        hasattr(fit_j, "_core_giao")
        and getattr(fit_j, "fit_method", "") == "dense"
        and not mol.has_ecp()
        and not getattr(mol, "nucmod", None)
    )
    if can_gpu:
        try:
            mats = fit_j._core_giao()
            return np.ascontiguousarray(mats[5:8]), np.ascontiguousarray(mats[2:5])
        except Exception:
            pass
    return _field_integrals(mol)


def _dobson_correlated_current_a1(
    fit_j: DensityFit,
    X_rks: np.ndarray,
    l_gks: list[np.ndarray],
    d_corr_0: np.ndarray,
    m1_known: np.ndarray,
    xc_kw: dict,
) -> np.ndarray:
    """Exact Dobson c-mGGA correlated current contribution to A^(1),x_known:

      delta F^(1),x_curr = dF^(1),x_curr/dD_0 [D_corr^(0)] - V_curr[w_c[D_0]; j_p[M_1^known]],

    evaluated purely on GPU by:
      1) Exact -V_curr[w_c[D_0]; j_p[M_1^known]] via fit_j.vxc_current_kernel(0, I, [0.5 * M_1^known]),
      2) 2-point Richardson directional derivative along PSD split D_corr^(0) = X_+ X_+^T - X_- X_-^T
         through ldft_gto_vxc_giao_current_rhs_v7 (captures BOTH Piece I delta(w_c)*j_phys[D_0, D_1^GKS]
         and Piece II w_c[D_0]*j_ext[D_corr^(0)] with exact < 1e-8 ppm gauge-origin invariance),
      3) Restoring cached wt_c_[D_0] before the magnetic Z-vector solve.
    """
    nao = fit_j.nao
    # Piece IIb (paramagnetic part on M_1^known) using cached wt_c_[D_0] from Step 1
    m1_anti = [0.5 * (m1_known[x] - m1_known[x].T) for x in range(3)]
    out = -fit_j.vxc_current_kernel(0, np.eye(nao, dtype=np.float64), [0.5 * a for a in m1_anti])

    d0_sym = 0.5 * (d_corr_0 + d_corr_0.T)
    m0_norm = float(np.linalg.norm(d0_sym))
    if m0_norm <= 1e-18:
        return out

    w, u = np.linalg.eigh(d0_sym)
    scale = max(float(np.abs(w).max()), 1e-300)
    pos = w > 1e-15 * scale
    neg = w < -1e-15 * scale
    x_pos = (u[:, pos] * np.sqrt(w[pos])[None, :]) if np.any(pos) else np.zeros((nao, 0), dtype=np.float64)
    x_neg = (u[:, neg] * np.sqrt(-w[neg])[None, :]) if np.any(neg) else np.zeros((nao, 0), dtype=np.float64)

    v0_cache = None

    def eval_shifted(x_add: np.ndarray, h_step: float) -> np.ndarray:
        nonlocal v0_cache
        if x_add.shape[1] == 0:
            if v0_cache is None:
                v0_cache = _v7_vxc_giao_current_rhs(fit_j, X_rks, l_gks, **xc_kw)
            return v0_cache
        x_aug = np.hstack([X_rks, np.sqrt(h_step) * x_add])
        z_pad = np.zeros_like(x_add)
        l_aug = [np.hstack([l_gks[x], z_pad]) for x in range(3)]
        return _v7_vxc_giao_current_rhs(fit_j, x_aug, l_aug, **xc_kw)

    h = 3.0e-6 / m0_norm
    dv_h = eval_shifted(x_pos, h) - eval_shifted(x_neg, h)
    dv_h2 = eval_shifted(x_pos, 0.5 * h) - eval_shifted(x_neg, 0.5 * h)
    out = out + (4.0 * dv_h2 - dv_h) / h

    # Restore cached wt_c_[D_0] for subsequent apply_a_mag(z1) calls
    _v7_vxc_giao_current_rhs(fit_j, X_rks, None, **xc_kw)
    return out


def giao_shielding(
    tx,
    *,
    correlated: bool = True,
    include_dyson: bool = True,
    include_mros: bool = True,
    current_mgga: bool = False,
    ralda_mode: int = 2,
    include_pgg_deriv: bool | None = None,
    include_quad_deriv: bool | None = None,
    use_thc: bool | str = "auto",
    thc_grid_level: int | None = None,
    thc_tikhonov: float = 1e-10,
    tol: float = 1e-9,
    max_cycle: int = 80,
    return_parts: bool = False,
    probes: MagneticProbes | None = None,
):
    """Analytic GPU GIAO NMR shielding tensors (natm, 3, 3) ppm for converged closed-shell TenXCV7.

    TenXC v10 requires the full correlated response, including the moving
    quadrature endpoints. It uses dense RI at every size, with neither PGG
    nor a current correction. Leave the model and factorization options at
    their defaults; the alternative kernels below apply to earlier presets.

    Parameters
    ----------
    tx : TenXCV7
        Converged closed-shell TenXCV7 instance (after ``tx.kernel()`` or ``tx.run_scf_only()``).
    correlated : bool
        If True (default), include full post-SCF TenXC v7 correlation response (LR-ph-Dyson + MR,OS-MP2)
        plus real and magnetic Z-vector orbital relaxation. If False, return the GKS v7 shielding only.
    include_dyson : bool
        Include LR-ph-Dyson RPA (+ F_xc) post-SCF correlation response at ``tx.omega_lo``.
    include_mros : bool
        Include 28-node sigma^2-Laplace MR,OS-MP2 = c_mr_os * [OS(omega_hi) - OS(omega_lo)] response.
    current_mgga : bool
        Include Dobson c-mGGA paramagnetic current response in CPHF, PGG kernel response, and magnetic Z-vector.
    ralda_mode : int
        2 = unified C^inf shifted-SiLU smooth-X spectral response matching energy's dyson_f_scalar identically
            (default, includes exact magnetic/density PGG kernel & quadrature endpoint derivatives);
        0 = legacy v7.1 K_+ = L_K L_K^T analytic N_lam=0 Daleckii-Krein control;
        1 = legacy unfloored neutral-X Gauss-Legendre lambda in [0, 1] control (zero raw-K floor).
    include_pgg_deriv : bool | None
        Include exact GIAO magnetic/density PGG kernel derivative d^2 K_aux / (dB dm) via GPU pgg_nmr_rks.
        Defaults to True for ralda_mode == 2 and False for legacy ralda_mode in (0, 1).
    include_quad_deriv : bool | None
        Include exact adaptive frequency-quadrature endpoint derivatives (a_min, a_max).
        Defaults to True for ralda_mode == 2 and False for legacy ralda_mode in (0, 1).
    use_thc : bool or str
        ``"auto"`` (default): use exact dense RI for ``nao < 380`` and smooth C^inf AO-LS-THC
        (Theorem 3, Song & Martinez, J. Chem. Phys. 147, 161723 (2017)) at ``thc_grid_level=3``
        (with ``theta_only=True``) for ``nao >= 380`` (overridable via ``LOUPDFT_NMR_THC_AUTO_NAO``).
        ``True`` / ``"on"`` forces AO-LS-THC; ``False`` / ``"off"`` forces exact dense RI.
        On 3d transition-metal nuclei (e.g. ``53Cr`` in ``Cr(CO)6/pcSseg-2``), ``level=3`` THC matches
        dense RI to ``<= 0.01 ppm`` on ``13C``/``17O`` and ``~0.90 ppm`` on ``53Cr`` (~0.02% of the
        ``53Cr`` chemical-shift span); pass ``use_thc=False`` when sub-0.01 ppm heavy-metal parity is needed.
    thc_grid_level : int | None
        AO-LS-THC quadrature grid level (0..3). Defaults to 3 (tight-core NMR grid) when None
        so pcSseg-n NMR basis functions achieve <= 0.02 ppm parity vs dense RI.
    thc_tikhonov : float
        Tikhonov ridge for AO-LS-THC overlap solve (default 1e-10).
    tol : float
        Relative residual tolerance for CPHF and Z-vector PCG solvers (default 1e-9).
        For v10 each nonzero direction must meet both an absolute 1e-9
        threshold and a relative ``min(tol, 1e-9)`` threshold in FP64;
        with ``v10(fast=True)`` CPHF is certified to ``tol`` (default 1e-5),
        while Z-vector solves accept a converged inner FP32 PCG to
        ``max(tol, 1e-4)`` when ``tol >= 1e-5`` (falling back to FP64 on
        nonconvergence or when ``LOUPDFT_CPHF_F32=0``).
    max_cycle : int
        Maximum PCG iterations for CPHF and Z-vector solvers (default 80).
    return_parts : bool
        If True, return ``(shielding, parts_dict)`` with diamagnetic/paramagnetic, GKS/corr breakdowns,
        correlation energies, and per-stage wall timings. TenXC v10 reports
        the dia/para gauge origin (``giao_origin_bohr``) in the input frame
        and maximum absolute and relative solver residuals in ``timings``.
    probes : MagneticProbes or None
        Point and Gaussian observation sites in bohr, replacing nuclei in both the GKS and relaxed
        correlation contractions. No change to SCF, CPHF or Z vectors. Returns (nprobe,3,3) ppm.
    """
    with ExitStack() as leases:
        return _giao_shielding(tx, leases, correlated, include_dyson, include_mros, current_mgga, ralda_mode,
                               include_pgg_deriv, include_quad_deriv, use_thc, thc_grid_level, thc_tikhonov,
                               tol, max_cycle, return_parts, probes)


def _giao_shielding(tx, leases, correlated, include_dyson, include_mros, current_mgga, ralda_mode,
                    include_pgg_deriv, include_quad_deriv, use_thc, thc_grid_level, thc_tikhonov,
                    tol, max_cycle, return_parts, probes):
    t_all = time.perf_counter()
    timings = {}

    if getattr(tx, "result", None) is None:
        raise RuntimeError("Run TenXCV7.kernel() before giao_shielding()")
    if hasattr(tx, "_validate_sigma2_consistency"):
        tx._validate_sigma2_consistency()
    if hasattr(tx, "_validate_mr_beta_consistency"):
        tx._validate_mr_beta_consistency()
    if tx.unrestricted or tx.mol.spin != 0:
        raise NotImplementedError("Analytic GIAO-TenXCV7 NMR currently supports closed-shell RKS only")
    strict_response = getattr(tx, "_v10", False)
    v11 = getattr(tx, "_v11", False)
    fast_mode = bool(getattr(tx, "_fast", False))
    solver_floor = tol if fast_mode else 1.e-9
    fast_verify = not (fast_mode and tol >= 1.e-5 and os.environ.get("LOUPDFT_CPHF_F32") != "0")
    if fast_mode and "LOUPDFT_V7_NMR_F32" not in os.environ:
        leases.enter_context(_scoped_env({"LOUPDFT_V7_NMR_F32": "1"}))
    if strict_response:
        from .tenxc_v10_solver import solve_response
        from .tenxc_v7 import _resolve_use_thc

        fixed_quad = bool(getattr(tx, "_fixed_gl_quad", False))
        tx._validate_v10(reuse=True)
        if ((not correlated and not v11) or not include_dyson or not include_mros or current_mgga or ralda_mode != 2
                or (include_quad_deriv is False and not fixed_quad) or include_pgg_deriv
                or _resolve_use_thc(use_thc) == "on" or not _use_gpu_corr()):
            raise NotImplementedError("TenXC v10 requires complete native RI GIAO response without current or PGG")
        if not tx.result.converged:
            raise RuntimeError("TenXC v10 requires a converged closed-shell SCF")
        from pyscf.gto.mole import PTR_RINV_ZETA
        from .tenxc_v9_magnetic import MagneticProbes

        if probes is None and tx.mol._env[PTR_RINV_ZETA] != tx._integral_mol._env[PTR_RINV_ZETA]:
            # A caller may select Gaussian nuclei after the SCF has finished.
            probes = MagneticProbes.nuclei(tx.mol)
        if probes is not None:
            if not isinstance(probes, MagneticProbes):
                raise TypeError("probes must be MagneticProbes (bohr)")
            probes = MagneticProbes(probes.centres - tx._giao_origin, probes.zeta)
        use_thc = False
    if hasattr(tx, "_ensure_fit_x"):
        tx._ensure_fit_x()
    two_scale = bool(getattr(tx, "_two_scale_active", False)) and not strict_response
    if two_scale and hasattr(tx, "_ensure_fit_xf"):
        tx._ensure_fit_xf(for_response=True)
    if tx.fit_j is None or tx.fit_x is None or (two_scale and getattr(tx, "fit_xf", None) is None):
        raise RuntimeError("TenXCV7 fits are closed or uninitialized; call tx.kernel() first")

    mol = tx._integral_mol if strict_response else tx.mol
    nao = int(mol.nao)
    C = np.asarray(tx.result.mo_coeff, dtype=np.float64)
    e = np.asarray(tx.result.mo_energy, dtype=np.float64)
    nocc = int(mol.nelectron // 2)
    nv = nao - nocc
    ncore = num_core_orbitals(mol) if tx.frozen_core else 0
    ncore = min(ncore, max(0, nocc - 1))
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

    fit_j = tx.fit_j
    fit_x = tx.fit_x
    fit_xf = getattr(tx, "fit_xf", None) if two_scale else None
    delta_srx = float(getattr(tx, "delta_srx", 0.0)) if two_scale else 0.0
    a_sr = tx._k_j_scale
    w_klr = 1.0 - a_sr
    mr_mode = str(getattr(tx, "mr_mode", "diff")).lower()
    if mr_mode not in ("diff", "ring", "ring_diff", "log_rpa", "none"):
        raise ValueError(
            f"Unsupported TenXCV7 mr_mode={mr_mode!r}; expected 'diff', 'ring', 'ring_diff', 'log_rpa', or 'none'"
        )
    if hasattr(tx, "_validate_mr_beta_consistency"):
        tx._validate_mr_beta_consistency()
    alpha_mr_ring = float(getattr(tx, "alpha_mr_ring", 1.0))
    mr_beta = float(getattr(tx, "mr_beta", 1.0))
    if mr_mode == "log_rpa" and not (mr_beta > 0.0):
        raise ValueError(f"TenXCV7 mr_mode='log_rpa' requires mr_beta > 0, got {mr_beta!r}")
    omega_hi_abs = abs(float(tx.omega_hi))
    mr_mode_int = 4 if mr_mode == "log_rpa" else (3 if mr_mode == "ring_diff" else 0)
    if mr_mode == "ring":
        omega_hi_xc = -omega_hi_abs if omega_hi_abs > float(tx.omega_lo) else 0.0
        c_mr_os_xc = alpha_mr_ring
    elif mr_mode in ("ring_diff", "log_rpa"):
        omega_hi_xc = omega_hi_abs if (omega_hi_abs > float(tx.omega_lo) and float(tx.c_mr_os) != 0.0) else 0.0
        c_mr_os_xc = float(tx.c_mr_os) if omega_hi_xc > 0.0 else 0.0
    elif mr_mode == "none":
        omega_hi_xc = 0.0
        c_mr_os_xc = 0.0
    else:
        omega_hi_xc = omega_hi_abs
        c_mr_os_xc = float(tx.c_mr_os)
    xc_kw = dict(
        x_scale=1.0 - tx.a_sr,
        c_scale=1.0,
        omega_x=float(tx.omega_x),
        omega_lo=float(tx.omega_lo),
        omega_hi=omega_hi_xc,
        c_mr_os=c_mr_os_xc,
    )

    # Ensure exact FP64 mode and v7.2 XC extensions on fits before NMR response.
    fit_j.set_k_single(False)
    fit_j.set_xc_mode(0)
    fit_x.set_k_single(False)
    if fit_xf is not None:
        fit_xf.set_k_single(False)
    if hasattr(tx, "_sync_v72_xc"):
        tx._sync_v72_xc(fit_j)
        if strict_response:
            leases.callback(fit_j.set_v72_xc, 0.0, 0.0, 0)

    tol = float(tol)
    cphf_single = os.environ.get("LOUPDFT_CPHF_F32", "1" if tol >= 1e-8 else "0") != "0"

    solvent = getattr(tx, "solvent", None)
    embedding = getattr(tx, "embedding", None)
    if solvent is not None and getattr(solvent, "_engine", None) is None:
        solvent.bind(tx)
    if embedding is not None and getattr(embedding, "_engine", None) is None:
        embedding.bind(tx)
    emb_has_polarizer = (embedding is not None and getattr(embedding, "polarizer", None) is not None)
    emb_has_pe = (
        embedding is not None
        and not emb_has_polarizer
        and getattr(embedding, "polarizabilities", None) is not None
    )
    has_env_resp = (solvent is not None) or emb_has_pe or emb_has_polarizer
    coupled_pcm = solvent if emb_has_polarizer and getattr(solvent, "embedding", None) is embedding else None
    c_ext_far = embedding.far_field_cfit(dm0) if embedding is not None else None
    dm0_norm = max(float(np.linalg.norm(dm0)), 1.0)
    polar_fd_rel = 1.0e-3
    v_solv_0 = h1_solv_0 = None
    v_emb_0 = h1_emb_0 = None

    # ---- Step 1: GKS GIAO integrals, magnetic CPHF, and exact first-order orbitals C^(1),x ----
    t0 = time.perf_counter()
    h1_1e, s1 = _one_electron_giao_fields(mol, fit_j)
    if embedding is not None:
        _, v_e0 = embedding.energy_vmat(dm0, is_final=True)
        v_emb_0 = np.asarray(v_e0, dtype=np.float64)
        h1_emb_0 = np.asarray(embedding.giao_h1(dm0), dtype=np.float64)
        h1_1e = h1_1e + h1_emb_0
    if solvent is not None:
        _, v_s0 = solvent.energy_vmat(dm0, is_final=True)
        v_solv_0 = np.asarray(v_s0, dtype=np.float64)
        h1_solv_0 = np.asarray(solvent.giao_h1(dm0), dtype=np.float64)
        h1_1e = h1_1e + h1_solv_0
    X_rks = np.sqrt(2.0) * Co
    ao_cap_env = {"LOUPDFT_GTO_AOCACHE_GIB": "0.5"} if not os.environ.get("LOUPDFT_GTO_AOCACHE_GIB") else {}
    with _scoped_env(ao_cap_env):
        vxc1 = _v7_vxc_giao(fit_j, X_rks, **xc_kw)
    s1oo = Co.T @ s1 @ Co
    if current_mgga:
        l_oo = [-0.5 * X_rks @ s1oo[x] for x in range(3)]
        with _scoped_env(ao_cap_env):
            vxc1 = vxc1 + _v7_vxc_giao_current_rhs(fit_j, X_rks, l_oo, **xc_kw)

    # In a common window the raw London panels are identical for J and K.
    # Only the K map and K occupied factors carry the sqrt weights.
    shared = getattr(fit_x, "_window_j", None) is fit_j
    if strict_response and not shared:
        raise RuntimeError("TenXC v10 requires the exchange view of the current Coulomb fit")
    cache_right = shared and c_ext_far is None
    if strict_response and correlated and nocc and nv:
        window = _bind_v10_nmr_api(_raw_lib())
        def lease_fields(no):
            flag = ctypes.c_int()
            rc = window.ldft_gto_window_fields(fit_x._h, no, ctypes.byref(flag))
            _check_v7(rc, window, "ldft_gto_window_fields")
            return flag.value

        timings["window_fields_columns"] = lease_fields(nocc)
        timings["window_fields"] = bool(timings["window_fields_columns"])
        if timings["window_fields"]:
            def release_fields():
                bits = lease_fields(0)
                for shift, path in enumerate(("projected", "adjoint", "ward", "occupied",
                                              "tiled", "transport", "moments", "orbital_mo", "orbital_k",
                                              "narrow", "window_roots", "grouped_chart")):
                    timings["window_fields_" + path] = bool(bits & (1 << shift))
            leases.callback(release_fields)
    if shared:
        vj1, vk1 = fit_x.giao_jk(Co, dm=dm0, c_ext_far=c_ext_far, cache_right=cache_right)
        h1 = h1_1e + vxc1 + vj1 - 0.5 * vk1
    else:
        vj1, vk1_j = fit_j.giao_jk(Co, dm=dm0, c_ext_far=c_ext_far, need_j=True, need_k=(a_sr != 0.0))
        h1 = h1_1e + vxc1 + vj1
        if a_sr != 0.0 and vk1_j is not None:
            h1 = h1 - 0.5 * a_sr * vk1_j
        if w_klr != 0.0:
            _, vk1_x = fit_x.giao_jk(Co, dm=None, need_j=False, need_k=True)
            h1 = h1 - 0.5 * w_klr * vk1_x
    if shared:
        timings["window_jk_cached"] = cache_right
    if fit_xf is not None and delta_srx != 0.0:
        _, vk1_xf = fit_xf.giao_jk(Co, dm=None, need_j=False, need_k=True)
        h1 = h1 + 0.5 * delta_srx * vk1_xf

    k_fits = []
    if a_sr != 0.0:
        k_fits.append((fit_j, a_sr))
    if w_klr != 0.0:
        k_fits.append((fit_x, w_klr))
    if fit_xf is not None and delta_srx != 0.0:
        k_fits.append((fit_xf, -delta_srx))

    d1oo = -2.0 * (Co @ s1oo @ Co.T)
    # Fold the FP64 occupied connection into the AO field once: the same
    # matrix enters the CPHF source and the later full vv/oo Fock blocks.
    f1_ao = h1
    cphf_verify_flag = bool(getattr(tx, "_cphf_verify", True))
    for fk, wk in k_fits:
        if not cache_right:
            fk.set_k_right(Co)
        fk.set_k_single(bool(v11 and (not correlated or not cphf_verify_flag) and not fast_verify))
        f1_ao -= (0.5 * wk) * fk.get_k_right([-2.0 * Co @ s1oo[x] for x in range(3)])
        fk.set_k_single(False)
    rhs_cphf = (Cv.T @ s1 @ Co) * eo[None, None, :] - Cv.T @ f1_ao @ Co
    de = ev[:, None] - eo[None, :]

    # In v10 the full AO exchange needed by F^(1) is also the last
    # physical CPHF certificate. Keep it only for that solve and only
    # when there is a single exchange map. Never cache an operator result
    # across calls to apply_a_mag: independent FP64 replay must do real work.
    retain_k = strict_response and len(k_fits) == 1
    last_u = last_k = None

    def apply_a_mag(u):
        nonlocal last_u, last_k
        out = de[None] * u
        factors = [2.0 * (Cv @ u[x]) for x in range(3)]
        for fk, wk in k_fits:
            ku = fk.get_k_right(factors, anti=True)
            if retain_k:
                last_u, last_k = u, ku
            out = out + (-0.5 * wk) * (Cv.T @ ku @ Co)
        if current_mgga:
            vc = fit_j.vxc_current_kernel(0, Co, factors)
            out = out - (Cv.T @ vc @ Co)
        return out

    # K- and K+ - 4J only generate corrections. The solver's original
    # full FP64 AO operator still certifies every candidate, for all 3 solves.
    ready = ctypes.c_int()
    inner_mag = None
    if strict_response and not has_env_resp and nv and nocc and os.environ.get("LOUPDFT_CPHF_F32") != "0":
        kapi = _bind_v10_nmr_api(_raw_lib())
        co_k = np.asfortranarray(Co)
        cv_k = np.asfortranarray(Cv)
        rc = kapi.ldft_gto_window_response(fit_x._h, nocc, nv, _ptr(co_k), _ptr(cv_k), ctypes.byref(ready))
        _check_v7(rc, kapi, "ldft_gto_window_response")
        if ready.value:
            def release_chart():
                rc = kapi.ldft_gto_window_response(fit_x._h, 0, 0, None, None, ctypes.byref(ready))
                _check_v7(rc, kapi, "ldft_gto_window_response")

            # The strict solver can raise before Z1. The K view may outlive
            # this response (e.g. repeated probes on the same SCF result).
            leases.callback(release_chart)

            def window_product(u, real):
                x = np.ascontiguousarray(u.swapaxes(1, 2), dtype=np.float32)
                out = np.empty_like(x)
                fp = ctypes.POINTER(ctypes.c_float)
                rc = kapi.ldft_gto_window_product(fit_x._h, nocc * nv, len(x), int(real),
                                                  x.ctypes.data_as(fp), out.ctypes.data_as(fp))
                _check_v7(rc, kapi, "ldft_gto_window_product")
                return out.swapaxes(1, 2)

            def inner_mag(u):
                return de[None] * u - window_product(u, False)

    if strict_response:
        timings["window_response"] = bool(ready.value)
    if (k_fits or current_mgga) and nv > 0 and nocc > 0:
        if strict_response:
            u_vo, it_cphf = solve_response(
                apply_a_mag, rhs_cphf, de, tol, max_cycle, [fk for fk, _ in k_fits],
                stage="cphf", timings=timings, inner_apply=inner_mag, floor=solver_floor,
                verify=(cphf_verify_flag or fast_verify) if correlated else fast_verify,
            )
        elif k_fits:
            u_vo, it_cphf = _cphf_refined(
                apply_a_mag,
                rhs_cphf,
                de,
                tol,
                max_cycle,
                [fk for fk, _ in k_fits],
                verbose=False,
                all_single=cphf_single,
            )
        else:
            u_vo, it_cphf, _ = _pcg(apply_a_mag, rhs_cphf, de, tol, max_cycle, verbose=False)
    else:
        u_vo = rhs_cphf / de[None] if (nv > 0 and nocc > 0) else np.zeros((3, nv, nocc), dtype=np.float64)
        it_cphf = 0

    d1_ov = 2.0 * (Cv @ u_vo @ Co.T)
    d1_ov = d1_ov - d1_ov.transpose(0, 2, 1)
    d1_gks = d1_ov + d1oo

    # Exact FP64 first-order AO Fock matrix F^(1),x_AO (needed only by the correlated response).
    retain_k = False
    if correlated:
        if strict_response:
            timings["cphf_reused_exchange"] = last_u is u_vo
        for fk, wk in k_fits:
            fk.set_k_single(False)
            k_ov = last_k if last_u is u_vo else fk.get_k_right([2.0 * (Cv @ u_vo[x]) for x in range(3)], anti=True)
            f1_ao -= (0.5 * wk) * k_ov
            del k_ov
        if current_mgga:
            f1_ao = f1_ao - fit_j.vxc_current_kernel(0, Co, [2.0 * (Cv @ u_vo[x]) for x in range(3)])
    last_u = last_k = None

    timings["gks_cphf"] = time.perf_counter() - t0
    timings["cphf_iterations"] = it_cphf

    # Per-atom 1e magnetic integrals (GPU NuclearShielding contraction)
    t0 = time.perf_counter()
    use_gpu_nuclei = hasattr(fit_j, "giao_nuclei")
    if use_gpu_nuclei:
        dia_gks, para_gks = fit_j.giao_nuclei(dm0, d1_gks, probes=probes)
        h01 = None
    else:
        if probes is not None:
            raise NotImplementedError("Custom observation sites require native GIAO contraction")
        dia_gks, h01 = _atom_terms(mol.copy(), dm0, keep_h01=True)
        para_gks = np.einsum("ayuv,xvu->axy", h01, d1_gks, optimize=True)
    timings["int1e_atom"] = time.perf_counter() - t0

    ppm = ALPHA ** 2 * 1e6
    sig_gks = (dia_gks + para_gks) * ppm

    do_dyson = bool(correlated and include_dyson and noc > 0 and nv > 0)
    if mr_mode == "ring":
        do_mros = bool(
            correlated
            and include_mros
            and alpha_mr_ring > 0.0
            and omega_hi_abs > float(tx.omega_lo)
            and noc > 0
            and nv > 0
        )
        sigma2_resp = -abs(alpha_mr_ring)
        c_mr_os_resp = 1.0
    elif mr_mode == "ring_diff":
        do_mros = bool(
            correlated
            and include_mros
            and float(tx.c_mr_os) != 0.0
            and omega_hi_abs > float(tx.omega_lo)
            and noc > 0
            and nv > 0
        )
        sigma2_resp = 0.0
        c_mr_os_resp = float(tx.c_mr_os)
    elif mr_mode == "log_rpa":
        do_mros = bool(
            correlated
            and include_mros
            and float(tx.c_mr_os) != 0.0
            and omega_hi_abs > float(tx.omega_lo)
            and mr_beta > 0.0
            and noc > 0
            and nv > 0
        )
        sigma2_resp = mr_beta
        c_mr_os_resp = float(tx.c_mr_os)
    elif mr_mode == "none":
        do_mros = False
        sigma2_resp = 0.0
        c_mr_os_resp = 0.0
    else:
        do_mros = bool(
            correlated
            and include_mros
            and float(tx.c_mr_os) != 0.0
            and omega_hi_abs > float(tx.omega_lo)
            and float(tx.sigma2) > 0.0
            and noc > 0
            and nv > 0
        )
        sigma2_resp = float(tx.sigma2)
        c_mr_os_resp = float(tx.c_mr_os)

    if not (do_dyson or do_mros):
        fit_j.set_v72_xc(0.0, 0.0, 0)
        timings["total"] = time.perf_counter() - t_all
        if return_parts:
            z = np.zeros_like(sig_gks)
            return sig_gks, dict(
                dia=dia_gks * ppm,
                para=para_gks * ppm,
                gks=sig_gks,
                corr=z,
                dia_gks=dia_gks * ppm,
                para_gks=para_gks * ppm,
                dia_corr=z,
                para_corr=z,
                timings=timings,
            )
        return sig_gks

    # Non-canonical symmetric-gauge first-order orbital rotation U^x and perturbed Fock F_cal^(1),x
    t0 = time.perf_counter()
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

    f1_cal = f1_mo - u_full.transpose(0, 2, 1) * e[None, None, :] + e[None, :, None] * u_full
    f1_cal = 0.5 * (f1_cal - f1_cal.transpose(0, 2, 1))
    c1 = np.einsum("mp,xpq->xmq", C, u_full, optimize=True)
    f1_oo_act = f1_cal[:, ncore:nocc, ncore:nocc]
    f1_vv = f1_cal[:, nocc:, nocc:]
    c1_act = c1[:, :, ncore:nocc]
    c1_v = c1[:, :, nocc:]

    # ---- Step 2: Correlated GPU v7 response (exact dense RI or O(N^3)/O(N^2)-VRAM AO-LS-THC pullback) ----
    raw_dmin = float(ev.min() - eo_act.max())
    raw_dmax = float(ev.max() - eo_act.min())
    dmin = max(1e-4, raw_dmin)
    dmax = max(dmin + 1.0, raw_dmax)
    fixed_quad = bool(getattr(tx, "_fixed_gl_quad", False))
    if fixed_quad:
        gl_x, gl_w = np.polynomial.legendre.leggauss(int(tx.nomega))
        gl_t = 0.25 * np.pi * (gl_x + 1.0)
        gl_c = np.cos(gl_t)
        omegas = np.ascontiguousarray(np.tan(gl_t), dtype=np.float64)
        weights = np.ascontiguousarray((0.25 * np.pi * gl_w) / (gl_c * gl_c), dtype=np.float64)
    else:
        omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)
    nmr_ozaki = int(tx.ozaki_slices) if int(tx.ozaki_slices) >= 2 else 0
    want_pgg = (int(ralda_mode) == 2) if include_pgg_deriv is None else bool(include_pgg_deriv)
    want_quad = False if fixed_quad else ((int(ralda_mode) == 2) if include_quad_deriv is None else bool(include_quad_deriv))
    do_pgg_deriv = want_pgg and do_dyson and int(tx.fxc_mode) in (0, 1) and nocc >= 2
    do_mros_ring = do_mros and (mr_mode in ("ring", "ring_diff", "log_rpa"))

    def _apply_nmr_quad_endpoints(a_min_val, a_max_val):
        # Use 1e-4 Ha degeneracy cluster tolerance so numerically split degenerate HOMOs/LUMOs
        # (e.g. D6h benzene pi pairs split by ~1e-7 Ha at default conv_tol=1e-9) share equal weight
        # and cancel identically within the degenerate subspace instead of dividing by ~1e-7 Ha.
        deg_tol = 1e-4
        homo_mask = np.abs(eo_act - float(eo_act.max())) < deg_tol
        core_mask = np.abs(eo_act - float(eo_act.min())) < deg_tol
        lumo_mask = np.abs(ev - float(ev.min())) < deg_tol
        topv_mask = np.abs(ev - float(ev.max())) < deg_tol

        def _add_endpoint_weight(mask, weight, e_vec, f1_blk, p0_blk, p1_blk):
            idxs = np.where(mask)[0]
            if idxs.size == 0 or abs(weight) <= 1e-14:
                return
            w_each = float(weight) / float(idxs.size)
            n_b = int(e_vec.size)
            for k in idxs:
                p0_blk[k, k] += w_each
                # Exact 2nd-order Rayleigh-Schrodinger within-block canonical rotation for d^2(eps_k)/(dB dm)
                # needed for both exact total-energy FF parity and strict gauge-origin invariance.
                for j in range(n_b):
                    if mask[j]:
                        continue
                    de_kj = float(e_vec[k] - e_vec[j])
                    if abs(de_kj) > deg_tol:
                        fac = w_each / de_kj
                        for x in range(3):
                            delta = fac * float(f1_blk[x, j, k])
                            p1_blk[x, j, k] += delta
                            p1_blk[x, k, j] -= delta

        if raw_dmin > 1e-4:
            if abs(a_min_val) > 1e-14:
                _add_endpoint_weight(lumo_mask, +a_min_val, ev, f1_vv, p0_vv, p1_vv)
                _add_endpoint_weight(homo_mask, -a_min_val, eo_act, f1_oo_act, p0_oo, p1_oo)
            if raw_dmax <= dmin + 1.0 and abs(a_max_val) > 1e-14:
                _add_endpoint_weight(lumo_mask, +a_max_val, ev, f1_vv, p0_vv, p1_vv)
                _add_endpoint_weight(homo_mask, -a_max_val, eo_act, f1_oo_act, p0_oo, p1_oo)
        if raw_dmax > dmin + 1.0 and abs(a_max_val) > 1e-14:
            _add_endpoint_weight(topv_mask, +a_max_val, ev, f1_vv, p0_vv, p1_vv)
            _add_endpoint_weight(core_mask, -a_max_val, eo_act, f1_oo_act, p0_oo, p1_oo)

    if isinstance(use_thc, bool):
        use_thc_eff = use_thc
    else:
        key_thc = str(use_thc).strip().lower()
        if key_thc == "auto":
            nmr_thc_auto = int(os.environ.get("LOUPDFT_NMR_THC_AUTO_NAO", "380") or "380")
            use_thc_eff = (nao >= nmr_thc_auto)
        elif key_thc in ("on", "true", "1", "yes"):
            use_thc_eff = True
        elif key_thc in ("off", "false", "0", "no"):
            use_thc_eff = False
        else:
            raise ValueError(f"use_thc must be 'auto', True/'on', or False/'off', got {use_thc!r}")

    if use_thc_eff:
        nmr_thc_lvl = 3 if thc_grid_level is None else int(thc_grid_level)
        with ThcFit(
            fit_j,
            build_mag=True,
            grid_level=nmr_thc_lvl,
            tikhonov=float(thc_tikhonov),
            theta_only=True,
        ) as thc_j:
            need_q_thc = want_quad and (do_dyson or do_mros_ring)
            res_thc = _thc_v7_response_nmr_rks(
                fit_j,
                thc_j,
                Co,
                ncore,
                Cv,
                eo_act,
                ev,
                c1,
                f1_oo_act,
                f1_vv,
                tx._dyson_pts,
                omegas,
                weights,
                omega_lo=float(tx.omega_lo),
                omega_hi=omega_hi_abs,
                c_mr_os=c_mr_os_resp,
                sigma2=sigma2_resp,
                fxc_mode=int(tx.fxc_mode),
                pgg_rho_cut=float(tx.pgg_rho_cut),
                ralda_mode=int(ralda_mode),
                include_dyson=do_dyson,
                include_mros=do_mros,
                ozaki_slices=nmr_ozaki,
                mr_mode_int=mr_mode_int,
                mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros else 0.0,
                return_mk=do_pgg_deriv,
                return_freq_derivs=need_q_thc,
            )
            if need_q_thc:
                (
                    p0_oo,
                    p0_vv,
                    p1_oo,
                    p1_vv,
                    l0_ai,
                    l1_ai,
                    l0_ic,
                    l1_ic,
                    m_k_aux,
                    out_e,
                    e_omega,
                    de_dw,
                ) = res_thc
            else:
                p0_oo, p0_vv, p1_oo, p1_vv, l0_ai, l1_ai, l0_ic, l1_ic, m_k_aux, out_e = res_thc
                e_omega = de_dw = None
            if need_q_thc:
                from .tenxc_v7_grad import _analytic_quad_endpoint_derivs, _quad_endpoint_derivs_rks

                if e_omega is not None and de_dw is not None:
                    a_min, a_max = _analytic_quad_endpoint_derivs(tx.nomega, dmin, dmax, e_omega, de_dw)
                else:
                    a_min, a_max = _quad_endpoint_derivs_rks(
                        tx,
                        Co,
                        ncore,
                        Cv,
                        eo_act,
                        ev,
                        dmin,
                        dmax,
                        do_dyson=do_dyson,
                        do_mros_ring=do_mros_ring,
                        ralda_mode=int(ralda_mode),
                        thc_j=thc_j,
                    )
                _apply_nmr_quad_endpoints(a_min, a_max)
    else:
        need_q = want_quad and (do_dyson or do_mros_ring)
        project = (strict_response and (need_q or fixed_quad)
                   and do_dyson and do_mros and noc > 0 and nv > 0
                   and tx.fxc_mode == -1 and mr_mode == "log_rpa" and not getattr(tx, "mr_eta", 0.0))
        if project:
            b0_j = b1_j = None
        else:
            b0_j, b1_j = _build_b0_b1(fit_j, Co_act, Cv, c1_act, c1_v)
        if do_pgg_deriv:
            res_r = _v7_nmr_response_rks(
                fit_j,
                Co,
                ncore,
                Cv,
                eo_act,
                ev,
                b0_j,
                b1_j,
                f1_oo_act,
                f1_vv,
                tx._dyson_pts,
                omegas,
                weights,
                omega_lo=float(tx.omega_lo),
                omega_hi=omega_hi_abs,
                c_mr_os=c_mr_os_resp,
                sigma2=sigma2_resp,
                fxc_mode=int(tx.fxc_mode),
                pgg_rho_cut=float(tx.pgg_rho_cut),
                ralda_mode=int(ralda_mode),
                include_dyson=do_dyson,
                include_mros=do_mros,
                need_mag=True,
                ozaki_slices=nmr_ozaki,
                return_mk=True,
                mr_mode_int=mr_mode_int,
                mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros else 0.0,
                return_freq_derivs=need_q,
            )
            if need_q:
                p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, m_k_aux, out_e, e_omega, de_dw = res_r
            else:
                p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, m_k_aux, out_e = res_r
                e_omega = de_dw = None
        else:
            m_k_aux = None
            res_r = _v7_nmr_response_rks(
                fit_j,
                Co,
                ncore,
                Cv,
                eo_act,
                ev,
                b0_j,
                b1_j,
                f1_oo_act,
                f1_vv,
                tx._dyson_pts,
                omegas,
                weights,
                omega_lo=float(tx.omega_lo),
                omega_hi=omega_hi_abs,
                c_mr_os=c_mr_os_resp,
                sigma2=sigma2_resp,
                fxc_mode=int(tx.fxc_mode),
                pgg_rho_cut=float(tx.pgg_rho_cut),
                ralda_mode=int(ralda_mode),
                include_dyson=do_dyson,
                include_mros=do_mros,
                need_mag=True,
                ozaki_slices=nmr_ozaki,
                mr_mode_int=mr_mode_int,
                mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros else 0.0,
                return_freq_derivs=need_q,
                projected_c1=c1 if project else None,
            )
            if need_q:
                p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, out_e, e_omega, de_dw = res_r
            else:
                p0_oo, p0_vv, gam0, p1_oo, p1_vv, gam1, out_e = res_r
                e_omega = de_dw = None

        if need_q:
            from .tenxc_v7_grad import _analytic_quad_endpoint_derivs, _quad_endpoint_derivs_rks

            if e_omega is not None and de_dw is not None:
                a_min, a_max = _analytic_quad_endpoint_derivs(tx.nomega, dmin, dmax, e_omega, de_dw)
            else:
                a_min, a_max = _quad_endpoint_derivs_rks(
                    tx,
                    Co,
                    ncore,
                    Cv,
                    eo_act,
                    ev,
                    dmin,
                    dmax,
                    do_dyson=do_dyson,
                    do_mros_ring=do_mros_ring,
                    ralda_mode=int(ralda_mode),
                    b0_ia=b0_j,
                )
            _apply_nmr_quad_endpoints(a_min, a_max)

        del b0_j, b1_j
        if project:
            (l0_ai, l0_ic), (l1_ai, l1_ic) = gam0, gam1
        else:
            l0_ai, l1_ai, l0_ic, l1_ic = fit_j.gamma_lagrangian_nmr(Co, Co_act, C_core, Cv, c1, gam0, gam1)
        del gam0, gam1

    # Exact gauge-invariant GIAO 0th- & 1st-order magnetic orbital derivative of F_x^PGG (d^2 K_aux / dB dm)
    if do_pgg_deriv and m_k_aux is not None and np.any(m_k_aux):
        ao_atom = np.empty(nao, dtype=np.int32)
        p0_ao = 0
        for ish in range(mol.nbas):
            ia = int(mol.bas_atom(ish))
            ang = int(mol.bas_angular(ish))
            nc = int(mol.bas_nctr(ish)) * ((ang + 1) * (ang + 2) // 2 if mol.cart else (2 * ang + 1))
            ao_atom[p0_ao : p0_ao + nc] = ia
            p0_ao += nc
        ao_centers = np.ascontiguousarray(mol.atom_coords()[ao_atom], dtype=np.float64)
        v_pgg_0, v_pgg_1 = _v7_pgg_nmr_rks(
            fit_j,
            Co,
            c1[:, :, :nocc],
            ao_centers,
            tx._dyson_pts,
            omega_lo=float(tx.omega_lo),
            fxc_mode=int(tx.fxc_mode),
            pgg_rho_cut=float(tx.pgg_rho_cut),
            current_mgga=bool(current_mgga),
            g_k_aux=m_k_aux,
        )
        l0_ai = l0_ai + 0.5 * (Cv.T @ v_pgg_0)
        for x in range(3):
            l1_ai[x] = l1_ai[x] + 0.5 * (Cv.T @ v_pgg_1[x] - c1_v[x].T @ v_pgg_0)

    # The fused path starts with an SCF-only record. A v10 caller may change
    # the frequency order between properties; publish only a completed solve.
    def record_correlation():
        ec_dys = float(out_e[0])
        ec_mr = float(out_e[1])
        tx.result.e_c_dyson = ec_dys
        tx.result.e_c_mr_os = ec_mr
        tx.result.e_c_os_hi = float(out_e[2])
        tx.result.e_c_os_lo = float(out_e[3])
        tx.result.e_tot = tx.e_tot = float(tx.result.e_scf) + ec_dys + c_mr_os_resp * ec_mr

    if not strict_response and tx.result.e_tot == tx.result.e_scf and do_dyson and (do_mros or mr_mode == "none"):
        record_correlation()

    timings["corr_response"] = time.perf_counter() - t0

    # ---- Step 3: Ground-state Real Z-Vector (0th-order orbital relaxation) ----
    t0 = time.perf_counter()
    z0_ca = np.zeros((noc, ncore), dtype=np.float64)
    if ncore > 0 and noc > 0:
        z0_ca = -l0_ic / (eo_act[:, None] - e_core[None, :])

    d_unrel_0 = Co_act @ p0_oo @ Co_act.T + Cv @ p0_vv @ Cv.T
    if ncore > 0 and noc > 0:
        d_ca_0 = Co_act @ z0_ca @ C_core.T
        d_unrel_0 = d_unrel_0 + d_ca_0 + d_ca_0.T

    fit_j.fxc_set_ref(X_rks)

    def fxc_apply_sym(mat):
        norm = float(np.linalg.norm(mat))
        if norm < 1e-18:
            return np.zeros_like(mat)
        # Normalize direction so central-FD step h=1e-6 never underflows into FP64 noise when ||mat|| << 1
        return norm * _v7_fxc_apply_sym(fit_j, mat / norm, 1.0e-6, **xc_kw)

    def fxc_apply_ov_right(z_mat, cx):
        norm = float(np.linalg.norm(z_mat))
        if norm < 1e-18:
            return np.zeros((nao, nocc), dtype=np.float64)
        # Scale-invariant linear action required for PCG convergence when search direction ||p|| -> 1e-12
        return norm * _v7_fxc_apply_ov_right(fit_j, cx / norm, Co, 1.0e-6, **xc_kw)

    def env_apply_sym(mat):
        """Linear response d(V_solv + V_emb)/dD [mat] for a real symmetric AO density perturbation."""
        if not has_env_resp:
            return 0.0
        norm = float(np.linalg.norm(mat))
        if norm < 1e-18:
            return np.zeros_like(mat)
        out = np.zeros_like(mat)
        if solvent is not None and coupled_pcm is None:
            s = dm0_norm / norm
            _, vp = solvent.energy_vmat(dm0 + s * mat, is_final=False)
            out += (np.asarray(vp, dtype=np.float64) - v_solv_0) / s
        if emb_has_pe:
            s = dm0_norm / norm
            _, vp = embedding.energy_vmat(dm0 + s * mat, is_final=False)
            out += (np.asarray(vp, dtype=np.float64) - v_emb_0) / s
        elif emb_has_polarizer:
            h = polar_fd_rel * dm0_norm / norm
            out += _polarizer_fd(embedding, coupled_pcm, dm0, mat, h)
        return 0.5 * (out + out.T)

    k_chunk = max(16, min(nocc, 64))
    giao_chunk = max(8, min(nocc, 32))

    # The single-device projection consumes the same FP64 B Co as the CPHF
    # operator. Packed B may spill, but B Co must be resident. Keep the full
    # AO action for other backends and the documented NumPy reference mode.
    native = _use_gpu_corr()
    projected, full = [], []
    for fk, wk in k_fits:
        eligible = (native and isinstance(fk, DensityFit) and fk.fit_method == "dense"
                    and not fk.direct and not fk.work_host and len(fk.gpus) <= 1)
        (projected if eligible else full).append((fk, wk))
    # Keep the original AO and solve paths for all other functionals,
    # nonresident fits, spin/current couplings and external potentials.
    dense_v8 = (native and nv > 0 and nocc > 0 and mr_mode == "log_rpa" and not getattr(tx, "mr_eta", 0.)
                and not (current_mgga or two_scale or use_thc_eff or full)
                and solvent is None and embedding is None
                and all(isinstance(f, DensityFit) and f._in_core_df and len(f.gpus) <= 1 for f in (fit_j, fit_x)))
    if dense_v8:
        api = _bind_v7_nmr_api(_raw_lib())
        args = (fit_j._h, xc_kw["x_scale"], xc_kw["c_scale"], xc_kw["omega_x"], xc_kw["omega_lo"],
                xc_kw["omega_hi"], xc_kw["c_mr_os"])
        co_f = np.asfortranarray(Co)

    saved_direction = None

    def fxc_project(mat, co1=None, cx=None):
        nonlocal saved_direction
        if not dense_v8:
            return None
        norm = float(np.linalg.norm(mat))
        if norm <= 1e-18:
            return None
        right = co_f if co1 is None else np.asfortranarray(np.column_stack((co_f, *co1)))
        out = np.empty((1 if co1 is None else 7, nocc, nao))
        ready = ctypes.c_int()
        common = (_ptr(right), nocc, int(co1 is not None), 1.e-6, _ptr(out), ctypes.byref(ready))
        # Avoid cancellation in the small difference of two large density
        # directions. For ill-conditioned sums use the original full density.
        update = co1 is not None and saved_direction is not None and norm >= .01 * saved_direction[1]
        def normalized_density():
            dm = mat / norm
            return np.asfortranarray(0.5 * (dm + dm.T))

        if not update:
            dm = normalized_density()
        if strict_response and tx._on_grid is not None and (co1 is None or update):
            if update:
                grid_delta, unrel_norm = saved_direction
                ratio = unrel_norm / norm
                source = np.asfortranarray(cx / norm)
            else:
                grid_delta = np.empty((len(tx._on_grid.weights), 5))
                source, ratio = dm, 1.
            rc = api.ldft_gto_fxc_project_v10(*args, _ptr(source), *common, _ptr(grid_delta), len(grid_delta), ratio)
            _check_v7(rc, api, "ldft_gto_fxc_project_v10")
            if ready.value and co1 is None:
                saved_direction = grid_delta, norm
            if update:
                timings["fxc_z_update"] = bool(ready.value)
                if not ready.value:
                    dm = normalized_density()
        if co1 is not None:
            saved_direction = None
        if not ready.value:
            rc = api.ldft_gto_fxc_project_v8(*args, _ptr(dm), *common)
            _check_v7(rc, api, "ldft_gto_fxc_project_v8")
        if not ready.value:
            return None
        if shared:
            timings["fxc_project_giao" if co1 is not None else "fxc_project_ao"] = True
        out *= norm
        return out.swapaxes(1, 2)

    a0_unrel = fit_j.get_j(d_unrel_0)
    fx_unrel = fxc_project(d_unrel_0)
    if fx_unrel is None:
        a0_unrel = a0_unrel + fxc_apply_sym(d_unrel_0) + env_apply_sym(d_unrel_0)
    if full:
        k0_unrel = np.zeros_like(a0_unrel)
        for fk, wk in full:
            k0_unrel -= (0.5 * wk) * _k_sym(fk, d_unrel_0, max_cols=k_chunk)
        a0_unrel += k0_unrel
    a0_unrel = 0.5 * (a0_unrel + a0_unrel.T)
    rhs_z0 = -(l0_ai + 2.0 * (Cv.T @ a0_unrel @ Co))
    if fx_unrel is not None:
        rhs_z0 -= 2.0 * (Cv.T @ fx_unrel[0])
    for fk, wk in projected:
        rhs_z0 += wk * (Cv.T @ fk._k_projected(d_unrel_0))

    def apply_z0(z_arr, inner=False):
        z_mat = z_arr[0]
        cx = Cv @ z_mat
        if inner:
            norm = float(np.linalg.norm(z_mat))
            if norm >= 1e-18:
                dx = np.asfortranarray(cx / norm)
                out = np.empty_like(dx)
                rc = api.ldft_gto_fxc_inner_apply_v8(fit_j._h, _ptr(dx), nocc, _ptr(out))
                _check_v7(rc, api, "ldft_gto_fxc_inner_apply_v8")
                h_z_co = norm * out
            else:
                h_z_co = np.zeros_like(cx)
            if inner_mag is not None:
                return (de * z_mat + 2.0 * (Cv.T @ h_z_co))[None] - window_product(z_arr, True)
        else:
            h_z_co = fxc_apply_ov_right(z_mat, cx)
        dm_z = cx @ Co.T
        dm_z = dm_z + dm_z.T
        h_z_co += fit_j.get_j(dm_z) @ Co
        if has_env_resp:
            h_z_co = h_z_co + env_apply_sym(dm_z) @ Co
        for fk, wk in k_fits:
            kz = fk.get_k_right([cx], anti=False)[0]
            h_z_co -= 0.5 * wk * ((kz + kz.T) @ Co)
        return (de * z_mat + 2.0 * (Cv.T @ h_z_co))[None, :, :]

    for fk, _ in k_fits:
        fk.set_k_single(False)
    fit_j.set_k_single(False)

    if nv > 0 and nocc > 0:
        # The cached Hessian only supplies correction directions. Unlike the
        # magnetic solves, even a tight calculation can use it by default:
        # every candidate must pass the original normalized FP64 FD action.
        cache = ctypes.c_int()
        if dense_v8 and os.environ.get("LOUPDFT_CPHF_F32") != "0":
            rc = api.ldft_gto_fxc_inner_v8(*args, _ptr(co_f), nocc, ctypes.byref(cache))
            _check_v7(rc, api, "ldft_gto_fxc_inner_v8")
        timings["zvec_real_cached"] = bool(cache.value)
        if cache.value or cphf_single or strict_response:
            z0_fits = [fit_j] + [fk for fk, _ in k_fits if fk is not fit_j]
            try:
                inner = (lambda z: apply_z0(z, inner=True)) if cache.value else None
                if strict_response:
                    ztol_cfg = getattr(tx, "_zvec_tol", None)
                    ztol = max(tol, float(ztol_cfg) if ztol_cfg is not None else 1.e-4) if not fast_verify else tol
                    z0_sol, it_z0 = solve_response(
                        apply_z0, rhs_z0[None], de, ztol,
                        max_cycle, z0_fits if cache.value else (),
                        stage="zvec_real", timings=timings, inner_apply=inner, floor=solver_floor,
                        verify=fast_verify,
                    )
                else:
                    z0_sol, it_z0 = _cphf_refined(
                        apply_z0, rhs_z0[None], de, tol, max_cycle, z0_fits, inner_apply=inner,
                    )
            finally:
                if cache.value:
                    rc = api.ldft_gto_fxc_inner_v8(*args, None, 0, ctypes.byref(cache))
                    _check_v7(rc, api, "ldft_gto_fxc_inner_v8")
        else:
            z0_sol, it_z0, _ = _pcg(apply_z0, rhs_z0[None], de, tol, max_cycle, verbose=False)
        z0 = z0_sol[0]
    else:
        z0 = np.zeros((nv, nocc), dtype=np.float64)
        it_z0 = 0

    cx_z0 = Cv @ z0
    d_z0_vo = cx_z0 @ Co.T
    d_corr_0 = d_unrel_0 + d_z0_vo + d_z0_vo.T

    # The projected path computes K[d_corr_0] Co together with its derivative;
    # only a full-AO fit needs a separate K[Z0] update to the ground Fock matrix.
    a0_tot = fit_j.get_j(d_corr_0)
    fx_corr = fxc_project(d_corr_0, c1[:, :, :nocc], cx_z0)
    if fx_corr is None:
        a0_tot = a0_tot + fxc_apply_sym(d_corr_0) + env_apply_sym(d_corr_0)
    if full:
        a0_tot += k0_unrel
        for fk, wk in full:
            kz0 = fk.get_k_right([cx_z0], anti=False)[0]
            a0_tot -= (0.5 * wk) * (kz0 + kz0.T)
    a0_tot = 0.5 * (a0_tot + a0_tot.T)
    timings["zvec_real"] = time.perf_counter() - t0
    timings["zvec_real_iterations"] = it_z0

    # ---- Step 4: First-Order Magnetic Imaginary Z-Vector ----
    t0 = time.perf_counter()
    z1_ca = np.zeros((3, noc, ncore), dtype=np.float64)
    if ncore > 0 and noc > 0:
        de_ic = eo_act[:, None] - e_core[None, :]
        f1_cc = f1_cal[:, :ncore, :ncore]
        for x in range(3):
            rhs_ic = l1_ic[x] + f1_oo_act[x] @ z0_ca - z0_ca @ f1_cc[x]
            z1_ca[x] = -rhs_ic / de_ic

    p0_mo = np.zeros((nao, nao), dtype=np.float64)
    p0_mo[ncore:nocc, ncore:nocc] = p0_oo
    p0_mo[nocc:, nocc:] = p0_vv
    p0_mo[nocc:, :nocc] = z0
    p0_mo[:nocc, nocc:] = z0.T
    if ncore > 0 and noc > 0:
        p0_mo[ncore:nocc, :ncore] = z0_ca
        p0_mo[:ncore, ncore:nocc] = z0_ca.T

    m1_known = np.zeros((3, nao, nao), dtype=np.float64)
    for x in range(3):
        p1_mo = np.zeros((nao, nao), dtype=np.float64)
        p1_mo[ncore:nocc, ncore:nocc] = p1_oo[x]
        p1_mo[nocc:, nocc:] = p1_vv[x]
        if ncore > 0 and noc > 0:
            p1_mo[ncore:nocc, :ncore] = z1_ca[x]
            p1_mo[:ncore, ncore:nocc] = -z1_ca[x].T
        d_rot = c1[x] @ p0_mo @ C.T
        d_rot = d_rot - d_rot.T
        m1_known[x] = d_rot + C @ p1_mo @ C.T

    # Explicit GIAO derivative of Fock operator applied to D_corr^(0)
    # When the Coulomb fit also supplies exchange, its raw G Co panel gives
    # J^(1)[M0] Co in the same traversal; weighted K-only fits stay separate.
    london_j = fit_x if shared else fit_j
    project_j = any(fk is london_j for fk, _ in projected)
    if shared:
        timings["window_jk_projected"] = project_j
    if project_j:
        a1_known = np.zeros_like(m1_known)
    else:
        a1_known, _ = fit_j.giao_jk(None, dm=d_corr_0, need_j=True, need_k=False)
    for fk, wk in full:
        a1_known -= (0.5 * wk) * _giao_k_sym(fk, d_corr_0, max_cols=giao_chunk)
        for x in range(3):
            a1_known[x] -= (0.5 * wk) * _k_anti(fk, m1_known[x], max_cols=k_chunk)

    m0_norm = float(np.linalg.norm(d_corr_0))
    if fx_corr is None and m0_norm > 1e-18:
        a1_known += m0_norm * _v7_fxc_giao(fit_j, d_corr_0 / m0_norm, 1.0e-6, **xc_kw)
        if solvent is not None and coupled_pcm is None:
            s = dm0_norm / m0_norm
            h1_sp = np.asarray(solvent.giao_h1(dm0 + s * d_corr_0), dtype=np.float64)
            a1_known += (h1_sp - h1_solv_0) / s
        if emb_has_pe:
            s = dm0_norm / m0_norm
            embedding.energy_vmat(dm0 + s * d_corr_0, is_final=False)
            h1_ep = np.asarray(embedding.giao_h1(dm0 + s * d_corr_0), dtype=np.float64)
            a1_known += (h1_ep - h1_emb_0) / s
        elif emb_has_polarizer:
            hp = polar_fd_rel * dm0_norm / m0_norm
            a1_known += _polarizer_fd(embedding, coupled_pcm, dm0, d_corr_0, hp, giao=True)

    # Exact Dobson c-mGGA correlated current response (both Piece I + Piece II, strictly gauge-invariant!)
    if current_mgga:
        l_gks = [-0.5 * X_rks @ s1oo[x] + np.sqrt(2.0) * (Cv @ u_vo[x]) for x in range(3)]
        a1_known += _dobson_correlated_current_a1(fit_j, X_rks, l_gks, d_corr_0, m1_known, xc_kw)

    f1_oo_all = f1_cal[:, :nocc, :nocc]
    rhs_z1 = np.zeros((3, nv, nocc), dtype=np.float64)
    for x in range(3):
        term_f = f1_vv[x] @ z0 - z0 @ f1_oo_all[x]
        term_h = 2.0 * (-c1_v[x].T @ a0_tot @ Co + Cv.T @ a0_tot @ c1[x, :, :nocc] + Cv.T @ a1_known[x] @ Co)
        rhs_z1[x] = -(l1_ai[x] + term_f + term_h)
    if fx_corr is not None:
        # d(Cv^dagger A Co) = Cv.T (A0 Co1 + A1 Co) - Cv1.T A0 Co.
        rhs_z1 -= 2.0 * (Cv.T @ (fx_corr[1:4] + fx_corr[4:]) - c1_v.swapaxes(1, 2) @ fx_corr[0])
    # d(Cv^dagger K[M] Co) = Cv.T Yx - Cv1.T Y0. Yx already contains K[M0] Co1;
    # the exchange -wk/2 cancels the 2 and the minus sign in the Z source.
    for fk, wk in projected:
        fields = fk._k_projected(d_corr_0, dm1=m1_known, co=Co, co1=c1[:, :, :nocc], need_j=fk is london_j)
        y0, y1 = fields[:2]
        rhs_z1 += wk * (Cv.T @ y1 - c1_v.swapaxes(1, 2) @ y0)
        if fk is london_j:
            rhs_z1 -= 2.0 * (Cv.T @ fields[2])

    if (k_fits or current_mgga) and nv > 0 and nocc > 0:
        if strict_response:
            ztol_cfg = getattr(tx, "_zvec_tol", None)
            ztol = max(tol, float(ztol_cfg) if ztol_cfg is not None else 1.e-4) if not fast_verify else tol
            z1, it_z1 = solve_response(
                apply_a_mag, rhs_z1, de, ztol,
                max_cycle, [fk for fk, _ in k_fits],
                stage="zvec_imag", timings=timings, inner_apply=inner_mag, floor=solver_floor,
                verify=fast_verify,
            )
        elif k_fits:
            z1, it_z1 = _cphf_refined(
                apply_a_mag,
                rhs_z1,
                de,
                tol,
                max_cycle,
                [fk for fk, _ in k_fits],
                verbose=False,
                all_single=cphf_single,
            )
        else:
            z1, it_z1, _ = _pcg(apply_a_mag, rhs_z1, de, tol, max_cycle, verbose=False)
    else:
        z1 = rhs_z1 / de[None] if (nv > 0 and nocc > 0) else np.zeros((3, nv, nocc), dtype=np.float64)
        it_z1 = 0

    if inner_mag is not None:
        leases.close()

    d_corr_1 = m1_known.copy()
    for x in range(3):
        dz = Cv @ z1[x] @ Co.T
        d_corr_1[x] += dz - dz.T
    timings["zvec_imag"] = time.perf_counter() - t0
    timings["zvec_imag_iterations"] = it_z1

    # ---- Step 5: Assemble total shielding tensors (ppm) ----
    t0 = time.perf_counter()
    d_corr_0_sym = 0.5 * (d_corr_0 + d_corr_0.T)
    d_corr_1_anti = 0.5 * (d_corr_1 - d_corr_1.transpose(0, 2, 1))
    if use_gpu_nuclei:
        dia_corr, para_corr = fit_j.giao_nuclei(d_corr_0_sym, d_corr_1_anti, probes=probes)
    else:
        dia_corr, _ = _atom_terms(mol.copy(), d_corr_0_sym, keep_h01=False)
        para_corr = np.einsum("ayuv,xvu->axy", h01, d_corr_1_anti, optimize=True)

    sig_corr = (dia_corr + para_corr) * ppm
    sig_tot = sig_gks + sig_corr
    if strict_response:
        if tx.corr_backend == "none":
            record_correlation()
    else:
        fit_j.set_v72_xc(0.0, 0.0, 0)
    # Restore cached solvent/embedding reaction-field state to converged SCF density dm0
    if embedding is not None and (emb_has_pe or emb_has_polarizer) and getattr(embedding, "_engine", None) is not None:
        embedding.energy_vmat(dm0, is_final=True)
    if solvent is not None and getattr(solvent, "_engine", None) is not None:
        solvent.energy_vmat(dm0, is_final=True)
    timings["assemble"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_all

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
            ec_dyson=float(out_e[0]),
            ec_mr_os=float(out_e[1]),
            ec_os_hi=float(out_e[2]),
            ec_os_lo=float(out_e[3]),
            used_thc=bool(use_thc_eff),
            timings=timings,
            **({"giao_origin_bohr": tx._giao_origin.copy()} if strict_response else {}),
        )
    return sig_tot
