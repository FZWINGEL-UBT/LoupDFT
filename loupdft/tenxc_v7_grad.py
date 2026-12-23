"""Native GPU analytic nuclear gradients for molecular TenXC v7 (Tier-1 SCF and Tier-2 correlated).

Tier-1 (`nuc_grad_scf`):
  Exact nuclear derivative of the TenXC v7 range-separated hybrid GKS-SCF energy (RKS and UKS) via:
  - Host 1e (kinetic, nuclear attraction, ECP), overlap Pulay, and nuclear repulsion (`_one_electron_and_nuc_grad`),
  - GPU RSH JK gradient (`fit_j.grad_jk[_uks]` with `hyb=a_sr, j_scale=1.0`, `fit_x.grad_jk[_uks]` with
    `hyb=1-a_sr, j_scale=0.0`),
  - GPU three-range short-range meta-GGA XC gradient (`ldft_gto_xc_grad_v7` / `ldft_gto_xc_grad_uks_v7`).

Tier-2 (`nuc_grad_correlated`, closed-shell RKS):
  Exact nuclear derivative of the full correlated TenXC v7 energy:
      E_tot = E_SCF + E_c^{LR-Dyson}(omega_lo; F_xc) + c_mr_os * [E_c^{OS-MP2}(omega_hi) - E_c^{OS-MP2}(omega_lo)]
  using:
  - Single-pass GPU `ldft_gto_v7_nmr_response(..., need_mag=0)` returning `(p0_oo, p0_vv, gam0, m_v_lo, m_v_hi)`,
  - GPU O(N^4) AO-contracted 3-index Lagrangian (`fit_j.gamma_lagrangian_nmr(..., need_mag=False)`),
  - GPU non-separable 3c+2c DF gradient (`fit_j.grad_corr`) plus the exact J-metric 2-center auxiliary derivative
    for `V_aux(omega) = W^T V_2c(omega) W` (`de_2c`),
  - Real-symmetric Handy-Schaefer Z-vector CPHF using GPU `ldft_gto_fxc_apply_v7`,
  - Exact 6-block energy-weighted Lagrangian `W_corr`,
  - Separable J+K cross-terms folded into `fit_j.grad_jk` / `fit_x.grad_jk` (`p_corr=d_corr`),
  - Fused single-pass GPU `ldft_gto_xc_grad_relaxed_v7`.

References:
- Handy & Schaefer, J. Chem. Phys. 81, 5031 (1984) (Z-vector CPHF).
- Weigend & Haeser, Theor. Chem. Acc. 97, 331 (1997) (RI-MP2 analytic gradients).
- Burow, Bates, Furche & Eshuis, J. Chem. Theory Comput. 10, 180 (2014) (RI-dRPA analytic gradients).
- Dunlap, Connolly & Sabin, J. Chem. Phys. 71, 3396 (1979) (Coulomb-metric RI).
- Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021) (sigma^2-MP2).
- Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG kernel).
"""

from __future__ import annotations

import ctypes
import time
import warnings

import numpy as np

from ._lib import lib as _raw_lib
from .gto import ThcFit, _opt_ptr, _ptr, build_thc_grid_with_meta
from .gto_grad import _atom_of, _one_electron_and_nuc_grad, becke_radii_table
from .tenxc import imaginary_freq_quadrature, num_core_orbitals
from .tenxc_grad import _accum_fit_lagrangian_spin, _k_sym_dense, _pcg_single
from .tenxc_v7 import _bind_v7_api, _check_v7, _screened_api, _thc_v7_corr_rks, _v7_corr_rks


def _validate_v7_grad(tx) -> None:
    if getattr(tx, "mo_coeff", None) is None or getattr(tx, "mo_energy", None) is None:
        raise RuntimeError("Run TenXCV7.kernel() (or run_scf_only()) before computing nuclear gradients")
    if hasattr(tx, "_validate_sigma2_consistency"):
        tx._validate_sigma2_consistency()
    if hasattr(tx, "_validate_mr_beta_consistency"):
        tx._validate_mr_beta_consistency()
    if bool(getattr(tx, "_two_scale_active", False)):
        raise NotImplementedError("Analytic nuclear gradients for two-scale SR exchange (delta_srx != 0) are not yet wired")
    if float(getattr(tx, "lr_compress", 0.0)) > 0.0:
        raise ValueError(
            f"Analytic nuclear gradients require uncompressed DF (lr_compress=0.0), got lr_compress={tx.lr_compress!r}"
        )
    if getattr(tx, "fit_j", None) is None:
        raise RuntimeError("TenXCV7 DensityFit handle fit_j must remain open for nuclear gradients")
    if getattr(tx, "_scf_grids", None) is None:
        raise RuntimeError("TenXCV7._scf_grids is missing; rebuild TenXCV7 before computing nuclear gradients")
    if hasattr(tx, "_ensure_fit_x"):
        tx._ensure_fit_x(for_response=True)
    if getattr(tx, "fit_x", None) is None:
        raise RuntimeError("TenXCV7 DensityFit handle fit_x must remain open for nuclear gradients")


def _xc_grad_v7_rks(fit, x, *, x_scale: float, c_scale: float, omega_x: float, omega_lo: float, omega_hi: float,
                    c_mr_os: float, atoms, ao_atom, owner, vol, radii_a):
    c_lib = _bind_v7_api(_raw_lib())
    xf = np.asfortranarray(x, dtype=np.float64)
    at = np.ascontiguousarray(atoms, dtype=np.float64)
    natm = len(at)
    aoa = np.ascontiguousarray(ao_atom, dtype=np.int32)
    ow = np.ascontiguousarray(owner, dtype=np.int32)
    vo = np.ascontiguousarray(vol, dtype=np.float64)
    ra = np.ascontiguousarray(radii_a, dtype=np.float64)
    g = np.zeros((natm, 3), dtype=np.float64)
    exc = ctypes.c_double(0.0)
    rc = c_lib.ldft_gto_xc_grad_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _opt_ptr(xf),
        int(xf.shape[1]),
        int(natm),
        _ptr(at),
        _ptr(aoa, "i"),
        _ptr(ow, "i"),
        _ptr(vo),
        _ptr(ra),
        _ptr(g),
        ctypes.byref(exc),
    )
    _check_v7(rc, c_lib, "ldft_gto_xc_grad_v7")
    return float(exc.value), g


def _xc_grad_v7_uks(fit, xa, xb, *, x_scale: float, c_scale: float, omega_x: float, omega_lo: float, omega_hi: float,
                    c_mr_os: float, atoms, ao_atom, owner, vol, radii_a):
    c_lib = _bind_v7_api(_raw_lib())
    xaf = np.asfortranarray(xa, dtype=np.float64)
    xbf = np.asfortranarray(xb, dtype=np.float64)
    at = np.ascontiguousarray(atoms, dtype=np.float64)
    natm = len(at)
    aoa = np.ascontiguousarray(ao_atom, dtype=np.int32)
    ow = np.ascontiguousarray(owner, dtype=np.int32)
    vo = np.ascontiguousarray(vol, dtype=np.float64)
    ra = np.ascontiguousarray(radii_a, dtype=np.float64)
    g = np.zeros((natm, 3), dtype=np.float64)
    exc = ctypes.c_double(0.0)
    rc = c_lib.ldft_gto_xc_grad_uks_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _opt_ptr(xaf),
        int(xaf.shape[1]),
        _opt_ptr(xbf),
        int(xbf.shape[1]),
        int(natm),
        _ptr(at),
        _ptr(aoa, "i"),
        _ptr(ow, "i"),
        _ptr(vo),
        _ptr(ra),
        _ptr(g),
        ctypes.byref(exc),
    )
    _check_v7(rc, c_lib, "ldft_gto_xc_grad_uks_v7")
    return float(exc.value), g


def _xc_grad_relaxed_v7_rks(fit, x, p_corr, *, x_scale: float, c_scale: float, omega_x: float, omega_lo: float,
                            omega_hi: float, c_mr_os: float, h: float, atoms, ao_atom, owner, vol, radii_a):
    c_lib = _bind_v7_api(_raw_lib())
    xf = np.asfortranarray(x, dtype=np.float64)
    pcf = None if p_corr is None else np.asfortranarray(p_corr, dtype=np.float64)
    at = np.ascontiguousarray(atoms, dtype=np.float64)
    natm = len(at)
    aoa = np.ascontiguousarray(ao_atom, dtype=np.int32)
    ow = np.ascontiguousarray(owner, dtype=np.int32)
    vo = np.ascontiguousarray(vol, dtype=np.float64)
    ra = np.ascontiguousarray(radii_a, dtype=np.float64)
    g = np.zeros((natm, 3), dtype=np.float64)
    exc = ctypes.c_double(0.0)
    rc = c_lib.ldft_gto_xc_grad_relaxed_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        _opt_ptr(xf),
        int(xf.shape[1]),
        _opt_ptr(pcf),
        float(h),
        int(natm),
        _ptr(at),
        _ptr(aoa, "i"),
        _ptr(ow, "i"),
        _ptr(vo),
        _ptr(ra),
        _ptr(g),
        ctypes.byref(exc),
    )
    _check_v7(rc, c_lib, "ldft_gto_xc_grad_relaxed_v7")
    return float(exc.value), g


def _fxc_apply_v7_rks(fit, *, x_scale: float, c_scale: float, omega_x: float, omega_lo: float, omega_hi: float,
                      c_mr_os: float, dx=None, dy=None, dm_delta=None, h: float = 1e-6, proj_right: bool = False):
    c_lib = _bind_v7_api(_raw_lib())
    if dm_delta is not None:
        if proj_right:
            raise ValueError("proj_right=True requires (dx, dy) factor mode")
        dmf = np.asfortranarray(0.5 * (np.asarray(dm_delta, dtype=np.float64) + np.asarray(dm_delta, dtype=np.float64).T))
        v = np.zeros((fit.nao, fit.nao), dtype=np.float64, order="F")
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
        return np.ascontiguousarray(v)

    dxf = np.asfortranarray(dx, dtype=np.float64)
    dyf = dxf if dy is None else np.asfortranarray(dy, dtype=np.float64)
    if dxf.shape != dyf.shape or dxf.shape[0] != fit.nao:
        raise ValueError("incompatible fxc_apply_v7 factor shapes")
    ncol = int(dxf.shape[1])
    v = np.zeros((fit.nao, ncol) if proj_right else (fit.nao, fit.nao), dtype=np.float64, order="F")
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
        ncol,
        float(h),
        1 if proj_right else 0,
        _opt_ptr(v),
    )
    _check_v7(rc, c_lib, "ldft_gto_fxc_apply_v7")
    return np.ascontiguousarray(v)


def _v7_nmr_response_grad_rks(
    fit_j,
    co_full: np.ndarray,
    ncore: int,
    cv: np.ndarray,
    eo_act: np.ndarray,
    ev: np.ndarray,
    b0_ia: np.ndarray,
    pts: np.ndarray,
    omegas: np.ndarray,
    weights: np.ndarray,
    *,
    omega_lo: float,
    omega_hi: float,
    c_mr_os: float,
    sigma2: float,
    fxc_mode: int,
    pgg_rho_cut: float,
    ralda_mode: int,
    include_dyson: bool,
    include_mros: bool,
    ozaki_slices: int = 0,
    mr_mode_int: int = 0,
    return_freq_derivs: bool = False,
    mr_eta: float = 0.0,
):
    c_lib = _bind_v7_api(_raw_lib())
    fn_v8 = (_screened_api(c_lib, "ldft_gto_v8_nmr_response", mr_eta)
             if return_freq_derivs or mr_eta != 0.0 else None)
    fn_ex = getattr(c_lib, "ldft_gto_v7_nmr_response_ex", None)
    fn = fn_ex if fn_ex is not None else getattr(c_lib, "ldft_gto_v7_nmr_response", None)
    if fn is None and fn_v8 is None:
        raise NotImplementedError(
            "ldft_gto_v7_nmr_response is not compiled in this libloupdft.so; rebuild with gto_v7_nmr support"
        )
    co_f = np.asfortranarray(co_full, dtype=np.float64)
    cv_f = np.asfortranarray(cv, dtype=np.float64)
    eo = np.ascontiguousarray(eo_act, dtype=np.float64)
    evc = np.ascontiguousarray(ev, dtype=np.float64)
    b0 = np.ascontiguousarray(b0_ia, dtype=np.float64)
    p = np.ascontiguousarray(pts, dtype=np.float64)
    om = np.ascontiguousarray(omegas, dtype=np.float64)
    wt = np.ascontiguousarray(weights, dtype=np.float64)

    naux, noc, nv = b0.shape
    p0_oo = np.zeros((noc, noc), dtype=np.float64)
    p0_vv = np.zeros((nv, nv), dtype=np.float64)
    gam0 = np.zeros((naux, noc, nv), dtype=np.float64)
    m_v_lo = np.zeros((naux, naux), dtype=np.float64)
    m_v_hi = np.zeros((naux, naux), dtype=np.float64)
    m_k_aux = np.zeros((naux, naux), dtype=np.float64)
    out_e = np.zeros(4, dtype=np.float64)
    e_omega = np.zeros(int(om.size), dtype=np.float64) if return_freq_derivs and fn_v8 is not None else None
    de_dw = np.zeros(int(om.size), dtype=np.float64) if return_freq_derivs and fn_v8 is not None else None

    if fn_v8 is not None:
        rc = fn_v8(
            fit_j._h,
            _opt_ptr(co_f),
            int(co_f.shape[1]),
            int(ncore),
            _opt_ptr(cv_f),
            int(nv),
            _opt_ptr(eo),
            _opt_ptr(evc),
            _opt_ptr(b0),
            None,
            None,
            None,
            _opt_ptr(p),
            int(p.shape[0]),
            _opt_ptr(om),
            _opt_ptr(wt),
            int(om.size),
            float(omega_lo),
            float(omega_hi),
            float(c_mr_os),
            float(sigma2),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(ralda_mode),
            1 if include_dyson else 0,
            1 if include_mros else 0,
            0,  # need_mag = 0
            int(ozaki_slices),
            int(mr_mode_int),
            _opt_ptr(p0_oo),
            _opt_ptr(p0_vv),
            _opt_ptr(gam0),
            None,
            None,
            None,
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
            int(co_f.shape[1]),
            int(ncore),
            _opt_ptr(cv_f),
            int(nv),
            _opt_ptr(eo),
            _opt_ptr(evc),
            _opt_ptr(b0),
            None,
            None,
            None,
            _opt_ptr(p),
            int(p.shape[0]),
            _opt_ptr(om),
            _opt_ptr(wt),
            int(om.size),
            float(omega_lo),
            float(omega_hi),
            float(c_mr_os),
            float(sigma2),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(ralda_mode),
            1 if include_dyson else 0,
            1 if include_mros else 0,
            0,  # need_mag = 0
            int(ozaki_slices),
            int(mr_mode_int),
            _opt_ptr(p0_oo),
            _opt_ptr(p0_vv),
            _opt_ptr(gam0),
            None,
            None,
            None,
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
            int(co_f.shape[1]),
            int(ncore),
            _opt_ptr(cv_f),
            int(nv),
            _opt_ptr(eo),
            _opt_ptr(evc),
            _opt_ptr(b0),
            None,
            None,
            None,
            _opt_ptr(p),
            int(p.shape[0]),
            _opt_ptr(om),
            _opt_ptr(wt),
            int(om.size),
            float(omega_lo),
            float(omega_hi),
            float(c_mr_os),
            float(sigma2),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(ralda_mode),
            1 if include_dyson else 0,
            1 if include_mros else 0,
            0,  # need_mag = 0
            int(ozaki_slices),
            _opt_ptr(p0_oo),
            _opt_ptr(p0_vv),
            _opt_ptr(gam0),
            None,
            None,
            None,
            _opt_ptr(m_v_lo),
            _opt_ptr(m_v_hi),
        ]
        if fn_ex is not None:
            args.append(_opt_ptr(m_k_aux))
        args.append(_ptr(out_e))
        rc = fn(*args)
        _check_v7(rc, c_lib, "ldft_gto_v7_nmr_response_ex" if fn_ex is not None else "ldft_gto_v7_nmr_response")
    if return_freq_derivs:
        return p0_oo, p0_vv, gam0, m_v_lo, m_v_hi, m_k_aux, out_e, e_omega, de_dw
    return p0_oo, p0_vv, gam0, m_v_lo, m_v_hi, m_k_aux, out_e


def _thc_v7_response_grad_rks(
    fit_j,
    thc_j: ThcFit,
    co_full: np.ndarray,
    ncore: int,
    cv: np.ndarray,
    eo_act: np.ndarray,
    ev: np.ndarray,
    pts: np.ndarray,
    omegas: np.ndarray,
    weights: np.ndarray,
    *,
    omega_lo: float,
    omega_hi: float,
    c_mr_os: float,
    sigma2: float,
    fxc_mode: int,
    pgg_rho_cut: float,
    ralda_mode: int,
    include_dyson: bool,
    include_mros: bool,
    ozaki_slices: int = 0,
    mr_mode_int: int = 0,
    thc_owner: np.ndarray | None = None,
    thc_vol: np.ndarray | None = None,
    atoms: np.ndarray | None = None,
    ao_atom: np.ndarray | None = None,
    need_grad: bool = True,
    return_freq_derivs: bool = False,
    mr_eta: float = 0.0,
):
    """Smooth C^inf AO-LS-THC TenXC v7 analytic nuclear-gradient response (Song & Martinez, JCP 147, 161723 (2017))."""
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
    eo = np.ascontiguousarray(eo_act, dtype=np.float64)
    evc = np.ascontiguousarray(ev, dtype=np.float64)
    p = np.ascontiguousarray(pts, dtype=np.float64)
    om = np.ascontiguousarray(omegas, dtype=np.float64)
    wt = np.ascontiguousarray(weights, dtype=np.float64)

    nao = int(co_f.shape[0])
    nocc_full = int(co_f.shape[1])
    noc = nocc_full - int(ncore)
    nv = int(cv_f.shape[1])
    naux = int(fit_j.naux)
    naux_raw = int(fit_j.naux_raw) if hasattr(fit_j, "naux_raw") else naux

    p0_oo = np.zeros((noc, noc), dtype=np.float64)
    p0_vv = np.zeros((nv, nv), dtype=np.float64)
    l0_ai = np.zeros((nv, nocc_full), dtype=np.float64) if need_grad else None
    l0_ic = np.zeros((noc, int(ncore)), dtype=np.float64) if (need_grad and ncore > 0) else None
    x_oo_act = np.zeros((noc, noc), dtype=np.float64) if need_grad else None
    y_ov = np.zeros((nocc_full, nv), dtype=np.float64) if need_grad else None
    y_vv = np.zeros((nv, nv), dtype=np.float64) if need_grad else None
    m_v_lo = np.zeros((naux, naux), dtype=np.float64) if need_grad else None
    m_v_hi = np.zeros((naux, naux), dtype=np.float64) if need_grad else None
    m_k_aux = np.zeros((naux, naux), dtype=np.float64) if need_grad else None
    l_j_aux = np.zeros((naux, naux), dtype=np.float64) if need_grad else None

    if need_grad:
        ow = np.ascontiguousarray(thc_owner, dtype=np.int32)
        vo = np.ascontiguousarray(thc_vol, dtype=np.float64)
        at = np.ascontiguousarray(atoms, dtype=np.float64)
        aoa = np.ascontiguousarray(ao_atom, dtype=np.int32)
        natm = int(at.shape[0])
        grad_df_ao = np.zeros((nao, 3), dtype=np.float64, order="F")
        grad_df_aux = np.zeros((naux_raw, 3), dtype=np.float64, order="F")
        grad_thc_atoms = np.zeros((natm, 3), dtype=np.float64)
    else:
        ow = vo = at = aoa = None
        natm = 0
        grad_df_ao = grad_df_aux = grad_thc_atoms = None
    out_e = np.zeros(4, dtype=np.float64)
    e_omega = np.zeros(int(om.size), dtype=np.float64) if return_freq_derivs and fn_v8 is not None else None
    de_dw = np.zeros(int(om.size), dtype=np.float64) if return_freq_derivs and fn_v8 is not None else None

    call_args = [
        fit_j._h,
        thc_j._require_handle(),
        _opt_ptr(co_f),
        nocc_full,
        int(ncore),
        _opt_ptr(cv_f),
        nv,
        _opt_ptr(eo),
        _opt_ptr(evc),
        None,
        None,
        None,
        _opt_ptr(p),
        int(p.shape[0]),
        _opt_ptr(om),
        _opt_ptr(wt),
        int(om.size),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        float(sigma2),
        int(fxc_mode),
        float(pgg_rho_cut),
        int(ralda_mode),
        1 if include_dyson else 0,
        1 if include_mros else 0,
        0,  # need_mag = 0
        int(ozaki_slices),
        int(mr_mode_int),
        _opt_ptr(ow, "i"),
        _opt_ptr(vo),
        natm,
        _opt_ptr(at),
        _opt_ptr(aoa, "i"),
        _opt_ptr(p0_oo),
        _opt_ptr(p0_vv),
        _opt_ptr(l0_ai),
        _opt_ptr(l0_ic),
        _opt_ptr(x_oo_act),
        _opt_ptr(y_ov),
        _opt_ptr(y_vv),
        None,
        None,
        None,
        None,
        _opt_ptr(m_v_lo),
        _opt_ptr(m_v_hi),
        _opt_ptr(m_k_aux),
        _opt_ptr(l_j_aux),
        _opt_ptr(grad_df_ao),
        _opt_ptr(grad_df_aux),
        _opt_ptr(grad_thc_atoms),
        _ptr(out_e),
    ]
    if fn_v8 is not None:
        call_args.append(_opt_ptr(e_omega))
        call_args.append(_opt_ptr(de_dw))
    rc = fn(*call_args)
    _check_v7(rc, c_lib, "ldft_gto_v8_thc_response_rks" if fn_v8 is not None else "ldft_gto_thc_v7_response_rks")
    if l0_ic is None and need_grad:
        l0_ic = np.zeros((noc, 0), dtype=np.float64)
    base_ret = (
        p0_oo,
        p0_vv,
        l0_ai,
        l0_ic,
        x_oo_act,
        y_ov,
        y_vv,
        m_v_lo,
        m_v_hi,
        m_k_aux,
        l_j_aux,
        grad_df_ao,
        grad_df_aux,
        grad_thc_atoms,
        out_e,
    )
    return base_ret + (e_omega, de_dw) if return_freq_derivs else base_ret


def _v7_pgg_grad_rks(
    fit_j,
    co_full: np.ndarray,
    pts: np.ndarray,
    owner: np.ndarray,
    vol: np.ndarray,
    atoms: np.ndarray,
    ao_atom: np.ndarray,
    aux_atom: np.ndarray,
    radii_a: np.ndarray,
    *,
    omega_lo: float,
    fxc_mode: int,
    pgg_rho_cut: float,
    g_k_aux: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact GPU analytic orbital (nao x nocc) & explicit nuclear (natm x 3) derivatives of Tr[G_K F_x^PGG]."""
    c_lib = _bind_v7_api(_raw_lib())
    fn = getattr(c_lib, "ldft_gto_v7_pgg_grad_rks", None)
    if fn is None:
        raise NotImplementedError(
            "ldft_gto_v7_pgg_grad_rks is not compiled in this libloupdft.so; rebuild with PGG gradient support"
        )
    co_f = np.asfortranarray(co_full, dtype=np.float64)
    p = np.ascontiguousarray(pts, dtype=np.float64)
    ow = np.ascontiguousarray(owner, dtype=np.int32)
    vo = np.ascontiguousarray(vol, dtype=np.float64)
    at = np.ascontiguousarray(atoms, dtype=np.float64)
    aoa = np.ascontiguousarray(ao_atom, dtype=np.int32)
    auxa = np.ascontiguousarray(aux_atom, dtype=np.int32)
    ra = np.ascontiguousarray(radii_a, dtype=np.float64)
    gk = np.ascontiguousarray(0.5 * (g_k_aux + g_k_aux.T), dtype=np.float64)
    natm = int(at.shape[0])
    v_pgg = np.zeros((int(co_f.shape[0]), int(co_f.shape[1])), dtype=np.float64, order="F")
    de_pgg = np.zeros((natm, 3), dtype=np.float64)
    rc = fn(
        fit_j._h,
        _opt_ptr(co_f),
        int(co_f.shape[1]),
        _opt_ptr(p),
        int(p.shape[0]),
        _ptr(ow, "i"),
        _ptr(vo),
        natm,
        _ptr(at),
        _ptr(aoa, "i"),
        _ptr(auxa, "i"),
        _ptr(ra),
        float(omega_lo),
        int(fxc_mode),
        float(pgg_rho_cut),
        _opt_ptr(gk),
        _opt_ptr(v_pgg),
        _ptr(de_pgg),
    )
    _check_v7(rc, c_lib, "ldft_gto_v7_pgg_grad_rks")
    return np.ascontiguousarray(v_pgg), de_pgg


def _get_w_col(fit_j) -> np.ndarray:
    """Return W_col (naux_raw, naux) matching GtoDf::fitting_w() with W_col @ W_col.T == J_2c^{-1}."""
    if getattr(fit_j, "_wfit", None) is not None:
        return np.ascontiguousarray(fit_j._wfit.T, dtype=np.float64)
    import scipy.linalg

    lo = fit_j._aux_cholesky
    w_row = scipy.linalg.solve_triangular(lo, np.eye(lo.shape[0], dtype=np.float64), lower=True)
    return np.ascontiguousarray(w_row.T, dtype=np.float64)


def _contract_int2c_ip1(auxmol, aux_atom: np.ndarray, natm: int, omega: float, mat_sym: np.ndarray, scale: float):
    """Exact nuclear derivative of scale * Tr[mat_sym @ V_2c(omega)] (natm, 3) via libcint int2c2e_ip1.

    By libcint convention, int2c2e_ip1[d, P, Q] = <nabla_d chi_P | v_omega | chi_Q> = -d/dR_{P,d} (P|v_omega|Q).
    For symmetric mat_sym, d/dR_{A,d} (scale * Tr[mat_sym @ V_2c]) = -2 * scale * sum_{P in A, Q} mat_sym[P,Q] ip1[d,P,Q].
    """
    if scale == 0.0 or not np.any(mat_sym):
        return np.zeros((natm, 3), dtype=np.float64)
    if omega > 0.0:
        with auxmol.with_range_coulomb(float(omega)):
            ip1 = auxmol.intor("int2c2e_ip1")
    else:
        ip1 = auxmol.intor("int2c2e_ip1")
    ms = 0.5 * (mat_sym + mat_sym.T)
    f_aux = (-2.0 * float(scale)) * np.einsum("pq,dpq->pd", ms, ip1, optimize=True)
    out = np.zeros((natm, 3), dtype=np.float64)
    np.add.at(out, aux_atom, f_aux)
    return out


def _analytic_quad_endpoint_derivs(
    nomega: int,
    dmin: float,
    dmax: float,
    e_omega: np.ndarray,
    de_dw: np.ndarray,
) -> tuple[float, float]:
    """Exact O(1) (< 0.2 ms) chain-rule derivatives (dE/d(dmin), dE/d(dmax)) for imaginary_freq_quadrature.

    Uses exact per-node (e(w_m), de(w_m)/dw_m) returned by ldft_gto_v8_*_response combined with 4-point
    central finite differences of the scalar elliptic grid (omegas, weights) wrt (dmin, dmax) (~1e-13 exact),
    eliminating 4x full _v7_corr_rks rebuilds (~131 s on Caffeine/pcSseg-1).
    """
    _, wt0 = imaginary_freq_quadrature(nomega, dmin, dmax)

    def _grid_derivs(step: float, vary_min: bool) -> tuple[np.ndarray, np.ndarray]:
        def _g(h: float):
            return (
                imaginary_freq_quadrature(nomega, dmin + h, dmax)
                if vary_min
                else imaginary_freq_quadrature(nomega, dmin, dmax + h)
            )

        o_p1, w_p1 = _g(+step)
        o_m1, w_m1 = _g(-step)
        o_p2, w_p2 = _g(+2.0 * step)
        o_m2, w_m2 = _g(-2.0 * step)
        do = (-o_p2 + 8.0 * o_p1 - 8.0 * o_m1 + o_m2) / (12.0 * step)
        dw = (-w_p2 + 8.0 * w_p1 - 8.0 * w_m1 + w_m2) / (12.0 * step)
        return do, dw

    do_lo, dw_lo = _grid_derivs(1.0e-4 * dmin, True)
    do_hi, dw_hi = _grid_derivs(1.0e-4 * dmax, False)
    inv_2pi = 1.0 / (2.0 * np.pi)
    a_min = float(np.dot(dw_lo, e_omega) + np.dot(wt0 * do_lo, de_dw)) * inv_2pi
    a_max = float(np.dot(dw_hi, e_omega) + np.dot(wt0 * do_hi, de_dw)) * inv_2pi
    return a_min, a_max


def _quad_endpoint_derivs_rks(
    tx,
    co_full,
    ncore,
    cv,
    eo_act,
    ev,
    dmin,
    dmax,
    *,
    do_dyson: bool,
    do_mros_ring: bool,
    ralda_mode: int,
    b0_ia: np.ndarray | None = None,
    thc_j: ThcFit | None = None,
):
    """Exact scalar chain-rule derivatives (dE/d(dmin), dE/d(dmax)) for adaptive frequency grid.

    Covers LR-Dyson (when `do_dyson=True`) and MR-OS-Ring (when `do_mros_ring=True`), both of which
    integrate over `(omegas, weights) = imaginary_freq_quadrature(nomega, dmin, dmax)`.
    """
    h_lo = 1.0e-3 * dmin
    h_hi = 1.0e-3 * dmax
    mr_mode_q = str(getattr(tx, "mr_mode", "diff")).lower()
    corr_omega_hi = float(getattr(tx, "_corr_omega_hi", tx.omega_hi))
    corr_sigma2 = (
        float(getattr(tx, "mr_beta", getattr(tx, "_corr_sigma2", 1.0)))
        if mr_mode_q == "log_rpa"
        else float(getattr(tx, "_corr_sigma2", tx.sigma2))
    )
    corr_mr_weight = float(getattr(tx, "_corr_mr_weight", tx.c_mr_os))
    mr_mode_int = (
        4
        if mr_mode_q == "log_rpa"
        else (3 if mr_mode_q == "ring_diff" else int(getattr(tx, "_v72_mr_mode_int", 0)))
    )
    use_fast_corr = (not do_dyson) or (tx.fxc_mode == -1) or (ralda_mode == 2)

    def _eval(lo, hi):
        om, wt = imaginary_freq_quadrature(tx.nomega, lo, hi)
        if thc_j is not None:
            if use_fast_corr:
                res = _thc_v7_corr_rks(
                    tx.fit_j,
                    thc_j,
                    co_full,
                    ncore,
                    cv,
                    eo_act,
                    ev,
                    tx._dyson_pts,
                    tx.omega_lo,
                    corr_omega_hi if do_mros_ring else 0.0,
                    corr_sigma2,
                    om,
                    wt,
                    ozaki_slices=0,
                    fxc_mode=tx.fxc_mode if do_dyson else -1,
                    pgg_rho_cut=tx.pgg_rho_cut,
                    mr_mode_int=mr_mode_int if do_mros_ring else 0,
                    mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros_ring else 0.0,
                )
                e_val = float(res["ec_dyson"]) if do_dyson else 0.0
                if do_mros_ring:
                    e_val += corr_mr_weight * float(res["ec_mr_os"])
                return e_val
            *_, out_e = _thc_v7_response_grad_rks(
                tx.fit_j,
                thc_j,
                co_full,
                ncore,
                cv,
                eo_act,
                ev,
                tx._dyson_pts,
                om,
                wt,
                omega_lo=tx.omega_lo,
                omega_hi=corr_omega_hi if do_mros_ring else 0.0,
                c_mr_os=corr_mr_weight if do_mros_ring else 0.0,
                sigma2=corr_sigma2,
                fxc_mode=tx.fxc_mode,
                pgg_rho_cut=tx.pgg_rho_cut,
                ralda_mode=ralda_mode,
                include_dyson=do_dyson,
                include_mros=do_mros_ring,
                ozaki_slices=0,
                mr_mode_int=mr_mode_int if do_mros_ring else 0,
                mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros_ring else 0.0,
                need_grad=False,
            )
            e_val = float(out_e[0]) if do_dyson else 0.0
            if do_mros_ring:
                e_val += corr_mr_weight * float(out_e[1])
            return e_val
        if use_fast_corr:
            res = _v7_corr_rks(
                tx.fit_j,
                co_full,
                ncore,
                cv,
                eo_act,
                ev,
                tx._dyson_pts,
                tx.omega_lo,
                corr_omega_hi if do_mros_ring else 0.0,
                corr_sigma2,
                om,
                wt,
                ozaki_slices=0,
                fxc_mode=tx.fxc_mode if do_dyson else -1,
                pgg_rho_cut=tx.pgg_rho_cut,
                mr_mode_int=mr_mode_int if do_mros_ring else 0,
                mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros_ring else 0.0,
            )
            e_val = float(res["ec_dyson"]) if do_dyson else 0.0
            if do_mros_ring:
                e_val += corr_mr_weight * float(res["ec_mr_os"])
            return e_val
        b0 = b0_ia if b0_ia is not None else tx.fit_j.mo_tensor(co_full[:, ncore:], cv).transpose(2, 0, 1).copy()
        _, _, _, _, _, _, out_e = _v7_nmr_response_grad_rks(
            tx.fit_j,
            co_full,
            ncore,
            cv,
            eo_act,
            ev,
            b0,
            tx._dyson_pts,
            om,
            wt,
            omega_lo=tx.omega_lo,
            omega_hi=corr_omega_hi if do_mros_ring else 0.0,
            c_mr_os=corr_mr_weight if do_mros_ring else 0.0,
            sigma2=corr_sigma2,
            fxc_mode=tx.fxc_mode,
            pgg_rho_cut=tx.pgg_rho_cut,
            ralda_mode=ralda_mode,
            include_dyson=do_dyson,
            include_mros=do_mros_ring,
            ozaki_slices=0,
            mr_mode_int=mr_mode_int if do_mros_ring else 0,
            mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros_ring else 0.0,
        )
        e_val = float(out_e[0]) if do_dyson else 0.0
        if do_mros_ring:
            e_val += corr_mr_weight * float(out_e[1])
        return e_val

    return (
        (_eval(dmin + h_lo, dmax) - _eval(dmin - h_lo, dmax)) / (2.0 * h_lo),
        (_eval(dmin, dmax + h_hi) - _eval(dmin, dmax - h_hi)) / (2.0 * h_hi),
    )


def nuc_grad_scf(tx, *, timings: dict | None = None, return_mm: bool = False):
    """Tier-1 exact analytic GPU nuclear gradient (natm, 3) Ha/Bohr of TenXCV7 GKS-SCF energy (RKS and UKS)."""
    _validate_v7_grad(tx)
    mol = tx.mol
    nao = mol.nao
    ao_atom = _atom_of(mol)
    aux_j_atom = _atom_of(tx.auxmol_j)
    aux_x_atom = _atom_of(tx.auxmol_x)
    a_sr = tx._k_j_scale
    w_klr = 1.0 - a_sr
    xc_omega_hi = float(getattr(tx, "_xc_omega_hi", tx.omega_hi))
    xc_c_mr_os = float(getattr(tx, "_xc_c_mr_os", tx.c_mr_os))

    t0 = time.perf_counter()
    tx._use_grid(tx._scf_grids)
    tx.fit_j.set_k_single(False)
    tx.fit_x.set_k_single(False)
    tx.fit_j.set_xc_mode(0)
    if hasattr(tx, "_sync_v72_xc"):
        tx._sync_v72_xc(tx.fit_j)
    g = tx._scf_grids
    coords = mol.atom_coords()
    radii = becke_radii_table(g)

    if tx.unrestricted:
        na, nb = mol.nelec
        ca_all, cb_all = tx.mo_coeff
        ea_all, eb_all = tx.mo_energy
        ca = np.asarray(ca_all[:, :na], dtype=np.float64) if na > 0 else np.zeros((nao, 0), dtype=np.float64)
        cb = np.asarray(cb_all[:, :nb], dtype=np.float64) if nb > 0 else np.zeros((nao, 0), dtype=np.float64)
        dma = ca @ ca.T if na > 0 else np.zeros((nao, nao), dtype=np.float64)
        dmb = cb @ cb.T if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
        dm = dma + dmb
        dme = np.zeros((nao, nao), dtype=np.float64)
        if na > 0:
            dme += (ca * ea_all[:na]) @ ca.T
        if nb > 0:
            dme += (cb * eb_all[:nb]) @ cb.T

        de = _one_electron_and_nuc_grad(mol, dm, dme)
        t1 = time.perf_counter()

        ho, ha = tx.fit_j.grad_jk_uks(ca, cb, a_sr, dm_tot=dm, j_scale=1.0)
        np.add.at(de, ao_atom, ho)
        np.add.at(de, aux_j_atom, ha)
        if w_klr != 0.0:
            ho, ha = tx.fit_x.grad_jk_uks(ca, cb, w_klr, dm_tot=None, j_scale=0.0)
            np.add.at(de, ao_atom, ho)
            np.add.at(de, aux_x_atom, ha)
        t2 = time.perf_counter()

        _, gxc = _xc_grad_v7_uks(
            tx.fit_j,
            ca,
            cb,
            x_scale=1.0 - tx.a_sr,
            c_scale=1.0,
            omega_x=tx.omega_x,
            omega_lo=tx.omega_lo,
            omega_hi=xc_omega_hi,
            c_mr_os=xc_c_mr_os,
            atoms=coords,
            ao_atom=ao_atom,
            owner=g.atm_idx,
            vol=g.quadrature_weights,
            radii_a=radii,
        )
        de += gxc
        t3 = time.perf_counter()
    else:
        nocc = mol.nelectron // 2
        c = np.asarray(tx.mo_coeff, dtype=np.float64)
        e = np.asarray(tx.mo_energy, dtype=np.float64)
        co = c[:, :nocc]
        x = np.sqrt(2.0) * co
        dm = x @ x.T
        dme = (co * (2.0 * e[:nocc])) @ co.T

        de = _one_electron_and_nuc_grad(mol, dm, dme)
        t1 = time.perf_counter()

        ho, ha = tx.fit_j.grad_jk(x, a_sr, j_scale=1.0)
        np.add.at(de, ao_atom, ho)
        np.add.at(de, aux_j_atom, ha)
        if w_klr != 0.0:
            ho, ha = tx.fit_x.grad_jk(x, w_klr, j_scale=0.0)
            np.add.at(de, ao_atom, ho)
            np.add.at(de, aux_x_atom, ha)
        t2 = time.perf_counter()

        _, gxc = _xc_grad_v7_rks(
            tx.fit_j,
            x,
            x_scale=1.0 - tx.a_sr,
            c_scale=1.0,
            omega_x=tx.omega_x,
            omega_lo=tx.omega_lo,
            omega_hi=xc_omega_hi,
            c_mr_os=xc_c_mr_os,
            atoms=coords,
            ao_atom=ao_atom,
            owner=g.atm_idx,
            vol=g.quadrature_weights,
            radii_a=radii,
        )
        de += gxc
        t3 = time.perf_counter()

    g_mm = None
    if getattr(tx, "solvent", None) is not None:
        ts = time.perf_counter()
        g_qm_s, _ = tx.solvent.grad(tx)
        de = de + g_qm_s
        if timings is not None:
            timings["grad_solvent"] = time.perf_counter() - ts
    if getattr(tx, "embedding", None) is not None:
        te = time.perf_counter()
        g_qm_e, g_mm = tx.embedding.grad(tx)
        de = de + g_qm_e
        if timings is not None:
            timings["grad_embedding"] = time.perf_counter() - te

    tx.fit_j.set_v72_xc(0.0, 0.0, 0)
    if timings is not None:
        timings.update(grad_1e=t1 - t0, grad_jk=t2 - t1, grad_xc=t3 - t2, grad=time.perf_counter() - t0)
    if return_mm:
        return de, g_mm
    return de


def nuc_grad_correlated(
    tx,
    *,
    include_dyson: bool = True,
    include_mros: bool = True,
    ralda_mode: int = 2,
    use_thc: bool | None = None,
    thc_grid_level: int | None = None,
    tol: float = 1e-9,
    max_cycle: int = 80,
    timings: dict | None = None,
    return_parts: bool = False,
    return_mm: bool = False,
    verbose: bool = False,
    chunk_virt: int = 128,
):
    """Tier-2 native GPU analytic nuclear gradient (natm, 3) Ha/Bohr of closed-shell RKS TenXC v7.

    Exact to <= 1e-7 Ha/Bohr vs central finite differences for:
      - Flagship `Iso-PGG` (`fxc_mode='iso_pgg'`) and `Full-PGG` (`fxc_mode='full_pgg'`) with `ralda_mode=2`,
        including full explicit dF_x^PGG/dR (AO/aux/grid/Becke/iso-orbital) and dF_x^PGG/dD Z-vector response;
      - LR-dRPA (`fxc_mode='drpa'`), OS-MP2_diff (`mr_mode='diff'`), and MR-OS-Ring (`mr_mode='ring'`);
      - Both exact dense RI (`use_thc=False`) and smooth C^inf AO-LS-THC (`use_thc=True`,
        Song & Martinez, JCP 147, 161723 (2017)).
    Legacy 1-point UEG modes (`iso_pgg_ueg`, `iso_pgg_ueg_cs1`) emit a warning for omitted 1-pt UEG kernel derivs.
    """
    _validate_v7_grad(tx)
    if tx.unrestricted:
        if int(getattr(tx, "sosex_mode", 0)) != 0:
            raise NotImplementedError(
                "Analytic nuclear gradients for UKS TenXCV7 with unpaired_sosex='vh_res_w2' are not yet implemented; "
                "failing closed to preserve conservative PES (never omit dE_sosex/dR)."
            )
        raise NotImplementedError(
            "Tier-2 correlated analytic nuclear gradient for TenXCV7 currently supports closed-shell RKS; "
            "use nuc_grad_scf() for UKS"
        )
    run_thc = bool(getattr(tx, "used_thc", False)) if use_thc is None else bool(use_thc)

    t_all = time.perf_counter()
    mol = tx.mol
    nao = mol.nao
    ao_atom = _atom_of(mol)
    aux_j_atom = _atom_of(tx.auxmol_j)
    aux_x_atom = _atom_of(tx.auxmol_x)

    c = np.asarray(tx.mo_coeff, dtype=np.float64)
    e = np.asarray(tx.mo_energy, dtype=np.float64)
    nocc = mol.nelectron // 2
    nv = nao - nocc
    ncore = num_core_orbitals(mol) if tx.frozen_core else 0
    ncore = min(ncore, max(0, nocc - 1))
    noc = nocc - ncore

    mr_mode = str(getattr(tx, "mr_mode", "diff")).lower()
    xc_omega_hi = float(getattr(tx, "_xc_omega_hi", tx.omega_hi))
    xc_c_mr_os = float(getattr(tx, "_xc_c_mr_os", tx.c_mr_os))
    corr_omega_hi = float(getattr(tx, "_corr_omega_hi", tx.omega_hi))
    if mr_mode == "log_rpa":
        if hasattr(tx, "_validate_mr_beta_consistency"):
            tx._validate_mr_beta_consistency()
        corr_sigma2 = float(getattr(tx, "mr_beta", getattr(tx, "_corr_sigma2", 1.0)))
        if not (corr_sigma2 > 0.0):
            raise ValueError(f"TenXCV7 mr_mode='log_rpa' requires mr_beta > 0, got {corr_sigma2!r}")
    else:
        corr_sigma2 = float(getattr(tx, "_corr_sigma2", tx.sigma2))
    corr_mr_weight = float(getattr(tx, "_corr_mr_weight", tx.c_mr_os))

    do_dyson = bool(include_dyson)
    do_mros = bool(include_mros) and (corr_mr_weight != 0.0) and (corr_omega_hi > 0.0)
    do_mros_ring = do_mros and (mr_mode in ("ring", "ring_diff", "log_rpa"))
    mr_mode_int = (
        4
        if mr_mode == "log_rpa"
        else (3 if mr_mode == "ring_diff" else int(getattr(tx, "_v72_mr_mode_int", 0)))
    )
    if (not do_dyson and not do_mros) or noc <= 0 or nv <= 0:
        g = nuc_grad_scf(tx, timings=timings)
        return (g, {"g_scf": g, "g_corr": np.zeros_like(g)}) if return_parts else g

    if do_dyson and tx.fxc_mode not in (-1, 0, 1):
        warnings.warn(
            "TenXCV7 nuc_grad_correlated omits the explicit nuclear/density derivatives of legacy 1-pt LR-UEG "
            "kernels (iso_pgg_ueg / iso_pgg_ueg_cs1); use fxc_mode in ('iso_pgg', 'full_pgg', 'drpa') for exact gradients.",
            RuntimeWarning,
            stacklevel=2,
        )

    fit_j = tx.fit_j
    fit_x = tx.fit_x
    tx._use_grid(tx._scf_grids)
    fit_j.set_k_single(False)
    fit_x.set_k_single(False)
    fit_j.set_xc_mode(0)
    if hasattr(tx, "_sync_v72_xc"):
        tx._sync_v72_xc(fit_j)

    co = c[:, :nocc]
    cv = c[:, nocc:]
    co_act = c[:, ncore:nocc]
    c_core = c[:, :ncore]
    eo = e[:nocc]
    ev = e[nocc:]
    eo_act = e[ncore:nocc]
    e_core = e[:ncore]
    x_rks = np.sqrt(2.0) * co
    dm0 = x_rks @ x_rks.T
    dme_scf = (co * (2.0 * eo)) @ co.T

    a_sr = tx._k_j_scale
    w_klr = 1.0 - a_sr
    xc_omega_hi = float(getattr(tx, "_xc_omega_hi", tx.omega_hi))
    xc_c_mr_os = float(getattr(tx, "_xc_c_mr_os", tx.c_mr_os))

    # ---- Step 1: Single-pass GPU v7 0th-order correlation response + 3c/2c DF (and THC) gradients ----
    t0 = time.perf_counter()
    naux = int(fit_j.naux)

    raw_dmin = float(ev.min() - eo_act.max())
    raw_dmax = float(ev.max() - eo_act.min())
    dmin = max(1e-4, raw_dmin)
    dmax = max(dmin + 1.0, raw_dmax)
    omegas, weights = imaginary_freq_quadrature(tx.nomega, dmin, dmax)

    def _apply_quad_endpoints(a_min_val, a_max_val):
        deg_tol = 1e-4
        homo_mask = np.abs(eo_act - float(eo_act.max())) < deg_tol
        core_mask = np.abs(eo_act - float(eo_act.min())) < deg_tol
        lumo_mask = np.abs(ev - float(ev.min())) < deg_tol
        topv_mask = np.abs(ev - float(ev.max())) < deg_tol
        # Apply chain rule symmetrically over degenerate subspaces when endpoints are unclamped.
        if raw_dmin > 1e-4:
            if abs(a_min_val) > 1e-14:
                for idx_v in np.where(lumo_mask)[0]:
                    p0_vv[idx_v, idx_v] += a_min_val / float(np.sum(lumo_mask))
                for idx_o in np.where(homo_mask)[0]:
                    p0_oo[idx_o, idx_o] -= a_min_val / float(np.sum(homo_mask))
            if raw_dmax <= dmin + 1.0 and abs(a_max_val) > 1e-14:
                for idx_v in np.where(lumo_mask)[0]:
                    p0_vv[idx_v, idx_v] += a_max_val / float(np.sum(lumo_mask))
                for idx_o in np.where(homo_mask)[0]:
                    p0_oo[idx_o, idx_o] -= a_max_val / float(np.sum(homo_mask))
        if raw_dmax > dmin + 1.0 and abs(a_max_val) > 1e-14:
            for idx_v in np.where(topv_mask)[0]:
                p0_vv[idx_v, idx_v] += a_max_val / float(np.sum(topv_mask))
            for idx_o in np.where(core_mask)[0]:
                p0_oo[idx_o, idx_o] -= a_max_val / float(np.sum(core_mask))

    if run_thc:
        thc_coords, thc_weights, thc_owner, thc_vol = build_thc_grid_with_meta(mol, level=thc_grid_level)
        with ThcFit(fit_j, thc_coords, thc_weights) as thc_j:
            (
                p0_oo,
                p0_vv,
                l0_ai,
                l0_ic,
                x_oo_act,
                y_ov,
                y_vv,
                m_v_lo,
                m_v_hi,
                m_k_aux,
                bg_sym,
                ho,
                ha,
                grad_thc_atoms,
                _,
                e_omega,
                de_dw,
            ) = _thc_v7_response_grad_rks(
                fit_j,
                thc_j,
                co,
                ncore,
                cv,
                eo_act,
                ev,
                tx._dyson_pts,
                omegas,
                weights,
                omega_lo=tx.omega_lo,
                omega_hi=corr_omega_hi,
                c_mr_os=corr_mr_weight if do_mros else 0.0,
                sigma2=corr_sigma2,
                fxc_mode=tx.fxc_mode,
                pgg_rho_cut=tx.pgg_rho_cut,
                ralda_mode=int(ralda_mode),
                include_dyson=do_dyson,
                include_mros=do_mros,
                ozaki_slices=0,
                mr_mode_int=mr_mode_int,
                mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros else 0.0,
                thc_owner=thc_owner,
                thc_vol=thc_vol,
                atoms=mol.atom_coords(),
                ao_atom=ao_atom,
                need_grad=True,
                return_freq_derivs=True,
            )
            if do_dyson or do_mros_ring:
                if e_omega is not None and de_dw is not None:
                    a_min, a_max = _analytic_quad_endpoint_derivs(tx.nomega, dmin, dmax, e_omega, de_dw)
                else:
                    a_min, a_max = _quad_endpoint_derivs_rks(
                        tx,
                        co,
                        ncore,
                        cv,
                        eo_act,
                        ev,
                        dmin,
                        dmax,
                        do_dyson=do_dyson,
                        do_mros_ring=do_mros_ring,
                        ralda_mode=int(ralda_mode),
                        thc_j=thc_j,
                    )
                _apply_quad_endpoints(a_min, a_max)
        de_corr_df = np.array(grad_thc_atoms, dtype=np.float64, copy=True)
        np.add.at(de_corr_df, ao_atom, ho)
        np.add.at(de_corr_df, aux_j_atom, ha)
    else:
        b0_ia = fit_j.mo_tensor(co_act, cv).transpose(2, 0, 1).copy()
        p0_oo, p0_vv, gam0, m_v_lo, m_v_hi, m_k_aux, _, e_omega, de_dw = _v7_nmr_response_grad_rks(
            fit_j,
            co,
            ncore,
            cv,
            eo_act,
            ev,
            b0_ia,
            tx._dyson_pts,
            omegas,
            weights,
            omega_lo=tx.omega_lo,
            omega_hi=corr_omega_hi,
            c_mr_os=corr_mr_weight if do_mros else 0.0,
            sigma2=corr_sigma2,
            fxc_mode=tx.fxc_mode,
            pgg_rho_cut=tx.pgg_rho_cut,
            ralda_mode=int(ralda_mode),
            include_dyson=do_dyson,
            include_mros=do_mros,
            ozaki_slices=0,
            mr_mode_int=mr_mode_int if do_mros else 0,
            mr_eta=float(getattr(tx, "mr_eta", 0.0)) if do_mros else 0.0,
            return_freq_derivs=True,
        )
        if do_dyson or do_mros_ring:
            if e_omega is not None and de_dw is not None:
                a_min, a_max = _analytic_quad_endpoint_derivs(tx.nomega, dmin, dmax, e_omega, de_dw)
            else:
                a_min, a_max = _quad_endpoint_derivs_rks(
                    tx,
                    co,
                    ncore,
                    cv,
                    eo_act,
                    ev,
                    dmin,
                    dmax,
                    do_dyson=do_dyson,
                    do_mros_ring=do_mros_ring,
                    ralda_mode=int(ralda_mode),
                    b0_ia=b0_ia,
                )
            _apply_quad_endpoints(a_min, a_max)

        l0_ai = np.zeros((nv, nocc), dtype=np.float64)
        l0_ic = np.zeros((noc, ncore), dtype=np.float64)
        x_oo_act = np.zeros((noc, noc), dtype=np.float64)
        y_ov = np.zeros((nocc, nv), dtype=np.float64)
        y_vv = np.zeros((nv, nv), dtype=np.float64)
        _accum_fit_lagrangian_spin(
            fit_j, co, co_act, c_core, cv, b0_ia, gam0, l0_ai, l0_ic, x_oo_act, y_ov, y_vv, chunk_virt=chunk_virt
        )

        # Non-separable 3-center + half of J_2c 2-center derivative on GPU
        de_corr_df = np.zeros((mol.natm, 3), dtype=np.float64)
        ho, ha = fit_j.grad_corr(co_act, cv, b0_ia, gam0)
        np.add.at(de_corr_df, ao_atom, ho)
        np.add.at(de_corr_df, aux_j_atom, ha)

        b_mat = b0_ia.reshape(naux, noc * nv)
        g_mat = gam0.reshape(naux, noc * nv)
        bg_sym = b_mat @ g_mat.T
        bg_sym = bg_sym + bg_sym.T
        del b0_ia, gam0

    # Exact explicit dF_x^PGG/dR and orbital/density dF_x^PGG/dC_o for flagship Iso-PGG / Full-PGG (nocc >= 2)
    v_pgg = np.zeros((nao, nocc), dtype=np.float64)
    de_pgg = np.zeros((mol.natm, 3), dtype=np.float64)
    if do_dyson and tx.fxc_mode in (0, 1) and nocc >= 2 and np.any(m_k_aux):
        dg = getattr(tx, "_dyson_grids", None)
        if dg is None:
            from .tenxc_v7 import _build_pyscf_grids

            dg = _build_pyscf_grids(mol, tx.dyson_grid_level)
        v_pgg, de_pgg = _v7_pgg_grad_rks(
            fit_j,
            co,
            tx._dyson_pts,
            dg.atm_idx,
            dg.quadrature_weights,
            mol.atom_coords(),
            ao_atom,
            aux_j_atom,
            becke_radii_table(dg),
            omega_lo=float(tx.omega_lo),
            fxc_mode=int(tx.fxc_mode),
            pgg_rho_cut=float(tx.pgg_rho_cut),
            g_k_aux=m_k_aux,
        )
        l0_ai += 0.5 * (cv.T @ v_pgg)

    # CRITICAL J-metric 2-center auxiliary derivative:
    # V_aux(omega) = W_col^T V_2c(omega) W_col carries a second J_2c^{-1} = W_col W_col^T factor.
    # fit_j.grad_corr / grad_corr_thc includes -1/2 Tr[L_j dJ_2c] with L_j = W_col bg_sym W_col^T;
    # the exact remaining 2-center derivative is:
    #   de_2c = -1/2 Tr[L_j dJ_2c] + Tr[(W_col m_v_hi W_col^T) dV_2c(omega_hi)] + Tr[(W_col m_v_lo W_col^T) dV_2c(omega_lo)].
    w_col = _get_w_col(fit_j)
    l_j_raw = w_col @ bg_sym @ w_col.T

    de_2c = _contract_int2c_ip1(tx.auxmol_j, aux_j_atom, mol.natm, 0.0, l_j_raw, scale=-0.5)
    if do_mros and corr_omega_hi > 0.0 and corr_omega_hi < 1e5 and np.any(m_v_hi):
        a_hi_raw = w_col @ (0.5 * (m_v_hi + m_v_hi.T)) @ w_col.T
        de_2c += _contract_int2c_ip1(tx.auxmol_j, aux_j_atom, mol.natm, corr_omega_hi, a_hi_raw, scale=1.0)
    if float(tx.omega_lo) < 1e5 and np.any(m_v_lo):
        a_lo_raw = w_col @ (0.5 * (m_v_lo + m_v_lo.T)) @ w_col.T
        de_2c += _contract_int2c_ip1(tx.auxmol_j, aux_j_atom, mol.natm, tx.omega_lo, a_lo_raw, scale=1.0)

    t1 = time.perf_counter()

    # ---- Step 2: Real-symmetric Z-vector CPHF using GPU ldft_gto_fxc_apply_v7 ----
    z0_ca = -l0_ic / (eo_act[:, None] - e_core[None, :]) if (ncore > 0 and noc > 0) else np.zeros((noc, 0))
    d_unrel = co_act @ p0_oo @ co_act.T + cv @ p0_vv @ cv.T
    if ncore > 0 and noc > 0:
        d_ca = co_act @ z0_ca @ c_core.T
        d_unrel = d_unrel + d_ca + d_ca.T
    d_unrel = 0.5 * (d_unrel + d_unrel.T)

    fit_j.fxc_set_ref(x_rks)

    def fxc_apply_sym(mat):
        norm = float(np.linalg.norm(mat))
        if norm < 1e-18:
            return np.zeros_like(mat)
        h = 1.0e-6 / norm
        return _fxc_apply_v7_rks(
            fit_j,
            x_scale=1.0 - tx.a_sr,
            c_scale=1.0,
            omega_x=tx.omega_x,
            omega_lo=tx.omega_lo,
            omega_hi=xc_omega_hi,
            c_mr_os=xc_c_mr_os,
            dm_delta=mat,
            h=h,
        )

    def fxc_apply_ov_right(z_mat, cx):
        norm = float(np.linalg.norm(z_mat))
        if norm < 1e-18:
            return np.zeros((nao, nocc), dtype=np.float64)
        h = 1.0e-6 / norm
        return _fxc_apply_v7_rks(
            fit_j,
            x_scale=1.0 - tx.a_sr,
            c_scale=1.0,
            omega_x=tx.omega_x,
            omega_lo=tx.omega_lo,
            omega_hi=xc_omega_hi,
            c_mr_os=xc_c_mr_os,
            dx=cx,
            dy=co,
            h=h,
            proj_right=True,
        )

    k_fits = []
    if a_sr != 0.0:
        use_r = tx._can_use_k_right(fit_j, nocc)
        if use_r:
            fit_j.set_k_right(co)
        k_fits.append((fit_j, a_sr, use_r))
    if w_klr != 0.0:
        use_r = tx._can_use_k_right(fit_x, nocc)
        if use_r:
            fit_x.set_k_right(co)
        k_fits.append((fit_x, w_klr, use_r))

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
    dm0_norm = max(float(np.linalg.norm(dm0)), 1.0)
    polar_fd_rel = 1.0e-3
    v_solv_0 = None
    v_emb_0 = None
    if solvent is not None:
        _, v_s0 = solvent.energy_vmat(dm0, is_final=True)
        v_solv_0 = np.asarray(v_s0, dtype=np.float64)
    if embedding is not None:
        _, v_e0 = embedding.energy_vmat(dm0, is_final=True)
        v_emb_0 = np.asarray(v_e0, dtype=np.float64)

    def env_apply_sym(mat):
        if not has_env_resp:
            return 0.0
        norm = float(np.linalg.norm(mat))
        if norm < 1e-18:
            return np.zeros_like(mat)
        out = np.zeros_like(mat)
        if solvent is not None:
            s = dm0_norm / norm
            _, vp = solvent.energy_vmat(dm0 + s * mat, is_final=False)
            out += (np.asarray(vp, dtype=np.float64) - v_solv_0) / s
        if emb_has_pe:
            s = dm0_norm / norm
            _, vp = embedding.energy_vmat(dm0 + s * mat, is_final=False)
            out += (np.asarray(vp, dtype=np.float64) - v_emb_0) / s
        elif emb_has_polarizer:
            h = polar_fd_rel * dm0_norm / norm
            _, vp = embedding.energy_vmat(dm0 + h * mat, is_final=False)
            _, vm = embedding.energy_vmat(dm0 - h * mat, is_final=False)
            out += (np.asarray(vp, dtype=np.float64) - np.asarray(vm, dtype=np.float64)) / (2.0 * h)
        return 0.5 * (out + out.T)

    k0_unrel = np.zeros((nao, nao), dtype=np.float64)
    if a_sr != 0.0:
        k0_unrel -= 0.5 * a_sr * _k_sym_dense(fit_j, d_unrel)
    if w_klr != 0.0:
        k0_unrel -= 0.5 * w_klr * _k_sym_dense(fit_x, d_unrel)
    a0_unrel = fit_j.get_j(d_unrel) + fxc_apply_sym(d_unrel) + env_apply_sym(d_unrel) + k0_unrel
    a0_unrel = 0.5 * (a0_unrel + a0_unrel.T)

    de_vo = ev[:, None] - eo[None, :]
    rhs_z0 = -(l0_ai + 2.0 * (cv.T @ a0_unrel @ co))

    def apply_z0(z_mat):
        cx = cv @ z_mat
        dm_z = cx @ co.T
        dm_z = dm_z + dm_z.T
        h_z_co = fit_j.get_j(dm_z) @ co + fxc_apply_ov_right(z_mat, cx)
        if has_env_resp:
            h_z_co = h_z_co + env_apply_sym(dm_z) @ co
        for fk, wk, use_r in k_fits:
            kz = fk.get_k_right([cx], anti=False)[0] if use_r else tx._get_k_factors_chunked(fk, cx, co)
            h_z_co -= 0.5 * wk * ((kz + kz.T) @ co)
        return de_vo * z_mat + 2.0 * (cv.T @ h_z_co)

    z0, it_z0 = _pcg_single(apply_z0, rhs_z0, de_vo, tol, max_cycle, verbose=verbose)
    cx_z0 = cv @ z0
    d_z0 = cx_z0 @ co.T
    d_corr = 0.5 * ((d_unrel + d_z0 + d_z0.T) + (d_unrel + d_z0 + d_z0.T).T)

    k0_tot = k0_unrel.copy()
    for fk, wk, use_r in k_fits:
        kz0 = fk.get_k_right([cx_z0], anti=False)[0] if use_r else tx._get_k_factors_chunked(fk, cx_z0, co)
        k0_tot -= 0.5 * wk * (kz0 + kz0.T)
    a0_tot = fit_j.get_j(d_corr) + fxc_apply_sym(d_corr) + env_apply_sym(d_corr) + k0_tot
    a0_tot = 0.5 * (a0_tot + a0_tot.T)
    t2 = time.perf_counter()

    # ---- Step 3: Exact 6-block energy-weighted Lagrangian W_corr ----
    w_mo = np.zeros((nao, nao), dtype=np.float64)
    w_mo[:nocc, :nocc] = 2.0 * (co.T @ a0_tot @ co)
    if np.any(v_pgg):
        cv_pgg_oo = co.T @ v_pgg
        w_mo[:nocc, :nocc] += 0.25 * (cv_pgg_oo + cv_pgg_oo.T)
    if ncore > 0 and noc > 0:
        w_ic = eo_act[:, None] * z0_ca
        w_mo[ncore:nocc, :ncore] += w_ic
        w_mo[:ncore, ncore:nocc] += w_ic.T
    w_mo[ncore:nocc, ncore:nocc] += 0.5 * (eo_act[:, None] + eo_act[None, :]) * p0_oo + 0.5 * (x_oo_act + x_oo_act.T)
    w_ov = eo[:, None] * z0.T + y_ov
    w_mo[:nocc, nocc:] = w_ov
    w_mo[nocc:, :nocc] = w_ov.T
    w_mo[nocc:, nocc:] = 0.5 * (ev[:, None] + ev[None, :]) * p0_vv + 0.5 * (y_vv + y_vv.T)
    w_corr_ao = c @ w_mo @ c.T
    w_corr_ao = 0.5 * (w_corr_ao + w_corr_ao.T)

    # ---- Step 4: Assemble total nuclear gradient ----
    de = _one_electron_and_nuc_grad(mol, dm0 + d_corr, dme_scf + w_corr_ao)
    t3 = time.perf_counter()

    ho_j, ha_j = fit_j.grad_jk(x_rks, a_sr, j_scale=1.0, p_corr=d_corr)
    np.add.at(de, ao_atom, ho_j)
    np.add.at(de, aux_j_atom, ha_j)
    if w_klr != 0.0:
        ho_x, ha_x = fit_x.grad_jk(x_rks, w_klr, j_scale=0.0, p_corr=d_corr)
        np.add.at(de, ao_atom, ho_x)
        np.add.at(de, aux_x_atom, ha_x)
    t4 = time.perf_counter()

    g = tx._scf_grids
    tx._use_grid(g)
    h_xc = 1.0e-6 / max(float(np.linalg.norm(d_corr)), 1.0e-12)
    _, gxc = _xc_grad_relaxed_v7_rks(
        fit_j,
        x_rks,
        d_corr,
        x_scale=1.0 - tx.a_sr,
        c_scale=1.0,
        omega_x=tx.omega_x,
        omega_lo=tx.omega_lo,
        omega_hi=xc_omega_hi,
        c_mr_os=xc_c_mr_os,
        h=h_xc,
        atoms=mol.atom_coords(),
        ao_atom=ao_atom,
        owner=g.atm_idx,
        vol=g.quadrature_weights,
        radii_a=becke_radii_table(g),
    )
    de += gxc + de_corr_df + de_2c + de_pgg
    # Exact relaxed solvent & embedding nuclear gradients:
    # For quadratic E_env[D], dE_env/dR|_{D0} + Tr[D_corr * dV_env/dR|_{D0}] = g(D0) + 0.5*(g(D0+D_corr) - g(D0-D_corr))
    # identically (zero truncation error and zero O(D_corr^2) pollution; SMD g_cds cancels in the difference).
    if solvent is not None:
        g_s0, _ = solvent.grad(tx, dm=dm0)
        g_sp, _ = solvent.grad(tx, dm=dm0 + d_corr)
        g_sm, _ = solvent.grad(tx, dm=dm0 - d_corr)
        de = de + g_s0 + 0.5 * (g_sp - g_sm)
        solvent.energy_vmat(dm0, is_final=True)
    g_mm = None
    if embedding is not None:
        g_e0, g_mm0 = embedding.grad(tx, dm=dm0)
        if emb_has_polarizer:
            dc_norm = float(np.linalg.norm(d_corr))
            if dc_norm > 1e-18:
                hp = polar_fd_rel * dm0_norm / dc_norm
                g_ep, g_mmp = embedding.grad(tx, dm=dm0 + hp * d_corr)
                g_em, g_mmm = embedding.grad(tx, dm=dm0 - hp * d_corr)
                de = de + g_e0 + (g_ep - g_em) / (2.0 * hp)
                g_mm = g_mm0 + (g_mmp - g_mmm) / (2.0 * hp)
            else:
                de = de + g_e0
                g_mm = g_mm0
        else:
            g_ep, g_mmp = embedding.grad(tx, dm=dm0 + d_corr)
            g_em, g_mmm = embedding.grad(tx, dm=dm0 - d_corr)
            de = de + g_e0 + 0.5 * (g_ep - g_em)
            g_mm = g_mm0 + 0.5 * (g_mmp - g_mmm)
        embedding.energy_vmat(dm0, is_final=True)
    fit_j.set_v72_xc(0.0, 0.0, 0)
    t5 = time.perf_counter()

    if timings is not None:
        timings.update(
            corr_density_and_df=t1 - t0,
            zvec_real=t2 - t1,
            zvec_iterations=it_z0,
            grad_1e=t3 - t2,
            grad_jk_sep=t4 - t3,
            grad_xc_relaxed=t5 - t4,
            grad_total=t5 - t_all,
        )
    if return_parts:
        w_vo_res = float(np.max(np.abs((ev[:, None] * z0 + l0_ai + y_ov.T + 2.0 * (cv.T @ a0_tot @ co)) - w_ov.T)))
        parts = dict(
            d_corr=d_corr,
            w_corr_ao=w_corr_ao,
            de_corr_df=de_corr_df,
            de_2c=de_2c,
            de_pgg=de_pgg,
            w_symmetry_err=w_vo_res,
            g_mm=g_mm,
        )
        if return_mm:
            return de, g_mm, parts
        return de, parts
    if return_mm:
        return de, g_mm
    return de
