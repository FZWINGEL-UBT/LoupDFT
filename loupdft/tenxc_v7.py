"""TenXC v7: Three-Range Cusp-Free Universal Density Functional Engine (Rev 2.0).

Physics:
  E_xc^{v7} = E_x^{SR-ITYH-r2SCAN}(omega_x) * (1 - a_sr)
            + a_sr * E_x^{HF} + (1 - a_sr) * E_x^{HF,LR}(omega_x)
            + E_c^{SR-v7}(omega_lo, omega_hi, c_mr_os)
            + c_mr_os * [E_c^{OS-MP2}(omega_hi; sigma^2) - E_c^{OS-MP2}(omega_lo; sigma^2)]
            + E_c^{LR-Dyson}(omega_lo; F_xc = F_x^{PGG} + F_{xc}^{LR-UEG})

All terms are strictly O(N^3)/O(N^4) on GPU with zero O(N^5) contractions, zero E_rSE (SCF uses exact
target exchange a_sr * K + (1 - a_sr) * K^LR(omega_x)), exact 1-electron self-correlation freedom,
exact 2-electron singlet unscreened theorem, and exact UEG PW92 sum rule.

References:
- Iikura, Tsuneda, Yanai & Hirao, J. Chem. Phys. 115, 3540 (2001) (ITYH SR attenuation).
- Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020) (r^2SCAN).
- Petersilka, Gossmann & Gross, Phys. Rev. Lett. 76, 1212 (1996) (PGG exchange kernel).
- Olsen & Thygesen, Phys. Rev. B 86, 081103(R) (2012) (rALDA pole-free kernel floor).
- Shee, Loipersberger, Rettig, Lee & Head-Gordon, JPCL 12, 12084 (2021) (sigma^2-MP2).
- Eshuis, Yarkony & Furche, J. Chem. Phys. 132, 234114 (2010) (RI-dRPA imaginary-frequency integration).
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._lib import lib as _raw_lib
from .gto import DensityFit, ThcFit, _opt_ptr, _ptr
from .tenxc import imaginary_freq_quadrature, num_core_orbitals, prune_auxmol_lr

_GIB = 1 << 30
# Locked sigma^2 value matched by the v7-diff UEG complement in src/operators/xc_sr_v7.hpp (Shee et al., JPCL 12, 12084 (2021)).
V7_DIFF_SIGMA2 = 4.0
_V8_MR_MODE_LEGACY = 0
_V8_MR_MODE_RING_DIFF = 3


@contextlib.contextmanager
def _scoped_env(updates: dict[str, str]):
    """Temporarily set environment variables only when not already set by the caller."""
    applied: list[str] = []
    for key, val in updates.items():
        if os.environ.get(key) is None:
            os.environ[key] = val
            applied.append(key)
    try:
        yield
    finally:
        for key in applied:
            os.environ.pop(key, None)


def _gpu_room_bytes(gpu: int = -1) -> tuple[int, int, int]:
    """Return (free_bytes, total_bytes, room_bytes) on `gpu` matching DensityFit's reserve margin."""
    c_lib = _raw_lib()
    free_gib, total_gib = ctypes.c_double(), ctypes.c_double()
    if c_lib.ldft_gpu_mem_info_on(int(gpu), ctypes.byref(free_gib), ctypes.byref(total_gib)) != 0:
        return 0, 0, 0
    free_b = max(0, int(free_gib.value * _GIB))
    total_b = max(0, int(total_gib.value * _GIB))
    reserve_b = max(_GIB, int(0.1 * total_b))
    room_b = max(0, free_b - reserve_b)
    return free_b, total_b, room_b


def _bind_v7_api(c_lib):
    """Idempotently register ctypes signatures for the TenXC v7 C API (including optional THC/NMR symbols)."""
    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)

    bound = getattr(c_lib, "_ldft_v7_bound_names", None)
    if bound is None:
        bound = set()
        c_lib._ldft_v7_bound_names = bound

    required_sigs = {
        "ldft_gto_vxc_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, dp, ci, dp, dp, dp], ci),
        "ldft_gto_vxc_uks_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, dp, ci, dp, dp, ci, dp, dp, dp, dp], ci),
        "ldft_gto_vxc_giao_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, dp, ci, dp], ci),
        "ldft_gto_vxc_giao_uks_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, ci, dp, ci, dp, dp], ci),
        "ldft_gto_vxc_giao_current_rhs_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, ci, dp, dp], ci),
        "ldft_gto_fxc_apply_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, dp, ci, cd, ci, dp], ci),
        "ldft_gto_fxc_giao_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, cd, dp], ci),
        "ldft_gto_xc_grad_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, ci, ci, dp, ip, ip, dp, dp, dp, dp], ci),
        "ldft_gto_xc_grad_uks_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, ci, dp, ci, ci, dp, ip, ip, dp, dp, dp, dp], ci),
        "ldft_gto_xc_grad_relaxed_v7": ([vp, cd, cd, cd, cd, cd, cd, dp, ci, dp, cd, ci, dp, ip, ip, dp, dp, dp, dp], ci),
        "ldft_gto_xc_grad_relaxed_uks_v7": (
            [vp, cd, cd, cd, cd, cd, cd, dp, ci, dp, ci, dp, dp, cd, ci, dp, ip, ip, dp, dp, dp, dp],
            ci,
        ),
        "ldft_gto_v7_corr": ([vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, dp, dp], ci),
        "ldft_gto_v7_corr_ex": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, dp, dp],
            ci,
        ),
        "ldft_gto_v7_corr_uks": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, dp, dp],
            ci,
        ),
        "ldft_gto_v7_corr_uks_ex": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, dp, dp],
            ci,
        ),
    }
    optional_sigs = {
        "ldft_gto_thc_v7_corr": (
            [vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, dp, dp],
            ci,
        ),
        "ldft_gto_thc_v7_corr_uks": (
            [vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, dp, dp],
            ci,
        ),
        "ldft_gto_v7_nmr_response": (
            [
                vp, dp, ci, ci, dp, ci, dp, dp, dp, dp, dp, dp, dp, ci, dp, dp, ci,
                cd, cd, cd, cd, ci, cd, ci, ci, ci, ci, ci,
                dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ],
            ci,
        ),
        "ldft_gto_set_v8_xc": ([vp, cd, cd, ci], ci),
        "ldft_gto_v8_corr": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_v8_corr_uks": (
            [vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_thc_v8_corr": (
            [vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_thc_v8_corr_uks": (
            [vp, vp, dp, ci, ci, dp, ci, dp, dp, dp, ci, ci, dp, ci, dp, dp, dp, ci, cd, cd, cd, dp, dp, ci, ci, ci, cd, ci, dp, dp],
            ci,
        ),
        "ldft_gto_v8_nmr_response": (
            [
                vp, dp, ci, ci, dp, ci, dp, dp, dp, dp, dp, dp, dp, ci, dp, dp, ci,
                cd, cd, cd, cd, ci, cd, ci, ci, ci, ci, ci, ci,
                dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ],
            ci,
        ),
    }

    for name, (argtypes, restype) in required_sigs.items():
        if name not in bound:
            fn = getattr(c_lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
            bound.add(name)
    for name, (argtypes, restype) in optional_sigs.items():
        if name not in bound:
            fn = getattr(c_lib, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = restype
                bound.add(name)
    c_lib._ldft_v7_api_bound = True
    return c_lib


def _check_v7(rc: int, c_lib, where: str) -> None:
    if rc != 0:
        msg = c_lib.ldft_last_error()
        text = msg.decode("utf-8", errors="replace") if msg else f"error code {rc}"
        raise RuntimeError(f"{where} failed ({rc}): {text}")


def _build_pyscf_grids(mol, level: int):
    """Build and return full PySCF Becke Grids object (preserving atm_idx & quadrature_weights)."""
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = int(level)
    grids.build()
    return grids


def _build_becke_grid(mol, level: int) -> np.ndarray:
    """Build PySCF Becke grid packed as C-contiguous (npoints, 4) float64 [x, y, z, w] (signed weights!)."""
    grids = _build_pyscf_grids(mol, level)
    pts = np.empty((grids.weights.size, 4), dtype=np.float64)
    pts[:, :3] = grids.coords
    pts[:, 3] = grids.weights
    return np.ascontiguousarray(pts, dtype=np.float64)


def _vxc_v7_rks(
    fit: DensityFit,
    x_col: np.ndarray | tuple[np.ndarray, np.ndarray],
    *,
    x_scale: float,
    c_scale: float,
    omega_x: float,
    omega_lo: float,
    omega_hi: float,
    c_mr_os: float,
    y_col: np.ndarray | None = None,
):
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    if isinstance(x_col, tuple):
        x_in, y_in = x_col
    else:
        x_in, y_in = x_col, y_col
    xc = np.asfortranarray(x_in, dtype=np.float64)
    yc = xc if y_in is None else np.asfortranarray(y_in, dtype=np.float64)
    ncol = xc.shape[1]
    v = np.empty((n, n), dtype=np.float64, order="F")
    exc = ctypes.c_double(0.0)
    nelec = ctypes.c_double(0.0)
    xp = _ptr(xc)
    yp = xp if yc is xc else _ptr(yc)
    rc = c_lib.ldft_gto_vxc_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        xp,
        yp,
        int(ncol),
        _ptr(v),
        ctypes.byref(exc),
        ctypes.byref(nelec),
    )
    _check_v7(rc, c_lib, "ldft_gto_vxc_v7")
    return 0.5 * (v + v.T), float(exc.value), float(nelec.value)


def _vxc_v7_uks(
    fit: DensityFit,
    xa_col: np.ndarray | tuple[np.ndarray, np.ndarray],
    xb_col: np.ndarray | tuple[np.ndarray, np.ndarray],
    *,
    x_scale: float,
    c_scale: float,
    omega_x: float,
    omega_lo: float,
    omega_hi: float,
    c_mr_os: float,
    ya_col: np.ndarray | None = None,
    yb_col: np.ndarray | None = None,
):
    c_lib = _bind_v7_api(_raw_lib())
    n = fit.nao
    if isinstance(xa_col, tuple):
        xa_in, ya_in = xa_col
    else:
        xa_in, ya_in = xa_col, ya_col
    if isinstance(xb_col, tuple):
        xb_in, yb_in = xb_col
    else:
        xb_in, yb_in = xb_col, yb_col

    xa = np.asfortranarray(xa_in, dtype=np.float64)
    ya = xa if ya_in is None else np.asfortranarray(ya_in, dtype=np.float64)
    xb = np.asfortranarray(xb_in, dtype=np.float64)
    yb = xb if yb_in is None else np.asfortranarray(yb_in, dtype=np.float64)
    va = np.empty((n, n), dtype=np.float64, order="F")
    vb = np.empty((n, n), dtype=np.float64, order="F")
    exc = ctypes.c_double(0.0)
    nelec = ctypes.c_double(0.0)
    xap = _opt_ptr(xa)
    yap = xap if ya is xa else _opt_ptr(ya)
    xbp = _opt_ptr(xb)
    ybp = xbp if yb is xb else _opt_ptr(yb)
    rc = c_lib.ldft_gto_vxc_uks_v7(
        fit._h,
        float(x_scale),
        float(c_scale),
        float(omega_x),
        float(omega_lo),
        float(omega_hi),
        float(c_mr_os),
        xap,
        yap,
        int(xa.shape[1]),
        xbp,
        ybp,
        int(xb.shape[1]),
        _ptr(va),
        _ptr(vb),
        ctypes.byref(exc),
        ctypes.byref(nelec),
    )
    _check_v7(rc, c_lib, "ldft_gto_vxc_uks_v7")
    return 0.5 * (va + va.T), 0.5 * (vb + vb.T), float(exc.value), float(nelec.value)


_FXC_MODE_MAP = {
    "drpa": -1,
    "iso_pgg": 0,
    "pgg_only": 0,
    "full_pgg": 1,
    "iso_pgg_ueg": 2,
    "pgg_ueg": 2,
    "iso_pgg_ueg_cs1": 3,
    "pgg_ueg_cs1": 3,
}


def _resolve_fxc_mode(mode) -> int:
    if isinstance(mode, int):
        if mode < -1 or mode > 3:
            raise ValueError(f"Invalid fxc_mode int: {mode}")
        return int(mode)
    key = str(mode).strip().lower()
    if key not in _FXC_MODE_MAP:
        raise ValueError(f"Invalid fxc_mode={mode!r}; expected one of {sorted(_FXC_MODE_MAP)}")
    return _FXC_MODE_MAP[key]


_MR_MODE_SET = ("diff", "ring", "ring_diff", "none")


def _resolve_mr_mode(mode: str) -> str:
    key = str(mode).strip().lower()
    if key not in _MR_MODE_SET:
        raise ValueError(f"Invalid mr_mode={mode!r}; expected one of {_MR_MODE_SET}")
    return key


def _mr_mode_to_c_int(mr_mode: str) -> int:
    return _V8_MR_MODE_RING_DIFF if mr_mode == "ring_diff" else _V8_MR_MODE_LEGACY


def _resolve_use_thc(use_thc) -> str:
    if isinstance(use_thc, bool):
        return "on" if use_thc else "off"
    key = str(use_thc).strip().lower()
    if key in ("auto",):
        return "auto"
    if key in ("1", "on", "true", "yes"):
        return "on"
    if key in ("0", "off", "false", "no"):
        return "off"
    raise ValueError(f"use_thc must be 'auto', True/'on', or False/'off', got {use_thc!r}")


def _pack_corr_out(out_e: np.ndarray, out_t: np.ndarray) -> dict[str, float]:
    return dict(
        ec_drpa=float(out_e[0]),
        ec_dyson=float(out_e[1]),
        ec_mr_os=float(out_e[2]),
        ec_os_hi=float(out_e[3]),
        ec_os_lo=float(out_e[4]),
        x_min=float(out_e[5]),
        t_grid=float(out_t[0]),
        t_bia=float(out_t[1]),
        t_dyson=float(out_t[2]),
        t_mros=float(out_t[3]),
    )


def _v7_corr_rks(
    fit_j: DensityFit,
    co_full: np.ndarray,
    ncore: int,
    cv: np.ndarray,
    eps_o_act: np.ndarray,
    eps_v: np.ndarray,
    pts: np.ndarray,
    omega_lo: float,
    omega_hi: float,
    sigma2: float,
    omegas: np.ndarray,
    weights: np.ndarray,
    ozaki_slices: int = -1,
    fxc_mode: int = 0,
    pgg_rho_cut: float = 1e-6,
    mr_mode_int: int = _V8_MR_MODE_LEGACY,
):
    c_lib = _bind_v7_api(_raw_lib())
    co_f = np.asfortranarray(co_full, dtype=np.float64)
    cv_f = np.asfortranarray(cv, dtype=np.float64)
    eo = np.ascontiguousarray(eps_o_act, dtype=np.float64)
    ev = np.ascontiguousarray(eps_v, dtype=np.float64)
    p = np.ascontiguousarray(pts, dtype=np.float64)
    om = np.ascontiguousarray(omegas, dtype=np.float64)
    wt = np.ascontiguousarray(weights, dtype=np.float64)
    out_e = np.zeros(6, dtype=np.float64)
    out_t = np.zeros(4, dtype=np.float64)
    if int(mr_mode_int) != _V8_MR_MODE_LEGACY:
        fn = getattr(c_lib, "ldft_gto_v8_corr", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_v8_corr is not compiled in this libloupdft.so")
        rc = fn(
            fit_j._h,
            _ptr(co_f),
            int(co_f.shape[1]),
            int(ncore),
            _ptr(cv_f),
            int(cv_f.shape[1]),
            _ptr(eo),
            _ptr(ev),
            _ptr(p),
            int(p.shape[0]),
            float(omega_lo),
            float(omega_hi),
            float(sigma2),
            _ptr(om),
            _ptr(wt),
            int(om.size),
            int(ozaki_slices),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(mr_mode_int),
            _ptr(out_e),
            _ptr(out_t),
        )
        _check_v7(rc, c_lib, "ldft_gto_v8_corr")
        return _pack_corr_out(out_e, out_t)
    rc = c_lib.ldft_gto_v7_corr_ex(
        fit_j._h,
        _ptr(co_f),
        int(co_f.shape[1]),
        int(ncore),
        _ptr(cv_f),
        int(cv_f.shape[1]),
        _ptr(eo),
        _ptr(ev),
        _ptr(p),
        int(p.shape[0]),
        float(omega_lo),
        float(omega_hi),
        float(sigma2),
        _ptr(om),
        _ptr(wt),
        int(om.size),
        int(ozaki_slices),
        int(fxc_mode),
        float(pgg_rho_cut),
        _ptr(out_e),
        _ptr(out_t),
    )
    _check_v7(rc, c_lib, "ldft_gto_v7_corr_ex")
    return _pack_corr_out(out_e, out_t)


def _v7_corr_uks(
    fit_j: DensityFit,
    co_a_full: np.ndarray,
    ncore_a: int,
    cv_a: np.ndarray,
    eps_oa_act: np.ndarray,
    eps_va: np.ndarray,
    co_b_full: np.ndarray,
    ncore_b: int,
    cv_b: np.ndarray,
    eps_ob_act: np.ndarray,
    eps_vb: np.ndarray,
    pts: np.ndarray,
    omega_lo: float,
    omega_hi: float,
    sigma2: float,
    omegas: np.ndarray,
    weights: np.ndarray,
    ozaki_slices: int = -1,
    fxc_mode: int = 0,
    pgg_rho_cut: float = 1e-6,
    mr_mode_int: int = _V8_MR_MODE_LEGACY,
):
    c_lib = _bind_v7_api(_raw_lib())
    coa_f = np.asfortranarray(co_a_full, dtype=np.float64)
    cva_f = np.asfortranarray(cv_a, dtype=np.float64)
    eoa = np.ascontiguousarray(eps_oa_act, dtype=np.float64)
    eva = np.ascontiguousarray(eps_va, dtype=np.float64)
    cob_f = np.asfortranarray(co_b_full, dtype=np.float64)
    cvb_f = np.asfortranarray(cv_b, dtype=np.float64)
    eob = np.ascontiguousarray(eps_ob_act, dtype=np.float64)
    evb = np.ascontiguousarray(eps_vb, dtype=np.float64)
    p = np.ascontiguousarray(pts, dtype=np.float64)
    om = np.ascontiguousarray(omegas, dtype=np.float64)
    wt = np.ascontiguousarray(weights, dtype=np.float64)
    out_e = np.zeros(6, dtype=np.float64)
    out_t = np.zeros(4, dtype=np.float64)
    if int(mr_mode_int) != _V8_MR_MODE_LEGACY:
        fn = getattr(c_lib, "ldft_gto_v8_corr_uks", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_v8_corr_uks is not compiled in this libloupdft.so")
        rc = fn(
            fit_j._h,
            _opt_ptr(coa_f),
            int(coa_f.shape[1]),
            int(ncore_a),
            _opt_ptr(cva_f),
            int(cva_f.shape[1]),
            _opt_ptr(eoa),
            _opt_ptr(eva),
            _opt_ptr(cob_f),
            int(cob_f.shape[1]),
            int(ncore_b),
            _opt_ptr(cvb_f),
            int(cvb_f.shape[1]),
            _opt_ptr(eob),
            _opt_ptr(evb),
            _ptr(p),
            int(p.shape[0]),
            float(omega_lo),
            float(omega_hi),
            float(sigma2),
            _ptr(om),
            _ptr(wt),
            int(om.size),
            int(ozaki_slices),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(mr_mode_int),
            _ptr(out_e),
            _ptr(out_t),
        )
        _check_v7(rc, c_lib, "ldft_gto_v8_corr_uks")
        return _pack_corr_out(out_e, out_t)
    rc = c_lib.ldft_gto_v7_corr_uks_ex(
        fit_j._h,
        _opt_ptr(coa_f),
        int(coa_f.shape[1]),
        int(ncore_a),
        _opt_ptr(cva_f),
        int(cva_f.shape[1]),
        _opt_ptr(eoa),
        _opt_ptr(eva),
        _opt_ptr(cob_f),
        int(cob_f.shape[1]),
        int(ncore_b),
        _opt_ptr(cvb_f),
        int(cvb_f.shape[1]),
        _opt_ptr(eob),
        _opt_ptr(evb),
        _ptr(p),
        int(p.shape[0]),
        float(omega_lo),
        float(omega_hi),
        float(sigma2),
        _ptr(om),
        _ptr(wt),
        int(om.size),
        int(ozaki_slices),
        int(fxc_mode),
        float(pgg_rho_cut),
        _ptr(out_e),
        _ptr(out_t),
    )
    _check_v7(rc, c_lib, "ldft_gto_v7_corr_uks_ex")
    return _pack_corr_out(out_e, out_t)


def _thc_v7_corr_rks(
    fit_j: DensityFit,
    thc_j: ThcFit,
    co_full: np.ndarray,
    ncore: int,
    cv: np.ndarray,
    eps_o_act: np.ndarray,
    eps_v: np.ndarray,
    pts: np.ndarray,
    omega_lo: float,
    omega_hi: float,
    sigma2: float,
    omegas: np.ndarray,
    weights: np.ndarray,
    ozaki_slices: int = -1,
    fxc_mode: int = 0,
    pgg_rho_cut: float = 1e-6,
    mr_mode_int: int = _V8_MR_MODE_LEGACY,
):
    c_lib = _bind_v7_api(_raw_lib())
    co_f = np.asfortranarray(co_full, dtype=np.float64)
    cv_f = np.asfortranarray(cv, dtype=np.float64)
    eo = np.ascontiguousarray(eps_o_act, dtype=np.float64)
    ev = np.ascontiguousarray(eps_v, dtype=np.float64)
    p = np.ascontiguousarray(pts, dtype=np.float64)
    om = np.ascontiguousarray(omegas, dtype=np.float64)
    wt = np.ascontiguousarray(weights, dtype=np.float64)
    out_e = np.zeros(6, dtype=np.float64)
    out_t = np.zeros(4, dtype=np.float64)
    if int(mr_mode_int) != _V8_MR_MODE_LEGACY:
        fn = getattr(c_lib, "ldft_gto_thc_v8_corr", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_thc_v8_corr is not compiled in this libloupdft.so")
        rc = fn(
            fit_j._h,
            thc_j._require_handle(),
            _ptr(co_f),
            int(co_f.shape[1]),
            int(ncore),
            _ptr(cv_f),
            int(cv_f.shape[1]),
            _ptr(eo),
            _ptr(ev),
            _ptr(p),
            int(p.shape[0]),
            float(omega_lo),
            float(omega_hi),
            float(sigma2),
            _ptr(om),
            _ptr(wt),
            int(om.size),
            int(ozaki_slices),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(mr_mode_int),
            _ptr(out_e),
            _ptr(out_t),
        )
        _check_v7(rc, c_lib, "ldft_gto_thc_v8_corr")
        return _pack_corr_out(out_e, out_t)
    fn = getattr(c_lib, "ldft_gto_thc_v7_corr", None)
    if fn is None:
        raise NotImplementedError("ldft_gto_thc_v7_corr is not compiled in this libloupdft.so")
    rc = fn(
        fit_j._h,
        thc_j._require_handle(),
        _ptr(co_f),
        int(co_f.shape[1]),
        int(ncore),
        _ptr(cv_f),
        int(cv_f.shape[1]),
        _ptr(eo),
        _ptr(ev),
        _ptr(p),
        int(p.shape[0]),
        float(omega_lo),
        float(omega_hi),
        float(sigma2),
        _ptr(om),
        _ptr(wt),
        int(om.size),
        int(ozaki_slices),
        int(fxc_mode),
        float(pgg_rho_cut),
        _ptr(out_e),
        _ptr(out_t),
    )
    _check_v7(rc, c_lib, "ldft_gto_thc_v7_corr")
    return _pack_corr_out(out_e, out_t)


def _thc_v7_corr_uks(
    fit_j: DensityFit,
    thc_j: ThcFit,
    co_a_full: np.ndarray,
    ncore_a: int,
    cv_a: np.ndarray,
    eps_oa_act: np.ndarray,
    eps_va: np.ndarray,
    co_b_full: np.ndarray,
    ncore_b: int,
    cv_b: np.ndarray,
    eps_ob_act: np.ndarray,
    eps_vb: np.ndarray,
    pts: np.ndarray,
    omega_lo: float,
    omega_hi: float,
    sigma2: float,
    omegas: np.ndarray,
    weights: np.ndarray,
    ozaki_slices: int = -1,
    fxc_mode: int = 0,
    pgg_rho_cut: float = 1e-6,
    mr_mode_int: int = _V8_MR_MODE_LEGACY,
):
    c_lib = _bind_v7_api(_raw_lib())
    coa_f = np.asfortranarray(co_a_full, dtype=np.float64)
    cva_f = np.asfortranarray(cv_a, dtype=np.float64)
    eoa = np.ascontiguousarray(eps_oa_act, dtype=np.float64)
    eva = np.ascontiguousarray(eps_va, dtype=np.float64)
    cob_f = np.asfortranarray(co_b_full, dtype=np.float64)
    cvb_f = np.asfortranarray(cv_b, dtype=np.float64)
    eob = np.ascontiguousarray(eps_ob_act, dtype=np.float64)
    evb = np.ascontiguousarray(eps_vb, dtype=np.float64)
    p = np.ascontiguousarray(pts, dtype=np.float64)
    om = np.ascontiguousarray(omegas, dtype=np.float64)
    wt = np.ascontiguousarray(weights, dtype=np.float64)
    out_e = np.zeros(6, dtype=np.float64)
    out_t = np.zeros(4, dtype=np.float64)
    if int(mr_mode_int) != _V8_MR_MODE_LEGACY:
        fn = getattr(c_lib, "ldft_gto_thc_v8_corr_uks", None)
        if fn is None:
            raise NotImplementedError("ldft_gto_thc_v8_corr_uks is not compiled in this libloupdft.so")
        rc = fn(
            fit_j._h,
            thc_j._require_handle(),
            _opt_ptr(coa_f),
            int(coa_f.shape[1]),
            int(ncore_a),
            _opt_ptr(cva_f),
            int(cva_f.shape[1]),
            _opt_ptr(eoa),
            _opt_ptr(eva),
            _opt_ptr(cob_f),
            int(cob_f.shape[1]),
            int(ncore_b),
            _opt_ptr(cvb_f),
            int(cvb_f.shape[1]),
            _opt_ptr(eob),
            _opt_ptr(evb),
            _ptr(p),
            int(p.shape[0]),
            float(omega_lo),
            float(omega_hi),
            float(sigma2),
            _ptr(om),
            _ptr(wt),
            int(om.size),
            int(ozaki_slices),
            int(fxc_mode),
            float(pgg_rho_cut),
            int(mr_mode_int),
            _ptr(out_e),
            _ptr(out_t),
        )
        _check_v7(rc, c_lib, "ldft_gto_thc_v8_corr_uks")
        return _pack_corr_out(out_e, out_t)
    fn = getattr(c_lib, "ldft_gto_thc_v7_corr_uks", None)
    if fn is None:
        raise NotImplementedError("ldft_gto_thc_v7_corr_uks is not compiled in this libloupdft.so")
    rc = fn(
        fit_j._h,
        thc_j._require_handle(),
        _opt_ptr(coa_f),
        int(coa_f.shape[1]),
        int(ncore_a),
        _opt_ptr(cva_f),
        int(cva_f.shape[1]),
        _opt_ptr(eoa),
        _opt_ptr(eva),
        _opt_ptr(cob_f),
        int(cob_f.shape[1]),
        int(ncore_b),
        _opt_ptr(cvb_f),
        int(cvb_f.shape[1]),
        _opt_ptr(eob),
        _opt_ptr(evb),
        _ptr(p),
        int(p.shape[0]),
        float(omega_lo),
        float(omega_hi),
        float(sigma2),
        _ptr(om),
        _ptr(wt),
        int(om.size),
        int(ozaki_slices),
        int(fxc_mode),
        float(pgg_rho_cut),
        _ptr(out_e),
        _ptr(out_t),
    )
    _check_v7(rc, c_lib, "ldft_gto_thc_v7_corr_uks")
    return _pack_corr_out(out_e, out_t)


def _pulay_diis_rks(diis_f: list[np.ndarray], diis_e: list[np.ndarray]) -> np.ndarray:
    nd = len(diis_f)
    b = -np.ones((nd + 1, nd + 1), dtype=np.float64)
    b[nd, nd] = 0.0
    for i in range(nd):
        for j in range(i, nd):
            val = float(np.einsum("ij,ij->", diis_e[i], diis_e[j]))
            b[i, j] = b[j, i] = val
    rhs = np.zeros(nd + 1, dtype=np.float64)
    rhs[nd] = -1.0
    try:
        x = np.linalg.solve(b, rhs)[:nd]
        return sum(xi * fi for xi, fi in zip(x, diis_f))
    except np.linalg.LinAlgError:
        return diis_f[-1]


def _pulay_diis_uks(
    diis_f: list[tuple[np.ndarray, np.ndarray]],
    diis_e: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    nd = len(diis_f)
    b = -np.ones((nd + 1, nd + 1), dtype=np.float64)
    b[nd, nd] = 0.0
    for i in range(nd):
        for j in range(i, nd):
            val = float(np.einsum("ij,ij->", diis_e[i][0], diis_e[j][0])) + float(
                np.einsum("ij,ij->", diis_e[i][1], diis_e[j][1])
            )
            b[i, j] = b[j, i] = val
    rhs = np.zeros(nd + 1, dtype=np.float64)
    rhs[nd] = -1.0
    try:
        x = np.linalg.solve(b, rhs)[:nd]
        fa = sum(xi * fi[0] for xi, fi in zip(x, diis_f))
        fb = sum(xi * fi[1] for xi, fi in zip(x, diis_f))
        return fa, fb
    except np.linalg.LinAlgError:
        return diis_f[-1]


@dataclass
class TenXCV7Result:
    e_tot: float
    e_scf: float
    e_xc_sr: float
    e_drpa_lr: float
    e_c_dyson: float
    e_c_mr_os: float
    e_c_os_hi: float
    e_c_os_lo: float
    x_min: float
    converged: bool
    n_iter: int
    mo_energy: Any
    mo_coeff: Any
    timings: dict


class TenXCV7:
    """Native GPU TenXC v7 molecular engine (RKS & UKS, zero O(N^5), zero E_rSE, zero fit_hi)."""

    def __init__(
        self,
        mol,
        *,
        a_sr: float = 0.25,
        omega_x: float = 0.38,
        omega_lo: float = 0.45,
        omega_hi: float = 2.60,
        c_mr_os: float = 0.65,
        sigma2: float = 4.0,
        mr_mode: str = "diff",
        alpha_mr_ring: float = 1.0,
        fxc_mode: str | int = "iso_pgg",
        pgg_rho_cut: float = 1e-6,
        auxbasis: str | None = None,
        grid_level: int = 3,
        coarse_grid_level: int | None = 0,
        coarse_switch: float = 3.0e-3,
        dyson_grid_level: int = 1,
        nomega: int = 16,
        frozen_core: bool = True,
        lr_compress: float = 1e-6,
        conv_tol: float = 1e-8,
        conv_tol_grad: float | None = None,
        max_cycle: int = 80,
        level_shift: float = 0.0,
        ozaki_slices: int = -1,
        single_switch: float | None = 1e-4,
        use_thc: str | bool = "auto",
        unrestricted: bool | None = None,
        delta_srx: float = 0.0,
        omega_f: float = 0.0,
        srx_fit_mode: str = "direct",
    ):
        self.mol = mol
        self.a_sr = float(a_sr)
        self.omega_x = float(omega_x)
        self.omega_lo = float(omega_lo)
        self.omega_hi = float(omega_hi)
        if self.omega_hi < 0.0:
            raise ValueError(f"omega_hi must be >= 0.0 (use mr_mode='ring' for MR-OS-Ring), got {omega_hi!r}")
        self.c_mr_os = float(c_mr_os)
        self.sigma2 = float(sigma2)
        self.mr_mode = _resolve_mr_mode(mr_mode)
        self.alpha_mr_ring = float(alpha_mr_ring)
        if not np.isfinite(self.alpha_mr_ring) or self.alpha_mr_ring < 0.0:
            raise ValueError(f"alpha_mr_ring must be finite and >= 0.0, got {alpha_mr_ring!r}")
        self.delta_srx = float(delta_srx)
        self.omega_f = float(omega_f)
        if not np.isfinite(self.delta_srx) or not np.isfinite(self.omega_f):
            raise ValueError(f"delta_srx and omega_f must be finite, got {delta_srx!r}, {omega_f!r}")
        if self.delta_srx != 0.0 and self.omega_f <= 0.0:
            raise ValueError(f"Two-scale SR exchange (delta_srx={delta_srx!r}) requires omega_f > 0, got {omega_f!r}")
        srx_mode = str(srx_fit_mode).strip().lower()
        if srx_mode not in ("direct", "dense"):
            raise ValueError(f"srx_fit_mode must be 'direct' or 'dense', got {srx_fit_mode!r}")
        self.srx_fit_mode = srx_mode
        self._validate_sigma2_consistency()
        self.fxc_mode = _resolve_fxc_mode(fxc_mode)
        self.pgg_rho_cut = float(pgg_rho_cut)
        self.auxbasis = auxbasis
        self.grid_level = int(grid_level)
        self.coarse_grid_level = None if coarse_grid_level is None else int(coarse_grid_level)
        self.coarse_switch = float(coarse_switch)
        self.dyson_grid_level = int(dyson_grid_level)
        self.nomega = int(nomega)
        self.frozen_core = bool(frozen_core)
        self.lr_compress = float(lr_compress)
        self.conv_tol = float(conv_tol)
        if conv_tol_grad is None:
            self.conv_tol_grad = min(1e-5, max(1e-8, 0.5 * float(np.sqrt(self.conv_tol))))
        else:
            self.conv_tol_grad = float(conv_tol_grad)
        self.max_cycle = int(max_cycle)
        self.level_shift = float(level_shift)
        self.ozaki_slices = int(ozaki_slices)
        self.single_switch = None if single_switch is None else float(single_switch)
        self.use_thc = _resolve_use_thc(use_thc)
        self.unrestricted = (mol.spin != 0) if unrestricted is None else bool(unrestricted)

        self.auxmol_j = None
        self.auxmol_x = None
        self.fit_j: DensityFit | None = None
        self.fit_x: DensityFit | None = None
        self.fit_xf: DensityFit | None = None
        self._scf_grids = None
        self.grids = None
        self._coarse_grids = None
        self._on_grid = None
        self._dyson_pts: np.ndarray | None = None
        self._hcore: np.ndarray | None = None
        self._ovlp: np.ndarray | None = None
        self.h: np.ndarray | None = None
        self.s: np.ndarray | None = None
        self._enuc: float = 0.0
        self._t_build: float = 0.0
        self._unpack_j_mb: int = 256
        self._unpack_x_mb: int = 128
        self._fit_j_arena_bytes: int = 0
        self._fit_j_response_ready: bool = False
        self._fit_x_arena_bytes: int = 0
        self._fit_x_response_ready: bool = False
        self._fit_xf_response_ready: bool = False

        # Incremental SCF caches (reset on every SCF run)
        self._kref_j = None
        self._kref_x = None
        self._kref_xf = None
        self._vref = None
        self._kref_j_pending = False
        self._kref_x_pending = False
        self._kref_xf_pending = False
        self._vref_pending = False
        self._kref_uks = None
        self._vref_uks = None
        self._kref_uks_pending = False
        self._vref_uks_pending = False

        # Converged state (populated by kernel() / run_scf_only())
        self.mo_coeff: Any = None
        self.mo_energy: Any = None
        self.mo_occ: Any = None
        self.e_scf: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False
        self.used_thc: bool = False
        self.result: TenXCV7Result | None = None

    @classmethod
    def v7_0(cls, mol, **kwargs) -> TenXCV7:
        """Preset for TenXC v7.0 reference / thermochemistry (a_sr=0.25, omega_x=0.38, v7-diff + Iso-PGG)."""
        defaults: dict[str, Any] = dict(
            a_sr=0.25,
            omega_x=0.38,
            omega_lo=0.45,
            omega_hi=2.60,
            c_mr_os=0.65,
            sigma2=4.0,
            mr_mode="diff",
            fxc_mode="iso_pgg",
        )
        defaults.update(kwargs)
        return cls(mol, **defaults)

    @classmethod
    def v7_1(cls, mol, **kwargs) -> TenXCV7:
        """Preset for TenXC v7.1 self-consistent molecular default (sc_a35_x40: v7-diff + Iso-PGG)."""
        defaults: dict[str, Any] = dict(
            a_sr=0.35,
            omega_x=0.40,
            omega_lo=0.45,
            omega_hi=2.60,
            c_mr_os=0.65,
            sigma2=4.0,
            mr_mode="diff",
            fxc_mode="iso_pgg",
        )
        defaults.update(kwargs)
        return cls(mol, **defaults)

    @classmethod
    def v7_1_tm(cls, mol, **kwargs) -> TenXCV7:
        """Preset for TenXC v7.1-TM (zero-sigma^2 MR-OS-Ring + Iso-PGG; 3d-TM spin-state & NMR champion)."""
        defaults: dict[str, Any] = dict(
            a_sr=0.25,
            omega_x=0.38,
            omega_lo=0.52,
            omega_hi=2.20,
            c_mr_os=1.0,
            mr_mode="ring",
            alpha_mr_ring=1.0,
            fxc_mode="iso_pgg",
        )
        defaults.update(kwargs)
        return cls(mol, **defaults)

    def _validate_sigma2_consistency(self) -> None:
        """Lock sigma2 == 4.0 when v7-diff MR complement is active so SCF, post-SCF, grad, and NMR never diverge."""
        if (
            self.mr_mode == "diff"
            and self.c_mr_os != 0.0
            and self.omega_hi > self.omega_lo
            and abs(self.sigma2 - V7_DIFF_SIGMA2) > 1e-12
        ):
            raise ValueError(
                f"TenXCV7 mr_mode='diff' UEG complement in xc_sr_v7.hpp is matched exclusively to "
                f"sigma2={V7_DIFF_SIGMA2} (Shee et al., JPCL 12, 12084 (2021)), got sigma2={self.sigma2!r}. "
                f"Use sigma2={V7_DIFF_SIGMA2}, mr_mode='none', or mr_mode='ring'/'ring_diff'."
            )

    @property
    def _two_scale_active(self) -> bool:
        return self.delta_srx != 0.0 and self.omega_f > 0.0

    @property
    def _mr_ring_active(self) -> bool:
        return self.mr_mode == "ring" and self.alpha_mr_ring > 0.0 and self.omega_hi > self.omega_lo

    @property
    def _mr_ring_diff_active(self) -> bool:
        return self.mr_mode == "ring_diff" and self.c_mr_os != 0.0 and self.omega_hi > self.omega_lo

    @property
    def _v8_mr_mode_int(self) -> int:
        return _V8_MR_MODE_RING_DIFF if self.mr_mode == "ring_diff" else _V8_MR_MODE_LEGACY

    def _sync_v8_xc(self, fit: DensityFit | None = None) -> None:
        """Apply opt-in TenXC v8 XC state (two-scale SR exchange + ring_diff complement) on `fit`."""
        target = self.fit_j if fit is None else fit
        if target is None:
            return
        dx = self.delta_srx if self._two_scale_active else 0.0
        omf = self.omega_f if self._two_scale_active else 0.0
        mr_i = self._v8_mr_mode_int if self._mr_ring_diff_active else _V8_MR_MODE_LEGACY
        target.set_v8_xc(dx, omf, mr_i)

    @property
    def _xc_omega_hi(self) -> float:
        """Signed omega_c_hi passed to xc_sr_v7 kernels (>0 diff/ring_diff, <0 MR-OS-Ring, 0 none)."""
        if self.mr_mode == "none" or self.omega_hi <= 0.0:
            return 0.0
        if self.mr_mode == "ring":
            return -abs(self.omega_hi) if self._mr_ring_active else 0.0
        if self.mr_mode == "ring_diff":
            return abs(self.omega_hi) if self._mr_ring_diff_active else 0.0
        return abs(self.omega_hi)

    @property
    def _xc_c_mr_os(self) -> float:
        """Coupling parameter passed as c_mr_os to xc_sr_v7 kernels (c_mr_os for diff/ring_diff, alpha for ring)."""
        if self.mr_mode == "none" or self.omega_hi <= 0.0:
            return 0.0
        if self.mr_mode == "ring":
            return self.alpha_mr_ring if self._mr_ring_active else 0.0
        if self.mr_mode == "ring_diff":
            return self.c_mr_os if self._mr_ring_diff_active else 0.0
        return self.c_mr_os

    @property
    def _corr_omega_hi(self) -> float:
        """Unsigned omega_hi passed to post-SCF RI/THC/NMR correlation kernels (0.0 when disabled)."""
        if self.mr_mode == "none" or self.omega_hi <= 0.0:
            return 0.0
        if self.mr_mode == "ring":
            return abs(self.omega_hi) if self._mr_ring_active else 0.0
        if self.mr_mode == "ring_diff":
            return abs(self.omega_hi) if self._mr_ring_diff_active else 0.0
        return abs(self.omega_hi)

    @property
    def _corr_sigma2(self) -> float:
        """Signed sigma2 passed to post-SCF RI/THC/NMR correlation kernels (>0 diff, -alpha ring, 0 ring_diff/none)."""
        if self._mr_ring_active:
            return -abs(self.alpha_mr_ring)
        if self.mr_mode == "ring_diff" or self.mr_mode == "none":
            return 0.0
        return self.sigma2

    @property
    def _corr_mr_weight(self) -> float:
        """Weight multiplying corr['ec_mr_os'] in e_tot (c_mr_os for diff/ring_diff, 1.0 for ring, 0.0 for none)."""
        if self.mr_mode == "none" or self.omega_hi <= 0.0:
            return 0.0
        if self.mr_mode == "ring":
            return 1.0 if self._mr_ring_active else 0.0
        if self.mr_mode == "ring_diff":
            return self.c_mr_os if self._mr_ring_diff_active else 0.0
        return self.c_mr_os

    def close(self):
        self._release_fit_xf(drain_pool=False)
        self._release_fit_x(drain_pool=False)
        if self.fit_j is not None:
            try:
                self.fit_j.close()
            except Exception:
                pass
            self.fit_j = None
        self._fit_j_arena_bytes = 0
        self._fit_j_response_ready = False
        self._on_grid = None

    def _release_fit_xf(self, *, drain_pool: bool = True) -> None:
        """Close two-scale short-range exchange handle `fit_xf` (omega=-omega_f)."""
        if self.fit_xf is not None:
            try:
                self.fit_xf.close()
            except Exception:
                pass
            self.fit_xf = None
            self._fit_xf_response_ready = False
            if drain_pool:
                from ._lib import release_cached_devices

                release_cached_devices()

    def _build_fit_xf(self, *, for_response: bool = False) -> None:
        """Build screened short-range erfc(omega_f r)/r exchange handle (direct mode: zero 3rd stored fit resident)."""
        self._release_fit_xf(drain_pool=False)
        if not self._two_scale_active:
            return
        use_direct = (self.srx_fit_mode == "direct")
        n = int(self.mol.nao)
        ncart = int(self.mol.nao_cart())
        aux = int(self.auxmol_j.nao)
        occ = max(1, max(self.mol.nelec) if self.unrestricted else self.mol.nelectron // 2)
        nshell = int(self.mol.nbas)
        npairs_ub = nshell * (nshell + 1) // 2
        max_aux_l = max((int(self.auxmol_j.bas_angular(i)) for i in range(self.auxmol_j.nbas)), default=0)
        max_aux_ncart = (max_aux_l + 1) * (max_aux_l + 2) // 2
        w_bytes = 8 * aux * aux
        # Match gto_df.cu direct_exchange (0.4*room for arr -> 0.6*room left for cartesian_blocks 0.45*room)
        # so high-L 3d-TM aux shells (g/h/i) always fit cmax >= max_aux_ncart.
        per_c_scf = 8 * (ncart * ncart + n * n + n * occ) + 16 * npairs_ub
        direct_blk = max(
            64 << 20,
            int(4.5 * max(max_aux_ncart, 15) * per_c_scf) + 2 * 8 * n * occ * aux + (64 << 20),
        )
        panel_scr = max(48 << 20, 4 * 8 * (ncart * ncart + n * occ) * max_aux_ncart + 16 * n * n + (48 << 20))
        want_resp = bool(for_response) or (self.lr_compress == 0.0) or (n <= 400)
        if want_resp:
            # Match gto_df.cu giao_jk (bcp = n*occ*aux plus 0.45*room >= max_aux_ncart * per_c_giao).
            sxc = ncart * (ncart + 1) // 2
            sbc = n * occ
            per_c_giao = 8 * (3 * sxc + 4 * n * n + 4 * sbc)
            giao_blk = 2 * 8 * sbc * aux + int(2.8 * max(max_aux_ncart, 15) * per_c_giao) + 48 * n * n + (64 << 20)
            panel_scr = max(panel_scr, giao_blk)
        if use_direct:
            arena_xf = w_bytes + max(direct_blk, panel_scr)
        else:
            col = 8 * (n * (n + 1) // 2)
            arena_xf = col * aux + w_bytes + panel_scr + min(256 << 20, 8 * n * n * max(1, min(aux, 64)))
        arena_gib_xf = max(0.0625, arena_xf / _GIB)

        env_xf = {"LOUPDFT_GTO_DIRECT": "1" if use_direct else "0"}
        if use_direct:
            env_xf["LOUPDFT_GTO_UNPACK_MB"] = "32"
        with _scoped_env(env_xf):
            self.fit_xf = DensityFit(
                self.mol,
                self.auxmol_j,
                arena_gib=arena_gib_xf,
                fit_method="dense",
                omega=-abs(self.omega_f),
                grid_gib=0.0,
                _require_stored=not use_direct,
            )
        self._fit_xf_response_ready = bool(want_resp)

    def _ensure_fit_xf(self, *, for_response: bool = True) -> None:
        """Lazily build two-scale `fit_xf` when needed (no-op when delta_srx == 0)."""
        if not self._two_scale_active:
            return
        if self.fit_xf is not None and (not for_response or self._fit_xf_response_ready):
            return
        if self.auxmol_j is None:
            from pyscf import df as pyscf_df

            auxb = self.auxbasis or pyscf_df.make_auxbasis(self.mol, mp2fit=True)
            self.auxmol_j = pyscf_df.make_auxmol(self.mol, auxbasis=auxb)
        self._build_fit_xf(for_response=for_response)

    def _release_fit_x(self, *, drain_pool: bool = True) -> None:
        """Close fit_x (and optionally drain pooled transient devices) to reclaim GPU VRAM."""
        if self.fit_x is not None:
            try:
                self.fit_x.close()
            except Exception:
                pass
            self.fit_x = None
            self._fit_x_arena_bytes = 0
            self._fit_x_response_ready = False
            if drain_pool:
                from ._lib import release_cached_devices

                release_cached_devices()

    def _build_fit_j(self, *, for_response: bool = False) -> None:
        """Build right-sized Coulomb DensityFit `fit_j` (bounding unpack scratch & reserving room for `fit_x`)."""
        from .gto import _dense_plan, _host_available_bytes

        if self.fit_j is not None:
            try:
                self.fit_j.close()
            except Exception:
                pass
            self.fit_j = None
            self._fit_j_arena_bytes = 0
            self._fit_j_response_ready = False

        n = int(self.mol.nao)
        aux_j = int(self.auxmol_j.nao)
        aux_x = int(self.auxmol_x.nao)
        occ = max(1, max(self.mol.nelec) if self.unrestricted else self.mol.nelectron // 2)
        col = 4 * n * (n + 1)

        # Reclaim any idle pooled arenas before planning fit_j so free_b/room_b reflect true available VRAM.
        import gc
        from ._lib import release_cached_devices

        gc.collect()
        release_cached_devices()
        free_b, _, room_b = _gpu_room_bytes(-1)

        user_unpack = os.environ.get("LOUPDFT_GTO_UNPACK_MB")
        if user_unpack:
            unpack_j_mb = int(float(user_unpack))
        else:
            unpack_j_mb = 512 if (n >= 500 and room_b >= (12 << 30)) else 256
        self._unpack_j_mb = max(16, unpack_j_mb)
        grid_gib_j = 0.25 if n <= 120 else 0.35

        env_j: dict[str, str] = {}
        if not user_unpack:
            env_j["LOUPDFT_GTO_UNPACK_MB"] = str(self._unpack_j_mb)

        host_avail = _host_available_bytes()
        host_base = 80 * aux_j * aux_j + 320 * n * n
        host_room = None if host_avail is None else int(0.8 * host_avail) - host_base
        grid_b = int(grid_gib_j * _GIB)

        # Compute exact fit_j transient workspace across build, SCF, post-SCF correlation, and optional response
        # without the redundant 2*cubic + 500 MB + 3*1GiB padding from default _dense_plan.
        u_cap = self._unpack_j_mb << 20
        pblk_j = max(1, min(aux_j, u_cap // max(1, 8 * n * n)))
        u_bytes = min(u_cap, 8 * aux_j * n * n)
        w_bytes = 8 * aux_j * aux_j
        stage_j = 2 * col * pblk_j
        ncart = int(self.mol.nao_cart())
        max_aux_l = max((int(self.auxmol_j.bas_angular(s)) for s in range(self.auxmol_j.nbas)), default=0)
        max_aux_ncart = (max_aux_l + 1) * (max_aux_l + 2) // 2
        build_scr_j = 24 * aux_j * aux_j + max(
            256 << 20, 3 * 8 * (ncart * ncart + col // 8) * max_aux_ncart + (128 << 20)
        )
        scf_scr_j = u_bytes + min(256 << 20, 16 * n * pblk_j * occ) + grid_b + (128 << 20)

        elem_b = 4 if self.ozaki_slices == -1 else 8
        n_dyson_pts = int(self._dyson_pts.shape[0]) if self._dyson_pts is not None else 0
        pgg_cache_est = (
            min(1600 << 20, int(0.55 * n_dyson_pts) * aux_j * elem_b + (192 << 20))
            if self.fxc_mode != -1
            else 0
        )
        nocc_act = max(1, occ - (num_core_orbitals(self.mol) if self.frozen_core else 0))
        nvirt_act = max(1, n - occ)
        bia_est = aux_j * nocc_act * nvirt_act * elem_b * (2 if self.unrestricted else 1)
        need_ri_bia = (self.use_thc == "off") or (
            n < 1000 and (room_b <= 0 or (col * aux_j + bia_est + (1536 << 20) < room_b))
        )
        ne2_b = 8 * aux_j * aux_j
        dyson_batch_scr = max(12 * ne2_b, min(1600 << 20, (6 * min(self.nomega, 16) + 12) * ne2_b))
        nmu_thc = int(min(max(7.5 * n, 100.0 * int(self.mol.natm)), 2.35 * aux_j))
        thc_peak_b = 3 * 8 * nmu_thc * nmu_thc + 14 * ne2_b + (1536 << 20)
        thc_scr_j = thc_peak_b if (self.use_thc != "off" and (n >= 1000 or not need_ri_bia)) else 0
        corr_scr_j = max(
            pgg_cache_est + 2 * ne2_b,
            dyson_batch_scr + (192 << 20) + (bia_est if need_ri_bia else (512 << 20)),
            thc_scr_j,
        )

        # Exact NMR/grad response headroom whenever uncompressed (lr_compress==0), small/medium (n<=320), or requested.
        cubic_j = 8 * n * aux_j * occ
        want_resp = bool(for_response) or (self.lr_compress == 0.0) or (n <= 320)
        if want_resp:
            nbuf_b = aux_j * nocc_act * nvirt_act * 8
            giao_peak_b = 2 * cubic_j + u_bytes + (256 << 20)
            # v7_nmr_response_rks holds up to 32*nbuf (b0/b1/gam0/gam1 + split-complex Part B) + ~24*ne2
            nmr_peak_b = 34 * nbuf_b + 24 * ne2_b + (256 << 20)
            resp_raw = max(giao_peak_b, nmr_peak_b)
            if room_b > 0:
                resp_cap = max(giao_peak_b, int(0.80 * room_b) - col * aux_j - w_bytes - (256 << 20))
                resp_scr_j = min(resp_raw, resp_cap)
            else:
                resp_scr_j = resp_raw
        else:
            resp_scr_j = 0
        inc_by_j = (
            cubic_j
            if (self.single_switch is not None and self.single_switch > 2.0e-4 and cubic_j <= (256 << 20))
            else 0
        )
        work_j_tight = w_bytes + inc_by_j + max(build_scr_j, scf_scr_j, corr_scr_j, resp_scr_j) + (64 << 20)

        with _scoped_env(env_j):
            mode = os.environ.get("LOUPDFT_GTO_HOST_B", "auto").strip().lower() or "auto"
            hw_env = os.environ.get("LOUPDFT_GTO_HOST_WORK", "auto").strip().lower() or "auto"
            cap_env = os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB")
            cap_b = int(float(cap_env) * _GIB) if cap_env else None
            plan_j = _dense_plan(n, aux_j, occ, room_b, host_room, mode, hw_env, "0", cap_b, grid_b)

            # If B_j is split to host, ensure THC scratch is reserved inside fit_j's arena!
            if int(plan_j.cols) < aux_j and self.use_thc != "off":
                work_j_tight = max(work_j_tight, w_bytes + inc_by_j + thc_peak_b + (64 << 20))

            arena_j = col * int(plan_j.cols) + work_j_tight + (stage_j if int(plan_j.cols) < aux_j else 0)
            if cap_env is None and mode == "auto" and room_b > 0:
                reserve_for_x = min(col * aux_x + (640 << 20), 2560 << 20)
                if arena_j > max(0, room_b - reserve_for_x):
                    b_cap_j = max(512 << 20, room_b - work_j_tight - stage_j - reserve_for_x)
                    env_j["LOUPDFT_GTO_B_DEVICE_GIB"] = f"{b_cap_j / _GIB:.6f}"
                    plan_j = _dense_plan(n, aux_j, occ, room_b, host_room, mode, hw_env, "0", int(b_cap_j), grid_b)
                    arena_j = col * int(plan_j.cols) + work_j_tight + (stage_j if int(plan_j.cols) < aux_j else 0)

        if free_b > 0:
            arena_j = min(arena_j, max(work_j_tight + stage_j, int(0.92 * free_b)))
        arena_gib_j = max(0.25, arena_j / _GIB)

        with _scoped_env(env_j):
            self.fit_j = DensityFit(
                self.mol,
                self.auxmol_j,
                arena_gib=arena_gib_j,
                fit_method="dense",
                omega=0.0,
                grid_gib=grid_gib_j,
                _require_stored=True,
            )
        self._fit_j_arena_bytes = int(arena_gib_j * _GIB)
        self._fit_j_response_ready = want_resp
        self._on_grid = None

    def _build_fit_x(self, *, for_response: bool = False) -> None:
        """Build right-sized long-range exchange DensityFit `fit_x` (ultra-lean for SCF, full headroom for response)."""
        self._release_fit_x(drain_pool=True)
        n = int(self.mol.nao)
        ncart = int(self.mol.nao_cart())
        aux = int(self.auxmol_x.nao)
        occ = max(1, max(self.mol.nelec) if self.unrestricted else self.mol.nelectron // 2)
        col = 4 * n * (n + 1)

        # Small uncompressed systems have negligible cubic memory (< 15 MiB): build response-ready directly
        # so run_scf_only() -> nuc_grad_scf() / giao_shielding() needs zero rebuild.
        use_response = bool(for_response) or (n <= 150 and self.lr_compress == 0.0)
        user_unpack = os.environ.get("LOUPDFT_GTO_UNPACK_MB")
        free_b, _, room_b = _gpu_room_bytes(-1)

        if use_response:
            unpack_mb = int(float(user_unpack)) if user_unpack else (128 if n <= 150 else 256)
            self._unpack_x_mb = max(16, unpack_mb)
            env_x = {} if user_unpack else {"LOUPDFT_GTO_UNPACK_MB": str(self._unpack_x_mb)}
            with _scoped_env(env_x):
                self.fit_x = DensityFit(
                    self.mol,
                    self.auxmol_x,
                    fit_method="dense",
                    omega=self.omega_x,
                    grid_gib=0.0,
                    compress=self.lr_compress,
                    _require_stored=True,
                )
            self._fit_x_arena_bytes = 0
            self._fit_x_response_ready = True
            return

        if user_unpack:
            unpack_x_mb = int(float(user_unpack))
        else:
            unpack_x_mb = 256 if (n >= 500 and (room_b >= (8 << 30) or free_b >= (8 << 30))) else 128
        self._unpack_x_mb = max(16, unpack_x_mb)
        u_cap = self._unpack_x_mb << 20
        pblk_x = max(1, min(aux, u_cap // max(1, 8 * n * n)))
        u_bytes = min(u_cap, 8 * aux * n * n)

        # When lr_compress > 0, compute exact compressed auxiliary count naux_eff_x so compressed B_x
        # stays 100% resident on GPU whenever it fits (avoiding gto_df.cu:911 PCIe host-spill RMW!).
        naux_eff_x = aux
        if self.lr_compress > 0.0 and aux >= 256:
            with self.auxmol_x.with_range_coulomb(self.omega_x):
                m_x = self.auxmol_x.intor("int2c2e")
            w_x = np.linalg.eigvalsh(m_x)
            naux_eff_x = max(1, int(np.sum(w_x > max(self.lr_compress, 1e-9))))

        w_bytes = 8 * aux * naux_eff_x
        cubic = 8 * n * naux_eff_x * occ
        inc_k = (self.single_switch is not None) and (self.single_switch > 2.0e-4)
        by_bytes = cubic if (inc_k and cubic <= (256 << 20)) else 0
        max_aux_l = max((int(self.auxmol_x.bas_angular(s)) for s in range(self.auxmol_x.nbas)), default=0)
        max_aux_ncart = (max_aux_l + 1) * (max_aux_l + 2) // 2
        build_scr = max(192 << 20, 3 * 8 * (ncart * ncart + col // 8) * max_aux_ncart + (128 << 20))
        k_scr = u_bytes + min(256 << 20, 16 * n * pblk_x * occ) + (128 << 20)
        stage_bytes = 2 * col * pblk_x
        work_x = w_bytes + by_bytes + max(build_scr, k_scr) + 16 * n * n + (64 << 20)
        b_eff = col * naux_eff_x

        env_x: dict[str, str] = {}
        if not user_unpack:
            env_x["LOUPDFT_GTO_UNPACK_MB"] = str(self._unpack_x_mb)

        from .gto import _dense_plan, _host_available_bytes

        user_b_ctrl = (os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB") is not None) or (
            os.environ.get("LOUPDFT_GTO_HOST_B") is not None
        )
        resident_x = b_eff + work_x
        fits_resident = (free_b <= 0) or (resident_x <= min(int(0.88 * free_b), room_b + (512 << 20)))

        if fits_resident and not user_b_ctrl:
            # Force in-core compressed B_x (b_device_cols == naux_eff_x) so _dense_plan does not
            # unnecessarily spill tail columns to host based on uncompressed aux count.
            env_x["LOUPDFT_GTO_HOST_B"] = "0"
            arena_x = resident_x
        else:
            if room_b > 0 and (b_eff + work_x + stage_bytes > int(0.88 * room_b)) and not user_b_ctrl:
                avail_b = max(0, int(0.88 * room_b) - work_x - stage_bytes)
                cap_cols = (avail_b // max(1, col * pblk_x)) * pblk_x
                cap_bytes = cap_cols * col
                env_x["LOUPDFT_GTO_B_DEVICE_GIB"] = f"{cap_bytes / _GIB:.6f}"
            with _scoped_env(env_x):
                mode_x = os.environ.get("LOUPDFT_GTO_HOST_B", "auto").strip().lower() or "auto"
                hw_x = os.environ.get("LOUPDFT_GTO_HOST_WORK", "auto").strip().lower() or "auto"
                cap_env_x = os.environ.get("LOUPDFT_GTO_B_DEVICE_GIB")
                cap_bx = int(float(cap_env_x) * _GIB) if cap_env_x else None
                host_avail = _host_available_bytes()
                host_room = None if host_avail is None else int(0.8 * host_avail) - (80 * aux * aux + 320 * n * n)
                plan_x = _dense_plan(n, aux, occ, room_b, host_room, mode_x, hw_x, "0", cap_bx, 0)

            b_dev_cols = min(int(plan_x.cols), naux_eff_x)
            arena_x = col * b_dev_cols + work_x + (stage_bytes if int(plan_x.cols) < naux_eff_x else 0)
            if free_b > 0:
                arena_x = min(arena_x, max(work_x + stage_bytes, int(0.92 * free_b)))
        arena_gib_x = max(0.125, arena_x / _GIB)

        with _scoped_env(env_x):
            self.fit_x = DensityFit(
                self.mol,
                self.auxmol_x,
                arena_gib=arena_gib_x,
                fit_method="dense",
                omega=self.omega_x,
                grid_gib=0.0,
                compress=self.lr_compress,
                _require_stored=True,
            )
        self._fit_x_arena_bytes = int(arena_gib_x * _GIB)
        self._fit_x_response_ready = False

    def _ensure_fit_x(self, *, for_response: bool = True) -> None:
        """Lazily (re)build `fit_x` (and ensure response headroom on `fit_j` when needed for grad/NMR)."""
        if self.auxmol_x is None:
            from pyscf import df as pyscf_df

            if self.auxmol_j is None:
                auxb = self.auxbasis or pyscf_df.make_auxbasis(self.mol, mp2fit=True)
                self.auxmol_j = pyscf_df.make_auxmol(self.mol, auxbasis=auxb)
            self.auxmol_x = (
                prune_auxmol_lr(self.auxmol_j, self.omega_x, thr=self.lr_compress)
                if self.lr_compress > 0.0
                else self.auxmol_j
            )
        if for_response and self.fit_j is not None and not self._fit_j_response_ready:
            self._release_fit_x(drain_pool=True)
            self._build_fit_j(for_response=True)
            if self._scf_grids is not None:
                self._use_grid(self._scf_grids)
        if self.fit_x is not None and (not for_response or self._fit_x_response_ready):
            return
        self._build_fit_x(for_response=for_response)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _use_grid(self, g):
        if self._on_grid is not g:
            self.fit_j.set_grid(g.coords, g.weights)
            self._on_grid = g

    def build(self):
        from pyscf import df as pyscf_df

        t0 = time.perf_counter()
        self.close()
        auxb = self.auxbasis or pyscf_df.make_auxbasis(self.mol, mp2fit=True)
        auxmol = pyscf_df.make_auxmol(self.mol, auxbasis=auxb)
        self.auxmol_j = auxmol
        auxmol_x = prune_auxmol_lr(auxmol, self.omega_x, thr=self.lr_compress) if self.lr_compress > 0.0 else auxmol
        self.auxmol_x = auxmol_x

        self._scf_grids = _build_pyscf_grids(self.mol, self.grid_level)
        self.grids = self._scf_grids
        self._coarse_grids = None
        if (
            self.coarse_grid_level is not None
            and self.coarse_grid_level < self.grid_level
            and self.single_switch is not None
            and self.mol.nelectron > 1
            and self._scf_grids.weights.size >= 40000
        ):
            self._coarse_grids = _build_pyscf_grids(self.mol, self.coarse_grid_level)
        self._dyson_pts = _build_becke_grid(self.mol, self.dyson_grid_level)

        self._build_fit_j()
        self._build_fit_x(for_response=False)
        if self._two_scale_active:
            self._build_fit_xf(for_response=False)
        self._on_grid = None
        self._use_grid(self._coarse_grids or self._scf_grids)

        self._ovlp = np.asarray(self.mol.intor("int1e_ovlp"), dtype=np.float64)
        self._hcore = np.asarray(self.mol.intor("int1e_kin") + self.mol.intor("int1e_nuc"), dtype=np.float64)
        if self.mol.has_ecp():
            self._hcore = self._hcore + np.asarray(self.mol.intor("ECPscalar"), dtype=np.float64)
        self.s = self._ovlp
        self.h = self._hcore
        self._orth_inv: np.ndarray | None = None
        if self.mol.nao < 500:
            import scipy.linalg

            try:
                lo = scipy.linalg.cholesky(self._ovlp, lower=True)
                if float(np.min(np.diag(lo))) > 1e-4:
                    self._orth_inv = np.ascontiguousarray(
                        scipy.linalg.solve_triangular(lo, np.eye(self.mol.nao, dtype=np.float64), lower=True)
                    )
            except np.linalg.LinAlgError:
                self._orth_inv = None
        self._enuc = float(self.mol.energy_nuc())
        self._t_build = time.perf_counter() - t0
        return self

    def _eigh(self, f: np.ndarray):
        f_sym = 0.5 * (f + f.T)
        if self.mol.nao >= 500 and os.environ.get("LOUPDFT_GTO_GPU_EIGH", "1") != "0":
            e, c = self.fit_j.eigh(f_sym, self._ovlp)
            return np.asarray(e, dtype=np.float64), np.asarray(c, dtype=np.float64)
        from scipy.linalg import eigh

        if self._orth_inv is not None:
            f_orth = self._orth_inv @ f_sym @ self._orth_inv.T
            e, u = eigh(0.5 * (f_orth + f_orth.T))
            c = self._orth_inv.T @ u
            return np.asarray(e, dtype=np.float64), np.asarray(c, dtype=np.float64)
        e, c = eigh(f_sym, self._ovlp)
        return np.asarray(e, dtype=np.float64), np.asarray(c, dtype=np.float64)

    def _get_k_factors_chunked(self, fit: DensityFit, x: np.ndarray, y: np.ndarray | None = None,
                               max_cols: int | None = None) -> np.ndarray:
        """Compute K[X Y^T] with pblk-aware column blocking (<= 256 MiB factor scratch; 1 pass on large mols)."""
        ncol = x.shape[1]
        if ncol == 0:
            return np.zeros((self.mol.nao, self.mol.nao), dtype=np.float64)
        if max_cols is None:
            n = int(self.mol.nao)
            naux = int(getattr(fit, "naux", 0))
            unpack_mb = self._unpack_j_mb if fit is self.fit_j else self._unpack_x_mb
            pblk = max(1, min(naux, (int(unpack_mb) << 20) // max(1, 8 * n * n)))
            n_fac = 1 if y is None else 2
            bytes_per_col = max(1, 8 * n * pblk * n_fac)
            max_cols = max(1, (256 << 20) // bytes_per_col)
        if ncol <= max_cols:
            return fit.get_k_factors(x, y)
        acc = np.zeros((self.mol.nao, self.mol.nao), dtype=np.float64)
        for i0 in range(0, ncol, max_cols):
            xi = x[:, i0 : i0 + max_cols]
            yi = None if y is None else y[:, i0 : i0 + max_cols]
            acc += fit.get_k_factors(xi, yi)
        return acc

    def _can_use_k_right(self, fit: DensityFit, ncol: int) -> bool:
        """Reserve permanent device B_P Y right-cache only when <= 256 MiB (guarded against VRAM overflow)."""
        if ncol <= 0 or getattr(fit, "work_host", False) or getattr(fit, "direct", False):
            return False
        return (int(fit.naux) * int(self.mol.nao) * int(ncol) * 8) <= (256 << 20)

    def _k_rks_of(self, fit: DensityFit, co: np.ndarray, which: str) -> np.ndarray:
        """Exact exchange K[co co^T] with optional polar-aligned incremental FP32 updates."""
        if getattr(fit, "direct", False):
            # Direct mode runs 1 symmetric integral pass in FP64 (half the cost of 2-pass incremental).
            return self._get_k_factors_chunked(fit, co)
        pending_attr = f"_kref_{which}_pending"
        ref_attr = f"_kref_{which}"
        if getattr(self, pending_attr) and co.shape[1] == self.mol.nelectron // 2:
            setattr(self, pending_attr, False)
            fit.set_k_single(False)
            use_right = self._can_use_k_right(fit, co.shape[1])
            if use_right:
                fit.set_k_right(co)
                k = fit.get_k_right([co])[0]
            else:
                k = self._get_k_factors_chunked(fit, co)
            setattr(self, ref_attr, (co.copy(), k, use_right))
            return k
        ref = getattr(self, ref_attr)
        if ref is None or co.shape != ref[0].shape:
            return self._get_k_factors_chunked(fit, co)
        cr, kref, use_right = ref
        w, _, vt = np.linalg.svd(co.T @ self._ovlp @ cr)
        d = co @ (w @ vt) - cr
        fit.set_k_single(True)
        try:
            m = fit.get_k_right([d])[0] if use_right else self._get_k_factors_chunked(fit, d, cr)
            k = kref + m + m.T + self._get_k_factors_chunked(fit, d)
        finally:
            fit.set_k_single(False)
        return k

    def _k_uks_pair(self, fit: DensityFit, slot: str, coa: np.ndarray, cob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Spin-polarized exact exchange (K_a, K_b) with optional polar-aligned incremental FP32 updates."""
        nao = self.mol.nao
        na, nb = coa.shape[1], cob.shape[1]
        if getattr(fit, "direct", False) or (not self._kref_uks_pending and self._kref_uks is None):
            ka = self._get_k_factors_chunked(fit, coa) if na > 0 else np.zeros((nao, nao), dtype=np.float64)
            kb = self._get_k_factors_chunked(fit, cob) if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
            return ka, kb
        if self._kref_uks is None:
            self._kref_uks = {}
        if slot not in self._kref_uks:
            fit.set_k_single(False)
            ka = self._get_k_factors_chunked(fit, coa) if na > 0 else np.zeros((nao, nao), dtype=np.float64)
            kb = self._get_k_factors_chunked(fit, cob) if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
            self._kref_uks[slot] = (coa.copy(), cob.copy(), ka, kb)
            return ka, kb
        cra, crb, kra, krb = self._kref_uks[slot]
        if coa.shape != cra.shape or cob.shape != crb.shape:
            ka = self._get_k_factors_chunked(fit, coa) if na > 0 else np.zeros((nao, nao), dtype=np.float64)
            kb = self._get_k_factors_chunked(fit, cob) if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
            return ka, kb
        fit.set_k_single(True)
        try:
            if na > 0:
                wa, _, vta = np.linalg.svd(coa.T @ self._ovlp @ cra)
                da = coa @ (wa @ vta) - cra
                ma = self._get_k_factors_chunked(fit, da, cra)
                ka = kra + ma + ma.T + self._get_k_factors_chunked(fit, da)
            else:
                ka = kra
            if nb > 0:
                wb, _, vtb = np.linalg.svd(cob.T @ self._ovlp @ crb)
                db = cob @ (wb @ vtb) - crb
                mb = self._get_k_factors_chunked(fit, db, crb)
                kb = krb + mb + mb.T + self._get_k_factors_chunked(fit, db)
            else:
                kb = krb
        finally:
            fit.set_k_single(False)
        return ka, kb

    def _fock_rks(self, co: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Build RKS Fock matrix, total SCF energy, E_xc, and AO density for occupied orbitals co (nao, nocc)."""
        dm = 2.0 * (co @ co.T)
        j_mat = self.fit_j.get_j(dm)
        k_eff = np.zeros_like(j_mat)
        if self.a_sr != 0.0:
            k_eff += self.a_sr * self._k_rks_of(self.fit_j, co, "j")
        if 1.0 - self.a_sr != 0.0:
            k_eff += (1.0 - self.a_sr) * self._k_rks_of(self.fit_x, co, "x")
        if self._two_scale_active:
            k_eff -= self.delta_srx * self._k_rks_of(self.fit_xf, co, "xf")

        x_rks = np.sqrt(2.0) * co
        vref_mode = 0
        v_arg: np.ndarray | tuple[np.ndarray, np.ndarray] = x_rks
        if self._vref_pending:
            vref_mode = 1
        elif self._vref is not None and x_rks.shape == self._vref[1].shape:
            cr = self._vref[1]
            w_p, _, vt_p = np.linalg.svd(x_rks.T @ self._ovlp @ cr)
            ca = x_rks @ (w_p @ vt_p)
            vref_mode = 3
            v_arg = (ca - cr, ca + cr)
        self._sync_v8_xc()
        self.fit_j.set_xc_mode(vref_mode)
        try:
            vxc, e_xc, _ = _vxc_v7_rks(
                self.fit_j,
                v_arg,
                x_scale=1.0 - self.a_sr,
                c_scale=1.0,
                omega_x=self.omega_x,
                omega_lo=self.omega_lo,
                omega_hi=self._xc_omega_hi,
                c_mr_os=self._xc_c_mr_os,
            )
        finally:
            self.fit_j.set_xc_mode(0)
            self.fit_j.set_v8_xc(0.0, 0.0, 0)
        if vref_mode == 1:
            self._vref = (vxc.copy(), x_rks.copy())
            self._vref_pending = False
        elif vref_mode == 3:
            vxc = self._vref[0] + vxc

        f = self._hcore + j_mat - k_eff + vxc
        e_scf = (
            self._enuc
            + float(np.einsum("ij,ji->", dm, self._hcore))
            + 0.5 * float(np.einsum("ij,ji->", dm, j_mat))
            - 0.5 * float(np.einsum("ij,ji->", dm, k_eff))
            + e_xc
        )
        return f, e_scf, e_xc, dm

    def _fock_uks(self, coa: np.ndarray, cob: np.ndarray):
        """Build UKS (fa, fb), total SCF energy, E_xc, and (dma, dmb) for occupied orbitals (coa, cob)."""
        nao = self.mol.nao
        na, nb = coa.shape[1], cob.shape[1]
        dma = coa @ coa.T if na > 0 else np.zeros((nao, nao), dtype=np.float64)
        dmb = cob @ cob.T if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
        dmt = dma + dmb

        j_mat = self.fit_j.get_j(dmt)
        ka_eff = np.zeros_like(j_mat)
        kb_eff = np.zeros_like(j_mat)
        if self.a_sr != 0.0:
            kaj, kbj = self._k_uks_pair(self.fit_j, "j", coa, cob)
            ka_eff += self.a_sr * kaj
            kb_eff += self.a_sr * kbj
        if 1.0 - self.a_sr != 0.0:
            kax, kbx = self._k_uks_pair(self.fit_x, "x", coa, cob)
            ka_eff += (1.0 - self.a_sr) * kax
            kb_eff += (1.0 - self.a_sr) * kbx
        if self._two_scale_active:
            kaxf, kbxf = self._k_uks_pair(self.fit_xf, "xf", coa, cob)
            ka_eff -= self.delta_srx * kaxf
            kb_eff -= self.delta_srx * kbxf
        if self._kref_uks_pending:
            self._kref_uks_pending = False

        vref_mode = 0
        fa_arg: np.ndarray | tuple[np.ndarray, np.ndarray] = coa
        fb_arg: np.ndarray | tuple[np.ndarray, np.ndarray] = cob
        if self._vref_uks_pending:
            vref_mode = 1
        elif (
            self._vref_uks is not None
            and coa.shape == self._vref_uks[2].shape
            and cob.shape == self._vref_uks[3].shape
        ):
            cra, crb = self._vref_uks[2], self._vref_uks[3]
            if na > 0:
                wa, _, vta = np.linalg.svd(coa.T @ self._ovlp @ cra)
                caa = coa @ (wa @ vta)
                fa_arg = (caa - cra, caa + cra)
            if nb > 0:
                wb, _, vtb = np.linalg.svd(cob.T @ self._ovlp @ crb)
                cbb = cob @ (wb @ vtb)
                fb_arg = (cbb - crb, cbb + crb)
            vref_mode = 3
        self._sync_v8_xc()
        self.fit_j.set_xc_mode(vref_mode)
        try:
            va_xc, vb_xc, e_xc, _ = _vxc_v7_uks(
                self.fit_j,
                fa_arg,
                fb_arg,
                x_scale=1.0 - self.a_sr,
                c_scale=1.0,
                omega_x=self.omega_x,
                omega_lo=self.omega_lo,
                omega_hi=self._xc_omega_hi,
                c_mr_os=self._xc_c_mr_os,
            )
        finally:
            self.fit_j.set_xc_mode(0)
            self.fit_j.set_v8_xc(0.0, 0.0, 0)
        if vref_mode == 1:
            self._vref_uks = (va_xc.copy(), vb_xc.copy(), coa.copy(), cob.copy())
            self._vref_uks_pending = False
        elif vref_mode == 3:
            va_xc = self._vref_uks[0] + va_xc
            vb_xc = self._vref_uks[1] + vb_xc

        fa = self._hcore + j_mat - ka_eff + va_xc
        fb = self._hcore + j_mat - kb_eff + vb_xc
        e_scf = (
            self._enuc
            + float(np.einsum("ij,ji->", dmt, self._hcore))
            + 0.5 * float(np.einsum("ij,ji->", dmt, j_mat))
            - 0.5 * float(np.einsum("ij,ji->", dma, ka_eff))
            - 0.5 * float(np.einsum("ij,ji->", dmb, kb_eff))
            + e_xc
        )
        return fa, fb, e_scf, e_xc, dma, dmb

    def _run_scf_rks(self, dm0=None):
        from pyscf import scf as pyscf_scf

        nao = self.mol.nao
        nocc = self.mol.nelectron // 2
        if dm0 is None:
            dm0_mat = pyscf_scf.hf.init_guess_by_minao(self.mol)
        else:
            dm0_arr = np.asarray(dm0, dtype=np.float64)
            if dm0_arr.ndim == 3 and dm0_arr.shape[0] == 2:
                dm0_mat = dm0_arr[0] + dm0_arr[1]
            elif dm0_arr.shape == (nao, nao):
                dm0_mat = dm0_arr
            else:
                raise ValueError(f"Expected RKS dm0 shape {(nao, nao)}, got {dm0_arr.shape}")

        self._kref_j = self._kref_x = self._kref_xf = self._vref = None
        self._kref_j_pending = self._kref_x_pending = self._kref_xf_pending = self._vref_pending = False

        single = self.single_switch is not None
        self._use_grid(self._coarse_grids or self._scf_grids)
        self.fit_j.set_k_single(single)
        self.fit_x.set_k_single(single)
        if self.fit_xf is not None:
            self.fit_xf.set_k_single(single)
        self.fit_j.set_xc_mode(0)

        converged = False
        e_scf = 0.0
        e_xc = 0.0
        n_iter = 0
        f = None
        try:
            w0, u0 = np.linalg.eigh(0.5 * (dm0_mat + dm0_mat.T))
            keep = w0 > 1e-12 * max(float(w0.max()), 1e-300)
            co0 = u0[:, keep] * np.sqrt(0.5 * w0[keep]) if np.any(keep) else np.zeros((nao, 0))
            f0, _, _, _ = self._fock_rks(co0)
            eps, c = self._eigh(f0)

            diis_f: list[np.ndarray] = []
            diis_e: list[np.ndarray] = []
            diis_shifted = 0
            prev_fp64_gmax = np.inf
            e_prev: float | None = None
            fp32_fine_iters = 0
            prev_fp32_gmax = np.inf
            exact_thr = max(self.conv_tol_grad, 2.0e-5)

            for it in range(1, self.max_cycle + 1):
                n_iter = it
                co = c[:, :nocc]
                exact_now = (
                    (not single)
                    and (self._on_grid is self._scf_grids)
                    and (self._vref is None)
                    and (not self._vref_pending)
                    and (self._kref_j is None)
                    and (not self._kref_j_pending)
                    and (self._kref_x is None)
                    and (not self._kref_x_pending)
                    and (self._kref_xf is None)
                    and (not self._kref_xf_pending)
                )
                f, e_scf, e_xc, dm = self._fock_rks(co)
                fds = f @ (dm @ self._ovlp)
                err = fds - fds.T
                gmax = float(np.max(np.abs(err)))

                if exact_now and e_prev is not None and abs(e_scf - e_prev) < self.conv_tol and gmax < self.conv_tol_grad:
                    converged = True
                    break

                if single and self._on_grid is self._scf_grids:
                    fp32_fine_iters += 1
                to_grid = (self._on_grid is not self._scf_grids) and (gmax < self.coarse_switch)
                fp32_stalled = fp32_fine_iters >= 6 and gmax < 5.0e-4 and gmax > 0.92 * prev_fp32_gmax
                to_double = (
                    single
                    and (self._on_grid is self._scf_grids)
                    and (gmax < self.single_switch or fp32_stalled or (fp32_fine_iters >= 14 and gmax < 2.0e-3))
                )
                if single and self._on_grid is self._scf_grids:
                    prev_fp32_gmax = min(prev_fp32_gmax, gmax)
                to_exact = (
                    (not single)
                    and (self._on_grid is self._scf_grids)
                    and (self._vref is not None or self._kref_j is not None or self._kref_x is not None or self._kref_xf is not None)
                    and (gmax < exact_thr)
                )

                if diis_shifted > 0 and exact_now:
                    n_pure = len(diis_f) - diis_shifted
                    if n_pure >= 2 or (n_pure >= 1 and gmax > 0.90 * prev_fp64_gmax):
                        diis_f = diis_f[diis_shifted:]
                        diis_e = diis_e[diis_shifted:]
                        diis_shifted = 0
                    else:
                        prev_fp64_gmax = min(prev_fp64_gmax, gmax)

                # Always advance orbitals with current DIIS before switching grid or precision so we
                # never waste a duplicate Fock build at the old density (cuts FP64 polish to ~2 cycles).
                diis_f.append(f)
                diis_e.append(err)
                if len(diis_f) > 8:
                    diis_f.pop(0)
                    diis_e.pop(0)
                    if diis_shifted > 0:
                        diis_shifted -= 1
                f_diis = _pulay_diis_rks(diis_f, diis_e)

                lshift = self.level_shift if self.level_shift > 0.0 else (0.2 if it > 25 and gmax > 1e-3 else 0.0)
                if lshift > 0.0 and nocc < self.mol.nao:
                    p_virt = self._ovlp @ c[:, nocc:] @ c[:, nocc:].T @ self._ovlp
                    f_diis = f_diis + lshift * p_virt
                eps, c = self._eigh(f_diis)

                if to_grid:
                    self._use_grid(self._scf_grids)
                    diis_f, diis_e = [], []
                    diis_shifted = 0
                    prev_fp64_gmax = np.inf
                    e_prev = None
                elif to_double or to_exact:
                    keep_subspace = len(diis_f) > 0 and gmax <= 2.0e-4
                    if to_double:
                        single = False
                        self.fit_j.set_k_single(False)
                        self.fit_x.set_k_single(False)
                        if self.fit_xf is not None:
                            self.fit_xf.set_k_single(False)
                        if gmax > max(2.0e-4, exact_thr):
                            self._vref_pending = True
                            self._kref_j_pending = self.a_sr != 0.0
                            self._kref_x_pending = (1.0 - self.a_sr) != 0.0
                            self._kref_xf_pending = self._two_scale_active
                            keep_subspace = False
                        else:
                            self._vref = self._kref_j = self._kref_x = self._kref_xf = None
                            self._vref_pending = self._kref_j_pending = self._kref_x_pending = self._kref_xf_pending = False
                    if to_exact:
                        self._vref = self._kref_j = self._kref_x = self._kref_xf = None
                        self._vref_pending = self._kref_j_pending = self._kref_x_pending = self._kref_xf_pending = False
                        self.fit_j.set_k_single(False)
                        self.fit_x.set_k_single(False)
                        if self.fit_xf is not None:
                            self.fit_xf.set_k_single(False)
                    if keep_subspace:
                        diis_f = diis_f[-3:]
                        diis_e = diis_e[-3:]
                        diis_shifted = len(diis_f)
                        prev_fp64_gmax = np.inf
                    else:
                        diis_f, diis_e = [], []
                        diis_shifted = 0
                        prev_fp64_gmax = np.inf
                    e_prev = None
                else:
                    e_prev = e_scf if exact_now else None
        finally:
            self.fit_j.set_k_single(False)
            self.fit_x.set_k_single(False)
            if self.fit_xf is not None:
                self.fit_xf.set_k_single(False)
            self.fit_j.set_xc_mode(0)
            self._kref_j = self._kref_x = self._kref_xf = self._vref = None
            self._kref_j_pending = self._kref_x_pending = self._kref_xf_pending = self._vref_pending = False
            self._use_grid(self._scf_grids)

        # Canonicalize occupied and virtual blocks of exact FP64 F[D_final] without changing D_final.
        if not converged or f is None:
            f, e_scf, e_xc, _ = self._fock_rks(c[:, :nocc])
        f_mo = c.T @ f @ c
        eo_can, uo_can = np.linalg.eigh(0.5 * (f_mo[:nocc, :nocc] + f_mo[:nocc, :nocc].T))
        if nocc < self.mol.nao:
            ev_can, uv_can = np.linalg.eigh(0.5 * (f_mo[nocc:, nocc:] + f_mo[nocc:, nocc:].T))
            c = np.hstack([c[:, :nocc] @ uo_can, c[:, nocc:] @ uv_can])
            eps = np.concatenate([eo_can, ev_can])
        else:
            c = c[:, :nocc] @ uo_can
            eps = eo_can

        occ = np.zeros(self.mol.nao, dtype=np.float64)
        occ[:nocc] = 2.0
        self.mo_coeff, self.mo_energy, self.mo_occ = c, eps, occ
        self.e_scf = e_scf
        self.converged = converged
        return e_scf, e_xc, eps, c, converged, n_iter

    def _run_scf_uks(self, dm0=None):
        from pyscf import scf as pyscf_scf

        na, nb = self.mol.nelec
        nao = self.mol.nao
        if dm0 is None:
            dm_a0, dm_b0 = pyscf_scf.uhf.init_guess_by_minao(self.mol)
        elif isinstance(dm0, (tuple, list)) and len(dm0) == 2:
            dm_a0 = np.asarray(dm0[0], dtype=np.float64)
            dm_b0 = np.asarray(dm0[1], dtype=np.float64)
        else:
            dm_arr = np.asarray(dm0, dtype=np.float64)
            if dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
                dm_a0, dm_b0 = dm_arr[0], dm_arr[1]
            elif dm_arr.shape == (nao, nao):
                dm_a0 = 0.5 * dm_arr
                dm_b0 = 0.5 * dm_arr
            else:
                raise ValueError(f"Expected UKS dm0 shape (2, {nao}, {nao}) or ({nao}, {nao}), got {dm_arr.shape}")
        if dm_a0.shape != (nao, nao) or dm_b0.shape != (nao, nao):
            raise ValueError(f"Expected UKS spin dm0 shapes {(nao, nao)}, got {dm_a0.shape} and {dm_b0.shape}")

        self._kref_uks = self._vref_uks = None
        self._kref_uks_pending = self._vref_uks_pending = False

        single = self.single_switch is not None
        uks_single_switch = self.single_switch if single else 0.0
        self._use_grid(self._coarse_grids or self._scf_grids)
        self.fit_j.set_k_single(single)
        self.fit_x.set_k_single(single)
        if self.fit_xf is not None:
            self.fit_xf.set_k_single(single)
        self.fit_j.set_xc_mode(0)

        converged = False
        e_scf = 0.0
        e_xc = 0.0
        n_iter = 0
        fa = fb = None
        try:
            wa0, ua0 = np.linalg.eigh(0.5 * (dm_a0 + dm_a0.T))
            wb0, ub0 = np.linalg.eigh(0.5 * (dm_b0 + dm_b0.T))
            ka0_m = wa0 > 1e-12 * max(float(wa0.max()), 1e-300)
            kb0_m = wb0 > 1e-12 * max(float(wb0.max()), 1e-300)
            coa0 = ua0[:, ka0_m] * np.sqrt(wa0[ka0_m]) if (na > 0 and np.any(ka0_m)) else np.zeros((nao, 0))
            cob0 = ub0[:, kb0_m] * np.sqrt(wb0[kb0_m]) if (nb > 0 and np.any(kb0_m)) else np.zeros((nao, 0))
            fa0, fb0, _, _, _, _ = self._fock_uks(coa0, cob0)
            eps_a, ca = self._eigh(fa0)
            eps_b, cb = self._eigh(fb0)

            diis_f: list[tuple[np.ndarray, np.ndarray]] = []
            diis_e: list[tuple[np.ndarray, np.ndarray]] = []
            diis_shifted = 0
            prev_fp64_gmax = np.inf
            e_prev: float | None = None
            fp32_fine_iters = 0
            prev_fp32_gmax = np.inf
            exact_thr = max(self.conv_tol_grad, 2.0e-5)

            for it in range(1, self.max_cycle + 1):
                n_iter = it
                coa = ca[:, :na]
                cob = cb[:, :nb]
                exact_now = (
                    (not single)
                    and (self._on_grid is self._scf_grids)
                    and (self._vref_uks is None)
                    and (not self._vref_uks_pending)
                    and (self._kref_uks is None)
                    and (not self._kref_uks_pending)
                )
                fa, fb, e_scf, e_xc, dma, dmb = self._fock_uks(coa, cob)
                fads = fa @ (dma @ self._ovlp)
                ga = fads - fads.T
                fbds = fb @ (dmb @ self._ovlp)
                gb = fbds - fbds.T
                gmax = max(float(np.max(np.abs(ga))), float(np.max(np.abs(gb))))

                if exact_now and e_prev is not None and abs(e_scf - e_prev) < self.conv_tol and gmax < self.conv_tol_grad:
                    converged = True
                    break

                if single and self._on_grid is self._scf_grids:
                    fp32_fine_iters += 1
                to_grid = (self._on_grid is not self._scf_grids) and (gmax < self.coarse_switch)
                fp32_stalled = fp32_fine_iters >= 8 and gmax < 5.0e-4 and gmax > 0.92 * prev_fp32_gmax
                to_double = (
                    single
                    and (self._on_grid is self._scf_grids)
                    and (gmax < uks_single_switch or fp32_stalled or (fp32_fine_iters >= 20 and gmax < 2.0e-3))
                )
                if single and self._on_grid is self._scf_grids:
                    prev_fp32_gmax = min(prev_fp32_gmax, gmax)
                to_exact = (
                    (not single)
                    and (self._on_grid is self._scf_grids)
                    and (self._vref_uks is not None or self._kref_uks is not None)
                    and (gmax < exact_thr)
                )

                if diis_shifted > 0 and exact_now:
                    n_pure = len(diis_f) - diis_shifted
                    if n_pure >= 2 or (n_pure >= 1 and gmax > 0.90 * prev_fp64_gmax):
                        diis_f = diis_f[diis_shifted:]
                        diis_e = diis_e[diis_shifted:]
                        diis_shifted = 0
                    else:
                        prev_fp64_gmax = min(prev_fp64_gmax, gmax)

                diis_f.append((fa, fb))
                diis_e.append((ga, gb))
                if len(diis_f) > 8:
                    diis_f.pop(0)
                    diis_e.pop(0)
                    if diis_shifted > 0:
                        diis_shifted -= 1
                fa_d, fb_d = _pulay_diis_uks(diis_f, diis_e)

                lshift = self.level_shift if self.level_shift > 0.0 else (0.2 if it > 25 and gmax > 1e-3 else 0.0)
                if lshift > 0.0:
                    if na < nao:
                        fa_d = fa_d + lshift * (self._ovlp @ ca[:, na:] @ ca[:, na:].T @ self._ovlp)
                    if nb < nao:
                        fb_d = fb_d + lshift * (self._ovlp @ cb[:, nb:] @ cb[:, nb:].T @ self._ovlp)
                eps_a, ca = self._eigh(fa_d)
                eps_b, cb = self._eigh(fb_d)

                if to_grid:
                    self._use_grid(self._scf_grids)
                    diis_f, diis_e = [], []
                    diis_shifted = 0
                    prev_fp64_gmax = np.inf
                    e_prev = None
                elif to_double or to_exact:
                    keep_subspace = len(diis_f) > 0 and gmax <= 2.0e-4
                    if to_double:
                        single = False
                        self.fit_j.set_k_single(False)
                        self.fit_x.set_k_single(False)
                        if self.fit_xf is not None:
                            self.fit_xf.set_k_single(False)
                        if gmax > max(2.0e-4, exact_thr):
                            self._vref_uks_pending = True
                            self._kref_uks_pending = True
                            keep_subspace = False
                        else:
                            self._vref_uks = self._kref_uks = None
                            self._vref_uks_pending = self._kref_uks_pending = False
                    if to_exact:
                        self._vref_uks = self._kref_uks = None
                        self._vref_uks_pending = self._kref_uks_pending = False
                        self.fit_j.set_k_single(False)
                        self.fit_x.set_k_single(False)
                        if self.fit_xf is not None:
                            self.fit_xf.set_k_single(False)
                    if keep_subspace:
                        diis_f = diis_f[-3:]
                        diis_e = diis_e[-3:]
                        diis_shifted = len(diis_f)
                        prev_fp64_gmax = np.inf
                    else:
                        diis_f, diis_e = [], []
                        diis_shifted = 0
                        prev_fp64_gmax = np.inf
                    e_prev = None
                else:
                    e_prev = e_scf if exact_now else None
        finally:
            self.fit_j.set_k_single(False)
            self.fit_x.set_k_single(False)
            if self.fit_xf is not None:
                self.fit_xf.set_k_single(False)
            self.fit_j.set_xc_mode(0)
            self._kref_uks = self._vref_uks = None
            self._kref_uks_pending = self._vref_uks_pending = False
            self._use_grid(self._scf_grids)

        # Canonicalize occupied and virtual blocks of exact FP64 F_a, F_b without changing D_a, D_b.
        if not converged or fa is None or fb is None:
            fa, fb, e_scf, e_xc, _, _ = self._fock_uks(ca[:, :na], cb[:, :nb])
        ca = ca.copy()
        cb = cb.copy()
        eps_a = eps_a.copy()
        eps_b = eps_b.copy()
        if na > 0:
            mfa_oo = ca[:, :na].T @ fa @ ca[:, :na]
            eoa, uoa = np.linalg.eigh(0.5 * (mfa_oo + mfa_oo.T))
            ca[:, :na] = ca[:, :na] @ uoa
            eps_a[:na] = eoa
        if na < nao:
            mfa_vv = ca[:, na:].T @ fa @ ca[:, na:]
            eva, uva = np.linalg.eigh(0.5 * (mfa_vv + mfa_vv.T))
            ca[:, na:] = ca[:, na:] @ uva
            eps_a[na:] = eva
        if nb > 0:
            mfb_oo = cb[:, :nb].T @ fb @ cb[:, :nb]
            eob, uob = np.linalg.eigh(0.5 * (mfb_oo + mfb_oo.T))
            cb[:, :nb] = cb[:, :nb] @ uob
            eps_b[:nb] = eob
        if nb < nao:
            mfb_vv = cb[:, nb:].T @ fb @ cb[:, nb:]
            evb, uvb = np.linalg.eigh(0.5 * (mfb_vv + mfb_vv.T))
            cb[:, nb:] = cb[:, nb:] @ uvb
            eps_b[nb:] = evb

        occa = np.zeros(nao, dtype=np.float64)
        occb = np.zeros(nao, dtype=np.float64)
        occa[:na] = 1.0
        occb[:nb] = 1.0
        self.mo_coeff = (ca, cb)
        self.mo_energy = (eps_a, eps_b)
        self.mo_occ = (occa, occb)
        self.e_scf = e_scf
        self.converged = converged
        return e_scf, e_xc, (eps_a, eps_b), (ca, cb), converged, n_iter

    def _should_use_thc(self, nocc_act: int, nvirt_act: int) -> bool:
        """Auto-dispatch between O(N^3)/O(N^2)-VRAM AO-LS-THC and exact RI for v7 correlation."""
        c_lib = _bind_v7_api(_raw_lib())
        sym = "ldft_gto_thc_v7_corr_uks" if self.unrestricted else "ldft_gto_thc_v7_corr"
        has_thc_api = getattr(c_lib, sym, None) is not None

        mode = self.use_thc
        if mode == "auto":
            env = os.environ.get("LOUPDFT_TENXC_V7_THC", os.environ.get("LOUPDFT_TENXC_THC", "auto")).strip().lower()
            if env in ("0", "off", "false", "no"):
                mode = "off"
            elif env in ("1", "on", "true", "yes"):
                mode = "on"
        if mode == "off":
            return False
        if not has_thc_api:
            if mode == "on":
                raise NotImplementedError(f"{sym} is not compiled in this libloupdft.so")
            return False
        if (
            self.fit_j is None
            or len(self.fit_j.gpus) > 1
            or self.fit_j.fit_method != "dense"
            or self.fit_j.direct
        ):
            if mode == "on":
                raise ValueError("TenXCV7 THC requires a single-GPU stored dense fit_j")
            return False
        if mode == "on":
            return True
        if self.ozaki_slices > 0:
            return False

        # VRAM safety trigger: account for free space ALREADY reserved inside fit_j's arena (where
        # ri_v7_corr allocates B_{P,ia}) so co-tenants or fit_j's own arena never falsely trigger THC
        # on small/medium molecules (e.g. c16h34_svp nao=394) while still engaging safely on large systems.
        naux = int(self.fit_j.naux)
        naux_raw = int(getattr(self.fit_j, "naux_raw", naux))
        nao = int(self.mol.nao)
        natm = int(self.mol.natm)
        elem_bytes = 4 if self.ozaki_slices == -1 else 8
        spin_mult = 2 if self.unrestricted else 1
        bia_bytes = naux * int(nocc_act) * int(nvirt_act) * elem_bytes * spin_mult

        if bia_bytes > 0:
            used_j = int(getattr(self.fit_j, "dense_bytes", 0)) + 8 * naux * naux_raw
            if int(getattr(self.fit_j, "b_device_cols", naux)) < naux:
                u_j = int(self._unpack_j_mb) << 20
                pblk_j = max(1, min(naux, u_j // max(1, 8 * nao * nao)))
                used_j += 2 * 4 * nao * (nao + 1) * pblk_j
            kright_cols = int(getattr(self.fit_j, "_kright", 0) or 0)
            if kright_cols > 0 and not getattr(self.fit_j, "work_host", False):
                used_j += 8 * nao * naux * kright_cols
            arena_free_j = max(0, int(self._fit_j_arena_bytes) - used_j)
            dyson_work = 12 * 8 * naux * naux + (128 << 20)
            if self._fit_j_arena_bytes > 0:
                ri_headroom = max(0, arena_free_j - dyson_work)
                if bia_bytes > int(0.80 * ri_headroom):
                    return True
            else:
                gpu = self.fit_j.gpus[0] if self.fit_j.gpus else -1
                free_b, _, _ = _gpu_room_bytes(gpu)
                if free_b > 0 and bia_bytes > int(0.25 * free_b):
                    return True

        # Wall-time FLOP crossover: empirical sm_89 ABBA shows exact RI beats THC through nao < 1000
        # (c24h50, coronene/tzvp, c36h74_svp); THC engages automatically above nao >= 1000 or when VRAM-bound.
        if nao < 1000 or nocc_act <= 6:
            return False
        nmu_raw = max(6.5 * nao, 100.0 * natm)
        k_thc = min(nmu_raw, 1.65 * float(naux))
        no = float(max(1, nocc_act))
        nv = float(max(1, nvirt_act))
        nodes = float(self.nomega) + (
            28.0 if (self.mr_mode == "diff" and self._corr_mr_weight != 0.0 and self._corr_omega_hi > 0.0) else 0.0
        )
        w_ri = nodes * no * nv * float(naux * naux)
        w_thc = 4.0 * (k_thc ** 3) + 2.0 * float(nao) * float(naux) * nmu_raw * no + nodes * (
            k_thc * k_thc * float(naux) + k_thc ** 3
        )
        return w_thc < w_ri

    def make_rdm1(self) -> np.ndarray:
        """Return converged AO 1-RDM: (nao, nao) for RKS or (2, nao, nao) [dm_a, dm_b] for UKS."""
        if self.mo_coeff is None:
            raise RuntimeError("Run kernel() or run_scf_only() before make_rdm1()")
        nao = self.mol.nao
        if not self.unrestricted:
            nocc = self.mol.nelectron // 2
            co = self.mo_coeff[:, :nocc]
            return 2.0 * (co @ co.T)
        na, nb = self.mol.nelec
        ca, cb = self.mo_coeff
        dma = ca[:, :na] @ ca[:, :na].T if na > 0 else np.zeros((nao, nao), dtype=np.float64)
        dmb = cb[:, :nb] @ cb[:, :nb].T if nb > 0 else np.zeros((nao, nao), dtype=np.float64)
        return np.array([dma, dmb], dtype=np.float64)

    def run_scf_only(self, dm0=None) -> float:
        """Run only Tier-1 TenXC v7 GKS-SCF (skipping post-SCF correlation) and return `e_scf`."""
        self._validate_sigma2_consistency()
        if self.fit_j is None:
            self.build()
        else:
            if self.fit_x is None:
                self._ensure_fit_x(for_response=False)
            if self._two_scale_active and self.fit_xf is None:
                self._ensure_fit_xf(for_response=False)
        t0 = time.perf_counter()
        if not self.unrestricted:
            e_scf, e_xc, eps, c, conv, n_iter = self._run_scf_rks(dm0=dm0)
            mo_e, mo_c = eps, c
        else:
            e_scf, e_xc, (eps_a, eps_b), (ca, cb), conv, n_iter = self._run_scf_uks(dm0=dm0)
            mo_e, mo_c = (eps_a, eps_b), (ca, cb)
        t_scf = time.perf_counter() - t0
        self.e_scf = e_scf
        self.e_tot = e_scf
        self.used_thc = False
        self.result = TenXCV7Result(
            e_tot=e_scf,
            e_scf=e_scf,
            e_xc_sr=e_xc,
            e_drpa_lr=0.0,
            e_c_dyson=0.0,
            e_c_mr_os=0.0,
            e_c_os_hi=0.0,
            e_c_os_lo=0.0,
            x_min=0.0,
            converged=conv,
            n_iter=n_iter,
            mo_energy=mo_e,
            mo_coeff=mo_c,
            timings=dict(t_build=self._t_build, t_scf=t_scf, t_grid=0.0, t_bia=0.0, t_dyson=0.0, t_mros=0.0),
        )
        return e_scf

    def kernel(self, dm0=None) -> TenXCV7Result:
        self._validate_sigma2_consistency()
        if self.fit_j is None:
            self.build()
        else:
            if self.fit_x is None:
                self._ensure_fit_x(for_response=False)
            if self._two_scale_active and self.fit_xf is None:
                self._ensure_fit_xf(for_response=False)
        self.used_thc = False
        t_scf0 = time.perf_counter()
        if not self.unrestricted:
            e_scf, e_xc, eps, c, conv, n_iter = self._run_scf_rks(dm0=dm0)
            t_scf = time.perf_counter() - t_scf0
            # Reclaim fit_x / fit_xf VRAM immediately after SCF; v7/v8 post-SCF correlation uses ONLY fit_j.
            self._release_fit_xf(drain_pool=False)
            self._release_fit_x(drain_pool=True)

            nocc = self.mol.nelectron // 2
            ncore = num_core_orbitals(self.mol) if self.frozen_core else 0
            ncore = min(ncore, max(0, nocc - 1))
            co_full = c[:, :nocc]
            cv = c[:, nocc:]
            eo_act = eps[ncore:nocc]
            ev = eps[nocc:]
            if eo_act.size > 0 and ev.size > 0:
                dmin = max(1e-4, float(ev.min() - eo_act.max()))
                dmax = max(dmin + 1.0, float(ev.max() - eo_act.min()))
                om, wt = imaginary_freq_quadrature(self.nomega, dmin, dmax)
                if self._should_use_thc(int(eo_act.size), int(ev.size)):
                    self.used_thc = True
                    thc_env = {} if os.environ.get("LOUPDFT_GTO_UNPACK_MB") else {
                        "LOUPDFT_GTO_UNPACK_MB": str(self._unpack_j_mb)
                    }
                    with _scoped_env(thc_env), ThcFit(self.fit_j) as thc_j:
                        corr = _thc_v7_corr_rks(
                            self.fit_j,
                            thc_j,
                            co_full,
                            ncore,
                            cv,
                            eo_act,
                            ev,
                            self._dyson_pts,
                            self.omega_lo,
                            self._corr_omega_hi,
                            self._corr_sigma2,
                            om,
                            wt,
                            ozaki_slices=self.ozaki_slices,
                            fxc_mode=self.fxc_mode,
                            pgg_rho_cut=self.pgg_rho_cut,
                            mr_mode_int=self._v8_mr_mode_int,
                        )
                else:
                    corr = _v7_corr_rks(
                        self.fit_j,
                        co_full,
                        ncore,
                        cv,
                        eo_act,
                        ev,
                        self._dyson_pts,
                        self.omega_lo,
                        self._corr_omega_hi,
                        self._corr_sigma2,
                        om,
                        wt,
                        ozaki_slices=self.ozaki_slices,
                        fxc_mode=self.fxc_mode,
                        pgg_rho_cut=self.pgg_rho_cut,
                        mr_mode_int=self._v8_mr_mode_int,
                    )
            else:
                corr = dict(
                    ec_drpa=0.0,
                    ec_dyson=0.0,
                    ec_mr_os=0.0,
                    ec_os_hi=0.0,
                    ec_os_lo=0.0,
                    x_min=0.0,
                    t_grid=0.0,
                    t_bia=0.0,
                    t_dyson=0.0,
                    t_mros=0.0,
                )
            mo_e, mo_c = eps, c
        else:
            e_scf, e_xc, (eps_a, eps_b), (ca, cb), conv, n_iter = self._run_scf_uks(dm0=dm0)
            t_scf = time.perf_counter() - t_scf0
            # Reclaim fit_x / fit_xf VRAM immediately after SCF; v7/v8 post-SCF correlation uses ONLY fit_j.
            self._release_fit_xf(drain_pool=False)
            self._release_fit_x(drain_pool=True)

            na, nb = self.mol.nelec
            ncore_base = num_core_orbitals(self.mol) if self.frozen_core else 0
            ncore_a = min(ncore_base, max(0, na - 1)) if na > 0 else 0
            ncore_b = min(ncore_base, max(0, nb - 1)) if nb > 0 else 0
            coa_full, cva = ca[:, :na], ca[:, na:]
            cob_full, cvb = cb[:, :nb], cb[:, nb:]
            eoa_act, eva = eps_a[ncore_a:na], eps_a[na:]
            eob_act, evb = eps_b[ncore_b:nb], eps_b[nb:]
            gaps_lo, gaps_hi = [], []
            if eoa_act.size > 0 and eva.size > 0:
                gaps_lo.append(float(eva.min() - eoa_act.max()))
                gaps_hi.append(float(eva.max() - eoa_act.min()))
            if eob_act.size > 0 and evb.size > 0:
                gaps_lo.append(float(evb.min() - eob_act.max()))
                gaps_hi.append(float(evb.max() - eob_act.min()))
            if gaps_lo:
                dmin = max(1e-4, min(gaps_lo))
                dmax = max(dmin + 1.0, max(gaps_hi))
                om, wt = imaginary_freq_quadrature(self.nomega, dmin, dmax)
                noc_max = max(int(eoa_act.size), int(eob_act.size))
                nv_max = max(int(eva.size), int(evb.size))
                if self._should_use_thc(noc_max, nv_max):
                    self.used_thc = True
                    thc_env = {} if os.environ.get("LOUPDFT_GTO_UNPACK_MB") else {
                        "LOUPDFT_GTO_UNPACK_MB": str(self._unpack_j_mb)
                    }
                    with _scoped_env(thc_env), ThcFit(self.fit_j) as thc_j:
                        corr = _thc_v7_corr_uks(
                            self.fit_j,
                            thc_j,
                            coa_full,
                            ncore_a,
                            cva,
                            eoa_act,
                            eva,
                            cob_full,
                            ncore_b,
                            cvb,
                            eob_act,
                            evb,
                            self._dyson_pts,
                            self.omega_lo,
                            self._corr_omega_hi,
                            self._corr_sigma2,
                            om,
                            wt,
                            ozaki_slices=self.ozaki_slices,
                            fxc_mode=self.fxc_mode,
                            pgg_rho_cut=self.pgg_rho_cut,
                            mr_mode_int=self._v8_mr_mode_int,
                        )
                else:
                    corr = _v7_corr_uks(
                        self.fit_j,
                        coa_full,
                        ncore_a,
                        cva,
                        eoa_act,
                        eva,
                        cob_full,
                        ncore_b,
                        cvb,
                        eob_act,
                        evb,
                        self._dyson_pts,
                        self.omega_lo,
                        self._corr_omega_hi,
                        self._corr_sigma2,
                        om,
                        wt,
                        ozaki_slices=self.ozaki_slices,
                        fxc_mode=self.fxc_mode,
                        pgg_rho_cut=self.pgg_rho_cut,
                        mr_mode_int=self._v8_mr_mode_int,
                    )
            else:
                corr = dict(
                    ec_drpa=0.0,
                    ec_dyson=0.0,
                    ec_mr_os=0.0,
                    ec_os_hi=0.0,
                    ec_os_lo=0.0,
                    x_min=0.0,
                    t_grid=0.0,
                    t_bia=0.0,
                    t_dyson=0.0,
                    t_mros=0.0,
                )
            mo_e, mo_c = (eps_a, eps_b), (ca, cb)

        e_tot = e_scf + corr["ec_dyson"] + self._corr_mr_weight * corr["ec_mr_os"]
        self.e_scf = e_scf
        self.e_tot = e_tot
        self.result = TenXCV7Result(
            e_tot=e_tot,
            e_scf=e_scf,
            e_xc_sr=e_xc,
            e_drpa_lr=corr["ec_drpa"],
            e_c_dyson=corr["ec_dyson"],
            e_c_mr_os=corr["ec_mr_os"],
            e_c_os_hi=corr["ec_os_hi"],
            e_c_os_lo=corr["ec_os_lo"],
            x_min=corr["x_min"],
            converged=conv,
            n_iter=n_iter,
            mo_energy=mo_e,
            mo_coeff=mo_c,
            timings=dict(
                t_build=self._t_build,
                t_scf=t_scf,
                t_grid=corr["t_grid"],
                t_bia=corr["t_bia"],
                t_dyson=corr["t_dyson"],
                t_mros=corr["t_mros"],
            ),
        )
        return self.result

    def giao_shielding(self, **kwargs):
        """Native GPU GIAO NMR shielding tensors (natm, 3, 3) ppm for TenXC v7."""
        from .tenxc_v7_nmr import giao_shielding

        return giao_shielding(self, **kwargs)

    def nuc_grad_scf(self, **kwargs) -> np.ndarray:
        """Tier-1 exact analytic GPU nuclear gradient (natm, 3) Ha/Bohr of TenXC v7 GKS-SCF energy."""
        from .tenxc_v7_grad import nuc_grad_scf

        return nuc_grad_scf(self, **kwargs)

    def nuc_grad(self, *, correlated: bool = True, **kwargs):
        """Native GPU analytic nuclear gradient (natm, 3) Ha/Bohr of TenXC v7 (Tier-1 SCF or Tier-2 correlated)."""
        if not correlated:
            return self.nuc_grad_scf(**kwargs)
        from .tenxc_v7_grad import nuc_grad_correlated

        return nuc_grad_correlated(self, **kwargs)
